package gpt

import (
	"fmt"
	"iter"
	"math"
	"slices"
	"testing"
	"time"

	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of a cache across samples: step 1, D3 and derivation 1 of
// tasks/13-conversation.md.

// cacheConfig is the small model of these tests, of l blocks: 4 heads, so that
// G can be 2, a window of 16 ids, in which a text can grow, shrink and shift,
// and σ = 1, where every id of a window moves the next draw, as in sharp.
func cacheConfig(l int) Config { return Config{V: 7, T: 16, D: 16, Heads: 4, L: l, Std: 1} }

// cacheConfigs are the kinds of model of done-when 1: GPT-2's layout, tied and
// untied, RoPE, SwiGLU, 2 heads of keys and values for 4 of queries, a LoRA,
// every product in bf16, and the modern pieces together, with the LoRA and with
// bf16, which do not go together.
func cacheConfigs() []Config {
	base := cacheConfig(3)
	modern := grouped(rms(swiglu(rope(base))), 2)
	return []Config{base, untied(base), rope(base), swiglu(base), grouped(base, 2), lora(base, 3), bf16(base), lora(modern, 3), bf16(modern)}
}

// newTrained returns New's model of c at seed 1, its LoRA, if any, moved off
// its start, where it would change nothing (trained).
func newTrained(c Config) *Model {
	m := New(c, tensor.NewRNG(1))
	if c.LoRA > 0 {
		trained(m, 2, 0.3)
	}
	return m
}

// kind names c in a test's message: the options of its layout and its LoRA.
func kind(c Config) string {
	return fmt.Sprintf("%s, untied %t, LoRA %d", options(c), c.Untied, c.LoRA)
}

// common returns the length of the longest common prefix of a and b.
func common(a, b []uint16) int {
	k := 0
	for k < min(len(a), len(b)) && a[k] == b[k] {
		k++
	}
	return k
}

// readBy returns the ids that a range of Generate has run when it yields the
// last of ids, drawn after prompt: the window without that id, which shifts by
// T/2 when it is full, as byHand's does.
func readBy(c Config, prompt, ids []uint16) []uint16 {
	window := slices.Clone(c.tail(prompt))
	for _, id := range ids[:len(ids)-1] {
		if len(window) == c.T {
			window = window[c.T/2:]
		}
		window = append(window, id)
	}
	return window
}

// TestCacheEdits is done-when 1 on every kind of model: 400 prompts, each the
// last one cut at a random place and grown by 0 to T/2 random ids, and after each
// 1 to 4 ids drawn, which the cache then holds too, but the last. Each id is
// Model.Generate's by its definition (byHand, a second model of the same
// weights), and its logits are the last row of Forward over its window, to the
// bit, whatever the cache ran before. The prompts run to T + 2 ids, so some are
// longer than the window, some ranges shift it, and some prompts are held
// whole. Held says how many ids of the prompt the cache shares with what it
// read last, at most all but one, and a range runs the others and no more.
func TestCacheEdits(t *testing.T) {
	for _, c := range cacheConfigs() {
		m, ref := newTrained(c), newTrained(c)
		cache, rng := m.NewCache(), tensor.NewRNG(5)
		var text, held []uint16
		var rows, kept, whole, shifts int
		for k := range 400 {
			text = text[:rng.IntN(len(text)+1)]
			grow := rng.IntN(c.T/2 + 1)
			if len(text) == 0 {
				grow = max(grow, 1)
			}
			text = append(text, testutil.RandomText(rng, min(grow, c.T+2-len(text)), c.V)...)
			n, seed := 1+rng.IntN(4), uint64(k)
			what := fmt.Sprintf("%s: prompt %d, of %d ids, and %d drawn", kind(c), k, len(text), n)

			window := c.tail(text)
			want := min(common(held, window), len(window)-1)
			if got := cache.Held(text); got != want {
				t.Fatalf("%s: Held %d, want %d", what, got, want)
			}
			ids, logits := byHand(ref, tensor.NewRNG(seed), text, n, nil, c.T/2)
			drawsAsByHand(t, what, m, cache.Generate(tensor.NewRNG(seed), text, nil), ids, logits)
			if t.Failed() {
				return
			}
			if ran := len(m.pos); n == 1 && ran != len(window)-want {
				t.Fatalf("%s: %d rows ran, want the %d that the cache did not hold", what, ran, len(window)-want)
			}
			held = readBy(c, text, ids)
			rows, kept = rows+len(window), kept+want
			if want == len(window)-1 && want > 0 {
				whole++
			}
			if len(window)+n-1 > c.T {
				shifts++
			}
		}
		t.Logf("%s: 400 prompts of %d ids in all, %d of them held; %d prompts held whole, %d ranges that shifted", kind(c), rows, kept, whole, shifts)
		if kept == 0 || whole == 0 || shifts == 0 {
			t.Errorf("%s: a case that the test is for did not come up", kind(c))
		}
	}
}

// TestCacheHeld: what a cache holds after each of a few ranges, by hand, at
// T = 16. A new cache holds nothing. A range stopped at its first id leaves its
// prompt, and one stopped at its third the two ids before it too. The same
// prompt again, and any beginning of it, is held but for its last id, which
// always runs. A prompt longer than T is its last T ids, which sit at other
// places than in the prompt before. Held changes nothing, and an empty prompt
// has nothing to hold.
func TestCacheHeld(t *testing.T) {
	m := New(Config{V: 64, T: 16, D: 16, Heads: 4, L: 2}, tensor.NewRNG(1))
	c := m.NewCache()
	var text []uint16 // 0, 1, 2, …: no id twice, so that a prefix is one by its places
	for i := range 20 {
		text = append(text, uint16(i))
	}
	other := append(slices.Clone(text[:5]), 60, 61)
	holds := func(when string, prompt []uint16, want int) {
		t.Helper()
		for range 2 {
			if got := c.Held(prompt); got != want {
				t.Errorf("%s: Held %d of %d ids, want %d", when, got, len(prompt), want)
			}
		}
	}
	holds("a new cache", text[:8], 0)
	nn.Take(c.Generate(tensor.NewRNG(1), text[:8], nil), 1)
	holds("after 8 ids, no prompt", nil, 0)
	holds("after 8 ids, one of them", text[:1], 0)
	holds("after 8 ids, the same", text[:8], 7)
	holds("after 8 ids, the first 5", text[:5], 4)
	holds("after 8 ids, 4 more", text[:12], 8)
	holds("after 8 ids, 5 of them and 2 others", other, 5)
	holds("after 8 ids, without the first", text[1:8], 0)
	nn.Take(c.Generate(tensor.NewRNG(1), text[:1], nil), 1) // a prompt shorter than the text held
	holds("after 1 id", text[:8], 1)
	ids := nn.Take(c.Generate(tensor.NewRNG(1), text[:8], nil), 3)
	holds("after 8 ids and 3 drawn", append(slices.Concat(text[:8], ids), 60), 10)
	nn.Take(c.Generate(tensor.NewRNG(1), text[:20], nil), 1) // its last 16
	holds("after 20 ids, the same", text[:20], 15)
	holds("after 20 ids, the first 16", text[:16], 0)
	holds("after 20 ids, the last 16 and no more", text[4:20], 15)
	c.Reset()
	holds("after Reset", text[4:20], 0)
}

// A pass is one that runs between two ids of a range.
type pass struct {
	name string
	run  func()
}

// otherPasses returns passes of m, after which m's buffers hold other numbers,
// but m's own cache what it held: a score, a gradient, a sample by whole
// windows, and a range of another cache.
func otherPasses(m *Model) []pass {
	c, other := m.Config, m.NewCache()
	text := testutil.RandomText(tensor.NewRNG(12), 2*c.T, c.V)
	ids, ends := batch(4, c, 2)
	return []pass{
		{"a score", func() { m.Loss(text, testutil.Span(1, len(text))) }},
		{"a gradient", func() { m.LossGrad(ids, ends) }},
		{"Sample", func() { m.Sample(tensor.NewRNG(6), text[7:10], 2, nil) }},
		{"another cache", func() { nn.Take(other.Generate(tensor.NewRNG(6), text[9:20], nil), 2) }},
	}
}

// among returns gen with p run after each id, before the next.
func among(gen iter.Seq[uint16], p pass) iter.Seq[uint16] {
	return func(yield func(uint16) bool) {
		for id := range gen {
			if !yield(id) {
				return
			}
			p.run()
		}
	}
}

// TestCacheAmongPasses: whatever the model runs between two ids of a range, and
// between two prompts, the cache's ids and logits are those of the model left
// alone, to the bit: a score, a gradient, a sample, a range of the model's own
// Generate, another cache, and another range of the cache itself, of a prompt
// that begins otherwise, which takes its place. So it is for a range of the
// model's own Generate, among the same passes, but that the last is another
// range of its own cache. Past T too, where the window shifts.
func TestCacheAmongPasses(t *testing.T) {
	for _, c := range cacheConfigs() {
		m, ref := newTrained(c), newTrained(c)
		cache := m.NewCache()
		text := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
		passes := append(otherPasses(m),
			pass{"Model.Generate", func() { nn.Take(m.Generate(tensor.NewRNG(6), text[7:12], nil), 2) }},
			pass{"another range of the cache", func() { nn.Take(cache.Generate(tensor.NewRNG(6), text[20:25], nil), 2) }})
		prompt, n := text[:c.T-4], c.T
		want, logits := byHand(ref, tensor.NewRNG(3), prompt, n, nil, c.T/2)
		for _, way := range []struct {
			name string
			gen  func() iter.Seq[uint16]
		}{
			{"Cache.Generate", func() iter.Seq[uint16] { return cache.Generate(tensor.NewRNG(3), prompt, nil) }},
			{"Model.Generate", func() iter.Seq[uint16] { return m.Generate(tensor.NewRNG(3), prompt, nil) }},
		} {
			for _, p := range passes {
				p.run() // before the prompt too
				drawsAsByHand(t, fmt.Sprintf("%s: %s, with %s between two ids", kind(c), way.name, p.name), m, among(way.gen(), p), want, logits)
			}
		}
		nn.Take(cache.Generate(tensor.NewRNG(3), prompt, nil), 1)
		for _, p := range passes[:len(passes)-1] {
			if p.run(); cache.Held(prompt) != len(prompt)-1 {
				t.Errorf("%s: after %s the cache holds %d of its prompt", kind(c), p.name, cache.Held(prompt))
			}
		}
	}
}

// TestCacheAfterAPanic: a range that panics leaves the cache right, holding
// what its prompt shares with the text before, and the next range draws from
// the logits of the model left alone, to the bit. The prompt panics on an id
// outside [0, V), before any block runs; and in the third block, whose Rotary
// is another head's, once two blocks have taken its rows: those rows are not
// held, though two blocks have them.
func TestCacheAfterAPanic(t *testing.T) {
	for _, c := range []Config{rope(cacheConfig(3)), rope(grouped(cacheConfig(3), 2))} {
		m, ref := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
		cache := m.NewCache()
		text := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
		next := append(slices.Clone(text[:6]), (text[6]+1)%uint16(c.V), 3, 4) // 6 ids of text, and others
		first := func(prompt []uint16) { nn.Take(cache.Generate(tensor.NewRNG(1), prompt, nil), 1) }
		attn := m.Blocks[2].Attn
		good := attn.Rotary
		for _, bad := range []struct {
			name, message string
			run           func()
		}{
			{"an id outside [0, V)", "nn: ", func() { first(append(slices.Clone(text[:8]), uint16(c.V))) }},
			{"a panic in the third block", "nn: Attention.Extend", func() {
				attn.Rotary = nn.NewRotary(2 * c.D)
				defer func() { attn.Rotary = good }()
				first(text[:12])
			}},
		} {
			first(text[:8])
			testutil.MustPanicWith(t, bad.name, bad.message, bad.run)
			if got := cache.Held(text); got != 8 {
				t.Errorf("%s: after %s the cache holds %d ids, want the 8 before it", kind(c), bad.name, got)
			}
			for _, prompt := range [][]uint16{text[:12], next} {
				want, logits := byHand(ref, tensor.NewRNG(3), prompt, 3, nil, c.T/2)
				drawsAsByHand(t, fmt.Sprintf("%s: a prompt of %d after %s", kind(c), len(prompt), bad.name),
					m, cache.Generate(tensor.NewRNG(3), prompt, nil), want, logits)
			}
		}
	}
}

// TestCacheReset: the weights are those of NewCache or of the last Reset. An
// optimizer's step moves them, a Merge rounds them and a Grow adds rows to the
// tables, and after a Reset the cache draws what the changed model draws, to
// the bit. After the step without a Reset it does not: it holds the old
// weights' rows and head. That the test sees shows what the contract is for.
func TestCacheReset(t *testing.T) {
	base := cacheConfig(2)
	for _, tt := range []struct {
		name   string
		c      Config
		change func(m *Model)
		stale  bool // whether the cache must be seen to be wrong without a Reset
	}{
		{"a step", base, step, true},
		{"a step, untied", untied(base), step, true},
		{"a step, with a LoRA", lora(base, 3), step, true},
		{"Merge", lora(base, 3), (*Model).Merge, false},
		{"Grow", base, func(m *Model) { m.Grow(3) }, false},
		{"Grow, untied", untied(base), func(m *Model) { m.Grow(3) }, false},
	} {
		m, ref := newTrained(tt.c), newTrained(tt.c)
		cache := m.NewCache()
		prompt := testutil.RandomText(tensor.NewRNG(2), 9, tt.c.V)
		nn.Take(cache.Generate(tensor.NewRNG(3), prompt, nil), 4)
		tt.change(m)
		tt.change(ref)
		want, logits := byHand(ref, tensor.NewRNG(3), prompt, 2*tt.c.T, nil, tt.c.T/2)
		if tt.stale {
			for range cache.Generate(tensor.NewRNG(3), prompt, nil) {
				if testutil.SameBits(m.z.Data, logits[0]) {
					t.Errorf("%s: without a Reset the logits are the changed model's: the test cannot tell", tt.name)
				}
				break
			}
		}
		cache.Reset()
		if got := cache.Held(prompt); got != 0 {
			t.Errorf("%s: after Reset the cache holds %d ids", tt.name, got)
		}
		drawsAsByHand(t, tt.name+", after Reset", m, cache.Generate(tensor.NewRNG(3), prompt, nil), want, logits)
	}
}

// step takes one step of AdamW on m, on two windows of a random text, which
// moves every weight.
func step(m *Model) {
	ids, ends := batch(4, m.Config, 2)
	m.ZeroGrad()
	m.LossGrad(ids, ends)
	optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0).Step(0.01)
}

// TestCacheKeepsTheHead: Hᵀ is made by NewCache and by Reset, and by no
// Generate (D3). An untied head enters the logits through Hᵀ alone, so once its
// weights change, a cache goes on with the old logits, to the bit, from its
// first range on, and a Reset brings the new ones. Model.Generate, which makes
// Hᵀ at each range, has them at once.
func TestCacheKeepsTheHead(t *testing.T) {
	c := untied(cacheConfig(2))
	m, old, changed := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	double := func(m *Model) {
		for i := range m.Head.W.Data {
			m.Head.W.Data[i] *= 2
		}
	}
	prompt := testutil.RandomText(tensor.NewRNG(2), 9, c.V)
	cache := m.NewCache()
	double(m)
	double(changed)
	before, beforeZ := byHand(old, tensor.NewRNG(3), prompt, 4, nil, c.T/2)
	after, afterZ := byHand(changed, tensor.NewRNG(3), prompt, 4, nil, c.T/2)
	gen := cache.Generate(tensor.NewRNG(3), prompt, nil)
	drawsAsByHand(t, "the first range, NewCache's head", m, gen, before, beforeZ)
	cache.Reset()
	drawsAsByHand(t, "after Reset, the head as it is", m, cache.Generate(tensor.NewRNG(3), prompt, nil), after, afterZ)
	drawsAsByHand(t, "Model.Generate, the head as it is", m, m.Generate(tensor.NewRNG(3), prompt, nil), after, afterZ)
}

// TestCacheGenerateContract: the prompt is copied when Generate is called, a
// range draws one number an id, and none after the id at which the caller
// stops, and a second range starts again after the prompt, drawing from the
// generator where the first left it: Model.Generate's contract, as
// TestGenerate holds it. So it is after a prompt that fills the window too,
// which the first range has then shifted.
func TestCacheGenerateContract(t *testing.T) {
	c := sharp(2)
	m, ref := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
	cache := m.NewCache()
	const k = 4
	for _, n := range []int{3, c.T} {
		text := testutil.RandomText(tensor.NewRNG(2), n, c.V)
		prompt, rng := slices.Clone(text), tensor.NewRNG(5)
		gen := cache.Generate(rng, prompt, nil)
		prompt[2] = (prompt[2] + 1) % uint16(c.V)
		want, logits := byHand(ref, tensor.NewRNG(5), text, k, nil, c.T/2)
		drawsAsByHand(t, fmt.Sprintf("the prompt of %d as it was", n), m, gen, want, logits)
		if a, b := rng.Float64(), testutil.RNGAfter(5, k).Float64(); a != b {
			t.Errorf("after a prompt of %d and a break at %d ids the generator gives %v, want %v", n, k, a, b)
		}
		want, logits = byHand(ref, testutil.RNGAfter(5, k+1), text, 3*c.T, nil, c.T/2)
		drawsAsByHand(t, fmt.Sprintf("a second range after the prompt of %d", n), m, gen, want, logits)
	}

	rng := tensor.NewRNG(5)
	testutil.MustPanicWith(t, "no prompt", "gpt: Cache.Generate: a prompt of 0 ids", func() { cache.Generate(rng, nil, nil) })
	testutil.MustPanicWith(t, "the zero sampler", "gpt: Cache.Generate: topp = 0,", func() {
		cache.Generate(rng, []uint16{1}, &nn.Sampler{})
	})
}

// TestCacheMemory: NewCache allocates 2·L·T·G·d_h float32s, to 2%, beside the
// model's Hᵀ, and a turn, a new prompt after a cache has run one as long,
// allocates no tensor: fewer bytes than the rows that it runs hold in one
// activation. Nor does a range of Model.Generate after the first, which made
// the model's own cache.
func TestCacheMemory(t *testing.T) {
	const rows = 64
	for _, c := range []Config{allocConfig(256, 2), grouped(allocConfig(256, 2), 1)} {
		m := New(c, tensor.NewRNG(1))
		m.transposeHead() // its buffer, out of the count
		var cache *Cache
		_, bytes := testutil.LeastAllocated(3, 1, func() { cache = m.NewCache() })
		_, cols := c.KV()
		if want := float64(4 * 2 * c.L * c.T * cols); !(math.Abs(bytes-want) <= 0.02*want) {
			t.Errorf("%s: NewCache allocates %.0f bytes, want 2·L·T·G·d_h float32s, %.0f", kind(c), bytes, want)
		}
		prompt := testutil.RandomText(tensor.NewRNG(2), 128+rows, c.V)
		rng, s := tensor.NewRNG(3), nn.Plain()
		turn := func() {
			prompt[128] = (prompt[128] + 1) % uint16(c.V) // so that 128 ids are held
			for range cache.Generate(rng, prompt, s) {
				break
			}
		}
		turn()
		allocs, bytes := testutil.LeastAllocated(3, 5, turn)
		if got := cache.Held(append(slices.Clone(prompt[:128]), prompt[128]+1)); got != 128 {
			t.Fatalf("%s: a turn finds %d ids held, want 128", kind(c), got)
		}
		noTensor(t, kind(c)+", a turn", allocs, bytes, c, 1, rows)

		own := func() { nn.Take(m.Generate(rng, prompt, s), 1) }
		own()
		allocs, bytes = testutil.LeastAllocated(3, 5, own)
		noTensor(t, kind(c)+", a range of Model.Generate", allocs, bytes, c, 1, rows)
	}
}

// firstShapes are the cells of BenchmarkFirstID: the wider M, and GPT-2's shape
// under LLM_LONG, at derivation 2's numbers of ids held and new.
var firstShapes = []struct {
	name       string
	c          Config
	held, news []int
	long       bool
}{
	{"M", wideM, []int{0, 64, 192}, []int{8, 32, 64}, false},
	{"GPT-2", gpt2Shape, []int{0, 256, 512, 900}, []int{8, 32, 64, 128, 256, 512}, true},
}

// BenchmarkFirstID times the wait for the first id of a prompt (step 1 and
// derivation 2 of tasks/13-conversation.md), from the call to the id, the draw
// included, plain, for each number of ids that a cache holds of it and of new
// ids after them:
//   - kept: Cache.Generate, which runs the new ids alone. The first new id is
//     another one at each iteration, so that no more are held
//   - again: Model.Generate, which makes Hᵀ and runs the whole prompt: what a
//     turn of a conversation costs without a cache
//
// in ms, the median of the iterations, since a few waits that the machine's
// other work made longer would move a mean of few. Cells of more than T ids are
// left out. GPT-2's shape runs only under LLM_LONG (about a minute at 5
// iterations a cell):
//
//	LLM_LONG=1 go test -run '^$' -bench FirstID -benchtime 5x ./internal/gpt
func BenchmarkFirstID(b *testing.B) {
	for _, s := range firstShapes {
		b.Run(s.name, func(b *testing.B) {
			if s.long {
				testutil.LongExperiment(b)
			}
			m := New(s.c, tensor.NewRNG(1))
			cache := m.NewCache()
			text := testutil.RandomText(tensor.NewRNG(2), s.c.T, s.c.V)
			sampler, rng := nn.Plain(), tensor.NewRNG(3)
			for _, held := range s.held {
				for _, n := range s.news {
					if held+n > s.c.T {
						continue
					}
					prompt := slices.Clone(text[:held+n])
					run := func(b *testing.B, turn func()) {
						var waits []float64
						for b.Loop() {
							start := time.Now()
							turn()
							waits = append(waits, ms(time.Since(start)))
						}
						slices.Sort(waits)
						b.ReportMetric(waits[len(waits)/2], "median-ms")
					}
					b.Run(fmt.Sprintf("held=%d/new=%d/kept", held, n), func(b *testing.B) {
						turn := func() {
							prompt[held] = (prompt[held] + 1) % uint16(s.c.V)
							nn.Take(cache.Generate(rng, prompt, sampler), 1)
						}
						turn()
						turn()
						if got := len(m.pos); got != n {
							b.Fatalf("a turn ran %d rows, want %d", got, n)
						}
						run(b, turn)
					})
					b.Run(fmt.Sprintf("held=%d/new=%d/again", held, n), func(b *testing.B) {
						run(b, func() { nn.Take(m.Generate(rng, prompt, sampler), 1) })
					})
				}
			}
		})
	}
}
