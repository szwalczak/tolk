package gpt

import (
	"fmt"
	"iter"
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of a cache that rolls: step 12 and derivation 9 of
// tasks/11-modern.md.

// weightsOf are pointers to the W.Data of every parameter of m, the slices
// that testutil.Floor swaps for their nudged copies.
func weightsOf(m *Model) []*[]float32 {
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	return ws
}

// floorOf is testutil.Floor of run over every weight of m, nudged from seed 3:
// run's outputs and their Δ.
func floorOf(m *Model, run func() []float32) ([]float32, float64) {
	ws := weightsOf(m)
	return testutil.Floor(ws, testutil.Nudged(ws, 3), run)
}

// banded returns the logits of every row of ids (len(ids)×V) by a pass over
// the whole text in which row i of every layer attends to the rows
// max(0, i − T + 1) … i of that layer, each at its position in the text, i:
// derivation 9's band of width T, which Roll computes past T, for a model of
// c.Pos "rope". ids may be longer than T. Every layer but attention's heads is
// the model's own, run on all the rows at once, since none of them reads T:
// the norms, Proj with the Rotary from position 0, Out, the MLP, the skips
// and the head. The heads are written here, in float64, each output rounded
// once: for row i, head h and its group g of keys and values,
//
//	s_j = q_i·k_j / √d_h,   a = softmax(s) over the band,   o_i = Σ_j a_j·v_j
//
// It runs passes of the model, so no range of Roll or Generate may be running.
func banded(m *Model, ids []uint16) *tensor.Tensor {
	c := m.Config
	n, d, dh := len(ids), c.D, c.D/c.Heads
	groups, kv := c.KV()
	w, r := d+2*kv, c.Heads/groups // Z's columns, and the heads of a group
	x := m.Tok.Forward(m.ints(ids), 1)
	for _, b := range m.Blocks {
		z := b.Attn.Proj.Forward(b.LN1.Forward(x, true))
		b.Attn.Rotary.Forward(z, d+kv, n, 0) // row i at position i
		o := tensor.New(n, d)
		for i := range n {
			lo := max(0, i-c.T+1)
			s := make([]float64, i-lo+1)
			for h := range c.Heads {
				q := z.Data[i*w+h*dh : i*w+(h+1)*dh]
				k0, v0 := d+(h/r)*dh, d+kv+(h/r)*dh
				top := math.Inf(-1)
				for j := lo; j <= i; j++ {
					var dot float64
					for p, k := range z.Data[j*w+k0 : j*w+k0+dh] {
						dot += float64(q[p]) * float64(k)
					}
					s[j-lo] = dot / math.Sqrt(float64(dh))
					top = max(top, s[j-lo])
				}
				var sum float64
				for j := range s {
					s[j] = math.Exp(s[j] - top)
					sum += s[j]
				}
				for p := range dh {
					var acc float64
					for j := lo; j <= i; j++ {
						acc += s[j-lo] * float64(z.Data[j*w+v0+p])
					}
					o.Data[i*d+h*dh+p] = float32(acc / sum)
				}
			}
		}
		x = b.rest(x, b.Attn.Out.Forward(o), nil)
	}
	m.transposeHead()
	return m.head(m.Norm.Forward(x, true))
}

// windowed returns, for each row i of ids, the last row of Forward over the
// window of the last T ids up to it, ids[max(0, i − T + 1) : i + 1], one
// after the other: Sample's logits of the id after row i.
func windowed(m *Model, ids []uint16) []float32 {
	v := m.Config.V
	var out []float32
	for i := range ids {
		win := ids[max(0, i-m.Config.T+1) : i+1]
		out = append(out, m.Forward(win, len(win)).Data[(len(win)-1)*v:]...)
	}
	return out
}

// rolled ranges over gen for n ids and returns them, each with a copy of the
// logits it was drawn from: m's buffer as it stands when gen yields the id.
func rolled(m *Model, gen iter.Seq[uint16], n int) (ids []uint16, logits []float32) {
	for id := range gen {
		ids, logits = append(ids, id), append(logits, m.z.Data...)
		if len(ids) == n {
			break
		}
	}
	return ids, logits
}

// rollConfigs are the models of TestRoll: L = 1 to 3 blocks, 1 to 3 heads of
// an even d_h at d = 12, tied and untied, at σ = 1, where every id of a window
// moves the next draw, each with RoPE alone, with RMSNorm and SwiGLU too, and
// with every divisor G < H of the heads as the heads of keys and values.
func rollConfigs() []Config {
	var cs []Config
	for l := 1; l <= 3; l++ {
		for heads := 1; heads <= 3; heads++ {
			for _, untie := range []bool{false, true} {
				base := rope(Config{V: 7, T: 8, D: 12, Heads: heads, L: l, Untied: untie, Std: 1})
				cs = append(cs, base, rms(swiglu(base)))
				for g := 1; g < heads; g++ {
					if heads%g == 0 {
						cs = append(cs, grouped(base, g))
					}
				}
			}
		}
	}
	return cs
}

// TestRoll is Roll's contract (step 12 and derivation 9 of
// tasks/11-modern.md), on the models of rollConfigs, for 4T ids after prompts
// of 1 id, of T − 1 and of T + 3, of which Roll keeps the last T:
//   - while the text fits in T, the ids and their logits are Sample's, to the
//     bit (byHand, a second model of the same seed)
//   - every id's logits lie within 10·Δ of the band's (banded) over the text
//     of the kept prompt and the ids drawn, Δ the band's floor: past T as
//     derivation 9 says, and before it, where the band is the growing window
//   - at L = 1 they lie within 10·Δ of the window's too, Δ the window's
//     floor: the first block sees only distances
//   - at L ≥ 2 the window lies further than 10·Δ from them, at the band's Δ:
//     the band holds what the deeper rows keep, so the test tells the two
//     apart
//
// The worst ratio of a difference to its floor is logged.
func TestRoll(t *testing.T) {
	var worstBand, worstWindow, nearest float64 = 0, 0, math.Inf(1)
	for _, c := range rollConfigs() {
		m, ref := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
		text := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
		for _, l := range []int{1, c.T - 1, c.T + 3} {
			name := fmt.Sprintf("L = %d, %d heads, untied %t, %s, a prompt of %d", c.L, c.Heads, c.Untied, options(c), l)
			n := 4 * c.T
			ids, logits := rolled(m, m.Roll(tensor.NewRNG(3), text[:l], nil), n)
			fits := max(c.T-l, 0) + 1
			want, wantLogits := byHand(ref, tensor.NewRNG(3), text[:l], fits, nil, c.T/2)
			if !slices.Equal(ids[:fits], want) || !testutil.SameBits(logits[:fits*c.V], slices.Concat(wantLogits...)) {
				t.Errorf("%s: the first %d ids are %v, Sample's %v, or their logits differ", name, fits, ids[:fits], want)
			}

			kept := text[max(l-c.T, 0):l]
			all := slices.Concat(kept, ids[:n-1]) // the last id drawn is no row's input
			rows := func(z []float32) []float32 { return z[(len(kept)-1)*c.V:] }
			band, delta := floorOf(m, func() []float32 { return rows(banded(m, all).Data) })
			diff := testutil.MaxDiff(logits, band)
			worstBand = max(worstBand, diff/delta)
			if !(diff <= testutil.FloorFactor*delta) {
				t.Errorf("%s: Roll's logits lie %.3g from the band's, its floor Δ = %.3g", name, diff, delta)
			}
			if c.L == 1 {
				window, wd := floorOf(m, func() []float32 { return rows(windowed(m, all)) })
				diff := testutil.MaxDiff(logits, window)
				worstWindow = max(worstWindow, diff/wd)
				if !(diff <= testutil.FloorFactor*wd) {
					t.Errorf("%s: at L = 1 Roll's logits lie %.3g from the window's, its floor Δ = %.3g", name, diff, wd)
				}
				continue
			}
			window := rows(windowed(m, all))
			gap := testutil.MaxDiff(logits, window)
			nearest = min(nearest, gap/delta)
			if !(gap > testutil.FloorFactor*delta) {
				t.Errorf("%s: at L = %d the window lies %.3g from Roll's logits, within 10·Δ = %.3g of the band: the test cannot tell them apart", name, c.L, gap, testutil.FloorFactor*delta)
			}
		}
	}
	t.Logf("the worst |Roll − band|/Δ: %.3f; at L = 1 |Roll − window|/Δ: %.3f; at L ≥ 2 the nearest window, in the band's Δ: %.3g", worstBand, worstWindow, nearest)
}

// TestRollAmongPasses: a pass that leaves the model's own cache alone, between
// two ids of a Roll, leaves its ids and their logits as they were, to the bit,
// before T and past it.
func TestRollAmongPasses(t *testing.T) {
	c := rope(cacheConfig(2))
	m := New(c, tensor.NewRNG(1))
	prompt, n := testutil.RandomText(tensor.NewRNG(2), c.T-4, c.V), 2*c.T
	roll := func() iter.Seq[uint16] { return m.Roll(tensor.NewRNG(3), prompt, nil) }
	want, logits := rolled(m, roll(), n)
	for _, p := range otherPasses(m) {
		if ids, z := rolled(m, among(roll(), p), n); !slices.Equal(ids, want) || !testutil.SameBits(z, logits) {
			t.Errorf("with %s between two ids Roll draws %v, want %v, or their logits differ", p.name, ids, want)
		}
	}
}

// TestRollLosses is RollLosses' contract, on the models of rollConfigs: for a
// text of 4T ids, positions 1 … T are Losses', to the bit, and past T each is
// the loss of Roll's logits for the same text, to the bit. The text is Roll's
// own, from a prompt of T ids, so the logits it was drawn from are its rows.
// So RollLosses also lies within the band's floor, as TestRoll holds Roll. A
// text of 2, T and T + 1 ids, which no roll reaches, is Losses' at every
// position, to the bit.
func TestRollLosses(t *testing.T) {
	upTo := func(n int) []int { // the positions 1 … n
		var ps []int
		for p := 1; p <= n; p++ {
			ps = append(ps, p)
		}
		return ps
	}
	for _, c := range rollConfigs() {
		m := New(c, tensor.NewRNG(1))
		name := fmt.Sprintf("L = %d, %d heads, untied %t, %s", c.L, c.Heads, c.Untied, options(c))
		prompt := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
		ids, logits := rolled(m, m.Roll(tensor.NewRNG(3), prompt, nil), 3*c.T)
		text := slices.Concat(prompt, ids)
		want := m.Losses(text, upTo(c.T))
		for k := 1; k < len(ids); k++ { // id k is at position T + k; id 0 at T, Losses' last
			z := tensor.FromSlice(logits[k*c.V:(k+1)*c.V], 1, c.V)
			want = append(want, m.ce.AppendLosses(nil, z, []int{int(ids[k])})...)
		}
		fresh := New(c, tensor.NewRNG(1)) // m's weights, and no pass before: RollLosses makes its own Hᵀ
		if got := fresh.RollLosses(text); !slices.Equal(got, want) {
			t.Errorf("%s: RollLosses %v, want %v", name, got, want)
		}
		for _, n := range []int{2, c.T, c.T + 1} {
			want := m.Losses(text[:n], upTo(n-1))
			if got := m.RollLosses(text[:n]); !slices.Equal(got, want) {
				t.Errorf("%s: RollLosses of %d ids %v, Losses' %v", name, n, got, want)
			}
		}
	}
}

// TestRollPanics: a model of a learned table cannot roll, and Roll and
// RollLosses refuse what Generate and Losses refuse.
func TestRollPanics(t *testing.T) {
	table := New(small(1), tensor.NewRNG(1))
	testutil.MustPanicWith(t, "Roll without RoPE", "gpt: Roll: a model of a learned table of 5 positions, want RoPE", func() {
		table.Roll(tensor.NewRNG(1), []uint16{1}, nil)
	})
	testutil.MustPanicWith(t, "RollLosses without RoPE", "gpt: RollLosses: a model of a learned table", func() {
		table.RollLosses([]uint16{1, 2})
	})
	m := New(rope(Config{V: 7, T: 4, D: 8, Heads: 2, L: 1}), tensor.NewRNG(1))
	testutil.MustPanicWith(t, "Roll, no prompt", "gpt: Roll: a prompt of 0 ids", func() { m.Roll(tensor.NewRNG(1), nil, nil) })
	testutil.MustPanicWith(t, "Roll, the zero sampler", "gpt: Roll: topp = 0,", func() {
		m.Roll(tensor.NewRNG(1), []uint16{1}, &nn.Sampler{})
	})
	testutil.MustPanicWith(t, "RollLosses of one id", "gpt: RollLosses: 1 ids, want at least 2", func() { m.RollLosses([]uint16{1}) })
	testutil.MustPanicWith(t, "RollLosses of an id outside [0, V)", "nn: ", func() { m.RollLosses([]uint16{1, 7}) })
}

// TestRollAllocatesNoTensor: once its window is full, a roll allocates no
// tensor, at the start of a window and T/2 rolls later, at every setting, as
// TestGenerateAllocatesNoTensor holds a step: as often as a pass of one row,
// and fewer bytes than that pass and a row more. The Rotary's table grows by
// a position a roll, as append grows a slice, so it is grown first, past
// every position the test reaches.
func TestRollAllocatesNoTensor(t *testing.T) {
	c := rope(allocConfig(256, 2))
	m := New(c, tensor.NewRNG(1))
	prompt := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
	m.Blocks[0].Attn.Rotary.Table(64 * c.T)
	passAllocs, passBytes := testutil.LeastAllocated(3, 20, func() { m.Forward(prompt[:1], 1) })
	for _, s := range settings() {
		next, stop := iter.Pull(m.Roll(tensor.NewRNG(3), prompt, s))
		next() // the prefill of a full window
		next() // the first roll
		for _, at := range []string{"after the first roll", fmt.Sprintf("%d rolls later", c.T/2)} {
			if at != "after the first roll" {
				for range c.T / 2 {
					next()
				}
			}
			allocs, bytes := testutil.LeastAllocated(3, 10, func() { next() })
			t.Logf("%v, a roll %s: %.0f allocations, %.0f bytes; a pass of one row %.0f, %.0f", s, at, allocs, bytes, passAllocs, passBytes)
			if allocs > passAllocs || !(bytes < passBytes+float64(4*c.D)) {
				t.Errorf("%v, a roll %s: %.0f allocations, %.0f bytes; a pass of one row %.0f, %.0f", s, at, allocs, bytes, passAllocs, passBytes)
			}
		}
		stop()
	}
}

// BenchmarkPastT times an id past T, Generate's shift against Roll (step 12
// of tasks/11-modern.md), at the shapes of sampleShapes with RoPE: S, the
// wider M, and GPT-2's under LLM_LONG. Each starts from a prompt of T random
// ids and times whole cycles of T/2 ids after one cycle untimed:
//   - shift: a prefill of T/2 + 1 rows and T/2 − 1 steps at windows of T/2 + 2
//     to T ids, phase 9's way past T (D7 of tasks/09-inference.md)
//   - roll: T/2 rolls, each a Drop of 1 in every cache and a step at a window
//     of T ids
//
// both with plain draws, and reports ms/id. Sample's window at n = T is
// BenchmarkSample's, and a step at a window of T BenchmarkGenerate's:
//
//	go test -run '^$' -bench PastT ./internal/gpt
func BenchmarkPastT(b *testing.B) {
	for _, s := range sampleShapes {
		b.Run(s.name, func(b *testing.B) {
			if s.long {
				testutil.LongExperiment(b)
			}
			c := rope(s.c)
			m := New(c, tensor.NewRNG(1))
			prompt := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
			cycle := c.T / 2
			for _, way := range []struct {
				name string
				gen  func() iter.Seq[uint16]
			}{
				{"shift", func() iter.Seq[uint16] { return m.Generate(tensor.NewRNG(3), prompt, nil) }},
				{"roll", func() iter.Seq[uint16] { return m.Roll(tensor.NewRNG(3), prompt, nil) }},
			} {
				b.Run(way.name, func(b *testing.B) {
					next, stop := iter.Pull(way.gen())
					defer stop()
					for range 1 + cycle { // the prefill, and a cycle untimed
						next()
					}
					for b.Loop() {
						for range cycle {
							next()
						}
					}
					b.ReportMetric(msPerOp(b)/float64(cycle), "ms/id")
				})
			}
		})
	}
}
