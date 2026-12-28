package symmetry

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// Step 7 of tasks/12c-symmetry.md on phase 8's three seeds of one recipe
// (D10, derivation 11): base10, seed2 and seed3 aligned modulo the symmetries
// of Alignment, their distance and the loss along the straight path between
// them before and after, beside a symmetry planted in base10 and the
// alignment of two inits, the null. The weights are read, not trained (D6).

// seedPositions is how many of base10's positions of val the path scores:
// the first of its log's, at the log's stride.
const seedPositions = 1 << 16

// seedAlphas are the path's 11 points α, from a to T(b).
var seedAlphas = []float64{0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1}

// seedFiles are phase 8's three seeds, 1, 2 and 3, of base10's recipe.
var seedFiles = []string{"base10", "seed2", "seed3"}

// seedGroup is a group of a net's tensors that step 7 weighs on its own.
type seedGroup struct {
	name string
	of   func(n *net) [][]float64
}

// blockTensors returns the tensors that pick chooses from every block of n.
func blockTensors(n *net, pick func(b *netBlock) [][]float64) [][]float64 {
	var xs [][]float64
	for k := range n.blocks {
		xs = append(xs, pick(&n.blocks[k])...)
	}
	return xs
}

// seedGroups are the groups: C (and an untied head), P, attention (Proj and
// Out with their biases), the MLP (Fc₁ and Fc₂ with theirs), the norms, each
// head's values ([W_V; b_V] and its rows of Out) and scores ([W_Q; b_Q] and
// [W_K; b_K]) over all heads, and everything.
var seedGroups = []seedGroup{
	{"C", func(n *net) [][]float64 { return [][]float64{n.tok, n.head} }},
	{"P", func(n *net) [][]float64 { return [][]float64{n.pos} }},
	{"attention", func(n *net) [][]float64 {
		return blockTensors(n, func(b *netBlock) [][]float64 { return [][]float64{b.proj, b.projB, b.out, b.outB} })
	}},
	{"MLP", func(n *net) [][]float64 {
		return blockTensors(n, func(b *netBlock) [][]float64 { return [][]float64{b.fc1, b.fc1B, b.fc2, b.fc2B} })
	}},
	{"norms", func(n *net) [][]float64 {
		return append(blockTensors(n, func(b *netBlock) [][]float64 { return [][]float64{b.ln1[0], b.ln1[1], b.ln2[0], b.ln2[1]} }), n.lnf[0], n.lnf[1])
	}},
	{"values", func(n *net) [][]float64 { v, _ := headParts(n); return v }},
	{"scores", func(n *net) [][]float64 { _, s := headParts(n); return s }},
	{"all", func(n *net) [][]float64 { return n.tensors() }},
}

// matrixGroups are the groups whose init is drawn at random, so that two
// seeds' inits are independent: the floor of prediction 5 is theirs.
var matrixGroups = []string{"C", "P", "attention", "MLP", "values", "scores"}

// headParts returns each head's values and scores as one vector each, block
// by block and head by head.
func headParts(n *net) (values, scores [][]float64) {
	l := n.layout()
	for _, b := range n.blocks {
		for h := range n.c.Heads {
			cols := func(col int) []float64 { return columns(b.proj, b.projB, l, col+h*l.dh) }
			values = append(values, slices.Concat(cols(2*l.d), b.out[h*l.dh*l.d:(h+1)*l.dh*l.d]))
			scores = append(scores, slices.Concat(cols(0), cols(l.d)))
		}
	}
	return values, scores
}

// near is what two lists of tensors of one shape say of each other: ⟨a, b⟩,
// ‖a‖², ‖b‖² and ‖a − b‖².
type near struct{ ab, aa, bb, dd float64 }

// nearOf returns xs and ys's near.
func nearOf(xs, ys [][]float64) near {
	var n near
	for i, x := range xs {
		for j, a := range x {
			b := ys[i][j]
			n.ab, n.aa, n.bb, n.dd = n.ab+a*b, n.aa+a*a, n.bb+b*b, n.dd+(a-b)*(a-b)
		}
	}
	return n
}

// r returns the relative distance ‖a − b‖/√(‖a‖² + ‖b‖²): 1 for unrelated
// weights, 0 for the same.
func (n near) r() float64 { return math.Sqrt(n.dd / (n.aa + n.bb)) }

// s returns the similarity 2⟨a, b⟩/(‖a‖² + ‖b‖²) = 1 − r².
func (n near) s() float64 { return 2 * n.ab / (n.aa + n.bb) }

// groupNear returns each group's near of a and b, by name.
func groupNear(a, b *net) map[string]near {
	m := map[string]near{}
	for _, g := range seedGroups {
		m[g.name] = nearOf(g.of(a), g.of(b))
	}
	return m
}

// scorer is a model's loss on val positions, on the CPU or the GPU.
type scorer interface {
	Loss(ids []uint16, pos []int) float64
}

// pather scores the straight path between two models of one shape, through
// a model of its own whose weights it sets, and on the GPU when there is one.
type pather struct {
	mid  *gpt.Model
	dev  scorer
	ids  []uint16
	pos  []int
	done func()
}

// newPather returns a pather for models of the shape c, scoring pos of ids.
func newPather(t *testing.T, ctx *gpu.Context, c gpt.Config, ids []uint16, pos []int) *pather {
	t.Helper()
	p := &pather{mid: gpt.New(c, tensor.NewRNG(1)), ids: ids, pos: pos, done: func() {}}
	p.dev = p.mid
	if ctx != nil {
		g, err := gpu.NewModel(ctx, p.mid)
		if err != nil {
			t.Fatal(err)
		}
		p.dev, p.done = g, g.Release
	}
	return p
}

// path returns L(α) at seedAlphas of (1 − α)·a + α·b, each weight summed in
// float64 and rounded to float32, so that α = 0 and 1 give a's and b's bits.
func (p *pather) path(a, b *gpt.Model) []float64 {
	pa, pb, pm := a.Params(), b.Params(), p.mid.Params()
	var losses []float64
	for _, alpha := range seedAlphas {
		for i, q := range pm {
			for j := range q.W.Data {
				q.W.Data[j] = float32((1-alpha)*float64(pa[i].W.Data[j]) + alpha*float64(pb[i].W.Data[j]))
			}
		}
		losses = append(losses, p.dev.Loss(p.ids, p.pos))
	}
	return losses
}

// barrier returns the largest L(α) − ((1 − α)·L(0) + α·L(1)) of a path, and
// its α.
func barrier(losses []float64) (b, at float64) {
	b = math.Inf(-1)
	last := losses[len(losses)-1]
	for i, alpha := range seedAlphas {
		if x := losses[i] - ((1-alpha)*losses[0] + alpha*last); x > b {
			b, at = x, alpha
		}
	}
	return b, at
}

// clone returns a copy of m: a model of its shape with its weights.
func clone(m *gpt.Model) *gpt.Model {
	c := gpt.New(m.Config, tensor.NewRNG(1))
	for i, p := range c.Params() {
		copy(p.W.Data, m.Params()[i].W.Data)
	}
	return c
}

// seedRun is one of phase 8's seeds: its model at its last step and at its
// init, drawn again from its recipe's seed, and the rates of its steps.
type seedRun struct {
	name        string
	r           recipe.Recipe
	end, init   *gpt.Model
	nEnd, nInit *net
	rates       []float32
}

// loadSeeds returns phase 8's three seeds and base10's corpus, or skips t
// without them, naming the file. It fails t unless the three recipes differ
// in their seeds alone and run at dropout 0.
func loadSeeds(t *testing.T) ([]seedRun, *recipe.Corpus, []int) {
	t.Helper()
	var runs []seedRun
	var corpus *recipe.Corpus
	var val []int
	for i, name := range seedFiles {
		x, c, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, name+".ckpt"), testutil.DataDir)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		r := x.Recipe
		if i == 0 {
			corpus, val = c, x.Val
		} else {
			want := runs[0].r
			want.Seed = r.Seed
			if r != want {
				t.Fatalf("%s's recipe %+v, want base10's %+v but for its seed", name, r, runs[0].r)
			}
		}
		if r.Dropout != 0 {
			t.Fatalf("%s: dropout %v, want 0", name, r.Dropout)
		}
		end := x.Model.(*gpt.Model)
		fresh := recipe.New(r, c)
		init := fresh.Model.(*gpt.Model)
		run := seedRun{name: name, r: r, end: end, init: init, nEnd: readNet("test", end), nInit: readNet("test", init)}
		for step := range x.TC.From.Step {
			run.rates = append(run.rates, fresh.TC.LR(step))
		}
		runs = append(runs, run)
	}
	if !slices.IsSorted(val) || len(val) < seedPositions {
		t.Fatalf("base10's val: %d positions, sorted %v; want ≥ %d, sorted", len(val), slices.IsSorted(val), seedPositions)
	}
	return runs, corpus, val[:seedPositions]
}

// unigram returns the loss on pos of the unigram counted on c's train
// positions, add-one smoothed.
func unigram(c *recipe.Corpus, pos []int) float64 {
	v := c.Tok.Size()
	counts := make([]float64, v)
	var total float64
	for _, run := range c.Split.Train.Runs() {
		for _, id := range c.IDs[run.Lo:run.Hi] {
			counts[id]++
		}
		total += float64(run.Hi - run.Lo)
	}
	var loss float64
	for _, p := range pos {
		loss -= math.Log((counts[c.IDs[p]] + 1) / (total + float64(v)))
	}
	return loss / float64(len(pos))
}

// logNear logs each group's r and s before and after an alignment.
func logNear(t *testing.T, before, after map[string]near) {
	t.Helper()
	t.Logf("  %-9s %9s %9s   %9s %9s", "group", "r before", "s before", "r after", "s after")
	for _, g := range seedGroups {
		b, a := before[g.name], after[g.name]
		t.Logf("  %-9s %9.4f %+9.4f   %9.4f %+9.4f", g.name, b.r(), b.s(), a.r(), a.s())
	}
}

// logAlign logs an alignment's sweeps, trace and time.
func logAlign(t *testing.T, al Alignment, took time.Duration) {
	t.Helper()
	t.Logf("  %d sweeps in %v; ⟨a, T(b)⟩ by assignment %s", al.Sweeps, took.Round(time.Millisecond), testutil.FormatRow(" %.5g", al.Trace))
}

// logStarts climbs from each of Align's two starts, logs where each ends
// (its sweeps, ⟨a, T(b)⟩, the share of its stream that is start 0's, and each
// matrix group's s) and returns the two ends. It fails t unless they are the
// ends that al, Align's, recorded.
func logStarts(t *testing.T, al Alignment, na, nb *net) [2]Alignment {
	t.Helper()
	var ends [2]Alignment
	for k, start := range na.starts(nb) {
		ends[k] = climb(na, nb, start, alignSweeps)
	}
	if !slices.Equal(al.Starts, []float64{ends[0].end(), ends[1].end()}) {
		t.Errorf("Align's starts ended at %v, climb's at %v and %v", al.Starts, ends[0].end(), ends[1].end())
	}
	for k, e := range ends {
		near := groupNear(na, e.apply(nb))
		var row string
		for _, g := range matrixGroups {
			row += fmt.Sprintf(" %s %+.4f", g, near[g].s())
		}
		t.Logf("  start %d: %d sweeps, ⟨a, T(b)⟩ %.6g, %.4f of the stream as start 0's; s:%s",
			k, e.Sweeps, e.end(), sameShare(e.Stream, ends[0].Stream), row)
	}
	return ends
}

// sameShare returns the share of i where a[i] = b[i].
func sameShare(a, b []int) float64 {
	var n int
	for i := range a {
		if a[i] == b[i] {
			n++
		}
	}
	return float64(n) / float64(len(a))
}

// logPath logs a path's losses and its barrier.
func logPath(t *testing.T, name string, losses []float64) {
	t.Helper()
	b, at := barrier(losses)
	t.Logf("  %-7s L(α):%s; barrier %+.4f at α = %.1f", name, testutil.FormatRow(" %.4f", losses), b, at)
}

// agreement returns the share of i where a[i] = c[b[i]]: T₁₃ against T₂₃∘T₁₂.
func agreement(a, b, c []int) float64 {
	var n int
	for i, j := range b {
		if a[i] == c[j] {
			n++
		}
	}
	return float64(n) / float64(len(a))
}

// TestSeedsModulo: phase 8's three seeds aligned (step 7, D10, derivation
// 11). It asserts the planted case's known answers at full scale, and logs
// the rest beside prediction 1 to 8 of step 7's Results, and where each of
// Align's two starts ends beside the second start's predictions.
func TestSeedsModulo(t *testing.T) {
	testutil.LongExperiment(t)
	start := time.Now()
	runs, corpus, pos := loadSeeds(t)
	c := runs[0].end.Config
	t.Logf("loaded in %v: %+v; %d positions of base10's val; ln V = %.4f, the unigram's loss %.4f",
		time.Since(start).Round(time.Second), c, len(pos), math.Log(float64(c.V)), unigram(corpus, pos))
	ctx := gputest.OrNil(t)
	p := newPather(t, ctx, c, corpus.IDs, pos)
	defer p.done()
	var befores, afters [][]float64
	var names []string

	// 1. The planted case.
	a := runs[0].end
	b := clone(a)
	s := randomAlignment(tensor.NewRNG(7), c)
	s.Apply(b)
	begin := time.Now()
	al := Align(a, b)
	took := time.Since(begin)
	t.Logf("planted: base10 and its image under a random symmetry")
	logAlign(t, al, took)
	logStarts(t, al, runs[0].nEnd, readNet("test", b))
	if !inverts(al, s) {
		t.Errorf("planted: the permutations are not the inverses of the symmetry's")
	}
	before := p.path(a, b)
	moved := clone(b)
	al.Apply(moved)
	after := p.path(a, moved)
	checkUndone(t, "  planted", runs[0].nEnd, readNet("test", moved))
	logPath(t, "before", before)
	logPath(t, "after", after)
	for i, l := range after {
		if !(math.Abs(l-after[0]) <= 1e-5) {
			t.Errorf("planted: L(%.1f) = %.7f after alignment, want within 10⁻⁵ of L(0) = %.7f", seedAlphas[i], l, after[0])
		}
	}
	names, befores, afters = append(names, "planted"), append(befores, before), append(afters, after)

	// 2. The null: the inits of seeds 1 and 2.
	t.Logf("null: the inits of seeds 1 and 2")
	begin = time.Now()
	al = Align(runs[0].init, runs[1].init)
	logAlign(t, al, time.Since(begin))
	logStarts(t, al, runs[0].nInit, runs[1].nInit)
	null := groupNear(runs[0].nInit, al.apply(runs[1].nInit))
	logNear(t, groupNear(runs[0].nInit, runs[1].nInit), null)

	// 3. The init's share of each run.
	t.Logf("the init's share c = ⟨θ_T, θ_0⟩/‖θ_0‖², decay alone %.4f:", math.Sqrt(Shrink(runs[0].rates, runs[0].r.WD)))
	share := map[string]map[string]float64{}
	for _, r := range runs {
		share[r.name] = map[string]float64{}
		var row string
		for _, g := range matrixGroups {
			n := nearOf(seedGroupOf(g).of(r.nEnd), seedGroupOf(g).of(r.nInit))
			share[r.name][g] = n.ab / n.bb
			row += fmt.Sprintf(" %s %.4f", g, n.ab/n.bb)
		}
		t.Logf("  %-6s%s", r.name, row)
	}

	// 4. The pairs of seeds.
	pairs := [][2]int{{0, 1}, {0, 2}, {1, 2}}
	var als []Alignment
	for _, pr := range pairs {
		ra, rb := runs[pr[0]], runs[pr[1]]
		name := ra.name + "–" + rb.name
		t.Logf("%s", name)
		begin = time.Now()
		al := Align(ra.end, rb.end)
		logAlign(t, al, time.Since(begin))
		ends := logStarts(t, al, ra.nEnd, rb.nEnd)
		als = append(als, al)
		aligned := al.apply(rb.nEnd)
		groups := groupNear(ra.nEnd, aligned)
		logNear(t, groupNear(ra.nEnd, rb.nEnd), groups)
		t.Logf("  %-9s %9s %9s %9s %9s %9s", "group", "ρ", "floor r²", "r²", "s", "null s")
		for _, g := range matrixGroups {
			x0, y0 := nearOf(seedGroupOf(g).of(ra.nInit), seedGroupOf(g).of(rb.nInit)), groups[g]
			ca, cb := share[ra.name][g], share[rb.name][g]
			rho := (ca*ca*x0.aa + cb*cb*x0.bb) / (y0.aa + y0.bb)
			t.Logf("  %-9s %9.4f %9.4f %9.4f %+9.4f %+9.4f", g, rho, rho*(1-null[g].s()), y0.r()*y0.r(), y0.s(), null[g].s())
		}
		va, sa := headParts(ra.nEnd)
		vb, sb := headParts(aligned)
		var vs, ss []float64
		for h := range va {
			vs = append(vs, nearOf([][]float64{va[h]}, [][]float64{vb[h]}).s())
			ss = append(ss, nearOf([][]float64{sa[h]}, [][]float64{sb[h]}).s())
		}
		v0, v1, v2 := quantiles(vs)
		s0, s1, s2 := quantiles(ss)
		t.Logf("  each head's s: values %.3f / %.3f / %.3f, scores %.3f / %.3f / %.3f (least / median / largest); heads matched %v",
			v0, v1, v2, s0, s1, s2, al.Heads)
		moved := clone(rb.end)
		al.Apply(moved)
		before, after := p.path(ra.end, rb.end), p.path(ra.end, moved)
		logPath(t, "before", before)
		logPath(t, "after", after)
		if !slices.Equal(ends[1].Stream, ends[0].Stream) {
			moved1 := clone(rb.end)
			ends[1].Apply(moved1)
			logPath(t, "start 1", p.path(ra.end, moved1))
		}
		names, befores, afters = append(names, name), append(befores, before), append(afters, after)
	}

	// 5. Cycle consistency: T₁₃ against T₂₃∘T₁₂, chance 1/n.
	t12, t13, t23 := als[0], als[1], als[2]
	t.Logf("cycle consistency (chance 1/%d for the stream, 1/%d for heads, 1/%d for units):", c.D, c.Heads, 4*c.D)
	t.Logf("  stream %.4f", agreement(t13.Stream, t12.Stream, t23.Stream))
	for l := range c.L {
		t.Logf("  block %d: heads %.2f, units %.4f", l, agreement(t13.Heads[l], t12.Heads[l], t23.Heads[l]), agreement(t13.Units[l], t12.Units[l], t23.Units[l]))
	}

	testutil.DrawChart(t, "seeds-path", func(w io.Writer) error {
		var series []plot.Series
		for i, n := range names {
			series = append(series, plot.Series{Name: n + ", before", Y: befores[i]}, plot.Series{Name: n + ", after", Y: afters[i]})
		}
		return plot.Lines(w, "S's loss along the straight path between two runs", "α", "val loss (nats)", seedAlphas, series)
	})
	t.Logf("in all %v", time.Since(start).Round(time.Second))
}

// seedGroupOf returns the group of seedGroups named name.
func seedGroupOf(name string) seedGroup {
	i := slices.IndexFunc(seedGroups, func(g seedGroup) bool { return g.name == name })
	return seedGroups[i]
}
