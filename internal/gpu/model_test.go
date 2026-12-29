package gpu

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// modelShape is a small random model of modelShapes, and its batch.
type modelShape struct {
	c    gpt.Config
	b, t int // windows, and their length
	grow int // the rows of c.V that gpt.Model.Grow added to a model of c.V − grow; 0: none
}

// modelShapes are the small random models of step 6's tests: tied and
// untied heads, 1 and 4 heads of attention, 1 to 3 windows of t ≤ T ids,
// and widths and vocabularies that are no multiple of a tile or of a SIMD
// group. The six after the first four have phase 11's options (step 7 of
// tasks/11-modern.md): each alone, then all three, RoPE at d_h = 8 and 6;
// then one head of keys and values for 4 heads of queries, and two with all
// three (step 11 there). The next two are grown by gpt.Model.Grow, three
// rows at the mean of their tables, tied and untied (step 4 of
// tasks/12-finetune.md). The last three have LoRA (step 12 there): at r = 8
// and s = 1, the fine-tune's, grown as it is; at r = 3, where s = 8/3 rounds
// every product it scales, untied with RoPE and two heads of keys and
// values; and at r = 1 on one head.
var modelShapes = []modelShape{
	{gpt.Config{V: 37, T: 16, D: 32, Heads: 4, L: 2}, 3, 16, 0},
	{gpt.Config{V: 37, T: 16, D: 32, Heads: 1, L: 2, Untied: true}, 1, 9, 0},
	{gpt.Config{V: 70, T: 24, D: 24, Heads: 4, L: 3}, 2, 13, 0},
	{gpt.Config{V: 70, T: 24, D: 24, Heads: 1, L: 1, Untied: true}, 3, 24, 0},
	{gpt.Config{V: 37, T: 16, D: 32, Heads: 4, L: 2, Norm: "rms"}, 3, 16, 0},
	{gpt.Config{V: 70, T: 24, D: 24, Heads: 4, L: 3, Act: "swiglu"}, 2, 13, 0},
	{gpt.Config{V: 37, T: 16, D: 32, Heads: 4, L: 2, Untied: true, Pos: "rope"}, 3, 16, 0},
	{allThree(gpt.Config{V: 70, T: 24, D: 24, Heads: 4, L: 3}), 2, 13, 0},
	{gpt.Config{V: 37, T: 16, D: 32, Heads: 4, L: 2, KVHeads: 1}, 3, 16, 0},
	{allThree(gpt.Config{V: 70, T: 24, D: 24, Heads: 4, L: 3, KVHeads: 2}), 2, 13, 0},
	{gpt.Config{V: 40, T: 16, D: 32, Heads: 4, L: 2}, 3, 16, 3},
	{gpt.Config{V: 73, T: 24, D: 24, Heads: 1, L: 1, Untied: true}, 3, 24, 3},
	{gpt.Config{V: 40, T: 16, D: 32, Heads: 4, L: 2, LoRA: 8}, 3, 16, 3},
	{gpt.Config{V: 70, T: 24, D: 24, Heads: 4, L: 3, Untied: true, Pos: "rope", KVHeads: 2, LoRA: 3}, 2, 13, 0},
	{gpt.Config{V: 37, T: 16, D: 32, Heads: 1, L: 2, LoRA: 1}, 1, 9, 0},
}

// base is the Config of s's model before it grows: c, of c.V − grow ids.
func (s modelShape) base() gpt.Config {
	c := s.c
	c.V -= s.grow
	return c
}

// model returns randomModel of s's shape: of s.base(), grown by grow rows at
// the mean of its tables, which keeps randomModel's biases, β and γ.
func (s modelShape) model() *gpt.Model {
	m := randomModel(s.base())
	if s.grow > 0 {
		m.Grow(s.grow)
	}
	return m
}

// name names s for a subtest, at windows of t ids.
func (s modelShape) name(t int) string {
	name := shapeName(s.c, s.b, t)
	if s.grow > 0 {
		name += fmt.Sprintf("_grown%d", s.grow)
	}
	return name
}

// allThree returns c with phase 11's three options, LLaMA's block: RMSNorm,
// SwiGLU and rotary positions (D8 of tasks/11-modern.md).
func allThree(c gpt.Config) gpt.Config {
	c.Norm, c.Act, c.Pos = "rms", "swiglu", "rope"
	return c
}

// shapeName names a shape of modelShapes for a subtest, with its options.
func shapeName(c gpt.Config, b, t int) string {
	name := fmt.Sprintf("V%d_D%d_H%d_L%d_untied%v", c.V, c.D, c.Heads, c.L, c.Untied)
	for _, o := range []string{c.Norm, c.Act, c.Pos} {
		if o != "" {
			name += "_" + o
		}
	}
	if c.KVHeads > 0 {
		name += fmt.Sprintf("_kv%d", c.KVHeads)
	}
	if c.LoRA > 0 {
		name += fmt.Sprintf("_lora%d", c.LoRA)
	}
	return fmt.Sprintf("%s_%dx%d", name, b, t)
}

// weights are pointers to the W.Data of every parameter of m, the slices
// that testutil.Floor swaps for their nudged copies.
func weights(m *gpt.Model) []*[]float32 {
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	return ws
}

// floor is floorOver at seed 3 alone: derivation 6's nudge.
func floor[F float32 | float64](m *gpt.Model, run func() []F) ([]F, float64) {
	return floorOver(m, []uint64{3}, run)
}

// floorOver is testutil.Floor of run over the weights of m, nudged from each
// of seeds in turn: run's outputs and the largest of their Δ, as the bf16
// model's floor takes it (derivation 11 of tasks/11-modern.md).
func floorOver[F float32 | float64](m *gpt.Model, seeds []uint64, run func() []F) (outputs []F, delta float64) {
	ws := weights(m)
	for _, seed := range seeds {
		var d float64
		outputs, d = testutil.Floor(ws, testutil.Nudged(ws, seed), run)
		delta = max(delta, d)
	}
	return outputs, delta
}

// randomModel returns gpt.New's model of the shape c from seed 1, with a
// normal draw of 0.1 from seed 5 added to every bias, β and γ. gpt.New sets
// them to 0 and 1, the same in every layer, so a pass that skipped a bias, or
// read one norm's in another's place, would give its bits. With LoRA, every
// B is drawn too (trainedLoRA).
func randomModel(c gpt.Config) *gpt.Model {
	m, rng := gpt.New(c, tensor.NewRNG(1)), tensor.NewRNG(5)
	for _, p := range m.Params() {
		if len(p.W.Shape) == 1 {
			for j := range p.W.Data {
				p.W.Data[j] += float32(0.1 * rng.Normal())
			}
		}
	}
	trainedLoRA(m)
	return m
}

// trainedLoRA draws every B of m's LoRAs from N(0, (0.3/s)²) from seed 6,
// so that s·B has the std 0.3 at any rank, as if a fine-tune had moved
// them: gpt.New sets them to 0, where a LoRA changes nothing and A has no
// gradient (derivation 7 of tasks/12-finetune.md). Nothing without LoRA.
func trainedLoRA(m *gpt.Model) {
	rng := tensor.NewRNG(6)
	for _, b := range m.Blocks {
		for _, l := range []*nn.Linear{b.Attn.Proj, b.Attn.Out} {
			if l.LoRA != nil {
				copy(l.LoRA.B.W.Data, tensor.Randn(rng, l.LoRA.B.W.Shape...).Scale(0.3/l.LoRA.Scale).Data)
			}
		}
	}
}

// newModel returns randomModel of the shape c, and the GPU's model over it,
// released when t ends.
func newModel(t *testing.T, ctx *Context, c gpt.Config) (*gpt.Model, *Model) {
	t.Helper()
	m := randomModel(c)
	return m, gpuModel(t, ctx, m)
}

// gpuModel returns the GPU's model over m, released when t ends.
func gpuModel(t *testing.T, ctx *Context, m *gpt.Model) *Model {
	t.Helper()
	g, err := NewModel(ctx, m)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Release)
	return g
}

// TestModelFloors logs derivation 6's floors of the small models on this
// machine's CPU alone, with no GPU, so that a machine's run records them
// before any pass of its GPU (step 7 of tasks/12b-cuda.md): for each of
// modelShapes, Δ of Forward's logits, of LossesAt's losses at the stride 1,
// and the least and largest Δ of LossGrad's gradients, a parameter's each,
// as TestModelLogits, TestModelLoss and TestModelGrad measure them first. A
// CPU of another architecture rounds otherwise (D4 there), so its floors may
// differ in their last digits.
func TestModelFloors(t *testing.T) {
	testutil.Experiment(t)
	for _, s := range modelShapes {
		m := s.model()
		ids := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
		_, z := floor(m, func() []float32 { return m.Forward(ids, s.t).Data })
		text := testutil.RandomText(tensor.NewRNG(2), 5*s.c.T+3, s.c.V)
		_, loss := floor(m, func() []float64 { return m.LossesAt(text, testutil.Span(1, len(text)), 1) })
		tids, es := ends(2, s.c, s.b)
		_, grads := gradFloor(m, tids, es)
		t.Logf("%-52s Δ of the logits %.3g, of the losses %.3g, of the gradients %.3g to %.3g",
			s.name(s.t), z, loss, slices.Min(grads), slices.Max(grads))
	}
}

// TestModelLogits: on each small model (randomModel), the GPU's logits by
// Forward lie within 10·Δ of the CPU's, Δ their floor, measured on the CPU
// first (derivation 6). The CPU's Forward gives the bits it gave before
// NewModel moved the weights, two runs of the GPU give the same bits, and
// LogitsAt's rows, in any order and repeated, are Forward's rows to the bit.
// It logs Δ and the largest ratio of an error to 10·Δ.
func TestModelLogits(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		t.Run(s.name(s.t), func(t *testing.T) {
			m := s.model()
			ids := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
			cpu, delta := floor(m, func() []float32 { return m.Forward(ids, s.t).Data })
			g, err := NewModel(ctx, m)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			if !testutil.SameBits(m.Forward(ids, s.t).Data, cpu) {
				t.Error("the CPU's logits changed when NewModel moved the weights")
			}
			z := slices.Clone(g.Forward(ids, s.t).Data)
			if !testutil.SameBits(g.Forward(ids, s.t).Data, z) {
				t.Error("two runs of the GPU gave other bits")
			}
			var ratio float64
			for i, x := range z {
				err := math.Abs(float64(x) - float64(cpu[i]))
				if !(err <= testutil.FloorFactor*delta) {
					t.Fatalf("logit %d: the GPU's %g, the CPU's %g, %.3g apart, past 10·Δ = %.3g", i, x, cpu[i], err, testutil.FloorFactor*delta)
				}
				ratio = max(ratio, err/(testutil.FloorFactor*delta))
			}
			t.Logf("Δ = %.3g; the largest error is %.3f of 10·Δ", delta, ratio)

			n, v := s.b*s.t, s.c.V
			rows := []int{n - 1, 0, n / 2, 0}
			at := g.LogitsAt(ids, s.t, rows)
			if !slices.Equal(at.Shape, []int{len(rows), v}) {
				t.Fatalf("LogitsAt has shape %v, want %d×%d", at.Shape, len(rows), v)
			}
			for k, r := range rows {
				sameFloats(t, fmt.Sprintf("LogitsAt's row %d, Forward's %d", k, r), at.Data[k*v:(k+1)*v], z[r*v:(r+1)*v])
			}
			if none := g.LogitsAt(ids, s.t, nil); !slices.Equal(none.Shape, []int{0, v}) {
				t.Errorf("LogitsAt of no rows has shape %v, want 0×%d", none.Shape, v)
			}
		})
	}
}

// TestModelLoss: on each small model, at the stride 1 and at the log's, the
// loss of each position by LossesAt lies within 10·Δ of the CPU's, Δ the
// floor of the CPU's losses, the largest change of one of them, measured
// first: as for the logits, Δ is taken over the outputs themselves, the
// rows' losses, not over their mean, in which the nudges' effects cancel and
// the roundings of the GPU's float32 losses need not (step 6's Results). So
// the mean, by LossAt, lies within 10·Δ too, and it is the mean of
// LossesAt's, to the bit, as Loss is LossAt at the log's stride. Two runs
// give the same bits. Weights changed on the host after a call are what the
// next call's batches read, all of them, at the stride 1 (D9 of
// tasks/12b-cuda.md: one upload a call). It logs Δ and the largest ratio of
// an error to 10·Δ.
func TestModelLoss(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		t.Run(s.name(s.t), func(t *testing.T) {
			m := s.model()
			text := testutil.RandomText(tensor.NewRNG(2), 5*s.c.T+3, s.c.V)
			pos := testutil.Span(1, len(text))
			type part struct {
				stride int
				cpu    []float64
				delta  float64
			}
			var parts []part
			for _, stride := range []int{1, s.c.LogStride()} {
				cpu, delta := floor(m, func() []float64 { return m.LossesAt(text, pos, stride) })
				parts = append(parts, part{stride, cpu, delta})
			}
			g, err := NewModel(ctx, m)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			for _, p := range parts {
				bound := testutil.FloorFactor * p.delta
				got := g.LossesAt(text, pos, p.stride)
				if !slices.Equal(g.LossesAt(text, pos, p.stride), got) {
					t.Errorf("S = %d: two runs of the GPU gave other losses", p.stride)
				}
				var ratio, cpuSum, sum float64
				for k, l := range got {
					err := math.Abs(l - p.cpu[k])
					if !(err <= bound) {
						t.Fatalf("S = %d, position %d: the GPU's %.9f, the CPU's %.9f, %.3g apart, past 10·Δ = %.3g",
							p.stride, pos[k], l, p.cpu[k], err, bound)
					}
					ratio = max(ratio, err/bound)
					cpuSum, sum = cpuSum+p.cpu[k], sum+l
				}
				n := float64(len(pos))
				mean := g.LossAt(text, pos, p.stride)
				if mean != sum/n {
					t.Errorf("S = %d: LossAt %v, the mean of LossesAt %v", p.stride, mean, sum/n)
				}
				if err := math.Abs(mean - cpuSum/n); !(err <= bound) {
					t.Errorf("S = %d: LossAt %.9f, the CPU's %.9f, past 10·Δ = %.3g", p.stride, mean, cpuSum/n, bound)
				}
				t.Logf("S = %d: Δ = %.3g; the largest error is %.3f of 10·Δ", p.stride, p.delta, ratio)
			}
			if got, want := g.Loss(text, pos), g.LossAt(text, pos, s.c.LogStride()); got != want {
				t.Errorf("Loss %v, LossAt at T/2 %v", got, want)
			}
			if got := g.LossesAt(text, nil, 1); len(got) != 0 {
				t.Errorf("LossesAt of no positions: %v", got)
			}

			// Weights changed on the host between two calls reach every
			// batch of the next, which uploads them before its first alone:
			// each reversed, so of the same sizes, and of the same floor's.
			for _, p := range m.Params() {
				slices.Reverse(p.W.Data)
			}
			cpu, delta := floor(m, func() []float64 { return m.LossesAt(text, pos, 1) })
			for k, l := range g.LossesAt(text, pos, 1) {
				if err := math.Abs(l - cpu[k]); !(err <= testutil.FloorFactor*delta) {
					t.Fatalf("the weights reversed, position %d: the GPU's %.9f, the CPU's %.9f, past 10·Δ = %.3g", pos[k], l, cpu[k], testutil.FloorFactor*delta)
				}
			}
		})
	}
}

// TestModelCausality: on the GPU, to the bit (derivation 5):
//   - causality: new ids after position i of a window leave its rows up to i
//     as they were, for every i;
//   - windows: new ids in one window leave the other windows' rows;
//   - padding: a window of t < T ids alone gives the rows of the same ids
//     followed by others up to T, which needs that no kernel's order of sums
//     depends on the window's length, as LAMBADA's padded batches do.
func TestModelCausality(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		t.Run(s.name(s.t), func(t *testing.T) {
			g := gpuModel(t, ctx, s.model())
			rng := tensor.NewRNG(2)
			ids := testutil.RandomText(rng, s.b*s.t, s.c.V)
			v, last := s.c.V, (s.b-1)*s.t // the last window's first row
			before := slices.Clone(g.Forward(ids, s.t).Data)
			for i := range s.t - 1 {
				changed := slices.Clone(ids)
				copy(changed[last+i+1:], testutil.RandomText(rng, s.t-i-1, s.c.V))
				z := g.Forward(changed, s.t).Data
				sameFloats(t, fmt.Sprintf("the rows up to %d of the last window, new ids after it", i), z[last*v:(last+i+1)*v], before[last*v:(last+i+1)*v])
				sameFloats(t, fmt.Sprintf("the other windows, new ids after %d of the last", i), z[:last*v], before[:last*v])
			}
			if s.b > 1 {
				changed := slices.Clone(ids)
				copy(changed, testutil.RandomText(rng, s.t, s.c.V))
				sameFloats(t, "the other windows, a new first window", g.Forward(changed, s.t).Data[s.t*v:], before[s.t*v:])
			}
			short := ids[:min(s.t, s.c.T-1)]
			alone := slices.Clone(g.Forward(short, len(short)).Data)
			padded := append(slices.Clone(short), testutil.RandomText(rng, s.c.T-len(short), s.c.V)...)
			sameFloats(t, fmt.Sprintf("a window of %d alone and padded to %d", len(short), s.c.T), g.Forward(padded, s.c.T).Data[:len(alone)], alone)
		})
	}
}

// TestModelReserve: on the device, Reserve refuses the passes of a run past
// its memory, 2²⁴ rows of the first small model, about 120 GB, with an error
// that names the need (D9 of tasks/12b-cuda.md), and makes no arena for them.
// It makes room for a run's passes that fit, which then run in it.
func TestModelReserve(t *testing.T) {
	ctx := testContext(t)
	s := modelShapes[0]
	_, g := newModel(t, ctx, s.c)
	if err := g.Reserve(1<<24, s.c.T); err == nil || !strings.Contains(err.Error(), "need ") {
		t.Errorf("Reserve of 2²⁴ rows: %v, want an error that names the need", err)
	}
	if g.arena.buf != nil {
		t.Error("a Reserve that failed made an arena")
	}
	if err := g.Reserve(s.b*s.c.T, s.c.T); err != nil {
		t.Fatal(err)
	}
	buf := g.arena.buf
	ids, es := ends(2, s.c, s.b)
	g.LossGrad(ids, es)
	if g.arena.buf != buf {
		t.Error("a pass that Reserve made room for made another arena")
	}
	t.Logf("%s: the passes of %d rows hold %s with the mirrors", g.Device(), s.b*s.c.T, megabytes(g.Held()))
}

// TestModelChecks: NewModel refuses a dropout above 0, naming D7; and it
// keeps every weight's and gradient's bits, a gradient set before it too. A
// pass, LossGrad's and ZeroGrad among them, panics before the GPU sees it (D2):
// after a W.Data, a Grad.Data or a parameter is replaced, a W.Data is cut
// short, alone or with its Grad.Data, a block is added, or a parameter at the
// end (D8), each restored afterwards; and at the arguments that gpt.Model
// refuses, which add nothing to a gradient, the padded passes' by
// gpt.Padded.Check, with its messages. A model works after each panic,
// and after a panic while a pass records. A second NewModel of the same
// gpt.Model gives the same logits, and the first model's passes panic.
// After Release the CPU's model still gives its logits, and a pass and a
// second Release panic.
func TestModelChecks(t *testing.T) {
	ctx := testContext(t)
	c := modelShapes[0].c
	drop := c
	drop.Dropout = 0.1
	if _, err := NewModel(ctx, gpt.New(drop, tensor.NewRNG(1))); err == nil || !strings.Contains(err.Error(), "D7") {
		t.Errorf("NewModel at a dropout of 0.1: %v, want an error that names D7", err)
	}

	m := randomModel(c)
	var before [][]float32
	for i, p := range m.Params() {
		for j := range p.Grad.Data {
			p.Grad.Data[j] = float32(i) + float32(j)/8
		}
		before = append(before, slices.Clone(p.W.Data), slices.Clone(p.Grad.Data))
	}
	g, err := NewModel(ctx, m)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range m.Params() {
		if !testutil.SameBits(p.W.Data, before[2*i]) || !testutil.SameBits(p.Grad.Data, before[2*i+1]) {
			t.Errorf("parameter %d: NewModel changed the bits of its weights or its gradient", i)
		}
	}
	if g.Shape() != c {
		t.Errorf("Shape() = %+v, want %+v", g.Shape(), c)
	}
	ids := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
	want := slices.Clone(g.Forward(ids, c.T).Data)
	text := testutil.RandomText(tensor.NewRNG(3), 3*c.T, c.V)
	ends := []int{c.T, 2*c.T + 1}
	padded, _ := conversations(4, c.V, c.T/2, []int{c.T / 2, 3})
	with := func(f func(p *gpt.Padded)) gpt.Padded {
		p := gpt.Padded{X: slices.Clone(padded.X), Y: slices.Clone(padded.Y), T: padded.T, W: slices.Clone(padded.W)}
		f(&p)
		return p
	}
	passes := []struct {
		name string
		f    func()
	}{
		{"Forward", func() { g.Forward(ids, c.T) }},
		{"LossGrad", func() { g.LossGrad(text, ends) }},
		{"LossGradPadded", func() { g.LossGradPadded(padded) }},
		{"LossPadded", func() { g.LossPadded(padded) }},
		{"ZeroGrad", g.ZeroGrad},
	}
	fc := m.Blocks[0].Fc1
	for _, tt := range []struct {
		name    string
		replace func() func() // replaces something and returns what puts it back
	}{
		{"a W.Data replaced", func() func() {
			w := fc.W.W.Data
			fc.W.W.Data = slices.Clone(w)
			return func() { fc.W.W.Data = w }
		}},
		{"a W.Data cut short", func() func() {
			w := fc.W.W.Data
			fc.W.W.Data = w[:len(w)-1]
			return func() { fc.W.W.Data = w }
		}},
		{"a W.Data and its Grad.Data cut short", func() func() {
			w, gr := fc.W.W.Data, fc.W.Grad.Data
			fc.W.W.Data, fc.W.Grad.Data = w[:len(w)-1], gr[:len(gr)-1]
			return func() { fc.W.W.Data, fc.W.Grad.Data = w, gr }
		}},
		{"a Grad.Data of nil", func() func() {
			gr := fc.B.Grad.Data
			fc.B.Grad.Data = nil
			return func() { fc.B.Grad.Data = gr }
		}},
		{"a Grad.Data replaced", func() func() {
			gr := m.Tok.Table.Grad.Data
			m.Tok.Table.Grad.Data = slices.Clone(gr)
			return func() { m.Tok.Table.Grad.Data = gr }
		}},
		{"a parameter replaced", func() func() {
			b := fc.B
			fc.B = nn.NewParam(tensor.New(4 * c.D))
			return func() { fc.B = b }
		}},
		{"a block added", func() func() {
			blocks := m.Blocks
			m.Blocks = append(slices.Clip(blocks), gpt.NewBlock(c, tensor.NewRNG(4)))
			return func() { m.Blocks = blocks }
		}},
		{"a parameter more at the end: the head untied", func() func() {
			m.Config.Untied = true // Params ends with the head, the embedding's table again
			return func() { m.Config.Untied = false }
		}},
	} {
		restore := tt.replace()
		for _, p := range passes {
			testutil.MustPanicWith(t, tt.name+", "+p.name, "gpu: parameter ", p.f)
		}
		restore()
	}
	bad := slices.Clone(text)
	bad[len(bad)-1] = uint16(c.V) // a target alone, past every window's inputs
	badInput := slices.Clone(text)
	badInput[c.T] = uint16(c.V) // an input of the second window alone
	kept := grads(m)
	for _, tt := range []struct {
		name, prefix string
		f            func()
	}{
		{"t = 0", "gpu: Forward: ", func() { g.Forward(ids, 0) }},
		{"t > T", "gpu: Forward: ", func() { g.Forward(ids, 2*c.T) }},
		{"no ids", "gpu: Forward: ", func() { g.Forward(nil, 1) }},
		{"part of a window", "gpu: Forward: ", func() { g.Forward(ids[:c.T+1], c.T) }},
		{"an id of V", "gpu: Forward: ", func() { g.Forward(append(slices.Clone(ids[:c.T-1]), uint16(c.V)), c.T) }},
		{"LogitsAt, a row past the windows", "gpu: LogitsAt: ", func() { g.LogitsAt(ids, c.T, []int{0, len(ids)}) }},
		{"LogitsAt, a row below 0", "gpu: LogitsAt: ", func() { g.LogitsAt(ids, c.T, []int{-1}) }},
		{"LossAt, no positions", "gpu: LossAt: ", func() { g.LossAt(text, nil, 1) }},
		{"LossAt, a stride of 0", "gpt: evaluation: ", func() { g.LossAt(text, []int{1}, 0) }},
		{"LossAt, a position past the text", "gpt: evaluation: ", func() { g.LossAt(text, []int{len(text)}, 1) }},
		{"LossesAt, a target of V", "gpu: evaluation: ", func() { g.LossesAt(bad, []int{len(bad) - 1}, 1) }},
		{"LossGrad, no windows", "gpu: LossGrad: ", func() { g.LossGrad(text, nil) }},
		{"LossGrad, an end below T", "gpu: LossGrad: ", func() { g.LossGrad(text, []int{c.T, c.T - 1}) }},
		{"LossGrad, an end at the text's end", "gpu: LossGrad: ", func() { g.LossGrad(text, []int{len(text)}) }},
		{"LossGrad, an input of V", "gpu: LossGrad: ", func() { g.LossGrad(badInput, []int{c.T, 2 * c.T}) }},
		{"LossGrad, a target of V", "gpu: LossGrad: ", func() { g.LossGrad(bad, []int{len(bad) - 1}) }},
		{"LossGradPadded, windows past T", "gpt: Padded: ", func() { g.LossGradPadded(with(func(p *gpt.Padded) { p.T = c.T + 1 })) }},
		{"LossGradPadded, a target of V", "gpt: Padded: ", func() { g.LossGradPadded(with(func(p *gpt.Padded) { p.Y[5] = uint16(c.V) })) }},
		{"LossGradPadded, a weight of NaN", "gpt: Padded: ", func() { g.LossGradPadded(with(func(p *gpt.Padded) { p.W[2] = float32(math.NaN()) })) }},
		{"LossPadded, a weight too few", "gpt: Padded: ", func() { g.LossPadded(with(func(p *gpt.Padded) { p.W = p.W[1:] })) }},
		{"LossPadded, an input of V", "gpt: Padded: ", func() { g.LossPadded(with(func(p *gpt.Padded) { p.X[c.T-1] = uint16(c.V) })) }},
		{"LossPadded, no weight", "gpt: Padded: ", func() { g.LossPadded(with(func(p *gpt.Padded) { clear(p.W) })) }},
	} {
		testutil.MustPanicWith(t, tt.name, tt.prefix, tt.f)
	}
	for i, gr := range grads(m) {
		sameFloats(t, fmt.Sprintf("gradient %d after the panics", i), gr, kept[i])
	}
	buf := newTestBuffer(t, ctx, 4)
	x := buf.all()
	copy(buf.host, []float32{1, 2, 3, 4})
	testutil.MustPanicWith(t, "a panic while a pass records", "recording", func() {
		g.run(true, func(b *Batch) {
			buf.up(b)
			ctx.Add(b, x, x, x)
			buf.down(b)
			panic("recording")
		})
	})
	if got := buf.host; !slices.Equal(got, []float32{2, 4, 6, 8}) {
		t.Errorf("the batch of a panic while recording gave %v, want what it recorded, run: [2 4 6 8]", got)
	}
	sameFloats(t, "the logits after the panics", g.Forward(ids, c.T).Data, want)
	again, err := NewModel(ctx, m)
	if err != nil {
		t.Fatal(err)
	}
	testutil.MustPanicWith(t, "the first model after a second NewModel", "gpu: parameter ", func() { g.Forward(ids, c.T) })
	sameFloats(t, "the logits of a second NewModel", again.Forward(ids, c.T).Data, want)
	again.Release()

	cpu := slices.Clone(m.Forward(ids, c.T).Data)
	g.Release()
	sameFloats(t, "the CPU's logits after Release", m.Forward(ids, c.T).Data, cpu)
	for _, p := range passes {
		testutil.MustPanicWith(t, p.name+" after Release", "gpu: a pass ", p.f)
	}
	testutil.MustPanicWith(t, "a second Release", "gpu: Release ", g.Release)
}

// TestModelGrowAfter: a gpt.Model grown after NewModel holds tables that no
// longer lie in the GPU's buffers, so the GPU model's passes panic before the
// GPU sees them (D8), as gpt.Model.Grow's contract says; the GPU's model of
// the grown model runs, and gives the CPU's logits within the floor.
func TestModelGrowAfter(t *testing.T) {
	ctx := testContext(t)
	s := modelShapes[slices.IndexFunc(modelShapes, func(s modelShape) bool { return s.grow > 0 })]
	m := randomModel(s.base())
	g := gpuModel(t, ctx, m)
	m.Grow(s.grow)
	ids := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
	testutil.MustPanicWith(t, "a pass after Grow", "gpu: parameter 0 ", func() { g.Forward(ids, s.t) })

	cpu, delta := floor(m, func() []float32 { return m.Forward(ids, s.t).Data })
	z := gpuModel(t, ctx, m).Forward(ids, s.t).Data
	for i, x := range z {
		if err := math.Abs(float64(x) - float64(cpu[i])); !(err <= testutil.FloorFactor*delta) {
			t.Fatalf("logit %d: the GPU's %g, the CPU's %g, %.3g apart, past 10·Δ = %.3g", i, x, cpu[i], err, testutil.FloorFactor*delta)
		}
	}
}

// TestModelMergeAfter: a gpt.Model whose LoRAs are merged after NewModel has
// fewer parameters than NewModel moved, so the GPU model's passes panic
// before the GPU sees them (D8), as gpt.Model.Merge's contract says, rather
// than add the LoRA a second time; the GPU's model of the merged model runs,
// and its logits lie within 10·Δ of the unmerged model's on the GPU, Δ the
// floor of the unmerged model (derivation 7 of tasks/12-finetune.md).
func TestModelMergeAfter(t *testing.T) {
	ctx := testContext(t)
	s := modelShapes[slices.IndexFunc(modelShapes, func(s modelShape) bool { return s.c.LoRA > 0 })]
	m := s.model()
	ids := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
	_, delta := floor(m, func() []float32 { return m.Forward(ids, s.t).Data })
	g := gpuModel(t, ctx, m)
	unmerged := slices.Clone(g.Forward(ids, s.t).Data)
	m.Merge()
	testutil.MustPanicWith(t, "a pass after Merge", "gpu: parameter count ", func() { g.Forward(ids, s.t) })

	z := gpuModel(t, ctx, m).Forward(ids, s.t).Data
	d := testutil.MaxDiff(z, unmerged)
	t.Logf("the merged model's logits on the GPU lie %.3g from the unmerged, %.3f of 10·Δ", d, d/(testutil.FloorFactor*delta))
	if !(d <= testutil.FloorFactor*delta) {
		t.Errorf("the merged model's logits lie %.3g from the unmerged, past 10·Δ = %.3g", d, testutil.FloorFactor*delta)
	}
}
