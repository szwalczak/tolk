package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The GPU's model is a trainer.Model.
var _ trainer.Model = (*Model)(nil)

// ends returns a random text for c and the ends of b windows of T spread
// over it, as gpt's tests draw a batch.
func ends(seed uint64, c gpt.Config, b int) (ids []uint16, ends []int) {
	ids = testutil.RandomText(tensor.NewRNG(seed), (b+1)*c.T+1, c.V)
	for k := range b {
		ends = append(ends, (k+1)*c.T+k)
	}
	return ids, ends
}

// rowLosses returns the CPU's loss of every row of the windows of T ids that
// end at ends, the terms whose mean LossGrad returns: the windows cut as
// gpt.Model.LossGrad cuts them, through Forward and AppendLosses.
func rowLosses(m *gpt.Model, ids []uint16, ends []int) []float64 {
	t := m.Config.T
	var x []uint16
	var y []int
	for _, e := range ends {
		x = append(x, ids[e-t:e]...)
		for _, id := range ids[e-t+1 : e+1] {
			y = append(y, int(id))
		}
	}
	var ce nn.CrossEntropy
	return ce.AppendLosses(nil, m.Forward(x, t), y)
}

// unchecked turns D9's check (checked) off until tb ends: for a test that
// times training passes, whose hashes the check would add, or one that sets
// a gradient by hand to stand for a fault of the copies.
func unchecked(tb testing.TB) {
	was := checked
	checked = false
	tb.Cleanup(func() { checked = was })
}

// grads returns a copy of the gradient of every parameter of m.
func grads(m *gpt.Model) [][]float32 {
	var gs [][]float32
	for _, p := range m.Params() {
		gs = append(gs, slices.Clone(p.Grad.Data))
	}
	return gs
}

// gradFloor returns the CPU's gradients of one LossGrad of the windows that
// end at ends, from 0, and Δ of each parameter's: the largest change of one
// of its entries when every weight moves by one ulp (derivation 6). Δ is
// taken over each gradient's entries, as the losses' is over the rows, not
// over the whole (step 6's Results): the gradients of the parameters differ
// in size by orders. m's gradients end at 0.
func gradFloor(m *gpt.Model, ids []uint16, ends []int) (cpu [][]float32, deltas []float64) {
	return gradFloorOver(m, ids, ends, []uint64{3})
}

// gradFloorOver is gradFloor with the weights nudged from each of seeds in
// turn, each Δ the largest of theirs (derivation 11 of tasks/11-modern.md).
func gradFloorOver(m *gpt.Model, ids []uint16, ends []int, seeds []uint64) (cpu [][]float32, deltas []float64) {
	return passFloor(m, seeds, func() { m.LossGrad(ids, ends) })
}

// passFloor is gradFloorOver of any training pass of m, which adds its
// gradient: LossGrad's, or LossGradPadded's (step 6 of tasks/12-finetune.md).
func passFloor(m *gpt.Model, seeds []uint64, pass func()) (cpu [][]float32, deltas []float64) {
	for _, p := range m.Params() {
		g, delta := floorOver(m, seeds, func() []float32 {
			m.ZeroGrad()
			pass()
			return p.Grad.Data
		})
		cpu, deltas = append(cpu, g), append(deltas, delta)
	}
	m.ZeroGrad()
	return cpu, deltas
}

// gradsWithin fails t at the first entry of a gradient of got, the GPU's,
// that lies past 10·Δ of want's entry, Δ that parameter's floor in deltas
// (derivation 6), and returns the largest ratio of an error to 10·Δ.
func gradsWithin[F float32 | float64](t *testing.T, got [][]float32, want [][]F, deltas []float64) (ratio float64) {
	t.Helper()
	for i, gr := range got {
		bound := testutil.FloorFactor * deltas[i]
		for j, x := range gr {
			err := math.Abs(float64(x) - float64(want[i][j]))
			if !(err <= bound) {
				t.Fatalf("parameter %d, entry %d: the GPU's %g, want %g, %.3g apart, past 10·Δ = %.3g", i, j, x, want[i][j], err, bound)
			}
			if bound > 0 {
				ratio = max(ratio, err/bound)
			}
		}
	}
	return ratio
}

// TestModelGrad: on each small model (randomModel), at B windows of T, the
// GPU's LossGrad against the CPU's (derivation 6), with each floor measured
// on the CPU first:
//   - every entry of every gradient, the tied head's in C's included, lies
//     within 10·Δ of the CPU's, Δ the floor of that parameter's gradient;
//   - the loss lies within 10·Δ of the CPU's, Δ the floor of the rows'
//     losses, as LossAt's does;
//   - the CPU's LossGrad, over the GPU's buffers, gives the bits it gave
//     before NewModel;
//   - two runs from ZeroGrad give the same bits;
//   - a second call adds the gradient again: twice the first, to the bit,
//     where each entry takes one addition, and within the CPU's test's
//     tolerance in the tables, where the scatter adds several rows into one
//     (TestGradientsAccumulate of gpt); ZeroGrad clears every gradient.
//
// It logs both Δ and the largest ratios of an error to 10·Δ.
func TestModelGrad(t *testing.T) {
	ctx := testContext(t)
	for _, s := range modelShapes {
		t.Run(s.name(s.c.T), func(t *testing.T) {
			m := s.model()
			ids, ends := ends(2, s.c, s.b)
			cpuGrads, deltas := gradFloor(m, ids, ends)
			cpuRows, lossDelta := floor(m, func() []float64 { return rowLosses(m, ids, ends) })
			cpuLoss := m.LossGrad(ids, ends)
			m.ZeroGrad()

			g, err := NewModel(ctx, m)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			m.LossGrad(ids, ends)
			for i, gr := range grads(m) {
				sameFloats(t, fmt.Sprintf("the CPU's gradient %d over the GPU's buffers", i), gr, cpuGrads[i])
			}

			g.ZeroGrad()
			loss := g.LossGrad(ids, ends)
			once := grads(m)
			ratio := gradsWithin(t, once, cpuGrads, deltas)
			if err := math.Abs(loss - cpuLoss); !(err <= testutil.FloorFactor*lossDelta) {
				t.Errorf("loss: the GPU's %.9f, the CPU's %.9f, past 10·Δ = %.3g", loss, cpuLoss, testutil.FloorFactor*lossDelta)
			}
			t.Logf("the gradients' Δ: %.3g to %.3g; the largest error is %.3f of 10·Δ. The rows' losses: Δ = %.3g, the mean %.3f of 10·Δ",
				slices.Min(deltas), slices.Max(deltas), ratio, lossDelta, math.Abs(loss-cpuLoss)/(testutil.FloorFactor*lossDelta))
			if mean := mean(cpuRows); mean != cpuLoss {
				t.Errorf("the CPU's rows' losses have the mean %v, its LossGrad %v", mean, cpuLoss)
			}

			g.ZeroGrad()
			if again := g.LossGrad(ids, ends); again != loss {
				t.Errorf("two runs: losses %v and %v", loss, again)
			}
			for i, gr := range grads(m) {
				sameFloats(t, fmt.Sprintf("two runs, gradient %d", i), gr, once[i])
			}
			g.LossGrad(ids, ends)
			tables := map[*nn.Param]bool{m.Tok.Table: true}
			if m.Pos != nil {
				tables[m.Pos.Table] = true
			}
			for i, p := range m.Params() {
				for j, x := range p.Grad.Data {
					want := 2 * once[i][j]
					if tables[p] && !(math.Abs(float64(x-want)) <= 1e-5) || !tables[p] && math.Float32bits(x) != math.Float32bits(want) {
						t.Fatalf("parameter %d, entry %d: %v after two calls, want %v", i, j, x, want)
					}
				}
			}
			g.ZeroGrad()
			for i, p := range m.Params() {
				if !testutil.IsZero(p.Grad.Data) {
					t.Errorf("ZeroGrad left parameter %d", i)
				}
			}
		})
	}
}

// TestModelGradRule: D9's check of tasks/12b-cuda.md (checked) holds the
// rule of the gradients' mirror on the device: a gradient written on the
// host between two training passes of an accumulation, or after ZeroGrad,
// makes the next training pass panic before the device sees it, since the
// device's sum would not see the write. A write before the first pass,
// whose gradients go up, passes, and so do evaluations between the passes,
// a loss of the gradient check's, which adds nothing, and ZeroGrad after a
// write. The checks are on in every test binary.
func TestModelGradRule(t *testing.T) {
	if !checked {
		t.Fatal("D9's check is off in a test binary")
	}
	ctx := testContext(t)
	s := modelShapes[0]
	m, g := newModel(t, ctx, s.c)
	ids, es := ends(2, s.c, s.b)
	write := func() { m.Params()[1].Grad.Data[0]++ }
	train := func() { g.LossGrad(ids, es) }
	const rule = "gpu: a gradient written on the host since the last training pass or ZeroGrad"

	write()
	train()
	train()
	g.Loss(ids, testutil.Span(1, len(ids)))
	g.Forward(ids[:s.c.T], s.c.T)
	g.lossGrad(ids, es, false)
	train()
	write()
	testutil.MustPanicWith(t, "a write between two passes", rule, train)
	g.ZeroGrad()
	train()
	g.ZeroGrad()
	write()
	testutil.MustPanicWith(t, "a write after ZeroGrad", rule, train)
	g.ZeroGrad()
	train()
}

// TestModelGradCheck: gpt's gradient check (derivation 11 of
// tasks/07-gpt.md) on the GPU: the gradient of LossGrad against the central
// difference of the GPU's own loss of the same windows, over every entry of
// every parameter, at GradStepGPT, against GradTolDeep. The models are gpt's
// TestGradCheck's at L = 3, with gpt.New's weights: V = 7, T = 5, d = 12 and
// 3 heads; tied and untied, and with each of phase 11's options and all
// three (step 7 of tasks/11-modern.md), at GradStepSwiGLU with SwiGLU, as
// gpt's check takes it, with one head of keys and values (step 11
// there), whose dK and dV add over the heads by β = 1, and with LoRA of rank
// 3, its B drawn by trainedLoRA (step 12 of tasks/12-finetune.md). They take
// 4.5 s each, so under -short four run at L = 1, untied, GPT-2's layout, all
// three options, one head of keys and values, and LoRA, as gpt's deeper
// checks run only without it. The loss differentiated is LossGrad's without its
// backward pass, in an evaluation's layout, which gives LossGrad's loss to
// the bit. No gradient is 0.
func TestModelGradCheck(t *testing.T) {
	ctx := testContext(t)
	small := gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 3}
	untied, rms, swiglu, rope, all, grouped, lora := small, small, small, small, allThree(small), small, small
	untied.Untied, rms.Norm, swiglu.Act, rope.Pos, grouped.KVHeads, lora.LoRA = true, "rms", "swiglu", "rope", 1, 3
	cs := []gpt.Config{small, untied, rms, swiglu, rope, all, grouped, lora}
	if testing.Short() {
		all.Untied = true
		cs = []gpt.Config{untied, all, grouped, lora}
		for i := range cs {
			cs[i].L = 1
		}
	}
	for _, c := range cs {
		t.Run(shapeName(c, 3, c.T), func(t *testing.T) {
			m := gpt.New(c, tensor.NewRNG(1))
			trainedLoRA(m)
			g, err := NewModel(ctx, m)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			ids, ends := ends(2, c, 3)
			f := func() float64 { return g.lossGrad(ids, ends, false) }
			if loss, alone := g.LossGrad(ids, ends), f(); loss != alone {
				t.Fatalf("LossGrad's loss %v, and %v without the backward pass", loss, alone)
			}
			h := testutil.GradStepGPT
			if c.Act == "swiglu" {
				h = testutil.GradStepSwiGLU
			}
			var worst float64
			for i, p := range m.Params() {
				err := testutil.GradCheck(f, p.W.Data, p.Grad.Data, h)
				if testutil.Larger(err, worst) {
					worst = err
				}
				if testutil.IsZero(p.Grad.Data) {
					t.Errorf("the gradient of parameter %d is 0", i)
				}
			}
			t.Logf("largest error %.1e", worst)
			if !(worst <= testutil.GradTolDeep) {
				t.Errorf("largest error %v, want ≤ %v", worst, testutil.GradTolDeep)
			}
		})
	}
}

// TestModelDiverged: a NaN or an infinity in any parameter gives LossGrad a
// loss that is not finite, and no panic, as on the CPU (gpt's TestDiverged):
// that loss is how trainer.Run learns that a run diverged. The cross-entropy
// kernel's max passes over a NaN, and its sum of exponentials takes it. So it
// is with phase 11's three options too (step 7 of tasks/11-modern.md):
// RMSNorm's r is 0 for a row with an infinity, which gives NaN there, and
// SiLU of ±∞ is +∞ or NaN.
func TestModelDiverged(t *testing.T) {
	ctx := testContext(t)
	c := gpt.Config{V: 7, T: 5, D: 12, Heads: 3, L: 2}
	for _, c := range []gpt.Config{c, allThree(c)} {
		t.Run(shapeName(c, 2, c.T), func(t *testing.T) {
			m := gpt.New(c, tensor.NewRNG(1))
			g, err := NewModel(ctx, m)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			ids, ends := ends(1, c, 2)
			for _, bad := range []float64{math.NaN(), math.Inf(1)} {
				for i, p := range m.Params() {
					w := p.W.Data[0]
					p.W.Data[0] = float32(bad)
					if loss := g.LossGrad(ids, ends); !math.IsNaN(loss) && !math.IsInf(loss, 0) {
						t.Errorf("%v in parameter %d: loss %v, want one that is not finite", bad, i, loss)
					}
					p.W.Data[0] = w
				}
			}
		})
	}
}

// recorder is a trainer.Model that keeps the window ends of its first
// LossGrad, the first step's batch, whose floor a test measures afterwards.
type recorder struct {
	trainer.Model
	first []int
}

func (r *recorder) LossGrad(ids []uint16, ends []int) float64 {
	if r.first == nil {
		r.first = slices.Clone(ends)
	}
	return r.Model.LossGrad(ids, ends)
}

// TestModelTrain: trainer.Run takes the GPU's model, with AdamW and the
// clipped norm on the CPU over its buffers (D8). Ten steps of AdamW from the
// same weights and the same seed, on the CPU's model and on the GPU's: the
// first step draws the same windows on both, and its loss lies within 10·Δ of
// the CPU's, Δ the floor of the rows' losses of that batch, measured on the
// CPU from the same weights. The later steps' are logged after it, with the
// val of the log's points: they drift apart, since the weights after a step
// differ by roundings, and training is chaotic (derivation 6).
func TestModelTrain(t *testing.T) {
	ctx := testContext(t)
	c := modelShapes[0].c
	text := testutil.RandomText(tensor.NewRNG(2), 20*c.T, c.V)
	train := gpt.Windows(testutil.SpanRanges(1, len(text)), c.T)
	val := train.List()[:5]
	run := func(m trainer.Model) (losses []float64, log []trainer.Point) {
		tc := trainer.Config{Batch: 4, Steps: 10, Every: 5, LR: optim.Constant(3e-3), Clip: 1, Seed: 3,
			Tick: func(k trainer.Tick) { losses = append(losses, k.Loss) }}
		opt := optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01)
		return losses, trainer.Run(m, text, train, val, opt, tc)
	}
	cpu := &recorder{Model: randomModel(c)}
	cpuLosses, cpuLog := run(cpu)
	_, g := newModel(t, ctx, c)
	gpu := &recorder{Model: g}
	losses, log := run(gpu)
	if len(losses) != 10 || len(cpuLosses) != 10 || len(log) != len(cpuLog) {
		t.Fatalf("%d and %d steps, %d and %d points; want 10 steps on each", len(losses), len(cpuLosses), len(log), len(cpuLog))
	}
	if !slices.Equal(gpu.first, cpu.first) {
		t.Fatalf("the first step's windows end at %v on the GPU, at %v on the CPU", gpu.first, cpu.first)
	}

	m := randomModel(c)
	_, delta := floor(m, func() []float64 { return rowLosses(m, text, cpu.first) })
	if err := math.Abs(losses[0] - cpuLosses[0]); !(err <= testutil.FloorFactor*delta) {
		t.Errorf("the first step's loss: the GPU's %.9f, the CPU's %.9f, past 10·Δ = %.3g", losses[0], cpuLosses[0], testutil.FloorFactor*delta)
	}
	t.Logf("the first step: Δ = %.3g, the losses %.3f of 10·Δ apart", delta, math.Abs(losses[0]-cpuLosses[0])/(testutil.FloorFactor*delta))
	for s := range losses {
		t.Logf("step %2d: the CPU's loss %.7f, the GPU's %.7f, %.2g apart", s+1, cpuLosses[s], losses[s], losses[s]-cpuLosses[s])
	}
	for k, p := range log {
		t.Logf("point at step %2d: val %.7f on the CPU, %.7f on the GPU", p.Step, cpuLog[k].Val, p.Val)
	}
}
