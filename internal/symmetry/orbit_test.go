package symmetry

import (
	"errors"
	"io"
	"io/fs"
	"math"
	"path/filepath"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/recipe"
	"tolk/internal/scaling"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// Step 2 of tasks/12c-symmetry.md on the checkpoints of phases 8, 11 and 12
// (D6): what AdamW's next step puts along the leaf through each pair. The
// step is the run's own, taken again from the checkpoint by TrainAndReport
// with one step more, on the GPU where there is one: the batch, the clipping
// and the moments of the run, measured by a probe in the place of its Adam,
// which moves no weight. TestOrbitPredictions logs what step 2's Results
// predict from the moments alone, TestOrbitShare what the orbit measures.

// orbitCases are step 2's checkpoints: phase 8's S at three seeds and at
// 3300 steps, and its M; phase 11's M with RoPE, whose scores are a torus;
// phase 12's full fine-tune of GPT-2 and its LoRA.
var orbitCases = []ckptCase{
	{"base10", "base10.ckpt"},
	{"seed2", "seed2.ckpt"},
	{"seed3", "seed3.ckpt"},
	{"s27", "s27.ckpt"},
	{"mw85", "mw85.ckpt"},
	{"mw85rope", "phase11/rope-m/mw85rope.ckpt"},
	{"final", "phase12/final.ckpt"},
	{"lora", "phase12/lora/lora-lr0.001.ckpt"},
}

// modelPairs returns the pairs of m that the numbers of picks: each head's
// values and scores, or with LoRA each adapter's (A, B), in Watch's and
// LoRAs' orders.
func modelPairs[F number](m *gpt.Model, of func(*nn.Param) []F) []Pair {
	if m.Config.LoRA > 0 {
		return loras(m, of)
	}
	return flatten(heads(m, of))
}

// probe is an optim.Optimizer in the place of a run's Adam for one step
// (D6): Step takes the Adam's moments of the step's gradient, and keeps each
// pair's Drift of the direction and of m, the share of an iid Gaussian
// velocity drawn from rng, and the share of m rescaled factor by factor, all
// at the weights before the step, which it does not move.
type probe struct {
	adam   *optim.Adam
	model  *gpt.Model
	rng    *tensor.RNG
	drifts []Drift
	gauss  []float64
	factor []float64 // the share of (c_X·m_X, c_Y·m_Y), c_X = ⟨U_X, m_X⟩/‖m_X‖² and so c_Y: one rate per factor
	ratio  []float64 // c_X/c_Y
	pairs  []Pair
}

// Step measures the step; see probe.
func (q *probe) Step(float32) {
	index, dir := places(q.adam.Params())
	q.adam.Moments(dir)
	at := func(p *nn.Param) int {
		k, ok := index[p]
		if !ok {
			panic("probe: a pair's parameter is not the Adam's")
		}
		return k
	}
	q.pairs = modelPairs(q.model, weights)
	dirs := modelPairs(q.model, func(p *nn.Param) []float64 { return dir[at(p)] })
	firsts := modelPairs(q.model, func(p *nn.Param) []float32 { return q.adam.FirstMoment(at(p)) })
	noise := make([]Pair, len(q.pairs))
	for i, p := range q.pairs {
		noise[i] = Pair{X: gaussian(q.rng, len(p.X), 1), Y: gaussian(q.rng, len(p.Y), 1)}
	}
	n := len(q.pairs)
	q.drifts, q.gauss, q.factor, q.ratio = make([]Drift, n), make([]float64, n), make([]float64, n), make([]float64, n)
	tensor.ParallelFor(n, func(i int) {
		p, u, m := &q.pairs[i], dirs[i], firsts[i]
		q.drifts[i] = p.Drift(u.X, u.Y, m.X, m.Y)
		q.gauss[i] = p.shareOf(noise[i].X, noise[i].Y)
		cx, cy := dot(u.X, m.X)/dot(m.X, m.X), dot(u.Y, m.Y)/dot(m.Y, m.Y)
		q.factor[i], q.ratio[i] = p.shareOf(scaled(m.X, cx), scaled(m.Y, cy)), cx/cy
	})
}

// scaled returns c·x.
func scaled(x []float64, c float64) []float64 {
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = c * v
	}
	return y
}

// probed is a checkpoint's next step as a probe measured it, with its
// pairs' names, values.l.h and scores.l.h or proj.l and out.l.
type probed struct {
	probe
	names []string
	step  int
}

// probeCheckpoint returns c's next step measured, or skips t without the
// checkpoint or its corpus. It resumes the run, puts a probe in the place of
// its Adam, and trains one step more by TrainAndReport into io.Discard: its
// passes on the GPU where there is one (as cmd/train -gpu), its val and
// train sample cut to one position, or one batch, since the point after the
// step is scored and nothing here reads it. It fails t for a run at dropout
// > 0, where a mask on a head's output breaks the symmetry (derivation 1).
func probeCheckpoint(t *testing.T, c ckptCase) probed {
	t.Helper()
	x, corpus, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, c.file), testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if x.Recipe.Dropout != 0 {
		t.Fatalf("%s: dropout %v, want 0: a mask on a head's output breaks the symmetry", c.name, x.Recipe.Dropout)
	}
	m := x.Model.(*gpt.Model)
	if ctx := gputest.OrNil(t); ctx != nil { // else the step's passes on the CPU
		g, err := gpu.NewModel(ctx, m)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Release()
		x.Passes = g
	}
	q := probed{probe: probe{adam: x.Opt.(*optim.Adam), model: m, rng: tensor.NewRNG(13)}, step: x.TC.From.Step}
	if m.Config.LoRA > 0 {
		q.names = loraNames(m)
	} else {
		_, q.names = HeadPairs(Heads(m))
	}
	x.Opt = &q.probe
	x.TC.Steps = q.step + 1
	x.Val = x.Val[:1]
	if x.TC.TrainSample != nil {
		x.TC.TrainSample = x.TC.TrainSample[:1]
	}
	x.TrainAndReport(cli.NewPrinter(io.Discard), corpus)
	if q.drifts == nil {
		t.Fatalf("%s: the run took no step", c.name)
	}
	return q
}

// byKind groups the indices of q's pairs by their kind (kind), in the order
// the kinds first come.
func (q *probed) byKind() (kinds []string, at map[string][]int) {
	at = map[string][]int{}
	for i, n := range q.names {
		k := kind(n)
		if _, ok := at[k]; !ok {
			kinds = append(kinds, k)
		}
		at[k] = append(at[k], i)
	}
	return kinds, at
}

// TestOrbitPredictions (step 2, predicted first): for each checkpoint, the
// next step's isotropic null r/D and sin²θ between Adam's direction and its
// first moment, per kind of pair, from the moments alone: step 2's Results
// predict share/Null ≈ sin²θ, since the first moment's own share is far
// below Null. It logs no share along the orbit.
func TestOrbitPredictions(t *testing.T) {
	testutil.LongExperiment(t)
	for _, c := range orbitCases {
		t.Run(c.name, func(t *testing.T) {
			q := probeCheckpoint(t, c)
			kinds, at := q.byKind()
			for _, k := range kinds {
				var sin2 []float64
				for _, i := range at[k] {
					sin2 = append(sin2, q.drifts[i].Sin2)
				}
				lo, mid, hi := quantiles(sin2)
				null := q.pairs[at[k][0]].Null()
				t.Logf("%-8s step %5d %-6s ×%3d: Null %.4g; sin²θ %.3g / %.3g / %.3g; predicted share %.3g at the median",
					c.name, q.step, k, len(sin2), null, lo, mid, hi, null*mid)
			}
		})
	}
}

// TestOrbitShare (step 2, measured): for each checkpoint, per kind of pair,
// the least, median and largest over its pairs of the next step's share
// along the leaf over Null, the first moment's, sin²θ, and the share over
// the prediction (1 − sin²θ)·First + sin²θ·Null; and across the pairs of a
// kind the least-squares line of share/Null against sin²θ, whose slope step
// 2's Results predict positive and near 1, with the correlation. It fails t
// on the known answer, the mean share of one Gaussian velocity per pair
// within 5 standard errors of the mean Null (the isotropic null, exactly),
// and on the checklist's sign of the slope, which must be positive; the rest
// is the measurement, near 1 or not. After it, written once the shares were
// measured: the share of m rescaled by one rate per factor, over Null, and
// the ratio of those two rates, c_X/c_Y, which test whether Adam's rates per
// factor alone put the step on the leaf.
func TestOrbitShare(t *testing.T) {
	testutil.LongExperiment(t)
	for _, c := range orbitCases {
		t.Run(c.name, func(t *testing.T) {
			q := probeCheckpoint(t, c)
			kinds, at := q.byKind()
			for _, k := range kinds {
				var share, first, sin2, model, factor, ratio []float64
				var gauss, null, variance float64
				for _, i := range at[k] {
					p, d := &q.pairs[i], q.drifts[i]
					n := p.Null()
					share, first, sin2 = append(share, d.Share/n), append(first, d.First/n), append(sin2, d.Sin2)
					model = append(model, d.Share/((1-d.Sin2)*d.First+d.Sin2*n))
					factor, ratio = append(factor, q.factor[i]/n), append(ratio, q.ratio[i])
					gauss, null, variance = gauss+q.gauss[i], null+n, variance+p.NullVariance()
				}
				count := float64(len(at[k]))
				z := (gauss - null) / math.Sqrt(variance)
				if !(math.Abs(z) <= 5) {
					t.Errorf("%s %s: a Gaussian velocity's mean share %.4g, want the mean Null %.4g within 5 s.e. (%.2f)", c.name, k, gauss/count, null/count, z)
				}
				slope, icept := scaling.Line(sin2, share)
				_, sx := scaling.MeanSD(sin2)
				_, sy := scaling.MeanSD(share)
				r := slope * sx / sy // the correlation
				if !(slope > 0) {
					t.Errorf("%s %s: share/Null = %.3g·sin²θ %+.3g across the pairs, want a positive slope", c.name, k, slope, icept)
				}
				t.Logf("%-8s %-6s ×%3d: Null %.4g; a Gaussian's share %.4g (%+.2f s.e.); line share/Null = %.3g·sin²θ %+.3g, r = %.3f",
					c.name, k, len(share), null/count, gauss/count, z, slope, icept, r)
				for _, row := range []struct {
					name string
					xs   []float64
				}{{"share/Null", share}, {"First/Null", first}, {"sin²θ", sin2}, {"share/predicted", model}, {"factor/Null", factor}, {"c_X/c_Y", ratio}} {
					lo, mid, hi := quantiles(row.xs)
					t.Logf("    %-16s %10.4g %10.4g %10.4g", row.name, lo, mid, hi)
				}
			}
		})
	}
}
