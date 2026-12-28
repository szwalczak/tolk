package mlp

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/bigram"
	"tolk/internal/dataset"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// The experiments of step 6 of tasks/04-mlp.md, and the corpus that every
// experiment of the phase reads.

// corpus is a cleaned text as the experiments train on it: its characters as
// ids of tok, its length in UTF-8 bytes, and the split of D1 from MaxContext.
type corpus struct {
	name  string // the corpus, and its cut if any
	tok   *tokenizer.Char
	ids   []uint16
	bytes int
	split dataset.Positions
}

// baseline is bigram.Baseline of the counted bigram on train, scored on val: the
// bigram of phase 3 takes a text and lists of ints (D5 of tasks/08-tinystories.md).
func baseline(ids []uint16, train, val dataset.Ranges, v int) (loss, alpha float64) {
	return bigram.Baseline(dataset.Ints(ids), train.List(), val.List(), v)
}

// loadCorpus returns the corpus name, cut to its first cut characters if
// cut > 0 (D12), as cmd/mlp loads it, or skips t if it has not been fetched.
func loadCorpus(t *testing.T, name string, cut int) *corpus {
	t.Helper()
	text := testutil.Corpus(t, name)
	if cut > 0 {
		text = string([]rune(text)[:cut])
		name = fmt.Sprintf("%s cut to %d", name, cut)
	}
	tok := tokenizer.NewChar(text)
	ids, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	return &corpus{name: name, tok: tok, ids: dataset.Uint16s(ids), bytes: len(text),
		split: dataset.ChunkSplit(len(ids), 1000, 0.1, 0.1, 1).From(MaxContext)}
}

// TestInitialization measures derivation 10 on the main model (n = 8, d = 16,
// H = 256, tanh, seed 1) at D5's initialization, over the val positions of
// D1's split. For one context e, a pre-activation a = e·W₁[:, j] is a sum of
// Gaussians, so over the draw of W₁ it is exactly N(0, ‖e‖²/(n·d)): over C's
// draw too its variance is 1, and for the C that was drawn it is the mean of
// ‖e‖²/(n·d) over the contexts. A unit is saturated when |tanh(a)| > 0.99,
// |a| > atanh(0.99) = 2.65: for a ~ N(0, 1) that has probability 0.8%, and
// the mean of tanh′(a) = 1 − tanh²(a) is 0.61. Step 8(e) compares the share
// of saturated units after training with this one.
func TestInitialization(t *testing.T) {
	testutil.Experiment(t)
	edge := math.Atanh(0.99)
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			c := loadCorpus(t, name, 0)
			ids, v, pos := c.ids, c.tok.Size(), c.split.Val.List()
			m := New(mainModel(v, "tanh"), tensor.NewRNG(1))
			n, in, units := m.Config.Context, m.Config.Context*m.Config.Emb, m.Config.Hidden
			var count, saturated int
			var sum, sumSq, predicted, predictedShare, slope float64
			for batch := range slices.Chunk(pos, lossBatch) {
				e := m.Emb.Forward(m.contexts(ids, batch), n)
				a := m.Hidden[0].Forward(e)
				for r := range len(batch) {
					var norm float64 // ‖e‖² of row r
					for _, x := range e.Data[r*in : (r+1)*in] {
						norm += float64(x) * float64(x)
					}
					s := math.Sqrt(norm / float64(in)) // the standard deviation of row r's a over W₁
					predicted += norm / float64(in)
					predictedShare += math.Erfc(edge / (s * math.Sqrt2))
					for _, x := range a.Data[r*units : (r+1)*units] {
						ar := float64(x)
						sum, sumSq = sum+ar, sumSq+ar*ar
						y := math.Tanh(ar)
						slope += 1 - y*y
						if math.Abs(y) > 0.99 {
							saturated++
						}
					}
				}
				count += len(batch) * units
			}
			rows := float64(len(pos))
			mean := sum / float64(count)
			variance := sumSq/float64(count) - mean*mean
			predicted /= rows
			share, wantShare := float64(saturated)/float64(count), predictedShare/rows
			t.Logf("%d val positions × %d units: mean of a %.4f, variance %.4f; mean ‖e‖²/nd %.4f",
				len(pos), units, mean, variance, predicted)
			t.Logf("mean tanh′(a) %.4f; saturated units %.2f%%, %.2f%% from N(0, ‖e‖²/nd) row by row",
				slope/float64(count), 100*share, 100*wantShare)

			if !(math.Abs(variance/predicted-1) <= 0.05) {
				t.Errorf("variance %v, want within 5%% of the mean ‖e‖²/nd %v", variance, predicted)
			}
			if !(math.Abs(share/wantShare-1) <= 0.25) {
				t.Errorf("saturated share %v, want within 25%% of %v", share, wantShare)
			}
		})
	}
}

// stepErrors returns the largest error of the gradient check of the small
// model of the shape cfg (newSmall) at each step h of steps, over every
// parameter and the seeds 1 … seeds, dividing by the realized and by the
// nominal step, and the largest |g|. f is the loss in training mode
// (trainingLoss), whose gradient LossGrad adds.
func stepErrors(cfg Config, steps []float64, seeds int) (realized, nominal []float64, largest float64) {
	realized, nominal = make([]float64, len(steps)), make([]float64, len(steps))
	for seed := range uint64(seeds) {
		m, ids, pos := newSmall(seed+1, cfg)
		m.LossGrad(ids, pos)
		f := func() float64 { return trainingLoss(m, ids, pos) }
		for _, p := range m.Params() {
			for _, g := range p.Grad.Data {
				largest = max(largest, math.Abs(float64(g)))
			}
			for k, h := range steps {
				r, n := testutil.GradCheckSteps(f, p.W.Data, p.Grad.Data, h)
				realized[k], nominal[k] = max(realized[k], r), max(nominal[k], n)
			}
		}
	}
	return realized, nominal, largest
}

// logStepErrors logs what stepErrors returned for the model named name.
func logStepErrors(t *testing.T, name string, steps, realized, nominal []float64, largest float64) {
	t.Helper()
	t.Logf("%s: the largest |g| %.2f", name, largest)
	for k, h := range steps {
		t.Logf("%s, h = %.0e: largest error %.1e (realized step), %.1e (nominal step)", name, h, realized[k], nominal[k])
	}
}

// TestModelGradCheckStep measures the error of the gradient check of the
// whole model (derivation 11) against the step h, as step 5 measured it for a
// chain through the probe loss: the small model of TestModelGradCheck, all
// five parameters, the largest error over 8 seeds, dividing by the realized
// and by the nominal step. f is the mean cross-entropy, whose ∂f/∂Z =
// (P − Y)/B is smaller than the probe's r ~ N(0, 1), and so are the
// gradients and the rounding they carry: the floor should be below the
// chain's 8.3·10⁻⁵ (step 5's Results).
func TestModelGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	steps := []float64{1e-1, 3e-2, 1e-2, 5e-3, 3e-3, 1e-3, 3e-4, 1e-4}
	at := func(h float64) int { return slices.Index(steps, h) }
	for _, act := range acts {
		realized, nominal, largest := stepErrors(small(act), steps, 8)
		logStepErrors(t, act, steps, realized, nominal, largest)

		if ratio := realized[at(1e-1)] / realized[at(1e-2)]; !(ratio >= 50 && ratio <= 200) {
			t.Errorf("%s: from h = 0.1 to 0.01 the error falls %.0f times, want about 100 (h²)", act, ratio)
		}
		if ratio := realized[at(1e-4)] / realized[at(1e-3)]; !(ratio >= 3) {
			t.Errorf("%s: from h = 10⁻³ to 10⁻⁴ the error grows %.1f times, want several (1/h)", act, ratio)
		}
		if e := realized[at(testutil.GradStep32)]; !(e <= testutil.GradTol32/10) {
			t.Errorf("%s: error %v at h = %v, want ten times below the tolerance %v", act, e, testutil.GradStep32, testutil.GradTol32)
		}
	}
}

// TestDeepGradCheckStep is the experiment of step 2 of tasks/05-deep.md
// (derivation 14, D12): the error of the gradient check of the deep model
// against the step h, as TestModelGradCheckStep measured it for one hidden
// layer. The small model at L = 2, 4 and 8, tanh and GELU, randomized; the
// largest error over every parameter and 8 seeds, dividing by the realized
// and by the nominal step. A deeper chain is more curved (a larger c₃ in
// E(h) ≈ c₃·h² + δ/h), so the error at phase 4's h = 5·10⁻³ grows with depth,
// and at L = 8 a correct model fails phase 4's tolerance there by truncation
// alone; the best step moves down. The pair GradStepDeep and GradTolDeep
// holds, as phase 4's did, if every model's error at GradStepDeep is ten
// times below GradTolDeep.
//
// Step 5 measures the same models with LayerNorm. A LayerNorm divides by the
// σ of a row of H = 6 numbers, which can be small, so a deep chain of them is
// more curved still: from h = 3·10⁻² to 10⁻² the error falls faster than h²
// at L = 8 (higher orders still count there), and one model of the eight at
// L = 8 with tanh has a gradient of 9.8 and an error at GradStepDeep a fifth
// of the tolerance, with no better step. The checks run at L = 3 and 4, where
// every model is ten times below it; at L = 8 with LayerNorm the experiment
// asks for the tolerance itself, and from 3·10⁻² to 10⁻² only for a fall of
// at least 5 times. BatchNorm has an experiment of its own,
// TestBatchNormGradCheckStep.
func TestDeepGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	steps := []float64{3e-2, 1e-2, 5e-3, 3e-3, 2e-3, 1e-3, 3e-4, 1e-4}
	at := func(h float64) int { return slices.Index(steps, h) }
	for _, norm := range []string{"none", "layer"} {
		for _, act := range acts {
			for _, layers := range []int{2, 4, 8} {
				name := fmt.Sprintf("%s, L = %d, norm %s", act, layers, norm)
				realized, nominal, largest := stepErrors(withNorm(smallDeep(act, layers), norm), steps, 8)
				logStepErrors(t, name, steps, realized, nominal, largest)

				curved := norm == "layer" && layers == 8 // see above
				if ratio := realized[at(3e-2)] / realized[at(1e-2)]; !(ratio >= 5 && (curved || ratio <= 15)) {
					t.Errorf("%s: from h = 3·10⁻² to 10⁻² the error falls %.1f times, want about 9 (h²)", name, ratio)
				}
				if ratio := realized[at(1e-4)] / realized[at(1e-3)]; !(ratio >= 3) {
					t.Errorf("%s: from h = 10⁻³ to 10⁻⁴ the error grows %.1f times, want several (1/h)", name, ratio)
				}
				if e := realized[at(testutil.GradStep32)]; layers == 8 && !(e > testutil.GradTol32) {
					t.Errorf("%s: error %v at phase 4's h = %v, want above its tolerance %v", name, e, testutil.GradStep32, testutil.GradTol32)
				}
				limit := testutil.GradTolDeep / 10
				if curved {
					limit = testutil.GradTolDeep
				}
				if e := realized[at(testutil.GradStepDeep)]; !(e <= limit) {
					t.Errorf("%s: error %v at h = %v, want below %v (the tolerance is %v)", name, e, testutil.GradStepDeep, limit, testutil.GradTolDeep)
				}
			}
		}
	}
}

// TestBatchNormGradCheckStep is the experiment of step 6 of tasks/05-deep.md
// (derivation 14, D12): TestDeepGradCheckStep for the model with BatchNorm in
// training, at L = 1 to 4, where its checks run, and at 8. A BatchNorm
// divides by the σ of a column of B = 5 numbers, which moves with every entry
// of the column, so the model is more curved than with LayerNorm (the
// planning simulation found 3.8·10⁻⁴ at 10⁻³ for one model at L = 4, against
// 6.7·10⁻⁵ without a norm), and the best step moves below GradStepDeep. The
// steps are finer than TestDeepGradCheckStep's, around that best step.
//
// Measured on 16 seeds before the experiment was written: at GradStepDeep
// the worst model at L = 3 and 4 has a truncation error of 2.7·10⁻³, nearly
// the tolerance, and at L = 1, at phase 4's step, 3·10⁻³, three times phase
// 4's; at h = 4·10⁻⁴ to 5·10⁻⁴ the worst error over L ≤ 4 is the least, below
// 7·10⁻⁴. So the checks with BatchNorm use GradStepBatch = 5·10⁻⁴ with
// GradTolDeep at every depth, and the experiment asks: from 2·10⁻³ to 10⁻³
// the error falls 2.5 to 6 times (h²: 4); from 3·10⁻⁴ to 10⁻⁴ it grows at
// least one and a half times (1/h: 3, less where the truncation still counts at
// 3·10⁻⁴: twice on arm64, 1.9 times on amd64, whose products round twice);
// at L = 1 phase 4's pair fails; at L ≤ 4, every model is four times below
// the tolerance at GradStepBatch, not ten, and some model is above a third of
// it at GradStepDeep.
func TestBatchNormGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	steps := []float64{1e-2, 5e-3, 3e-3, 2e-3, 1e-3, 7e-4, 5e-4, 4e-4, 3e-4, 2e-4, 1e-4}
	at := func(h float64) int { return slices.Index(steps, h) }
	var atDeep float64 // the largest error at GradStepDeep over L ≤ 4
	for _, act := range acts {
		for _, layers := range []int{1, 2, 3, 4, 8} {
			name := fmt.Sprintf("%s, L = %d, norm batch", act, layers)
			realized, nominal, largest := stepErrors(withNorm(smallDeep(act, layers), "batch"), steps, 8)
			logStepErrors(t, name, steps, realized, nominal, largest)
			if layers == 8 {
				continue // no check runs there
			}
			atDeep = max(atDeep, realized[at(testutil.GradStepDeep)])

			if ratio := realized[at(2e-3)] / realized[at(1e-3)]; !(ratio >= 2.5 && ratio <= 6) {
				t.Errorf("%s: from h = 2·10⁻³ to 10⁻³ the error falls %.1f times, want about 4 (h²)", name, ratio)
			}
			if ratio := realized[at(1e-4)] / realized[at(3e-4)]; !(ratio >= 1.5) {
				t.Errorf("%s: from h = 3·10⁻⁴ to 10⁻⁴ the error grows %.1f times, want at least 1.5 (1/h)", name, ratio)
			}
			if e := realized[at(testutil.GradStep32)]; layers == 1 && !(e > testutil.GradTol32) {
				t.Errorf("%s: error %v at phase 4's h = %v, want above its tolerance %v", name, e, testutil.GradStep32, testutil.GradTol32)
			}
			if e := realized[at(testutil.GradStepBatch)]; !(e <= testutil.GradTolDeep/4) {
				t.Errorf("%s: error %v at h = %v, want four times below the tolerance %v", name, e, testutil.GradStepBatch, testutil.GradTolDeep)
			}
		}
	}
	if !(atDeep > testutil.GradTolDeep/3) {
		t.Errorf("the largest error at GradStepDeep over L ≤ 4 is %v, want above a third of the tolerance %v", atDeep, testutil.GradTolDeep)
	}
}

// TestResidualGradCheckStep is the experiment of step 7 of tasks/05-deep.md
// (derivation 14, D12): TestDeepGradCheckStep for the residual models, with
// each norm, at L = 2, 3, 4 and 8, on BatchNorm's finer steps. Measured on 8
// seeds before the experiment was written: a skip adds no curvature of its
// own, but a stream that grows makes larger numbers, and their rounding a
// higher floor. Without a norm the GELU stream doubles per block
// (TestStreamVariance), the largest |g| at L = 4 is 7.0, and the error at
// GradStepDeep, 5.5·10⁻⁴, is rounding (it grows as h falls); at L = 8 it is
// 142. With BatchNorm, GELU at L = 4 has 5.8·10⁻⁴ at GradStepBatch. So the
// pairs of gradPair hold for every residual model at L ≤ 4, where the checks
// run, five times below the tolerance and not ten: the experiment asks four,
// as TestBatchNormGradCheckStep does. At L = 8 no check runs; with BatchNorm
// and GELU the error stays near 5 down to h = 2·10⁻³ and is still 0.16 at
// 3·10⁻⁴ (the largest |g| is 20), a function too curved for any step of the
// list.
func TestResidualGradCheckStep(t *testing.T) {
	testutil.Experiment(t)
	steps := []float64{3e-2, 1e-2, 5e-3, 3e-3, 2e-3, 1e-3, 7e-4, 5e-4, 4e-4, 3e-4, 1e-4}
	for _, norm := range norms {
		for _, act := range acts {
			for _, layers := range []int{2, 3, 4, 8} {
				cfg := withResidual(withNorm(smallDeep(act, layers), norm))
				name := describe(cfg)
				realized, nominal, largest := stepErrors(cfg, steps, 8)
				logStepErrors(t, name, steps, realized, nominal, largest)
				step, tol := gradPair(cfg)
				if e := realized[slices.Index(steps, step)]; layers <= 4 && !(e <= tol/4) {
					t.Errorf("%s: error %v at gradPair's h = %v, want four times below the tolerance %v", name, e, step, tol)
				}
			}
		}
	}
}
