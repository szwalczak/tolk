package gpt2

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/diag"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/scaling"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The measurements of GPT-2 that step 1 of tasks/12-finetune.md takes (D1):
// its head's logits and its last norm's output on Tiny Shakespeare's val,
// which derivation 2 needs, and the size of its weights, against which
// derivation 6 sets a fine-tune's rates.

// lastNorm is an nn.Norm that keeps the output of its last Forward: in the
// place of a gpt.Model's Norm, LN_f's Y, the h of every row, which the model
// keeps for Backward and does not show.
type lastNorm struct {
	nn.Norm
	y *tensor.Tensor
}

func (l *lastNorm) Forward(x *tensor.Tensor, train bool) *tensor.Tensor {
	l.y = l.Norm.Forward(x, train)
	return l.y
}

// lseMean returns LSE(z) = ln Σ e^{z_i} and the mean z̄ of the logits z, in
// float64, the largest logit taken out of the sum so that no e^{z_i}
// overflows or underflows whole.
func lseMean(z []float32) (lse, mean float64) {
	top := float64(slices.Max(z))
	var sum, all float64
	for _, v := range z {
		sum += math.Exp(float64(v) - top)
		all += float64(v)
	}
	return top + math.Log(sum), all / float64(len(z))
}

// softplus is ln(1 + e^x) without overflow: max(x, 0) + ln(1 + e^{−|x|}).
func softplus(x float64) float64 { return max(x, 0) + math.Log1p(math.Exp(-math.Abs(x))) }

// quantile is the q-quantile of the ascending xs, the element at q·(n − 1)
// rounded.
func quantile(xs []float64, q float64) float64 {
	return xs[int(math.Round(q*float64(len(xs)-1)))]
}

// spread writes the mean, the standard deviation, the least, the 1st, 50th
// and 99th percentiles and the largest of xs, which it sorts.
func spread(xs []float64) string {
	mean, sd := scaling.MeanSD(xs)
	slices.Sort(xs)
	return fmt.Sprintf("mean %8.3f, sd %6.3f; min %8.3f, 1%% %8.3f, median %8.3f, 99%% %8.3f, max %8.3f",
		mean, sd, xs[0], quantile(xs, 0.01), quantile(xs, 0.5), quantile(xs, 0.99), xs[len(xs)-1])
}

// newRows is derivation 2's k, the rows that phase 12 adds to GPT-2's table:
// <|user|>, <|assistant|> and <|end|>.
const newRows = 3

// randomRowStd is derivation 2's σ of new rows drawn at random, gpt.New's
// std of a table.
const randomRowStd = 0.02

// predictedRise is derivation 2's rise of the loss of every old target of a
// row whose old logits have the normalizer e^{lse}, when newRows new ids
// each add e^{z} to it: ln(1 + newRows·e^{z − lse}). z is z̄ for rows at the
// mean, 0 for rows at 0, and σ²‖h‖²/2 for rows drawn from N(0, σ²I), whose
// e^{z_new} has the mean e^{σ²‖h‖²/2}, where ln(1 + x) being concave makes it
// a bound on the expected rise.
func predictedRise(z, lse float64) float64 { return softplus(math.Log(newRows) + z - lse) }

// TestGPT2Head is step 1's measurement of D1 of tasks/12-finetune.md for its
// derivation 2: GPT-2 scores Tiny Shakespeare's val as TestGPT2EvalCost does,
// in LossesAt's batches at S = 512, through LogitsAt, with LN_f in the place
// of the model's Norm kept by a lastNorm, and for each scored row, of logits z
// and LN_f's output h, it reads in float64
//   - LSE(z) = ln Σ e^{z_i}, the log of the head's normalizer;
//   - z̄ = (1/V) Σ z_i, the logit that a row at the mean of C's rows gives,
//     h·μ, since the head is C (tied, without a bias);
//   - ‖h‖, whose σ·‖h‖ is the spread of the logit of a row drawn from
//     N(0, σ²I);
//   - the loss LSE(z) − z_y, whose mean must be phase 10's 4.1135 nats to
//     the 4 places it printed, or the rows are not the ones phase 10 scored.
//
// It logs the spread of LSE(z), z̄, LSE(z) − z̄ and ‖h‖, then derivation 2's
// predictions of what k = 3 new rows do to the loss of an old target,
// from each row's own numbers: the rise of a row is ln(1 + Σ_new e^{z_new −
// LSE(z)}), the same for every old target of the row, so
//   - at the mean, z_new = z̄, the mean over the rows of ln(1 + 3·e^{z̄ − LSE}),
//     against the bound ln(1 + 3/V);
//   - at 0, z_new = 0, the mean of ln(1 + 3·e^{−LSE});
//   - at N(0, σ²I) with σ = 0.02, z_new ~ N(0, σ²‖h‖²) for a fixed h, whose
//     e^{z_new} has the mean e^{σ²‖h‖²/2}; ln(1 + x) is concave, so the
//     expected rise is at most the mean of ln(1 + 3·e^{σ²‖h‖²/2 − LSE}).
//
// Step 4 grows the model by each and measures the rise. The model is
// restored at the end. Skips without GPT-2's files or the corpus. About 2
// minutes and 2.6 GB:
//
//	LLM_LONG=1 go test -v -run 'TestGPT2Head$' ./internal/gpt2
func TestGPT2Head(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok := realGPT2(t)
	ids, val := shakespeareVal(t, tok)
	keep := &lastNorm{Norm: m.Norm}
	m.Norm = keep
	t.Cleanup(func() { m.Norm = keep.Norm })

	start := time.Now()
	n := len(val)
	lse, mean, gap, norm := make([]float64, 0, n), make([]float64, 0, n), make([]float64, 0, n), make([]float64, 0, n)
	var loss, atMean, atZero, atRandom float64
	d, v := m.Config.D, m.Config.V
	var buf gpt.Batch
	for b := range m.Config.Batches(&buf, ids, val, evalStride) {
		z := m.LogitsAt(b.IDs, b.T, b.Rows)
		for k, r := range b.Rows {
			row := z.Data[k*v : (k+1)*v]
			l, zbar := lseMean(row)
			hh := sumSquares(keep.y.Data[r*d : (r+1)*d])
			loss += l - float64(row[b.Targets[k]])
			atMean += predictedRise(zbar, l)
			atZero += predictedRise(0, l)
			atRandom += predictedRise(randomRowStd*randomRowStd*hh/2, l)
			lse, mean, gap, norm = append(lse, l), append(mean, zbar), append(gap, l-zbar), append(norm, math.Sqrt(hh))
		}
	}
	if len(lse) != n {
		t.Fatalf("%d rows scored, want val's %d positions", len(lse), n)
	}
	took := time.Since(start)
	nf := float64(n)
	loss /= nf
	meanNorm, _ := scaling.MeanSD(norm)

	var log strings.Builder
	fmt.Fprintf(&log, "%d rows of val at S = %d in %v; their loss %.4f nats an id (phase 10: 4.1135)\n", n, evalStride, took.Round(time.Second), loss)
	fmt.Fprintf(&log, "  LSE(z)        %s\n", spread(lse))
	fmt.Fprintf(&log, "  z̄             %s\n", spread(mean))
	fmt.Fprintf(&log, "  LSE(z) − z̄    %s\n", spread(gap))
	fmt.Fprintf(&log, "  ‖h‖           %s\n", spread(norm))
	fmt.Fprintf(&log, "  σ·‖h‖ at σ = %g: %.3f nats, the mean\n", randomRowStd, randomRowStd*meanNorm)
	fmt.Fprintf(&log, "derivation 2's predictions of the rise of an old target's loss, %d new rows (nats):\n", newRows)
	fmt.Fprintf(&log, "  at the mean    %.4g   (the bound ln(1 + %d/V) = %.4g)\n", atMean/nf, newRows, math.Log1p(newRows/float64(v)))
	fmt.Fprintf(&log, "  at 0           %.4g\n", atZero/nf)
	fmt.Fprintf(&log, "  at N(0, %g²)  at most %.4g, the expected", randomRowStd, atRandom/nf)
	t.Log("\n" + log.String())
	if !(math.Abs(loss-4.1135) <= 5e-5) {
		t.Errorf("the rows' mean loss %.6f, want phase 10's 4.1135 within half its last place", loss)
	}
}

// growInit is a way to set the new rows of TestGPT2Grow: their numbers, and
// the z of predictedRise for a row of mean logit z̄ and ‖h‖² = hh.
type growInit struct {
	name string
	rows []float32
	z    func(zbar, hh float64) float64
}

// TestGPT2Grow is step 4's check of derivation 2 of tasks/12-finetune.md on
// GPT-2 itself, in a model of its own, since Grow changes it: grown by the
// template's three rows (gpt.Model.Grow), it scores Tiny Shakespeare's val as
// TestGPT2Head does, three times, its new rows at the mean, as Grow sets
// them, at 0, and drawn from N(0, 0.02²) with seed 1. For every row of
// logits z' (V + 3 of them) and LN_f's output h it reads in float64
//   - GPT-2's loss, LSE(z) − z_y over the first V logits, whose mean must be
//     phase 10's 4.1135 nats, so that they are GPT-2's logits;
//   - the grown model's loss, LSE(z') − z'_y, and the rise between the two,
//     the same for every old target of the row, and the share of the row's
//     mass that the new ids take, 1 − e^{−rise};
//   - derivation 2's prediction of the rise from the row's own z̄, LSE(z)
//     and ‖h‖, as TestGPT2Head makes it (predictedRise).
//
// The first rows of the first batch, taken before the model grows, keep their
// bits in the old ids' logits after it, at GPT-2's shape, where the head's
// product is cut into tiles of columns (phase 10). At the mean every row's
// rise is at most ln(1 + 3/V), and the mean rise is the prediction's within
// 10⁻³ of itself: the new logit is h·μ in float32, z̄ in float64, and it logs
// the largest gap between the two. At 0 the new logits are 0, to the bit,
// and the rise is the prediction's within 10⁻⁹ of itself. At random it logs
// the rise against the rise at 0 and against the concave bound, which holds
// for the draws' expectation, not for one draw. Skips without GPT-2's files
// or the corpus. About 6 minutes and 2.7 GB:
//
//	LLM_LONG=1 go test -v -run 'TestGPT2Grow$' ./internal/gpt2
func TestGPT2Grow(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok, err := Load(testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	ids, val := shakespeareVal(t, tok)
	keep := &lastNorm{Norm: m.Norm}
	m.Norm = keep
	v, d := m.Config.V, m.Config.D
	const firstRows = 16
	var buf gpt.Batch
	var before []float32
	for b := range m.Config.Batches(&buf, ids, val, evalStride) {
		before = slices.Clone(m.LogitsAt(b.IDs, b.T, b.Rows).Data[:firstRows*v])
		break
	}

	m.Grow(newRows)
	w := v + newRows
	news := m.Tok.Table.W.Data[v*d:]
	bound := math.Log1p(newRows / float64(v))
	const sigma2 = randomRowStd * randomRowStd
	var log strings.Builder
	fmt.Fprintf(&log, "GPT-2 grown by %d rows, %d rows of val at S = %d; the bound ln(1 + %d/V) = %.4g nats\n", newRows, len(val), evalStride, newRows, bound)
	var zeroRise float64
	for _, in := range []growInit{
		{"the mean", slices.Clone(news), func(zbar, _ float64) float64 { return zbar }},
		{"0", make([]float32, newRows*d), func(_, _ float64) float64 { return 0 }},
		{fmt.Sprintf("N(0, %g²)", randomRowStd), tensor.Randn(tensor.NewRNG(1), newRows, d).Scale(randomRowStd).Data,
			func(_, hh float64) float64 { return sigma2 * hh / 2 }},
	} {
		copy(news, in.rows)
		start := time.Now()
		var base, loss, rise, predicted, mass, worst, gap float64
		var nonzero int
		first := true
		for b := range m.Config.Batches(&buf, ids, val, evalStride) {
			z := m.LogitsAt(b.IDs, b.T, b.Rows)
			if first {
				for r := range firstRows {
					if !testutil.SameBits(z.Data[r*w:r*w+v], before[r*v:(r+1)*v]) {
						t.Fatalf("at %s, row %d of the first batch: the old ids' logits changed", in.name, r)
					}
				}
				first = false
			}
			for k, r := range b.Rows {
				row := z.Data[k*w : (k+1)*w]
				l, zbar := lseMean(row[:v])
				all, _ := lseMean(row)
				y := float64(row[b.Targets[k]])
				up := all - l
				base, loss, rise, mass = base+l-y, loss+all-y, rise+up, mass-math.Expm1(-up)
				worst = max(worst, up)
				predicted += predictedRise(in.z(zbar, sumSquares(keep.y.Data[r*d:(r+1)*d])), l)
				gap = max(gap, math.Abs(float64(row[v])-zbar))
				if slices.ContainsFunc(row[v:], func(x float32) bool { return x != 0 }) {
					nonzero++
				}
			}
		}
		n := float64(len(val))
		base, loss, rise, predicted, mass = base/n, loss/n, rise/n, predicted/n, mass/n
		fmt.Fprintf(&log, "new rows at %s (%v):\n", in.name, time.Since(start).Round(time.Second))
		fmt.Fprintf(&log, "  loss %.6f nats, GPT-2's %.6f\n", loss, base)
		fmt.Fprintf(&log, "  rise %.6g nats, the largest %.6g; derivation 2 predicts %.6g (%+.2e of it)\n", rise, worst, predicted, rise/predicted-1)
		fmt.Fprintf(&log, "  the new ids' share of the mass %.6g\n", mass)
		if !(math.Abs(base-4.1135) <= 5e-5) {
			t.Errorf("at %s, GPT-2's mean loss %.6f, want phase 10's 4.1135 within half its last place", in.name, base)
		}
		switch in.name {
		case "the mean":
			fmt.Fprintf(&log, "  the largest rise is %.3g of the bound; |h·μ − z̄| at most %.3g\n", worst/bound, gap)
			if !(worst <= bound) {
				t.Errorf("at the mean, a row's rise %g, past the bound %g", worst, bound)
			}
			if !(math.Abs(rise-predicted) <= 1e-3*predicted) {
				t.Errorf("at the mean, the rise %g, want the prediction %g within 10⁻³ of it", rise, predicted)
			}
		case "0":
			zeroRise = rise
			if nonzero > 0 {
				t.Errorf("at 0, %d rows have a new logit other than 0", nonzero)
			}
			if !(math.Abs(rise-predicted) <= 1e-9*predicted) {
				t.Errorf("at 0, the rise %.12g, want the prediction %.12g within 10⁻⁹ of it", rise, predicted)
			}
		default:
			fmt.Fprintf(&log, "  %+.4g nats from the rise at 0; the concave bound is %.4g nats above the rise", rise-zeroRise, predicted-rise)
		}
	}
	t.Log("\n" + log.String())
}

// sumSquares is Σ x² over xs, in float64: ‖h‖² of a row of LN_f's output.
func sumSquares(xs []float32) float64 {
	var sq float64
	for _, x := range xs {
		sq += float64(x) * float64(x)
	}
	return sq
}

// rms is the root mean square over every entry of ps, √(Σ x² / n), in
// float64: a parameter's size, or σ_W of several together.
func rms(ps ...*nn.Param) float64 {
	var sq float64
	n := 0
	for _, p := range ps {
		sq += sumSquares(p.W.Data)
		n += len(p.W.Data)
	}
	return math.Sqrt(sq / float64(n))
}

// blockParams are the parameters of a block, by the name the table of
// TestGPT2Weights gives them, and the group whose σ_W each counts in:
// "matrices", "gains", or none.
var blockParams = []struct {
	name, group string
	of          func(b *gpt.Block) *nn.Param
}{
	{"LN₁ γ", "gains", func(b *gpt.Block) *nn.Param { return b.LN1.Params()[0] }},
	{"LN₁ β", "", func(b *gpt.Block) *nn.Param { return b.LN1.Params()[1] }},
	{"Proj W", "matrices", func(b *gpt.Block) *nn.Param { return b.Attn.Proj.W }},
	{"Proj b", "", func(b *gpt.Block) *nn.Param { return b.Attn.Proj.B }},
	{"Out W", "matrices", func(b *gpt.Block) *nn.Param { return b.Attn.Out.W }},
	{"Out b", "", func(b *gpt.Block) *nn.Param { return b.Attn.Out.B }},
	{"LN₂ γ", "gains", func(b *gpt.Block) *nn.Param { return b.LN2.Params()[0] }},
	{"LN₂ β", "", func(b *gpt.Block) *nn.Param { return b.LN2.Params()[1] }},
	{"Fc₁ W", "matrices", func(b *gpt.Block) *nn.Param { return b.Fc1.W }},
	{"Fc₁ b", "", func(b *gpt.Block) *nn.Param { return b.Fc1.B }},
	{"Fc₂ W", "matrices", func(b *gpt.Block) *nn.Param { return b.Fc2.W }},
	{"Fc₂ b", "", func(b *gpt.Block) *nn.Param { return b.Fc2.B }},
}

// fineTuneRates are D11's four rates of tasks/12-finetune.md.
var fineTuneRates = []float64{1e-5, 3e-5, 1e-4, 3e-4}

// TestGPT2Weights is step 1's measurement of the size of GPT-2's weights (D1
// of tasks/12-finetune.md), against which its derivation 6 sets a
// fine-tune's rates: Adam moves a weight by about η a step, whatever its
// gradient, so the ratio of an update to the weights it changes is about
// η/σ_W. For C, P, LN_f's γ and β, and each of a block's twelve parameters,
// the least and the largest over the 12 blocks, it logs the root mean square
// and the standard deviation (diag.Summarize's, diag.Ratio's denominator).
// Then σ_W, the root mean square over every entry of the blocks' four
// matrices, and of C, and the ratio η/σ_W at D11's four rates for each, and
// for the norms' gains. Skips without GPT-2's files. About 3 s.
//
//	go test -v -run 'TestGPT2Weights$' ./internal/gpt2
func TestGPT2Weights(t *testing.T) {
	testutil.Experiment(t)
	m, _ := realGPT2(t)
	var log strings.Builder
	fmt.Fprintf(&log, "%-8s %6s %21s %21s\n", "", "count", "rms: least – largest", "sd: least – largest")
	row := func(name string, ps []*nn.Param) {
		lo, hi, slo, shi := math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1)
		for _, p := range ps {
			r, sd := rms(p), diag.Summarize(p.W.Data).Std
			lo, hi, slo, shi = min(lo, r), max(hi, r), min(slo, sd), max(shi, sd)
		}
		fmt.Fprintf(&log, "%-8s %6d %10.4f – %8.4f %10.4f – %8.4f\n", name, len(ps), lo, hi, slo, shi)
	}
	row("C", []*nn.Param{m.Tok.Table})
	row("P", []*nn.Param{m.Pos.Table})
	groups := map[string][]*nn.Param{"gains": {m.Norm.Params()[0]}}
	for _, k := range blockParams {
		var ps []*nn.Param
		for _, b := range m.Blocks {
			ps = append(ps, k.of(b))
		}
		row(k.name, ps)
		if k.group != "" {
			groups[k.group] = append(groups[k.group], ps...)
		}
	}
	row("LN_f γ", []*nn.Param{m.Norm.Params()[0]})
	row("LN_f β", []*nn.Param{m.Norm.Params()[1]})

	fmt.Fprintf(&log, "the ratio η/σ_W of an update of about η:\n%-28s %8s", "", "σ_W")
	for _, eta := range fineTuneRates {
		fmt.Fprintf(&log, " %9s", fmt.Sprintf("η = %g", eta))
	}
	for _, g := range []struct {
		name string
		ps   []*nn.Param
	}{
		{"the blocks' 48 matrices", groups["matrices"]},
		{"C", []*nn.Param{m.Tok.Table}},
		{"the 25 norms' gains", groups["gains"]},
	} {
		s := rms(g.ps...)
		fmt.Fprintf(&log, "\n%-28s %8.4f", g.name, s)
		for _, eta := range fineTuneRates {
			fmt.Fprintf(&log, " %9.2g", eta/s)
		}
	}
	t.Log("\n" + log.String())
}

// TestHeadArithmetic: the float64 arithmetic of TestGPT2Head and
// TestGPT2Weights against its formulas, written out, among them logits whose
// e^z a direct sum would overflow or lose, and a quantile that falls between
// two elements.
func TestHeadArithmetic(t *testing.T) {
	const tol = 1e-12
	e := math.E
	for _, tt := range []struct {
		z         []float32
		lse, mean float64
	}{
		{[]float32{0, 0}, math.Ln2, 0},
		{[]float32{1, 2, 3}, math.Log(e + e*e + e*e*e), 2},
		{[]float32{-1000, -1000, -1000, -1000}, -1000 + math.Log(4), -1000}, // e^{−1000} is 0 in float64
		{[]float32{1000, 0}, 1000, 500},                                     // e^{1000} is +Inf
		{[]float32{-250, -251}, -250 + math.Log1p(1/e), -250.5},
	} {
		lse, mean := lseMean(tt.z)
		if !(math.Abs(lse-tt.lse) <= tol*max(1, math.Abs(tt.lse))) || !(math.Abs(mean-tt.mean) <= tol*max(1, math.Abs(tt.mean))) {
			t.Errorf("lseMean(%v) = %v, %v; want %v, %v", tt.z, lse, mean, tt.lse, tt.mean)
		}
	}
	for _, tt := range []struct{ x, want float64 }{
		{0, math.Ln2},
		{1, math.Log(1 + e)},
		{-1, math.Log(1 + 1/e)},
		{-40, math.Exp(-40)},   // ln(1 + ε) = ε to float64's precision
		{800, 800},             // e^{800} is +Inf
		{-800, math.Exp(-800)}, // 0
	} {
		if got := softplus(tt.x); !(math.Abs(got-tt.want) <= tol*max(math.Abs(tt.want), math.SmallestNonzeroFloat64)) {
			t.Errorf("softplus(%v) = %v, want %v", tt.x, got, tt.want)
		}
	}
	xs := []float64{0, 10, 20, 30}
	for _, tt := range []struct{ q, want float64 }{{0, 0}, {0.3, 10}, {0.5, 20}, {0.6, 20}, {1, 30}} {
		if got := quantile(xs, tt.q); got != tt.want {
			t.Errorf("quantile(%v, %v) = %v, want %v", xs, tt.q, got, tt.want)
		}
	}
	if got := sumSquares([]float32{3, -4}); got != 25 {
		t.Errorf("sumSquares(3, −4) = %v, want 25", got)
	}
	a, b := &nn.Param{W: tensor.FromSlice([]float32{3, -4}, 2)}, &nn.Param{W: tensor.FromSlice([]float32{0}, 1)}
	for _, tt := range []struct {
		ps   []*nn.Param
		want float64
	}{
		{[]*nn.Param{a}, math.Sqrt(12.5)},
		{[]*nn.Param{a, b}, math.Sqrt(25.0 / 3)}, // over all three entries, not the mean of the two
	} {
		if got := rms(tt.ps...); !(math.Abs(got-tt.want) <= tol) {
			t.Errorf("rms of %d parameters = %v, want %v", len(tt.ps), got, tt.want)
		}
	}
}
