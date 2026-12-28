package scaling

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/gpu/gputest"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/symmetry"
	"tolk/internal/testutil"
)

// Step 1 of tasks/12c-symmetry.md, its logged run (D7): S27 at seed 1 on
// the GPU under symmetry.Watch, which measures every step on the CPU: each
// head's balance split into derivation 2's three parts, and each matrix's
// norm, direction and angle against derivation 5's path.

// warpingDir is the directory of the logged run's files, not in git.
var warpingDir = filepath.Join(testutil.CheckpointDir, "phase12c", "warping")

// warpingJob is the logged run: phase 11's baseline at seed 1 (archJob), its
// initialization from seed 1 and its batches from 2, named s27-seed1. Its
// val and log must be that run's to the bit, since Watch takes AdamW's steps
// (D7).
func warpingJob() job {
	j := archJob(archVariants[0], 1)
	j.Name = "s27-seed1"
	return j
}

// pairBalance is a pair of a run under Watch at the run's end: its name,
// values.l.h or scores.l.h; the Frobenius norms of its balance at the start,
// D0, and at the end, DT, and of Left = D_T − Shrink·D_0, what decay alone
// leaves unexplained; of the three parts summed over the run (Watch.Sums),
// of the identity's residual D_T − D_0 − Σ parts, and Σ Floor; and the
// traces of D_0, D_T and the three sums.
type pairBalance struct {
	Name                                 string
	D0, DT, Left                         float64
	Opt, Decay, Finite, Res, Floor       float64
	TrD0, TrDT, TrOpt, TrDecay, TrFinite float64
}

// balanceFile is <name>-balance.json of a run under Watch: Shrink over the
// run's rates at its λ, and every pair at the end.
type balanceFile struct {
	Shrink float64
	Pairs  []pairBalance
}

// watchWrapper is the harness's wrapper of the logged run (step 1): it
// trains x under a symmetry.Watch of its AdamW, whose CSV goes into
// path-watch.csv as the run goes, and at the end writes every pair's
// pairBalance into path-balance.json. It returns an error unless x's
// optimizer is an Adam, and those of the files.
func watchWrapper(x *recipe.Run, path string) (optim.Optimizer, func() error, error) {
	adam, ok := x.Opt.(*optim.Adam)
	if !ok {
		return nil, nil, fmt.Errorf("Watch wraps an Adam, not %T", x.Opt)
	}
	f, err := os.Create(path + "-watch.csv")
	if err != nil {
		return nil, nil, err
	}
	m := x.Model.(*gpt.Model)
	w := symmetry.NewWatch(adam, m, f)
	finish := func() error {
		if err := errors.Join(w.Err(), f.Close()); err != nil {
			return err
		}
		b := balanceFile{Shrink: symmetry.Shrink(runRates(x), x.Recipe.WD)}
		start, sums := w.Start(), w.Sums()
		pairs, names := symmetry.HeadPairs(symmetry.Heads(m))
		for i, p := range pairs {
			b.Pairs = append(b.Pairs, balanceOf(names[i], p, start[i], sums[i], b.Shrink))
		}
		return writeJSON(path+"-balance.json", b)
	}
	return w, finish, nil
}

// runRates returns the rate of each of x's steps, as its schedule gives it.
func runRates(x *recipe.Run) []float32 {
	rates := make([]float32, x.Recipe.Steps)
	for s := range rates {
		rates[s] = x.TC.LR(s)
	}
	return rates
}

// balanceOf returns the pairBalance of the pair p at a run's end, named
// name, whose balance at the start was d0 and whose parts summed to s.
func balanceOf(name string, p symmetry.Pair, d0 []float64, s symmetry.Parts, shrink float64) pairBalance {
	dt := p.Balance()
	k := p.K
	left, res := make([]float64, len(dt)), make([]float64, len(dt))
	sum := s.Sum()
	for j := range dt {
		left[j] = dt[j] - shrink*d0[j]
		res[j] = dt[j] - d0[j] - sum[j]
	}
	return pairBalance{Name: name,
		D0: frob(d0), DT: frob(dt), Left: frob(left),
		Opt: frob(s.Optimizer), Decay: frob(s.Decay), Finite: frob(s.Finite), Res: frob(res), Floor: s.Floor,
		TrD0: trace(d0, k), TrDT: trace(dt, k), TrOpt: trace(s.Optimizer, k), TrDecay: trace(s.Decay, k), TrFinite: trace(s.Finite, k)}
}

// frob returns the Frobenius norm of a.
func frob(a []float64) float64 {
	var s float64
	for _, x := range a {
		s += x * x
	}
	return math.Sqrt(s)
}

// trace returns the trace of a k×k matrix.
func trace(a []float64, k int) float64 {
	var s float64
	for i := range k {
		s += a[i*k+i]
	}
	return s
}

// anglePath returns derivation 5's path of a matrix of c entries from the
// norm r0, at the rates of a run of S27's AdamW (λ = 0.1, β₁ = 0.9).
func anglePath(r0 float64, c int, rates []float32) (norms, angles []float64) {
	return symmetry.AnglePath(r0, c, rates, s27().WD, optim.AdamBeta1)
}

// warpWindows are the stretches of S27's steps at which step 1 reads the
// angles: the last 30 of the warmup, at the peak rate; around the middle;
// the last 100.
var warpWindows = [][2]int{{300, 330}, {1600, 1700}, {3200, 3300}}

// mean returns the mean of xs[lo:hi].
func mean(xs []float64, lo, hi int) float64 {
	var s float64
	for _, x := range xs[lo:hi] {
		s += x
	}
	return s / float64(hi-lo)
}

// TestWarpingPredictions (step 1, predicted first): derivation 5's path of
// every matrix of S27 at seed 1, from its norm at the initialization, which
// recipe.New draws again, at the run's own rates: its angle at the end of
// the warmup, in the middle and at the end, and its norm at the end, beside
// the equilibrium angle √(2ηλ·k) at the peak rate. It reads no run, and
// skips without TinyStories' tokens.
func TestWarpingPredictions(t *testing.T) {
	r := s27()
	c, err := recipe.Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	rates := runRates(x)
	k := symmetry.NoiseShare(optim.AdamBeta1)
	t.Logf("the equilibrium angle at the peak rate %v: √(2ηλk) = %.4g rad (k = %.4f)", r.LR, math.Sqrt(2*r.LR*r.WD*k), k)
	names, ws := symmetry.Matrices(x.Model.(*gpt.Model))
	for i, w := range ws {
		r0 := frob(testutil.Float64s(w.W))
		norms, angles := anglePath(r0, len(w.W.Data), rates)
		var at []string
		for _, win := range warpWindows {
			at = append(at, fmt.Sprintf("%.3g", mean(angles, win[0], win[1])))
		}
		t.Logf("  %-6s %7d entries: r0 %7.3f; angle %s rad at steps %v; r at the end %.3f",
			names[i], len(w.W.Data), r0, strings.Join(at, ", "), warpWindows, norms[len(rates)])
	}
}

// TestWarping (step 1, the logged run): S27 at seed 1 trained on the GPU
// under Watch (warpingJob), or its files read back from warpingDir. It
// checks, and fails without:
//   - phase 11's baseline at seed 1, if its files are there: the same val to
//     the bit and the same log to the byte (D7);
//   - derivation 2's identity on every pair at every step, the residual of
//     the sums within Σ Floor (the watch CSV), and at the end (the balance
//     JSON).
//
// It logs warpReport's analysis.
func TestWarping(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarnessIn(t, warpingDir, s27())
	h.wrap = watchWrapper
	j := warpingJob()
	res := h.must(t, j)
	path := filepath.Join(h.dir, j.Name)
	archSameAsBase(t, path, res, 1)
	b, err := os.ReadFile(path + "-balance.json")
	if err != nil {
		t.Fatal(err)
	}
	var bal balanceFile
	if err := json.Unmarshal(b, &bal); err != nil {
		t.Fatal(err)
	}
	cols, err := readWatch(path + "-watch.csv")
	if err != nil {
		t.Fatal(err)
	}
	warpReport(t, bal, cols, j.Recipe)
}

// archSameAsBase checks a run under Watch, whose files are path.csv and the
// others and whose result is res, against phase 11's baseline at its seed,
// the same job under another name: the same val to the bit, and the same log
// to the byte. It logs instead that it cannot if that run is not there.
func archSameAsBase(t *testing.T, path string, res result, seed uint64) {
	t.Helper()
	base := filepath.Join(runsDir, "architectures", archJob(archVariants[0], seed).Name)
	old, err := load(base, archJob(archVariants[0], seed))
	if errors.Is(err, fs.ErrNotExist) {
		t.Logf("%v: the run is not compared with phase 11's baseline", err)
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	diff, err := sameFile(path+".csv", base+".csv")
	if err != nil {
		t.Fatal(err)
	}
	switch {
	case res.Val != old.Val:
		t.Errorf("the run under Watch: val %v, want phase 11's baseline's %v to the bit", res.Val, old.Val)
	case diff != "":
		t.Errorf("the run under Watch: its log is not phase 11's baseline's: %s", diff)
	default:
		t.Logf("the run under Watch is phase 11's baseline at seed %d: val %.6f to the bit, its log to the byte", seed, res.Val)
	}
}

// watchCols is a Watch's CSV by column: its header's names and each
// column's numbers, one per step.
type watchCols struct {
	names []string
	cols  map[string][]float64
}

// readWatch reads a Watch's CSV at path.
func readWatch(path string) (watchCols, error) {
	f, err := os.Open(path)
	if err != nil {
		return watchCols{}, err
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return watchCols{}, fmt.Errorf("%s: %w", path, err)
	}
	if len(rows) < 2 {
		return watchCols{}, fmt.Errorf("%s: %d rows, want a header and a step", path, len(rows))
	}
	w := watchCols{names: rows[0], cols: make(map[string][]float64, len(rows[0]))}
	for i, row := range rows[1:] {
		for j, v := range row {
			x, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return watchCols{}, fmt.Errorf("%s: row %d: %w", path, i+1, err)
			}
			w.cols[rows[0][j]] = append(w.cols[rows[0][j]], x)
		}
	}
	return w, nil
}

// warpReport logs step 1's analysis of the logged run and fails t where
// derivation 2's identity does not hold:
//   - the identity on every pair, res ≤ floor at every step of the CSV and
//     at the end;
//   - per kind of pair, the least, median and largest over the heads of
//     ‖D_T‖/‖D_0‖, ‖D_T − Shrink·D_0‖/‖D_0‖, and the three sums' norms over
//     ‖D_0‖, with the traces' share of each sum: how much of the balance's
//     move each part made;
//   - per matrix, the measured angle over warpWindows against derivation 5's
//     path from the run's own first norm, the mean cos(w, u), the mean
//     ‖u‖²/(C·k) of the noise model, and the norm at the end against the
//     path's;
//   - with LLM_CHARTS, the angles of block 0's four matrices against their
//     paths (warping-angles.svg).
func warpReport(t *testing.T, bal balanceFile, w watchCols, r recipe.Recipe) {
	t.Helper()
	checkIdentity(t, bal, w, r.Steps)
	t.Logf("decay alone: D_T = %.4f·D_0", bal.Shrink)
	for _, kind := range []string{"values", "scores"} {
		var grow, left, opt, decay, fin, trOpt, trDecay, trFin []float64
		for _, p := range bal.Pairs {
			if !strings.HasPrefix(p.Name, kind+".") {
				continue
			}
			grow, left = append(grow, p.DT/p.D0), append(left, p.Left/p.D0)
			opt, decay, fin = append(opt, p.Opt/p.D0), append(decay, p.Decay/p.D0), append(fin, p.Finite/p.D0)
			trOpt, trDecay, trFin = append(trOpt, p.TrOpt/p.TrD0), append(trDecay, p.TrDecay/p.TrD0), append(trFin, p.TrFinite/p.TrD0)
		}
		t.Logf("%s ×%d (least / median / largest):", kind, len(grow))
		for _, row := range []struct {
			name string
			xs   []float64
		}{
			{"‖D_T‖/‖D_0‖", grow}, {"‖D_T − Shrink·D_0‖/‖D_0‖", left},
			{"‖Σ Optimizer‖/‖D_0‖", opt}, {"‖Σ Decay‖/‖D_0‖", decay}, {"‖Σ Finite‖/‖D_0‖", fin},
			{"tr Σ Optimizer / tr D_0", trOpt}, {"tr Σ Decay / tr D_0", trDecay}, {"tr Σ Finite / tr D_0", trFin},
		} {
			lo, mid, hi := quantile3(row.xs)
			t.Logf("  %-26s %9.4g %9.4g %9.4g", row.name, lo, mid, hi)
		}
	}

	rates := make([]float32, r.Steps)
	for s, lr := range w.cols["lr"] {
		rates[s] = float32(lr)
	}
	k := symmetry.NoiseShare(optim.AdamBeta1)
	sizes := matrixSizes(r)
	t.Logf("per matrix: the angle measured / derivation 5's path over steps %v; mean cos(w, u); mean ‖u‖²/(C·k); r at the end measured / path's", warpWindows)
	var series []plot.Series
	for _, name := range w.names {
		base, ok := strings.CutSuffix(name, ".angle")
		if !ok {
			continue
		}
		norms, angles, us, coss := w.cols[base+".norm"], w.cols[name], w.cols[base+".u"], w.cols[base+".cos"]
		c := sizes[base]
		pn, pa := anglePath(norms[0], c, rates)
		var ratio []string
		for _, win := range warpWindows {
			ratio = append(ratio, fmt.Sprintf("%.3f", mean(angles, win[0], win[1])/mean(pa, win[0], win[1])))
		}
		noise := make([]float64, len(us))
		for s, u := range us {
			noise[s] = u * u / (float64(c) * k)
		}
		end := norms[len(norms)-1] // the norm before the last step; the path's at the same step
		t.Logf("  %-6s %s; cos %+.4f; ‖u‖²/(Ck) %.3f; r %.3f / %.3f",
			base, strings.Join(ratio, " "), mean(coss, 0, len(coss)), mean(noise, 0, len(noise)), end, pn[len(norms)-1])
		if strings.HasSuffix(base, ".0") {
			series = append(series, plot.Series{Name: base, Y: angles}, plot.Series{Name: base + " path", Y: pa})
		}
	}
	steps := make([]float64, r.Steps)
	for s := range steps {
		steps[s] = float64(s)
	}
	testutil.DrawChart(t, "warping-angles", func(out io.Writer) error {
		return plot.Lines(out, "The angle of a step: S27 at seed 1, block 0, and derivation 5's path", "step", "angle (rad)", steps, series)
	})
}

// checkIdentity fails t unless a run under Watch of steps steps, whose
// balance file is bal and whose CSV is w, holds derivation 2's identity on
// every pair: res ≤ floor at every step of the CSV, and at the end. It logs
// the largest res/floor.
func checkIdentity(t *testing.T, bal balanceFile, w watchCols, steps int) {
	t.Helper()
	worst := 0.0
	for _, p := range bal.Pairs {
		res, floor := w.cols[p.Name+".res"], w.cols[p.Name+".floor"]
		if len(res) != steps || len(floor) != steps {
			t.Fatalf("%s: %d and %d steps in the CSV, want %d", p.Name, len(res), len(floor), steps)
		}
		for s := range res {
			worst = max(worst, res[s]/floor[s])
			if !(res[s] <= floor[s]) {
				t.Errorf("%s at step %d: res %.3g, want ≤ floor %.3g", p.Name, s, res[s], floor[s])
			}
		}
		if !(p.Res <= p.Floor) || p.Floor != floor[steps-1] {
			t.Errorf("%s at the end: res %.3g and floor %.3g, want res ≤ floor, the CSV's last %.3g", p.Name, p.Res, p.Floor, floor[steps-1])
		}
	}
	t.Logf("derivation 2's identity: the residual at most %.3g of Σ Floor, every pair at every step", worst)
}

// TestWatchHarness: the harness with watchWrapper on a small GPT
// (smallJob) on the GPU: the run under Watch has the val and the log of the
// run without it, to the bit and to the byte, and leaves a watch CSV of a
// row per step and a balance file of a pair per head's values and scores,
// which hold derivation 2's identity (checkIdentity). The second call of
// the job reads it back and trains nothing. A fine-tune's job under the
// wrapper is refused, and trains nothing.
func TestWatchHarness(t *testing.T) {
	ctx := gputest.Context(t)
	j := smallJob("watched", 1, 2, 0)
	c, err := recipe.Load(testutil.CorpusDir(t, smallText()), j.Recipe)
	if err != nil {
		t.Fatal(err)
	}
	plain := &harness{ctx: ctx, c: c, dir: t.TempDir()}
	watched := &harness{ctx: ctx, c: c, dir: t.TempDir(), wrap: watchWrapper}
	want, got := plain.must(t, j), watched.must(t, j)
	if got.Val != want.Val {
		t.Errorf("val under Watch %v, want %v to the bit", got.Val, want.Val)
	}
	if diff, err := sameFile(filepath.Join(watched.dir, j.Name+".csv"), filepath.Join(plain.dir, j.Name+".csv")); err != nil || diff != "" {
		t.Errorf("the log under Watch: %s %v", diff, err)
	}
	path := filepath.Join(watched.dir, j.Name)
	b, err := os.ReadFile(path + "-balance.json")
	if err != nil {
		t.Fatal(err)
	}
	var bal balanceFile
	if err := json.Unmarshal(b, &bal); err != nil {
		t.Fatal(err)
	}
	w, err := readWatch(path + "-watch.csv")
	if err != nil {
		t.Fatal(err)
	}
	heads := j.Recipe.Layers * j.Recipe.Heads
	if len(bal.Pairs) != 2*heads || bal.Pairs[0].Name != "values.0.0" || bal.Pairs[3].Name != "scores.0.1" || !(bal.Shrink > 0 && bal.Shrink < 1) {
		t.Errorf("the balance file: Shrink %v, pairs %+v", bal.Shrink, bal.Pairs)
	}
	checkIdentity(t, bal, w, j.Recipe.Steps)
	if again := watched.must(t, j); !reflect.DeepEqual(again, got) || watched.trained != 1 {
		t.Errorf("the second call trained %d jobs, result %+v; want 1 and %+v", watched.trained, again, got)
	}

	dir := tinyChat(t, tinyConvs)
	ft := ftJob("wrapped", tinyTune(false))
	fc, err := recipe.Load(dir, ft.Recipe)
	if err != nil {
		t.Fatal(err)
	}
	tune := &harness{ctx: ctx, c: fc, dir: t.TempDir(), data: dir, wrap: watchWrapper}
	if _, err := tune.run(ft); err == nil || !strings.Contains(err.Error(), "fine-tune") || tune.trained != 0 {
		t.Errorf("a fine-tune under the wrapper: %v, %d trained; want an error that names it, and none", err, tune.trained)
	}
}

// quantile3 returns the least, the median and the largest of xs.
func quantile3(xs []float64) (lo, mid, hi float64) {
	s := slices.Sorted(slices.Values(xs))
	return s[0], s[len(s)/2], s[len(s)-1]
}

// matrixSizes returns the number of entries of every matrix of r's model
// that Watch measures, by its name (symmetry.Matrices), from the model's
// shape alone: V·d, T·d, d·3d, d·d, d·4d and 4d·d.
func matrixSizes(r recipe.Recipe) map[string]int {
	d, v, n := r.Emb, r.Vocab, r.Context
	sizes := map[string]int{"C": v * d, "P": n * d}
	for l := range r.Layers {
		sizes[fmt.Sprintf("proj.%d", l)] = d * 3 * d
		sizes[fmt.Sprintf("out.%d", l)] = d * d
		sizes[fmt.Sprintf("fc1.%d", l)] = d * 4 * d
		sizes[fmt.Sprintf("fc2.%d", l)] = 4 * d * d
	}
	return sizes
}

// orbitWindows are the stretches of S27's steps over which step 2 reads the
// logged run's Drift: step 1's windows of ‖u‖², the warmup's first hundred
// steps, its rest, the peak's first stretch and the cosine's descent, and
// the last hundred.
var orbitWindows = [][2]int{{0, 100}, {100, 330}, {330, 1000}, {1000, 3300}, {3200, 3300}}

// headNulls returns Null of a head's values and of its scores in a GPT of
// the recipe r's width and heads (symmetry.Pair.Null, which reads only the
// shapes), the scores' on RoPE's torus if r has it.
func headNulls(r recipe.Recipe) (values, scores float64) {
	d, dh := r.Emb, r.Emb/r.Heads
	v := symmetry.Pair{X: make([]float64, (d+1)*dh), Y: make([]float64, dh*d), N: d + 1, K: dh, M: d}
	s := symmetry.Pair{X: make([]float64, (d+1)*dh), Y: make([]float64, dh*(d+1)), N: d + 1, K: dh, M: d + 1, Torus: r.Pos == gpt.PosRoPE}
	return v.Null(), s.Null()
}

// TestHeadNulls: headNulls at S27's shape gives the plan's reference values,
// 496/8224 for the values and 496/8256 for the scores, and with RoPE the
// scores' torus, 16/8256.
func TestHeadNulls(t *testing.T) {
	r := warpingJob().Recipe
	if v, s := headNulls(r); v != 496.0/8224 || s != 496.0/8256 {
		t.Errorf("S27: Null %v and %v, want 496/8224 and 496/8256", v, s)
	}
	r.Pos = gpt.PosRoPE
	if v, s := headNulls(r); v != 496.0/8224 || s != 16.0/8256 {
		t.Errorf("S27 with RoPE: Null %v and %v, want 496/8224 and 16/8256", v, s)
	}
}

// TestWarpingOrbit (step 2 of tasks/12c-symmetry.md, along a run): the
// logged run's Drift of every pair at every step, Watch's share, first and
// sin2 columns, from warpingJob's files, which it trains as TestWarping does
// if they are not there. Per kind of pair and window of steps, the least,
// median and largest over the heads of each head's mean over the window of
// share/Null, First/Null, sin²θ and share over step 2's model
// (1 − sin²θ)·First + sin²θ·Null; and the share of pair-steps above Null.
// With LLM_CHARTS, the medians over the heads of share/Null and of sin²θ
// against the step (orbit-share.svg). The numbers are a measurement: it
// fails only if the files cannot be read.
func TestWarpingOrbit(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarnessIn(t, warpingDir, s27())
	h.wrap = watchWrapper
	j := warpingJob()
	h.must(t, j)
	w, err := readWatch(filepath.Join(h.dir, j.Name) + "-watch.csv")
	if err != nil {
		t.Fatal(err)
	}
	nv, ns := headNulls(j.Recipe)
	steps := len(w.cols["step"])
	var series []plot.Series
	for _, kind := range []struct {
		name string
		null float64
	}{{"values", nv}, {"scores", ns}} {
		var share, first, sin2, model [][]float64 // per head, per step
		for _, name := range w.names {
			base, ok := strings.CutSuffix(name, ".share")
			if !ok || !strings.HasPrefix(base, kind.name+".") {
				continue
			}
			s, f, q := w.cols[name], w.cols[base+".first"], w.cols[base+".sin2"]
			sn, fn, ms := make([]float64, steps), make([]float64, steps), make([]float64, steps)
			for i := range ms {
				sn[i], fn[i], ms[i] = s[i]/kind.null, f[i]/kind.null, s[i]/((1-q[i])*f[i]+q[i]*kind.null)
			}
			share, first, sin2, model = append(share, sn), append(first, fn), append(sin2, q), append(model, ms)
		}
		var above int
		for _, s := range share {
			for _, x := range s {
				if x > 1 {
					above++
				}
			}
		}
		t.Logf("%s ×%d: Null %.4g; %d of %d pair-steps above Null. Each head's mean over a window, least / median / largest over the heads:",
			kind.name, len(share), kind.null, above, len(share)*steps)
		for _, win := range orbitWindows {
			row := fmt.Sprintf("  steps %4d–%4d:", win[0], win[1]-1)
			for _, col := range []struct {
				name string
				xs   [][]float64
			}{{"share/Null", share}, {"First/Null", first}, {"sin²θ", sin2}, {"share/model", model}} {
				var means []float64
				for _, xs := range col.xs {
					means = append(means, mean(xs, win[0], win[1]))
				}
				lo, mid, hi := quantile3(means)
				row += fmt.Sprintf("  %s %.3g / %.3g / %.3g", col.name, lo, mid, hi)
			}
			t.Logf("%s", row)
		}
		series = append(series, plot.Series{Name: kind.name + " share/Null", Y: medianOverHeads(share)}, plot.Series{Name: kind.name + " sin²θ", Y: medianOverHeads(sin2)})
	}
	xs := make([]float64, steps)
	for s := range xs {
		xs[s] = float64(s)
	}
	testutil.DrawChart(t, "orbit-share", func(out io.Writer) error {
		return plot.Lines(out, "AdamW's step along the leaf: S27 at seed 1, the median head", "step", "share/Null and sin²θ", xs, series)
	})
}

// medianOverHeads returns, at each step, the median over the heads of
// xs[head][step].
func medianOverHeads(xs [][]float64) []float64 {
	med := make([]float64, len(xs[0]))
	at := make([]float64, len(xs))
	for s := range med {
		for h := range xs {
			at[h] = xs[h][s]
		}
		_, med[s], _ = quantile3(at)
	}
	return med
}
