package scaling

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/symmetry"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// Step 5 of tasks/12c-symmetry.md (D7, D8, D9, derivations 8 and 9): S27 at
// the seeds 1 to 5 under AdamW (watched), horizontal AdamW and AdamW in a
// random basis of each pair, paired by seed; then each run's end weighed:
// its heads' ratios and value kurtosis (step 4), its matrices rounded to
// int8 and int4 (derivation 9), and its val with the attention's matrices
// rounded.

// horizontalDir is the directory of step 5's runs, not in git.
var horizontalDir = filepath.Join(testutil.CheckpointDir, "phase12c", "horizontal")

// arm is one optimizer of step 5: its name, which names its runs; the
// harness's wrapper that trains under it; the suffix of the CSV that holds
// its shares along the leaf, path-watch.csv or path-shares.csv; and whether
// it runs in bases of its own (Rotated), in which its end is read too.
type arm struct {
	name  string
	wrap  wrapper
	csv   string
	bases bool
}

// adamw is the name of the arm against which the others are weighed.
const adamw = "adamw"

// arms are step 5's three, AdamW first: AdamW under Watch (D7), Horizontal
// and Rotated (D9), each ending in a checkpoint.
var arms = []arm{
	{adamw, ending(watchWrapper), "-watch.csv", false},
	{"hadamw", ending(sharesWrapper(func(a *optim.Adam, m *gpt.Model, _ uint64, w io.Writer) shared {
		return symmetry.NewHorizontal(a, m, w)
	})), "-shares.csv", false},
	{"radamw", ending(sharesWrapper(func(a *optim.Adam, m *gpt.Model, seed uint64, w io.Writer) shared {
		return symmetry.NewRotated(a, m, seed, w)
	})), "-shares.csv", true},
}

// armSeeds is the number of seeds of each arm: 1 to armSeeds (D7).
const armSeeds = 5

// basisSeed returns the seed of Rotated's bases in a run of the recipe r,
// r.Seed + 6: a stream that no other draw of a run uses (recipe.Recipe.Seed
// names Seed to Seed + 5).
func basisSeed(r recipe.Recipe) uint64 { return r.Seed + 6 }

// armJob returns the run of the arm a at the seed s: phase 11's baseline at
// s (archJob), named a-seeds. So the three arms of a seed start from the
// same weights and read the same batches, and AdamW's is phase 11's run.
func armJob(a string, s uint64) job {
	j := archJob(archVariants[0], s)
	j.Name = fmt.Sprintf("%s-seed%d", a, s)
	return j
}

// shared is what sharesWrapper wraps an AdamW into: an optimizer that writes
// the shares' CSV and keeps its first error.
type shared interface {
	optim.Optimizer
	Err() error
}

// sharesWrapper returns the harness's wrapper of step 5's optimizer that of
// makes of a run's AdamW, its bases (if any) drawn from basisSeed, its CSV
// written into path-shares.csv as the run goes. It returns an error unless
// the run's optimizer is an Adam, and those of the file.
func sharesWrapper(of func(a *optim.Adam, m *gpt.Model, seed uint64, w io.Writer) shared) wrapper {
	return func(x *recipe.Run, path string) (optim.Optimizer, func() error, error) {
		adam, ok := x.Opt.(*optim.Adam)
		if !ok {
			return nil, nil, fmt.Errorf("step 5 wraps an Adam, not %T", x.Opt)
		}
		f, err := os.Create(path + "-shares.csv")
		if err != nil {
			return nil, nil, err
		}
		o := of(adam, x.Model.(*gpt.Model), basisSeed(x.Recipe), f)
		return o, func() error { return errors.Join(o.Err(), f.Close()) }, nil
	}
}

// ending returns w, which also writes the run's checkpoint into path.ckpt
// at the run's last point (recipe.Run.WriteCheckpoint): its weights, and the
// state of its AdamW, which each of step 5's optimizers keeps as its own.
// The checkpoint is of the AdamW as the wrapper finds it, before the harness
// times it.
func ending(w wrapper) wrapper {
	return func(x *recipe.Run, path string) (optim.Optimizer, func() error, error) {
		end := &recipe.Run{Recipe: x.Recipe, Model: x.Model, Opt: x.Opt}
		x.TC.Save = func(st trainer.State) error {
			if st.Step != x.Recipe.Steps {
				return nil
			}
			return end.WriteCheckpoint(path+".ckpt", st)
		}
		return w(x, path)
	}
}

// armRun is a run of step 5: its arm, its seed, its result, the path of its
// files, and its end's analysis.
type armRun struct {
	arm  arm
	seed uint64
	res  result
	path string
	an   analysis
}

// TestHorizontal is step 5 of tasks/12c-symmetry.md, on the GPU: S27 at the
// seeds 1 to 5 under each arm (armJob), the three arms of a seed one after
// another, so that a test interrupted leaves whole sets of pairs. A run that
// diverges fails the test. AdamW's runs, under Watch, must be phase 11's
// baseline at their seed, val to the bit and log to the byte, where that run
// is there (D7). Each run's end is then analysed once (analysed), into
// path-analysis.json. The runs take about 1 h 50 min and their analyses
// about 15 min, alone on the machine for their speeds; their files are in
// checkpoints/phase12c/horizontal/, an interrupted test resumes at its first
// run without a result, and once every file is there the test logs
// horizReport's analysis in seconds:
//
//	LLM_LONG=1 LLM_CHARTS=tasks/12c-symmetry go test -v -timeout 0 -run 'TestHorizontal$' ./internal/scaling
func TestHorizontal(t *testing.T) {
	testutil.LongExperiment(t)
	h := newHarnessIn(t, horizontalDir, s27())
	var runs []armRun
	for s := uint64(1); s <= armSeeds; s++ {
		for _, a := range arms {
			j := armJob(a.name, s)
			h.wrap = a.wrap
			res := h.must(t, j)
			if res.Diverged {
				t.Fatalf("%s diverged at step %d", j.Name, res.Taken)
			}
			path := filepath.Join(h.dir, j.Name)
			if a.name == adamw {
				archSameAsBase(t, path, res, s)
			}
			an, err := analysed(h, a, path, res)
			if err != nil {
				t.Fatal(err)
			}
			runs = append(runs, armRun{arm: a, seed: s, res: res, path: path, an: an})
		}
	}
	horizReport(t, runs, s27(), baseRuns(t))
}

// baseRuns returns phase 11's baseline runs at the seeds 1 to armSeeds, or
// nil if one of them is not there, which it logs.
func baseRuns(t *testing.T) []result {
	t.Helper()
	var base []result
	for s := uint64(1); s <= armSeeds; s++ {
		j := archJob(archVariants[0], s)
		res, err := load(filepath.Join(runsDir, "architectures", j.Name), j)
		if errors.Is(err, fs.ErrNotExist) {
			t.Logf("%v: the cost is not weighed against phase 11's baseline", err)
			return nil
		}
		if err != nil {
			t.Fatal(err)
		}
		base = append(base, res)
	}
	return base
}

// analysis is what step 5 measures at a run's end, from its checkpoint.
type analysis struct {
	Rhos   [4][]float64 // each head's ρ of S_V, R_O, S_Q and S_K (kindNames; step 4's Ratio of Pair.Gram)
	Nulls  [4][]float64 // the variance of each of those ρ under its own null, RatioNull's draws
	Basis  [4][]float64 // Rotated's runs: each head's ρ in its own bases, of Qᵀ·S·Q; nil for the others
	Values []float64    // each head's value kurtosis on val's windows (symmetry.ValueKurtosis)
	Stream []float64    // the stream's, entering each block
	Quant  []quantStat  // every matrix at int8 and int4 (quantStats)
	Val    float64      // all of val, the checkpoint read back on the GPU: the run's own Val
	Val8   float64      // the same with every block's Proj and Out rounded to int8
	Val4   float64      // and to int4
}

// kindNames are the four kinds of a head's Gram matrix of step 4, in
// analysis's order: S and R of the values' pair, S and R of the scores'.
var kindNames = [4]string{"S_V", "R_O", "S_Q", "S_K"}

// quantStat is a matrix rounded by symmetry.Quantize: its name, its bits,
// the error measured and predicted, and its columns' mean crest factor.
type quantStat struct {
	Name      string
	Bits      int
	Err, Pred float64
	Crest     float64
}

// nullDraws is the number of Haar rotations of the null of a head's ρ, as
// step 4 draws them, from seed 600 + d_h.
const nullDraws = 1000

// analysed returns the analysis of the run of the arm a at path whose
// result is res: read from path-analysis.json if it is there, or else made
// from path.ckpt (analyse) and written there. It returns an error unless the checkpoint,
// read back, scores all of val on the GPU to the bit of res.Val.
func analysed(h *harness, a arm, path string, res result) (analysis, error) {
	var an analysis
	b, err := os.ReadFile(path + "-analysis.json")
	if err == nil {
		return an, json.Unmarshal(b, &an)
	}
	if !errors.Is(err, fs.ErrNotExist) {
		return an, err
	}
	if an, err = analyse(h, path, a.bases); err != nil {
		return an, err
	}
	if an.Val != res.Val {
		return an, fmt.Errorf("%s.ckpt scores val %v on the GPU, want the run's %v to the bit", path, an.Val, res.Val)
	}
	return an, writeJSON(path+"-analysis.json", an)
}

// analyse reads the checkpoint path.ckpt with its corpus from h.data and
// measures its end (analysis): the ratios of every head and the variance of
// each under its null, and with bases in the bases of the run's Rotated too,
// drawn from its seed again (symmetry.Rotated.Turn); the value kurtosis on val's windows (symmetry.ValWindows, 4,096 rows
// as step 4 takes them); every matrix rounded to int8 and int4; and on the
// GPU all of val, then with every block's Proj and Out rounded to int8, and
// to int4.
func analyse(h *harness, path string, bases bool) (analysis, error) {
	x, c, err := recipe.Resume(path+".ckpt", h.data)
	if err != nil {
		return analysis{}, err
	}
	m := x.Model.(*gpt.Model)
	var rot *symmetry.Rotated
	if bases {
		adam, ok := x.Opt.(*optim.Adam)
		if !ok {
			return analysis{}, fmt.Errorf("%s.ckpt: an optimizer %T, want an Adam", path, x.Opt)
		}
		rot = symmetry.NewRotated(adam, m, basisSeed(x.Recipe), nil)
	}
	var an analysis
	k := m.Config.D / m.Config.Heads
	null := symmetry.NewRatioNull(tensor.NewRNG(600+uint64(k)), k, nullDraws)
	for i, hd := range symmetry.Heads(m) {
		for kind, g := range grams(hd) {
			_, sd := MeanSD(null.Of(g))
			an.Rhos[kind] = append(an.Rhos[kind], symmetry.Ratio(g, k))
			an.Nulls[kind] = append(an.Nulls[kind], sd*sd)
		}
		if rot != nil {
			rot.Turn(&hd, i)
			for kind, g := range grams(hd) {
				an.Basis[kind] = append(an.Basis[kind], symmetry.Ratio(g, k))
			}
		}
	}
	an.Values, an.Stream = symmetry.ValueKurtosis(m, symmetry.ValWindows(c.IDs, c.Split.Val.Runs(), m.Config.T, 4096))
	an.Quant = quantStats(m)
	val := c.Split.Val.List()
	for _, v := range []struct {
		bits int
		to   *float64
	}{{0, &an.Val}, {8, &an.Val8}, {4, &an.Val4}} {
		if *v.to, err = quantizedVal(h.ctx, m, c.IDs, val, v.bits); err != nil {
			return an, err
		}
	}
	return an, nil
}

// grams returns a head's four Gram matrices, in kindNames' order.
func grams(h symmetry.Head) [4][]float64 {
	sv, ro := h.Values.Gram()
	sq, sk := h.Scores.Gram()
	return [4][]float64{sv, ro, sq, sk}
}

// quantStats rounds every matrix of m that a Linear multiplies by, at int8
// and int4, one scale per output column (symmetry.Quantize): each block's
// W_Q, W_K and W_V (Proj's three thirds of its columns), W_O (Out), Fc₁ and
// Fc₂, named q.l, k.l, v.l, o.l, fc1.l and fc2.l; and the head's weights Cᵀ
// (d×V), whose columns are the logits, named C.
func quantStats(m *gpt.Model) []quantStat {
	d := m.Config.D
	type mat struct {
		name       string
		w          []float64
		rows, cols int
	}
	var ms []mat
	of := func(name string, p *nn.Param) mat {
		return mat{name, testutil.Float64s(p.W), p.W.Shape[0], p.W.Shape[1]}
	}
	for l, b := range m.Blocks {
		proj := testutil.Float64s(b.Attn.Proj.W.W)
		for i, n := range []string{"q", "k", "v"} {
			w := make([]float64, d*d)
			for r := range d {
				copy(w[r*d:(r+1)*d], proj[r*3*d+i*d:r*3*d+(i+1)*d])
			}
			ms = append(ms, mat{fmt.Sprintf("%s.%d", n, l), w, d, d})
		}
		ms = append(ms, of(fmt.Sprintf("o.%d", l), b.Attn.Out.W), of(fmt.Sprintf("fc1.%d", l), b.Fc1.W), of(fmt.Sprintf("fc2.%d", l), b.Fc2.W))
	}
	v := m.Config.V
	c := testutil.Float64s(m.Tok.Table.W)
	ct := make([]float64, d*v)
	for i := range v {
		for j := range d {
			ct[j*v+i] = c[i*d+j]
		}
	}
	ms = append(ms, mat{"C", ct, d, v})
	var out []quantStat
	for _, x := range ms {
		for _, bits := range []int{8, 4} {
			z := symmetry.Quantize(x.w, x.rows, x.cols, bits)
			out = append(out, quantStat{Name: x.name, Bits: bits, Err: z.Err, Pred: z.Pred, Crest: meanOf(z.Crest)})
		}
	}
	return out
}

// meanOf returns the mean of xs.
func meanOf(xs []float64) float64 { return mean(xs, 0, len(xs)) }

// quantizedVal returns m's loss on the positions val of ids on the GPU of
// ctx, with every block's Proj and Out rounded to bits bits by output column
// (symmetry.Quantize), or as it is at bits = 0. m is left as it was.
func quantizedVal(ctx *gpu.Context, m *gpt.Model, ids []uint16, val []int, bits int) (float64, error) {
	if bits > 0 {
		for _, b := range m.Blocks {
			for _, p := range []*nn.Param{b.Attn.Proj.W, b.Attn.Out.W} {
				keep := p.W.Data
				z := symmetry.Quantize(testutil.Float64s(p.W), p.W.Shape[0], p.W.Shape[1], bits)
				p.W.Data = make([]float32, len(z.W))
				for i, x := range z.W {
					p.W.Data[i] = float32(x)
				}
				defer func() { p.W.Data = keep }()
			}
		}
	}
	g, err := gpu.NewModel(ctx, m)
	if err != nil {
		return 0, err
	}
	defer g.Release()
	return g.Loss(ids, val), nil
}

// horizReport logs step 5's analysis of the runs, one of each arm at each
// seed, against phase 11's baseline runs base at the same seeds (nil if they
// are not there), and with LLM_CHARTS draws the orbit's share along the runs
// (horizontal-share.svg):
//   - each run's val, its speed and its milliseconds a step;
//   - D9's paired comparisons of val, each arm against AdamW (Compare), and
//     the chance of a false call among the two at 95%;
//   - each arm's milliseconds a step against base's, the cost of Watch,
//     Horizontal and Rotated (the bar is 10%, derivation 8);
//   - per arm, kind of pair and window of steps, the least, median and
//     largest over the heads of each head's mean share along the leaf over
//     Null: Watch's for AdamW, the share taken out for Horizontal, the share
//     applied for Rotated;
//   - per arm and kind of Gram matrix, the mean ρ over the heads and its z
//     against the null, Rotated's in its own bases beside it, and each arm
//     against AdamW by the paired rule on each run's mean ρ (D8);
//   - per arm, the median value kurtosis of the heads and the stream's of
//     the blocks, by seed, against their nulls;
//   - per arm and kind of matrix, the int8 and int4 errors, measured and
//     over their prediction, and the mean crest;
//   - per arm, val's rise with the attention's matrices at int8 and int4,
//     and each arm's rise at int4 against AdamW's by the paired rule.
//
// It fails t unless the runs are one of each arm at each seed, in the order
// of the seeds.
func horizReport(t *testing.T, runs []armRun, r recipe.Recipe, base []result) {
	t.Helper()
	by := map[string][]armRun{}
	for _, x := range runs {
		by[x.arm.name] = append(by[x.arm.name], x)
	}
	for _, a := range arms {
		xs := by[a.name]
		if len(xs) != armSeeds {
			t.Fatalf("%d runs of %s, want %d", len(xs), a.name, armSeeds)
		}
		for i, x := range xs {
			if x.seed != uint64(i+1) {
				t.Fatalf("%s's run %d is at seed %d, want %d", a.name, i, x.seed, i+1)
			}
		}
	}
	rows := []string{"run             val (nats)  tokens/s  ms/step  evals (s)"}
	for _, x := range runs {
		rows = append(rows, fmt.Sprintf("%-14s  %.6f  %8.0f  %7.2f  %9.1f", x.res.Job.Name, x.res.Val, x.res.speed(), msPerStep(x.res), x.res.Evals))
	}
	t.Logf("the runs:\n%s", strings.Join(rows, "\n"))

	val := func(x armRun) float64 { return x.res.Val }
	rows = nil
	for _, a := range arms[1:] {
		b, v := armValues(by, adamw, val), armValues(by, a.name, val)
		p := Compare(b, v)
		rows = append(rows, fmt.Sprintf("%-6s  d %s  mean %+.4f  SE %.4f  [%+.4f, %+.4f]  %s", a.name, diffs(b, v), p.Mean, p.SE, p.Lo, p.Hi, p.Verdict()))
	}
	t.Logf("val, each arm against adamw, paired by seed, at %d degrees of freedom (t = %.3f); two comparisons at 95%%, at least one false call with a chance of %.4f:\n%s",
		armSeeds-1, TQuantile(0.975, armSeeds-1), 1-0.95*0.95, strings.Join(rows, "\n"))

	horizCost(t, by, base)
	horizShares(t, by, r)
	horizRatios(t, by)
	kv, ks := symmetry.KurtosisNull(r.Emb/r.Heads), symmetry.KurtosisNull(r.Emb)
	rows = nil
	for _, a := range arms {
		v := armValues(by, a.name, func(x armRun) float64 { return median(slices.Clone(x.an.Values)) })
		s := armValues(by, a.name, func(x armRun) float64 { return median(slices.Clone(x.an.Stream)) })
		rows = append(rows, fmt.Sprintf("%-6s  heads %s   stream %s", a.name, fmts(v, "%+.3f"), fmts(s, "%+.2f")))
	}
	t.Logf("the kurtosis on val, the median head's and the median block's stream by seed (nulls %+.3f and %+.4f):\n%s", kv, ks, strings.Join(rows, "\n"))
	horizQuant(t, by)
}

// msPerStep returns the milliseconds of a step of the run res.
func msPerStep(res result) float64 { return 1000 * res.Steps / float64(res.Taken) }

// armValues returns f of the runs of the arm a, in the order of the seeds.
func armValues(by map[string][]armRun, a string, f func(armRun) float64) []float64 {
	var xs []float64
	for _, x := range by[a] {
		xs = append(xs, f(x))
	}
	return xs
}

// diffs returns the differences variant − base, seed by seed, as a row.
func diffs(base, variant []float64) string {
	d := make([]float64, len(base))
	for i := range base {
		d[i] = variant[i] - base[i]
	}
	return fmts(d, "%+.4f")
}

// fmts returns xs in the format f, as a row.
func fmts(xs []float64, f string) string {
	s := make([]string, len(xs))
	for i, x := range xs {
		s[i] = fmt.Sprintf(f, x)
	}
	return strings.Join(s, " ")
}

// horizCost logs each arm's milliseconds a step, the mean and the standard
// deviation over its seeds, against base's, if there is base.
func horizCost(t *testing.T, by map[string][]armRun, base []result) {
	t.Helper()
	if base == nil {
		return
	}
	var bs []float64
	for _, res := range base {
		bs = append(bs, msPerStep(res))
	}
	b, bsd := MeanSD(bs)
	rows := []string{fmt.Sprintf("phase 11  %.2f ± %.2f ms", b, bsd)}
	for _, a := range arms {
		mm, sd := MeanSD(armValues(by, a.name, func(x armRun) float64 { return msPerStep(x.res) }))
		rows = append(rows, fmt.Sprintf("%-8s  %.2f ± %.2f ms, %+.2f ms, %+.1f%%", a.name, mm, sd, mm-b, 100*(mm-b)/b))
	}
	t.Logf("the time of a step, the mean and the standard deviation over the seeds (derivation 8's bar: +10%%):\n%s", strings.Join(rows, "\n"))
}

// sharesOf returns the share along the leaf of every pair at every step of
// the run x, over the pair's Null (headNulls), by the pair's name: Watch's
// Share for AdamW, the share taken out for Horizontal, the share applied for
// Rotated.
func sharesOf(x armRun, r recipe.Recipe) (map[string][]float64, error) {
	w, err := readWatch(x.path + x.arm.csv)
	if err != nil {
		return nil, err
	}
	nv, ns := headNulls(r)
	out := map[string][]float64{}
	for _, name := range w.names {
		base, ok := strings.CutSuffix(name, ".share")
		if !ok {
			continue
		}
		null := nv
		if strings.HasPrefix(base, "scores.") {
			null = ns
		}
		s := slices.Clone(w.cols[name])
		for i := range s {
			s[i] /= null
		}
		out[base] = s
	}
	return out, nil
}

// horizShares logs, per arm, kind of pair and window of steps (orbitWindows,
// cut to the runs' steps), the least, median and largest over the heads of
// every seed of each head's mean share over Null in the window; and with
// LLM_CHARTS draws the median over those heads at each step, per arm and
// kind (horizontal-share.svg).
func horizShares(t *testing.T, by map[string][]armRun, r recipe.Recipe) {
	t.Helper()
	var series []plot.Series
	var steps []float64
	var rows []string
	for _, a := range arms {
		perKind := map[string][][]float64{}
		for _, x := range by[a.name] {
			sh, err := sharesOf(x, r)
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range slices.Sorted(maps.Keys(sh)) {
				kind, _, _ := strings.Cut(name, ".")
				perKind[kind] = append(perKind[kind], sh[name])
			}
		}
		for _, kind := range []string{"values", "scores"} {
			hs := perKind[kind]
			n := len(hs[0])
			row := fmt.Sprintf("%-6s %s ×%d:", a.name, kind, len(hs))
			for _, win := range orbitWindows {
				lo, hi := min(win[0], n), min(win[1], n)
				if lo >= hi {
					continue
				}
				var means []float64
				for _, s := range hs {
					means = append(means, mean(s, lo, hi))
				}
				q0, q1, q2 := quantile3(means)
				row += fmt.Sprintf("  %d–%d %.3g/%.3g/%.3g", lo, hi-1, q0, q1, q2)
			}
			rows = append(rows, row)
			series = append(series, plot.Series{Name: a.name + " " + kind, Y: medianOverHeads(hs)})
			if steps == nil {
				for s := range n {
					steps = append(steps, float64(s))
				}
			}
		}
	}
	t.Logf("the step's share along the leaf over Null, each head's mean over a window, least/median/largest over the heads (adamw: Watch's; hadamw: taken out; radamw: applied):\n%s", strings.Join(rows, "\n"))
	testutil.DrawChart(t, "horizontal-share", func(out io.Writer) error {
		return plot.Lines(out, "The step's share along the leaf over Null: S27, the median head", "step", "share/Null", steps, series)
	})
}

// horizRatios logs, per arm and kind of Gram matrix, the mean ρ over the
// heads of every seed and its z against the null: a head's ρ is a draw of
// its own null, of mean 1, so the mean of n heads has mean 1 and variance
// Σ_h Var_h/n² (analysis.Nulls). Rotated's ρ in its own bases beside it,
// whose null is the same, since the null reads only the eigenvalues. Then
// each arm against AdamW by D8's paired rule on each run's mean ρ.
func horizRatios(t *testing.T, by map[string][]armRun) {
	t.Helper()
	var rows []string
	for _, a := range arms {
		for kind, kn := range kindNames {
			var rhos, vars, basis []float64
			for _, x := range by[a.name] {
				rhos, vars, basis = append(rhos, x.an.Rhos[kind]...), append(vars, x.an.Nulls[kind]...), append(basis, x.an.Basis[kind]...)
			}
			mr, se := meanOf(rhos), math.Sqrt(sum(vars))/float64(len(vars))
			row := fmt.Sprintf("%-6s %s: mean ρ %.3f (z %+6.1f)", a.name, kn, mr, (mr-1)/se)
			if basis != nil {
				mb := meanOf(basis)
				row += fmt.Sprintf("; in its own bases %.3f (z %+6.1f)", mb, (mb-1)/se)
			}
			if a.name != adamw {
				f := func(x armRun) float64 { return meanOf(x.an.Rhos[kind]) }
				p := Compare(armValues(by, adamw, f), armValues(by, a.name, f))
				row += fmt.Sprintf("; against adamw %+.3f [%+.3f, %+.3f]", p.Mean, p.Lo, p.Hi)
			}
			rows = append(rows, row)
		}
	}
	t.Logf("the heads' ratios (step 4), %d heads an arm:\n%s", len(by[adamw])*len(by[adamw][0].an.Rhos[0]), strings.Join(rows, "\n"))
}

// sum returns the sum of xs.
func sum(xs []float64) float64 {
	var s float64
	for _, x := range xs {
		s += x
	}
	return s
}

// quantKinds are the kinds of matrix of quantStats, by the start of their
// names.
var quantKinds = []string{"q", "k", "v", "o", "fc1", "fc2", "C"}

// horizQuant logs per arm and kind of matrix (quantKinds) the means over the
// blocks and seeds of the int8 and int4 errors, measured and over their
// prediction, and of the mean crest; then per arm val's rise with every
// block's Proj and Out at int8 and at int4 over the run's own val, by seed,
// and the rise at int4 against AdamW's by the paired rule.
func horizQuant(t *testing.T, by map[string][]armRun) {
	t.Helper()
	var rows []string
	for _, a := range arms {
		for _, kind := range quantKinds {
			row := fmt.Sprintf("%-6s %-3s", a.name, kind)
			for _, bits := range []int{8, 4} {
				var errs, ratios, crests []float64
				for _, x := range by[a.name] {
					for _, q := range x.an.Quant {
						if n, _, _ := strings.Cut(q.Name, "."); q.Bits == bits && n == kind {
							errs, ratios, crests = append(errs, q.Err), append(ratios, q.Err/q.Pred), append(crests, q.Crest)
						}
					}
				}
				row += fmt.Sprintf("  int%d %.5f (/pred %.4f)", bits, meanOf(errs), meanOf(ratios))
				if bits == 4 {
					row += fmt.Sprintf("  crest %.3f", meanOf(crests))
				}
			}
			rows = append(rows, row)
		}
	}
	t.Logf("each matrix rounded by output column, ‖Ŵ − W‖/‖W‖, the mean over the blocks and seeds:\n%s", strings.Join(rows, "\n"))
	rise4 := func(x armRun) float64 { return x.an.Val4 - x.an.Val }
	rows = nil
	for _, a := range arms {
		r8 := armValues(by, a.name, func(x armRun) float64 { return x.an.Val8 - x.an.Val })
		r4 := armValues(by, a.name, rise4)
		row := fmt.Sprintf("%-6s  int8 %s  int4 %s", a.name, fmts(r8, "%+.4f"), fmts(r4, "%+.4f"))
		if a.name != adamw {
			p := Compare(armValues(by, adamw, rise4), r4)
			row += fmt.Sprintf("; int4 against adamw %+.4f [%+.4f, %+.4f] %s", p.Mean, p.Lo, p.Hi, p.Verdict())
		}
		rows = append(rows, row)
	}
	t.Logf("val's rise with every Proj and Out rounded, by seed (nats):\n%s", strings.Join(rows, "\n"))
}

// TestHorizontalHarness: the harness with step 5's three arms on a small GPT
// (smallJob) on the GPU, at the seeds 1 to armSeeds. AdamW's arm, under
// Watch, has the val and the log of the run without it, to the bit and to
// the byte. Each arm leaves its CSV, a row a step (the watch CSV, or the
// shares'), and a checkpoint of its last step, which read back scores val
// to the run's Val, to the bit (analysed), and whose analysis has a ρ of
// each kind for each head, in Rotated's own bases only for radamw, a
// rounding of each matrix at both widths, and a val at each that is not the
// run's (a model of 6 steps is near ln 27, and rounding moves it either
// way). The analysis read back is the same. quantizedVal at 4 bits and then
// at 0 gives the analysis's numbers again and leaves the weights as they
// were. A second call of a job trains nothing. horizReport runs on the small
// runs.
func TestHorizontalHarness(t *testing.T) {
	ctx := gputest.Context(t)
	dir := testutil.CorpusDir(t, smallText())
	plainJob := smallJob("plain", 1, 2, 0)
	c, err := recipe.Load(dir, plainJob.Recipe)
	if err != nil {
		t.Fatal(err)
	}
	plain := &harness{ctx: ctx, c: c, dir: t.TempDir(), data: dir}
	want := plain.must(t, plainJob)
	h := &harness{ctx: ctx, c: c, dir: t.TempDir(), data: dir}
	var runs []armRun
	r := plainJob.Recipe
	heads := r.Layers * r.Heads
	for s := uint64(1); s <= armSeeds; s++ {
		for _, a := range arms {
			j := smallJob(fmt.Sprintf("%s-seed%d", a.name, s), s, s+1, 0)
			h.wrap = a.wrap
			res := h.must(t, j)
			path := filepath.Join(h.dir, j.Name)
			file := path + a.csv
			if a.name == adamw {
				if s == 1 {
					if res.Val != want.Val {
						t.Errorf("adamw under Watch: val %v, want %v to the bit", res.Val, want.Val)
					}
					if diff, err := sameFile(path+".csv", filepath.Join(plain.dir, "plain.csv")); err != nil || diff != "" {
						t.Errorf("adamw under Watch: its log %s %v", diff, err)
					}
				}
			}
			if w, err := readWatch(file); err != nil || len(w.cols["step"]) != r.Steps || len(w.cols["values.0.1.share"]) != r.Steps {
				t.Errorf("%s: %s %v; want %d rows with a share of each pair", j.Name, file, err, r.Steps)
			}
			an, err := analysed(h, a, path, res)
			if err != nil {
				t.Fatal(err)
			}
			again, err := analysed(h, a, path, res)
			if a, b := jsonOf(t, again), jsonOf(t, an); err != nil || a != b {
				t.Errorf("%s: the analysis read back %s, %v; want %s", j.Name, a, err, b)
			}
			for kind := range kindNames {
				if len(an.Rhos[kind]) != heads || len(an.Nulls[kind]) != heads || (len(an.Basis[kind]) == heads) != a.bases {
					t.Errorf("%s: %s's ρ %v, its nulls %v and in its bases %v; want %d each, the last for radamw only", j.Name, kindNames[kind], an.Rhos[kind], an.Nulls[kind], an.Basis[kind], heads)
				}
			}
			if len(an.Quant) != 2*(6*r.Layers+1) || len(an.Values) != heads || len(an.Stream) != r.Layers {
				t.Errorf("%s: %d roundings, %d value kurtoses and %d of the stream; want %d, %d and %d", j.Name, len(an.Quant), len(an.Values), len(an.Stream), 2*(6*r.Layers+1), heads, r.Layers)
			}
			if an.Val8 == an.Val || an.Val4 == an.Val {
				t.Errorf("%s: val %v at int8 and %v at int4, want both other than %v", j.Name, an.Val8, an.Val4, an.Val)
			}
			runs = append(runs, armRun{arm: a, seed: s, res: res, path: path, an: an})
		}
	}
	x, _, err := recipe.Resume(filepath.Join(h.dir, "adamw-seed1.ckpt"), dir)
	if err != nil {
		t.Fatal(err)
	}
	m := x.Model.(*gpt.Model)
	before := testutil.Float64s(m.Blocks[0].Attn.Proj.W.W, m.Blocks[0].Attn.Out.W.W)
	v4, err4 := quantizedVal(ctx, m, c.IDs, c.Split.Val.List(), 4)
	v0, err0 := quantizedVal(ctx, m, c.IDs, c.Split.Val.List(), 0)
	after := testutil.Float64s(m.Blocks[0].Attn.Proj.W.W, m.Blocks[0].Attn.Out.W.W)
	if err := errors.Join(err4, err0); err != nil || v4 != runs[0].an.Val4 || v0 != runs[0].an.Val || !slices.Equal(after, before) {
		t.Errorf("quantizedVal at 4 bits, then at 0: %v and %v, %v; want %v and %v, and the weights kept", v4, v0, err, runs[0].an.Val4, runs[0].an.Val)
	}
	trained := h.trained
	for _, a := range arms {
		h.wrap = a.wrap
		h.must(t, smallJob(a.name+"-seed1", 1, 2, 0))
	}
	if h.trained != trained {
		t.Errorf("the second calls trained %d jobs, want none", h.trained-trained)
	}
	horizReport(t, runs, r, nil)
}

// jsonOf returns v as JSON, an error of Marshal failing t.
func jsonOf(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
