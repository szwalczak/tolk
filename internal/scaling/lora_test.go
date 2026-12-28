package scaling

import (
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiment of step 12 of tasks/12-finetune.md (D14, derivation 12):
// GPT-2 fine-tuned on OASST1 by LoRA of rank 8, its rate picked by D11's
// rule over loraRates at seed 1, then at that rate at the seeds 2 and 3 of
// the batches' order, each run paired with step 9's full fine-tune, masked,
// at its own rate and the same seed. Every run is three epochs on the GPU
// through the harness, its files in checkpoints/phase12/lora/.

// loraRank is r of every run by LoRA, at s = gpt.LoRAAlpha/r = 1 (D14).
const loraRank = 8

// loraRates are the four rates of LoRA, from the smallest: a factor of 30
// around ten times the full fine-tune's 3·10⁻⁵, where derivation 12 puts
// the step that moves ΔW as much.
var loraRates = []float64{1e-4, 3e-4, 1e-3, 3e-3}

// loraJob returns the run by LoRA of rank loraRank at the rate lr and the
// seed s of the batches' order, masked: fineTune's recipe with LoRA, named
// lora-lr0.001 at seed 1, the rate's run, and lora-seed2 at the others,
// whose rate is the one the rate's runs pick.
func loraJob(lr float64, s uint64) job {
	r := fineTune(ftShape, ftBudget, ftBatches, lr, s, false)
	r.LoRA = loraRank
	name := fmt.Sprintf("lora-lr%g", lr)
	if s > 1 {
		name = fmt.Sprintf("lora-seed%d", s)
	}
	return ftJob(name, r)
}

// TestLoRAJobs: the jobs of step 12. Each passes Check, and its flags are
// those of TestFineTuneJobs's runs with -lora 8 and its rate, but 3·10⁻³,
// cmd/train's default, and -seed at the seeds 2 and 3; its batches' seed is
// recipe.New's, and the names are
// the six of the files in checkpoints/phase12/lora/, each once.
func TestLoRAJobs(t *testing.T) {
	shape := "-corpus oasst -base gpt2 -vocab 50260 -context 1024 -emb 768 -layers 12 -heads 12 -dropout 0"
	train := "-beta2 0.95 -wd 0 -warmup 28 -clip 1 -batch 1 -budget 4096 -lora 8 -steps 930 -every 31"
	names := map[string]bool{}
	check := func(j job, want string) {
		t.Helper()
		if err := j.Recipe.Check(); err != nil {
			t.Errorf("%s: %v", j.Name, err)
		}
		if got := strings.Join(j.Recipe.Args(), " "); got != want {
			t.Errorf("%s: the flags\n%s\nwant\n%s", j.Name, got, want)
		}
		if j.Data != j.Recipe.Seed+1 || names[j.Name] {
			t.Errorf("%s: the batches' seed %d of recipe seed %d, or a name twice", j.Name, j.Data, j.Recipe.Seed)
		}
		names[j.Name] = true
	}
	for _, lr := range loraRates {
		rate := fmt.Sprintf(" -lr %g", lr)
		if lr == recipe.Phase7().LR { // cmd/train's default, which Args leaves out
			rate = ""
		}
		check(loraJob(lr, 1), fmt.Sprintf("%s%s %s", shape, rate, train))
	}
	for s := uint64(2); s <= ftSeeds; s++ {
		check(loraJob(1e-3, s), fmt.Sprintf("%s -lr 0.001 %s -seed %d", shape, train, s))
	}
	want := []string{"lora-lr0.0001", "lora-lr0.0003", "lora-lr0.001", "lora-lr0.003", "lora-seed2", "lora-seed3"}
	if got := slices.Sorted(maps.Keys(names)); !slices.Equal(got, slices.Sorted(slices.Values(want))) {
		t.Errorf("the names %v, want %v", got, want)
	}
}

// TestLoRARate is the first part of step 12 of tasks/12-finetune.md (D14,
// derivation 12): GPT-2 fine-tuned on OASST1 by LoRA at each of loraRates,
// masked, seed 1, three epochs on the GPU, each run in a subtest of its name
// (lora-lr0.0001 …), its files in checkpoints/phase12/lora/ with the
// checkpoint of its best epoch. Once all four are there, it logs their
// epochs and D11's pick (epochReport), beside the full fine-tune at its own
// rate, step 9's lr3e-05, and each run's time a step. A run takes about 40
// minutes, alone on the machine; a script trains each in a process of its
// own, and then
//
//	LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestLoRARate$' ./internal/scaling
//
// reads them back and logs the analysis in seconds.
func TestLoRARate(t *testing.T) {
	testutil.LongExperiment(t)
	h := newFineTune(t, "lora")
	var jobs []job
	for _, lr := range loraRates {
		jobs = append(jobs, loraJob(lr, 1))
	}
	runs := ftRuns(t, h, jobs)
	if len(runs) < len(jobs) {
		t.Skipf("%d of the %d runs here; the analysis needs all", len(runs), len(jobs))
	}
	full := ftRead(t, under(h, "rate"), rateJob(fullRate(t, h)))
	loraRateReport(t, runs, full)
}

// loraRateReport logs the analysis of the rate's runs by LoRA, one at each of
// loraRates in order (epochReport), with the full fine-tune's run full at
// its own rate in the same tables, and each run's seconds a step; with
// LLM_CHARTS, the val of each along its three epochs (finetune-lora-rate.svg).
// It returns the pick, an index of loraRates.
func loraRateReport(t *testing.T, runs []ftRun, full ftRun) int {
	_, _, _, pick := epochReport(t, "LoRA of rank 8 at each rate, masked, seed 1", runs, loraRates)
	epochReport(t, fmt.Sprintf("the full fine-tune at its rate %g", full.res.Job.Recipe.LR), []ftRun{full}, []float64{full.res.Job.Recipe.LR})
	lines := []string{"run            s a step  of the full fine-tune's"}
	for _, r := range append(slices.Clone(runs), full) {
		lines = append(lines, fmt.Sprintf("%-13s  %8.3f  %.3f", r.res.Job.Name, r.res.Steps/float64(r.res.Taken), (r.res.Steps/float64(r.res.Taken))/(full.res.Steps/float64(full.res.Taken))))
	}
	t.Logf("the time of a step, the passes on the GPU and AdamW on the CPU:\n%s", strings.Join(lines, "\n"))
	testutil.DrawChart(t, "finetune-lora-rate", func(w io.Writer) error {
		var series []plot.Series
		for i, r := range runs {
			series = append(series, valSeries(fmt.Sprintf("LoRA, η = %g", loraRates[i]), r.log))
		}
		series = append(series, valSeries(fmt.Sprintf("full, η = %g", full.res.Job.Recipe.LR), full.log))
		return plot.Lines(w, "GPT-2 fine-tuned on OASST1 by LoRA of rank 8, at four rates", "epoch", "val (nats a reply target)", nil, series)
	})
	return pick
}

// TestLoRA is the second part of step 12 of tasks/12-finetune.md (D14,
// derivation 12): at the rate that TestLoRARate's runs pick, LoRA at the
// seeds 2 and 3 of the batches' order, trained as TestLoRARate's runs are,
// and at seed 1 its rate's run; each paired with step 9's full fine-tune,
// masked, at its rate and the same seed, read back from ftDir/rate/ and
// ftDir/mask/. Once all are there, it logs the comparison by D11's rule
// (loraReport), how far the chat tokens' rows of C moved by LoRA and by the
// full fine-tune (rowsCheck, against step 10's final.ckpt), and checks the
// merge on the best checkpoint of LoRA's run at seed 1 (mergeCheck). The two
// new runs take about 40 minutes each; then
//
//	LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestLoRA$' ./internal/scaling
//
// reads them back, logs the analysis and checks the merge in about 40 seconds.
func TestLoRA(t *testing.T) {
	testutil.LongExperiment(t)
	h := newFineTune(t, "lora")
	lr := picked(t, h, loraRates, func(lr float64) job { return loraJob(lr, 1) })
	rate := fullRate(t, h)
	t.Logf("the rate that TestLoRARate's runs pick: %g; the full fine-tune's: %g", lr, rate)
	var lora, full []ftRun
	for s := uint64(1); s <= ftSeeds; s++ {
		j := loraJob(lr, s)
		t.Run(j.Name, func(t *testing.T) { lora = append(lora, ftRead(t, h, j)) })
	}
	if len(lora) < ftSeeds {
		t.Skipf("%d of the %d runs here; the analysis needs all", len(lora), ftSeeds)
	}
	for s := uint64(1); s <= ftSeeds; s++ {
		on := under(h, "mask")
		if s == 1 {
			on = under(h, "rate")
		}
		full = append(full, ftRead(t, on, maskJob(rate, s, false)))
	}
	loraReport(t, lora, full)
	ckpt := filepath.Join(h.dir, loraJob(lr, 1).Name+".ckpt")
	mergeCheck(t, h, ckpt) // before rowsCheck, which skips without the full fine-tune's checkpoint
	rowsCheck(t, h, ckpt, filepath.Join(ftDir, "final.ckpt"))
}

// loraSummary is what loraReport finds: each arm's scores by seed, their
// paired comparison, LoRA against the full fine-tune, each arm's standard
// deviation over its seeds and their pooled one, and each run's gap, its
// train sample's loss at its best epoch's end less its val there, in the
// order lora-seed1, full-seed1, lora-seed2 ….
type loraSummary struct {
	lora, full     []float64
	paired         Paired
	sdLoRA, sdFull float64
	pooled         float64
	gaps           []float64
}

// loraReport logs the comparison of LoRA's runs with the full fine-tune's,
// each at its own rate and the seeds 1 to ftSeeds in order, and returns its
// summary:
//   - each run's val at its epochs' ends, its best epoch and score, and its
//     train sample's loss at that end less its val (the gap);
//   - dₛ = lora(s) − full(s), their mean, standard error and 95% interval at
//     2 degrees of freedom, and D11's verdict (Compare): LoRA helps, hurts,
//     or is within the noise;
//   - each arm's standard deviation over its seeds, and the two pooled;
//   - with LLM_CHARTS, each run's val along its epochs (finetune-lora.svg).
//
// It fails t unless each arm has ftSeeds runs with an end at every epoch.
func loraReport(t *testing.T, lora, full []ftRun) (s loraSummary) {
	if len(lora) != ftSeeds || len(full) != ftSeeds {
		t.Fatalf("%d runs by LoRA and %d full, want %d of each", len(lora), len(full), ftSeeds)
	}
	rows := []string{"seed   LoRA: epoch 1  epoch 2  epoch 3  best  score    gap    full: epoch 1  epoch 2  epoch 3  best  score    gap       d"}
	for k := range ftSeeds {
		var line []string
		for arm, r := range []ftRun{lora[k], full[k]} {
			vals, epoch, score, err := epochVals(r.log, ftBatches)
			if err != nil {
				t.Fatalf("%s: %v", r.res.Job.Name, err)
			}
			gap := math.NaN()
			for _, p := range r.log {
				if p.Step == epoch*ftBatches {
					gap = p.Train - p.Val
				}
			}
			s.gaps = append(s.gaps, gap)
			line = append(line, fmt.Sprintf("%13.4f  %7.4f  %7.4f  %4d  %.4f  %+.3f", vals[0], vals[1], vals[2], epoch, score, gap))
			if arm == 0 {
				s.lora = append(s.lora, score)
			} else {
				s.full = append(s.full, score)
			}
		}
		rows = append(rows, fmt.Sprintf("%4d  %s  %s  %+.4f", k+1, line[0], line[1], s.lora[k]-s.full[k]))
	}
	t.Logf("LoRA against the full fine-tune: val's replies at the epochs' ends, the best epoch, its score, and train − val there:\n%s", strings.Join(rows, "\n"))
	s.paired = Compare(s.full, s.lora)
	t.Logf("dₛ = lora(s) − full(s): mean %+.4f, SE %.4f, 95%% interval [%+.4f, %+.4f] at %d degrees of freedom (t = %.3f): LoRA %s (D11)",
		s.paired.Mean, s.paired.SE, s.paired.Lo, s.paired.Hi, ftSeeds-1, TQuantile(0.975, ftSeeds-1), s.paired.Verdict())
	_, s.sdLoRA = MeanSD(s.lora)
	_, s.sdFull = MeanSD(s.full)
	s.pooled, _ = PooledSD([][]float64{s.lora, s.full})
	t.Logf("the noise by the order of the batches: the standard deviation of the scores over %d seeds, LoRA %.4f, full %.4f, pooled %.4f nats",
		ftSeeds, s.sdLoRA, s.sdFull, s.pooled)
	testutil.DrawChart(t, "finetune-lora", func(w io.Writer) error {
		var series []plot.Series
		for _, arm := range []struct {
			name string
			runs []ftRun
		}{{"LoRA", lora}, {"full", full}} {
			for k, r := range arm.runs {
				series = append(series, valSeries(fmt.Sprintf("%s, seed %d", arm.name, k+1), r.log))
			}
		}
		return plot.Lines(w, "GPT-2 fine-tuned on OASST1: LoRA of rank 8 against every weight", "epoch", "val (nats a reply target)", nil, series)
	})
	return s
}

// TestLoRAReport rehearses loraReport on runs made up so that each number is
// known: LoRA's scores 2.13 + e and the full fine-tune's 2.12 + e + f by
// seed, so d = 0.01 − f = (0.010, 0.008, 0.009), of mean 0.009 and standard
// deviation 0.001, its standard error 0.001/√3 and the verdict "hurts"; the
// gaps are each best epoch's train less its val, and LoRA's standard
// deviation that of e, √(7/3)·10⁻³.
func TestLoRAReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	e, f := []float64{2e-3, -1e-3, 0}, []float64{0, 2e-3, 1e-3}
	run := func(score, gap float64, best int) ftRun {
		r := ftRun{res: result{Job: loraJob(1e-3, 1)}}
		for step := 0; step <= 3*ftBatches; step += 31 {
			p := trainer.Point{Step: step, Val: 2.5, Train: 2.4}
			if step == best*ftBatches {
				p.Val, p.Train = score, score+gap
			}
			r.log = append(r.log, p)
		}
		return r
	}
	var lora, full []ftRun
	for k := range ftSeeds {
		lora, full = append(lora, run(2.13+e[k], -0.05, 3)), append(full, run(2.12+e[k]+f[k], -0.16, 2))
	}
	s := loraReport(t, lora, full)
	p := s.paired
	d := []float64{0.01 - f[0], 0.01 - f[1], 0.01 - f[2]}
	mean, sd := MeanSD(d)
	if !near(p.Mean, mean, 1e-12) || !near(p.SE, sd/math.Sqrt(3), 1e-12) || p.Verdict() != "hurts" {
		t.Errorf("%+v, %s; want d̄ %v, SE %v, hurts", p, p.Verdict(), mean, sd/math.Sqrt(3))
	}
	if !near(mean, 0.009, 1e-12) || !near(sd, 1e-3, 1e-12) {
		t.Errorf("the made-up d have mean %v and sd %v, want 0.009 and 0.001", mean, sd)
	}
	for k, g := range s.gaps {
		if want := []float64{-0.05, -0.16}[k%2]; !near(g, want, 1e-12) {
			t.Errorf("gap %d = %v, want %v", k, g, want)
		}
	}
	if _, sdl := MeanSD(s.lora); !near(s.sdLoRA, sdl, 0) || !near(s.sdLoRA, math.Sqrt(7.0/3)*1e-3, 1e-12) {
		t.Errorf("LoRA's sd %v, want %v", s.sdLoRA, math.Sqrt(7.0/3)*1e-3)
	}
}

// mergeCheck checks the merge of derivation 7 of tasks/12-finetune.md on the
// fine-tune by LoRA of the checkpoint ckpt, on the GPU: val's replies scored
// by LossPadded over val's batches, unmerged, give the log's last val to the
// bit; the floor Δ of that score is its change when every weight moves by
// one ulp (testutil.Nudged, written into the weights in place, which the
// GPU's model reads, and put back); and the merged model's score lies within
// 10·Δ of the unmerged. It logs the three, Δ and the times.
func mergeCheck(t *testing.T, h *harness, ckpt string) {
	t.Helper()
	if _, err := os.Stat(ckpt); errors.Is(err, os.ErrNotExist) {
		t.Skip(err)
	}
	x, c, err := recipe.Resume(ckpt, h.data)
	if err != nil {
		t.Fatal(err)
	}
	m := x.Model.(*gpt.Model)
	log := x.TC.From.Log
	last := log[len(log)-1]
	val := func() float64 {
		g, err := gpu.NewModel(h.ctx, m)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Release()
		val, _ := c.Chat.Loss(g, c.IDs, c.Chat.ValBatches())
		return val
	}
	start := time.Now()
	unmerged := val()
	t.Logf("%s at step %d: val unmerged %.10f on the GPU (%v), the log's %.10f", filepath.Base(ckpt), x.TC.From.Step, unmerged, time.Since(start).Round(time.Second), last.Val)
	if unmerged != last.Val {
		t.Errorf("val unmerged %v, want the log's %v to the bit", unmerged, last.Val)
	}
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	nudged := testutil.Nudged(ws, 3)
	saved := make([][]float32, len(ws))
	for i, w := range ws {
		saved[i] = slices.Clone(*w)
		copy(*w, nudged[i])
	}
	moved := val()
	for i, w := range ws {
		copy(*w, saved[i])
	}
	nudged, saved = nil, nil
	debug.FreeOSMemory()
	delta, before := math.Abs(moved-unmerged), m.NumParams()
	m.Merge()
	merged := val()
	d := math.Abs(merged - unmerged)
	t.Logf("val merged %.10f: %.3g from the unmerged, Δ = %.3g (every weight one ulp off: %.10f), %.3f of 10·Δ; %d parameters merged, %d before",
		merged, d, delta, moved, d/(testutil.FloorFactor*delta), m.NumParams(), before)
	if !(d <= testutil.FloorFactor*delta) {
		t.Errorf("the merged model's val lies %.3g from the unmerged, past 10·Δ = %.3g", d, testutil.FloorFactor*delta)
	}
}

// rowsCheck measures prediction 2 of derivation 12 of tasks/12-finetune.md,
// that the chat tokens' rows of C learn at LoRA's rate: it reads C of LoRA's
// checkpoint lora and of the full fine-tune's full, each its run's best
// epoch, and logs how far the rows past GPT-2's moved from where Grow put
// them, GPT-2's mean row (meanRow), as the root mean square of their entries'
// change (rowsRMS), beside the spread of GPT-2's own rows about that mean,
// and the ratio of LoRA's move to the full fine-tune's. LoRA's checkpoint
// gives the mean, since its other rows keep GPT-2's bits.
func rowsCheck(t *testing.T, h *harness, lora, full string) {
	t.Helper()
	var mean []float32
	var spread float64
	move := func(ckpt string) float64 {
		if _, err := os.Stat(ckpt); errors.Is(err, os.ErrNotExist) {
			t.Skip(err)
		}
		x, c, err := recipe.Resume(ckpt, h.data)
		if err != nil {
			t.Fatal(err)
		}
		m := x.Model.(*gpt.Model)
		v, d := m.Config.V-len(c.Chat.Template.Added()), m.Config.D
		table := m.Tok.Table.W.Data
		if mean == nil {
			mean = meanRow(table, v, d)
			spread = rowsRMS(table, 0, v, d, mean)
		}
		return rowsRMS(table, v, m.Config.V, d, mean)
	}
	l := move(lora)
	debug.FreeOSMemory()
	f := move(full)
	t.Logf("the chat tokens' rows of C, moved from GPT-2's mean row (the root mean square of an entry's change): by LoRA %.4f (%s), by the full fine-tune %.4f (%s), %.1f times; GPT-2's rows spread %.4f about their mean",
		l, filepath.Base(lora), f, filepath.Base(full), l/f, spread)
}

// meanRow returns the mean of the first v rows of the table c of rows of d,
// each entry summed in float64 and rounded once, as Grow sets a new row.
func meanRow(c []float32, v, d int) []float32 {
	sum := make([]float64, d)
	for i := range v {
		for j, x := range c[i*d : (i+1)*d] {
			sum[j] += float64(x)
		}
	}
	mean := make([]float32, d)
	for j, s := range sum {
		mean[j] = float32(s / float64(v))
	}
	return mean
}

// rowsRMS returns √(Σ (c[i,j] − at_j)² / ((to − from)·d)) over the rows from
// to to − 1 of the table c of rows of d.
func rowsRMS(c []float32, from, to, d int, at []float32) float64 {
	var sum float64
	for i := from; i < to; i++ {
		for j, x := range c[i*d : (i+1)*d] {
			e := float64(x) - float64(at[j])
			sum += e * e
		}
	}
	return math.Sqrt(sum / float64((to-from)*d))
}

// TestRowsMove: meanRow is the row that Grow adds, to the bit, on a model of
// GPT-2's random shape in small; and rowsRMS on rows worked by hand: about
// the mean (2, 3) of (1, 2) and (3, 4), those two spread 1, and (5, 7) moved
// √((3² + 4²)/2) = √12.5.
func TestRowsMove(t *testing.T) {
	c := gpt.Config{V: 11, T: 4, D: 8, Heads: 2, L: 1}
	m := gpt.New(c, tensor.NewRNG(1))
	m.Grow(3)
	table := m.Tok.Table.W.Data
	if !testutil.SameBits(meanRow(table, c.V, c.D), table[c.V*c.D:(c.V+1)*c.D]) {
		t.Error("meanRow is not the row that Grow adds")
	}
	rows := []float32{1, 2, 3, 4, 5, 7}
	mean := meanRow(rows, 2, 2)
	if !slices.Equal(mean, []float32{2, 3}) {
		t.Fatalf("the mean row %v, want [2 3]", mean)
	}
	if got := rowsRMS(rows, 0, 2, 2, mean); got != 1 {
		t.Errorf("the rows' spread %v, want 1", got)
	}
	if got := rowsRMS(rows, 2, 3, 2, mean); !near(got, math.Sqrt(12.5), 1e-15) {
		t.Errorf("the third row's move %v, want √12.5", got)
	}
}

// TestHarnessLoRA: a fine-tune by LoRA through the harness, on the GPU, a
// GPT-2 of gpt2test (tinyShape) on tinyChat's conversations, 3 epochs of 10
// batches: its files but the update ratios, which a run by LoRA does not
// record; its best epoch's checkpoint, which holds GPT-2 grown at its bits
// but the chat tokens' rows of C, and the adapters; the read-back; and
// mergeCheck on the checkpoint.
func TestHarnessLoRA(t *testing.T) {
	ctx := gputest.Context(t)
	dir := tinyChat(t, tinyConvs)
	r := tinyTune(false)
	r.LoRA = 4
	j := ftJob("lora", r)
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	h := &harness{ctx: ctx, c: c, dir: t.TempDir(), data: dir}
	run := ftRead(t, h, j)
	path := filepath.Join(h.dir, j.Name)
	for _, ext := range []string{".log", ".csv", ".json", ".ckpt"} {
		if _, err := os.Stat(path + ext); err != nil {
			t.Error(err)
		}
	}
	if _, err := os.Stat(path + "-updates.csv"); !errors.Is(err, os.ErrNotExist) || run.ratios != nil {
		t.Errorf("a run by LoRA recorded update ratios: %v", err)
	}
	last := run.log[len(run.log)-1]
	if run.res.Taken != 30 || run.res.Val != last.Val || !(last.Val < run.log[0].Val) {
		t.Errorf("%d steps, Val %v, the log's val from %v to %v; want 30 steps, the last val, below the first", run.res.Taken, run.res.Val, run.log[0].Val, last.Val)
	}
	if again := ftRead(t, h, j); again.res.Val != run.res.Val || again.res.Taken != run.res.Taken || h.trained != 1 {
		t.Errorf("read back: %+v after %d runs trained, want %+v after one", again.res, h.trained, run.res)
	}
	x, _, err := recipe.Resume(path+".ckpt", dir)
	if err != nil {
		t.Fatal(err)
	}
	base, _, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	base.Grow(3)
	m, d := x.Model.(*gpt.Model), tinyShape.D
	for i, p := range base.Params()[1:] {
		if !testutil.SameBits(m.Params()[i+1].W.Data, p.W.Data) {
			t.Errorf("parameter %d of GPT-2 grown moved", i+1)
		}
	}
	if v := tinyShape.V; !testutil.SameBits(m.Tok.Table.W.Data[:v*d], base.Tok.Table.W.Data[:v*d]) ||
		testutil.SameBits(m.Tok.Table.W.Data[v*d:], base.Tok.Table.W.Data[v*d:]) {
		t.Error("C's rows of GPT-2's ids moved, or the chat tokens' did not")
	}
	if len(m.Adapters()) != 4*tinyShape.L {
		t.Errorf("the checkpoint holds %d adapters, want %d", len(m.Adapters()), 4*tinyShape.L)
	}
	mergeCheck(t, h, path+".ckpt")
}
