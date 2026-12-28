package scaling

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/diag"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// The experiments of phase 12's fine-tune, step 9 of tasks/12-finetune.md
// (D11, derivation 10): GPT-2 fine-tuned on OASST1's conversations at four
// rates, then at the rate chosen the masked loss against the loss on every
// id but the pads over three seeds of the batches' order, every run three
// epochs on the GPU through the harness of phase 11's runs (D15 of
// tasks/11-modern.md), its files in checkpoints/phase12/<experiment>/.

// ftDir is the directory of phase 12's runs, seen from this package's tests
// as runsDir is. It is not in git.
var ftDir = filepath.Join(testutil.CheckpointDir, "phase12")

// ftShape is the model of every run: GPT-2 (124M) grown by the chat
// template's three tokens (D5 of tasks/12-finetune.md).
var ftShape = gpt.Config{V: 50257 + 3, T: 1024, D: 768, Heads: 12, L: 12}

const (
	ftBudget  = 4096 // padded ids a step (D7)
	ftBatches = 310  // train's batches at ftShape's T and ftBudget, the steps of an epoch (step 7's TestRealChat)
	ftEpochs  = 3    // the epochs of every run (D11)
	ftSeeds   = 3    // the seeds of the mask's experiment (D11)
	ftTie     = 0.01 // nats: of two rates whose scores lie within it, the smaller wins (D11)
)

// ftRates are D11's four rates, from the smallest.
var ftRates = []float64{1e-5, 3e-5, 1e-4, 3e-4}

// fineTune returns D10's recipe of a fine-tune of GPT-2 of the shape c, whose
// V counts the chat tokens, on the chat corpus oasst, for D11's runs: AdamW at
// the rate lr with β₂ 0.95 and no decay, a warmup of 3% of the steps and a
// cosine to lr/10, clipped at 1, without dropout, a batch of at most budget
// padded ids a step; ftEpochs epochs of n train batches, a point every tenth
// of an epoch; the batches' order drawn from seed; the loss on the replies,
// or with all on every id but the pads.
//
// Panics unless n is a positive multiple of 10, so that the points fall on
// the epochs' ends.
func fineTune(c gpt.Config, budget, n int, lr float64, seed uint64, all bool) recipe.Recipe {
	if n < 10 || n%10 != 0 {
		panic(fmt.Sprintf("fineTune: %d batches an epoch, want a positive multiple of 10", n))
	}
	r := recipe.Phase7()
	r.Corpus, r.Base, r.Vocab, r.Context, r.Emb, r.Layers, r.Heads = chat.OASST, recipe.BaseGPT2, c.V, c.T, c.D, c.L, c.Heads
	r.Dropout, r.Batch, r.Budget, r.PromptLoss = 0, 1, budget, all
	r.LR, r.Beta2, r.WD, r.Clip = lr, 0.95, 0, 1
	steps := ftEpochs * n
	r.Steps, r.Every, r.Warmup, r.Seed = steps, n/10, int(math.Round(0.03*float64(steps))), seed
	return r
}

// ftJob returns the job of the recipe r named name. Its batches' seed is
// r.Seed + 1, recipe.New's own, so that the checkpoint's recipe is the whole
// run, and cmd/train -seed repeats it.
func ftJob(name string, r recipe.Recipe) job { return job{Name: name, Recipe: r, Data: r.Seed + 1} }

// rateJob returns the rate's run at lr (D11): masked, the batches' order of
// seed 1, named lr1e-05 for 10⁻⁵.
func rateJob(lr float64) job {
	return ftJob(fmt.Sprintf("lr%g", lr), fineTune(ftShape, ftBudget, ftBatches, lr, 1, false))
}

// maskJob returns the mask's run at the rate lr and the seed s, masked or
// with the loss on every id but the pads (all), named masked-seed2 or
// whole-seed2. Masked at seed 1 it is the rate's run at lr (rateJob), its
// files the rate's.
func maskJob(lr float64, s uint64, all bool) job {
	if s == 1 && !all {
		return rateJob(lr)
	}
	return ftJob(armName(s, all), fineTune(ftShape, ftBudget, ftBatches, lr, s, all))
}

// armName returns the name of the mask's run at the seed s, masked or with
// the loss on every id but the pads (all): masked-seed2 or whole-seed2. It
// names the run's replies too, even the masked run's at seed 1, whose job is
// the rate's.
func armName(s uint64, all bool) string {
	if all {
		return fmt.Sprintf("whole-seed%d", s)
	}
	return fmt.Sprintf("masked-seed%d", s)
}

// ftRun is a fine-tune read back: its job and result, its log, and the
// update ratios that diag.Updates recorded at each point of it; and, once
// the analysis reads its best checkpoint, how far it moved the weights.
type ftRun struct {
	res    result
	log    []trainer.Point
	ratios *diag.Updates
	move   ftMove
}

// readUpdates returns the update ratios that diag.Updates.WriteCSV wrote into
// the file path: the names, the steps and log₁₀ r by matrix. It is an error
// if the file cannot be read, is not CSV, or has a row that is not a step
// and a number for each name.
func readUpdates(path string) (*diag.Updates, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(rows) == 0 || len(rows[0]) < 2 || rows[0][0] != "step" {
		return nil, fmt.Errorf("%s: no header of step and the matrices' names", path)
	}
	u := &diag.Updates{Names: rows[0][1:], Ratios: make([][]float64, len(rows[0])-1)}
	for i, row := range rows[1:] {
		s, err := strconv.Atoi(row[0])
		if err != nil {
			return nil, fmt.Errorf("%s: row %d: %w", path, i+1, err)
		}
		u.Steps = append(u.Steps, s)
		for k, v := range row[1:] {
			r, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return nil, fmt.Errorf("%s: row %d: %w", path, i+1, err)
			}
			u.Ratios[k] = append(u.Ratios[k], r)
		}
	}
	return u, nil
}

// ftRead returns the fine-tune j on h, read back or trained (must), with its
// log and its update ratios read back from its files, nil for a run by LoRA,
// which records none; it fails t with their errors, and if the run diverged.
func ftRead(t *testing.T, h *harness, j job) ftRun {
	t.Helper()
	res := h.must(t, j)
	if res.Diverged {
		t.Fatalf("%s diverged at step %d", j.Name, res.Taken)
	}
	path := filepath.Join(h.dir, j.Name)
	log, err := readLog(path + ".csv")
	if err != nil {
		t.Fatal(err)
	}
	if j.Recipe.LoRA > 0 {
		return ftRun{res: res, log: log}
	}
	u, err := readUpdates(path + "-updates.csv")
	if err != nil {
		t.Fatal(err)
	}
	return ftRun{res: res, log: log, ratios: u}
}

// ftRuns returns the runs of jobs on h, in their order, each in a subtest of
// its name (ftRead). A subtest that -run leaves out leaves its run out, so a
// script can train each run in a process of its own, and a test of all of
// them then reads them back.
func ftRuns(t *testing.T, h *harness, jobs []job) []ftRun {
	var runs []ftRun
	for _, j := range jobs {
		t.Run(j.Name, func(t *testing.T) { runs = append(runs, ftRead(t, h, j)) })
	}
	return runs
}

// epochVals returns the val of log at the end of each of its ftEpochs epochs
// of n steps, at steps n, 2n and 3n, and the best of them (D11): the epoch of
// the lowest, from 1, the first of equals, and its val, the run's score. It
// is an error if a point there is missing, or a val there is NaN.
func epochVals(log []trainer.Point, n int) (vals []float64, epoch int, score float64, err error) {
	at := map[int]float64{}
	for _, p := range log {
		at[p.Step] = p.Val
	}
	for e := 1; e <= ftEpochs; e++ {
		v, ok := at[e*n]
		if !ok || math.IsNaN(v) {
			return nil, 0, 0, fmt.Errorf("no val at the end of epoch %d, step %d", e, e*n)
		}
		vals = append(vals, v)
		if e == 1 || v < score {
			epoch, score = e, v
		}
	}
	return vals, epoch, score, nil
}

// pickRate returns D11's rate among rates, sorted from the smallest, by their
// scores: the smallest rate whose score lies within ftTie of the lowest. So of
// two rates within 0.01 nats the smaller wins, since a smaller step forgets
// less.
//
// Panics unless rates and scores have the same length ≥ 1 and rates rise.
func pickRate(rates, scores []float64) int {
	if len(rates) != len(scores) || len(rates) == 0 || !slices.IsSorted(rates) {
		panic(fmt.Sprintf("pickRate: %d rates (%v) for %d scores, want as many, rising", len(rates), rates, len(scores)))
	}
	low := slices.Min(scores)
	for i, s := range scores {
		if s <= low+ftTie {
			return i
		}
	}
	panic("pickRate: no score within the tie of the lowest") // the lowest is
}

// picked returns the rate that the runs job(lr) on h, one at each of the
// rising rates, pick by D11's rule (pickRate), each read back or trained
// (ftRead).
func picked(t *testing.T, h *harness, rates []float64, job func(lr float64) job) float64 {
	t.Helper()
	var scores []float64
	for _, lr := range rates {
		r := ftRead(t, h, job(lr))
		_, _, score, err := epochVals(r.log, ftBatches)
		if err != nil {
			t.Fatal(err)
		}
		scores = append(scores, score)
	}
	return rates[pickRate(rates, scores)]
}

// fullRate returns the rate that step 9's runs of the full fine-tune pick,
// read back from ftDir/rate/ (picked): 3·10⁻⁵.
func fullRate(t *testing.T, h *harness) float64 {
	t.Helper()
	return picked(t, under(h, "rate"), ftRates, rateJob)
}

// under returns a copy of h whose files are those of the experiment name in
// ftDir, on the same corpus: another experiment's runs, read back.
func under(h *harness, name string) *harness {
	o := *h
	o.dir = filepath.Join(ftDir, name)
	return &o
}

// TestFineTuneJobs: the jobs of step 9. Each passes Check, and its flags are
// those of CLAUDE.md's command of the fine-tune, with -steps for -epochs and
// GPT-2's shape, which -base fills, written out; the mask's runs differ from
// the rate's at the same rate by the seed and -prompt-loss alone, with the
// batches' seed recipe.New's. The names are the nine of the files in
// checkpoints/phase12/, each once, and the masked run at seed 1 is the rate's.
func TestFineTuneJobs(t *testing.T) {
	names := map[string]bool{}
	shape := "-corpus oasst -base gpt2 -vocab 50260 -context 1024 -emb 768 -layers 12 -heads 12 -dropout 0"
	train := "-beta2 0.95 -wd 0 -warmup 28 -clip 1 -batch 1 -budget 4096"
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
	for _, lr := range ftRates {
		check(rateJob(lr), fmt.Sprintf("%s -lr %g %s -steps 930 -every 31", shape, lr, train))
		if j := maskJob(lr, 1, false); j != rateJob(lr) {
			t.Errorf("the masked run at seed 1 and rate %g: %+v, want the rate's %+v", lr, j, rateJob(lr))
		}
	}
	for s := uint64(1); s <= ftSeeds; s++ {
		for _, all := range []bool{false, true} {
			if s == 1 && !all {
				continue
			}
			j := maskJob(1e-4, s, all)
			flags := fmt.Sprintf("%s -lr 0.0001 %s", shape, train)
			if all {
				flags += " -prompt-loss"
			}
			flags += " -steps 930 -every 31"
			if s > 1 {
				flags += fmt.Sprintf(" -seed %d", s)
			}
			check(j, flags)
		}
	}
	want := []string{"lr1e-05", "lr3e-05", "lr0.0001", "lr0.0003", "whole-seed1", "masked-seed2", "whole-seed2", "masked-seed3", "whole-seed3"}
	if got := slices.Sorted(maps.Keys(names)); !slices.Equal(got, slices.Sorted(slices.Values(want))) {
		t.Errorf("the names %v, want %v", got, want)
	}
	for _, n := range []int{0, 5, 15} {
		testutil.MustPanic(t, fmt.Sprintf("%d batches", n), func() { fineTune(ftShape, ftBudget, n, 1e-4, 1, false) })
	}
}

// TestEpochVals: the epochs' ends of a log of 3 epochs of 20 steps, a point
// every 2, and the lowest, the first of equals; a missing end, and a NaN at
// one, are errors.
func TestEpochVals(t *testing.T) {
	logOf := func(vals ...float64) []trainer.Point {
		var log []trainer.Point
		for s := 0; s <= 60; s += 2 {
			log = append(log, trainer.Point{Step: s, Val: 9})
		}
		for e, v := range vals {
			log[10*(e+1)].Val = v
		}
		return log
	}
	for _, c := range []struct {
		vals  []float64
		epoch int
	}{{[]float64{3, 2, 2.5}, 2}, {[]float64{2, 2.5, 3}, 1}, {[]float64{3, 2.5, 2}, 3}, {[]float64{2, 3, 2}, 1}} {
		vals, epoch, score, err := epochVals(logOf(c.vals...), 20)
		if err != nil || !slices.Equal(vals, c.vals) || epoch != c.epoch || score != c.vals[c.epoch-1] {
			t.Errorf("%v: %v, epoch %d, score %v, %v; want epoch %d", c.vals, vals, epoch, score, err, c.epoch)
		}
	}
	short := logOf(3, 2, 2.5)[:30]
	nan := logOf(3, math.NaN(), 2.5)
	for name, log := range map[string][]trainer.Point{"no step 60": short, "a NaN at step 40": nan} {
		if _, _, _, err := epochVals(log, 20); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestPickRate: D11's rule. The lowest wins, unless a smaller rate lies
// within 0.01 nats of it: then the smallest such. A score 0.0099 above the
// lowest is within, and one 0.0101 above it is not.
func TestPickRate(t *testing.T) {
	for _, c := range []struct {
		scores []float64
		want   int
	}{
		{[]float64{2.30, 2.10, 2.05, 2.20}, 2},
		{[]float64{2.30, 2.055, 2.05, 2.20}, 1},
		{[]float64{2.30, 2.0599, 2.05, 2.20}, 1},
		{[]float64{2.30, 2.0601, 2.05, 2.20}, 2},
		{[]float64{2.055, 2.06, 2.05, 2.20}, 0},
		{[]float64{2.30, 2.20, 2.10, 2.00}, 3},
	} {
		if got := pickRate(ftRates, c.scores); got != c.want {
			t.Errorf("scores %v: rate %d, want %d", c.scores, got, c.want)
		}
	}
	testutil.MustPanic(t, "a score too few", func() { pickRate(ftRates, []float64{1, 2, 3}) })
	testutil.MustPanic(t, "no rates", func() { pickRate(nil, nil) })
	testutil.MustPanic(t, "falling rates", func() { pickRate([]float64{3e-4, 1e-4}, []float64{1, 2}) })
}

// newFineTune returns the harness of the fine-tune's experiment name, its
// files in checkpoints/phase12/name, on the corpus oasst as a fine-tune of
// GPT-2 reads it (newHarnessIn): skipped without a GPU or the corpus's
// files. The corpus must cut into ftBatches train batches, the epochs that
// the jobs were written for.
func newFineTune(t *testing.T, name string) *harness {
	t.Helper()
	testutil.Fetched(t, "gpt2") // GPT-2's weights, the base, or a skip that names their command
	h := newHarnessIn(t, filepath.Join(ftDir, name), rateJob(ftRates[0]).Recipe)
	if n := h.c.Chat.TrainBatches; n != ftBatches {
		t.Fatalf("train cuts into %d batches, and the jobs were written for %d", n, ftBatches)
	}
	return h
}

// TestFineTuneRate is the first experiment of step 9 of tasks/12-finetune.md
// (D11, derivation 10): GPT-2 fine-tuned on OASST1 at each of ftRates,
// masked, seed 1, three epochs on the GPU, each run in a subtest of its name
// (lr1e-05 …), its files in checkpoints/phase12/rate/ with the checkpoint of
// its best epoch. Once all four are there, it logs the analysis (rateReport)
// and D11's pick, with what derivation 10 predicts of the update ratios and
// of the move of the weights (ftBaseOf, moveOf). A run takes about 45 minutes
// and 11 GB, alone on the machine; a script trains each in a process of its
// own, and then
//
//	LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestFineTuneRate$' ./internal/scaling
//
// reads them back and logs the analysis in about a minute.
func TestFineTuneRate(t *testing.T) {
	testutil.LongExperiment(t)
	h := newFineTune(t, "rate")
	var jobs []job
	for _, lr := range ftRates {
		jobs = append(jobs, rateJob(lr))
	}
	runs := ftRuns(t, h, jobs)
	if len(runs) < len(jobs) {
		t.Skipf("%d of the %d runs here; the analysis needs all", len(runs), len(jobs))
	}
	base := ftBaseOf(t, h)
	for i := range runs {
		runs[i].move = moveOf(t, h, base, runs[i].res.Job)
		debug.FreeOSMemory() // the checkpoint's run, 2 GB with its AdamW, before the next
	}
	rateReport(t, runs, base.sizes)
}

// ftBase is what the analysis reads of the model every run starts from,
// GPT-2 grown: the watched matrices (watched), the standard deviation of
// each, std(W₀), and the rows of C of the ids that train's conversations
// read, as inputs or targets.
type ftBase struct {
	ws    []*nn.Param
	sizes []float64
	seen  []bool
}

// ftBaseOf returns the ftBase of GPT-2 grown, read from h.data, on h's
// corpus.
func ftBaseOf(t *testing.T, h *harness) ftBase {
	t.Helper()
	m, _, err := gpt2.Load(h.data)
	if err != nil {
		t.Fatal(err)
	}
	m.Grow(h.c.Tok.Size() - m.Config.V)
	_, ws := watched(m)
	b := ftBase{ws: ws, seen: make([]bool, m.Config.V)}
	for _, w := range ws {
		b.sizes = append(b.sizes, diag.Summarize(w.W.Data).Std)
	}
	for _, span := range h.c.Chat.Parts[0] {
		for _, id := range h.c.IDs[span.Lo:span.Hi] {
			b.seen[id] = true
		}
	}
	return b
}

// ftMove is how far a run moved the weights from GPT-2 grown by its best
// checkpoint (derivation 10): std(W − W₀)/std(W₀) of the blocks' 48
// matrices, their geometric mean, of P, and of C's rows of the ids that
// train reads and of those it never reads, each over the rows' numbers;
// and the step of the checkpoint.
type ftMove struct {
	Step   int     `json:"step"`
	Blocks float64 `json:"blocks"`
	P      float64 `json:"p"`
	Seen   float64 `json:"seen"`
	Unseen float64 `json:"unseen"`
}

// moveOf returns the ftMove of j's best checkpoint on h, against base: read
// back from h.dir/<name>-move.json, or else measured on the checkpoint and
// written there through a .part file (cli.ReplaceFile), so that the analysis
// outlives the checkpoint, which step 10 of tasks/12-finetune.md deletes
// (D11). It fails t if the file cannot be read or decoded, and with
// recipe.Resume's errors and those of writing.
func moveOf(t *testing.T, h *harness, base ftBase, j job) ftMove {
	t.Helper()
	path := filepath.Join(h.dir, j.Name)
	var mv ftMove
	if b, err := os.ReadFile(path + "-move.json"); err == nil {
		if err := json.Unmarshal(b, &mv); err != nil {
			t.Fatalf("%s-move.json: %v", path, err)
		}
		return mv
	} else if !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	x, _, err := recipe.Resume(path+".ckpt", h.data)
	if err != nil {
		t.Fatal(err)
	}
	_, ws := watched(x.Model.(*gpt.Model))
	ratio := func(w, w0 []float32) float64 {
		d := make([]float32, len(w))
		for i := range w {
			d[i] = w[i] - w0[i]
		}
		return diag.Ratio(d, w0)
	}
	mv = ftMove{Step: x.TC.From.Step, P: ratio(ws[1].W.Data, base.ws[1].W.Data)}
	var logs float64
	for k := 2; k < len(ws); k++ {
		logs += math.Log10(ratio(ws[k].W.Data, base.ws[k].W.Data))
	}
	mv.Blocks = math.Pow(10, logs/float64(len(ws)-2))
	d := base.ws[0].W.Shape[1]
	var rows [2][2][]float32 // [unseen, seen][W, W₀]
	for id, seen := range base.seen {
		k := 0
		if seen {
			k = 1
		}
		rows[k][0] = append(rows[k][0], ws[0].W.Data[id*d:(id+1)*d]...)
		rows[k][1] = append(rows[k][1], base.ws[0].W.Data[id*d:(id+1)*d]...)
	}
	mv.Unseen, mv.Seen = ratio(rows[0][0], rows[0][1]), ratio(rows[1][0], rows[1][1])
	if err := writeJSON(path+"-move.json", mv); err != nil {
		t.Fatal(err)
	}
	return mv
}

// rateSummary is what rateReport finds: each run's val at its epochs' ends,
// its best epoch and score, and D11's pick, an index of ftRates; and each
// run's ρ (rhoOf) of C and of the blocks' matrices, the geometric mean over
// each epoch's records after step 0, by run and epoch.
type rateSummary struct {
	vals            [][]float64
	epochs          []int
	scores          []float64
	pick            int
	rhoC, rhoBlocks [][]float64
}

// schedule returns the rate of each step of r, a fine-tune's recipe, as
// recipe.New's schedule gives it: a warmup and a cosine to η/10.
func schedule(r recipe.Recipe) optim.Schedule {
	lr := float32(r.LR)
	return optim.WarmupCosine(lr, lr/10, r.Warmup, r.Steps)
}

// rhoOf returns ρ = r·std(W₀)/LR(s) of matrix k of u at its record i
// (derivation 10): the root mean square of Adam's m̂/(√v̂ + ε) over the
// matrix, if std(W) stays std(W₀), which a run moves by a few percent.
func rhoOf(u *diag.Updates, k, i int, size float64, lr optim.Schedule) float64 {
	return math.Pow(10, u.Ratios[k][i]) * size / float64(lr(u.Steps[i]))
}

// groupRho returns the geometric mean of rhoOf over the matrices ks of u and
// its records is, whose sizes are std(W₀).
func groupRho(u *diag.Updates, ks, is []int, sizes []float64, lr optim.Schedule) float64 {
	var logs float64
	for _, i := range is {
		for _, k := range ks {
			logs += math.Log10(rhoOf(u, k, i, sizes[k], lr))
		}
	}
	return math.Pow(10, logs/float64(len(ks)*len(is)))
}

// epochRecords returns the records of u in epoch e of n steps, from 1, but
// step 0's: the steps of Adam's settled moments.
func epochRecords(u *diag.Updates, e, n int) []int {
	var is []int
	for i, s := range u.Steps {
		if s > 0 && s >= (e-1)*n && s < e*n {
			is = append(is, i)
		}
	}
	return is
}

// epochReport logs the epochs of runs, the fine-tunes at rates, one at each
// in order, from the smallest, under the title what: each run's val at step
// 0 and at its epochs' ends, its train sample's at the same points, its best
// epoch and score, and each epoch's gradient norms, the mean, the largest
// and the share of the steps clipped; and D11's pick among the rates
// (pickRate). It returns each run's vals, best epoch and score, and the
// pick. It fails t unless there is a run at each rate, and if a run's log
// lacks an epoch's end.
func epochReport(t *testing.T, what string, runs []ftRun, rates []float64) (vals [][]float64, epochs []int, scores []float64, pick int) {
	if len(runs) != len(rates) {
		t.Fatalf("%d runs, want one at each of the %d rates", len(runs), len(rates))
	}
	rows := []string{"rate     val at 0  epoch 1  epoch 2  epoch 3   train 1  train 2  train 3   best  score"}
	norms := []string{"rate     norm: epoch 1  epoch 2  epoch 3   max: epoch 1  epoch 2  epoch 3   clipped: epoch 1  epoch 2  epoch 3"}
	for i, r := range runs {
		v, epoch, score, err := epochVals(r.log, ftBatches)
		if err != nil {
			t.Fatalf("%s: %v", r.res.Job.Name, err)
		}
		vals, epochs, scores = append(vals, v), append(epochs, epoch), append(scores, score)
		train := map[int]float64{}
		var norm, most, clipped [ftEpochs]float64
		for _, p := range r.log[1:] {
			train[p.Step] = p.Train
			e := (p.Step - 1) / ftBatches
			norm[e] += p.Norm * float64(r.res.Job.Recipe.Every) / ftBatches // each point is the mean of Every steps
			most[e] = max(most[e], p.MaxNorm)
			clipped[e] += float64(p.Clipped) / ftBatches
		}
		rows = append(rows, fmt.Sprintf("%-7g  %8.4f  %7.4f  %7.4f  %7.4f   %7.4f  %7.4f  %7.4f   %4d  %.4f",
			rates[i], r.log[0].Val, v[0], v[1], v[2], train[ftBatches], train[2*ftBatches], train[3*ftBatches], epoch, score))
		norms = append(norms, fmt.Sprintf("%-7g        %7.3f  %7.3f  %7.3f        %7.3f  %7.3f  %7.3f            %6.1f%%  %6.1f%%  %6.1f%%",
			rates[i], norm[0], norm[1], norm[2], most[0], most[1], most[2], 100*clipped[0], 100*clipped[1], 100*clipped[2]))
	}
	t.Logf("%s: val's replies and the train sample's, in nats a target, at the epochs' ends:\n%s", what, strings.Join(rows, "\n"))
	pick = pickRate(rates, scores)
	t.Logf("D11's pick: %g, score %.4f (the lowest %.4f; a smaller rate within %v nats of it wins)",
		rates[pick], scores[pick], slices.Min(scores), ftTie)
	t.Logf("the gradient's norm before clipping at 1, each epoch's mean, largest, and share of steps clipped:\n%s", strings.Join(norms, "\n"))
	return vals, epochs, scores, pick
}

// rateReport logs the analysis of the rate's runs, one at each of ftRates
// in order, and returns its summary; sizes are std(W₀) of the watched
// matrices (ftBase):
//   - each run's val at step 0 and at its epochs' ends, its train sample's
//     at the same points, and its best epoch and score;
//   - D11's pick (pickRate);
//   - each epoch's gradient norms: the mean, the largest, and the share of
//     the steps clipped;
//   - the update ratio at step 0 of C, P and the blocks' matrices against
//     derivation 10's LR(0)/std(W₀);
//   - ρ, Adam's step in units of the rate, of C, P and the blocks, each
//     epoch's geometric mean, against derivation 10's 0.23 to 1;
//   - the move of the weights at the best checkpoint, if the runs hold it,
//     against derivation 10's walk √(Σ LR²)/std(W₀) and drift Σ LR/std(W₀)
//     over the steps to it;
//   - with LLM_CHARTS, the val of each run along its three epochs
//     (finetune-rate.svg), and the blocks' ρ along them
//     (finetune-rho.svg).
//
// It fails t if a run's log lacks an epoch's end.
func rateReport(t *testing.T, runs []ftRun, sizes []float64) (s rateSummary) {
	s.vals, s.epochs, s.scores, s.pick = epochReport(t, "the rates, masked, seed 1", runs, ftRates)

	blocks := make([]int, len(sizes)-2)
	for k := range blocks {
		blocks[k] = k + 2
	}
	groups := []struct {
		name string
		ks   []int
	}{{"C", []int{0}}, {"P", []int{1}}, {"blocks", blocks}}
	first := []string{"rate     LR(0)      C: log₁₀ r₀  predicted   P: log₁₀ r₀  predicted   blocks: log₁₀ r₀  predicted  (least, most of the 48's r₀ − prediction)"}
	rho := []string{"rate     C: step 31  epoch 1  epoch 2  epoch 3   P: step 31  epoch 1  epoch 2  epoch 3   blocks: step 31  epoch 1  epoch 2  epoch 3"}
	for i, r := range runs {
		u, lr := r.ratios, schedule(r.res.Job.Recipe)
		if u.Steps[0] != 0 || u.Steps[1] != r.res.Job.Recipe.Every {
			t.Fatalf("%s: the ratios recorded at steps %v…, want 0, %d, …", r.res.Job.Name, u.Steps[:2], r.res.Job.Recipe.Every)
		}
		line := fmt.Sprintf("%-7g  %.3g", ftRates[i], lr(0))
		rhoLine := fmt.Sprintf("%-7g", ftRates[i])
		var rhos [][]float64
		for _, g := range groups {
			var got, want float64
			least, most := math.Inf(1), math.Inf(-1)
			for _, k := range g.ks {
				pred := math.Log10(float64(lr(0)) / sizes[k])
				got, want = got+u.Ratios[k][0], want+pred
				least, most = min(least, u.Ratios[k][0]-pred), max(most, u.Ratios[k][0]-pred)
			}
			n := float64(len(g.ks))
			line += fmt.Sprintf("   %11.4f  %9.4f", got/n, want/n)
			if len(g.ks) > 1 {
				line += fmt.Sprintf("  (%+.4f, %+.4f)", least, most)
			}
			var gm []float64
			for e := 1; e <= ftEpochs; e++ {
				gm = append(gm, groupRho(u, g.ks, epochRecords(u, e, ftBatches), sizes, lr))
			}
			rhoLine += fmt.Sprintf("   %9.3f  %7.3f  %7.3f  %7.3f", groupRho(u, g.ks, []int{1}, sizes, lr), gm[0], gm[1], gm[2])
			rhos = append(rhos, gm)
		}
		first, rho = append(first, line), append(rho, rhoLine)
		s.rhoC, s.rhoBlocks = append(s.rhoC, rhos[0]), append(s.rhoBlocks, rhos[2])
	}
	t.Logf("the update ratio r = std(ΔW)/std(W) at step 0, Adam's first step, against derivation 10's LR(0)/std(W₀) (the blocks' the mean of their 48 log₁₀):\n%s",
		strings.Join(first, "\n"))
	t.Logf("ρ = r·std(W₀)/LR(s), Adam's step in units of the rate, the geometric mean over each epoch's records but step 0's; derivation 10: 0.23 for noise, 1 for a constant sign:\n%s",
		strings.Join(rho, "\n"))

	if runs[0].move.Step > 0 {
		var blockSize float64 // the geometric mean of the blocks' std(W₀)
		for _, k := range blocks {
			blockSize += math.Log10(sizes[k])
		}
		blockSize = math.Pow(10, blockSize/float64(len(blocks)))
		moves := []string{"rate     step   blocks  (walk, drift)            P        C, ids read  C, ids never read  (walk, drift of C)"}
		for i, r := range runs {
			lr := schedule(r.res.Job.Recipe)
			var sum, squares float64
			for s := range r.move.Step {
				sum, squares = sum+float64(lr(s)), squares+float64(lr(s))*float64(lr(s))
			}
			mv := r.move
			moves = append(moves, fmt.Sprintf("%-7g  %4d  %7.4f  (%.4f, %.4f)  %7.4f  %11.4f  %17.4f  (%.4f, %.4f)", ftRates[i], mv.Step,
				mv.Blocks, math.Sqrt(squares)/blockSize, sum/blockSize, mv.P, mv.Seen, mv.Unseen, math.Sqrt(squares)/sizes[0], sum/sizes[0]))
		}
		t.Logf("the move std(W − W₀)/std(W₀) at the best checkpoint, against derivation 10's walk √(Σ LR²)/std(W₀) and drift Σ LR/std(W₀) over the steps to it (the blocks' the geometric mean of their 48):\n%s",
			strings.Join(moves, "\n"))
	}

	testutil.DrawChart(t, "finetune-rate", func(w io.Writer) error {
		var series []plot.Series
		for i, r := range runs {
			series = append(series, valSeries(fmt.Sprintf("η = %g", ftRates[i]), r.log))
		}
		return plot.Lines(w, "GPT-2 fine-tuned on OASST1: val's replies at four rates", "epoch", "val (nats a reply target)", nil, series)
	})
	testutil.DrawChart(t, "finetune-rho", func(w io.Writer) error {
		var series []plot.Series
		for i, r := range runs {
			u, lr := r.ratios, schedule(r.res.Job.Recipe)
			var x, y []float64
			for k, step := range u.Steps[1:] {
				x, y = append(x, float64(step)/ftBatches), append(y, groupRho(u, blocks, []int{k + 1}, sizes, lr))
			}
			series = append(series, plot.Series{Name: fmt.Sprintf("η = %g", ftRates[i]), X: x, Y: y})
		}
		return plot.Lines(w, "Adam's step of the blocks' matrices in units of the rate, ρ", "epoch", "ρ (geometric mean of the 48)", nil, series)
	})
	return s
}

// TestRateReport rehearses TestFineTuneRate's analysis (rateReport) on runs
// made up so that each number is known. The epochs' ends of the four rates
// have val (2.4, 2.3, 2.2), (2.2, 2.105, 2.11), (2.1, 2.12, 2.2) and (2.15,
// 2.3, 2.5): best epochs 3, 2, 1 and 1, and the pick is 3·10⁻⁵, whose 2.105
// lies within 0.01 nats of 10⁻⁴'s lowest 2.1. Each run records ratios at
// steps 0, 31, …, 899 of 50 matrices of sizes 0.1 + 0.001k, at ρ = 0.9 for
// C and 0.3 for the rest, but 1 at step 0: r = ρ·LR(s)/std(W₀), so each
// epoch's ρ, which leaves out step 0, is 0.9 or 0.3 to the twelfth digit. A
// run without an epoch's end fails the analysis, which the test does not
// run; it draws no chart.
func TestRateReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	ends := [][]float64{{2.4, 2.3, 2.2}, {2.2, 2.105, 2.11}, {2.1, 2.12, 2.2}, {2.15, 2.3, 2.5}}
	sizes := make([]float64, 50)
	for k := range sizes {
		sizes[k] = 0.1 + 0.001*float64(k)
	}
	var runs []ftRun
	for i, lr := range ftRates {
		j := rateJob(lr)
		r := ftRun{res: result{Job: j}, ratios: &diag.Updates{Ratios: make([][]float64, len(sizes))}}
		for step := 0; step <= j.Recipe.Steps; step += j.Recipe.Every {
			p := trainer.Point{Step: step, Val: 2.5, Train: 2.4, Norm: 4, MaxNorm: 8, Clipped: j.Recipe.Every}
			if step > 0 && step%ftBatches == 0 {
				p.Val = ends[i][step/ftBatches-1]
			}
			r.log = append(r.log, p)
			if step == j.Recipe.Steps {
				break
			}
			r.ratios.Steps = append(r.ratios.Steps, step)
			for k, size := range sizes {
				rho := 0.3
				switch {
				case step == 0:
					rho = 1 // Adam's first step, which each epoch's mean leaves out
				case k == 0:
					rho = 0.9
				}
				r.ratios.Ratios[k] = append(r.ratios.Ratios[k], math.Log10(rho*float64(schedule(j.Recipe)(step))/size))
			}
		}
		runs = append(runs, r)
	}
	s := rateReport(t, runs, sizes)
	if s.pick != 1 || !slices.Equal(s.epochs, []int{3, 2, 1, 1}) || !slices.Equal(s.scores, []float64{2.2, 2.105, 2.1, 2.15}) {
		t.Errorf("pick %d, epochs %v, scores %v; want 1, [3 2 1 1], [2.2 2.105 2.1 2.15]", s.pick, s.epochs, s.scores)
	}
	for i := range ftRates {
		for e := range ftEpochs {
			if !near(s.rhoC[i][e], 0.9, 1e-12) || !near(s.rhoBlocks[i][e], 0.3, 1e-12) {
				t.Errorf("rate %g, epoch %d: ρ of C %v and of the blocks %v, want 0.9 and 0.3", ftRates[i], e+1, s.rhoC[i][e], s.rhoBlocks[i][e])
			}
		}
	}
}

// ftStops is how many of val's conversations, the first in the token file's
// order, each run of the mask draws a reply to (D12): the first 50 of the
// 100 of step 8's baselines.
const ftStops = 50

// ftSampler is D12's setting of a reply drawn, phase 9's, as step 8 drew
// the baselines': temperature 0.7 and top-p 0.9, each reply from a generator
// of the seed 1 of its own.
var ftSampler = nn.Sampler{Temp: 0.7, TopP: 0.9}

// drawn is a reply drawn to a prompt of val: its ids without its end, whether
// it ended with <|end|> before the window filled, and the true first reply's
// ids, its text's.
type drawn struct {
	IDs   int  `json:"ids"`
	Ended bool `json:"ended"`
	True  int  `json:"true"`
}

// drawing is what a run's replies to val's prompts left in their JSON file:
// the checkpoint they were drawn from, each reply, and the seconds it took.
type drawing struct {
	From    string  `json:"from"`
	Replies []drawn `json:"replies"`
	Seconds float64 `json:"seconds"`
}

// stopped returns how many of d's replies ended.
func (d drawing) stopped() int {
	n := 0
	for _, r := range d.Replies {
		if r.Ended {
			n++
		}
	}
	return n
}

// readDrawing returns the replies that drawStops wrote into the file path,
// and whether the file is there. It is an error if the file cannot be read
// or decoded, or holds the replies of another checkpoint than ckpt, or not n
// of them.
func readDrawing(path, ckpt string, n int) (d drawing, ok bool, err error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return drawing{}, false, nil
	} else if err != nil {
		return drawing{}, false, err
	}
	if err := json.Unmarshal(b, &d); err != nil {
		return drawing{}, false, fmt.Errorf("%s: %w", path, err)
	}
	if d.From != ckpt || len(d.Replies) != n {
		return drawing{}, false, fmt.Errorf("%s holds %d replies of %s, want %d of %s: remove it to draw them", path, len(d.Replies), d.From, n, ckpt)
	}
	return d, true, nil
}

// drawStops returns the replies of the model of the checkpoint ckpt to the
// first user's turn of the first n of val's conversations (D12): read back
// from dir/<name>-stops.json if it holds replies of ckpt, or else drawn and
// written there. A reply is drawn on the CPU by chat.Draw from the prompt
// <|endoftext|><|user|>…<|end|><|assistant|> (chat.Template.Prompt), by
// ftSampler, until <|end|> or the window is full. Each prompt, its reply (▸)
// and the true reply (▹) go to dir/<name>-replies.txt, then the JSON through
// a .part file (cli.ReplaceFile). The corpus and the model are those that
// recipe.Resume reads from ckpt and data. It fails t with their errors, and
// with readDrawing's.
func drawStops(t *testing.T, ckpt, data, dir, name string, n int) drawing {
	t.Helper()
	path := filepath.Join(dir, name)
	if d, ok, err := readDrawing(path+"-stops.json", ckpt, n); err != nil {
		t.Fatal(err)
	} else if ok {
		return d
	}

	start := time.Now()
	x, c, err := recipe.Resume(ckpt, data)
	if err != nil {
		t.Fatal(err)
	}
	m, tmpl, tok := x.Model.(*gpt.Model), c.Chat.Template, c.Tok.(*tokenizer.BPE)
	decode := func(ids []uint16) string {
		s, err := tok.Decode(dataset.Ints(ids))
		if err != nil {
			t.Fatal(err)
		}
		return strings.ToValidUTF8(s, "�") // a reply may stop inside a character's bytes
	}
	d := drawing{From: ckpt}
	var text strings.Builder
	sampler := ftSampler // its scratch serves every reply; it keeps no other state
	for k, span := range c.Chat.Parts[1][:n] {
		conv, err := tmpl.Decode(c.IDs[span.Lo:span.Hi])
		if err != nil {
			t.Fatal(err)
		}
		prompt := tmpl.Prompt(conv[:1])
		ids, rs := tmpl.Replies(conv[:2]) // OASST's turns alternate from the user's, and the cut kept a reply
		reply, stop := chat.Draw(m, tmpl, tensor.NewRNG(1), prompt, m.Config.T-len(prompt), &sampler)
		d.Replies = append(d.Replies, drawn{IDs: len(reply), Ended: stop == chat.EndOfTurn, True: rs[0].Text.Hi - rs[0].Text.Lo})
		fmt.Fprintf(&text, "%d. %v after %d ids (the prompt %d ids, the true reply %d)\n%s\n▸%s\n▹%s\n\n",
			k+1, stop, len(reply), len(prompt), rs[0].Text.Hi-rs[0].Text.Lo, conv[0].Text, decode(reply), decode(ids[rs[0].Text.Lo:rs[0].Text.Hi]))
	}
	d.Seconds = time.Since(start).Seconds()
	if err := os.WriteFile(path+"-replies.txt", []byte(text.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(path+"-stops.json", d); err != nil {
		t.Fatal(err)
	}
	return d
}

// TestFineTuneMask is the second experiment of step 9 of tasks/12-finetune.md
// (D11, derivation 10): at the rate that TestFineTuneRate's runs pick, read
// back from checkpoints/phase12/rate/, the masked loss against the loss on
// every id but the pads, at the seeds 1 to 3 of the batches' order, paired by
// seed. The masked run at seed 1 is the rate's own. Each run is a subtest of
// its name (masked-seed2, whole-seed1 …), which trains it, its files in
// checkpoints/phase12/mask/, and draws its best checkpoint's replies to
// ftStops of val's prompts on the CPU (drawStops). Once all six are there, it
// logs the analysis and D11's verdict (maskReport). A run takes about 45
// minutes on the GPU and its replies a few on the CPU; a script runs each in
// a process of its own, and then
//
//	LLM_LONG=1 LLM_CHARTS=tasks/12-finetune go test -v -timeout 0 -run 'TestFineTuneMask$' ./internal/scaling
//
// reads them back and logs the analysis in seconds.
func TestFineTuneMask(t *testing.T) {
	testutil.LongExperiment(t)
	h := newFineTune(t, "mask")
	rate := under(h, "rate") // the rate's runs, on the same corpus
	lr := fullRate(t, h)
	t.Logf("the rate that TestFineTuneRate's runs pick: %g", lr)
	runs := map[bool][]ftRun{}
	stops := map[string]drawing{}
	for s := uint64(1); s <= ftSeeds; s++ {
		for _, all := range []bool{false, true} {
			j, on, name := maskJob(lr, s, all), h, armName(s, all)
			if s == 1 && !all {
				on = rate
			}
			t.Run(name, func(t *testing.T) {
				r := ftRead(t, on, j)
				runs[all] = append(runs[all], r)
				stops[name] = drawStops(t, filepath.Join(on.dir, j.Name)+".ckpt", h.data, h.dir, name, ftStops)
			})
		}
	}
	if len(stops) < 2*ftSeeds {
		t.Skipf("%d of the %d runs here; the analysis needs all", len(stops), 2*ftSeeds)
	}
	maskReport(t, runs[false], runs[true], stops)
}

// maskSummary is what maskReport finds: each arm's scores by seed, their
// paired comparison, the whole conversation against the mask, and each
// arm's standard deviation over its seeds and their pooled one; and of each
// run's replies, in the order masked-seed1, whole-seed1, masked-seed2 …, how
// many ended, the median length of those, and the true replies' median.
type maskSummary struct {
	masked, whole []float64
	paired        Paired
	sdMasked      float64
	sdWhole       float64
	pooled        float64
	stopped       []int
	ended, truth  []float64
}

// maskReport logs the analysis of the mask's runs, the masked and the whole
// conversation's at the seeds 1 to ftSeeds in order, with their replies by
// name (masked-seed1 …), and returns its summary:
//   - each run's val at its epochs' ends, its best epoch and score;
//   - dₛ = whole(s) − masked(s), their mean, standard error and 95%
//     interval at 2 degrees of freedom, and D11's verdict (Compare): the
//     whole conversation helps, hurts, or is within the noise, and then
//     the mask stays;
//   - the noise of a fine-tune: each arm's standard deviation over its
//     seeds, and the two pooled;
//   - each run's stop rate of ftStops replies, the median length of those
//     that ended, and the true replies';
//   - with LLM_CHARTS, each run's val along its epochs (finetune-mask.svg).
//
// It fails t unless each arm has ftSeeds runs with an end at every epoch,
// and every run its replies.
func maskReport(t *testing.T, masked, whole []ftRun, stops map[string]drawing) (s maskSummary) {
	if len(masked) != ftSeeds || len(whole) != ftSeeds {
		t.Fatalf("%d masked runs and %d whole, want %d of each", len(masked), len(whole), ftSeeds)
	}
	rows := []string{"seed   masked: epoch 1  epoch 2  epoch 3  best  score    whole: epoch 1  epoch 2  epoch 3  best  score    d"}
	for k := range ftSeeds {
		var line []string
		for arm, r := range []ftRun{masked[k], whole[k]} {
			vals, epoch, score, err := epochVals(r.log, ftBatches)
			if err != nil {
				t.Fatalf("%s: %v", r.res.Job.Name, err)
			}
			line = append(line, fmt.Sprintf("%15.4f  %7.4f  %7.4f  %4d  %.4f", vals[0], vals[1], vals[2], epoch, score))
			if arm == 0 {
				s.masked = append(s.masked, score)
			} else {
				s.whole = append(s.whole, score)
			}
		}
		rows = append(rows, fmt.Sprintf("%4d  %s  %s  %+.4f", k+1, line[0], line[1], s.whole[k]-s.masked[k]))
	}
	t.Logf("the mask against the whole conversation: val's replies at the epochs' ends, the best epoch and its score:\n%s", strings.Join(rows, "\n"))
	s.paired = Compare(s.masked, s.whole)
	verdict := s.paired.Verdict()
	keeps := "the mask stays (D11)"
	if verdict == "helps" {
		keeps = "the whole conversation replaces the mask (D11)"
	}
	t.Logf("dₛ = whole(s) − masked(s): mean %+.4f, SE %.4f, 95%% interval [%+.4f, %+.4f] at %d degrees of freedom (t = %.3f): the whole conversation %s; %s",
		s.paired.Mean, s.paired.SE, s.paired.Lo, s.paired.Hi, ftSeeds-1, TQuantile(0.975, ftSeeds-1), verdict, keeps)
	_, s.sdMasked = MeanSD(s.masked)
	_, s.sdWhole = MeanSD(s.whole)
	s.pooled, _ = PooledSD([][]float64{s.masked, s.whole})
	t.Logf("the noise of a fine-tune by the order of its batches: the standard deviation of the scores over %d seeds, masked %.4f, whole %.4f, pooled %.4f nats",
		ftSeeds, s.sdMasked, s.sdWhole, s.pooled)

	lines := []string{"run            stopped  of    median ids of those that ended  the true replies' median"}
	for k := range ftSeeds {
		for _, all := range []bool{false, true} {
			name := armName(uint64(k+1), all)
			d, ok := stops[name]
			if !ok {
				t.Fatalf("no replies of %s", name)
			}
			var ended, truth []float64
			for _, r := range d.Replies {
				if r.Ended {
					ended = append(ended, float64(r.IDs))
				}
				truth = append(truth, float64(r.True))
			}
			med := math.NaN()
			if len(ended) > 0 {
				med = median(ended)
			}
			s.stopped, s.ended, s.truth = append(s.stopped, d.stopped()), append(s.ended, med), append(s.truth, median(truth))
			lines = append(lines, fmt.Sprintf("%-13s  %7d  %3d   %31.0f  %24.0f", name, d.stopped(), len(d.Replies), med, s.truth[len(s.truth)-1]))
		}
	}
	t.Logf("the replies to the first user's turn of the first %d of val's conversations, from each run's best checkpoint, until <|end|> or the window (D12):\n%s",
		ftStops, strings.Join(lines, "\n"))

	testutil.DrawChart(t, "finetune-mask", func(w io.Writer) error {
		var series []plot.Series
		for _, arm := range []struct {
			name string
			runs []ftRun
		}{{"masked", masked}, {"whole", whole}} {
			for k, r := range arm.runs {
				series = append(series, valSeries(fmt.Sprintf("%s, seed %d", arm.name, k+1), r.log))
			}
		}
		return plot.Lines(w, "GPT-2 fine-tuned on OASST1: the mask against the whole conversation", "epoch", "val (nats a reply target)", nil, series)
	})
	return s
}

// valSeries returns a chart's line of val along a fine-tune's log, named
// name, its x in epochs of ftBatches steps.
func valSeries(name string, log []trainer.Point) plot.Series {
	x, y := make([]float64, len(log)), make([]float64, len(log))
	for i, p := range log {
		x[i], y[i] = float64(p.Step)/ftBatches, p.Val
	}
	return plot.Series{Name: name, X: x, Y: y}
}

// median returns the median of xs, which it sorts.
func median(xs []float64) float64 {
	slices.Sort(xs)
	n := len(xs)
	if n%2 == 1 {
		return xs[n/2]
	}
	return (xs[n/2-1] + xs[n/2]) / 2
}

// TestMaskReport rehearses TestFineTuneMask's analysis (maskReport) on runs
// made up so that each number is known. The masked runs' scores at the seeds
// 1 to 3 are 2.10 + e, e = (2, −1, 0)·10⁻³, each at its last epoch, and the
// whole conversation's are 0.004 + (−1, 0, 1)·10⁻³ above them, at its second
// epoch: dₛ has mean 0.004 and standard deviation 10⁻³, so SE = 10⁻³/√3 and
// the interval's half-width 4.302653·SE = 0.00248414; it lies above 0, so the
// whole conversation hurts. The masked scores' standard deviation is
// √(7/3)·10⁻³, the whole's √(4/3)·10⁻³, pooled over 4 degrees of freedom
// √(11/6)·10⁻³. Each run draws 3 replies, of 30, 900 and 10 ids, the first
// and last ended, against true replies of 40, 12 and 30: 2 stop, at a median
// of 20 ids, and the true median is 30. A run's replies missing fails the
// analysis, which the test does not run; it draws no chart.
func TestMaskReport(t *testing.T) {
	t.Setenv("LLM_CHARTS", "")
	e, d := []float64{2e-3, -1e-3, 0}, []float64{3e-3, 4e-3, 5e-3}
	run := func(score float64, best int) ftRun {
		r := ftRun{res: result{Job: rateJob(1e-4)}}
		for step := 0; step <= 3*ftBatches; step += 31 {
			p := trainer.Point{Step: step, Val: 2.5}
			if step == best*ftBatches {
				p.Val = score
			}
			r.log = append(r.log, p)
		}
		return r
	}
	var masked, whole []ftRun
	stops := map[string]drawing{}
	for k := range ftSeeds {
		masked, whole = append(masked, run(2.10+e[k], 3)), append(whole, run(2.10+e[k]+d[k], 2))
		for _, all := range []bool{false, true} {
			stops[armName(uint64(k+1), all)] = drawing{Replies: []drawn{{IDs: 30, Ended: true, True: 40}, {IDs: 900, True: 12}, {IDs: 10, Ended: true, True: 30}}}
		}
	}
	s := maskReport(t, masked, whole, stops)
	p := s.paired
	if !near(p.Mean, 0.004, 1e-12) || !near(p.SE, 1e-3/math.Sqrt(3), 1e-12) || !near(p.Hi-p.Mean, 0.00248414, 1e-6) || p.Verdict() != "hurts" {
		t.Errorf("%+v, %s; want d̄ 0.004, SE %v, a half-width 0.00248414, hurts", p, p.Verdict(), 1e-3/math.Sqrt(3))
	}
	if !near(s.sdMasked, math.Sqrt(7.0/3)*1e-3, 1e-12) || !near(s.sdWhole, math.Sqrt(4.0/3)*1e-3, 1e-12) || !near(s.pooled, math.Sqrt(11.0/6)*1e-3, 1e-12) {
		t.Errorf("standard deviations %v, %v, pooled %v; want %v, %v, %v", s.sdMasked, s.sdWhole, s.pooled,
			math.Sqrt(7.0/3)*1e-3, math.Sqrt(4.0/3)*1e-3, math.Sqrt(11.0/6)*1e-3)
	}
	for k := range 2 * ftSeeds {
		if s.stopped[k] != 2 || s.ended[k] != 20 || s.truth[k] != 30 {
			t.Errorf("run %d: %d stopped, median %v of those and %v of the true; want 2, 20 and 30", k, s.stopped[k], s.ended[k], s.truth[k])
		}
	}
}

// tinyShape is the GPT-2 of the tests of a fine-tune, before the chat tokens:
// V = 300 ids of gpt2test's tokenizer, T = 32.
var tinyShape = gpt.Config{V: 300, T: 32, D: 16, Heads: 2, L: 2}

// tinyConvs is the conversations of the tests' chat corpus (tinyChat): at T =
// 32 and a budget of 2T padded ids, train cuts into 10 batches, val into 1.
const tinyConvs = 28

// tinyTune returns fineTune's recipe of tinyShape grown, on tinyChat's corpus,
// at a budget of 2T: 3 epochs of its 10 train batches, a point every step,
// at the rate 3·10⁻³, a warmup of 1 step, seed 1.
func tinyTune(all bool) recipe.Recipe {
	c := tinyShape
	c.V += 3
	return fineTune(c, 2*c.T, 10, 3e-3, 1, all)
}

// tinyChat writes GPT-2's files of a random GPT-2 of tinyShape and a chat
// corpus of n conversations beside them (gpt2test.ChatFiles), and returns
// the directory: conversation k of 1 + k%2 exchanges
// (gpt2test.Conversations).
func tinyChat(t *testing.T, n int) string {
	t.Helper()
	dir, _ := gpt2test.ChatFiles(t, gpt2test.Random(tinyShape, 3), chat.OASST, recipe.GPT2ChatTokens, gpt2test.Conversations(n, 2))
	return dir
}

// TestBestEpoch: bestEpoch's Save writes the checkpoint at an epoch's end of
// 10 steps whose val is below every earlier end's, and at no other point:
// over a run of 3 epochs whose ends have val 3, 2 and 2.5, and whose other
// points have val 1 and 9, it writes at step 10 and step 20, and step 20's
// stays; 2 again at step 30 keeps step 20's, the first of equals as
// epochVals has it. A NaN at step 20 is passed over, and 2.5 at step 30 then
// replaces step 10's 3. After each step the file is the checkpoint of the
// last point written, Resume's state at its step with its log, or none
// before the first.
func TestBestEpoch(t *testing.T) {
	dir := tinyChat(t, tinyConvs)
	r := tinyTune(false)
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	if n := c.Chat.TrainBatches; n != 10 {
		t.Fatalf("%d train batches, want 10", n)
	}
	x := recipe.New(r, c)
	rng, _ := tensor.NewRNG(2).MarshalBinary()
	for _, cs := range []struct {
		ends   []float64
		writes []int // the steps whose checkpoint is written
	}{
		{[]float64{3, 2, 2.5}, []int{10, 20}},
		{[]float64{3, 2, 2}, []int{10, 20}},
		{[]float64{3, math.NaN(), 2.5}, []int{10, 30}},
	} {
		path := filepath.Join(t.TempDir(), "best.ckpt")
		save := bestEpoch(x, path, 10)
		var log []trainer.Point
		at := -1 // the step of the file; -1: none yet
		for s := 0; s <= 30; s++ {
			p := trainer.Point{Step: s, Val: []float64{1, 9}[s%2]}
			if s > 0 && s%10 == 0 {
				p.Val = cs.ends[s/10-1]
			}
			if slices.Contains(cs.writes, s) {
				at = s
			}
			log = append(log, p)
			if err := save(trainer.State{Step: s, RNG: rng, Log: log}); err != nil {
				t.Fatal(err)
			}
			if at < 0 {
				if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("ends %v: a checkpoint at step %d, want none yet (%v)", cs.ends, s, err)
				}
				continue
			}
			y, _, err := recipe.Resume(path, dir)
			if err != nil {
				t.Fatal(err)
			}
			if got := y.TC.From.Step; got != at || len(y.TC.From.Log) != at+1 {
				t.Errorf("ends %v: after step %d the checkpoint is at step %d with %d points, want step %d", cs.ends, s, got, len(y.TC.From.Log), at)
			}
		}
	}
}

// TestHarnessFineTune: what harness.run does with a fine-tune, on the GPU,
// on a GPT-2 of tinyShape and tinyChat's corpus (tinyTune).
//   - The masked run starts from GPT-2 grown, and writes its report, its log,
//     its result, its update ratios and its best epoch's checkpoint, and
//     leaves no .part file. Its Val is the last point's, all of val's one
//     batch, below GPT-2 grown's at step 0. Its steps and evaluations are
//     timed, and the evaluations count two batches a point, val's and the
//     train sample's (clocked.LossPadded).
//   - The checkpoint is at the end of the epoch of the lowest val (epochVals),
//     with the log through it. The analysis's move (ftBaseOf, moveOf) is at
//     its step; that of P, the blocks' geometric mean and that of C's rows
//     that train reads are std(W − W₀)/std(W₀) by sums in float64 to 10⁻⁵,
//     W₀ GPT-2 grown, whose std(W₀) are those sums' too; the other rows move;
//     the rows read are those of the ids of train's conversations, the chat
//     tokens among them but not every id. The move is written beside the
//     run, and read back from there the same once the checkpoint is gone.
//   - The ratios are recorded at every step, for C, P and each block's four
//     matrices (watched). At step 0 a block's matrix moves by ∓LR(0) in
//     every weight (derivation 10), so its log₁₀ r is log₁₀(LR(0)/std(W₀))
//     less 0 to 0.1, W₀ the grown GPT-2's.
//   - The replies drawn from its checkpoint to val's prompts (drawStops) are
//     chat.Draw's from the checkpoint's model, each at the seed 1, their text
//     in a file of their own, and read back the same; read back as replies of
//     another checkpoint, or as another number of them, they are refused.
//   - A second run of the job reads it back and trains nothing.
//   - The run with the loss on every id but the pads trains to another Val.
func TestHarnessFineTune(t *testing.T) {
	ctx := gputest.Context(t)
	dir := tinyChat(t, tinyConvs)
	masked, whole := ftJob("masked", tinyTune(false)), ftJob("whole", tinyTune(true))
	c, err := recipe.Load(dir, masked.Recipe)
	if err != nil {
		t.Fatal(err)
	}
	h := &harness{ctx: ctx, c: c, dir: t.TempDir(), data: dir}
	run := ftRead(t, h, masked)
	path := filepath.Join(h.dir, masked.Name)
	for _, ext := range []string{".log", ".csv", ".json", ".ckpt", "-updates.csv"} {
		if _, err := os.Stat(path + ext); err != nil {
			t.Error(err)
		}
		if _, err := os.Stat(path + ext + ".part"); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("%s.part is left: %v", ext, err)
		}
	}
	last := run.log[len(run.log)-1]
	if run.res.Taken != 30 || run.res.Val != last.Val || !(last.Val < run.log[0].Val) {
		t.Errorf("%d steps, Val %v, the log's val from %v to %v; want 30 steps, the last val, below the first", run.res.Taken, run.res.Val, run.log[0].Val, last.Val)
	}
	if evals := 2 * len(run.log); !(run.res.Steps > 0) || !(run.res.Evals > 0) || run.res.Evaluated != evals {
		t.Errorf("steps %vs, evaluations %vs of %d batches; want both timed, and %d batches, val's one and the train sample's at each of the %d points", run.res.Steps, run.res.Evals, run.res.Evaluated, evals, len(run.log))
	}

	_, epoch, score, err := epochVals(run.log, 10)
	if err != nil {
		t.Fatal(err)
	}
	y, _, err := recipe.Resume(path+".ckpt", dir)
	if err != nil {
		t.Fatal(err)
	}
	if from := y.TC.From; from.Step != 10*epoch || from.Log[len(from.Log)-1].Val != score || len(from.Log) != 10*epoch+1 {
		t.Errorf("the checkpoint at step %d with %d points, want step %d, the end of the best epoch, of val %v", from.Step, len(from.Log), 10*epoch, score)
	}

	base, _, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	base.Grow(3)
	names, ws := watched(base)
	u := run.ratios
	if !slices.Equal(u.Names, names) || len(u.Steps) != 30 || u.Steps[29] != 29 {
		t.Fatalf("the ratios of %v at %d steps (the last %d), want %v at each of 30", u.Names, len(u.Steps), u.Steps[len(u.Steps)-1], names)
	}
	lr0 := float64(masked.Recipe.LR) / float64(masked.Recipe.Warmup)
	for k, w := range ws[2:] {
		want := math.Log10(lr0 / diag.Summarize(w.W.Data).Std)
		if got := u.Ratios[k+2][0]; !(got <= want+1e-3 && got >= want-0.1) {
			t.Errorf("%s at step 0: log₁₀ r = %.4f, want log₁₀(LR(0)/std(W₀)) = %.4f less 0 to 0.1", names[k+2], got, want)
		}
	}

	b := ftBaseOf(t, h)
	mv := moveOf(t, h, b, masked)
	sd := func(w, w0 []float32) float64 { // std(W − W₀) by sums in float64, apart from diag's; std(W) for W₀ nil
		var s, s2 float64
		for i := range w {
			x := float64(w[i])
			if w0 != nil {
				x -= float64(w0[i])
			}
			s, s2 = s+x, s2+x*x
		}
		n := float64(len(w))
		return math.Sqrt(s2/n - s*s/(n*n))
	}
	moved := func(w, w0 []float32) float64 { return sd(w, w0) / sd(w0, nil) }
	for k, w := range ws {
		if !near(b.sizes[k], sd(w.W.Data, nil), 1e-6) {
			t.Errorf("%s: std(W₀) %v, want %v", names[k], b.sizes[k], sd(w.W.Data, nil))
		}
	}
	read := map[int]bool{} // the ids of train's conversations
	for _, span := range c.Chat.Parts[0] {
		for _, id := range c.IDs[span.Lo:span.Hi] {
			read[int(id)] = true
		}
	}
	_, yws := watched(y.Model.(*gpt.Model))
	var logs float64
	for k := 2; k < len(ws); k++ {
		logs += math.Log10(moved(yws[k].W.Data, ws[k].W.Data))
	}
	blocks, dim, v := math.Pow(10, logs/float64(len(ws)-2)), base.Config.D, base.Config.V
	var rows, rows0 []float32 // C's rows of the ids that train reads
	for id := range v {
		if b.seen[id] != read[id] {
			t.Fatalf("id %d read by train: %v, by ftBaseOf: %v", id, read[id], b.seen[id])
		}
		if read[id] {
			rows, rows0 = append(rows, yws[0].W.Data[id*dim:(id+1)*dim]...), append(rows0, ws[0].W.Data[id*dim:(id+1)*dim]...)
		}
	}
	p, seen := moved(yws[1].W.Data, ws[1].W.Data), moved(rows, rows0)
	if mv.Step != 10*epoch || !near(mv.P, p, 1e-5) || !near(mv.Blocks, blocks, 1e-5) || !near(mv.Seen, seen, 1e-5) ||
		!(mv.Unseen > 0) || !(read[v-3] && read[v-2] && read[v-1]) || len(read) == v {
		t.Errorf("the move %+v of %d of %d ids read; want the best epoch's step %d, P's move %v, the blocks' %v, the read rows' %v, the others' above 0, the chat tokens read and not every id",
			mv, len(read), v, 10*epoch, p, blocks, seen)
	}
	if err := os.Rename(path+".ckpt", path+".away"); err != nil {
		t.Fatal(err)
	}
	if got := moveOf(t, h, b, masked); got != mv {
		t.Errorf("the move read back without the checkpoint: %+v, want %+v", got, mv)
	}
	if err := os.Rename(path+".away", path+".ckpt"); err != nil {
		t.Fatal(err)
	}

	n := len(c.Chat.Parts[1])
	d := drawStops(t, path+".ckpt", dir, h.dir, masked.Name, n)
	text, err := os.ReadFile(path + "-replies.txt")
	if err != nil {
		t.Fatal(err)
	}
	m, tmpl, tok := y.Model.(*gpt.Model), c.Chat.Template, c.Tok.(*tokenizer.BPE)
	for k, span := range c.Chat.Parts[1] {
		conv, err := tmpl.Decode(c.IDs[span.Lo:span.Hi])
		if err != nil {
			t.Fatal(err)
		}
		prompt := tmpl.Prompt(conv[:1])
		reply, stop := chat.Draw(m, tmpl, tensor.NewRNG(1), prompt, m.Config.T-len(prompt), &ftSampler)
		_, rs := tmpl.Replies(conv[:2])
		if want := (drawn{IDs: len(reply), Ended: stop == chat.EndOfTurn, True: rs[0].Text.Hi - rs[0].Text.Lo}); d.Replies[k] != want {
			t.Errorf("reply %d: %+v, want %+v, Draw's from the checkpoint", k, d.Replies[k], want)
		}
		s, err := tok.Decode(dataset.Ints(reply))
		if err != nil {
			t.Fatal(err)
		}
		if want := "▸" + strings.ToValidUTF8(s, "�") + "\n▹"; !strings.Contains(string(text), want) {
			t.Errorf("reply %d: %q is not in the replies' text", k, want)
		}
	}
	if again := drawStops(t, path+".ckpt", dir, h.dir, masked.Name, n); !reflect.DeepEqual(again, d) || d.From != path+".ckpt" || len(d.Replies) != n {
		t.Errorf("the replies read back %+v, want %+v, %d of the checkpoint", again, d, n)
	}
	for _, other := range []struct {
		ckpt string
		n    int
	}{{path + ".ckpt", n + 1}, {path + "-other.ckpt", n}} {
		if _, ok, err := readDrawing(path+"-stops.json", other.ckpt, other.n); ok || err == nil {
			t.Errorf("the replies as %d of %s: %v, %v; want an error", other.n, other.ckpt, ok, err)
		}
	}
	if _, ok, err := readDrawing(path+"-none.json", path+".ckpt", n); ok || err != nil {
		t.Errorf("a file that is not there: %v, %v; want not there, and no error", ok, err)
	}

	if again := h.must(t, masked); !reflect.DeepEqual(again, run.res) || h.trained != 1 {
		t.Errorf("read back %+v, %d trained; want %+v, 1", again, h.trained, run.res)
	}
	if w := ftRead(t, h, whole); w.res.Val == run.res.Val || h.trained != 2 {
		t.Errorf("the whole conversation's Val %v, the mask's %v, %d trained: want another Val, 2 trained", w.res.Val, run.res.Val, h.trained)
	}
}

// TestWatched: the matrices of a GPT whose update ratios a fine-tune records,
// in order and by name: C and P, then each block's Proj, Out, Fc₁ and Fc₂, each
// the model's own param.
func TestWatched(t *testing.T) {
	m := gpt.New(gpt.Config{V: 30, T: 8, D: 8, Heads: 2, L: 2}, tensor.NewRNG(1))
	names, ws := watched(m)
	want := []string{"C", "P", "proj.0", "out.0", "fc1.0", "fc2.0", "proj.1", "out.1", "fc1.1", "fc2.1"}
	params := []*nn.Param{m.Tok.Table, m.Pos.Table}
	for _, b := range m.Blocks {
		params = append(params, b.Attn.Proj.W, b.Attn.Out.W, b.Fc1.W, b.Fc2.W)
	}
	if !slices.Equal(names, want) || !slices.Equal(ws, params) {
		t.Errorf("%v, want %v, each the model's own matrix", names, want)
	}
}

// TestReadUpdates: what diag.Updates.WriteCSV writes reads back, infinities
// among the ratios; a file that is missing or empty, without the header of
// step and a name, with a row short, or with a step or a ratio that is not a
// number is an error.
func TestReadUpdates(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "u.csv")
	u := &diag.Updates{Names: []string{"C", "P"}, Steps: []int{0, 31}, Ratios: [][]float64{{math.Inf(1), -2.5}, {-3.25, math.Inf(-1)}}}
	if err := cli.ReplaceFile(path, u.WriteCSV); err != nil {
		t.Fatal(err)
	}
	if got, err := readUpdates(path); err != nil || !reflect.DeepEqual(got, u) {
		t.Errorf("read back %+v, %v; want %+v", got, err, u)
	}
	for name, text := range map[string]string{
		"empty":                "",
		"no step":              "s,C\n0,1\n",
		"no names":             "step\n0\n",
		"a row short":          "step,C,P\n0,1\n",
		"a step not a number":  "step,C\nx,1\n",
		"a ratio not a number": "step,C\n0,y\n",
	} {
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := readUpdates(path); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := readUpdates(filepath.Join(dir, "none.csv")); err == nil {
		t.Error("a missing file: no error")
	}
}
