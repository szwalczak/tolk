package scaling

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime/debug"
	"strings"
	"testing"
	"time"

	"tolk/internal/cli"
	"tolk/internal/diag"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/plot"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The runs of phase 11's experiments (D15 of tasks/11-modern.md), which
// steps 1, 3, 8 and 10 share: a recipe trained on the GPU as cmd/train -gpu
// trains it, its files in a directory of its experiment under
// checkpoints/phase11/, and its result read back from there once it is
// written.

// runsDir is the directory of phase 11's runs, seen from this package's
// tests as testutil.CheckpointDir is. It is not in git.
var runsDir = filepath.Join(testutil.CheckpointDir, "phase11")

// s27 returns phase 8's run of S, S27 of D1 of tasks/11-modern.md, as phase
// 8 and phase 10b's step 9 ran it: cmd/train's defaults, phase 7's GPT of
// d = 128, h = 4 and L = 4 with AdamW at 3·10⁻³, clipped at norm 2, 32
// windows a step and seed 1, on TinyStories' tokens at V = 4096 and
// T = 256, without dropout, with β₂ = 0.95 and a decay of 0.1, a warmup of
// 330 steps of 3300, in 4 micro-batches, a point every 250 steps on samples
// of 524,288 positions (D2).
func s27() recipe.Recipe {
	r := recipe.Phase7()
	r.Corpus, r.Vocab, r.Context, r.Dropout = "tinystories", 4096, 256, 0
	r.Beta2, r.WD, r.Warmup = 0.95, 0.1, 330
	r.Accum, r.Steps, r.Every, r.Eval = 4, 3300, 250, 524288
	return r
}

// job is one run of an experiment: Recipe, whose Seed draws the
// initialization, with its batches drawn from Data, the seed of trainer.Run
// (trainer.Config.Seed), which recipe.New sets to Recipe.Seed + 1 and job
// sets apart (step 1 of tasks/11-modern.md). Data draws nothing else: at
// Eval > 0 the log's samples are drawn from Recipe.Seed + 3 and + 4, and at
// Eval = 0 recipe.New has drawn the train column before Data is set. Name
// names the run's files, unique in its experiment.
type job struct {
	Name   string        `json:"name"`
	Recipe recipe.Recipe `json:"recipe"`
	Data   uint64        `json:"data"`
}

// lostPoint is what an optimizer that stores the weights in bf16 counts
// between two points of a run's log (optim.BF16.Lost, step 10 of
// tasks/11-modern.md): the point's step, the numbers that AdamW's steps since
// the point before moved, and those of them that the rounding put back.
type lostPoint struct {
	Step  int `json:"step"`
	Lost  int `json:"lost"`
	Moved int `json:"moved"`
}

// result is what a run of a job leaves in its JSON file.
type result struct {
	Job       job         `json:"job"`
	Params    int         `json:"params"`
	Taken     int         `json:"taken"`     // the steps taken: Recipe.Steps, or fewer for a run that stopped
	Diverged  bool        `json:"diverged"`  // the last point's (trainer.Point.Diverged)
	Val       float64     `json:"val"`       // all of val at S = T/2, in nats, the run's number (D2); 0 if Diverged
	Steps     float64     `json:"steps"`     // seconds of the steps, the time between evaluations (clocked)
	Evals     float64     `json:"evals"`     // seconds of the evaluations, the log's points and the last val
	Evaluated int         `json:"evaluated"` // positions scored by those evaluations
	Device    string      `json:"device"`
	Lost      []lostPoint `json:"lost,omitempty"` // at each point of the log, if the optimizer counts its lost updates
}

// speed returns the tokens a second of r's steps: the windows of every step
// taken, Batch·T ids each, over the steps' time.
func (r result) speed() float64 {
	return float64(r.Taken*r.Job.Recipe.Batch*r.Job.Recipe.Context) / r.Steps
}

// clocked runs a GPT's passes and steps its optimizer as Passes and
// Optimizer do, and times them by now as TrainAndReport's timer does (D16 of
// tasks/08-tinystories.md): a step's time runs from the end of the step or
// evaluation before it to the end of its optimizer's Step, and an
// evaluation's is Loss's own, of which it counts the positions. trainer.Run
// evaluates before its first step, whose time so has a start. It keeps the
// last loss that Loss returned and how many positions it scored: at the end
// of TrainAndReport's run that is all of val (run).
type clocked struct {
	recipe.Passes
	optim.Optimizer
	now          func() time.Time // the clock: time.Now in a run
	mark         time.Time        // the end of the last step or evaluation
	steps, evals time.Duration
	evaluated    int
	last         float64 // the last Loss, of lastN positions
	lastN        int
}

// eval runs f, an evaluation of n positions, and counts its time and its
// positions with the evaluations'.
func (c *clocked) eval(n int, f func()) {
	start := c.now()
	f()
	c.mark = c.now()
	c.evals += c.mark.Sub(start)
	c.evaluated += n
}

// Loss returns the passes' Loss of pos, and times it.
func (c *clocked) Loss(ids []uint16, pos []int) float64 {
	c.eval(len(pos), func() { c.last, c.lastN = c.Passes.Loss(ids, pos), len(pos) })
	return c.last
}

// LossPadded returns the passes' LossPadded of p, a fine-tune's batch that
// the adapter of D9 of tasks/12-finetune.md scores for the log, and times it
// as an evaluation of one position, a batch. Its LossGradPadded is a step's,
// and is timed with the step.
func (c *clocked) LossPadded(p gpt.Padded) (mean, weight float64) {
	c.eval(1, func() { mean, weight = c.Passes.LossPadded(p) })
	return mean, weight
}

// Step steps the optimizer at the rate lr, and ends the time of a step.
func (c *clocked) Step(lr float32) {
	c.Optimizer.Step(lr)
	now := c.now()
	c.steps += now.Sub(c.mark)
	c.mark = now
}

// harness runs the jobs of one experiment on the GPU of ctx, on the corpus
// c, and keeps their files in dir.
type harness struct {
	ctx     *gpu.Context
	c       *recipe.Corpus
	dir     string
	data    string    // where a fine-tune's base is read, GPT-2's files (D10 of tasks/12-finetune.md); "" for none
	trained int       // the jobs that run has trained, not read back
	log     io.Writer // where a report also goes as it is written; nil: nowhere
	wrap    wrapper   // if not nil, what wraps a run's optimizer (phase 12c); never a fine-tune's
}

// wrapper wraps the optimizer of x, a run whose files start at path, for
// training, as Watch does (step 1 of tasks/12c-symmetry.md): it returns the
// optimizer to train with, whose steps must be x.Opt's to the bit, and a
// function that run calls once the training is done, before the run's CSV
// and JSON, to write the wrapper's files; or an error, which stops the run.
type wrapper func(x *recipe.Run, path string) (optim.Optimizer, func() error, error)

// newHarness returns the harness of the experiment name, its files in
// runsDir/name, on the corpus that r names in testutil.DataDir, its
// report's lines in t's log. It skips t where there is no GPU
// (gputest.Context), and without the corpus's files, with the command that
// writes them (recipe.Load); any other error fails t. It makes the
// directory if it is missing. Every job of the experiment must then read
// the same corpus: the same Corpus, Vocab, Cut and TrainFrac as r.
func newHarness(t *testing.T, name string, r recipe.Recipe) *harness {
	t.Helper()
	return newHarnessIn(t, filepath.Join(runsDir, name), r)
}

// newHarnessIn is newHarness with its files in dir, which need not be
// phase 11's, and a fine-tune's base read from testutil.DataDir with the
// corpus.
func newHarnessIn(t *testing.T, dir string, r recipe.Recipe) *harness {
	t.Helper()
	ctx := gputest.Context(t)
	c, err := recipe.Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	return &harness{ctx: ctx, c: c, dir: dir, data: testutil.DataDir, log: logWriter{t}}
}

// logWriter writes what is written to it into t's log, a line of a report
// at a time, so that a long run shows its progress under go test -v.
type logWriter struct{ t *testing.T }

func (w logWriter) Write(b []byte) (int, error) {
	w.t.Log(strings.TrimSuffix(string(b), "\n"))
	return len(b), nil
}

// load returns the result that path.json holds, a run of j. Its error wraps
// fs.ErrNotExist if there is no such file. It is also an error if the file
// cannot be read, does not parse, or holds a run of another job: the
// experiment's jobs changed, and its old results are removed by hand rather
// than mixed with new ones.
func load(path string, j job) (result, error) {
	b, err := os.ReadFile(path + ".json")
	if err != nil {
		return result{}, err
	}
	var res result
	if err := json.Unmarshal(b, &res); err != nil {
		return result{}, fmt.Errorf("%s.json: %w", path, err)
	}
	if res.Job != j {
		return result{}, fmt.Errorf("%s.json holds a run of %+v, not of %+v: remove it to run the job", path, res.Job, j)
	}
	return res, nil
}

// readLog returns the log that the CSV file at path holds (trainer.ReadCSV).
func readLog(path string) ([]trainer.Point, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return trainer.ReadCSV(f)
}

// run returns the result of j: read back from dir/<j.Name>.json if a run of
// j wrote it (load), or else j trained. j.Recipe is a GPT's, which
// gpu.NewModel takes.
//
// To train j it builds recipe.New's run of j.Recipe on c, sets its batches'
// seed to j.Data, moves the model onto the GPU (gpu.NewModel, released at
// the end), and trains it with TrainAndReport as cmd/train -gpu does: the
// passes on the GPU, the optimizer and the clipping on the CPU, the report
// timed by the clock. Its passes and optimizer are clocked's, which time
// them and keep the last Loss. The run's number is that last Loss, which
// TrainAndReport takes over all of val at S = T/2 at the end of a run that
// did not diverge (at Eval = 0 its last point's val is that). If its
// optimizer counts the updates that bf16 weights lose (optim.BF16), a hook
// reads the counts at each point of the log into the result's Lost (step 10
// of tasks/11-modern.md). The report
// goes to dir/<j.Name>.log as it is written, and to h.log; then the log to
// <j.Name>.csv (trainer.WriteCSV) and the result to <j.Name>.json, each
// through a .part file renamed once written (cli.ReplaceFile), the JSON
// last. So a run interrupted anywhere leaves no result, and is trained
// again from its start (D15).
//
// A fine-tune (D11 of tasks/12-finetune.md) is a job on a chat corpus. If
// its recipe has a base, the run starts from it, GPT-2 read from h.data and
// grown into the model (fromBase), as cmd/train -base does. Its optimizer
// is watched by diag.Updates, which records the update ratio of every
// weight matrix (watched) at each point of the log, into
// <j.Name>-updates.csv, unless it trains by LoRA, which leaves those
// matrices at their bits (step 12 of tasks/12-finetune.md); and at the end
// of each epoch of train's batches whose val is the lowest of the epochs'
// ends so far, its checkpoint is written into <j.Name>.ckpt (bestEpoch).
// Both are written before the JSON. Its number is the log's last val, all
// of val's batches, which the adapter scores by LossPadded, whose time
// clocked counts with the evaluations'.
//
// With h.wrap, a run that is not a fine-tune trains with the optimizer that
// h.wrap returns, and its files are written by the function it returns once
// the training is done, before the CSV and the JSON (phase 12c).
//
// It returns load's error, and trains nothing, if j's JSON file is there
// but is not a result of j. It also returns the error of gpu.NewModel, of
// the base, of the report's file, of the wrapper or of writing the others,
// and an error if the run's last Loss was not all of val.
func (h *harness) run(j job) (result, error) {
	path := filepath.Join(h.dir, j.Name)
	if res, err := load(path, j); !errors.Is(err, fs.ErrNotExist) {
		return res, err
	}

	x := recipe.New(j.Recipe, h.c)
	x.TC.Seed = j.Data
	if j.Recipe.Base != "" {
		if err := h.fromBase(x); err != nil {
			return result{}, fmt.Errorf("%s: %w", j.Name, err)
		}
	}
	var lost []lostPoint
	if o, ok := x.Opt.(interface{ Lost() (lost, moved int) }); ok {
		x.TC.Report = func(p trainer.Point) {
			l, m := o.Lost()
			lost = append(lost, lostPoint{Step: p.Step, Lost: l, Moved: m})
		}
	}
	g, err := gpu.NewModel(h.ctx, x.Model.(*gpt.Model))
	if err != nil {
		return result{}, err
	}
	defer g.Release()
	opt := x.Opt
	var u *diag.Updates
	if h.c.Chat != nil {
		if j.Recipe.LoRA == 0 {
			names, ws := watched(x.Model.(*gpt.Model))
			u = diag.NewUpdates(x.Opt, names, ws, j.Recipe.Every)
			opt = u
		}
		x.TC.Save = bestEpoch(&recipe.Run{Recipe: x.Recipe, Model: x.Model, Opt: x.Opt}, path+".ckpt", h.c.Chat.TrainBatches)
		debug.FreeOSMemory() // the base and New's first weights, 1 GB at GPT-2's size, as cmd/train returns them
	}
	finish := func() error { return nil }
	if h.wrap != nil {
		if h.c.Chat != nil {
			return result{}, fmt.Errorf("%s: a wrapper of a fine-tune's optimizer", j.Name)
		}
		if opt, finish, err = h.wrap(x, path); err != nil {
			return result{}, err
		}
	}
	cl := &clocked{Passes: g, Optimizer: opt, now: time.Now}
	x.Passes, x.Opt, x.Clock = cl, cl, time.Now
	f, err := os.Create(path + ".log")
	if err != nil {
		return result{}, err
	}
	w := io.Writer(f)
	if h.log != nil {
		w = io.MultiWriter(f, h.log)
	}
	out := cli.NewPrinter(w)
	out.Printf("job %s: the initialization's seed %d, the data's %d\n", j.Name, j.Recipe.Seed, j.Data)
	log := x.TrainAndReport(out, h.c)
	if err := errors.Join(out.Err(), f.Close(), finish()); err != nil {
		return result{}, err
	}
	h.trained++

	last := log[len(log)-1]
	res := result{Job: j, Params: x.Model.NumParams(), Taken: last.Step, Diverged: last.Diverged(),
		Steps: cl.steps.Seconds(), Evals: cl.evals.Seconds(), Evaluated: cl.evaluated, Device: g.Device(), Lost: lost}
	switch all := h.c.Split.Val.Len(); {
	case res.Diverged:
	case h.c.Chat != nil: // the adapter scores val's batches by LossPadded, and the log's last val is all of them
		res.Val = last.Val
	case cl.lastN != all:
		return result{}, fmt.Errorf("%s: the run's last Loss scored %d positions, not all %d of val", j.Name, cl.lastN, all)
	default:
		res.Val = cl.last
	}
	if err := cli.ReplaceFile(path+".csv", func(w io.Writer) error { return trainer.WriteCSV(w, log) }); err != nil {
		return result{}, err
	}
	if u != nil {
		if err := cli.ReplaceFile(path+"-updates.csv", u.WriteCSV); err != nil {
			return result{}, err
		}
	}
	return res, writeJSON(path+".json", res)
}

// writeJSON writes v into path as indented JSON and a newline, replacing the
// file by a rename once written (cli.ReplaceFile), so that a run killed while
// writing keeps the file before.
func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return cli.ReplaceFile(path, func(w io.Writer) error {
		_, err := w.Write(append(b, '\n'))
		return err
	})
}

// fromBase starts x, a fine-tune's run, from its base: GPT-2 read from
// h.data, grown by the chat tokens into x's model (recipe.Run.FromBase), as
// cmd/train -base gpt2 does (D10 of tasks/12-finetune.md). It returns the
// error of reading GPT-2 or of FromBase.
func (h *harness) fromBase(x *recipe.Run) error {
	base, tok, err := gpt2.Load(h.data)
	if err != nil {
		return err
	}
	return x.FromBase(h.c, base, tok)
}

// watched returns the weight matrices of a GPT whose update ratios a
// fine-tune records (step 9 of tasks/12-finetune.md), and their names: C and
// P, then each block's Proj, Out, Fc₁ and Fc₂, "proj.0" … "fc2.11" in GPT-2's
// order. They hold all of GPT-2's weights but its 25 norms' and 48 Linears'
// gains and biases, which are vectors.
func watched(m *gpt.Model) (names []string, ws []*nn.Param) {
	names, ws = []string{"C", "P"}, []*nn.Param{m.Tok.Table, m.Pos.Table}
	for l, b := range m.Blocks {
		for _, w := range []struct {
			name string
			p    *nn.Param
		}{{"proj", b.Attn.Proj.W}, {"out", b.Attn.Out.W}, {"fc1", b.Fc1.W}, {"fc2", b.Fc2.W}} {
			names, ws = append(names, fmt.Sprintf("%s.%d", w.name, l)), append(ws, w.p)
		}
	}
	return names, ws
}

// bestEpoch returns a trainer.Config.Save that keeps the checkpoint of D11
// of tasks/12-finetune.md: at a point at the end of an epoch of n steps,
// step n, 2n, …, whose val is below every earlier epoch's end, it writes
// x's checkpoint into path (recipe.Run.WriteCheckpoint), replacing the
// last; it passes over every other point, and over a val that is NaN. x
// is the run as a checkpoint sees it, its AdamW whose state the file holds,
// not the wrappers that time and watch it in training. It returns the error
// of writing, which stops the run.
func bestEpoch(x *recipe.Run, path string, n int) func(trainer.State) error {
	best := math.Inf(1)
	return func(st trainer.State) error {
		p := st.Log[len(st.Log)-1]
		if p.Step == 0 || p.Step%n != 0 || !(p.Val < best) {
			return nil
		}
		best = p.Val
		err := x.WriteCheckpoint(path, st)
		debug.FreeOSMemory() // the optimizer's state as bytes, 1 GB at GPT-2's size
		return err
	}
}

// must returns the result of j (run), and fails t with run's error.
func (h *harness) must(t *testing.T, j job) result {
	t.Helper()
	res, err := h.run(j)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// TestS27: s27 is phase 8's command of S, whose flags cmd/train takes
// (CLAUDE.md), and a recipe that passes Check.
func TestS27(t *testing.T) {
	r := s27()
	want := "-corpus tinystories -vocab 4096 -context 256 -dropout 0 -beta2 0.95 -wd 0.1 -warmup 330 -accum 4 -steps 3300 -every 250 -eval 524288"
	if got := strings.Join(r.Args(), " "); got != want {
		t.Errorf("s27().Args() = %s, want %s", got, want)
	}
	if err := r.Check(); err != nil {
		t.Error(err)
	}
}

// smallText returns the corpus text of the harness's small jobs: 40,000
// characters drawn from seed 7, the 26 letters and a newline each 1/27 of
// the time.
func smallText() string {
	rng := tensor.NewRNG(7)
	text := make([]byte, 40000)
	for i := range text {
		if c := rng.IntN(27); c < 26 {
			text[i] = byte('a' + c)
		} else {
			text[i] = '\n'
		}
	}
	return string(text)
}

// smallJob is a job of a small GPT on the characters of the corpus in a data
// directory of TestHarness: T = 8, d = 8, two heads and one block, 6 steps of
// 4 windows in 2 micro-batches, a point every 3 steps, and the log's columns
// at eval: all of val at 0, samples of whole chunks above it.
func smallJob(name string, init, data uint64, eval int) job {
	r := recipe.Phase7()
	r.Vocab, r.Context, r.Emb, r.Heads, r.Layers, r.Dropout = 0, 8, 8, 2, 1, 0
	r.Batch, r.Accum, r.Steps, r.Warmup, r.Every, r.Eval, r.Seed = 4, 2, 6, 2, 3, eval, init
	return job{Name: name, Recipe: r, Data: data}
}

// TestHarness: what harness.run does with a job, on the GPU, on small GPTs
// (smallJob) trained on 40,000 random letters and newlines, 40 chunks.
//   - The first run of a job trains it and writes its report, its log and
//     its result, and leaves no .part file.
//   - Its result: every step taken, not diverged, the model's parameters,
//     the steps' and the evaluations' times above 0, the positions scored by
//     the log's three points, and at Eval > 0 by all of val at the end, the
//     speed of 6 steps of 32 ids, and the GPU's name. The report starts with
//     the job's two seeds. At Eval = 0 its Val is the log's last val, to the
//     bit, which is all of val; at Eval > 0 the log's val is a sample's, and
//     Val, which run checks to be a Loss of all of val, is not it.
//   - A second run of the job reads its result back, the same to the bit,
//     and trains nothing.
//   - Another seed of the initialization, and another seed of the data, each
//     give another Val: the data's seed reaches the batches.
//   - A run in float32 counts no lost updates, and one whose weights are
//     stored in bf16 counts them at each point of its log: none at step 0,
//     and after it some of the parameters' numbers moved by the steps since
//     the point before, and at most those lost (optim.BF16).
//   - A run that diverges, at a rate of 10⁹, stops before its sixth step and
//     has no Val; its speed counts the steps it took.
//   - A job of the same name with another recipe is an error, as is a JSON
//     file that does not parse, and neither trains.
func TestHarness(t *testing.T) {
	ctx := gputest.Context(t)
	c, err := recipe.Load(testutil.CorpusDir(t, smallText()), smallJob("", 1, 2, 0).Recipe)
	if err != nil {
		t.Fatal(err)
	}
	h := &harness{ctx: ctx, c: c, dir: t.TempDir()}
	params := gpt.New(gpt.Config{V: c.Tok.Size(), T: 8, D: 8, Heads: 2, L: 1}, tensor.NewRNG(1)).NumParams()

	vals := map[string]float64{} // the Val of each job, by name
	for _, j := range []job{smallJob("all", 1, 2, 0), smallJob("sampled", 1, 2, 100), smallJob("init", 2, 2, 0), smallJob("data", 1, 3, 0)} {
		res := h.must(t, j)
		vals[j.Name] = res.Val
		if h.trained != len(vals) {
			t.Fatalf("%s: %d jobs trained, want %d", j.Name, h.trained, len(vals))
		}
		x := recipe.New(j.Recipe, c)
		evaluated := 3 * (len(x.TC.Sample(x.Train, x.Val)) + len(x.Val))
		if j.Recipe.Eval > 0 {
			evaluated += c.Split.Val.Len()
		}
		if res.Job != j || res.Taken != 6 || res.Diverged || res.Params != params || !(res.Steps > 0) || !(res.Evals > 0) ||
			res.Evaluated != evaluated || res.speed() != 6*32/res.Steps || res.Device == "" {
			t.Errorf("%s: result %+v, want job %+v, 6 steps, not diverged, %d parameters, times above 0, %d positions scored, a device",
				j.Name, res, j, params, evaluated)
		}
		path := filepath.Join(h.dir, j.Name)
		for _, ext := range []string{".log", ".csv", ".json"} {
			if _, err := os.Stat(path + ext); err != nil {
				t.Errorf("%s: %v", j.Name, err)
			}
			if _, err := os.Stat(path + ext + ".part"); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("%s: %s.part is left: %v", j.Name, ext, err)
			}
		}
		seeds := fmt.Sprintf("job %s: the initialization's seed %d, the data's %d\n", j.Name, j.Recipe.Seed, j.Data)
		if b, err := os.ReadFile(path + ".log"); err != nil || !strings.HasPrefix(string(b), seeds) {
			t.Errorf("%s: the report does not start with the job's seeds: %.80q, %v", j.Name, b, err)
		}
		log, err := readLog(path + ".csv")
		if err != nil {
			t.Fatal(err)
		}
		if last := log[len(log)-1]; (last.Val == res.Val) != (j.Recipe.Eval == 0) || len(log) != 3 {
			t.Errorf("%s: %d points, the last val %v and Val %v; want 3, the same at Eval = 0 and not above it", j.Name, len(log), last.Val, res.Val)
		}
		if again := h.must(t, j); !reflect.DeepEqual(again, res) || h.trained != len(vals) {
			t.Errorf("%s: read back %+v, %d jobs trained; want %+v, %d", j.Name, again, h.trained, res, len(vals))
		}
	}
	if vals["init"] == vals["all"] || vals["data"] == vals["all"] {
		t.Errorf("Val %v, at another init %v, at another data seed %v: want each apart from the first", vals["all"], vals["init"], vals["data"])
	}

	if res := h.must(t, smallJob("all", 1, 2, 0)); res.Lost != nil {
		t.Errorf("a run in float32 counted lost updates: %v", res.Lost)
	}
	weights := smallJob("bf16-weights", 1, 2, 0)
	weights.Recipe.Precision = "bf16-weights"
	res := h.must(t, weights)
	vals[weights.Name] = res.Val
	if len(res.Lost) != 3 || res.Lost[0] != (lostPoint{}) {
		t.Fatalf("bf16 weights: lost updates %+v, want a count at each of the 3 points, 0 at step 0", res.Lost)
	}
	for k, p := range res.Lost[1:] {
		if p.Step != 3*(k+1) || !(p.Moved > 0 && p.Moved <= 3*params) || p.Lost > p.Moved {
			t.Errorf("bf16 weights: lost updates %+v at point %d, want step %d, some of 3·%d numbers moved, and at most those lost", p, k+1, 3*(k+1), params)
		}
	}

	blown := smallJob("diverged", 1, 2, 0)
	blown.Recipe.LR = 1e9
	if res := h.must(t, blown); !res.Diverged || res.Taken >= 6 || res.Val != 0 || res.speed() != float64(res.Taken*32)/res.Steps {
		t.Errorf("a run at a rate of 1e9: result %+v, want diverged before step 6 and no Val", res)
	}
	vals[blown.Name] = 0

	other := smallJob("all", 1, 2, 0)
	other.Recipe.Steps = 7
	if _, err := h.run(other); err == nil || !strings.Contains(err.Error(), "remove it") {
		t.Errorf("a job of another recipe under a written name: error %v, want one that says to remove the file", err)
	}
	if err := os.WriteFile(filepath.Join(h.dir, "broken.json"), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	var syntax *json.SyntaxError
	if _, err := h.run(smallJob("broken", 1, 2, 0)); !errors.As(err, &syntax) {
		t.Errorf("a JSON file that does not parse: error %v, want json's syntax error", err)
	}
	if h.trained != len(vals) {
		t.Errorf("%d jobs trained, want %d", h.trained, len(vals))
	}
}

// ticking is passes whose Loss moves the clock by loss and returns the
// number of its positions, and an optimizer whose Step moves it by step;
// nothing else of them is called.
type ticking struct {
	recipe.Passes
	clock      *time.Time
	loss, step time.Duration
}

func (s ticking) Loss(ids []uint16, pos []int) float64 {
	*s.clock = s.clock.Add(s.loss)
	return float64(len(pos))
}

func (s ticking) Step(float32) { *s.clock = s.clock.Add(s.step) }

// TestClocked: clocked's times by a clock that only the test moves. An
// evaluation takes 10 ms, a step of the optimizer 50 ms (ticking), and the
// trainer's work before it, the batch, ZeroGrad, LossGrad and the norm,
// 7 ms. Loss, work, Step, work, Step, Loss of 5 positions, work, Step: the
// evaluations take 20 ms and the steps 3·57 = 171 ms, exactly, each step
// from the end of the call before it. A step timed from the last
// evaluation would make the steps 228 ms, and one timed by its optimizer
// alone 150 ms. The last loss is the last Loss's, of 5 positions, and the
// evaluations scored 3 + 5.
func TestClocked(t *testing.T) {
	clock := time.Date(2026, 11, 21, 0, 0, 0, 0, time.UTC)
	s := ticking{clock: &clock, loss: 10 * time.Millisecond, step: 50 * time.Millisecond}
	c := &clocked{Passes: s, Optimizer: s, now: func() time.Time { return clock }}
	work := func() { clock = clock.Add(7 * time.Millisecond) }
	c.Loss(nil, make([]int, 3))
	work()
	c.Step(1)
	work()
	c.Step(1)
	c.Loss(nil, make([]int, 5))
	work()
	c.Step(1)
	if c.steps != 171*time.Millisecond || c.evals != 20*time.Millisecond {
		t.Errorf("steps %v, evaluations %v; want 171ms, 20ms", c.steps, c.evals)
	}
	if c.last != 5 || c.lastN != 5 || c.evaluated != 8 {
		t.Errorf("last %v of %d positions, %d evaluated; want 5 of 5, 8", c.last, c.lastN, c.evaluated)
	}
}

// modeRun is a run of an experiment that sets modes of S27's run against
// step 8's baseline at the same seeds, paired by seed (steps 10 and 11 of
// tasks/11-modern.md): its mode, "" for the baseline, its seed, its result,
// and its log, read back from its CSV file.
type modeRun struct {
	mode string
	seed uint64
	res  result
	log  []trainer.Point
}

// modeVals returns the val of the baseline, by "", and of each of modes, the
// seed s at index s − 1. It is an error if a run is of a mode not in modes,
// or of a seed outside 1 to archSeeds, if a pair of mode and seed has two
// runs, or if one has none.
func modeVals(runs []modeRun, modes []string) (map[string][]float64, error) {
	vals := map[string][]float64{"": make([]float64, archSeeds)}
	for _, m := range modes {
		vals[m] = make([]float64, archSeeds)
	}
	seen := map[[2]any]bool{}
	for _, r := range runs {
		key := [2]any{r.mode, r.seed}
		if vals[r.mode] == nil || r.seed < 1 || r.seed > archSeeds || seen[key] {
			return nil, fmt.Errorf("a run of %q at seed %d: of another mode, of a seed outside 1 to %d, or twice", r.mode, r.seed, archSeeds)
		}
		seen[key] = true
		vals[r.mode][r.seed-1] = r.res.Val
	}
	if want := (len(modes) + 1) * archSeeds; len(seen) != want {
		return nil, fmt.Errorf("%d runs, want %d", len(seen), want)
	}
	return vals, nil
}

// modeCompare logs each of modes against the baseline, named base, paired
// by seed (derivation 5 of tasks/11-modern.md): dₛ = val_mode(s) −
// val_base(s) by seed, their mean, standard error and 95% interval, and
// D9's verdict (Compare). It returns the comparisons by mode. vals is
// modeVals'.
func modeCompare(t *testing.T, vals map[string][]float64, modes []string, base string) map[string]Paired {
	paired := map[string]Paired{}
	rows := []string{"mode             d by seed (nats)                                  mean     SE      95% interval         verdict"}
	for _, mode := range modes {
		p := Compare(vals[""], vals[mode])
		paired[mode] = p
		var ds []string
		for i, x := range vals[mode] {
			ds = append(ds, fmt.Sprintf("%+.4f", x-vals[""][i]))
		}
		rows = append(rows, fmt.Sprintf("%-15s  %s  %+.4f  %.4f  [%+.4f, %+.4f]  %s",
			mode, strings.Join(ds, " "), p.Mean, p.SE, p.Lo, p.Hi, p.Verdict()))
	}
	t.Logf("each mode against %s, paired by seed, dₛ = val_mode(s) − val_base(s), at %d degrees of freedom (t = %.3f):\n%s",
		base, archSeeds-1, TQuantile(0.975, archSeeds-1), strings.Join(rows, "\n"))
	return paired
}

// modeSeries returns the steps of the runs' logs and a line for the
// baseline and each of modes, each named by name: at each step, the mean of
// its seeds' val there (archMeans). With gap, it returns a line for each of
// modes alone, its mean less the baseline's, the mean of the paired dₛ along
// the run, as archSeries does.
func modeSeries(runs []modeRun, modes []string, name func(string) string, gap bool) ([]float64, []plot.Series, error) {
	var as []archRun
	for _, r := range runs {
		as = append(as, archRun{v: archVariant{name: name(r.mode)}, seed: r.seed, res: r.res, log: r.log})
	}
	steps, means, err := archMeans(as)
	if err != nil {
		return nil, nil, err
	}
	all, base := append([]string{""}, modes...), means[name("")]
	if gap {
		all = modes
	}
	var series []plot.Series
	for _, mode := range all {
		y := append([]float64(nil), means[name(mode)]...)
		if gap {
			for i := range y {
				y[i] -= base[i]
			}
		}
		series = append(series, plot.Series{Name: name(mode), Y: y})
	}
	return steps, series, nil
}
