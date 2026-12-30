package main

import (
	"bytes"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// gpuConfig is smallConfig with its passes on the GPU, without dropout, which
// the GPU does not run (D7 of tasks/10b-gpu.md).
func gpuConfig(dir string) config {
	cfg := smallConfig(dir)
	cfg.recipe.Dropout, cfg.gpu = 0, true
	return cfg
}

// readLog returns the log of the CSV file path, as trainer.WriteCSV wrote it.
func readLog(t *testing.T, path string) []trainer.Point {
	t.Helper()
	log, err := trainer.ReadCSV(bytes.NewReader(readFile(t, path)))
	if err != nil {
		t.Fatal(err)
	}
	return log
}

// apart returns the largest difference of a loss between the points of two
// logs of the same steps: of the minibatch loss, which is NaN at step 0 in
// both, of train and of val.
func apart(t *testing.T, a, b []trainer.Point) float64 {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("logs of %d and %d points", len(a), len(b))
	}
	var d float64
	for k := range a {
		if a[k].Step != b[k].Step {
			t.Fatalf("point %d at steps %d and %d", k, a[k].Step, b[k].Step)
		}
		d = max(d, math.Abs(a[k].Train-b[k].Train), math.Abs(a[k].Val-b[k].Val))
		if k > 0 {
			d = max(d, math.Abs(a[k].Batch-b[k].Batch))
		}
	}
	return d
}

// kept returns a check, to call once the passes of a run on g have run, that
// they took no memory of the device past what onGPU reserved for them (D9 of
// tasks/12b-cuda.md): g holds the bytes it held when kept was called. It
// holds what bounds the larger pass: on the small models of TestRunGPU and
// TestRunChatResume an evaluation's batch, Reserve's own; at GPT-2's shape in
// TestRealChatGPU the fine-tune's padded batches, recipe.Run.LargestPass's.
func kept(t *testing.T, g *gpu.Model) func() {
	held := g.Held()
	return func() {
		t.Helper()
		if now := g.Held(); now != held {
			t.Errorf("the run's passes took %d bytes of the device, past the %d that onGPU reserved", now, held)
		}
	}
}

// TestRunGPU (step 8 of tasks/10b-gpu.md): -gpu trains recipe.New's model with
// its passes on the GPU, on characters and on tokens:
//   - its -csv is trainer.Run's log of the GPU's model over recipe.New's, to
//     the byte;
//   - the report says where the passes ran, after the model's line; its val at
//     S = 1 is the GPU's LossAt of the trained model, its lines of -test are
//     recipe.PrintTest's by the GPU's LossesAt, and its sample is the
//     gpt.Model's, drawn on the CPU with the seed 3 from the weights that the
//     GPU's passes trained;
//   - the same flags give the same report, to the byte (D6);
//   - the run's passes, its -test's among them, take no memory of the device
//     past what onGPU reserved (kept).
//
// It logs how far the CPU's log of the same recipe lies from the GPU's.
func TestRunGPU(t *testing.T) {
	gputest.Context(t)
	dir := testutil.CorpusDir(t, abText)
	tokentest.Files(t, dir, abText, tokensV)
	for _, tt := range []struct {
		name  string
		vocab int
		unit  string
	}{{"characters", 0, "character"}, {"tokens", tokensV, "token"}} {
		t.Run(tt.name, func(t *testing.T) {
			tmp := t.TempDir()
			cfg := gpuConfig(dir)
			cfg.recipe.Vocab, cfg.csv, cfg.test = tt.vocab, filepath.Join(tmp, "gpu.csv"), true
			out := output(t, cfg)

			c, err := recipe.Load(dir, cfg.recipe)
			if err != nil {
				t.Fatal(err)
			}
			x := recipe.New(cfg.recipe, c)
			g, err := onGPU(x)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			check := kept(t, g)
			log := trainer.Run(g, c.IDs, x.Train, x.Val, x.Opt, x.TC)
			var csv bytes.Buffer
			if err := trainer.WriteCSV(&csv, log); err != nil {
				t.Fatal(err)
			}
			if got := readFile(t, cfg.csv); !bytes.Equal(got, csv.Bytes()) {
				t.Errorf("the CSV of -gpu is\n%s\nwant trainer.Run's on the GPU\n%s", got, csv.Bytes())
			}
			val := g.LossAt(c.IDs, c.Split.Val.List(), 1)
			var test strings.Builder
			c.PrintTest(cli.NewPrinter(&test), func(pos []int) []float64 { return g.LossesAt(c.IDs, pos, 1) }, " (S = 1)")
			check()
			start, err := c.Prompt("\n", 1)
			if err != nil {
				t.Fatal(err)
			}
			sample, err := c.Tok.Decode(dataset.Ints(x.Model.Sample(tensor.NewRNG(3), start, 20, nil)))
			if err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{
				fmt.Sprintf(" parameters\npasses on %s, the optimizer and the samples on the CPU\ntraining: ", g.Device()),
				fmt.Sprintf("val   loss %.4f nats = %.3f bits per %s = %.3f bits per byte (S = 1)\n%s\nsample of ",
					val, val/math.Ln2, tt.unit, val*c.BitsPerNat(c.Split.Val.List()), test.String()),
			} {
				if !strings.Contains(out, want) {
					t.Errorf("no %q in\n%s", want, out)
				}
			}
			if want := fmt.Sprintf("\nsample of 20 %ss after %q, seed 3:\n%s\n", tt.unit, "\n", strings.ToValidUTF8(sample, "�")); !strings.HasSuffix(out, want) {
				t.Errorf("the report ends\n%s\nwant\n%s", out, want)
			}
			if again := output(t, cfg); again != out {
				t.Errorf("the same flags give another report on the GPU:\n%s\nand\n%s", out, again)
			}
			cfg.gpu, cfg.csv = false, filepath.Join(tmp, "cpu.csv")
			output(t, cfg)
			t.Logf("the CPU's log and the GPU's lie %.2g apart", apart(t, readLog(t, cfg.csv), log))
		})
	}
}

// TestRunGPUResume (step 8 of tasks/10b-gpu.md): a checkpoint resumes on either
// device, whichever wrote it. The run is TestRunResume's without dropout, 12
// steps in 2 micro-batches with a point every 3, stopped after its point at
// step 6 on one device and resumed by -resume on the same or the other: in
// GPT-2's layout, with -norm rms -act swiglu -pos rope (step 7 of
// tasks/11-modern.md), whose checkpoint carries the options, with
// -precision bf16 and bf16-weights-sr (step 10 there), and with -kv-heads 1
// (step 11 there). The bf16 products
// flip a few operands between the devices (derivation 11 there), so their
// straight runs lie 4.5·10⁻⁶ apart against 10⁻⁷ in float32, still well
// within 10⁻⁴.
//   - On the same device the resumed run's -csv and its last checkpoint are the
//     straight run's, to the byte, on the GPU as on the CPU: its two runs give
//     the same bits (D6).
//   - On the other device the -csv's points up to the checkpoint's are the
//     straight run's of the device that wrote it, to the byte, since they come
//     from the checkpoint. The later ones lie within 10⁻⁴ of the straight run's
//     of the device that resumed: a run that took the checkpoint's weights from
//     the CPU into the GPU's buffers, or the GPU's back, lies within the noise
//     of the two devices, which it logs. One resumed from its initial weights,
//     with the checkpoint's moments and batches, lies 0.016 to 0.019 away
//     (measured once, in GPT-2's layout): the losses fall slowly here, from
//     1.0996 at step 0 to 1.0698 at step 12.
//
// It logs how far the straight runs of the two devices lie apart.
func TestRunGPUResume(t *testing.T) {
	gputest.Context(t)
	dir := testutil.CorpusDir(t, abText)
	for _, layout := range []struct {
		name, norm, act, pos, precision string
		kv                              int
	}{
		{"GPT-2", "", "", "", "", 0}, {"rms swiglu rope", "rms", "swiglu", "rope", "", 0},
		{"bf16", "", "", "", "bf16", 0}, {"bf16-weights-sr", "", "", "", "bf16-weights-sr", 0},
		{"kv-heads 1", "", "", "", "", 1},
	} {
		t.Run(layout.name, func(t *testing.T) {
			resumeOnEither(t, dir, layout.norm, layout.act, layout.pos, layout.precision, layout.kv)
		})
	}
}

// resumeOnEither is TestRunGPUResume in one layout, the recipe's norm, act,
// pos, precision and heads of keys and values.
func resumeOnEither(t *testing.T, dir, norm, act, pos, precision string, kv int) {
	tmp := t.TempDir()
	file := func(name string) string { return filepath.Join(tmp, name) }
	cfg := gpuConfig(dir)
	cfg.recipe.Accum, cfg.recipe.Steps, cfg.recipe.Every = 2, 12, 3
	cfg.recipe.Norm, cfg.recipe.Act, cfg.recipe.Pos, cfg.recipe.Precision, cfg.recipe.KVHeads = norm, act, pos, precision, kv
	devices := []struct {
		name string
		gpu  bool
	}{{"cpu", false}, {"gpu", true}}
	csvs, ckpts := map[bool][]byte{}, map[bool][]byte{}
	for _, d := range devices {
		straight := cfg
		straight.gpu, straight.csv, straight.save = d.gpu, file(d.name+".csv"), file(d.name+".ckpt")
		output(t, straight)
		csvs[d.gpu], ckpts[d.gpu] = readFile(t, straight.csv), readFile(t, straight.save)
	}
	t.Logf("the straight runs of the CPU and of the GPU lie %.2g apart", apart(t, readLog(t, file("cpu.csv")), readLog(t, file("gpu.csv"))))
	for _, from := range devices {
		for _, to := range devices {
			t.Run(from.name+" to "+to.name, func(t *testing.T) {
				name := from.name + "-" + to.name
				resumed := config{data: dir, n: cfg.n, prompt: cfg.prompt, csv: file(name + ".csv"), save: file(name + ".ckpt"), gpu: to.gpu,
					resume: stoppedOn(t, cfg.recipe, dir, 6, file("stopped-"+from.name+".ckpt"), from.gpu)}
				out := output(t, resumed)
				if !strings.Contains(out, "resumed at step 6\n") {
					t.Errorf("no resumption in\n%s", out)
				}
				got := readFile(t, resumed.csv)
				if from == to {
					if !bytes.Equal(got, csvs[to.gpu]) {
						t.Errorf("the log\n%s\nwant the straight run's\n%s", got, csvs[to.gpu])
					}
					if ckpt := readFile(t, resumed.save); !bytes.Equal(ckpt, ckpts[to.gpu]) {
						t.Error("the last checkpoint differs from the straight run's")
					}
					return
				}
				log := readLog(t, resumed.csv)
				if mine := readLog(t, file(from.name+".csv")); apart(t, log[:3], mine[:3]) != 0 {
					t.Errorf("the points up to the checkpoint's: %v, want the writer's straight run's %v", log[:3], mine[:3])
				}
				d := apart(t, log[3:], readLog(t, file(to.name+".csv"))[3:])
				if !(d <= 1e-4) {
					t.Errorf("the points after the checkpoint's lie %g from the straight run's on the device that resumed, want at most 1e-4", d)
				}
				t.Logf("the points after the checkpoint's lie %.2g from the straight run's on the device that resumed", d)
			})
		}
	}
}

// TestRunGPUTooLarge (D9 of tasks/12b-cuda.md): a run whose passes the GPU's
// memory cannot hold is refused before anything is printed, with Reserve's
// error, which names the run's largest pass, a micro-batch of Batch/Accum
// windows of T (recipe.Run.LargestPass): 2²⁶ windows of 8, of a model of
// about a kilobyte a row in training, need about 0.6 TB.
func TestRunGPUTooLarge(t *testing.T) {
	gputest.Context(t)
	cfg := gpuConfig(testutil.CorpusDir(t, abText))
	cfg.recipe.Batch, cfg.recipe.Accum = 1<<27, 2
	var b strings.Builder
	err := run(&b, cfg)
	want := fmt.Sprintf("-gpu: gpu: the passes of %d rows in windows of %d need ", 1<<26*cfg.recipe.Context, cfg.recipe.Context)
	if err == nil || !strings.HasPrefix(err.Error(), want) || !strings.Contains(err.Error(), "free (D9 of tasks/12b-cuda.md)") || b.Len() != 0 {
		t.Errorf("-gpu with a batch of %d windows in %d micro-batches: %v, and printed %q; want an error that begins %q, and nothing printed",
			cfg.recipe.Batch, cfg.recipe.Accum, err, b.String(), want)
	}
	t.Log(err)
}

// TestRunGPUErrors: -gpu is refused before anything is printed: where there
// is no GPU, with its error (D3 of tasks/10b-gpu.md), and on a GPU at a
// dropout above 0, which the GPU does not run, with the error that names D7,
// for a new run and for the checkpoint of a run with dropout.
func TestRunGPUErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	cfg := smallConfig(dir)
	cfg.gpu = true
	dropout := "-gpu: gpu: a dropout of 0.1: the GPU runs without dropout (D7 of tasks/10b-gpu.md)"
	if _, err := gpu.New(); err != nil {
		dropout = "-gpu: " + err.Error()
	}
	resumed := config{data: dir, gpu: true, resume: stoppedAt(t, cfg.recipe, dir, 3, filepath.Join(t.TempDir(), "dropout.ckpt"))}
	for _, c := range []config{cfg, resumed} {
		var b strings.Builder
		if err := run(&b, c); err == nil || err.Error() != dropout || b.Len() != 0 {
			t.Errorf("-gpu with -resume %q: %v, and printed %q; want %q, and nothing printed", c.resume, err, b.String(), dropout)
		}
	}
}

// rowLosses returns the CPU's loss of every row of the windows of T ids that
// end at ends, the terms whose mean LossGrad returns: the windows cut as
// gpt.Model.LossGrad cuts them, through Forward and AppendLosses (gpu's
// helper of that name, which this package cannot import).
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

// first is a model that keeps the windows of its first LossGrad, the ends of
// a run's first batch.
type first struct {
	trainer.Model
	ends []int
}

func (f *first) LossGrad(ids []uint16, batch []int) float64 {
	if f.ends == nil {
		f.ends = slices.Clone(batch)
	}
	return f.Model.LossGrad(ids, batch)
}

// TestPhase7FirstSteps (derivation 9 of tasks/12b-cuda.md): the first ten
// steps of phase 7's run without dropout, go run ./cmd/train -dropout 0, at
// seed 1, on this machine's CPU and on its GPU: recipe.New's run with the
// trainer stopped after step 10, its schedule the run's own of 4,000 steps.
// Both take the same first batch, and the first step's loss on the GPU lies
// within 10·Δ of the CPU's, Δ the floor of its rows' losses on the CPU, from
// the model's weights nudged by an ulp (testutil.Floor), as gpu's
// TestModelTrain has it: a mean of terms each within 10·Δ of the CPU's is
// within 10·Δ of the CPU's mean. The floor of the mean alone is too tight for
// that: the nudges cancel over its 2,048 rows, to 1.1·10⁻⁸ on the M3, where
// the two devices' means lie 3·10⁻⁷ apart, about an ulp of a float32 at 7.
// Steps 2 to 10 are logged beside each other and not judged: each starts from
// weights that the two devices rounded otherwise. The log's columns score 64
// positions each, so that the ten steps take a few seconds. Skipped without
// cmd/tokenize's files of Shakespeare at V = 1,024.
func TestPhase7FirstSteps(t *testing.T) {
	testutil.Experiment(t)
	gputest.Context(t)
	r := recipe.Phase7()
	r.Dropout = 0
	c, err := recipe.Load(testutil.DataDir, r)
	if err != nil {
		t.Skip(err)
	}
	run := func(onDevice bool) (losses []float64, ends []int) {
		x := recipe.New(r, c)
		var m trainer.Model = x.Model
		if onDevice {
			g, err := onGPU(x)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			m = g
		}
		tc := x.TC
		tc.Steps, tc.Every, tc.TrainSample = 10, 10, tc.TrainSample[:64]
		tc.Tick = func(k trainer.Tick) { losses = append(losses, k.Loss) }
		f := &first{Model: m}
		trainer.Run(f, c.IDs, x.Train, x.Val[:64], x.Opt, tc)
		return losses, f.ends
	}
	m := recipe.New(r, c).Model.(*gpt.Model)
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	cpu, ends := run(false)
	_, delta := testutil.Floor(ws, testutil.Nudged(ws, 1), func() []float64 { return rowLosses(m, c.IDs, ends) })
	losses, gpuEnds := run(true)
	if len(cpu) != 10 || len(losses) != 10 || !slices.Equal(ends, gpuEnds) {
		t.Fatalf("%d steps on the CPU and %d on the GPU, the first batches the same: %v; want 10 steps of one batch", len(cpu), len(losses), slices.Equal(ends, gpuEnds))
	}
	if err := math.Abs(losses[0] - cpu[0]); !(err <= testutil.FloorFactor*delta) {
		t.Errorf("step 1's loss: the GPU's %.9f, the CPU's %.9f, past 10·Δ = %.3g", losses[0], cpu[0], testutil.FloorFactor*delta)
	}
	t.Logf("step 1: Δ = %.3g, the losses %.3f of 10·Δ apart", delta, math.Abs(losses[0]-cpu[0])/(testutil.FloorFactor*delta))
	for s := range losses {
		t.Logf("step %2d: the CPU's loss %.7f, the GPU's %.7f, %.2g apart", s+1, cpu[s], losses[s], losses[s]-cpu[s])
	}
}
