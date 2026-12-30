package gpu

import (
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/gpt"
	"tolk/internal/scaling"
	"tolk/internal/testutil"
)

// The measurement of step 1 of tasks/12-finetune.md (D1, derivation 4): a
// training step of GPT-2's shape on the GPU, which nobody had timed, and the
// memory it keeps, from which D7 sets a fine-tune's budget of padded ids a
// step.

// gpt2At is GPT-2's shape (124M) with windows of t: V = 50,257, d = 768, 12
// heads and 12 blocks, its head tied. Its P holds t rows, not 1,024, so that
// LossGrad takes windows of t, as the masked pass of step 5 will at T =
// 1,024: the step is that pass's but for P's 1,024 − t rows, under 0.5% of
// the parameters, which a step's time and memory hardly see.
func gpt2At(t int) gpt.Config { return gpt.Config{V: 50257, T: t, D: 768, Heads: 12, L: 12} }

// gpt2StepTs and gpt2StepIDs are step 1's grid: windows of t, and B·t padded
// ids a step, B = B·t / t windows.
var (
	gpt2StepTs  = []int{256, 512, 1024}
	gpt2StepIDs = []int{1024, 2048, 4096}
)

// gpt2StepLimit is the most memory that TestGPT2Step lets a shape take by
// its prediction (gpt2StepBytes): a step past the memory swaps the 16 GB that
// the CPU and the GPU share rather than failing. The prediction leaves out
// the process's other 2 to 3 GB, so a shape at the limit would take about
// 14 GB, still short of the 16.
const gpt2StepLimit = 11e9

// gpt2StepBytes is derivation 4's memory of a training step of c at b
// windows, counted exactly, on each side: AdamW's two moments on the CPU,
// 2·N float32s, and in the device's buffers the weights and the gradients,
// 2·N more, and the arena of a training pass of b·T rows, all of them
// through the head, as layout lays it out. Layout reads the shape alone, so a
// Model with no buffers measures it. It leaves out what the process holds
// beside them: the runtime, Metal's pipelines, and the CPU's first copy of
// the weights, which NewModel leaves to the collector.
func gpt2StepBytes(c gpt.Config, b int) (cpu, gpu, arena int64) {
	m := &gpt.Model{Config: c}
	n := b * c.T
	_, floats := (&Model{m: m}).layout(nil, n, c.T, n, true)
	state := 4 * 2 * int64(m.NumParams())
	return state, state + 4*int64(floats), 4 * int64(floats)
}

// gpt2StepChild names the environment variable that makes TestGPT2Step the
// child process of one shape, "t,b", which takes its steps and prints them;
// "t,b,padded" takes a fine-tune's steps (paddedStepper).
const gpt2StepChild = "LLM_GPT2_STEP"

// gpt2StepRun is what a child reports of its shape: the mean of each part of
// a step (measure), the process's peak resident size, and the bytes of the
// device's buffers after the steps.
type gpt2StepRun struct {
	t, b        int
	p           stepParts
	peak, alloc int64
}

// memory is the run's memory: the process's peak and the device's buffers,
// which the peak does not hold (TestGPT2Step).
func (r gpt2StepRun) memory() int64 { return r.peak + r.alloc }

// gpt2StepLine is the format of the line a child prints: t, b, the steps and
// the parts in nanoseconds, then the peak and the device's buffers in bytes.
const gpt2StepLine = "gpt2-step %d %d %d %d %d %d %d %d %d %d %d\n"

// line is the line of gpt2StepLine that a child prints of its run r, which
// parseGPT2Step reads back. It carries the parts that the report reads, not
// LossGrad's own parts.
func (r gpt2StepRun) line() string {
	return fmt.Sprintf(gpt2StepLine, r.t, r.b, r.p.steps, r.p.step, r.p.zero, r.p.lossGrad, r.p.gpu, r.p.clip, r.p.adam, r.peak, r.alloc)
}

// parseGPT2Step returns the run of the first line of out in gpt2StepLine's
// format, a child's output among the test binary's own lines, and false if
// no line has that format.
func parseGPT2Step(out string) (gpt2StepRun, bool) {
	for l := range strings.Lines(out) {
		var r gpt2StepRun
		p := &r.p
		if n, _ := fmt.Sscanf(l, gpt2StepLine, &r.t, &r.b, &p.steps, &p.step, &p.zero, &p.lossGrad, &p.gpu, &p.clip, &p.adam, &r.peak, &r.alloc); n == 11 {
			return r, true
		}
	}
	return gpt2StepRun{}, false
}

// TestGPT2StepLine: a child's line reads back as the run it printed, among
// the lines that the test binary prints around it; the parts it does not
// carry read back as zero, and output without such a line reads as none.
func TestGPT2StepLine(t *testing.T) {
	want := gpt2StepRun{t: 512, b: 4, peak: 3_010_000_000, alloc: 3_690_000_000, p: stepParts{
		steps: 9, step: 1126560000, zero: 31000, lossGrad: 926590000, gpu: 924980000, clip: 136720000, adam: 58250000,
	}}
	sent := want
	sent.p.before, sent.p.record, sent.p.end, sent.p.sum = 1, 2, 3, 4
	for _, tt := range []struct {
		name, out string
		ok        bool
	}{
		{"alone", sent.line(), true},
		{"among the binary's lines", "=== RUN   TestGPT2Step\n" + sent.line() + "PASS\n", true},
		{"no line", "=== RUN   TestGPT2Step\n--- FAIL: TestGPT2Step\n", false},
		{"a line cut short", "gpt2-step 512 4 9 1126560000\n", false},
	} {
		got, ok := parseGPT2Step(tt.out)
		if ok != tt.ok || ok && got != want {
			t.Errorf("%s: parseGPT2Step = %+v, %v; want %+v, %v", tt.name, got, ok, want, tt.ok)
		}
	}
}

// TestGPT2Step is step 1's measurement of D1 of tasks/12-finetune.md: a
// training step of GPT-2's shape (gpt2At), seeded 1, on the GPU, as
// TestStepCost takes one (measure: ZeroGrad, LossGrad, the norm clipped,
// AdamW on the CPU), at windows of t = 256, 512 and 1,024 and B·t = 1,024,
// 2,048 and 4,096 padded ids a step. Each shape runs in a process of its own,
// since the peak resident size is the process's and never comes down
// (testutil.MaxRSS): the test runs its own binary once a shape, which takes
// a step that grows the buffers and then steps for at least 10 s, and prints
// its parts, its peak, and the device's buffers (device.Allocated). It
// is a test and not a Go benchmark for that reason: a benchmark's loop runs
// in one process.
//
// The device's buffers are Go's memory (metal.NewBuffer), but macOS counts
// them apart: Metal wires their pages for the GPU, and a wired page is in
// neither the process's resident size nor its footprint. Step 1 saw it at
// t = 1,024 and B = 2: the resident size and the footprint 2.9–3.0 GB, the
// live heap 5.34 GB, and the machine's wired pages 4.39 GB more during the
// steps than before them, the device's 4.35 GB. A run's memory is therefore
// the peak and the device's buffers together, and the arena only grows, so
// the buffers after the steps are their largest.
//
// A shape whose memory gpt2StepBytes puts past gpt2StepLimit is not run. For
// each shape the test logs the step's time, its ids a second and FLOPS by
// derivation 4's count (3·scaling.Forward an id), LossGrad's time and the
// GPU's within it, AdamW's and the clipped norm's; the peak, the device's
// buffers against their prediction, the arena among them, and the memory
// against the prediction of both sides. For each t it fits lines against B·t
// (scaling.Line) through the memory and through the device's buffers, whose
// slopes are the cost of a padded id, and reads from them the B·t at which
// the memory would reach gpt2StepLimit and the buffers the device's
// recommended working set, budgets no step is run at. Last, AdamW's time a
// parameter, against phase 10b's 1.75 ns. Run alone on the machine; about
// 2.5 minutes, and 10.7 GB at its largest shape:
//
//	LLM_LONG=1 go test -v -run 'TestGPT2Step$' ./internal/gpu
func TestGPT2Step(t *testing.T) {
	if shape := os.Getenv(gpt2StepChild); shape != "" {
		gpt2StepOf(t, shape)
		return
	}
	testutil.LongExperiment(t)
	ctx := testContext(t) // skips without a GPU, before any child runs
	var runs []gpt2StepRun
	for _, tt := range gpt2StepTs {
		for _, ids := range gpt2StepIDs {
			b := ids / tt
			cpu, gpu, _ := gpt2StepBytes(gpt2At(tt), b)
			if float64(cpu+gpu) > gpt2StepLimit {
				t.Logf("t = %d, B = %d: not run, its memory by derivation 4 is %.2f GB, past %.0f GB", tt, b, float64(cpu+gpu)/1e9, gpt2StepLimit/1e9)
				continue
			}
			runs = append(runs, gpt2StepSpawn(t, tt, b, false))
		}
	}
	gpt2StepReport(t, runs, ctx.dev.MaxWorkingSet())
}

// gpt2StepSpawn runs the child of the shape t, b, a fine-tune's step if
// padded, and returns what it printed.
func gpt2StepSpawn(t *testing.T, tt, b int, padded bool) gpt2StepRun {
	shape := fmt.Sprintf("%d,%d", tt, b)
	if padded {
		shape += ",padded"
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestGPT2Step$")
	cmd.Env = append(os.Environ(), gpt2StepChild+"="+shape)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("t = %d, B = %d: %v\n%s", tt, b, err, out)
	}
	r, ok := parseGPT2Step(string(out))
	if !ok || r.t != tt || r.b != b {
		t.Fatalf("t = %d, B = %d: the child printed no line of its step:\n%s", tt, b, out)
	}
	return r
}

// gpt2StepOf is the child of TestGPT2Step: the steps of the shape "t,b" on
// the GPU, or with ",padded" a fine-tune's (paddedStepper), for at least
// 10 s after the first, and the line of gpt2StepLine.
func gpt2StepOf(t *testing.T, shape string) {
	var tt, b int
	dims, padded := strings.CutSuffix(shape, ",padded")
	if n, err := fmt.Sscanf(dims, "%d,%d", &tt, &b); n != 2 || err != nil {
		t.Fatalf("%s=%q, want t,b or t,b,padded", gpt2StepChild, shape)
	}
	ctx := testContext(t)
	var st stepper
	if padded {
		st = paddedStepper(t, ctx, tt, b)
	} else {
		st = newStepper(t, ctx, gpt2At(tt), b, true)
	}
	p := measure(st, 10*time.Second)
	fmt.Print(gpt2StepRun{t: tt, b: b, p: p, peak: testutil.MaxRSS(t), alloc: int64(ctx.dev.Allocated())}.line())
}

// gpt2StepReport logs TestGPT2Step's table, the lines through its memory,
// and AdamW's time a parameter, against the device's recommended working set
// ws.
func gpt2StepReport(t *testing.T, runs []gpt2StepRun, ws int) {
	gb := func(x int64) string { return fmt.Sprintf("%.2f", float64(x)/1e9) }
	var log strings.Builder
	fmt.Fprintf(&log, "%5s %3s %5s %5s %8s %6s %6s %9s %7s %6s %6s | %6s %6s %6s %6s | %6s %6s\n",
		"t", "B", "B·t", "steps", "step ms", "ids/s", "TFLOPS", "LossGrad", "GPU ms", "AdamW", "clip",
		"peak", "device", "pred.", "arena", "memory", "pred.")
	var perParam float64 // the sum of AdamW's ns a parameter over the runs
	byT := map[int][]gpt2StepRun{}
	for _, r := range runs {
		c := gpt2At(r.t)
		cpu, gpu, arena := gpt2StepBytes(c, r.b)
		rate := float64(r.b*r.t) / r.p.step.Seconds()
		fmt.Fprintf(&log, "%5d %3d %5d %5d %8s %6.0f %6.2f %9s %7s %6s %6s | %6s %6s %6s %6s | %6s %6s\n",
			r.t, r.b, r.b*r.t, r.p.steps, ms(r.p.step), rate, rate*3*float64(scaling.Forward(c))/1e12,
			ms(r.p.lossGrad), ms(r.p.gpu), ms(r.p.adam), ms(r.p.clip),
			gb(r.peak), gb(r.alloc), gb(gpu), gb(arena), gb(r.memory()), gb(cpu+gpu))
		n := gpt.Model{Config: c}
		perParam += float64(r.p.adam.Nanoseconds()) / float64(n.NumParams())
		byT[r.t] = append(byT[r.t], r)
	}
	fmt.Fprintf(&log, "(times in ms, a step's mean; memory in GB: the process's peak, the device's buffers against derivation 4's,\n"+
		" the arena among them, and the run's memory, the peak and the buffers, against derivation 4's of both sides)\n")
	for _, tt := range gpt2StepTs {
		rs := byT[tt]
		if len(rs) < 2 {
			continue
		}
		var x, mem, dev []float64
		for _, r := range rs {
			x = append(x, float64(r.b*r.t))
			mem, dev = append(mem, float64(r.memory())), append(dev, float64(r.alloc))
		}
		slope, at0 := scaling.Line(x, mem)
		dslope, dat0 := scaling.Line(x, dev)
		_, _, arena := gpt2StepBytes(gpt2At(tt), 1)
		fmt.Fprintf(&log, "t = %4d: memory = %.2f GB + %.3f MB a padded id, %.0f GB at B·t = %.0f; buffers = %.2f GB + %.3f MB an id (the arena's %.3f), %.2f GB at B·t = %.0f\n",
			tt, at0/1e9, slope/1e6, gpt2StepLimit/1e9, (gpt2StepLimit-at0)/slope,
			dat0/1e9, dslope/1e6, float64(arena)/float64(tt)/1e6, float64(ws)/1e9, (float64(ws)-dat0)/dslope)
	}
	if len(runs) > 0 {
		n := gpt.Model{Config: gpt2At(1024)}
		mean := perParam / float64(len(runs))
		fmt.Fprintf(&log, "AdamW on the CPU: %.2f ns a parameter, the mean of the runs (phase 10b: 1.75), %.0f ms a step at GPT-2's N = %d",
			mean, mean*float64(n.NumParams())/1e6, n.NumParams())
	}
	t.Log("\n" + log.String())
}

// paddedPass is the GPU's model as a trainer.Model whose LossGrad is
// LossGradPadded of one batch, whatever it is given: a fine-tune's pass, which
// a stepper and measure then take as they take LossGrad's.
type paddedPass struct {
	*Model
	p gpt.Padded
}

func (s paddedPass) LossGrad([]uint16, []int) float64 { return s.LossGradPadded(s.p) }

// paddedStepper is a fine-tune's step at GPT-2's shape (step 6 of
// tasks/12-finetune.md): the stepper of gpt2At(1,024), the fine-tune's
// T, whose pass is LossGradPadded of b windows of t ids, every third row of
// weight 0 (conversations).
func paddedStepper(tb testing.TB, ctx *Context, t, b int) stepper {
	s := newStepper(tb, ctx, gpt2At(1024), b, true)
	p, _ := conversations(2, s.g.m.Config.V, t, slices.Repeat([]int{t}, b))
	s.m = paddedPass{s.g, p}
	return s
}

// TestGPT2PaddedStep is step 6's measurement of tasks/12-finetune.md: a
// fine-tune's step at GPT-2's shape against step 1's, at its budget of 4,096
// padded ids and windows of t = 256, 512 and 1,024. Each shape takes
// TestGPT2Step's step, LossGrad at T = t, and a fine-tune's, LossGradPadded
// of B windows of t at T = 1,024 (paddedStepper), each in a process of its
// own, one after the other. The masked pass adds to LossGrad's only the
// coefficients' n divisions and the weighted sum, on the CPU, and P's
// 1,024 − t rows more for AdamW and the clipped norm, so the prediction is
// the same time within the runs' noise. It logs each step's time and ids a
// second, LossGrad's and the GPU's within it, their ratio, and each run's
// memory, the process's peak and the device's buffers, apart: their sum is
// the M3's memory, and on a card the second is the card's (step 8 of
// tasks/12b-cuda.md). Run alone on the machine;
// about 1 min 45 s, and 10.7 GB at its largest shape:
//
//	LLM_LONG=1 go test -v -run 'TestGPT2PaddedStep$' ./internal/gpu
func TestGPT2PaddedStep(t *testing.T) {
	testutil.LongExperiment(t)
	testContext(t) // skips without a GPU, before any child runs
	var log strings.Builder
	fmt.Fprintf(&log, "%5s %3s | %8s %6s %8s %7s %10s | %8s %6s %8s %7s %10s | %6s\n",
		"t", "B", "step", "ids/s", "LossGrad", "GPU", "host+dev", "step", "ids/s", "padded", "GPU", "host+dev", "ratio")
	for _, tt := range gpt2StepTs {
		b := 4096 / tt
		plain, padded := gpt2StepSpawn(t, tt, b, false), gpt2StepSpawn(t, tt, b, true)
		rate := func(r gpt2StepRun) float64 { return float64(r.b*r.t) / r.p.step.Seconds() }
		gb := func(r gpt2StepRun) string { return fmt.Sprintf("%.2f+%.2f", float64(r.peak)/1e9, float64(r.alloc)/1e9) }
		fmt.Fprintf(&log, "%5d %3d | %8s %6.0f %8s %7s %10s | %8s %6.0f %8s %7s %10s | %6.3f\n", tt, b,
			ms(plain.p.step), rate(plain), ms(plain.p.lossGrad), ms(plain.p.gpu), gb(plain),
			ms(padded.p.step), rate(padded), ms(padded.p.lossGrad), ms(padded.p.gpu), gb(padded),
			padded.p.step.Seconds()/plain.p.step.Seconds())
	}
	fmt.Fprintf(&log, "(a step's mean in ms: TestGPT2Step's at T = t, then the fine-tune's at T = 1,024, LossGrad's or LossGradPadded's\n"+
		" part and the GPU's within it; memory in GB, the process's peak + the device's buffers; ratio, the fine-tune's step over step 1's)")
	t.Log("\n" + log.String())
}
