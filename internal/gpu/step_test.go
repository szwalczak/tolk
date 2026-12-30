package gpu

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/scaling"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The experiments of step 8 of tasks/10b-gpu.md (derivation 11): a whole
// training step on the GPU beside the CPU's, and where a GPU step's time
// goes. Their numbers are run alone on the machine:
//
//	go test -run '^$' -bench Step -benchtime 10x ./internal/gpu
//	go test -v -run TestStepCost ./internal/gpu

// stepShapes are the models of phase 8's table of whole steps (the phase
// review of tasks/08-tinystories.md), each at its micro-batch and without
// dropout: phase 7's main model at 32 windows of 64, and S, the deeper M and
// the wider M at 8 windows of 256. gpt's BenchmarkStep times the first and
// the deeper M on the CPU; D14's bar is set on the wider M. The last two are
// S and the wider M with phase 11's three options (step 7 of
// tasks/11-modern.md).
var stepShapes = []struct {
	name string
	c    gpt.Config
	b    int // windows per step
}{
	{"phase7", gpt.Config{V: 1024, T: 64, D: 128, Heads: 4, L: 4}, 32},
	{"S", gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}, 8},
	{"M-deeper", gpt.Config{V: 4096, T: 256, D: 192, Heads: 6, L: 6}, 8},
	{"M-wider", gpt.Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}, 8},
	{"S-rms-swiglu-rope", allThree(gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}), 8},
	{"M-wider-rms-swiglu-rope", allThree(gpt.Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}), 8},
}

// stepper is a whole training step of gpt.New's model of a shape, seeded 1,
// on b windows of a random text, on the CPU or on the GPU, as trainer.Run
// takes a step and gpt's BenchmarkStep times it: ZeroGrad, LossGrad, the
// global norm clipped at 2, and a step of AdamW at phase 7's recipe
// (η = 3·10⁻³, λ = 0.01). At micro = k > 1 it is a step of k micro-batches
// of b/k windows, trainer.Run's own at Accum = k (trainer.Accumulate): k
// LossGrads, then the summed gradient divided by k. Every step takes the
// same batch, and costs what any other does.
type stepper struct {
	m      trainer.Model // the gpt.Model, or g
	g      *Model        // the GPU's model over the gpt.Model; nil on the CPU
	ids    []uint16
	ends   []int
	micro  int // the micro-batches of a step, which divide b; 0 and 1 are the batch whole
	params []*nn.Param
	opt    optim.Optimizer
}

// newStepper returns the step of the shape c at b windows, on the GPU of ctx
// if gpu, whose model tb's end releases. A stepper times its steps, so on the
// GPU D9's check is off until then (unchecked).
func newStepper(tb testing.TB, ctx *Context, c gpt.Config, b int, gpu bool) stepper {
	m := gpt.New(c, tensor.NewRNG(1))
	s := stepper{m: m, params: m.Params(), opt: optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01)}
	s.ids, s.ends = ends(2, c, b)
	if gpu {
		g, err := NewModel(ctx, m)
		if err != nil {
			tb.Fatal(err)
		}
		tb.Cleanup(g.Release)
		unchecked(tb)
		s.m, s.g = g, g
	}
	return s
}

// step takes one step.
func (s stepper) step() {
	s.m.ZeroGrad()
	trainer.Accumulate(s.m, s.ids, s.ends, s.micro, s.params)
	optim.ClipGradNorm(s.params, 2)
	s.opt.Step(3e-3)
}

// deviceKey names where a step runs.
func deviceKey(gpu bool) string {
	if gpu {
		return "gpu"
	}
	return "cpu"
}

// BenchmarkStep times a whole training step of each model of stepShapes on
// the CPU and on the GPU (stepper), and reports its tokens per second, B·T
// over the time of a step, as gpt's BenchmarkStep does: phase 8's table
// again, beside the GPU's, and D14's bar of 25,350 tokens a second at the
// wider M; and S and the wider M with RMSNorm, SwiGLU and RoPE against
// GPT-2's layout (step 7 of tasks/11-modern.md). The first step, which grows
// the buffers, runs before the loop. A step of M on the CPU takes a quarter
// of a second, so -benchtime 10x gives a steadier number than the default.
func BenchmarkStep(b *testing.B) {
	ctx := testContext(b)
	for _, s := range stepShapes {
		for _, gpu := range []bool{false, true} {
			b.Run(s.name+"/"+deviceKey(gpu), func(b *testing.B) {
				st := newStepper(b, ctx, s.c, s.b, gpu)
				st.step()
				b.ReportAllocs()
				for b.Loop() {
					st.step()
				}
				b.ReportMetric(float64(b.N*s.b*s.c.T)/b.Elapsed().Seconds(), "tokens/s")
			})
		}
	}
}

// BenchmarkRunStep times a run's step of each model of phase 11's family
// (scaling.Family) on the GPU, k = 2 to 8 (step 1 of tasks/11-modern.md):
// 32 windows of 256 in 4 micro-batches of 8, as phase 8's recipe takes a
// step (stepper at micro = 4). It reports tokens a second, 8,192 over a
// step's time, from which that plan's Results take the family's FLOPS and
// the time of each budget of D10. k = 4 is S's step, which ran at 97,486
// tokens a second through phase 10b's run (step 9 of tasks/10b-gpu.md):
//
//	go test -run '^$' -bench RunStep -benchtime 10x ./internal/gpu
func BenchmarkRunStep(b *testing.B) {
	const windows = 32 // a step's
	ctx := testContext(b)
	for k := 2; k <= 8; k++ {
		c := scaling.Family(k)
		b.Run(fmt.Sprintf("k=%d", k), func(b *testing.B) {
			st := newStepper(b, ctx, c, windows, true)
			st.micro = 4
			st.step() // which grows the buffers, outside the time
			for b.Loop() {
				st.step()
			}
			b.ReportMetric(float64(b.N*windows*c.T)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}

// parts is a model that keeps the number of windows of each LossGrad.
type parts struct {
	trainer.Model
	windows *[]int
}

func (p parts) LossGrad(ids []uint16, ends []int) float64 {
	*p.windows = append(*p.windows, len(ends))
	return p.Model.LossGrad(ids, ends)
}

// TestStepperMicro: a stepper of 32 windows, on the CPU, takes its step in
// one LossGrad of 32 at micro = 0 and 1, and in four of 8 at micro = 4, the
// step that BenchmarkRunStep times.
func TestStepperMicro(t *testing.T) {
	for _, tt := range []struct {
		micro int
		want  []int
	}{{0, []int{32}}, {1, []int{32}}, {4, []int{8, 8, 8, 8}}} {
		st := newStepper(t, nil, gpt.Config{V: 16, T: 32, D: 8, Heads: 2, L: 1}, 32, false)
		var got []int
		st.m, st.micro = parts{st.m, &got}, tt.micro
		st.step()
		if !slices.Equal(got, tt.want) {
			t.Errorf("micro = %d: LossGrads of %v windows, want %v", tt.micro, got, tt.want)
		}
	}
}

// kindOf is the kind of kernel of a dispatch of the pipeline name over the
// threadgroups groups, as TestStepCost times them: each kernel by its
// pipeline, and the products in two kinds, attention's, which run by window
// and head through the two batch indices (D10), and the others, the
// Linears' and the head's, which run whole. A pass of one window and one
// head would count attention's products among the others. A product's
// pipeline is the tiled kernel's, matmul_ and the device's tile: a pass never
// runs the plain one.
func kindOf(name string, groups [3]int) string {
	switch {
	case !strings.HasPrefix(name, "matmul_"):
		return name
	case groups[2] > 1:
		return "products of attention"
	}
	return "products of the Linears and the head"
}

// stepParts is the mean time of each part of a step on the GPU, over the
// steps that TestStepCost took.
type stepParts struct {
	steps                         int
	step, zero, clip, adam, sum   time.Duration // the whole, ZeroGrad, the norm clipped, AdamW, and their sum with LossGrad's
	lossGrad, before, record, end time.Duration // LossGrad's wall time: before its batch, recording it, and End
	gpu                           time.Duration // the GPU's time within End
}

// measure takes one step of s, which grows the buffers, then steps for at
// least d and two steps, each of one micro-batch whatever s.micro is, timing
// each part of every step by the CPU's clock and its pass by the GPU's
// (Model.last), and returns their means.
func measure(s stepper, d time.Duration) stepParts {
	s.step()
	var p stepParts
	start := time.Now()
	for p.steps < 2 || time.Since(start) < d {
		t0 := time.Now()
		s.m.ZeroGrad()
		t1 := time.Now()
		s.m.LossGrad(s.ids, s.ends)
		t2 := time.Now()
		optim.ClipGradNorm(s.params, 2)
		t3 := time.Now()
		s.opt.Step(3e-3)
		t4 := time.Now()
		p.step += t4.Sub(t0)
		p.zero += t1.Sub(t0)
		p.lossGrad += t2.Sub(t1)
		p.clip += t3.Sub(t2)
		p.adam += t4.Sub(t3)
		p.record += s.g.last.record
		p.end += s.g.last.end
		p.gpu += s.g.last.gpu
		p.steps++
	}
	n := time.Duration(p.steps)
	for _, x := range []*time.Duration{&p.step, &p.zero, &p.lossGrad, &p.clip, &p.adam, &p.record, &p.end, &p.gpu} {
		*x /= n
	}
	p.before = p.lossGrad - p.record - p.end
	p.sum = p.zero + p.lossGrad + p.clip + p.adam
	return p
}

// kindCounts returns how many dispatches of each kind (kindOf) g's training
// pass of the windows that end at ends records, from one such pass, whose
// gradients it adds.
func kindCounts(g *Model, ids []uint16, ends []int) map[string]int {
	counts := map[string]int{}
	g.only = func(name string, groups [3]int) bool {
		counts[kindOf(name, groups)]++
		return true
	}
	defer func() { g.only = nil }()
	g.LossGrad(ids, ends)
	return counts
}

// kindTimes returns the GPU's time of each kind of kernel of g's training
// pass of the windows that end at ends, timed alone (kindOf): the pass with
// that kind's dispatches alone, the best of 5, by the GPU's clock, less the
// copies'. It also returns how many dispatches of each kind a pass has
// (kindCounts); the copies' time, a pass cut to no kernel, the best of 5,
// which on a card is derivation 6's weights up and gradients down and on
// shared memory next to nothing; and the GPU's time of the whole pass, the
// best of 5. Every cut pass copies what the whole does, so each kind's time
// is its pass's less the copies', at least 0, and the kinds and the copies
// add up to the whole once. The passes after the first read what the passes
// before left in the model's buffers: a kernel's time does not depend on its
// numbers.
func kindTimes(g *Model, ids []uint16, ends []int) (times map[string]time.Duration, counts map[string]int, copies, whole time.Duration) {
	counts = kindCounts(g, ids, ends)
	best := func() time.Duration {
		b := time.Duration(math.MaxInt64)
		for range 5 {
			g.LossGrad(ids, ends)
			b = min(b, g.last.gpu)
		}
		return b
	}
	whole = best()
	g.only = func(string, [3]int) bool { return false }
	copies = best()
	times = map[string]time.Duration{}
	for kind := range counts {
		g.only = func(name string, groups [3]int) bool { return kindOf(name, groups) == kind }
		times[kind] = max(best()-copies, 0)
	}
	g.only = nil
	return times, counts, copies, whole
}

// TestPassKinds: what TestStepCost reads of a pass, on a small model of L = 2
// blocks at 3 windows and 4 heads, in GPT-2's layout and with phase 11's
// three options (step 7 of tasks/11-modern.md).
//   - In GPT-2's layout a training pass records 34·L + 10 dispatches, which
//     kindOf sorts as step 8's Results count them: each block's 12 products
//     of its Linears, 6 of attention, 4 bias adds, 4 residual adds, 2
//     LayerNorms and their backward passes, and a softmax, a GELU and their
//     backward passes; and once the head's 3 products, LN_f and its backward
//     pass, the column sums, the cross-entropy, the 2 scatters and the
//     embedding.
//   - With the three options it records 36·L + 9: RMSNorms in the place of
//     the LayerNorms, SwiGLU in the place of GELU, two turns a block, Q and
//     K's and dQ and dK's, the gather of C's rows in the place of the
//     embedding, and one scatter, with no P.
//   - The pass keeps its times: recording > 0, and 0 < the GPU's ≤ End's on
//     Metal, which commits the batch in End, or the whole pass's on a card,
//     whose launches start as they are recorded; give or take a step of the
//     wall clock, which on Windows moves by ticks. Recording this pass takes
//     about a millisecond, past a tick of the T4's machine.
//   - Only cuts the model's pass: cut to the products of the Linears and the
//     head, from zeroed gradients, it gives every matrix a gradient but P,
//     whose gradient is a scatter's, and every vector none, since their
//     gradients are column sums; cut to nothing, it leaves every gradient 0.
//
// It also holds Device's name.
func TestPassKinds(t *testing.T) {
	ctx := testContext(t)
	c := gpt.Config{V: 37, T: 16, D: 32, Heads: 4, L: 2}
	all, l := allThree(c), c.L
	for _, tt := range []struct {
		c    gpt.Config
		want map[string]int
	}{
		{c, map[string]int{
			"products of the Linears and the head": 12*l + 3, "products of attention": 6 * l,
			"add_bias": 4 * l, "add": 4 * l, "softmax": l, "softmax_backward": l, "gelu": l, "gelu_backward": l,
			"layernorm": 2*l + 1, "layernorm_backward": 2*l + 1, "col_sums": 1, "cross_entropy": 1, "scatter_add": 2, "embed": 1,
		}},
		{all, map[string]int{
			"products of the Linears and the head": 12*l + 3, "products of attention": 6 * l,
			"add_bias": 4 * l, "add": 4 * l, "softmax": l, "softmax_backward": l, "swiglu": l, "swiglu_backward": l,
			"rmsnorm": 2*l + 1, "rmsnorm_backward": 2*l + 1, "rotary": 2 * l,
			"col_sums": 1, "cross_entropy": 1, "scatter_add": 1, "gather": 1,
		}},
	} {
		t.Run(shapeName(tt.c, 3, tt.c.T), func(t *testing.T) {
			m, g := newModel(t, ctx, tt.c)
			ids, ends := ends(2, tt.c, 3)
			if got := kindCounts(g, ids, ends); !maps.Equal(got, tt.want) {
				t.Errorf("a pass's dispatches by kind: %v, want %v", got, tt.want)
			}
			p, within := g.last, g.last.end
			if onCard(ctx) {
				within += p.record
			}
			if step := testutil.ClockStep(); !(p.gpu > 0 && p.gpu <= within+step && p.record > 0) {
				t.Errorf("the pass's times %+v, want 0 < gpu ≤ %v + a step of the clock, %v, and record > 0", p, within, step)
			}
			for _, kind := range []string{"products of the Linears and the head", "none"} {
				g.ZeroGrad()
				g.only = func(name string, groups [3]int) bool { return kindOf(name, groups) == kind }
				g.LossGrad(ids, ends)
				g.only = nil
				for i, p := range m.Params() {
					got := slices.ContainsFunc(p.Grad.Data, func(x float32) bool { return x != 0 })
					want := kind != "none" && len(p.W.Shape) == 2 && (m.Pos == nil || p != m.Pos.Table)
					if got != want {
						t.Errorf("cut to %s: parameter %d (shape %v) has a gradient: %v, want %v", kind, i, p.W.Shape, got, want)
					}
				}
			}
			if want := ctx.Device() + "'s GPU"; g.Device() != want {
				t.Errorf("Device() = %q, want %q", g.Device(), want)
			}
		})
	}
}

// ms writes d in milliseconds.
func ms(d time.Duration) string { return fmt.Sprintf("%.2f", d.Seconds()*1000) }

// TestStepCost: step 8 of tasks/10b-gpu.md (derivation 11), where the time of
// a training step on the GPU goes, as gpt's TestStepCost profiles the CPU's.
// For S and the wider M at 8 windows of 256, and the wider M at 2 windows of
// 1024, the same 2,048 tokens, it takes steps for at least 2 s and logs:
//   - the step's time and tokens per second, and each part's mean time by the
//     CPU's clock: ZeroGrad, LossGrad, the norm clipped at 2, and AdamW;
//   - LossGrad's time in three: the CPU's work before its batch (the checks,
//     the ids and the orders of the scatters), recording the batch, and End,
//     which commits it and waits, with the GPU's time within it;
//   - the step of a run of 32 windows in 4 micro-batches, as phase 8's runs
//     take one, ZeroGrad, four LossGrads, the division by 4, the norm and
//     AdamW, from the parts and the division timed alone;
//   - each kind of kernel of the pass timed alone by the GPU's clock
//     (kindTimes), with its dispatches, its share of the whole pass, and the
//     sum of the kinds against the whole: what the dispatches overlap;
//   - the copies of a pass by the GPU's clock, a pass cut to no kernel: on a
//     card the weights up and the gradients down, 8N bytes (derivation 6 of
//     tasks/12b-cuda.md), with their rate, and their share of the pass and
//     of a run's step of 4 micro-batches, which copies them four times. The
//     rate is left out where the copies take under 1% of the pass, as on
//     Metal: the GPU's clock sees none there (shared buffers are read in
//     place, and the copying Metal copies on the CPU, in End), only an empty
//     command buffer's microseconds, whose rate would mean nothing.
//
// It takes about 8 s.
func TestStepCost(t *testing.T) {
	testutil.Experiment(t)
	ctx := testContext(t)
	for _, s := range []struct {
		name string
		c    gpt.Config
		b    int
	}{
		{"S", stepShapes[1].c, 8},
		{"M-wider", stepShapes[3].c, 8},
		{"M-wider at T = 1024", gpt.Config{V: 4096, T: 1024, D: 256, Heads: 8, L: 4}, 2},
	} {
		t.Run(s.name, func(t *testing.T) {
			c := s.c
			st := newStepper(t, ctx, c, s.b, true)
			p := measure(st, 2*time.Second)
			tokens := float64(s.b * c.T)
			share := func(d time.Duration) string { return fmt.Sprintf("%.1f%%", 100*float64(d)/float64(p.step)) }
			var log strings.Builder
			fmt.Fprintf(&log, "%s (V=%d T=%d d=%d h=%d L=%d, B=%d), %d steps: %s ms a step, %.0f tokens/s\n",
				s.name, c.V, c.T, c.D, c.Heads, c.L, s.b, p.steps, ms(p.step), tokens/p.step.Seconds())
			fmt.Fprintf(&log, "  %-34s %8s %7s\n", "part", "ms", "share")
			for _, r := range []struct {
				name string
				d    time.Duration
			}{
				{"ZeroGrad (CPU)", p.zero},
				{"LossGrad", p.lossGrad},
				{"  before the batch (CPU)", p.before},
				{"  recording the batch (CPU)", p.record},
				{"  End: commit and wait", p.end},
				{"    the GPU's time", p.gpu},
				{"the norm, clipped (CPU)", p.clip},
				{"AdamW (CPU)", p.adam},
				{"the parts' sum", p.sum},
			} {
				fmt.Fprintf(&log, "  %-34s %8s %7s\n", r.name, ms(r.d), share(r.d))
			}
			fmt.Fprintf(&log, "  AdamW and the norm: %s of a step; the CPU's work in all (ZeroGrad, AdamW, the norm, before and recording the batch): %s\n",
				share(p.clip+p.adam), share(p.zero+p.clip+p.adam+p.before+p.record))

			div := time.Duration(math.MaxInt64) // trainer's division of the summed gradient by k = 4
			for range 5 {
				start := time.Now()
				for _, q := range st.params {
					for i := range q.Grad.Data {
						q.Grad.Data[i] /= 4
					}
				}
				div = min(div, time.Since(start))
			}
			run := p.zero + 4*p.lossGrad + div + p.clip + p.adam
			fmt.Fprintf(&log, "  a run's step of 4 micro-batches: %s ms, %.0f tokens/s, the division by 4 %s ms; AdamW and the norm %.1f%% of it\n",
				ms(run), 4*tokens/run.Seconds(), ms(div), 100*float64(p.clip+p.adam)/float64(run))

			times, counts, copies, whole := kindTimes(st.g, st.ids, st.ends)
			kinds := slices.SortedFunc(maps.Keys(times), func(a, b string) int { return int(times[b] - times[a]) })
			fmt.Fprintf(&log, "  %-38s %10s %8s %7s\n", "kind of kernel, alone", "dispatches", "GPU ms", "share")
			var sum time.Duration
			for _, k := range kinds {
				sum += times[k]
				fmt.Fprintf(&log, "  %-38s %10d %8s %6.1f%%\n", k, counts[k], ms(times[k]), 100*float64(times[k])/float64(whole))
			}
			att := times["products of attention"] + times["softmax"] + times["softmax_backward"]
			bytes := 0 // the weights up and the gradients down, 8N
			for _, q := range st.params {
				bytes += 2 * 4 * len(q.W.Data)
			}
			fmt.Fprintf(&log, "  %-38s %10s %8s %6.1f%%\n", "the copies (a pass cut to no kernel)", "", ms(copies), 100*float64(copies)/float64(whole))
			if 100*copies >= whole { // not on Metal, whose GPU's clock sees no copies
				fmt.Fprintf(&log, "  the copies: 8N = %.1f MB, %.2f GB/s if they are all that the cut pass moves; %.1f%% of a run's step of 4 micro-batches\n",
					float64(bytes)/1e6, float64(bytes)/copies.Seconds()/1e9, 100*4*float64(copies)/float64(run))
			}
			fmt.Fprintf(&log, "  the kinds' sum and the copies %s ms against the whole pass %s ms; attention's products and softmaxes %.1f%% of the pass",
				ms(sum+copies), ms(whole), 100*float64(att)/float64(whole))
			t.Log("\n" + log.String())
		})
	}
}
