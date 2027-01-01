package gpt

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"runtime"
	"runtime/pprof"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The experiment of step 1 of tasks/08-tinystories.md (D1, derivation 1): where
// the time of a training step goes, on one core and on more. It reads the
// process's CPU time (testutil.CPUTime). Other tests take cores from it, so its
// numbers are run alone:
//
//	go test -v -run TestStepCost ./internal/gpt

// matmulScaling is F of derivation 1: how much faster MatMul alone runs on the
// M3's 8 cores than on one (phase 1's BenchmarkWorkers, 3.6–4.3 by shape).
const matmulScaling = 3.7

// waits are the runtime's functions in which a thread parks until there is
// work, wakes a parked one, or sleeps while it spins for work (derivation 1):
// pthread's on darwin, futex on linux. Windows's profiler skips a thread that is
// parked, so there the waits take few samples.
var waits = []string{
	"runtime.pthread_cond_wait", "runtime.pthread_cond_timedwait_relative_np", "runtime.pthread_cond_signal",
	"runtime.usleep", "runtime.futex", "runtime.osyield",
}

// stepCost is what measure measured: the steps it took, and per step their wall
// time, the process's CPU time in user and in system mode, and the bytes,
// allocations and collections of the heap; and the CPU profile of all of them.
type stepCost struct {
	steps              int
	wall, user, sys    time.Duration
	bytes, allocs, gcs float64
	prof               testutil.Profile
}

// measure takes one step, whose first allocations are not a step's, and then
// at least two more, until d has passed. The profiler, the CPU time and the
// heap's counters see the same steps. It skips t if the profiler is taken, as go
// test -cpuprofile takes it.
func measure(t *testing.T, step func(), d time.Duration) stepCost {
	t.Helper()
	step()
	runtime.GC()
	var b bytes.Buffer
	if err := pprof.StartCPUProfile(&b); err != nil {
		t.Skip(err)
	}
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	u0, s0 := testutil.CPUTime(t)
	start := time.Now()
	var c stepCost
	for c.steps < 2 || time.Since(start) < d {
		step()
		c.steps++
	}
	wall := time.Since(start)
	u1, s1 := testutil.CPUTime(t)
	runtime.ReadMemStats(&m1)
	pprof.StopCPUProfile()
	prof, err := testutil.ReadProfile(&b)
	if err != nil {
		t.Fatal(err)
	}
	n := time.Duration(c.steps)
	c.wall, c.user, c.sys, c.prof = wall/n, (u1-u0)/n, (s1-s0)/n, prof
	c.bytes = float64(m1.TotalAlloc-m0.TotalAlloc) / float64(n)
	c.allocs = float64(m1.Mallocs-m0.Mallocs) / float64(n)
	c.gcs = float64(m1.NumGC-m0.NumGC) / float64(n)
	return c
}

// cpu returns the process's CPU time per step, in both modes.
func (c stepCost) cpu() time.Duration { return c.user + c.sys }

// share returns the share of the profile's samples whose innermost frame was
// one of fs, from 0 to 1.
func (c stepCost) share(fs ...string) float64 {
	var d time.Duration
	for _, f := range fs {
		d += c.prof.Flat[f]
	}
	return float64(d) / float64(c.prof.Total)
}

// top returns the k functions of the profile with the most flat time, each
// after its share, as a line of a log: go tool pprof -top's first k lines.
func (c stepCost) top(k int) string {
	var top []string
	for _, f := range c.prof.Top(k) {
		top = append(top, fmt.Sprintf("%.1f%% %s", 100*c.share(f), f))
	}
	return strings.Join(top, ", ")
}

// amdahl returns the serial share s of derivation 1, the part of the one-core
// time that runs on one core when the rest scales by f, from the ratio r =
// T₈/T₁ of the times on all cores and on one: s = (r − 1/f)/(1 − 1/f).
func amdahl(r, f float64) float64 { return (r - 1/f) / (1 - 1/f) }

// TestStepCost: step 1 of tasks/08-tinystories.md. Each model of stepShapes takes
// steps for at least 3 s on 1, 2, 4 … cores and on all of them, under the CPU
// profiler. Over the same steps it logs:
//   - ms per step, tokens per second, and the MB, allocations and garbage
//     collections of a step;
//   - D1's check: the profile's samples against the process's CPU time, the
//     share of that time in system mode, the CPU time against the wall time,
//     and the share of the samples in the waits;
//   - the profile's top lines, by flat time.
//
// Per model and number of cores p > 1 it logs the speedup, and on all cores
// Amdahl's serial share s at F = 3.7 (derivation 1). It also logs a check of
// the waits that needs no sample to be right in seconds: the CPU time that p
// cores spend beyond what one core spends on the same step, against the waits'
// share of the CPU time on p cores. If the samples in the waits were CPU spent
// waiting, the two would agree at every p. It takes about 40 s.
func TestStepCost(t *testing.T) {
	testutil.Experiment(t)
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	cores := runtime.NumCPU()
	procs := []int{1}
	for p := 2; p < cores; p *= 2 {
		procs = append(procs, p)
	}
	if cores > 1 {
		procs = append(procs, cores)
	}
	for _, s := range stepShapes {
		c := s.c
		var costs []stepCost
		for _, p := range procs {
			runtime.GOMAXPROCS(p)
			m := measure(t, newStep(c, s.b), 3*time.Second)
			costs = append(costs, m)
			samples := m.prof.Total / time.Duration(m.steps)
			t.Logf("%s (V=%d T=%d d=%d h=%d L=%d, B=%d), GOMAXPROCS %d, %d steps:", s.name, c.V, c.T, c.D, c.Heads, c.L, s.b, p, m.steps)
			t.Logf("  %.0f ms/step, %.0f tokens/s; per step %.1f MB, %.0f allocations, %.2f collections",
				m.wall.Seconds()*1000, float64(s.b*c.T)/m.wall.Seconds(), m.bytes/1e6, m.allocs, m.gcs)
			t.Logf("  samples %.3f s, CPU time %.3f s (user %.3f, system %.3f): samples/CPU %.3f, system %.1f%%, CPU/wall %.0f%%, waits %.1f%% of the samples",
				samples.Seconds(), m.cpu().Seconds(), m.user.Seconds(), m.sys.Seconds(), float64(samples)/float64(m.cpu()),
				100*float64(m.sys)/float64(m.cpu()), 100*float64(m.cpu())/float64(m.wall), 100*m.share(waits...))
			t.Logf("  top: %s", m.top(8))
		}
		one := costs[0]
		for i, m := range costs[1:] {
			p := procs[i+1]
			r := float64(m.wall) / float64(one.wall)
			line := fmt.Sprintf("%s on %d cores: speedup %.2f; CPU beyond 1 core's %.3f s per step, the waits' share of the CPU %.3f s",
				s.name, p, 1/r, (m.cpu() - one.cpu()).Seconds(), m.share(waits...)*m.cpu().Seconds())
			if p == cores {
				line += fmt.Sprintf("; serial share s = %.2f at F = %.1f", amdahl(r, matmulScaling), matmulScaling)
			}
			t.Log(line)
		}
	}
}

// TestAmdahl: derivation 1's numbers. Today's step of M, 2.31 s on one core and
// 1.06 s on eight, has s = 0.26; a step that scales as MatMul does has s = 0, and
// one that does not scale at all s = 1.
func TestAmdahl(t *testing.T) {
	for _, tt := range []struct{ r, want float64 }{
		{1.06 / 2.31, 0.258},
		{1 / matmulScaling, 0},
		{1, 1},
	} {
		if got := amdahl(tt.r, matmulScaling); !(got > tt.want-1e-3 && got < tt.want+1e-3) {
			t.Errorf("amdahl(%.4f, %v) = %.4f, want %.3f", tt.r, matmulScaling, got, tt.want)
		}
	}
}

// The experiments of step 1 of tasks/09-inference.md (D1, derivation 7): where
// the time of an id of Sample goes, and what each part of a cached id would
// cost. Like TestStepCost, their numbers are run alone:
//
//	go test -v -run 'TestSample(Cost|Parts)' ./internal/gpt

// sampleParts sort the functions of a profile of Sample into the parts of
// derivation 7, by the function whose code ran. The products' kernels are
// apart: NEON's takes the rows in blocks of 4 (neonBlocks), and since step 7 of
// tasks/09-inference.md the rows left over in blocks of 16 columns (neonRows),
// so a window of one row runs on neonRows; the Go kernel has the columns left
// over, and before step 7 it had the rows left over too (matmulIKJBlock, in
// matmulBlockedCols). On amd64 AVX2's kernel (step 3 of tasks/12b-cuda.md) has
// the same two parts, avxBlocks with the strips of B it packs and the columns
// left over (packStrip, avxCols), and avxRows. The softmaxes are attention's, over the
// window, and the sampler's, over V: nn.Sampler's since step 3 of
// tasks/09-inference.md, and nn.Softmax's before. GELU is a tanh per entry of
// Fc₁'s output. The pages are the heap's: the runtime takes back from the OS,
// by madvise, pages that its scavenger returned, when an allocation needs
// them. On macOS that part is mostly the profiler's: its signal lands more
// often on a thread in a system call. At n = 1 it had 24% of the samples,
// about 0.45 ms of an id, where Sample's softmax, with the allocations that
// lead there, takes 26 µs, and the parts of an id timed without the profiler
// add up to Sample's time with nothing left for it (step 1 of
// tasks/09-inference.md). The preemptions are the profiler's too: the runtime
// stops a goroutine that has run for 10 ms of the clock, by a signal, and on a
// machine under load, whose threads wait for a core, that comes more often and
// the profiler's signal lands there. With go test ./... beside it, they had 15%
// of a profile of TestSampleCost at n = 256, and nothing there at n = 1 (step 13
// of tasks/09-inference.md). A function in no part counts as "other", and
// TestSampleCost and TestGenerateCost fail if that is more than maxOther of a
// profile (logParts): a function of a part was renamed, or a new one runs.
var sampleParts = []part{
	{"transposes (Hᵀ, Kᵀ)", []string{"tolk/internal/tensor.TransposeInto"}},
	{"products, assembly", []string{"tolk/internal/tensor.neonBlocks", "tolk/internal/tensor.avxBlocks",
		"tolk/internal/tensor.packStrip", "tolk/internal/tensor.avxCols"}},
	{"products of one row, assembly", []string{"tolk/internal/tensor.neonRows", "tolk/internal/tensor.avxRows"}},
	{"products, Go kernel", []string{"tolk/internal/tensor.matmulIKJBlock", "tolk/internal/tensor.matmulBlockedCols"}},
	{"softmaxes", []string{"tolk/internal/nn.expShifted", "tolk/internal/nn.causalSoftmax", "tolk/internal/nn.(*Sampler).probs", "math.archExp", "math.Exp"}},
	{"GELU", []string{"math.tanh", "tolk/internal/nn.(*GELU).Forward.func1"}},
	{"the heap's pages", []string{"runtime.madvise", "runtime.mmap", "runtime.memclrNoHeapPointers"}},
	{"preemptions", []string{"runtime.asyncPreempt"}},
}

// maxOther is the most of a profile of Sample, or of Generate's steps, that may
// fall in no part of sampleParts. Step 1 measured 2–7% at n = 1 and 10–12% at
// 256, LayerNorm the most, and step 6 1–7% in a cached step. A rename of a
// function of the large parts moves more than that: the Go kernel's 33–46% or
// the transposes' 24% at n = 1, and NEON's 42–47% or GELU's 28% at 256 (step 1
// of tasks/09-inference.md).
const maxOther = 0.2

// TestSampleCost: where the time of one id of Sample goes, at the wider M
// (wideM), at windows of n = 1 and T = 256. Ids are drawn for at least 3 s
// under the CPU profiler, on one core: on macOS a profile on more cores counts
// the waits of idle threads as work (D1 of tasks/08-tinystories.md). It logs
// ms per id, the bytes and allocations of an id, the share of each part of
// sampleParts in the profile, and its top lines. A flat profile cannot tell
// attention's products from the Linears': they run on the same kernels, so
// TestSampleParts times attention alone. About 7 s.
func TestSampleCost(t *testing.T) {
	testutil.Experiment(t)
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	c := wideM
	m := New(c, tensor.NewRNG(1))
	for _, n := range []int{1, c.T} {
		prompt := testutil.RandomText(tensor.NewRNG(2), n, c.V)
		rng := tensor.NewRNG(3)
		cost := measure(t, func() { m.Sample(rng, prompt, 1, nil) }, 3*time.Second)
		t.Logf("M (d=%d h=%d L=%d V=%d), n = %d, one core, %d ids: %.3f ms per id; per id %.0f bytes, %.1f allocations",
			c.D, c.Heads, c.L, c.V, n, cost.steps, cost.wall.Seconds()*1000, cost.bytes, cost.allocs)
		logParts(t, n, cost, sampleParts)
	}
}

// part is a part of a profile: its name, and the functions whose flat time is
// its own.
type part struct {
	name  string
	funcs []string
}

// logParts logs the share of each of parts in the profile of cost, and its top
// 10 lines, and fails t if more than maxOther of the profile is in no part: a
// function of a part was renamed, or a new one runs. n is the window, for the
// message.
func logParts(t *testing.T, n int, cost stepCost, parts []part) {
	t.Helper()
	var shares []string
	rest := 1.0
	for _, p := range parts {
		f := cost.share(p.funcs...)
		rest -= f
		shares = append(shares, fmt.Sprintf("%s %.1f%%", p.name, 100*f))
	}
	t.Logf("  the profile, %.2f s: %s, other %.1f%%", cost.prof.Total.Seconds(), strings.Join(shares, ", "), 100*rest)
	t.Logf("  top: %s", cost.top(10))
	if rest > maxOther {
		t.Errorf("n = %d: %.1f%% of the profile is in no part, above %.0f%%: was a function renamed?",
			n, 100*rest, 100*maxOther)
	}
}

// costSteps is the number of steps of a round of TestGenerateCost.
const costSteps = 32

// TestGenerateCost: where the time of a cached step of Generate goes (step 6 of
// tasks/09-inference.md), at the wider M (wideM), and at GPT-2's shape under
// LLM_LONG, on one core, under the CPU profiler, as TestSampleCost profiles an
// id of Sample. A step is one id of a range: one row through every block's
// Extend, the head and the draw, plain. The caches cannot go back, so a round
// fills them by a prefill and then takes costSteps steps, at windows of
// n − 31 … n, for n = 32 and T. Only the steps carry the label part = step,
// which the goroutine wears while they run (pprof.SetGoroutineLabels), and
// only their samples are read (testutil.ReadLabeledProfile): the prefills are
// left out. H is transposed once, before the rounds, as a range does, so the
// transposes are Kᵀ's alone. Rounds run until the steps have taken 3 s, and
// at least two.
//
// It logs ms per step, the bytes and allocations of a step, the share of each
// part of sampleParts in the steps' profile, and its top lines, and fails as
// TestSampleCost does (logParts) if more than maxOther of it is in no part.
// About 9 s at M; GPT-2's shape adds about 25 s, most of it its prefills on
// one core.
func TestGenerateCost(t *testing.T) {
	testutil.Experiment(t)
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	step := pprof.WithLabels(context.Background(), pprof.Labels("part", "step"))
	for _, s := range []struct {
		name string
		c    Config
		long bool
	}{{"M", wideM, false}, {"GPT-2", gpt2Shape, true}} {
		t.Run(s.name, func(t *testing.T) {
			if s.long {
				testutil.LongExperiment(t)
			}
			c := s.c
			m := New(c, tensor.NewRNG(1))
			cache := m.NewCache()
			sampler, rng := nn.Plain(), tensor.NewRNG(3)
			for _, n := range []int{costSteps, c.T} {
				lo := n - costSteps // the ids of the prefill
				prompt := testutil.RandomText(tensor.NewRNG(2), lo+1, c.V)
				one := make([]uint16, 1)
				var took time.Duration // these three are the steps', without the prefills'
				var bytesTaken, allocs uint64
				round := func() {
					cache.clear()
					if lo > 0 {
						cache.extend(prompt[:lo])
					}
					one[0] = prompt[lo]
					var m0, m1 runtime.MemStats
					runtime.ReadMemStats(&m0)
					start := time.Now()
					pprof.SetGoroutineLabels(step)
					for range costSteps {
						one[0] = uint16(sampler.Draw(m.next(cache.extend(one)).Data, rng.Float64()))
					}
					pprof.SetGoroutineLabels(context.Background())
					took += time.Since(start)
					runtime.ReadMemStats(&m1)
					bytesTaken += m1.TotalAlloc - m0.TotalAlloc
					allocs += m1.Mallocs - m0.Mallocs
				}
				round() // it grows the buffers
				took, bytesTaken, allocs = 0, 0, 0
				runtime.GC()
				var b bytes.Buffer
				if err := pprof.StartCPUProfile(&b); err != nil {
					t.Skip(err)
				}
				rounds := 0
				for rounds < 2 || took < 3*time.Second {
					round()
					rounds++
				}
				pprof.StopCPUProfile()
				prof, err := testutil.ReadLabeledProfile(&b, "part", "step")
				if err != nil {
					t.Fatal(err)
				}
				steps := rounds * costSteps
				cost := stepCost{steps: steps, wall: took / time.Duration(steps), prof: prof,
					bytes: float64(bytesTaken) / float64(steps), allocs: float64(allocs) / float64(steps)}
				t.Logf("%s (d=%d h=%d L=%d V=%d), steps at windows of %d–%d, one core, %d steps: %.3f ms per step; per step %.0f bytes, %.1f allocations",
					s.name, c.D, c.Heads, c.L, c.V, lo+1, n, cost.steps, cost.wall.Seconds()*1000, cost.bytes, cost.allocs)
				logParts(t, n, cost, sampleParts)
			}
		})
	}
}

// best returns the least time of reps calls of f, after one call that grows
// its buffers: the floor of f's time, which the noise of a machine only raises.
func best(reps int, f func()) time.Duration {
	f()
	d := time.Duration(math.MaxInt64)
	for range reps {
		start := time.Now()
		f()
		d = min(d, time.Since(start))
	}
	return d
}

// micros returns d in microseconds.
func micros(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }

// TestSampleParts: the parts of an id of derivation 7, each timed alone on
// random matrices of a shape of sampleShapes, the best of 20 calls on all
// cores, as the model runs them:
//   - the head: Hᵀ by TransposeInto (V×d to d×V), which head does again on
//     every call, and the product of one row by it, 1×d · d×V;
//   - the four Linears of a block, Proj (d×3d), Out (d×d), Fc₁ (d×4d) and
//     Fc₂ (4d×d), by MatMulInto as Linear runs them, on one row and on four,
//     and the one row's GFLOPS;
//   - attention for one new row over T rows of K and V, in one head of d_h:
//     Kᵀ by TransposeInto, q·Kᵀ and a·V by MatMulSerialInto, as attend runs
//     them.
//
// Then the sum of these parts of a cached id: L blocks of one-row Linears, the
// head's product, and attention's products in every head of every layer.
// Derivation 7 adds the rest, attention's softmax over the cache, GELU, the
// LayerNorms and the sampler's softmax, from their cost per entry
// (TestSampleCost's profile at n = 256). About 3 s, most of it GPT-2's Hᵀ.
func TestSampleParts(t *testing.T) {
	testutil.Experiment(t)
	const reps = 20
	rng := tensor.NewRNG(1)
	for _, s := range sampleShapes {
		c := s.c
		d, dh := c.D, c.D/c.Heads
		h := tensor.Randn(rng, c.V, d)
		var hT, z *tensor.Tensor
		transpose := best(reps, func() { hT = tensor.TransposeInto(hT, h) })
		y := tensor.Randn(rng, 1, d)
		head := best(reps, func() { z = tensor.MatMulInto(z, y, hT) })
		t.Logf("%s (d=%d h=%d L=%d V=%d T=%d): the head's Hᵀ %.1f µs, its product 1×%d·%d×%d %.1f µs",
			s.name, d, c.Heads, c.L, c.V, c.T, micros(transpose), d, d, c.V, micros(head))
		var linears time.Duration
		for _, l := range []struct {
			name    string
			in, out int
		}{{"Proj", d, 3 * d}, {"Out", d, d}, {"Fc₁", d, 4 * d}, {"Fc₂", 4 * d, d}} {
			w := tensor.Randn(rng, l.in, l.out)
			x1, x4 := tensor.Randn(rng, 1, l.in), tensor.Randn(rng, 4, l.in)
			var out *tensor.Tensor
			one := best(reps, func() { out = tensor.MatMulInto(out, x1, w) })
			four := best(reps, func() { out = tensor.MatMulInto(out, x4, w) })
			linears += one
			t.Logf("  %-4s 1×%d·%d×%d: %.1f µs, %.1f GFLOPS; 4 rows %.1f µs",
				l.name, l.in, l.in, l.out, micros(one), 2*float64(l.in*l.out)/one.Seconds()/1e9, micros(four))
		}
		k, v := tensor.Randn(rng, c.T, dh), tensor.Randn(rng, c.T, dh)
		q := tensor.Randn(rng, 1, dh)
		var kT, a, o *tensor.Tensor
		kTime := best(reps, func() { kT = tensor.TransposeInto(kT, k) })
		qk := best(reps, func() { a = tensor.MatMulSerialInto(a, q, kT) })
		av := best(reps, func() { o = tensor.MatMulSerialInto(o, a, v) })
		units := time.Duration(c.Heads * c.L)
		attention := units * (kTime + qk + av)
		t.Logf("  attention for one row over %d, one head of %d: Kᵀ %.2f µs, q·Kᵀ %.2f µs, a·V %.2f µs; %d heads × %d layers %.3f ms, Kᵀ %.3f ms",
			c.T, dh, micros(kTime), micros(qk), micros(av), c.Heads, c.L, attention.Seconds()*1000, (units*kTime).Seconds()*1000)
		blocks := time.Duration(c.L) * linears
		t.Logf("  a cached id's products: %d × %.1f µs of Linears + the head %.1f µs + attention %.1f µs = %.3f ms",
			c.L, micros(linears), micros(head), micros(attention), (blocks+head+attention).Seconds()*1000)
	}
}

// The experiment of step 6 of tasks/10-gpt2.md (open question 2, derivation 7):
// where the time of an evaluation's window goes at GPT-2's shape. Its numbers
// are run alone:
//
//	LLM_LONG=1 go test -v -run TestEvalCost ./internal/gpt

// evalParts sort the functions of a profile of an evaluation: sampleParts, and
// three parts that a window of T rows has and a sample's id hardly does.
// LayerNorm is the three of every block's stream. The copies are cut's and
// paste's of the heads, pick's of the scored rows and the embedding's. The
// waits are the idle threads', which a profile on more cores than one counts
// as work (D1 of tasks/08-tinystories.md).
var evalParts = append(slices.Clone(sampleParts),
	part{"LayerNorm", []string{"tolk/internal/nn.(*LayerNorm).Forward.func1"}},
	part{"copies", []string{"runtime.memmove"}},
	part{"waits", waits},
)

// TestEvalCost: where the time of a window of an evaluation goes at GPT-2's
// shape (open question 2 of tasks/10-gpt2.md), on all cores, and on random
// weights, since the time does not depend on them (step 5). The window is one
// after the first at S = T/2: 1024 rows through the blocks and the last 512
// through the head. Each time is the best of 3 calls:
//   - the window by LossAt and by LossesAt, and two windows by LossAt, in
//     batches of EvalWindows: one window each since step 6c;
//   - the parts of the window as scored runs them: the stream of 1024 rows
//     through Forward's layers, which keep what a backward pass reads; Hᵀ; the
//     pick and the head's product of 512 rows, which runs in tiles of Hᵀ's
//     columns since step 6b; and the cross-entropy, by nn.CrossEntropy's Loss
//     as LossAt runs it, by its AppendLosses as LossesAt runs it since step 6c,
//     and one row at a time as LossesAt ran it before;
//   - the same 1024 rows by Extend's prefill, whose time derivation 7 took for
//     the stream (742 ms in phase 9).
//
// Derivation 7 counted 742 + 80 + 90 + 150 ms, about 500 ids a second. Then
// LossesAt runs windows for 5 s under the CPU profiler, its parts by
// evalParts. About 32 s and 2.6 GB (step 6c).
func TestEvalCost(t *testing.T) {
	testutil.LongExperiment(t)
	const reps = 3
	c := gpt2Shape
	s := c.LogStride()
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), c.T+1, c.V)
	last := testutil.Span(c.T-s+1, c.T+1) // positions 513 … 1024: one window, its last 512 rows
	byLoss := best(reps, func() { m.LossAt(ids, last, s) })
	byLosses := best(reps, func() { m.LossesAt(ids, last, s) })
	two := testutil.RandomText(tensor.NewRNG(3), c.T+s, c.V)
	pair := testutil.Span(c.T-s+1, c.T+s) // 513 … 1535: the windows that end at 1024 and 1535
	byPair := best(reps, func() { m.LossAt(two, pair, s) })
	perSecond := func(n int, d time.Duration) float64 { return float64(n) / d.Seconds() }
	t.Logf("GPT-2's shape on %d cores: a window by LossAt %.0f ms, %.0f ids a second; by LossesAt %.0f ms, %.0f ids a second; two windows, %d a batch, by LossAt %.0f ms, %.0f ids a second",
		runtime.GOMAXPROCS(0), ms(byLoss), perSecond(len(last), byLoss), ms(byLosses), perSecond(len(last), byLosses),
		c.EvalWindows(c.T), ms(byPair), perSecond(len(pair), byPair))

	x := dataset.AppendInts(nil, ids[:c.T])
	var y, z *tensor.Tensor
	stream := best(reps, func() { y = m.stream(x, c.T, nil, nil) })
	transpose := best(reps, m.transposeHead)
	rows := testutil.Span(c.T-s, c.T) // the rows of positions 513 … 1024
	head := best(reps, func() { z = m.head(m.pick(y, rows)) })
	targets := make([]int, s)
	for k := range targets {
		targets[k] = int(ids[c.T-s+1+k])
	}
	ce := best(reps, func() { m.ce.Loss(z, targets, nil, nil) })
	losses := make([]float64, 0, s)
	ceAppend := best(reps, func() { losses = m.ce.AppendLosses(losses[:0], z, targets) })
	ceRows := best(reps, func() {
		for k, target := range targets {
			nn.SoftmaxCrossEntropy(tensor.FromSlice(z.Data[k*c.V:(k+1)*c.V], 1, c.V), []int{target}, nil, nil)
		}
	})
	cache := m.NewCache()
	prefill := best(reps, func() { cache.clear(); cache.extend(ids[:c.T]) })
	flops := func(d time.Duration) float64 { return 2 * float64(s*c.D*c.V) / d.Seconds() / 1e9 }
	t.Logf("  the parts: the stream %.0f ms (Extend's prefill %.0f), Hᵀ %.0f, the head's product of %d rows %.0f (%.0f GFLOPS), the cross-entropy %.0f by Loss, %.0f by AppendLosses and %.0f a row at a time",
		ms(stream), ms(prefill), ms(transpose), s, ms(head), flops(head), ms(ce), ms(ceAppend), ms(ceRows))
	t.Logf("  their sums: LossAt's %.0f ms, LossesAt's %.0f ms; derivation 7's 742 + 80 + 90 + 150 = 1062 ms",
		ms(stream+transpose+head+ce), ms(stream+transpose+head+ceAppend))

	cost := measure(t, func() { m.LossesAt(ids, last, s) }, 5*time.Second)
	t.Logf("  LossesAt under the profiler, %d windows: %.0f ms a window, CPU/wall %.0f%%; per window %.1f MB, %.0f allocations",
		cost.steps, ms(cost.wall), 100*float64(cost.cpu())/float64(cost.wall), cost.bytes/1e6, cost.allocs)
	logParts(t, c.T, cost, evalParts)
}

// ms returns d in milliseconds.
func ms(d time.Duration) float64 { return d.Seconds() * 1000 }

// gqaSteps is the number of cached steps that TestGQACacheCost times in a
// round, after a prefill.
const gqaSteps = 16

// TestGQACacheCost: what G heads of keys and values buy a sample at GPT-2's
// shape (step 11 of tasks/11-modern.md, derivation 8): the cache's memory, and
// the time of a cached step, for G = 12 (GPT-2's), 4 and 1, with random
// weights, on every core, as cmd/sample runs. The cache's memory is what
// NewCache allocates, which must be derivation 8's 2·L·T·G·d_h float32s to 1%.
// A round fills the caches by a prefill of n − gqaSteps ids, then takes
// gqaSteps steps, at windows of n − 15 … n, timed alone, as TestGenerateCost
// does, for n = 64, 512 and T. The best of three rounds counts. Under
// LLM_LONG, since each model holds 1 GB with its gradients: about a minute.
func TestGQACacheCost(t *testing.T) {
	testutil.LongExperiment(t)
	rows := []string{"G     cache (MB)  bytes of the weights (MB)  ms a step at n = 64     512    1024"}
	for _, g := range []int{0, 4, 1} {
		c := gpt2Shape
		c.KVHeads = g
		m := New(c, tensor.NewRNG(1))
		m.transposeHead() // its buffer, which NewCache then fills again, out of the count
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		cache := m.NewCache()
		runtime.ReadMemStats(&after)
		heads, cols := c.KV()
		got, want := float64(after.TotalAlloc-before.TotalAlloc), float64(4*2*c.L*c.T*cols)
		if !(math.Abs(got-want) <= 0.01*want) {
			t.Errorf("G = %d: the caches took %.0f bytes, want 2·L·T·G·d_h float32s, %.0f", heads, got, want)
		}
		sampler, rng := nn.Plain(), tensor.NewRNG(3)
		row := fmt.Sprintf("%-4d  %10.1f  %25.1f", heads, got/1e6, float64(4*m.NumParams())/1e6)
		for _, n := range []int{64, 512, c.T} {
			lo := n - gqaSteps
			prompt := testutil.RandomText(tensor.NewRNG(2), lo+1, c.V)
			one, took := make([]uint16, 1), time.Duration(math.MaxInt64)
			for range 3 {
				cache.clear()
				cache.extend(prompt[:lo])
				one[0] = prompt[lo]
				start := time.Now()
				for range gqaSteps {
					one[0] = uint16(sampler.Draw(m.next(cache.extend(one)).Data, rng.Float64()))
				}
				took = min(took, time.Since(start))
			}
			row += fmt.Sprintf("  %6.2f", took.Seconds()*1000/gqaSteps)
		}
		rows = append(rows, row)
		runtime.GC()
	}
	t.Logf("GPT-2's shape (d = %d, H = %d, L = %d, T = %d, V = %d), random weights, %d cores, the best of 3 rounds of %d steps:\n%s",
		gpt2Shape.D, gpt2Shape.Heads, gpt2Shape.L, gpt2Shape.T, gpt2Shape.V, runtime.GOMAXPROCS(0), gqaSteps, strings.Join(rows, "\n"))
}
