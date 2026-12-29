package gpt

import (
	"iter"
	"runtime"
	"testing"

	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// allocShapes are the shapes at which a step must allocate no tensor (step 3 of
// tasks/08-tinystories.md): B = 8, T = 64, L = 2, and then each of B = 32,
// T = 256 and L = 6 in its place.
var allocShapes = []struct{ b, t, l int }{{8, 64, 2}, {32, 64, 2}, {8, 256, 2}, {8, 64, 6}}

// allocConfig is the model of the allocation tests at T = t and L = l, with
// dropout on, so that the masks' buffers count too.
func allocConfig(t, l int) Config {
	return Config{V: 65, T: t, D: 64, Heads: 4, L: l, Dropout: 0.1}
}

// noTensor fails t unless bytes, what a pass allocated, are under 1 MB and
// under one activation of b·t rows of c.D float32s, the smallest tensor that a
// pass would make if a layer did not keep its buffers.
func noTensor(t *testing.T, what string, allocs, bytes float64, c Config, b, rows int) {
	t.Helper()
	activation := float64(rows * c.D * 4)
	t.Logf("%s, B = %d, T = %d, L = %d: %.0f allocations, %.0f bytes; an activation is %.0f bytes",
		what, b, c.T, c.L, allocs, bytes, activation)
	if limit := min(1<<20, activation); !(bytes < limit) {
		t.Errorf("%s, B = %d, T = %d, L = %d: %.0f bytes, want fewer than %.0f", what, b, c.T, c.L, bytes, limit)
	}
}

// TestStepAllocatesNoTensor is done-when 2 of tasks/08-tinystories.md (D10):
// after its first call a training step allocates no tensor, and under 1 MB in
// all, at every shape of allocShapes. What is left is the goroutines and
// closures of the parallel ops and the lists of the parameters, which grow with
// L, and not with B or T. With RoPE (D6 of tasks/11-modern.md) too, at the
// first shape: the table of its turns grows in the first step alone; and with
// BF16 (D12 there), whose rounded operands are buffers that the layers keep.
func TestStepAllocatesNoTensor(t *testing.T) {
	for _, s := range allocShapes {
		c := allocConfig(s.t, s.l)
		allocs, bytes := testutil.Allocated(2, newStep(c, s.b))
		noTensor(t, "a step", allocs, bytes, c, s.b, s.b*s.t)
	}
	s := allocShapes[0]
	for _, c := range []Config{rope(allocConfig(s.t, s.l)), bf16(allocConfig(s.t, s.l))} {
		allocs, bytes := testutil.Allocated(2, newStep(c, s.b))
		noTensor(t, "a step with "+options(c), allocs, bytes, c, s.b, s.b*s.t)
	}
}

// TestTrainAndEvaluateAllocateNoTensor (D10): training and evaluation alternate
// without allocating after the first of each. A step runs 8 windows and an
// evaluation up to EvalWindows = lossBatch = 32 at a time, the last batch
// fewer, so a buffer keeps the larger capacity and serves both.
func TestTrainAndEvaluateAllocateNoTensor(t *testing.T) {
	const b = 8
	c := allocConfig(64, 2)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 40*c.T, c.V)
	ends := []int{c.T, 3 * c.T, 9 * c.T, 11 * c.T, 17 * c.T, 21 * c.T, 30 * c.T, 39 * c.T}
	val := testutil.Span(1, len(ids)) // 80 windows at S = T/2: batches of 32, 32 and 16
	params := m.Params()
	opt := optim.NewAdamW(params, optim.AdamBeta1, optim.AdamBeta2, 0.01)
	allocs, bytes := testutil.Allocated(2, func() {
		m.ZeroGrad()
		m.LossGrad(ids, ends)
		optim.ClipGradNorm(params, 2)
		opt.Step(3e-3)
		m.Loss(ids, val)
	})
	noTensor(t, "a step and an evaluation", allocs, bytes, c, b, b*c.T)
}

// TestPaddedAllocatesNoTensor (D10): a training pass of a Padded and its
// evaluation (step 5 of tasks/12-finetune.md) allocate no tensor after their
// first: 8 windows of 2 to 48 rows padded to t = 48 < T = 64, with rows of
// weight 0, whose evaluation picks fewer rows for the head than the pass.
func TestPaddedAllocatesNoTensor(t *testing.T) {
	const b, w = 8, 48
	c := allocConfig(64, 2)
	m := New(c, tensor.NewRNG(1))
	p, _ := conversations(2, c, w, 0, []int{48, 40, 33, 30, 25, 17, 9, 2})
	allocs, bytes := testutil.Allocated(2, func() {
		m.ZeroGrad()
		m.LossGradPadded(p)
		m.LossPadded(p)
	})
	noTensor(t, "a padded pass and its evaluation", allocs, bytes, c, b, b*w)
}

// TestGenerateAllocatesNoTensor is done-when 2 of tasks/09-inference.md, as its
// step 5 settles it. Once a sample has filled its window and shifted once, a
// step allocates as often as a pass of one row, whose allocations are the
// closures of the parallel loops (D10 of tasks/08-tinystories.md), and no
// more bytes than that pass and one row of d float32s: no tensor. So it is at
// the start of a window and at its end, which a buffer that grows with the
// window would break, and at every setting. Each count of a step and of the
// pass is the least of three measurements (testutil.LeastAllocated), so that
// what the runtime allocates on its own under load does not count. A shift
// allocates no tensor of its rows either: at a shift of 1 every id past T is
// one, a prefill of T rows. So with RoPE too, whose table holds every
// position of the window once it is full (D6 of tasks/11-modern.md), and with
// BF16, whose rounded operands are buffers too (D12 there).
func TestGenerateAllocatesNoTensor(t *testing.T) {
	for _, c := range []Config{allocConfig(256, 2), rope(allocConfig(256, 2)), bf16(allocConfig(256, 2))} {
		generateAllocatesNoTensor(t, c)
	}
}

// generateAllocatesNoTensor is TestGenerateAllocatesNoTensor on a model of c.
func generateAllocatesNoTensor(t *testing.T, c Config) {
	t.Helper()
	m := New(c, tensor.NewRNG(1))
	prompt := testutil.RandomText(tensor.NewRNG(2), c.T, c.V)
	passAllocs, passBytes := testutil.LeastAllocated(3, 20, func() { m.Forward(prompt[:1], 1) })
	t.Logf("a pass of one row: %.0f allocations, %.0f bytes", passAllocs, passBytes)
	const reps, runs = 3, 10 // LeastAllocated calls next reps·(runs + 1) times
	calls := reps * (runs + 1)
	steps := c.T/2 - 1      // in a window, from a shift to T/2 + 1 ids to the next shift
	skip := steps - 2*calls // between the first calls steps and the last
	for _, s := range settings() {
		next, stop := iter.Pull(m.Generate(tensor.NewRNG(3), prompt, s))
		next() // the prefill of a full window
		next() // the first shift
		for _, at := range []string{"at the start of a window", "at its end"} {
			if at == "at its end" {
				for range skip {
					next()
				}
			}
			allocs, bytes := testutil.LeastAllocated(reps, runs, func() { next() })
			t.Logf("%s, %v, a step %s: %.0f allocations, %.0f bytes", options(c), s, at, allocs, bytes)
			if allocs > passAllocs || !(bytes < passBytes+float64(4*c.D)) {
				t.Errorf("%s, %v, a step %s: %.0f allocations, %.0f bytes; a pass of one row %.0f, %.0f",
					options(c), s, at, allocs, bytes, passAllocs, passBytes)
			}
		}
		stop()
	}
	next, stop := iter.Pull(m.generate(tensor.NewRNG(3), prompt, nil, 1))
	next()
	allocs, bytes := testutil.Allocated(5, func() { next() })
	noTensor(t, options(c)+", a shift of T rows", allocs, bytes, c, 1, c.T)
	stop()
}

// keptBy returns the bytes that f leaves on the heap: what is live after it less
// what was live before, each counted after two collections. A sync.Pool keeps
// what it holds through one collection and drops it at the next, so after two
// it holds nothing: the AVX2 kernel's copies of B's strips (step 3 of
// tasks/12b-cuda.md), which one collection left to count in some measurements
// and not in others. The heap is the process's, so a test that calls it must
// not run in parallel with others.
func keptBy(f func()) int64 {
	var before, after runtime.MemStats
	runtime.GC()
	runtime.GC()
	runtime.ReadMemStats(&before)
	f()
	runtime.GC()
	runtime.GC()
	runtime.ReadMemStats(&after)
	return int64(after.HeapAlloc) - int64(before.HeapAlloc)
}

// TestKeptPerRow (derivation 7 of tasks/10-gpt2.md): what a block keeps for a
// window of an evaluation is what EvalWindows counts, each head's matrix A and
// keptPerRow numbers for each row. At two shapes, one with more of a window in
// its rows and one with more in A, and with SwiGLU's MLP of 2h + h numbers in
// the place of GELU's 4d + 4d (step 5 of tasks/11-modern.md), a new block runs
// Forward on one window and another on two. The heap that the second keeps
// beyond the first is one window's, Δ bytes, and
//
//	k = (Δ/(4t) − H·t) / d
//
// is the numbers of d a row keeps besides A. It must be keptPerRow/d, to half
// a number. What else a window keeps, each head's float64 row of a softmax,
// LayerNorm's 1/σ of each row and the tensors' headers, is 0.00–0.09 and
// 0.18–0.21 at these shapes (step 6 of tasks/10-gpt2.md, 8 runs), and a buffer
// that a layer adds or drops moves k by 1 or more. At a smaller shape, d = 128
// and t = 64, the heap's own noise moved k by up to 0.8.
func TestKeptPerRow(t *testing.T) {
	for _, s := range []struct {
		d, heads, t int
		act         string
		kv          int
	}{{256, 4, 128, "", 0}, {128, 8, 512, "", 0}, {256, 4, 128, "swiglu", 0}, {256, 4, 128, "", 1}, {128, 8, 512, "", 2}} {
		c := Config{V: 7, T: s.t, D: s.d, Heads: s.heads, L: 1, Act: s.act, KVHeads: s.kv}
		x := tensor.Randn(tensor.NewRNG(1), 2*s.t, s.d)
		kept := func(windows int) int64 {
			b := NewBlock(c, tensor.NewRNG(2))
			in := tensor.FromSlice(x.Data[:windows*s.t*s.d], windows*s.t, s.d)
			n := keptBy(func() { b.Forward(in, s.t, nil) })
			runtime.KeepAlive(b)
			return n
		}
		kept(1) // anything that the first pass of a process keeps, once
		window := kept(2) - kept(1)
		runtime.KeepAlive(x) // no block keeps its input, so x would be freed within the last measurement
		k := (float64(window)/float64(4*s.t) - float64(s.heads*s.t)) / float64(s.d)
		want := float64(c.keptPerRow()) / float64(s.d)
		t.Logf("d = %d, H = %d, G = %d, t = %d, act %q: a block keeps %d bytes a window, %.3f numbers of d a row besides A; keptPerRow is %.3f of d",
			s.d, s.heads, s.kv, s.t, s.act, window, k, want)
		if !(k >= want && k < want+0.5) {
			t.Errorf("d = %d, H = %d, G = %d, t = %d, act %q: a row keeps %.3f numbers of d besides A, want keptPerRow's %.3f to half a number",
				s.d, s.heads, s.kv, s.t, s.act, k, want)
		}
	}
}
