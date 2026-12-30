package gpu

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/gpt"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// fakeDevice is a device with no GPU, whose memory is apart from the host's
// and whose kernels compute nothing. What the package does on its own side of
// the seam is tested on it, on any machine: which copies a pass makes, and
// what becomes of a device's faults.
type fakeDevice struct {
	maxBuffer, workingSet int
	width, threads        int    // of every pipeline
	noKernels             error  // kernels' error, if any
	noPipeline            string // the kernel that the library lacks, if any
	fails                 error  // the error of every batch, if any
	failLock              int    // the lock that fails, counted from 1; 0: none

	copies     []string       // each copy of its batches: "up", "zero" or "down", and its float32s
	dispatches []fakeDispatch // each dispatch of its batches
	held       int            // the buffers and libraries made and not released
	allocated  int            // the bytes of its buffers not released
	locks      int            // the locks asked for
	locked     int            // the locks not released
}

// fakeDispatch is a dispatch as the device sees it.
type fakeDispatch struct {
	kernel          string
	groups, threads [3]int
	args            []argument
}

func newFake() *fakeDevice {
	return &fakeDevice{maxBuffer: 1 << 30, workingSet: 1 << 31, width: 32, threads: 1024}
}

func (d *fakeDevice) Name() string       { return "fake" }
func (d *fakeDevice) MaxBuffer() int     { return d.maxBuffer }
func (d *fakeDevice) MaxWorkingSet() int { return d.workingSet }
func (d *fakeDevice) Allocated() int     { return d.allocated }
func (d *fakeDevice) begin() work        { return fakeWork{d} }

func (d *fakeDevice) newMemory(bytes int) memory {
	d.held++
	d.allocated += bytes
	return fakeMemory{d, bytes}
}

// lock is Go's memory, held until its release, or failLock's error.
func (d *fakeDevice) lock(n int) ([]float32, func(), error) {
	if d.locks++; d.locks == d.failLock {
		return nil, nil, errors.New("unlockable")
	}
	d.locked++
	return make([]float32, n), func() { d.locked-- }, nil
}

func (d *fakeDevice) kernels() (library, tile, error) {
	if d.noKernels != nil {
		return nil, nil, d.noKernels
	}
	d.held++
	return fakeLibrary{d}, theMetalTile, nil
}

type fakeMemory struct {
	d     *fakeDevice
	bytes int
}

func (m fakeMemory) Len() int        { return m.bytes }
func (m fakeMemory) view() []float32 { return nil }
func (m fakeMemory) Release() {
	m.d.held--
	m.d.allocated -= m.bytes
}

type fakeLibrary struct{ d *fakeDevice }

func (l fakeLibrary) pipeline(name string, _ ...uint32) (pipeline, error) {
	if name == l.d.noPipeline {
		return nil, errors.New("no kernel " + name)
	}
	return fakePipeline{name, l.d.width, l.d.threads}, nil
}
func (l fakeLibrary) Release() { l.d.held-- }

type fakePipeline struct {
	name           string
	width, threads int
}

func (p fakePipeline) Name() string    { return p.name }
func (p fakePipeline) Width() int      { return p.width }
func (p fakePipeline) MaxThreads() int { return p.threads }
func (p fakePipeline) Release()        {}

type fakeWork struct{ d *fakeDevice }

func (w fakeWork) log(what string, n int) { w.d.copies = append(w.d.copies, fmt.Sprint(what, " ", n)) }

func (w fakeWork) upload(_ memory, _ int, src []float32)   { w.log("up", len(src)) }
func (w fakeWork) uploadIDs(_ memory, _ int, src []uint32) { w.log("up", len(src)) }
func (w fakeWork) zero(_ memory, _, n int)                 { w.log("zero", n) }
func (w fakeWork) dispatch(p pipeline, groups, threads [3]int, args []argument) {
	w.d.dispatches = append(w.d.dispatches, fakeDispatch{p.Name(), groups, threads, args})
}
func (w fakeWork) download(dst []float32, _ memory, _ int) { w.log("down", len(dst)) }
func (w fakeWork) end() (time.Duration, error)             { return 0, w.d.fails }

// fakeContext is a Context of d.
func fakeContext(t *testing.T, d *fakeDevice) *Context {
	t.Helper()
	c, err := open(d)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// TestOpenErrors: a device whose source does not compile, that lacks a
// kernel, or whose pipelines run fewer threads than group or SIMD groups of
// another width than 32 is an error that says so, and open gives up its
// library, with the error or without.
func TestOpenErrors(t *testing.T) {
	for _, tt := range []struct {
		name, want string
		fault      func(d *fakeDevice)
	}{
		{"none", "", func(*fakeDevice) {}},
		{"no source", "line 7", func(d *fakeDevice) { d.noKernels = errors.New("line 7") }},
		{"no plain product", "no kernel matmul_plain", func(d *fakeDevice) { d.noPipeline = "matmul_plain" }},
		{"no tiled product", "no kernel " + theMetalTile.name(), func(d *fakeDevice) { d.noPipeline = theMetalTile.name() }},
		{"no kernel of an op", "no kernel softmax_backward", func(d *fakeDevice) { d.noPipeline = "softmax_backward" }},
		{"few threads", "at most 255 in SIMD groups of 32", func(d *fakeDevice) { d.threads = group - 1 }},
		{"narrow", "at most 1024 in SIMD groups of 16", func(d *fakeDevice) { d.width = 16 }},
	} {
		d := newFake()
		tt.fault(d)
		c, err := open(d)
		if tt.want == "" {
			if err != nil || c == nil {
				t.Errorf("%s: open = %v, %v; want a Context", tt.name, c, err)
			}
		} else if c != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: open = %v, %v; want an error with %q", tt.name, c, err, tt.want)
		}
		if d.held != 0 {
			t.Errorf("%s: %d libraries not released", tt.name, d.held)
		}
	}
}

// ropeModel is a small random model with rotary positions, and its batch.
func ropeModel(t *testing.T) modelShape {
	t.Helper()
	i := slices.IndexFunc(modelShapes, func(s modelShape) bool { return s.c.Pos == gpt.PosRoPE })
	if i < 0 {
		t.Fatal("no model with RoPE in modelShapes")
	}
	return modelShapes[i]
}

// TestNewModelErrors: a NewModel that fails moves no parameter and keeps no
// buffer and no lock: for more parameters than a buffer holds; for weights
// and gradients past the device's free memory, naming their need; for a
// device that does not take RoPE's table; and for a lock of the host's side
// that fails, the table's, the weights' or the gradients'. At the buffer's
// very size, and at the very memory of the two mirrors, it makes the model,
// whose Release gives up every buffer and lock.
func TestNewModelErrors(t *testing.T) {
	m := ropeModel(t).model()
	n := 0
	for _, p := range m.Params() {
		n += len(p.W.Data)
	}
	for _, tt := range []struct {
		name, want string
		fault      func(d *fakeDevice)
	}{
		{"past a buffer", "more than a buffer of the device holds", func(d *fakeDevice) { d.maxBuffer = 4*n - 1 }},
		{"past the free memory", "need " + megabytes(8*n) + " of fake", func(d *fakeDevice) { d.workingSet = 8*n - 1 }},
		{"no table", "lost", func(d *fakeDevice) { d.fails = errors.New("lost") }},
		{"no lock of the table", "unlockable", func(d *fakeDevice) { d.failLock = 1 }},
		{"no lock of the weights", "unlockable", func(d *fakeDevice) { d.failLock = 2 }},
		{"no lock of the gradients", "unlockable", func(d *fakeDevice) { d.failLock = 3 }},
		{"a full buffer", "", func(d *fakeDevice) { d.maxBuffer = 4 * n }},
		{"the very memory of the mirrors", "", func(d *fakeDevice) { d.workingSet = 8 * n }},
	} {
		d := newFake()
		c := fakeContext(t, d)
		tt.fault(d)
		w := &m.Params()[0].W.Data[0]
		g, err := NewModel(c, m)
		if tt.want == "" {
			if err != nil {
				t.Fatalf("%s: %v", tt.name, err)
			}
			g.Release()
		} else if g != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: NewModel = %v, %v; want an error with %q", tt.name, g, err, tt.want)
		} else if &m.Params()[0].W.Data[0] != w {
			t.Errorf("%s: the parameters moved", tt.name)
		}
		if d.held != 0 || d.locked != 0 {
			t.Errorf("%s: %d buffers and %d locks not released", tt.name, d.held, d.locked)
		}
	}
}

// TestReserve: Reserve grows the arena to the larger of a training pass of n
// rows in windows of t and an evaluation's batch, EvalWindows(T) windows of
// T, which then serves both kinds of pass with no buffer more, and Held
// counts it with the mirrors and RoPE's table. A second Reserve that fits is
// none. Rows that are no whole windows bound a fine-tune's padded passes: at
// 12T − 2 rows in windows of T (T = 16), where a training pass's layout is
// past the evaluation's, batches of 11 windows of T, 23 of T/2, and 12 of
// T − 1 and 1 padded to T − 1, run with no buffer more, though the last two
// have more rows than the 11T of the whole windows below 12T − 2.
// Past the device's free memory it returns an error that names the need and
// the free bytes, and keeps the arena it had; the old arena's bytes count as
// free, since it goes before the new one comes. It panics for a window past
// its rows or past T.
func TestReserve(t *testing.T) {
	s := ropeModel(t)
	c := s.c
	d := newFake()
	g := gpuModel(t, fakeContext(t, d), s.model())
	_, train := g.layout(nil, 3*c.T, c.T, 3*c.T, true)
	e := c.EvalWindows(c.T) * c.T
	_, eval := g.layout(nil, e, c.T, e, false)
	mirrors := g.weights.buf.Len() + g.grads.buf.Len() + g.rope.buf.Len()
	if h := g.Held(); h != mirrors {
		t.Errorf("Held is %d before any pass, want the mirrors' %d", h, mirrors)
	}
	if err := g.Reserve(3*c.T, c.T); err != nil {
		t.Fatal(err)
	}
	buf, want := g.arena.buf, 4*max(train, eval)
	if buf.Len() != want || g.Held() != mirrors+want {
		t.Errorf("Reserve made an arena of %d bytes, Held %d; want %d and %d", buf.Len(), g.Held(), want, mirrors+want)
	}
	ids, es := ends(2, c, 3)
	g.LossGrad(ids, es)
	g.Loss(ids, testutil.Span(1, len(ids)))
	if err := g.Reserve(c.T, c.T); err != nil || g.arena.buf != buf {
		t.Errorf("passes and a Reserve that fit made another arena, or %v", err)
	}

	padded := gpuModel(t, fakeContext(t, newFake()), s.model())
	m := 12*c.T - 2
	_, rows := padded.layout(nil, m, c.T, m, true)
	if !(rows > eval) { // else the evaluation's arena would hold the padded passes whatever Reserve made of m
		t.Fatalf("a training pass of %d rows lays out %d floats and an evaluation %d, want the first larger", m, rows, eval)
	}
	if err := padded.Reserve(m, c.T); err != nil {
		t.Fatal(err)
	}
	arena := padded.arena.buf
	if arena.Len() != 4*rows {
		t.Errorf("Reserve of %d rows in windows of %d made an arena of %d bytes, want %d", m, c.T, arena.Len(), 4*rows)
	}
	whole, half := slices.Repeat([]int{c.T}, 11), slices.Repeat([]int{c.T / 2}, 23)
	short := append([]int{c.T - 1}, slices.Repeat([]int{1}, 11)...)
	for _, lens := range [][]int{whole, half, short} {
		p, _ := conversations(2, c.V, slices.Max(lens), lens)
		padded.LossGradPadded(p)
		if padded.arena.buf != arena {
			t.Errorf("a padded pass of %d windows of %d grew the arena that Reserve made for %d rows in windows of %d",
				len(lens), slices.Max(lens), m, c.T)
		}
	}

	n := 64 * c.T
	_, big := g.layout(nil, n, c.T, n, true)
	d.workingSet = d.allocated - buf.Len() + 4*big - 1
	err := g.Reserve(n, c.T)
	if err == nil || !strings.Contains(err.Error(), "need "+megabytes(4*big)) || !strings.Contains(err.Error(), megabytes(4*big-1)+" free") {
		t.Errorf("Reserve past the free memory: %v, want an error that names the need %s and %s free", err, megabytes(4*big), megabytes(4*big-1))
	}
	if g.arena.buf != buf {
		t.Error("a Reserve that failed changed the arena")
	}
	d.workingSet++
	if err := g.Reserve(n, c.T); err != nil || g.arena.bytes() != 4*big {
		t.Errorf("Reserve at the very free memory: %v, an arena of %d bytes, want %d", err, g.arena.bytes(), 4*big)
	}
	testutil.MustPanicWith(t, "a window past its rows", "gpu: Reserve of", func() { g.Reserve(c.T-1, c.T) })
	testutil.MustPanicWith(t, "a window past T", "gpu: Reserve of", func() { g.Reserve(2*c.T+2, c.T+1) })
	testutil.MustPanicWith(t, "no window", "gpu: Reserve of", func() { g.Reserve(c.T, 0) })
}

// TestPassCopies: what each pass copies where the host does not see the
// device's memory, derivation 6's table (tasks/12b-cuda.md), in float32s for N
// parameters, n rows, k rows scored and a vocabulary of V: every call of a
// pass the weights up, N, and LossesAt before its first batch alone (step 7);
// a training pass its ids, targets, coefficients and orders,
// 1 + 1 + 1 + 2 + 2 a row, or two fewer with RoPE, and down the gradients, N,
// and the n losses. The gradients go up before the first training pass and
// after one that failed, are cleared on the device after ZeroGrad, and stay
// there within an accumulation. RoPE's table goes up once, with NewModel.
func TestPassCopies(t *testing.T) {
	for _, s := range []modelShape{modelShapes[0], ropeModel(t)} {
		t.Run(s.name(s.t), func(t *testing.T) {
			d := newFake()
			c := fakeContext(t, d)
			m := s.model()
			N := 0
			for _, p := range m.Params() {
				N += len(p.W.Data)
			}
			ids, es := ends(2, s.c, s.b)
			windows := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
			rope := s.c.Pos == gpt.PosRoPE
			var g *Model
			copies := func(what string, want []string, f func()) {
				t.Helper()
				d.copies = nil
				if f(); !slices.Equal(d.copies, want) {
					t.Errorf("%s copies %q, want %q", what, d.copies, want)
				}
			}
			num := func(what string, n int) string { return fmt.Sprint(what, " ", n) }
			var table []string
			if rope {
				table = []string{num("up", s.c.T*s.c.D/s.c.Heads)} // T×d_h/2 cos and as many sin
			}
			copies("NewModel", table, func() { g = gpuModel(t, c, m) })

			n := s.b * s.c.T
			training := func(grads ...string) []string {
				want := []string{num("up", N), num("up", n), num("up", n), num("up", n), num("up", 2*n)}
				if !rope {
					want = append(want, num("up", 2*n))
				}
				return slices.Concat(want, grads, []string{num("down", N), num("down", n)})
			}
			train := func() { g.LossGrad(ids, es) }
			copies("the first training pass", training(num("up", N)), train)
			copies("the next of an accumulation", training(), train)
			copies("ZeroGrad", nil, g.ZeroGrad)
			n = s.b * s.t
			copies("Forward", []string{num("up", N), num("up", n), num("down", n*s.c.V)}, func() { g.Forward(windows, s.t) })
			copies("LogitsAt", []string{num("up", N), num("up", n), num("up", 1), num("down", s.c.V)},
				func() { g.LogitsAt(windows, s.t, []int{n - 1}) })
			copies("LossesAt", []string{num("up", N), num("up", s.c.T), num("up", 1), num("up", 1), num("down", 1)},
				func() { g.LossesAt(ids, []int{1}, 1) })
			// Every position of a longer text at the stride 1: a window a
			// position past the first, more than one batch of them.
			text := testutil.RandomText(tensor.NewRNG(3), 3*s.c.EvalWindows(s.c.T), s.c.V)
			pos := make([]int, len(text)-1)
			for i := range pos {
				pos[i] = i + 1
			}
			var batches []string
			var bt gpt.Batch
			for b := range s.c.Batches(&bt, text, pos, 1) {
				batches = append(batches, num("up", len(b.IDs)), num("up", len(b.Rows)), num("up", len(b.Targets)), num("down", len(b.Rows)))
			}
			if len(batches) < 2*4 {
				t.Fatalf("%d positions at the stride 1 make %d batches, want at least 2", len(pos), len(batches)/4)
			}
			many := slices.Concat([]string{num("up", N)}, batches)
			copies("LossesAt of several batches", many, func() { g.LossesAt(text, pos, 1) })
			copies("the next LossesAt", many, func() { g.LossesAt(text, pos, 1) })
			n = s.b * s.c.T
			copies("the training pass after ZeroGrad", training(num("zero", N)), train)

			d.fails = errors.New("lost")
			testutil.MustPanicWith(t, "a pass on a lost device", "gpu: a pass of the model failed: lost", train)
			d.fails = nil
			copies("the training pass after a failed one", training(num("up", N)), train)
			copies("the next one", training(), train)
		})
	}
}

// TestDispatchRanges: a kernel's method gives the device the grid of its
// kernel and, for each operand, the bytes that the kernel reads or writes:
// a dense matrix whole, from its offset; a matrix of MatMul from its first
// entry to its last, strides and batch included; and the whole buffers of a
// column sum, whose table holds the offsets.
func TestDispatchRanges(t *testing.T) {
	d := newFake()
	c := fakeContext(t, d)
	buf := c.NewBuffer(4 * 1000)
	b := c.Begin()
	c.Add(b, Dense(buf, 700, 3, 100), Dense(buf, 7, 3, 100), Dense(buf, 350, 3, 100))
	wide := Mat{Buf: buf, Off: 5, Rows: 2, Cols: 3, LD: 10, N1: 2, S1: 40, N2: 1} // its last entry is 5 + 40 + 10 + 2
	c.MatMul(b, repeat(Dense(buf, 900, 2, 2), 2, 4), wide, false, repeat(Dense(buf, 100, 3, 2), 2, 6), false, 1, 0)
	c.ColSums(b, Dense(buf, 0, 1, 33), Dense(buf, 100, 2, 33))
	all := rangeOf(buf, 0, 4000)
	for i, want := range []fakeDispatch{
		{"add", [3]int{2, 1, 1}, [3]int{256, 1, 1}, []argument{rangeOf(buf, 28, 1200), rangeOf(buf, 1400, 1200), rangeOf(buf, 2800, 1200)}},
		{theMetalTile.name(), [3]int{1, 1, 2}, [3]int{64, 1, 1}, []argument{rangeOf(buf, 20, 4*53), rangeOf(buf, 400, 48), rangeOf(buf, 3600, 32)}},
		{"col_sums", [3]int{2, 1, 1}, [3]int{32, 1, 1}, []argument{all, all, all}},
	} {
		got := d.dispatches[i]
		if got.kernel != want.kernel || got.groups != want.groups || got.threads != want.threads {
			t.Errorf("dispatch %d: %s on %v groups of %v threads, want %s on %v of %v", i, got.kernel, got.groups, got.threads, want.kernel, want.groups, want.threads)
		}
		if ranges := got.args[:len(want.args)]; !slices.Equal(ranges, want.args) {
			t.Errorf("%s: the ranges are %v, want %v", want.kernel, ranges, want.args)
		}
	}
}

// repeat is n matrices like the dense m, one every s float32s.
func repeat(m Mat, n, s int) Mat {
	m.N1, m.S1 = n, s
	return m
}

// TestArenaGrows: the arena's buffer serves every pass that fits in it, one
// of its very size too, and a larger pass takes its place with a larger one,
// so that the model holds three buffers: the weights, the gradients and the
// arena, and the locks of the two mirrors' host sides.
func TestArenaGrows(t *testing.T) {
	s := modelShapes[0]
	d := newFake()
	g := gpuModel(t, fakeContext(t, d), s.model())
	windows := testutil.RandomText(tensor.NewRNG(2), 3*s.t, s.c.V)
	forward := func(n int) *Buffer {
		g.Forward(windows[:n*s.t], s.t)
		return g.arena.buf
	}
	two := forward(2)
	if _, n := g.layout(nil, 2*s.t, s.t, 2*s.t, false); two.Len() != 4*n {
		t.Errorf("a pass of %d float32s made a buffer of %d bytes", n, two.Len())
	}
	if forward(2) != two || forward(1) != two {
		t.Error("a pass that fits in the arena made another buffer")
	}
	if three := forward(3); three == two || three.Len() <= two.Len() {
		t.Error("a larger pass did not make a larger buffer")
	}
	if d.held != 3 || d.locked != 2 {
		t.Errorf("the model holds %d buffers and %d locks, want 3 and 2", d.held, d.locked)
	}
}

// TestEmptyCopies: a copy of nothing never reaches the device.
func TestEmptyCopies(t *testing.T) {
	d := newFake()
	c := fakeContext(t, d)
	x := Dense(c.NewBuffer(4), 0, 1, 1)
	none := Dense(x.Buf, 0, 1, 0)
	b := c.Begin()
	b.Upload(none, nil)
	b.UploadIDs(none, nil)
	b.Zero(none)
	c.Add(b, x, x, x)
	b.Download(nil, none)
	end(t, b)
	if len(d.copies) > 0 {
		t.Errorf("copies of nothing gave the device %q", d.copies)
	}
}
