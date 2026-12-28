package metal

import (
	"fmt"
	"math"
	"runtime"
	"testing"
	"time"
	"weak"

	"tolk/internal/testutil"
)

// guard is the float32s of canaries before and after the data of a guarded
// buffer: 256 bytes on each side, so that the data starts at a multiple of 16
// bytes, as a float4 needs.
const guard = 64

// canary is the word that surrounds the data of a guarded buffer: a NaN that
// no test kernel writes.
const canary = 0x7fc0ca11

// guarded is a buffer of n float32s of data between two runs of canaries
// (D13): a kernel that writes past its data, before or after, overwrites
// one.
type guarded struct {
	*Buffer
	n int
}

// newGuarded returns a guarded buffer of n float32s, zeroed. At t's end it
// checks that every canary survived, and releases the buffer: so the canaries
// of every buffer that a test's kernels write are checked after the last of
// them.
func newGuarded(t testing.TB, d *Device, n int) guarded {
	t.Helper()
	g := guarded{d.NewBuffer(4 * (n + 2*guard)), n}
	u := g.Uint32s()
	for i := range guard {
		u[i], u[guard+n+i] = canary, canary
	}
	t.Cleanup(func() {
		for _, i := range []int{0, guard + n} {
			for j, w := range u[i : i+guard] {
				if w != canary {
					t.Errorf("a canary of a buffer of %d float32s, at %d, is %#x", n, i+j-guard, w)
				}
			}
		}
		g.Release()
	})
	return g
}

// arg is the guarded buffer's data as a kernel's argument.
func (g guarded) arg() Arg { return Buf(g.Buffer, 4*guard, 4*g.n) }

// floats and words view the guarded buffer's data.
func (g guarded) floats() []float32 { return g.Floats()[guard : guard+g.n] }
func (g guarded) words() []uint32   { return g.Uint32s()[guard : guard+g.n] }

// line is a dispatch of n threads in a line, in threadgroups of w threads:
// the last threadgroup runs past n when w does not divide it, and the kernel
// bounds its indices.
func line(n, w int) (groups, threads [3]int) {
	return [3]int{(n + w - 1) / w, 1, 1}, [3]int{w, 1, 1}
}

// end ends the batch b, and fails t with its error.
func end(t testing.TB, b *Batch) time.Duration {
	t.Helper()
	gpu, err := b.End()
	if err != nil {
		t.Fatal(err)
	}
	return gpu
}

// TestVectorAdd: a kernel reads and writes Go's own memory (D4). The CPU
// writes a and b after NewBuffer, the GPU adds them into c, and the CPU reads
// c, with no copy either way. n = 1,000 is not a multiple of a threadgroup's
// 256, so the last threadgroup runs past the data: the kernel bounds it, and
// the canaries hold. A second batch sees what the CPU wrote after the first.
func TestVectorAdd(t *testing.T) {
	d := device(t)
	p := kernel(t, "add")
	const n = 1000
	a, b, c := newGuarded(t, d, n), newGuarded(t, d, n), newGuarded(t, d, n)
	for i := range n {
		a.floats()[i], b.floats()[i] = float32(i), float32(2*i)
	}
	groups, threads := line(n, 256)
	for _, half := range []bool{false, true} {
		if half {
			for i := range n {
				b.floats()[i] = float32(i) / 2
			}
		}
		batch := d.Begin()
		batch.Dispatch(p, groups, threads, a.arg(), b.arg(), c.arg(), Bytes(uint32(n)))
		end(t, batch)
		for i, got := range c.floats() {
			if want := float32(i) + b.floats()[i]; got != want {
				t.Fatalf("b halved %v: c[%d] = %v, want %v", half, i, got, want)
			}
		}
	}
}

// TestBytes: a kernel reads the constants of Bytes field by field, as Go laid
// them out: a uint32, an int32, a float32, an array and a struct inside the
// struct.
func TestBytes(t *testing.T) {
	d := device(t)
	p := kernel(t, "params")
	type inner struct {
		X float32
		Y uint32
	}
	v := struct {
		A uint32
		B int32
		C float32
		D [3]uint32
		E inner
	}{7, -2, 1.5, [3]uint32{10, 11, 12}, inner{-0.25, 1 << 31}}
	out := newGuarded(t, d, 8)
	b := d.Begin()
	b.Dispatch(p, [3]int{1, 1, 1}, [3]int{32, 1, 1}, out.arg(), Bytes(v))
	end(t, b)
	want := []uint32{7, 0xfffffffe, math.Float32bits(1.5), 10, 11, 12, math.Float32bits(-0.25), 1 << 31}
	for i, w := range out.words() {
		if w != want[i] {
			t.Errorf("word %d = %#x, want %#x", i, w, want[i])
		}
	}
}

// TestBytesChecks: Bytes refuses, before Metal sees it (D2), a value with a
// field whose size or alignment could differ in MSL, and one of 0 bytes or
// more than 4 KiB, which setBytes does not take. It takes 4 KiB.
func TestBytesChecks(t *testing.T) {
	device(t)
	for _, c := range []struct {
		what   string
		v      any
		prefix string
	}{
		{"an int", struct{ N int }{1}, "metal: Bytes of struct { N int }: want"},
		{"a uint8 before a uint32", struct {
			A uint8
			B uint32
		}{}, "metal: Bytes of struct { A uint8; B uint32 }: want"},
		{"a float64 in an array", [2]float64{}, "metal: Bytes of [2]float64: want"},
		{"a pointer", &struct{ N uint32 }{}, "metal: Bytes of *struct { N uint32 }: want"},
		{"a slice", []uint32{1}, "metal: Bytes of []uint32: want"},
		{"nil", nil, "metal: Bytes of <nil>: want"},
		{"an empty struct", struct{}{}, "metal: Bytes of 0 bytes"},
		{"4 KiB and 4 bytes", [1025]uint32{}, "metal: Bytes of 4100 bytes"},
	} {
		testutil.MustPanicWith(t, "Bytes of "+c.what, c.prefix, func() { Bytes(c.v) })
	}
	if n := len(Bytes([1024]float32{}).bytes); n != 4096 {
		t.Errorf("Bytes of 4 KiB gave %d bytes", n)
	}
}

// TestBufChecks: Buf refuses, before Metal sees them (D2), a range that
// begins before its buffer, is empty, or ends past it, and an offset that
// is not a multiple of 4. A range that ends at the buffer's end is fine.
func TestBufChecks(t *testing.T) {
	d := device(t)
	b := d.NewBuffer(64)
	defer b.Release()
	for _, r := range [][2]int{{-4, 4}, {0, 0}, {0, -4}, {0, 68}, {64, 4}, {60, 8}, {4, math.MaxInt}} {
		testutil.MustPanicWith(t, fmt.Sprintf("Buf(b, %d, %d)", r[0], r[1]), "metal: the range",
			func() { Buf(b, r[0], r[1]) })
	}
	testutil.MustPanicWith(t, "Buf(b, 2, 4)", "metal: an offset of 2 bytes, not a multiple of 4",
		func() { Buf(b, 2, 4) })
	for _, r := range [][2]int{{0, 64}, {60, 4}, {4, 1}} {
		if a := Buf(b, r[0], r[1]); a.buf != b || a.off != r[0] {
			t.Errorf("Buf(b, %d, %d) = %+v", r[0], r[1], a)
		}
	}
}

// TestDispatchChecks: Dispatch refuses, before Metal sees them (D2), each
// thing that Metal would abort on: a dimension below 1, more threads in a
// threadgroup than the pipeline allows, more than 31 arguments, an Arg of
// its zero value, and a pipeline or a buffer after its Release. Since nothing was sent, the batch
// then runs its one good dispatch, at the limits: the pipeline's MaxThreads
// threads and 31 arguments. After End, the batch refuses Dispatch and End.
func TestDispatchChecks(t *testing.T) {
	d := device(t)
	p := kernel(t, "inc")
	const n = 256
	x := newGuarded(t, d, n)
	released := d.NewBuffer(4 * n)
	released.Release()
	l, err := testLibrary()
	if err != nil {
		t.Fatal(err)
	}
	q, err := l.Pipeline("inc")
	if err != nil {
		t.Fatal(err)
	}
	q.Release()
	one, w := [3]int{1, 1, 1}, [3]int{n, 1, 1}
	many := make([]Arg, 32)
	for i := range many {
		many[i] = x.arg()
	}
	b := d.Begin()
	for _, c := range []struct {
		what            string
		p               *Pipeline
		groups, threads [3]int
		args            []Arg
		prefix          string
	}{
		{"no threadgroups", p, [3]int{0, 1, 1}, w, nil, "metal: a dispatch of [0 1 1] threadgroups of [256 1 1] threads"},
		{"a depth of −1", p, [3]int{1, 1, -1}, w, nil, "metal: a dispatch of [1 1 -1] threadgroups"},
		{"threadgroups of no threads", p, one, [3]int{32, 0, 1}, nil, "metal: a dispatch of [1 1 1] threadgroups of [32 0 1] threads"},
		{"one thread too many", p, one, [3]int{p.MaxThreads() + 1, 1, 1}, nil,
			fmt.Sprintf("metal: threadgroups of [%d 1 1] threads for inc, more than its %d", p.MaxThreads()+1, p.MaxThreads())},
		{"32×32×2 threads", p, one, [3]int{32, 32, 2}, nil, "metal: threadgroups of [32 32 2] threads for inc"},
		{"2³²×2³²×1 threads, whose product overflows to 0", p, one, [3]int{1 << 32, 1 << 32, 1}, nil,
			"metal: threadgroups of [4294967296 4294967296 1] threads for inc"},
		{"32 arguments", p, one, w, many, "metal: 32 arguments to inc, more than 31"},
		{"an Arg of its zero value", p, one, w, []Arg{x.arg(), {}}, "metal: an argument that neither Buf nor Bytes made"},
		{"a released buffer", p, one, w, []Arg{Buf(x.Buffer, 0, 4), Buf(released, 0, 4)}, "metal: a buffer used after its Release"},
		{"a released pipeline", q, one, w, nil, "metal: a pipeline used after its Release"},
	} {
		testutil.MustPanicWith(t, "Dispatch with "+c.what, c.prefix, func() { b.Dispatch(c.p, c.groups, c.threads, c.args...) })
	}
	b.Dispatch(p, one, [3]int{p.MaxThreads(), 1, 1}, append([]Arg{x.arg(), Bytes(uint32(n))}, many[:29]...)...)
	end(t, b)
	for i, v := range x.floats() {
		if v != 1 {
			t.Fatalf("x[%d] = %v after the one good dispatch, want 1", i, v)
		}
	}
	testutil.MustPanicWith(t, "Dispatch after End", "metal: a batch used after its End",
		func() { b.Dispatch(p, one, w, x.arg(), Bytes(uint32(n))) })
	testutil.MustPanicWith(t, "End twice", "metal: a batch used after its End", func() { b.End() })
}

// TestOrder: 1,000 dispatches in one batch, each adding 1 to the same 2^20
// float32s, give 1,000 in every entry: each dispatch runs after the one
// before and sees its writes, as a serial encoder promises (D9, derivation
// 3). A dispatch over 4 MiB takes longer than the next one's start, so
// dispatches that overlapped would lose additions.
func TestOrder(t *testing.T) {
	d := device(t)
	p := kernel(t, "inc")
	const n, k = 1 << 20, 1000
	x := newGuarded(t, d, n)
	groups, threads := line(n, 256)
	b := d.Begin()
	for range k {
		b.Dispatch(p, groups, threads, x.arg(), Bytes(uint32(n)))
	}
	gpu := end(t, b)
	t.Logf("%d dispatches over %d float32s: %v of the GPU's time", k, n, gpu)
	for i, v := range x.floats() {
		if v != k {
			t.Fatalf("x[%d] = %v, want %d", i, v, k)
		}
	}
}

// TestBatchScope: a batch is a pool's scope (D4): Begin locks the goroutine
// to its OS thread, and End's pop unlocks it.
func TestBatchScope(t *testing.T) {
	d := device(t)
	if locked() {
		t.Fatal("the test's goroutine is locked before any batch")
	}
	b := d.Begin()
	if !locked() {
		t.Error("in a batch: not locked")
	}
	end(t, b)
	if locked() {
		t.Error("after End: still locked")
	}
}

// TestBatchKeepsBuffers: a batch keeps every buffer it has bound until End,
// though the caller releases the buffer and drops it in the middle of the
// batch: the kernel writes into its memory only at End. A weak pointer says
// whether the collector could free the buffer. It cannot before End, and can
// after it, since the batch then lets its buffers go.
func TestBatchKeepsBuffers(t *testing.T) {
	d := device(t)
	p := kernel(t, "inc")
	const n = 1024
	b := d.Begin()
	var w weak.Pointer[Buffer]
	func() {
		x := d.NewBuffer(4 * n)
		groups, threads := line(n, 256)
		b.Dispatch(p, groups, threads, Buf(x, 0, 4*n), Bytes(uint32(n)))
		x.Release()
		w = weak.Make(x)
	}()
	runtime.GC()
	if w.Value() == nil {
		t.Fatal("a buffer was collected in the middle of its batch")
	}
	end(t, b)
	if x := w.Value(); x == nil || x.Floats()[n-1] != 1 {
		t.Fatal("the kernel's write did not reach the buffer")
	}
	runtime.GC()
	if w.Value() != nil {
		t.Error("after End, the batch still keeps its buffer")
	}
	runtime.KeepAlive(b) // the batch outlives the check, so it is End that let go
}

// TestGPUTime: End's GPU time is at most the wall time of End, which commits
// the batch and waits for it. It is at least the time that a copy of 16 MiB
// into another 16 MiB takes at 200 GB/s, twice the 100 GB/s of the M3's
// memory (derivation 4), so it is in seconds, not in some smaller unit.
func TestGPUTime(t *testing.T) {
	d := device(t)
	p := kernel(t, "copy4")
	const n = 4 << 20 // float32s
	src, dst := newGuarded(t, d, n), newGuarded(t, d, n)
	b := d.Begin()
	groups, threads := line(n/4, 256)
	b.Dispatch(p, groups, threads, src.arg(), dst.arg(), Bytes(uint32(n/4)))
	start := time.Now()
	gpu := end(t, b)
	wall := time.Since(start)
	least := time.Duration(2*4*n) * time.Second / 200e9
	t.Logf("a copy of 16 MiB: %v of the GPU's time, %v of End's", gpu, wall)
	if !(least <= gpu && gpu <= wall) {
		t.Errorf("the GPU's time is %v, want from %v to End's %v", gpu, least, wall)
	}
}

// TestRoofline measures the M3's GPU (derivation 4), each number the best of
// 10 batches by the GPU's time:
//   - its peak, from 16 independent chains of FMAs in each of 2^20 threads,
//     1,024 FMAs long;
//   - its bandwidth, from a copy of 256 MiB into another 256 MiB, which reads
//     and writes 512 MiB.
//
// The ridge, peak / bandwidth, is the arithmetic intensity at which a kernel
// stops being bound by memory. Every chain ends at 32 and the copy equals its
// source, so both kernels did the work they are timed for.
func TestRoofline(t *testing.T) {
	testutil.Experiment(t)
	d := device(t)
	best := func(dispatch func(b *Batch)) time.Duration {
		least := time.Duration(math.MaxInt64)
		for range 10 {
			b := d.Begin()
			dispatch(b)
			least = min(least, end(t, b))
		}
		return least
	}

	const threads, iters = 1 << 20, 1 << 10
	peak := kernel(t, "peak")
	out := newGuarded(t, d, threads)
	params := Bytes(struct {
		N, Iters uint32
		X, Y     float32
	}{threads, iters, 0.5, 1})
	g, w := line(threads, 256)
	gpu := best(func(b *Batch) { b.Dispatch(peak, g, w, out.arg(), params) })
	flops := 2 * 16 * float64(threads) * iters / gpu.Seconds()
	for i, v := range out.floats() {
		if v != 32 {
			t.Fatalf("the chains of thread %d sum to %v, want 32", i, v)
		}
	}

	const n = 256 << 20 / 4 // float32s
	copy4 := kernel(t, "copy4")
	src, dst := newGuarded(t, d, n), newGuarded(t, d, n)
	for i := range n {
		src.floats()[i] = float32(i)
	}
	g, w = line(n/4, 256)
	gpu = best(func(b *Batch) { b.Dispatch(copy4, g, w, src.arg(), dst.arg(), Bytes(uint32(n/4))) })
	bandwidth := 2 * 4 * n / gpu.Seconds()
	for i, v := range dst.floats() {
		if v != float32(i) {
			t.Fatalf("dst[%d] = %v, want %d", i, v, i)
		}
	}
	t.Logf("peak %.0f GFLOPS, bandwidth %.1f GB/s, ridge %.1f FLOPs a byte",
		flops/1e9, bandwidth/1e9, flops/bandwidth)
}

// BenchmarkBatch: a batch's round trip, and the cost of a dispatch in a batch
// of 1 to 1,000: Begin, n dispatches of inc over 32 float32s, End. The
// prototype measured a round trip of 129 µs, and 21, 4.5 and 3.0 µs a
// dispatch in batches of 10, 100 and 1,000 (Reference values).
func BenchmarkBatch(b *testing.B) {
	d := device(b)
	p := kernel(b, "inc")
	x := newGuarded(b, d, 32)
	for _, n := range []int{0, 1, 10, 100, 1000} {
		b.Run(fmt.Sprintf("dispatches=%d", n), func(b *testing.B) {
			for b.Loop() {
				batch := d.Begin()
				for range n {
					batch.Dispatch(p, [3]int{1, 1, 1}, [3]int{32, 1, 1}, x.arg(), Bytes(uint32(32)))
				}
				end(b, batch)
			}
			if n > 0 {
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*n), "ns/dispatch")
			}
		})
	}
}
