package cuda

import (
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"tolk/internal/testutil"
)

// fakeKernel is a kernel of the fake's device, with the fake's parameters:
// two pointers and 16 bytes of constants.
func fakeKernel(t *testing.T, f *fake, d *Device) *Kernel {
	t.Helper()
	m, err := d.Compile("k")
	if err != nil {
		t.Fatal(err)
	}
	k, err := m.Kernel("k")
	if err != nil {
		t.Fatal(err)
	}
	f.calls = nil
	return k
}

// fakeBuffer is a buffer of n bytes of the fake's device.
func fakeBuffer(t *testing.T, d *Device, n int) *Buffer {
	t.Helper()
	b, err := d.NewBuffer(n)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// TestBatch: a batch's calls in order on the stream, between its two events;
// the copies' and the zero's places and lengths; the launch's dimensions and
// values; the GPU's time.
func TestBatch(t *testing.T) {
	f := newFake(t)
	d := f.open()
	k := fakeKernel(t, f, d)
	x, y := fakeBuffer(t, d, 64), fakeBuffer(t, d, 64)
	f.calls = nil
	in, ids, out := []float32{1, 2}, []uint32{3}, make([]float32, 4)
	b := d.Begin()
	b.Upload(x, 8, in)
	b.UploadIDs(x, 16, ids)
	b.Zero(y, 4, 12)
	b.Launch(k, [3]int{3, 2, 1}, [3]int{32, 4, 2}, Buf(x, 0, 64), Buf(y, 4, 60), Bytes([4]float32{1, 2, 3, 4}))
	b.Launch(k, [3]int{1, 1, 1}, [3]int{1, 1, 1}, Buf(y, 0, 4), Buf(x, 0, 4), Bytes([4]uint32{}))
	b.Download(out, y, 4)
	gpu, err := b.End()
	if err != nil || gpu != 1500*time.Microsecond {
		t.Errorf("End = %v, %v, want 1.5ms", gpu, err)
	}
	want := []string{"cuCtxSetCurrent", "cuEventRecord", "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2",
		"cuMemsetD8Async", "cuLaunchKernel", "cuLaunchKernel", "cuMemcpyDtoHAsync_v2",
		"cuEventRecord", "cuStreamSynchronize", "cuEventElapsedTime_v2"}
	if !slices.Equal(f.calls, want) {
		t.Errorf("calls\n%q, want\n%q", f.calls, want)
	}
	for sym, want := range map[string][]uintptr{
		"cuMemcpyHtoDAsync_v2": {x.ptr + 16, uintptr(unsafe.Pointer(&ids[0])), 4, d.stream},
		"cuMemsetD8Async":      {y.ptr + 4, 0, 12, d.stream},
		"cuMemcpyDtoHAsync_v2": {uintptr(unsafe.Pointer(&out[0])), y.ptr + 4, 16, d.stream},
	} {
		if !slices.Equal(f.last[sym], want) {
			t.Errorf("%s(%#x), want %#x", sym, f.last[sym], want)
		}
	}
	launch := func() []uintptr { return f.last["cuLaunchKernel"][:9] }
	if want := []uintptr{k.fn, 1, 1, 1, 1, 1, 1, 0, d.stream}; !slices.Equal(launch(), want) {
		t.Errorf("the last launch %#x, want %#x", launch(), want)
	}
	if !slices.Equal(f.values[0], u64(y.ptr)) || !slices.Equal(f.values[1], u64(x.ptr)) || !slices.Equal(f.values[2], make([]byte, 16)) {
		t.Errorf("the last launch's values % x", f.values)
	}
	b = d.Begin() // the batch before has let the device go
	b.Launch(k, [3]int{3, 2, 1}, [3]int{32, 4, 2}, Buf(x, 0, 64), Buf(y, 4, 60), Bytes([4]float32{1, 2, 3, 4}))
	b.End()
	if want := []uintptr{k.fn, 3, 2, 1, 32, 4, 2, 0, d.stream}; !slices.Equal(launch(), want) {
		t.Errorf("a launch %#x, want %#x", launch(), want)
	}
	if !slices.Equal(f.values[1], u64(y.ptr+4)) || !slices.Equal(f.values[2], []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40}) {
		t.Errorf("a launch's values % x", f.values)
	}
	f.params = nil
	k0 := fakeKernel(t, f, d)
	b = d.Begin()
	b.Launch(k0, [3]int{1, 1, 1}, [3]int{1, 1, 1})
	b.End()
	if a := f.last["cuLaunchKernel"]; !slices.Contains(f.calls, "cuLaunchKernel") || a[9] != 0 || len(f.values) != 0 {
		t.Errorf("a launch without arguments: %#x, % x", a, f.values)
	}
	f.calls = nil
	b = d.Begin()
	b.Download(out, y, 0) // a download needs no launch here
	b.End()
	if !slices.Contains(f.calls, "cuMemcpyDtoHAsync_v2") {
		t.Errorf("a download alone: calls %q", f.calls)
	}
}

// TestBatchErrors: a batch's first error comes back from End, and nothing is
// enqueued after it, but End still waits for the stream; a wait's own error;
// the GPU's time unread.
func TestBatchErrors(t *testing.T) {
	f := newFake(t)
	d := f.open()
	k := fakeKernel(t, f, d)
	x := fakeBuffer(t, d, 64)
	args := []Arg{Buf(x, 0, 4), Buf(x, 4, 4), Bytes([4]uint32{})}
	for _, c := range []struct {
		sym, want string
		after     []string
	}{
		{"cuLaunchKernel", "cuda: cuLaunchKernel: CUDA_ERROR_ILLEGAL_ADDRESS", []string{"cuStreamSynchronize"}},
		{"cuMemcpyDtoHAsync_v2", "cuda: cuMemcpyDtoHAsync_v2: CUDA_ERROR_ILLEGAL_ADDRESS", []string{"cuStreamSynchronize"}},
		{"cuStreamSynchronize", "cuda: cuStreamSynchronize: CUDA_ERROR_ILLEGAL_ADDRESS", nil},
		{"cuEventElapsedTime_v2", "cuda: cuEventElapsedTime_v2: CUDA_ERROR_ILLEGAL_ADDRESS", nil},
		{"cuCtxSetCurrent", "cuda: cuCtxSetCurrent: CUDA_ERROR_ILLEGAL_ADDRESS", []string{"cuStreamSynchronize"}},
	} {
		f.fail, f.calls = map[string]int{c.sym: 700}, nil
		b := d.Begin()
		b.Upload(x, 0, []float32{1})
		b.Launch(k, [3]int{1, 1, 1}, [3]int{1, 1, 1}, args...)
		b.Download(make([]float32, 1), x, 0)
		gpu, err := b.End()
		if gpu != 0 || err == nil || err.Error() != c.want {
			t.Errorf("%s: %v, %v, want %q", c.sym, gpu, err, c.want)
		}
		i := slices.Index(f.calls, c.sym)
		if c.after != nil && !slices.Equal(f.calls[i+1:], c.after) {
			t.Errorf("%s: calls after it %q, want %q", c.sym, f.calls[i+1:], c.after)
		}
	}
}

// TestBatchChecks: every rule of a batch panics with its message before the
// driver sees the call.
func TestBatchChecks(t *testing.T) {
	f := newFake(t)
	d := f.open()
	k := fakeKernel(t, f, d)
	x := fakeBuffer(t, d, 64)
	args := []Arg{Buf(x, 0, 4), Buf(x, 4, 4), Bytes([4]uint32{})}
	one := [3]int{1, 1, 1}
	dead := fakeBuffer(t, d, 64)
	dead.Release()
	stale := fakeBuffer(t, d, 64)
	staleArg := Buf(stale, 0, 4)
	stale.Release()
	m, _ := d.Compile("k")
	gone, _ := m.Kernel("k")
	m.Release()
	for _, c := range []struct {
		what, want string
		f          func(b *Batch)
	}{
		{"a grid of 0", "cuda: a launch of [0 1 1] blocks", func(b *Batch) { b.Launch(k, [3]int{0, 1, 1}, one, args...) }},
		{"a block of 0", "cuda: a launch of [1 1 1] blocks of [1 1 0]", func(b *Batch) { b.Launch(k, one, [3]int{1, 1, 0}, args...) }},
		{"a block past x", "cuda: blocks of [1025 1 1] threads, past the card's", func(b *Batch) { b.Launch(k, one, [3]int{1025, 1, 1}, args...) }},
		{"a block past z", "cuda: blocks of [1 1 65] threads, past the card's", func(b *Batch) { b.Launch(k, one, [3]int{1, 1, 65}, args...) }},
		{"a block past its threads", "cuda: blocks of [32 33 1] threads for k, more than its 1024", func(b *Batch) { b.Launch(k, one, [3]int{32, 33, 1}, args...) }},
		{"a block past its threads by z", "cuda: blocks of [32 16 3] threads for k", func(b *Batch) { b.Launch(k, one, [3]int{32, 16, 3}, args...) }},
		{"a grid past x", "cuda: a grid of [2147483648 1 1] blocks", func(b *Batch) { b.Launch(k, [3]int{1 << 31, 1, 1}, one, args...) }},
		{"a grid past y", "cuda: a grid of [1 65536 1] blocks", func(b *Batch) { b.Launch(k, [3]int{1, 65536, 1}, one, args...) }},
		{"a grid past z", "cuda: a grid of [1 1 65536] blocks", func(b *Batch) { b.Launch(k, [3]int{1, 1, 65536}, one, args...) }},
		{"too few arguments", "cuda: 2 arguments to k, which has 3 parameters", func(b *Batch) { b.Launch(k, one, one, args[:2]...) }},
		{"an argument's size", "cuda: argument 2 of k has 8 bytes, its parameter 16", func(b *Batch) { b.Launch(k, one, one, args[0], args[1], Bytes([2]uint32{})) }},
		{"a pointer by value", "cuda: argument 2 of k has 8 bytes", func(b *Batch) { b.Launch(k, one, one, args[0], args[1], args[0]) }},
		{"an empty argument", "cuda: an argument that neither Buf nor Bytes made", func(b *Batch) { b.Launch(k, one, one, args[0], args[1], Arg{}) }},
		{"a released buffer", "cuda: a buffer used after its Release", func(b *Batch) { b.Launch(k, one, one, Buf(dead, 0, 4), args[1], args[2]) }},
		{"a buffer released after its Buf", "cuda: a buffer used after its Release", func(b *Batch) { b.Launch(k, one, one, staleArg, args[1], args[2]) }},
		{"a released module", "cuda: a kernel of a released module", func(b *Batch) { b.Launch(gone, one, one, args...) }},
		{"an upload after a launch", "cuda: an upload after a launch of the batch", func(b *Batch) {
			b.Launch(k, one, one, args...)
			b.Upload(x, 0, []float32{1})
		}},
		{"a zero after a download", "cuda: an upload after a download of the batch", func(b *Batch) {
			b.Download(make([]float32, 1), x, 0)
			b.Zero(x, 0, 4)
		}},
		{"a launch after a download", "cuda: a launch after a download of the batch", func(b *Batch) {
			b.Download(make([]float32, 1), x, 0)
			b.Launch(k, one, one, args...)
		}},
		{"an empty upload", "cuda: the range [0, 0+0)", func(b *Batch) { b.Upload(x, 0, nil) }},
		{"an upload past", "cuda: the range [60, 60+8) of a buffer of 64 bytes", func(b *Batch) { b.UploadIDs(x, 60, []uint32{1, 2}) }},
		{"an upload before", "cuda: the range [-4, -4+4)", func(b *Batch) { b.Upload(x, -4, []float32{1}) }},
		{"an upload at 2", "cuda: an offset of 2 bytes", func(b *Batch) { b.Upload(x, 2, []float32{1}) }},
		{"a zero past", "cuda: the range [0, 0+65)", func(b *Batch) { b.Zero(x, 0, 65) }},
		{"a download past", "cuda: the range [4, 4+64)", func(b *Batch) { b.Download(make([]float32, 16), x, 4) }},
		{"a released download", "cuda: a buffer used after its Release", func(b *Batch) { b.Download(make([]float32, 1), dead, 0) }},
	} {
		f.calls = nil
		b := d.Begin()
		testutil.MustPanicWith(t, c.what, c.want, func() { c.f(b) })
		if slices.ContainsFunc(f.calls, func(s string) bool { return s == "cuLaunchKernel" && !strings.Contains(c.what, "after") }) {
			t.Errorf("%s: the driver saw the launch: %q", c.what, f.calls)
		}
		b.End()
	}
	b := d.Begin()
	b.End()
	testutil.MustPanicWith(t, "End twice", "cuda: a batch used after its End", func() { b.End() })
	testutil.MustPanicWith(t, "an upload after End", "cuda: a batch used after its End", func() { b.Upload(x, 0, []float32{1}) })
	b = d.Begin() // no panic above has kept the device
	b.End()
}
