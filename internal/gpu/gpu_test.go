package gpu

import (
	"errors"
	"testing"
	"time"
	"unsafe"

	"tolk/internal/testutil"
)

// testContext returns the package's Context, and skips t where there is no
// GPU (D3), as tests without data skip, unless LLM_GPU_REQUIRED=1
// (testutil.GPURequired). Any other error, such as a kernel that does not
// compile, fails t.
func testContext(t testing.TB) *Context {
	t.Helper()
	c, err := New()
	if errors.Is(err, ErrNoDevice) {
		testutil.GPURequired(t, err)
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// pipelineOf is the kernel name of lib, which t's cleanup releases.
func pipelineOf(t testing.TB, lib library, name string) pipeline {
	t.Helper()
	p, err := lib.pipeline(name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(p.Release)
	return p
}

// onCard reports whether c's device is a card, CUDA's: one that keeps
// subnormals, whose functions err as NVIDIA documents, and whose launches
// start as they are recorded (tasks/12b-cuda.md).
func onCard(c *Context) bool {
	_, ok := c.dev.(cudaDevice)
	return ok
}

// ownKernel is the kernel name of a test's own source for c's device: msl,
// in Metal's language, or cu, in CUDA C. t's cleanup releases it.
func ownKernel(t testing.TB, c *Context, name, msl, cu string) pipeline {
	t.Helper()
	if onCard(c) {
		return pipelineOf(t, compileCU(t, c, cu), name)
	}
	return pipelineOf(t, compileMSL(t, c, msl), name)
}

// testBuffer is a buffer of the device and the host's side of it, its
// float32s host and, over the same memory, its uint32s u. begin uploads it
// and finish downloads it, whole, so that a test reads and writes the host's
// side alone, whatever the device (D12 of tasks/12b-cuda.md).
type testBuffer struct {
	mirror
	u []uint32
}

// newTestBuffer returns a testBuffer of n float32s, zeroed, which t's cleanup
// releases.
func newTestBuffer(t testing.TB, c *Context, n int) *testBuffer {
	m, err := c.newMirror(n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.release)
	return &testBuffer{m, unsafe.Slice((*uint32)(unsafe.Pointer(&m.host[0])), n)}
}

// whole is the buffer as a kernel's argument.
func (m *testBuffer) whole() argument { return rangeOf(m.buf, 0, m.buf.Len()) }

// begin begins a batch that uploads each buffer of bs, as uint32s, since a
// batch checks the indices that it uploaded as such.
func begin(c *Context, bs ...*testBuffer) *Batch {
	b := c.Begin()
	for _, m := range bs {
		b.UploadIDs(m.all(), m.u)
	}
	return b
}

// finish downloads each buffer of bs, if the batch b has dispatched anything,
// and ends b.
func finish(t testing.TB, b *Batch, bs ...*testBuffer) time.Duration {
	t.Helper()
	for _, m := range bs {
		if b.stage != uploading {
			m.down(b)
		}
	}
	return end(t, b)
}

// warm runs batches of run back to back for d, before a test times a
// kernel. A GPU sets its clock by its load, and a kernel timed without it ran
// at whichever clock the GPU had come to. The T4 idles at 300 MHz, runs short
// work at 585, reaches its boost of 1,590 for a moment, and holds about 1,200
// under the product's load at its cap of 70 W; the tiled product did 67–70%
// of the peak of the clock it ran at, at each of them (step 5 of
// tasks/12b-cuda.md).
func warm(t testing.TB, c *Context, d time.Duration, run func(b *Batch)) {
	t.Helper()
	for start := time.Now(); time.Since(start) < d; {
		b := c.Begin()
		run(b)
		end(t, b)
	}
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

// TestNew: New opens the GPU and compiles the kernels once a process, so a
// second call returns the same Context, on a device with a name. Where
// there is no GPU its error is ErrNoDevice (D3). The plain kernel
// has SIMD groups of 32, and takes the threadgroup that MatMul gives it; so
// does each kernel of step 5, the threadgroup of group.
func TestNew(t *testing.T) {
	c, err := New()
	if errors.Is(err, ErrNoDevice) {
		if c != nil {
			t.Errorf("New() = %v, %v, want nil with the error", c, err)
		}
		testutil.GPURequired(t, err)
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := New(); again != c {
		t.Error("a second New made another Context")
	}
	if c.Device() == "" {
		t.Error("the Context's device has no name")
	}
	if p := c.plain; p.Width() != 32 || p.MaxThreads() < plainCols*plainRows {
		t.Errorf("matmul_plain: width %d, %d threads at most, want 32 and %d or more",
			p.Width(), p.MaxThreads(), plainCols*plainRows)
	}
	for name, p := range c.pipes() {
		if *p == nil || (*p).Name() != name || (*p).Width() != 32 || (*p).MaxThreads() < group {
			t.Errorf("%s: %v, want a pipeline of that name, of width 32 and %d threads or more", name, *p, group)
		}
	}
}
