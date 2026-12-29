package cuda

import (
	_ "embed"
	"fmt"
	"math"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"tolk/internal/testutil"
)

// The tests of this file run on the card, and skip where Default finds none,
// or fail under LLM_GPU_REQUIRED=1 (D12).

// device returns card 0, or skips t with Default's error.
func device(t testing.TB) *Device {
	t.Helper()
	d, err := Default()
	if err != nil {
		testutil.GPURequired(t, err)
		t.Skip(err)
	}
	return d
}

// kernelsSrc is the CUDA C of the tests' kernels.
//
//go:embed testdata/kernels.cu
var kernelsSrc string

// testModule is the tests' kernels, compiled once a process.
var testModule = sync.OnceValues(func() (*Module, error) {
	d, err := Default()
	if err != nil {
		return nil, err
	}
	return d.Compile(kernelsSrc)
})

// kernel returns the tests' kernel name.
func kernel(t testing.TB, name string) *Kernel {
	t.Helper()
	device(t)
	m, err := testModule()
	if err != nil {
		t.Fatal(err)
	}
	k, err := m.Kernel(name)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// buffer returns a buffer of n bytes, released at t's end.
func buffer(t testing.TB, d *Device, n int) *Buffer {
	t.Helper()
	b, err := d.NewBuffer(n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Release)
	return b
}

// end ends the batch b, or fails t with its error, and returns the GPU's time.
func end(t testing.TB, b *Batch) time.Duration {
	t.Helper()
	gpu, err := b.End()
	if err != nil {
		t.Fatal(err)
	}
	return gpu
}

// TestDevice: the card is named, its limits are positive, and its memory and
// versions are as the driver says.
func TestDevice(t *testing.T) {
	d := device(t)
	maj, min := d.Arch()
	drv, rtc := d.Versions()
	free, total := d.Memory()
	lim := d.Limits()
	t.Logf("%s, compute capability %d.%d, %d SMs, warps of %d, blocks %v, grids %v", d.Name(), maj, min, lim.SMs, lim.Warp, lim.Block, lim.Grid)
	t.Logf("driver %d, NVRTC %d, which compiles a CUBIN for %v; %.0f of %.0f MiB free", drv, rtc, d.archs, float64(free)/(1<<20), float64(total)/(1<<20))
	if d.Name() == "" || maj < 1 || min < 0 || lim.SMs < 1 || lim.Warp < 1 || min3(lim.Block) < 1 || min3(lim.Grid) < 1 {
		t.Errorf("%q %d.%d %+v", d.Name(), maj, min, lim)
	}
	if !(0 < free && free <= total) {
		t.Errorf("free %d of %d", free, total)
	}
	if drv < 12040 || rtc < 12000 || len(d.archs) == 0 {
		t.Errorf("driver %d, NVRTC %d with %v: want 12.4 and 12.0 or later (D11)", drv, rtc, d.archs)
	}
}

func min3(v [3]int) int { return min(v[0], v[1], v[2]) }

// TestResultNames: the tables of names are the libraries' own, by
// cuGetErrorName and nvrtcGetErrorString.
func TestResultNames(t *testing.T) {
	d := device(t)
	var pin runtime.Pinner
	defer pin.Unpin()
	for r, want := range cuNames {
		p := new(uintptr)
		if err := d.fn.do(cuGetErrorName, uintptr(r), addr(&pin, p)); err != nil {
			t.Errorf("CUresult %d (%s): the driver does not know it: %v", r, want, err)
		} else if got := peekString(*p); got != want {
			t.Errorf("CUresult %d: the driver's %q, ours %q", r, got, want)
		}
	}
	for r, want := range nvrtcNames {
		if got := peekString(call(d.fn[nvrtcGetErrorString], uintptr(r))); got != want {
			t.Errorf("nvrtcResult %d: NVRTC's %q, ours %q", r, got, want)
		}
	}
}

// TestCompileError: NVRTC's log names the line, and the source line with a
// caret beneath.
func TestCompileError(t *testing.T) {
	d := device(t)
	_, err := d.Compile("extern \"C\" __global__ void k(float *x) {\n\tx[0] = 1;\n\tx[1] = y;\n}\n")
	t.Log(err)
	if err == nil || !strings.Contains(err.Error(), `tolk.cu(3): error: identifier "y" is undefined`) || !strings.Contains(err.Error(), "^") {
		t.Errorf("%v, want NVRTC's log of line 3", err)
	}
	m, err := testModule()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Kernel("missing"); err == nil || !strings.Contains(err.Error(), `no kernel "missing"`) {
		t.Errorf("a kernel the module lacks: %v", err)
	}
}

// TestKernelParams: what the driver says of a kernel's parameters, and its
// limits (D11).
func TestKernelParams(t *testing.T) {
	for name, want := range map[string]string{"add": "[8 8 8 4]", "inc": "[8]", "fill": "[8 4 4]", "nop": "[]"} {
		k := kernel(t, name)
		t.Logf("%s: %d threads, %d registers, %d bytes of local memory, parameters %v", name, k.MaxThreads, k.Registers, k.Local, k.Params)
		if fmt.Sprint(k.Params) != want || k.MaxThreads < 32 || k.Registers < 1 && name != "nop" || k.Local != 0 {
			t.Errorf("%s: %+v, want parameters %s", name, k, want)
		}
	}
}

// TestVectorAdd: a + b, the CPU's bits, through uploads, a launch past the
// end and a download.
func TestVectorAdd(t *testing.T) {
	d := device(t)
	k := kernel(t, "add")
	const n = 1000
	a, b, want := make([]float32, n), make([]float32, n), make([]float32, n)
	for i := range n {
		a[i], b[i] = float32(i)/3, float32(n-i)/7
		want[i] = a[i] + b[i]
	}
	x, y, z := buffer(t, d, 4*n), buffer(t, d, 4*n), buffer(t, d, 4*n)
	got := make([]float32, n)
	bt := d.Begin()
	bt.Upload(x, 0, a)
	bt.Upload(y, 0, b)
	bt.Launch(k, [3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, Buf(x, 0, 4*n), Buf(y, 0, 4*n), Buf(z, 0, 4*n), Bytes(uint32(n)))
	bt.Download(got, z, 0)
	end(t, bt)
	for i := range n {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("c[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

// TestStreamOrder: 1,000 launches in a batch, each adding 1 to what the one
// before left, give 1,000.
func TestStreamOrder(t *testing.T) {
	d := device(t)
	k := kernel(t, "inc")
	x := buffer(t, d, 4)
	b := d.Begin()
	for range 1000 {
		b.Launch(k, [3]int{1, 1, 1}, [3]int{1, 1, 1}, Buf(x, 0, 4))
	}
	got := make([]float32, 1)
	b.Download(got, x, 0)
	end(t, b)
	if got[0] != 1000 {
		t.Errorf("%v, want 1000", got[0])
	}
}

// TestCanaries: a kernel that writes a range of a buffer, on a grid past
// it, leaves the canaries around the range; and a buffer is zeroed.
func TestCanaries(t *testing.T) {
	d := device(t)
	k := kernel(t, "fill")
	const n, pad = 1000, 64
	x := buffer(t, d, 4*(n+2*pad))
	zero := make([]float32, n+2*pad)
	b := d.Begin()
	b.Download(zero, x, 0)
	end(t, b)
	for i, v := range zero {
		if v != 0 {
			t.Fatalf("a new buffer at %d: %v", i, v)
		}
	}
	canary := make([]float32, n+2*pad)
	for i := range canary {
		canary[i] = -float32(i) - 1
	}
	got := make([]float32, n+2*pad)
	b = d.Begin()
	b.Upload(x, 0, canary)
	b.Launch(k, [3]int{8, 1, 1}, [3]int{256, 1, 1}, Buf(x, 4*pad, 4*n), Bytes(uint32(n)), Bytes(float32(7)))
	b.Download(got, x, 0)
	end(t, b)
	for i, v := range got {
		want := canary[i]
		if pad <= i && i < pad+n {
			want = 7
		}
		if v != want {
			t.Fatalf("x[%d] = %v, want %v", i, v, want)
		}
	}
}

// TestMemoryReturns: 10,000 buffers made and released give the card's free
// memory back. It asks for no buffer past the card: under MCDM the host's
// commit backs the card's memory (TestDeviceCommit), and a request for twice
// the card took the commit to its limit, so that other processes of the
// module's run failed to start (step 4).
func TestMemoryReturns(t *testing.T) {
	d := device(t)
	before, _ := d.Memory()
	for range 10_000 {
		b, err := d.NewBuffer(4 << 10)
		if err != nil {
			t.Fatal(err)
		}
		b.Release()
	}
	if after, _ := d.Memory(); after != before {
		t.Errorf("free memory %d after 10,000 buffers, %d before", after, before)
	}
}

// TestGPUTime: a batch's time on the GPU is positive and at most its wall
// time, from Begin to End's return, give or take one step of the wall clock.
func TestGPUTime(t *testing.T) {
	d := device(t)
	k := kernel(t, "spin")
	x := buffer(t, d, 4)
	step := clockStep()
	start := time.Now()
	b := d.Begin()
	b.Launch(k, [3]int{1, 1, 1}, [3]int{1, 1, 1}, Buf(x, 0, 4), Bytes(uint32(1_000_000)))
	gpu := end(t, b)
	wall := time.Since(start)
	t.Logf("GPU %v, wall %v, in steps of %v", gpu, wall, step)
	if !(0 < gpu && gpu <= wall+step) {
		t.Errorf("GPU %v, wall %v, in steps of %v", gpu, wall, step)
	}
}

// clockStep returns the step by which time.Now moves: about a nanosecond on
// most systems, but on windows/amd64 a tick of the system's timer (0.5 to
// 15.6 ms), since Go reads the interrupt time there. An interval of 7.5 ms
// on the GPU read 7.3 ms on that clock (step 4).
func clockStep() time.Duration {
	next := func(t time.Time) time.Time {
		for {
			if u := time.Now(); u.Sub(t) > 0 {
				return u
			}
		}
	}
	t := next(time.Now())
	return next(t).Sub(t)
}

// TestIllegalAddress: a kernel's fault comes back from End by name. The
// context is lost after it, so the fault runs in a child process: the test
// starts itself again with LLM_CUDA_FAULT=1 (D12).
func TestIllegalAddress(t *testing.T) {
	if os.Getenv("LLM_CUDA_FAULT") == "1" {
		d := device(t)
		k := kernel(t, "fault")
		x, _ := d.NewBuffer(4)
		b := d.Begin()
		b.Launch(k, [3]int{1, 1, 1}, [3]int{1, 1, 1}, Buf(x, 0, 4))
		_, err := b.End()
		fmt.Printf("End: %v\n", err)
		return
	}
	device(t)
	cmd := exec.Command(os.Args[0], "-test.run=^TestIllegalAddress$", "-test.v")
	cmd.Env = append(os.Environ(), "LLM_CUDA_FAULT=1")
	out, err := cmd.CombinedOutput()
	t.Logf("the child: %v\n%s", err, out)
	if !strings.Contains(string(out), "End: cuda: ") || !strings.Contains(string(out), ": CUDA_ERROR_ILLEGAL_ADDRESS\n") {
		t.Errorf("the child's End did not name the illegal address")
	}
}

// TestRoofline measures the card as TestRoofline measures the M3 (phase
// 10b): its peak from independent chains of FMAs, with nvidia-smi's clock and
// power during it, and its bandwidth from a copy of 256 MiB (derivation 3).
func TestRoofline(t *testing.T) {
	d := device(t)
	pk, cp := kernel(t, "peak"), kernel(t, "copy4")
	lim := d.Limits()
	const threads, iters = 256, 4096
	blocks := 32 * lim.SMs
	out := buffer(t, d, 4*blocks*threads)
	run := func() time.Duration {
		b := d.Begin()
		b.Launch(pk, [3]int{blocks, 1, 1}, [3]int{threads, 1, 1}, Buf(out, 0, out.Len()), Bytes(uint32(iters)))
		return end(t, b)
	}
	run() // the first launch loads the kernel
	smi := make(chan string, 1)
	go func() {
		time.Sleep(700 * time.Millisecond)
		o, err := exec.Command("nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,pstate",
			"--format=csv").CombinedOutput()
		smi <- fmt.Sprintf("%s%v", o, err)
	}()
	best := time.Duration(math.MaxInt64)
	for start := time.Now(); time.Since(start) < 1500*time.Millisecond; {
		best = min(best, run())
	}
	flops := 2 * 8 * 16 * float64(iters) * float64(blocks*threads)
	t.Logf("peak: %.2f TFLOPS (%v for %.3g FLOPs); derivation 3 predicts 5.5–8.1", flops/best.Seconds()/1e12, best, flops)
	t.Logf("nvidia-smi during it:\n%s", <-smi)

	const n = 256 << 20
	src, dst := buffer(t, d, n), buffer(t, d, n)
	copyOnce := func() time.Duration {
		b := d.Begin()
		b.Launch(cp, [3]int{32 * lim.SMs, 1, 1}, [3]int{256, 1, 1}, Buf(src, 0, n), Buf(dst, 0, n), Bytes(uint32(n/16)))
		return end(t, b)
	}
	copyOnce()
	best = time.Duration(math.MaxInt64)
	for range 10 {
		best = min(best, copyOnce())
	}
	t.Logf("bandwidth: %.0f GB/s (256 MiB read and written in %v); derivation 3 predicts 240–290", 2*n/best.Seconds()/1e9, best)
}

// BenchmarkCopy: a copy up and down, from pageable memory and from
// page-locked, from 4 KiB to 512 MiB, each a batch of its own (D9).
func BenchmarkCopy(b *testing.B) {
	d := device(b)
	for _, n := range []int{4 << 10, 64 << 10, 1 << 20, 16 << 20, 128 << 20, 512 << 20} {
		buf := buffer(b, d, n)
		locked, err := d.Lock(n)
		if err != nil {
			b.Fatal(err)
		}
		host := map[string][]float32{"pageable": make([]float32, n/4), "locked": locked.Floats()}
		for _, kind := range []string{"pageable", "locked"} {
			for _, dir := range []string{"up", "down"} {
				b.Run(fmt.Sprintf("%s/%s/%dKiB", dir, kind, n>>10), func(b *testing.B) {
					b.SetBytes(int64(n))
					for b.Loop() {
						bt := d.Begin()
						if dir == "up" {
							bt.Upload(buf, 0, host[kind])
						} else {
							bt.Download(host[kind], buf, 0)
						}
						end(b, bt)
					}
				})
			}
		}
		locked.Unlock()
	}
}

// BenchmarkBatch: an empty batch's round trip, and a launch of a kernel that
// does nothing, in batches of 1 to 1,000. Beside a launch's whole time it
// reports the CPU's part, the calls of Launch alone, and the GPU's, by the
// batch's events.
func BenchmarkBatch(b *testing.B) {
	d := device(b)
	k := kernel(b, "nop")
	b.Run("empty", func(b *testing.B) {
		var gpu time.Duration
		for b.Loop() {
			gpu += end(b, d.Begin())
		}
		b.ReportMetric(float64(gpu.Nanoseconds())/float64(b.N), "gpu-ns/op")
	})
	for _, n := range []int{1, 10, 100, 1000} {
		b.Run(fmt.Sprintf("launches=%d", n), func(b *testing.B) {
			var cpu, gpu time.Duration
			for b.Loop() {
				bt := d.Begin()
				start := time.Now()
				for range n {
					bt.Launch(k, [3]int{1, 1, 1}, [3]int{32, 1, 1})
				}
				cpu += time.Since(start)
				gpu += end(b, bt)
			}
			launches := float64(b.N * n)
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/launches, "ns/launch")
			b.ReportMetric(float64(cpu.Nanoseconds())/launches, "cpu-ns/launch")
			b.ReportMetric(float64(gpu.Nanoseconds())/launches, "gpu-ns/launch")
		})
	}
}

// BenchmarkCompile: NVRTC's compile of the tests' kernels and their load,
// for D7's cache. The four files of internal/gpu come at step 6.
func BenchmarkCompile(b *testing.B) {
	d := device(b)
	for b.Loop() {
		m, err := d.Compile(kernelsSrc)
		if err != nil {
			b.Fatal(err)
		}
		m.Release()
	}
}
