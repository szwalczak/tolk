package gpu

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"tolk/internal/testutil"
)

// compileCU compiles source, a test's own CUDA C, and skips t on a device of
// another language. t's cleanup releases the library, whose module goes once
// every pipeline made of it is released too.
func compileCU(t testing.TB, c *Context, source string) library {
	t.Helper()
	d, ok := c.dev.(cudaDevice)
	if !ok {
		t.Skipf("the test's kernels are CUDA C, and the device is %s", c.Device())
	}
	lib, err := d.compile(source)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lib.Release)
	return lib
}

// cudaTiling is CUDA's tiles for the tests of the tiled kernel (tiling).
var cudaTiling = tiling{
	source:  matmulCU,
	compile: compileCU,
	sweep:   cudaSweep(),
	others:  [2]tile{cudaTile{8, 128, 8, 1, 4}, cudaTile{24, 32, 8, 4, 4}},
	missing: refusal{cudaTile{16, 16, 8, 4, 4}, `cuda: no kernel "matmul_16x16x8_4x4_0_0_0" in the module`},
	refused: []refusal{
		{cudaTile{128, 128, 8, 2, 2}, "gpu: matmul_128x128x8_2x2 runs 4096 threads a block, and its pipeline at most"},
	},
	ok: cudaTile{16, 16, 8, 2, 2},
	describe: func(k *tiled) string {
		var regs, local [8]int
		for i, p := range k.pipes {
			regs[i], local[i] = p.(*cudaPipeline).k.Registers, p.(*cudaPipeline).k.Local
		}
		return fmt.Sprintf("registers %v, bytes of local memory %v, by variant", regs, local)
	},
	// The T4 as step 4 of tasks/12b-cuda.md measured it (TestRoofline of
	// internal/cuda): the peak of independent FMAs, 7,900–7,960 GFLOPS at
	// its power cap, and the bandwidth of a copy, 228 GB/s with ECC on.
	rooflines: map[string]roofline{"Tesla T4": {7950, 228}},
}

// cudaSweep is the tiles of step 5's sweep (derivation 7 of
// tasks/12b-cuda.md): BM and BN of 32, 64 and 128, BK of 8, 16 and 32, and a
// thread's part of TM and TN of 4 and 8: 108 tiles, of 16 to 1,024 threads.
func cudaSweep() []tile {
	var ts []tile
	for _, bm := range []int{32, 64, 128} {
		for _, bn := range []int{32, 64, 128} {
			for _, bk := range []int{8, 16, 32} {
				for _, tm := range []int{4, 8} {
					for _, tn := range []int{4, 8} {
						ts = append(ts, cudaTile{BM: bm, BN: bn, BK: bk, TM: tm, TN: tn})
					}
				}
			}
		}
	}
	return ts
}

// TestCUDATile: a tile's name, threads and instance: eight kernels of C
// linkage in newTiled's order of variants, named by cudaKernel, each calling
// the template at the tile and its variant, with launch bounds of the tile's
// threads, and none past 1,024.
func TestCUDATile(t *testing.T) {
	tl := cudaTile{BM: 64, BN: 32, BK: 16, TM: 8, TN: 4}
	bm, bn := tl.size()
	if tl.name() != "matmul_64x32x16_8x4" || tl.threads() != 64 || bm != 64 || bn != 32 {
		t.Errorf("%s, %d threads, %d×%d", tl.name(), tl.threads(), bm, bn)
	}
	lines := strings.Split(strings.TrimSuffix(tl.instance(), "\n"), "\n")
	if len(lines) != 9 || lines[0] != `#line 1 "matmul_64x32x16_8x4"` {
		t.Fatalf("%d lines, from %q", len(lines), lines[0])
	}
	want := `extern "C" __global__ void __launch_bounds__(64) matmul_64x32x16_8x4_1_0_1(const float *__restrict__ a, ` +
		`const float *__restrict__ b, float *__restrict__ c, MatMulParams p) { matmul_tiled<64, 32, 16, 8, 4, 1, 0, 1>(a, b, c, p); }`
	if lines[1+5] != want {
		t.Errorf("variant 5 (TA, BF16):\n%s\nwant\n%s", lines[6], want)
	}
	for i, l := range lines[1:] {
		if name := cudaKernel(tl.name(), uint32(i&1), uint32(i>>1&1), uint32(i>>2)); !strings.Contains(l, " "+name+"(") {
			t.Errorf("variant %d: %s, want the kernel %s", i, l, name)
		}
	}
	if most := (cudaTile{128, 128, 8, 4, 4}).instance(); !strings.Contains(most, "__launch_bounds__(1024) ") {
		t.Errorf("a tile of 1024 threads, the most of a block, has no launch bounds of them:\n%s", most)
	}
	if wide := (cudaTile{128, 128, 8, 2, 2}).instance(); strings.Contains(wide, "__launch_bounds__") {
		t.Errorf("a tile of 4096 threads has launch bounds:\n%s", wide)
	}
}

// TestCUDAKernel: a kernel's name with no constants is its own, and with
// them each follows an underscore.
func TestCUDAKernel(t *testing.T) {
	for _, tt := range []struct {
		consts []uint32
		want   string
	}{{nil, "k"}, {[]uint32{0}, "k_0"}, {[]uint32{1, 0, 12}, "k_1_0_12"}} {
		if got := cudaKernel("k", tt.consts...); got != tt.want {
			t.Errorf("cudaKernel(k, %v) = %q, want %q", tt.consts, got, tt.want)
		}
	}
}

// TestCUDASource: the module's source defines MAX_SUMS as maxSums, then has
// matmul.cu, the tile's instances, ops.cu, sums.cu and rows.cu in that
// order, each named by its #line, and a kernel of C linkage for every
// pipeline of ops, under its name: what open asks the module for.
func TestCUDASource(t *testing.T) {
	src := cudaSource(theCUDATile)
	if want := fmt.Sprintf("#define MAX_SUMS %d\n", maxSums); !strings.HasPrefix(src, want) {
		t.Errorf("the source begins %q, want %q", src[:min(len(src), 40)], want)
	}
	at := 0
	for _, f := range []string{"matmul.cu", theCUDATile.name(), "ops.cu", "sums.cu", "rows.cu"} {
		i := strings.Index(src, fmt.Sprintf("#line 1 %q\n", f))
		if i < at {
			t.Errorf("%s's #line at %d, want after %d", f, i, at)
		}
		at = i
	}
	for name := range new(ops).pipes() {
		if n := strings.Count(src, `extern "C" __global__ void `+name+"("); n != 1 {
			t.Errorf("%d kernels %s, want 1", n, name)
		}
	}
}

// TestOpenCUDA: where there is no CUDA, openCUDA's error is ErrNoDevice
// with both reasons, the one of no Metal first; and where there is no Metal
// either, as under purego, so is New's: it tried CUDA after Metal.
func TestOpenCUDA(t *testing.T) {
	noMetal := fmt.Errorf("%w: no Metal here", ErrNoDevice)
	d, err := openCUDA(noMetal)
	if err == nil {
		d.(cudaDevice).Name() // the card: TestCUDAContext's
		t.Skip("CUDA is here")
	}
	if d != nil || !errors.Is(err, ErrNoDevice) || !strings.HasPrefix(err.Error(), noMetal.Error()+"; cuda: ") {
		t.Errorf("openCUDA = %v, %v; want ErrNoDevice after %q", d, err, noMetal)
	}
	if _, err := New(); err != nil && !(errors.Is(err, ErrNoDevice) && strings.Contains(err.Error(), "; cuda: ")) {
		t.Errorf("without a GPU, New's error is %v; want ErrNoDevice with CUDA's reason after Metal's", err)
	}
}

// TestCUDAContext, on the card: the Context has the products, of warps of
// 32 and blocks that their launches take, named as on Metal, and every other
// kernel, which open holds to warps of 32 and blocks of group; its memory's
// counts are positive and ordered.
func TestCUDAContext(t *testing.T) {
	c := testContext(t)
	if !onCard(c) {
		t.Skipf("the device is %s", c.Device())
	}
	if p := c.plain; p.Width() != 32 || p.MaxThreads() < plainCols*plainRows || p.Name() != "matmul_plain" {
		t.Errorf("matmul_plain: %s of width %d and %d threads at most", p.Name(), p.Width(), p.MaxThreads())
	}
	for i, p := range c.tiled.pipes {
		if p.Name() != theCUDATile.name() || p.Width() != 32 || p.MaxThreads() < theCUDATile.threads() {
			t.Errorf("variant %d: %s of width %d and %d threads at most, want %s and %d", i, p.Name(), p.Width(), p.MaxThreads(),
				theCUDATile.name(), theCUDATile.threads())
		}
	}
	for name, p := range c.pipes() {
		if (*p).Name() != name {
			t.Errorf("the pipeline of %s is named %s", name, (*p).Name())
		}
	}
	d := c.dev
	if a, ws, mb := d.Allocated(), d.MaxWorkingSet(), d.MaxBuffer(); !(0 < a && a <= ws && ws == mb) {
		t.Errorf("allocated %d, working set %d, buffer %d", a, ws, mb)
	}
	t.Logf("%s: %d of %d MiB allocated", c.Device(), d.Allocated()>>20, d.MaxBuffer()>>20)
}

// TestCUDALibrary, on the card: a module stays while the library or a
// pipeline of it is held, and goes after the last, and a kernel that it
// lacks holds nothing; each of them panics when released twice.
func TestCUDALibrary(t *testing.T) {
	c := testContext(t)
	d, ok := c.dev.(cudaDevice)
	if !ok {
		t.Skipf("the device is %s", c.Device())
	}
	lib, err := d.compile(matmulCU)
	if err != nil {
		t.Fatal(err)
	}
	p1, err := lib.pipeline("matmul_plain")
	if err != nil {
		t.Fatal(err)
	}
	p2, _ := lib.pipeline("matmul_plain")
	if p, err := lib.pipeline("add"); p != nil || err == nil || lib.refs != 3 {
		t.Errorf("a kernel of ops.cu from matmul.cu's module: %v, %v, and %d holders, want an error and 3", p, err, lib.refs)
	}
	lib.Release()
	testutil.MustPanicWith(t, "the library again", "gpu: a CUDA library released twice", lib.Release)
	p1.Release()
	if lib.refs != 1 {
		t.Errorf("%d holders of the module, want p2's alone", lib.refs)
	}
	twoByThree(t, c, p2)
	p2.Release()
	testutil.MustPanicWith(t, "a pipeline again", "gpu: a CUDA pipeline released twice", p2.Release)
	if lib.refs != 0 {
		t.Errorf("%d holders of the module, want none", lib.refs)
	}
}

// twoByThree runs the plain kernel p, a pipeline of matmul_plain, on a product
// of 1×1 by 1×1, and fails t unless its C is 6.
func twoByThree(t *testing.T, c *Context, p pipeline) {
	t.Helper()
	buf := newTestBuffer(t, c, 3)
	buf.host[0], buf.host[1] = 2, 3
	g, _ := prepare(Dense(buf.buf, 2, 1, 1), Dense(buf.buf, 0, 1, 1), false, Dense(buf.buf, 1, 1, 1), false, 1, 0)
	b := begin(c, buf)
	b.dispatch(p, [3]int{1, 1, 1}, [3]int{plainCols, plainRows, 1}, g.args[:]...)
	finish(t, b, buf)
	if buf.host[2] != 6 {
		t.Errorf("2·3 by the plain kernel is %g", buf.host[2])
	}
}
