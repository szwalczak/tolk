package gpu

import "testing"

// metalTiling is Metal's tiles for the tests of the tiled kernel (tiling).
var metalTiling = tiling{
	source:  matmulSrc,
	compile: compileMSL,
	sweep:   metalSweep(),
	others:  [2]tile{metalTile{8, 32, 8, 1, 4}, metalTile{24, 32, 8, 3, 2}},
	missing: refusal{metalTile{8, 8, 8, 1, 1}, `metal: no function "matmul_8x8x8_1x1" in the library`},
	refused: []refusal{
		{metalTile{128, 128, 64, 4, 4}, `metal: the pipeline of "matmul_128x128x64_4x4": Threadgroup memory size (65536) exceeds`},
		{metalTile{48, 48, 8, 6, 6}, "gpu: matmul_48x48x8_6x6 runs 1152 threads a block, and its pipeline at most"},
	},
	ok:       metalTile{16, 16, 8, 1, 1},
	describe: func(*tiled) string { return "" },
	// The M3's GPU as step 2 of tasks/10b-gpu.md measured it (TestRoofline of
	// internal/metal): the peak of independent FMAs, 3,402–3,404 GFLOPS, and
	// the bandwidth of a copy, 89.4–92.3 GB/s.
	rooflines: map[string]roofline{"Apple M3": {3400, 91}},
}

// metalSweep is the tiles of step 4's sweep (derivation 4 of
// tasks/10b-gpu.md): a SIMD group's part of 16×16 to 32×64 in 8×8 matrices,
// 1 to 16 SIMD groups a threadgroup in each arrangement that keeps the
// threadgroup's tile at 128 a side or less, and BK of 8, 16 and 32. Tiles
// whose threadgroup memory a threadgroup cannot hold are kept: Metal refuses
// their pipeline, and the sweep logs it.
func metalSweep() []tile {
	var ts []tile
	for _, s := range [][2]int{{16, 16}, {16, 32}, {32, 16}, {32, 32}, {32, 64}, {64, 32}} {
		for _, w := range [][2]int{{1, 1}, {1, 2}, {2, 1}, {2, 2}, {2, 4}, {4, 2}, {4, 4}} {
			bm, bn := s[0]*w[0], s[1]*w[1]
			if bm > 128 || bn > 128 {
				continue
			}
			for _, bk := range []int{8, 16, 32} {
				ts = append(ts, metalTile{BM: bm, BN: bn, BK: bk, WM: w[0], WN: w[1]})
			}
		}
	}
	return ts
}

// TestMetalTile: a tile's name, threads and instance, which names the
// template's arguments in order.
func TestMetalTile(t *testing.T) {
	tl := metalTile{BM: 32, BN: 64, BK: 16, WM: 2, WN: 4}
	bm, bn := tl.size()
	want := `template [[host_name("matmul_32x64x16_2x4")]] [[kernel]] decltype(matmul_tiled<32, 64, 16, 2, 4>) matmul_tiled<32, 64, 16, 2, 4>;` + "\n"
	if tl.name() != "matmul_32x64x16_2x4" || tl.threads() != 256 || bm != 32 || bn != 64 || tl.instance() != want {
		t.Errorf("%s, %d threads, %d×%d:\n%s", tl.name(), tl.threads(), bm, bn, tl.instance())
	}
}

// compileMSL compiles source, a test's own kernels in Metal's language, and
// skips t on a device of another language. t's cleanup releases the library.
func compileMSL(t testing.TB, c *Context, source string) library {
	t.Helper()
	d, ok := c.dev.(metalDevice)
	if !ok {
		t.Skipf("the test's kernels are MSL, and the device is %s", c.Device())
	}
	lib, err := d.Compile(source)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lib.Release)
	return metalLibrary{lib}
}

// kernelMSL is the kernel name of lib, which t's cleanup releases.
func kernelMSL(t testing.TB, lib library, name string) pipeline {
	t.Helper()
	p, err := lib.pipeline(name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(p.Release)
	return p
}
