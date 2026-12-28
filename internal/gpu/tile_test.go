package gpu

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// sweepTiles are the tiles of step 4's sweep (derivation 4): a SIMD group's
// part of 16×16 to 32×64 in 8×8 matrices, 1 to 16 SIMD groups a threadgroup
// in each arrangement that keeps the threadgroup's tile at 128 a side or
// less, and BK of 8, 16 and 32. Tiles whose threadgroup memory a threadgroup
// cannot hold are kept: Metal refuses their pipeline, and the sweep logs it.
func sweepTiles() []tile {
	var ts []tile
	for _, s := range [][2]int{{16, 16}, {16, 32}, {32, 16}, {32, 32}, {32, 64}, {64, 32}} {
		for _, w := range [][2]int{{1, 1}, {1, 2}, {2, 1}, {2, 2}, {2, 4}, {4, 2}, {4, 4}} {
			bm, bn := s[0]*w[0], s[1]*w[1]
			if bm > 128 || bn > 128 {
				continue
			}
			for _, bk := range []int{8, 16, 32} {
				ts = append(ts, tile{BM: bm, BN: bn, BK: bk, WM: w[0], WN: w[1]})
			}
		}
	}
	return ts
}

// sweepProduct is a product of benchProducts with its operands, of N(0, 1),
// and the plain kernel's C, the reference whose bits every tile must give
// (TestMatMulIsCPU says why).
type sweepProduct struct {
	benchProduct
	a, b, c Mat
	out     *testBuffer // c's
	want    []uint32
}

// passes are the groups of benchProducts whose times the sweep adds up: a
// step of S and of the wider M, and GPT-2's window, by the prefix of their
// names.
var passes = []string{"S/", "M/", "GPT-2/"}

// TestTileSweep is step 4's experiment (derivation 4). It runs the tiled
// kernel at each of sweepTiles, compiled from the package's source into a
// library of their own, on benchProducts: step 3's squares and the products
// of a step of S, of M and of a window of GPT-2. For each tile it checks
// that every product has the bits of the plain kernel, the GPU's own
// reference at these shapes, and logs:
//   - the GFLOPS at 1024³ and 2048³, the best of 5 runs of each by the GPU's
//     time;
//   - the time of each pass, every product of it timed alone, the best of 5,
//     and summed as often as the pass runs it, with its GFLOPS.
//
// Each tile is a subtest, so -run picks some by name. The table at the end
// is sorted by the time of M's step.
//
//	LLM_LONG=1 go test -v -run TestTileSweep ./internal/gpu
func TestTileSweep(t *testing.T) {
	testutil.LongExperiment(t)
	c := testContext(t)
	tiles := sweepTiles()
	var src strings.Builder
	src.WriteString(matmulSrc)
	for _, tl := range tiles {
		src.WriteString(tl.instance())
	}
	start := time.Now()
	lib := compileMSL(t, c, src.String())
	t.Logf("%d tiles compiled in %v", len(tiles), time.Since(start).Round(time.Millisecond))

	r := tensor.NewRNG(1)
	ps := make([]sweepProduct, len(benchProducts))
	for i, p := range benchProducts {
		a, bm, dst, out := p.operands(t, c, func(int) float32 { return float32(r.Normal()) })
		b := c.Begin()
		c.plainMatMul(b, dst, a, p.ta, bm, p.tb, 1, 0)
		finish(t, b, out)
		ps[i] = sweepProduct{p, a, bm, dst, out, slices.Clone(out.u)}
	}

	type row struct {
		tile             tile
		square           [2]float64         // GFLOPS at 1024³ and 2048³
		pass, passGFLOPS [3]float64         // ms and GFLOPS of S, M and GPT-2
		each             map[string]float64 // GFLOPS of each product
	}
	var rows []row
	for _, tl := range tiles {
		t.Run(tl.name(), func(t *testing.T) {
			k, err := newTiled(lib, tl)
			if err != nil {
				t.Logf("no pipeline: %v", err)
				return
			}
			defer k.release()
			rw := row{tile: tl, each: map[string]float64{}}
			var flops [3]float64
			for _, p := range ps {
				clear(p.out.u)
				best := time.Duration(math.MaxInt64)
				for range 5 {
					b := begin(c, p.out)
					k.matmul(b, p.c, p.a, p.ta, p.b, p.tb, 1, 0, false)
					best = min(best, finish(t, b, p.out))
				}
				got := p.out.u
				if i := firstDiff(got, p.want); i >= 0 {
					t.Errorf("%v: float32 %d of C is %g, the plain kernel's %g", p.benchProduct, i,
						math.Float32frombits(got[i]), math.Float32frombits(p.want[i]))
				}
				gf := p.flops() / best.Seconds() / 1e9
				rw.each[p.String()] = gf
				switch p.String() {
				case "square/1024x1024x1024":
					rw.square[0] = gf
				case "square/2048x2048x2048":
					rw.square[1] = gf
				}
				for j, pre := range passes {
					if strings.HasPrefix(p.name, pre) {
						rw.pass[j] += float64(p.count) * best.Seconds() * 1e3
						flops[j] += float64(p.count) * p.flops()
					}
				}
			}
			for j := range passes {
				rw.passGFLOPS[j] = flops[j] / rw.pass[j] / 1e6
			}
			t.Logf("1024³ %4.0f, 2048³ %4.0f GFLOPS; S %5.1f ms (%3.0f), M %5.1f ms (%3.0f), GPT-2 %6.1f ms (%3.0f)",
				rw.square[0], rw.square[1], rw.pass[0], rw.passGFLOPS[0], rw.pass[1], rw.passGFLOPS[1],
				rw.pass[2], rw.passGFLOPS[2])
			rows = append(rows, rw)
		})
	}
	slices.SortFunc(rows, func(x, y row) int { return cmp.Compare(x.pass[1], y.pass[1]) })
	var b strings.Builder
	fmt.Fprintf(&b, "\n%-24s %7s %7s %9s %9s %9s\n", "tile, by M's step", "1024³", "2048³", "S ms", "M ms", "GPT-2 ms")
	for _, rw := range rows {
		fmt.Fprintf(&b, "%-24s %7.0f %7.0f %9.1f %9.1f %9.1f\n", rw.tile.name(), rw.square[0], rw.square[1],
			rw.pass[0], rw.pass[1], rw.pass[2])
	}
	if len(rows) > 0 {
		fmt.Fprintf(&b, "\nthe products of %s, in GFLOPS:\n", rows[0].tile.name())
		for _, p := range benchProducts {
			fmt.Fprintf(&b, "  %-40s %5.0f\n", p.String(), rows[0].each[p.String()])
		}
	}
	t.Log(b.String())
}

// TestTiles: MatMul's table on the tiled kernel at two tiles unlike
// theTile, so that the template is checked at more than the one tile that
// runs (productTable). Each has BM ≠ BN, more than one SIMD group across N,
// and an A's tile too small for the SIMD groups' matrices of C at the end,
// so that the end uses more of the threadgroup memory than the products.
// One has an A's block of fewer entries than threads, and the other a B's
// block that the threads do not divide, so that fetch and put skip the
// entries past the block.
func TestTiles(t *testing.T) {
	c := testContext(t)
	tiles := []tile{{8, 32, 8, 1, 4}, {24, 32, 8, 3, 2}}
	lib := compileMSL(t, c, matmulSrc+tiles[0].instance()+tiles[1].instance())
	for _, tl := range tiles {
		t.Run(tl.name(), func(t *testing.T) {
			k, err := newTiled(lib, tl)
			if err != nil {
				t.Fatal(err)
			}
			defer k.release()
			productTable(t, c, func(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32) {
				k.matmul(b, dst, a, ta, bm, tb, alpha, beta, false)
			})
		})
	}
}

// firstDiff is the first index at which x and y, of one length, differ, or
// −1 if they are equal.
func firstDiff(x, y []uint32) int {
	for i := range x {
		if x[i] != y[i] {
			return i
		}
	}
	return -1
}

// The roofline of the M3's GPU as step 2 measured it (TestRoofline of
// internal/metal): the peak of independent FMAs, 3,402–3,404 GFLOPS, and the
// bandwidth of a copy, 89.4–92.3 GB/s.
const peakGFLOPS, bandwidthGBs = 3400, 91

// TestMatMulRoofline places each product of benchProducts on the roofline
// (derivation 4), by MatMul at the package's tile. For each it logs:
//   - its GFLOPS, the best of 10 runs by the GPU's time, and their share
//     of the peak. The list is run twice, 5 runs of each product a pass: the
//     GPU's clock rises under work, and a product timed first on an idle
//     GPU ran at two thirds of its speed (step 4's Results);
//   - its least intensity, I = 2mnk FLOPs over the 4·(mk + kn + mn) bytes
//     that it reads and writes at the least, each operand once;
//   - the roofline at I, min(peak, bandwidth·I), and the share of it reached.
//
// It also logs the tile's own intensity, BM·BN/(2·(BM + BN)), with its
// bound: the roofline if every block of a tile came from memory, which the
// caches beat by serving most of them.
//
//	go test -v -run TestMatMulRoofline ./internal/gpu
func TestMatMulRoofline(t *testing.T) {
	testutil.Experiment(t)
	c := testContext(t)
	tl := c.tiled.tile
	ti := float64(tl.BM*tl.BN) / float64(2*(tl.BM+tl.BN))
	var b strings.Builder
	fmt.Fprintf(&b, "%s: a tile's intensity %.1f FLOPs a byte, bound %.0f GFLOPS from memory\n",
		tl.name(), ti, bandwidthGBs*ti)
	fmt.Fprintf(&b, "%-36s %7s %7s %8s %7s %8s\n", "product", "GFLOPS", "% peak", "I", "bound", "% bound")
	best := make([]time.Duration, len(benchProducts))
	ops := make([][3]Mat, len(benchProducts))
	for i, p := range benchProducts {
		best[i] = math.MaxInt64
		ops[i][0], ops[i][1], ops[i][2], _ = p.operands(t, c, sevens)
	}
	for range 2 {
		for i, p := range benchProducts {
			for range 5 {
				batch := c.Begin()
				c.MatMul(batch, ops[i][2], ops[i][0], p.ta, ops[i][1], p.tb, 1, 0)
				best[i] = min(best[i], end(t, batch))
			}
		}
	}
	for i, p := range benchProducts {
		gf := p.flops() / best[i].Seconds() / 1e9
		m, n, k := float64(p.m), float64(p.n), float64(p.k)
		in := 2 * m * n * k / (4 * (m*k + k*n + m*n))
		bound := min(peakGFLOPS, bandwidthGBs*in)
		fmt.Fprintf(&b, "%-36s %7.0f %7.1f %8.1f %7.0f %8.1f\n", p.String(), gf, 100*gf/peakGFLOPS, in, bound, 100*gf/bound)
	}
	t.Log("\n" + b.String())
}

// TestNewTiled: newTiled gives an error, and keeps no pipeline, for a tile
// that the library has no instance of, for one whose tiles need more
// threadgroup memory than a threadgroup has (Metal's error), and for one of
// more threads than its pipeline may run, 36 SIMD groups of 32. A tile of
// the library gives its four pipelines, one for each pair of transposes.
func TestNewTiled(t *testing.T) {
	c := testContext(t)
	big, wide, ok := tile{128, 128, 64, 4, 4}, tile{48, 48, 8, 6, 6}, tile{16, 16, 8, 1, 1}
	lib := compileMSL(t, c, matmulSrc+big.instance()+wide.instance()+ok.instance())
	for _, tt := range []struct {
		tile tile
		want string
	}{
		{tile{8, 8, 8, 1, 1}, `metal: no function "matmul_8x8x8_1x1" in the library`},
		{big, `metal: the pipeline of "matmul_128x128x64_4x4": Threadgroup memory size (65536) exceeds`},
		{wide, "gpu: matmul_48x48x8_6x6 runs 1152 threads a threadgroup, and its pipeline at most"},
	} {
		if k, err := newTiled(lib, tt.tile); k != nil || err == nil || !strings.HasPrefix(err.Error(), tt.want) {
			t.Errorf("newTiled(%s) = %v, %v, want the error %q", tt.tile.name(), k, err, tt.want)
		}
	}
	k, err := newTiled(lib, ok)
	if err != nil {
		t.Fatal(err)
	}
	defer k.release()
	for i, p := range k.pipes {
		if p == nil || p.Name() != ok.name() {
			t.Errorf("pipeline %d of %s: %v", i, ok.name(), p)
		}
	}
}
