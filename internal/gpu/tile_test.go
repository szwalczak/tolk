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

// tiling is what the tests of the tiled kernel take from a device's kind of
// tile (metal_test.go, cuda_test.go).
type tiling struct {
	source    string                                                // the product's, which the tiles' instances follow
	compile   func(t testing.TB, c *Context, source string) library // compileMSL or compileCU
	sweep     []tile                                                // TestTileSweep's
	others    [2]tile                                               // TestTiles': two unlike the device's own
	missing   refusal                                               // TestNewTiled's tile of no instance
	refused   []refusal                                             // and its tiles of the library that newTiled refuses
	ok        tile                                                  // and one that it takes
	describe  func(k *tiled) string                                 // what the device says of a tile's kernel, for the sweep's log
	rooflines map[string]roofline                                   // by the device's name
}

// library compiles the product's source with the instances of tiles, into a
// library that t's cleanup releases.
func (tl tiling) library(t testing.TB, c *Context, tiles []tile) library {
	t.Helper()
	var src strings.Builder
	src.WriteString(tl.source)
	for _, x := range tiles {
		src.WriteString(x.instance())
	}
	return tl.compile(t, c, src.String())
}

// refusal is a tile that newTiled refuses, and the start of its error.
type refusal struct {
	tile tile
	want string
}

// roofline is a device's peak and bandwidth, as its TestRoofline measured
// them.
type roofline struct{ peakGFLOPS, bandwidthGBs float64 }

// tilingOf is the tiling of c's device, or skips t on a device of no
// known kind.
func tilingOf(t testing.TB, c *Context) tiling {
	t.Helper()
	switch c.dev.(type) {
	case metalDevice:
		return metalTiling
	case cudaDevice:
		return cudaTiling
	}
	t.Skipf("no tiles for the device %s", c.Device())
	return tiling{}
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

// TestTileSweep is step 4's experiment (derivation 4), and on CUDA step 5's
// of tasks/12b-cuda.md (derivation 7 there). It runs the tiled kernel at
// each of the device's sweep, compiled from the package's source into a
// library of their own, on benchProducts: step 3's squares and the products
// of a step of S, of M and of a window of GPT-2. For each tile it checks
// that every product has the bits of the plain kernel, the GPU's own
// reference at these shapes, and logs what the device says of its kernel
// (on CUDA its registers and local memory, where spills go), and:
//   - the GFLOPS at 1024³ and 2048³, the best of 5 runs of each by the GPU's
//     time;
//   - the time of each pass, every product of it timed alone, the best of 5,
//     and summed as often as the pass runs it, with its GFLOPS.
//
// The bits are checked first, each product in a batch that uploads C and
// downloads it. The times come after a second of the products back to back
// (warm), from batches of the product alone, as TestMatMulRoofline takes
// them: on a card whose memory the host does not share, a batch's time holds
// its copies too, and C's of GPT-2's head took ten times the product's; and
// the copies between them left the card at whichever clock they left it.
//
// Each tile is a subtest, so -run picks some by name. The table at the end
// is sorted by the time of M's step.
//
//	LLM_LONG=1 go test -v -run TestTileSweep ./internal/gpu
func TestTileSweep(t *testing.T) {
	testutil.LongExperiment(t)
	c := productContext(t)
	tl := tilingOf(t, c)
	tiles := tl.sweep
	start := time.Now()
	lib := tl.library(t, c, tiles)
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
	for _, tt := range tiles {
		t.Run(tt.name(), func(t *testing.T) {
			k, err := newTiled(lib, tt)
			if err != nil {
				t.Logf("no pipeline: %v", err)
				return
			}
			defer k.release()
			if d := tl.describe(k); d != "" {
				t.Log(d)
			}
			rw := row{tile: tt, each: map[string]float64{}}
			var flops [3]float64
			for _, p := range ps {
				clear(p.out.u)
				b := begin(c, p.out)
				k.matmul(b, p.c, p.a, p.ta, p.b, p.tb, 1, 0, false)
				finish(t, b, p.out)
				got := p.out.u
				if i := firstDiff(got, p.want); i >= 0 {
					t.Errorf("%v: float32 %d of C is %g, the plain kernel's %g", p.benchProduct, i,
						math.Float32frombits(got[i]), math.Float32frombits(p.want[i]))
				}
			}
			warm(t, c, time.Second, func(b *Batch) {
				for _, p := range ps {
					k.matmul(b, p.c, p.a, p.ta, p.b, p.tb, 1, 0, false)
				}
			})
			for _, p := range ps {
				best := time.Duration(math.MaxInt64)
				for range 5 {
					b := c.Begin()
					k.matmul(b, p.c, p.a, p.ta, p.b, p.tb, 1, 0, false)
					best = min(best, end(t, b))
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

// TestTiles: MatMul's table on the tiled kernel at two tiles unlike the
// device's own, so that the template is checked at more than the one tile
// that runs (productTable). Each has BM ≠ BN. One has an A's block of fewer
// entries than threads, and the other a B's block that the threads do not
// divide, so that fetch and put skip the entries past the block. Metal's two
// have more than one SIMD group across N, and an A's tile too small for the
// SIMD groups' matrices of C at the end, so that the end uses more of the
// threadgroup memory than the products; one of CUDA's has a thread's part of
// one row, TM = 1, and the other a tile down that is not a power of 2.
func TestTiles(t *testing.T) {
	c := productContext(t)
	tl := tilingOf(t, c)
	lib := tl.library(t, c, tl.others[:])
	for _, x := range tl.others {
		t.Run(x.name(), func(t *testing.T) {
			k, err := newTiled(lib, x)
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

// TestMatMulRoofline places each product of benchProducts on the roofline
// (derivation 4), by MatMul at the package's tile. For each it logs:
//   - its GFLOPS, the best of 10 runs by the GPU's time, and their share
//     of the peak. The list is run twice, 5 runs of each product a pass,
//     after a second of it back to back (warm): the GPU's clock rises under
//     work, and a product timed first on an idle GPU ran at two thirds of its
//     speed on the M3 (step 4's Results), and at a third on the T4;
//   - its least intensity, I = 2mnk FLOPs over the 4·(mk + kn + mn) bytes
//     that it reads and writes at the least, each operand once;
//   - the roofline at I, min(peak, bandwidth·I), and the share of it reached.
//
// It also logs the tile's own intensity, BM·BN/(2·(BM + BN)), with its
// bound: the roofline if every block of a tile came from memory, which the
// caches beat by serving most of them. The roofline is the device's own, by
// its name (tiling's rooflines): it skips on another.
//
//	go test -v -run TestMatMulRoofline ./internal/gpu
func TestMatMulRoofline(t *testing.T) {
	testutil.Experiment(t)
	c := productContext(t)
	rl, ok := tilingOf(t, c).rooflines[c.Device()]
	if !ok {
		t.Skipf("no roofline of %s", c.Device())
	}
	peakGFLOPS, bandwidthGBs := rl.peakGFLOPS, rl.bandwidthGBs
	tl := c.tiled.tile
	bm, bn := tl.size()
	ti := float64(bm*bn) / float64(2*(bm+bn))
	var b strings.Builder
	fmt.Fprintf(&b, "%s on %s: a tile's intensity %.1f FLOPs a byte, bound %.0f GFLOPS from memory\n",
		tl.name(), c.Device(), ti, bandwidthGBs*ti)
	fmt.Fprintf(&b, "%-36s %7s %7s %8s %7s %8s\n", "product", "GFLOPS", "% peak", "I", "bound", "% bound")
	best := make([]time.Duration, len(benchProducts))
	ops := make([][3]Mat, len(benchProducts))
	for i, p := range benchProducts {
		best[i] = math.MaxInt64
		ops[i][0], ops[i][1], ops[i][2], _ = p.operands(t, c, sevens)
	}
	warm(t, c, time.Second, func(batch *Batch) {
		for i, p := range benchProducts {
			c.MatMul(batch, ops[i][2], ops[i][0], p.ta, ops[i][1], p.tb, 1, 0)
		}
	})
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
// that the library has no instance of, and for the device's tiles that it
// refuses: on Metal one whose tiles need more threadgroup memory than a
// threadgroup has (Metal's error), and on both one of more threads than its
// pipeline may run. A tile of the library gives its eight pipelines, one for
// each variant, named by the tile.
func TestNewTiled(t *testing.T) {
	c := productContext(t)
	tl := tilingOf(t, c)
	tiles := []tile{tl.ok}
	for _, r := range tl.refused {
		tiles = append(tiles, r.tile)
	}
	lib := tl.library(t, c, tiles)
	for _, r := range append([]refusal{tl.missing}, tl.refused...) {
		if k, err := newTiled(lib, r.tile); k != nil || err == nil || !strings.HasPrefix(err.Error(), r.want) {
			t.Errorf("newTiled(%s) = %v, %v, want the error %q", r.tile.name(), k, err, r.want)
		}
	}
	k, err := newTiled(lib, tl.ok)
	if err != nil {
		t.Fatal(err)
	}
	defer k.release()
	for i, p := range k.pipes {
		if p == nil || p.Name() != tl.ok.name() {
			t.Errorf("pipeline %d of %s: %v", i, tl.ok.name(), p)
		}
	}
}
