package tensor

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"testing"

	"tolk/internal/tensor/tensortest"
)

// matmulKernel is a matmul kernel, its name in test and benchmark names, and
// whether it fuses each step by an instruction of its own: a kernel in
// assembly, or one that runs matmulFast where that is one (fastFused). A fused
// kernel gives the bits of the product by FMA32, any other those of
// matmulNaive, which Go's compiler rounds (reference); on arm64 the two are
// the same.
type matmulKernel struct {
	name  string
	f     func(c, a, b []float32, m, k, n, ldb int)
	fused bool
}

// matmulKernels lists every matmul kernel (decision D5); BenchmarkMatMul
// runs each one. archKernels are those of the machine's architecture: neon on
// arm64 (matmul_arm64_test.go), avx on amd64 where the processor has AVX2
// (matmul_amd64_test.go), none elsewhere.
var matmulKernels = slices.Concat([]matmulKernel{
	{"naive", matmulNaive, false},
	{"ikj", matmulIKJ, false},
	{"tiled", matmulTiled, false},
	{"blocked", matmulBlocked, false},
}, archKernels, []matmulKernel{
	{"parallel", matmulParallel, fastFused()},
})

// matmulTestKernels are the kernels the tests run: matmulKernels plus
// matmulTiledBy with tiles of 1 (one element per block) and 3 (a clipped
// last block along most dimensions of matmulTestShapes), matmulParallelBy
// with 1 worker (the caller alone) and 3 (fewer than the blocks of some shapes,
// more than those of others), and matmulParallelTiled on 3 workers with tiles
// of B of 1, 7, 16 and 20 columns (step 6b of tasks/10-gpt2.md): a column a
// tile, tiles that leave columns over from the blocks of 4, one block of
// matmulNEON's assembly, and one block and 4 columns, the last tile of most
// shapes narrower than the others; and with B whole in blocks of 1, 5 and 8
// rows (step 3 of tasks/12b-cuda.md): no panel of 4 rows in a block, a panel
// and a row left over in each, and two panels, which matmulAVX's copy of a
// strip serves.
var matmulTestKernels = slices.Concat(matmulKernels,
	kernelsBy("tiled", false, matmulTiledBy, 1, 3), kernelsBy("parallel", fastFused(), matmulParallelBy, 1, 3),
	kernelsBy("tiles", fastFused(), func(c, a, b []float32, m, k, n, ldb, cols int) {
		matmulParallelTiled(c, a, b, m, k, n, ldb, 3, fastRows(), cols)
	}, 1, 7, 16, 20),
	kernelsBy("rows", fastFused(), func(c, a, b []float32, m, k, n, ldb, rows int) {
		matmulParallelTiled(c, a, b, m, k, n, ldb, 3, rows, max(n, 1))
	}, 1, 5, 8))

// kernelsBy returns one kernel for each of the values x: f with its last
// argument set to x, named name followed by x, fused if f is. For
// matmulTiledBy x is the tile size, for matmulParallelBy the number of
// workers.
func kernelsBy(name string, fused bool, f func(c, a, b []float32, m, k, n, ldb, x int), xs ...int) []matmulKernel {
	kernels := make([]matmulKernel, len(xs))
	for i, x := range xs {
		kernels[i] = matmulKernel{fmt.Sprintf("%s%d", name, x), func(c, a, b []float32, m, k, n, ldb int) {
			f(c, a, b, m, k, n, ldb, x)
		}, fused}
	}
	return kernels
}

// reference returns the bits that a kernel must give for the product of a
// and b (s's, B contiguous): tensortest.MatMulBy's with FMA32 if it is fused,
// and matmulNaive's, Go's own rounding, if not. On arm64 the two are the same,
// and on amd64 at GOAMD64=v1 they are not.
func reference(fused bool, a, b []float32, s matmulShape) []float32 {
	if fused {
		return tensortest.MatMulBy(tensortest.FMA32, a, b, s.m, s.k, s.n)
	}
	c := make([]float32, s.m*s.n)
	matmulNaive(c, a, b, s.m, s.k, s.n, s.n)
	return c
}

// matmulShape is the shape of a product (m×k)·(k×n), named m×k×n in test
// and benchmark names.
type matmulShape struct{ m, k, n int }

func (s matmulShape) String() string { return fmt.Sprintf("%dx%dx%d", s.m, s.k, s.n) }

// inputs returns row-major A (m×k) and B (k×n) with entries from N(0,1),
// the same for every call with this shape.
func (s matmulShape) inputs() (a, b []float32) {
	r := NewRNG(1)
	return Randn(r, s.m, s.k).Data, Randn(r, s.k, s.n).Data
}

// rowGaps are the gaps that the tests leave between the rows of B: none, as in
// a contiguous B, and 3, as in the first n columns of a matrix of n + 3, the
// way a cache keeps Kᵀ (step 7 of tasks/09-inference.md).
var rowGaps = []int{0, 3}

// spaced returns B (k×n, row-major in b) with its rows n + gap apart, and that
// stride. The gaps hold sentinel, a NaN, so a kernel that reads one gives a
// NaN, and the buffer ends with the last row, span(k, n, n+gap) elements, as a
// view of the first columns of a wider matrix may.
func spaced(b []float32, k, n, gap int) (bs []float32, ldb int) {
	for p := range k {
		if p > 0 {
			bs = append(bs, slices.Repeat([]float32{sentinel}, gap)...)
		}
		bs = append(bs, b[p*n:(p+1)*n]...)
	}
	return bs, n + gap
}

// matmulRef returns C = A·B and |A|·|B| for row-major A (m×k) and B (k×n),
// both computed in float64: the reference for checkMatMul (derivation 6).
// A product of two float32 values is exact in float64 (24 + 24 bits < 53),
// so the only error is in the float64 sums, about 2²⁹ times smaller than the
// float32 bound being checked.
func matmulRef(a, b []float32, m, k, n int) (c, abs []float64) {
	c, abs = make([]float64, m*n), make([]float64, m*n)
	for i := range m {
		for j := range n {
			for p := range k {
				x := float64(a[i*k+p]) * float64(b[p*n+j])
				c[i*n+j] += x
				abs[i*n+j] += math.Abs(x)
			}
		}
	}
	return c, abs
}

// checkMatMul returns nil if got, an m×n result for A·B, is within the error
// bound of derivation 6 at every element:
//
//	|ĉᵢⱼ − cᵢⱼ| ≤ γₖ·(|A|·|B|)ᵢⱼ,  γₖ = k·u / (1 − k·u),  u = 2⁻²⁴
//
// where c and |A|·|B| come from matmulRef. Otherwise it returns an error for
// the first element outside the bound. For k = 0 the bound is 0, so C must be
// exactly zero. The bound does not depend on the summation order, so it
// checks every kernel.
func checkMatMul(got, a, b []float32, m, k, n int) error {
	want, abs := matmulRef(a, b, m, k, n)
	const u = 0x1p-24 // float32 unit roundoff
	gamma := float64(k) * u / (1 - float64(k)*u)
	for i := range m {
		for j := range n {
			x := i*n + j
			diff, bound := math.Abs(float64(got[x])-want[x]), gamma*abs[x]
			// Every comparison with NaN is false, so !(diff ≤ bound) rejects a
			// NaN, while diff > bound would let it through.
			if !(diff <= bound) {
				return fmt.Errorf("c[%d,%d] = %v, want %v ± %.3g", i, j, got[x], want[x], bound)
			}
		}
	}
	return nil
}

// TestMatMulRef checks the reference against a product computed by hand:
//
//	[ 1 −2  3] · [ 7  8]   [ 1·7 − 2·9 + 3·11   1·8 − 2·10 + 3·12]   [ 22  24]
//	[−4  5 −6]   [ 9 10] = [−4·7 + 5·9 − 6·11  −4·8 + 5·10 − 6·12] = [−49 −54]
//	             [11 12]
//
// With the signs dropped, the same sums give |A|·|B| = [[58 64] [139 154]].
func TestMatMulRef(t *testing.T) {
	c, abs := matmulRef([]float32{1, -2, 3, -4, 5, -6}, []float32{7, 8, 9, 10, 11, 12}, 2, 3, 2)
	if want := []float64{22, 24, -49, -54}; !slices.Equal(c, want) {
		t.Errorf("C = %v, want %v", c, want)
	}
	if want := []float64{58, 64, 139, 154}; !slices.Equal(abs, want) {
		t.Errorf("|A|·|B| = %v, want %v", abs, want)
	}
}

// TestCheckMatMul checks that the tolerance is tight enough to catch a
// typical bug. At m = n = 4 and k = 1024, the size used in derivation 6, the
// bound is about 0.04, and skipping one term shifts an element by one product
// of two N(0,1) samples, about 0.6 on average.
func TestCheckMatMul(t *testing.T) {
	const m, k, n = 4, 1024, 4
	a, b := matmulShape{m, k, n}.inputs()
	tests := []struct {
		name    string
		mutate  func(c []float32)
		wantErr bool
	}{
		{"correct", func(c []float32) {}, false},
		{"last term skipped", func(c []float32) { // a loop bound off by one
			for i := range m {
				for j := range n {
					c[i*n+j] -= a[i*k+k-1] * b[(k-1)*n+j]
				}
			}
		}, true},
		{"one NaN", func(c []float32) { c[5] = float32(math.NaN()) }, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := make([]float32, m*n)
			matmulNaive(c, a, b, m, k, n, n)
			tt.mutate(c)
			if err := checkMatMul(c, a, b, m, k, n); (err != nil) != tt.wantErr {
				t.Errorf("checkMatMul = %v; want an error: %v", err, tt.wantErr)
			}
		})
	}
}

// matmulTestShapes are the shapes every kernel is tested on. Among them, m
// and n take every remainder mod 4, and values below 4: matmulBlocked's rows
// and columns left over, and no full 4×4 block.
var matmulTestShapes = []matmulShape{
	{1, 1, 1},
	{1, 7, 1},   // a dot product
	{5, 1, 3},   // an outer product: k = 1, one rounding per element
	{1, 13, 17}, // a row vector times a matrix
	{17, 13, 1}, // a matrix times a column vector
	{7, 11, 13}, // primes
	{31, 37, 41},
	{64, 64, 64},  // a multiple of 64
	{65, 63, 127}, // next to multiples of 64
	{3, 1031, 5},  // long dot products: k is a prime above 1024
	{10, 3, 6},    // 4×4 blocks with 2 rows and 2 columns left over
	{5, 0, 6},     // k = 0: C is all zeros
	{0, 5, 3},     // empty C
	{4, 5, 0},
}

// TestMatMulKernels checks every kernel against the float64 reference, with
// the bound from derivation 6. C starts out as NaN, so an element the kernel
// does not write fails the check. The inputs must come out unchanged:
// checkMatMul computes the reference from them after the call, so it would
// accept a kernel that, say, cleared a before using it.
func TestMatMulKernels(t *testing.T) {
	for _, kr := range matmulTestKernels {
		t.Run(kr.name, func(t *testing.T) {
			for _, s := range matmulTestShapes {
				t.Run(s.String(), func(t *testing.T) {
					a, b := s.inputs()
					a0, b0 := slices.Clone(a), slices.Clone(b)
					c := slices.Repeat([]float32{float32(math.NaN())}, s.m*s.n)
					kr.f(c, a, b, s.m, s.k, s.n, s.n)
					if !slices.Equal(a, a0) || !slices.Equal(b, b0) {
						t.Error("the kernel changed its inputs")
					}
					if err := checkMatMul(c, a, b, s.m, s.k, s.n); err != nil {
						t.Error(err)
					}
				})
			}
		})
	}
}

// TestMatMulKernelsBitForBit checks the prediction of derivation 6. Every
// kernel adds the terms of each cᵢⱼ in the order p = 0, 1, …, k−1, starting
// from 0. A kernel in Go rounds each step as the compiler does every x*y + z
// (on arm64 it fuses it into one FMADDS, on amd64 at GOAMD64=v1 it never
// fuses, and at v3 this test fails: the package comment), and so gives naive's
// result bit for bit; a fused one gives the product by FMA32 (reference, D4 of
// tasks/12b-cuda.md). Correctness rests on TestMatMulKernels: a kernel that
// fails only here sums in another order or rounds differently. Each kernel runs
// with B's rows apart by each of rowGaps, and must give the reference's result
// with B contiguous: a gap moves where the numbers are, not what is added.
// Naive runs too, which at no gap is a reference itself.
func TestMatMulKernelsBitForBit(t *testing.T) {
	for _, kr := range matmulTestKernels {
		t.Run(kr.name, func(t *testing.T) {
			for _, s := range matmulTestShapes {
				a, b := s.inputs()
				want := reference(kr.fused, a, b, s)
				for _, gap := range rowGaps {
					bs, ldb := spaced(b, s.k, s.n, gap)
					got := make([]float32, s.m*s.n)
					kr.f(got, a, bs, s.m, s.k, s.n, ldb)
					if differ := bitDiffs(got, want); differ > 0 {
						t.Errorf("%v, B's rows %d apart: %d of %d elements differ from the reference", s, ldb, differ, len(got))
					}
				}
			}
		})
	}
}

// bitDiffs returns how many elements of got and want, of equal length, differ
// in their bits. Bits, not values: == would equate −0 with +0.
func bitDiffs(got, want []float32) int {
	differ := 0
	for x := range got {
		if math.Float32bits(got[x]) != math.Float32bits(want[x]) {
			differ++
		}
	}
	return differ
}

// sentinel is a NaN with a payload, 0x7fc0dead. The hardware's NaNs have none
// (0x7fc00000), so no product of the tests gives these bits. A test fills C
// with it, and so sees which elements a kernel writes.
var sentinel = math.Float32frombits(0x7fc0dead)

// checkWritten returns nil if got, an m×n result, holds want's bits where
// written(i, j) holds and sentinel's everywhere else. Otherwise it returns an
// error for the first element that does not.
func checkWritten(got, want []float32, m, n int, written func(i, j int) bool) error {
	for i := range m {
		for j := range n {
			x := sentinel
			if written(i, j) {
				x = want[i*n+j]
			}
			if g := got[i*n+j]; math.Float32bits(g) != math.Float32bits(x) {
				return fmt.Errorf("c[%d,%d] = %v (%#08x), want %v (%#08x)",
					i, j, g, math.Float32bits(g), x, math.Float32bits(x))
			}
		}
	}
	return nil
}

// edgeShapes are the shapes of the tests of the kernels' edges: every m from
// 0 to 9 and n from 0 to 37 at k = 0, 1, 2 and 19. So no block of 4 rows, one
// and two of them, no block of 16 columns, one and two, and every remainder of
// m mod 4 and of n mod 16.
func edgeShapes() []matmulShape {
	var shapes []matmulShape
	for _, k := range []int{0, 1, 2, 19} {
		for m := range 10 {
			for n := range 38 {
				shapes = append(shapes, matmulShape{m, k, n})
			}
		}
	}
	return shapes
}

// colsKernel is a kernel on the columns [j0, j1) of C, whose rows are n apart:
// matmulBlockedCols, matmulNEONCols, matmulAVXCols, or matmulFastCols, one of
// them.
type colsKernel func(c, a, b []float32, m, k, n, ldb, j0, j1 int)

// testCols checks f, a kernel on the columns [j0, j1) of C, at the shapes of
// the edges (edgeShapes) and every 0 ≤ j0 ≤ j1 ≤ n, with B's rows apart by
// each of rowGaps: it gives the reference's bits in the columns [j0, j1), the
// fused one's if fused, and leaves the other columns as they were. An element
// written twice, once by the assembly's blocks and once by the columns left
// over, or by two tiles of matmulParallelTiled, would get the same bits both
// times, so only C filled with the sentinel shows it.
func testCols(t *testing.T, f colsKernel, fused bool) {
	t.Helper()
	for _, s := range edgeShapes() {
		a, b := s.inputs()
		want := reference(fused, a, b, s)
		got := make([]float32, s.m*s.n)
		for _, gap := range rowGaps {
			bs, ldb := spaced(b, s.k, s.n, gap)
			for j0 := 0; j0 <= s.n; j0++ {
				for j1 := j0; j1 <= s.n; j1++ {
					for x := range got {
						got[x] = sentinel
					}
					f(got, a, bs, s.m, s.k, s.n, ldb, j0, j1)
					if err := checkWritten(got, want, s.m, s.n, func(_, j int) bool { return j0 <= j && j < j1 }); err != nil {
						t.Errorf("%v, the columns [%d, %d), B's rows %d apart: %v", s, j0, j1, ldb, err)
					}
				}
			}
		}
	}
}

// TestMatMulBlockedCols checks the part of matmulBlocked that matmulNEON calls
// for the columns that do not fill a block of 16, and matmulParallelTiled for
// each block of a tile on the Go kernel: testCols.
func TestMatMulBlockedCols(t *testing.T) { testCols(t, matmulBlockedCols, false) }

// TestMatMulFastCols checks matmulFastCols, which matmulParallelTiled runs on
// each block of a tile (step 6b of tasks/10-gpt2.md): testCols. On arm64 it is
// matmulNEONCols, whose assembly then starts at every column j0, not only at
// multiples of 16, and runs on ⌊(j1−j0)/16⌋ blocks, with matmulBlockedCols on
// the columns left over; on amd64 with AVX2 it is matmulAVXCols, with avxCols
// on them; under purego it is matmulBlockedCols. A matmulFastCols that wrote
// all n columns would pass the tests of the tiled product, since each tile
// would write C's own bits, and fails here.
func TestMatMulFastCols(t *testing.T) { testCols(t, matmulFastCols, fastFused()) }

// asmPart is one part of an assembly kernel, which run calls on the whole of
// an m×k×n product with B's rows ldb apart, and the elements of C that it
// writes there: neonBlocks's 4×16 blocks, say, or avxRows's 1×16 blocks in
// every row.
type asmPart struct {
	name   string
	run    func(c, a, b []float32, s matmulShape, ldb int)
	writes func(s matmulShape, i, j int) bool
}

// blocksOf and rowsOf are where an assembly kernel's 4×16 and 1×16 blocks are,
// run on all of C: in the rows of whole blocks of 4, or in every row, and in
// the columns of whole blocks of 16.
func blocksOf(s matmulShape, i, j int) bool { return i < s.m-s.m%4 && rowsOf(s, i, j) }
func rowsOf(s matmulShape, _, j int) bool   { return j < s.n-s.n%16 }

// testAsm checks an assembly kernel and its parts against the fused reference,
// bit for bit, at the shapes of the edges (edgeShapes), with B's rows apart by
// each of rowGaps. Each part must write every element that it owns with the
// reference's bits, and leave every other one as it was (checkWritten). With
// TestMatMulBlockedCols, or with the part of the columns left over among the
// parts, this shows that the kernel writes each element of C once, by one of
// its parts, which the bits of a whole product cannot show. Then the kernel,
// all of its parts, must give all of the reference's bits.
// TestMatMulKernelsBitForBit runs it on the shapes of every kernel, and
// TestMatMulKernelsInBounds against pages that cannot be read.
func testAsm(t *testing.T, parts []asmPart, kernel func(c, a, b []float32, m, k, n, ldb int)) {
	t.Helper()
	for _, s := range edgeShapes() {
		a, b := s.inputs()
		want := reference(true, a, b, s)
		for _, gap := range rowGaps {
			bs, ldb := spaced(b, s.k, s.n, gap)
			for _, part := range parts {
				got := slices.Repeat([]float32{sentinel}, s.m*s.n)
				part.run(got, a, bs, s, ldb)
				if err := checkWritten(got, want, s.m, s.n, func(i, j int) bool { return part.writes(s, i, j) }); err != nil {
					t.Errorf("%v, B's rows %d apart: %s: %v", s, ldb, part.name, err)
				}
			}
			got := slices.Repeat([]float32{sentinel}, s.m*s.n)
			kernel(got, a, bs, s.m, s.k, s.n, ldb)
			if differ := bitDiffs(got, want); differ > 0 {
				t.Errorf("%v, B's rows %d apart: %d of %d elements differ from the reference", s, ldb, differ, len(want))
			}
		}
	}
}

// testAsmPanics: an assembly kernel on the columns [j0, j1), checked by
// checkAsm, panics before its assembly runs when a buffer is one element too
// short for its product, which would read or write past its end, and when the
// columns are outside [0, n) or reversed, which would move its start. At
// 4×4×16 the product is one 4×16 block, and nothing is left for the columns
// left over, whose Go kernel's bounds checks would panic otherwise. B is too
// short twice: for its rows n apart, and for its rows n + 4 apart though it
// would hold them n apart. The assembly does not run, so this holds on a
// processor that could not run it.
func testAsmPanics(t *testing.T, f colsKernel) {
	t.Helper()
	const m, k, n = 4, 4, 16
	buffers := func(da, db, dc int) (c, a, b []float32) {
		return make([]float32, m*n+dc), make([]float32, m*k+da), make([]float32, k*n+db)
	}
	testPanics(t, []panicCase{
		{"a short", func() { c, a, b := buffers(-1, 0, 0); f(c, a, b, m, k, n, n, 0, n) }},
		{"b short", func() { c, a, b := buffers(0, -1, 0); f(c, a, b, m, k, n, n, 0, n) }},
		{"c short", func() { c, a, b := buffers(0, 0, -1); f(c, a, b, m, k, n, n, 0, n) }},
		{"b short for its stride", func() {
			c, a, b := buffers(0, span(k, n, n+4)-1-k*n, 0)
			f(c, a, b, m, k, n, n+4, 0, n)
		}},
		{"a column before 0", func() { c, a, b := buffers(0, 0, 0); f(c, a, b, m, k, n, n, -1, n) }},
		{"the columns reversed", func() { c, a, b := buffers(0, 0, 0); f(c, a, b, m, k, n, n, 9, 8) }},
		{"a column past n", func() { c, a, b := buffers(0, 0, 0); f(c, a, b, m, k, n, n, 0, n+1) }},
	})
}

// inTiles returns matmulFastCols run over the tiles of cols columns of C, one
// after another on the calling goroutine, all the rows at once: the blocks of
// matmulParallelTiled, but on the test's goroutine, for the tests that the
// parallel kernels cannot run on (TestMatMulKernelsInBounds).
func inTiles(cols int) func(c, a, b []float32, m, k, n, ldb int) {
	return func(c, a, b []float32, m, k, n, ldb int) {
		for j0 := 0; j0 < n; j0 += cols {
			matmulFastCols(c, a, b, m, k, n, ldb, j0, min(j0+cols, n))
		}
	}
}

// TestTileCols: a B of at most wholeBytes is one tile of all n columns, and a
// larger one is cut into tiles of tileWidth columns (step 6b of
// tasks/10-gpt2.md).
func TestTileCols(t *testing.T) {
	for _, c := range []struct {
		name string
		k, n int
		want int
	}{
		{"16 MiB exactly", 1024, 4096, 4096},
		{"a column more", 1024, 4097, tileWidth},
		{"GPT-2's head", 768, 50257, tileWidth},
		{"k = 0, no bytes", 0, 50257, 50257},
		{"n = 0", 768, 0, 1},
	} {
		if got := tileCols(c.k, c.n); got != c.want {
			t.Errorf("%s: tileCols(%d, %d) = %d, want %d", c.name, c.k, c.n, got, c.want)
		}
	}
	if tileWidth%16 != 0 {
		t.Errorf("tileWidth = %d, not a multiple of 16: every tile would leave columns to the Go kernel", tileWidth)
	}
}

// TestMatMulDispatch runs MatMul just below parallelMin, where it uses
// matmulFast, and at it, where it uses matmulParallel. Either way the
// result is the reference's bit for bit (derivation 6), the fused one where
// matmulFast is (fastFused); which kernel ran shows only in the speed.
func TestMatMulDispatch(t *testing.T) {
	const n = 64
	m := parallelMin / (n * n)
	for _, s := range []matmulShape{{m - 1, n, n}, {m, n, n}} {
		t.Run(s.String(), func(t *testing.T) {
			a, b := s.inputs()
			want := reference(fastFused(), a, b, s)
			got := MatMul(FromSlice(a, s.m, s.k), FromSlice(b, s.k, s.n))
			if differ := bitDiffs(got.Data, want); differ > 0 {
				t.Errorf("%d of %d elements differ from the reference", differ, len(want))
			}
		})
	}
}

// TestMatMul checks the wrapper: shapes, views as inputs, and empty
// dimensions. A view as A, and one as B whose rows are not contiguous, are
// copied; a B whose rows are, the first columns of a wider matrix or a row
// broadcast down, is read in place, with its rows further apart than n or 0
// apart. The values are small integers, so float32 holds every product and sum
// exactly.
func TestMatMul(t *testing.T) {
	tests := []struct {
		name      string
		a, b      *Tensor
		wantShape []int
		wantData  []float32
	}{
		// The product from TestMatMulRef.
		{"(2,3)·(3,2)", FromSlice([]float32{1, -2, 3, -4, 5, -6}, 2, 3), FromSlice([]float32{7, 8, 9, 10, 11, 12}, 3, 2),
			[]int{2, 2}, []float32{22, 24, -49, -54}},
		// [[0 3] [1 4] [2 5]] · [[1] [10]]: the strided view is copied first.
		{"strided (3,2)·(2,1)", transposedView(), FromSlice([]float32{1, 10}, 2, 1), []int{3, 1}, []float32{30, 41, 52}},
		// [[1 10 100]] · [[0 3] [1 4] [2 5]]: B's rows are not contiguous, so it is copied too.
		{"(1,3)·strided (3,2)", FromSlice([]float32{1, 10, 100}, 1, 3), transposedView(), []int{1, 2}, []float32{210, 543}},
		// [[1 2] [3 4]] · the first two columns of [[5 6 −1] [7 8 −1]].
		{"(2,2)·the first columns of (2,3)", FromSlice([]float32{1, 2, 3, 4}, 2, 2),
			&Tensor{Data: []float32{5, 6, -1, 7, 8, -1}, Shape: []int{2, 2}, Strides: []int{3, 1}}, []int{2, 2}, []float32{19, 22, 43, 50}},
		// [[1 2 3]] · [[1 10] [1 10] [1 10]], one row broadcast down.
		{"(1,3)·a broadcast (3,2)", FromSlice([]float32{1, 2, 3}, 1, 3), FromSlice([]float32{1, 10}, 2).BroadcastTo(3, 2),
			[]int{1, 2}, []float32{6, 60}},
		{"(1,1)·(1,1)", FromSlice([]float32{3}, 1, 1), FromSlice([]float32{-2}, 1, 1), []int{1, 1}, []float32{-6}},
		{"k = 0", New(2, 0), New(0, 3), []int{2, 3}, []float32{0, 0, 0, 0, 0, 0}},
		{"m = 0", New(0, 3), New(3, 2), []int{0, 2}, nil},
		{"n = 0", New(2, 3), New(3, 0), []int{2, 0}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkTensor(t, MatMul(tt.a, tt.b), tt.wantShape, tt.wantData)
		})
	}
}

func TestMatMulPanics(t *testing.T) {
	testPanics(t, []panicCase{
		{"inner dimensions differ", func() { MatMul(New(2, 3), New(2, 3)) }},
		{"a is 1-D", func() { MatMul(New(3), New(3, 2)) }},
		{"b is 1-D", func() { MatMul(New(2, 3), New(3)) }},
		{"b is 3-D", func() { MatMul(New(2, 3), New(3, 2, 1)) }},
		{"scalars", func() { MatMul(New(), New()) }},
		// With m > 0 either would loop forever, as i₀ += t never reaches m. With
		// m = 0 a missing check fails fast instead: there is no panic.
		{"tile size 0", func() { matmulTiledBy(nil, nil, nil, 0, 0, 0, 0, 0) }},
		{"negative tile size", func() { matmulTiledBy(nil, nil, nil, 0, 0, 0, 0, -1) }},
		// Without the check, the caller would do all the work alone.
		{"0 workers", func() { matmulParallelBy(nil, nil, nil, 0, 0, 0, 0, 0) }},
	})
}

// benchmarkShapes are the sizes from the benchmark protocol: square
// N = 64 … 2048, which crosses the cache sizes, and an MLP layer,
// (2048×256)·(256×1024).
var benchmarkShapes = []matmulShape{
	{64, 64, 64}, {128, 128, 128}, {256, 256, 256}, {512, 512, 512},
	{1024, 1024, 1024}, {2048, 2048, 2048},
	{2048, 256, 1024},
}

// BenchmarkMatMul runs every kernel on the sizes from the benchmark protocol.
func BenchmarkMatMul(b *testing.B) {
	benchmarkKernels(b, matmulKernels, benchmarkShapes)
}

// BenchmarkTileSize sweeps matmulTiled's tile size around the 64 that
// derivation 5 suggests (step 8). Its name leaves out MatMul, so the
// benchmark protocol (-bench MatMul) skips it.
func BenchmarkTileSize(b *testing.B) {
	benchmarkKernels(b, kernelsBy("tiled", false, matmulTiledBy, 16, 32, 64, 128, 256), benchmarkShapes)
}

// BenchmarkWorkers measures matmulParallelBy's speedup over matmulFast, the
// kernel that each of its workers runs, with 1, 2, 4 and 8 workers (step 10;
// matmulFast was matmulBlocked then). Besides the protocol sizes it runs
// N = 32 and 48, between which parallelism starts to pay off. Like
// BenchmarkTileSize, the benchmark protocol skips it.
func BenchmarkWorkers(b *testing.B) {
	kernels := slices.Concat([]matmulKernel{{"fast", matmulFast, fastFused()}},
		kernelsBy("parallel", fastFused(), matmulParallelBy, 1, 2, 4, 8))
	benchmarkKernels(b, kernels, slices.Concat([]matmulShape{{32, 32, 32}, {48, 48, 48}}, benchmarkShapes))
}

// tileShapes are the products of BenchmarkTiles (step 6b of tasks/10-gpt2.md):
// GPT-2's head on the 512 rows that a window of an evaluation scores, its B
// 154 MB, and on the one row of a cached step, which B whole leaves to one
// core and tiles share among all; products at d = 768 whose B is 12.6, 25 and
// 50 MB, around the M3's L2 of 16 MB; and a weight's gradient Xᵀ·dY at
// B·T = 8192 rows and 1024 outputs, whose B of 32 MB is tall, k = 8192.
var tileShapes = []matmulShape{
	{512, 768, 50257}, {1, 768, 50257}, {512, 768, 4096}, {512, 768, 8192}, {512, 768, 16384}, {256, 8192, 1024},
}

// BenchmarkTiles runs matmulParallelTiled on every core with B whole and in
// tiles of 64 to 1024 columns, on tileShapes: where tileWidth goes. Like
// BenchmarkTileSize, the benchmark protocol skips it:
//
//	go test -run '^$' -bench Tiles ./internal/tensor
func BenchmarkTiles(b *testing.B) {
	w := runtime.GOMAXPROCS(0)
	whole := matmulKernel{"whole", func(c, a, b []float32, m, k, n, ldb int) {
		matmulParallelTiled(c, a, b, m, k, n, ldb, w, fastRows(), max(n, 1))
	}, fastFused()}
	tiled := kernelsBy("cols", fastFused(), func(c, a, b []float32, m, k, n, ldb, cols int) {
		matmulParallelTiled(c, a, b, m, k, n, ldb, w, fastRows(), cols)
	}, 64, 128, 256, 512, 1024)
	benchmarkKernels(b, slices.Concat([]matmulKernel{whole}, tiled), tileShapes)
}

// blockShapes are the products of BenchmarkBlockRows (step 3 of
// tasks/12b-cuda.md), m×k by k×n: 1024³; from a step of S (d = 128) the
// gradients of Out's and Proj's weights, 128 rows; from a step of M (d = 256)
// Fc₁ and the gradient of its weight, and the head's dY, k = 4096; from GPT-2's
// evaluation Fc₂, k = 3072.
var blockShapes = []matmulShape{
	{1024, 1024, 1024}, {128, 2048, 128}, {128, 2048, 384}, {2048, 256, 1024}, {256, 2048, 1024},
	{2048, 4096, 256}, {1024, 3072, 768},
}

// BenchmarkBlockRows runs matmulParallelTiled on every core in blocks of 4 to
// 128 rows, with the tiles of tileCols, on blockShapes: where packedRows goes.
// Taller blocks share a copy of B's strips among more panels of matmulAVX, and
// leave fewer blocks to the workers. Like BenchmarkTileSize, the benchmark
// protocol skips it:
//
//	go test -run '^$' -bench BlockRows ./internal/tensor
func BenchmarkBlockRows(b *testing.B) {
	w := runtime.GOMAXPROCS(0)
	benchmarkKernels(b, kernelsBy("rows", fastFused(), func(c, a, b []float32, m, k, n, ldb, rows int) {
		matmulParallelTiled(c, a, b, m, k, n, ldb, w, rows, tileCols(k, n))
	}, 4, 16, 32, 64, 128), blockShapes)
}

// rowShapes are the products of one row in a cached step of generation (step 7
// of tasks/09-inference.md): Proj, Out, Fc₁, Fc₂ and the head, then a head's
// Q·Kᵀ and A·V at the full window, at phase 8's wider M (d = 256, d_h = 32,
// T = 256, V = 4096) and at GPT-2's shape (d = 768, d_h = 64, T = 1024,
// V = 50,257).
var rowShapes = []matmulShape{
	{1, 256, 768}, {1, 256, 256}, {1, 256, 1024}, {1, 1024, 256}, {1, 256, 4096}, {1, 32, 256}, {1, 256, 32},
	{1, 768, 2304}, {1, 768, 768}, {1, 768, 3072}, {1, 3072, 768}, {1, 768, 50257}, {1, 64, 1024}, {1, 1024, 64},
}

// BenchmarkOneRow runs the kernels of a product of one row on rowShapes: the
// Go kernel's, matmulBlocked's leftover rows, and matmulFast, which is
// matmulNEON on arm64 and matmulAVX on amd64 with AVX2. Like
// BenchmarkTileSize, the benchmark protocol skips it:
//
//	go test -run '^$' -bench OneRow ./internal/tensor
func BenchmarkOneRow(b *testing.B) {
	benchmarkKernels(b, []matmulKernel{{"blocked", matmulBlocked, false}, {"fast", matmulFast, fastFused()}}, rowShapes)
}

// benchmarkKernels runs each kernel on each of the shapes. Besides ns/op it
// reports GFLOPS, 2·m·k·n per product (derivation 5); after the loop, b.N
// holds the total number of iterations.
func benchmarkKernels(b *testing.B, kernels []matmulKernel, shapes []matmulShape) {
	for _, kr := range kernels {
		b.Run(kr.name, func(b *testing.B) {
			for _, s := range shapes {
				b.Run(s.String(), func(b *testing.B) {
					x, y := s.inputs() // not a, b: b is the benchmark
					c := make([]float32, s.m*s.n)
					for b.Loop() {
						kr.f(c, x, y, s.m, s.k, s.n, s.n)
					}
					flops := 2 * float64(s.m) * float64(s.k) * float64(s.n)
					b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
				})
			}
		})
	}
}
