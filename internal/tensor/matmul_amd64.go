//go:build !purego

package tensor

import "sync"

// The AVX2 kernel (D5 and derivation 5 of tasks/12b-cuda.md): the products of
// an amd64 machine, eight lanes of float32 at a time, every step one fused
// multiply-add, as NEON's are on arm64. It runs where the processor has AVX2
// and FMA and the OS saves the ymm registers (useAVX). Elsewhere, and under
// the build tag purego, the Go kernel runs (matmul_generic.go), which rounds
// each step twice, since Go does not fuse x*y + z on amd64 at GOAMD64=v1.

// useAVX says whether matmulFast runs the AVX2 kernel: the processor's answer
// at start (x86Features.avx2). It is the kernel's own switch, which the tests
// turn off to run the Go kernel on a machine that has AVX2. GODEBUG=cpu.fma=off
// would not reach it, and on Windows does not reach the runtime either
// (Results of step 2).
var useAVX = readX86().avx2()

// matmulFast is the kernel that MatMul runs on one core: matmulAVX here, if
// useAVX, and matmulBlocked otherwise.
func matmulFast(c, a, b []float32, m, k, n, ldb int) { matmulFastCols(c, a, b, m, k, n, ldb, 0, n) }

// matmulFastCols is matmulFast on the columns [j0, j1) of C, which
// matmulParallelTiled runs on each of its blocks: matmulAVXCols if useAVX,
// matmulBlockedCols otherwise.
func matmulFastCols(c, a, b []float32, m, k, n, ldb, j0, j1 int) {
	if useAVX {
		matmulAVXCols(c, a, b, m, k, n, ldb, j0, j1)
		return
	}
	matmulBlockedCols(c, a, b, m, k, n, ldb, j0, j1)
}

// fastFused reports whether matmulFast fuses each step by an instruction of
// its own (MatMulFused): where the AVX2 kernel runs.
func fastFused() bool { return useAVX }

// fastRows is the height of matmulParallelBy's blocks of rows: packedRows if
// useAVX, parallelRows otherwise.
func fastRows() int {
	if useAVX {
		return packedRows
	}
	return parallelRows
}

// packedRows is the height of matmulParallelBy's blocks for matmulAVX, which
// copies each strip of B once for each block (matmulAVXCols). In blocks of
// parallelRows, as NEON's are, each strip was copied for one panel of four
// rows, and the products of a step on four threads took twice as long as when
// B was read in place (Results of step 3). A copy takes about 8 cycles for a
// row of the strip (packStrip's 8 stores), and a panel 4 (its 8 fused
// multiply-adds, two a cycle), so the copy costs 8/R of a block of R rows: an
// eighth at 64. Taller blocks are fewer, and leave the workers less to share:
// 2 blocks for the 128 rows of a weight's gradient at d = 128. On the Xeon of
// step 3, two cores of two threads each, BenchmarkBlockRows's seven products
// took a geometric mean of 17, 47, 66, 108 and 101 GFLOPS at 4, 16, 32, 64 and
// 128 rows. 128 was faster where m ≥ 256, by up to a fifth, and half as fast
// at m = 128, where one block left a core idle (Results of step 3).
const packedRows = 64

// matmulAVX computes C = A·B like matmulNaive (same buffers and overlap rule)
// in three parts of assembly: avxBlocks for the 4×16 blocks of C, avxRows for
// the 1×16 blocks of the rows left over (m mod 4: all of a product of one row),
// and avxCols for the columns that do not fill a block of 16, one entry at a
// time. Each cᵢⱼ gets its terms in the order p = 0 … k−1, starting from 0,
// every one fused, so C has the bits of the reference product by FMA32 (D4
// and derivation 5 of tasks/12b-cuda.md), which are arm64's. matmulBlocked's
// are not: it rounds each step twice. Only on a processor where useAVX holds.
//
// The assembly has no bounds checks, so matmulAVXCols checks the lengths first
// (checkAsm).
func matmulAVX(c, a, b []float32, m, k, n, ldb int) { matmulAVXCols(c, a, b, m, k, n, ldb, 0, n) }

// matmulAVXCols is matmulAVX on the columns [j0, j1) of C, whose rows are
// still n apart, as B's are ldb: avxBlocks and avxRows on the 16·⌊(j1−j0)/16⌋
// columns from j0, a strip of 16 at a time, and avxCols on the rest of
// [j0, j1). The other columns are left unchanged. Each cᵢⱼ gets the bits of
// matmulAVX. With k = 0 there is no row of B to start at column j0, so the
// columns are cleared here, a sum of no terms being +0, as matmulNaive's is.
// Panics unless the lengths are matmulNaive's and 0 ≤ j0 ≤ j1 ≤ n (checkAsm).
//
// Each strip of B, k rows of 16 columns, is copied into a buffer of its own
// first, its rows 16 apart (packStrip), and every panel of four rows of C then
// reads it there. Read in place, the strip's rows are ldb apart, 4 KB at
// n = 1024: each lies in a page of its own, where no prefetcher follows them,
// and all of them in 16 of a Cascade Lake's 1024 sets of L2, which holds 256
// of them. A panel that reads all of B in place took it from L3 again, and a
// core reached 28% of its peak at 1024³ (Results of step 3). Packed, the strip
// is one run of 64·k bytes, which the next panel finds in L1 or L2. The order
// of each cᵢⱼ's terms does not change, nor do its bits. The copy is made once
// for each call, so the panels of a call share it: matmulParallelBy calls it
// on blocks of packedRows rows. With fewer than four rows there is no panel to
// share the copy, and B is read in place: a product of one row reads each
// entry of B once either way.
func matmulAVXCols(c, a, b []float32, m, k, n, ldb, j0, j1 int) {
	checkAsm(c, a, b, m, k, n, ldb, j0, j1)
	if m == 0 || j0 == j1 {
		return
	}
	if k == 0 {
		for i := range m {
			clear(c[i*n+j0 : i*n+j1])
		}
		return
	}
	w := (j1 - j0) / 16 * 16 // the columns from j0 in strips of 16
	m4 := m - m%4            // the rows in panels of 4
	switch {
	case w == 0:
	case m4 == 0:
		avxRows(c[j0:], a, b[j0:], m, w/16, k, n, ldb)
	default:
		buf := strips.Get().(*[]float32)
		if cap(*buf) < 16*k {
			*buf = make([]float32, 16*k)
		}
		s := (*buf)[:16*k]
		for j := j0; j < j0+w; j += 16 {
			packStrip(s, b[j:], k, ldb)
			avxBlocks(c[j:], a, s, m/4, 1, k, n, 16)
			if m4 < m {
				avxRows(c[m4*n+j:], a[m4*k:], s, m-m4, 1, k, n, 16)
			}
		}
		strips.Put(buf)
	}
	if j0+w < j1 {
		avxCols(c[j0+w:], a, b[j0+w:], m, j1-j0-w, k, n, ldb)
	}
}

// strips holds the buffers that matmulAVXCols packs B's strips into, one for
// each product in flight. Once each has grown to the longest strip, a step
// allocates none (D10 of tasks/08-tinystories.md).
var strips = sync.Pool{New: func() any { return new([]float32) }}

// packStrip copies 16 columns of B, k rows ldb apart, into s, 16 apart:
//
//	s[16p … 16p+15] = b[p·ldb … p·ldb+15]  for p = 0 … k−1
//
// Each row goes through a local array. Assigned from b to s at once, it was a
// call of runtime.memmove for every 64 bytes, since the compiler cannot tell
// that two slices do not overlap; through a local it is four moves of 16 bytes
// in and four out (Results of step 3).
//
// Panics unless len(s) ≥ 16k and len(b) ≥ (k−1)·ldb + 16, by Go's checks.
func packStrip(s, b []float32, k, ldb int) {
	for p := range k {
		row := [16]float32(b[p*ldb:])
		*(*[16]float32)(s[16*p:]) = row
	}
}

// avxBlocks computes the 4×16 blocks of C = A·B in rows [0, 4·panels) and
// columns [0, 16·blocks), in amd64 assembly (matmul_amd64.s). Buffers as in
// matmulNaive: a holds A (m×k), b holds B (k×n) with its rows ldb apart, and c
// receives C (m×n), row by row, so it reads and writes only within them when
// 4·panels ≤ m and 16·blocks ≤ n. Nothing is checked: matmulAVXCols checks for
// it. Only on a processor where useAVX holds.
//
// For the block of rows i … i+3 and columns j … j+15, each step p adds a
// column of A times a row of B, as neonBlocks does, eight columns of C to a
// ymm register (derivation 5):
//
//	c[i+r, j … j+15] += a[i+r, p]·b[p, j … j+15]  for r = 0 … 3,  p = 0 … k−1
//
// The 8 sums start from 0, and each step adds to them with one fused
// multiply-add per lane (VFMADD231PS), so each cᵢⱼ gets FMA32's bits in
// matmulNaive's order. Elements of C outside the blocks are left unchanged.
// With panels or blocks 0 it returns at once, and with k = 0 it writes zeros.
//
//go:noescape
func avxBlocks(c, a, b []float32, panels, blocks, k, n, ldb int)

// avxRows computes the 1×16 blocks of C = A·B in rows [0, rows) and columns
// [0, 16·blocks), in amd64 assembly (matmul_amd64.s): avxBlocks one row at a
// time, for the rows that do not fill a block of 4, as neonRows does. Buffers
// as in avxBlocks, and it reads and writes only within them when rows ≤ m and
// 16·blocks ≤ n. Nothing is checked: matmulAVXCols checks for it. Only on a
// processor where useAVX holds.
//
// For row i and the columns j … j+15, each step p adds a[i, p] times a row of
// B to two ymm registers:
//
//	c[i, j … j+15] += a[i, p]·b[p, j … j+15]  for p = 0 … k−1
//
// with one VFMADD231PS per lane, as in avxBlocks. Two sums are two chains of
// fused multiply-adds, which a core with two units of a latency of 4 cycles
// runs at a quarter of its peak; a product of one row reads each entry of B
// once, and waits for B's loads anyway (D8 of tasks/09-inference.md). Elements
// of C outside the blocks are left unchanged. With rows or blocks 0 it returns
// at once, and with k = 0 it writes zeros.
//
//go:noescape
func avxRows(c, a, b []float32, rows, blocks, k, n, ldb int)

// avxCols computes C = A·B in rows [0, rows) and columns [0, cols), one entry
// at a time, in amd64 assembly (matmul_amd64.s): the columns that do not fill
// a block of 16. Buffers as in avxBlocks, and it reads and writes only within
// them when rows ≤ m and cols ≤ n. Nothing is checked: matmulAVXCols checks
// for it. Only on a processor where useAVX holds.
//
// Each entry is a dot product of row i of A and column j of B, by scalar fused
// multiply-adds (VFMADD231SS) in the order p = 0 … k−1 from 0:
//
//	c[i, j] = Σₚ a[i, p]·b[p, j]
//
// so it has the bits of avxBlocks's entries, and of FMA32's reference. NEON's
// kernel leaves these columns to matmulBlockedCols, which Go fuses on arm64;
// on amd64 it does not (derivation 5). One chain at a time runs at the
// latency of one instruction, an eighth of a core's scalar rate, but at most 15
// columns take it. Elements of C outside them are left unchanged. With rows or
// cols 0 it returns at once, and with k = 0 it writes zeros.
//
//go:noescape
func avxCols(c, a, b []float32, rows, cols, k, n, ldb int)
