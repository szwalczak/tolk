//go:build !purego

package tensor

// The NEON kernel (D18 and derivation 10 of tasks/08-tinystories.md): the
// products of an arm64 machine, four lanes of float32 at a time. The build tag
// purego leaves it out, and the Go kernel runs instead (matmul_generic.go).

// matmulFast is the kernel that MatMul runs on one core: matmulNEON here,
// matmulBlocked where there is no NEON kernel.
func matmulFast(c, a, b []float32, m, k, n, ldb int) { matmulNEON(c, a, b, m, k, n, ldb) }

// matmulFastCols is matmulFast on the columns [j0, j1) of C, which
// matmulParallelTiled runs on each of its blocks: matmulNEONCols here,
// matmulBlockedCols where there is no NEON kernel.
func matmulFastCols(c, a, b []float32, m, k, n, ldb, j0, j1 int) {
	matmulNEONCols(c, a, b, m, k, n, ldb, j0, j1)
}

// fastFused reports whether matmulFast fuses each step by an instruction of
// its own (MatMulFused): NEON's FMLA, always.
func fastFused() bool { return true }

// fastRows is the height of matmulParallelBy's blocks of rows: parallelRows,
// since NEON reads B in place, and every 4 rows read all of B's tile anyway.
func fastRows() int { return parallelRows }

// matmulNEON computes C = A·B like matmulNaive (same buffers and overlap rule)
// in three parts: neonBlocks for the 4×16 blocks of C, neonRows for the 1×16
// blocks of the rows left over (m mod 4: all of a product of one row, step 7 of
// tasks/09-inference.md), and matmulBlockedCols for the columns that do not
// fill a block of 16, in 4×4 blocks and then one at a time. Each cᵢⱼ gets its
// terms in the order p = 0 … k−1, starting from 0, every one fused, so the
// result is matmulBlocked's to the bit (derivation 10).
//
// The assembly has no bounds checks, so matmulNEONCols checks the lengths
// first (checkAsm).
func matmulNEON(c, a, b []float32, m, k, n, ldb int) { matmulNEONCols(c, a, b, m, k, n, ldb, 0, n) }

// matmulNEONCols is matmulNEON on the columns [j0, j1) of C, whose rows are
// still n apart, as B's are ldb (step 6b of tasks/10-gpt2.md): the assembly on
// the 16·⌊(j1−j0)/16⌋ columns from j0, reading C and B from column j0 on, and
// matmulBlockedCols on the rest of [j0, j1). The other columns are left
// unchanged. Each cᵢⱼ gets matmulBlocked's bits, as in matmulNEON. With k = 0
// there is no row of B to start at column j0, and matmulBlockedCols writes the
// zeros. Panics unless the lengths are matmulNEON's and 0 ≤ j0 ≤ j1 ≤ n.
func matmulNEONCols(c, a, b []float32, m, k, n, ldb, j0, j1 int) {
	checkAsm(c, a, b, m, k, n, ldb, j0, j1)
	w := 0 // the columns from j0 that the assembly computes
	if m > 0 && k > 0 {
		w = (j1 - j0) / 16 * 16
		neonBlocks(c[j0:], a, b[j0:], m/4, w/16, k, n, ldb)
		if m4 := m - m%4; m4 < m {
			neonRows(c[m4*n+j0:], a[m4*k:], b[j0:], m-m4, w/16, k, n, ldb)
		}
	}
	matmulBlockedCols(c, a, b, m, k, n, ldb, j0+w, j1)
}

// neonBlocks computes the 4×16 blocks of C = A·B in rows [0, 4·panels) and
// columns [0, 16·blocks), in arm64 assembly (matmul_arm64.s). Buffers as in
// matmulNaive: a holds A (m×k), b holds B (k×n) with its rows ldb apart, and c
// receives C (m×n), row by row, so it reads and writes only within them when
// 4·panels ≤ m and 16·blocks ≤ n. Nothing is checked: matmulNEON checks for
// it.
//
// For the block of rows i … i+3 and columns j … j+15, each step p adds a
// column of A times a row of B, as matmulBlocked's 4×4 block does, but four
// columns of C to a vector register:
//
//	c[i+r, j … j+15] += a[i+r, p]·b[p, j … j+15]  for r = 0 … 3,  p = 0 … k−1
//
// The 16 sums start from 0 and each step adds to them with one fused
// multiply-add per lane (FMLA), where matmulBlocked has one FMADDS, so each
// cᵢⱼ gets matmulBlocked's bits. Elements of C outside the blocks are left
// unchanged. With panels or blocks 0 it returns at once, and with k = 0 it
// writes zeros.
//
//go:noescape
func neonBlocks(c, a, b []float32, panels, blocks, k, n, ldb int)

// neonRows computes the 1×16 blocks of C = A·B in rows [0, rows) and columns
// [0, 16·blocks), in arm64 assembly (matmul_arm64.s): neonBlocks one row at a
// time, for the rows that do not fill a block of 4 (step 7 of
// tasks/09-inference.md). Buffers as in neonBlocks, and it reads and writes
// only within them when rows ≤ m and 16·blocks ≤ n. Nothing is checked:
// matmulNEON checks for it.
//
// For row i and the columns j … j+15, each step p adds a[i, p] times a row of
// B to four vector registers:
//
//	c[i, j … j+15] += a[i, p]·b[p, j … j+15]  for p = 0 … k−1
//
// with one FMLA per lane, as in neonBlocks, so each cᵢⱼ gets matmulBlocked's
// bits. A product of one row, a step of generation, uses each entry of B once,
// so no block of rows can reuse it: the time goes to B's loads and to each
// sum's chain of FMLAs (D8 of tasks/09-inference.md). Elements of C outside the
// blocks are left unchanged. With rows or blocks 0 it returns at once, and with
// k = 0 it writes zeros.
//
//go:noescape
func neonRows(c, a, b []float32, rows, blocks, k, n, ldb int)
