//go:build !(arm64 || amd64) || purego

package tensor

// matmulFast is the kernel that MatMul runs on one core: matmulBlocked here,
// where there is no kernel in assembly, NEON's (matmul_arm64.go) or AVX2's
// (matmul_amd64.go), or the build tag purego leaves it out.
func matmulFast(c, a, b []float32, m, k, n, ldb int) { matmulBlocked(c, a, b, m, k, n, ldb) }

// matmulFastCols is matmulFast on the columns [j0, j1) of C, which
// matmulParallelTiled runs on each of its blocks: matmulBlockedCols here.
func matmulFastCols(c, a, b []float32, m, k, n, ldb, j0, j1 int) {
	matmulBlockedCols(c, a, b, m, k, n, ldb, j0, j1)
}

// fastFused reports whether matmulFast fuses each step by an instruction of
// its own (MatMulFused): never here. matmulBlocked's steps round as Go's
// compiler rounds x*y + z, fused on arm64 under purego and not on amd64, which
// MatMulFused tells apart by GOARCH.
func fastFused() bool { return false }

// fastRows is the height of matmulParallelBy's blocks of rows: parallelRows,
// since matmulBlocked reads B in place, and every 4 rows read all of B's tile
// anyway.
func fastRows() int { return parallelRows }
