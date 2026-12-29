//go:build !purego

package tensor

import "testing"

// archKernels are the kernels of the machine's architecture: matmulNEON here.
var archKernels = []matmulKernel{{"neon", matmulNEON, true}}

// TestNEONBlocks checks the assembly against the fused reference: testAsm,
// with neonBlocks on its 4×16 blocks and neonRows on its 1×16 blocks, here in
// all m rows. The columns left over go to matmulBlockedCols, which
// TestMatMulBlockedCols checks.
func TestNEONBlocks(t *testing.T) {
	testAsm(t, []asmPart{
		{"neonBlocks", func(c, a, b []float32, s matmulShape, ldb int) {
			neonBlocks(c, a, b, s.m/4, s.n/16, s.k, s.n, ldb)
		}, blocksOf},
		{"neonRows", func(c, a, b []float32, s matmulShape, ldb int) {
			neonRows(c, a, b, s.m, s.n/16, s.k, s.n, ldb)
		}, rowsOf},
	}, matmulNEON)
}

// TestMatMulNEONPanics: matmulNEONCols checks its buffers and columns before
// its assembly runs (testAsmPanics).
func TestMatMulNEONPanics(t *testing.T) { testAsmPanics(t, matmulNEONCols) }
