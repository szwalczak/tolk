package tensor_test

import (
	"fmt"
	"runtime"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/tensor/tensortest"
	"tolk/internal/testutil"
)

// TestMatMulBits holds what MatMul's contract says of its rounding (D4 and D5
// of tasks/12b-cuda.md): each entry sums its terms in order from 0, by a fused
// multiply-add, whose bits tensortest.FMA32 gives, where MatMulFused says so,
// on arm64 and on amd64 with the AVX2 kernel; and on amd64 without it, which
// the module builds for GOAMD64=v1, by a product and a sum that round one
// after the other (tensortest.MulAdd32). The shapes take every kernel of a
// product: one row, blocks of 4×16 with rows and columns left over, and one
// large enough for every core. The two ways of rounding must differ on each of
// them, or the test could not tell which one ran.
func TestMatMulBits(t *testing.T) {
	switch runtime.GOARCH {
	case "arm64", "amd64":
	default:
		t.Skipf("how Go rounds x*y + z on %s is not written down", runtime.GOARCH)
	}
	ours, other := tensortest.MulAdd32, tensortest.FMA32
	if tensor.MatMulFused() {
		ours, other = other, ours
	}
	t.Logf("%s: MatMulFused %t", runtime.GOARCH, tensor.MatMulFused())
	for _, s := range []struct{ m, k, n int }{{1, 64, 48}, {4, 19, 16}, {7, 33, 37}, {67, 65, 83}} {
		t.Run(fmt.Sprintf("%dx%dx%d", s.m, s.k, s.n), func(t *testing.T) {
			rng := tensor.NewRNG(1)
			a, b := tensor.Randn(rng, s.m, s.k), tensor.Randn(rng, s.k, s.n)
			got := tensor.MatMul(a, b).Data
			if !testutil.SameBits(got, tensortest.MatMulBy(ours, a.Data, b.Data, s.m, s.k, s.n)) {
				t.Errorf("MatMul has other bits than the reference of %s", runtime.GOARCH)
			}
			if testutil.SameBits(got, tensortest.MatMulBy(other, a.Data, b.Data, s.m, s.k, s.n)) {
				t.Error("fused and unfused steps give the same bits, so the shape tests nothing")
			}
		})
	}
}
