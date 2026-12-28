package tensor_test

import (
	"fmt"
	"runtime"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestMatMulBits holds what MatMul's contract says of its rounding (D4 of
// tasks/12b-cuda.md): each entry sums its terms in order from 0, on arm64 by a
// fused multiply-add, whose bits testutil.FMA32 gives, and on amd64, which the
// module builds for GOAMD64=v1, by a product and a sum that round one after the
// other (testutil.MulAdd32). The shapes take every kernel of a product: one
// row, blocks of 4×16 with rows and columns left over, and one large enough
// for every core. The two ways of rounding must differ on each of them, or the
// test could not tell which one ran.
func TestMatMulBits(t *testing.T) {
	var ours, other func(a, b, c float32) float32
	switch runtime.GOARCH {
	case "arm64":
		ours, other = testutil.FMA32, testutil.MulAdd32
	case "amd64":
		ours, other = testutil.MulAdd32, testutil.FMA32
	default:
		t.Skipf("how Go rounds x*y + z on %s is not written down", runtime.GOARCH)
	}
	for _, s := range []struct{ m, k, n int }{{1, 64, 48}, {4, 19, 16}, {7, 33, 37}, {67, 65, 83}} {
		t.Run(fmt.Sprintf("%dx%dx%d", s.m, s.k, s.n), func(t *testing.T) {
			rng := tensor.NewRNG(1)
			a, b := tensor.Randn(rng, s.m, s.k), tensor.Randn(rng, s.k, s.n)
			got := tensor.MatMul(a, b).Data
			if !testutil.SameBits(got, testutil.MatMulBy(ours, a, b).Data) {
				t.Errorf("MatMul has other bits than the reference of %s", runtime.GOARCH)
			}
			if testutil.SameBits(got, testutil.MatMulBy(other, a, b).Data) {
				t.Error("fused and unfused steps give the same bits, so the shape tests nothing")
			}
		})
	}
}
