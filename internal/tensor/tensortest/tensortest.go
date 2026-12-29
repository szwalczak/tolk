// Package tensortest holds the two ways that a step of a product's sum
// rounds, a·b + c rounded once and rounded twice, and the matrix product by
// either, for the tests of tensor and of the packages above it (D4 and
// derivation 4 of tasks/12b-cuda.md). It is not part of testutil because
// testutil imports tensor, so tensor's own tests could not reach it there, and
// they check the AVX2 kernel against it (step 3).
package tensortest

import (
	"fmt"
	"math"
)

// FMA32 returns a·b + c rounded once to float32, to the nearest and ties to
// even, as a processor's fused multiply-add of float32 does (arm64's FMADDS,
// x86's VFMADD231SS): computed in float64, so that it gives those bits on a
// processor that has no such instruction too (derivation 4 of
// tasks/12b-cuda.md). Of a NaN only that it is one is promised, not its bits.
//
//	p = a·b          exact: 24 + 24 bits fit in float64's 53, so p + c has
//	                 the same bits whether the compiler fuses it or not
//	s = p + c        rounded to float64, with e = p + c − s exact by TwoSum
//	float32(s′)      where s′ = s, or if e ≠ 0 the float64 beside s on e's
//	                 side when the last bit of s is 0
//
// float32(s) alone, which is float32(math.FMA(a, b, c)), rounds twice. That is
// wrong when s lies halfway between two float32s and e ≠ 0: the sum lies on
// e's side of the midpoint, and s has forgotten it. A midpoint, as a float32,
// ends in 0 bits as a float64, so s′ leaves it to the right side. Elsewhere s′
// changes nothing: between s and the float64 beside it there is no midpoint.
func FMA32(a, b, c float32) float32 {
	p, z := float64(a)*float64(b), float64(c)
	s := p + z
	if math.IsInf(s, 0) || math.IsNaN(s) {
		return float32(s) // an operand is infinite or NaN: float32s cannot overflow p or s
	}
	y := s - p
	e := (p - (s - y)) + (z - y)
	if e != 0 && math.Float64bits(s)&1 == 0 {
		s = math.Nextafter(s, math.Copysign(math.Inf(1), e))
	}
	return float32(s)
}

// MulAdd32 returns a·b + c rounded twice to float32, the product and then the
// sum: what Go compiles x*y + z to on amd64 at GOAMD64=v1 (D4 of
// tasks/12b-cuda.md). The conversion keeps the compiler from fusing the two on
// arm64.
func MulAdd32(a, b, c float32) float32 { return float32(a*b) + c }

// MatMulBy returns the matrix product C = A·B of a (m×k) and b (k×n), each
// stored row by row, with each entry summed in tensor.MatMul's order, by step:
//
//	cᵢⱼ = 0,  then  cᵢⱼ = step(aᵢₚ, bₚⱼ, cᵢⱼ)  for p = 0, 1, …, k−1
//
// So with FMA32 it holds the bits of a product whose every step is fused, on
// any machine, and with MulAdd32 those of one that rounds twice: D4's two
// references (tasks/12b-cuda.md). It is for tests, a hundred times slower than
// tensor.MatMul. Panics unless len(a) = m·k and len(b) = k·n.
func MatMulBy(step func(a, b, c float32) float32, a, b []float32, m, k, n int) []float32 {
	if len(a) != m*k || len(b) != k*n {
		panic(fmt.Sprintf("tensortest: MatMulBy of %d and %d elements, want %d×%d and %d×%d", len(a), len(b), m, k, k, n))
	}
	c := make([]float32, m*n)
	for i := range m {
		for j := range n {
			var s float32
			for p := range k {
				s = step(a[i*k+p], b[p*n+j], s)
			}
			c[i*n+j] = s
		}
	}
	return c
}
