package gpu

import (
	"fmt"
	"math"
	"testing"

	"tolk/internal/tensor"
)

// Derivation 10's bounds, by which the tests of the row ops and of GELU
// compare the GPU's float32 with the CPU's float64 (D6).

// u is the unit roundoff of float32, 2⁻²⁴.
const u = 0x1p-24

// half bounds the error of a rounding to nearest of a value of magnitude
// x ≥ 0 on the GPU: half an ulp of float32, at most u·x, for a normal, and
// 2⁻¹²⁶ below, where the M3 flushes a subnormal to zero (TestSubnormals).
// CUDA rounds to a subnormal there, within 2⁻¹⁵⁰, which 2⁻¹²⁶ covers.
func half(x float64) float64 { return max(u*x, 0x1p-126) }

// fnErrs is the error of each function that the kernels call, in ulp of
// float32 at the exact value, with fast math off (D5), on a device: exp,
// tanh, log, rsqrt and division. TestMath holds the device to them.
// A function within k ulp errs by at most 2k·half of its value, since an
// ulp of float32 is at most 2u times a normal value. Below 2⁻¹²⁶ a result
// may be flushed to zero, within 2⁻¹²⁶, which 2k·half covers for k ≥ ½.
type fnErrs struct{ exp, tanh, log, rsqrt, div float64 }

var (
	// metalErrs are the largest that TestMath measures on the M3, rounded up
	// to a half: 1.406, 2.206, 2.509, 0.500 and 0.500.
	metalErrs = fnErrs{exp: 1.5, tanh: 2.5, log: 3, rsqrt: 0.5, div: 0.5}
	// cudaErrs are the maxima that NVIDIA's guide documents for expf,
	// tanhf, logf and rsqrtf (derivation 8 of tasks/12b-cuda.md), from its
	// testing; division is correctly rounded at --prec-div=true. A bound
	// from them is the vendor's promise over every argument, not a sample.
	cudaErrs = fnErrs{exp: 2, tanh: 2, log: 1, rsqrt: 2, div: 0.5}
)

// ulps is the errors of the process's device, New's: CUDA's on a card, and
// Metal's otherwise.
func ulps() fnErrs {
	if c, err := New(); err == nil && onCard(c) {
		return cudaErrs
	}
	return metalErrs
}

// ev is a value of a kernel's computation, exact, with a bound on the error
// of the GPU's float32 value of it (derivation 10): v in float64, from the
// kernel's inputs, and e ≥ |v̂ − v| for the GPU's v̂. Its operations follow
// the kernel's, each with the error its operands carry and the rounding it
// adds. The bounds are rigorous, given the errors of the functions that
// TestMath measures.
type ev struct{ v, e float64 }

// in is an input of a kernel: exact.
func in(x float32) ev { return ev{v: float64(x)} }

// konst is a kernel's constant c, rounded to float32 once.
func konst(c float64) ev { return ev{c, math.Abs(float64(float32(c)) - c)} }

// mag is the largest magnitude that the GPU's value of a can have.
func (a ev) mag() float64 { return math.Abs(a.v) + a.e }

// rounded is the exact value v, which the GPU computes with an error of at
// most e before it rounds once to nearest: half an ulp more, at the largest
// magnitude the unrounded value can have.
func rounded(v, e float64) ev { return ev{v, e + half(math.Abs(v)+e)} }

// The operations of float32, each rounded once to nearest: |â ∘ b̂ − a ∘ b|
// before the rounding is the error that a and b carry through ∘.
func (a ev) add(b ev) ev { return rounded(a.v+b.v, a.e+b.e) }
func (a ev) sub(b ev) ev { return rounded(a.v-b.v, a.e+b.e) }
func (a ev) mul(b ev) ev {
	return rounded(a.v*b.v, math.Abs(a.v)*b.e+math.Abs(b.v)*a.e+a.e*b.e)
}

// fmaE is fma(a, b, c), a·b + c rounded once.
func fmaE(a, b, c ev) ev {
	return rounded(a.v*b.v+c.v, math.Abs(a.v)*b.e+math.Abs(b.v)*a.e+a.e*b.e+c.e)
}

// div is a/b, within the device's error of division (fnErrs):
// |â/b̂ − a/b| ≤ (|a|·e_b + |b|·e_a) / (|b|·(|b| − e_b)), for e_b < |b|.
func (a ev) div(b ev) ev {
	v, d := a.v/b.v, math.Abs(b.v)
	return fn(v, (math.Abs(a.v)*b.e+d*a.e)/(d*(d-b.e)), ulps().div)
}

// fn is the value v = f(a) of a function of the GPU within k ulp, whose
// argument's error moves it by at most e before f's own error: 2k·half more.
func fn(v, e, k float64) ev { return ev{v, e + 2*k*half(math.Abs(v)+e)} }

// exp: |exp(â) − exp(a)| ≤ exp(a + e_a)·e_a, the largest slope over [a − e_a, a + e_a].
func (a ev) exp() ev { return fn(math.Exp(a.v), math.Exp(a.v+a.e)*a.e, ulps().exp) }

// tanh: its slope 1 − tanh² is largest nearest 0.
func (a ev) tanh() ev {
	slope := 1.0
	if m := math.Abs(a.v) - a.e; m > 0 {
		slope = 1 - math.Pow(math.Tanh(m), 2)
	}
	return fn(math.Tanh(a.v), slope*a.e, ulps().tanh)
}

// log: its slope 1/x is largest at a − e_a, which must be above 0.
func (a ev) log() ev { return fn(math.Log(a.v), a.e/(a.v-a.e), ulps().log) }

// rsqrt is 1/√a: its slope ½·x^(−3/2) is largest at a − e_a, above 0.
func (a ev) rsqrt() ev {
	return fn(1/math.Sqrt(a.v), 0.5*math.Pow(a.v-a.e, -1.5)*a.e, ulps().rsqrt)
}

// sumE is the sum of the terms ts in float32 in any order, as a SIMD
// group's lanes and its simd_sum add them, or a warp's lanes and their
// butterfly: within γ_{n−1}·Σ|t̂| of the sum of the GPU's terms (derivation
// 5), which lie within Σ e of the exact ones, and 2⁻¹²⁶ more for each
// addition, whose result the M3 may flush to zero.
func sumE(ts []ev) ev {
	var s ev
	var abs float64
	for _, t := range ts {
		s.v += t.v
		s.e += t.e
		abs += t.mag()
	}
	n := max(len(ts)-1, 0)
	s.e += gamma(n)*abs + float64(n)*0x1p-126
	return s
}

// dotE is Σ a_i·b_i in float32 by fused multiply-adds and a simd_sum or a
// butterfly, in any order: within γ_n·Σ|â·b̂| of the GPU's terms' sum
// (derivation 5), and 2⁻¹²⁶ more for each fma or addition, whose result the
// M3 may flush to zero. The terms lie within |a|·e_b + |b|·e_a + e_a·e_b of
// the exact ones.
func dotE(a, b []ev) ev {
	var s ev
	var abs float64
	for i := range a {
		s.v += a[i].v * b[i].v
		s.e += math.Abs(a[i].v)*b[i].e + math.Abs(b[i].v)*a[i].e + a[i].e*b[i].e
		abs += a[i].mag() * b[i].mag()
	}
	s.e += gamma(len(a))*abs + float64(2*len(a))*0x1p-126
	return s
}

// worst keeps the largest ratio of an error to its bound, for a test's log.
type worst struct{ ratio float64 }

// within reports whether the GPU's got lies within the bound of x of the
// CPU's want, which rounds the exact value once from float64 (half an ulp
// more), and keeps the ratio of the error to that bound. The test's float64
// is not exact either: its roundings, 2⁻²⁹ of the float32 ones in each term,
// are covered by a millionth more.
func (w *worst) within(got float32, want float64, x ev) bool {
	bound := (x.e + half(math.Abs(x.v))) * (1 + 1e-6)
	err := math.Abs(float64(got) - want)
	if bound > 0 {
		w.ratio = max(w.ratio, err/bound)
	}
	return err <= bound
}

// String is the largest ratio, for a log.
func (w worst) String() string { return fmt.Sprintf("%.3f", w.ratio) }

// ulp32 is the spacing of float32 at |x|: 2^(⌊log₂|x|⌋ − 23) for a normal,
// 2⁻¹⁴⁹ below.
func ulp32(x float64) float64 {
	_, e := math.Frexp(math.Abs(x)) // |x| = f·2^e, f ∈ [0.5, 1)
	return math.Ldexp(1, max(e-24, -149))
}

// mathSrc is TestMath's kernel: z = f(x), or x/y, for the function `which`,
// in MSL, and mathCU the same in CUDA C.
const mathSrc = `
#include <metal_stdlib>
using namespace metal;

kernel void fns(device const float *x [[buffer(0)]],
                device const float *y [[buffer(1)]],
                device float *z [[buffer(2)]],
                constant uint2 &p [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
    if (i >= p.x) {
        return;
    }
    switch (p.y) {
    case 0: z[i] = exp(x[i]); break;
    case 1: z[i] = tanh(x[i]); break;
    case 2: z[i] = log(x[i]); break;
    case 3: z[i] = rsqrt(x[i]); break;
    default: z[i] = x[i] / y[i]; break;
    }
}
`

const mathCU = `
struct FnParams {
    unsigned n, which;
};

extern "C" __global__ void fns(const float *x, const float *y, float *z, FnParams p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) {
        return;
    }
    switch (p.which) {
    case 0: z[i] = expf(x[i]); break;
    case 1: z[i] = tanhf(x[i]); break;
    case 2: z[i] = logf(x[i]); break;
    case 3: z[i] = rsqrtf(x[i]); break;
    default: z[i] = x[i] / y[i]; break;
    }
}
`

// TestMath measures the error of each function that the kernels of step 5
// call, against float64, in ulp of float32 at the exact value (derivation
// 10), on 2²⁰ points of its range in those kernels and a few more near
// where it is hardest:
//   - exp over [−104, 0], the arguments s − m ≤ 0 of a softmax, down to
//     where it is 0 in float32, and below it to −∞, where SiLU's −|a| goes
//     (step 7 of tasks/11-modern.md);
//   - tanh over [−20, 20], where it reaches ±1, and near 0;
//   - log over [1, 2¹⁷], the sums of a softmax's terms, the largest of which
//     is 1, up to V terms; and near 1;
//   - rsqrt over [2⁻³⁰, 2⁶⁰], the variances of LayerNorm;
//   - division, x/y at random magnitudes within 2³⁰ of 1;
//   - SiLU's division, 1/(1 + e) and e/(1 + e) for e = exp(−|a|) from 2⁻¹²⁶
//     to 1, its σ(a) and 1 − σ(a) (derivation 10 of tasks/11-modern.md),
//     where e reaches far below the other division's range.
//
// Each must lie within its device's error (fnErrs), which derivation 10's
// bounds use: on the M3 what it measured, and on a card what NVIDIA
// documents (D11 of tasks/12b-cuda.md).
func TestMath(t *testing.T) {
	c := testContext(t)
	p := ownKernel(t, c, "fns", mathSrc, mathCU)
	e := ulps()
	const n = 1 << 20
	r := tensor.NewRNG(1)
	logUniform := func(lo, hi float64) float32 { return float32(math.Exp2(lo + (hi-lo)*r.Float64())) }
	silus, rs := make([]float32, n), tensor.NewRNG(2) // e = exp(−|a|) of SiLU's division, at the odd indices, which the even ones share
	for i := 1; i < n; i += 2 {
		silus[i] = float32(math.Exp2(-126 * rs.Float64()))
	}
	for _, f := range []struct {
		name     string
		which    uint32
		x        func(i int) float32
		y        func(i int) float32
		exact    func(x, y float64) float64
		ulp      float64
		extremes []float32
	}{
		{"exp", 0, func(i int) float32 { return -104 * float32(i) / n }, nil,
			func(x, _ float64) float64 { return math.Exp(x) }, e.exp,
			[]float32{0, -1e-30, -87.33655, -103.27893, -200, -math.MaxFloat32, float32(math.Inf(-1))}},
		{"tanh", 1, func(i int) float32 {
			if i%4 == 0 {
				return float32(r.Float64()*2e-3 - 1e-3)
			}
			return -20 + 40*float32(i)/n
		}, nil, func(x, _ float64) float64 { return math.Tanh(x) }, e.tanh, []float32{0, 1e-30, -1e-30, 9.01, -9.01}},
		{"log", 2, func(i int) float32 {
			if i%4 == 0 {
				return 1 + float32(i)/n*0.01
			}
			return logUniform(0, 17)
		}, nil, func(x, _ float64) float64 { return math.Log(x) }, e.log, []float32{1, 1 + 0x1p-23, 2, 50257}},
		{"rsqrt", 3, func(int) float32 { return logUniform(-30, 60) }, nil,
			func(x, _ float64) float64 { return 1 / math.Sqrt(x) }, e.rsqrt, []float32{1e-5, 1, 4}},
		{"division", 4, func(int) float32 { return logUniform(-30, 30) * float32(1-2*r.IntN(2)) },
			func(int) float32 { return logUniform(-30, 30) }, func(x, y float64) float64 { return x / y }, e.div, nil},
		{"SiLU's division", 4, func(i int) float32 {
			if i%2 == 0 {
				return 1
			}
			return silus[i]
		}, func(i int) float32 { return 1 + silus[i|1] }, func(x, y float64) float64 { return x / y }, e.div, nil},
	} {
		t.Run(f.name, func(t *testing.T) {
			m := n + len(f.extremes)
			x, y, z := newTestBuffer(t, c, m), newTestBuffer(t, c, m), newTestBuffer(t, c, m)
			xs, ys := x.host, y.host
			for i := range n {
				xs[i] = f.x(i)
				ys[i] = 1
				if f.y != nil {
					ys[i] = f.y(i)
				}
			}
			for i, e := range f.extremes {
				xs[n+i], ys[n+i] = e, 1
			}
			b := begin(c, x, y)
			g, th := line(m)
			b.dispatch(p, g, th, x.whole(), y.whole(), z.whole(), constants([2]uint32{uint32(m), f.which}))
			finish(t, b, z)
			worstUlp, at, below, flushed := 0.0, 0, 0, 0
			for i, got := range z.host {
				want := f.exact(float64(xs[i]), float64(ys[i]))
				err := math.Abs(float64(got) - want)
				if math.Abs(want) < 0x1p-126 { // flushed to zero, or not
					below++
					if got == 0 {
						flushed++
					}
					if !(err <= 0x1p-126) {
						t.Errorf("%s(%g) is %g, want %g within 2⁻¹²⁶", f.name, xs[i], got, want)
					}
					continue
				}
				if e := err / ulp32(want); !(e <= worstUlp) {
					worstUlp, at = e, i
				}
			}
			t.Logf("%s within %.3f ulp (at %g), its bound %g; %d results below 2⁻¹²⁶, %d of them 0",
				f.name, worstUlp, xs[at], f.ulp, below, flushed)
			if !(worstUlp <= f.ulp) {
				t.Errorf("%s within %.3f ulp at x = %g, y = %g, want %g at most", f.name, worstUlp, xs[at], ys[at], f.ulp)
			}
		})
	}
}

// subnormalSrc is TestSubnormals' kernel: the sum and the product of x and
// y, in MSL, and subnormalCU the same in CUDA C.
const subnormalSrc = `
#include <metal_stdlib>
using namespace metal;

kernel void ops(device const float *x [[buffer(0)]],
                device const float *y [[buffer(1)]],
                device float *z [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    z[2 * i] = x[i] + y[i];
    z[2 * i + 1] = x[i] * y[i];
}
`

const subnormalCU = `
extern "C" __global__ void ops(const float *x, const float *y, float *z) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    z[2 * i] = x[i] + y[i];
    z[2 * i + 1] = x[i] * y[i];
}
`

// TestSubnormals: the M3's GPU flushes a subnormal float32 to zero, as an
// operand and as a result of its arithmetic, where the CPU keeps it (gradual
// underflow). So an op of float32s gives the CPU's bits only where no
// subnormal arises, and derivation 10's roundings err by up to 2⁻¹²⁶ (half).
// The column sums read and write the bits, never a float32 (sums.metal). A
// card keeps them, as the CPU does, at --ftz=false (D11 of
// tasks/12b-cuda.md): its ops give the CPU's bits.
func TestSubnormals(t *testing.T) {
	c := testContext(t)
	p := ownKernel(t, c, "ops", subnormalSrc, subnormalCU)
	keeps := onCard(c)
	xs := []float32{0x1p-140, 0x1p-126, 0x1p-149, 1}
	ys := []float32{0x1p-141, 0.5, 1, 0x1p-130}
	n := len(xs)
	x, y, z := newTestBuffer(t, c, n), newTestBuffer(t, c, n), newTestBuffer(t, c, 2*n)
	copy(x.host, xs)
	copy(y.host, ys)
	b := begin(c, x, y)
	b.dispatch(p, [3]int{n, 1, 1}, [3]int{1, 1, 1}, x.whole(), y.whole(), z.whole())
	finish(t, b, z)
	for i := range n {
		sum, prod := z.host[2*i], z.host[2*i+1]
		cpuSum, cpuProd := xs[i]+ys[i], xs[i]*ys[i]
		flush := func(v float32) float32 {
			if !keeps && math.Abs(float64(v)) < 0x1p-126 {
				return 0
			}
			return v
		}
		t.Logf("%g + %g: GPU %g, CPU %g; %g · %g: GPU %g, CPU %g", xs[i], ys[i], sum, cpuSum, xs[i], ys[i], prod, cpuProd)
		if want := flush(flush(xs[i]) + flush(ys[i])); sum != want {
			t.Errorf("%g + %g = %g on the GPU, want %g (subnormals kept %v)", xs[i], ys[i], sum, want, keeps)
		}
		if want := flush(flush(xs[i]) * flush(ys[i])); prod != want {
			t.Errorf("%g · %g = %g on the GPU, want %g (subnormals kept %v)", xs[i], ys[i], prod, want, keeps)
		}
	}
}
