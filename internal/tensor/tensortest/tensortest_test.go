package tensortest

import (
	"math"
	"math/big"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
)

// sameFloat reports whether x and y are the same float32: the same bits, or
// both NaN, whose bits FMA32 does not promise.
func sameFloat(x, y float32) bool {
	return math.Float32bits(x) == math.Float32bits(y) || x != x && y != y
}

// fmaCases are triples whose fused a·b + c is known by hand. In the first
// four, a·b is a midpoint of two float32s, 1.5 + 2⁻²³ + 2⁻²⁴, or its negative,
// and c, too small for float64 to add, decides the side.
var fmaCases = []struct {
	name          string
	a, b, c, want float32
}{
	{"below a midpoint", 1.5, 1 + 0x1p-23, -0x1p-60, 1.5 + 0x1p-23}, // derivation 4's counterexample
	{"above a midpoint", 1.5, 1 + 0x1p-23, 0x1p-60, 1.5 + 0x1p-22},
	{"above a negative midpoint", -1.5, 1 + 0x1p-23, 0x1p-60, -1.5 - 0x1p-23},
	{"below a negative midpoint", -1.5, 1 + 0x1p-23, -0x1p-60, -1.5 - 0x1p-22},
	{"a midpoint, to even above", 1.5, 1 + 0x1p-23, 0, 1.5 + 0x1p-22},
	{"a midpoint, to even below", 1 + 0x1p-23, 0x1p-24, 1, 1 + 0x1p-23}, // 1 + 2⁻²⁴ + 2⁻⁴⁷ is above the midpoint
	{"half an ulp of 1", 0x1p-12, 0x1p-12, 1, 1},
	{"exact", 3, 5, 7, 22},
	{"the product and c cancel but for its error", 1 + 0x1p-23, 1 + 0x1p-23, -(1 + 0x1p-22), 0x1p-46},
	{"half the smallest subnormal", 0x1p-75, 0x1p-75, 0, 0},
	{"above half the smallest subnormal", 0x1.8p-75, 0x1p-75, 0, 0x1p-149},
	{"one and a half of it, to even above", 0x1p-75, 0x1.8p-74, 0, 0x1p-148},
	{"one and a half of it less one, to even below", 0x1p-75, 0x1.8p-74, -0x1p-149, 0},
	{"the largest float32, half an ulp more", 0x1p64, 0x1p39, math.MaxFloat32, float32(math.Inf(1))},
	{"the largest float32, under half an ulp more", 0x1p64, 0x1.fffffep38, math.MaxFloat32, math.MaxFloat32},
	{"a product past float32 that c brings back", 0x1p64, 0x1p64, -math.MaxFloat32, 0x1p104},
	{"−0", -1, 0, float32(math.Copysign(0, -1)), float32(math.Copysign(0, -1))},
	{"+0 of −0 and +0", -1, 0, 0, 0},
	{"∞", float32(math.Inf(1)), 2, -5, float32(math.Inf(1))},
	{"−∞ from c", 2, 3, float32(math.Inf(-1)), float32(math.Inf(-1))},
	{"∞ − ∞", float32(math.Inf(1)), 1, float32(math.Inf(-1)), float32(math.NaN())},
	{"0·∞", 0, float32(math.Inf(1)), 1, float32(math.NaN())},
	{"NaN", 1, 1, float32(math.NaN()), float32(math.NaN())},
}

func TestFMA32(t *testing.T) {
	for _, tt := range fmaCases {
		if got := FMA32(tt.a, tt.b, tt.c); !sameFloat(got, tt.want) {
			t.Errorf("%s: FMA32(%x, %x, %x) = %x, want %x", tt.name, tt.a, tt.b, tt.c, got, tt.want)
		}
	}
	// Why FMA32 is not float32(math.FMA(…)), and what MulAdd32 loses.
	c := fmaCases[0]
	if got := float32(math.FMA(float64(c.a), float64(c.b), float64(c.c))); got == c.want {
		t.Errorf("math.FMA rounded to float32 is %x, FMA32's; the counterexample does not tell them apart", got)
	}
	if got := MulAdd32(1+0x1p-23, 1+0x1p-23, -(1 + 0x1p-22)); got != 0 {
		t.Errorf("MulAdd32 = %x, want 0: the product rounded first", got)
	}
}

// fmaTriple draws a, b and c for a·b + c, in one of six ways, each as likely:
// any bits at all, infinities, NaNs and subnormals among them; numbers near 1;
// c near −a·b, so that most of the sum cancels; a·b on a midpoint of two
// float32s and c far below it; c and a product that lies a hair below half an
// ulp of it; and results among the subnormals.
func fmaTriple(r *rand.Rand) (a, b, c float32) {
	sign := func(x float64) float32 { return float32(math.Copysign(x, float64(r.IntN(2))-0.5)) }
	// number returns ±m·2^e, m in [1, 2) with 24 bits or, half the time, with 4,
	// and e in [lo, hi].
	number := func(lo, hi int) float32 {
		m := 1<<23 | r.IntN(1<<23)
		if r.IntN(2) == 0 {
			m &^= 1<<20 - 1
		}
		return sign(math.Ldexp(float64(m), lo+r.IntN(hi-lo+1)-23))
	}
	switch r.IntN(6) {
	case 0:
		return math.Float32frombits(r.Uint32()), math.Float32frombits(r.Uint32()), math.Float32frombits(r.Uint32())
	case 1:
		return number(-3, 3), number(-3, 3), number(-6, 6)
	case 2:
		a, b = number(-30, 30), number(-30, 30)
		c = -a * b
		return a, b, math.Float32frombits(math.Float32bits(c) + uint32(r.IntN(5)) - 2)
	case 3:
		var x, y int // odd, with a product of 25 bits: an odd multiple of half an ulp
		for x*y < 1<<24 || x*y >= 1<<25 {
			x, y = 1<<12|r.IntN(1<<12)|1, 1<<11|r.IntN(1<<12)|1
		}
		return sign(math.Ldexp(float64(x), r.IntN(40)-20)), sign(math.Ldexp(float64(y), r.IntN(40)-20)), number(-120, -50)
	case 4:
		c = number(-60, 60)
		i := float64(1+r.IntN(1<<10)) * 0x1p-23 // (1 + i)(1 − i) = 1 − i², which float64 loses beside c
		half := math.Ldexp(1, math.Ilogb(float64(c))-24)
		return sign(1 + i), sign((1 - i) * half), c
	default:
		return number(-80, -60), number(-80, -60), number(-149, -126)
	}
}

// exactFMA is a·b + c for finite a, b and c, by exact arithmetic and one
// rounding: 700 bits hold every sum of a product of two float32s, which reaches
// from 2⁻²⁹⁸ to 2²⁵⁶, and a third.
func exactFMA(a, b, c float32) float32 {
	exact := func(x float32) *big.Float { return new(big.Float).SetPrec(700).SetFloat64(float64(x)) }
	z := exact(a)
	z.Mul(z, exact(b))
	z.Add(z, exact(c))
	r, _ := z.Float32()
	return r
}

// checkTriples compares FMA32 with want on n triples of fmaTriple, in eight
// parts at once, each with a generator of its own, and logs on how many of them
// math.FMA rounded to float32, and MulAdd32, give another number. Both must on
// some, or the triples would not tell FMA32 from them. Triples that skip holds
// for are left out.
func checkTriples(t *testing.T, n int, skip func(a, b, c float32) bool, want func(a, b, c float32) float32) {
	t.Helper()
	const parts = 8
	var wrong, twice, unfused [parts]int
	var wg sync.WaitGroup
	for part := range parts {
		wg.Go(func() {
			r := rand.New(rand.NewPCG(1, uint64(part)))
			for range n / parts {
				a, b, c := fmaTriple(r)
				if skip(a, b, c) {
					continue
				}
				w := want(a, b, c)
				if got := FMA32(a, b, c); !sameFloat(got, w) {
					if wrong[part]++; wrong[part] <= 3 {
						t.Errorf("FMA32(%x, %x, %x) = %x, want %x", a, b, c, got, w)
					}
				}
				if !sameFloat(float32(math.FMA(float64(a), float64(b), float64(c))), w) {
					twice[part]++
				}
				if !sameFloat(MulAdd32(a, b, c), w) {
					unfused[part]++
				}
			}
		})
	}
	wg.Wait()
	sum := func(xs [parts]int) (s int) {
		for _, x := range xs {
			s += x
		}
		return s
	}
	t.Logf("of %d triples FMA32 differs on %d, float32(math.FMA) on %d, MulAdd32 on %d", n, sum(wrong), sum(twice), sum(unfused))
	if sum(twice) < n/100 || sum(unfused) < n/100 {
		t.Errorf("math.FMA and MulAdd32 differ on %d and %d of %d triples, want both on 1%% or more", sum(twice), sum(unfused), n)
	}
}

// TestFMA32Exact: FMA32 is the exact a·b + c rounded once, on every machine.
func TestFMA32Exact(t *testing.T) {
	infinite := func(x float32) bool { return x-x != 0 } // or NaN
	checkTriples(t, 200_000, func(a, b, c float32) bool { return infinite(a) || infinite(b) || infinite(c) }, exactFMA)
}

// fused is a·b + c as the compiler makes it: FMADDS on arm64.
//
//go:noinline
func fused(a, b, c float32) float32 { return a*b + c }

// TestFMA32Hardware: FMA32 gives the bits of arm64's own instruction, on 10⁷
// triples, or 10⁶ under -short. Skips elsewhere, where Go does not compile
// x*y + z to one.
func TestFMA32Hardware(t *testing.T) {
	if runtime.GOARCH != "arm64" {
		t.Skip("Go fuses x*y + z on arm64")
	}
	n := 10_000_000
	if testing.Short() {
		n /= 10
	}
	checkTriples(t, n, func(a, b, c float32) bool { return false }, fused)
}

// TestMatMulBy: each entry starts at 0 and takes the terms in the order p = 0,
// 1, …, as a step that shifts the sum by a digit shows: for A = [1 2 3; 4 5 6]
// and the columns (1 1 1) and (2 0 1) of B, the entries are the digits a·b. The
// steps of FMA32 and MulAdd32 give a sum of two terms its two values. Buffers
// of other lengths than the shape's panic, too long as well as too short.
func TestMatMulBy(t *testing.T) {
	c := MatMulBy(func(a, b, c float32) float32 { return 10*c + a*b }, []float32{1, 2, 3, 4, 5, 6}, []float32{1, 2, 1, 0, 1, 1}, 2, 3, 2)
	if !slices.Equal(c, []float32{123, 203, 456, 806}) {
		t.Errorf("C = %v, want [123 203 456 806]", c)
	}
	a, b := []float32{-0x1p-60, 1.5}, []float32{1, 1 + 0x1p-23}
	if got := MatMulBy(FMA32, a, b, 1, 2, 1)[0]; got != 1.5+0x1p-23 {
		t.Errorf("by FMA32, −2⁻⁶⁰ + 1.5·(1 + 2⁻²³) = %x, want 1.5 + 2⁻²³", got)
	}
	if got := MatMulBy(MulAdd32, a, b, 1, 2, 1)[0]; got != 1.5+0x1p-22 {
		t.Errorf("by MulAdd32, −2⁻⁶⁰ + 1.5·(1 + 2⁻²³) = %x, want 1.5 + 2⁻²²", got)
	}
	for _, c := range []struct {
		name string
		a, b []float32
	}{
		{"a short", make([]float32, 5), make([]float32, 6)},
		{"b short", make([]float32, 6), make([]float32, 5)},
		{"a long", make([]float32, 7), make([]float32, 6)},
		{"b long", make([]float32, 6), make([]float32, 7)},
	} {
		func() {
			defer func() {
				if msg, _ := recover().(string); !strings.HasPrefix(msg, "tensortest: MatMulBy of") {
					t.Errorf("%s: panic %q, want tensortest's", c.name, msg)
				}
			}()
			MatMulBy(FMA32, c.a, c.b, 2, 3, 2)
		}()
	}
}
