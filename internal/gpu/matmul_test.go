package gpu

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// canary is the bits of every float32 of a test's buffer that holds no
// operand's entry: a NaN, which poisons the sum of a kernel that reads it,
// with a payload that no product computes, so that a stray store shows.
const canary = 0x7fc0ca11

// guard is the float32s of canaries before each operand of a test's buffer,
// and after the last.
const guard = 64

// alpha8 is 1/√8 in float32: attention's α at d_h = 8, a scale whose
// products round.
var alpha8 = float32(1 / math.Sqrt(8))

// scales are the table's (α, β): β = 0 and β = 1, each with α = 1 and
// α = 1/√8.
var scales = [4][2]float32{{1, 0}, {1, 1}, {alpha8, 0}, {alpha8, 1}}

// sizes are the table's m, n and k: none, one, a row of 8 and one less, one
// past 32, a SIMD group's width, 64, and one past 256.
var sizes = []int{0, 1, 7, 8, 33, 64, 257}

// product is a case of MatMul's table: C ← α·op(A)·op(B) + β·C, with op(A)
// m×k and op(B) k×n, over n1×n2 matrices. Each operand lies in the test's
// buffer as its layout says, la, lb and lc.
type product struct {
	name        string
	m, n, k     int
	ta, tb      bool
	alpha, beta float32
	n1, n2      int
	la, lb, lc  layout
}

// String names p and its shape, transposes and scales, for a failure's
// message.
func (p product) String() string {
	return fmt.Sprintf("%s: %d×%d×%d over %d×%d, ta %v, tb %v, α %g, β %g",
		p.name, p.m, p.n, p.k, p.n1, p.n2, p.ta, p.tb, p.alpha, p.beta)
}

// layout is where an operand's entries lie, as it is stored (A is k×m if
// ta): its first entry off float32s after the guard before it, rows pad
// float32s wider than their entries, and gap float32s between two matrices
// of a batch, the n2 of each i1 one after another, or the n1 of each i2 if
// swap. Strides s1 and s2 other than 0 replace those, and shared gives every
// matrix of the batch the same one, at strides 0.
type layout struct {
	off, pad, gap int
	s1, s2        int
	swap, shared  bool
}

// mat is an operand of rows×cols laid out by l, over n1×n2 matrices, after
// a guard at index at. Its Buf is set once the test's buffer exists.
func (l layout) mat(at, rows, cols, n1, n2 int) Mat {
	m := Mat{Off: at + guard + l.off, Rows: rows, Cols: cols, LD: cols + l.pad, N1: n1, N2: n2}
	step := rows*m.LD + l.gap
	switch {
	case l.shared:
	case l.swap:
		m.S1, m.S2 = step, n1*step+l.gap
	default:
		m.S1, m.S2 = n2*step+l.gap, step
	}
	if l.s1 != 0 {
		m.S1, m.S2 = l.s1, l.s2
	}
	return m
}

// extent is the float32s from m's first entry to just past its last, or 0
// if it has none.
func extent(m Mat) int {
	if m.Rows == 0 || m.Cols == 0 {
		return 0
	}
	e := 1
	for _, d := range m.dims() {
		e += (d[0] - 1) * d[1]
	}
	return e
}

// at is the index of m's entry (i1, i2, i, j) in its buffer.
func at(m Mat, i1, i2, i, j int) int { return m.Off + i1*m.S1 + i2*m.S2 + i*m.LD + j }

// op is the index of entry (i, j) of op(m), which is mᵀ if t.
func op(m Mat, t bool, i1, i2, i, j int) int {
	i, j = transposed(i, j, t)
	return at(m, i1, i2, i, j)
}

// each calls f with the indices of every entry of m.
func each(m Mat, f func(i1, i2, i, j int)) {
	for i1 := range m.N1 {
		for i2 := range m.N2 {
			for i := range m.Rows {
				for j := range m.Cols {
					f(i1, i2, i, j)
				}
			}
		}
	}
}

// placed is a product with its operands in the test's buffer.
type placed struct {
	product
	a, b, c Mat
}

// place lays the products' operands out one after another, A, B and C of
// each, with a guard before each and after the last. It returns them, and
// the buffer's length in float32s.
func place(ps []product) ([]placed, int) {
	pl := make([]placed, len(ps))
	end := 0
	next := func(l layout, rows, cols int, p product) Mat {
		m := l.mat(end, rows, cols, p.n1, p.n2)
		end = m.Off + extent(m)
		return m
	}
	for i, p := range ps {
		ar, ac := transposed(p.m, p.k, p.ta)
		br, bc := transposed(p.k, p.n, p.tb)
		a := next(p.la, ar, ac, p)
		b := next(p.lb, br, bc, p)
		pl[i] = placed{p, a, b, next(p.lc, p.m, p.n, p)}
	}
	return pl, end + guard
}

// gamma is derivation 5's γ_n = n·u/(1 − n·u), u = 2⁻²⁴.
func gamma(n int) float64 {
	nu := float64(n) * 0x1p-24
	return nu / (1 - nu)
}

// exact is entry (i1, i2, i, j) of p's C in float64, from the operands in f
// and the entry c0 that C held before, with derivation 5's bound on the
// error of a float32 kernel's: γ_{k+2}·(|α|·Σ|a·b| + |β·c0|). At β = 0, c0
// is not read.
func exact(p placed, f []float32, c0 float32, i1, i2, i, j int) (want, bound float64) {
	s, abs := 0.0, 0.0
	for q := range p.k {
		x := float64(f[op(p.a, p.ta, i1, i2, i, q)]) * float64(f[op(p.b, p.tb, i1, i2, q, j)])
		s += x
		abs += math.Abs(x)
	}
	want, bound = float64(p.alpha)*s, math.Abs(float64(p.alpha))*abs
	if p.beta != 0 {
		bc := float64(p.beta) * float64(c0)
		want, bound = want+bc, bound+math.Abs(bc)
	}
	return want, gamma(p.k+2) * bound
}

// mulFunc is a kernel of MatMul's contract: the plain one of step 3, and
// step 4's.
type mulFunc func(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32)

// kernel is a mulFunc with its name, for a subtest.
type kernel struct {
	name string
	mul  mulFunc
}

// kernels are c's two: the tiled one of step 4, which MatMul runs, and the
// plain one of step 3.
func kernels(c *Context) []kernel { return []kernel{{"tiled", c.MatMul}, {"plain", c.plainMatMul}} }

// checkProducts runs the products by mul, all in one batch, over operands of
// N(0, 1) in one buffer whose every other float32 is a canary. A C read at
// β = 0 holds canaries too, so a kernel that reads it gives a NaN. It checks:
//   - every entry of every C against the product in float64, within
//     derivation 5's bound, γ_{k+2}·(|α|·Σ|a·b| + |β·c|);
//   - every other float32 of the buffer keeps its bits: the inputs, the gaps
//     between their entries and the guards (D13);
//   - a second run on the same inputs gives the same bits (D6).
//
// It logs the largest ratio of an error to its bound at each k, which shows
// how loose the bound grows with k (derivation 5), and the GPU's time of the
// first run. It returns the products and the buffer's float32s after
// the runs; t's cleanup releases the buffer.
func checkProducts(t *testing.T, c *Context, mul mulFunc, ps []product) ([]placed, []float32) {
	t.Helper()
	pl, buf, isC := operands(t, c, ps)
	size := len(isC)
	f, u := buf.host, buf.u
	before := slices.Clone(u)
	run := func() time.Duration {
		b := begin(c, buf)
		for _, p := range pl {
			mul(b, p.c, p.a, p.ta, p.b, p.tb, p.alpha, p.beta)
		}
		return finish(t, b, buf)
	}
	gpu := run()
	first := slices.Clone(u)
	copy(u, before)
	run()
	for i := range u {
		if u[i] != first[i] {
			t.Errorf("two runs differ at float32 %d of %d: %#x, then %#x", i, size, first[i], u[i])
			break
		}
	}
	for i := range u {
		if !isC[i] && u[i] != before[i] {
			t.Errorf("float32 %d of %d, no entry of a C, was %#x and is %#x", i, size, before[i], u[i])
			break
		}
	}
	worst, fails := map[int]float64{}, 0
	for _, p := range pl {
		each(p.c, func(i1, i2, i, j int) {
			x := at(p.c, i1, i2, i, j)
			want, bound := exact(p, f, math.Float32frombits(before[x]), i1, i2, i, j)
			err := math.Abs(float64(f[x]) - want)
			if !(err <= bound) {
				if fails++; fails <= 10 {
					t.Errorf("%v: entry (%d, %d, %d, %d) is %g, want %g within %.3g", p.product, i1, i2, i, j, f[x], want, bound)
				}
			}
			if bound > 0 {
				worst[p.k] = max(worst[p.k], err/bound)
			}
		})
	}
	var ratios []string
	for _, k := range slices.Sorted(maps.Keys(worst)) {
		ratios = append(ratios, fmt.Sprintf("%.2f at k = %d", worst[k], k))
	}
	t.Logf("%d products, %v of the GPU's time; the largest error of an entry against its bound: %s",
		len(ps), gpu, strings.Join(ratios, ", "))
	return pl, f
}

// operands places the products ps in a buffer of c's device (place), whose
// every float32 is a canary but the entries of the operands: those of A and
// B drawn from N(0, 1), and those of C drawn too where β ≠ 0, so that a C
// read at β = 0 gives a NaN. It returns the products, with the buffer in
// each Mat, the buffer, which t's cleanup releases, and which of its
// float32s are an entry of a C.
func operands(t *testing.T, c *Context, ps []product) ([]placed, *testBuffer, []bool) {
	t.Helper()
	pl, size := place(ps)
	buf := newTestBuffer(t, c, size)
	f, u := buf.host, buf.u
	for i := range u {
		u[i] = canary
	}
	isC := make([]bool, size)
	r := tensor.NewRNG(1)
	for i := range pl {
		p := &pl[i]
		p.a.Buf, p.b.Buf, p.c.Buf = buf.buf, buf.buf, buf.buf
		for _, m := range []Mat{p.a, p.b} {
			each(m, func(i1, i2, i, j int) { f[at(m, i1, i2, i, j)] = float32(r.Normal()) })
		}
		each(p.c, func(i1, i2, i, j int) {
			x := at(p.c, i1, i2, i, j)
			isC[x] = true
			if p.beta != 0 {
				f[x] = float32(r.Normal())
			}
		})
	}
	return pl, buf, isC
}

// shapeProducts are every m, n and k of sizes, dense, with each pair of
// transposes. The scale turns with the shape and with the transposes, so
// that each pair of transposes meets every scale.
func shapeProducts() []product {
	var ps []product
	s := 0
	for _, m := range sizes {
		for _, n := range sizes {
			for _, k := range sizes {
				for tr := range 4 {
					sc := scales[(s+tr)%4]
					ps = append(ps, product{name: "shape", m: m, n: n, k: k, ta: tr&1 != 0, tb: tr&2 != 0,
						alpha: sc[0], beta: sc[1], n1: 1, n2: 1})
				}
				s++
			}
		}
	}
	return ps
}

// layoutProducts read and write their operands in place, at two shapes, with
// each pair of transposes and each scale:
//   - offsets: every operand at an offset that is not a multiple of 4 float32s,
//     and rows wider than their entries;
//   - batch: 2×3 matrices with gaps between them, and rows wider than their
//     entries;
//   - swap: the first batch index the inner one in memory, S1 < S2;
//   - shared: one B for every matrix of the batch, at strides 0, as a weight
//     is shared by the windows.
func layoutProducts() []product {
	layouts := []struct {
		name       string
		n1, n2     int
		la, lb, lc layout
	}{
		{"offsets", 1, 1, layout{off: 5, pad: 3}, layout{off: 3, pad: 1}, layout{off: 7, pad: 2}},
		{"batch", 2, 3, layout{off: 1, pad: 2, gap: 5}, layout{gap: 3}, layout{off: 2, pad: 1, gap: 4}},
		{"swap", 2, 3, layout{swap: true, gap: 1}, layout{swap: true}, layout{swap: true, gap: 2}},
		{"shared", 2, 3, layout{}, layout{shared: true}, layout{}},
	}
	var ps []product
	for _, l := range layouts {
		for _, s := range [][3]int{{33, 64, 7}, {8, 1, 257}} {
			for tr := range 4 {
				for _, sc := range scales {
					ps = append(ps, product{name: l.name, m: s[0], n: s[1], k: s[2], ta: tr&1 != 0, tb: tr&2 != 0,
						alpha: sc[0], beta: sc[1], n1: l.n1, n2: l.n2, la: l.la, lb: l.lb, lc: l.lc})
				}
			}
		}
	}
	return ps
}

// attentionProducts are attention's six products (derivation 7) at 2
// windows of 33 positions and 3 heads of 8, so d = 24. Q, K and V, and dQ,
// dK and dV, are read and written in place in Proj's output Z and its
// gradient, (B·t)×3d, at offsets 0, d and 2d. O and dO are in the (B·t)×d
// that Out reads. S, P, dP and dS are a t×t matrix for each (window, head),
// one after another.
func attentionProducts() []product {
	const nb, h, t, dh = 2, 3, 33, 8
	const d = h * dh
	z := func(off int) layout { return layout{off: off, pad: 3*d - dh, s1: t * 3 * d, s2: dh} }
	o := layout{pad: d - dh, s1: t * d, s2: dh}
	var scores layout
	ps := []product{
		{name: "S = α·Q·Kᵀ", m: t, n: t, k: dh, tb: true, alpha: alpha8, la: z(0), lb: z(d), lc: scores},
		{name: "O = P·V", m: t, n: dh, k: t, alpha: 1, la: scores, lb: z(2 * d), lc: o},
		{name: "dP = dO·Vᵀ", m: t, n: t, k: dh, tb: true, alpha: 1, la: o, lb: z(2 * d), lc: scores},
		{name: "dV = Pᵀ·dO", m: t, n: dh, k: t, ta: true, alpha: 1, beta: 1, la: scores, lb: o, lc: z(2 * d)},
		{name: "dQ = α·dS·K", m: t, n: dh, k: t, alpha: alpha8, la: scores, lb: z(d), lc: z(0)},
		{name: "dK = α·dSᵀ·Q", m: t, n: dh, k: t, ta: true, alpha: alpha8, beta: 1, la: scores, lb: z(0), lc: z(d)},
	}
	for i := range ps {
		ps[i].n1, ps[i].n2 = nb, h
	}
	return ps
}

// TestMatMul: MatMul's table, on the tiled kernel and on the plain one of
// step 3, unchanged (productTable).
func TestMatMul(t *testing.T) {
	c := productContext(t)
	for _, k := range kernels(c) {
		t.Run(k.name, func(t *testing.T) { productTable(t, c, k.mul) })
	}
}

// productTable runs MatMul's table on the kernel mul: every m, n and k of
// sizes with each pair of transposes, operands read and written in place,
// and attention's six products, each against the product in float64 within
// derivation 5's bound, with its canaries, and twice to the same bits
// (checkProducts).
func productTable(t *testing.T, c *Context, mul mulFunc) {
	for _, tt := range []struct {
		name string
		ps   []product
	}{
		{"shapes", shapeProducts()},
		{"layouts", layoutProducts()},
		{"attention", attentionProducts()},
	} {
		t.Run(tt.name, func(t *testing.T) { checkProducts(t, c, mul, tt.ps) })
	}
}

// TestMatMulIsCPU: both kernels add the terms of an entry in tensor.MatMul's
// order, from 0, each by a fused multiply-add, as the CPU's kernels do on
// arm64 (tensor.MatMul's contract). So at α = 1 and β = 0 their C is the
// CPU's to the bit, at every shape of sizes and each pair of transposes,
// op(A) and op(B) copied for the CPU.
//   - The plain kernel sums by its loop over p, in order.
//   - The tiled kernel takes BK of k at a time, in order. On Metal it takes 8
//     of them at a time in simdgroup_multiply_accumulate. On the M3 that adds
//     the 8 terms of each entry to the accumulator in order, by fused
//     multiply-adds: Metal does not promise it, and this test measures it
//     (step 4's Results). The zeros past k at an edge add nothing but to a
//     sum of −0 (TestMatMulSignedZero). On CUDA each thread adds its terms
//     by fmaf, and stops at k (derivation 7 of tasks/12b-cuda.md).
func TestMatMulIsCPU(t *testing.T) {
	c := productContext(t)
	var ps []product
	for _, p := range shapeProducts() {
		p.alpha, p.beta = 1, 0
		ps = append(ps, p)
	}
	for _, k := range kernels(c) {
		t.Run(k.name, func(t *testing.T) { isCPU(t, c, k.mul, ps) })
	}
}

// isCPU checks that the kernel mul gives tensor.MatMul's bits on the
// products ps, single matrices at α = 1 and β = 0.
func isCPU(t *testing.T, c *Context, mul mulFunc, ps []product) {
	t.Helper()
	pl, f := checkProducts(t, c, mul, ps)
	for _, p := range pl {
		a, b := tensor.New(p.m, p.k), tensor.New(p.k, p.n)
		for i := range p.m {
			for q := range p.k {
				a.Data[i*p.k+q] = f[op(p.a, p.ta, 0, 0, i, q)]
			}
		}
		for q := range p.k {
			for j := range p.n {
				b.Data[q*p.n+j] = f[op(p.b, p.tb, 0, 0, q, j)]
			}
		}
		want := tensor.MatMul(a, b)
		for i := range p.m * p.n {
			if got := f[at(p.c, 0, 0, i/p.n, i%p.n)]; math.Float32bits(got) != math.Float32bits(want.Data[i]) {
				t.Errorf("%v: entry (%d, %d) is %g, the CPU's %g", p.product, i/p.n, i%p.n, got, want.Data[i])
				break
			}
		}
	}
}

// TestMatMulSignedZero: a sum whose every term rounds to −0, −2⁻⁸⁰·2⁻⁸⁰, is
// −0 by the CPU's fused order, and by the plain kernel, at k = 1, 2, 9 and 17.
// The tiled kernel gives it on CUDA, which stops at k (matmul.cu). On Metal it
// gives +0: its 8×8 matrices add the zeros past k at an edge, and
// fma(0, 0, −0) is +0. Each device's own behavior is asserted, as
// TestSubnormals asserts it.
func TestMatMulSignedZero(t *testing.T) {
	c := productContext(t)
	_, metal := c.dev.(metalDevice)
	for _, k := range []int{1, 2, 9, 17} {
		a, b := tensor.New(1, k), tensor.New(k, 1)
		for q := range k {
			a.Data[q], b.Data[q] = -0x1p-80, 0x1p-80
		}
		cpu := math.Float32bits(tensor.MatMul(a, b).Data[0])
		if cpu != 0x80000000 {
			t.Fatalf("k = %d: the CPU's sum is %#x, want −0", k, cpu)
		}
		for _, kr := range kernels(c) {
			buf := newTestBuffer(t, c, 2*k+1)
			copy(buf.host, a.Data)
			copy(buf.host[k:], b.Data)
			batch := begin(c, buf)
			kr.mul(batch, Dense(buf.buf, 2*k, 1, 1), Dense(buf.buf, 0, 1, k), false, Dense(buf.buf, k, k, 1), false, 1, 0)
			finish(t, batch, buf)
			want := cpu
			if metal && kr.name == "tiled" {
				want = 0
			}
			if got := buf.u[2*k]; got != want {
				t.Errorf("%s on %s, k = %d: %#x, want %#x", kr.name, c.Device(), k, got, want)
			}
		}
	}
}

// TestMatMulChecks: each rule of MatMul's contract panics before anything is
// recorded (D2), and products at the edges of the rules pass. The products
// that pass lie in one buffer of 100 float32s: A 2×3 at 0, B 3×4 at 6 and C
// 2×4 at 18. A Mat one float32 past its buffer is caught at its last index,
// a batch's or a 1×1's first entry, as well as at its rows. A Mat with no
// entry spans nothing, even with rows wider than their entries.
func TestMatMulChecks(t *testing.T) {
	c := productContext(t)
	buf, other := newTestBuffer(t, c, 100).buf, newTestBuffer(t, c, 100).buf
	a, bm, dst := Dense(buf, 0, 2, 3), Dense(buf, 6, 3, 4), Dense(buf, 18, 2, 4)
	with := func(m Mat, f func(*Mat)) Mat { f(&m); return m }
	batch := func(m Mat, n1, n2 int) Mat { m.N1, m.N2 = n1, n2; return m }
	b := c.Begin()
	for _, tt := range []struct {
		name, prefix string
		dst, a, b    Mat
		ta, tb       bool
	}{
		{"a with no buffer", "gpu: a has no buffer", dst, with(a, func(m *Mat) { m.Buf = nil }), bm, false, false},
		{"an offset of −1", "gpu: a has a field below 0 or past 2³²−1",
			dst, with(a, func(m *Mat) { m.Off = -1 }), bm, false, false},
		{"a row stride of 2³²", "gpu: b has a field below 0 or past 2³²−1",
			dst, a, with(bm, func(m *Mat) { m.LD = 1 << 32 }), false, false},
		{"a batch count of 0 in N1", "gpu: a has a batch count below 1",
			dst, with(a, func(m *Mat) { m.N1 = 0 }), bm, false, false},
		{"a batch count of 0 in N2", "gpu: dst has a batch count below 1",
			with(dst, func(m *Mat) { m.N2 = 0 }), a, bm, false, false},
		{"C one float32 past the buffer", "gpu: dst lies past its buffer of 100 float32s",
			Dense(buf, 93, 2, 4), a, bm, false, false},
		{"C's last matrix one float32 past the buffer", "gpu: dst lies past its buffer of 100 float32s",
			Mat{Buf: buf, Off: 18, Rows: 2, Cols: 4, LD: 4, N1: 2, N2: 1, S1: 75}, a, bm, false, false},
		{"a 1×1 A at the buffer's end", "gpu: a lies past its buffer of 100 float32s",
			Dense(buf, 18, 1, 1), Dense(buf, 100, 1, 1), Dense(buf, 6, 1, 1), false, false},
		{"a batch stride that overflows", "gpu: a lies past its buffer of 100 float32s",
			batch(dst, math.MaxUint32, 1), with(a, func(m *Mat) { m.N1, m.S1 = math.MaxUint32, math.MaxUint32 }),
			batch(bm, math.MaxUint32, 1), false, false},
		{"k differs", "gpu: MatMul's shapes do not agree", dst, a, Dense(buf, 6, 2, 4), false, false},
		{"m differs", "gpu: MatMul's shapes do not agree", Dense(buf, 18, 3, 4), a, bm, false, false},
		{"n differs", "gpu: MatMul's shapes do not agree", Dense(buf, 18, 2, 3), a, bm, false, false},
		{"A transposed", "gpu: MatMul's shapes do not agree", dst, a, bm, true, false},
		{"B transposed", "gpu: MatMul's shapes do not agree", dst, a, bm, false, true},
		{"N1 of A differs", "gpu: MatMul's shapes do not agree", dst, batch(a, 2, 1), bm, false, false},
		{"N2 of A differs", "gpu: MatMul's shapes do not agree", dst, batch(a, 1, 2), bm, false, false},
		{"N1 of B differs", "gpu: MatMul's shapes do not agree", dst, a, batch(bm, 2, 1), false, false},
		{"N2 of B differs", "gpu: MatMul's shapes do not agree", dst, a, batch(bm, 1, 2), false, false},
		{"rows of C that overlap", "gpu: dst has two entries at the same float32",
			with(dst, func(m *Mat) { m.LD = 3 }), a, bm, false, false},
		{"one C for a batch", "gpu: dst has two entries at the same float32",
			batch(dst, 1, 2), batch(a, 1, 2), batch(bm, 1, 2), false, false},
		{"C over A's last float32", "gpu: dst shares float32s with a",
			Dense(buf, 5, 2, 4), a, Dense(buf, 13, 3, 4), false, false},
		{"C over B's last float32", "gpu: dst shares float32s with b", Dense(buf, 17, 2, 4), a, bm, false, false},
		{"C over B's first float32", "gpu: dst shares float32s with b",
			Dense(buf, 30, 2, 4), a, Dense(buf, 37, 3, 4), false, false},
	} {
		testutil.MustPanicWith(t, tt.name, tt.prefix, func() { c.MatMul(b, tt.dst, tt.a, tt.ta, tt.b, tt.tb, 1, 0) })
	}
	for _, tt := range []struct {
		name       string
		dst, a, bm Mat
	}{
		{"C at the buffer's end, after B", Dense(buf, 92, 2, 4), a, bm},
		{"C right after B", dst, a, bm},
		{"all in another buffer, C first", Dense(other, 0, 2, 4), Dense(other, 8, 2, 3), Dense(other, 14, 3, 4)},
		{"A at C's offset in another buffer", dst, Dense(other, 18, 2, 3), bm},
		{"A with rows of stride 0", dst, with(a, func(m *Mat) { m.LD = 0 }), bm},
		{"C and B of no columns, rows 4 apart", with(dst, func(m *Mat) { m.Cols = 0 }), a,
			with(bm, func(m *Mat) { m.Cols = 0 })},
		{"A and C of no rows, rows 5 apart", with(dst, func(m *Mat) { m.Rows, m.LD = 0, 5 }),
			with(a, func(m *Mat) { m.Rows, m.LD = 0, 5 }), bm},
		{"A of no columns (k = 0) inside C", dst, Dense(buf, 19, 2, 0), Dense(buf, 6, 0, 4)},
		{"B shared by a batch, at strides 0", Mat{Buf: buf, Off: 40, Rows: 2, Cols: 4, LD: 4, N1: 2, N2: 3, S1: 24, S2: 8},
			Mat{Buf: other, Rows: 2, Cols: 3, LD: 3, N1: 2, N2: 3, S1: 18, S2: 6}, batch(bm, 2, 3)},
	} {
		c.MatMul(b, tt.dst, tt.a, false, tt.bm, false, 1, 0)
	}
	end(t, b)
}

// benchProduct is a product of the benchmarks, m×n×k over n1×n2 matrices,
// dense, with A or B stored transposed where the model stores them so. A
// pass runs it count times: once a block, or once for the head.
type benchProduct struct {
	name    string
	m, n, k int
	ta, tb  bool
	n1, n2  int
	count   int
}

// String is p's name and shape, and its batch if it has one: the name of its
// sub-benchmark.
func (p benchProduct) String() string {
	s := fmt.Sprintf("%s/%dx%dx%d", p.name, p.m, p.n, p.k)
	if p.n1*p.n2 > 1 {
		s += fmt.Sprintf("/batch%d", p.n1*p.n2)
	}
	return s
}

// flops is the product's 2·m·n·k a matrix, over its batch.
func (p benchProduct) flops() float64 { return 2 * float64(p.m*p.n*p.k*p.n1*p.n2) }

// passProducts are the products of a pass of a GPT of layers blocks of width
// d and heads heads, over b windows of t positions, whose head of v ids reads
// rows of the b·t (derivation 7): the forward pass's, and the backward
// pass's too if backward. A block's are counted layers times, the head's
// once. Each Linear holds W as I×O. Attention's products are at their
// shapes, over b×heads matrices one after another, not in place.
func passProducts(model string, layers, b, t, d, heads, v, rows int, backward bool) []benchProduct {
	r, dh := b*t, d/heads
	var ps []benchProduct
	add := func(name string, m, n, k int, ta, tb bool, n1, n2 int) {
		count := layers
		if strings.HasPrefix(name, "head") {
			count = 1
		}
		ps = append(ps, benchProduct{model + "/" + name, m, n, k, ta, tb, n1, n2, count})
	}
	for _, l := range []struct {
		name    string
		in, out int
	}{{"Proj", d, 3 * d}, {"Out", d, d}, {"Fc1", d, 4 * d}, {"Fc2", 4 * d, d}} {
		add(l.name, r, l.out, l.in, false, false, 1, 1) // Y = X·W
		if backward {
			add(l.name+".dW", l.in, l.out, r, true, false, 1, 1) // dW += Xᵀ·dY
			add(l.name+".dX", r, l.in, l.out, false, true, 1, 1) // dX = dY·Wᵀ
		}
	}
	add("head", rows, v, d, false, true, 1, 1) // Z = Y·Hᵀ
	if backward {
		add("head.dH", v, d, rows, true, false, 1, 1)  // dH += dZᵀ·Y
		add("head.dY", rows, d, v, false, false, 1, 1) // dY = dZ·H
	}
	add("QKt", t, t, dh, false, true, b, heads) // S = α·Q·Kᵀ
	add("PV", t, dh, t, false, false, b, heads) // O = P·V
	if backward {
		add("dP", t, t, dh, false, true, b, heads)  // dP = dO·Vᵀ
		add("dV", t, dh, t, true, false, b, heads)  // dV = Pᵀ·dO
		add("dQ", t, dh, t, false, false, b, heads) // dQ = α·dS·K
		add("dK", t, dh, t, true, false, b, heads)  // dK = α·dSᵀ·Q
	}
	return ps
}

// benchProducts are the squares of 1024 and 2048, the products of a step of
// S and of the wider M at their micro-batch of 8 windows of 256 (D14 of
// tasks/08-tinystories.md), and those of a window of GPT-2's evaluation,
// whose head reads the 512 positions that it scores (tasks/10-gpt2.md).
var benchProducts = slices.Concat(
	[]benchProduct{{"square", 1024, 1024, 1024, false, false, 1, 1, 1}, {"square", 2048, 2048, 2048, false, false, 1, 1, 1}},
	passProducts("S", 4, 8, 256, 128, 4, 4096, 8*256, true),
	passProducts("M", 4, 8, 256, 256, 8, 4096, 8*256, true),
	passProducts("GPT-2", 12, 1, 1024, 768, 12, 50257, 512, false),
)

// sevens fills a product's operands with small integers, whose products and
// sums are exact.
func sevens(i int) float32 { return float32(i%7) - 3 }

// operands are p's A, B and C, dense, each in a buffer of its own that b's
// cleanup releases, with A and B stored transposed where p says, and the
// matrices of a batch one after another, and out, C's buffer. Entry i of each
// buffer is fill(i), on the device too.
func (p benchProduct) operands(b testing.TB, c *Context, fill func(i int) float32) (a, bm, dst Mat, out *testBuffer) {
	ar, ac := transposed(p.m, p.k, p.ta)
	br, bc := transposed(p.k, p.n, p.tb)
	mat := func(rows, cols int) Mat {
		out = newTestBuffer(b, c, p.n1*p.n2*rows*cols)
		for i := range out.host {
			out.host[i] = fill(i)
		}
		if err := out.load(c); err != nil {
			b.Fatal(err)
		}
		return Mat{Buf: out.buf, Rows: rows, Cols: cols, LD: cols, N1: p.n1, N2: p.n2,
			S1: p.n2 * rows * cols, S2: rows * cols}
	}
	a, bm, dst = mat(ar, ac), mat(br, bc), mat(p.m, p.n)
	return a, bm, dst, out
}

// BenchmarkMatMul times the tiled kernel and the plain one on
// benchProducts. The GPU's GFLOPS are by its own time, without a batch's round
// trip, which a pass shares among its 190 dispatches (derivation 3).
// BenchmarkMatMulCPU times the CPU's beside them:
//
//	go test -run '^$' -bench MatMul ./internal/gpu
func BenchmarkMatMul(b *testing.B) {
	c := productContext(b)
	for _, k := range kernels(c) {
		b.Run(k.name, func(b *testing.B) {
			for _, p := range benchProducts {
				b.Run(p.String(), func(b *testing.B) {
					a, bm, dst, _ := p.operands(b, c, sevens)
					var gpu time.Duration
					for b.Loop() {
						batch := c.Begin()
						k.mul(batch, dst, a, p.ta, bm, p.tb, 1, 0)
						gpu += end(b, batch)
					}
					b.ReportMetric(p.flops()*float64(b.N)/gpu.Seconds()/1e9, "GFLOPS")
				})
			}
		})
	}
}

// BenchmarkMatMulCPU times the CPU's product on benchProducts, at the same m,
// n and k as BenchmarkMatMul's: tensor.MatMul on every core, or for a batch,
// each matrix by MatMulSerial on its own core, as nn.Attention runs them. The
// CPU reads its operands as it wants them, not transposed, and its GFLOPS are
// by the wall's time. It needs no GPU, so it runs where there is none: the
// products of a step on Windows's CPU, by the AVX2 kernel (step 3 of
// tasks/12b-cuda.md).
//
//	go test -run '^$' -bench MatMulCPU ./internal/gpu
func BenchmarkMatMulCPU(b *testing.B) {
	for _, p := range benchProducts {
		b.Run(p.String(), func(b *testing.B) {
			r := tensor.NewRNG(1)
			nb := p.n1 * p.n2
			as, bs, cs := make([]*tensor.Tensor, nb), make([]*tensor.Tensor, nb), make([]*tensor.Tensor, nb)
			for i := range nb {
				as[i], bs[i], cs[i] = tensor.Randn(r, p.m, p.k), tensor.Randn(r, p.k, p.n), tensor.New(p.m, p.n)
			}
			for b.Loop() {
				if nb == 1 {
					tensor.MatMulInto(cs[0], as[0], bs[0])
				} else {
					tensor.ParallelFor(nb, func(i int) { tensor.MatMulSerialInto(cs[i], as[i], bs[i]) })
				}
			}
			b.ReportMetric(p.flops()*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
		})
	}
}
