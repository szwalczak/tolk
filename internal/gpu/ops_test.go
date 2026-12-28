package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// shapes2 are the rows×cols of the tests of step 5's kernels (D13): none,
// one, a row of a SIMD group less one, one past a threadgroup of rows, and
// rows that span several threadgroups at widths that are no multiple of 32.
var shapes2 = [][2]int{{0, 3}, {1, 1}, {7, 31}, {9, 33}, {33, 257}}

// tensorOf is the float32s xs as a rows×cols tensor of the CPU, a copy.
func tensorOf(xs []float32, rows, cols int) *tensor.Tensor {
	return tensor.FromSlice(slices.Clone(xs), rows, cols)
}

// sameFloats fails t unless got and want are the same bits, entry by entry,
// naming what.
func sameFloats(t *testing.T, what string, got, want []float32) {
	t.Helper()
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Errorf("%s: entry %d of %d is %g (%#x), want the CPU's %g (%#x)",
				what, i, len(want), got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
			return
		}
	}
}

// gradCheck is testutil.GradCheck on the GPU: f(x) is the probe Σ r·out
// (testutil.Probe), in float64, of the output out that rec's kernels write
// from x, run in a batch of their own for each step. x is the input as the
// kernels read it, in a like out, which GradCheck moves, and g the gradient
// that the backward kernel gave for dy = r. set, if not nil, puts the inputs in place
// before each run, for a kernel that works in place.
func gradCheck(t *testing.T, c *Context, a *arena, rec func(b *Batch), set func(), out, r, x, g []float32, h float64) float64 {
	t.Helper()
	f := func() float64 {
		if set != nil {
			set()
		}
		b := begin(c, a.mem)
		rec(b)
		finish(t, b, a.mem)
		var s float64
		for i, ri := range r {
			s += float64(ri) * float64(out[i])
		}
		return s
	}
	return testutil.GradCheck(f, x, g, h)
}

// TestAdd: Add is tensor.AddInto, to the bit, into another matrix and in
// place, with the canaries, twice to the same bits.
func TestAdd(t *testing.T) {
	c := testContext(t)
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, d := s[0], s[1]
			a := newArena(t, c, spec{n, d, false}, spec{n, d, false}, spec{n, d, true}, spec{n, d, true})
			x, y, z, inPlace := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
			r := tensor.NewRNG(1)
			a.normal(0, r, 1)
			a.normal(1, r, 1)
			copy(a.f(3), a.f(0))
			want := tensor.AddInto(nil, tensorOf(a.f(0), n, d), tensorOf(a.f(1), n, d))
			a.run(t, c, func(b *Batch) {
				c.Add(b, z, x, y)
				c.Add(b, inPlace, inPlace, y)
			})
			sameFloats(t, "z", a.f(2), want.Data)
			sameFloats(t, "x + y in x's place", a.f(3), want.Data)
		})
	}
}

// linearShapes are B×I×O of the tests of the GPU's Linear: ones, sizes that
// are no multiple of a tile, and one at the scale of a model.
var linearShapes = [][3]int{{1, 1, 1}, {7, 8, 33}, {33, 7, 1}, {9, 64, 96}, {128, 32, 257}}

// TestLinear: the GPU's Linear is nn.Linear to the bit, forward and
// backward. Y = MatMul(X, W), then AddBias; dW += MatMul(Xᵀ, dY) at β = 1;
// db += ColSums(dY); dX = MatMul(dY, Wᵀ). The products give tensor.MatMul's
// bits (step 4), AddBias and the β = 1 accumulation one float32 addition an
// entry, and ColSums the float64 sum of nn.Linear's Backward (derivation
// 10). The gradients start from values of their own, so that accumulation
// is tested too.
func TestLinear(t *testing.T) {
	c := testContext(t)
	for _, s := range linearShapes {
		t.Run(fmt.Sprintf("%dx%dx%d", s[0], s[1], s[2]), func(t *testing.T) {
			bs, in, out := s[0], s[1], s[2]
			a := newArena(t, c,
				spec{bs, in, false}, spec{in, out, false}, spec{1, out, false}, spec{bs, out, false}, // X, W, b, dY
				spec{bs, out, true}, spec{in, out, true}, spec{1, out, true}, spec{bs, in, true}) // Y, dW, db, dX
			x, w, bias, dy, y, dw, db, dx := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4], a.mats[5], a.mats[6], a.mats[7]
			r := tensor.NewRNG(2)
			for i := range 7 {
				if i != 4 { // Y is written whole
					a.normal(i, r, 1)
				}
			}
			l := nn.NewLinear(in, out, 0, nil)
			copy(l.W.W.Data, a.f(1))
			copy(l.B.W.Data, a.f(2))
			copy(l.W.Grad.Data, a.f(5))
			copy(l.B.Grad.Data, a.f(6))
			wantY := l.Forward(tensorOf(a.f(0), bs, in))
			wantDX := l.Backward(tensorOf(a.f(3), bs, out))
			a.run(t, c, func(b *Batch) {
				c.MatMul(b, y, x, false, w, false, 1, 0)
				c.AddBias(b, y, bias)
				c.MatMul(b, dw, x, true, dy, false, 1, 1)
				c.ColSums(b, db, dy)
				c.MatMul(b, dx, dy, false, w, true, 1, 0)
			})
			sameFloats(t, "Y", a.f(4), wantY.Data)
			sameFloats(t, "W.Grad", a.f(5), l.W.Grad.Data)
			sameFloats(t, "B.Grad", a.f(6), l.B.Grad.Data)
			sameFloats(t, "dX", a.f(7), wantDX.Data)
		})
	}
}

// TestBiasGradCheck: ColSums is the gradient of AddBias in its bias,
// testutil.GradCheck on the GPU at h = 1, AddBias being linear in it.
func TestBiasGradCheck(t *testing.T) {
	c := testContext(t)
	const n, d = 9, 33
	a := newArena(t, c, spec{n, d, true}, spec{1, d, false}, spec{n, d, false}, spec{1, d, true}) // Y, b, r, db
	y, bias, rm, db := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
	r := tensor.NewRNG(3)
	y0 := make([]float32, n*d)
	for i := range y0 {
		y0[i] = float32(r.Normal())
	}
	a.normal(1, r, 1)
	a.normal(2, r, 1)
	clear(a.f(3))
	b := begin(c, a.mem)
	c.ColSums(b, db, rm)
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.AddBias(b, y, bias) }, func() { copy(a.f(0), y0) },
		a.f(0), a.f(2), a.f(1), a.f(3), 1)
	t.Logf("the bias's gradient: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("ColSums against AddBias: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// The constants of GELU's tanh form, exact: nn's geluS and geluK.
var geluS, geluK = math.Sqrt(2 / math.Pi), 0.044715

// geluE is g(x) by gelu's operations in ops.metal, with derivation 10's
// bound: u = s·fma(k, x·x·x, x), then (½·x)·(1 + tanh(u)).
func geluE(x float32) ev {
	v := in(x)
	t := konst(geluS).mul(fmaE(konst(geluK), v.mul(v).mul(v), v)).tanh()
	return konst(0.5).mul(v).mul(konst(1).add(t))
}

// geluBackwardE is dy·g′(x) by gelu_backward's operations, with derivation
// 10's bound: a = ½·(1 + t), b = ½·x·((1 − t)·(1 + t))·s·fma(3k, x·x, 1),
// dy·(a + b).
func geluBackwardE(dy, x float32) ev {
	v := in(x)
	t := konst(geluS).mul(fmaE(konst(geluK), v.mul(v).mul(v), v)).tanh()
	one := konst(1)
	a := konst(0.5).mul(one.add(t))
	b := konst(0.5).mul(v).mul(one.sub(t).mul(one.add(t))).mul(konst(geluS)).mul(fmaE(konst(3*geluK), v.mul(v), one))
	return in(dy).mul(a.add(b))
}

// TestGELU: GELU and GELUBackward against nn.GELU, each entry within
// derivation 10's bound of the CPU's, at inputs of N(0, 3²), which reach
// where tanh is ±1, and at 0, ±1 and ±10; in place too, to the same bits.
// It logs the largest ratio of an error to its bound.
func TestGELU(t *testing.T) {
	c := testContext(t)
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, d := s[0], s[1]
			a := newArena(t, c, spec{n, d, false}, spec{n, d, false}, spec{n, d, true}, spec{n, d, true}, spec{n, d, true})
			x, dy, y, dx, inPlace := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4]
			r := tensor.NewRNG(4)
			a.normal(0, r, 3)
			a.normal(1, r, 1)
			copy(a.f(0), []float32{0, 1, -1, 10, -10})
			copy(a.f(4), a.f(1))
			var g nn.GELU
			wantY := g.Forward(tensorOf(a.f(0), n, d))
			wantDX := g.Backward(tensorOf(a.f(1), n, d))
			a.run(t, c, func(b *Batch) {
				c.GELU(b, y, x)
				c.GELUBackward(b, dx, dy, x)
				c.GELUBackward(b, inPlace, inPlace, x)
			})
			var wy, wdx worst
			for i, xi := range a.f(0) {
				if !wy.within(a.f(2)[i], float64(wantY.Data[i]), geluE(xi)) {
					t.Errorf("g(%g) = %g, want %g within %g", xi, a.f(2)[i], wantY.Data[i], geluE(xi).e)
				}
				if e := geluBackwardE(a.f(1)[i], xi); !wdx.within(a.f(3)[i], float64(wantDX.Data[i]), e) {
					t.Errorf("dy·g′(%g) = %g, want %g within %g", xi, a.f(3)[i], wantDX.Data[i], e.e)
				}
			}
			sameFloats(t, "dx in dy's place", a.f(4), a.f(3))
			t.Logf("the largest error against its bound: %v forward, %v backward", wy, wdx)
		})
	}
}

// TestGELUGradCheck: GELUBackward is the gradient of GELU, by
// testutil.GradCheck on the GPU (GradStep32, GradTol32: GELU rounds to
// float32, as on the CPU).
func TestGELUGradCheck(t *testing.T) {
	c := testContext(t)
	const n, d = 3, 11
	a := newArena(t, c, spec{n, d, false}, spec{n, d, true}, spec{n, d, false}, spec{n, d, true}) // x, y, r, dx
	x, y, rm, dx := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
	r := tensor.NewRNG(5)
	a.normal(0, r, 2)
	a.normal(2, r, 1)
	b := begin(c, a.mem)
	c.GELUBackward(b, dx, rm, x)
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.GELU(b, y, x) }, nil, a.f(1), a.f(2), a.f(0), a.f(3), testutil.GradStep32)
	t.Logf("GELU: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("GELUBackward against GELU: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// embedShapes are the tests' embeddings: V, T, d, the windows' t and their
// count B, from one window of one id to several windows that repeat ids.
var embedShapes = []struct{ v, tt, d, t, b int }{
	{1, 1, 1, 1, 1}, {5, 4, 3, 4, 3}, {50, 16, 33, 9, 7}, {300, 64, 64, 64, 4},
}

// TestEmbed: Embed and the two scatters are gpt's embedding, nn.Embedding's
// Forward and Backward for C at the ids and for P at the positions, to the
// bit: E = C[x] + P by one addition an entry, and dC and dP added in the
// CPU's order (D12, derivation 8), into gradients that start from values of
// their own. The ids repeat, so a row of dC gets several rows of dE.
func TestEmbed(t *testing.T) {
	c := testContext(t)
	for _, s := range embedShapes {
		t.Run(fmt.Sprintf("V%d_T%d_d%d_t%d_B%d", s.v, s.tt, s.d, s.t, s.b), func(t *testing.T) {
			n := s.b * s.t
			a := newArena(t, c,
				spec{1, n, false}, spec{s.v, s.d, false}, spec{s.tt, s.d, false}, spec{n, s.d, false}, // ids, C, P, dE
				spec{1, 2 * n, false}, spec{1, 2 * n, false}, // the orders of the ids and of the positions
				spec{n, s.d, true}, spec{s.v, s.d, true}, spec{s.tt, s.d, true}) // E, dC, dP
			ids, tok, pos, de, byID, byPos, e, dc, dp := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4], a.mats[5], a.mats[6], a.mats[7], a.mats[8]
			r := tensor.NewRNG(6)
			keys, posKeys := make([]int, n), make([]int, n)
			for k := range n {
				keys[k], posKeys[k] = r.IntN(min(s.v, 1+n/2)), k%s.t // fewer distinct ids than rows
				a.u(0)[k] = uint32(keys[k])
			}
			for i := 1; i < 9; i++ {
				if i != 4 && i != 5 && i != 6 {
					a.normal(i, r, 1)
				}
			}
			SortRows(a.u(4), a.u(0), s.v)
			pk := make([]uint32, n)
			for k := range n {
				pk[k] = uint32(posKeys[k])
			}
			SortRows(a.u(5), pk, s.tt)
			cpuTok, cpuPos := nn.NewEmbedding(s.v, s.d, r), nn.NewEmbedding(s.tt, s.d, r)
			copy(cpuTok.Table.W.Data, a.f(1))
			copy(cpuPos.Table.W.Data, a.f(2))
			copy(cpuTok.Table.Grad.Data, a.f(7))
			copy(cpuPos.Table.Grad.Data, a.f(8))
			wantE := tensor.AddInto(nil, cpuTok.Forward(keys, 1), cpuPos.Forward(posKeys, 1))
			cpuTok.Backward(tensorOf(a.f(3), n, s.d))
			cpuPos.Backward(tensorOf(a.f(3), n, s.d))
			a.run(t, c, func(b *Batch) {
				c.Embed(b, e, ids, tok, pos, s.t)
				c.ScatterAdd(b, dc, de, byID)
				c.ScatterAdd(b, dp, de, byPos)
			})
			sameFloats(t, "E", a.f(6), wantE.Data)
			sameFloats(t, "dC", a.f(7), cpuTok.Table.Grad.Data)
			sameFloats(t, "dP", a.f(8), cpuPos.Table.Grad.Data)
		})
	}
}

// TestEmbedGradCheck: ScatterAdd by the ids and by the positions is the
// gradient of Embed in C and in P, by testutil.GradCheck on the GPU at h = 1,
// Embed being linear in both.
func TestEmbedGradCheck(t *testing.T) {
	c := testContext(t)
	const v, tt, d, wt, nb = 6, 5, 4, 5, 2
	const n = wt * nb
	a := newArena(t, c, spec{1, n, false}, spec{v, d, false}, spec{tt, d, false}, spec{n, d, false}, // ids, C, P, r
		spec{1, 2 * n, false}, spec{1, 2 * n, false}, spec{n, d, true}, spec{v, d, true}, spec{tt, d, true}) // orders, E, dC, dP
	r := tensor.NewRNG(7)
	pk := make([]uint32, n)
	for k := range n {
		a.u(0)[k], pk[k] = uint32(r.IntN(v)), uint32(k%wt)
	}
	for _, i := range []int{1, 2, 3} {
		a.normal(i, r, 1)
	}
	SortRows(a.u(4), a.u(0), v)
	SortRows(a.u(5), pk, tt)
	clear(a.f(7))
	clear(a.f(8))
	m := a.mats
	b := begin(c, a.mem)
	c.ScatterAdd(b, m[7], m[3], m[4])
	c.ScatterAdd(b, m[8], m[3], m[5])
	finish(t, b, a.mem)
	embed := func(b *Batch) { c.Embed(b, m[6], m[0], m[1], m[2], wt) }
	for _, x := range []struct {
		name string
		in   int
		grad int
	}{{"C", 1, 7}, {"P", 2, 8}} {
		err := gradCheck(t, c, a, embed, nil, a.f(6), a.f(3), a.f(x.in), a.f(x.grad), 1)
		t.Logf("%s: error %.3g", x.name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("ScatterAdd against Embed in %s: error %g, want %g at most", x.name, err, testutil.GradTol32)
		}
	}
}

// TestGather: Gather copies the chosen rows, in their order, repeated or
// not, to the bit, as gpt.Model's pick does: subnormals, −0 and the payload
// of a NaN among them.
func TestGather(t *testing.T) {
	c := testContext(t)
	for _, s := range [][3]int{{0, 3, 2}, {1, 1, 1}, {9, 33, 5}, {40, 257, 70}} { // rows of src, d, rows chosen
		t.Run(fmt.Sprintf("%dx%d_%d", s[0], s[1], s[2]), func(t *testing.T) {
			n, d, k := s[0], s[1], s[2]
			if n == 0 {
				k = 0
			}
			a := newArena(t, c, spec{n, d, false}, spec{1, k, false}, spec{k, d, true})
			r := tensor.NewRNG(8)
			a.normal(0, r, 1)
			copy(a.u(0), []uint32{1, 0x80000000, 0x7fc0ca12, 0x807fffff})
			want := make([]float32, 0, k*d)
			for i := range k {
				row := r.IntN(n)
				a.u(1)[i] = uint32(row)
				want = append(want, a.f(0)[row*d:(row+1)*d]...)
			}
			a.run(t, c, func(b *Batch) { c.Gather(b, a.mats[2], a.mats[0], a.mats[1]) })
			sameFloats(t, "the rows", a.f(2), want)
		})
	}
}

// sigmoidsE is σ(a) and 1 − σ(a) by sigmoids' operations in ops.metal, with
// derivation 10's bounds (of tasks/11-modern.md): e = exp(−|a|), p = 1 + e,
// q = 1/p and s = e/p; σ is q and 1 − σ is s for a ≥ 0, and the other way
// for a < 0.
func sigmoidsE(a float32) (sigma, rest ev) {
	e := in(-float32(math.Abs(float64(a)))).exp()
	p := konst(1).add(e)
	q, s := konst(1).div(p), e.div(p)
	if a >= 0 {
		return q, s
	}
	return s, q
}

// swigluE is y = (a·σ)·b by swiglu's operations, with derivation 10's bound.
func swigluE(a, b float32) ev {
	sigma, _ := sigmoidsE(a)
	return in(a).mul(sigma).mul(in(b))
}

// swigluBackwardE is dA = (dy·b)·(σ·fma(a, 1 − σ, 1)) and dB = dy·(a·σ) by
// swiglu_backward's operations, with derivation 10's bounds.
func swigluBackwardE(dy, a, b float32) (da, db ev) {
	sigma, rest := sigmoidsE(a)
	silu := in(a).mul(sigma)
	return in(dy).mul(in(b)).mul(sigma.mul(fmaE(in(a), rest, konst(1)))), in(dy).mul(silu)
}

// finite says whether every x is finite.
func finite(xs ...float32) bool {
	for _, x := range xs {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return false
		}
	}
	return true
}

// sameKind fails t, naming what, unless got and the CPU's want are both NaN,
// or the same infinity, or both finite: what an input that is not finite
// gives on each device (nn.SwiGLU's contract).
func sameKind(t *testing.T, what string, got, want float32) {
	t.Helper()
	g, w := float64(got), float64(want)
	if math.IsNaN(g) != math.IsNaN(w) || (math.IsInf(w, 0) || math.IsInf(g, 0)) && got != want {
		t.Errorf("%s = %g, want the CPU's %g", what, got, want)
	}
}

// TestSwiGLU (step 7 of tasks/11-modern.md): SwiGLU and SwiGLUBackward
// against nn.SwiGLU, each entry within derivation 10's bound of the CPU's,
// at gates of N(0, 3²) and values and dY of N(0, 1), and at gates where it is
// hardest: 0, ±1, ±10, SiLU's minimum −1.2785, where SiLU′ is 0, ±40, where
// σ rounds to 1 or e^a to below 2⁻¹²⁶, ±200 and ±10⁴, where exp(−|a|) is 0.
// Where a gate or a value is ±∞ or NaN, each output is NaN, or the same
// infinity, or finite, as on the CPU (nn.SwiGLU's contract), and a finite
// output within its bound. dx in x's place gives the bits of dx. It logs the
// largest ratio of an error to its bound.
func TestSwiGLU(t *testing.T) {
	c := testContext(t)
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	gates := []float32{0, 1, -1, 10, -10, -1.2785, -1.27846, 40, -40, 200, -200, 1e4, -1e4, inf, -inf, nan, 1, 0, -1.2785}
	values := []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, nan, inf, -inf}
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, h := s[0], s[1]
			a := newArena(t, c, spec{n, 2 * h, false}, spec{n, h, false}, // x, dy
				spec{n, h, true}, spec{n, 2 * h, true}, spec{n, 2 * h, true}) // y, dx, x then dx in its place
			x, dy, y, dx, inPlace := a.mats[0], a.mats[1], a.mats[2], a.mats[3], a.mats[4]
			r := tensor.NewRNG(18)
			for i := range n {
				for j := range h {
					a.f(0)[i*2*h+j] = float32(3 * r.Normal())
					a.f(0)[i*2*h+h+j] = float32(r.Normal())
				}
			}
			for k := range min(len(gates), n*h) { // the k-th entry's gate and value
				i, j := k/h, k%h
				a.f(0)[i*2*h+j], a.f(0)[i*2*h+h+j] = gates[k], values[k]
			}
			a.normal(1, r, 1)
			copy(a.f(4), a.f(0))
			var sw nn.SwiGLU
			wantY := sw.Forward(tensorOf(a.f(0), n, 2*h))
			wantDX := sw.Backward(tensorOf(a.f(1), n, h))
			a.run(t, c, func(b *Batch) {
				c.SwiGLU(b, y, x)
				c.SwiGLUBackward(b, dx, dy, x)
				c.SwiGLUBackward(b, inPlace, dy, inPlace)
			})
			var wy, wda, wdb worst
			for i := range n {
				for j := range h {
					ga, gb, d := a.f(0)[i*2*h+j], a.f(0)[i*2*h+h+j], a.f(1)[i*h+j]
					ka, kb := i*2*h+j, i*2*h+h+j
					got := [3]float32{a.f(2)[i*h+j], a.f(3)[ka], a.f(3)[kb]}
					want := [3]float32{wantY.Data[i*h+j], wantDX.Data[ka], wantDX.Data[kb]}
					fa, fb := swigluBackwardE(d, ga, gb)
					for o, e := range []struct {
						name string
						x    ev
						w    *worst
					}{{"y", swigluE(ga, gb), &wy}, {"dA", fa, &wda}, {"dB", fb, &wdb}} {
						what := fmt.Sprintf("%s at a = %g, b = %g, dy = %g", e.name, ga, gb, d)
						if !finite(ga, gb) {
							sameKind(t, what, got[o], want[o])
							if !finite(got[o]) {
								continue
							}
						}
						if !e.w.within(got[o], float64(want[o]), e.x) {
							t.Errorf("%s: %g, want %g within %g", what, got[o], want[o], e.x.e)
						}
					}
				}
			}
			sameFloats(t, "dx in x's place", a.f(4), a.f(3))
			t.Logf("the largest error against its bound: y %v, dA %v, dB %v", wy, wda, wdb)
		})
	}
}

// TestSwiGLUGradCheck: SwiGLUBackward is the gradient of SwiGLU in the gate
// and the value, by testutil.GradCheck on the GPU (GradStep32, GradTol32:
// SwiGLU rounds to float32, as on the CPU).
func TestSwiGLUGradCheck(t *testing.T) {
	c := testContext(t)
	const n, h = 3, 11
	a := newArena(t, c, spec{n, 2 * h, false}, spec{n, h, true}, spec{n, h, false}, spec{n, 2 * h, true}) // x, y, r, dx
	x, y, rm, dx := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
	r := tensor.NewRNG(19)
	a.normal(0, r, 2)
	a.normal(2, r, 1)
	b := begin(c, a.mem)
	c.SwiGLUBackward(b, dx, rm, x)
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.SwiGLU(b, y, x) }, nil, a.f(1), a.f(2), a.f(0), a.f(3), testutil.GradStep32)
	t.Logf("SwiGLU: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("SwiGLUBackward against SwiGLU: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// rotaryE is the pair (x₀, x₁) turned by rotary's operations in ops.metal,
// with derivation 10's bounds (of tasks/11-modern.md), from the CPU's float64
// cos c and signed sin s, which the GPU reads rounded to float32:
// x′₀ = fma(x₀, c, (−x₁)·s) and x′₁ = fma(x₀, s, x₁·c). The CPU's own float64
// table and products add up to 10⁻¹⁵·(|x₀| + |x₁|), as nn's
// TestRotaryIsDerivation allows them.
func rotaryE(x0, x1 float32, c, s float64) (ev, ev) {
	ce, se := ev{c, math.Abs(float64(float32(c)) - c)}, ev{s, math.Abs(float64(float32(s)) - s)}
	y0 := fmaE(in(x0), ce, in(-x1).mul(se))
	y1 := fmaE(in(x0), se, in(x1).mul(ce))
	cpu := 1e-15 * (math.Abs(float64(x0)) + math.Abs(float64(x1)))
	y0.e += cpu
	y1.e += cpu
	return y0, y1
}

// rotaryShapes are the tests' turns: heads of d_h, rows of the heads' Q, K
// and V side by side as in Proj's output (3d), windows of t and their count,
// and the table's T ≥ t.
var rotaryShapes = []struct{ heads, dh, t, b, tt int }{
	{1, 2, 1, 1, 1}, {4, 8, 16, 3, 16}, {3, 6, 33, 2, 40}, {2, 64, 64, 2, 64},
}

// TestRotary (step 7 of tasks/11-modern.md): Rotary and RotaryBackward
// against nn.Rotary's Forward and Backward from position 0, over the Q and K
// columns of rows laid out as Proj's output, from nn.Rotary.Table rounded to
// float32:
//   - each turned entry within derivation 10's bound of the CPU's;
//   - V's columns keep their bits, and so does every entry of a row at
//     position 0, where cos is 1 and sin 0;
//   - the canaries around the table, and two runs to the same bits.
//
// It logs the largest ratio of an error to its bound.
func TestRotary(t *testing.T) {
	c := testContext(t)
	for _, s := range rotaryShapes {
		t.Run(fmt.Sprintf("H%d_dh%d_t%d_B%d_T%d", s.heads, s.dh, s.t, s.b, s.tt), func(t *testing.T) {
			d, n, half := s.heads*s.dh, s.b*s.t, s.dh/2
			a := newArena(t, c, spec{s.tt, half, false}, spec{s.tt, half, false}, // cos, sin
				spec{n, 3 * d, true}, spec{n, 3 * d, true}) // z, dz
			cosm, sinm, z, dz := a.mats[0], a.mats[1], a.mats[2], a.mats[3]
			rot := nn.NewRotary(s.dh)
			cos, sin := rot.Table(s.tt)
			for i := range cos {
				a.f(0)[i], a.f(1)[i] = float32(cos[i]), float32(sin[i])
			}
			r := tensor.NewRNG(20)
			a.normal(2, r, 3)
			a.normal(3, r, 1)
			x, dx := slices.Clone(a.f(2)), slices.Clone(a.f(3))
			want, wantD := tensorOf(x, n, 3*d), tensorOf(dx, n, 3*d)
			rot.Forward(want, 2*d, s.t, 0)
			rot.Backward(wantD, 2*d, s.t, 0)
			a.run(t, c, func(b *Batch) {
				c.Rotary(b, z, 2*d, s.t, cosm, sinm)
				c.RotaryBackward(b, dz, 2*d, s.t, cosm, sinm)
			})
			var wf, wb worst
			for k := range n {
				p := k % s.t
				for q := range d { // the pairs of Q and K
					at := p*half + q%half
					for _, e := range []struct {
						name    string
						in, got []float32
						want    []float32
						sign    float64
						w       *worst
					}{{"forward", x, a.f(2), want.Data, 1, &wf}, {"backward", dx, a.f(3), wantD.Data, -1, &wb}} {
						o := k*3*d + 2*q
						y0, y1 := rotaryE(e.in[o], e.in[o+1], cos[at], e.sign*sin[at])
						for j, y := range []ev{y0, y1} {
							if !e.w.within(e.got[o+j], float64(e.want[o+j]), y) {
								t.Errorf("%s, row %d, column %d: %g, want %g within %g", e.name, k, 2*q+j, e.got[o+j], e.want[o+j], y.e)
							}
						}
					}
				}
				sameFloats(t, fmt.Sprintf("row %d's V", k), a.f(2)[k*3*d+2*d:(k+1)*3*d], x[k*3*d+2*d:(k+1)*3*d])
				if p == 0 {
					sameFloats(t, fmt.Sprintf("row %d, at position 0", k), a.f(2)[k*3*d:(k+1)*3*d], x[k*3*d:(k+1)*3*d])
				}
			}
			t.Logf("the largest error against its bound: forward %v, backward %v", wf, wb)
		})
	}
}

// TestRotaryGradCheck: RotaryBackward is the gradient of Rotary, by
// testutil.GradCheck on the GPU at h = 1, the turn being linear in z: the
// probe reads every column, V's too, whose gradient is the probe's own, and
// Rotary turns in place, so each run starts from z again.
func TestRotaryGradCheck(t *testing.T) {
	c := testContext(t)
	const heads, dh, tt, nb = 2, 4, 5, 2
	const d, n = heads * dh, tt * nb
	a := newArena(t, c, spec{tt, dh / 2, false}, spec{tt, dh / 2, false}, // cos, sin
		spec{n, 3 * d, true}, spec{n, 3 * d, false}, spec{n, 3 * d, true}) // z, the probe's r, dz
	m := a.mats
	cos, sin := nn.NewRotary(dh).Table(tt)
	for i := range cos {
		a.f(0)[i], a.f(1)[i] = float32(cos[i]), float32(sin[i])
	}
	r := tensor.NewRNG(21)
	a.normal(2, r, 1)
	a.normal(3, r, 1)
	z := slices.Clone(a.f(2))
	copy(a.f(4), a.f(3))
	b := begin(c, a.mem)
	c.RotaryBackward(b, m[4], 2*d, tt, m[0], m[1])
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.Rotary(b, m[2], 2*d, tt, m[0], m[1]) }, func() { copy(a.f(2), z) },
		a.f(2), a.f(3), z, a.f(4), 1)
	t.Logf("z: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("RotaryBackward against Rotary: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// TestGatherGradCheck: the embedding without P is Gather of C's rows by the
// ids (step 7 of tasks/11-modern.md), and ScatterAdd by the ids is its
// gradient in C, by testutil.GradCheck on the GPU at h = 1, Gather being
// linear in C.
func TestGatherGradCheck(t *testing.T) {
	c := testContext(t)
	const v, d, n = 6, 4, 9
	a := newArena(t, c, spec{1, n, false}, spec{v, d, false}, spec{n, d, false}, // ids, C, r
		spec{1, 2 * n, false}, spec{n, d, true}, spec{v, d, true}) // the order, E, dC
	m := a.mats
	r := tensor.NewRNG(22)
	for k := range n {
		a.u(0)[k] = uint32(r.IntN(v))
	}
	a.normal(1, r, 1)
	a.normal(2, r, 1)
	SortRows(a.u(3), a.u(0), v)
	clear(a.f(5))
	b := begin(c, a.mem)
	c.ScatterAdd(b, m[5], m[2], m[3])
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.Gather(b, m[4], m[1], m[0]) }, nil, a.f(4), a.f(2), a.f(1), a.f(5), 1)
	t.Logf("C: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("ScatterAdd against Gather in C: error %g, want %g at most", err, testutil.GradTol32)
	}
}
