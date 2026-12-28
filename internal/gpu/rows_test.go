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

// ins is the float32s xs as exact inputs of a kernel.
func ins(xs []float32) []ev {
	e := make([]ev, len(xs))
	for i, x := range xs {
		e[i] = in(x)
	}
	return e
}

// layerNormE is a row x of layernorm, by its operations in rows.metal, with
// derivation 10's bounds: μ = Σx/d, the deviations x − μ, σ² = Σ dev²/d by
// fused multiply-adds, r = rsqrt(σ² + ε), x̂ = dev·r, y = fma(γ, x̂, β).
func layerNormE(x, gamma, beta []float32) (y, xhat []ev, r ev) {
	d := in(float32(len(x)))
	mu := sumE(ins(x)).div(d)
	dev := make([]ev, len(x))
	for j, xj := range x {
		dev[j] = in(xj).sub(mu)
	}
	r = dotE(dev, dev).div(d).add(konst(nn.NormEps)).rsqrt()
	for j := range x {
		xhat = append(xhat, dev[j].mul(r))
		y = append(y, fmaE(in(gamma[j]), xhat[j], in(beta[j])))
	}
	return y, xhat, r
}

// layerNormBackwardE is a row of layernorm_backward's dx, by its operations,
// with derivation 10's bounds, from dy, x̂ and γ, exact, and r, which may
// carry an error: h = dy·γ, a = Σh/d, b = Σ h·x̂/d by fused multiply-adds,
// dx = r·fma(−x̂, b, h − a).
func layerNormBackwardE(dy, xhat, gamma []float32, r ev) []ev {
	d := in(float32(len(dy)))
	h := make([]ev, len(dy))
	for j := range dy {
		h[j] = in(dy[j]).mul(in(gamma[j]))
	}
	a, b := sumE(h).div(d), dotE(h, ins(xhat)).div(d)
	dx := make([]ev, len(dy))
	for j := range dy {
		dx[j] = r.mul(fmaE(in(-xhat[j]), b, h[j].sub(a)))
	}
	return dx
}

// exactR is r = 1/√(σ² + ε) of the row x in float64, as nn.LayerNorm
// computes it, up to the roundings of float64.
func exactR(x []float32) float64 {
	var mean, v float64
	for _, xj := range x {
		mean += float64(xj)
	}
	mean /= float64(len(x))
	for _, xj := range x {
		v += (float64(xj) - mean) * (float64(xj) - mean)
	}
	return 1 / math.Sqrt(v/float64(len(x))+nn.NormEps)
}

// TestLayerNorm: LayerNorm and LayerNormBackward against nn.LayerNorm, on
// rows of N(μ, σ²) with μ and σ drawn for each row, some far from 0, and a
// row of equal numbers. The CPU gives β for it; the GPU, whose float32 mean
// of equal numbers may round, gives β within the bound:
//   - y, x̂ and r within derivation 10's bounds of the CPU's. The CPU's x̂ is
//     the Y of a LayerNorm with γ = 1 and β = 0, which is float32(x̂) itself;
//     its r is not exported, so r is held to the exact one;
//   - from the CPU's x̂ and the exact r rounded to float32, which the bound
//     carries: dx within its bound of the CPU's, and dγ and dβ the CPU's
//     bits (ColDots and ColSums), into gradients that start from values of
//     their own.
//
// It logs the largest ratio of an error to its bound.
func TestLayerNorm(t *testing.T) {
	c := testContext(t)
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, d := s[0], s[1]
			a := newArena(t, c,
				spec{n, d, false}, spec{1, d, false}, spec{1, d, false}, // x, γ, β
				spec{n, d, true}, spec{n, d, true}, spec{1, n, true}, // y, x̂, r
				spec{n, d, false}, spec{n, d, false}, spec{1, n, false}, // dy, the CPU's x̂, the exact r rounded
				spec{n, d, true}, spec{1, d, true}, spec{1, d, true}) // dx, dγ, dβ
			m := a.mats
			r := tensor.NewRNG(9)
			for i := range n {
				mu, sigma := 10*r.Normal(), math.Exp(2*r.Normal())
				for j := range d {
					a.f(0)[i*d+j] = float32(mu + sigma*r.Normal())
					if i == 1 {
						a.f(0)[i*d+j] = float32(mu) // equal numbers
					}
				}
			}
			for _, i := range []int{1, 2, 6, 10, 11} {
				a.normal(i, r, 1)
			}
			l, unit := nn.NewLayerNorm(d), nn.NewLayerNorm(d)
			copy(l.Gain.W.Data, a.f(1))
			copy(l.Bias.W.Data, a.f(2))
			x := tensorOf(a.f(0), n, d)
			wantY := l.Forward(x, true)
			copy(a.f(7), unit.Forward(x, true).Data) // the CPU's x̂
			for i := range n {
				a.f(8)[i] = float32(exactR(a.f(0)[i*d : (i+1)*d]))
			}
			copy(unit.Gain.W.Data, a.f(1)) // its forward is done: x̂ and r do not depend on γ
			copy(unit.Gain.Grad.Data, a.f(10))
			copy(unit.Bias.Grad.Data, a.f(11))
			wantDX := unit.Backward(tensorOf(a.f(6), n, d))
			a.run(t, c, func(b *Batch) {
				c.LayerNorm(b, m[3], m[4], m[5], m[0], m[1], m[2])
				c.LayerNormBackward(b, m[9], m[10], m[11], m[6], m[7], m[8], m[1])
			})
			var wy, wx, wr, wdx worst
			for i := range n {
				row := func(k int) []float32 { return a.f(k)[i*d : (i+1)*d] }
				y, xhat, rr := layerNormE(row(0), a.f(1), a.f(2))
				if !wr.within(a.f(5)[i], rr.v, rr) {
					t.Errorf("row %d: r = %g, want %g within %g", i, a.f(5)[i], rr.v, rr.e)
				}
				rIn := exactR(row(0))
				dx := layerNormBackwardE(row(6), row(7), a.f(1), ev{rIn, math.Abs(float64(a.f(8)[i]) - rIn)})
				for j := range d {
					k := i*d + j
					if !wy.within(a.f(3)[k], float64(wantY.Data[k]), y[j]) {
						t.Errorf("y[%d][%d] = %g, want %g within %g", i, j, a.f(3)[k], wantY.Data[k], y[j].e)
					}
					if !wx.within(a.f(4)[k], float64(a.f(7)[k]), xhat[j]) {
						t.Errorf("x̂[%d][%d] = %g, want %g within %g", i, j, a.f(4)[k], a.f(7)[k], xhat[j].e)
					}
					if !wdx.within(a.f(9)[k], float64(wantDX.Data[k]), dx[j]) {
						t.Errorf("dx[%d][%d] = %g, want %g within %g", i, j, a.f(9)[k], wantDX.Data[k], dx[j].e)
					}
				}
			}
			sameFloats(t, "dγ", a.f(10), unit.Gain.Grad.Data)
			sameFloats(t, "dβ", a.f(11), unit.Bias.Grad.Data)
			t.Logf("the largest error against its bound: y %v, x̂ %v, r %v, dx %v", wy, wx, wr, wdx)
		})
	}
}

// TestLayerNormGradCheck: LayerNormBackward is the gradient of LayerNorm in
// x, γ and β, by testutil.GradCheck on the GPU (GradStep32, GradTol32: a
// LayerNorm alone, as on the CPU).
func TestLayerNormGradCheck(t *testing.T) {
	c := testContext(t)
	const n, d = 3, 9
	a := newArena(t, c, spec{n, d, false}, spec{1, d, false}, spec{1, d, false}, // x, γ, β
		spec{n, d, true}, spec{n, d, true}, spec{1, n, true}, spec{n, d, false}, // y, x̂, r, the probe's r
		spec{n, d, true}, spec{1, d, true}, spec{1, d, true}) // dx, dγ, dβ
	m := a.mats
	r := tensor.NewRNG(10)
	for _, i := range []int{0, 1, 2, 6} {
		a.normal(i, r, 1)
	}
	clear(a.f(8))
	clear(a.f(9))
	forward := func(b *Batch) { c.LayerNorm(b, m[3], m[4], m[5], m[0], m[1], m[2]) }
	b := begin(c, a.mem)
	forward(b)
	c.LayerNormBackward(b, m[7], m[8], m[9], m[6], m[4], m[5], m[1])
	finish(t, b, a.mem)
	g := [3][]float32{slices.Clone(a.f(7)), slices.Clone(a.f(8)), slices.Clone(a.f(9))}
	for k, name := range []string{"x", "γ", "β"} {
		err := gradCheck(t, c, a, forward, nil, a.f(3), a.f(6), a.f(k), g[k], testutil.GradStep32)
		t.Logf("%s: error %.3g", name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("LayerNormBackward against LayerNorm in %s: error %g, want %g at most", name, err, testutil.GradTol32)
		}
	}
}

// rmsNormE is a row x of rmsnorm, by its operations in rows.metal, with
// derivation 10's bounds (of tasks/11-modern.md, by tasks/10b-gpu.md's
// rules): s = Σ x² by fused multiply-adds, ms = s/d, r = rsqrt(ms + ε),
// x̂ = x·r, y = γ·x̂.
func rmsNormE(x, gamma []float32) (y, xhat []ev, r ev) {
	r = dotE(ins(x), ins(x)).div(in(float32(len(x)))).add(konst(nn.NormEps)).rsqrt()
	for j := range x {
		xhat = append(xhat, in(x[j]).mul(r))
		y = append(y, in(gamma[j]).mul(xhat[j]))
	}
	return y, xhat, r
}

// rmsNormBackwardE is a row of rmsnorm_backward's dx, by its operations, with
// derivation 10's bounds, from dy, x̂ and γ, exact, and r, which may carry an
// error: h = dy·γ, b = Σ h·x̂/d by fused multiply-adds, dx = r·fma(−x̂, b, h).
func rmsNormBackwardE(dy, xhat, gamma []float32, r ev) []ev {
	h := make([]ev, len(dy))
	for j := range dy {
		h[j] = in(dy[j]).mul(in(gamma[j]))
	}
	b := dotE(h, ins(xhat)).div(in(float32(len(dy))))
	dx := make([]ev, len(dy))
	for j := range dy {
		dx[j] = r.mul(fmaE(in(-xhat[j]), b, h[j]))
	}
	return dx
}

// exactRMS is r = 1/√(ms + ε) of the row x in float64, as nn.RMSNorm
// computes it, up to the roundings of float64.
func exactRMS(x []float32) float64 {
	var ms float64
	for _, xj := range x {
		ms += float64(xj) * float64(xj)
	}
	return 1 / math.Sqrt(ms/float64(len(x))+nn.NormEps)
}

// TestRMSNorm (step 7 of tasks/11-modern.md): RMSNorm and RMSNormBackward
// against nn.RMSNorm, as TestLayerNorm holds LayerNorm, on rows of N(μ, σ²)
// with μ and σ drawn for each row, some far from 0, where RMSNorm does not
// center, and a row of zeros, which gives zeros:
//   - y, x̂ and r within derivation 10's bounds of the CPU's; its x̂ is the
//     Y of an RMSNorm with γ = 1, float32(x̂) itself, and its r is held to
//     the exact one;
//   - from the CPU's x̂ and the exact r rounded to float32, which the bound
//     carries: dx within its bound of the CPU's, and dγ the CPU's bits
//     (ColDots), into a gradient that starts from values of its own.
//
// It logs the largest ratio of an error to its bound.
func TestRMSNorm(t *testing.T) {
	c := testContext(t)
	for _, s := range shapes2 {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, d := s[0], s[1]
			a := newArena(t, c,
				spec{n, d, false}, spec{1, d, false}, // x, γ
				spec{n, d, true}, spec{n, d, true}, spec{1, n, true}, // y, x̂, r
				spec{n, d, false}, spec{n, d, false}, spec{1, n, false}, // dy, the CPU's x̂, the exact r rounded
				spec{n, d, true}, spec{1, d, true}) // dx, dγ
			m := a.mats
			r := tensor.NewRNG(16)
			for i := range n {
				mu, sigma := 10*r.Normal(), math.Exp(2*r.Normal())
				for j := range d {
					a.f(0)[i*d+j] = float32(mu + sigma*r.Normal())
					if i == 1 {
						a.f(0)[i*d+j] = 0
					}
				}
			}
			for _, i := range []int{1, 5, 9} {
				a.normal(i, r, 1)
			}
			l, unit := nn.NewRMSNorm(d), nn.NewRMSNorm(d)
			copy(l.Gain.W.Data, a.f(1))
			x := tensorOf(a.f(0), n, d)
			wantY := l.Forward(x, true)
			copy(a.f(6), unit.Forward(x, true).Data) // the CPU's x̂
			for i := range n {
				a.f(7)[i] = float32(exactRMS(a.f(0)[i*d : (i+1)*d]))
			}
			copy(unit.Gain.W.Data, a.f(1)) // its forward is done: x̂ and r do not depend on γ
			copy(unit.Gain.Grad.Data, a.f(9))
			wantDX := unit.Backward(tensorOf(a.f(5), n, d))
			a.run(t, c, func(b *Batch) {
				c.RMSNorm(b, m[2], m[3], m[4], m[0], m[1])
				c.RMSNormBackward(b, m[8], m[9], m[5], m[6], m[7], m[1])
			})
			var wy, wx, wr, wdx worst
			for i := range n {
				row := func(k int) []float32 { return a.f(k)[i*d : (i+1)*d] }
				y, xhat, rr := rmsNormE(row(0), a.f(1))
				if !wr.within(a.f(4)[i], rr.v, rr) {
					t.Errorf("row %d: r = %g, want %g within %g", i, a.f(4)[i], rr.v, rr.e)
				}
				rIn := exactRMS(row(0))
				dx := rmsNormBackwardE(row(5), row(6), a.f(1), ev{rIn, math.Abs(float64(a.f(7)[i]) - rIn)})
				for j := range d {
					k := i*d + j
					if !wy.within(a.f(2)[k], float64(wantY.Data[k]), y[j]) {
						t.Errorf("y[%d][%d] = %g, want %g within %g", i, j, a.f(2)[k], wantY.Data[k], y[j].e)
					}
					if !wx.within(a.f(3)[k], float64(a.f(6)[k]), xhat[j]) {
						t.Errorf("x̂[%d][%d] = %g, want %g within %g", i, j, a.f(3)[k], a.f(6)[k], xhat[j].e)
					}
					if !wdx.within(a.f(8)[k], float64(wantDX.Data[k]), dx[j]) {
						t.Errorf("dx[%d][%d] = %g, want %g within %g", i, j, a.f(8)[k], wantDX.Data[k], dx[j].e)
					}
				}
			}
			if n > 1 && !testutil.IsZero(a.f(2)[d:2*d]) {
				t.Errorf("a row of zeros gives %v, want zeros", a.f(2)[d:2*d])
			}
			sameFloats(t, "dγ", a.f(9), unit.Gain.Grad.Data)
			t.Logf("the largest error against its bound: y %v, x̂ %v, r %v, dx %v", wy, wx, wr, wdx)
		})
	}
}

// TestRMSNormGradCheck: RMSNormBackward is the gradient of RMSNorm in x and
// γ, by testutil.GradCheck on the GPU (GradStep32, GradTol32: an RMSNorm
// alone, as on the CPU).
func TestRMSNormGradCheck(t *testing.T) {
	c := testContext(t)
	const n, d = 3, 9
	a := newArena(t, c, spec{n, d, false}, spec{1, d, false}, // x, γ
		spec{n, d, true}, spec{n, d, true}, spec{1, n, true}, spec{n, d, false}, // y, x̂, r, the probe's r
		spec{n, d, true}, spec{1, d, true}) // dx, dγ
	m := a.mats
	r := tensor.NewRNG(17)
	for _, i := range []int{0, 1, 5} {
		a.normal(i, r, 1)
	}
	clear(a.f(7))
	forward := func(b *Batch) { c.RMSNorm(b, m[2], m[3], m[4], m[0], m[1]) }
	b := begin(c, a.mem)
	forward(b)
	c.RMSNormBackward(b, m[6], m[7], m[5], m[3], m[4], m[1])
	finish(t, b, a.mem)
	g := [2][]float32{slices.Clone(a.f(6)), slices.Clone(a.f(7))}
	for k, name := range []string{"x", "γ"} {
		err := gradCheck(t, c, a, forward, nil, a.f(2), a.f(5), a.f(k), g[k], testutil.GradStep32)
		t.Logf("%s: error %.3g", name, err)
		if !(err <= testutil.GradTol32) {
			t.Errorf("RMSNormBackward against RMSNorm in %s: error %g, want %g at most", name, err, testutil.GradTol32)
		}
	}
}

// softmaxE is the weights of a row's scores s_0 … s_i, by softmax's
// operations in rows.metal, with derivation 10's bounds: m = max, exact;
// e_j = exp(s_j − m); z = Σ e_j; p_j = e_j/z.
func softmaxE(s []float32) []ev {
	m := slices.Max(s)
	e := make([]ev, len(s))
	for j, x := range s {
		e[j] = in(x).sub(in(m)).exp()
	}
	z := sumE(e)
	for j := range e {
		e[j] = e[j].div(z)
	}
	return e
}

// softmaxBackwardE is a row's dS_0 … dS_i, by softmax_backward's operations,
// with derivation 10's bounds: m = Σ p·dA by fused multiply-adds, then
// p_j·(dA_j − m).
func softmaxBackwardE(p, da []float32) []ev {
	m := dotE(ins(p), ins(da))
	ds := make([]ev, len(p))
	for j := range p {
		ds[j] = in(p[j]).mul(in(da[j]).sub(m))
	}
	return ds
}

// softmaxShapes are the tests' scores: windows of t positions, and their
// count, the rows of a window being one after another.
var softmaxShapes = [][2]int{{1, 0}, {1, 1}, {7, 3}, {33, 2}, {64, 3}}

// TestSoftmax: Softmax and SoftmaxBackward on scores of N(0, 3²), each row a
// position i of its window:
//   - p within derivation 10's bound of nn.Softmax of the row's first i + 1
//     scores, which is nn.Attention's causal softmax to the bit;
//   - dS within its bound of the CPU's formula, in float64 rounded once:
//     causalSoftmaxBackward of nn, which is not exported, is written out;
//   - every entry after the position an exact +0, in p and in dS;
//   - causality: the entries after each row's position, in the scores and
//     in dA, replaced by NaNs, change no bit: they are not read;
//   - a row's bits do not depend on t: the same scores at a position of a
//     window of 7 and of one of 33 give the same weights.
//
// It logs the largest ratio of an error to its bound.
func TestSoftmax(t *testing.T) {
	c := testContext(t)
	nan := float32(math.NaN())
	for _, s := range softmaxShapes {
		t.Run(fmt.Sprintf("t%d_x%d", s[0], s[1]), func(t *testing.T) {
			tt, n := s[0], s[0]*s[1]
			// The scores and dA, then the same with NaNs after each position: the
			// weights in their places and in the copies' places, dS in dA's.
			a := newArena(t, c, spec{n, tt, true}, spec{n, tt, true}, spec{n, tt, true}, spec{n, tt, true})
			m := a.mats
			r := tensor.NewRNG(11)
			a.normal(0, r, 3)
			a.normal(1, r, 1)
			for k := range n * tt {
				a.f(2)[k], a.f(3)[k] = a.f(0)[k], a.f(1)[k]
				if k%tt > k/tt%tt {
					a.f(2)[k], a.f(3)[k] = nan, nan
				}
			}
			scores, da := slices.Clone(a.f(0)), slices.Clone(a.f(1))
			a.run(t, c, func(b *Batch) {
				c.Softmax(b, m[0])
				c.SoftmaxBackward(b, m[1], m[0])
				c.Softmax(b, m[2])
				c.SoftmaxBackward(b, m[3], m[2])
			})
			var wp, wds worst
			for k := range n {
				i := k % tt
				prefix := scores[k*tt : k*tt+i+1]
				want := nn.Softmax(tensorOf(prefix, 1, i+1)).Data
				p := softmaxE(prefix)
				ds := softmaxBackwardE(a.f(0)[k*tt:k*tt+i+1], da[k*tt:k*tt+i+1])
				for j := range tt {
					got, gotDS := a.f(0)[k*tt+j], a.f(1)[k*tt+j]
					if j > i {
						if math.Float32bits(got) != 0 || math.Float32bits(gotDS) != 0 {
							t.Errorf("row %d, after its position %d: p = %g, dS = %g, want +0", k, i, got, gotDS)
						}
						continue
					}
					if !wp.within(got, float64(want[j]), p[j]) {
						t.Errorf("row %d: p[%d] = %g, want %g within %g", k, j, got, want[j], p[j].e)
					}
					if wantDS := float64(float32(ds[j].v)); !wds.within(gotDS, wantDS, ds[j]) {
						t.Errorf("row %d: dS[%d] = %g, want %g within %g", k, j, gotDS, wantDS, ds[j].e)
					}
				}
			}
			sameFloats(t, "the weights with NaNs after each position", a.f(2), a.f(0))
			sameFloats(t, "dS with NaNs after each position", a.f(3), a.f(1))
			t.Logf("the largest error against its bound: p %v, dS %v", wp, wds)
		})
	}
	t.Run("t", func(t *testing.T) {
		a := newArena(t, c, spec{7, 7, true}, spec{33, 33, true})
		r := tensor.NewRNG(12)
		a.normal(0, r, 3)
		a.normal(1, r, 3)
		for i := range 7 {
			copy(a.f(1)[i*33:i*33+7], a.f(0)[i*7:i*7+7])
		}
		a.run(t, c, func(b *Batch) { c.Softmax(b, a.mats[0]); c.Softmax(b, a.mats[1]) })
		for i := range 7 {
			sameFloats(t, fmt.Sprintf("row %d at t = 33", i), a.f(1)[i*33:i*33+i+1], a.f(0)[i*7:i*7+i+1])
		}
	})
}

// TestSoftmaxGradCheck: SoftmaxBackward is the gradient of Softmax in the
// scores, by testutil.GradCheck on the GPU (GradStep32, GradTol32). The
// entries after each position have no effect and a gradient of 0.
func TestSoftmaxGradCheck(t *testing.T) {
	c := testContext(t)
	const tt, nb = 5, 2
	const n = tt * nb
	a := newArena(t, c, spec{n, tt, true}, spec{n, tt, false}, spec{n, tt, true}) // p, the probe's r, dS
	r := tensor.NewRNG(13)
	a.normal(0, r, 1)
	a.normal(1, r, 1)
	scores := slices.Clone(a.f(0))
	set := func() { copy(a.f(0), scores) }
	b := begin(c, a.mem)
	c.Softmax(b, a.mats[0])
	finish(t, b, a.mem)
	copy(a.f(2), a.f(1))
	b = begin(c, a.mem)
	c.SoftmaxBackward(b, a.mats[2], a.mats[0])
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.Softmax(b, a.mats[0]) }, set, a.f(0), a.f(1), scores, a.f(2), testutil.GradStep32)
	t.Logf("the scores: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("SoftmaxBackward against Softmax: error %g, want %g at most", err, testutil.GradTol32)
	}
}

// crossEntropyE is a row's loss and gradient, by cross_entropy's operations
// in rows.metal, with derivation 10's bounds, for its logits z, its target y
// and its coefficient c: m = max, exact; σ = Σ exp(z − m); ℓ = (m − z_y) +
// log σ; dz_j = c·(exp(z_j − m)/σ − [j = y]).
func crossEntropyE(z []float32, y int, c ev) (loss ev, dz []ev) {
	m := in(slices.Max(z))
	e := make([]ev, len(z))
	for j, x := range z {
		e[j] = in(x).sub(m).exp()
	}
	s := sumE(e)
	loss = m.sub(in(z[y])).add(s.log())
	for j := range z {
		g := e[j].div(s)
		if j == y {
			g = g.sub(konst(1))
		}
		dz = append(dz, c.mul(g))
	}
	return loss, dz
}

// TestCrossEntropy: CrossEntropy and CrossEntropyGrad against
// nn.SoftmaxCrossEntropy with weights of rows, one of them 0, on logits of
// N(0, σ²) with σ drawn for each row up to 30:
//   - each loss within derivation 10's bound of AppendLosses's, in float64;
//   - each entry of dz within its bound of the CPU's, with c = w/W rounded
//     to float32, which the bound carries;
//   - the loss alone gives the losses' bits, and dz in z's place the bits of
//     dz.
//
// It logs the largest ratio of an error to its bound.
func TestCrossEntropy(t *testing.T) {
	c := testContext(t)
	for _, s := range [][2]int{{0, 3}, {1, 1}, {7, 33}, {9, 257}, {17, 4096}} {
		t.Run(fmt.Sprintf("%dx%d", s[0], s[1]), func(t *testing.T) {
			n, v := s[0], s[1]
			a := newArena(t, c, spec{n, v, false}, spec{1, n, false}, spec{1, n, false}, // z, y, the coefficients
				spec{1, n, true}, spec{n, v, true}, spec{1, n, true}, spec{n, v, true}, spec{1, n, true}) // ℓ, dz, ℓ alone, z then dz, ℓ in place
			m := a.mats
			r := tensor.NewRNG(14)
			for i := range n {
				sigma := 30 * r.Float64()
				for j := range v {
					a.f(0)[i*v+j] = float32(sigma * r.Normal())
				}
			}
			copy(a.f(6), a.f(0))
			ys, w := make([]int, n), make([]float32, n)
			var total float64
			for i := range n {
				ys[i] = r.IntN(v)
				a.u(1)[i] = uint32(ys[i])
				w[i] = float32(2 * r.Float64())
				if i == 2 {
					w[i] = 0
				}
				total += float64(w[i])
			}
			for i := range n {
				a.f(2)[i] = float32(float64(w[i]) / total)
			}
			var wantDZ *tensor.Tensor
			var wantLoss []float64
			if n > 0 {
				z := tensorOf(a.f(0), n, v)
				wantDZ = tensor.New(n, v)
				nn.SoftmaxCrossEntropy(z, ys, w, wantDZ)
				var ce nn.CrossEntropy
				wantLoss = ce.AppendLosses(nil, z, ys)
			}
			a.run(t, c, func(b *Batch) {
				c.CrossEntropyGrad(b, m[3], m[4], m[0], m[1], m[2])
				c.CrossEntropy(b, m[5], m[0], m[1])
				c.CrossEntropyGrad(b, m[7], m[6], m[6], m[1], m[2])
			})
			var wl, wdz worst
			for i := range n {
				cf := float64(w[i]) / total
				loss, dz := crossEntropyE(a.f(0)[i*v:(i+1)*v], ys[i], ev{cf, math.Abs(float64(a.f(2)[i]) - cf)})
				if !wl.within(a.f(3)[i], wantLoss[i], loss) {
					t.Errorf("row %d: ℓ = %g, want %g within %g", i, a.f(3)[i], wantLoss[i], loss.e)
				}
				for j := range v {
					if k := i*v + j; !wdz.within(a.f(4)[k], float64(wantDZ.Data[k]), dz[j]) {
						t.Errorf("row %d: dz[%d] = %g, want %g within %g", i, j, a.f(4)[k], wantDZ.Data[k], dz[j].e)
					}
				}
			}
			sameFloats(t, "ℓ alone", a.f(5), a.f(3))
			sameFloats(t, "ℓ with dz in z's place", a.f(7), a.f(3))
			sameFloats(t, "dz in z's place", a.f(6), a.f(4))
			t.Logf("the largest error against its bound: ℓ %v, dz %v", wl, wdz)
		})
	}
}

// TestCrossEntropyGradCheck: CrossEntropyGrad's dz is the gradient of
// Σ c_k·ℓ_k, the losses of CrossEntropy weighed by the coefficients, by
// testutil.GradCheck on the GPU (GradStep32, GradTol32).
func TestCrossEntropyGradCheck(t *testing.T) {
	c := testContext(t)
	const n, v = 4, 7
	a := newArena(t, c, spec{n, v, false}, spec{1, n, false}, spec{1, n, false}, spec{1, n, true}, spec{n, v, true})
	m := a.mats
	r := tensor.NewRNG(15)
	a.normal(0, r, 2)
	for i := range n {
		a.u(1)[i] = uint32(r.IntN(v))
		a.f(2)[i] = float32(r.Float64())
	}
	b := begin(c, a.mem)
	c.CrossEntropyGrad(b, m[3], m[4], m[0], m[1], m[2])
	finish(t, b, a.mem)
	err := gradCheck(t, c, a, func(b *Batch) { c.CrossEntropy(b, m[3], m[0], m[1]) }, nil,
		a.f(3), a.f(2), a.f(0), a.f(4), testutil.GradStep32)
	t.Logf("the logits: error %.3g", err)
	if !(err <= testutil.GradTol32) {
		t.Errorf("CrossEntropyGrad against CrossEntropy: error %g, want %g at most", err, testutil.GradTol32)
	}
}
