package gpu

import (
	"fmt"

	"tolk/internal/nn"
)

// The ops of one row at a time (step 5), and RMSNorm (step 7 of
// tasks/11-modern.md): a SIMD group or a warp a row, rowsPerGroup rows a
// threadgroup (rows.metal, rows.cu). The CPU computes each row in float64 and
// rounds once; the kernels compute in float32, so these keep a bound, not the
// bits: derivation 10's, which carries one rounding an operation of the
// kernel, the sums' γ of derivation 5, in any order of the lanes, and the
// errors of exp, log, rsqrt and division in ulp, which TestMath holds the
// device to (derivation 8 of tasks/12b-cuda.md). A row's bits depend on that
// row alone and on its length, never on the other rows (D6).

// rowsPerGroup is the rows of a threadgroup, a SIMD group or a warp of 32
// each, which the kernels count from their threadgroup.
const rowsPerGroup = group / 32

// rowGrid is the grid of a row kernel over n rows.
func rowGrid(n int) (groups, threads [3]int) {
	return [3]int{ceilDiv(n, rowsPerGroup), 1, 1}, [3]int{32 * rowsPerGroup, 1, 1}
}

// normParams is the struct NormParams of rows.metal and rows.cu.
type normParams struct {
	N, D uint32
	Eps  float32
}

// LayerNorm records nn.LayerNorm's Forward, each row of x (n×d) normalized
// and scaled by gamma and beta (1×d each), in float32:
//
//	μ = Σ_j x_j / d,   σ² = Σ_j (x_j − μ)² / d,   r = 1/√(σ² + ε)
//	x̂_j = (x_j − μ)·r,   y_j = γ_j·x̂_j + β_j
//
// with ε = nn.NormEps rounded to float32. It writes y and xhat (n×d each),
// and r (1×n), which LayerNormBackward reads. Each entry lies within
// derivation 10's bound of nn.LayerNorm's, which computes in float64 and
// rounds once. y, xhat and r share no float32 with each other or with the
// inputs.
func (c *Context) LayerNorm(b *Batch, y, xhat, r, x, gamma, beta Mat) {
	if checkNorm(y, xhat, r, x, named{"gamma", gamma}, named{"beta", beta}) {
		g, t := rowGrid(x.Rows)
		b.dispatch(c.layerNorm, g, t, arg(x), arg(gamma), arg(beta), arg(y), arg(xhat), arg(r), normArgs(x))
	}
}

// RMSNorm records nn.RMSNorm's Forward (step 7 of tasks/11-modern.md), each
// row of x (n×d) scaled to a unit root mean square and by gamma (1×d), in
// float32: LayerNorm without the mean and without β,
//
//	ms = Σ_j x_j² / d,   r = 1/√(ms + ε),   x̂_j = x_j·r,   y_j = γ_j·x̂_j
//
// It writes y, xhat and r as LayerNorm does, for RMSNormBackward. Each entry
// lies within derivation 10 of tasks/11-modern.md's bound of nn.RMSNorm's,
// which computes in float64 and rounds once, while Σ x² stays below float32's
// largest number. y, xhat and r share no float32 with each other or with the
// inputs.
func (c *Context) RMSNorm(b *Batch, y, xhat, r, x, gamma Mat) {
	if checkNorm(y, xhat, r, x, named{"gamma", gamma}) {
		g, t := rowGrid(x.Rows)
		b.dispatch(c.rmsNorm, g, t, arg(x), arg(gamma), arg(y), arg(xhat), arg(r), normArgs(x))
	}
}

// checkNorm checks the operands of a norm's forward pass, x (n×d), its
// parameters ps (1×d each), y and xhat (n×d) and r (1×n), each dense, and
// y, xhat and r apart from each other and from the inputs; and reports
// whether there is an entry to compute.
func checkNorm(y, xhat, r, x Mat, ps ...named) bool {
	n, d := x.Rows, x.Cols
	dense("x", x, n, d)
	for _, p := range ps {
		dense(p.name, p.m, 1, d)
	}
	dense("y", y, n, d)
	dense("xhat", xhat, n, d)
	dense("r", r, 1, n)
	if n*d == 0 {
		return false
	}
	apartAll([]named{{"y", y}, {"xhat", xhat}, {"r", r}}, append([]named{{"x", x}}, ps...))
	return true
}

// normArgs is a norm kernel's NormParams for rows like those of x.
func normArgs(x Mat) argument {
	return constants(normParams{uint32(x.Rows), uint32(x.Cols), nn.NormEps})
}

// LayerNormBackward records nn.LayerNorm's Backward for dy (n×d), from the
// xhat and r that LayerNorm wrote and gamma:
//
//	dx̂_j = dy_j·γ_j,   dx_j = r·(dx̂_j − mean(dx̂) − x̂_j·mean(dx̂ ⊙ x̂))
//	dγ += Σ_rows dy ⊙ x̂,   dβ += Σ_rows dy
//
// dx (n×d) lies within derivation 10's bound of nn.LayerNorm's on the same
// x̂ and r. dgamma and dbeta (1×d each) gain ColDots and ColSums, the CPU's
// bits on the same dy and x̂, in one dispatch (SumColumns). dx shares no
// float32 with the others, nor do dgamma and dbeta.
func (c *Context) LayerNormBackward(b *Batch, dx, dgamma, dbeta, dy, xhat, r, gamma Mat) {
	checkNormDx(dx, dy, xhat, r, gamma)
	dense("dgamma", dgamma, 1, dy.Cols)
	dense("dbeta", dbeta, 1, dy.Cols)
	apartAll([]named{{"dgamma", dgamma}, {"dbeta", dbeta}},
		[]named{{"dx", dx}, {"dy", dy}, {"xhat", xhat}, {"r", r}, {"gamma", gamma}})
	c.SumColumns(b, Sum{Dst: dgamma, X: dy, Y: xhat}, Sum{Dst: dbeta, X: dy})
	c.normDx(b, c.layerNormBackward, dx, dy, xhat, r, gamma)
}

// RMSNormBackward records nn.RMSNorm's Backward for dy (n×d), from the xhat
// and r that RMSNorm wrote and gamma: LayerNormBackward without the mean of
// dx̂, and without dβ,
//
//	dx̂_j = dy_j·γ_j,   dx_j = r·(dx̂_j − x̂_j·mean(dx̂ ⊙ x̂)),   dγ += Σ_rows dy ⊙ x̂
//
// dx (n×d) lies within derivation 10 of tasks/11-modern.md's bound of
// nn.RMSNorm's on the same x̂ and r, and dgamma (1×d) gains ColDots, the
// CPU's bits. dx shares no float32 with the others, nor does dgamma.
func (c *Context) RMSNormBackward(b *Batch, dx, dgamma, dy, xhat, r, gamma Mat) {
	checkNormDx(dx, dy, xhat, r, gamma)
	dense("dgamma", dgamma, 1, dy.Cols)
	apartAll([]named{{"dgamma", dgamma}}, []named{{"dx", dx}, {"dy", dy}, {"xhat", xhat}, {"r", r}, {"gamma", gamma}})
	c.ColDots(b, dgamma, dy, xhat)
	c.normDx(b, c.rmsNormBackward, dx, dy, xhat, r, gamma)
}

// checkNormDx checks the operands of a norm's dx: dy, xhat and dx n×d, r 1×n
// and gamma 1×d, dense, and dx apart from the others.
func checkNormDx(dx, dy, xhat, r, gamma Mat) {
	n, d := dy.Rows, dy.Cols
	dense("dy", dy, n, d)
	dense("xhat", xhat, n, d)
	dense("r", r, 1, n)
	dense("gamma", gamma, 1, d)
	dense("dx", dx, n, d)
	apartAll([]named{{"dx", dx}}, []named{{"dy", dy}, {"xhat", xhat}, {"r", r}, {"gamma", gamma}})
}

// normDx records the kernel p of a norm's dx on operands that checkNormDx
// has passed. Nothing is recorded for no entry.
func (c *Context) normDx(b *Batch, p pipeline, dx, dy, xhat, r, gamma Mat) {
	if dy.Rows*dy.Cols == 0 {
		return
	}
	g, t := rowGrid(dy.Rows)
	b.dispatch(p, g, t, arg(dy), arg(xhat), arg(r), arg(gamma), arg(dx), normArgs(dy))
}

// softmaxParams is the struct SoftmaxParams of rows.metal and rows.cu.
type softmaxParams struct{ N, T uint32 }

// Softmax records the masked softmax of attention (D11) over s (n×t), in
// place: row k holds the scores of the position i = k mod t of its window,
// as the t×t scores of each (window, head) lie one after another, and
// becomes
//
//	p_j = exp(s_j − m) / Σ_{l≤i} exp(s_l − m),   m = max_{l≤i} s_l,   for j ≤ i
//	p_j = +0,                                                         for j > i
//
// as nn.Attention's causal softmax gives it, in float64 rounded once; each
// p_j lies within derivation 10's bound of it. A row reads no score after
// its position, so its bits do not change when they do, nor with t
// (causality, derivation 5).
func (c *Context) Softmax(b *Batch, s Mat) {
	dense("s", s, s.Rows, s.Cols)
	if s.Rows*s.Cols == 0 {
		return
	}
	g, t := rowGrid(s.Rows)
	b.dispatch(c.softmax, g, t, arg(s), constants(softmaxParams{uint32(s.Rows), uint32(s.Cols)}))
}

// SoftmaxBackward records the backward of Softmax: da (n×t), the gradient
// of the weights p (n×t) that Softmax wrote, becomes dS in its place (D11),
// as nn.Attention's causal softmax gives it, in float64 rounded once (row k
// at i = k mod t):
//
//	dS_j = p_j·(dA_j − Σ_{l≤i} p_l·dA_l),   j ≤ i
//	dS_j = +0,                              j > i
//
// Each entry lies within derivation 10's bound of it. Entries of da after
// the position are not read. p shares no float32 with da.
func (c *Context) SoftmaxBackward(b *Batch, da, p Mat) {
	dense("da", da, da.Rows, da.Cols)
	dense("p", p, da.Rows, da.Cols)
	if da.Rows*da.Cols == 0 {
		return
	}
	apart("da", da, "p", p)
	g, t := rowGrid(da.Rows)
	b.dispatch(c.softmaxBackward, g, t, arg(da), arg(p), constants(softmaxParams{uint32(da.Rows), uint32(da.Cols)}))
}

// entropyParams is the struct EntropyParams of rows.metal and rows.cu.
type entropyParams struct{ N, V, Grad uint32 }

// CrossEntropy records the loss of each row of the logits z (n×v), whose
// target is in y (1×n, uint32s), into loss (1×n):
//
//	ℓ_k = LSE(z_k) − z_k,y_k = (m − z_k,y_k) + log Σ_j exp(z_kj − m),   m = max_j z_kj
//
// as nn.CrossEntropy's AppendLosses gives it, in float64; each ℓ_k lies
// within derivation 10's bound of it. A loss reads its own row alone.
// loss shares no float32 with z or y, and a target past v panics (indices).
func (c *Context) CrossEntropy(b *Batch, loss, z, y Mat) {
	c.crossEntropy(b, loss, Mat{}, z, y, Mat{}, false)
}

// CrossEntropyGrad is CrossEntropy, and also records into dz (n×v) the
// gradient of Σ_k c_k·ℓ_k, with c_k the coefficient of row k in coef (1×n):
//
//	dz_kj = c_k·(p_kj − [j = y_k]),   p_kj = exp(z_kj − m) / Σ_l exp(z_kl − m)
//
// With c_k = w_k/W this is the gradient that nn.SoftmaxCrossEntropy writes
// for the weights w, W = Σ w, rounded once from float64; each entry lies
// within derivation 10's bound of it, with c_k rounded to float32. The
// mean loss L = Σ_k c_k·ℓ_k is the caller's to sum, in float64, from loss.
// dz may be z itself, which a pass of training no longer needs, and shares
// no float32 with the others.
func (c *Context) CrossEntropyGrad(b *Batch, loss, dz, z, y, coef Mat) {
	c.crossEntropy(b, loss, dz, z, y, coef, true)
}

// crossEntropy is CrossEntropy, with the gradient if grad. Without it, z
// takes dz's place and loss coef's, which the kernel then neither reads nor
// writes.
func (c *Context) crossEntropy(b *Batch, loss, dz, z, y, coef Mat, grad bool) {
	n, v := z.Rows, z.Cols
	dense("z", z, n, v)
	dense("loss", loss, 1, n)
	if grad {
		dense("dz", dz, n, v)
		dense("coef", coef, 1, n)
	} else {
		dz, coef = z, loss
	}
	if n > 0 && v == 0 {
		panic(fmt.Sprintf("gpu: CrossEntropy of %d rows of no logits: a target needs one", n))
	}
	indices(b, "y", y, n, v)
	if n == 0 {
		return
	}
	apartAll([]named{{"loss", loss}}, []named{{"z", z}, {"y", y}})
	if grad {
		apartAll([]named{{"loss", loss}, {"dz", dz}}, []named{{"y", y}, {"coef", coef}})
		apartOrSame("dz", dz, "z", z)
	}
	g, t := rowGrid(n)
	b.dispatch(c.ce, g, t, arg(z), arg(y), arg(coef), arg(loss), arg(dz),
		constants(entropyParams{uint32(n), uint32(v), flag(grad)}))
}
