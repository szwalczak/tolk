package gpu

import (
	"fmt"
)

// The ops of one entry at a time (step 5), each a thread an entry of its
// output, and those of step 7 of tasks/11-modern.md: SwiGLU, a thread an
// entry of its y, and RoPE's turn, a thread a pair. Every operand is a
// dense matrix (check.go), and each method panics as dense, apart and indices
// say, before anything is recorded (D2).

// Add records z = x + y, entry by entry: the residual adds of a block,
// forward (U = X + a) and backward (dX = dU + the branch's). Each entry is
// one float32 addition, as in tensor.AddInto, so z has the CPU's bits (D6)
// where no subnormal arises, which the M3 flushes to zero (gpu.go), and on a
// card everywhere.
// x, y and z have one shape; z may be x or y itself, and shares no other
// float32 with them. Nothing is recorded for no entry.
func (c *Context) Add(b *Batch, z, x, y Mat) {
	dense("x", x, z.Rows, z.Cols)
	dense("y", y, z.Rows, z.Cols)
	dense("z", z, z.Rows, z.Cols)
	n := z.Rows * z.Cols
	if n == 0 {
		return
	}
	apartOrSame("z", z, "x", x)
	apartOrSame("z", z, "y", y)
	g, t := line(n)
	b.dispatch(c.add, g, t, arg(x), arg(y), arg(z), constants(uint32(n)))
}

// biasParams is the struct BiasParams of ops.metal and ops.cu.
type biasParams struct{ N, Cols uint32 }

// AddBias records y ← y + 1·biasᵀ: bias (1×cols) added to every row of y
// (rows×cols), in place, as nn.Linear's Forward adds it after X·W, one
// float32 addition an entry: so MatMul and AddBias give nn.Linear's Y to the
// bit, where no subnormal arises. bias shares no float32 with y.
func (c *Context) AddBias(b *Batch, y, bias Mat) {
	dense("y", y, y.Rows, y.Cols)
	dense("bias", bias, 1, y.Cols)
	n := y.Rows * y.Cols
	if n == 0 {
		return
	}
	apart("y", y, "bias", bias)
	g, t := line(n)
	b.dispatch(c.addBias, g, t, arg(y), arg(bias), constants(biasParams{uint32(n), uint32(y.Cols)}))
}

// GELU records y = g(x), entry by entry, GPT-2's activation in its tanh form
// (nn.GELU):
//
//	g(x) = ½·x·(1 + t),   t = tanh(u),   u = s·(x + k·x³),   s = √(2/π),   k = 0.044715
//
// computed in float32 as gelu_u and gelu say, with s and k rounded to
// float32 once. nn.GELU computes in float64 and rounds once, so the two
// differ by roundings: each entry lies within derivation 10's bound of
// nn.GELU's, which carries tanh's error, measured in ulp (TestMath), and one
// rounding an operation through those operations. y may be x itself.
func (c *Context) GELU(b *Batch, y, x Mat) {
	dense("x", x, y.Rows, y.Cols)
	dense("y", y, y.Rows, y.Cols)
	n := y.Rows * y.Cols
	if n == 0 {
		return
	}
	apartOrSame("y", y, "x", x)
	g, t := line(n)
	b.dispatch(c.gelu, g, t, arg(x), arg(y), constants(uint32(n)))
}

// GELUBackward records dx = dy ⊙ g′(x) for GELU's input x, entry by entry
// (nn.GELU's Backward):
//
//	g′(x) = ½·(1 + t) + ½·x·(1 − t)·(1 + t)·s·(1 + 3k·x²)
//
// in float32, within derivation 10's bound of nn.GELU's, as GELU is.
// (1 − t)·(1 + t) is the CPU's 1 − t², whose factors keep their bits where
// t nears ±1. dx may be dy or x itself.
func (c *Context) GELUBackward(b *Batch, dx, dy, x Mat) {
	dense("dy", dy, dx.Rows, dx.Cols)
	dense("x", x, dx.Rows, dx.Cols)
	dense("dx", dx, dx.Rows, dx.Cols)
	n := dx.Rows * dx.Cols
	if n == 0 {
		return
	}
	apartOrSame("dx", dx, "dy", dy)
	apartOrSame("dx", dx, "x", x)
	g, t := line(n)
	b.dispatch(c.geluBackward, g, t, arg(dy), arg(x), arg(dx), constants(uint32(n)))
}

// embedParams is the struct EmbedParams of ops.metal and ops.cu.
type embedParams struct{ N, D, T uint32 }

// Embed records the first line of a pass, E = C[x] + P (gpt.Model's embed):
//
//	e[r][j] = tok[ids[r]][j] + pos[r mod t][j]
//
// for the n ids of windows of t (1×n, uint32s), each a row of tok (V×d), at
// the positions 0 … t−1 of its window, rows of pos (T×d). One float32
// addition an entry, as in tensor.AddInto of the two lookups, so e (n×d) has
// the CPU's bits where no subnormal arises. e shares no float32 with the
// others.
//
// It panics, beside the checks of dense and apart, unless 1 ≤ t ≤ T, n is a
// whole number of windows, and every id is below V: an id past the table
// would read past it (indices).
func (c *Context) Embed(b *Batch, e, ids, tok, pos Mat, t int) {
	n, d := e.Rows, e.Cols
	dense("e", e, n, d)
	dense("tok", tok, tok.Rows, d)
	dense("pos", pos, pos.Rows, d)
	if t < 1 || t > pos.Rows || n%t != 0 {
		panic(fmt.Sprintf("gpu: Embed of %d rows in windows of t = %d, want 1 ≤ t ≤ %d and whole windows", n, t, pos.Rows))
	}
	indices(b, "ids", ids, n, tok.Rows)
	if n*d == 0 {
		return
	}
	apartAll([]named{{"e", e}}, []named{{"ids", ids}, {"tok", tok}, {"pos", pos}})
	g, th := line(n * d)
	b.dispatch(c.embed, g, th, arg(ids), arg(tok), arg(pos), arg(e), constants(embedParams{uint32(n), uint32(d), uint32(t)}))
}

// gatherParams is the struct GatherParams of ops.metal and ops.cu.
type gatherParams struct{ N, D uint32 }

// Gather records dst[k] = src[rows[k]], a copy of the chosen rows of src
// (any×d) into dst (n×d), in the order of rows (1×n, uint32s), which may
// repeat: the rows that LogitsAt sends through the head (gpt.Model's pick).
// A copy of the bits keeps them, subnormals and NaNs included. dst shares no
// float32 with the others, and a row past src panics (indices).
func (c *Context) Gather(b *Batch, dst, src, rows Mat) {
	n, d := dst.Rows, dst.Cols
	dense("dst", dst, n, d)
	dense("src", src, src.Rows, d)
	indices(b, "rows", rows, n, src.Rows)
	if n*d == 0 {
		return
	}
	apart("dst", dst, "src", src)
	apart("dst", dst, "rows", rows)
	g, t := line(n * d)
	b.dispatch(c.gather, g, t, arg(src), arg(rows), arg(dst), constants(gatherParams{uint32(n), uint32(d)}))
}

// swigluParams is the struct SwiGLUParams of ops.metal and ops.cu.
type swigluParams struct{ N, H uint32 }

// SwiGLU records nn.SwiGLU's Forward (step 7 of tasks/11-modern.md): each
// row of x (n×2h) is a gate a and a value b side by side, [a | b], as Fc₁
// writes them, and the row of y (n×h) is
//
//	y = SiLU(a)·b = (a·σ(a))·b,   σ(a) = 1/(1 + e^(−a))
//
// in float32, with σ a quotient of e = exp(−|a|) (sigmoids in ops.metal).
// nn.SwiGLU computes in float64 and rounds once, so each entry lies within
// derivation 10 of tasks/11-modern.md's bound of it, which carries exp's
// error, measured in ulp (TestMath). a = +∞ gives +∞·b and a = −∞ NaN, as on
// the CPU. y shares no float32 with x: SwiGLU halves each row, so it cannot
// work in place.
func (c *Context) SwiGLU(b *Batch, y, x Mat) {
	n, h := y.Rows, y.Cols
	dense("x", x, n, 2*h)
	dense("y", y, n, h)
	if n*h == 0 {
		return
	}
	apart("y", y, "x", x)
	g, t := line(n * h)
	b.dispatch(c.swiglu, g, t, arg(x), arg(y), constants(swigluParams{uint32(n * h), uint32(h)}))
}

// SwiGLUBackward records nn.SwiGLU's Backward: for dy (n×h), the gradient
// of SwiGLU's y, dx (n×2h) is the gradients of the gate and of the value
// side by side, as in x:
//
//	dA = (dy·b)·SiLU′(a),   SiLU′(a) = σ·(1 + a·(1 − σ)),   dB = dy·(a·σ)
//
// in float32, with σ and 1 − σ each a quotient (sigmoids), within derivation
// 10 of tasks/11-modern.md's bound of nn.SwiGLU's. dx may be x itself, which
// a pass of training no longer needs; it shares no float32 with dy.
func (c *Context) SwiGLUBackward(b *Batch, dx, dy, x Mat) {
	n, h := dy.Rows, dy.Cols
	dense("dy", dy, n, h)
	dense("x", x, n, 2*h)
	dense("dx", dx, n, 2*h)
	if n*h == 0 {
		return
	}
	apart("dx", dx, "dy", dy)
	apartOrSame("dx", dx, "x", x)
	g, t := line(n * h)
	b.dispatch(c.swigluBackward, g, t, arg(dy), arg(x), arg(dx), constants(swigluParams{uint32(n * h), uint32(h)}))
}

// rotaryParams is the struct RotaryParams of ops.metal and ops.cu.
type rotaryParams struct {
	N, W, Cols, Head, T uint32
	Sign                float32
}

// Rotary records nn.Rotary's Forward from position 0 (step 7 of
// tasks/11-modern.md): in place, the first cols columns of every row of z
// (n×w), cut into vectors of d_h = 2·cos.Cols, each pair i of a vector
// turned by the angle p·θᵢ of the row's position p = k mod t in its window
// of t rows:
//
//	x′₂ᵢ = x₂ᵢ·cos − x₂ᵢ₊₁·sin,   x′₂ᵢ₊₁ = x₂ᵢ·sin + x₂ᵢ₊₁·cos
//
// by fused multiply-adds, from the table cos and sin (T×d_h/2 each), at
// p·d_h/2 + i: nn.Rotary.Table's float64, rounded once to float32 (D7 there).
// nn.Rotary computes each pair in float64 from its float64 table and rounds
// once, so each entry lies within derivation 10's bound of it, and position
// 0, where cos is 1 and sin 0, gives back every normal number to the bit. A
// model's attention turns the Q and K columns of Proj's output, the first
// d + G·d_h of its d + 2·G·d_h, 2d of 3d in GPT-2's layout. The GPU has no
// cache to extend, so its windows start at position 0.
//
// It panics, beside the checks of dense and apart, unless cols is a multiple
// of d_h from d_h to w, 1 ≤ t ≤ T, and n is a whole number of windows of t.
func (c *Context) Rotary(b *Batch, z Mat, cols, t int, cos, sin Mat) {
	c.turn(b, "Rotary", z, cols, t, cos, sin, 1)
}

// RotaryBackward records nn.Rotary's Backward from position 0: dz turned in
// place as Rotary turns z, by the opposite angles, the gradient of what
// Rotary read given that of what it wrote (dX = R_(−p)·dX′). The sign of
// every sin flips, which is exact, so each entry lies within Rotary's bound
// of nn.Rotary's Backward. Panics as Rotary does.
func (c *Context) RotaryBackward(b *Batch, dz Mat, cols, t int, cos, sin Mat) {
	c.turn(b, "RotaryBackward", dz, cols, t, cos, sin, -1)
}

// turn is Rotary at sign = 1 and RotaryBackward at sign = −1, the sign of
// every sin; pass names the method in a panic.
func (c *Context) turn(b *Batch, pass string, z Mat, cols, t int, cos, sin Mat, sign float32) {
	n, w, half := z.Rows, z.Cols, cos.Cols
	dense("z", z, n, w)
	dense("cos", cos, cos.Rows, half)
	dense("sin", sin, cos.Rows, half)
	if dh := 2 * half; dh < 2 || cols < dh || cols%dh != 0 || cols > w {
		panic(fmt.Sprintf("gpu: %s of cols = %d of %d, want a multiple of d_h = %d up to %d", pass, cols, w, dh, w))
	}
	if t < 1 || t > cos.Rows || n%t != 0 {
		panic(fmt.Sprintf("gpu: %s of %d rows in windows of t = %d, want 1 ≤ t ≤ %d and whole windows", pass, n, t, cos.Rows))
	}
	if n == 0 {
		return
	}
	apart("z", z, "cos", cos)
	apart("z", z, "sin", sin)
	pairs := n * cols / 2
	g, th := line(pairs)
	b.dispatch(c.rotary, g, th, arg(z), arg(cos), arg(sin),
		constants(rotaryParams{uint32(pairs), uint32(w), uint32(cols), uint32(half), uint32(t), sign}))
}
