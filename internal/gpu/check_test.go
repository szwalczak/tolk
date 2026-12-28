package gpu

import (
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// arena is a test's buffer for step 5's kernels: dense matrices one after
// another, each after a guard of canaries, with canaries after the last too
// (D13). A matrix marked out is one that the kernels write; every other
// float32 of the buffer must keep its bits.
type arena struct {
	mem  *testBuffer
	mats []Mat
	out  []bool
}

// spec is a matrix of an arena: rows×cols, and whether a kernel writes it.
type spec struct {
	rows, cols int
	out        bool
}

// newArena lays out the matrices of specs in one buffer, every float32 a
// canary until the test fills them; t's cleanup releases it.
func newArena(t testing.TB, c *Context, specs ...spec) *arena {
	a := &arena{}
	end := 0
	for _, s := range specs {
		end += guard
		a.mats = append(a.mats, Mat{Off: end, Rows: s.rows, Cols: s.cols, LD: s.cols, N1: 1, N2: 1})
		a.out = append(a.out, s.out)
		end += s.rows * s.cols
	}
	a.mem = newTestBuffer(t, c, end+guard)
	for i := range a.mats {
		a.mats[i].Buf = a.mem.buf
	}
	for i := range a.mem.u {
		a.mem.u[i] = canary
	}
	return a
}

// f is the host's float32s of matrix i.
func (a *arena) f(i int) []float32 {
	m := a.mats[i]
	return a.mem.host[m.Off : m.Off+m.Rows*m.Cols]
}

// u is the uint32s of matrix i, over the same memory as f.
func (a *arena) u(i int) []uint32 {
	m := a.mats[i]
	return a.mem.u[m.Off : m.Off+m.Rows*m.Cols]
}

// normal fills matrix i with N(0, σ²) from r.
func (a *arena) normal(i int, r *tensor.RNG, sigma float64) {
	for k := range a.f(i) {
		a.f(i)[k] = float32(sigma * r.Normal())
	}
}

// run records by rec into one batch and runs it, twice from the same
// inputs, and checks (D6, D13):
//   - the two runs give the same bits;
//   - every float32 outside the matrices marked out keeps its bits: the
//     inputs, the guards and the gaps.
//
// The buffer holds the results of the second run after it, on both sides.
func (a *arena) run(t testing.TB, c *Context, rec func(b *Batch)) {
	t.Helper()
	u := a.mem.u
	before := slices.Clone(u)
	once := func() {
		b := begin(c, a.mem)
		rec(b)
		finish(t, b, a.mem)
	}
	once()
	first := slices.Clone(u)
	copy(u, before)
	once()
	for i := range u {
		if u[i] != first[i] {
			t.Errorf("two runs differ at float32 %d of %d: %#x, then %#x", i, len(u), first[i], u[i])
			break
		}
	}
	written := make([]bool, len(u))
	for i, m := range a.mats {
		if a.out[i] {
			for k := range m.Rows * m.Cols {
				written[m.Off+k] = true
			}
		}
	}
	for i := range u {
		if !written[i] && u[i] != before[i] {
			t.Errorf("float32 %d of %d, which no kernel writes, was %#x and is %#x", i, len(u), before[i], u[i])
			break
		}
	}
}

// TestChecks: each rule of check.go panics, in the methods of steps 5 and 7,
// and of step 7 of tasks/11-modern.md, before anything is recorded (D2), and
// the operands at the edges of the rules pass: in place where a kernel may
// work in place, and with no entry, where nothing is recorded. The matrices
// lie in one buffer of 100 float32s, and another where a rule needs two. The
// batch uploads the indices before the first dispatch: ids, an order in the
// way of what it orders, and orders right and wrong. Indices that it did not
// upload, or not to their end, panic too, whatever the device holds there.
func TestChecks(t *testing.T) {
	c := testContext(t)
	buf, other := newTestBuffer(t, c, 100).buf, newTestBuffer(t, c, 100).buf
	ids, inTheWay := Dense(buf, 90, 1, 4), Dense(buf, 4, 1, 4)
	order := func(k int) Mat { return Dense(other, 40+4*k, 1, 4) }
	b := c.Begin()
	b.UploadIDs(ids, []uint32{0, 1, 2, 3})
	b.UploadIDs(inTheWay, []uint32{0, 1, 0, 1})
	for k, o := range [][]uint32{{0, 1, 1, 0}, {0, 2, 0, 1}, {0, 1, 0, 2}, {1, 0, 0, 1}} {
		b.UploadIDs(order(k), o)
	}
	// normBack records LayerNormBackward with dx and dγ, the others apart.
	normBack := func(dx, dgamma Mat) {
		c.LayerNormBackward(b, dx, dgamma, Dense(buf, 13, 1, 3), Dense(buf, 30, 2, 3), Dense(buf, 40, 2, 3),
			Dense(buf, 50, 1, 2), Dense(buf, 60, 1, 3))
	}
	for _, tt := range []struct {
		name, prefix string
		f            func()
	}{
		{"a batch of matrices", "gpu: x is not one dense matrix",
			func() {
				c.Add(b, Dense(buf, 0, 2, 3), Mat{Buf: buf, Off: 6, Rows: 2, Cols: 3, LD: 3, N1: 2, N2: 1, S1: 6}, Dense(buf, 20, 2, 3))
			}},
		{"a batch of matrices by the second index", "gpu: y is not one dense matrix",
			func() {
				c.Add(b, Dense(buf, 0, 2, 3), Dense(buf, 6, 2, 3), Mat{Buf: buf, Off: 20, Rows: 2, Cols: 3, LD: 3, N1: 1, N2: 2, S2: 6})
			}},
		{"rows wider than their entries", "gpu: y is not one dense matrix",
			func() {
				c.Add(b, Dense(buf, 0, 2, 3), Dense(buf, 6, 2, 3), Mat{Buf: buf, Off: 20, Rows: 2, Cols: 3, LD: 4, N1: 1, N2: 1})
			}},
		{"shapes that differ", "gpu: y is 3×2, want 2×3",
			func() { c.Add(b, Dense(buf, 0, 2, 3), Dense(buf, 6, 2, 3), Dense(buf, 20, 3, 2)) }},
		{"a matrix past its buffer", "gpu: x lies past its buffer",
			func() { c.Add(b, Dense(buf, 0, 2, 3), Dense(buf, 95, 2, 3), Dense(buf, 20, 2, 3)) }},
		{"z over x's last float32", "gpu: z shares float32s with x",
			func() { c.Add(b, Dense(buf, 5, 2, 3), Dense(buf, 0, 2, 3), Dense(buf, 20, 2, 3)) }},
		{"z over y's first float32", "gpu: z shares float32s with y",
			func() { c.Add(b, Dense(buf, 15, 2, 3), Dense(buf, 0, 2, 3), Dense(buf, 20, 2, 3)) }},
		{"y over x, not x", "gpu: y shares float32s with x",
			func() { c.GELU(b, Dense(buf, 1, 2, 3), Dense(buf, 0, 2, 3)) }},
		{"dx over x, not x", "gpu: dx shares float32s with x",
			func() { c.GELUBackward(b, Dense(buf, 1, 2, 3), Dense(buf, 20, 2, 3), Dense(buf, 0, 2, 3)) }},
		{"a bias of another width", "gpu: bias is 1×2, want 1×3",
			func() { c.AddBias(b, Dense(buf, 0, 2, 3), Dense(buf, 6, 1, 2)) }},
		{"a bias inside y", "gpu: y shares float32s with bias",
			func() { c.AddBias(b, Dense(buf, 0, 2, 3), Dense(buf, 3, 1, 3)) }},
		{"an id past the table", "gpu: ids holds 3 at 3, want below 3",
			func() { c.Embed(b, Dense(buf, 0, 4, 2), ids, Dense(buf, 10, 3, 2), Dense(buf, 20, 4, 2), 2) }},
		{"a window past the positions", "gpu: Embed of 4 rows in windows of t = 4, want 1 ≤ t ≤ 2",
			func() { c.Embed(b, Dense(buf, 0, 4, 2), ids, Dense(buf, 10, 4, 2), Dense(buf, 20, 2, 2), 4) }},
		{"a part of a window", "gpu: Embed of 4 rows in windows of t = 3",
			func() { c.Embed(b, Dense(buf, 0, 4, 2), ids, Dense(buf, 10, 4, 2), Dense(buf, 20, 4, 2), 3) }},
		{"E over P", "gpu: e shares float32s with pos",
			func() { c.Embed(b, Dense(buf, 0, 4, 2), ids, Dense(buf, 10, 4, 2), Dense(buf, 7, 2, 2), 2) }},
		{"a row past src", "gpu: rows holds 3 at 3, want below 3",
			func() { c.Gather(b, Dense(buf, 0, 4, 2), Dense(buf, 10, 3, 2), ids) }},
		{"dst over rows", "gpu: dst shares float32s with rows",
			func() { c.Gather(b, Dense(buf, 84, 4, 2), Dense(buf, 10, 4, 2), ids) }},
		{"keys out of order", "gpu: ScatterAdd: order's key 0 at 1 comes after 1",
			func() { c.ScatterAdd(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3), order(0)) }},
		{"the rows added into over order", "gpu: dst shares float32s with order",
			func() { c.ScatterAdd(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3), inTheWay) }},
		{"the sums over y", "gpu: dst shares float32s with y",
			func() { c.ColDots(b, Dense(buf, 22, 1, 3), Dense(buf, 0, 2, 3), Dense(buf, 20, 2, 3)) }},
		{"a row of order past src", "gpu: order's rows holds 2 at 1, want below 2",
			func() { c.ScatterAdd(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3), order(1)) }},
		{"a key of order past dst", "gpu: order's keys holds 2 at 1, want below 2",
			func() { c.ScatterAdd(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3), order(2)) }},
		{"rows not uploaded", "gpu: rows holds indices that the batch did not upload whole",
			func() { c.Gather(b, Dense(buf, 0, 4, 2), Dense(buf, 10, 4, 2), Dense(buf, 80, 1, 4)) }},
		{"rows past the end of their upload", "gpu: rows holds indices that the batch did not upload whole",
			func() { c.Gather(b, Dense(buf, 0, 4, 2), Dense(buf, 10, 4, 2), Dense(buf, 91, 1, 4)) }},
		{"an X in another buffer", "gpu: SumColumns: x in another buffer than the first sum's",
			func() {
				c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 3), X: Dense(buf, 10, 2, 3)},
					Sum{Dst: Dense(buf, 3, 1, 3), X: Dense(other, 10, 2, 3)})
			}},
		{"a Y in another buffer", "gpu: SumColumns: y in another buffer than the first sum's",
			func() {
				c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 3), X: Dense(buf, 10, 2, 3), Y: Dense(buf, 20, 2, 3)},
					Sum{Dst: Dense(buf, 3, 1, 3), X: Dense(buf, 10, 2, 3), Y: Dense(other, 20, 2, 3)})
			}},
		{"a Dst in another buffer", "gpu: SumColumns: dst in another buffer than the first sum's",
			func() {
				c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 3), X: Dense(buf, 10, 2, 3)},
					Sum{Dst: Dense(other, 0, 1, 3), X: Dense(buf, 10, 2, 3)})
			}},
		{"a Dst over another", "gpu: dst shares float32s with dst",
			func() {
				c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 3), X: Dense(buf, 10, 2, 3)},
					Sum{Dst: Dense(buf, 2, 1, 3), X: Dense(buf, 10, 2, 3)})
			}},
		{"a Dst over another sum's X", "gpu: dst shares float32s with x",
			func() {
				c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 3), X: Dense(buf, 10, 2, 3)},
					Sum{Dst: Dense(buf, 3, 1, 3), X: Dense(buf, 1, 2, 3)})
			}},
		{"a Y of another shape", "gpu: y is 2×2, want 2×3",
			func() {
				c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 3), X: Dense(buf, 10, 2, 3), Y: Dense(buf, 20, 2, 2)})
			}},
		{"a Dst of another width", "gpu: dst is 1×2, want 1×3",
			func() { c.SumColumns(b, Sum{Dst: Dense(buf, 0, 1, 2), X: Dense(buf, 10, 2, 3)}) }},
		{"x̂ over y", "gpu: y shares float32s with xhat",
			func() {
				c.LayerNorm(b, Dense(buf, 0, 2, 3), Dense(buf, 5, 2, 3), Dense(buf, 20, 1, 2),
					Dense(buf, 30, 2, 3), Dense(buf, 40, 1, 3), Dense(buf, 50, 1, 3))
			}},
		{"dγ over dβ", "gpu: dgamma shares float32s with dbeta",
			func() {
				c.LayerNormBackward(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 1, 3), Dense(buf, 12, 1, 3),
					Dense(buf, 30, 2, 3), Dense(buf, 40, 2, 3), Dense(buf, 50, 1, 2), Dense(buf, 60, 1, 3))
			}},
		{"dx over dy", "gpu: dx shares float32s with dy",
			func() { normBack(Dense(buf, 32, 2, 3), Dense(buf, 10, 1, 3)) }},
		{"dγ over γ", "gpu: dgamma shares float32s with gamma",
			func() { normBack(Dense(buf, 0, 2, 3), Dense(buf, 61, 1, 3)) }},
		{"dγ of another width", "gpu: dgamma is 1×2, want 1×3",
			func() { normBack(Dense(buf, 0, 2, 3), Dense(buf, 10, 1, 2)) }},
		{"r over x, RMSNorm", "gpu: r shares float32s with x",
			func() {
				c.RMSNorm(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3), Dense(buf, 30, 1, 2), Dense(buf, 30, 2, 3), Dense(buf, 40, 1, 3))
			}},
		{"γ of another width, RMSNorm", "gpu: gamma is 1×2, want 1×3",
			func() {
				c.RMSNorm(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3), Dense(buf, 20, 1, 2), Dense(buf, 30, 2, 3), Dense(buf, 40, 1, 2))
			}},
		{"dγ over dy, RMSNormBackward", "gpu: dgamma shares float32s with dy",
			func() {
				c.RMSNormBackward(b, Dense(buf, 0, 2, 3), Dense(buf, 31, 1, 3), Dense(buf, 30, 2, 3), Dense(buf, 40, 2, 3),
					Dense(buf, 50, 1, 2), Dense(buf, 60, 1, 3))
			}},
		{"dx over x̂, RMSNormBackward", "gpu: dx shares float32s with xhat",
			func() {
				c.RMSNormBackward(b, Dense(buf, 36, 2, 3), Dense(buf, 10, 1, 3), Dense(buf, 30, 2, 3), Dense(buf, 40, 2, 3),
					Dense(buf, 50, 1, 2), Dense(buf, 60, 1, 3))
			}},
		{"y over x, SwiGLU", "gpu: y shares float32s with x",
			func() { c.SwiGLU(b, Dense(buf, 5, 2, 3), Dense(buf, 0, 2, 6)) }},
		{"an x of the width of y, SwiGLU", "gpu: x is 2×3, want 2×6",
			func() { c.SwiGLU(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 2, 3)) }},
		{"dx over dy, SwiGLUBackward", "gpu: dx shares float32s with dy",
			func() { c.SwiGLUBackward(b, Dense(buf, 0, 2, 6), Dense(buf, 11, 2, 3), Dense(buf, 20, 2, 6)) }},
		{"dx over x, not x, SwiGLUBackward", "gpu: dx shares float32s with x",
			func() { c.SwiGLUBackward(b, Dense(buf, 0, 2, 6), Dense(buf, 40, 2, 3), Dense(buf, 1, 2, 6)) }},
		{"cols of no whole head, Rotary", "gpu: Rotary of cols = 6 of 12, want a multiple of d_h = 4 up to 12",
			func() { c.Rotary(b, Dense(buf, 0, 4, 12), 6, 2, Dense(buf, 60, 2, 2), Dense(buf, 70, 2, 2)) }},
		{"cols past z, Rotary", "gpu: Rotary of cols = 16 of 12",
			func() { c.Rotary(b, Dense(buf, 0, 4, 12), 16, 2, Dense(buf, 60, 2, 2), Dense(buf, 70, 2, 2)) }},
		{"no cols, RotaryBackward", "gpu: RotaryBackward of cols = 0 of 12",
			func() { c.RotaryBackward(b, Dense(buf, 0, 4, 12), 0, 2, Dense(buf, 60, 2, 2), Dense(buf, 70, 2, 2)) }},
		{"a window past the table, Rotary", "gpu: Rotary of 4 rows in windows of t = 4, want 1 ≤ t ≤ 2",
			func() { c.Rotary(b, Dense(buf, 0, 4, 12), 8, 4, Dense(buf, 60, 2, 2), Dense(buf, 70, 2, 2)) }},
		{"a part of a window, RotaryBackward", "gpu: RotaryBackward of 3 rows in windows of t = 2",
			func() { c.RotaryBackward(b, Dense(buf, 0, 3, 12), 8, 2, Dense(buf, 60, 2, 2), Dense(buf, 70, 2, 2)) }},
		{"a sin of another shape, Rotary", "gpu: sin is 3×2, want 2×2",
			func() { c.Rotary(b, Dense(buf, 0, 4, 12), 8, 2, Dense(buf, 60, 2, 2), Dense(buf, 70, 3, 2)) }},
		{"z over sin, Rotary", "gpu: z shares float32s with sin",
			func() { c.Rotary(b, Dense(buf, 30, 4, 12), 8, 2, Dense(buf, 10, 2, 2), Dense(buf, 70, 2, 2)) }},
		{"p over dA", "gpu: da shares float32s with p",
			func() { c.SoftmaxBackward(b, Dense(buf, 0, 3, 3), Dense(buf, 8, 3, 3)) }},
		{"a target past V", "gpu: y holds 3 at 3, want below 3",
			func() { c.CrossEntropy(b, Dense(buf, 0, 1, 4), Dense(buf, 10, 4, 3), ids) }},
		{"rows of no logits", "gpu: CrossEntropy of 4 rows of no logits",
			func() { c.CrossEntropy(b, Dense(buf, 0, 1, 4), Dense(buf, 10, 4, 0), ids) }},
		{"dz over z, not z", "gpu: dz shares float32s with z",
			func() {
				c.CrossEntropyGrad(b, Dense(buf, 0, 1, 4), Dense(buf, 10, 4, 4), Dense(buf, 11, 4, 4), ids, Dense(buf, 40, 1, 4))
			}},
		{"the losses over the coefficients", "gpu: loss shares float32s with coef",
			func() {
				c.CrossEntropyGrad(b, Dense(buf, 0, 1, 4), Dense(buf, 10, 4, 4), Dense(buf, 30, 4, 4), ids, Dense(buf, 2, 1, 4))
			}},
		{"SortRows into too few", "gpu: SortRows of 2 keys into 3 uint32s, want 4",
			func() { SortRows(make([]uint32, 3), []uint32{0, 1}, 2) }},
		{"SortRows with a key past v", "gpu: SortRows: key 2 at 1, want below 2",
			func() { SortRows(make([]uint32, 4), []uint32{0, 2}, 2) }},
	} {
		testutil.MustPanicWith(t, tt.name, tt.prefix, tt.f)
	}
	// At the edges, in place where a kernel may be, and with no entry.
	c.Add(b, Dense(buf, 0, 2, 3), Dense(buf, 0, 2, 3), Dense(buf, 6, 2, 3))
	c.Add(b, Dense(buf, 6, 2, 3), Dense(buf, 0, 2, 3), Dense(buf, 6, 2, 3))
	c.GELUBackward(b, Dense(buf, 0, 2, 3), Dense(buf, 0, 2, 3), Dense(buf, 6, 2, 3))
	c.Add(b, Dense(buf, 0, 0, 3), Dense(buf, 0, 0, 3), Mat{Buf: buf, Off: 1, Rows: 0, Cols: 3, LD: 5, N1: 1, N2: 1})
	c.ColSums(b, Dense(buf, 0, 1, 3), Dense(buf, 1, 0, 3))
	c.CrossEntropyGrad(b, Dense(buf, 0, 1, 4), Dense(buf, 10, 4, 4), Dense(buf, 10, 4, 4), ids, Dense(buf, 30, 1, 4))
	c.LayerNorm(b, Dense(buf, 0, 0, 3), Dense(buf, 0, 0, 3), Dense(buf, 0, 1, 0),
		Dense(buf, 0, 0, 3), Dense(buf, 40, 1, 3), Dense(buf, 50, 1, 3))
	c.AddBias(b, Dense(buf, 0, 0, 3), Dense(buf, 0, 1, 3))
	c.Embed(b, Dense(buf, 0, 0, 2), Dense(buf, 0, 1, 0), Dense(buf, 10, 3, 2), Dense(buf, 20, 4, 2), 2)
	c.ColSums(b, Dense(buf, 0, 1, 0), Dense(buf, 0, 3, 0))
	c.SumColumns(b)
	c.SumColumns(b, Sum{Dst: Dense(other, 0, 1, 3), X: Dense(buf, 10, 2, 3), Y: Dense(buf, 10, 2, 3)},
		Sum{Dst: Dense(other, 3, 1, 0), X: Dense(buf, 0, 2, 0)})
	c.ScatterAdd(b, Dense(buf, 0, 2, 3), Dense(buf, 10, 0, 3), Dense(buf, 20, 1, 0))
	c.ScatterAdd(b, Dense(buf, 0, 2, 0), Dense(buf, 10, 2, 0), order(3))
	c.RMSNorm(b, Dense(buf, 0, 0, 3), Dense(buf, 0, 0, 3), Dense(buf, 0, 1, 0), Dense(buf, 0, 0, 3), Dense(buf, 40, 1, 3))
	c.RMSNormBackward(b, Dense(buf, 0, 0, 3), Dense(buf, 40, 1, 3), Dense(buf, 0, 0, 3), Dense(buf, 0, 0, 3),
		Dense(buf, 0, 1, 0), Dense(buf, 50, 1, 3))
	c.SwiGLU(b, Dense(buf, 0, 0, 3), Dense(buf, 0, 0, 6))
	c.SwiGLUBackward(b, Dense(buf, 0, 2, 6), Dense(buf, 20, 2, 3), Dense(buf, 0, 2, 6))
	c.Rotary(b, Dense(buf, 0, 0, 12), 8, 2, Dense(buf, 60, 2, 2), Dense(buf, 70, 2, 2))
	end(t, b)
}
