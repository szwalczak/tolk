package gpu

import (
	"fmt"
	"math"
	"slices"
	"unsafe"
)

// The sums that give the CPU's bits (steps 5 and 7, D6, D12, derivations 8
// and 10): each runs in the CPU's order, by the CPU's arithmetic, one thread
// for each sum, so its result is the CPU's to the bit on the same inputs.

// colGroup is the threadgroup of the column sums: one SIMD group of 32
// columns. A column is a chain of additions, each waiting for the one
// before: about 0.6 µs each on the M3, so a sum of 2,048 rows takes 1.3 ms
// whatever its width, and only more columns at once fill the GPU (step 5's
// Results).
const colGroup = 32

// ColSums records dst += 1ᵀ·x: into dst[j] (1×cols) the sum of column j of x
// (rows×cols),
//
//	dst[j] ← dst[j] + float32(Σ_r float64(x[r][j]))
//
// summed in float64 over the rows in order from +0 and rounded once, as
// nn.Linear's Backward adds the column sums of dY into its bias's gradient,
// and nn.LayerNorm's into dβ. The M3 has no float64: sums.metal adds in it
// by integers, rounding to nearest, ties to even, as float64's addition does
// (derivation 10). A card has it, in which sums.cu adds (D11 of
// tasks/12b-cuda.md). So dst has the CPU's bits, and a sum that reaches
// float32's infinity, or holds a NaN, gives the CPU's infinity or a NaN. dst
// shares no float32 with x. At rows = 0, dst gains +0, which leaves its bits
// but for −0, as on the CPU. It is SumColumns of one sum.
func (c *Context) ColSums(b *Batch, dst, x Mat) { c.SumColumns(b, Sum{Dst: dst, X: x}) }

// ColDots records dst += the column sums of x ⊙ y,
//
//	dst[j] ← dst[j] + float32(Σ_r float64(x[r][j])·float64(y[r][j]))
//
// with each product exact in float64, summed over the rows in order from +0
// and rounded once: what nn.LayerNorm's Backward adds into dγ, with x = dY
// and y = x̂. Two float32s' product has 48 bits, which float64 holds, so a
// fused multiply-add and a plain one give the same sum, and dst has the
// CPU's bits whether or not Go fuses them (derivation 10). x and y have one
// shape, and dst shares no float32 with them. It is SumColumns of one sum.
func (c *Context) ColDots(b *Batch, dst, x, y Mat) { c.SumColumns(b, Sum{Dst: dst, X: x, Y: y}) }

// Sum is one column sum of SumColumns: Dst (1×cols) gains the column sums of
// X (rows×cols), as ColSums adds them, or of X ⊙ Y, Y of X's shape, as
// ColDots does, if Y has a buffer.
type Sum struct{ Dst, X, Y Mat }

// sumJob is the struct SumJob of sums.metal and sums.cu, field for field.
type sumJob struct{ X, Y, Dst, Rows, Cols, First, Dot uint32 }

// maxSums is the sums of one dispatch of col_sums: as many as the 4 KiB of
// a kernel's constants hold on Metal (metal.Bytes), at the 28 bytes of a
// sumJob. sums.cu takes the table by value, of maxSums jobs (cudaSource).
const maxSums = int(4096 / unsafe.Sizeof(sumJob{}))

// SumColumns records every sum of sums, each as ColSums records it, or as
// ColDots does if its Y has a buffer, to the same bits. They run together,
// one thread a column of all their columns, in one dispatch for up to
// maxSums of them: a column is a chain of dependent additions, so one sum of
// d to 4d columns leaves most of the GPU idle, and the 13,824 columns of a
// backward pass of M take 4.3 ms together against 48 ms one sum at a time
// (step 5's Results). The backward pass of a Model records all its column
// sums so, at its end (step 7).
//
// Every X lies in one buffer, every Y in one buffer, and every Dst in one
// buffer, which the kernel reads whole, each sum at its offsets. No Dst
// shares a float32 with another or with any X or Y: so the order of the
// sums does not matter. A sum of no column records nothing.
//
// It panics, before Metal sees them (D2), as dense and apart say, at an X,
// a Y or a Dst in another buffer than the first sum's, and at 2³² columns
// or more in a dispatch, which the kernel counts in 32 bits.
func (c *Context) SumColumns(b *Batch, sums ...Sum) {
	var jobs []sumJob
	var outs, ins []named
	var xs, ys, dsts *Buffer // the buffers of every X, Y and Dst
	one := func(what string, m Mat, buf **Buffer) {
		if *buf == nil {
			*buf = m.Buf
		} else if m.Buf != *buf {
			panic(fmt.Sprintf("gpu: SumColumns: %s in another buffer than the first sum's: %v", what, m))
		}
	}
	for _, s := range sums {
		rows, cols := s.X.Rows, s.X.Cols
		dense("x", s.X, rows, cols)
		dense("dst", s.Dst, 1, cols)
		one("x", s.X, &xs)
		one("dst", s.Dst, &dsts)
		job := sumJob{X: uint32(s.X.Off), Dst: uint32(s.Dst.Off), Rows: uint32(rows), Cols: uint32(cols)}
		ins = append(ins, named{"x", s.X})
		if s.Y.Buf != nil {
			dense("y", s.Y, rows, cols)
			one("y", s.Y, &ys)
			job.Y, job.Dot = uint32(s.Y.Off), 1
			ins = append(ins, named{"y", s.Y})
		}
		outs = append(outs, named{"dst", s.Dst})
		if cols > 0 {
			jobs = append(jobs, job)
		}
	}
	apartAll(outs, ins)
	if ys == nil { // no product: the kernel reads no Y
		ys = xs
	}
	whole := func(buf *Buffer) argument { return rangeOf(buf, 0, buf.Len()) }
	for part := range slices.Chunk(jobs, maxSums) {
		var table [maxSums]sumJob
		first := 0
		for k, job := range part {
			job.First = uint32(first)
			table[k] = job
			first += int(job.Cols)
		}
		if first > math.MaxUint32 {
			panic(fmt.Sprintf("gpu: SumColumns: %d columns in a dispatch, past 2³²−1", first))
		}
		b.dispatch(c.colSums, [3]int{ceilDiv(first, colGroup), 1, 1}, [3]int{colGroup, 1, 1},
			whole(xs), whole(ys), whole(dsts), constants(uint32(len(part))), constants(table))
	}
}

// SortRows writes into order the scatter's order of the n ids in keys (D12,
// derivation 8): first the rows 0 … n−1 sorted stably by their key, so that
// the rows of one key stay in their order, then their keys in that order. It
// is a counting sort, O(n + v), on the CPU, which holds the ids anyway. For
// the embedding's dC the keys are the ids of the rows; for dP, their
// positions r mod t.
//
// It panics unless len(order) = 2n and every key is below v.
func SortRows(order, keys []uint32, v int) {
	n := len(keys)
	if len(order) != 2*n {
		panic(fmt.Sprintf("gpu: SortRows of %d keys into %d uint32s, want %d", n, len(order), 2*n))
	}
	start := make([]int, v+1) // the count of each key, then where its rows begin
	for k, x := range keys {
		if int(x) >= v {
			panic(fmt.Sprintf("gpu: SortRows: key %d at %d, want below %d", x, k, v))
		}
		start[x+1]++
	}
	for x := range v {
		start[x+1] += start[x]
	}
	for r, x := range keys {
		order[start[x]], order[n+start[x]] = uint32(r), x
		start[x]++
	}
}

// scatterParams is the struct ScatterParams of sums.metal and sums.cu.
type scatterParams struct{ N, D uint32 }

// ScatterAdd records the scatter-add of D12: each row r of src (n×d) added
// into row key(r) of dst (v×d), by order (1×2n, uint32s), which SortRows
// writes:
//
//	dst[k] ← (((dst[k] + src[r₁]) + src[r₂]) + …),   r₁ < r₂ < … the rows of key k
//
// in float32. These are the additions of nn.Embedding's Backward in its
// order, so dst has the CPU's bits where no subnormal arises, which the M3
// flushes to zero (gpu.go), and on a card everywhere: dC from dE and the
// ids, and dP from dE and the positions. A thread adds one column of one
// key's rows, so no two threads write one float32, and none needs an atomic
// add (derivation 8).
// dst shares no float32 with src or order.
//
// It panics, beside the checks of dense, apart and indices, unless the keys
// of order run in order: a key that came back would give two threads the
// same row of dst.
func (c *Context) ScatterAdd(b *Batch, dst, src, order Mat) {
	n, d := src.Rows, src.Cols
	dense("src", src, n, d)
	dense("dst", dst, dst.Rows, d)
	dense("order", order, 1, 2*n)
	if n == 0 {
		return
	}
	indices(b, "order's rows", Dense(order.Buf, order.Off, 1, n), n, n)
	keys := indices(b, "order's keys", Dense(order.Buf, order.Off+n, 1, n), n, dst.Rows)
	for k := 1; k < n; k++ {
		if keys[k] < keys[k-1] {
			panic(fmt.Sprintf("gpu: ScatterAdd: order's key %d at %d comes after %d, want them in order", keys[k], k, keys[k-1]))
		}
	}
	if d == 0 {
		return
	}
	apart("dst", dst, "src", src)
	apart("dst", dst, "order", order)
	g, t := line(n * d)
	b.dispatch(c.scatterAdd, g, t, arg(src), arg(order), arg(dst), constants(scatterParams{uint32(n), uint32(d)}))
}
