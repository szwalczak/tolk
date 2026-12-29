package gpu

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// Mat is N1×N2 matrices of Rows×Cols float32s in a buffer, as MatMul reads
// and writes them (D10). Entry (i1, i2, i, j) is the float32 at index
//
//	Off + i1·S1 + i2·S2 + i·LD + j
//
// of Buf: the entries of a row are adjacent, rows lie LD apart, and the two
// batch indices step by S1 and S2. Every field counts float32s, not bytes.
// So a matrix is read in place from a wider one. Attention's Q, for
// instance, is the rows of window i1 and the columns of head i2 of Proj's
// output Z, (B·t)×3d (derivation 7):
//
//	Mat{Buf: z, Off: 0, Rows: t, Cols: dh, LD: 3d, N1: B, S1: t·3d, N2: H, S2: dh}
//
// K and V are the same at Off d and 2d. A single matrix has N1 = N2 = 1, as
// Dense makes it.
type Mat struct {
	Buf            *Buffer
	Off            int // the index of entry (0, 0, 0, 0) in Buf
	Rows, Cols, LD int // each matrix's shape, and its row stride
	N1, N2         int // the counts of the two batch indices, 1 or more
	S1, S2         int // their strides
}

// Dense is the rows×cols matrix at index off of b, row after row: one
// matrix, with LD = cols.
func Dense(b *Buffer, off, rows, cols int) Mat {
	return Mat{Buf: b, Off: off, Rows: rows, Cols: cols, LD: cols, N1: 1, N2: 1}
}

// String is m's counts, shape, offset and strides, for a panic's message.
func (m Mat) String() string {
	return fmt.Sprintf("%d×%d matrices of %d×%d at %d (LD %d, S1 %d, S2 %d)",
		m.N1, m.N2, m.Rows, m.Cols, m.Off, m.LD, m.S1, m.S2)
}

// dims are m's four indices as (count, stride) pairs: its columns, rows and
// two batch indices.
func (m Mat) dims() [4][2]int {
	return [4][2]int{{m.Cols, 1}, {m.Rows, m.LD}, {m.N2, m.S2}, {m.N1, m.S1}}
}

// span checks m, and returns the float32s from its first entry to just past
// its last, 1 + Σ (n−1)·s over its four indices, or 0 if it has no entry.
// It panics, naming m as what:
//   - at a nil buffer;
//   - at a field below 0 or past 2³²−1: the kernel's are 32-bit;
//   - at a batch count below 1;
//   - at an entry past the buffer, or more than 2³² float32s from the first
//     to just past the last: the kernel's indices count from the first entry
//     in 32 bits, and a buffer may hold more on a Mac with more memory. Each
//     index's (n−1)·s is checked against the room that the ones before it
//     leave, so the sum cannot overflow.
func (m Mat) span(what string) int {
	if m.Buf == nil {
		panic(fmt.Sprintf("gpu: %s has no buffer", what))
	}
	for _, f := range [...]int{m.Off, m.Rows, m.Cols, m.LD, m.N1, m.N2, m.S1, m.S2} {
		if f < 0 || f > math.MaxUint32 {
			panic(fmt.Sprintf("gpu: %s has a field below 0 or past 2³²−1: %v", what, m))
		}
	}
	if m.N1 < 1 || m.N2 < 1 {
		panic(fmt.Sprintf("gpu: %s has a batch count below 1: %v", what, m))
	}
	if m.Rows == 0 || m.Cols == 0 {
		return 0
	}
	room := min(m.Buf.Len()/4-m.Off, 1<<32) // the float32s from Off to the buffer's end, or 2³²
	span := 1
	for _, d := range m.dims() {
		if span > room || d[0] > 1 && d[1] > (room-span)/(d[0]-1) {
			panic(fmt.Sprintf("gpu: %s lies past its buffer of %d float32s, or over more than 2³² of them: %v",
				what, m.Buf.Len()/4, m))
		}
		span += (d[0] - 1) * d[1]
	}
	return span
}

// distinct says whether m's entries are distinct float32s, by a rule that
// the layouts of D10 meet: taken in the order of their strides, every index
// with more than one value steps past the reach of the ones before it. A
// layout whose indices interleave in another way is refused, though its
// entries may be distinct. m has passed span.
func (m Mat) distinct() bool {
	d := m.dims()
	slices.SortFunc(d[:], func(x, y [2]int) int { return cmp.Compare(x[1], y[1]) })
	reach := 1
	for _, x := range d {
		if x[0] > 1 {
			if x[1] < reach {
				return false
			}
			reach += (x[0] - 1) * x[1]
		}
	}
	return true
}

// matmulParams is the MSL struct MatMulParams of matmul.metal, field for
// field: the product's shape, whether each operand is transposed, the row
// strides, the batch strides of A, B and C, and the scalars.
type matmulParams struct {
	M, N, K, N2                  uint32
	TA, TB                       uint32
	LDA, LDB, LDC                uint32
	SA1, SA2, SB1, SB2, SC1, SC2 uint32
	Alpha, Beta                  float32
}

// MatMul records in the batch b the product (D10)
//
//	C ← α·op(A)·op(B) + β·C
//
// for each of the N1×N2 matrices of dst (C), a (A) and bm (B), where op(A)
// is A, or Aᵀ if ta, and op(B) is B, or Bᵀ if tb. With op(A) m×k and op(B)
// k×n, C is m×n:
//
//	c_ij ← α·Σ_p op(A)_ip·op(B)_pj + β·c_ij,  p = 0 … k−1
//
// At β = 0, C is not read, so it may hold anything, NaNs among it, as in
// BLAS's GEMM. At k = 0 every sum is empty: C becomes β·C, or 0 at β = 0.
// Gradients accumulate through β = 1, as Grad does on the CPU.
//
// The tiled kernel computes a tile of C a block of threads: on Metal in 8×8
// matrices (step 4), on CUDA from registers (derivation 7 of
// tasks/12b-cuda.md). It sums the k terms of an entry in an order of its
// own, each product and each addition rounded once at most. Then it
// multiplies by α, rounded, and adds β·c_ij by a fused multiply-add. So each
// entry lies within derivation 5's bound of the exact product,
//
//	γ_{k+2}·(|α|·Σ_p |op(A)_ip·op(B)_pj| + |β·c_ij|),  γ_n = n·u/(1 − n·u),  u = 2⁻²⁴
//
// and its bits depend only on its inputs and on k, never on the other
// entries, m or n, so two runs agree (D6). The bound, as Higham's, assumes
// no underflow. The M3 flushes a subnormal to zero (gpu.go), so where a
// product or a partial sum falls below 2⁻¹²⁶ there, an entry may err by up
// to 2⁻¹²⁶ a term more, and leave the CPU's bits. CUDA keeps subnormals, as
// the CPU does (D11 of tasks/12b-cuda.md). On Metal a sum that is −0 comes
// back +0 from the tiled kernel, which adds zeros past k at an edge
// (TestMatMulSignedZero).
//
// The product runs at the batch's End, after the dispatches recorded before
// it, whose writes it reads (D9). Nothing is recorded for a C with no entry.
//
// It panics, before the device sees them (D2), and on CUDA the batch panics
// too at a grid past the card's, a C of more than 65,535 tiles down or more
// than 65,535 matrices (cuda.Batch.Launch):
//   - at a Mat with no buffer, a field below 0 or past 2³²−1, or a batch
//     count below 1;
//   - at a Mat with an entry past its buffer, or over more than 2³² float32s
//     from its first entry to its last;
//   - at shapes that do not agree: C m×n, op(A) m×k, op(B) k×n, and the
//     same N1 and N2 for all three;
//   - at a C two of whose entries are the same float32 (distinct): threads
//     would race to write it;
//   - at a C that shares its buffer with A or B, and whose span (from its
//     first entry to its last) meets theirs: a thread could read what another
//     has written.
func (c *Context) MatMul(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32) {
	c.tiled.matmul(b, dst, a, ta, bm, tb, alpha, beta, false)
}

// MatMulBF16 records MatMul with each entry of A and of B rounded to bf16, to
// nearest, as the tiled kernel loads it (D12 of tasks/11-modern.md):
//
//	C ← α·op(bf(A))·op(bf(B)) + β·C
//
// A and B stay as they are in memory, and C, α and β are not rounded. It is
// MatMul on the rounded operands, to the bit: the tiled kernel's sums are the
// same, and a product of two bf16 numbers is exact in float32 (derivation 7
// there), so they are tensor.MatMul's on bf(A) and bf(B) at α = 1 and β = 0.
// It checks and panics as MatMul does.
func (c *Context) MatMulBF16(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32) {
	c.tiled.matmul(b, dst, a, ta, bm, tb, alpha, beta, true)
}

// plainMatMul is MatMul by the plain kernel of step 3, with MatMul's
// contract and checks. It computes one entry of C a thread, and sums p in
// order, from 0, by fused multiply-adds: the order of tensor.MatMul, whose
// bits it gives at α = 1 and β = 0 (TestMatMulIsCPU). It stays as the GPU's
// own reference, at shapes too large for the product in float64 on the CPU.
func (c *Context) plainMatMul(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32) {
	if g, ok := prepare(dst, a, ta, bm, tb, alpha, beta); ok {
		b.dispatch(c.plain, [3]int{ceilDiv(g.n, plainCols), ceilDiv(g.m, plainRows), g.batch},
			[3]int{plainCols, plainRows, 1}, g.args[:]...)
	}
}

// The plain kernel's threadgroup: 32 columns of C, one SIMD group, which
// read 32 adjacent entries of a row of B and of C, by 8 rows.
const plainCols, plainRows = 32, 8

// gemm is a product that has passed MatMul's checks, ready for either
// kernel: C's m×n and its count of matrices, and the kernel's arguments, A,
// B, C and the parameters.
type gemm struct {
	m, n, batch int
	args        [4]argument
}

// prepare checks the product of MatMul's arguments by MatMul's rules, and
// panics as MatMul's contract says. It returns the product, or ok = false
// if C has no entry, when there is nothing to record.
func prepare(dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32) (g gemm, ok bool) {
	sc, sa, sb := dst.span("dst"), a.span("a"), bm.span("b")
	m, k := transposed(a.Rows, a.Cols, ta)
	kb, n := transposed(bm.Rows, bm.Cols, tb)
	if dst.Rows != m || dst.Cols != n || kb != k ||
		a.N1 != dst.N1 || a.N2 != dst.N2 || bm.N1 != dst.N1 || bm.N2 != dst.N2 {
		panic(fmt.Sprintf("gpu: MatMul's shapes do not agree: want C m×n, op(A) m×k and op(B) k×n, "+
			"with the same batch counts: dst %v, a %v (transposed %v), b %v (transposed %v)", dst, a, ta, bm, tb))
	}
	if sc == 0 {
		return gemm{}, false
	}
	if !dst.distinct() {
		panic(fmt.Sprintf("gpu: dst has two entries at the same float32: %v", dst))
	}
	for _, x := range [...]struct {
		name string
		m    Mat
		span int
	}{{"a", a, sa}, {"b", bm, sb}} {
		if meets(x.m, x.span, dst, sc) {
			panic(fmt.Sprintf("gpu: dst shares float32s with %s: dst %v, %s %v", x.name, dst, x.name, x.m))
		}
	}
	arg := func(x Mat, span int) argument {
		if span == 0 { // k = 0: the kernel reads no entry of x, and a Buf has a byte at least
			x, span = dst, sc
		}
		return rangeOf(x.Buf, 4*x.Off, 4*span)
	}
	p := matmulParams{
		M: uint32(m), N: uint32(n), K: uint32(k), N2: uint32(dst.N2),
		TA: flag(ta), TB: flag(tb),
		LDA: uint32(a.LD), LDB: uint32(bm.LD), LDC: uint32(dst.LD),
		SA1: uint32(a.S1), SA2: uint32(a.S2),
		SB1: uint32(bm.S1), SB2: uint32(bm.S2),
		SC1: uint32(dst.S1), SC2: uint32(dst.S2),
		Alpha: alpha, Beta: beta,
	}
	return gemm{m: m, n: n, batch: dst.N1 * dst.N2,
		args: [4]argument{arg(a, sa), arg(bm, sb), rangeOf(dst.Buf, 4*dst.Off, 4*sc), constants(p)}}, true
}

// tile is the shape of a device's tiled kernel: a block of threads (a
// threadgroup on Metal) computes a BM×BN tile of C, BK of k at a time
// (derivation 4 of tasks/10b-gpu.md, derivation 7 of tasks/12b-cuda.md).
// Each device has its kind: metalTile computes in 8×8 matrices of SIMD
// groups, and cudaTile TM×TN entries a thread, from registers.
type tile interface {
	size() (bm, bn int) // BM×BN, the tile of C
	threads() int       // a block's
	name() string       // the kernel's in its library: matmul_BMxBNxBK_…
	instance() string   // the source that instantiates the kernel's template at the tile, after the product's
}

// tiled is the tiled kernel at one tile: a pipeline for each pair of
// transposes, chosen by the constants TA and TB (step 4), each with its
// operands as they are and rounded to bf16, by BF16 (D12 of
// tasks/11-modern.md).
type tiled struct {
	tile
	pipes [8]pipeline // by flag(ta) + 2·flag(tb) + 4·flag(bf16)
}

// newTiled makes the tiled kernel's pipelines at t from lib, whose source
// ends with t's instance. An error is the library's, for a tile that lib has
// no instance of, or the device's, for one that needs more of a block's
// memory than a block has, or newTiled's own, for one of more threads than a
// pipeline of it may run. It keeps no pipeline then.
func newTiled(lib library, t tile) (*tiled, error) {
	k := &tiled{tile: t}
	for i := range k.pipes {
		p, err := lib.pipeline(t.name(), uint32(i&1), uint32(i>>1&1), uint32(i>>2))
		if err != nil {
			k.release()
			return nil, err
		}
		k.pipes[i] = p
		if p.MaxThreads() < t.threads() {
			k.release()
			return nil, fmt.Errorf("gpu: %s runs %d threads a block, and its pipeline at most %d",
				t.name(), t.threads(), p.MaxThreads())
		}
	}
	return k, nil
}

// release gives up the pipelines that k has made.
func (k *tiled) release() {
	for _, p := range k.pipes {
		if p != nil {
			p.Release()
		}
	}
}

// matmul is MatMul by k, or MatMulBF16 with bf16: a block of k.threads() for
// each tile of C and each of its matrices.
func (k *tiled) matmul(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32, bf16 bool) {
	if g, ok := prepare(dst, a, ta, bm, tb, alpha, beta); ok {
		rows, cols := k.size()
		b.dispatch(k.pipes[flag(ta)+2*flag(tb)+4*flag(bf16)], [3]int{ceilDiv(g.n, cols), ceilDiv(g.m, rows), g.batch},
			[3]int{k.threads(), 1, 1}, g.args[:]...)
	}
}

// ceilDiv is ⌈x/d⌉, for x ≥ 0 and d > 0.
func ceilDiv(x, d int) int { return (x + d - 1) / d }

// transposed is (r, c), or (c, r) if t: the shape of op(X) from X's as
// stored, and back.
func transposed(r, c int, t bool) (int, int) {
	if t {
		return c, r
	}
	return r, c
}

// flag is a bool as the kernel's uint: 1 or 0.
func flag(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}
