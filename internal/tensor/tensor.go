// Package tensor implements an n-dimensional float32 array (a flat buffer
// seen through a shape and strides) and the linear algebra the model needs.
// The plan and derivations are in tasks/01-tensors.md. Phase 8 ran every op on
// all cores, let a layer keep its buffers, and gave arm64 a matrix product in
// NEON assembly (parallel.go, matmul_arm64.s, tasks/08-tinystories.md). Phase
// 9 gave it a path for the rows left over, a product of one row among them,
// and let a product read B in place by its row stride (tasks/09-inference.md).
// Phase 10 cut a B too wide for the caches into tiles of its columns
// (tasks/10-gpt2.md). Phase 11 gave it bf16, a format of 16 bits to store
// numbers in, rounded to nearest or stochastically, whose arithmetic stays
// float32's (bf16.go, tasks/11-modern.md). Phase 12b gave amd64 a matrix
// product in AVX2 and FMA, which rounds each step once as NEON's does, where
// the processor has them, and reads each strip of B from a copy whose rows lie
// in order (matmul_amd64.s, cpu_amd64.s, tasks/12b-cuda.md); MatMulFused says
// whether it runs.
//
// On amd64 the module is built for GOAMD64=v1, Go's default. From v3 on the
// compiler fuses x*y + z where both halves are in registers and nowhere else,
// so matmulBlockedCols would round otherwise than the other kernels, whose
// bits MatMul promises are the same (D4 of tasks/12b-cuda.md).
//
// Conventions:
//   - Row-major layout: the last index varies fastest.
//   - Strides are counted in elements, not bytes.
//   - Shape errors and out-of-range indices are programmer errors and panic,
//     like an out-of-range slice index.
//   - Dimensions of size 0 are allowed (an empty tensor); negative ones panic.
package tensor

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// Tensor is an n-dimensional view over a flat float32 buffer.
//
// Element (i₀, …, iₙ₋₁) lives at Data[Σ iₖ·Strides[k]] (derivation 1).
// Several tensors (views) may share one Data buffer, each seeing it through
// its own Shape and Strides. A tensor with no dimensions is a scalar holding
// Data[0].
type Tensor struct {
	Data    []float32 // Data[0] is the element whose indices are all 0
	Shape   []int
	Strides []int // in elements, not bytes; 0 on broadcast dimensions
}

// New returns a contiguous tensor of shape (d₀, …, dₙ₋₁) filled with zeros:
// len(Data) = d₀·…·dₙ₋₁ and Strides are the row-major strides of the shape.
// New() with no dimensions is a scalar with one element. The shape is
// copied, so the caller may reuse its slice.
//
// Panics if any dimension is negative.
func New(shape ...int) *Tensor {
	return FromSlice(make([]float32, numel(shape)), shape...)
}

// Reuse returns a contiguous tensor of shape (d₀, …, dₙ₋₁) in t's memory, for
// a layer that keeps its result from one call to the next (D10 of
// tasks/08-tinystories.md). If the capacity of t.Data holds the shape, that is
// t itself: its Data resliced to the shape's size, and its Shape and Strides
// set to the shape's, in their own memory where it suffices. Otherwise, or if t
// is nil, it is New(shape...). So a buffer grows to the largest shape it has
// held, and then stops allocating.
//
// The contents are undefined: t's old numbers, or zeros. A caller writes every
// entry before it reads one. A tensor that shares t, such as a caller that kept
// it, sees the new shape and numbers.
//
// t must own its Data up to its capacity, as a tensor that New or Reuse made
// does: not a view, nor FromSlice of the start of a longer slice, whose
// capacity Reuse would take for its own.
//
// Panics if any dimension is negative.
func Reuse(t *Tensor, shape ...int) *Tensor {
	n := numel(shape)
	if t == nil || cap(t.Data) < n {
		return New(shape...)
	}
	t.Data = t.Data[:n]
	t.Shape = append(t.Shape[:0], shape...)
	t.Strides = appendRowMajor(t.Strides[:0], shape)
	return t
}

// FromSlice wraps data in a contiguous tensor of shape (d₀, …, dₙ₋₁) without
// copying it: writes through the tensor are visible in data and vice versa.
// The shape is copied.
//
// Panics if any dimension is negative or len(data) != d₀·…·dₙ₋₁.
func FromSlice(data []float32, shape ...int) *Tensor {
	if n := numel(shape); len(data) != n {
		panic(fmt.Sprintf("tensor: FromSlice: len(data) = %d, but shape %v has %d elements", len(data), slices.Clone(shape), n)) // a copy, as in numel
	}
	return &Tensor{
		Data:    data,
		Shape:   slices.Clone(shape),
		Strides: rowMajorStrides(shape),
	}
}

// Size returns the number of elements, d₀·…·dₙ₋₁: 1 for a scalar, 0 if any
// dimension is 0. For a view it may differ from len(Data).
func (t *Tensor) Size() int { return numel(t.Shape) }

// At returns the element at (i₀, …, iₙ₋₁), one index per dimension.
// Every call checks every index, so At is for tests and debugging, not hot
// loops.
//
// Panics unless len(idx) == len(Shape) and 0 ≤ iₖ < Shape[k] for every k.
func (t *Tensor) At(idx ...int) float32 { return t.Data[t.offset(idx)] }

// Set stores v at (i₀, …, iₙ₋₁). Views share Data, so the new value is
// visible through every tensor that sees this element.
//
// Panics like At.
func (t *Tensor) Set(v float32, idx ...int) { t.Data[t.offset(idx)] = v }

// offset maps indices to a position in Data (derivation 1):
//
//	offset(i₀, …, iₙ₋₁) = Σ iₖ·Strides[k]
//
// Every index is checked against its own dimension. Checking only the final
// offset against len(Data) is not enough: in a 2×3 tensor, (0, 3) and
// (1, -1) both land inside Data, on (1, 0) and (0, 2).
//
// Panics unless len(idx) == len(Shape) and 0 ≤ iₖ < Shape[k] for every k.
func (t *Tensor) offset(idx []int) int {
	if len(idx) != len(t.Shape) {
		panic(fmt.Sprintf("tensor: %d indices for shape %v", len(idx), t.Shape))
	}
	off := 0
	for k, i := range idx {
		if i < 0 || i >= t.Shape[k] {
			panic(fmt.Sprintf("tensor: index %v out of range for shape %v", idx, t.Shape))
		}
		off += i * t.Strides[k]
	}
	return off
}

// forEachOffset calls fn with the Data offset Σ iₖ·Strides[k] of every
// element, in row-major order (last index fastest). It follows Strides, so it
// visits a view's elements in the view's own order. A scalar has one offset,
// 0; an empty tensor has none.
func (t *Tensor) forEachOffset(fn func(off int)) {
	var walk func(dim, off int)
	walk = func(dim, off int) {
		if dim == len(t.Shape) {
			fn(off)
			return
		}
		for i := range t.Shape[dim] {
			walk(dim+1, off+i*t.Strides[dim])
		}
	}
	walk(0, 0)
}

// checkAxis panics unless 0 ≤ axis < len(Shape).
func (t *Tensor) checkAxis(axis int) {
	if axis < 0 || axis >= len(t.Shape) {
		panic(fmt.Sprintf("tensor: axis %d out of range for shape %v", axis, t.Shape))
	}
}

// String formats the tensor the way NumPy prints arrays: nested brackets, one
// row per line, a blank line between 2-D blocks, and every element
// right-aligned to the widest one. A scalar is its bare value. Elements use
// the shortest decimal form that parses back to the same float32. Every
// element is printed, so String is for small tensors.
//
//	[[ 1  2  3]
//	 [-4  5 60]]
func (t *Tensor) String() string {
	// First pass: format the elements in row-major order and find the
	// widest one.
	var cells []string
	width := 0
	t.forEachOffset(func(off int) {
		c := strconv.FormatFloat(float64(t.Data[off]), 'g', -1, 32)
		cells = append(cells, c)
		width = max(width, len(c))
	})

	// Second pass: brackets and separators. The cells are already in order,
	// so only the shape matters here.
	var b strings.Builder
	next := 0
	var write func(dim int)
	write = func(dim int) {
		if dim == len(t.Shape) {
			fmt.Fprintf(&b, "%*s", width, cells[next])
			next++
			return
		}
		// Elements of the last dimension are separated by a space. Above it,
		// each level adds one newline, and the indent lines up with the
		// brackets opened so far.
		sep := " "
		if newlines := len(t.Shape) - 1 - dim; newlines > 0 {
			sep = strings.Repeat("\n", newlines) + strings.Repeat(" ", dim+1)
		}
		b.WriteByte('[')
		for i := range t.Shape[dim] {
			if i > 0 {
				b.WriteString(sep)
			}
			write(dim + 1)
		}
		b.WriteByte(']')
	}
	write(0)
	return b.String()
}

// rowMajorStrides returns the strides of a contiguous row-major tensor
// (derivation 1): sₖ = dₖ₊₁·…·dₙ₋₁, so sₙ₋₁ = 1.
// Example: shape (2,3,4) → strides (12,4,1).
//
// A dimension of size 0 counts as 1 here, as in NumPy and PyTorch: an empty
// tensor has no elements to address, and this keeps stride 0 meaning only
// "broadcast". Shape (2,0,3) → strides (3,3,1), not (0,3,1).
func rowMajorStrides(shape []int) []int {
	return appendRowMajor(make([]int, 0, len(shape)), shape)
}

// appendRowMajor appends the row-major strides of shape to dst, which Reuse
// passes empty with the memory of a tensor's old strides.
func appendRowMajor(dst, shape []int) []int {
	out := append(dst, shape...) // as many entries as dimensions, set below
	strides := out[len(dst):]
	s := 1
	for k := len(shape) - 1; k >= 0; k-- {
		strides[k] = s
		s *= max(shape[k], 1)
	}
	return out
}

// numel returns d₀·…·dₙ₋₁, the number of elements in a tensor of this shape
// (1 for the empty shape of a scalar).
//
// Panics if any dimension is negative.
func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		if d < 0 {
			// A copy: shape itself in a message would escape to the heap, and
			// so would the shape that every call of New and Reuse passes.
			panic(fmt.Sprintf("tensor: negative dimension in shape %v", slices.Clone(shape)))
		}
		n *= d
	}
	return n
}
