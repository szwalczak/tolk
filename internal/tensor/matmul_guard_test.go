package tensor

import (
	"fmt"
	"runtime/debug"
	"slices"
	"testing"
	"unsafe"
)

// against copies x into mem, memory from guarded, against its end if atEnd
// and against its start if not, and returns the copy.
func against(mem, x []float32, atEnd bool) []float32 {
	start := 0
	if atEnd {
		start = len(mem) - len(x)
	}
	y := mem[start : start+len(x) : start+len(x)]
	copy(y, x)
	return y
}

// TestGuarded: every float32 of guarded's memory can be read and written, and
// one past either end faults, so that TestMatMulKernelsInBounds sees a kernel
// that goes there; and against puts its copy at the very end or start.
func TestGuarded(t *testing.T) {
	mem := guarded(t, 5000) // more than a page of 16 kB
	if len(mem) < 5000 {
		t.Fatalf("room for %d float32, want at least 5000", len(mem))
	}
	for i := range mem {
		mem[i]++
	}
	for _, i := range []int{-1, 0, len(mem) - 1, len(mem)} {
		p := (*float32)(unsafe.Add(unsafe.Pointer(&mem[0]), 4*i))
		outside := i < 0 || i >= len(mem)
		var x float32
		if faults(func() { x = *p }) != outside {
			t.Errorf("reading float32 %d of %d gave %v; want a fault: %t", i, len(mem), x, outside)
		}
		if faults(func() { *p = 1 }) != outside {
			t.Errorf("writing float32 %d of %d; want a fault: %t", i, len(mem), outside)
		}
	}
	x := []float32{2, 3, 4}
	for _, atEnd := range []bool{true, false} {
		y, edge := against(mem, x, atEnd), mem[:3]
		if atEnd {
			edge = mem[len(mem)-3:]
		}
		if !slices.Equal(y, x) || &y[0] != &edge[0] {
			t.Errorf("against, at the end %t: %v, want %v from the edge on", atEnd, y, x)
		}
	}
}

// faults runs f under debug.SetPanicOnFault and reports whether it touched
// memory that it may not. Any other panic goes on.
func faults(f func()) (faulted bool) {
	defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
	defer func() {
		if r := recover(); r != nil {
			if _, ok := r.(interface{ Addr() uintptr }); !ok {
				panic(r)
			}
			faulted = true
		}
	}()
	f()
	return false
}

// TestMatMulKernelsInBounds runs the kernels of the architecture, matmulNEON
// on arm64 and matmulAVX on amd64 with AVX2, with A, B and C each against a
// page that cannot be read or written: at their ends, then at their starts.
// The kernels in Go have bounds checks, but the assembly has none, so this is
// the test that it touches no memory outside its slices. A fault panics, by
// debug.SetPanicOnFault, and fails the test; the result must still be the
// reference's, bit for bit. The shapes
// are matmulTestShapes and edgeShapes. Only the latter have m mod 4 = 0 with
// k mod 4 ≠ 0 and n ≥ 16, where the last row of A ends in the assembly's
// single steps. B's rows are apart by each of rowGaps, and B ends with its last
// row, so a kernel that steps a row of B too far, or reads B as k rows of ldb,
// touches the page after it. matmulBlocked runs too, as the control that the
// pages are where they should be: it touches nothing outside its slices, or its
// bounds checks would panic. matmulFastCols runs over tiles of 20 columns
// (inTiles), so the assembly starts at columns that are not multiples of 16 and
// ends the last tile at the end of C and of B's last row (step 6b of
// tasks/10-gpt2.md).
//
// The fault must happen on the test's goroutine, which debug.SetPanicOnFault
// covers. On a worker of matmulParallel it would end the test binary before any
// test reports, so the parallel kernels, which run matmulFast on subslices of
// these, are not here.
func TestMatMulKernelsInBounds(t *testing.T) {
	shapes := slices.Concat(matmulTestShapes, edgeShapes())
	most := 0 // elements of the largest operand
	for _, s := range shapes {
		most = max(most, s.m*s.k, s.k*(s.n+slices.Max(rowGaps)), s.m*s.n)
	}
	for _, kr := range slices.Concat([]matmulKernel{{"blocked", matmulBlocked, false}}, archKernels,
		[]matmulKernel{{"fast in tiles of 20", inTiles(20), fastFused()}}) {
		for _, atEnd := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/end=%t", kr.name, atEnd), func(t *testing.T) {
				memA, memB, memC := guarded(t, most), guarded(t, most), guarded(t, most)
				defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
				for _, s := range shapes {
					a0, b0 := s.inputs()
					want := reference(kr.fused, a0, b0, s)
					for _, gap := range rowGaps {
						bs, ldb := spaced(b0, s.k, s.n, gap)
						a, b := against(memA, a0, atEnd), against(memB, bs, atEnd)
						c := against(memC, make([]float32, s.m*s.n), atEnd)
						func() {
							defer func() {
								if r := recover(); r != nil {
									t.Fatalf("%v, B's rows %d apart: the kernel touched memory outside its slices: %v", s, ldb, r)
								}
							}()
							kr.f(c, a, b, s.m, s.k, s.n, ldb)
						}()
						if differ := bitDiffs(c, want); differ > 0 {
							t.Errorf("%v, B's rows %d apart: %d of %d elements differ from the reference", s, ldb, differ, len(want))
						}
					}
				}
			})
		}
	}
}
