package gpu

import (
	"fmt"
	"math"
)

// The checks of step 5's kernels, which read and write dense matrices: each
// panics before the device sees its operand (D2), naming it, as MatMul's checks
// do.

// dense checks that m is one dense rows×cols matrix in its buffer: a Mat
// that span accepts, with N1 = N2 = 1, LD = Cols, and fewer than 2³²
// entries, so that the kernels' 32-bit count of them cannot wrap. A matrix
// with no entry needs no row stride, so any LD passes then.
func dense(what string, m Mat, rows, cols int) {
	m.span(what)
	if m.Rows != rows || m.Cols != cols {
		panic(fmt.Sprintf("gpu: %s is %d×%d, want %d×%d: %v", what, m.Rows, m.Cols, rows, cols, m))
	}
	if m.N1 != 1 || m.N2 != 1 || rows*cols > 0 && m.LD != cols || rows*cols > math.MaxUint32 {
		panic(fmt.Sprintf("gpu: %s is not one dense matrix of fewer than 2³² entries: %v", what, m))
	}
}

// arg is the dense m, which has an entry, as a kernel's argument: its
// Rows·Cols float32s from Off.
func arg(m Mat) argument { return rangeOf(m.Buf, 4*m.Off, 4*m.Rows*m.Cols) }

// overlap says whether the dense a and b share a float32. A matrix with no
// entry shares none.
func overlap(a, b Mat) bool { return meets(a, a.Rows*a.Cols, b, b.Rows*b.Cols) }

// meets says whether the na float32s from a.Off and the nb from b.Off share
// one: they lie in one buffer, neither is empty, and each begins before the
// other ends. MatMul's checks read the spans of its operands so (prepare),
// and the other kernels' their dense matrices (overlap).
func meets(a Mat, na int, b Mat, nb int) bool {
	return a.Buf == b.Buf && na > 0 && nb > 0 && a.Off < b.Off+nb && b.Off < a.Off+na
}

// apart panics if the dense out, which a kernel writes, shares a float32 with
// in, which it reads or writes too: a thread could read what another has
// written, or two threads write one float32.
func apart(outName string, out Mat, inName string, in Mat) {
	if overlap(out, in) {
		panic(fmt.Sprintf("gpu: %s shares float32s with %s: %v and %v", outName, inName, out, in))
	}
}

// named is an operand with its name, for a panic's message.
type named struct {
	name string
	m    Mat
}

// apartAll panics unless each of outs shares no float32 with the other outs
// or with ins (apart).
func apartAll(outs, ins []named) {
	for i, o := range outs {
		for _, x := range outs[i+1:] {
			apart(o.name, o.m, x.name, x.m)
		}
		for _, x := range ins {
			apart(o.name, o.m, x.name, x.m)
		}
	}
}

// apartOrSame is apart, but lets out be in itself: a kernel whose thread
// reads an entry of in and writes the same entry of out may work in place.
func apartOrSame(outName string, out Mat, inName string, in Mat) {
	if out != in {
		apart(outName, out, inName, in)
	}
}

// indices checks that idx is a dense 1×n matrix of uint32s, each below
// limit, and returns them. The kernel reads them as an index into another
// operand, so one past it would read or write past that operand with no
// error (D13). They are the ones that the batch b uploaded there, read from
// the host's side of the upload, since the host may not see the device's; an
// idx that b has not uploaded whole panics.
func indices(b *Batch, what string, idx Mat, n, limit int) []uint32 {
	dense(what, idx, 1, n)
	if n == 0 {
		return nil
	}
	v, ok := b.uploaded(idx)
	if !ok {
		panic(fmt.Sprintf("gpu: %s holds indices that the batch did not upload whole: %v", what, idx))
	}
	for k, x := range v {
		if int(x) >= limit {
			panic(fmt.Sprintf("gpu: %s holds %d at %d, want below %d", what, x, k, limit))
		}
	}
	return v
}

// line is the grid of a kernel of one thread an entry, n of them, in
// threadgroups of group.
func line(n int) (groups, threads [3]int) {
	return [3]int{ceilDiv(n, group), 1, 1}, [3]int{group, 1, 1}
}
