//go:build !purego

#include "textflag.h"

// The AVX2 kernel of matmulAVX (D5 and derivation 5 of tasks/12b-cuda.md), in
// the structure of NEON's (matmul_arm64.s): avxBlocks computes the 4×16 blocks
// of C, avxRows the 1×16 blocks of the rows left over, and avxCols the columns
// left over, one entry at a time. Their contracts are their comments in
// matmul_amd64.go.
//
// Go's assembler writes an instruction's operands sources first, destination
// last, the reverse of Intel's manual: VFMADD231PS Y8, Y10, Y0 is
// Y0 += Y10·Y8, lane by lane, each lane one fused multiply-add, rounded once.
// A memory operand stands first: VBROADCASTSS (DX), Y10 fills the eight lanes
// of Y10 with the float32 at DX.
//
// Registers of avxBlocks:
//
//	DI   c[i, 0], the panel's first row in C       SI   a[i, 0], in A
//	R8   panels left                               AX   blocks left in the panel
//	BX   c[i, j]                                   CX   b[0, j]
//	DX   a[i, p]          R9   a[i+2, p]           R10  b[p, j]
//	R11  groups of four steps left, then single steps left, then 4n while the
//	     sums are stored
//	R12  4k, the bytes of a row of A               R13  4·ldb, from a row of B to the next
//	Y0–Y7    the sums: Y(2r) holds c[i+r, j … j+7] and Y(2r+1) c[i+r, j+8 … j+15]
//	Y8, Y9   b[p, j … j+7] and b[p, j+8 … j+15]
//	Y10      a[i+r, p] in every lane
//
// a[i+1, p] and a[i+3, p] are R12 bytes past DX and R9. That is all twelve
// registers that are free: BP is the frame pointer, and R14 and R15 are the
// g register and the base of a dynamically linked global, which Go's code
// expects as they were. So what a loop needs again of the arguments (b,
// blocks, k and n) is read from the frame. Y15, which Go's code expects to be
// 0, is not touched either.
//
// avxRows keeps the registers for r = 0 alone: DI and SI are row i of C and of
// A, R8 counts rows, and the sums are Y0 and Y1. avxCols keeps them for one
// entry: AX counts columns, the sum is X0, and X1 and X2 are a[i, p] and
// b[p, j]. b[p, j] has a load of its own, though VFMADD231SS could read it
// from memory: QEMU 10.2, which runs this kernel on the Mac, reads 16 bytes
// there where Intel's manual says 4, and so faults on a B that ends within 12
// bytes of a page that cannot be read (TestMatMulKernelsInBounds). One chain of
// fused multiply-adds waits 4 cycles a step anyway, so the load costs nothing.

// ROW(a, s0, s1) adds a step to the two sums of a row: a[i+r, p] from the
// address a, in every lane of Y10, times b[p, j … j+15] in Y8 and Y9:
//
//	s0 += Y8·a,  s1 += Y9·a
#define ROW(a, s0, s1) \
	VBROADCASTSS	a, Y10; \
	VFMADD231PS	Y8, Y10, s0; \
	VFMADD231PS	Y9, Y10, s1

// LOADB(b0, b8) loads b[p, j … j+15] into Y8 and Y9 from the addresses b0 and
// b8, 32 bytes apart.
#define LOADB(b0, b8) VMOVUPS b0, Y8; VMOVUPS b8, Y9

// STEP(b0, b8, a0, a1, a2, a3) is one step p of a 4×16 block: the row of B at
// b0 and b8, times a[i+r, p] at a0, a1, a2 and a3, added to the 8 sums.
#define STEP(b0, b8, a0, a1, a2, a3) \
	LOADB(b0, b8); ROW(a0, Y0, Y1); ROW(a1, Y2, Y3); ROW(a2, Y4, Y5); ROW(a3, Y6, Y7)

// RSTEP(b0, b8, a) is one step p of a 1×16 block: STEP for row i alone.
#define RSTEP(b0, b8, a) LOADB(b0, b8); ROW(a, Y0, Y1)

// func avxBlocks(c, a, b []float32, panels, blocks, k, n, ldb int)
TEXT ·avxBlocks(SB), NOSPLIT, $0-112
	MOVQ	c_base+0(FP), DI
	MOVQ	a_base+24(FP), SI
	MOVQ	panels+72(FP), R8
	MOVQ	k+88(FP), R12
	SHLQ	$2, R12
	MOVQ	ldb+104(FP), R13
	SHLQ	$2, R13
	TESTQ	R8, R8
	JZ	done
	CMPQ	blocks+80(FP), $0
	JEQ	done

panel: // rows i … i+3, from j = 0
	MOVQ	DI, BX
	MOVQ	b_base+48(FP), CX
	MOVQ	blocks+80(FP), AX

block: // the 4×16 block at (i, j): its 8 sums start from 0
	VXORPS	Y0, Y0, Y0
	VXORPS	Y1, Y1, Y1
	VXORPS	Y2, Y2, Y2
	VXORPS	Y3, Y3, Y3
	VXORPS	Y4, Y4, Y4
	VXORPS	Y5, Y5, Y5
	VXORPS	Y6, Y6, Y6
	VXORPS	Y7, Y7, Y7
	MOVQ	SI, DX
	LEAQ	(SI)(R12*2), R9
	MOVQ	CX, R10
	MOVQ	k+88(FP), R11
	SHRQ	$2, R11 // k/4 groups of four steps
	JZ	single

group: // p … p+3, the rows of A read at four offsets, B's two rows at a time
	STEP((R10), 32(R10), (DX), (DX)(R12*1), (R9), (R9)(R12*1))
	STEP((R10)(R13*1), 32(R10)(R13*1), 4(DX), 4(DX)(R12*1), 4(R9), 4(R9)(R12*1))
	LEAQ	(R10)(R13*2), R10 // b[p+2, j]
	STEP((R10), 32(R10), 8(DX), 8(DX)(R12*1), 8(R9), 8(R9)(R12*1))
	STEP((R10)(R13*1), 32(R10)(R13*1), 12(DX), 12(DX)(R12*1), 12(R9), 12(R9)(R12*1))
	LEAQ	(R10)(R13*2), R10 // b[p+4, j]
	ADDQ	$16, DX // a[i, p+4]
	ADDQ	$16, R9
	DECQ	R11
	JNZ	group

single:
	MOVQ	k+88(FP), R11
	ANDQ	$3, R11 // then k%4 single steps; with k = 0 the sums stay 0
	JZ	store

step: // p, as the first step of a group
	STEP((R10), 32(R10), (DX), (DX)(R12*1), (R9), (R9)(R12*1))
	ADDQ	R13, R10 // b[p+1, j]
	ADDQ	$4, DX   // a[i, p+1]
	ADDQ	$4, R9
	DECQ	R11
	JNZ	step

store: // the block's four rows of 16 sums into C
	MOVQ	n+96(FP), R11
	SHLQ	$2, R11 // 4n, the bytes of a row of C
	VMOVUPS	Y0, (BX)
	VMOVUPS	Y1, 32(BX)
	VMOVUPS	Y2, (BX)(R11*1)
	VMOVUPS	Y3, 32(BX)(R11*1)
	LEAQ	(BX)(R11*2), R10 // c[i+2, j]
	VMOVUPS	Y4, (R10)
	VMOVUPS	Y5, 32(R10)
	VMOVUPS	Y6, (R10)(R11*1)
	VMOVUPS	Y7, 32(R10)(R11*1)
	ADDQ	$64, BX // the next block: 16 columns on
	ADDQ	$64, CX
	DECQ	AX
	JNZ	block

	SHLQ	$2, R11 // 16n: the next panel, 4 rows down in C
	ADDQ	R11, DI
	LEAQ	(SI)(R12*4), SI // and in A
	DECQ	R8
	JNZ	panel

done:
	VZEROUPPER // Go's SSE code would pay for dirty upper halves (derivation 5)
	RET

// func avxRows(c, a, b []float32, rows, blocks, k, n, ldb int)
TEXT ·avxRows(SB), NOSPLIT, $0-112
	MOVQ	c_base+0(FP), DI
	MOVQ	a_base+24(FP), SI
	MOVQ	rows+72(FP), R8
	MOVQ	k+88(FP), R12
	SHLQ	$2, R12
	MOVQ	ldb+104(FP), R13
	SHLQ	$2, R13
	TESTQ	R8, R8
	JZ	done
	CMPQ	blocks+80(FP), $0
	JEQ	done

row: // row i, from j = 0
	MOVQ	DI, BX
	MOVQ	b_base+48(FP), CX
	MOVQ	blocks+80(FP), AX

block: // the 1×16 block at (i, j): its 2 sums start from 0
	VXORPS	Y0, Y0, Y0
	VXORPS	Y1, Y1, Y1
	MOVQ	SI, DX
	MOVQ	CX, R10
	MOVQ	k+88(FP), R11
	SHRQ	$2, R11 // k/4 groups of four steps
	JZ	single

group: // p … p+3
	RSTEP((R10), 32(R10), (DX))
	RSTEP((R10)(R13*1), 32(R10)(R13*1), 4(DX))
	LEAQ	(R10)(R13*2), R10 // b[p+2, j]
	RSTEP((R10), 32(R10), 8(DX))
	RSTEP((R10)(R13*1), 32(R10)(R13*1), 12(DX))
	LEAQ	(R10)(R13*2), R10 // b[p+4, j]
	ADDQ	$16, DX // a[i, p+4]
	DECQ	R11
	JNZ	group

single:
	MOVQ	k+88(FP), R11
	ANDQ	$3, R11 // then k%4 single steps; with k = 0 the sums stay 0
	JZ	store

step: // p
	RSTEP((R10), 32(R10), (DX))
	ADDQ	R13, R10 // b[p+1, j]
	ADDQ	$4, DX   // a[i, p+1]
	DECQ	R11
	JNZ	step

store: // the block's 16 sums into row i of C
	VMOVUPS	Y0, (BX)
	VMOVUPS	Y1, 32(BX)
	ADDQ	$64, BX // the next block: 16 columns on
	ADDQ	$64, CX
	DECQ	AX
	JNZ	block

	MOVQ	n+96(FP), R11
	SHLQ	$2, R11 // 4n: the next row, in C
	ADDQ	R11, DI
	ADDQ	R12, SI // and in A
	DECQ	R8
	JNZ	row

done:
	VZEROUPPER
	RET

// func avxCols(c, a, b []float32, rows, cols, k, n, ldb int)
TEXT ·avxCols(SB), NOSPLIT, $0-112
	MOVQ	c_base+0(FP), DI
	MOVQ	a_base+24(FP), SI
	MOVQ	rows+72(FP), R8
	MOVQ	k+88(FP), R12
	SHLQ	$2, R12
	MOVQ	ldb+104(FP), R13
	SHLQ	$2, R13
	TESTQ	R8, R8
	JZ	done
	CMPQ	cols+80(FP), $0
	JEQ	done

row: // row i, from j = 0
	MOVQ	DI, BX
	MOVQ	b_base+48(FP), CX
	MOVQ	cols+80(FP), AX

col: // c[i, j], its sum from 0
	VXORPS	X0, X0, X0
	MOVQ	SI, DX
	MOVQ	CX, R10
	MOVQ	k+88(FP), R11
	TESTQ	R11, R11 // with k = 0 the sum stays 0
	JZ	store

step: // p
	VMOVSS	(DX), X1           // a[i, p]
	VMOVSS	(R10), X2          // b[p, j]: see the top of the file
	VFMADD231SS	X2, X1, X0 // X0 += a[i, p]·b[p, j], rounded once
	ADDQ	$4, DX   // a[i, p+1]
	ADDQ	R13, R10 // b[p+1, j]
	DECQ	R11
	JNZ	step

store:
	VMOVSS	X0, (BX)
	ADDQ	$4, BX // the next column
	ADDQ	$4, CX
	DECQ	AX
	JNZ	col

	MOVQ	n+96(FP), R11
	SHLQ	$2, R11 // 4n: the next row, in C
	ADDQ	R11, DI
	ADDQ	R12, SI // and in A
	DECQ	R8
	JNZ	row

done:
	VZEROUPPER
	RET
