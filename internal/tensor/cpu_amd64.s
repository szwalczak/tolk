//go:build !purego

#include "textflag.h"

// What an amd64 processor has, and what it can do (D5 and derivation 5 of
// tasks/12b-cuda.md). The contracts are the comments in cpu_amd64.go.

// func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL	leaf+0(FP), AX
	MOVL	subleaf+4(FP), CX
	CPUID
	MOVL	AX, eax+8(FP)
	MOVL	BX, ebx+12(FP)
	MOVL	CX, ecx+16(FP)
	MOVL	DX, edx+20(FP)
	RET

// func xgetbv() (eax, edx uint32)
TEXT ·xgetbv(SB), NOSPLIT, $0-8
	MOVL	$0, CX // XCR0
	XGETBV
	MOVL	AX, eax+0(FP)
	MOVL	DX, edx+4(FP)
	RET

// ZERO14 sets Y0 to Y13 to 0: the sums, and the two factors Y12 and Y13.
#define ZERO14 \
	VXORPS	Y0, Y0, Y0; VXORPS Y1, Y1, Y1; VXORPS Y2, Y2, Y2; VXORPS Y3, Y3, Y3; \
	VXORPS	Y4, Y4, Y4; VXORPS Y5, Y5, Y5; VXORPS Y6, Y6, Y6; VXORPS Y7, Y7, Y7; \
	VXORPS	Y8, Y8, Y8; VXORPS Y9, Y9, Y9; VXORPS Y10, Y10, Y10; VXORPS Y11, Y11, Y11; \
	VXORPS	Y12, Y12, Y12; VXORPS Y13, Y13, Y13

// FMA(s) is s += Y13·Y12, lane by lane: Go's assembler writes the sources
// first and the destination last.
#define FMA(s) VFMADD231PS Y12, Y13, s

// func fmaThroughput(n int)
TEXT ·fmaThroughput(SB), NOSPLIT, $0-8
	MOVQ	n+0(FP), CX
	ZERO14
	TESTQ	CX, CX
	JZ	done

round: // twelve chains, each one step on
	FMA(Y0); FMA(Y1); FMA(Y2); FMA(Y3); FMA(Y4); FMA(Y5)
	FMA(Y6); FMA(Y7); FMA(Y8); FMA(Y9); FMA(Y10); FMA(Y11)
	DECQ	CX
	JNZ	round

done:
	VZEROUPPER // Go's SSE code would pay for dirty upper halves (derivation 5)
	RET

// func fmaLatency(n int)
TEXT ·fmaLatency(SB), NOSPLIT, $0-8
	MOVQ	n+0(FP), CX
	ZERO14
	TESTQ	CX, CX
	JZ	done

round: // one chain, twelve steps on
	FMA(Y0); FMA(Y0); FMA(Y0); FMA(Y0); FMA(Y0); FMA(Y0)
	FMA(Y0); FMA(Y0); FMA(Y0); FMA(Y0); FMA(Y0); FMA(Y0)
	DECQ	CX
	JNZ	round

done:
	VZEROUPPER
	RET
