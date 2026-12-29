//go:build !purego

package tensor

// What an amd64 processor has, and what it can do, for the AVX2 kernel (D5 and
// derivation 5 of tasks/12b-cuda.md), in assembly of our own (cpu_amd64.s):
// the runtime's internal/cpu knows the same, but it is not ours to import.

// x86Features are the bits of CPUID and XGETBV that the AVX2 kernel asks for:
// leaf 1's ECX, leaf 7's EBX, and XCR0's low half, which says which registers
// the OS saves when it switches threads. A leaf that the processor lacks reads
// 0, and so does XCR0 where the OS has not turned XSAVE on, since XGETBV would
// fault there.
type x86Features struct{ ecx1, ebx7, xcr0 uint32 }

// The bits of x86Features that the kernel needs, from Intel's manual (volume
// 2, CPUID; volume 1, section 13.3 for XCR0). AMD's processors give the same.
const (
	cpuFMA     = 1 << 12 // leaf 1's ECX: VFMADD231PS and the rest of FMA3
	cpuOSXSAVE = 1 << 27 // leaf 1's ECX: the OS has turned XSAVE on, so XGETBV reads XCR0
	cpuAVX     = 1 << 28 // leaf 1's ECX: the ymm registers and VEX's encoding
	cpuAVX2    = 1 << 5  // leaf 7's EBX: AVX2, eight lanes of integers too
	xcr0SSE    = 1 << 1  // the OS saves the xmm registers
	xcr0AVX    = 1 << 2  // and the upper halves of the ymm registers
)

// readX86 asks the processor for its x86Features. Leaf 7 is asked only where
// leaf 0 says it exists, and XCR0 only where OSXSAVE says that XGETBV may run.
func readX86() x86Features {
	var f x86Features
	top, _, _, _ := cpuid(0, 0) // the highest leaf
	if top >= 1 {
		_, _, f.ecx1, _ = cpuid(1, 0)
	}
	if top >= 7 {
		_, f.ebx7, _, _ = cpuid(7, 0)
	}
	if f.ecx1&cpuOSXSAVE != 0 {
		f.xcr0, _ = xgetbv()
	}
	return f
}

// avx2 reports whether the AVX2 kernel can run: the processor has AVX, AVX2
// and FMA, and the OS saves the whole ymm registers, without which a thread
// switch would lose their upper halves.
func (f x86Features) avx2() bool {
	const ecx, xcr0 = cpuFMA | cpuOSXSAVE | cpuAVX, xcr0SSE | xcr0AVX
	return f.ecx1&ecx == ecx && f.ebx7&cpuAVX2 != 0 && f.xcr0&xcr0 == xcr0
}

// cpuid returns the four registers that the instruction CPUID writes for leaf
// and subleaf.
//
//go:noescape
func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)

// xgetbv returns XCR0, the register that says which state the OS saves, in
// two halves. It faults unless OSXSAVE is set.
//
//go:noescape
func xgetbv() (eax, edx uint32)

// fmaThroughput runs n rounds of 12 VFMADD231PS, each on a sum of its own, for
// BenchmarkFMAPeak: 12·8 fused multiply-adds a round, 192 FLOPs. Twelve chains
// are more than a core's two units need to stay busy, the latency of 4 cycles
// (Intel) or 5 (AMD) times two (derivation 5), so the time is the units'
// rate: the core's peak. The sums start from 0 and stay 0, which no unit
// takes longer on. Only on a processor with avx2.
//
//go:noescape
func fmaThroughput(n int)

// fmaLatency runs n rounds of 12 VFMADD231PS on one sum, each waiting for the
// one before: fmaThroughput's work on one chain, whose time is the
// instruction's latency. The ratio of the two is the number of sums that a
// kernel must keep in flight. Only on a processor with avx2.
//
//go:noescape
func fmaLatency(n int)
