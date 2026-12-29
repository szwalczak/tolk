//go:build !purego

package tensor

import "testing"

// archKernels are the kernels of the machine's architecture: matmulAVX here,
// where the processor has AVX2 and FMA, and none where it has not, since the
// assembly would not run there.
var archKernels = avxKernels()

func avxKernels() []matmulKernel {
	if !useAVX {
		return nil
	}
	return []matmulKernel{{"avx", matmulAVX, true}}
}

// TestX86Features: the AVX2 kernel runs only where every bit that it needs is
// set (D5 of tasks/12b-cuda.md), whatever the other bits: with any one of them
// masked, from the six alone or from every bit of the three words, avx2 says
// no, and the Go kernel runs. It also logs this processor's bits, and useAVX
// must be their answer.
func TestX86Features(t *testing.T) {
	needed := x86Features{ecx1: cpuFMA | cpuOSXSAVE | cpuAVX, ebx7: cpuAVX2, xcr0: xcr0SSE | xcr0AVX}
	every := x86Features{^uint32(0), ^uint32(0), ^uint32(0)}
	for _, base := range []x86Features{needed, every} {
		if !base.avx2() {
			t.Errorf("%+v: no AVX2 kernel, though every bit it needs is set", base)
		}
		for _, mask := range []struct {
			name string
			f    x86Features
		}{
			{"FMA", x86Features{ecx1: cpuFMA}},
			{"OSXSAVE", x86Features{ecx1: cpuOSXSAVE}},
			{"AVX", x86Features{ecx1: cpuAVX}},
			{"AVX2", x86Features{ebx7: cpuAVX2}},
			{"the xmm registers saved", x86Features{xcr0: xcr0SSE}},
			{"the ymm registers saved", x86Features{xcr0: xcr0AVX}},
		} {
			f := x86Features{base.ecx1 &^ mask.f.ecx1, base.ebx7 &^ mask.f.ebx7, base.xcr0 &^ mask.f.xcr0}
			if f.avx2() {
				t.Errorf("%+v, without %s: the AVX2 kernel would run", f, mask.name)
			}
		}
	}
	f := readX86()
	t.Logf("this processor: leaf 1's ECX %#08x, leaf 7's EBX %#08x, XCR0 %#x: AVX2 kernel %t", f.ecx1, f.ebx7, f.xcr0, f.avx2())
	if useAVX != f.avx2() {
		t.Errorf("useAVX = %t, but the processor says %t", useAVX, f.avx2())
	}
}

// TestAVXSwitch: useAVX is the kernel's own switch. Off, matmulFast and
// MatMul on every core run the Go kernel, whose bits are matmulNaive's, and
// MatMulFused says false. On, where the processor has AVX2, they run the
// assembly, whose bits are the fused reference's, and MatMulFused says true.
// The first shape has blocks, rows and columns left over, and the second is
// past parallelMin. TestMatMulBits holds that the two ways of rounding differ
// on them.
func TestAVXSwitch(t *testing.T) {
	defer func(on bool) { useAVX = on }(useAVX)
	for _, on := range []bool{false, true} {
		if on && !readX86().avx2() {
			t.Log("no AVX2 and FMA here: the switch is tested off alone")
			continue
		}
		useAVX = on
		if MatMulFused() != on {
			t.Errorf("useAVX %t: MatMulFused says %t", on, !on)
		}
		for _, s := range []matmulShape{{7, 33, 37}, {67, 65, 83}} {
			a, b := s.inputs()
			want := reference(on, a, b, s)
			got := make([]float32, s.m*s.n)
			matmulFast(got, a, b, s.m, s.k, s.n, s.n)
			if differ := bitDiffs(got, want); differ > 0 {
				t.Errorf("useAVX %t, %v: matmulFast: %d of %d elements differ from the reference", on, s, differ, len(want))
			}
			got = MatMul(FromSlice(a, s.m, s.k), FromSlice(b, s.k, s.n)).Data
			if differ := bitDiffs(got, want); differ > 0 {
				t.Errorf("useAVX %t, %v: MatMul: %d of %d elements differ from the reference", on, s, differ, len(want))
			}
		}
	}
}

// TestAVXParts checks the assembly against the fused reference: testAsm,
// with avxBlocks on its 4×16 blocks, avxRows on its 1×16 blocks, here in all m
// rows, and avxCols on all n columns, which then computes every entry. Skips
// where the processor has no AVX2.
func TestAVXParts(t *testing.T) {
	if !useAVX {
		t.Skip("no AVX2 and FMA on this processor")
	}
	testAsm(t, []asmPart{
		{"avxBlocks", func(c, a, b []float32, s matmulShape, ldb int) {
			avxBlocks(c, a, b, s.m/4, s.n/16, s.k, s.n, ldb)
		}, blocksOf},
		{"avxRows", func(c, a, b []float32, s matmulShape, ldb int) {
			avxRows(c, a, b, s.m, s.n/16, s.k, s.n, ldb)
		}, rowsOf},
		{"avxCols", func(c, a, b []float32, s matmulShape, ldb int) {
			avxCols(c, a, b, s.m, s.n, s.k, s.n, ldb)
		}, func(matmulShape, int, int) bool { return true }},
	}, matmulAVX)
}

// TestMatMulAVXPanics: matmulAVXCols checks its buffers and columns before its
// assembly runs (testAsmPanics), on any amd64.
func TestMatMulAVXPanics(t *testing.T) { testAsmPanics(t, matmulAVXCols) }

// TestPackStrip: packStrip copies the 16 columns of each of B's k rows, ldb
// apart, to rows 16 apart, and nothing else; Go's checks stop a buffer too short
// for it. It needs no AVX2.
func TestPackStrip(t *testing.T) {
	const k, ldb = 5, 21
	b := make([]float32, (k-1)*ldb+16)
	for i := range b {
		b[i] = float32(i)
	}
	s := make([]float32, 16*k+1)
	s[16*k] = -1
	packStrip(s, b, k, ldb)
	for p := range k {
		for q := range 16 {
			if got, want := s[16*p+q], b[p*ldb+q]; got != want {
				t.Errorf("s[%d·16 + %d] = %v, want b[%d·%d + %d] = %v", p, q, got, p, ldb, q, want)
			}
		}
	}
	if s[16*k] != -1 {
		t.Errorf("s[16k] = %v: written past the strip", s[16*k])
	}
	for _, c := range []struct {
		name string
		s, b []float32
	}{
		{"s short", s[:16*k-1], b},
		{"b short", s, b[:len(b)-1]},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic", c.name)
				}
			}()
			packStrip(c.s, c.b, k, ldb)
		}()
	}
}

// TestMatMulAVXAllocates: after its first call, matmulAVX packs B's strips into
// buffers that it keeps (strips), and allocates nothing, at a shorter k too.
// Skips where the processor has no AVX2.
func TestMatMulAVXAllocates(t *testing.T) {
	if !useAVX {
		t.Skip("no AVX2 and FMA on this processor")
	}
	long, short := matmulShape{9, 70, 35}, matmulShape{9, 20, 35}
	al, bl := long.inputs()
	as, bs := short.inputs()
	c := make([]float32, long.m*long.n)
	product := func() {
		matmulAVX(c, al, bl, long.m, long.k, long.n, long.n)
		matmulAVX(c, as, bs, short.m, short.k, short.n, short.n)
	}
	if allocs := testing.AllocsPerRun(10, product); allocs != 0 {
		t.Errorf("%v and %v: %v allocations a call, want 0", long, short, allocs)
	}
}

// BenchmarkFMAPeak measures what the FMA units can do, before any kernel is
// judged by it (D14 and derivation 5 of tasks/12b-cuda.md): twelve chains of
// VFMADD231PS on one core, its peak; one chain, whose time per instruction is
// the latency, in ns/FMA; and twelve chains on every thread at once, the
// machine's peak, with two threads to a core sharing its units. GFLOPS count 2
// a lane of each fused multiply-add. Skips where the processor has no AVX2:
//
//	go test -run '^$' -bench FMAPeak ./internal/tensor
func BenchmarkFMAPeak(b *testing.B) {
	if !useAVX {
		b.Skip("no AVX2 and FMA on this processor")
	}
	const rounds = 1 << 16            // 12.6 MFLOP a call, about 0.15 ms at the peak
	const flops = rounds * 12 * 8 * 2 // 12 instructions a round, 8 lanes each
	report := func(b *testing.B) {
		b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
	}
	b.Run("chains=12", func(b *testing.B) {
		for b.Loop() {
			fmaThroughput(rounds)
		}
		report(b)
	})
	b.Run("chains=1", func(b *testing.B) {
		for b.Loop() {
			fmaLatency(rounds)
		}
		report(b)
		b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/(rounds*12), "ns/FMA")
	})
	b.Run("all", func(b *testing.B) {
		b.RunParallel(func(pb *testing.PB) {
			for pb.Next() {
				fmaThroughput(rounds)
			}
		})
		report(b)
	})
}
