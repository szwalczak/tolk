package gpu

import (
	"fmt"
	"strings"
	"time"

	"tolk/internal/cuda"
)

// CUDA behind the seam (device.go, D8 of tasks/12b-cuda.md): the CUDA C of
// the package's kernels, and an adapter over internal/cuda. Its buffers are
// the card's memory, which the host does not see, so a batch's copies are
// the only way across, as on the copying Metal. A copy and a launch go on the
// card's one stream in the batch's order, which End waits for.

// openCUDA returns card 0 of cuda.Default, where there is no Metal for the
// reason noMetal. Every error of cuda.Default is ErrNoDevice's too, after
// noMetal: a machine without NVIDIA's driver, a card or NVRTC has no GPU that
// this build reaches, and tests then skip, or fail under LLM_GPU_REQUIRED=1
// (D12 there).
func openCUDA(noMetal error) (device, error) {
	d, err := cuda.Default()
	if err != nil {
		return nil, fmt.Errorf("%w; %w", noMetal, err)
	}
	return cudaDevice{d}, nil
}

// cudaDevice is card 0 and its primary context.
type cudaDevice struct{ *cuda.Device }

// MaxBuffer is the card's memory: the driver makes a buffer of any size that
// it has free.
func (d cudaDevice) MaxBuffer() int {
	_, total := d.Memory()
	return total
}

// MaxWorkingSet is the card's memory too. Step 7 of tasks/12b-cuda.md sets a
// pass against what is free (D9 there).
func (d cudaDevice) MaxWorkingSet() int { return d.MaxBuffer() }

// Allocated is the card's memory less what is free: this process's buffers,
// its context, and any other process's.
func (d cudaDevice) Allocated() int {
	free, total := d.Memory()
	return total - free
}

// newMemory panics where the card has not the bytes free, with the driver's
// error, as Metal panics past its MaxBuffer.
func (d cudaDevice) newMemory(bytes int) memory {
	b, err := d.NewBuffer(bytes)
	if err != nil {
		panic(fmt.Sprintf("gpu: a buffer of %d bytes on %s: %v", bytes, d.Name(), err))
	}
	return cudaMemory{b}
}

// lock page-locks the host's side of a mirror (D9 of tasks/12b-cuda.md),
// which the card then copies by DMA without a staging copy: step 4 measured
// 6.3 to 6.6 GB/s for copies of page-locked memory at 512 MiB, against 4.0
// to 4.8 for pageable, so GPT-2's 498 MB of weights go up in about 80 ms,
// not 104 to 125.
func (d cudaDevice) lock(n int) ([]float32, func(), error) {
	l, err := d.Lock(4 * n)
	if err != nil {
		return nil, nil, err
	}
	return l.Floats(), l.Unlock, nil
}

func (d cudaDevice) kernels() (library, tile, error) {
	lib, err := d.compile(cudaSource(theCUDATile))
	if err != nil {
		return nil, nil, err
	}
	return lib, theCUDATile, nil
}

// cudaSource is the CUDA C of the package's kernels, one module (D10 of
// tasks/12b-cuda.md): matmul.cu with the instances of the tile t, then
// ops.cu, sums.cu and rows.cu, after the one number they take from Go,
// maxSums, the length of col_sums' table of jobs. Each file names itself by a
// #line, by which NVRTC's log names a place.
func cudaSource(t cudaTile) string {
	return fmt.Sprintf("#define MAX_SUMS %d\n", maxSums) + matmulCU + t.instance() + opsCU + sumsCU + rowsCU
}

// compile compiles the CUDA C src into a library (cuda.Device.Compile).
func (d cudaDevice) compile(src string) (*cudaLibrary, error) {
	m, err := d.Compile(src)
	if err != nil {
		return nil, err
	}
	return &cudaLibrary{mod: m, warp: d.Limits().Warp, refs: 1}, nil
}

func (d cudaDevice) begin() work { return &cudaWork{Batch: d.Begin()} }

// cudaMemory is a cuda.Buffer, which the host never sees.
type cudaMemory struct{ *cuda.Buffer }

func (m cudaMemory) view() []float32 { return nil }

// cudaLibrary is a module of CUDA C. A module's kernels go with it, where a
// Metal pipeline outlives its library: so the module is unloaded once the
// library and every pipeline made of it are released. The Context's
// pipelines never are, so its module stays. A library and its pipelines are
// made and released on one goroutine, as open and the tests do.
type cudaLibrary struct {
	mod      *cuda.Module
	warp     int  // the card's
	refs     int  // the library and its pipelines not yet released
	released bool // the library itself
}

// pipeline is the kernel named by name and consts (cudaKernel), which the
// source compiled the instances of.
func (l *cudaLibrary) pipeline(name string, consts ...uint32) (pipeline, error) {
	k, err := l.mod.Kernel(cudaKernel(name, consts...))
	if err != nil {
		return nil, err
	}
	l.refs++
	return &cudaPipeline{k: k, name: name, warp: l.warp, lib: l}, nil
}

// Release gives up the library, and the module with it if no pipeline of it
// is left. It panics the second time.
func (l *cudaLibrary) Release() {
	if l.released {
		panic("gpu: a CUDA library released twice")
	}
	l.released = true
	l.unref()
}

// unref drops one of the module's holders, and unloads it after the last.
func (l *cudaLibrary) unref() {
	if l.refs--; l.refs == 0 {
		l.mod.Release()
	}
}

// cudaKernel is the name of the C kernel of name at the constants consts, as
// Metal's function constants specialize a pipeline: name and each constant
// after an underscore, matmul_64x128x16_8x8_1_0_0. A template's instance is
// such a kernel of C linkage, which the driver finds by its plain name.
func cudaKernel(name string, consts ...uint32) string {
	var b strings.Builder
	b.WriteString(name)
	for _, c := range consts {
		fmt.Fprintf(&b, "_%d", c)
	}
	return b.String()
}

// cudaPipeline is a kernel of a module: named, as a profile groups the
// dispatches, without its constants, as Metal's pipelines are.
type cudaPipeline struct {
	k        *cuda.Kernel
	name     string
	warp     int
	lib      *cudaLibrary
	released bool
}

func (p *cudaPipeline) Name() string    { return p.name }
func (p *cudaPipeline) Width() int      { return p.warp }
func (p *cudaPipeline) MaxThreads() int { return p.k.MaxThreads }

// Release gives up the pipeline, and its module after the library and the
// module's last other pipeline. It panics the second time.
func (p *cudaPipeline) Release() {
	if p.released {
		panic("gpu: a CUDA pipeline released twice")
	}
	p.released = true
	p.lib.unref()
}

// cudaWork is a cuda.Batch. Its offsets count bytes where the seam's count
// float32s.
type cudaWork struct {
	*cuda.Batch
	args []cuda.Arg // a launch's, whose memory the next one reuses
}

func (w *cudaWork) upload(dst memory, off int, src []float32) {
	w.Upload(dst.(cudaMemory).Buffer, 4*off, src)
}

func (w *cudaWork) uploadIDs(dst memory, off int, src []uint32) {
	w.UploadIDs(dst.(cudaMemory).Buffer, 4*off, src)
}

func (w *cudaWork) zero(dst memory, off, n int) { w.Zero(dst.(cudaMemory).Buffer, 4*off, 4*n) }

// dispatch launches p on a grid of groups blocks of threads threads: a
// threadgroup is a block, and a dispatch's grid of groups a launch's grid.
func (w *cudaWork) dispatch(p pipeline, groups, threads [3]int, args []argument) {
	w.args = w.args[:0]
	for _, a := range args {
		if a.buf == nil {
			w.args = append(w.args, cuda.Bytes(a.v))
		} else {
			w.args = append(w.args, cuda.Buf(a.buf.mem.(cudaMemory).Buffer, a.off, a.bytes))
		}
	}
	w.Launch(p.(*cudaPipeline).k, groups, threads, w.args...)
}

func (w *cudaWork) download(dst []float32, src memory, off int) {
	w.Download(dst, src.(cudaMemory).Buffer, 4*off)
}

func (w *cudaWork) end() (time.Duration, error) { return w.End() }

// theCUDATile is the tiled kernel's shape on CUDA, chosen by step 5's sweep
// of tiles (TestTileSweep) on a T4: tiles of 64×128 of C, BK = 16, and 8×8
// of it a thread, 128 threads a block, 132–168 registers by variant and no
// spills. Of 108, it and 128×64×16 were the best at a step of M, at a window
// of GPT-2 and at 2048³, within the noise of the card's clock of each other,
// at its boost and under its power cap. At 2048³ it does 4.2 TFLOPS under
// load, 53% of the card's peak.
var theCUDATile = cudaTile{BM: 64, BN: 128, BK: 16, TM: 8, TN: 8}

// cudaTile is the tile of matmul.cu's kernel (derivation 7 of
// tasks/12b-cuda.md): a block computes a BM×BN tile of C, BK of k at a time,
// with (BM/TM)·(BN/TN) threads, each of which computes TM×TN entries of the
// tile from registers.
type cudaTile struct{ BM, BN, BK, TM, TN int }

func (t cudaTile) size() (bm, bn int) { return t.BM, t.BN }
func (t cudaTile) threads() int       { return t.BM / t.TM * (t.BN / t.TN) }

// name is matmul_BMxBNxBK_TMxTN.
func (t cudaTile) name() string {
	return fmt.Sprintf("matmul_%dx%dx%d_%dx%d", t.BM, t.BN, t.BK, t.TM, t.TN)
}

// instance is the CUDA C of t's eight kernels, one for each variant TA, TB
// and BF16 in newTiled's order, named by cudaKernel: matmul_tiled's template
// at t and the variant, called from a kernel of C linkage. Each has launch
// bounds of t's threads, so that the compiler keeps its registers within what
// a block of them may use, and spills the rest to local memory; past 1,024
// threads, the most of a block, it has none, and the driver's MaxThreads
// then refuses the tile (newTiled). A #line names the tile in NVRTC's log.
func (t cudaTile) instance() string {
	var b strings.Builder
	fmt.Fprintf(&b, "#line 1 %q\n", t.name())
	bounds := ""
	if t.threads() <= 1024 {
		bounds = fmt.Sprintf("__launch_bounds__(%d) ", t.threads())
	}
	for i := range uint32(8) {
		ta, tb, bf := i&1, i>>1&1, i>>2
		fmt.Fprintf(&b, "extern \"C\" __global__ void %s%s(const float *__restrict__ a, const float *__restrict__ b, "+
			"float *__restrict__ c, MatMulParams p) { matmul_tiled<%d, %d, %d, %d, %d, %d, %d, %d>(a, b, c, p); }\n",
			bounds, cudaKernel(t.name(), ta, tb, bf), t.BM, t.BN, t.BK, t.TM, t.TN, ta, tb, bf)
	}
	return b.String()
}
