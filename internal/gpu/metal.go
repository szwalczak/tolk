package gpu

import (
	"errors"
	"fmt"
	"os"
	"time"

	"tolk/internal/metal"
)

// Metal behind the seam (device.go): the MSL of the package's kernels, and an
// adapter over internal/metal. Its buffers are Go's memory, which the host
// and the GPU both see, so an upload is a copy within Go's memory before the
// commit, and a download one after the wait.

// metalDevice is the system's GPU. With apart, the copying Metal, it hides its
// buffers from the host, as a card with memory of its own does: then only a
// batch's copies carry numbers across, and one that a pass forgets gives
// wrong numbers on a Mac, where the tests see it (D8 of tasks/12b-cuda.md).
type metalDevice struct {
	*metal.Device
	apart bool
}

// openMetal returns metal.Default's device, the copying one under
// LLM_GPU_COPY=1. Where there is no Metal its error is ErrNoDevice with
// metal.ErrUnsupported (D3 of tasks/10b-gpu.md).
func openMetal() (device, error) {
	d, err := metal.Default()
	if errors.Is(err, metal.ErrUnsupported) {
		return nil, fmt.Errorf("%w: %w", ErrNoDevice, err)
	}
	if err != nil {
		return nil, err
	}
	return metalDevice{d, os.Getenv("LLM_GPU_COPY") == "1"}, nil
}

func (d metalDevice) newMemory(bytes int) memory {
	return metalMemory{d.NewBuffer(bytes), d.apart}
}

// lock gives the copying Metal's mirrors Go's plain memory, which it copies
// within Go's memory as any other.
func (d metalDevice) lock(n int) ([]float32, func(), error) {
	return make([]float32, n), func() {}, nil
}

func (d metalDevice) kernels() (library, tile, error) {
	lib, err := d.Compile(matmulSrc + opsSrc + sumsSrc + rowsSrc + theMetalTile.instance())
	if err != nil {
		return nil, nil, err
	}
	return metalLibrary{lib}, theMetalTile, nil
}

// theMetalTile is the tiled kernel's shape on Metal, chosen by step 4's
// sweep of tiles (TestTileSweep): tiles of 32×32 of C, BK = 16, and 2 SIMD
// groups of 16×32 each. It was the fastest of 114 at a step of M, at a
// window of GPT-2 and at 2048³.
var theMetalTile = metalTile{BM: 32, BN: 32, BK: 16, WM: 2, WN: 1}

// metalTile is the tile of matmul.metal's kernel (derivation 4 of
// tasks/10b-gpu.md): a threadgroup computes a BM×BN tile of C, BK of k at a
// time, with WM×WN SIMD groups, each of which computes (BM/WM)×(BN/WN) of
// the tile in 8×8 matrices.
type metalTile struct{ BM, BN, BK, WM, WN int }

func (t metalTile) size() (bm, bn int) { return t.BM, t.BN }

// threads is the threadgroup's: 32 for each SIMD group.
func (t metalTile) threads() int { return 32 * t.WM * t.WN }

// name is matmul_BMxBNxBK_WMxWN.
func (t metalTile) name() string {
	return fmt.Sprintf("matmul_%dx%dx%d_%dx%d", t.BM, t.BN, t.BK, t.WM, t.WN)
}

// instance is the MSL that instantiates matmul_tiled's template at t under
// t's name. Its variants are function constants, which the pipeline sets.
func (t metalTile) instance() string {
	args := fmt.Sprintf("%d, %d, %d, %d, %d", t.BM, t.BN, t.BK, t.WM, t.WN)
	return fmt.Sprintf("template [[host_name(%q)]] [[kernel]] decltype(matmul_tiled<%s>) matmul_tiled<%s>;\n",
		t.name(), args, args)
}

func (d metalDevice) begin() work { return &metalWork{Batch: d.Begin()} }

// metalMemory is a metal.Buffer, whose view is nil on the copying Metal.
type metalMemory struct {
	*metal.Buffer
	apart bool
}

func (m metalMemory) view() []float32 {
	if m.apart {
		return nil
	}
	return m.Floats()
}

// metalLibrary is a metal.Library, whose pipelines are *metal.Pipelines.
type metalLibrary struct{ *metal.Library }

func (l metalLibrary) pipeline(name string, consts ...uint32) (pipeline, error) {
	p, err := l.Pipeline(name, consts...)
	if err != nil {
		return nil, err // not p, a nil that a pipeline would hide
	}
	return p, nil
}

// metalWork is a metal.Batch and the downloads that wait for its end.
type metalWork struct {
	*metal.Batch
	args  []metal.Arg // a dispatch's, whose memory the next one reuses
	downs []func()
}

func (w *metalWork) upload(dst memory, off int, src []float32) {
	copy(dst.(metalMemory).Floats()[off:][:len(src)], src)
}

func (w *metalWork) uploadIDs(dst memory, off int, src []uint32) {
	copy(dst.(metalMemory).Uint32s()[off:][:len(src)], src)
}

func (w *metalWork) zero(dst memory, off, n int) {
	clear(dst.(metalMemory).Floats()[off:][:n])
}

func (w *metalWork) dispatch(p pipeline, groups, threads [3]int, args []argument) {
	w.args = w.args[:0]
	for _, a := range args {
		if a.buf == nil {
			w.args = append(w.args, metal.Bytes(a.v))
		} else {
			w.args = append(w.args, metal.Buf(a.buf.mem.(metalMemory).Buffer, a.off, a.bytes))
		}
	}
	w.Dispatch(p.(*metal.Pipeline), groups, threads, w.args...)
}

func (w *metalWork) download(dst []float32, src memory, off int) {
	w.downs = append(w.downs, func() { copy(dst, src.(metalMemory).Floats()[off:][:len(dst)]) })
}

func (w *metalWork) end() (time.Duration, error) {
	gpu, err := w.End()
	if err != nil {
		return 0, err
	}
	for _, down := range w.downs {
		down()
	}
	return gpu, nil
}
