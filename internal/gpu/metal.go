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

func (d metalDevice) kernels() (library, tile, error) {
	lib, err := d.Compile(matmulSrc + opsSrc + sumsSrc + rowsSrc + theTile.instance())
	if err != nil {
		return nil, tile{}, err
	}
	return metalLibrary{lib}, theTile, nil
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
