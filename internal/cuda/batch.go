package cuda

import (
	"encoding/binary"
	"fmt"
	"math"
	"reflect"
	"runtime"
	"time"
)

// maxBytes is the most bytes that Bytes takes, as Metal's setBytes does: one
// Go struct serves both devices (D10).
const maxBytes = 4 << 10

// Arg is an argument of a kernel, bound to its parameter of the same place in
// Launch's list: a range of a buffer (Buf), passed as a device pointer, or a
// few bytes of constants (Bytes), passed by value.
type Arg struct {
	buf   *Buffer // the buffer, or nil for constants
	off   int     // the range's offset in buf, in bytes
	bytes []byte  // the constants
}

// Buf is the range of b from offset, length bytes long, as a kernel's
// argument: the device pointer to b's byte offset, 8 bytes. The kernel
// learns no length from it; length is the extent that the caller says the
// kernel reads or writes, which Buf checks against b. Its checks are span's.
func Buf(b *Buffer, offset, length int) Arg {
	span(b, offset, length)
	return Arg{buf: b, off: offset}
}

// span checks the range [offset, offset+n) of the buffer buf, which a copy or
// a kernel reads or writes, and panics, before the driver sees it (D12), at
// a released buffer, at n < 1, at an offset that is negative or not a
// multiple of 4, the alignment of a float32 or a uint32 there, and at a
// range past the buffer.
func span(buf *Buffer, offset, n int) {
	live(buf.ptr, "a buffer used after its Release")
	if n < 1 || offset < 0 || offset > buf.Len()-n {
		panic(fmt.Sprintf("cuda: the range [%d, %d+%d) of a buffer of %d bytes: want 1 byte or more within it", offset, offset, n, buf.Len()))
	}
	if offset%4 != 0 {
		panic(fmt.Sprintf("cuda: an offset of %d bytes, not a multiple of 4", offset))
	}
}

// Bytes is v as a kernel's parameter by value, which the kernel declares as
// a struct or a scalar of the same fields. v is a uint32, an int32 or a
// float32 (CUDA C's unsigned, int and float), or a struct or an array of
// them, or of such structs and arrays. CUDA C lays such a struct out as Go
// does, every field 4 bytes after the one before, and Bytes copies it in that
// order, little-endian, as Metal's Bytes does (D10). It panics, before the
// driver sees it (D12), at a field of another type, whose size or alignment
// could differ in CUDA C, and at a size of 0 or more than 4 KiB.
func Bytes(v any) Arg {
	if t := reflect.TypeOf(v); !fourBytes(t) {
		panic(fmt.Sprintf("cuda: Bytes of %v: want uint32, int32 and float32 fields", t))
	}
	b, _ := binary.Append(nil, binary.LittleEndian, v) // fixed-size, as fourBytes holds: no error
	if len(b) == 0 || len(b) > maxBytes {
		panic(fmt.Sprintf("cuda: Bytes of %d bytes, want 1 to %d", len(b), maxBytes))
	}
	return Arg{bytes: b}
}

// fourBytes says whether Bytes takes a value of type t: a uint32, an int32 or
// a float32, or a struct or an array of values it takes. A nil t, Bytes(nil)'s,
// is not.
func fourBytes(t reflect.Type) bool {
	if t == nil {
		return false
	}
	switch t.Kind() {
	case reflect.Uint32, reflect.Int32, reflect.Float32:
		return true
	case reflect.Array:
		return fourBytes(t.Elem())
	case reflect.Struct:
		for f := range t.Fields() {
			if !fourBytes(f.Type) {
				return false
			}
		}
		return true
	}
	return false
}

// size is the argument's size in bytes, which Launch checks against its
// parameter's: 8 for a device pointer.
func (a Arg) size() int {
	if a.buf != nil {
		return 8
	}
	return len(a.bytes)
}

// layout lays the values of args out in one block for cuLaunchKernel's
// kernelParams, which holds a pointer to each value: a device pointer as 8
// bytes, little-endian, and constants as their bytes. Each value starts at a
// multiple of 8 bytes, so that the driver reads none of them unaligned. It
// returns the block and each value's offset in it.
func layout(args []Arg) (vals []byte, offs []int) {
	for _, a := range args {
		offs = append(offs, len(vals))
		if a.buf != nil {
			vals = binary.LittleEndian.AppendUint64(vals, uint64(a.buf.ptr)+uint64(a.off))
		} else {
			vals = append(vals, a.bytes...)
		}
		for len(vals)%8 != 0 {
			vals = append(vals, 0)
		}
	}
	return vals, offs
}

// Batch is the stream's work from Begin to End, in three stages: uploads and
// zeros, then launches, then downloads (derivation 2). The stream runs it in
// order, each step seeing the writes of the ones before, while the host goes
// on; End waits for it. A batch holds the device from Begin to End, so a
// second batch waits for the first to end, and it holds one OS thread with
// the context current (D6): it is used from the goroutine that began it, and
// ended there, once.
//
// Its calls only enqueue work, so the first error of a batch comes back from
// End: a kernel's fault reaches the host at the next wait, which is End's, or
// a download's into pageable memory, which waits for the work before it.
// After an error the batch enqueues nothing more.
type Batch struct {
	dev   *Device
	stage stage
	steps                // the batch's calls, and the first error of them
	pin   runtime.Pinner // the host's memory of its copies, which the stream reads or writes until End
}

// stage is how far a batch has come.
type stage int

const (
	uploading stage = iota
	launching
	downloading
	ended
)

// String names a call of the stage s, for a panic's message.
func (s stage) String() string {
	return [...]string{"an upload", "a launch", "a download", "End"}[s]
}

// enter moves b on to the stage s of a call, or panics, before the driver
// sees the call: after End, and for an upload after a launch or a download,
// or a launch after a download. A download needs no launch before it: at
// this layer it copies whatever the buffer holds, an earlier batch's results
// too.
func (b *Batch) enter(s stage) {
	switch {
	case b.stage == ended:
		panic("cuda: a batch used after its End")
	case s < b.stage:
		panic(fmt.Sprintf("cuda: %v after %v of the batch", s, b.stage))
	}
	b.stage = s
}

// Begin begins a batch: it waits for the batch before it to end, locks the
// goroutine to its OS thread, makes the context current there, and records
// the event of the batch's start on the stream. End must follow, on the same
// goroutine.
func (d *Device) Begin() *Batch {
	d.batch.Lock()
	runtime.LockOSThread()
	b := &Batch{dev: d, steps: steps{f: d.fn}}
	b.do(cuCtxSetCurrent, d.ctx)
	b.do(cuEventRecord, d.start, d.stream)
	return b
}

// upload enqueues the copy of src into dst at offset, in bytes, before the
// batch's first launch (cuMemcpyHtoDAsync_v2). src is pinned until End: the
// stream reads it when it reaches the copy, so it must not change before
// End. Its checks are span's.
func upload[T float32 | uint32](b *Batch, dst *Buffer, offset int, src []T) {
	b.enter(uploading)
	span(dst, offset, 4*len(src))
	b.do(cuMemcpyHtoDAsync, dst.ptr+uintptr(offset), addr(&b.pin, &src[0]), uintptr(4*len(src)), b.dev.stream)
}

// Upload copies src into dst at offset, in bytes, as upload does.
func (b *Batch) Upload(dst *Buffer, offset int, src []float32) { upload(b, dst, offset, src) }

// UploadIDs copies src into dst at offset, in bytes, as upload does.
func (b *Batch) UploadIDs(dst *Buffer, offset int, src []uint32) { upload(b, dst, offset, src) }

// Zero sets n bytes of dst at offset to 0, in the stage of the uploads
// (cuMemsetD8Async). Its checks are span's.
func (b *Batch) Zero(dst *Buffer, offset, n int) {
	b.enter(uploading)
	span(dst, offset, n)
	b.do(cuMemsetD8Async, dst.ptr+uintptr(offset), 0, uintptr(n), b.dev.stream)
}

// Launch enqueues the kernel k on a grid of grid blocks of block threads,
// in up to three dimensions, with args bound to its parameters in order. The
// grid covers whole blocks, so a kernel bounds its own indices. The kernel
// runs after the uploads and the launches before it.
//
// It panics, before the driver sees them (D12):
//   - after a download or End;
//   - at a kernel whose module is released, or a buffer that is;
//   - at a dimension of the grid or the block below 1;
//   - at a block past the card's in a dimension, or past the kernel's
//     MaxThreads in all three: each is checked first, so that their product
//     cannot overflow;
//   - at a grid past the card's in a dimension: 2³¹−1 in x, 65,535 in y and z
//     on every card since 3.0;
//   - at arguments that do not match the kernel's Params (D11): their number,
//     or one's size.
func (b *Batch) Launch(k *Kernel, grid, block [3]int, args ...Arg) {
	b.enter(launching)
	live(k.mod.mod, "a kernel of a released module")
	if min(grid[0], grid[1], grid[2], block[0], block[1], block[2]) < 1 {
		panic(fmt.Sprintf("cuda: a launch of %v blocks of %v threads: every dimension must be 1 or more", grid, block))
	}
	lim := b.dev.limits
	for i := range 3 {
		if block[i] > lim.Block[i] {
			panic(fmt.Sprintf("cuda: blocks of %v threads, past the card's %v", block, lim.Block))
		}
		if grid[i] > lim.Grid[i] {
			panic(fmt.Sprintf("cuda: a grid of %v blocks, past the card's %v", grid, lim.Grid))
		}
	}
	if block[0]*block[1]*block[2] > k.MaxThreads {
		panic(fmt.Sprintf("cuda: blocks of %v threads for %s, more than its %d", block, k.Name, k.MaxThreads))
	}
	if len(args) != len(k.Params) {
		panic(fmt.Sprintf("cuda: %d arguments to %s, which has %d parameters", len(args), k.Name, len(k.Params)))
	}
	for i, a := range args {
		switch {
		case a.buf != nil:
			live(a.buf.ptr, "a buffer used after its Release")
		case len(a.bytes) == 0:
			panic("cuda: an argument that neither Buf nor Bytes made")
		}
		if a.size() != k.Params[i] {
			panic(fmt.Sprintf("cuda: argument %d of %s has %d bytes, its parameter %d", i, k.Name, a.size(), k.Params[i]))
		}
	}
	var pin runtime.Pinner // the driver copies the values before cuLaunchKernel returns (derivation 1)
	defer pin.Unpin()
	var params uintptr
	if len(args) > 0 {
		vals, offs := layout(args)
		base := addr(&pin, &vals[0])
		ptrs := make([]uintptr, len(args))
		for i, o := range offs {
			ptrs[i] = base + uintptr(o)
		}
		params = addr(&pin, &ptrs[0])
	}
	b.do(cuLaunchKernel, k.fn,
		uintptr(grid[0]), uintptr(grid[1]), uintptr(grid[2]),
		uintptr(block[0]), uintptr(block[1]), uintptr(block[2]),
		0, b.dev.stream, params, 0)
}

// Download enqueues the copy of len(dst) float32s of src at offset, in
// bytes, into dst (cuMemcpyDtoHAsync_v2), after the batch's launches. dst
// holds them once End returns, and the host must not touch it before. Its
// checks are span's.
func (b *Batch) Download(dst []float32, src *Buffer, offset int) {
	b.enter(downloading)
	span(src, offset, 4*len(dst))
	b.do(cuMemcpyDtoHAsync, addr(&b.pin, &dst[0]), src.ptr+uintptr(offset), uintptr(4*len(dst)), b.dev.stream)
}

// End records the event of the batch's end, waits for the stream to reach
// it, and returns the GPU's time between the two events
// (cuEventElapsedTime_v2, in steps of about half a microsecond), with the
// batch's first error. Then the host sees every write of the batch's
// downloads. It waits even after an error, since the stream may still be
// copying the host's memory that the batch pinned. It unpins that memory,
// unlocks the thread and lets the next batch begin. The batch cannot be used
// again: End panics the second time, as every call does after it.
func (b *Batch) End() (time.Duration, error) {
	b.enter(ended)
	d := b.dev
	defer d.batch.Unlock()
	defer runtime.UnlockOSThread()
	defer b.pin.Unpin()
	b.do(cuEventRecord, d.stop, d.stream)
	if err := d.fn.do(cuStreamSynchronize, d.stream); b.err == nil {
		b.err = err
	}
	if b.err != nil {
		return 0, b.err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	ms := new(float32)
	if err := d.fn.do(cuEventElapsedTime, addr(&pin, ms), d.start, d.stop); err != nil {
		return 0, err
	}
	return time.Duration(math.Round(float64(*ms) * 1e6)), nil
}
