package metal

import (
	"encoding/binary"
	"fmt"
	"reflect"
	"time"
)

// Batch is one command buffer and its compute encoder (D9): dispatches
// recorded by Dispatch and run by End, in order, each seeing the writes of
// the ones before (derivation 3). It lives inside one autorelease pool's
// scope, on one locked OS thread (D4): the command buffer and the encoder are
// autoreleased, and the scope's pop at End releases them. So a batch is used
// from the goroutine that began it, and ended there, once.
type Batch struct {
	cb    id        // the MTLCommandBuffer, autoreleased into scope's pool; 0 once ended
	enc   id        // its MTLComputeCommandEncoder, a serial one, autoreleased too
	scope pool      // pushed by Begin, popped by End
	keep  []*Buffer // the buffers of its dispatches, whose memory the GPU uses until End
}

var (
	selCommandBuffer           = newSel("commandBuffer", aQueue)
	selComputeCommandEncoder   = newSel("computeCommandEncoder", aCommandBuffer)
	selCommit                  = newSel("commit", aCommandBuffer)
	selWaitUntilCompleted      = newSel("waitUntilCompleted", aCommandBuffer)
	selStatus                  = newSel("status", aCommandBuffer)
	selError                   = newSel("error", aCommandBuffer)
	selSetComputePipelineState = newSel("setComputePipelineState:", anEncoder)
	selSetBufferOffsetAtIndex  = newSel("setBuffer:offset:atIndex:", anEncoder)
	selSetBytesLengthAtIndex   = newSel("setBytes:length:atIndex:", anEncoder)
	selDispatchThreadgroups    = newSel("dispatchThreadgroups:threadsPerThreadgroup:", anEncoder)
	selEndEncoding             = newSel("endEncoding", anEncoder)
)

// statusCompleted is MTLCommandBufferStatusCompleted: a command buffer that
// ran to its end with no error. Any other status after the wait is an error
// (MTLCommandBufferStatusError, 5).
const statusCompleted = 4

// The limits of a dispatch's arguments, from Metal's feature set tables:
// a kernel's argument table has 31 entries, and setBytes takes at most
// 4 KiB.
const (
	maxArgs  = 31
	maxBytes = 4 << 10
)

// Arg is an argument of a kernel, bound at the index of its place in
// Dispatch's list: a range of a buffer (Buf), or a few bytes of constants
// (Bytes).
type Arg struct {
	buf   *Buffer // the buffer, or nil for constants
	off   int     // the range's offset in buf, in bytes
	bytes []byte  // the constants, copied at encoding
}

// Buf is the range of b from offset, length bytes long, as a kernel's
// argument: a device pointer to b's byte offset. The kernel learns no length
// from it; length is the extent that the caller says the kernel reads or
// writes, which Buf checks against b. It panics, before Metal sees them (D2),
// unless 0 ≤ offset, 1 ≤ length and offset + length ≤ b.Len(), and unless
// offset is a multiple of 4, the alignment of a float32 or a uint32 that the
// kernel reads there.
func Buf(b *Buffer, offset, length int) Arg {
	if offset < 0 || length < 1 || offset > b.Len()-length {
		panic(fmt.Sprintf("metal: the range [%d, %d+%d) past a buffer of %d bytes", offset, offset, length, b.Len()))
	}
	if offset%4 != 0 {
		panic(fmt.Sprintf("metal: an offset of %d bytes, not a multiple of 4", offset))
	}
	return Arg{buf: b, off: offset}
}

// Bytes is v as a kernel's constants, copied into the command buffer at
// encoding (setBytes), which the kernel reads as `constant T &`. v is a
// uint32, an int32 or a float32 (MSL's uint, int and float), or a struct or
// an array of them, or of such structs and arrays. MSL lays such a struct out
// as Go does, with every field 4 bytes after the one before, and Bytes copies
// it in that order, little-endian. It panics, before Metal sees it (D2), at a
// field of another type, whose size or alignment could differ in MSL, and at
// a size of 0 or more than 4 KiB.
func Bytes(v any) Arg {
	if t := reflect.TypeOf(v); !fourBytes(t) {
		panic(fmt.Sprintf("metal: Bytes of %v: want uint32, int32 and float32 fields", t))
	}
	b, _ := binary.Append(nil, binary.LittleEndian, v) // fixed-size, as fourBytes holds: no error
	if len(b) == 0 || len(b) > maxBytes {
		panic(fmt.Sprintf("metal: Bytes of %d bytes, want 1 to %d", len(b), maxBytes))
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

// Begin begins a batch: it locks the goroutine to its OS thread, pushes an
// autorelease pool there, and makes a command buffer of the device's queue
// and its compute encoder, a serial one. End must follow, on the same
// goroutine.
func (d *Device) Begin() *Batch {
	scope := pushPool()
	cb := id(send(d.queue, selCommandBuffer))
	return &Batch{cb: cb, enc: id(send(cb, selComputeCommandEncoder)), scope: scope}
}

// Dispatch records a dispatch of the pipeline p: a grid of groups
// threadgroups, of threads threads each, in up to three dimensions, with
// args bound at the indices 0, 1, … of the kernel's arguments. The grid
// covers whole threadgroups, so a kernel bounds its own indices (D13): an
// index past its data is stored with no error (Reference values). The
// kernel runs at End, after the dispatches before it.
//
// It panics, before Metal sees them (D2):
//   - after End;
//   - at a pipeline or a buffer used after its Release;
//   - at a dimension of groups or threads below 1;
//   - at more threads in a threadgroup than the pipeline allows
//     (MaxThreads), in one dimension or in all three: each is checked
//     first, so that their product cannot overflow;
//   - at more than 31 arguments, or an Arg that neither Buf nor Bytes made.
//
// The sizes, two MTLSizes of 24 bytes, go by reference, as AAPCS64 passes a
// struct of more than 16 bytes (derivation 1).
func (b *Batch) Dispatch(p *Pipeline, groups, threads [3]int, args ...Arg) {
	live(b.cb, "a batch used after its End")
	live(p.pso, "a pipeline used after its Release")
	if min(groups[0], groups[1], groups[2], threads[0], threads[1], threads[2]) < 1 {
		panic(fmt.Sprintf("metal: a dispatch of %v threadgroups of %v threads: every dimension must be 1 or more", groups, threads))
	}
	if max(threads[0], threads[1], threads[2]) > p.maxThreads || threads[0]*threads[1]*threads[2] > p.maxThreads {
		panic(fmt.Sprintf("metal: threadgroups of %v threads for %s, more than its %d", threads, p.name, p.maxThreads))
	}
	if len(args) > maxArgs {
		panic(fmt.Sprintf("metal: %d arguments to %s, more than %d", len(args), p.name, maxArgs))
	}
	for _, a := range args {
		switch {
		case a.buf != nil:
			live(a.buf.buf, "a buffer used after its Release")
		case len(a.bytes) == 0:
			panic("metal: an argument that neither Buf nor Bytes made")
		}
	}
	send(b.enc, selSetComputePipelineState, uintptr(p.pso))
	for i, a := range args {
		if a.buf != nil {
			send(b.enc, selSetBufferOffsetAtIndex, uintptr(a.buf.buf), uintptr(a.off), uintptr(i))
			b.keep = append(b.keep, a.buf)
			continue
		}
		withPinned(&a.bytes[0], func(ptr uintptr) uintptr {
			return send(b.enc, selSetBytesLengthAtIndex, ptr, uintptr(len(a.bytes)), uintptr(i))
		})
	}
	sizes := &[6]uintptr{
		uintptr(groups[0]), uintptr(groups[1]), uintptr(groups[2]),
		uintptr(threads[0]), uintptr(threads[1]), uintptr(threads[2]),
	}
	withPinned(sizes, func(ptr uintptr) uintptr { return send(b.enc, selDispatchThreadgroups, ptr, ptr+24) })
}

// End runs the batch: it ends the encoding, commits the command buffer, waits
// until the GPU has run it, and pops the batch's pool, which unlocks the
// thread. Then the CPU sees every write of the batch's kernels (derivation 3).
//
// It returns the GPU's time, from the command buffer's GPUStartTime to its
// GPUEndTime, read by key-value coding (D2), and, if the command buffer did
// not complete, its status and Metal's description of its error as a Go
// error. The batch cannot be used again: End panics the second time, as
// Dispatch does after it.
func (b *Batch) End() (time.Duration, error) {
	live(b.cb, "a batch used after its End")
	defer func() {
		b.scope.pop()
		b.cb, b.enc, b.keep = 0, 0, nil
	}()
	send(b.enc, selEndEncoding)
	send(b.cb, selCommit)
	send(b.cb, selWaitUntilCompleted)
	if s := send(b.cb, selStatus); s != statusCompleted {
		desc := goString(id(send(id(send(b.cb, selError)), selLocalizedDescription)))
		return 0, fmt.Errorf("metal: a batch ended with status %d: %s", s, desc)
	}
	start, end := doubleForKey(b.cb, "GPUStartTime"), doubleForKey(b.cb, "GPUEndTime")
	return time.Duration((end - start) * float64(time.Second)), nil
}
