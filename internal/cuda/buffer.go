package cuda

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Buffer is memory of the card (cuMemAlloc_v2), which only a batch's copies
// reach from the host: unlike Metal's, it is not Go's memory (D9).
type Buffer struct {
	dev *Device
	ptr uintptr // the CUdeviceptr; 0 once released
	n   int
}

// NewBuffer returns a buffer of n bytes, zeroed by a memset on the device's
// stream, which every later copy and launch follows. An error names a card
// that has no n bytes free, CUDA_ERROR_OUT_OF_MEMORY. It panics at n < 1,
// since the driver makes no buffer of 0 bytes.
func (d *Device) NewBuffer(n int) (*Buffer, error) {
	if n < 1 {
		panic(fmt.Sprintf("cuda: a buffer of %d bytes: the driver makes none below 1", n))
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	p := new(uintptr)
	err := d.on(func() error {
		if err := d.fn.do(cuMemAlloc, addr(&pin, p), uintptr(n)); err != nil {
			return err
		}
		return d.fn.do(cuMemsetD8Async, *p, 0, uintptr(n), d.stream)
	})
	if err != nil {
		return nil, err
	}
	return &Buffer{dev: d, ptr: *p, n: n}, nil
}

// Len is the buffer's length in bytes: NewBuffer's n.
func (b *Buffer) Len() int { return b.n }

// Release frees the card's memory (cuMemFree_v2), after the work that the
// stream holds. It panics the second time, as a batch does at the buffer
// after it, and at a driver's error.
func (b *Buffer) Release() {
	live(b.ptr, "a buffer used after its Release")
	ptr := b.ptr
	b.ptr = 0
	must(b.dev.on(func() error { return b.dev.fn.do(cuMemFree, ptr) }))
}

// page is the page of Windows on amd64, 4 KiB: page-locked memory starts at
// a page's start.
const page = 4 << 10

// Locked is Go's memory, page-locked for the driver's copies (D9): the card
// copies it by DMA, with no staging copy through the driver's own locked
// memory. A batch's copies tell it apart by its address, so its view goes to
// Upload and Download as any other slice does.
type Locked struct {
	dev  *Device
	mem  []byte         // the bytes asked for, at a page's start
	pin  runtime.Pinner // pins mem while the driver holds its address (derivation 1)
	held bool           // registered with the driver: false once unlocked
}

// Lock returns n bytes of Go's memory, zeroed, at a page's start, pinned and
// registered with the driver (cuMemHostRegister_v2). Go allocates n bytes and
// one page more, and slices the allocation at its first page's start. An
// error is the driver's. It panics at n < 1.
func (d *Device) Lock(n int) (*Locked, error) {
	if n < 1 {
		panic(fmt.Sprintf("cuda: %d bytes to lock: want 1 or more", n))
	}
	raw := make([]byte, n+page)
	start := int(-uintptr(unsafe.Pointer(&raw[0])) & (page - 1))
	l := &Locked{dev: d, mem: raw[start : start+n : start+n], held: true}
	p := addr(&l.pin, &l.mem[0])
	if err := d.on(func() error { return d.fn.do(cuMemHostRegister, p, uintptr(n), 0) }); err != nil {
		l.pin.Unpin()
		return nil, err
	}
	return l, nil
}

// Floats views the memory as n/4 float32s, which stay Go's after Unlock.
func (l *Locked) Floats() []float32 {
	return unsafe.Slice((*float32)(unsafe.Pointer(&l.mem[0])), len(l.mem)/4)
}

// Unlock unregisters the memory (cuMemHostUnregister) and unpins it. A view
// of it stays valid, as Go's pageable memory. It panics the second time, and
// at a driver's error.
func (l *Locked) Unlock() {
	if !l.held {
		panic("cuda: memory unlocked twice")
	}
	l.held = false
	p := uintptr(unsafe.Pointer(&l.mem[0]))
	defer l.pin.Unpin()
	must(l.dev.on(func() error { return l.dev.fn.do(cuMemHostUnregister, p) }))
}
