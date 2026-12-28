// Package metal reaches the GPU of an Apple silicon Mac from Go, through
// Objective-C's runtime and the Metal framework, without cgo. The plan and its
// derivations are in tasks/10b-gpu.md (phase 10b). The package has three
// layers, from the bottom:
//
//   - call (call_darwin_arm64.go and .s): a C function by its address, with
//     integers and pointers only, through the runtime's syscall.syscall9, which
//     switches to the thread's system stack and tells the scheduler (D2,
//     derivation 1). Elsewhere, and under the build tag purego, call is a stub
//     (call_other.go), and Default returns ErrUnsupported (D3).
//   - objc.go: Objective-C's runtime in four functions: classes, selectors,
//     messages and autorelease pools; NSStrings both ways, release, an
//     NSError's description and a double by key-value coding (derivation 2).
//   - Metal: the device (this file); buffers over Go's own memory (buffer.go,
//     D4); kernels in MSL compiled at run time into pipelines (library.go,
//     D5); and a batch of dispatches in one command buffer (batch.go, D9,
//     derivation 3). Every argument is checked in Go before Metal sees it,
//     since Metal's answer to a bad one is an abort (D2).
//
// Every unsafe call to the GPU lives in this package. Nothing else in the
// module imports unsafe for it (D2).
package metal

import (
	"errors"
	"sync"
)

// ErrUnsupported is Default's error where there is no Metal to call: on any
// platform but darwin/arm64, and under the build tag purego (D3). Tests that
// need a GPU skip with it.
var ErrUnsupported = errors.New("metal: no Metal on this platform or build")

// Device is the system's GPU, an MTLDevice, and the one command queue of its
// batches. Default opens it once a process, and it is never released. Its
// methods may be called from any goroutine; a Batch, from one at a time.
type Device struct {
	dev   id     // the MTLDevice, ours (+1, derivation 2)
	queue id     // its command queue, ours (+1): every batch's
	name  string // its name, read once by Default
}

var (
	selName                         = newSel("name", aDevice)
	selRecommendedMaxWorkingSetSize = newSel("recommendedMaxWorkingSetSize", aDevice)
	selCurrentAllocatedSize         = newSel("currentAllocatedSize", aDevice)
	selMaxBufferLength              = newSel("maxBufferLength", aDevice)
	selMaxThreadgroupMemoryLength   = newSel("maxThreadgroupMemoryLength", aDevice)
	selNewCommandQueue              = newSel("newCommandQueue", aDevice)
)

// Default returns the system's GPU, opened at the first call. Every call
// returns the same *Device, or the same error:
//   - ErrUnsupported where there is no Metal (D3);
//   - an error that names a class of the binding that no loaded image defines,
//     returned before any message is sent;
//   - an error when MTLCreateSystemDefaultDevice returns nil, which a Mac
//     with a GPU does not.
func Default() (*Device, error) { return openOnce() }

var openOnce = sync.OnceValues(open)

// open is Default's first call. MTLCreateSystemDefaultDevice, the device's
// queue and its name run inside one pool scope, which releases the NSString
// of the name (and anything the framework autoreleases while it starts) once
// the name is copied into Go.
func open() (*Device, error) {
	if !supported {
		return nil, ErrUnsupported
	}
	if err := missingClass(classes); err != nil {
		return nil, err
	}
	defer pushPool().pop()
	dev := id(call(createDeviceAddr))
	if dev == 0 {
		return nil, errors.New("metal: MTLCreateSystemDefaultDevice returned nil: no GPU")
	}
	queue := id(send(dev, selNewCommandQueue))
	if queue == 0 {
		return nil, errors.New("metal: newCommandQueue returned nil")
	}
	return &Device{dev: dev, queue: queue, name: goString(id(send(dev, selName)))}, nil
}

// Name is the device's name, such as "Apple M3".
func (d *Device) Name() string { return d.name }

// MaxWorkingSet is the device's recommendedMaxWorkingSetSize: the bytes of
// memory the GPU can use without hurting the machine (12,124 MiB on a 16 GB
// M3, derivation 9). It reads a number, so it makes no object and needs no
// pool; so do the others below.
func (d *Device) MaxWorkingSet() int {
	return int(send(d.dev, selRecommendedMaxWorkingSetSize))
}

// Allocated is the device's currentAllocatedSize: the bytes its buffers,
// pipelines and queues hold now, the memory they borrow from Go included
// (Reference values).
func (d *Device) Allocated() int { return int(send(d.dev, selCurrentAllocatedSize)) }

// MaxBuffer is the device's maxBufferLength: the bytes of the longest buffer
// it makes. NewBuffer refuses a longer one.
func (d *Device) MaxBuffer() int { return int(send(d.dev, selMaxBufferLength)) }

// MaxThreadgroupMemory is the device's maxThreadgroupMemoryLength: the bytes
// of threadgroup memory that the threads of one threadgroup share, on one
// core (derivation 3). It bounds a tile of the product (derivation 4).
func (d *Device) MaxThreadgroupMemory() int {
	return int(send(d.dev, selMaxThreadgroupMemoryLength))
}

// live panics with "metal: " and what if obj, the object of a handle, is nil:
// a handle used after its Release, or a batch after its End, which would send
// a message to nil, or release an object twice.
func live(obj id, what string) {
	if obj == 0 {
		panic("metal: " + what)
	}
}
