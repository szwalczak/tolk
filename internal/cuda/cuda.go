// Package cuda reaches an NVIDIA GPU from Go on Windows, through CUDA's
// driver API (nvcuda.dll) and NVRTC, without cgo. The plan and its
// derivations are in tasks/12b-cuda.md (phase 12b, step 4). The package has
// two layers, from the bottom:
//
//   - call (call.go): the two DLLs loaded by their absolute paths, a table of
//     their functions by their versioned symbols, and a C function called by
//     its address through syscall.SyscallN, with every Go pointer pinned for
//     as long as the driver uses it (D6, derivation 1). On windows/amd64 the
//     operating system's part is call_windows.go; elsewhere no DLL loads, and
//     Default returns ErrUnsupported. The build tag purego changes nothing:
//     the package has no assembly.
//   - CUDA (derivation 2): the device, its primary context, one stream and
//     two events (this file); buffers of the card's memory, and Go's memory
//     page-locked for the driver's copies (buffer.go, D9); CUDA C compiled at
//     run time by NVRTC into a module of kernels (module.go, D7); and a batch
//     of copies and launches on the stream (batch.go). Every argument is
//     checked in Go before the driver sees it, since some of its errors
//     stick: after an illegal address the context is lost (D12).
//
// A context is current to an OS thread, so every call runs on a thread that
// runtime.LockOSThread holds, with the context made current first (D6): a
// batch holds one from Begin to End, and every other method one for its
// calls. Everything but call_windows.go is built on every platform, and its
// tests run there against a fake of the driver (D12).
package cuda

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
)

// ErrUnsupported is Default's error where there is no CUDA to call: on any
// platform but windows/amd64. Tests that need a card skip with it.
var ErrUnsupported = errors.New("cuda: no CUDA on this platform")

// Device is card 0 of the driver, its primary context, which the process
// shares with anything else in it that uses the card, one stream for every
// copy and launch, and the two events that time a batch (derivation 2).
// Default opens it once a process, and it is never released. Its methods may
// be called from any goroutine, and a Batch from one at a time.
type Device struct {
	fn          *procs
	dev         int32   // the CUdevice
	ctx         uintptr // its primary context, retained
	stream      uintptr // the one stream, CU_STREAM_NON_BLOCKING
	start, stop uintptr // the events of a batch's GPU time
	batch       sync.Mutex

	name          string
	major, minor  int
	limits        Limits
	driver, nvrtc int   // the versions, as cuda.h writes them: 1000·major + 10·minor
	archs         []int // the capabilities, 10·major + minor, that NVRTC compiles a CUBIN for
}

// Limits are the card's bounds on a launch, which Launch checks before the
// driver sees them, its count of multiprocessors, and the threads of a warp,
// which run in lockstep as a SIMD group does on Metal: 32 on every card so far,
// which internal/gpu's kernels of a row a warp assume and check.
type Limits struct {
	SMs   int    // its streaming multiprocessors
	Warp  int    // the threads of a warp
	Block [3]int // the most threads of a block in x, y and z
	Grid  [3]int // the most blocks of a grid in x, y and z
}

// The CUdevice_attributes that Default reads, from cuda.h.
const (
	attrMaxBlockDimX   = 2 // then Y and Z
	attrMaxGridDimX    = 5 // then Y and Z
	attrWarpSize       = 10
	attrSMs            = 16
	attrComputeMajor   = 75
	attrComputeMinor   = 76
	streamNonBlocking  = 1 // CU_STREAM_NON_BLOCKING: no implicit order with the legacy stream
	deviceNameCapacity = 256
)

// Default returns card 0, opened at the first call. Every call returns the
// same *Device, or the same error:
//   - ErrUnsupported where there is no CUDA (D6);
//   - an error that names a DLL that is missing and where it was looked for,
//     or a function that a DLL lacks;
//   - an error that names a call of derivation 2 that failed, and its result.
func Default() (*Device, error) { return openOnce() }

var openOnce = sync.OnceValues(func() (*Device, error) { return open(os.Getenv) })

// open opens card 0 with the DLLs that the environment of getenv names, by
// derivation 2's calls, in order, on one locked thread: cuInit, the
// versions, the device and its attributes, its primary context, made
// current, then the stream and the two events. A failure leaves what was made
// to the process's end, since Default never tries again.
func open(getenv func(string) string) (*Device, error) {
	f, err := load(getenv)
	if err != nil {
		return nil, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var pin runtime.Pinner
	defer pin.Unpin()
	s := steps{f: f}
	drv, maj, min, count, dev := new(int32), new(int32), new(int32), new(int32), new(int32)
	s.do(cuInit, 0)
	s.do(cuDriverGetVersion, addr(&pin, drv))
	s.do(nvrtcVersion, addr(&pin, maj), addr(&pin, min))
	s.do(cuDeviceGetCount, addr(&pin, count))
	if s.err == nil && *count < 1 {
		return nil, errors.New("cuda: the driver sees no CUDA device")
	}
	s.do(cuDeviceGet, addr(&pin, dev), 0)
	if s.err != nil {
		return nil, s.err
	}
	d := &Device{fn: f, dev: *dev, driver: int(*drv), nvrtc: 1000*int(*maj) + 10*int(*min)}
	name := make([]byte, deviceNameCapacity)
	s.do(cuDeviceGetName, addr(&pin, &name[0]), uintptr(len(name)), uintptr(d.dev))
	d.name = goString(name)
	attr := func(a int) int {
		v := new(int32)
		s.do(cuDeviceGetAttribute, addr(&pin, v), uintptr(a), uintptr(d.dev))
		return int(*v)
	}
	d.major, d.minor, d.limits.SMs = attr(attrComputeMajor), attr(attrComputeMinor), attr(attrSMs)
	d.limits.Warp = attr(attrWarpSize)
	for i := range 3 {
		d.limits.Block[i], d.limits.Grid[i] = attr(attrMaxBlockDimX+i), attr(attrMaxGridDimX+i)
	}
	n := new(int32)
	s.do(nvrtcGetNumSupportedArchs, addr(&pin, n))
	if s.err == nil && *n > 0 {
		archs := make([]int32, *n)
		s.do(nvrtcGetSupportedArchs, addr(&pin, &archs[0]))
		for _, a := range archs {
			d.archs = append(d.archs, int(a))
		}
	}
	ctx, stream, start, stop := new(uintptr), new(uintptr), new(uintptr), new(uintptr)
	s.do(cuDevicePrimaryCtxRetain, addr(&pin, ctx), uintptr(d.dev))
	s.do(cuCtxSetCurrent, *ctx)
	s.do(cuStreamCreate, addr(&pin, stream), streamNonBlocking)
	s.do(cuEventCreate, addr(&pin, start), 0)
	s.do(cuEventCreate, addr(&pin, stop), 0)
	if s.err != nil {
		return nil, s.err
	}
	d.ctx, d.stream, d.start, d.stop = *ctx, *stream, *start, *stop
	return d, nil
}

// steps calls functions in order until one fails, and keeps that failure.
// A call's arguments are evaluated even after it, as zeros or the values
// before: harmless, since nothing is called.
type steps struct {
	f   *procs
	err error
}

func (s *steps) do(p proc, args ...uintptr) {
	if s.err == nil {
		s.err = s.f.do(p, args...)
	}
}

// on runs f on a locked OS thread with the device's context current (D6),
// and returns its error, or the error of making the context current.
func (d *Device) on(f func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := d.fn.do(cuCtxSetCurrent, d.ctx); err != nil {
		return err
	}
	return f()
}

// must panics with err, if it is not nil: a driver's error in a method that
// has no error to return, which only an error that stuck explains.
func must(err error) {
	if err != nil {
		panic(err)
	}
}

// Name is the card's name, such as "Tesla T4".
func (d *Device) Name() string { return d.name }

// Arch is the card's compute capability, such as 7 and 5 for the T4.
func (d *Device) Arch() (major, minor int) { return d.major, d.minor }

// Limits are the card's bounds on a launch, and its multiprocessors.
func (d *Device) Limits() Limits { return d.limits }

// Versions are the driver's CUDA and NVRTC's, as cuda.h writes them:
// 13050 is 13.5.
func (d *Device) Versions() (driver, nvrtc int) { return d.driver, d.nvrtc }

// Memory is the card's free memory and its total, in bytes
// (cuMemGetInfo_v2). The free memory is the whole card's: other processes'
// allocations and the driver's own are not free. It panics at a driver's
// error.
func (d *Device) Memory() (free, total int) {
	var pin runtime.Pinner
	defer pin.Unpin()
	fr, tot := new(uintptr), new(uintptr)
	must(d.on(func() error { return d.fn.do(cuMemGetInfo, addr(&pin, fr), addr(&pin, tot)) }))
	return int(*fr), int(*tot)
}

// live panics with what unless the handle h is still held: a released
// buffer, module or kernel, or an ended batch, has a handle of 0.
func live(h uintptr, what string) {
	if h == 0 {
		panic(fmt.Sprintf("cuda: %s", what))
	}
}
