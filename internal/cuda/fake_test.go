package cuda

import (
	"encoding/binary"
	"slices"
	"strings"
	"testing"
	"unsafe"
)

// fake is both DLLs in Go, behind loadDLL, procAddr and call (D12). It loads
// every DLL but those of missing, gives each symbol an address of its own but
// those of absent, and fails the test at a symbol looked up in the other DLL.
// It records each call by its symbol, and its arguments, and answers as a
// Tesla T4 would under driver 13.5 with NVRTC 13.5: it writes each
// out-parameter, and returns fail's result for a symbol in it, CUDA_SUCCESS
// otherwise.
type fake struct {
	t       *testing.T
	missing map[string]bool // paths that do not load
	absent  map[string]bool // symbols that no DLL has
	fail    map[string]int  // a symbol's result in the place of success
	archs   []int32         // the capabilities that NVRTC knows
	params  []int           // the sizes of every kernel's parameters
	log     string          // NVRTC's log of a source with "error" in it

	loaded []string             // the DLLs loaded, by path
	calls  []string             // the calls, by symbol
	last   map[string][]uintptr // each symbol's arguments at its last call
	src    string               // the source last compiled
	opts   []string             // its options
	values [][]byte             // the last launch's parameters' values
	next   uintptr              // the next handle or device pointer
}

// fakeAddr is the address that the fake gives procNames[0]; procNames[i]'s is
// fakeAddr + i.
const fakeAddr = 0x1000

// newFake puts a fake behind the three calls for the rest of t.
func newFake(t *testing.T) *fake {
	f := &fake{
		t: t, missing: map[string]bool{}, absent: map[string]bool{}, fail: map[string]int{},
		archs: []int32{75, 80, 86, 89, 90, 100, 120}, params: []int{8, 8, 16},
		log:  "tolk.cu(3): error: identifier \"y\" is undefined\n\n1 error detected in the compilation of \"tolk.cu\".\n",
		last: map[string][]uintptr{}, next: 0x10000,
	}
	l, p, c := loadDLL, procAddr, call
	t.Cleanup(func() { loadDLL, procAddr, call = l, p, c })
	loadDLL = func(path string, system32 bool) (uintptr, error) {
		if f.missing[path] {
			return 0, errFake
		}
		f.loaded = append(f.loaded, path)
		return uintptr(len(f.loaded)), nil
	}
	procAddr = func(dll uintptr, name string) (uintptr, error) {
		if f.absent[name] {
			return 0, errFake
		}
		if nvrtc := strings.HasPrefix(name, "nvrtc"); nvrtc == (f.loaded[dll-1] == "nvcuda.dll") {
			t.Errorf("%s looked up in %s", name, f.loaded[dll-1])
		}
		return fakeAddr + uintptr(slices.Index(procNames[:], name)), nil
	}
	call = f.call
	return f
}

// errFake is the operating system's error in the fake.
var errFake = fakeError("the specified module could not be found")

type fakeError string

func (e fakeError) Error() string { return string(e) }

// env is an environment of the variables vars, "NAME=value" each, for open.
func env(vars ...string) func(string) string {
	return func(k string) string {
		for _, v := range vars {
			if name, val, _ := strings.Cut(v, "="); name == k {
				return val
			}
		}
		return ""
	}
}

// cudaEnv is the machine's CUDA_PATH.
var cudaEnv = env(`CUDA_PATH=C:\CUDA\v13.5`)

// openFake opens the fake's device, or fails t.
func (f *fake) open() *Device {
	f.t.Helper()
	d, err := open(cudaEnv)
	if err != nil {
		f.t.Fatal(err)
	}
	f.calls = nil
	return d
}

// handle is a new handle or device pointer of the fake.
func (f *fake) handle() uintptr {
	f.next += 0x100
	return f.next
}

// poke writes v at the address p, which the package pinned. This form of the
// conversion passes go vet's unsafeptr check (objc.go's goString in
// internal/metal).
func poke[T any](p uintptr, v T) { *(*T)(*(*unsafe.Pointer)(unsafe.Pointer(&p))) = v }

// peek reads a T at the address p.
func peek[T any](p uintptr) T { return *(*T)(*(*unsafe.Pointer)(unsafe.Pointer(&p))) }

// peekString reads the C string at p.
func peekString(p uintptr) string {
	var b []byte
	for c := peek[byte](p); c != 0; c = peek[byte](p) {
		b = append(b, c)
		p++
	}
	return string(b)
}

// deviceAttrs are the T4's answers to cuDeviceGetAttribute.
var deviceAttrs = map[uintptr]int32{2: 1024, 3: 1024, 4: 64, 5: 1<<31 - 1, 6: 65535, 7: 65535, 10: 32, 16: 40, 75: 7, 76: 5}

// call is the fake's C function at fn.
func (f *fake) call(fn uintptr, a ...uintptr) uintptr {
	name := procNames[fn-fakeAddr]
	f.calls = append(f.calls, name)
	f.last[name] = slices.Clone(a)
	if r, ok := f.fail[name]; ok {
		return uintptr(r) | 0xdead_0000_0000 // the upper half of RAX is not the result
	}
	switch name {
	case "cuDriverGetVersion":
		poke(a[0], int32(13050))
	case "nvrtcVersion":
		poke(a[0], int32(13))
		poke(a[1], int32(5))
	case "cuDeviceGetCount":
		poke(a[0], int32(1))
	case "cuDeviceGet":
		poke(a[0], int32(0))
	case "cuDeviceGetName":
		for i, c := range []byte("Tesla T4\x00") {
			poke(a[0]+uintptr(i), c)
		}
	case "cuDeviceGetAttribute":
		poke(a[0], deviceAttrs[a[1]])
	case "nvrtcGetNumSupportedArchs":
		poke(a[0], int32(len(f.archs)))
	case "nvrtcGetSupportedArchs":
		for i, v := range f.archs {
			poke(a[0]+4*uintptr(i), v)
		}
	case "cuDevicePrimaryCtxRetain", "cuStreamCreate", "cuEventCreate", "nvrtcCreateProgram",
		"cuModuleLoadData", "cuModuleGetFunction", "cuMemAlloc_v2":
		poke(a[0], f.handle())
		if name == "nvrtcCreateProgram" {
			f.src = peekString(a[1])
		}
		if name == "cuModuleGetFunction" && peekString(a[2]) == "missing" {
			return cudaErrorNotFound
		}
	case "nvrtcCompileProgram":
		f.opts = nil
		for i := range a[1] {
			f.opts = append(f.opts, peekString(peek[uintptr](a[2]+8*i)))
		}
		if strings.Contains(f.src, "error") {
			return nvrtcErrorCompilation
		}
	case "nvrtcGetProgramLogSize":
		poke(a[1], uintptr(len(f.log)+1))
	case "nvrtcGetProgramLog":
		for i, c := range []byte(f.log + "\x00") {
			poke(a[1]+uintptr(i), c)
		}
	case "nvrtcGetCUBINSize", "nvrtcGetPTXSize":
		poke(a[1], uintptr(4))
	case "cuFuncGetAttribute":
		poke(a[0], map[uintptr]int32{0: 1024, 3: 16, 4: 32}[a[1]]) // cuda.h's MAX_THREADS_PER_BLOCK, LOCAL_SIZE_BYTES and NUM_REGS
	case "cuFuncGetParamInfo":
		if int(a[1]) >= len(f.params) {
			return cudaErrorInvalidValue
		}
		poke(a[2], uintptr(8*a[1]))
		poke(a[3], uintptr(f.params[a[1]]))
	case "cuMemGetInfo_v2":
		poke(a[0], uintptr(15<<30))
		poke(a[1], uintptr(16<<30))
	case "cuEventElapsedTime_v2":
		poke(a[0], float32(1.5))
	case "cuLaunchKernel":
		f.values = nil
		for i, size := range f.params {
			p := peek[uintptr](a[9] + 8*uintptr(i))
			f.values = append(f.values, slices.Clone(unsafe.Slice((*byte)(*(*unsafe.Pointer)(unsafe.Pointer(&p))), size)))
		}
	}
	return cudaSuccess
}

// u64 is v as the 8 bytes of a device pointer.
func u64(v uintptr) []byte { return binary.LittleEndian.AppendUint64(nil, uint64(v)) }
