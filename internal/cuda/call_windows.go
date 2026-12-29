//go:build windows && amd64

package cuda

import (
	"syscall"
	"unsafe"
)

// LoadLibraryExW's flags (derivation 1).
const (
	loadSearchDLLLoadDir  = 0x100 // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: the DLL's own folder, for what it loads
	loadSearchSystem32    = 0x800 // LOAD_LIBRARY_SEARCH_SYSTEM32
	loadSearchDefaultDirs = 0x1000
)

// loadLibraryEx is kernel32's LoadLibraryExW. kernel32 is a known DLL,
// which Windows maps from System32 whatever the search path says.
var loadLibraryEx = syscall.NewLazyDLL("kernel32.dll").NewProc("LoadLibraryExW")

// sysLoadDLL loads the DLL at path, and returns its handle: from System32
// alone if system32, and otherwise from the absolute path, with the DLLs that
// it loads looked for in its own folder and then in System32. Neither looks
// in the working directory or the search path (D6). The error is Windows'.
func sysLoadDLL(path string, system32 bool) (uintptr, error) {
	flags := uintptr(loadSearchDLLLoadDir | loadSearchDefaultDirs)
	if system32 {
		flags = loadSearchSystem32
	}
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return 0, err
	}
	h, _, err := loadLibraryEx.Call(uintptr(unsafe.Pointer(p)), 0, flags)
	if h == 0 {
		return 0, err
	}
	return h, nil
}

// sysProcAddr is the address of the function name of the DLL dll, by
// GetProcAddress.
func sysProcAddr(dll uintptr, name string) (uintptr, error) {
	return syscall.GetProcAddress(syscall.Handle(dll), name)
}

// sysCall calls the C function at fn with args in RCX, RDX, R8, R9 and the
// stack, on the thread's system stack, and returns RAX (derivation 1). The
// last error that the runtime reads after the call means nothing to CUDA's
// functions, and sysCall drops it.
func sysCall(fn uintptr, args ...uintptr) uintptr {
	r, _, _ := syscall.SyscallN(fn, args...)
	return r
}
