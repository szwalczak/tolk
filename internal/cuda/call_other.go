//go:build !windows || !amd64

package cuda

// sysLoadDLL returns ErrUnsupported: the package calls CUDA on
// windows/amd64 alone (D6), so Default returns it.
func sysLoadDLL(path string, system32 bool) (uintptr, error) { return 0, ErrUnsupported }

// sysProcAddr and sysCall are unreachable, since no DLL loads. They panic
// with ErrUnsupported.
func sysProcAddr(dll uintptr, name string) (uintptr, error) { panic(ErrUnsupported) }

func sysCall(fn uintptr, args ...uintptr) uintptr { panic(ErrUnsupported) }
