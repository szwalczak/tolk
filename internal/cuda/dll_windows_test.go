//go:build windows && amd64

package cuda

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"unsafe"
)

var (
	kernel32          = syscall.NewLazyDLL("kernel32.dll")
	getModuleHandle   = kernel32.NewProc("GetModuleHandleW")
	getModuleFileName = kernel32.NewProc("GetModuleFileNameW")
)

// modulePath is the path from which the process loaded the DLL name, or ""
// if it has not loaded it.
func modulePath(t *testing.T, name string) string {
	t.Helper()
	p, _ := syscall.UTF16PtrFromString(name)
	h, _, _ := getModuleHandle.Call(uintptr(unsafe.Pointer(p)))
	if h == 0 {
		return ""
	}
	buf := make([]uint16, 1024)
	n, _, err := getModuleFileName.Call(h, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	if n == 0 {
		t.Fatalf("GetModuleFileNameW of %s: %v", name, err)
	}
	return syscall.UTF16ToString(buf[:n])
}

// TestDLLs: nvcuda.dll from System32, NVRTC from CUDA_PATH's bin\x64, and its
// builtins from beside it (derivation 1); LLM_NVRTC's path, and a missing one
// named.
func TestDLLs(t *testing.T) {
	d := device(t)
	m, err := d.Compile(`extern "C" __global__ void k(float *x) { x[0] = expf(x[0]); }`)
	if err != nil {
		t.Fatal(err)
	}
	m.Release()
	sys := filepath.Join(os.Getenv("SystemRoot"), "System32", "nvcuda.dll")
	if got := modulePath(t, "nvcuda.dll"); !strings.EqualFold(got, sys) {
		t.Errorf("nvcuda.dll from %q, want %q", got, sys)
	}
	paths, _ := nvrtcPaths(os.Getenv)
	rtc := ""
	for _, p := range paths {
		if got := modulePath(t, filepath.Base(p)); got != "" {
			rtc = got
			break
		}
	}
	if !strings.EqualFold(rtc, paths[0]) {
		t.Errorf("NVRTC from %q, want %q", rtc, paths[0])
	}
	builtins, _ := filepath.Glob(filepath.Join(filepath.Dir(paths[0]), "nvrtc-builtins64_*.dll"))
	if len(builtins) != 1 {
		t.Fatalf("builtins beside NVRTC: %q", builtins)
	}
	if got := modulePath(t, filepath.Base(builtins[0])); !strings.EqualFold(got, builtins[0]) {
		t.Errorf("NVRTC's builtins from %q, want %q", got, builtins[0])
	}
	t.Logf("nvcuda.dll from %s; NVRTC from %s; its builtins from %s", sys, rtc, builtins[0])
	if _, err := load(env("LLM_NVRTC=" + paths[0])); err != nil {
		t.Errorf("LLM_NVRTC at NVRTC: %v", err)
	}
	missing := `C:\nowhere\nvrtc64_130_0.dll`
	if _, err := load(env("LLM_NVRTC=" + missing)); err == nil || !strings.Contains(err.Error(), "no NVRTC: "+missing+": ") {
		t.Errorf("a missing NVRTC: %v", err)
	}
}
