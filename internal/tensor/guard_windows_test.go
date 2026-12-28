package tensor

import (
	"os"
	"syscall"
	"testing"
	"unsafe"
)

var (
	kernel32           = syscall.NewLazyDLL("kernel32.dll")
	procVirtualAlloc   = kernel32.NewProc("VirtualAlloc")
	procVirtualProtect = kernel32.NewProc("VirtualProtect")
	procVirtualFree    = kernel32.NewProc("VirtualFree")
)

// Win32's constants of VirtualAlloc, VirtualFree and a page's protection.
const (
	memCommit     = 0x1000
	memReserve    = 0x2000
	memRelease    = 0x8000
	pageNoAccess  = 0x01
	pageReadWrite = 0x04
)

// guarded is guard_unix_test.go's, with VirtualAlloc in the place of mmap(2)
// (D3 of tasks/12b-cuda.md).
func guarded(t *testing.T, n int) []float32 {
	t.Helper()
	page := uintptr(os.Getpagesize())
	size := (4*uintptr(n) + page - 1) / page * page // whole pages
	mem, _, err := procVirtualAlloc.Call(0, page+size+page, memReserve|memCommit, pageReadWrite)
	if mem == 0 {
		t.Fatalf("VirtualAlloc: %v", err)
	}
	t.Cleanup(func() {
		if r, _, err := procVirtualFree.Call(mem, 0, memRelease); r == 0 {
			t.Errorf("VirtualFree: %v", err)
		}
	})
	for _, g := range []uintptr{mem, mem + page + size} {
		var old uint32
		if r, _, err := procVirtualProtect.Call(g, page, pageNoAccess, uintptr(unsafe.Pointer(&old))); r == 0 {
			t.Fatalf("VirtualProtect: %v", err)
		}
	}
	// mem is an address outside Go's heap, read as a pointer in place: go vet
	// refuses unsafe.Pointer(mem), which cannot tell it from one that is stale.
	base := *(*unsafe.Pointer)(unsafe.Pointer(&mem))
	return unsafe.Slice((*float32)(unsafe.Add(base, page)), size/4)
}
