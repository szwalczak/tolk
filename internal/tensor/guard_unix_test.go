//go:build darwin || linux

package tensor

import (
	"os"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns room for at least n float32 in memory of its own, mapped
// with mmap(2) in whole pages, that lies between two pages which cannot be read
// or written. Reading or writing a float32 past either end of it is then a
// fault, where on the heap it would read or overwrite a neighbor in silence.
// The memory is unmapped when t ends.
func guarded(t *testing.T, n int) []float32 {
	t.Helper()
	page := os.Getpagesize()
	size := (4*n + page - 1) / page * page // whole pages
	mem, err := syscall.Mmap(-1, 0, page+size+page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			t.Error(err)
		}
	})
	for _, g := range [][]byte{mem[:page], mem[page+size:]} {
		if err := syscall.Mprotect(g, syscall.PROT_NONE); err != nil {
			t.Fatal(err)
		}
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&mem[page])), size/4)
}
