package testutil

import (
	"syscall"
	"testing"
	"time"
	"unsafe"
)

// Windows's side of process.go, from kernel32.dll (D3 of tasks/12b-cuda.md).

// NoSuchFile is process.go's: "The system cannot find the file specified."
var NoSuchFile = syscall.ERROR_FILE_NOT_FOUND.Error()

var procGetProcessMemoryInfo = syscall.NewLazyDLL("kernel32.dll").NewProc("K32GetProcessMemoryInfo")

// processMemoryCounters is Win32's PROCESS_MEMORY_COUNTERS, whose sizes are in
// bytes.
type processMemoryCounters struct {
	cb                         uint32 // the size of this struct, which the caller sets
	pageFaultCount             uint32
	peakWorkingSetSize         uintptr
	workingSetSize             uintptr
	quotaPeakPagedPoolUsage    uintptr
	quotaPagedPoolUsage        uintptr
	quotaPeakNonPagedPoolUsage uintptr
	quotaNonPagedPoolUsage     uintptr
	pagefileUsage              uintptr
	peakPagefileUsage          uintptr
}

// MaxRSS is process.go's: here the peak of the working set, the pages of the
// process that are in memory.
func MaxRSS(t testing.TB) int64 {
	t.Helper()
	var m processMemoryCounters
	m.cb = uint32(unsafe.Sizeof(m))
	r, _, err := procGetProcessMemoryInfo.Call(uintptr(self(t)), uintptr(unsafe.Pointer(&m)), uintptr(m.cb))
	if r == 0 {
		t.Fatalf("GetProcessMemoryInfo: %v", err)
	}
	return int64(m.peakWorkingSetSize)
}

// CPUTime is process.go's.
func CPUTime(t testing.TB) (user, sys time.Duration) {
	t.Helper()
	var created, exited, kernel, inUser syscall.Filetime
	if err := syscall.GetProcessTimes(self(t), &created, &exited, &kernel, &inUser); err != nil {
		t.Fatalf("GetProcessTimes: %v", err)
	}
	return span(inUser), span(kernel)
}

// span returns the length of time that f holds, in units of 100 ns. Filetime's
// own Nanoseconds reads f as a date, and counts from 1970.
func span(f syscall.Filetime) time.Duration {
	return time.Duration(int64(f.HighDateTime)<<32|int64(f.LowDateTime)) * 100
}

// self returns the handle of the process, which needs no closing.
func self(t testing.TB) syscall.Handle {
	t.Helper()
	p, err := syscall.GetCurrentProcess()
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// maxHandle bounds the handles that OpenFiles looks at. Windows gives out
// multiples of 4 from 4 on and takes the freed ones again, so a process with n
// handles open has them near the first 4·n: this covers 16,384 of them, where
// a test has a few hundred.
const maxHandle = 1 << 16

// OpenFiles is process.go's. GetProcessHandleCount would count every handle,
// the events and timers among them that Go's runtime makes for each thread it
// starts, so that a count would move with the scheduler. So this asks each
// handle what it is, and counts those on a disk: files and directories, not
// pipes or a console.
func OpenFiles() int {
	n := 0
	for h := syscall.Handle(4); h < maxHandle; h += 4 {
		if kind, err := syscall.GetFileType(h); err == nil && kind == syscall.FILE_TYPE_DISK {
			n++
		}
	}
	return n
}
