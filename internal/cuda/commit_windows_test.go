//go:build windows && amd64

package cuda

import (
	"testing"
	"unsafe"
)

var getPerformanceInfo = kernel32.NewProc("K32GetPerformanceInfo")

// TestDeviceCommit: what a buffer of the card costs the host. Under MCDM, as
// under WDDM, the video memory manager may back the card's memory with the
// host's commit, so that it can evict it to the pagefile. The test holds
// 1 GiB of the card and logs how far the system's commit charge moves, held
// and released.
func TestDeviceCommit(t *testing.T) {
	d := device(t)
	before := systemCommit(t)
	b, err := d.NewBuffer(1 << 30)
	if err != nil {
		t.Fatal(err)
	}
	held := systemCommit(t)
	b.Release()
	after := systemCommit(t)
	t.Logf("1 GiB of the card moved the host's commit by %+.3f GiB while held, %+.3f GiB after its release",
		float64(held-before)/(1<<30), float64(after-before)/(1<<30))
}

// systemCommit returns the system's commit charge in bytes, by
// K32GetPerformanceInfo's PERFORMANCE_INFORMATION.
func systemCommit(t *testing.T) int64 {
	t.Helper()
	var info struct {
		cb                                   uint32
		commitTotal, commitLimit, commitPeak uintptr
		physicalTotal, physicalAvailable     uintptr
		systemCache, kernelTotal             uintptr
		kernelPaged, kernelNonpaged          uintptr
		pageSize                             uintptr
		handles, processes, threads          uint32
	}
	info.cb = uint32(unsafe.Sizeof(info))
	if r, _, err := getPerformanceInfo.Call(uintptr(unsafe.Pointer(&info)), uintptr(info.cb)); r == 0 {
		t.Fatal(err)
	}
	return int64(info.commitTotal * info.pageSize)
}
