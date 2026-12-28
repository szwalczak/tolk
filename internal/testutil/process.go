//go:build darwin || linux

package testutil

import (
	"os"
	"runtime"
	"syscall"
	"testing"
	"time"
)

// What the process has used so far, and what the system says, as darwin and
// linux have them; Windows's are in process_windows.go (D3 of
// tasks/12b-cuda.md). The tests of the module run on these three.

// NoSuchFile is what the system says of a file that does not exist: "no such
// file or directory" here, and Windows's own sentence there. A test looks for
// it in an error's text, where errors.Is of fs.ErrNotExist sees no text.
var NoSuchFile = syscall.ENOENT.Error()

// MaxRSS returns the peak resident size of the process so far, in bytes:
// getrusage(2)'s ru_maxrss, which darwin gives in bytes and linux in KiB, and
// Windows's PeakWorkingSetSize. It is a peak, which never comes down, so a
// test that reads it as its own runs alone in its process.
func MaxRSS(t testing.TB) int64 {
	t.Helper()
	maxrss := int64(rusage(t).Maxrss)
	if runtime.GOOS == "linux" {
		return maxrss << 10
	}
	return maxrss
}

// CPUTime returns the CPU time that every thread of the process has used so
// far, in user and in system mode: getrusage(2)'s ru_utime and ru_stime, and
// Windows's GetProcessTimes, which counts in ticks of the clock, 15.6 ms.
func CPUTime(t testing.TB) (user, sys time.Duration) {
	t.Helper()
	ru := rusage(t)
	return time.Duration(ru.Utime.Nano()), time.Duration(ru.Stime.Nano())
}

// rusage returns getrusage(2) of the whole process.
func rusage(t testing.TB) syscall.Rusage {
	t.Helper()
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		t.Fatal(err)
	}
	return ru
}

// OpenFiles returns the number of files the process has open: the entries of
// /dev/fd, and on Windows the handles that are files on a disk. A test compares
// the counts before and after a call to check that the call closes what it
// opens.
func OpenFiles() int {
	fds, _ := os.ReadDir("/dev/fd")
	return len(fds)
}
