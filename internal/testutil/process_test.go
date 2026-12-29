package testutil

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

// TestMaxRSS: the peak is in bytes on each platform. After 64 MiB are written,
// each page of them, the peak holds them: a peak in KiB read as bytes would be
// 1024 times too small. And it is under 64 GiB, which a peak in bytes read as
// KiB would pass. It never comes down.
func TestMaxRSS(t *testing.T) {
	const n = 64 << 20
	buf := make([]byte, n)
	for i := 0; i < n; i += 4096 {
		buf[i] = 1
	}
	peak := MaxRSS(t)
	runtime.KeepAlive(buf)
	t.Logf("the peak after %d MiB written: %.1f MiB", n>>20, float64(peak)/(1<<20))
	if peak < n || peak >= 64<<30 {
		t.Errorf("the peak is %d bytes, want at least %d and under 64 GiB", peak, n)
	}
	if later := MaxRSS(t); later < peak {
		t.Errorf("the peak came down from %d to %d bytes", peak, later)
	}
}

// TestCPUTime: one goroutine that computes until CPUTime says it has used
// 200 ms in user mode gets there within 8 times as long of the clock, and the
// time in system mode stays between 0 and that. The clock is wide, since a busy
// machine gives the goroutine less than a core: on Windows, with go test ./...
// beside it, 200 ms of the clock once read as no CPU time at all (step 3 of
// tasks/12b-cuda.md), and Windows counts in ticks of 15.6 ms. A time read in
// the wrong unit still fails: a tenth would need 2 s of computing, more than
// the clock allows, and ten times as long would come in 20 ms, less than half
// the CPU time it says, which one goroutine cannot use.
func TestCPUTime(t *testing.T) {
	const d = 200 * time.Millisecond
	u0, s0 := CPUTime(t)
	x := 1.0
	start := time.Now()
	var user, sys time.Duration
	for user < d && time.Since(start) < 8*d {
		for range 100_000 {
			x = x*0.5 + 1
		}
		u1, s1 := CPUTime(t)
		user, sys = u1-u0, s1-s0
	}
	clock := time.Since(start)
	t.Logf("%v of the clock: %v in user mode, %v in system mode (x = %v)", clock, user, sys, x)
	if user < d {
		t.Errorf("%v of CPU time in user mode after %v of the clock, want %v", user, clock, d)
	}
	if user > 2*clock {
		t.Errorf("%v of CPU time in user mode in %v of the clock: more than one goroutine uses", user, clock)
	}
	if sys < 0 || sys > user {
		t.Errorf("%v of CPU time in system mode, want between 0 and user mode's %v", sys, user)
	}
}

// TestOpenFiles: opening a file counts one more, and closing it one fewer, and
// threads that the runtime starts in between count nothing.
func TestOpenFiles(t *testing.T) {
	before := OpenFiles()
	f, err := os.Create(filepath.Join(t.TempDir(), "f"))
	if err != nil {
		t.Fatal(err)
	}
	startThreads(8)
	open := OpenFiles()
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if closed := OpenFiles(); before == 0 || open != before+1 || closed != before {
		t.Errorf("open files: %d before, %d with one open, %d after closing it", before, open, closed)
	}
}

// startThreads runs n goroutines at once, each on a thread of its own, so the
// process has n threads more than its test needs.
func startThreads(n int) {
	started, stop := make(chan bool), make(chan bool)
	for range n {
		go func() {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			started <- true
			<-stop
		}()
	}
	for range n {
		<-started
	}
	close(stop)
}
