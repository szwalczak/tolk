package cuda

import (
	"errors"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"tolk/internal/testutil"
)

// TestProcNames: every function has a symbol, each once, the driver's from
// cu and NVRTC's from nvrtc, and the versioned ones carry cuda.h's suffix.
func TestProcNames(t *testing.T) {
	seen := map[string]bool{}
	for p, name := range procNames {
		prefix := "cu"
		if proc(p) >= firstNVRTC {
			prefix = "nvrtc"
		}
		if !strings.HasPrefix(name, prefix) || seen[name] {
			t.Errorf("proc %d: %q, want a new name that starts with %q", p, name, prefix)
		}
		seen[name] = true
	}
	for _, name := range []string{"cuMemAlloc_v2", "cuMemFree_v2", "cuMemGetInfo_v2", "cuMemcpyHtoDAsync_v2",
		"cuMemcpyDtoHAsync_v2", "cuMemHostRegister_v2", "cuEventElapsedTime_v2"} {
		if !seen[name] {
			t.Errorf("no %s", name)
		}
	}
}

// TestResultName: the names of cuda.h and nvrtc.h, and a code that neither
// table has, by its number.
func TestResultName(t *testing.T) {
	for _, c := range []struct {
		p    proc
		r    int
		want string
	}{
		{cuInit, 0, "CUDA_SUCCESS"},
		{cuMemAlloc, 2, "CUDA_ERROR_OUT_OF_MEMORY"},
		{cuLaunchKernel, 700, "CUDA_ERROR_ILLEGAL_ADDRESS"},
		{cuInit, 999, "CUDA_ERROR_UNKNOWN"},
		{cuInit, 1234, "CUresult 1234"},
		{nvrtcVersion, 0, "NVRTC_SUCCESS"},
		{nvrtcCompileProgram, 6, "NVRTC_ERROR_COMPILATION"},
		{nvrtcGetErrorString, 17, "NVRTC_ERROR_TIME_TRACE_FILE_WRITE_FAILED"},
		{nvrtcCompileProgram, 18, "nvrtcResult 18"},
		{nvrtcCompileProgram, -1, "nvrtcResult -1"},
	} {
		if got := resultName(c.p, c.r); got != c.want {
			t.Errorf("resultName(%s, %d) = %q, want %q", procNames[c.p], c.r, got, c.want)
		}
	}
	err := error(&callError{cuMemAlloc, 2})
	if got, want := err.Error(), "cuda: cuMemAlloc_v2: CUDA_ERROR_OUT_OF_MEMORY"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
	if code(err) != 2 || code(errors.Join(errors.New("x"), err)) != 2 || code(errors.New("x")) != -1 {
		t.Error("code does not read a callError's result, or reads one where there is none")
	}
}

// TestNVRTCPaths: LLM_NVRTC alone, or each name newest first in bin\x64 and
// then bin; never a path that is not absolute.
func TestNVRTCPaths(t *testing.T) {
	got, err := nvrtcPaths(env(`CUDA_PATH=C:\CUDA\v13.5\`))
	want := []string{
		`C:\CUDA\v13.5\bin\x64\nvrtc64_130_0.dll`, `C:\CUDA\v13.5\bin\nvrtc64_130_0.dll`,
		`C:\CUDA\v13.5\bin\x64\nvrtc64_120_0.dll`, `C:\CUDA\v13.5\bin\nvrtc64_120_0.dll`,
	}
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("from CUDA_PATH: %q, %v, want %q", got, err, want)
	}
	got, err = nvrtcPaths(env(`CUDA_PATH=C:\CUDA`, `LLM_NVRTC=D:\n\nvrtc.dll`))
	if err != nil || !slices.Equal(got, []string{`D:\n\nvrtc.dll`}) {
		t.Errorf("from LLM_NVRTC: %q, %v", got, err)
	}
	for _, c := range []struct{ env, want string }{
		{"", "CUDA_PATH is not set"},
		{`CUDA_PATH=CUDA\v13.5`, "not an absolute path"},
		{`LLM_NVRTC=nvrtc64_130_0.dll`, "not an absolute path"},
	} {
		if _, err := nvrtcPaths(env(c.env)); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%q: %v, want an error with %q", c.env, err, c.want)
		}
	}
	for p, want := range map[string]bool{
		`C:\x`: true, `c:/x`: true, `Z:\`: true, `\\server\share\x.dll`: true,
		`x.dll`: false, `C:x`: false, `C:`: false, `C`: false, `\x`: false, `1:\x`: false, `@:\x`: false, `[:\x`: false, ``: false,
	} {
		if absolute(p) != want {
			t.Errorf("absolute(%q) = %v, want %v", p, !want, want)
		}
	}
}

// TestTarget: the card's own CUBIN if NVRTC knows it, PTX of the highest
// capability below it if the card is newer, an error if it is older.
func TestTarget(t *testing.T) {
	known := []int{75, 80, 86, 90, 120}
	for _, c := range []struct {
		cc    int
		arch  string
		cubin bool
	}{
		{75, "sm_75", true},
		{120, "sm_120", true},
		{89, "compute_86", false},
		{121, "compute_120", false},
	} {
		arch, cubin, err := target(c.cc, known)
		if arch != c.arch || cubin != c.cubin || err != nil {
			t.Errorf("target(%d) = %s, %v, %v, want %s, %v", c.cc, arch, cubin, err, c.arch, c.cubin)
		}
	}
	if _, _, err := target(70, known); err == nil || !strings.Contains(err.Error(), "7.0") {
		t.Errorf("target(70) = %v, want an error that names 7.0", err)
	}
}

// TestLayout: each value of a launch at a multiple of 8 bytes, a device
// pointer at its offset, constants as their bytes.
func TestLayout(t *testing.T) {
	buf := &Buffer{ptr: 0x10000, n: 64}
	vals, offs := layout([]Arg{
		Buf(buf, 12, 4),
		Bytes(uint32(7)),
		Bytes(struct{ A, B, C float32 }{1, 2, 3}),
		Bytes([2]int32{-1, 5}),
	})
	if want := []int{0, 8, 16, 32}; !slices.Equal(offs, want) {
		t.Errorf("offsets %v, want %v", offs, want)
	}
	want := slices.Concat(u64(0x1000c),
		[]byte{7, 0, 0, 0, 0, 0, 0, 0},
		[]byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0, 0},
		[]byte{0xff, 0xff, 0xff, 0xff, 5, 0, 0, 0})
	if !slices.Equal(vals, want) {
		t.Errorf("values\n% x, want\n% x", vals, want)
	}
	if vals, offs := layout(nil); vals != nil || offs != nil {
		t.Errorf("layout(nil) = %v, %v", vals, offs)
	}
}

// TestArgChecks: Buf's range, alignment and buffer, and Bytes' types and
// size.
func TestArgChecks(t *testing.T) {
	buf := &Buffer{ptr: 0x10000, n: 64}
	for _, c := range []struct{ off, n int }{{-4, 4}, {0, 0}, {0, 65}, {64, 1}, {1 << 62, 1 << 62}} {
		testutil.MustPanicWith(t, "Buf past the buffer", "cuda: the range", func() { Buf(buf, c.off, c.n) })
	}
	testutil.MustPanicWith(t, "Buf at 2", "cuda: an offset of 2", func() { Buf(buf, 2, 4) })
	testutil.MustPanicWith(t, "Buf of a released buffer", "cuda: a buffer used after its Release", func() { Buf(&Buffer{n: 64}, 0, 4) })
	if a := Buf(buf, 60, 4); a.buf != buf || a.off != 60 || a.size() != 8 {
		t.Errorf("Buf(60, 4) = %+v", a)
	}
	type bad struct {
		A float32
		B float64
	}
	for _, v := range []any{nil, 1, float64(1), uint8(1), "x", []float32{1}, bad{}, [2]uint16{}, &struct{}{}} {
		testutil.MustPanicWith(t, "Bytes of another type", "cuda: Bytes of", func() { Bytes(v) })
	}
	testutil.MustPanicWith(t, "Bytes of 0 bytes", "cuda: Bytes of 0", func() { Bytes(struct{}{}) })
	testutil.MustPanicWith(t, "Bytes past 4 KiB", "cuda: Bytes of 4100", func() { Bytes([1025]uint32{}) })
	if a := Bytes([1024]float32{}); len(a.bytes) != maxBytes || a.size() != maxBytes {
		t.Errorf("Bytes of 4 KiB has %d bytes", len(a.bytes))
	}
}

// TestCString: a copy with its byte 0, never a byte 0 within; and back.
func TestCString(t *testing.T) {
	var pin runtime.Pinner
	defer pin.Unpin()
	if got := peekString(cString(&pin, "tolk.cu")); got != "tolk.cu" {
		t.Errorf("cString round trip: %q", got)
	}
	testutil.MustPanicWith(t, "a byte 0", "cuda: a C string with a byte 0", func() { cString(&pin, "a\x00b") })
	if got := goString([]byte("T4\x00junk")); got != "T4" {
		t.Errorf("goString = %q", got)
	}
	if got := goString([]byte("T4")); got != "T4" {
		t.Errorf("goString without a byte 0 = %q", got)
	}
}

// TestOpen: derivation 2's calls in order, and what the device reads from
// them; the DLLs from System32 and from the first path that loads.
func TestOpen(t *testing.T) {
	f := newFake(t)
	f.missing[`C:\CUDA\v13.5\bin\x64\nvrtc64_130_0.dll`] = true
	d, err := open(cudaEnv)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"nvcuda.dll", `C:\CUDA\v13.5\bin\nvrtc64_130_0.dll`}; !slices.Equal(f.loaded, want) {
		t.Errorf("loaded %q, want %q", f.loaded, want)
	}
	want := []string{
		"cuInit", "cuDriverGetVersion", "nvrtcVersion", "cuDeviceGetCount", "cuDeviceGet", "cuDeviceGetName",
		"cuDeviceGetAttribute", "cuDeviceGetAttribute", "cuDeviceGetAttribute", "cuDeviceGetAttribute",
		"cuDeviceGetAttribute", "cuDeviceGetAttribute", "cuDeviceGetAttribute",
		"cuDeviceGetAttribute", "cuDeviceGetAttribute", "cuDeviceGetAttribute",
		"nvrtcGetNumSupportedArchs", "nvrtcGetSupportedArchs",
		"cuDevicePrimaryCtxRetain", "cuCtxSetCurrent", "cuStreamCreate", "cuEventCreate", "cuEventCreate",
	}
	if !slices.Equal(f.calls, want) {
		t.Errorf("calls\n%q, want\n%q", f.calls, want)
	}
	maj, min := d.Arch()
	drv, rtc := d.Versions()
	lim := Limits{SMs: 40, Warp: 32, Block: [3]int{1024, 1024, 64}, Grid: [3]int{1<<31 - 1, 65535, 65535}}
	if d.Name() != "Tesla T4" || maj != 7 || min != 5 || drv != 13050 || rtc != 13050 || d.Limits() != lim {
		t.Errorf("%q %d.%d, driver %d, NVRTC %d, %+v", d.Name(), maj, min, drv, rtc, d.Limits())
	}
	if !slices.Equal(d.archs, []int{75, 80, 86, 89, 90, 100, 120}) {
		t.Errorf("archs %v", d.archs)
	}
	if d.ctx == 0 || d.stream == 0 || d.start == 0 || d.stop == 0 || d.start == d.stop {
		t.Errorf("handles %#x %#x %#x %#x", d.ctx, d.stream, d.start, d.stop)
	}
	for sym, want := range map[string][]uintptr{
		"cuDeviceGetName":          {f.last["cuDeviceGetName"][0], 256, 0},
		"cuDevicePrimaryCtxRetain": {f.last["cuDevicePrimaryCtxRetain"][0], 0},
		"cuStreamCreate":           {f.last["cuStreamCreate"][0], 1}, // CU_STREAM_NON_BLOCKING
	} {
		if !slices.Equal(f.last[sym], want) {
			t.Errorf("%s(%#x), want %#x", sym, f.last[sym], want)
		}
	}
	f.archs = nil
	if d, err := open(cudaEnv); err != nil || len(d.archs) != 0 {
		t.Errorf("NVRTC that knows no capability: %v", err)
	}
}

// TestOpenErrors: each failure names what is missing, or the call and its
// result; and the stub's ErrUnsupported comes back itself.
func TestOpenErrors(t *testing.T) {
	for _, c := range []struct {
		name string
		set  func(f *fake)
		env  func(string) string
		want string
	}{
		{"no driver", func(f *fake) { f.missing["nvcuda.dll"] = true }, cudaEnv, "nvcuda.dll is not in System32"},
		{"no NVRTC", func(f *fake) {
			for _, p := range []string{`bin\x64\nvrtc64_130_0`, `bin\nvrtc64_130_0`, `bin\x64\nvrtc64_120_0`, `bin\nvrtc64_120_0`} {
				f.missing[`C:\CUDA\v13.5\`+p+".dll"] = true
			}
		}, cudaEnv, `no NVRTC: C:\CUDA\v13.5\bin\x64\nvrtc64_130_0.dll: the specified module could not be found` +
			"\n" + `C:\CUDA\v13.5\bin\nvrtc64_130_0.dll`},
		{"no CUDA_PATH", func(f *fake) {}, env(), "CUDA_PATH is not set"},
		{"old driver", func(f *fake) { f.absent["cuFuncGetParamInfo"] = true }, cudaEnv, "nvcuda.dll has no cuFuncGetParamInfo"},
		{"old NVRTC", func(f *fake) { f.absent["nvrtcGetPTX"] = true }, cudaEnv, "NVRTC has no nvrtcGetPTX"},
		{"cuInit", func(f *fake) { f.fail["cuInit"] = 100 }, cudaEnv, "cuda: cuInit: CUDA_ERROR_NO_DEVICE"},
		{"no device", func(f *fake) { f.fail["cuDeviceGetCount"] = 0 }, cudaEnv, "the driver sees no CUDA device"},
		{"name", func(f *fake) { f.fail["cuDeviceGetName"] = 101 }, cudaEnv, "cuDeviceGetName: CUDA_ERROR_INVALID_DEVICE"},
		{"stream", func(f *fake) { f.fail["cuStreamCreate"] = 2 }, cudaEnv, "cuStreamCreate: CUDA_ERROR_OUT_OF_MEMORY"},
	} {
		f := newFake(t)
		c.set(f)
		if d, err := open(c.env); d != nil || err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, %v, want an error with %q", c.name, d, err, c.want)
		}
	}
	newFake(t)
	loadDLL = sysLoadDLL
	if runtime.GOOS != "windows" || runtime.GOARCH != "amd64" {
		if _, err := open(cudaEnv); err != ErrUnsupported {
			t.Errorf("the stub: %v, want ErrUnsupported", err)
		}
		if _, err := Default(); err != ErrUnsupported {
			t.Errorf("Default: %v, want ErrUnsupported", err)
		}
		testutil.MustPanic(t, "the stub's procAddr", func() { sysProcAddr(1, "cuInit") })
		testutil.MustPanic(t, "the stub's call", func() { sysCall(1) })
	}
}

// TestCompile: NVRTC's calls in order, D7's options for the card's own
// CUBIN, or for PTX of a lower capability, and the module loaded with the
// context current.
func TestCompile(t *testing.T) {
	f := newFake(t)
	d := f.open()
	m, err := d.Compile(`extern "C" __global__ void k() {}`)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"nvrtcCreateProgram", "nvrtcCompileProgram", "nvrtcGetCUBINSize", "nvrtcGetCUBIN",
		"nvrtcDestroyProgram", "cuCtxSetCurrent", "cuModuleLoadData"}
	if !slices.Equal(f.calls, want) || m.mod == 0 || f.src != `extern "C" __global__ void k() {}` {
		t.Errorf("calls %q, module %#x, source %q", f.calls, m.mod, f.src)
	}
	if want := []string{"--gpu-architecture=sm_75", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
		"--std=c++17", "--generate-line-info"}; !slices.Equal(f.opts, want) {
		t.Errorf("options %q, want %q", f.opts, want)
	}
	f.calls, d.archs = nil, []int{60, 70}
	if _, err := d.Compile("k"); err != nil || !slices.Contains(f.calls, "nvrtcGetPTX") || f.opts[0] != "--gpu-architecture=compute_70" {
		t.Errorf("a card newer than NVRTC: %v, %q, %q", err, f.calls, f.opts)
	}
	d.archs = []int{80}
	if _, err := d.Compile("k"); err == nil || !strings.Contains(err.Error(), "none of 7.5") {
		t.Errorf("a card older than NVRTC: %v", err)
	}
}

// TestCompileErrors: a source with an error gives NVRTC's log, which names
// its line; any other failure names its call; the program is destroyed
// either way.
func TestCompileErrors(t *testing.T) {
	f := newFake(t)
	d := f.open()
	_, err := d.Compile("x = y; // error")
	if err == nil || !strings.HasPrefix(err.Error(), "cuda: compile: tolk.cu(3): error: identifier \"y\" is undefined") ||
		strings.HasSuffix(err.Error(), "\n") || !slices.Contains(f.calls, "nvrtcDestroyProgram") {
		t.Errorf("%v, calls %q", err, f.calls)
	}
	for sym, want := range map[string]string{
		"nvrtcCreateProgram":     "nvrtcCreateProgram: NVRTC_ERROR_OUT_OF_MEMORY",
		"nvrtcCompileProgram":    "nvrtcCompileProgram: NVRTC_ERROR_OUT_OF_MEMORY",
		"nvrtcGetCUBINSize":      "nvrtcGetCUBINSize: NVRTC_ERROR_OUT_OF_MEMORY",
		"nvrtcGetCUBIN":          "nvrtcGetCUBIN: NVRTC_ERROR_OUT_OF_MEMORY",
		"nvrtcGetProgramLogSize": "nvrtcGetProgramLogSize: NVRTC_ERROR_OUT_OF_MEMORY",
		"cuModuleLoadData":       "cuModuleLoadData: CUDA_ERROR_OUT_OF_MEMORY",
		"cuCtxSetCurrent":        "cuCtxSetCurrent: CUDA_ERROR_OUT_OF_MEMORY",
	} {
		f.fail, f.calls = map[string]int{sym: 1}, nil
		if sym == "cuModuleLoadData" || sym == "cuCtxSetCurrent" {
			f.fail[sym] = 2
		}
		src := "k"
		if sym == "nvrtcGetProgramLogSize" {
			src = "error"
		}
		if m, err := d.Compile(src); m != nil || err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, %v, want %q", sym, m, err, want)
		}
		if created := slices.Contains(f.calls, "nvrtcCreateProgram") && sym != "nvrtcCreateProgram"; created != slices.Contains(f.calls, "nvrtcDestroyProgram") {
			t.Errorf("%s: calls %q: a program created and not destroyed, or the reverse", sym, f.calls)
		}
	}
}

// TestKernel: a kernel's limits and its parameters' sizes, read until
// cuFuncGetParamInfo's CUDA_ERROR_INVALID_VALUE; a kernel that the module
// lacks; a module released.
func TestKernel(t *testing.T) {
	f := newFake(t)
	d := f.open()
	m, _ := d.Compile("k")
	f.calls = nil
	k, err := m.Kernel("k")
	if err != nil || k.Name != "k" || k.MaxThreads != 1024 || k.Registers != 32 || k.Local != 16 || !slices.Equal(k.Params, []int{8, 8, 16}) || k.fn == 0 {
		t.Fatalf("%+v, %v", k, err)
	}
	want := []string{"cuCtxSetCurrent", "cuModuleGetFunction", "cuFuncGetAttribute", "cuFuncGetAttribute", "cuFuncGetAttribute",
		"cuFuncGetParamInfo", "cuFuncGetParamInfo", "cuFuncGetParamInfo", "cuFuncGetParamInfo"}
	if !slices.Equal(f.calls, want) {
		t.Errorf("calls %q, want %q", f.calls, want)
	}
	f.params = nil
	if k, err := m.Kernel("none"); err != nil || len(k.Params) != 0 {
		t.Errorf("a kernel without parameters: %+v, %v", k, err)
	}
	if _, err := m.Kernel("missing"); err == nil || err.Error() != `cuda: no kernel "missing" in the module` {
		t.Errorf("missing: %v", err)
	}
	for sym, r := range map[string]int{"cuModuleGetFunction": 201, "cuFuncGetAttribute": 400, "cuFuncGetParamInfo": 400} {
		f.fail = map[string]int{sym: r}
		if k, err := m.Kernel("k"); k != nil || err == nil || !strings.Contains(err.Error(), sym+": CUDA_ERROR_INVALID_") {
			t.Errorf("%s: %v, %v", sym, k, err)
		}
	}
	f.fail = nil
	m.Release()
	testutil.MustPanicWith(t, "Kernel after Release", "cuda: a module used after its Release", func() { m.Kernel("k") })
	testutil.MustPanicWith(t, "Release twice", "cuda: a module used after its Release", m.Release)
	m, _ = d.Compile("k")
	f.fail = map[string]int{"cuModuleUnload": 700}
	testutil.MustPanicWith(t, "Release at a driver's error", "cuda: cuModuleUnload: CUDA_ERROR_ILLEGAL_ADDRESS", m.Release)
}

// TestBuffers: a buffer zeroed on the stream, its errors, Release; memory
// locked at a page's start, its view after Unlock; Memory.
func TestBuffers(t *testing.T) {
	f := newFake(t)
	d := f.open()
	b, err := d.NewBuffer(100)
	if err != nil || b.Len() != 100 || b.ptr == 0 {
		t.Fatalf("%+v, %v", b, err)
	}
	if want := []string{"cuCtxSetCurrent", "cuMemAlloc_v2", "cuMemsetD8Async"}; !slices.Equal(f.calls, want) {
		t.Errorf("calls %q, want %q", f.calls, want)
	}
	f.calls = nil
	b.Release()
	if want := []string{"cuCtxSetCurrent", "cuMemFree_v2"}; !slices.Equal(f.calls, want) || b.ptr != 0 {
		t.Errorf("Release: calls %q, pointer %#x", f.calls, b.ptr)
	}
	testutil.MustPanicWith(t, "Release twice", "cuda: a buffer used after its Release", b.Release)
	testutil.MustPanicWith(t, "a buffer of 0 bytes", "cuda: a buffer of 0 bytes", func() { d.NewBuffer(0) })
	for sym, want := range map[string]string{"cuMemAlloc_v2": "CUDA_ERROR_OUT_OF_MEMORY", "cuMemsetD8Async": "CUDA_ERROR_OUT_OF_MEMORY"} {
		f.fail = map[string]int{sym: 2}
		if b, err := d.NewBuffer(4); b != nil || err == nil || err.Error() != "cuda: "+sym+": "+want {
			t.Errorf("%s: %v, %v", sym, b, err)
		}
	}
	f.fail = nil
	b, _ = d.NewBuffer(4)
	f.fail = map[string]int{"cuMemFree_v2": 700}
	testutil.MustPanicWith(t, "Release at a driver's error", "cuda: cuMemFree_v2: CUDA_ERROR_ILLEGAL_ADDRESS", b.Release)

	f.fail, f.calls = nil, nil
	l, err := d.Lock(10)
	if err != nil {
		t.Fatal(err)
	}
	p := uintptr(unsafe.Pointer(&l.mem[0]))
	if len(l.mem) != 10 || cap(l.mem) != 10 || p%page != 0 || len(l.Floats()) != 2 {
		t.Errorf("%d bytes of capacity %d at %#x, %d floats", len(l.mem), cap(l.mem), p, len(l.Floats()))
	}
	if want := []string{"cuCtxSetCurrent", "cuMemHostRegister_v2"}; !slices.Equal(f.calls, want) {
		t.Errorf("calls %q, want %q", f.calls, want)
	}
	if a, want := f.last["cuMemHostRegister_v2"], []uintptr{p, 10, 0}; !slices.Equal(a, want) {
		t.Errorf("cuMemHostRegister_v2(%#x), want %#x", a, want)
	}
	l.Floats()[1] = 3
	l.Unlock()
	if l.Floats()[1] != 3 || f.calls[len(f.calls)-1] != "cuMemHostUnregister" {
		t.Errorf("after Unlock: %v, calls %q", l.Floats(), f.calls)
	}
	testutil.MustPanicWith(t, "Unlock twice", "cuda: memory unlocked twice", l.Unlock)
	testutil.MustPanicWith(t, "Lock of 0 bytes", "cuda: 0 bytes to lock", func() { d.Lock(0) })
	f.fail = map[string]int{"cuMemHostRegister_v2": 712}
	if l, err := d.Lock(4); l != nil || err == nil || !strings.Contains(err.Error(), "HOST_MEMORY_ALREADY_REGISTERED") {
		t.Errorf("Lock at a driver's error: %v, %v", l, err)
	}
	f.fail = nil
	l, _ = d.Lock(4)
	f.fail = map[string]int{"cuMemHostUnregister": 713}
	testutil.MustPanicWith(t, "Unlock at a driver's error", "cuda: cuMemHostUnregister", l.Unlock)

	f.fail = nil
	if free, total := d.Memory(); free != 15<<30 || total != 16<<30 {
		t.Errorf("Memory = %d, %d", free, total)
	}
	f.fail = map[string]int{"cuMemGetInfo_v2": 201}
	testutil.MustPanicWith(t, "Memory at a driver's error", "cuda: cuMemGetInfo_v2", func() { d.Memory() })
}
