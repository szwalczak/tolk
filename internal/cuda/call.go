package cuda

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"unsafe"
)

// The operating system's three calls (D6, derivation 1): a DLL loaded by its
// absolute path, or from System32 alone; a function of it by its symbol; and
// a C function called by its address, with integers and pointers only, which
// returns RAX. On windows/amd64 they are LoadLibraryExW, GetProcAddress and
// syscall.SyscallN (call_windows.go); elsewhere loadDLL returns
// ErrUnsupported (call_other.go). They are variables so that the tests of
// every platform put a fake driver behind them (D12).
var (
	loadDLL  = sysLoadDLL
	procAddr = sysProcAddr
	call     = sysCall
)

// proc names a function of the two DLLs: an index into procNames. The
// functions before firstNVRTC are nvcuda.dll's, the rest NVRTC's.
type proc int

const (
	cuInit proc = iota
	cuDriverGetVersion
	cuDeviceGetCount
	cuDeviceGet
	cuDeviceGetName
	cuDeviceGetAttribute
	cuDevicePrimaryCtxRetain
	cuCtxSetCurrent
	cuStreamCreate
	cuStreamSynchronize
	cuEventCreate
	cuEventRecord
	cuEventElapsedTime
	cuMemGetInfo
	cuMemAlloc
	cuMemFree
	cuMemsetD8Async
	cuMemcpyHtoDAsync
	cuMemcpyDtoHAsync
	cuMemHostRegister
	cuMemHostUnregister
	cuModuleLoadData
	cuModuleUnload
	cuModuleGetFunction
	cuFuncGetAttribute
	cuFuncGetParamInfo
	cuLaunchKernel
	cuGetErrorName

	nvrtcVersion
	nvrtcGetNumSupportedArchs
	nvrtcGetSupportedArchs
	nvrtcCreateProgram
	nvrtcCompileProgram
	nvrtcGetProgramLogSize
	nvrtcGetProgramLog
	nvrtcGetCUBINSize
	nvrtcGetCUBIN
	nvrtcGetPTXSize
	nvrtcGetPTX
	nvrtcDestroyProgram
	nvrtcGetErrorString

	nProcs

	firstNVRTC = nvrtcVersion
)

// procNames are the symbols themselves (D6). cuda.h makes most of the public
// names macros for a versioned symbol, cuMemAlloc for cuMemAlloc_v2, and
// without the header the package calls the symbol that the macro stands for
// in CUDA 13.5's cuda.h, without the per-thread default stream. The
// tests of the names on the card are TestProcs and TestResultNames.
// cuGetErrorName and nvrtcGetErrorString serve only the test that checks the
// tables of names below against the libraries' own.
var procNames = [nProcs]string{
	cuInit:                    "cuInit",
	cuDriverGetVersion:        "cuDriverGetVersion",
	cuDeviceGetCount:          "cuDeviceGetCount",
	cuDeviceGet:               "cuDeviceGet",
	cuDeviceGetName:           "cuDeviceGetName",
	cuDeviceGetAttribute:      "cuDeviceGetAttribute",
	cuDevicePrimaryCtxRetain:  "cuDevicePrimaryCtxRetain",
	cuCtxSetCurrent:           "cuCtxSetCurrent",
	cuStreamCreate:            "cuStreamCreate",
	cuStreamSynchronize:       "cuStreamSynchronize",
	cuEventCreate:             "cuEventCreate",
	cuEventRecord:             "cuEventRecord",
	cuEventElapsedTime:        "cuEventElapsedTime_v2",
	cuMemGetInfo:              "cuMemGetInfo_v2",
	cuMemAlloc:                "cuMemAlloc_v2",
	cuMemFree:                 "cuMemFree_v2",
	cuMemsetD8Async:           "cuMemsetD8Async",
	cuMemcpyHtoDAsync:         "cuMemcpyHtoDAsync_v2",
	cuMemcpyDtoHAsync:         "cuMemcpyDtoHAsync_v2",
	cuMemHostRegister:         "cuMemHostRegister_v2",
	cuMemHostUnregister:       "cuMemHostUnregister",
	cuModuleLoadData:          "cuModuleLoadData",
	cuModuleUnload:            "cuModuleUnload",
	cuModuleGetFunction:       "cuModuleGetFunction",
	cuFuncGetAttribute:        "cuFuncGetAttribute",
	cuFuncGetParamInfo:        "cuFuncGetParamInfo",
	cuLaunchKernel:            "cuLaunchKernel",
	cuGetErrorName:            "cuGetErrorName",
	nvrtcVersion:              "nvrtcVersion",
	nvrtcGetNumSupportedArchs: "nvrtcGetNumSupportedArchs",
	nvrtcGetSupportedArchs:    "nvrtcGetSupportedArchs",
	nvrtcCreateProgram:        "nvrtcCreateProgram",
	nvrtcCompileProgram:       "nvrtcCompileProgram",
	nvrtcGetProgramLogSize:    "nvrtcGetProgramLogSize",
	nvrtcGetProgramLog:        "nvrtcGetProgramLog",
	nvrtcGetCUBINSize:         "nvrtcGetCUBINSize",
	nvrtcGetCUBIN:             "nvrtcGetCUBIN",
	nvrtcGetPTXSize:           "nvrtcGetPTXSize",
	nvrtcGetPTX:               "nvrtcGetPTX",
	nvrtcDestroyProgram:       "nvrtcDestroyProgram",
	nvrtcGetErrorString:       "nvrtcGetErrorString",
}

// The CUresults that the package tells apart, from cuda.h.
const (
	cudaSuccess           = 0
	cudaErrorInvalidValue = 1
	cudaErrorNotFound     = 500
)

// nvrtcErrorCompilation is NVRTC_ERROR_COMPILATION: a source with an error,
// whose log says where.
const nvrtcErrorCompilation = 6

// cuNames are the names of cuda.h's CUresults, which the driver's
// cuGetErrorName also gives (TestResultNames).
var cuNames = map[int]string{
	0: "CUDA_SUCCESS", 1: "CUDA_ERROR_INVALID_VALUE", 2: "CUDA_ERROR_OUT_OF_MEMORY",
	3: "CUDA_ERROR_NOT_INITIALIZED", 4: "CUDA_ERROR_DEINITIALIZED", 5: "CUDA_ERROR_PROFILER_DISABLED",
	6: "CUDA_ERROR_PROFILER_NOT_INITIALIZED", 7: "CUDA_ERROR_PROFILER_ALREADY_STARTED",
	8: "CUDA_ERROR_PROFILER_ALREADY_STOPPED", 34: "CUDA_ERROR_STUB_LIBRARY",
	36: "CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER", 46: "CUDA_ERROR_DEVICE_UNAVAILABLE",
	47: "CUDA_ERROR_MULTICAST_RESOURCE_FULL", 100: "CUDA_ERROR_NO_DEVICE", 101: "CUDA_ERROR_INVALID_DEVICE",
	102: "CUDA_ERROR_DEVICE_NOT_LICENSED", 200: "CUDA_ERROR_INVALID_IMAGE", 201: "CUDA_ERROR_INVALID_CONTEXT",
	202: "CUDA_ERROR_CONTEXT_ALREADY_CURRENT", 205: "CUDA_ERROR_MAP_FAILED", 206: "CUDA_ERROR_UNMAP_FAILED",
	207: "CUDA_ERROR_ARRAY_IS_MAPPED", 208: "CUDA_ERROR_ALREADY_MAPPED", 209: "CUDA_ERROR_NO_BINARY_FOR_GPU",
	210: "CUDA_ERROR_ALREADY_ACQUIRED", 211: "CUDA_ERROR_NOT_MAPPED", 212: "CUDA_ERROR_NOT_MAPPED_AS_ARRAY",
	213: "CUDA_ERROR_NOT_MAPPED_AS_POINTER", 214: "CUDA_ERROR_ECC_UNCORRECTABLE",
	215: "CUDA_ERROR_UNSUPPORTED_LIMIT", 216: "CUDA_ERROR_CONTEXT_ALREADY_IN_USE",
	217: "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED", 218: "CUDA_ERROR_INVALID_PTX",
	219: "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT", 220: "CUDA_ERROR_NVLINK_UNCORRECTABLE",
	221: "CUDA_ERROR_JIT_COMPILER_NOT_FOUND", 222: "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
	223: "CUDA_ERROR_JIT_COMPILATION_DISABLED", 224: "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY",
	225: "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC", 226: "CUDA_ERROR_CONTAINED",
	227: "CUDA_ERROR_INSUFFICIENT_LOADER_VERSION", 300: "CUDA_ERROR_INVALID_SOURCE",
	301: "CUDA_ERROR_FILE_NOT_FOUND", 302: "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND",
	303: "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED", 304: "CUDA_ERROR_OPERATING_SYSTEM",
	400: "CUDA_ERROR_INVALID_HANDLE", 401: "CUDA_ERROR_ILLEGAL_STATE", 402: "CUDA_ERROR_LOSSY_QUERY",
	500: "CUDA_ERROR_NOT_FOUND", 600: "CUDA_ERROR_NOT_READY", 700: "CUDA_ERROR_ILLEGAL_ADDRESS",
	701: "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES", 702: "CUDA_ERROR_LAUNCH_TIMEOUT",
	703: "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING", 704: "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED",
	705: "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED", 708: "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE",
	709: "CUDA_ERROR_CONTEXT_IS_DESTROYED", 710: "CUDA_ERROR_ASSERT", 711: "CUDA_ERROR_TOO_MANY_PEERS",
	712: "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED", 713: "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED",
	714: "CUDA_ERROR_HARDWARE_STACK_ERROR", 715: "CUDA_ERROR_ILLEGAL_INSTRUCTION",
	716: "CUDA_ERROR_MISALIGNED_ADDRESS", 717: "CUDA_ERROR_INVALID_ADDRESS_SPACE",
	718: "CUDA_ERROR_INVALID_PC", 719: "CUDA_ERROR_LAUNCH_FAILED",
	720: "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE", 721: "CUDA_ERROR_TENSOR_MEMORY_LEAK",
	800: "CUDA_ERROR_NOT_PERMITTED", 801: "CUDA_ERROR_NOT_SUPPORTED", 802: "CUDA_ERROR_SYSTEM_NOT_READY",
	803: "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH", 804: "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE",
	805: "CUDA_ERROR_MPS_CONNECTION_FAILED", 806: "CUDA_ERROR_MPS_RPC_FAILURE",
	807: "CUDA_ERROR_MPS_SERVER_NOT_READY", 808: "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED",
	809: "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED", 810: "CUDA_ERROR_MPS_CLIENT_TERMINATED",
	811: "CUDA_ERROR_CDP_NOT_SUPPORTED", 812: "CUDA_ERROR_CDP_VERSION_MISMATCH",
	900: "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED", 901: "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
	902: "CUDA_ERROR_STREAM_CAPTURE_MERGE", 903: "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
	904: "CUDA_ERROR_STREAM_CAPTURE_UNJOINED", 905: "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
	906: "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT", 907: "CUDA_ERROR_CAPTURED_EVENT",
	908: "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD", 909: "CUDA_ERROR_TIMEOUT",
	910: "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE", 911: "CUDA_ERROR_EXTERNAL_DEVICE",
	912: "CUDA_ERROR_INVALID_CLUSTER_SIZE", 913: "CUDA_ERROR_FUNCTION_NOT_LOADED",
	914: "CUDA_ERROR_INVALID_RESOURCE_TYPE", 915: "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION",
	916: "CUDA_ERROR_KEY_ROTATION", 917: "CUDA_ERROR_STREAM_DETACHED",
	918: "CUDA_ERROR_GRAPH_RECAPTURE_FAILURE", 919: "CUDA_ERROR_FABRIC_NOT_READY",
	999: "CUDA_ERROR_UNKNOWN",
}

// nvrtcNames are the names of nvrtc.h's nvrtcResults, 0 to 17, which
// nvrtcGetErrorString also gives (TestResultNames).
var nvrtcNames = []string{
	"NVRTC_SUCCESS", "NVRTC_ERROR_OUT_OF_MEMORY", "NVRTC_ERROR_PROGRAM_CREATION_FAILURE",
	"NVRTC_ERROR_INVALID_INPUT", "NVRTC_ERROR_INVALID_PROGRAM", "NVRTC_ERROR_INVALID_OPTION",
	"NVRTC_ERROR_COMPILATION", "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE",
	"NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION", "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION",
	"NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID", "NVRTC_ERROR_INTERNAL_ERROR",
	"NVRTC_ERROR_TIME_FILE_WRITE_FAILED", "NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED",
	"NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED", "NVRTC_ERROR_PCH_CREATE", "NVRTC_ERROR_CANCELLED",
	"NVRTC_ERROR_TIME_TRACE_FILE_WRITE_FAILED",
}

// resultName is the name of the result r of the function p: a CUresult of
// nvcuda.dll's functions, an nvrtcResult of NVRTC's. A code that its table
// lacks, from a newer library, is named by its number: "CUresult 1234".
func resultName(p proc, r int) string {
	if p < firstNVRTC {
		if s, ok := cuNames[r]; ok {
			return s
		}
		return "CUresult " + strconv.Itoa(r)
	}
	if r >= 0 && r < len(nvrtcNames) {
		return nvrtcNames[r]
	}
	return "nvrtcResult " + strconv.Itoa(r)
}

// callError is a call's failure: the function and its result, which Error
// names as "cuda: cuMemAlloc_v2: CUDA_ERROR_OUT_OF_MEMORY".
type callError struct {
	p    proc
	code int
}

func (e *callError) Error() string {
	return "cuda: " + procNames[e.p] + ": " + resultName(e.p, e.code)
}

// code is the result of err's call, if err is a callError, and −1
// otherwise.
func code(err error) int {
	if e, ok := errors.AsType[*callError](err); ok {
		return e.code
	}
	return -1
}

// procs are the addresses of the functions of the two DLLs, by proc.
type procs [nProcs]uintptr

// do calls p with args and returns nil if it returns its library's success,
// 0, and otherwise a callError. Both libraries return a 32-bit enum, in EAX:
// the upper half of RAX, which call returns, is not part of the result.
// Every Go pointer among args must be pinned for the call (addr).
func (f *procs) do(p proc, args ...uintptr) error {
	if r := int(int32(call(f[p], args...))); r != 0 {
		return &callError{p, r}
	}
	return nil
}

// load returns the addresses of procNames from nvcuda.dll, loaded from
// System32 alone, and NVRTC, loaded from the first of nvrtcPaths(getenv)
// that loads (D6). An error names the DLL that is missing and every place it
// was looked for, or the symbol that a DLL lacks: a driver older than 12.4
// lacks cuFuncGetParamInfo (D11). Where the operating system has no such
// DLLs, it returns ErrUnsupported itself.
func load(getenv func(string) string) (*procs, error) {
	drv, err := loadDLL("nvcuda.dll", true)
	if errors.Is(err, ErrUnsupported) {
		return nil, ErrUnsupported
	}
	if err != nil {
		return nil, fmt.Errorf("cuda: nvcuda.dll is not in System32, where NVIDIA's driver installs it: %w", err)
	}
	paths, err := nvrtcPaths(getenv)
	if err != nil {
		return nil, err
	}
	var rtc uintptr
	var errs []error
	for _, p := range paths {
		if rtc, err = loadDLL(p, false); err == nil {
			break
		}
		errs = append(errs, fmt.Errorf("%s: %w", p, err))
	}
	if rtc == 0 {
		return nil, fmt.Errorf("cuda: no NVRTC: %w", errors.Join(errs...))
	}
	f := new(procs)
	for p := range nProcs {
		dll, name := drv, "nvcuda.dll"
		if p >= firstNVRTC {
			dll, name = rtc, "NVRTC"
		}
		if f[p], err = procAddr(dll, procNames[p]); err != nil {
			return nil, fmt.Errorf("cuda: %s has no %s: %w", name, procNames[p], err)
		}
	}
	return f, nil
}

// The names of NVRTC's DLL, newest first: CUDA 13's, then CUDA 12's (D6).
var nvrtcDLLs = []string{"nvrtc64_130_0.dll", "nvrtc64_120_0.dll"}

// nvrtcPaths are the absolute paths at which load looks for NVRTC, in
// order, from the environment that getenv reads (D6):
//   - LLM_NVRTC alone, if it is set;
//   - otherwise each of nvrtcDLLs, newest first, in CUDA_PATH's bin\x64, where
//     CUDA 13 installs it, and then its bin, where CUDA 12 does.
//
// The search path is never used, so that a DLL planted in the working
// directory is never loaded: a path that is not absolute is an error, as is
// a CUDA_PATH that is not set.
func nvrtcPaths(getenv func(string) string) ([]string, error) {
	if p := getenv("LLM_NVRTC"); p != "" {
		if !absolute(p) {
			return nil, fmt.Errorf("cuda: LLM_NVRTC=%s is not an absolute path", p)
		}
		return []string{p}, nil
	}
	root := strings.TrimRight(getenv("CUDA_PATH"), `\/`)
	if root == "" {
		return nil, errors.New("cuda: no NVRTC: CUDA_PATH is not set, nor LLM_NVRTC (is the CUDA Toolkit installed?)")
	}
	if !absolute(root) {
		return nil, fmt.Errorf("cuda: CUDA_PATH=%s is not an absolute path", root)
	}
	var paths []string
	for _, name := range nvrtcDLLs {
		for _, dir := range []string{`\bin\x64\`, `\bin\`} {
			paths = append(paths, root+dir+name)
		}
	}
	return paths, nil
}

// absolute says whether p is an absolute path of Windows: a drive's,
// C:\ or C:/, or a share's, \\server.
func absolute(p string) bool {
	drive := len(p) >= 3 && ('A' <= p[0]&^0x20 && p[0]&^0x20 <= 'Z') && p[1] == ':' && (p[2] == '\\' || p[2] == '/')
	return drive || strings.HasPrefix(p, `\\`)
}

// addr pins *v with pin and returns its address, for a call that reads or
// writes it. v must point into Go's heap: Pin moves a new(T) there. The
// caller unpins it once the driver is done with it, after the call or, for an
// asynchronous copy, after the stream reaches it (derivation 1). Rule 4 of
// unsafe.Pointer does not keep it alive here, since call is a variable, not
// syscall.SyscallN itself.
func addr[T any](pin *runtime.Pinner, v *T) uintptr {
	pin.Pin(v)
	return uintptr(unsafe.Pointer(v))
}

// cString pins a copy of s with a byte 0 after it, and returns its address.
// It panics at a byte 0 within s, which C would read as its end.
func cString(pin *runtime.Pinner, s string) uintptr {
	if strings.IndexByte(s, 0) >= 0 {
		panic(fmt.Sprintf("cuda: a C string with a byte 0 in it: %q", s))
	}
	b := append([]byte(s), 0)
	return addr(pin, &b[0])
}

// goString is the C string that b holds, up to its first byte 0.
func goString(b []byte) string {
	s, _, _ := bytes.Cut(b, []byte{0})
	return string(s)
}
