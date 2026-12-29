package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
)

// Module is CUDA C compiled at run time by NVRTC and loaded into the
// context, a CUmodule (D7): no nvcc is needed, as no Xcode is for Metal.
type Module struct {
	dev *Device
	mod uintptr // 0 once released
}

// Kernel is a function of a module, ready to launch, with what the driver
// says of it: the most threads of a block (cuFuncGetAttribute, which the
// registers it needs may lower below the card's), its registers a thread,
// its local memory a thread in bytes, where the compiler keeps what it could
// not keep in registers (spills, and arrays indexed at run time), and the
// size in bytes of each of its parameters, in order (cuFuncGetParamInfo,
// D11).
type Kernel struct {
	Name                         string
	MaxThreads, Registers, Local int
	Params                       []int

	mod *Module
	fn  uintptr // the CUfunction
}

// The CUfunction_attributes that Kernel reads, from cuda.h.
const (
	funcMaxThreads = 0
	funcLocalBytes = 3
	funcNumRegs    = 4
)

// options are NVRTC's options of D7 but the architecture, every default
// said: no multiply and add contracted unless the source says fmaf,
// subnormals kept, division and square roots correctly rounded, and the line
// info by which compute-sanitizer names a source line. Never
// --use_fast_math.
var options = []string{
	"--fmad=false",
	"--ftz=false",
	"--prec-div=true",
	"--prec-sqrt=true",
	"--std=c++17",
	"--generate-line-info",
}

// sourceName is the file name that NVRTC's log gives the source.
const sourceName = "tolk.cu"

// Compile compiles the CUDA C source src with NVRTC, by D7's options, for
// target's architecture, and loads the image into the context
// (cuModuleLoadData). A source that does not compile gives an error that
// carries NVRTC's log, whose lines name the place as "tolk.cu(LINE): error:
// …", and the line of source beneath with a caret under the column. A source
// that compiles with warnings gives its module and no error.
func (d *Device) Compile(src string) (*Module, error) {
	arch, cubin, err := target(10*d.major+d.minor, d.archs)
	if err != nil {
		return nil, err
	}
	image, err := d.compile(src, append([]string{"--gpu-architecture=" + arch}, options...), cubin)
	if err != nil {
		return nil, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	mod := new(uintptr)
	if err := d.on(func() error { return d.fn.do(cuModuleLoadData, addr(&pin, mod), addr(&pin, &image[0])) }); err != nil {
		return nil, err
	}
	return &Module{dev: d, mod: *mod}, nil
}

// target is the architecture that Compile compiles for, from the card's
// compute capability cc, 10·major + minor, and the capabilities that NVRTC
// compiles a CUBIN for, known, in ascending order (D7):
//   - the card's own, sm_XY, as a CUBIN, if NVRTC knows it;
//   - otherwise, for a card newer than NVRTC, PTX of the highest capability
//     below cc that NVRTC knows, compute_XY, which the driver compiles on
//     loading;
//   - an error for a card older than every capability NVRTC knows.
func target(cc int, known []int) (arch string, cubin bool, err error) {
	best := -1
	for _, k := range known {
		if k == cc {
			return fmt.Sprintf("sm_%d", cc), true, nil
		}
		if k < cc {
			best = k
		}
	}
	if best < 0 {
		return "", false, fmt.Errorf("cuda: NVRTC compiles for none of %d.%d and below: it knows %v", cc/10, cc%10, known)
	}
	return fmt.Sprintf("compute_%d", best), false, nil
}

// compile runs NVRTC on src with opts, and returns the image: the CUBIN if
// cubin, and the PTX otherwise. The program is destroyed before it returns.
// A source with an error gives an error that carries the log; any other
// failure names its call.
func (d *Device) compile(src string, opts []string, cubin bool) ([]byte, error) {
	var pin runtime.Pinner
	defer pin.Unpin()
	prog := new(uintptr)
	if err := d.fn.do(nvrtcCreateProgram, addr(&pin, prog), cString(&pin, src), cString(&pin, sourceName), 0, 0, 0); err != nil {
		return nil, err
	}
	defer d.fn.do(nvrtcDestroyProgram, addr(&pin, prog)) // its own error cannot change the result
	ptrs := make([]uintptr, len(opts))
	for i, o := range opts {
		ptrs[i] = cString(&pin, o)
	}
	if err := d.fn.do(nvrtcCompileProgram, *prog, uintptr(len(opts)), addr(&pin, &ptrs[0])); err != nil {
		if code(err) != nvrtcErrorCompilation {
			return nil, err
		}
		log, lerr := d.output(*prog, nvrtcGetProgramLogSize, nvrtcGetProgramLog)
		return nil, errors.Join(fmt.Errorf("cuda: compile: %s", strings.TrimSpace(goString(log))), lerr)
	}
	if cubin {
		return d.output(*prog, nvrtcGetCUBINSize, nvrtcGetCUBIN)
	}
	return d.output(*prog, nvrtcGetPTXSize, nvrtcGetPTX)
}

// output is an output of the program prog: its size from size, then its
// bytes from get, as NVRTC gives its log, CUBIN and PTX.
func (d *Device) output(prog uintptr, size, get proc) ([]byte, error) {
	var pin runtime.Pinner
	defer pin.Unpin()
	n := new(uintptr)
	if err := d.fn.do(size, prog, addr(&pin, n)); err != nil {
		return nil, err
	}
	b := make([]byte, max(*n, 1))
	return b[:*n], d.fn.do(get, prog, addr(&pin, &b[0]))
}

// Kernel returns the kernel name of the module, with its limits and its
// parameters' sizes. cuFuncGetParamInfo answers CUDA_ERROR_INVALID_VALUE at
// the index past the last parameter, which ends the list. An error names a
// kernel that the module lacks; a kernel of C++, without extern "C", has a
// mangled name that no plain name matches.
func (m *Module) Kernel(name string) (*Kernel, error) {
	live(m.mod, "a module used after its Release")
	var pin runtime.Pinner
	defer pin.Unpin()
	d := m.dev
	fn := new(uintptr)
	k := &Kernel{Name: name, mod: m}
	err := d.on(func() error {
		if err := d.fn.do(cuModuleGetFunction, addr(&pin, fn), m.mod, cString(&pin, name)); err != nil {
			if code(err) == cudaErrorNotFound {
				return fmt.Errorf("cuda: no kernel %q in the module", name)
			}
			return err
		}
		s := steps{f: d.fn}
		threads, regs, local := new(int32), new(int32), new(int32)
		s.do(cuFuncGetAttribute, addr(&pin, threads), funcMaxThreads, *fn)
		s.do(cuFuncGetAttribute, addr(&pin, regs), funcNumRegs, *fn)
		s.do(cuFuncGetAttribute, addr(&pin, local), funcLocalBytes, *fn)
		k.MaxThreads, k.Registers, k.Local = int(*threads), int(*regs), int(*local)
		for i := 0; s.err == nil; i++ {
			off, size := new(uintptr), new(uintptr)
			if err := d.fn.do(cuFuncGetParamInfo, *fn, uintptr(i), addr(&pin, off), addr(&pin, size)); err != nil {
				if code(err) != cudaErrorInvalidValue {
					return err
				}
				break
			}
			k.Params = append(k.Params, int(*size))
		}
		return s.err
	})
	if err != nil {
		return nil, err
	}
	k.fn = *fn
	return k, nil
}

// Release unloads the module (cuModuleUnload). Its kernels go with it: a
// launch of one panics after. It panics the second time, and at a driver's
// error.
func (m *Module) Release() {
	live(m.mod, "a module used after its Release")
	mod := m.mod
	m.mod = 0
	must(m.dev.on(func() error { return m.dev.fn.do(cuModuleUnload, mod) }))
}
