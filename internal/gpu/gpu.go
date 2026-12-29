// Package gpu runs the GPT of internal/gpt on the GPU: kernels in MSL,
// checked against the CPU ops they replace, and a model whose numbers the
// CPU's model shares. The plan and its derivations are in tasks/10b-gpu.md
// (phase 10b).
//
//   - This file: the Context, which holds the device and the package's
//     kernels, compiled once a process (D5).
//   - device.go: the seam between the package and a GPU, its Buffers and its
//     Batches, whose copies are explicit (D8 of tasks/12b-cuda.md); metal.go,
//     Metal behind it, and cuda.go, an NVIDIA card through internal/cuda
//     (step 5 there).
//   - matmul.go, matmul.metal and matmul.cu: one general matrix product,
//     which serves every product of the model (D10, derivation 7), by a
//     tiled kernel at the tile of a sweep, in 8×8 matrices on Metal (step 4)
//     and from registers on CUDA (derivation 7 of tasks/12b-cuda.md), with
//     step 3's plain one kept as its reference; and the same with its
//     operands rounded to bf16 as they load (MatMulBF16, step 10 of
//     tasks/11-modern.md).
//   - check.go: the checks of the other kernels' operands (step 5).
//   - ops.go and ops.metal: the ops of one entry at a time: the residual
//     add, the bias, GELU, the embedding and the gather of chosen rows; and
//     those of phase 11's options (step 7 of tasks/11-modern.md, D7 and
//     derivation 10 there): SwiGLU, and RoPE's turn of Q and K.
//   - sums.go and sums.metal: the sums that give the CPU's bits: the column
//     sums of a bias's gradient and of LayerNorm's γ and β, in float64 by
//     integers, all of a pass's in one dispatch (step 7), and the scatter of
//     the embedding's gradient (D12, derivations 8 and 10).
//   - rows.go and rows.metal: the ops of one row at a time, a SIMD group
//     each: LayerNorm, attention's masked softmax (D11) and the
//     cross-entropy, within derivation 10's bounds of the CPU's; and
//     RMSNorm (step 7 of tasks/11-modern.md).
//   - model.go: the GPT on the GPU, over the memory of the CPU's gpt.Model
//     (D7, D8): its evaluation's passes, Forward, LogitsAt and the losses
//     (step 6), and its training pass, LossGrad (step 7), which cmd/train
//     -gpu trains with, and whose time a profile reads by kind of kernel
//     (step 8); with phase 11's RMSNorm, SwiGLU and rotary positions, each
//     alone or together (step 7 of tasks/11-modern.md), and with every
//     product in bf16 (step 10 there); and a fine-tune's masked pass on
//     padded batches, LossGradPadded and LossPadded, each row weighed by its
//     coefficient w_r/W in the cross-entropy's kernel (step 6 of
//     tasks/12-finetune.md, derivation 8 there), and a LoRA's six products
//     beside each Proj and Out, two forward and four backward (step 12
//     there).
//   - arena.go: the matrices of a pass, laid out in one buffer that grows to
//     the largest pass (derivation 9).
//
// The M3's GPU flushes a subnormal float32 to zero, as an operand and as a
// result of its arithmetic, where the CPU keeps it (TestSubnormals). So a
// kernel whose contract gives the CPU's bits gives them there where no
// subnormal arises, below 2⁻¹²⁶, except the column sums and the gather,
// which work on the bits themselves. CUDA keeps subnormals (D11 of
// tasks/12b-cuda.md).
//
// It reaches the GPU through internal/metal or internal/cuda, and knows
// nothing of Objective-C or of the driver's calls: only metal.go names Metal,
// and only cuda.go CUDA. Neither gpt nor nn nor tensor imports it.
package gpu

import (
	_ "embed"
	"errors"
	"fmt"
	"sync"
)

// The MSL of the package's kernels, compiled into one library, and their
// CUDA C, into one module: the product's alone until step 6 of
// tasks/12b-cuda.md.
var (
	//go:embed matmul.metal
	matmulSrc string
	//go:embed ops.metal
	opsSrc string
	//go:embed sums.metal
	sumsSrc string
	//go:embed rows.metal
	rowsSrc string
	//go:embed matmul.cu
	matmulCU string
)

// Context is the GPU and the package's kernels, ready to run. New makes one
// a process, and like the device it is never released. Its methods record
// into a Batch, which is used from one goroutine at a time (D9).
type Context struct {
	dev   device
	plain pipeline // matmul_plain: one entry of C a thread (step 3)
	tiled *tiled   // matmul_tiled at the device's tile of its sweep (step 4)
	ops            // the other kernels of a step (step 5)
}

// ops are the pipelines of step 5's kernels and of step 7 of
// tasks/11-modern.md's, one each, named as in their MSL.
type ops struct {
	add, addBias, gelu, geluBackward, embed, gather            pipeline
	colSums, scatterAdd                                        pipeline
	layerNorm, layerNormBackward, softmax, softmaxBackward, ce pipeline
	rmsNorm, rmsNormBackward, swiglu, swigluBackward, rotary   pipeline // step 7 of tasks/11-modern.md
}

// pipes are o's pipelines by their kernels' names, as open makes them.
func (o *ops) pipes() map[string]*pipeline {
	return map[string]*pipeline{
		"add": &o.add, "add_bias": &o.addBias, "gelu": &o.gelu, "gelu_backward": &o.geluBackward,
		"embed": &o.embed, "gather": &o.gather,
		"col_sums": &o.colSums, "scatter_add": &o.scatterAdd,
		"layernorm": &o.layerNorm, "layernorm_backward": &o.layerNormBackward,
		"softmax": &o.softmax, "softmax_backward": &o.softmaxBackward, "cross_entropy": &o.ce,
		"rmsnorm": &o.rmsNorm, "rmsnorm_backward": &o.rmsNormBackward,
		"swiglu": &o.swiglu, "swiglu_backward": &o.swigluBackward, "rotary": &o.rotary,
	}
}

// group is the threadgroup of step 5's kernels: 256 threads, or 8 SIMD
// groups of a row each (rows.go). A pipeline that allows fewer is an error of
// open, as is one whose SIMD groups are not of 32 threads, which the row
// kernels' lanes assume.
const group = 256

// New returns the Context of the system's GPU, Metal where there is Metal
// and else card 0 of CUDA (D8 of tasks/12b-cuda.md), with the package's
// kernels compiled from their embedded source, once a process (D5). Its
// error is ErrNoDevice where this build reaches no GPU (D3), with each
// device's reason, with which tests skip, or the device's error at the
// kernels. A device that has the products alone is ErrNoDevice too (whole).
func New() (*Context, error) { return whole(newOnce()) }

// newOnce is New's Context, made once a process, which may have the products
// alone: the tests of the products take it as it is.
var newOnce = sync.OnceValues(func() (*Context, error) {
	dev, err := openMetal()
	if errors.Is(err, ErrNoDevice) {
		dev, err = openCUDA(err)
	}
	if err != nil {
		return nil, err
	}
	return open(dev)
})

// whole returns c, or ErrNoDevice for a Context without the kernels of ops:
// CUDA's has the products alone until step 6 of tasks/12b-cuda.md, so that
// the model, and the tests of every package above, do without it until then.
func whole(c *Context, err error) (*Context, error) {
	if err != nil {
		return nil, err
	}
	for _, p := range c.pipes() {
		if *p == nil {
			return nil, fmt.Errorf("%w: %s has the product's kernels alone, and the CUDA C of the others is step 6's (tasks/12b-cuda.md)",
				ErrNoDevice, c.Device())
		}
	}
	return c, nil
}

// open makes the Context of dev: the library, and a pipeline of each kernel.
// A pipeline does not need its library once made, so the library is released.
// A kernel of ops whose source the device lacks (errLater) is left nil.
func open(dev device) (*Context, error) {
	lib, t, err := dev.kernels()
	if err != nil {
		return nil, err
	}
	defer lib.Release()
	c := &Context{dev: dev}
	if c.plain, err = lib.pipeline("matmul_plain"); err != nil {
		return nil, err
	}
	if c.tiled, err = newTiled(lib, t); err != nil {
		return nil, err
	}
	for name, p := range c.pipes() {
		if *p, err = lib.pipeline(name); errors.Is(err, errLater) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if (*p).MaxThreads() < group || (*p).Width() != 32 {
			return nil, fmt.Errorf("gpu: %s runs threadgroups of %d threads in SIMD groups of 32, and its pipeline at most %d in SIMD groups of %d",
				name, group, (*p).MaxThreads(), (*p).Width())
		}
	}
	return c, nil
}

// Device is the GPU's name, such as "Apple M3".
func (c *Context) Device() string { return c.dev.Name() }
