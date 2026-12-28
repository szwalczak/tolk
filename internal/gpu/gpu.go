// Package gpu runs the GPT of internal/gpt on the GPU: kernels in MSL,
// checked against the CPU ops they replace, and a model whose numbers the
// CPU's model shares. The plan and its derivations are in tasks/10b-gpu.md
// (phase 10b).
//
//   - This file: the Context, which holds the device and the package's
//     kernels, compiled once a process (D5).
//   - device.go: the seam between the package and a GPU, its Buffers and its
//     Batches, whose copies are explicit (D8 of tasks/12b-cuda.md); and
//     metal.go, Metal behind it.
//   - matmul.go and matmul.metal: one general matrix product, which serves
//     every product of the model (D10, derivation 7), by a tiled kernel in
//     8×8 matrices at the tile of step 4's sweep, with step 3's plain one
//     kept as its reference; and the same with its operands rounded to bf16
//     as they load (MatMulBF16, step 10 of tasks/11-modern.md).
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
// kernel whose contract gives the CPU's bits gives them where no subnormal
// arises, below 2⁻¹²⁶, except the column sums and the gather, which work on
// the bits themselves.
//
// It reaches the GPU through internal/metal and knows nothing of
// Objective-C, and only metal.go names Metal. Neither gpt nor nn nor tensor
// imports it.
package gpu

import (
	_ "embed"
	"fmt"
	"sync"
)

// The MSL of the package's kernels, compiled into one library.
var (
	//go:embed matmul.metal
	matmulSrc string
	//go:embed ops.metal
	opsSrc string
	//go:embed sums.metal
	sumsSrc string
	//go:embed rows.metal
	rowsSrc string
)

// Context is the GPU and the package's kernels, ready to run. New makes one
// a process, and like the device it is never released. Its methods record
// into a Batch, which is used from one goroutine at a time (D9).
type Context struct {
	dev   device
	plain pipeline // matmul_plain: one entry of C a thread (step 3)
	tiled *tiled   // matmul_tiled at the tile of the sweep (step 4)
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

// theTile is the tiled kernel's shape, chosen by step 4's sweep of tiles
// (TestTileSweep): tiles of 32×32 of C, BK = 16, and 2 SIMD groups of 16×32
// each. It was the fastest of 114 at a step of M, at a window of GPT-2 and
// at 2048³.
var theTile = tile{BM: 32, BN: 32, BK: 16, WM: 2, WN: 1}

// New returns the Context of the system's GPU, with the package's kernels
// compiled from their embedded source, once a process (D5). Its error is
// ErrNoDevice where this build reaches no GPU (D3), with which tests skip, or
// the device's error at the kernels.
func New() (*Context, error) { return newOnce() }

var newOnce = sync.OnceValues(func() (*Context, error) {
	dev, err := openMetal()
	if err != nil {
		return nil, err
	}
	return open(dev)
})

// open makes the Context of dev: the library, and a pipeline of each kernel.
// A pipeline does not need its library once made, so the library is released.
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
		if *p, err = lib.pipeline(name); err != nil {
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
