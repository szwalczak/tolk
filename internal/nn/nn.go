// Package nn is the machinery of the neural models from phase 4 on: trainable
// parameters, layers with a Forward and a hand-derived Backward, softmax with
// cross-entropy, and the draw of a sample from a distribution. The plan and
// derivations are in tasks/04-mlp.md, those of the gains, LayerNorm and
// BatchNorm (phase 5) in tasks/05-deep.md, those of attention and dropout
// (phase 7) in tasks/07-gpt.md, and those of the sampler, with its
// temperature, top-k and top-p, and of the KV cache (phase 9), in
// tasks/09-inference.md. Softmax, cross-entropy and the draw were written and
// derived for the bigram model of phase 3 (tasks/03-bigram.md, derivations
// 4–6), and moved here when the MLP became their second user. The losses of
// every row of a batch in one call came with GPT-2's evaluation (phase 10,
// tasks/10-gpt2.md). RMSNorm, SwiGLU and rotary positions (Rotary), the Norm
// and Activation interfaces that the models share, and the products of a
// Linear and of attention's heads with their operands in bf16 (BF16), are
// phase 11's (tasks/11-modern.md). The first ids of a generator up to a stop of
// the caller's (TakeUntil), the end of a story or of a reply, came with the
// chat model's draws (phase 12, tasks/12-finetune.md), and a low-rank update
// beside a Linear, which a fine-tune by LoRA trains and then merges into W
// (LoRA, Linear.Merge, lora.go), with its fine-tune (D14 and derivation 7
// there). A cache that goes back to an earlier row (KV.Keep) came with the
// turns of a conversation (phase 13, tasks/13-conversation.md).
//
// Conventions:
//   - Tensors are float32. Sums that a loss or a probability depends on run in
//     float64 and round once to float32.
//   - Gradients accumulate: a Backward adds into the Grad of its parameters,
//     until ZeroGrad (D3).
//   - A shape that does not fit and an id outside the vocabulary are programmer
//     errors and panic.
//   - A large op runs on every core, by units of rows, columns, chunks or
//     (window, head) pairs that the data fixes, through tensor.ForBlocks. Its
//     result is the same to the bit at any number of cores (D8 and derivation 2
//     of tasks/08-tinystories.md).
//   - A layer keeps its results and its scratch from one call to the next, and
//     grows them to the largest batch it has seen, so that a training step
//     allocates no tensor after its first (D10 there). The tensor that a
//     Forward or a Backward returns is the layer's own, valid until the next
//     call of the same method, or for Attention of Forward or Extend, which
//     share theirs: a caller that keeps two results of one layer copies the
//     first.
package nn

import (
	"fmt"
	"slices"

	"tolk/internal/tensor"
)

// The units of the parallel ops (D8 of tasks/08-tinystories.md). A unit runs
// the serial loop on its rows or columns, so neither size changes a result.
const (
	rowBlock = 16 // rows per unit of an op over rows
	colBlock = 32 // columns per unit of a sum down the columns: a 128-byte cache line of float32
)

// byRows runs fn(lo, hi) over the rows [lo, hi) of a B×H op in blocks of
// rowBlock, through tensor.ForBlocks: on every core once B·H reaches
// tensor.ParallelWork.
func byRows(b, h int, fn func(lo, hi int)) { tensor.ForBlocks(b, rowBlock, b*h, fn) }

// byCols runs fn(lo, hi) over the columns [lo, hi) of a B×H op in blocks of
// colBlock, as byRows does over its rows: for a sum down the columns, each of
// which one unit sums over the rows in order.
func byCols(b, h int, fn func(lo, hi int)) { tensor.ForBlocks(h, colBlock, b*h, fn) }

// reuse returns n elements in s's memory if its capacity holds them, or new
// ones: tensor.Reuse for the plain buffers of a layer or the sampler. The
// contents are undefined.
func reuse[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	return s[:n]
}

// byRowsScratch is byRows for an op whose rows each need w numbers while they
// run, such as a row's exponentials in the softmax (D10 of
// tasks/08-tinystories.md). It grows s to hold w numbers for every block of
// rows, and fn gets its block's w as scratch, whose contents are undefined.
// Each block has its own, so the blocks that run at once share none; below the
// threshold, the one call of fn takes the first block's. It returns s, which
// the layer keeps for its next call.
func byRowsScratch(s []float64, b, h, w int, fn func(lo, hi int, scratch []float64)) []float64 {
	s = reuse(s, (b+rowBlock-1)/rowBlock*w)
	byRows(b, h, func(lo, hi int) { fn(lo, hi, s[lo/rowBlock*w:][:w]) })
	return s
}

// Param is a trainable tensor W and the gradient of the loss with respect to
// it, Grad, of the same shape (D3 of tasks/04-mlp.md). Backward passes add
// into Grad, so it holds the sum over every Backward since the last ZeroGrad.
// Both are contiguous, so a layer or an update can loop over W.Data and
// Grad.Data side by side.
type Param struct{ W, Grad *tensor.Tensor }

// NewParam returns a Param with the weights w, kept and not copied, and a
// gradient of zeros of w's shape. Panics unless w is contiguous.
func NewParam(w *tensor.Tensor) *Param {
	if !w.IsContiguous() {
		panic(fmt.Sprintf("nn: NewParam: a view of shape %v, want a contiguous tensor", w.Shape))
	}
	return &Param{W: w, Grad: tensor.New(w.Shape...)}
}

// ZeroGrad sets every entry of Grad to 0 and leaves W alone.
func (p *Param) ZeroGrad() {
	clear(p.Grad.Data)
}

// checkedDY returns the data of dy, contiguous, for the Backward of the layer
// named layer, whose last Forward kept the tensor kept (nil if none came) of
// the shape of its output: Tanh, GELU, SwiGLU, LayerNorm, RMSNorm, BatchNorm
// and attend. Panics, naming the layer, if kept is nil or unless dy has the
// shape of kept.
//
// Only the check is shared; each pass writes out its own loop, with the
// formula in it. In the review of step 5 of tasks/04-mlp.md, a loop shared
// through a function value, and GELU's formulas as functions of their own,
// made the layers 20–25% slower: the compiler inlined neither. Tanh alone
// costs a quarter of the time of the main model's two Linear layers.
func checkedDY(layer string, kept, dy *tensor.Tensor) []float32 {
	if kept == nil {
		panic(fmt.Sprintf("nn: %s.Backward: no Forward before it", layer))
	}
	if !slices.Equal(dy.Shape, kept.Shape) {
		panic(fmt.Sprintf("nn: %s.Backward: dy has shape %v, want %v", layer, dy.Shape, kept.Shape))
	}
	return dy.Contiguous().Data
}
