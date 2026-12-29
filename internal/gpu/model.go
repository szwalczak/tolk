package gpu

import (
	"fmt"
	"hash/maphash"
	"math"
	"slices"
	"testing"
	"time"
	"unsafe"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// Model is a gpt.Model on the GPU (D7, D8 of tasks/10b-gpu.md). NewModel
// moves the model's parameters into two mirrors, one for the weights and one
// for the gradients, and points each W.Data and Grad.Data at its place on
// their host's side. So the CPU's model keeps computing on its numbers as
// before, to the bit: AdamW, clipping, checkpoints and sampling need no copy
// and no sync (D8). On Metal the two sides are one memory, and the GPU's
// passes read those very numbers.
//
// On a device with memory of its own (D9 of tasks/12b-cuda.md) the host owns
// the numbers, and every call of a pass uploads the weights before it
// computes, since AdamW, a resume or a merge may have changed them; LossesAt,
// whose batches no other code comes between, uploads them before its first
// batch alone (step 7: on the T4 the uploads were 55% of GPT-2's val, one a
// batch). The gradients belong to
// the device within an accumulation: a training pass adds into its side and
// downloads the sum, so the host's gradients are always the sum so far, and
// go up in the first pass alone (gradState). No other code may write one
// after ZeroGrad or between two passes of an accumulation, which the tests
// hold (checked). The host's sides are page-locked on a card, and a pass
// that does not fit the device's memory is refused before a run (Reserve).
//
// Step 6 gives the passes of an evaluation: Forward, LogitsAt, and the losses
// of LossAt, LossesAt and Loss, which score the rows of the batches of
// gpt.Config.Batches, as the CPU's model does. Step 7 gives the pass of
// training, LossGrad, which adds the gradient into the gradients' mirror,
// with ZeroGrad and Params: so the model is a trainer.Model. Phase 12 gives
// the passes of a fine-tune on padded batches, LossGradPadded and
// LossPadded, gpt.Model's on the GPU (step 6 of tasks/12-finetune.md). Each
// pass:
//   - checks first, by pointer, that every parameter still lies in the
//     mirrors, and panics otherwise (D8): code that replaced a W.Data would
//     leave the GPU on numbers that the CPU no longer reads;
//   - checks its arguments as gpt.Model does, before the GPU sees them;
//   - records its uploads, every kernel and its downloads into one batch,
//     which it ends and waits for (D9).
//
// The matrices of a pass lie in one buffer, the arena, which grows to the
// largest pass, as the CPU's layers keep theirs (layout). In evaluation the
// blocks share one set of them, since no backward pass reads them
// (derivation 9); in training each block keeps its own. The tensors that a
// pass returns lie in the arena, or in the host's copy of its part where the
// host does not see the arena, the model's own until its next pass, as
// gpt.Model's are.
//
// It runs phase 11's options of gpt.Config too, each alone or together (step
// 7 of tasks/11-modern.md, D7 there): RMSNorm in the place of every
// LayerNorm, SwiGLU in the place of GELU, and rotary positions in the place
// of the table P, whose embedding is then a gather of C's rows; with BF16
// every product of every pass reads its operands rounded to bf16, by
// MatMulBF16 (step 10 there, D12); and with KVHeads G heads of keys and
// values, which the heads of queries share in groups (step 11 there,
// derivation 8), each product of attention's heads in H/G dispatches. With
// Config.LoRA, each Proj and Out adds its LoRA's s·(X·A)·B, and the backward
// pass its gradients (adapt, step 12 of tasks/12-finetune.md), in the CPU's
// order of roundings.
//
// Each kernel is within its contract of the CPU op it replaces (step 5), so
// the model's outputs and gradients lie within derivation 6's noise floor of
// the CPU's, and two runs give the same bits. With BF16, the floor is that of
// the CPU's model with BF16, which the roundings of the other kernels reach
// through the rare operand that they move across a midpoint between two bf16
// numbers (derivation 11 of tasks/11-modern.md). A window's rows read that
// window alone, and row i reads rows ≤ i, to the bit (causality, derivation
// 5). A Model is used from one goroutine at a time, as the CPU's is.
type Model struct {
	ctx            *Context
	m              *gpt.Model
	offs           []int  // the offset of each of m.Params() in both mirrors, in float32s, and the total last
	weights, grads mirror // every W and every Grad, in the order of m.Params()
	gradState      gradState
	sum            uint64 // the hash of the host's gradients after ZeroGrad or the last training pass, where checked

	tok, pos, head Mat     // C (V×d), P (T×d), and H (V×d): C itself unless untied; no P with RoPE
	rope           *rope   // RoPE's table with Config.Pos "rope", else nil
	alpha          float32 // attention's α = 1/√d_h, as nn.Attention rounds it
	blocks         []block
	lnf            norm // LN_f

	arena      grown     // the matrices of a pass (layout)
	host       staged    // the host's side of a pass's copies
	batch      gpt.Batch // the batch of an evaluation (gpt.Config.Batches), or LossPadded's rows of weight > 0
	rowWeights []float32 // the weights of LossPadded's rows
	keys       []uint32  // the position of each row of a training pass, the keys of dP's scatter

	// A profile's (step 8): what each pass records, by Batch.Only, nil
	// for all; and what the last pass took.
	only func(name string, groups [3]int) bool
	last passTime
}

// passTime is what a pass took, which a profile reads (step 8): the CPU's
// time to record its batch, from Begin, and End's, which waits for it; and
// the GPU's time, by its clock. On Metal that lies within End's, which
// commits the batch; on a card it starts in the recording, since each launch
// starts as it is recorded, and End only waits for the last.
type passTime struct{ record, end, gpu time.Duration }

// linear is an nn.Linear's parameters as matrices of the weights' buffer:
// W (in×out) and b (1×out); and with a LoRA, its A (in×r), its B (r×out),
// and its scale s (derivation 7 of tasks/12-finetune.md), a and bl the zero
// Mat without one.
type linear struct {
	w, b  Mat
	a, bl Mat
	s     float32
}

// lora reports whether l has a LoRA.
func (l linear) lora() bool { return l.a.Buf != nil }

// norm is an nn.LayerNorm's parameters, γ and β (1×d), or an nn.RMSNorm's,
// γ alone, b being the zero Mat.
type norm struct {
	g, b Mat
	rms  bool
}

// gradState is how the two sides of the gradients' mirror stand before a
// pass, and so what a training pass does to the device's before it adds.
type gradState int

const (
	inStep     gradState = iota // equal: the last training pass brought its sum down
	hostZeroed                  // the host's are 0 since ZeroGrad: the device's are cleared
	hostAhead                   // the host's are NewModel's, or a pass failed: they go up
)

// rope is the table of RoPE's turns (D7 of tasks/11-modern.md): the cos and
// the sin of nn.Rotary.Table's angles at the positions 0 … T−1, T×d_h/2
// each, each rounded once to float32, in a mirror of the model's own.
type rope struct {
	mirror
	cos, sin Mat
}

// newRope returns the table of rot for positions 0 … n−1 in a new mirror of
// c's device, uploaded, or the device's error at its mirror or the upload,
// and then it keeps no buffer.
func newRope(c *Context, rot *nn.Rotary, n int) (*rope, error) {
	cos, sin := rot.Table(n)
	k := len(cos)
	m, err := c.newMirror(2 * k)
	if err != nil {
		return nil, err
	}
	r := &rope{mirror: m}
	for i := range k {
		r.host[i], r.host[k+i] = float32(cos[i]), float32(sin[i])
	}
	r.cos, r.sin = Dense(r.buf, 0, n, rot.Dh()/2), Dense(r.buf, k, n, rot.Dh()/2)
	if err := r.load(c); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

// block is a gpt.Block's.
type block struct {
	ln1, ln2            norm
	proj, out, fc1, fc2 linear
}

// NewModel moves the parameters of m into two mirrors on c's device, the
// weights and the gradients, each value copied once, and returns the model
// that runs m on the GPU over them (D8). Afterwards m computes exactly as
// before, since its numbers are the same.
//
// It returns an error, and moves nothing:
//   - for a dropout above 0: the GPU runs without dropout (D7);
//   - for parameters too many for one buffer of the device (MaxBuffer);
//   - for weights and gradients that need more of the device's memory than
//     it has free, naming the need (D9 of tasks/12b-cuda.md);
//   - for a device that fails to take RoPE's table, or to lock the host's
//     side of a mirror.
//
// With rotary positions it also rounds the CPU's table of their turns to
// float32, into a mirror of its own (rope). On a device whose memory the host
// does not see, the host's sides of the mirrors are the device's lock,
// page-locked on a card, which W.Data and Grad.Data then point into. The
// model holds the device's buffers and the locks until Release. A second
// NewModel of m moves the parameters again, into mirrors of its own, and the
// first model's passes then panic (D8).
func NewModel(c *Context, m *gpt.Model) (*Model, error) {
	if p := m.Config.Dropout; p > 0 {
		return nil, fmt.Errorf("gpu: a dropout of %v: the GPU runs without dropout (D7 of tasks/10b-gpu.md)", p)
	}
	ps := m.Params()
	offs := make([]int, len(ps)+1)
	for i, p := range ps {
		offs[i+1] = offs[i] + len(p.W.Data)
	}
	total := offs[len(ps)]
	if limit := c.dev.MaxBuffer(); 4*total > limit {
		return nil, fmt.Errorf("gpu: %d parameters, more than a buffer of the device holds (%d bytes)", total, limit)
	}
	if need, free := 2*4*total, c.free(); need > free {
		return nil, fmt.Errorf("gpu: the weights and gradients of %d parameters need %s of %s, which has %s free (D9 of tasks/12b-cuda.md)",
			total, megabytes(need), c.Device(), megabytes(free))
	}
	var table *rope
	if m.Pos == nil {
		var err error
		if table, err = newRope(c, m.Blocks[0].Attn.Rotary, m.Config.T); err != nil { // the blocks share one (D6 of tasks/11-modern.md)
			return nil, err
		}
	}
	weights, err := c.newMirror(total)
	var grads mirror
	if err == nil {
		if grads, err = c.newMirror(total); err != nil {
			weights.release()
		}
	}
	if err != nil {
		if table != nil {
			table.release()
		}
		return nil, err
	}
	g := &Model{ctx: c, m: m, offs: offs, rope: table, alpha: float32(1 / math.Sqrt(float64(m.Config.D/m.Config.Heads))),
		weights: weights, grads: grads, gradState: hostAhead}
	w, gr := g.weights.host, g.grads.host
	at := make(map[*nn.Param]int, len(ps))
	for i, p := range ps {
		o, n := offs[i], offs[i+1]-offs[i]
		copy(w[o:o+n], p.W.Data)
		copy(gr[o:o+n], p.Grad.Data)
		p.W.Data, p.Grad.Data = w[o:o+n:o+n], gr[o:o+n:o+n] // capped, as a tensor that owns its Data is (tensor.Reuse)
		at[p] = o
	}
	d := m.Config.D
	mat := func(p *nn.Param, rows, cols int) Mat { return Dense(g.weights.buf, at[p], rows, cols) }
	lin := func(l *nn.Linear) linear {
		in, out := l.W.W.Shape[0], l.W.W.Shape[1]
		ln := linear{w: mat(l.W, in, out), b: mat(l.B, 1, out)}
		if a := l.LoRA; a != nil {
			r := a.Rank()
			ln.a, ln.bl, ln.s = mat(a.A, in, r), mat(a.B, r, out), a.Scale
		}
		return ln
	}
	ln := func(n nn.Norm) norm { // gpt builds the one or the other, by Config.Norm
		if l, ok := n.(*nn.RMSNorm); ok {
			return norm{g: mat(l.Gain, 1, d), rms: true}
		}
		l := n.(*nn.LayerNorm)
		return norm{g: mat(l.Gain, 1, d), b: mat(l.Bias, 1, d)}
	}
	g.tok, g.head = mat(m.Tok.Table, m.Config.V, d), mat(m.Head, m.Config.V, d)
	if m.Pos != nil {
		g.pos = mat(m.Pos.Table, m.Config.T, d)
	}
	for _, b := range m.Blocks {
		g.blocks = append(g.blocks, block{ln1: ln(b.LN1), ln2: ln(b.LN2),
			proj: lin(b.Attn.Proj), out: lin(b.Attn.Out), fc1: lin(b.Fc1), fc2: lin(b.Fc2)})
	}
	g.lnf = ln(m.Norm)
	return g, nil
}

// Shape returns the shape of the model, the gpt.Model's Config.
func (g *Model) Shape() gpt.Config { return g.m.Config }

// Device returns where the model runs, as a report names it: "Apple M3's
// GPU".
func (g *Model) Device() string { return g.ctx.Device() + "'s GPU" }

// Params returns the parameters of the gpt.Model, m.Params(), whose W.Data
// and Grad.Data lie on the host's side of the mirrors (D8): AdamW and the
// clipped norm read and update them there, on the CPU, between passes, and
// the next pass reads the weights that they wrote (derivation 3).
func (g *Model) Params() []*nn.Param { return g.m.Params() }

// ZeroGrad sets the gradient of every parameter to 0: the host's side of the
// gradients, cleared by the CPU between passes, and the device's by the next
// training pass. It panics as a pass does (check), so a Grad.Data replaced since
// NewModel is not left with what it held.
func (g *Model) ZeroGrad() {
	g.check()
	clear(g.grads.host)
	g.gradState = hostZeroed
	if checked {
		g.sum = hashBits(g.grads.host)
	}
}

// Release gives up the model's buffers of the device, and the locks of the
// host's sides. The memory of the weights and gradients stays the
// gpt.Model's, which keeps computing on it on the CPU (Buffer.Release). A
// pass after Release panics, and so does a second Release.
func (g *Model) Release() {
	if g.weights.buf == nil {
		panic("gpu: Release of a released model")
	}
	g.weights.release()
	g.grads.release()
	g.weights, g.grads = mirror{}, mirror{}
	if g.rope != nil {
		g.rope.release()
	}
	g.arena.release()
}

// Forward returns the logits Z ((B·t)×V) of the B windows of t ids in ids,
// gpt.Model.Forward on the GPU, within derivation 6's floor of the CPU's: a
// tensor of the model's own until its next pass.
//
// Panics as gpt.Model.Forward does: unless 1 ≤ t ≤ T, ids holds B ≥ 1
// windows of t, and every id is in [0, V).
func (g *Model) Forward(ids []uint16, t int) *tensor.Tensor {
	g.windows("Forward", ids, t)
	a := g.eval(ids, t, len(ids))
	var z []float32
	g.run(true, func(b *Batch) {
		b.UploadIDs(a.ids, g.host.ids)
		g.matmul(b, a.z, g.stream(b, a, t), false, g.head, true, 1, 0)
		z = b.results(a.z, &g.host.z)
	})
	return tensor.FromSlice(z, a.z.Rows, a.z.Cols)
}

// LogitsAt returns the given rows of Forward(ids, t), a len(rows)×V tensor,
// the model's own until its next pass, as gpt.Model.LogitsAt gives them:
// every row of the windows goes through the blocks, and only the given rows
// through the head. Row k is Forward's row rows[k], to the bit. rows may
// repeat, come in any order, or be empty.
//
// Panics as Forward does, or unless every row is in [0, len(ids)).
func (g *Model) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	g.windows("LogitsAt", ids, t)
	below("LogitsAt", "row", rows, len(ids))
	a := g.eval(ids, t, len(rows))
	var z []float32
	g.run(true, func(b *Batch) {
		g.rows(b, a, t, rows, nil)
		z = b.results(a.z, &g.host.z)
	})
	return tensor.FromSlice(z, a.z.Rows, a.z.Cols)
}

// LossAt returns the mean cross-entropy of the positions pos, each scored
// once at the stride s, as gpt.Model.LossAt does: the mean of LossesAt,
// summed in float64 in the order of pos. It lies within derivation 6's floor
// of the CPU's, taken over the rows' losses.
//
// Panics as gpt.Model.LossAt does: unless pos is not empty, ascending and
// within [1, len(ids)), and 1 ≤ s ≤ T, or for an id outside [0, V).
func (g *Model) LossAt(ids []uint16, pos []int, s int) float64 {
	if len(pos) == 0 {
		panic("gpu: LossAt: no positions, so the mean loss is undefined")
	}
	return mean(g.LossesAt(ids, pos, s))
}

// LossesAt returns the loss of every position of pos, in order, as
// gpt.Model.LossesAt scores them at the stride s: the windows of each batch
// of gpt.Config.Batches forward, the rows they score through the head, and
// each row's loss by the cross-entropy kernel, in float32 (step 5). No
// positions give none. Panics as LossAt does, but for an empty pos.
//
// The weights go up before the first batch alone (D9 of tasks/12b-cuda.md,
// step 7): between two batches of one call only this loop and gpt's iterator
// run, and neither writes a weight, nor does a pass of evaluation on the
// device, so every batch reads the weights of the call's start.
func (g *Model) LossesAt(ids []uint16, pos []int, s int) []float64 {
	losses := make([]float64, 0, len(pos))
	first := true
	for b := range g.m.Config.Batches(&g.batch, ids, pos, s) {
		for _, l := range g.losses(b, first) {
			losses = append(losses, float64(l))
		}
		first = false
	}
	return losses
}

// Loss returns the loss of the log, LossAt at the stride of gpt.Model.Loss,
// Config.LogStride. Panics as LossAt does.
func (g *Model) Loss(ids []uint16, pos []int) float64 {
	return g.LossAt(ids, pos, g.m.Config.LogStride())
}

// LossGrad returns the mean cross-entropy over every row of the windows of T
// ids that end at ends, as gpt.Model.LossGrad does (D7 of tasks/07-gpt.md),
// and adds its gradient into the Grad of every parameter, in the gradients'
// mirror: gpt.Model.LossGrad on the GPU (D7, D8), with the forward pass, the
// loss and the backward pass in one batch (D9). Each row's loss is the
// cross-entropy kernel's, in float32, and their mean is summed in float64,
// as LossAt's. So the loss lies within derivation 6's floor of the CPU's,
// taken over the rows' losses, and each gradient within its own, taken over
// its entries. Gradients accumulate, so a training step calls ZeroGrad
// first. Two calls on the same numbers give the same bits.
//
// Panics as gpt.Model.LossGrad does, all of it before the GPU sees the batch:
// if ends is empty, unless T ≤ e < len(ids) for every end e, and unless every
// id of the windows and of their targets is in [0, V). A model whose numbers
// are not finite gives a loss that is not finite, without a panic, which is
// what stops trainer.Run.
func (g *Model) LossGrad(ids []uint16, ends []int) float64 { return g.lossGrad(ids, ends, true) }

// lossGrad is LossGrad, and without the backward pass unless grad: the loss
// alone, which a gradient check reads, as gpt's lossOf does on the CPU. It
// lays out an evaluation's pass then, whose blocks share their matrices.
func (g *Model) lossGrad(ids []uint16, ends []int, grad bool) float64 {
	c := g.m.Config
	if len(ends) == 0 {
		panic("gpu: LossGrad: no windows, so the mean loss is undefined")
	}
	for k, e := range ends {
		if e < c.T || e >= len(ids) {
			panic(fmt.Sprintf("gpu: LossGrad: window end %d (index %d of the batch) in a text of %d ids, want %d ≤ e < %d", e, k, len(ids), c.T, len(ids)))
		}
		for i, id := range ids[e-c.T : e+1] {
			if int(id) >= c.V {
				panic(fmt.Sprintf("gpu: LossGrad: id %d at %d, in the window that ends at %d, want one in [0, V = %d)", id, e-c.T+i, e, c.V))
			}
		}
	}
	n := len(ends) * c.T
	a := g.pass(n, c.T, n, grad)
	g.host.ids, g.host.targets = g.host.ids[:0], g.host.targets[:0]
	for _, e := range ends {
		g.host.ids = appendIDs(g.host.ids, ids[e-c.T:e])
		g.host.targets = appendIDs(g.host.targets, ids[e-c.T+1:e+1])
	}
	return g.train(a, c.T, nil, float64(n), grad)
}

// LossGradPadded returns the mean cross-entropy of the rows of p, weighed by
// their weights, as gpt.Model.LossGradPadded does (derivation 1 of
// tasks/12-finetune.md),
//
//	L = Σ_r w_r ℓ_r / W,   W = Σ_r w_r,
//
// and adds its gradient into the gradients' mirror: LossGrad's training pass
// on the windows of p, of p.T ≤ T ids each, whose cross-entropy kernel
// weighs row r by its coefficient c_r = w_r/W, divided in float64 and
// rounded once to float32 (order). A row of weight 0 gets a dz of exactly 0.
// Each row's loss is the kernel's, in float32, and L is summed from them in
// float64 in the order of the rows. So the loss lies within derivation 6's
// floor of the CPU's, taken over the rows' losses, and each gradient within
// its own: with weights of 0 and 1 the coefficients' rounding scales the
// whole gradient by one factor within half an ulp of 1 (derivation 8 there).
// Gradients accumulate, and two calls on the same numbers give the same
// bits.
//
// Panics as gpt.Model.LossGradPadded does, by gpt.Padded.Check, with its
// messages, before the GPU sees the batch. A model whose numbers are not
// finite gives a loss that is not finite, without a panic, as LossGrad does.
func (g *Model) LossGradPadded(p gpt.Padded) float64 {
	total := p.Check(g.m.Config)
	n := len(p.X)
	a := g.pass(n, p.T, n, true)
	g.host.ids, g.host.targets = appendIDs(g.host.ids[:0], p.X), appendIDs(g.host.targets[:0], p.Y)
	return g.train(a, p.T, p.W, total, true)
}

// LossPadded returns LossGradPadded's mean L and its weight W, from an
// evaluation's pass without a gradient, as gpt.Model.LossPadded does: only
// the rows of weight > 0 go through the head (LogitsAt's rows), and W is
// gpt.Padded.Check's, the CPU's to the bit. A row's logits do not depend on
// the other rows that go through the head, nor on the pass's layout, so L
// is LossGradPadded's loss, to the bit, and lies within the floor of the
// CPU's LossPadded. Panics as LossGradPadded does. It copies p.X into the
// evaluation's batch, whose ids the next evaluation's batches overwrite, so
// that the caller's batch keeps its ids.
func (g *Model) LossPadded(p gpt.Padded) (mean, weight float64) {
	weight = p.Check(g.m.Config)
	b := &g.batch
	b.IDs, b.T = append(b.IDs[:0], p.X...), p.T
	b.Rows, b.Targets, g.rowWeights = b.Rows[:0], b.Targets[:0], g.rowWeights[:0]
	for r, w := range p.W {
		if w > 0 {
			b.Rows = append(b.Rows, r)
			b.Targets = append(b.Targets, int(p.Y[r]))
			g.rowWeights = append(g.rowWeights, w)
		}
	}
	return weighted(g.losses(b, true), g.rowWeights, weight), weight
}

// train runs the training pass a of the windows of t ids staged for a.ids,
// with their targets for a.targets, and returns its mean loss,
// Σ_r w_r ℓ_r / total (weighted), w nil weighing every row 1. With grad, it
// adds the gradient, each row's dz weighed by w_r/total (order), into the
// device's side of the gradients, and downloads the sum; without, it is the
// loss alone, which a gradient check reads, in an evaluation's layout.
func (g *Model) train(a acts, t int, w []float32, total float64, grad bool) float64 {
	state := g.gradState
	if grad {
		if checked && state != hostAhead && hashBits(g.grads.host) != g.sum {
			panic("gpu: a gradient written on the host since the last training pass or ZeroGrad, which the device's sum would not see (D9 of tasks/12b-cuda.md)")
		}
		g.order(a.ids.Cols, t, w, total)
		g.gradState = hostAhead // until the sum is down, should the pass panic
	}
	var losses []float32
	g.run(true, func(b *Batch) {
		b.UploadIDs(a.ids, g.host.ids)
		b.UploadIDs(a.targets, g.host.targets)
		if grad {
			b.Upload(a.coef, g.host.coef)
			b.UploadIDs(a.orderC, g.host.orderC)
			if g.rope == nil {
				b.UploadIDs(a.orderP, g.host.orderP)
			}
			switch state {
			case hostAhead:
				g.grads.up(b)
			case hostZeroed:
				g.grads.zero(b)
			}
		}
		g.matmul(b, a.z, g.stream(b, a, t), false, g.head, true, 1, 0)
		if grad {
			g.ctx.CrossEntropyGrad(b, a.loss, a.z, a.z, a.targets, a.coef)
			g.backward(b, a, t)
			g.grads.down(b)
		} else {
			g.ctx.CrossEntropy(b, a.loss, a.z, a.targets)
		}
		losses = b.results(a.loss, &g.host.loss)
	})
	if grad {
		g.gradState = inStep
		if checked {
			g.sum = hashBits(g.grads.host)
		}
	}
	return weighted(losses, w, total)
}

// checked is whether the model holds D9's rule of tasks/12b-cuda.md: no code
// writes a gradient on the host between ZeroGrad and a training pass, or
// between two passes of an accumulation, since the device's sum would not see
// it. A training pass then panics unless the host's gradients have the bits
// that ZeroGrad or the last training pass left (gradState). It holds in every
// test binary, on every device, so that code that breaks the rule fails on the
// Mac before it trains on a stale sum on a card, and in no program: each
// check hashes the gradients (hashBits), twice a training pass and once a
// ZeroGrad, about 43 ms at GPT-2's 498 MB on the M3, which the tests that time
// a step turn off.
var checked = testing.Testing()

// gradSeed is the seed of hashBits, the process's own.
var gradSeed = maphash.MakeSeed()

// hashBits is a hash of the bits of xs.
func hashBits(xs []float32) uint64 {
	return maphash.Bytes(gradSeed, unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(xs))), 4*len(xs)))
}

// order stages what the backward pass of a training pass of n rows, in
// windows of t, reads beside its ids: each row's coefficient in the mean loss,
// w_r/total divided in float64 and rounded once to float32, with w nil 1/n
// (CrossEntropyGrad, derivation 8 of tasks/12-finetune.md); and the orders
// of the scatters of dC and dP (SortRows), by the rows' ids and by their
// positions; with RoPE there is no P, and no order of positions.
func (g *Model) order(n, t int, w []float32, total float64) {
	h := &g.host
	h.coef = resize(h.coef, n)
	for r := range h.coef {
		h.coef[r] = float32(weightOf(w, r) / total)
	}
	h.orderC = resize(h.orderC, 2*n)
	SortRows(h.orderC, h.ids, g.m.Config.V)
	if g.rope != nil {
		return
	}
	g.keys = g.keys[:0]
	for r := range n {
		g.keys = append(g.keys, uint32(r%t))
	}
	h.orderP = resize(h.orderP, 2*n)
	SortRows(h.orderP, g.keys, t)
}

// weightOf is the weight of row r, w[r], or 1 for w nil.
func weightOf(w []float32, r int) float64 {
	if w == nil {
		return 1
	}
	return float64(w[r])
}

// weighted returns Σ_r w_r·ℓ_r / total of the rows' losses, summed in
// float64 in the order of the rows, as nn.SoftmaxCrossEntropy sums them; w
// nil weighs every row 1, which gives the bits of mean at total = n.
func weighted(losses, w []float32, total float64) float64 {
	var sum float64
	for r, l := range losses {
		sum += weightOf(w, r) * float64(l)
	}
	return sum / total
}

// losses runs the windows of the batch b forward and returns the loss of
// each row it scores, in the order of its rows, the model's own until its
// next pass; the weights go up first if up (run). Panics for a window or a
// target outside [0, V).
func (g *Model) losses(b *gpt.Batch, up bool) []float32 {
	g.windows("evaluation", b.IDs, b.T)
	below("evaluation", "target", b.Targets, g.m.Config.V)
	a := g.eval(b.IDs, b.T, len(b.Rows))
	var losses []float32
	g.run(up, func(bt *Batch) {
		g.rows(bt, a, b.T, b.Rows, b.Targets)
		losses = bt.results(a.loss, &g.host.loss)
	})
	return losses
}

// mean is the mean of xs, summed in float64 in order.
func mean[F float32 | float64](xs []F) float64 {
	var sum float64
	for _, x := range xs {
		sum += float64(x)
	}
	return sum / float64(len(xs))
}

// run records a pass into one batch, the upload of the weights if up and
// then record, and runs it (D9), keeping what it took in g.last. Only a
// batch of LossesAt after its first passes up = false. A
// failed batch, which no kernel of the package makes, panics with the
// device's error. If record panics, the batch still ends, running what it
// recorded, so that the goroutine's thread and pool are left as Begin found
// them. Under a profile's g.only the batch records only the dispatches it
// keeps (Batch.Only).
func (g *Model) run(up bool, record func(b *Batch)) {
	start := time.Now()
	b := g.ctx.Begin()
	b.Only(g.only)
	ended := false
	defer func() {
		if !ended {
			b.End()
		}
	}()
	if up {
		g.weights.up(b)
	}
	record(b)
	ended = true
	recorded := time.Now()
	gpu, err := b.End()
	if err != nil {
		panic("gpu: a pass of the model failed: " + err.Error())
	}
	g.last = passTime{record: recorded.Sub(start), end: time.Since(recorded), gpu: gpu}
}

// check panics after Release, and unless every parameter of the gpt.Model
// still lies where NewModel put it (D8): as many parameters as it moved,
// whose W.Data and Grad.Data are the slices of the two mirrors' host's sides
// at their offsets, of the lengths it moved. A slice cut short, or nil, fails
// as one moved elsewhere does. A parameter replaced by one over the same
// slices passes, since the GPU reads the numbers the CPU does, which is all
// D8 asks.
func (g *Model) check() {
	if g.weights.buf == nil {
		panic("gpu: a pass of the model after its Release")
	}
	w, gr := g.weights.host, g.grads.host
	ps := g.m.Params()
	if moved := len(g.offs) - 1; len(ps) != moved {
		panic(fmt.Sprintf("gpu: parameter count %d, and %d when NewModel moved them (D8)", len(ps), moved))
	}
	for i, p := range ps {
		o, n := g.offs[i], g.offs[i+1]-g.offs[i]
		if len(p.W.Data) != n || len(p.Grad.Data) != n ||
			&p.W.Data[0] != &w[o] || &p.Grad.Data[0] != &gr[o] {
			panic(fmt.Sprintf("gpu: parameter %d of the model no longer lies in the GPU's buffers: replaced, or its W.Data or Grad.Data (D8)", i))
		}
	}
}

// windows panics, naming the caller what, unless ids holds B ≥ 1 windows of
// 1 ≤ t ≤ T ids, each in [0, V), as gpt.Model's passes do.
func (g *Model) windows(what string, ids []uint16, t int) {
	c := g.m.Config
	if t < 1 || t > c.T || len(ids) == 0 || len(ids)%t != 0 {
		panic(fmt.Sprintf("gpu: %s: %d ids in windows of t = %d, want B ≥ 1 windows and 1 ≤ t ≤ %d", what, len(ids), t, c.T))
	}
	for k, id := range ids {
		if int(id) >= c.V {
			panic(fmt.Sprintf("gpu: %s: id %d at %d, want one in [0, V = %d)", what, id, k, c.V))
		}
	}
}

// below panics, naming the caller and the kind of index, unless every index
// of xs is in [0, limit).
func below(what, kind string, xs []int, limit int) {
	for k, x := range xs {
		if x < 0 || x >= limit {
			panic(fmt.Sprintf("gpu: %s: %s %d at index %d, want one in [0, %d)", what, kind, x, k, limit))
		}
	}
}

// stream records the pass of the windows of t ids in a.ids through the
// embedding, the blocks and LN_f (gpt.Model's stream, derivation 1 of
// tasks/07-gpt.md), and returns Y (n×d), in a.yf. Every block reads and
// writes the stream x in place, through the matrices of its layer:
//
//	y₁ = LN₁(x);  qkv = y₁·W + b;  S = α·Q·Kᵀ;  P = softmax(S);  O = P·V
//	x = x + (O·W + b)
//	y₂ = LN₂(x);  h = y₂·W + b;  f = φ(h);  x = x + (f·W + b)
//
// with Q, K and V read in place from qkv by window and head, and O written in
// place into o (split), and α = 1/√d_h as nn.Attention rounds it. With G < H
// heads of keys and values, each of the two products runs once for each
// member j of a group, over every window and group (split). A branch's
// output goes into a.branch before the stream adds it. Phase 11's options
// (D7 of tasks/11-modern.md): each LN an RMSNorm with Config.Norm "rms"
// (normalize); φ GELU, or SwiGLU with Config.Act "swiglu" (activate); and
// with Config.Pos "rope" E = C[x], with no P, and the Q and K columns of qkv
// turned in place before the scores read them.
func (g *Model) stream(b *Batch, a acts, t int) Mat {
	c, ctx := g.m.Config, g.ctx
	if g.rope != nil {
		ctx.Gather(b, a.x, g.tok, a.ids)
	} else {
		ctx.Embed(b, a.x, a.ids, g.tok, g.pos, t)
	}
	_, kv := c.KV()
	for i, w := range g.blocks {
		l := a.layers[i]
		g.normalize(b, w.ln1, l.y1, l.xhat1, l.r1, a.x)
		g.linear(b, l.qkv, l.y1, w.proj)
		g.adapt(b, l.qkv, l.y1, l.uproj, w.proj)
		if g.rope != nil {
			ctx.Rotary(b, l.qkv, c.D+kv, t, g.rope.cos, g.rope.sin)
		}
		for j := range g.members() {
			q, k, _, s, _ := g.split(l.qkv, l.s, l.o, t, j)
			g.matmul(b, s, q, false, k, true, g.alpha, 0)
		}
		ctx.Softmax(b, l.s)
		for j := range g.members() {
			_, _, v, s, o := g.split(l.qkv, l.s, l.o, t, j)
			g.matmul(b, o, s, false, v, false, 1, 0)
		}
		g.linear(b, a.branch, l.o, w.out)
		g.adapt(b, a.branch, l.o, l.uout, w.out)
		ctx.Add(b, a.x, a.x, a.branch)
		g.normalize(b, w.ln2, l.y2, l.xhat2, l.r2, a.x)
		g.linear(b, l.h, l.y2, w.fc1)
		g.activate(b, l.f, l.h)
		g.linear(b, a.branch, l.f, w.fc2)
		ctx.Add(b, a.x, a.x, a.branch)
	}
	g.normalize(b, g.lnf, a.yf, a.xhatf, a.rf, a.x)
	return a.yf
}

// normalize records the norm n of x into y, with its x̂ and r: LayerNorm, or
// RMSNorm for an n of an nn.RMSNorm.
func (g *Model) normalize(b *Batch, n norm, y, xhat, r, x Mat) {
	if n.rms {
		g.ctx.RMSNorm(b, y, xhat, r, x, n.g)
		return
	}
	g.ctx.LayerNorm(b, y, xhat, r, x, n.g, n.b)
}

// normDx records the dx of the norm n for dy, from its x̂ and r, alone, by
// layernorm_backward or rmsnorm_backward: the gradients of its parameters are
// column sums, which the backward pass sums at its end (normSums). It checks
// and panics as LayerNormBackward does for dx and its inputs.
func (g *Model) normDx(b *Batch, n norm, dx, dy, xhat, r Mat) {
	p := g.ctx.layerNormBackward
	if n.rms {
		p = g.ctx.rmsNormBackward
	}
	checkNormDx(dx, dy, xhat, r, n.g)
	g.ctx.normDx(b, p, dx, dy, xhat, r, n.g)
}

// normSums are the column sums of the gradients of the parameters of the
// norm n, for dy, from its x̂: dγ, and a LayerNorm's dβ.
func (g *Model) normSums(n norm, dy, xhat Mat) []Sum {
	sums := []Sum{{Dst: g.grad(n.g), X: dy, Y: xhat}}
	if !n.rms {
		sums = append(sums, Sum{Dst: g.grad(n.b), X: dy})
	}
	return sums
}

// activate records the MLP's activation f = φ(h): GELU, which may work in
// place, or SwiGLU with Config.Act "swiglu", which takes the 2h columns of h
// to the h of f.
func (g *Model) activate(b *Batch, f, h Mat) {
	if g.m.Config.Act == gpt.ActSwiGLU {
		g.ctx.SwiGLU(b, f, h)
		return
	}
	g.ctx.GELU(b, f, h)
}

// activateBackward records the gradient of activate's h for df, into dh,
// which may be h itself.
func (g *Model) activateBackward(b *Batch, dh, df, h Mat) {
	if g.m.Config.Act == gpt.ActSwiGLU {
		g.ctx.SwiGLUBackward(b, dh, df, h)
		return
	}
	g.ctx.GELUBackward(b, dh, df, h)
}

// backward records the backward pass of the training pass a, of windows of
// t, from dZ, which CrossEntropyGrad has written in a.z's place, into the
// gradients' buffer: gpt.Model's backward (derivations 6 and 7 of
// tasks/07-gpt.md), each layer as the CPU's,
//
//	dH += dZᵀ·Y;  dY = dZ·H;  dX = LN_f′(dY)
//	each block, from the last: dU = dX + LN₂′(Fc₁′(φ′(Fc₂′(dX))));  dX = dU + LN₁′(Attn′(dU))
//	dC += the scatter of dE = dX over the ids;  dP += its scatter over the positions
//
// A Linear's dW += Xᵀ·dY is a product into its gradient at β = 1, recorded
// before its dX = dY·Wᵀ, which may then take X's place, and so are a LoRA's
// dU, dB and dA, with dU·Aᵀ added into dX after it (adaptBackward,
// adaptDx): the gradients of LN₁'s and LN₂'s outputs, of φ's and of Fc₁'s,
// and dO go into the matrices of the activations they come from, which
// nothing after them reads.
// Attention's four products and its softmax run by window and head (split,
// derivation 7). With G < H heads of keys and values (derivation 8 of
// tasks/11-modern.md), each product runs once for each member j of a group,
// and dK and dV of a group add its members' in the order of j by β = 1,
// fl(dK + fl(α·dSⱼᵀ·Qⱼ)): the sums of nn.Attention, in its order. With RoPE,
// the dQ and dK columns of dqkv are turned back before Proj's gradients read
// them, and there is no dP. The tied head's dH goes into C's gradient before
// the scatter, as on the CPU.
//
// Every column sum, of the biases' gradients and of dγ and dβ, waits to the
// end, in one dispatch (SumColumns): the matrices they read are their
// blocks' own, which nothing after writes, and their gradients are read by
// nothing in the pass. The products, the sums and the scatters give the
// CPU's bits on the same inputs (derivation 8); the norms', the activations',
// RoPE's and the softmax's gradients lie within derivation 10's bounds of
// the CPU's, and of tasks/11-modern.md's.
func (g *Model) backward(b *Batch, a acts, t int) {
	c, ctx := g.m.Config, g.ctx
	_, kv := c.KV()
	dxs := []Mat{a.de} // the stream's gradient below each block, and above the last: dE, then each layer's dy
	for _, l := range a.layers {
		dxs = append(dxs, l.dy)
	}
	g.matmul(b, g.grad(g.head), a.z, true, a.yf, false, 1, 1)
	g.matmul(b, a.dyf, a.z, false, g.head, false, 1, 0)
	g.normDx(b, g.lnf, dxs[len(g.blocks)], a.dyf, a.xhatf, a.rf)
	sums := g.normSums(g.lnf, a.dyf, a.xhatf)
	for i, w := range slices.Backward(g.blocks) {
		l, dx := a.layers[i], dxs[i]
		// The MLP's branch, from the block's dY in l.dy: Fc₂, φ, Fc₁, LN₂.
		g.matmul(b, g.grad(w.fc2.w), l.f, true, l.dy, false, 1, 1)
		g.matmul(b, l.f, l.dy, false, w.fc2.w, true, 1, 0)
		g.activateBackward(b, l.h, l.f, l.h)
		g.matmul(b, g.grad(w.fc1.w), l.y2, true, l.h, false, 1, 1)
		g.matmul(b, l.y2, l.h, false, w.fc1.w, true, 1, 0)
		g.normDx(b, w.ln2, l.du, l.y2, l.xhat2, l.r2)
		ctx.Add(b, l.du, l.dy, l.du)
		// Attention's branch, from dU: Out, the heads, Proj, LN₁.
		g.matmul(b, g.grad(w.out.w), l.o, true, l.du, false, 1, 1)
		g.adaptBackward(b, w.out, l.o, l.du, l.uout, a.dlora)
		g.matmul(b, l.o, l.du, false, w.out.w, true, 1, 0)
		g.adaptDx(b, w.out, l.o, a.dlora)
		for j := range g.members() {
			_, _, v, p, do := g.split(l.qkv, l.s, l.o, t, j)
			_, _, dv, da, _ := g.split(l.dqkv, a.da, l.o, t, j)
			g.matmul(b, dv, p, true, do, false, 1, sum(j))
			g.matmul(b, da, do, false, v, true, 1, 0)
		}
		ctx.SoftmaxBackward(b, a.da, l.s)
		for j := range g.members() {
			q, k, _, _, _ := g.split(l.qkv, l.s, l.o, t, j)
			dq, dk, _, da, _ := g.split(l.dqkv, a.da, l.o, t, j)
			g.matmul(b, dq, da, false, k, false, g.alpha, 0)
			g.matmul(b, dk, da, true, q, false, g.alpha, sum(j))
		}
		if g.rope != nil {
			ctx.RotaryBackward(b, l.dqkv, c.D+kv, t, g.rope.cos, g.rope.sin)
		}
		g.matmul(b, g.grad(w.proj.w), l.y1, true, l.dqkv, false, 1, 1)
		g.adaptBackward(b, w.proj, l.y1, l.dqkv, l.uproj, a.dlora)
		g.matmul(b, l.y1, l.dqkv, false, w.proj.w, true, 1, 0)
		g.adaptDx(b, w.proj, l.y1, a.dlora)
		g.normDx(b, w.ln1, dx, l.y1, l.xhat1, l.r1)
		ctx.Add(b, dx, l.du, dx)
		sums = append(sums,
			Sum{Dst: g.grad(w.proj.b), X: l.dqkv}, Sum{Dst: g.grad(w.out.b), X: l.du},
			Sum{Dst: g.grad(w.fc1.b), X: l.h}, Sum{Dst: g.grad(w.fc2.b), X: l.dy})
		sums = append(sums, g.normSums(w.ln1, l.y1, l.xhat1)...)
		sums = append(sums, g.normSums(w.ln2, l.y2, l.xhat2)...)
	}
	ctx.ScatterAdd(b, g.grad(g.tok), a.de, a.orderC)
	if g.rope == nil {
		ctx.ScatterAdd(b, g.grad(g.pos), a.de, a.orderP)
	}
	ctx.SumColumns(b, sums...)
}

// grad is the matrix of the gradient of m, a parameter's matrix in the
// weights' buffer: the same place in the gradients' (D8).
func (g *Model) grad(m Mat) Mat {
	m.Buf = g.grads.buf
	return m
}

// members returns r = H/G, the heads of queries in a group, which share one
// head of keys and values (derivation 8 of tasks/11-modern.md): 1 in GPT-2's
// layout.
func (g *Model) members() int {
	kvHeads, _ := g.m.Config.KV()
	return g.m.Config.Heads / kvHeads
}

// split returns attention's matrices by window and head (derivation 7 of
// tasks/10b-gpu.md), read in place, for member j of every group: head
// h = g·r + j of each of the G groups g of r = H/G heads (derivation 8 of
// tasks/11-modern.md), n/t windows × G matrices each. Q, t×d_h, the columns
// of head h in qkv (n×(d + 2·G·d_h)) from 0; K and V, those of group g from
// d and d + G·d_h; S, t×t, head h's of s ((n·H)×t), the heads one after
// another; and O, t×d_h, the columns of head h in o (n×d). In GPT-2's layout
// r = 1 and j = 0, and the views are every head, each with K and V of its
// own, as before G. The backward pass reads dQ, dK, dV, dA and dO by the
// same views of its matrices.
func (g *Model) split(qkv, s, o Mat, t, j int) (q, k, v, sv, ov Mat) {
	c := g.m.Config
	kvHeads, kv := c.KV()
	n, d, w := o.Rows, o.Cols, qkv.Cols
	windows, dh, r := n/t, d/c.Heads, c.Heads/kvHeads
	q = Mat{Buf: qkv.Buf, Off: qkv.Off + j*dh, Rows: t, Cols: dh, LD: w, N1: windows, S1: t * w, N2: kvHeads, S2: r * dh}
	k = Mat{Buf: qkv.Buf, Off: qkv.Off + d, Rows: t, Cols: dh, LD: w, N1: windows, S1: t * w, N2: kvHeads, S2: dh}
	v = k
	v.Off += kv
	sv = Mat{Buf: s.Buf, Off: s.Off + j*t*t, Rows: t, Cols: t, LD: t, N1: windows, S1: c.Heads * t * t, N2: kvHeads, S2: r * t * t}
	ov = Mat{Buf: o.Buf, Off: o.Off + j*dh, Rows: t, Cols: dh, LD: d, N1: windows, S1: t * d, N2: kvHeads, S2: r * dh}
	return q, k, v, sv, ov
}

// sum returns the β of member j's product into a group's dK or dV: 0 for the
// first, which writes it, and 1 for the others, which add to it.
func sum(j int) float32 {
	if j == 0 {
		return 0
	}
	return 1
}

// matmul records a product of the model's passes: MatMul, or with
// Config.BF16 MatMulBF16, whose operands round to bf16 as they load (D12 of
// tasks/11-modern.md), every product of the CPU's model's with it.
func (g *Model) matmul(b *Batch, dst, a Mat, ta bool, bm Mat, tb bool, alpha, beta float32) {
	if g.m.Config.BF16 {
		g.ctx.MatMulBF16(b, dst, a, ta, bm, tb, alpha, beta)
		return
	}
	g.ctx.MatMul(b, dst, a, ta, bm, tb, alpha, beta)
}

// linear records y = x·W + b, nn.Linear's Forward, whose bits MatMul and
// AddBias give (step 5).
func (g *Model) linear(b *Batch, y, x Mat, l linear) {
	g.matmul(b, y, x, false, l.w, false, 1, 0)
	g.ctx.AddBias(b, y, l.b)
}

// adapt records the LoRA of l on the Linear's y = x·W + b, as nn.LoRA's
// forward: u = x·A into u (n×r), and y = fl(y + fl(s·(u·B))), the product at
// α = s and β = 1, whose kernel rounds α·Σ and then β·C + it once (step 12
// of tasks/12-finetune.md). Nothing without a LoRA.
func (g *Model) adapt(b *Batch, y, x, u Mat, l linear) {
	if !l.lora() {
		return
	}
	g.matmul(b, u, x, false, l.a, false, 1, 0)
	g.matmul(b, y, u, false, l.bl, false, l.s, 1)
}

// adaptBackward records the gradients of l's LoRA, as nn.LoRA's backward,
// for the Linear's input x, its output gradient dy and the LoRA's u of the
// forward pass: dU = fl(s·(dy·Bᵀ)) into du (n×r), then dB += fl(s·(uᵀ·dy))
// and dA += xᵀ·dU into the gradients' buffer. It comes before the Linear's
// dX, which may take x's place. Nothing without a LoRA.
func (g *Model) adaptBackward(b *Batch, l linear, x, dy, u, du Mat) {
	if !l.lora() {
		return
	}
	g.matmul(b, du, dy, false, l.bl, true, l.s, 0)
	g.matmul(b, g.grad(l.bl), u, true, dy, false, l.s, 1)
	g.matmul(b, g.grad(l.a), x, true, du, false, 1, 1)
}

// adaptDx records dx += dU·Aᵀ, after the Linear's dx = dy·Wᵀ, for du,
// adaptBackward's dU. Nothing without a LoRA.
func (g *Model) adaptDx(b *Batch, l linear, dx, du Mat) {
	if !l.lora() {
		return
	}
	g.matmul(b, dx, du, false, l.a, true, 1, 1)
}

// rows records the pass of the windows of t ids staged for a.ids, and the
// given rows of Y through the head into a.z (k×V), and, if targets is not
// nil, each row's loss into a.loss (1×k), with the uploads of all three.
func (g *Model) rows(b *Batch, a acts, t int, rows, targets []int) {
	h := &g.host
	h.rows, h.targets = appendIDs(h.rows[:0], rows), appendIDs(h.targets[:0], targets)
	b.UploadIDs(a.ids, h.ids)
	b.UploadIDs(a.rows, h.rows)
	if targets != nil {
		b.UploadIDs(a.targets, h.targets)
	}
	y := g.stream(b, a, t)
	g.ctx.Gather(b, a.picked, y, a.rows)
	g.matmul(b, a.z, a.picked, false, g.head, true, 1, 0)
	if targets != nil {
		g.ctx.CrossEntropy(b, a.loss, a.z, a.targets)
	}
}
