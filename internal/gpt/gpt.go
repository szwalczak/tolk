// Package gpt is the transformer language model of GPT-2: windows of token ids,
// each id looked up and added to the vector of its place in the window, through
// L blocks of masked self-attention and a small MLP, a last LayerNorm, and a
// head that is the embedding table itself, to V logits per row. The plan and
// derivations are in tasks/07-gpt.md. The layers are internal/nn's. Phase 9
// draws a sample through a sampler and, one id at a time, through a KV cache
// of each block (Generate, eval.go, tasks/09-inference.md). Phase 10 bounds an
// evaluation's batch by the memory its blocks keep (EvalWindows), and gives
// the logits of chosen rows alone (LogitsAt) for LAMBADA (tasks/10-gpt2.md).
// Phase 10b's model on the GPU scores the batches of an evaluation that this
// model scores (Batches), and reads its shape as any model's (Shape)
// (tasks/10b-gpu.md). Phase 11 makes the pieces of GPT-2's layout options of
// Config, whose zero values are GPT-2's: an RMSNorm in the place of every
// LayerNorm (Norm), a gated MLP, SwiGLU, in the place of GELU's (Act), and
// rotary positions, RoPE, in the place of the learned table (Pos)
// (tasks/11-modern.md), every product with its operands in bf16 (BF16), and
// heads of queries that share fewer heads of keys and values, GQA, with a
// cache as many times smaller (KVHeads). With RoPE a sample's cache may roll
// past T, a band of attention, instead of shifting (Roll, RollLosses). Phase
// 12 grows a trained model's vocabulary by rows at the mean of its table, the
// chat template's tokens (Grow, grow.go, tasks/12-finetune.md), and trains and
// scores batches of windows given whole, conversations padded on the right,
// with a weight on every row, the masked loss of a fine-tune (Padded,
// LossGradPadded and LossPadded, padded.go), and a fine-tune by LoRA, a
// low-rank update beside each matrix of attention, which a fine-tune trains
// in place of the matrices and then merges into them (LoRA, Adapters, Merge,
// lora.go). Phase 13 keeps a cache from one sample to the next, so that a turn
// of a conversation runs only its new ids (Cache, cache.go,
// tasks/13-conversation.md).
//
// Conventions:
//   - A text is a []uint16 of token ids in [0, V) (D5 of tasks/08-tinystories.md).
//     A batch of B windows of t ids is one list of B·t ids, window b at
//     ids[b·t : (b+1)·t], and every matrix has one row per (window, position): row
//     b·t + i, for position i of window b (D1). The ids that reach the layers, and
//     the targets, are ints, copied out of the text.
//   - A position p is a target: the id ids[p], predicted from what comes before
//     it, so 1 ≤ p < len(ids). Evaluation takes positions (D8).
//   - A training window has an end e: its inputs are ids[e−T : e] and its
//     targets ids[e−T+1 : e+1], read from the whole text (D7). Training takes
//     ends, the positions of Windows.
//   - Losses are negative log-likelihoods in nats, the mean over the rows of a
//     batch, or the mean weighted by the rows' weights for a Padded.
//   - Gradients accumulate, as in internal/nn: LossGrad adds into the Grad of
//     every parameter, and ZeroGrad clears them.
//   - A bad configuration, a window that does not fit its text and an id outside
//     [0, V) are programmer errors and panic.
package gpt

import (
	"fmt"
	"math"
	"slices"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// defaultTableStd is GPT-2's σ, which the tables of a Config that leaves Std 0
// keep (D6): a table is also the head, and a larger σ starts the model on
// confident random guesses (derivation 7).
const defaultTableStd = 0.02

// Config is the shape of a model (derivation 1 of tasks/07-gpt.md): a
// vocabulary of V ids, windows of up to T, embeddings and rows of D numbers,
// Heads heads of attention and L blocks. The head of the model is the embedding
// table unless Untied, which gives it a V×D table of its own (D5). Dropout is the
// p of D11 in every R. Std, if not 0, is the σ of every table and matrix. At 0, the
// model the plan recommends, the tables have σ = 0.02 and the matrices σ = 1/√D.
// The last layer of each branch has σ/√(2L) of the σ of the matrices (D6).
//
// Norm is the normalization of the 2L + 1 norms, LN₁ and LN₂ of each block and
// LN_f (D3 and D4 of tasks/11-modern.md): "", GPT-2's LayerNorm, or "rms", an
// RMSNorm. "" is the one spelling of GPT-2's choice, so that one model has one
// Config, and every Config of phases 7 to 10 is GPT-2's layout as it was. Act
// is the MLP of every block (D3 and D5 there): "", GPT-2's GELU on 4d units,
// or "swiglu", SwiGLU on Hidden() units, which Fc₁ feeds with a gate and a
// value each. Pos is how a row knows its place in the window (D3 and D6
// there): "", GPT-2's learned table P, added to the embedding, or "rope",
// rotary positions, which turn the queries and keys of every head of every
// block, with no table. KVHeads is G, the heads of keys and values of every
// block's attention (derivation 8 there): 0, GPT-2's, a head of keys and
// values for each of the Heads heads; or 1 ≤ G < Heads dividing Heads, so
// that the Heads/G heads of a group share one, grouped-query attention, and
// at G = 1 multi-query attention. 0 is the one spelling of GPT-2's choice, as
// "" is of the others.
//
// BF16 rounds the two operands of every product of every pass to bf16, to
// nearest, and sums in float32 (D12 of tasks/11-modern.md): the three of each
// Linear, the six of attention's heads and the three of the head. Everything
// else, the norms, the softmax, the activations, the loss, the residual adds
// and the embedding's lookup, stays float32, and so do the parameters. Off,
// the zero value, every bit is as before.
//
// LoRA is r, the rank of a low-rank update beside Proj and Out of every block
// (nn.LoRA, D14 and derivation 7 of tasks/12-finetune.md), at the scale
// s = LoRAAlpha/r: 0, none, as every model before; or 1 ≤ r ≤ D. Its
// matrices are parameters of their own, listed after all the others
// (Params, Adapters), so that a fine-tune trains them and not the matrices
// they sit beside. It does not go with BF16, whose rounding LoRA's products
// do not have.
type Config struct {
	V, T, D, Heads, L int
	Untied            bool
	Dropout           float32
	Std               float32
	Norm              string // "": LayerNorm, GPT-2's; "rms": RMSNorm
	Act               string // "": GELU on 4d units, GPT-2's; "swiglu": SwiGLU on Hidden()
	Pos               string // "": a learned table P, GPT-2's; "rope": rotary positions, no P
	KVHeads           int    // 0: a head of keys and values for each head, GPT-2's; else G, 1 ≤ G < Heads dividing Heads
	BF16              bool   // the products read their operands in bf16 (D12 of tasks/11-modern.md)
	LoRA              int    // 0: none; else r, the rank of a LoRA beside each Proj and Out (derivation 7 of tasks/12-finetune.md)
}

// The spellings of the options of Config that are not GPT-2's (D3 of
// tasks/11-modern.md), as the recipe's flags and the studio's form take them.
// gpt, gpu and recipe each ask of a Config which option it has, so they
// compare against these names: a misspelt name does not compile, where a
// misspelt string would quietly read as GPT-2's layout. "" spells GPT-2's
// choice of each.
const (
	NormRMS   = "rms"    // Config.Norm: an RMSNorm in the place of every LayerNorm
	ActSwiGLU = "swiglu" // Config.Act: SwiGLU in the place of every GELU MLP
	PosRoPE   = "rope"   // Config.Pos: rotary positions in the place of the table P
)

// Check returns an error unless New can build a model of the shape c: V from 1
// to dataset.MaxVocab, whose ids a text holds, T, D and L ≥ 1, Heads ≥ 1
// dividing D, KVHeads 0 or a divisor of Heads below it, Dropout in [0, 1),
// Std finite and ≥ 0, Norm "" or "rms", Act "" or "swiglu", and Pos "" or
// "rope", the last with an even d_h = D/Heads, since RoPE turns pairs of a
// head's numbers, and LoRA from 0 to D, but not with BF16. KVHeads = Heads
// is refused, since 0 spells it. It names the first field that fails by the
// recipe's flag, as mlp.Config.Check does, so that a program can pass its
// message on. A norm or an activation of the
// MLP's, such as "layer" or "gelu", is refused with a message that names the
// GPT's spellings.
func (c Config) Check() error {
	switch {
	case c.V < 1:
		return fmt.Errorf("V = %d, want ≥ 1", c.V)
	case c.V > dataset.MaxVocab:
		return fmt.Errorf("V = %d, want at most %d: a text holds its ids as uint16", c.V, dataset.MaxVocab)
	case c.T < 1:
		return fmt.Errorf("context = %d, want ≥ 1", c.T)
	case c.D < 1:
		return fmt.Errorf("emb = %d, want ≥ 1", c.D)
	case c.Heads < 1 || c.D%c.Heads != 0:
		return fmt.Errorf("heads = %d, want a divisor of emb = %d", c.Heads, c.D)
	case c.KVHeads == c.Heads:
		return fmt.Errorf("kv-heads = %d = heads: GPT-2's layout, a head of keys and values for each head, is kv-heads = 0", c.KVHeads)
	case c.KVHeads < 0 || c.KVHeads > 0 && c.Heads%c.KVHeads != 0: // G > Heads leaves Heads%G = Heads
		return fmt.Errorf("kv-heads = %d, want 0 (GPT-2's) or a divisor of heads = %d below it", c.KVHeads, c.Heads)
	case c.L < 1:
		return fmt.Errorf("layers = %d, want ≥ 1", c.L)
	case !(c.Dropout >= 0 && c.Dropout < 1): // NaN is neither
		return fmt.Errorf("dropout = %v, want 0 ≤ p < 1", c.Dropout)
	case !(c.Std >= 0 && c.Std <= math.MaxFloat32): // NaN is neither
		return fmt.Errorf("std = %v, want a finite number ≥ 0", c.Std)
	case c.Norm != "" && c.Norm != NormRMS:
		return fmt.Errorf(`norm = %q, want "" (GPT-2's LayerNorm) or rms (RMSNorm)`, c.Norm)
	case c.Act != "" && c.Act != ActSwiGLU:
		return fmt.Errorf(`act = %q, want "" (GPT-2's GELU) or swiglu (SwiGLU)`, c.Act)
	case c.Pos != "" && c.Pos != PosRoPE:
		return fmt.Errorf(`pos = %q, want "" (GPT-2's learned table) or rope (rotary positions)`, c.Pos)
	case c.Pos == PosRoPE && (c.D/c.Heads)%2 != 0:
		return fmt.Errorf("pos = rope with d_h = emb/heads = %d/%d = %d, want an even d_h: RoPE turns pairs of a head's numbers", c.D, c.Heads, c.D/c.Heads)
	case c.LoRA < 0 || c.LoRA > c.D:
		return fmt.Errorf("lora = %d, want 0 (none) or a rank from 1 to emb = %d", c.LoRA, c.D)
	case c.LoRA > 0 && c.BF16:
		return fmt.Errorf("lora = %d with bf16 products: LoRA's products do not round their operands", c.LoRA)
	}
	return nil
}

// newNorm returns a new norm of D numbers of the kind c.Norm, which Check has
// accepted (D4 of tasks/11-modern.md): a LayerNorm for "", with γ = 1 and
// β = 0, and an RMSNorm for "rms", with γ = 1. Neither draws from an RNG, so a
// seed gives either model the same weights in every other layer.
func (c Config) newNorm() nn.Norm {
	if c.Norm == NormRMS {
		return nn.NewRMSNorm(c.D)
	}
	return nn.NewLayerNorm(c.D)
}

// normParams returns the parameters of one norm of c (derivation 4 of
// tasks/11-modern.md): 2d for a LayerNorm, its γ and β, and d for an RMSNorm,
// its γ alone.
func (c Config) normParams() int {
	if c.Norm == NormRMS {
		return c.D
	}
	return 2 * c.D
}

// Hidden returns h, the width of the MLP of a block, Fc₂'s input (D5 and
// derivation 2 of tasks/11-modern.md): 4d for GELU, GPT-2's, and for SwiGLU
// 16·max(1, round(d/6)), the multiple of 16 nearest 8d/3, which keeps the
// parameters of GPT-2's MLP within 1.4% at d = 128 and 256, and 3.4% at
// d = 64, and keeps NEON's blocks of 16 columns whole. round takes a half up;
// the max is for d ≤ 2, where round(d/6) is 0.
func (c Config) Hidden() int {
	if c.Act == ActSwiGLU {
		return 16 * max(1, (c.D+3)/6)
	}
	return 4 * c.D
}

// newActivation returns a new activation of the kind c.Act, which Check has
// accepted (D5 of tasks/11-modern.md): GELU for "", and SwiGLU for "swiglu".
// Neither draws from an RNG.
func (c Config) newActivation() nn.Activation {
	if c.Act == ActSwiGLU {
		return &nn.SwiGLU{}
	}
	return &nn.GELU{}
}

// Fc1Out returns w, the width of Fc₁'s output, the activation's input: h for
// GELU, and 2h for SwiGLU, the gate and the value of each of its h units (D5
// of tasks/11-modern.md).
func (c Config) Fc1Out() int {
	if c.Act == ActSwiGLU {
		return 2 * c.Hidden()
	}
	return c.Hidden()
}

// rotary returns the turns of Pos "rope", which Check has accepted, that the
// attention of every block of one model shares (D6 of tasks/11-modern.md), of
// d_h = D/Heads, and nil for GPT-2's table. It draws nothing.
func (c Config) rotary() *nn.Rotary {
	if c.Pos == PosRoPE {
		return nn.NewRotary(c.D / c.Heads)
	}
	return nil
}

// KV returns G, the heads of keys and values of every block's attention, and
// G·d_h, the columns of its K and of its V, for a c that passes Check
// (derivation 8 of tasks/11-modern.md): Heads and D in GPT-2's layout, where
// KVHeads is 0. Proj's output has D + 2·G·d_h columns, and the cache of a
// sample holds G heads.
func (c Config) KV() (heads, cols int) {
	heads = c.KVHeads
	if heads == 0 {
		heads = c.Heads
	}
	return heads, heads * (c.D / c.Heads)
}

// tableStd returns the std of C, P and an untied head.
func (c Config) tableStd() float32 {
	if c.Std == 0 {
		return defaultTableStd
	}
	return c.Std
}

// matrixStd returns σ, the std of every matrix but the ends of the branches.
// 1/√D keeps a block's nonlinearities in their working range (derivation 8).
func (c Config) matrixStd() float32 {
	if c.Std == 0 {
		return float32(1 / math.Sqrt(float64(c.D)))
	}
	return c.Std
}

// branchStd returns the std of the last layer of a branch, Out and Fc₂:
// σ/√(2L), since 2L branches add to the stream and their variances add
// (derivation 8).
func (c Config) branchStd() float32 {
	return c.matrixStd() / float32(math.Sqrt(2*float64(c.L)))
}

// Model is the GPT of derivation 1 of tasks/07-gpt.md. B windows of t ≤ T ids x
// go through
//
//	E   = C[x] + P[0 … t−1]    (B·t)×d   Tok and Pos: the positions run from 0 in each window
//	X₀  = R(E)                 (B·t)×d   the dropout of D11, in training
//	X_ℓ = Block(X_{ℓ−1})       (B·t)×d   ℓ = 1 … L, Blocks
//	Y   = LN_f(X_L)            (B·t)×d   Norm
//	Z   = Y·Hᵀ                 (B·t)×V   the logits
//
// With Pos "rope" the model has no P, Pos is nil and E = C[x]: every block's
// attention turns its queries and keys by their positions in the window
// instead, through one nn.Rotary that the blocks share (D6 of
// tasks/11-modern.md). The head H is C itself, or with Untied a V×d table of
// its own, and has no bias (D5). With BF16, Z = bf(Y)·bf(H)ᵀ, and its
// backward's products read bf(dZ), bf(Y) and bf(H). LN_f is a LayerNorm, or
// with Norm "rms" an RMSNorm, as is every norm of the blocks. Backward runs
// the layers' Backward in reverse order. Each layer keeps what its Backward
// needs, and the model keeps Y. Config is a field, not embedded, as in
// mlp.Model.
//
// Every layer keeps its results from one pass to the next, and so does the model
// (D10 of tasks/08-tinystories.md): a training step allocates no tensor after its
// first, nor an evaluation after its first. The logits that Forward returns are
// the model's own, valid until its next pass. Generate keeps the keys and values
// of its sample in a Cache of the model's own, which it makes at its first
// sample (D6 of tasks/09-inference.md).
type Model struct {
	Config   Config
	Tok, Pos *nn.Embedding // C: V×d, P: T×d; no P with Pos "rope"
	R        *nn.Dropout   // at Config.Dropout, on E
	Blocks   []*Block
	Norm     nn.Norm   // LN_f: *nn.LayerNorm, or *nn.RMSNorm by Config.Norm
	Head     *nn.Param // H: V×d, Tok.Table itself unless Untied

	y    *tensor.Tensor // Y of the last Forward, for Backward; nil before one, and once another pass has taken inputs (ints, cut)
	drop *tensor.RNG    // the masks of every R (D11); nil at p = 0

	// The buffers of D10 of tasks/08-tinystories.md, kept from pass to pass.
	inputs, targets []int          // the ids and targets of a batch's windows, as ints (cut, ints)
	rows            []int          // the rows of weight > 0 of a Padded that LossPadded scores
	weights         []float32      // and their weights
	pos             []int          // the place of each row in its window
	batch           Batch          // the batch of an evaluation (Batches)
	e               *tensor.Tensor // E = C[x] + P[…]
	picked          *tensor.Tensor // the rows of Y that an evaluation scores, or the one that a sample draws from
	hT              *tensor.Tensor // Hᵀ (d×V), the copy that the logits read (transposeHead)
	z, dz           *tensor.Tensor // the logits and ∂L/∂Z
	dzT             *tensor.Tensor // dZᵀ, the copy that dH reads
	dh, dy          *tensor.Tensor // dZᵀ·Y before it is added into Head.Grad, and dY = dZ·H
	yr, dzr, hr     *tensor.Tensor // with BF16, the rounded Y (or picked rows), dZ and H that the head's products read
	ce              nn.CrossEntropy
	own             *Cache // the cache of Generate, Roll and RollLosses, nil before the first (restart)
}

// New returns a model of the shape c, initialized from rng by D6: C and then P
// at the tables' std, the blocks in order as NewBlock draws them, and an untied
// head last, at the tables' std. So a seed fixes the model, and tied and untied
// models of one seed have the same C, P and blocks, as do models of one seed
// with either norm, which draws nothing. RoPE draws P too and drops it, so its
// C and blocks are GPT-2's layout's at one seed (D6 of tasks/11-modern.md).
// With LoRA, the A of each block's Proj and then of its Out are drawn after
// everything else, the masks' seed included, so that the rest of the model is
// the one without LoRA, to the bit, and each B is 0 (addLoRA).
// SwiGLU's Fc₁ and Fc₂ have other shapes, so with it only C, P and the first
// block's attention are the draws of GELU's model. The biases are 0, every
// norm's gain is 1 and a LayerNorm's bias 0. At p > 0 one more draw, the last,
// seeds the RNG of the masks, so dropout moves no draw of the weights, and a
// seed fixes the masks too (D11).
//
// Panics with the error of c.Check, if any, before anything is drawn.
func New(c Config, rng *tensor.RNG) *Model {
	if err := c.Check(); err != nil {
		panic("gpt: New: " + err.Error())
	}
	std, rot := c.tableStd(), c.rotary()
	m := &Model{
		Config: c,
		Tok:    nn.NewEmbeddingStd(c.V, c.D, std, rng),
		Pos:    nn.NewEmbeddingStd(c.T, c.D, std, rng),
		R:      nn.NewDropout(c.Dropout),
		Norm:   c.newNorm(),
	}
	if rot != nil {
		m.Pos = nil // drawn, and dropped
	}
	for range c.L {
		m.Blocks = append(m.Blocks, newBlock(c, rng, rot))
	}
	m.Head = m.Tok.Table
	if c.Untied {
		m.Head = nn.NewParam(tensor.Randn(rng, c.V, c.D).Scale(std))
	}
	if c.Dropout > 0 {
		m.drop = tensor.NewRNG(uint64(rng.IntN(1 << 53)))
	}
	if c.LoRA > 0 {
		m.addLoRA(rng)
	}
	return m
}

// Masks returns the generator of the masks of every R (D11 of tasks/07-gpt.md),
// the model's own, which LossGrad draws from: the model's state that is not a
// parameter, which a checkpoint saves and restores in place (D12 of
// tasks/08-tinystories.md). It is nil at p = 0, where no mask is drawn.
func (m *Model) Masks() *tensor.RNG { return m.drop }

// Params returns the parameters in the order of derivation 1: C, P unless the
// model has RoPE, each block's (Block.Params), LN_f's (its gain, and a
// LayerNorm's bias), and an untied head; then, with LoRA, the adapters
// (Adapters). A tied table is listed once. They are the model's own, not
// copies: an update through them changes the model. So the parameters of a
// model with LoRA start with those of the model without it, in the same
// order, which a fine-tune copies from its base.
func (m *Model) Params() []*nn.Param {
	ps := []*nn.Param{m.Tok.Table}
	if m.Pos != nil {
		ps = append(ps, m.Pos.Table)
	}
	for _, b := range m.Blocks {
		ps = append(ps, b.Params()...)
	}
	ps = append(ps, m.Norm.Params()...)
	if m.Config.Untied {
		ps = append(ps, m.Head)
	}
	return append(ps, m.Adapters()...)
}

// NumParams returns the number of trained numbers (derivation 1, and
// derivations 4 and 8 of tasks/11-modern.md), with k the numbers of one norm,
// 2d for a LayerNorm and d for an RMSNorm, A those of attention, Proj
// d → d + 2·G·d_h and Out d → d with their biases, 2·(d + 1)·(d + G·d_h),
// which is 4d² + 4d at G = H, M those of the MLP, Fc₁ d → w and Fc₂ h → d
// with their biases, (d + 1)·w + (h + 1)·d: 8d² + 5d for GELU, where
// w = h = 4d, and 3dh + 2h + d for SwiGLU, where w = 2h, and P's T·d unless
// the model has RoPE:
//
//	N = V·d [+ T·d] + k + L·(A + M + 2k),   plus V·d if the head is untied
//
// which at GPT-2's layout is (V + T)·d + 2d + L·(12d² + 13d). The heads of
// queries do not enter, they only say how the columns are cut; the heads of
// keys and values do, through Proj's columns. LoRA of rank r adds
// L·r·((d + d + 2·G·d_h) + (d + d)), the A and B of Proj and of Out
// (derivation 7 of tasks/12-finetune.md): 442,368 at GPT-2's shape and r = 8.
func (m *Model) NumParams() int {
	c := m.Config
	k, w, h := c.normParams(), c.Fc1Out(), c.Hidden()
	_, kv := c.KV()
	attn := 2 * (c.D + 1) * (c.D + kv)
	mlp := (c.D+1)*w + (h+1)*c.D
	n := c.V*c.D + k + c.L*(attn+mlp+2*k)
	if c.Pos == "" {
		n += c.T * c.D
	}
	if c.Untied {
		n += c.V * c.D
	}
	return n + loraCount(c)
}

// ZeroGrad sets the gradient of every parameter to 0.
func (m *Model) ZeroGrad() {
	for _, p := range m.Params() {
		p.ZeroGrad()
	}
}

// Forward returns the logits Z ((B·t)×V) of the B windows of t ids in ids, the
// model's own tensor until its next pass: row b·t + i predicts the id after
// position i of window b, from the positions up to i of that window alone
// (causality, as in nn.Attention). It is the evaluation's pass, without masks:
// only LossGrad draws them (D11).
//
// Panics unless 1 ≤ t ≤ T, ids holds B ≥ 1 windows of t, and every id is in
// [0, V).
func (m *Model) Forward(ids []uint16, t int) *tensor.Tensor {
	return m.forward(m.ints(ids), t, nil, nil)
}

// Shape returns the model's Config: what a caller that takes any model with
// LogitsAt, the GPU's among them (tasks/10b-gpu.md), reads of its shape, as
// gpt2.ScoreLAMBADA does.
func (m *Model) Shape() Config { return m.Config }

// LogitsAt returns the given rows of Forward(ids, t), a len(rows)×V tensor, the
// model's own until its next pass: row k is Forward's row rows[k], to the bit
// (D9 of tasks/10-gpt2.md). Every row of the windows goes through the blocks,
// and only those of rows through the head, which at GPT-2's V of 50,257 would
// be most of the work for every row: so an evaluation reads the rows it scores,
// as scored does, and LAMBADA its passages' targets. rows may repeat, come in
// any order, or be empty.
//
// Panics as Forward does, or unless every row is in [0, len(ids)).
func (m *Model) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	for k, r := range rows {
		if r < 0 || r >= len(ids) {
			panic(fmt.Sprintf("gpt: LogitsAt: row %d at index %d, want one of the %d rows of ids", r, k, len(ids)))
		}
	}
	return m.logits(m.stream(m.ints(ids), t, nil, nil), rows)
}

// ints returns ids as the ints that the embedding takes, in the model's buffer of
// inputs until its next pass. That ends the last one, whose embedding kept the
// same buffer for its Backward, even if the new pass then refuses ids.
func (m *Model) ints(ids []uint16) []int {
	m.y = nil
	m.inputs = dataset.AppendInts(m.inputs[:0], ids)
	return m.inputs
}

// forward is Forward on the ints of the windows, with the masks of drop, filling
// in trace as stream does.
func (m *Model) forward(ids []int, t int, drop *tensor.RNG, trace []Trace) *tensor.Tensor {
	y := m.stream(ids, t, drop, trace)
	m.transposeHead()
	return m.head(y)
}

// transposeHead makes Hᵀ (d×V), the copy of the head that the logits read,
// from H as it is now, rounded to bf16 with BF16. A pass of training or of an
// evaluation makes it again, since the weights change between steps. A sample
// makes it once, at its start, since they do not change during it (D6 of
// tasks/09-inference.md), and a Cache once for all its samples (D3 of
// tasks/13-conversation.md).
func (m *Model) transposeHead() {
	m.hT = tensor.TransposeInto(m.hT, m.Head.W)
	m.bf(&m.hT, m.hT)
}

// head returns Z = Y·Hᵀ for the rows of y, in the model's buffer of the logits,
// through the Hᵀ of the last transposeHead: the last line of forward, of logits
// and of next. With BF16 it reads bf(Y), a copy, and y stays as it is.
func (m *Model) head(y *tensor.Tensor) *tensor.Tensor {
	m.z = tensor.MatMulInto(m.z, m.bf(&m.yr, y), m.hT)
	return m.z
}

// bf returns what a product of the head reads of x, through *buf, a buffer of
// the model's: nn.Operand at Config.BF16 (D12 of tasks/11-modern.md).
func (m *Model) bf(buf **tensor.Tensor, x *tensor.Tensor) *tensor.Tensor {
	return nn.Operand(m.Config.BF16, buf, x)
}

// embed returns E = C[x] + P[p] (r×d) for r ids x at the positions p, in the
// model's buffer: the first line of every pass. With RoPE it returns C[x],
// the embedding's own tensor, and the blocks' attention reads the positions
// (D6 of tasks/11-modern.md).
func (m *Model) embed(ids, pos []int) *tensor.Tensor {
	if m.Pos == nil {
		return m.Tok.Forward(ids, 1)
	}
	m.e = tensor.AddInto(m.e, m.Tok.Forward(ids, 1), m.Pos.Forward(pos, 1))
	return m.e
}

// stream returns Y ((B·t)×d) of the B windows of t ids in ids, and keeps it for
// Backward: all of forward but the head, which an evaluation and a sample run
// only on the rows they read (logits, next). The embedding keeps ids, not a copy, for
// Backward: they are the model's buffer of inputs. The masks come from drop, R's
// and then each block's, and a nil drop means evaluation. When trace is not nil,
// one Trace per block, it fills in their streams. Panics as Forward does.
func (m *Model) stream(ids []int, t int, drop *tensor.RNG, trace []Trace) *tensor.Tensor {
	if t < 1 || t > m.Config.T || len(ids) == 0 || len(ids)%t != 0 {
		panic(fmt.Sprintf("gpt: Forward: %d ids in windows of t = %d, want B ≥ 1 windows and 1 ≤ t ≤ %d", len(ids), t, m.Config.T))
	}
	m.pos = m.pos[:0]
	for k := range ids {
		m.pos = append(m.pos, k%t)
	}
	x := m.R.Forward(m.embed(ids, m.pos), drop)
	for l, b := range m.Blocks {
		x = b.Forward(x, t, drop)
		if trace != nil {
			trace[l].Stream = x
		}
	}
	m.y = m.Norm.Forward(x, true) // a GPT's norms ignore the mode
	return m.y
}

// logits returns Z of the given rows of y, a len(rows)×V tensor, the model's
// own until its next pass: row k is y[rows[k]]·Hᵀ. Forward's last line on fewer
// rows, whose logits are the same (D8). It transposes H first, as forward does.
func (m *Model) logits(y *tensor.Tensor, rows []int) *tensor.Tensor {
	m.transposeHead()
	return m.head(m.pick(y, rows))
}

// next returns the logits of the last row of y (1×V), the model's own until
// its next pass, through the Hᵀ that a sample made at its start (D6 of
// tasks/09-inference.md), or its Cache before it: the logits that a sample
// draws its next id from.
func (m *Model) next(y *tensor.Tensor) *tensor.Tensor {
	return m.head(m.pick(y, []int{y.Shape[0] - 1}))
}

// pick returns the given rows of y (LN_f's, contiguous), a len(rows)×d
// tensor, in the model's buffer until its next pass.
func (m *Model) pick(y *tensor.Tensor, rows []int) *tensor.Tensor {
	d := m.Config.D
	m.picked = tensor.Reuse(m.picked, len(rows), d)
	for k, r := range rows {
		copy(m.picked.Data[k*d:(k+1)*d], y.Data[r*d:(r+1)*d])
	}
	return m.picked
}

// Backward takes dZ = ∂L/∂Z ((B·t)×V) for the last Forward and adds the gradient
// of the loss into the Grad of every parameter (derivations 6 and 7):
//
//	dH += dZᵀ·Y            V×d: with a tied head, the same Grad as C's
//	dY  = dZ·H             (B·t)×d; with BF16 both read bf(dZ), bf(Y) and bf(H)
//	dX_L = LN_f.Backward(dY)
//	dX_{ℓ−1} = Block.Backward(dX_ℓ),   ℓ = L … 1
//	dE  = R.Backward(dX₀)
//	dC += the scatter-add of dE over x
//	dP += the scatter-add of dE over the positions, unless the model has RoPE
//
// Panics if no Forward came before, or since then a sample of Generate or a pass
// that panicked, or unless dz is (B·t)×V for that Forward; both are checked
// before anything is added.
func (m *Model) Backward(dz *tensor.Tensor) { m.backward(dz, nil) }

// backward is Backward, and when trace is not nil, one Trace per block, it fills
// in their gradients.
func (m *Model) backward(dz *tensor.Tensor, trace []Trace) {
	if m.y == nil {
		panic("gpt: Backward: no Forward before it, or since then a sample of Generate or a pass that panicked")
	}
	if !slices.Equal(dz.Shape, []int{m.y.Shape[0], m.Config.V}) {
		panic(fmt.Sprintf("gpt: Backward: dz has shape %v, want %d×%d", dz.Shape, m.y.Shape[0], m.Config.V))
	}
	m.dzT = tensor.TransposeInto(m.dzT, dz)
	m.dh = tensor.MatMulInto(m.dh, m.bf(&m.dzT, m.dzT), m.bf(&m.yr, m.y))
	for i, g := range m.dh.Data {
		m.Head.Grad.Data[i] += g
	}
	m.dy = tensor.MatMulInto(m.dy, m.bf(&m.dzr, dz), m.bf(&m.hr, m.Head.W))
	dx := m.Norm.Backward(m.dy)
	for l, b := range slices.Backward(m.Blocks) {
		if trace != nil {
			trace[l].Grad = dx
		}
		dx = b.Backward(dx)
	}
	de := m.R.Backward(dx)
	m.Tok.Backward(de)
	if m.Pos != nil {
		m.Pos.Backward(de)
	}
}

// LossGrad returns the mean cross-entropy over every row of the windows that
// end at ends (D7), B = len(ends) windows of T rows,
//
//	L = (1/(B·T)) Σ_rows (LSE(z_r) − z_r[target of r])
//
// and adds ∂L/∂θ into the Grad of every parameter θ, backpropagating dZ from
// nn.SoftmaxCrossEntropy. Gradients accumulate, so a training step calls
// ZeroGrad first. At p > 0 this is the one pass that draws masks, so its loss is
// that of the thinned network, and each call has masks of its own (D11).
//
// Panics if ends is empty, unless T ≤ e < len(ids) for every end e, as Forward
// does, and unless every target is in [0, V); all of it before anything is
// added. A model that diverged gives a loss that is not finite, without a panic,
// which is what stops trainer.Run.
func (m *Model) LossGrad(ids []uint16, ends []int) float64 { return m.lossGrad(ids, ends, m.drop, nil) }

// lossGrad is LossGrad with the masks of drop, and when trace is not nil, one Trace
// per block, it fills them in.
func (m *Model) lossGrad(ids []uint16, ends []int, drop *tensor.RNG, trace []Trace) float64 {
	x, y := m.cut(ids, ends)
	return m.pass(x, y, m.Config.T, nil, drop, trace)
}

// pass is a training pass on the windows of t ids x, whose rows have the
// targets y and the weights w, nil for 1 each: forward with the masks of drop,
// nn.SoftmaxCrossEntropy's weighted mean and its dZ, and backward, which adds
// the gradient into every Grad. It returns the loss, and fills in trace as
// forward and backward do. The last lines of LossGrad and LossGradPadded.
func (m *Model) pass(x, y []int, t int, w []float32, drop *tensor.RNG, trace []Trace) float64 {
	z := m.forward(x, t, drop, trace)
	m.dz = tensor.Reuse(m.dz, z.Shape...) // every entry written by the loss
	loss := m.ce.Loss(z, y, w, m.dz)
	m.backward(m.dz, trace)
	return loss
}

// Trace is what Inspect sees of one block ℓ (derivation 6 of tasks/07-gpt.md), for
// the B windows of its batch, each (B·T)×d, as mlp.Trace sees a hidden layer:
//
//	Stream = X_ℓ    the residual stream after the block
//	Grad   = dX_ℓ   ∂L/∂X_ℓ, the gradient of the batch's mean loss at it
//
// They are copies, the caller's own: the next pass of the model writes into the
// tensors of this one (D10 of tasks/08-tinystories.md).
type Trace struct{ Stream, Grad *tensor.Tensor }

// Inspect returns the loss of the windows that end at ends and the Trace of every
// block, from the first up. It sets every Grad to 0 first and leaves the gradient
// of this batch in it, as LossGrad would leave it, so that the gradient of every
// weight can be read too. Inside a training run it would replace the gradient of
// a step, so it is called between runs, where it changes no number of them: the
// next step starts with ZeroGrad. For that it runs without masks and draws none, so
// at p > 0 it sees the whole network, not a thinned one.
//
// Panics as LossGrad does.
func (m *Model) Inspect(ids []uint16, ends []int) (loss float64, blocks []Trace) {
	blocks = make([]Trace, len(m.Blocks))
	m.ZeroGrad()
	loss = m.lossGrad(ids, ends, nil, blocks)
	for l, b := range blocks {
		blocks[l] = Trace{Stream: tensor.CopyInto(nil, b.Stream), Grad: tensor.CopyInto(nil, b.Grad)}
	}
	return loss, blocks
}

// cut returns the inputs and the targets of the windows that end at ends,
// one window after the other: ids[e−T : e] and ids[e−T+1 : e+1] for each end e
// (D7), as ints in the model's buffers until its next pass. That ends the last
// one, as in ints. Panics unless T ≤ e < len(ids).
func (m *Model) cut(ids []uint16, ends []int) (x, y []int) {
	m.y = nil
	t := m.Config.T
	x, y = m.inputs[:0], m.targets[:0]
	for k, e := range ends {
		if e < t || e >= len(ids) {
			panic(fmt.Sprintf("gpt: window end %d (index %d of the batch) in a text of %d ids, want %d ≤ e < %d", e, k, len(ids), t, len(ids)))
		}
		x = dataset.AppendInts(x, ids[e-t:e])
		y = dataset.AppendInts(y, ids[e-t+1:e+1])
	}
	m.inputs, m.targets = x, y
	return x, y
}
