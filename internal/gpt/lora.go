package gpt

import (
	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// LoRAAlpha is α of LoRA's scale s = α/r (derivation 7 of
// tasks/12-finetune.md): Hu et al. (2021) set α to the first r they tried
// and did not tune it, and this phase's first r is 8, so s = 1 at r = 8.
// Under Adam, s = α/r makes the first steps' ΔW the same at any r, so a
// change of r does not move the rate.
const LoRAAlpha = 8

// loraScale returns s = LoRAAlpha/r for the rank r ≥ 1, in float32.
func loraScale(r int) float32 { return float32(float64(LoRAAlpha) / float64(r)) }

// addLoRA sets a LoRA of rank Config.LoRA beside Proj and Out of every block
// (nn.NewLoRA), each A drawn from rng in the order of the blocks, Proj's and
// then Out's, and each B at 0, so that the model is the one without them, to
// the bit (derivation 7 of tasks/12-finetune.md).
func (m *Model) addLoRA(rng *tensor.RNG) {
	r, s := m.Config.LoRA, loraScale(m.Config.LoRA)
	for _, b := range m.Blocks {
		for _, l := range adapted(b) {
			in, out := l.W.W.Shape[0], l.W.W.Shape[1]
			l.LoRA = nn.NewLoRA(in, out, r, s, rng)
		}
	}
}

// adapted returns the Linears of b that a LoRA sits beside, Proj and then
// Out (D14 of tasks/12-finetune.md): the one place that names them, for
// addLoRA, Adapters and Merge.
func adapted(b *Block) []*nn.Linear { return []*nn.Linear{b.Attn.Proj, b.Attn.Out} }

// Adapters returns the parameters of the model's LoRAs, the A and B of each
// block's Proj and then of its Out, in the order of the blocks, as Params
// lists them after all the others; nil for a model without LoRA. A fine-tune
// by LoRA trains these and the new rows of C, and leaves the rest at its
// bits (D14 of tasks/12-finetune.md).
func (m *Model) Adapters() []*nn.Param {
	if m.Config.LoRA == 0 {
		return nil
	}
	var ps []*nn.Param
	for _, b := range m.Blocks {
		for _, l := range adapted(b) {
			ps = append(ps, l.LoRA.Params()...)
		}
	}
	return ps
}

// Merge adds every LoRA's ΔW = s·A·B into the matrix it sits beside, each
// entry summed in float64 and rounded once (nn.Linear.Merge), removes the
// LoRAs and sets Config.LoRA to 0 (derivation 7 of tasks/12-finetune.md). The
// merged model is the model without LoRA of the same shape, whose outputs lie
// within the noise floor of the unmerged model's (derivation 6 of
// tasks/10b-gpu.md), and whose Params are the unmerged model's but the
// adapters. It ends the last pass, so a Backward needs a Forward after it. It
// comes before a sample, as Grow does, and a Cache made before it needs a Reset
// after it. The GPU's model of the unmerged model then panics, since its
// parameters are fewer than it moved (D8 of tasks/10b-gpu.md). A model without
// LoRA is left as it is.
func (m *Model) Merge() {
	if m.Config.LoRA == 0 {
		return
	}
	for _, b := range m.Blocks {
		for _, l := range adapted(b) {
			l.Merge()
		}
	}
	m.Config.LoRA = 0
	m.y = nil
}

// loraCount returns the numbers of the adapters of a model of the shape c,
// those that NumParams adds for LoRA: 0 without it.
func loraCount(c Config) int {
	_, kv := c.KV()
	return c.L * c.LoRA * ((c.D + c.D + 2*kv) + (c.D + c.D))
}
