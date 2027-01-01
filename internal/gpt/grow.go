package gpt

import (
	"fmt"

	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// Grow appends k rows to the table C, and k rows of its own to an untied
// head, each the mean of that table's V old rows, summed in float64 and
// rounded once to float32, and sets Config.V to V + k (D5 and derivation 2 of
// tasks/12-finetune.md). A tied head is C, so it grows with it:
//
//	C' = [C; μ; …; μ]   (V+k)×d,   μ = (1/V) Σ_{i<V} C[i]
//
// Every old row keeps its bits, so on a text of old ids every row's first V
// logits are the model's before, and each new id gets the logit h·μ = z̄,
// the mean of the old ones. exp is convex, so e^{z̄} ≤ (1/V) Σ e^{z_i} = Z/V
// (Jensen), the normalizer grows to Z' ≤ Z·(1 + k/V), and the loss of every
// old target y of the row rises by
//
//	ℓ'_y − ℓ_y = ln(Z'/Z) = ln(1 + k·e^{z̄ − LSE(z)}) ≤ ln(1 + k/V).
//
// The new rows are also inputs, which read as an average id. Each Grad grows
// by k rows of 0 and keeps its old rows, as gradients accumulate.
//
// The parameters stay the same *nn.Param, with new tensors of the new shape,
// so Grow comes before anything that holds their numbers or shapes: an
// optimizer's moments, the GPU's model (whose passes then panic, D8 of
// tasks/10b-gpu.md), a sample of Generate, which reads the head of its start,
// and a Cache, which needs a Reset after it. It ends the last pass, so a
// Backward needs a Forward after it.
//
// Panics unless k ≥ 1 and the grown Config passes Check, which holds V + k to
// dataset.MaxVocab, before anything changes.
func (m *Model) Grow(k int) {
	if k < 1 {
		panic(fmt.Sprintf("gpt: Grow: k = %d, want ≥ 1 rows", k))
	}
	c := m.Config
	c.V += k
	if err := c.Check(); err != nil {
		panic(fmt.Sprintf("gpt: Grow: by %d rows: %v", k, err))
	}
	growRows(m.Tok.Table, k)
	if c.Untied {
		growRows(m.Head, k)
	}
	m.Config = c
	m.y = nil
}

// growRows replaces p's v×d weights by (v+k)×d ones, its v rows and then k
// rows at their mean, summed in float64 and rounded once, and its gradient by
// one of the same shape, its v rows and then k rows of 0.
func growRows(p *nn.Param, k int) {
	v, d := p.W.Shape[0], p.W.Shape[1]
	sum := make([]float64, d)
	for i := range v {
		for j, x := range p.W.Data[i*d : (i+1)*d] {
			sum[j] += float64(x)
		}
	}
	w, g := tensor.New(v+k, d), tensor.New(v+k, d)
	copy(w.Data, p.W.Data)
	copy(g.Data, p.Grad.Data)
	for j, s := range sum {
		mu := float32(s / float64(v))
		for r := v; r < v+k; r++ {
			w.Data[r*d+j] = mu
		}
	}
	p.W, p.Grad = w, g
}
