package gpu

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// TestMatMulBF16 (D12 of tasks/11-modern.md): MatMulBF16 is MatMul on
// operands rounded to bf16 to nearest, to the bit, at every shape of MatMul's
// table, every layout read in place and attention's six products, with each
// pair of transposes and each scale. In one batch, MatMulBF16 runs on the
// operands of the table (operands), MatMul on a copy of them whose every entry
// of A and B is rounded beforehand by tensor.RoundBF16, and MatMul on a copy
// as they are. Then:
//   - every entry of every C of MatMulBF16 has the bits of the rounded copy's;
//   - every other float32 of its buffer keeps its bits: the kernel rounds the
//     operands as it loads them, and writes none of them back;
//   - most entries of C differ from those of MatMul on the operands as they
//     are, so the constant reaches the kernel;
//   - at α = 1 and β = 0, every C is tensor.MatMul's of the rounded operands,
//     the CPU's rounded product (TestMatMulIsCPU's products).
func TestMatMulBF16(t *testing.T) {
	c := testContext(t)
	var cpu []product
	for _, p := range shapeProducts() {
		p.alpha, p.beta = 1, 0
		cpu = append(cpu, p)
	}
	for _, tt := range []struct {
		name string
		ps   []product
	}{
		{"shapes", shapeProducts()},
		{"layouts", layoutProducts()},
		{"attention", attentionProducts()},
		{"the CPU's", cpu},
	} {
		t.Run(tt.name, func(t *testing.T) {
			pl, buf, isC := operands(t, c, tt.ps)
			u, f := buf.u, buf.host
			before := slices.Clone(u)
			copyOf := func(round bool) ([]placed, *testBuffer) {
				cp := newTestBuffer(t, c, len(u))
				copy(cp.u, u)
				g, q := cp.host, slices.Clone(pl)
				for i := range q {
					p := &q[i]
					p.a.Buf, p.b.Buf, p.c.Buf = cp.buf, cp.buf, cp.buf
					for _, m := range []Mat{p.a, p.b} {
						if round {
							each(m, func(i1, i2, i, j int) { x := at(m, i1, i2, i, j); g[x] = tensor.RoundBF16(g[x]) })
						}
					}
				}
				return q, cp
			}
			rounded, onRounded := copyOf(true)
			plain, onPlain := copyOf(false)
			ur, up := onRounded.u, onPlain.u
			b := begin(c, buf, onRounded, onPlain)
			for i, p := range pl {
				c.MatMulBF16(b, p.c, p.a, p.ta, p.b, p.tb, p.alpha, p.beta)
				r, q := rounded[i], plain[i]
				c.MatMul(b, r.c, r.a, r.ta, r.b, r.tb, r.alpha, r.beta)
				c.MatMul(b, q.c, q.a, q.ta, q.b, q.tb, q.alpha, q.beta)
			}
			finish(t, b, buf, onRounded, onPlain)
			var entries, differ int
			for i := range u {
				switch {
				case !isC[i] && u[i] != before[i]:
					t.Fatalf("float32 %d of %d, no entry of a C, was %#x and is %#x", i, len(u), before[i], u[i])
				case isC[i] && u[i] != ur[i]:
					t.Fatalf("float32 %d of %d, an entry of a C: %g, MatMul on the rounded operands %g",
						i, len(u), f[i], math.Float32frombits(ur[i]))
				case isC[i]:
					entries++
					if u[i] != up[i] {
						differ++
					}
				}
			}
			t.Logf("%d products, %d entries of C, %d of them other than MatMul's on the operands as they are", len(pl), entries, differ)
			if !(differ > entries/2) {
				t.Errorf("%d of %d entries of C differ from MatMul's on the operands as they are, want most", differ, entries)
			}
			if tt.name == "the CPU's" {
				bf16IsCPU(t, pl, f)
			}
		})
	}
}

// TestMatMulBF16Special: the kernel's rounding is tensor.RoundBF16 on the
// numbers that random operands rarely or never hold (D11 of
// tasks/11-modern.md): ties, which go to the even neighbor; a tie's
// neighbors; the largest float32s, which round to infinity, and the number
// below their tie, which does not; the infinities; the least normal number;
// and NaNs, two of them with their payload in the low half alone, which an
// integer rounding without its test of a NaN would carry into an infinity.
// Each is an entry of A, n×1, times B = [1] at α = 1 and β = 0, so that C's
// entry is bf(a)·1, exact: RoundBF16's bits, or a NaN for a NaN. No
// subnormal: the GPU's arithmetic flushes those, whatever the rounding.
func TestMatMulBF16Special(t *testing.T) {
	c := testContext(t)
	bits := []uint32{
		0x3F808000, 0xBF808000, // ±(1 + 2⁻⁸), a tie: to ±1, the even neighbor
		0x3F818000, 0xBF818000, // a tie between 0x3F81 and 0x3F82: to the even, up
		0x3F807FFF, 0x3F808001, // a tie's neighbors: down and up
		0x7F7FFFFF, 0xFF7FFFFF, // ±the largest float32: to ±∞
		0x7F7F7FFF,             // below the tie under it: 0x7F7F0000
		0x7F800000, 0xFF800000, // ±∞
		0x00800000, 0x00807FFF, // the least normal number, and one that rounds to it
		0x7FC00000, 0xFFC00001, // NaNs
		0x7F800001, 0x7F807FFF, // NaNs whose payload is in the low half alone
	}
	n := len(bits)
	buf := newTestBuffer(t, c, 2*n+1)
	copy(buf.u, bits)
	buf.host[n] = 1
	b := begin(c, buf)
	c.MatMulBF16(b, Dense(buf.buf, n+1, n, 1), Dense(buf.buf, 0, n, 1), false, Dense(buf.buf, n, 1, 1), false, 1, 0)
	finish(t, b, buf)
	for i, x := range bits {
		f, got := math.Float32frombits(x), buf.host[n+1+i]
		want := tensor.RoundBF16(f)
		if math.IsNaN(float64(f)) && !math.IsNaN(float64(got)) || !math.IsNaN(float64(f)) && math.Float32bits(got) != math.Float32bits(want) {
			t.Errorf("%#08x: bf(a)·1 is %#08x (%g), want RoundBF16's %#08x (%g)", x, math.Float32bits(got), got, math.Float32bits(want), want)
		}
	}
}

// bf16IsCPU checks that each product of pl, single matrices at α = 1 and
// β = 0 whose operands and results lie in f, has the bits of tensor.MatMul of
// its operands rounded to bf16: op(A) and op(B) copied, then rounded.
func bf16IsCPU(t *testing.T, pl []placed, f []float32) {
	t.Helper()
	for _, p := range pl {
		a, b := tensor.New(p.m, p.k), tensor.New(p.k, p.n)
		for i := range p.m {
			for q := range p.k {
				a.Data[i*p.k+q] = f[op(p.a, p.ta, 0, 0, i, q)]
			}
		}
		for q := range p.k {
			for j := range p.n {
				b.Data[q*p.n+j] = f[op(p.b, p.tb, 0, 0, q, j)]
			}
		}
		want := tensor.MatMul(tensor.RoundBF16Into(a, a), tensor.RoundBF16Into(b, b))
		for i := range p.m * p.n {
			if got := f[at(p.c, 0, 0, i/p.n, i%p.n)]; math.Float32bits(got) != math.Float32bits(want.Data[i]) {
				t.Errorf("%v: entry (%d, %d) is %g, the CPU's on the rounded operands %g", p.product, i/p.n, i%p.n, got, want.Data[i])
				break
			}
		}
	}
}

// bf16Configs are the models of TestModelBF16 (derivation 11 of
// tasks/11-modern.md), with BF16: GPT-2's layout and the three options, at
// d = 32, L = 2 and T = 32, run on bf16Windows windows, enough for tens of
// flips in a pass.
var bf16Configs = []gpt.Config{
	{V: 70, T: 32, D: 32, Heads: 4, L: 2, BF16: true},
	allThree(gpt.Config{V: 70, T: 32, D: 32, Heads: 4, L: 2, Untied: true, BF16: true}),
}

const bf16Windows = 64

// bf16Seeds are the nudges whose largest Δ is the bf16 model's floor Δ_b.
var bf16Seeds = []uint64{3, 4, 5}

// sameShare is the share of the n-number parts of got and want, one after
// another, that have the same bits.
func sameShare(got, want []float32, n int) float64 {
	same := 0
	for k := 0; k < len(got); k += n {
		if testutil.SameBits(got[k:k+n], want[k:k+n]) {
			same++
		}
	}
	return float64(same) / float64(len(got)/n)
}

// TestModelBF16 is derivation 11 of tasks/11-modern.md: on each model of
// bf16Configs (randomModel), the GPU's model with BF16 against the CPU's,
// with every floor Δ_b the largest of the nudges of bf16Seeds, measured on
// the CPU first.
//   - Forward's logits lie within 10·Δ_b of the CPU's, and at least 90% of
//     their rows have the CPU's bits: the rounding erases the float32
//     differences of the other kernels where no operand flips. Two runs give
//     the same bits, and LogitsAt gives Forward's rows, to the bit: its
//     product of the picked rows rounds as Forward's does.
//   - LossGrad's loss lies within 10·Δ_b of the CPU's, Δ_b the rows' losses',
//     and every entry of every gradient within 10·Δ_b of the CPU's, Δ_b that
//     parameter's.
//   - On one window, over bf16Texts texts, the median share of the entries
//     of the gradient of each Linear's W, and of an untied head's, products
//     of rounded operands, that have the CPU's bits is at least half. A
//     product of the backward pass that did not round keeps none on any
//     text. One text's share is chance: a flip moves its row of dX by a bf16
//     ulp, which then flips operands of the later products, so the shares
//     fall along the backward pass from the first flip on. On 20 texts the
//     least share of a model in GPT-2's layout fell below half on 3 on the
//     M3 and on 7 on the T4, whose 0.021 on the text of phase 11's test was
//     the M3's 0.865 (step 7 of tasks/12b-cuda.md). On all 64 windows
//     almost none do: each entry sums 2,048 rows, and the backward pass's
//     float32 differences flip about one operand in 500 (step 10's Results).
//
// It logs each Δ_b against the float32 model's Δ, the largest ratios of an
// error to 10·Δ_b, the shares of the bits kept, and the share of the rows of
// logits that the float32 model keeps on the GPU, for contrast.
func TestModelBF16(t *testing.T) {
	ctx := testContext(t)
	for _, c := range bf16Configs {
		t.Run(shapeName(c, bf16Windows, c.T)+"_bf16", func(t *testing.T) {
			m := randomModel(c)
			text := testutil.RandomText(tensor.NewRNG(2), bf16Windows*c.T, c.V)
			cpuZ, zDelta := floorOver(m, bf16Seeds, func() []float32 { return m.Forward(text, c.T).Data })
			ids := testutil.RandomText(tensor.NewRNG(2), (bf16Windows+1)*(c.T+1), c.V)
			var ends []int // as ends draws them, in a text long enough for more windows than T
			for k := range bf16Windows {
				ends = append(ends, (k+1)*c.T+k)
			}
			cpuGrads, deltas := gradFloorOver(m, ids, ends, bf16Seeds)
			_, lossDelta := floorOver(m, bf16Seeds, func() []float64 { return rowLosses(m, ids, ends) })
			cpuLoss := m.LossGrad(ids, ends)
			m.ZeroGrad()
			plain := c
			plain.BF16 = false
			m32 := randomModel(plain)
			cpuZ32, zDelta32 := floor(m32, func() []float32 { return m32.Forward(text, c.T).Data })

			g, err := NewModel(ctx, m)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Release()
			z := slices.Clone(g.Forward(text, c.T).Data)
			if !testutil.SameBits(g.Forward(text, c.T).Data, z) {
				t.Error("two runs of the GPU gave other bits")
			}
			var ratio float64
			for i, x := range z {
				err := math.Abs(float64(x) - float64(cpuZ[i]))
				if !(err <= testutil.FloorFactor*zDelta) {
					t.Fatalf("logit %d: the GPU's %g, the CPU's %g, %.3g apart, past 10·Δ_b = %.3g", i, x, cpuZ[i], err, testutil.FloorFactor*zDelta)
				}
				ratio = max(ratio, err/(testutil.FloorFactor*zDelta))
			}
			picked := []int{len(text) - 1, 0, c.T}
			at := g.LogitsAt(text, c.T, picked)
			for k, r := range picked {
				if !testutil.SameBits(at.Data[k*c.V:(k+1)*c.V], z[r*c.V:(r+1)*c.V]) {
					t.Errorf("LogitsAt's row %d is not Forward's row %d", k, r)
				}
			}
			rows := sameShare(z, cpuZ, c.V)
			if !(rows >= 0.9) {
				t.Errorf("%.4f of the rows of logits have the CPU's bits, want at least 0.9", rows)
			}
			_, g32 := newModel(t, ctx, plain)
			rows32 := sameShare(g32.Forward(text, c.T).Data, cpuZ32, c.V)
			t.Logf("logits: Δ_b = %.3g (float32's Δ %.3g); the largest error is %.3f of 10·Δ_b; %.4f of the rows keep the CPU's bits, %.4f in float32",
				zDelta, zDelta32, ratio, rows, rows32)

			g.ZeroGrad()
			loss := g.LossGrad(ids, ends)
			if err := math.Abs(loss - cpuLoss); !(err <= testutil.FloorFactor*lossDelta) {
				t.Errorf("loss: the GPU's %.9f, the CPU's %.9f, past 10·Δ_b = %.3g", loss, cpuLoss, testutil.FloorFactor*lossDelta)
			}
			linear := map[*nn.Param]string{}
			for l, b := range m.Blocks {
				for name, w := range map[string]*nn.Param{"Proj": b.Attn.Proj.W, "Out": b.Attn.Out.W, "Fc₁": b.Fc1.W, "Fc₂": b.Fc2.W} {
					linear[w] = fmt.Sprintf("block %d's %s", l, name)
				}
			}
			if c.Untied {
				linear[m.Head] = "the head"
			}
			ratio = gradsWithin(t, grads(m), cpuGrads, deltas) // each deltas[i] a Δ_b

			kept := 1.0 // the least share of a Linear's or an untied head's dW that keeps the CPU's bits
			for i, p := range m.Params() {
				if _, ok := linear[p]; ok {
					kept = min(kept, sameShare(p.Grad.Data, cpuGrads[i], 1))
				}
			}
			t.Logf("loss: Δ_b = %.3g, the GPU's %.3f of 10·Δ_b apart. Gradients: Δ_b %.3g to %.3g, the largest error %.3f of 10·Δ_b; at least %.4f of a Linear's or an untied head's dW keeps the CPU's bits",
				lossDelta, math.Abs(loss-cpuLoss)/(testutil.FloorFactor*lossDelta), slices.Min(deltas), slices.Max(deltas), ratio, kept)

			byParam, low := oneWindowShares(m, g, linear)
			var medians []string
			for i, p := range m.Params() {
				name, ok := linear[p]
				if !ok {
					continue
				}
				median := median(byParam[i])
				medians = append(medians, fmt.Sprintf("%.3f", median))
				if !(median >= 0.5) {
					t.Errorf("one window, %s: the median share of dW with the CPU's bits is %.4f over %d texts, want at least half", name, median, bf16Texts)
				}
			}
			t.Logf("one window: the median share of each Linear's dW, and an untied head's, that keeps the CPU's bits over %d texts, in Params order: %s; the least below half on %d texts",
				bf16Texts, strings.Join(medians, ", "), low)
		})
	}
}

// median is the median of xs, the mean of the two middles of an even number,
// in a sorted copy.
func median(xs []float64) float64 {
	ys := slices.Sorted(slices.Values(xs))
	n := len(ys)
	return (ys[(n-1)/2] + ys[n/2]) / 2
}

// bf16Texts is the number of texts on which TestModelBF16 reads the bits of
// a window's gradients.
const bf16Texts = 20

// oneWindowShares returns, for each parameter of m that linear names, the
// share of its gradient's entries that the GPU's g gives with the CPU's bits,
// from one LossGrad of one window of T on each of bf16Texts random texts; and
// on how many texts the least of those shares lies below half. The CPU's
// LossGrad runs first on each, over the GPU's buffers, and g's after a
// ZeroGrad, as D9 asks.
func oneWindowShares(m *gpt.Model, g *Model, linear map[*nn.Param]string) (byParam map[int][]float64, low int) {
	c := m.Config
	byParam = map[int][]float64{}
	for k := range bf16Texts {
		ids := testutil.RandomText(tensor.NewRNG(uint64(2+k)), 2*(c.T+1), c.V)
		m.ZeroGrad()
		m.LossGrad(ids, []int{c.T})
		cpu := grads(m)
		g.ZeroGrad()
		g.LossGrad(ids, []int{c.T})
		least := 1.0
		for i, p := range m.Params() {
			if _, ok := linear[p]; ok {
				share := sameShare(p.Grad.Data, cpu[i], 1)
				byParam[i] = append(byParam[i], share)
				least = min(least, share)
			}
		}
		if least < 0.5 {
			low++
		}
	}
	return byParam, low
}
