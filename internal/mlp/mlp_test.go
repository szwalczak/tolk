package mlp

import (
	"fmt"
	"iter"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// paramNames names the parameters of a model of the shape c in the order of
// Params: C, W₁, b₁, …, W_L, b_L, W_out, b_out, with γ_l and β_l after b_l if
// c has a norm.
func paramNames(c Config) []string {
	names := []string{"C"}
	for l := 1; l <= c.Layers; l++ {
		var b strings.Builder // l in subscript digits
		for _, d := range strconv.Itoa(l) {
			b.WriteRune('₀' + d - '0')
		}
		sub := b.String()
		names = append(names, "W"+sub, "b"+sub)
		if c.Norm != "none" {
			names = append(names, "γ"+sub, "β"+sub)
		}
	}
	return append(names, "W_out", "b_out")
}

// acts are the two activations of Config, and norms its three
// normalizations.
var (
	acts  = []string{"tanh", "gelu"}
	norms = []string{"none", "layer", "batch"}
)

// withNorm returns c with the normalization norm.
func withNorm(c Config, norm string) Config {
	c.Norm = norm
	return c
}

// withResidual returns c with the residual connections of derivation 7.
func withResidual(c Config) Config {
	c.Residual = true
	return c
}

// describe names the configuration c in the logs of a test: its activation,
// its depth, its norm, and "residual" if it has skips.
func describe(c Config) string {
	s := fmt.Sprintf("%s, L = %d, norm %s", c.Act, c.Layers, c.Norm)
	if c.Residual {
		s += ", residual"
	}
	return s
}

// small returns the configuration of the gradient check (step 6 of
// tasks/04-mlp.md, and the planning simulation's): V = 7, n = 3, d = 4, H = 6,
// with one hidden layer.
func small(act string) Config {
	return Config{V: 7, Context: 3, Emb: 4, Hidden: 6, Layers: 1, Act: act, Norm: "none"}
}

// smallDeep is small with the given number of hidden layers (D12 of
// tasks/05-deep.md).
func smallDeep(act string, layers int) Config {
	c := small(act)
	c.Layers = layers
	return c
}

// mainModel returns the configuration of phase 4's main model (n = 8, d = 16,
// H = 256, one hidden layer) over v ids.
func mainModel(v int, act string) Config {
	return Config{V: v, Context: 8, Emb: 16, Hidden: 256, Layers: 1, Act: act, Norm: "none"}
}

// deepModel returns the configuration of phase 5's main deep network over v
// ids: n = 8, d = 16, H = 128, L = 8 (D13 of tasks/05-deep.md).
func deepModel(v int, act string) Config {
	return Config{V: v, Context: 8, Emb: 16, Hidden: 128, Layers: 8, Act: act, Norm: "none"}
}

// randomPositions returns b positions drawn uniformly from [lo, hi) with rng,
// with replacement, as a training batch is drawn (D7).
func randomPositions(rng *tensor.RNG, b, lo, hi int) []int {
	pos := make([]int, b)
	for k := range pos {
		pos[k] = lo + int(rng.Float64()*float64(hi-lo))
	}
	return pos
}

// randomize gives W_out numbers from N(0, 0.5²) and every bias numbers from
// N(0, 0.3²), drawn with rng in that order (W_out, b₁ … b_L, b_out), as the
// planning simulations of both phases did: at D5's initialization W_out = 0,
// so only W_out and b_out have a gradient, and a gradient check of the others
// would compare zeros. Then, with a norm, every γ_l from N(1, 0.3²) and β_l
// from N(0, 0.3²), layer by layer (D12): a γ of 1 and a β of 0 would hide a
// backward that leaves them out.
func randomize(m *Model, rng *tensor.RNG) {
	h := m.Config.Hidden
	copy(m.Out.W.W.Data, tensor.Randn(rng, h, m.Config.V).Scale(0.5).Data)
	for _, layer := range m.Hidden {
		copy(layer.B.W.Data, tensor.Randn(rng, h).Scale(0.3).Data)
	}
	copy(m.Out.B.W.Data, tensor.Randn(rng, m.Config.V).Scale(0.3).Data)
	for _, n := range m.norms {
		if ps := n.Params(); ps != nil {
			for j, g := range tensor.Randn(rng, h).Scale(0.3).Data {
				ps[0].W.Data[j] = 1 + g
			}
			copy(ps[1].W.Data, tensor.Randn(rng, h).Scale(0.3).Data)
		}
	}
}

// gradients returns a copy of the gradient of every parameter, in the order of
// Params.
func gradients(m *Model) [][]float32 {
	var g [][]float32
	for _, p := range m.Params() {
		g = append(g, slices.Clone(p.Grad.Data))
	}
	return g
}

// trainingLoss returns the mean loss of the positions pos in training mode,
// the loss whose gradient LossGrad adds: with BatchNorm, Loss evaluates
// another (D6 of tasks/05-deep.md). It moves a BatchNorm's running averages,
// as LossGrad does, which a training pass does not read.
func trainingLoss(m *Model, ids []uint16, pos []int) float64 {
	return nn.SoftmaxCrossEntropy(m.Forward(ids, pos), targets(ids, pos), nil, nil)
}

// batchNorms returns the BatchNorms of m, layer by layer; none without one.
func batchNorms(m *Model) []*nn.BatchNorm {
	var bns []*nn.BatchNorm
	for _, n := range m.norms {
		if bn, ok := n.(*nn.BatchNorm); ok {
			bns = append(bns, bn)
		}
	}
	return bns
}

// running returns a copy of the running averages of every BatchNorm of m,
// layer by layer, each one's mean and then its variance; none without one.
func running(m *Model) []float64 { return slices.Concat(m.Running()...) }

// newSmall returns a model of the shape cfg, small or smallDeep, randomized,
// with a text of 20 ids and a batch of B = 5 positions in it, all from seed.
func newSmall(seed uint64, cfg Config) (m *Model, ids []uint16, pos []int) {
	rng := tensor.NewRNG(seed)
	m = New(cfg, rng)
	randomize(m, rng)
	ids = testutil.RandomText(rng, 20, m.Config.V)
	return m, ids, randomPositions(rng, 5, m.Config.Context, len(ids))
}

// TestNumParams (derivation 1 of both phases): NumParams is
// V·d + (nd·H + H) + (L − 1)·(H² + H) + (H·V + V), plus 2H·L with a norm,
// the sum of the sizes of the parameters, whose shapes are C: V×d, W₁: nd×H,
// b₁: H, then W_l: H×H and b_l: H for l = 2 … L, each layer's γ_l and β_l: H
// with a norm, W_out: H×V and b_out: V. The counts are those of the plans:
// phase 4's main model of each corpus, n = 1 and n = MaxContext = 16, and the
// model of its step 10; phase 5's main deep network at L = 1, 2, 8 and 16
// (D13, and the depth table of its Reference values), and at L = 8 with
// LayerNorm (143,569, derivation 1) and with BatchNorm, whose running
// averages are not parameters; and the small model at L = 3, also with each
// norm. The skips of a residual network have no parameters (derivation 7).
func TestNumParams(t *testing.T) {
	deep := func(layers int) Config {
		c := deepModel(65, "tanh")
		c.Layers = layers
		return c
	}
	tests := []struct {
		cfg  Config
		want int
	}{
		{small("tanh"), 155},
		{smallDeep("gelu", 3), 239},
		{withNorm(smallDeep("gelu", 3), "layer"), 275},
		{withNorm(smallDeep("gelu", 3), "batch"), 275},
		{mainModel(65, "tanh"), 50769},
		{mainModel(87, "gelu"), 56775},
		{Config{V: 65, Context: 1, Emb: 16, Hidden: 256, Layers: 1, Act: "tanh", Norm: "none"}, 22097},
		{Config{V: 65, Context: MaxContext, Emb: 16, Hidden: 256, Layers: 1, Act: "tanh", Norm: "none"}, 83537},
		{Config{V: 65, Context: 8, Emb: 24, Hidden: 512, Layers: 1, Act: "tanh", Norm: "none"}, 133721},
		{deep(1), 25937},
		{deep(2), 42449},
		{deep(8), 141521},
		{deep(16), 273617},
		{withNorm(deep(8), "layer"), 143569},
		{withNorm(deep(8), "batch"), 143569},
		{withResidual(deep(8)), 141521},
		{withResidual(withNorm(deep(8), "layer")), 143569},
	}
	for _, tt := range tests {
		c := tt.cfg
		m := New(c, tensor.NewRNG(1))
		if got := m.NumParams(); got != tt.want {
			t.Errorf("%+v: NumParams = %d, want %d", c, got, tt.want)
		}
		shapes := [][]int{{c.V, c.Emb}}
		for l := range c.Layers {
			in := c.Hidden
			if l == 0 {
				in = c.Context * c.Emb
			}
			shapes = append(shapes, []int{in, c.Hidden}, []int{c.Hidden})
			if c.Norm != "none" {
				shapes = append(shapes, []int{c.Hidden}, []int{c.Hidden})
			}
		}
		shapes = append(shapes, []int{c.Hidden, c.V}, []int{c.V})
		params, names := m.Params(), paramNames(c)
		if len(params) != len(shapes) {
			t.Errorf("%+v: %d parameters, want %d", c, len(params), len(shapes))
			continue
		}
		var sum int
		for i, p := range params {
			if !slices.Equal(p.W.Shape, shapes[i]) {
				t.Errorf("%+v: %s has shape %v, want %v", c, names[i], p.W.Shape, shapes[i])
			}
			sum += p.W.Size()
		}
		if sum != tt.want {
			t.Errorf("%+v: the parameters hold %d numbers, want %d", c, sum, tt.want)
		}
	}
}

// TestNewInitialization (D5 of tasks/04-mlp.md, D3 of tasks/05-deep.md): C is
// the first V·d numbers of tensor.Randn from the seed, W₁ the next n·d·H
// scaled by 1/√(n·d), and W₂ … W_L the next H² each, in order, scaled by g/√H,
// bit for bit: g is the activation's gain, nn.TanhGain or nn.GELUGain, unless
// Config.Gain is above 0. A norm draws nothing, so the draws are the same
// with one, and so they are with skips, whose branches have D3's rule (D7).
// Every bias and W_out are 0, every γ_l is 1 and every β_l 0, a BatchNorm's
// running mean is 0 and its variance 1, and every Grad starts at 0. With
// L = 1 these are phase 4's draws.
func TestNewInitialization(t *testing.T) {
	withGain := func(c Config, g float64) Config {
		c.Gain = g
		return c
	}
	tests := []struct {
		cfg  Config
		gain float64 // the g of W₂ … W_L
	}{
		{small("tanh"), nn.TanhGain},
		{small("gelu"), nn.GELUGain},
		{withGain(small("tanh"), 3), 3},
		{smallDeep("tanh", 3), nn.TanhGain},
		{smallDeep("gelu", 3), nn.GELUGain},
		{withGain(smallDeep("tanh", 3), 1), 1},
		{withGain(smallDeep("gelu", 4), 0.5), 0.5},
		{withNorm(small("gelu"), "layer"), nn.GELUGain},
		{withNorm(smallDeep("tanh", 3), "layer"), nn.TanhGain},
		{withNorm(withGain(smallDeep("gelu", 4), 3), "layer"), 3},
		{withNorm(smallDeep("tanh", 3), "batch"), nn.TanhGain},
		{withResidual(smallDeep("tanh", 3)), nn.TanhGain},
		{withResidual(withNorm(withGain(smallDeep("gelu", 4), 3), "layer")), 3},
	}
	for _, tt := range tests {
		c := tt.cfg
		m := New(c, tensor.NewRNG(3))
		rng := tensor.NewRNG(3)
		nd := c.Context * c.Emb
		want := [][]float32{
			tensor.Randn(rng, c.V, c.Emb).Data,
			tensor.Randn(rng, nd, c.Hidden).Scale(float32(1 / math.Sqrt(float64(nd)))).Data,
		}
		for range c.Layers - 1 {
			want = append(want, tensor.Randn(rng, c.Hidden, c.Hidden).Scale(float32(tt.gain/math.Sqrt(float64(c.Hidden)))).Data)
		}
		got := [][]float32{m.Emb.Table.W.Data}
		for _, layer := range m.Hidden {
			got = append(got, layer.W.W.Data)
		}
		if !slices.EqualFunc(got, want, slices.Equal) {
			t.Errorf("%+v: C, W₁ … W_L are not the draws of the seed in order, scaled by 1, 1/√(nd) and %v/√H", c, tt.gain)
		}
		zeros := []*nn.Param{m.Out.W, m.Out.B}
		for l, layer := range m.Hidden {
			zeros = append(zeros, layer.B)
			if ps := m.norms[l].Params(); ps != nil {
				zeros = append(zeros, ps[1])
				if slices.ContainsFunc(ps[0].W.Data, func(g float32) bool { return g != 1 }) {
					t.Errorf("%+v: γ_%d is %v, want 1", c, l+1, ps[0].W.Data)
				}
			}
		}
		for _, p := range zeros {
			if !testutil.IsZero(p.W.Data) {
				t.Errorf("%+v: W_out, b_out, a bias b_l or β_l is %v, want 0", c, p.W.Data)
			}
		}
		for l, bn := range batchNorms(m) {
			if slices.ContainsFunc(bn.Mean, func(x float64) bool { return x != 0 }) || slices.ContainsFunc(bn.Var, func(x float64) bool { return x != 1 }) {
				t.Errorf("%+v: the running averages of layer %d are %v and %v, want 0 and 1", c, l+1, bn.Mean, bn.Var)
			}
		}
		names := paramNames(c)
		for i, p := range m.Params() {
			if !testutil.IsZero(p.Grad.Data) {
				t.Errorf("%+v: the gradient of %s starts at %v, want 0", c, names[i], p.Grad.Data)
			}
		}
	}
}

// TestInitialStd (D3 of tasks/05-deep.md): in phase 5's main deep network,
// every weight matrix below the output is 128 × 128 (nd = 8·16 = H), and its
// standard deviation is within 2% of D3's: 1/√128 for W₁, g/√128 for W₂ … W₈
// with g = 1.5925 for tanh and 1.5336 for GELU, or the Gain of the
// configuration. The sample standard deviation of 16,384 draws is within
// about 0.6% of the true one, and the two gains are 3.8% apart. The test is
// written from D3's numbers, not from the constants of nn. A residual
// network's branches have the same rule, not GPT-2's further division by
// √(L − 1) (D7).
func TestInitialStd(t *testing.T) {
	tests := []struct {
		act        string
		cfgGain, g float64
	}{{"tanh", 0, 1.5925}, {"gelu", 0, 1.5336}, {"tanh", 1, 1}, {"gelu", 3, 3}}
	for _, tt := range tests {
		for _, residual := range []bool{false, true} {
			c := deepModel(65, tt.act)
			c.Gain, c.Residual = tt.cfgGain, residual
			m := New(c, tensor.NewRNG(4))
			for l, layer := range m.Hidden {
				want := tt.g / math.Sqrt(128)
				if l == 0 {
					want = 1 / math.Sqrt(128)
				}
				var sum, sumSq float64
				for _, w := range layer.W.W.Data {
					sum, sumSq = sum+float64(w), sumSq+float64(w)*float64(w)
				}
				n := float64(layer.W.W.Size())
				std := math.Sqrt(sumSq/n - (sum/n)*(sum/n))
				if !(math.Abs(std/want-1) <= 0.02) {
					t.Errorf("%s, gain %v, residual %v: W%d has standard deviation %.5f, want %.5f within 2%%",
						tt.act, tt.cfgGain, residual, l+1, std, want)
				}
			}
		}
	}
}

// TestForwardIsDerivation1: the logits of Forward are derivation 1, computed
// here in float64 straight from the parameters, layer by layer for the whole
// batch: e is the rows of C of the ids ids[t−n : t] side by side, h₀ = e,
// Z₁ = e·W₁ + b₁, Z_l = R·Z_{l−1} + h_{l−1}·W_l + b_l and h_l = φ(N_l(Z_l)),
// with tanh or GELU's tanh form ½·a·(1 + tanh(√(2/π)·(a + 0.044715·a³))) and
// N_l the identity or γ·(a − μ)/√(σ² + ε) + β with the mean and variance of
// each row (LayerNorm, derivation 5) or of each column (BatchNorm in
// training, derivation 6); then z = h_L·W_out + b_out. They agree to the
// float32 rounding of the layers, at L = 1 and 3, with each norm, plain and
// residual: to 10⁻⁶ of |b_out| + Σ_u |h_u·W_out|, the size of a logit's terms,
// or absolutely where that is below 1 (a residual GELU network without a norm,
// whose stream grows, derivation 7, has logits of 8 and a stream of 16). The
// gradient check cannot see this: a Forward with the wrong activation, the
// wrong context, a layer left out, a norm in the wrong place or along the
// wrong axis, or a skip from the wrong tensor (h_l in place of Z_l, or
// N_l(Z_l)), has a Backward that matches it.
func TestForwardIsDerivation1(t *testing.T) {
	gelu := func(a float64) float64 {
		return 0.5 * a * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(a+0.044715*a*a*a)))
	}
	// normalize sets every xᵢ of xs to γᵢ·(xᵢ − μ)/√(σ² + ε) + βᵢ, with μ and σ²
	// the mean and variance of xs and (γᵢ, βᵢ) = affine(i).
	normalize := func(xs []float64, affine func(i int) (gamma, beta float64)) {
		n := float64(len(xs))
		var mean, variance float64
		for _, x := range xs {
			mean += x / n
		}
		for _, x := range xs {
			variance += (x - mean) * (x - mean) / n
		}
		for i, x := range xs {
			gamma, beta := affine(i)
			xs[i] = gamma*(x-mean)/math.Sqrt(variance+nn.NormEps) + beta
		}
	}
	for _, act := range []struct {
		name string
		f    func(float64) float64
	}{{"tanh", math.Tanh}, {"gelu", gelu}} {
		for _, norm := range norms {
			for _, cfg := range []Config{smallDeep(act.name, 1), smallDeep(act.name, 3), withResidual(smallDeep(act.name, 3))} {
				m, ids, pos := newSmall(3, withNorm(cfg, norm))
				c := m.Config
				w := func(p *nn.Param, i int) float64 { return float64(p.W.Data[i]) }
				z := m.Forward(ids, pos)
				h := make([][]float64, len(pos)) // h₀ = e, a row per position
				for k, t0 := range pos {
					for _, id := range ids[t0-c.Context : t0] {
						for j := range c.Emb {
							h[k] = append(h[k], w(m.Emb.Table, int(id)*c.Emb+j))
						}
					}
				}
				var stream [][]float64 // Z_l, a row per position
				for l, layer := range m.Hidden {
					a := make([][]float64, len(pos)) // Z_l, then N_l(Z_l), then h_l
					for k := range a {
						a[k] = make([]float64, c.Hidden)
						for u := range a[k] {
							a[k][u] = w(layer.B, u)
							if c.Residual && l > 0 {
								a[k][u] += stream[k][u]
							}
							for i, x := range h[k] {
								a[k][u] += x * w(layer.W, i*c.Hidden+u)
							}
						}
					}
					stream = make([][]float64, len(a))
					for k := range a {
						stream[k] = slices.Clone(a[k])
					}
					ps := m.norms[l].Params()
					switch norm {
					case "layer":
						for k := range a {
							normalize(a[k], func(u int) (float64, float64) { return w(ps[0], u), w(ps[1], u) })
						}
					case "batch":
						for u := range c.Hidden {
							col := make([]float64, len(a))
							for k := range a {
								col[k] = a[k][u]
							}
							normalize(col, func(int) (float64, float64) { return w(ps[0], u), w(ps[1], u) })
							for k := range a {
								a[k][u] = col[k]
							}
						}
					}
					for k := range a {
						for u, x := range a[k] {
							a[k][u] = act.f(x)
						}
					}
					h = a
				}
				var worst float64 // the largest difference, relative to the size of the logit's terms
				for k := range h {
					for v := range c.V {
						want, size := w(m.Out.B, v), math.Abs(w(m.Out.B, v))
						for u, x := range h[k] {
							want += x * w(m.Out.W, u*c.V+v)
							size += math.Abs(x * w(m.Out.W, u*c.V+v))
						}
						worst = max(worst, math.Abs(float64(z.At(k, v))-want)/max(1, size))
					}
				}
				t.Logf("%s: largest difference %.1e", describe(c), worst)
				if !(worst <= 1e-6) {
					t.Errorf("%s: the logits differ from derivation 1 by up to %v of the size of their terms, want ≤ 10⁻⁶", describe(c), worst)
				}
			}
		}
	}
}

// TestFirstStep (D5 of tasks/04-mlp.md, D3 of tasks/05-deep.md): at
// initialization every logit is 0, so the first loss is ln V at every depth,
// up to the float64 sum of B equal terms. dh_L = dZ·W_outᵀ = 0, and so is
// every gradient below it: only W_out and b_out get a gradient, and b_out's
// is the column sum of dZ = (P − Y)/B, 1/V minus the share of the batch whose
// target is j, up to float32 rounding. Inspect sees the same: every ∂L/∂h_l
// is 0, which is why D4 of tasks/05-deep.md reads gradients only after 100
// steps. With a norm too: its γ and β get no gradient either; and with skips,
// whose identity path starts below dh_L = 0 as well.
func TestFirstStep(t *testing.T) {
	for _, act := range acts {
		for _, cfg := range []Config{smallDeep(act, 1), smallDeep(act, 3), smallDeep(act, 8), withNorm(smallDeep(act, 3), "layer"),
			withNorm(smallDeep(act, 3), "batch"), withResidual(smallDeep(act, 8)), withResidual(withNorm(smallDeep(act, 3), "layer"))} {
			rng := tensor.NewRNG(4)
			m := New(cfg, rng)
			ids := testutil.RandomText(rng, 30, m.Config.V)
			pos := randomPositions(rng, 8, m.Config.Context, len(ids))
			if got, want := m.LossGrad(ids, pos), math.Log(float64(m.Config.V)); !(math.Abs(got-want) <= 1e-15) {
				t.Errorf("%s: first loss %v, want ln %d = %v", describe(cfg), got, m.Config.V, want)
			}
			params, names := m.Params(), paramNames(cfg)
			for i, p := range params {
				if zero, below := testutil.IsZero(p.Grad.Data), i < len(params)-2; zero != below {
					t.Errorf("%s: the gradient of %s is zero: %v, want %v", describe(cfg), names[i], zero, below)
				}
			}
			share := make([]float64, m.Config.V)
			for _, i := range pos {
				share[ids[i]] += 1 / float64(len(pos))
			}
			for j, g := range m.Out.B.Grad.Data {
				if want := 1/float64(m.Config.V) - share[j]; !(math.Abs(float64(g)-want) <= 0x1p-23) {
					t.Errorf("%s: the gradient of b_out[%d] is %v, want 1/V − %v = %v", describe(cfg), j, g, share[j], want)
				}
			}
			_, traces := m.Inspect(ids, pos)
			for l, tr := range traces {
				if !testutil.IsZero(tr.Grad.Data) {
					t.Errorf("%s: Inspect sees a nonzero ∂L/∂h_%d at step 0", describe(cfg), l+1)
				}
			}
		}
	}
}

// TestResidualOneLayer (D2 of tasks/05-deep.md): a network of one hidden layer
// has no skip, so Residual changes nothing: the same logits, loss and
// gradients as the plain network, to the bit, with each norm.
func TestResidualOneLayer(t *testing.T) {
	for _, act := range acts {
		for _, norm := range norms {
			cfg := withNorm(small(act), norm)
			plain, ids, pos := newSmall(4, cfg)
			res, _, _ := newSmall(4, withResidual(cfg))
			if !slices.Equal(plain.Forward(ids, pos).Data, res.Forward(ids, pos).Data) {
				t.Errorf("%s: the logits differ with Residual", describe(cfg))
			}
			if a, b := plain.LossGrad(ids, pos), res.LossGrad(ids, pos); a != b {
				t.Errorf("%s: loss %v, with Residual %v", describe(cfg), a, b)
			}
			if !slices.EqualFunc(gradients(plain), gradients(res), slices.Equal) {
				t.Errorf("%s: the gradients differ with Residual", describe(cfg))
			}
		}
	}
}

// TestResidualZeroBranches (derivation 7 of tasks/05-deep.md): with every
// branch at 0, W₂ … W_L and b₂ … b_L, a residual network passes Z₁ up the
// stream unchanged, so it computes the network of one layer on Z₁ whose norm
// is N_L, the one the head reads: the same logits, loss and gradients of C,
// W₁, b₁, γ, β, W_out and b_out, to the bit, at L = 3 and 8, with each norm.
// A zero adds nothing, forward or backward: every branch's dh = dZ·0 = 0, so
// dZ_l = dZ_L at every l. So the branches still learn: W_l gets
// h_{l−1}ᵀ·dZ_L, not 0, and every b_l the column sums of dZ_L, b₁'s gradient
// to the bit, while γ_l and β_l below the top get none. In a plain network
// the same zeros cut the input off: Z₂ = 0, the logits are the same for every
// position, and C and W₁ get no gradient.
func TestResidualZeroBranches(t *testing.T) {
	zero := func(m *Model) {
		for _, layer := range m.Hidden[1:] {
			clear(layer.W.W.Data)
			clear(layer.B.W.Data)
		}
	}
	for _, act := range acts {
		for _, norm := range norms {
			for _, layers := range []int{3, 8} {
				cfg := withResidual(withNorm(smallDeep(act, layers), norm))
				name := describe(cfg)
				m, ids, pos := newSmall(5, cfg)
				zero(m)
				one := New(withNorm(small(act), norm), tensor.NewRNG(0))
				top := m.norms[layers-1].Params()
				pairs := [][2]*nn.Param{{m.Emb.Table, one.Emb.Table}, {m.Hidden[0].W, one.Hidden[0].W}, {m.Hidden[0].B, one.Hidden[0].B},
					{m.Out.W, one.Out.W}, {m.Out.B, one.Out.B}}
				for i, p := range one.norms[0].Params() {
					pairs = append(pairs, [2]*nn.Param{top[i], p})
				}
				for _, pair := range pairs {
					copy(pair[1].W.Data, pair[0].W.Data)
				}

				if !slices.Equal(m.Forward(ids, pos).Data, one.Forward(ids, pos).Data) {
					t.Errorf("%s: the logits are not the one-layer network's on Z₁", name)
				}
				if a, b := m.LossGrad(ids, pos), one.LossGrad(ids, pos); a != b {
					t.Errorf("%s: loss %v, the one-layer network's %v", name, a, b)
				}
				for _, pair := range pairs {
					if !slices.Equal(pair[0].Grad.Data, pair[1].Grad.Data) {
						t.Errorf("%s: a gradient of C, W₁, b₁, γ_L, β_L, W_out or b_out is not the one-layer network's", name)
					}
				}
				for l, layer := range m.Hidden[1:] {
					if testutil.IsZero(layer.W.Grad.Data) || !slices.Equal(layer.B.Grad.Data, m.Hidden[0].B.Grad.Data) {
						t.Errorf("%s: W%d gets no gradient, or b%d not b₁'s", name, l+2, l+2)
					}
				}
				for l, n := range m.norms[:layers-1] {
					for _, p := range n.Params() {
						if !testutil.IsZero(p.Grad.Data) {
							t.Errorf("%s: γ or β of layer %d has a gradient, want none below the top", name, l+1)
						}
					}
				}

				plain, _, _ := newSmall(5, withNorm(smallDeep(act, layers), norm))
				zero(plain)
				z := plain.Forward(ids, pos)
				v := plain.Config.V
				for k := 1; k < len(pos); k++ {
					if !slices.Equal(z.Data[k*v:(k+1)*v], z.Data[:v]) {
						t.Errorf("%s, plain: the logits of position %d differ from position 0's", name, k)
					}
				}
				plain.LossGrad(ids, pos)
				if !testutil.IsZero(plain.Emb.Table.Grad.Data) || !testutil.IsZero(plain.Hidden[0].W.Grad.Data) {
					t.Errorf("%s, plain: C or W₁ gets a gradient through a zero W₂", name)
				}
			}
		}
	}
}

// TestInspect (D4 of tasks/05-deep.md): on the small model at L = 3 and 4,
// tanh and GELU, and at L = 3 with each norm, plain and residual, randomized
// so that no gradient is zero, Inspect gives the loss and the gradients of
// ZeroGrad and LossGrad, to the bit, whatever Grad held before; and L traces
// of B×H tensors, from the first layer up. Through the layers of a clone, to
// the bit: Z is the stream, Z₁ = E·W₁ + b₁ and Z_{l+1} = R·Z_l + Out_l·W_{l+1}
// + b_{l+1}, and In = N_l(Z). Out = φ(In), to the bit, and Grad, taken back
// through φ′ and summed over the rows, is the gradient of the bias below it,
//
//	Σ_r Grad_rj·φ′(In_rj) = ∂L/∂b_l,j, or ∂L/∂β_l,j with a norm
//
// (the column sums of dZ_l, derivation 2 of tasks/04-mlp.md, or of dN_l), to
// float32 rounding. Without a norm a residual network's dZ_l also holds the
// stream's dZ_{l+1}, whose column sums are ∂L/∂b_{l+1}, so there the sum is
// ∂L/∂b_l,j − ∂L/∂b_{l+1},j (∂L/∂b_L,j at the top): the skip's backward, seen
// from the traces. φ and φ′ are a new layer's of nn, which their own gradient
// checks cover; so a trace taken at the wrong place fails: the input of the
// linear layer or of the norm, the gradient after φ′, a layer off by one. The
// gradient check covers ∂L/∂b_l and ∂L/∂β_l themselves.
func TestInspect(t *testing.T) {
	for _, act := range acts {
		var cfgs []Config
		for _, norm := range norms {
			cfgs = append(cfgs, withNorm(smallDeep(act, 3), norm), withResidual(withNorm(smallDeep(act, 3), norm)))
		}
		for _, cfg := range append(cfgs, smallDeep(act, 4)) {
			layers := cfg.Layers
			name := describe(cfg)
			m, ids, pos := newSmall(5, cfg)
			byHand := clone(m)
			byHand.ZeroGrad()
			want := byHand.LossGrad(ids, pos)
			m.LossGrad(ids, testutil.Span(m.Config.Context, len(ids))) // another batch's gradient, which Inspect must clear

			loss, traces := m.Inspect(ids, pos)
			if loss != want {
				t.Errorf("%s: Inspect's loss %v, LossGrad's %v", name, loss, want)
			}
			wantGrads := gradients(byHand)
			for i, g := range gradients(m) {
				if !slices.Equal(g, wantGrads[i]) {
					t.Errorf("%s: Inspect leaves another gradient of %s than LossGrad", name, paramNames(cfg)[i])
				}
			}
			if len(traces) != layers {
				t.Fatalf("%s: %d traces, want %d", name, len(traces), layers)
			}
			b, h := len(pos), m.Config.Hidden
			below := byHand.Emb.Forward(byHand.contexts(ids, pos), m.Config.Context) // h_{l−1}, h₀ = E
			for l, tr := range traces {
				for _, x := range []*tensor.Tensor{tr.Z, tr.In, tr.Out, tr.Grad} {
					if !slices.Equal(x.Shape, []int{b, h}) {
						t.Fatalf("%s, layer %d: a trace of shape %v, want %d×%d", name, l+1, x.Shape, b, h)
					}
				}
				z := byHand.Hidden[l].Forward(below)
				if cfg.Residual && l > 0 {
					addInto(z, traces[l-1].Z)
				}
				if !slices.Equal(z.Data, tr.Z.Data) {
					t.Errorf("%s, layer %d: Z is not R·Z_{l−1} + h_{l−1}·W_l + b_l", name, l+1)
				}
				if !slices.Equal(byHand.norms[l].Forward(tr.Z, true).Data, tr.In.Data) {
					t.Errorf("%s, layer %d: In is not N_l(Z)", name, l+1)
				}
				below = tr.Out
				a, _ := newActivation(act)
				if !slices.Equal(a.Forward(tr.In).Data, tr.Out.Data) {
					t.Errorf("%s, layer %d: Out is not φ(In)", name, l+1)
				}
				dz := a.Backward(tr.Grad)
				bias := m.Hidden[l].B
				stream := cfg.Residual && cfg.Norm == "none" && l < layers-1 // dZ_l also holds dZ_{l+1}
				if ps := m.norms[l].Params(); ps != nil {
					bias = ps[1]
				}
				for j, g := range bias.Grad.Data {
					var sum, size float64 // of the terms, which may cancel in the sum
					for r := range b {
						x := float64(dz.Data[r*h+j])
						sum, size = sum+x, size+math.Abs(x)
					}
					want := float64(g)
					if stream {
						next := float64(m.Hidden[l+1].B.Grad.Data[j])
						want, size = want-next, size+math.Abs(next)
					}
					if !(math.Abs(sum-want) <= 1e-6*size) {
						t.Errorf("%s, layer %d: Σ_r Grad_r%d·φ′(In_r%d) = %v, want %v from the gradients of the biases", name, l+1, j, j, sum, want)
					}
				}
			}
		}
	}
}

// TestTraceOutlivesThePass: a pass on another batch of the same size, which
// writes into the layers' tensors of the last one, changes no number of a
// Trace, as its contract says: they are copies (D10 of tasks/08-tinystories.md).
// With every norm, and without one, where In is Z itself.
func TestTraceOutlivesThePass(t *testing.T) {
	numbers := func(tr Trace) []float32 { return slices.Concat(tr.Z.Data, tr.In.Data, tr.Out.Data, tr.Grad.Data) }
	for _, norm := range norms {
		m, ids, pos := newSmall(5, withNorm(smallDeep("tanh", 3), norm))
		_, traces := m.Inspect(ids, pos)
		var kept [][]float32
		for _, tr := range traces {
			kept = append(kept, numbers(tr))
		}
		m.LossGrad(ids, randomPositions(tensor.NewRNG(9), len(pos), m.Config.Context, len(ids)))
		for l, tr := range traces {
			if !slices.Equal(kept[l], numbers(tr)) {
				t.Errorf("norm %s, layer %d: another pass changed its Trace", norm, l+1)
			}
		}
	}
}

// gradPair returns the step and the tolerance of the gradient check of a
// model of the shape cfg: with BatchNorm, GradStepBatch and GradTolDeep at
// any depth (step 6 of tasks/05-deep.md); otherwise phase 4's GradStep32 and
// GradTol32 for one hidden layer (D8 of tasks/04-mlp.md), and GradStepDeep
// and GradTolDeep for more (D12 of tasks/05-deep.md). Skips change nothing
// (step 7, TestResidualGradCheckStep).
func gradPair(cfg Config) (step, tol float64) {
	switch {
	case cfg.Norm == "batch":
		return testutil.GradStepBatch, testutil.GradTolDeep
	case cfg.Layers == 1:
		return testutil.GradStep32, testutil.GradTol32
	}
	return testutil.GradStepDeep, testutil.GradTolDeep
}

// TestModelGradCheck (D8 of tasks/04-mlp.md, D12 of tasks/05-deep.md): every
// parameter of the small model (V = 7, n = 3, d = 4, H = 6) on a batch of
// B = 5 against the central difference of the loss in training mode
// (trainingLoss), at L = 1, 3 and 4 with each norm, and at L = 3 and 4 with
// each norm and skips (derivation 7: the backward of a skip adds the stream's
// gradient), at the step and the tolerance of gradPair. The model is
// randomized, so that no gradient is zero.
func TestModelGradCheck(t *testing.T) {
	for _, act := range acts {
		for _, norm := range norms {
			var cfgs []Config
			for _, layers := range []int{1, 3, 4} {
				cfgs = append(cfgs, withNorm(smallDeep(act, layers), norm))
				if layers > 1 {
					cfgs = append(cfgs, withResidual(withNorm(smallDeep(act, layers), norm)))
				}
			}
			for _, cfg := range cfgs {
				step, tol := gradPair(cfg)
				name := describe(cfg)
				m, ids, pos := newSmall(1, cfg)
				m.LossGrad(ids, pos)
				f := func() float64 { return trainingLoss(m, ids, pos) }
				names := paramNames(cfg)
				for i, p := range m.Params() {
					if testutil.IsZero(p.Grad.Data) {
						t.Errorf("%s: the gradient of %s is zero, so the check proves nothing", name, names[i])
					}
					err := testutil.GradCheck(f, p.W.Data, p.Grad.Data, step)
					t.Logf("%s, %s: largest error %.1e", name, names[i], err)
					if !(err <= tol) {
						t.Errorf("%s, %s: gradient check error %v, want ≤ %v", name, names[i], err, tol)
					}
				}
			}
		}
	}
}

// TestModelGradCheckCatchesBugs (done-when item 1 of tasks/05-deep.md): bugs
// in the wiring of Backward fail the check of TestModelGradCheck, on its
// model, by more than 100 times its tolerance. Phase 4's, at L = 1: the
// activation's Backward left out (dZ₁ = dh₁), and the scatter-add into C left
// out. Phase 5's, at L = 3, the smallest depth with a middle layer: the
// hidden layers' Backward in the wrong order (2, …, L upwards, then 1); the
// activation of layer 2 skipped; W₁'s Backward left out, and with it C's,
// which needs its dE. And step 5's, at L = 3 with LayerNorm, which step 6
// repeats with BatchNorm: the norm of layer 2 skipped; and the backward of
// every norm and activation swapped, the norm's first. And step 7's, at L = 3
// in a residual network: the backward of the plain network, which leaves the
// stream's gradient out (with each norm); and the stream's gradient passed
// down one layer only, into dZ_l but not on from there (without a norm and
// with LayerNorm).
//
// A bug that leaves a gradient out fails the check by the size of that
// gradient, which in a network this small varies a hundredfold from seed to
// seed at any depth: the largest |∂L/∂W₁| over seeds 1 to 8 runs from 0.04 to
// 8.7. The model of seed 1 at L = 4 is at the small end (0.05 with GELU), and
// there the last two bugs fail by errors of 0.086 (tanh) and 0.048 (GELU), 29
// and 16 times the tolerance.
//
// A wrong gain is not among the bugs: it changes the forward and the backward
// alike, which the check compares, so it is TestInitialStd's to catch.
func TestModelGradCheckCatchesBugs(t *testing.T) {
	bugs := []struct {
		name     string
		layers   int
		norms    []string
		residual bool
		backward func(m *Model, dz *tensor.Tensor)
	}{
		{"no activation backward", 1, []string{"none"}, false, func(m *Model, dz *tensor.Tensor) {
			m.Emb.Backward(m.Hidden[0].Backward(m.Out.Backward(dz)))
		}},
		{"no embedding backward", 1, []string{"none"}, false, func(m *Model, dz *tensor.Tensor) {
			m.Hidden[0].Backward(m.acts[0].Backward(m.Out.Backward(dz)))
		}},
		{"layers 2 … L upwards, then 1", 3, []string{"none"}, false, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			for l := 1; l < len(m.Hidden); l++ {
				dh = m.Hidden[l].Backward(m.acts[l].Backward(dh))
			}
			m.Emb.Backward(m.Hidden[0].Backward(m.acts[0].Backward(dh)))
		}},
		{"no activation backward in layer 2", 3, []string{"none"}, false, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			for l := len(m.Hidden) - 1; l >= 0; l-- {
				if l != 1 {
					dh = m.acts[l].Backward(dh)
				}
				dh = m.Hidden[l].Backward(dh)
			}
			m.Emb.Backward(dh)
		}},
		{"no backward of W₁, nor of C", 3, []string{"none"}, false, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			for l := len(m.Hidden) - 1; l >= 1; l-- {
				dh = m.Hidden[l].Backward(m.acts[l].Backward(dh))
			}
			m.acts[0].Backward(dh)
		}},
		{"no norm backward in layer 2", 3, []string{"layer", "batch"}, false, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			for l := len(m.Hidden) - 1; l >= 0; l-- {
				dh = m.acts[l].Backward(dh)
				if l != 1 {
					dh = m.norms[l].Backward(dh)
				}
				dh = m.Hidden[l].Backward(dh)
			}
			m.Emb.Backward(dh)
		}},
		{"norm backward before the activation's", 3, []string{"layer", "batch"}, false, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			for l := len(m.Hidden) - 1; l >= 0; l-- {
				dh = m.Hidden[l].Backward(m.acts[l].Backward(m.norms[l].Backward(dh)))
			}
			m.Emb.Backward(dh)
		}},
		{"no skip in the backward", 3, norms, true, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			for l := len(m.Hidden) - 1; l >= 0; l-- {
				dh = m.Hidden[l].Backward(m.norms[l].Backward(m.acts[l].Backward(dh)))
			}
			m.Emb.Backward(dh)
		}},
		{"the stream's gradient down one layer only", 3, []string{"none", "layer"}, true, func(m *Model, dz *tensor.Tensor) {
			dh := m.Out.Backward(dz)
			var up *tensor.Tensor
			for l := len(m.Hidden) - 1; l >= 0; l-- {
				d := m.norms[l].Backward(m.acts[l].Backward(dh))
				branch := tensor.FromSlice(slices.Clone(d.Data), d.Shape...)
				if up != nil {
					addInto(d, up)
				}
				up = branch
				dh = m.Hidden[l].Backward(d)
			}
			m.Emb.Backward(dh)
		}},
	}
	for _, act := range acts {
		for _, bug := range bugs {
			for _, norm := range bug.norms {
				cfg := withNorm(smallDeep(act, bug.layers), norm)
				cfg.Residual = bug.residual
				step, tol := gradPair(cfg)
				m, ids, pos := newSmall(1, cfg)
				z := m.Forward(ids, pos)
				dz := tensor.New(z.Shape...)
				nn.SoftmaxCrossEntropy(z, targets(ids, pos), nil, dz)
				bug.backward(m, dz)
				f := func() float64 { return trainingLoss(m, ids, pos) }
				var err float64
				for _, p := range m.Params() {
					err = max(err, testutil.GradCheck(f, p.W.Data, p.Grad.Data, step))
				}
				t.Logf("%s, %s: largest error %.3f", describe(cfg), bug.name, err)
				if !(err > 100*tol) {
					t.Errorf("%s, %s: largest error %v, want above 100 × %v", describe(cfg), bug.name, err, tol)
				}
			}
		}
	}
}

// TestBatchIsMeanOfExamples: the loss of a batch is the mean of the losses of
// its examples, and its gradient the mean of theirs, at L = 1 and 3, and at
// L = 3 with LayerNorm, which normalizes each example by its own numbers
// (derivation 5), plain and residual: a skip adds an example's own stream.
// The gradients of the examples are added up by LossGrad itself, one example
// at a time without ZeroGrad (D3), and divided by B; they agree up to float32
// rounding. Not with BatchNorm, which couples the examples of a batch through
// its statistics, and cannot train on one example (TestBadInputPanics).
func TestBatchIsMeanOfExamples(t *testing.T) {
	for _, act := range acts {
		for _, cfg := range []Config{small(act), smallDeep(act, 3), withNorm(smallDeep(act, 3), "layer"),
			withResidual(smallDeep(act, 3)), withResidual(withNorm(smallDeep(act, 3), "layer"))} {
			m, ids, pos := newSmall(2, cfg)
			batch := m.LossGrad(ids, pos)
			want := gradients(m)

			m.ZeroGrad()
			var mean float64
			for k := range pos {
				mean += m.LossGrad(ids, pos[k:k+1]) / float64(len(pos))
			}
			if !(math.Abs(batch-mean) <= 1e-14) {
				t.Errorf("%s: batch loss %v, mean of the examples' %v", describe(cfg), batch, mean)
			}
			names := paramNames(cfg)
			for i, p := range m.Params() {
				for j, g := range p.Grad.Data {
					if got := float64(g) / float64(len(pos)); !(math.Abs(got-float64(want[i][j])) <= 1e-6) {
						t.Errorf("%s: %s[%d]: the examples' gradients sum to %v·B, the batch's is %v",
							describe(cfg), names[i], j, got, want[i][j])
					}
				}
			}
		}
	}
}

// TestLossInBatches: Loss runs 9,997 positions in three batches (4,096, 4,096
// and 1,805) and gives the loss of one batch of all of them in evaluation
// mode, up to the float64 rounding of the combination: a row's logits do not
// depend on the other rows of its batch, since MatMul adds the terms of every
// product in the same order (phase 1, derivation 6), a LayerNorm normalizes
// each row by its own numbers, and a BatchNorm in evaluation by its running
// averages. Loss leaves every Grad as it is.
func TestLossInBatches(t *testing.T) {
	for _, norm := range norms {
		rng := tensor.NewRNG(5)
		m := New(withNorm(small("tanh"), norm), rng)
		randomize(m, rng)
		ids := testutil.RandomText(rng, 10000, m.Config.V)
		pos := testutil.Span(m.Config.Context, len(ids))
		m.LossGrad(ids, pos) // gradients for Loss to leave alone, and a BatchNorm's running averages moved off 0 and 1
		grads := gradients(m)
		one := nn.SoftmaxCrossEntropy(m.forward(ids, pos, false, nil), targets(ids, pos), nil, nil)
		if got := m.Loss(ids, pos); !(math.Abs(got-one) <= 1e-12) {
			t.Errorf("norm %s: Loss in batches %v, one batch %v", norm, got, one)
		}
		for i, p := range m.Params() {
			if !slices.Equal(p.Grad.Data, grads[i]) {
				t.Errorf("norm %s: Loss changed the gradient of %s", norm, paramNames(m.Config)[i])
			}
		}
	}
}

// TestLosses: the losses of 9,997 positions, which span three batches of
// lossBatch, with each norm, after a LossGrad that left gradients and moved a
// BatchNorm's running averages: one per position, finite and ≥ 0, each the
// −ln of its target's probability under Softmax (within float32's rounding
// of p), the same to the bit as the position alone, at the edges of the
// batches and between them; their mean is Loss within 10⁻¹², every Grad is
// left as it was, and no positions give none.
func TestLosses(t *testing.T) {
	for _, norm := range norms {
		rng := tensor.NewRNG(5)
		m := New(withNorm(small("tanh"), norm), rng)
		randomize(m, rng)
		ids := testutil.RandomText(rng, 10000, m.Config.V)
		pos := testutil.Span(m.Config.Context, len(ids))
		m.LossGrad(ids, pos)
		grads := gradients(m)
		losses := m.Losses(ids, pos)
		if len(losses) != len(pos) {
			t.Fatalf("norm %s: %d losses of %d positions", norm, len(losses), len(pos))
		}
		var sum float64
		for k, l := range losses {
			if !(l >= 0 && !math.IsInf(l, 1)) {
				t.Fatalf("norm %s: the loss of position %d is %v, want finite and ≥ 0", norm, pos[k], l)
			}
			sum += l
		}
		if loss := m.Loss(ids, pos); !(math.Abs(sum/float64(len(pos))-loss) <= 1e-12) {
			t.Errorf("norm %s: the mean of the losses %v, Loss %v", norm, sum/float64(len(pos)), loss)
		}
		for _, k := range []int{0, 1, lossBatch - 1, lossBatch, 5000, 2*lossBatch - 1, 2 * lossBatch, len(pos) - 1} {
			t0 := pos[k]
			if alone := m.Losses(ids, []int{t0}); len(alone) != 1 || alone[0] != losses[k] {
				t.Errorf("norm %s: position %d alone has the loss %v, among the others %v", norm, t0, alone, losses[k])
			}
			p := nn.Softmax(m.forward(ids, []int{t0}, false, nil)).Data[ids[t0]]
			if want := -math.Log(float64(p)); !(math.Abs(losses[k]-want) <= 1e-6) {
				t.Errorf("norm %s: the loss of position %d is %v, −ln p = %v", norm, t0, losses[k], want)
			}
		}
		for i, p := range m.Params() {
			if !slices.Equal(p.Grad.Data, grads[i]) {
				t.Errorf("norm %s: Losses changed the gradient of %s", norm, paramNames(m.Config)[i])
			}
		}
		if got := m.Losses(ids, nil); got == nil || len(got) != 0 {
			t.Errorf("norm %s: the losses of no positions are %v, want none", norm, got)
		}
	}
}

// TestLossesNotFinite: a logit of −Inf, as a model that diverged may give,
// gives +Inf to the positions whose target it is, and leaves the others
// finite; a logit of NaN gives NaN to every position. Neither panics.
func TestLossesNotFinite(t *testing.T) {
	m, ids, pos := newSmall(7, small("tanh"))
	j := ids[pos[0]]
	m.Out.B.W.Data[j] = float32(math.Inf(-1))
	for k, l := range m.Losses(ids, pos) {
		if target := ids[pos[k]]; target == j && !math.IsInf(l, 1) || target != j && !(l >= 0 && !math.IsInf(l, 1)) {
			t.Errorf("a logit of −Inf for id %d: position %d, whose target is %d, has the loss %v", j, pos[k], target, l)
		}
	}
	m.Out.B.W.Data[j] = float32(math.NaN())
	for k, l := range m.Losses(ids, pos) {
		if !math.IsNaN(l) {
			t.Errorf("a logit of NaN: position %d has the loss %v, want NaN", pos[k], l)
		}
	}
}

// TestContextAcrossSplits (D1): the context of a position is the n ids before
// it in the whole text, whatever split they are in. For every val position
// whose context reaches into a chunk of another split, the logits equal those
// of its context alone, a text of n ids whose next position is t = n: a copy,
// since a slice of ids could still be read past its end, up to its capacity.
// Which split a position is in is read before From(MaxContext), which drops
// the first 16 positions from every split.
func TestContextAcrossSplits(t *testing.T) {
	rng := tensor.NewRNG(6)
	m := New(small("gelu"), rng)
	randomize(m, rng)
	ids := testutil.RandomText(rng, 2000, m.Config.V)
	all := dataset.ChunkSplit(len(ids), 100, 0.2, 0.1, 1)
	split := all.From(MaxContext)
	n := m.Config.Context
	var crossing int
	for _, t0 := range split.Val.List() {
		if all.Val.Contains(t0 - n) {
			continue
		}
		crossing++
		got := tensor.CopyInto(nil, m.Forward(ids, []int{t0})) // the model's own, until its next pass
		want := m.Forward(slices.Clone(ids[t0-n:t0]), []int{n})
		if !slices.Equal(got.Data, want.Data) {
			t.Errorf("position %d: logits %v, from its context alone %v", t0, got.Data, want.Data)
		}
	}
	if crossing == 0 {
		t.Fatal("no val position has a context in another split")
	}
	t.Logf("%d of %d val positions have a context that reaches into another split", crossing, split.Val.Len())
}

// TestOverfitOneBatch is the sanity check of the whole model, which phase 7
// repeats for the GPT: trained by plain SGD at η = 0.3 on one batch of 32
// positions in a random text, the model drives its loss from ln 65 = 4.17
// under 0.05 within 500 steps. Phase 4's main model (V = 65, n = 8, d = 16,
// H = 256, tanh) does, and so does phase 5's main deep network (H = 128,
// L = 8, tanh), whose backward runs through eight layers, without a norm and
// with each, plain, and residual without a norm and with LayerNorm. The 32
// contexts are all different, so a loss near 0 is possible without a corpus.
func TestOverfitOneBatch(t *testing.T) {
	const steps, lr, goal = 500, 0.3, 0.05
	for _, cfg := range []Config{mainModel(65, "tanh"), deepModel(65, "tanh"), withNorm(deepModel(65, "tanh"), "layer"), withNorm(deepModel(65, "tanh"), "batch"),
		withResidual(deepModel(65, "tanh")), withResidual(withNorm(deepModel(65, "tanh"), "layer"))} {
		rng := tensor.NewRNG(7)
		m := New(cfg, rng)
		ids := testutil.RandomText(rng, 40, m.Config.V)
		pos := testutil.Span(m.Config.Context, len(ids))
		seen := map[string]bool{}
		for _, i := range pos {
			seen[fmt.Sprint(ids[i-m.Config.Context:i])] = true
		}
		if len(seen) != len(pos) {
			t.Fatalf("%d different contexts among %d positions", len(seen), len(pos))
		}
		var loss float64
		step := 0
		for ; step < steps; step++ {
			m.ZeroGrad()
			if loss = m.LossGrad(ids, pos); loss < goal {
				break
			}
			sgd(m, lr)
		}
		t.Logf("%s: loss %.4f at step %d", describe(cfg), loss, step)
		if !(loss < goal) {
			t.Errorf("%s: loss %v after %d steps, want below %v", describe(cfg), loss, steps, goal)
		}
	}
}

// sgd moves every parameter against its gradient, W ← W − lr·Grad: the plain
// update of TestOverfitOneBatch, written out so that the test checks the
// model's gradients alone; optim.SGD adds L2 (D7).
func sgd(m *Model, lr float32) {
	for _, p := range m.Params() {
		for i, g := range p.Grad.Data {
			p.W.Data[i] -= lr * g
		}
	}
}

// TestConfigCheck: Check names the first field that fails, as cmd/mlp's flags
// do, at each bound of its range; the configurations that it accepts, at
// the same bounds and of every activation and norm, New builds without a
// panic (TestBadInputPanics: it panics on the others).
func TestConfigCheck(t *testing.T) {
	maxGain := math.MaxFloat32
	tests := []struct {
		change func(c *Config)
		want   string // "": no error
	}{
		{func(c *Config) {}, ""},
		{func(c *Config) { c.V = 1 }, ""},
		{func(c *Config) { c.V = 0 }, "V = 0, want ≥ 1"},
		{func(c *Config) { c.V = dataset.MaxVocab }, ""},
		{func(c *Config) { c.V = dataset.MaxVocab + 1 }, "V = 65537, want at most 65536: a text holds its ids as uint16"},
		{func(c *Config) { c.Context = 1 }, ""},
		{func(c *Config) { c.Context = MaxContext }, ""},
		{func(c *Config) { c.Context = 0 }, "context = 0, want 1 to 16"},
		{func(c *Config) { c.Context = MaxContext + 1 }, "context = 17, want 1 to 16"},
		{func(c *Config) { c.Emb = 1 }, ""},
		{func(c *Config) { c.Emb = 0 }, "emb = 0, want ≥ 1"},
		{func(c *Config) { c.Hidden = 1 }, ""},
		{func(c *Config) { c.Hidden = -1 }, "hidden = -1, want ≥ 1"},
		{func(c *Config) { c.Layers = 0 }, "layers = 0, want ≥ 1"},
		{func(c *Config) { c.Act = "gelu" }, ""},
		{func(c *Config) { c.Act = "relu" }, `unknown activation "relu": want tanh or gelu`},
		{func(c *Config) { c.Norm = "layer" }, ""},
		{func(c *Config) { c.Norm = "batch" }, ""},
		{func(c *Config) { c.Norm = "" }, `unknown normalization "": want none, layer or batch`},
		{func(c *Config) { c.Layers, c.Residual, c.Gain = 3, true, 1 }, ""},
		{func(c *Config) { c.Layers, c.Gain = 2, maxGain }, ""},
		{func(c *Config) { c.Gain = -0.5 }, "gain = -0.5, want a number from 0 to 3.4028234663852886e+38"},
		{func(c *Config) { c.Gain = math.NaN() }, "gain = NaN, want"},
		{func(c *Config) { c.Gain = math.Nextafter(maxGain, math.Inf(1)) }, "gain = 3.402823466385289e+38, want"},
		{func(c *Config) { c.V, c.Emb = 0, 0 }, "V = 0, want"}, // the first that fails
	}
	for _, tt := range tests {
		c := small("tanh")
		tt.change(&c)
		err := c.Check()
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("Check(%+v) = %v, want nil", c, err)
		case tt.want == "":
			New(c, tensor.NewRNG(1))
		case err == nil || !strings.HasPrefix(err.Error(), tt.want):
			t.Errorf("Check(%+v) = %v, want an error starting %q", c, err, tt.want)
		}
	}
}

// TestBadInputPanics: a bad configuration, before New draws anything from its
// RNG; a position without a full context or without a target, no positions,
// an id outside [0, V); Backward before any Forward or of the wrong shape;
// Sample after a prompt shorter than the context or of n < 0, by its own
// check (the short prompt would panic later, on an index, anyway), and from a
// model with a logit of NaN or +Inf; and with BatchNorm, a training pass of a
// single position (D6 of tasks/05-deep.md). Every input is checked before
// anything is added, so the gradients stay 0, and the running averages as
// they were.
func TestBadInputPanics(t *testing.T) {
	good := small("tanh")
	configs := []struct {
		name   string
		change func(c *Config)
	}{
		{"V = 0", func(c *Config) { c.V = 0 }},
		{"Context = 0", func(c *Config) { c.Context = 0 }},
		{"Context above MaxContext", func(c *Config) { c.Context = MaxContext + 1 }},
		{"Emb = 0", func(c *Config) { c.Emb = 0 }},
		{"Hidden = 0", func(c *Config) { c.Hidden = 0 }},
		{"Layers = 0", func(c *Config) { c.Layers = 0 }},
		{"Act = relu", func(c *Config) { c.Act = "relu" }},
		{"no Norm", func(c *Config) { c.Norm = "" }},
		{"Norm = group", func(c *Config) { c.Norm = "group" }},
		{"Gain = -1", func(c *Config) { c.Gain = -1 }},
		{"Gain = NaN", func(c *Config) { c.Gain = math.NaN() }},
		{"Gain = +Inf", func(c *Config) { c.Gain = math.Inf(1) }},
	}
	for _, bad := range configs {
		c := good
		bad.change(&c)
		rng := tensor.NewRNG(1)
		err := c.Check()
		func() {
			defer func() {
				if r := recover(); err == nil || r != "mlp: New: "+err.Error() {
					t.Errorf("New with %s: panic %v, want mlp: New: and Check's error %v", bad.name, r, err)
				}
			}()
			New(c, rng)
		}()
		if rng.Float64() != tensor.NewRNG(1).Float64() {
			t.Errorf("New with %s drew from its RNG before it panicked", bad.name)
		}
	}

	m := New(good, tensor.NewRNG(1))
	ids := []uint16{1, 2, 3, 4, 5}
	calls := []struct {
		name string
		call func()
	}{
		{"Backward before Forward", func() { m.Backward(tensor.New(1, good.V)) }},
		{"Forward of a position before n", func() { m.Forward(ids, []int{2}) }},
		{"Forward of a position past the end", func() { m.Forward(ids, []int{6}) }},
		{"Forward of an id outside [0, V)", func() { m.Forward([]uint16{1, 7, 2, 3}, []int{3}) }},
		{"LossGrad of a position with no target", func() { m.LossGrad(ids, []int{3, 5}) }},
		{"LossGrad of a target outside [0, V)", func() { m.LossGrad([]uint16{1, 2, 3, 7}, []int{3}) }},
		{"LossGrad of no positions", func() { m.LossGrad(ids, nil) }},
		{"Loss of no positions", func() { m.Loss(ids, nil) }},
		{"Loss of a position with no target", func() { m.Loss(ids, []int{3, 5}) }},
		{"Losses of a position with no target", func() { m.Losses(ids, []int{3, 5}) }},
		{"Losses of a position before n", func() { m.Losses(ids, []int{2}) }},
		{"Backward of the wrong shape", func() { m.Forward(ids, []int{3, 4}); m.Backward(tensor.New(3, good.V)) }},
		{"Sample after an id outside [0, V)", func() { m.Sample(tensor.NewRNG(1), []uint16{1, 7, 2}, 5, nil) }},
	}
	for _, c := range calls {
		testutil.MustPanic(t, c.name, c.call)
	}
	for _, c := range []struct {
		name, want string
		call       func()
	}{
		{"Sample of a prompt shorter than the context", "mlp: Sample: ", func() { m.Sample(tensor.NewRNG(1), []uint16{1, 2}, 5, nil) }},
		{"Sample of n < 0", "mlp: Sample: ", func() { m.Sample(tensor.NewRNG(1), ids, -1, nil) }},
		{"Sample with a bad sampler, n = 0", "mlp: Sample: topk = -1,", func() {
			m.Sample(tensor.NewRNG(1), ids, 0, &nn.Sampler{Temp: 1, TopK: -1, TopP: 1})
		}},
		{"Generate of a prompt shorter than the context", "mlp: Generate: a prompt of 2 ids", func() { m.Generate(tensor.NewRNG(1), []uint16{1, 2}, nil) }},
		{"Generate with the zero sampler", "mlp: Generate: topp = 0,", func() { m.Generate(tensor.NewRNG(1), ids, &nn.Sampler{}) }},
	} {
		testutil.MustPanicWith(t, c.name, c.want, c.call)
	}
	for i, p := range m.Params() {
		if !testutil.IsZero(p.Grad.Data) {
			t.Errorf("a call that panicked added %v into the gradient of %s", p.Grad.Data, paramNames(good)[i])
		}
	}
	for _, x := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
		diverged := New(good, tensor.NewRNG(1))
		diverged.Out.B.W.Data[2] = x
		testutil.MustPanic(t, fmt.Sprintf("Sample from a model with a logit of %v", x),
			func() { diverged.Sample(tensor.NewRNG(1), ids, 5, nil) })
	}

	bn := New(withNorm(good, "batch"), tensor.NewRNG(1))
	start := running(bn)
	testutil.MustPanic(t, "LossGrad of one position with BatchNorm", func() { bn.LossGrad(ids, []int{3}) })
	testutil.MustPanic(t, "Forward of one position with BatchNorm", func() { bn.Forward(ids, []int{3}) })
	if !slices.Equal(running(bn), start) || slices.ContainsFunc(bn.Params(), func(p *nn.Param) bool { return !testutil.IsZero(p.Grad.Data) }) {
		t.Error("training on one position with BatchNorm moved the running averages or a gradient before it panicked")
	}
}

// TestRunning (D12 of tasks/08-tinystories.md): with BatchNorm at L = 3 the
// running averages are 6 slices of H, each layer's mean and then its variance,
// and the model's own: Loss reads what is written into them. Without BatchNorm
// there are none.
func TestRunning(t *testing.T) {
	for _, norm := range []string{"none", "layer"} {
		if r := New(withNorm(smallDeep("tanh", 3), norm), tensor.NewRNG(1)).Running(); r != nil {
			t.Errorf("norm %s: Running = %v, want nil", norm, r)
		}
	}
	m, ids, pos := newSmall(6, withNorm(smallDeep("tanh", 3), "batch"))
	m.LossGrad(ids, pos)
	r := m.Running()
	if len(r) != 6 {
		t.Fatalf("%d running averages, want 6", len(r))
	}
	for l, bn := range batchNorms(m) {
		if &r[2*l][0] != &bn.Mean[0] || &r[2*l+1][0] != &bn.Var[0] || len(r[2*l]) != 6 || len(r[2*l+1]) != 6 {
			t.Errorf("layer %d: Running gives %v and %v, want its BatchNorm's own mean %v and variance %v", l+1, r[2*l], r[2*l+1], bn.Mean, bn.Var)
		}
	}
	before := m.Loss(ids, pos)
	r[5][0] *= 4
	if m.Loss(ids, pos) == before {
		t.Error("Loss does not read a variance written into Running")
	}
}

// TestNormModes (D6 of tasks/05-deep.md): the model decides the mode of its
// norms. With BatchNorm at L = 3, LossGrad, Forward and Inspect train, and
// move the running averages; Loss, Losses and Sample evaluate, and leave them
// as they are, to the bit. Sample runs one position at a time, which a training pass
// would refuse (TestBadInputPanics).
func TestNormModes(t *testing.T) {
	m, ids, pos := newSmall(6, withNorm(smallDeep("tanh", 3), "batch"))
	for _, c := range []struct {
		name   string
		trains bool
		call   func()
	}{
		{"LossGrad", true, func() { m.LossGrad(ids, pos) }},
		{"Forward", true, func() { m.Forward(ids, pos) }},
		{"Inspect", true, func() { m.Inspect(ids, pos) }},
		{"Loss", false, func() { m.Loss(ids, pos) }},
		{"Losses", false, func() { m.Losses(ids, pos) }},
		{"Sample", false, func() { m.Sample(tensor.NewRNG(1), ids, 3, nil) }},
	} {
		before := running(m)
		c.call()
		if moved := !slices.Equal(running(m), before); moved != c.trains {
			t.Errorf("%s moves the running averages: %v, want %v", c.name, moved, c.trains)
		}
	}
}

// TestSampleFollowsTheContext: two models built by hand, whose next id is
// certain, show which ids of the context Sample reads. With V = 3, n = 2 and
// d = H = 3, C is the identity, so E is the one-hot vectors of the two ids
// side by side; W₁ = 10 from block q of E into unit j of the id j, so h_j =
// tanh(10) ≈ 1 if x_{t−n+q} = j and 0 otherwise; and W₂ = 50 from unit j to
// the id f(j), so f(j) has the logit 50, every other id 0, and a
// probability below e⁻⁵⁰. "Last + 1" reads the last id (q = 1, f(j) =
// j + 1 mod 3); "two back" reads the first id of the context (q = 0, f(j) =
// j). A prompt longer than the context gives the same sample, and so does
// every seed.
func TestSampleFollowsTheContext(t *testing.T) {
	tests := []struct {
		name   string
		block  int // the q whose id the hidden layer reads
		shift  int // f(j) = j + shift mod 3
		prompt []uint16
		want   []uint16
	}{
		{"last + 1", 1, 1, []uint16{0, 2}, []uint16{0, 1, 2, 0, 1, 2, 0}},
		{"last + 1, a longer prompt", 1, 1, []uint16{1, 1, 1, 0, 2}, []uint16{0, 1, 2, 0, 1, 2, 0}},
		{"two back", 0, 0, []uint16{0, 2}, []uint16{0, 2, 0, 2, 0, 2, 0}},
		{"two back, a longer prompt", 0, 0, []uint16{2, 2, 1, 0}, []uint16{1, 0, 1, 0, 1, 0, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := New(Config{V: 3, Context: 2, Emb: 3, Hidden: 3, Layers: 1, Act: "tanh", Norm: "none"}, tensor.NewRNG(1))
			clear(m.Emb.Table.W.Data)
			clear(m.Hidden[0].W.W.Data)
			for j := range 3 {
				m.Emb.Table.W.Data[j*3+j] = 1
				m.Hidden[0].W.W.Data[(tt.block*3+j)*3+j] = 10
				m.Out.W.W.Data[j*3+(j+tt.shift)%3] = 50
			}
			for seed := range uint64(5) {
				if got := m.Sample(tensor.NewRNG(seed), tt.prompt, len(tt.want), nil); !slices.Equal(got, tt.want) {
					t.Errorf("seed %d: Sample = %v, want %v", seed, got, tt.want)
				}
			}
		})
	}
}

// TestSampleDraws: at D5's initialization W₂ = 0 and b₂ = 0, so every logit
// is 0 and every probability 1/V, and the k-th id drawn is ⌊u_k·V⌋ for the
// k-th u of the RNG (up to the rounding of 1/V to float32, which moves a
// boundary by about 10⁻⁸). Sample draws one u per id and no more, in order:
// the same seed gives the same sample, the RNG then continues where the n
// draws left it, and n = 0 draws nothing.
func TestSampleDraws(t *testing.T) {
	cfg := small("gelu")
	m := New(cfg, tensor.NewRNG(1))
	prompt := testutil.RandomText(tensor.NewRNG(2), cfg.Context, cfg.V)
	for _, n := range []int{0, 1, 1000} {
		rng, us := tensor.NewRNG(3), tensor.NewRNG(3)
		got := m.Sample(rng, prompt, n, nil)
		want := make([]uint16, n)
		for k := range want {
			want[k] = uint16(us.Float64() * float64(cfg.V))
		}
		if !slices.Equal(got, want) {
			t.Errorf("n = %d: Sample = %v, want ⌊u·V⌋ = %v", n, got, want)
		}
		if rng.Float64() != us.Float64() {
			t.Errorf("n = %d: the RNG has not moved by exactly n draws", n)
		}
	}
}

// sampleByHand is Sample from its definition (D9): each id drawn by s from the
// logits of the Context ids before it, through forward in evaluation mode, and
// for a nil s by nn.Draw of nn.Softmax, the draw of phase 4.
func sampleByHand(m *Model, rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) []uint16 {
	text := slices.Clone(prompt)
	for range n {
		z := m.forward(text, []int{len(text)}, false, nil)
		var id int
		if s == nil {
			id = nn.Draw(nn.Softmax(z).Data, rng.Float64())
		} else {
			id = s.Draw(z.Data, rng.Float64())
		}
		text = append(text, uint16(id))
	}
	return text[len(prompt):]
}

// settings returns new samplers of every kind (D2 of tasks/09-inference.md),
// for the V = 7 of small: plain, a temperature, each filter alone, their
// composition, and greedy. Each call gives samplers of their own.
func settings() []*nn.Sampler {
	return []*nn.Sampler{
		nil, {Temp: 0.7, TopP: 1}, {Temp: 1, TopK: 3, TopP: 1}, {Temp: 1, TopP: 0.6},
		{Temp: 1.3, TopK: 4, TopP: 0.9}, {TopP: 1},
	}
}

// TestSampleByHand: at every kind of setting, Sample is its definition, from
// a prompt of Context ids and from a longer one, without a norm and with each
// norm; a nil sampler draws phase 4's ids. Each setting draws one number per
// id, greedy too, so the generator stands where the definition's does.
func TestSampleByHand(t *testing.T) {
	for _, cfg := range []Config{small("gelu"), withNorm(smallDeep("tanh", 2), "layer"), withNorm(smallDeep("gelu", 2), "batch")} {
		m, ids, _ := newSmall(4, cfg)
		ref := settings()
		for k, s := range settings() {
			for _, l := range []int{cfg.Context, len(ids)} {
				rng, byHand := tensor.NewRNG(3), tensor.NewRNG(3)
				got := m.Sample(rng, ids[:l], 30, s)
				want := sampleByHand(m, byHand, ids[:l], 30, ref[k])
				if !slices.Equal(got, want) {
					t.Errorf("%s, %v, a prompt of %d: %v, by hand %v", describe(cfg), s, l, got, want)
				}
				if rng.Float64() != byHand.Float64() {
					t.Errorf("%s, %v, a prompt of %d: the generator is not where the definition's is", describe(cfg), s, l)
				}
			}
		}
	}
}

// TestGenerate: the first n ids of Generate are Sample's at every setting. A
// caller that stops after k ids leaves the generator k draws on; the prompt was
// copied when Generate was called; a second range starts again after the
// prompt, drawing from the generator where the first left it; and the sampler
// allocates nothing at an id, nil included: an id allocates what a pass of its
// context does, the closures of the layers' parallel loops, each the least of
// three measurements (testutil.LeastAllocated).
func TestGenerate(t *testing.T) {
	m, ids, _ := newSmall(4, small("gelu"))
	for _, s := range settings() {
		want := m.Sample(tensor.NewRNG(3), ids, 50, s)
		if got := nn.Take(m.Generate(tensor.NewRNG(3), ids, s), 50); !slices.Equal(got, want) {
			t.Errorf("%v: Generate %v, Sample %v", s, got, want)
		}
	}

	const k = 4
	prompt := slices.Clone(ids[:5])
	rng := tensor.NewRNG(5)
	gen := m.Generate(rng, prompt, nil)
	prompt[4] = (prompt[4] + 1) % uint16(m.Config.V)
	var got []uint16
	for id := range gen {
		if got = append(got, id); len(got) == k {
			break
		}
	}
	if want := m.Sample(tensor.NewRNG(5), ids[:5], k, nil); !slices.Equal(got, want) {
		t.Errorf("the first %d ids: %v, want Sample's %v of the prompt as it was", k, got, want)
	}
	if a, b := rng.Float64(), testutil.RNGAfter(5, k).Float64(); a != b {
		t.Errorf("after a break at %d ids the generator gives %v, want %v", k, a, b)
	}
	again := nn.Take(gen, k) // the generator k + 1 draws on: k, and the one just read
	if want := m.Sample(testutil.RNGAfter(5, k+1), ids[:5], k, nil); !slices.Equal(again, want) {
		t.Errorf("a second range: %v, want %v", again, want)
	}

	context := ids[len(ids)-m.Config.Context:]
	pass, _ := testutil.LeastAllocated(3, 20, func() { m.forward(context, []int{len(context)}, false, nil) })
	for _, s := range settings() {
		next, stop := iter.Pull(m.Generate(tensor.NewRNG(6), ids, s))
		next() // the first id grows the buffers
		if allocs, _ := testutil.LeastAllocated(3, 20, func() { next() }); allocs > pass {
			t.Errorf("%v: an id allocates %.1f times, a pass of its context %.1f", s, allocs, pass)
		}
		stop()
	}
}

// targets returns ids[t] for every t of pos, a new slice: Model.targets
// without a model's buffer.
func targets(ids []uint16, pos []int) []int { return new(Model).targets(ids, pos) }
