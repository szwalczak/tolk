package gpt

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// small is the model of the gradient checks at L blocks (derivation 11).
func small(l int) Config { return Config{V: 7, T: 5, D: 12, Heads: 3, L: l} }

// untied returns c with a head of its own (D5).
func untied(c Config) Config {
	c.Untied = true
	return c
}

// rms returns c with an RMSNorm in the place of every LayerNorm (D4 of
// tasks/11-modern.md).
func rms(c Config) Config {
	c.Norm = "rms"
	return c
}

// swiglu returns c with SwiGLU's MLP in the place of GELU's (D5 of
// tasks/11-modern.md).
func swiglu(c Config) Config {
	c.Act = "swiglu"
	return c
}

// rope returns c with rotary positions in the place of the learned table (D6
// of tasks/11-modern.md).
func rope(c Config) Config {
	c.Pos = "rope"
	return c
}

// grouped returns c with g heads of keys and values (derivation 8 of
// tasks/11-modern.md).
func grouped(c Config, g int) Config {
	c.KVHeads = g
	return c
}

// bf16 returns c with every product's operands in bf16 (D12 of
// tasks/11-modern.md).
func bf16(c Config) Config {
	c.BF16 = true
	return c
}

// options names the options of phase 11 that c takes, for a test's message.
func options(c Config) string {
	return fmt.Sprintf("norm %q, act %q, pos %q, kv heads %d, bf16 %t", c.Norm, c.Act, c.Pos, c.KVHeads, c.BF16)
}

// mainModel is the model of D12 at a vocabulary of v.
func mainModel(v int) Config { return Config{V: v, T: 64, D: 128, Heads: 4, L: 4} }

// batch returns a random text for c and the ends of b windows spread over it.
func batch(seed uint64, c Config, b int) (ids []uint16, ends []int) {
	ids = testutil.RandomText(tensor.NewRNG(seed), (b+1)*c.T+1, c.V)
	for k := range b {
		ends = append(ends, (k+1)*c.T+k)
	}
	return ids, ends
}

// lossOf is LossGrad's loss without its gradient, for a gradient check, which
// must not add to the Grad it reads.
func lossOf(m *Model, ids []uint16, ends []int) float64 {
	x, y := m.cut(ids, ends)
	return nn.SoftmaxCrossEntropy(m.forward(x, m.Config.T, m.drop, nil), y, nil, nil)
}

// grads returns a copy of the gradient of every parameter.
func grads(m *Model) [][]float32 {
	var gs [][]float32
	for _, p := range m.Params() {
		gs = append(gs, slices.Clone(p.Grad.Data))
	}
	return gs
}

func TestConfigCheck(t *testing.T) {
	good := small(2)
	with := func(change func(*Config)) Config {
		c := good
		change(&c)
		return c
	}
	for _, tt := range []struct {
		name string
		c    Config
		want string // "" for a good configuration
	}{
		{"the smallest", Config{V: 1, T: 1, D: 1, Heads: 1, L: 1}, ""},
		{"the smallest with RMSNorm", Config{V: 1, T: 1, D: 1, Heads: 1, L: 1, Norm: "rms"}, ""},
		{"the main model", mainModel(65), ""},
		{"untied", untied(good), ""},
		{"RMSNorm", rms(good), ""},
		{"the smallest with SwiGLU", Config{V: 1, T: 1, D: 1, Heads: 1, L: 1, Act: "swiglu"}, ""},
		{"SwiGLU", swiglu(good), ""},
		{"SwiGLU and RMSNorm", rms(swiglu(good)), ""},
		{"RoPE", rope(good), ""},
		{"RoPE on heads of one pair", Config{V: 1, T: 1, D: 2, Heads: 1, L: 1, Pos: "rope"}, ""},
		{"all three", rms(swiglu(rope(good))), ""},
		{"one head of keys and values", grouped(good, 1), ""},
		{"two groups of three heads", with(func(c *Config) { c.Heads, c.KVHeads = 6, 2 }), ""},
		{"three groups of two heads, with RoPE", with(func(c *Config) { c.Heads, c.KVHeads, c.Pos = 6, 3, "rope" }), ""},
		{"the smallest with one head of keys and values", Config{V: 1, T: 1, D: 2, Heads: 2, L: 1, KVHeads: 1}, ""},
		{"dropout", dropped(good), ""},
		{"the largest dropout", with(func(c *Config) { c.Dropout = math.Nextafter32(1, 0) }), ""},
		{"a head per column", with(func(c *Config) { c.Heads = 12 }), ""},
		{"a std", with(func(c *Config) { c.Std = 0.3 }), ""},
		{"the largest std", with(func(c *Config) { c.Std = math.MaxFloat32 }), ""},
		{"the largest vocabulary", with(func(c *Config) { c.V = dataset.MaxVocab }), ""},
		{"no vocabulary", with(func(c *Config) { c.V = 0 }), "V = 0, want ≥ 1"},
		{"a vocabulary past uint16", with(func(c *Config) { c.V = dataset.MaxVocab + 1 }),
			"V = 65537, want at most 65536: a text holds its ids as uint16"},
		{"no context", with(func(c *Config) { c.T = 0 }), "context = 0, want ≥ 1"},
		{"a negative context", with(func(c *Config) { c.T = -1 }), "context = -1, want ≥ 1"},
		{"no embedding", with(func(c *Config) { c.D = 0 }), "emb = 0, want ≥ 1"},
		{"no heads", with(func(c *Config) { c.Heads = 0 }), "heads = 0, want a divisor of emb = 12"},
		{"negative heads", with(func(c *Config) { c.Heads = -3 }), "heads = -3, want a divisor of emb = 12"},
		{"heads not dividing d", with(func(c *Config) { c.Heads = 5 }), "heads = 5, want a divisor of emb = 12"},
		{"more heads than d", with(func(c *Config) { c.Heads = 24 }), "heads = 24, want a divisor of emb = 12"},
		{"no layers", with(func(c *Config) { c.L = 0 }), "layers = 0, want ≥ 1"},
		{"a negative dropout", with(func(c *Config) { c.Dropout = -0.1 }), "dropout = -0.1, want 0 ≤ p < 1"},
		{"a dropout of 1", with(func(c *Config) { c.Dropout = 1 }), "dropout = 1, want 0 ≤ p < 1"},
		{"a NaN dropout", with(func(c *Config) { c.Dropout = float32(math.NaN()) }), "dropout = NaN, want 0 ≤ p < 1"},
		{"a negative std", with(func(c *Config) { c.Std = -0.1 }), "std = -0.1, want a finite number ≥ 0"},
		{"a NaN std", with(func(c *Config) { c.Std = float32(math.NaN()) }), "std = NaN, want a finite number ≥ 0"},
		{"an infinite std", with(func(c *Config) { c.Std = float32(math.Inf(1)) }), "std = +Inf, want a finite number ≥ 0"},
		{"an MLP's norm", with(func(c *Config) { c.Norm = "layer" }), `norm = "layer", want "" (GPT-2's LayerNorm) or rms (RMSNorm)`},
		{"another spelling of RMSNorm", with(func(c *Config) { c.Norm = "RMS" }), `norm = "RMS", want "" (GPT-2's LayerNorm) or rms (RMSNorm)`},
		{"an MLP's activation", with(func(c *Config) { c.Act = "gelu" }), `act = "gelu", want "" (GPT-2's GELU) or swiglu (SwiGLU)`},
		{"tanh", with(func(c *Config) { c.Act = "tanh" }), `act = "tanh", want "" (GPT-2's GELU) or swiglu (SwiGLU)`},
		{"another spelling of SwiGLU", with(func(c *Config) { c.Act = "SwiGLU" }), `act = "SwiGLU", want "" (GPT-2's GELU) or swiglu (SwiGLU)`},
		{"a name of the table", with(func(c *Config) { c.Pos = "learned" }), `pos = "learned", want "" (GPT-2's learned table) or rope (rotary positions)`},
		{"another spelling of RoPE", with(func(c *Config) { c.Pos = "RoPE" }), `pos = "RoPE", want "" (GPT-2's learned table) or rope (rotary positions)`},
		{"RoPE on the smallest", Config{V: 1, T: 1, D: 1, Heads: 1, L: 1, Pos: "rope"},
			"pos = rope with d_h = emb/heads = 1/1 = 1, want an even d_h: RoPE turns pairs of a head's numbers"},
		{"RoPE on heads of 3", with(func(c *Config) { c.Heads, c.Pos = 4, "rope" }),
			"pos = rope with d_h = emb/heads = 12/4 = 3, want an even d_h: RoPE turns pairs of a head's numbers"},
		{"RoPE on a head per column", with(func(c *Config) { c.Heads, c.Pos = 12, "rope" }),
			"pos = rope with d_h = emb/heads = 12/12 = 1, want an even d_h: RoPE turns pairs of a head's numbers"},
		{"kv-heads = heads", grouped(good, 3), "kv-heads = 3 = heads: GPT-2's layout, a head of keys and values for each head, is kv-heads = 0"},
		{"negative kv-heads", grouped(good, -1), "kv-heads = -1, want 0 (GPT-2's) or a divisor of heads = 3 below it"},
		{"kv-heads not dividing heads", with(func(c *Config) { c.Heads, c.KVHeads = 6, 4 }), "kv-heads = 4, want 0 (GPT-2's) or a divisor of heads = 6 below it"},
		{"more kv-heads than heads", grouped(good, 6), "kv-heads = 6, want 0 (GPT-2's) or a divisor of heads = 3 below it"},
		{"kv-heads on bad heads", with(func(c *Config) { c.Heads, c.KVHeads = 5, 5 }), "heads = 5, want a divisor of emb = 12"},
		{"LoRA of rank 1", lora(good, 1), ""},
		{"LoRA of rank d", lora(good, 12), ""},
		{"LoRA with every option", lora(untied(rms(swiglu(rope(grouped(dropped(good), 1))))), 4), ""},
		{"LoRA of a negative rank", lora(good, -1), "lora = -1, want 0 (none) or a rank from 1 to emb = 12"},
		{"LoRA past d", lora(good, 13), "lora = 13, want 0 (none) or a rank from 1 to emb = 12"},
		{"LoRA with bf16", lora(bf16(good), 2), "lora = 2 with bf16 products: LoRA's products do not round their operands"},
	} {
		err := tt.c.Check()
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.want == "": // what Check accepts, New builds, and it runs
			ids, ends := batch(1, tt.c, 1)
			New(tt.c, tensor.NewRNG(1)).LossGrad(ids, ends)
		case err == nil || err.Error() != tt.want:
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
		}
	}
}

// TestNewPanics: New and NewBlock refuse what Check refuses, with its message,
// and before they draw anything.
func TestNewPanics(t *testing.T) {
	bad := Config{V: 7, T: 5, D: 12, Heads: 5, L: 1}
	for _, tt := range []struct {
		prefix string
		build  func(*tensor.RNG)
	}{
		{"gpt: New: ", func(rng *tensor.RNG) { New(bad, rng) }},
		{"gpt: NewBlock: ", func(rng *tensor.RNG) { NewBlock(bad, rng) }},
	} {
		rng := tensor.NewRNG(1)
		func() {
			defer func() {
				if r := recover(); r != tt.prefix+bad.Check().Error() {
					t.Errorf("panic %v, want %q", r, tt.prefix+bad.Check().Error())
				}
			}()
			tt.build(rng)
		}()
		if got, want := rng.Float64(), tensor.NewRNG(1).Float64(); got != want {
			t.Errorf("%sa draw %v after the panic, want the seed's first %v", tt.prefix, got, want)
		}
	}
}

// TestNumParams: N of derivation 1, the numbers of D12 among them, is what Params
// holds, a block has 12d² + 13d, and the number of heads does not enter. With
// RMSNorm each of the 2L + 1 norms has d numbers fewer, with SwiGLU each MLP
// has 3dh + 2h + d in the place of 8d² + 5d, and with RoPE the model has no
// table P of T·d: derivation 4 of tasks/11-modern.md, whose table has S and
// the wider M of phase 8 with each option and with all three.
func TestNumParams(t *testing.T) {
	for _, tt := range []struct {
		c    Config
		want int
	}{
		{mainModel(65), 809_856},
		{mainModel(1024), 932_608},
		{mainModel(2048), 1_063_680},
		{untied(mainModel(65)), 809_856 + 65*128},
		{untied(mainModel(1024)), 932_608 + 131_072},
		{Config{V: 65, T: 64, D: 64, Heads: 4, L: 4}, 208_320},
		{Config{V: 65, T: 64, D: 128, Heads: 1, L: 4}, 809_856},
		{Config{V: 65, T: 64, D: 128, Heads: 8, L: 4}, 809_856},
		{small(1), (7+5)*12 + 2*12 + 12*144 + 13*12},
		{rms(mainModel(65)), 809_856 - 9*128},
		{rms(small(1)), (7+5)*12 + 2*12 + 12*144 + 13*12 - 3*12},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}, 1_350_400},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Norm: "rms"}, 1_349_248},
		{Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}, 4_273_664},
		{Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4, Norm: "rms"}, 4_271_360},
		{swiglu(small(1)), (7+5)*12 + 2*12 + 4*144 + 4*12 + 3*12*32 + 2*32 + 12 + 4*12},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Act: "swiglu"}, 1_342_848},
		{Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4, Act: "swiglu"}, 4_291_456},
		{untied(rms(swiglu(small(2)))), (7+5)*12 + 12 + 2*(4*144+4*12+3*12*32+2*32+12+2*12) + 7*12},
		{rope(small(1)), 7*12 + 2*12 + 12*144 + 13*12},
		{untied(rope(mainModel(65))), 809_856 - 64*128 + 65*128},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Pos: "rope"}, 1_317_632},
		{Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4, Pos: "rope"}, 4_208_128},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Norm: "rms", Act: "swiglu", Pos: "rope"}, 1_308_928},
		{Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4, Norm: "rms", Act: "swiglu", Pos: "rope"}, 4_223_616},
		// G heads of keys and values save Proj's 2·(d + 1)·(d − G·d_h) a block
		// (derivation 8 of tasks/11-modern.md): at S, d_h = 32, 2·129·96 = 24,768
		// at G = 1 and 2·129·64 = 16,512 at G = 2; at M, d_h = 32,
		// 2·257·224 = 115,136 at G = 1.
		{grouped(small(1), 1), (7+5)*12 + 2*12 + 12*144 + 13*12 - 2*13*8},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, KVHeads: 1}, 1_350_400 - 4*24_768},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, KVHeads: 2}, 1_350_400 - 4*16_512},
		{Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4, KVHeads: 1}, 4_273_664 - 4*115_136},
		{Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, KVHeads: 1, Norm: "rms", Act: "swiglu", Pos: "rope"}, 1_308_928 - 4*24_768},
	} {
		m := New(tt.c, tensor.NewRNG(1))
		if got := m.NumParams(); got != tt.want {
			t.Errorf("%+v: NumParams = %d, want %d", tt.c, got, tt.want)
		}
		var sum int
		for _, p := range m.Params() {
			sum += p.W.Size()
		}
		if sum != tt.want {
			t.Errorf("%+v: Params hold %d numbers, want %d", tt.c, sum, tt.want)
		}
	}
	var block int
	for _, p := range NewBlock(mainModel(65), tensor.NewRNG(1)).Params() {
		block += p.W.Size()
	}
	if block != 198_272 {
		t.Errorf("a block of d = 128 holds %d numbers, want 198,272", block)
	}
	block = 0
	for _, p := range NewBlock(rms(mainModel(65)), tensor.NewRNG(1)).Params() {
		block += p.W.Size()
	}
	if block != 198_272-2*128 {
		t.Errorf("a block of d = 128 with RMSNorm holds %d numbers, want 198,016", block)
	}
}

// TestHidden is derivation 2's table: with SwiGLU, h = Hidden() is the
// multiple of 16 nearest 8d/3, and a block's MLP, Fc₁ and Fc₂ with their
// biases, holds 3dh + 2h + d numbers against GELU's 8d² + 5d on 4d units. A
// half rounds up, and below d = 3, where round(d/6) is 0, h is 16.
func TestHidden(t *testing.T) {
	mlp := func(c Config) int {
		b := NewBlock(c, tensor.NewRNG(1))
		var n int
		for _, p := range slices.Concat(b.Fc1.Params(), b.Fc2.Params()) {
			n += p.W.Size()
		}
		return n
	}
	for _, tt := range []struct{ d, h, gelu, swiglu int }{
		{64, 176, 33_088, 34_208},
		{128, 336, 131_712, 129_824},
		{192, 512, 295_872, 296_128},
		{256, 688, 525_568, 530_016},
	} {
		c := Config{V: 7, T: 5, D: tt.d, Heads: 1, L: 1}
		if h, n := c.Hidden(), mlp(c); h != 4*tt.d || n != tt.gelu {
			t.Errorf("GELU at d = %d: h = %d and %d numbers, want %d and %d", tt.d, h, n, 4*tt.d, tt.gelu)
		}
		c.Act = "swiglu"
		if h, n := c.Hidden(), mlp(c); h != tt.h || n != tt.swiglu {
			t.Errorf("SwiGLU at d = %d: h = %d and %d numbers, want %d and %d", tt.d, h, n, tt.h, tt.swiglu)
		}
		t.Logf("d = %d: h = %d, 8d/3 = %.1f; the MLP %+.1f%% of GELU's", tt.d, tt.h, 8*float64(tt.d)/3, 100*(float64(tt.swiglu)/float64(tt.gelu)-1))
	}
	for d, h := range map[int]int{1: 16, 2: 16, 3: 16, 8: 16, 9: 32, 12: 32, 15: 48, 16: 48} {
		if got := swiglu(Config{D: d}).Hidden(); got != h {
			t.Errorf("SwiGLU at d = %d: h = %d, want %d", d, got, h)
		}
	}
}

// TestParams: the order of derivation 1, the tied table once and an untied head
// last, P but with RoPE, and LN_f's gain and bias, or with RMSNorm its gain
// alone. Each is the layer's own, so that an update reaches the model.
func TestParams(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), rms(small(2)), rms(untied(small(2))), swiglu(small(2)),
		rope(small(2)), untied(rms(swiglu(rope(small(2)))))} {
		m := New(c, tensor.NewRNG(1))
		want := []*nn.Param{m.Tok.Table}
		if c.Pos == "" {
			want = append(want, m.Pos.Table)
		} else if m.Pos != nil {
			t.Errorf("%+v: a table of positions", c)
		}
		for _, b := range m.Blocks {
			want = append(want, b.Params()...)
		}
		if c.Norm == "rms" {
			want = append(want, m.Norm.(*nn.RMSNorm).Gain)
		} else {
			want = append(want, m.Norm.(*nn.LayerNorm).Gain, m.Norm.(*nn.LayerNorm).Bias)
		}
		if c.Untied {
			want = append(want, m.Head)
		}
		if !slices.Equal(m.Params(), want) {
			t.Errorf("%+v: Params are not C, P but with RoPE, the blocks, LN_f and an untied head", c)
		}
		if got := (m.Head == m.Tok.Table); got == c.Untied {
			t.Errorf("%+v: the head is the embedding table: %v", c, got)
		}
		seen := map[*nn.Param]bool{}
		for _, p := range m.Params() {
			if seen[p] {
				t.Errorf("%+v: a parameter of shape %v is listed twice", c, p.W.Shape)
			}
			seen[p] = true
		}
	}
}

// TestNewDraws: D6, to the bit. C, P, each block and an untied head are the
// draws of the seed in that order, the tables at their std, Proj and Fc₁ at σ,
// Out and Fc₂ at the branch std; every bias is 0 and every gain 1. With
// RMSNorm every norm is one, and the draws are the same, since a norm draws
// nothing: a seed gives the model with either norm the same weights (D6 of
// tasks/11-modern.md). With RoPE P is drawn and dropped, so the model's C and
// blocks are still the seed's draws after it, the weights of GPT-2's layout,
// and every block's attention turns by one Rotary of d_h = D/Heads, which the
// blocks share; without it, by none.
func TestNewDraws(t *testing.T) {
	for _, tt := range []struct {
		c                Config
		table, std, ends float32
	}{
		{Config{V: 7, T: 5, D: 16, Heads: 2, L: 2}, 0.02, 0.25, 0.125},
		{Config{V: 7, T: 5, D: 16, Heads: 2, L: 8}, 0.02, 0.25, 0.0625},
		{Config{V: 7, T: 5, D: 16, Heads: 2, L: 2, Untied: true}, 0.02, 0.25, 0.125},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.1}, 0.1, 0.1, 0.05},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Untied: true}, 0.3, 0.3, 0.15},
		{Config{V: 7, T: 5, D: 16, Heads: 2, L: 2, Norm: "rms"}, 0.02, 0.25, 0.125},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Untied: true, Norm: "rms"}, 0.3, 0.3, 0.15},
		{Config{V: 7, T: 5, D: 16, Heads: 2, L: 2, Act: "swiglu"}, 0.02, 0.25, 0.125},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Untied: true, Norm: "rms", Act: "swiglu"}, 0.3, 0.3, 0.15},
		{Config{V: 7, T: 5, D: 16, Heads: 2, L: 2, Pos: "rope"}, 0.02, 0.25, 0.125},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Untied: true, Norm: "rms", Act: "swiglu", Pos: "rope"}, 0.3, 0.3, 0.15},
	} {
		c := tt.c
		m := New(c, tensor.NewRNG(7))
		rng := tensor.NewRNG(7)
		draw := func(rows, cols int, std float32) []float32 { return tensor.Randn(rng, rows, cols).Scale(std).Data }
		got, want := [][]float32{m.Tok.Table.W.Data}, [][]float32{draw(c.V, c.D, tt.table)}
		if p := draw(c.T, c.D, tt.table); m.Pos != nil {
			got, want = append(got, m.Pos.Table.W.Data), append(want, p)
		}
		if (m.Pos == nil) != (c.Pos == "rope") {
			t.Errorf("%+v: a table of positions: %t", c, m.Pos != nil)
		}
		rot := m.Blocks[0].Attn.Rotary
		if (rot == nil) != (c.Pos == "") || rot != nil && rot.Dh() != c.D/c.Heads {
			t.Errorf("%+v: the first block turns by %v", c, rot)
		}
		for _, b := range m.Blocks {
			if b.Attn.Rotary != rot {
				t.Errorf("%+v: the blocks turn by Rotaries of their own", c)
			}
			got = append(got, b.Attn.Proj.W.W.Data, b.Attn.Out.W.W.Data, b.Fc1.W.W.Data, b.Fc2.W.W.Data)
			want = append(want, draw(c.D, 3*c.D, tt.std), draw(c.D, c.D, tt.ends), draw(c.D, c.Fc1Out(), tt.std), draw(c.Hidden(), c.D, tt.ends))
			if _, ok := b.act.(*nn.SwiGLU); ok != (c.Act == "swiglu") {
				t.Errorf("%+v: an activation of type %T", c, b.act)
			}
		}
		if c.Untied {
			got = append(got, m.Head.W.Data)
			want = append(want, draw(c.V, c.D, tt.table))
		}
		if !slices.EqualFunc(got, want, slices.Equal) {
			t.Errorf("%+v: the weights are not the seed's draws at σ = %v, %v and %v", c, tt.table, tt.std, tt.ends)
		}
		for _, b := range m.Blocks {
			for _, p := range []*nn.Param{b.Attn.Proj.B, b.Attn.Out.B, b.Fc1.B, b.Fc2.B} {
				if !testutil.IsZero(p.W.Data) {
					t.Errorf("%+v: a bias of %d numbers is not 0", c, p.W.Size())
				}
			}
			for _, n := range []nn.Norm{b.LN1, b.LN2, m.Norm} {
				var gain, bias *nn.Param
				switch n := n.(type) {
				case *nn.LayerNorm:
					gain, bias = n.Gain, n.Bias
				case *nn.RMSNorm:
					gain = n.Gain
				}
				if wantRMS := c.Norm == "rms"; gain == nil || (bias == nil) != wantRMS {
					t.Fatalf("%+v: a norm of type %T", c, n)
				}
				if bias != nil && !testutil.IsZero(bias.W.Data) || slices.ContainsFunc(gain.W.Data, func(g float32) bool { return g != 1 }) {
					t.Errorf("%+v: a norm does not start at γ = 1 and β = 0", c)
				}
			}
		}
	}
}

// stdOf returns the standard deviation of xs about 0.
func stdOf(xs []float32) float64 {
	var sum float64
	for _, x := range xs {
		sum += float64(x) * float64(x)
	}
	return math.Sqrt(sum / float64(len(xs)))
}

// TestInit: on the main model σ is within 5% on each table, 0.02, on Proj and Fc₁,
// 1/√128, and on Out and Fc₂, σ/√(2L) = 1/√(128·8).
func TestInit(t *testing.T) {
	m := New(untied(mainModel(65)), tensor.NewRNG(1))
	check := func(name string, xs []float32, want float64) {
		if got := stdOf(xs); !(math.Abs(got-want) <= 0.05*want) {
			t.Errorf("%s: σ = %.5f, want %.5f within 5%%", name, got, want)
		}
	}
	const table = 0.02
	std := 1 / math.Sqrt(128)
	ends := std / math.Sqrt(8)
	check("C", m.Tok.Table.W.Data, table)
	check("P", m.Pos.Table.W.Data, table)
	check("the head", m.Head.W.Data, table)
	for l, b := range m.Blocks {
		check(fmt.Sprintf("Proj of block %d", l), b.Attn.Proj.W.W.Data, std)
		check(fmt.Sprintf("Fc₁ of block %d", l), b.Fc1.W.W.Data, std)
		check(fmt.Sprintf("Out of block %d", l), b.Attn.Out.W.W.Data, ends)
		check(fmt.Sprintf("Fc₂ of block %d", l), b.Fc2.W.W.Data, ends)
	}
}

// TestFirstLoss: derivation 7. The first loss of a tied model is within 0.1 of
// ln V, on 32 windows of a random text and 3 seeds. Real text spreads it more,
// up to 0.12 over 20 seeds.
func TestFirstLoss(t *testing.T) {
	for _, v := range []int{65, 1024} {
		for seed := uint64(1); seed <= 3; seed++ {
			c := mainModel(v)
			ids, ends := batch(seed, c, 32)
			loss := lossOf(New(c, tensor.NewRNG(seed)), ids, ends)
			want := math.Log(float64(v))
			t.Logf("V = %d, seed %d: first loss %.4f, ln V %.4f, excess %+.4f", v, seed, loss, want, loss-want)
			if !(math.Abs(loss-want) <= 0.1) {
				t.Errorf("V = %d, seed %d: first loss %v, want %v within 0.1", v, seed, loss, want)
			}
		}
	}
}

// TestForwardShapes: (B·t)×V, at t = 1, at a t below T and at t = T, one after
// the other, since only Forward knows t.
func TestForwardShapes(t *testing.T) {
	c := small(1)
	m := New(c, tensor.NewRNG(1))
	for _, tt := range []struct{ b, n int }{{1, 1}, {4, 1}, {1, 5}, {3, 5}, {2, 3}} {
		z := m.Forward(testutil.RandomText(tensor.NewRNG(2), tt.b*tt.n, c.V), tt.n)
		if want := []int{tt.b * tt.n, c.V}; !slices.Equal(z.Shape, want) {
			t.Errorf("%d windows of %d: Z has shape %v, want %v", tt.b, tt.n, z.Shape, want)
		}
	}
}

// TestCausal: changing token p of a window changes every row from p on in that
// window, so each row reads all the rows before it, and no other row, to the
// bit: not one before p, and not one of another window. In the whole model, tied
// and untied, and with RoPE, which turns each row alone. Overfitting one batch
// does not need the first half: P alone can memorize 4 windows, with attention
// cut.
func TestCausal(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), rope(small(2))} {
		const windows = 2
		m := New(c, tensor.NewRNG(1))
		ids := testutil.RandomText(tensor.NewRNG(2), windows*c.T, c.V)
		base := tensor.CopyInto(nil, m.Forward(ids, c.T)) // the model's own, until its next pass
		row := func(z *tensor.Tensor, r int) []float32 { return z.Data[r*c.V : (r+1)*c.V] }
		for w := range windows {
			for p := range c.T {
				k := w*c.T + p
				changed := slices.Clone(ids)
				changed[k] = (ids[k] + 1) % uint16(c.V)
				z := m.Forward(changed, c.T)
				for r := range windows * c.T {
					reads := r/c.T == w && r%c.T >= p
					if same := slices.Equal(row(z, r), row(base, r)); same == reads {
						t.Errorf("%+v: token %d of window %d changed: row %d the same is %v, want %v", c, p, w, r, same, !reads)
					}
				}
			}
		}
	}
}

// TestCutWindow: a window cut after t rows gives the logits of the first t rows
// of the whole window, to the bit, in every window of a batch: the positions run
// from 0, and no row reads what the cut took away.
func TestCutWindow(t *testing.T) {
	const windows = 3
	c := small(2)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), windows*c.T, c.V)
	whole := slices.Clone(m.Forward(ids, c.T).Data)
	for n := 1; n < c.T; n++ {
		var cut []uint16
		for w := range windows {
			cut = append(cut, ids[w*c.T:w*c.T+n]...)
		}
		z := m.Forward(cut, n)
		for w := range windows {
			got := z.Data[w*n*c.V : (w+1)*n*c.V]
			if want := whole[w*c.T*c.V : (w*c.T+n)*c.V]; !slices.Equal(got, want) {
				t.Errorf("window %d cut at %d: the logits differ from those of the whole window", w, n)
			}
		}
	}
}

// TestLogitsAt: the rows of LogitsAt are Forward's, to the bit (D9 of
// tasks/10-gpt2.md), tied and untied, in 3 windows of T ids and of 3: every row
// in order, a few out of order with one twice, and none, a 0×V tensor. A row
// outside the windows panics before Forward's checks, and a bad window as
// Forward does.
func TestLogitsAt(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2))} {
		m := New(c, tensor.NewRNG(1))
		for _, n := range []int{c.T, 3} {
			ids := testutil.RandomText(tensor.NewRNG(2), 3*n, c.V)
			whole := slices.Clone(m.Forward(ids, n).Data)
			for _, rows := range [][]int{testutil.Span(0, 3*n), {3*n - 1, 0, n, n, 2}, {}} {
				z := m.LogitsAt(ids, n, rows)
				if want := []int{len(rows), c.V}; !slices.Equal(z.Shape, want) {
					t.Errorf("untied = %v, t = %d, rows %v: shape %v, want %v", c.Untied, n, rows, z.Shape, want)
					continue
				}
				for k, r := range rows {
					if !testutil.SameBits(z.Data[k*c.V:(k+1)*c.V], whole[r*c.V:(r+1)*c.V]) {
						t.Errorf("untied = %v, t = %d: row %d at index %d is not Forward's", c.Untied, n, r, k)
					}
				}
			}
		}
	}
	m := New(small(1), tensor.NewRNG(1))
	ids := make([]uint16, 10)
	testutil.MustPanicWith(t, "a row of −1", "gpt: LogitsAt: ", func() { m.LogitsAt(ids, 5, []int{0, -1}) })
	testutil.MustPanicWith(t, "a row past the windows", "gpt: LogitsAt: ", func() { m.LogitsAt(ids, 5, []int{10}) })
	testutil.MustPanicWith(t, "a row past bad windows", "gpt: LogitsAt: ", func() { m.LogitsAt(ids, 6, []int{10}) })
	testutil.MustPanicWith(t, "t above T", "gpt: Forward: ", func() { m.LogitsAt(make([]uint16, 12), 6, []int{0}) })
}

// TestLossGrad: LossGrad's windows are D7's, ids[e−T : e] and their targets one
// to the right, at the two ends a text allows, and its loss and gradient are
// those of Forward, SoftmaxCrossEntropy and Backward on them.
func TestLossGrad(t *testing.T) {
	c := small(1)
	ids := testutil.RandomText(tensor.NewRNG(2), 20, c.V)
	ends := []int{c.T, 11, len(ids) - 1}
	x := slices.Concat(ids[0:5], ids[6:11], ids[14:19])
	y := slices.Concat(ids[1:6], ids[7:12], ids[15:20])

	m := New(c, tensor.NewRNG(1))
	loss := m.LossGrad(ids, ends)

	byHand := New(c, tensor.NewRNG(1))
	z := byHand.Forward(x, c.T)
	dz := tensor.New(z.Shape...)
	want := nn.SoftmaxCrossEntropy(z, dataset.Ints(y), nil, dz)
	byHand.Backward(dz)
	if loss != want {
		t.Errorf("loss %v, by hand %v", loss, want)
	}
	if !slices.EqualFunc(grads(m), grads(byHand), slices.Equal) {
		t.Error("the gradient differs from the one by hand")
	}
	if slices.ContainsFunc(grads(m), testutil.IsZero) {
		t.Error("a parameter has no gradient")
	}
}

// TestTying: D5 and derivation 7. A tied model is an untied one whose head holds
// C: the same loss, the same gradient of everything else, to the bit, and the
// gradient of the tied table is the sum of the two gradients of the untied
// model, what "the tied head adds to the same Grad as the embedding" means.
func TestTying(t *testing.T) {
	c := small(2)
	ids, ends := batch(1, c, 3)
	tied, free := New(c, tensor.NewRNG(4)), New(untied(c), tensor.NewRNG(4))
	copy(free.Head.W.Data, tied.Tok.Table.W.Data)

	if a, b := tied.LossGrad(ids, ends), free.LossGrad(ids, ends); a != b {
		t.Errorf("tied loss %v, untied %v", a, b)
	}
	g, f := grads(tied), grads(free)
	if !slices.EqualFunc(g[1:], f[1:len(f)-1], slices.Equal) {
		t.Error("a gradient other than C's differs between the tied and the untied model")
	}
	var worst float64
	for i, x := range g[0] {
		worst = max(worst, math.Abs(float64(x)-float64(f[0][i])-float64(f[len(f)-1][i])))
	}
	t.Logf("largest difference from the sum: %.1e", worst)
	if !(worst <= 1e-6) {
		t.Errorf("the tied gradient differs from the sum of the two by up to %v", worst)
	}
	if testutil.IsZero(f[0]) || testutil.IsZero(f[len(f)-1]) {
		t.Error("one of the two gradients is 0, so the sum checks nothing")
	}
}

// TestGradCheck: derivation 11, over every parameter of the whole model. The
// deeper two run only without -short. σ = 0.3 is the other end of the step, where
// rounding wins and not curvature. A branch left out of Block.Backward shows an
// error of 0.18–0.28, and at σ = 0.3 of 0.23–0.57. With dropout hold gives every
// pass LossGrad's masks.
//
// The error depends on the model's seed, with either norm (step 4 of
// tasks/11-modern.md): at seed 2 one row of E has a mean square of 1.8·10⁻⁴,
// a quarter of the others', LN₁ scales it by r ≈ 75, and the curvature, which
// grows as r³, takes the check over the tolerance at every L. At L = 2 that
// error falls 2.6 to 4.0 times with each halving of h from 10⁻³ to
// 1.25·10⁻⁴, as truncation does and a wrong gradient does not. The cases here
// keep seed 1, as derivation 11 measured them.
//
// A model with SwiGLU (step 5) at its own init is checked at
// testutil.GradStepSwiGLU, a tenth of GradStepGPT: its loss is far more curved
// on the tables of σ = 0.02, and at GradStepGPT its error reaches 4·10⁻³ at
// L = 2 with dropout and 5·10⁻³ at L = 4, falling 4 times with each halving
// of h. At σ = 0.3 it keeps GradStepGPT, 2.5·10⁻⁴, where every weight is large
// and the smaller step meets rounding: 2.1·10⁻³.
//
// With G < H heads of keys and values (step 11) the models keep heads of
// d_h = 4, as small's are, whose errors at seeds 1 to 4 lie from 2·10⁻⁵ to
// 7·10⁻⁴ with G = 0, 1 and 2, with and without RoPE. Heads of one pair,
// d = 12 and H = 6, are more curved on C with or without G: from 1.7·10⁻⁴ to
// 1.2·10⁻² over those seeds, 3.6·10⁻³ at G = 0 and seed 2, each falling 4
// times with each halving of h, as truncation does.
func TestGradCheck(t *testing.T) {
	for _, tt := range []struct {
		c    Config
		long bool
	}{
		{small(1), false},
		{small(2), false},
		{untied(small(2)), false},
		{rms(small(1)), false},
		{rms(small(2)), false},
		{rms(untied(small(2))), false},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3}, false},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Norm: "rms"}, false},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Untied: true}, false},
		{dropped(small(1)), false},
		{dropped(small(2)), false},
		{dropped(untied(small(2))), false},
		{dropped(rms(small(2))), false},
		{swiglu(small(1)), false},
		{swiglu(small(2)), false},
		{swiglu(untied(small(2))), false},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Act: "swiglu"}, false},
		{dropped(swiglu(small(2))), false},
		{rms(swiglu(small(2))), false},
		{rope(small(1)), false},
		{rope(small(2)), false},
		{rope(untied(small(2))), false},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Pos: "rope"}, false},
		{dropped(rope(small(2))), false},
		{rms(swiglu(rope(small(1)))), false},
		{rms(swiglu(rope(small(2)))), false},
		{untied(rms(swiglu(rope(small(2))))), false},
		{Config{V: 7, T: 5, D: 12, Heads: 3, L: 2, Std: 0.3, Norm: "rms", Act: "swiglu", Pos: "rope"}, false},
		{dropped(rms(swiglu(rope(small(2))))), false},
		{grouped(small(1), 1), false},
		{grouped(small(2), 1), false},
		{grouped(untied(small(2)), 1), false},
		{Config{V: 7, T: 5, D: 16, Heads: 4, L: 2, KVHeads: 2}, false},
		{Config{V: 7, T: 5, D: 16, Heads: 4, L: 2, KVHeads: 2, Pos: "rope"}, false},
		{Config{V: 7, T: 5, D: 16, Heads: 4, L: 2, KVHeads: 1, Pos: "rope"}, false},
		{Config{V: 7, T: 5, D: 16, Heads: 4, L: 2, KVHeads: 1, Std: 0.3, Pos: "rope"}, false},
		{dropped(grouped(small(2), 1)), false},
		{Config{V: 7, T: 5, D: 16, Heads: 4, L: 2, KVHeads: 2, Norm: "rms", Act: "swiglu", Pos: "rope"}, false},
		{small(3), true},
		{small(4), true},
		{rms(small(3)), true},
		{rms(small(4)), true},
		{swiglu(small(3)), true},
		{swiglu(small(4)), true},
		{dropped(small(3)), true},
		{dropped(small(4)), true},
		{rope(small(3)), true},
		{rope(small(4)), true},
		{rms(swiglu(rope(small(3)))), true},
		{rms(swiglu(rope(small(4)))), true},
		{grouped(small(3), 1), true},
		{Config{V: 7, T: 5, D: 16, Heads: 4, L: 4, KVHeads: 2, Pos: "rope"}, true},
	} {
		if tt.long && testing.Short() {
			continue
		}
		checkGrads(t, New(tt.c, tensor.NewRNG(1)))
	}
}

// TestGradCheckGrown: a model grown by Grow (step 4 of tasks/12-finetune.md),
// tied and untied, passes derivation 11's check as any model does, on a text
// of all its ids: its new rows, equal at the mean, each get a gradient of
// their own, as inputs and through the head.
func TestGradCheckGrown(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2))} {
		m := New(c, tensor.NewRNG(1))
		m.Grow(3)
		checkGrads(t, m)
	}
}

// checkGrads is derivation 11's check of every parameter of m, on 3 windows
// of a random text of its ids, with the masks of one seed in every pass
// (hold), at testutil.GradStepGPT, or GradStepSwiGLU for SwiGLU at its own
// init. It fails t if the largest error passes testutil.GradTolDeep, or if a
// parameter's gradient is 0.
func checkGrads(t *testing.T, m *Model) {
	t.Helper()
	ids, ends := batch(2, m.Config, 3)
	checkGradsOf(t, m, func() { m.LossGrad(ids, ends) }, func() float64 { return lossOf(m, ids, ends) })
}

// checkGradsOf is checkGrads on the pass lossGrad, whose loss without its
// gradient is loss, each with the masks of hold.
func checkGradsOf(t *testing.T, m *Model, lossGrad func(), loss func() float64) {
	t.Helper()
	c := m.Config
	hold(m)
	lossGrad()
	f := func() float64 {
		hold(m)
		return loss()
	}
	h := testutil.GradStepGPT
	if c.Act == "swiglu" && c.Std == 0 {
		h = testutil.GradStepSwiGLU
	}
	var worst float64
	for i, p := range m.Params() {
		err := testutil.GradCheck(f, p.W.Data, p.Grad.Data, h)
		if testutil.Larger(err, worst) {
			worst = err
		}
		if testutil.IsZero(p.Grad.Data) {
			t.Errorf("%+v: the gradient of parameter %d is 0", c, i)
		}
	}
	t.Logf("%+v: largest error %.1e", c, worst)
	if !(worst <= testutil.GradTolDeep) {
		t.Errorf("%+v: largest error %v, want ≤ %v", c, worst, testutil.GradTolDeep)
	}
}

// TestDiverged: a number that is NaN or infinite in any parameter gives LossGrad
// a loss that is not finite, and no panic: that loss is how trainer.Run learns
// that a run diverged.
func TestDiverged(t *testing.T) {
	c := small(2)
	ids, ends := batch(1, c, 2)
	for _, bad := range []float64{math.NaN(), math.Inf(1)} {
		for i := range New(c, tensor.NewRNG(1)).Params() {
			m := New(c, tensor.NewRNG(1))
			m.Params()[i].W.Data[0] = float32(bad)
			if loss := m.LossGrad(ids, ends); !math.IsNaN(loss) && !math.IsInf(loss, 0) {
				t.Errorf("%v in parameter %d: loss %v, want one that is not finite", bad, i, loss)
			}
		}
	}
}

// TestPositionsBelowT: a Forward of t < T gives no gradient to the rows ≥ t of
// P, and one to every row below.
func TestPositionsBelowT(t *testing.T) {
	const n = 3
	c := small(1)
	m := New(c, tensor.NewRNG(1))
	z := m.Forward(testutil.RandomText(tensor.NewRNG(2), 2*n, c.V), n)
	m.Backward(tensor.Randn(tensor.NewRNG(3), z.Shape...))
	g := m.Pos.Table.Grad.Data
	for i := range c.T {
		row := g[i*c.D : (i+1)*c.D]
		if testutil.IsZero(row) != (i >= n) {
			t.Errorf("row %d of dP is %v, with t = %d", i, row, n)
		}
	}
}

// TestGradientsAccumulate: a second LossGrad adds into Grad, ZeroGrad clears it,
// the tied table too, and the same LossGrad then gives the same bits.
func TestGradientsAccumulate(t *testing.T) {
	for _, c := range []Config{small(1), untied(small(1))} {
		m := New(c, tensor.NewRNG(1))
		ids, ends := batch(2, c, 2)
		m.LossGrad(ids, ends)
		once := grads(m)
		m.LossGrad(ids, ends)
		for i, g := range grads(m) {
			for j, x := range g {
				if want := 2 * once[i][j]; !(math.Abs(float64(x-want)) <= 1e-5) {
					t.Fatalf("%+v: entry %d of parameter %d is %v after two passes, want about %v", c, j, i, x, want)
				}
			}
		}
		m.ZeroGrad()
		for i, g := range grads(m) {
			if !testutil.IsZero(g) {
				t.Errorf("%+v: ZeroGrad left parameter %d", c, i)
			}
		}
		m.LossGrad(ids, ends)
		if !slices.EqualFunc(grads(m), once, slices.Equal) {
			t.Errorf("%+v: the gradient differs after ZeroGrad", c)
		}
	}
}

// TestInspect: tied at L = 1, 2 and 3 and untied at L = 2, Inspect gives the loss
// and the gradients of LossGrad, to the bit, whatever Grad held before; and L
// traces of (B·T)×d tensors, from the first block up. Through the model's layers,
// to the bit: X₁ = Block₁(E), X_ℓ = Block_ℓ(X_{ℓ−1}) and Y = LN_f(X_L). Grad is
// ∂L/∂X_ℓ: a gradient check of what lies above the block, from X_ℓ to the loss, over
// every entry of X_ℓ. So a trace taken on the wrong side of a block fails, or one
// block off.
func TestInspect(t *testing.T) {
	for _, c := range []Config{small(1), small(2), small(3), untied(small(2))} {
		name := fmt.Sprintf("L = %d, untied %v", c.L, c.Untied)
		m, byHand := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
		ids, ends := batch(2, c, 3)
		want := byHand.LossGrad(ids, ends)
		m.LossGrad(ids, ends[:1]) // another batch's gradient, which Inspect must clear

		loss, traces := m.Inspect(ids, ends)
		if loss != want {
			t.Errorf("%s: Inspect's loss %v, LossGrad's %v", name, loss, want)
		}
		if !slices.EqualFunc(grads(m), grads(byHand), slices.Equal) {
			t.Errorf("%s: Inspect leaves another gradient than LossGrad", name)
		}
		if len(traces) != c.L {
			t.Fatalf("%s: %d traces, want %d", name, len(traces), c.L)
		}

		x, y := byHand.cut(ids, ends) // not m's, whose last Y is read below
		pos := make([]int, len(x))
		for k := range pos {
			pos[k] = k % c.T
		}
		below := tensor.Add(byHand.Tok.Forward(x, 1), byHand.Pos.Forward(pos, 1))
		for l, tr := range traces {
			for _, h := range []*tensor.Tensor{tr.Stream, tr.Grad} {
				if !slices.Equal(h.Shape, []int{len(x), c.D}) {
					t.Fatalf("%s, block %d: a trace of shape %v, want %d×%d", name, l+1, h.Shape, len(x), c.D)
				}
			}
			if !slices.Equal(byHand.Blocks[l].Forward(below, c.T, nil).Data, tr.Stream.Data) {
				t.Errorf("%s, block %d: Stream is not Block(X_{ℓ−1})", name, l+1)
			}
			below = tr.Stream
			above := func() float64 {
				h := tr.Stream
				for _, b := range byHand.Blocks[l+1:] {
					h = b.Forward(h, c.T, nil)
				}
				z := tensor.MatMul(byHand.Norm.Forward(h, true), byHand.Head.W.Transpose(0, 1))
				return nn.SoftmaxCrossEntropy(z, y, nil, nil)
			}
			if err := testutil.GradCheck(above, tr.Stream.Data, tr.Grad.Data, testutil.GradStepDeep); !(err <= testutil.GradTolDeep) {
				t.Errorf("%s, block %d: Grad is not ∂L/∂X_ℓ: error %.3g", name, l+1, err)
			}
		}
		if !slices.Equal(byHand.Norm.Forward(below, true).Data, m.y.Data) {
			t.Errorf("%s: the last Stream through LN_f is not Y", name)
		}
	}
}

// TestTraceOutlivesThePass: a pass on another batch of as many windows, which
// writes into the tensors of the last one, changes no number of a Trace, as its
// contract says: they are copies (D10 of tasks/08-tinystories.md).
func TestTraceOutlivesThePass(t *testing.T) {
	c := small(2)
	m := New(c, tensor.NewRNG(1))
	_, traces := m.Inspect(batch(2, c, 3))
	var kept [][]float32
	for _, tr := range traces {
		kept = append(kept, slices.Clone(tr.Stream.Data), slices.Clone(tr.Grad.Data))
	}
	m.LossGrad(batch(4, c, 3))
	for l, tr := range traces {
		if !slices.Equal(kept[2*l], tr.Stream.Data) || !slices.Equal(kept[2*l+1], tr.Grad.Data) {
			t.Errorf("block %d: another pass changed its Trace", l+1)
		}
	}
}

// TestInspectLeavesARun: Inspect before a run changes no weight the run ends
// with, to the bit, so a run can be inspected at its ends and stay the run of the
// same seeds. With dropout too, as Inspect draws no mask.
func TestInspectLeavesARun(t *testing.T) {
	for _, c := range []Config{small(2), dropped(small(2))} {
		ids := testutil.RandomText(tensor.NewRNG(2), 60, c.V)
		ends := Windows(testutil.SpanRanges(1, len(ids)), c.T)
		run := func(inspect bool) *Model {
			m := New(c, tensor.NewRNG(1))
			if inspect {
				m.Inspect(ids, ends.List()[:2])
			}
			tc := trainer.Config{Batch: 2, Steps: 3, Every: 3, LR: optim.Constant(1e-3), Seed: 3}
			trainer.Run(m, ids, ends, ends.List()[:5], optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01), tc)
			return m
		}
		plain, inspected := run(false), run(true)
		for i, p := range plain.Params() {
			if !slices.Equal(p.W.Data, inspected.Params()[i].W.Data) {
				t.Errorf("p = %v: parameter %d differs after a run that began with Inspect", c.Dropout, i)
			}
		}
	}
}

// TestBadInputPanics: Forward, Backward and LossGrad, each with its own message
// where it checks for itself, and with nothing added. So is Backward after a
// sample, and after a pass that refused its input.
func TestBadInputPanics(t *testing.T) {
	c := small(1)
	newModel := func() *Model { return New(c, tensor.NewRNG(1)) }
	for _, tt := range []struct {
		name string
		ids  []uint16
		n    int
	}{
		{"no ids", nil, 5},
		{"t = 0", []uint16{1, 2}, 0},
		{"a negative t", []uint16{1, 2}, -1},
		{"t above T", make([]uint16, 12), 6},
		{"ids not a multiple of t", make([]uint16, 7), 5},
	} {
		testutil.MustPanicWith(t, tt.name, "gpt: Forward: ", func() { newModel().Forward(tt.ids, tt.n) })
	}
	testutil.MustPanic(t, "an id of V", func() { newModel().Forward([]uint16{uint16(c.V)}, 1) })
	testutil.MustPanicWith(t, "Backward before Forward", "gpt: Backward: ", func() { newModel().Backward(tensor.New(5, c.V)) })

	noGradient := func(name string, m *Model) {
		t.Helper()
		if !slices.EqualFunc(grads(m), grads(newModel()), slices.Equal) {
			t.Errorf("%s added to a gradient before it panicked", name)
		}
	}
	for _, shape := range [][]int{{4, c.V}, {5, c.V - 1}, {5, c.V + 1}, {5}, {5, c.V, 1}} {
		name := fmt.Sprintf("Backward of dZ %v", shape)
		m := newModel()
		m.Forward(make([]uint16, 5), 5)
		testutil.MustPanicWith(t, name, "gpt: Backward: ", func() { m.Backward(tensor.New(shape...)) })
		noGradient(name, m)
	}

	g := newModel()
	g.Forward(make([]uint16, 5), 5)
	nn.Take(g.Generate(tensor.NewRNG(1), []uint16{1}, nil), 3)
	testutil.MustPanicWith(t, "Backward after a sample", "gpt: Backward: no Forward before it, or since then a sample of Generate", func() {
		g.Backward(tensor.New(5, c.V))
	})
	noGradient("Backward after a sample", g)
	g.Forward(make([]uint16, 5), 5)
	g.Backward(tensor.New(5, c.V)) // a Forward makes it whole again

	// A pass that refuses its ids has taken the buffer of the last Forward's, so
	// a Backward would put that one's gradient into the rows of other ids.
	ids := testutil.RandomText(tensor.NewRNG(2), 12, c.V)
	for _, tt := range []struct {
		name string
		pass func(m *Model)
	}{
		{"Forward of an id of V", func(m *Model) { m.Forward([]uint16{1, uint16(c.V)}, 2) }},
		{"Forward of no whole window", func(m *Model) { m.Forward(ids[:4], 3) }},
		{"LogitsAt of an id of V", func(m *Model) { m.LogitsAt([]uint16{1, uint16(c.V)}, 2, nil) }},
		{"LossGrad past the text's end", func(m *Model) { m.LossGrad(ids, []int{c.T, len(ids)}) }},
		{"Generate after an id of V", func(m *Model) { nn.Take(m.Generate(tensor.NewRNG(1), []uint16{uint16(c.V)}, nil), 1) }},
	} {
		m := newModel()
		m.Forward(ids[:5], 5)
		testutil.MustPanic(t, tt.name, func() { tt.pass(m) })
		testutil.MustPanicWith(t, "Backward after "+tt.name, "gpt: Backward: no Forward before it", func() { m.Backward(tensor.New(5, c.V)) })
		noGradient("Backward after "+tt.name, m)
	}

	for _, tt := range []struct {
		name, prefix string
		ends         []int
	}{
		{"no windows", "gpt: Forward: ", nil},
		{"an end below T", "gpt: window end ", []int{c.T - 1}},
		{"an end at the text's end", "gpt: window end ", []int{len(ids)}},
		{"a good end, then a bad one", "gpt: window end ", []int{c.T, 12}},
	} {
		m := newModel()
		testutil.MustPanicWith(t, tt.name, tt.prefix, func() { m.LossGrad(ids, tt.ends) })
		noGradient(tt.name, m)
	}
	m := newModel()
	bad := slices.Concat(ids, []uint16{uint16(c.V)}) // only a target reads it
	testutil.MustPanic(t, "a target of V", func() { m.LossGrad(bad, []int{12}) })
	noGradient("a target of V", m)
	testutil.MustPanicWith(t, "Inspect of no windows", "gpt: Forward: ", func() { newModel().Inspect(ids, nil) })
}

// TestOverfitOneBatch: done-when 3 of the plan. A batch of 4 windows of 32,
// d = 64, h = 4, L = 2, tied, is driven to about 0 by 400 steps of AdamW at 10⁻³
// without decay. (The simulation, at σ = 0.02 on every weight: 0.0107.)
func TestOverfitOneBatch(t *testing.T) {
	c := Config{V: 65, T: 32, D: 64, Heads: 4, L: 2}
	m := New(c, tensor.NewRNG(1))
	ids, ends := batch(2, c, 4)
	opt := optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0)
	first := m.LossGrad(ids, ends)
	for range 400 {
		opt.Step(1e-3)
		m.ZeroGrad()
		m.LossGrad(ids, ends)
	}
	loss := lossOf(m, ids, ends)
	t.Logf("first loss %.4f, after 400 steps %.4f", first, loss)
	if !(loss < 0.05) {
		t.Errorf("loss %v after 400 steps, want below 0.05", loss)
	}
}

// BenchmarkLossGrad times one forward and backward pass of the main model of D12
// on 32 windows, against the 280 ms of Reference values, on 8 cores.
func BenchmarkLossGrad(b *testing.B) {
	c := mainModel(65)
	m := New(c, tensor.NewRNG(1))
	ids, ends := batch(2, c, 32)
	for b.Loop() {
		m.ZeroGrad()
		m.LossGrad(ids, ends)
	}
}

// stepShapes are the two models whose training step phase 8 times (D1 of
// tasks/08-tinystories.md), each at its batch: phase 7's main model on
// Shakespeare's tokens, and M of D14, phase 8's main model, at its micro-batch.
// Both are without dropout, as Reference values timed them.
var stepShapes = []struct {
	name string
	c    Config
	b    int // windows per step
}{
	{"phase7", mainModel(1024), 32},
	{"M", Config{V: 4096, T: 256, D: 192, Heads: 6, L: 6}, 8},
}

// newStep returns one whole training step of a model of the shape c, seeded 1,
// on b windows of a random text, as trainer.Run takes a step: ZeroGrad,
// LossGrad, the global norm clipped at 2, and a step of AdamW at phase 7's
// recipe (η = 3·10⁻³, λ = 0.01). Every step takes the same batch, and costs what
// any other does.
func newStep(c Config, b int) func() {
	m := New(c, tensor.NewRNG(1))
	ids, ends := batch(2, c, b)
	params := m.Params()
	opt := optim.NewAdamW(params, optim.AdamBeta1, optim.AdamBeta2, 0.01)
	return func() {
		m.ZeroGrad()
		m.LossGrad(ids, ends)
		optim.ClipGradNorm(params, 2)
		opt.Step(3e-3)
	}
}

// BenchmarkStep times a whole training step of each model of stepShapes, with
// its allocations, and reports its tokens per second, B·T over the time of a
// step: the benchmark that every optimization of phase 8 reports before and
// after (D1). A step of M takes about a second, so -benchtime 10x gives a
// steadier number than the default. The first step, which grows every buffer
// of the model (D10), runs before the loop, so that B/op is a step's after it.
func BenchmarkStep(b *testing.B) {
	for _, s := range stepShapes {
		b.Run(s.name, func(b *testing.B) {
			step := newStep(s.c, s.b)
			step()
			b.ReportAllocs()
			for b.Loop() {
				step()
			}
			b.ReportMetric(float64(b.N*s.b*s.c.T)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}
