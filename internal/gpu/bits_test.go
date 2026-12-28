package gpu

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// bitsFile holds TestSameBits' digests, a line each: the SHA-256 and the name
// of an output. bitsDevice is the GPU that gave them.
const bitsFile, bitsDevice = "testdata/bits.txt", "Apple M3"

// digest is the SHA-256 of the numbers of xs, float32s, uint32s or float64s,
// one after another, by their bits, little-endian.
func digest(xs ...any) string {
	h := sha256.New()
	for _, x := range xs {
		if err := binary.Write(h, binary.LittleEndian, x); err != nil {
			panic(err) // not a slice or a value of fixed size
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

// phase11Kernels are the kernels of phase 11's options, which passKernels
// lacks, over the n = b·t rows of a pass: RMSNorm, SwiGLU of w columns to
// w/2, and RoPE's turn of the heads' pairs in place, each with its backward.
func phase11Kernels(b, t, d, w int) []stepKernel {
	const cols = 16 // of the turned matrix: 2 heads of d_h = 8
	n := b * t
	return []stepKernel{
		{name: "rmsnorm", specs: []spec{{n, d, false}, {1, d, false}, {n, d, true}, {n, d, true}, {1, n, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.RMSNorm(bt, m[2], m[3], m[4], m[0], m[1]) }},
		{name: "rmsnorm backward", specs: []spec{{n, d, false}, {n, d, false}, {1, n, false}, {1, d, false}, {n, d, true}, {1, d, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.RMSNormBackward(bt, m[4], m[5], m[0], m[1], m[2], m[3]) }},
		{name: "swiglu", specs: []spec{{n, w, false}, {n, w / 2, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.SwiGLU(bt, m[1], m[0]) }},
		{name: "swiglu backward", specs: []spec{{n, w / 2, false}, {n, w, false}, {n, w, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.SwiGLUBackward(bt, m[2], m[0], m[1]) }},
		{name: "rotary", specs: []spec{{n, cols + 5, true}, {t, 4, false}, {t, 4, false}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.Rotary(bt, m[0], cols, t, m[1], m[2]) }},
		{name: "rotary backward", specs: []spec{{n, cols + 5, true}, {t, 4, false}, {t, 4, false}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.RotaryBackward(bt, m[0], cols, t, m[1], m[2]) }},
	}
}

// kernelBits adds to got the digest of each kernel's buffer after a run on
// inputs of N(0, 1), its canaries included: the kernels of a pass (cost_test.go
// and phase11Kernels) at sizes that are no multiple of a tile or of a SIMD
// group, and the products of TestMatMul's table, tiled, plain and bf16.
func kernelBits(t *testing.T, c *Context, got map[string]string) {
	const b, tt, d, heads, v, rows = 3, 13, 24, 3, 37, 11
	for _, backward := range []bool{false, true} {
		for _, k := range append(passKernels(1, b, tt, d, heads, v, rows, backward), phase11Kernels(b, tt, d, 6*d)...) {
			a := newArena(t, c, k.specs...)
			r := tensor.NewRNG(1)
			for i := range a.mats {
				a.normal(i, r, 1)
			}
			if k.prep != nil {
				k.prep(a, r)
			}
			a.run(t, c, func(b *Batch) { k.rec(c, b, a.mats) })
			got["kernel/"+strings.TrimSpace(k.name)] = digest(a.mem.u)
		}
	}
	for _, k := range append(kernels(c), kernel{"bf16", c.MatMulBF16}) {
		for name, ps := range map[string][]product{
			"shapes": shapeProducts(), "layouts": layoutProducts(), "attention": attentionProducts(),
		} {
			pl, buf, _ := operands(t, c, ps)
			bt := begin(c, buf)
			for _, p := range pl {
				k.mul(bt, p.c, p.a, p.ta, p.b, p.tb, p.alpha, p.beta)
			}
			finish(t, bt, buf)
			got["matmul/"+k.name+"/"+name] = digest(buf.u)
		}
	}
}

// modelBits adds to got the digests of the outputs of every pass of each
// small model (modelShapes, and two of them in bf16): the logits of Forward
// and of LogitsAt, the losses of LossesAt, and the loss and the gradients of
// LossGrad and of LossGradPadded, with LossPadded's loss.
func modelBits(t *testing.T, c *Context, got map[string]string) {
	shapes := slices.Clone(modelShapes)
	for _, i := range []int{0, 9} { // GPT-2's layout, and phase 11's three options with fewer heads of keys and values
		s := modelShapes[i]
		s.c.BF16 = true
		shapes = append(shapes, s)
	}
	for _, s := range shapes {
		name := "model/" + s.name(s.t)
		if s.c.BF16 {
			name += "_bf16"
		}
		m := s.model()
		g := gpuModel(t, c, m)
		pass := func(loss float64) string { // and the gradients that the pass added, which it then clears
			xs := []any{loss}
			for _, p := range m.Params() {
				xs = append(xs, p.Grad.Data)
			}
			sum := digest(xs...)
			g.ZeroGrad()
			return sum
		}
		windows := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
		text := testutil.RandomText(tensor.NewRNG(4), 5*s.c.T, s.c.V)
		var pos []int
		for i := 1; i < len(text); i += 3 {
			pos = append(pos, i)
		}
		ids, es := ends(2, s.c, s.b)
		p, _ := conversations(2, s.c.V, s.t, paddedLens(s))
		p = spread(p)
		got[name+"/Forward"] = digest(g.Forward(windows, s.t).Data)
		got[name+"/LogitsAt"] = digest(g.LogitsAt(windows, s.t, []int{len(windows) - 1, 0, 2, 2}).Data)
		got[name+"/LossesAt"] = digest(g.LossesAt(text, pos, s.c.LogStride()))
		got[name+"/LossGrad"] = pass(g.LossGrad(ids, es))
		got[name+"/LossGradPadded"] = pass(g.LossGradPadded(p))
		mean, weight := g.LossPadded(p)
		got[name+"/LossPadded"] = digest(mean, weight)
	}
}

// trainBits adds to got the digests of ten steps of trainer.Run on the GPU,
// in two micro-batches each, with AdamW and the clipped norm on the CPU: the
// steps' losses, the log's vals and the weights at the end.
func trainBits(t *testing.T, ctx *Context, got map[string]string) {
	c := modelShapes[0].c
	text := testutil.RandomText(tensor.NewRNG(2), 20*c.T, c.V)
	train := gpt.Windows(testutil.SpanRanges(1, len(text)), c.T)
	m, g := newModel(t, ctx, c)
	var losses, vals []float64
	tc := trainer.Config{Batch: 4, Accum: 2, Steps: 10, Every: 5, LR: optim.Constant(3e-3), Clip: 1, Seed: 3,
		Tick: func(k trainer.Tick) { losses = append(losses, k.Loss) }}
	opt := optim.NewAdamW(g.Params(), optim.AdamBeta1, optim.AdamBeta2, 0.01)
	for _, p := range trainer.Run(g, text, train, train.List()[:5], opt, tc) {
		vals = append(vals, p.Val)
	}
	var ws []any
	for _, p := range m.Params() {
		ws = append(ws, p.W.Data)
	}
	got["train/losses"], got["train/vals"], got["train/weights"] = digest(losses), digest(vals), digest(ws...)
}

// TestSameBits: every kernel, every pass of the small models and ten steps of
// training give the bits that they gave when testdata/bits.txt was recorded,
// before phase 12b split the package into the model and a device (D8 of
// tasks/12b-cuda.md): a change that must not move a number on Metal is held
// to that. The digests are the M3's, and another GPU may round otherwise, so
// the test skips on any other device. It names every output that moved.
//
// A change that moves them on purpose records them again, with
// LLM_RECORD_BITS=1, and says why in its commit.
func TestSameBits(t *testing.T) {
	c := testContext(t)
	if name := c.Device(); name != bitsDevice {
		t.Skipf("the digests are of the %s, not of the %s", bitsDevice, name)
	}
	got := map[string]string{}
	kernelBits(t, c, got)
	modelBits(t, c, got)
	trainBits(t, c, got)
	names := slices.Sorted(maps.Keys(got))
	if os.Getenv("LLM_RECORD_BITS") == "1" {
		var out bytes.Buffer
		for _, name := range names {
			fmt.Fprintf(&out, "%s  %s\n", got[name], name)
		}
		if err := os.WriteFile(bitsFile, out.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("recorded %d digests in %s", len(names), bitsFile)
		return
	}
	file, err := os.ReadFile(bitsFile)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{}
	for s := bufio.NewScanner(bytes.NewReader(file)); s.Scan(); {
		sum, name, ok := strings.Cut(s.Text(), "  ")
		if !ok {
			t.Fatalf("%s: a line that is not a digest and a name: %q", bitsFile, s.Text())
		}
		want[name] = sum
	}
	if ws := slices.Sorted(maps.Keys(want)); !slices.Equal(names, ws) {
		t.Errorf("the outputs are %q, and those recorded %q", names, ws)
	}
	for _, name := range names {
		if want[name] != "" && got[name] != want[name] {
			t.Errorf("%s: the bits moved: SHA-256 %s, want %s", name, got[name], want[name])
		}
	}
	t.Logf("%d outputs", len(names))
}
