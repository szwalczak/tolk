package gpt2

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/safetensors"
	"tolk/internal/safetensors/safetest"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// small is the shape of step 4's random model (tasks/10-gpt2.md): V = 300 is
// the 256 bytes, 43 merges and <|endoftext|>.
var small = gpt.Config{V: 300, T: 16, D: 32, Heads: 4, L: 2}

// TestNames: one name per parameter, the name of derivation 3's table at the
// parameter's place in Params, at L = 1 to 3.
func TestNames(t *testing.T) {
	for l := 1; l <= 3; l++ {
		c := small
		c.L = l
		m := gpt.New(c, tensor.NewRNG(1))
		names, params, want := Names(c), m.Params(), gpt2test.Names(m)
		if len(names) != 2+12*l+2 || len(names) != len(params) {
			t.Fatalf("L = %d: %d names for %d parameters, want 2 + 12L + 2 = %d", l, len(names), len(params), 2+12*l+2)
		}
		for i, p := range params {
			if names[i] != want[p] {
				t.Errorf("L = %d: name %d is %q, want %q", l, i, names[i], want[p])
			}
		}
	}
}

// TestLoad: a random small GPT written as GPT-2's files loads back with every
// parameter's bits, so its logits on a batch of windows are the source
// model's to the bit; its tokenizer is the files'; and no file is left open.
func TestLoad(t *testing.T) {
	src := gpt2test.Random(small, 1)
	dir := gpt2test.Of(src).Write(t)
	files := testutil.OpenFiles()
	m, tok, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("%d files open after Load, %d before", n, files)
	}
	if m.Config != small {
		t.Errorf("Config = %+v, want %+v", m.Config, small)
	}
	names, want := Names(small), src.Params()
	for i, p := range m.Params() {
		if !testutil.SameBits(p.W.Data, want[i].W.Data) {
			t.Errorf("%s holds other numbers than the source model's", names[i])
		}
	}
	ids := testutil.RandomText(tensor.NewRNG(2), 3*small.T, small.V)
	logits := slices.Clone(src.Forward(ids, small.T).Data)
	if !testutil.SameBits(m.Forward(ids, small.T).Data, logits) {
		t.Error("the logits of 3 windows differ from the source model's")
	}

	eot, _ := tok.Special(tokenizer.EndOfText)
	enc, err := tok.Encode("aaa b")
	if tok.Size() != small.V || eot != small.V-1 || err != nil || !slices.Equal(enc, []int{257, ' ', 'b'}) {
		t.Errorf("tokenizer: Size() = %d, <|endoftext|> = %d, Encode(\"aaa b\") = %v, %v; want %d, %d, [257 32 98]",
			tok.Size(), eot, enc, err, small.V, small.V-1)
	}
}

// TestLoadTokenizer: LoadTokenizer reads the tokenizer that Load reads, from
// vocab.json and merges.txt alone, so it needs neither config.json nor the
// weights. A missing file of the two gets the command that fetches them, and
// merges.txt that ReadGPT2 refuses its error. No file is left open.
func TestLoadTokenizer(t *testing.T) {
	const command = " (run go run ./cmd/fetch gpt2-vocab gpt2-merges)"
	m := gpt2test.Random(small, 1)
	dir := gpt2test.Of(m).Write(t)
	_, want, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"gpt2-config", "gpt2"} {
		if err := os.Remove(gpt2test.Path(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	files := testutil.OpenFiles()
	tok, err := LoadTokenizer(dir)
	if err != nil || tokenizer.Hash(tok) != tokenizer.Hash(want) {
		t.Errorf("LoadTokenizer = %v; want Load's tokenizer", err)
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("%d files open after LoadTokenizer, %d before", n, files)
	}
	for _, name := range tokenizerSources {
		dir := gpt2test.Of(m).Write(t)
		if err := os.Remove(gpt2test.Path(dir, name)); err != nil {
			t.Fatal(err)
		}
		files := testutil.OpenFiles()
		tok, err := LoadTokenizer(dir)
		if tok != nil || !errors.Is(err, fs.ErrNotExist) ||
			!strings.HasSuffix(fmt.Sprint(err), gpt2test.Path(dir, name)+": "+testutil.NoSuchFile+command) {
			t.Errorf("LoadTokenizer without %s = %v, %v; want nil and the error of opening it, with the command", name, tok, err)
		}
		if n := testutil.OpenFiles(); n != files {
			t.Errorf("LoadTokenizer without %s: %d files open after, %d before", name, n, files)
		}
	}
	f := gpt2test.Of(m)
	f.Merges = nil
	dir = f.Write(t)
	files = testutil.OpenFiles()
	if tok, err := LoadTokenizer(dir); tok != nil || err == nil || !strings.Contains(err.Error(), "tokenizer: ReadGPT2: merges.txt") {
		t.Errorf("LoadTokenizer of an empty merges.txt = %v, %v; want nil and ReadGPT2's error", tok, err)
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("LoadTokenizer of an empty merges.txt: %d files open after, %d before", n, files)
	}
}

// TestPrompt (D10, step 10 of tasks/10-gpt2.md): a prompt is the text's ids,
// with nothing in front; an empty one is <|endoftext|> alone, and the name of
// <|endoftext|> in a text is its bytes, not the special id. A tokenizer without
// <|endoftext|> panics.
func TestPrompt(t *testing.T) {
	dir := gpt2test.Of(gpt2test.Random(small, 1)).Write(t)
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	eot, _ := tok.Special(tokenizer.EndOfText)
	for _, text := range []string{"", "ąb", "aaaa b", tokenizer.EndOfText, "\xff"} {
		want := []uint16{uint16(eot)}
		if ids, _ := tok.Encode(text); len(ids) > 0 {
			want = dataset.Uint16s(ids)
		}
		if got := Prompt(tok, text); !slices.Equal(got, want) || text != "" && slices.Contains(got, uint16(eot)) {
			t.Errorf("Prompt(%q) = %v, want %v", text, got, want)
		}
	}
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	words.Add("ab ab", 1)
	plain, _, err := tokenizer.TrainBPE(words, 1)
	if err != nil {
		t.Fatal(err)
	}
	testutil.MustPanicWith(t, "no <|endoftext|>", "gpt2: Prompt: a tokenizer without <|endoftext|>",
		func() { Prompt(plain, "") })
}

// counter is an io.ReaderAt that counts its reads by their offset and length.
type counter struct {
	r     *bytes.Reader
	reads map[[2]int64]int
}

func (c *counter) ReadAt(p []byte, off int64) (int, error) {
	c.reads[[2]int64{off, int64(len(p))}]++
	return c.r.ReadAt(p, off)
}

// TestReadWeightsOnce: ReadWeights reads each tensor of the file once, its
// bytes and nothing else, masks included.
func TestReadWeightsOnce(t *testing.T) {
	data := safetest.Encode(gpt2test.Tensors(gpt2test.Random(small, 1)), nil, 0)
	c := &counter{r: bytes.NewReader(data), reads: map[[2]int64]int{}}
	f, err := safetensors.Read(c, int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	clear(c.reads)
	if err := ReadWeights(f, gpt.New(small, tensor.NewRNG(2))); err != nil {
		t.Fatal(err)
	}
	base := 8 + int64(binary.LittleEndian.Uint64(data))
	want := map[[2]int64]int{}
	for _, x := range f.Tensors {
		want[[2]int64{base + x.Begin, x.End - x.Begin}] = 1
	}
	if len(want) != 4+12*small.L+small.L || !maps.Equal(c.reads, want) {
		t.Errorf("reads by offset and length: %v, want each of the %d tensors once: %v", c.reads, len(f.Tensors), want)
	}
}

// edit returns a function that edits the tensor of a file named name.
func edit(name string, f func(*safetest.Tensor)) func([]safetest.Tensor) []safetest.Tensor {
	return func(ts []safetest.Tensor) []safetest.Tensor {
		f(&ts[slices.IndexFunc(ts, func(x safetest.Tensor) bool { return x.Name == name })])
		return ts
	}
}

// without returns a function that drops the tensor of a file named name.
func without(name string) func([]safetest.Tensor) []safetest.Tensor {
	return func(ts []safetest.Tensor) []safetest.Tensor {
		return slices.DeleteFunc(ts, func(x safetest.Tensor) bool { return x.Name == name })
	}
}

// with returns a function that adds x to a file.
func with(x safetest.Tensor) func([]safetest.Tensor) []safetest.Tensor {
	return func(ts []safetest.Tensor) []safetest.Tensor { return append(ts, x) }
}

// entry returns a function that sets entry (i, j) of a mask of small to v.
func entry(name string, i, j int, v float32) func([]safetest.Tensor) []safetest.Tensor {
	return edit(name, func(x *safetest.Tensor) {
		binary.LittleEndian.PutUint32(x.Data[4*(i*small.T+j):], math.Float32bits(v))
	})
}

// TestReadWeightsErrors: each file of step 4's list is refused with an error
// that names its tensor.
func TestReadWeightsErrors(t *testing.T) {
	d, n := small.D, small.T
	for _, tt := range []struct {
		name string
		edit func([]safetest.Tensor) []safetest.Tensor
		want string
	}{
		{"no wte", without("wte.weight"), "no wte.weight"},
		{"no bias of Fc₁", without("h.1.mlp.c_fc.bias"), "no h.1.mlp.c_fc.bias"},
		{"no LN_f bias", without("ln_f.bias"), "no ln_f.bias"},
		{"no mask", without("h.1.attn.bias"), "no h.1.attn.bias"},
		{"an untied head", with(gpt2test.F32("lm_head.weight", []int{small.V, d}, make([]float32, small.V*d))),
			"lm_head.weight is neither a parameter nor a mask of a model at L = 2"},
		{"an older conversion's masked_bias", with(gpt2test.F32("h.0.attn.masked_bias", nil, []float32{-1e4})),
			"h.0.attn.masked_bias is neither"},
		{"an older conversion's prefix", edit("wte.weight", func(x *safetest.Tensor) { x.Name = "transformer.wte.weight" }),
			"transformer.wte.weight is neither"},
		{"a third block", with(gpt2test.F32("h.2.ln_1.weight", []int{d}, make([]float32, d))), "h.2.ln_1.weight is neither"},
		{"c_attn as torch's Linear stores it", edit("h.0.attn.c_attn.weight", func(x *safetest.Tensor) { x.Shape = []int{3 * d, d} }),
			"h.0.attn.c_attn.weight has the shape [96 32], want [32 96]"},
		{"a bias as a row", edit("h.1.attn.c_proj.bias", func(x *safetest.Tensor) { x.Shape = []int{1, d} }),
			"h.1.attn.c_proj.bias has the shape [1 32], want [32]"},
		{"a mask of T×T", edit("h.0.attn.bias", func(x *safetest.Tensor) { x.Shape = []int{n, n} }),
			"h.0.attn.bias has the shape [16 16], want [1 1 16 16]"},
		{"a parameter of F16", edit("ln_f.weight", func(x *safetest.Tensor) { x.DType, x.Data = "F16", x.Data[:2*d] }),
			`"ln_f.weight" is F16, not F32`},
		{"a mask of F16", edit("h.1.attn.bias", func(x *safetest.Tensor) { x.DType, x.Data = "F16", x.Data[:2*n*n] }),
			`"h.1.attn.bias" is F16, not F32`},
		{"a mask that sees the next id", entry("h.0.attn.bias", 3, 4, 1), "h.0.attn.bias[0, 0, 3, 4] = 1, want 0: not the causal mask"},
		{"a mask that hides an earlier id", entry("h.1.attn.bias", 5, 2, 0), "h.1.attn.bias[0, 0, 5, 2] = 0, want 1"},
		{"a mask that hides the first id itself", entry("h.0.attn.bias", 0, 0, 0), "h.0.attn.bias[0, 0, 0, 0] = 0, want 1"},
		{"a mask that hides the last id itself", entry("h.1.attn.bias", n-1, n-1, 0), "h.1.attn.bias[0, 0, 15, 15] = 0, want 1"},
		{"a mask with a NaN", entry("h.0.attn.bias", 7, 9, float32(math.NaN())), "h.0.attn.bias[0, 0, 7, 9] = NaN, want 0"},
	} {
		data := safetest.Encode(tt.edit(gpt2test.Tensors(gpt2test.Random(small, 1))), nil, 0)
		f, err := safetensors.Read(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		err = ReadWeights(f, gpt.New(small, tensor.NewRNG(2)))
		if err == nil || !strings.HasPrefix(err.Error(), "gpt2: ReadWeights: ") || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: ReadWeights = %v, want an error with %q", tt.name, err, tt.want)
		}
	}
}

// TestReadWeightsPanics: a model that no Config of ReadConfig gives, untied or
// with V < 256, is a programmer's error. V = 256 is not, and is refused by
// the shape of wte.
func TestReadWeightsPanics(t *testing.T) {
	data := safetest.Encode(gpt2test.Tensors(gpt2test.Random(small, 1)), nil, 0)
	f, err := safetensors.Read(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	untied, bytesOnly, fewer := small, small, small
	untied.Untied = true
	bytesOnly.V, fewer.V = 256, 255
	for _, c := range []gpt.Config{untied, fewer} {
		m := gpt.New(c, tensor.NewRNG(1))
		testutil.MustPanicWith(t, fmt.Sprintf("ReadWeights of %+v", c), "gpt2: ReadWeights: a model of", func() { _ = ReadWeights(f, m) })
	}
	err = ReadWeights(f, gpt.New(bytesOnly, tensor.NewRNG(1)))
	if err == nil || !strings.Contains(err.Error(), "wte.weight has the shape [300 32], want [256 32]") {
		t.Errorf("ReadWeights of V = 256 = %v, want the shape of wte refused", err)
	}
}

// configWith returns config.json of small, after edit.
func configWith(edit func(map[string]any)) string {
	keys := gpt2test.ConfigKeys(small)
	edit(keys)
	b, err := json.Marshal(keys)
	if err != nil {
		panic(err)
	}
	return string(b)
}

// TestReadConfig: config.json of small as GPT-2's file writes it, and with the
// changes that keep the forward pass: the keys of derivation 4 at their
// defaults, n_inner at 4d, the keys of training changed or gone, a key given
// twice with the right value last, and no merges at all.
func TestReadConfig(t *testing.T) {
	gpt2Keys := configWith(func(map[string]any) {})
	noMerges := small
	noMerges.V = 257
	for _, tt := range []struct {
		name, config string
		want         gpt.Config
	}{
		{"GPT-2's keys", gpt2Keys, small},
		{"the keys of derivation 4 at their defaults", configWith(func(k map[string]any) {
			k["scale_attn_weights"], k["scale_attn_by_inverse_layer_idx"] = true, false
			k["reorder_and_upcast_attn"], k["tie_word_embeddings"] = false, true
			k["add_cross_attention"], k["n_inner"] = false, nil
		}), small},
		{"n_inner at 4d", configWith(func(k map[string]any) { k["n_inner"] = 4 * small.D }), small},
		{"the keys of training changed or gone", configWith(func(k map[string]any) {
			k["attn_pdrop"], k["resid_pdrop"], k["bos_token_id"] = 0.5, "x", nil
			delete(k, "summary_type")
			delete(k, "architectures")
		}), small},
		{"n_head given twice, the right value last", `{"n_head": 5, ` + gpt2Keys[1:], small},
		{"no merges", configWith(func(k map[string]any) { k["vocab_size"], k["eos_token_id"] = 257, 256 }), noMerges},
	} {
		c, err := ReadConfig(strings.NewReader(tt.config))
		if err != nil || c != tt.want {
			t.Errorf("%s: ReadConfig = %+v, %v; want %+v", tt.name, c, err, tt.want)
		}
	}
}

// TestReadConfigErrors: each key of derivation 4 changed, each required key
// missing, values of other types, and shapes our model cannot take, each
// refused with an error that names its key.
func TestReadConfigErrors(t *testing.T) {
	set := func(key string, v any) string { return configWith(func(k map[string]any) { k[key] = v }) }
	del := func(key string) string { return configWith(func(k map[string]any) { delete(k, key) }) }
	for _, tt := range []struct{ config, want string }{
		{"", "unexpected end of JSON input"},
		{"[]", "cannot unmarshal array"},
		{"null", "no vocab_size"},
		{del("vocab_size"), "no vocab_size"},
		{del("n_positions"), "no n_positions"},
		{del("n_embd"), "no n_embd"},
		{del("n_head"), "no n_head"},
		{del("n_layer"), "no n_layer"},
		{del("model_type"), `no model_type, want "gpt2"`},
		{del("activation_function"), `no activation_function, want "gelu_new"`},
		{del("layer_norm_epsilon"), "no layer_norm_epsilon, want 1e-05"},
		{del("n_ctx"), "no n_ctx, want 16"},
		{del("eos_token_id"), "no eos_token_id, want 299"},
		{set("model_type", "gpt_neo"), `model_type = "gpt_neo", want "gpt2"`},
		{set("activation_function", "gelu"), `activation_function = "gelu", want "gelu_new"`},
		{set("layer_norm_epsilon", 1e-6), "layer_norm_epsilon = 0.000001, want 1e-05"},
		{set("n_ctx", 8), "n_ctx = 8, want 16"},
		{set("eos_token_id", 50_256), "eos_token_id = 50256, want 299"},
		{set("scale_attn_weights", false), "scale_attn_weights = false, want true"},
		{set("scale_attn_by_inverse_layer_idx", true), "scale_attn_by_inverse_layer_idx = true, want false"},
		{set("reorder_and_upcast_attn", true), "reorder_and_upcast_attn = true, want false"},
		{set("tie_word_embeddings", false), "tie_word_embeddings = false, want true"},
		{set("add_cross_attention", true), "add_cross_attention = true, want false"},
		{set("n_inner", 64), "n_inner = 64, want 128"},
		{set("vocab_size", "300"), `vocab_size = "300", of a type other than int`},
		{set("n_embd", 32.5), "n_embd = 32.5, of a type other than int"},
		{set("n_head", nil), "n_head = null, of a type other than int"},
		{set("model_type", nil), "model_type = null, of a type other than string"},
		{set("layer_norm_epsilon", "1e-05"), `layer_norm_epsilon = "1e-05", of a type other than float64`},
		{set("scale_attn_weights", nil), "scale_attn_weights = null, of a type other than bool"},
		{set("tie_word_embeddings", 1), "tie_word_embeddings = 1, of a type other than bool"},
		{set("n_inner", "128"), `n_inner = "128", of a type other than int`},
		{set("n_head", 5), "n_head and n_layer: heads = 5, want a divisor of emb = 32"},
		{set("n_layer", 0), "layers = 0"},
		{set("n_embd", 0), "emb = 0"},
		{set("vocab_size", 70_000), "V = 70000, want at most 65536"},
		{configWith(func(k map[string]any) { k["vocab_size"], k["eos_token_id"] = 256, 255 }),
			"vocab_size = 256, want at least 257: the 256 bytes and <|endoftext|>"},
	} {
		_, err := ReadConfig(strings.NewReader(tt.config))
		if err == nil || !strings.HasPrefix(err.Error(), "gpt2: ReadConfig: ") || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("ReadConfig(%.60s…) = %v, want an error with %q", tt.config, err, tt.want)
		}
	}
	boom := errors.New("boom")
	if _, err := ReadConfig(iotest.ErrReader(boom)); !errors.Is(err, boom) {
		t.Errorf("ReadConfig of a failing reader = %v, want %v", err, boom)
	}
}

// TestLoadErrors: a missing file, with os's error and the command that
// fetches the four; a file that cannot be opened for another reason, with
// os's error alone; a file that its reader refuses, with the reader's error; a
// tokenizer of another size than vocab_size. Every file that Load opened is
// closed, the error's too.
func TestLoadErrors(t *testing.T) {
	const command = " (run go run ./cmd/fetch gpt2-config gpt2-vocab gpt2-merges gpt2)"
	m := gpt2test.Random(small, 1)
	for _, name := range []string{"gpt2-config", "gpt2-vocab", "gpt2-merges", "gpt2"} {
		dir := gpt2test.Of(m).Write(t)
		if err := os.Remove(gpt2test.Path(dir, name)); err != nil {
			t.Fatal(err)
		}
		files := testutil.OpenFiles()
		got, tok, err := Load(dir)
		if got != nil || tok != nil || !errors.Is(err, fs.ErrNotExist) ||
			!strings.HasSuffix(fmt.Sprint(err), gpt2test.Path(dir, name)+": "+testutil.NoSuchFile+command) {
			t.Errorf("Load without %s = %v, %v, %v; want nil, nil and the error of opening it, with the command", name, got, tok, err)
		}
		if n := testutil.OpenFiles(); n != files {
			t.Errorf("Load without %s: %d files open after, %d before", name, n, files)
		}
	}
	dir := gpt2test.Of(m).Write(t)
	unreadable := testutil.Unreadable(t, gpt2test.Path(dir, "gpt2-merges"))
	files := testutil.OpenFiles()
	if got, tok, err := Load(dir); unreadable && (got != nil || tok != nil || !errors.Is(err, fs.ErrPermission) || strings.Contains(fmt.Sprint(err), "cmd/fetch")) {
		t.Errorf("Load of an unreadable merges.txt = %v, %v, %v; want nil, nil and the error of opening it alone", got, tok, err)
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("Load of an unreadable merges.txt: %d files open after, %d before", n, files)
	}
	for _, tt := range []struct {
		name string
		edit func(*gpt2test.Files)
		want string
	}{
		{"config.json refused", func(f *gpt2test.Files) { f.Config["n_ctx"] = 8 }, "gpt2: ReadConfig: n_ctx = 8"},
		{"merges.txt refused", func(f *gpt2test.Files) { f.Merges = nil }, "tokenizer: ReadGPT2: merges.txt"},
		{"a tokenizer of V − 1 ids", func(f *gpt2test.Files) { f.Vocab, f.Merges = gpt2test.TokenizerFiles(small.V - 1) },
			"gpt2: Load: a tokenizer of 299 ids, and vocab_size = 300"},
		{"weights safetensors refuses", func(f *gpt2test.Files) { f.Tensors[0].DType = "F31" }, "safetensors: "},
		{"weights of more blocks than config.json's", func(f *gpt2test.Files) { f.Config["n_layer"] = 1 },
			"gpt2: ReadWeights: h.1.attn.bias is neither a parameter nor a mask of a model at L = 1"},
	} {
		f := gpt2test.Of(m)
		tt.edit(&f)
		dir := f.Write(t)
		files := testutil.OpenFiles()
		got, tok, err := Load(dir)
		if got != nil || tok != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Load = %v, %v, %v; want nil, nil and an error with %q", tt.name, got, tok, err, tt.want)
		}
		if n := testutil.OpenFiles(); n != files {
			t.Errorf("%s: %d files open after Load, %d before", tt.name, n, files)
		}
	}
}
