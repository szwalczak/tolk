package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
)

// smallGPT2 is the shape of the random GPT that the tests write as GPT-2's
// files: gpt2's small, V = 300, the 256 bytes, 43 merges of a's and
// <|endoftext|> at 299.
var smallGPT2 = gpt.Config{V: 300, T: 16, D: 32, Heads: 4, L: 2}

// gpt2Dir writes a random GPT of smallGPT2's shape as GPT-2's files into a new
// directory (gpt2test), and returns the directory, and the model and the
// tokenizer that gpt2.Load reads from it.
//
// The model writes <|endoftext|> about once in 9 ids (443 of 4,000 plain draws),
// so that a few ids show a sample that ends: its row of the table, and so of
// the head, is half of LN_f's bias b. Each row of Y = g ⊙ x̂ + b has the mean b,
// with |b|² ≈ 8 at d = 32 and entries of N(0, 1/4), so the logit of
// <|endoftext|> is about 4, where the others spread with a σ of about 2.
func gpt2Dir(t *testing.T) (string, *gpt.Model, *tokenizer.BPE) {
	t.Helper()
	src := gpt2test.Random(smallGPT2, 1)
	d, eot := smallGPT2.D, smallGPT2.V-1
	for i, b := range src.Norm.(*nn.LayerNorm).Bias.W.Data {
		src.Tok.Table.W.Data[eot*d+i] = b / 2
	}
	dir := gpt2test.Of(src).Write(t)
	m, tok, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	return dir, m, tok
}

// gpt2Parsed returns the config of the flags args after -gpt2 -data dir.
func gpt2Parsed(t *testing.T, dir string, args ...string) config {
	t.Helper()
	cfg, err := parse(append([]string{"-gpt2", "-data", dir}, args...))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// drawnText returns what run prints after its first line for the one sample of
// m that continues start, the ids of the text prompt: the setting, the prompt,
// "▸", the text of Generate's first n ids with the seed and s, cut before the
// first id that ends reports if ends is not nil, and the last line. It returns
// the n ids drawn too, and whether one of them ended the sample.
func drawnText(t *testing.T, m *gpt.Model, tok tokenizer.Tokenizer, s nn.Sampler, seed uint64, n int, ends func(uint16) bool,
	prompt string, start []uint16) (out string, drawn []uint16, ended bool) {
	t.Helper()
	drawn = nn.Take(m.Generate(tensor.NewRNG(seed), start, &s), n)
	kept, until := drawn, ""
	if ends != nil {
		until = ", to the first <|endoftext|>"
		if i := slices.IndexFunc(drawn, ends); i >= 0 {
			kept, ended = drawn[:i], true
		}
	}
	k, how := len(kept), ""
	if ended {
		k, how = k+1, ", ended by <|endoftext|>"
	}
	return fmt.Sprintf("%v, seed %d, at most %d tokens by Generate%s:\n%s▸%s\n%d tokens drawn by Generate%s\n",
		&s, seed, n, until, prompt, decoded(t, tok, kept), k, how), drawn, ended
}

// TestRunGPT2 (D10 of tasks/10-gpt2.md): -gpt2 samples the model that gpt2.Load
// reads from -data. The first line names the file of the weights and the
// shape. A prompt is its ids as GPT-2's tokenizer encodes them, with nothing
// in front and no padding, and an empty prompt is <|endoftext|> alone. The
// sample is Generate's ids with the seed, n and sampler of the flags, and with
// -stop, the default, it ends at the first <|endoftext|>, which it counts and
// does not print. Each flag of the base changed alone changes its text, but n,
// which cuts it.
func TestRunGPT2(t *testing.T) {
	dir, m, tok := gpt2Dir(t)
	eot := uint16(smallGPT2.V - 1)
	head := fmt.Sprintf("%s: GPT-2, T = 16, d = 32, h = 4, L = 2, V = 300: %d parameters\n",
		filepath.Join(dir, "gpt2-124m.safetensors"), m.NumParams())
	plain := nn.Sampler{Temp: 1, TopP: 1}
	base := []string{"-prompt", "aaa b", "-seed", "7", "-n", "30", "-stop=false"}
	and := func(args ...string) []string { return slices.Concat(base, args) }
	var baseText string
	endings := map[bool]int{}
	for _, tt := range []struct {
		name   string
		args   []string
		s      nn.Sampler
		seed   uint64
		n      int
		stop   bool
		prompt string
		start  []uint16
	}{
		{"base", base, plain, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"temp", and("-temp", "0.5"), nn.Sampler{Temp: 0.5, TopP: 1}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"topk", and("-topk", "3"), nn.Sampler{Temp: 1, TopK: 3, TopP: 1}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"topp", and("-topp", "0.9"), nn.Sampler{Temp: 1, TopP: 0.9}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"greedy", and("-temp", "0"), nn.Sampler{TopP: 1}, 7, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"seed", and("-seed", "8"), plain, 8, 30, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"prompt", and("-prompt", `a\naa`), plain, 7, 30, false, "a\naa", []uint16{'a', '\n', 256}},
		{"empty prompt", and("-prompt", ""), plain, 7, 30, false, "", []uint16{eot}},
		{"prompt <|endoftext|>", and("-prompt", "<|endoftext|>"), plain, 7, 30, false, "<|endoftext|>",
			[]uint16{'<', '|', 'e', 'n', 'd', 'o', 'f', 't', 'e', 'x', 't', '|', '>'}},
		{"n", and("-n", "20"), plain, 7, 20, false, "aaa b", []uint16{257, ' ', 'b'}},
		{"defaults", nil, plain, 1, 400, true, "", []uint16{eot}},
		{"a setting that stops", []string{"-prompt", "aaa b", "-temp", "0.5", "-topk", "3", "-topp", "0.9", "-seed", "7"},
			nn.Sampler{Temp: 0.5, TopK: 3, TopP: 0.9}, 7, 400, true, "aaa b", []uint16{257, ' ', 'b'}},
		{"a short n", []string{"-n", "3", "-seed", "2"}, plain, 2, 3, true, "", []uint16{eot}},
		{"n = 0", []string{"-n", "0"}, plain, 1, 0, true, "", []uint16{eot}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := output(t, gpt2Parsed(t, dir, tt.args...))
			var ends func(uint16) bool
			if tt.stop {
				ends = func(id uint16) bool { return id == eot }
			}
			sample, drawn, ended := drawnText(t, m, tok, tt.s, tt.seed, tt.n, ends, tt.prompt, tt.start)
			if want := head + sample; out != want {
				t.Errorf("the output\n%s\nwant\n%s", out, want)
			}
			endings[ended]++
			text, _ := parts(t, out)
			switch {
			case tt.name == "base":
				baseText = text
				if !slices.Contains(drawn, eot) {
					t.Errorf("without -stop, the 30 ids %v hold no <|endoftext|> to run past", drawn)
				}
			case tt.name == "n":
				if !strings.HasPrefix(baseText, text) || text == baseText {
					t.Errorf("a smaller n gives %q, want a part of %q", text, baseText)
				}
			case !tt.stop && text == baseText:
				t.Errorf("-%s changes nothing of the text %q", tt.name, text)
			}
		})
	}
	if endings[true] == 0 || endings[false] == 0 {
		t.Errorf("%d samples ended and %d did not; the test needs both", endings[true], endings[false])
	}
}

// gpt2CorpusDir returns gpt2Dir's directory, model and tokenizer, with what
// cmd/tokenize -gpt2 would write into its tokens/ by that tokenizer: the tests'
// tinystories (storyTexts), whose evaluation prompts writePrompts writes, and
// abText as shakespeare (D11 of tasks/10-gpt2.md).
func gpt2CorpusDir(t *testing.T) (string, *gpt.Model, *tokenizer.BPE) {
	t.Helper()
	dir, m, tok := gpt2Dir(t)
	tokentest.Encoded(t, dir, "tinystories", recipe.GPT2Tokens, tok, storyTexts())
	tokentest.Encoded(t, dir, "shakespeare", recipe.GPT2Tokens, tok, dataset.Segments(abText, dataset.Chunk))
	writePrompts(t, dir)
	return dir, m, tok
}

// TestRunGPT2Corpus (step 9 of tasks/10-gpt2.md): with -corpus, GPT-2 takes the
// conventions of its corpus in GPT-2's tokens, as a checkpoint takes its own,
// and the first line names the corpus. On tinystories a prompt follows
// <|endoftext|>, which with -stop ends the sample. On shakespeare an empty
// prompt is a line break, and no id ends a sample, so an <|endoftext|> is
// printed as its name. -prompts continues tinystories' evaluation prompts as
// recipe.PrintContinuations prints Corpus.Continue's continuations, each
// prompt padded to one id.
func TestRunGPT2Corpus(t *testing.T) {
	dir, m, tok := gpt2CorpusDir(t)
	eot := uint16(smallGPT2.V - 1)
	head := func(corpus string) string {
		return fmt.Sprintf("%s: GPT-2 on %s, T = 16, d = 32, h = 4, L = 2, V = 300: %d parameters\n",
			filepath.Join(dir, "gpt2-124m.safetensors"), corpus, m.NumParams())
	}
	isEnd := func(id uint16) bool { return id == eot }
	plain := nn.Sampler{Temp: 1, TopP: 1}
	for _, tt := range []struct {
		name, corpus string
		args         []string
		seed         uint64
		n            int
		ends         func(uint16) bool
		prompt       string
		start        []uint16
		ended        bool // the sample must end, so that the test reads the cut
		runsPast     bool // the output must print an <|endoftext|>, which ended nothing
	}{
		{"a story", "tinystories", []string{"-prompt", "Tom had", "-seed", "3"}, 3, 400, isEnd, "Tom had",
			[]uint16{eot, 'T', 'o', 'm', ' ', 'h', 'a', 'd'}, true, false},
		{"a story from nothing", "tinystories", []string{"-n", "30"}, 1, 30, isEnd, "", []uint16{eot}, false, false},
		{"a text", "shakespeare", []string{"-prompt", "aaa b", "-n", "40", "-seed", "7"}, 7, 40, nil, "aaa b",
			[]uint16{257, ' ', 'b'}, false, true},
		{"a text from nothing", "shakespeare", []string{"-n", "20"}, 1, 20, nil, "", []uint16{'\n'}, false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := output(t, gpt2Parsed(t, dir, append([]string{"-corpus", tt.corpus}, tt.args...)...))
			sample, drawn, ended := drawnText(t, m, tok, plain, tt.seed, tt.n, tt.ends, tt.prompt, tt.start)
			if want := head(tt.corpus) + sample; out != want {
				t.Errorf("the output\n%s\nwant\n%s", out, want)
			}
			if tt.ended && !ended {
				t.Errorf("the sample of %d ids did not end; the test needs one that does", len(drawn))
			}
			if tt.runsPast && !strings.Contains(out, "<|endoftext|>") {
				t.Errorf("the %d ids hold no <|endoftext|> to run past: %v", len(drawn), drawn)
			}
		})
	}

	c, err := recipe.LoadTokens(dir, "tinystories", recipe.GPT2Tokens)
	if err != nil {
		t.Fatal(err)
	}
	out := output(t, gpt2Parsed(t, dir, "-corpus", "tinystories", "-prompts", "-seeds", "2", "-topk", "5", "-n", "20"))
	if want := head("tinystories") + "temp 1 topk 5 topp 1, by Generate\n" + continued(t, c, m, 1, 20, 2, nn.Sampler{Temp: 1, TopK: 5, TopP: 1}); out != want {
		t.Errorf("-prompts: the output\n%s\nwant\n%s", out, want)
	}
}

// TestRunGPT2Cache: with -gpt2, -cache=false draws by Sample the ids that
// Generate draws while the text fits in T: after a prompt of 3 ids, the first
// T − 3 + 1 = 14, which with -stop end at the same <|endoftext|>. Its last line
// counts all n ids that Sample drew.
func TestRunGPT2Cache(t *testing.T) {
	dir, _, _ := gpt2Dir(t)
	ended := false
	for _, seed := range []string{"1", "2", "3", "4", "5", "6", "7", "8"} {
		for _, stop := range []string{"-stop=true", "-stop=false"} {
			args := []string{"-prompt", "aaa b", "-n", "14", "-seed", seed, stop}
			text, last := parts(t, output(t, gpt2Parsed(t, dir, args...)))
			stext, slast := parts(t, output(t, gpt2Parsed(t, dir, append(args, "-cache=false")...)))
			if text != stext || !strings.HasPrefix(slast, "14 tokens drawn by Sample") || strings.Contains(last, "ended") != strings.Contains(slast, "ended") {
				t.Errorf("seed %s, %s: by Generate %q, %q; by Sample %q, %q", seed, stop, text, last, stext, slast)
			}
			ended = ended || strings.Contains(slast, "ended")
		}
	}
	if !ended {
		t.Error("no sample ended within T; the test needs one")
	}
}

// TestRunGPT2Errors: -gpt2 with -ckpt, -prompts with -gpt2 and no -corpus, and
// -corpus without -gpt2, are refused before anything loads, here from a
// directory that does not exist. So are, each before anything is printed, a
// missing file of GPT-2's, with the command that fetches it, a file that
// gpt2.Load refuses, with its error, a corpus without its files in GPT-2's
// tokens and one that another tokenizer cut, each with the command that writes
// them, and -prompts on a corpus without evaluation prompts. A failed write is
// run's error.
func TestRunGPT2Errors(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	for _, tt := range []struct {
		args []string
		want string
	}{
		{[]string{"-ckpt", "a.ckpt"}, "-ckpt with -gpt2"},
		{[]string{"-prompts"}, "-prompts with -gpt2 and no -corpus"},
		{[]string{"-gpt2=false", "-ckpt", "a.ckpt", "-corpus", "tinystories"}, "-corpus without -gpt2"},
		{[]string{"-gpt2=false"}, "no -ckpt: want the checkpoint of a model, as cmd/train -save writes it, or -gpt2"},
	} {
		var b strings.Builder
		err := run(&b, gpt2Parsed(t, missing, tt.args...))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%v: run = %v, and printed %q; want an error containing %q", tt.args, err, b.String(), tt.want)
		}
	}
	if _, err := os.Stat(missing); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a refused run made %s: %v", missing, err)
	}

	refused := gpt2test.Of(gpt2test.Random(smallGPT2, 1))
	refused.Config["n_ctx"] = 8
	dir, _, _ := gpt2CorpusDir(t)
	alone, _, _ := gpt2Dir(t)
	other, _, _ := gpt2Dir(t)
	words := tokenizer.NewWords(tokenizer.SplitGPT2)
	words.Add(abText, 1)
	bpe, _, err := tokenizer.TrainBPE(words, 2)
	if err != nil {
		t.Fatal(err)
	}
	tokentest.Encoded(t, other, "shakespeare", recipe.GPT2Tokens, bpe, dataset.Segments(abText, dataset.Chunk))
	for _, tt := range []struct {
		name, dir string
		args      []string
		want      string
	}{
		{"no files", t.TempDir(), nil, "gpt2-config.json: " + testutil.NoSuchFile + " (run go run ./cmd/fetch gpt2-config gpt2-vocab gpt2-merges gpt2)"},
		{"a file refused", refused.Write(t), nil, "gpt2: ReadConfig: n_ctx = 8, want 16"},
		{"no corpus", alone, []string{"-corpus", "tinystories"}, "(run go run ./cmd/tokenize -corpus tinystories -gpt2 -out data/tokens)"},
		{"another tokenizer", other, []string{"-corpus", "shakespeare"},
			"the tokens of shakespeare-gpt2 were cut by another tokenizer than GPT-2's in " + other +
				" (run go run ./cmd/tokenize -corpus shakespeare -gpt2 -out data/tokens)"},
		{"no prompts", dir, []string{"-corpus", "shakespeare", "-prompts"}, "-prompts: shakespeare has no evaluation prompts"},
	} {
		var b strings.Builder
		err := run(&b, gpt2Parsed(t, tt.dir, tt.args...))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%s: run = %v, and printed %q; want an error containing %q", tt.name, err, b.String(), tt.want)
		}
	}

	for _, args := range [][]string{nil, {"-cache=false"}, {"-corpus", "tinystories", "-prompts"}} {
		for n := range 4 {
			if err := run(&testutil.FailAfter{N: n}, gpt2Parsed(t, dir, args...)); !errors.Is(err, testutil.ErrWrite) {
				t.Errorf("%v, a write that fails after %d: run = %v", args, n, err)
			}
		}
	}
	if err := run(io.Discard, gpt2Parsed(t, dir)); err != nil {
		t.Errorf("a writer that works: %v", err)
	}
}
