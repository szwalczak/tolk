package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// storiesV is the V of the tokenizer of the stories that the tests write.
const storiesV = 300

// abText is 4,000 lines "ąb", as cmd/train's tests have it: a corpus of
// characters, V = 3, and of bytes, whose "ą" is two.
var abText = strings.Repeat("ąb\n", 4000)

// tinyGPT is a GPT of T = 8 on the corpus name at the vocabulary v, trained
// for steps steps.
func tinyGPT(name string, v, steps int) recipe.Recipe {
	r := recipe.Phase7()
	r.Corpus, r.Vocab, r.Context, r.Emb, r.Heads, r.Layers = name, v, 8, 16, 2, 1
	r.Batch, r.Steps, r.Warmup, r.Every, r.Eval = 8, steps, min(steps/10, 30), max(steps/3, 1), 100
	return r
}

// storiesDir writes a corpus of tinystories into a new directory, with the file
// of its two evaluation prompts (writePrompts), and returns it.
func storiesDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	tokentest.Stories(t, dir, "tinystories", storyTexts(), storiesV)
	writePrompts(t, dir)
	return dir
}

// storyTexts returns the stories of the tests' tinystories: "Tom had k." for
// k = 0 … 27,929, 300 more than its valid file has.
func storyTexts() []string {
	stories := make([]string, dataset.TinyStoriesValid+300)
	for k := range stories {
		stories[k] = fmt.Sprintf("Tom had %d.", k)
	}
	return stories
}

// writePrompts writes into dir the file of the two evaluation prompts of
// tinystories, "Tom had" and "Lily\n\nhad".
func writePrompts(t *testing.T, dir string) {
	t.Helper()
	src, _ := fetch.Lookup("tinystories-prompts")
	if err := os.WriteFile(filepath.Join(dir, src.File), []byte("---\n- |-\n  Tom had\n- |-\n  Lily\n\n  had"), 0o644); err != nil {
		t.Fatal(err)
	}
}

// checkpoint trains r on its corpus in dir and returns the file of the
// checkpoint at its last point, as cmd/train -save writes it.
func checkpoint(t *testing.T, r recipe.Recipe, dir string) string {
	t.Helper()
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x, path := recipe.New(r, c), filepath.Join(t.TempDir(), "run.ckpt")
	x.TC.Save = func(st trainer.State) error { return x.WriteCheckpoint(path, st) }
	trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	return path
}

// resumed returns the run of the checkpoint ckpt on its corpus in dir.
func resumed(t *testing.T, ckpt, dir string) (*recipe.Run, *recipe.Corpus) {
	t.Helper()
	x, c, err := recipe.Resume(ckpt, dir)
	if err != nil {
		t.Fatal(err)
	}
	return x, c
}

// parsed returns the config of the flags args after -ckpt ckpt -data dir.
func parsed(t *testing.T, ckpt, dir string, args ...string) config {
	t.Helper()
	cfg, err := parse(append([]string{"-ckpt", ckpt, "-data", dir}, args...))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return b.String()
}

// decoded returns the text of ids in the vocabulary of tok, with U+FFFD where
// it is not UTF-8.
func decoded(t *testing.T, tok tokenizer.Tokenizer, ids []uint16) string {
	t.Helper()
	text, err := tok.Decode(dataset.Ints(ids))
	if err != nil {
		t.Fatal(err)
	}
	return strings.ToValidUTF8(text, "\uFFFD")
}

// header returns the first line of run's output on the checkpoint ckpt.
func header(ckpt string, x *recipe.Run, c *recipe.Corpus) string {
	log := x.TC.From.Log
	return fmt.Sprintf("%s: %s on %s at step %d, %s: %d parameters\n",
		ckpt, strings.ToUpper(x.Recipe.Model), c.Name, log[len(log)-1].Step, x.Recipe.Shape(), x.Model.NumParams())
}

// parts returns the text of a sample that run printed, between "▸" and the
// last line, and that line.
func parts(t *testing.T, out string) (text, last string) {
	t.Helper()
	_, body, ok := strings.Cut(out, "▸")
	i := strings.LastIndex(strings.TrimSuffix(body, "\n"), "\n")
	if !ok || i < 0 {
		t.Fatalf("no sample in\n%s", out)
	}
	return body[:i], strings.TrimSuffix(body[i+1:], "\n")
}

// TestParse: every flag reaches the config, -temp, -topk and -topp its
// sampler, and -n says that it was given, even at its default; with none the
// config is D13's defaults: the sample of 400 ids with the seed 1 after an
// empty prompt, plain, stopped at <|endoftext|>, through the cache. -h gives
// flag.ErrHelp, and an unknown flag an error.
func TestParse(t *testing.T) {
	cfg, err := parse([]string{"-ckpt", "a.ckpt", "-data", "d", "-gpt2", "-corpus", "tinystories", "-prompt", `Tom\n`, "-chat", `Hi\n`, "-talk", "-n", "7", "-seed", "9",
		"-temp", "0.5", "-topk", "3", "-topp", "0.9", "-stop=false", "-cache=false", "-prompts", "-seeds", "4"})
	want := config{ckpt: "a.ckpt", data: "d", gpt2: true, corpus: "tinystories", prompt: `Tom\n`, chat: `Hi\n`, talk: true, n: 7, nSet: true, seed: 9,
		sampler: nn.Sampler{Temp: 0.5, TopK: 3, TopP: 0.9}, prompts: true, seeds: 4}
	if err != nil || fmt.Sprintf("%+v", cfg) != fmt.Sprintf("%+v", want) {
		t.Errorf("parse = %+v, %v\nwant %+v", cfg, err, want)
	}
	cfg, err = parse(nil)
	want = config{data: "data", n: 400, seed: 1, sampler: *nn.Plain(), stop: true, cache: true, seeds: 1}
	if err != nil || fmt.Sprintf("%+v", cfg) != fmt.Sprintf("%+v", want) {
		t.Errorf("the defaults: %+v, %v\nwant %+v", cfg, err, want)
	}
	stderr := os.Stderr // the flag package writes the usage there
	os.Stderr, _ = os.Open(os.DevNull)
	defer func() { os.Stderr = stderr }()
	if cfg, err := parse([]string{"-n", "400"}); err != nil || !cfg.nSet || cfg.n != 400 {
		t.Errorf("-n 400, the default: n = %d, given %v, %v", cfg.n, cfg.nSet, err)
	}
	if _, err := parse([]string{"-h"}); !errors.Is(err, flag.ErrHelp) {
		t.Errorf("-h: %v", err)
	}
	if _, err := parse([]string{"-top", "3"}); err == nil {
		t.Error("an unknown flag: no error")
	}
}

// TestRun (D13 of tasks/09-inference.md): a sample of the model of a
// checkpoint of stories is Corpus.Continue's ids with the seed, n and sampler
// of the flags, after the prompt and <|endoftext|>, or without -stop the first
// n ids of Generate. The output is the checkpoint's line, the setting, the
// prompt, "▸" and the text, and the line of the ids drawn; a sample that ends
// counts its <|endoftext|> and does not print it. Each flag reaches the
// sampler: each of the base's flags changed alone changes its text, but n,
// which cuts it.
func TestRun(t *testing.T) {
	dir := storiesDir(t)
	ckpt := checkpoint(t, tinyGPT("tinystories", storiesV, 300), dir)
	x, c := resumed(t, ckpt, dir)
	plain := nn.Sampler{Temp: 1, TopP: 1}
	base := []string{"-seed", "7", "-n", "30", "-stop=false"} // several stories, so that a setting changes some id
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
	}{
		{"base", base, plain, 7, 30, false, ""},
		{"temp", and("-temp", "0.5"), nn.Sampler{Temp: 0.5, TopP: 1}, 7, 30, false, ""},
		{"topk", and("-topk", "3"), nn.Sampler{Temp: 1, TopK: 3, TopP: 1}, 7, 30, false, ""},
		{"topp", and("-topp", "0.9"), nn.Sampler{Temp: 1, TopP: 0.9}, 7, 30, false, ""},
		{"greedy", and("-temp", "0"), nn.Sampler{TopP: 1}, 7, 30, false, ""},
		{"seed", and("-seed", "8"), plain, 8, 30, false, ""},
		{"prompt", and("-prompt", `Tom\nhad`), plain, 7, 30, false, "Tom\nhad"},
		{"n", and("-n", "20"), plain, 7, 20, false, ""},
		{"defaults", nil, plain, 1, 400, true, ""},
		{"a setting that stops", []string{"-temp", "0.5", "-topk", "3", "-topp", "0.9", "-seed", "7"},
			nn.Sampler{Temp: 0.5, TopK: 3, TopP: 0.9}, 7, 400, true, ""},
		{"a short n", []string{"-n", "3", "-seed", "2"}, plain, 2, 3, true, ""},
		{"n = 0", []string{"-n", "0"}, plain, 1, 0, true, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := output(t, parsed(t, ckpt, dir, tt.args...))
			start, err := c.Prompt(tt.prompt, 1)
			if err != nil {
				t.Fatal(err)
			}
			ids, ended := c.Continue(x.Model, tensor.NewRNG(tt.seed), start, tt.n, &tt.s)
			until := ", to the first <|endoftext|>"
			if !tt.stop {
				ids, ended, until = nn.Take(x.Model.Generate(tensor.NewRNG(tt.seed), start, &tt.s), tt.n), false, ""
			}
			drawn, how := len(ids), ""
			if ended {
				drawn, how = drawn+1, ", ended by <|endoftext|>"
			}
			want := header(ckpt, x, c) + fmt.Sprintf("%v, seed %d, at most %d tokens by Generate%s:\n%s▸%s\n%d tokens drawn by Generate%s\n",
				&tt.s, tt.seed, tt.n, until, tt.prompt, decoded(t, c.Tok, ids), drawn, how)
			if out != want {
				t.Errorf("the output\n%s\nwant\n%s", out, want)
			}
			endings[ended]++
			text, _ := parts(t, out)
			switch {
			case tt.name == "base":
				baseText = text
				if !strings.Contains(text, "<|endoftext|>Tom") {
					t.Errorf("without -stop, the text of 30 ids runs into no other story: %q", text)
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

// TestRunCache: -cache=false draws by Sample the ids that Generate draws while
// the text fits in T, here the first T after a prompt of one id, which with
// -stop end at the same <|endoftext|>; its last line counts all n ids that
// Sample drew. On an MLP, whose Sample is its Generate, they are the same at
// any length, and a prompt is padded to its context.
func TestRunCache(t *testing.T) {
	dir := storiesDir(t)
	ckpt := checkpoint(t, tinyGPT("tinystories", storiesV, 300), dir)
	ended := false
	for _, seed := range []string{"1", "2", "3", "4", "5", "6"} {
		for _, stop := range []string{"-stop=true", "-stop=false"} {
			cached := output(t, parsed(t, ckpt, dir, "-n", "8", "-seed", seed, stop))
			sampled := output(t, parsed(t, ckpt, dir, "-n", "8", "-seed", seed, stop, "-cache=false"))
			text, last := parts(t, cached)
			stext, slast := parts(t, sampled)
			if text != stext || !strings.HasPrefix(slast, "8 tokens drawn by Sample") || strings.Contains(last, "ended") != strings.Contains(slast, "ended") {
				t.Errorf("seed %s, %s: by Generate %q, %q; by Sample %q, %q", seed, stop, text, last, stext, slast)
			}
			ended = ended || strings.Contains(slast, "ended")
		}
	}
	if !ended {
		t.Error("no sample ended within T; the test needs one")
	}

	chars := testutil.CorpusDir(t, abText)
	r := recipe.Phase4()
	r.Context, r.Emb, r.Hidden, r.Steps, r.Every, r.Batch = 3, 4, 16, 40, 20, 16
	mlpCkpt := checkpoint(t, r, chars)
	x, c := resumed(t, mlpCkpt, chars)
	cached := output(t, parsed(t, mlpCkpt, chars, "-prompt", "ą", "-n", "60", "-temp", "2"))
	sampled := output(t, parsed(t, mlpCkpt, chars, "-prompt", "ą", "-n", "60", "-temp", "2", "-cache=false"))
	start, err := c.Prompt("ą", r.Context)
	if err != nil {
		t.Fatal(err)
	}
	ids, _ := c.Continue(x.Model, tensor.NewRNG(1), start, 60, &nn.Sampler{Temp: 2, TopP: 1})
	want := header(mlpCkpt, x, c) + fmt.Sprintf("temp 2 topk 0 topp 1, seed 1, at most 60 characters by Generate:\ną▸%s\n60 characters drawn by Generate\n",
		decoded(t, c.Tok, ids))
	if cached != want || strings.Replace(sampled, "Sample", "Generate", 2) != want {
		t.Errorf("an MLP: by Generate\n%s\nby Sample\n%s\nwant\n%s", cached, sampled, want)
	}
}

// writes is an io.Writer that keeps each write apart.
type writes []string

func (w *writes) Write(p []byte) (int, error) {
	*w = append(*w, string(p))
	return len(p), nil
}

// TestRunStream (D13): on a tokenizer of bytes, whose barely trained model
// draws a character in two ids and bytes that are not UTF-8, every write of
// the text is UTF-8, a character written whole once its second id arrives, and
// the text is that of the ids, U+FFFD where it is not UTF-8. A sample that -n
// ends after the first byte of a character ends with U+FFFD.
func TestRunStream(t *testing.T) {
	dir := t.TempDir()
	tokentest.Files(t, dir, abText, 258)
	r := tinyGPT("shakespeare", 258, 3)
	ckpt := checkpoint(t, r, dir)
	x, c := resumed(t, ckpt, dir)
	var w writes
	if err := run(&w, parsed(t, ckpt, dir)); err != nil {
		t.Fatal(err)
	}
	start, err := c.Prompt("", 1)
	if err != nil {
		t.Fatal(err)
	}
	ids, _ := c.Continue(x.Model, tensor.NewRNG(1), start, 400, nil)
	piece := func(i int) string { s, _ := c.Tok.Decode([]int{int(ids[i])}); return s }
	split, cut := 0, 0 // characters of two bytes drawn as two ids; an n that ends the sample inside a character
	for i := 1; i < len(ids); i++ {
		first, second := piece(i-1), piece(i)
		if len(first) == 1 && len(second) == 1 && utf8.ValidString(first+second) && first[0] >= utf8.RuneSelf {
			split++
		}
		if cut == 0 && len(first) == 1 && first[0] < utf8.RuneSelf && len(second) == 1 && !utf8.FullRuneInString(second) {
			cut = i + 1 // after a whole character, the first byte of one
		}
	}
	if cut == 0 {
		t.Fatal("no first byte of a character after an ASCII one; the test needs one")
	}
	if text, _ := parts(t, output(t, parsed(t, ckpt, dir, "-n", fmt.Sprint(cut)))); text != decoded(t, c.Tok, ids[:cut]) || !strings.HasSuffix(text, "\uFFFD") {
		t.Errorf("-n %d: the text %q, want %q, which ends with U+FFFD", cut, text, decoded(t, c.Tok, ids[:cut]))
	}
	text, _ := parts(t, strings.Join(w, ""))
	at := slices.IndexFunc(w, func(s string) bool { return strings.HasSuffix(s, "▸") })
	for _, s := range w[at+1:] {
		if !utf8.ValidString(s) {
			t.Errorf("a write of the text is not UTF-8: %q", s)
		}
	}
	if want := decoded(t, c.Tok, ids); text != want || split == 0 || !strings.ContainsRune(text, utf8.RuneError) {
		t.Errorf("the text\n%q\nwant\n%q\nwith %d characters drawn in two ids and a U+FFFD; the test needs both", text, want, split)
	}
}

// continued returns what run prints after its first line with -prompts, of
// the model m on the corpus of stories c, whose evaluation prompts are
// writePrompts' two, each padded to pad ids, at -n n, -seeds k and the sampler
// s, through the cache, after the line of the setting: recipe.PrintContinuations
// of Corpus.Continue's continuations, and the last line, which counts the ids
// drawn, each <|endoftext|> included.
func continued(t *testing.T, c *recipe.Corpus, m recipe.Model, pad, n, k int, s nn.Sampler) string {
	t.Helper()
	drawn := 0
	cont := func(rng *tensor.RNG, start []uint16, n int) ([]uint16, bool) {
		ids, ended := c.Continue(m, rng, start, n, &s)
		drawn += len(ids)
		if ended {
			drawn++
		}
		return ids, ended
	}
	var b strings.Builder
	if err := c.PrintContinuations(cli.NewPrinter(&b), []string{"Tom had", "Lily\n\nhad"}, pad, n, k, cont); err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("%s\n%d tokens drawn by Generate\n", b.String(), drawn)
}

// TestRunPrompts (D13): -prompts -seeds 2 continues each evaluation prompt with
// the seeds 1 and 2, as recipe.PrintContinuations prints Continue's
// continuations at the flags' setting, and its last line counts the ids drawn,
// each <|endoftext|> included. With -cache=false at the defaults, its
// continuations are recipe.PrintPrompts', phase 8's report, to the byte.
func TestRunPrompts(t *testing.T) {
	dir := storiesDir(t)
	ckpt := checkpoint(t, tinyGPT("tinystories", storiesV, 300), dir)
	x, c := resumed(t, ckpt, dir)
	out := output(t, parsed(t, ckpt, dir, "-prompts", "-seeds", "2", "-topk", "5", "-n", "20"))
	want := header(ckpt, x, c) + "temp 1 topk 5 topp 1, by Generate\n" + continued(t, c, x.Model, 1, 20, 2, nn.Sampler{Temp: 1, TopK: 5, TopP: 1})
	if out != want {
		t.Errorf("the output\n%s\nwant\n%s", out, want)
	}
	for _, block := range []string{"\n1. seed 1, ", "\n1. seed 2, ", "\n2. seed 1, ", "\n2. seed 2, ", "the seeds 1 to 2", "of 4 ("} {
		if !strings.Contains(out, block) {
			t.Errorf("no %q in\n%s", block, out)
		}
	}

	out = output(t, parsed(t, ckpt, dir, "-prompts", "-cache=false"))
	var b strings.Builder
	log := x.TC.From.Log
	if err := x.PrintPrompts(cli.NewPrinter(&b), c, log[len(log)-1], []string{"Tom had", "Lily\n\nhad"}, recipe.ContinueIDs); err != nil {
		t.Fatal(err)
	}
	if want := header(ckpt, x, c) + "temp 1 topk 0 topp 1, by Sample\n" + b.String() + "\n800 tokens drawn by Sample\n"; out != want {
		t.Errorf("by Sample, the output\n%s\nwant\n%s", out, want)
	}
}

// clocked is an io.Writer whose every write moves the clock *now by a second,
// so that a time that counted printing would show it.
type clocked struct {
	strings.Builder
	now *time.Time
}

func (w *clocked) Write(p []byte) (int, error) {
	*w.now = w.now.Add(time.Second)
	return w.Builder.Write(p)
}

// TestRunClock: with a clock, the last line gives the prefill's time, then the
// time an id and the ids a second of the rest; by Sample the time an id of all
// it drew; with -prompts the time of the continuations, the prefills included.
// None counts printing. The test's clock moves k ms at its k-th reading, so
// that an id's time is 2k ms, the prefill's 2 ms, and a second at each write.
func TestRunClock(t *testing.T) {
	dir := storiesDir(t)
	ckpt := checkpoint(t, tinyGPT("tinystories", storiesV, 3), dir)
	for _, tt := range []struct {
		args []string
		want string
	}{
		// 2 ms, then 4 + 6 + 8 + 10 ms for 4 tokens
		{[]string{"-n", "5", "-stop=false"}, "\n5 tokens drawn by Generate: the prefill 2.000 ms, then 7.000 ms a token, 143 tokens a second\n"},
		{[]string{"-n", "2", "-stop=false"}, "\n2 tokens drawn by Generate: the prefill 2.000 ms, then 4.000 ms a token, 250 tokens a second\n"},
		{[]string{"-n", "1"}, "\n1 tokens drawn by Generate: the prefill 2.000 ms\n"},
		{[]string{"-n", "8", "-cache=false"}, "\n8 tokens drawn by Sample: 0.250 ms a token, 4000 tokens a second\n"},
		{[]string{"-n", "0"}, "\n0 tokens drawn by Generate\n"},
		// 2 + 4 ms for 2 continuations of 2 tokens
		{[]string{"-n", "2", "-prompts", "-cache=false"}, "\n4 tokens drawn by Sample in 0.01 s: 1.500 ms a token, 667 tokens a second\n"},
		{[]string{"-n", "0", "-prompts"}, "\n0 tokens drawn by Generate\n"},
	} {
		cfg := parsed(t, ckpt, dir, tt.args...)
		now, k := time.Unix(0, 0), 0
		cfg.clock = func() time.Time { k++; now = now.Add(time.Duration(k) * time.Millisecond); return now }
		w := &clocked{now: &now}
		if err := run(w, cfg); err != nil {
			t.Fatalf("%v: %v", tt.args, err)
		}
		if out := w.String(); !strings.HasSuffix(out, tt.want) {
			t.Errorf("%v: the output\n%s\nwant it to end with %q", tt.args, out, tt.want)
		}
	}
}

// TestRunErrors: a bad flag is refused before anything loads, here from a
// checkpoint and a directory that do not exist; so are a checkpoint that does
// not exist, a corpus missing from the data, a model that diverged, a prompt
// that the vocabulary cannot encode and -prompts on a corpus without
// evaluation prompts, each before anything is printed. A failed write is run's
// error.
func TestRunErrors(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	for _, tt := range []struct {
		args []string
		want string
	}{
		{[]string{"-ckpt", ""}, "no -ckpt"},
		{[]string{"-temp", "-1"}, "temp = -1, want a finite τ ≥ 0"},
		{[]string{"-temp", "NaN"}, "temp = NaN"},
		{[]string{"-topk", "-1"}, "topk = -1, want ≥ 0"},
		{[]string{"-topp", "0"}, "topp = 0, want 0 < p ≤ 1"},
		{[]string{"-topp", "1.5"}, "topp = 1.5"},
		{[]string{"-n", "-1"}, "n = -1, want ≥ 0"},
		{[]string{"-prompts", "-seeds", "0"}, "seeds = 0, want ≥ 1"},
		{[]string{"-seeds", "2"}, "seeds = 2 without -prompts"},
		{[]string{"-prompts", "-prompt", "Tom"}, "-prompt with -prompts"},
		{[]string{"-prompts", "-seed", "2"}, "seed = 2 with -prompts"},
		{[]string{"-prompts", "-stop=false"}, "-stop=false with -prompts"},
		{[]string{"-ckpt", "", "-gpt2", "-chat", "Hi"}, "-chat or -talk with -gpt2: GPT-2 has no chat template"},
		{[]string{"-chat", "Hi", "-prompt", "Tom"}, "-prompt with -chat"},
		{[]string{"-chat", "Hi", "-prompts"}, "-prompts with -chat"},
		{[]string{"-ckpt", "", "-gpt2", "-talk"}, "-chat or -talk with -gpt2: GPT-2 has no chat template"},
		{[]string{"-talk", "-chat", "Hi"}, "-talk with -chat, -prompt or -prompts"},
		{[]string{"-talk", "-prompt", "Tom"}, "-talk with -chat, -prompt or -prompts"},
		{[]string{"-talk", "-prompts"}, "-talk with -chat, -prompt or -prompts"},
		{[]string{"-talk", "-n", "400"}, "-talk with -n, -stop=false or -cache=false"},
		{[]string{"-talk", "-stop=false"}, "-talk with -n, -stop=false or -cache=false"},
		{[]string{"-talk", "-cache=false"}, "-talk with -n, -stop=false or -cache=false"},
	} {
		var b strings.Builder
		err := run(&b, parsed(t, missing, missing, tt.args...))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%v: run = %v, and printed %q; want an error containing %q", tt.args, err, b.String(), tt.want)
		}
	}

	stories := storiesDir(t)
	ckpt := checkpoint(t, tinyGPT("tinystories", storiesV, 3), stories)
	chars := testutil.CorpusDir(t, abText)
	charCkpt := checkpoint(t, tinyGPT("shakespeare", 0, 3), chars)
	r := tinyGPT("shakespeare", 0, 3)
	c, err := recipe.Load(chars, r)
	if err != nil {
		t.Fatal(err)
	}
	x, rng := recipe.New(r, c), tensor.NewRNG(1)
	state, _ := rng.MarshalBinary()
	diverged := filepath.Join(t.TempDir(), "diverged.ckpt")
	if err := x.WriteCheckpoint(diverged, trainer.State{RNG: state, Log: []trainer.Point{{Batch: 1, Train: 1, Val: math.NaN()}}}); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, ckpt, data string
		args             []string
		want             string
	}{
		{"no checkpoint", missing, stories, nil, "missing: " + testutil.NoSuchFile},
		{"no corpus", ckpt, t.TempDir(), nil, "(run go run ./cmd/tokenize -corpus tinystories"},
		{"diverged", diverged, chars, nil, "diverged.ckpt: the model diverged at step 0"},
		{"prompt", charCkpt, chars, []string{"-prompt", "x"}, `prompt "x"`},
		{"prompts", charCkpt, chars, []string{"-prompts"}, "-prompts: shakespeare has no evaluation prompts"},
	} {
		var b strings.Builder
		err := run(&b, parsed(t, tt.ckpt, tt.data, tt.args...))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%s: run = %v, and printed %q; want an error containing %q", tt.name, err, b.String(), tt.want)
		}
	}
	if _, err := os.Stat(missing); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a refused run made %s: %v", missing, err)
	}

	for _, args := range [][]string{nil, {"-cache=false"}, {"-prompts"}} {
		for n := range 4 {
			if err := run(&testutil.FailAfter{N: n}, parsed(t, ckpt, stories, args...)); !errors.Is(err, testutil.ErrWrite) {
				t.Errorf("%v, a write that fails after %d: run = %v", args, n, err)
			}
		}
	}
	if err := run(io.Discard, parsed(t, ckpt, stories)); err != nil {
		t.Errorf("a writer that works: %v", err)
	}
}
