package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/gpu/gputest"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// The tests of a fine-tune (D10 of tasks/12-finetune.md): -base gpt2 on the
// chat corpus oasst, on a small GPT-2 of gpt2test's.

// chatGPT2 is the GPT-2 of the tests: V = 300 ids of gpt2test's tokenizer,
// T = 32.
var chatGPT2 = gpt.Config{V: 300, T: 32, D: 16, Heads: 2, L: 2}

// chatDir returns a directory with GPT-2's files of a random GPT-2 of chatGPT2,
// and the corpus oasst in its tokenizer with the chat tokens, as cmd/tokenize
// -corpus oasst -gpt2 writes it: 40 conversations of one to three exchanges
// (gpt2test.Conversations), so that the cut to T + 1 ids cuts some.
func chatDir(t *testing.T) string {
	t.Helper()
	dir, _ := gpt2test.ChatFiles(t, gpt2test.Random(chatGPT2, 3), chat.OASST, recipe.GPT2ChatTokens, gpt2test.Conversations(40, 3))
	return dir
}

// chatConfig is a fine-tune of chatDir's GPT-2 on its conversations, as a
// command line gives it, without the shape, which -base fills: 20 steps of a
// batch of at most 64 padded ids, a point every 4, and a reply of 8 ids to "ab".
func chatConfig(dir string) config {
	r := recipe.Phase7()
	r.Corpus, r.Base, r.Dropout, r.Batch, r.Budget = chat.OASST, recipe.BaseGPT2, 0, 1, 64
	r.Beta2, r.WD, r.Warmup, r.Clip, r.Steps, r.Every = 0.95, 0, 2, 1, 20, 4
	return config{data: dir, recipe: r, n: 8, prompt: "ab"}
}

// TestRunChat: -base gpt2 fills the shape from GPT-2's config and the chat
// tokens, the report is TrainAndReport's of a fine-tune, val falls, there is
// no line of val at S = 1, and a sample ends it (a reply to the prompt, which
// recipe's TestChatPrompt holds). -epochs 2 sets the steps to two epochs of
// the train batches.
// Shape flags that say GPT-2's own pass, as Args writes them.
func TestRunChat(t *testing.T) {
	dir := chatDir(t)
	cfg := chatConfig(dir)
	cfg.csv = filepath.Join(t.TempDir(), "log.csv")
	out := output(t, cfg)
	for _, line := range []string{
		"oasst: ", " tokens in 40 conversations, V = 303 distinct",
		"\nbatches of at most 64 padded ids: train 15, val 1, ",
		"\nmodel: T = 32, d = 16, h = 2, L = 2, V = 303, from gpt2: ",
		"\ntraining: 20 steps of one batch, from 15 (1.33 epochs), lr 0.003, warmup 2 steps",
		"\nval   loss ", " (the replies of all 1 batches, ",
		"\nsample of 8 tokens after \"ab\", seed 3:\n",
	} {
		if !strings.Contains(out, line) {
			t.Errorf("the report\n%s\nwant %q", out, line)
		}
	}
	if strings.Contains(out, "(S = 1)") {
		t.Errorf("the report has a val at S = 1:\n%s", out)
	}
	if log := readLog(t, cfg.csv); !(log[len(log)-1].Val < log[0].Val) {
		t.Errorf("val went from %v to %v, want it to fall", log[0].Val, log[len(log)-1].Val)
	}

	epochs, err := parse([]string{"-data", dir, "-corpus", "oasst", "-base", "gpt2", "-context", "32", "-vocab", "303", "-dropout", "0",
		"-batch", "1", "-budget", "64", "-warmup", "2", "-epochs", "2", "-every", "10", "-n", "0"})
	if err != nil {
		t.Fatal(err)
	}
	if out := output(t, epochs); !strings.Contains(out, "\ntraining: 30 steps of one batch, from 15 (2.00 epochs)") || !strings.Contains(out, "\nstep 30 ") {
		t.Errorf("-epochs 2 reports\n%s\nwant 30 steps", out)
	}
}

// chatStoppedAt writes the checkpoint of cfg's fine-tune, stopped after its
// point at step stop, into path, as -save would have written it there, and
// returns path: run's start, then TrainAndReport with a Done. On the GPU it
// also holds that the run's passes, of train's batches and val's, take no
// memory past what onGPU reserved (recipe.Run.LargestPass).
func chatStoppedAt(t *testing.T, cfg config, stop int, path string) string {
	t.Helper()
	r, base, tok, err := startBase(cfg.data, cfg.recipe, nil)
	if err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(cfg.data, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	if err := x.FromBase(c, base, tok); err != nil {
		t.Fatal(err)
	}
	if cfg.gpu {
		g, err := onGPU(x)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Release()
		defer kept(t, g)()
	}
	done := make(chan struct{})
	x.TC.Done = done
	x.TC.Report = func(p trainer.Point) {
		if p.Step == stop {
			close(done)
		}
	}
	x.TC.Save = func(st trainer.State) error { return x.WriteCheckpoint(path, st) }
	x.TrainAndReport(cli.NewPrinter(io.Discard), c)
	return path
}

// TestRunChatResume (done-when 4 of tasks/12-finetune.md): a fine-tune
// stopped after its point at step 0, 8 or 16 and resumed by -resume writes
// the -csv of the run straight through, to the byte, and with -save its last
// checkpoint, to the byte, with GPT-2's files gone; steps 8 and 16 lie inside
// the first and the second epoch of 15 batches. On the GPU too, where a run
// gives the same bits twice (D6 of tasks/10b-gpu.md); and by -lora 4 on both,
// whose checkpoints hold the adapters, and whose last keeps every weight of
// GPT-2 grown at its bits but the chat tokens' rows of C (step 12 there).
func TestRunChatResume(t *testing.T) {
	for _, lora := range []int{0, 4} {
		for _, onGPU := range []bool{false, true} {
			t.Run(fmt.Sprintf("lora %d, gpu %v", lora, onGPU), func(t *testing.T) {
				if onGPU {
					gputest.Context(t)
				}
				chatResume(t, lora, onGPU)
			})
		}
	}
}

// chatResume is TestRunChatResume's runs by a LoRA of rank lora, 0 for
// none, on the GPU if onGPU.
func chatResume(t *testing.T, lora int, onGPU bool) {
	dir, tmp := chatDir(t), t.TempDir()
	file := func(name string) string { return filepath.Join(tmp, name) }
	cfg := chatConfig(dir)
	cfg.recipe.LoRA = lora
	cfg.gpu, cfg.csv, cfg.save = onGPU, file("straight.csv"), file("straight.ckpt")
	straight := output(t, cfg)
	wantCSV, wantCkpt := readFile(t, cfg.csv), readFile(t, cfg.save)
	if lora > 0 {
		frozen(t, dir, cfg.save)
	}
	stopped := map[int]string{}
	for _, stop := range []int{0, 8, 16} {
		stopped[stop] = chatStoppedAt(t, cfg, stop, file(fmt.Sprint("stopped-", stop, ".ckpt")))
	}
	for _, name := range []string{"gpt2", "gpt2-config", "gpt2-vocab", "gpt2-merges"} {
		if err := os.Remove(gpt2test.Path(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	for _, stop := range []int{0, 8, 16} {
		resumed := config{data: dir, n: cfg.n, prompt: cfg.prompt, gpu: onGPU, csv: file(fmt.Sprint(stop, ".csv")), save: file(fmt.Sprint(stop, ".ckpt")),
			resume: stopped[stop]}
		got := output(t, resumed)
		if !bytes.Equal(readFile(t, resumed.csv), wantCSV) {
			t.Errorf("resumed at step %d, the log\n%s\nwant\n%s", stop, readFile(t, resumed.csv), wantCSV)
		}
		if !bytes.Equal(readFile(t, resumed.save), wantCkpt) {
			t.Errorf("resumed at step %d, the last checkpoint differs from the straight run's", stop)
		}
		if tail := straight[strings.Index(straight, "\ntrain loss"):]; !strings.HasSuffix(got, tail) {
			t.Errorf("resumed at step %d, the report ends\n%s\nwant\n%s", stop, got, tail)
		}
	}
}

// frozen fails t unless the checkpoint ckpt of a fine-tune by LoRA holds
// GPT-2 grown, read from dir, at its bits but the chat tokens' rows of C,
// which moved, and adapters whose B moved from 0 (D14 of
// tasks/12-finetune.md).
func frozen(t *testing.T, dir, ckpt string) {
	t.Helper()
	x, _, err := recipe.Resume(ckpt, dir)
	if err != nil {
		t.Fatal(err)
	}
	base, _, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	base.Grow(3)
	m, d := x.Model.(*gpt.Model), chatGPT2.D
	for i, p := range base.Params() {
		got := m.Params()[i].W.Data
		if i > 0 && !testutil.SameBits(got, p.W.Data) {
			t.Errorf("parameter %d of GPT-2 grown moved", i)
		}
	}
	first := chatGPT2.V // the chat tokens' rows, after GPT-2's
	if !testutil.SameBits(m.Tok.Table.W.Data[:first*d], base.Tok.Table.W.Data[:first*d]) {
		t.Error("a row of C of GPT-2's own ids moved")
	}
	for row := first; row < first+3; row++ {
		if testutil.SameBits(m.Tok.Table.W.Data[row*d:(row+1)*d], base.Tok.Table.W.Data[row*d:(row+1)*d]) {
			t.Errorf("row %d of C, a chat token's, did not move", row)
		}
	}
	if ad := m.Adapters(); len(ad) == 0 || testutil.IsZero(ad[1].W.Data) {
		t.Error("the checkpoint holds no adapters, or the first B is still 0")
	}
}

// TestRunChatErrors: what run and parse refuse of a fine-tune, before anything
// is printed: -steps with -epochs, -epochs with -resume, a shape flag that is
// not GPT-2's, a budget below GPT-2's T, an unknown base, a base without its
// files, -epochs below 0, on a corpus of text or of fewer steps than the
// warmup, -test on a chat corpus, and conversations in a tokenizer of as many
// ids that is not GPT-2's with the chat tokens.
func TestRunChatErrors(t *testing.T) {
	dir := chatDir(t)
	for _, args := range [][]string{{"-steps", "5", "-epochs", "2"}, {"-resume", "x.ckpt", "-epochs", "2"}} {
		if _, err := parse(args); err == nil {
			t.Errorf("parse(%q) = nil, want an error", args)
		}
	}
	empty := t.TempDir()
	for _, tt := range []struct {
		name   string
		change func(cfg *config)
		want   string
	}{
		{"another context", func(cfg *config) {
			cfg.recipe.Context, cfg.set = 16, map[string]bool{"context": true}
		}, "-context 16 with -base gpt2, whose T is 32: the base fixes the shape"},
		{"another vocab", func(cfg *config) {
			cfg.recipe.Vocab, cfg.set = 300, map[string]bool{"vocab": true}
		}, "-vocab 300 with -base gpt2, whose V with the chat tokens is 303"},
		{"a small budget", func(cfg *config) { cfg.recipe.Budget = 20 }, "-base gpt2, at context = 32: budget = 20 with context = 32"},
		{"a budget below GPT-2's T", func(cfg *config) { cfg.recipe.Budget, cfg.recipe.Context = 31, 16 }, "-base gpt2, at context = 32: budget = 31 with context = 32"},
		{"an unknown base", func(cfg *config) { cfg.recipe.Base = "gpt3" }, `unknown base "gpt3"`},
		{"no base", func(cfg *config) { cfg.data = empty }, "-base gpt2: "},
		{"negative epochs", func(cfg *config) { cfg.epochs = -1 }, "epochs = -1, want ≥ 0"},
		{"epochs on text", func(cfg *config) {
			*cfg = smallConfig(testutil.CorpusDir(t, abText))
			cfg.epochs = 2
		}, "-epochs on shakespeare: epochs count the batches of a chat corpus"},
		{"test", func(cfg *config) { cfg.test = true }, "-test on oasst: a chat corpus's test is read once"},
		{"epochs under the warmup", func(cfg *config) {
			cfg.epochs, cfg.recipe.Warmup = 1, 16
		}, "-epochs 1, 15 steps: warmup = 16, want 0 to steps = 15"},
		{"another tokenizer", func(cfg *config) {
			cfg.data = otherTokens(t, dir)
		}, "-base gpt2: the tokenizer of oasst is not gpt2's with the chat tokens"},
	} {
		cfg := chatConfig(dir)
		tt.change(&cfg)
		var b strings.Builder
		if err := run(&b, cfg); err == nil || !strings.HasPrefix(err.Error(), tt.want) || b.Len() > 0 {
			t.Errorf("%s: run = %v after printing %q, want %q before anything", tt.name, err, b.String(), tt.want)
		}
	}
}

// TestRunChatBaseShape: a fine-tune's recipe is checked with its base's
// shape, not Phase7's defaults that it replaces: a budget of 40 padded ids,
// below the default context of 64 but above GPT-2's T, and -heads set to
// GPT-2's own, run (the phase review of tasks/12-finetune.md).
func TestRunChatBaseShape(t *testing.T) {
	cfg := chatConfig(chatDir(t))
	cfg.recipe.Budget, cfg.recipe.Heads, cfg.set = 40, chatGPT2.Heads, map[string]bool{"heads": true}
	cfg.recipe.Steps, cfg.n = 4, 0
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run = %v, want a run at GPT-2's shape", err)
	}
	if out := b.String(); !strings.Contains(out, "budget 40") && !strings.Contains(out, "40 padded ids") {
		t.Errorf("the report does not name the budget of 40:\n%s", out)
	}
}

// otherTokens returns a copy of chatDir's directory dir whose conversations
// are in a tokenizer of GPT-2's V whose last merge is another, "b b"
// in the place of a run of a's: as many ids, so only FromBase's hash tells it
// from GPT-2's with the chat tokens.
func otherTokens(t *testing.T, dir string) string {
	t.Helper()
	vocab, merges := gpt2test.TokenizerFiles(chatGPT2.V)
	var ids map[string]int
	if err := json.Unmarshal(vocab, &ids); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(string(merges), "\n"), "\n")
	last := strings.ReplaceAll(lines[len(lines)-1], " ", "")
	ids["bb"] = ids[last]
	delete(ids, last)
	lines[len(lines)-1] = "b b"
	vocab, err := json.Marshal(ids)
	if err != nil {
		t.Fatal(err)
	}
	base, err := tokenizer.ReadGPT2(bytes.NewReader(vocab), strings.NewReader(strings.Join(lines, "\n")+"\n"))
	if err != nil {
		t.Fatal(err)
	}
	tok := tokenizer.GPT2Chat(base)
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		t.Fatal(err)
	}
	other := t.TempDir()
	for _, name := range []string{"gpt2", "gpt2-config", "gpt2-vocab", "gpt2-merges"} {
		data, err := os.ReadFile(gpt2test.Path(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(gpt2test.Path(other, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var segs [][]uint16
	for range 40 {
		segs = append(segs, tmpl.Encode(chat.Conversation{{Role: chat.User, Text: "ab bb"}, {Role: chat.Assistant, Text: "bb a"}}))
	}
	tokentest.Segments(t, other, chat.OASST, recipe.GPT2ChatTokens, tok, segs)
	return other
}

// TestRealChatGPU (step 7 of tasks/12-finetune.md): a short fine-tune of
// GPT-2 on OASST1's conversations on the GPU, by D10's recipe at η = 10⁻⁴: 30
// steps of a batch of at most 4,096 padded ids, a warmup of 3, a point every
// 10. Val falls from GPT-2 grown, and the run stopped after its point at step
// 10 and resumed by -resume writes the -csv and the last checkpoint of the run
// straight through, to the byte. It logs the report. About 7 minutes, 10.7 GB
// at its peak, and three checkpoints of 1.5 GB in a temporary directory.
// Skipped without GPT-2's files and cmd/tokenize -corpus oasst -gpt2's.
func TestRealChatGPU(t *testing.T) {
	testutil.LongExperiment(t)
	gputest.Context(t)
	for _, f := range []string{gpt2test.Path(testutil.DataDir, "gpt2"), filepath.Join(testutil.DataDir, "tokens", "oasst-gpt2-chat.oasst.tok")} {
		if _, err := os.Stat(f); err != nil {
			t.Skip(err)
		}
	}
	tmp := t.TempDir()
	file := func(name string) string { return filepath.Join(tmp, name) }
	r := recipe.Phase7()
	r.Corpus, r.Base, r.Dropout, r.Batch, r.Budget = chat.OASST, recipe.BaseGPT2, 0, 1, 4096
	r.LR, r.Beta2, r.WD, r.Warmup, r.Clip, r.Steps, r.Every = 1e-4, 0.95, 0, 3, 1, 30, 10
	cfg := config{data: testutil.DataDir, recipe: r, n: 0, prompt: "What is a prime number?", gpu: true, csv: file("straight.csv"), save: file("straight.ckpt"),
		clock: time.Now}
	straight := output(t, cfg)
	t.Logf("the straight run:\n%s", straight)
	log := readLog(t, cfg.csv)
	if !(log[len(log)-1].Val < log[0].Val) {
		t.Errorf("val went from %v to %v, want it to fall", log[0].Val, log[len(log)-1].Val)
	}
	resumed := config{data: testutil.DataDir, n: 0, prompt: cfg.prompt, gpu: true, csv: file("resumed.csv"), save: file("resumed.ckpt"),
		resume: chatStoppedAt(t, cfg, 10, file("stopped.ckpt")), clock: time.Now}
	got := output(t, resumed)
	t.Logf("resumed at step 10:\n%s", got)
	if a, b := readFile(t, resumed.csv), readFile(t, cfg.csv); !bytes.Equal(a, b) {
		t.Errorf("the resumed run's log\n%s\nwant the straight run's\n%s", a, b)
	}
	if !bytes.Equal(readFile(t, resumed.save), readFile(t, cfg.save)) {
		t.Error("the resumed run's last checkpoint differs from the straight run's")
	}
}
