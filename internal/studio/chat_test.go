package studio

import (
	"bytes"
	"errors"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// joined returns the text of the pieces ps in a row, each special token by its
// name.
func joined(ps []Piece) string {
	var b strings.Builder
	for _, p := range ps {
		b.WriteString(p.Text)
	}
	return b.String()
}

// drawText is s.Sample, with the text that it drew joined from its pieces, as
// most tests read a sample.
func drawText(s *Session, src Source, prompt string, n int, seed uint64, sp *nn.Sampler) (text string, step int, err error) {
	d, err := s.Sample(src, prompt, n, seed, sp)
	return joined(d.Text), d.Step, err
}

// chatShape is the GPT-2 of the chat tests: a window of T = 32, and V = 300
// before the template's three tokens.
var chatShape = gpt.Config{V: 300, T: 32, D: 16, Heads: 2, L: 2}

// chatRecipe is the fine-tune of chatShape's GPT-2 that chatCheckpoint trains,
// as cmd/train -base gpt2 -corpus oasst fills it: 60 steps of one batch of at
// most 2T padded ids, a point every 20, at a rate high enough that its replies
// end with <|end|> within the window.
func chatRecipe() recipe.Recipe {
	c := chatShape
	return recipe.Recipe{Corpus: chat.OASST, TrainFrac: 1, Vocab: c.V + 3, Model: recipe.GPT, Context: c.T, Emb: c.D, Layers: c.L, Heads: c.Heads,
		Opt: "adamw", LR: 1e-2, Beta2: 0.95, Sched: "cosine", Warmup: 5, Clip: 1, Batch: 1, Accum: 1, Steps: 60, Every: 20, Seed: 1,
		Base: recipe.BaseGPT2, Budget: 2 * c.T}
}

// chatCheckpoint writes into a new directory GPT-2's files of a random GPT-2
// of chatShape and the chat corpus oasst of 40 conversations (gpt2test), and
// into ckptDir the checkpoint name of chatRecipe's fine-tune of that GPT-2 at
// its point at step 40 of 60, as cmd/train -save writes it there. It returns
// the directory.
func chatCheckpoint(t *testing.T, ckptDir, name string) string {
	t.Helper()
	return chatCheckpointOf(t, ckptDir, name, chatRecipe())
}

// chatCheckpointOf is chatCheckpoint of the recipe r: a fine-tune, or without a
// base a GPT of its own init on the same conversations.
func chatCheckpointOf(t *testing.T, ckptDir, name string, r recipe.Recipe) string {
	t.Helper()
	dir, _ := gpt2test.ChatFiles(t, gpt2test.Random(chatShape, 3), chat.OASST, recipe.GPT2ChatTokens, gpt2test.Conversations(40, 4))
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	if r.Base != "" {
		base, tok, err := gpt2.Load(dir)
		if err != nil {
			t.Fatal(err)
		}
		if err := x.FromBase(c, base, tok); err != nil {
			t.Fatal(err)
		}
	}
	x.TC.Save = func(st trainer.State) error {
		if st.Step != 40 {
			return nil
		}
		return x.WriteCheckpoint(filepath.Join(ckptDir, name+ckptExt), st)
	}
	x.TrainAndReport(cli.NewPrinter(&bytes.Buffer{}), c)
	return dir
}

// TestPieces (D13 of tasks/12-finetune.md): the pieces of ids in the
// tokenizer of a chat corpus are each special token alone, by its name, and
// the runs of text between them, never empty and never two in a row, decoded,
// half a character as U+FFFD; in a row they are the text of Decode with
// U+FFFD. A text that holds a special token's name is text. On characters,
// every id is text, and no ids are no pieces.
func TestPieces(t *testing.T) {
	vocab, merges := gpt2test.TokenizerFiles(chatShape.V)
	base, err := tokenizer.ReadGPT2(bytes.NewReader(vocab), bytes.NewReader(merges))
	if err != nil {
		t.Fatal(err)
	}
	tok := tokenizer.GPT2Chat(base)
	id := func(name string) uint16 {
		n, _ := tok.Special(name)
		return uint16(n)
	}
	eot, user, assistant, end := id(tokenizer.EndOfText), id(tokenizer.User), id(tokenizer.Assistant), id(tokenizer.End)
	text := func(s string) []uint16 {
		ids, _ := tok.Encode(s)
		return dataset.Uint16s(ids)
	}
	ą := text("ą") // two bytes, two ids
	for _, tt := range []struct {
		name string
		ids  []uint16
		want []Piece
	}{
		{"none", nil, []Piece{}},
		{"a turn", slices.Concat([]uint16{eot, user}, text("aa b"), []uint16{end, assistant}),
			[]Piece{{"<|endoftext|>", true}, {"<|user|>", true}, {"aa b", false}, {"<|end|>", true}, {"<|assistant|>", true}}},
		{"text alone", text("ab ba"), []Piece{{"ab ba", false}}},
		{"half a character", slices.Concat(ą[:1], []uint16{end}, ą[1:], ą), []Piece{{"�", false}, {"<|end|>", true}, {"�ą", false}}},
		{"a name as text", slices.Concat(text("<|end|>"), []uint16{end}), []Piece{{"<|end|>", false}, {"<|end|>", true}}},
	} {
		got := pieces(tok, tt.ids)
		if got == nil || !slices.Equal(got, tt.want) { // nil would be JSON's null, not []
			t.Errorf("%s: pieces = %+v, want %+v", tt.name, got, tt.want)
		}
		s, _ := tok.Decode(dataset.Ints(tt.ids))
		if joined(got) != strings.ToValidUTF8(s, "�") {
			t.Errorf("%s: the pieces join to %q, Decode gives %q", tt.name, joined(got), s)
		}
	}
	chars := tokenizer.NewChar("ab\n")
	ids, _ := chars.Encode("ab\na")
	if got := pieces(chars, dataset.Uint16s(ids)); !slices.Equal(got, []Piece{{"ab\na", false}}) {
		t.Errorf("pieces on characters = %+v, want one text", got)
	}
}

// TestLoadLoRA (step 12 of tasks/12-finetune.md): a fine-tune by LoRA loads
// as any fine-tune, its adapters with it, and samples and scores through
// them, unmerged: its samples are Generate's of the checkpoint's model.
func TestLoadLoRA(t *testing.T) {
	ckptDir := t.TempDir()
	r := chatRecipe()
	r.LoRA = 4
	dir := chatCheckpointOf(t, ckptDir, "lora", r)
	s := NewSession(dir, ckptDir)
	t.Cleanup(s.Close)
	if err := s.Load("lora"); err != nil {
		t.Fatal(err)
	}
	x, c, err := recipe.Resume(filepath.Join(ckptDir, "lora"+ckptExt), dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(x.Model.(*gpt.Model).Adapters()) == 0 {
		t.Fatal("the checkpoint's model has no adapters")
	}
	start := c.Chat.Template.Prompt(chat.Conversation{{Role: chat.User, Text: "aa b"}})
	d, err := s.Sample(Ours, "aa b", 20, 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	if ids := nn.Take(x.Model.Generate(tensor.NewRNG(1), start, nn.Plain()), 20); !slices.Equal(d.Text, pieces(c.Tok, ids)) {
		t.Errorf("Sample = %+v, want Generate's %+v", d.Text, pieces(c.Tok, ids))
	}
	if _, err := s.Score(Ours, "aa b"); err != nil {
		t.Error(err)
	}
}

// TestLoadChat (step 11 of tasks/12-finetune.md): a fine-tune's checkpoint
// loads as any GPT's. Its status has no counted bigram, its bits per byte are
// those of the replies that its log scores, and it does not resume, here nor
// through the status; its loss chart draws no bigram. A fine-tune cannot be
// built, and the session keeps its model, which saves and loads again. It
// samples a continuation of the
// template: the prompt shows as the model reads it, the template's tokens by
// their names, and the text is Generate's first n ids, past the reply's
// <|end|>, every special token by its name; at most 1,000 of them, as GPT-2.
// It scores a text as its reply to an empty user's turn.
func TestLoadChat(t *testing.T) {
	ckptDir := t.TempDir()
	dir := chatCheckpoint(t, ckptDir, "chat")
	s := NewSession(dir, ckptDir)
	t.Cleanup(s.Close)
	if err := s.Load("chat"); err != nil {
		t.Fatal(err)
	}
	x, c, err := recipe.Resume(filepath.Join(ckptDir, "chat"+ckptExt), dir)
	if err != nil {
		t.Fatal(err)
	}
	st := s.Status()
	if !math.IsNaN(st.Baseline) || st.Resumable || st.Step != 40 || st.Steps != 60 {
		t.Errorf("the status: baseline %v, resumable %v, at step %d of %d; want NaN, not resumable, 40 of 60", st.Baseline, st.Resumable, st.Step, st.Steps)
	}
	sample := x.TC.Sample(x.Train, x.Val)
	train, val := c.BitsPerNat(c.Targets(sample)), c.BitsPerNat(c.Targets(x.Val))
	if c.BitsPerNat(sample) == train || c.BitsPerNat(x.Val) == val {
		t.Fatal("the replies' bits per nat are those of ids at the batches' indices; the test needs them apart")
	}
	if st.TrainBits != train || st.ValBits != val {
		t.Errorf("bits per nat: train %v, val %v; want the replies' %v and %v", st.TrainBits, st.ValBits, train, val)
	}
	if err := s.Resume(CPU); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), "resume a fine-tune") {
		t.Errorf("Resume = %v, want ErrState for a fine-tune", err)
	}
	var chart bytes.Buffer
	if err := s.Chart(&chart, "loss"); err != nil || strings.Contains(chart.String(), "bigram") || !strings.Contains(chart.String(), "val") {
		t.Errorf("the loss chart, %v: with a bigram %v, with val %v", err, strings.Contains(chart.String(), "bigram"), strings.Contains(chart.String(), "val"))
	}
	if err := s.Build(chatRecipe()); err == nil || !strings.Contains(err.Error(), "build a fine-tune on oasst") {
		t.Errorf("Build of a fine-tune = %v", err)
	}
	if st := s.Status(); st.State != Done || st.Built != 1 {
		t.Errorf("after the Build refused: %s, built %d; want the model loaded, Done", st.State, st.Built)
	}
	if err := s.Save("copy"); err != nil {
		t.Fatal(err)
	}
	if err := s.Load("copy"); err != nil || s.Status().Step != 40 {
		t.Errorf("the fine-tune saved and loaded again: %v, at step %d", err, s.Status().Step)
	}

	tmpl := c.Chat.Template
	start := tmpl.Prompt(chat.Conversation{{Role: chat.User, Text: "aa b"}})
	wantPrompt := []Piece{{"<|endoftext|>", true}, {"<|user|>", true}, {"aa b", false}, {"<|end|>", true}, {"<|assistant|>", true}}
	ended := false
	for seed := uint64(1); seed <= 3; seed++ {
		d, err := s.Sample(Ours, "aa b", 60, seed, nil)
		if err != nil {
			t.Fatal(err)
		}
		ids := nn.Take(x.Model.Generate(tensor.NewRNG(seed), start, nn.Plain()), 60)
		if !slices.Equal(d.Prompt, wantPrompt) || !slices.Equal(d.Text, pieces(c.Tok, ids)) || d.Step != 40 {
			t.Errorf("seed %d: Sample = %+v, %+v at step %d; want %+v, %+v at 40", seed, d.Prompt, d.Text, d.Step, wantPrompt, pieces(c.Tok, ids))
		}
		ended = ended || slices.Contains(d.Text, Piece{"<|end|>", true})
	}
	if !ended {
		t.Error("no sample of 60 ids runs past the reply's <|end|>; the test needs one")
	}
	srv := serve(t, s)
	d, err := s.Sample(Ours, "aa b", 5, 1, nil)
	_, _, body, rerr := request(srv.Client(), "POST", srv.URL+"/api/sample", `{"prompt":"aa b","n":5,"seed":1}`)
	shape := `{"prompt":[{"text":"\u003c|endoftext|\u003e","special":true},{"text":"\u003c|user|\u003e","special":true},{"text":"aa b"},` // encoding/json escapes < and >
	if err != nil || rerr != nil || body != jsonOf(t, d)+"\n" || !strings.HasPrefix(body, shape) {
		t.Errorf("POST /api/sample = %q, %v; want %q, %v, which starts %s", body, rerr, jsonOf(t, d), err, shape)
	}
	if _, _, err := drawText(s, Ours, "aa b", maxGPT2Sample+1, 1, nil); err == nil || !strings.Contains(err.Error(), "want 0 to 1000 ids") {
		t.Errorf("a sample of %d ids: %v", maxGPT2Sample+1, err)
	}
	if text, _, err := drawText(s, Ours, "aa b", maxGPT2Sample, 1, nil); err != nil || text == "" {
		t.Errorf("a sample of %d ids: %q, %v", maxGPT2Sample, text, err)
	}

	sc, err := s.Score(Ours, "aa b")
	if err != nil {
		t.Fatal(err)
	}
	front, reply := tmpl.Prompt(chat.Conversation{{Role: chat.User}}), encoded(t, c, "aa b")
	pos := make([]int, len(reply))
	for i := range pos {
		pos[i] = len(front) + i
	}
	var sum float64
	for _, l := range x.Model.Losses(append(front, reply...), pos) {
		sum += l
	}
	if want := sum / float64(len(reply)); !(math.Abs(sc.Mean-want) <= 1e-12) {
		t.Errorf("the score's mean %v, want %v, the reply's to an empty turn", sc.Mean, want)
	}
}

// encoded returns the ids of s in c's vocabulary.
func encoded(t *testing.T, c *recipe.Corpus, s string) []uint16 {
	t.Helper()
	ids, err := c.Tok.Encode(s)
	if err != nil {
		t.Fatal(err)
	}
	return dataset.Uint16s(ids)
}
