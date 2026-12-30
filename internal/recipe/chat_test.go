package recipe

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// The tests of a fine-tune (D7, D9 and D10 of tasks/12-finetune.md), on a
// small GPT-2 of gpt2test's and a chat corpus written as cmd/tokenize -corpus
// oasst -gpt2 writes it.

// chatShape is the GPT-2 of the tests, before the chat tokens: V = 300 ids of
// gpt2test's tokenizer, T = 32.
var chatShape = gpt.Config{V: 300, T: 32, D: 16, Heads: 2, L: 2}

// chatN is the number of conversations of the tests' corpus: chat.Parts
// deals 36 to train, 2 to val and 2 to test.
const chatN = 40

// chatConvs returns n conversations, conversation k of 1 + k%3 exchanges, each
// turn of one to three words of a few, drawn by a seed; the first question of
// conversation 3 is twenty words, so that D7's cut drops it, and those of
// three exchanges pass T + 1 = 33 ids, so that it cuts them.
func chatConvs(n int) []chat.Conversation {
	words := []string{"aa", "ab", "aaab", "b", "ba", "aaaa", "bab", "c"}
	rng := tensor.NewRNG(5)
	text := func(n int) string {
		var ws []string
		for range n {
			ws = append(ws, words[rng.IntN(len(words))])
		}
		return strings.Join(ws, " ")
	}
	convs := make([]chat.Conversation, n)
	for k := range convs {
		for e := range 1 + k%3 {
			q := text(1 + rng.IntN(3))
			if k == 3 && e == 0 {
				q = text(20)
			}
			convs[k] = append(convs[k], chat.Turn{Role: chat.User, Text: q}, chat.Turn{Role: chat.Assistant, Text: text(1 + rng.IntN(3))})
		}
	}
	return convs
}

// chatFiles writes into a new directory GPT-2's files of a random GPT-2 of
// chatShape (gpt2test), and the corpus oasst of chatConvs(chatN) in its
// tokenizer with the chat tokens, as cmd/tokenize -corpus oasst -gpt2 writes it.
// It returns the directory and the template.
func chatFiles(t *testing.T) (string, *chat.Template) {
	t.Helper()
	return chatFilesOf(t, chatConvs(chatN))
}

// chatFilesOf is chatFiles with the conversations convs.
func chatFilesOf(t *testing.T, convs []chat.Conversation) (string, *chat.Template) {
	t.Helper()
	return gpt2test.ChatFiles(t, gpt2test.Random(chatShape, 3), chat.OASST, GPT2ChatTokens, convs)
}

// smallChat is a fine-tune of chatShape's GPT-2 on chatFiles' corpus, as
// cmd/train -base gpt2 fills it: AdamW without decay, a warmup and a cosine,
// clipped at 1, without dropout, 20 steps of one batch of at most 2T padded
// ids, a point every 4: an epoch of the 15 train batches and a third of
// another.
func smallChat() Recipe {
	c := chatShape
	return Recipe{Corpus: chat.OASST, TrainFrac: 1, Vocab: c.V + 3, Model: GPT, Context: c.T, Emb: c.D, Layers: c.L, Heads: c.Heads,
		Opt: "adamw", LR: 3e-3, Beta2: 0.95, Sched: "cosine", Warmup: 2, Clip: 1, Batch: 1, Accum: 1, Steps: 20, Every: 4, Seed: 1,
		Base: BaseGPT2, Budget: 2 * c.T}
}

// startChat returns the run of r on the corpus in dir, started from the GPT-2
// there if r has a base (FromBase), and the corpus.
func startChat(t *testing.T, dir string, r Recipe) (*Run, *Corpus) {
	t.Helper()
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := New(r, c)
	if r.Base != "" {
		base, tok, err := gpt2.Load(dir)
		if err != nil {
			t.Fatal(err)
		}
		if err := x.FromBase(c, base, tok); err != nil {
			t.Fatal(err)
		}
	}
	return x, c
}

// TestCheckChat: a fine-tune's recipe and what Check refuses of its fields
// (D7, D9 and D10 of tasks/12-finetune.md), each error naming its field. A
// chat corpus without a base may set the options of phase 11; with GPT-2 as
// its base it may not.
func TestCheckChat(t *testing.T) {
	for _, tt := range []struct {
		change func(r *Recipe)
		want   string // a prefix of the error; "": none
	}{
		{func(r *Recipe) {}, ""},
		{func(r *Recipe) { r.PromptLoss = true }, ""},
		{func(r *Recipe) { r.Base, r.Norm, r.Act, r.Pos, r.KVHeads = "", "rms", "swiglu", "rope", 1 }, ""},
		{func(r *Recipe) { r.Base = "gpt3" }, `unknown base "gpt3"`},
		{func(r *Recipe) { r.Corpus = "shakespeare" }, "base = gpt2 on shakespeare: a base is fine-tuned on conversations"},
		{func(r *Recipe) { r.Corpus, r.Base = "shakespeare", "" }, "budget = 64 on shakespeare"},
		{func(r *Recipe) { r.Corpus, r.Base, r.Budget, r.PromptLoss = "shakespeare", "", 0, true }, "prompt-loss on shakespeare"},
		{func(r *Recipe) { r.Corpus, r.Base, r.Budget = "shakespeare", "", 0 }, ""},
		{func(r *Recipe) { r.Base, r.Vocab = "", 0 }, "vocab = 0 on oasst"},
		{func(r *Recipe) { r.Batch = 2 }, "batch = 2 on oasst: a step is one batch"},
		{func(r *Recipe) { r.Accum = 2 }, "accum = 2 on oasst: the mean of micro-batches' means"},
		{func(r *Recipe) { r.Eval = 5 }, "eval = 5 on oasst"},
		{func(r *Recipe) { r.TrainFrac = 0.5 }, "train-frac = 0.5 on oasst"},
		{func(r *Recipe) { r.Budget = 31 }, "budget = 31 with context = 32"},
		{func(r *Recipe) { r.Untied = true }, "base = gpt2 with -untied: GPT-2's layout"},
		{func(r *Recipe) { r.Norm = "rms" }, "base = gpt2 with -norm rms"},
		{func(r *Recipe) { r.Act = "swiglu" }, "base = gpt2 with -act swiglu"},
		{func(r *Recipe) { r.Pos = "rope" }, "base = gpt2 with -pos rope"},
		{func(r *Recipe) { r.KVHeads = 1 }, "base = gpt2 with -kv-heads 1"},
		{func(r *Recipe) { r.Precision = "bf16" }, "base = gpt2 with -precision bf16"},
	} {
		r := smallChat()
		tt.change(&r)
		err := r.Check()
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.HasPrefix(err.Error(), tt.want)) {
			t.Errorf("Check(%+v) = %v, want %q", r, err, tt.want)
		}
	}
	r := smallChat()
	r.Model, r.Vocab, r.Context = MLP, 0, 8 // an MLP's other fields are checked first
	r.Heads, r.Hidden, r.Norm, r.Act, r.Base = 0, 8, "none", "tanh", ""
	if err := r.Check(); err == nil || !strings.HasPrefix(err.Error(), "model mlp on oasst") {
		t.Errorf("an MLP on oasst: Check = %v", err)
	}
}

// TestJSONChat: a fine-tune's fields are in its JSON, after the seed, and read
// back; a recipe without them writes none of them (TestJSON).
func TestJSONChat(t *testing.T) {
	r := smallChat()
	r.PromptLoss = true
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(string(b), `"seed":1,"base":"gpt2","budget":64,"prompt-loss":true}`) {
		t.Errorf("the JSON of a fine-tune:\n%s", b)
	}
	var back Recipe
	if err := json.Unmarshal(b, &back); err != nil || back != r {
		t.Errorf("it reads back as %+v (%v), want %+v", back, err, r)
	}
}

// TestLoadChat (D7 of tasks/12-finetune.md): Load of a chat corpus splits its
// conversations as chat.Parts does, cuts each to Fit's ids in T + 1, drops the
// one whose first exchange is longer, and cuts train's and val's into batches
// of the budget, train's first, by chat.Batches over their windows' rows. The
// split's positions are the whole conversations, from position 0. A T longer
// than the corpus keeps every conversation.
func TestLoadChat(t *testing.T) {
	dir, tmpl := chatFiles(t)
	r := smallChat()
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	ch := c.Chat
	if ch == nil || len(c.Starts) != chatN || c.Unit != "token" || c.Tok.Size() != r.Vocab {
		t.Fatalf("Chat %v, %d conversations of %ss, V = %d; want %d conversations of tokens, V = %d", ch, len(c.Starts), c.Unit, c.Tok.Size(), chatN, r.Vocab)
	}
	parts := [3][]int{}
	parts[0], parts[1], parts[2] = chat.Parts(chatN)
	cut, dropped := 0, 0
	for i, part := range parts {
		var want []dataset.Range
		drops := 0
		for _, k := range part {
			span := dataset.SegmentSpan(c.Starts, len(c.IDs), k)
			conv := c.IDs[span.Lo:span.Hi]
			fit := tmpl.Fit(conv, r.Context+1)
			if fit == 0 {
				drops++
				continue
			}
			if fit < len(conv) {
				cut++
			}
			want = append(want, dataset.Range{Lo: span.Lo, Hi: span.Lo + fit})
		}
		if !slices.Equal(ch.Parts[i], want) || ch.Dropped[i] != drops {
			t.Errorf("part %d: conversations %v, %d dropped; want %v, %d", i, ch.Parts[i], ch.Dropped[i], want, drops)
		}
		dropped += drops
		if i < 2 {
			ranges := dataset.Ranges{}
			for _, k := range part {
				ranges = dataset.NewRanges(append(ranges.Runs(), dataset.SegmentSpan(c.Starts, len(c.IDs), k))...)
			}
			if got := []dataset.Ranges{c.Split.Train, c.Split.Val}[i]; !slices.Equal(got.Runs(), ranges.Runs()) {
				t.Errorf("part %d: the split's positions %v, want the whole conversations %v", i, got.Runs(), ranges.Runs())
			}
		}
	}
	if dropped != 1 || cut == 0 {
		t.Errorf("%d conversations dropped and %d cut, want the one whose question is too long, and some", dropped, cut)
	}
	if !slices.Equal(c.Train.Runs(), c.Split.Train.Runs()) {
		t.Error("Train is not all of the split's train")
	}
	for i, part := range ch.Parts[:2] {
		batches := ch.Batches[:ch.TrainBatches]
		if i == 1 {
			batches = ch.Batches[ch.TrainBatches:]
		}
		lens := make([]int, len(part))
		for k, s := range part {
			lens[k] = s.Hi - s.Lo - 1
		}
		var want [][]dataset.Range
		for _, b := range chat.Batches(lens, r.Budget) {
			var batch []dataset.Range
			for _, k := range b {
				batch = append(batch, part[k])
			}
			want = append(want, batch)
		}
		if !slices.EqualFunc(batches, want, slices.Equal) {
			t.Errorf("part %d: batches %v, want %v", i, batches, want)
		}
	}
	if ch.TrainBatches < 5 || len(ch.Batches) == ch.TrainBatches {
		t.Errorf("%d train batches of %d, want several, and val's after them", ch.TrainBatches, len(ch.Batches))
	}

	// Each conversation is a window of its own, so a T longer than all of
	// train's ids keeps every conversation: Load asks for no window of a
	// text's.
	if len(c.IDs) >= 1<<12 {
		t.Fatalf("%d ids, want fewer than 4,096", len(c.IDs))
	}
	r.Context, r.Budget = 1<<12, 1<<12
	if c, err := Load(dir, r); err != nil || c.Chat.Dropped != [3]int{} {
		t.Errorf("at T = %d: Load = %v, want every conversation kept", r.Context, err)
	}
}

// TestLoadChatErrors: what Load refuses of a chat corpus: files of another V,
// a window into which no conversation fits, val's conversations too long for
// the window when train's fit, the files of no corpus,
// LoadTokens with another tokenizer's name on oasst or with the chat
// tokenizer's on another corpus, and a tokenizer without the chat tokens.
func TestLoadChatErrors(t *testing.T) {
	dir, _ := chatFiles(t)
	const command = "(run go run ./cmd/tokenize -corpus oasst -gpt2 -out data/tokens)"
	r := smallChat()
	r.Vocab++
	if _, err := Load(dir, r); err == nil || !strings.Contains(err.Error(), "the files of oasst-gpt2-chat have V = 303, want vocab = 304 "+command) {
		t.Errorf("another V: %v", err)
	}
	r = smallChat()
	r.Context, r.Budget = 4, 8
	if _, err := Load(dir, r); err == nil || !strings.Contains(err.Error(), "whose first exchange fits T + 1 = 5 ids, want both") {
		t.Errorf("a window of 4: %v", err)
	}
	convs := chatConvs(chatN)
	_, val, _ := chat.Parts(chatN)
	for _, k := range val {
		convs[k][0].Text = strings.Repeat("aaab ", 40) // a first question of more than T + 1 ids
	}
	long, _ := chatFilesOf(t, convs)
	if _, err := Load(long, smallChat()); err == nil || !strings.Contains(err.Error(), " train and 0 val conversations whose first exchange fits T + 1 = 33 ids, want both") {
		t.Errorf("no val conversation that fits: %v", err)
	}
	if _, err := Load(t.TempDir(), smallChat()); err == nil || !strings.Contains(err.Error(), command) {
		t.Errorf("no files: %v, want the command that writes them", err)
	}
	if _, err := LoadTokens(dir, chat.OASST, GPT2Tokens); err == nil || !strings.Contains(err.Error(), `the tokenizer "gpt2" of oasst: the chat corpus oasst is in gpt2-chat, and only it`) {
		t.Errorf("LoadTokens of oasst in gpt2: %v", err)
	}
	if _, err := LoadTokens(dir, "shakespeare", GPT2ChatTokens); err == nil || !strings.Contains(err.Error(), `the tokenizer "gpt2-chat" of shakespeare`) {
		t.Errorf("LoadTokens of shakespeare in gpt2-chat: %v", err)
	}
	plain, err := gpt2.LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	tokentest.Segments(t, dir, chat.OASST, GPT2ChatTokens, plain, [][]uint16{{1, 2}})
	r.Context, r.Budget, r.Vocab = 32, 64, plain.Size()
	if _, err := Load(dir, r); err == nil || !strings.Contains(err.Error(), "the tokenizer of oasst-gpt2-chat: chat: NewTemplate: the tokenizer has no special token <|user|> "+command) {
		t.Errorf("a tokenizer without the chat tokens: %v", err)
	}
}

// TestChatBaseline: a chat corpus has no counted bigram, whose table of V²
// counts would take 20 GB at GPT-2's V: Baseline gives NaN and NaN.
func TestChatBaseline(t *testing.T) {
	dir, _ := chatFiles(t)
	c := mustLoad(t, dir, smallChat())
	if val, alpha := c.Baseline(); !math.IsNaN(val) || !math.IsNaN(alpha) {
		t.Errorf("Baseline of a chat corpus = %v, %v, want NaN, NaN", val, alpha)
	}
}

// TestBatched (D9 of tasks/12-finetune.md): the adapter's LossGrad of a batch
// is the model's LossGradPadded of its conversations padded, with the weights
// of the replies, or with PromptLoss of every id but the pads; its Loss always
// weighs the replies, and over several batches, of train and of val, is the
// weighted mean of their replies, Σ_b W_b·L_b / Σ_b W_b, which is the mean of
// one batch of all their conversations, within float64's sums; Chat.Loss gives
// val's so, with the weight Σ_b W_b of that batch. It refuses a step of two
// batches and a position past them.
func TestBatched(t *testing.T) {
	dir, tmpl := chatFiles(t)
	for _, all := range []bool{false, true} {
		r := smallChat()
		r.PromptLoss = all
		x, c := startChat(t, dir, r)
		a := x.passes().(*batched)
		m := x.Model.(*gpt.Model)
		convs := func(bs ...int) [][]uint16 {
			var cs [][]uint16
			for _, b := range bs {
				for _, s := range c.Chat.Batches[b] {
					cs = append(cs, c.IDs[s.Lo:s.Hi])
				}
			}
			return cs
		}
		for _, b := range []int{0, 3, x.Train.Len() - 1} {
			m.ZeroGrad()
			want := m.LossGradPadded(tmpl.Pad(gpt.Padded{}, convs(b), all))
			var grads [][]float32
			for _, p := range m.Params() {
				grads = append(grads, slices.Clone(p.Grad.Data))
			}
			m.ZeroGrad()
			got := a.LossGrad(c.IDs, []int{b})
			if math.Float64bits(got) != math.Float64bits(want) {
				t.Errorf("all = %v, batch %d: LossGrad = %v, want LossGradPadded's %v", all, b, got, want)
			}
			for i, p := range m.Params() {
				if !testutil.SameBits(p.Grad.Data, grads[i]) {
					t.Errorf("all = %v, batch %d: the gradient of parameter %d is not LossGradPadded's", all, b, i)
				}
			}
			replies, _ := m.LossPadded(tmpl.Pad(gpt.Padded{}, convs(b), false))
			if got := a.Loss(c.IDs, []int{b}); math.Float64bits(got) != math.Float64bits(replies) {
				t.Errorf("all = %v, batch %d: Loss = %v, want LossPadded's of the replies, %v", all, b, got, replies)
			}
		}
		several := append([]int{0, 3}, x.Val...) // two of train's batches and val's
		whole, _ := m.LossPadded(tmpl.Pad(gpt.Padded{}, convs(several...), false))
		if got := a.Loss(c.IDs, several); !(math.Abs(got-whole) <= 1e-12) {
			t.Errorf("all = %v: Loss of %d batches = %v, want that of one batch of all their conversations, %v", all, len(several), got, whole)
		}
		val, weight := m.LossPadded(tmpl.Pad(gpt.Padded{}, convs(x.Val...), false))
		if got, w := c.Chat.Loss(m, c.IDs, c.Chat.ValBatches()); !(math.Abs(got-val) <= 1e-12) || w != weight {
			t.Errorf("all = %v: Chat.Loss of val = %v of weight %v, want that of one batch of val's conversations, %v of %v", all, got, w, val, weight)
		}
	}
	x, c := startChat(t, dir, smallChat())
	a := x.passes().(*batched)
	testutil.MustPanicWith(t, "LossGrad of two batches", "recipe: a fine-tune's step of 2 batches, want one", func() { a.LossGrad(c.IDs, []int{0, 1}) })
	testutil.MustPanicWith(t, "Loss past the batches", "recipe: a fine-tune's position", func() { a.Loss(c.IDs, []int{len(c.Chat.Batches)}) })
	testutil.MustPanicWith(t, "LossGrad before the batches", "recipe: a fine-tune's position -1", func() { a.LossGrad(c.IDs, []int{-1}) })
}

// TestNewChat: New's run of a chat corpus numbers its batches, train's
// [0, n_train) and val's after them, draws them by epochs, and trains and
// scores through the adapter, over the GPU's passes where Passes is set.
func TestNewChat(t *testing.T) {
	dir, _ := chatFiles(t)
	x, c := startChat(t, dir, smallChat())
	n := c.Chat.TrainBatches
	if x.Train.Len() != n || x.Train.At(0) != 0 || x.Train.At(n-1) != n-1 || !slices.Equal(x.Val, c.Chat.ValBatches()) || x.Val[0] != n ||
		len(x.Val) != len(c.Chat.Batches)-n || !x.TC.Epochs || x.TC.TrainSample != nil || x.TC.Batch != 1 {
		t.Errorf("Train %v, Val %v, Epochs %v, TrainSample %v; want [0, %d), the rest, true and nil", x.Train.Runs(), x.Val, x.TC.Epochs, x.TC.TrainSample, n)
	}
	if a, ok := x.passes().(*batched); !ok || a.padder != x.Model.(*gpt.Model) || a.all {
		t.Errorf("the passes are %T, want the adapter over the model's own", x.passes())
	}
	p := &counted{Model: x.Model.(*gpt.Model)}
	x.Passes = p
	if a, ok := x.passes().(*batched); !ok || a.padder != Passes(p) {
		t.Errorf("with Passes the passes are %T, want the adapter over them", x.passes())
	}
	if y := New(smallGPT(), mustLoad(t, testutil.CorpusDir(t, abText), smallGPT())); y.TC.Epochs {
		t.Error("a GPT on a text draws its batches by epochs")
	}
}

// padOf returns batch b of the chat corpus c as Pad makes it, with
// AppendWeights' weights at all.
func padOf(c *Corpus, b int, all bool) gpt.Padded {
	var convs [][]uint16
	for _, s := range c.Chat.Batches[b] {
		convs = append(convs, c.IDs[s.Lo:s.Hi])
	}
	return c.Chat.Template.Pad(gpt.Padded{}, convs, all)
}

// TestReplies: the positions that Targets gives of a chat corpus's batches,
// the replies', are those of the targets of weight 1 of their padded batches,
// in order: the id at each is that row's target. On any other corpus they are
// the positions given.
func TestReplies(t *testing.T) {
	dir, _ := chatFiles(t)
	c := mustLoad(t, dir, smallChat())
	bs := []int{0, c.Chat.TrainBatches, 1} // a batch of train's, val's first, and train's next
	var want []uint16
	for _, b := range bs {
		p := padOf(c, b, false)
		for r, w := range p.W {
			if w == 1 {
				want = append(want, p.Y[r])
			}
		}
	}
	pos := c.Targets(bs)
	got := make([]uint16, len(pos))
	for i, q := range pos {
		got[i] = c.IDs[q]
	}
	if len(want) == 0 || !slices.Equal(got, want) {
		t.Errorf("the ids at the replies' positions are %v, want the targets of weight 1, %v", got, want)
	}
	plain, pos := mustLoad(t, testutil.CorpusDir(t, abText), smallGPT()), []int{9, 3, 5}
	if got := plain.Targets(pos); !slices.Equal(got, pos) {
		t.Errorf("Targets(%v) on characters = %v, want the same positions", pos, got)
	}
}

// mustLoad returns Load's corpus of r from dir.
func mustLoad(t *testing.T, dir string, r Recipe) *Corpus {
	t.Helper()
	c, err := Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// TestFromBase (D5 of tasks/12-finetune.md): a fine-tune starts from GPT-2
// grown by the three chat tokens at the mean of its table: every weight of
// the run's model is the grown GPT-2's, the old rows of the table GPT-2's own,
// and the three new rows the mean, as gpt.Model.Grow computes it.
func TestFromBase(t *testing.T) {
	dir, _ := chatFiles(t)
	x, _ := startChat(t, dir, smallChat())
	base, _, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	old := slices.Clone(base.Params()[0].W.Data) // the table C
	base.Grow(3)
	for i, p := range x.Model.Params() {
		if !testutil.SameBits(p.W.Data, base.Params()[i].W.Data) {
			t.Errorf("parameter %d is not the grown GPT-2's", i)
		}
	}
	c := x.Model.Params()[0].W.Data
	if d := chatShape.D; !testutil.SameBits(c[:len(old)], old) || len(c) != len(old)+3*d {
		t.Errorf("the table holds %d numbers, want GPT-2's %d and three rows of %d", len(c), len(old), d)
	}
}

// TestFromBaseErrors: FromBase refuses a recipe without a base, a run that
// resumes, a corpus in another tokenizer, a base of another V than its
// tokenizer's, and a recipe whose shape is not the base's, leaving the base
// and the run's model as they were.
func TestFromBaseErrors(t *testing.T) {
	dir, _ := chatFiles(t)
	base, tok, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	vocab, merges := gpt2test.TokenizerFiles(chatShape.V - 1)
	other, err := tokenizer.ReadGPT2(bytes.NewReader(vocab), bytes.NewReader(merges))
	if err != nil {
		t.Fatal(err)
	}
	wider, _, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	wider.Grow(1)
	for _, tt := range []struct {
		name   string
		change func(r *Recipe)
		tok    *tokenizer.BPE
		from   bool
		want   string
		base   *gpt.Model // nil: GPT-2 as loaded
	}{
		{"no base", func(r *Recipe) { r.Base = "" }, tok, false, "the recipe has no base to start from", nil},
		{"resumed", func(r *Recipe) {}, tok, true, "the run resumes at step 4, from its checkpoint's weights", nil},
		{"another tokenizer", func(r *Recipe) {}, other, false, "the tokenizer of oasst is not gpt2's with the chat tokens (run go run ./cmd/tokenize -corpus oasst -gpt2 -out data/tokens)", nil},
		{"another shape", func(r *Recipe) { r.Emb, r.Heads = 8, 2 }, tok, false, "base gpt2 grown to V = 303 is the model", nil},
		{"another window", func(r *Recipe) { r.Context = 16 }, tok, false, "base gpt2 grown to V = 303 is the model", nil},
		{"another V", func(r *Recipe) {}, tok, false, "base gpt2 has V = 301 and its tokenizer 300 ids", wider},
	} {
		r := smallChat()
		tt.change(&r)
		c := mustLoad(t, dir, r)
		x := New(r, c)
		if tt.from {
			x.TC.From = &trainer.State{Step: 4}
		}
		var before [][]float32
		for _, p := range x.Model.Params() {
			before = append(before, slices.Clone(p.W.Data))
		}
		b := base
		if tt.base != nil {
			b = tt.base
		}
		if err := x.FromBase(c, b, tt.tok); err == nil || !strings.HasPrefix(err.Error(), tt.want) {
			t.Errorf("%s: FromBase = %v, want %q", tt.name, err, tt.want)
		}
		for i, p := range x.Model.Params() {
			if !testutil.SameBits(p.W.Data, before[i]) {
				t.Errorf("%s: parameter %d changed", tt.name, i)
			}
		}
		if base.Config.V != chatShape.V {
			t.Errorf("%s: the base grew to V = %d", tt.name, base.Config.V)
		}
	}
}

// chatTrained trains x on c through its passes with x.TC, writing its
// checkpoint at every point into path, and closing Done after the point at step
// stop (−1: never). It returns the log as CSV.
func chatTrained(t *testing.T, x *Run, c *Corpus, path string, stop int) []byte {
	t.Helper()
	done := make(chan struct{})
	x.TC.Done = done
	x.TC.Report = func(p trainer.Point) {
		if p.Step == stop {
			close(done)
		}
	}
	x.TC.Save = func(st trainer.State) error { return x.WriteCheckpoint(path, st) }
	var b bytes.Buffer
	if err := trainer.WriteCSV(&b, trainer.Run(x.passes(), c.IDs, x.Train, x.Val, x.Opt, x.TC)); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// TestResumeChat (done-when 4 of tasks/12-finetune.md): a fine-tune stopped
// after its point at step 0, 8 or 16 and resumed from the checkpoint written
// there writes the log of the run straight through, to the byte, and its last
// checkpoint, to the byte, with GPT-2's files gone: the recipe builds the
// grown model, and the checkpoint holds its weights. Steps 8 and 16 are inside
// the first and the second epoch of 15 batches.
func TestResumeChat(t *testing.T) {
	dir, _ := chatFiles(t)
	tmp := t.TempDir()
	r := smallChat()
	x, c := startChat(t, dir, r)
	if n := c.Chat.TrainBatches; r.Steps <= n || r.Steps%n == 0 {
		t.Fatalf("%d steps over %d batches, want an epoch and a part of another", r.Steps, n)
	}
	straight := filepath.Join(tmp, "straight.ckpt")
	want := chatTrained(t, x, c, straight, -1)
	wantFile, err := os.ReadFile(straight)
	if err != nil {
		t.Fatal(err)
	}
	stopped := map[int]string{}
	for _, stop := range []int{0, 8, 16} {
		y, again := startChat(t, dir, r)
		stopped[stop] = filepath.Join(tmp, fmt.Sprintf("stopped-%d.ckpt", stop))
		chatTrained(t, y, again, stopped[stop], stop)
	}
	for _, name := range []string{"gpt2", "gpt2-config", "gpt2-vocab", "gpt2-merges"} {
		if err := os.Remove(gpt2test.Path(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	for _, stop := range []int{0, 8, 16} {
		y, again, err := Resume(stopped[stop], dir)
		if err != nil {
			t.Fatal(err)
		}
		resumed := filepath.Join(tmp, fmt.Sprintf("resumed-%d.ckpt", stop))
		if got := chatTrained(t, y, again, resumed, -1); !bytes.Equal(got, want) {
			t.Errorf("resumed at step %d, the log\n%s\nwant the run's straight through\n%s", stop, got, want)
		}
		if end, err := os.ReadFile(resumed); err != nil || !bytes.Equal(end, wantFile) {
			t.Errorf("resumed at step %d, the last checkpoint differs from the run's straight through (%v)", stop, err)
		}
	}
}

// TestReportChat (D10 of tasks/12-finetune.md): the report of a fine-tune
// counts the conversations, what the cut drops and the batches with their
// pads, as Pad's batches hold them, names the base and the loss, counts its
// steps in batches, its epochs in train's batches and its speed in the padded
// ids of train's mean batch, and ends with the losses of the replies of the
// train sample's batches and of all of val's, which are the log's last. Val
// falls from GPT-2 grown to the model fine-tuned. With PromptLoss the loss
// line says so, and the log still scores the replies.
func TestReportChat(t *testing.T) {
	dir, _ := chatFiles(t)
	for _, all := range []bool{false, true} {
		r := smallChat()
		r.PromptLoss = all
		x, c := startChat(t, dir, r)
		calls := 0
		x.Clock = func() time.Time { calls++; return time.Unix(int64(calls), 0) } // a second a call: each step takes one
		var b strings.Builder
		log := x.TrainAndReport(cli.NewPrinter(&b), c)
		got := b.String()
		ch, n := c.Chat, c.Chat.TrainBatches
		var ids, pads, trainIDs int // the padded ids of Pad's batches, their pads, and train's ids
		for k := range ch.Batches {
			p := padOf(c, k, true) // with all, a row weighs 0 only if it predicts <|endoftext|>: a pad's
			ids += len(p.W)
			for _, w := range p.W {
				if w == 0 {
					pads++
				}
			}
			if k < n {
				trainIDs += len(p.W)
			}
		}
		train, val := c.Targets(x.TC.Sample(x.Train, x.Val)), c.Targets(x.Val)
		loss := "the replies' ids and their <|end|>"
		if all {
			loss = "every id but the pads (prompt-loss), the log's on the replies' ids and their <|end|>"
		}
		last := log[len(log)-1]
		for _, line := range []string{
			fmt.Sprintf("oasst: %d tokens in 40 conversations, V = 303 distinct (ln V = 5.7137 nats)\n", len(c.IDs)),
			fmt.Sprintf("split by conversations: train 36, val 2, test 2; cut to their whole exchanges in T + 1 = 33 ids, which drops %d, %d and %d whose first exchange is longer\n",
				ch.Dropped[0], ch.Dropped[1], ch.Dropped[2]),
			fmt.Sprintf("batches of at most 64 padded ids: train %d, val %d, %.1f%% of their ids pads\n", n, len(ch.Batches)-n, 100*float64(pads)/float64(ids)),
			"loss on " + loss + "; bits per byte of the replies' text\n",
			fmt.Sprintf("model: T = 32, d = 16, h = 2, L = 2, V = 303, from gpt2: %d parameters\n", x.Model.NumParams()),
			fmt.Sprintf("training: 20 steps of one batch, from %d (%.2f epochs), lr 0.003, warmup 2 steps, cosine to lr/10 at step 20, AdamW, β₂ 0.95, weight decay 0, clip at norm 1, seed 1\n",
				n, 20/float64(n)),
			fmt.Sprintf("  %d tokens/s\n", trainIDs/n), // train's mean batch a second
			fmt.Sprintf("train loss %.4f nats", last.Train),
			fmt.Sprintf(" (the replies of %d batches, %d targets)\n", len(x.TC.Sample(x.Train, x.Val)), len(train)),
			fmt.Sprintf("val   loss %.4f nats", last.Val),
			fmt.Sprintf(" (the replies of all %d batches, %d targets)\n", len(x.Val), len(val)),
		} {
			if !strings.Contains(got, line) {
				t.Errorf("all = %v: the report\n%s\nwant a line with %q", all, got, line)
			}
		}
		if strings.Contains(got, "baseline") || !strings.HasSuffix(got, fmt.Sprintf(" (the replies of all %d batches, %d targets)\n", len(x.Val), len(val))) {
			t.Errorf("all = %v: the report has a baseline, or does not end with val's line", all)
		}
		if !(last.Val < log[0].Val) || last.Diverged() {
			t.Errorf("all = %v: val went from %v to %v, want it to fall", all, log[0].Val, last.Val)
		}
		if all {
			t.Logf("the report with prompt-loss:\n%s", got)
		}
	}
}

// TestChatPrompt: a chat corpus's prompt is the text as a user's turn, then
// <|assistant|>; and its bits per byte count the losses of the template's
// tokens and not their bytes.
func TestChatPrompt(t *testing.T) {
	dir, tmpl := chatFiles(t)
	c := mustLoad(t, dir, smallChat())
	got, err := c.Prompt("ab ba", 1)
	if want := tmpl.Prompt(chat.Conversation{{Role: chat.User, Text: "ab ba"}}); err != nil || !slices.Equal(got, want) {
		t.Errorf("Prompt = %v (%v), want %v", got, err, want)
	}
	s := c.Chat.Parts[0][0]
	end := s.Hi - 1 // the last reply's <|end|>
	text := end - 1 // its last id, a byte of text
	if !tmpl.Special(c.IDs[end]) || tmpl.Special(c.IDs[text]) {
		t.Fatalf("the ids at %d and %d are %d and %d, want text and <|end|>", text, end, c.IDs[text], c.IDs[end])
	}
	bytesOf, _ := c.Tok.Decode([]int{int(c.IDs[text])})
	if got, want := c.BitsPerNat([]int{text, end}), 2/(math.Ln2*float64(len(bytesOf))); !(math.Abs(got-want) <= 1e-15*want) {
		t.Errorf("BitsPerNat of a text id and <|end|> = %v, want two losses over the text's %d bytes, %v", got, len(bytesOf), want)
	}
}

// TestRealChat: OASST1's conversations as a fine-tune of GPT-2 reads them, at
// T = 1,024 and a budget of 4,096 padded ids (D7 of tasks/12-finetune.md):
// step 3's split by tree, 3,302, 183 and 183; D7's cut, which drops 51 of the
// 3,668 and keeps 3,617; and the batches of train and val, whose train D7
// put at about 308 an epoch. Skipped without cmd/tokenize -corpus oasst
// -gpt2's files.
func TestRealChat(t *testing.T) {
	r := smallChat()
	r.Vocab, r.Context, r.Emb, r.Layers, r.Heads, r.Budget = 50260, 1024, 768, 12, 12, 4096
	c, err := Load(testutil.DataDir, r)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	ch := c.Chat
	var kept, dropped [3]int
	for i := range 3 {
		kept[i], dropped[i] = len(ch.Parts[i]), ch.Dropped[i]
	}
	if kept[0]+dropped[0] != 3302 || kept[1]+dropped[1] != 183 || kept[2]+dropped[2] != 183 || kept[0]+kept[1]+kept[2] != 3617 {
		t.Errorf("conversations kept %v and dropped %v, want parts of 3302, 183 and 183, and 3617 kept", kept, dropped)
	}
	train := make([]int, ch.TrainBatches)
	for b := range train {
		train[b] = b
	}
	ids, rows := ch.padded(train)
	vids, vrows := ch.padded(c.Chat.ValBatches())
	t.Logf("kept %v, dropped %v; batches: train %d, %d padded ids, %.2f%% pads, %d an epoch's mean; val %d, %d padded ids, %.2f%% pads",
		kept, dropped, ch.TrainBatches, ids, 100*float64(ids-rows)/float64(ids), ids/ch.TrainBatches,
		len(ch.Batches)-ch.TrainBatches, vids, 100*float64(vids-vrows)/float64(vids))
	if !(ch.TrainBatches > 290 && ch.TrainBatches < 330) {
		t.Errorf("%d train batches, D7 put about 308", ch.TrainBatches)
	}
	var b strings.Builder
	c.describeChat(cli.NewPrinter(&b), r)
	t.Logf("the report's lines:\n%s", b.String())
}

// TestLargestPass (D9 of tasks/12b-cuda.md): the shape that bounds every
// training pass of a run. A GPT on windows at Batch = 4 and Accum = 2 trains
// on micro-batches of 2 windows of T: 2T rows in windows of T. On a chat
// corpus every batch, of train and of val, padded as the run pads it
// (chat.Template.Pad), has at most n rows in windows of at most t, and some
// batch has n rows and some its window t: the bound is no looser than the
// batches. Two batches may bound it apart: of a train batch of T conversations
// of windows of 2 and a val batch of windows of T − 1 and 2, n is the first's
// 2T rows and t the second's T − 1, its longest window's, not its last's. An
// MLP's run panics.
func TestLargestPass(t *testing.T) {
	r := smallGPT()
	r.Accum = 2
	x := New(r, mustLoad(t, testutil.CorpusDir(t, abText), r))
	if n, tt := x.LargestPass(); n != 2*r.Context || tt != r.Context {
		t.Errorf("LargestPass of %d windows of %d in %d micro-batches = %d rows in windows of %d, want %d in %d",
			r.Batch, r.Context, r.Accum, n, tt, 2*r.Context, r.Context)
	}

	dir, _ := chatFiles(t)
	x, c := startChat(t, dir, smallChat())
	n, tt := x.LargestPass()
	var p gpt.Padded
	rows, window := 0, 0
	for b := range x.chat.Batches {
		p, _ = x.chat.pad(p, nil, c.IDs, b, false)
		if len(p.X) > n || p.T > tt {
			t.Errorf("batch %d pads to %d rows in windows of %d, past LargestPass's %d in %d", b, len(p.X), p.T, n, tt)
		}
		rows, window = max(rows, len(p.X)), max(window, p.T)
	}
	if n != rows || tt != window {
		t.Errorf("LargestPass = %d rows in windows of %d, want the batches' most, %d in %d", n, tt, rows, window)
	}
	t.Logf("%d batches at a budget of %d: at most %d rows, in windows of at most %d", len(x.chat.Batches), x.Recipe.Budget, n, tt)

	conv := func(rows int) dataset.Range { return dataset.Range{Lo: 0, Hi: rows + 1} } // a conversation's span of a window of rows
	long := x.Recipe.Context - 1
	x.chat.Batches = [][]dataset.Range{slices.Repeat([]dataset.Range{conv(2)}, long+1), {conv(long), conv(2)}}
	x.chat.TrainBatches = 1
	if n, tt := x.LargestPass(); n != 2*(long+1) || tt != long {
		t.Errorf("LargestPass of train's batch of %d windows of 2 and val's of %d and 2 = %d rows in windows of %d, want %d in %d",
			long+1, long, n, tt, 2*(long+1), long)
	}

	m := New(small(), mustLoad(t, testutil.CorpusDir(t, abText), small()))
	testutil.MustPanicWith(t, "an MLP's run", "recipe: LargestPass of an mlp's run", func() { m.LargestPass() })
}
