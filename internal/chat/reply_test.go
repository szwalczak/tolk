package chat

import (
	"fmt"
	"iter"
	"math"
	"slices"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// The tests of the replies (D12 of tasks/12-finetune.md), on newTemplate's
// tokenizer of no merges, whose ids below 256 are bytes: the template, and the
// plain template of the same tokenizer, whose <|endoftext|> is eot.

// newPlain returns the plain template of newTemplate's tokenizer of the given
// merges.
func newPlain(t testing.TB, merges int) *Plain {
	t.Helper()
	p, err := NewPlain(newTemplate(t, merges).tok)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// text returns the ids of s, one a byte, in a tokenizer of no merges.
func text(s string) []uint16 {
	ids := make([]uint16, len(s))
	for i := range len(s) {
		ids[i] = uint16(s[i])
	}
	return ids
}

// r is a Reply of the text ids [a, b), the end ids [b, c) and the given bytes.
func r(a, b, c, bytes int) Reply {
	return Reply{Text: dataset.Range{Lo: a, Hi: b}, End: dataset.Range{Lo: b, Hi: c}, Bytes: bytes}
}

func TestStopString(t *testing.T) {
	for s, want := range map[Stop]string{Open: "open", EndOfTurn: "end of turn", EndOfText: "end of text", RoleToken: "role token", Halted: "halted", 5: "Stop(5)", -1: "Stop(-1)"} {
		if got := s.String(); got != want {
			t.Errorf("Stop(%d).String() = %q, want %q", int(s), got, want)
		}
	}
}

// TestTemplateReplies: the replies of conversations written by hand lie
// between each <|assistant|> and its <|end|>, with their bytes; a reply's text
// and end are the rows of weight 1 of AppendWeights, in every one of
// encodeTests and of FuzzChat's seeds.
func TestTemplateReplies(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for _, tt := range []struct {
		c    Conversation
		want []Reply
	}{
		{nil, nil},
		{conv("hi"), nil},
		{conv("hi", "yo"), []Reply{r(6, 8, 9, 2)}},
		{conv("a", "bc", "d", ""), []Reply{r(5, 7, 8, 2), r(12, 12, 13, 0)}},
		{Conversation{{Assistant, "ab"}, {Assistant, "ł"}}, []Reply{r(2, 4, 5, 2), r(6, 8, 9, 2)}},
	} {
		ids, rs := tmpl.Replies(tt.c)
		if !slices.Equal(ids, tmpl.Encode(tt.c)) || !slices.Equal(rs, tt.want) {
			t.Errorf("Replies(%q) = %v, %v; want Encode's ids and %v", tt.c, ids, rs, tt.want)
		}
	}
	for _, tt := range encodeTests {
		for _, tmpl := range []*Template{tmpl, newTemplate(t, 60)} {
			ids, rs := tmpl.Replies(tt.c)
			w := tmpl.AppendWeights(nil, ids, false)
			var rows []float32 // the weight of each target by the replies
			for range len(ids) - 1 {
				rows = append(rows, 0)
			}
			for _, r := range rs {
				for i := r.Text.Lo; i < r.End.Hi; i++ {
					rows[i-1] = 1
				}
				if r.End.Hi-r.End.Lo != 1 || ids[r.End.Lo] != tmpl.end {
					t.Errorf("%s: the reply %v does not end at one <|end|>", tt.name, r)
				}
			}
			if !slices.Equal(w, rows) {
				t.Errorf("%s: the replies' rows %v, want AppendWeights's %v", tt.name, rows, w)
			}
		}
	}
}

// TestTemplateEnded: a reply ends at its first <|end|>, and at nothing else.
func TestTemplateEnded(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for _, tt := range []struct {
		ids, want string
		stop      Stop
	}{
		{"", "", Open},
		{"ab", "ab", Open},
		{"abN", "ab", EndOfTurn},
		{"aNbN", "a", EndOfTurn},
		{"N", "", EndOfTurn},
		{"aEbUcA", "aEbUcA", Open},
	} {
		got, stop := tmpl.Ended(spelled(tt.ids))
		if !slices.Equal(got, spelled(tt.want)) || stop != tt.stop {
			t.Errorf("Ended(%s) = %v, %v; want %s and %v", tt.ids, got, stop, tt.want, tt.stop)
		}
	}
}

// TestNewPlain: NewPlain refuses a tokenizer without <|endoftext|> or of more
// than 65,536 ids, and takes one of exactly 65,536 and GPT2Chat's, whose other
// special tokens are text to it.
func TestNewPlain(t *testing.T) {
	none, _, err := tokenizer.TrainBPE(tokenizer.NewWords(tokenizer.SplitGPT2), 0, tokenizer.End)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name string
		tok  *tokenizer.BPE
		want string
	}{
		{"no <|endoftext|>", none, "the tokenizer has no special token <|endoftext|>"},
		{"65,537 ids", bigBPE(t, 1<<16-256), "V = 65537, and a uint16 holds at most 65536 ids"},
	} {
		p, err := NewPlain(tt.tok)
		if p != nil || err == nil || err.Error() != "chat: NewPlain: "+tt.want {
			t.Errorf("%s: NewPlain = %v, %v; want nil and %q", tt.name, p, err, tt.want)
		}
	}
	p, err := NewPlain(bigBPE(t, 1<<16-256-1))
	if err != nil || p.eot != 65535 {
		t.Errorf("at V = 65,536: NewPlain = %v, %v; want <|endoftext|> at 65535", p, err)
	}
	if p := newPlain(t, 0); p.eot != eot {
		t.Errorf("GPT2Chat's tokenizer: <|endoftext|> = %d, want %d", p.eot, eot)
	}
}

// TestPlainReplies: conversations written by hand in the plain template, of
// no merges, where an id is a byte: each turn is its label, a space and its
// text, and a newline, and the user's label ends the conversation. A reply is
// its space and its text, and its end the newline and the next label, which
// is the user's when turns alternate. With merges, each piece is encoded
// alone.
func TestPlainReplies(t *testing.T) {
	p := newPlain(t, 0)
	for _, tt := range []struct {
		c    Conversation
		text string
		want []Reply
	}{
		{nil, "User:", nil},
		{conv("hi"), "User: hi\nUser:", nil},
		{conv("hi", "yo"), "User: hi\nAssistant: yo\nUser:", []Reply{r(20, 23, 29, 2)}},
		{conv("a", "bc", "d", ""), "User: a\nAssistant: bc\nUser: d\nAssistant: \nUser:",
			[]Reply{r(19, 22, 28, 2), r(41, 42, 48, 0)}},
		{Conversation{{Assistant, "ab"}, {Assistant, "ł"}}, "Assistant: ab\nAssistant: ł\nUser:",
			[]Reply{r(11, 14, 25, 2), r(25, 28, 34, 2)}},
	} {
		ids, rs := p.Replies(tt.c)
		if want := append([]uint16{eot}, text(tt.text)...); !slices.Equal(ids, want) || !slices.Equal(rs, tt.want) {
			t.Errorf("Replies(%q) = %v, %v; want <|endoftext|>%q and %v", tt.c, ids, rs, tt.text, tt.want)
		}
	}

	m := newPlain(t, 60)
	c := conv("What is a prime?", "A number.", "Why?")
	var want []uint16
	for _, s := range []string{"User:", " What is a prime?", "\n", "Assistant:", " A number.", "\n", "User:", " Why?", "\n", "User:"} {
		want = append(want, encode(m.tok, s)...)
	}
	if ids, _ := m.Replies(c); !slices.Equal(ids, append([]uint16{m.eot}, want...)) {
		t.Errorf("with 60 merges: Replies(%q) = %v, want each piece alone, %v", c, ids, want)
	}
	ids, rs := m.Replies(c)
	if got, _ := m.tok.Decode(dataset.Ints(ids[rs[0].Text.Lo:rs[0].Text.Hi])); got != " A number." {
		t.Errorf("with 60 merges: the reply's ids decode to %q, want %q", got, " A number.")
	}
	if got, _ := m.tok.Decode(dataset.Ints(ids[rs[0].End.Lo:rs[0].End.Hi])); got != plainEnd {
		t.Errorf("with 60 merges: the reply's end decodes to %q, want %q", got, plainEnd)
	}
	testutil.MustPanicWith(t, "Replies of Role(2)", "chat: Plain: turn 1 has the role Role(2)", func() {
		p.Replies(Conversation{{User, "a"}, {2, "b"}})
	})
}

// TestPlainPrompt: a conversation, then the assistant's label, which a reply
// continues with a space.
func TestPlainPrompt(t *testing.T) {
	p := newPlain(t, 0)
	for _, tt := range []struct {
		c    Conversation
		want string
	}{
		{nil, "Assistant:"},
		{conv("hi"), "User: hi\nAssistant:"},
		{conv("a", "b", "c"), "User: a\nAssistant: b\nUser: c\nAssistant:"},
	} {
		if got := p.Prompt(tt.c); !slices.Equal(got, append([]uint16{eot}, text(tt.want)...)) {
			t.Errorf("Prompt(%q) = %v, want <|endoftext|>%q", tt.c, got, tt.want)
		}
	}
	testutil.MustPanicWith(t, "Prompt of Role(-1)", "chat: Plain: turn 0 has the role Role(-1)", func() {
		p.Prompt(Conversation{{-1, "a"}})
	})
}

// TestPlainEnded: a reply ends at the first "\nUser:" before any
// <|endoftext|>, or at that <|endoftext|>; "\nUser" alone, "User:" without its
// newline, and the label after an <|endoftext|> do not end it. An id that
// holds whitespace and the newline goes with the end.
func TestPlainEnded(t *testing.T) {
	p := newPlain(t, 0)
	e := string(rune(0x100)) // eot, as text converts it below
	ids := func(s string) []uint16 {
		var ids []uint16
		for _, r := range s {
			ids = append(ids, uint16(r))
		}
		return ids
	}
	for _, tt := range []struct {
		ids, want string
		stop      Stop
	}{
		{"", "", Open},
		{"abc", "abc", Open},
		{"ab\nUser: x", "ab", EndOfTurn},
		{"\nUser:", "", EndOfTurn},
		{"ab\nUser", "ab\nUser", Open},
		{"abUser:", "abUser:", Open},
		{"a\n\nUser:", "a\n", EndOfTurn},
		{"a\nUser:\nUser:", "a", EndOfTurn},
		{"ab" + e + "c", "ab", EndOfText},
		{e, "", EndOfText},
		{"a\nUser:" + e, "a", EndOfTurn},
		{"a" + e + "\nUser:", "a", EndOfText},
		{"a\nUs" + e + "er:", "a\nUs", EndOfText},
	} {
		got, stop := p.Ended(ids(tt.ids))
		if !slices.Equal(got, ids(tt.want)) || stop != tt.stop {
			t.Errorf("Ended(%q) = %v, %v; want %q and %v", tt.ids, got, stop, tt.want, tt.stop)
		}
	}

	w := tokenizer.NewWords(tokenizer.SplitNone) // " \n" is id 256, <|endoftext|> 257
	w.Count[" \n"] = 1
	tok, _, err := tokenizer.TrainBPE(w, 1, tokenizer.EndOfText)
	if err != nil {
		t.Fatal(err)
	}
	q, err := NewPlain(tok)
	if err != nil {
		t.Fatal(err)
	}
	got, stop := q.Ended(append([]uint16{'a', 256}, text("User:")...))
	if !slices.Equal(got, text("a")) || stop != EndOfTurn {
		t.Errorf(`Ended of "a", " \n" and "User:" = %v, %v; want "a" and %v`, got, stop, EndOfTurn)
	}
	testutil.MustPanicWith(t, "Ended of an id past V", "chat: Plain.Ended: tokenizer: Decode: id 258", func() { q.Ended([]uint16{'a', 258}) })
}

// TestCut: conversations cut by hand to n ids in each format and in both; Cut
// in the template alone is Fit's cut of Encode, at every n, on encodeTests and
// on conversations of the prompts; and in both formats the cut fits both, and
// its next reply does not fit one of them.
func TestCut(t *testing.T) {
	tmpl, p := newTemplate(t, 0), newPlain(t, 0)
	c := conv("ab", "cd", "e", "f", "g") // the template: 9 ids to the first reply, 15 to the second; the plain one: 29 and 50
	for _, tt := range []struct {
		n    int
		fs   []Format
		want int
	}{
		{100, []Format{tmpl}, 4},
		{15, []Format{tmpl}, 4},
		{14, []Format{tmpl}, 2},
		{9, []Format{tmpl}, 2},
		{8, []Format{tmpl}, 0},
		{50, []Format{p}, 4},
		{49, []Format{p}, 2},
		{28, []Format{p}, 0},
		{29, []Format{tmpl, p}, 2},
		{49, []Format{p, tmpl}, 2},
		{50, []Format{tmpl, p}, 4},
		{8, nil, 4},
	} {
		if got := Cut(c, tt.n, tt.fs...); !slices.Equal(got, c[:tt.want]) {
			t.Errorf("Cut(%d, %d formats) = %q, want the first %d turns", tt.n, len(tt.fs), got, tt.want)
		}
	}
	if got := Cut(c, 8, tmpl); got != nil {
		t.Errorf("Cut(8) = %#v, want nil", got)
	}

	var cs []Conversation
	for _, tt := range encodeTests {
		cs = append(cs, tt.c)
	}
	for k := range len(prompts) - 3 {
		cs = append(cs, conv(prompts[k:k+4]...), conv(prompts[k:k+3]...))
	}
	for _, tmpl := range []*Template{tmpl, newTemplate(t, 60)} {
		for _, c := range cs {
			ids := tmpl.Encode(c)
			for n := range len(ids) + 2 {
				fit := tmpl.Fit(ids, n)
				got := Cut(c, n, tmpl)
				if fit == 0 && got != nil || fit > 0 && !slices.Equal(tmpl.Encode(got), ids[:fit]) {
					t.Errorf("Cut(%q, %d) = %q, want Fit's %d ids", c, n, got, fit)
				}
			}
		}
	}
	for _, c := range cs {
		for n := range 200 {
			got := Cut(c, n, tmpl, p)
			for _, f := range []Format{tmpl, p} {
				if ids, _ := f.Replies(got); got != nil && len(ids) > n {
					t.Errorf("Cut(%q, %d) = %q, which writes %d ids", c, n, got, len(ids))
				}
			}
			next := len(got) + 1 // the next reply's turns
			for next < len(c) && c[next-1].Role != Assistant {
				next++
			}
			if next <= len(c) && c[next-1].Role == Assistant {
				a, _ := tmpl.Replies(c[:next])
				b, _ := p.Replies(c[:next])
				if len(a) <= n && len(b) <= n {
					t.Errorf("Cut(%q, %d) = %d turns, and %d fit both", c, n, len(got), next)
				}
			}
		}
	}
}

// scoreModel is a small GPT of newTemplate's 260 ids, whose window holds the
// conversations of scoreConversations in both formats.
func scoreModel() *gpt.Model {
	return gpt.New(gpt.Config{V: 260, T: 128, D: 16, Heads: 2, L: 2}, tensor.NewRNG(7))
}

// scoreConversations returns 100 conversations of one to three exchanges of
// texts cut from the prompts, the first a user's turn alone, so that they run
// in two batches or more at T·EvalWindows(T) = 128·32 padded ids in both
// formats.
func scoreConversations() []Conversation {
	cs := []Conversation{conv("hi")}
	for k := range 99 {
		n := 2 * (1 + k%3)
		var texts []string
		for j := range n {
			texts = append(texts, prompts[(k+j)%len(prompts)][:1+(k*j)%9])
		}
		cs = append(cs, conv(texts...))
	}
	return cs
}

// alone returns the loss of each id of ids that the window of ids alone
// predicts, at its index: losses[i] = ℓ of ids[i], for i ≥ 1.
func alone(m *gpt.Model, ids []uint16) []float64 {
	t := len(ids) - 1
	var ce nn.CrossEntropy
	y := dataset.Ints(ids[1:])
	return append([]float64{0}, ce.AppendLosses(nil, m.LogitsAt(ids[:t], t, testutil.Span(0, t)), y)...)
}

// TestScore: every reply of 100 conversations, in both formats, scores as its
// conversation alone, to the bit, its losses summed in the order of its ids;
// in the template, the replies' mean is LossPadded's; a conversation without a
// reply scores none.
func TestScore(t *testing.T) {
	m, cs := scoreModel(), scoreConversations()
	for _, f := range []Format{newTemplate(t, 0), newPlain(t, 0)} {
		scored := Score(m, f, cs)
		if len(scored) != len(cs) || len(scored[0]) != 0 {
			t.Fatalf("%T: %d conversations scored, the first with %d replies; want %d and 0", f, len(scored), len(scored[0]), len(cs))
		}
		var lens []int // each conversation's rows
		for k, c := range cs {
			ids, rs := f.Replies(c)
			lens = append(lens, len(ids)-1)
			losses := alone(m, ids)
			if len(scored[k]) != len(rs) {
				t.Fatalf("%T: conversation %d: %d replies scored, want %d", f, k, len(scored[k]), len(rs))
			}
			for j, s := range scored[k] {
				var text, end float64
				for i := rs[j].Text.Lo; i < rs[j].Text.Hi; i++ {
					text += losses[i]
				}
				for i := rs[j].End.Lo; i < rs[j].End.Hi; i++ {
					end += losses[i]
				}
				if s.Reply != rs[j] || s.Text != text || s.End != end {
					t.Errorf("%T: conversation %d, reply %d: %+v, want %v, %v and %v alone", f, k, j, s, rs[j], text, end)
				}
			}
		}
		if n := len(Batches(lens, m.Config.T*m.Config.EvalWindows(m.Config.T))); n < 2 {
			t.Errorf("%T: %d batch, want the test to run several", f, n)
		}
	}

	tmpl := newTemplate(t, 0)
	scored := Score(m, tmpl, cs)
	for k, c := range cs[1:] {
		var sum, n float64
		for _, s := range scored[k+1] {
			sum += s.Text + s.End
			n += float64(s.Reply.Text.Hi - s.Reply.Text.Lo + s.Reply.End.Hi - s.Reply.End.Lo)
		}
		mean, w := m.LossPadded(tmpl.Pad(gpt.Padded{}, [][]uint16{tmpl.Encode(c)}, false))
		if err := math.Abs(sum/n - mean); w != n || !(err <= 1e-12*mean) {
			t.Errorf("conversation %d: the replies' mean %v of %v ids, want LossPadded's %v of %v", k+1, sum/n, n, mean, w)
		}
	}
	if got := Score(m, tmpl, nil); len(got) != 0 {
		t.Errorf("Score of no conversations = %v, want none", got)
	}
	if got := Score(m, tmpl, cs[:1]); len(got) != 1 || len(got[0]) != 0 {
		t.Errorf("Score of a user's turn alone, a batch without a reply = %v, want no reply", got)
	}
}

// spy is a Scorer that records the shape of each batch that it scores: its
// windows B and their rows t.
type spy struct {
	*gpt.Model
	shapes [][2]int
}

func (s *spy) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	s.shapes = append(s.shapes, [2]int{len(ids) / t, t})
	return s.Model.LogitsAt(ids, t, rows)
}

// TestScoreBatches: Score runs the batches of Batches at T·EvalWindows(T)
// padded ids, the longest first, each its windows padded to the longest, so
// that a batch keeps no more than EvalWindows(T) windows of T would.
func TestScoreBatches(t *testing.T) {
	m, cs := scoreModel(), scoreConversations()
	budget := m.Config.T * m.Config.EvalWindows(m.Config.T)
	for _, f := range []Format{newTemplate(t, 0), newPlain(t, 0)} {
		var lens []int
		for _, c := range cs {
			ids, _ := f.Replies(c)
			lens = append(lens, len(ids)-1)
		}
		var want [][2]int // every batch has a reply: cs[0], the one without, is in the shortest
		for _, b := range slices.Backward(Batches(lens, budget)) {
			want = append(want, [2]int{len(b), lens[b[len(b)-1]]})
		}
		s := &spy{Model: m}
		Score(s, f, cs)
		if !slices.Equal(s.shapes, want) {
			t.Errorf("%T: batches of (B, t) %v, want Batches' at %d padded ids, the longest first, %v", f, s.shapes, budget, want)
		}
	}
}

// TestScorePanics: a conversation of more than T + 1 ids, or of fewer than 2,
// panics, naming it; one of T + 1 ids is scored.
func TestScorePanics(t *testing.T) {
	m, tmpl := scoreModel(), newTemplate(t, 0)
	long := conv("a", strings.Repeat("b", 124)) // 1 + 3 + 126 = 130 ids
	for _, tt := range []struct {
		convs []Conversation
		want  string
	}{
		{[]Conversation{conv("a", "b"), long}, "chat: Score: conversation 1 has 130 ids, want 2 to T + 1 = 129"},
		{[]Conversation{nil}, "chat: Score: conversation 0 has 1 ids, want 2 to T + 1 = 129"},
	} {
		testutil.MustPanicWith(t, fmt.Sprintf("Score of %d conversations", len(tt.convs)), tt.want, func() { Score(m, tmpl, tt.convs) })
	}
	if got := Score(m, tmpl, []Conversation{conv("a", strings.Repeat("b", 123))}); len(got) != 1 || len(got[0]) != 1 {
		t.Errorf("Score of a conversation of 129 ids = %v, want its reply scored", got)
	}
}

// script is a Generator that yields its ids in order, whatever the prompt and
// the generator, and then panics with fails, if it is not "". It keeps the
// prompt, and counts the ids that its caller read.
type script struct {
	ids    []uint16
	fails  string
	prompt []uint16
	read   int
}

func (s *script) Generate(_ *tensor.RNG, prompt []uint16, _ *nn.Sampler) iter.Seq[uint16] {
	s.prompt = prompt
	return func(yield func(uint16) bool) {
		for _, id := range s.ids {
			if s.read++; !yield(id) {
				return
			}
		}
		if s.fails != "" {
			panic(s.fails)
		}
	}
}

// TestDraw: replies drawn from scripts stop at the format's end, which they
// drop, after reading it and nothing more, or at n ids; n = 0 reads none.
func TestDraw(t *testing.T) {
	tmpl, p := newTemplate(t, 0), newPlain(t, 0)
	for _, tt := range []struct {
		f    Format
		ids  []uint16
		n    int
		want []uint16
		stop Stop
		read int
		name string
	}{
		{tmpl, spelled("abNcd"), 10, spelled("ab"), EndOfTurn, 3, "template"},
		{tmpl, spelled("abNcd"), 2, spelled("ab"), Open, 2, "template"},
		{tmpl, spelled("abNcd"), 3, spelled("ab"), EndOfTurn, 3, "template"},
		{tmpl, spelled("abEcd"), 10, spelled("abEcd"), Open, 5, "template"},
		{tmpl, spelled("abNcd"), 0, nil, Open, 0, "template"},
		{p, text("ok\nUser: more"), 20, text("ok"), EndOfTurn, 8, "plain"},
		{p, append(text("ok"), eot, 'x'), 20, text("ok"), EndOfText, 3, "plain"},
		{p, text("ok\nUser: more"), 7, text("ok\nUser"), Open, 7, "plain"},
	} {
		s := &script{ids: tt.ids}
		got, stop := Draw(s, tt.f, tensor.NewRNG(1), []uint16{eot}, tt.n, nil)
		if !slices.Equal(got, tt.want) || stop != tt.stop || s.read != tt.read {
			t.Errorf("%s: Draw of %v at n = %d = %v, %v after %d ids; want %v, %v after %d",
				tt.name, tt.ids, tt.n, got, stop, s.read, tt.want, tt.stop, tt.read)
		}
	}
	testutil.MustPanicWith(t, "Draw at n = -1", "nn: TakeUntil: n = -1", func() { Draw(&script{}, tmpl, nil, nil, -1, nil) })
	testutil.MustPanicWith(t, "Draw of no prompt", "gpt: Generate: a prompt of 0 ids", func() {
		Draw(scoreModel(), tmpl, tensor.NewRNG(1), nil, 0, nil)
	})
}

// TestDrawModel: a reply drawn from a small GPT is Ended of Generate's ids of
// the same generator, in both formats, at three seeds; whether it ended or
// ran to n.
func TestDrawModel(t *testing.T) {
	m := scoreModel()
	s := &nn.Sampler{Temp: 1.5, TopP: 1}
	for _, f := range []Format{newTemplate(t, 0), newPlain(t, 0)} {
		prompt := f.Prompt(conv("What is a prime?"))
		n := m.Config.T - len(prompt)
		for seed := range uint64(3) {
			got, stop := Draw(m, f, tensor.NewRNG(seed), prompt, n, s)
			var ids []uint16
			for id := range m.Generate(tensor.NewRNG(seed), prompt, s) {
				if ids = append(ids, id); len(ids) == n {
					break
				}
			}
			want, wantStop := f.Ended(ids)
			if !slices.Equal(got, want) || stop != wantStop {
				t.Errorf("%T, seed %d: Draw = %v, %v; want Ended of Generate's %d ids, %v, %v", f, seed, got, stop, n, want, wantStop)
			}
		}
	}
}

// TestGPT2Plain writes a conversation in the plain template with GPT-2's
// tokenizer, read from its files (skips without them). Where no text begins or
// ends with whitespace, each piece encoded alone gives the ids of the whole
// text encoded at once, as GPT-2 would read the page; a reply's end is three
// ids, "\n", "User" and ":"; and each label is two ids, "User" or
// "Assistant" and ":", where our template has one token.
func TestGPT2Plain(t *testing.T) {
	gpt2, err := tokenizer.ReadGPT2(testutil.Fetched(t, "gpt2-vocab"), testutil.Fetched(t, "gpt2-merges"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := NewPlain(gpt2)
	if err != nil {
		t.Fatal(err)
	}
	c := conv("What is a prime?", "A number with exactly two divisors.", "Thanks!", "You're welcome.")
	ids, rs := p.Replies(c)
	whole, _ := gpt2.Encode("User: What is a prime?\nAssistant: A number with exactly two divisors.\nUser: Thanks!\nAssistant: You're welcome.\nUser:")
	if want := append([]uint16{50256}, dataset.Uint16s(whole)...); !slices.Equal(ids, want) {
		t.Errorf("Replies = %v, want the whole text's %v", ids, want)
	}
	for _, r := range rs {
		if end, _ := gpt2.Decode(dataset.Ints(ids[r.End.Lo:r.End.Hi])); r.End.Hi-r.End.Lo != 3 || end != plainEnd {
			t.Errorf("a reply's end is %v, %q; want 3 ids of %q", ids[r.End.Lo:r.End.Hi], end, plainEnd)
		}
	}
	for _, s := range []struct {
		label string
		n     int
	}{{userLabel, 2}, {assistantLabel, 2}} {
		if got := encode(p.tok, s.label); len(got) != s.n {
			t.Errorf("%q encodes to %v, want %d ids", s.label, got, s.n)
		}
	}
}
