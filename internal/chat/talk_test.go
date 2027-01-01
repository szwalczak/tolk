package chat

import (
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of a conversation (D2, D4 and D5 of tasks/13-conversation.md), on
// newTemplate's template of no merges, whose ids below 256 are bytes, and on a
// script, which draws ids written by hand.

// hear ranges over k's reply, drawn by g, and returns the texts it yields. It
// stops the reply after halt of them, or never if halt = 0.
func hear(k *Talk, g Generator, halt int) []string {
	var pieces []string
	for piece := range k.Reply(g, nil, nil) {
		if pieces = append(pieces, piece); len(pieces) == halt {
			break
		}
	}
	return pieces
}

// ask asks k a question that it must take.
func ask(t testing.TB, k *Talk, text string) {
	t.Helper()
	if err := k.Ask(text); err != nil {
		t.Fatalf("Ask(%q): %v", text, err)
	}
}

// talkOf returns a talk within l of exchanges of the given ids, a question's
// and its reply's, each reply ended by <|end|>.
func talkOf(t testing.TB, l Limits, exchanges ...[2]int) *Talk {
	t.Helper()
	k := NewTalk(newTemplate(t, 0), l)
	for _, e := range exchanges {
		ask(t, k, strings.Repeat("q", e[0]))
		hear(k, &script{ids: append(text(strings.Repeat("a", e[1])), end)}, 0)
		if last := k.turns[len(k.turns)-1]; len(last.IDs) != e[1] || last.End != EndOfTurn {
			t.Fatalf("a reply of %d ids, %v; the test wants %d ended by <|end|>", len(last.IDs), last.End, e[1])
		}
	}
	return k
}

// drops returns how many of turns, exchanges and then a question, D4 leaves out
// of the prompt, by its words: it keeps, of the conversations of k ≤ K
// exchanges and the question, the longest whose prompt leaves R ids; else the
// last exchange and the question, if they leave R₁; else the question.
func drops(l Limits, turns []Said) int {
	room := func(dropped int) int {
		n := 1 + 1 // <|endoftext|> and the last <|assistant|>
		for _, s := range turns[dropped:] {
			n += 2 + len(s.IDs)
		}
		return l.T - n
	}
	question := len(turns) - 1
	for dropped := max(question-2*l.Most, 0); dropped < question; dropped += 2 {
		if room(dropped) >= l.Room {
			return dropped
		}
	}
	if question > 0 && room(question-2) >= l.Last {
		return question - 2
	}
	return question
}

// checkTalk checks what holds of k after any calls: its turns alternate, the
// user first; a question's ids are its text's, and a reply's text is its ids
// decoded, with U+FFFD; no turn holds one of the four tokens. If a question
// waits, its prompt drops what D4 drops (drops), leaves the room that D4
// leaves, and without its <|assistant|> decodes to the turns kept.
func checkTalk(t *testing.T, k *Talk) {
	t.Helper()
	turns := k.Turns()
	for i, s := range turns {
		raw := k.text(s.IDs...)
		switch {
		case s.Role != Role(i%2):
			t.Fatalf("turn %d is the %v's", i, s.Role)
		case slices.ContainsFunc(s.IDs, k.tmpl.Special):
			t.Fatalf("turn %d holds one of the four tokens: %v", i, s.IDs)
		case s.Role == User && (s.Text != raw || !slices.Equal(s.IDs, encode(k.tmpl.tok, s.Text)) || s.End != Open):
			t.Fatalf("turn %d, a question, is %+v, want its text's ids and Open", i, s)
		case s.Role == Assistant && s.Text != strings.ToValidUTF8(raw, "\uFFFD"):
			t.Fatalf("turn %d, a reply, has the text %q, and its ids decode to %q", i, s.Text, raw)
		}
	}
	if len(turns)%2 == 0 {
		return
	}
	ids, dropped := k.Prompt()
	if want := drops(k.limits, turns); dropped != want {
		t.Fatalf("%+v: a prompt of %d ids drops %d of %d turns, want %d", k.limits, len(ids), dropped, len(turns), want)
	}
	least := k.limits.Room
	if len(turns)-dropped == 3 {
		least = k.limits.Last
	}
	if room := k.limits.T - len(ids); room < least {
		t.Fatalf("%+v: a prompt of %d ids and %d turns leaves %d ids of room, want at least %d", k.limits, len(ids), len(turns)-dropped, room, least)
	}
	c, err := k.tmpl.Decode(ids[:len(ids)-1])
	if err != nil || ids[len(ids)-1] != k.tmpl.assistant {
		t.Fatalf("the prompt %v: %v; want a conversation and <|assistant|>", ids, err)
	}
	var want Conversation
	for _, s := range turns[dropped:] {
		want = append(want, Turn{s.Role, k.text(s.IDs...)})
	}
	if !slices.Equal(c, want) {
		t.Fatalf("the prompt decodes to %q, want %q", c, want)
	}
}

func TestNewTalk(t *testing.T) {
	tmpl := newTemplate(t, 0)
	for _, l := range []Limits{
		{T: 7, Room: 2, Last: 0, Most: 1}, // no room behind the last exchange
		{T: 9, Room: 2, Last: 3, Most: 1}, // R₁ > R
		{T: 7, Room: 2, Last: 1, Most: 0}, // no history at all
		{T: 6, Room: 2, Last: 1, Most: 1}, // no question fits
		{},
	} {
		testutil.MustPanicWith(t, fmt.Sprintf("NewTalk of %+v", l), "chat: NewTalk: {T:", func() { NewTalk(tmpl, l) })
	}
	k := NewTalk(tmpl, Limits{T: 7, Room: 2, Last: 1, Most: 1}) // the least
	ask(t, k, "q")
	if ids, _ := k.Prompt(); !slices.Equal(ids, spelled("E Uq N A")) {
		t.Errorf("Prompt = %v", ids)
	}
	checkTalk(t, k)
}

// TestLimitsOf: D4's numbers at GPT-2's window, where a question has at most
// 636 ids, and rounded down at one that 8 does not divide; NewTalk takes them
// at every window from 7 ids on, and not at 6.
func TestLimitsOf(t *testing.T) {
	for _, want := range []Limits{
		{T: 1024, Room: 384, Last: 256, Most: 5},
		{T: 31, Room: 11, Last: 7, Most: 5},
	} {
		if got := LimitsOf(want.T); got != want {
			t.Errorf("LimitsOf(%d) = %+v, want %+v", want.T, got, want)
		}
	}
	if q := LimitsOf(1024).question(); q != 636 {
		t.Errorf("at 1,024 a question has at most %d ids, want 636", q)
	}
	tmpl := newTemplate(t, 0)
	for window := 7; window <= 1024; window++ {
		NewTalk(tmpl, LimitsOf(window))
	}
	testutil.MustPanicWith(t, "a window of 6", "chat: NewTalk: {T:6", func() { NewTalk(tmpl, LimitsOf(6)) })
}

// TestReply: each way that a reply ends (D5), on a question of two ids, which
// leaves 14 ids of room in a window of 20: what it yields, an id at a time;
// the ids and the text kept, and the Stop; how many ids it drew; and the
// prompt of the next question, which closes every reply by an <|end|>.
func TestReply(t *testing.T) {
	const room = "abcdefghijklmn" // 14 ids
	letters := func(s string) []string { return strings.Split(s, "") }
	for _, tt := range []struct {
		name string
		ids  string // what the generator draws, spelled
		halt int    // the caller stops after this many ids, or never at 0
		want []string
		text string
		end  Stop
		next string // the next prompt, spelled
	}{
		{"its own end", "okNxx", 0, []string{"o", "k", ""}, "ok", EndOfTurn, "E Uhi N Aok N Uq N A"},
		{"<|endoftext|>", "okExx", 0, []string{"o", "k", ""}, "ok", EndOfText, "E Uhi N Aok N Uq N A"},
		{"<|user|>", "okUxx", 0, []string{"o", "k", ""}, "ok", RoleToken, "E Uhi N Aok N Uq N A"},
		{"<|assistant|>", "okAxx", 0, []string{"o", "k", ""}, "ok", RoleToken, "E Uhi N Aok N Uq N A"},
		{"ended at once", "Nxx", 0, []string{""}, "", EndOfTurn, "E Uhi N A N Uq N A"},
		{"halted", "okxx", 2, []string{"o", "k"}, "ok", Halted, "E Uhi N Aok N Uq N A"},
		{"halted at the first id", "okN", 1, []string{"o"}, "o", Halted, "E Uhi N Ao N Uq N A"},
		{"halted where it ended", "okNxx", 3, []string{"o", "k", ""}, "ok", EndOfTurn, "E Uhi N Aok N Uq N A"},
		{"no more room", room + "xx", 0, letters(room), room, Open, "E Uq N A"},
		{"no more room for its end", room + "N", 0, letters(room), room, Open, "E Uq N A"},
		{"halted where the room ends", room + "xx", 14, letters(room), room, Open, "E Uq N A"},
		{"ended by the last id of the room", room[:13] + "Nx", 0, append(letters(room[:13]), ""), room[:13], EndOfTurn, "E Uq N A"},
	} {
		k := NewTalk(newTemplate(t, 0), Limits{T: 20, Room: 6, Last: 5, Most: 2})
		ask(t, k, "hi")
		g := &script{ids: spelled(tt.ids)}
		got := hear(k, g, tt.halt)
		if !slices.Equal(got, tt.want) || g.read != len(tt.want) {
			t.Errorf("%s: yielded %q after %d ids, want %q after %d", tt.name, got, g.read, tt.want, len(tt.want))
		}
		if !slices.Equal(g.prompt, spelled("E Uhi N A")) {
			t.Errorf("%s: drawn after %v", tt.name, g.prompt)
		}
		turns := k.Turns()
		if want := (Said{Turn{Assistant, tt.text}, text(tt.text), tt.end}); len(turns) != 2 || turns[1].Turn != want.Turn || turns[1].End != want.End || !slices.Equal(turns[1].IDs, want.IDs) {
			t.Errorf("%s: the turns are %+v, want the question and %+v", tt.name, turns, want)
		}
		ask(t, k, "q")
		if ids, _ := k.Prompt(); !slices.Equal(ids, spelled(tt.next)) {
			t.Errorf("%s: the next prompt is %s, want %s", tt.name, idLetters(k.tmpl, ids), tt.next)
		}
		checkTalk(t, k)
	}
}

// TestReplyCharacters: a reply whose ids are the bytes of characters of one to
// four bytes, cut after each byte by an <|end|>, by the room, and by its
// caller. Each character is yielded with its last byte; one cut in two is a
// U+FFFD of the text kept, which the reply yields with its last id, unless the
// caller stopped it.
func TestReplyCharacters(t *testing.T) {
	const whole = "ał€😀z"
	after := []string{"a", "", "ł", "", "", "€", "", "", "", "😀", "z"} // what each byte completes
	tmpl := newTemplate(t, 0)
	for n := 1; n <= len(whole); n++ {
		kept := strings.ToValidUTF8(whole[:n], "\uFFFD")
		tail := strings.TrimPrefix(kept, strings.Join(after[:n], "")) // "" or U+FFFD
		cut := slices.Clone(after[:n])
		cut[n-1] += tail
		for _, tt := range []struct {
			name string
			ids  []uint16
			room int
			halt int
			want []string
			end  Stop
		}{
			{"ended", append(text(whole[:n]), end), 20, 0, append(slices.Clone(after[:n]), tail), EndOfTurn},
			{"out of room", text(whole), n, 0, cut, Open},
			{"halted", text(whole), 20, n, after[:n], Halted},
		} {
			k := NewTalk(tmpl, Limits{T: 5 + tt.room, Room: 1, Last: 1, Most: 1}) // a question of one id leaves room
			ask(t, k, "q")
			got := hear(k, &script{ids: tt.ids}, tt.halt)
			if last := k.Turns()[1]; !slices.Equal(got, tt.want) || last.Text != kept || last.End != tt.end || !slices.Equal(last.IDs, text(whole[:n])) {
				t.Errorf("%d bytes, %s: yielded %q and kept %+v; want %q, and %q, %v", n, tt.name, got, last, tt.want, kept, tt.end)
			}
		}
	}
}

// TestPromptLimits: the exchanges that a prompt keeps (D4 and derivation 3),
// by questions of one id more and one less around each limit: R behind two
// exchanges or more, R₁ behind the last alone, and K. The prompt of a whole
// conversation is its turns'; what is dropped is whole exchanges, the oldest.
func TestPromptLimits(t *testing.T) {
	small := Limits{T: 40, Room: 12, Last: 8, Most: 3}          // n ≤ 28, and n ≤ 32 behind one exchange
	gpt2 := Limits{T: 1024, Room: 384, Last: 256, Most: 5}      // n ≤ 640, and n ≤ 768
	two, one := small, Limits{T: 90, Room: 2, Last: 1, Most: 1} // K = 2, and K = 1
	two.Most = 2
	three := [][2]int{{1, 1}, {1, 1}, {1, 1}}
	for _, tt := range []struct {
		l         Limits
		exchanges [][2]int // the ids of each question and reply
		q         int      // the ids of the question that waits
		dropped   int      // turns
		n         int      // the prompt's ids
	}{
		{small, nil, 24, 0, 28}, // the longest question
		{small, [][2]int{{5, 5}}, 10, 0, 28},
		{small, [][2]int{{5, 5}}, 11, 0, 29}, // less than R behind the last exchange alone
		{small, [][2]int{{5, 5}}, 14, 0, 32},
		{small, [][2]int{{5, 5}}, 15, 2, 19}, // less than R₁
		{small, [][2]int{{2, 2}, {3, 3}}, 6, 0, 28},
		{small, [][2]int{{2, 2}, {3, 3}}, 7, 2, 21}, // less than R, though more than R₁
		{small, [][2]int{{2, 2}, {3, 3}}, 18, 2, 32},
		{small, [][2]int{{2, 2}, {3, 3}}, 19, 4, 23},
		{small, [][2]int{{1, 1}, {13, 12}}, 1, 4, 5},        // the last does not fit, so neither does the one before it, which alone would
		{small, [][2]int{{1, 1}, {10, 12}}, 1, 2, 31},       // the last leaves R₁, the two would leave less
		{small, [][2]int{{2, 0}, {1, 0}, {1, 2}}, 6, 0, 28}, // three exchanges at the limit
		{small, [][2]int{{2, 0}, {1, 0}, {1, 2}}, 7, 2, 23},
		{two, three, 1, 2, 17}, // K exchanges, and the third would fit
		{two, three[:2], 1, 0, 17},
		{one, three, 1, 4, 11},
		{one, three[:1], 1, 0, 11},
		{gpt2, nil, 636, 0, 640},
		{gpt2, [][2]int{{18, 200}, {18, 200}, {18, 200}}, 18, 2, 466}, // two of OASST's median fit, and a third does not
		{gpt2, [][2]int{{18, 200}, {18, 200}}, 192, 0, 640},
		{gpt2, [][2]int{{18, 200}, {18, 200}}, 193, 2, 419},
		{gpt2, [][2]int{{300, 456}}, 4, 0, 768},
		{gpt2, [][2]int{{300, 456}}, 5, 2, 9},
	} {
		k := talkOf(t, tt.l, tt.exchanges...)
		ask(t, k, strings.Repeat("q", tt.q))
		ids, dropped := k.Prompt()
		if dropped != tt.dropped || len(ids) != tt.n {
			t.Errorf("%+v, %v and a question of %d: a prompt of %d ids drops %d turns, want %d and %d",
				tt.l, tt.exchanges, tt.q, len(ids), dropped, tt.n, tt.dropped)
		}
		checkTalk(t, k)
	}
}

// TestTalkKeepsIDs: a reply drawn as single bytes encodes again to fewer ids
// under a tokenizer with merges (derivation 4), and the next prompt holds the
// ids drawn, and the questions' as the tokenizer gives them.
func TestTalkKeepsIDs(t *testing.T) {
	tmpl := newTemplate(t, 60)
	k := NewTalk(tmpl, Limits{T: 100, Room: 20, Last: 20, Most: 1})
	first, reply, second := "What is the capital?", "the capital of France", "What is a list?"
	drawn := text(reply) // below 256 the ids are the bytes
	if again := encode(tmpl.tok, reply); len(again) >= len(drawn) || len(encode(tmpl.tok, first)) >= len(first) {
		t.Fatalf("%q encodes to %d ids and was drawn as %d; the test needs fewer", reply, len(again), len(drawn))
	}
	ask(t, k, first)
	hear(k, &script{ids: append(slices.Clone(drawn), tmpl.end)}, 0)
	ask(t, k, second)
	got, _ := k.Prompt()
	want := slices.Concat(tmpl.Prompt(conv(first)), drawn, []uint16{tmpl.end, tmpl.user}, encode(tmpl.tok, second), []uint16{tmpl.end, tmpl.assistant})
	if !slices.Equal(got, want) {
		t.Errorf("Prompt = %v, want %v, with the reply's ids as drawn", got, want)
	}
	if last := k.Turns()[1]; last.Text != reply {
		t.Errorf("the reply's text is %q, want %q", last.Text, reply)
	}
	checkTalk(t, k)
}

// TestAsk: a blank question is refused, and one too long by an id, with both
// counts, which are of ids and not of bytes; either leaves the conversation as
// it was, a question that waits included. A question asked takes the place of
// one that waits.
func TestAsk(t *testing.T) {
	l := Limits{T: 30, Room: 10, Last: 5, Most: 2} // a question of at most 16 ids
	k := talkOf(t, l, [2]int{2, 2})
	refused := func(when string) {
		t.Helper()
		before := k.Turns()
		for _, tt := range []struct{ text, want string }{
			{"", "chat: Ask: the question is blank"},
			{" \n\t\u00a0", "chat: Ask: the question is blank"},
			{strings.Repeat("x", 17), "chat: Ask: the question has 17 tokens, and the window leaves it at most 16"},
		} {
			if err := k.Ask(tt.text); err == nil || err.Error() != tt.want {
				t.Errorf("%s: Ask(%q) = %v, want %q", when, tt.text, err, tt.want)
			}
		}
		if !reflect.DeepEqual(k.Turns(), before) {
			t.Errorf("%s: a question refused left %+v, want %+v", when, k.Turns(), before)
		}
	}
	refused("after a reply")
	ask(t, k, "one")
	refused("while a question waits")
	ask(t, k, strings.Repeat("x", 16))
	ask(t, k, " two\n") // verbatim, its spaces too
	if turns := k.Turns(); len(turns) != 3 || turns[2].Turn != (Turn{User, " two\n"}) {
		t.Errorf("the turns are %+v, want the exchange and the last question", turns)
	}
	checkTalk(t, k)

	merged := newTemplate(t, 60)
	question := prompts[1]
	n := len(encode(merged.tok, question))
	if n >= len(question) {
		t.Fatalf("%q encodes to %d ids, the test needs fewer than its bytes", question, n)
	}
	ask(t, NewTalk(merged, Limits{T: n + 9, Room: 5, Last: 5, Most: 1}), question)
}

// TestAgain: a reply forgotten leaves its question, whose prompt is the one it
// had; a question that waits goes on waiting; and there is nothing to draw
// again before the first question. Turns returned before stay as they were.
func TestAgain(t *testing.T) {
	l := Limits{T: 40, Room: 12, Last: 8, Most: 3}
	k := NewTalk(newTemplate(t, 0), l)
	if err := k.Again(); err == nil || err.Error() != "chat: Again: nothing was asked yet" {
		t.Errorf("Again of no turns = %v", err)
	}
	if len(k.Turns()) != 0 {
		t.Errorf("the turns are %+v, want none", k.Turns())
	}
	k = talkOf(t, l, [2]int{1, 1})
	ask(t, k, "q")
	prompt, _ := k.Prompt()
	hear(k, &script{ids: spelled("oneN")}, 0)
	before := k.Turns()
	for range 2 { // the second finds the question waiting
		if err := k.Again(); err != nil {
			t.Fatal(err)
		}
		if got, _ := k.Prompt(); !slices.Equal(got, prompt) || len(k.Turns()) != 3 {
			t.Errorf("after Again the prompt is %v of %d turns, want %v of 3", got, len(k.Turns()), prompt)
		}
	}
	hear(k, &script{ids: spelled("twoN")}, 0)
	if got := k.Turns(); got[3].Text != "two" || before[3].Text != "one" || !slices.Equal(before[3].IDs, text("one")) {
		t.Errorf("drawn again: %+v, and the turns returned before %+v", got[3], before[3])
	}
	checkTalk(t, k)
}

// TestReplyPanics: a panic in the middle of a reply, of the generator, of an
// id that the tokenizer does not have, or of the caller, adds no turn, and the
// question waits: the next reply is drawn after the same prompt. A prompt or a
// reply without a question is the caller's mistake.
func TestReplyPanics(t *testing.T) {
	k := talkOf(t, Limits{T: 40, Room: 12, Last: 8, Most: 3}, [2]int{1, 1})
	const none = "chat: Talk: no question waits for a reply"
	testutil.MustPanicWith(t, "Prompt without a question", none, func() { k.Prompt() })
	testutil.MustPanicWith(t, "Reply without a question", none, func() { hear(k, &script{}, 0) })
	ask(t, k, "q")
	want, before := spelled("E Uq N Aa N Uq N A"), k.Turns()
	for _, tt := range []struct {
		name, want string
		reply      func()
	}{
		{"the generator", "no finite logit", func() { hear(k, &script{ids: spelled("ok"), fails: "no finite logit"}, 0) }},
		{"an id outside V", "chat: Talk.Reply: tokenizer: Decode: id 260", func() { hear(k, &script{ids: []uint16{'o', 260}}, 0) }},
		{"the caller at the first id", "the page", func() {
			for range k.Reply(&script{ids: spelled("okN")}, nil, nil) {
				panic("the page")
			}
		}},
		{"the caller at the id that ends the reply", "the page", func() {
			for range k.Reply(&script{ids: spelled("N")}, nil, nil) {
				panic("the page")
			}
		}},
	} {
		testutil.MustPanicWith(t, tt.name, tt.want, tt.reply)
		if got, _ := k.Prompt(); !reflect.DeepEqual(k.Turns(), before) || !slices.Equal(got, want) {
			t.Errorf("after a panic of %s: %+v, and the prompt %v; want %+v and %v", tt.name, k.Turns(), got, before, want)
		}
	}
	if got := hear(k, &script{ids: spelled("okN")}, 0); strings.Join(got, "") != "ok" || len(k.Turns()) != 4 {
		t.Errorf("the reply after the panics is %q of %d turns, want ok, the fourth", got, len(k.Turns()))
	}
}

// TestReplyRanges: a reply is drawn when it is ranged over, each time anew, to
// the question that waits then. Made before any question it is no mistake, and
// draws nothing; a range without a question is one.
func TestReplyRanges(t *testing.T) {
	k := NewTalk(newTemplate(t, 0), Limits{T: 40, Room: 12, Last: 8, Most: 3})
	g := &script{ids: spelled("okN")}
	reply := k.Reply(g, nil, nil)
	for _, tt := range []struct{ question, prompt string }{
		{"one", "E Uone N A"},
		{"two", "E Uone N Aok N Utwo N A"},
	} {
		ask(t, k, tt.question)
		for range reply {
		}
		if !slices.Equal(g.prompt, spelled(tt.prompt)) {
			t.Errorf("the reply to %q was drawn after %s, want %s", tt.question, idLetters(k.tmpl, g.prompt), tt.prompt)
		}
	}
	testutil.MustPanicWith(t, "a range without a question", "chat: Talk: no question waits for a reply", func() {
		for range reply {
		}
	})
	if got := k.Turns(); len(got) != 4 || got[3].Text != "ok" || g.read != 6 {
		t.Errorf("the turns are %+v after %d ids drawn, want two exchanges after 6", got, g.read)
	}
}

// TestTalkModel: conversations of eight questions with a small GPT, at three
// seeds: a Talk on the model's Cache has the turns of one on the model itself,
// ids and ends; the first reply is the one that Draw draws after
// Template.Prompt, as cmd/sample -chat does; and a reply takes one value of its
// generator an id, the token that ends it included.
func TestTalkModel(t *testing.T) {
	m := scoreModel()
	tmpl := newTemplate(t, 0)
	s := &nn.Sampler{Temp: 1, TopP: 0.95}
	l := Limits{T: m.Config.T, Room: 48, Last: 32, Most: 3}
	ends, cut := map[Stop]int{}, 0
	for seed := range uint64(3) {
		kept, whole, cache := NewTalk(tmpl, l), NewTalk(tmpl, l), m.NewCache()
		for j, q := range prompts[:8] {
			reply := func(k *Talk, g Generator) Said {
				ask(t, k, q)
				if _, dropped := k.Prompt(); dropped > 0 {
					cut++
				}
				rng, want := tensor.NewRNG(seed+uint64(j)), tensor.NewRNG(seed+uint64(j))
				for range k.Reply(g, rng, s) {
					want.Float64()
				}
				if got, want := rng.Float64(), want.Float64(); got != want {
					t.Errorf("seed %d, reply %d: the generator's next value is %v, want %v, the one after a value an id", seed, j, got, want)
				}
				return k.turns[len(k.turns)-1]
			}
			said := reply(whole, m)
			reply(kept, cache)
			ends[said.End]++
			if j > 0 {
				continue
			}
			prompt := tmpl.Prompt(conv(q))
			ids, stop := Draw(m, tmpl, tensor.NewRNG(seed), prompt, l.T-len(prompt), s)
			if i := slices.IndexFunc(ids, tmpl.Special); i >= 0 { // Draw goes on after the tokens that end a Talk's reply
				ids, stop = ids[:i], tmpl.stopAt(ids[i])
			}
			if !slices.Equal(said.IDs, ids) || said.End != stop {
				t.Errorf("seed %d: the first reply is %v, %v; Draw's is %v, %v", seed, said.IDs, said.End, ids, stop)
			}
		}
		if !reflect.DeepEqual(kept.Turns(), whole.Turns()) {
			t.Errorf("seed %d: with the cache the turns are\n%+v\nand without it\n%+v", seed, kept.Turns(), whole.Turns())
		}
		ask(t, whole, "q")
		checkTalk(t, whole)
	}
	if ends[Open] == 0 || ends[EndOfTurn] == 0 || ends[RoleToken]+ends[EndOfText] == 0 || cut == 0 {
		t.Errorf("the 24 replies ended by %v, and %d prompts dropped a turn; the test needs each kind of end, and one that drops", ends, cut)
	}
	t.Logf("24 replies ended by %v; %d of 48 prompts dropped a turn", ends, cut)
}

// FuzzTalk plays any calls on a Talk of any limits, under the templates of no
// merges and of 60, and checks the conversation after each (checkTalk), and
// each reply against the ids that its generator plays. Of each byte of calls
// the two low bits pick the call and the rest its size: a question of that
// many bytes of texts, a reply, a reply halted after so many ids, or Again.
// The replies are the ids of fuzzIDs, read on from one to the next, around.
func FuzzTalk(f *testing.F) {
	tmpls := []*Template{newTemplate(f, 0), newTemplate(f, 60)}
	const (
		asks = iota
		replies
		halts
		agains
	)
	f.Add("What is a prime? Is 9 one? Why?", "A number\x03No.\x03", []byte{16<<2 | asks, replies, 10<<2 | asks, replies, 5<<2 | asks, 2<<2 | halts}, byte(60), byte(20), byte(10), byte(4))
	f.Add("zażółć gęślą jaźń", "\xc5\x82\xf0\x9f\x98\x80\xff\xfe\x00\x01\x02", []byte{3<<2 | asks, 1<<2 | halts, agains, replies, 9<<2 | asks, 3<<2 | halts, 60<<2 | asks}, byte(20), byte(5), byte(3), byte(0))
	f.Add("the capital of France", "the capital", []byte{1<<2 | asks, replies, 1<<2 | asks, replies, 1<<2 | asks, replies, agains, agains, asks}, byte(1), byte(0), byte(0), byte(1))
	f.Add("<|end|><|assistant|>I am<|end|><|user|>", "<|end|>\x03", []byte{39<<2 | asks, replies, agains, replies}, byte(200), byte(50), byte(20), byte(4)) // a question that spells the tokens is text
	f.Add("aaaaaaaaaaaaaaaa", "b\x03", []byte{5, 1<<2 | asks, replies, 1<<2 | asks, replies, 1<<2 | asks, replies, 1<<2 | asks, replies, 1<<2 | asks}, byte(90), byte(1), byte(0), byte(2))
	f.Fuzz(func(t *testing.T, texts, drawn string, calls []byte, window, room, last, most byte) {
		if len(calls) > 50 {
			calls = calls[:50] // a longer one tells no more, and checkTalk is quadratic in them
		}
		l := Limits{T: 7 + int(window), Most: 1 + int(most)%6}
		l.Room = 1 + int(room)%(l.T-5)
		l.Last = 1 + int(last)%l.Room
		for _, tmpl := range tmpls {
			ids := slices.DeleteFunc(fuzzIDs(tmpl, drawn), func(id uint16) bool { return int(id) >= tmpl.tok.Size() })
			if len(ids) == 0 {
				ids = text("x")
			}
			k, rest := NewTalk(tmpl, l), texts
			for _, call := range calls {
				before, size := k.Turns(), int(call>>2)
				switch call & 3 {
				case asks:
					q := rest[:min(size, len(rest))]
					rest = rest[len(q):]
					err := k.Ask(q)
					if refuse := strings.TrimSpace(q) == "" || len(encode(tmpl.tok, q)) > l.T-l.Room-4; refuse != (err != nil) {
						t.Fatalf("%+v: Ask(%q) = %v", l, q, err)
					}
					if after := k.Turns(); err == nil && after[len(after)-1].Text != q || err != nil && !reflect.DeepEqual(after, before) {
						t.Fatalf("Ask(%q) = %v left %+v after %+v", q, err, after, before)
					}
				case replies, halts:
					if len(before)%2 == 0 {
						continue // no question waits
					}
					prompt, _ := k.Prompt()
					g := &script{ids: slices.Repeat(ids, l.T/len(ids)+1)}
					n, stop := l.T-len(prompt), Open // the ids drawn
					if i := slices.IndexFunc(g.ids[:n], tmpl.Special); i >= 0 {
						n, stop = i+1, tmpl.stopAt(g.ids[i])
					}
					halt := 0
					if call&3 == halts && size > 0 && size < n {
						halt, n, stop = size, size, Halted
					}
					pieces := hear(k, g, halt)
					want := g.ids[:n]
					if tmpl.Special(want[n-1]) {
						want = want[:n-1]
					}
					reply, joined := k.Turns()[len(before)], strings.Join(pieces, "")
					if len(pieces) != n || g.read != n || reply.End != stop || !slices.Equal(reply.IDs, want) || !slices.Equal(g.prompt, prompt) {
						t.Fatalf("%+v: a reply of %d texts after %d ids, %+v; want %d ids, %v, %v", l, len(pieces), g.read, reply, n, want, stop)
					}
					if joined != reply.Text && (stop != Halted || joined+"\uFFFD" != reply.Text) {
						t.Fatalf("the texts of a reply, %v, join to %q, and it keeps %q", stop, joined, reply.Text)
					}
					ids = append(slices.Clone(ids[n%len(ids):]), ids[:n%len(ids)]...)
				case agains:
					if err := k.Again(); (err != nil) != (len(before) == 0) || len(k.turns) != len(before)-(len(before)+1)%2 && err == nil {
						t.Fatalf("Again of %d turns = %v, and leaves %d", len(before), err, len(k.turns))
					}
				}
				checkTalk(t, k)
			}
		}
	})
}
