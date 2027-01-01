package gpt2

import (
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// The tests of step 10's instruments (final_experiments_test.go), on made-up
// numbers and a small GPT-2, without the data.

// drawShape is a small GPT-2 whose window leaves room for a reply of some 200
// ids after a prompt of the plain template, and holds madeUpChat's
// conversations whole in both templates.
var drawShape = gpt.Config{V: 300, T: 256, D: 32, Heads: 4, L: 2}

// TestDrawAll: copies have the model's weights in memory of their own, and
// replies drawn by three copies at once are those of one model drawing the
// tasks in order by chat.Draw, to the bit, whatever the order in which the
// workers take them: the random model's, which run to the window, and those
// that stop once <|endoftext|> is as likely as the id the model draws most.
// The setting is τ = 0.8, top-k 40 and top-p 0.9, so that a sampler that lost
// any of them draws other replies. A speaker's text leaves its special ids out and counts
// them, and writes a character cut short as U+FFFD; replies writes the
// replies and reads them back, and refuses them for another speaker, τ, top-k,
// top-p, seed, prompt or number of tasks.
func TestDrawAll(t *testing.T) {
	m, tok, err := Load(gpt2test.Of(gpt2test.Random(drawShape, 3)).Write(t))
	if err != nil {
		t.Fatal(err)
	}
	plain, err := chat.NewPlain(tok)
	if err != nil {
		t.Fatal(err)
	}
	ps := []prompt{{user: "hi"}, {user: "a b c"}, {user: "what is it?"}, {user: "x"}, {user: "no"}}
	tasks := tasksOf(plain, ps, []uint64{1, 7})
	if len(tasks) != 10 || tasks[3].prompt != 1 || tasks[3].seed != 7 {
		t.Fatalf("tasksOf: %d tasks, the fourth %+v", len(tasks), tasks[3])
	}
	s := nn.Sampler{Temp: 0.8, TopK: 40, TopP: 0.9}
	eot, _ := tok.Special(tokenizer.EndOfText)
	check := func(name string, want chat.Stop) []drawn {
		ms := copies(m, 3)
		if len(ms) != 3 || ms[0] != m {
			t.Fatalf("%s: copies: %d models, the first the model: %v", name, len(ms), ms[0] == m)
		}
		for _, c := range ms[1:] {
			for i, p := range c.Params() {
				if q := m.Params()[i]; !testutil.SameBits(p.W.Data, q.W.Data) || &p.W.Data[0] == &q.W.Data[0] {
					t.Fatalf("%s: a copy's parameter %d: the same bits %v, the same memory %v", name, i, testutil.SameBits(p.W.Data, q.W.Data), &p.W.Data[0] == &q.W.Data[0])
				}
			}
		}
		got := drawAll(ms, plain, tasks, s)
		for i, tk := range tasks {
			sampler := s
			ids, stop := chat.Draw(m, plain, tensor.NewRNG(tk.seed), tk.ids, m.Config.T-len(tk.ids), &sampler)
			if !slices.Equal(got[i].ids, ids) || got[i].stop != stop {
				t.Errorf("%s, task %d: %v, %v; one model's %v, %v", name, i, got[i].ids, got[i].stop, ids, stop)
			}
			if stop != want {
				t.Errorf("%s, task %d ended %v, want %v", name, i, stop, want)
			}
		}
		return got
	}
	got := check("the random model", chat.Open) // its replies never end
	// <|endoftext|> takes the row of the id that the first reply draws most, so
	// that the two are as likely, and every reply stops.
	counts := map[uint16]int{}
	for _, id := range got[0].ids {
		counts[id]++
	}
	top := slices.MaxFunc(slices.Sorted(maps.Keys(counts)), func(a, b uint16) int { return counts[a] - counts[b] })
	d, table := m.Config.D, m.Tok.Table.W.Data
	open := slices.Clone(table[eot*d : (eot+1)*d])
	copy(table[eot*d:(eot+1)*d], table[int(top)*d:(int(top)+1)*d])
	check("<|endoftext|> as likely as its most frequent id", chat.EndOfText)
	copy(table[eot*d:(eot+1)*d], open)

	// The speaker takes the id that the first random reply draws most for a
	// special id too, so that its replies' texts leave some out.
	sp := &speaker{name: "small", m: m, f: plain, tok: tok, special: func(id uint16) bool { return int(id) == eot || id == top }}
	ab, err := tok.Encode("ab")
	if err != nil || len(ab) != 2 {
		t.Fatalf("Encode(\"ab\") = %v, %v", ab, err)
	}
	text, left, err := sp.text([]uint16{uint16(ab[0]), uint16(eot), uint16(ab[1]), uint16(eot)})
	if text != "ab" || left != 2 || err != nil {
		t.Errorf("text = %q, %d, %v; want \"ab\", 2, nil", text, left, err)
	}
	e, err := tok.Encode("é")
	if err != nil || len(e) != 2 {
		t.Fatalf("Encode(\"é\") = %v, %v; want its two bytes", e, err)
	}
	if text, _, err := sp.text([]uint16{uint16(ab[0]), uint16(e[0])}); text != "a\uFFFD" || err != nil {
		t.Errorf("text of \"a\" and the first byte of \"é\" = %q, %v; want \"a\\uFFFD\"", text, err)
	}
	path := filepath.Join(t.TempDir(), "replies")
	rf := replies(t, path, sp, s, tasks, ps)
	if len(rf.Replies) != len(tasks) || rf.From != "small" || rf.Sampler.Temp != s.Temp || rf.Sampler.TopK != s.TopK || rf.Sampler.TopP != s.TopP {
		t.Fatalf("replies: %d of %s at %+v", len(rf.Replies), rf.From, rf.Sampler)
	}
	specials := 0
	for i, r := range rf.Replies {
		want, left, _ := sp.text(got[i].ids)
		specials += r.Special
		if r.Prompt != tasks[i].prompt || r.Seed != tasks[i].seed || r.IDs != len(got[i].ids) || r.Text != want || r.Special != left ||
			r.Stopped != (got[i].stop != chat.Open) || r.Stop != got[i].stop.String() {
			t.Errorf("reply %d in the file: %+v; drawn %v, %v", i, r, got[i].ids, got[i].stop)
		}
	}
	if specials < counts[top] {
		t.Errorf("the replies' special ids: %d in all, want at least the first reply's %d", specials, counts[top])
	}
	if b, err := os.ReadFile(path + ".txt"); err != nil || strings.Count(string(b), "\n▸") != len(tasks) {
		t.Errorf("the replies' text: %d replies, %v", strings.Count(string(b), "\n▸"), err)
	}
	sp.m, sp.ms = nil, nil // a read-back draws nothing
	if back := replies(t, path, sp, s, tasks, ps); !slices.Equal(back.Replies, rf.Replies) {
		t.Errorf("the replies read back differ")
	}
	swapped := slices.Clone(tasks) // the first two prompts' tasks, their seeds in place
	swapped[0].prompt, swapped[2].prompt = swapped[2].prompt, swapped[0].prompt
	for _, tt := range []struct {
		name  string
		from  string
		s     nn.Sampler
		tasks []task
	}{
		{"another speaker", "other", s, tasks},
		{"another τ", "small", nn.Sampler{Temp: 0.9, TopK: 40, TopP: 0.9}, tasks},
		{"another top-k", "small", nn.Sampler{Temp: 0.8, TopP: 0.9}, tasks},
		{"another top-p", "small", nn.Sampler{Temp: 0.8, TopK: 40, TopP: 1}, tasks},
		{"another seed", "small", s, tasksOf(plain, ps, []uint64{1, 8})},
		{"other prompts", "small", s, swapped},
		{"fewer tasks", "small", s, tasks[:9]},
	} {
		if _, ok, err := readReplies(path+".json", tt.from, tt.s, tt.tasks); ok || err == nil {
			t.Errorf("%s: readReplies = %v, %v; want an error", tt.name, ok, err)
		}
	}
	if _, ok, err := readReplies(path+".none", "small", s, tasks); ok || err != nil {
		t.Errorf("a missing file: %v, %v; want false, nil", ok, err)
	}
}

// madeUpChat returns a chat corpus of 12 made-up conversations of 1 to 4
// exchanges (gpt2test.Conversations) in the tokenizer of a small GPT-2 of
// drawShape with the chat tokens, as recipe.LoadTokens reads it, one segment a
// conversation; the conversations; our template; and the plain one.
func madeUpChat(t *testing.T) (*recipe.Corpus, []chat.Conversation, *chat.Template, *chat.Plain) {
	t.Helper()
	convs := gpt2test.Conversations(12, 4)
	dir, tmpl := gpt2test.ChatFiles(t, gpt2test.Random(drawShape, 3), chat.OASST, recipe.GPT2ChatTokens, convs)
	c, err := recipe.LoadTokens(dir, chat.OASST, recipe.GPT2ChatTokens)
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Starts) != len(convs) {
		t.Fatalf("%d segments of %d conversations", len(c.Starts), len(convs))
	}
	_, tok, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	plain, err := chat.NewPlain(tok)
	if err != nil {
		t.Fatal(err)
	}
	return c, convs, tmpl, plain
}

// TestChatHelpers: on madeUpChat's corpus, firstTurns gives each
// conversation's first user's turn, its reply and the reply's text ids in our
// template; wordsOf the words of every turn of the conversations given, and
// of no other. cutConvs gives the conversations of the segments given, in
// their order: whole in a window that holds them; in one of 33 ids, where the
// plain template's first exchanges take 28 to 39, each cut to its turns up to
// a reply that fit both formats, the next exchange not fitting one of them,
// and none where the first does not fit. It counts those it drops and those
// that the plain template cuts further than ours alone, the dropped among them
// where ours keeps an exchange: 7 dropped and 11 cut further of 12.
func TestChatHelpers(t *testing.T) {
	c, convs, tmpl, plain := madeUpChat(t)
	spans := make([]dataset.Range, len(convs))
	for k := range spans {
		spans[k] = dataset.SegmentSpan(c.Starts, len(c.IDs), k)
	}
	for k, p := range firstTurns(t, c, tmpl, spans) {
		_, rs := tmpl.Replies(convs[k][:2])
		if want := rs[0].Text.Hi - rs[0].Text.Lo; p.user != convs[k][0].Text || p.reply != convs[k][1].Text || p.replyIDs != want || want == 0 {
			t.Errorf("firstTurns, conversation %d: %+v; want %q, %q and %d ids", k, p, convs[k][0].Text, convs[k][1].Text, want)
		}
	}
	want := map[string]bool{}
	for _, conv := range convs[:3] {
		for _, turn := range conv {
			for w := range recipe.Words(turn.Text) {
				want[w] = true
			}
		}
	}
	if got := wordsOf(t, c, tmpl, spans[:3]); !maps.Equal(got, want) {
		t.Errorf("wordsOf the first 3 conversations = %v, want %v", got, want)
	}

	idx := []int{7, 0, 3, 11}
	if whole, shorter, dropped := cutConvs(t, c, tmpl, plain, idx, drawShape.T+1); shorter != 0 || dropped != 0 || len(whole) != len(idx) {
		t.Errorf("cutConvs in T + 1: %d kept, %d cut further, %d dropped; want all %d whole", len(whole), shorter, dropped, len(idx))
	} else {
		for i, k := range idx {
			if !slices.Equal(whole[i], convs[k]) {
				t.Errorf("cutConvs in T + 1, segment %d: %v, want %v", k, whole[i], convs[k])
			}
		}
	}
	const n = 33
	fits := func(conv chat.Conversation, fs ...chat.Format) bool {
		for _, f := range fs {
			if ids, _ := f.Replies(conv); len(ids) > n {
				return false
			}
		}
		return true
	}
	var kept []chat.Conversation
	shorter, dropped, all := 0, 0, make([]int, len(convs))
	for k, conv := range convs {
		all[k] = k
		got, sh, dr := cutConvs(t, c, tmpl, plain, []int{k}, n)
		var cut chat.Conversation
		if len(got) == 1 {
			cut = got[0]
		}
		e := len(cut)
		switch {
		case len(got)+dr != 1:
			t.Fatalf("cutConvs of segment %d: %d kept, %d dropped", k, len(got), dr)
		case dr == 1 && fits(conv[:2], tmpl, plain):
			t.Errorf("segment %d dropped, though its first exchange fits both formats", k)
		case dr == 0 && (e == 0 || cut[e-1].Role != chat.Assistant || !slices.Equal(cut, conv[:e]) || !fits(cut, tmpl, plain)):
			t.Errorf("segment %d cut to %v, want a start of %v up to a reply, in %d ids in both formats", k, cut, conv, n)
		case e < len(conv) && fits(conv[:e+2], tmpl, plain):
			t.Errorf("segment %d cut to %d turns, though %d fit both formats", k, e, e+2)
		case sh != b2i(e < len(conv) && fits(conv[:e+2], tmpl)):
			t.Errorf("segment %d cut to %d turns, counted cut further %d; ours alone fits %d turns: %v", k, e, sh, e+2, e < len(conv) && fits(conv[:e+2], tmpl))
		}
		kept, shorter, dropped = append(kept, got...), shorter+sh, dropped+dr
	}
	got, sh, dr := cutConvs(t, c, tmpl, plain, all, n)
	if len(kept) != 5 || dropped != 7 || shorter != 11 || sh != shorter || dr != dropped || !slices.EqualFunc(got, kept, slices.Equal) {
		t.Errorf("cutConvs in %d ids: %d kept, %d cut further, %d dropped; one by one %d, %d, %d; want 5, 11 and 7 either way, the same conversations",
			n, len(got), sh, dr, len(kept), shorter, dropped)
	}
}

// b2i returns 1 for true and 0 for false.
func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// TestForgetting: on madeUpChat's corpus, at every third position, with
// losses before of 2 to 2.4 and after them a rise of 0.5 where train reads the
// target id, an even one, and of −0.25 elsewhere: the means before and after
// and of the paired rise are the positions' means, each with its error by
// segments (recipe.Corpus.MeanError); the read and the unread rise are 0.5
// and −0.25, and their counts the positions'; the factor to bits a byte is
// the corpus's at those positions; and the ids that moved most are topRises'.
// With every id read, the unread rise of no position is 0.
func TestForgetting(t *testing.T) {
	c, _, _, _ := madeUpChat(t)
	read := make([]bool, c.Tok.Size())
	for id := range read {
		read[id] = id%2 == 0
	}
	var pos []int
	var before, after, d []float64
	reads := 0
	for p := 1; p < len(c.IDs); p += 3 {
		b, up := 2+float64(len(pos)%5)/10, -0.25
		if read[c.IDs[p]] {
			up = 0.5
			reads++
		}
		pos, before, after = append(pos, p), append(before, b), append(after, b+up)
		d = append(d, b+up-b)
	}
	if reads == 0 || reads == len(pos) {
		t.Fatalf("%d of %d positions read; the test needs both kinds", reads, len(pos))
	}
	f := forgetting(c, pos, before, after, read)
	mb, seb := c.MeanError(pos, before)
	ma, sea := c.MeanError(pos, after)
	mr, ser := c.MeanError(pos, d)
	if f.before != mb || f.beforeSE != seb || f.after != ma || f.afterSE != sea || f.rise != mr || f.riseSE != ser {
		t.Errorf("forgetting: before %v ± %v, after %v ± %v, rise %v ± %v; want %v ± %v, %v ± %v, %v ± %v",
			f.before, f.beforeSE, f.after, f.afterSE, f.rise, f.riseSE, mb, seb, ma, sea, mr, ser)
	}
	if f.read != reads || f.unread != len(pos)-reads || !(math.Abs(f.readRise-0.5) <= 1e-12) || !(math.Abs(f.unreadRise+0.25) <= 1e-12) {
		t.Errorf("forgetting: read %d rising %v, unread %d rising %v; want %d at 0.5, %d at −0.25", f.read, f.readRise, f.unread, f.unreadRise, reads, len(pos)-reads)
	}
	if f.perNat != c.BitsPerNat(pos) || !slices.Equal(f.tops, topRises(c.IDs, pos, d, topRisen)) || len(f.tops) != topRisen {
		t.Errorf("forgetting: %v bits a nat, the tops %v; want %v and topRises'", f.perNat, f.tops, c.BitsPerNat(pos))
	}
	for id := range read {
		read[id] = true
	}
	if g := forgetting(c, pos, before, after, read); g.read != len(pos) || g.unread != 0 || g.unreadRise != 0 {
		t.Errorf("every id read: %d read, %d unread rising %v; want %d, 0 and 0", g.read, g.unread, g.unreadRise, len(pos))
	}
}

// TestSamplerGrid: derivation 11's nine settings, τ ∈ {0.7, 0.85, 1} ×
// top-p ∈ {0.9, 0.95, 1} without top-k, each valid and named apart, listed
// from the sharpest; the first D12's replySampler.
func TestSamplerGrid(t *testing.T) {
	first := samplerGrid[0]
	if len(samplerGrid) != 9 || first.Temp != replySampler.Temp || first.TopP != replySampler.TopP || first.TopK != 0 {
		t.Fatalf("samplerGrid: %d settings, the first %v", len(samplerGrid), &first)
	}
	names := map[string]bool{}
	for i := range samplerGrid {
		s := &samplerGrid[i]
		if err := s.Check(); err != nil || s.TopK != 0 {
			t.Errorf("setting %d, %v: %v", i, s, err)
		}
		if i > 0 && (!sharper(samplerGrid[i-1], *s) || sharper(*s, samplerGrid[i-1])) {
			t.Errorf("setting %d, %v, is not blunter than %v", i, s, &samplerGrid[i-1])
		}
		names[settingName(*s)] = true
	}
	if len(names) != 9 || !names["t0.85-p0.95"] || !names["t1-p1"] {
		t.Errorf("the settings' names: %v", slices.Sorted(maps.Keys(names)))
	}
}

// TestProxiesOf: the proxies count the replies that stopped, their words and
// those that train lacks, and their 4-grams and those repeated within a
// reply, not across replies.
func TestProxiesOf(t *testing.T) {
	seen := map[string]bool{"the": true, "cat": true, "sat": true, "on": true, "mat": true}
	p := proxiesOf([]string{"The cat sat on the mat. The cat sat on the mat.", "the cat sat on", "Zork!"}, []bool{true, false, true}, seen)
	want := proxies{replies: 3, stopped: 2, words: 17, unseen: 1, grams: 10, repeated: 3}
	if p != want {
		t.Errorf("proxiesOf = %+v, want %+v", p, want)
	}
	if got := proxiesOf(nil, nil, seen); got != (proxies{}) {
		t.Errorf("proxiesOf of no replies = %+v", got)
	}
}

// TestShareRatio: a/b over c/d, rounded once, so that 3/20 over 1/10 is 1.5
// exactly; 0 over anything is 0, and a share over 0 is +Inf.
func TestShareRatio(t *testing.T) {
	for _, tt := range []struct {
		a, b, c, d int
		want       float64
	}{
		{3, 20, 1, 10, 1.5},
		{1, 4, 1, 2, 0.5},
		{0, 0, 0, 0, 0},
		{0, 5, 0, 7, 0},
		{2, 5, 0, 7, math.Inf(1)},
		{7, 10, 7, 10, 1},
	} {
		if got := shareRatio(tt.a, tt.b, tt.c, tt.d); got != tt.want {
			t.Errorf("shareRatio(%d, %d, %d, %d) = %v, want %v", tt.a, tt.b, tt.c, tt.d, got, tt.want)
		}
	}
}

// TestPickSampler: derivation 11's rule. Against true replies of repetition
// 10/100 and made-up words 10/100, a setting passes at ratios up to 1.5
// each, exactly 1.5 included; of those that pass, the one that stops most,
// a tie to the sharper (smaller τ, then smaller p); if none passes, the
// smallest of the larger ratio, a tie to the sharper.
func TestPickSampler(t *testing.T) {
	truth := proxies{replies: 10, stopped: 10, words: 100, unseen: 10, grams: 100, repeated: 10}
	at := func(stopped, repeated, unseen int) proxies {
		return proxies{replies: 10, stopped: stopped, words: 100, unseen: unseen, grams: 100, repeated: repeated}
	}
	grid := []nn.Sampler{{Temp: 0.7, TopP: 0.9}, {Temp: 0.7, TopP: 1}, {Temp: 1, TopP: 0.9}, {Temp: 1, TopP: 1}}
	for _, tt := range []struct {
		name   string
		ps     []proxies
		best   int
		passed bool
	}{
		{"the most stops of those that pass", []proxies{at(5, 40, 5), at(7, 12, 9), at(8, 15, 15), at(10, 5, 16)}, 2, true},
		{"1.5 passes, past it does not", []proxies{at(9, 15, 15), at(10, 16, 10), at(10, 10, 16), at(9, 10, 10)}, 0, true},
		{"a tie goes to the smaller τ", []proxies{at(5, 40, 5), at(5, 40, 5), at(8, 10, 10), at(8, 10, 10)}, 2, true},
		{"then to the smaller p", []proxies{at(8, 10, 10), at(8, 10, 10), at(9, 99, 1), at(9, 1, 99)}, 0, true},
		{"none passes: the smallest larger ratio", []proxies{at(10, 40, 5), at(10, 20, 30), at(10, 16, 18), at(10, 30, 2)}, 2, false},
		{"none passes, a tie to the sharper", []proxies{at(10, 40, 5), at(10, 18, 18), at(10, 18, 18), at(10, 30, 2)}, 1, false},
	} {
		best, passed := pickSampler(grid, tt.ps, truth)
		if best != tt.best || passed != tt.passed {
			t.Errorf("%s: pickSampler = %d, %v; want %d, %v", tt.name, best, passed, tt.best, tt.passed)
		}
	}
	testutil.MustPanicWith(t, "pickSampler with no proxies", "gpt2: pickSampler", func() { pickSampler(grid, nil, truth) })
}

// TestLoops: a text loops if its last 40 bytes occur three or more times in
// it, overlapping or not: in four periods of 26 bytes they occur three times,
// in three twice; a text of fewer than 40 bytes does not loop.
func TestLoops(t *testing.T) {
	period := "The answer is the answer. " // 26 bytes
	for _, tt := range []struct {
		name string
		text string
		want bool
	}{
		{"short", "abc abc abc", false},
		{"a period of 26 bytes, five times", strings.Repeat(period, 5), true},
		{"four times: its last 40 bytes three times", strings.Repeat(period, 4), true},
		{"three times: its last 40 bytes twice", strings.Repeat(period, 3), false},
		{"a period of 2 bytes", strings.Repeat("ab", 200), true},
		{"a list that numbers its items", "1. Number 1 is the number one\n2. Number 2 is the number two\n3. Number 3 is the number three\n", false},
		{"prose", strings.Repeat("x", 100) + "and then it ends here, once and for all, the end.", false},
	} {
		if got := loops(tt.text); got != tt.want {
			t.Errorf("%s: loops = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestStopRate: the rate is the mean of the prompts' shares, and its SE their
// standard deviation over √n; one prompt gives NaN; prompts of unequal
// replies panic.
func TestStopRate(t *testing.T) {
	r := func(prompt int, stopped bool) fileReply { return fileReply{Prompt: prompt, Stopped: stopped} }
	// shares 1, 0.5, 0: mean 0.5, sd 0.5, SE 0.5/√3
	rate, se := stopRate([]fileReply{r(0, true), r(0, true), r(1, true), r(1, false), r(2, false), r(2, false)})
	if !(math.Abs(rate-0.5) <= 1e-15) || !(math.Abs(se-0.5/math.Sqrt(3)) <= 1e-15) {
		t.Errorf("stopRate = %v, %v; want 0.5, %v", rate, se, 0.5/math.Sqrt(3))
	}
	if rate, se := stopRate([]fileReply{r(4, true), r(4, false)}); rate != 0.5 || !math.IsNaN(se) {
		t.Errorf("one prompt: %v, %v; want 0.5, NaN", rate, se)
	}
	testutil.MustPanicWith(t, "stopRate of unequal prompts", "gpt2: stopShares", func() { stopRate([]fileReply{r(0, true), r(0, true), r(1, true)}) })
	testutil.MustPanicWith(t, "stopRate of no replies", "gpt2: stopShares", func() { stopRate(nil) })
}

// TestLengths: the median and the 90th percentile of lengths in any order,
// quantile's on them sorted, and "-" for none.
func TestLengths(t *testing.T) {
	xs := []float64{50, 10, 30, 20, 40, 60, 70, 80, 90, 100, 0}
	if got := lengths(xs); got != "median 50, 90% 90" || !slices.IsSorted(xs) {
		t.Errorf("lengths = %q, sorted %v; want \"median 50, 90%% 90\", sorted", got, slices.IsSorted(xs))
	}
	if got := lengths(nil); got != "-" {
		t.Errorf("lengths of none = %q, want \"-\"", got)
	}
}

// TestRatioError: Σx/Σb and the SE of a ratio of sums, by hand: x = (1, 3),
// b = (1, 1) gives r = 2 and SE² = 2·((1 − 2)² + (3 − 2)²)/2² = 1; one pair
// gives NaN; x proportional to b gives 0.
func TestRatioError(t *testing.T) {
	if r, se := ratioError([]float64{1, 3}, []float64{1, 1}); r != 2 || se != 1 {
		t.Errorf("ratioError = %v, %v; want 2, 1", r, se)
	}
	if r, se := ratioError([]float64{2, 4, 6}, []float64{1, 2, 3}); r != 2 || se != 0 {
		t.Errorf("proportional: %v, %v; want 2, 0", r, se)
	}
	if r, se := ratioError([]float64{3}, []float64{2}); r != 1.5 || !math.IsNaN(se) {
		t.Errorf("one pair: %v, %v; want 1.5, NaN", r, se)
	}
	testutil.MustPanicWith(t, "ratioError of unequal lengths", "gpt2: ratioError", func() { ratioError([]float64{1}, nil) })
}

// TestConvText: each conversation's bits are its replies' text nats over
// ln 2, its ends left out, and its bytes its replies'.
func TestConvText(t *testing.T) {
	scored := [][]chat.Scored{
		{{Reply: chat.Reply{Bytes: 10}, Text: math.Ln2 * 3, End: 9}, {Reply: chat.Reply{Bytes: 5}, Text: math.Ln2, End: 9}},
		{},
	}
	bits, bytes := convText(scored)
	if !(math.Abs(bits[0]-4) <= 1e-12) || bits[1] != 0 || !slices.Equal(bytes, []float64{15, 0}) {
		t.Errorf("convText = %v, %v; want [4 0], [15 0]", bits, bytes)
	}
}

// TestBlind: the blind file holds every reply once, labeled 1 to n in a
// shuffled order that its seed fixes, with its prompt and text and no
// speaker's name; the key maps each label back to its speaker, set and
// prompt; readGrades reads the grades of every label and refuses bad files;
// gradeSums counts the replies that pass by speaker and set.
func TestBlind(t *testing.T) {
	ps := make([]prompt, testPrompts+2)
	for k := range ps {
		ps[k].user = "question " + string(rune('A'+k%26)) + strings.Repeat("!", k/26)
	}
	var gs []graded
	for _, model := range []string{"final", "gpt2"} {
		var rf replyFile
		for k := range ps {
			rf.Replies = append(rf.Replies, fileReply{Prompt: k, Stopped: k%3 != 0, IDs: k, Text: model + "'s reply to " + ps[k].user})
		}
		gs = append(gs, graded{model, rf})
	}
	text, key := blind(gs, ps)
	again, _ := blind(gs, ps)
	if again != text {
		t.Errorf("the blind file is not the same twice")
	}
	n := 2 * len(ps)
	if len(key) != n {
		t.Fatalf("%d labels, want %d", len(key), n)
	}
	inOrder := true
	for i, k := range key {
		if k.Label != i+1 {
			t.Errorf("key %d has label %d", i, k.Label)
		}
		idx := k.Prompt - 1
		if k.Set == "fixed" {
			idx += testPrompts
		}
		r := gs[map[string]int{"final": 0, "gpt2": 1}[k.Model]].rf.Replies[idx]
		entry := "## " + strconv.Itoa(k.Label) + "\nPrompt: " + ps[idx].user + "\nReply:\n" + r.Text + "\n\n"
		if !strings.Contains(text, entry) || k.Stopped != r.Stopped || k.IDs != r.IDs || (k.Set == "fixed") != (idx >= testPrompts) {
			t.Errorf("label %d: %+v; its entry in the file: %v", k.Label, k, strings.Contains(text, entry))
		}
		if i > 0 && (key[i-1].Model != k.Model || key[i-1].Prompt+1 != k.Prompt) {
			inOrder = false
		}
	}
	if inOrder || strings.Count(text, "\n## ") != n {
		t.Errorf("the labels follow the speakers' order: %v; %d entries", inOrder, strings.Count(text, "\n## "))
	}

	var b strings.Builder
	b.WriteString("# grades\n\n")
	for l := n; l >= 1; l-- {
		b.WriteString(strconv.Itoa(l) + " 3 3 2 yes # fine\n")
	}
	grades, err := readGrades(strings.NewReader(b.String()), n)
	if err != nil {
		t.Fatal(err)
	}
	if grades[n-1] != (grade{3, 3, 2, "yes"}) {
		t.Errorf("label %d's grades: %+v", n, grades[n-1])
	}
	low := []grade{{1, 3, 3, "no"}, {3, 1, 3, "unclear"}, {3, 3, 1, "no"}} // the first three replies that stopped fail on one grade each
	var failed []keyEntry
	for i, k := range key {
		if k.Stopped && len(failed) < len(low) {
			grades[i] = low[len(failed)]
			failed = append(failed, k)
		}
	}
	sums := gradeSums(key, grades)
	for _, model := range []string{"final", "gpt2"} {
		all := sums[[2]string{model, "all"}]
		test, fixed := sums[[2]string{model, "test"}], sums[[2]string{model, "fixed"}]
		wantPassed := 2 * len(ps) / 3 // every third reply did not stop
		for _, k := range failed {
			if k.Model == model {
				wantPassed--
			}
		}
		if all.replies != len(ps) || test.replies != testPrompts || fixed.replies != 2 || all.passed != wantPassed ||
			all.stopped != 2*len(ps)/3 || all.passed != test.passed+fixed.passed || all.correct["yes"]+all.correct["no"]+all.correct["unclear"] != len(ps) {
			t.Errorf("%s: all %+v, test %+v, fixed %+v; want %d passed", model, *all, *test, *fixed, wantPassed)
		}
	}
	var rest strings.Builder // the lines of every label but 1, each valid
	for l := 2; l <= n; l++ {
		rest.WriteString(strconv.Itoa(l) + " 2 2 2 unclear\n")
	}
	if _, err := readGrades(strings.NewReader("1 1 1 1 no\n"+rest.String()), n); err != nil {
		t.Errorf("a whole file of the lowest grades: %v", err)
	}
	for _, bad := range []string{
		"1 3 3 3",
		"1 3 3 3 yes extra",
		"x 3 3 3 yes",
		"0 3 3 3 yes",
		strconv.Itoa(n+1) + " 3 3 3 yes",
		"1 4 3 3 yes",
		"1 3 0 3 yes",
		"1 3 3 4 yes",
		"1 3 3 3 maybe",
		"1 3 3 3 yes\n1 2 2 2 no",
		"",
	} {
		if _, err := readGrades(strings.NewReader(bad+"\n"+rest.String()), n); err == nil {
			t.Errorf("readGrades of %q and the other labels gave no error", bad)
		}
	}
	testutil.MustPanicWith(t, "blind of too few replies", "gpt2: blind", func() { blind([]graded{{"final", replyFile{}}}, ps) })
	swapped := graded{"final", replyFile{Replies: slices.Clone(gs[0].rf.Replies)}}
	swapped.rf.Replies[0], swapped.rf.Replies[1] = swapped.rf.Replies[1], swapped.rf.Replies[0]
	testutil.MustPanicWith(t, "blind of replies out of order", "gpt2: blind: final's reply 0 is to prompt 1", func() { blind([]graded{swapped}, ps) })
}

// TestTopRises: the ids are ranked by the size of their positions' summed
// change, either sign, a tie by the smaller id; each counts its positions;
// k past the ids gives them all.
func TestTopRises(t *testing.T) {
	ids := []uint16{5, 7, 5, 9, 7, 5, 3}
	pos := []int{0, 1, 2, 3, 4, 5, 6}
	d := []float64{-1, 2, -1, 0.5, 2, -1, -0.5}
	got := topRises(ids, pos, d, 3)
	want := []idRise{{7, 2, 4}, {5, 3, -3}, {3, 1, -0.5}}
	if !slices.Equal(got, want) {
		t.Errorf("topRises = %v, want %v", got, want)
	}
	if got := topRises(ids, pos[:2], d[:2], 5); !slices.Equal(got, []idRise{{7, 1, 2}, {5, 1, -1}}) {
		t.Errorf("topRises of two ids, k = 5: %v", got)
	}
}
