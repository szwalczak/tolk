package gpt2

import (
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/gpt"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The tests of step 4's instruments (history_experiments_test.go), on made-up
// conversations and a small GPT-2, without the data.

// sized returns a conversation of the given number of exchanges that tmpl
// writes in n ids, its first question named name, its last reply of as many "#"
// as that takes: a byte that no merge of the small tokenizer joins.
func sized(t *testing.T, tmpl *chat.Template, name string, exchanges, n int) chat.Conversation {
	t.Helper()
	var conv chat.Conversation
	for range exchanges {
		conv = append(conv, chat.Turn{Role: chat.User, Text: "a"}, chat.Turn{Role: chat.Assistant, Text: "b"})
	}
	conv[0].Text = name
	last := &conv[len(conv)-1].Text
	*last = strings.Repeat("#", n-len(tmpl.Encode(conv))+1)
	if got := len(tmpl.Encode(conv)); got != n {
		t.Fatalf("%s: %d ids, want %d", name, got, n)
	}
	return conv
}

// TestHistorySet: of conversations of one, two and three exchanges, two holds
// those of two, fit those of them that leave room for four strangers of 96 ids
// in T + 1, to the id, and strangers those of one exchange and at most 96 ids.
func TestHistorySet(t *testing.T) {
	_, _, tmpl, _ := madeUpChat(t)
	const window = 1024
	room := window + 1 - 4*95
	convs := []chat.Conversation{
		sized(t, tmpl, "c", 2, room+1), sized(t, tmpl, "ab", 1, 96), sized(t, tmpl, "aa", 2, room), sized(t, tmpl, "b", 1, 97),
		sized(t, tmpl, "ba", 3, 60), sized(t, tmpl, "bab", 1, 20), sized(t, tmpl, "aaaa", 2, 30),
	}
	set := historySetOf(tmpl, convs, window)
	same := func(name string, got []chat.Conversation, want ...int) {
		if !slices.EqualFunc(got, want, func(c chat.Conversation, k int) bool { return slices.Equal(c, convs[k]) }) {
			t.Errorf("%s = %.60v…, want the conversations %v", name, got, want)
		}
	}
	same("two", set.two, 0, 2, 6)
	same("strangers", set.strangers, 1, 5)
	if !slices.Equal(set.fit, []int{1, 2}) {
		t.Errorf("fit = %v, want [1 2]", set.fit)
	}
	// What fit promises: the longest four strangers before the longest that fits
	// take the window whole.
	s := convs[1]
	if n := len(tmpl.Encode(after([]chat.Conversation{s, s, s, s}, convs[2]))); n != window+1 {
		t.Errorf("four strangers of 96 ids before one of %d take %d ids, want T + 1 = %d", room, n, window+1)
	}
}

// TestPick: k different indices below n, the same for one seed, each index as
// likely in each place.
func TestPick(t *testing.T) {
	rng := tensor.NewRNG(1)
	var counts [3][5]int
	const draws = 20000
	for range draws {
		p := pick(rng, 5, 3)
		if len(p) != 3 || p[0] == p[1] || p[0] == p[2] || p[1] == p[2] {
			t.Fatalf("pick(5, 3) = %v, want three different indices", p)
		}
		for i, k := range p {
			counts[i][k]++
		}
	}
	for i := range counts {
		for k, n := range counts[i] {
			if sd := math.Sqrt(draws * 0.2 * 0.8); !(math.Abs(float64(n)-draws*0.2) <= 5*sd) {
				t.Errorf("index %d in place %d: %d of %d draws, want a fifth within 5 sd of %.0f", k, i, n, draws, sd)
			}
		}
	}
	if p := pick(rng, 3, 3); !slices.Equal(slices.Sorted(slices.Values(p)), []int{0, 1, 2}) {
		t.Errorf("pick(3, 3) = %v, want a permutation", p)
	}
}

// TestStrangerArms: each of the nine arms holds the conversations that fit, in
// order, behind 1, 2 or 4 exchanges, each exchange one of the strangers, none
// twice before one conversation; an arm of more strangers ends with the arm of
// fewer of the same draw; and the draws differ.
func TestStrangerArms(t *testing.T) {
	_, _, tmpl, _ := madeUpChat(t)
	var set historySet
	strangers := map[string]bool{}
	for i := range 7 {
		name := strings.Repeat("c", i+1)
		set.strangers = append(set.strangers, sized(t, tmpl, name, 1, 30))
		strangers[name] = true
	}
	for i := range 5 {
		set.two = append(set.two, sized(t, tmpl, strings.Repeat("b", i+1), 2, 40))
	}
	set.fit = []int{0, 2, 3}
	arms := strangerArms(set)
	if len(arms) != 3 {
		t.Fatalf("%d counts of strangers, want 3", len(arms))
	}
	var nearest []string // by draw, the strangers next to the conversations
	for i, k := range []int{1, 2, 4} {
		if len(arms[i]) != 3 {
			t.Fatalf("%d strangers: %d draws, want 3", k, len(arms[i]))
		}
		for d, convs := range arms[i] {
			if len(convs) != len(set.fit) {
				t.Fatalf("%d strangers, draw %d: %d conversations, want %d", k, d, len(convs), len(set.fit))
			}
			var next []string
			for c, conv := range convs {
				own := set.two[set.fit[c]]
				if len(conv) != 2*k+4 || !slices.Equal(conv[2*k:], own) {
					t.Fatalf("%d strangers, draw %d: conversation %d has %d turns and ends with %.60v…, want %d, its own %.60v… last", k, d, c, len(conv), conv[2*k:], 2*k+4, own)
				}
				met := map[string]bool{}
				for j := 0; j < 2*k; j += 2 {
					name := conv[j].Text
					if !strangers[name] || met[name] || conv[j].Role != chat.User || conv[j+1].Role != chat.Assistant || !strings.HasPrefix(conv[j+1].Text, "#") {
						t.Errorf("%d strangers, draw %d, conversation %d: %q is no stranger, or comes twice", k, d, c, name)
					}
					met[name] = true
				}
				next = append(next, conv[2*k-2].Text)
				if i > 0 {
					if fewer := arms[i-1][d][c]; !slices.Equal(conv[len(conv)-len(fewer):], fewer) {
						t.Errorf("%d strangers, draw %d, conversation %d does not end with the arm of fewer", k, d, c)
					}
				}
			}
			if i == 0 {
				nearest = append(nearest, strings.Join(next, " "))
			}
		}
	}
	slices.Sort(nearest)
	if len(slices.Compact(nearest)) < 2 {
		t.Errorf("the draws are the same: %v", nearest)
	}
}

// TestLastReplies: the bits and the bytes of each conversation are those of its
// last reply's text, not of its end nor of an earlier reply, as chat.Score has
// them on the whole conversation.
func TestLastReplies(t *testing.T) {
	f, convs := smallFinal(t)
	bits, bytes := lastReplies(f.m, f.tmpl, convs)
	scored := chat.Score(f.m, f.tmpl, convs)
	if len(bits) != len(convs) || len(bytes) != len(convs) {
		t.Fatalf("%d bits and %d bytes of %d conversations", len(bits), len(bytes), len(convs))
	}
	for k, conv := range convs {
		want := scored[k][len(conv)/2-1].Text / math.Ln2
		if bits[k] != want || want == 0 || bytes[k] != float64(len(conv[len(conv)-1].Text)) {
			t.Errorf("conversation %d: %v bits of %v bytes, want %v of %d", k, bits[k], bytes[k], want, len(conv[len(conv)-1].Text))
		}
	}
}

// planted is a Scorer of a history's known worth: the id after row r of a window
// costs 2 + r/256 bits, and 2 more behind a single question. So an exchange
// before the question is worth 2 bits an id, less 1/256 for each id that it
// takes, and a stranger costs 1/256 for each of its own.
type planted struct {
	c    gpt.Config
	user uint16 // the id that opens a question
}

func (p planted) Shape() gpt.Config { return p.c }

func (p planted) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	z := tensor.New(len(rows), p.c.V)
	for i, row := range rows {
		r := row % t
		if r == t-1 {
			continue // the id after it is the reply's end, which no text counts
		}
		bits, questions := 2+float64(r)/256, 0
		for _, id := range ids[row-r : row+1] {
			questions += b2i(id == p.user)
		}
		if questions == 1 {
			bits += 2
		}
		q := math.Exp2(-bits) // the softmax of ln((V − 1)·q/(1 − q)) among zeros
		z.Data[i*p.c.V+int(ids[row+1])] = float32(math.Log(float64(p.c.V-1) * q / (1 - q)))
	}
	return z
}

// TestWeighHistory: on planted, whose every loss is known, G is what the
// exchange before is worth and C_k what the strangers of each arm cost by their
// ids, over the conversations that fit alone, the mean of the draws, with G's
// standard error.
func TestWeighHistory(t *testing.T) {
	c, _, tmpl, _ := madeUpChat(t)
	shape := drawShape
	shape.V = c.Tok.Size()
	m := planted{shape, tmpl.Encode(chat.Conversation{{Role: chat.User, Text: "a"}})[1]}
	set := historySet{
		two: []chat.Conversation{sized(t, tmpl, "b", 2, 40), sized(t, tmpl, "bb", 2, 90), sized(t, tmpl, "bcbcbc", 2, 70)},
		fit: []int{0, 2},
	}
	for i := range 6 {
		set.strangers = append(set.strangers, sized(t, tmpl, strings.Repeat("c", i+1), 1, 20+3*i))
	}
	size := func(conv chat.Conversation) float64 { return float64(len(tmpl.Encode(conv))) }

	var worth, bytes []float64 // of the conversations that fit, G's bits and the bytes
	for _, k := range set.fit {
		conv := set.two[k]
		n := float64(len(conv[3].Text))
		worth, bytes = append(worth, n*(2-(size(conv)-size(conv[2:]))/256)), append(bytes, n)
	}
	wantG, wantSE := ratioError(worth, bytes)
	g, se, costs := weighHistory(t, m, tmpl, set)
	if !(math.Abs(g-wantG) <= 1e-5) || !(math.Abs(se-wantSE) <= 1e-5) || wantSE == 0 {
		t.Errorf("G = %v, SE %v; want %v, %v, the SE not 0", g, se, wantG, wantSE)
	}
	arms := strangerArms(set)
	if len(costs) != len(arms) {
		t.Fatalf("%d costs, want %d", len(costs), len(arms))
	}
	for i, draws := range arms {
		cost := make([]float64, len(bytes))
		for _, convs := range draws {
			for c, conv := range convs {
				cost[c] += bytes[c] * (size(conv) - size(set.two[set.fit[c]])) / 256 / float64(len(draws))
			}
		}
		if want, _ := ratioError(cost, bytes); !(math.Abs(costs[i]-want) <= 1e-5) || want <= 0 {
			t.Errorf("%d strangers cost %v, want %v, above 0", strangerCounts[i], costs[i], want)
		}
	}
}

// TestPairedError: the difference of two scores over the bytes, and its error
// by the conversations' differences alone: what the two scores share adds
// nothing to it.
func TestPairedError(t *testing.T) {
	bytes := []float64{1, 1}
	for _, shared := range []float64{0, 1000} { // ratioError's example, x = (1, 3)
		if d, se := pairedError([]float64{shared + 1, 3}, []float64{shared, 0}, bytes); d != 2 || se != 1 {
			t.Errorf("with %v shared: %v, %v; want 2, 1", shared, d, se)
		}
	}
}

// TestMostExchanges is derivation 5's rule on made-up numbers.
func TestMostExchanges(t *testing.T) {
	nan := math.NaN()
	for _, tt := range []struct {
		name  string
		g, se float64
		costs []float64
		want  int
	}{
		{"the prediction", 0.032, 0.005, []float64{0.005, 0.007, 0.01}, 5},
		{"strangers that help", 0.032, 0.005, []float64{-0.001, -0.002, -0.003}, 5},
		{"four cost too much", 0.032, 0.005, []float64{0.005, 0.02, 0.04}, 3},
		{"two cost too much", 0.032, 0.005, []float64{0.005, 0.04, 0.05}, 2},
		{"one costs too much", 0.032, 0.005, []float64{0.04, 0.05, 0.06}, 1},
		{"two cost too much, and four do not", 0.032, 0.005, []float64{0.005, 0.04, 0.01}, 2},
		{"one costs too much, and more do not", 0.032, 0.005, []float64{0.04, 0.01, 0.01}, 1},
		{"a cost of G itself", 0.032, 0.005, []float64{0.005, 0.032, 0.04}, 2},
		{"G within its noise", 0.032, 0.02, []float64{0.005, 0.007, 0.01}, 1},
		{"0 at the end of G's interval", 1.96, 1, []float64{0, 0, 0}, 1},
		{"0 just outside it", 1.9601, 1, []float64{0, 0, 0}, 5},
		{"an exchange that hurts", -0.03, 0.005, []float64{0.005, 0.007, 0.01}, 1},
		{"G not a number", nan, 0.005, []float64{0, 0, 0}, 1},
		{"its error not a number", 0.032, nan, []float64{0, 0, 0}, 1},
		{"a cost not a number", 0.032, 0.005, []float64{0.005, nan, 0.01}, 2},
	} {
		if got := mostExchanges(tt.g, tt.se, tt.costs); got != tt.want {
			t.Errorf("%s: K = %d, want %d", tt.name, got, tt.want)
		}
	}
}

// TestRotations: 12 questions in groups of 4 give 12 conversations, in which
// every question stands once at every turn, and every conversation holds its
// group, each question after the one before it in the group's circle.
func TestRotations(t *testing.T) {
	convs := rotations(12, 4)
	if len(convs) != 12 || !slices.Equal(convs[0], []int{0, 1, 2, 3}) || !slices.Equal(convs[6], []int{6, 7, 4, 5}) {
		t.Fatalf("rotations(12, 4) = %v", convs)
	}
	for j := range 4 {
		var at []int
		for _, qs := range convs {
			at = append(at, qs[j])
		}
		slices.Sort(at)
		for q, got := range at {
			if got != q {
				t.Fatalf("turn %d asks %v, want every question once", j+1, at)
			}
		}
	}
	testutil.MustPanicWith(t, "a group cut short", "gpt2: rotations of 10", func() { rotations(10, 4) })
	testutil.MustPanicWith(t, "groups of none", "gpt2: rotations of 10", func() { rotations(10, 0) })
}

// TestEndedWithin: turnsOf keeps the replies at its turns, in order;
// endedWithin counts a reply that ended with its end among the first ids, 255 of
// text and the end in 256, and not one that filled its room; and stopShares
// gives their shares by the prompts' indices, whatever the order of the replies,
// as the turns of rotations give them.
func TestEndedWithin(t *testing.T) {
	r := func(prompt, ids int, stopped bool) fileReply {
		return fileReply{Prompt: prompt, IDs: ids, Stopped: stopped}
	}
	rs := []fileReply{
		r(0, 255, true), r(1, 256, true), r(2, 10, false), r(3, 0, true),
		r(1, 1, true), r(2, 255, true), r(3, 300, true), r(0, 20, true),
	}
	if got := turnsOf(rs, depthTurns, 1, 3); !slices.Equal(got, []fileReply{rs[1], rs[2], rs[5], rs[6]}) {
		t.Errorf("turnsOf 2 and 3 = %v", got)
	}
	soon := endedWithin(rs, 256)
	if got := stopShares(soon); !slices.Equal(got, []float64{1, 0.5, 0.5, 0.5}) {
		t.Errorf("the shares within 256 ids = %v, want [1 0.5 0.5 0.5]", got)
	}
	if got := stopShares(turnsOf(soon, depthTurns, 1, 2)); !slices.Equal(got, []float64{0, 1}) {
		t.Errorf("the shares within 256 ids at turn 2 = %v, want prompt 1's 0 and prompt 2's 1", got)
	}
	if got := stopShares(rs); !slices.Equal(got, []float64{1, 1, 0.5, 1}) { // and rs is as it was
		t.Errorf("the shares that ended = %v, want [1 1 0.5 1]", got)
	}
	if got := stopShares([]fileReply{r(7, 1, true), r(2, 1, false)}); !slices.Equal(got, []float64{0, 1}) {
		t.Errorf("the shares of prompts 7 and 2 = %v, want [0 1], prompt 2's first", got)
	}
}

// smallFinal returns a final of a small random model with madeUpChat's corpus
// and template, its state and recipe left out, and the corpus's conversations.
func smallFinal(t *testing.T) (*final, []chat.Conversation) {
	t.Helper()
	c, convs, tmpl, _ := madeUpChat(t)
	shape := drawShape
	shape.V = c.Tok.Size()
	return &final{m: gpt2test.Random(shape, 4), c: c, tmpl: tmpl}, convs
}

// TestTalkReplies: the replies of several conversations, drawn on copies at
// once, are those of chat.Talk on the model alone, one conversation after
// another, with the seeds 1, 2, … in the order of the replies, within the
// limits given; the file holds them with the room of each and names the limits,
// and is read back without a model.
func TestTalkReplies(t *testing.T) {
	f, _ := smallFinal(t)
	ps := []prompt{{user: "aa ab"}, {user: "b"}, {user: "ba c"}, {user: "aaab"}, {user: "c"}}
	convs := [][]int{{0, 1, 2, 3}, {4, 4}, {3, 0, 1}}
	s := nn.Sampler{Temp: 100, TopP: 1} // every id about as likely, so that a reply meets one that ends it
	l := chat.LimitsOf(f.m.Config.T)
	l.Most = 1 // so few that it, and not the room, drops an exchange
	path := filepath.Join(t.TempDir(), "made", "talks")
	rf := talkReplies(t, path, f, l, s, ps, convs)
	if len(rf.Replies) != 9 {
		t.Fatalf("%d replies, want 9", len(rf.Replies))
	}
	i, stops, left := 0, map[string]int{}, 0 // left: the prompts from which l.Most alone leaves an exchange out
	for c, questions := range convs {
		talk := chat.NewTalk(f.tmpl, l)
		for j, q := range questions {
			if err := talk.Ask(ps[q].user); err != nil {
				t.Fatal(err)
			}
			prompt, dropped := talk.Prompt()
			if dropped > 0 {
				turns := talk.Turns()
				with := len(prompt) + len(turns[dropped-2].IDs) + len(turns[dropped-1].IDs) + 4
				left += b2i(with <= l.T-l.Room)
			}
			sampler := s
			for range talk.Reply(f.m, tensor.NewRNG(uint64(i+1)), &sampler) {
			}
			said := talk.Turns()[2*j+1]
			want := fileReply{Prompt: q, Seed: uint64(i + 1), Room: f.m.Config.T - len(prompt), IDs: len(said.IDs),
				Stopped: said.End != chat.Open, Stop: said.End.String(), Text: said.Text}
			if rf.Replies[i] != want {
				t.Errorf("conversation %d, turn %d: %+v, want %+v", c+1, j+1, rf.Replies[i], want)
			}
			stops[want.Stop]++
			i++
		}
	}
	if left == 0 || len(stops) < 2 {
		t.Errorf("%d prompts cut by the limit on exchanges, and the ends %v: the test needs such a prompt, and replies that end in more than one way", left, slices.Sorted(maps.Keys(stops)))
	}
	text, err := os.ReadFile(path + ".txt")
	if err != nil || strings.Count(string(text), "# Conversation ") != 3 || strings.Count(string(text), "\n▸") < 9 {
		t.Errorf("the conversations' text: %v\n%.200s", err, text)
	}

	f.m = nil // a read-back draws nothing
	if back := talkReplies(t, path, f, l, s, ps, convs); !slices.Equal(back.Replies, rf.Replies) || back.Seconds != rf.Seconds {
		t.Error("the replies read back differ")
	}
	if want := fmt.Sprintf("%+v", l); !strings.HasSuffix(rf.From, want) {
		t.Errorf("the file's replies are of %q, want the limits %s named, so that readReplies refuses others", rf.From, want)
	}
}
