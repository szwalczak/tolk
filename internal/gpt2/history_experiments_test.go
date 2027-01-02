package gpt2

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/scaling"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// How much of a conversation phase 12's final model should read again (step 4,
// D9, D10 and derivation 5 of tasks/13-conversation.md): what the exchange
// before a question is worth to its reply and what older, unrelated ones cost,
// in bits a byte on val's conversations, which set K; and how often a reply
// ends at each turn of a conversation.

// historyDir holds step 4's replies, and the logs of its tests.
var historyDir = filepath.Join(testutil.CheckpointDir, "phase13", "history")

// strangerIDs is the most ids of a stranger, a conversation of one exchange
// that stands before another one, its <|endoftext|> among them.
const strangerIDs = 96

// strangerCounts are the numbers of strangers weighed, each a history of so
// many exchanges before the one that the question follows.
var strangerCounts = []int{1, 2, 4}

// strangerDraws is how many times the strangers are drawn, and strangerSeed the
// seed of the generator that draws them all.
const (
	strangerDraws = 3
	strangerSeed  = 13
)

// historySet is what derivation 5 scores of a list of conversations.
type historySet struct {
	two       []chat.Conversation // those of two exchanges
	fit       []int               // which of two fit the window behind as many strangers as the most weighed, of any length
	strangers []chat.Conversation // those of one exchange and at most strangerIDs ids
}

// historySetOf returns the historySet of convs, as f writes them, for a window
// of t ids, each of its lists in the order of convs.
func historySetOf(f chat.Format, convs []chat.Conversation, t int) historySet {
	var set historySet
	longest := slices.Max(strangerCounts) * (strangerIDs - 1) // one <|endoftext|> opens them all
	for _, conv := range convs {
		ids, _ := f.Replies(conv)
		switch {
		case len(conv) == 4:
			if len(ids)+longest <= t+1 {
				set.fit = append(set.fit, len(set.two))
			}
			set.two = append(set.two, conv)
		case len(conv) == 2 && len(ids) <= strangerIDs:
			set.strangers = append(set.strangers, conv)
		}
	}
	return set
}

// pick returns k different indices of 0 … n−1 in the order that rng draws them,
// each order as likely: the first k places of a Fisher–Yates shuffle. Panics if
// k > n.
func pick(rng *tensor.RNG, n, k int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	for i := range k {
		j := i + rng.IntN(n-i)
		p[i], p[j] = p[j], p[i]
	}
	return p[:k]
}

// after returns conv with the exchanges of strangers before it, the first of
// them the nearest to it: a history grows at its old end, so one stranger more
// is one exchange more that a larger K would keep.
func after(strangers []chat.Conversation, conv chat.Conversation) chat.Conversation {
	for _, s := range strangers {
		conv = slices.Concat(s, conv)
	}
	return conv
}

// strangerArms returns the conversations of set that fit behind strangers, in
// each of derivation 5's arms: arms[i][d][c] is conversation set.fit[c] behind
// strangerCounts[i] strangers, those of draw d of strangerDraws. The strangers
// of a conversation in a draw differ from each other (pick), and a smaller
// count takes the first of a larger one's.
func strangerArms(set historySet) [][][]chat.Conversation {
	rng := tensor.NewRNG(strangerSeed)
	arms := make([][][]chat.Conversation, len(strangerCounts))
	for range strangerDraws {
		drew := make([][]chat.Conversation, len(arms))
		for _, c := range set.fit {
			var met []chat.Conversation
			for _, s := range pick(rng, len(set.strangers), slices.Max(strangerCounts)) {
				met = append(met, set.strangers[s])
			}
			for i, k := range strangerCounts {
				drew[i] = append(drew[i], after(met[:k], set.two[c]))
			}
		}
		for i := range arms {
			arms[i] = append(arms[i], drew[i])
		}
	}
	return arms
}

// lastReplies returns, for each of convs as f writes it, the bits of the text
// of its last reply on m, after all that comes before it (chat.Score), and the
// bytes of that text.
func lastReplies(m chat.Scorer, f chat.Format, convs []chat.Conversation) (bits, bytes []float64) {
	scored := chat.Score(m, f, convs)
	for k, rs := range scored {
		scored[k] = rs[len(rs)-1:]
	}
	return convText(scored)
}

// mean returns the mean of xs, at least two (scaling.MeanSD).
func mean(xs []float64) float64 {
	m, _ := scaling.MeanSD(xs)
	return m
}

// at returns the entries idx of xs, in the order of idx.
func at(xs []float64, idx []int) []float64 {
	out := make([]float64, len(idx))
	for i, k := range idx {
		out[i] = xs[k]
	}
	return out
}

// mostExchanges is derivation 5's rule: K, the most exchanges that a prompt
// keeps before its question, by g, what the exchange before is worth, its
// standard error se, and costs, costs[i] what strangerCounts[i] older ones
// cost, all in bits a byte.
//   - If g ± 1.96·se holds 0, K = 1.
//   - Otherwise K = 1 + the largest count whose cost is below g, as every
//     smaller count's is; and 1 if the first count's is not.
//
// A NaN gives no reason to keep more, so K = 1.
func mostExchanges(g, se float64, costs []float64) int {
	most := 1
	if !(math.Abs(g) > 1.96*se) {
		return most
	}
	for i, c := range costs {
		if !(c < g) {
			break
		}
		most = 1 + strangerCounts[i]
	}
	return most
}

// weighHistory returns what derivation 5's rule reads of set on m, in bits a byte
// of the last replies (lastReplies) of the conversations of set that fit, as f
// writes them: g, what the exchange before the question is worth, alone − own,
// with its standard error, and costs, costs[i] what strangerCounts[i] strangers
// cost, the mean of their draws (strangerArms) − own. Own is the conversation as
// it is, and alone its last question and reply.
//
// Every difference is paired by conversation (pairedError). It logs them all,
// with G on every conversation of two exchanges, each draw's cost, and each cost
// less g.
func weighHistory(t *testing.T, m chat.Scorer, f chat.Format, set historySet) (g, se float64, costs []float64) {
	t.Helper()
	last := make([]chat.Conversation, len(set.two))
	for c, conv := range set.two {
		last[c] = conv[2:]
	}
	own, bytes := lastReplies(m, f, set.two)
	alone, _ := lastReplies(m, f, last)
	worth := func(name string) (g, se float64) {
		g, se = pairedError(alone, own, bytes)
		bpb, bpbSE := ratioError(own, bytes)
		t.Logf("%s %d: own %.4f bits a byte (SE %.4f) of %.0f bytes a reply; G = %+.4f, SE %.4f (%+.1f SE), 95%% interval [%+.4f, %+.4f]",
			name, len(own), bpb, bpbSE, mean(bytes), g, se, g/se, g-1.96*se, g+1.96*se)
		return g, se
	}
	worth("all")
	own, alone, bytes = at(own, set.fit), at(alone, set.fit), at(bytes, set.fit)
	g, se = worth("those that fit,")
	for i, draws := range strangerArms(set) {
		k := strangerCounts[i]
		bits := make([]float64, len(own)) // the mean of the draws
		var each []string
		for _, convs := range draws {
			drew, _ := lastReplies(m, f, convs)
			for c, b := range drew {
				bits[c] += b / float64(len(draws))
			}
			diff, diffSE := pairedError(drew, own, bytes)
			each = append(each, fmt.Sprintf("%+.4f (SE %.4f)", diff, diffSE))
		}
		cost, costSE := pairedError(bits, own, bytes)
		less, lessSE := pairedError(bits, alone, bytes)
		costs = append(costs, cost)
		t.Logf("C_%d = %+.4f, SE %.4f (%+.1f SE), by draw %s; C_%d − G = %+.4f, SE %.4f (%+.1f SE)",
			k, cost, costSE, cost/costSE, strings.Join(each, ", "), k, less, lessSE, less/lessSE)
	}
	return g, se, costs
}

// TestHistory weighs a conversation's history on the final model, on the GPU, and
// applies derivation 5's rule for K (mostExchanges). The last reply of each of
// val's conversations of two exchanges is scored after the conversation as it
// is, after its last question alone, and after 1, 2 and 4 exchanges of strangers
// before the conversation as it is, drawn three times (weighHistory).
//
// The rule's K must be the one of chat.LimitsOf. Skips without the checkpoint,
// the data or a GPU. About a minute and 4.4 GB:
//
//	LLM_LONG=1 go test -v -run 'TestHistory$' ./internal/gpt2
func TestHistory(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	m, err := gpu.NewModel(gputest.Context(t), f.m)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	set := historySetOf(f.tmpl, decoded(t, f.c, f.tmpl, f.c.Chat.Parts[1]), f.m.Config.T)
	t.Logf("val: %d conversations of two exchanges, %d of them fit behind any %d strangers, drawn from %d of at most %d ids",
		len(set.two), len(set.fit), slices.Max(strangerCounts), len(set.strangers), strangerIDs)

	start := time.Now()
	g, se, costs := weighHistory(t, m, f.tmpl, set)
	most := mostExchanges(g, se, costs)
	t.Logf("scored in %v; derivation 5's rule: K = %d", time.Since(start).Round(time.Second), most)
	if got := chat.LimitsOf(f.m.Config.T).Most; got != most {
		t.Errorf("chat.LimitsOf keeps at most %d exchanges, want the rule's %d", got, most)
	}
}

// depthQuestions and depthTurns are D10's measurement of the ends by turn: so
// many first questions of val, in conversations of so many turns.
const (
	depthQuestions = 60
	depthTurns     = 4
)

// rotations returns n conversations of size questions each, as indices of
// questions 0 … n−1: the questions in groups of size in their order, and each
// group asked in its size rotations. So every question stands once at every
// turn, and once in each conversation of its group.
//
// Panics unless size ≥ 1 divides n.
func rotations(n, size int) [][]int {
	if size < 1 || n%size != 0 {
		panic(fmt.Sprintf("gpt2: rotations of %d questions in groups of %d", n, size))
	}
	convs := make([][]int, n)
	for c := range convs {
		first, r := c/size*size, c%size
		for j := range size {
			convs[c] = append(convs[c], first+(r+j)%size)
		}
	}
	return convs
}

// talkReplies returns f's replies in the conversations convs within l, by the
// setting s, each conversation a list of questions, the users' turns of ps by
// index. The replies are in the order of the conversations and of their turns,
// and reply i = 0, 1, … of them all is drawn with the seed i + 1, so that no two
// share one: replies to different questions at one seed are not independent
// (derivation 5 of tasks/13-conversation.md).
//
// They are read back from path + ".json" if it holds them, drawn by the same
// model within the same l, or else drawn by converse on copies of f's model and
// written there (writeReplies), with the conversations as a text, each reply
// after a ▸. It fails t with the errors of readReplies, of a question refused
// and of writing.
func talkReplies(t *testing.T, path string, f *final, l chat.Limits, s nn.Sampler, ps []prompt, convs [][]int) replyFile {
	t.Helper()
	var tasks []task
	first := make([]int, len(convs)) // the index of each conversation's first reply
	for c, questions := range convs {
		first[c] = len(tasks)
		for _, q := range questions {
			tasks = append(tasks, task{prompt: q, seed: uint64(len(tasks) + 1)})
		}
	}
	from := fmt.Sprintf("%s in conversations within %+v", finalCkpt, l)
	if rf, ok, err := readReplies(path+".json", from, s, tasks); err != nil {
		t.Fatal(err)
	} else if ok {
		return rf
	}
	start := time.Now()
	talks, errs := make([][]exchange, len(convs)), make([]error, len(convs))
	onCopies(copies(f.m, drawWorkers), len(convs), func(m *gpt.Model, c int) {
		var questions []string
		for _, q := range convs[c] {
			questions = append(questions, ps[q].user)
		}
		talks[c], errs[c] = converse(m, f.tmpl, l, questions, s, tasks[first[c]].seed)
	})
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
	rf := replyFile{From: from, Sampler: setting(s), Seconds: time.Since(start).Seconds()}
	var out strings.Builder
	for c, xs := range talks {
		fmt.Fprintf(&out, "# Conversation %d\n\n", c+1)
		for j, x := range xs {
			r := fileReply{Prompt: convs[c][j], Seed: x.seed, Room: l.T - len(x.prompt), IDs: len(x.said.IDs),
				Stopped: x.said.End != chat.Open, Stop: x.said.End.String(), Text: x.said.Text}
			rf.Replies = append(rf.Replies, r)
			fmt.Fprintf(&out, "%d. %s after %d ids of a room of %d, seed %d, %d turns left out\n%s\n▸%s\n\n",
				j+1, r.Stop, r.IDs, r.Room, r.Seed, x.dropped, x.asked.Text, r.Text)
		}
	}
	writeReplies(t, path, rf, out.String())
	return rf
}

// turnsOf returns, of xs, one for each reply to conversations of turns turns each
// (talkReplies), those of the turns lo to hi − 1, counted from 0, in their order.
func turnsOf[T any](xs []T, turns, lo, hi int) []T {
	var out []T
	for i, x := range xs {
		if j := i % turns; lo <= j && j < hi {
			out = append(out, x)
		}
	}
	return out
}

// endedWithin returns rs with those replies alone as stopped that did so within
// n ids, their end among them.
func endedWithin(rs []fileReply, n int) []fileReply {
	out := slices.Clone(rs)
	for i, r := range out {
		out[i].Stopped = r.Stopped && r.IDs < n
	}
	return out
}

// TestDepth is D10's measurement of how often a reply ends at each turn of a
// conversation: the first questions of val's first 60 conversations, in 15
// groups of four, each group asked in its four rotations (rotations), on the
// final model by pickedSampler, on the CPU, within D4's rooms and no limit on
// the exchanges. 240 replies, every question once at every turn. For each turn
// it logs the replies that ended and those that ended within R₁ ids, the least
// room that any has, with the standard errors by question; then the later turns
// together against the first, and against phase 12's replies to the same
// questions at five seeds (TestFinalStops), paired by question.
//
// The replies are in historyDir/depth.json, and read back once they are there.
// Skips without the checkpoint or the data. About 12 minutes and 8.5 GB, then
// seconds:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestDepth$' ./internal/gpt2
func TestDepth(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	l := chat.LimitsOf(f.m.Config.T)
	l.Most = depthTurns - 1 // every exchange before the last question
	ps := firstTurns(t, f.c, f.tmpl, f.c.Chat.Parts[1][:stopPrompts])
	rf := talkReplies(t, filepath.Join(historyDir, "depth"), f, l, pickedSampler, ps, rotations(depthQuestions, depthTurns))

	percent := func(rs []fileReply) string {
		rate, se := stopRate(rs)
		return fmt.Sprintf("%.1f%% (SE %.1f)", 100*rate, 100*se)
	}
	lines := []string{fmt.Sprintf("turn   ended            within %d ids    room: mean  least   ids: mean   ended by", l.Last)}
	for _, turns := range [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {1, 4}} {
		rs := turnsOf(rf.Replies, depthTurns, turns[0], turns[1])
		var rooms, ids []float64
		stops := map[string]int{}
		for _, r := range rs {
			rooms, ids = append(rooms, float64(r.Room)), append(ids, float64(r.IDs))
			stops[r.Stop]++
		}
		lines = append(lines, fmt.Sprintf("%d–%d    %-15s  %-15s  %11.0f  %5.0f   %9.0f   %v", turns[0]+1, turns[1],
			percent(rs), percent(endedWithin(rs, l.Last)), mean(rooms), slices.Min(rooms), mean(ids), stops))
	}
	t.Logf("%d replies drawn in %v:\n%s", len(rf.Replies), rf.took(), strings.Join(lines, "\n"))

	soon := endedWithin(rf.Replies, l.Last)
	later := stopShares(turnsOf(soon, depthTurns, 1, depthTurns))
	against := func(name string, base []fileReply) {
		d := scaling.Compare(stopShares(base), later)
		t.Logf("ended within %d ids, turns 2 to %d against %s, %s: %+.1f points, SE %.1f, 95%% interval [%+.1f, %+.1f]",
			l.Last, depthTurns, name, percent(base), 100*d.Mean, 100*d.SE, 100*d.Lo, 100*d.Hi)
	}
	against("turn 1", turnsOf(soon, depthTurns, 0, 1))
	old, ok, err := readReplies(filepath.Join(finalDir, "stops-final.json"), finalCkpt, pickedSampler, tasksOf(f.tmpl, ps, stopSeeds))
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Log("phase 12's replies are not there: run TestFinalStops first")
		return
	}
	same := old.Replies[:depthQuestions*len(stopSeeds)] // those to the same questions, which tasksOf puts first
	against(fmt.Sprintf("phase 12's %d first turns", len(same)), endedWithin(same, l.Last))
}
