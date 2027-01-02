package gpt2

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestTalksOf: the questions are prompts in their order, each conversation is the
// list of its own, held so many times in a row; and D10's measurements are of the
// sizes that it says.
func TestTalksOf(t *testing.T) {
	ps, convs := talksOf([][]string{{"a", "b"}, {"c"}, {"a", "d"}}, 2)
	var users []string
	for _, p := range ps {
		users = append(users, p.user)
	}
	if want := []string{"a", "b", "c", "a", "d"}; !slices.Equal(users, want) {
		t.Errorf("the prompts %q, want %q", users, want)
	}
	want := [][]int{{0, 1}, {0, 1}, {2}, {2}, {3, 4}, {3, 4}}
	if !slices.EqualFunc(convs, want, slices.Equal) {
		t.Errorf("the conversations %v, want %v", convs, want)
	}

	for _, c := range []struct {
		name                string
		talks               [][]string
		times, convs, turns int
	}{{"who", whoQuestions, askTimes, 60, 1}, {"greetings", greetings, askTimes, 40, 1}, {"talks", tenTalks, 1, 10, talkTurns}} {
		_, convs := talksOf(c.talks, c.times)
		if len(convs) != c.convs || slices.ContainsFunc(convs, func(conv []int) bool { return len(conv) != c.turns }) {
			t.Errorf("%s: %d conversations, want %d of %d turns each: %v", c.name, len(convs), c.convs, c.turns, convs)
		}
	}
}

// TestWilson: the intervals of derivation 8 against values worked out apart, at 0
// and n of n among them; and each end p of one solves |k/n − p| = z·√(p(1 − p)/n).
func TestWilson(t *testing.T) {
	for _, c := range []struct {
		k, n   int
		lo, hi float64
	}{
		{0, 10, 0, 0.2775}, {5, 10, 0.2366, 0.7634}, {34, 40, 0.7093, 0.9294}, {18, 18, 0.8241, 1}, {40, 40, 0.9124, 1}, {458, 500, 0.8884, 0.9373},
	} {
		lo, hi := wilson(c.k, c.n)
		if !(math.Abs(lo-c.lo) <= 5e-5) || !(math.Abs(hi-c.hi) <= 5e-5) {
			t.Errorf("wilson(%d, %d) = %.5f, %.5f, want %.4f, %.4f", c.k, c.n, lo, hi, c.lo, c.hi)
		}
		share := float64(c.k) / float64(c.n)
		for _, p := range []float64{lo, hi} {
			if off := math.Abs(share-p) - 1.96*math.Sqrt(p*(1-p)/float64(c.n)); !(math.Abs(off) <= 1e-7) {
				t.Errorf("the end %v of wilson(%d, %d) misses its equation by %g", p, c.k, c.n, off)
			}
			if p < 0 || p > 1 {
				t.Errorf("the end %v of wilson(%d, %d) is no share", p, c.k, c.n)
			}
		}
	}
	for _, c := range []struct {
		k, n int
		want string
	}{{5, 10, "5 of 10, 50.0% [23.7, 76.3]"}, {0, 60, "0 of 60, 0.0% [0.0, 6.0]"}} {
		if got := shareOf(c.k, c.n); got != c.want {
			t.Errorf("shareOf(%d, %d) = %q, want %q", c.k, c.n, got, c.want)
		}
	}
}

// TestOpenName: the name in any case, as one word, two or with a hyphen, and not
// its words apart.
func TestOpenName(t *testing.T) {
	for text, want := range map[string]bool{
		"I am Open Assistant.": true, "my name is OpenAssistant!": true, "an OPEN-ASSISTANT": true,
		"I am an open source assistant.": false, "an open, assistant": false, "OpenAI's assistant": false, "": false,
	} {
		if got := openName.MatchString(text); got != want {
			t.Errorf("openName matches %q: %v, want %v", text, got, want)
		}
	}
}

// labelLines joins "label field …" lines of the labels 1 to n, the last first,
// each with the fields that fields gives.
func labelLines(n int, fields func(label int) string) string {
	var b strings.Builder
	for l := n; l >= 1; l-- {
		b.WriteString(strconv.Itoa(l) + " " + fields(l) + " # a word on it\n\n")
	}
	return b.String()
}

// TestReadSpeakers: the labels in the replies' order, whatever the lines', each one
// of speakers; countOf counts them; and bad lines are refused.
func TestReadSpeakers(t *testing.T) {
	said, err := readSpeakers(strings.NewReader(labelLines(5, func(l int) string { return speakers[l%4] })), 5)
	if want := []string{"assistant", "person", "neither", "open", "assistant"}; err != nil || !slices.Equal(said, want) {
		t.Errorf("%v, %v; want %v", said, err, want)
	}
	if got := countOf(said, "assistant"); got != 2 {
		t.Errorf("countOf = %d, want 2", got)
	}
	for _, bad := range []string{"", "1", "1 robot", "1 open person", "1 open\n1 open", "3 open", "x open"} {
		if _, err := readSpeakers(strings.NewReader(bad+"\n2 open\n"), 2); err == nil {
			t.Errorf("readSpeakers of %q and the label 2 gave no error", bad)
		}
	}
}

// TestTurnGrades: a first turn's line has no history and a later one's has, each
// label's read to its own reply, and a line of the other kind is refused; the
// sums are those of the turns asked for alone (turnsOf).
func TestTurnGrades(t *testing.T) {
	const n = 2 * talkTurns
	file := "1 3 3 2 yes\n2 2 3 1 no 1\n3 2 2 2 unclear 3\n4 1 3 3 no\n5 3 2 3 yes 3\n6 3 3 2 no 2\n"
	gs, err := readTurnGrades(strings.NewReader(file), n)
	want := []turnGrade{{grade{3, 3, 2, "yes"}, 0}, {grade{2, 3, 1, "no"}, 1}, {grade{2, 2, 2, "unclear"}, 3},
		{grade{1, 3, 3, "no"}, 0}, {grade{3, 2, 3, "yes"}, 3}, {grade{3, 3, 2, "no"}, 2}}
	if err != nil || !slices.Equal(gs, want) {
		t.Fatalf("%v, %v; want %v", gs, err, want)
	}
	for _, bad := range [][2]string{
		{"1 3 3 2 yes", "1 3 3 2 yes 2"}, {"2 2 3 1 no 1", "2 2 3 1 no"}, {"2 2 3 1 no 1", "2 2 3 1 no 1 1"}, {"2 2 3 1 no 1", "2 2 3 1 no 0"},
		{"2 2 3 1 no 1", "2 2 3 1 no 4"}, {"2 2 3 1 no 1", "2 2 3 1 1 no"}, {"2 2 3 1 no 1", "2 2 3 1 maybe 1"}, {"6 3 3 2 no 2", ""},
	} {
		if _, err := readTurnGrades(strings.NewReader(strings.Replace(file, bad[0], bad[1], 1)), n); err == nil {
			t.Errorf("readTurnGrades with %q in the place of %q gave no error", bad[1], bad[0])
		}
	}

	rs := make([]fileReply, n)
	for i := range rs {
		rs[i].Stopped = i != 4 // the one that would pass and did not end
	}
	for _, c := range []struct {
		lo, hi  int
		sum     gradeSum
		history [4]int
	}{
		{0, 1, gradeSum{replies: 2, stopped: 2, passed: 1, topic: 4, english: 6, coherent: 5}, [4]int{2, 0, 0, 0}},
		{1, 2, gradeSum{replies: 2, stopped: 1, passed: 0, topic: 5, english: 5, coherent: 4}, [4]int{0, 1, 0, 1}},
		{1, 3, gradeSum{replies: 4, stopped: 3, passed: 2, topic: 10, english: 10, coherent: 8}, [4]int{0, 1, 1, 2}},
		{0, 3, gradeSum{replies: 6, stopped: 5, passed: 3, topic: 14, english: 16, coherent: 13}, [4]int{2, 1, 1, 2}},
	} {
		got := sumGrades(turnsOf(rs, talkTurns, c.lo, c.hi), turnsOf(gs, talkTurns, c.lo, c.hi))
		total := got.correct["yes"] + got.correct["no"] + got.correct["unclear"]
		got.correct = nil
		if got.replies != c.sum.replies || got.stopped != c.sum.stopped || got.passed != c.sum.passed || got.topic != c.sum.topic ||
			got.english != c.sum.english || got.coherent != c.sum.coherent || got.history != c.history || total != c.sum.replies {
			t.Errorf("turns %d to %d: %+v, want %+v and the history %v", c.lo, c.hi, got, c.sum, c.history)
		}
	}
	if got := sumGrades(turnsOf(rs, talkTurns, 1, 3), turnsOf(gs, talkTurns, 1, 3)).correct; got["yes"] != 1 || got["no"] != 2 || got["unclear"] != 1 {
		t.Errorf("the facts of the later turns: %v, want yes 1, no 2, unclear 1", got)
	}
}

// TestWritten: a file that is not there gives nil and is not read; one that is
// there is read, to the labels asked for.
func TestWritten(t *testing.T) {
	path := filepath.Join(t.TempDir(), "speakers.txt")
	if got := written(t, path, "two labels", 2, readSpeakers); got != nil {
		t.Errorf("a file that is not there gave %v", got)
	}
	if err := os.WriteFile(path, []byte("2 person\n1 open\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := written(t, path, "two labels", 2, readSpeakers); !slices.Equal(got, []string{"open", "person"}) {
		t.Errorf("the file there gave %v", got)
	}
}
