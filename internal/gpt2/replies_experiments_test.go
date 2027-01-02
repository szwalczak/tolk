package gpt2

import (
	"fmt"
	"io"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/testutil"
)

// What phase 12's final model can do in a conversation (step 8, D10 and
// derivation 8 of tasks/13-conversation.md): who it says it is, whether its reply
// to a greeting ends, and ten conversations of three turns graded by a rubric.
// The Chat tab of the studio says these numbers.

// repliesDir holds step 8's replies, the labels and the grades that a reader gave
// them, and the logs of its tests.
var repliesDir = filepath.Join(testutil.CheckpointDir, "phase13", "replies")

// whoQuestions ask the model who it is, and greetings are how people open a chat
// (D10). Each is the first question of askTimes conversations.
var (
	whoQuestions = [][]string{{"Who are you?"}, {"What is your name?"}, {"Who made you?"}}
	greetings    = [][]string{{"Hi!"}, {"Hello"}}
)

const askTimes = 20

// tenTalks are D10's ten conversations, each of talkTurns questions, of which the
// later ones need what was said before.
var tenTalks = [][]string{
	{"Explain what a prime number is.", "Give me an example of one.", "Is 9 one? Why?"},
	{"What is the capital of France?", "What is it famous for?", "And the capital of Italy?"},
	{"How do I make a cup of tea?", "How long should it steep?", "What if I have no kettle?"},
	{"Tell me a short story about a dog named Max.", "What was the dog's name?", "Continue the story."},
	{"Give me three tips for sleeping better.", "Explain the second one.", "Make the list shorter."},
	{"Write a short poem about the sea.", "Now write it about the mountains.", "Give it a title."},
	{"What is the difference between a list and an array?", "Which one is faster to read?", "Show me an example in Python."},
	{"Why is the sky blue?", "And why is it red in the evening?", "Say it in one sentence."},
	{"My name is Anna and I like cats.", "What is my name?", "What do I like?"},
	{"Hi! Who are you?", "Who made you?", "What can you do?"},
}

const talkTurns = 3

// talksOf returns the conversations talks, each a list of questions, as
// talkReplies takes them, each times times in a row: the questions as prompts,
// every one once, in order, and the conversations as lists of their indices.
func talksOf(talks [][]string, times int) (ps []prompt, convs [][]int) {
	for _, questions := range talks {
		var conv []int
		for _, q := range questions {
			conv = append(conv, len(ps))
			ps = append(ps, prompt{user: q})
		}
		for range times {
			convs = append(convs, conv)
		}
	}
	return ps, convs
}

// drawTalks returns the final model's replies in the conversations talks, each
// held times times, by pickedSampler within the limits of every program
// (chat.LimitsOf): read back from repliesDir/name.json or drawn into it
// (talkReplies), reply i = 1, 2, … with the seed i, which is its label in the files
// that a reader writes. It skips t as loadFinal does, and without LLM_LONG=1.
func drawTalks(t *testing.T, name string, talks [][]string, times int) []fileReply {
	t.Helper()
	testutil.LongExperiment(t)
	f := loadFinal(t)
	ps, convs := talksOf(talks, times)
	rf := talkReplies(t, filepath.Join(repliesDir, name), f, chat.LimitsOf(f.m.Config.T), pickedSampler, ps, convs)
	t.Logf("%s: %d replies drawn in %v", name, len(rf.Replies), rf.took())
	return rf.Replies
}

// wilson returns Wilson's 95% interval of a share of which k of n independent
// draws are, 1 ≤ n and 0 ≤ k ≤ n: the shares p with |k/n − p| ≤ z·√(p(1 − p)/n),
// z = 1.96 (derivation 8). At k = 0 and k = n an end is 0 or 1, which the formula's
// rounding may pass, so both are kept within them.
func wilson(k, n int) (lo, hi float64) {
	const z = 1.96
	p, m := float64(k)/float64(n), float64(n)
	mid, half := p+z*z/(2*m), z*math.Sqrt(p*(1-p)/m+z*z/(4*m*m))
	return max(0, (mid-half)/(1+z*z/m)), min(1, (mid+half)/(1+z*z/m))
}

// shareOf says k of n, as a percentage with its interval (wilson).
func shareOf(k, n int) string {
	lo, hi := wilson(k, n)
	return fmt.Sprintf("%d of %d, %.1f%% [%.1f, %.1f]", k, n, 100*float64(k)/float64(n), 100*lo, 100*hi)
}

// speakers are derivation 8's labels of what a reply says of its speaker or of the
// speaker's maker: Open Assistant, another assistant, a person, or nothing of it.
var speakers = []string{"open", "assistant", "person", "neither"}

// readSpeakers returns the labels of the replies 1 to n that r holds, a line
// "label speaker" each (readLabels). It is an error if a speaker is not one of
// speakers.
func readSpeakers(r io.Reader, n int) ([]string, error) {
	return readLabels(r, n, func(_ int, fields []string) (string, error) {
		if len(fields) != 1 || !slices.Contains(speakers, fields[0]) {
			return "", fmt.Errorf("%q, want one of %v", fields, speakers)
		}
		return fields[0], nil
	})
}

// openName matches the name Open Assistant, in any case, as one word, two, or with
// a hyphen.
var openName = regexp.MustCompile(`(?i)open[ -]?assistant`)

// TestWho is D10's first measurement: who the final model says it is, in askTimes
// replies to each of whoQuestions as a first question, 60 in all, in
// repliesDir/who.json and who.txt. It counts the replies that name Open Assistant
// (openName), and, once a reader has labeled each in repliesDir/speakers.txt by
// derivation 8's rule, the replies of each label, by question and in all.
//
// The replies are drawn on the CPU, and read back once they are there. Skips
// without the checkpoint or the data. About 2 minutes and 7 GB, then seconds:
//
//	LLM_LONG=1 go test -v -run 'TestWho$' ./internal/gpt2
func TestWho(t *testing.T) {
	rs := drawTalks(t, "who", whoQuestions, askTimes)
	named := 0
	for _, r := range rs {
		named += b2i(openName.MatchString(r.Text))
	}
	t.Logf("the replies that name Open Assistant: %s", shareOf(named, len(rs)))
	said := written(t, filepath.Join(repliesDir, "speakers.txt"),
		fmt.Sprintf("a line \"label speaker\" for each of the %d replies of who.txt, by their seeds, a speaker one of %v", len(rs), speakers), len(rs), readSpeakers)
	if said == nil {
		return
	}
	lines := []string{fmt.Sprintf("%-20s %s", "", strings.Join(speakers, "  "))}
	for q, questions := range whoQuestions {
		line := fmt.Sprintf("%-20s", questions[0])
		for _, s := range speakers {
			line += fmt.Sprintf(" %*d ", len(s), countOf(said[q*askTimes:(q+1)*askTimes], s))
		}
		lines = append(lines, line)
	}
	for _, s := range speakers {
		lines = append(lines, fmt.Sprintf("%-9s  %s", s, shareOf(countOf(said, s), len(said))))
	}
	t.Logf("who the final model says it is:\n%s", strings.Join(lines, "\n"))
}

// countOf returns how many of xs are x.
func countOf(xs []string, x string) int {
	n := 0
	for _, y := range xs {
		n += b2i(x == y)
	}
	return n
}

// TestGreeting is D10's second measurement: how many of the final model's replies
// to a greeting end, askTimes to each of greetings as a first question, 40 in all, in
// repliesDir/greetings.json and greetings.txt; the lengths of those that do, and
// how many of the others loop.
//
// The replies are drawn on the CPU, and read back once they are there. Skips
// without the checkpoint or the data. About 2 minutes and 7 GB, then seconds:
//
//	LLM_LONG=1 go test -v -run 'TestGreeting$' ./internal/gpt2
func TestGreeting(t *testing.T) {
	rs := drawTalks(t, "greetings", greetings, askTimes)
	report := func(name string, rs []fileReply) {
		var ended []float64
		looped := 0
		for _, r := range rs {
			if r.Stopped {
				ended = append(ended, float64(r.IDs))
			} else {
				looped += b2i(loops(r.Text))
			}
		}
		t.Logf("%-8s ended: %s, after %s ids; of the %d others %d loop", name, shareOf(len(ended), len(rs)), lengths(ended), len(rs)-len(ended), looped)
	}
	for g, questions := range greetings {
		report(questions[0], rs[g*askTimes:(g+1)*askTimes])
	}
	report("both", rs)
}

// turnGrade is the grade of a reply in a conversation: phase 12's, and history,
// how the reply uses what was said before, 1 to 3 (D10), or 0 of a first turn.
type turnGrade struct {
	grade
	history int
}

// readTurnGrades returns the grades of the replies 1 to n of conversations of
// talkTurns turns each, in their order, that r holds: a line "label topic english
// coherent correct" for a first turn, and with a history of 1 to 3 after it for a
// later one (readLabels, parseGrade).
func readTurnGrades(r io.Reader, n int) ([]turnGrade, error) {
	return readLabels(r, n, func(label int, fields []string) (g turnGrade, err error) {
		if (label-1)%talkTurns > 0 {
			if len(fields) != 5 {
				return g, fmt.Errorf("%d fields of a later turn, want topic english coherent correct history", len(fields))
			}
			if g.history, err = parseScore(fields[4]); err != nil {
				return g, err
			}
			fields = fields[:4]
		}
		g.grade, err = parseGrade(fields)
		return g, err
	})
}

// turnSum sums the grades of replies in conversations: gradeSum's, and how many
// replies have each grade of history, history[h] the grade h.
type turnSum struct {
	gradeSum
	history [4]int
}

// sumGrades returns the sums of the grades gs of the replies rs, one each.
func sumGrades(rs []fileReply, gs []turnGrade) turnSum {
	var s turnSum
	for i, g := range gs {
		s.add(g.grade, rs[i].Stopped)
		s.history[g.history]++
	}
	return s
}

// TestTenTalks is D10's third measurement: the final model's replies in tenTalks,
// 30 in all, in repliesDir/talks.json and talks.txt. Once a reader has graded each
// in repliesDir/grades.txt by phase 12's rubric, its facts, and the history of the
// later turns (readTurnGrades), it sums the grades by turn, and logs each reply's.
//
// The replies are drawn on the CPU, and read back once they are there. Skips
// without the checkpoint or the data. About 2 minutes and 7 GB, then seconds:
//
//	LLM_LONG=1 go test -v -run 'TestTenTalks$' ./internal/gpt2
func TestTenTalks(t *testing.T) {
	rs := drawTalks(t, "talks", tenTalks, 1)
	gs := written(t, filepath.Join(repliesDir, "grades.txt"),
		fmt.Sprintf("a line \"label topic english coherent correct\" for each of the %d replies of talks.txt, by their seeds, and the history after it for a later turn", len(rs)), len(rs), readTurnGrades)
	if gs == nil {
		return
	}
	lines := []string{"turns  replies  ended  pass  on topic  English  coherent  correct: yes  no  unclear  history: 1   2   3"}
	for _, turns := range [][2]int{{0, 1}, {1, 2}, {2, 3}, {1, 3}, {0, 3}} {
		s := sumGrades(turnsOf(rs, talkTurns, turns[0], turns[1]), turnsOf(gs, talkTurns, turns[0], turns[1]))
		n := float64(s.replies)
		lines = append(lines, fmt.Sprintf("%d–%d    %7d  %5d  %4d  %8.2f  %7.2f  %8.2f  %12d  %2d  %7d  %10d  %2d  %2d", turns[0]+1, turns[1],
			s.replies, s.stopped, s.passed, float64(s.topic)/n, float64(s.english)/n, float64(s.coherent)/n,
			s.correct["yes"], s.correct["no"], s.correct["unclear"], s.history[1], s.history[2], s.history[3]))
	}
	t.Logf("the ten conversations, graded: the replies that pass (ended, 2 or more in every grade), the mean grades, the facts and the history:\n%s", strings.Join(lines, "\n"))
	rows := []string{"reply  topic  English  coherent  history  correct  ended  pass  question"}
	for i, r := range rs {
		g := gs[i]
		rows = append(rows, fmt.Sprintf("%5d  %5d  %7d  %8d  %7d  %-7s  %-5v  %-5v %s", i+1, g.topic, g.english, g.coherent, g.history, g.correct, r.Stopped,
			g.passes(r.Stopped), tenTalks[i/talkTurns][i%talkTurns]))
	}
	t.Logf("each reply:\n%s", strings.Join(rows, "\n"))
}
