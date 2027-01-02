package studio

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// timedQuestion is the question whose reply TestReplyTime waits for: 32 ids of
// GPT-2's, the most that done-when 3 of tasks/13-conversation.md speaks of.
const timedQuestion = "I have a small garden behind my house and would like to grow vegetables this year. Which ones are easy for a beginner, and when do I plant them?"

// timedRows is the rows that timedQuestion runs when the cache holds all that
// was said before it, or nothing was: its 32 ids, and the template's 4 around
// them (derivation 1 there).
const timedRows = 32 + 4

// A past is the conversation before the question that is timed: the ids of each
// exchange's question and of its reply, the oldest exchange first.
type past [][2]int

// pastWords are the words of a past's exchanges, each one id of GPT-2's: every
// exchange repeats its own, so that a prompt which drops the oldest shares with
// the one before it only the two ids that begin every prompt.
var pastWords = []string{" very", " old"}

// played is a chat.Generator that draws its own ids, whatever the prompt, and
// then no more.
type played []uint16

func (p played) Generate(*tensor.RNG, []uint16, *nn.Sampler) iter.Seq[uint16] {
	return slices.Values(p)
}

// timeOf asks timedQuestion, and returns the seconds from the request to the
// first text of its reply, as a client of srv, the server of s, sees them, and
// the Reply that the server tells of: its First is the model's part of them.
// The reply is stopped at its text of number texts. One that is not halted ended
// by itself before, and may have had no text, whose time is then 0.
func timeOf(t *testing.T, s *Session, srv *httptest.Server, seed uint64, texts int) (first float64, r Reply) {
	t.Helper()
	body := jsonOf(t, map[string]any{"text": timedQuestion, "seed": seed, "topp": 0.95})
	start := time.Now()
	res, err := srv.Client().Post(srv.URL+"/api/chat/say", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	sc, n := bufio.NewScanner(res.Body), 0
	for {
		name, data, err := nextEvent(sc)
		switch {
		case err == io.EOF: // read, so that the next turn has its connection
			return first, r
		case err != nil || name == "error":
			t.Fatalf("seed %d: the stream: %s %v", seed, data, err)
		case name == "text":
			if n++; n == 1 {
				first = time.Since(start).Seconds()
			}
			if n == texts {
				s.StopReply()
			}
		case name == "end":
			turn := Turn{Reply: &r}
			if err := json.Unmarshal([]byte(data), &turn); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// stage makes p the conversation of s, which has the final model, without
// drawing it. It leaves in the cache what p's turns would have: every id of the
// last one's prompt and reply, or nothing for a p of no exchanges.
func stage(t *testing.T, s *Session, p past) {
	t.Helper()
	err := s.do(fresh, func() (func(), error) {
		m, _ := s.current()
		k := m.talk
		k.said, k.replies = noTurns(m), nil
		var ran []uint16
		for i, x := range p {
			if err := k.said.Ask(strings.Repeat(pastWords[i], x[0])); err != nil {
				return nil, err
			}
			turns := k.said.Turns()
			asked := turns[len(turns)-1].IDs
			if len(asked) != x[0] {
				return nil, fmt.Errorf("%d times %q are %d ids", x[0], pastWords[i], len(asked))
			}
			ran, _ = k.said.Prompt()
			reply := slices.Repeat(asked[:1], x[1])
			for range k.said.Reply(played(reply), nil, nil) {
			}
			ran = append(ran, reply...)
			k.replies = append(k.replies, &Reply{})
		}
		if len(ran) == 0 {
			k.cache.Reset()
		} else {
			for range k.cache.Generate(tensor.NewRNG(0), ran, nil) {
				break // all of ran has run, and the id drawn has not
			}
		}
		s.update(k.publish)
		return nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// forget makes the cache of s hold nothing and make Hᵀ again, and returns the
// seconds that it took: a turn that recomputed all would wait for them too.
func forget(t *testing.T, s *Session) (head float64) {
	t.Helper()
	err := s.do(fresh, func() (func(), error) {
		m, _ := s.current()
		start := time.Now()
		m.talk.cache.Reset()
		head = time.Since(start).Seconds()
		return nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return head
}

// TestReplyTime is the experiment of done-when 3 and of derivation 7 of
// tasks/13-conversation.md: how long a client of the real server waits for the
// first text of the final model's reply to a question of 32 ids, and how fast
// the rest comes. The turns are the first after Load, those that add to a
// history of 256 ids, of 604, the longest within R, and of 732, the longest
// behind one exchange, and those that drop an exchange and run a prompt of 430
// ids, the average, or of 768, the longest. Each kind but the first is timed
// 20 times at once, 20 times after a second without work, as between a user's
// turns, when the cores' clock is down, and 5 times with nothing held, where a
// turn that recomputed all would wait for Hᵀ too.
//
// It fails for a turn that runs other rows than derivation 1 says, and logs the
// times, which are this machine's: alone on it, about 8 min.
func TestReplyTime(t *testing.T) {
	testutil.LongExperiment(t)
	dir := filepath.Join(testutil.CheckpointDir, "phase12")
	if _, err := os.Stat(filepath.Join(dir, "final"+ckptExt)); errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	s := NewSession(testutil.DataDir, dir)
	t.Cleanup(s.Close)
	srv := serve(t, s)
	const turns, again, texts = 20, 5, 16
	const pause = time.Second

	t.Logf("medians in ms; rest: the first text less the model's part of it; worst: the slowest first text")
	t.Logf("%-28s %-10s %5s %5s %6s %7s %5s %7s %6s", "turn", "when", "new", "held", "first", "model", "rest", "worst", "ids/s")
	// measure times n turns, each after set, whose seconds count as the turn's.
	// Every one runs want's rows, and the seeds are the first whose replies are
	// long enough.
	measure := func(name, when string, n int, want Reading, set func() (head float64)) {
		t.Helper()
		var first, model, rest, speed []float64
		for seed := uint64(1); len(first) < n; seed++ {
			head := set()
			wait, r := timeOf(t, s, srv, seed, texts)
			if r.Reading != want {
				t.Fatalf("%s, %s, seed %d: the turn read %+v, want %+v", name, when, seed, r.Reading, want)
			}
			if r.End != chat.Halted.String() {
				continue
			}
			first, model = append(first, 1000*(wait+head)), append(model, 1000*(r.First+head))
			rest, speed = append(rest, 1000*(wait-r.First)), append(speed, r.PerSec)
		}
		t.Logf("%-28s %-10s %5d %5d %6.1f %7.1f %5.2f %7.1f %6.1f", name, when, want.New, want.Held,
			median(first), median(model), median(rest), slices.Max(first), median(speed))
	}

	measure("the first after Load", "at once", turns, Reading{New: timedRows}, func() float64 {
		if err := s.Load("final"); err != nil {
			t.Fatal(err)
		}
		return 0
	})
	for _, k := range []struct {
		name string
		past past
		want Reading // with all held that can be
	}{
		{"the first", nil, Reading{New: timedRows}},
		{"adds to 256 ids", past{{18, 234}}, Reading{New: timedRows, Held: 256}},
		{"adds to 604 ids", past{{18, 582}}, Reading{New: timedRows, Held: 604}},
		{"adds to 732 ids", past{{18, 710}}, Reading{New: timedRows, Held: 732}},
		{"drops, a prompt of 430 ids", past{{18, 200}, {18, 372}}, Reading{New: 428, Held: 2, Dropped: 2}},
		{"drops, a prompt of 768 ids", past{{18, 200}, {18, 710}}, Reading{New: 766, Held: 2, Dropped: 2}},
	} {
		measure(k.name, "at once", turns, k.want, func() float64 {
			stage(t, s, k.past)
			return 0
		})
		measure(k.name, "a pause", turns, k.want, func() float64 {
			stage(t, s, k.past)
			time.Sleep(pause)
			return 0
		})
		none := Reading{New: k.want.New + k.want.Held, Dropped: k.want.Dropped}
		measure(k.name, "recomputed", again, none, func() float64 {
			stage(t, s, k.past)
			return forget(t, s)
		})
	}
}
