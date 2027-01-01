package studio

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// abText is 4,000 lines "ąb", 12,000 characters; V = 3 ("\n" = 0, b = 1,
// ą = 2). Its 12 chunks of 1,000 put one in val, one in test and ten in
// train, as the tests of recipe and cmd/mlp have it.
var abText = strings.Repeat("ąb\n", 4000)

// small is phase 4's recipe at a size that trains in a moment: 30 steps of 8
// positions, a point every 10.
func small() recipe.Recipe {
	r := recipe.Phase4()
	r.Context, r.Emb, r.Hidden, r.Batch, r.Steps, r.Every = 2, 2, 4, 8, 30, 10
	return r
}

// long is small for a million steps, with a cosine and the points at steps
// 0 and 1,000,000 only: a run that lasts until a test stops it, about 2 s
// at the least.
func long() recipe.Recipe {
	r := small()
	r.Steps, r.Every, r.Sched, r.Drop = 1_000_000, 1_000_000, "cosine", 0
	return r
}

// smallGPT is phase 7's recipe, with its dropout, on the characters of abText, at
// a size that trains in a moment: 30 steps of 4 windows of 8, a point every 10.
func smallGPT() recipe.Recipe {
	r := recipe.Phase7()
	r.Vocab, r.Context, r.Emb, r.Heads, r.Layers = 0, 8, 8, 2, 1
	r.Batch, r.Steps, r.Warmup, r.Every = 4, 30, 2, 10
	return r
}

// tokensV is the V of the tokenizer of the tests on tokens: the 256 bytes and 2
// merges, the second of which makes "ąb" one token.
const tokensV = 258

// smallTokens is smallGPT on the tokens of tokentest.Files at tokensV.
func smallTokens() recipe.Recipe {
	r := smallGPT()
	r.Vocab = tokensV
	return r
}

// longGPT is smallGPT as long is small.
func longGPT() recipe.Recipe {
	r := smallGPT()
	r.Steps, r.Every = 1_000_000, 1_000_000
	return r
}

// timeout is how long a test waits for a session before it fails: long
// enough for the slowest run of these tests under -race.
const timeout = 2 * time.Minute

// newSession returns a session on the corpora in dir, with a directory of
// checkpoints of its own, closed when t ends.
func newSession(t *testing.T, dir string) *Session {
	t.Helper()
	s := NewSession(dir, t.TempDir())
	t.Cleanup(s.Close)
	return s
}

// built returns a session on abText, and on its tokens if r reads them, with a
// model built from r, and the data directory.
func built(t *testing.T, r recipe.Recipe) (*Session, string) {
	t.Helper()
	dir := testutil.CorpusDir(t, abText)
	if r.Vocab > 0 {
		tokentest.Files(t, dir, abText, r.Vocab)
	}
	s := newSession(t, dir)
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	return s, dir
}

// training returns a session whose model of r has started training.
func training(t *testing.T, r recipe.Recipe) (*Session, string) {
	t.Helper()
	s, dir := built(t, r)
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	return s, dir
}

// wait returns the status of s once it is in the state want, and fails t if
// that takes longer than timeout.
func wait(t *testing.T, s *Session, want State) Status {
	t.Helper()
	changed, cancel := s.Subscribe()
	defer cancel()
	deadline := time.After(timeout)
	for {
		if st := s.Status(); st.State == want {
			return st
		}
		select {
		case <-changed:
		case <-deadline:
			t.Fatalf("still %s after %v, want %s", s.Status().State, timeout, want)
		}
	}
}

// hold has the owner of s run a command that waits, and returns once it
// runs. While Training, the owner takes it in a tick, so that the run waits
// between two steps and its state stays as it is, but for Stop. release ends
// the wait, and is also called when t ends, before Close.
func hold(t *testing.T, s *Session) (release func()) {
	t.Helper()
	held, free := make(chan struct{}), make(chan struct{})
	go func() {
		s.cmds <- command{answer: make(chan error, 1), f: func() (func(), error) {
			close(held)
			<-free
			return nil, nil
		}}
	}()
	<-held
	var once sync.Once
	release = func() { once.Do(func() { close(free) }) }
	t.Cleanup(release)
	return release
}

// closing calls Close, which waits for the owner, in a goroutine of its own, and
// returns once the session is closed to every action. ended is closed when Close
// has returned.
func closing(s *Session) (ended <-chan struct{}) {
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.Close()
	}()
	for s.allowed(compare) == nil { // in every state, until the session is closed
		time.Sleep(time.Millisecond)
	}
	return done
}

// TestStatusBits: what 1 nat is in bits per byte, on a text whose val chunks
// hold one byte per character, its train chunks 1.9 and its test chunks 1.5. So
// val's is 1/ln 2, train's about 10/19 of that, on the sample that the log's
// train loss scores, and neither is the ratio of the whole text or of test. A
// GPT's sample is its TrainSample, runs that end where its windows do.
func TestStatusBits(t *testing.T) {
	for _, r := range []recipe.Recipe{small(), smallGPT()} {
		t.Run(r.Model, func(t *testing.T) { checkStatusBits(t, r) })
	}
}

// checkStatusBits is TestStatusBits of the recipe r.
func checkStatusBits(t *testing.T, r recipe.Recipe) {
	_, val, test := dataset.Parts(12, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	var text strings.Builder
	for k := range 12 {
		line := "ąąąąąąąąą\n"
		switch {
		case slices.Contains(val, k):
			line = "bbbbbbbbb\n"
		case slices.Contains(test, k):
			line = "ąąąąąbbbb\n"
		}
		text.WriteString(strings.Repeat(line, 100))
	}
	dir := testutil.CorpusDir(t, text.String())
	s := newSession(t, dir)
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	st := s.Status()
	if want := 1 / math.Ln2; !(math.Abs(st.ValBits-want) <= 1e-12) {
		t.Errorf("ValBits = %v, want %v", st.ValBits, want)
	}
	if want := 10.0 / 19 / math.Ln2; !(math.Abs(st.TrainBits-want) <= 0.02) {
		t.Errorf("TrainBits = %v, want about %v", st.TrainBits, want)
	}
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	if want := c.BitsPerNat(x.TC.Sample(x.Train, c.Split.Val.List())); st.TrainBits != want {
		t.Errorf("TrainBits = %v, the report's %v", st.TrainBits, want)
	}
}

// consistent returns an error unless st is a status that its state allows:
// a recipe exactly when not Empty, no step and no point before training, the
// steps done within the recipe's and the last point at most at them, a note
// exactly when Done or Replying, with the last point at the steps done, a time
// left only while Training, and finite, and a share of evaluation in [0, 1]; a
// list of runs numbered from 1 in order, of which a Done model is the last, with
// its command, note and steps (D15); Resumable only for a Done model that has
// steps left and has not diverged; and a conversation only with a model Done or
// Replying, a change of it only where there is one, and a reply only to a
// question, which is a change.
func consistent(st Status) error {
	ended := st.State == Done || st.State == Replying // Done while it draws a reply
	numbered := st.Runs != nil
	for i, r := range st.Runs {
		numbered = numbered && r.N == i+1
	}
	n := len(st.Runs)
	for _, c := range []struct {
		ok   bool
		want string
	}{
		{(st.Recipe == nil) == (st.State == Empty), "a recipe exactly when not empty"},
		{st.Built >= 0 && (st.Built == 0) == (st.State == Empty), "a model's number exactly when not empty"},
		{st.State != Empty && st.State != Ready || st.Step == 0 && st.Last == nil && st.Elapsed == 0, "nothing of a run before it"},
		{st.Step >= 0 && st.Step <= st.Steps || st.State == Empty, "steps done within the recipe's"},
		{st.Last == nil || st.Last.Step <= st.Step, "the last point at most at the steps done"},
		{(st.Note != "") == ended, "a note exactly when done"},
		{!ended || st.Last != nil && st.Last.Step == st.Step, "a done run's last point at its steps"},
		{math.IsNaN(st.Left) || st.State == Training && st.Left >= 0 && !math.IsInf(st.Left, 1), "a finite time left only while training"},
		{st.Evaluating >= 0 && st.Evaluating <= 1, "a share of evaluation in [0, 1]"},
		{numbered, "a list of runs numbered from 1 in order"},
		{!ended || n > 0 && st.Runs[n-1].Command == st.Command && st.Runs[n-1].Note == st.Note &&
			st.Runs[n-1].Steps == st.Step, "a done model the last of the runs"},
		{!st.Resumable || st.State == Done && st.Step < st.Steps && !st.Last.Diverged(), "resumable only when done with steps left"},
		{!st.Chat || ended && !st.Resumable, "a conversation only with a model that has ended its run, and that does not resume"},
		{st.Said >= 0 && (st.Said == 0 || st.Chat), "changes of a conversation only where there is one"},
		{st.State != Replying || st.Said > 0, "a reply only to a question"},
	} {
		if !c.ok {
			return fmt.Errorf("status %+v (last %+v): want %s", st, st.Last, c.want)
		}
	}
	return nil
}

// TestStates is the state machine of D3 and D7: every action in every state,
// with the state it leaves and whether it is refused (its error wraps
// ErrState). The model of the states Training and Stopping is held between
// two steps (hold), so that they stay as they are: an action that is refused
// there answers without waiting for the owner, and a Sample or a Score that
// is allowed waits for it. A Sample or a Score while Stopping is served once
// the run has ended, and so leaves the session Done. Done comes twice: after a
// run that did all its steps, which cannot be resumed, and after a run stopped,
// which can (step 12 of tasks/08-tinystories.md). Load takes a checkpoint of a
// run stopped after 10 of its 30 steps. GPT-2's score is allowed in every
// state, and changes none (step 10 of tasks/10-gpt2.md).
func TestStates(t *testing.T) {
	type cell struct {
		after   State
		refused bool
	}
	ok := func(st State) cell { return cell{st, false} }
	no := func(st State) cell { return cell{st, true} }
	actions := []struct {
		name  string
		owner bool // run by the owner when allowed
		do    func(s *Session) error
	}{
		{"Build", true, func(s *Session) error { return s.Build(small()) }},
		{"Train", true, func(s *Session) error { return s.Train(CPU) }},
		{"Stop", false, func(s *Session) error { s.Stop(); return nil }},
		{"Sample", true, func(s *Session) error { _, _, err := drawText(s, Ours, "ąb", 5, 1, nil); return err }},
		{"Score", true, func(s *Session) error { _, err := s.Score(Ours, "ąb"); return err }},
		{"Chart", false, func(s *Session) error { return s.Chart(io.Discard, "loss") }},
		{"WriteCSV", false, func(s *Session) error { return s.WriteCSV(io.Discard) }},
		{"Save", true, func(s *Session) error { return s.Save("saved") }},
		{"Load", true, func(s *Session) error { return s.Load("c") }},
		{"Resume", true, func(s *Session) error { return s.Resume(CPU) }},
		{"GPT-2", true, func(s *Session) error { _, err := s.Score(GPT2, "ąb"); return err }},
	}
	stopping := func(t *testing.T, s *Session) func() {
		if err := s.Build(long()); err != nil {
			t.Fatal(err)
		}
		if err := s.Train(CPU); err != nil {
			t.Fatal(err)
		}
		release := hold(t, s)
		s.Stop()
		return release
	}
	tests := []struct {
		name  string
		state State
		setup func(t *testing.T, s *Session) (release func()) // nil: the session is not held
		want  []cell                                          // per action
	}{
		{"empty", Empty, func(*testing.T, *Session) func() { return nil },
			[]cell{ok(Ready), no(Empty), ok(Empty), no(Empty), no(Empty), no(Empty), no(Empty), no(Empty), ok(Done), no(Empty),
				ok(Empty)}},
		{"ready", Ready, func(t *testing.T, s *Session) func() {
			if err := s.Build(long()); err != nil {
				t.Fatal(err)
			}
			return nil
		}, []cell{ok(Ready), ok(Training), ok(Ready), ok(Ready), ok(Ready), ok(Ready), ok(Ready), no(Ready), ok(Done), no(Ready),
			ok(Ready)}},
		{"training", Training, func(t *testing.T, s *Session) func() {
			if err := s.Build(long()); err != nil {
				t.Fatal(err)
			}
			if err := s.Train(CPU); err != nil {
				t.Fatal(err)
			}
			return hold(t, s)
		}, []cell{no(Training), no(Training), ok(Stopping), ok(Training), ok(Training), ok(Training), ok(Training),
			no(Training), no(Training), no(Training), ok(Training)}},
		{"stopping", Stopping, stopping,
			[]cell{no(Stopping), no(Stopping), ok(Stopping), ok(Done), ok(Done), ok(Stopping), ok(Stopping),
				no(Stopping), no(Stopping), no(Stopping), ok(Done)}},
		{"done", Done, func(t *testing.T, s *Session) func() {
			if err := s.Build(small()); err != nil {
				t.Fatal(err)
			}
			if err := s.Train(CPU); err != nil {
				t.Fatal(err)
			}
			wait(t, s, Done)
			return nil
		}, []cell{ok(Ready), no(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Done), no(Done), ok(Done)}},
		{"stopped", Done, func(t *testing.T, s *Session) func() {
			stopping(t, s)()
			wait(t, s, Done)
			return nil
		}, []cell{ok(Ready), no(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Done), ok(Training),
			ok(Done)}},
	}
	for _, tt := range tests {
		for i, a := range actions {
			want := tt.want[i]
			t.Run(fmt.Sprintf("%s/%s", tt.name, a.name), func(t *testing.T) {
				dir := testutil.CorpusDir(t, abText)
				withGPT2(t, dir)
				s := newSession(t, dir)
				checkpointAt(t, dir, s.ckptDir, "c", small(), 10)
				release := tt.setup(t, s)
				if got := s.Status().State; got != tt.state {
					t.Fatalf("set up %s, want %s", got, tt.state)
				}
				answer := make(chan error, 1)
				go func() { answer <- a.do(s) }()
				if release != nil && a.owner && !want.refused {
					release() // the owner serves the action once free
				}
				var err error
				select {
				case err = <-answer:
				case <-time.After(timeout):
					t.Fatalf("no answer after %v", timeout)
				}
				if refused := errors.Is(err, ErrState); refused != want.refused || err != nil && !refused {
					t.Errorf("error %v, want refused: %v", err, want.refused)
				}
				if want.refused && !strings.Contains(err.Error(), string(tt.state)) {
					t.Errorf("error %q does not name the state %s", err, tt.state)
				}
				if got := s.Status().State; got != want.after {
					t.Errorf("leaves %s, want %s", got, want.after)
				}
			})
		}
	}
}

// TestCheckedAgain is the owner's check of D7: an action that the state
// allows when it is asked for, but no longer when the owner takes it, is
// refused then. Of two Trains of one model that wait while the owner is
// held, one starts the run, and the owner takes the other in a tick of that
// run and refuses it.
func TestCheckedAgain(t *testing.T) {
	s, _ := built(t, long())
	release := hold(t, s)
	answers := make(chan error, 2)
	for range 2 {
		go func() { answers <- s.Train(CPU) }()
	}
	time.Sleep(10 * time.Millisecond) // for both to wait for the owner, which is held
	release()
	var started, refused int
	for range 2 {
		switch err := <-answers; {
		case err == nil:
			started++
		case errors.Is(err, ErrState) && strings.Contains(err.Error(), "train while training"):
			refused++
		default:
			t.Errorf("Train = %v", err)
		}
	}
	if started != 1 || refused != 1 {
		t.Errorf("%d runs started and %d refused, want 1 and 1", started, refused)
	}
}

// TestSessionIsTrain is the second link of done-when 2, and done-when 3: a
// run of the session has the log of recipe.New and Train, to the byte as
// CSV, for phase 4's main model, phase 5's recipe and a small GPT with dropout
// on characters and on tokens at short lengths, although a subscriber draws a
// sample and scores a text after every change it is told of, with the model and
// with GPT-2 (step 10 of tasks/10-gpt2.md), which it loads between two steps. At
// least one sample is drawn between two steps. The status at the end has the
// run's steps, its last point and its note.
func TestSessionIsTrain(t *testing.T) {
	phase5 := recipe.Phase5()
	phase5.Warmup = 20 // of the 60 steps below, as the 500 of phase 5's 50,000
	for _, tt := range []struct {
		name   string
		r      recipe.Recipe
		pieces int // of "ąb\nąb"
	}{{"phase 4", recipe.Phase4(), 5}, {"phase 5", phase5, 5}, {"a GPT", smallGPT(), 5}, {"a GPT on tokens", smallTokens(), 3}} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.r
			r.Steps, r.Every = 60, 20 // short enough for -race
			s, dir := built(t, r)
			withGPT2(t, dir)
			changed, cancel := s.Subscribe()
			defer cancel()
			sampled := make(chan []int)
			go func() {
				var steps []int // of the samples drawn while training
				for range changed {
					st := s.Status()
					if st.State == Done {
						break
					}
					if st.State != Training {
						continue
					}
					text, step, err := drawText(s, Ours, "ąb", 20, 3, nil)
					if err != nil || r.Vocab == 0 && len([]rune(text)) != 20 {
						t.Errorf("Sample = %q, %v; want 20 characters", text, err)
					}
					if sc, err := s.Score(Ours, "ąb\nąb"); err != nil || len(sc.Losses) != tt.pieces {
						t.Errorf("Score = %+v, %v; want %d losses", sc, err, tt.pieces)
					}
					if _, at, err := drawText(s, GPT2, "ąb", 5, 3, nil); err != nil || at != 0 {
						t.Errorf("Sample(GPT2) at step %d, %v; want step 0", at, err)
					}
					if sc, err := s.Score(GPT2, "ąb\nąb"); err != nil || len(sc.Losses) != 5 || sc.Step != 0 {
						t.Errorf("Score(GPT2) = %+v, %v; want 5 losses at step 0", sc, err)
					}
					steps = append(steps, step)
				}
				sampled <- steps
			}()
			if err := s.Train(CPU); err != nil {
				t.Fatal(err)
			}
			var steps []int
			select {
			case steps = <-sampled:
			case <-time.After(timeout):
				t.Fatalf("not done after %v", timeout)
			}

			c, err := recipe.Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			x := recipe.New(r, c)
			var got, want bytes.Buffer
			if err := s.WriteCSV(&got); err != nil {
				t.Fatal(err)
			}
			if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got.Bytes(), want.Bytes()) {
				t.Errorf("the session logged\n%s\nwant recipe.New and Train's\n%s", got.Bytes(), want.Bytes())
			}
			if !slices.ContainsFunc(steps, func(k int) bool { return k > 0 && k < r.Steps }) {
				t.Errorf("samples drawn at steps %v, want one between two steps", steps)
			}
			if st := s.Status(); st.Step != r.Steps || st.Last == nil || st.Last.Step != r.Steps || st.Note != "done: 60 steps" {
				t.Errorf("status %+v, last %+v; want the end of a run of 60 steps", st, st.Last)
			}
		})
	}
}

// TestSessionEval (D11 and D13 of tasks/08-tinystories.md): a GPT in two
// micro-batches whose log scores samples is built with the bits per byte of its
// val column, and its run has the log of recipe.New and Train on that column,
// to the byte as CSV. The text is 30 chunks of 1,000 characters, each with as
// many two-byte characters as its number modulo 9, so that its 3 val chunks
// differ in bytes, and eval = 500 takes one of them.
func TestSessionEval(t *testing.T) {
	var text strings.Builder
	for c := range 30 {
		text.WriteString(strings.Repeat(strings.Repeat("ą", c%9)+strings.Repeat("b", 9-c%9)+"\n", 100))
	}
	dir := testutil.CorpusDir(t, text.String())
	r := smallGPT()
	r.Accum, r.Eval, r.Steps, r.Every = 2, 500, 20, 10
	s := newSession(t, dir)
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	all := c.BitsPerNat(c.Split.Val.List())
	if st := s.Status(); st.ValBits != c.BitsPerNat(x.Val) || st.ValBits == all {
		t.Errorf("ValBits = %v, want the val column's %v, not all of val's %v", st.ValBits, c.BitsPerNat(x.Val), all)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	var got, want bytes.Buffer
	if err := s.WriteCSV(&got); err != nil {
		t.Fatal(err)
	}
	if err := trainer.WriteCSV(&want, trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, x.TC)); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got.Bytes(), want.Bytes()) {
		t.Errorf("the session logged\n%s\nwant recipe.New and Train's on the val column\n%s", got.Bytes(), want.Bytes())
	}
}

// TestStop: a run stopped between two steps, of an MLP and in the middle of a
// GPT's, is Stopping, which Stop notifies, and ends Done after the steps it has
// done, with its last point there and the note of design note 3, which gives the
// rate it would have trained at next and the schedule's last.
func TestStop(t *testing.T) {
	for _, r := range []recipe.Recipe{long(), longGPT()} {
		t.Run(r.Model, func(t *testing.T) {
			s, dir := training(t, r)
			release := hold(t, s)
			at := s.Status().Step
			changed, cancel := s.Subscribe()
			defer cancel()
			s.Stop()
			if got := s.Status().State; got != Stopping || len(changed) != 1 {
				t.Errorf("after Stop: %s, %d notifications; want stopping, 1", got, len(changed))
			}
			release()
			st := wait(t, s, Done)
			c, err := recipe.Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			lr := recipe.New(r, c).TC.LR
			want := fmt.Sprintf("stopped at step %d of 1000000; the rate is still %.3g, not the schedule's end, %.3g", at, lr(at), lr(r.Steps-1))
			if st.Step != at || st.Last == nil || st.Last.Step != at || st.Note != want {
				t.Errorf("status %+v, last %+v; want the point of step %d and the note %q", st, st.Last, at, want)
			}
			if err := consistent(st); err != nil {
				t.Error(err)
			}
		})
	}
}

// TestDiverged: a run that diverges ends Done with a note that says so, and
// its model refuses Sample with an error wrapping ErrState that says so too,
// and not only the one drawSample gives for logits that are not finite,
// which the status shows; Save and Resume too, and the status says that it
// cannot be resumed, although it has steps left. It still scores a text, and
// its charts and its log are still there.
func TestDiverged(t *testing.T) {
	r := small()
	r.Act, r.LR = "gelu", 1000 // diverges at step 5
	s, _ := training(t, r)
	st := wait(t, s, Done)
	if st.Last == nil || !st.Last.Stopped() || !strings.HasPrefix(st.Note, fmt.Sprintf("diverged at step %d:", st.Step)) {
		t.Fatalf("status %+v, last %+v; want a run stopped by a loss that is not finite", st, st.Last)
	}
	_, _, err := drawText(s, Ours, "ąb", 5, 1, nil)
	if want := fmt.Sprintf("diverged at step %d", st.Step); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), want) ||
		s.Status().Err != err.Error() {
		t.Errorf("Sample = %v, status error %q; want ErrState with %q in both", err, s.Status().Err, want)
	}
	for _, a := range []struct {
		name string
		do   func() error
	}{{"save", func() error { return s.Save("x") }}, {"resume", func() error { return s.Resume(CPU) }}} {
		want := fmt.Sprintf("%s a model that diverged at step %d", a.name, st.Step)
		if err := a.do(); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), want) {
			t.Errorf("%s = %v, want ErrState with %q", a.name, err, want)
		}
	}
	if st.Resumable || st.Step == st.Steps {
		t.Errorf("Resumable = %v at step %d of %d, want false with steps left", st.Resumable, st.Step, st.Steps)
	}
	if names, err := s.Checkpoints(); err != nil || len(names) != 0 {
		t.Errorf("Checkpoints = %q, %v; want none saved", names, err)
	}
	if sc, err := s.Score(Ours, "ąb"); err != nil || len(sc.Losses) != 2 {
		t.Errorf("Score = %+v, %v; want 2 losses", sc, err)
	}
	for _, name := range []string{"loss", "norm", "rate"} {
		if err := s.Chart(io.Discard, name); err != nil {
			t.Errorf("Chart(%s) = %v", name, err)
		}
	}
	if err := s.WriteCSV(io.Discard); err != nil {
		t.Errorf("WriteCSV = %v", err)
	}
}

// TestSampleNotFinite: a model whose logits are not finite, which an update
// can leave between two ticks before any loss shows it, refuses Sample with
// an error wrapping ErrState instead of the panic of the model's Sample, and
// scores NaN for every character of a text and for their mean; the owner goes on
// serving: the next model built samples.
func TestSampleNotFinite(t *testing.T) {
	for _, r := range []recipe.Recipe{small(), smallGPT()} {
		t.Run(r.Model, func(t *testing.T) {
			s, _ := built(t, r)
			s.mu.Lock()
			m := s.m.run.Model // the owner is idle while Ready
			s.mu.Unlock()
			for _, p := range m.Params() {
				for i := range p.W.Data {
					p.W.Data[i] = float32(math.NaN())
				}
			}
			if _, _, err := drawText(s, Ours, "ąb", 7, 1, nil); !errors.Is(err, ErrState) {
				t.Errorf("NaN parameters: Sample = %v, want ErrState", err)
			}
			if sc, err := s.Score(Ours, "ąb\n"); err != nil || len(sc.Losses) != 3 || slices.ContainsFunc(sc.Losses, func(l float64) bool { return !math.IsNaN(l) }) ||
				!math.IsNaN(sc.Mean) {
				t.Errorf("NaN parameters: Score = %+v, %v; want 3 losses of NaN, and a mean of NaN", sc, err)
			}
			if err := s.Build(r); err != nil {
				t.Fatal(err)
			}
			if text, _, err := drawText(s, Ours, "ąb", 7, 1, nil); err != nil || len([]rune(text)) != 7 {
				t.Errorf("then a model built afresh: Sample = %q, %v; want 7 characters", text, err)
			}
		})
	}
}

// TestNote: why a run ended, from its last point (design note 3): done after
// its steps; stopped before them, at step 0 and one step short too, with the rate it would have
// had next and its schedule's last; diverged, by its minibatch loss or by its
// val loss, which comes before a stop.
func TestNote(t *testing.T) {
	lr := func(s int) float32 { return 1 / float32(s+1) } // 1/41 = 0.0244 and 1/100 = 0.01
	nan, inf := math.NaN(), math.Inf(1)
	for _, tt := range []struct {
		last trainer.Point
		want string
	}{
		{trainer.Point{Step: 100, Batch: 1, Val: 2}, "done: 100 steps"},
		{trainer.Point{Step: 40, Batch: 1, Val: 2}, "stopped at step 40 of 100; the rate is still 0.0244, not the schedule's end, 0.01"},
		{trainer.Point{Step: 99, Batch: 1, Val: 2}, "stopped at step 99 of 100; the rate is still 0.01, not the schedule's end, 0.01"},
		{trainer.Point{Step: 0, Batch: nan, Val: 2}, "stopped at step 0 of 100; the rate is still 1, not the schedule's end, 0.01"},
		{trainer.Point{Step: 7, Batch: inf, Val: 2}, "diverged at step 7: the minibatch loss is not finite"},
		{trainer.Point{Step: 7, Batch: nan, Val: nan}, "diverged at step 7: the minibatch loss is not finite"},
		{trainer.Point{Step: 100, Batch: 1, Val: inf}, "diverged at step 100: the val loss is not finite"},
		{trainer.Point{Step: 40, Batch: 1, Val: nan}, "diverged at step 40: the val loss is not finite"},
	} {
		if got := note(tt.last, 100, lr); got != tt.want {
			t.Errorf("note(%+v) = %q, want %q", tt.last, got, tt.want)
		}
	}
}

// TestClose: Close stops a run and returns once the owner has ended, even
// while a caller waits for the owner: that caller, and every later action,
// the reads of Chart and WriteCSV included, is refused with an error wrapping
// ErrState, and Status still works.
func TestClose(t *testing.T) {
	s, _ := training(t, long())
	release := hold(t, s)
	waiting := make(chan error, 1)
	go func() { _, _, err := drawText(s, Ours, "ąb", 5, 1, nil); waiting <- err }()
	time.Sleep(10 * time.Millisecond) // for the Sample to wait for the owner, which is held
	closed := closing(s)
	if err := <-waiting; !errors.Is(err, ErrState) || !strings.Contains(err.Error(), "closed") {
		t.Errorf("a Sample that waited for the owner = %v, want ErrState: closed", err)
	}
	release()
	select {
	case <-closed:
	case <-time.After(timeout):
		t.Fatalf("Close has not returned after %v", timeout)
	}
	st := s.Status()
	if st.State != Done || !strings.HasPrefix(st.Note, "stopped at step") || len(st.Runs) != 1 {
		t.Errorf("after Close: %s, %q, %d runs; want a stopped run, the first", st.State, st.Note, len(st.Runs))
	}
	if err := s.Build(small()); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), "closed") {
		t.Errorf("Build after Close = %v, want ErrState: closed", err)
	}
	if err := s.Chart(io.Discard, "loss"); !errors.Is(err, ErrState) {
		t.Errorf("Chart after Close = %v, want ErrState", err)
	}
	if err := s.WriteCSV(io.Discard); !errors.Is(err, ErrState) {
		t.Errorf("WriteCSV after Close = %v, want ErrState", err)
	}
	if err := s.Compare(io.Discard, []int{1}); !errors.Is(err, ErrState) {
		t.Errorf("Compare(1) after Close = %v, want ErrState", err)
	}
	if _, err := s.Score(Ours, "ąb"); !errors.Is(err, ErrState) {
		t.Errorf("Score after Close = %v, want ErrState", err)
	}
}

// TestCloseAsTrained: a Close that comes once the owner has taken a Train, and
// before the session is Training, finds no run to stop; the run stops all the
// same, within a step, and Close returns.
func TestCloseAsTrained(t *testing.T) {
	s, _ := built(t, long())
	var closed <-chan struct{}
	train := command{answer: make(chan error, 1), f: func() (func(), error) { // Train's, once it is allowed
		closed = closing(s)
		return s.begin(CPU)
	}}
	s.cmds <- train
	if err := <-train.answer; err != nil {
		t.Fatal(err)
	}
	select {
	case <-closed:
	case <-time.After(timeout):
		t.Fatalf("Close has not returned after %v", timeout)
	}
	if st := s.Status(); st.State != Done || st.Step > 1 || !strings.HasPrefix(st.Note, "stopped at step") {
		t.Errorf("after Close: %s at step %d, %q; want a run stopped within a step", st.State, st.Step, st.Note)
	}
}

// TestSampleErrors: a sample of n outside 0 … 10,000, a prompt of more than
// 10,000 characters, or one with a character outside the vocabulary, or a
// sampler that fails nn.Sampler.Check (D14 of tasks/09-inference.md), is an
// error that is not ErrState's (400 in D10), which the status shows until an
// action succeeds; the bounds themselves are allowed, and a sample is the
// same for the same seed, with the steps done at 0 before training.
func TestSampleErrors(t *testing.T) {
	s, _ := built(t, small())
	for _, tt := range []struct {
		prompt string
		n      int
		sp     *nn.Sampler
		want   string // a substring of the error
	}{
		{"ąb", -1, nil, "a sample of -1 ids"},
		{"ąb", maxSample + 1, nil, "a sample of 10001 ids"},
		{strings.Repeat("a", maxPrompt+1), 1, nil, "after a prompt of 10001 characters"},
		{"abc", 1, nil, `prompt "abc"`},
		{"ąb", 1, &nn.Sampler{Temp: -0.5, TopP: 1}, "studio: sample: temp = -0.5, want a finite τ ≥ 0"},
		{"ąb", 1, &nn.Sampler{Temp: math.NaN(), TopP: 1}, "studio: sample: temp = NaN"},
		{"ąb", 1, &nn.Sampler{Temp: 1, TopK: -1, TopP: 1}, "studio: sample: topk = -1, want ≥ 0"},
		{"ąb", 1, &nn.Sampler{Temp: 1}, "studio: sample: topp = 0, want 0 < p ≤ 1"},
		{"ąb", 1, &nn.Sampler{Temp: 1, TopP: 1.5}, "studio: sample: topp = 1.5"},
	} {
		_, _, err := drawText(s, Ours, tt.prompt, tt.n, 1, tt.sp)
		if err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), tt.want) || s.Status().Err != err.Error() {
			t.Errorf("Sample(%.10q…, %d, %v) = %v, status error %q; want an error with %q in both",
				tt.prompt, tt.n, tt.sp, err, s.Status().Err, tt.want)
		}
	}
	for _, tt := range []struct {
		prompt string
		n      int
	}{{"ąb", 0}, {"ąb", maxSample}, {strings.Repeat("ąb", maxPrompt/2), 3}} {
		text, step, err := drawText(s, Ours, tt.prompt, tt.n, 5, nil)
		again, _, _ := drawText(s, Ours, tt.prompt, tt.n, 5, nil)
		if err != nil || len([]rune(text)) != tt.n || step != 0 || again != text || s.Status().Err != "" {
			t.Errorf("Sample(%.10q…, %d) = %d characters, step %d, %v; status error %q", tt.prompt, tt.n, len([]rune(text)), step, err, s.Status().Err)
		}
	}
}

// TestSampleSettings (D14 of tasks/09-inference.md): a sample by a sampler is
// the first n ids of the model's Generate by that sampler, decoded, at the
// settings of each kind, greedy among them, on an MLP and on a GPT whose T of 8
// the 40 ids pass. The models are untrained, so their logits are nearly flat.
// Greedy, and every setting that cuts the tail, still draws another text than
// plain sampling, which the test checks, so that the sampler is seen to reach
// the model. A temperature alone may not: τ = 0.3 moves the GPT's draws and
// none of the MLP's, whose logits are flatter still.
func TestSampleSettings(t *testing.T) {
	settings := []*nn.Sampler{nil, {Temp: 0, TopP: 1}, {Temp: 0.3, TopP: 1}, {Temp: 0.7, TopK: 2, TopP: 0.9}, {Temp: 1, TopP: 0.5}}
	for _, r := range []recipe.Recipe{small(), smallGPT()} {
		t.Run(r.Model, func(t *testing.T) {
			s, dir := built(t, r)
			c, err := recipe.Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			x := recipe.New(r, c)
			start, err := c.Prompt("ąb", r.Pad())
			if err != nil {
				t.Fatal(err)
			}
			var plain string
			for _, sp := range settings {
				text, _, err := drawText(s, Ours, "ąb", 40, 7, sp)
				if err != nil {
					t.Fatal(err)
				}
				want, err := c.Tok.Decode(dataset.Ints(nn.Take(x.Model.Generate(tensor.NewRNG(7), start, sp), 40)))
				if err != nil || text != want {
					t.Errorf("%v: Sample = %q, want Generate's %q (%v)", sp, text, want, err)
				}
				if sp == nil {
					plain = text
				} else if (sp.Temp == 0 || sp.TopK > 0 || sp.TopP < 1) && text == plain {
					t.Errorf("%v draws plain sampling's %q: the sampler does not reach the model", sp, text)
				}
			}
		})
	}
}

// TestSampleStories (D4 and D14 of tasks/09-inference.md): on a corpus of
// stories a sample is the first n ids of the model's Generate up to the first
// <|endoftext|>, without it and without the ids after it, decoded: the sample
// ends with its story. The model is untrained, so it draws <|endoftext|> about
// once in its V = 300 ids, and of the ten seeds some end within the 200 ids and
// some do not.
func TestSampleStories(t *testing.T) {
	dir := t.TempDir()
	stories := make([]string, 400)
	for k := range stories {
		stories[k] = fmt.Sprintf("Ala ma kota nr %d.", k)
	}
	tokentest.Stories(t, dir, "polishstories", stories, 300)
	r := smallTokens()
	r.Corpus, r.Vocab, r.Eval = "polishstories", 300, 100
	s := newSession(t, dir)
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	start, err := c.Prompt("Ala", r.Pad())
	if err != nil {
		t.Fatal(err)
	}
	ended := map[bool]int{}
	for seed := range uint64(10) {
		text, _, err := drawText(s, Ours, "Ala", 200, seed, nil)
		if err != nil {
			t.Fatal(err)
		}
		ids, end := c.Cut(nn.Take(x.Model.Generate(tensor.NewRNG(seed), start, nil), 200))
		ended[end]++
		raw, err := c.Tok.Decode(dataset.Ints(ids))
		if want := strings.ToValidUTF8(raw, "\uFFFD"); err != nil || text != want || strings.Contains(text, tokenizer.EndOfText) {
			t.Errorf("seed %d: Sample = %q, want %q, Generate's %d ids up to its first %s, if any: %v (%v)",
				seed, text, want, len(ids), tokenizer.EndOfText, end, err)
		}
	}
	if ended[true] == 0 || ended[false] == 0 {
		t.Errorf("%d samples ended and %d did not, want some of each", ended[true], ended[false])
	}
}

// TestScore is D18: the score of a text is the losses of its characters
// under the session's model, to the bit those of the model's Losses of the
// model that recipe.New and Train make (TestSessionIsTrain), after the line
// breaks of Pad, n of them for an MLP and one for a GPT, and their mean, summed
// in order: before training, at step 0, and once the run is done, at its steps.
// A piece is one rune and one id, and Uniform is ln V. Training on lines of "ąb"
// lowers the loss of a text of them, and leaves that of a text against them
// higher.
func TestScore(t *testing.T) {
	gptRun := smallGPT()
	gptRun.Dropout, gptRun.Steps = 0, 300 // long enough to learn the pattern, on no masks
	for _, r := range []recipe.Recipe{small(), gptRun} {
		t.Run(r.Model, func(t *testing.T) { checkScore(t, r) })
	}
}

// checkScore is TestScore of the recipe r, on characters.
func checkScore(t *testing.T, r recipe.Recipe) {
	s, dir := built(t, r)
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	newline, _ := c.Tok.Encode("\n")
	check := func(text string, step int) Score {
		t.Helper()
		sc, err := s.Score(Ours, text)
		if err != nil {
			t.Fatal(err)
		}
		ids, _ := c.Tok.Encode(text)
		pos := make([]int, len(ids))
		for i := range pos {
			pos[i] = r.Pad() + i
		}
		want := x.Model.Losses(dataset.Uint16s(append(slices.Repeat(newline, r.Pad()), ids...)), pos)
		var sum float64
		for _, l := range want {
			sum += l
		}
		if !slices.Equal(sc.Pieces, strings.Split(text, "")) || len(sc.Pieces) != len([]rune(text)) || !slices.Equal(sc.Losses, want) ||
			!slices.Equal(sc.Tokens, slices.Repeat([]int{1}, len(ids))) ||
			sc.Mean != sum/float64(len(want)) || sc.Uniform != math.Log(3) || sc.Unit != "character" || sc.Step != step {
			t.Errorf("Score(%q) = %+v, want the characters, losses %v, mean %v, uniform ln 3 and step %d", text, sc, want, sum/float64(len(want)), step)
		}
		return sc
	}
	const pattern, against = "ąb\nąb\nąb\n", "bą\n\nąąbb"
	before := check(pattern, 0)
	check(against, 0)
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	trainer.Run(x.Model, c.IDs, x.Train, c.Split.Val.List(), x.Opt, x.TC)
	after, worse := check(pattern, r.Steps), check(against, r.Steps)
	t.Logf("the mean loss of %q: %.4f before training, %.4f after; of %q after: %.4f; ln 3 = %.4f",
		pattern, before.Mean, after.Mean, against, worse.Mean, math.Log(3))
	if !(after.Mean < before.Mean && after.Mean < worse.Mean) {
		t.Errorf("trained on lines of ąb, the mean loss of %q went from %v to %v, and that of %q is %v; want lower, and lower than it",
			pattern, before.Mean, after.Mean, against, worse.Mean)
	}
}

// TestScoreTokens is step 11 of tasks/07-gpt.md: a score on tokens, each row a
// corpus, its tokenizer and a text, with the pieces and the tokens of each that
// the text has to give. "ł" is not in the corpus, so it is two byte tokens under
// one character; the emoji is four; a token that holds whole characters stays one
// piece; and in "bą" of the last corpus, whose first merge is b and the first byte
// of ą, neither token is a character, so that piece has two characters. Each
// piece's loss is the sum, in order, over its tokens of the model's Losses after
// one line break, to the bit, the mean is over the tokens, as the val loss is, and
// Uniform is ln V. The rows put a piece of several tokens at the first id and at
// the last.
func TestScoreTokens(t *testing.T) {
	straddling := strings.Repeat("bą bć bč\n", 2000) // the merge "b\xc4" tops each of ą, ć and č
	for _, tt := range []struct {
		name   string
		corpus string
		v      int
		text   string
		pieces []string
		tokens []int
	}{
		{"a character in two tokens", abText, tokensV, "ł", []string{"ł"}, []int{2}},
		{"an emoji", abText, tokensV, "🙂", []string{"🙂"}, []int{4}},
		{"a token of two characters", abText, tokensV, "ąb", []string{"ąb"}, []int{1}},
		{"all of them", abText, tokensV, "ąb\nł🙂", []string{"ąb", "\n", "ł", "🙂"}, []int{1, 1, 2, 4}},
		{"one merge", abText, tokensV - 1, "ąb\nł", []string{"ą", "b", "\n", "ł"}, []int{1, 1, 1, 2}},
		{"no merge", abText, 256, "ąb", []string{"ą", "b"}, []int{2, 1}},
		{"a token that ends inside a character", straddling, 257, "bąb", []string{"bą", "b"}, []int{2, 1}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := testutil.CorpusDir(t, tt.corpus)
			tokentest.Files(t, dir, tt.corpus, tt.v)
			r := smallTokens()
			r.Vocab = tt.v
			s := newSession(t, dir)
			if err := s.Build(r); err != nil {
				t.Fatal(err)
			}
			sc, err := s.Score(Ours, tt.text)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(sc.Pieces, tt.pieces) || !slices.Equal(sc.Tokens, tt.tokens) {
				t.Fatalf("pieces %q of %v tokens, want %q of %v", sc.Pieces, sc.Tokens, tt.pieces, tt.tokens)
			}
			if got := strings.Join(sc.Pieces, ""); got != tt.text {
				t.Errorf("the pieces join to %q, want %q", got, tt.text)
			}
			c, err := recipe.Load(dir, r)
			if err != nil {
				t.Fatal(err)
			}
			ids, _ := c.Tok.Encode(tt.text)
			newline, _ := c.Tok.Encode("\n")
			pos := make([]int, len(ids))
			for i := range pos {
				pos[i] = 1 + i
			}
			x := recipe.New(r, c)
			losses := x.Model.Losses(dataset.Uint16s(append(newline, ids...)), pos)
			var sum float64
			for _, l := range losses {
				sum += l
			}
			var want []float64
			for _, n := range tt.tokens {
				var piece float64
				for _, l := range losses[:n] {
					piece += l
				}
				want, losses = append(want, piece), losses[n:]
			}
			if !slices.Equal(sc.Losses, want) {
				t.Errorf("losses %v, want %v", sc.Losses, want)
			}
			if mean := sum / float64(len(ids)); sc.Mean != mean {
				t.Errorf("mean %v, want %v, per token", sc.Mean, mean)
			}
			if sc.Uniform != math.Log(float64(tt.v)) || sc.Unit != "token" {
				t.Errorf("uniform %v, unit %q; want ln %d, token", sc.Uniform, sc.Unit, tt.v)
			}
		})
	}
}

// TestCutPanics: an id outside the vocabulary is no id of Encode, and cut panics.
func TestCutPanics(t *testing.T) {
	testutil.MustPanic(t, "cut of an id outside the vocabulary", func() {
		cut(tokenizer.NewChar("ab"), "a", []int{2}, []float64{1})
	})
}

// TestSampleTokens: a sample on tokens is the first n ids of the model's
// Generate decoded, with what is not UTF-8 replaced (D14 of tasks/07-gpt.md),
// which an untrained model on bytes draws at once. The model's T is 8, so the
// 200 ids pass it, where Generate shifts its window and Sample does not (D7 of
// tasks/09-inference.md). The prompt is padded by one line break and may hold a
// character outside the corpus. The bits that the sample holds as they are stay
// as they are.
func TestSampleTokens(t *testing.T) {
	r := smallTokens()
	s, dir := built(t, r)
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	for _, prompt := range []string{"", "ł"} {
		text, _, err := drawText(s, Ours, prompt, 200, 1, nil)
		if err != nil {
			t.Fatal(err)
		}
		start, err := c.Prompt(prompt, r.Pad())
		if err != nil {
			t.Fatal(err)
		}
		raw, err := c.Tok.Decode(dataset.Ints(nn.Take(x.Model.Generate(tensor.NewRNG(1), start, nil), 200)))
		if err != nil {
			t.Fatal(err)
		}
		if utf8.ValidString(raw) {
			t.Fatalf("prompt %q: the sample %q is valid UTF-8, so this tests nothing", prompt, raw)
		}
		if want := strings.ToValidUTF8(raw, "\uFFFD"); text != want {
			t.Errorf("prompt %q: Sample = %q, want %q", prompt, text, want)
		}
	}
}

// TestCommandLine: the command of a recipe is that of the program of its model,
// which the page shows (done-when 2, done-when 6 of tasks/07-gpt.md), with
// -gpu last on the GPU (Device).
func TestCommandLine(t *testing.T) {
	for _, tt := range []struct {
		r    recipe.Recipe
		on   Device
		want string
	}{
		{recipe.Phase4(), CPU, "go run ./cmd/mlp"},
		{recipe.Phase7(), CPU, "go run ./cmd/train"},
		{recipe.Phase7Sweep(), CPU, "go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000"},
		{recipe.Phase7Sweep(), GPU, "go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -gpu"},
	} {
		if got := commandLine(tt.r, tt.on); got != tt.want {
			t.Errorf("commandLine(%s, %q) = %q, want %q", tt.r.Shape(), tt.on, got, tt.want)
		}
	}
}

// TestTrainOnGPU: a GPT at a dropout of 0 trains with its passes on the GPU
// (Device), as cmd/train -gpu does. Its log is the CPU's within the noise of
// the two devices, which step 8 of tasks/10b-gpu.md measured at about 10⁻⁷ a
// loss over a short run, and not its bits, since the GPU sums in another
// order: which tells that the passes ran there. Its command, and its run's
// summary's, end in -gpu. A checkpoint written on the CPU at step 10 loads
// and resumes on the GPU with the log of the run that never stopped, within
// the same noise, and once the GPU has given up its buffers the model samples
// and scores on the CPU, with the weights that the GPU's passes trained. The
// GPU refuses a GPT with dropout (D7 there), and passes past its memory
// before the first step (D9 of tasks/12b-cuda.md), and the session stays
// Ready.
func TestTrainOnGPU(t *testing.T) {
	gputest.Context(t)
	const text, tol = "ąb\nąb\nąb\n", 1e-4 // the logs lie 2.1·10⁻⁶ apart trained, and 1.1·10⁻⁷ resumed
	r := smallGPT()
	s, dir := built(t, r)
	if err := s.Train(GPU); err == nil || !strings.Contains(err.Error(), "a dropout of 0.1") || s.Status().State != Ready {
		t.Errorf("Train(GPU) of a GPT with dropout = %v, and the session %s; want D7's error, and ready", err, s.Status().State)
	}
	r.Dropout = 0
	big := newSession(t, dir)
	large := r
	large.Batch = 1 << 27
	if err := big.Build(large); err != nil {
		t.Fatal(err)
	}
	if err := big.Train(GPU); err == nil || !strings.Contains(err.Error(), "free (D9 of tasks/12b-cuda.md)") || big.Status().State != Ready {
		t.Errorf("Train(GPU) of %d windows a step = %v, and the session %s; want Reserve's error, and ready", large.Batch, err, big.Status().State)
	}
	sessions, logs, csvs := map[Device]*Session{}, map[Device][]trainer.Point{}, map[Device]string{}
	for _, on := range []Device{CPU, GPU} {
		s := newSession(t, dir)
		if err := s.Build(r); err != nil {
			t.Fatal(err)
		}
		if err := s.Train(on); err != nil {
			t.Fatal(err)
		}
		st := wait(t, s, Done)
		if want := commandLine(r, on); st.Command != want || st.Runs[0].Command != want {
			t.Errorf("trained on %q: the command %q, and its run's %q; want %q", on, st.Command, st.Runs[0].Command, want)
		}
		sessions[on], logs[on], csvs[on] = s, logOf(s), csvOf(t, s)
	}
	near(t, "trained on the GPU", logs[GPU], logs[CPU], tol)
	if csvs[GPU] == csvs[CPU] { // the CSV's numbers are exact, and its NaNs equal, as DeepEqual's are not
		t.Error("trained on the GPU, the log is the CPU's to the bit: the passes ran on the CPU")
	}

	b := newSession(t, dir)
	checkpointAt(t, dir, b.ckptDir, "at10", r, 10)
	if err := b.Load("at10"); err != nil {
		t.Fatal(err)
	}
	if err := b.Resume(GPU); err != nil {
		t.Fatal(err)
	}
	if st := wait(t, b, Done); st.Command != commandLine(r, GPU) {
		t.Errorf("resumed on the GPU: the command %q, want %q", st.Command, commandLine(r, GPU))
	}
	near(t, "resumed on the GPU at step 10", logOf(b), logs[CPU], tol)
	if csvOf(t, b) == csvs[CPU] {
		t.Error("resumed on the GPU, the log is the CPU's to the bit: the passes ran on the CPU")
	}
	got, err := b.Score(Ours, text)
	if err != nil {
		t.Fatal(err)
	}
	want, err := sessions[CPU].Score(Ours, text)
	if err != nil {
		t.Fatal(err)
	}
	if !(math.Abs(got.Mean-want.Mean) <= tol) {
		t.Errorf("resumed on the GPU, it scores %v, want the CPU's %v within %v", got.Mean, want.Mean, tol)
	}
	if _, _, err := drawText(b, Ours, "ąb", 20, 1, nil); err != nil {
		t.Error(err)
	}
}

// logOf returns the log of the session's model.
func logOf(s *Session) []trainer.Point {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.m.log
}

// near fails t unless the logs got and want have the same steps, and their
// losses, val and train, and from step 1 the minibatch's loss and the norm, lie
// within tol of each other; it logs the largest distance.
func near(t *testing.T, what string, got, want []trainer.Point, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d points, want %d", what, len(got), len(want))
	}
	worst := 0.0
	for i, p := range got {
		q := want[i]
		if p.Step != q.Step {
			t.Fatalf("%s: point %d at step %d, want %d", what, i, p.Step, q.Step)
		}
		d := []float64{p.Train - q.Train, p.Val - q.Val}
		if p.Step > 0 {
			d = append(d, p.Batch-q.Batch, p.Norm-q.Norm)
		}
		for _, x := range d {
			worst = max(worst, math.Abs(x)) // NaN if either is
		}
	}
	t.Logf("%s: the log within %.3g of the CPU's", what, worst)
	if !(worst <= tol) {
		t.Errorf("%s: the log lies %v from the CPU's, want at most %v", what, worst, tol)
	}
}

// TestScoreErrors: a text of no character or of more than 10,000, one with
// a character outside the vocabulary, or one that is not UTF-8, is an error
// that is not ErrState's (400 in D10), which the status shows until an
// action succeeds; the bounds themselves are allowed. A vocabulary without
// "\n" cannot pad the context before a text, and every score is an error.
func TestScoreErrors(t *testing.T) {
	s, _ := built(t, small())
	for _, tt := range []struct {
		text string
		want string // a substring of the error
	}{
		{"", "score a text of 0 characters, want 1 to 10000"},
		{strings.Repeat("b", maxPrompt+1), "score a text of 10001 characters"},
		{"ąbc", "'c' (U+0063) at byte 3 is not in the vocabulary"},
		{"ą\xffb", "not valid UTF-8"},
	} {
		_, err := s.Score(Ours, tt.text)
		if err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), tt.want) || s.Status().Err != err.Error() {
			t.Errorf("Score(%.10q…) = %v, status error %q; want an error with %q in both", tt.text, err, s.Status().Err, tt.want)
		}
	}
	for _, text := range []string{"b", strings.Repeat("ąb", maxPrompt/2)} {
		if sc, err := s.Score(Ours, text); err != nil || len(sc.Losses) != len([]rune(text)) || s.Status().Err != "" {
			t.Errorf("Score(%.10q…) = %d losses, %v; status error %q", text, len(sc.Losses), err, s.Status().Err)
		}
	}
	unbroken := newSession(t, testutil.CorpusDir(t, strings.Repeat("ąb", 6000)))
	if err := unbroken.Build(small()); err != nil {
		t.Fatal(err)
	}
	if _, err := unbroken.Score(Ours, "ąb"); err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), `padding it needs "\n"`) {
		t.Errorf("a vocabulary without \"\\n\": Score = %v, want an error about padding", err)
	}
	tokens, _ := built(t, smallTokens())
	if _, err := tokens.Score(Ours, "ą\xffb"); err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), "not valid UTF-8") {
		t.Errorf("on tokens, which encode any bytes: Score = %v, want an error about UTF-8", err)
	}
}

// TestBuildErrors: a recipe that fails Check, or whose corpus or tokens cannot
// be loaded, is an error that is not ErrState's, and leaves the session as it
// was: Empty, or Ready with the model it had.
func TestBuildErrors(t *testing.T) {
	bad := small()
	bad.Context = 0
	missing := small()
	missing.Corpus = "pan-tadeusz"
	s := newSession(t, testutil.CorpusDir(t, abText))
	for _, before := range []State{Empty, Ready} {
		if before == Ready {
			if err := s.Build(small()); err != nil {
				t.Fatal(err)
			}
		}
		for _, tt := range []struct {
			r    recipe.Recipe
			want string
		}{{bad, bad.Check().Error()}, {missing, "(run go run ./cmd/fetch)"}, {recipe.Phase7(), "(run go run ./cmd/tokenize"}} {
			built := s.Status().Built
			err := s.Build(tt.r)
			st := s.Status()
			if err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), tt.want) || st.Err != err.Error() {
				t.Errorf("%s: Build = %v, want an error with %q", before, err, tt.want)
			}
			if st.State != before || before == Ready && *st.Recipe != small() || st.Built != built {
				t.Errorf("%s: Build of a bad recipe leaves %s with %+v, model %d of %d", before, st.State, st.Recipe, st.Built, built)
			}
		}
	}
}

// TestStatus: the numbers of a status in each state: nothing but the state
// while Empty; the recipe, its command, the model's parameters and the
// baseline, but no time, once Ready; the steps per second and the time left
// from the time so far while Training; and the run's time, frozen, once
// Done. The model is number 1 from its Build to the end of its run, and the
// one built after it number 2. Every status is consistent.
//
// The share of the time spent evaluating lies between 0 and 1, and may be 1 on
// Windows: Go's clock moves there about once a millisecond, and a step of this
// model takes less.
func TestStatus(t *testing.T) {
	share := func(x float64) bool { return x > 0 && (x < 1 || x == 1 && runtime.GOOS == "windows") }
	dir := testutil.CorpusDir(t, abText)
	s := newSession(t, dir)
	if st := s.Status(); st.State != Empty || st.Built != 0 || st.Recipe != nil || st.Params != 0 || !math.IsNaN(st.Left) || st.Err != "" {
		t.Errorf("empty: %+v", st)
	}
	r := long()
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	baseline, _ := c.Baseline()
	st := s.Status()
	if st.State != Ready || st.Built != 1 || *st.Recipe != r || st.Params != recipe.New(r, c).Model.NumParams() || st.Baseline != baseline ||
		st.Command != "go run ./cmd/mlp -context 2 -emb 2 -hidden 4 -sched cosine -batch 8 -steps 1000000 -every 1000000" ||
		st.Steps != r.Steps || st.Elapsed != 0 || st.PerSec != 0 || !math.IsNaN(st.Left) {
		t.Errorf("ready: %+v", st)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	release := hold(t, s)
	st = s.Status()
	if st.Built != 1 || st.Step < 1 || st.Last == nil || st.Last.Step != 0 || !(st.Elapsed > 0) || st.PerSec != float64(st.Step)/st.Elapsed ||
		st.Left != float64(r.Steps-st.Step)/st.PerSec || !share(st.Evaluating) {
		t.Errorf("training: %+v", st)
	}
	if err := consistent(st); err != nil {
		t.Error(err)
	}
	// begun returns the status of the same run if it had begun at start, and the
	// seconds it has spent evaluating.
	begun := func(start time.Time) (Status, float64) {
		s.mu.Lock()
		was := s.m.start
		s.m.start = start
		s.mu.Unlock()
		st := s.Status()
		s.mu.Lock()
		defer s.mu.Unlock()
		s.m.start = was
		return st, s.m.evaluating.Seconds()
	}
	// An hour ago: less than a step a second.
	if st, evaluating := begun(time.Now().Add(-time.Hour)); !(st.Elapsed >= 3600) || st.PerSec != float64(st.Step)/st.Elapsed || !(st.PerSec < 1) ||
		st.Left != float64(r.Steps-st.Step)/st.PerSec || st.Evaluating != evaluating/st.Elapsed {
		t.Errorf("training for an hour, %v s of it evaluating: %+v", evaluating, st)
	}
	// In an hour, as before the clock's first tick: steps are done, and no time
	// has passed.
	if st, _ := begun(time.Now().Add(time.Hour)); st.Step < 1 || st.Elapsed != 0 || st.PerSec != 0 || !math.IsNaN(st.Left) || st.Evaluating != 0 {
		t.Errorf("training, before the clock's first tick: %+v", st)
	}
	s.Stop()
	release()
	st = wait(t, s, Done)
	time.Sleep(time.Millisecond)
	if again := s.Status(); again.Elapsed != st.Elapsed || !(st.Elapsed > 0) || !math.IsNaN(st.Left) || !share(st.Evaluating) {
		t.Errorf("done: %+v, then %+v; want the run's time, frozen", st, again)
	}
	if err := consistent(st); err != nil {
		t.Error(err)
	}
	if st.Built != 1 {
		t.Errorf("done: model %d, want 1", st.Built)
	}
	if err := s.Build(r); err != nil {
		t.Fatal(err)
	}
	if st := s.Status(); st.State != Ready || st.Built != 2 {
		t.Errorf("built again: %s, model %d, want ready, model 2", st.State, st.Built)
	}
}

// sameRuns reports whether a and b are the same runs, NaN to NaN.
func sameRuns(a, b []RunSummary) bool {
	return slices.EqualFunc(a, b, func(x, y RunSummary) bool {
		same := testutil.Same(x.Val, y.Val)
		x.Val, y.Val = 0, 0
		return same && x == y
	})
}

// TestRuns is D15: a run joins the session's runs once it has ended, done,
// stopped or diverged, numbered in turn, with its recipe, its shape, its
// command, its note, its steps and its last point's val loss, and keeps the
// log it had then; the earlier runs stay as they were. A model that trains
// is not one of them yet, and Build adds none: neither a model built in
// place of one that never trained, nor a Build that fails.
func TestRuns(t *testing.T) {
	s, _ := built(t, small())
	diverging, bad := small(), small()
	diverging.Act, diverging.LR = "gelu", 1000 // diverges at step 5 (TestDiverged)
	bad.Batch = 0
	var want []RunSummary
	var logs []string // the log of each run, as WriteCSV wrote it once the run was done
	for _, tt := range []struct {
		r    recipe.Recipe
		stop bool
		note string // how its note starts
	}{
		{small(), false, "done: "},
		{long(), true, "stopped at step "},
		{diverging, false, "diverged at step "},
	} {
		// A model that never trains, a Build that fails, and the run's model.
		for _, r := range []recipe.Recipe{small(), bad, tt.r} {
			s.Build(r)
		}
		if st := s.Status(); st.State != Ready || *st.Recipe != tt.r || !sameRuns(st.Runs, want) {
			t.Fatalf("built: %s, runs %+v; want ready, runs %+v", st.State, st.Runs, want)
		}
		if err := s.Train(CPU); err != nil {
			t.Fatal(err)
		}
		if tt.stop {
			release := hold(t, s)
			if st := s.Status(); !sameRuns(st.Runs, want) {
				t.Errorf("training: runs %+v, want %+v", st.Runs, want)
			}
			s.Stop()
			release()
		}
		st := wait(t, s, Done)
		if !strings.HasPrefix(st.Note, tt.note) {
			t.Errorf("note %q, want %q…", st.Note, tt.note)
		}
		want = append(want, RunSummary{N: len(want) + 1, Recipe: tt.r, Shape: tt.r.Shape(), Command: commandLine(tt.r, CPU),
			Note: st.Note, Steps: st.Step, Val: st.Last.Val, ValBits: st.ValBits})
		if !sameRuns(st.Runs, want) {
			t.Errorf("done: runs %+v, want %+v", st.Runs, want)
		}
		var b bytes.Buffer
		if err := s.WriteCSV(&b); err != nil {
			t.Fatal(err)
		}
		logs = append(logs, b.String())
		s.mu.Lock()
		runs := s.runs
		s.mu.Unlock()
		for i, r := range runs {
			var b bytes.Buffer
			if err := trainer.WriteCSV(&b, r.log); err != nil || b.String() != logs[i] {
				t.Errorf("run %d keeps the log\n%s\nwant\n%s", i+1, b.String(), logs[i])
			}
		}
	}
}

// TestSubscribe: a subscriber that never reads does not hold the run (design
// note 4): the run ends, and its channel holds the one notification it has
// room for. A subscription cancelled is told of no later change. Only a
// change notifies: neither a Sample that leaves Err as it is, nor a Stop with
// no run, nor a failure whose message Err already shows.
func TestSubscribe(t *testing.T) {
	s, _ := built(t, small())
	never, _ := s.Subscribe()
	gone, cancel := s.Subscribe()
	cancel()
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	if len(never) != 1 || cap(never) != 1 {
		t.Errorf("a subscriber that never reads holds %d of %d notifications, want 1 of 1", len(never), cap(never))
	}
	if len(gone) != 0 {
		t.Error("a cancelled subscription was notified")
	}
	changed, cancel := s.Subscribe()
	defer cancel()
	sample := func(prompt string) func() { return func() { drawText(s, Ours, prompt, 5, 1, nil) } }
	for _, tt := range []struct {
		action string
		do     func()
		change bool
	}{
		{"a sample", sample("ąb"), false},
		{"a stop with no run", s.Stop, false},
		{"a failed sample", sample("abc"), true},
		{"the same failure", sample("abc"), false},
		{"a sample after it", sample("ąb"), true},
	} {
		tt.do()
		select {
		case <-changed:
			if !tt.change {
				t.Errorf("%s notified", tt.action)
			}
		default:
			if tt.change {
				t.Errorf("%s did not notify", tt.action)
			}
		}
	}
}

// TestRace is done-when 4, under go test -race: 8 goroutines build, train,
// stop, sample, score, subscribe and read the status, the charts, the
// compare chart of the runs that have ended and the log of one session, and
// sample and score GPT-2 (step 10 of tasks/10-gpt2.md), in a random order for
// 2 s. Every error is either nil or wraps ErrState, and every status they
// read is consistent. So that the test is not one of refusals, at least one
// run has started, one has been stopped, one sample has been drawn from a
// model that has trained, and one text has been scored by one. They go on
// past 2 s until each has happened, for 30 s at most: on Windows, with go test
// ./... beside it, a run of 2 s saw no status of a stopped run (step 3 of
// tasks/12b-cuda.md).
func TestRace(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	withGPT2(t, dir)
	s := newSession(t, dir)
	start := time.Now()
	var trains, stops, samples, scores atomic.Int64
	done := func() bool {
		all := trains.Load() > 0 && stops.Load() > 0 && samples.Load() > 0 && scores.Load() > 0
		took := time.Since(start)
		return took > 30*time.Second || took > 2*time.Second && all
	}
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Go(func() {
			rng := tensor.NewRNG(uint64(g))
			for !done() {
				var err error
				switch rng.IntN(11) {
				case 0:
					r := small()
					r.Steps, r.Every = 20+rng.IntN(200), 1+rng.IntN(50)
					err = s.Build(r)
				case 1:
					if err = s.Train(CPU); err == nil {
						trains.Add(1)
					}
				case 2:
					s.Stop()
				case 3:
					var step int
					if _, step, err = drawText(s, Ours, "ąb", 1+rng.IntN(50), uint64(g), nil); err == nil && step > 0 {
						samples.Add(1)
					}
				case 4:
					changed, cancel := s.Subscribe()
					select {
					case <-changed:
					case <-time.After(time.Millisecond):
					}
					cancel()
				case 5:
					st := s.Status()
					if err = consistent(st); strings.HasPrefix(st.Note, "stopped") {
						stops.Add(1)
					}
				case 6:
					err = s.Chart(io.Discard, []string{"loss", "norm", "rate"}[rng.IntN(3)])
				case 7:
					err = s.WriteCSV(io.Discard)
				case 8:
					if n := len(s.Status().Runs); n > 0 { // runs only grow, so run n stays
						runs := []int{n}
						if k := rng.IntN(n); k > 0 {
							runs = append(runs, k)
						}
						err = s.Compare(io.Discard, runs)
					}
				case 9:
					var sc Score
					if sc, err = s.Score(Ours, []string{"b", "ąb\n"}[rng.IntN(2)]); err == nil && sc.Step > 0 {
						scores.Add(1)
					}
				case 10:
					if rng.IntN(2) == 0 {
						_, _, err = drawText(s, GPT2, "ąb", 1+rng.IntN(50), uint64(g), nil)
					} else {
						_, err = s.Score(GPT2, "ąb\n")
					}
				}
				if err != nil && !errors.Is(err, ErrState) {
					t.Error(err)
					return
				}
			}
		})
	}
	wg.Wait()
	s.Close()
	t.Logf("%d runs started, %d statuses of a stopped run, %d samples and %d scores of a trained model",
		trains.Load(), stops.Load(), samples.Load(), scores.Load())
	if trains.Load() == 0 || stops.Load() == 0 || samples.Load() == 0 || scores.Load() == 0 {
		t.Error("want at least one of each")
	}
	if err := consistent(s.Status()); err != nil {
		t.Error(err)
	}
	if err := s.Build(small()); !errors.Is(err, ErrState) {
		t.Errorf("Build after Close = %v, want ErrState", err)
	}
}

// BenchmarkScore scores the first 10,000 characters of Tiny Shakespeare, the
// longest text that Score takes, and draws a sample as long, with phase 4's
// main model, phase 5's recipe, and phase 7's sweep and main models on characters,
// untrained: their time does not depend on the weights. The prediction of D18 is
// about 0.15 s for a score with phase 5's recipe, a quarter of a sample, and the
// plan of step 11 of tasks/07-gpt.md has about 40 s at d = 128. It skips without
// the corpus. Run the GPTs with -benchtime 1x.
func BenchmarkScore(b *testing.B) {
	text := string([]rune(testutil.Corpus(b, "shakespeare"))[:maxPrompt])
	main := recipe.Phase7()
	main.Vocab = 0
	for _, tt := range []struct {
		name string
		r    recipe.Recipe
	}{{"phase4", recipe.Phase4()}, {"phase5", recipe.Phase5()}, {"sweep", recipe.Phase7Sweep()}, {"main", main}} {
		s := NewSession(testutil.DataDir, b.TempDir())
		if err := s.Build(tt.r); err != nil {
			b.Fatal(err)
		}
		b.Run(tt.name+"/score", func(b *testing.B) {
			for b.Loop() {
				if _, err := s.Score(Ours, text); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tt.name+"/sample", func(b *testing.B) {
			for b.Loop() {
				if _, _, err := drawText(s, Ours, "", maxSample, 1, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
		s.Close()
	}
}
