package studio

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// loadedChat returns a session with the fine-tune of r loaded from its
// checkpoint "chat" (chatCheckpointOf), and the conversation that the session's
// should be, on the model of the same checkpoint.
func loadedChat(t *testing.T, r recipe.Recipe) (*Session, *reference) {
	t.Helper()
	ckptDir := t.TempDir()
	dir := chatCheckpointOf(t, ckptDir, "chat", r)
	s := NewSession(dir, ckptDir)
	t.Cleanup(s.Close)
	if err := s.Load("chat"); err != nil {
		t.Fatal(err)
	}
	x, c, err := recipe.Resume(filepath.Join(ckptDir, "chat"+ckptExt), dir)
	if err != nil {
		t.Fatal(err)
	}
	ref := &reference{model: x.Model, tmpl: c.Chat.Template}
	ref.anew()
	return s, ref
}

// reference is a chat.Talk on a model itself, whose every prompt runs whole,
// with the Turns and the Events that a session which draws the same replies
// through its cache shows, but for the times, which are 0.
type reference struct {
	model recipe.Model
	tmpl  *chat.Template
	talk  *chat.Talk
	ran   []uint16 // the ids that the session's cache holds: the last prompt, and the ids drawn after it but the last
	turns []Turn
}

// anew empties the conversation as NewTalk does, and not what the cache holds.
func (r *reference) anew() {
	r.talk, r.turns = chat.NewTalk(r.tmpl, chat.LimitsOf(chatShape.T)), nil
}

// ask asks q as Say does.
func (r *reference) ask(t *testing.T, q string) {
	t.Helper()
	if err := r.talk.Ask(q); err != nil {
		t.Fatal(err)
	}
	r.sync()
}

// again takes the last reply back as Again does.
func (r *reference) again(t *testing.T) {
	t.Helper()
	if err := r.talk.Again(); err != nil {
		t.Fatal(err)
	}
	r.sync()
}

// sync makes turns those of the Talk, whose replies it keeps.
func (r *reference) sync() {
	said := r.talk.Turns()
	r.turns = r.turns[:min(len(r.turns), len(said))]
	last := said[len(said)-1]
	if last.Role == chat.User {
		r.turns = append(r.turns[:len(said)-1:len(said)-1], Turn{Role: "user", Text: last.Text, Tokens: len(last.IDs)})
	}
}

// reply draws the reply with seed by sp, halted after n ids, or to its end for
// n = 0, and returns its events in order. What the cache holds of the prompt is
// what the prompt shares with the ids run before, at most all of it but its last
// id (derivation 1 of tasks/13-conversation.md).
func (r *reference) reply(seed uint64, sp *nn.Sampler, n int) []Event {
	prompt, dropped := r.talk.Prompt()
	held := 0
	for held < min(len(r.ran), len(prompt)-1) && r.ran[held] == prompt[held] {
		held++
	}
	read := Reading{New: len(prompt) - held, Held: held, Dropped: dropped}
	events := []Event{ReplyStart{read}}
	drawn := 0
	for text := range r.talk.Reply(r.model, tensor.NewRNG(seed), sp) {
		drawn++
		if text != "" {
			events = append(events, ReplyText{text})
		}
		if drawn == n {
			break
		}
	}
	said := r.talk.Turns()
	last := said[len(said)-1]
	r.ran = append(prompt, last.IDs...)
	if last.End == chat.Open || last.End == chat.Halted {
		r.ran = r.ran[:len(r.ran)-1] // the last id was drawn, and did not run
	}
	r.turns = append(r.turns, Turn{Role: "assistant", Text: last.Text, Tokens: len(last.IDs), Reply: &Reply{Reading: read, Seed: seed, End: last.End.String()}})
	return append(events, ReplyEnd{r.turns[len(r.turns)-1]})
}

// untimed returns turns in JSON without their times, which no two replies
// share.
func untimed(t *testing.T, turns []Turn) string {
	t.Helper()
	turns = slices.Clone(turns)
	for i := range turns {
		if r := turns[i].Reply; r != nil {
			c := *r
			c.First, c.PerSec = 0, 0
			turns[i].Reply = &c
		}
	}
	return jsonOf(t, turns)
}

// told returns events as text, each by its name and its JSON, without the
// times.
func told(t *testing.T, events []Event) string {
	t.Helper()
	var b strings.Builder
	for _, e := range events {
		if end, ok := e.(ReplyEnd); ok {
			fmt.Fprintf(&b, "%s %s\n", e.event(), untimed(t, []Turn{end.Turn}))
			continue
		}
		fmt.Fprintf(&b, "%s %s\n", e.event(), jsonOf(t, e))
	}
	return b.String()
}

// same fails t unless events, and the session's conversation after them, are
// the reference's want and turns, and the session is Done.
func (r *reference) same(t *testing.T, name string, s *Session, events, want []Event) {
	t.Helper()
	if got, want := told(t, events), told(t, want); got != want {
		t.Errorf("%s: the events\n%swant\n%s", name, got, want)
	}
	if got, want := untimed(t, s.Talk()), untimed(t, r.turns); got != want {
		t.Errorf("%s: the conversation\n%s\nwant\n%s", name, got, want)
	}
	st := s.Status()
	if err := consistent(st); err != nil || st.State != Done || !st.Chat {
		t.Errorf("%s: then %s, with a conversation %v (%v); want done, with one", name, st.State, st.Chat, err)
	}
}

// plainTop is the sampler of most of these tests: the page's setting (D6).
func plainTop() *nn.Sampler { return &nn.Sampler{Temp: 1, TopP: 0.95} }

// TestSay is step 5's first claim: the session's conversation is that of a
// chat.Talk on the model itself, turn by turn, whatever its cache keeps, at
// three settings: each event, what the prompt read, held and left out, the
// turns with their counts, their seeds and how they ended. Between two turns the
// session draws a sample and scores a text with its model and with GPT-2, and
// saves its model, and the conversation does not change. Again draws the last
// question's reply once more, and a New begins another conversation. Each turn
// asked and each reply is a change that the status counts, and the sample and
// the others are none. The times of a reply fit in its Say's.
func TestSay(t *testing.T) {
	const again, renew = "\x00again", "\x00new"
	asked := []string{"aa b", "b", again, "bab\nc", "ab ba c", "a", again, again, "b b b", "c", renew, "c", "aa b", "ba"}
	ends, dropped := map[string]int{}, 0
	s, ref := loadedChat(t, chatRecipe())
	for i, sp := range []*nn.Sampler{nil, plainTop(), {Temp: 100, TopP: 1}} { // the last draws nearly any id, so that any of the template's tokens ends a reply
		t.Run(fmt.Sprint(sp), func(t *testing.T) {
			if err := s.Load("chat"); err != nil {
				t.Fatal(err)
			}
			ref.anew()
			ref.ran = nil
			changes := 0
			for j, q := range asked {
				name := fmt.Sprintf("turn %d, %q", j, q)
				seed := uint64(100*i + j + 1)
				var got []Event
				emit := collect(t, s, &got)
				var err error
				began := time.Now()
				switch q {
				case renew:
					if err := s.NewTalk(); err != nil || len(s.Talk()) != 0 || s.Status().Said != changes+1 {
						t.Errorf("New = %v, and then %d turns", err, len(s.Talk()))
					}
					changes++
					ref.anew()
					continue
				case again:
					ref.again(t)
					err = s.Again(t.Context(), seed, sp, emit)
				default:
					ref.ask(t, q)
					err = s.Say(t.Context(), q, seed, sp, emit)
				}
				took := time.Since(began).Seconds()
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				ref.same(t, name, s, got, ref.reply(seed, sp, 0))
				changes += 2
				if n := s.Status().Said; n != changes {
					t.Errorf("%s: %d changes of the conversation, want %d", name, n, changes)
				}
				r := s.Talk()[len(ref.turns)-1].Reply
				ends[r.End]++
				if r.Dropped > 0 {
					dropped++
				}
				n := float64(ref.turns[len(ref.turns)-1].Tokens - 1) // the ids after the first, but for one that ended the reply
				if r.First < 0 || r.First > took || r.PerSec > 0 && r.First+n/r.PerSec > took {
					t.Errorf("%s: the first id after %v s, then %v a second, %v of them, in a Say of %v s", name, r.First, r.PerSec, n, took)
				}
				if runtime.GOOS != "windows" && (r.First == 0 || n > 0 && r.PerSec == 0) { // its clock moves by steps longer than a reply
					t.Errorf("%s: no time to the first id, %v s, or to the %v after it, at %v a second", name, r.First, n, r.PerSec)
				}
				for what, do := range map[string]func() error{
					"Sample":       func() error { _, err := s.Sample(Ours, "b", 5, 1, nil); return err },
					"Score":        func() error { _, err := s.Score(Ours, "aa b"); return err },
					"GPT-2 sample": func() error { _, err := s.Sample(GPT2, "b", 5, 1, nil); return err },
					"GPT-2 score":  func() error { _, err := s.Score(GPT2, "aa b"); return err },
					"Save":         func() error { return s.Save(fmt.Sprintf("copy-%d-%d", i, j)) },
				} {
					if err := do(); err != nil {
						t.Errorf("%s, then %s = %v", name, what, err)
					}
				}
				if got := untimed(t, s.Talk()); got != untimed(t, ref.turns) || s.Status().Said != changes {
					t.Errorf("%s: after a sample, a score and a save the conversation is\n%s, change %d", name, got, s.Status().Said)
				}
			}
		})
	}
	if len(ends) != 4 || dropped < 5 {
		t.Errorf("the replies ended by %v, %d of them after some of the turns; the test needs the four ways to end without a stop, and turns left out", ends, dropped)
	}
	t.Logf("the replies ended by %v, %d after some of the turns", ends, dropped)
}

// hooked is a context whose first Err runs f, in the owner: Say and Again ask
// for it there once the session has allowed them, and before the question is
// asked.
type hooked struct {
	context.Context
	once sync.Once
	f    func()
}

func (c *hooked) Err() error {
	c.once.Do(c.f)
	return c.Context.Err()
}

// longSeed is a seed at which the chat model's reply to "aa b" by plainTop has
// longReply ids and then its <|end|>, so that a test finds it in the middle.
const longSeed, longReply = 7, 23

// midReply asks "aa b" with longSeed and holds the owner in the middle of the
// reply, after its first id, or a few if the machine is busy. say is s.Say, or
// what ends in it, whose context must be the one that it is given. release lets
// the reply go on, and answer gives say's error once it has returned.
func midReply(t *testing.T, s *Session, ctx context.Context, say func(ctx context.Context) error) (release func(), answer <-chan error) {
	t.Helper()
	held := make(chan func(), 1)
	h := &hooked{Context: ctx, f: func() {
		go func() { held <- hold(t, s) }()
		time.Sleep(10 * time.Millisecond) // for hold to wait for the owner, which takes it after an id
	}}
	said := make(chan error, 1)
	go func() { said <- say(h) }()
	select {
	case release = <-held:
	case <-time.After(timeout):
		t.Fatalf("no reply is held after %v", timeout)
	}
	if st := s.Status(); st.State != Replying {
		t.Fatalf("%s, want it held while replying", st.State)
	}
	return release, said
}

// collect returns an emit for Say that appends to events, and fails t unless s
// is Done at the last of them, when its reader may ask again.
func collect(t *testing.T, s *Session, events *[]Event) func(Event) {
	return func(e Event) {
		switch e.(type) {
		case ReplyEnd, ReplyError:
			if st := s.Status().State; st != Done {
				t.Errorf("%s at the event %s, want done", st, e.event())
			}
		}
		*events = append(*events, e)
	}
}

// TestReplyHalted (D7): a reply ends from outside by StopReply, by the end of
// its request and by Close, at the id that is being drawn: the turn keeps what
// was drawn, as halted, and is the reference's reply cut after as many ids. The
// conversation goes on from it, closed by the <|end|> that the template writes,
// but after Close, which waits for the reply's end, and refuses what follows.
// StopReply has nothing to do without a reply, and the next one runs to its end.
func TestReplyHalted(t *testing.T) {
	for _, tt := range []struct {
		name string
		stop func(s *Session, leave func())
	}{
		{"stop", func(s *Session, _ func()) { s.StopReply(); s.StopReply() }},
		{"the request gone", func(_ *Session, leave func()) { leave() }},
		{"close", func(s *Session, _ func()) { closing(s) }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s, ref := loadedChat(t, chatRecipe())
			s.StopReply()
			ctx, leave := context.WithCancel(t.Context())
			defer leave()
			var got []Event
			release, answer := midReply(t, s, ctx, func(ctx context.Context) error {
				return s.Say(ctx, "aa b", longSeed, plainTop(), collect(t, s, &got))
			})
			tt.stop(s, leave)
			release()
			if err := <-answer; err != nil {
				t.Fatalf("Say = %v", err)
			}
			turns := s.Talk()
			if len(turns) != 2 || turns[1].Reply.End != chat.Halted.String() {
				t.Fatalf("the conversation %s, want a reply halted", untimed(t, turns))
			}
			n := turns[1].Tokens
			if n > longReply/2 {
				t.Errorf("halted after %d ids of %d, want it soon after the first", n, longReply)
			}
			ref.ask(t, "aa b")
			ref.same(t, tt.name, s, got, ref.reply(longSeed, plainTop(), n))
			if tt.name == "close" {
				if err := s.Say(t.Context(), "b", 1, nil, nil); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), "closed") {
					t.Errorf("Say after Close = %v, want ErrState: closed", err)
				}
				return
			}
			s.StopReply()
			for _, q := range []string{"b", "c"} {
				got = nil
				if err := s.Say(t.Context(), q, 7, plainTop(), collect(t, s, &got)); err != nil {
					t.Fatal(err)
				}
				ref.ask(t, q)
				ref.same(t, "then "+q, s, got, ref.reply(7, plainTop(), 0))
			}
		})
	}
}

// TestCloseAsAsked: a Close that comes once the owner has taken the question,
// and before the session is Replying, finds no reply to end; the reply ends all
// the same, after its first id, and so does Close.
func TestCloseAsAsked(t *testing.T) {
	s, _ := loadedChat(t, chatRecipe())
	var closed <-chan struct{}
	ctx := &hooked{Context: t.Context(), f: func() { closed = closing(s) }}
	if err := s.Say(ctx, "aa b", longSeed, plainTop(), func(Event) {}); err != nil {
		t.Fatal(err)
	}
	<-closed
	if turns := s.Talk(); len(turns) != 2 || turns[1].Tokens != 1 || turns[1].Reply.End != "halted" {
		t.Errorf("the conversation %s, want a reply halted at its first id", untimed(t, turns))
	}
}

// TestSayGone (D7): a question, or an Again, whose request ends while it waits
// for the owner, which is at a sample, is not asked: an error that wraps the
// context's, no event, and the conversation as it was, the last reply in it.
func TestSayGone(t *testing.T) {
	s, ref := loadedChat(t, chatRecipe())
	ref.ask(t, "aa b")
	ref.reply(1, nil, 0)
	if err := s.Say(t.Context(), "aa b", 1, nil, func(Event) {}); err != nil {
		t.Fatal(err)
	}
	for name, ask := range map[string]func(context.Context, func(Event)) error{
		"say":   func(ctx context.Context, emit func(Event)) error { return s.Say(ctx, "b", 1, nil, emit) },
		"again": func(ctx context.Context, emit func(Event)) error { return s.Again(ctx, 2, nil, emit) },
	} {
		release := hold(t, s)
		ctx, leave := context.WithCancel(t.Context())
		answer := make(chan error, 1)
		var got []Event
		go func() { answer <- ask(ctx, collect(t, s, &got)) }()
		time.Sleep(10 * time.Millisecond) // for the question to wait for the owner, which is held
		leave()
		release()
		if err := <-answer; !errors.Is(err, context.Canceled) || errors.Is(err, ErrState) || !strings.Contains(err.Error(), "studio: "+name+": the request ended") || len(got) != 0 {
			t.Errorf("%s = %v with %d events, want the context's error and none", name, err, len(got))
		}
		if turns := s.Talk(); untimed(t, turns) != untimed(t, ref.turns) || s.Status().Said != 2 || s.Status().State != Done {
			t.Errorf("%s: then %s, change %d, %s; want it as it was", name, untimed(t, turns), s.Status().Said, s.Status().State)
		}
	}
}

// TestReplying (D7): while a reply is drawn, every action that needs the model,
// or GPT-2, is refused at once, by its state, and through HTTP with a 409; the
// charts, the log and the conversation answer, and Stop has no run to stop. The
// conversation shows the question, and the reply ends as if nothing had been
// asked. Its speed counts the time that it was held between two ids.
func TestReplying(t *testing.T) {
	s, ref := loadedChat(t, chatRecipe())
	srv := serve(t, s)
	var got []Event
	release, answer := midReply(t, s, t.Context(), func(ctx context.Context) error {
		return s.Say(ctx, "aa b", longSeed, plainTop(), collect(t, s, &got))
	})
	began := time.Now()
	ref.ask(t, "aa b")
	st := s.Status()
	if err := consistent(st); err != nil || !st.Chat || st.Said != 1 || untimed(t, s.Talk()) != untimed(t, ref.turns) {
		t.Errorf("while replying: conversation %v, change %d, %s (%v); want the question alone, change 1", st.Chat, st.Said, untimed(t, s.Talk()), err)
	}
	none := func(Event) { t.Error("a question refused has an event") }
	for _, a := range []struct {
		name    string
		refused bool
		do      func() error
	}{
		{"build", true, func() error { return s.Build(small()) }},
		{"train", true, func() error { return s.Train(CPU) }},
		{"resume", true, func() error { return s.Resume(CPU) }},
		{"save", true, func() error { return s.Save("x") }},
		{"load", true, func() error { return s.Load("chat") }},
		{"sample", true, func() error { _, err := s.Sample(Ours, "b", 5, 1, nil); return err }},
		{"score", true, func() error { _, err := s.Score(Ours, "b"); return err }},
		{"gpt2", true, func() error { _, err := s.Sample(GPT2, "b", 5, 1, nil); return err }},
		{"gpt2", true, func() error { _, err := s.Score(GPT2, "b"); return err }},
		{"say", true, func() error { return s.Say(t.Context(), "b", 1, nil, none) }},
		{"again", true, func() error { return s.Again(t.Context(), 1, nil, none) }},
		{"new", true, s.NewTalk},
		{"stop", false, func() error { s.Stop(); return nil }},
		{"chart", false, func() error { return s.Chart(io.Discard, "loss") }},
		{"compare", false, func() error { return s.Compare(io.Discard, []int{1}) }},
		{"csv", false, func() error { return s.WriteCSV(io.Discard) }},
	} {
		err := a.do()
		if want := a.name + " while replying"; a.refused != errors.Is(err, ErrState) || a.refused && !strings.Contains(err.Error(), want) || !a.refused && err != nil {
			t.Errorf("%s = %v, want it refused %v, as %q", a.name, err, a.refused, want)
		}
	}
	for _, q := range []struct {
		method, path, body string
		code               int
		want               string
	}{
		{"GET", "/api/status", "", 200, `{"state":"replying",`},
		{"GET", "/api/chat", "", 200, `{"turns":[{"role":"user","text":"aa b","tokens":3}]}`},
		{"GET", "/chart/loss.svg", "", 200, "<svg"},
		{"GET", "/log.csv", "", 200, "step,"},
		{"GET", "/api/checkpoints", "", 200, `{"checkpoints":["chat"]}`},
		{"POST", "/api/build", jsonOf(t, small()), 409, "build while replying (build needs empty, ready, done)"},
		{"POST", "/api/train", "{}", 409, "train while replying"},
		{"POST", "/api/resume", "{}", 409, "resume while replying"},
		{"POST", "/api/save", `{"name":"x"}`, 409, "save while replying"},
		{"POST", "/api/load", `{"name":"chat"}`, 409, "load while replying"},
		{"POST", "/api/sample", `{"n":1}`, 409, "sample while replying"},
		{"POST", "/api/sample", `{"model":"gpt2","n":1}`, 409, "gpt2 while replying"},
		{"POST", "/api/score", `{"text":"b"}`, 409, "score while replying"},
		{"POST", "/api/chat/say", `{"text":"b"}`, 409, "say while replying (say needs done)"},
		{"POST", "/api/chat/again", "{}", 409, "again while replying"},
		{"POST", "/api/chat/new", "", 409, "new while replying"},
		{"POST", "/api/stop", "", 200, `"state":"replying"`},
	} {
		code, _, body, err := request(srv.Client(), q.method, srv.URL+q.path, q.body)
		if err != nil || code != q.code || !strings.Contains(body, q.want) {
			t.Errorf("%s %s = %d %.200q (%v), want %d with %q", q.method, q.path, code, body, err, q.code, q.want)
		}
	}
	time.Sleep(100 * time.Millisecond) // most of the reply's time, so that its speed is known to a few percent
	held := time.Since(began)
	release()
	if err := <-answer; err != nil {
		t.Fatal(err)
	}
	ref.same(t, "the reply", s, got, ref.reply(longSeed, plainTop(), 0))
	if r := s.Talk()[1].Reply; !(longReply/r.PerSec >= held.Seconds()) { // longReply ids after the first, its <|end|> among them
		t.Errorf("%v ids a second after the first, %d of them, with %v between two", r.PerSec, longReply, held)
	}
	if n := ref.turns[1].Tokens; n != longReply {
		t.Errorf("the reply of longSeed has %d ids, want %d: the tests that stop it rest on its length", n, longReply)
	}
}

// TestSayCheckedAgain is the owner's check (D7): of two questions that the
// state allows while the owner is at a sample, the first is asked, and the
// second is refused while its reply is drawn, and does not wait for its end.
func TestSayCheckedAgain(t *testing.T) {
	s, _ := loadedChat(t, chatRecipe())
	release := hold(t, s)
	answers := make(chan error, 2)
	for range 2 {
		go func() { answers <- s.Say(t.Context(), "aa b", longSeed, plainTop(), func(Event) {}) }()
	}
	time.Sleep(10 * time.Millisecond) // for both to wait for the owner, which is held
	release()
	first, second := <-answers, <-answers
	if first == nil {
		first, second = second, first
	}
	if second != nil || !errors.Is(first, ErrState) || !strings.Contains(first.Error(), "say while replying") || len(s.Talk()) != 2 {
		t.Errorf("two questions at once: %v and %v, and then %d turns; want one asked, one refused, 2 turns", first, second, len(s.Talk()))
	}
}

// TestSlowReader (design note 4 of tasks/05b-studio.md): a reader of a reply
// that does not read holds up neither the reply, which ends and joins the
// conversation, nor the session, which samples and asks the next question. Once
// it reads, it has every event, in order.
func TestSlowReader(t *testing.T) {
	s, ref := loadedChat(t, chatRecipe())
	read, answer := make(chan struct{}), make(chan error, 1)
	var got []Event
	go func() {
		answer <- s.Say(t.Context(), "aa b", longSeed, plainTop(), func(e Event) {
			<-read
			got = append(got, e)
		})
	}()
	for deadline := time.Now().Add(timeout); len(s.Talk()) < 2; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("no reply after %v: %s", timeout, s.Status().State)
		}
	}
	ref.ask(t, "aa b")
	want := ref.reply(longSeed, plainTop(), 0)
	if _, err := s.Sample(Ours, "b", 5, 1, nil); err != nil {
		t.Errorf("a sample beside a reader that does not read: %v", err)
	}
	var next []Event
	if err := s.Say(t.Context(), "b", 1, nil, collect(t, s, &next)); err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("the reader has read %d events", len(got))
	}
	close(read)
	if err := <-answer; err != nil || told(t, got) != told(t, want) {
		t.Errorf("the reader, %v, reads\n%swant\n%s", err, told(t, got), told(t, want))
	}
	ref.ask(t, "b")
	ref.same(t, "the next question", s, next, ref.reply(1, nil, 0))
}

// TestReplyNotFinite (D7): a model whose logits are not finite gives a reply of
// a start and an error, and no error of Say; the session is Done, with the
// message in Err, and the question waits in the conversation. Once the weights
// are right again, Again draws its first reply, and another question takes its
// place.
func TestReplyNotFinite(t *testing.T) {
	s, ref := loadedChat(t, chatRecipe())
	s.mu.Lock()
	m := s.m // the owner is idle while Done
	s.mu.Unlock()
	w := m.run.Model.Params()[0].W.Data
	good := slices.Clone(w)
	poison := func() {
		for i := range w {
			w[i] = float32(math.NaN())
		}
		m.talk.cache.Reset()
	}
	heal := func() {
		copy(w, good)
		m.talk.cache.Reset()
	}
	fails := func(name string, ask func(emit func(Event)) error) {
		t.Helper()
		var got []Event
		if err := ask(collect(t, s, &got)); err != nil || len(got) != 2 {
			t.Fatalf("%s = %v with %d events, want a start and an error", name, err, len(got))
		}
		failed, ok := got[1].(ReplyError)
		st := s.Status()
		if _, start := got[0].(ReplyStart); !start || !ok || !strings.Contains(failed.Error, "a reply: ") || st.Err != failed.Error || st.State != Done {
			t.Errorf("%s: %swith Err %q, %s; want a start, an error, the same in Err, and done", name, told(t, got), st.Err, st.State)
		}
		if got := untimed(t, s.Talk()); got != untimed(t, ref.turns) {
			t.Errorf("%s: the conversation %s, want the question waiting, %s", name, got, untimed(t, ref.turns))
		}
	}
	say := func(q string) func(emit func(Event)) error {
		return func(emit func(Event)) error { return s.Say(t.Context(), q, 1, nil, emit) }
	}
	again := func(emit func(Event)) error { return s.Again(t.Context(), 2, nil, emit) }

	poison()
	ref.ask(t, "aa b")
	fails("a question", say("aa b"))
	ref.ask(t, "b")
	fails("another in its place", say("b"))
	fails("again", again)
	heal()
	ref.ran = nil
	var got []Event
	if err := again(collect(t, s, &got)); err != nil {
		t.Fatal(err)
	}
	ref.same(t, "again with the weights right", s, got, ref.reply(2, nil, 0))
	if st := s.Status(); st.Err != "" {
		t.Errorf("Err %q after a reply", st.Err)
	}
	poison()
	ref.again(t)
	fails("again after a reply", again)
}

// noTalk fails t unless s holds no conversation, and refuses each action of one,
// a, by its state, with a message that has a+want, and through HTTP with a 409.
func noTalk(t *testing.T, s *Session, want string) {
	t.Helper()
	if st := s.Status(); len(s.Talk()) != 0 || st.Chat || st.Said != 0 {
		t.Errorf("%d turns, conversation %v, change %d; want none", len(s.Talk()), st.Chat, st.Said)
	}
	srv := serve(t, s)
	none := func(Event) { t.Errorf("an event of a question refused, %q", want) }
	for _, a := range []struct {
		name, body string
		do         func() error
	}{
		{"say", `{"text":"b"}`, func() error { return s.Say(t.Context(), "b", 1, nil, none) }},
		{"again", "{}", func() error { return s.Again(t.Context(), 1, nil, none) }},
		{"new", "", s.NewTalk},
	} {
		if err := a.do(); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), a.name+want) {
			t.Errorf("%s = %v, want ErrState: %q", a.name, err, a.name+want)
		}
		if code, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/chat/"+a.name, a.body); err != nil || code != 409 || !strings.Contains(body, a.name+want) {
			t.Errorf("POST %s = %d %s (%v), want 409 with %q", a.name, code, body, err, a.name+want)
		}
	}
}

// TestTalkEnds (D1): a conversation is of its model: Load, of the same
// checkpoint too, and Build leave none of its turns, and a model built, or a
// chat model that diverged, holds none.
func TestTalkEnds(t *testing.T) {
	s, _ := loadedChat(t, chatRecipe())
	say := func() error { return s.Say(t.Context(), "aa b", 1, nil, func(Event) {}) }
	if err := say(); err != nil {
		t.Fatal(err)
	}
	if err := s.Load("chat"); err != nil {
		t.Fatal(err)
	}
	if st := s.Status(); len(s.Talk()) != 0 || !st.Chat || st.Said != 0 || st.Built != 2 {
		t.Errorf("loaded again: %d turns, conversation %v, change %d of model %d; want one of no turns, model 2", len(s.Talk()), st.Chat, st.Said, st.Built)
	}
	if err := say(); err != nil {
		t.Fatal(err)
	}

	s.mu.Lock()
	m := s.m // the owner is idle while Done
	s.mu.Unlock()
	st := *m.saved
	st.Log = slices.Clone(st.Log)
	st.Log[len(st.Log)-1].Val = math.NaN()
	if err := m.run.WriteCheckpoint(s.path("nan"), st); err != nil {
		t.Fatal(err)
	}
	if err := s.Load("nan"); err != nil {
		t.Fatal(err)
	}
	noTalk(t, s, ": the model diverged at step 40")
}

// TestTalkBuilt: a session without a model holds no conversation; and a Build in
// the place of a chat model ends its conversation, and the model built, which is
// no chat model, holds none, in any of its states.
func TestTalkBuilt(t *testing.T) {
	noTalk(t, newSession(t, t.TempDir()), " while empty (")

	s, _ := loadedChat(t, chatRecipe())
	if err := s.Say(t.Context(), "aa b", 1, nil, func(Event) {}); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(s.dataDir, os.DirFS(testutil.CorpusDir(t, abText))); err != nil {
		t.Fatal(err)
	}
	if err := s.Build(small()); err != nil {
		t.Fatal(err)
	}
	noTalk(t, s, " while ready (")
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	noTalk(t, s, ": the model is no chat model; load the checkpoint of one trained on the chat corpus oasst")
}

// TestTalkModels (D1): every model trained on the chat corpus talks, not a whole
// fine-tune of GPT-2 alone, which TestSay asks: one by LoRA, its adapters beside
// the weights, unmerged, as it samples in the studio; and a GPT of its own init,
// which is not GPT-2, and whose status says so to the page.
func TestTalkModels(t *testing.T) {
	lora, own := chatRecipe(), chatRecipe()
	lora.LoRA = 4
	own.Base = ""
	for name, r := range map[string]recipe.Recipe{"LoRA": lora, "its own init": own} {
		t.Run(name, func(t *testing.T) {
			s, ref := loadedChat(t, r)
			if st := s.Status(); !st.Chat || st.Recipe.Base != r.Base || st.Recipe.LoRA != r.LoRA {
				t.Errorf("the status has chat %t, base %q and lora %d, want a chat model of base %q and lora %d",
					st.Chat, st.Recipe.Base, st.Recipe.LoRA, r.Base, r.LoRA)
			}
			for i, q := range []string{"aa b", "b", "c c"} {
				var got []Event
				if err := s.Say(t.Context(), q, uint64(i+1), plainTop(), collect(t, s, &got)); err != nil {
					t.Fatal(err)
				}
				ref.ask(t, q)
				ref.same(t, q, s, got, ref.reply(uint64(i+1), plainTop(), 0))
			}
		})
	}
}

// TestTalkRoutes: the conversation's routes with their codes: 409 for what the
// state does not allow, 400 for a question or a sampler that is refused, which
// change nothing, each an {"error"} in JSON; and a reply as a stream of events
// whose data is the JSON of Say's, by the sampler and the seed of the body, those
// left out plain sampling's and 0.
func TestTalkRoutes(t *testing.T) {
	s, ref := loadedChat(t, chatRecipe())
	srv := serve(t, s)
	long := strings.Repeat("aa ", 30)
	refusals := func(name string, rows [][3]string, code int) {
		t.Helper()
		before, said := untimed(t, s.Talk()), s.Status().Said
		for _, q := range rows {
			got, typ, body, err := request(srv.Client(), "POST", srv.URL+"/api/chat/"+q[0], q[1])
			if err != nil || got != code || typ != "application/json" || !strings.HasPrefix(body, `{"error":"`) || !strings.Contains(body, q[2]) {
				t.Errorf("%s: %s %.60s = %d %s %q (%v), want %d with %q", name, q[0], q[1], got, typ, body, err, code, q[2])
			}
		}
		if after := untimed(t, s.Talk()); after != before || s.Status().Said != said {
			t.Errorf("%s: the refusals changed the conversation, %s, to %s", name, before, after)
		}
	}
	bad := [][3]string{
		{"say", `{}`, "the question is blank"},
		{"say", `{"text":" \n"}`, "the question is blank"},
		{"say", jsonOf(t, map[string]string{"text": long}), "the question has 60 tokens, and the window leaves it at most 16"},
		{"say", jsonOf(t, map[string]string{"text": strings.Repeat("a", maxPrompt+1)}), "say: a question of 10001 characters, want at most 10000"},
		{"say", jsonOf(t, map[string]string{"text": strings.Repeat("a", maxPrompt)}), "and the window leaves it at most 16"},
		{"say", `{"text":"b","topp":0}`, "studio: say: topp = 0, want 0 \\u003c p ≤ 1"},
		{"say", `{"text":"b","temp":-1}`, "studio: say: temp = -1"},
		{"say", `{"prompt":"b"}`, `unknown field \"prompt\"`},
		{"say", `{"text":"b","seed":-1}`, "cannot unmarshal number -1"},
		{"say", "", "the request's body: EOF"},
		{"again", `{"text":"b"}`, `unknown field \"text\"`},
		{"again", "", "the request's body: EOF"},
	}
	refusals("before a question", bad, 400)
	refusals("before a question", [][3]string{{"again", "{}", "again: nothing was asked yet"}}, 409)

	for _, q := range []struct {
		path, body, text string // text "": again
		seed             uint64
		sp               *nn.Sampler
	}{
		{"say", `{"text":"aa b","seed":5,"temp":1.5,"topk":50,"topp":0.95}`, "aa b", 5, &nn.Sampler{Temp: 1.5, TopK: 50, TopP: 0.95}},
		{"again", `{"seed":6,"temp":0}`, "", 6, &nn.Sampler{TopP: 1}},
		{"say", `{"text":"<|end|> & \n\"b\""}`, "<|end|> & \n\"b\"", 0, nil},
		{"again", `{}`, "", 0, nil},
	} {
		if q.text == "" {
			ref.again(t)
		} else {
			ref.ask(t, q.text)
		}
		want := ref.reply(q.seed, q.sp, 0)
		code, typ, body, err := request(srv.Client(), "POST", srv.URL+"/api/chat/"+q.path, q.body)
		if err != nil || code != 200 || typ != "text/event-stream" {
			t.Fatalf("%s %s = %d %s (%v)", q.path, q.body, code, typ, err)
		}
		end := ReplyEnd{s.Talk()[len(ref.turns)-1]} // with its times
		want[len(want)-1] = end
		var stream strings.Builder
		for _, e := range want {
			fmt.Fprintf(&stream, "event: %s\ndata: %s\n\n", e.event(), jsonOf(t, e))
		}
		if body != stream.String() {
			t.Errorf("%s %s: the stream\n%s\nwant\n%s", q.path, q.body, body, &stream)
		}
		ref.same(t, q.path+" "+q.body, s, want, want)
	}
	refusals("after them", bad, 400)

	code, typ, body, err := request(srv.Client(), "GET", srv.URL+"/api/chat", "")
	if err != nil || code != 200 || typ != "application/json" || body != `{"turns":`+jsonOf(t, s.Talk())+"}\n" {
		t.Errorf("GET /api/chat = %d %s %s (%v), want the turns", code, typ, body, err)
	}
	for _, q := range [][2]string{{"stop", `"said":8`}, {"new", `"chat":true,"said":9`}} {
		code, typ, body, err := request(srv.Client(), "POST", srv.URL+"/api/chat/"+q[0], "")
		if err != nil || code != 200 || typ != "application/json" || !strings.Contains(body, q[1]) {
			t.Errorf("%s = %d %s %s (%v), want the status with %s", q[0], code, typ, body, err, q[1])
		}
	}
	if _, _, body, _ := request(srv.Client(), "GET", srv.URL+"/api/chat", ""); body != `{"turns":[]}`+"\n" {
		t.Errorf("GET /api/chat after new = %s, want no turns", body)
	}
}

// TestEventJSON: the names and the JSON of the four events, and of a turn of
// each role, under the keys that the page reads.
func TestEventJSON(t *testing.T) {
	read := Reading{New: 7, Held: 20, Dropped: 2}
	for _, tt := range []struct {
		e          Event
		name, json string
	}{
		{ReplyStart{read}, "start", `{"new":7,"held":20,"dropped":2}`},
		{ReplyText{"ż\n"}, "text", `{"text":"ż\n"}`},
		{ReplyEnd{Turn{Role: "assistant", Text: "ż", Tokens: 2, Reply: &Reply{Reading: read, Seed: 3, End: "open", First: 0.0625, PerSec: 51.5}}}, "end",
			`{"role":"assistant","text":"ż","tokens":2,"reply":{"new":7,"held":20,"dropped":2,"seed":3,"end":"open","first":0.0625,"perSec":51.5}}`},
		{ReplyError{"no"}, "error", `{"error":"no"}`},
	} {
		if got := jsonOf(t, tt.e); tt.e.event() != tt.name || got != tt.json {
			t.Errorf("%s %s, want %s %s", tt.e.event(), got, tt.name, tt.json)
		}
	}
	if got := jsonOf(t, Turn{Role: "user", Text: "b", Tokens: 1}); got != `{"role":"user","text":"b","tokens":1}` {
		t.Errorf("a question is %s", got)
	}
}

// TestReplyOverHTTP (D7): through a real server, the reply's first text comes to
// its client while the reply is drawn, not at its end; a POST of /api/chat/stop
// ends the reply of another request, whose stream ends with the reply halted;
// and a client that goes away ends its own.
func TestReplyOverHTTP(t *testing.T) {
	for _, name := range []string{"stop", "the client gone"} {
		t.Run(name, func(t *testing.T) {
			s, _ := loadedChat(t, chatRecipe())
			ctx, leave := context.WithCancel(t.Context())
			defer leave()
			ended := make(chan struct{}) // the request, for the server
			came := make(chan struct{})  // the first text, to the client
			var stream strings.Builder
			release, answer := midReply(t, s, ctx, func(hook context.Context) error {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					context.AfterFunc(r.Context(), func() { close(ended) })
					// the request's own context, with midReply's hook
					Handler(s).ServeHTTP(w, r.WithContext(&hooked{Context: r.Context(), f: func() { hook.Err() }}))
				}))
				defer srv.Close() // which waits for the handler
				body := fmt.Sprintf(`{"text":"aa b","seed":%d,"topp":0.95}`, longSeed)
				req, err := http.NewRequestWithContext(ctx, "POST", srv.URL+"/api/chat/say", strings.NewReader(body))
				if err != nil {
					return err
				}
				req.Header.Set("Content-Type", "application/json")
				res, err := srv.Client().Do(req)
				if err != nil {
					return err
				}
				defer res.Body.Close()
				sc := bufio.NewScanner(io.TeeReader(res.Body, &stream))
				for _, want := range []string{"start", "text"} {
					if name, data, err := nextEvent(sc); err != nil || name != want {
						return fmt.Errorf("an event %q of %s (%v), want %s", name, data, err, want)
					}
				}
				close(came)
				_, err = io.Copy(&stream, res.Body)
				return err
			})
			select {
			case <-came:
			case <-time.After(timeout):
				t.Error("the reply is held after its first id, and its client has no text yet")
			}
			var want error
			if name == "stop" {
				srv := serve(t, s)
				if code, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/chat/stop", ""); err != nil || code != 200 || !strings.Contains(body, `"state":"replying"`) {
					t.Errorf("stop = %d %s (%v), want the status, still replying", code, body, err)
				}
			} else {
				want = context.Canceled
				leave()
				select {
				case <-ended:
				case <-time.After(timeout):
					t.Fatal("the server does not see that its client has gone")
				}
			}
			release()
			if err := <-answer; !errors.Is(err, want) {
				t.Fatalf("the client ends with %v, want %v", err, want)
			}
			turns := s.Talk()
			if len(turns) != 2 || turns[1].Reply.End != "halted" || turns[1].Tokens > longReply/2 {
				t.Fatalf("the conversation %s, want a reply halted soon after its first id", untimed(t, turns))
			}
			if end := "event: end\ndata: " + jsonOf(t, turns[1]) + "\n\n"; want == nil && !strings.HasSuffix(stream.String(), end) {
				t.Errorf("the stream %q, want it to end with the reply halted, %q", &stream, end)
			}
		})
	}
}

// TestTalkRace is done-when 4 under go test -race: for a second 6 goroutines ask,
// ask again, stop, begin anew, sample, score, load, and read the conversation in
// a random order, half of the questions by callers that leave in the middle,
// while 2 more follow the events through HTTP. Every action is done or refused by
// the state, every status is consistent, and every conversation that is read has
// its turns in order, each reply with what is known of it. So that the test is
// not one of refusals, a few replies have ended by themselves, and a few were
// halted. It runs on two processors at least: on one, the owner draws a whole
// reply of so small a model before any caller runs.
func TestTalkRace(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(max(2, runtime.GOMAXPROCS(0))))
	s, _ := loadedChat(t, chatRecipe())
	srv := serve(t, s)
	var whole, halted, events atomic.Int64
	start := time.Now()
	running := func() bool {
		took := time.Since(start)
		return took < time.Second || took < 30*time.Second && (whole.Load() < 3 || halted.Load() < 3)
	}
	read := func(turns []Turn) error {
		for i, turn := range turns {
			if want := []string{"user", "assistant"}[i%2]; turn.Role != want || (turn.Reply != nil) != (want == "assistant") || want == "user" && turn.Tokens == 0 {
				return fmt.Errorf("turn %d of %s, want a %s's", i, jsonOf(t, turns), want)
			}
		}
		return nil
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var clients, followers sync.WaitGroup
	for g := range 6 {
		clients.Go(func() {
			rng := tensor.NewRNG(uint64(g))
			for running() {
				var err error
				ask := func(ctx context.Context, emit func(Event)) error {
					if rng.IntN(3) == 0 {
						return s.Again(ctx, uint64(rng.IntN(100)), nil, emit)
					}
					return s.Say(ctx, []string{"aa b", "b", "c c"}[rng.IntN(3)], uint64(rng.IntN(100)), nil, emit)
				}
				switch rng.IntN(9) {
				case 0, 1:
					ctx, leave := context.WithCancel(ctx)
					left := rng.IntN(2) == 0
					err = ask(ctx, func(e Event) {
						if left {
							leave()
						}
						if end, ok := e.(ReplyEnd); ok && end.Reply.End == "halted" {
							halted.Add(1)
						} else if ok {
							whole.Add(1)
						}
					})
					leave()
				case 2:
					time.Sleep(time.Duration(rng.IntN(1000)) * time.Microsecond)
					s.StopReply()
				case 3:
					if rng.IntN(4) == 0 {
						err = s.NewTalk()
					}
				case 4:
					_, err = s.Sample(Ours, "b", 1+rng.IntN(20), 1, nil)
				case 5:
					_, err = s.Score([]Source{Ours, GPT2}[rng.IntN(2)], "aa b")
				case 6:
					err = read(s.Talk())
				case 7:
					err = consistent(s.Status())
				case 8:
					if rng.IntN(20) == 0 {
						err = s.Load("chat")
					}
				}
				if err != nil && !errors.Is(err, ErrState) {
					t.Error(err)
					return
				}
			}
		})
	}
	for range 2 {
		followers.Go(func() {
			sc, err := follow(ctx, srv)
			for err == nil {
				var st Status
				if st, err = nextStatus(sc); err == nil {
					err = consistent(st)
					events.Add(1)
				}
			}
			if ctx.Err() == nil {
				t.Errorf("events: %v", err)
			}
		})
	}
	clients.Wait()
	cancel()
	followers.Wait()
	t.Logf("%d replies whole, %d halted, %d events", whole.Load(), halted.Load(), events.Load())
	if whole.Load() < 3 || halted.Load() < 3 || events.Load() == 0 {
		t.Error("want a few of each")
	}
}
