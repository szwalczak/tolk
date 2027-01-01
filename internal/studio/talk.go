package studio

import (
	"context"
	"errors"
	"fmt"
	"time"
	"unicode/utf8"

	"tolk/internal/chat"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// The conversation of a session with its chat model (D1, D2, D6 and D7 of
// tasks/13-conversation.md). Load opens it with a chat model, and it ends with
// the model. Say asks, Again asks the last question once more, and each streams
// its reply as Events while the owner draws it, in the state Replying, which
// refuses every other use of a model. StopReply, Close, or the end of the
// caller's context ends the reply at the id that is being drawn. The ids stay
// in the owner's chat.Talk; what the page reads are the Turns published from it.

// Reading is what the model read before a reply: the ids of its prompt, those
// that had to run and those that the cache held from the turns before, and the
// turns that no longer fit the window, or are past the most exchanges that a
// prompt has (chat.Talk.Prompt): the oldest Dropped turns of the conversation.
type Reading struct {
	New     int `json:"new"`
	Held    int `json:"held"`
	Dropped int `json:"dropped"`
}

// Reply is what the session knows of a reply that its chat.Said does not: what
// the model read, the seed it drew with (D6), and its times, beside how it
// ended.
type Reply struct {
	Reading
	Seed   uint64  `json:"seed"`
	End    string  `json:"end"`    // chat.Stop's name: "end of turn", "end of text", "role token", "open" or "halted"
	First  float64 `json:"first"`  // the seconds to its first id: the prompt's new ids, and one draw
	PerSec float64 `json:"perSec"` // the ids a second after the first, the one that ended it included; 0 if no other came, or the clock did not move
}

// Turn is a turn of the conversation as the page shows it: chat.Said with the
// count of its ids in their place, since they have none in the page (D2).
type Turn struct {
	Role   string `json:"role"` // chat.Role's name: "user" or "assistant"
	Text   string `json:"text"`
	Tokens int    `json:"tokens"`          // the ids of Text
	Reply  *Reply `json:"reply,omitempty"` // nil for a user's turn
}

// Event is one event of the stream of a reply (D7): a ReplyStart; then the
// ReplyTexts; and last a ReplyEnd, or a ReplyError.
type Event interface {
	event() string // its name in the stream of the API: "start", "text", "end" or "error"
}

type (
	// ReplyStart comes before the first id is drawn.
	ReplyStart struct{ Reading }
	// ReplyText is the whole characters that an id completed, never none: the
	// texts in a row are the reply's, as chat.Talk.Reply yields it.
	ReplyText struct {
		Text string `json:"text"`
	}
	// ReplyEnd is the reply as the conversation keeps it.
	ReplyEnd struct{ Turn }
	// ReplyError says why there is no reply: the model's logits are not finite.
	// The question waits.
	ReplyError struct {
		Error string `json:"error"`
	}
)

func (ReplyStart) event() string { return "start" }
func (ReplyText) event() string  { return "text" }
func (ReplyEnd) event() string   { return "end" }
func (ReplyError) event() string { return "error" }

// talk is the conversation that a session holds with its chat model. Its first
// three fields are the owner's alone. The others the owner writes under the
// session's mutex.
type talk struct {
	said    *chat.Talk
	cache   *gpt.Cache // of the model, whose weights never change here: a fine-tune neither trains nor resumes (D1, D3)
	replies []*Reply   // of the replies of said, in order

	turns   []Turn // said's, with the replies
	changes int    // Status.Said
	halt    func() // ends the reply that is being drawn; of the last one, once none is
}

// newTalk returns a conversation of no turns with m, a chat model that has not
// diverged. It makes the cache, and with it the head's copy Hᵀ, so that the
// first reply does not wait for it (D3).
func newTalk(m *model) *talk {
	return &talk{said: noTurns(m), cache: m.run.Model.(*gpt.Model).NewCache()} // a chat model is a GPT
}

// noTurns returns a chat.Talk of no turns in the template of m, a chat model,
// within the limits of its window.
func noTurns(m *model) *chat.Talk {
	return chat.NewTalk(m.corpus.Chat.Template, chat.LimitsOf(m.recipe.Context))
}

// publish makes turns of the conversation as it is now, which has changed, with
// the session's mutex held. It forgets what it knew of the replies that Again or
// NewTalk has taken back.
func (k *talk) publish() {
	said := k.said.Turns()
	k.replies = k.replies[:len(said)/2] // a question, its reply, and so on
	k.turns = make([]Turn, len(said))
	for i, t := range said {
		k.turns[i] = Turn{Role: t.Role.String(), Text: t.Text, Tokens: len(t.IDs)}
		if t.Role == chat.Assistant {
			k.turns[i].Reply = k.replies[i/2]
		}
	}
	k.changes++
}

// allowsTalk returns nil if m can take a, an action of the conversation, say,
// again or fresh, and otherwise an error wrapping ErrState that says why: m is
// no chat model (D1), it has diverged, or nothing was asked that again could
// ask. The session's mutex is held.
func (m *model) allowsTalk(a action) error {
	switch {
	case m.corpus.Chat == nil:
		return fmt.Errorf("%w: %s: the model is no chat model; load the checkpoint of a fine-tune on the chat corpus %s (D1 of tasks/13-conversation.md)",
			ErrState, a, chat.OASST)
	case m.diverged:
		return fmt.Errorf("%w: %s: the model diverged at step %d", ErrState, a, m.step())
	case a == again && len(m.talk.turns) == 0:
		return fmt.Errorf("%w: again: nothing was asked yet", ErrState)
	}
	return nil
}

// Say asks text, the user's turn, in the session's conversation, and draws the
// reply by the sampler sp, nil for plain sampling, with a generator of its own
// of seed (D6), through the cache that the conversation keeps. It gives emit
// the events of the reply, in the caller's goroutine, and returns after the
// last. It is allowed while Done, for a chat model that has not diverged, and
// the session is Replying from the question to the end of the reply, when it is
// Done again, before the last event.
//
// Contract:
//   - an error means that nothing was asked and no event emitted, and the
//     conversation is as it was: sp fails nn.Sampler.Check, text is of more than
//     10,000 characters, chat.Talk.Ask refuses it, blank or too long for the
//     window, or ctx ended before the owner took the question; or an error
//     wrapping ErrState
//   - once asked, a reply that fails is no error of Say's but a ReplyError, and
//     Status.Err
//   - the end of ctx, StopReply and Close end the reply at the id that is being
//     drawn, as chat.Halted, and the turn keeps what was drawn
//   - the owner never waits for emit: a slow reader holds up no reply and no
//     other action
//   - the question stands in Talk before the first event, and the reply before
//     the last
func (s *Session) Say(ctx context.Context, text string, seed uint64, sp *nn.Sampler, emit func(Event)) error {
	return s.converse(ctx, say, seed, sp, emit, func(k *chat.Talk) error {
		if n := utf8.RuneCountInString(text); n > maxPrompt {
			return fmt.Errorf("studio: say: a question of %d characters, want at most %d", n, maxPrompt)
		}
		return k.Ask(text)
	})
}

// Again forgets the last reply and draws another to its question, or the first
// to a question that a ReplyError left waiting. It is Say but for the question,
// and refuses a conversation of no turns with an error wrapping ErrState.
func (s *Session) Again(ctx context.Context, seed uint64, sp *nn.Sampler, emit func(Event)) error {
	return s.converse(ctx, again, seed, sp, emit, (*chat.Talk).Again)
}

// converse is Say and Again, a, whose ask leaves the conversation with a
// question that waits, or returns an error and leaves it as it was.
//
// The events go through a channel with room for all of them, so that the owner
// never waits: a start, an end, and at most T − n texts after a prompt of n ids,
// of which the template's alone are four.
func (s *Session) converse(ctx context.Context, a action, seed uint64, sp *nn.Sampler, emit func(Event), ask func(*chat.Talk) error) error {
	var events chan Event
	err := s.do(a, func() (func(), error) {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("studio: %s: the request ended before its turn came: %w", a, err)
		}
		if err := sp.Check(); err != nil {
			return nil, fmt.Errorf("studio: %s: %w", a, err)
		}
		m, _ := s.current()
		if err := ask(m.talk.said); err != nil {
			return nil, err
		}
		ctx, halt := context.WithCancel(ctx)
		events = make(chan Event, m.recipe.Context)
		s.update(func() {
			s.state, m.talk.halt = Replying, halt
			m.talk.publish()
		})
		return func() {
			defer halt()
			defer close(events)
			s.drawReply(ctx, m.talk, seed, sp, events)
		}, nil
	})
	if err != nil {
		return err
	}
	for e := range events {
		if failed, ok := e.(ReplyError); ok {
			s.record(errors.New(failed.Error)) // here, after do has recorded that the question was asked
		}
		emit(e)
	}
	return nil
}

// drawReply draws the reply to the question that waits in k, in the owner, with
// its events, and leaves the session Done: with the reply among k's turns, or,
// if the logits are not finite, with its question waiting. It does so before the
// last event, whose reader may ask again at once.
func (s *Session) drawReply(ctx context.Context, k *talk, seed uint64, sp *nn.Sampler, events chan<- Event) {
	prompt, dropped := k.said.Prompt()
	held := k.cache.Held(prompt)
	r := &Reply{Reading: Reading{New: len(prompt) - held, Held: held, Dropped: dropped}, Seed: seed}
	events <- ReplyStart{r.Reading}
	if err := s.drawTexts(ctx, k, r, sp, events); err != nil {
		s.update(func() { s.state = Done })
		events <- ReplyError{err.Error()}
		return
	}
	said := k.said.Turns()
	r.End = said[len(said)-1].End.String()
	k.replies = append(k.replies, r)
	s.update(func() {
		s.state = Done
		k.publish()
	})
	events <- ReplyEnd{k.turns[len(k.turns)-1]}
}

// drawTexts draws the reply r by k's Talk and cache, sends its texts, and
// writes its times into r. Between two ids the owner serves at most one command
// (poll), which Replying refuses, so that an action that waited since before
// the question does not wait for the reply too; and it looks at ctx, whose end
// halts the reply. It returns an error wrapping ErrState, in the place of the
// one panic of chat.Talk.Reply that is left once the question and sp are
// checked: for logits that are not finite.
func (s *Session) drawTexts(ctx context.Context, k *talk, r *Reply, sp *nn.Sampler, events chan<- Event) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("%w: a reply: %v", ErrState, p)
		}
	}()
	began := time.Now()
	var first, last time.Time
	n := 0
	for text := range k.said.Reply(k.cache, tensor.NewRNG(r.Seed), sp) {
		if last = time.Now(); n == 0 {
			first = last
		}
		n++
		if text != "" {
			events <- ReplyText{text}
		}
		s.poll()
		if ctx.Err() != nil {
			break
		}
	}
	r.First = first.Sub(began).Seconds()
	if d := last.Sub(first); d > 0 {
		r.PerSec = float64(n-1) / d.Seconds()
	}
	return nil
}

// StopReply ends the reply that is being drawn at its next id, as chat.Halted
// (D7): what was drawn stays, and the session is Done once the owner has seen
// it. It does nothing unless the session is Replying, and never waits.
func (s *Session) StopReply() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopReply()
}

// stopReply is StopReply, with s.mu held.
func (s *Session) stopReply() {
	if s.state == Replying {
		s.m.talk.halt()
	}
}

// NewTalk empties the conversation (D7). It is allowed as Say is.
func (s *Session) NewTalk() error {
	return s.do(fresh, func() (func(), error) {
		m, _ := s.current()
		m.talk.said = noTurns(m)
		s.update(m.talk.publish)
		return nil, nil
	})
}

// Talk returns the turns of the session's conversation, which do not change
// later: none without a chat model. While Replying the last is the question,
// whose reply joins them when it ends. It works in every state, and once the
// session is closed.
func (s *Session) Talk() []Turn {
	s.mu.Lock()
	defer s.mu.Unlock()
	turns := []Turn{} // JSON's [], not null
	if s.m != nil && s.m.talk != nil {
		turns = append(turns, s.m.talk.turns...)
	}
	return turns
}
