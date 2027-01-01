package chat

import (
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
)

// A conversation with a chat model (D2, D4 and D5 of tasks/13-conversation.md):
// its turns as the ids that the model read and wrote, the prompt of the next
// reply, cut to whole exchanges that fit the window, and the reply, streamed as
// text until it ends, is halted, or has no more room.

// Limits is what a Talk leaves of its turns in a prompt (D4 and derivation 3 of
// tasks/13-conversation.md): how much room for the reply, and how many
// exchanges, a question and its reply each, before the new question. Two
// numbers bound the room, since a question that follows another is often about
// its reply: the last exchange may take room that an older one may not.
type Limits struct {
	T    int // the model's window
	Room int // R: the least room, in ids, that a prompt leaves its reply
	Last int // R₁ ≤ R: the least that it leaves behind the last exchange alone
	Most int // K ≥ 1: the most exchanges before the question
}

// LimitsOf returns the Limits of a conversation with a model of a window of t
// ids, those of every program that holds one (D4 of tasks/13-conversation.md):
// R = 3t/8 and R₁ = t/4, rounded down, 384 and 256 ids at GPT-2's t = 1,024,
// where a question has at most 636; and K = 5, the longest history that D9's
// measurement weighed: on phase 12's model four unrelated exchanges cost a
// reply 7% of what the exchange before its question is worth (step 4 there).
// NewTalk takes them from t = 7 on, where a question of one id fits.
func LimitsOf(t int) Limits {
	return Limits{T: t, Room: 3 * t / 8, Last: t / 4, Most: 5}
}

// frame is the template's tokens around an exchange, <|user|> q <|end|>
// <|assistant|> a <|end|>, and as many around a question alone in a prompt,
// <|endoftext|> <|user|> q <|end|> <|assistant|>.
const frame = 4

// question returns the most ids of a question that leaves R ids of room with
// nothing before it, T − R − 4.
func (l Limits) question() int { return l.T - l.Room - frame }

// Said is a turn of a Talk, with its ids: those that the model read, or drew
// (D2 of tasks/13-conversation.md). A reply's text may encode to other ids
// than the ones drawn (derivation 4 there), so the ids are kept and never made
// again from the text. None of them is one of the template's four tokens.
type Said struct {
	Turn          // who, and the text: a user's as asked, a reply's the characters of its ids, with U+FFFD for bytes that make none
	IDs  []uint16 // the ids of the text, not to be changed
	End  Stop     // how a reply ended; Open for a user's turn
}

// Talk is a conversation: a question, its reply, and so on by turns, the last
// one a reply or a question that waits for one. It knows nothing of the model
// but the ids that a Generator draws, so it runs on a gpt.Model, or on a
// gpt.Cache, which keeps what the last prompt and this one share.
//
// A Talk is not for two goroutines at once, and while a Reply is ranged over,
// its caller changes the turns by no other call: Ask, Again or another Reply.
type Talk struct {
	tmpl   *Template
	limits Limits
	turns  []Said // User and Assistant by turns, User first
}

// NewTalk returns a conversation of no turns in the template t, within l.
//
// Panics unless 1 ≤ R₁ ≤ R, K ≥ 1, and a question of one id fits:
// T − R − 4 ≥ 1.
func NewTalk(t *Template, l Limits) *Talk {
	if l.Last < 1 || l.Last > l.Room || l.Most < 1 || l.question() < 1 {
		panic(fmt.Sprintf("chat: NewTalk: %+v, want 1 ≤ Last ≤ Room ≤ T − %d and Most ≥ 1", l, frame+1))
	}
	return &Talk{tmpl: t, limits: l}
}

// Turns returns the turns so far, in a slice of its own, which no later call
// changes.
func (k *Talk) Turns() []Said { return slices.Clone(k.turns) }

// waits reports whether the last turn is a question without its reply.
func (k *Talk) waits() bool { return len(k.turns)%2 == 1 }

// Ask adds the user's turn text, encoded once, alone. It takes the place of a
// question that still waits for its reply.
//
// Errors, which leave the conversation as it was (D4 of
// tasks/13-conversation.md): text is blank; or it has more than T − R − 4 ids,
// so that even alone it would leave its reply less than R of room. A question
// is never cut.
func (k *Talk) Ask(text string) error {
	if strings.TrimSpace(text) == "" {
		return errors.New("chat: Ask: the question is blank")
	}
	ids := encode(k.tmpl.tok, text)
	if most := k.limits.question(); len(ids) > most {
		return fmt.Errorf("chat: Ask: the question has %d tokens, and the window leaves it at most %d", len(ids), most)
	}
	if k.waits() {
		k.turns = k.turns[:len(k.turns)-1]
	}
	k.turns = append(k.turns, Said{Turn: Turn{User, text}, IDs: ids})
	return nil
}

// Again forgets the last reply, so that its question waits for another. A
// question that waits already, one whose reply panicked, goes on waiting.
//
// Errors: nothing was asked yet.
func (k *Talk) Again() error {
	if len(k.turns) == 0 {
		return errors.New("chat: Again: nothing was asked yet")
	}
	if !k.waits() {
		k.turns = k.turns[:len(k.turns)-1]
	}
	return nil
}

// Prompt returns the ids that the reply to the question that waits continues,
// and how many of the oldest turns they leave out: the last exchanges, whole,
// the question, and <|assistant|> (D4 and derivation 3 of
// tasks/13-conversation.md). With k exchanges the prompt has
//
//	n_k = 1 + Σ_j (q_j + a_j + 4) + (q + 3)
//
// ids, and it keeps the largest k ≤ K for which n_k ≤ T − R; or the last
// exchange alone, k = 1, if only n_1 ≤ T − R₁; or none.
//
// Contract:
//   - ids are the template's of Turns()[dropped:], each turn by the ids kept,
//     then <|assistant|>: without that last id they decode (Template.Decode),
//     each reply closed by an <|end|>, whether the model drew it or not
//   - dropped is even, so a reply is never read without its question
//   - T − len(ids), the room of the reply, is at least R, or R₁ if one
//     exchange is kept
//   - on a first question, ids are Template.Prompt's, as cmd/sample -chat asks
//
// Panics if no question waits.
func (k *Talk) Prompt() (ids []uint16, dropped int) {
	if !k.waits() {
		panic("chat: Talk: no question waits for a reply (Ask)")
	}
	from := len(k.turns) - 1 // the first turn kept: the question, and then the exchanges before it, the last first
	n, room := frame+len(k.turns[from].IDs), k.limits.Last
	for range min(k.limits.Most, from/2) {
		n += frame + len(k.turns[from-2].IDs) + len(k.turns[from-1].IDs)
		if n > k.limits.T-room {
			break
		}
		from, room = from-2, k.limits.Room
	}
	ids = []uint16{k.tmpl.eot}
	for _, s := range k.turns[from:] {
		ids = k.tmpl.appendTurn(ids, s.Role, s.IDs)
	}
	return append(ids, k.tmpl.assistant), from
}

// Reply draws the reply to the question that waits, from g's Generate after
// Prompt with rng and s, when it is ranged over, and adds it to the turns when
// the range ends. It yields once an id drawn, the text that the id completes:
// whole characters, and "" for an id that completes none (tokenizer.Partial).
// The reply ends (D5 of tasks/13-conversation.md):
//
//	EndOfTurn  at <|end|>, its own end
//	EndOfText  at <|endoftext|>, which has no place in a turn
//	RoleToken  at <|user|> or <|assistant|>, which have none either
//	Open       when its ids fill the room, T − len(Prompt), so that it never
//	           runs past the window
//	Halted     at the id after which the caller stops ranging
//
// The token that ends a reply is none of its ids.
//
// Contract:
//   - the ids kept are those drawn, in order
//   - the texts yielded, joined, are the text kept, strings.ToValidUTF8 of the
//     ids decoded, with "�". Those of a reply halted inside a character lack
//     the last "�", which stands for the bytes of it that came
//   - a reply takes one value of rng an id, the token that ends it included,
//     and nothing is drawn after it. One that EndOfTurn or Open ended is
//     Draw's after the same prompt, at n = T − len(Prompt)
//   - a caller that stops at the id that ended the reply halts nothing
//   - a panic, of g or of the caller, adds no turn, and the question still
//     waits
//
// Panics, when it is ranged over, if no question waits, as Generate does, or if
// g draws an id outside the tokenizer's V.
func (k *Talk) Reply(g Generator, rng *tensor.RNG, s *nn.Sampler) iter.Seq[string] {
	return func(yield func(string) bool) {
		prompt, _ := k.Prompt()
		room := k.limits.T - len(prompt)
		var (
			ids  []uint16
			stop Stop
			text tokenizer.Partial
		)
		for id := range g.Generate(rng, prompt, s) {
			var piece string
			if stop = k.tmpl.stopAt(id); stop == Open {
				ids = append(ids, id)
				piece = text.Add(k.text(id))
			}
			if stop != Open || len(ids) == room {
				yield(piece + text.End())
				break
			}
			if !yield(piece) {
				stop = Halted
				break
			}
		}
		whole := strings.ToValidUTF8(k.text(ids...), "�")
		k.turns = append(k.turns, Said{Turn{Assistant, whole}, ids, stop})
	}
}

// text returns the bytes of ids, drawn by a generator. Panics if one is outside
// the tokenizer's V.
func (k *Talk) text(ids ...uint16) string {
	s, err := k.tmpl.tok.Decode(dataset.Ints(ids))
	if err != nil {
		panic("chat: Talk.Reply: " + err.Error())
	}
	return s
}

// stopAt returns how a reply ends at id, one of the template's four tokens, or
// Open if id is text, and the reply goes on (D5 of tasks/13-conversation.md).
// None of the four has a place inside a turn, and Decode refuses them there.
func (t *Template) stopAt(id uint16) Stop {
	switch id {
	case t.end:
		return EndOfTurn
	case t.eot:
		return EndOfText
	case t.user, t.assistant:
		return RoleToken
	}
	return Open
}
