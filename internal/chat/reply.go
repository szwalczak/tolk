package chat

import (
	"fmt"
	"iter"
	"slices"
	"strings"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
)

// The replies of a conversation as a model reads and writes them (D12 of
// tasks/12-finetune.md): a Format writes a conversation for a model, in the
// chat template or in the plain one of GPT-2's baseline; Score reads the
// losses of its replies, and Draw draws a reply until the format's end.

// Reply is where one reply, an Assistant's turn, lies in the ids that a Format
// writes for its conversation: Text holds the ids of its text, and End those
// of the end that the format writes after it, which stops a reply drawn.
// Bytes is the length of its text, over which its bits are counted, the same
// in every format.
type Reply struct {
	Text, End dataset.Range // indices of the conversation's ids, each range half-open
	Bytes     int
}

// Stop is how a reply drawn ended (Draw, Talk.Reply).
type Stop int

const (
	Open      Stop = iota // it did not end within the ids drawn: the window is full
	EndOfTurn             // the format's end of a turn: <|end|>, or "\nUser:" in the plain template
	EndOfText             // <|endoftext|>, which ends a reply in the plain template and in a Talk
	RoleToken             // <|user|> or <|assistant|>, which end a reply in a Talk
	Halted                // the caller of Talk.Reply stopped it
)

// String returns "open", "end of turn", "end of text", "role token" or
// "halted", and Stop(n) for any other value.
func (s Stop) String() string {
	switch s {
	case Open:
		return "open"
	case EndOfTurn:
		return "end of turn"
	case EndOfText:
		return "end of text"
	case RoleToken:
		return "role token"
	case Halted:
		return "halted"
	}
	return fmt.Sprintf("Stop(%d)", int(s))
}

// Format is how a conversation is written for a model, and how a reply that
// the model draws ends (D12 of tasks/12-finetune.md): the chat template
// (Template) and the plain one of GPT-2's baseline (Plain).
type Format interface {
	// Replies returns the ids of c as the format writes it whole, and where
	// each of its replies lies in them, in the order of its turns.
	Replies(c Conversation) ([]uint16, []Reply)
	// Prompt returns the ids that the model's next turn after c continues.
	Prompt(c Conversation) []uint16
	// Ended returns the reply of ids, the ids drawn after a Prompt: those
	// before the format's first end among them, without it, and how it ended;
	// all of ids and Open if none did.
	Ended(ids []uint16) ([]uint16, Stop)
}

// Replies returns Encode(c), and where each reply lies in it: its text, the
// ids between its <|assistant|> and its <|end|>, and its end, that <|end|>
// (D12 of tasks/12-finetune.md). So a reply's text and end are the rows of
// weight 1 of AppendWeights.
//
// Panics as Encode does.
func (t *Template) Replies(c Conversation) ([]uint16, []Reply) {
	ids := t.Encode(c)
	var rs []Reply
	i := 1 // the index of the turn's token
	for _, turn := range c {
		j := i + 1
		for !t.Special(ids[j]) { // a text gives no special id, so the first is the turn's <|end|>
			j++
		}
		if turn.Role == Assistant {
			rs = append(rs, Reply{Text: dataset.Range{Lo: i + 1, Hi: j}, End: dataset.Range{Lo: j, Hi: j + 1}, Bytes: len(turn.Text)})
		}
		i = j + 1
	}
	return ids, rs
}

// Ended returns the ids before the first <|end|> among ids, and EndOfTurn; or
// all of ids and Open if none is <|end|> (D12 of tasks/12-finetune.md). Every
// other id goes on, <|endoftext|> and the roles' tokens included: D12 draws a
// reply until <|end|> or until the window is full.
func (t *Template) Ended(ids []uint16) ([]uint16, Stop) {
	if i := slices.Index(ids, t.end); i >= 0 {
		return ids[:i], EndOfTurn
	}
	return ids, Open
}

// The plain template's labels, and the text by which a reply in it ends (D12
// of tasks/12-finetune.md).
const (
	userLabel      = "User:"
	assistantLabel = "Assistant:"
	plainEnd       = "\n" + userLabel
)

// Plain is the plain template of GPT-2's baseline (D12 of
// tasks/12-finetune.md): a conversation as a text that GPT-2 could have read
// on a web page, with no token of its own,
//
//	<|endoftext|>User: What is a prime?\nAssistant: A number with exactly two divisors.\nUser:
//
// after the <|endoftext|> that opens every text, each turn is its role's label,
// a space and its text, and a newline; the conversation ends with the label
// of the user, which a reply's end needs. A reply ends where the model writes
// plainEnd, the next user's label, or <|endoftext|>. Each of the label, the
// space with the text, and the newline is encoded alone, as Encode encodes a
// turn's text alone, so that a reply's ids are its own. A Plain never changes
// after it is made, so it is safe for concurrent use.
type Plain struct {
	tok *tokenizer.BPE
	eot uint16
}

// NewPlain returns the plain template of tok, GPT-2's tokenizer or any BPE
// with <|endoftext|>.
//
// Errors, with a nil template: tok has no <|endoftext|>, or more ids than a
// uint16 holds (dataset.MaxVocab).
func NewPlain(tok *tokenizer.BPE) (*Plain, error) {
	if tok.Size() > dataset.MaxVocab {
		return nil, fmt.Errorf("chat: NewPlain: V = %d, and a uint16 holds at most %d ids", tok.Size(), dataset.MaxVocab)
	}
	eot, ok := tok.Special(tokenizer.EndOfText)
	if !ok {
		return nil, fmt.Errorf("chat: NewPlain: the tokenizer has no special token %s", tokenizer.EndOfText)
	}
	return &Plain{tok, uint16(eot)}, nil
}

// label returns the label of role. Panics, naming turn k, unless role is User
// or Assistant.
func label(role Role, k int) string {
	switch role {
	case User:
		return userLabel
	case Assistant:
		return assistantLabel
	}
	panic(fmt.Sprintf("chat: Plain: turn %d has the role %v, want User or Assistant", k, role))
}

// write returns <|endoftext|> and the turns of c, each its label, a space and
// its text, and a newline, with where each turn's space and text lie.
func (p *Plain) write(c Conversation) (ids []uint16, texts []dataset.Range) {
	ids = []uint16{p.eot}
	for k, turn := range c {
		ids = append(ids, encode(p.tok, label(turn.Role, k))...)
		lo := len(ids)
		ids = append(ids, encode(p.tok, " "+turn.Text)...)
		texts = append(texts, dataset.Range{Lo: lo, Hi: len(ids)})
		ids = append(ids, encode(p.tok, "\n")...)
	}
	return ids, texts
}

// Replies returns the ids of c in the plain template, the user's label after
// its last turn, and where each reply lies in them: its text, the ids of the
// space and the text after its label, and its end, the newline and the next
// turn's label, which is plainEnd when the user speaks next, as OASST's turns
// alternate. The bytes of a reply are its text's, without the space, as in
// Template's.
//
// Panics if a turn's role is neither User nor Assistant.
func (p *Plain) Replies(c Conversation) ([]uint16, []Reply) {
	ids, texts := p.write(c)
	ids = append(ids, encode(p.tok, userLabel)...)
	var rs []Reply
	for k, turn := range c {
		if turn.Role != Assistant {
			continue
		}
		next := len(ids) // the end of the next turn's label: its text's start, or the end
		if k+1 < len(c) {
			next = texts[k+1].Lo
		}
		rs = append(rs, Reply{Text: texts[k], End: dataset.Range{Lo: texts[k].Hi, Hi: next}, Bytes: len(turn.Text)})
	}
	return ids, rs
}

// Prompt returns the ids of c in the plain template and the assistant's label,
// which a reply continues with a space and its text.
//
// Panics if a turn's role is neither User nor Assistant.
func (p *Plain) Prompt(c Conversation) []uint16 {
	ids, _ := p.write(c)
	return append(ids, encode(p.tok, assistantLabel)...)
}

// Ended returns the reply of ids, drawn after a Prompt, and how it ended (D12
// of tasks/12-finetune.md): at the first plainEnd in the text before any
// <|endoftext|>, the ids before the one that holds its newline, and
// EndOfTurn; else at the first <|endoftext|>, the ids before it, and
// EndOfText; else all of ids, and Open. Whitespace before the newline, in the
// same id, goes with the end.
//
// Panics if an id before the first <|endoftext|> is outside the tokenizer's
// V; the ids after it are not read.
func (p *Plain) Ended(ids []uint16) ([]uint16, Stop) {
	e := slices.Index(ids, p.eot)
	if e < 0 {
		e = len(ids)
	}
	text, err := p.tok.Decode(dataset.Ints(ids[:e]))
	if err != nil {
		panic("chat: Plain.Ended: " + err.Error())
	}
	if i := strings.Index(text, plainEnd); i >= 0 {
		n, bytes := 0, 0
		for ; ; n++ { // ids[n] holds byte i, the newline
			piece, _ := p.tok.Decode([]int{int(ids[n])}) // ids[:e] decoded
			if bytes += len(piece); bytes > i {
				return ids[:n], EndOfTurn
			}
		}
	}
	if e < len(ids) {
		return ids[:e], EndOfText
	}
	return ids, Open
}

// Cut returns the start of c that every format of fs writes in at most n ids:
// its turns up to its last reply whose Replies' ids fit n in each format. A
// user's turn after that reply goes with the rest, as Template.Fit cuts, and a
// c whose first reply does not fit gives none. With the template alone, it is
// Fit's cut of Encode(c): Cut(c, n, t) encodes to Encode(c)[:t.Fit(Encode(c),
// n)]. A window reads all of its ids but the last, so n = T + 1 cuts to a
// model's window, in every format at once, and so the formats score the same
// replies (D12).
func Cut(c Conversation, n int, fs ...Format) Conversation {
	fits := func(c Conversation) bool {
		for _, f := range fs {
			if ids, _ := f.Replies(c); len(ids) > n {
				return false
			}
		}
		return true
	}
	for k := len(c); k > 0; k-- {
		if c[k-1].Role == Assistant && fits(c[:k]) {
			return c[:k]
		}
	}
	return nil
}

// Scorer is what Score reads of a model: its shape, and the logits of chosen
// rows of windows, as gpt.Model.LogitsAt gives them. *gpt.Model is one, and
// so is the GPU's model, *gpu.Model (tasks/10b-gpu.md).
type Scorer interface {
	Shape() gpt.Config
	LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor
}

// Scored is what D12 of tasks/12-finetune.md reads of one reply on a model:
// the losses of its text's ids and of its end's, each summed in the order of
// the ids, and where it lies. ℓ of an id is −ln p(id | the ids before it), so
// End is −ln P(end | the conversation up to it): e^(−End) is the probability
// that the model ends the reply where its author did, by the format's end as
// the format spells it.
type Scored struct {
	Reply     Reply   // where it lies, and its bytes
	Text, End float64 // in nats
}

// Score returns the Scored of every reply of every conversation of convs, as f
// writes them, on m: scored[k][j] is reply j of convs[k]. The conversations run
// in padded batches, cut by Batches at T·EvalWindows(T) padded ids, so that a
// batch keeps at most what a batch of EvalWindows(T) windows of T keeps, the
// longest first, so that the buffers of attention's window b grow at most
// once, at the longest batch of more than b windows. Only the
// rows of the replies go through the head (LogitsAt), and through
// nn.CrossEntropy in one call a batch.
//
// Contract:
//   - each conversation scores as it would alone, to the bit, whatever its
//     batch: a row reads the rows before it in its window alone (derivation 3)
//   - each ℓ is nn.SoftmaxCrossEntropy of its row alone, to the bit
//   - on Template's conversations, Σ (Text + End) over a conversation's
//     replies over Σ their ids is the mean of LossPadded over its rows of
//     weight 1, within the rounding of their sums
//   - a conversation without a reply scores none; no conversations score none
//
// Panics unless every conversation, as f writes it, has 2 to T + 1 ids (Cut
// cuts it to them), as f panics, or as LogitsAt does.
func Score(m Scorer, f Format, convs []Conversation) [][]Scored {
	c := m.Shape()
	ids, scored, rows := make([][]uint16, len(convs)), make([][]Scored, len(convs)), make([]int, len(convs))
	for k, conv := range convs {
		var rs []Reply
		ids[k], rs = f.Replies(conv)
		if n := len(ids[k]); n < 2 || n > c.T+1 {
			panic(fmt.Sprintf("chat: Score: conversation %d has %d ids, want 2 to T + 1 = %d (Cut cuts it to them)", k, n, c.T+1))
		}
		rows[k] = len(ids[k]) - 1 // a window reads all its ids but the last
		scored[k] = make([]Scored, len(rs))
		for j, r := range rs {
			scored[k][j].Reply = r
		}
	}
	var (
		x       []uint16
		at, y   []int
		losses  []float64
		ce      nn.CrossEntropy
		batches = Batches(rows, c.T*c.EvalWindows(c.T))
	)
	for _, batch := range slices.Backward(batches) {
		t := rows[batch[len(batch)-1]]
		x, at, y = x[:0], at[:0], y[:0]
		for b, k := range batch {
			x = append(append(x, ids[k][:rows[k]]...), slices.Repeat(ids[k][:1], t-rows[k])...) // pads on the right
			for _, s := range scored[k] {
				for _, r := range []dataset.Range{s.Reply.Text, s.Reply.End} {
					for i := r.Lo; i < r.Hi; i++ {
						at, y = append(at, b*t+i-1), append(y, int(ids[k][i])) // row i − 1 predicts id i
					}
				}
			}
		}
		if len(at) == 0 {
			continue
		}
		losses = ce.AppendLosses(losses[:0], m.LogitsAt(x, t, at), y)
		next := 0 // the next loss, in the order of the rows
		sum := func(r dataset.Range) (total float64) {
			for range r.Hi - r.Lo {
				total, next = total+losses[next], next+1
			}
			return total
		}
		for _, k := range batch {
			for j := range scored[k] {
				s := &scored[k][j]
				s.Text, s.End = sum(s.Reply.Text), sum(s.Reply.End)
			}
		}
	}
	return scored
}

// Generator draws the ids after a prompt one at a time, for as long as the
// caller ranges, as gpt.Model.Generate does, and gpt.Cache's, which runs only
// the ids of a prompt that it does not hold.
type Generator interface {
	Generate(rng *tensor.RNG, prompt []uint16, s *nn.Sampler) iter.Seq[uint16]
}

// Draw draws a reply after prompt, a Prompt of f, from m's Generate with rng
// and s, until f's end or n ids, and returns it, without its end, with how it
// ended (f.Ended). n is the room the window leaves, T − len(prompt), since D12
// of tasks/12-finetune.md caps a reply only by the window.
//
// Contract:
//   - the reply and its Stop are f.Ended of Generate's first ids, up to the
//     first at which the reply ends, or n of them (nn.TakeUntil); Open says
//     that none of the n ended it
//   - it draws one value of rng per id, and none after the last id it reads
//   - n = 0 draws nothing, and the reply is empty and Open
//
// Panics if n < 0 (nn.TakeUntil), and as m.Generate or f.Ended does.
func Draw(m Generator, f Format, rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) ([]uint16, Stop) {
	ended := func(ids []uint16) bool {
		_, stop := f.Ended(ids)
		return stop != Open
	}
	return f.Ended(nn.TakeUntil(m.Generate(rng, prompt, s), n, ended)) // Generate checks prompt and s now, even for n = 0
}
