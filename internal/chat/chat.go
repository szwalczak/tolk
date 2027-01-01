// Package chat writes conversations in the chat template of phase 12
// (tasks/12-finetune.md): after the <|endoftext|> that opens a text, each turn
// is its role's token, <|user|> or <|assistant|>, its text, and <|end|> (D4).
// It also says which targets a fine-tune trains on: the replies (D6). And it
// reads the conversations of OASST1, the English best path of each of its
// trees, and splits them by tree (D3). Step 7 added the batches of a
// fine-tune (batch.go): a conversation cut to the model's window, the
// conversations cut into batches of a budget of padded ids, and a batch as a
// padded pass's windows (D7). Step 8 added the replies as an evaluation reads
// them (reply.go): a Format, the chat template or the plain one of GPT-2's
// baseline; the losses of a conversation's replies and of their ends; and a
// reply drawn until the format's end (D12). Step 12 added the ids of the
// template's own three tokens, whose rows of C a fine-tune by LoRA trains
// (Added, D14).
//
// Phase 13 (tasks/13-conversation.md) added the conversation itself (talk.go):
// a Talk keeps its turns as the ids that the model read and wrote, cuts the
// prompt of the next reply to the whole exchanges that fit the window, and
// streams the reply as text.
package chat

import (
	"fmt"

	"tolk/internal/dataset"
	"tolk/internal/tokenizer"
)

// Role is who writes a turn.
type Role int

const (
	User      Role = iota // the person: OASST's "prompter"
	Assistant             // the model
)

// String returns "user" or "assistant", and Role(n) for any other value.
func (r Role) String() string {
	switch r {
	case User:
		return "user"
	case Assistant:
		return "assistant"
	}
	return fmt.Sprintf("Role(%d)", int(r))
}

// Turn is one message of a conversation: who wrote it, and its text, verbatim
// (D3).
type Turn struct {
	Role Role
	Text string
}

// Conversation is turns in the order they were written.
type Conversation []Turn

// Template is the chat template of a tokenizer (D4 of tasks/12-finetune.md):
// the ids of its four special tokens, EndOfText, User, Assistant and End. Every
// other id of the tokenizer is text to the template. Its ids are the uint16
// that a model reads (D5 of tasks/08-tinystories.md). A Template never changes
// after it is made, so it is safe for concurrent use.
type Template struct {
	tok                       *tokenizer.BPE
	eot, user, assistant, end uint16
}

// NewTemplate returns the template of tok, which tokenizer.GPT2Chat makes.
//
// Errors, with a nil template: tok lacks one of the four special tokens
// (GPT-2's own tokenizer, say), or has more ids than a uint16 holds
// (dataset.MaxVocab).
func NewTemplate(tok *tokenizer.BPE) (*Template, error) {
	if tok.Size() > dataset.MaxVocab {
		return nil, fmt.Errorf("chat: NewTemplate: V = %d, and a uint16 holds at most %d ids", tok.Size(), dataset.MaxVocab)
	}
	var ids [4]uint16
	for i, name := range []string{tokenizer.EndOfText, tokenizer.User, tokenizer.Assistant, tokenizer.End} {
		id, ok := tok.Special(name)
		if !ok {
			return nil, fmt.Errorf("chat: NewTemplate: the tokenizer has no special token %s", name)
		}
		ids[i] = uint16(id)
	}
	return &Template{tok, ids[0], ids[1], ids[2], ids[3]}, nil
}

// Encode returns the ids of c in the template (D4 of tasks/12-finetune.md):
//
//	<|endoftext|>, then for each turn its role's token, its text and <|end|>
//
// Each turn's text is encoded alone, as tokenizer.EncodeSegments encodes a
// segment, so no merge crosses a turn, and a text gives no special id, not
// even one that spells their names (D9 of tasks/06-bpe.md). Nothing comes
// between a token and a text: no newline, no space.
//
// Contract:
//   - len(ids) = 1 + Σ_k (len(tok.Encode(text_k)) + 2)
//   - Decode(Encode(c)) = c, byte for byte
//   - no turns give the one id <|endoftext|>; an empty text gives its role's
//     token and <|end|>
//   - any sequence of roles encodes: the template asks neither that turns
//     alternate nor that the model speak last (ReadOASST's paths do both)
//
// Panics if a turn's role is neither User nor Assistant.
func (t *Template) Encode(c Conversation) []uint16 {
	ids := []uint16{t.eot}
	for k, turn := range c {
		if turn.Role != User && turn.Role != Assistant {
			panic(fmt.Sprintf("chat: Encode: turn %d has the role %v, want User or Assistant", k, turn.Role))
		}
		ids = t.appendTurn(ids, turn.Role, encode(t.tok, turn.Text))
	}
	return ids
}

// encode returns the ids of text, encoded alone by tok, the tokenizer of a
// format, whose V ≤ dataset.MaxVocab.
func encode(tok *tokenizer.BPE, text string) []uint16 {
	ids, _ := tok.Encode(text) // a BPE encodes every string
	return dataset.Uint16s(ids)
}

// appendTurn appends to dst a turn of role, User or Assistant, whose text is
// the ids text: its role's token, text and <|end|>.
func (t *Template) appendTurn(dst []uint16, role Role, text []uint16) []uint16 {
	open := t.user
	if role == Assistant {
		open = t.assistant
	}
	return append(append(append(dst, open), text...), t.end)
}

// Decode returns the conversation of ids in the template, the inverse of
// Encode: Decode(Encode(c)) = c. Encode(Decode(ids)) need not be ids, since a
// text can be spelled by other ids than the ones it encodes to (derivation 3 of
// tasks/06-bpe.md).
//
// Errors, with a nil conversation and the index of the id at fault: an id
// outside [0, V); ids that do not open with <|endoftext|>, none included; a
// turn opened by an id other than <|user|> or <|assistant|>; <|endoftext|>,
// <|user|> or <|assistant|> inside a turn; a last turn that has no <|end|>,
// such as a prompt that ends with <|assistant|>.
func (t *Template) Decode(ids []uint16) (Conversation, error) {
	for i, id := range ids {
		if int(id) >= t.tok.Size() {
			return nil, fmt.Errorf("chat: Decode: id %d at index %d is outside [0, %d)", id, i, t.tok.Size())
		}
	}
	switch {
	case len(ids) == 0:
		return nil, fmt.Errorf("chat: Decode: no ids, where %s opens a conversation", tokenizer.EndOfText)
	case ids[0] != t.eot:
		return nil, fmt.Errorf("chat: Decode: %s at index 0, where %s opens a conversation", t.name(ids[0]), tokenizer.EndOfText)
	}
	var c Conversation
	for i := 1; i < len(ids); {
		var role Role
		switch ids[i] {
		case t.user:
			role = User
		case t.assistant:
			role = Assistant
		default:
			return nil, fmt.Errorf("chat: Decode: %s at index %d, where a turn opens with %s or %s",
				t.name(ids[i]), i, tokenizer.User, tokenizer.Assistant)
		}
		j := i + 1
		for j < len(ids) && !t.Special(ids[j]) {
			j++
		}
		switch {
		case j == len(ids):
			return nil, fmt.Errorf("chat: Decode: the turn at index %d has no %s", i, tokenizer.End)
		case ids[j] != t.end:
			return nil, fmt.Errorf("chat: Decode: %s at index %d, inside the turn at index %d", t.name(ids[j]), j, i)
		}
		text, _ := t.tok.Decode(dataset.Ints(ids[i+1 : j])) // every id is below V
		c = append(c, Turn{role, text})
		i = j + 1
	}
	return c, nil
}

// AppendWeights appends to dst the weight of each target of ids, ids[1:], and
// returns the extended slice (D6 of tasks/12-finetune.md). Row r of a window
// reads ids[r] and predicts ids[r+1], and its weight is
//
//	w_r = 0   if ids[r+1] is <|endoftext|>: a pad (D7)
//	w_r = 1   otherwise, if all: every row but the pads (D6's other arm)
//	w_r = 1   otherwise, if the last of the four tokens in ids[0 … r] is <|assistant|>
//	w_r = 0   otherwise
//
// So on Encode's ids the rows of weight 1 are those that predict a reply's
// ids and the <|end|> that closes it: the reply's first id is predicted from
// its <|assistant|>, and the <|end|> from the reply's last id, so that the
// model learns to stop. The user's ids, the <|end|> of the user's turn, and
// every <|user|> and <|assistant|> weigh 0. The weights are a function of the
// ids alone, so no mask is stored (D4).
//
// Contract:
//   - it appends max(len(ids) − 1, 0) numbers, each 0 or 1
//   - w_r depends on ids[0 … r+1] alone: pads after the ids append zeros and
//     change no weight before them, so a padded window weighs its rows as the
//     conversation alone (D7)
//   - with all, w_r ≥ the weight without it
func (t *Template) AppendWeights(dst []float32, ids []uint16, all bool) []float32 {
	reply := false // whether the last of the four tokens so far is <|assistant|>
	for r := 0; r+1 < len(ids); r++ {
		switch ids[r] {
		case t.assistant:
			reply = true
		case t.eot, t.user, t.end:
			reply = false
		}
		w := float32(0)
		if ids[r+1] != t.eot && (all || reply) {
			w = 1
		}
		dst = append(dst, w)
	}
	return dst
}

// Added returns the ids of the template's own three tokens, <|user|>,
// <|assistant|> and <|end|>: those that tokenizer.GPT2Chat adds to GPT-2's
// tokenizer, and a fine-tune grows GPT-2's table by (D5 of
// tasks/12-finetune.md). <|endoftext|> is GPT-2's own.
func (t *Template) Added() []uint16 { return []uint16{t.user, t.assistant, t.end} }

// Special reports whether id is one of the template's four tokens. They are
// no text: Decode writes none of them into a turn, and a reply's bytes count
// none of them (D12 of tasks/12-finetune.md).
func (t *Template) Special(id uint16) bool {
	return id == t.eot || id == t.user || id == t.assistant || id == t.end
}

// name returns the name of one of the four tokens, and "id n" for any other.
func (t *Template) name(id uint16) string {
	switch id {
	case t.eot:
		return tokenizer.EndOfText
	case t.user:
		return tokenizer.User
	case t.assistant:
		return tokenizer.Assistant
	case t.end:
		return tokenizer.End
	}
	return fmt.Sprintf("id %d", id)
}
