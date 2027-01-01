package tokenizer

import "unicode/utf8"

// A Partial turns a text that arrives in pieces, the bytes of one token each,
// into whole characters, each as soon as its bytes are complete (D13 of
// tasks/09-inference.md), for a program that shows a sample as it is drawn. A
// token can end inside a character, whose first bytes then wait for the next
// piece. A byte that cannot start or continue a character becomes U+FFFD, and
// a run of them one U+FFFD.
//
// Contract:
//   - what Add returned for each piece and then End, joined, is
//     strings.ToValidUTF8 of the pieces joined, with "�": the text that
//     recipe's PrintSample and PrintContinuations show
//   - what Add has returned so far is a prefix of that, and holds every
//     character whose bytes have all arrived: what waits is at most the first
//     bytes of one character
//   - the zero Partial is ready for a text, and End ends it: another text
//     takes another Partial
type Partial struct {
	pending []byte // the bytes that arrived and are not yet returned: the start of a character
	invalid bool   // whether the last byte decided was invalid, so that a run of them is one U+FFFD
}

// Add adds the bytes of piece to the text, and returns the characters that
// they complete, "" if none.
func (p *Partial) Add(piece string) string {
	p.pending = append(p.pending, piece...)
	return p.flush(false)
}

// End returns what is left once the text has ended: U+FFFD for the first bytes
// of a character that never completed, or "".
func (p *Partial) End() string { return p.flush(true) }

// flush returns the characters at the start of p.pending whose bytes decide
// them (utf8.FullRune), or with last all of it, and keeps the rest. A prefix
// that FullRune accepts decodes as it would with any bytes after it, so each
// decision is the one that strings.ToValidUTF8 makes on the whole text, which
// takes a width-1 utf8.RuneError for an invalid byte.
func (p *Partial) flush(last bool) string {
	b := p.pending
	var text []byte
	for len(b) > 0 && (last || utf8.FullRune(b)) {
		r, size := utf8.DecodeRune(b)
		switch {
		case r != utf8.RuneError || size > 1: // a character, U+FFFD's own bytes included
			text = append(text, b[:size]...)
			p.invalid = false
		case !p.invalid:
			text = append(text, "�"...)
			p.invalid = true
		}
		b = b[size:]
	}
	p.pending = append(p.pending[:0], b...)
	return string(text)
}
