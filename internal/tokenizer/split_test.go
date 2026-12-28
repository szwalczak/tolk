package tokenizer

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode"

	"tolk/internal/testutil"
)

// gpt2Pattern is GPT-2's pattern for Go's regexp, one group per alternative,
// written from the pattern and not from gpt2Piece: the oracle of the tests.
// Go's regexp matches leftmost-first, as Python's regex does: the first
// alternative that matches wins, and a greedy quantifier takes the most with
// which the rest of its alternative matches. Two things are rewritten:
//   - RE2 has no lookahead, so \s+(?!\S) becomes (\s+)(?:\z|\s): the rune that
//     must not be a non-space is matched too, but outside the group, and the
//     group is the piece;
//   - Go's \s is ASCII whitespace, so \s is written as [\t-\r\x{85}\p{Z}], the
//     controls \t … \r and U+0085 and the separators: the runes for which
//     unicode.IsSpace is true (D3; TestPieces checks it).
//
// It reads an invalid byte as U+FFFD of width 1, as gpt2Piece does (D5).
var gpt2Pattern = regexp.MustCompile(strings.ReplaceAll(
	`\A(?:('s|'t|'re|'ve|'m|'ll|'d)|( ?\p{L}+)|( ?\p{N}+)|( ?[^\s\p{L}\p{N}]+)|([\s]+)(?:\z|[\s])|([\s]+))`,
	`\s`, `\t-\r\x{85}\p{Z}`))

// patternPieces cuts s into the matches of gpt2Pattern, one after another.
func patternPieces(s string) []string {
	var ps []string
	for s != "" {
		m := gpt2Pattern.FindStringSubmatchIndex(s)
		n := 0
		for g := 2; g < len(m) && n == 0; g += 2 {
			if m[g] == 0 {
				n = m[g+1] // the group of the alternative that matched
			}
		}
		if n == 0 {
			panic(fmt.Sprintf("gpt2Pattern matches no piece at the start of %q", s))
		}
		ps, s = append(ps, s[:n]), s[n:]
	}
	return ps
}

// gpt2Table is derivation 5's table of tasks/06-bpe.md, whose pieces were
// derived by hand from the pattern's rules, and rows added for contractions,
// numbers and whitespace.
var gpt2Table = []struct {
	in   string
	want []string
}{
	{"Hello world", []string{"Hello", " world"}},
	{"  hello", []string{" ", " hello"}},
	{"a   b", []string{"a", "  ", " b"}},
	{"a  \nb", []string{"a", "  ", "\n", "b"}},
	{"end   ", []string{"end", "   "}},
	{"don't", []string{"don", "'t"}},
	{"DON'T", []string{"DON", "'", "T"}},
	{"it's 'sun'", []string{"it", "'s", " '", "sun", "'"}},
	{"zażółć gęślą jaźń", []string{"zażółć", " gęślą", " jaźń"}},
	{"x 2024 rok", []string{"x", " 2024", " rok"}},
	{"🙂🙂 ok", []string{"🙂🙂", " ok"}},
	{"\n\nKsięga", []string{"\n", "\n", "Księga"}},
	{"3.14", []string{"3", ".", "14"}},
	{"a\r\nb", []string{"a", "\r", "\n", "b"}},
	{"\tif x", []string{"\t", "if", " x"}},
	{"a\u00A0b", []string{"a", "\u00A0", "b"}},   // a no-break space
	{"e\u0301te", []string{"e", "\u0301", "te"}}, // é decomposed (NFD): U+0301 is a mark
	{"a\xffb", []string{"a", "\xff", "b"}},       // an invalid byte (D5)
	{"Hello!!!", []string{"Hello", "!!!"}},
	{"", nil},
	// Added: the contractions, and their quirks (D3).
	{"I'll we've you're I'm he'd", []string{"I", "'ll", " we", "'ve", " you", "'re", " I", "'m", " he", "'d"}},
	{"'sun", []string{"'s", "un"}}, // 's is cut from 'sun
	{"o'er 'tis", []string{"o", "'", "er", " '", "tis"}},
	{"don\u2019t", []string{"don", "\u2019", "t"}}, // a typographic apostrophe is punctuation
	{`"so"`, []string{`"`, "so", `"`}},             // and so is a double quote
	// Added: numbers and whitespace.
	{"abc123def", []string{"abc", "123", "def"}},
	{"½ ²", []string{"½", " ²"}}, // \p{N} holds No, not only digits
	{"a ", []string{"a", " "}},
	{"  ", []string{"  "}},
	{" \n x", []string{" \n", " x"}},
	{"x\u3000y", []string{"x", "\u3000", "y"}}, // an ideographic space
	{" \xff", []string{" \xff"}},
	// Added at review: runs whose last rune is more than one byte, given back whole.
	{"a\u00a0\u00a0b", []string{"a", "\u00a0", "\u00a0", "b"}},
	{" \u3000x", []string{" ", "\u3000", "x"}},
}

// TestPieces checks pieces under both splits. Under SplitGPT2, each row of
// gpt2Table must come out as derived, from gpt2Piece and from the oracle,
// gpt2Pattern, which is checked by the same rows.
func TestPieces(t *testing.T) {
	for _, tt := range gpt2Table {
		if got := pieces(SplitGPT2, tt.in); !slices.Equal(got, tt.want) {
			t.Errorf("pieces(%q) = %q, want %q", tt.in, got, tt.want)
		}
		if got := patternPieces(tt.in); !slices.Equal(got, tt.want) {
			t.Errorf("patternPieces(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
	if got := pieces(SplitGPT2, ""); got != nil {
		t.Errorf(`pieces("") = %q, want none`, got)
	}

	// The oracle's \s is unicode.IsSpace.
	for r := range rune(unicode.MaxRune + 1) {
		if z := r >= '\t' && r <= '\r' || r == 0x85 || unicode.Is(unicode.Z, r); z != unicode.IsSpace(r) {
			t.Errorf("%U: in gpt2Pattern's \\s %v, unicode.IsSpace %v", r, z, unicode.IsSpace(r))
		}
	}

	// SplitNone: a text is one piece, spaces and newlines included.
	for _, s := range []string{"a", "hello world", " a\n\tb ", "\xff"} {
		if got := pieces(SplitNone, s); !slices.Equal(got, []string{s}) {
			t.Errorf("pieces(%q) = %q, want the text as one piece", s, got)
		}
	}
	if got := pieces(SplitNone, ""); got != nil {
		t.Errorf(`pieces("") = %q, want none`, got)
	}
}

// FuzzPieces checks pieces under SplitGPT2 on any bytes: the pieces are not
// empty, they concatenate to the input, and they are the matches of the
// oracle, gpt2Pattern. Its seeds, gpt2Table's inputs, run with every go test;
//
//	go test -fuzz FuzzPieces ./internal/tokenizer
//
// searches for more.
func FuzzPieces(f *testing.F) {
	for _, tt := range gpt2Table {
		f.Add(tt.in)
	}
	f.Fuzz(func(t *testing.T, s string) {
		ps := pieces(SplitGPT2, s)
		if slices.Contains(ps, "") || strings.Join(ps, "") != s {
			t.Fatalf("pieces(%q) = %q, want pieces that are not empty and concatenate to the input", s, ps)
		}
		if want := patternPieces(s); !slices.Equal(ps, want) {
			t.Fatalf("pieces(%q) = %q, gpt2Pattern cuts %q", s, ps, want)
		}
	})
}

// TestPiecesLinear checks that cutting takes linear time (derivation 5): 1 MB
// of letters, of spaces and of punctuation, and of two inputs with many pieces
// or a long run before a letter, each cut in under half a second: the M3 takes
// 7 ms at most, a Xeon of 2.5 GHz 60. The best of three runs counts, so that a
// busy machine does not fail it, and the race detector leaves the limit out. A
// quadratic scanner, one that read the rest of a run again for each of its
// runes, would take minutes on these inputs.
func TestPiecesLinear(t *testing.T) {
	const mb = 1 << 20
	tests := []struct {
		name string
		s    string
	}{
		{"letters", strings.Repeat("ż", mb/2)},
		{"spaces", strings.Repeat(" ", mb)},
		{"punctuation", strings.Repeat("!", mb)},
		{"spaces before a letter", strings.Repeat(" ", mb-1) + "x"},
		{"words", strings.Repeat("ab ", mb/3)},
	}
	for _, tt := range tests {
		best := time.Duration(math.MaxInt64)
		var n int
		for range 3 {
			start := time.Now()
			n = len(pieces(SplitGPT2, tt.s))
			best = min(best, time.Since(start))
		}
		t.Logf("%-22s %7d pieces in %v", tt.name, n, best)
		if !testutil.RaceDetector && best > 500*time.Millisecond {
			t.Errorf("%s: %d bytes cut in %v, want under 500 ms", tt.name, len(tt.s), best)
		}
	}
}

// TestSplitEncode checks that a tokenizer cuts what it encodes by the split it
// was trained with (D3). Under SplitNone, "a " is a token and Encode uses it
// across the space. Under SplitGPT2 it is never learned, and two spaces stay
// apart in "a␣␣b", whose pieces are "a", "␣" and "␣b", though "␣␣" is a
// token: the same two merges encode it differently under the two splits.
func TestSplitEncode(t *testing.T) {
	tests := []struct {
		split  string
		text   string   // trained with one merge per token
		tokens []string // the merged tokens
		s      string
		want   []int
	}{
		{SplitNone, "a a b", []string{"a "}, "a a", []int{256, 'a'}},
		{SplitGPT2, "a a b", []string{" a"}, "a a", []int{'a', 256}},
		{SplitNone, "a   b", []string{"  ", " b"}, "a  b", []int{'a', 256, 'b'}},
		{SplitGPT2, "a   b", []string{"  ", " b"}, "a  b", []int{'a', ' ', 257}},
		{SplitGPT2, "a   b", []string{"  ", " b"}, "a   b", []int{'a', 256, 257}},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s: %q", tt.split, tt.s), func(t *testing.T) {
			b, counts := trainWith(t, tt.split, len(tt.tokens), tt.text)
			checkMerges(t, b, counts)
			if b.Split() != tt.split || !slices.Equal(merged(b), tt.tokens) {
				t.Fatalf("split %q, tokens %q; want %q, %q", b.Split(), merged(b), tt.split, tt.tokens)
			}
			if got := encode(t, b, tt.s); !slices.Equal(got, tt.want) {
				t.Errorf("Encode(%q) = %v, want %v", tt.s, got, tt.want)
			}
		})
	}
}

// crossesSpace reports whether tok holds whitespace after a rune that is not
// whitespace, as "e " and ":\n" do: a token that ends one word and leads into
// the next. GPT-2's split never makes one, since its pieces hold whitespace
// only at their start.
func crossesSpace(tok string) bool {
	return strings.ContainsFunc(strings.TrimLeftFunc(tok, unicode.IsSpace), unicode.IsSpace)
}

// TestPreTokenization measures GPT-2's split on both corpora (D3): the pieces
// of the whole text and of the train chunks, and a tokenizer of 768 merges
// (V = 1024) trained on the train chunks the naive way (trainNaive), with the
// split and without it. The simulation implemented D2 and D3 on its own, so its
// numbers are asserted to the digit: the pieces, the first merges and their
// counts, the count of the last merge, and bytes per token on the val chunks,
// each chunk encoded on its own (D4). Of the tokens that cross whitespace, the
// simulation counted those that do not start with it; the others are words with
// a space on each side, such as " the ". The oracle, gpt2Pattern, cuts each
// whole text as pieces does.
func TestPreTokenization(t *testing.T) {
	testutil.Experiment(t)
	const merges = 768
	tests := []struct {
		name                       string
		pieces, distinct           int      // of the whole text
		trainPieces, trainDistinct int      // of the train chunks
		first                      []string // the first 24 merges with the split
		firstCounts                []int64  // the counts of the first 12
		last                       int64    // the count of the last merge with the split
		crossing, notLed           int      // tokens without the split that cross whitespace, and those that do not start with it
		val, valNone               float64  // bytes per token on the val chunks, with and without the split
	}{
		{
			"shakespeare", 297833, 15057, 239497, 13958,
			[]string{" t", "he", " a", "ou", " s", " m", "in", " w", "re", "ha", "nd", " the",
				" b", "is", "or", " f", "er", "ll", "it", "on", " d", " c", "es", " y"},
			[]int64{18962, 14591, 10730, 10255, 9814, 8706, 8524, 8429, 7797, 7745, 6941, 6917},
			98, 356, 328, 2.401, 2.509,
		},
		{
			"pan-tadeusz", 95352, 21579, 76755, 18880,
			[]string{"ie", "ł", " s", "ę", " w", " p", "ą", " z", "rz", " n", "cz", "ch",
				"ż", "sz", "ó", "dz", "ał", "  ", " t", " k", "ś", "ra", " d", " m"},
			[]int64{8199, 8052, 4488, 4470, 4288, 4223, 3849, 3574, 3505, 3263, 2985, 2812},
			39, 165, 147, 2.429, 2.466,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := testutil.Corpus(t, tt.name)
			segs, train, val := testutil.Chunks(t, tt.name)

			ps := pieces(SplitGPT2, text)
			distinct := map[string]bool{}
			for _, p := range ps {
				distinct[p] = true
			}
			if !slices.Equal(ps, patternPieces(text)) {
				t.Errorf("gpt2Pattern cuts the text otherwise")
			}
			var trainPieces, trainBytes int
			start := time.Now()
			for _, c := range train {
				trainPieces += len(pieces(SplitGPT2, segs[c]))
				trainBytes += len(segs[c])
			}
			cut := time.Since(start)
			words := map[string]*Words{SplitGPT2: NewWords(SplitGPT2), SplitNone: NewWords(SplitNone)}
			for _, c := range train {
				for _, w := range words {
					w.Add(segs[c], 1)
				}
			}
			trainDistinct := len(words[SplitGPT2].Count)
			t.Logf("whole text: %d pieces, %d distinct", len(ps), len(distinct))
			t.Logf("train chunks: %d bytes, %d pieces, %d distinct, %.3f bytes per piece, cut in %v",
				trainBytes, trainPieces, trainDistinct, float64(trainBytes)/float64(trainPieces), cut.Round(100*time.Microsecond))
			if len(ps) != tt.pieces || len(distinct) != tt.distinct || trainPieces != tt.trainPieces || trainDistinct != tt.trainDistinct {
				t.Errorf("pieces %d (%d distinct), of the train chunks %d (%d); want %d (%d), %d (%d)",
					len(ps), len(distinct), trainPieces, trainDistinct, tt.pieces, tt.distinct, tt.trainPieces, tt.trainDistinct)
			}

			for _, split := range []string{SplitGPT2, SplitNone} {
				start := time.Now()
				b, counts := trainNaive(words[split], merges)
				trained := time.Since(start)
				checkMerges(t, b, counts)
				var crossing []string
				notLed := 0
				for _, tok := range merged(b) {
					if crossesSpace(tok) {
						crossing = append(crossing, tok)
						if !unicode.IsSpace(rune(tok[0])) {
							notLed++
						}
					}
				}
				start = time.Now()
				var valBytes, valTokens int
				for _, c := range val {
					valBytes += len(segs[c])
					valTokens += len(encode(t, b, segs[c]))
				}
				encoded := time.Since(start)
				bpt := float64(valBytes) / float64(valTokens)
				t.Logf("%s: %d merges in %v; the last counted %d; %d tokens cross whitespace, %d of them not starting with it: %q",
					split, merges, trained.Round(time.Millisecond), counts[merges-1], len(crossing), notLed, crossing[:min(len(crossing), 10)])
				t.Logf("%s: val, %d bytes in %d tokens, %.3f bytes per token, encoded in %v",
					split, valBytes, valTokens, bpt, encoded.Round(time.Millisecond))

				wantCrossing, wantNotLed, wantBPT := 0, 0, tt.val
				if split == SplitNone {
					wantCrossing, wantNotLed, wantBPT = tt.crossing, tt.notLed, tt.valNone
				}
				if len(crossing) != wantCrossing || notLed != wantNotLed {
					t.Errorf("%s: %d tokens cross whitespace, %d of them not starting with it; want %d, %d",
						split, len(crossing), notLed, wantCrossing, wantNotLed)
				}
				if !near(bpt, wantBPT) {
					t.Errorf("%s: %.4f bytes per token on val, want %.3f", split, bpt, wantBPT)
				}
				if split != SplitGPT2 {
					continue
				}
				var first strings.Builder
				for k, tok := range merged(b)[:len(tt.first)] {
					fmt.Fprintf(&first, " %q %d", tok, counts[k])
				}
				t.Logf("%s: the first merges:%s", split, first.String())
				if got := merged(b)[:len(tt.first)]; !slices.Equal(got, tt.first) {
					t.Errorf("the first merges %q, want %q", got, tt.first)
				}
				if got := counts[:len(tt.firstCounts)]; !slices.Equal(got, tt.firstCounts) {
					t.Errorf("their counts %v, want %v", got, tt.firstCounts)
				}
				if counts[merges-1] != tt.last {
					t.Errorf("the last merge counted %d, want %d", counts[merges-1], tt.last)
				}
			}
		})
	}
}
