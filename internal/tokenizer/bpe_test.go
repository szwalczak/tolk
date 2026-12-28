package tokenizer

import (
	"fmt"
	"maps"
	"math"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// trainOn trains a tokenizer of the given number of merges on the texts, each
// one piece (SplitNone) added with weight 1, and fails t if training fails.
func trainOn(t *testing.T, merges int, texts ...string) (*BPE, []int64) {
	t.Helper()
	return trainWith(t, SplitNone, merges, texts...)
}

// trainWith is trainOn with the texts cut by split.
func trainWith(t *testing.T, split string, merges int, texts ...string) (*BPE, []int64) {
	t.Helper()
	w := NewWords(split)
	for _, s := range texts {
		w.Add(s, 1)
	}
	b, counts, err := TrainBPE(w, merges)
	if err != nil {
		t.Fatal(err)
	}
	return b, counts
}

// trainSpecial trains a tokenizer of the given number of merges on one text cut
// by split, with the given special tokens, and fails t if training fails.
func trainSpecial(t *testing.T, split string, merges int, text string, special ...string) (*BPE, []int64) {
	t.Helper()
	w := NewWords(split)
	w.Add(text, 1)
	b, counts, err := TrainBPE(w, merges, special...)
	if err != nil {
		t.Fatal(err)
	}
	return b, counts
}

// trainV trains a tokenizer of v tokens, no special ones among them, on w, and
// fails t if training fails.
func trainV(t *testing.T, w *Words, v int) (*BPE, []int64) {
	t.Helper()
	b, counts, err := TrainBPE(w, v-256)
	if err != nil {
		t.Fatal(err)
	}
	return b, counts
}

// chunksAt returns the segments at the given indices.
func chunksAt(segs []string, at []int) []string {
	chunks := make([]string, len(at))
	for i, c := range at {
		chunks[i] = segs[c]
	}
	return chunks
}

// trainChunks returns the train chunks of a real corpus, by phase 4's split:
// what a tokenizer is trained on (D4 of tasks/06-bpe.md).
func trainChunks(t testing.TB, name string) []string {
	t.Helper()
	segs, train, _ := testutil.Chunks(t, name)
	return chunksAt(segs, train)
}

// addAll adds each text to w with the given weight, and returns their bytes.
func addAll(w *Words, texts []string, weight int64) int64 {
	var n int64
	for _, s := range texts {
		w.Add(s, weight)
		n += int64(len(s))
	}
	return n
}

// chunkWords returns the train chunks of a real corpus cut by split, each with
// weight 1: what a tokenizer of that corpus alone is trained on.
func chunkWords(t testing.TB, name, split string) *Words {
	t.Helper()
	w := NewWords(split)
	addAll(w, trainChunks(t, name), 1)
	return w
}

// The sweep of D15 of tasks/06-bpe.md: its four tokenizers, by name, and its
// six sizes.
var (
	tokenizersD15 = []string{"English", "Polish", "both", "both, balanced"}
	vocabSizes    = []int{256, 512, 1024, 2048, 4096, 8192}
)

// wordsD15 returns the pieces of the four tokenizers of D15 of
// tasks/06-bpe.md, cut by GPT-2's split, by name: English, Shakespeare's train
// chunks; Polish, the poem's; both, the two added; and both balanced, each
// corpus weighted by the other's train bytes, so that the two weigh the same.
func wordsD15(t testing.TB) map[string]*Words {
	en, pl := trainChunks(t, "shakespeare"), trainChunks(t, "pan-tadeusz")
	ws := map[string]*Words{}
	for _, name := range tokenizersD15 {
		ws[name] = NewWords(SplitGPT2)
	}
	enBytes, plBytes := addAll(ws["English"], en, 1), addAll(ws["Polish"], pl, 1)
	addAll(ws["both"], en, 1)
	addAll(ws["both"], pl, 1)
	addAll(ws["both, balanced"], en, plBytes)
	addAll(ws["both, balanced"], pl, enBytes)
	return ws
}

// encode returns b.Encode(s), failing t on the error that Encode never returns.
func encode(t *testing.T, b *BPE, s string) []int {
	t.Helper()
	ids, err := b.Encode(s)
	if err != nil {
		t.Fatalf("Encode(%q): %v", s, err)
	}
	return ids
}

// merged returns the bytes of the merged tokens of b, in rank order.
func merged(b *BPE) []string { return b.tokens[256 : 256+len(b.merges)] }

// prefix returns the tokenizer of the first k merges of b.
func prefix(b *BPE, k int) *BPE { return newBPE(b.split, b.merges[:k]) }

// checkMerges checks what every trained tokenizer satisfies (D1 of
// tasks/06-bpe.md, and TrainBPE's contract): 256 + K + S tokens, one count per
// merge; merge k joins two tokens below 256 + k into one that holds their
// bytes; no pair is merged twice; the counts are positive and never increase.
func checkMerges(t *testing.T, b *BPE, counts []int64) {
	t.Helper()
	if s := len(b.specials()); b.Size() != 256+len(b.merges)+s || len(counts) != len(b.merges) {
		t.Fatalf("Size %d, %d merges, %d special tokens, %d counts; want Size = 256 + merges + specials and one count per merge", b.Size(), len(b.merges), s, len(counts))
	}
	seen := map[pair]bool{}
	for k, m := range b.merges {
		z := 256 + k
		if m.a < 0 || m.a >= z || m.b < 0 || m.b >= z {
			t.Fatalf("merge %d joins %v, want two tokens below %d", k, m, z)
		}
		if b.tokens[z] != b.tokens[m.a]+b.tokens[m.b] {
			t.Errorf("token %d is %q, want %q + %q", z, b.tokens[z], b.tokens[m.a], b.tokens[m.b])
		}
		if seen[m] {
			t.Errorf("merge %d joins %v a second time", k, m)
		}
		seen[m] = true
		if counts[k] <= 0 || k > 0 && counts[k] > counts[k-1] {
			t.Errorf("count %d of merge %d after %d, want positive counts that never increase", counts[k], k, counts[max(k-1, 0)])
		}
	}
}

func TestMerge(t *testing.T) {
	const z = 9
	tests := []struct {
		name string
		ids  []int
		p    pair
		want []int
	}{
		{"empty", nil, pair{1, 2}, nil},
		{"one token", []int{1}, pair{1, 2}, []int{1}},
		{"no occurrence", []int{1, 3, 2}, pair{1, 2}, []int{1, 3, 2}},
		{"the pair the other way round", []int{2, 1}, pair{1, 2}, []int{2, 1}},
		{"a at the end", []int{0, 1}, pair{1, 2}, []int{0, 1}},
		{"one occurrence", []int{0, 1, 2, 3}, pair{1, 2}, []int{0, z, 3}},
		{"at both ends", []int{1, 2, 0, 1, 2}, pair{1, 2}, []int{z, 0, z}},
		{"occurrences that touch", []int{1, 2, 1, 2}, pair{1, 2}, []int{z, z}},
		{"a run of two", []int{1, 1}, pair{1, 1}, []int{z}},
		{"a run of three, from the left", []int{1, 1, 1}, pair{1, 1}, []int{z, 1}},
		{"a run of four", []int{1, 1, 1, 1}, pair{1, 1}, []int{z, z}},
		{"a run of five", []int{0, 1, 1, 1, 1, 1}, pair{1, 1}, []int{0, z, z, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ids := slices.Clone(tt.ids)
			got := merge(ids, tt.p, z)
			if !slices.Equal(got, tt.want) {
				t.Errorf("merge(%v, %v, %d) = %v, want %v", tt.ids, tt.p, z, got, tt.want)
			}
			if !slices.Equal(ids[:len(got)], got) {
				t.Errorf("merge did not write its result in place: ids is %v, the result %v", ids, got)
			}
		})
	}
}

func TestWords(t *testing.T) {
	w := NewWords(SplitNone)
	w.Add("hello world", 2)
	w.Add("", 5)
	w.Add("ab", 1)
	w.Add("hello world", 1)
	if want := map[string]int64{"hello world": 3, "ab": 1}; w.Split != SplitNone || !maps.Equal(w.Count, want) {
		t.Errorf("Words = %q %v, want %q %v", w.Split, w.Count, SplitNone, want)
	}

	// SplitGPT2 counts the words, each with the space before it.
	g := NewWords(SplitGPT2)
	g.Add("Hello world, hello world!", 2)
	g.Add("world", 1)
	if want := map[string]int64{"Hello": 2, " world": 4, ",": 2, " hello": 2, "!": 2, "world": 1}; g.Split != SplitGPT2 || !maps.Equal(g.Count, want) {
		t.Errorf("Words = %q %v, want %q %v", g.Split, g.Count, SplitGPT2, want)
	}
}

func TestBPEPanics(t *testing.T) {
	for _, split := range []string{"", "None", "GPT2", "words"} {
		testutil.MustPanic(t, fmt.Sprintf("NewWords(%q)", split), func() { NewWords(split) })
		testutil.MustPanic(t, fmt.Sprintf("pieces(%q)", split), func() { pieces(split, "a") })
		w := &Words{Split: split, Count: map[string]int64{"ab": 1}}
		testutil.MustPanic(t, fmt.Sprintf("TrainBPE of the split %q", split), func() { TrainBPE(w, 1) })
	}
	for _, weight := range []int64{0, -1} {
		testutil.MustPanic(t, fmt.Sprintf("Add with weight %d", weight), func() { NewWords(SplitNone).Add("ab", weight) })
		w := NewWords(SplitNone)
		w.Count["ab"] = weight
		testutil.MustPanic(t, fmt.Sprintf("TrainBPE of a count %d", weight), func() { TrainBPE(w, 1) })
	}
	testutil.MustPanic(t, "TrainBPE of −1 merges", func() { TrainBPE(NewWords(SplitNone), -1) })
	for _, names := range [][]string{{""}, {"a\nb"}, {EndOfText, "<|pad|>", EndOfText}} {
		testutil.MustPanic(t, fmt.Sprintf("TrainBPE with the special tokens %q", names), func() { TrainBPE(NewWords(SplitNone), 0, names...) })
	}
}

// TestTrainWikipedia is derivation 2's table: Wikipedia's "aaabdaaabac",
// whose merges are aa (Z), ab (Y) and Z + Y (X), counted 4, 2 and 2. At step
// 1, Za and ab tie at 2, and ab = (97, 98) comes before Za = (256, 97).
func TestTrainWikipedia(t *testing.T) {
	const text = "aaabdaaabac"
	b, counts := trainOn(t, 3, text)
	checkMerges(t, b, counts)
	if want := []pair{{'a', 'a'}, {'a', 'b'}, {256, 257}}; !slices.Equal(b.merges, want) {
		t.Errorf("merges %v, want %v", b.merges, want)
	}
	if want := []string{"aa", "ab", "aaab"}; !slices.Equal(merged(b), want) {
		t.Errorf("tokens %q, want %q", merged(b), want)
	}
	if want := []int64{4, 2, 2}; !slices.Equal(counts, want) {
		t.Errorf("counts %v, want %v", counts, want)
	}

	// The text after each merge: Z a b d Z a b a c, Z Y d Z Y a c, X d X a c.
	after := [][]int{
		{'a', 'a', 'a', 'b', 'd', 'a', 'a', 'a', 'b', 'a', 'c'},
		{256, 'a', 'b', 'd', 256, 'a', 'b', 'a', 'c'},
		{256, 257, 'd', 256, 257, 'a', 'c'},
		{258, 'd', 258, 'a', 'c'},
	}
	for k, want := range after {
		if got := encode(t, prefix(b, k), text); !slices.Equal(got, want) {
			t.Errorf("after %d merges: %v, want %v", k, got, want)
		}
		// Training k merges gives the first k of three: training is greedy.
		bk, ck := trainOn(t, k, text)
		if !slices.Equal(bk.merges, b.merges[:k]) || !slices.Equal(ck, counts[:k]) {
			t.Errorf("%d merges: %v counted %v, want the first %d of %v counted %v", k, bk.merges, ck, k, b.merges, counts)
		}
	}
}

// TestTrainRuns is the run "aaaa" (D2): (a, a) is counted 3 times, though
// merging it from the left makes [aa, aa] and saves 2 tokens; then (aa, aa)
// is counted once.
func TestTrainRuns(t *testing.T) {
	b, counts := trainOn(t, 2, "aaaa")
	checkMerges(t, b, counts)
	if want := []pair{{'a', 'a'}, {256, 256}}; !slices.Equal(b.merges, want) || !slices.Equal(counts, []int64{3, 1}) {
		t.Errorf("merges %v counted %v, want %v counted [3 1]", b.merges, counts, want)
	}
	if got := encode(t, prefix(b, 1), "aaaa"); !slices.Equal(got, []int{256, 256}) {
		t.Errorf(`after one merge "aaaa" is %v, want [aa aa] = [256 256]`, got)
	}
	tests := []struct {
		s    string
		want []int
	}{
		{"a", []int{'a'}},
		{"aa", []int{256}},
		{"aaa", []int{256, 'a'}},
		{"aaaa", []int{257}},
		{"aaaaa", []int{257, 'a'}},
		{"aaaaaa", []int{257, 256}},
		{"aaaaaaa", []int{257, 256, 'a'}},
	}
	for _, tt := range tests {
		if got := encode(t, b, tt.s); !slices.Equal(got, tt.want) {
			t.Errorf("Encode(%q) = %v, want %v", tt.s, got, tt.want)
		}
	}
}

// TestTrainTies checks D2's tie rule: of the pairs with the largest count,
// the one with the smallest a, then the smallest b, whichever comes first in
// the text.
func TestTrainTies(t *testing.T) {
	tests := []struct {
		name  string
		texts []string
		want  pair
		count int64
	}{
		{"ab before cd, first in the text", []string{"abxcd"}, pair{'a', 'b'}, 1},
		{"ab before cd, last in the text", []string{"cdxab"}, pair{'a', 'b'}, 1},
		{"the same a, b decides: first in the text", []string{"abac"}, pair{'a', 'b'}, 1},
		{"the same a, b decides: last in the text", []string{"acab"}, pair{'a', 'b'}, 1},
		{"a decides before b", []string{"ba", "az"}, pair{'a', 'z'}, 1},
		{"a decides before b, pieces the other way round", []string{"az", "ba"}, pair{'a', 'z'}, 1},
		{"a larger count beats an earlier pair", []string{"ab", "zzz"}, pair{'z', 'z'}, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, counts := trainOn(t, 1, tt.texts...)
			if b.merges[0] != tt.want || counts[0] != tt.count {
				t.Errorf("first merge %v counted %d, want %v counted %d", b.merges[0], counts[0], tt.want, tt.count)
			}
		})
	}
}

// TestTrainRandom trains on random texts over a small alphabet, where ties
// and runs are common, under each split. Go reads a map in a random order, so
// training each one five times checks that the result depends on the counts
// alone. Under SplitGPT2 the map holds dozens of pieces, not four texts.
func TestTrainRandom(t *testing.T) {
	for _, split := range []string{SplitNone, SplitGPT2} {
		for seed := range uint64(20) {
			rng := tensor.NewRNG(seed)
			texts := make([]string, 4)
			for i := range texts {
				buf := make([]byte, 50)
				for j := range buf {
					buf[j] = "ab c"[rng.IntN(4)]
				}
				texts[i] = string(buf)
			}
			b, counts := trainWith(t, split, 20, texts...)
			checkMerges(t, b, counts)
			for range 5 {
				again, againCounts := trainWith(t, split, 20, texts...)
				if !slices.Equal(again.merges, b.merges) || !slices.Equal(againCounts, counts) {
					t.Fatalf("%s, seed %d: merges %v counted %v, then %v counted %v", split, seed, b.merges, counts, again.merges, againCounts)
				}
			}
			for _, s := range texts {
				if back, err := b.Decode(encode(t, b, s)); err != nil || back != s {
					t.Errorf("%s, seed %d: Decode(Encode(%q)) = %q, %v", split, seed, s, back, err)
				}
			}
		}
	}
}

// TestTrainWeights checks that a weight counts as repetition does: adding a
// text with weight m is adding it m times, and doubling every weight doubles
// every count and changes no merge.
func TestTrainWeights(t *testing.T) {
	texts := []string{"hello world", "low lower lowest", "aaaa"}
	weighted, repeated, doubled := NewWords(SplitNone), NewWords(SplitNone), NewWords(SplitNone)
	for i, s := range texts {
		m := int64(i + 1)
		weighted.Add(s, m)
		for range m {
			repeated.Add(s, 1)
		}
		doubled.Add(s, 2*m)
	}
	if !maps.Equal(weighted.Count, repeated.Count) {
		t.Errorf("with weights %v, repeated %v", weighted.Count, repeated.Count)
	}
	b, counts, err := TrainBPE(weighted, 12)
	if err != nil {
		t.Fatal(err)
	}
	b2, counts2, err := TrainBPE(doubled, 12)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(b2.merges, b.merges) {
		t.Errorf("doubled weights merge %v, want %v", b2.merges, b.merges)
	}
	for k := range counts {
		if counts2[k] != 2*counts[k] {
			t.Errorf("merge %d counted %d with doubled weights, want 2 · %d", k, counts2[k], counts[k])
		}
	}

	// A weight changes the order: "cd" added twice beats "ab", which comes first in a tie.
	w := NewWords(SplitNone)
	w.Add("ab", 1)
	w.Add("cd", 2)
	if b, counts, _ := TrainBPE(w, 1); b.merges[0] != (pair{'c', 'd'}) || counts[0] != 2 {
		t.Errorf("first merge %v counted %d, want (c, d) counted 2", b.merges[0], counts[0])
	}
}

// TestTrainOutOfPairs checks that a text with fewer pairs than merges asked
// for is an error: most merges succeed, one more does not.
func TestTrainOutOfPairs(t *testing.T) {
	tests := []struct {
		name  string
		texts []string
		most  int // the most merges the texts allow
	}{
		{"no text", nil, 0},
		{"one byte", []string{"a"}, 0},
		{"two bytes", []string{"ab"}, 1},
		{"two pieces", []string{"ab", "cd"}, 2},
		{"a run", []string{"aaaa"}, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := NewWords(SplitNone)
			for _, s := range tt.texts {
				w.Add(s, 1)
			}
			if _, _, err := TrainBPE(w, tt.most); err != nil {
				t.Errorf("%d merges: %v", tt.most, err)
			}
			b, counts, err := TrainBPE(w, tt.most+1)
			want := fmt.Sprintf("after %d of %d merges", tt.most, tt.most+1)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("%d merges: error %v, want one containing %q", tt.most+1, err, want)
			}
			if b != nil || counts != nil {
				t.Errorf("a tokenizer and the counts %v together with an error", counts)
			}
		})
	}
}

// TestSpecial checks D9 of tasks/06-bpe.md: the i-th special token is the id
// 256 + K + i, right after the merges, whether there are merges or not; it
// changes no merge and no count, and no id of a text; Decode writes it as its
// name; Special finds it by that name and nothing else; and IsSpecial holds
// for its id alone.
func TestSpecial(t *testing.T) {
	const text = "the cat sat on the mat, the rat sat on the hat"
	for _, merges := range []int{0, 5} {
		t.Run(fmt.Sprintf("%d merges", merges), func(t *testing.T) {
			plain, plainCounts := trainOn(t, merges, text)
			b, counts := trainSpecial(t, SplitNone, merges, text, EndOfText, "<|pad|>")
			checkMerges(t, b, counts)
			eot, pad := 256+merges, 256+merges+1
			if b.Size() != pad+1 {
				t.Errorf("Size %d, want %d", b.Size(), pad+1)
			}
			if !slices.Equal(b.merges, plain.merges) || !slices.Equal(counts, plainCounts) {
				t.Errorf("merges %v counted %v, without special tokens %v counted %v", b.merges, counts, plain.merges, plainCounts)
			}
			if got, want := encode(t, b, text), encode(t, plain, text); !slices.Equal(got, want) {
				t.Errorf("Encode(%q) = %v, without special tokens %v", text, got, want)
			}

			lookups := []struct {
				name string
				id   int
				ok   bool
			}{
				{EndOfText, eot, true},
				{"<|pad|>", pad, true},
				{"<|unknown|>", 0, false},
				{"", 0, false},
				{"t", 0, false}, // a token, but not a special one
			}
			for _, tt := range lookups {
				if id, ok := b.Special(tt.name); id != tt.id || ok != tt.ok {
					t.Errorf("Special(%q) = %d, %v, want %d, %v", tt.name, id, ok, tt.id, tt.ok)
				}
			}
			for id := -1; id <= pad+1; id++ { // the bytes, the merges, the two special tokens, and past each end
				if got, want := b.IsSpecial(id), id == eot || id == pad; got != want {
					t.Errorf("IsSpecial(%d) = %v, want %v", id, got, want)
				}
			}

			decodes := []struct {
				ids  []int
				want string
			}{
				{[]int{eot}, EndOfText},
				{[]int{pad}, "<|pad|>"},
				{[]int{'a', eot, 'b', pad, pad}, "a<|endoftext|>b<|pad|><|pad|>"},
			}
			for _, tt := range decodes {
				if got, err := b.Decode(tt.ids); err != nil || got != tt.want {
					t.Errorf("Decode(%v) = %q, %v, want %q", tt.ids, got, err, tt.want)
				}
			}
			if _, err := b.Decode([]int{pad + 1}); err == nil {
				t.Errorf("Decode of %d, past the last special token, gave no error", pad+1)
			}
		})
	}
}

// TestSpecialNotFromText checks that a text cannot inject a control token (D9
// of tasks/06-bpe.md): the name of a special token inside a text encodes as
// the same text does under a tokenizer without special tokens, under each
// split, with merges or without, and with none the ids are the name's bytes.
// Not even a merged token that holds the name's bytes is the special token.
func TestSpecialNotFromText(t *testing.T) {
	const text = "the end<|endoftext|>the end"
	for _, split := range []string{SplitNone, SplitGPT2} {
		for _, merges := range []int{0, 10} {
			t.Run(fmt.Sprintf("%s, %d merges", split, merges), func(t *testing.T) {
				plain, _ := trainWith(t, split, merges, text)
				b, _ := trainSpecial(t, split, merges, text, EndOfText)
				for _, s := range []string{EndOfText, text} {
					if got, want := encode(t, b, s), encode(t, plain, s); !slices.Equal(got, want) {
						t.Errorf("Encode(%q) = %v, without the special token %v", s, got, want)
					}
					roundTrip(t, b, s)
				}
			})
		}
	}

	bytesOnly, _ := trainSpecial(t, SplitGPT2, 0, "", EndOfText)
	if got, want := encode(t, bytesOnly, EndOfText), byteIDs(EndOfText); !slices.Equal(got, want) {
		t.Errorf("Encode(%q) = %v, want its bytes %v", EndOfText, got, want)
	}

	// A text of the name alone: its 13 bytes merge into one token in 12 merges.
	b, _ := trainSpecial(t, SplitNone, 12, EndOfText, EndOfText)
	learned, special := 256+11, 256+12
	if id, _ := b.Special(EndOfText); id != special || b.tokens[learned] != EndOfText {
		t.Fatalf("Special is %d, token %d is %q; want %d, and the name", id, learned, b.tokens[learned], special)
	}
	if got := encode(t, b, EndOfText); !slices.Equal(got, []int{learned}) {
		t.Errorf("Encode(%q) = %v, want the merged token [%d], not the special %d", EndOfText, got, learned, special)
	}
}

// TestByteTokenizer checks the tokenizer of 0 merges: 256 tokens, each byte
// encodes as its value and decodes back, and a text encodes to its bytes.
func TestByteTokenizer(t *testing.T) {
	b, counts := trainOn(t, 0, "any text")
	if b.Size() != 256 || b.Split() != SplitNone || len(counts) != 0 {
		t.Errorf("Size %d, split %q, counts %v; want 256, %q, none", b.Size(), b.Split(), counts, SplitNone)
	}
	for i := range 256 {
		s := string([]byte{byte(i)})
		if ids := encode(t, b, s); !slices.Equal(ids, []int{i}) {
			t.Errorf("Encode(%q) = %v, want [%d]", s, ids, i)
		}
		if back, err := b.Decode([]int{i}); err != nil || back != s {
			t.Errorf("Decode([%d]) = %q, %v, want %q", i, back, err, s)
		}
	}
	tests := []struct {
		s    string
		want []int
	}{
		{"", nil},
		{"ab", []int{'a', 'b'}},
		{"ł", []int{0xC5, 0x82}},
		{"🙂", []int{0xF0, 0x9F, 0x99, 0x82}},
		{"\xffa", []int{0xFF, 'a'}},
	}
	for _, tt := range tests {
		if got := encode(t, b, tt.s); !slices.Equal(got, tt.want) {
			t.Errorf("Encode(%q) = %v, want %v", tt.s, got, tt.want)
		}
	}
}

// TestSavings checks derivation 2: merge k saves s_k tokens, the count of
// its pair if the pair is two different tokens, and at most the count if it
// is (a, a), whose runs of three or more save less than they count. So the
// text after K merges has T₀ − Σ s_k tokens, which is T₀ − Σ counts without
// such runs, and more with one.
func TestSavings(t *testing.T) {
	tests := []struct {
		name   string
		text   string
		merges int
		saved  []int64 // s_k, nil for the counts
	}{
		{"Wikipedia's example: aaa counts 2 and saves 1", "aaabdaaabac", 3, []int64{2, 2, 2}},
		{"a run of four counts 3 and saves 2", "aaaa", 2, []int64{2, 1}},
		{"no runs of three equal tokens", "the cat sat on the mat, the rat sat on the hat", 12, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, counts := trainOn(t, tt.merges, tt.text)
			saved := make([]int64, tt.merges)
			for k, m := range b.merges {
				saved[k] = int64(len(encode(t, prefix(b, k), tt.text)) - len(encode(t, prefix(b, k+1), tt.text)))
				if m.a != m.b && saved[k] != counts[k] || saved[k] > counts[k] {
					t.Errorf("merge %d of %v saves %d tokens, counted %d", k, m, saved[k], counts[k])
				}
			}
			want := tt.saved
			if want == nil {
				want = counts
			}
			if !slices.Equal(saved, want) {
				t.Errorf("merges %q counted %v save %v, want %v", merged(b), counts, saved, want)
			}
			var total int64
			for _, s := range saved {
				total += s
			}
			if got := len(encode(t, b, tt.text)); int64(got) != int64(len(tt.text))-total {
				t.Errorf("%d tokens after %d merges, want %d bytes − %d saved", got, tt.merges, len(tt.text), total)
			}
		})
	}
}

// hardStrings are the hard strings of done-when item 1 of tasks/06-bpe.md,
// which every tokenizer must give back byte for byte: Polish letters, emoji
// and a ZWJ sequence, a combining accent, CRLF, a tab, a no-break space, runs
// of spaces, digits, the special token's name as text, invalid UTF-8, and
// every byte.
var hardStrings = []string{
	"",
	"a",
	"zażółć gęślą jaźń",
	"Litwo! Ojczyzno moja!",
	"🙂",
	"\U0001F469\u200D\U0001F4BB", // 👩‍💻: woman, zero-width joiner, laptop
	"e\u0301te",                  // é decomposed (NFD): e and a combining acute accent
	"a\r\nb",
	"\tif x",
	"a\u00A0b", // a no-break space
	"a   b    ",
	"x 2024 3.14",
	"<|endoftext|>",
	"\xff\xfe",
	"\xc5",     // the first byte of ł alone
	"\x82a",    // the second byte of ł, then a
	"ła\xc5ła", // ł cut short between two whole ones
	allBytes(),
}

// allBytes returns the 256 byte values in order, invalid UTF-8 from 0x80 on.
func allBytes() string {
	var all strings.Builder
	for i := range 256 {
		all.WriteByte(byte(i))
	}
	return all.String()
}

// roundTrip checks that b gives s back, byte for byte (derivation 3 and D5),
// and encodes it to ids of bytes and merged tokens, never a special one (D9).
func roundTrip(t *testing.T, b *BPE, s string) {
	t.Helper()
	ids := encode(t, b, s)
	if back, err := b.Decode(ids); err != nil || back != s {
		t.Errorf("Decode(Encode(%.40q)) = %.40q, %v", s, back, err)
	}
	for _, id := range ids {
		if id < 0 || id >= 256+len(b.merges) {
			t.Fatalf("Encode(%.40q) gives the id %d, want one in [0, 256 + %d)", s, id, len(b.merges))
		}
	}
}

// TestRoundTrip checks that Decode(Encode(s)) == s, byte for byte (derivation
// 3 and D5), for the hard strings under four tokenizers: the bytes; one whose
// first token is half a character, (0x82, 'a') of "ła", which ties with ł =
// (0xC5, 0x82) and comes first; and one of 40 merges of a text that mixes
// Polish, English, typography, emoji and whitespace, under each split.
func TestRoundTrip(t *testing.T) {
	bytesOnly, _ := trainOn(t, 0)
	half, _ := trainOn(t, 3, "ła ła ła ła")
	if merged(half)[0] != "\x82a" {
		t.Fatalf("the first token is %q, want the second byte of ł followed by a", merged(half)[0])
	}
	const text = "Zażółć gęślą jaźń — ła, ła… the cat sat on the mat 🙂🙂🙂\r\n\t2024  1812"
	mixed, counts := trainOn(t, 40, text)
	checkMerges(t, mixed, counts)
	mixedGPT2, counts := trainWith(t, SplitGPT2, 40, text)
	checkMerges(t, mixedGPT2, counts)
	for _, b := range []*BPE{bytesOnly, half, mixed, mixedGPT2} {
		t.Run(fmt.Sprintf("%s, %d merges", b.Split(), len(b.merges)), func(t *testing.T) {
			for _, s := range hardStrings {
				roundTrip(t, b, s)
			}
		})
	}
}

// TestRoundTripSweep is done-when item 1 of tasks/06-bpe.md on the corpora:
// each whole corpus, and the hard strings, come back byte for byte under each
// of the four tokenizers of D15 at each V of the sweep, 256 … 8192, each
// trained on its own: 48 round trips of a corpus. They take a few seconds, so
// the test skips under -short, where TestRoundTripCorpora encodes the corpora
// under smaller tokenizers.
func TestRoundTripSweep(t *testing.T) {
	if testing.Short() {
		t.Skip("encodes the corpora 48 times; run without -short")
	}
	texts := []string{testutil.Corpus(t, "shakespeare"), testutil.Corpus(t, "pan-tadeusz")}
	ws := wordsD15(t)
	for _, name := range tokenizersD15 {
		for _, v := range vocabSizes {
			t.Run(fmt.Sprintf("%s, V = %d", name, v), func(t *testing.T) {
				b, counts := trainV(t, ws[name], v)
				checkMerges(t, b, counts)
				for _, s := range append(texts, hardStrings...) {
					roundTrip(t, b, s)
				}
			})
		}
	}
}

// FuzzRoundTrip checks that any bytes, valid UTF-8 or not, come back byte for
// byte (done-when item 1 of tasks/06-bpe.md), and that Encode gives the ids of
// encodeNaive (D8), under two tokenizers trained once: 500 merges on the train
// chunks of both corpora with GPT-2's split and a special token, which no text
// may reach (D9), and 64 merges on the first 100,000 bytes of each corpus
// without a split, whose tokens cross spaces. The seeds are the hard strings.
func FuzzRoundTrip(f *testing.F) {
	gpt2, _, err := TrainBPE(wordsD15(f)["both"], 500, EndOfText)
	if err != nil {
		f.Fatal(err)
	}
	w := NewWords(SplitNone)
	w.Add(testutil.Corpus(f, "shakespeare")[:100000], 1)
	w.Add(testutil.Corpus(f, "pan-tadeusz")[:100000], 1)
	none, _, err := TrainBPE(w, 64)
	if err != nil {
		f.Fatal(err)
	}
	for _, s := range hardStrings {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		for _, b := range []*BPE{gpt2, none} {
			roundTrip(t, b, s)
			if got, want := encode(t, b, s), b.encodeNaive(s); !slices.Equal(got, want) {
				t.Errorf("%s: Encode(%q) = %v, encodeNaive %v", b.Split(), s, got, want)
			}
		}
	})
}

// TestTrainPrefix checks that training is greedy (D15 of tasks/06-bpe.md):
// the merges of K₁ = 1,000, with their counts, are the first of K₂ = 7,936
// (V = 8192), on the train chunks of each corpus with GPT-2's split. K₂ is
// trained three times, which checks once more that the result does not depend
// on the order of a map, and the fastest of the three must take under 0.2 s
// (done-when item 2; simulation: 25 ms for Shakespeare, 39 ms for the poem).
// That limit is the M3's, so arm64's alone, and it does not hold under the race
// detector or coverage, which slow it past that.
func TestTrainPrefix(t *testing.T) {
	const k1, k2 = 1000, 7936
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			w := chunkWords(t, name, SplitGPT2)
			b1, counts1, err := TrainBPE(w, k1)
			if err != nil {
				t.Fatal(err)
			}
			var b2 *BPE
			var counts2 []int64
			fastest := time.Duration(math.MaxInt64)
			for range 3 {
				start := time.Now()
				b, counts, err := TrainBPE(w, k2)
				fastest = min(fastest, time.Since(start))
				if err != nil {
					t.Fatal(err)
				}
				if b2 != nil && (!slices.Equal(b.merges, b2.merges) || !slices.Equal(counts, counts2)) {
					t.Fatalf("two trainings of %d merges disagree", k2)
				}
				b2, counts2 = b, counts
			}
			checkMerges(t, b2, counts2)
			if !slices.Equal(b2.merges[:k1], b1.merges) || !slices.Equal(counts2[:k1], counts1) {
				t.Errorf("the first %d of %d merges, or their counts, are not those of %d merges trained on their own", k1, k2, k1)
			}
			t.Logf("%d merges in %v, the last counted %d", k2, fastest.Round(100*time.Microsecond), counts2[k2-1])
			if runtime.GOARCH == "arm64" && !testutil.RaceDetector && testing.CoverMode() == "" && !(fastest < 200*time.Millisecond) {
				t.Errorf("%d merges in %v, want under 0.2 s", k2, fastest)
			}
		})
	}
}

// TestRoundTripCorpora encodes each whole corpus with 64 merges trained on its
// first 100,000 bytes, under each split, and decodes it back.
func TestRoundTripCorpora(t *testing.T) {
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		for _, split := range []string{SplitNone, SplitGPT2} {
			t.Run(name+"/"+split, func(t *testing.T) {
				text := testutil.Corpus(t, name)
				b, counts := trainWith(t, split, 64, text[:100000])
				checkMerges(t, b, counts)
				ids := encode(t, b, text)
				if back, err := b.Decode(ids); err != nil || back != text {
					t.Errorf("the round trip changes the text (err = %v)", err)
				}
				if len(ids) >= len(text) {
					t.Errorf("%d tokens for %d bytes", len(ids), len(text))
				}
			})
		}
	}
}

// TestEncodeDecodedIDs checks that BPE is not a bijection (D10): [104, 101]
// decodes to "he", which encodes as the one token "he" once it is one, so
// Encode(Decode(ids)) is not ids.
func TestEncodeDecodedIDs(t *testing.T) {
	b, _ := trainOn(t, 1, "he he he")
	if merged(b)[0] != "he" {
		t.Fatalf("the first merge is %q, want \"he\"", merged(b)[0])
	}
	for _, ids := range [][]int{{'h', 'e'}, {256}} {
		s, err := b.Decode(ids)
		if err != nil || s != "he" {
			t.Errorf("Decode(%v) = %q, %v, want \"he\"", ids, s, err)
		}
		if got := encode(t, b, s); !slices.Equal(got, []int{256}) {
			t.Errorf("Encode(Decode(%v)) = %v, want [256]", ids, got)
		}
	}
}

// TestFirstMergesWithoutSplit trains 24 merges the naive way (trainNaive) on
// the train chunks of each corpus, each chunk one piece (SplitNone), and logs
// them with their counts and the time of one merge (simulation: 4.9 ms for
// Shakespeare's 893,394 bytes, 2.2 ms for the poem's). Without pre-tokenization
// merges cross spaces: Shakespeare's first ones include "e ", "t " and ", ",
// which end one word and lead into the next. A pair inside a word is counted as
// with pre-tokenization, unless an earlier merge took one of its tokens, so
// some counts are the simulation's with GPT-2's split.
func TestFirstMergesWithoutSplit(t *testing.T) {
	testutil.Experiment(t)
	const merges = 24
	tests := []struct {
		name   string
		among  []string         // tokens among the first 24
		counts map[string]int64 // and their counts, the simulation's with pre-tokenization
	}{
		{"shakespeare", []string{"e ", "t ", ", "}, map[string]int64{"ou": 10255, "in": 8524}},
		{"pan-tadeusz", nil, map[string]int64{"ie": 8199, "ł": 8052, "ę": 4470, "ą": 3849, "rz": 3505, "cz": 2985, "ch": 2812}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chunks := trainChunks(t, tt.name)
			w := NewWords(SplitNone)
			n := int(addAll(w, chunks, 1))
			start := time.Now()
			b, counts := trainNaive(w, merges)
			elapsed := time.Since(start)
			checkMerges(t, b, counts)
			tokens := 0
			for _, c := range chunks {
				tokens += len(encode(t, b, c))
			}
			var counted int64
			for _, c := range counts {
				counted += c
			}
			t.Logf("%d train chunks, %d bytes: %d merges in %v, %v per merge", len(chunks), n, merges,
				elapsed.Round(time.Millisecond), (elapsed / merges).Round(10*time.Microsecond))
			t.Logf("%d tokens after them (%.3f bytes per token): %d saved, %d counted", tokens, float64(n)/float64(tokens), n-tokens, counted)
			for k, tok := range merged(b) {
				valid := ""
				if !utf8.ValidString(tok) {
					valid = "  (not valid UTF-8)"
				}
				t.Logf("  %d  %-8q %6d%s", 256+k, tok, counts[k], valid)
			}
			for _, s := range tt.among {
				if !slices.Contains(merged(b), s) {
					t.Errorf("%q is not among the first %d merges", s, merges)
				}
			}
			for s, want := range tt.counts {
				if k := slices.Index(merged(b), s); k < 0 || counts[k] != want {
					t.Errorf("%q is merge %d of the first %d, want it among them counted %d", s, k, merges, want)
				}
			}
		})
	}
}
