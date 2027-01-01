package tokenizer

import (
	"strings"
	"testing"
	"unicode/utf8"

	"tolk/internal/tensor"
)

// fakeTokens is a tokenizer's table of the bytes of each id, which splits "ł"
// (C5 82) and "😀" (F0 9F 98 80) across ids, and has bytes that no character
// starts with or continues.
var fakeTokens = []string{"a", "\xc5", "\x82", "\xf0\x9f", "\x98", "\x80", "\xff", "\xfe", "�", "ł"}

// streamed returns what a Partial returns for the ids of fakeTokens, joined
// with its End, and what it has returned up to each id, before End.
func streamed(ids []int) (all string, after []string) {
	var p Partial
	for _, id := range ids {
		all += p.Add(fakeTokens[id])
		after = append(after, all)
	}
	return all + p.End(), after
}

// TestPartial (D13 of tasks/09-inference.md): a character is returned once its
// bytes are complete, so a token that ends inside one gives nothing of it; a
// byte that cannot be UTF-8 is U+FFFD, a run of them one U+FFFD, across ids
// too, and the first bytes of a character that never completes are U+FFFD at
// the end. U+FFFD's own bytes are a character, which a run of invalid bytes
// after it does not join.
func TestPartial(t *testing.T) {
	for _, tt := range []struct {
		name  string
		ids   []int
		after []string // what is returned up to each id
		all   string
	}{
		{"ł split", []int{0, 1, 2, 0}, []string{"a", "a", "ał", "ała"}, "ała"},
		{"😀 split in three", []int{3, 4, 5}, []string{"", "", "😀"}, "😀"},
		{"an invalid byte", []int{0, 6, 0}, []string{"a", "a�", "a�a"}, "a�a"},
		{"a run across ids", []int{6, 7, 6, 0}, []string{"�", "�", "�", "�a"}, "�a"},
		{"a start that a byte breaks", []int{1, 0}, []string{"", "�a"}, "�a"},
		{"a start broken by an invalid byte", []int{3, 6}, []string{"", "�"}, "�"},
		{"a start that never completes", []int{0, 3, 4}, []string{"a", "a", "a"}, "a�"},
		{"a continuation alone", []int{2, 9}, []string{"�", "�ł"}, "�ł"},
		{"U+FFFD's bytes, then an invalid byte", []int{8, 6, 8}, []string{"�", "��", "���"}, "���"},
		{"nothing", nil, nil, ""},
	} {
		all, after := streamed(tt.ids)
		if all != tt.all || strings.Join(after, "|") != strings.Join(tt.after, "|") {
			t.Errorf("%s: returned %q, %q up to each id; want %q, %q", tt.name, all, after, tt.all, tt.after)
		}
	}
}

// TestPartialRandom: on random ids of fakeTokens, what a Partial returns is
// strings.ToValidUTF8 of their bytes, and up to each id a prefix of it that
// leaves out at most the first bytes of one character: those that have
// arrived and do not yet decide it (utf8.FullRune).
func TestPartialRandom(t *testing.T) {
	rng := tensor.NewRNG(1)
	for range 2000 {
		ids := make([]int, rng.IntN(12))
		var text strings.Builder
		for i := range ids {
			ids[i] = rng.IntN(len(fakeTokens))
			text.WriteString(fakeTokens[ids[i]])
		}
		want := strings.ToValidUTF8(text.String(), "�")
		all, after := streamed(ids)
		if all != want {
			t.Fatalf("ids %v: returned %q, want %q", ids, all, want)
		}
		var sofar strings.Builder // the bytes of the ids so far
		for i, got := range after {
			sofar.WriteString(fakeTokens[ids[i]])
			b := sofar.String()
			waits := 0 // the bytes at the end that do not decide a character yet
			for k := 1; k < utf8.UTFMax && k <= len(b); k++ {
				if utf8.RuneStart(b[len(b)-k]) {
					if !utf8.FullRune([]byte(b[len(b)-k:])) {
						waits = k
					}
					break
				}
			}
			if prefix := strings.ToValidUTF8(b[:len(b)-waits], "�"); got != prefix {
				t.Fatalf("ids %v: up to %d ids returned %q, want %q", ids, i+1, got, prefix)
			}
		}
	}
}
