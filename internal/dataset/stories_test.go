package dataset_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// storyDir returns a new data directory with the files of the fetch sources
// in files, by name.
func storyDir(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, text := range files {
		src, _ := fetch.Lookup(name)
		if err := os.WriteFile(filepath.Join(dir, src.File), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// moreValid returns the end of a valid file of TinyStories whose first
// stories are n: as many stories "x" as make up dataset.TinyStoriesValid.
func moreValid(n int) string {
	return strings.Repeat("\n<|endoftext|>\nx", dataset.TinyStoriesValid-n)
}

// TestStoriesTiny: the files of TinyStories are cut at their separators, the
// pieces trimmed and the empty ones dropped, the train file's stories before
// the valid file's, which are dataset.TinyStoriesValid.
func TestStoriesTiny(t *testing.T) {
	dir := storyDir(t, map[string]string{
		"tinystories":       "\nOnce upon a time.  \n<|endoftext|>\nBen ran.\n\nHe fell.\n<|endoftext|>\n\n<|endoftext|>\nShe said, \"Yo",
		"tinystories-valid": "u don't have to\n<|endoftext|>\n\u200bLily \u0093smiled\u0094.\u00a0" + moreValid(2),
	})
	got, err := dataset.Stories(dir, "tinystories")
	want := []string{"Once upon a time.", "Ben ran.\n\nHe fell.", "She said, \"Yo", "u don't have to", "\u200bLily \u0093smiled\u0094."}
	if err != nil || len(got) != 3+dataset.TinyStoriesValid || !slices.Equal(got[:5], want) || slices.ContainsFunc(got[5:], func(s string) bool { return s != "x" }) {
		t.Errorf("%d stories, err %v; want %q and %d stories x", len(got), err, want, dataset.TinyStoriesValid-2)
	}
}

// TestCleanPolishStories: every story trimmed of white space, a line separator
// at an end included, and the empty ones and every later copy dropped, in
// order; nothing inside a story changes.
func TestCleanPolishStories(t *testing.T) {
	raw := []string{"Ala ma kota. 🐱", " Kot ma Alę.\n", "", "\u2028Zażółć\u200b\u0083\u2028gęślą", "Ala ma kota. 🐱", " \n\u00a0", "Kot ma Alę.", "Koniec."}
	want := []string{"Ala ma kota. 🐱", "Kot ma Alę.", "Zażółć\u200b\u0083\u2028gęślą", "Koniec."}
	if got := dataset.CleanPolishStories(raw); !slices.Equal(got, want) {
		t.Errorf("%q, want %q", got, want)
	}
}

// TestStoriesErrors: an unknown corpus, a file that is missing, a story that
// is not valid UTF-8, a file that is not Parquet, and a data directory that is
// a file.
func TestStoriesErrors(t *testing.T) {
	tests := []struct {
		name, corpus string
		files        map[string]string
		want         string
		notExist     bool
	}{
		{name: "unknown corpus", corpus: "shakespeare", want: `dataset: "shakespeare" is not a corpus of stories: want one of [polishstories tinystories]`},
		{name: "no train file", corpus: "tinystories", want: "run go run ./cmd/fetch tinystories)", notExist: true},
		{name: "no valid file", corpus: "tinystories", files: map[string]string{"tinystories": "a"}, want: "run go run ./cmd/fetch tinystories-valid)", notExist: true},
		{name: "no Parquet file", corpus: "polishstories", want: "run go run ./cmd/fetch polishstories)", notExist: true},
		{name: "invalid UTF-8", corpus: "tinystories", files: map[string]string{"tinystories": "a<|endoftext|>b\xffc", "tinystories-valid": "d" + moreValid(1)}, want: `dataset: tinystories: story 1 is not valid UTF-8: "b\xffc"`},
		{name: "a story too few in the valid file", corpus: "tinystories", files: map[string]string{"tinystories": "a", "tinystories-valid": "d" + moreValid(2)},
			want: "dataset: tinystories: the valid file holds 27629 stories, want the 27630 of the pinned file"},
		{name: "a story too many in the valid file", corpus: "tinystories", files: map[string]string{"tinystories": "a", "tinystories-valid": "d<|endoftext|>e" + moreValid(1)},
			want: "dataset: tinystories: the valid file holds 27631 stories"},
		{name: "not Parquet", corpus: "polishstories", files: map[string]string{"polishstories": "Dawno, dawno temu…"}, want: "dataset: polishstories: parquet: not a Parquet file"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := dataset.Stories(storyDir(t, tt.files), tt.corpus)
			if err == nil || !strings.Contains(err.Error(), tt.want) || errors.Is(err, fs.ErrNotExist) != tt.notExist {
				t.Errorf("%q, err %v; want an error with %q, fs.ErrNotExist %v", got, err, tt.want, tt.notExist)
			}
		})
	}
	notDir := filepath.Join(t.TempDir(), "a file") // a data directory that is a file
	if err := os.WriteFile(notDir, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := dataset.Stories(notDir, "polishstories")
	missing := errors.Is(err, fs.ErrNotExist) || err != nil && strings.Contains(err.Error(), "cmd/fetch")
	if err == nil || missing && runtime.GOOS != "windows" { // which says of a file under a file that it does not exist
		t.Errorf("a data directory that is a file: err %v; want one that is not fs.ErrNotExist, with no command to fetch", err)
	}
	if got := dataset.StoryCorpora(); !slices.Equal(got, []string{"polishstories", "tinystories"}) {
		t.Errorf("StoryCorpora() = %q", got)
	}
	for name, want := range map[string]bool{"polishstories": true, "tinystories": true, "shakespeare": false, "tinystories-valid": false, "": false} {
		if got := dataset.IsStoryCorpus(name); got != want {
			t.Errorf("IsStoryCorpus(%q) = %v, want %v", name, got, want)
		}
	}
}

// storyStarts returns the starts of k stories of 1 to 5 tokens, and their
// total.
func storyStarts(k int, seed uint64) (starts []int, total int) {
	rng := tensor.NewRNG(seed)
	starts = make([]int, k)
	for c := range starts {
		starts[c] = total
		total += 1 + rng.IntN(5)
	}
	return starts, total
}

// storyParts returns the part of each story of a split (0 train, 1 val, 2
// test), and fails t unless every position is in one part and every story
// lies whole in one.
func storyParts(t *testing.T, s dataset.Positions, starts []int, total int) []int {
	t.Helper()
	part := partOf(t, s, total)
	parts := make([]int, len(starts))
	for c := range starts {
		r := dataset.SegmentSpan(starts, total, c)
		parts[c] = part[r.Lo]
		for x := r.Lo; x < r.Hi; x++ {
			if part[x] != parts[c] {
				t.Fatalf("story %d is in parts %d and %d", c, parts[c], part[x])
			}
		}
	}
	return parts
}

// storySplit returns StorySplit of its arguments, and fails t on an error.
func storySplit(t *testing.T, name string, starts []int, total int) dataset.Positions {
	t.Helper()
	s, err := dataset.StorySplit(name, starts, total)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// TestStorySplit: each corpus's split by stories (D4 of
// tasks/08-tinystories.md), with its counts, the same split twice, and the parts
// of StoryParts, story by story.
func TestStorySplit(t *testing.T) {
	t.Run("tinystories", func(t *testing.T) {
		const train = 1000
		starts, total := storyStarts(train+dataset.TinyStoriesValid, 1)
		s := storySplit(t, "tinystories", starts, total)
		parts := storyParts(t, s, starts, total)
		checkStoryParts(t, "tinystories", parts)
		if slices.ContainsFunc(parts[:train], func(p int) bool { return p != 0 }) || slices.Contains(parts[train:], 0) {
			t.Errorf("train holds other stories than the first %d", train)
		}
		_, val, test := dataset.Parts(dataset.TinyStoriesValid, 0.5, 0.5, dataset.SplitSeed)
		if len(val) != 13_815 || len(test) != 13_815 {
			t.Errorf("%d stories in val and %d in test, want 13,815 each", len(val), len(test))
		}
		for p, segs := range [][]int{val, test} {
			for _, c := range segs {
				if parts[train+c] != p+1 {
					t.Fatalf("valid story %d is in part %d, and Parts deals it to %d", c, parts[train+c], p+1)
				}
			}
		}
		if again := storySplit(t, "tinystories", starts, total); !reflect.DeepEqual(again, s) {
			t.Errorf("a second split differs")
		}
		valid := slices.Clone(starts[train:]) // the valid file alone
		for c := range valid {
			valid[c] -= starts[train]
		}
		only := storySplit(t, "tinystories", valid, total-starts[train])
		if only.Train.Len() != 0 || only.Val.Len()+only.Test.Len() != total-starts[train] {
			t.Errorf("the valid stories alone: %d positions in train", only.Train.Len())
		}
	})
	t.Run("polishstories", func(t *testing.T) {
		const k = 38_713
		starts, total := storyStarts(k, 2)
		s := storySplit(t, "polishstories", starts, total)
		parts := storyParts(t, s, starts, total)
		checkStoryParts(t, "polishstories", parts)
		counts := make([]int, 3)
		for _, p := range parts {
			counts[p]++
		}
		if want := []int{34_843, 1_935, 1_935}; !slices.Equal(counts, want) {
			t.Errorf("stories in train, val and test: %v, want %v", counts, want)
		}
		if want := dataset.SegmentSplit(starts, total, 0.05, 0.05, 1); !reflect.DeepEqual(s, want) {
			t.Errorf("the split is not SegmentSplit at 5%% and 5%%, seed 1")
		}
		if again := storySplit(t, "polishstories", starts, total); !reflect.DeepEqual(again, s) {
			t.Errorf("a second split differs")
		}
	})
}

// checkStoryParts fails t unless StoryParts deals the stories of the corpus
// name as parts has them, each story's part (0 train, 1 val, 2 test).
func checkStoryParts(t *testing.T, name string, parts []int) {
	t.Helper()
	train, val, test, err := dataset.StoryParts(name, len(parts))
	if err != nil {
		t.Fatal(err)
	}
	got := make([]int, len(parts))
	for i := range got {
		got[i] = -1
	}
	for p, part := range [][]int{train, val, test} {
		if !slices.IsSorted(part) {
			t.Errorf("part %d of StoryParts is not ascending", p)
		}
		for _, c := range part {
			got[c] = p
		}
	}
	if len(train)+len(val)+len(test) != len(parts) || !slices.Equal(got, parts) {
		t.Errorf("StoryParts deals %d, %d and %d stories, not as StorySplit does", len(train), len(val), len(test))
	}
}

// TestStoryPartsTooFew: tinystories needs at least the stories of its valid
// file, which StoryParts and StorySplit say by an error; with exactly those,
// train is empty.
func TestStoryPartsTooFew(t *testing.T) {
	const want = "dataset: 27629 stories of tinystories, want at least the 27630 of its valid file"
	if train, val, test, err := dataset.StoryParts("tinystories", dataset.TinyStoriesValid-1); err == nil || err.Error() != want || train != nil || val != nil || test != nil {
		t.Errorf("StoryParts of 27,629 stories: %d, %d, %d stories, err %v; want %q", len(train), len(val), len(test), err, want)
	}
	starts, total := storyStarts(dataset.TinyStoriesValid-1, 3)
	if s, err := dataset.StorySplit("tinystories", starts, total); err == nil || err.Error() != want || s.Val.Len() != 0 {
		t.Errorf("StorySplit of 27,629 stories: err %v, want %q", err, want)
	}
	if train, val, test, err := dataset.StoryParts("tinystories", dataset.TinyStoriesValid); err != nil || len(train) != 0 || len(val)+len(test) != dataset.TinyStoriesValid {
		t.Errorf("StoryParts of the valid stories alone: %d, %d, %d stories, err %v", len(train), len(val), len(test), err)
	}
	if train, val, test, err := dataset.StoryParts("polishstories", 0); err != nil || len(train)+len(val)+len(test) != 0 {
		t.Errorf("StoryParts of no Polish story: %d, %d, %d stories, err %v", len(train), len(val), len(test), err)
	}
}

func TestStorySplitBadArgumentsPanic(t *testing.T) {
	starts, total := storyStarts(dataset.TinyStoriesValid, 3)
	tests := []struct {
		name string
		f    func()
		want string
	}{
		{"StorySplit of an unknown corpus", func() { dataset.StorySplit("shakespeare", starts, total) }, `dataset: StoryParts: "shakespeare", n = 27630: want a corpus of stories`},
		{"StorySplit with starts past the total", func() { dataset.StorySplit("polishstories", []int{0, 5}, 4) }, "dataset: StorySplit: starts[1] = 5"},
		{"StoryParts of an unknown corpus", func() { dataset.StoryParts("shakespeare", 1) }, `dataset: StoryParts: "shakespeare", n = 1: want a corpus of stories and n ≥ 0`},
		{"StoryParts of −1 stories", func() { dataset.StoryParts("tinystories", -1) }, `dataset: StoryParts: "tinystories", n = -1`},
		{"StoryParts of −1 Polish stories", func() { dataset.StoryParts("polishstories", -1) }, `dataset: StoryParts: "polishstories", n = -1`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r, _ := recover().(string); !strings.HasPrefix(r, tt.want) {
					t.Errorf("panic %q, want one that starts %q", r, tt.want)
				}
			}()
			tt.f()
		})
	}
}

// TestRealPolishStories reads the stories of PolishStories and logs the
// measurements of step 6 of tasks/08-tinystories.md: its stories, bytes,
// characters and lengths, after the cleaning that its duplicates ask for.
func TestRealPolishStories(t *testing.T) {
	stories := testutil.Stories(t, "polishstories")
	if len(stories) != 38_713 {
		t.Errorf("%d stories, want 38,713: 38,721 rows less 8 later copies", len(stories))
	}
	if sum := sha256.Sum256([]byte(stories[0])); hex.EncodeToString(sum[:]) != "b2d64025101c4bf030661923d9d63a3eb616b769f2c8d0fcabbb4b0f536ce923" {
		t.Errorf("the first story has SHA-256 %x", sum)
	}
	checkStories(t, stories)
	seen := map[string]bool{}
	for i, s := range stories {
		if seen[s] {
			t.Errorf("story %d is a copy of an earlier one", i)
		}
		seen[s] = true
	}
	logLengths(t, "polishstories", stories)
}

// TestRealTinyStories reads the stories of TinyStories V2 and checks them
// against the figures of D3 of tasks/08-tinystories.md. It reads 2.2 GB, so
// it is an experiment.
func TestRealTinyStories(t *testing.T) {
	testutil.Experiment(t)
	stories := testutil.Stories(t, "tinystories")
	if len(stories) != 2_745_125 {
		t.Fatalf("%d stories, want 2,745,125", len(stories))
	}
	n := len(stories) - dataset.TinyStoriesValid
	for _, part := range []struct {
		name           string
		stories        []string
		count, bytes   int
		first, lastEnd string
	}{
		{"train", stories[:n], 2_717_495, 2_185_895_233, "Once upon a time there was a little boy named Ben.", `She said, "Yo`},
		{"valid", stories[n:], 27_630, 22_077_118, "u don't have to be scared of the loud dog", "were very happy."},
	} {
		bytes := 0
		for _, s := range part.stories {
			bytes += len(s)
		}
		last := part.stories[len(part.stories)-1]
		if len(part.stories) != part.count || bytes != part.bytes || !strings.HasPrefix(part.stories[0], part.first) || !strings.HasSuffix(last, part.lastEnd) {
			t.Errorf("%s: %d stories of %d bytes, the first %.50q, the last ending %q; want %d of %d, %q, %q",
				part.name, len(part.stories), bytes, part.stories[0], last[max(0, len(last)-20):], part.count, part.bytes, part.first, part.lastEnd)
		}
	}
	checkStories(t, stories)
	logLengths(t, "tinystories train", stories[:n])
	logLengths(t, "tinystories valid", stories[n:])
}

// checkStories checks the contract of Stories on each story: valid UTF-8,
// non-empty, and no white space at either end.
func checkStories(t *testing.T, stories []string) {
	t.Helper()
	for i, s := range stories {
		first, _ := utf8.DecodeRuneInString(s)
		last, _ := utf8.DecodeLastRuneInString(s)
		if !utf8.ValidString(s) || s == "" || unicode.IsSpace(first) || unicode.IsSpace(last) {
			t.Fatalf("story %d: %.40q … is not valid, or empty, or not trimmed", i, s)
		}
	}
}

// logLengths logs the number of stories, their bytes and characters, and the
// percentiles of their lengths in bytes and characters.
func logLengths(t *testing.T, name string, stories []string) {
	var bytes, chars []int
	sumB, sumC := 0, 0
	for _, s := range stories {
		bytes, chars = append(bytes, len(s)), append(chars, utf8.RuneCountInString(s))
		sumB, sumC = sumB+len(s), sumC+chars[len(chars)-1]
	}
	slices.Sort(bytes)
	slices.Sort(chars)
	pct := func(xs []int, q float64) int { return xs[int(q*float64(len(xs)-1))] }
	for _, l := range []struct {
		unit string
		xs   []int
		sum  int
	}{{"bytes", bytes, sumB}, {"characters", chars, sumC}} {
		t.Logf("%s: %d stories, %d %s; min %d, p1 %d, p10 %d, median %d, mean %.0f, p90 %d, p99 %d, max %d",
			name, len(stories), l.sum, l.unit, l.xs[0], pct(l.xs, 0.01), pct(l.xs, 0.1), pct(l.xs, 0.5),
			float64(l.sum)/float64(len(l.xs)), pct(l.xs, 0.9), pct(l.xs, 0.99), l.xs[len(l.xs)-1])
	}
}

// TestTinyStoriesPrompts reads files of prompts in the part of YAML that the
// paper's file uses: blocks "- |-" of lines indented by two spaces, with empty
// lines inside, spaces kept at either end of a line, the line breaks at a
// block's end stripped, and a file with or without a line break at its end.
func TestTinyStoriesPrompts(t *testing.T) {
	tests := []struct {
		name, file string
		want       []string
	}{
		{"none", "---\n", nil},
		{"empty file", "", nil},
		{"one", "---\n- |-\n  Once upon a time", []string{"Once upon a time"}},
		{"no ---", "- |-\n  a", []string{"a"}},
		{"lines of spaces before the first item", "---\n \n   \n- |-\n  a", []string{"a"}},
		{"a line break at the end", "---\n- |-\n  a\n", []string{"a"}},
		{"empty lines at a block's end", "- |-\n  a\n\n \n  \n- |-\n  b\n\n", []string{"a", "b"}},
		{"empty lines inside", "- |-\n  a\n\n  b\n \n  c", []string{"a\n\nb\n\nc"}},
		{"spaces kept at both ends", "- |-\n  a \n\n   b ", []string{"a \n\n b "}},
		{"a line of spaces past the indentation", "- |-\n  a\n     \n  b", []string{"a\n   \nb"}},
		{"spaces after the indicator", "- |-  \n  a\n- |- \n  b", []string{"a", "b"}},
		{"an empty block", "- |-\n- |-\n  b", []string{"", "b"}},
		{"what looks like YAML inside a block", "- |-\n  - |-\n  key: value", []string{"- |-\nkey: value"}},
		{"not ASCII", "- |-\n  “Hi,” said Lily’s mom…", []string{"“Hi,” said Lily’s mom…"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := dataset.TinyStoriesPrompts(storyDir(t, map[string]string{"tinystories-prompts": tt.file}))
			if err != nil || !slices.Equal(got, tt.want) {
				t.Errorf("%q, %v; want %q", got, err, tt.want)
			}
		})
	}
}

// TestTinyStoriesPromptsErrors: a line that is not part of a list of "- |-"
// blocks names its number, and so do spaces before a block's first text that
// YAML would read as its indentation; invalid UTF-8 names its prompt, and a
// missing file says to fetch it.
func TestTinyStoriesPromptsErrors(t *testing.T) {
	tests := []struct {
		name, file, want string
	}{
		{"a line before the first item", "---\n  a\n- |-\n  b", `line 2, "  a": want "- |-" or a line of its block`},
		{"--- not first", "\n---\n- |-\n  a", `line 2, "---"`},
		{"indented by one space", "- |-\n  a\n b", `line 3, " b"`},
		{"indented by a tab", "- |-\n\ta", `line 2, "\ta"`},
		{"a first line indented by three spaces", "- |-\n   a\n  b", `line 2, "   a": more than two spaces before a block's first text`},
		{"spaces past the indentation above the first text", "- |-\n  a\n- |-\n\n   \n  b", `line 5, "   ": more than two spaces`},
		{"a block that keeps its line breaks", "- |\n  a", `line 1, "- |"`},
		{"a folded block", "- >-\n  a", `line 1, "- >-"`},
		{"a plain scalar", "- a", `line 1, "- a"`},
		{"invalid UTF-8", "- |-\n  a\n- |-\n  b\xff", `prompt 1 is not valid UTF-8: "b\xff"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := dataset.TinyStoriesPrompts(storyDir(t, map[string]string{"tinystories-prompts": tt.file}))
			if err == nil || got != nil || !strings.Contains(err.Error(), "dataset: tinystories-prompts: "+tt.want) {
				t.Errorf("%q, %v; want an error with %q", got, err, tt.want)
			}
		})
	}
	_, err := dataset.TinyStoriesPrompts(t.TempDir())
	if !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), "run go run ./cmd/fetch tinystories-prompts)") {
		t.Errorf("no file: %v, want fs.ErrNotExist and the command that fetches it", err)
	}
}

// TestRealTinyStoriesPrompts reads the paper's 44 prompts from the registered
// file (D15 of tasks/08-tinystories.md), with the paragraphs inside a prompt and
// the space at the end of a line that the file has.
func TestRealTinyStoriesPrompts(t *testing.T) {
	list, err := dataset.TinyStoriesPrompts(testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 44 {
		t.Fatalf("%d prompts, want 44", len(list))
	}
	for k, want := range map[int]string{
		0: "Once upon a time, there lived a bunny in a field. Her name was Lucy. Lucy loved to have feasts and parties with her bunny friends. " +
			"One day, when Lucy was about to leave for a feast at a friend's house, she realized she's starting to feel sick. She was so weak she could",
		2: "Once upon a time, there lived a hamster in the forest. Every day, he would walked around the forest and looking for adventures. " +
			"One day, he heard someone calling out from behind the bushes.\n\nThe hamster listened carefully. He realised that it was a small " +
			"mouse calling out for help. It got stuck under a heavy log and couldn't get out. The hamster immediately realized that",
		43: "Once upon a time, there was a little boy who was always naughty. His mom was always telling him to be good, but he kept " +
			"disobeying her rules and ignoring her warnings. \n\nOne day, he was so naughty that his mom decided to punish him. She told him that he had to",
	} {
		if list[k] != want {
			t.Errorf("prompt %d is\n%q\nwant\n%q", k, list[k], want)
		}
	}
	for k, p := range list {
		if p == "" || strings.TrimSpace(p) != strings.TrimRight(p, " ") || strings.Contains(p, "\n\n\n") {
			t.Errorf("prompt %d: %q", k, p)
		}
	}
}
