package main

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"testing"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// lineText is 1,100 lines of 10 characters: 11 chunks of 1,000, each of 100
// whole lines, of which 9 are train, 1 val and 1 test. Its pieces under GPT-2's
// split are "abcdefghi" and "\n", 900 of each in train. So there are 8 pairs in
// one piece, all with the count 900, and D2's ties decide the merges: ab, cd,
// ef, gh, abcd, efgh, abcdefgh, abcdefghi, and then no pair is left.
var lineText = strings.Repeat("abcdefghi\n", 1100)

// lineConfig is 4 merges on lineText in dir. A line is then the 6 tokens
// ab, cd, ef, gh, i and "\n", for 10 bytes.
func lineConfig(dir string) config {
	return config{data: dir, corpus: "shakespeare", vocab: 260, split: tokenizer.SplitGPT2}
}

var trainTime = regexp.MustCompile(`, (?:trained|read) in \S+\n`)

// output returns what run prints under cfg, with the training time taken out,
// since it is the one thing that changes from run to run.
func output(t *testing.T, cfg config) string {
	t.Helper()
	var b strings.Builder
	if err := run(&b, cfg); err != nil {
		t.Fatalf("run(%+v): %v", cfg, err)
	}
	return trainTime.ReplaceAllString(b.String(), "\n")
}

// TestRun compares the report with what follows from lineText by hand.
func TestRun(t *testing.T) {
	const head = "shakespeare: 11000 bytes in 11 chunks of 1000 characters: train 9000 bytes, val 1000 bytes\n"
	tests := []struct {
		name   string
		change func(*config)
		want   string
	}{
		{"the report", func(*config) {}, head + `tokenizer: V = 260, 4 merges, split gpt2, 2 distinct pieces
count of the last merge: 900
shakespeare: 1.667 bytes per token on train, 1.667 on val
`},
		{"every merge: a piece is one token", func(c *config) { c.vocab = 264 }, head + `tokenizer: V = 264, 8 merges, split gpt2, 2 distinct pieces
count of the last merge: 900
shakespeare: 5.000 bytes per token on train, 5.000 on val
`},
		{"no merges: plain bytes", func(c *config) { c.vocab, c.show = 256, 5 }, head + `tokenizer: V = 256, 0 merges, split gpt2, 2 distinct pieces
shakespeare: 1.000 bytes per token on train, 1.000 on val
`},
		{"-show", func(c *config) { c.show = 2 }, head + `tokenizer: V = 260, 4 merges, split gpt2, 2 distinct pieces
count of the last merge: 900
shakespeare: 1.667 bytes per token on train, 1.667 on val

the first 2 merges: id, token, count
   256 "ab"             900
   257 "cd"             900
`},
		{"-show above the merges", func(c *config) { c.vocab, c.show = 257, 3 }, head + `tokenizer: V = 257, 1 merges, split gpt2, 2 distinct pieces
count of the last merge: 900
shakespeare: 1.111 bytes per token on train, 1.111 on val

the first 1 merges: id, token, count
   256 "ab"             900
`},
		{"-text", func(c *config) { c.text = "abcd\n" }, head + `tokenizer: V = 260, 4 merges, split gpt2, 2 distinct pieces
count of the last merge: 900
shakespeare: 1.667 bytes per token on train, 1.667 on val

"abcd\n": 5 bytes in 3 tokens: id, token
   256 "ab"
   257 "cd"
    10 "\n"
`},
		{"-text, half a character each", func(c *config) { c.vocab, c.text = 256, "ł" }, head + `tokenizer: V = 256, 0 merges, split gpt2, 2 distinct pieces
shakespeare: 1.000 bytes per token on train, 1.000 on val

"ł": 2 bytes in 2 tokens: id, token
   197 "\xc5"
   130 "\x82"
`},
		{"no split", func(c *config) { c.split = tokenizer.SplitNone }, head + `tokenizer: V = 260, 4 merges, split none, 1 distinct pieces
count of the last merge: 900
shakespeare: 1.667 bytes per token on train, 1.667 on val
`},
	}
	dir := testutil.CorpusDir(t, lineText)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := lineConfig(dir)
			tt.change(&cfg)
			if got := output(t, cfg); got != tt.want {
				t.Errorf("output:\n%s\nwant:\n%s", got, tt.want)
			}
		})
	}
}

// TestRunHeldOut: a tokenizer learns from the train chunks alone (D4), and each
// part's bytes per token are its own. Of 11 chunks, the 9 of train are the lines
// of lineText, so their pairs merge into a token per line and a token per
// newline. The val chunk has the same 10 characters per line but 19 bytes, and
// the test chunk other letters: neither shows in the merges, so every byte of
// val is a token.
func TestRunHeldOut(t *testing.T) {
	train, val, test := dataset.Parts(11, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	chunks := make([]string, 11)
	for _, part := range []struct {
		chunks []int
		line   string
	}{{train, "abcdefghi\n"}, {val, "ąćęłńóśźż\n"}, {test, "ABCDEFGHI\n"}} {
		for _, c := range part.chunks {
			chunks[c] = strings.Repeat(part.line, 100)
		}
	}
	cfg := lineConfig(testutil.CorpusDir(t, strings.Join(chunks, "")))
	cfg.vocab = 264
	want := `shakespeare: 11900 bytes in 11 chunks of 1000 characters: train 9000 bytes, val 1900 bytes
tokenizer: V = 264, 8 merges, split gpt2, 2 distinct pieces
count of the last merge: 900
shakespeare: 5.000 bytes per token on train, 1.000 on val
`
	if got := output(t, cfg); got != want {
		t.Errorf("output:\n%s\nwant:\n%s", got, want)
	}
}

// TestRunCounts: merges of different counts. "abab cdcd\n" has the pieces "abab",
// " cdcd" and "\n". In 900 train lines ab and cd tie at 1,800, ab first by D2.
// Then " cd" (the smallest of three pairs at 900), abab and " cdcd" follow, and a
// line is 3 tokens for 10 bytes.
func TestRunCounts(t *testing.T) {
	cfg := lineConfig(testutil.CorpusDir(t, strings.Repeat("abab cdcd\n", 1100)))
	cfg.vocab, cfg.show = 261, 4
	want := `shakespeare: 11000 bytes in 11 chunks of 1000 characters: train 9000 bytes, val 1000 bytes
tokenizer: V = 261, 5 merges, split gpt2, 3 distinct pieces
count of the last merge: 900
shakespeare: 3.333 bytes per token on train, 3.333 on val

the first 4 merges: id, token, count
   256 "ab"             1800
   257 "cd"             1800
   258 " cd"            900
   259 "abab"           900
`
	if got := output(t, cfg); got != want {
		t.Errorf("output:\n%s\nwant:\n%s", got, want)
	}
}

// TestRunSmallestText: 9,001 characters are 10 chunks, the fewest that leave a
// tenth for val.
func TestRunSmallestText(t *testing.T) {
	cfg := lineConfig(testutil.CorpusDir(t, strings.Repeat("abcdefghi\n", 900)+"a"))
	if got := output(t, cfg); !strings.Contains(got, "in 10 chunks") {
		t.Errorf("output lacks 10 chunks:\n%s", got)
	}
}

func TestFileName(t *testing.T) {
	tests := []struct {
		cfg  config
		want string
	}{
		{config{corpus: "shakespeare", vocab: 1024, split: tokenizer.SplitGPT2}, "shakespeare-1024"},
		{config{corpus: "shakespeare,pan-tadeusz", vocab: 4096, split: tokenizer.SplitGPT2}, "shakespeare+pan-tadeusz-4096"},
		{config{corpus: "shakespeare,pan-tadeusz", vocab: 4096, split: tokenizer.SplitGPT2, balance: true}, "shakespeare+pan-tadeusz-4096-balanced"},
		{config{corpus: "pan-tadeusz", vocab: 512, split: tokenizer.SplitNone}, "pan-tadeusz-512-none"},
		{config{corpus: "pan-tadeusz,shakespeare", vocab: 512, split: tokenizer.SplitNone, balance: true}, "pan-tadeusz+shakespeare-512-balanced-none"},
	}
	for _, tt := range tests {
		if got := fileName(tt.cfg); got != tt.want {
			t.Errorf("fileName(%+v) = %q, want %q", tt.cfg, got, tt.want)
		}
	}
}

// readBPE reads the tokenizer's file at path, and checks that its SHA-256 is its
// Hash, which is what a token file names.
func readBPE(t *testing.T, path string) *tokenizer.BPE {
	t.Helper()
	file, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	b, err := tokenizer.ReadBPE(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	if tokenizer.Hash(b) != sha256.Sum256(file) {
		t.Errorf("%s: the Hash of the tokenizer is not the SHA-256 of its file", path)
	}
	return b
}

// checkTokens reads the token file at path, and checks that it names b and that
// its segments decode to the chunks of text.
func checkTokens(t *testing.T, path string, b *tokenizer.BPE, text string) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	toks, err := dataset.ReadTokens(f)
	if err != nil {
		t.Fatal(err)
	}
	if toks.V != b.Size() {
		t.Errorf("%s: V = %d, want %d", path, toks.V, b.Size())
	}
	if toks.Tokenizer != tokenizer.Hash(b) {
		t.Errorf("%s does not name its tokenizer", path)
	}
	segs := dataset.Segments(text, dataset.Chunk)
	if len(toks.Starts) != len(segs) {
		t.Fatalf("%s: %d segments, want %d", path, len(toks.Starts), len(segs))
	}
	for k, seg := range segs {
		r := dataset.SegmentSpan(toks.Starts, len(toks.IDs), k)
		if got, err := b.Decode(dataset.Ints(toks.IDs[r.Lo:r.Hi])); err != nil || got != seg {
			t.Errorf("%s: segment %d decodes to %q, %v, want %q", path, k, got, err, seg)
		}
	}
}

// TestRunFiles: -out writes files that read back: the tokenizer, its hash in the
// token file, and each chunk in its segment. The directory is made if it has to
// be, and the same flags write the same bytes.
func TestRunFiles(t *testing.T) {
	cfg := lineConfig(testutil.CorpusDir(t, lineText))
	cfg.out = filepath.Join(t.TempDir(), "a", "b")
	got := output(t, cfg)

	bpe := filepath.Join(cfg.out, "shakespeare-260.bpe")
	tok := filepath.Join(cfg.out, "shakespeare-260.shakespeare.tok")
	b := readBPE(t, bpe)
	if b.Size() != 260 || b.Split() != tokenizer.SplitGPT2 {
		t.Errorf("V = %d, split %s, want 260, gpt2", b.Size(), b.Split())
	}
	checkTokens(t, tok, b, lineText)
	for _, want := range []string{bpe + ": sha256 ", tok + ": 6600 tokens in 11 segments\n"} {
		if !strings.Contains(got, want) {
			t.Errorf("output lacks %q:\n%s", want, got)
		}
	}

	first := map[string][]byte{}
	for _, path := range []string{bpe, tok} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		first[path] = data
	}
	output(t, cfg)
	for path, data := range first {
		again, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(again, data) {
			t.Errorf("%s changed from one run to the next", path)
		}
	}
}

// TestRunReplacesFiles: a second run into the same directory replaces each file
// by a rename (D5 of tasks/08-tinystories.md), so a file opened before it, as a
// process that maps the tokens holds it, still reads the first run's bytes,
// while the name gives the second run's. No .part file stays. On Windows a file
// that is open cannot be replaced (cli.ReplaceFile), so none is held there.
func TestRunReplacesFiles(t *testing.T) {
	out := t.TempDir()
	cfg := lineConfig(testutil.CorpusDir(t, lineText))
	cfg.out = out
	output(t, cfg)
	paths := []string{filepath.Join(out, "shakespeare-260.bpe"), filepath.Join(out, "shakespeare-260.shakespeare.tok")}
	first := map[string][]byte{}
	opened := map[string]*os.File{}
	for _, path := range paths {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		first[path] = data
		if runtime.GOOS == "windows" {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		opened[path] = f
	}

	cfg = lineConfig(testutil.CorpusDir(t, strings.Repeat("abab cdcd\n", 1100)))
	cfg.out = out
	output(t, cfg)
	for path, f := range opened {
		old, err := io.ReadAll(f)
		if err != nil || !bytes.Equal(old, first[path]) {
			t.Errorf("%s, opened before the second run, reads %d bytes (%v), want the first run's %d", path, len(old), err, len(first[path]))
		}
	}
	for _, path := range paths {
		now, err := os.ReadFile(path)
		if err != nil || bytes.Equal(now, first[path]) {
			t.Errorf("%s holds the first run's bytes (%v), want the second run's", path, err)
		}
	}
	entries, err := os.ReadDir(out)
	if err != nil || len(entries) != len(paths) {
		t.Errorf("%d files in -out (%v), want the %d written", len(entries), err, len(paths))
	}
}

// TestRunNoOut: without -out nothing is written, not even into -data.
func TestRunNoOut(t *testing.T) {
	cfg := lineConfig(testutil.CorpusDir(t, lineText))
	output(t, cfg)
	entries, err := os.ReadDir(cfg.data)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Errorf("%d files in the data directory, want the corpus alone", len(entries))
	}
}

// twoCorpora returns a data directory that holds both corpora, with these texts.
// Neither has a marker of the poem's edition, so the poem's cleaning leaves it
// as it is.
func twoCorpora(t *testing.T, en, pl string) string {
	t.Helper()
	dir := testutil.CorpusDir(t, en)
	src, _ := fetch.Lookup("pan-tadeusz")
	if err := os.WriteFile(filepath.Join(dir, src.File), []byte(pl), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// addTrain adds the train chunks of text to w with the given weight, and returns
// their bytes.
func addTrain(w *tokenizer.Words, text string, weight int64) int64 {
	segs := dataset.Segments(text, dataset.Chunk)
	train, _, _ := dataset.Parts(len(segs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	var n int64
	for _, k := range train {
		w.Add(segs[k], weight)
		n += int64(len(segs[k]))
	}
	return n
}

// enText has 3 times the characters of plText, so that balancing the two changes
// what is merged.
var (
	enText = strings.Repeat("the cat sat on the mat\n", 1500)
	plText = strings.Repeat("zażółć gęślą jaźń\n", 600)
)

// TestRunTwoCorpora: two corpora train one tokenizer, which is that of their
// counts added, or with -balance of each weighted by the other's train bytes
// (D15). The hash of a tokenizer does not hold its counts, so the report's count
// of the last merge is compared too. There is one token file per corpus.
func TestRunTwoCorpora(t *testing.T) {
	dir := twoCorpora(t, enText, plText)
	const merges = 30
	plain := tokenizer.NewWords(tokenizer.SplitGPT2)
	enBytes, plBytes := addTrain(plain, enText, 1), addTrain(plain, plText, 1)
	balanced := tokenizer.NewWords(tokenizer.SplitGPT2)
	addTrain(balanced, enText, plBytes)
	addTrain(balanced, plText, enBytes)

	hashes := map[[32]byte]bool{}
	for _, tt := range []struct {
		balance bool
		name    string
		words   *tokenizer.Words
		note    string // what the report adds to the split
	}{
		{false, "shakespeare+pan-tadeusz-286", plain, ""},
		{true, "shakespeare+pan-tadeusz-286-balanced", balanced, ", balanced"},
	} {
		cfg := config{data: dir, corpus: "shakespeare,pan-tadeusz", balance: tt.balance, vocab: 256 + merges,
			split: tokenizer.SplitGPT2, out: t.TempDir()}
		got := output(t, cfg)

		want, counts, err := tokenizer.TrainBPE(tt.words, merges)
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range []string{
			fmt.Sprintf("30 merges, split gpt2%s, %d distinct pieces", tt.note, len(tt.words.Count)),
			fmt.Sprintf("count of the last merge: %d\n", counts[merges-1]),
		} {
			if !strings.Contains(got, line) {
				t.Errorf("%s: output lacks %q:\n%s", tt.name, line, got)
			}
		}
		b := readBPE(t, filepath.Join(cfg.out, tt.name+".bpe"))
		if tokenizer.Hash(b) != tokenizer.Hash(want) {
			t.Errorf("%s: not the tokenizer of those counts", tt.name)
		}
		hashes[tokenizer.Hash(b)] = true
		checkTokens(t, filepath.Join(cfg.out, tt.name+".shakespeare.tok"), b, enText)
		checkTokens(t, filepath.Join(cfg.out, tt.name+".pan-tadeusz.tok"), b, plText)
	}
	if len(hashes) != 2 {
		t.Error("balancing changed nothing, so this test shows nothing")
	}
}

// TestRunBadFlags: what cannot be run is an error, before anything is read.
func TestRunBadFlags(t *testing.T) {
	tests := []struct {
		name    string
		change  func(*config)
		wantErr string
	}{
		{"a vocabulary below the bytes", func(c *config) { c.vocab = 255 }, "vocab = 255"},
		{"more ids than a uint16 holds", func(c *config) { c.vocab = 65537 }, "vocab = 65537, but an id is a uint16, which holds at most 65536"},
		{"more ids than a uint16 holds, with -out", func(c *config) { c.vocab, c.out = 65537, "out" }, "vocab = 65537, but an id is a uint16"},
		{"an unknown split", func(c *config) { c.split = "bert" }, `unknown split "bert"`},
		{"negative -show", func(c *config) { c.show = -1 }, "show = -1"},
		{"a corpus twice", func(c *config) { c.corpus = "shakespeare,pan-tadeusz,shakespeare" }, "names a corpus twice"},
		{"-balance with one corpus", func(c *config) { c.balance = true }, `"shakespeare" names 1`},
		{"-balance with three corpora", func(c *config) { c.balance, c.corpus = true, "a,b,c" }, `"a,b,c" names 3`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := lineConfig(t.TempDir()) // an empty directory: a corpus read would be another error
			tt.change(&cfg)
			err := run(io.Discard, cfg)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("run = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestRunCorpusOrder: the order of the corpora names other files but trains the
// same tokenizer, with and without -balance, whose weights follow their corpora.
func TestRunCorpusOrder(t *testing.T) {
	dir := twoCorpora(t, enText, plText)
	for _, balance := range []bool{false, true} {
		hashes := map[[32]byte]bool{}
		for _, corpus := range []string{"shakespeare,pan-tadeusz", "pan-tadeusz,shakespeare"} {
			cfg := config{data: dir, corpus: corpus, balance: balance, vocab: 286, split: tokenizer.SplitGPT2, out: t.TempDir()}
			output(t, cfg)
			hashes[tokenizer.Hash(readBPE(t, filepath.Join(cfg.out, fileName(cfg)+".bpe")))] = true
		}
		if len(hashes) != 1 {
			t.Errorf("balance %v: two orders gave two tokenizers", balance)
		}
	}
}

// TestRunDataErrors: errors that come from the data.
func TestRunDataErrors(t *testing.T) {
	short := strings.Repeat("abcdefghi\n", 900) // 9 chunks: a tenth of them is none
	tests := []struct {
		name    string
		dir     string
		change  func(*config)
		wantErr string
	}{
		{"an unknown corpus", testutil.CorpusDir(t, lineText), func(c *config) { c.corpus = "bible" }, `"bible" is not a fetch source`},
		{"no corpus", testutil.CorpusDir(t, lineText), func(c *config) { c.corpus = "" }, `"" is not a fetch source`},
		{"a corpus not fetched", t.TempDir(), func(*config) {}, "run go run ./cmd/fetch"},
		{"the second corpus not fetched", testutil.CorpusDir(t, lineText), func(c *config) { c.corpus = "shakespeare,pan-tadeusz" }, "run go run ./cmd/fetch"},
		{"a text too short for val", testutil.CorpusDir(t, short), func(*config) {}, "shakespeare has 9 chunks of 1000 characters, too few for a val split"},
		{"an empty text", testutil.CorpusDir(t, ""), func(*config) {}, "shakespeare has 0 chunks"},
		{"invalid UTF-8", testutil.CorpusDir(t, "\xff"), func(*config) {}, "not valid UTF-8"},
		{"more merges than pairs", testutil.CorpusDir(t, lineText), func(c *config) { c.vocab = 265 }, "no pair left after 8 of 9 merges"},
		{"the largest V of a token file", testutil.CorpusDir(t, lineText), func(c *config) { c.vocab, c.out = 65536, "out" }, "no pair left after 8 of 65280 merges"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := lineConfig(tt.dir)
			tt.change(&cfg)
			err := run(io.Discard, cfg)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("run = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestRunWriteErrors: a failed write, whichever one it is, is the error that run
// returns, and nothing is written after it. Those of the report stop run before
// it makes a file, and those of the lines about the files come back too.
func TestRunWriteErrors(t *testing.T) {
	cfg := lineConfig(testutil.CorpusDir(t, lineText))
	cfg.show, cfg.text = 2, "abcd"
	cfg.out = t.TempDir()
	all := testutil.FailAfter{N: math.MaxInt}
	if err := run(&all, cfg); err != nil {
		t.Fatal(err)
	}
	const report = 10 // the writes before the first about a file
	if all.Calls != report+2 {
		t.Fatalf("run made %d writes, want %d", all.Calls, report+2)
	}
	for n := range all.Calls {
		cfg.out = filepath.Join(t.TempDir(), "out")
		w := &testutil.FailAfter{N: n}
		if err := run(w, cfg); !errors.Is(err, testutil.ErrWrite) {
			t.Errorf("write %d of %d fails: run = %v, want the write error", n+1, all.Calls, err)
		}
		if w.Calls != n+1 {
			t.Errorf("write %d of %d fails: run made %d writes, want it to stop at once", n+1, all.Calls, w.Calls)
		}
		if _, err := os.Stat(cfg.out); n < report && err == nil {
			t.Errorf("write %d of %d fails: the directory was made", n+1, all.Calls)
		}
	}
}

// TestRunFileErrors: a file that cannot be written is an error. A directory in
// the place of a file makes it so; a file in the place of -out does as well.
func TestRunFileErrors(t *testing.T) {
	notDir := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(notDir, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := lineConfig(testutil.CorpusDir(t, lineText))
	cfg.out = notDir
	if err := run(io.Discard, cfg); err == nil || !strings.Contains(err.Error(), "mkdir") {
		t.Errorf("-out names a file: run = %v, want the error of making the directory", err)
	}

	for _, name := range []string{"shakespeare-260.bpe", "shakespeare-260.shakespeare.tok"} {
		cfg.out = t.TempDir()
		if err := os.Mkdir(filepath.Join(cfg.out, name), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := run(io.Discard, cfg); err == nil {
			t.Errorf("a directory in the place of %s: no error", name)
		}
	}
}
