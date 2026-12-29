// Package testutil holds the helpers that the tests of several packages share:
// the gates for experiments and long experiments, the loader of the real
// corpora and a data directory with a small one, a file that cmd/fetch
// downloads, data gzipped and a data directory with OASST1's ready trees, a
// writer that fails, a row of an experiment's table and the writer of its
// chart, one-hot matrices, comparisons of numbers, a mean over the standard
// normal by quadrature, the gradient check of float32 parameters
// (gradcheck.go), a reader of CPU profiles, of all their samples or of those of
// one label (pprof.go), the check that an op gives the same bits at any number
// of workers (parallel.go), the noise floor of a model, from its weights nudged
// by one ulp (floor.go, derivation 6 of tasks/10b-gpu.md), and what the process
// has used, its peak memory, its CPU time and the files it has open (process.go and
// process_windows.go). Only tests import it.
//
// The plans are in tasks/03-bigram.md, in tasks/04-mlp.md for the
// gradient check and OneHot, which moved here from the tests of bigram, and
// for LongExperiment, in tasks/05-deep.md for Same and NormalMean, which
// moved here from the tests of nn, and for Larger, in tasks/05b-studio.md for
// CorpusDir, which moved here from the tests of cmd/bigram, cmd/mlp and
// recipe, and in tasks/06-bpe.md for Chunks and FailAfter, which moved here from
// the tests of the programs, and for DrawChart, from the tests of mlp, in
// tasks/07-gpt.md for FormatRow, from the tests of mlp too, and in
// tasks/08-tinystories.md for ReadProfile, SameAtWorkers, and Stories, from the
// tests of dataset, and in tasks/09-inference.md for MustPanicWith, from the
// tests of gpt, for RNGAfter, for ReadLabeledProfile, for SameBits, from the
// tests of diag, gpt and nn, and for LeastAllocated, and in tasks/10-gpt2.md
// for OpenFiles, from the tests of cmd/train, and for Fetched, from the tests
// of parquet, safetensors, tokenizer and gpt2, in tasks/10b-gpu.md for Nudged
// and Floor, in tasks/11-modern.md for GradStepSwiGLU, the gradient check's
// step for a GPT with SwiGLU, and FloorFactor, which a cache that rolls
// shares with the GPU's tests, and in tasks/12-finetune.md for Gzipped, from
// the tests of testutil's profiles, chat and cmd/tokenize, and OASSTDir, and in
// tasks/12b-cuda.md for GPURequired, NoSuchFile, Unreadable, and CPUTime, from
// the tests of gpt, and ClockStep, from the tests of cuda.
package testutil

import (
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/tensor"
)

// DataDir is the data directory, seen from a test in internal/<pkg> or
// cmd/<prog>. It is not in git, so tests that need it skip when it is missing.
const DataDir = "../../data"

// CheckpointDir is the directory of the checkpoints that phase 8's runs saved
// (cmd/train -save), seen from a test as DataDir is. It is not in git either,
// so tests that read a checkpoint skip without it.
const CheckpointDir = "../../checkpoints"

// Experiment skips t under go test -short. Experiments take seconds; they log
// the numbers for the Results of a phase plan and check what its derivations
// predict.
func Experiment(t testing.TB) {
	t.Helper()
	if testing.Short() {
		t.Skip("experiment; run without -short")
	}
}

// LongExperiment skips t as Experiment does, and also unless the environment
// variable LLM_LONG is 1: experiments that run for more than about a minute
// (D11 of tasks/04-mlp.md), so that go test ./... stays within about two
// minutes. An environment variable and not a test flag, since go test ./...
// -long would fail in every package that does not define the flag.
func LongExperiment(t testing.TB) {
	t.Helper()
	Experiment(t)
	if os.Getenv("LLM_LONG") != "1" {
		t.Skip("long experiment; run with LLM_LONG=1")
	}
}

// Corpus returns the cleaned text of the fetch source name (dataset.Load from
// DataDir), or skips t if the corpus has not been fetched. Any other error
// fails t.
func Corpus(t testing.TB, name string) string {
	t.Helper()
	text, err := dataset.Load(DataDir, name)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return text
}

// Stories returns the stories of the real corpus of stories name
// (dataset.Stories from DataDir), or skips t if it has not been fetched. Any
// other error fails t.
func Stories(t testing.TB, name string) []string {
	t.Helper()
	stories, err := dataset.Stories(DataDir, name)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return stories
}

// Fetched opens the file of the fetch source name in DataDir, as cmd/fetch
// downloads it, and closes it when t ends; or skips t if it has not been
// fetched, with the command that fetches it. Any other error fails t. It
// panics for a name that is not in fetch's registry, a mistake of the test.
func Fetched(t testing.TB, name string) *os.File {
	t.Helper()
	src, ok := fetch.Lookup(name)
	if !ok {
		panic(fmt.Sprintf("testutil: Fetched: no source %q in fetch's registry", name))
	}
	f, err := os.Open(filepath.Join(DataDir, src.File))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("%v (run go run ./cmd/fetch %s)", err, name)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return f
}

// Chunks returns the real corpus name cut into its chunks of dataset.Chunk
// characters (dataset.Segments), with the indices of its train and val chunks
// under phase 4's split (dataset.Parts with dataset.ValFrac, TestFrac and
// SplitSeed), or skips t as Corpus does. The test chunks are left out: no
// experiment reads them (D17 of tasks/06-bpe.md).
func Chunks(t testing.TB, name string) (segs []string, train, val []int) {
	t.Helper()
	segs = dataset.Segments(Corpus(t, name), dataset.Chunk)
	train, val, _ = dataset.Parts(len(segs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed)
	return segs, train, val
}

// CorpusDir returns a new data directory for t in which the file of the
// corpus "shakespeare" is text, which its cleaning leaves as it is: a small
// corpus for the tests of the programs, of recipe and of studio to train on.
func CorpusDir(t testing.TB, text string) string {
	t.Helper()
	src, _ := fetch.Lookup("shakespeare")
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, src.File), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// Gzipped returns data compressed by gzip, as a .gz file that cmd/fetch
// downloads holds it, and as runtime/pprof writes a profile.
func Gzipped(t testing.TB, data []byte) []byte {
	t.Helper()
	var b bytes.Buffer
	z := gzip.NewWriter(&b)
	if _, err := z.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// OASSTDir returns a new data directory for t in which the file of the fetch
// source oasst1 is file, gzipped: OASST1's ready trees, one JSON tree a line,
// for the tests of chat and of the programs that read them.
func OASSTDir(t testing.TB, file string) string {
	t.Helper()
	src, _ := fetch.Lookup("oasst1")
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, src.File), Gzipped(t, []byte(file)), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// Unreadable takes from the file at path, by chmod, the right to read it, and
// reports whether that keeps the process from opening it: not on Windows, whose
// files have a read-only bit and no other, nor for root. A test of a file that
// may not be read asks it first.
func Unreadable(t testing.TB, path string) bool {
	t.Helper()
	if err := os.Chmod(path, 0); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err == nil {
		f.Close()
	}
	return err != nil
}

// ErrWrite is the error of a FailAfter.
var ErrWrite = errors.New("write failed")

// FailAfter is an io.Writer whose first N writes succeed, keeping nothing, and
// every later one fails with ErrWrite. Calls counts the writes, the failed ones
// too, so a test can check that a program stopped at its first failed write.
// The zero value fails at once.
type FailAfter struct{ N, Calls int }

func (w *FailAfter) Write(b []byte) (int, error) {
	w.Calls++
	if w.Calls > w.N {
		return 0, ErrWrite
	}
	return len(b), nil
}

// FormatRow returns xs as a row of a table an experiment logs, each in format.
func FormatRow(format string, xs []float64) string {
	var b strings.Builder
	for _, x := range xs {
		fmt.Fprintf(&b, format, x)
	}
	return b.String()
}

// DrawChart writes the chart that draw draws into $LLM_CHARTS/name.svg when
// the environment variable LLM_CHARTS names a directory that exists, relative
// to the root of the repository unless it is absolute (a phase keeps its charts
// in tasks/NN-name/), and does nothing otherwise. A chart that cannot be drawn
// or written fails t.
func DrawChart(t testing.TB, name string, draw func(io.Writer) error) {
	t.Helper()
	dir := os.Getenv("LLM_CHARTS")
	if dir == "" {
		return
	}
	if !filepath.IsAbs(dir) {
		dir = filepath.Join("..", "..", dir) // a test runs in its package's directory
	}
	var b bytes.Buffer
	if err := draw(&b); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name+".svg")
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("drew %s", path)
}

// RuneCounts returns how many times every character occurs in s.
func RuneCounts(s string) map[rune]int {
	counts := map[rune]int{}
	for _, r := range s {
		counts[r]++
	}
	return counts
}

// OneHot returns the len(x)×v matrix X whose row k is e_{x[k]}, the one-hot
// vector of x[k] (derivation 7 of tasks/03-bigram.md). X·W picks the rows
// x[k] of W, and Xᵀ·D adds row k of D into row x[k]: the products that a
// lookup and its scatter-add compute without the zeros. Only tests build it;
// the models gather rows instead. Panics if an id of x is outside [0, v).
func OneHot(x []int, v int) *tensor.Tensor {
	o := tensor.New(len(x), v)
	for k, i := range x {
		o.Set(1, k, i)
	}
	return o
}

// Span returns the positions lo, lo+1, …, hi−1, none if hi ≤ lo.
func Span(lo, hi int) []int {
	pos := make([]int, 0, max(hi-lo, 0))
	for t := lo; t < hi; t++ {
		pos = append(pos, t)
	}
	return pos
}

// SpanRanges returns the positions of Span(lo, hi) as one run, the train part
// that trainer.Run and gpt.Windows take (D6 of tasks/08-tinystories.md). Panics
// for lo < 0.
func SpanRanges(lo, hi int) dataset.Ranges {
	return dataset.NewRanges(dataset.Range{Lo: lo, Hi: max(lo, hi)})
}

// RandomText returns l ids drawn uniformly from [0, v) with rng, a text for a
// test that needs no corpus, as a model reads it (D5 of tasks/08-tinystories.md).
// v is at most dataset.MaxVocab.
func RandomText(rng *tensor.RNG, l, v int) []uint16 {
	ids := make([]uint16, l)
	for i := range ids {
		ids[i] = uint16(rng.Float64() * float64(v))
	}
	return ids
}

// RNGAfter returns tensor.NewRNG(seed) after n draws of Float64: where a
// generator stands once a sampler that draws one number per id has drawn n
// ids from it (derivation 1 of tasks/09-inference.md).
func RNGAfter(seed uint64, n int) *tensor.RNG {
	rng := tensor.NewRNG(seed)
	for range n {
		rng.Float64()
	}
	return rng
}

// IsZero reports whether every number of xs is 0.
func IsZero(xs []float32) bool {
	return !slices.ContainsFunc(xs, func(x float32) bool { return x != 0 })
}

// Same reports whether a and b are equal, or both NaN: the equality of
// numbers that may be NaN on purpose, a log's missing values or a statistic of
// a diverged layer.
func Same(a, b float64) bool { return a == b || math.IsNaN(a) && math.IsNaN(b) }

// SameBits reports whether a and b hold the same float32s, bit for bit: −0
// differs from +0, and a NaN equals only a NaN of the same bits. It is the
// equality of a result that must be another's to the bit, as a cache's is the
// full pass's (derivation 6 of tasks/09-inference.md).
func SameBits(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
}

// Larger reports whether x takes the place of largest, the largest of a set
// so far: x is above it, or x is the first NaN. So a NaN, once seen, stays the
// largest, as Go's max keeps it, and a tolerance check of the largest error,
// !(largest <= tol), fails on it; with x > largest alone a NaN would be
// passed over.
func Larger(x, largest float64) bool { return x > largest || math.IsNaN(x) && !math.IsNaN(largest) }

// NormalMean returns E[f(u)] for u ~ N(0, 1), the integral of
// f(u)·e^{−u²/2}/√(2π), by Simpson's rule on [−12, 12] in 24,000 intervals.
// The density beyond |u| = 12 is below 10⁻³¹, so an f that grows no faster
// than a low power of u loses nothing there. It is the quadrature of the
// gains and of the variance map of tasks/05-deep.md (D3, derivation 2).
func NormalMean(f func(float64) float64) float64 {
	const lo, hi, n = -12.0, 12.0, 24000
	h := (hi - lo) / n
	var sum float64
	for i := range n + 1 {
		u := lo + float64(i)*h
		w := 2.0
		switch {
		case i == 0 || i == n:
			w = 1
		case i%2 == 1:
			w = 4
		}
		sum += w * f(u) * math.Exp(-u*u/2)
	}
	return sum * h / 3 / math.Sqrt(2*math.Pi)
}

// MustPanic fails t unless f panics. what names the call in the message.
func MustPanic(t testing.TB, what string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", what)
		}
	}()
	f()
}

// MustPanicWith fails t unless f panics with a message that starts with
// prefix, which tells a function's own check from an index out of range
// further on. what names the call in the message.
func MustPanicWith(t testing.TB, what, prefix string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r == nil || !strings.HasPrefix(fmt.Sprint(r), prefix) {
			t.Errorf("%s: panic %v, want one that starts with %q", what, r, prefix)
		}
	}()
	f()
}

// GPURequired fails t with err, the reason that there is no GPU
// (gpu.ErrNoDevice), under LLM_GPU_REQUIRED=1, and does nothing otherwise. A
// test that skips without a GPU, or falls back to the CPU, calls it first, so
// that on a machine whose GPU is what is tested, one that cannot be reached
// does not pass as "ok" (D12 of tasks/12b-cuda.md).
func GPURequired(t testing.TB, err error) {
	t.Helper()
	if os.Getenv("LLM_GPU_REQUIRED") == "1" {
		t.Fatal(err)
	}
}

// ClockStep returns the step by which time.Now moves: about a nanosecond on
// most systems, but on windows/amd64 a tick of the system's timer (0.5 to
// 15.6 ms; 394 µs on the T4's machine), since Go reads the interrupt time
// there. An interval of 7.5 ms on the GPU read 7.3 ms on that clock (step 4
// of tasks/12b-cuda.md), so a test that sets a GPU's time against the wall
// clock's allows one step.
func ClockStep() time.Duration {
	next := func(t time.Time) time.Time {
		for {
			if u := time.Now(); u.Sub(t) > 0 {
				return u
			}
		}
	}
	t := next(time.Now())
	return next(t).Sub(t)
}
