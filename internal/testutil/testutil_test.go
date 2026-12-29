package testutil

import (
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/tensor"
)

// TestFailAfter: the first N writes succeed and report all their bytes, and from
// then on every write fails and is counted.
func TestFailAfter(t *testing.T) {
	w := &FailAfter{N: 2}
	for call := 1; call <= 4; call++ {
		n, err := w.Write([]byte("abc"))
		if call <= 2 && (n != 3 || err != nil) {
			t.Errorf("write %d = %d, %v, want 3, nil", call, n, err)
		}
		if call > 2 && (n != 0 || !errors.Is(err, ErrWrite)) {
			t.Errorf("write %d = %d, %v, want 0, %v", call, n, err, ErrWrite)
		}
		if w.Calls != call {
			t.Errorf("after write %d, Calls = %d", call, w.Calls)
		}
	}
	if _, err := new(FailAfter).Write(nil); !errors.Is(err, ErrWrite) {
		t.Errorf("the zero value: %v, want %v", err, ErrWrite)
	}
}

// TestNoSuchFile: the words of the error of opening a file that is not there.
func TestNoSuchFile(t *testing.T) {
	_, err := os.Open(filepath.Join(t.TempDir(), "none"))
	if !errors.Is(err, fs.ErrNotExist) || !strings.HasSuffix(err.Error(), ": "+NoSuchFile) {
		t.Errorf("opening a file that does not exist: %v, want its end to be %q", err, NoSuchFile)
	}
}

// TestUnreadable: a file that Unreadable reports as such cannot be opened, for
// want of the right, and any other still holds its bytes. On darwin and linux
// it does so unless the tests run as root.
func TestUnreadable(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	if err := os.WriteFile(path, []byte("abc"), 0o644); err != nil {
		t.Fatal(err)
	}
	unreadable := Unreadable(t, path)
	if want := runtime.GOOS != "windows" && os.Geteuid() != 0; unreadable != want {
		t.Errorf("Unreadable = %v on %s, want %v", unreadable, runtime.GOOS, want)
	}
	if b, err := os.ReadFile(path); unreadable && !errors.Is(err, fs.ErrPermission) || !unreadable && string(b) != "abc" {
		t.Errorf("Unreadable = %v, but reading the file gives %q, %v", unreadable, b, err)
	}
}

func TestRuneCounts(t *testing.T) {
	tests := []struct {
		name string
		s    string
		want map[rune]int
	}{
		{"empty", "", map[rune]int{}},
		{"repeats", "abca", map[rune]int{'a': 2, 'b': 1, 'c': 1}},
		{"counts characters, not bytes", "żż", map[rune]int{'ż': 2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := RuneCounts(tt.s); !maps.Equal(got, tt.want) {
				t.Errorf("RuneCounts(%q) = %v, want %v", tt.s, got, tt.want)
			}
		})
	}
}

// Corpus loads a real corpus, or skips this test if data/ is missing.
func TestCorpus(t *testing.T) {
	if text := Corpus(t, "shakespeare"); len(text) != 1115394 {
		t.Errorf("Tiny Shakespeare has %d bytes, want 1115394", len(text))
	}
}

// TestFetched: the file of a source as cmd/fetch downloads it, the one that
// Corpus reads by dataset.Load's path, open until the test that opened it
// ends; a name outside fetch's registry panics. Skips without the file, as
// Corpus does, so that Fetched is never let skip a file that is there.
func TestFetched(t *testing.T) {
	text := Corpus(t, "shakespeare") // which its cleaning leaves as it is
	before, opened := OpenFiles(), false
	t.Run("open", func(t *testing.T) {
		b, err := io.ReadAll(Fetched(t, "shakespeare"))
		opened = true
		if err != nil || string(b) != text {
			t.Errorf("%d bytes, %v; want Tiny Shakespeare's %d", len(b), err, len(text))
		}
		if n := OpenFiles(); n != before+1 {
			t.Errorf("open files: %d before, %d with the file open", before, n)
		}
	})
	if !opened {
		t.Error("Fetched skipped, though Corpus read the file")
	}
	if n := OpenFiles(); n != before {
		t.Errorf("open files: %d before, %d after the test that opened one", before, n)
	}
	MustPanicWith(t, "Fetched of an unknown name", "testutil: Fetched: no source", func() { Fetched(t, "nonesuch") })
}

// TestChunks: the chunks of a corpus and their parts are phase 4's split. The
// characters of its train chunks, in order, are those of the train positions
// of ChunkSplit with phase 4's values (chunks of 1,000, a tenth each in val
// and test, seed 1), and so for val.
func TestChunks(t *testing.T) {
	for _, name := range []string{"shakespeare", "pan-tadeusz"} {
		t.Run(name, func(t *testing.T) {
			segs, train, val := Chunks(t, name)
			runes := []rune(Corpus(t, name))
			s := dataset.ChunkSplit(len(runes), 1000, 0.1, 0.1, 1)
			for _, part := range []struct {
				name string
				segs []int
				pos  dataset.Ranges
			}{{"train", train, s.Train}, {"val", val, s.Val}} {
				var got strings.Builder
				for _, c := range part.segs {
					got.WriteString(segs[c])
				}
				want := make([]rune, 0, part.pos.Len())
				for _, p := range part.pos.List() {
					want = append(want, runes[p])
				}
				if got.String() != string(want) {
					t.Errorf("%s: the %d chunks hold %d bytes, not the %d characters of ChunkSplit's positions",
						part.name, len(part.segs), got.Len(), part.pos.Len())
				}
			}
		})
	}
}

// TestOneHot: row k has a single 1, in column x[k]; an id outside [0, v)
// panics.
func TestOneHot(t *testing.T) {
	got := OneHot([]int{2, 0, 2}, 3)
	want := []float32{0, 0, 1, 1, 0, 0, 0, 0, 1}
	if !slices.Equal(got.Shape, []int{3, 3}) || !slices.Equal(got.Data, want) {
		t.Errorf("OneHot([2 0 2], 3) = %v, want [3 3] %v", got, want)
	}
	for _, id := range []int{-1, 3} {
		MustPanic(t, fmt.Sprintf("OneHot of id %d over 3", id), func() { OneHot([]int{0, id}, 3) })
	}
}

// TestSpan: the positions from lo up to hi, none if hi is not above lo.
func TestSpan(t *testing.T) {
	tests := []struct {
		lo, hi int
		want   []int
	}{
		{3, 6, []int{3, 4, 5}},
		{0, 1, []int{0}},
		{4, 4, []int{}},
		{5, 2, []int{}},
	}
	for _, tt := range tests {
		if got := Span(tt.lo, tt.hi); !slices.Equal(got, tt.want) {
			t.Errorf("Span(%d, %d) = %v, want %v", tt.lo, tt.hi, got, tt.want)
		}
		if got := SpanRanges(tt.lo, tt.hi); !slices.Equal(got.List(), tt.want) || len(got.Runs()) > 1 {
			t.Errorf("SpanRanges(%d, %d) = %v, want the one run of %v", tt.lo, tt.hi, got, tt.want)
		}
	}
}

// TestRandomText: l ids, all of [0, v) and none outside it, each drawn about
// as often as the others (within 5 standard errors of l/v), and one seed gives
// one text.
func TestRandomText(t *testing.T) {
	const l, v = 7000, 7
	ids := RandomText(tensor.NewRNG(1), l, v)
	if len(ids) != l {
		t.Fatalf("%d ids, want %d", len(ids), l)
	}
	counts := make([]int, v)
	for _, id := range ids {
		if id >= v {
			t.Fatalf("id %d outside [0, %d)", id, v)
		}
		counts[id]++
	}
	p := 1.0 / v
	se := math.Sqrt(l * p * (1 - p))
	for id, n := range counts {
		if z := (float64(n) - l*p) / se; !(math.Abs(z) <= 5) {
			t.Errorf("id %d drawn %d times of %d, %.1f standard errors from %.0f", id, n, l, z, l*p)
		}
	}
	if again := RandomText(tensor.NewRNG(1), l, v); !slices.Equal(again, ids) {
		t.Error("one seed gave two texts")
	}
	if other := RandomText(tensor.NewRNG(2), l, v); slices.Equal(other, ids) {
		t.Error("seeds 1 and 2 gave one text")
	}
}

// TestRNGAfter: the generator of a seed n draws on, and at n = 0 a new one.
func TestRNGAfter(t *testing.T) {
	for _, n := range []int{0, 1, 5} {
		want := tensor.NewRNG(3)
		for range n {
			want.Float64()
		}
		if a, b := RNGAfter(3, n).Float64(), want.Float64(); a != b {
			t.Errorf("n = %d: %v, want %v", n, a, b)
		}
	}
}

// TestIsZero: true for no numbers and for zeros of either sign, false for any
// other number, NaN included.
func TestIsZero(t *testing.T) {
	nan := float32(math.NaN())
	tests := []struct {
		xs   []float32
		want bool
	}{
		{nil, true},
		{[]float32{0, float32(math.Copysign(0, -1)), 0}, true},
		{[]float32{0, 0, 1e-30}, false},
		{[]float32{-2, 0}, false},
		{[]float32{nan}, false},
	}
	for _, tt := range tests {
		if got := IsZero(tt.xs); got != tt.want {
			t.Errorf("IsZero(%v) = %v, want %v", tt.xs, got, tt.want)
		}
	}
}

// TestSame: equal numbers, infinities and zeros of either sign are the same,
// and so are two NaN; a NaN and a number are not, nor are two numbers apart.
func TestSame(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	tests := []struct {
		a, b float64
		want bool
	}{
		{1.5, 1.5, true},
		{inf, inf, true},
		{0, math.Copysign(0, -1), true},
		{nan, nan, true},
		{nan, 1, false},
		{1, nan, false},
		{1, 1 + 1e-15, false},
		{inf, -inf, false},
	}
	for _, tt := range tests {
		if got := Same(tt.a, tt.b); got != tt.want {
			t.Errorf("Same(%v, %v) = %v, want %v", tt.a, tt.b, got, tt.want)
		}
	}
}

// TestSameBits: the same numbers are the same bits, NaN included; zeros of
// either sign, NaNs of other bits, numbers apart and slices of other lengths
// are not.
func TestSameBits(t *testing.T) {
	nan, other := math.Float32frombits(0x7fc00000), math.Float32frombits(0x7fc00001)
	negZero := float32(math.Copysign(0, -1))
	tests := []struct {
		a, b []float32
		want bool
	}{
		{nil, []float32{}, true},
		{[]float32{1.5, -2, 0}, []float32{1.5, -2, 0}, true},
		{[]float32{nan}, []float32{nan}, true},
		{[]float32{0}, []float32{negZero}, false},
		{[]float32{nan}, []float32{other}, false},
		{[]float32{1}, []float32{math.Nextafter32(1, 2)}, false},
		{[]float32{1, 2}, []float32{1}, false},
	}
	for _, tt := range tests {
		if got := SameBits(tt.a, tt.b); got != tt.want {
			t.Errorf("SameBits(%v, %v) = %v, want %v", tt.a, tt.b, got, tt.want)
		}
	}
}

// TestLarger: a larger number or the first NaN takes the place of the
// largest, and nothing takes the place of a NaN; and over a set, the largest
// is NaN wherever the NaN comes.
func TestLarger(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	tests := []struct {
		x, largest float64
		want       bool
	}{
		{2, 1, true},
		{1, 1, false},
		{0, 1, false},
		{inf, 1, true},
		{nan, 1, true},
		{nan, inf, true},
		{nan, nan, false},
		{inf, nan, false},
		{1, nan, false},
	}
	for _, tt := range tests {
		if got := Larger(tt.x, tt.largest); got != tt.want {
			t.Errorf("Larger(%v, %v) = %v, want %v", tt.x, tt.largest, got, tt.want)
		}
	}
	for _, xs := range [][]float64{{nan, 1, 2}, {1, nan, 2}, {1, 2, nan}} {
		var largest float64
		for _, x := range xs {
			if Larger(x, largest) {
				largest = x
			}
		}
		if !math.IsNaN(largest) {
			t.Errorf("the largest of %v is %v, want NaN", xs, largest)
		}
	}
}

// TestNormalMean: the moments of the standard normal, 1, 0, 1, 0, 3 and 15
// for u⁰ … u⁴ and u⁶, and E[cos u] = e^{−1/2}, to 10⁻¹².
func TestNormalMean(t *testing.T) {
	tests := []struct {
		name string
		f    func(float64) float64
		want float64
	}{
		{"1", func(float64) float64 { return 1 }, 1},
		{"u", func(u float64) float64 { return u }, 0},
		{"u²", func(u float64) float64 { return u * u }, 1},
		{"u³", func(u float64) float64 { return u * u * u }, 0},
		{"u⁴", func(u float64) float64 { return math.Pow(u, 4) }, 3},
		{"u⁶", func(u float64) float64 { return math.Pow(u, 6) }, 15},
		{"cos u", math.Cos, math.Exp(-0.5)},
	}
	for _, tt := range tests {
		if got := NormalMean(tt.f); !(math.Abs(got-tt.want) <= 1e-12) {
			t.Errorf("E[%s] = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// recorder is a testing.TB that records failures instead of failing the test.
type recorder struct {
	testing.TB
	failed bool
}

func (r *recorder) Helper()               {}
func (r *recorder) Logf(string, ...any)   {}
func (r *recorder) Errorf(string, ...any) { r.failed = true }

// Fatal records the failure and then panics, as the real one stops the test.
func (r *recorder) Fatal(...any) {
	r.failed = true
	panic("fatal")
}

func TestMustPanic(t *testing.T) {
	var r recorder
	MustPanic(&r, "a panic", func() { panic("boom") })
	if r.failed {
		t.Error("MustPanic failed a function that panics")
	}
	MustPanic(&r, "no panic", func() {})
	if !r.failed {
		t.Error("MustPanic did not fail a function that returns normally")
	}
}

// TestMustPanicWith: a panic with the prefix passes; another panic, a panic
// that is not a string, and none at all fail, an empty prefix too.
func TestMustPanicWith(t *testing.T) {
	for _, tt := range []struct {
		name, prefix string
		f            func()
		fails        bool
	}{
		{"the prefix", "pkg: F:", func() { panic("pkg: F: n = -1") }, false},
		{"an error with the prefix", "pkg: F:", func() { panic(errors.New("pkg: F: bad")) }, false},
		{"another message", "pkg: F:", func() { panic("index out of range") }, true},
		{"no panic", "pkg: F:", func() {}, true},
		{"no panic, an empty prefix", "", func() {}, true},
	} {
		var r recorder
		MustPanicWith(&r, tt.name, tt.prefix, tt.f)
		if r.failed != tt.fails {
			t.Errorf("%s: failed %v, want %v", tt.name, r.failed, tt.fails)
		}
	}
}

// TestFormatRow: each number in the format, one after the other, and nothing for
// no numbers.
func TestFormatRow(t *testing.T) {
	if got, want := FormatRow(" %.1f", []float64{1, -2.25, math.Inf(1)}), " 1.0 -2.2 +Inf"; got != want {
		t.Errorf("FormatRow = %q, want %q", got, want)
	}
	if got := FormatRow(" %.1f", nil); got != "" {
		t.Errorf("FormatRow of no numbers = %q", got)
	}
}

// TestDrawChart: without LLM_CHARTS nothing is drawn; with it, the chart lands
// in that directory, absolute or relative to the root of the repository; a
// chart that cannot be drawn, or a directory that does not exist, fails the test.
func TestDrawChart(t *testing.T) {
	const svg = "<svg/>"
	draw := func(w io.Writer) error {
		_, err := io.WriteString(w, svg)
		return err
	}
	t.Run("off", func(t *testing.T) {
		t.Setenv("LLM_CHARTS", "")
		DrawChart(t, "chart", func(io.Writer) error {
			t.Error("drew a chart without LLM_CHARTS")
			return nil
		})
	})

	// The relative directory lies in this package's, so that the path from the
	// root does not depend on where the temporary directories are.
	abs := t.TempDir()
	rel, err := os.MkdirTemp(".", "charts")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(rel) })
	for _, tt := range []struct{ env, dir string }{{abs, abs}, {filepath.Join("internal", "testutil", rel), rel}} {
		t.Run(tt.env, func(t *testing.T) {
			t.Setenv("LLM_CHARTS", tt.env)
			DrawChart(t, "chart", draw)
			got, err := os.ReadFile(filepath.Join(tt.dir, "chart.svg"))
			if err != nil || string(got) != svg {
				t.Errorf("the chart holds %q, %v, want %q", got, err, svg)
			}
		})
	}

	failures := []struct {
		name, dir string
		draw      func(io.Writer) error
	}{
		{"a chart that fails", abs, func(io.Writer) error { return ErrWrite }},
		{"no such directory", filepath.Join(abs, "missing"), draw},
	}
	for _, tt := range failures {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LLM_CHARTS", tt.dir)
			var r recorder
			MustPanic(t, tt.name, func() { DrawChart(&r, "failed", tt.draw) })
			if !r.failed {
				t.Error("DrawChart did not fail the test")
			}
			if _, err := os.Stat(filepath.Join(abs, "failed.svg")); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("a chart was written (%v)", err)
			}
		})
	}
}

// TestLongExperiment: without LLM_LONG=1 a long experiment skips, with it
// it runs (unless -short, which skips every experiment).
func TestLongExperiment(t *testing.T) {
	for _, tt := range []struct {
		env  string
		runs bool
	}{{"", false}, {"0", false}, {"true", false}, {"1", !testing.Short()}} {
		t.Run("LLM_LONG="+tt.env, func(t *testing.T) {
			t.Setenv("LLM_LONG", tt.env)
			ran := false
			t.Run("experiment", func(t *testing.T) {
				LongExperiment(t)
				ran = true
			})
			if ran != tt.runs {
				t.Errorf("the experiment ran: %v, want %v", ran, tt.runs)
			}
		})
	}
}

// TestOASSTDir: the file of the fetch source oasst1 in a new directory is the
// text given, gzipped, which gzip reads back whole.
func TestOASSTDir(t *testing.T) {
	const file = `{"message_tree_id": "t"}` + "\n"
	dir := OASSTDir(t, file)
	src, _ := fetch.Lookup("oasst1")
	f, err := os.Open(filepath.Join(dir, src.File))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	z, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := io.ReadAll(z); err != nil || string(b) != file {
		t.Errorf("the file reads %q, %v; want %q", b, err, file)
	}
}

// TestGPURequired: a missing GPU fails a test under LLM_GPU_REQUIRED=1, and
// under nothing else.
func TestGPURequired(t *testing.T) {
	for env, fails := range map[string]bool{"1": true, "0": false, "": false} {
		t.Setenv("LLM_GPU_REQUIRED", env)
		var r recorder
		func() {
			defer func() { recover() }() // recorder.Fatal's
			GPURequired(&r, errors.New("no GPU"))
		}()
		if r.failed != fails {
			t.Errorf("LLM_GPU_REQUIRED=%q: failed %v, want %v", env, r.failed, fails)
		}
	}
}

// TestClockStep: the wall clock's step is positive and at most the 15.6 ms of
// Windows's default timer.
func TestClockStep(t *testing.T) {
	if s := ClockStep(); !(0 < s && s <= 15625*time.Microsecond) {
		t.Errorf("the clock's step %v, want within (0, 15.625 ms]", s)
	}
}
