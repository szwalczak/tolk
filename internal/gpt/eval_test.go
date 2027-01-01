package gpt

import (
	"fmt"
	"iter"
	"math"
	"runtime"
	"slices"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/mlp"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// A model trains by trainer.Run, which gpt itself does not import.
var _ trainer.Model = (*Model)(nil)

func TestWindows(t *testing.T) {
	for _, tt := range []struct {
		name string
		pos  []int
		t    int
		want []int
	}{
		{"a stretch", testutil.Span(1, 7), 3, []int{3, 4, 5, 6}},
		{"the text's start needs t ids before an end", testutil.Span(0, 6), 3, []int{3, 4, 5}},
		{"t = 1", []int{0, 1, 2, 5}, 1, []int{1, 2, 5}},
		{"a gap starts the run again", []int{1, 2, 3, 4, 6, 7, 9, 10, 11}, 3, []int{3, 4, 11}},
		{"a run that starts late", []int{10, 11, 12}, 3, []int{12}},
		{"T above the longest run", []int{1, 2, 3, 5, 6}, 4, nil},
		{"no positions", nil, 3, nil},
	} {
		if got := Windows(dataset.RangesOf(tt.pos), tt.t).List(); !slices.Equal(got, tt.want) {
			t.Errorf("%s: Windows(%v, %d) = %v, want %v", tt.name, tt.pos, tt.t, got, tt.want)
		}
	}
}

// TestWindowsDefinition compares Windows with its definition on random positions.
func TestWindowsDefinition(t *testing.T) {
	rng := tensor.NewRNG(1)
	for range 50 {
		var pos []int
		in := make(map[int]bool)
		for p := range 120 {
			if rng.Float64() < 0.8 {
				pos = append(pos, p)
				in[p] = true
			}
		}
		for w := 1; w <= 9; w++ {
			var want []int
			for e := w; e < 120; e++ {
				whole := true
				for p := e - w + 1; p <= e; p++ {
					whole = whole && in[p]
				}
				if whole {
					want = append(want, e)
				}
			}
			if got := Windows(dataset.RangesOf(pos), w).List(); !slices.Equal(got, want) {
				t.Fatalf("Windows(%v, %d) = %v, want %v", pos, w, got, want)
			}
		}
	}
}

// windowsOfList is Windows before phase 8, a walk over a list of positions (D7 of
// tasks/07-gpt.md): the reference that the walk over runs has to give, end for end.
func windowsOfList(pos []int, t int) []int {
	var ends []int
	run := 0 // how many positions in a row end at the current one
	for k, p := range pos {
		if k > 0 && p == pos[k-1]+1 {
			run++
		} else {
			run = 1
		}
		if run >= t && p >= t {
			ends = append(ends, p)
		}
	}
	return ends
}

// TestWindowsAsTheList: Windows over the runs of a part gives the ends that the
// walk over its list gave (D6 of tasks/08-tinystories.md), at T = 1, 64, the longest
// run and above it, on Tiny Shakespeare's split by chunks and on random positions
// with gaps.
func TestWindowsAsTheList(t *testing.T) {
	split := dataset.ChunkSplit(1115394, dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(mlp.MaxContext)
	rng := tensor.NewRNG(1)
	var random []int
	for p := range 5000 {
		if rng.Float64() < 0.98 {
			random = append(random, p)
		}
	}
	for _, tt := range []struct {
		name string
		pos  dataset.Ranges
	}{{"Shakespeare's train", split.Train}, {"Shakespeare's val", split.Val}, {"random", dataset.RangesOf(random)}} {
		longest := 0
		for _, run := range tt.pos.Runs() {
			longest = max(longest, run.Hi-run.Lo)
		}
		t.Logf("%s: %d positions in %d runs, the longest %d", tt.name, tt.pos.Len(), len(tt.pos.Runs()), longest)
		for _, w := range []int{1, 64, longest, longest + 1} {
			got, want := Windows(tt.pos, w).List(), windowsOfList(tt.pos.List(), w)
			if !slices.Equal(got, want) {
				t.Errorf("%s, T = %d: %d ends over the runs, %d over the list, or others", tt.name, w, len(got), len(want))
			}
			if w == longest+1 && len(got) != 0 {
				t.Errorf("%s: %d ends of windows longer than every run", tt.name, len(got))
			}
		}
	}
}

func TestRuns(t *testing.T) {
	const window = 16
	train := slices.Concat(testutil.Span(1, 100), testutil.Span(130, 300), testutil.Span(340, 600))
	ends := Windows(dataset.RangesOf(train), window)
	in := make(map[int]bool)
	for _, p := range train {
		in[p] = true
	}
	for _, tt := range []struct{ s, n int }{{1, 40}, {8, 40}, {16, 40}, {16, 47}, {8, 300}, {16, 1}} {
		reach := make(map[int]bool) // the targets the runs of ends hold
		for _, e := range ends.List() {
			for p := e - tt.s + 1; p <= e; p++ {
				if !in[p] {
					t.Fatalf("s = %d: position %d of the run of %d is not in train", tt.s, p, e)
				}
				reach[p] = true
			}
		}
		got := Runs(ends, tt.s, tt.n, 1)
		if len(got) != tt.n {
			t.Errorf("s = %d: %d positions, want %d", tt.s, len(got), tt.n)
		}
		runs, windows, length := 0, 0, 0 // whole runs, what they cost, the length of this one
		for k, p := range got {
			if k > 0 && p <= got[k-1] {
				t.Errorf("s = %d: position %d follows %d", tt.s, p, got[k-1])
			}
			if !reach[p] {
				t.Errorf("s = %d: position %d is in no end's run", tt.s, p)
			}
			length++
			if k == len(got)-1 || got[k+1] != p+1 {
				runs++
				windows += (length + tt.s - 1) / tt.s
				length = 0
			}
		}
		// Only the last draw can stop short of s, so every whole run but one holds s or more.
		if most := (tt.n + tt.s - 1) / tt.s; runs > most {
			t.Errorf("s = %d: %d runs in %d positions, want at most %d", tt.s, runs, tt.n, most)
		}
		// Draws that overlap join into a longer run, which costs a window per s, and
		// one window can reach over a small gap into the next run.
		if ws := len(walk(got, 600, window, tt.s)); ws > windows {
			t.Errorf("s = %d: %d windows at the stride of the runs, want at most %d", tt.s, ws, windows)
		}
		if again := Runs(ends, tt.s, tt.n, 1); !slices.Equal(got, again) {
			t.Errorf("s = %d: one seed gave %v and %v", tt.s, got, again)
		}
		if other := Runs(ends, tt.s, tt.n, 2); tt.n > 1 && slices.Equal(got, other) {
			t.Errorf("s = %d: seeds 1 and 2 both gave %v", tt.s, got)
		}
	}
}

// TestRunsAll: n above all the runs hold gives them all: every target of a whole
// window at s = t, and no run shorter than t.
func TestRunsAll(t *testing.T) {
	const window = 4
	train := slices.Concat(testutil.Span(5, 12), testutil.Span(20, 23), testutil.Span(30, 34))
	want := slices.Concat(testutil.Span(5, 12), testutil.Span(30, 34)) // 20 … 22 is too short
	if got := Runs(Windows(dataset.RangesOf(train), window), window, 1000, 1); !slices.Equal(got, want) {
		t.Errorf("Runs = %v, want %v", got, want)
	}
}

// TestRunsCut: the last run stops at n, keeping its latest positions, the ones
// next to its end.
func TestRunsCut(t *testing.T) {
	if got, want := Runs(dataset.RangesOf([]int{9}), 4, 3, 1), []int{7, 8, 9}; !slices.Equal(got, want) {
		t.Errorf("Runs = %v, want %v", got, want)
	}
}

// walks are the windows of D8, by hand, on a model of T = 5, in a text of n ids.
var walks = []struct {
	name string
	n    int
	pos  []int
	s    int
	want []window
}{
	{"none", 40, nil, 5, nil},
	{"S = 1", 40, []int{6, 7, 8}, 1, []window{{6, 0, 1}, {7, 1, 2}, {8, 2, 3}}},
	{"S = T/2", 40, []int{6, 7, 8, 9, 10}, 2, []window{{7, 0, 2}, {9, 2, 4}, {11, 4, 5}}},
	{"S = T, with gaps", 40, []int{6, 7, 8, 12, 20, 21, 22, 23, 24, 25, 30, 39}, 5,
		[]window{{10, 0, 3}, {16, 3, 4}, {24, 4, 9}, {29, 9, 10}, {34, 10, 11}, {39, 11, 12}}},
	{"below T, S = 1", 40, []int{1, 2, 3, 4, 5, 6}, 1, []window{{5, 0, 5}, {6, 5, 6}}},
	{"below T, S = T", 40, []int{2, 4, 9, 10}, 5, []window{{6, 0, 2}, {13, 2, 4}}},
	{"the last position", 40, []int{38, 39}, 5, []window{{39, 0, 2}}},
	{"the last position alone", 40, []int{39}, 2, []window{{39, 0, 1}}},
	{"a text shorter than T, S = T", 4, []int{1, 2, 3}, 5, []window{{3, 0, 3}}},
	{"a text shorter than T, S = 1", 4, []int{1, 2, 3}, 1, []window{{3, 0, 3}}},
	{"a text of 2 ids", 2, []int{1}, 3, []window{{1, 0, 1}}},
	{"a repeated position counts twice", 40, []int{7, 7, 8}, 1, []window{{7, 0, 2}, {8, 2, 3}}},
}

func TestWalk(t *testing.T) {
	for _, tt := range walks {
		if got := walk(tt.pos, tt.n, min(5, tt.n-1), tt.s); !slices.Equal(got, tt.want) {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestWalkContexts: on random positions with gaps, the windows cover pos once and
// in order, each inside the text and holding its positions, with the contexts of
// D8.
func TestWalkContexts(t *testing.T) {
	rng := tensor.NewRNG(1)
	for _, c := range []struct{ t, n int }{{1, 60}, {2, 60}, {5, 60}, {8, 60}, {64, 500}, {8, 6}, {8, 2}} {
		for _, s := range []int{1, max(c.t/2, 1), c.t} {
			var pos []int
			for p := 1; p < c.n; p++ {
				if rng.Float64() < 0.4 {
					pos = append(pos, p)
				}
			}
			w := min(c.t, c.n-1)
			from := 0
			for _, win := range walk(pos, c.n, w, s) {
				if win.from != from || win.to <= from {
					t.Fatalf("T = %d, S = %d: window %+v after index %d", c.t, s, win, from)
				}
				from = win.to
				if win.e < w || win.e >= c.n {
					t.Errorf("T = %d, S = %d: end %d in a text of %d", c.t, s, win.e, c.n)
				}
				for _, p := range pos[win.from:win.to] {
					context := p - win.e + w
					if context < 1 || p > win.e {
						t.Errorf("T = %d, S = %d: position %d in the window that ends at %d", c.t, s, p, win.e)
					}
					// The first window has a position's whole past; the others at least T − S + 1.
					if context != p && context < w-s+1 || context > w {
						t.Errorf("T = %d, S = %d: position %d has a context of %d", c.t, s, p, context)
					}
					if s == 1 && context != min(p, w) {
						t.Errorf("T = %d, S = 1: position %d has a context of %d, want %d", c.t, p, context, min(p, w))
					}
				}
			}
			if from != len(pos) {
				t.Errorf("T = %d, S = %d: %d of %d positions scored", c.t, s, from, len(pos))
			}
		}
	}
}

// oneRow scores position p by hand: the loss of its row in the window of t ids
// that ends at e, alone, through the whole head.
func oneRow(m *Model, ids []uint16, p, e, t int) float64 {
	z, v := m.Forward(ids[e-t:e], t), m.Config.V
	row := p - (e - t + 1)
	return nn.SoftmaxCrossEntropy(tensor.FromSlice(z.Data[row*v:(row+1)*v], 1, v), []int{int(ids[p])}, nil, nil)
}

// meanByHand is the mean over positions of one row each, from the windows ws.
func meanByHand(m *Model, ids []uint16, pos []int, ws []window) float64 {
	t := min(m.Config.T, len(ids)-1)
	var sum float64
	for _, w := range ws {
		for _, p := range pos[w.from:w.to] {
			sum += oneRow(m, ids, p, w.e, t)
		}
	}
	return sum / float64(len(pos))
}

// TestBatches: the batches of an evaluation hold the positions of pos once
// each, in order, as walk's windows of t = min(T, len(ids) − 1) ids, at most
// EvalWindows(t) of them a batch: row r of a batch is the place in its
// windows of the id before the position it scores, and its target that
// position's id. Every batch is buf, whose ids stay in the array of the
// first batch (D10 of tasks/08-tinystories.md); a loop that breaks stops the
// batches. It panics at the call, before any batch, and no positions give no
// batch. Shape is the Config.
func TestBatches(t *testing.T) {
	c := Config{V: 50, T: 8, D: 8, Heads: 1, L: 1}
	ids := testutil.RandomText(tensor.NewRNG(1), 300, c.V)
	pos := testutil.Span(1, len(ids))
	var (
		buf     Batch
		targets []int
		first   *uint16 // the array of the first batch's ids
	)
	batches, windows := 0, 0
	ws := walk(pos, len(ids), c.T, 1)
	for b := range c.Batches(&buf, ids, pos, 1) {
		if b != &buf || b.T != c.T || len(b.IDs)%b.T != 0 || len(b.IDs)/b.T > c.EvalWindows(b.T) {
			t.Fatalf("batch %d: %d ids in windows of %d, want buf in at most %d windows of T = %d",
				batches, len(b.IDs), b.T, c.EvalWindows(c.T), c.T)
		}
		for k, r := range b.Rows {
			w := ws[windows+r/b.T]
			p := pos[len(targets)+k]
			if r%b.T != p-(w.e-b.T+1) || b.IDs[r] != ids[p-1] || b.Targets[k] != int(ids[p]) {
				t.Fatalf("batch %d, row %d at %d: not position %d of the window ending at %d", batches, k, r, p, w.e)
			}
		}
		if batches == 0 {
			first = &b.IDs[0]
		} else if &b.IDs[0] != first {
			t.Fatalf("batch %d: its ids left the array of the first batch's", batches)
		}
		targets = append(targets, b.Targets...)
		windows += len(b.IDs) / b.T
		batches++
	}
	if want := (len(ws) + lossBatch - 1) / lossBatch; batches != want || windows != len(ws) || len(targets) != len(pos) {
		t.Errorf("%d batches of %d windows scoring %d positions, want %d of %d scoring %d",
			batches, windows, len(targets), want, len(ws), len(pos))
	}
	n := 0
	for range c.Batches(&buf, ids, pos, 1) {
		if n++; n == 2 {
			break
		}
	}
	if n != 2 {
		t.Errorf("a loop that breaks at its second batch saw %d", n)
	}
	for range c.Batches(&buf, ids, nil, 1) {
		t.Error("no positions gave a batch")
	}
	for _, tt := range []struct {
		name string
		pos  []int
		s    int
	}{
		{"a stride of 0", pos, 0},
		{"a stride past T", pos, c.T + 1},
		{"positions out of order", []int{5, 4}, 1},
		{"position 0", []int{0, 1}, 1},
		{"a position past the text", []int{len(ids)}, 1},
	} {
		testutil.MustPanicWith(t, tt.name, "gpt: evaluation: ", func() { c.Batches(&buf, ids, tt.pos, tt.s) })
	}
	if m := New(c, tensor.NewRNG(1)); m.Shape() != c {
		t.Errorf("Shape() = %+v, want the Config %+v", m.Shape(), c)
	}
}

// TestLossAtByHand: the loss of the table of D8's windows is the mean over its
// positions of one row each.
func TestLossAtByHand(t *testing.T) {
	c := small(2)
	m := New(c, tensor.NewRNG(1))
	for _, tt := range walks {
		if len(tt.pos) == 0 {
			continue
		}
		ids := testutil.RandomText(tensor.NewRNG(2), tt.n, c.V)
		got, want := m.LossAt(ids, tt.pos, tt.s), meanByHand(m, ids, tt.pos, tt.want)
		if !(math.Abs(got-want) <= 1e-12) {
			t.Errorf("%s: LossAt = %v, by hand %v", tt.name, got, want)
		}
	}
}

// TestLossAtWeighsRows: batches that score different numbers of rows count by their
// rows: 33 windows of one position, so one batch of 32 rows, then one batch of 2
// windows with 6 rows.
func TestLossAtWeighsRows(t *testing.T) {
	c := small(1)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 400, c.V)
	var pos []int
	var ws []window
	for k := range 33 {
		p := 6 + 10*k
		pos = append(pos, p)
		ws = append(ws, window{p + 4, k, k + 1})
	}
	pos = append(pos, testutil.Span(350, 355)...)
	ws = append(ws, window{354, 33, 38})
	got, want := m.LossAt(ids, pos, c.T), meanByHand(m, ids, pos, ws)
	if !(math.Abs(got-want) <= 1e-12) {
		t.Errorf("LossAt = %v, by hand %v", got, want)
	}
}

// TestShortContexts: a position below T is read from the first window, and its row
// is the row of a window cut at p, by causality.
func TestShortContexts(t *testing.T) {
	c := small(2)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 30, c.V)
	for p := 1; p < c.T; p++ {
		got, want := m.Losses(ids, []int{p})[0], oneRow(m, ids, p, p, p)
		if got != want {
			t.Errorf("position %d: %v, and %v from a window cut there", p, got, want)
		}
	}
}

// TestLosses: at S = 1 the mean of the losses is LossAt's, a position's loss does
// not depend on the others, to the bit, and a text shorter than T is scored whole.
func TestLosses(t *testing.T) {
	c := small(2)
	m := New(c, tensor.NewRNG(1))
	for _, n := range []int{100, c.T + 1, c.T, 2} {
		ids := testutil.RandomText(tensor.NewRNG(uint64(n)), n, c.V)
		pos := testutil.Span(1, n)
		losses := m.Losses(ids, pos)
		if len(losses) != len(pos) {
			t.Fatalf("n = %d: %d losses for %d positions", n, len(losses), len(pos))
		}
		var sum float64
		for k, p := range pos {
			sum += losses[k]
			if !(losses[k] > 0) {
				t.Errorf("n = %d: position %d has the loss %v", n, p, losses[k])
			}
			if alone := m.Losses(ids, []int{p})[0]; alone != losses[k] {
				t.Errorf("n = %d: position %d has %v among the others and %v alone", n, p, losses[k], alone)
			}
		}
		if got, want := m.LossAt(ids, pos, 1), sum/float64(len(pos)); !(math.Abs(got-want) <= 1e-12) {
			t.Errorf("n = %d: LossAt at S = 1 is %v, the mean of Losses %v", n, got, want)
		}
	}
	if got := m.Losses([]uint16{1, 2}, nil); len(got) != 0 {
		t.Errorf("no positions gave %v", got)
	}
}

// TestLossesAt: at every stride the loss of each position is that of its row in
// LossAt's window, nn.SoftmaxCrossEntropy of that row alone, to the bit, though a
// batch's rows go through nn.CrossEntropy at once (step 6c of tasks/10-gpt2.md),
// so their mean is LossAt; at S = 1 they are Losses, to the bit. A position's
// loss at S = T/2 depends on where its window starts, so alone it may differ
// from among the others, and does for some.
func TestLossesAt(t *testing.T) {
	c := small(2)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(3), 100, c.V)
	pos := slices.DeleteFunc(testutil.Span(1, 100), func(p int) bool { return p%9 == 4 })
	if a, b := m.LossesAt(ids, pos, 1), m.Losses(ids, pos); !slices.Equal(a, b) {
		t.Error("LossesAt at S = 1 is not Losses")
	}
	for s := 1; s <= c.T; s++ {
		losses := m.LossesAt(ids, pos, s)
		if len(losses) != len(pos) {
			t.Fatalf("S = %d: %d losses for %d positions", s, len(losses), len(pos))
		}
		var sum float64
		for _, w := range walk(pos, len(ids), c.T, s) {
			for k := w.from; k < w.to; k++ {
				sum += losses[k]
				if alone := oneRow(m, ids, pos[k], w.e, c.T); losses[k] != alone {
					t.Errorf("S = %d: position %d has %v, and %v from its row alone", s, pos[k], losses[k], alone)
				}
			}
		}
		if got, want := sum/float64(len(losses)), m.LossAt(ids, pos, s); !(math.Abs(got-want) <= 1e-12) {
			t.Errorf("S = %d: the losses' mean is %v, LossAt %v", s, got, want)
		}
	}
	alone := 0 // the positions whose loss alone differs at S = T/2
	half := m.LossesAt(ids, pos, c.T/2)
	for k, p := range pos {
		if m.LossesAt(ids, []int{p}, c.T/2)[0] != half[k] {
			alone++
		}
	}
	if alone == 0 {
		t.Errorf("at S = %d every position has its loss alone, as at S = 1", c.T/2)
	}
}

// TestLossStride: Loss is LossAt at T/2, and at 1 when T/2 is 0.
func TestLossStride(t *testing.T) {
	for _, tt := range []struct{ t, s int }{{1, 1}, {2, 1}, {5, 2}, {8, 4}} {
		c := Config{V: 7, T: tt.t, D: 12, Heads: 3, L: 1}
		m := New(c, tensor.NewRNG(1))
		ids := testutil.RandomText(tensor.NewRNG(2), 60, c.V)
		pos := slices.DeleteFunc(testutil.Span(1, 60), func(p int) bool { return p%7 == 3 })
		if got, want := m.Loss(ids, pos), m.LossAt(ids, pos, tt.s); got != want {
			t.Errorf("T = %d: Loss = %v, LossAt at S = %d is %v", tt.t, got, tt.s, want)
		}
	}
}

// TestLossDraws: Loss draws no random numbers from the generator that built the
// model, gives the same bits twice, and evaluating leaves every Grad as it is,
// which trainer.Model asks.
func TestLossDraws(t *testing.T) {
	c := small(1)
	rng, same := tensor.NewRNG(1), tensor.NewRNG(1)
	m := New(c, rng)
	New(c, same)
	ids, ends := batch(2, c, 3)
	pos := testutil.Span(1, len(ids))
	m.LossGrad(ids, ends)
	before := grads(m)
	if a, b := m.Loss(ids, pos), m.Loss(ids, pos); a != b {
		t.Errorf("Loss gave %v and %v", a, b)
	}
	m.Losses(ids, pos)
	m.Sample(tensor.NewRNG(3), ids[:2], 2, nil)
	if a, b := rng.Float64(), same.Float64(); a != b {
		t.Errorf("the generator moved: %v, want %v", a, b)
	}
	for i, g := range grads(m) {
		if !slices.Equal(g, before[i]) {
			t.Errorf("evaluating changed the gradient of parameter %d", i)
		}
	}
}

// fullHead is LossAt with every row through the head, tied or not, and the scored
// rows picked out of Z afterwards: the same batches, so the same sums.
func fullHead(m *Model, ids []uint16, pos []int, s int) float64 {
	t, v := min(m.Config.T, len(ids)-1), m.Config.V
	var sum float64
	for batch := range slices.Chunk(walk(pos, len(ids), t, s), m.Config.EvalWindows(t)) {
		var x []uint16
		var y []int
		for _, w := range batch {
			x = append(x, ids[w.e-t:w.e]...)
		}
		z := m.Forward(x, t)
		var picked []float32
		for b, w := range batch {
			for _, p := range pos[w.from:w.to] {
				r := b*t + p - (w.e - t + 1)
				picked = append(picked, z.Data[r*v:(r+1)*v]...)
				y = append(y, int(ids[p]))
			}
		}
		sum += float64(len(y)) * nn.SoftmaxCrossEntropy(tensor.FromSlice(picked, len(y), v), y, nil, nil)
	}
	return sum / float64(len(pos))
}

// TestScoredRows: only the scored rows pass the head, and the number is the same,
// to the bit, with every row through it.
func TestScoredRows(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2))} {
		m := New(c, tensor.NewRNG(1))
		ids := testutil.RandomText(tensor.NewRNG(2), 300, c.V)
		pos := slices.DeleteFunc(testutil.Span(1, 300), func(p int) bool { return p%11 < 3 })
		for _, s := range []int{1, c.T / 2, c.T} {
			if got, want := m.LossAt(ids, pos, s), fullHead(m, ids, pos, s); got != want {
				t.Errorf("untied = %v, S = %d: %v with the scored rows, %v with all", c.Untied, s, got, want)
			}
		}
	}
}

// evalShapes are the rows of D8's table of tasks/10-gpt2.md: a model, the
// length t of its windows, and the windows of a batch that EvalWindows gives.
// The models of phases 7 to 9, each shape that a run or a checkpoint of theirs
// has, are earlier, at their own T.
var evalShapes = []struct {
	name    string
	c       Config
	t, want int
	earlier bool
}{
	{"phase 7", Config{V: 1024, T: 64, D: 128, Heads: 4, L: 4}, 64, 32, true},
	{"phase 7's sweep", Config{V: 1024, T: 64, D: 64, Heads: 4, L: 4}, 64, 32, true},
	{"S", Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}, 256, 32, true},
	{"Polish S", Config{V: 4096, T: 512, D: 128, Heads: 4, L: 4}, 512, 32, true},
	{"M wider", wideM, 256, 32, true},
	{"M deeper", Config{V: 4096, T: 256, D: 192, Heads: 6, L: 6}, 256, 32, true},
	{"Polish M", Config{V: 4096, T: 512, D: 256, Heads: 8, L: 4}, 512, 32, true},
	{"GPT-2", gpt2Shape, 1024, 1, false},
	{"GPT-2 on LAMBADA's longest passage", gpt2Shape, 224, 12, false},
	{"GPT-2 on one id", gpt2Shape, 1, 32, false},
	{"GPT-2 large", Config{V: 50257, T: 1024, D: 1280, Heads: 20, L: 36}, 1024, 1, false},
}

// TestEvalWindows: D8's table of tasks/10-gpt2.md. Each row's windows are
// EvalWindows', and its kept memory is logged. Every model of phases 7 to 9
// keeps lossBatch windows at every t up to its T, so their batches, and every
// number they log, are those of before D8. GPT-2 runs one window of 1024 a
// batch, ⌊2.95/1.55⌋ (step 6c), and 12 of LAMBADA's longest passage, ⌊12.5⌋.
// A window of GPT-2's large model is past the budget alone, and still runs,
// one a batch. GPT-2's window is derivation 7's, by hand:
// 4·12·1024·(12·1024 + 25·768) bytes; and S's with SwiGLU, whose MLP keeps
// 2h + h numbers a row in the place of 4d + 4d (step 5 of tasks/11-modern.md):
// 4·4·256·(4·256 + 17·128 + 3·336), at h = 336. TestKeptPerRow's measurement
// cannot tell that from 25d, 16 numbers a row apart.
func TestEvalWindows(t *testing.T) {
	if got, want := gpt2Shape.windowBytes(1024), int64(49_152*31_488); got != want {
		t.Errorf("GPT-2's window keeps %d bytes, want %d", got, want)
	}
	s := Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4, Act: "swiglu"}
	if got, want := s.windowBytes(256), int64(4_096*4_208); got != want {
		t.Errorf("S's window with SwiGLU keeps %d bytes, want %d", got, want)
	}
	for _, s := range evalShapes {
		c := s.c
		kept := c.windowBytes(s.t)
		got := c.EvalWindows(s.t)
		t.Logf("%s (L = %d, H = %d, d = %d), t = %d: %.1f MB a window, %d windows, %.2f GB",
			s.name, c.L, c.Heads, c.D, s.t, float64(kept)/1e6, got, float64(int64(got)*kept)/1e9)
		if got != s.want {
			t.Errorf("%s: EvalWindows(%d) = %d, want %d", s.name, s.t, got, s.want)
		}
		for tt := 1; s.earlier && tt <= c.T; tt++ {
			if got := c.EvalWindows(tt); got != lossBatch {
				t.Errorf("%s: EvalWindows(%d) = %d, want lossBatch = %d", s.name, tt, got, lossBatch)
			}
		}
	}
}

// TestDivergedEvaluation: a model that diverged gives a loss that is not finite
// and no panic, which trainer.Point.Diverged reads, and Sample panics. A whole row
// of the head goes bad, for a logit that is not finite whatever the signs of Y:
// +Inf in one entry alone gives −Inf on a negative number, a token of p = 0.
func TestDivergedEvaluation(t *testing.T) {
	c := small(1)
	ids := testutil.RandomText(tensor.NewRNG(2), 30, c.V)
	finite := func(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
	for _, bad := range []float64{math.NaN(), math.Inf(1)} {
		m := New(c, tensor.NewRNG(1))
		for j := range c.D {
			m.Head.W.Data[j] = float32(bad)
		}
		if loss := m.Loss(ids, []int{6, 7}); finite(loss) {
			t.Errorf("%v in the head: Loss = %v", bad, loss)
		}
		if l := m.Losses(ids, []int{6}); finite(l[0]) {
			t.Errorf("%v in the head: Losses = %v", bad, l)
		}
		testutil.MustPanicWith(t, "Sample", "nn: Sampler.Draw", func() { m.Sample(tensor.NewRNG(3), []uint16{1, 2}, 1, nil) })
	}
}

func TestEvaluationPanics(t *testing.T) {
	c := small(1)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 30, c.V)
	outside := slices.Clone(ids)
	outside[8] = uint16(c.V)
	last := slices.Clone(ids)
	last[29] = uint16(c.V) // a target, and no window's input
	const check = "gpt: evaluation"
	for _, tt := range []struct {
		name   string
		ids    []uint16
		pos    []int
		prefix string
	}{
		{"position 0", ids, []int{0, 1}, check},
		{"a position past the text", ids, []int{29, 30}, check},
		{"out of order", ids, []int{8, 7}, check},
		{"an id outside [0, V)", outside, []int{10}, "nn: "},
		{"a target outside [0, V)", last, []int{29}, "nn: "},
	} {
		testutil.MustPanicWith(t, "LossAt: "+tt.name, tt.prefix, func() { m.LossAt(tt.ids, tt.pos, 1) })
		testutil.MustPanicWith(t, "Losses: "+tt.name, tt.prefix, func() { m.Losses(tt.ids, tt.pos) })
	}
	for _, s := range []int{-1, 0, c.T + 1} {
		testutil.MustPanicWith(t, "stride", check, func() { m.LossAt(ids, []int{7}, s) })
	}
	testutil.MustPanicWith(t, "no positions", "gpt: LossAt", func() { m.LossAt(ids, nil, 1) })
	testutil.MustPanicWith(t, "Loss, no positions", "gpt: LossAt", func() { m.Loss(ids, nil) })
}

func TestWindowsAndRunsPanics(t *testing.T) {
	testutil.MustPanicWith(t, "t = 0", "gpt: Windows", func() { Windows(dataset.RangesOf([]int{1, 2}), 0) })
	testutil.MustPanicWith(t, "s = 0", "gpt: Runs", func() { Runs(dataset.RangesOf([]int{5}), 0, 1, 1) })
	testutil.MustPanicWith(t, "n = 0", "gpt: Runs", func() { Runs(dataset.RangesOf([]int{5}), 1, 0, 1) })
	testutil.MustPanicWith(t, "no ends", "gpt: Runs", func() { Runs(dataset.Ranges{}, 1, 1, 1) })
	testutil.MustPanicWith(t, "a run to position 0", "gpt: Runs", func() { Runs(dataset.RangesOf([]int{3, 9}), 4, 1, 1) })
}

// byHand is a sample through Forward and every row of the head, from the
// definition of D14 of tasks/07-gpt.md: each id drawn by s from the logits of
// the last row of its window, and for a nil s by nn.Draw of nn.Softmax, the
// draw of phase 7. The window starts as the last T ids of prompt, and each id
// drawn joins it, after a full window has dropped its first shift ids (D7 of
// tasks/09-inference.md). At shift = 1 the window is the last T ids of the text,
// Sample's definition. It returns the ids, and a copy of each row of logits
// that they were drawn from.
func byHand(m *Model, rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler, shift int) (ids []uint16, logits [][]float32) {
	v, t := m.Config.V, m.Config.T
	window := slices.Clone(prompt[max(len(prompt)-t, 0):])
	for range n {
		z := m.Forward(window, len(window))
		last := tensor.FromSlice(slices.Clone(z.Data[(len(window)-1)*v:]), 1, v)
		var id int
		if s == nil {
			id = nn.Draw(nn.Softmax(last).Data, rng.Float64())
		} else {
			id = s.Draw(last.Data, rng.Float64())
		}
		ids, logits = append(ids, uint16(id)), append(logits, last.Data)
		if len(window) == t {
			window = window[shift:]
		}
		window = append(window, uint16(id))
	}
	return ids, logits
}

// drawsAsByHand fails t, at the first id that differs, unless the first
// len(want) ids of gen are want, each drawn from logits[k] to the bit. The
// logits of an id are m's buffer as it stands when gen yields the id, read in
// the loop's body, before the next id. The range is stopped after them.
func drawsAsByHand(t *testing.T, what string, m *Model, gen iter.Seq[uint16], want []uint16, logits [][]float32) {
	t.Helper()
	k := 0
	for id := range gen {
		if !testutil.SameBits(m.z.Data, logits[k]) || id != want[k] {
			t.Errorf("%s: id %d is %d from %v, want %d from %v", what, k, id, m.z.Data, want[k], logits[k])
			return
		}
		if k++; k == len(want) {
			return
		}
	}
	t.Errorf("%s: the range ended after %d ids, want %d", what, k, len(want))
}

// settings returns new samplers of every kind (D2 of tasks/09-inference.md),
// for the V = 7 of small: plain, a temperature, each filter alone, their
// composition, and greedy. Each call gives samplers of their own, whose scratch
// no other test shares.
func settings() []*nn.Sampler {
	return []*nn.Sampler{
		nil, {Temp: 0.7, TopP: 1}, {Temp: 1, TopK: 3, TopP: 1}, {Temp: 1, TopP: 0.6},
		{Temp: 1.3, TopK: 4, TopP: 0.9}, {TopP: 1},
	}
}

// sharp is small(l) at σ = 1, where every id of a window moves the next draw. At
// σ = 0.02 a model is near uniform, and comparing the ids it draws sees neither a
// wrong row nor a window one id short.
func sharp(l int) Config {
	c := small(l)
	c.Std = 1
	return c
}

// TestSampleByHand follows the text as it grows past T, from prompts shorter than
// T, of T and longer, at every kind of setting. A nil sampler draws phase 7's
// ids. Each setting draws one number per id, greedy too, so the generator
// stands where the definition's does.
func TestSampleByHand(t *testing.T) {
	for _, c := range []Config{small(2), untied(small(2)), sharp(2), untied(sharp(2))} {
		m := New(c, tensor.NewRNG(1))
		text := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
		ref := settings()
		for k, s := range settings() {
			for _, l := range []int{1, 2, c.T, 2 * c.T} {
				rng, other := tensor.NewRNG(3), tensor.NewRNG(3)
				got := m.Sample(rng, text[:l], 3*c.T, s)
				want, _ := byHand(m, other, text[:l], 3*c.T, ref[k], 1)
				if !slices.Equal(got, want) {
					t.Errorf("%v, a prompt of %d: %v, by hand %v", s, l, got, want)
				}
				if rng.Float64() != other.Float64() {
					t.Errorf("%v, a prompt of %d: the generator is not where the definition's is", s, l)
				}
			}
		}
	}
}

// TestGenerate: at every setting, Generate draws what full passes over its
// windows draw, which shift by T/2 past T (D7 of tasks/09-inference.md), and at
// a shift of 1 it is Sample, for 3T ids from prompts shorter than T, of T and
// longer, with LayerNorm, with RMSNorm, with SwiGLU and with RoPE, whose
// windows start again from position 0 at each shift, and with all three
// (steps 4 to 6 of tasks/11-modern.md); and with every product in bf16, alone
// and with the three (step 10 there); and with one head of keys and values,
// alone and with RoPE (step 11 there). Each
// draws one number per id, so the generator stands where the definition's does.
// A caller that stops after k ids leaves the generator k
// draws on; the prompt was copied when Generate was called; and a second range
// starts again after the prompt, drawing from the generator where the first
// left it.
func TestGenerate(t *testing.T) {
	c := sharp(2)
	text := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
	ref := settings()
	for _, c := range []Config{c, rms(c), swiglu(c), rope(c), rms(swiglu(rope(c))), bf16(c), bf16(rms(swiglu(rope(c)))), grouped(c, 1), grouped(rope(c), 1)} {
		m := New(c, tensor.NewRNG(1))
		for k, s := range settings() {
			for _, l := range []int{1, c.T, 2 * c.T} {
				rng, other := tensor.NewRNG(3), tensor.NewRNG(3)
				want, _ := byHand(m, other, text[:l], 3*c.T, ref[k], c.T/2)
				if got := nn.Take(m.Generate(rng, text[:l], s), 3*c.T); !slices.Equal(got, want) {
					t.Errorf("%s, %v, a prompt of %d: Generate %v, by hand %v", options(c), s, l, got, want)
				}
				if rng.Float64() != other.Float64() {
					t.Errorf("%s, %v, a prompt of %d: the generator is not where the definition's is", options(c), s, l)
				}
				want = m.Sample(tensor.NewRNG(3), text[:l], 3*c.T, s)
				if got := nn.Take(m.generate(tensor.NewRNG(3), text[:l], s, 1), 3*c.T); !slices.Equal(got, want) {
					t.Errorf("%s, %v, a prompt of %d, a shift of 1: %v, Sample %v", options(c), s, l, got, want)
				}
			}
		}
	}
	m := New(c, tensor.NewRNG(1))

	// At T = 1 the window is one id, and so is the shift: every id is a prefill
	// of one row, Sample's window.
	one := New(Config{V: c.V, T: 1, D: 12, Heads: 3, L: 2, Std: 1}, tensor.NewRNG(1))
	want := one.Sample(tensor.NewRNG(3), text[:2], 3*c.T, nil)
	if got := nn.Take(one.Generate(tensor.NewRNG(3), text[:2], nil), 3*c.T); !slices.Equal(got, want) {
		t.Errorf("T = 1: Generate %v, Sample %v", got, want)
	}

	const k = 4
	prompt := slices.Clone(text[:3])
	rng := tensor.NewRNG(5)
	gen := m.Generate(rng, prompt, nil)
	prompt[2] = (prompt[2] + 1) % uint16(c.V)
	var got []uint16
	for id := range gen {
		if got = append(got, id); len(got) == k {
			break
		}
	}
	if want, _ := byHand(m, tensor.NewRNG(5), text[:3], k, nil, c.T/2); !slices.Equal(got, want) {
		t.Errorf("the first %d ids: %v, want %v of the prompt as it was", k, got, want)
	}
	if a, b := rng.Float64(), testutil.RNGAfter(5, k).Float64(); a != b {
		t.Errorf("after a break at %d ids the generator gives %v, want %v", k, a, b)
	}
	again := nn.Take(gen, 2*c.T) // the generator k + 1 draws on: k, and the one just read
	if want, _ := byHand(m, testutil.RNGAfter(5, k+1), text[:3], 2*c.T, nil, c.T/2); !slices.Equal(again, want) {
		t.Errorf("a second range: %v, want %v", again, want)
	}
}

// TestGenerateIsForward is done-when 2 of tasks/09-inference.md: the logits
// that each id of Generate is drawn from are the last row of Forward over its
// window, to the bit, the sign of zero included (derivation 6), so its ids are
// those of full passes over the same windows. That holds while the text fits
// in T, where the window grows by one id a step, and past it, where it shifts
// by T/2 (D7) or by 1. Models of L = 1 to 3 blocks and 1 to 4 heads, tied and
// untied, with LayerNorm, with RMSNorm, with SwiGLU, and where d_h is even
// with RoPE and with all three (steps 4 to 6 of tasks/11-modern.md), whose
// caches hold keys turned at their positions, and with every divisor G < H
// of the heads as the heads of keys and values, whose caches hold G heads
// (step 11 there), alone and with RoPE where d_h is even, at σ = 1, with
// prompts of 1 id, of T − 1 and of more than T, for 3T ids. The
// reference is a second model of the same seed: a pass of the model itself in
// between two ids would leave the range undefined.
func TestGenerateIsForward(t *testing.T) {
	for l := 1; l <= 3; l++ {
		for heads := 1; heads <= 4; heads++ {
			for _, untie := range []bool{false, true} {
				base := Config{V: 7, T: 8, D: 12, Heads: heads, L: l, Untied: untie, Std: 1}
				configs := []Config{base, rms(base), swiglu(base)}
				if (base.D/heads)%2 == 0 {
					configs = append(configs, rope(base), rms(swiglu(rope(base))))
				}
				for g := 1; g < heads; g++ {
					if heads%g == 0 {
						configs = append(configs, grouped(base, g))
						if (base.D/heads)%2 == 0 {
							configs = append(configs, grouped(rope(base), g))
						}
					}
				}
				for _, c := range configs {
					m, ref := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
					text := testutil.RandomText(tensor.NewRNG(2), 2*c.T, c.V)
					for _, p := range []int{1, c.T - 1, c.T + 3} {
						for _, shift := range []int{c.T / 2, 1} {
							want, logits := byHand(ref, tensor.NewRNG(3), text[:p], 3*c.T, nil, shift)
							drawsAsByHand(t, fmt.Sprintf("L = %d, %d heads, untied %v, %s, a prompt of %d, shift %d", l, heads, untie, options(c), p, shift),
								m, m.generate(tensor.NewRNG(3), text[:p], nil, shift), want, logits)
						}
					}
				}
			}
		}
	}
}

// TestGenerateAfterAStep: a range reads the weights as they are when it starts.
// A range fills the caches and makes Hᵀ, a training step moves every weight,
// the head's too, and the next range of the same sequence draws from the
// logits of full passes of the new weights, to the bit: it made Hᵀ again and
// emptied the caches. The reference takes the same step from the same seed.
func TestGenerateAfterAStep(t *testing.T) {
	for _, c := range []Config{sharp(2), untied(sharp(2))} {
		m, ref := New(c, tensor.NewRNG(1)), New(c, tensor.NewRNG(1))
		prompt := testutil.RandomText(tensor.NewRNG(2), 3, c.V)
		gen := m.Generate(tensor.NewRNG(3), prompt, nil)
		nn.Take(gen, 2*c.T) // past T, so the caches have shifted too
		_, before := byHand(ref, tensor.NewRNG(3), prompt, 1, nil, c.T/2)
		ids, ends := batch(4, c, 2)
		for _, x := range []*Model{m, ref} {
			x.ZeroGrad()
			x.LossGrad(ids, ends)
			optim.NewAdamW(x.Params(), optim.AdamBeta1, optim.AdamBeta2, 0).Step(0.01)
		}
		want, logits := byHand(ref, testutil.RNGAfter(3, 2*c.T), prompt, 2*c.T, nil, c.T/2)
		if testutil.SameBits(before[0], logits[0]) {
			t.Fatalf("untied %v: the step left the first logits as they were", c.Untied)
		}
		drawsAsByHand(t, fmt.Sprintf("untied %v, after the step", c.Untied), m, gen, want, logits)
	}
}

// TestSampleContract: a seed fixes a sample, the last T ids of the prompt matter
// and no others, n values are drawn, and the prompt stays as it was.
func TestSampleContract(t *testing.T) {
	c := sharp(1)
	m := New(c, tensor.NewRNG(1))
	const n = 40
	prompt := append(make([]uint16, 0, 100), testutil.RandomText(tensor.NewRNG(2), 9, c.V)...)
	backing := slices.Clone(prompt[:100])
	got := m.Sample(tensor.NewRNG(3), prompt, n, nil)
	if len(got) != n {
		t.Fatalf("%d ids, want %d", len(got), n)
	}
	if !slices.Equal(prompt[:100], backing) {
		t.Error("Sample changed the prompt, or what is past its end")
	}
	if again := m.Sample(tensor.NewRNG(3), prompt, n, nil); !slices.Equal(got, again) {
		t.Errorf("one seed gave %v and %v", got, again)
	}
	if other := m.Sample(tensor.NewRNG(4), prompt, n, nil); slices.Equal(got, other) {
		t.Errorf("seeds 3 and 4 both gave %v", got)
	}
	changed := slices.Clone(prompt)
	changed[len(prompt)-c.T-1] = (changed[len(prompt)-c.T-1] + 1) % uint16(c.V)
	if same := m.Sample(tensor.NewRNG(3), changed, n, nil); !slices.Equal(got, same) {
		t.Errorf("an id before the last T changed the sample: %v, want %v", same, got)
	}
	// The oldest of the last T reaches only the first draw, and it does reach it.
	changed = slices.Clone(prompt)
	changed[len(prompt)-c.T] = (changed[len(prompt)-c.T] + 1) % uint16(c.V)
	reached := false
	for seed := range uint64(20) {
		a, b := m.Sample(tensor.NewRNG(seed), prompt, 1, nil), m.Sample(tensor.NewRNG(seed), changed, 1, nil)
		reached = reached || a[0] != b[0]
	}
	if !reached {
		t.Errorf("id %d of the prompt, the oldest of the last T, changed no first draw of 20", len(prompt)-c.T)
	}

	rng := tensor.NewRNG(5)
	m.Sample(rng, prompt, n, nil)
	if a, b := rng.Float64(), testutil.RNGAfter(5, n).Float64(); a != b {
		t.Errorf("after the sample the generator gives %v, want %v: not n draws", a, b)
	}
	rng = tensor.NewRNG(5)
	if none := m.Sample(rng, prompt, 0, nil); len(none) != 0 {
		t.Errorf("n = 0 gave %v", none)
	}
	if a, b := rng.Float64(), tensor.NewRNG(5).Float64(); a != b {
		t.Error("n = 0 drew a number")
	}
}

func TestSamplePanics(t *testing.T) {
	c := small(1)
	m := New(c, tensor.NewRNG(1))
	testutil.MustPanicWith(t, "no prompt", "gpt: Sample", func() { m.Sample(tensor.NewRNG(1), nil, 1, nil) })
	testutil.MustPanicWith(t, "n < 0", "gpt: Sample", func() { m.Sample(tensor.NewRNG(1), []uint16{1}, -1, nil) })
	testutil.MustPanicWith(t, "an id outside [0, V)", "nn: ", func() { m.Sample(tensor.NewRNG(1), []uint16{uint16(c.V)}, 1, nil) })
	testutil.MustPanicWith(t, "a bad sampler, n = 0", "gpt: Sample: temp = -1,", func() {
		m.Sample(tensor.NewRNG(1), []uint16{1}, 0, &nn.Sampler{Temp: -1, TopP: 1})
	})
	testutil.MustPanicWith(t, "Generate, no prompt", "gpt: Generate: a prompt of 0 ids", func() { m.Generate(tensor.NewRNG(1), nil, nil) })
	testutil.MustPanicWith(t, "Generate, the zero sampler", "gpt: Generate: topp = 0,", func() {
		m.Generate(tensor.NewRNG(1), []uint16{1}, &nn.Sampler{})
	})
}

// TestLoop trains a model by trainer.Run, on the ends of Windows, with its train
// column from Runs, on a text of 5 letters in a loop: it must reproduce the loop
// from one letter. All of step 5 in one run.
func TestLoop(t *testing.T) {
	const period, n = 5, 500
	c := Config{V: period, T: 8, D: 16, Heads: 2, L: 1}
	ids := make([]uint16, n)
	for i := range ids {
		ids[i] = uint16(i % period)
	}
	m := New(c, tensor.NewRNG(1))
	train, val := testutil.SpanRanges(1, 400), testutil.Span(400, n)
	ends := Windows(train, c.T)
	log := trainer.Run(m, ids, ends, val, optim.NewAdamW(m.Params(), optim.AdamBeta1, optim.AdamBeta2, 0), trainer.Config{
		Batch: 8, Steps: 800, Every: 800, LR: optim.Constant(3e-3), Seed: 2,
		TrainSample: Runs(ends, c.T/2, len(val), 3),
	})
	first, last := log[0], log[len(log)-1]
	t.Logf("val %.4f → %.4f, train %.4f → %.4f", first.Val, last.Val, first.Train, last.Train)
	if !(last.Val < 0.001) {
		t.Errorf("val %v after training, want below 0.001", last.Val)
	}
	for _, start := range []int{0, 2, 4} {
		for k, id := range m.Sample(tensor.NewRNG(4), []uint16{uint16(start)}, 3*c.T, nil) {
			if want := (start + k + 1) % period; int(id) != want {
				t.Errorf("from %d: id %d of the sample is %d, want %d", start, k, id, want)
			}
		}
	}
}

// TestStrideContexts is the experiment of step 5 of tasks/07-gpt.md: the contexts
// of a stride against derivation 9, on the val split of Shakespeare at T = 64, the
// windows of a pass, D7's share of whole windows, D9's cost of a random train
// sample against Runs, and the time of a pass of the main model of D12. It reads
// the private walk, so it stays in the package: nothing here needs recipe, which
// is why D16 moves the experiments out.
func TestStrideContexts(t *testing.T) {
	testutil.Experiment(t)
	text := testutil.Corpus(t, "shakespeare")
	tok := tokenizer.NewChar(text)
	encoded, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	ids := dataset.Uint16s(encoded)
	split := dataset.ChunkSplit(len(ids), dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(mlp.MaxContext)
	c := mainModel(tok.Size())
	val := split.Val.List()

	ends := Windows(split.Train, c.T)
	t.Logf("D7: %d window ends of %d train positions (%.1f%%)", ends.Len(), split.Train.Len(),
		100*float64(ends.Len())/float64(split.Train.Len()))
	if ends.Len() != 881928 || split.Train.Len() != 893394 {
		t.Errorf("%d ends of %d positions, D7 says 881,928 of 893,394", ends.Len(), split.Train.Len())
	}

	n := float64(len(val))
	t.Logf("%d val positions, from %d", len(val), val[0])
	t.Log("  S | least | mean context (derivation) | windows (n/S) | tokens/n")
	for _, s := range []int{c.T, c.T / 2, c.T / 4, 1} {
		ws := walk(val, len(ids), c.T, s)
		least, sum := c.T, 0
		for _, w := range ws {
			for _, p := range val[w.from:w.to] {
				context := p - w.e + c.T
				least = min(least, context)
				sum += context
			}
		}
		mean, predicted := float64(sum)/n, float64(c.T)-float64(s-1)/2
		t.Logf(" %2d | %5d | %6.2f (%.1f) | %d (%.0f) | %.2f", s, least, mean, predicted,
			len(ws), n/float64(s), float64(len(ws)*c.T)/n)
		if want := c.T - s + 1; least != want {
			t.Errorf("S = %d: least context %d, want %d", s, least, want)
		}
		// Derivation 9 has an unbroken stretch. Each of val's chunks ends in a window that
		// scores only its first rows, short contexts, so the mean is a little lower.
		if !(math.Abs(mean-predicted) <= 0.02*predicted) {
			t.Errorf("S = %d: mean context %v, derivation 9 says %v", s, mean, predicted)
		}
	}

	s := c.T / 2
	inRuns := Runs(ends, s, len(val), 1)
	random := trainer.Config{Seed: 1}.Sample(split.Train, val)
	wVal, wRuns := len(walk(val, len(ids), c.T, s)), len(walk(inRuns, len(ids), c.T, s))
	wRandom := len(walk(random, len(ids), c.T, s))
	t.Logf("windows of the train column at S = T/2: val %d, Runs %d, a random sample %d: %.2f times n/S (D9: 6.6), %.2f times val's",
		wVal, wRuns, wRandom, float64(wRandom)/(n/float64(s)), float64(wRandom)/float64(wVal))
	if float64(wRuns) > 1.1*float64(wVal) {
		t.Errorf("Runs takes %d windows, val %d", wRuns, wVal)
	}

	const stretch = 6400 // positions, so 400 windows at S = T/2, about 12 batches
	m := New(c, tensor.NewRNG(1))
	start := time.Now()
	loss := m.Loss(ids, val[:stretch])
	took := time.Since(start)
	tokens := float64(2 * stretch)
	t.Logf("Loss of %d positions: %.4f in %v, %.0f tokens/s; a pass of val would take %.1f s",
		stretch, loss, took.Round(time.Millisecond), tokens/took.Seconds(), n*took.Seconds()/stretch)
}

// BenchmarkLoss times Loss on 32 windows' worth of positions of a text, the
// main model of D12 at S = T/2: half of a pass of LossGrad's windows through the
// head, and no backward.
func BenchmarkLoss(b *testing.B) {
	c := mainModel(65)
	m := New(c, tensor.NewRNG(1))
	ids := testutil.RandomText(tensor.NewRNG(2), 2000, c.V)
	pos := testutil.Span(c.T, c.T+32*c.T/2)
	for b.Loop() {
		m.Loss(ids, pos)
	}
}

// wideM is the shape of phase 8's wider M, the model of mw85.ckpt and plm.ckpt
// (D14 and step 11 of tasks/08-tinystories.md), at T = 256: not stepShapes'
// M, which is the deeper one.
var wideM = Config{V: 4096, T: 256, D: 256, Heads: 8, L: 4}

// gpt2Shape is the shape of GPT-2's small model, which phase 10 loads, at its
// T = 1024 (D1 of tasks/09-inference.md).
var gpt2Shape = Config{V: 50257, T: 1024, D: 768, Heads: 12, L: 12}

// sampleShapes are the models whose sampling phase 9 times (D1 of
// tasks/09-inference.md), with random weights, since the time of an id does not
// depend on them: phase 8's S and its wider M, and the shape of GPT-2's small
// model, which phase 10 loads. ns are the lengths of the window at which each is
// timed, up to its T. New draws GPT-2's 124M parameters, and the model holds
// 1 GB with its gradients, so it runs only under LLM_LONG (long).
var sampleShapes = []struct {
	name string
	c    Config
	ns   []int
	long bool
}{
	{"S", Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}, []int{1, 16, 64, 128, 256}, false},
	{"M", wideM, []int{1, 16, 64, 128, 256}, false},
	{"GPT-2", gpt2Shape, []int{1, 64, 256, 512, 1024}, true},
}

// BenchmarkSample times one id of Sample after a prompt of n random ids, for
// each shape and n of sampleShapes, and reports it in ms per id: the time that
// the KV cache is measured against (D1 and derivation 7 of
// tasks/09-inference.md). Sample computes the whole window again for every id,
// so the time grows with n. One id is drawn before the loop, which grows the
// model's buffers to the window. GPT-2's shape runs only under LLM_LONG:
//
//	go test -run '^$' -bench Sample ./internal/gpt
func BenchmarkSample(b *testing.B) {
	for _, s := range sampleShapes {
		b.Run(s.name, func(b *testing.B) {
			if s.long {
				testutil.LongExperiment(b)
			}
			m := New(s.c, tensor.NewRNG(1))
			for _, n := range s.ns {
				b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
					prompt := testutil.RandomText(tensor.NewRNG(2), n, s.c.V)
					rng := tensor.NewRNG(3)
					m.Sample(rng, prompt, 1, nil)
					b.ReportAllocs()
					for b.Loop() {
						m.Sample(rng, prompt, 1, nil)
					}
					b.ReportMetric(msPerOp(b), "ms/id")
				})
			}
		})
	}
}

// msPerOp returns the time of one iteration of b's loop in ms, the unit of the
// tables of tasks/09-inference.md: ns/op in a custom metric.
func msPerOp(b *testing.B) float64 { return b.Elapsed().Seconds() * 1000 / float64(b.N) }

// warmSteps is how many steps BenchmarkGenerate takes, untimed, between a
// prefill and the step it times. A prefill runs on every core, and a step
// right after it is slow: at M at n = 256, after step 7 of
// tasks/09-inference.md, 0.99 ms, 0.79 after 1 and 3 steps, 0.61 after 10, and
// 0.54 after 30, the time of TestGenerateCost's steps one after another. A
// sample takes one prefill and then hundreds of steps, so the steps it times
// are those after 32.
const warmSteps = 32

// BenchmarkGenerate times the work of Generate against the window's length n,
// for each shape and n of sampleShapes, beside BenchmarkSample (step 6 and
// derivation 7 of tasks/09-inference.md). H is transposed once, before them
// all, as a range transposes it once at its start (D6), so no line counts it:
//   - step: one id of Generate from a window of n ids, whose n − 1 before it
//     the caches hold: one row through every block's Extend, the head and the
//     draw, in ms/id. The caches are filled with the timer stopped, so the time
//     and the allocations are the step's alone: a prefill, then warmSteps
//     steps, as in a sample, where a step follows steps. These lines also
//     report the cache's memory, 2·L·T·d float32s, as the heap counted it when
//     NewCache made it (cache-MB)
//   - prefill: the first id of a range after a prompt of n ids: the n rows
//     through every block's Extend as one chunk, on every core, the last one
//     through the head, and the draw, in ms/op and µs per row
//   - window: one id of Sample from a window of n ids, all of it through
//     stream: BenchmarkSample's id without the head's transpose, which a
//     sample of many ids makes once. It is the work that the step replaces,
//     so window over step is the cache's gain at n (done-when 3)
//
// The draws are plain, through one nn.Plain, and one call before each loop
// grows the buffers. GPT-2's shape runs only under LLM_LONG:
//
//	go test -run '^$' -bench Generate ./internal/gpt
func BenchmarkGenerate(b *testing.B) {
	for _, s := range sampleShapes {
		b.Run(s.name, func(b *testing.B) {
			if s.long {
				testutil.LongExperiment(b)
			}
			m := New(s.c, tensor.NewRNG(1))
			m.transposeHead() // its buffer, which NewCache then fills again, out of the count
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			c := m.NewCache()
			runtime.ReadMemStats(&after)
			cacheMB := float64(after.TotalAlloc-before.TotalAlloc) / 1e6
			sampler, rng := nn.Plain(), tensor.NewRNG(3)
			draw := func(y *tensor.Tensor) { sampler.Draw(m.next(y).Data, rng.Float64()) }
			for _, n := range s.ns {
				prompt := testutil.RandomText(tensor.NewRNG(2), n, s.c.V)
				b.Run(fmt.Sprintf("n=%d/step", n), func(b *testing.B) {
					fill := func() { // the caches hold the first n − 1 ids, the last of them put there by steps
						c.clear()
						steps := min(n-1, warmSteps)
						if n-1 > steps {
							c.extend(prompt[:n-1-steps])
						}
						for i := n - 1 - steps; i < n-1; i++ {
							draw(c.extend(prompt[i : i+1]))
						}
					}
					fill()
					draw(c.extend(prompt[n-1:]))
					b.ReportAllocs()
					for b.Loop() {
						b.StopTimer()
						fill()
						b.StartTimer()
						draw(c.extend(prompt[n-1:]))
					}
					b.ReportMetric(msPerOp(b), "ms/id")
					b.ReportMetric(cacheMB, "cache-MB")
				})
				b.Run(fmt.Sprintf("n=%d/prefill", n), func(b *testing.B) {
					prefill := func() {
						c.clear()
						draw(c.extend(prompt))
					}
					prefill()
					for b.Loop() {
						prefill()
					}
					b.ReportMetric(msPerOp(b), "ms/op")
					b.ReportMetric(msPerOp(b)*1000/float64(n), "µs/row")
				})
				b.Run(fmt.Sprintf("n=%d/window", n), func(b *testing.B) {
					window := func() { draw(m.stream(m.ints(prompt), n, nil, nil)) }
					window()
					for b.Loop() {
						window()
					}
					b.ReportMetric(msPerOp(b), "ms/id")
				})
			}
		})
	}
}
