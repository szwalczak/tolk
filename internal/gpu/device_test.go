package gpu

import (
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/metal"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// newApart makes the Context of the copying Metal, whatever LLM_GPU_COPY says,
// once.
var newApart = sync.OnceValues(func() (*Context, error) {
	d, err := metal.Default()
	if err != nil {
		return nil, err
	}
	return open(metalDevice{d, true})
})

// apartContext returns newApart's Context, and skips t on a device that is not
// Metal's, whose memory is apart by nature.
func apartContext(t *testing.T) *Context {
	t.Helper()
	if _, ok := testContext(t).dev.(metalDevice); !ok {
		t.Skip("the device is not Metal's")
	}
	c, err := newApart()
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// TestOpenMetal: LLM_GPU_COPY=1, and nothing else, opens the copying Metal,
// whose buffers the host does not see; and where there is no Metal the error
// is ErrNoDevice and metal.ErrUnsupported, its reason.
func TestOpenMetal(t *testing.T) {
	for _, tt := range []struct {
		env    string
		shared bool
	}{{"", true}, {"0", true}, {"1", false}} {
		t.Setenv("LLM_GPU_COPY", tt.env)
		d, err := openMetal()
		if _, none := metal.Default(); none != nil {
			if d != nil || !errors.Is(err, ErrNoDevice) || !errors.Is(err, metal.ErrUnsupported) {
				t.Errorf("openMetal() = %v, %v; want ErrNoDevice for metal's %v", d, err, none)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		m := d.newMemory(8)
		if (m.view() != nil) != tt.shared || m.Len() != 8 {
			t.Errorf("LLM_GPU_COPY=%q: a view of its memory %v, of %d bytes; want %v, of 8", tt.env, m.view() != nil, m.Len(), tt.shared)
		}
		m.Release()
	}
}

// eachContext runs f on the package's Context and on the copying Metal's.
func eachContext(t *testing.T, f func(t *testing.T, c *Context)) {
	t.Run("default", func(t *testing.T) { f(t, testContext(t)) })
	t.Run("apart", func(t *testing.T) { f(t, apartContext(t)) })
}

// TestMirror: on the shared Metal a mirror's host side is the device's memory
// itself, which its copies leave alone: there a pass copies neither weights
// nor gradients. On the copying Metal it is memory of its own.
func TestMirror(t *testing.T) {
	eachContext(t, func(t *testing.T, c *Context) {
		m := newTestBuffer(t, c, 3).mirror
		view := m.buf.mem.view()
		if m.one != (view != nil) || m.one && &m.host[0] != &view[0] || len(m.host) != 3 {
			t.Fatalf("a mirror of %d numbers, one memory %v, where the host sees the device's: %v", len(m.host), m.one, view != nil)
		}
		b := c.Begin()
		m.up(b)
		m.zero(b)
		if copied := len(b.ups) > 0; copied == m.one {
			t.Errorf("the mirror's copies recorded: %v, on one memory %v", copied, m.one)
		}
		end(t, b)
	})
}

// TestBatchCopies: Upload, UploadIDs and Zero write their matrix alone, at its
// offset, before the kernels, which read what they wrote; Download reads its
// matrix alone, after them; and a copy of nothing is none. The device's memory
// keeps its numbers from one batch to the next.
func TestBatchCopies(t *testing.T) {
	eachContext(t, func(t *testing.T, c *Context) {
		buf := c.NewBuffer(4 * 20)
		defer buf.Release()
		b := c.Begin()
		b.Upload(Dense(buf, 0, 1, 20), slices.Repeat([]float32{9}, 20))
		b.Upload(Dense(buf, 1, 2, 2), []float32{1, 2, 3, 4})
		b.UploadIDs(Dense(buf, 6, 1, 2), []uint32{1, 0})
		b.Zero(Dense(buf, 9, 1, 2))
		b.Upload(Dense(buf, 3, 0, 2), nil)
		b.UploadIDs(Dense(buf, 3, 1, 0), nil)
		b.Zero(Dense(buf, 3, 1, 0))
		c.Gather(b, Dense(buf, 12, 2, 2), Dense(buf, 1, 2, 2), Dense(buf, 6, 1, 2))
		got, part := make([]float32, 20), make([]float32, 2)
		b.Download(got, Dense(buf, 0, 4, 5))
		b.Download(part, Dense(buf, 13, 1, 2))
		b.Download(nil, Dense(buf, 13, 1, 0))
		end(t, b)
		got[6], got[7] = 9, 9 // the indices, whose bits are no float32s of note
		if want := []float32{9, 1, 2, 3, 4, 9, 9, 9, 9, 0, 0, 9, 3, 4, 1, 2, 9, 9, 9, 9}; !slices.Equal(got, want) {
			t.Errorf("the buffer is %v, want %v", got, want)
		}
		if want := []float32{4, 1}; !slices.Equal(part, want) {
			t.Errorf("a part of it is %v, want %v", part, want)
		}
		b = c.Begin()
		c.Add(b, Dense(buf, 16, 1, 4), Dense(buf, 12, 1, 4), Dense(buf, 12, 1, 4))
		again := make([]float32, 4)
		b.Download(again, Dense(buf, 16, 1, 4))
		end(t, b)
		if want := []float32{6, 8, 2, 4}; !slices.Equal(again, want) {
			t.Errorf("the next batch read %v, want %v", again, want)
		}
	})
}

// TestBatchPanics: a batch goes from its uploads to its dispatches to its
// downloads and to its End, and never back; it has no download before a
// dispatch; and a copy between a matrix and numbers of another count, or of a
// matrix that is not dense or not in a buffer, panics. A panic leaves the
// batch where it was, a download's too, and its work runs.
func TestBatchPanics(t *testing.T) {
	eachContext(t, func(t *testing.T, c *Context) {
		buf := newTestBuffer(t, c, 12)
		x, y := Dense(buf.buf, 0, 1, 4), Dense(buf.buf, 4, 1, 4)
		four, ids := make([]float32, 4), make([]uint32, 4)
		b := c.Begin()
		add := func() { c.Add(b, y, x, x) }
		wide := Mat{Buf: buf.buf, Rows: 2, Cols: 2, LD: 3, N1: 1, N2: 1}
		type call struct {
			name, prefix string
			f            func()
		}
		panics := func(calls ...call) {
			t.Helper()
			for _, k := range calls {
				testutil.MustPanicWith(t, k.name, k.prefix, k.f)
			}
		}
		b.Upload(x, []float32{1, 2, 3, 4})
		panics(
			call{"a download before a dispatch", "gpu: a download before a dispatch of the batch", func() { b.Download(four, x) }},
			call{"an upload of too few", "gpu: an upload of 3 numbers, and dst is", func() { b.Upload(x, four[:3]) }},
			call{"ids of too many", "gpu: an upload of 4 numbers, and dst is", func() { b.UploadIDs(Dense(buf.buf, 0, 1, 3), ids) }},
			call{"an upload into rows apart", "gpu: dst is not one dense matrix", func() { b.Upload(wide, four) }},
			call{"a zero past the buffer", "gpu: dst lies past its buffer", func() { b.Zero(Dense(buf.buf, 9, 1, 4)) }},
			call{"an upload into no buffer", "gpu: dst has no buffer", func() { b.Upload(Dense(nil, 0, 1, 4), four) }},
		)
		add()
		panics(
			call{"an upload after a dispatch", "gpu: an upload after a dispatch of the batch", func() { b.Upload(x, four) }},
			call{"ids after a dispatch", "gpu: an upload after a dispatch of the batch", func() { b.UploadIDs(x, ids) }},
			call{"a zero after a dispatch", "gpu: an upload after a dispatch of the batch", func() { b.Zero(x) }},
			call{"a download of too many", "gpu: a download of 4 numbers, and src is", func() { b.Download(four, Dense(buf.buf, 0, 1, 3)) }},
		)
		c.Add(b, y, y, x) // the refused download has not ended the dispatches
		out := make([]float32, 4)
		b.Download(out, y)
		panics(
			call{"an upload after a download", "gpu: an upload after a download of the batch", func() { b.Upload(x, four) }},
			call{"a dispatch after a download", "gpu: a dispatch after a download of the batch", add},
		)
		end(t, b)
		if want := []float32{3, 6, 9, 12}; !slices.Equal(out, want) {
			t.Errorf("the batch gave %v, want %v", out, want)
		}
		const over = "gpu: a batch used after its End"
		panics(call{"an upload after End", over, func() { b.Upload(x, four) }}, call{"a dispatch after End", over, add},
			call{"a download after End", over, func() { b.Download(four, x) }}, call{"a second End", over, func() { b.End() }})
	})
}

// TestUploadedIndices: the checks of indices read the last thing that the
// batch put where they lie: an UploadIDs over them whole, or a part of one;
// and not one that a later copy, even of one float32, has written into.
func TestUploadedIndices(t *testing.T) {
	c := testContext(t)
	buf := newTestBuffer(t, c, 40).buf
	idx := Dense(buf, 0, 1, 4)
	const none = "gpu: rows holds indices that the batch did not upload whole"
	for _, tt := range []struct {
		name, panics string
		put          func(b *Batch)
	}{
		{"whole", "", func(b *Batch) { b.UploadIDs(idx, []uint32{0, 1, 2, 0}) }},
		{"a part of one", "gpu: rows holds 7 at 3", func(b *Batch) { b.UploadIDs(Dense(buf, 0, 2, 3), []uint32{0, 1, 2, 7, 9, 9}) }},
		{"the second of two", "gpu: rows holds 5 at 0", func(b *Batch) {
			b.UploadIDs(idx, []uint32{0, 1, 2, 0})
			b.UploadIDs(idx, []uint32{5, 1, 2, 0})
		}},
		{"beside another upload", "", func(b *Batch) {
			b.UploadIDs(idx, []uint32{0, 1, 2, 0})
			b.Upload(Dense(buf, 4, 1, 1), []float32{1})
		}},
		{"none", none, func(*Batch) {}},
		{"short by one", none, func(b *Batch) { b.UploadIDs(Dense(buf, 0, 1, 3), []uint32{0, 1, 2}) }},
		{"late by one", none, func(b *Batch) { b.UploadIDs(Dense(buf, 1, 1, 4), []uint32{0, 1, 2, 0}) }},
		{"a float32 over the last", none, func(b *Batch) {
			b.UploadIDs(idx, []uint32{0, 1, 2, 0})
			b.Upload(Dense(buf, 3, 1, 1), []float32{0})
		}},
		{"zeros over them", none, func(b *Batch) {
			b.UploadIDs(idx, []uint32{0, 1, 2, 0})
			b.Zero(idx)
		}},
	} {
		b := c.Begin()
		tt.put(b)
		gather := func() { c.Gather(b, Dense(buf, 20, 4, 2), Dense(buf, 10, 3, 2), idx) }
		if tt.panics == "" {
			gather()
		} else {
			testutil.MustPanicWith(t, tt.name, tt.panics, gather)
		}
		end(t, b)
	}
}

// TestOnly: a batch under Only records the dispatches that its keep keeps
// and drops the others, whose kernels write nothing, and keep sees each
// dispatch's kernel and grid; Only(nil) records every dispatch again. Of
// y = x + x, z = GELU(x) and y = y + x, the first is dropped, so y is x.
func TestOnly(t *testing.T) {
	eachContext(t, func(t *testing.T, c *Context) {
		const n = 1000
		buf := newTestBuffer(t, c, 3*n)
		x, y, z := Dense(buf.buf, 0, 1, n), Dense(buf.buf, n, 1, n), Dense(buf.buf, 2*n, 1, n)
		for i := range n {
			buf.host[i] = 20 // where GELU is x, to the bit
		}
		var seen []string
		b := begin(c, buf)
		b.Only(func(name string, g [3]int) bool {
			seen = append(seen, fmt.Sprint(name, g))
			return name == "gelu"
		})
		c.Add(b, y, x, x)
		c.GELU(b, z, x)
		b.Only(nil)
		c.Add(b, y, y, x)
		finish(t, b, buf)
		if want := []string{"add[4 1 1]", "gelu[4 1 1]"}; !slices.Equal(seen, want) {
			t.Errorf("keep saw %q, want %q", seen, want)
		}
		if i := slices.IndexFunc(buf.host, func(v float32) bool { return v != 20 }); i >= 0 {
			t.Errorf("float32 %d is %v, want 20", i, buf.host[i])
		}
	})
}

// apartShapes are the models of TestModelApart: GPT-2's layout, phase 11's
// options with fewer heads of keys and values, and LoRA on a grown model.
func apartShapes(t *testing.T) []modelShape {
	t.Helper()
	var shapes []modelShape
	for _, s := range modelShapes {
		if len(shapes) == 0 || s.c.KVHeads > 0 && s.c.Pos != "" || s.c.LoRA != 0 {
			shapes = append(shapes, s)
		}
	}
	return shapes
}

// TestModelApart: on the copying Metal a model gives the bits that it gives
// on the shared one, its passes in any order: gradients there before
// NewModel, which the first pass adds to; two passes of an accumulation;
// weights changed on the CPU, which every kind of pass must see; ZeroGrad; an
// evaluation between two training passes; and a training pass that panics
// halfway, after which the host's gradients are those of before it.
func TestModelApart(t *testing.T) {
	shared, apart := testContext(t), apartContext(t)
	if shared.dev == apart.dev {
		t.Skip("the package's device is the copying Metal")
	}
	for _, s := range apartShapes(t) {
		t.Run(s.name(s.t), func(t *testing.T) {
			ids, es := ends(2, s.c, s.b)
			p, _ := conversations(2, s.c.V, s.t, paddedLens(s))
			windows := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
			outputs := func(c *Context) (names, sums []string) {
				m := s.model()
				m.LossGrad(ids, es) // on the CPU, before NewModel
				g := gpuModel(t, c, m)
				keep := func(name string, xs ...any) {
					for _, q := range m.Params() {
						xs = append(xs, q.Grad.Data)
					}
					names, sums = append(names, name), append(sums, digest(xs...))
				}
				nudge := func() {
					for _, q := range m.Params() {
						q.W.Data[0] += 0.25
					}
				}
				keep("LossGrad over the CPU's gradients", g.LossGrad(ids, es))
				keep("LossGrad again", g.LossGrad(ids, es))
				nudge()
				keep("LossGradPadded of other weights", g.LossGradPadded(p))
				nudge()
				keep("Forward between", g.Forward(windows, s.t).Data)
				nudge()
				keep("LogitsAt between", g.LogitsAt(windows, s.t, []int{len(windows) - 1, 0}).Data)
				nudge()
				keep("LossesAt between", g.LossesAt(ids, []int{1, 3, 4}, s.c.LogStride()))
				nudge()
				mean, weight := g.LossPadded(p)
				keep("LossPadded between", mean, weight)
				keep("LossGrad after them", g.LossGrad(ids, es))
				g.ZeroGrad()
				keep("ZeroGrad")
				keep("LossGrad after it", g.LossGrad(ids, es))
				return names, sums
			}
			names, want := outputs(shared)
			_, got := outputs(apart)
			for i, name := range names {
				if got[i] != want[i] {
					t.Errorf("%s: other bits on the copying Metal", name)
				}
			}
		})
	}
}

// TestModelApartPanic: a training pass that fails leaves the device's
// gradients unknown, and the host's as they were, so the next pass sends the
// host's up again: it gives what it would have given without the failure.
func TestModelApartPanic(t *testing.T) {
	c := apartContext(t)
	s := modelShapes[0]
	ids, es := ends(2, s.c, s.b)
	run := func(fail bool) [][]float32 {
		m := s.model()
		g := gpuModel(t, c, m)
		g.LossGrad(ids, es)
		if fail {
			before := grads(m)
			g.only = func(name string, _ [3]int) bool {
				if name == "col_sums" {
					panic("a kernel's method")
				}
				return true
			}
			testutil.MustPanicWith(t, "a pass that fails", "a kernel's method", func() { g.LossGrad(ids, es) })
			g.only = nil
			for i, gr := range grads(m) {
				sameFloats(t, fmt.Sprintf("the host's gradient %d after the failure", i), gr, before[i])
			}
		}
		g.LossGrad(ids, es)
		return grads(m)
	}
	want := run(false)
	for i, gr := range run(true) {
		sameFloats(t, fmt.Sprintf("gradient %d", i), gr, want[i])
	}
}

// TestApartHasTeeth: on the copying Metal a pass that leaves out one of its
// copies gives other numbers, so a copy that the model forgets fails the
// tests there (D8 of tasks/12b-cuda.md): the upload of the weights, of the
// gradients, their clearing, and their download. A mirror that says it is one
// memory copies nothing, which is how each is left out. D9's check is off
// (unchecked): it would see the gradients that the cases set by hand first.
func TestApartHasTeeth(t *testing.T) {
	c := apartContext(t)
	unchecked(t)
	s := modelShapes[0]
	ids, es := ends(2, s.c, s.b)
	windows := testutil.RandomText(tensor.NewRNG(2), s.b*s.t, s.c.V)
	fresh := func() (*gpt.Model, *Model) {
		m := s.model()
		return m, gpuModel(t, c, m)
	}
	differ := func(what string, got, want []float32) {
		t.Helper()
		if slices.Equal(got, want) {
			t.Errorf("%s left out: the numbers are the same", what)
		}
	}

	m, g := fresh()
	g.Forward(windows, s.t)
	m.Params()[0].W.Data[0]++
	want := slices.Clone(g.Forward(windows, s.t).Data)
	m.Params()[0].W.Data[0]--
	g.Forward(windows, s.t)
	m.Params()[0].W.Data[0]++
	g.weights.one = true
	differ("the upload of the weights", g.Forward(windows, s.t).Data, want)

	gradsOf := func(without func(g *Model, pass int)) []float32 {
		m, g := fresh()
		m.Params()[0].Grad.Data[0] = 100 // set on the host, for the first pass to send up
		for pass := range 2 {
			without(g, pass)
			g.LossGrad(ids, es)
			g.grads.one = false
			if pass == 0 {
				g.ZeroGrad()
			}
		}
		return slices.Concat(grads(m)...)
	}
	whole := gradsOf(func(*Model, int) {})
	differ("the last pass's clearing and its download", gradsOf(func(g *Model, pass int) { g.grads.one = pass == 1 }), whole)
	differ("the clearing of the gradients", gradsOf(func(g *Model, pass int) {
		if pass == 1 {
			g.gradState = inStep
		}
	}), whole)

	first := func(state gradState) []float32 {
		m, g := fresh()
		m.Params()[0].Grad.Data[0] = 100
		g.gradState = state
		g.LossGrad(ids, es)
		return slices.Concat(grads(m)...)
	}
	differ("the upload of the gradients", first(inStep), first(hostAhead))
}
