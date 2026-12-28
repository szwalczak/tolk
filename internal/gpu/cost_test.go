package gpu

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// stepKernel is a kernel of step 5 as a pass of a model runs it: its name,
// how many times a pass runs it, its operands, which prep fills where N(0, 1)
// will not do, and its call. sums marks the column sums in float64; part, a
// part of another entry's time, timed alone, which the pass does not add.
type stepKernel struct {
	name       string
	count      int
	specs      []spec
	prep       func(a *arena, r *tensor.RNG)
	rec        func(c *Context, b *Batch, m []Mat)
	sums, part bool
}

// passKernels are the kernels of step 5 in a pass of a model of L blocks of
// d, heads heads and V ids, over b windows of t, whose head reads rows rows:
// forward, and backward if backward, as tasks/10b-gpu.md's derivation 7
// counts the products (passProducts). n = b·t is the rows of the stream.
func passKernels(layers, b, t, d, heads, v, rows int, backward bool) []stepKernel {
	n, l := b*t, layers
	ids := func(i, limit int) func(a *arena, r *tensor.RNG) {
		return func(a *arena, r *tensor.RNG) {
			for k := range a.u(i) {
				a.u(i)[k] = uint32(r.IntN(limit))
			}
		}
	}
	bias := func(name string, cols int) stepKernel {
		return stepKernel{name: "bias " + name, count: l, specs: []spec{{n, cols, true}, {1, cols, false}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.AddBias(bt, m[0], m[1]) }}
	}
	colSums := func(name string, cols int) stepKernel {
		return stepKernel{name: "db " + name, count: l, specs: []spec{{n, cols, false}, {1, cols, true}}, sums: true,
			rec: func(c *Context, bt *Batch, m []Mat) { c.ColSums(bt, m[1], m[0]) }}
	}
	ks := []stepKernel{
		{name: "embed", count: 1, specs: []spec{{1, n, false}, {v, d, false}, {t, d, false}, {n, d, true}}, prep: ids(0, v),
			rec: func(c *Context, bt *Batch, m []Mat) { c.Embed(bt, m[3], m[0], m[1], m[2], t) }},
		{name: "layernorm", count: 2*l + 1, specs: []spec{{n, d, false}, {1, d, false}, {1, d, false}, {n, d, true}, {n, d, true}, {1, n, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.LayerNorm(bt, m[3], m[4], m[5], m[0], m[1], m[2]) }},
		bias("Proj", 3*d), bias("Out", d), bias("Fc1", 4*d), bias("Fc2", d),
		{name: "softmax", count: l, specs: []spec{{b * heads * t, t, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.Softmax(bt, m[0]) }},
		{name: "add", count: 2 * l, specs: []spec{{n, d, false}, {n, d, false}, {n, d, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.Add(bt, m[2], m[0], m[1]) }},
		{name: "gelu", count: l, specs: []spec{{n, 4 * d, false}, {n, 4 * d, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.GELU(bt, m[1], m[0]) }},
	}
	if rows < n {
		ks = append(ks, stepKernel{name: "gather", count: 1, specs: []spec{{n, d, false}, {1, rows, false}, {rows, d, true}}, prep: ids(1, n),
			rec: func(c *Context, bt *Batch, m []Mat) { c.Gather(bt, m[2], m[0], m[1]) }})
	}
	if !backward {
		return append(ks, stepKernel{name: "cross-entropy", count: 1, specs: []spec{{rows, v, false}, {1, rows, false}, {1, rows, true}}, prep: ids(1, v),
			rec: func(c *Context, bt *Batch, m []Mat) { c.CrossEntropy(bt, m[2], m[0], m[1]) }})
	}
	scatter := func(name string, keys, limit int) stepKernel {
		return stepKernel{name: name, count: 1, specs: []spec{{n, d, false}, {1, 2 * n, false}, {limit, d, true}},
			prep: func(a *arena, r *tensor.RNG) {
				k := make([]uint32, n)
				for i := range k {
					k[i] = uint32(r.IntN(keys))
					if keys == t {
						k[i] = uint32(i % t)
					}
				}
				SortRows(a.u(1), k, limit)
			},
			rec: func(c *Context, bt *Batch, m []Mat) { c.ScatterAdd(bt, m[2], m[0], m[1]) }}
	}
	return append(ks,
		stepKernel{name: "cross-entropy and dz", count: 1, specs: []spec{{rows, v, true}, {1, rows, false}, {1, rows, false}, {1, rows, true}}, prep: ids(1, v),
			rec: func(c *Context, bt *Batch, m []Mat) { c.CrossEntropyGrad(bt, m[3], m[0], m[0], m[1], m[2]) }},
		stepKernel{name: "layernorm backward", count: 2*l + 1,
			specs: []spec{{n, d, false}, {n, d, false}, {1, n, false}, {1, d, false}, {n, d, true}, {1, d, true}, {1, d, true}},
			rec: func(c *Context, bt *Batch, m []Mat) {
				c.LayerNormBackward(bt, m[4], m[5], m[6], m[0], m[1], m[2], m[3])
			}},
		stepKernel{name: "  its dγ and dβ", count: 2*l + 1, specs: []spec{{n, d, false}, {n, d, false}, {1, d, true}, {1, d, true}},
			sums: true, part: true,
			rec: func(c *Context, bt *Batch, m []Mat) { c.ColDots(bt, m[2], m[0], m[1]); c.ColSums(bt, m[3], m[0]) }},
		colSums("Proj", 3*d), colSums("Out", d), colSums("Fc1", 4*d), colSums("Fc2", d),
		stepKernel{name: "gelu backward", count: l, specs: []spec{{n, 4 * d, false}, {n, 4 * d, false}, {n, 4 * d, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.GELUBackward(bt, m[2], m[0], m[1]) }},
		stepKernel{name: "softmax backward", count: l, specs: []spec{{b * heads * t, t, true}, {b * heads * t, t, false}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.SoftmaxBackward(bt, m[0], m[1]) }},
		stepKernel{name: "add backward", count: 2 * l, specs: []spec{{n, d, false}, {n, d, false}, {n, d, true}},
			rec: func(c *Context, bt *Batch, m []Mat) { c.Add(bt, m[2], m[0], m[1]) }},
		scatter("scatter dC", v, v), scatter("scatter dP", t, t),
	)
}

// TestKernelCost: the GPU's time of each kernel of step 5 in a pass of S
// and of M (a micro-batch of 8 windows of 256, forward and backward), and of
// GPT-2's window of 1024 (forward, its head on 512 rows), each kernel alone,
// the best of 6 runs, times its count in the pass. The products
// of the same passes take 11.4, 29.1 and 107 ms (step 4), and D14's bar
// leaves M's step 81 ms. The column sums, which add in float64 by integers,
// are summed apart. A dispatch's own cost, about 1.4 µs in a batch (step 2),
// is in each time.
func TestKernelCost(t *testing.T) {
	testutil.Experiment(t)
	c := testContext(t)
	for _, p := range []struct {
		name                        string
		l, b, tt, d, heads, v, rows int
		backward                    bool
	}{
		{"S", 4, 8, 256, 128, 4, 4096, 8 * 256, true},
		{"M", 4, 8, 256, 256, 8, 4096, 8 * 256, true},
		{"GPT-2", 12, 1, 1024, 768, 12, 50257, 512, false},
	} {
		t.Run(p.name, func(t *testing.T) {
			var log strings.Builder
			fmt.Fprintf(&log, "%-22s %6s %10s %10s\n", "kernel", "count", "each", "in a pass")
			var total, sums time.Duration
			for _, k := range passKernels(p.l, p.b, p.tt, p.d, p.heads, p.v, p.rows, p.backward) {
				a := newArena(t, c, k.specs...)
				r := tensor.NewRNG(1)
				for i := range a.mats {
					a.normal(i, r, 1)
				}
				if k.prep != nil {
					k.prep(a, r)
				}
				best := time.Duration(math.MaxInt64)
				for range 6 {
					b := begin(c, a.mem)
					k.rec(c, b, a.mats)
					best = min(best, finish(t, b, a.mem))
				}
				pass := best * time.Duration(k.count)
				if !k.part {
					total += pass
				}
				if k.sums {
					sums += pass
				}
				fmt.Fprintf(&log, "%-22s %6d %10v %10v\n", k.name, k.count, best, pass)
			}
			fmt.Fprintf(&log, "%-22s %6s %10s %10v, of which the column sums in float64 %v", "a pass", "", "", total, sums)
			if p.backward {
				// Every column sum of the pass in one dispatch: 13 columns of d a
				// block (db of Proj, Out, Fc₁, Fc₂, and dγ and dβ of two
				// LayerNorms) and LN_f's 2.
				cols := (13*p.l + 2) * p.d
				a := newArena(t, c, spec{p.b * p.tt, cols, false}, spec{1, cols, true})
				a.normal(0, tensor.NewRNG(2), 1)
				best := time.Duration(math.MaxInt64)
				for range 6 {
					b := begin(c, a.mem)
					c.ColSums(b, a.mats[1], a.mats[0])
					best = min(best, finish(t, b, a.mem))
				}
				fmt.Fprintf(&log, "\nthe pass's %d columns summed in one dispatch: %v", cols, best)
			}
			t.Log("\n" + log.String())
		})
	}
}
