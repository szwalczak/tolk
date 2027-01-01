package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The decisions and derivations these tests cite are those of
// tasks/09-inference.md.

// rowsOf returns rows lo … hi−1 of x (contiguous, d columns), a matrix that
// shares x's memory.
func rowsOf(x *tensor.Tensor, lo, hi int) *tensor.Tensor {
	d := x.Shape[1]
	return tensor.FromSlice(x.Data[lo*d:hi*d], hi-lo, d)
}

// keyOf returns the key of position i in head h of c: column i of its Kᵀ.
func keyOf(c *KV, h, i int) []float32 {
	key := make([]float32, c.dh)
	for p := range key {
		key[p] = c.kT[h].At(p, i)
	}
	return key
}

// TestAttendAtAnOffset is attend's contract at n₀ = n − r > 0 (derivation 6):
// the r queries of the last positions give the last r rows of O and of A of
// all n queries, to the bit, a zero's sign included, at every r from 1 to n.
// The keys and values are those of all n positions, so each row adds the same
// terms in the same order. V has a column of +0 and one of −0, so O has zeros,
// whose signs must match too. forwardT gives forward's O and A to the bit, from
// Kᵀ as a cache keeps it: the first n columns of a wider buffer, whose rows are
// further apart than n (step 7 of tasks/09-inference.md).
func TestAttendAtAnOffset(t *testing.T) {
	const n, dh, wider = 9, 4, 14
	q, k, v, _ := attendInputs(21, n, dh)
	for i := range n {
		v.Set(0, i, 1) // a column of +0
		v.Set(float32(math.Copysign(0, -1)), i, 2)
	}
	kT := &tensor.Tensor{Data: make([]float32, dh*wider), Shape: []int{dh, n}, Strides: []int{wider, 1}}
	for i := range n {
		for p := range dh {
			kT.Set(k.At(i, p), p, i)
		}
	}
	var whole, last, cached attend
	wantO, wantA := clone(whole.forward(q, k, v)), clone(whole.a)
	for r := 1; r <= n; r++ {
		if o := cached.forwardT(rowsOf(q, n-r, n), kT, v); !testutil.SameBits(o.Data, wantO.Data[(n-r)*dh:]) ||
			!testutil.SameBits(cached.a.Data, wantA.Data[(n-r)*n:]) {
			t.Errorf("r = %d: forwardT from Kᵀ gives O = %v and A = %v, want the last rows of %v and %v", r, o, cached.a, wantO, wantA)
		}
		o := last.forward(rowsOf(q, n-r, n), k, v)
		if !slices.Equal(o.Shape, []int{r, dh}) || !slices.Equal(last.a.Shape, []int{r, n}) {
			t.Errorf("r = %d: O has shape %v and A %v, want %d×%d and %d×%d", r, o.Shape, last.a.Shape, r, dh, r, n)
			continue
		}
		if !testutil.SameBits(o.Data, wantO.Data[(n-r)*dh:]) {
			t.Errorf("r = %d: O = %v, want the last rows of %v", r, o, wantO)
		}
		if !testutil.SameBits(last.a.Data, wantA.Data[(n-r)*n:]) {
			t.Errorf("r = %d: A = %v, want the last rows of %v", r, last.a, wantA)
		}
	}
}

// TestAttendBackwardAfterAnOffset: backward runs only after a forward at n₀ = 0.
// After one at an offset, a dO of O's shape panics, and so does one of V's, as
// a dO of another shape than O does. After a forwardT, which keeps no K, it
// panics too, even at the offset 0. A forward at 0 then makes backward run
// again, as on a fresh attend.
func TestAttendBackwardAfterAnOffset(t *testing.T) {
	const n, dh = 5, 3
	q, k, v, r := attendInputs(22, n, dh)
	var h, fresh attend
	h.forward(rowsOf(q, 2, n), k, v)
	testutil.MustPanicWith(t, "backward after an offset", "nn: attend.backward: after a forward of 3 queries at the offset 2, want one at 0", func() {
		h.backward(tensor.New(n-2, dh))
	})
	testutil.MustPanicWith(t, "backward with dO of V's shape after an offset", "nn: attend.Backward: dy has shape [5 3], want [3 3]", func() {
		h.backward(tensor.New(n, dh))
	})
	h.forwardT(q, tensor.TransposeInto(nil, k), v)
	testutil.MustPanicWith(t, "backward after forwardT", "nn: attend.backward: after a forward from Kᵀ, want one from K", func() {
		h.backward(r)
	})
	h.forward(q, k, v)
	fresh.forward(q, k, v)
	gotQ, gotK, gotV := h.backward(r)
	wantQ, wantK, wantV := fresh.backward(r)
	if !slices.Equal(gotQ.Data, wantQ.Data) || !slices.Equal(gotK.Data, wantK.Data) || !slices.Equal(gotV.Data, wantV.Data) {
		t.Error("backward after a forward at 0 differs from a fresh attend's")
	}
}

// extendStd is the σ of the weights of the tests of Extend, at d = extendD: the
// entries of Z are then about 1, as attentionStd makes them at d = 12.
const (
	extendD   = 64
	extendStd = 0.15
)

// chunkings returns ways to cut t rows into chunks: all at once, one row at a
// time, chunks of 3 and 5 in turn, and three random splits from rng. Each is a
// list of sizes ≥ 1 that sum to t.
func chunkings(t int, rng *tensor.RNG) [][]int {
	whole, ones, alternating := []int{t}, make([]int, t), []int{}
	for i := range ones {
		ones[i] = 1
	}
	for left, i := t, 0; left > 0; i++ {
		size := min(left, 3+2*(i%2))
		alternating = append(alternating, size)
		left -= size
	}
	all := [][]int{whole, ones, alternating}
	for range 3 {
		var split []int
		for left := t; left > 0; {
			size := 1 + rng.IntN(min(left, 20))
			split = append(split, size)
			left -= size
		}
		all = append(all, split)
	}
	return all
}

// TestExtendIsForward is D5's contract (derivation 6): the rows of a window of t
// rows built by Extend in chunks, from an empty cache, are Forward's rows of the
// window, to the bit, with +0 and −0 as one value, and the cache then holds
// Forward's K, as the columns of Kᵀ, and V, to the bit. At t = 64 the full
// pass's products of Proj and Out run on every core and its heads' on the NEON
// kernel's blocks of 4 rows, while a chunk of one row runs on one core, on
// NEON's path of one row (step 7 of tasks/09-inference.md) and the Go kernel's
// columns left over, with Kᵀ read in place from the cache. With a Rotary (D6
// of tasks/11-modern.md) a chunk's rows turn at the positions after those the
// cache holds, so the same holds, and the cache holds the keys turned, as
// Forward turns them. With BF16 in the layer, Proj and Out (D12 there) the
// same holds too. Forward runs on a layer of the same weights, and Extend on
// one that no Forward has run for the first chunking, whose heads Extend
// makes, and after a Forward of its own for every other chunking, whose heads
// Extend reuses: each takes the layer's BF16. With G < H heads of keys and
// values (derivation 8 of tasks/11-modern.md), the cache holds G heads, each
// group's K and V, and the same holds.
func TestExtendIsForward(t *testing.T) {
	for _, bf16 := range []bool{false, true} {
		for _, rope := range []bool{false, true} {
			for _, heads := range [][2]int{{1, 1}, {2, 2}, {4, 4}, {4, 1}, {4, 2}} {
				for _, n := range []int{1, 7, 64} {
					extendIsForward(t, heads[0], heads[1], n, rope, bf16)
				}
			}
		}
	}
}

// extendIsForward is TestExtendIsForward for one layer, of the given heads of
// queries and kv of keys and values, a Rotary if rope and its products in
// bf16 if bf16, on a window of n rows.
func extendIsForward(t *testing.T, heads, kv, n int, rope, bf16 bool) {
	t.Helper()
	ref, x, _ := newTestGQA(uint64(10*heads+100*kv+n), 1, n, extendD, heads, kv, extendStd)
	a, _, _ := newTestGQA(uint64(10*heads+100*kv+n), 1, n, extendD, heads, kv, extendStd)
	dh := extendD / heads
	w := extendD + 2*kv*dh // Z's columns
	for _, l := range []*Attention{ref, a} {
		l.BF16, l.Proj.BF16, l.Out.BF16 = bf16, bf16, bf16
		if rope {
			l.Rotary = NewRotary(dh)
		}
	}
	want := clone(ref.Forward(x, n))
	z := clone(ref.Proj.Forward(x))
	if rope {
		NewRotary(dh).Forward(z, extendD+kv*dh, n, 0)
	}
	for k, chunks := range chunkings(n, tensor.NewRNG(uint64(n))) {
		name := fmt.Sprintf("%d heads, %d of keys and values, t = %d, RoPE %t, BF16 %t, chunks %v", heads, kv, n, rope, bf16, chunks)
		if k%2 == 1 {
			a.Forward(x, n)
		}
		c := NewKV(kv*dh, kv, n+1)
		lo := 0
		for _, r := range chunks {
			y := a.Extend(rowsOf(x, lo, lo+r), c)
			if !slices.Equal(y.Data, want.Data[lo*extendD:(lo+r)*extendD]) {
				t.Errorf("%s: rows %d … %d differ from Forward's", name, lo, lo+r-1)
			}
			lo += r
			if c.Len() != lo {
				t.Errorf("%s: Len = %d after %d rows", name, c.Len(), lo)
			}
		}
		if len(c.kT) != kv {
			t.Fatalf("%s: a cache of %d heads", name, len(c.kT))
		}
		for g := range kv {
			for i := range n {
				k0, v0 := extendD+g*dh, extendD+kv*dh+g*dh
				row := z.Data[i*w : (i+1)*w]
				if !testutil.SameBits(keyOf(c, g, i), row[k0:k0+dh]) || !testutil.SameBits(c.v[g].Data[i*dh:(i+1)*dh], row[v0:v0+dh]) {
					t.Errorf("%s: head %d holds another K or V at position %d", name, g, i)
				}
			}
		}
	}
}

// TestKV: a new cache is empty, Len 0, each head's Kᵀ of no columns and V of no
// rows, each Extend adds its rows, a cache at capacity refuses another row and
// changes nothing, and Reset empties it and keeps its memory: the next
// sequence is what a new cache gives.
func TestKV(t *testing.T) {
	const n, heads, capacity = 6, 2, 5
	a, x, _ := newTestAttention(31, 1, n, extendD, heads, extendStd)
	c := NewKV(extendD, heads, capacity)
	empty := func(when string) {
		for h := range heads {
			if c.Len() != 0 || c.kT[h].Size() != 0 || c.v[h].Shape[0] != 0 || len(c.v[h].Data) != 0 {
				t.Errorf("%s: Len = %d, and head %d's Kᵀ has shape %v, V %d rows and %d numbers",
					when, c.Len(), h, c.kT[h].Shape, c.v[h].Shape[0], len(c.v[h].Data))
			}
		}
	}
	empty("a new cache")
	a.Extend(rowsOf(x, 0, 3), c)
	a.Extend(rowsOf(x, 3, 5), c)
	if c.Len() != capacity {
		t.Fatalf("Len = %d after 5 rows", c.Len())
	}
	kT, v := slices.Clone(c.kT[1].Data), slices.Clone(c.v[1].Data)
	testutil.MustPanicWith(t, "a row past the capacity", "nn: Attention.Extend: 1 rows after the 5 of a cache of capacity 5", func() {
		a.Extend(rowsOf(x, 5, 6), c)
	})
	if c.Len() != capacity || !testutil.SameBits(c.kT[1].Data, kT) || !testutil.SameBits(c.v[1].Data, v) {
		t.Errorf("a refused Extend changed the cache: Len %d", c.Len())
	}

	memory := &c.kT[0].Data[0]
	c.Reset()
	empty("after Reset")
	got := clone(a.Extend(rowsOf(x, 2, 6), c))
	if &c.kT[0].Data[0] != memory {
		t.Error("Reset gave the cache new memory")
	}
	if want := a.Extend(rowsOf(x, 2, 6), NewKV(extendD, heads, capacity)); !testutil.SameBits(got.Data, want.Data) {
		t.Errorf("after Reset Y = %v, want a new cache's %v", got, want)
	}
}

// TestKVDrop is Drop's contract (derivation 9 of tasks/11-modern.md). A
// layer of 4 heads and one of 4 heads of queries over 2 of keys and values
// fill a cache of 6 positions, and Drop forgets k = 0, 1, 3 and all 6:
//   - Start is k, Len 6 − k, and the kept keys and values are those of
//     positions k … 5, to the bit, at the front of their buffers
//   - without a Rotary the layer reads no position, so each later Extend of
//     one row, up to the capacity, gives the last row of Forward over the
//     window of the rows kept and the new ones, to the bit (the last row adds
//     no zero of A, derivation 6 of tasks/09-inference.md)
//   - with one, the new row turns at Start + Len, its own position, not at
//     Len: its key is the last key of a cache that never dropped, to the bit
//   - Drops add up: Start is the sum of their k
//   - Reset empties the cache and sets Start to 0 again
//   - a Drop allocates nothing
func TestKVDrop(t *testing.T) {
	const n, capacity, d = 6, 9, extendD
	for _, heads := range [][2]int{{4, 4}, {4, 2}} {
		for _, k := range []int{0, 1, 3, n} {
			for _, rope := range []bool{false, true} {
				name := fmt.Sprintf("%d heads, %d of keys and values, RoPE %t, Drop(%d)", heads[0], heads[1], rope, k)
				a, x, _ := newTestGQA(71, 1, capacity+k, d, heads[0], heads[1], extendStd)
				dh := d / heads[0]
				if rope {
					a.Rotary = NewRotary(dh)
				}
				c := NewKV(heads[1]*dh, heads[1], capacity)
				a.Extend(rowsOf(x, 0, 2), c)
				a.Extend(rowsOf(x, 2, n), c)
				keys, values := make([][][]float32, heads[1]), make([][]float32, heads[1])
				for g := range heads[1] {
					for i := range n {
						keys[g] = append(keys[g], keyOf(c, g, i))
					}
					values[g] = slices.Clone(c.v[g].Data)
				}
				c.Drop(k)
				if c.Start() != k || c.Len() != n-k {
					t.Fatalf("%s: Start %d and Len %d, want %d and %d", name, c.Start(), c.Len(), k, n-k)
				}
				for g := range heads[1] {
					for i := range n - k {
						if !testutil.SameBits(keyOf(c, g, i), keys[g][k+i]) {
							t.Errorf("%s: head %d holds another key at column %d, want position %d's", name, g, i, k+i)
						}
					}
					if !testutil.SameBits(c.v[g].Data, values[g][k*dh:]) {
						t.Errorf("%s: head %d holds other values, want those of positions %d … %d", name, g, k, n-1)
					}
				}
				if rope {
					whole := NewKV(heads[1]*dh, heads[1], n+1)
					a.Extend(rowsOf(x, 0, n+1), whole)
					a.Extend(rowsOf(x, n, n+1), c)
					for g := range heads[1] {
						if !testutil.SameBits(keyOf(c, g, n-k), keyOf(whole, g, n)) {
							t.Errorf("%s: head %d's new key is not position %d's", name, g, n)
						}
					}
					continue
				}
				ref, _, _ := newTestGQA(71, 1, capacity+k, d, heads[0], heads[1], extendStd)
				for end := n + 1; end <= capacity+k; end++ { // the window is rows k … end − 1
					got := a.Extend(rowsOf(x, end-1, end), c).Data
					want := ref.Forward(rowsOf(x, k, end), end-k).Data[(end-k-1)*d:]
					if !testutil.SameBits(got, want) {
						t.Errorf("%s: the row of position %d differs from Forward's last row over rows %d … %d", name, end-1, k, end-1)
					}
				}
				if c.Len() != capacity {
					t.Errorf("%s: Len %d after filling the cache", name, c.Len())
				}
			}
		}
	}

	a, x, _ := newTestAttention(72, 1, 4, d, 2, extendStd)
	c := NewKV(d, 2, 4)
	a.Extend(x, c)
	c.Drop(1)
	c.Drop(2)
	if c.Start() != 3 || c.Len() != 1 {
		t.Errorf("Drop(1) and Drop(2) of 4: Start %d and Len %d, want 3 and 1", c.Start(), c.Len())
	}
	if allocs := testing.AllocsPerRun(10, func() {
		c.Drop(1)
		c.resize(4) // back to 4 positions, whatever they hold
	}); allocs != 0 {
		t.Errorf("a Drop allocates %v times", allocs)
	}
	c.Reset()
	if c.Start() != 0 || c.Len() != 0 {
		t.Errorf("after Reset Start %d and Len %d, want 0 and 0", c.Start(), c.Len())
	}
}

// TestKVKeep is Keep's contract (derivation 1 of tasks/13-conversation.md). A
// layer of 4 heads and one of 4 heads of queries over 2 of keys and values,
// with a Rotary and without, fill a cache of 6 positions, from position 0 and
// after a Drop of 2, and Keep leaves k = 0, 1, 3 and all 6:
//   - Len is k and Start is as it was, and the kept keys and values are those
//     of the first k positions held, to the bit
//   - an Extend then goes on with other rows than the ones forgotten: its Y,
//     and every key and value held after it, are those of a cache that held the
//     k positions alone and never saw the others, to the bit
//   - it allocates nothing
func TestKVKeep(t *testing.T) {
	const n, capacity, d = 6, 9, extendD
	for _, heads := range [][2]int{{4, 4}, {4, 2}} {
		for _, k := range []int{0, 1, 3, n} {
			for _, rope := range []bool{false, true} {
				for _, drop := range []int{0, 2} {
					name := fmt.Sprintf("%d heads, %d of keys and values, RoPE %t, after Drop(%d), Keep(%d)", heads[0], heads[1], rope, drop, k)
					a, x, _ := newTestGQA(73, 1, drop+n, d, heads[0], heads[1], extendStd)
					_, other, _ := newTestGQA(74, 1, capacity, d, heads[0], heads[1], extendStd)
					dh := d / heads[0]
					if rope {
						a.Rotary = NewRotary(dh)
					}
					hold := func(rows int) *KV { // the first rows of x, the first drop of them forgotten
						c := NewKV(heads[1]*dh, heads[1], capacity)
						if drop+rows > 0 {
							a.Extend(rowsOf(x, 0, drop+rows), c)
						}
						c.Drop(drop)
						return c
					}
					same := func(when string, c, want *KV) {
						if c.Start() != want.Start() || c.Len() != want.Len() {
							t.Fatalf("%s: %s: Start %d and Len %d, want %d and %d", name, when, c.Start(), c.Len(), want.Start(), want.Len())
						}
						for g := range heads[1] {
							for i := range c.Len() {
								if !testutil.SameBits(keyOf(c, g, i), keyOf(want, g, i)) {
									t.Errorf("%s: %s: head %d holds another key at column %d", name, when, g, i)
								}
							}
							if !testutil.SameBits(c.v[g].Data, want.v[g].Data) {
								t.Errorf("%s: %s: head %d holds other values", name, when, g)
							}
						}
					}
					c, want := hold(n), hold(k)
					c.Keep(k)
					same("kept", c, want)
					for _, r := range [][2]int{{0, 2}, {2, 3}} { // two rows, and one
						rows := rowsOf(other, r[0], r[1])
						got := clone(a.Extend(rows, c))
						if y := a.Extend(rows, want); !testutil.SameBits(got.Data, y.Data) {
							t.Errorf("%s: rows %d … %d after it give Y = %v, want %v", name, r[0], r[1]-1, got, y)
						}
					}
					same("gone on", c, want)
				}
			}
		}
	}

	c := NewKV(d, 2, 4)
	if allocs := testing.AllocsPerRun(10, func() {
		c.resize(4)
		c.Keep(2)
	}); allocs != 0 {
		t.Errorf("a Keep allocates %v times", allocs)
	}
}

// BenchmarkKVDrop times a Drop of 1 from a full cache of one layer (step 12
// of tasks/11-modern.md): the move of its kept keys and values, 2·(T − 1)·d
// numbers, at the layer shapes of the wider M (d = 256, 8 heads, T = 256) and
// GPT-2's (d = 768, 12 heads, T = 1024). A roll takes L of them, one in each
// block. It reports µs a Drop and the bytes moved a second, read and written
// once each:
//
//	go test -run '^$' -bench KVDrop ./internal/nn
func BenchmarkKVDrop(b *testing.B) {
	for _, s := range []struct {
		name               string
		d, heads, capacity int
	}{{"M", 256, 8, 256}, {"GPT-2", 768, 12, 1024}} {
		b.Run(s.name, func(b *testing.B) {
			c := NewKV(s.d, s.heads, s.capacity)
			c.resize(s.capacity)
			for b.Loop() {
				c.Drop(1)
				c.resize(s.capacity) // full again, whatever its last position holds
			}
			moved := float64(2 * (s.capacity - 1) * s.d * 4)
			b.ReportMetric(b.Elapsed().Seconds()*1e6/float64(b.N), "µs/drop")
			b.ReportMetric(2*moved*float64(b.N)/b.Elapsed().Seconds()/1e9, "GB/s")
		})
	}
}

// TestExtendThenForward: an Extend overwrites what Backward and Weights read, so
// both panic until the next Forward. After it the layer gives what a fresh
// layer gives, in both passes, and a Forward, here of another sequence, does
// not touch the cache: Extend goes on from where it was, as though nothing had
// run in between.
func TestExtendThenForward(t *testing.T) {
	const windows, n, heads = 2, 5, 4
	used, x, r := newTestAttention(41, windows, n, extendD, heads, extendStd)
	fresh, _, _ := newTestAttention(41, windows, n, extendD, heads, extendStd)
	_, other, _ := newTestAttention(42, windows, n, extendD, heads, extendStd)
	want := clone(fresh.Forward(other, n))
	wantDX := clone(fresh.Backward(r))
	wantW := clone(fresh.Weights(1, 3))

	c := NewKV(extendD, heads, n)
	rows := clone(used.Forward(x, n)) // window 0's are the rows Extend gives
	first := clone(used.Extend(rowsOf(x, 0, 2), c))
	testutil.MustPanicWith(t, "Backward after Extend", "nn: Attention.Backward: no Forward before it, or an Extend since", func() {
		used.Backward(r)
	})
	testutil.MustPanicWith(t, "Weights after Extend", "nn: Attention.Weights: window 0 and head 0, of 0 windows", func() {
		used.Weights(0, 0)
	})

	if got := used.Forward(other, n); !slices.Equal(got.Data, want.Data) {
		t.Errorf("Forward after Extend: Y = %v, want %v", got, want)
	}
	if got := used.Backward(r); !slices.Equal(got.Data, wantDX.Data) {
		t.Errorf("Backward after Extend and Forward: dX = %v, want %v", got, wantDX)
	}
	if got := used.Weights(1, 3); !slices.Equal(got.Data, wantW.Data) {
		t.Errorf("Weights after Extend and Forward: %v, want %v", got, wantW)
	}
	rest := used.Extend(rowsOf(x, 2, n), c)
	if !slices.Equal(first.Data, rows.Data[:2*extendD]) || !slices.Equal(rest.Data, rows.Data[2*extendD:n*extendD]) {
		t.Error("Extend before and after a Forward of another sequence differs from Forward's rows of the window")
	}
}

// TestExtendAllocates (D5, D10 of tasks/08-tinystories.md): once a prefill has
// grown the buffers, an Extend of one row allocates no tensor. It allocates as
// often as a Forward of one row, the same bytes at every length of the cache,
// so no buffer grows with it, and fewer than one row of Y: what is left is the
// closures of the parallel loops. The cache stands at its length n₀ before
// each call, by resize, which keeps its rows. Each count is the least of three
// measurements (testutil.LeastAllocated), so that what the runtime allocates
// on its own under load does not count.
func TestExtendAllocates(t *testing.T) {
	const heads, capacity = 4, 64
	a, x, _ := newTestAttention(51, 1, capacity, extendD, heads, extendStd)
	one := rowsOf(x, 0, 1)
	forward, _ := testutil.LeastAllocated(3, 10, func() { a.Forward(one, 1) })
	c := NewKV(extendD, heads, capacity)
	a.Extend(rowsOf(x, 0, capacity), c) // the prefill: every buffer at its largest
	first := -1.0
	for _, n0 := range []int{0, 1, capacity / 2, capacity - 1} {
		allocs, bytes := testutil.LeastAllocated(3, 10, func() {
			c.resize(n0)
			a.Extend(one, c)
		})
		t.Logf("n₀ = %d: %.0f allocations, %.0f bytes; a Forward of one row %.0f allocations", n0, allocs, bytes, forward)
		if first < 0 {
			first = bytes
		}
		if row := float64(4 * extendD); allocs > forward || bytes != first || !(bytes < row) {
			t.Errorf("at n₀ = %d an Extend of one row allocates %.0f times, %.0f bytes; want at most %.0f times, %.0f bytes as at n₀ = 0, under a row's %.0f",
				n0, allocs, bytes, forward, first, row)
		}
	}
}

// TestKVBadInputPanics: every way to misuse a cache panics, with the package's
// message, and a refused Extend changes nothing.
func TestKVBadInputPanics(t *testing.T) {
	for _, tt := range []struct{ d, heads, capacity int }{
		{0, 1, 4}, {4, 0, 4}, {4, -1, 4}, {6, 4, 4}, {4, 2, 0}, {4, 2, -1},
	} {
		testutil.MustPanicWith(t, fmt.Sprintf("NewKV(%d, %d, %d)", tt.d, tt.heads, tt.capacity), "nn: NewKV", func() {
			NewKV(tt.d, tt.heads, tt.capacity)
		})
	}
	const d, heads = 8, 2
	a, x, _ := newTestAttention(61, 1, 3, d, heads, attentionStd)
	for _, tt := range []struct {
		name string
		x    *tensor.Tensor
		c    *KV
	}{
		{"x not a matrix", tensor.New(d), NewKV(d, heads, 4)},
		{"no rows", tensor.New(0, d), NewKV(d, heads, 4)},
		{"other columns", tensor.New(2, d+1), NewKV(d, heads, 4)},
		{"a cache of other heads", x, NewKV(2*d, 2*heads, 4)}, // d_h as the layer's
		{"a cache of another width", x, NewKV(2*d, heads, 4)},
		{"a cache too short", x, NewKV(d, heads, 2)},
	} {
		testutil.MustPanicWith(t, tt.name, "nn: Attention.Extend", func() { a.Extend(tt.x, tt.c) })
		if tt.c.Len() != 0 {
			t.Errorf("%s: the cache holds %d positions", tt.name, tt.c.Len())
		}
	}
	full := NewKV(d, heads, 4)
	a.Extend(x, full)
	for _, k := range []int{-1, 4} {
		testutil.MustPanicWith(t, fmt.Sprintf("Drop(%d) of 3", k), "nn: KV.Drop", func() { full.Drop(k) })
		testutil.MustPanicWith(t, fmt.Sprintf("Keep(%d) of 3", k), "nn: KV.Keep", func() { full.Keep(k) })
		if full.Len() != 3 || full.Start() != 0 {
			t.Errorf("a refused Drop(%d) or Keep(%d) left Len %d and Start %d", k, k, full.Len(), full.Start())
		}
	}
	a.Rotary = NewRotary(2 * d / heads) // the columns of two heads
	c := NewKV(d, heads, 4)
	testutil.MustPanicWith(t, "a Rotary of another d_h", "nn: Attention.Extend", func() { a.Extend(x, c) })
	if c.Len() != 0 {
		t.Errorf("a Rotary of another d_h: the cache holds %d positions", c.Len())
	}
	// A layer of one head of keys and values takes a cache of one head of d_h
	// (derivation 8 of tasks/11-modern.md), and refuses one of its H heads;
	// the layer of H refuses the cache of one.
	gqa, _, _ := newTestGQA(62, 1, 3, d, heads, 1, attentionStd)
	one, all := NewKV(d/heads, 1, 4), NewKV(d, heads, 4)
	testutil.MustPanicWith(t, "a cache of every head for a layer of one", "nn: Attention.Extend", func() { gqa.Extend(x, all) })
	testutil.MustPanicWith(t, "a cache of one head for a layer of every head", "nn: Attention.Extend", func() { a.Extend(x, one) })
	if all.Len() != 0 || one.Len() != 0 {
		t.Error("a refused cache holds positions")
	}
	gqa.Extend(x, one)
	if one.Len() != 3 {
		t.Errorf("a cache of one head: Len %d after 3 rows", one.Len())
	}
}
