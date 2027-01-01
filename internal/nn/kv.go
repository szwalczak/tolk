package nn

import (
	"fmt"

	"tolk/internal/tensor"
)

// KV is the cache of one sequence in one layer of attention (D5 of
// tasks/09-inference.md): for each head g of keys and values, the keys K⁽ᵍ⁾
// and the values V⁽ᵍ⁾ of positions 0 … Len()−1, a row of d_h each, which
// Attention.Extend appends and reads. A new position needs the keys and
// values of every position before it, and nothing else of them (derivation 6
// there), so a cache of them is all that generation keeps of the sequence. A
// layer of GPT-2's has a head of keys and values for each of its H heads; one
// of grouped queries has G, which its H/G heads of queries in a group share
// (derivation 8 of tasks/11-modern.md), and its cache is H/G times smaller.
//
// It holds at most the capacity that NewKV gave it, whose memory,
// 2·capacity·G·d_h float32s, NewKV allocates once. Each head keeps two
// buffers of its own, so that both products of attention read them in place,
// with no copy at a step:
//   - Kᵀ⁽ᵍ⁾, d_h×capacity, a column per position. Q·Kᵀ reads its first Len()
//     columns, a view whose rows are capacity apart, which tensor.MatMul reads
//     where it is (step 7 of tasks/09-inference.md). Its transpose for every
//     step took 14% of a cached step at GPT-2's shape (D5 there)
//   - V⁽ᵍ⁾, capacity×d_h, a row per position. A·V reads its first Len() rows
//
// The positions it holds are consecutive, Start() … Start()+Len()−1, in
// order: 0 … Len()−1 until a Drop, which forgets the oldest, so that a cache
// rolls past its capacity (derivation 9 of tasks/11-modern.md). Keep forgets
// the newest instead, so that a cache goes back to an earlier row and on from
// there (derivation 1 of tasks/13-conversation.md). Column j of Kᵀ and row j
// of V are position Start() + j.
//
// One KV holds one sequence of one layer: a model keeps one for each of its
// blocks.
type KV struct {
	kT, v       []*tensor.Tensor // per head of keys and values: Kᵀ⁽ᵍ⁾, d_h×Len(), the first columns of a d_h×capacity buffer; V⁽ᵍ⁾, Len()×d_h, the first rows of a capacity×d_h one
	dh          int              // d_h
	n, capacity int              // the positions held, and the most there is room for
	start       int              // the position of the first held, column 0 of Kᵀ and row 0 of V
}

// NewKV returns an empty cache of the given number of heads of keys and
// values, d columns of each in all, d/heads a head, with room for capacity
// positions. For a layer of GPT-2's, d and heads are the layer's; for one of
// G heads of keys and values, of d_h columns each, they are G·d_h and G.
//
// Panics unless d ≥ 1, heads ≥ 1 divides d, and capacity ≥ 1.
func NewKV(d, heads, capacity int) *KV {
	if d < 1 || heads < 1 || d%heads != 0 || capacity < 1 {
		panic(fmt.Sprintf("nn: NewKV: d = %d, heads = %d, capacity = %d; want heads ≥ 1 dividing d ≥ 1, and capacity ≥ 1", d, heads, capacity))
	}
	c := &KV{kT: make([]*tensor.Tensor, heads), v: make([]*tensor.Tensor, heads), dh: d / heads, capacity: capacity}
	for h := range heads {
		c.kT[h], c.v[h] = tensor.New(c.dh, capacity), tensor.New(capacity, c.dh)
	}
	c.Reset()
	return c
}

// Len returns the number of positions that c holds.
func (c *KV) Len() int { return c.n }

// Start returns the position of the oldest that c holds, and of the next row
// that Extend appends if c holds none: 0 after NewKV and Reset, and k more
// after a Drop of k. Keep leaves it. The next row is at Start() + Len().
func (c *KV) Start() int { return c.start }

// Reset empties c, Len 0 and Start 0, and keeps its memory for the next
// sequence.
func (c *KV) Reset() {
	c.start = 0
	c.resize(0)
}

// Drop forgets the k oldest positions that c holds (derivation 9 of
// tasks/11-modern.md): Start grows by k and Len falls by k, and the keys and
// values of the positions kept move to the front of their buffers, in order,
// their bits as they were, so that Kᵀ and V stay views of their first Len()
// columns and rows. So a cache with RoPE rolls: past its capacity, a Drop of
// 1 before each Extend of one row keeps the last capacity positions, each key
// turned at its own position, and the new row attends to them alone, a band
// of attention. The next row is at Start() + Len(), whatever Drop forgot.
//
// It moves (Len() − k)·2·G·d_h numbers, the cache that is kept: at a full
// cache of capacity T, 2·T·G·d_h a Drop of 1, about the cache's size, which
// the step measures against a step of attention (tasks/11-modern.md). It
// allocates nothing.
//
// Panics, with nothing changed, unless 0 ≤ k ≤ Len().
func (c *KV) Drop(k int) {
	if k < 0 || k > c.n {
		panic(fmt.Sprintf("nn: KV.Drop: %d of the %d positions held, want 0 ≤ k ≤ %d", k, c.n, c.n))
	}
	kept := c.n - k
	for g := range c.kT {
		kT, v := c.kT[g].Data, c.v[g].Data
		for p := range c.dh { // row p of Kᵀ, a column per position
			row := kT[p*c.capacity : p*c.capacity+c.n]
			copy(row, row[k:])
		}
		copy(v, v[k*c.dh:]) // V's rows, Len()×d_h
	}
	c.start += k
	c.resize(kept)
}

// Keep forgets all but the n oldest positions that c holds, the counterpart of
// Drop: Len becomes n and Start stays, so the next row is at Start() + n. A
// row's keys and values depend on the rows up to it and on none after it
// (derivation 1 of tasks/13-conversation.md), so those kept are, to the bit,
// what c held when it held n positions, and an Extend goes on from there with
// other rows than the ones forgotten. So a cache passes from one text to
// another that begins alike, and runs only what follows their common prefix.
//
// It moves no number, since the positions kept are at the front of their
// buffers already, and allocates nothing: its cost is a few words a head,
// whatever c holds.
//
// Panics, with nothing changed, unless 0 ≤ n ≤ Len().
func (c *KV) Keep(n int) {
	if n < 0 || n > c.n {
		panic(fmt.Sprintf("nn: KV.Keep: %d of the %d positions held, want 0 ≤ n ≤ %d", n, c.n, c.n))
	}
	c.resize(n)
}

// resize sets Len to n, 0 ≤ n ≤ capacity: each head's Kᵀ becomes the first n
// columns of its buffer, its Shape[1] = n with its strides (capacity, 1) kept,
// and its V the first n rows of its own. Their numbers stay where they are.
func (c *KV) resize(n int) {
	for h := range c.kT {
		c.kT[h].Shape[1] = n
		firstRows(c.v[h], n)
	}
	c.n = n
}

// firstRows makes t, a contiguous matrix whose Data has the capacity of n rows,
// its first n rows: Data resliced and Shape[0] = n, its numbers kept, without
// allocating. tensor.Reuse would do the same, but its contract leaves the
// numbers undefined.
func firstRows(t *tensor.Tensor, n int) {
	t.Data, t.Shape[0] = t.Data[:n*t.Shape[1]], n
}

// append adds r positions to c, whose keys and values are in z
// (r×(d + 2·G·d_h), Proj's output for them, in Attention's order of
// columns): for each head g of the G that c holds, the columns d + g·d_h …
// of K, as columns of Kᵀ, and d + G·d_h + g·d_h … of V, as rows, after the
// Len() positions held. K starts after Q's d columns, at the width of z less
// the 2·G·d_h of K and V.
func (c *KV) append(z *tensor.Tensor) {
	r, w, n0 := z.Shape[0], z.Shape[1], c.n
	kv := len(c.kT) * c.dh
	k0 := w - 2*kv // d, where K starts
	c.resize(n0 + r)
	for g := range c.kT {
		kT, v, dh := c.kT[g].Data, c.v[g].Data, c.dh
		for i := range r {
			row, at := z.Data[i*w:(i+1)*w], n0+i
			for p, x := range row[k0+g*dh : k0+(g+1)*dh] {
				kT[p*c.capacity+at] = x // Kᵀ[p, n₀+i]
			}
			copy(v[at*dh:(at+1)*dh], row[k0+kv+g*dh:])
		}
	}
}

// Extend runs the layer on r new rows of one sequence, x (r×d), the positions
// s + n₀ … s + n₀+r−1 after the n₀ = c.Len() whose keys and values c holds,
// from s = c.Start(), 0 unless c has dropped some (D5 and derivation 6 of
// tasks/09-inference.md, derivation 9 of tasks/11-modern.md). It appends the
// new rows' keys and values to c, and returns Y (r×d), Out's tensor until the
// next Forward or Extend:
//
//	Z          = Proj(x)                                (r×(d + 2·G·d_h))
//	Q, K       = turned by Rotary, if the layer has one, row i at
//	             position s + n₀ + i
//	K⁽ᵍ⁾, V⁽ᵍ⁾ = c's rows of head g of keys and values, then those of Z
//	             after them                                  ((n₀+r)×d_h)
//	O⁽ʰ⁾       = attend(Q⁽ʰ⁾, K⁽ᵍ⁽ʰ⁾⁾, V⁽ᵍ⁽ʰ⁾⁾), at the offset n₀  (r×d_h)
//	Y          = Out(O)                                        (r×d)
//
// with g(h) the group of head h (derivation 8 of tasks/11-modern.md), so the
// r = H/G heads of a group read one head of c. attend reads K⁽ᵍ⁾ as c keeps
// it, Kᵀ⁽ᵍ⁾, in place (attend.forwardT). So a new row attends to the
// positions that c holds and to the new rows before it, whatever c dropped:
// after a Drop, only the positions kept. With a Rotary, c keeps the keys
// turned at their positions, as Forward turns them (D6 of
// tasks/11-modern.md). With BF16, c keeps K and V as Proj gives them, and the
// heads' products round them as they read them, as in Forward (D12 there),
// so the contract below holds with it too.
//
// Contract:
//   - Extend is Forward a few rows at a time: from an empty c, Extend of the t
//     rows of a window in chunks of any sizes gives Forward(x, t)'s rows, chunk
//     by chunk, to the bit, but that a zero may differ in sign. A row of an
//     earlier chunk adds fewer of A's zeros in A·V than Forward does, and
//     −0 + 0 = +0 (derivation 6). c then holds Forward's K and V of the window,
//     to the bit, K turned by the layer's Rotary if it has one
//   - after a Drop, without a Rotary, the layer reads no position, so the last
//     row of an Extend is the last row of Forward over the window of the rows
//     kept and the new ones, to the bit. With one, the keys kept were turned
//     at their own positions, and the new rows turn at theirs, s + n₀ + i
//   - it runs Proj, Out and the attends of window 0 of the last Forward, so it
//     overwrites what Backward and Weights read: they panic until the next
//     Forward, which works as on a fresh layer
//   - it allocates no tensor once its buffers have grown, by an Extend of as
//     many rows at as long a cache: what is left is the closures of the
//     parallel loops, as in Forward (D10 of tasks/08-tinystories.md)
//
// The heads are the units of a parallel loop, as in Forward, with the entries
// of their r×(n₀+r) matrices A as its work. So a prefill of many rows runs on
// every core, and a step of one row on the calling goroutine.
//
// Panics, with nothing changed, unless x is a matrix of r ≥ 1 rows and d
// columns, c was made for the layer's G heads of keys and values of d_h, and
// c has room for r more positions, or if the layer's Rotary turns heads of
// another d_h than d/Heads.
func (a *Attention) Extend(x *tensor.Tensor, c *KV) *tensor.Tensor {
	d := a.Proj.W.W.Shape[0]
	if len(x.Shape) != 2 || x.Shape[0] < 1 || x.Shape[1] != d {
		panic(fmt.Sprintf("nn: Attention.Extend: x has shape %v, want r×%d with r ≥ 1", x.Shape, d))
	}
	a.checkRotary("Extend")
	r, dh := x.Shape[0], d/a.Heads
	if len(c.kT) != a.KVHeads || c.dh != dh {
		panic(fmt.Sprintf("nn: Attention.Extend: a cache of %d heads of %d columns, want %d heads of %d", len(c.kT), c.dh, a.KVHeads, dh))
	}
	if c.n+r > c.capacity {
		panic(fmt.Sprintf("nn: Attention.Extend: %d rows after the %d of a cache of capacity %d", r, c.n, c.capacity))
	}
	z := a.Proj.Forward(x)
	a.turn(z, r, c.start+c.n)
	c.append(z)
	heads := a.grow(a.Heads)
	a.t, a.attends = 0, a.attends[:0] // no Forward to go back through
	a.o = tensor.Reuse(a.o, r, d)
	o := a.o
	a.each(a.Heads, a.Heads, a.Heads*r*c.n, func(_, h int) {
		col, g, head := h*dh, a.group(h), &heads[h]
		head.bf16 = a.BF16
		head.cq = cut(head.cq, z, 0, col, r, dh)
		paste(o, 0, col, head.forwardT(head.cq, c.kT[g], c.v[g]))
	})
	return a.Out.Forward(o)
}
