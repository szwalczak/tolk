package symmetry

import (
	"fmt"
	"slices"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// alignSweeps is where Align gives up on a start. Each sweep's two
// assignments can only raise ⟨a, T(b)⟩ (Align), so it stops once the
// stream's assignment comes back, and only ties that cycle could keep it
// going.
const alignSweeps = 100

// Alignment is a symmetry of a GPT of GPT-2's layout (step 7 of
// tasks/12c-symmetry.md, derivation 11): a permutation of the residual
// stream's d coordinates, and in each block a permutation of its heads, an
// orthogonal d_h×d_h matrix on each head's values and one on its scores, and
// a permutation of its MLP's units. Apply moves a model by it, and the
// model's function stays as it was, to rounding:
//   - Stream: coordinate i of the moved model is the model's coordinate
//     Stream[i], in the columns of C, of P and of an untied head, in every
//     norm's gain and bias, in the rows of each Proj and Fc₁, and in the
//     columns of each Out and Fc₂ and their biases. A LayerNorm's mean and
//     variance do not see the coordinates' order, and its gain and bias move
//     with them.
//   - Heads[l]: head h of block l is the model's head Heads[l][h], its
//     columns of Q, K and V in Proj and of their biases, and its d_h rows of
//     Out. Its queries' and keys' columns are then turned by Scores[l][h],
//     R, which keeps every score q·kᵀ = (q·R)·(k·R)ᵀ, and its values' by
//     Values[l][h], Q, and its rows of Out by Qᵀ: the pairs of D4 move to
//     (X·R, Rᵀ·Y) and (X·Q, Qᵀ·Y).
//   - Units[l]: unit u of block l's MLP is the model's unit Units[l][u], its
//     column of Fc₁ and its bias, and its row of Fc₂. GELU acts on each unit
//     alone.
//
// Values and Scores are row-major d_h×d_h. Sweeps, Trace and Starts are
// Align's: the sweeps it took from the start it kept, ⟨a, T(b)⟩ after each of
// their assignments, and ⟨a, T(b)⟩ at the end from each of its starts.
type Alignment struct {
	Stream         []int
	Heads, Units   [][]int
	Values, Scores [][][]float64
	Sweeps         int
	Trace, Starts  []float64
}

// Identity returns the alignment that moves nothing, for a model of the
// shape c: every permutation the identity and every turn I. Apply of it
// leaves a model to the bit.
//
// Panics unless c is of the layout that Align takes.
func Identity(c gpt.Config) Alignment {
	checkLayout("Identity", c)
	dh := c.D / c.Heads
	al := Alignment{Stream: perm(c.D)}
	for range c.L {
		al.Heads = append(al.Heads, perm(c.Heads))
		al.Units = append(al.Units, perm(4*c.D))
		var vs, ss [][]float64
		for range c.Heads {
			vs, ss = append(vs, identity(dh)), append(ss, identity(dh))
		}
		al.Values, al.Scores = append(al.Values, vs), append(al.Scores, ss)
	}
	return al
}

// perm returns the identity permutation of n.
func perm(n int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	return p
}

// Align returns the alignment T of b onto a that Ainsworth et al.'s weight
// matching finds (derivation 11 of tasks/12c-symmetry.md): a fixed point of
// coordinate ascent on
//
//	⟨a, T(b)⟩ = (‖a‖² + ‖b‖² − ‖a − T(b)‖²)/2
//
// over all of both models' parameters, in float64. Every move of T keeps
// ‖T(b)‖, so a larger inner product is a smaller distance. Two maximizations
// alternate, each exact given the other:
//   - inside the blocks, with the stream fixed: each pair of heads (h, h′)
//     of a block weighs ‖M_V‖_* + ‖M_S‖_*, where M = X′ᵀX + Y′Yᵀ of a's pair
//     (X, Y) and b's (X′, Y′) has max_{Q ∈ O(d_h)} ⟨M, Q⟩ = ‖M‖_* at
//     Q = polar(M) = UVᵀ, for M = UΣVᵀ (SVD); the heads go by Hungarian on
//     these weights, each matched head by its polar factors; and the units
//     go by Hungarian on ⟨a's unit, b's unit⟩, its column of Fc₁, bias and
//     row of Fc₂;
//   - the stream, with the blocks fixed: Hungarian on the d×d gains
//     ⟨a's coordinate i, T(b)'s coordinate j⟩ summed over every tensor that
//     has the stream as an axis.
//
// Coordinate ascent stops at a fixed point that depends on its start. Given
// any stream, the inner step fits the heads' turns and the units' order to it
// about as well as it fits noise, and against those fits no other stream
// then gains (step 7's Results). So Align climbs from two starts, and keeps
// the one that ends higher, the first on a tie:
//   - the stream by the tensors that only it moves: C, P, an untied head, the
//     norms, and the biases of Out and Fc₂;
//   - the stream by those, plus for each line of a tensor that the blocks'
//     symmetries move too, a row of a part of Proj (Q, K or V) or of Fc₁, a
//     column of Out or of Fc₂, the bound ‖a's line i‖·‖b's line j‖ on its
//     gain, which no head's turn, head's place or unit's order changes, and
//     which a turn that lines them up would meet (Cauchy and Schwarz).
//
// Each climb stops when the stream's assignment comes back. Neither step can
// lower ⟨a, T(b)⟩, so Trace rises to rounding. The blocks are weighed on every
// core, each on its own, so Align gives the same alignment at any number of
// workers.
//
// Panics unless a and b have one Config, of GPT-2's layout: LayerNorm, GELU
// and a table of positions, no KVHeads and no LoRA (RoPE's scores turn on a
// torus, SwiGLU's units are pairs, and the rest is out of scope, D4); and if
// a climb takes alignSweeps sweeps without reaching a fixed point.
func Align(a, b *gpt.Model) Alignment {
	na, nb := readNet("Align", a), readNet("Align", b)
	if a.Config != b.Config {
		panic(fmt.Sprintf("symmetry: Align: models of shapes %+v and %+v, want one", a.Config, b.Config))
	}
	var best Alignment
	var ends []float64
	for k, start := range na.starts(nb) {
		al := climb(na, nb, start, alignSweeps)
		ends = append(ends, al.end())
		if k == 0 || al.end() > best.end() {
			best = al
		}
	}
	best.Starts = ends
	return best
}

// starts returns the streams that Align climbs from, of b onto n: see Align.
func (n *net) starts(b *net) [][]int {
	g := n.streamGains(b, false)
	first := maxAssign(g, n.c.D)
	n.addBounds(g, b)
	return [][]int{first, maxAssign(g, n.c.D)}
}

// addBounds adds to the d×d gains g, of b onto n, the bounds of Align's
// second start: ‖n's line i‖·‖b's line j‖ summed over every line of
// lineNorms in every block.
func (n *net) addBounds(g []float64, b *net) {
	d := n.c.D
	for k := range n.blocks {
		ys := n.lineNorms(&b.blocks[k])
		for m, x := range n.lineNorms(&n.blocks[k]) {
			for i, xi := range x {
				for j, yj := range ys[m] {
					g[i*d+j] += xi * yj
				}
			}
		}
	}
}

// lineNorms returns, for each tensor of the block b that its own symmetries
// move too, the norm of each of its stream's d lines: the rows of Proj's Q,
// K and V parts, the columns of Out, the rows of Fc₁ and the columns of Fc₂.
func (n *net) lineNorms(b *netBlock) [][]float64 {
	d, w := n.c.D, n.width()
	return [][]float64{
		rowNorms(b.proj, 3*d, 0, d), rowNorms(b.proj, 3*d, d, d), rowNorms(b.proj, 3*d, 2*d, d),
		rowNorms(transpose(b.out, d, d), d, 0, d),
		rowNorms(b.fc1, w, 0, w),
		rowNorms(transpose(b.fc2, w, d), w, 0, w),
	}
}

// rowNorms returns the norm of each row of a, of c columns, over its columns
// lo … lo+n−1.
func rowNorms(a []float64, c, lo, n int) []float64 {
	ns := make([]float64, len(a)/c)
	for i := range ns {
		ns[i] = norm(a[i*c+lo : i*c+lo+n])
	}
	return ns
}

// climb returns the fixed point of Align's coordinate ascent from the stream
// start; see Align. It panics if it takes most sweeps without reaching one.
func climb(a, b *net, start []int, most int) Alignment {
	al := Identity(a.c)
	al.Stream = start
	for {
		al.Trace = append(al.Trace, a.dot(al.apply(b)))
		al.inner(a, b.moved(al.Stream))
		al.Trace = append(al.Trace, a.dot(al.apply(b)))
		al.Sweeps++
		in := al
		in.Stream = perm(a.c.D)
		next := maxAssign(a.streamGains(in.apply(b), true), a.c.D)
		if slices.Equal(next, al.Stream) {
			return al
		}
		if al.Sweeps == most {
			panic(fmt.Sprintf("symmetry: Align: no fixed point in %d sweeps", most))
		}
		al.Stream = next
	}
}

// end returns ⟨a, T(b)⟩ where al's climb ended.
func (al *Alignment) end() float64 { return al.Trace[len(al.Trace)-1] }

// Apply moves m by al, in place, each weight rounded to float32: see
// Alignment. The moves keep m's function. An alignment of permutations alone,
// Identity's among them, moves every weight to the bit, but for a −0 in a
// Proj or an Out, which a turn by I sums to +0.
//
// Panics unless m is of the layout that Align takes and al is an alignment
// of its shape: permutations of d, of each block's heads and of its 4d units,
// and turns of d_h×d_h.
func (al *Alignment) Apply(m *gpt.Model) {
	n := readNet("Apply", m)
	al.check(n.c)
	al.apply(n).write(m)
}

// check panics unless al is an alignment of a model of the shape c.
func (al *Alignment) check(c gpt.Config) {
	dh := c.D / c.Heads
	ok := isPerm(al.Stream, c.D) && len(al.Heads) == c.L && len(al.Units) == c.L &&
		len(al.Values) == c.L && len(al.Scores) == c.L
	for l := 0; ok && l < c.L; l++ {
		ok = isPerm(al.Heads[l], c.Heads) && isPerm(al.Units[l], 4*c.D) &&
			len(al.Values[l]) == c.Heads && len(al.Scores[l]) == c.Heads
		for h := 0; ok && h < c.Heads; h++ {
			ok = len(al.Values[l][h]) == dh*dh && len(al.Scores[l][h]) == dh*dh
		}
	}
	if !ok {
		panic(fmt.Sprintf("symmetry: Apply: not an alignment of a model of d = %d, %d heads of %d and %d blocks of %d units", c.D, c.Heads, dh, c.L, 4*c.D))
	}
}

// inner sets al's heads, turns and units to the best for a and the model b,
// whose stream is already a's (derivation 11): each block on its own, on
// every core.
func (al *Alignment) inner(a, b *net) {
	l, h, w := a.layout(), a.c.Heads, a.width()
	tensor.ParallelFor(len(a.blocks), func(k int) {
		ab, bb := &a.blocks[k], &b.blocks[k]
		gains, turns := headGains(ab, bb, h, l)
		al.Heads[k] = maxAssign(gains, h)
		for i, j := range al.Heads[k] {
			al.Values[k][i], al.Scores[k][i] = turns[i*h+j][0], turns[i*h+j][1]
		}
		al.Units[k] = maxAssign(unitGains(ab, bb, l.d, w), w)
	})
}

// headGains returns the h×h gains of a block a's heads against a block b's,
// entry (i, j) a's head i against b's head j: ‖M_V‖_* + ‖M_S‖_*, the most
// that turns of b's head j raise its inner product with a's head i
// (derivation 11). turns holds the turns that reach it, the polar factors of
// M_V and of M_S.
func headGains(a, b *netBlock, h int, l layout) (gains []float64, turns [][2][]float64) {
	gains, turns = make([]float64, h*h), make([][2][]float64, h*h)
	for i := range h {
		for j := range h {
			mv, ms := make([]float64, l.dh*l.dh), make([]float64, l.dh*l.dh)
			addColGains(mv, columns(b.proj, b.projB, l, 2*l.d+j*l.dh), columns(a.proj, a.projB, l, 2*l.d+i*l.dh), l.d+1, l.dh)
			addRowGains(mv, b.out[j*l.dh*l.d:(j+1)*l.dh*l.d], a.out[i*l.dh*l.d:(i+1)*l.dh*l.d], l.dh, l.d)
			for _, col := range []int{0, l.d} { // queries, then keys
				addColGains(ms, columns(b.proj, b.projB, l, col+j*l.dh), columns(a.proj, a.projB, l, col+i*l.dh), l.d+1, l.dh)
			}
			qv, nv := polar(mv, l.dh)
			qs, ns := polar(ms, l.dh)
			gains[i*h+j], turns[i*h+j] = nv+ns, [2][]float64{qv, qs}
		}
	}
	return gains, turns
}

// unitGains returns the w×w gains of a block a's MLP units against a block
// b's, of a stream of d: entry (i, j) is ⟨a's unit i, b's unit j⟩, over its
// column of Fc₁, its bias and its row of Fc₂.
func unitGains(a, b *netBlock, d, w int) []float64 {
	g := make([]float64, w*w)
	addColGains(g, a.fc1, b.fc1, d, w)
	addColGains(g, a.fc1B, b.fc1B, 1, w)
	addRowGains(g, a.fc2, b.fc2, w, d)
	return g
}

// polar returns the orthogonal polar factor of the k×k matrix m, U·Vᵀ for
// m = U·diag(s)·Vᵀ, the Q ∈ O(k) of greatest ⟨m, Q⟩, and that greatest
// value, m's nuclear norm Σ s.
func polar(m []float64, k int) (q []float64, nuclear float64) {
	uu, s, v := SVD(m, k, k)
	for _, x := range s {
		nuclear += x
	}
	return mul(uu, transpose(v, k, k), k, k, k), nuclear
}

// apply returns the model n moved by al (Alignment), in float64.
func (al *Alignment) apply(n *net) *net {
	l, w, s := n.layout(), n.width(), al.Stream
	o := &net{c: n.c, blocks: make([]netBlock, len(n.blocks))}
	stream := func(x []float64) []float64 { return permCols(x, len(x)/l.d, l.d, s) }
	o.tok, o.pos, o.head = stream(n.tok), stream(n.pos), stream(n.head)
	o.lnf = [2][]float64{stream(n.lnf[0]), stream(n.lnf[1])}
	for k, b := range n.blocks {
		ob, units := &o.blocks[k], al.Units[k]
		ob.ln1 = [2][]float64{stream(b.ln1[0]), stream(b.ln1[1])}
		ob.ln2 = [2][]float64{stream(b.ln2[0]), stream(b.ln2[1])}
		ob.proj = al.headCols(permRows(b.proj, l.cols, s), l.d, k, l)
		ob.projB = al.headCols(b.projB, 1, k, l)
		ob.out = stream(al.headRows(b.out, k, l))
		ob.outB = stream(b.outB)
		ob.fc1 = permCols(permRows(b.fc1, w, s), l.d, w, units)
		ob.fc1B = permCols(b.fc1B, 1, w, units)
		ob.fc2 = stream(permRows(b.fc2, l.d, units))
		ob.fc2B = stream(b.fc2B)
	}
	return o
}

// headCols returns the r×3d matrix a, a Proj's W or B, with block k's heads
// moved by al: the d_h columns of head h in each of Q, K and V are those of
// head Heads[k][h], times Scores[k][h] in Q and K and Values[k][h] in V.
func (al *Alignment) headCols(a []float64, r, k int, l layout) []float64 {
	o := make([]float64, len(a))
	for part := range 3 {
		for h, from := range al.Heads[k] {
			turn := al.Scores[k][h]
			if part == 2 {
				turn = al.Values[k][h]
			}
			for i := range r {
				src := a[i*l.cols+part*l.d+from*l.dh:][:l.dh]
				dst := o[i*l.cols+part*l.d+h*l.dh:][:l.dh]
				for e, x := range src {
					for j := range l.dh {
						dst[j] += x * turn[e*l.dh+j]
					}
				}
			}
		}
	}
	return o
}

// headRows returns an Out's W (d×d) with block k's heads moved by al: the
// d_h rows of head h are Values[k][h]ᵀ times those of head Heads[k][h].
func (al *Alignment) headRows(a []float64, k int, l layout) []float64 {
	o := make([]float64, len(a))
	for h, from := range al.Heads[k] {
		turn := al.Values[k][h]
		for e := range l.dh {
			src := a[(from*l.dh+e)*l.d:][:l.d]
			for j := range l.dh {
				dst, t := o[(h*l.dh+j)*l.d:][:l.d], turn[e*l.dh+j]
				for c, x := range src {
					dst[c] += t * x
				}
			}
		}
	}
	return o
}

// permRows returns the matrix of c columns whose row i is a's row p[i].
func permRows(a []float64, c int, p []int) []float64 {
	o := make([]float64, 0, len(a))
	for _, i := range p {
		o = append(o, a[i*c:(i+1)*c]...)
	}
	return o
}

// permCols returns the r×c matrix whose column j is a's column p[j].
func permCols(a []float64, r, c int, p []int) []float64 {
	o := make([]float64, len(a))
	for i := range r {
		for j, from := range p {
			o[i*c+j] = a[i*c+from]
		}
	}
	return o
}

// addColGains adds aᵀ·b to the c×c matrix g, for a and b r×c: g_ij gains
// ⟨a's column i, b's column j⟩, each a sum over the rows in order, on every
// core, so the same bits at any number of workers.
func addColGains(g, a, b []float64, r, c int) {
	tensor.ForBlocks(c, 8, r*c*c, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			gi := g[i*c : (i+1)*c]
			for e := range r {
				x, row := a[e*c+i], b[e*c:(e+1)*c]
				for j, y := range row {
					gi[j] += x * y
				}
			}
		}
	})
}

// addRowGains adds a·bᵀ to the r×r matrix g, for a and b r×c: g_ij gains
// ⟨a's row i, b's row j⟩, on every core as addColGains.
func addRowGains(g, a, b []float64, r, c int) {
	tensor.ForBlocks(r, 8, r*r*c, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			for j := range r {
				g[i*r+j] += dot(a[i*c:(i+1)*c], b[j*c:(j+1)*c])
			}
		}
	})
}

// net is a GPT's weights as Align reads them, in float64, each tensor
// row-major in its Param's shape: C (V×d), P (T×d), an untied head (V×d, nil
// when tied), LN_f's gain and bias, and the blocks.
type net struct {
	c              gpt.Config
	tok, pos, head []float64
	lnf            [2][]float64
	blocks         []netBlock
}

// netBlock is a block's weights: its norms' gains and biases, and its four
// Linears' W and B.
type netBlock struct {
	ln1, ln2                                     [2][]float64
	proj, projB, out, outB, fc1, fc1B, fc2, fc2B []float64
}

// checkLayout panics, naming what, unless c is of the layout that Align
// takes.
func checkLayout(what string, c gpt.Config) {
	if c.Norm != "" || c.Act != "" || c.Pos != "" || c.KVHeads != 0 || c.LoRA != 0 {
		panic(fmt.Sprintf("symmetry: %s: a model with Norm %q, Act %q, Pos %q, KVHeads %d and LoRA %d, want GPT-2's layout: LayerNorm, GELU, a table of positions, no KVHeads and no LoRA", what, c.Norm, c.Act, c.Pos, c.KVHeads, c.LoRA))
	}
}

// readNet returns m's weights in float64; what names the caller for a
// panic, which readNet raises unless m is of the layout that Align takes.
func readNet(what string, m *gpt.Model) *net {
	checkLayout(what, m.Config)
	n := &net{c: m.Config, blocks: make([]netBlock, len(m.Blocks))}
	ps, xs := n.bind(m)
	for i, p := range ps {
		*xs[i] = float64s(p.W.Data)
	}
	return n
}

// write rounds n into m's weights, the inverse of readNet.
func (n *net) write(m *gpt.Model) {
	ps, xs := n.bind(m)
	for i, p := range ps {
		for j, x := range *xs[i] {
			p.W.Data[j] = float32(x)
		}
	}
}

// bind returns each parameter of m beside the slice of n that holds its
// weights. m has n's shape.
func (n *net) bind(m *gpt.Model) ([]*nn.Param, []*[]float64) {
	ps := []*nn.Param{m.Tok.Table, m.Pos.Table}
	xs := []*[]float64{&n.tok, &n.pos}
	if m.Config.Untied {
		ps, xs = append(ps, m.Head), append(xs, &n.head)
	}
	norm := func(x nn.Norm, into *[2][]float64) {
		ln := x.(*nn.LayerNorm)
		ps, xs = append(ps, ln.Gain, ln.Bias), append(xs, &into[0], &into[1])
	}
	lin := func(x *nn.Linear, w, b *[]float64) {
		ps, xs = append(ps, x.W, x.B), append(xs, w, b)
	}
	for k, b := range m.Blocks {
		nb := &n.blocks[k]
		norm(b.LN1, &nb.ln1)
		norm(b.LN2, &nb.ln2)
		lin(b.Attn.Proj, &nb.proj, &nb.projB)
		lin(b.Attn.Out, &nb.out, &nb.outB)
		lin(b.Fc1, &nb.fc1, &nb.fc1B)
		lin(b.Fc2, &nb.fc2, &nb.fc2B)
	}
	norm(m.Norm, &n.lnf)
	return ps, xs
}

// tensors returns every tensor of n, in one order for every net of its
// shape: C, P, the head (nil when tied), LN_f's gain and bias, and then each
// block's.
func (n *net) tensors() [][]float64 {
	xs := [][]float64{n.tok, n.pos, n.head, n.lnf[0], n.lnf[1]}
	for _, b := range n.blocks {
		xs = append(xs, b.ln1[0], b.ln1[1], b.ln2[0], b.ln2[1], b.proj, b.projB, b.out, b.outB, b.fc1, b.fc1B, b.fc2, b.fc2B)
	}
	return xs
}

// dot returns ⟨n, o⟩ over every weight of two nets of one shape.
func (n *net) dot(o *net) float64 {
	var s float64
	ys := o.tensors()
	for i, x := range n.tensors() {
		s += dot(x, ys[i])
	}
	return s
}

// layout returns where n's heads lie in each Proj (heads.go's layout).
func (n *net) layout() layout {
	return layout{d: n.c.D, dh: n.c.D / n.c.Heads, cols: 3 * n.c.D}
}

// width returns the units of n's MLP, 4d.
func (n *net) width() int { return 4 * n.c.D }

// moved returns n with its stream permuted by p alone.
func (n *net) moved(p []int) *net {
	al := Identity(n.c)
	al.Stream = p
	return al.apply(n)
}

// streamGains returns the d×d gains of the stream's assignment of b onto n:
// entry (i, j) sums ⟨n's coordinate i, b's coordinate j⟩ over the tensors
// that only the stream moves, C, P, an untied head, the norms and the biases
// of Out and Fc₂, and with all also over the rows of each Proj and Fc₁ and
// the columns of each Out and Fc₂, whose other axes b has already aligned.
func (n *net) streamGains(b *net, all bool) []float64 {
	d := n.c.D
	g := make([]float64, d*d)
	cols := func(x, y []float64) { addColGains(g, x, y, len(x)/d, d) }
	cols(n.tok, b.tok)
	cols(n.pos, b.pos)
	cols(n.head, b.head)
	cols(n.lnf[0], b.lnf[0])
	cols(n.lnf[1], b.lnf[1])
	for k, x := range n.blocks {
		y := b.blocks[k]
		for i := range 2 {
			cols(x.ln1[i], y.ln1[i])
			cols(x.ln2[i], y.ln2[i])
		}
		cols(x.outB, y.outB)
		cols(x.fc2B, y.fc2B)
		if all {
			addRowGains(g, x.proj, y.proj, d, 3*d)
			addRowGains(g, x.fc1, y.fc1, d, n.width())
			cols(x.out, y.out)
			cols(x.fc2, y.fc2)
		}
	}
	return g
}
