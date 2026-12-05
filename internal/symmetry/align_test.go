package symmetry

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// The known answers of step 7 of tasks/12c-symmetry.md, at the tolerances
// that its Results fixed before the tests ran: the assignment against brute
// force, and the alignment of a small GPT against a symmetry planted in it.

// assignCost returns Σ_i c[i·n + p[i]], summed by row.
func assignCost(c []float64, n int, p []int) float64 {
	var s float64
	for i, j := range p {
		s += c[i*n+j]
	}
	return s
}

// bruteForce returns the least assignCost over every permutation of n, by
// Heap's algorithm.
func bruteForce(c []float64, n int) float64 {
	p, best := perm(n), math.Inf(1)
	var heap func(k int)
	heap = func(k int) {
		if k == 1 {
			best = min(best, assignCost(c, n, p))
			return
		}
		for i := range k {
			heap(k - 1)
			if k%2 == 0 {
				p[i], p[k-1] = p[k-1], p[i]
			} else {
				p[0], p[k-1] = p[k-1], p[0]
			}
		}
	}
	heap(n)
	return best
}

// TestHungarian: at n = 1 … 8 the assignment's cost is brute force's least,
// exactly for integer costs, with ties ({0, 1, 2}) and without ([0, 1000)),
// and within n²·u·max|c| for Gaussian ones; and it is a permutation, the same
// for the same c.
func TestHungarian(t *testing.T) {
	rng := tensor.NewRNG(1)
	kinds := []struct {
		name  string
		draw  func() float64
		exact bool
	}{
		{"ties", func() float64 { return float64(rng.IntN(3)) }, true},
		{"integers", func() float64 { return float64(rng.IntN(1000)) }, true},
		{"Gaussian", rng.Normal, false},
	}
	for n := 1; n <= 8; n++ {
		for _, k := range kinds {
			for range 20 {
				c := make([]float64, n*n)
				var top float64
				for i := range c {
					c[i] = k.draw()
					top = max(top, math.Abs(c[i]))
				}
				p := Hungarian(c, n)
				if !isPerm(p, n) {
					t.Fatalf("n = %d, %s: %v is not a permutation", n, k.name, p)
				}
				if q := Hungarian(c, n); !slices.Equal(p, q) {
					t.Errorf("n = %d, %s: %v and then %v for one c", n, k.name, p, q)
				}
				got, want := assignCost(c, n, p), bruteForce(c, n)
				tol := float64(n*n) * u * top
				if k.exact {
					tol = 0
				}
				if !(got-want <= tol) {
					t.Errorf("n = %d, %s: cost %v, brute force's %v, want within %.3g", n, k.name, got, want, tol)
				}
			}
		}
	}
}

// TestHungarianPlanted: at n = 512, the size of S's MLP, a permutation whose
// costs lie 1 below every other entry's least is found.
func TestHungarianPlanted(t *testing.T) {
	rng := tensor.NewRNG(2)
	const n = 512
	want := shuffled(rng, n)
	c := make([]float64, n*n)
	for i := range c {
		c[i] = rng.Float64()
	}
	for i, j := range want {
		c[i*n+j] = -1
	}
	if got := Hungarian(c, n); !slices.Equal(got, want) {
		t.Errorf("the planted permutation not found")
	}
}

// TestHungarianPanics: every refusal with its message.
func TestHungarianPanics(t *testing.T) {
	for _, c := range []struct {
		name string
		c    []float64
		n    int
		msg  string
	}{
		{"n = 0", nil, 0, "symmetry: Hungarian: 0 numbers at n = 0"},
		{"short", []float64{1, 2, 3}, 2, "symmetry: Hungarian: 3 numbers at n = 2"},
		{"NaN", []float64{1, math.NaN(), 3, 4}, 2, "symmetry: Hungarian: c[1] = NaN"},
		{"+Inf", []float64{1, 2, math.Inf(1), 4}, 2, "symmetry: Hungarian: c[2] = +Inf"},
	} {
		testutil.MustPanicWith(t, c.name, c.msg, func() { Hungarian(c.c, c.n) })
	}
}

// shuffled returns a permutation of n drawn from rng (Fisher and Yates).
func shuffled(rng *tensor.RNG, n int) []int {
	p := perm(n)
	for i := n - 1; i > 0; i-- {
		j := rng.IntN(i + 1)
		p[i], p[j] = p[j], p[i]
	}
	return p
}

// inverse returns the inverse of the permutation p.
func inverse(p []int) []int {
	q := make([]int, len(p))
	for i, j := range p {
		q[j] = i
	}
	return q
}

// inverts reports whether al's permutations are the inverses of s's: the
// stream's, and each block's heads' and units'.
func inverts(al, s Alignment) bool {
	ok := slices.Equal(al.Stream, inverse(s.Stream))
	for l := range s.Heads {
		ok = ok && slices.Equal(al.Heads[l], inverse(s.Heads[l])) && slices.Equal(al.Units[l], inverse(s.Units[l]))
	}
	return ok
}

// checkUndone logs ‖a − b‖ for a model a and its image b under a symmetry
// aligned back, T(S(a)), and fails t unless it is at most 10·u₃₂·‖a‖.
func checkUndone(t *testing.T, what string, a, b *net) {
	t.Helper()
	dist, size := netDistance(a, b)
	t.Logf("%s: ‖a − T(S(a))‖ = %.3g·u₃₂·‖a‖", what, dist/(u32*size))
	if !(dist <= 10*u32*size) {
		t.Errorf("%s: ‖a − T(S(a))‖ = %.3g, want ≤ 10·u₃₂·‖a‖ = %.3g", what, dist, 10*u32*size)
	}
}

// randomAlignment returns a symmetry of a model of the shape c drawn from
// rng: every permutation uniform, every turn from Haar measure.
func randomAlignment(rng *tensor.RNG, c gpt.Config) Alignment {
	al := Identity(c)
	al.Stream = shuffled(rng, c.D)
	for l := range c.L {
		al.Heads[l], al.Units[l] = shuffled(rng, c.Heads), shuffled(rng, 4*c.D)
		for h := range c.Heads {
			al.Values[l][h], al.Scores[l][h] = Haar(rng, c.D/c.Heads), Haar(rng, c.D/c.Heads)
		}
	}
	return al
}

// alignModel returns newModel(c, seed) with every other bias drawn from
// N(0, 0.3²) and every norm's gain from 1 + N(0, 0.3²) and bias from
// N(0, 0.3²), so that no part of an alignment acts on numbers all alike.
func alignModel(c gpt.Config, seed uint64) *gpt.Model {
	m := newModel(c, seed)
	rng := tensor.NewRNG(seed + 100)
	norm := func(n nn.Norm) {
		ln := n.(*nn.LayerNorm)
		fill(ln.Gain.W.Data, rng, 0.3)
		for i := range ln.Gain.W.Data {
			ln.Gain.W.Data[i]++
		}
		fill(ln.Bias.W.Data, rng, 0.3)
	}
	for _, b := range m.Blocks {
		norm(b.LN1)
		norm(b.LN2)
		for _, l := range []*nn.Linear{b.Attn.Out, b.Fc1, b.Fc2} {
			fill(l.B.W.Data, rng, 0.3)
		}
	}
	norm(m.Norm)
	return m
}

// netDistance returns ‖a − b‖ over every weight of two nets of one shape,
// and ‖a‖.
func netDistance(a, b *net) (dist, size float64) {
	ys := b.tensors()
	for i, x := range a.tensors() {
		for j := range x {
			e := x[j] - ys[i][j]
			dist, size = dist+e*e, size+x[j]*x[j]
		}
	}
	return math.Sqrt(dist), math.Sqrt(size)
}

// alignConfigs are the tests' two layouts that Align takes: tied and untied.
var alignConfigs = []gpt.Config{config(false, "", 0), config(true, "", 0)}

// TestAlignPlanted (step 7's known answer): a small GPT moved by a random
// symmetry S keeps its logits within testutil.Floor's 10·Δ, and Align of
// the model onto its image finds S's inverse permutations in one sweep, with
// ⟨a, T(b)⟩ never falling, and T(S(a)) lies within 10·u₃₂·‖a‖ of a.
func TestAlignPlanted(t *testing.T) {
	for _, c := range alignConfigs {
		a, b := alignModel(c, 1), alignModel(c, 1)
		ids := randomIDs(2*c.T, c.V, 2)
		ws := weightsOf(a)
		before, delta := testutil.Floor(ws, testutil.Nudged(ws, 3), func() []float32 { return a.Forward(ids, c.T).Data })
		s := randomAlignment(tensor.NewRNG(4), c)
		s.Apply(b)
		if d := testutil.MaxDiff(before, b.Forward(ids, c.T).Data); !(d <= testutil.FloorFactor*delta) {
			t.Errorf("untied %v: the logits moved %.3g under the symmetry, want ≤ 10·Δ = %.3g", c.Untied, d, testutil.FloorFactor*delta)
		}
		al := Align(a, b)
		if !inverts(al, s) {
			t.Errorf("untied %v: the permutations are not the inverses of the symmetry's", c.Untied)
		}
		if al.Sweeps != 1 {
			t.Errorf("untied %v: %d sweeps, want 1", c.Untied, al.Sweeps)
		}
		checkTrace(t, al)
		al.Apply(b)
		checkUndone(t, fmt.Sprintf("untied %v", c.Untied), readNet("test", a), readNet("test", b))
	}
}

// checkTrace fails t unless al's trace never falls by more than its
// rounding, 10⁻¹²·|⟨a, T(b)⟩|, and has two values a sweep.
func checkTrace(t *testing.T, al Alignment) {
	t.Helper()
	if len(al.Trace) != 2*al.Sweeps {
		t.Errorf("a trace of %d values in %d sweeps, want %d", len(al.Trace), al.Sweeps, 2*al.Sweeps)
	}
	for k := 1; k < len(al.Trace); k++ {
		if !(al.Trace[k] >= al.Trace[k-1]-1e-12*math.Abs(al.Trace[k-1])) {
			t.Errorf("⟨a, T(b)⟩ fell from %v to %v at assignment %d", al.Trace[k-1], al.Trace[k], k)
		}
	}
}

// TestAlignFixedPoint: two small GPTs of other seeds. ⟨a, T(b)⟩ never
// falls, ends above ⟨a, b⟩, and Align of a onto T(b) is Identity's
// permutations in one sweep, with every turn within 10⁻³ of I in Frobenius'
// norm: T(b) rounded to float32 is a fixed point.
func TestAlignFixedPoint(t *testing.T) {
	for _, c := range alignConfigs {
		a, b := alignModel(c, 1), alignModel(c, 2)
		al := Align(a, b)
		checkTrace(t, al)
		start := readNet("test", a).dot(readNet("test", b))
		t.Logf("untied %v: %d sweeps, ⟨a, b⟩ = %.4g, ⟨a, T(b)⟩ = %.4g", c.Untied, al.Sweeps, start, al.Trace[len(al.Trace)-1])
		if !(al.Trace[len(al.Trace)-1] > start) {
			t.Errorf("untied %v: ⟨a, T(b)⟩ = %v, want above ⟨a, b⟩ = %v", c.Untied, al.Trace[len(al.Trace)-1], start)
		}
		al.Apply(b)
		again := Align(a, b)
		id := Identity(c)
		if !slices.Equal(again.Stream, id.Stream) || again.Sweeps != 1 {
			t.Errorf("untied %v: again the stream %v in %d sweeps, want the identity in 1", c.Untied, again.Stream, again.Sweeps)
		}
		var worst float64
		for l := range c.L {
			if !slices.Equal(again.Heads[l], id.Heads[l]) || !slices.Equal(again.Units[l], id.Units[l]) {
				t.Errorf("untied %v: again block %d's heads %v and units %v, want the identity", c.Untied, l, again.Heads[l], again.Units[l])
			}
			for h := range c.Heads {
				worst = max(worst, norm(minus(again.Values[l][h], id.Values[l][h])), norm(minus(again.Scores[l][h], id.Scores[l][h])))
			}
		}
		t.Logf("untied %v: again, the turns within %.3g of I", c.Untied, worst)
		if !(worst <= 1e-3) {
			t.Errorf("untied %v: again a turn %.3g from I, want ≤ 10⁻³", c.Untied, worst)
		}
	}
}

// TestAlignStart: a symmetry planted in a small GPT whose C and P are 0,
// its norms γ = 1 and β = 0, and Out's and Fc₂'s biases 0, so that the
// tensors that only the stream moves say nothing of it. The first start then
// climbs to a fixed point that is not the symmetry, and the second, by the
// bounds of the blocks' lines, ends higher and finds it: S's inverse
// permutations, and T(S(a)) within 10·u₃₂·‖a‖ of a.
func TestAlignStart(t *testing.T) {
	for _, c := range alignConfigs {
		a := newModel(c, 1)
		clear(a.Tok.Table.W.Data)
		clear(a.Pos.Table.W.Data)
		if c.Untied {
			clear(a.Head.W.Data)
		}
		b := clone(a)
		s := randomAlignment(tensor.NewRNG(4), c)
		s.Apply(b)
		al := Align(a, b)
		checkTrace(t, al)
		t.Logf("untied %v: ⟨a, T(b)⟩ at the ends of the two starts %.6g and %.6g", c.Untied, al.Starts[0], al.Starts[1])
		if len(al.Starts) != 2 || !(al.Starts[1] > al.Starts[0]) {
			t.Errorf("untied %v: the starts end at %v, want two, the second higher", c.Untied, al.Starts)
		}
		if !inverts(al, s) {
			t.Errorf("untied %v: the permutations are not the inverses of the symmetry's", c.Untied)
		}
		al.Apply(b)
		checkUndone(t, fmt.Sprintf("untied %v", c.Untied), readNet("test", a), readNet("test", b))
	}
}

// TestAlignClimb: climb from the planted stream with pairs of its coordinates
// swapped still ends at the symmetry, but only after a sweep has moved the
// stream back: more than one sweep, the trace rising. Allowed one sweep, it
// panics.
func TestAlignClimb(t *testing.T) {
	const swaps = 4
	for _, c := range alignConfigs {
		a, b := alignModel(c, 1), alignModel(c, 1)
		s := randomAlignment(tensor.NewRNG(4), c)
		s.Apply(b)
		start := inverse(s.Stream)
		for k := 0; k < 2*swaps; k += 2 {
			start[k], start[k+1] = start[k+1], start[k]
		}
		na, nb := readNet("test", a), readNet("test", b)
		testutil.MustPanicWith(t, "one sweep", "symmetry: Align: no fixed point in 1 sweeps", func() { climb(na, nb, start, 1) })
		al := climb(na, nb, start, alignSweeps)
		checkTrace(t, al)
		t.Logf("untied %v: %d sweeps, ⟨a, T(b)⟩ from %.6g to %.6g", c.Untied, al.Sweeps, al.Trace[0], al.end())
		if !(al.Sweeps >= 2) {
			t.Errorf("untied %v: %d sweeps, want at least 2", c.Untied, al.Sweeps)
		}
		if !inverts(al, s) {
			t.Errorf("untied %v: the permutations are not the inverses of the symmetry's", c.Untied)
		}
	}
}

// gainTol is the tolerance of a gain against its terms summed by definition:
// 10⁻¹² of the sum of their sizes, for sums of under 10³ terms in float64.
const gainTol = 1e-12

// TestAlignHeadGains: each pair of heads' gain is what its turns reach, from
// the weights by their definition, ⟨X, X′Q⟩ + ⟨Y, QᵀY′⟩ for the values and
// ⟨X, X′R⟩ for the queries and the keys, within gainTol; and no turn of
// either by ε = 10⁻³ in a plane reaches higher, so they are the best.
func TestAlignHeadGains(t *testing.T) {
	c := alignConfigs[0]
	a, b := readNet("test", alignModel(c, 1)), readNet("test", alignModel(c, 2))
	l, h := a.layout(), c.Heads
	reach := func(x, y []float64, rows int, q []float64) float64 { return dot(x, mul(y, q, rows, l.dh, l.dh)) }
	col := func(n *netBlock, part, head int) []float64 { return columns(n.proj, n.projB, l, part*l.d+head*l.dh) }
	out := func(n *netBlock, head int) []float64 {
		return transpose(n.out[head*l.dh*l.d:(head+1)*l.dh*l.d], l.dh, l.d)
	}
	for k := range c.L {
		ab, bb := &a.blocks[k], &b.blocks[k]
		gains, turns := headGains(ab, bb, h, l)
		for i := range h {
			for j := range h {
				values := func(q []float64) float64 {
					return reach(col(ab, 2, i), col(bb, 2, j), l.d+1, q) + reach(out(ab, i), out(bb, j), l.d, q)
				}
				scores := func(r []float64) float64 {
					return reach(col(ab, 0, i), col(bb, 0, j), l.d+1, r) + reach(col(ab, 1, i), col(bb, 1, j), l.d+1, r)
				}
				g, qv, qs := gains[i*h+j], turns[i*h+j][0], turns[i*h+j][1]
				if got := values(qv) + scores(qs); !(math.Abs(got-g) <= gainTol*math.Abs(g)) {
					t.Errorf("block %d, heads %d and %d: the turns reach %v, the gain is %v", k, i, j, got, g)
				}
				for _, p := range [][2]int{{0, 1}, {l.dh - 2, l.dh - 1}} {
					for _, eps := range []float64{-1e-3, 1e-3} {
						gv, gs := values(mul(qv, givens(l.dh, p, eps), l.dh, l.dh, l.dh)), scores(mul(qs, givens(l.dh, p, eps), l.dh, l.dh, l.dh))
						if !(gv <= values(qv)+gainTol*math.Abs(g)) || !(gs <= scores(qs)+gainTol*math.Abs(g)) {
							t.Errorf("block %d, heads %d and %d: a turn by %v in the plane %v reaches %v and %v, above %v and %v", k, i, j, eps, p, gv, gs, values(qv), scores(qs))
						}
					}
				}
			}
		}
	}
}

// givens returns the k×k turn by θ in the plane of coordinates p[0] and p[1].
func givens(k int, p [2]int, theta float64) []float64 {
	g := identity(k)
	cos, sin := math.Cos(theta), math.Sin(theta)
	g[p[0]*k+p[0]], g[p[0]*k+p[1]], g[p[1]*k+p[0]], g[p[1]*k+p[1]] = cos, -sin, sin, cos
	return g
}

// TestAlignUnitGains: unitGains is Σ_r Fc₁[r, i]·Fc₁′[r, j] + b₁[i]·b₁′[j] +
// Σ_c Fc₂[i, c]·Fc₂′[j, c], from the models' float32 weights by plain loops,
// within gainTol.
func TestAlignUnitGains(t *testing.T) {
	c := alignConfigs[0]
	ma, mb := alignModel(c, 1), alignModel(c, 2)
	a, b := readNet("test", ma), readNet("test", mb)
	d, w := c.D, 4*c.D
	for k := range c.L {
		got := unitGains(&a.blocks[k], &b.blocks[k], d, w)
		x, y := ma.Blocks[k], mb.Blocks[k]
		for i := range w {
			for j := range w {
				var want, size float64
				add := func(p, q float32) { want, size = want+float64(p)*float64(q), size+math.Abs(float64(p)*float64(q)) }
				for r := range d {
					add(x.Fc1.W.W.Data[r*w+i], y.Fc1.W.W.Data[r*w+j])
					add(x.Fc2.W.W.Data[i*d+r], y.Fc2.W.W.Data[j*d+r])
				}
				add(x.Fc1.B.W.Data[i], y.Fc1.B.W.Data[j])
				if e := got[i*w+j]; !(math.Abs(e-want) <= gainTol*size) {
					t.Fatalf("block %d, units %d and %d: %v, by definition %v", k, i, j, e, want)
				}
			}
		}
	}
}

// TestAlignBounds: addBounds adds, for each stream coordinate i of a and j of
// b, Σ ‖a's line i‖·‖b's line j‖ over every block's rows of Proj's Q, K and V
// and of Fc₁ and its columns of Out and of Fc₂, from the models' float32
// weights by plain loops, within gainTol.
func TestAlignBounds(t *testing.T) {
	c := alignConfigs[0]
	ma, mb := alignModel(c, 1), alignModel(c, 2)
	d, w := c.D, 4*c.D
	lines := func(m *gpt.Model, i int) []float64 {
		var ns []float64
		line := func(data []float32, at func(e int) int, n int) {
			var s float64
			for e := range n {
				s += float64(data[at(e)]) * float64(data[at(e)])
			}
			ns = append(ns, math.Sqrt(s))
		}
		for _, bl := range m.Blocks {
			for part := range 3 {
				line(bl.Attn.Proj.W.W.Data, func(e int) int { return i*3*d + part*d + e }, d)
			}
			line(bl.Attn.Out.W.W.Data, func(e int) int { return e*d + i }, d)
			line(bl.Fc1.W.W.Data, func(e int) int { return i*w + e }, w)
			line(bl.Fc2.W.W.Data, func(e int) int { return e*d + i }, w)
		}
		return ns
	}
	got := make([]float64, d*d)
	readNet("test", ma).addBounds(got, readNet("test", mb))
	var la, lb [][]float64
	for i := range d {
		la, lb = append(la, lines(ma, i)), append(lb, lines(mb, i))
	}
	for i := range d {
		for j := range d {
			var want float64
			for m, x := range la[i] {
				want += x * lb[j][m]
			}
			if !(math.Abs(got[i*d+j]-want) <= gainTol*want) {
				t.Fatalf("coordinates %d and %d: %v, by definition %v", i, j, got[i*d+j], want)
			}
		}
	}
}

// TestAlignStreamGains: streamGains with all is ⟨a, b's stream moved by s⟩
// as a function of s, to a constant: for two random s and s′, Σ_i g[i, s(i)]
// − Σ_i g[i, s′(i)] is a.dot(b.moved(s)) − a.dot(b.moved(s′)), within
// gainTol of ‖a‖·‖b‖. Without all, it is the same of the nets with Proj, Out,
// Fc₁ and Fc₂ at 0, exactly.
func TestAlignStreamGains(t *testing.T) {
	rng := tensor.NewRNG(5)
	for _, c := range alignConfigs {
		a, b := readNet("test", alignModel(c, 1)), readNet("test", alignModel(c, 2))
		g := a.streamGains(b, true)
		s, s2 := shuffled(rng, c.D), shuffled(rng, c.D)
		var got float64
		for i := range c.D {
			got += g[i*c.D+s[i]] - g[i*c.D+s2[i]]
		}
		want := a.dot(b.moved(s)) - a.dot(b.moved(s2))
		if tol := gainTol * math.Sqrt(a.dot(a)*b.dot(b)); !(math.Abs(got-want) <= tol) {
			t.Errorf("untied %v: the gains differ by %v between two streams, ⟨a, T(b)⟩ by %v, want within %.3g", c.Untied, got, want, tol)
		}
		zero := func(n *net) *net {
			z := *n
			z.blocks = slices.Clone(n.blocks)
			for k := range z.blocks {
				x := &z.blocks[k]
				x.proj, x.out, x.fc1, x.fc2 = make([]float64, len(x.proj)), make([]float64, len(x.out)), make([]float64, len(x.fc1)), make([]float64, len(x.fc2))
			}
			return &z
		}
		if got, want := a.streamGains(b, false), zero(a).streamGains(zero(b), true); !slices.Equal(got, want) {
			t.Errorf("untied %v: the gains without all are not those of the nets without the blocks' matrices", c.Untied)
		}
	}
}

// TestAlignDot: dot is the sum of the products of the two models' weights,
// every parameter's, by plain loops in float64, within gainTol of the sum
// of their sizes.
func TestAlignDot(t *testing.T) {
	for _, c := range alignConfigs {
		ma, mb := alignModel(c, 1), alignModel(c, 2)
		var want, size float64
		pb := mb.Params()
		for i, p := range ma.Params() {
			for j, x := range p.W.Data {
				xy := float64(x) * float64(pb[i].W.Data[j])
				want, size = want+xy, size+math.Abs(xy)
			}
		}
		if got := readNet("test", ma).dot(readNet("test", mb)); !(math.Abs(got-want) <= gainTol*size) {
			t.Errorf("untied %v: dot %v, by definition %v", c.Untied, got, want)
		}
	}
}

// TestAlignIdentity: Identity moves nothing, to the bit.
func TestAlignIdentity(t *testing.T) {
	for _, c := range alignConfigs {
		m := alignModel(c, 1)
		var before [][]float32
		for _, w := range weightsOf(m) {
			before = append(before, slices.Clone(*w))
		}
		id := Identity(c)
		id.Apply(m)
		for i, w := range weightsOf(m) {
			if !testutil.SameBits(before[i], *w) {
				t.Errorf("untied %v: parameter %d moved under Identity", c.Untied, i)
			}
		}
	}
}

// TestAlignWorkers: Align gives the same alignment at any number of
// workers.
func TestAlignWorkers(t *testing.T) {
	c := config(true, "", 0)
	testutil.SameAtWorkers(t, func() []float64 {
		al := Align(alignModel(c, 1), alignModel(c, 2))
		out := slices.Concat([]float64{float64(al.Sweeps)}, al.Trace, al.Starts)
		for _, p := range append(slices.Concat(al.Heads...), slices.Concat(al.Units...)...) {
			out = append(out, float64(p))
		}
		for _, p := range al.Stream {
			out = append(out, float64(p))
		}
		for l := range al.Values {
			out = append(out, slices.Concat(al.Values[l]...)...)
			out = append(out, slices.Concat(al.Scores[l]...)...)
		}
		return out
	})
}

// TestAlignPanics: every refusal with its message.
func TestAlignPanics(t *testing.T) {
	c := config(false, "", 0)
	m := alignModel(c, 1)
	other := c
	other.V = 25
	for _, o := range []struct {
		name string
		c    gpt.Config
	}{
		{"RoPE", config(false, gpt.PosRoPE, 0)},
		{"LoRA", config(false, "", 2)},
		{"RMSNorm", gpt.Config{V: 24, T: 8, D: 32, Heads: 4, L: 2, Norm: gpt.NormRMS}},
		{"SwiGLU", gpt.Config{V: 24, T: 8, D: 32, Heads: 4, L: 2, Act: gpt.ActSwiGLU}},
		{"KVHeads", gpt.Config{V: 24, T: 8, D: 32, Heads: 4, L: 2, KVHeads: 2}},
	} {
		x := gpt.New(o.c, tensor.NewRNG(1))
		testutil.MustPanicWith(t, o.name, "symmetry: Align: a model with", func() { Align(x, x) })
		testutil.MustPanicWith(t, o.name, "symmetry: Identity: a model with", func() { Identity(o.c) })
		testutil.MustPanicWith(t, o.name, "symmetry: Apply: a model with", func() { id := Identity(c); id.Apply(x) })
	}
	testutil.MustPanicWith(t, "two shapes", "symmetry: Align: models of shapes", func() { Align(m, alignModel(other, 1)) })
	bad := func(f func(al *Alignment)) func() {
		return func() {
			al := Identity(c)
			f(&al)
			al.Apply(m)
		}
	}
	const msg = "symmetry: Apply: not an alignment of a model of d = 32, 4 heads of 8 and 2 blocks of 128 units"
	for _, b := range []struct {
		name string
		f    func(al *Alignment)
	}{
		{"stream repeats", func(al *Alignment) { al.Stream[1] = 0 }},
		{"stream short", func(al *Alignment) { al.Stream = al.Stream[1:] }},
		{"a block's heads", func(al *Alignment) { al.Heads = al.Heads[1:] }},
		{"heads repeat", func(al *Alignment) { al.Heads[1][0] = 1 }},
		{"a block's units", func(al *Alignment) { al.Units = al.Units[1:] }},
		{"units out of range", func(al *Alignment) { al.Units[0][0] = 128 }},
		{"a block's values", func(al *Alignment) { al.Values = al.Values[1:] }},
		{"a block's scores", func(al *Alignment) { al.Scores = al.Scores[1:] }},
		{"a head's values", func(al *Alignment) { al.Values[1] = al.Values[1][1:] }},
		{"a head's scores", func(al *Alignment) { al.Scores[0] = al.Scores[0][1:] }},
		{"a turn of values", func(al *Alignment) { al.Values[0][3] = al.Values[0][3][1:] }},
		{"a turn of scores", func(al *Alignment) { al.Scores[1][2] = make([]float64, 81) }},
	} {
		testutil.MustPanicWith(t, b.name, msg, bad(b.f))
	}
}
