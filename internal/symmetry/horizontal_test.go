package symmetry

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"testing"

	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// The tests of step 5 of tasks/12c-symmetry.md: horizontal AdamW
// (derivation 8) and D9's AdamW in a random basis per pair, at the
// tolerances that step 5's Results fixed before the tests ran.

// wrap makes the optimizer of a run from its AdamW a over m, writing its
// CSV into w: one of step 5's, or Watch.
type wrap func(a *optim.Adam, m *gpt.Model, w io.Writer) optim.Optimizer

// rotatedSeed is the seed of Rotated's bases in the tests.
const rotatedSeed = 7

// named is a wrap and its name.
type named struct {
	name string
	of   wrap
}

// wraps are step 5's two optimizers, by name.
var wraps = []named{
	{"Horizontal", func(a *optim.Adam, m *gpt.Model, w io.Writer) optim.Optimizer { return NewHorizontal(a, m, w) }},
	{"Rotated", func(a *optim.Adam, m *gpt.Model, w io.Writer) optim.Optimizer {
		return NewRotated(a, m, rotatedSeed, w)
	}},
}

// passesOn returns m's passes on device, "CPU" or "GPU": m itself, or the
// GPU's model over m's memory, released when t ends.
func passesOn(t *testing.T, ctx *gpu.Context, device string, m *gpt.Model) trainer.Model {
	t.Helper()
	if device == "CPU" {
		return m
	}
	g, err := gpu.NewModel(ctx, m)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Release)
	return g
}

// snapshot is a point of a run: the loop's state, the weights and the
// optimizer's state, what a checkpoint keeps.
type snapshot struct {
	state   trainer.State
	weights [][]float32
	opt     []byte
}

// stepRun trains m by trainer.Run for watchSteps steps of AdamW (λ = 0.1,
// β₂ = 0.95, a warmup and a cosine, clipped at 1) on a random text of c's
// vocabulary, its passes those of passes, its optimizer the AdamW or what
// with makes of it, writing a CSV. With from it resumes the run at that
// point: m's weights and the optimizer's state are set from it. It returns
// the log, the weights after it, the CSV, and a snapshot at every point.
func stepRun(t *testing.T, c gpt.Config, m *gpt.Model, passes trainer.Model, with wrap, from *snapshot) ([]trainer.Point, [][]float32, []byte, []snapshot) {
	t.Helper()
	text := testutil.RandomText(tensor.NewRNG(2), 40*c.T, c.V)
	train := gpt.Windows(testutil.SpanRanges(1, len(text)), c.T)
	val := train.List()[:6]
	tc := trainer.Config{Batch: 4, Accum: 2, Steps: watchSteps, Every: 4, LR: optim.WarmupCosine(1e-2, 1e-3, 3, watchSteps), Clip: 1, Seed: 3}
	adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
	var opt optim.Optimizer = adam
	var buf bytes.Buffer
	if with != nil {
		opt = with(adam, m, &buf)
	}
	state := opt.(interface {
		MarshalBinary() ([]byte, error)
		UnmarshalBinary([]byte) error
	})
	if from != nil {
		restore(m, from.weights)
		if err := state.UnmarshalBinary(from.opt); err != nil {
			t.Fatal(err)
		}
		tc.From = &from.state
	}
	var snaps []snapshot
	tc.Save = func(st trainer.State) error {
		b, _ := state.MarshalBinary()
		snaps = append(snaps, snapshot{st, weightsCopy(m), b})
		return nil
	}
	log := trainer.Run(passes, text, train, val, opt, tc)
	if e, ok := opt.(interface{ Err() error }); ok && e.Err() != nil {
		t.Fatal(e.Err())
	}
	return log, weightsCopy(m), buf.Bytes(), snaps
}

// sameWeights reports whether two copies of a model's weights have the same
// bits, naming the first parameter that differs.
func sameWeights(a, b [][]float32) (bool, int) {
	for k := range a {
		if !testutil.SameBits(a[k], b[k]) {
			return false, k
		}
	}
	return true, -1
}

// headParams reports whether p is one of the parameters that m's heads live
// in: a block's Proj's W or bias, or its Out's W.
func headParams(m *gpt.Model) map[*nn.Param]bool {
	in := map[*nn.Param]bool{}
	for _, b := range m.Blocks {
		in[b.Attn.Proj.W], in[b.Attn.Proj.B], in[b.Attn.Out.W] = true, true, true
	}
	return in
}

// TestPairHorizontal (derivation 8) on the synthetic pairs of step 0, at
// scales 1 and 10⁻³, within step 0's τ: of U = T(Ω) + V, V a Gaussian
// velocity made horizontal, U_h is V within τ·‖U‖; the part of U_h along the
// orbit, ‖T(Ω_h)‖, is at most τ·‖U‖; skew N(U_h) in the algebra is at most
// τ·(‖X‖ + ‖Y‖)·‖U‖; ‖U_h‖² = ‖U‖² − ‖T(Ω)‖² within τ·‖U‖²; the share is
// Orbit's ‖T(Ω)‖²/‖U‖² to the bit; and U is left as it was. At k = 1 U_h is
// U to the bit, as is any U_h of a U without a part along the orbit.
func TestPairHorizontal(t *testing.T) {
	rng := tensor.NewRNG(11)
	for i := range 2 * len(shapes) {
		sh, scale := shapes[i%len(shapes)], []float64{1, 1e-3}[i/len(shapes)]
		p := randomPair(rng, sh.n, sh.k, sh.m, sh.torus)
		for j := range p.X {
			p.X[j] *= scale
		}
		for j := range p.Y {
			p.Y[j] *= scale
		}
		name := fmt.Sprintf("%d×%d·%d×%d torus %v at scale %v", sh.n, sh.k, sh.k, sh.m, sh.torus, scale)
		tau := tolerance(&p)
		vx, vy, _ := p.Horizontal(gaussian(rng, len(p.X), 1), gaussian(rng, len(p.Y), 1))
		tx, ty := p.Tangent(randomOmega(rng, &p))
		ux, uy := plus(tx, vx), plus(ty, vy)
		keep := slices.Concat(ux, uy)
		hx, hy, share := p.Horizontal(ux, uy)
		nu := math.Sqrt(dot(ux, ux) + dot(uy, uy))
		if d := distance(slices.Concat(hx, hy), slices.Concat(vx, vy)); !(d <= tau*nu) {
			t.Errorf("%s: U_h %.3g from V, want ≤ τ·‖U‖ = %.3g", name, d, tau*nu)
		}
		if _, sq := p.Orbit(hx, hy); !(math.Sqrt(sq) <= tau*nu) {
			t.Errorf("%s: ‖T(Ω_h)‖ = %.3g, want ≤ τ·‖U‖ = %.3g", name, math.Sqrt(sq), tau*nu)
		}
		if k := norm(p.InAlgebra(skewOf(p.Moment(hx, hy), p.K))); !(k <= tau*(norm(p.X)+norm(p.Y))*nu) {
			t.Errorf("%s: ‖skew N(U_h)‖ in the algebra %.3g, want ≤ τ·(‖X‖ + ‖Y‖)·‖U‖ = %.3g", name, k, tau*(norm(p.X)+norm(p.Y))*nu)
		}
		_, sq := p.Orbit(ux, uy)
		if d := math.Abs(dot(hx, hx) + dot(hy, hy) - (nu*nu - sq)); !(d <= tau*nu*nu) {
			t.Errorf("%s: ‖U_h‖² − (‖U‖² − ‖T(Ω)‖²) = %.3g, want ≤ τ·‖U‖² = %.3g", name, d, tau*nu*nu)
		}
		if want := sq / (dot(ux, ux) + dot(uy, uy)); share != want || !(share > 0 && share < 1) {
			t.Errorf("%s: share %v, want Orbit's %v, in (0, 1)", name, share, want)
		}
		if !slices.Equal(keep, slices.Concat(ux, uy)) {
			t.Errorf("%s: Horizontal changed U", name)
		}
	}
	p := randomPair(rng, 5, 1, 4, false)
	ux, uy := gaussian(rng, 5, 1), gaussian(rng, 4, 1)
	if hx, hy, share := p.Horizontal(ux, uy); !slices.Equal(hx, ux) || !slices.Equal(hy, uy) || share != 0 {
		t.Errorf("k = 1: U_h %v %v and share %v, want U to the bit and 0", hx, hy, share)
	}
}

// plus returns a + b.
func plus(a, b []float64) []float64 {
	s := make([]float64, len(a))
	for i := range a {
		s[i] = a[i] + b[i]
	}
	return s
}

// skewOf returns the skew part (a − aᵀ)/2 of the k×k matrix a.
func skewOf(a []float64, k int) []float64 {
	s := make([]float64, k*k)
	for i := range k {
		for j := range k {
			s[i*k+j] = (a[i*k+j] - a[j*k+i]) / 2
		}
	}
	return s
}

// TestHorizontalProjects (derivation 8): one step of Horizontal on the small
// GPT in its four layouts, from a batch's gradient. For every pair, with U
// the Adam's direction and U_h what Horizontal applies:
//   - U_h is Pair.Horizontal of U at the weights, to the bit;
//   - skew N(U_h) in the algebra is at most τ·(‖X‖ + ‖Y‖)·‖U‖, τ step 0's
//     tolerance of the pair;
//   - |⟨G, U_h⟩ − ⟨G, U⟩| = |⟨N(G), Ω⟩| is at most c·u₃₂·s·‖Ω‖ + τ·‖G‖‖U‖,
//     step 0's bound on N(G) (c = momentC, s = ‖X‖‖G_X‖ + ‖G_Y‖‖Y‖) and the
//     rounding of the sums;
//
// and every number outside the heads' pairs moves as under the AdamW alone,
// to the bit. The CSV's row holds each pair's share. It logs the largest of
// each ratio to its bound.
func TestHorizontalProjects(t *testing.T) {
	for _, c := range models {
		var ws [][][]float32
		var file bytes.Buffer
		var x *Horizontal
		var us, uhs, ps, gs []Pair
		for _, way := range []string{"AdamW", "by halves", "Step"} {
			m := newModel(c, 1)
			m.ZeroGrad()
			m.LossGrad(randomIDs(4*c.T, c.V, 6), []int{c.T, 3 * c.T})
			adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
			switch way {
			case "AdamW":
				adam.Step(1e-2)
			case "by halves":
				x = NewHorizontal(adam, m, nil)
				ps, gs = flatten(Heads(m)), flatten(HeadGrads(m))
				x.adam.Moments(x.dir)
				us = flatten(heads(m, x.direction))
				x.project()
				uhs = flatten(heads(m, x.direction))
				x.apply(1e-2)
			case "Step":
				NewHorizontal(adam, m, &file).Step(1e-2)
			}
			ws = append(ws, weightsCopy(m))
		}
		if same, k := sameWeights(ws[1], ws[2]); !same {
			t.Errorf("%+v: parameter %d of Step differs from its halves'", c, k)
		}
		heads := headParams(x.model)
		for k, p := range x.model.Params() {
			if !heads[p] && !testutil.SameBits(ws[0][k], ws[1][k]) {
				t.Errorf("%+v: parameter %d, outside the heads, differs from AdamW's step", c, k)
			}
		}
		var worstN, worstG float64
		for i, p := range ps {
			u, uh, g := us[i], uhs[i], gs[i]
			hx, hy, _ := p.Horizontal(u.X, u.Y)
			if !slices.Equal(hx, uh.X) || !slices.Equal(hy, uh.Y) {
				t.Errorf("%+v, pair %d: the direction applied is not Pair.Horizontal of the Adam's", c, i)
			}
			tau := tolerance(&p)
			nu := math.Sqrt(dot(u.X, u.X) + dot(u.Y, u.Y))
			kb := tau * (norm(p.X) + norm(p.Y)) * nu
			kn := norm(p.InAlgebra(skewOf(p.Moment(uh.X, uh.Y), p.K)))
			omega, _ := p.Orbit(u.X, u.Y)
			ng := math.Sqrt(dot(g.X, g.X) + dot(g.Y, g.Y))
			gb := momentC*u32*(norm(p.X)*norm(g.X)+norm(g.Y)*norm(p.Y))*norm(p.generator("test", omega)) + tau*ng*nu
			gd := math.Abs(dot(g.X, uh.X) + dot(g.Y, uh.Y) - dot(g.X, u.X) - dot(g.Y, u.Y))
			worstN, worstG = max(worstN, kn/kb), max(worstG, gd/gb)
			if !(kn <= kb) {
				t.Errorf("%+v, pair %d: ‖skew N(U_h)‖ %.3g, want ≤ %.3g", c, i, kn, kb)
			}
			if !(gd <= gb) {
				t.Errorf("%+v, pair %d: |⟨G, U_h⟩ − ⟨G, U⟩| = %.3g, want ≤ %.3g", c, i, gd, gb)
			}
		}
		checkShares(t, fmt.Sprintf("%+v", c), c, file.Bytes(), 1, func(i int, s float64) {
			_, _, want := ps[i].Horizontal(us[i].X, us[i].Y)
			if s != want {
				t.Errorf("%+v, pair %d: the CSV's share %v, want %v", c, i, s, want)
			}
		})
		t.Logf("%+v: skew N(U_h) at most %.3g of its bound, ⟨G, U_h⟩ − ⟨G, U⟩ at most %.3g of its", c, worstN, worstG)
	}
}

// checkShares holds a CSV of step 5's shares of steps rows of the small GPT
// c: the header step, lr and HeadPairs' names with .share, one row per step
// numbered from 0, and each share in [0, 1], which each calls for the first
// row's, pair by pair.
func checkShares(t *testing.T, name string, c gpt.Config, file []byte, steps int, each func(i int, share float64)) {
	t.Helper()
	rows, err := csv.NewReader(bytes.NewReader(file)).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	_, names := HeadPairs(Heads(newModel(c, 1)))
	want := append([]string{"step", "lr"}, names...)
	for i := 2; i < len(want); i++ {
		want[i] += ".share"
	}
	if len(rows) != steps+1 || !slices.Equal(rows[0], want) {
		t.Fatalf("%s: %d rows, the header %v; want %d and %v", name, len(rows), rows[0], steps+1, want)
	}
	for s, row := range rows[1:] {
		if row[0] != strconv.Itoa(s) {
			t.Errorf("%s: row %d is step %s", name, s, row[0])
		}
		for i, v := range row[2:] {
			x, err := strconv.ParseFloat(v, 64)
			if err != nil || !(x >= 0 && x <= 1) {
				t.Errorf("%s, step %d, %s: share %q, want a number in [0, 1]", name, s, names[i], v)
			}
			if s == 0 && each != nil {
				each(i, x)
			}
		}
	}
}

// TestHorizontalOff: at d_h = 1 no head has an orbit (so(1) = 0), and a run of
// the small GPT with one-dimensional heads under Horizontal has the log and
// the weights of the run under its AdamW alone, to the bit, tied and untied,
// on the CPU and on the GPU (skipped without one); every share it writes
// is 0.
func TestHorizontalOff(t *testing.T) {
	ctx := gputest.OrNil(t)
	for _, untied := range []bool{false, true} {
		c := gpt.Config{V: 24, T: 8, D: 8, Heads: 8, L: 2, Untied: untied}
		for _, device := range []string{"CPU", "GPU"} {
			if device == "GPU" && ctx == nil {
				continue
			}
			var logs []string
			var ws [][][]float32
			var file []byte
			for _, with := range []wrap{nil, wraps[0].of} {
				m := newModel(c, 1)
				log, w, csv, _ := stepRun(t, c, m, passesOn(t, ctx, device, m), with, nil)
				logs, ws, file = append(logs, logCSV(log)), append(ws, w), csv
			}
			if same, k := sameWeights(ws[0], ws[1]); logs[0] != logs[1] || !same {
				t.Errorf("%+v on the %s: Horizontal at d_h = 1 differs from AdamW (parameter %d):\n%s\n%s", c, device, k, logs[1], logs[0])
			}
			name := fmt.Sprintf("%+v on the %s", c, device)
			checkShares(t, name, c, file, watchSteps, nil)
			for _, row := range bytes.Split(bytes.TrimSpace(file), []byte("\n"))[1:] {
				for _, v := range bytes.Split(row, []byte(","))[2:] {
					if string(v) != "0" {
						t.Fatalf("%s: a share %s, want 0 at d_h = 1", name, v)
					}
				}
			}
		}
	}
}

// TestWrappedResume: a run of the small GPT under Horizontal or Rotated,
// resumed at each of its points from the weights, the optimizer's state
// (the Adam's) and the loop's state there, has the log, the weights and the
// CSV rows of the run straight through, to the bit, in its four layouts, on
// the CPU and on the GPU (skipped without one). Rotated's bases are drawn
// from its seed again.
func TestWrappedResume(t *testing.T) {
	ctx := gputest.OrNil(t)
	for _, w := range wraps {
		for _, c := range models {
			for _, device := range []string{"CPU", "GPU"} {
				if device == "GPU" && ctx == nil {
					continue
				}
				m := newModel(c, 1)
				log, want, file, snaps := stepRun(t, c, m, passesOn(t, ctx, device, m), w.of, nil)
				name := fmt.Sprintf("%s, %+v on the %s", w.name, c, device)
				checkShares(t, name, c, file, watchSteps, nil)
				full := bytes.Split(file, []byte("\n"))
				for _, s := range snaps[1 : len(snaps)-1] {
					m := newModel(c, 2) // other weights, which the snapshot's replace
					got, ws, part, _ := stepRun(t, c, m, passesOn(t, ctx, device, m), w.of, &s)
					same, k := sameWeights(ws, want)
					rows := bytes.Split(part, []byte("\n"))
					if logCSV(got) != logCSV(log) || !same {
						t.Errorf("%s: resumed at step %d, the log or parameter %d differs", name, s.state.Step, k)
					}
					if tail := full[1+s.state.Step:]; !slices.EqualFunc(rows[1:], tail, bytes.Equal) {
						t.Errorf("%s: resumed at step %d, the CSV's rows differ from the run's", name, s.state.Step)
					}
				}
			}
		}
	}
}

// TestWrappedWorkers: the weights after a run of the small GPT under
// Horizontal or Rotated are the same at any number of workers
// (testutil.SameAtWorkers), in its four layouts.
func TestWrappedWorkers(t *testing.T) {
	for _, w := range wraps {
		for _, c := range models {
			t.Run(fmt.Sprintf("%s %v,%v", w.name, c.Untied, c.Pos), func(t *testing.T) {
				testutil.SameAtWorkers(t, func() []float64 {
					m := newModel(c, 1)
					_, ws, _, _ := stepRun(t, c, m, m, w.of, nil)
					var xs []float64
					for _, p := range ws {
						xs = append(xs, float64s(p)...)
					}
					return xs
				})
			})
		}
	}
}

// TestRotatedIdentity: Rotated whose every basis is I takes the AdamW's
// steps to the bit: a run of the small GPT has the AdamW's log and weights,
// in its four layouts. It holds the plumbing of the turns and the
// direction's way back.
func TestRotatedIdentity(t *testing.T) {
	ident := func(a *optim.Adam, m *gpt.Model, w io.Writer) optim.Optimizer {
		x := NewRotated(a, m, rotatedSeed, w)
		for i, q := range x.qs {
			x.qs[i] = identity(int(math.Sqrt(float64(len(q)))))
		}
		return x
	}
	for _, c := range models {
		var logs []string
		var ws [][][]float32
		for _, with := range []wrap{nil, ident} {
			m := newModel(c, 1)
			log, w, _, _ := stepRun(t, c, m, m, with, nil)
			logs, ws = append(logs, logCSV(log)), append(ws, w)
		}
		if same, k := sameWeights(ws[0], ws[1]); logs[0] != logs[1] || !same {
			t.Errorf("%+v: Rotated in the bases I differs from AdamW (parameter %d)", c, k)
		}
	}
}

// TestRotatedBases: NewRotated draws one Haar basis of O(d_h) per pair in
// HeadPairs' order from its seed: QᵀQ = I within 10·k·u, the same bases for
// the same seed and others for another, and pair 0's basis is Haar(NewRNG(
// seed), d_h) to the bit.
func TestRotatedBases(t *testing.T) {
	c := models[0]
	m := newModel(c, 1)
	a := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
	x, y, z := NewRotated(a, m, 5, nil), NewRotated(a, m, 5, nil), NewRotated(a, m, 6, nil)
	k := c.D / c.Heads
	if len(x.qs) != 2*c.L*c.Heads || !slices.Equal(x.Basis(0), Haar(tensor.NewRNG(5), k)) {
		t.Fatalf("%d bases, the first %v; want %d, the first Haar's", len(x.qs), x.Basis(0), 2*c.L*c.Heads)
	}
	for i, q := range x.qs {
		if d := distance(mul(transpose(q, k, k), q, k, k, k), identity(k)); !(d <= 10*float64(k)*u) {
			t.Errorf("basis %d: ‖QᵀQ − I‖ = %.3g, want ≤ 10·k·u", i, d)
		}
		if !slices.Equal(q, y.Basis(i)) || slices.Equal(q, z.Basis(i)) || i > 0 && slices.Equal(q, x.Basis(i-1)) {
			t.Errorf("basis %d: not the same for the same seed, or the same for another seed or pair", i)
		}
	}
}

// TestRotatedShares: the share that Rotated writes for each pair at a step
// is Orbit's share of the direction it applies, turned back out of its
// basis, at the weights before the step (Watch's Share), to the bit, in the
// small GPT's four layouts: the step taken by its halves against Step's
// CSV. Each share is in (0, 1).
func TestRotatedShares(t *testing.T) {
	for _, c := range models {
		var file bytes.Buffer
		var want []float64
		for _, halves := range []bool{true, false} {
			m := newModel(c, 1)
			m.ZeroGrad()
			m.LossGrad(randomIDs(4*c.T, c.V, 6), []int{c.T, 3 * c.T})
			adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
			if !halves {
				NewRotated(adam, m, rotatedSeed, &file).Step(1e-2)
				continue
			}
			x := NewRotated(adam, m, rotatedSeed, nil)
			ps := flatten(Heads(m))
			turnPairs(x, grads, false)
			x.adam.Moments(x.dir)
			turnPairs(x, x.direction, true)
			for i, d := range flatten(heads(m, x.direction)) {
				want = append(want, ps[i].shareOf(d.X, d.Y))
			}
		}
		checkShares(t, fmt.Sprintf("%+v", c), c, file.Bytes(), 1, func(i int, s float64) {
			if s != want[i] || !(s > 0 && s < 1) {
				t.Errorf("%+v, pair %d: the CSV's share %v, want %v, in (0, 1)", c, i, s, want[i])
			}
		})
	}
}

// rotatedTol is the relative tolerance of TestRotatedIsAdamInItsBasis,
// fixed before the test ran (step 5's Results): the rotated model's weights
// round once to float32, which moves its gradients by about u₃₂ relative,
// and Adam's direction, a ratio of moments, by as much; three steps of η
// then differ by about 3η·u₃₂·√C, far below 10⁻⁴ of the move 3η·√C.
const rotatedTol = 1e-4

// TestRotatedIsAdamInItsBasis (D9): Rotated on the model θ is AdamW on θ′,
// the model whose every pair is turned into Rotated's basis, (X·Q, Qᵀ·Y),
// which keeps its function without RoPE. Three steps of each on the same
// batches, tied and untied: θ's pairs turned into the bases are θ′'s, and
// every other number is θ′'s, within rotatedTol of each one's move;
// Rotated's first moment is θ′'s AdamW's, within rotatedTol of its norm.
// The key bias b_K is left out: its gradient is the rounding of a sum that
// is 0 (the softmax does not see it), which Adam blows up to a step of η in a
// random sign, the two runs' differently.
func TestRotatedIsAdamInItsBasis(t *testing.T) {
	for _, c := range models[:2] {
		a, b := newModel(c, 1), newModel(c, 1)
		ra := NewRotated(optim.NewAdamW(a.Params(), optim.AdamBeta1, 0.95, 0.1), a, rotatedSeed, nil)
		ab := optim.NewAdamW(b.Params(), optim.AdamBeta1, 0.95, 0.1)
		hs := Heads(b)
		for i := range hs {
			ra.Turn(&hs[i], i)
			hs[i].Put(b)
		}
		start := weightsCopy(b)
		for s := range 3 {
			ids := randomIDs(4*c.T, c.V, uint64(20+s))
			for _, m := range []*gpt.Model{a, b} {
				m.ZeroGrad()
				m.LossGrad(ids, []int{c.T, 3 * c.T})
			}
			ra.Step(1e-2)
			ab.Step(1e-2)
		}
		got := Heads(a)
		for i := range got {
			ra.Turn(&got[i], i)
			got[i].Put(a)
		}
		bk := keyBias(b)
		var worstW, worstM float64
		for k, p := range b.Params() {
			wa, wb := float64s(a.Params()[k].W.Data), float64s(p.W.Data)
			move := distance(wb, float64s(start[k]))
			for _, i := range bk[p] {
				wa[i], wb[i] = 0, 0
			}
			worstW = max(worstW, distance(wa, wb)/move)
			if d := distance(wa, wb); !(d <= rotatedTol*move) {
				t.Errorf("%+v: parameter %d of θ turned is %.3g from θ′'s, want ≤ %v of its move %.3g", c, k, d, rotatedTol, move)
			}
			ma, mb := float64s(ra.adam.FirstMoment(k)), float64s(ab.FirstMoment(k))
			for _, i := range bk[p] {
				ma[i], mb[i] = 0, 0
			}
			worstM = max(worstM, distance(ma, mb)/norm(mb))
			if d := distance(ma, mb); !(d <= rotatedTol*norm(mb)) {
				t.Errorf("%+v: parameter %d's first moment is %.3g from θ′'s, want ≤ %v of its norm %.3g", c, k, d, rotatedTol, norm(mb))
			}
		}
		t.Logf("%+v: the weights within %.3g of their move, the first moments within %.3g of their norm", c, worstW, worstM)
	}
}

// BenchmarkWrapped: one step of AdamW over a GPT of S27's shape (d = 128,
// H = 4, L = 4, V = 4096, T = 256) on the CPU, alone and under Watch,
// Horizontal and Rotated, from a fixed Gaussian gradient: what each adds to
// a step, against derivation 8's estimate for Horizontal (about 6·10⁷ flops,
// tens of milliseconds on one core and a few on every core) and the bar of
// 10% of S27's step on the GPU (about 0.09 s, step 1's run).
func BenchmarkWrapped(b *testing.B) {
	c := gpt.Config{V: 4096, T: 256, D: 128, Heads: 4, L: 4}
	for _, w := range append([]named{{"AdamW", nil}, {"Watch", watchWrap}}, wraps...) {
		b.Run(w.name, func(b *testing.B) {
			rng := tensor.NewRNG(1)
			m := gpt.New(c, rng)
			for _, p := range m.Params() {
				fill(p.Grad.Data, rng, 1e-3)
			}
			adam := optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1)
			var opt optim.Optimizer = adam
			if w.of != nil {
				opt = w.of(adam, m, io.Discard)
			}
			for b.Loop() {
				opt.Step(1e-3)
			}
		})
	}
}

// keyBias returns, for each block's Proj's bias, the places of b_K in it:
// d to 2d − 1.
func keyBias(m *gpt.Model) map[*nn.Param][]int {
	bk := map[*nn.Param][]int{}
	d := m.Config.D
	for _, b := range m.Blocks {
		for i := d; i < 2*d; i++ {
			bk[b.Attn.Proj.B] = append(bk[b.Attn.Proj.B], i)
		}
	}
	return bk
}

// TestWrappedPanics: NewHorizontal and NewRotated refuse a model without heads
// of its own (GQA, LoRA) and an Adam that does not train every Proj and Out.
func TestWrappedPanics(t *testing.T) {
	gqa := config(false, "", 0)
	gqa.KVHeads = 2
	m := newModel(models[0], 1)
	without := func(p func(*gpt.Model) *nn.Param) func(*gpt.Model) []*nn.Param {
		return func(m *gpt.Model) []*nn.Param {
			return slices.DeleteFunc(slices.Clone(m.Params()), func(q *nn.Param) bool { return q == p(m) })
		}
	}
	for _, w := range wraps {
		for _, tt := range []struct {
			name, msg string
			m         *gpt.Model
			params    func(*gpt.Model) []*nn.Param
		}{
			{"GQA", "symmetry: New" + w.name + ": a model with KVHeads 2 and LoRA 0", newModel(gqa, 1), (*gpt.Model).Params},
			{"LoRA", "symmetry: New" + w.name + ": a model with KVHeads 0 and LoRA 4", newModel(config(false, "", 4), 1), (*gpt.Model).Params},
			{"no Proj's W", "symmetry: New" + w.name + ": block 1's Proj's W", m, without(func(m *gpt.Model) *nn.Param { return m.Blocks[1].Attn.Proj.W })},
			{"no Proj's bias", "symmetry: New" + w.name + ": block 0's Proj's bias", m, without(func(m *gpt.Model) *nn.Param { return m.Blocks[0].Attn.Proj.B })},
			{"no Out's W", "symmetry: New" + w.name + ": block 1's Out's W", m, without(func(m *gpt.Model) *nn.Param { return m.Blocks[1].Attn.Out.W })},
		} {
			testutil.MustPanicWith(t, w.name+", "+tt.name, tt.msg, func() {
				w.of(optim.NewAdamW(tt.params(tt.m), optim.AdamBeta1, 0.95, 0.1), tt.m, nil)
			})
		}
	}
}

// TestWrappedWriteError: Horizontal and Rotated whose writer fails keep the
// first error, stop writing, and still take their steps: their weights are
// those of a run that writes nothing after the same two steps.
func TestWrappedWriteError(t *testing.T) {
	c := models[0]
	for _, w := range wraps {
		var ws [][][]float32
		for _, fails := range []bool{false, true} {
			m := newModel(c, 1)
			m.ZeroGrad()
			m.LossGrad(randomIDs(4*c.T, c.V, 6), []int{c.T, 3 * c.T})
			fail := &testutil.FailAfter{N: 1} // the header, then the first row fails
			var out io.Writer
			if fails {
				out = fail
			}
			opt := w.of(optim.NewAdamW(m.Params(), optim.AdamBeta1, 0.95, 0.1), m, out)
			opt.Step(1e-3)
			opt.Step(1e-3)
			if err := opt.(interface{ Err() error }).Err(); fails && (!errors.Is(err, testutil.ErrWrite) || fail.Calls != 2) || !fails && err != nil {
				t.Errorf("%s: Err %v after %d writes; want testutil.ErrWrite after 2 with a failing writer, nil without one", w.name, err, fail.Calls)
			}
			ws = append(ws, weightsCopy(m))
		}
		if same, k := sameWeights(ws[0], ws[1]); !same {
			t.Errorf("%s: parameter %d differs under a writer that fails", w.name, k)
		}
	}
}
