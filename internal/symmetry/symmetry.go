// Package symmetry measures what an optimizer does along the symmetries of a
// GPT's parameters: phase 12c, tasks/12c-symmetry.md. A head's values
// (W_V, W_O) and its scores (W_Q, W_K) are each a pair X·Y on which GL(d_h)
// acts by (X·A, A⁻¹·Y) and leaves the model's function as it was, and so is a
// LoRA's (A, B) under GL(r) (D4). Each pair's moves foliate its parameters
// into leaves of one function each, which the loss cannot see and the
// optimizer can. The package works on such pairs in float64 (D3):
//   - a model's pairs, read out and written back (Heads, HeadGrads, Put,
//     LoRAs, LoRAGrads)
//   - the moment map N(U) = XᵀU_X − U_Y·Yᵀ of a velocity U, which is 0 for a
//     gradient (Moment, derivation 1), and its part in the symmetry's algebra
//     (InAlgebra): all of gl(k), or with RoPE the d_h/2 complex scalars
//   - the part of a velocity along the compact orbit through a pair, O(k) or
//     with RoPE the torus T^{d_h/2}, in closed form (Orbit, derivations 3 and
//     4), the orbit's tangent (Tangent) and the group's action (Act)
//   - what a step of an optimizer does along the leaves: the balance's change
//     in its three parts (BalanceStep, derivation 2), what Adam's step puts
//     along the orbit beside its first moment's and the isotropic null
//     (Drift, Null), a run's every step measured (Watch, Matrices), and
//     what decay alone predicts (Shrink, AnglePath, derivations 2 and 5)
//   - a toy pair whose leaf is a circle, its AdamW and its angle (Toy, ToyRun,
//     Angle), and the law of an angle on a circle: histograms, W₁, Kramers
//     and Moyal's drift and noise, a diffusion's stationary law (Hist, W1,
//     KramersMoyal, Stationary, derivation 7)
//   - whether a head's basis is privileged: the spread of a Gram matrix's
//     diagonal against a basis drawn from Haar measure (Ratio, PairRatios,
//     RatioNull, derivation 6), and the kurtosis of a head's value
//     coordinates on text against its exact null (Kurtosis, KurtosisNull,
//     ValueKurtosis)
//   - AdamW without the part of its step along each pair's orbit
//     (Horizontal, derivation 8), Adam in a random Haar basis of each pair
//     (Rotated, D9), and a matrix rounded by output column to b bits beside
//     derivation 9's prediction of its error (Quantize)
//   - which rows of a head can win behind its LayerNorm: a point where a row's
//     margin is positive, or weights of the other rows whose bound shows it
//     never is (CanWin, derivation 10)
//   - two runs of one recipe aligned modulo the model's symmetries: the
//     residual stream's coordinates, each block's heads and its MLP's units
//     by assignments, each head's values and scores by their Procrustes
//     (Alignment, Align, Identity, derivation 11), and the assignments by
//     the Hungarian method (Hungarian)
//   - the numerics they need, our own: cyclic Jacobi for a symmetric matrix's
//     eigenvalues and one-sided Jacobi for the SVD (Eigen, SVD, derivation
//     12), and orthogonal matrices drawn from Haar measure (Haar)
package symmetry

import "fmt"

// Pair is a factorization X·Y, X n×k and Y k×m, row-major in float64, on
// which GL(k) acts by
//
//	(X, Y) ↦ (X·A, A⁻¹·Y),   X·Y kept
//
// (D4 of tasks/12c-symmetry.md). A velocity U = (U_X, U_Y) of the pair has X's
// and Y's shapes, and the orbit's tangent at (X, Y) in the direction M ∈ gl(k)
// is T(M) = (X·M, −M·Y). With Torus, a head's scores under RoPE, only the
// commutant of Rotary's turns acts: A block-diagonal on the pairs of channels
// (2l, 2l+1), each block a complex scalar a·I + b·J with
//
//	J = [[0, −1], [1, 0]]   (J₂₁ = 1 and J₁₂ = −1 on channels 2l and 2l+1)
//
// whose compact part is the torus T^{k/2} of the turns e^{ω·J}; k is even.
// DecX and DecY say which rows of X and which columns of Y AdamW decays, the
// matrices' and not the biases' (optim.Decayed): derivation 2 needs them.
type Pair struct {
	X, Y       []float64
	N, K, M    int
	DecX, DecY []bool
	Torus      bool
}

// check panics unless p's slices fit its shape, and ux and uy, if not nil,
// are a velocity of it; what names the caller.
func (p *Pair) check(what string, ux, uy []float64) {
	if p.N < 1 || p.K < 1 || p.M < 1 || len(p.X) != p.N*p.K || len(p.Y) != p.K*p.M || (p.Torus && p.K%2 != 0) {
		panic(fmt.Sprintf("symmetry: %s: X of %d and Y of %d numbers at N, K, M = %d, %d, %d (Torus %v), want N·K and K·M, each ≥ 1, and K even with Torus", what, len(p.X), len(p.Y), p.N, p.K, p.M, p.Torus))
	}
	if ux != nil && (len(ux) != p.N*p.K || len(uy) != p.K*p.M) {
		panic(fmt.Sprintf("symmetry: %s: a velocity of %d and %d numbers, want %d and %d", what, len(ux), len(uy), p.N*p.K, p.K*p.M))
	}
}

// Gram returns S = XᵀX and R = Y·Yᵀ, both k×k and symmetric to the bit: each
// entry above the diagonal is computed once and copied below it. The balance
// D = S − R is what gradient flow conserves (derivation 1), and P = S + R is
// the metric of the orbit (derivation 3).
//
// Panics unless p's slices fit its shape.
func (p *Pair) Gram() (s, r []float64) {
	p.check("Gram", nil, nil)
	return gram(transpose(p.X, p.N, p.K), p.K, p.N), gram(p.Y, p.K, p.M)
}

// metric returns P = S + R, the Gram matrix of the orbit's tangent: ⟨T(Ω),
// T(Ξ)⟩ = ⟨SΩ + ΩR, Ξ⟩ (derivation 3), symmetric to the bit.
func (p *Pair) metric() []float64 {
	s, r := p.Gram()
	for i := range s {
		s[i] += r[i]
	}
	return s
}

// gram returns y·yᵀ (k×k) for y k×m, symmetric to the bit.
func gram(y []float64, k, m int) []float64 {
	g := make([]float64, k*k)
	for i := range k {
		for j := i; j < k; j++ {
			s := dot(y[i*m:(i+1)*m], y[j*m:(j+1)*m])
			g[i*k+j], g[j*k+i] = s, s
		}
	}
	return g
}

// Moment returns the moment map of the velocity (ux, uy) at p, a k×k matrix
// (derivation 1 of tasks/12c-symmetry.md):
//
//	N(U) = Xᵀ·U_X − U_Y·Yᵀ,   ⟨U, T(M)⟩ = ⟨N(U), M⟩ for every M ∈ gl(k)
//
// So U is orthogonal to the GL(k)-orbit iff N(U) = 0, and to the O(k)-orbit
// iff its skew part is 0; the balance moves by dD/dt = −2·sym N(U). Every
// entry of a gradient's N(G) is 0 in exact arithmetic, a minibatch's and a
// clipped one's too; with Torus only its part in the algebra is (InAlgebra).
//
// Panics unless p's slices fit its shape and (ux, uy) is a velocity of it.
func (p *Pair) Moment(ux, uy []float64) []float64 {
	p.check("Moment", ux, uy)
	k := p.K
	nm := mul(transpose(p.X, p.N, k), ux, k, p.N, k)
	right := mul(uy, transpose(p.Y, k, p.M), k, p.M, k)
	for i := range nm {
		nm[i] -= right[i]
	}
	return nm
}

// InAlgebra returns the orthogonal projection, in the Frobenius inner
// product, of the k×k matrix a onto the Lie algebra of p's symmetry: a itself
// for GL(k), and with Torus the complex scalars of each pair of channels l,
// the block
//
//	α·I + β·J,   α = (a₁₁ + a₂₂)/2,   β = (a₂₁ − a₁₂)/2
//
// of a's 2×2 block on (2l, 2l+1), and 0 off those blocks. The part of a
// gradient's moment there is what RoPE's symmetry makes 0 (derivation 1); its
// trace per block is the balance that gradient flow keeps.
//
// Panics unless p's slices fit its shape and len(a) = k².
func (p *Pair) InAlgebra(a []float64) []float64 {
	p.check("InAlgebra", nil, nil)
	k := p.K
	if len(a) != k*k {
		panic(fmt.Sprintf("symmetry: InAlgebra: %d numbers, want k² = %d", len(a), k*k))
	}
	if !p.Torus {
		return append([]float64(nil), a...)
	}
	out := make([]float64, k*k)
	for l := 0; l < k; l += 2 {
		alpha := (a[l*k+l] + a[(l+1)*k+l+1]) / 2
		beta := (a[(l+1)*k+l] - a[l*k+l+1]) / 2
		out[l*k+l], out[(l+1)*k+l+1] = alpha, alpha
		out[(l+1)*k+l], out[l*k+l+1] = beta, -beta
	}
	return out
}

// Act applies the group element a (k×k) to p in place, with inv its inverse:
//
//	X ← X·a,   Y ← inv·Y
//
// It does not check that inv·a = I, nor with Torus that a is in the
// commutant: the caller builds both.
//
// Panics unless p's slices fit its shape and a and inv are k×k.
func (p *Pair) Act(a, inv []float64) {
	p.check("Act", nil, nil)
	if len(a) != p.K*p.K || len(inv) != p.K*p.K {
		panic(fmt.Sprintf("symmetry: Act: %d and %d numbers, want k² = %d", len(a), len(inv), p.K*p.K))
	}
	p.X, p.Y = mul(p.X, a, p.N, p.K, p.K), mul(inv, p.Y, p.K, p.K, p.M)
}

// Tangent returns T(Ω) = (X·Ω, −Ω·Y), the velocity of p along its orbit in
// the direction Ω: a k×k matrix, or with Torus the k/2 angular velocities ω_l
// of Ω = Σ_l ω_l·J_l, J_l the generator J on the channels (2l, 2l+1).
//
// Panics unless p's slices fit its shape and omega has k² numbers (k/2 with
// Torus).
func (p *Pair) Tangent(omega []float64) (ux, uy []float64) {
	p.check("Tangent", nil, nil)
	o := p.generator("Tangent", omega)
	ux = mul(p.X, o, p.N, p.K, p.K)
	uy = mul(o, p.Y, p.K, p.K, p.M)
	for i := range uy {
		uy[i] = -uy[i]
	}
	return ux, uy
}

// generator returns Ω as a k×k matrix: omega itself, or with Torus
// Σ_l ω_l·J_l; what names the caller for a panic.
func (p *Pair) generator(what string, omega []float64) []float64 {
	k := p.K
	if !p.Torus {
		if len(omega) != k*k {
			panic(fmt.Sprintf("symmetry: %s: %d numbers, want k² = %d", what, len(omega), k*k))
		}
		return omega
	}
	if len(omega) != k/2 {
		panic(fmt.Sprintf("symmetry: %s: %d angles, want k/2 = %d", what, len(omega), k/2))
	}
	o := make([]float64, k*k)
	for l, w := range omega {
		o[(2*l+1)*k+2*l], o[2*l*k+2*l+1] = w, -w
	}
	return o
}

// Orbit returns the part of the velocity U = (ux, uy) along the compact orbit
// through p, as Ω, and ‖T(Ω)‖², the square of that part: the orthogonal
// projection of U onto the orbit's tangent, so ‖T(Ω)‖²/‖U‖² is U's share
// along the leaf. With P = S + R and K = skew N(U), the projection solves
// ½(PΩ + ΩP) = K (derivation 3 of tasks/12c-symmetry.md); in P's eigenbasis,
// P = E·diag(p)·Eᵀ and K̃ = Eᵀ·K·E,
//
//	Ω̃_ij = 2·K̃_ij/(p_i + p_j),   Ω = E·Ω̃·Eᵀ,   ‖T(Ω)‖² = Σ_{i≠j} 2·K̃²_ij/(p_i + p_j)
//
// a k×k skew Ω, skew to the bit. A pair of directions with
// p_i + p_j ≤ 10·k·u·‖P‖, Eigen's error, is dead in both factors, and gets
// Ω̃_ij = 0: K̃_ij is then rounding too. With Torus (derivation 4) the system is
// diagonal and needs no eigenvectors: per pair of channels l, with N_ll the
// 2×2 block of N(U) and P_ll that of P,
//
//	ω_l = ((N_ll)₂₁ − (N_ll)₁₂)/tr P_ll,   ‖T(Ω)‖² = Σ_l ((N_ll)₂₁ − (N_ll)₁₂)²/tr P_ll
//
// the k/2 angular velocities that Tangent takes, ω_l = 0 where tr P_ll = 0.
// The projection is equivariant: at (X·Q, Qᵀ·Y), Q in the compact group, the
// velocity (U_X·Q, Qᵀ·U_Y) has Qᵀ·Ω·Q and the same ‖T(Ω)‖².
//
// Panics unless p's slices fit its shape and (ux, uy) is a velocity of it, and
// as Eigen does for a P that is not finite.
func (p *Pair) Orbit(ux, uy []float64) (omega []float64, sq float64) {
	nm, pm := p.Moment(ux, uy), p.metric()
	k := p.K
	if p.Torus {
		omega = make([]float64, k/2)
		for l := range omega {
			i, j := 2*l, 2*l+1
			tr := pm[i*k+i] + pm[j*k+j]
			if b := nm[j*k+i] - nm[i*k+j]; tr > 0 {
				omega[l] = b / tr
				sq += b * b / tr
			}
		}
		return omega, sq
	}
	vals, e := Eigen(pm, k)
	skew := make([]float64, k*k)
	for i := range k {
		for j := range k {
			skew[i*k+j] = (nm[i*k+j] - nm[j*k+i]) / 2
		}
	}
	kt := mul(mul(transpose(e, k, k), skew, k, k, k), e, k, k, k)
	dead := 10 * float64(k) * u * norm(pm)
	ot := make([]float64, k*k)
	for i := range k {
		for j := i + 1; j < k; j++ {
			if den := vals[i] + vals[j]; den > dead {
				ot[i*k+j] = 2 * kt[i*k+j] / den
				ot[j*k+i] = -ot[i*k+j]
				sq += 2 * ot[i*k+j] * kt[i*k+j]
			}
		}
	}
	o := mul(mul(e, ot, k, k, k), transpose(e, k, k), k, k, k)
	omega = make([]float64, k*k)
	for i := range k {
		for j := i + 1; j < k; j++ {
			w := (o[i*k+j] - o[j*k+i]) / 2
			omega[i*k+j], omega[j*k+i] = w, -w
		}
	}
	return omega, sq
}
