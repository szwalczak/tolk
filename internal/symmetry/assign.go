package symmetry

import (
	"fmt"
	"math"
)

// Hungarian returns an assignment of least cost of the n×n matrix c
// (row-major): a permutation p of 0 … n−1, row i taking column p[i], that
// minimizes
//
//	Σ_i c[i·n + p[i]]
//
// It is Kuhn and Munkres's Hungarian method in its O(n³) form by shortest
// augmenting paths (as Jonker and Volgenant's, from memory). Rows join one at
// a time. Each joins by the path of least reduced cost c_ij − u_i − v_j from
// it to a free column, a Dijkstra over the columns, and the path then
// alternates along the assignment. The potentials u and v keep every reduced
// cost ≥ 0 and those of the assignment 0: by the linear program's duality,
// Σu + Σv then bounds every assignment's cost from below, and this one meets
// it. In float64 the potentials round, so the cost found is the least within
// about n²·u·max|c|. Integers below 2⁵³/n² are exact, and so is the least.
// Of several assignments of one cost, the same c always gives the same p.
//
// Step 7 of tasks/12c-symmetry.md matches a residual stream's coordinates,
// a block's heads and its MLP's units with it (Align); a gain is assigned
// by its negation.
//
// Panics unless n ≥ 1, len(c) = n² and every entry is finite.
func Hungarian(c []float64, n int) []int {
	if n < 1 || len(c) != n*n {
		panic(fmt.Sprintf("symmetry: Hungarian: %d numbers at n = %d, want n ≥ 1 and n²", len(c), n))
	}
	for i, x := range c {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			panic(fmt.Sprintf("symmetry: Hungarian: c[%d] = %v, want finite", i, x))
		}
	}
	// Rows and columns count from 1. Column 0 is the root of each path: on
	// it sits the row that joins. on[j] is the row on column j, 0 if none;
	// via[j] the column before j on the path of least cost to it, and
	// least[j] that cost, while seen[j] says whether j's cost is final.
	u, v := make([]float64, n+1), make([]float64, n+1)
	on, via := make([]int, n+1), make([]int, n+1)
	least, seen := make([]float64, n+1), make([]bool, n+1)
	for i := 1; i <= n; i++ {
		on[0] = i
		for j := range least {
			least[j], seen[j] = math.Inf(1), false
		}
		j0 := 0
		for on[j0] != 0 {
			seen[j0] = true
			i0, delta, j1 := on[j0], math.Inf(1), 0
			for j := 1; j <= n; j++ {
				if seen[j] {
					continue
				}
				if r := c[(i0-1)*n+j-1] - u[i0] - v[j]; r < least[j] {
					least[j], via[j] = r, j0
				}
				if least[j] < delta {
					delta, j1 = least[j], j
				}
			}
			for j := range least {
				if seen[j] {
					u[on[j]] += delta
					v[j] -= delta
				} else {
					least[j] -= delta
				}
			}
			j0 = j1
		}
		for j0 != 0 { // the path's columns each take the row of the one before
			j1 := via[j0]
			on[j0] = on[j1]
			j0 = j1
		}
	}
	p := make([]int, n)
	for j := 1; j <= n; j++ {
		p[on[j]-1] = j - 1
	}
	return p
}

// maxAssign returns the assignment of greatest gain of the n×n matrix g:
// Hungarian of −g.
func maxAssign(g []float64, n int) []int {
	c := make([]float64, len(g))
	for i, x := range g {
		c[i] = -x
	}
	return Hungarian(c, n)
}

// isPerm reports whether p is a permutation of 0 … n−1.
func isPerm(p []int, n int) bool {
	if len(p) != n {
		return false
	}
	seen := make([]bool, n)
	for _, j := range p {
		if j < 0 || j >= n || seen[j] {
			return false
		}
		seen[j] = true
	}
	return true
}
