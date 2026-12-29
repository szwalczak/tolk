package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/tensor"
)

// float64Src is TestFloat64's kernels, over sums.metal's functions: the
// partial sums of each column of x after each row, the exact products, the
// roundings to float32, and the rounded sums added into a float32.
const float64Src = `
struct SumParams {
    uint rows, cols;
};

kernel void partials(device const uint *x [[buffer(0)]],
                     device ulong *out [[buffer(1)]],
                     constant SumParams &p [[buffer(2)]],
                     uint j [[thread_position_in_grid]]) {
    if (j >= p.cols) {
        return;
    }
    ulong s = 0;
    for (uint r = 0; r < p.rows; r++) {
        s = f64_add(s, f64_of(x[r * p.cols + j]));
        out[r * p.cols + j] = s;
    }
}

kernel void products(device const uint *x [[buffer(0)]],
                     device const uint *y [[buffer(1)]],
                     device ulong *out [[buffer(2)]],
                     constant uint &n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) {
        out[i] = f64_mul(x[i], y[i]);
    }
}

kernel void roundings(device const ulong *x [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      constant uint &n [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < n) {
        out[i] = f64_float(x[i]);
    }
}

kernel void accs(device const uint *dst [[buffer(0)]],
                 device const ulong *s [[buffer(1)]],
                 device uint *out [[buffer(2)]],
                 constant uint &n [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < n) {
        out[i] = f64_acc(dst[i], s[i]);
    }
}
`

// bits32 is a float32 drawn by its fields: the sign at random, the biased
// exponent from lo to hi (0 for zeros and subnormals, 255 for infinities and
// NaNs), and the 23 bits of the fraction at random.
func bits32(r *tensor.RNG, lo, hi int) uint32 {
	return uint32(r.IntN(2))<<31 | uint32(lo+r.IntN(hi-lo+1))<<23 | uint32(r.IntN(1<<23))
}

// bits64 is a float64 drawn by its fields, as bits32.
func bits64(r *tensor.RNG, lo, hi int) uint64 {
	return uint64(r.IntN(2))<<63 | uint64(lo+r.IntN(hi-lo+1))<<52 | uint64(r.IntN(1<<52))
}

// sameBits says whether two floats are the same bits, or both NaNs: the
// payload of a NaN is not part of the contract.
func sameBits(a, b uint64, nan func(uint64) bool) bool { return a == b || nan(a) && nan(b) }

func isNaN64(x uint64) bool { return math.IsNaN(math.Float64frombits(x)) }
func isNaN32(x uint64) bool { return math.IsNaN(float64(math.Float32frombits(uint32(x)))) }

// ulongs is a buffer of n ulongs, as pairs of uint32s, and its reader.
func ulongs(t *testing.T, c *Context, n int) (*testBuffer, func(i int) uint64) {
	buf := newTestBuffer(t, c, 2*n)
	return buf, func(i int) uint64 { return uint64(buf.u[2*i]) | uint64(buf.u[2*i+1])<<32 }
}

// TestFloat64: sums.metal's float64, carried in integers, gives Go's
// float64 to the bit (derivation 10), at every step of each function:
//   - every partial sum of 104 columns of 400 float32s, against s += float64(x):
//     exponents drawn within ranges of 1 to 255 binades, so that alignments
//     lose from 0 to every bit of the smaller operand; subnormals; values near
//     float32's largest, whose sum leaves float32's range and comes back;
//     opposite pairs, which cancel exactly; float32s of any bits, NaNs and
//     infinities among them; 1 + 2⁻⁵³ + …, where every addition is a tie;
//     and sums built so that the sticky bit alone decides their rounding,
//     in an addition, a subtraction and a carry, or whose rounding carries
//     into the exponent, which random float32s almost never reach: their
//     mantissas end 29 bits above float64's;
//   - the exact product of 2²⁰ pairs of float32s of any bits, and of zeros
//     with infinities;
//   - the rounding to float32 of 2²⁰ float64s from below float32's least
//     subnormal to past its largest, of the midpoints between two float32s,
//     which are ties, and of NaNs whose payload float32 drops;
//   - the rounded sum added into a float32, against dst + float32(s) on the
//     CPU, which keeps subnormals, and the four sums of signed zeros.
//
// A NaN must give a NaN, whatever its payload. A card has float64, which
// sums.cu adds in (D11 of tasks/12b-cuda.md), so the test is Metal's.
func TestFloat64(t *testing.T) {
	c := testContext(t)
	lib := compileMSL(t, c, sumsSrc+float64Src)
	pipe := func(name string) pipeline { return pipelineOf(t, lib, name) }
	partials, products, roundings, accs := pipe("partials"), pipe("products"), pipe("roundings"), pipe("accs")
	r := tensor.NewRNG(1)
	// run runs p on n numbers from the buffers in into out.
	run := func(p pipeline, n int, out *testBuffer, in ...*testBuffer) {
		b := begin(c, in...)
		g, th := line(n)
		var args []argument
		for _, m := range append(in, out) {
			args = append(args, m.whole())
		}
		b.dispatch(p, g, th, append(args, constants(uint32(n)))...)
		finish(t, b, out)
	}

	t.Run("sums", func(t *testing.T) {
		const rows, cols = 400, 104
		x := newTestBuffer(t, c, rows*cols)
		out, read := ulongs(t, c, rows*cols)
		xs := x.u
		pow := func(e int) uint32 { return math.Float32bits(float32(math.Ldexp(1, e))) }
		neg := func(b uint32) uint32 { return b ^ 1<<31 }
		for j := range cols {
			k := j % 13
			w := []int{0, 5, 30, 254}[min(k, 3)]
			lo := r.IntN(255 - w) // the column's binades, for kinds 0 to 3
			e := r.IntN(90) - 40  // the column's exponent, for kinds 9 to 12
			// The first rows of kinds 9 to 12, each a sum whose rounding only
			// the sticky bit decides, or which carries into the exponent, and +0
			// after them.
			first := map[int][]uint32{
				// 2⁻⁵³(1 + 2⁻⁵²)·2ᵉ, just past half an ulp of 2ᵉ: up to 2ᵉ(1 + 2⁻⁵²)
				9: {pow(e - 53), pow(e - 105), pow(e)},
				// 2ᵉ − 2⁻⁵⁴(1 + 2⁻⁵²)·2ᵉ, just past a tie below 2ᵉ: down
				10: {neg(pow(e - 54)), neg(pow(e - 106)), pow(e)},
				// a sum of mantissa 1 + 2⁻⁴¹ + 2⁻⁵², and a float32 11 binades up of
				// all ones: the sum carries, and the bit that the carry shifts out
				// decides a tie
				11: {pow(e), pow(e - 41), pow(e - 52), math.Float32bits(float32(math.Ldexp(2-0x1p-23, e+11)))},
				// 53 ones from 2ᵉ down, in three float32s, then 1.5·2ᵉ⁻⁵³, a quarter of an
				// ulp below 2ᵉ⁺¹: the rounding carries out of the mantissa, up to 2ᵉ⁺¹
				12: {math.Float32bits(float32(math.Ldexp(2-0x1p-23, e))), math.Float32bits(float32(math.Ldexp(2-0x1p-23, e-24))),
					math.Float32bits(float32(math.Ldexp(2-0x1p-4, e-48))), math.Float32bits(float32(math.Ldexp(3, e-54)))},
			}[k]
			for i := range rows {
				var v uint32
				switch {
				case k <= 3: // within 1 to 255 binades
					v = bits32(r, lo, lo+w)
				case k == 4: // subnormals, and the least normals
					v = bits32(r, 0, 1)
				case k == 5: // near float32's largest: the sum leaves float32's range and comes back
					v = bits32(r, 253, 254)
				case k == 6: // a value, then its opposite, which cancels it exactly
					if i%2 == 1 {
						v = neg(xs[(i-1)*cols+j])
					} else {
						v = bits32(r, 100, 160)
					}
				case k == 7: // any bits
					v = uint32(r.IntN(1<<31))<<1 | uint32(r.IntN(2))
				case k == 8: // 1, then 2⁻⁵³s: each sum a tie, to even
					v = pow(-53)
					if i == 0 {
						v = pow(0)
					}
				case i < len(first):
					v = first[i]
				}
				xs[i*cols+j] = v
			}
		}
		b := begin(c, x)
		b.dispatch(partials, [3]int{1, 1, 1}, [3]int{cols, 1, 1}, x.whole(), out.whole(), constants([2]uint32{rows, cols}))
		finish(t, b, out)
		fails := 0
		for j := range cols {
			s := 0.0
			for i := range rows {
				s += float64(math.Float32frombits(xs[i*cols+j]))
				if got := read(i*cols + j); !sameBits(got, math.Float64bits(s), isNaN64) && fails < 10 {
					fails++
					t.Errorf("column %d, after row %d: %#x, want %#x (%g)", j, i, got, math.Float64bits(s), s)
				}
			}
		}
	})

	t.Run("products", func(t *testing.T) {
		const n = 1 << 20
		x, y := newTestBuffer(t, c, n), newTestBuffer(t, c, n)
		out, read := ulongs(t, c, n)
		xs, ys := x.u, y.u
		inf := math.Float32bits(float32(math.Inf(1)))
		special := [][2]uint32{{0, inf}, {inf, 1 << 31}, {inf, inf | 1<<31}, {1, 1}, {0x7f7fffff, 0x7f7fffff}, {inf + 1, 0}}
		for i := range n {
			if i < len(special) {
				xs[i], ys[i] = special[i][0], special[i][1]
				continue
			}
			xs[i], ys[i] = uint32(r.IntN(1<<31))<<1|uint32(r.IntN(2)), uint32(r.IntN(1<<31))<<1|uint32(r.IntN(2))
		}
		run(products, n, out, x, y)
		fails := 0
		for i := range n {
			want := float64(math.Float32frombits(xs[i])) * float64(math.Float32frombits(ys[i]))
			if got := read(i); !sameBits(got, math.Float64bits(want), isNaN64) && fails < 10 {
				fails++
				t.Errorf("%#x · %#x: %#x, want %#x (%g)", xs[i], ys[i], got, math.Float64bits(want), want)
			}
		}
	})

	t.Run("roundings", func(t *testing.T) {
		const n = 1 << 20
		in, readIn := ulongs(t, c, n)
		out := newTestBuffer(t, c, n)
		u := in.u
		for i := range n {
			var x uint64
			switch i % 4 {
			case 0, 1: // from below the least subnormal to past the largest float32
				x = bits64(r, 1023-160, 1023+130)
			case 2: // the midpoint of two adjacent float32s, normal or subnormal
				f := math.Float32frombits(bits32(r, 0, 253))
				x = math.Float64bits((float64(f) + float64(math.Nextafter32(f, float32(math.Inf(1))))) / 2)
			case 3: // any bits
				x = uint64(r.IntN(1<<32))<<32 | uint64(r.IntN(1<<32))
			}
			if i < 2 { // NaNs whose payload lies in the bits that float32 drops
				x = uint64(i)<<63 | 0x7FF0000000000001
			}
			u[2*i], u[2*i+1] = uint32(x), uint32(x>>32)
		}
		run(roundings, n, out, in)
		fails := 0
		for i, got := range out.u {
			want := math.Float32bits(float32(math.Float64frombits(readIn(i))))
			if !sameBits(uint64(got), uint64(want), isNaN32) && fails < 10 {
				fails++
				t.Errorf("float32(%#x): %#x, want %#x", readIn(i), got, want)
			}
		}
	})

	t.Run("accs", func(t *testing.T) {
		const n = 1 << 20
		dst := newTestBuffer(t, c, n)
		s, readS := ulongs(t, c, n)
		out := newTestBuffer(t, c, n)
		ds, su := dst.u, s.u
		for i := range n {
			lo := r.IntN(250)
			ds[i] = bits32(r, lo, lo+4)
			x := bits64(r, 1023+lo-127-3, 1023+lo-127+3) // near dst's magnitude, where they cancel or round
			// ±0 + ±0, whose sign IEEE 754 fixes: −0 only from two −0s.
			if i < 4 {
				ds[i], x = uint32(i&1)<<31, uint64(i>>1)<<63
			}
			su[2*i], su[2*i+1] = uint32(x), uint32(x>>32)
		}
		run(accs, n, out, dst, s)
		fails := 0
		for i, got := range out.u {
			want := math.Float32bits(math.Float32frombits(ds[i]) + float32(math.Float64frombits(readS(i))))
			if !sameBits(uint64(got), uint64(want), isNaN32) && fails < 10 {
				fails++
				t.Errorf("%#x + float32(%#x): %#x, want %#x", ds[i], readS(i), got, want)
			}
		}
	})
}

// TestColSumsStops: ColSums writes its dst's columns and no float32 after
// them, though its grid has threads past the last column: a sentinel of 1
// right after dst keeps its bits. The arenas' canaries cannot show it: they
// are NaNs, and an addition into a NaN keeps its bits where a device keeps a
// NaN's payload, as the CPU does, and the emulator of step 6 of
// tasks/12b-cuda.md on it.
func TestColSumsStops(t *testing.T) {
	c := testContext(t)
	const rows, cols = 4, 3
	m := newTestBuffer(t, c, rows*cols+cols+1)
	for i := range rows * cols {
		m.host[i] = 1
	}
	sentinel := rows*cols + cols
	m.host[sentinel] = 1
	b := begin(c, m)
	c.ColSums(b, Dense(m.buf, rows*cols, 1, cols), Dense(m.buf, 0, rows, cols))
	finish(t, b, m)
	for j, got := range m.host[rows*cols : sentinel] {
		if got != rows {
			t.Errorf("column %d: %g, want %d", j, got, rows)
		}
	}
	if got := m.host[sentinel]; got != 1 {
		t.Errorf("the float32 after dst: %g, want 1", got)
	}
}

// TestColSumsZeros: ColSums and ColDots of ±0s, and of no rows, into −0
// give +0: the CPU's sum from +0 is +0, which turns the −0 into +0.
func TestColSumsZeros(t *testing.T) {
	c := testContext(t)
	const neg0 = 1 << 31
	// x (2×4): the columns −0 −0, +0 −0, −0 +0 and +0 +0; then the sums
	// of x, of no rows and of x ⊙ x, each into −0s.
	a := newArena(t, c, spec{2, 4, false}, spec{1, 4, true}, spec{0, 4, false}, spec{1, 4, true}, spec{1, 4, true})
	copy(a.u(0), []uint32{neg0, 0, neg0, 0, neg0, neg0, 0, 0})
	for _, i := range []int{1, 3, 4} {
		for k := range a.u(i) {
			a.u(i)[k] = neg0
		}
	}
	a.run(t, c, func(b *Batch) {
		c.ColSums(b, a.mats[1], a.mats[0])
		c.ColSums(b, a.mats[3], a.mats[2])
		c.ColDots(b, a.mats[4], a.mats[0], a.mats[0])
	})
	for _, i := range []int{1, 3, 4} {
		for k, got := range a.u(i) {
			if got != 0 {
				t.Errorf("sums %d, column %d: %#x, want +0", i, k, got)
			}
		}
	}
}

// TestColSumsBits: ColSums and ColDots give the CPU's bits (colSumsCPU) on
// float32s of every kind, which TestSumColumns' normal numbers never reach,
// into gradients of every kind: column by column, subnormals and the least
// normals, zeros and subnormals alone, numbers near float32's largest, whose
// sums leave its range, normal numbers within 40 binades, any bits with
// infinities and NaNs among them, numbers near 1, and any finite numbers. A
// NaN gives a NaN, whatever its payload. The M3 carries float64 in integers
// (TestFloat64), and a card adds in its own (D11 of tasks/12b-cuda.md): this
// is each device's check of its whole kernel.
func TestColSumsBits(t *testing.T) {
	c := testContext(t)
	const rows, cols = 40, 7
	binades := [cols][2]int{{0, 1}, {0, 0}, {253, 254}, {100, 140}, {0, 255}, {120, 130}, {1, 254}}
	a := newArena(t, c, spec{rows, cols, false}, spec{rows, cols, false}, spec{1, cols, true}, spec{1, cols, true})
	r := tensor.NewRNG(1)
	for _, i := range []int{0, 1, 2, 3} {
		for k := range a.u(i) {
			b := binades[k%cols]
			a.u(i)[k] = bits32(r, b[0], b[1])
		}
	}
	sums := colSumsCPU(a.f(2), a.f(0), nil, rows, cols)
	dots := colSumsCPU(a.f(3), a.f(0), a.f(1), rows, cols)
	a.run(t, c, func(b *Batch) {
		c.ColSums(b, a.mats[2], a.mats[0])
		c.ColDots(b, a.mats[3], a.mats[0], a.mats[1])
	})
	for j := range cols {
		for _, s := range []struct {
			name      string
			got, want float32
		}{{"ColSums", a.f(2)[j], sums[j]}, {"ColDots", a.f(3)[j], dots[j]}} {
			got, want := math.Float32bits(s.got), math.Float32bits(s.want)
			if !sameBits(uint64(got), uint64(want), isNaN32) {
				t.Errorf("%s, column %d (binades %v): %#x (%g), want the CPU's %#x (%g)", s.name, j, binades[j], got, s.got, want, s.want)
			}
		}
	}
}

// TestSortRows: SortRows sorts the rows by their keys, stably, so that the
// rows of a key keep their order, with each key beside its row, and leaves
// no key that has no row.
func TestSortRows(t *testing.T) {
	for _, tt := range []struct {
		keys []uint32
		v    int
		want []uint32
	}{
		{nil, 3, []uint32{}},
		{[]uint32{0}, 1, []uint32{0, 0}},
		{[]uint32{2, 0, 2, 1, 0}, 4, []uint32{1, 4, 3, 0, 2, 0, 0, 1, 2, 2}},
		{[]uint32{0, 1, 2, 0, 1, 2}, 3, []uint32{0, 3, 1, 4, 2, 5, 0, 0, 1, 1, 2, 2}}, // positions r mod 3
	} {
		got := make([]uint32, 2*len(tt.keys))
		SortRows(got, tt.keys, tt.v)
		if !slices.Equal(got, tt.want) {
			t.Errorf("SortRows(%v, %d) = %v, want %v", tt.keys, tt.v, got, tt.want)
		}
	}
}

// colSumsCPU is dst + the column sums of x (rows×cols), or of x ⊙ y if y is
// not nil, as nn's layers add them into a gradient: each column summed in
// float64 over the rows in order, from +0, rounded once, and added into dst
// in float32. A product of two float32s is exact in float64, so it does not
// matter whether Go fuses it into the sum.
func colSumsCPU(dst, x, y []float32, rows, cols int) []float32 {
	out := slices.Clone(dst)
	for j := range cols {
		var s float64
		for r := range rows {
			v := float64(x[r*cols+j])
			if y != nil {
				v *= float64(y[r*cols+j])
			}
			s += v
		}
		out[j] += float32(s)
	}
	return out
}

// TestSumColumns: SumColumns gives each sum the CPU's bits (colSumsCPU),
// plain and of products, recorded together: sums of 0 to 33 rows and of 0 to
// 70 columns, widths that are no multiple of a SIMD group, into gradients
// that start from values of their own, one X read by two sums, and the X of
// one sum the Y of another; and maxSums + 5 sums, which take two dispatches.
// Two runs give the same bits, and the canaries survive (arena.run).
func TestSumColumns(t *testing.T) {
	c := testContext(t)
	// A sum is the indices of its X, Y (−1: none) and Dst among the specs.
	type sum struct{ x, y, dst int }
	mixed := []spec{
		{7, 5, false}, {1, 5, true},
		{33, 70, false}, {33, 70, false}, {1, 70, true},
		{0, 3, false}, {1, 3, true},
		{1, 1, false}, {1, 1, false}, {1, 1, true},
		{5, 0, false}, {1, 0, true},
		{33, 70, false}, {1, 70, true},
		{0, 4, false}, {0, 4, false}, {1, 4, true},
		{1, 70, true}, {1, 70, true},
	}
	mixedSums := []sum{{0, -1, 1}, {2, 3, 4}, {5, -1, 6}, {7, 8, 9}, {10, -1, 11}, {12, -1, 13}, {14, 15, 16},
		{2, -1, 17}, {12, 2, 18}} // the last two: sum 1's X again, and as sum 5's Y
	var many []spec
	var manySums []sum
	for k := range maxSums + 5 {
		rows, cols, y := 1+k%3, 1+k%4, -1
		i := len(many)
		many = append(many, spec{rows, cols, false}, spec{rows, cols, false}, spec{1, cols, true})
		if k%2 == 1 {
			y = i + 1
		}
		manySums = append(manySums, sum{i, y, i + 2})
	}
	for _, tt := range []struct {
		name  string
		specs []spec
		sums  []sum
	}{
		{"mixed", mixed, mixedSums},
		{"more than a dispatch holds", many, manySums},
	} {
		t.Run(tt.name, func(t *testing.T) {
			a := newArena(t, c, tt.specs...)
			r := tensor.NewRNG(1)
			for i := range a.mats {
				a.normal(i, r, 1)
			}
			var sums []Sum
			var want [][]float32
			for _, s := range tt.sums {
				x := a.mats[s.x]
				sum, y := Sum{Dst: a.mats[s.dst], X: x}, []float32(nil)
				if s.y >= 0 {
					sum.Y, y = a.mats[s.y], a.f(s.y)
				}
				sums = append(sums, sum)
				want = append(want, colSumsCPU(a.f(s.dst), a.f(s.x), y, x.Rows, x.Cols))
			}
			a.run(t, c, func(b *Batch) { c.SumColumns(b, sums...) })
			for k, s := range tt.sums {
				sameFloats(t, fmt.Sprintf("sum %d", k), a.f(s.dst), want[k])
			}
		})
	}
}
