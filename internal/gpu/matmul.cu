#line 1 "matmul.cu"
// The general matrix product of gpu.MatMul on CUDA (D10 of
// tasks/12b-cuda.md): C ← α·op(A)·op(B) + β·C, over two batch indices,
// every operand read in place by its row stride and batch strides. Two
// kernels compute it, as matmul.metal's two do: matmul_plain, one entry a
// thread, the reference, and matmul_tiled, a tile a block from registers
// (derivation 7 there), a template whose instances gpu.cudaTile.instance
// appends, one kernel of C linkage for each of its variants.
//
// NVRTC compiles it without contracting a multiply and an add (--fmad=false,
// D7 there): every fused multiply-add is an fmaf of the source.

// MatMulParams is gpu.matmulParams, field for field, every one 4 bytes, as
// matmul.metal's.
struct MatMulParams {
    unsigned m, n, k;       // op(A) is m×k, op(B) k×n, C m×n
    unsigned n2;            // the second batch index's count: z = i1·n2 + i2
    unsigned ta, tb;        // 1 if A, or B, is stored transposed; matmul_tiled reads TA and TB
    unsigned lda, ldb, ldc; // the row strides, as stored
    unsigned sa1, sa2, sb1, sb2, sc1, sc2; // the batch strides
    float alpha, beta;
};

// umin is the smaller of x and y.
__device__ __forceinline__ unsigned umin(unsigned x, unsigned y) { return x < y ? x : y; }

// matmul_plain computes one entry of C a thread: thread (j, i) of the grid,
// counted across the blocks, computes c_ij of the matrices z = i1·n2 + i2 of
// block z. The grid covers whole blocks, so a thread past m or n returns at
// once.
//
// It sums p = 0 … k−1 in order, from 0, by fmaf, rounded once. Then α·s,
// rounded, and β·c_ij added by fmaf; at β = 0, c_ij is not read. Every index
// counts from the operand's first entry, where its argument points, and is
// below 2³²: gpu.MatMul checks that no operand spans more. A, B and C never
// share a float32 that C writes (gpu.MatMul), so they are restrict.
extern "C" __global__ void matmul_plain(const float *__restrict__ a, const float *__restrict__ b,
                                        float *__restrict__ c, MatMulParams p) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= p.m || j >= p.n) {
        return;
    }
    unsigned i1 = blockIdx.z / p.n2, i2 = blockIdx.z % p.n2;
    // op(A)_iq is a[i·ai + q·aq], and op(B)_qj is b[q·bq + j·bj].
    unsigned ai = p.ta ? 1 : p.lda, aq = p.ta ? p.lda : 1;
    unsigned bq = p.tb ? 1 : p.ldb, bj = p.tb ? p.ldb : 1;
    a += i1 * p.sa1 + i2 * p.sa2 + i * ai;
    b += i1 * p.sb1 + i2 * p.sb2 + j * bj;
    c += i1 * p.sc1 + i2 * p.sc2 + i * p.ldc + j;
    float s = 0;
    for (unsigned q = 0; q < p.k; q++) {
        s = fmaf(a[q * aq], b[q * bq], s);
    }
    float r = p.alpha * s;
    *c = p.beta == 0 ? r : fmaf(p.beta, *c, r);
}

// round_bf16 is tensor.RoundBF16 (D11 of tasks/11-modern.md), as
// matmul.metal's: x rounded to the nearest bf16 number, ties to even, as a
// float whose low 16 bits are 0, by integer arithmetic on its bits,
// (b + 0x7FFF + bit 16 of b) with the low half cleared. A NaN keeps its sign
// and the high half of its payload, made quiet.
__device__ __forceinline__ float round_bf16(float x) {
    unsigned b = __float_as_uint(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return __uint_as_float((b & 0xFFFF0000u) | 0x00400000u);
    }
    return __uint_as_float((b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u);
}

// fetch reads the R×C block of an operand at src, whose rows lie ld apart,
// into the registers v of thread l of the block's NT: entries l, l + NT, … of
// the block, so that adjacent threads read adjacent floats of a row. Each is
// rounded to bf16 if BF16. Only rows below rows and columns below cols lie in
// the operand; the rest are 0, and their place in the operand is never read.
template <unsigned R, unsigned C, unsigned NT, unsigned BF16>
__device__ __forceinline__ void fetch(float *v, const float *__restrict__ src, unsigned ld, unsigned rows,
                                      unsigned cols, unsigned l) {
    constexpr unsigned n = R * C;
    bool whole = rows == R && cols == C;
#pragma unroll
    for (unsigned s = 0; s < (n + NT - 1) / NT; s++) {
        unsigned e = l + s * NT, r = e / C, q = e % C;
        if (n % NT == 0 || e < n) {
            float x = whole || (r < rows && q < cols) ? src[r * ld + q] : 0.0f;
            v[s] = BF16 ? round_bf16(x) : x;
        }
    }
}

// put writes the registers v that fetch read into t, the block's copy in
// shared memory, whose rows lie P floats apart.
template <unsigned R, unsigned C, unsigned P, unsigned NT>
__device__ __forceinline__ void put(float *t, const float *v, unsigned l) {
    constexpr unsigned n = R * C;
#pragma unroll
    for (unsigned s = 0; s < (n + NT - 1) / NT; s++) {
        unsigned e = l + s * NT;
        if (n % NT == 0 || e < n) {
            t[e / C * P + e % C] = v[s];
        }
    }
}

// matmul_tiled computes a BM×BN tile of C a block (derivation 7 of
// tasks/12b-cuda.md): block (x, y, z) of the grid computes rows y·BM … and
// columns x·BN … of the matrices z = i1·n2 + i2, with NX·NY threads, NX =
// BN/TN across and NY = BM/TM down. Thread (tx, ty) computes the TM×TN
// entries of rows ty + i·NY and columns tx + j·NX of the tile, so that the
// threads of a warp read adjacent floats of shared memory, and write adjacent
// entries of a row of C. TA, TB and BF16 are matmul.metal's function
// constants, here the template's: A stored transposed, B stored transposed,
// and both rounded to bf16 as they are read.
//
// For each BK of k in turn, the threads copy A's BM×BK block of op(A) and
// B's BK×BN block of op(B) into shared memory, in the layout in which each is
// stored, so that adjacent threads read adjacent floats of the operands
// whatever the transposes. A block whose rows run along k, A's unless TA and
// B's if TB, has rows of BK + 1 floats there: the threads of a warp read a
// column of it at each step of k, one row each, and with rows of BK floats,
// a multiple of 8, they would meet in a few of the 32 banks. After a
// barrier each thread adds its TM·TN terms of each step of k, and a second
// barrier lets the next copy begin. The next blocks are read from the
// operands into registers before the products of these begin, so that their
// reads wait while the products run.
//
// So c_ij sums its k terms in order, from 0, by fmaf, as matmul_plain does,
// with its bits: at the last block of k, which may be short, the loop stops
// at k, and adds no zero, which would turn a sum of −0 into +0. Rows and
// columns past C are filled with zeros, computed and thrown away. Then α·s,
// rounded, and β·c_ij added by fmaf; at β = 0, c_ij is not read.
template <unsigned BM, unsigned BN, unsigned BK, unsigned TM, unsigned TN, unsigned TA, unsigned TB, unsigned BF16>
__device__ __forceinline__ void matmul_tiled(const float *__restrict__ a, const float *__restrict__ b,
                                             float *__restrict__ c, MatMulParams p) {
    static_assert(BM % TM == 0 && BN % TN == 0, "a tile of whole parts of a thread");
    constexpr unsigned NX = BN / TN, NY = BM / TM, NT = NX * NY;
    // The row strides of A's block and B's in shared memory.
    constexpr unsigned PA = TA ? BM : BK + 1, PB = TB ? BK + 1 : BN;
    __shared__ float as[TA ? BK * BM : BM * (BK + 1)];
    __shared__ float bs[TB ? BN * (BK + 1) : BK * BN];
    float va[(BM * BK + NT - 1) / NT], vb[(BK * BN + NT - 1) / NT]; // a thread's share of the next blocks

    unsigned l = threadIdx.x, tx = l % NX, ty = l / NX;
    unsigned i1 = blockIdx.z / p.n2, i2 = blockIdx.z % p.n2;
    unsigned i0 = blockIdx.y * BM, j0 = blockIdx.x * BN;         // the tile's first row and column of C
    unsigned mr = umin(BM, p.m - i0), nc = umin(BN, p.n - j0); // its rows and columns in C
    a += i1 * p.sa1 + i2 * p.sa2 + (TA ? i0 : i0 * p.lda);
    b += i1 * p.sb1 + i2 * p.sb2 + (TB ? j0 * p.ldb : j0);
    c += i1 * p.sc1 + i2 * p.sc2;

    // fetchAB reads the blocks of op(A) and op(B) at k = q0 into va and vb.
    auto fetchAB = [&](unsigned q0) {
        unsigned kc = umin(BK, p.k - q0);
        if (TA) {
            fetch<BK, BM, NT, BF16>(va, a + q0 * p.lda, p.lda, kc, mr, l);
        } else {
            fetch<BM, BK, NT, BF16>(va, a + q0, p.lda, mr, kc, l);
        }
        if (TB) {
            fetch<BN, BK, NT, BF16>(vb, b + q0, p.ldb, nc, kc, l);
        } else {
            fetch<BK, BN, NT, BF16>(vb, b + q0 * p.ldb, p.ldb, kc, nc, l);
        }
    };

    float acc[TM][TN];
#pragma unroll
    for (unsigned i = 0; i < TM; i++) {
#pragma unroll
        for (unsigned j = 0; j < TN; j++) {
            acc[i][j] = 0;
        }
    }
    // step adds the terms of the step kk of the blocks in shared memory to
    // the thread's sums.
    auto step = [&](unsigned kk) {
        float x[TM], y[TN];
#pragma unroll
        for (unsigned i = 0; i < TM; i++) {
            unsigned r = ty + i * NY;
            x[i] = TA ? as[kk * PA + r] : as[r * PA + kk];
        }
#pragma unroll
        for (unsigned j = 0; j < TN; j++) {
            unsigned q = tx + j * NX;
            y[j] = TB ? bs[q * PB + kk] : bs[kk * PB + q];
        }
#pragma unroll
        for (unsigned i = 0; i < TM; i++) {
#pragma unroll
            for (unsigned j = 0; j < TN; j++) {
                acc[i][j] = fmaf(x[i], y[j], acc[i][j]);
            }
        }
    };

    if (p.k > 0) {
        fetchAB(0);
    }
    for (unsigned q0 = 0; q0 < p.k; q0 += BK) {
        if (TA) {
            put<BK, BM, PA, NT>(as, va, l);
        } else {
            put<BM, BK, PA, NT>(as, va, l);
        }
        if (TB) {
            put<BN, BK, PB, NT>(bs, vb, l);
        } else {
            put<BK, BN, PB, NT>(bs, vb, l);
        }
        __syncthreads();
        unsigned kc = umin(BK, p.k - q0);
        if (p.k - q0 > BK) {
            fetchAB(q0 + BK);
        }
        if (kc == BK) {
#pragma unroll
            for (unsigned kk = 0; kk < BK; kk++) {
                step(kk);
            }
        } else {
            for (unsigned kk = 0; kk < kc; kk++) {
                step(kk);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned i = 0; i < TM; i++) {
        unsigned r = i0 + ty + i * NY;
#pragma unroll
        for (unsigned j = 0; j < TN; j++) {
            unsigned q = j0 + tx + j * NX;
            if (r < p.m && q < p.n) {
                float x = p.alpha * acc[i][j];
                float *e = c + r * p.ldc + q;
                *e = p.beta == 0 ? x : fmaf(p.beta, *e, x);
            }
        }
    }
}
