#line 1 "rows.cu"
// The kernels of gpu's row ops on CUDA (D10 of tasks/12b-cuda.md):
// rows.metal's, kernel for kernel, with its names, parameters and grids. One
// warp a row, and as many rows a block as it has warps (gpu.rowsPerGroup):
// lane l of the 32 takes the entries l, l + 32, … of its row in order, and
// warp_sum and warp_max join the lanes, where rows.metal has simd_sum and
// simd_max (derivation 8 there).
// So a row's bits depend on that row alone, and on its length, never on the
// other rows or their count (D6 of tasks/10b-gpu.md). A warp past the last
// row returns whole, so every shuffle has its 32 lanes; the kernels have no
// barrier of the block that it would miss, and cross_entropy's __syncwarp is
// its own warp's.

// warp_row is the row of the thread's warp: warp w of block g takes row
// g·(blockDim.x/32) + w, as rows.metal's SIMD group sg of threadgroup g takes
// g·sgs + sg.
__device__ __forceinline__ unsigned warp_row() { return blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; }

// warp_sum is the sum of v over the warp's 32 lanes, in every lane: five
// steps of a butterfly, which add the lanes 16 apart, then 8, 4, 2 and 1
// (derivation 8 of tasks/12b-cuda.md). The two lanes of a step add the same
// two numbers, which IEEE addition gives the same bits in either order: so
// every lane holds the same sum, and the same bits every run.
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o /= 2) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

// warp_max is the largest v over the warp's 32 lanes, in every lane, by
// warp_sum's butterfly.
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    return v;
}

// neg_inf is −∞, MSL's -INFINITY, which NVRTC has no header to define.
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }

// NormParams is gpu.normParams: n rows of d, and ε.
struct NormParams {
    unsigned n, d;
    float eps;
};

// layernorm normalizes each row x of x (n×d), as nn.LayerNorm does in float64
// (derivation 10 of tasks/10b-gpu.md bounds the difference):
//
//   μ = Σ_j x_j / d,   σ² = Σ_j (x_j − μ)² / d,   r = rsqrt(σ² + ε)
//   x̂_j = (x_j − μ)·r,   y_j = fma(γ_j, x̂_j, β_j)
//
// It writes y, x̂ (n×d each) and r (n), which layernorm_backward reads.
extern "C" __global__ void layernorm(const float *x, const float *gamma, const float *beta, float *y, float *xhat,
                                     float *r, NormParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    unsigned o = row * p.d;
    float s = 0;
    for (unsigned j = lane; j < p.d; j += 32) {
        s += x[o + j];
    }
    float mu = warp_sum(s) / (float)p.d;
    float v = 0;
    for (unsigned j = lane; j < p.d; j += 32) {
        float dv = x[o + j] - mu;
        v = fmaf(dv, dv, v);
    }
    float rs = rsqrtf(warp_sum(v) / (float)p.d + p.eps);
    for (unsigned j = lane; j < p.d; j += 32) {
        float h = (x[o + j] - mu) * rs;
        xhat[o + j] = h;
        y[o + j] = fmaf(gamma[j], h, beta[j]);
    }
    if (lane == 0) {
        r[row] = rs;
    }
}

// layernorm_backward writes dx (n×d) for dy, from the x̂ and r of layernorm
// and γ, as nn.LayerNorm.Backward does in float64:
//
//   dx̂_j = dy_j·γ_j,   a = Σ_j dx̂_j / d,   b = Σ_j dx̂_j·x̂_j / d
//   dx_j = r·fma(−x̂_j, b, dx̂_j − a)
//
// dγ and dβ are col_dots and col_sums, by columns.
extern "C" __global__ void layernorm_backward(const float *dy, const float *xhat, const float *r, const float *gamma,
                                              float *dx, NormParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    unsigned o = row * p.d;
    float a = 0, b = 0;
    for (unsigned j = lane; j < p.d; j += 32) {
        float h = dy[o + j] * gamma[j];
        a += h;
        b = fmaf(h, xhat[o + j], b);
    }
    a = warp_sum(a) / (float)p.d;
    b = warp_sum(b) / (float)p.d;
    float rs = r[row];
    for (unsigned j = lane; j < p.d; j += 32) {
        float h = dy[o + j] * gamma[j];
        dx[o + j] = rs * fmaf(-xhat[o + j], b, h - a);
    }
}

// rmsnorm scales each row x of x (n×d) to a unit root mean square, as
// nn.RMSNorm does in float64 (derivation 10 of tasks/11-modern.md bounds the
// difference): layernorm without the mean and without β,
//
//   ms = Σ_j x_j² / d,   r = rsqrt(ms + ε),   x̂_j = x_j·r,   y_j = γ_j·x̂_j
//
// with Σ x_j² by fused multiply-adds. It writes y, x̂ (n×d each) and r (n),
// which rmsnorm_backward reads.
extern "C" __global__ void rmsnorm(const float *x, const float *gamma, float *y, float *xhat, float *r, NormParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    unsigned o = row * p.d;
    float s = 0;
    for (unsigned j = lane; j < p.d; j += 32) {
        float v = x[o + j];
        s = fmaf(v, v, s);
    }
    float rs = rsqrtf(warp_sum(s) / (float)p.d + p.eps);
    for (unsigned j = lane; j < p.d; j += 32) {
        float h = x[o + j] * rs;
        xhat[o + j] = h;
        y[o + j] = gamma[j] * h;
    }
    if (lane == 0) {
        r[row] = rs;
    }
}

// rmsnorm_backward writes dx (n×d) for dy, from the x̂ and r of rmsnorm and
// γ, as nn.RMSNorm.Backward does in float64: layernorm_backward without the
// mean of dx̂,
//
//   dx̂_j = dy_j·γ_j,   b = Σ_j dx̂_j·x̂_j / d,   dx_j = r·fma(−x̂_j, b, dx̂_j)
//
// dγ is col_dots, by columns.
extern "C" __global__ void rmsnorm_backward(const float *dy, const float *xhat, const float *r, const float *gamma,
                                            float *dx, NormParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    unsigned o = row * p.d;
    float b = 0;
    for (unsigned j = lane; j < p.d; j += 32) {
        b = fmaf(dy[o + j] * gamma[j], xhat[o + j], b);
    }
    b = warp_sum(b) / (float)p.d;
    float rs = r[row];
    for (unsigned j = lane; j < p.d; j += 32) {
        dx[o + j] = rs * fmaf(-xhat[o + j], b, dy[o + j] * gamma[j]);
    }
}

// SoftmaxParams is gpu.softmaxParams: n rows of t, row k at the position
// i = k mod t of its window.
struct SoftmaxParams {
    unsigned n, t;
};

// softmax turns each row of scores s (n×t) into its weights, in place (D11
// of tasks/10b-gpu.md): row k, at the position i = k mod t, becomes
//
//   m = max_{j≤i} s_j,   e_j = exp(s_j − m),   z = Σ_{j≤i} e_j
//   p_j = e_j / z for j ≤ i,   p_j = +0 after it
//
// Entries after i are never read, so a row's weights keep their bits
// whatever the scores after it hold, as causality needs, and whatever the
// window's t. e_j is kept in the row between the passes: each lane writes
// only its own entries, which it alone reads again.
extern "C" __global__ void softmax(float *s, SoftmaxParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    float *sr = s + row * p.t;
    unsigned i = row % p.t;
    float m = neg_inf();
    for (unsigned j = lane; j <= i; j += 32) {
        m = fmaxf(m, sr[j]);
    }
    m = warp_max(m);
    float z = 0;
    for (unsigned j = lane; j <= i; j += 32) {
        float e = expf(sr[j] - m);
        sr[j] = e;
        z += e;
    }
    z = warp_sum(z);
    for (unsigned j = lane; j < p.t; j += 32) {
        sr[j] = j <= i ? sr[j] / z : 0;
    }
}

// softmax_backward turns dA, the gradient of the weights p (n×t each), into
// dS in its place, as nn.Attention's causal softmax does in float64. Row k,
// at i = k mod t:
//
//   m = Σ_{j≤i} p_j·dA_j,   dS_j = p_j·(dA_j − m) for j ≤ i,   dS_j = +0 after it
//
// Entries of dA after i are never read.
extern "C" __global__ void softmax_backward(float *da, const float *pw, SoftmaxParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    float *dr = da + row * p.t;
    const float *pr = pw + row * p.t;
    unsigned i = row % p.t;
    float m = 0;
    for (unsigned j = lane; j <= i; j += 32) {
        m = fmaf(pr[j], dr[j], m);
    }
    m = warp_sum(m);
    for (unsigned j = lane; j < p.t; j += 32) {
        dr[j] = j <= i ? pr[j] * (dr[j] - m) : 0;
    }
}

// EntropyParams is gpu.entropyParams: n rows of v logits, and whether to
// write the gradient.
struct EntropyParams {
    unsigned n, v, grad;
};

// cross_entropy computes each row's loss from its logits z (n×v) and its
// target y, as nn.SoftmaxCrossEntropy does in float64:
//
//   m = max_j z_j,   σ = Σ_j exp(z_j − m),   ℓ = (m − z_y) + log(σ)
//
// and, if grad, the gradient of Σ_k c_k·ℓ_k with the row's coefficient c,
//
//   dz_j = c·(exp(z_j − m)/σ − [j = y])
//
// into dz, which may be z itself: each lane writes only the entries it
// reads, and z_y, which every lane reads, is read before a __syncwarp that
// the writes follow, as rows.metal's simdgroup_barrier orders them. The lanes
// of a warp may run apart since Volta, so the barrier is needed here too.
extern "C" __global__ void cross_entropy(const float *z, const unsigned *y, const float *coef, float *loss, float *dz,
                                         EntropyParams p) {
    unsigned row = warp_row(), lane = threadIdx.x % 32;
    if (row >= p.n) {
        return;
    }
    const float *zr = z + row * p.v;
    unsigned target = y[row];
    float zt = zr[target];
    float m = neg_inf();
    for (unsigned j = lane; j < p.v; j += 32) {
        m = fmaxf(m, zr[j]);
    }
    m = warp_max(m);
    float s = 0;
    for (unsigned j = lane; j < p.v; j += 32) {
        s += expf(zr[j] - m);
    }
    s = warp_sum(s);
    if (lane == 0) {
        loss[row] = (m - zt) + logf(s);
    }
    __syncwarp();
    if (p.grad) {
        float *dr = dz + row * p.v;
        float c = coef[row];
        for (unsigned j = lane; j < p.v; j += 32) {
            float q = expf(zr[j] - m) / s;
            dr[j] = c * (j == target ? q - 1 : q);
        }
    }
}
