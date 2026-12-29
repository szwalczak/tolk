#line 1 "ops.cu"
// The kernels of gpu's entry-by-entry ops on CUDA (D10 of tasks/12b-cuda.md):
// ops.metal's, kernel for kernel, with its names, parameters and grids. One
// thread an entry of the output, or a pair of entries, in blocks of 256; a
// thread past the last returns at once. Every operand is dense, so an entry's
// index is the same in each operand of its shape.
//
// The card keeps subnormals (--ftz=false, D11 there), so the additions give
// the CPU's bits on any operands, where the M3's give them only where no
// subnormal arises. NVRTC contracts no multiply and add (--fmad=false): every
// fused multiply-add is an fmaf of the source, as every fma is in the MSL.

// thread_in_grid is the thread's index in a grid of one dimension, Metal's
// thread_position_in_grid.
__device__ __forceinline__ unsigned thread_in_grid() { return blockIdx.x * blockDim.x + threadIdx.x; }

// add: z = x + y, n entries. z may be x or y itself: each thread reads its
// entries before it writes.
extern "C" __global__ void add(const float *x, const float *y, float *z, unsigned n) {
    unsigned i = thread_in_grid();
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

// BiasParams is gpu.biasParams: y is rows×cols, n = rows·cols entries.
struct BiasParams {
    unsigned n, cols;
};

// add_bias: y[r][c] += b[c].
extern "C" __global__ void add_bias(float *y, const float *b, BiasParams p) {
    unsigned i = thread_in_grid();
    if (i < p.n) {
        y[i] += b[i % p.cols];
    }
}

// GELU's constants s = √(2/π) and k = 0.044715, and 3k, each rounded to
// float32 once, as ops.metal's.
constexpr float GELU_S = 0.7978845608028654f;
constexpr float GELU_K = 0.044715f;
constexpr float GELU_3K = 0.134145f;

// gelu_u is u = s·(x + k·x³), GELU's argument of tanh, by the operations
// that derivation 10 of tasks/10b-gpu.md follows: x² and x³ by products,
// fmaf(k, x³, x), then times s.
__device__ __forceinline__ float gelu_u(float x) { return GELU_S * fmaf(GELU_K, x * x * x, x); }

// gelu: y = ½·x·(1 + tanh(u)), GELU's tanh form, n entries: (½·x)·(1 + t),
// in that order. y may be x itself.
extern "C" __global__ void gelu(const float *x, float *y, unsigned n) {
    unsigned i = thread_in_grid();
    if (i < n) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + tanhf(gelu_u(v)));
    }
}

// gelu_backward: dx = dy·g′(x), n entries, with
//
//   g′(x) = ½·(1 + t) + ½·x·(1 − t)·(1 + t)·s·(1 + 3k·x²),   t = tanh(u)
//
// where (1 − t)·(1 + t) is 1 − t², whose factors keep their bits near
// t = ±1. dx may be dy or x itself.
extern "C" __global__ void gelu_backward(const float *dy, const float *x, float *dx, unsigned n) {
    unsigned i = thread_in_grid();
    if (i < n) {
        float v = x[i], t = tanhf(gelu_u(v));
        float a = 0.5f * (1.0f + t);
        float b = 0.5f * v * ((1.0f - t) * (1.0f + t)) * GELU_S * fmaf(GELU_3K, v * v, 1.0f);
        dx[i] = dy[i] * (a + b);
    }
}

// EmbedParams is gpu.embedParams: n rows of d, in windows of t.
struct EmbedParams {
    unsigned n, d, t;
};

// embed: e[r][j] = c[ids[r]][j] + p[r mod t][j], the token's row and its
// position's, n rows of d.
extern "C" __global__ void embed(const unsigned *ids, const float *c, const float *pos, float *e, EmbedParams p) {
    unsigned i = thread_in_grid();
    if (i < p.n * p.d) {
        unsigned r = i / p.d, j = i % p.d;
        e[i] = c[ids[r] * p.d + j] + pos[r % p.t * p.d + j];
    }
}

// GatherParams is gpu.gatherParams: n rows of d.
struct GatherParams {
    unsigned n, d;
};

// gather: dst[k][j] = src[rows[k]][j], n rows of d, copied as their bits, as
// ops.metal copies them.
extern "C" __global__ void gather(const unsigned *src, const unsigned *rows, unsigned *dst, GatherParams p) {
    unsigned i = thread_in_grid();
    if (i < p.n * p.d) {
        dst[i] = src[rows[i / p.d] * p.d + i % p.d];
    }
}

// Sigmoids is σ(a) and 1 − σ(a), ops.metal's float2.
struct Sigmoids {
    float s, c;
};

// sigmoids returns σ(a) = 1/(1 + e^(−a)) and 1 − σ(a), each a quotient of
// e = exp(−|a|) ∈ [0, 1] by p = 1 + e (derivation 10 of tasks/11-modern.md):
// for a ≥ 0, σ = 1/p and 1 − σ = e/p; for a < 0 the two swap. So exp's
// argument stays ≤ 0, where TestMath measures it, nothing overflows, and
// neither is a difference that would cancel. a = ±∞ gives (1, 0) and (0, 1),
// and a NaN gives NaNs.
__device__ __forceinline__ Sigmoids sigmoids(float a) {
    float e = expf(-fabsf(a));
    float p = 1.0f + e;
    float q = 1.0f / p, s = e / p;
    return a >= 0 ? Sigmoids{q, s} : Sigmoids{s, q};
}

// SwiGLUParams is gpu.swigluParams: y is rows×h, n = rows·h entries; x is
// rows×2h, a gate and a value side by side in each row.
struct SwiGLUParams {
    unsigned n, h;
};

// swiglu: y = SiLU(a)·b = (a·σ(a))·b, n entries, for the gate a and the
// value b of each entry, at columns j and h + j of its row of x.
extern "C" __global__ void swiglu(const float *x, float *y, SwiGLUParams p) {
    unsigned i = thread_in_grid();
    if (i < p.n) {
        unsigned k = i / p.h * 2 * p.h + i % p.h; // a's index in x; b's is k + h
        float a = x[k];
        y[i] = a * sigmoids(a).s * x[k + p.h];
    }
}

// swiglu_backward: dx = [dA | dB] for dy (rows×h), n entries of dy, each
// writing its gate's and its value's entry of dx (rows×2h):
//
//   dA = (dy·b)·SiLU′(a),   SiLU′(a) = σ·fma(a, 1 − σ, 1)
//   dB = dy·(a·σ)
//
// dx may be x itself: each thread reads its a and b before it writes them.
extern "C" __global__ void swiglu_backward(const float *dy, const float *x, float *dx, SwiGLUParams p) {
    unsigned i = thread_in_grid();
    if (i < p.n) {
        unsigned k = i / p.h * 2 * p.h + i % p.h;
        float a = x[k], b = x[k + p.h], d = dy[i];
        Sigmoids s = sigmoids(a);
        dx[k] = d * b * (s.s * fmaf(a, s.c, 1.0f));
        dx[k + p.h] = d * (a * s.s);
    }
}

// RotaryParams is gpu.rotaryParams: n pairs to turn, cols/2 in each row of
// z, whose rows are w floats apart; head = d_h/2 pairs a head; windows of t
// rows; and the sign of the turn, 1 forward and −1 back.
struct RotaryParams {
    unsigned n, w, cols, head, t;
    float sign;
};

// rotary turns pair q of row k of z in place, the entries (x₀, x₁) at its
// columns 2q and 2q + 1, by the angle of pair i = q mod d_h/2 of its head at
// the row's position k mod t (nn.Rotary, derivation 3 of
// tasks/11-modern.md):
//
//   x′₀ = fma(x₀, c, (−x₁)·s),   x′₁ = fma(x₀, s, x₁·c)
//
// with c and s the table's cos and sign·sin at that position and pair, each
// read once: each thread reads its pair before it writes it.
extern "C" __global__ void rotary(float *z, const float *tcos, const float *tsin, RotaryParams p) {
    unsigned i = thread_in_grid();
    if (i < p.n) {
        unsigned pairs = p.cols / 2;
        unsigned k = i / pairs, q = i % pairs;
        unsigned at = k % p.t * p.head + q % p.head;
        float c = tcos[at], s = p.sign * tsin[at];
        float *x = z + k * p.w + 2 * q;
        float x0 = x[0], x1 = x[1];
        x[0] = fmaf(x0, c, -x1 * s);
        x[1] = fmaf(x0, s, x1 * c);
    }
}
