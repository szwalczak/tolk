#line 1 "sums.cu"
// The sums of gpu.SumColumns and gpu.ScatterAdd on CUDA (D10 and D11 of
// tasks/12b-cuda.md): sums.metal's two kernels, with its names, parameters
// and grids, whose order and arithmetic are the CPU's, so that their bits are
// the CPU's.
//
// nn.Linear and nn.LayerNorm sum the columns of a gradient in float64, and
// round the sum once to float32. The M3's GPU has no float64, so sums.metal
// carries it in the bits of an integer. The card has it, at a 32nd of
// float32's rate on the T4, so col_sums adds in double, the CPU's own
// arithmetic. NVRTC contracts no multiply and add (--fmad=false), and the
// card keeps subnormals (--ftz=false): so each operation rounds as Go's does,
// on any operands. ScatterAdd's adds in float32, as the CPU does. A thread's
// index is ops.cu's thread_in_grid, which the module has before this file.

// SumJob is gpu.sumJob, as sums.metal's: one column sum of col_sums. X,
// rows×cols, lies at x in its buffer, and Y, of the same shape, at y in its,
// read only if dot; the sums go into the cols float32s at dst in theirs. The
// job's columns are those of the dispatch from first on. Every offset counts
// float32s.
struct SumJob {
    unsigned x, y, dst, rows, cols, first, dot;
};

// SumJobs is a dispatch's table of jobs, gpu.maxSums of them, which
// gpu.cudaSource defines as MAX_SUMS. Metal reads the table through a pointer
// to a kernel's constants; CUDA takes it by value. With the other parameters
// it spans 4,116 bytes: past the 4,096 of drivers before 12.1, and within the
// 32,764 of a Volta or later card since, under the driver 12.4 or later that
// internal/cuda needs.
struct SumJobs {
    SumJob job[MAX_SUMS];
};

// col_sums adds into dst[j] the sum of column j of X, or of X ⊙ Y if dot, in
// float64, row by row in order from +0, each product exact, rounded once to
// float32: what nn.Linear adds into its bias's gradient, and nn.LayerNorm
// into dβ and dγ. One thread a column of all the jobs' columns, which find
// their job among the n in order of their first column, as in sums.metal.
// Two float32s' product has 48 bits, which double holds, so it is exact.
extern "C" __global__ void col_sums(const float *xs, const float *ys, float *dsts, unsigned n, SumJobs jobs) {
    unsigned c = thread_in_grid();
    unsigned k = 0;
    while (k + 1 < n && jobs.job[k + 1].first <= c) {
        k++;
    }
    SumJob job = jobs.job[k];
    unsigned j = c - job.first;
    if (j >= job.cols) {
        return; // past the last job's columns
    }
    const float *x = xs + job.x, *y = ys + job.y;
    double s = 0;
    if (job.dot) {
        for (unsigned r = 0; r < job.rows; r++) {
            unsigned i = r * job.cols + j;
            s += (double)x[i] * (double)y[i];
        }
    } else {
        for (unsigned r = 0; r < job.rows; r++) {
            s += (double)x[r * job.cols + j];
        }
    }
    float *d = dsts + job.dst + j;
    *d += (float)s;
}

// ScatterParams is gpu.scatterParams: n rows of d.
struct ScatterParams {
    unsigned n, d;
};

// scatter_add adds the rows of src into the rows of dst that order names
// (D12 and derivation 8 of tasks/10b-gpu.md), as sums.metal's: order holds n
// rows of src sorted stably by their keys, then the n keys in that order.
// Thread (k, j) of the grid, k·d + j, works only if k starts a run of equal
// keys v: it adds column j of the run's rows into dst[v][j], in order, in
// float32, from the value already there. Those are the CPU's additions in the
// CPU's order, so the bits are the CPU's.
extern "C" __global__ void scatter_add(const float *src, const unsigned *order, float *dst, ScatterParams p) {
    unsigned i = thread_in_grid();
    if (i >= p.n * p.d) {
        return;
    }
    unsigned k = i / p.d, j = i % p.d;
    const unsigned *keys = order + p.n;
    unsigned v = keys[k];
    if (k > 0 && keys[k - 1] == v) {
        return;
    }
    float s = dst[v * p.d + j];
    for (; k < p.n && keys[k] == v; k++) {
        s += src[order[k] * p.d + j];
    }
    dst[v * p.d + j] = s;
}
