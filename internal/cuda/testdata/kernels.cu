// The kernels of internal/cuda's tests (phase 12b step 4). Each is
// extern "C", so that its name is not mangled.

// add writes c = a + b over n elements, and nothing past them on a grid of
// any size.
extern "C" __global__ void add(const float *a, const float *b, float *c, unsigned n) {
	unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		c[i] = a[i] + b[i];
	}
}

// inc adds 1 to x[0]. Launched again and again on one thread, it counts the
// launches that ran before it: the stream's order.
extern "C" __global__ void inc(float *x) { x[0] += 1.0f; }

// fill writes v into x[0], …, x[n−1], and nothing past them.
extern "C" __global__ void fill(float *x, unsigned n, float v) {
	unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		x[i] = v;
	}
}

// spin runs n steps of one dependent chain on one thread, so that a batch
// takes a time that its events measure.
extern "C" __global__ void spin(float *x, unsigned n) {
	float s = x[0];
	for (unsigned i = 0; i < n; i++) {
		s = fmaf(s, 0.999999f, 1e-6f);
	}
	x[0] = s;
}

// nop does nothing: the cost of a launch alone.
extern "C" __global__ void nop() {}

// fault writes 4 TiB past x, where nothing of the context is mapped: an
// illegal address, which sticks.
extern "C" __global__ void fault(float *x) { x[1ull << 40] = 1.0f; }

// peak runs 8 independent chains of 16·n FMAs a thread, 2·8·16·n FLOPs, and
// writes their sum, so that the compiler keeps them: the card's peak, as
// derivation 3 counts it.
extern "C" __global__ void peak(float *out, unsigned n) {
	float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
	float a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
	const float m = 0.9999999f, c = 1e-7f;
	for (unsigned i = 0; i < n; i++) {
#pragma unroll
		for (int j = 0; j < 16; j++) {
			a0 = fmaf(a0, m, c);
			a1 = fmaf(a1, m, c);
			a2 = fmaf(a2, m, c);
			a3 = fmaf(a3, m, c);
			a4 = fmaf(a4, m, c);
			a5 = fmaf(a5, m, c);
			a6 = fmaf(a6, m, c);
			a7 = fmaf(a7, m, c);
		}
	}
	out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// copy4 copies n float4s of src into dst, a grid's width at a time: the
// card's bandwidth, read and written.
extern "C" __global__ void copy4(const float4 *src, float4 *dst, unsigned n) {
	for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
		dst[i] = src[i];
	}
}
