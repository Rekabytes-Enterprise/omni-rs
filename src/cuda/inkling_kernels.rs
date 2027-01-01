//! The CUDA kernels of Inkling 2. They are compiled only when such a model is
//! opened, with its sizes as constants (see `inkling::source`):
//!
//! H hidden size, HD values per head, NH query heads, NKV key heads, REL curves of
//! the position bias, TAPS tokens that a convolution reads, FF width inside an
//! expert, RANK width of the message gates.

pub(super) const KERNELS: &str = r#"
#define GROUP_OF (NH / NKV)
// Values of a head that one lane of a warp takes.
#define PER (HD > 32 ? HD / 32 : 1)
#define ADDR unsigned long long

__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
}
__device__ __forceinline__ unsigned short float_to_half(float f) {
    unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h;
}
#define GT 128
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
// Sum over a block of 8 warps, for all of its threads.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v += red[i];
    __syncthreads();
    return v;
}
__device__ __forceinline__ float cap(float x, float most) { return tanhf(x / most) * most; }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// to = from[i], for a table that came along with the launch. With an index that isn't known here, the compiler would copy
// the whole table to slow memory for each thread.
#define PICK(to, from, most, i) _Pragma("unroll") for (int k_ = 0; k_ < most; ++k_) if (k_ == (i)) to = from[k_];

// Weight formats: 0 = f32, 1 = NVFP4, 2 = Q5_K, 3 = Q8_0.
// An NVFP4 code is a float with 2 exponent bits and 1 mantissa bit, and its scale one
// with 4 and 3. Moved to the same places in an f32, only the exponent's offset is wrong.
#define CODE_FIX 0x1p126f
#define SCALE_FIX 0x1p120f
__device__ __forceinline__ float e4m3(unsigned int b) {
    return __uint_as_float(((b & 127) << 20) | ((b & 128) << 24)) * SCALE_FIX;
}
__device__ __forceinline__ float code4(unsigned int q) {
    return __uint_as_float(((q & 7) << 22) | ((q & 8) << 28)) * CODE_FIX;
}
// Adds this lane's share of row `row` times each of n inputs to s. The caller sums over the warp.
#define EACH(...) _Pragma("unroll") for (int t = 0; t < 4; ++t) if (t < n) { __VA_ARGS__ }
#define FOUR(v, f) (v[0] * f.x + v[1] * f.y + v[2] * f.z + v[3] * f.w)
template <int TY> __device__ __forceinline__ void row_dots(const unsigned char* w, int row, int cols, const float* const* x, int n, float* s) {
    const int lane = threadIdx.x & 31;
    if (TY == 0) {
        const float* f = (const float*)w + (size_t)row * cols;
        for (int c = lane; c < cols; c += 32) { const float v = f[c]; EACH(s[t] += v * x[t][c];) }
    } else if (TY == 1) {
        // A lane takes a word: 4 codes of the first 8 in a group of 16, and 4 of the others.
        const int blocks = cols >> 6, word = lane & 7, at = (word >> 1) * 16 + (word & 1) * 4;
        const unsigned char* r = w + (size_t)row * blocks * 36;
        for (int b = lane >> 3; b < blocks; b += 4) {
            const unsigned int* k = (const unsigned int*)(r + b * 36);
            const unsigned int q = k[1 + word];
            const float d = e4m3((k[0] >> (8 * (word >> 1))) & 255);
            float lo[4], hi[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { lo[i] = code4(q >> (8 * i)); hi[i] = code4(q >> (8 * i + 4)); }
            EACH(const float4* f = (const float4*)(x[t] + b * 64 + at); const float4 g = f[0], h = f[2];
                 s[t] += d * (FOUR(lo, g) + FOUR(hi, h));)
        }
    } else if (TY == 2) {
        // A lane takes a word of low bits: 4 values of one sub-block, and 4 of the next.
        const int pair = lane >> 3, word = lane & 7;
        const unsigned char* b = w + (size_t)row * (cols >> 8) * 176;
        for (int c = 0; c < cols; c += 256, b += 176) {
            const float d = half_to_float(*(const unsigned short*)b), dm = half_to_float(*(const unsigned short*)(b + 2));
            const unsigned int* k = (const unsigned int*)b;
            const unsigned int high = k[4 + word], q = k[12 + lane];
            float sc[2], mn[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = 2 * pair + i, sh = 8 * (j & 3);
                const unsigned int a = (k[1] >> sh) & 255, m = (k[2] >> sh) & 255, e = (k[3] >> sh) & 255;
                sc[i] = d * (float)(j < 4 ? a & 63 : (e & 15) | ((a >> 6) << 4));
                mn[i] = dm * (float)(j < 4 ? m & 63 : (e >> 4) | ((m >> 6) << 4));
            }
            float lo[4], hi[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned int bits = (high >> (8 * i + 2 * pair)) & 3, v = q >> (8 * i);
                lo[i] = sc[0] * (float)((v & 15) | ((bits & 1) << 4)) - mn[0];
                hi[i] = sc[1] * (float)(((v >> 4) & 15) | ((bits & 2) << 3)) - mn[1];
            }
            EACH(const float4* f = (const float4*)(x[t] + c + pair * 64 + word * 4); const float4 g = f[0], h = f[8];
                 s[t] += FOUR(lo, g) + FOUR(hi, h);)
        }
    } else {
        // A lane takes 8 values: a quarter of a block of 32.
        const int blocks = cols >> 5;
        const unsigned char* r = w + (size_t)row * blocks * 34;
        for (int b = lane >> 2; b < blocks; b += 8) {
            const unsigned char* k = r + b * 34;
            const unsigned short* q = (const unsigned short*)(k + 2 + (lane & 3) * 8);
            const float d = half_to_float(*(const unsigned short*)k);
            float lo[4], hi[4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned int u = q[i], v = q[i + 2];
                lo[2 * i] = (float)(signed char)(u & 255); lo[2 * i + 1] = (float)(signed char)(u >> 8);
                hi[2 * i] = (float)(signed char)(v & 255); hi[2 * i + 1] = (float)(signed char)(v >> 8);
            }
            EACH(const float4* f = (const float4*)(x[t] + b * 32 + (lane & 3) * 8); const float4 g = f[0], h = f[1];
                 s[t] += d * (FOUR(lo, g) + FOUR(hi, h));)
        }
    }
}

// dense: y = W x for n rows of x, with up to 8 matrices at once. A block takes 8 rows of a W and 4 of its x.
#define MOST_DENSE 8
struct Dense { ADDR w[MOST_DENSE], x[MOST_DENSE], y[MOST_DENSE]; int rows[MOST_DENSE], cols[MOST_DENSE], rounded[MOST_DENSE]; };
template <int TY> __device__ __forceinline__ void dense_rows(const unsigned char* w, const float* x, float* y, int rows, int cols, int n, int block) {
    const int row = block * 8 + (threadIdx.x >> 5), t0 = blockIdx.y * 4, m = min(4, n - t0);
    if (row >= rows) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) xs[t] = x + (size_t)(t0 + t) * cols;
    row_dots<TY>(w, row, cols, xs, m, s);
    for (int t = 0; t < m; ++t) {
        const float v = warp_sum(s[t]);
        if ((threadIdx.x & 31) == 0) y[(size_t)(t0 + t) * rows + row] = v;
    }
}
extern "C" __global__ void dense(const Dense all, int n) {
    int block = blockIdx.x, rows = 0, cols = 0, rounded = 0;
    const unsigned char* w = 0;
    const float* x = 0;
    float* y = 0;
    #pragma unroll
    for (int i = 0; i < MOST_DENSE; ++i) {
        const int blocks = (all.rows[i] + 7) / 8;
        if (block < blocks) {
            w = (const unsigned char*)all.w[i]; x = (const float*)all.x[i]; y = (float*)all.y[i];
            rows = all.rows[i]; cols = all.cols[i]; rounded = all.rounded[i];
            break;
        }
        block -= blocks;
    }
    if (rounded) dense_rows<3>(w, x, y, rows, cols, n, block); else dense_rows<0>(w, x, y, rows, cols, n, block);
}

// norm_rows: RMSNorm of each row, for up to 4 inputs (y) of a layer. One block per row.
#define MOST_INPUTS 4
struct Norms { ADDR x[MOST_INPUTS], w[MOST_INPUTS], y[MOST_INPUTS]; };
extern "C" __global__ void norm_rows(const Norms all, float eps) {
    __shared__ float red[8];
    ADDR xs = 0, ws = 0, ys = 0;
    PICK(xs, all.x, MOST_INPUTS, blockIdx.y) PICK(ws, all.w, MOST_INPUTS, blockIdx.y) PICK(ys, all.y, MOST_INPUTS, blockIdx.y)
    const float *r = (const float*)xs + (size_t)blockIdx.x * H, *w = (const float*)ws;
    float* y = (float*)ys;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) ss += r[i] * r[i];
    const float inv = 1.0f / sqrtf(block_sum(ss, red) / H + eps);
    for (int i = threadIdx.x; i < H; i += 256) y[(size_t)blockIdx.x * H + i] = r[i] * inv * w[i];
}

// mix: reads `ns` states, for each query. y holds all tokens of the first query, then of the next.
#define MOST_STATES 8
struct States { ADDR at[MOST_STATES]; };
// As with PICK, the table needs indices that are known here.
#define EACH_STATE _Pragma("unroll") for (int s = 0; s < MOST_STATES; ++s) if (s < ns)
extern "C" __global__ void mix(const States states, const float* __restrict__ queries, float* __restrict__ y, int ns, int n, float eps) {
    __shared__ float red[8];
    const int q = blockIdx.x, t = blockIdx.y;
    float inv[MOST_STATES], score[MOST_STATES], top = -3.4e38f, all = 0.0f;
    EACH_STATE {
        const float* x = (const float*)states.at[s] + (size_t)t * H;
        float ss = 0.0f, dot = 0.0f;
        for (int i = threadIdx.x; i < H; i += 256) { const float v = x[i]; ss += v * v; dot += v * queries[(size_t)q * H + i]; }
        inv[s] = 1.0f / sqrtf(block_sum(ss, red) / H + eps);
        score[s] = block_sum(dot, red) * inv[s] / sqrtf((float)H);
        top = fmaxf(top, score[s]);
    }
    EACH_STATE { score[s] = expf(score[s] - top); all += score[s]; }
    EACH_STATE inv[s] *= score[s] / all;
    float* o = y + ((size_t)q * n + t) * H;
    for (int i = threadIdx.x; i < H; i += 256) {
        float v = 0.0f;
        EACH_STATE v += inv[s] * ((const float*)states.at[s])[(size_t)t * H + i];
        o[i] = v;
    }
}

// message_low and message_out: mix message m into x, for each token and input (z) of the layer.
// The first makes the RANK values that steer the mix. `forget` and `gain` are stored with a
// row for each of these.
struct Message { const float *x, *m, *down, *forget, *gain; float *low, *y; };
struct Messages { Message at[MOST_INPUTS]; };
extern "C" __global__ void message_low(const Messages all, float eps) {
    __shared__ float red[8];
    Message g;
    PICK(g, all.at, MOST_INPUTS, blockIdx.z)
    const int id = threadIdx.x, lane = id & 31, r = blockIdx.x * 8 + (id >> 5), t = blockIdx.y;
    const float *a = g.x + (size_t)t * H, *b = g.m + (size_t)t * H;
    float sa = 0.0f, sb = 0.0f;
    for (int i = id; i < H; i += 256) { sa += a[i] * a[i]; sb += b[i] * b[i]; }
    const float ia = 1.0f / sqrtf(block_sum(sa, red) / H + eps), ib = 1.0f / sqrtf(block_sum(sb, red) / H + eps);
    if (r >= RANK) return;
    const float* d = g.down + (size_t)r * 2 * H;
    float p = 0.0f, q = 0.0f;
    #pragma unroll 8
    for (int i = lane; i < H; i += 32) { p += d[i] * a[i]; q += d[H + i] * b[i]; }
    p = warp_sum(p * ia + q * ib);
    if (lane == 0) g.low[(size_t)t * RANK + r] = p;
}
extern "C" __global__ void message_out(const Messages all) {
    __shared__ float low[RANK];
    Message g;
    PICK(g, all.at, MOST_INPUTS, blockIdx.z)
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    for (int r = threadIdx.x; r < RANK; r += 256) low[r] = g.low[(size_t)t * RANK + r];
    __syncthreads();
    if (i >= H) return;
    float f = 0.0f, v = 0.0f;
    #pragma unroll 8
    for (int r = 0; r < RANK; ++r) { f += g.forget[(size_t)r * H + i] * low[r]; v += g.gain[(size_t)r * H + i] * low[r]; }
    g.y[(size_t)t * H + i] = (1.0f - tanhf(f)) * g.x[(size_t)t * H + i] + tanhf(v) * g.m[(size_t)t * H + i];
}

// conv: each value's convolution over the last TAPS tokens plus itself, times scale,
// plus `add`. `own` holds weights per token for each key head, newest token first.
// `past` holds the TAPS - 1 rows before x, and `next` gets the last ones. Two may run at once (z).
// The addresses are arguments of their own: from a table, the compiler can't tell that they are only read, and it is 7
// times slower.
__device__ __forceinline__ void conv_one(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ past, const float* __restrict__ own,
                                         float* __restrict__ next, float* __restrict__ y, const float* __restrict__ add, int dim, int n, float scale) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= dim) return;
    const int keep = TAPS - 1;
    #define ROW(p) ((p) < keep ? past[(size_t)(p) * dim + i] : x[(size_t)((p) - keep) * dim + i])
    float s = x[(size_t)t * dim + i];
    #pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        float v = w[i * TAPS + tap];
        if (own) v += own[(size_t)t * NKV * TAPS + i / HD * TAPS + TAPS - 1 - tap];
        s += v * ROW(t + tap);
    }
    s *= scale;
    y[(size_t)t * dim + i] = add ? s + add[(size_t)t * dim + i] : s;
    if (t == 0) for (int p = 0; p < keep; ++p) next[(size_t)p * dim + i] = ROW(n + p);
}
#define CONV_ARGS(z) const float* __restrict__ x##z, const float* __restrict__ w##z, const float* __restrict__ past##z, const float* __restrict__ own##z, float* __restrict__ next##z, float* __restrict__ y##z
extern "C" __global__ void conv(const float* __restrict__ add, int dim, int n, float scale, CONV_ARGS(0), CONV_ARGS(1)) {
    if (blockIdx.z == 0) conv_one(x0, w0, past0, own0, next0, y0, add, dim, n, scale);
    else conv_one(x1, w1, past1, own1, next1, y1, add, dim, n, scale);
}

// A head's keys, or its values, for one position in 8 bits: HD of them, then a 16-bit scale for every 32.
__device__ __forceinline__ const unsigned char* row8(const unsigned short* base, size_t row) { return (const unsigned char*)base + row * ROW8; }
__device__ __forceinline__ float scale8(const unsigned char* r, int i) { return half_to_float(((const unsigned short*)(r + HD))[i / 32]); }
__device__ __forceinline__ float value8(const unsigned char* r, int i) { return scale8(r, i) * (float)(signed char)r[i]; }

// kv_put: shortens each key (z = 0) or gives each value (z = 1) length 1 per
// value, and stores them in 16 or 8 bits. One block per head and token.
template <bool EIGHT> __device__ __forceinline__ void put(const float* __restrict__ k, const float* __restrict__ v, unsigned short* __restrict__ ks, unsigned short* __restrict__ vs,
                                  int pos0, int room, float most, float eps) {
    __shared__ float red[8];
    const int h = blockIdx.x, t = blockIdx.y;
    const float* x = (blockIdx.z ? v : k) + ((size_t)t * NKV + h) * HD;
    const size_t row = (size_t)((pos0 + t) % room) * NKV + h;
    unsigned short* base = blockIdx.z ? vs : ks;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < HD; i += 256) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    const float f = blockIdx.z ? 1.0f / sqrtf(ss / HD + eps) : fminf(most / (sqrtf(ss) + 1e-6f), 1.0f);
    if (!EIGHT) {
        for (int i = threadIdx.x; i < HD; i += 256) base[row * HD + i] = float_to_half(x[i] * f);
        return;
    }
    unsigned char* o = (unsigned char*)base + row * ROW8;
    for (int i = threadIdx.x; i < HD; i += 256) {
        float m = 0.0f;
        for (int j = i / 32 * 32; j < min(HD, i / 32 * 32 + 32); ++j) m = fmaxf(m, fabsf(x[j] * f));
        const unsigned short step = float_to_half(m / 127.0f);
        const float d = half_to_float(step);
        o[i] = (unsigned char)(signed char)(d > 0.0f ? fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * f / d))) : 0.0f);
        if (i % 32 == 0) ((unsigned short*)(o + HD))[i / 32] = step;
    }
}
#define PUT(name, eight) extern "C" __global__ void name(const float* __restrict__ k, const float* __restrict__ v, unsigned short* __restrict__ ks, unsigned short* __restrict__ vs, int pos0, int room, float most, float eps) { put<eight>(k, v, ks, vs, pos0, room, most, eps); }
PUT(kv_put, false)
PUT(kv_put8, true)

// heads: scales, shortens and lengthens queries (z = 0) and position vectors (z = 1) in place.
extern "C" __global__ void heads(float* __restrict__ q, const float* __restrict__ qs, float* __restrict__ rel, const float* __restrict__ rs,
                                 int pos0, float q_most, float rel_most, float alpha, float floor) {
    __shared__ float red[8];
    const int h = blockIdx.x, t = blockIdx.y, size = blockIdx.z ? REL : HD;
    float* x = (blockIdx.z ? rel : q) + ((size_t)t * NH + h) * size;
    const float* s = (blockIdx.z ? rs : qs) + (size_t)h * size;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < size; i += 256) { const float v = x[i] * s[i]; ss += v * v; }
    float f = fminf((blockIdx.z ? rel_most : q_most) / (sqrtf(block_sum(ss, red)) + 1e-6f), 1.0f);
    f *= 1.0f + alpha * logf(fmaxf((float)(pos0 + t + 1) / floor, 1.0f));
    for (int i = threadIdx.x; i < size; i += 256) x[i] *= s[i] * f;
}

// Attention runs in two steps. The first one takes a range of positions for the query heads that share a key head. It
// leaves each head's sum of values weighted by exp(score - top), then top and the sum of the weights. `attn_join` adds up
// the ranges.
// attend_range: the first step for one token, with keys and values in 16 bits and no position bias.
__device__ __forceinline__ void attend_range(const float* __restrict__ q, const unsigned short* __restrict__ ks, const unsigned short* __restrict__ vs,
                                  float* __restrict__ parts, float* __restrict__ tops, int first, int end, int n, int room, int splits) {
    __shared__ float so[8][GROUP_OF][HD], sm[8][GROUP_OF][2];
    const int kh = blockIdx.x, t = blockIdx.y, z = blockIdx.z, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int per = (end - first + splits - 1) / splits, from = first + z * per, to = min(end, from + per);
    const bool in = lane * PER < HD;
    float qv[GROUP_OF][PER], acc[GROUP_OF][PER], top[GROUP_OF], sum[GROUP_OF];
    #pragma unroll
    for (int g = 0; g < GROUP_OF; ++g) {
        const size_t h = (size_t)t * NH + kh * GROUP_OF + g;
        #pragma unroll
        for (int j = 0; j < PER; ++j) { qv[g][j] = in ? q[h * HD + lane * PER + j] : 0.0f; acc[g][j] = 0.0f; }
        top[g] = -3.4e38f; sum[g] = 0.0f;
    }
    const float scale = 1.0f / sqrtf((float)HD);
    for (int p = from + warp; p < to; p += 8) {
        const size_t at = ((size_t)(p % room) * NKV + kh) * HD + lane * PER;
        float k[PER], v[PER];
        #pragma unroll
        for (int j = 0; j < PER; ++j) { k[j] = in ? half_to_float(ks[at + j]) : 0.0f; v[j] = in ? half_to_float(vs[at + j]) : 0.0f; }
        #pragma unroll
        for (int g = 0; g < GROUP_OF; ++g) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) s += k[j] * qv[g][j];
            s = warp_sum(s * scale);
            s = __shfl_sync(0xffffffffu, s, 0);
            if (s > top[g]) {
                const float f = expf(top[g] - s);
                sum[g] *= f; top[g] = s;
                #pragma unroll
                for (int j = 0; j < PER; ++j) acc[g][j] *= f;
            }
            const float e = expf(s - top[g]);
            sum[g] += e;
            #pragma unroll
            for (int j = 0; j < PER; ++j) acc[g][j] += e * v[j];
        }
    }
    #pragma unroll
    for (int g = 0; g < GROUP_OF; ++g) {
        if (in)
            #pragma unroll
            for (int j = 0; j < PER; ++j) so[warp][g][lane * PER + j] = acc[g][j];
        if (lane == 0) { sm[warp][g][0] = top[g]; sm[warp][g][1] = sum[g]; }
    }
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < GROUP_OF; ++g) {
        const size_t h = ((size_t)z * n + t) * NH + kh * GROUP_OF + g;
        float m = -3.4e38f, all = 0.0f, f[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w][g][0]);
        #pragma unroll
        for (int w = 0; w < 8; ++w) { f[w] = expf(sm[w][g][0] - m); all += f[w] * sm[w][g][1]; }
        for (int i = threadIdx.x; i < HD; i += 256) {
            float o = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) o += f[w] * so[w][g][i];
            parts[h * HD + i] = o;
        }
        if (threadIdx.x == 0) { tops[h * 2] = m; tops[h * 2 + 1] = all; }
    }
}
// attn_join: adds up the ranges. The sink, if there is one, takes a share of the attention and adds nothing.
extern "C" __global__ void attn_join(const float* __restrict__ parts, const float* __restrict__ tops, const float* __restrict__ sink,
                                     const float* __restrict__ gate, float* __restrict__ out, int n, int splits) {
    const size_t h = (size_t)blockIdx.y * NH + blockIdx.x, step = (size_t)n * NH;
    const float none = sink ? sink[h] : -3.4e38f;
    float m = none;
    for (int z = 0; z < splits; ++z) m = fmaxf(m, tops[(z * step + h) * 2]);
    float all = expf(none - m);
    for (int z = 0; z < splits; ++z) all += expf(tops[(z * step + h) * 2] - m) * tops[(z * step + h) * 2 + 1];
    for (int i = threadIdx.x; i < HD; i += 256) {
        float o = 0.0f;
        for (int z = 0; z < splits; ++z) o += expf(tops[(z * step + h) * 2] - m) * parts[(z * step + h) * HD + i];
        out[h * HD + i] = o / all * (gate ? sigmoid(gate[h * HD + i]) : 1.0f);
    }
}

// An expert's work for up to 4 tokens.
struct Job {
    ADDR gate_up, down;
    float gate_up_scale, down_scale;
    int token[4];
    float weight[4];
    int n, pad;
};
// The work of one launch for up to 32 tokens: order[start[t]..start[t + 1]] are token t's rows of the results.
#define MOST_JOBS 32
struct Few { Job jobs[MOST_JOBS]; int order[4 * MOST_JOBS], start[33]; };
// expert_up: both halves of the first matrix, joined. A warp takes the same row of both.
template <int TY> __device__ __forceinline__ void expert_up(const Job& j, const float* h, float* mid, float gate_cap, float up_cap) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= FF) return;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) xs[t] = h + (size_t)j.token[t] * H;
    row_dots<TY>((const unsigned char*)j.gate_up, row, H, xs, j.n, g);
    row_dots<TY>((const unsigned char*)j.gate_up, FF + row, H, xs, j.n, u);
    for (int t = 0; t < j.n; ++t) {
        const float a = warp_sum(g[t]) * j.gate_up_scale, b = warp_sum(u[t]) * j.gate_up_scale;
        if ((threadIdx.x & 31) == 0) mid[((size_t)blockIdx.y * 4 + t) * FF + row] = cap(a, gate_cap) * sigmoid(a) * cap(b, up_cap);
    }
}
template <int TY> __device__ __forceinline__ void expert_down(const Job& j, const float* mid, float* y) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= H) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) xs[t] = mid + ((size_t)blockIdx.y * 4 + t) * FF;
    row_dots<TY>((const unsigned char*)j.down, row, FF, xs, j.n, s);
    for (int t = 0; t < j.n; ++t) {
        const float v = warp_sum(s[t]) * j.down_scale * j.weight[t];
        if ((threadIdx.x & 31) == 0) y[((size_t)blockIdx.y * 4 + t) * H + row] = v;
    }
}
#define EXPERT(name, TY) \
    extern "C" __global__ void up_##name(const Few* __restrict__ few, const float* __restrict__ h, float* __restrict__ mid, float gate_cap, float up_cap) { expert_up<TY>(few->jobs[blockIdx.y], h, mid, gate_cap, up_cap); } \
    extern "C" __global__ void down_##name(const Few* __restrict__ few, const float* __restrict__ mid, float* __restrict__ y) { expert_down<TY>(few->jobs[blockIdx.y], mid, y); }
EXPERT(f32, 0)
EXPERT(nvfp4, 1)
EXPERT(q5k, 2)
EXPERT(q8, 3)
// expert_act: joins both halves of an expert's first matrix, for rows that gemm16 made.
extern "C" __global__ void expert_act(const float* __restrict__ both, const float* __restrict__ scale, float* __restrict__ mid, float gate_cap, float up_cap) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= FF) return;
    const float* b = both + (size_t)r * 2 * FF;
    const float g = b[i] * scale[r], u = b[FF + i] * scale[r];
    mid[(size_t)r * FF + i] = cap(g, gate_cap) * sigmoid(g) * cap(u, up_cap);
}
// gather: adds rows order[start[t]..start[t + 1]] of y to row t of out, times their weights if there are any.
extern "C" __global__ void gather(const float* __restrict__ y, const int* __restrict__ order, const int* __restrict__ start, float* __restrict__ out, const float* __restrict__ weight) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= H) return;
    float s = 0.0f;
    for (int k = start[t]; k < start[t + 1]; ++k) s += y[(size_t)order[k] * H + i] * (weight ? weight[order[k]] : 1.0f);
    out[(size_t)t * H + i] += s;
}
extern "C" __global__ void add_to(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] += x[i];
}
extern "C" __global__ void soft_cap(float* __restrict__ y, int n, float most) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = cap(y[i], most);
}
"#;

/// Decoders for `gemm16`, which come after it.
pub(super) const DECODERS: &str = r#"
// NVFP4: a code has the bits of a 16-bit float, but for the exponent's offset. Its product
// with the scale has 6 bits at most, so nothing is rounded. Stored weights go up to
// 6 * 448, too much for UP: they are multiplied by 16, and the caller makes up for it.
template <> struct Raw<5> { unsigned int v[2], scale; };
__device__ __forceinline__ void load16(const unsigned char* w, int row, int cols, int c, Raw<5>& r) {
    const unsigned int* b = (const unsigned int*)(w + ((size_t)row * (cols >> 6) + (c >> 6)) * 36);
    const int g = (c & 63) >> 4;
    r.scale = (b[0] >> (8 * g)) & 255;
    r.v[0] = b[1 + 2 * g]; r.v[1] = b[2 + 2 * g];
}
__device__ __forceinline__ void weights16(const Raw<5>& r, const unsigned char* w, int row, int cols, int c, unsigned int* out) {
    const unsigned int d = twice(e4m3(r.scale) * 16.0f), fix = 0x74007400u;  // 2^14
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int u = r.v[(i & 3) >> 1] >> (16 * (i & 1) + (i & 4));
        unsigned int v = ((u & 7u) << 9) | ((u & 8u) << 12) | ((u & 0x700u) << 17) | ((u & 0x800u) << 20);
        asm("mul.f16x2 %0, %0, %1;" : "+r"(v) : "r"(fix));
        asm("mul.f16x2 %0, %0, %1;" : "+r"(v) : "r"(d));
        out[i] = v;
    }
}
template <> struct Raw<6> { uint4 head, low, high; };
__device__ __forceinline__ void load16(const unsigned char* w, int row, int cols, int c, Raw<6>& r) {
    const unsigned char* b = w + ((size_t)row * (cols >> 8) + (c >> 8)) * 176;
    r.head = *(const uint4*)b;
    r.high = *(const uint4*)(b + 16 + (c & 31));
    r.low = *(const uint4*)(b + 48 + 32 * ((c & 255) >> 6) + (c & 31));
}
__device__ __forceinline__ void weights16(const Raw<6>& r, const unsigned char* w, int row, int cols, int c, unsigned int* out) {
    const int j = (c & 255) >> 5, sh = 8 * (j & 3);
    const unsigned int a = r.head.y >> sh, b = r.head.z >> sh, e = r.head.w >> sh;
    const int s = j < 4 ? a & 63u : (e & 15u) | (((a >> 6) & 3u) << 4);
    const int m = j < 4 ? b & 63u : ((e >> 4) & 15u) | (((b >> 6) & 3u) << 4);
    const float d = half_to_float((unsigned short)(r.head.x & 0xffff)) * s * UP;
    const float low = half_to_float((unsigned short)(r.head.x >> 16)) * m * UP;
    const unsigned int q[4] = {r.low.x, r.low.y, r.low.z, r.low.w}, h[4] = {r.high.x, r.high.y, r.high.z, r.high.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int u = q[i] >> (4 * (j & 1)), v = h[i] >> j;
        #define W5(at) (d * (float)(((u >> (at)) & 15u) | (((v >> (at)) & 1u) << 4)) - low)
        out[2 * i] = half2(W5(0), W5(8));
        out[2 * i + 1] = half2(W5(16), W5(24));
        #undef W5
    }
}
extern "C" __global__ void gemm16_nvfp4(const Tile16* __restrict__ tiles) { gemm16<5>(tiles[blockIdx.x]); }
extern "C" __global__ void gemm16_q5k(const Tile16* __restrict__ tiles) { gemm16<6>(tiles[blockIdx.x]); }
"#;

/// Attention on the tensor cores. It comes after the products that it shares `mma16` with.
pub(super) const ATTEND: &str = r#"
// attend_few and attend_many: the first step of attention for 8 and 16 tokens at once (AT), which read the keys and values
// together. Fewer tokens take as long as 8. The names that end in 8 read keys and values in 8 bits.
#define ATTEND_ARGS const float* __restrict__ q, const float* __restrict__ rel, const float* __restrict__ curves, \
    const unsigned short* __restrict__ ks, const unsigned short* __restrict__ vs, float* __restrict__ parts, float* __restrict__ tops, \
    int pos0, int n, int room, int window, int extent, int splits
#define QUERIES (GROUP_OF * AT)
#define BATCHES (QUERIES / 8)
#define BLOCKS ((HD + 15) / 16)
#define WORDS (HD > 64 ? (HD + 63) / 64 * 32 : 32)
// Shares are multiplied by this, so that small ones keep their precision in 16 bits.
#define SHARE_UP 4096.0f
template <bool EIGHT, int AT> __device__ __forceinline__ void attend_tiles(ATTEND_ARGS) {
    // Two halves per word. Groups of four words change places from row to row (`turn`), so
    // that eight rows are read at once from 32 different banks.
    __shared__ __align__(16) unsigned int sq[QUERIES][WORDS], sp[QUERIES][64];
    __shared__ float sr[QUERIES][REL], red[8][QUERIES];
    __shared__ unsigned int row_of[128];  // where a position is in the caches
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, g = lane >> 2, qq = lane & 3;
    const int kh = blockIdx.x, t0 = blockIdx.y * AT, z = blockIdx.z;
    // Query u is token u % AT of head u / AT. The range covers what any of the tokens sees.
    const int last = pos0 + min(n, t0 + AT), first = window ? max(0, pos0 + t0 + 1 - window) : 0;
    const int per = ((last - first + splits - 1) / splits + 127) & ~127;
    const int from = first + z * per, to = min(last, from + per);
    #define TURN(u) (((u) & 7) << 2)
    for (int i = id; i < QUERIES * WORDS; i += 256) {
        const int u = i / WORDS, w = i % WORDS, t = t0 + u % AT;
        const float* x = q + ((size_t)t * NH + kh * GROUP_OF + u / AT) * HD + 2 * w;
        sq[u][w ^ TURN(u)] = t < n ? half2(2 * w < HD ? x[0] : 0.0f, 2 * w + 1 < HD ? x[1] : 0.0f) : 0;
    }
    for (int i = id; i < QUERIES * REL; i += 256) {
        const int u = i / REL, t = t0 + u % AT;
        sr[u][i % REL] = t < n ? rel[((size_t)t * NH + kh * GROUP_OF + u / AT) * REL + i % REL] : 0.0f;
    }
    // A thread has queries 2 qq and 2 qq + 1 of each batch of 8, and values g and g + 8 of its warp's 16.
    float acc[BATCHES][4], top[BATCHES][2], sum[BATCHES][2];
    #pragma unroll
    for (int b = 0; b < BATCHES; ++b) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[b][i] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 2; ++e) { top[b][e] = -3.4e38f; sum[b][e] = 0.0f; }
    }
    const float scale = 1.0f / sqrtf((float)HD), none = __int_as_float(0xff800000);
    for (int p0 = from; p0 < to; p0 += 128) {
        __syncthreads();
        // Positions past the end read the first one, and get no share.
        if (id < 128) row_of[id] = ((p0 + id < to ? p0 + id : p0) % room) * NKV + kh;
        __syncthreads();
        float s[BATCHES][4];
        {
            unsigned int a[BLOCKS][4];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const size_t row = row_of[16 * warp + g + 8 * r];
                const unsigned short* k = ks + row * HD;
                const unsigned char* k8 = row8(ks, row);
                #pragma unroll
                for (int c = 0; c < 2 * BLOCKS; ++c) {
                    const int d = 8 * c + 2 * qq;
                    if (EIGHT) a[c >> 1][(c & 1) * 2 + r] = d < HD ? half2(value8(k8, d), d + 1 < HD ? value8(k8, d + 1) : 0.0f) : 0;
                    else a[c >> 1][(c & 1) * 2 + r] = d + 1 < HD ? *(const unsigned int*)(k + d) : d < HD ? k[d] : 0;
                }
            }
            #pragma unroll
            for (int b = 0; b < BATCHES; ++b) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) s[b][i] = 0.0f;
                const int u = 8 * b + g;
                #pragma unroll
                for (int c = 0; c < BLOCKS; ++c) {
                    const unsigned int x[2] = {sq[u][(8 * c + qq) ^ TURN(u)], sq[u][(8 * c + 4 + qq) ^ TURN(u)]};
                    mma16(s[b], a[c], x);
                }
            }
        }
        // The position bias depends on the token and not on the head, so its curves are read once for all heads.
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int p = p0 + 16 * warp + g + 8 * r;
            #pragma unroll
            for (int j = 0; j < AT / 4; ++j) {
                const int t = (j >> 1) * 8 + 2 * qq + (j & 1), pos = pos0 + t0 + t, back = pos - p;
                const bool sees = p < to && back >= 0 && t0 + t < n && !(window && back >= window);
                float bias[GROUP_OF];
                #pragma unroll
                for (int h = 0; h < GROUP_OF; ++h) bias[h] = 0.0f;
                if (sees && back < extent) {
                    const float* c = curves + (size_t)back * REL;
                    #pragma unroll
                    for (int i = 0; i < REL; ++i) {
                        const float v = c[i];
                        #pragma unroll
                        for (int h = 0; h < GROUP_OF; ++h) bias[h] += sr[h * AT + t][i] * v;
                    }
                }
                #pragma unroll
                for (int h = 0; h < GROUP_OF; ++h) {
                    float& v = s[h * (AT / 8) + (j >> 1)][2 * r + (j & 1)];
                    v = sees ? v * scale + bias[h] : none;
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < BATCHES; ++b)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float m = fmaxf(s[b][e], s[b][2 + e]);
                #pragma unroll
                for (int o = 16; o > 2; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                if (g == 0) red[warp][8 * b + 2 * qq + e] = m;
            }
        __syncthreads();
        float add[BATCHES][2];
        #pragma unroll
        for (int b = 0; b < BATCHES; ++b)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int u = 8 * b + 2 * qq + e;
                float m = top[b][e];
                #pragma unroll
                for (int w = 0; w < 8; ++w) m = fmaxf(m, red[w][u]);
                const float f = expf(top[b][e] - m);
                top[b][e] = m; sum[b][e] *= f; acc[b][e] *= f; acc[b][2 + e] *= f;
                float all = 0.0f;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float share = expf(s[b][2 * r + e] - m);
                    const int at = 16 * warp + g + 8 * r;
                    ((unsigned short*)&sp[u][(at >> 1) ^ TURN(u)])[at & 1] = float_to_half(share * SHARE_UP);
                    all += share;
                }
                #pragma unroll
                for (int o = 16; o > 2; o >>= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
                add[b][e] = all;
            }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < BATCHES; ++b)
            #pragma unroll
            for (int e = 0; e < 2; ++e) if (g == 0) red[warp][8 * b + 2 * qq + e] = add[b][e];
        if (16 * warp < HD) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                unsigned int a[4];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int at = 16 * c + 8 * i + 2 * qq, d = 16 * warp + g;
                    if (EIGHT) {
                        const unsigned char *v = row8(vs, row_of[at]), *w = row8(vs, row_of[at + 1]);
                        a[2 * i] = d < HD ? half2(value8(v, d), value8(w, d)) : 0;
                        a[2 * i + 1] = d + 8 < HD ? half2(value8(v, d + 8), value8(w, d + 8)) : 0;
                        continue;
                    }
                    const unsigned short *v = vs + (size_t)row_of[at] * HD + d, *w = vs + (size_t)row_of[at + 1] * HD + d;
                    a[2 * i] = d < HD ? v[0] | ((unsigned int)w[0] << 16) : 0;
                    a[2 * i + 1] = d + 8 < HD ? v[8] | ((unsigned int)w[8] << 16) : 0;
                }
                #pragma unroll
                for (int b = 0; b < BATCHES; ++b) {
                    const int u = 8 * b + g;
                    const unsigned int x[2] = {sp[u][(8 * c + qq) ^ TURN(u)], sp[u][(8 * c + 4 + qq) ^ TURN(u)]};
                    mma16(acc[b], a, x);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < BATCHES; ++b)
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum[b][e] += red[w][8 * b + 2 * qq + e];
    }
    #pragma unroll
    for (int b = 0; b < BATCHES; ++b)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int u = 8 * b + 2 * qq + e, t = t0 + u % AT;
            if (t >= n) continue;
            const size_t h = ((size_t)z * n + t) * NH + kh * GROUP_OF + u / AT;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int d = 16 * warp + g + 8 * r;
                if (d < HD) parts[h * HD + d] = acc[b][2 * r + e] * (1.0f / SHARE_UP);
            }
            if (warp == 0 && g == 0) { tops[h * 2] = top[b][e]; tops[h * 2 + 1] = sum[b][e]; }
        }
    #undef TURN
}
#define TILES(name, eight, at) extern "C" __global__ __launch_bounds__(256, 2) void name(ATTEND_ARGS) { attend_tiles<eight, at>(q, rel, curves, ks, vs, parts, tops, pos0, n, room, window, extent, splits); }
TILES(attend_few, false, 8)
TILES(attend_few8, true, 8)
TILES(attend_many, false, 16)
TILES(attend_many8, true, 16)
"#;

/// Guessing ahead (see `drafts`).
pub(super) const GUESS: &str = r#"
// guess_fuse: adds up 4 states with each of 4 rows of weights, and norms the sums. y holds all tokens of the first row.
extern "C" __global__ void guess_fuse(const States states, const States norms, const float* __restrict__ share, float* __restrict__ y, int n, float eps) {
    __shared__ float red[8];
    const int q = blockIdx.x, t = blockIdx.y;
    ADDR w = 0;
    PICK(w, norms.at, 4, q)
    #define FUSED(i) (share[4 * q] * ((const float*)states.at[0])[i] + share[4 * q + 1] * ((const float*)states.at[1])[i] \
                    + share[4 * q + 2] * ((const float*)states.at[2])[i] + share[4 * q + 3] * ((const float*)states.at[3])[i])
    const size_t row = (size_t)t * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) { const float v = FUSED(row + i); ss += v * v; }
    const float inv = 1.0f / sqrtf(block_sum(ss, red) / H + eps);
    for (int i = threadIdx.x; i < H; i += 256) y[((size_t)q * n + t) * H + i] = FUSED(row + i) * inv * ((const float*)w)[i];
}

// guess_heads: norms each head and turns it by its position, if it has weights for that. Results go to a cache of `room`
// rows as 16-bit numbers, or back in place. One block per head and token, for up to 6 inputs (z).
#define MOST_TURNS 6
struct Turns { ADDR x[MOST_TURNS], w[MOST_TURNS], cache[MOST_TURNS]; int heads[MOST_TURNS], room[MOST_TURNS]; };
extern "C" __global__ void guess_heads(const Turns all, const float* __restrict__ speed, int pos0, float eps) {
    __shared__ float red[8], s[HD];
    ADDR xs = 0, ws = 0, cs = 0;
    int heads = 0, room = 0;
    PICK(xs, all.x, MOST_TURNS, blockIdx.z) PICK(ws, all.w, MOST_TURNS, blockIdx.z) PICK(cs, all.cache, MOST_TURNS, blockIdx.z)
    PICK(heads, all.heads, MOST_TURNS, blockIdx.z) PICK(room, all.room, MOST_TURNS, blockIdx.z)
    const int h = blockIdx.x, t = blockIdx.y, pos = pos0 + t, i = threadIdx.x, half = HD / 2;
    if (h >= heads) return;
    float* x = (float*)xs + ((size_t)t * heads + h) * HD;
    const float* w = (const float*)ws;
    const float v = i < HD ? x[i] : 0.0f;
    const float f = 1.0f / sqrtf(block_sum(v * v, red) / HD + eps);
    if (i < HD) s[i] = w ? v * f * w[i] : v;
    __syncthreads();
    if (i >= HD) return;
    float o = s[i];
    if (w) {
        const float a = pos * speed[i % half];
        o = i < half ? s[i] * cosf(a) - s[i + half] * sinf(a) : s[i] * cosf(a) + s[i - half] * sinf(a);
    }
    if (cs) ((unsigned short*)cs)[((size_t)(pos % room) * heads + h) * HD + i] = float_to_half(o);
    else x[i] = o;
}
// guess_attend: `attend` where all tokens see all the positions first..end.
extern "C" __global__ void guess_attend(const float* __restrict__ q, const unsigned short* __restrict__ ks, const unsigned short* __restrict__ vs,
                                        float* __restrict__ parts, float* __restrict__ tops, int first, int end, int n, int room, int splits) {
    attend_range(q, ks, vs, parts, tops, first, end, n, room, splits);
}
extern "C" __global__ void guess_act(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) gate[i] *= sigmoid(gate[i]) * up[i];
}
// guess_step: x holds a gate, a new state and an output, of `size` values each.
extern "C" __global__ void guess_step(const float* __restrict__ x, float* __restrict__ state, float* __restrict__ out, int size) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= size) return;
    const float g = sigmoid(x[i]);
    state[i] = g * state[i] + (1.0f - g) * tanhf(x[size + i]);
    out[i] = tanhf(x[2 * size + i]);
}
// guess_best: caps the scores, and leaves for each block the best one, its place and the sum of exp(score - most).
extern "C" __global__ void guess_best(const float* __restrict__ y, float* __restrict__ best, int n, float most) {
    __shared__ float tops[256], sums[256];
    __shared__ int places[256];
    float top = -3.4e38f, sum = 0.0f;
    int place = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float v = cap(y[i], most);
        if (v > top) { top = v; place = i; }
        sum += expf(v - most);
    }
    tops[threadIdx.x] = top; sums[threadIdx.x] = sum; places[threadIdx.x] = place;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 256; ++i) {
        sum += sums[i];
        if (tops[i] > top) { top = tops[i]; place = places[i]; }
    }
    best[3 * blockIdx.x] = top; best[3 * blockIdx.x + 1] = __int_as_float(place); best[3 * blockIdx.x + 2] = sum;
}
"#;
