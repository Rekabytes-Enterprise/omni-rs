//! Qwen4 on the GPU. Everything but the experts that miss VRAM runs there, and
//! the residual streams stay there between layers.
//!
//! Follows `crate::reference`, which the tests compare each part with. Attention
//! reads every cached token up to Qwen4's budget of 2,048, and the best-scoring
//! blocks of 4 tokens from there on.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};

use super::{cuda_err, DevTensor, DnInputs, Gpu, Loc, WType, FREE};
use crate::config::{LayerKind, ModelConfig};
use crate::gguf::GgufFile;
use crate::model::{experts_cpu, top_experts, Accel, Parked};
use crate::persist::{R, W};
use crate::ops::{row_to_f32, sigmoid};
use crate::qwen4::{bf16_to_q8_0, check_tensors, ngram_rows, NgramConfig, Qwen4Config};
use crate::reference::Rows;

/// Compiled together with the kernels in cuda.rs, whose helpers they use.
/// n = tokens, S = residual streams, D = hidden size.
pub(super) const KERNELS: &str = r#"
__device__ __forceinline__ unsigned short float_to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
// Sum over a block of 256 threads. `red` is shared.
__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += red[i];
    __syncthreads();
    return s;
}
// ---- Products with many inputs. y[token][row] = sum over c of w[row][c] x[token][c].
// One block computes a tile of up to 128 rows x 128 tokens. It walks the columns
// 32 at a time: expands that part of w and x into shared memory once, then each
// thread multiplies 8 rows by 8 tokens from there.
struct Tile {
    unsigned long long w;    // the tile's first row of weights
    unsigned long long x;    // inputs, one row of `cols` values per token
    unsigned long long tok;  // which input rows to use, or 0 for the first n
    unsigned long long y;    // the output of token 0, first row
    int rows, n, cols, stride;  // stride: values from one token to the next in y
    int type;                // 0 = f32, 1 = Q4_K, 3 = Q8_0, 4 = f16
    int relu4;               // y[token] = sum of max(0, .) over 4 inputs each
};
#define GK 32
#define GT 128
// 16 weights of a row, from column c.
__device__ __forceinline__ void weights16(const unsigned char* w, int row, int cols, int c, int type, float* out) {
    if (type == 3) {
        const unsigned char* b = w + ((size_t)row * (cols >> 5) + (c >> 5)) * 34;
        float d = half_to_float(*(const unsigned short*)b);
        const unsigned short* q = (const unsigned short*)(b + 2 + (c & 31));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned short v = q[i];
            out[2 * i] = d * (float)(signed char)(v & 0xff);
            out[2 * i + 1] = d * (float)(signed char)(v >> 8);
        }
    } else if (type == 1) {
        const unsigned char* b = w + ((size_t)row * (cols >> 8) + (c >> 8)) * 144;
        int v = c & 255, j = v >> 5;
        uint4 head = *(const uint4*)b;
        const unsigned int hw[4] = {head.x, head.y, head.z, head.w};
        #define SC(i) ((hw[1 + ((i) >> 2)] >> (8 * ((i) & 3))) & 0xffu)
        int s, m;
        if (j < 4) { s = SC(j) & 63; m = SC(j + 4) & 63; }
        else { s = (SC(j + 4) & 15) | ((SC(j - 4) >> 6) << 4); m = (SC(j + 4) >> 4) | ((SC(j) >> 6) << 4); }
        #undef SC
        float ds = half_to_float((unsigned short)(hw[0] & 0xffff)) * s, dm = half_to_float((unsigned short)(hw[0] >> 16)) * m;
        uint4 q = *(const uint4*)(b + 16 + 32 * (v >> 6) + (v & 31));
        const unsigned int qw[4] = {q.x, q.y, q.z, q.w};
        int shift = (v & 32) ? 4 : 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = ds * (float)((qw[i >> 2] >> (8 * (i & 3) + shift)) & 15u) - dm;
    } else if (type == 4) {
        const unsigned short* h = (const unsigned short*)w + (size_t)row * cols + c;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = half_to_float(h[i]);
    } else {
        const float4* f = (const float4*)((const float*)w + (size_t)row * cols + c);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float4 a = f[i]; out[4 * i] = a.x; out[4 * i + 1] = a.y; out[4 * i + 2] = a.z; out[4 * i + 3] = a.w; }
    }
}
extern "C" __global__ void gemm(const Tile* __restrict__ tiles) {
    const Tile t = tiles[blockIdx.x];
    __shared__ __align__(16) float sw[GK][GT], sx[GK][GT];
    const int id = threadIdx.x, line = id >> 1, half = (id & 1) * 16;
    const int g = (id >> 4) * 8, r = (id & 15) * 8;  // this thread's first token and row
    const unsigned char* w = (const unsigned char*)t.w;
    const float* x = nullptr;
    if (line < t.n) x = (const float*)t.x + (size_t)(t.tok ? ((const int*)t.tok)[line] : line) * t.cols;
    const bool work = g < t.n && r < t.rows;
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    for (int c = 0; c < t.cols; c += GK) {
        float v[16];
        if (line < t.rows) {
            weights16(w, line, t.cols, c + half, t.type, v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) sw[half + i][line] = v[i];
        }
        if (x) {
            const float4* f = (const float4*)(x + c + half);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 a = f[i];
                sx[half + 4 * i][line] = a.x; sx[half + 4 * i + 1][line] = a.y;
                sx[half + 4 * i + 2][line] = a.z; sx[half + 4 * i + 3][line] = a.w;
            }
        }
        __syncthreads();
        if (work) {
            #pragma unroll 4
            for (int k = 0; k < GK; ++k) {
                const float4 a0 = *(const float4*)&sw[k][r], a1 = *(const float4*)&sw[k][r + 4];
                const float4 b0 = *(const float4*)&sx[k][g], b1 = *(const float4*)&sx[k][g + 4];
                const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] += a[i] * b[j];
            }
        }
        __syncthreads();
    }
    if (!work) return;
    float* y = (float*)t.y;
    if (t.relu4) {
        #pragma unroll
        for (int q = 0; q < 2; ++q)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                if (g + 4 * q < t.n && r + i < t.rows) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) s += fmaxf(acc[i][4 * q + j], 0.0f);
                    y[(size_t)(g / 4 + q) * t.stride + r + i] = s;
                }
        return;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (g + j < t.n && r + i < t.rows) y[(size_t)(g + j) * t.stride + r + i] = acc[i][j];
}
// ---- Hyper-connections.
// hc_split: in is [n][rank + inject]. low = silu(in / S) for the first `rank`
// values, share = 2 sigmoid(in / S) for the other `inject`.
extern "C" __global__ void hc_split(const float* __restrict__ in, float* __restrict__ low, float* __restrict__ share,
                                    int rank, int inject, float streams) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= rank + inject) return;
    float v = in[(size_t)t * (rank + inject) + i] / streams;
    if (i < rank) low[(size_t)t * rank + i] = v * sigmoidf(v);
    else share[(size_t)t * inject + i - rank] = 2.0f * sigmoidf(v);
}
// hc_mix: mean over the streams of normed * sigmoid(gate); both are [n][S][D].
extern "C" __global__ void hc_mix(const float* __restrict__ normed, const float* __restrict__ gate,
                                  float* __restrict__ out, int streams, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    size_t at = (size_t)t * streams * hidden + i;
    float s = 0.0f;
    for (int k = 0; k < streams; ++k, at += hidden) s += normed[at] * sigmoidf(gate[at]);
    out[(size_t)t * hidden + i] = s / (float)streams;
}
// hc_combine: x[t][s] += share[t][s] * y[t].
extern "C" __global__ void hc_combine(float* __restrict__ x, const float* __restrict__ y,
                                      const float* __restrict__ share, int streams, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    float v = y[(size_t)t * hidden + i];
    float* xt = x + (size_t)t * streams * hidden + i;
    for (int k = 0; k < streams; ++k) xt[(size_t)k * hidden] += share[(size_t)t * streams + k] * v;
}
// ---- Attention with heads of 256 values, one block per (head, token).
// head_norm_rope: RMSNorm, then rotation of the first 2 * half values.
// `stride`: values from one head to the next in x.
extern "C" __global__ void head_norm_rope(const float* __restrict__ x, const float* __restrict__ w,
                                          const float* __restrict__ freqs, float* __restrict__ out,
                                          int heads, int stride, int half, int pos0, float eps, int HD) {
    __shared__ float red[8], v[256];
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float a = d < HD ? x[((size_t)t * heads + h) * stride + d] : 0.0f;
    float inv = 1.0f / sqrtf(block_sum256(a * a, red) / (float)HD + eps);
    if (d < HD) v[d] = a * inv * w[d];
    __syncthreads();
    if (d >= HD) return;
    float o = v[d];
    if (d < 2 * half) {
        float s, c;
        sincosf((float)(pos0 + t) * freqs[d < half ? d : d - half], &s, &c);
        o = d < half ? v[d] * c - v[d + half] * s : v[d] * c + v[d - half] * s;
    }
    out[((size_t)t * heads + h) * HD + d] = o;
}
// kv_store: writes keys (z = 0) and values (z = 1), both [n][nkv][256], into
// their pages. One warp per 32 values, which share a scale of max|x| / 127.
extern "C" __global__ void kv_store(const float* __restrict__ k, const float* __restrict__ v,
                                    unsigned char* const* __restrict__ pages, int nkv, int pos0) {
    const int HD = 256;
    int h = blockIdx.x, t = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
    float a = (z ? v : k)[((size_t)t * nkv + h) * HD + d];
    unsigned short scale = float_to_half(warp_max(fabsf(a)) / 127.0f);
    float df = half_to_float(scale);
    float inv = df > 0.0f ? 1.0f / df : 0.0f;
    float q = fminf(fmaxf(roundf(a * inv), -127.0f), 127.0f);
    int pos = pos0 + t;
    unsigned char* page = pages[pos / KV_PAGE];
    size_t row = (size_t)(pos % KV_PAGE) * nkv + h, all = (size_t)KV_PAGE * nkv;
    ((signed char*)page)[(z * all + row) * HD + d] = (signed char)(int)q;
    if ((d & 31) == 0) ((unsigned short*)(page + 2 * all * HD))[(z * all + row) * 8 + (d >> 5)] = scale;
}
extern "C" __global__ void attn_gqa_paged(const float* __restrict__ q, const unsigned char* const* __restrict__ pages,
                                          float* __restrict__ part_o, float* __restrict__ part_ml, int pos0, int nh,
                                          int nkv, float scale, int per_split) {
    attn_gqa_body<true, true>(q, pages, nullptr, nullptr, nullptr, part_o, part_ml, pos0, nh, nkv, scale, per_split);
}
// The same, over picked blocks: `picked` lists up to `budget` for each token.
extern "C" __global__ void attn_gqa_picked(const float* __restrict__ q, unsigned char* const* __restrict__ pages,
                                           float* __restrict__ part_o, float* __restrict__ part_ml, int pos0, int nh,
                                           int nkv, float scale, int per_split, const int* __restrict__ picked, int budget) {
    attn_gqa_body<true, true, true>(q, pages, nullptr, nullptr, nullptr, part_o, part_ml, pos0, nh, nkv, scale, per_split, picked, budget);
}
// attn_gate: o[t][h] *= sigmoid(gate). qg is [n][nh][query, gate].
extern "C" __global__ void attn_gate(float* __restrict__ o, const float* __restrict__ qg, int nh) {
    const int HD = 256;
    size_t at = (size_t)blockIdx.y * nh + blockIdx.x;
    o[at * HD + threadIdx.x] *= sigmoidf(qg[at * 2 * HD + HD + threadIdx.x]);
}
// ---- Sparse attention: which blocks of 4 tokens a token reads.
// A page holds its blocks' keys as f16 after the 8-bit keys, values and scales.
__device__ __forceinline__ unsigned short* block_keys(unsigned char* page, int nkv) {
    return (unsigned short*)(page + (size_t)2 * KV_PAGE * nkv * (256 + 16));
}
// qsa_pool: the key of each finished block. The average of its 4 raw keys,
// normed, then rotated to its first position, `first` + 4 * block.
extern "C" __global__ void qsa_pool(const float* __restrict__ raw, const float* __restrict__ w,
                                    const float* __restrict__ freqs, unsigned char* const* __restrict__ pages,
                                    int dim, int nkv, int half, int first, float eps) {
    __shared__ float red[8], v[256];
    int b = blockIdx.x, d = threadIdx.x, pos = first + 4 * b;
    float a = 0.0f;
    if (d < dim)
        #pragma unroll
        for (int i = 0; i < 4; ++i) a += raw[((size_t)b * 4 + i) * dim + d] * 0.25f;
    float inv = 1.0f / sqrtf(block_sum256(a * a, red) / (float)dim + eps);
    if (d < dim) v[d] = a * inv * w[d];
    __syncthreads();
    if (d >= dim) return;
    float o = v[d];
    if (d < 2 * half) {
        float s, c;
        sincosf((float)pos * freqs[d < half ? d : d - half], &s, &c);
        o = d < half ? v[d] * c - v[d + half] * s : v[d] * c + v[d - half] * s;
    }
    block_keys(pages[pos / KV_PAGE], nkv)[(size_t)(pos % KV_PAGE / 4) * dim + d] = float_to_half(o);
}
// qsa_pick: the `budget` best-scoring blocks of each token, in text order. On a
// tie the earlier block wins. scores: [n][stride], none negative, so their bits
// sort like integers. Finds the last score that gets in, 8 bits at a time.
extern "C" __global__ void qsa_pick(const unsigned int* __restrict__ scores, int* __restrict__ picked,
                                    int stride, int budget, int pos0) {
    __shared__ unsigned int hist[256], more[256], same[256], at[2];
    int t = blockIdx.x, d = threadIdx.x, done = (pos0 + t + 1) / 4;
    int* out = picked + (size_t)t * budget;
    if (done <= budget) {
        for (int i = d; i < done; i += 256) out[i] = i;
        return;
    }
    const unsigned int* s = scores + (size_t)t * stride;
    if (d == 0) { at[0] = 0; at[1] = budget; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[d] = 0;
        __syncthreads();
        const unsigned int top = at[0];
        for (int i = d; i < done; i += 256) {
            unsigned int v = s[i];
            if (shift == 24 || (v >> (shift + 8)) == top) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        if (d == 0) {
            int b = 255;
            unsigned int left = at[1];
            while (b > 0 && hist[b] < left) left -= hist[b--];
            at[0] = (top << 8) | b;
            at[1] = left;
        }
        __syncthreads();
    }
    // Each thread takes a range of blocks: all above the last score, and the
    // first at[1] of those equal to it.
    const unsigned int last = at[0];
    const int per = (done + 255) / 256, from = d * per, to = min(done, from + per);
    unsigned int m = 0, e = 0;
    for (int i = from; i < to; ++i) { m += s[i] > last; e += s[i] == last; }
    more[d] = m; same[d] = e;
    __syncthreads();
    if (d == 0) {
        unsigned int o = 0, left = at[1];
        for (int i = 0; i < 256; ++i) {
            unsigned int take = min(same[i], left), all = more[i] + take;
            left -= take; more[i] = o; same[i] = take; o += all;
        }
    }
    __syncthreads();
    unsigned int o = more[d], take = same[d];
    for (int i = from; i < to; ++i) {
        if (s[i] > last) out[o++] = i;
        else if (s[i] == last && take) { out[o++] = i; --take; }
    }
}
// ---- N-gram embedding.
// ple_gate: one block per (stream, token). m = key . query / sqrt(D), and
// out = value * sigmoid(sign(m) sqrt(max(|m|, 1e-6))). key and query are [n][S][D].
extern "C" __global__ void ple_gate(const float* __restrict__ key, const float* __restrict__ query,
                                    const float* __restrict__ value, float* __restrict__ out, int streams, int hidden) {
    __shared__ float red[8];
    int s = blockIdx.x, t = blockIdx.y;
    size_t at = ((size_t)t * streams + s) * hidden;
    float m = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) m += key[at + i] * query[at + i];
    m = block_sum256(m, red) / sqrtf((float)hidden);
    if (m != 0.0f) m = copysignf(sqrtf(fmaxf(fabsf(m), 1e-6f)), m);
    float w = sigmoidf(m);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[at + i] = w * value[(size_t)t * hidden + i];
}
// ple_conv: x += gated + silu(conv(normed)). A depthwise convolution over tokens
// t-9, t-6, t-3 and t; `past` keeps the last 9 inputs, oldest first.
extern "C" __global__ void ple_conv(const float* __restrict__ gated, const float* __restrict__ normed,
                                    const float* __restrict__ w, float* __restrict__ past, float* __restrict__ x,
                                    int wide, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= wide) return;
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = past[(size_t)i * wide + c];
    const float* wc = w + (size_t)c * 4;
    for (int t = 0; t < n; ++t) {
        size_t at = (size_t)t * wide + c;
        float v = normed[at];
        float s = wc[0] * h[0] + wc[1] * h[3] + wc[2] * h[6] + wc[3] * v;
        x[at] += gated[at] + s * sigmoidf(s);
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = v;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) past[(size_t)i * wide + c] = h[i];
}
// moe_sum: out[t] = cpu[t] + the outputs of token t's jobs, which are
// order[start[t]..start[t + 1]].
extern "C" __global__ void moe_sum(const float* __restrict__ cpu, const float* __restrict__ ys,
                                   const int* __restrict__ order, const int* __restrict__ start,
                                   float* __restrict__ out, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    float s = cpu[(size_t)t * hidden + i];
    for (int k = start[t]; k < start[t + 1]; ++k) s += ys[(size_t)order[k] * hidden + i];
    out[(size_t)t * hidden + i] = s;
}
// moe_act: g = silu(g) * u.
extern "C" __global__ void moe_act(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = g[i] * sigmoidf(g[i]) * u[i];
}
// moe_add: adds token touched[y]'s job outputs, order[start[y]..start[y + 1]], times
// their weights, to its row of `out`.
extern "C" __global__ void moe_add(const float* __restrict__ ys, const float* __restrict__ weights,
                                   const int* __restrict__ order, const int* __restrict__ start,
                                   const int* __restrict__ touched, float* __restrict__ out, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    float s = 0.0f;
    for (int k = start[t]; k < start[t + 1]; ++k) s += weights[order[k]] * ys[(size_t)order[k] * hidden + i];
    out[(size_t)touched[t] * hidden + i] += s;
}
"#;

/// Tokens in one page of the KV cache (KV_PAGE in the kernels). At 2 KV heads a
/// page takes 1.77 MB, exactly one Q4_K expert, so either can use the other's room.
const PAGE_TOKENS: usize = 1536;
const HEAD: usize = 256;
/// Tokens from which the batched matrix kernel is used.
const GEMM_FROM: usize = 24;
/// VRAM left for the buffers of a pass.
const SCRATCH: u64 = 250_000_000;
/// Tokens that DeltaNet, attention and the residual streams take at once.
const MAX_BATCH: usize = 512;
/// Tokens run through the model at once. Longer texts are read group by group.
pub const GROUP: usize = 4096;
/// Tokens from which every expert runs on the GPU. With fewer, copying the
/// experts that aren't in VRAM takes longer than running them on the CPU.
const GROUP_FROM: usize = 64;
/// Expert inputs (one token for one expert) computed at once.
const JOBS: usize = 2048;
/// Experts copied to VRAM at once. There is room for two such rounds, so one
/// can be copied while the other runs.
const ROUND: usize = 8;
/// Experts per layer that must still fit beside the longest text.
const LEAST_EXPERTS: usize = 16;

fn grid(x: usize, y: usize, z: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (x as u32, y as u32, z as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

struct Kernels {
    gemm: CudaFunction,
    hc_split: CudaFunction,
    hc_mix: CudaFunction,
    hc_combine: CudaFunction,
    head_norm_rope: CudaFunction,
    kv_store: CudaFunction,
    attn_gqa_paged: CudaFunction,
    attn_gqa_picked: CudaFunction,
    qsa_pool: CudaFunction,
    qsa_pick: CudaFunction,
    attn_gate: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    moe_sum: CudaFunction,
    moe_act: CudaFunction,
    moe_add: CudaFunction,
}

/// Rows and tokens in one tile of the `gemm` kernel.
const TILE: usize = 128;

/// One block's work in the `gemm` kernel. Addresses are in VRAM.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Tile {
    w: u64,
    x: u64,
    tok: u64,
    y: u64,
    rows: i32,
    n: i32,
    cols: i32,
    stride: i32,
    ty: i32,
    relu4: i32,
}

// SAFETY: plain numbers in C layout, the same as the kernel's struct.
unsafe impl cudarc::driver::DeviceRepr for Tile {}

/// A matrix as the kernels see it: type code and bytes per row.
fn layout(ty: WType, cols: usize) -> Result<(i32, usize)> {
    Ok(match ty {
        WType::F32 => (0, cols * 4),
        WType::Q4K => (1, cols / 256 * 144),
        WType::Q8 => (3, cols / 32 * 34),
        WType::Q6K => bail!("the batched kernel doesn't read Q6_K"),
    })
}

/// Room for one page of a KV cache.
enum Page {
    Own(CudaSlice<u8>),
    /// A slot of the expert cache: (layer, slot) and its address.
    Lent((usize, usize), u64),
}

/// One attention layer's 8-bit KV cache. Pages are added as the text grows.
#[derive(Default)]
struct PagedKv {
    pages: Vec<Page>,
    /// The pages' addresses, for the kernels.
    table: Option<CudaSlice<u64>>,
    /// Raw block keys of the unfinished block's tokens, up to 3 of them.
    open: Option<CudaSlice<f32>>,
}

impl Page {
    fn at(&self, gpu: &Gpu) -> u64 {
        match self {
            Page::Own(p) => p.device_ptr(&gpu.stream).0,
            Page::Lent(_, at) => *at,
        }
    }

    fn read(&self, gpu: &Gpu, bytes: usize) -> Result<Vec<u8>> {
        let s = &gpu.stream;
        match self {
            Page::Own(p) => s.clone_dtoh(p).map_err(cuda_err("copying a KV page to RAM")),
            Page::Lent((layer, slot), _) => {
                let ec = gpu.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
                let ec = ec.as_ref().context("the expert cache was never enabled")?;
                let from = (layer * ec.slots + slot) * ec.slot_bytes;
                s.clone_dtoh(&ec.arena.slice(from..from + bytes)).map_err(cuda_err("copying a KV page to RAM"))
            }
        }
    }

    fn write(&mut self, gpu: &Gpu, from: &[u8]) -> Result<()> {
        let s = &gpu.stream;
        match self {
            Page::Own(p) => s.memcpy_htod(from, p),
            Page::Lent((layer, slot), _) => {
                let mut ec = gpu.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
                let ec = ec.as_mut().context("the expert cache was never enabled")?;
                let to = (*layer * ec.slots + *slot) * ec.slot_bytes;
                ensure!(from.len() <= ec.slot_bytes, "a KV page of {} bytes doesn't fit an expert slot", from.len());
                s.memcpy_htod(from, &mut ec.arena.slice_mut(to..to + from.len()))
            }
        }
        .map_err(cuda_err("copying a KV page to VRAM"))
    }
}

/// Rows of the n-gram table, read from the disk ahead of their use. Rows used
/// lately stay in RAM, in two generations: when `new` is full it replaces `old`.
struct NgramTable {
    file: &'static GgufFile,
    new: HashMap<u64, Box<[u8]>>,
    old: HashMap<u64, Box<[u8]>>,
    /// Rows per generation.
    room: usize,
    row_bytes: usize,
    offset: usize,
    reads: u64,
    hits: u64,
}

const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

impl NgramTable {
    fn new(file: &'static GgufFile, room: usize) -> Result<Self> {
        let (t, d) = file.tensor_data(NGRAM_TABLE)?;
        let offset = file.tensor_offset(NGRAM_TABLE)?;
        file.expect_random_reads(offset, d.len());
        Ok(Self { file, new: HashMap::new(), old: HashMap::new(), room, row_bytes: d.len() / t.rows() as usize, offset, reads: 0, hits: 0 })
    }

    fn at(&self, row: u64) -> usize {
        self.offset + row as usize * self.row_bytes
    }

    /// Starts reading the rows that aren't in RAM.
    fn prefetch(&self, rows: &[u64]) {
        for r in rows.iter().filter(|r| !self.new.contains_key(r) && !self.old.contains_key(r)) {
            self.file.prefetch(self.at(*r), self.row_bytes);
        }
    }

    fn get(&mut self, rows: &[u64]) -> Result<Rows> {
        let (t, d) = self.file.tensor_data(NGRAM_TABLE)?;
        let mut out = Rows::zeros(rows.len(), t.cols() as usize);
        for (&r, o) in rows.iter().zip(out.data.chunks_exact_mut(t.cols() as usize)) {
            ensure!(r < t.rows(), "{NGRAM_TABLE} has {} rows, no row {r}", t.rows());
            if !self.new.contains_key(&r) {
                let bytes = match self.old.remove(&r) {
                    Some(b) => {
                        self.hits += 1;
                        b
                    }
                    None => {
                        self.reads += 1;
                        let i = r as usize * self.row_bytes;
                        let b: Box<[u8]> = d[i..i + self.row_bytes].into();
                        self.file.release_around(self.at(r), self.row_bytes);
                        b
                    }
                };
                if self.new.len() >= self.room {
                    self.old = std::mem::take(&mut self.new);
                }
                self.new.insert(r, bytes);
            } else {
                self.hits += 1;
            }
            row_to_f32(t.ty, &self.new[&r], o.len(), 0, o)?;
        }
        Ok(out)
    }
}

struct Ngram {
    cfg: NgramConfig,
    table: NgramTable,
    /// The last inputs of the convolution.
    past: CudaSlice<f32>,
    /// Time spent waiting for rows.
    wait: Duration,
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// VRAM to use, in bytes.
    pub vram: u64,
    /// Longest text, in tokens.
    pub context: usize,
    /// Experts kept in VRAM per layer; `None` takes what fits.
    pub experts: Option<usize>,
    /// Measure the time of each part. Slower: it waits for the GPU after each.
    pub profile: bool,
}

pub struct Qwen4Gpu {
    gpu: Gpu,
    file: &'static GgufFile,
    pub cfg: ModelConfig,
    q: Qwen4Config,
    k: Kernels,
    kv: HashMap<usize, PagedKv>,
    /// Rotations per position, for each pair of values.
    freqs: CudaSlice<f32>,
    ngram: Option<Ngram>,
    /// The last tokens, as many as the longest n-gram looks back.
    recent: Vec<u32>,
    /// Weights of each layer's shared expert gate.
    shared_gates: Vec<Vec<f32>>,
    /// Room for two rounds of experts that are in VRAM for one call only.
    ring: Mutex<[CudaSlice<u8>; 2]>,
    pos: usize,
    context: usize,
    /// KV pages take slots of the expert cache.
    share: bool,
    pub experts_per_layer: usize,
    profile: bool,
    times: Vec<(&'static str, Duration)>,
    since: Instant,
    /// Least free VRAM seen, in bytes. Watched inside layers when profiling.
    least_free: std::cell::Cell<usize>,
}

impl Qwen4Gpu {
    pub fn new(file: &'static GgufFile, o: Options) -> Result<Self> {
        let cfg = ModelConfig::from_header(&file.header)?;
        let q = cfg.qwen4.clone().with_context(|| format!("not a Qwen4 model: {:?}", cfg.arch))?;
        check_tensors(&file.header, &cfg, &q)?;
        let d = cfg.ssm_state;
        ensure!(cfg.hidden.is_multiple_of(256) && cfg.expert_ffn.is_multiple_of(256), "the GPU kernels need hidden and expert sizes in steps of 256, not {} and {}", cfg.hidden, cfg.expert_ffn);
        ensure!(cfg.head_dim == HEAD && cfg.value_dim == HEAD && cfg.n_head == 8 * cfg.n_head_kv, "the GPU attention kernel needs heads of 256 and 8 query heads per KV head");
        ensure!(cfg.ssm_inner == cfg.ssm_dt_rank * d && cfg.ssm_dt_rank.is_multiple_of(cfg.ssm_groups), "DeltaNet sizes don't fit: {} values, {} value heads, {} key heads", cfg.ssm_inner, cfg.ssm_dt_rank, cfg.ssm_groups);
        ensure!(cfg.rope_dims.is_multiple_of(2) && cfg.rope_dims <= HEAD, "RoPE over {} dims doesn't fit heads of {HEAD}", cfg.rope_dims);
        ensure!(o.context >= 1 && o.context <= cfg.context_length, "the model reads up to {} tokens, not {}", cfg.context_length, o.context);
        let (dim, sparse) = (q.indexer_head_dim, o.context > q.indexer_top_k);
        ensure!(q.indexer_block == 4 && q.indexer_heads == 4 && dim.is_multiple_of(32) && dim <= HEAD && cfg.rope_dims <= dim, "the GPU picks blocks of 4 tokens with 4 heads of up to {HEAD} values, not blocks of {} with {} heads of {dim}", q.indexer_block, q.indexer_heads);
        if let Some(g) = &q.ngram {
            ensure!(g.conv_kernel == 4 && g.size == 3, "the n-gram kernel is written for 4 taps, 3 tokens apart, not {} and {}", g.conv_kernel, g.size);
        }

        let merged = ["blk.0.hc_attn_down_inject.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"];
        ensure!(merged.iter().all(|n| file.header.tensor(n).is_some()), "the GPU reads files with merged matrices only, such as {}; `omni reference` reads this one", merged[0]);

        let mut gpu = Gpu::new(0)?;
        let f = |n: &str| gpu.module.load_function(n).map_err(cuda_err(format!("finding kernel {n}")));
        let k = Kernels {
            gemm: f("gemm")?,
            hc_split: f("hc_split")?,
            hc_mix: f("hc_mix")?,
            hc_combine: f("hc_combine")?,
            head_norm_rope: f("head_norm_rope")?,
            kv_store: f("kv_store")?,
            attn_gqa_paged: f("attn_gqa_paged")?,
            attn_gqa_picked: f("attn_gqa_picked")?,
            qsa_pool: f("qsa_pool")?,
            qsa_pick: f("qsa_pick")?,
            attn_gate: f("attn_gate")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            moe_sum: f("moe_sum")?,
            moe_act: f("moe_act")?,
            moe_add: f("moe_add")?,
        };
        let skip = |n: &str| n.contains("_exps.") || !sparse && n.contains(".indexer.") || n == "token_embd.weight" || n == NGRAM_TABLE;
        let in_main = |n: &str| n.strip_prefix("blk.").and_then(|r| r.split('.').next()).is_none_or(|i| i.parse::<usize>().is_ok_and(|i| i < cfg.n_layers));
        for t in file.header.tensors.iter().filter(|t| !skip(&t.name) && in_main(&t.name)) {
            upload(&mut gpu, file, &t.name)?;
            file.release(file.tensor_offset(&t.name)?, t.size_bytes()? as usize);
        }
        let kind = |k| (0..cfg.n_layers).filter(|&i| cfg.layer_kind(i) == k).collect::<Vec<_>>();
        gpu.enable_deltanet(&kind(LayerKind::DeltaNet), cfg.ssm_groups, cfg.ssm_dt_rank, d, d, cfg.ssm_conv_kernel, cfg.rms_eps, true, 0, true)?;
        let freqs: Vec<f32> = (0..cfg.rope_dims / 2).map(|i| 1.0 / cfg.rope_base.powf((2 * i) as f32 / cfg.rope_dims as f32)).collect();
        let freqs = gpu.stream.clone_htod(&freqs).map_err(cuda_err("copying the RoPE frequencies"))?;
        let wide = cfg.hidden * q.hc_count;
        let ngram = match &q.ngram {
            // 200,000 rows of 72 bytes: about 20 MB per generation.
            Some(g) => Some(Ngram {
                cfg: g.clone(),
                table: NgramTable::new(file, 200_000)?,
                past: gpu.stream.alloc_zeros((g.conv_kernel - 1) * g.size * wide).map_err(cuda_err("allocating the n-gram history"))?,
                wait: Duration::ZERO,
            }),
            None => None,
        };
        let mut shared_gates = Vec::new();
        for i in 0..cfg.n_layers {
            let (t, b) = file.tensor_data(&format!("blk.{i}.ffn_gate_inp_shexp.weight"))?;
            let mut w = vec![0.0; cfg.hidden];
            row_to_f32(t.ty, b, w.len(), 0, &mut w)?;
            shared_gates.push(w);
        }

        let attention = kind(LayerKind::Attention);
        let page = page_bytes(cfg.n_head_kv, dim) as u64;
        let pages = attention.len() * o.context.div_ceil(PAGE_TOKENS);
        let mut slot = 0;
        for part in ["gate", "up", "down"] {
            let sizes = (0..cfg.n_layers).map(|i| file.header.tensor(&format!("blk.{i}.ffn_{part}_exps.weight")).context("an expert tensor is missing")?.size_bytes());
            slot += sizes.collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(0) / cfg.n_expert as u64;
        }
        let half = || gpu.stream.alloc_zeros::<u8>(ROUND * slot as usize).map_err(cuda_err("reserving room for experts in passing"));
        let ring = Mutex::new([half()?, half()?]);
        gpu.stream.synchronize().map_err(cuda_err("waiting for the weights"))?;
        let (free, total) = gpu.mem_info()?;
        let used = (total - free) as u64;
        // Experts get all VRAM that is left when the KV cache can use their slots,
        // and otherwise what a full KV cache leaves.
        let share = o.experts.is_none() && slot >= page;
        let kv = if share { 0 } else { pages as u64 * page };
        let room = o.vram.min(total as u64).saturating_sub(used + kv + SCRATCH);
        let fits = (room / (slot * cfg.n_layers as u64)) as usize;
        let experts = o.experts.unwrap_or(fits).min(cfg.n_expert);
        ensure!(experts >= 1 && experts <= fits.max(1), "{experts} experts per layer don't fit in {:.2} GB of VRAM; there is room for {fits}", o.vram as f64 / 1e9);
        ensure!(!share || pages + LEAST_EXPERTS * cfg.n_layers <= experts * cfg.n_layers, "a text of {} tokens leaves fewer than {LEAST_EXPERTS} experts per layer in {:.2} GB of VRAM; lower --ctx", o.context, o.vram as f64 / 1e9);
        gpu.enable_experts(file, cfg.n_layers, experts, 0, 0)?;
        let recent = q.ngram.as_ref().map_or(vec![], |g| vec![g.eos_token; g.size - 1]);
        let kv = attention.into_iter().map(|i| (i, PagedKv::default())).collect();
        let least_free = gpu.mem_info()?.0.into();
        Ok(Self { gpu, file, cfg, q, k, kv, freqs, ngram, recent, shared_gates, ring, pos: 0, context: o.context, share, experts_per_layer: experts, profile: o.profile, times: vec![], since: Instant::now(), least_free })
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Expert lookups that weren't in VRAM so far, one per token and expert.
    pub fn expert_misses(&self) -> Result<u64> {
        Ok(self.gpu.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?.as_ref().context("no expert cache")?.misses)
    }

    /// Forgets the text and gives its KV pages back.
    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        for page in self.kv.values_mut().flat_map(|c| std::mem::take(c).pages) {
            if let Page::Lent(slot, _) = page {
                self.gpu.return_slot(slot)?;
            }
        }
        let s = &self.gpu.stream;
        if let Some(g) = &mut self.ngram {
            s.memset_zeros(&mut g.past).map_err(cuda_err("clearing the n-gram history"))?;
            self.recent.fill(g.cfg.eos_token);
        }
        let mut dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        for (st, conv) in dn.as_mut().context("GPU DeltaNet was never enabled")?.layers.values_mut() {
            s.memset_zeros(st).map_err(cuda_err("clearing DeltaNet state"))?;
            s.memset_zeros(conv).map_err(cuda_err("clearing DeltaNet history"))?;
        }
        Ok(())
    }

    /// Runs tokens through the model. Returns next-token scores for each of
    /// them, or for the last one alone.
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<Rows> {
        ensure!(!tokens.is_empty(), "no tokens to run");
        self.since = Instant::now();
        let mut out = Rows::zeros(0, self.cfg.vocab);
        let groups = tokens.len().div_ceil(GROUP);
        for (b, chunk) in tokens.chunks(GROUP).enumerate() {
            self.check_room(chunk.len())?;
            let (t, d) = self.file.tensor_data("token_embd.weight")?;
            let mut x = Vec::with_capacity(chunk.len() * self.wide());
            let mut e = vec![0.0; self.cfg.hidden];
            for &id in chunk {
                ensure!((id as u64) < t.rows(), "token {id} is outside the vocabulary of {}", t.rows());
                row_to_f32(t.ty, d, e.len(), id as usize, &mut e)?;
                (0..self.q.hc_count).for_each(|_| x.extend_from_slice(&e));
            }
            let mut x = self.send(&x)?;
            let rows = self.start_ngram(chunk);
            for i in 0..self.cfg.n_layers {
                self.layer(i, &mut x, chunk.len(), &rows).with_context(|| format!("layer {i} at positions {}..{}", self.pos, self.pos + chunk.len()))?;
            }
            self.pos += chunk.len();
            if all || b + 1 == groups {
                // A few rows at a time: one row of scores takes 1 MB.
                let first = if all { 0 } else { chunk.len() - 1 };
                for from in (first..chunk.len()).step_by(16) {
                    let to = (from + 16).min(chunk.len());
                    let (h, _) = self.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", &x.slice(from * self.wide()..to * self.wide()), to - from, false)?;
                    out.data.extend(self.fetch(&self.mul("output.weight", &h, to - from)?)?);
                }
                self.lap("output head")?;
            }
            self.least_free.set(self.least_free.get().min(self.gpu.mem_info()?.0));
        }
        ensure!(out.data.iter().all(|v| v.is_finite()), "the output has NaN or infinity");
        Ok(out)
    }

    fn check_room(&self, n: usize) -> Result<()> {
        ensure!(self.pos + n <= self.context, "the text reaches {} tokens, over the limit of {}", self.pos + n, self.context);
        Ok(())
    }

    fn wide(&self) -> usize {
        self.cfg.hidden * self.q.hc_count
    }

    /// Runs every layer on given inputs instead of the previous layer's output,
    /// so an error can't spread. `inputs[i]` holds the streams entering layer i.
    /// Returns what leaves each layer. The layers' states move on as usual.
    pub fn each_layer(&mut self, inputs: &[Rows], tokens: &[u32]) -> Result<Vec<Rows>> {
        ensure!(inputs.len() == self.cfg.n_layers && tokens.len() <= GROUP, "expected inputs for {} layers and at most {GROUP} tokens", self.cfg.n_layers);
        self.check_room(tokens.len())?;
        let rows = self.start_ngram(tokens);
        let mut out = Vec::new();
        for (i, x) in inputs.iter().enumerate() {
            ensure!(x.data.len() == tokens.len() * self.wide(), "the input of layer {i} has the wrong size");
            let mut x = self.send(&x.data)?;
            self.layer(i, &mut x, tokens.len(), &rows).with_context(|| format!("layer {i}"))?;
            out.push(Rows { dim: self.wide(), data: self.fetch(&x)? });
        }
        self.pos += tokens.len();
        Ok(out)
    }

    /// Moves the n-gram window on and starts reading the tokens' table rows.
    fn start_ngram(&mut self, tokens: &[u32]) -> Vec<u64> {
        let Some(g) = &self.ngram else { return vec![] };
        let rows = ngram_rows(&g.cfg, &self.recent, tokens);
        g.table.prefetch(&rows);
        self.recent.extend_from_slice(tokens);
        self.recent.drain(..tokens.len());
        rows
    }

    /// Runs one layer over up to GROUP tokens. The experts take them all at once,
    /// so that each expert is copied to VRAM once; the rest goes in batches.
    fn layer(&mut self, i: usize, x: &mut CudaSlice<f32>, n: usize, ngram_rows: &[u64]) -> Result<()> {
        let (wide, hidden, streams) = (self.wide(), self.cfg.hidden, self.q.hc_count);
        let batches = move || (0..n).step_by(MAX_BATCH).map(move |from| (from, MAX_BATCH.min(n - from)));
        if self.ngram.as_ref().is_some_and(|g| g.cfg.layer == i) {
            let per = ngram_rows.len() / n;
            for (from, m) in batches() {
                self.ngram(&mut x.slice_mut(from * wide..(from + m) * wide), m, &ngram_rows[from * per..(from + m) * per]).context("n-gram embedding")?;
            }
            self.lap("n-gram")?;
        }
        for (from, m) in batches() {
            let part = from * wide..(from + m) * wide;
            let (h, share) = self.mix_block(i, "attn", &x.slice(part.clone()), m)?;
            self.lap("hyper-connections")?;
            let y = match self.cfg.layer_kind(i) {
                LayerKind::DeltaNet => self.deltanet(i, &h, m)?,
                LayerKind::Attention => self.attention(i, &h, self.pos + from, m)?,
                LayerKind::NextN => bail!("the MTP block is not part of the main pass"),
            };
            self.lap(if self.cfg.layer_kind(i) == LayerKind::Attention { "attention" } else { "DeltaNet" })?;
            self.combine(&mut x.slice_mut(part), &y.slice(..), &share.slice(..), m)?;
        }
        let (h, share) = if n <= MAX_BATCH {
            self.mix_block(i, "ffn", &x.slice(..), n)?
        } else {
            let (mut h, mut share) = (self.gpu.scratch(n * hidden, "expert inputs")?, self.gpu.scratch(n * streams, "expert shares")?);
            for (from, m) in batches() {
                let (a, b) = self.mix_block(i, "ffn", &x.slice(from * wide..(from + m) * wide), m)?;
                let s = &self.gpu.stream;
                s.memcpy_dtod(&a, &mut h.slice_mut(from * hidden..(from + m) * hidden)).map_err(cuda_err("gathering the experts' input"))?;
                s.memcpy_dtod(&b, &mut share.slice_mut(from * streams..(from + m) * streams)).map_err(cuda_err("gathering the experts' shares"))?;
            }
            (h, share)
        };
        self.lap("hyper-connections")?;
        let y = if n >= GROUP_FROM { self.experts_group(i, &h, n)? } else { self.experts(i, &h, n)? };
        self.lap("experts")?;
        for (from, m) in batches() {
            self.combine(&mut x.slice_mut(from * wide..(from + m) * wide), &y.slice(from * hidden..(from + m) * hidden), &share.slice(from * streams..(from + m) * streams), m)?;
        }
        self.lap("hyper-connections")
    }

    /// Adds the time since the last call to `part`, when profiling.
    fn lap(&mut self, part: &'static str) -> Result<()> {
        if self.profile {
            self.gpu.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
            let t = self.since.elapsed();
            match self.times.iter_mut().find(|(p, _)| *p == part) {
                Some((_, sum)) => *sum += t,
                None => self.times.push((part, t)),
            }
            self.since = Instant::now();
        }
        Ok(())
    }

    /// Takes the measured times, longest first.
    pub fn take_times(&mut self) -> Vec<(&'static str, Duration)> {
        let mut t = std::mem::take(&mut self.times);
        t.sort_by_key(|t| std::cmp::Reverse(t.1));
        t
    }

    /// What the run used, for the end of a command.
    pub fn report(&self) -> Result<String> {
        let gb = |b: usize| b as f64 / 1e9;
        let (free, total) = self.gpu.mem_info()?;
        let pages = self.kv.values().map(|c| c.pages.len()).sum::<usize>();
        let mut s = format!(
            "VRAM: {:.2} GB in use, {:.2} GB at most, of {:.2} GB; KV cache {:.1} MB in {} pages",
            gb(total - free),
            gb(total - self.least_free.get()),
            gb(total),
            (pages * page_bytes(self.cfg.n_head_kv, self.q.indexer_head_dim)) as f64 / 1e6,
            pages
        );
        if let Some(e) = self.gpu.expert_stats() {
            s += &format!("\n{e}");
        }
        if let Some(g) = &self.ngram {
            let rows = g.table.reads + g.table.hits;
            s += &format!("\nn-gram table: {rows} rows used, {} read from the disk; waited {:.1} ms for them", g.table.reads, g.wait.as_secs_f64() * 1e3);
        }
        Ok(s)
    }

    fn send(&self, x: &[f32]) -> Result<CudaSlice<f32>> {
        self.gpu.stream.clone_htod(x).map_err(cuda_err("copying values to the GPU"))
    }

    fn fetch(&self, x: &CudaSlice<f32>) -> Result<Vec<f32>> {
        self.gpu.stream.clone_dtoh(x).map_err(cuda_err("copying values from the GPU"))
    }

    /// Runs tiles of the `gemm` kernel.
    ///
    /// # Safety
    /// Every address in the tiles must be valid in VRAM for the tile's sizes, and
    /// stay so until the kernel has run.
    unsafe fn gemm(&self, tiles: &[Tile]) -> Result<()> {
        if tiles.is_empty() {
            return Ok(());
        }
        let table = self.gpu.stream.clone_htod(tiles).map_err(cuda_err("copying the tile table"))?;
        let mut l = self.gpu.stream.launch_builder(&self.k.gemm);
        l.arg(&table);
        l.launch(grid(tiles.len(), 1, 1)).map_err(cuda_err(format!("launching {} matrix tiles", tiles.len())))?;
        Ok(())
    }

    /// W x for `n` tokens.
    fn mul(&self, name: &str, x: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        self.mul_with(name, x, n, n < GEMM_FROM)
    }

    /// `small`: use the kernels for few inputs.
    fn mul_with(&self, name: &str, x: &CudaSlice<f32>, n: usize, small: bool) -> Result<CudaSlice<f32>> {
        let (w, t) = self.gpu.resident(name)?;
        ensure!(x.len() == n * t.cols, "{name} takes {n} x {} values, got {}", t.cols, x.len());
        let mut y = self.gpu.scratch(n * t.rows, name)?;
        if !small && t.cols.is_multiple_of(32) {
            let s = &self.gpu.stream;
            let (ty, row_bytes) = layout(t.ty, t.cols)?;
            let ((w, _g0), (x, _g1), (y, _g2)) = (w.device_ptr(s), x.device_ptr(s), y.device_ptr_mut(s));
            let mut tiles = Vec::new();
            for from in (0..n).step_by(TILE) {
                for row in (0..t.rows).step_by(TILE) {
                    tiles.push(Tile {
                        w: w + (row * row_bytes) as u64,
                        x: x + (from * t.cols * 4) as u64,
                        y: y + ((from * t.rows + row) * 4) as u64,
                        rows: TILE.min(t.rows - row) as i32,
                        n: TILE.min(n - from) as i32,
                        cols: t.cols as i32,
                        stride: t.rows as i32,
                        ty,
                        ..Default::default()
                    });
                }
            }
            // SAFETY: the tiles cover w (rows * row_bytes), x (n * cols) and y (n * rows) exactly.
            unsafe { self.gemm(&tiles) }.with_context(|| format!("multiplying by {name}"))?;
        } else {
            for from in (0..n).step_by(t.ty.batch()) {
                let to = (from + t.ty.batch()).min(n);
                self.gpu.launch_any(name, t.ty, &w.slice(..), t.rows, t.cols, &x.slice(from * t.cols..to * t.cols), &mut y.slice_mut(from * t.rows..to * t.rows), to - from)?;
            }
        }
        Ok(y)
    }

    /// An f32 tensor of `len` values.
    fn vector(&self, name: &str, len: usize) -> Result<&CudaSlice<u8>> {
        let (w, t) = self.gpu.resident(name)?;
        ensure!(t.ty == WType::F32 && w.len() == len * 4, "{name}: expected {len} f32 values, found {} bytes of {:?}", w.len(), t.ty);
        Ok(w)
    }

    /// RMSNorm of each residual stream.
    fn norm(&self, name: &str, x: &CudaView<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (hidden, streams) = (self.cfg.hidden, self.q.hc_count);
        let w = self.vector(name, self.wide())?;
        ensure!(x.len() >= n * self.wide(), "{name}: {} values for {n} tokens", x.len());
        let mut y = self.gpu.scratch(n * self.wide(), name)?;
        let (cols, eps, groups) = (hidden as i32, self.cfg.rms_eps, streams as i32);
        let mut l = self.gpu.stream.launch_builder(&self.gpu.rmsnorm_rows);
        l.arg(x).arg(w).arg(&mut y).arg(&cols).arg(&eps).arg(&groups);
        // SAFETY: x and y hold n * streams rows of `hidden` values, w one row per
        // stream (checked above).
        unsafe { l.launch(grid(n * streams, 1, 1)) }.map_err(cuda_err(format!("launching the norm {name}")))?;
        Ok(y)
    }

    /// Mixes the residual streams into one input for a block. With `inject`, also
    /// returns each stream's share of the block's output.
    fn mix(&self, norm: &str, down: &str, up: &str, x: &CudaView<f32>, n: usize, inject: bool) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let (hidden, streams) = (self.cfg.hidden, self.q.hc_count);
        let rank = self.q.hc_low_rank;
        let extra = if inject { streams } else { 0 };
        let normed = self.norm(norm, x, n)?;
        let d = self.mul(down, &normed, n)?;
        ensure!(d.len() == n * (rank + extra), "{down} gives {} values for {n} tokens, expected {} each", d.len(), rank + extra);
        let mut low = self.gpu.scratch(n * rank, down)?;
        let mut share = self.gpu.scratch((n * extra).max(1), down)?;
        let (rank_i, extra_i, streams_f) = (rank as i32, extra as i32, streams as f32);
        let mut l = self.gpu.stream.launch_builder(&self.k.hc_split);
        l.arg(&d).arg(&mut low).arg(&mut share).arg(&rank_i).arg(&extra_i).arg(&streams_f);
        // SAFETY: d holds n * (rank + extra) values (checked), low n * rank, share n * extra.
        unsafe { l.launch(grid((rank + extra).div_ceil(256), n, 1)) }.map_err(cuda_err("launching hc_split"))?;
        let gate = self.mul(up, &low, n)?;
        ensure!(gate.len() == n * self.wide(), "{up} gives {} values for {n} tokens", gate.len());
        let mut out = self.gpu.scratch(n * hidden, up)?;
        let (streams_i, hidden_i) = (streams as i32, hidden as i32);
        let mut l = self.gpu.stream.launch_builder(&self.k.hc_mix);
        l.arg(&normed).arg(&gate).arg(&mut out).arg(&streams_i).arg(&hidden_i);
        // SAFETY: normed and gate hold n * streams * hidden values, out n * hidden.
        unsafe { l.launch(grid(hidden.div_ceil(256), n, 1)) }.map_err(cuda_err("launching hc_mix"))?;
        Ok((out, share))
    }

    fn mix_block(&self, layer: usize, block: &str, x: &CudaView<f32>, n: usize) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let p = format!("blk.{layer}.hc_{block}");
        self.mix(&format!("{p}_norm.weight"), &format!("{p}_down_inject.weight"), &format!("{p}_up.weight"), x, n, true)
    }

    /// Adds a block's output to every stream.
    fn combine(&self, x: &mut CudaViewMut<f32>, y: &CudaView<f32>, share: &CudaView<f32>, n: usize) -> Result<()> {
        let (hidden, streams) = (self.cfg.hidden, self.q.hc_count);
        ensure!(x.len() == n * self.wide() && y.len() == n * hidden && share.len() == n * streams, "sizes don't match for {n} tokens: {}, {}, {}", x.len(), y.len(), share.len());
        let (streams_i, hidden_i) = (streams as i32, hidden as i32);
        let mut l = self.gpu.stream.launch_builder(&self.k.hc_combine);
        l.arg(x).arg(y).arg(share).arg(&streams_i).arg(&hidden_i);
        // SAFETY: the sizes were checked above.
        unsafe { l.launch(grid(hidden.div_ceil(256), n, 1)) }.map_err(cuda_err("launching hc_combine"))?;
        Ok(())
    }

    fn deltanet(&self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let p = format!("blk.{layer}.");
        let proj = self.mul(&format!("{p}attn_qkv_gate.weight"), h, n)?;
        let ba = self.mul(&format!("{p}ssm_beta_alpha.weight"), h, n)?;
        let mut dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let dn = dn.as_mut().context("GPU DeltaNet was never enabled")?;
        let i = DnInputs { qkv: proj.slice(..), qkv_stride: proj.len() / n, z: proj.slice(dn.ch..), z_stride: proj.len() / n, beta: ba.slice(..), alpha: ba.slice(dn.nv..), ba_stride: ba.len() / n };
        let o = self.gpu.dn_launch(dn, layer, &i, n, 0)?;
        self.mul(&format!("{p}ssm_out.weight"), &o, n)
    }

    /// Norms and rotates heads of `dim` values that start every `stride` values.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(&self, norm: &str, x: &CudaSlice<f32>, heads: usize, dim: usize, stride: usize, pos: usize, n: usize) -> Result<CudaSlice<f32>> {
        ensure!(x.len() == n * heads * stride && stride >= dim && dim <= HEAD, "{norm}: {} values for {n} tokens of {heads} heads", x.len());
        let w = self.vector(norm, dim)?;
        let mut out = self.gpu.scratch(n * heads * dim, norm)?;
        let (dim_i, heads_i, stride_i, half, pos0, eps) = (dim as i32, heads as i32, stride as i32, self.freqs.len() as i32, pos as i32, self.cfg.rms_eps);
        let mut l = self.gpu.stream.launch_builder(&self.k.head_norm_rope);
        l.arg(x).arg(w).arg(&self.freqs).arg(&mut out).arg(&heads_i).arg(&stride_i).arg(&half).arg(&pos0).arg(&eps).arg(&dim_i);
        // SAFETY: x holds n * heads * stride values and w `dim` (checked); out n * heads * dim;
        // 2 * half <= dim (checked in `new`).
        unsafe { l.launch(grid(heads, n, 1)) }.map_err(cuda_err(format!("launching head_norm_rope with {norm}")))?;
        Ok(out)
    }

    /// Makes sure the layer's cache has pages for `len` tokens.
    fn grow(&mut self, layer: usize, len: usize) -> Result<()> {
        let s = &self.gpu.stream;
        let kv = self.kv.get_mut(&layer).with_context(|| format!("layer {layer} has no KV cache"))?;
        let want = len.div_ceil(PAGE_TOKENS);
        if want > kv.pages.len() {
            while kv.pages.len() < want {
                let what = || format!("adding KV page {} to layer {layer}", kv.pages.len());
                let page = if self.share {
                    let (slot, at) = self.gpu.borrow_slot().with_context(what)?;
                    Page::Lent(slot, at)
                } else {
                    Page::Own(s.alloc_zeros::<u8>(page_bytes(self.cfg.n_head_kv, self.q.indexer_head_dim)).map_err(cuda_err(what() + " (out of VRAM?)"))?)
                };
                kv.pages.push(page);
            }
            // The kernels run on this stream only, so later work can't pass the pages' setup.
            let ptrs: Vec<u64> = kv.pages.iter().map(|p| p.at(&self.gpu)).collect();
            kv.table = Some(s.clone_htod(&ptrs).map_err(cuda_err("copying the KV page table"))?);
        }
        Ok(())
    }

    /// Adds the keys of the blocks that the `n` tokens from `pos` finish.
    fn add_blocks(&mut self, layer: usize, h: &CudaSlice<f32>, pos: usize, n: usize) -> Result<()> {
        if self.context <= self.q.indexer_top_k {
            return Ok(());
        }
        let name = |s: &str| format!("blk.{layer}.indexer.{s}.weight");
        let (s, dim, nkv) = (self.gpu.stream.clone(), self.q.indexer_head_dim, self.cfg.n_head_kv);
        let carry = pos % 4;
        let new = self.mul(&name("k_proj"), h, n)?;
        ensure!(new.len() == n * dim, "layer {layer}: the block keys have the wrong size");
        let mut raw = self.gpu.scratch((carry + n) * dim, "block keys")?;
        s.memcpy_dtod(&new, &mut raw.slice_mut(carry * dim..)).map_err(cuda_err("copying block keys"))?;
        let kv = self.kv.get_mut(&layer).with_context(|| format!("layer {layer} has no KV cache"))?;
        if carry > 0 {
            let open = kv.open.as_ref().context("the unfinished block's keys are missing")?;
            s.memcpy_dtod(&open.slice(..carry * dim), &mut raw.slice_mut(..carry * dim)).map_err(cuda_err("copying block keys"))?;
        }
        let (whole, left) = ((carry + n) / 4, (carry + n) % 4);
        if left > 0 {
            if kv.open.is_none() {
                kv.open = Some(s.alloc_zeros(3 * dim).map_err(cuda_err("allocating the unfinished block's keys"))?);
            }
            let open = kv.open.as_mut().context("the unfinished block's keys are missing")?;
            s.memcpy_dtod(&raw.slice(4 * whole * dim..), &mut open.slice_mut(..left * dim)).map_err(cuda_err("copying block keys"))?;
        }
        let table = self.kv[&layer].table.as_ref().context("the KV cache has no pages")?;
        if whole > 0 {
            let w = self.vector(&name("k_norm"), dim)?;
            let (dim_i, nkv_i, half, first, eps) = (dim as i32, nkv as i32, self.freqs.len() as i32, (pos - carry) as i32, self.cfg.rms_eps);
            let mut l = s.launch_builder(&self.k.qsa_pool);
            l.arg(&raw).arg(w).arg(&self.freqs).arg(table).arg(&dim_i).arg(&nkv_i).arg(&half).arg(&first).arg(&eps);
            // SAFETY: raw holds 4 * whole rows of `dim` values and w one; there are
            // pages for every position below pos + n, each with room for its keys.
            unsafe { l.launch(grid(whole, 1, 1)) }.map_err(cuda_err("launching qsa_pool"))?;
        }
        Ok(())
    }

    /// The blocks each token reads, [n][budget], once the text is over the budget.
    fn pick(&self, layer: usize, h: &CudaSlice<f32>, pos: usize, n: usize) -> Result<Option<CudaSlice<i32>>> {
        let seen = pos + n;
        if seen <= self.q.indexer_top_k {
            return Ok(None);
        }
        let name = |s: &str| format!("blk.{layer}.indexer.{s}.weight");
        let (s, dim, heads, nkv) = (self.gpu.stream.clone(), self.q.indexer_head_dim, self.q.indexer_heads, self.cfg.n_head_kv);
        let (budget, blocks) = (self.q.indexer_top_k / 4, seen / 4);
        let q = self.norm_rope(&name("q_norm"), &self.mul(&name("q_proj"), h, n)?, heads, dim, dim, pos, n)?;
        // SAFETY: qsa_pick writes the entries the attention kernel reads.
        let mut picked = unsafe { s.alloc::<i32>(n * budget) }.map_err(cuda_err("allocating the picked blocks"))?;
        let step = 4 * TILE / heads;
        let mut scores = self.gpu.scratch(step.min(n) * blocks, "block scores")?;
        let pages = self.kv[&layer].pages.iter().map(|p| p.at(&self.gpu)).collect::<Vec<_>>();
        for from in (0..n).step_by(step) {
            let here = step.min(n - from);
            {
                let ((q, _g0), (y, _g1)) = (q.device_ptr(&s), scores.device_ptr_mut(&s));
                let mut tiles = vec![];
                for t in (0..here * heads).step_by(TILE) {
                    for b in (0..blocks).step_by(TILE) {
                        let (page, row) = (b / (PAGE_TOKENS / 4), b % (PAGE_TOKENS / 4));
                        tiles.push(Tile {
                            w: pages[page] + (block_keys_at(nkv) + row * dim * 2) as u64,
                            x: q + ((from * heads + t) * dim * 4) as u64,
                            y: y + ((t / heads * blocks + b) * 4) as u64,
                            rows: TILE.min(blocks - b) as i32,
                            n: TILE.min(here * heads - t) as i32,
                            cols: dim as i32,
                            stride: blocks as i32,
                            ty: 4,
                            relu4: 1,
                            ..Default::default()
                        });
                    }
                }
                // SAFETY: the pages hold keys for every block below `blocks`, and a
                // page's 384 blocks are whole tiles; q holds n * heads * dim values
                // and scores here * blocks.
                unsafe { self.gemm(&tiles) }.context("scoring blocks")?;
            }
            let (stride, budget_i, pos0) = (blocks as i32, budget as i32, (pos + from) as i32);
            let mut l = s.launch_builder(&self.k.qsa_pick);
            let mut out = picked.slice_mut(from * budget..(from + here) * budget);
            l.arg(&scores).arg(&mut out).arg(&stride).arg(&budget_i).arg(&pos0);
            // SAFETY: scores holds here * blocks values, out here * budget.
            unsafe { l.launch(grid(here, 1, 1)) }.map_err(cuda_err("launching qsa_pick"))?;
        }
        Ok(Some(picked))
    }

    fn attention(&mut self, layer: usize, h: &CudaSlice<f32>, pos: usize, n: usize) -> Result<CudaSlice<f32>> {
        let (nh, nkv) = (self.cfg.n_head, self.cfg.n_head_kv);
        self.grow(layer, pos + n)?;
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        // attn_q holds, for each head, the query and then its output gate.
        let qg = self.mul(&name("attn_q"), h, n)?;
        let q = self.norm_rope(&name("attn_q_norm"), &qg, nh, HEAD, 2 * HEAD, pos, n)?;
        let k = self.norm_rope(&name("attn_k_norm"), &self.mul(&name("attn_k"), h, n)?, nkv, HEAD, HEAD, pos, n)?;
        let v = self.mul(&name("attn_v"), h, n)?;
        ensure!(v.len() == k.len(), "layer {layer}: {} values for {} keys", v.len(), k.len());

        let table = self.kv[&layer].table.as_ref().context("the KV cache has no pages")?;
        let s = self.gpu.stream.clone();
        let (nh_i, nkv_i, pos0) = (nh as i32, nkv as i32, pos as i32);
        let mut l = s.launch_builder(&self.k.kv_store);
        l.arg(&k).arg(&v).arg(table).arg(&nkv_i).arg(&pos0);
        // SAFETY: k and v hold n * nkv * 256 values, and `grow` made pages for
        // every position up to pos + n.
        unsafe { l.launch(grid(nkv, n, 2)) }.map_err(cuda_err("launching kv_store"))?;

        let budget = self.q.indexer_top_k / 4;
        self.add_blocks(layer, h, pos, n)?;
        let picked = self.pick(layer, h, pos, n)?;
        let table = self.kv[&layer].table.as_ref().context("the KV cache has no pages")?;

        // Few tokens don't fill the GPU, so their range of positions is split.
        let seen = if picked.is_some() { (pos + n).min(4 * budget + 3) } else { pos + n };
        let target = 2 * self.gpu.sms;
        let splits = if nkv * n >= target { 1 } else { target.div_ceil(nkv * n).min(seen.div_ceil(256)).max(1) };
        let per_split = seen.div_ceil(splits).next_multiple_of(32) as i32;
        let mut part_o = self.gpu.scratch(splits * n * nh * HEAD, "attention parts")?;
        let mut part_ml = self.gpu.scratch(splits * n * nh * 2, "attention parts")?;
        let scale = 1.0 / (HEAD as f32).sqrt();
        let mut l = s.launch_builder(if picked.is_some() { &self.k.attn_gqa_picked } else { &self.k.attn_gqa_paged });
        l.arg(&q).arg(table).arg(&mut part_o).arg(&mut part_ml).arg(&pos0).arg(&nh_i).arg(&nkv_i).arg(&scale).arg(&per_split);
        let budget_i = budget as i32;
        if let Some(p) = &picked {
            l.arg(p).arg(&budget_i);
        }
        // SAFETY: q holds n * nh * 256 values; the kernel reads positions below
        // pos + n, which are written, through the page table; the parts hold every
        // (split, token, head), and each KV head has 8 query heads (checked in `new`).
        // `picked` holds n * budget blocks, all below pos + n.
        unsafe { l.launch(grid(nkv, n, splits)) }.map_err(cuda_err("launching attn_gqa_paged"))?;
        let mut o = self.gpu.scratch(n * nh * HEAD, "attention output")?;
        let splits_i = splits as i32;
        let mut l = s.launch_builder(&self.gpu.attn_merge);
        l.arg(&part_o).arg(&part_ml).arg(&mut o).arg(&nh_i).arg(&splits_i);
        // SAFETY: the parts were written for (splits, n, nh) above; o holds n * nh * 256.
        unsafe { l.launch(grid(nh, n, 1)) }.map_err(cuda_err("launching attn_merge"))?;
        let mut l = s.launch_builder(&self.k.attn_gate);
        l.arg(&mut o).arg(&qg).arg(&nh_i);
        // SAFETY: o holds n * nh * 256 values, qg twice that.
        unsafe { l.launch(grid(nh, n, 1)) }.map_err(cuda_err("launching attn_gate"))?;
        self.mul(&name("attn_output"), &o, n)
    }

    /// Adds the n-gram embedding to the residual streams.
    fn ngram(&mut self, x: &mut CudaViewMut<f32>, n: usize, rows: &[u64]) -> Result<()> {
        let t0 = Instant::now();
        let g = self.ngram.as_mut().context("the model has no n-gram layer")?;
        let e = g.table.get(rows)?;
        g.wait += t0.elapsed();
        let name = |s: &str| format!("blk.{}.ple_{s}.weight", g.cfg.layer);
        let (key, value, norms, conv) = (name("key"), name("value"), ["key", "query", "conv"].map(|s| name(&format!("norm_{s}"))), name("conv1d"));
        let wide = self.wide();
        let e = self.send(&e.data)?;
        let key = self.norm(&norms[0], &self.mul(&key, &e, n)?.slice(..), n)?;
        let query = self.norm(&norms[1], &x.as_view(), n)?;
        let value = self.mul(&value, &e, n)?;
        ensure!(value.len() == n * self.cfg.hidden, "the n-gram values have the wrong size");
        let mut gated = self.gpu.scratch(n * wide, "n-gram gate")?;
        let (streams, hidden, wide_i, n_i) = (self.q.hc_count as i32, self.cfg.hidden as i32, wide as i32, n as i32);
        let mut l = self.gpu.stream.launch_builder(&self.k.ple_gate);
        l.arg(&key).arg(&query).arg(&value).arg(&mut gated).arg(&streams).arg(&hidden);
        // SAFETY: key, query and gated hold n * streams * hidden values, value n * hidden.
        unsafe { l.launch(grid(self.q.hc_count, n, 1)) }.map_err(cuda_err("launching ple_gate"))?;
        let normed = self.norm(&norms[2], &gated.slice(..), n)?;
        self.vector(&conv, 4 * wide)?;
        let (w, _) = self.gpu.resident(&conv)?;
        let past = &mut self.ngram.as_mut().context("the model has no n-gram layer")?.past;
        let mut l = self.gpu.stream.launch_builder(&self.k.ple_conv);
        l.arg(&gated).arg(&normed).arg(w).arg(past).arg(x).arg(&wide_i).arg(&n_i);
        // SAFETY: gated, normed and x hold n * wide values, w 4 * wide (checked),
        // past 9 * wide (4 taps, 3 tokens apart, checked in `new`).
        unsafe { l.launch(grid(wide.div_ceil(256), 1, 1)) }.map_err(cuda_err("launching ple_conv"))?;
        Ok(())
    }

    /// The experts' summed output. Those in VRAM run there, the rest on the CPU.
    fn experts(&self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (hidden, c) = (self.cfg.hidden, &self.cfg);
        let router = self.mul(&format!("blk.{layer}.ffn_gate_inp.weight"), h, n)?;
        // The GPU has work queued: load experts for the last layer meanwhile.
        self.gpu.flush_upkeep()?;
        let split = |v: Vec<f32>, dim: usize| v.chunks_exact(dim).map(<[f32]>::to_vec).collect::<Vec<_>>();
        let xs = split(self.fetch(h)?, hidden);
        ensure!(xs.iter().flatten().all(|v| v.is_finite()), "the experts' input has NaN or infinity");
        let routes = top_experts(split(self.fetch(&router)?, c.n_expert), c.n_expert_used, true)?;
        let shared: Vec<f32> = xs.iter().map(|x| sigmoid(x.iter().zip(&self.shared_gates[layer]).map(|(a, b)| a * b).sum())).collect();
        let done = self.gpu.moe_core(layer, &xs, Some(h), &routes, &shared, &|r| experts_cpu(self.file, hidden, layer, &xs, r))?;

        if self.profile {
            // The most memory is in use here: the experts' inputs and outputs are all held.
            self.least_free.set(self.least_free.get().min(self.gpu.mem_info()?.0));
        }
        // Which jobs belong to each token.
        let mut start = vec![0i32; n + 1];
        done.job_tokens.iter().for_each(|&t| start[t + 1] += 1);
        (0..n).for_each(|t| start[t + 1] += start[t]);
        let mut order: Vec<i32> = (0..done.job_tokens.len() as i32).collect();
        order.sort_by_key(|&j| done.job_tokens[j as usize]);
        let s = &self.gpu.stream;
        let copy = |v: &[i32]| s.clone_htod(v).map_err(cuda_err("copying the expert job lists"));
        let (order, start) = (copy(&order)?, copy(&start)?);
        let cpu = self.send(&done.out.concat())?;
        ensure!(cpu.len() == n * hidden, "the CPU experts gave {} values", cpu.len());
        let mut out = self.gpu.scratch(n * hidden, "expert sums")?;
        let hidden_i = hidden as i32;
        let mut l = s.launch_builder(&self.k.moe_sum);
        l.arg(&cpu).arg(&done.yd).arg(&order).arg(&start).arg(&mut out).arg(&hidden_i);
        // SAFETY: cpu and out hold n * hidden values, yd one row per job, order each
        // job once, start n + 1 bounds within it.
        unsafe { l.launch(grid(hidden.div_ceil(256), n, 1)) }.map_err(cuda_err("launching moe_sum"))?;
        Ok(out)
    }

    /// The experts' summed output for a group of tokens, all computed on the GPU.
    /// Experts that aren't in VRAM are copied there for this call only, except
    /// that free slots, and those of much less used experts, get the busiest.
    fn experts_group(&self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (hidden, c) = (self.cfg.hidden, &self.cfg);
        let router = self.mul(&format!("blk.{layer}.ffn_gate_inp.weight"), h, n)?;
        let gates = self.mul(&format!("blk.{layer}.ffn_gate_inp_shexp.weight"), h, n)?;
        self.gpu.flush_upkeep()?;
        let router = self.fetch(&router)?;
        ensure!(router.iter().all(|v| v.is_finite()), "the expert choice has NaN or infinity");
        let routes = top_experts(router.chunks_exact(c.n_expert).map(<[f32]>::to_vec).collect(), c.n_expert_used, true)?;
        let mut users = vec![vec![]; c.n_expert];
        for (t, r) in routes.iter().enumerate() {
            r.iter().for_each(|&(e, w)| users[e as usize].push((t as u32, w)));
        }
        let shared: Vec<(u32, f32)> = self.fetch(&gates)?.iter().enumerate().map(|(t, g)| (t as u32, sigmoid(*g))).collect();

        let mut guard = self.gpu.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        // Counts as if the last few tokens had used the experts as often as the group did.
        for (count, u) in ec.counts[layer].iter_mut().zip(&users) {
            *count = u.len() as f32 * 64.0 / n as f32;
        }
        let mut missing: Vec<usize> = (0..c.n_expert).filter(|&e| !users[e].is_empty() && ec.map[layer][e] < 0).collect();
        missing.sort_by_key(|&e| std::cmp::Reverse(users[e].len()));
        let mut swaps = 4;
        for &e in &missing {
            let owner = &ec.owner[layer];
            let slot = owner.iter().position(|&o| o == FREE).or_else(|| {
                let used = |s: usize| users[owner[s] as usize].len();
                (0..ec.slots).filter(|&s| owner[s] >= 0).min_by_key(|&s| used(s)).filter(|&s| swaps > 0 && users[e].len() > 2 * used(s) + 8).inspect(|_| swaps -= 1)
            });
            let Some(slot) = slot else { break };
            self.gpu.load_expert(ec, layer, e, slot)?;
            ec.fills += 1;
        }
        // An expert that lost its slot to a busier one is missing now.
        let missing: Vec<usize> = (0..c.n_expert).filter(|&e| !users[e].is_empty() && ec.map[layer][e] < 0).collect();
        let missed: usize = missing.iter().map(|&e| users[e].len()).sum();
        ec.streamed += missing.len() as u64;
        ec.hits += (n * c.n_expert_used - missed) as u64;

        let s = &self.gpu.stream;
        let mut out = s.alloc_zeros::<f32>(n * hidden).map_err(cuda_err("allocating the expert sums"))?;
        let parts = ec.parts[layer];
        let at = |base: u64| parts.map(|(off, _, ty, ..)| (base + off as u64, ty));
        {
            let mut w = [(0, WType::Q8); 3];
            let mut held = vec![];
            for (w, part) in w.iter_mut().zip(["gate", "up", "down"]) {
                let (d, t) = self.gpu.resident(&format!("blk.{layer}.ffn_{part}_shexp.weight"))?;
                let (p, g) = d.device_ptr(s);
                *w = (p, t.ty);
                held.push(g);
            }
            let (arena, _a) = ec.arena.device_ptr(s);
            let mut jobs = vec![ExpertJobs { w, users: shared }];
            for (e, u) in users.iter_mut().enumerate().filter(|(e, _)| ec.map[layer][*e] >= 0) {
                let slot = layer * ec.slots + ec.map[layer][e] as usize;
                jobs.push(ExpertJobs { w: at(arena + (slot * ec.slot_bytes) as u64), users: std::mem::take(u) });
            }
            self.run_jobs(h, &mut out, &jobs, hidden, c.expert_ffn)?;
        }
        let mut ring = self.ring.lock().map_err(|_| anyhow!("expert ring lock poisoned"))?;
        for (i, round) in missing.chunks(ROUND).enumerate() {
            let next = missing.chunks(ROUND).nth(i + 1).unwrap_or(&[]);
            for (&e, k) in next.iter().flat_map(|e| [(e, 0), (e, 1), (e, 2)]) {
                ec.file.prefetch(ec.src[layer][k].1 + e * parts[k].1, parts[k].1);
            }
            let half = &mut ring[i % 2];
            for (j, &e) in round.iter().enumerate() {
                self.gpu.stream_expert(ec, layer, e, &mut half.slice_mut(j * ec.slot_bytes..(j + 1) * ec.slot_bytes))?;
            }
            let (base, _r) = half.device_ptr(s);
            let jobs: Vec<_> = round.iter().enumerate().map(|(j, &e)| ExpertJobs { w: at(base + (j * ec.slot_bytes) as u64), users: std::mem::take(&mut users[e]) }).collect();
            self.run_jobs(h, &mut out, &jobs, hidden, c.expert_ffn)?;
        }
        if self.profile {
            self.least_free.set(self.least_free.get().min(self.gpu.mem_info()?.0));
        }
        Ok(out)
    }

    /// Adds the experts' weighted outputs to `out`. The caller keeps the weights in place.
    fn run_jobs(&self, h: &CudaSlice<f32>, out: &mut CudaSlice<f32>, jobs: &[ExpertJobs], hidden: usize, ffn: usize) -> Result<()> {
        // Pieces of (weights, users) that together have up to JOBS users.
        let mut chunks: Vec<Vec<(&ExpertJobs, &[(u32, f32)])>> = vec![];
        let mut room = 0;
        for j in jobs {
            let mut left = &j.users[..];
            while !left.is_empty() {
                if room == 0 {
                    chunks.push(vec![]);
                    room = JOBS;
                }
                let (now, rest) = left.split_at(room.min(left.len()));
                if let Some(c) = chunks.last_mut() {
                    c.push((j, now));
                }
                room -= now.len();
                left = rest;
            }
        }
        let s = &self.gpu.stream;
        for chunk in chunks {
            let users: Vec<(u32, f32)> = chunk.iter().flat_map(|(_, u)| u.iter().copied()).collect();
            let n = users.len();
            // The jobs of each token that has any.
            let mut order: Vec<i32> = (0..n as i32).collect();
            order.sort_by_key(|&j| users[j as usize].0);
            let (mut touched, mut start) = (vec![], vec![]);
            for (i, &j) in order.iter().enumerate() {
                let t = users[j as usize].0 as i32;
                if touched.last() != Some(&t) {
                    touched.push(t);
                    start.push(i as i32);
                }
            }
            start.push(n as i32);
            let ints = |v: &[i32]| s.clone_htod(v).map_err(cuda_err("copying the expert job lists"));
            let weights = self.send(&users.iter().map(|u| u.1).collect::<Vec<_>>())?;
            let (tok, order, start, touched_d) = (ints(&users.iter().map(|u| u.0 as i32).collect::<Vec<_>>())?, ints(&order)?, ints(&start)?, ints(&touched)?);

            let (mut g, mut u) = (self.gpu.scratch(n * ffn, "expert gates")?, self.gpu.scratch(n * ffn, "expert values")?);
            let mut y = self.gpu.scratch(n * hidden, "expert outputs")?;
            // Tiles of one matrix kind: k = 0 gate, 1 up, 2 down.
            let tiles = |k: usize, x: u64, tok: u64, y: u64, rows: usize, cols: usize| -> Result<Vec<Tile>> {
                let (mut v, mut first) = (vec![], 0);
                for (j, u) in &chunk {
                    let (w, ty) = j.w[k];
                    let (ty, row_bytes) = layout(ty, cols)?;
                    for from in (first..first + u.len()).step_by(TILE) {
                        for row in (0..rows).step_by(TILE) {
                            v.push(Tile {
                                w: w + (row * row_bytes) as u64,
                                x: if tok == 0 { x + (from * cols * 4) as u64 } else { x },
                                tok: if tok == 0 { 0 } else { tok + from as u64 * 4 },
                                y: y + ((from * rows + row) * 4) as u64,
                                rows: TILE.min(rows - row) as i32,
                                n: TILE.min(first + u.len() - from) as i32,
                                cols: cols as i32,
                                stride: rows as i32,
                                ty,
                                relu4: 0,
                            });
                        }
                    }
                    first += u.len();
                }
                Ok(v)
            };
            {
                let ((hp, _h), (tp, _t)) = (h.device_ptr(s), tok.device_ptr(s));
                let ((gp, _g), (up, _u)) = (g.device_ptr_mut(s), u.device_ptr_mut(s));
                let mut t = tiles(0, hp, tp, gp, ffn, hidden)?;
                t.extend(tiles(1, hp, tp, up, ffn, hidden)?);
                // SAFETY: the weights are whole ffn x hidden matrices that the caller
                // holds, `tok` lists rows of h, and g and u hold n * ffn values.
                unsafe { self.gemm(&t) }.context("expert gates")?;
            }
            let len = (n * ffn) as i32;
            let mut l = s.launch_builder(&self.k.moe_act);
            l.arg(&mut g).arg(&u).arg(&len);
            // SAFETY: g and u hold n * ffn values.
            unsafe { l.launch(grid((n * ffn).div_ceil(256), 1, 1)) }.map_err(cuda_err("launching moe_act"))?;
            {
                let ((gp, _g), (yp, _y)) = (g.device_ptr(s), y.device_ptr_mut(s));
                // SAFETY: as above; y holds n * hidden values.
                unsafe { self.gemm(&tiles(2, gp, 0, yp, hidden, ffn)?) }.context("expert outputs")?;
            }
            let hidden_i = hidden as i32;
            let mut l = s.launch_builder(&self.k.moe_add);
            l.arg(&y).arg(&weights).arg(&order).arg(&start).arg(&touched_d).arg(&mut *out).arg(&hidden_i);
            // SAFETY: y holds a row per job, order each job once, start the bounds of
            // every touched token within it, and touched rows of out.
            unsafe { l.launch(grid(hidden.div_ceil(256), touched.len(), 1)) }.map_err(cuda_err("launching moe_add"))?;
        }
        Ok(())
    }
}

/// A chat's state copied to RAM.
struct Copied {
    pos: usize,
    recent: Vec<u32>,
    /// The last inputs of the n-gram convolution.
    past: Vec<f32>,
    /// Layer, state and convolution history of each DeltaNet layer.
    deltanet: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// Layer, pages and unfinished block of each attention layer.
    kv: Vec<(usize, Vec<Vec<u8>>, Vec<f32>)>,
}

impl Copied {
    fn bytes(&self) -> usize {
        let dn: usize = self.deltanet.iter().map(|(_, a, b)| a.len() + b.len()).sum();
        let kv: usize = self.kv.iter().map(|(_, p, o)| p.iter().map(Vec::len).sum::<usize>() + o.len() * 4).sum();
        (self.past.len() + dn + self.recent.len()) * 4 + kv
    }
}

impl Qwen4Gpu {
    fn copy_out(&self) -> Result<Copied> {
        let dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let mut deltanet = Vec::new();
        for (&l, (st, conv)) in &dn.as_ref().context("GPU DeltaNet was never enabled")?.layers {
            deltanet.push((l, self.fetch(st)?, self.fetch(conv)?));
        }
        let page = page_bytes(self.cfg.n_head_kv, self.q.indexer_head_dim);
        let mut kv = Vec::new();
        for (&l, c) in &self.kv {
            let pages = c.pages.iter().map(|p| p.read(&self.gpu, page)).collect::<Result<_>>().with_context(|| format!("copying the KV pages of layer {l}"))?;
            kv.push((l, pages, c.open.as_ref().map_or(Ok(vec![]), |o| self.fetch(o))?));
        }
        deltanet.sort_by_key(|d| d.0);
        kv.sort_by_key(|k| k.0);
        let past = self.ngram.as_ref().map_or(Ok(vec![]), |g| self.fetch(&g.past))?;
        Ok(Copied { pos: self.pos, recent: self.recent.clone(), past, deltanet, kv })
    }

    fn copy_in(&mut self, c: &Copied) -> Result<()> {
        self.check_copy(c)?;
        self.reset()?;
        for (l, pages, open) in &c.kv {
            self.grow(*l, c.pos)?;
            let s = self.gpu.stream.clone();
            let kv = self.kv.get_mut(l).with_context(|| format!("layer {l} has no KV cache"))?;
            for (from, to) in pages.iter().zip(&mut kv.pages) {
                to.write(&self.gpu, from).with_context(|| format!("restoring the KV pages of layer {l}"))?;
            }
            kv.open = if open.is_empty() { None } else { Some(s.clone_htod(open).map_err(cuda_err("restoring block keys"))?) };
        }
        let s = &self.gpu.stream;
        if let Some(g) = &mut self.ngram {
            s.memcpy_htod(&c.past, &mut g.past).map_err(cuda_err("restoring the n-gram history"))?;
        }
        let mut dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let dn = dn.as_mut().context("GPU DeltaNet was never enabled")?;
        for (l, st, conv) in &c.deltanet {
            let (sd, cd) = dn.layers.get_mut(l).with_context(|| format!("layer {l} has no DeltaNet state"))?;
            s.memcpy_htod(st, sd).map_err(cuda_err("restoring a DeltaNet state"))?;
            s.memcpy_htod(conv, cd).map_err(cuda_err("restoring a DeltaNet history"))?;
        }
        s.synchronize().map_err(cuda_err("finishing the restore"))?;
        self.recent.clone_from(&c.recent);
        self.pos = c.pos;
        Ok(())
    }

    /// Checks that a copy fits this model, as one read from a file may not.
    fn check_copy(&self, c: &Copied) -> Result<()> {
        ensure!(c.pos <= self.context, "the saved chat has {} tokens, over the limit of {}", c.pos, self.context);
        ensure!(c.recent.len() == self.recent.len() && c.past.len() == self.ngram.as_ref().map_or(0, |g| g.past.len()), "the saved chat's n-gram state has the wrong size");
        let (page, dim) = (page_bytes(self.cfg.n_head_kv, self.q.indexer_head_dim), self.q.indexer_head_dim);
        ensure!(c.kv.len() == self.kv.len(), "the saved chat has {} KV caches, the model {}", c.kv.len(), self.kv.len());
        for (l, pages, open) in &c.kv {
            let fits = self.kv.contains_key(l) && pages.len() == c.pos.div_ceil(PAGE_TOKENS) && pages.iter().all(|p| p.len() == page);
            ensure!(fits && (open.is_empty() || open.len() == 3 * dim), "the saved KV cache of layer {l} doesn't fit {} tokens", c.pos);
            // Blocks can only be picked if their keys were kept while the text was read.
            ensure!(self.context <= self.q.indexer_top_k || c.pos.is_multiple_of(4) || !open.is_empty(), "the saved chat has no block keys; it was saved with a shorter --ctx");
        }
        let dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let layers = &dn.as_ref().context("GPU DeltaNet was never enabled")?.layers;
        ensure!(c.deltanet.len() == layers.len(), "the saved chat has {} DeltaNet states, the model {}", c.deltanet.len(), layers.len());
        for (l, st, conv) in &c.deltanet {
            ensure!(layers.get(l).is_some_and(|(a, b)| a.len() == st.len() && b.len() == conv.len()), "the saved DeltaNet state of layer {l} has the wrong size");
        }
        Ok(())
    }
}

/// The model behind the interface that chats and the server use. It holds one
/// conversation at a time.
pub struct Hosted(Mutex<(Option<u64>, Qwen4Gpu)>);

impl Hosted {
    pub fn new(m: Qwen4Gpu) -> Self {
        Self(Mutex::new((None, m)))
    }

    /// Loads the experts that were used most last time. Returns how many.
    pub fn load_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<usize> {
        self.lock()?.1.gpu.load_hot(path, fingerprint)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, (Option<u64>, Qwen4Gpu)>> {
        self.0.lock().map_err(|_| anyhow!("the model's lock is poisoned"))
    }
}

impl Accel for Hosted {
    fn matvec(&self, _: &str, _: &[f32]) -> Option<Result<Vec<f32>>> {
        None
    }

    fn run_model(&self, seq: u64, pos0: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut g = self.lock()?;
        let (owner, m) = &mut *g;
        if *owner != Some(seq) {
            ensure!(pos0 == 0, "the GPU no longer holds this conversation");
            m.reset()?;
        }
        ensure!(m.pos == pos0, "the GPU is at position {}, the conversation at {pos0}", m.pos);
        // A failed run leaves the state half done, so nobody owns it until it succeeds.
        *owner = None;
        let out = m.forward(tokens, false)?;
        *owner = Some(seq);
        Ok(out.data)
    }

    fn save_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<Option<usize>> {
        self.lock()?.1.gpu.save_hot(path, fingerprint).map(Some)
    }

    fn park(&self, seq: u64) -> Result<Option<Parked>> {
        let g = self.lock()?;
        ensure!(g.0 == Some(seq), "the GPU no longer holds this conversation");
        let c = g.1.copy_out()?;
        Ok(Some(Parked { bytes: c.bytes(), data: Box::new(c) }))
    }

    fn unpark(&self, seq: u64, p: &Parked) -> Result<()> {
        let c = p.data.downcast_ref::<Copied>().context("the saved state is from another kind of model")?;
        let mut g = self.lock()?;
        g.0 = None;
        g.1.copy_in(c)?;
        g.0 = Some(seq);
        Ok(())
    }

    fn write_parked(&self, p: &Parked, w: &mut W) -> Result<()> {
        let c = p.data.downcast_ref::<Copied>().context("the saved state is from another kind of model")?;
        w.usize(c.pos)?;
        w.slice(&c.recent)?;
        w.slice(&c.past)?;
        w.usize(c.deltanet.len())?;
        for (l, st, conv) in &c.deltanet {
            w.usize(*l)?;
            w.slice(st)?;
            w.slice(conv)?;
        }
        w.usize(c.kv.len())?;
        for (l, pages, open) in &c.kv {
            w.usize(*l)?;
            w.usize(pages.len())?;
            pages.iter().try_for_each(|p| w.slice(p))?;
            w.slice(open)?;
        }
        Ok(())
    }

    fn read_parked(&self, r: &mut R) -> Result<Parked> {
        let (pos, recent, past) = (r.usize()?, r.vec()?, r.vec()?);
        let (mut deltanet, mut kv) = (Vec::new(), Vec::new());
        for _ in 0..r.usize()? {
            deltanet.push((r.usize()?, r.vec()?, r.vec()?));
        }
        for _ in 0..r.usize()? {
            let l = r.usize()?;
            let mut pages = Vec::new();
            for _ in 0..r.usize()? {
                pages.push(r.vec()?);
            }
            kv.push((l, pages, r.vec()?));
        }
        let c = Copied { pos, recent, past, deltanet, kv };
        self.lock()?.1.check_copy(&c)?;
        Ok(Parked { bytes: c.bytes(), data: Box::new(c) })
    }

    fn report(&self) -> Option<String> {
        self.lock().ok()?.1.report().ok()
    }
}

/// One expert's work for a group of tokens.
struct ExpertJobs {
    /// Addresses and types of the gate, up and down matrices.
    w: [(u64, WType); 3],
    /// Tokens and the weights of the expert's output for them.
    users: Vec<(u32, f32)>,
}

/// Longest text the model reads.
pub fn max_context(file: &GgufFile) -> Result<usize> {
    Ok(ModelConfig::from_header(&file.header)?.context_length)
}

/// 8-bit keys and values with a scale per 32 values, then an f16 key per block of 4 tokens.
fn page_bytes(nkv: usize, block_key: usize) -> usize {
    block_keys_at(nkv) + PAGE_TOKENS / 4 * block_key * 2
}

/// Where a page's block keys start.
fn block_keys_at(nkv: usize) -> usize {
    2 * PAGE_TOKENS * nkv * (HEAD + HEAD / 32 * 2)
}

/// Copies a tensor to VRAM in a format the kernels read: BF16 matrices as Q8_0,
/// vectors and small tables as f32.
fn upload(gpu: &mut Gpu, file: &GgufFile, name: &str) -> Result<()> {
    let (t, d) = file.tensor_data(name)?;
    let rounded = bf16_to_q8_0(file, name)?;
    let (bytes, ty) = match (&rounded, WType::of(t.ty)) {
        (Some(b), _) => (b.as_slice().into(), WType::Q8),
        (None, Some(ty)) if t.rows() > 1 || ty == WType::F32 => (std::borrow::Cow::from(d), ty),
        _ => {
            let mut v = vec![0.0f32; t.n_elements() as usize];
            row_to_f32(t.ty, d, v.len(), 0, &mut v).with_context(|| format!("reading {name}"))?;
            (v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>().into(), WType::F32)
        }
    };
    let data = gpu.stream.clone_htod(&bytes[..]).map_err(cuda_err(format!("copying {name} to the GPU after {:.2} GB (out of VRAM?)", gpu.bytes as f64 / 1e9)))?;
    gpu.bytes += bytes.len() as u64;
    gpu.tensors.insert(name.to_string(), DevTensor { loc: Loc::Resident { data }, rows: t.rows() as usize, cols: t.cols() as usize, ty });
    Ok(())
}

#[cfg(test)]
#[path = "qwen4_tests.rs"]
mod tests;
