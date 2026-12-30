//! Qwen4 on the GPU. Everything but the experts that miss VRAM runs there, and
//! the residual streams stay there between layers.
//!
//! Follows `crate::reference`, which the tests compare each part with. Attention
//! reads every cached token up to Qwen4's budget of 2,048, and the best-scoring
//! blocks of 4 tokens from there on.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PinnedHostSlice, PushKernelArg, ValidAsZeroBits};

use super::{cuda_err, DevTensor, DnInputs, Gpu, Loc, WType, FREE};
use crate::config::{LayerKind, ModelConfig};
use crate::gguf::{GgmlType, GgufFile};
use crate::image::{position, Patches, Spot, MERGE};
use crate::model::{experts_cpu, top_experts, Accel, Parked};
use crate::persist::{R, W};
use crate::ops::{row_to_f32, sigmoid};
use crate::pace::Verdict;
use crate::qwen4::{bf16_to_q8_0, check_mtp, check_tensors, ngram_rows, NgramConfig, Qwen4Config};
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
// ---- The same products on the tensor cores, for many inputs. They multiply 16-bit
// values and add in 32 bits, so weights and inputs are rounded to 11 bits: much finer
// than the 4 to 8 bits of the weights in the file. Fragment layouts of mma.m16n8k16:
// PTX ISA, "Matrix Fragments for mma.m16n8k16 with floating point type".
struct Tile16 {
    unsigned long long w;      // the tile's first row of weights
    unsigned long long x;      // inputs from half_rows, a row of `cols` values per token
    unsigned long long scale;  // what half_rows divided each input row by
    unsigned long long tok;    // which input rows to use, or 0 for the first n
    unsigned long long y;      // the output of token 0, first row
    int rows, n, cols, stride;
    int from, to;              // the columns to sum over
    int type;                  // as in Tile; 0 = f32
    int pad;
};
#define HK 32
// Weights are multiplied by this, so that small ones keep their precision in 16 bits.
// It leaves room for weights up to 255.
#define UP 256.0f
__device__ __forceinline__ unsigned int half2(float a, float b) {
    return (unsigned int)float_to_half(a) | ((unsigned int)float_to_half(b) << 16);
}
__device__ __forceinline__ void mma16(float* c, const unsigned int* a, const unsigned int* b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned int twice(float v) { return float_to_half(v) * 0x10001u; }
// Two bytes u, in the low byte of each half, as 16-bit (u - 128) * scale. 1024 + u has u
// in its last bits, so no conversion is needed.
__device__ __forceinline__ unsigned int small2(unsigned int u, unsigned int scale) {
    unsigned int v;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(v) : "r"(u | 0x64006400u), "r"(0x64806480u));  // 1024 + 128
    asm("mul.f16x2 %0, %0, %1;" : "+r"(v) : "r"(scale));
    return v;
}
// 16 weights of a row from column c, as stored, and the words that hold their scale.
template <int TYPE> struct Raw;
template <> struct Raw<0> { unsigned int v[8]; };
template <> struct Raw<1> { uint4 head, v; };
template <> struct Raw<3> { unsigned int v[5], head; };
__device__ __forceinline__ void load16(const unsigned char* w, int row, int cols, int c, Raw<3>& r) {
    const unsigned char* b = w + ((size_t)row * (cols >> 5) + (c >> 5)) * 34;
    r.head = *(const unsigned short*)b;
    const unsigned int* q = (const unsigned int*)((size_t)(b + 2 + (c & 31)) & ~(size_t)3);
    #pragma unroll
    for (int i = 0; i < 5; ++i) r.v[i] = q[i];
}
__device__ __forceinline__ void load16(const unsigned char* w, int row, int cols, int c, Raw<1>& r) {
    const unsigned char* b = w + ((size_t)row * (cols >> 8) + (c >> 8)) * 144;
    r.head = *(const uint4*)b;
    r.v = *(const uint4*)(b + 16 + 32 * ((c & 255) >> 6) + (c & 31));
}
__device__ __forceinline__ void load16(const unsigned char* w, int row, int cols, int c, Raw<0>& r) {
    const float4* f = (const float4*)((const float*)w + (size_t)row * cols + c);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 a = f[i];
        r.v[2 * i] = half2(a.x * UP, a.y * UP);
        r.v[2 * i + 1] = half2(a.z * UP, a.w * UP);
    }
}
// The same weights as 16-bit values, times UP.
__device__ __forceinline__ void weights16(const Raw<0>& r, const unsigned char* w, int row, int cols, int c, unsigned int* out) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = r.v[i];
}
__device__ __forceinline__ void weights16(const Raw<3>& r, const unsigned char* w, int row, int cols, int c, unsigned int* out) {
    // Blocks are 34 bytes, so every other one starts in the middle of a word.
    const int shift = (int)(((size_t)w + ((size_t)row * (cols >> 5) + (c >> 5)) * 34 + 2) & 2) * 8;
    const unsigned int d = twice(half_to_float((unsigned short)r.head) * UP);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int q = __funnelshift_r(r.v[i], r.v[i + 1], shift) ^ 0x80808080u;
        out[2 * i] = small2((q & 255u) | ((q << 8) & 0xff0000u), d);
        out[2 * i + 1] = small2(((q >> 16) & 255u) | ((q >> 8) & 0xff0000u), d);
    }
}
__device__ __forceinline__ void weights16(const Raw<1>& r, const unsigned char* w, int row, int cols, int c, unsigned int* out) {
    const int v = c & 255, j = v >> 5;
    // The six-bit scales and lows of the eight groups are packed in 12 bytes.
    const unsigned int a = r.head.y >> (8 * (j & 3)), b = r.head.z >> (8 * (j & 3)), e = r.head.w >> (8 * (j & 3));
    const int s = j < 4 ? a & 63u : (e & 15u) | (((a >> 6) & 3u) << 4);
    const int m = j < 4 ? b & 63u : ((e >> 4) & 15u) | (((b >> 6) & 3u) << 4);
    const float d = half_to_float((unsigned short)(r.head.x & 0xffff)) * s * UP;
    const float low = half_to_float((unsigned short)(r.head.x >> 16)) * m * UP;
    const int shift = (v & 32) ? 4 : 0;
    const unsigned int q[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Rounded once, as scale and low can nearly cancel.
        const unsigned int u = q[i] >> shift;
        #define W4(at) (d * (float)((u >> (at)) & 15u) - low)
        out[2 * i] = half2(W4(0), W4(8));
        out[2 * i + 1] = half2(W4(16), W4(24));
        #undef W4
    }
}
template <int TYPE> __device__ __forceinline__ void gemm16(const Tile16& t) {
    // Two halves per word: [row or token][column / 2]. Groups of four words change places
    // from row to row (`turn`), so that eight rows are read at once from 32 different banks.
    __shared__ __align__(16) unsigned int sw[GT][HK / 2], sx[GT][HK / 2];
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, grp = lane >> 2, q = lane & 3;
    const int line = id >> 1, half = (id & 1) * 16, to = half / 2, put = (line << 1) & 12, turn = (grp << 1) & 12;
    // A warp computes 32 rows x 64 tokens, as 2 x 8 fragments.
    const int row0 = (warp & 3) * 32, tok0 = (warp >> 2) * 64;
    const bool work = row0 < t.rows && tok0 < t.n;
    const unsigned char* w = (const unsigned char*)t.w;
    const unsigned short* x = nullptr;
    if (line < t.n) {
        const size_t at = t.tok ? ((const int*)t.tok)[line] : line;
        x = (const unsigned short*)t.x + at * t.cols;
    }
    const uint4 none = make_uint4(0, 0, 0, 0);
    if (line >= t.rows) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) *(uint4*)&sw[line][(to + 4 * i) ^ put] = none;
    }
    if (!x) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) *(uint4*)&sx[line][(to + 4 * i) ^ put] = none;
    }
    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;
    // The next columns are on their way while the ones before are multiplied.
    Raw<TYPE> raw;
    uint4 xr[2];
    for (int c = t.from; c <= t.to; c += HK) {
        if (c > t.from) {
            // Columns c - HK are in registers now.
            if (line < t.rows) {
                unsigned int v[8];
                weights16(raw, w, line, t.cols, c - HK + half, v);
                *(uint4*)&sw[line][to ^ put] = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4*)&sw[line][(to + 4) ^ put] = make_uint4(v[4], v[5], v[6], v[7]);
            }
            if (x) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) *(uint4*)&sx[line][(to + 4 * p) ^ put] = xr[p];
            }
        }
        if (c < t.to) {
            if (line < t.rows) load16(w, line, t.cols, c + half, raw);
            if (x) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) xr[p] = *(const uint4*)(x + c + half + 8 * p);
            }
        }
        if (c == t.from) continue;
        __syncthreads();
        if (work) {
            unsigned int a[2][2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = row0 + 16 * i + grp;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    a[i][k][0] = sw[r][(8 * k + q) ^ turn]; a[i][k][1] = sw[r + 8][(8 * k + q) ^ turn];
                    a[i][k][2] = sw[r][(8 * k + q + 4) ^ turn]; a[i][k][3] = sw[r + 8][(8 * k + q + 4) ^ turn];
                }
            }
            // No branches here, so that the products overlap.
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int u = tok0 + 8 * j + grp;
                    const unsigned int b[2] = {sx[u][(8 * k + q) ^ turn], sx[u][(8 * k + q + 4) ^ turn]};
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) mma16(acc[i][j], a[i][k], b);
                }
        }
        __syncthreads();
    }
    float* y = (float*)t.y;
    const float* scale = (const float*)t.scale;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            int k = tok0 + 8 * j + 2 * q + e;
            if (k >= t.n) continue;
            float d = scale[t.tok ? ((const int*)t.tok)[k] : k] * (1.0f / UP);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    int r = row0 + 16 * i + grp + 8 * l;
                    if (r < t.rows) y[(size_t)k * t.stride + r] = acc[i][j][2 * l + e] * d;
                }
        }
}
extern "C" __global__ void gemm16_f32(const Tile16* __restrict__ tiles) { gemm16<0>(tiles[blockIdx.x]); }
extern "C" __global__ void gemm16_q4(const Tile16* __restrict__ tiles) { gemm16<1>(tiles[blockIdx.x]); }
extern "C" __global__ void gemm16_q8(const Tile16* __restrict__ tiles) { gemm16<3>(tiles[blockIdx.x]); }
// half_rows: each row of x divided by its largest size, as 16-bit values. One block per row.
extern "C" __global__ void half_rows(const float* __restrict__ x, unsigned short* __restrict__ out,
                                     float* __restrict__ scale, int cols) {
    __shared__ float red[8];
    const float* r = x + (size_t)blockIdx.x * cols;
    unsigned short* o = out + (size_t)blockIdx.x * cols;
    float m = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 256) m = fmaxf(m, fabsf(r[i]));
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
    if (threadIdx.x == 0) scale[blockIdx.x] = m;
    float inv = m > 0.0f ? 1.0f / m : 0.0f;
    for (int i = threadIdx.x; i < cols; i += 256) o[i] = float_to_half(r[i] * inv);
}
// ---- Products of Q8_0 weights with up to 8 inputs. A warp takes one row, or one of
// `parts` ranges of its columns, so that matrices with few rows fill the card too.
#define RT 8
extern "C" __global__ void rows_q8(const unsigned char* __restrict__ w, const float* __restrict__ x,
                                   float* __restrict__ y, int rows, int cols, int T, int parts) {
    __shared__ float red[8][RT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, unit = blockIdx.x * 8 + warp;
    const int row = unit / parts, part = unit % parts, chunks = cols >> 8;
    if (row < rows) {
        const unsigned char* r = w + (size_t)row * chunks * 272 + (lane >> 2) * 34;
        float sum[RT];
        #pragma unroll
        for (int t = 0; t < RT; ++t) sum[t] = 0.0f;
        for (int b = chunks * part / parts, to = chunks * (part + 1) / parts; b < to; ++b) {
            const unsigned char* blk = r + (size_t)b * 272;
            const float d = half_to_float(*(const unsigned short*)blk);
            const unsigned short* q = (const unsigned short*)(blk + 2 + (lane & 3) * 8);
            float v[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned short c = q[i];
                v[2 * i] = d * (float)(signed char)(c & 0xff);
                v[2 * i + 1] = d * (float)(signed char)(c >> 8);
            }
            const float* xb = x + b * 256 + lane * 8;
            #pragma unroll
            for (int t = 0; t < RT; ++t) {
                if (t < T) {
                    const float4* f = (const float4*)(xb + (size_t)t * cols);
                    float4 a = f[0], c = f[1];
                    sum[t] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < RT; ++t)
            if (t < T) {
                float s = warp_sum(sum[t]);
                if (lane == 0) red[warp][t] = s;
            }
    }
    __syncthreads();
    if (lane < T && part == 0 && row < rows) {
        float s = 0.0f;
        for (int p = 0; p < parts; ++p) s += red[warp + p][lane];
        y[(size_t)lane * rows + row] = s;
    }
}
// best_part: each block's share of a row of scores: its largest score, where that is
// (the first of equals), and the sum of exp(score - largest).
extern "C" __global__ void best_part(const float* __restrict__ x, float* __restrict__ out, int cols, int per) {
    __shared__ float red[8], sum[8];
    __shared__ int at[8];
    int b = blockIdx.x, t = blockIdx.y, id = threadIdx.x, lane = id & 31, warp = id >> 5;
    const float* r = x + (size_t)t * cols;
    const int from = b * per, to = min(cols, from + per);
    float m = -3.4e38f;
    int i = 0x7fffffff;
    // A NaN makes the sum NaN, which the caller checks.
    for (int c = from + id; c < to; c += 256) if (r[c] > m) { m = r[c]; i = c; }
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, o);
        int i2 = __shfl_down_sync(0xffffffffu, i, o);
        if (m2 > m || (m2 == m && i2 < i)) { m = m2; i = i2; }
    }
    if (lane == 0) { red[warp] = m; at[warp] = i; }
    __syncthreads();
    m = red[0]; i = at[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) if (red[k] > m || (red[k] == m && at[k] < i)) { m = red[k]; i = at[k]; }
    float s = 0.0f;
    for (int c = from + id; c < to; c += 256) s += expf(r[c] - m);
    s = block_sum256(s, sum);
    if (id == 0) {
        float* o = out + ((size_t)t * gridDim.x + b) * 3;
        o[0] = m; o[1] = (float)i; o[2] = s;
    }
}
// add_parts: y[i] = the sum of `parts` buffers of `len` values, one after the other.
extern "C" __global__ void add_parts(const float* __restrict__ in, float* __restrict__ y, int len, int parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float s = 0.0f;
    for (int p = 0; p < parts; ++p) s += in[(size_t)p * len + i];
    y[i] = s;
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
// `stride`: values from one head to the next in x. `places`: three positions for each
// token, which the pairs of values take in turn, or null for pos0, pos0 + 1, ...
extern "C" __global__ void head_norm_rope(const float* __restrict__ x, const float* __restrict__ w,
                                          const float* __restrict__ freqs, float* __restrict__ out,
                                          int heads, int stride, int half, int pos0, float eps, int HD, const int* __restrict__ places) {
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
        const int i = d < half ? d : d - half;
        sincosf((float)(places ? places[3 * t + i % 3] : pos0 + t) * freqs[i], &s, &c);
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
// Attention on the tensor cores. A block takes one token, one KV head with its 8 query
// heads, and one range of positions, AT positions at a time. The order of the values in
// a dot product is free, so each thread reads its keys and values from VRAM in one piece:
//   scores: a warp takes 16 positions. Thread (g, q) holds the keys of positions g and
//   g + 8, values 64q to 64q + 63.
//   outputs: a warp takes 32 of the 256 values. Thread (g, q) holds values 4g to 4g + 3
//   at positions 16k + 4q to 16k + 4q + 3, for k below 8.
#define AT 128
// Keeps small values and small shares of the softmax precise in 16 bits.
#define VUP 1024.0f
// Two signed bytes, given as u = byte + 128 in the low byte of each half, as 16-bit values.
__device__ __forceinline__ unsigned int bytes2(unsigned int u) {
    unsigned int v;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(v) : "r"(u | 0x64006400u), "r"(0x64806480u));
    return v;
}
__device__ __forceinline__ unsigned int mul2(unsigned int a, unsigned int b) {
    unsigned int v;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b));
    return v;
}
template <bool PICK>
__device__ __forceinline__ void attn_tiles(const float* __restrict__ q, const unsigned char* const* __restrict__ pages,
                                           float* __restrict__ part_o, float* __restrict__ part_ml, int pos0, int nh,
                                           int nkv, float scale, int per_split, const int* __restrict__ picked, int budget) {
    const int HD = 256;
    const float NEG_INF = __int_as_float(0xff800000);
    __shared__ __align__(16) uint2 sq[16][32];     // queries: [k][thread], four values each
    __shared__ __align__(16) float sp[8][32][4];   // scores, then softmax: [k][thread][position]
    __shared__ __align__(16) float sv[8][AT];      // scale of the values: [warp][position]
    __shared__ unsigned int skr[8][AT];            // scale of the keys over the row's largest, twice
    __shared__ float skm[AT];                      // that largest scale
    __shared__ unsigned long long at[AT], sc[AT];  // addresses of a position's keys and scales
    __shared__ float red[8][8];
    const int kvh = blockIdx.x, t = blockIdx.y, split = blockIdx.z, T = gridDim.y;
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, g = lane >> 2, qq = lane & 3;
    // With PICK, a token reads its picked blocks of 4 positions, then the unfinished
    // block; j counts through those.
    const int done = (pos0 + t + 1) / 4, in_picked = min(done, budget) * 4;
    const int n_pos = PICK ? in_picked + (pos0 + t + 1) % 4 : pos0 + t + 1;
    const int begin = split * per_split, end = min(n_pos, begin + per_split);
    const size_t all = (size_t)KV_PAGE * nkv;
    {
        // 2048 query values, 8 a thread: k = 2 (id / 32) and the next one.
        const float* mine = q + (((size_t)t * nh + kvh * 8 + g) * HD + 64 * qq);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = 2 * warp + i;
            const float4 v = *(const float4*)(mine + 4 * k);
            sq[k][lane] = make_uint2(half2(v.x, v.y), half2(v.z, v.w));
        }
    }
    // For the thread's two heads, 2 qq and 2 qq + 1: the softmax so far.
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f}, acc[2][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] = acc[1][i] = 0.0f;

    for (int j0 = begin; j0 < end; j0 += AT) {
        __syncthreads();
        if (id < AT) {
            // Rows past the end read the first one, and get no share.
            int j = j0 + id < end ? j0 + id : j0;
            if (PICK) j = j < in_picked ? picked[(size_t)t * budget + j / 4] * 4 + j % 4 : done * 4 + j - in_picked;
            const unsigned char* page = pages[j / KV_PAGE];
            const size_t row = (size_t)(j % KV_PAGE) * nkv + kvh;
            at[id] = (unsigned long long)(page + row * HD);
            sc[id] = (unsigned long long)(page + 2 * all * HD + row * 16);
        }
        __syncthreads();
        uint4 key[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4* k = (const uint4*)(at[16 * warp + g + 8 * r] + 64 * qq);
            #pragma unroll
            for (int i = 0; i < 4; ++i) key[r][i] = k[i];
        }
        unsigned int val[8][4];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                val[k][i] = *(const unsigned int*)(at[16 * k + 4 * qq + i] + all * HD + 32 * warp + 4 * g);
        {
            const int r = id & (AT - 1);
            const uint4 h = *(const uint4*)(sc[r] + (id < AT ? 0 : all * 16));
            const unsigned int w[4] = {h.x, h.y, h.z, h.w};
            float d[8], top = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { d[i] = half_to_float((unsigned short)(w[i >> 1] >> (16 * (i & 1)))); top = fmaxf(top, d[i]); }
            if (id < AT) {
                const float inv = top > 0.0f ? 1.0f / top : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) skr[i][r] = twice(d[i] * inv);
                skm[r] = top * scale;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sv[i][r] = d[i] * VUP;
            }
        }
        __syncthreads();
        // Scores of positions g and g + 8 of the warp's 16, for two heads.
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int p0 = 16 * warp + g;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned int r0 = skr[2 * qq + half][p0], r1 = skr[2 * qq + half][p0 + 8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int k = 8 * half + c;
                const uint4 x0 = key[0][k >> 2], x1 = key[1][k >> 2];
                const unsigned int u0 = ((k & 3) == 0 ? x0.x : (k & 3) == 1 ? x0.y : (k & 3) == 2 ? x0.z : x0.w) ^ 0x80808080u;
                const unsigned int u1 = ((k & 3) == 0 ? x1.x : (k & 3) == 1 ? x1.y : (k & 3) == 2 ? x1.z : x1.w) ^ 0x80808080u;
                const unsigned int a[4] = {
                    mul2(bytes2((u0 & 255u) | ((u0 << 8) & 0xff0000u)), r0), mul2(bytes2((u1 & 255u) | ((u1 << 8) & 0xff0000u)), r1),
                    mul2(bytes2(((u0 >> 16) & 255u) | ((u0 >> 8) & 0xff0000u)), r0), mul2(bytes2(((u1 >> 16) & 255u) | ((u1 >> 8) & 0xff0000u)), r1)};
                const uint2 qs = sq[k][lane];
                const unsigned int b[2] = {qs.x, qs.y};
                mma16(s, a, b);
            }
        }
        float top[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            s[e] = j0 + p0 < end ? s[e] * skm[p0] : NEG_INF;
            s[2 + e] = j0 + p0 + 8 < end ? s[2 + e] * skm[p0 + 8] : NEG_INF;
            top[e] = fmaxf(s[e], s[2 + e]);
            #pragma unroll
            for (int o = 16; o > 2; o >>= 1) top[e] = fmaxf(top[e], __shfl_xor_sync(0xffffffffu, top[e], o));
            if (g == 0) red[warp][2 * qq + e] = top[e];
        }
        __syncthreads();
        float corr[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            float mn = m[e];
            #pragma unroll
            for (int i = 0; i < 8; ++i) mn = fmaxf(mn, red[i][2 * qq + e]);
            corr[e] = expf(m[e] - mn);
            m[e] = mn;
            // exp(-inf) is 0.
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float p = expf(s[2 * r + e] - mn);
                const int pos = g + 8 * r;
                sp[warp][(2 * qq + e) * 4 + (pos >> 2)][pos & 3] = p;
                sum += p;
            }
            #pragma unroll
            for (int o = 16; o > 2; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            top[e] = sum;
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 2; ++e) if (g == 0) red[warp][2 * qq + e] = top[e];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][c] *= corr[c & 1];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 p = *(const float4*)sp[k][lane], d = *(const float4*)&sv[warp][16 * k + 4 * qq];
            const unsigned int b[2] = {half2(p.x * d.x, p.y * d.y), half2(p.z * d.z, p.w * d.w)};
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                // Bytes 2i and 2i + 1 of the four positions.
                #define V2(x, y, by) bytes2(((((x) >> (8 * (by))) & 255u) | ((((y) >> (8 * (by))) & 255u) << 16)) ^ 0x800080u)
                const unsigned int a[4] = {V2(val[k][0], val[k][1], 2 * i), V2(val[k][0], val[k][1], 2 * i + 1),
                                           V2(val[k][2], val[k][3], 2 * i), V2(val[k][2], val[k][3], 2 * i + 1)};
                #undef V2
                mma16(acc[i], a, b);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum += red[i][2 * qq + e];
            l[e] = l[e] * corr[e] + sum;
        }
    }
    const size_t base = ((size_t)split * T + t) * nh + kvh * 8 + 2 * qq;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        float* o = part_o + (base + e) * HD + 32 * warp + 4 * g;
        #pragma unroll
        for (int i = 0; i < 2; ++i) { o[2 * i] = acc[i][e] * (1.0f / VUP); o[2 * i + 1] = acc[i][2 + e] * (1.0f / VUP); }
        if (warp == 0 && g == 0) { part_ml[(base + e) * 2] = m[e]; part_ml[(base + e) * 2 + 1] = l[e]; }
    }
}
extern "C" __global__ __launch_bounds__(256, 2) void attn_all(const float* __restrict__ q, const unsigned char* const* __restrict__ pages,
                                          float* __restrict__ part_o, float* __restrict__ part_ml, int pos0, int nh,
                                          int nkv, float scale, int per_split) {
    attn_tiles<false>(q, pages, part_o, part_ml, pos0, nh, nkv, scale, per_split, nullptr, 0);
}
// The same, over picked blocks: `picked` lists up to `budget` for each token.
extern "C" __global__ __launch_bounds__(256, 2) void attn_picked(const float* __restrict__ q, const unsigned char* const* __restrict__ pages,
                                             float* __restrict__ part_o, float* __restrict__ part_ml, int pos0, int nh,
                                             int nkv, float scale, int per_split, const int* __restrict__ picked, int budget) {
    attn_tiles<true>(q, pages, part_o, part_ml, pos0, nh, nkv, scale, per_split, picked, budget);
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
                                    int dim, int nkv, int half, int first, float eps, int turn, const int* __restrict__ places) {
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
        const int i = d < half ? d : d - half;
        sincosf((float)(places ? places[3 * b + i % 3] : turn + 4 * b) * freqs[i], &s, &c);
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
// mtp_join: out[t][s] = the token's embedding, then its stream s.
extern "C" __global__ void mtp_join(const float* __restrict__ e, const float* __restrict__ h,
                                    float* __restrict__ out, int streams, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    for (int s = 0; s < streams; ++s) {
        size_t row = (size_t)t * streams + s;
        out[2 * row * hidden + i] = e[(size_t)t * hidden + i];
        out[(2 * row + 1) * hidden + i] = h[row * hidden + i];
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
// ---- Few tokens at once: the GPU picks the experts and starts those in VRAM itself.
struct MoePlan {
    unsigned long long shared[3];     // the shared expert's gate, up and down matrices
    unsigned long long slots;         // the layer's first slot in the expert cache
    unsigned long long slot_bytes, off[3];
    int shared_ty[3], ty[3];
    int experts, used, hidden, pad;
    short slot[256];                  // each expert's slot, or -1
};
struct MoePick { int expert; float weight; };
// moe_route: token t's experts, best first (on a tie the lower number), with softmax
// weights that sum to 1. Its jobs are the shared expert, then one for each pick, with
// address 0 where the expert isn't in VRAM. Weights are NaN if a score isn't finite.
extern "C" __global__ void moe_route(const float* __restrict__ scores, const float* __restrict__ x,
                                     const float* __restrict__ gate, MoeJob* __restrict__ jobs,
                                     MoePick* __restrict__ picks, const MoePlan p) {
    __shared__ float s[256], red[8];
    const int t = blockIdx.x, id = threadIdx.x;
    const bool real = id < p.experts;
    const float score = real ? scores[(size_t)t * p.experts + id] : 0.0f;
    // NaN ranks last: every rank must have one expert, or jobs stay unwritten.
    const float v = score == score ? score : -3.4e38f;
    s[id] = v;
    float g = 0.0f;
    for (int i = id; i < p.hidden; i += 256) g += x[(size_t)t * p.hidden + i] * gate[i];
    g = block_sum256(g, red);
    const float bad = block_sum256(score * 0.0f, red);
    int rank = 0;
    float top = s[0];
    for (int i = 0; i < p.experts; ++i) { rank += s[i] > v || (s[i] == v && i < id); top = fmaxf(top, s[i]); }
    const bool in = real && rank < p.used;
    const float e = expf(v - top), all = block_sum256(in ? e : 0.0f, red);
    MoeJob j;
    j.t = t; j.pad = 0;
    if (in) {
        const float w = e / all + bad;
        MoePick k; k.expert = id; k.weight = w;
        picks[(size_t)t * p.used + rank] = k;
        const int slot = p.slot[id];
        const unsigned long long at = p.slots + slot * p.slot_bytes;
        j.gate = slot < 0 ? 0 : at + p.off[0]; j.up = at + p.off[1]; j.down = at + p.off[2];
        j.w = w; j.gty = p.ty[0]; j.uty = p.ty[1]; j.dty = p.ty[2];
        jobs[(size_t)t * (p.used + 1) + 1 + rank] = j;
    }
    if (id == 0) {
        j.gate = p.shared[0]; j.up = p.shared[1]; j.down = p.shared[2];
        j.w = sigmoidf(g); j.gty = p.shared_ty[0]; j.uty = p.shared_ty[1]; j.dty = p.shared_ty[2];
        jobs[(size_t)t * (p.used + 1)] = j;
    }
}
// moe_sum: out[t] = the outputs of token t's jobs, `per` for each token.
extern "C" __global__ void moe_sum(const MoeJob* __restrict__ jobs, const float* __restrict__ ys,
                                   float* __restrict__ out, int per, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    float s = 0.0f;
    for (int k = t * per; k < (t + 1) * per; ++k) if (jobs[k].gate) s += ys[(size_t)k * hidden + i];
    out[(size_t)t * hidden + i] = s;
}
// moe_late: adds what the CPU computed, and the outputs of `n` jobs in any order.
extern "C" __global__ void moe_late(const float* __restrict__ cpu, const MoeJob* __restrict__ jobs,
                                    const float* __restrict__ ys, float* __restrict__ out, int n, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hidden) return;
    float s = cpu[(size_t)t * hidden + i];
    for (int k = 0; k < n; ++k) if (jobs[k].t == t) s += ys[(size_t)k * hidden + i];
    out[(size_t)t * hidden + i] += s;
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
const GEMM_FROM: usize = 9;
/// VRAM left for the buffers of a pass.
const SCRATCH: u64 = 250_000_000;
/// Pinned RAM takes a hundredth of its size in VRAM: the driver keeps a page
/// table there.
const PIN_SHARE: u64 = 100;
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
    /// For f32, Q4 and Q8 weights.
    gemm16: [CudaFunction; 3],
    half_rows: CudaFunction,
    add_parts: CudaFunction,
    rows_q8: CudaFunction,
    best_part: CudaFunction,
    hc_split: CudaFunction,
    hc_mix: CudaFunction,
    hc_combine: CudaFunction,
    head_norm_rope: CudaFunction,
    kv_store: CudaFunction,
    attn_all: CudaFunction,
    attn_picked: CudaFunction,
    qsa_pool: CudaFunction,
    qsa_pick: CudaFunction,
    attn_gate: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    moe_route: CudaFunction,
    moe_sum: CudaFunction,
    moe_late: CudaFunction,
    moe_act: CudaFunction,
    moe_add: CudaFunction,
    mtp_join: CudaFunction,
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
unsafe impl DeviceRepr for Tile {}

/// One block's work in the `gemm16` kernel. Addresses are in VRAM.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Tile16 {
    w: u64,
    x: u64,
    scale: u64,
    tok: u64,
    y: u64,
    rows: i32,
    n: i32,
    cols: i32,
    stride: i32,
    from: i32,
    to: i32,
    ty: i32,
    pad: i32,
}

// SAFETY: plain numbers in C layout, the same as the kernel's struct.
unsafe impl DeviceRepr for Tile16 {}

/// What `moe_route` needs to know about a layer. Addresses are in VRAM.
#[repr(C)]
#[derive(Clone, Copy)]
struct MoePlan {
    shared: [u64; 3],
    slots: u64,
    slot_bytes: u64,
    off: [u64; 3],
    shared_ty: [i32; 3],
    ty: [i32; 3],
    experts: i32,
    used: i32,
    hidden: i32,
    pad: i32,
    slot: [i16; 256],
}
// SAFETY: plain numbers, laid out like the kernel's struct (64-bit fields first).
unsafe impl DeviceRepr for MoePlan {}

/// One matrix job of `moe_gate_up` and `moe_down`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeJob {
    w: [u64; 3],
    t: i32,
    weight: f32,
    ty: [i32; 3],
    pad: i32,
}
// SAFETY: plain numbers, laid out like the kernel's struct (64-bit fields first).
unsafe impl DeviceRepr for MoeJob {}

/// Where the GPU leaves what the CPU needs of an expert layer.
struct Mail {
    stream: Arc<CudaStream>,
    /// Pairs of an expert's number and its weight's bits.
    picks: PinnedHostSlice<u32>,
    inputs: PinnedHostSlice<f32>,
}

/// Rows of inputs as 16-bit values, and what each row was divided by.
struct Halves {
    x: CudaSlice<u16>,
    scale: CudaSlice<f32>,
}

/// Kernels for a product: by rows for up to 8 inputs, the older ones for few inputs,
/// and tiles for many.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Rows,
    #[cfg(test)]
    Few,
    Tiles,
}

/// Rows are split over their columns while there are no more pieces than this.
const ROW_PARTS: usize = 4096;

/// Tiles that keep the whole card busy. With fewer, columns are split too.
const BUSY: usize = 152;

/// A matrix as the kernels see it: type code and bytes per row.
fn layout(ty: WType, cols: usize) -> Result<(i32, usize)> {
    Ok(match ty {
        WType::F32 => (0, cols * 4),
        WType::Q4K => (1, cols / 256 * 144),
        WType::Q8 => (3, cols / 32 * 34),
        WType::Q6K | WType::Q40 => bail!("the batched kernel doesn't read {ty:?}"),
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
    /// Raw block keys of the last pass that can be undone, and their first position.
    raw: Option<(usize, CudaSlice<f32>)>,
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

#[derive(Clone, Copy)]
pub struct Options {
    /// VRAM to use, in bytes.
    pub vram: u64,
    /// Longest text, in tokens.
    pub context: usize,
    /// Experts kept in VRAM per layer; `None` takes what fits.
    pub experts: Option<usize>,
    /// The file with the MTP block, and the most tokens to guess ahead with it.
    /// A check of more tokens than that takes longer to undo.
    pub mtp: Option<(&'static GgufFile, usize)>,
    /// RAM to pin, in bytes, for missed experts the GPU may take from the CPU
    /// (0: the CPU computes them all).
    pub pin: u64,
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
    mtp: Option<drafts::Mtp>,
    /// Most tokens to guess ahead.
    max_drafts: usize,
    undo: Option<drafts::Undo>,
    /// The last tokens, as many as the longest n-gram looks back.
    recent: Vec<u32>,
    mail: Mutex<Mail>,
    /// Room for two rounds of experts that are in VRAM for one call only.
    ring: Mutex<[CudaSlice<u8>; 2]>,
    pos: usize,
    /// The pictures in the text.
    spots: Vec<Spot>,
    /// Opens pictures, once given its file.
    pub eyes: Option<Arc<Eyes>>,
    /// During a pass: the first token of each of its pictures, and what the model reads there.
    seen: Vec<(usize, Rows)>,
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
            gemm16: [f("gemm16_f32")?, f("gemm16_q4")?, f("gemm16_q8")?],
            half_rows: f("half_rows")?,
            add_parts: f("add_parts")?,
            rows_q8: f("rows_q8")?,
            best_part: f("best_part")?,
            hc_split: f("hc_split")?,
            hc_mix: f("hc_mix")?,
            hc_combine: f("hc_combine")?,
            head_norm_rope: f("head_norm_rope")?,
            kv_store: f("kv_store")?,
            attn_all: f("attn_all")?,
            attn_picked: f("attn_picked")?,
            qsa_pool: f("qsa_pool")?,
            qsa_pick: f("qsa_pick")?,
            attn_gate: f("attn_gate")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            moe_route: f("moe_route")?,
            moe_sum: f("moe_sum")?,
            moe_late: f("moe_late")?,
            moe_act: f("moe_act")?,
            moe_add: f("moe_add")?,
            mtp_join: f("mtp_join")?,
        };
        let skip = |n: &str| n.contains("_exps.") || !sparse && n.contains(".indexer.") || n == "token_embd.weight" || n == NGRAM_TABLE;
        let in_main = |n: &str| n.strip_prefix("blk.").and_then(|r| r.split('.').next()).is_none_or(|i| i.parse::<usize>().is_ok_and(|i| i < cfg.n_layers));
        for t in file.header.tensors.iter().filter(|t| !skip(&t.name) && in_main(&t.name)) {
            upload(&mut gpu, file, &t.name)?;
            file.release(file.tensor_offset(&t.name)?, t.size_bytes()? as usize);
        }
        if let Some((mtp, _)) = o.mtp {
            check_mtp(&mtp.header, &cfg, &q)?;
            let prefix = format!("blk.{}.", cfg.n_layers);
            for t in mtp.header.tensors.iter().filter(|t| t.name.starts_with(&prefix) && !skip(&t.name)) {
                upload(&mut gpu, mtp, &t.name)?;
                mtp.release(mtp.tensor_offset(&t.name)?, t.size_bytes()? as usize);
            }
        }
        // The file of each layer with experts: the MTP block comes last.
        let files: Vec<_> = std::iter::repeat_n(file, cfg.n_layers).chain(o.mtp.map(|m| m.0)).collect();
        let max_drafts = o.mtp.map_or(0, |m| m.1);
        let kind = |k| (0..cfg.n_layers).filter(|&i| cfg.layer_kind(i) == k).collect::<Vec<_>>();
        gpu.enable_deltanet(&kind(LayerKind::DeltaNet), cfg.ssm_groups, cfg.ssm_dt_rank, d, d, cfg.ssm_conv_kernel, cfg.rms_eps, true, max_drafts, true)?;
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
        ensure!((cfg.n_expert_used..=256).contains(&cfg.n_expert), "the GPU picks from up to 256 experts per layer, not {}", cfg.n_expert);
        let ctx = gpu.stream.context();
        // Normal cached memory: the CPU reads it. SAFETY: read only after a copy fills it.
        let mail = unsafe {
            Mail {
                stream: ctx.new_stream().map_err(cuda_err("making a stream for expert choices"))?,
                picks: ctx.alloc_pinned_with_flags(GROUP_FROM * cfg.n_expert_used * 2, 0).map_err(cuda_err("pinning RAM for expert choices"))?,
                inputs: ctx.alloc_pinned_with_flags(GROUP_FROM * cfg.hidden, 0).map_err(cuda_err("pinning RAM for expert inputs"))?,
            }
        };

        let mut attention = kind(LayerKind::Attention);
        if o.mtp.is_some() {
            attention.push(cfg.n_layers);
        }
        let page = page_bytes(cfg.n_head_kv, dim) as u64;
        let pages = attention.len() * o.context.div_ceil(PAGE_TOKENS);
        let mut slot = 0;
        for part in ["gate", "up", "down"] {
            let sizes = files.iter().enumerate().map(|(i, file)| file.header.tensor(&format!("blk.{i}.ffn_{part}_exps.weight")).context("an expert tensor is missing")?.size_bytes());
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
        let room = o.vram.min(total as u64).saturating_sub(used + kv + SCRATCH + if o.pin > 0 { super::split::MOST as u64 * slot + o.pin / PIN_SHARE } else { 0 });
        let fits = (room / (slot * files.len() as u64)) as usize;
        let experts = o.experts.unwrap_or(fits).min(cfg.n_expert);
        ensure!(experts >= 1 && experts <= fits.max(1), "{experts} experts per layer don't fit in {:.2} GB of VRAM; there is room for {fits}", o.vram as f64 / 1e9);
        ensure!(!share || pages + LEAST_EXPERTS * files.len() <= experts * files.len(), "a text of {} tokens leaves fewer than {LEAST_EXPERTS} experts per layer in {:.2} GB of VRAM; lower --ctx", o.context, o.vram as f64 / 1e9);
        gpu.enable_experts(files, experts, 0, 0, super::CachePolicy::QWEN4)?;
        if o.pin > 0 {
            gpu.enable_split(o.pin)?;
        }
        let recent = q.ngram.as_ref().map_or(vec![], |g| vec![g.eos_token; g.size - 1]);
        let kv = attention.into_iter().map(|i| (i, PagedKv::default())).collect();
        let least_free = gpu.mem_info()?.0.into();
        let mtp = o.mtp.map(|(file, _)| drafts::Mtp { file, last: None });
        Ok(Self { gpu, file, cfg, q, k, kv, freqs, ngram, mtp, max_drafts, undo: None, recent, mail: Mutex::new(mail), ring, pos: 0, spots: vec![], eyes: None, seen: vec![], context: o.context, share, experts_per_layer: experts, profile: o.profile, times: vec![], since: Instant::now(), least_free })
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
        self.spots.clear();
        self.undo = None;
        if let Some(m) = &mut self.mtp {
            m.last = None;
        }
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
        self.undo = None;
        let mut out = Rows::zeros(0, self.cfg.vocab);
        self.run(tokens, all, &mut |m, scores, _| {
            out.data.extend(m.fetch(scores)?);
            Ok(())
        })?;
        ensure!(out.data.iter().all(|v| v.is_finite()), "the output has NaN or infinity");
        Ok(out)
    }

    /// `forward` for a text with pictures. Each starts at one of the tokens, and takes the
    /// place of `Patches::tokens` of them.
    pub fn forward_pictures(&mut self, tokens: &[u32], pictures: &[(usize, Patches)], all: bool) -> Result<Rows> {
        let eyes = self.eyes.clone().context("no vision file was given")?;
        let (mut seen, mut spots, mut free) = (vec![], self.spots.clone(), 0);
        for (at, p) in pictures {
            ensure!(*at >= free && at + p.tokens() <= tokens.len(), "a picture of {} tokens doesn't fit at token {at} of {}", p.tokens(), tokens.len());
            free = at + p.tokens();
            spots.push(Spot { at: self.pos + at, rows: p.rows / MERGE, cols: p.cols / MERGE });
            seen.push((self.pos + at, self.see(&eyes, p).context("looking at a picture")?));
        }
        (self.spots, self.seen) = (spots, seen);
        let out = self.forward(tokens, all);
        self.seen.clear();
        out
    }

    /// Positions of tokens `pos`, `pos + step`, ... for the rotations: the first, when the
    /// others follow it, or three for each of the `n` tokens.
    fn places(&self, pos: usize, n: usize, step: usize) -> Result<(i32, Option<CudaSlice<i32>>)> {
        let first = position(&self.spots, pos)[0] as i32;
        if !self.spots.iter().any(|s| s.at < pos + n * step && pos < s.at + s.rows * s.cols) {
            return Ok((first, None));
        }
        let all: Vec<i32> = (0..n).flat_map(|i| position(&self.spots, pos + i * step)).map(|p| p as i32).collect();
        Ok((first, Some(self.gpu.stream.clone_htod(&all).map_err(cuda_err("copying positions"))?)))
    }

    /// Runs tokens and hands the scores of all of them, or of the last one, to `take`,
    /// a few tokens at a time.
    fn run(&mut self, tokens: &[u32], all: bool, take: &mut dyn FnMut(&Self, &CudaSlice<f32>, usize) -> Result<()>) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens to run");
        if tokens.len() > MAX_BATCH {
            self.gpu.trim_pool()?;
        }
        self.since = Instant::now();
        let groups = tokens.len().div_ceil(GROUP);
        for (b, chunk) in tokens.chunks(GROUP).enumerate() {
            self.check_room(chunk.len())?;
            let mut x = self.send(&self.embed(chunk, self.pos, self.q.hc_count)?)?;
            let rows = self.start_ngram(chunk);
            for i in 0..self.cfg.n_layers {
                self.layer(i, &mut x, chunk.len(), &rows).with_context(|| format!("layer {i} at positions {}..{}", self.pos, self.pos + chunk.len()))?;
            }
            self.learn(chunk, &x).context("MTP block")?;
            self.pos += chunk.len();
            if all || b + 1 == groups {
                // A few rows at a time: one row of scores takes 1 MB.
                let first = if all { 0 } else { chunk.len() - 1 };
                for from in (first..chunk.len()).step_by(16) {
                    let to = (from + 16).min(chunk.len());
                    let (h, _) = self.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", &x.slice(from * self.wide()..to * self.wide()), to - from, false)?;
                    take(self, &self.mul("output.weight", &h, to - from)?, to - from)?;
                }
                self.lap("output head")?;
            }
            self.keep_streams(x);
            self.least_free.set(self.least_free.get().min(self.gpu.mem_info()?.0));
        }
        Ok(())
    }

    /// The best token of each row of scores, and its probability.
    fn best(&self, scores: &CudaSlice<f32>, n: usize) -> Result<Vec<(u32, f32)>> {
        const BLOCKS: usize = 64;
        let cols = self.cfg.vocab;
        ensure!(scores.len() == n * cols, "{} scores for {n} tokens", scores.len());
        let mut parts = self.gpu.scratch(3 * BLOCKS * n, "best tokens")?;
        let (cols_i, per) = (cols as i32, cols.div_ceil(BLOCKS) as i32);
        let mut l = self.gpu.stream.launch_builder(&self.k.best_part);
        l.arg(scores).arg(&mut parts).arg(&cols_i).arg(&per);
        // SAFETY: scores holds n * cols values, parts 3 for each block.
        unsafe { l.launch(grid(BLOCKS, n, 1)) }.map_err(cuda_err("launching best_part"))?;
        let rows = self.fetch(&parts)?;
        rows.chunks_exact(3 * BLOCKS)
            .map(|r| {
                let (max, at) = r.chunks_exact(3).fold((f32::NEG_INFINITY, 0.0), |m, p| if p[0] > m.0 { (p[0], p[1]) } else { m });
                let sum: f32 = r.chunks_exact(3).filter(|p| p[1] < cols as f32).map(|p| p[2] * (p[0] - max).exp()).sum();
                ensure!(sum.is_finite() && r.chunks_exact(3).all(|p| !p[2].is_nan()), "the output has NaN or infinity");
                Ok((at as u32, 1.0 / sum))
            })
            .collect()
    }

    /// The embeddings of tokens at `pos..`, each `times` times.
    fn embed(&self, tokens: &[u32], pos: usize, times: usize) -> Result<Vec<f32>> {
        let (t, d) = self.file.tensor_data("token_embd.weight")?;
        let mut x = Vec::with_capacity(tokens.len() * times * self.cfg.hidden);
        let mut e = vec![0.0; self.cfg.hidden];
        for (i, &id) in tokens.iter().enumerate() {
            ensure!((id as u64) < t.rows(), "token {id} is outside the vocabulary of {}", t.rows());
            let e = match self.seen.iter().find(|(at, r)| (*at..at + r.len()).contains(&(pos + i))) {
                Some((at, r)) => r.row(pos + i - at),
                None => {
                    row_to_f32(t.ty, d, e.len(), id as usize, &mut e)?;
                    &e
                }
            };
            (0..times).for_each(|_| x.extend_from_slice(e));
        }
        Ok(x)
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
                LayerKind::DeltaNet => {
                    self.keep_deltanet(i, &h, m)?;
                    self.deltanet(i, &h, m)?
                }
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

    /// Runs tiles of the `gemm16` kernel.
    ///
    /// # Safety
    /// As for `gemm`.
    unsafe fn gemm16(&self, tiles: &[Tile16]) -> Result<()> {
        // One kernel for each type of weights.
        for (ty, kernel) in [0, 1, 3].into_iter().zip(&self.k.gemm16) {
            let some: Vec<Tile16> = tiles.iter().filter(|t| t.ty == ty).copied().collect();
            if some.is_empty() {
                continue;
            }
            let table = self.gpu.stream.clone_htod(&some).map_err(cuda_err("copying the tile table"))?;
            let mut l = self.gpu.stream.launch_builder(kernel);
            l.arg(&table);
            l.launch(grid(some.len(), 1, 1)).map_err(cuda_err(format!("launching {} matrix tiles", some.len())))?;
        }
        Ok(())
    }

    /// `n` rows of `cols` inputs for `gemm16`.
    fn halves(&self, x: &CudaView<f32>, n: usize, cols: usize) -> Result<Halves> {
        ensure!(x.len() >= n * cols, "{} values for {n} rows of {cols}", x.len());
        let s = &self.gpu.stream;
        // SAFETY: half_rows writes every value before anything reads it.
        let half = unsafe { s.alloc::<u16>(n * cols) }.map_err(cuda_err("allocating 16-bit inputs"))?;
        let mut out = Halves { x: half, scale: self.gpu.scratch(n, "input scales")? };
        let cols_i = cols as i32;
        let mut l = s.launch_builder(&self.k.half_rows);
        l.arg(x).arg(&mut out.x).arg(&mut out.scale).arg(&cols_i);
        // SAFETY: x and out.x hold n * cols values, out.scale n.
        unsafe { l.launch(grid(n, 1, 1)) }.map_err(cuda_err("launching half_rows"))?;
        Ok(out)
    }

    /// W x for `n` tokens.
    fn mul(&self, name: &str, x: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        self.mul_with(name, x, n, if n < GEMM_FROM { Way::Rows } else { Way::Tiles })
    }

    fn mul_with(&self, name: &str, x: &CudaSlice<f32>, n: usize, way: Way) -> Result<CudaSlice<f32>> {
        let (w, t) = self.gpu.resident(name)?;
        ensure!(x.len() == n * t.cols, "{name} takes {n} x {} values, got {}", t.cols, x.len());
        let mut y = self.gpu.scratch(n * t.rows, name)?;
        if way == Way::Rows && t.ty == WType::Q8 && t.cols.is_multiple_of(256) && n <= 8 {
            let parts = [8, 4, 2].into_iter().find(|p| (t.cols / 256).is_multiple_of(*p) && t.rows * p <= ROW_PARTS).unwrap_or(1);
            let (rows, cols, n_i, parts_i) = (t.rows as i32, t.cols as i32, n as i32, parts as i32);
            let mut l = self.gpu.stream.launch_builder(&self.k.rows_q8);
            l.arg(w).arg(x).arg(&mut y).arg(&rows).arg(&cols).arg(&n_i).arg(&parts_i);
            // SAFETY: w holds rows * cols / 32 * 34 bytes, x n * cols values and y n * rows,
            // with n at most 8 and cols a multiple of 256 * parts.
            unsafe { l.launch(grid((t.rows * parts).div_ceil(8), 1, 1)) }.map_err(cuda_err(format!("multiplying by {name}")))?;
        } else if way == Way::Tiles && t.cols.is_multiple_of(64) {
            let s = &self.gpu.stream;
            let halves = self.halves(&x.slice(..), n, t.cols)?;
            let (ty, row_bytes) = layout(t.ty, t.cols)?;
            // Sums over column ranges, added up afterwards.
            let parts = (BUSY / (n.div_ceil(TILE) * t.rows.div_ceil(TILE))).clamp(1, 8).min(t.cols / 256).max(1);
            let step = (t.cols / parts).next_multiple_of(256);
            let ranges = t.cols.div_ceil(step);
            let parts = ranges;
            let mut sums = if parts > 1 { Some(self.gpu.scratch(parts * n * t.rows, name)?) } else { None };
            {
                let ((w, _g0), (x, _g1), (scale, _g2)) = (w.device_ptr(s), halves.x.device_ptr(s), halves.scale.device_ptr(s));
                let (y, _g3) = sums.as_mut().unwrap_or(&mut y).device_ptr_mut(s);
                let mut tiles = Vec::new();
                for (part, from, row) in (0..parts).flat_map(|p| (0..n).step_by(TILE).flat_map(move |f| (0..t.rows).step_by(TILE).map(move |r| (p, f, r)))) {
                    tiles.push(Tile16 {
                        w: w + (row * row_bytes) as u64,
                        x: x + (from * t.cols * 2) as u64,
                        scale: scale + (from * 4) as u64,
                        y: y + (((part * n + from) * t.rows + row) * 4) as u64,
                        rows: TILE.min(t.rows - row) as i32,
                        n: TILE.min(n - from) as i32,
                        cols: t.cols as i32,
                        stride: t.rows as i32,
                        from: (part * step) as i32,
                        to: ((part + 1) * step).min(t.cols) as i32,
                        ty,
                        ..Default::default()
                    });
                }
                // SAFETY: the tiles cover w (rows * row_bytes), x (n * cols), its scales (n)
                // and y (parts * n * rows) exactly.
                unsafe { self.gemm16(&tiles) }.with_context(|| format!("multiplying by {name}"))?;
            }
            if let Some(sums) = &sums {
                let (len, parts_i) = ((n * t.rows) as i32, parts as i32);
                let mut l = s.launch_builder(&self.k.add_parts);
                l.arg(sums).arg(&mut y).arg(&len).arg(&parts_i);
                // SAFETY: sums holds `parts` times the n * rows values of y.
                unsafe { l.launch(grid((n * t.rows).div_ceil(256), 1, 1)) }.map_err(cuda_err("launching add_parts"))?;
            }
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
        self.norm_groups(name, x, n, self.q.hc_count)
    }

    /// RMSNorm of `streams` rows per token, each with its own weights.
    fn norm_groups(&self, name: &str, x: &CudaView<f32>, n: usize, streams: usize) -> Result<CudaSlice<f32>> {
        let hidden = self.cfg.hidden;
        let w = self.vector(name, streams * hidden)?;
        ensure!(x.len() >= n * streams * hidden, "{name}: {} values for {n} tokens", x.len());
        let mut y = self.gpu.scratch(n * streams * hidden, name)?;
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
        let snapshots = if self.undo.is_some() && n <= self.max_drafts + 1 { n - 1 } else { 0 };
        let o = self.gpu.dn_launch(dn, layer, &i, n, snapshots)?;
        self.mul(&format!("{p}ssm_out.weight"), &o, n)
    }

    /// Norms and rotates heads of `dim` values that start every `stride` values.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(&self, norm: &str, x: &CudaSlice<f32>, heads: usize, dim: usize, stride: usize, pos: usize, n: usize) -> Result<CudaSlice<f32>> {
        ensure!(x.len() == n * heads * stride && stride >= dim && dim <= HEAD, "{norm}: {} values for {n} tokens of {heads} heads", x.len());
        let w = self.vector(norm, dim)?;
        let mut out = self.gpu.scratch(n * heads * dim, norm)?;
        let (dim_i, heads_i, stride_i, half, eps) = (dim as i32, heads as i32, stride as i32, self.freqs.len() as i32, self.cfg.rms_eps);
        let (pos0, places) = self.places(pos, n, 1)?;
        let places = places.as_ref().map(|p| p.device_ptr(&self.gpu.stream));
        let places_at = places.as_ref().map_or(0, |p| p.0);
        let mut l = self.gpu.stream.launch_builder(&self.k.head_norm_rope);
        l.arg(x).arg(w).arg(&self.freqs).arg(&mut out).arg(&heads_i).arg(&stride_i).arg(&half).arg(&pos0).arg(&eps).arg(&dim_i).arg(&places_at);
        // SAFETY: x holds n * heads * stride values and w `dim` (checked); out n * heads * dim;
        // 2 * half <= dim (checked in `new`); places is null or holds 3 * n values.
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
            let (turn, places) = self.places(pos - carry, whole, 4)?;
            let places = places.as_ref().map(|p| p.device_ptr(&s));
            let places_at = places.as_ref().map_or(0, |p| p.0);
            let mut l = s.launch_builder(&self.k.qsa_pool);
            l.arg(&raw).arg(w).arg(&self.freqs).arg(table).arg(&dim_i).arg(&nkv_i).arg(&half).arg(&first).arg(&eps).arg(&turn).arg(&places_at);
            // SAFETY: raw holds 4 * whole rows of `dim` values and w one; there are
            // pages for every position below pos + n, each with room for its keys;
            // places is null or holds 3 * whole values.
            unsafe { l.launch(grid(whole, 1, 1)) }.map_err(cuda_err("launching qsa_pool"))?;
        }
        let keep = self.undo.is_some().then_some((pos - carry, raw));
        self.kv.get_mut(&layer).with_context(|| format!("layer {layer} has no KV cache"))?.raw = keep;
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
        self.store_kv(layer, h, pos, n)?;
        self.attend(layer, h, pos, n)
    }

    /// Adds `n` tokens to the layer's KV cache, and their blocks' keys.
    fn store_kv(&mut self, layer: usize, h: &CudaSlice<f32>, pos: usize, n: usize) -> Result<()> {
        let nkv = self.cfg.n_head_kv;
        self.grow(layer, pos + n)?;
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let k = self.norm_rope(&name("attn_k_norm"), &self.mul(&name("attn_k"), h, n)?, nkv, HEAD, HEAD, pos, n)?;
        let v = self.mul(&name("attn_v"), h, n)?;
        ensure!(v.len() == k.len(), "layer {layer}: {} values for {} keys", v.len(), k.len());

        let table = self.kv[&layer].table.as_ref().context("the KV cache has no pages")?;
        let s = self.gpu.stream.clone();
        let (nkv_i, pos0) = (nkv as i32, pos as i32);
        let mut l = s.launch_builder(&self.k.kv_store);
        l.arg(&k).arg(&v).arg(table).arg(&nkv_i).arg(&pos0);
        // SAFETY: k and v hold n * nkv * 256 values, and `grow` made pages for
        // every position up to pos + n.
        unsafe { l.launch(grid(nkv, n, 2)) }.map_err(cuda_err("launching kv_store"))?;

        self.add_blocks(layer, h, pos, n)
    }

    /// Attention for `n` tokens from `pos`, which are in the KV cache already.
    fn attend(&self, layer: usize, h: &CudaSlice<f32>, pos: usize, n: usize) -> Result<CudaSlice<f32>> {
        let (nh, nkv) = (self.cfg.n_head, self.cfg.n_head_kv);
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        // attn_q holds, for each head, the query and then its output gate.
        let qg = self.mul(&name("attn_q"), h, n)?;
        let q = self.norm_rope(&name("attn_q_norm"), &qg, nh, HEAD, 2 * HEAD, pos, n)?;
        let s = self.gpu.stream.clone();
        let (nh_i, nkv_i, pos0) = (nh as i32, nkv as i32, pos as i32);
        let budget = self.q.indexer_top_k / 4;
        let picked = self.pick(layer, h, pos, n)?;
        let table = self.kv[&layer].table.as_ref().context("the KV cache has no pages")?;

        // Few tokens don't fill the GPU, so their range of positions is split.
        let seen = if picked.is_some() { (pos + n).min(4 * budget + 3) } else { pos + n };
        let target = 2 * self.gpu.sms;
        let splits = if nkv * n >= target { 1 } else { target.div_ceil(nkv * n).min(seen.div_ceil(128)).max(1) };
        let per_split = seen.div_ceil(splits).next_multiple_of(128) as i32;
        let mut part_o = self.gpu.scratch(splits * n * nh * HEAD, "attention parts")?;
        let mut part_ml = self.gpu.scratch(splits * n * nh * 2, "attention parts")?;
        let scale = 1.0 / (HEAD as f32).sqrt();
        let mut l = s.launch_builder(if picked.is_some() { &self.k.attn_picked } else { &self.k.attn_all });
        l.arg(&q).arg(table).arg(&mut part_o).arg(&mut part_ml).arg(&pos0).arg(&nh_i).arg(&nkv_i).arg(&scale).arg(&per_split);
        let budget_i = budget as i32;
        if let Some(p) = &picked {
            l.arg(p).arg(&budget_i);
        }
        // SAFETY: q holds n * nh * 256 values; the kernel reads positions below
        // pos + n, which are written, through the page table; the parts hold every
        // (split, token, head), and each KV head has 8 query heads (checked in `new`).
        // `picked` holds n * budget blocks, all below pos + n.
        unsafe { l.launch(grid(nkv, n, splits)) }.map_err(cuda_err("launching attn_all"))?;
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
        if let Some(u) = &mut self.undo {
            u.conv = Some(normed);
        }
        Ok(())
    }

    /// Queues `jobs`. Returns their outputs times their weights, a row each.
    ///
    /// # Safety
    /// Jobs with an address must point to whole expert matrices of their types, in
    /// VRAM until the kernels have run, and name tokens of `x`.
    unsafe fn run_few(&self, jobs: &CudaSlice<MoeJob>, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let (hidden, ffn, n) = (self.cfg.hidden, self.cfg.expert_ffn, jobs.len());
        let (hidden_i, ffn_i) = (hidden as i32, ffn as i32);
        let mut h = self.gpu.scratch(n * ffn, "expert gates")?;
        let mut y = self.gpu.scratch(n * hidden, "expert outputs")?;
        let mut l = self.gpu.stream.launch_builder(&self.gpu.moe_gate_up);
        l.arg(jobs).arg(x).arg(&mut h).arg(&ffn_i).arg(&hidden_i);
        l.launch(grid(ffn.div_ceil(8), n, 1)).map_err(cuda_err("launching moe_gate_up"))?;
        let mut l = self.gpu.stream.launch_builder(&self.gpu.moe_down);
        l.arg(jobs).arg(&h).arg(&mut y).arg(&ffn_i).arg(&hidden_i);
        l.launch(grid(hidden.div_ceil(8), n, 1)).map_err(cuda_err("launching moe_down"))?;
        Ok(y)
    }

    /// The experts' summed output for few tokens. The GPU picks the experts and starts
    /// those in VRAM. The CPU hears of the picks meanwhile, and sees to the rest.
    fn experts(&self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (hidden, c, s) = (self.cfg.hidden, &self.cfg, &self.gpu.stream);
        let (used, hidden_i) = (c.n_expert_used, hidden as i32);
        ensure!(n <= GROUP_FROM && h.len() == n * hidden, "{} expert inputs for {n} tokens", h.len());
        let file = self.mtp.as_ref().filter(|_| layer == c.n_layers).map_or(self.file, |m| m.file);
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let scores = self.mul(&name("ffn_gate_inp"), h, n)?;
        ensure!(scores.len() == n * c.n_expert, "layer {layer}: {} expert scores for {n} tokens", scores.len());

        let mut guard = self.gpu.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        if ec.pending.as_ref().is_some_and(|p| p.0 == layer) {
            // This layer's slots are about to change.
            self.gpu.run_pending(ec)?;
        }
        if let Some(loaded) = ec.loaded.get(layer).and_then(Option::as_ref) {
            s.wait(loaded).map_err(cuda_err("waiting for the layer's last expert"))?;
        }
        let parts = ec.parts[layer];
        let mut plan = MoePlan {
            shared: [0; 3],
            slots: ec.arena_at + (layer * ec.slots * ec.slot_bytes) as u64,
            slot_bytes: ec.slot_bytes as u64,
            off: parts.map(|p| p.0 as u64),
            shared_ty: [0; 3],
            ty: [0; 3],
            experts: c.n_expert as i32,
            used: used as i32,
            hidden: hidden_i,
            pad: 0,
            slot: [-1; 256],
        };
        plan.slot.iter_mut().zip(&ec.map[layer]).for_each(|(to, slot)| *to = *slot as i16);
        for (k, part) in ["gate", "up", "down"].iter().enumerate() {
            let (d, t) = self.gpu.resident(&name(&format!("ffn_{part}_shexp")))?;
            // Weights never move or change, so nothing needs to wait for them.
            (plan.shared[k], plan.shared_ty[k], plan.ty[k]) = (d.device_ptr(s).0, super::job_type(t.ty)?, super::job_type(parts[k].2)?);
        }
        let per = used + 1;
        // SAFETY: moe_route writes every job and every pick.
        let mut jobs = unsafe { s.alloc::<MoeJob>(n * per) }.map_err(cuda_err("allocating expert jobs"))?;
        let mut picks = unsafe { s.alloc::<u32>(n * used * 2) }.map_err(cuda_err("allocating expert picks"))?;
        let mut l = s.launch_builder(&self.k.moe_route);
        l.arg(&scores).arg(h).arg(self.vector(&name("ffn_gate_inp_shexp"), hidden)?).arg(&mut jobs).arg(&mut picks).arg(&plan);
        // SAFETY: scores holds n * experts values, h n * hidden and the gate `hidden`; there
        // are `per` jobs and `used` picks of two numbers for each token.
        unsafe { l.launch(grid(n, 1, 1)) }.map_err(cuda_err("launching moe_route"))?;

        // The copies wait for moe_route only, not for the experts.
        let mut mail = self.mail.lock().map_err(|_| anyhow!("expert mail lock poisoned"))?;
        let Mail { stream, picks: picks_in, inputs } = &mut *mail;
        deliver(stream, &picks, picks_in).context("copying the expert picks")?;
        deliver(stream, h, inputs).context("copying the expert inputs")?;

        // SAFETY: the plan's addresses are whole matrices of the shared expert and of
        // cached ones; the cache changes no slot of this layer before `read`.
        let ys = unsafe { self.run_few(&jobs, h) }?;
        let mut out = self.gpu.scratch(n * hidden, "expert sums")?;
        let per_i = per as i32;
        let mut l = s.launch_builder(&self.k.moe_sum);
        l.arg(&jobs).arg(&ys).arg(&mut out).arg(&per_i).arg(&hidden_i);
        // SAFETY: ys holds a row for each of the n * per jobs, out n rows.
        unsafe { l.launch(grid(hidden.div_ceil(256), n, 1)) }.map_err(cuda_err("launching moe_sum"))?;
        if ec.read.len() <= layer {
            ec.read.resize_with(layer + 1, || None);
        }
        ec.read[layer] = Some(s.record_event(None).map_err(cuda_err("recording the expert kernels"))?);

        // The GPU has work queued: load experts for the last layer meanwhile.
        self.gpu.run_pending(ec)?;
        stream.synchronize().map_err(cuda_err("waiting for the expert picks"))?;
        let picked = &picks_in.as_slice().map_err(cuda_err("reading the expert picks"))?[..n * used * 2];
        let routes: Vec<Vec<(u32, f32)>> = picked.chunks_exact(used * 2).map(|r| r.chunks_exact(2).map(|p| (p[0], f32::from_bits(p[1]))).collect()).collect();
        ensure!(routes.iter().flatten().all(|&(e, w)| (e as usize) < c.n_expert && w.is_finite()), "the expert choice has NaN or infinity");
        super::route_trace(layer, &routes).with_context(|| format!("layer {layer}: writing the route trace"))?;
        let used_now: Vec<usize> = routes.iter().flatten().map(|r| r.0 as usize).collect();
        ec.count_uses(layer, n, &used_now);
        // Each missed expert with its tokens.
        let mut missing: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
        for (t, r) in routes.iter().enumerate() {
            for &(e, w) in r.iter().filter(|r| ec.map[layer][r.0 as usize] < 0) {
                missing.entry(e as usize).or_default().push((t, w));
            }
        }
        let missed: Vec<usize> = used_now.iter().copied().filter(|e| missing.contains_key(e)).collect();
        ec.misses += missed.len() as u64;
        ec.hits += (used_now.len() - missed.len()) as u64;
        let mut cpu_only = vec![];
        if !missing.is_empty() {
            // The card takes some of them, if copying those lets both finish sooner.
            let mut late: Vec<MoeJob> = vec![];
            let mut held = None;
            if let Some(split) = ec.split.as_mut() {
                let users: Vec<_> = missing.iter().map(|(&e, u)| (e, u.len())).collect();
                let chosen = split.choose(layer, &users);
                if !chosen.is_empty() {
                    split.fill_ring(layer, &chosen, &parts, ec.slot_bytes, &self.gpu.copy_stream)?;
                    // Asking for the ring on this stream makes it wait for the copies.
                    let (ring, guard) = split.ring.device_ptr(s);
                    held = Some(guard);
                    for (i, e) in chosen.iter().enumerate() {
                        let w = plan.off.map(|off| ring + (i * ec.slot_bytes) as u64 + off);
                        late.extend(missing.remove(e).unwrap_or_default().into_iter().map(|(t, weight)| MoeJob { w, t: t as i32, weight, ty: plan.ty, pad: 0 }));
                    }
                }
            }
            let late_n = late.len() as i32;
            if late.is_empty() {
                late.push(MoeJob::default());
            }
            let late = s.clone_htod(&late).map_err(cuda_err("copying the late expert jobs"))?;
            // SAFETY: the jobs' matrices are in the ring, which `held` keeps until the
            // kernels have run. A job without an address does nothing.
            let ys = if late_n > 0 { unsafe { self.run_few(&late, h) }? } else { self.gpu.scratch(hidden, "expert outputs")? };
            drop(held);

            let mut routes = vec![vec![]; n];
            missing.iter().for_each(|(&e, users)| users.iter().for_each(|&(t, w)| routes[t].push((e as u32, w))));
            cpu_only.extend(missing.keys().copied());
            let sums = if missing.is_empty() {
                vec![0.0; n * hidden]
            } else {
                let xs: Vec<Vec<f32>> = inputs.as_slice().map_err(cuda_err("reading the expert inputs"))?[..n * hidden].chunks_exact(hidden).map(<[f32]>::to_vec).collect();
                ensure!(xs.iter().flatten().all(|v| v.is_finite()), "the experts' input has NaN or infinity");
                let t_cpu = Instant::now();
                let sums = experts_cpu(file, hidden, layer, &xs, &routes).with_context(|| format!("layer {layer} CPU experts"))?;
                if let Some(split) = ec.split.as_mut() {
                    split.learn(routes.iter().map(Vec::len).sum(), t_cpu.elapsed());
                }
                sums.concat()
            };
            ensure!(sums.len() == n * hidden, "the CPU experts gave {} values", sums.len());
            let sums = self.send(&sums)?;
            let mut l = s.launch_builder(&self.k.moe_late);
            l.arg(&sums).arg(&late).arg(&ys).arg(&mut out).arg(&late_n).arg(&hidden_i);
            // SAFETY: sums and out hold n rows, ys one for each of the late_n jobs.
            unsafe { l.launch(grid(hidden.div_ceil(256), n, 1)) }.map_err(cuda_err("launching moe_late"))?;
        }
        ec.pending = Some((layer, missed, used_now, cpu_only));
        if self.profile {
            // The most memory is in use here: the experts' inputs and outputs are all held.
            self.least_free.set(self.least_free.get().min(self.gpu.mem_info()?.0));
        }
        Ok(out)
    }

    /// The experts' summed output for a group of tokens, all computed on the GPU.
    /// Experts that aren't in VRAM are copied there for this call only, except
    /// that free slots, and those of much less used experts, get the busiest.
    fn experts_group(&self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        use rayon::prelude::*;
        let (hidden, c) = (self.cfg.hidden, &self.cfg);
        let router = self.mul(&format!("blk.{layer}.ffn_gate_inp.weight"), h, n)?;
        let gates = self.mul(&format!("blk.{layer}.ffn_gate_inp_shexp.weight"), h, n)?;
        self.gpu.flush_upkeep()?;
        let router = self.fetch(&router)?;
        ensure!(router.iter().all(|v| v.is_finite()), "the expert choice has NaN or infinity");
        let routes = router
            .par_chunks(64 * c.n_expert)
            .map(|r| top_experts(r.chunks_exact(c.n_expert).map(<[f32]>::to_vec).collect(), c.n_expert_used, true))
            .collect::<Result<Vec<_>>>()?
            .concat();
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
        let h = self.halves(&h.slice(..), n, hidden)?;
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
            self.run_jobs(&h, &mut out, &jobs, hidden, c.expert_ffn)?;
        }
        let mut ring = self.ring.lock().map_err(|_| anyhow!("expert ring lock poisoned"))?;
        for (i, round) in missing.chunks(ROUND).enumerate() {
            let next = missing.chunks(ROUND).nth(i + 1).unwrap_or(&[]);
            for (&e, k) in next.iter().flat_map(|e| [(e, 0), (e, 1), (e, 2)]) {
                ec.files[layer].prefetch(ec.src[layer][k].1 + e * parts[k].1, parts[k].1);
            }
            let half = &mut ring[i % 2];
            for (j, &e) in round.iter().enumerate() {
                self.gpu.stream_expert(ec, layer, e, &mut half.slice_mut(j * ec.slot_bytes..(j + 1) * ec.slot_bytes))?;
            }
            let (base, _r) = half.device_ptr(s);
            let jobs: Vec<_> = round.iter().enumerate().map(|(j, &e)| ExpertJobs { w: at(base + (j * ec.slot_bytes) as u64), users: std::mem::take(&mut users[e]) }).collect();
            self.run_jobs(&h, &mut out, &jobs, hidden, c.expert_ffn)?;
        }
        if self.profile {
            self.least_free.set(self.least_free.get().min(self.gpu.mem_info()?.0));
        }
        Ok(out)
    }

    /// Adds the experts' weighted outputs to `out`. The caller keeps the weights in place.
    fn run_jobs(&self, h: &Halves, out: &mut CudaSlice<f32>, jobs: &[ExpertJobs], hidden: usize, ffn: usize) -> Result<()> {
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
            let tiles = |k: usize, x: u64, scale: u64, tok: u64, y: u64, rows: usize, cols: usize| -> Result<Vec<Tile16>> {
                let (mut v, mut first) = (vec![], 0);
                for (j, u) in &chunk {
                    let (w, ty) = j.w[k];
                    let (ty, row_bytes) = layout(ty, cols)?;
                    for from in (first..first + u.len()).step_by(TILE) {
                        for row in (0..rows).step_by(TILE) {
                            v.push(Tile16 {
                                w: w + (row * row_bytes) as u64,
                                x: if tok == 0 { x + (from * cols * 2) as u64 } else { x },
                                scale: if tok == 0 { scale + from as u64 * 4 } else { scale },
                                tok: if tok == 0 { 0 } else { tok + from as u64 * 4 },
                                y: y + ((from * rows + row) * 4) as u64,
                                rows: TILE.min(rows - row) as i32,
                                n: TILE.min(first + u.len() - from) as i32,
                                cols: cols as i32,
                                stride: rows as i32,
                                to: cols as i32,
                                ty,
                                ..Default::default()
                            });
                        }
                    }
                    first += u.len();
                }
                Ok(v)
            };
            {
                let ((hp, _h), (sp, _s), (tp, _t)) = (h.x.device_ptr(s), h.scale.device_ptr(s), tok.device_ptr(s));
                let ((gp, _g), (up, _u)) = (g.device_ptr_mut(s), u.device_ptr_mut(s));
                let mut t = tiles(0, hp, sp, tp, gp, ffn, hidden)?;
                t.extend(tiles(1, hp, sp, tp, up, ffn, hidden)?);
                // SAFETY: the weights are whole ffn x hidden matrices that the caller
                // holds, `tok` lists rows of h, and g and u hold n * ffn values.
                unsafe { self.gemm16(&t) }.context("expert gates")?;
            }
            let len = (n * ffn) as i32;
            let mut l = s.launch_builder(&self.k.moe_act);
            l.arg(&mut g).arg(&u).arg(&len);
            // SAFETY: g and u hold n * ffn values.
            unsafe { l.launch(grid((n * ffn).div_ceil(256), 1, 1)) }.map_err(cuda_err("launching moe_act"))?;
            {
                let g = self.halves(&g.slice(..), n, ffn)?;
                let ((gp, _g), (sp, _s), (yp, _y)) = (g.x.device_ptr(s), g.scale.device_ptr(s), y.device_ptr_mut(s));
                // SAFETY: as above; y holds n * hidden values.
                unsafe { self.gemm16(&tiles(2, gp, sp, 0, yp, hidden, ffn)?) }.context("expert outputs")?;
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

/// A chat's state copied to RAM. A save point has no pages.
struct Copied {
    pos: usize,
    recent: Vec<u32>,
    /// The last inputs of the n-gram convolution.
    past: Vec<f32>,
    /// Layer, state and convolution history of each DeltaNet layer.
    deltanet: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// Layer, pages and unfinished block of each attention layer.
    kv: Vec<(usize, Vec<Vec<u8>>, Vec<f32>)>,
    /// The residual streams after the last token, with an MTP block.
    last: Vec<f32>,
    spots: Vec<Spot>,
}

impl Copied {
    fn bytes(&self) -> usize {
        let dn: usize = self.deltanet.iter().map(|(_, a, b)| a.len() + b.len()).sum();
        let kv: usize = self.kv.iter().map(|(_, p, o)| p.iter().map(Vec::len).sum::<usize>() + o.len() * 4).sum();
        (self.past.len() + dn + self.recent.len() + self.last.len()) * 4 + kv
    }
}

impl Qwen4Gpu {
    fn copy_out(&self, with_pages: bool) -> Result<Copied> {
        let dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let mut deltanet = Vec::new();
        for (&l, (st, conv)) in &dn.as_ref().context("GPU DeltaNet was never enabled")?.layers {
            deltanet.push((l, self.fetch(st)?, self.fetch(conv)?));
        }
        let page = page_bytes(self.cfg.n_head_kv, self.q.indexer_head_dim);
        let mut kv = Vec::new();
        for (&l, c) in &self.kv {
            // A guess that was taken back can leave an empty page behind.
            let used = if with_pages { self.kv_len(l, self.pos).div_ceil(PAGE_TOKENS) } else { 0 };
            let pages = c.pages.iter().take(used).map(|p| p.read(&self.gpu, page)).collect::<Result<_>>().with_context(|| format!("copying the KV pages of layer {l}"))?;
            kv.push((l, pages, c.open.as_ref().map_or(Ok(vec![]), |o| self.fetch(o))?));
        }
        deltanet.sort_by_key(|d| d.0);
        kv.sort_by_key(|k| k.0);
        let past = self.ngram.as_ref().map_or(Ok(vec![]), |g| self.fetch(&g.past))?;
        let last = self.mtp.as_ref().and_then(|m| m.last.as_ref()).map_or(Ok(vec![]), |l| self.fetch(l))?;
        Ok(Copied { pos: self.pos, recent: self.recent.clone(), past, deltanet, kv, last, spots: self.spots.clone() })
    }

    /// Restores `c`, with the KV pages of `from`: the same copy, or a later one of the same text.
    fn copy_in(&mut self, c: &Copied, from: &Copied) -> Result<()> {
        self.check_copy(c, from)?;
        self.reset()?;
        for ((l, _, open), (_, pages, _)) in c.kv.iter().zip(&from.kv) {
            self.grow(*l, self.kv_len(*l, c.pos))?;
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
        if let Some(m) = &mut self.mtp {
            m.last = if c.last.is_empty() { None } else { Some(self.gpu.stream.clone_htod(&c.last).map_err(cuda_err("restoring residual streams"))?) };
        }
        self.recent.clone_from(&c.recent);
        self.spots.clone_from(&c.spots);
        self.pos = c.pos;
        Ok(())
    }

    /// Checks that a copy fits this model, as one read from a file may not.
    fn check_copy(&self, c: &Copied, from: &Copied) -> Result<()> {
        ensure!(c.pos <= self.context, "the saved chat has {} tokens, over the limit of {}", c.pos, self.context);
        ensure!(c.pos <= from.pos, "the save point is at {} tokens, the chat only at {}", c.pos, from.pos);
        ensure!(c.recent.len() == self.recent.len() && c.past.len() == self.ngram.as_ref().map_or(0, |g| g.past.len()), "the saved chat's n-gram state has the wrong size");
        let (page, dim) = (page_bytes(self.cfg.n_head_kv, self.q.indexer_head_dim), self.q.indexer_head_dim);
        ensure!(c.kv.len() == self.kv.len() && from.kv.len() == self.kv.len(), "the saved chat has {} KV caches, the model {}", c.kv.len(), self.kv.len());
        for ((l, _, open), (other, pages, _)) in c.kv.iter().zip(&from.kv) {
            let len = self.kv_len(*l, c.pos);
            let fits = l == other && self.kv.contains_key(l) && pages.len() == self.kv_len(*l, from.pos).div_ceil(PAGE_TOKENS) && pages.iter().all(|p| p.len() == page);
            ensure!(fits && (open.is_empty() || open.len() == 3 * dim), "the saved KV cache of layer {l} doesn't fit {} tokens", c.pos);
            // Blocks can only be picked if their keys were kept while the text was read.
            ensure!(self.context <= self.q.indexer_top_k || len.is_multiple_of(4) || !open.is_empty(), "the saved chat has no block keys; it was saved with a shorter --ctx");
        }
        let mut free = 0;
        for s in &c.spots {
            ensure!(s.at >= free && s.rows > 0 && s.cols > 0, "the saved chat's pictures overlap");
            free = s.rows.checked_mul(s.cols).and_then(|n| n.checked_add(s.at)).filter(|&end| end <= c.pos).context("the saved chat ends inside a picture")?;
        }
        ensure!(c.last.len() == if self.mtp.is_some() && c.pos > 0 { self.wide() } else { 0 }, "the saved chat's MTP state has the wrong size");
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

    /// Runs `f` for conversation `seq`, which must be at `pos`.
    fn with<T>(&self, seq: u64, pos: usize, f: impl FnOnce(&mut Qwen4Gpu) -> Result<T>) -> Result<T> {
        let mut g = self.lock()?;
        let (owner, m) = &mut *g;
        if *owner != Some(seq) {
            ensure!(pos == 0, "the GPU no longer holds this conversation");
            m.reset()?;
        }
        ensure!(m.pos == pos, "the GPU is at position {}, the conversation at {pos}", m.pos);
        // A failed run leaves the state half done, so nobody owns it until it succeeds.
        *owner = None;
        let out = f(m)?;
        *owner = Some(seq);
        Ok(out)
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
        self.with(seq, pos0, |m| Ok(m.forward(tokens, false)?.data))
    }

    fn open_eyes(&self, path: &std::path::Path) -> Result<()> {
        let eyes = Eyes::open(path)?;
        let mut g = self.lock()?;
        let (hidden, n) = (g.1.cfg.hidden, g.1.cfg.rope_dims / 2);
        ensure!(eyes.width() == hidden, "{} gives {} values per token, the model takes {hidden}", path.display(), eyes.width());
        ensure!(g.1.q.rope_sections.iter().copied().filter(|&s| s > 0).eq([n.div_ceil(3), (n + 1) / 3, n / 3]), "RoPE sections {:?} are not supported with pictures", g.1.q.rope_sections);
        g.1.eyes = Some(Arc::new(eyes));
        Ok(())
    }

    fn can_see(&self) -> bool {
        self.lock().is_ok_and(|g| g.1.eyes.is_some())
    }

    fn run_pictures(&self, seq: u64, pos0: usize, tokens: &[u32], pictures: &[(usize, Patches)]) -> Result<Vec<f32>> {
        self.with(seq, pos0, |m| Ok(m.forward_pictures(tokens, pictures, false)?.data))
    }

    fn draft(&self, seq: u64, pos: usize, token: u32, max: usize, judge: &mut dyn FnMut(f32) -> Verdict) -> Result<Vec<u32>> {
        self.with(seq, pos, |m| m.draft(token, max, judge))
    }

    fn run_drafts(&self, seq: u64, pos0: usize, tokens: &[u32]) -> Result<Vec<u32>> {
        self.with(seq, pos0, |m| m.check(tokens))
    }

    fn run_drafts_with(&self, seq: u64, pos0: usize, tokens: &[u32], pick: &mut dyn FnMut(&[f32]) -> Result<u32>) -> Result<Vec<u32>> {
        self.with(seq, pos0, |m| m.check_with(tokens, pick))
    }

    fn rollback_kv(&self, seq: u64, len: usize) -> Result<()> {
        let pos = self.lock()?.1.pos;
        self.with(seq, pos, |m| m.undo(len))
    }

    fn save_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<Option<usize>> {
        self.lock()?.1.gpu.save_hot(path, fingerprint).map(Some)
    }

    fn park(&self, seq: u64) -> Result<Option<Parked>> {
        let g = self.lock()?;
        ensure!(g.0 == Some(seq), "the GPU no longer holds this conversation");
        let c = g.1.copy_out(true)?;
        Ok(Some(Parked { bytes: c.bytes(), data: Box::new(c) }))
    }

    fn mark(&self, seq: u64) -> Result<Option<Parked>> {
        let g = self.lock()?;
        ensure!(g.0 == Some(seq), "the GPU no longer holds this conversation");
        let c = g.1.copy_out(false)?;
        Ok(Some(Parked { bytes: c.bytes(), data: Box::new(c) }))
    }

    fn unpark(&self, seq: u64, p: &Parked) -> Result<()> {
        self.unpark_at(seq, p, p)
    }

    fn unpark_at(&self, seq: u64, p: &Parked, mark: &Parked) -> Result<()> {
        let wrong = "the saved state is from another kind of model";
        let from = p.data.downcast_ref::<Copied>().context(wrong)?;
        let c = mark.data.downcast_ref::<Copied>().context(wrong)?;
        let mut g = self.lock()?;
        g.0 = None;
        g.1.copy_in(c, from)?;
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
        // Without an MTP block the format is as it was before there was one.
        if !c.last.is_empty() {
            w.slice(&c.last)?;
        }
        // Nor does a chat without pictures say so.
        if !c.spots.is_empty() {
            w.slice(&c.spots.iter().flat_map(|s| [s.at, s.rows, s.cols]).map(|v| v as u32).collect::<Vec<_>>())?;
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
        let g = self.lock()?;
        let last = if g.1.mtp.is_some() && pos > 0 { r.vec().context("saved without --mtp")? } else { vec![] };
        let spots: Vec<u32> = if r.is_done() { vec![] } else { r.vec()? };
        ensure!(spots.len().is_multiple_of(3), "the saved chat's pictures are cut short");
        let spots = spots.chunks_exact(3).map(|s| Spot { at: s[0] as usize, rows: s[1] as usize, cols: s[2] as usize }).collect();
        let c = Copied { pos, recent, past, deltanet, kv, last, spots };
        g.1.check_copy(&c, &c)?;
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

/// Queues a copy of `from` to the start of `to`, which may be read once `stream` is done.
fn deliver<T: DeviceRepr + ValidAsZeroBits>(stream: &Arc<CudaStream>, from: &CudaSlice<T>, to: &mut PinnedHostSlice<T>) -> Result<()> {
    let (len, room) = (from.len(), to.len());
    let to = to.as_mut_slice().map_err(cuda_err("waiting for pinned RAM"))?.get_mut(..len).with_context(|| format!("{len} values don't fit in {room}"))?;
    let (at, _guard) = from.device_ptr(stream);
    // SAFETY: both sides hold `len` values, and the pinned RAM lives as long as the model.
    unsafe { cudarc::driver::result::memcpy_dtoh_async(to, at, stream.cu_stream()) }.map_err(cuda_err("queueing a copy to RAM"))
}

/// Copies a tensor to VRAM in a format the kernels read: BF16 matrices as Q8_0,
/// vectors and small tables as f32.
fn upload(gpu: &mut Gpu, file: &GgufFile, name: &str) -> Result<()> {
    let (t, d) = file.tensor_data(name)?;
    let rounded = if t.ty == GgmlType::Q4_0 && t.dims.len() == 2 { Some(crate::ops::q4_0_to_q8_0(d)) } else { bf16_to_q8_0(file, name)? };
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

#[path = "qwen4_drafts.rs"]
mod drafts;
#[path = "qwen4_eyes.rs"]
mod eyes;
pub use eyes::Eyes;
pub(super) use eyes::KERNELS as EYE_KERNELS;

#[cfg(test)]
#[path = "qwen4_tests.rs"]
mod tests;
