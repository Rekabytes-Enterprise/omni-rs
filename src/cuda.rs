//! CUDA backend (build with `--features cuda`).
//!
//! The GPU computes the matrix-vector products of the Q8_0 weight matrices.
//! Weights live in one of two places:
//! - **Resident:** copied to VRAM once at start (the plan's GPU layers and the
//!   output head).
//! - **Streamed:** kept in pinned (page-locked) RAM and copied over PCIe into one
//!   of two staging buffers in VRAM when needed. While the GPU computes one
//!   streamed layer, the next one is already copying into the other buffer.
//!
//! Norms, DeltaNet state, attention and the KV cache still run on the CPU, so
//! each product copies a 16-48 KB vector in and out.
//!
//! Kernels are compiled at startup with NVRTC, so the build needs no nvcc.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use crate::gguf::{GgmlType, GgufFile};
use crate::model::Accel;

pub mod qwen4;
mod split;

/// One warp per output row. Lane i reads value i of each 32-value Q8_0 block,
/// so a warp reads 32 consecutive bytes per block; the warp then sums with shuffles.
const KERNELS: &str = r#"
__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

extern "C" __global__ void matvec_q8_0(const unsigned char* __restrict__ w,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = cols >> 5;
    const unsigned char* r = w + (size_t)row * nb * 34;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = r + b * 34;
        float d = half_to_float((unsigned short)(blk[0] | (blk[1] << 8)));
        sum += d * (float)(signed char)blk[2 + lane] * x[(b << 5) + lane];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) y[row] = sum;
}

// For 2-4 inputs (MTP verification): one warp per row like matvec_q8_0, one
// running sum per input, so the weights stream at matvec speed.
#define SMALLT 4
extern "C" __global__ void matmul_small_q8_0(const unsigned char* __restrict__ w,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             int rows, int cols, int T) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = cols >> 5;
    const unsigned char* r = w + (size_t)row * nb * 34;
    float sum[SMALLT];
    #pragma unroll
    for (int t = 0; t < SMALLT; ++t) sum[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = r + b * 34;
        float wv = half_to_float((unsigned short)(blk[0] | (blk[1] << 8))) * (float)(signed char)blk[2 + lane];
        int c = (b << 5) + lane;
        #pragma unroll
        for (int t = 0; t < SMALLT; ++t)
            if (t < T) sum[t] += wv * x[(size_t)t * cols + c];
    }
    #pragma unroll
    for (int t = 0; t < SMALLT; ++t) {
        if (t < T) {
            float v = sum[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t)t * rows + row] = v;
        }
    }
}

// Exactly 2 inputs (the MTP verification pass), with no per-input branches.
extern "C" __global__ void matmul2_q8_0(const unsigned char* __restrict__ w,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = cols >> 5;
    const unsigned char* r = w + (size_t)row * nb * 34;
    const float* x0 = x + lane;
    const float* x1 = x + cols + lane;
    float s0 = 0.0f, s1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = r + b * 34;
        float wv = half_to_float((unsigned short)(blk[0] | (blk[1] << 8))) * (float)(signed char)blk[2 + lane];
        s0 += wv * x0[b << 5];
        s1 += wv * x1[b << 5];
    }
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, o);
        s1 += __shfl_down_sync(0xffffffffu, s1, o);
    }
    if (lane == 0) {
        y[row] = s0;
        y[(size_t)rows + row] = s1;
    }
}

// Same layout, but for up to MAXT input vectors at once. Each warp computes
// ROWS consecutive rows, so every input value it loads is used ROWS times, and
// every weight value is used for all T inputs. x is [T][cols], y is [T][rows].
#define MAXT 16
#define ROWS 4
extern "C" __global__ void matmul_q8_0(const unsigned char* __restrict__ w,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       int rows, int cols, int T) {
    int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * ROWS;
    int lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    int nb = cols >> 5;
    size_t rbytes = (size_t)nb * 34;
    float sum[ROWS][MAXT];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        #pragma unroll
        for (int t = 0; t < MAXT; ++t) sum[r][t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float wv[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < rows) {
                const unsigned char* blk = w + (size_t)(row0 + r) * rbytes + b * 34;
                wv[r] = half_to_float((unsigned short)(blk[0] | (blk[1] << 8))) * (float)(signed char)blk[2 + lane];
            } else {
                wv[r] = 0.0f;
            }
        }
        int c = (b << 5) + lane;
        #pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t < T) {
                float xv = x[(size_t)t * cols + c];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) sum[r][t] += wv[r] * xv;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t < T) {
                float v = sum[r][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0 && row0 + r < rows) y[(size_t)t * rows + row0 + r] = v;
            }
        }
    }
}
// Attention over an f16 KV cache for one (head, query) per block, head size 256.
// Each of the 8 warps walks every 8th cached position with an online softmax
// (running max m, running sum l, running output acc), then the warps merge.
// q is [T][nh][256] f32, kc/vc are [pos][nkv][256] f16, out is [T][nh][256].
// Attention for one (head, token): online softmax over positions 0..pos0+t.
// The KV cache is f16 (Q8 = false) or Q8_0-style (Q8 = true): int8 values
// with one f16 scale per 32 (ks/vs), half the VRAM.
template <bool Q8>
__device__ __forceinline__ void attn_body(const float* __restrict__ q, const void* __restrict__ kc,
                                          const void* __restrict__ vc, const unsigned short* __restrict__ ks,
                                          const unsigned short* __restrict__ vs, float* __restrict__ out,
                                          int pos0, int nh, int nkv, float scale) {
    const int HD = 256;
    int h = blockIdx.x, t = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    int kvh = h / (nh / nkv);
    int n_pos = pos0 + t + 1;
    const float* qh = q + ((size_t)t * nh + h) * HD + lane * 8;
    float qv[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { qv[i] = qh[i]; acc[i] = 0.0f; }
    float m = __int_as_float(0xff800000), l = 0.0f;
    for (int j = warp; j < n_pos; j += nwarps) {
        size_t row = (size_t)j * nkv + kvh;
        size_t off = row * HD + lane * 8;
        float kv8[8], vv8[8];
        if (Q8) {
            const signed char* kq = (const signed char*)kc + off;
            const signed char* vq = (const signed char*)vc + off;
            float kd = half_to_float(ks[row * 8 + (lane >> 2)]), vd = half_to_float(vs[row * 8 + (lane >> 2)]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { kv8[i] = kd * (float)kq[i]; vv8[i] = vd * (float)vq[i]; }
        } else {
            const unsigned short* kh = (const unsigned short*)kc + off;
            const unsigned short* vh = (const unsigned short*)vc + off;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { kv8[i] = half_to_float(kh[i]); vv8[i] = half_to_float(vh[i]); }
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * kv8[i];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        float mn = fmaxf(m, s);
        float corr = expf(m - mn);
        float pj = expf(s - mn);
        l = l * corr + pj;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * corr + pj * vv8[i];
        m = mn;
    }
    __shared__ float sm[8], sl[8], sacc[8][256];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    int d = threadIdx.x;
    float M = __int_as_float(0xff800000);
    for (int w = 0; w < nwarps; ++w) if (sl[w] > 0.0f) M = fmaxf(M, sm[w]);
    float L = 0.0f, o = 0.0f;
    for (int w = 0; w < nwarps; ++w) {
        if (sl[w] > 0.0f) {
            float f = expf(sm[w] - M);
            L += sl[w] * f;
            o += sacc[w][d] * f;
        }
    }
    out[((size_t)t * nh + h) * HD + d] = o / L;
}
extern "C" __global__ void attn_f16(const float* __restrict__ q, const unsigned short* __restrict__ kc,
                                    const unsigned short* __restrict__ vc, float* __restrict__ out,
                                    int pos0, int nh, int nkv, float scale) {
    attn_body<false>(q, kc, vc, nullptr, nullptr, out, pos0, nh, nkv, scale);
}
extern "C" __global__ void attn_q8(const float* __restrict__ q, const signed char* __restrict__ kc,
                                   const signed char* __restrict__ vc, const unsigned short* __restrict__ ks,
                                   const unsigned short* __restrict__ vs, float* __restrict__ out,
                                   int pos0, int nh, int nkv, float scale) {
    attn_body<true>(q, kc, vc, ks, vs, out, pos0, nh, nkv, scale);
}
// ---- Grouped-query attention, one KV head per block --------------------
// The model's 16 query heads share 2 KV heads, 8 each. A block takes one KV
// head, its 8 query heads (one per warp) and one token, and walks the
// visible positions in tiles of 32: the tile's K and V rows go to shared
// memory once and all 8 heads use them, so the KV cache is read once per
// token instead of once per head. In a tile, lane j scores position j, then
// the warp folds the tile into its running softmax (max m, sum l, output
// acc; lane i owns output values 8i..8i+7).
// Long positions ranges are split over gridDim.z blocks (when few tokens are
// in flight, so the GPU has enough blocks); each writes its unnormalized
// output and (m, l) to part buffers, and attn_merge combines them.
#define AT_TILE 32
// A page holds one layer's keys and values for KV_PAGE positions:
// int8 K [pos][nkv][256], int8 V, then f16 K scales [pos][nkv][8] and V scales.
#define KV_PAGE 1536
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <bool Q8>
__device__ __forceinline__ void attn_gqa_body(const float* __restrict__ q, const void* __restrict__ kc,
                                              const void* __restrict__ vc, const unsigned short* __restrict__ ks,
                                              const unsigned short* __restrict__ vs, float* __restrict__ part_o,
                                              float* __restrict__ part_ml, int pos0, int nh, int nkv, float scale,
                                              int per_split) {
    const int HD = 256;
    // Shared rows are padded by one word, so lane j's row starts in bank j
    // and the 32 lanes reading their own rows don't collide.
    const int RB = Q8 ? (HD + 4) : (HD * 2 + 4);
    __shared__ __align__(16) unsigned char sk[AT_TILE * RB];
    __shared__ __align__(16) unsigned char sv[AT_TILE * RB];
    __shared__ float sks[AT_TILE * 8], svs[AT_TILE * 8];
    __shared__ __align__(16) float sq[8 * HD];
    const int kvh = blockIdx.x, t = blockIdx.y, split = blockIdx.z, T = gridDim.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + warp;
    const int n_pos = pos0 + t + 1;
    const int begin = split * per_split;
    const int end = min(n_pos, begin + per_split);
    const float NEG_INF = __int_as_float(0xff800000);
    // The 8 heads of this KV head are consecutive in q: [t][h][256].
    const float* qsrc = q + ((size_t)t * nh + kvh * 8) * HD;
    for (int i = threadIdx.x; i < 8 * HD; i += blockDim.x) sq[i] = qsrc[i];
    const float* qh = sq + warp * HD;
    float m = NEG_INF, l = 0.0f, acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int j0 = begin; j0 < end; j0 += AT_TILE) {
        __syncthreads();  // the last tile is used up (and sq is written)
        // Load: 8 threads per row, 32 values each. Rows past the end are
        // zeroed, so masked positions multiply zeros, never stale data.
        {
            const int r = threadIdx.x >> 3, c = threadIdx.x & 7;
            const int j = j0 + r;
            unsigned int* dk = (unsigned int*)(sk + r * RB + c * (Q8 ? 32 : 64));
            unsigned int* dv = (unsigned int*)(sv + r * RB + c * (Q8 ? 32 : 64));
            const int words = Q8 ? 8 : 16;
            if (j < end) {
                const unsigned char *kb = (const unsigned char*)kc, *vb = (const unsigned char*)vc;
                const size_t row = (size_t)j * nkv + kvh;
                const unsigned int* gk = (const unsigned int*)(kb + (row * HD + c * 32) * (Q8 ? 1 : 2));
                const unsigned int* gv = (const unsigned int*)(vb + (row * HD + c * 32) * (Q8 ? 1 : 2));
                #pragma unroll
                for (int w = 0; w < words; ++w) { dk[w] = gk[w]; dv[w] = gv[w]; }
                if (Q8) { sks[r * 8 + c] = half_to_float(ks[row * 8 + c]); svs[r * 8 + c] = half_to_float(vs[row * 8 + c]); }
            } else {
                #pragma unroll
                for (int w = 0; w < words; ++w) { dk[w] = 0u; dv[w] = 0u; }
                if (Q8) { sks[r * 8 + c] = 0.0f; svs[r * 8 + c] = 0.0f; }
            }
        }
        __syncthreads();
        // Scores: lane j takes position j0 + j.
        float s = NEG_INF;
        if (j0 + lane < end) {
            const unsigned char* kr = sk + lane * RB;
            float sum = 0.0f;
            if (Q8) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float part = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        int word = *(const int*)(kr + c * 32 + w * 4);
                        const float* qq = qh + c * 32 + w * 4;
                        part += (float)(signed char)(word & 0xff) * qq[0] + (float)(signed char)((word >> 8) & 0xff) * qq[1]
                              + (float)(signed char)((word >> 16) & 0xff) * qq[2] + (float)(signed char)(word >> 24) * qq[3];
                    }
                    sum += sks[lane * 8 + c] * part;
                }
            } else {
                #pragma unroll 8
                for (int w = 0; w < HD / 2; ++w) {
                    unsigned int word = *(const unsigned int*)(kr + w * 4);
                    sum += half_to_float((unsigned short)(word & 0xffff)) * qh[2 * w] + half_to_float((unsigned short)(word >> 16)) * qh[2 * w + 1];
                }
            }
            s = sum * scale;
        }
        // Visibility depends on the position only, so this is the same for
        // every warp and the block stays in step.
        const float tmax = warp_max(s);
        if (tmax == NEG_INF) continue;
        const float mn = fmaxf(m, tmax);
        const float corr = expf(m - mn);
        const float p = (s == NEG_INF) ? 0.0f : expf(s - mn);
        l = l * corr + warp_sum(p);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= corr;
        for (int jj = 0; jj < AT_TILE; ++jj) {
            const float pj = __shfl_sync(0xffffffffu, p, jj);
            if (pj == 0.0f) continue;
            const unsigned char* vr = sv + jj * RB;
            if (Q8) {
                const float d = pj * svs[jj * 8 + (lane >> 2)];
                const int w0 = *(const int*)(vr + lane * 8), w1 = *(const int*)(vr + lane * 8 + 4);
                acc[0] += d * (float)(signed char)(w0 & 0xff);
                acc[1] += d * (float)(signed char)((w0 >> 8) & 0xff);
                acc[2] += d * (float)(signed char)((w0 >> 16) & 0xff);
                acc[3] += d * (float)(signed char)(w0 >> 24);
                acc[4] += d * (float)(signed char)(w1 & 0xff);
                acc[5] += d * (float)(signed char)((w1 >> 8) & 0xff);
                acc[6] += d * (float)(signed char)((w1 >> 16) & 0xff);
                acc[7] += d * (float)(signed char)(w1 >> 24);
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    unsigned int word = *(const unsigned int*)(vr + lane * 16 + w * 4);
                    acc[2 * w] += pj * half_to_float((unsigned short)(word & 0xffff));
                    acc[2 * w + 1] += pj * half_to_float((unsigned short)(word >> 16));
                }
            }
        }
        m = mn;
    }
    const size_t base = ((size_t)split * T + t) * nh + h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) part_o[base * HD + lane * 8 + i] = acc[i];
    if (lane == 0) { part_ml[base * 2] = m; part_ml[base * 2 + 1] = l; }
}
extern "C" __global__ void attn_gqa_f16(const float* __restrict__ q, const unsigned short* __restrict__ kc,
                                        const unsigned short* __restrict__ vc, float* __restrict__ part_o,
                                        float* __restrict__ part_ml, int pos0, int nh, int nkv, float scale, int per_split) {
    attn_gqa_body<false>(q, kc, vc, nullptr, nullptr, part_o, part_ml, pos0, nh, nkv, scale, per_split);
}
extern "C" __global__ void attn_gqa_q8(const float* __restrict__ q, const signed char* __restrict__ kc,
                                       const signed char* __restrict__ vc, const unsigned short* __restrict__ ks,
                                       const unsigned short* __restrict__ vs, float* __restrict__ part_o,
                                       float* __restrict__ part_ml, int pos0, int nh, int nkv, float scale, int per_split) {
    attn_gqa_body<true>(q, kc, vc, ks, vs, part_o, part_ml, pos0, nh, nkv, scale, per_split);
}
// Combines the splits of attn_gqa: one block per (head, token), thread d
// for output value d.
extern "C" __global__ void attn_merge(const float* __restrict__ part_o, const float* __restrict__ part_ml,
                                      float* __restrict__ out, int nh, int splits) {
    const int HD = 256;
    const int h = blockIdx.x, t = blockIdx.y, T = gridDim.y, d = threadIdx.x;
    float M = __int_as_float(0xff800000);
    for (int s = 0; s < splits; ++s) {
        const size_t b = ((size_t)s * T + t) * nh + h;
        if (part_ml[b * 2 + 1] > 0.0f) M = fmaxf(M, part_ml[b * 2]);
    }
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const size_t b = ((size_t)s * T + t) * nh + h;
        const float l = part_ml[b * 2 + 1];
        if (l > 0.0f) {
            const float f = expf(part_ml[b * 2] - M);
            L += l * f;
            o += part_o[b * HD + d] * f;
        }
    }
    out[((size_t)t * nh + h) * HD + d] = o / L;
}
// ---- K-quants (Q4_K, Q6_K): one warp per row, lane i handles values 8i..8i+7
// of each 256-value block. Up to KMAXT inputs per launch: x is [T][cols].
#define KMAXT 8
__device__ __forceinline__ void q4k_lane(const unsigned char* blk, int lane, float* w) {
    float d = half_to_float((unsigned short)(blk[0] | (blk[1] << 8)));
    float dmin = half_to_float((unsigned short)(blk[2] | (blk[3] << 8)));
    int v0 = lane * 8, j = v0 >> 5, c = v0 >> 6, hi = (v0 & 63) >= 32;
    const unsigned char* sc = blk + 4;
    int s, m;
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    float ds = d * s, dm = dmin * m;
    // 8 bytes at an 8-byte aligned offset (blocks are 144 bytes, buffers are
    // 256-byte aligned), loaded at once.
    uint2 qq = *(const uint2*)(blk + 16 + 32 * c + (v0 & 31));
    unsigned int words[2] = {qq.x, qq.y};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int q = (words[i >> 2] >> (8 * (i & 3))) & 0xFF;
        w[i] = ds * (float)(hi ? (q >> 4) : (q & 15)) - dm;
    }
}
__device__ __forceinline__ void q6k_lane(const unsigned char* blk, int lane, float* w) {
    float d = half_to_float((unsigned short)(blk[208] | (blk[209] << 8)));
    int v0 = lane * 8, n = v0 >> 7, wv = v0 & 127, qd = wv >> 5, l0 = wv & 31;
    const unsigned char* ql = blk + n * 64 + (qd & 1) * 32 + l0;
    const unsigned char* qh = blk + 128 + n * 32 + l0;
    int sl = qd >= 2 ? 4 : 0, sh = 2 * qd;
    float ds = d * (float)(signed char)blk[192 + n * 8 + qd * 2 + (l0 >> 4)];
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = ds * (float)((((ql[i] >> sl) & 15) | (((qh[i] >> sh) & 3) << 4)) - 32);
}
// x is staged in shared memory once per block when it fits (use_smem), so the
// 8 warps of a block read it from there instead of each fetching it from cache.
#define KQ_MATMUL(NAME, BYTES, LANEFN)                                                     \
extern "C" __global__ void NAME(const unsigned char* __restrict__ w,                       \
                                const float* __restrict__ x, float* __restrict__ y,         \
                                int rows, int cols, int T, int use_smem) {                  \
    extern __shared__ float xsm[];                                                          \
    if (use_smem) {                                                                         \
        for (int i = threadIdx.x; i < T * cols; i += blockDim.x) xsm[i] = x[i];             \
        __syncthreads();                                                                    \
    }                                                                                       \
    const float* xp = use_smem ? xsm : x;                                                   \
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                                 \
    int lane = threadIdx.x & 31;                                                            \
    if (row >= rows) return;                                                                \
    int nb = cols >> 8;                                                                     \
    const unsigned char* r = w + (size_t)row * nb * BYTES;                                  \
    float sum[KMAXT];                                                                       \
    _Pragma("unroll") for (int t = 0; t < KMAXT; ++t) sum[t] = 0.0f;                        \
    for (int b = 0; b < nb; ++b) {                                                          \
        float wv[8];                                                                        \
        LANEFN(r + (size_t)b * BYTES, lane, wv);                                            \
        const float* xb = xp + b * 256 + lane * 8;                                          \
        _Pragma("unroll") for (int t = 0; t < KMAXT; ++t) {                                 \
            if (t < T) {                                                                    \
                const float4* xt = (const float4*)(xb + (size_t)t * cols);                  \
                float4 a = xt[0], c4 = xt[1];                                               \
                sum[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w             \
                        + wv[4] * c4.x + wv[5] * c4.y + wv[6] * c4.z + wv[7] * c4.w;        \
            }                                                                               \
        }                                                                                   \
    }                                                                                       \
    _Pragma("unroll") for (int t = 0; t < KMAXT; ++t) {                                     \
        if (t < T) {                                                                        \
            float v = sum[t];                                                               \
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);     \
            if (lane == 0) y[(size_t)t * rows + row] = v;                                   \
        }                                                                                   \
    }                                                                                       \
}
KQ_MATMUL(matmul_q4k, 144, q4k_lane)
KQ_MATMUL(matmul_q6k, 210, q6k_lane)

// f32 weights (MoE routers): one warp per row, float4 loads.
extern "C" __global__ void matmul_f32(const float* __restrict__ w, const float* __restrict__ x,
                                      float* __restrict__ y, int rows, int cols, int T) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float4* wr = (const float4*)(w + (size_t)row * cols);
    for (int t = 0; t < T; ++t) {
        const float4* xt = (const float4*)(x + (size_t)t * cols);
        float s = 0.0f;
        for (int i = lane; i < (cols >> 2); i += 32) {
            float4 a = wr[i], b = xt[i];
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) y[(size_t)t * rows + row] = s;
    }
}

extern "C" __global__ void swiglu_f32(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = g[i]; g[i] = v / (1.0f + expf(-v)) * u[i]; }
}
// ---- Fused MoE: one job = (token, one expert or the shared expert, weight).
// moe_gate_up: h[j][r] = silu(gate_r . x_t) * (up_r . x_t) for every job j.
// moe_down:    ys[j][r] = w_j * (down_r . h[j]).
// Both skip a job whose gate address is 0.
// Weight types per job: 1 = Q4_K, 2 = Q6_K, 3 = Q8_0, 4 = Q4_0 (the last two have
// 8 blocks per 256 values).
struct MoeJob {
    unsigned long long gate, up, down;
    int t;
    float w;
    int gty, uty, dty, pad;
};
__device__ __forceinline__ void q8_lane(const unsigned char* blk, int lane, float* w) {
    const unsigned char* b = blk + (lane >> 2) * 34;
    float d = half_to_float((unsigned short)(b[0] | (b[1] << 8)));
    const unsigned char* q = b + 2 + (lane & 3) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = d * (float)(signed char)q[i];
}
__device__ __forceinline__ void q40_lane(const unsigned char* blk, int lane, float* w) {
    const unsigned char* b = blk + (lane >> 2) * 18;
    float d = half_to_float((unsigned short)(b[0] | (b[1] << 8)));
    const unsigned char* q = b + 2 + (lane & 1) * 8;
    int shift = (lane & 2) * 2;
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = d * (float)((int)((q[i] >> shift) & 15) - 8);
}
__device__ __forceinline__ int bytes256(int ty) { return ty == 2 ? 210 : ty == 3 ? 272 : 144; }
__device__ __forceinline__ float kq_row_partial(const unsigned char* row, int ty, const float* x, int cols, int lane) {
    int nb = cols >> 8;
    int bb = bytes256(ty);
    float s = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float wv[8];
        const unsigned char* blk = row + (size_t)b * bb;
        if (ty == 1) q4k_lane(blk, lane, wv); else if (ty == 2) q6k_lane(blk, lane, wv); else if (ty == 3) q8_lane(blk, lane, wv); else q40_lane(blk, lane, wv);
        const float4* xb = (const float4*)(x + b * 256 + lane * 8);
        float4 a = xb[0], c = xb[1];
        s += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * c.x + wv[5] * c.y + wv[6] * c.z + wv[7] * c.w;
    }
    return s;
}
extern "C" __global__ void moe_gate_up(const MoeJob* __restrict__ jobs, const float* __restrict__ x,
                                       float* __restrict__ h, int ffn, int hidden) {
    int j = blockIdx.y;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= ffn) return;
    MoeJob jb = jobs[j];
    if (!jb.gate) return;
    const float* xt = x + (size_t)jb.t * hidden;
    size_t rg = (size_t)(hidden >> 8) * bytes256(jb.gty);
    size_t ru = (size_t)(hidden >> 8) * bytes256(jb.uty);
    float g = warp_sum(kq_row_partial((const unsigned char*)jb.gate + row * rg, jb.gty, xt, hidden, lane));
    float u = warp_sum(kq_row_partial((const unsigned char*)jb.up + row * ru, jb.uty, xt, hidden, lane));
    if (lane == 0) h[(size_t)j * ffn + row] = g / (1.0f + expf(-g)) * u;
}
extern "C" __global__ void moe_down(const MoeJob* __restrict__ jobs, const float* __restrict__ h,
                                    float* __restrict__ ys, int ffn, int hidden) {
    int j = blockIdx.y;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= hidden) return;
    MoeJob jb = jobs[j];
    if (!jb.gate) return;
    size_t rd = (size_t)(ffn >> 8) * bytes256(jb.dty);
    float s = warp_sum(kq_row_partial((const unsigned char*)jb.down + row * rd, jb.dty, h + (size_t)j * ffn, ffn, lane));
    if (lane == 0) ys[(size_t)j * hidden + row] = jb.w * s;
}
// ---- Gated DeltaNet on the GPU (state stays in VRAM).
// dn_conv: causal depthwise conv (kernel 4) + SiLU over all channels, T tokens.
// `stride`: values from one token of qkv to the next.
// With n_snap > 0, the window after token t (t < n_snap) is also written to
// snap[t] (3*ch floats each), for undoing later tokens.
extern "C" __global__ void dn_conv(const float* __restrict__ qkv, const float* __restrict__ w,
                                   float* __restrict__ state, float* __restrict__ out, int ch, int T,
                                   float* __restrict__ snap, int n_snap, int stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float s0 = state[c], s1 = state[ch + c], s2 = state[2 * ch + c];
    const float* wc = w + (size_t)c * 4;
    for (int t = 0; t < T; ++t) {
        float xv = qkv[(size_t)t * stride + c];
        float acc = wc[3] * xv + wc[0] * s0 + wc[1] * s1 + wc[2] * s2;
        out[(size_t)t * ch + c] = acc / (1.0f + expf(-acc));
        s0 = s1; s1 = s2; s2 = xv;
        if (t < n_snap) {
            float* sn = snap + (size_t)t * 3 * ch;
            sn[c] = s0; sn[ch + c] = s1; sn[2 * ch + c] = s2;
        }
    }
    state[c] = s0; state[ch + c] = s1; state[2 * ch + c] = s2;
}
__device__ __forceinline__ float block_sum128(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    return s;
}
// dn_step: one block per value head, 128 threads (one per value dim j); S[h][i][j].
// `zs` and `bs`: values from one token to the next in z, and in bb and aa.
// Qwen4 scales q and k by 1/sqrt(sum + 1e-6) and gates with sigmoid(z). Older
// models scale by 1/max(sqrt(sum), 1e-6) and gate with silu(z).
extern "C" __global__ void dn_step(const float* __restrict__ mixed, const float* __restrict__ z,
                                   const float* __restrict__ bb, const float* __restrict__ aa,
                                   const float* __restrict__ A, const float* __restrict__ dtb,
                                   const float* __restrict__ normw, float* __restrict__ S,
                                   float* __restrict__ out, int T, int nk, int nv, float eps, int tile,
                                   float* __restrict__ snapS, int n_snap, int zs, int bs, int qwen4) {
    const int D = 128;
    int h = blockIdx.x, j = threadIdx.x;
    int kh = tile ? (h % nk) : (h / (nv / nk));
    __shared__ float qs[128], ks[128], red[4];
    int ch = 2 * nk * D + nv * D;
    float* Sh = S + (size_t)h * D * D;
    for (int t = 0; t < T; ++t) {
        const float* m = mixed + (size_t)t * ch;
        float qv = m[kh * D + j], kv = m[nk * D + kh * D + j], vv = m[2 * nk * D + h * D + j];
        float qn = block_sum128(qv * qv, red);
        float kn = block_sum128(kv * kv, red);
        qs[j] = qv / (qwen4 ? sqrtf(qn + 1e-6f) : fmaxf(sqrtf(qn), 1e-6f)) * rsqrtf((float)D);
        ks[j] = kv / (qwen4 ? sqrtf(kn + 1e-6f) : fmaxf(sqrtf(kn), 1e-6f));
        __syncthreads();
        float beta = 1.0f / (1.0f + expf(-bb[(size_t)t * bs + h]));
        float x = aa[(size_t)t * bs + h] + dtb[h];
        float sp = x > 20.0f ? x : log1pf(expf(x));
        float decay = expf(A[h] * sp);
        float kvs = 0.0f;
        for (int i = 0; i < D; ++i) kvs += Sh[i * D + j] * ks[i];
        float delta = beta * (vv - decay * kvs);
        float o = 0.0f;
        // With n_snap > 0, S after token t (t < n_snap) also goes to snapS[t].
        float* sn = t < n_snap ? snapS + (size_t)t * nv * D * D + (size_t)h * D * D : nullptr;
        for (int i = 0; i < D; ++i) {
            float s = decay * Sh[i * D + j] + ks[i] * delta;
            Sh[i * D + j] = s;
            if (sn) sn[i * D + j] = s;
            o += s * qs[i];
        }
        float ss = block_sum128(o * o, red);
        float inv = rsqrtf(ss / (float)D + eps);
        float zv = z[(size_t)t * zs + h * D + j];
        out[(size_t)t * nv * D + h * D + j] = o * inv * normw[j] * ((qwen4 ? 1.0f : zv) / (1.0f + expf(-zv)));
        __syncthreads();
    }
}
// dn_step for Qwen4 with 1024 threads a head. S stays in registers from the first token
// to the last: eight groups of 128 threads hold 16 rows each. The first group also does
// the work on single vectors, for the next token while the others use this one's. With
// S' = decay S + k delta, the output S'q is decay Sq + (k.q) delta, so one pass over S
// gives both sums.
struct __align__(16) DnToken { float q[128], k[128], v[128], beta, decay, kq; };
extern "C" __global__ __launch_bounds__(1024) void dn_step_wide(const float* __restrict__ mixed, const float* __restrict__ z,
                                        const float* __restrict__ bb, const float* __restrict__ aa,
                                        const float* __restrict__ A, const float* __restrict__ dtb,
                                        const float* __restrict__ normw, float* __restrict__ S,
                                        float* __restrict__ out, int T, int nk, int nv, float eps, int tile,
                                        float* __restrict__ snapS, int n_snap, int zs, int bs, int qwen4) {
    const int D = 128, G = 8, R = D / G;
    __shared__ __align__(16) DnToken tok[2];
    __shared__ float sk[G][D], sq[G][D], red[4][4];
    const int h = blockIdx.x, id = threadIdx.x, j = id & 127, g = id >> 7, warp = id >> 5;
    const bool lead = g == 0, first = (id & 31) == 0;
    const int kh = tile ? (h % nk) : (h / (nv / nk)), ch = 2 * nk * D + nv * D;
    float* mine = S + ((size_t)h * D + g * R) * D + j;
    float s[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) s[i] = mine[i * D];
    float qv = 0.0f, kv = 0.0f, vv = 0.0f, o = 0.0f;
    // Reads token t's vectors and starts their sums.
    #define DN_READ(t) \
        if (lead) { \
            const float* m = mixed + (size_t)(t) * ch; \
            qv = m[kh * D + j]; kv = m[(nk + kh) * D + j]; vv = m[(2 * nk + h) * D + j]; \
            const float a = warp_sum(qv * qv), b = warp_sum(kv * kv), c = warp_sum(qv * kv); \
            if (first) { red[0][warp] = a; red[1][warp] = b; red[2][warp] = c; } \
        }
    // Once the sums are there, scales the vectors.
    #define DN_SHARE(t) \
        if (lead) { \
            const float a = rsqrtf(red[0][0] + red[0][1] + red[0][2] + red[0][3] + 1e-6f) * rsqrtf((float)D); \
            const float b = rsqrtf(red[1][0] + red[1][1] + red[1][2] + red[1][3] + 1e-6f); \
            DnToken& n = tok[(t) & 1]; \
            n.q[j] = qv * a; n.k[j] = kv * b; n.v[j] = vv; \
            if (id == 0) { \
                const float x = aa[(size_t)(t) * bs + h] + dtb[h]; \
                n.beta = 1.0f / (1.0f + expf(-bb[(size_t)(t) * bs + h])); \
                n.decay = expf(A[h] * (x > 20.0f ? x : log1pf(expf(x)))); \
                n.kq = (red[2][0] + red[2][1] + red[2][2] + red[2][3]) * a * b; \
            } \
        }
    // The output of token t, once the sum of its squares is there.
    #define DN_OUT(t) \
        if (lead) { \
            const float inv = rsqrtf((red[3][0] + red[3][1] + red[3][2] + red[3][3]) / (float)D + eps); \
            const float zv = z[(size_t)(t) * zs + h * D + j]; \
            out[((size_t)(t) * nv + h) * D + j] = o * inv * normw[j] / (1.0f + expf(-zv)); \
        }
    DN_READ(0)
    __syncthreads();
    DN_SHARE(0)
    for (int t = 0; t < T; ++t) {
        __syncthreads();
        const DnToken& n = tok[t & 1];
        if (t > 0) { DN_OUT(t - 1) }
        float a = 0.0f, b = 0.0f;
        #pragma unroll
        for (int i = 0; i < R; i += 4) {
            const float4 k = *(const float4*)&n.k[g * R + i], q = *(const float4*)&n.q[g * R + i];
            a += s[i] * k.x + s[i + 1] * k.y + s[i + 2] * k.z + s[i + 3] * k.w;
            b += s[i] * q.x + s[i + 1] * q.y + s[i + 2] * q.z + s[i + 3] * q.w;
        }
        sk[g][j] = a; sq[g][j] = b;
        if (t + 1 < T) { DN_READ(t + 1) }
        __syncthreads();
        a = 0.0f;
        #pragma unroll
        for (int i = 0; i < G; ++i) a += sk[i][j];
        const float decay = n.decay, delta = n.beta * (n.v[j] - decay * a);
        #pragma unroll
        for (int i = 0; i < R; i += 4) {
            const float4 k = *(const float4*)&n.k[g * R + i];
            s[i] = decay * s[i] + k.x * delta; s[i + 1] = decay * s[i + 1] + k.y * delta;
            s[i + 2] = decay * s[i + 2] + k.z * delta; s[i + 3] = decay * s[i + 3] + k.w * delta;
        }
        if (t < n_snap) {
            float* sn = snapS + (((size_t)t * nv + h) * D + g * R) * D + j;
            #pragma unroll
            for (int i = 0; i < R; ++i) sn[i * D] = s[i];
        }
        if (lead) {
            b = 0.0f;
            #pragma unroll
            for (int i = 0; i < G; ++i) b += sq[i][j];
            o = decay * b + n.kq * delta;
            const float c = warp_sum(o * o);
            if (first) red[3][warp] = c;
        }
        if (t + 1 < T) { DN_SHARE(t + 1) }
    }
    __syncthreads();
    DN_OUT(T - 1)
    #undef DN_READ
    #undef DN_SHARE
    #undef DN_OUT
    #pragma unroll
    for (int i = 0; i < R; ++i) mine[i * D] = s[i];
}
// ---- Resident hidden state (the decode path keeps x on the GPU between layers).
// rmsnorm_rows: one block per row; y = x / sqrt(mean(x^2) + eps) * w.
// w holds `groups` rows of weights, used in turn.
extern "C" __global__ void rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ y, int cols, float eps, int groups) {
    __shared__ float red[32];
    w += (size_t)(blockIdx.x % groups) * cols;
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { float v = xr[i]; s += v * v; }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    float inv = 1.0f / sqrtf(red[0] / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}
extern "C" __global__ void add_into(float* __restrict__ x, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
// moe_accum: x[t] += cpu[t] + the job outputs of token t, in job order (the
// same order the host path sums them in).
extern "C" __global__ void moe_accum(float* __restrict__ x, const float* __restrict__ cpu,
                                     const float* __restrict__ ys, const MoeJob* __restrict__ jobs,
                                     int n_jobs, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= hidden) return;
    float s = cpu[(size_t)t * hidden + i];
    for (int j = 0; j < n_jobs; ++j) if (jobs[j].t == t) s += ys[(size_t)j * hidden + i];
    x[(size_t)t * hidden + i] += s;
}
"#;

/// Largest batch one matmul_q8_0 launch handles (MAXT in the kernel).
const MAX_BATCH: usize = 16;
/// Largest batch one K-quant launch handles (KMAXT in the kernel).
const K_BATCH: usize = 8;

/// Weight formats the GPU kernels handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WType {
    Q8,
    Q4K,
    Q6K,
    /// Routed experts only.
    Q40,
    F32,
}

impl WType {
    fn of(t: GgmlType) -> Option<Self> {
        match t {
            GgmlType::Q8_0 => Some(Self::Q8),
            GgmlType::Q4K => Some(Self::Q4K),
            GgmlType::Q6K => Some(Self::Q6K),
            GgmlType::Q4_0 => Some(Self::Q40),
            GgmlType::F32 => Some(Self::F32),
            _ => None,
        }
    }

    fn batch(self) -> usize {
        if self == Self::Q8 {
            MAX_BATCH
        } else {
            K_BATCH
        }
    }
}
/// Rows per warp in matmul_q8_0 (ROWS in the kernel).
const MATMUL_ROWS: u32 = 4;
/// Batches up to this size use matmul_small_q8_0 (SMALLT in the kernel).
const SMALL_BATCH: usize = 4;

const WARPS_PER_BLOCK: u32 = 8;

enum Loc {
    Resident { data: CudaSlice<u8> },
    /// Bytes `offset..offset + len` of streamed layer number `layer`.
    Streamed { layer: usize, offset: usize, len: usize },
}

struct DevTensor {
    loc: Loc,
    rows: usize,
    cols: usize,
    ty: WType,
}

/// One layer's Q8_0 matrices packed back to back in pinned RAM.
struct StreamedLayer {
    blk: usize,
    host: PinnedHostSlice<u8>,
}

/// Which streamed layer each staging buffer holds (or is copying in).
struct Staging {
    bufs: Vec<CudaSlice<u8>>,
    holds: [Option<usize>; 2],
    last_used: usize,
    copies: u64,
    bytes: u64,
}

/// The last `gmax` rows of a CPU-layer matrix, pinned in RAM so the GPU can take
/// a share of its rows each call (see `split_matmul`).
struct SplitTensor {
    host: PinnedHostSlice<u8>,
    gmax: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

/// GPU share of the rows per batch-size bucket (1, 2, 3-4, 5-8, 9-16 inputs).
const SPLIT_BUCKETS: usize = 5;

fn split_bucket(n: usize) -> usize {
    match n {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

/// DeltaNet recurrent state in VRAM: per layer (S, conv window), and whose
/// conversation it holds.
struct DnState {
    layers: HashMap<usize, (CudaSlice<f32>, CudaSlice<f32>)>,
    owner: HashMap<usize, (u64, usize)>,
    /// Per layer: `max_snap` copies of (S, conv window), taken after each of a
    /// pass's first tokens when asked (draft verification), so rejected tokens
    /// are undone with a device copy instead of a re-run. One float each when
    /// snapshots are off.
    snaps: HashMap<usize, (CudaSlice<f32>, CudaSlice<f32>)>,
    max_snap: usize,
    /// Per layer: (conversation, position of the pass's first token, snapshots
    /// taken). Snapshot k is the state after position base + k.
    snap_at: HashMap<usize, (u64, usize, usize)>,
    nk: usize,
    nv: usize,
    ch: usize,
    eps: f32,
    tile: bool,
    /// Qwen4's variant of the step (see the kernel).
    qwen4: bool,
}

/// A DeltaNet layer's projections, with the distance between tokens in each.
struct DnInputs<'a> {
    qkv: CudaView<'a, f32>,
    qkv_stride: usize,
    z: CudaView<'a, f32>,
    z_stride: usize,
    beta: CudaView<'a, f32>,
    alpha: CudaView<'a, f32>,
    /// For both beta and alpha.
    ba_stride: usize,
}

/// Routed experts cached in VRAM: `slots` per layer, each holding one expert's
/// gate, up and down matrices. Filled on misses while slots are free, then
/// swapped by usage: experts the router keeps picking replace unused ones.
/// A cache slot without an expert.
const FREE: i32 = -1;
/// A cache slot that holds a page of a KV cache instead of an expert.
const LENT: i32 = -2;

struct ExpertCache {
    policy: CachePolicy,
    arena: CudaSlice<u8>,
    /// The arena's address. Kernels started with it are not tracked by `arena`: they
    /// wait for `loaded` of their layer and leave an event in `read`. So a load for one
    /// layer doesn't hold up the others.
    arena_at: u64,
    /// Per layer: the last load, on the copy stream.
    loaded: Vec<Option<cudarc::driver::CudaEvent>>,
    /// Per layer: the last kernels that read its slots by address.
    read: Vec<Option<cudarc::driver::CudaEvent>>,
    slots: usize,
    slot_bytes: usize,
    /// Per layer: (offset in slot, bytes, type, rows, cols) for gate, up, down.
    /// Formats can differ between layers (Q4_K_M uses Q6_K for some layers'
    /// down matrices), so each part's room in a slot is its largest size.
    parts: Vec<[ExpertPart; 3]>,
    /// [layer][expert] -> slot, or -1.
    map: Vec<Vec<i32>>,
    /// [layer][slot] -> expert, or FREE or LENT.
    owner: Vec<Vec<i32>>,
    counts: Vec<Vec<f32>>,
    calls: Vec<u32>,
    /// Per layer: the stacked gate/up/down tensors in the file, and their file offsets.
    src: Vec<[(&'static [u8], usize); 3]>,
    /// The file each layer comes from.
    files: Vec<&'static GgufFile>,
    hits: u64,
    misses: u64,
    fills: u64,
    swaps: u64,
    /// Time spent in cache upkeep (loads run on the critical path).
    upkeep_ns: u64,
    /// Pinned buffers, one slot each, used in turn: an expert is copied from the
    /// file into one, then DMA'd to VRAM on the copy stream while the next layer
    /// runs. A buffer's own event makes reuse wait for its previous copy.
    staging: Vec<cudarc::driver::PinnedHostSlice<u8>>,
    next_stage: usize,
    /// Of upkeep_ns, the time copying from the file into staging.
    copy_ns: u64,
    /// Upkeep of the last MoE call (layer, missed experts, experts used), run
    /// later by `flush_upkeep`: on the resident path while the GPU works on
    /// the next layer, so the copies don't hold up the MoE sum.
    pending: Option<Pending>,
    tier: Option<Tier>,
    /// Shares missed experts between the CPU and the GPU (see `split`).
    split: Option<split::Split>,
    /// Missed experts run on the GPU from the streaming tier.
    streamed: u64,
}

impl ExpertCache {
    /// Counts the experts that `tokens` tokens of a layer used, for the cache policy.
    fn count_uses(&mut self, layer: usize, tokens: usize, used: &[usize]) {
        if let CachePolicy::Lfu { decay, .. } = self.policy {
            let d = decay.powi(tokens as i32);
            self.counts[layer].iter_mut().for_each(|c| *c *= d);
        }
        used.iter().for_each(|&e| self.counts[layer][e] += 1.0);
    }
}

/// A MoE call's deferred upkeep: layer, missed experts, experts used, and the
/// experts the CPU computed (candidates for the streaming tier).
type Pending = (usize, Vec<usize>, Vec<usize>, Vec<usize>);

/// Betelgeuse-style streaming tier (`--stream-gb`): whole expert slot images
/// in pinned RAM, `per_layer` slots per layer. A missed expert held here can be
/// DMA'd into `ring` (a few VRAM slots) and run on the GPU while the CPU runs
/// the other missed experts. Filled with experts the CPU computed, in the idle
/// time while the GPU runs the next layer; their file pages are released, so
/// RAM use stays about the same.
struct Tier {
    host: cudarc::driver::PinnedHostSlice<u8>,
    per_layer: usize,
    /// [layer][expert] -> slot within the layer's range, or -1.
    map: Vec<Vec<i32>>,
    /// [layer][slot] -> expert, or -1.
    owner: Vec<Vec<i32>>,
    ring: CudaSlice<u8>,
    ring_slots: usize,
    /// The last copy that reads `host`; slots are overwritten only after it.
    last_dma: Option<cudarc::driver::CudaEvent>,
    fills: u64,
}

/// Experts brought into the streaming tier per MoE call, and how much more a
/// newcomer must be used than the entry it replaces (each fill is a 2 MB
/// memcpy, so churn costs real time).
const TIER_FILL_PER_CALL: usize = 1;
const TIER_MARGIN: f32 = 2.0;

/// Cost model for splitting a layer's missed experts between the CPU and the
/// GPU: (ms per CPU round, ms per streamed expert). The CPU works in rounds:
/// `split` row chunks per matrix over the pool's threads, so 1 and 2 missed
/// experts take the same time on 4 threads. A streamed expert costs one 2 MB
/// DMA (~0.085 ms at 25 GB/s). OMNI_STREAM_COST="round_ms,dma_ms" overrides.
fn stream_cost() -> (f32, f32) {
    static C: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("OMNI_STREAM_COST")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            })
            .unwrap_or((0.19, 0.085))
    })
}

/// How many of `m` missed experts to stream (at most `avail`, the ones the
/// tier holds), so that the CPU's rounds and the GPU's copies finish together
/// as early as possible. `per_round`: experts the CPU finishes per round.
fn stream_count(m: usize, avail: usize, per_round: usize) -> usize {
    let (round, dma) = stream_cost();
    let per_round = per_round.max(1);
    let cost = |g: usize| -> f32 {
        let c = m - g;
        let cpu = c.div_ceil(per_round) as f32 * round;
        let gpu = g as f32 * dma;
        cpu.max(gpu)
    };
    (0..=avail.min(m)).min_by(|&a, &b| cost(a).total_cmp(&cost(b)).then(a.cmp(&b))).unwrap_or(0)
}

/// Expert `e`'s gate, up and down bytes in the mapped file.
fn expert_images(src: &[(&'static [u8], usize); 3], parts: &[ExpertPart; 3], e: usize) -> split::Images {
    [0, 1, 2].map(|k| &src[k].0[e * parts[k].1..(e + 1) * parts[k].1])
}

/// Copies expert `e`'s gate, up and down bytes from the file into `dst`, laid
/// out like a cache slot (`parts` gives the offsets), with a parallel memcpy.
fn fill_image(parts: &[ExpertPart; 3], src: &[(&'static [u8], usize); 3], layer: usize, e: usize, dst: &mut [u8]) -> Result<()> {
    use rayon::prelude::*;
    const CHUNK: usize = 128 * 1024;
    let mut jobs: Vec<(&mut [u8], &[u8])> = Vec::new();
    let mut rest: &mut [u8] = dst;
    let mut at = 0;
    for k in 0..3 {
        let (off, per, ..) = parts[k];
        let (data, _) = src[k];
        ensure!(off >= at && (e + 1) * per <= data.len(), "layer {layer} expert {e} part {k}: offset {off} or size {per} doesn't fit");
        let tail = std::mem::take(&mut rest);
        ensure!(tail.len() >= off - at + per, "layer {layer} expert {e} part {k}: the slot image is too small");
        let (_, tail) = tail.split_at_mut(off - at);
        let (d, tail) = tail.split_at_mut(per);
        rest = tail;
        at = off + per;
        jobs.extend(d.chunks_mut(CHUNK).zip(data[e * per..(e + 1) * per].chunks(CHUNK)));
    }
    jobs.into_par_iter().for_each(|(d, s)| d.copy_from_slice(s));
    Ok(())
}

/// First line of a hot-expert list (see `Gpu::save_hot`).
const HOT_MAGIC: &str = "omni-hot-experts 1";

/// Pinned staging buffers for expert loads (about 2 MB each).
const STAGING_BUFFERS: usize = 16;

/// Where one expert matrix sits in a cache slot: (offset, bytes, type, rows, cols).
type ExpertPart = (usize, usize, WType, usize, usize);

/// Expert cache policy. Override with OMNI_CACHE="rounds,every,count" or
/// "lfu,decay,margin,loads"; `omni cache-sim` compares them on route traces.
#[derive(Clone, Copy, Debug)]
pub enum CachePolicy {
    /// Fill free slots (up to 4 per call); every `every` calls per layer swap
    /// up to `count` uncached experts in whose use count beats the weakest
    /// cached one by more than 2; counts halve each round.
    Rounds { every: u32, count: usize },
    /// Use counts decay by `decay` per token; after each call up to `loads`
    /// missed experts come in, each replacing the lowest-count cached expert not
    /// used in that call when its count is higher by more than `margin`.
    Lfu { decay: f32, margin: f32, loads: usize },
}

impl CachePolicy {
    /// Measured with async loads and deferred upkeep (35B, two prompts, two
    /// runs each): rounds 4/1 33.8/36.5 tokens/s, 16/4 33.6/35.6, 8/2
    /// 33.8/34.6, 2/1 32.8/35.2; lfu 0.98,2,1 30.0/31.5. Small, even swap
    /// rounds hide behind the next layer's GPU work; bursts don't.
    pub const OLDER: Self = Self::Rounds { every: 4, count: 1 };
    /// Qwen4 with a third of its experts in VRAM: this finds 80% of the lookups
    /// there, `OLDER` 74%, which writes 36-45 tokens/s instead of 33-42.
    pub const QWEN4: Self = Self::Lfu { decay: 0.98, margin: 1.5, loads: 1 };
}

/// Experts copied in per layer per MoE call while slots are free (rounds policy).
const FILL_PER_CALL: usize = 4;

/// `default` holds unless OMNI_CACHE names another policy.
fn cache_policy(default: CachePolicy) -> CachePolicy {
    static P: std::sync::OnceLock<Option<CachePolicy>> = std::sync::OnceLock::new();
    let named = P.get_or_init(|| {
        let v = std::env::var("OMNI_CACHE").ok()?;
        let parts: Vec<&str> = v.split(',').map(str::trim).collect();
        let parsed = match parts.as_slice() {
            ["rounds", e, c] => e.parse().ok().zip(c.parse().ok()).map(|(every, count)| CachePolicy::Rounds { every, count }),
            ["lfu", d, m, k] => d.parse().ok().zip(m.parse().ok()).zip(k.parse().ok()).map(|((decay, margin), loads)| CachePolicy::Lfu { decay, margin, loads }),
            _ => None,
        };
        if parsed.is_none() {
            eprintln!("[OMNI_CACHE={v:?} is not \"rounds,every,count\" or \"lfu,decay,margin,loads\"; using {default:?}]");
        }
        parsed
    });
    named.unwrap_or(default)
}

/// With OMNI_ROUTE_TRACE=path, appends one line per token per MoE call:
/// "layer e1 e2 ...". `omni cache-sim` replays it to compare cache policies.
fn route_trace(layer: usize, routes: &[crate::model::Routes]) -> Result<()> {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let f = FILE.get_or_init(|| {
        let path = std::env::var("OMNI_ROUTE_TRACE").ok()?;
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(f) => Some(Mutex::new(f)),
            Err(e) => {
                eprintln!("[route trace: can't open {path}: {e}; tracing is off]");
                None
            }
        }
    });
    let Some(f) = f else { return Ok(()) };
    let mut s = String::new();
    for r in routes {
        s.push_str(&layer.to_string());
        for &(e, _) in r {
            s.push(' ');
            s.push_str(&e.to_string());
        }
        s.push('\n');
    }
    f.lock().map_err(|_| anyhow!("route trace lock poisoned"))?.write_all(s.as_bytes()).context("appending to OMNI_ROUTE_TRACE")
}

/// A forward pass whose hidden state stays in VRAM: `x` is the residual stream
/// (n x hidden), `hs` the normed input of the current sub-layer.
struct Resident {
    x: CudaSlice<f32>,
    hs: CudaSlice<f32>,
    n: usize,
    hidden: usize,
}

/// A weight type's code in the kernels' `MoeJob`.
fn job_type(ty: WType) -> Result<i32> {
    match ty {
        WType::Q4K => Ok(1),
        WType::Q6K => Ok(2),
        WType::Q8 => Ok(3),
        WType::Q40 => Ok(4),
        other => bail!("the fused MoE kernels don't handle {other:?}"),
    }
}

/// One MoE layer's GPU work in flight, and the CPU experts' result.
struct MoeDone {
    /// CPU experts' weighted sum per token.
    out: Vec<Vec<f32>>,
    /// Job outputs (n_jobs x hidden), already weighted.
    yd: CudaSlice<f32>,
    jd: CudaSlice<u8>,
    /// Token of each job, in job order.
    job_tokens: Vec<usize>,
}

/// One parked KV layer: the used part of each buffer.
enum ParkedKv {
    F16 { k: Vec<u16>, v: Vec<u16> },
    Q8 { k: Vec<u8>, v: Vec<u8>, ks: Vec<u16>, vs: Vec<u16> },
}

/// A conversation's GPU state in host memory (`Gpu::park`).
pub struct ParkedGpu {
    /// (layer, is the MTP draft cache, positions, data)
    kv: Vec<(usize, bool, usize, ParkedKv)>,
    /// (layer, positions, S, conv window)
    dn: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
}

impl ParkedGpu {
    fn write(&self, w: &mut crate::persist::W) -> Result<()> {
        w.usize(self.kv.len())?;
        for (l, is_mtp, len, data) in &self.kv {
            w.usize(*l)?;
            w.bool(*is_mtp)?;
            w.usize(*len)?;
            match data {
                ParkedKv::F16 { k, v } => {
                    w.u64(0)?;
                    w.slice(k)?;
                    w.slice(v)?;
                }
                ParkedKv::Q8 { k, v, ks, vs } => {
                    w.u64(1)?;
                    w.slice(k)?;
                    w.slice(v)?;
                    w.slice(ks)?;
                    w.slice(vs)?;
                }
            }
        }
        w.usize(self.dn.len())?;
        for (l, len, st, conv) in &self.dn {
            w.usize(*l)?;
            w.usize(*len)?;
            w.slice(st)?;
            w.slice(conv)?;
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        let kv: usize = self
            .kv
            .iter()
            .map(|(_, _, _, d)| match d {
                ParkedKv::F16 { k, v } => 2 * (k.len() + v.len()),
                ParkedKv::Q8 { k, v, ks, vs } => k.len() + v.len() + 2 * (ks.len() + vs.len()),
            })
            .sum();
        kv + self.dn.iter().map(|(_, _, s, c)| 4 * (s.len() + c.len())).sum::<usize>()
    }
}

/// f16 K and V for the attention layers the GPU holds, sized for `max_ctx` positions.
/// One attention layer's K and V caches in VRAM.
enum KvLayer {
    F16 { k: CudaSlice<u16>, v: CudaSlice<u16> },
    /// int8 values with one f16 scale per 32 (Q8_0 style): 272 bytes per head
    /// row of 256 against 512 for f16.
    Q8 { k: CudaSlice<u8>, v: CudaSlice<u8>, ks: CudaSlice<u16>, vs: CudaSlice<u16> },
}

/// Q8_0-style quantization of rows: per 32 values, scale d = max|x| / 127
/// (stored as f16) and q = round(x / d). Returns (values, scales).
fn quantize_q8_rows(rows: &[Vec<f32>]) -> (Vec<u8>, Vec<u16>) {
    let n: usize = rows.iter().map(Vec::len).sum();
    let mut q = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n / 32);
    for block in rows.iter().flat_map(|r| r.chunks(32)) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d16 = half::f16::from_f32(amax / 127.0);
        let df = d16.to_f32();
        let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
        d.push(d16.to_bits());
        q.extend(block.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    (q, d)
}

struct KvCache {
    layers: HashMap<usize, KvLayer>,
    max_ctx: usize,
    nkv: usize,
    hd: usize,
    /// Per layer: the conversation whose positions are in its cache, and how
    /// many it holds. Per layer because the MTP block's layer holds the draft
    /// cache (conversation 0), not the main conversation.
    owner: HashMap<usize, (u64, usize)>,
}

pub struct Gpu {
    ctx: Arc<CudaContext>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    copy_stream: Arc<CudaStream>,
    matvec_q8: CudaFunction,
    matmul_q8: CudaFunction,
    matmul_small_q8: CudaFunction,
    matmul2_q8: CudaFunction,
    matmul_q4k: CudaFunction,
    matmul_q6k: CudaFunction,
    matmul_f32: CudaFunction,
    moe_gate_up: CudaFunction,
    moe_down: CudaFunction,
    dn_conv: CudaFunction,
    dn_step: CudaFunction,
    dn_step_wide: CudaFunction,
    dn: Mutex<Option<DnState>>,
    experts: Mutex<Option<ExpertCache>>,
    attn_q8: CudaFunction,
    rmsnorm_rows: CudaFunction,
    add_into: CudaFunction,
    moe_accum: CudaFunction,
    /// The hidden state of the tokens in flight, while a resident pass runs.
    res: Mutex<Option<Resident>>,
    tensors: HashMap<String, DevTensor>,
    streamed: Vec<StreamedLayer>,
    staging: Mutex<Option<Staging>>,
    attn: CudaFunction,
    attn_gqa_f16: CudaFunction,
    attn_gqa_q8: CudaFunction,
    attn_merge: CudaFunction,
    /// OMNI_ATTN=old: the per-head attention kernels (for comparing).
    attn_old: bool,
    /// Streaming multiprocessors, for sizing attention splits.
    sms: usize,
    kv: Mutex<Option<KvCache>>,
    splits: HashMap<String, SplitTensor>,
    split_stage: Mutex<Option<CudaSlice<u8>>>,
    /// Current GPU share per batch bucket, tuned so the GPU part and the CPU
    /// part finish together.
    split_frac: Mutex<[f64; SPLIT_BUCKETS]>,
    split_max: f64,
    /// Bytes pinned for row sharing.
    pub split_pinned: u64,
    /// Bytes of VRAM reserved for the KV cache.
    pub kv_bytes: u64,
    /// Weight bytes resident in VRAM.
    pub bytes: u64,
    /// Weight bytes held in pinned RAM for streaming.
    pub pinned_bytes: u64,
}

fn kernel_source() -> String {
    format!("{KERNELS}{}{}", qwen4::KERNELS, qwen4::EYE_KERNELS)
}

fn cuda_err<E: std::fmt::Debug>(what: impl std::fmt::Display) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{what}: {e:?}")
}

/// Keeps freed buffers for the next kernels. By default the driver gives them back
/// at every wait for the GPU, and reserving 16 MB again takes about 1 ms.
/// What an earlier model in this process left in the pool is given back first:
/// it would look like another program's memory when the next model is planned.
fn keep_freed_memory(ctx: &CudaContext) -> std::result::Result<(), cudarc::driver::DriverError> {
    use cudarc::driver::sys;
    if !ctx.has_async_alloc() {
        return Ok(());
    }
    let (mut pool, mut keep) = (std::ptr::null_mut(), u64::MAX);
    // SAFETY: the device is open, trimming leaves buffers in use alone, and the attribute is one u64 that the call only reads.
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        // The pool only gives back buffers whose free the GPU has finished.
        ctx.synchronize()?;
        sys::cuMemPoolTrimTo(pool, 0).result()?;
        sys::cuMemPoolSetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, (&raw mut keep).cast()).result()
    }
}

fn layer_matrices(file: &GgufFile, prefix: &str) -> Vec<String> {
    file.header
        .tensors
        .iter()
        .filter(|t| t.name.starts_with(prefix) && t.ty == GgmlType::Q8_0 && t.rows() > 1)
        .map(|t| t.name.clone())
        .collect()
}

impl Gpu {
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal).map_err(cuda_err(format!("opening CUDA device {ordinal} (does `nvidia-smi` see the card?)")))?;
        keep_freed_memory(&ctx).map_err(cuda_err("setting up the GPU's memory pool"))?;
        let stream = ctx.default_stream();
        let copy_stream = ctx.new_stream().map_err(cuda_err("creating the copy stream"))?;
        let ptx = compile_ptx_with_opts(kernel_source(), CompileOptions { use_fast_math: Some(false), arch: Some("compute_80"), ..Default::default() })
            .map_err(cuda_err("compiling the CUDA kernels with NVRTC (is libnvrtc installed with the CUDA toolkit?)"))?;
        let module = ctx.load_module(ptx).map_err(cuda_err("loading the compiled kernels"))?;
        // Fail early, with a useful message, when another program holds the card.
        if let Ok((free, total)) = ctx.mem_get_info() {
            if free < 2_000_000_000 {
                anyhow::bail!(
                    "only {:.2} GB of the GPU's {:.2} GB is free. Another program is probably using it: check `nvidia-smi` (another omni chat?) and close it first",
                    free as f64 / 1e9,
                    total as f64 / 1e9
                );
            }
        }
        let matvec_q8 = module.load_function("matvec_q8_0").map_err(cuda_err("finding kernel matvec_q8_0"))?;
        let matmul_q8 = module.load_function("matmul_q8_0").map_err(cuda_err("finding kernel matmul_q8_0"))?;
        let matmul_small_q8 = module.load_function("matmul_small_q8_0").map_err(cuda_err("finding kernel matmul_small_q8_0"))?;
        let matmul2_q8 = module.load_function("matmul2_q8_0").map_err(cuda_err("finding kernel matmul2_q8_0"))?;
        let matmul_q4k = module.load_function("matmul_q4k").map_err(cuda_err("finding kernel matmul_q4k"))?;
        let matmul_q6k = module.load_function("matmul_q6k").map_err(cuda_err("finding kernel matmul_q6k"))?;
        let matmul_f32 = module.load_function("matmul_f32").map_err(cuda_err("finding kernel matmul_f32"))?;
        let moe_gate_up = module.load_function("moe_gate_up").map_err(cuda_err("finding kernel moe_gate_up"))?;
        let moe_down = module.load_function("moe_down").map_err(cuda_err("finding kernel moe_down"))?;
        let dn_conv = module.load_function("dn_conv").map_err(cuda_err("finding kernel dn_conv"))?;
        let dn_step = module.load_function("dn_step").map_err(cuda_err("finding kernel dn_step"))?;
        let dn_step_wide = module.load_function("dn_step_wide").map_err(cuda_err("finding kernel dn_step_wide"))?;
        let attn = module.load_function("attn_f16").map_err(cuda_err("finding kernel attn_f16"))?;
        let attn_q8 = module.load_function("attn_q8").map_err(cuda_err("finding kernel attn_q8"))?;
        let attn_gqa_f16 = module.load_function("attn_gqa_f16").map_err(cuda_err("finding kernel attn_gqa_f16"))?;
        let attn_gqa_q8 = module.load_function("attn_gqa_q8").map_err(cuda_err("finding kernel attn_gqa_q8"))?;
        let attn_merge = module.load_function("attn_merge").map_err(cuda_err("finding kernel attn_merge"))?;
        let sms = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(cuda_err("reading the GPU's multiprocessor count"))?
            .max(1) as usize;
        let attn_old = std::env::var("OMNI_ATTN").is_ok_and(|v| v == "old");
        let rmsnorm_rows = module.load_function("rmsnorm_rows").map_err(cuda_err("finding kernel rmsnorm_rows"))?;
        let add_into = module.load_function("add_into").map_err(cuda_err("finding kernel add_into"))?;
        let moe_accum = module.load_function("moe_accum").map_err(cuda_err("finding kernel moe_accum"))?;
        Ok(Self {
            attn_q8,
            rmsnorm_rows,
            add_into,
            moe_accum,
            res: Mutex::new(None),
            ctx,
            module,
            stream,
            copy_stream,
            matvec_q8,
            matmul_q8,
            matmul_small_q8,
            matmul2_q8,
            matmul_q4k,
            matmul_q6k,
            matmul_f32,
            moe_gate_up,
            moe_down,
            dn_conv,
            dn_step,
            dn_step_wide,
            dn: Mutex::new(None),
            experts: Mutex::new(None),
            tensors: HashMap::new(),
            streamed: Vec::new(),
            staging: Mutex::new(None),
            attn,
            attn_gqa_f16,
            attn_gqa_q8,
            attn_merge,
            attn_old,
            sms,
            kv: Mutex::new(None),
            splits: HashMap::new(),
            split_stage: Mutex::new(None),
            split_frac: Mutex::new([0.15, 0.25, 0.35, 0.4, 0.45]),
            split_max: 0.0,
            split_pinned: 0,
            kv_bytes: 0,
            bytes: 0,
            pinned_bytes: 0,
        })
    }

    /// (free, total) VRAM in bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.ctx.mem_get_info().map_err(cuda_err("asking the GPU for its free memory"))
    }

    /// Hands the pool's unused memory back to the card, so that buffers left over
    /// from short passes don't stand in the way of larger ones.
    fn trim_pool(&self) -> Result<()> {
        use cudarc::driver::sys;
        if !self.ctx.has_async_alloc() {
            return Ok(());
        }
        self.ctx.synchronize().map_err(cuda_err("waiting before trimming the memory pool"))?;
        let mut pool = std::ptr::null_mut();
        // SAFETY: the device is open; only memory that nothing uses is released.
        unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, self.ctx.cu_device()).result().and_then(|_| sys::cuMemPoolTrimTo(pool, 0).result()) }.map_err(cuda_err("trimming the memory pool"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn check_matrix(file: &GgufFile, name: &str) -> Result<(usize, usize, usize)> {
        let (t, d) = file.tensor_data(name)?;
        let ty = WType::of(t.ty).with_context(|| format!("{name} is {:?}; the GPU handles Q8_0, Q4_K and Q6_K", t.ty))?;
        let unit = match ty {
            WType::Q8 => 32,
            WType::F32 => 4,
            _ => 256,
        };
        ensure!(t.cols() % unit == 0, "{name} has rows of {} values, not a multiple of {unit}", t.cols());
        Ok((t.rows() as usize, t.cols() as usize, d.len()))
    }

    /// Copies one Q8_0 weight matrix into VRAM to stay.
    pub fn upload(&mut self, file: &GgufFile, name: &str) -> Result<()> {
        let (rows, cols, len) = Self::check_matrix(file, name)?;
        let (_, d) = file.tensor_data(name)?;
        let data = self
            .stream
            .clone_htod(d)
            .map_err(cuda_err(format!("copying {name} ({:.0} MB) to the GPU after {:.2} GB already there (out of VRAM?)", len as f64 / 1e6, self.bytes as f64 / 1e9)))?;
        self.bytes += len as u64;
        let ty = WType::of(file.header.tensor(name).map(|t| t.ty).unwrap_or(GgmlType::Q8_0)).context("unsupported weight type")?;
        self.tensors.insert(name.to_string(), DevTensor { loc: Loc::Resident { data }, rows, cols, ty });
        Ok(())
    }

    /// Uploads every Q8_0 matrix of a layer into VRAM; returns how many.
    pub fn upload_prefix(&mut self, file: &GgufFile, prefix: &str) -> Result<usize> {
        let names = layer_matrices(file, prefix);
        for n in &names {
            self.upload(file, n)?;
        }
        Ok(names.len())
    }

    /// Copies layer `blk`'s Q8_0 matrices into pinned RAM, to be streamed to the
    /// GPU each token. Call `start_streaming` after the last one.
    pub fn add_streamed_layer(&mut self, file: &GgufFile, blk: usize) -> Result<()> {
        ensure!(self.staging.lock().map_err(|_| anyhow!("staging lock poisoned"))?.is_none(), "layer {blk} added after streaming started");
        let names = layer_matrices(file, &format!("blk.{blk}."));
        ensure!(!names.is_empty(), "layer {blk} has no Q8_0 matrices to stream");
        let mut parts = Vec::with_capacity(names.len());
        let mut total = 0;
        for n in &names {
            let (rows, cols, len) = Self::check_matrix(file, n)?;
            parts.push((n.clone(), rows, cols, total, len));
            total += len;
        }
        // SAFETY: the buffer is fully written below before anything reads it.
        let mut host = unsafe { self.ctx.alloc_pinned::<u8>(total) }
            .map_err(cuda_err(format!("pinning {:.0} MB of RAM for layer {blk}, after {:.2} GB already pinned (low free memory?)", total as f64 / 1e6, self.pinned_bytes as f64 / 1e9)))?;
        let buf = host.as_mut_slice().map_err(cuda_err(format!("mapping the pinned buffer of layer {blk}")))?;
        let layer = self.streamed.len();
        for (name, rows, cols, offset, len) in parts {
            let (_, d) = file.tensor_data(&name)?;
            buf[offset..offset + len].copy_from_slice(d);
            self.tensors.insert(name, DevTensor { loc: Loc::Streamed { layer, offset, len }, rows, cols, ty: WType::Q8 });
        }
        self.pinned_bytes += total as u64;
        self.streamed.push(StreamedLayer { blk, host });
        Ok(())
    }

    /// Bytes the two staging buffers need: twice the largest streamed layer.
    pub fn staging_bytes(&self) -> u64 {
        2 * self.streamed.iter().map(|l| l.host.len() as u64).max().unwrap_or(0)
    }

    /// Allocates the two staging buffers and starts copying the first streamed layer.
    pub fn start_streaming(&mut self) -> Result<()> {
        if self.streamed.is_empty() {
            return Ok(());
        }
        let size = (self.staging_bytes() / 2) as usize;
        let mut bufs = Vec::with_capacity(2);
        for i in 0..2 {
            bufs.push(
                self.stream
                    .alloc_zeros::<u8>(size)
                    .map_err(cuda_err(format!("allocating staging buffer {i} ({:.0} MB) next to {:.2} GB of resident weights (out of VRAM? lower --vram-gb)", size as f64 / 1e6, self.bytes as f64 / 1e9)))?,
            );
        }
        let mut st = Staging { bufs, holds: [None, None], last_used: 1, copies: 0, bytes: 0 };
        self.copy_into(&mut st, 0, 0)?;
        *self.staging.lock().map_err(|_| anyhow!("staging lock poisoned"))? = Some(st);
        Ok(())
    }

    /// Starts an async copy of streamed layer `layer` into staging buffer `slot`.
    /// cudarc orders it after earlier kernels that read the buffer, and later
    /// kernels that read it wait for the copy, all on the GPU.
    fn copy_into(&self, st: &mut Staging, slot: usize, layer: usize) -> Result<()> {
        let l = &self.streamed[layer];
        ensure!(st.bufs[slot].len() >= l.host.len(), "staging buffer {slot} ({} bytes) is smaller than layer {} ({} bytes)", st.bufs[slot].len(), l.blk, l.host.len());
        self.copy_stream
            .memcpy_htod(&l.host, &mut st.bufs[slot])
            .map_err(cuda_err(format!("starting the copy of layer {} into staging buffer {slot}", l.blk)))?;
        st.holds[slot] = Some(layer);
        st.copies += 1;
        st.bytes += l.host.len() as u64;
        Ok(())
    }

    /// Makes sure `layer` is in a staging buffer, prefetches the next streamed
    /// layer into the other one, and returns the buffer holding `layer`.
    fn acquire(&self, st: &mut Staging, layer: usize) -> Result<usize> {
        let slot = match st.holds.iter().position(|h| *h == Some(layer)) {
            Some(s) => s,
            None => {
                let s = 1 - st.last_used;
                self.copy_into(st, s, layer)?;
                s
            }
        };
        if st.last_used != slot {
            st.last_used = slot;
            let next = (layer + 1) % self.streamed.len();
            if next != layer && st.holds[1 - slot] != Some(next) {
                self.copy_into(st, 1 - slot, next)?;
            }
        }
        Ok(slot)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, name: &str, ty: WType, w: &CudaView<u8>, rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>> {
        let xd = self.stream.clone_htod(x).map_err(cuda_err(format!("copying the input for {name} to the GPU")))?;
        let mut yd = self.scratch(rows, name)?;
        self.launch_any(name, ty, w, rows, cols, &xd.slice(..), &mut yd.slice_mut(..), 1)?;
        self.stream.clone_dtoh(&yd).map_err(cuda_err(format!("copying the result of {name} back from the GPU")))
    }

    /// An uninitialised f32 device buffer for a kernel output (skips the memset
    /// launch alloc_zeros adds; on the decode path every launch counts).
    fn scratch(&self, n: usize, what: &str) -> Result<CudaSlice<f32>> {
        // SAFETY: callers only pass the buffer as the output of kernels that
        // write every element (matmul_*, moe_gate_up/down, dn_conv, dn_step)
        // before anything reads it.
        unsafe { self.stream.alloc::<f32>(n) }.map_err(cuda_err(format!("allocating {n} floats for {what}")))
    }

    /// Launches `n` products of any supported weight type. Doesn't wait.
    #[allow(clippy::too_many_arguments)]
    fn launch_any(&self, name: &str, ty: WType, w: &CudaView<u8>, rows: usize, cols: usize, xd: &CudaView<f32>, yd: &mut CudaViewMut<f32>, n: usize) -> Result<()> {
        if ty == WType::Q8 {
            return self.launch_rows(name, w, rows, cols, xd, yd, n);
        }
        if ty == WType::F32 {
            let (r, c, t) = (rows as i32, cols as i32, n as i32);
            let cfg = LaunchConfig { grid_dim: ((rows as u32).div_ceil(WARPS_PER_BLOCK), 1, 1), block_dim: (32 * WARPS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
            let mut launch = self.stream.launch_builder(&self.matmul_f32);
            launch.arg(w).arg(xd).arg(yd).arg(&r).arg(&c).arg(&t);
            // SAFETY: `w` holds rows*cols f32 (4*rows*cols bytes, checked at upload),
            // `xd` n*cols floats and `yd` n*rows floats; cols is a multiple of 4.
            unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching the f32 product for {name}")))?;
            return Ok(());
        }
        ensure!((1..=K_BATCH).contains(&n), "{name}: batch of {n} is outside 1..={K_BATCH}");
        ensure!(ty != WType::Q40, "{name}: the GPU multiplies by Q4_0 weights in routed experts only");
        let func = if ty == WType::Q4K { &self.matmul_q4k } else { &self.matmul_q6k };
        let (r, c, t) = (rows as i32, cols as i32, n as i32);
        // Stage x in shared memory when it fits the default 48 KB.
        let x_bytes = (n * cols * 4) as u32;
        let use_smem = i32::from(x_bytes <= 48 * 1024);
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(WARPS_PER_BLOCK), 1, 1),
            block_dim: (32 * WARPS_PER_BLOCK, 1, 1),
            shared_mem_bytes: if use_smem == 1 { x_bytes } else { 0 },
        };
        let mut launch = self.stream.launch_builder(func);
        launch.arg(w).arg(xd).arg(yd).arg(&r).arg(&c).arg(&t).arg(&use_smem);
        // SAFETY: `w` holds rows * cols/256 blocks of this type (checked at upload or
        // by the expert cache), `xd` n * cols floats, `yd` n * rows floats, n <= KMAXT.
        unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching the {ty:?} product for {name} ({n} inputs)")))?;
        Ok(())
    }

    /// Runs `f` with a view of the tensor's weights in VRAM, bringing a streamed
    /// layer into a staging buffer first.
    fn with_weights<R>(&self, name: &str, f: impl FnOnce(&CudaView<u8>, usize, usize, WType) -> Result<R>) -> Result<R> {
        let t = self.tensors.get(name).with_context(|| format!("{name} is not on the GPU"))?;
        match &t.loc {
            Loc::Resident { data } => f(&data.slice(..), t.rows, t.cols, t.ty),
            Loc::Streamed { layer, offset, len } => {
                let mut guard = self.staging.lock().map_err(|_| anyhow!("staging lock poisoned"))?;
                let Some(st) = guard.as_mut() else {
                    bail!("{name} is a streamed tensor but start_streaming() was never called");
                };
                let slot = self.acquire(st, *layer)?;
                let view = st.bufs[slot].slice(*offset..*offset + *len);
                f(&view, t.rows, t.cols, t.ty)
            }
        }
    }

    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.with_weights(name, |w, rows, cols, ty| {
            ensure!(x.len() == cols, "{name} expects an input of {cols} values, got {}", x.len());
            self.run(name, ty, w, rows, cols, x)
        })
    }

    /// One product per input vector, up to 16 vectors per kernel launch.
    pub fn matmul(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        self.with_weights(name, |w, rows, cols, ty| {
            if let Some((i, x)) = xs.iter().enumerate().find(|(_, x)| x.len() != cols) {
                bail!("{name}: input {i} has {} values, expected {cols}", x.len());
            }
            let mut out = Vec::with_capacity(xs.len());
            for chunk in xs.chunks(ty.batch()) {
                let n = chunk.len();
                let flat: Vec<f32> = chunk.iter().flatten().copied().collect();
                let xd = self.stream.clone_htod(&flat).map_err(cuda_err(format!("copying {n} inputs for {name} to the GPU")))?;
                let mut yd = self.scratch(n * rows, name)?;
                self.launch_any(name, ty, w, rows, cols, &xd.slice(..), &mut yd.slice_mut(..), n)?;
                let y = self.stream.clone_dtoh(&yd).map_err(cuda_err(format!("copying the results of {name} back from the GPU")))?;
                out.extend(y.chunks_exact(rows).map(<[f32]>::to_vec));
            }
            Ok(out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Launches the product of `n` inputs (`xd`, n x cols) with `rows` weight rows
    /// (`w`) into `yd` (n x rows), picking the kernel by batch size. Doesn't wait.
    fn launch_rows(&self, name: &str, w: &CudaView<u8>, rows: usize, cols: usize, xd: &CudaView<f32>, yd: &mut CudaViewMut<f32>, n: usize) -> Result<()> {
        ensure!((1..=MAX_BATCH).contains(&n), "{name}: batch of {n} is outside 1..={MAX_BATCH}");
        let (r, c, t) = (rows as i32, cols as i32, n as i32);
        let (func, rows_per_warp) = match n {
            1 => (&self.matvec_q8, 1),
            2 => (&self.matmul2_q8, 1),
            _ if n <= SMALL_BATCH => (&self.matmul_small_q8, 1),
            _ => (&self.matmul_q8, MATMUL_ROWS),
        };
        let warps = (rows as u32).div_ceil(rows_per_warp);
        let cfg = LaunchConfig { grid_dim: (warps.div_ceil(WARPS_PER_BLOCK), 1, 1), block_dim: (32 * WARPS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let mut launch = self.stream.launch_builder(func);
        launch.arg(w).arg(xd).arg(yd).arg(&r).arg(&c);
        if n > 2 {
            launch.arg(&t);
        }
        // SAFETY: `w` holds rows * cols/32 * 34 bytes, `xd` n * cols floats and
        // `yd` n * rows floats (checked by callers), n <= MAX_BATCH.
        unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching the product for {name} ({n} inputs, {rows} rows)")))?;
        Ok(())
    }

    /// Pins the last `max_frac` of a CPU-layer matrix's rows so the GPU can
    /// share its work. Call `start_split` after the last one.
    pub fn add_split_tensor(&mut self, file: &GgufFile, name: &str, max_frac: f64) -> Result<()> {
        let (rows, cols, len) = Self::check_matrix(file, name)?;
        let row_bytes = len / rows;
        let gmax = ((rows as f64 * max_frac).ceil() as usize).min(rows);
        if gmax == 0 {
            return Ok(());
        }
        let (_, d) = file.tensor_data(name)?;
        let bytes = gmax * row_bytes;
        // SAFETY: fully written below before any read.
        let mut host = unsafe { self.ctx.alloc_pinned::<u8>(bytes) }
            .map_err(cuda_err(format!("pinning {:.0} MB of {name} for row sharing, after {:.2} GB already pinned", bytes as f64 / 1e6, self.split_pinned as f64 / 1e9)))?;
        host.as_mut_slice().map_err(cuda_err("mapping a pinned row buffer"))?.copy_from_slice(&d[(rows - gmax) * row_bytes..]);
        self.split_pinned += bytes as u64;
        self.splits.insert(name.to_string(), SplitTensor { host, gmax, rows, cols, row_bytes });
        Ok(())
    }

    pub fn add_split_prefix(&mut self, file: &GgufFile, prefix: &str, max_frac: f64) -> Result<usize> {
        let names = layer_matrices(file, prefix);
        for n in &names {
            self.add_split_tensor(file, n, max_frac)?;
        }
        Ok(names.len())
    }

    /// Allocates the staging buffer for row sharing.
    pub fn start_split(&mut self, max_frac: f64) -> Result<()> {
        let size = self.splits.values().map(|s| s.gmax * s.row_bytes).max().unwrap_or(0);
        if size == 0 {
            return Ok(());
        }
        let buf = self.stream.alloc_zeros::<u8>(size).map_err(cuda_err(format!("allocating the {:.0} MB row-sharing buffer", size as f64 / 1e6)))?;
        *self.split_stage.lock().map_err(|_| anyhow!("split lock poisoned"))? = Some(buf);
        self.split_max = max_frac;
        let mut f = self.split_frac.lock().map_err(|_| anyhow!("split lock poisoned"))?;
        for v in f.iter_mut() {
            *v = v.min(max_frac);
        }
        // Single-token products are limited by RAM speed, and the PCIe copy reads
        // the same RAM: measured 9.8 -> 8.3 tokens/s with sharing on. So one-token
        // products stay on the CPU; batches (draft verification, prompts) share.
        f[0] = 0.0;
        Ok(())
    }

    pub fn split_fracs(&self) -> Option<[f64; SPLIT_BUCKETS]> {
        if self.splits.is_empty() {
            return None;
        }
        self.split_frac.lock().ok().map(|f| *f)
    }

    /// Computes a CPU-layer product with the GPU taking the last `g` rows (copied
    /// from pinned RAM, computed on the GPU) while `cpu` computes the first
    /// `rows - g` rows at the same time. The share is retuned after each call.
    pub fn split_matmul(&self, name: &str, xs: &[Vec<f32>], cpu: &dyn Fn(usize) -> Result<Vec<Vec<f32>>>) -> Result<Vec<Vec<f32>>> {
        let t = self.splits.get(name).with_context(|| format!("{name} has no pinned rows"))?;
        let n = xs.len();
        if let Some((i, x)) = xs.iter().enumerate().find(|(_, x)| x.len() != t.cols) {
            bail!("{name}: input {i} has {} values, expected {}", x.len(), t.cols);
        }
        let b = split_bucket(n);
        let f = self.split_frac.lock().map_err(|_| anyhow!("split lock poisoned"))?[b];
        let g = ((f * t.rows as f64).round() as usize).min(t.gmax);
        if g == 0 {
            let r = cpu(t.rows);
            if b > 0 {
                if let Ok(mut fr) = self.split_frac.lock() {
                    fr[b] = (fr[b] + 0.01).min(self.split_max);
                }
            }
            return r;
        }

        let mut guard = self.split_stage.lock().map_err(|_| anyhow!("split lock poisoned"))?;
        let stage = guard.as_mut().context("row sharing was never started")?;
        let host = t.host.as_slice().map_err(cuda_err("reading a pinned row buffer"))?;
        let src = &host[(t.gmax - g) * t.row_bytes..t.gmax * t.row_bytes];
        self.copy_stream
            .memcpy_htod(src, &mut stage.slice_mut(0..g * t.row_bytes))
            .map_err(cuda_err(format!("copying {g} rows of {name} to the GPU")))?;
        // One launch per chunk of up to MAX_BATCH inputs; the rows are copied once.
        let mut parts = Vec::new();
        for chunk in xs.chunks(MAX_BATCH) {
            let k = chunk.len();
            let flat: Vec<f32> = chunk.iter().flatten().copied().collect();
            let xd = self.stream.clone_htod(&flat).map_err(cuda_err(format!("copying inputs of {name}")))?;
            let mut yd = self.stream.alloc_zeros::<f32>(k * g).map_err(cuda_err(format!("allocating outputs of {name}")))?;
            self.launch_rows(name, &stage.slice(0..g * t.row_bytes), g, t.cols, &xd.slice(..), &mut yd.slice_mut(..), k)?;
            parts.push(yd);
        }

        // The CPU works on its rows while the copy and the kernel run.
        let t_cpu = Instant::now();
        let mut out = cpu(t.rows - g).with_context(|| format!("CPU part of {name}"))?;
        let cpu_s = t_cpu.elapsed().as_secs_f64();
        let t_wait = Instant::now();
        let mut y = Vec::with_capacity(n * g);
        for yd in &parts {
            y.extend(self.stream.clone_dtoh(yd).map_err(cuda_err(format!("copying the GPU part of {name} back")))?);
        }
        let wait_s = t_wait.elapsed().as_secs_f64();

        // Waiting for the GPU means its share is too big; not waiting means it
        // could take more.
        if let Ok(mut fr) = self.split_frac.lock() {
            fr[b] = if wait_s > 0.1 * cpu_s + 0.0002 { (fr[b] * 0.93).max(0.0) } else { (fr[b] + 0.01).min(self.split_max) };
        }
        ensure!(out.len() == n, "{name}: CPU part returned {} outputs for {n} inputs", out.len());
        for (i, o) in out.iter_mut().enumerate() {
            ensure!(o.len() == t.rows - g, "{name}: CPU part has {} rows, expected {}", o.len(), t.rows - g);
            o.extend_from_slice(&y[i * g..(i + 1) * g]);
        }
        Ok(out)
    }

    /// Sets up the VRAM expert cache with `slots` experts per layer.
    /// With `tier_bytes` > 0, also pins a streaming tier of about that size and
    /// reserves `ring_slots` VRAM slots for experts streamed from it.
    pub fn enable_experts(&mut self, files: Vec<&'static GgufFile>, slots: usize, tier_bytes: u64, ring_slots: usize, policy: CachePolicy) -> Result<()> {
        ensure!(slots >= 1, "no VRAM left for the expert cache (raise --vram-gb or lower --ctx)");
        let n_layers = files.len();
        let mut src = Vec::with_capacity(n_layers);
        let mut info = Vec::with_capacity(n_layers);
        let mut n_expert = 0;
        let mut room = [0usize; 3];
        for (l, file) in files.iter().enumerate() {
            let mut per_layer = [(&[][..], 0usize); 3];
            let mut layer_info = [(0usize, 0usize, WType::Q8, 0usize, 0usize); 3];
            for (k, part) in ["gate", "up", "down"].iter().enumerate() {
                let name = format!("blk.{l}.ffn_{part}_exps.weight");
                let (t, d) = file.tensor_data(&name)?;
                ensure!(t.dims.len() == 3, "{name} is not a stacked expert tensor");
                let (cols, rows, n) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
                let ty = WType::of(t.ty).with_context(|| format!("{name}: unsupported type {:?}", t.ty))?;
                if l == 0 && k == 0 {
                    n_expert = n;
                }
                ensure!(n == n_expert, "{name} has {n} experts, layer 0 has {n_expert}");
                let per = d.len() / n;
                room[k] = room[k].max(per);
                layer_info[k] = (0, per, ty, rows, cols);
                per_layer[k] = (d, file.tensor_offset(&name)?);
            }
            src.push(per_layer);
            info.push(layer_info);
        }
        let offs = [0, room[0], room[0] + room[1]];
        let parts: Vec<_> = info.into_iter().map(|li| [0, 1, 2].map(|k| (offs[k], li[k].1, li[k].2, li[k].3, li[k].4))).collect();
        let slot_bytes = room.iter().sum::<usize>();
        let slots = slots.min(n_expert);
        let total = slot_bytes * slots * n_layers;
        let arena = self.stream.alloc_zeros::<u8>(total).map_err(cuda_err(format!(
            "reserving the expert cache: {slots} experts x {n_layers} layers = {:.2} GB next to {:.2} GB of weights",
            total as f64 / 1e9,
            self.bytes as f64 / 1e9
        )))?;
        self.bytes += total as u64;
        let staging = (0..STAGING_BUFFERS)
            .map(|i| {
                // SAFETY: each buffer is written in full by load_expert before it is copied from.
                unsafe { self.ctx.alloc_pinned::<u8>(slot_bytes) }.map_err(cuda_err(format!("pinning expert staging buffer {i} ({slot_bytes} bytes)")))
            })
            .collect::<Result<Vec<_>>>()?;
        let tier = if tier_bytes > 0 {
            let per_layer = (tier_bytes / (slot_bytes as u64 * n_layers as u64)) as usize;
            ensure!(per_layer >= 1 && ring_slots >= 1, "--stream-gb {:.1} is too small for one expert per layer ({:.1} MB each)", tier_bytes as f64 / 1e9, slot_bytes as f64 / 1e6);
            let per_layer = per_layer.min(n_expert);
            let bytes = per_layer * n_layers * slot_bytes;
            // SAFETY: tier slots are written in full (fill_image) before any copy reads them.
            let host = unsafe { self.ctx.alloc_pinned::<u8>(bytes) }.map_err(cuda_err(format!("pinning {:.2} GB of RAM for the expert streaming tier", bytes as f64 / 1e9)))?;
            let ring = self.stream.alloc_zeros::<u8>(ring_slots * slot_bytes).map_err(cuda_err(format!("reserving {ring_slots} VRAM slots for streamed experts")))?;
            self.bytes += (ring_slots * slot_bytes) as u64;
            self.pinned_bytes += bytes as u64;
            Some(Tier { host, per_layer, map: vec![vec![-1; n_expert]; n_layers], owner: vec![vec![-1; per_layer]; n_layers], ring, ring_slots, last_dma: None, fills: 0 })
        } else {
            None
        };
        let arena_at = arena.device_ptr(&self.stream).0;
        *self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))? = Some(ExpertCache {
            policy: cache_policy(policy),
            tier,
            split: None,
            streamed: 0,
            arena_at,
            loaded: vec![],
            read: vec![],
            arena,
            slots,
            slot_bytes,
            parts,
            map: vec![vec![-1; n_expert]; n_layers],
            owner: vec![vec![-1; slots]; n_layers],
            counts: vec![vec![0.0; n_expert]; n_layers],
            calls: vec![0; n_layers],
            src,
            files,
            hits: 0,
            misses: 0,
            fills: 0,
            swaps: 0,
            upkeep_ns: 0,
            staging,
            next_stage: 0,
            copy_ns: 0,
            pending: None,
        });
        Ok(())
    }

    /// Takes a slot from the expert cache for other use: from the layer that has
    /// lent the fewest, a free slot or the one of its least used expert. Returns
    /// (layer, slot) and the slot's address, zeroed.
    fn borrow_slot(&self) -> Result<((usize, usize), u64)> {
        let mut guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        let lent = |l: &usize| ec.owner[*l].iter().filter(|&&o| o == LENT).count();
        let layer = (0..ec.owner.len()).min_by_key(lent).context("the expert cache has no layers")?;
        let use_of = |s: usize| match ec.owner[layer][s] {
            FREE => -1.0,
            e => ec.counts[layer][e as usize],
        };
        let slot = (0..ec.slots).filter(|&s| ec.owner[layer][s] != LENT).min_by(|&a, &b| use_of(a).total_cmp(&use_of(b))).context("every expert slot is lent already")?;
        let old = std::mem::replace(&mut ec.owner[layer][slot], LENT);
        if old >= 0 {
            ec.map[layer][old as usize] = -1;
        }
        // Clearing it on this stream waits for a copy that may still be landing there.
        let at = (layer * ec.slots + slot) * ec.slot_bytes;
        self.stream.memset_zeros(&mut ec.arena.slice_mut(at..at + ec.slot_bytes)).map_err(cuda_err("clearing a lent expert slot"))?;
        let base = ec.arena.device_ptr(&self.stream).0;
        Ok(((layer, slot), base + at as u64))
    }

    /// Gives a lent slot back to the experts.
    fn return_slot(&self, (layer, slot): (usize, usize)) -> Result<()> {
        let mut guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        ensure!(ec.owner[layer][slot] == LENT, "expert slot {slot} of layer {layer} was not lent");
        ec.owner[layer][slot] = FREE;
        Ok(())
    }

    /// Copies expert `e` of `layer` into `slot` and drops its file pages from RAM.
    /// The host side is a parallel memcpy into a pinned buffer; the PCIe copy
    /// runs on the copy stream. cudarc's event tracking orders it after the
    /// kernels that read the arena and before the next ones that do.
    fn load_expert(&self, ec: &mut ExpertCache, layer: usize, e: usize, slot: usize) -> Result<()> {
        let base = (layer * ec.slots + slot) * ec.slot_bytes;
        let sb = ec.slot_bytes;
        if let Some(read) = ec.read.get(layer).and_then(Option::as_ref) {
            self.copy_stream.wait(read).map_err(cuda_err("waiting for the layer's expert kernels"))?;
        }
        // Already in the pinned streaming tier: one DMA, no memcpy.
        if let Some(t) = ec.tier.as_mut().filter(|t| t.map[layer][e] >= 0) {
            let ts = layer * t.per_layer + t.map[layer][e] as usize;
            let host = t.host.as_slice().map_err(cuda_err("reading the streaming tier"))?;
            self.copy_stream
                .memcpy_htod(&host[ts * sb..(ts + 1) * sb], &mut ec.arena.slice_mut(base..base + sb))
                .map_err(cuda_err(format!("copying expert {e} of layer {layer} from the streaming tier into the VRAM cache")))?;
            t.last_dma = Some(self.copy_stream.record_event(None).map_err(cuda_err("recording the tier copy"))?);
        } else if let Some(s) = ec.split.as_ref().filter(|s| s.has(layer, e)) {
            s.copy_to(layer, e, &ec.parts[layer], &mut ec.arena.slice_mut(base..base + sb), &self.copy_stream)?;
        } else {
            let i = Self::stage_expert(ec, layer, e)?;
            self.copy_stream
                .memcpy_htod(&ec.staging[i], &mut ec.arena.slice_mut(base..base + sb))
                .map_err(cuda_err(format!("copying expert {e} of layer {layer} into the VRAM cache")))?;
            for k in 0..3 {
                let (_, per, ..) = ec.parts[layer][k];
                let (_, file_off) = ec.src[layer][k];
                ec.files[layer].release(file_off + e * per, per);
            }
        }
        let old = ec.owner[layer][slot];
        if old >= 0 {
            ec.map[layer][old as usize] = -1;
        }
        ec.owner[layer][slot] = e as i32;
        ec.map[layer][e] = slot as i32;
        if ec.loaded.len() <= layer {
            ec.loaded.resize_with(layer + 1, || None);
        }
        ec.loaded[layer] = Some(self.copy_stream.record_event(None).map_err(cuda_err("recording an expert's copy"))?);
        Ok(())
    }

    /// Copies an expert from the file into the next pinned buffer, once that
    /// buffer's last copy is done. Returns which one.
    fn stage_expert(ec: &mut ExpertCache, layer: usize, e: usize) -> Result<usize> {
        let n_stage = ec.staging.len();
        ensure!(n_stage > 0, "no expert staging buffers");
        let i = ec.next_stage;
        ec.next_stage = (i + 1) % n_stage;
        let host = ec.staging[i].as_mut_slice().map_err(cuda_err(format!("waiting for staging buffer {i} before loading expert {e} of layer {layer}")))?;
        ensure!(host.len() == ec.slot_bytes, "staging buffer {i} has {} bytes, a slot has {}", host.len(), ec.slot_bytes);
        let t_copy = Instant::now();
        fill_image(&ec.parts[layer], &ec.src[layer], layer, e, host)?;
        ec.copy_ns += t_copy.elapsed().as_nanos() as u64;
        Ok(i)
    }

    /// Copies an expert to VRAM outside the cache. Its file pages stay in RAM.
    fn stream_expert(&self, ec: &mut ExpertCache, layer: usize, e: usize, to: &mut CudaViewMut<u8>) -> Result<()> {
        if let Some(s) = ec.split.as_ref().filter(|s| s.has(layer, e)) {
            return s.copy_to(layer, e, &ec.parts[layer], to, &self.copy_stream);
        }
        let i = Self::stage_expert(ec, layer, e)?;
        self.copy_stream.memcpy_htod(&ec.staging[i], to).map_err(cuda_err(format!("copying expert {e} of layer {layer} to VRAM")))
    }

    /// Runs one MoE layer: cached experts and the shared expert on the GPU, the
    /// rest through `cpu` at the same time, then sums. Afterwards updates the cache.
    pub fn moe_gpu(&self, layer: usize, xs: &[Vec<f32>], routes: &[crate::model::Routes], shared_scale: &[f32], cpu: &crate::model::CpuExperts) -> Result<Vec<Vec<f32>>> {
        let hidden = xs.first().map(Vec::len).unwrap_or(0);
        let MoeDone { mut out, yd, job_tokens, .. } = self.moe_core(layer, xs, None, routes, shared_scale, cpu)?;
        self.flush_upkeep()?;
        let y = self.stream.clone_dtoh(&yd).map_err(cuda_err(format!("copying layer {layer} MoE outputs back")))?;
        for (j, &t) in job_tokens.iter().enumerate() {
            for (o, v) in out[t].iter_mut().zip(&y[j * hidden..(j + 1) * hidden]) {
                *o += v;
            }
        }
        Ok(out)
    }

    /// Queues one MoE layer's GPU jobs (inputs from `xd` when given, else
    /// uploaded from `xs`), runs the CPU experts meanwhile, then the cache upkeep.
    fn moe_core(&self, layer: usize, xs: &[Vec<f32>], xd: Option<&CudaSlice<f32>>, routes: &[crate::model::Routes], shared_scale: &[f32], cpu: &crate::model::CpuExperts) -> Result<MoeDone> {
        let t_n = xs.len();
        ensure!(routes.len() == t_n && shared_scale.len() == t_n, "layer {layer}: {} inputs, {} routes, {} shared scales", t_n, routes.len(), shared_scale.len());
        let hidden = xs.first().map(Vec::len).unwrap_or(0);
        let mut guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        ensure!(layer < ec.map.len(), "layer {layer} has no expert cache");

        route_trace(layer, routes).with_context(|| format!("layer {layer}: writing the route trace"))?;
        let used: Vec<usize> = routes.iter().flatten().map(|&(e, _)| e as usize).collect();
        ensure!(used.iter().all(|&e| e < ec.map[layer].len()), "layer {layer}: an expert is out of range");
        ec.count_uses(layer, t_n, &used);
        // Split the routes into cached (GPU) and missing (CPU).
        let mut jobs: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
        let mut cpu_routes = vec![Vec::new(); t_n];
        let mut missed = Vec::new();
        for (t, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                let e = e as usize;
                match ec.map[layer][e] {
                    s if s >= 0 => {
                        jobs.entry(s as usize).or_default().push((t, w));
                        ec.hits += 1;
                    }
                    _ => {
                        cpu_routes[t].push((e as u32, w));
                        missed.push(e);
                        ec.misses += 1;
                    }
                }
            }
        }

        // Missed experts the streaming tier holds: copy them into the VRAM ring
        // and run them on the GPU, while the CPU runs the rest.
        let mut streamed: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        if let Some(tier) = ec.tier.as_mut() {
            let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
            for (t, r) in cpu_routes.iter().enumerate() {
                for &(e, w) in r {
                    by_e.entry(e as usize).or_default().push((t, w));
                }
            }
            let mut cands: Vec<usize> = by_e.keys().copied().filter(|&e| tier.map[layer][e] >= 0).collect();
            // Experts the CPU finishes per round: pool threads / row chunks per matrix.
            let per_round = rayon::current_num_threads() / crate::model::expert_split().max(1);
            let want = stream_count(by_e.len(), cands.len().min(tier.ring_slots), per_round);
            // Stream the busiest experts: on prompt batches one copy then serves
            // many tokens on the GPU.
            cands.sort_by_key(|e| std::cmp::Reverse(by_e[e].len()));
            cands.truncate(want);
            if !cands.is_empty() {
                let sb = ec.slot_bytes;
                let host = tier.host.as_slice().map_err(cuda_err("reading the streaming tier"))?;
                for (i, &e) in cands.iter().enumerate() {
                    let ts = layer * tier.per_layer + tier.map[layer][e] as usize;
                    self.copy_stream
                        .memcpy_htod(&host[ts * sb..(ts + 1) * sb], &mut tier.ring.slice_mut(i * sb..(i + 1) * sb))
                        .map_err(cuda_err(format!("streaming expert {e} of layer {layer} to the GPU")))?;
                    streamed.push((i, by_e.remove(&e).unwrap_or_default()));
                }
                tier.last_dma = Some(self.copy_stream.record_event(None).map_err(cuda_err("recording the streaming copies"))?);
                for r in cpu_routes.iter_mut() {
                    r.retain(|&(e, _)| !cands.contains(&(e as usize)));
                }
                ec.streamed += cands.len() as u64;
            }
        }

        // Fused GPU path: one job per (token, shared or cached expert); two kernel
        // launches and one download for the whole layer.
        let p = format!("blk.{layer}.");
        let sh = [format!("{p}ffn_gate_shexp.weight"), format!("{p}ffn_up_shexp.weight"), format!("{p}ffn_down_shexp.weight")];
        let resident = |name: &str| -> Result<(&CudaSlice<u8>, &DevTensor)> {
            let t = self.tensors.get(name).with_context(|| format!("{name} is not on the GPU"))?;
            match &t.loc {
                Loc::Resident { data } => Ok((data, t)),
                Loc::Streamed { .. } => bail!("{name} is streamed; the MoE path needs it resident"),
            }
        };
        let code = |ty: WType| job_type(ty).with_context(|| format!("layer {layer}"));
        let (gw, gt) = resident(&sh[0])?;
        let (uw, ut) = resident(&sh[1])?;
        let (dw, dt) = resident(&sh[2])?;
        let ffn = gt.rows;
        ensure!(ut.rows == ffn && dt.cols == ffn && dt.rows == hidden && gt.cols == hidden, "layer {layer}: shared expert shapes don't match");
        let (lg, lu, ld) = (ec.parts[layer][0], ec.parts[layer][1], ec.parts[layer][2]);
        ensure!(lg.3 == ffn && lu.3 == ffn && ld.4 == ffn && ld.3 == hidden, "layer {layer}: routed experts have a different width from the shared expert");

        // Device addresses: shared tensors and the arena base.
        let (g_ptr, _g) = gw.device_ptr(&self.stream);
        let (u_ptr, _u) = uw.device_ptr(&self.stream);
        let (d_ptr, _d) = dw.device_ptr(&self.stream);
        let (arena_ptr, _a) = ec.arena.device_ptr(&self.stream);
        let mut job_bytes: Vec<u8> = Vec::new();
        let mut job_meta: Vec<(usize, f32, bool)> = Vec::new(); // (token, weight, is_shared)
        let mut push = |gate: u64, up: u64, down: u64, t: usize, w: f32, tys: [i32; 3]| {
            job_bytes.extend(gate.to_le_bytes());
            job_bytes.extend(up.to_le_bytes());
            job_bytes.extend(down.to_le_bytes());
            job_bytes.extend((t as i32).to_le_bytes());
            job_bytes.extend(w.to_le_bytes());
            for ty in tys {
                job_bytes.extend(ty.to_le_bytes());
            }
            job_bytes.extend(0i32.to_le_bytes());
        };
        let sh_tys = [code(gt.ty)?, code(ut.ty)?, code(dt.ty)?];
        for (t, &s) in shared_scale.iter().enumerate() {
            push(g_ptr, u_ptr, d_ptr, t, s, sh_tys);
            job_meta.push((t, s, true));
        }
        let ex_tys = [code(lg.2)?, code(lu.2)?, code(ld.2)?];
        for (slot, users) in &jobs {
            let base = arena_ptr + ((layer * ec.slots + slot) * ec.slot_bytes) as u64;
            for &(t, w) in users {
                push(base + lg.0 as u64, base + lu.0 as u64, base + ld.0 as u64, t, w, ex_tys);
                job_meta.push((t, w, false));
            }
        }
        // Streamed experts come last, in a launch of their own, so that the rest
        // needn't wait for their copies.
        let resident_jobs = job_meta.len();
        let ring = ec.tier.as_ref().map(|t| &t.ring).filter(|_| !streamed.is_empty());
        if let Some(ring_ptr) = ring.map(|r| r.device_ptr(&self.copy_stream).0) {
            for (i, users) in &streamed {
                let base = ring_ptr + (i * ec.slot_bytes) as u64;
                for &(t, w) in users {
                    push(base + lg.0 as u64, base + lu.0 as u64, base + ld.0 as u64, t, w, ex_tys);
                    job_meta.push((t, w, false));
                }
            }
        }
        let n_jobs = job_meta.len();
        ensure!(job_bytes.len() == n_jobs * 48, "layer {layer}: job table has the wrong size");
        let uploaded;
        let xd = match xd {
            Some(d) => {
                ensure!(d.len() >= t_n * hidden, "layer {layer}: resident MoE input holds {} values, need {}", d.len(), t_n * hidden);
                d
            }
            None => {
                let flat: Vec<f32> = xs.iter().flatten().copied().collect();
                uploaded = self.stream.clone_htod(&flat).map_err(cuda_err(format!("copying layer {layer} MoE inputs")))?;
                &uploaded
            }
        };
        let jd = self.stream.clone_htod(&job_bytes).map_err(cuda_err(format!("copying layer {layer} MoE job table")))?;
        let mut hd = self.scratch(n_jobs * ffn, "MoE gate/up")?;
        let mut yd = self.scratch(n_jobs * hidden, "MoE outputs")?;
        let (ffn_i, hid_i) = (ffn as i32, hidden as i32);
        let block = (32 * WARPS_PER_BLOCK, 1, 1);
        let mut ring_guard = None;
        for (from, to) in [(0, resident_jobs), (resident_jobs, n_jobs)] {
            if from == to {
                continue;
            }
            if from > 0 {
                // Asking for the ring on this stream makes it wait for the copies.
                ring_guard = ring.map(|r| r.device_ptr(&self.stream));
            }
            let jobs = jd.slice(from * 48..to * 48);
            let mut h = hd.slice_mut(from * ffn..to * ffn);
            let cfg1 = LaunchConfig { grid_dim: ((ffn as u32).div_ceil(WARPS_PER_BLOCK), (to - from) as u32, 1), block_dim: block, shared_mem_bytes: 0 };
            let mut l1 = self.stream.launch_builder(&self.moe_gate_up);
            l1.arg(&jobs).arg(xd).arg(&mut h).arg(&ffn_i).arg(&hid_i);
            // SAFETY: every job's pointers address whole expert matrices of the given
            // types and shapes (checked above against the shared expert and the cache
            // layout), t < number of inputs, and h and y hold a row per job.
            unsafe { l1.launch(cfg1) }.map_err(cuda_err(format!("launching layer {layer} moe_gate_up")))?;
            let h = hd.slice(from * ffn..to * ffn);
            let mut y = yd.slice_mut(from * hidden..to * hidden);
            let cfg2 = LaunchConfig { grid_dim: ((hidden as u32).div_ceil(WARPS_PER_BLOCK), (to - from) as u32, 1), block_dim: block, shared_mem_bytes: 0 };
            let mut l2 = self.stream.launch_builder(&self.moe_down);
            l2.arg(&jobs).arg(&h).arg(&mut y).arg(&ffn_i).arg(&hid_i);
            // SAFETY: as above.
            unsafe { l2.launch(cfg2) }.map_err(cuda_err(format!("launching layer {layer} moe_down")))?;
        }
        drop((_g, _u, _d, _a, ring_guard));

        // CPU experts run while the GPU works. The cache upkeep comes after: run
        // at the same time it competes with the expert threads for the 4 allowed
        // CPUs (measured 29.3 -> 24.9 tokens/s).
        let out = if cpu_routes.iter().any(|r| !r.is_empty()) { cpu(&cpu_routes).with_context(|| format!("layer {layer} CPU experts"))? } else { vec![vec![0.0; hidden]; t_n] };
        let mut cpu_only: Vec<usize> = cpu_routes.iter().flatten().map(|&(e, _)| e as usize).collect();
        cpu_only.sort_unstable();
        cpu_only.dedup();
        self.run_pending(ec)?;
        ec.pending = Some((layer, missed, used, cpu_only));
        ensure!(out.len() == t_n && out.iter().all(|o| o.len() == hidden), "layer {layer}: CPU experts returned the wrong shape");
        Ok(MoeDone { out, yd, jd, job_tokens: job_meta.iter().map(|&(t, _, _)| t).collect() })
    }

    /// Runs the deferred cache upkeep, if any.
    fn flush_upkeep(&self) -> Result<()> {
        let mut guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        match guard.as_mut() {
            Some(ec) => self.run_pending(ec),
            None => Ok(()),
        }
    }

    fn run_pending(&self, ec: &mut ExpertCache) -> Result<()> {
        let Some((layer, missed, used, cpu_only)) = ec.pending.take() else { return Ok(()) };
        let t_up = Instant::now();
        self.pin_experts(ec, layer, &missed).with_context(|| format!("pinning experts of layer {layer}"))?;
        self.upkeep(ec, layer, missed, &used).with_context(|| format!("layer {layer} expert cache upkeep"))?;
        self.tier_fill(ec, layer, cpu_only, &used).with_context(|| format!("layer {layer} streaming tier fill"))?;
        ec.upkeep_ns += t_up.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Lets up to `bytes` of missed experts be pinned in RAM, so that the GPU can
    /// take some of the CPU's work (see `split`).
    pub fn enable_split(&mut self, bytes: u64) -> Result<()> {
        let mut guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        let (layers, sb) = (ec.map.len(), ec.slot_bytes);
        let n_expert = ec.map.first().map_or(0, Vec::len);
        let per_layer = (bytes / (sb * layers) as u64) as usize;
        ensure!(per_layer >= 1, "{:.1} GB is too little to pin one expert per layer ({:.1} MB each)", bytes as f64 / 1e9, sb as f64 / 1e6);
        let mut ring = self.stream.alloc_zeros::<u8>(split::MOST * sb).map_err(cuda_err("reserving room for shared experts"))?;
        self.bytes += (split::MOST * sb) as u64;
        // What a copy costs on this link; the first one wakes the link up.
        let from = ec.staging.first().context("no expert staging buffers")?;
        let mut copy_ms = 0.0;
        for n in [split::MOST, split::MOST] {
            self.stream.synchronize().map_err(cuda_err("waiting before timing copies"))?;
            let t = Instant::now();
            for i in 0..n {
                self.copy_stream.memcpy_htod(from, &mut ring.slice_mut(i * sb..(i + 1) * sb)).map_err(cuda_err("timing a copy"))?;
            }
            self.copy_stream.synchronize().map_err(cuda_err("timing copies"))?;
            copy_ms = t.elapsed().as_secs_f32() * 1e3 / n as f32;
        }
        ec.split = Some(split::Split::new(self.ctx.clone(), layers, n_expert, per_layer, ring, copy_ms));
        Ok(())
    }

    /// Counts the experts that missed VRAM, and pins one that did often enough.
    fn pin_experts(&self, ec: &mut ExpertCache, layer: usize, missed: &[usize]) -> Result<()> {
        let Some(split) = ec.split.as_mut() else { return Ok(()) };
        if let Some(e) = split.update(layer, missed, &self.copy_stream)? {
            split.pin(layer, e, expert_images(&ec.src[layer], &ec.parts[layer], e))?;
        }
        Ok(())
    }

    /// Copies up to TIER_FILL_PER_CALL of the experts the CPU just computed into
    /// the streaming tier, most used first: into a free slot, or over the
    /// layer's least-used tier entry when the new one is used more.
    fn tier_fill(&self, ec: &mut ExpertCache, layer: usize, mut cands: Vec<usize>, used: &[usize]) -> Result<()> {
        let Some(tier) = ec.tier.as_mut() else { return Ok(()) };
        let counts = &ec.counts[layer];
        cands.retain(|&e| tier.map[layer][e] < 0 && ec.map[layer][e] < 0);
        cands.sort_by(|&a, &b| counts[b].total_cmp(&counts[a]));
        let sb = ec.slot_bytes;
        for &e in cands.iter().take(TIER_FILL_PER_CALL) {
            let slot = match tier.owner[layer].iter().position(|&o| o < 0) {
                Some(f) => f,
                None => {
                    let owner = &tier.owner[layer];
                    let victim = (0..tier.per_layer).filter(|&s| !used.contains(&(owner[s] as usize))).min_by(|&a, &b| counts[owner[a] as usize].total_cmp(&counts[owner[b] as usize]));
                    match victim {
                        Some(v) if counts[e] > counts[owner[v] as usize] + TIER_MARGIN => v,
                        _ => break,
                    }
                }
            };
            // Don't overwrite bytes a copy may still be reading.
            if let Some(ev) = tier.last_dma.take() {
                ev.synchronize().map_err(cuda_err("waiting for streaming copies before refilling the tier"))?;
            }
            let ts = layer * tier.per_layer + slot;
            let host = tier.host.as_mut_slice().map_err(cuda_err("writing the streaming tier"))?;
            let t_copy = Instant::now();
            fill_image(&ec.parts[layer], &ec.src[layer], layer, e, &mut host[ts * sb..(ts + 1) * sb])?;
            ec.copy_ns += t_copy.elapsed().as_nanos() as u64;
            for k in 0..3 {
                let (_, per, ..) = ec.parts[layer][k];
                let (_, file_off) = ec.src[layer][k];
                ec.files[layer].release(file_off + e * per, per);
            }
            let old = tier.owner[layer][slot];
            if old >= 0 {
                tier.map[layer][old as usize] = -1;
            }
            tier.owner[layer][slot] = e as i32;
            tier.map[layer][e] = slot as i32;
            tier.fills += 1;
        }
        Ok(())
    }

    /// Brings missed experts into the cache per `CachePolicy`. Experts used in
    /// this call are never evicted.
    fn upkeep(&self, ec: &mut ExpertCache, layer: usize, mut missed: Vec<usize>, used: &[usize]) -> Result<()> {
        ec.calls[layer] += 1;
        missed.sort_unstable();
        missed.dedup();
        missed.sort_by(|&a, &b| ec.counts[layer][b].total_cmp(&ec.counts[layer][a]));
        match ec.policy {
            CachePolicy::Rounds { every, count } => {
                for &e in missed.iter().take(FILL_PER_CALL) {
                    let Some(free) = ec.owner[layer].iter().position(|&o| o == FREE) else { break };
                    self.load_expert(ec, layer, e, free)?;
                    ec.fills += 1;
                }
                if ec.calls[layer].is_multiple_of(every.max(1)) {
                    for _ in 0..count {
                        let counts = &ec.counts[layer];
                        let best = (0..counts.len()).filter(|&e| ec.map[layer][e] < 0).max_by(|&a, &b| counts[a].total_cmp(&counts[b]));
                        let worst = (0..ec.slots).filter(|&s| ec.owner[layer][s] >= 0).min_by(|&a, &b| counts[ec.owner[layer][a] as usize].total_cmp(&counts[ec.owner[layer][b] as usize]));
                        match (best, worst) {
                            (Some(b), Some(s)) if counts[b] > counts[ec.owner[layer][s] as usize] + 2.0 => {
                                self.load_expert(ec, layer, b, s)?;
                                ec.swaps += 1;
                            }
                            _ => break,
                        }
                    }
                    for c in ec.counts[layer].iter_mut() {
                        *c *= 0.5;
                    }
                }
            }
            CachePolicy::Lfu { margin, loads, .. } => {
                for &e in missed.iter().take(loads) {
                    if let Some(free) = ec.owner[layer].iter().position(|&o| o == FREE) {
                        self.load_expert(ec, layer, e, free)?;
                        ec.fills += 1;
                        continue;
                    }
                    let counts = &ec.counts[layer];
                    let owner = &ec.owner[layer];
                    let victim = (0..ec.slots).filter(|&s| owner[s] >= 0 && !used.contains(&(owner[s] as usize))).min_by(|&a, &b| counts[owner[a] as usize].total_cmp(&counts[owner[b] as usize]));
                    match victim {
                        Some(v) if counts[e] > counts[owner[v] as usize] + margin => {
                            self.load_expert(ec, layer, e, v)?;
                            ec.swaps += 1;
                        }
                        _ => break,
                    }
                }
            }
        }
        Ok(())
    }

    /// Writes which experts the VRAM cache holds per layer, most used first,
    /// with their use counts, so the next start can load them right away.
    /// `fingerprint` identifies the model file. Returns the number saved.
    pub fn save_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<usize> {
        use std::fmt::Write as _;
        let guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_ref().context("the expert cache was never enabled")?;
        let n_expert = ec.map.first().map(Vec::len).unwrap_or(0);
        let mut out = format!("{HOT_MAGIC}\nfingerprint {fingerprint} layers {} experts {n_expert}\n", ec.map.len());
        let mut saved = 0;
        for (l, owners) in ec.owner.iter().enumerate() {
            let mut held: Vec<usize> = owners.iter().filter(|&&e| e >= 0).map(|&e| e as usize).collect();
            held.sort_by(|&a, &b| ec.counts[l][b].total_cmp(&ec.counts[l][a]));
            out.push_str(&l.to_string());
            for e in held {
                let _ = write!(out, " {e}:{:.3}", ec.counts[l][e]);
                saved += 1;
            }
            out.push('\n');
        }
        // Streaming tier entries: "T layer e:count ...".
        if let Some(t) = &ec.tier {
            for (l, owners) in t.owner.iter().enumerate() {
                let mut held: Vec<usize> = owners.iter().filter(|&&e| e >= 0).map(|&e| e as usize).collect();
                held.sort_by(|&a, &b| ec.counts[l][b].total_cmp(&ec.counts[l][a]));
                let _ = write!(out, "T {l}");
                for e in held {
                    let _ = write!(out, " {e}:{:.3}", ec.counts[l][e]);
                    saved += 1;
                }
                out.push('\n');
            }
        }
        for l in 0..ec.split.as_ref().map_or(0, |_| ec.map.len()) {
            let held = ec.split.as_ref().map_or(vec![], |s| s.list(l));
            let _ = write!(out, "T {l}");
            for (e, c) in &held {
                let _ = write!(out, " {e}:{c:.3}");
            }
            saved += held.len();
            out.push('\n');
        }
        // Write a temporary file first so a crash never leaves half a list.
        let tmp = path.with_extension("hot.tmp");
        std::fs::write(&tmp, out).with_context(|| format!("writing the hot-expert list to {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("moving {} to {}", tmp.display(), path.display()))?;
        Ok(saved)
    }

    /// Loads the experts listed by `save_hot` into free cache slots (at most
    /// the cache's slots per layer) and restores their use counts. Returns the
    /// number loaded. A list for another model file or shape is an error.
    pub fn load_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<usize> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut lines = text.lines();
        ensure!(lines.next() == Some(HOT_MAGIC), "{} is not a hot-expert list (first line should be {HOT_MAGIC:?})", path.display());
        let head: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
        let field = |key: &str| -> Option<u64> { head.iter().position(|w| *w == key).and_then(|i| head.get(i + 1)).and_then(|v| v.parse().ok()) };
        let (fp, n_exp) = (field("fingerprint"), field("experts"));
        ensure!(fp == Some(fingerprint), "{} was saved for another model file (fingerprint {fp:?}, this one is {fingerprint})", path.display());
        let mut guard = self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?;
        let ec = guard.as_mut().context("the expert cache was never enabled")?;
        let n_expert = ec.map.first().map(Vec::len).unwrap_or(0);
        ensure!(n_exp == Some(n_expert as u64), "{} lists {n_exp:?} experts per layer, the model has {n_expert}", path.display());
        let mut loaded = 0;
        let mut tier_lines = Vec::new();
        for (i, line) in lines.enumerate() {
            let mut words = line.split_whitespace();
            let Some(l) = words.next() else { continue };
            if l == "T" {
                tier_lines.push((i, line));
                continue;
            }
            let l: usize = l.parse().with_context(|| format!("{} line {}: bad layer {l:?}", path.display(), i + 3))?;
            // Lists saved with --mtp have the MTP layer; skip it without.
            if l >= ec.map.len() {
                continue;
            }
            for w in words {
                let (e, c) = w.split_once(':').with_context(|| format!("{} line {}: {w:?} is not expert:count", path.display(), i + 3))?;
                let e: usize = e.parse().with_context(|| format!("{} line {}: bad expert {e:?}", path.display(), i + 3))?;
                let c: f32 = c.parse().with_context(|| format!("{} line {}: bad count {c:?}", path.display(), i + 3))?;
                ensure!(e < n_expert && c.is_finite(), "{} line {}: expert {e} or count {c} out of range", path.display(), i + 3);
                if ec.map[l][e] >= 0 {
                    continue;
                }
                let Some(free) = ec.owner[l].iter().position(|&o| o == FREE) else { break };
                self.load_expert(ec, l, e, free).with_context(|| format!("preloading expert {e} of layer {l}"))?;
                ec.counts[l][e] = c;
                loaded += 1;
            }
        }
        // Streaming tier: fill free tier slots with the listed experts.
        if ec.tier.is_some() || ec.split.is_some() {
            for (i, line) in tier_lines {
                let mut words = line.split_whitespace().skip(1);
                let l: usize = words.next().unwrap_or("").parse().with_context(|| format!("{} line {}: bad tier layer", path.display(), i + 3))?;
                if l >= ec.map.len() {
                    continue;
                }
                let mut es = Vec::new();
                for w in words {
                    let (e, c) = w.split_once(':').with_context(|| format!("{} line {}: {w:?} is not expert:count", path.display(), i + 3))?;
                    let e: usize = e.parse().with_context(|| format!("{} line {}: bad expert {e:?}", path.display(), i + 3))?;
                    let c: f32 = c.parse().with_context(|| format!("{} line {}: bad count {c:?}", path.display(), i + 3))?;
                    ensure!(e < n_expert && c.is_finite(), "{} line {}: expert {e} or count {c} out of range", path.display(), i + 3);
                    if let Some(s) = ec.split.as_mut() {
                        loaded += s.preload(l, e, c, expert_images(&ec.src[l], &ec.parts[l], e))? as usize;
                    } else if ec.map[l][e] < 0 {
                        ec.counts[l][e] = ec.counts[l][e].max(c);
                        es.push(e);
                    }
                }
                loaded += self.tier_preload(ec, l, &es)?;
            }
        }
        Ok(loaded)
    }

    /// Copies experts into free streaming-tier slots of layer `l` (startup).
    fn tier_preload(&self, ec: &mut ExpertCache, l: usize, es: &[usize]) -> Result<usize> {
        let Some(tier) = ec.tier.as_mut() else { return Ok(0) };
        let sb = ec.slot_bytes;
        let mut n = 0;
        for &e in es {
            if tier.map[l][e] >= 0 {
                continue;
            }
            let Some(slot) = tier.owner[l].iter().position(|&o| o < 0) else { break };
            let ts = l * tier.per_layer + slot;
            let host = tier.host.as_mut_slice().map_err(cuda_err("writing the streaming tier"))?;
            fill_image(&ec.parts[l], &ec.src[l], l, e, &mut host[ts * sb..(ts + 1) * sb]).with_context(|| format!("preloading expert {e} of layer {l} into the streaming tier"))?;
            for k in 0..3 {
                let (_, per, ..) = ec.parts[l][k];
                let (_, file_off) = ec.src[l][k];
                ec.files[l].release(file_off + e * per, per);
            }
            tier.owner[l][slot] = e as i32;
            tier.map[l][e] = slot as i32;
            n += 1;
        }
        Ok(n)
    }

    pub fn expert_stats(&self) -> Option<String> {
        let g = self.experts.lock().ok()?;
        let ec = g.as_ref()?;
        let total = (ec.hits + ec.misses).max(1);
        Some(format!(
            "expert cache: {} of {} experts per layer in VRAM, {:.0}% of lookups hit, {} filled, {} swapped, upkeep {:.0} ms ({:.3} ms per load, {:.0} ms of it copying from RAM){}",
            ec.slots,
            ec.map.first().map(Vec::len).unwrap_or(0),
            100.0 * ec.hits as f64 / total as f64,
            ec.fills,
            ec.swaps,
            ec.upkeep_ns as f64 / 1e6,
            ec.upkeep_ns as f64 / 1e6 / (ec.fills + ec.swaps).max(1) as f64,
            ec.copy_ns as f64 / 1e6,
            match &ec.tier {
                Some(t) => format!("; streaming tier: {} per layer in pinned RAM, {} filled, {} misses ran on the GPU from it", t.per_layer, t.fills, ec.streamed),
                None => ec.split.as_ref().map_or(String::new(), |s| {
                    let (cpu, copy) = s.costs();
                    format!("; {} misses ran on the GPU, {} experts pinned (one costs {cpu:.3} ms on the CPU, {copy:.3} ms to copy)", s.copied, s.pins)
                }),
            }
        ))
    }

    /// Applies several resident matrices to the same inputs: the inputs are
    /// copied once, every product is queued, and the results are read at the end.
    pub fn matmul_many(&self, names: &[&str], xs: &[Vec<f32>]) -> Result<Vec<Vec<Vec<f32>>>> {
        let mut ts = Vec::with_capacity(names.len());
        for name in names {
            let t = self.tensors.get(*name).with_context(|| format!("{name} is not on the GPU"))?;
            let Loc::Resident { data } = &t.loc else { bail!("{name} is streamed, not resident") };
            ensure!(xs.iter().all(|x| x.len() == t.cols), "{name}: inputs must have {} values", t.cols);
            ts.push((name, data, t));
        }
        let batch = ts.iter().map(|(_, _, t)| t.ty.batch()).min().unwrap_or(K_BATCH);
        let mut outs: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(xs.len()); names.len()];
        for chunk in xs.chunks(batch) {
            let n = chunk.len();
            let flat: Vec<f32> = chunk.iter().flatten().copied().collect();
            let xd = self.stream.clone_htod(&flat).map_err(cuda_err(format!("copying inputs for {names:?}")))?;
            let mut ys = Vec::with_capacity(ts.len());
            for (name, data, t) in &ts {
                let mut yd = self.scratch(n * t.rows, name)?;
                self.launch_any(name, t.ty, &data.slice(..), t.rows, t.cols, &xd.slice(..), &mut yd.slice_mut(..), n)?;
                ys.push(yd);
            }
            for (k, ((name, _, t), yd)) in ts.iter().zip(&ys).enumerate() {
                let y = self.stream.clone_dtoh(yd).map_err(cuda_err(format!("copying results of {name} back")))?;
                outs[k].extend(y.chunks_exact(t.rows).map(<[f32]>::to_vec));
            }
        }
        Ok(outs)
    }

    /// Uploads a 1-D or 2-D f32 tensor as-is (DeltaNet constants).
    pub fn upload_raw_f32(&mut self, file: &GgufFile, name: &str) -> Result<()> {
        let (t, d) = file.tensor_data(name)?;
        ensure!(t.ty == GgmlType::F32, "{name} is {:?}, expected F32", t.ty);
        let data = self.stream.clone_htod(d).map_err(cuda_err(format!("copying {name} to the GPU")))?;
        self.bytes += d.len() as u64;
        self.tensors.insert(name.to_string(), DevTensor { loc: Loc::Resident { data }, rows: t.rows() as usize, cols: t.cols() as usize, ty: WType::F32 });
        Ok(())
    }

    /// Keeps the DeltaNet state of these layers in VRAM and runs their step there.
    #[allow(clippy::too_many_arguments)]
    pub fn enable_deltanet(&mut self, layers: &[usize], nk: usize, nv: usize, dk: usize, dv: usize, kernel: usize, eps: f32, tile: bool, max_snap: usize, qwen4: bool) -> Result<()> {
        ensure!(dk == 128 && dv == 128 && kernel == 4, "the GPU DeltaNet kernels are written for head size 128 and conv kernel 4 (got {dk}/{dv}/{kernel})");
        let ch = 2 * nk * dk + nv * dv;
        let mut map = HashMap::new();
        let mut snaps = HashMap::new();
        for &l in layers {
            let s = self.stream.alloc_zeros::<f32>(nv * dk * dv).map_err(cuda_err(format!("allocating DeltaNet state of layer {l}")))?;
            let c = self.stream.alloc_zeros::<f32>(3 * ch).map_err(cuda_err(format!("allocating conv window of layer {l}")))?;
            self.bytes += ((nv * dk * dv + 3 * ch) * 4) as u64;
            map.insert(l, (s, c));
            let ss = self.stream.alloc_zeros::<f32>((max_snap * nv * dk * dv).max(1)).map_err(cuda_err(format!("allocating {max_snap} DeltaNet snapshots of layer {l}")))?;
            let cs = self.stream.alloc_zeros::<f32>((max_snap * 3 * ch).max(1)).map_err(cuda_err(format!("allocating {max_snap} conv snapshots of layer {l}")))?;
            self.bytes += ((max_snap * (nv * dk * dv + 3 * ch)) * 4) as u64;
            snaps.insert(l, (ss, cs));
        }
        *self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))? = Some(DnState { layers: map, owner: HashMap::new(), snaps, max_snap, snap_at: HashMap::new(), nk, nv, ch, eps, tile, qwen4 });
        Ok(())
    }

    fn resident(&self, name: &str) -> Result<(&CudaSlice<u8>, &DevTensor)> {
        let t = self.tensors.get(name).with_context(|| format!("{name} is not on the GPU"))?;
        match &t.loc {
            Loc::Resident { data } => Ok((data, t)),
            Loc::Streamed { .. } => bail!("{name} is streamed, not resident"),
        }
    }

    /// One DeltaNet layer for consecutive tokens at `pos0..`, entirely on the GPU:
    /// projections, conv, recurrence, gated norm and the output projection.
    pub fn deltanet_gpu(&self, layer: usize, seq: u64, pos0: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let mut guard = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let dn = guard.as_mut().context("GPU DeltaNet was never enabled")?;
        self.dn_begin(dn, layer, seq, pos0)?;
        let hidden = xs.first().map(Vec::len).unwrap_or(0);
        let batch = self.dn_batch(layer)?;
        let mut outs = Vec::with_capacity(xs.len());
        for chunk in xs.chunks(batch) {
            ensure!(chunk.iter().all(|x| x.len() == hidden), "layer {layer}: DeltaNet inputs must all have {hidden} values");
            let flat: Vec<f32> = chunk.iter().flatten().copied().collect();
            let xd = self.stream.clone_htod(&flat).map_err(cuda_err(format!("copying layer {layer} DeltaNet inputs")))?;
            let yd = self.dn_core(dn, layer, &xd, chunk.len(), hidden, 0)?;
            let y = self.stream.clone_dtoh(&yd).map_err(cuda_err(format!("copying layer {layer} DeltaNet output back")))?;
            outs.extend(y.chunks_exact(hidden).map(<[f32]>::to_vec));
        }
        dn.owner.insert(layer, (seq, pos0 + xs.len()));
        dn.snap_at.remove(&layer);
        Ok(outs)
    }

    /// Checks that `layer`'s GPU state continues conversation `seq` at `pos0`
    /// (or starts it at 0, clearing the state).
    fn dn_begin(&self, dn: &mut DnState, layer: usize, seq: u64, pos0: usize) -> Result<()> {
        match dn.owner.get(&layer) {
            Some(&(id, len)) if id == seq => ensure!(pos0 == len, "layer {layer}: GPU DeltaNet state is at position {len}, asked for {pos0} (rollback isn't supported on the GPU path)"),
            _ => ensure!(pos0 == 0, "the GPU DeltaNet state belongs to another conversation; a new one must start at position 0, not {pos0}"),
        }
        if pos0 == 0 {
            let (sd, cd) = dn.layers.get_mut(&layer).with_context(|| format!("layer {layer} has no GPU DeltaNet state"))?;
            self.stream.memset_zeros(sd).map_err(cuda_err("clearing DeltaNet state"))?;
            self.stream.memset_zeros(cd).map_err(cuda_err("clearing conv window"))?;
        }
        Ok(())
    }

    /// Tokens one DeltaNet launch handles for `layer` (its projections' batch limit).
    fn dn_batch(&self, layer: usize) -> Result<usize> {
        let p = format!("blk.{layer}.");
        ["attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight", "ssm_out.weight"]
            .iter()
            .map(|n| self.resident(&format!("{p}{n}")).map(|r| r.1.ty.batch()))
            .try_fold(K_BATCH, |m, b| b.map(|b| m.min(b)))
    }

    /// Queues one DeltaNet layer for `n` tokens whose inputs are in `xd`;
    /// returns the output projection (n x hidden) on the device. Doesn't wait.
    /// `n_snap` (at most `max_snap`, below n): snapshot the state after each of
    /// the first n_snap tokens.
    fn dn_core(&self, dn: &mut DnState, layer: usize, xd: &CudaSlice<f32>, n: usize, hidden: usize, n_snap: usize) -> Result<CudaSlice<f32>> {
        let (nv, ch) = (dn.nv, dn.ch);
        let p = format!("blk.{layer}.");
        let names = ["attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight", "ssm_out.weight"].map(|n| format!("{p}{n}"));
        let mats: Vec<(&CudaSlice<u8>, &DevTensor)> = names.iter().map(|n| self.resident(n)).collect::<Result<_>>()?;
        ensure!(mats[0].1.cols == hidden, "layer {layer}: DeltaNet input has {hidden} values, the projections expect {}", mats[0].1.cols);
        ensure!(mats[0].1.rows == ch && mats[1].1.rows == nv * 128 && mats[2].1.rows == nv && mats[3].1.rows == nv, "layer {layer}: DeltaNet projection shapes don't match");
        ensure!(xd.len() >= n * hidden, "layer {layer}: DeltaNet input holds {} values, need {}", xd.len(), n * hidden);
        let out_rows = mats[4].1.rows;
        ensure!(out_rows == hidden, "layer {layer}: DeltaNet output projection has {out_rows} rows, hidden size is {hidden}");
        let mut ys = Vec::with_capacity(4);
        for (k, (w, t)) in mats[..4].iter().enumerate() {
            let mut yd = self.scratch(n * t.rows, &names[k])?;
            self.launch_any(&names[k], t.ty, &w.slice(..), t.rows, t.cols, &xd.slice(..), &mut yd.slice_mut(..), n)?;
            ys.push(yd);
        }
        let inputs = DnInputs { qkv: ys[0].slice(..), qkv_stride: ch, z: ys[1].slice(..), z_stride: nv * 128, beta: ys[2].slice(..), alpha: ys[3].slice(..), ba_stride: nv };
        let o = self.dn_launch(dn, layer, &inputs, n, n_snap)?;
        let (w4, t4) = mats[4];
        let mut yd = self.scratch(n * out_rows, &names[4])?;
        self.launch_any(&names[4], t4.ty, &w4.slice(..), t4.rows, t4.cols, &o.slice(..), &mut yd.slice_mut(..), n)?;
        Ok(yd)
    }

    /// Queues the convolution and the recurrence for `n` tokens and updates the
    /// layer's state. Returns the gated value heads (n x nv*128).
    fn dn_launch(&self, dn: &mut DnState, layer: usize, i: &DnInputs, n: usize, n_snap: usize) -> Result<CudaSlice<f32>> {
        let (nk, nv, ch, eps) = (dn.nk, dn.nv, dn.ch, dn.eps);
        ensure!(n_snap <= dn.max_snap && n_snap < n.max(1), "layer {layer}: {n_snap} snapshots asked for {n} tokens (room for {})", dn.max_snap);
        let covers = |len: usize, stride: usize, width: usize| n >= 1 && len >= (n - 1) * stride + width;
        ensure!(
            covers(i.qkv.len(), i.qkv_stride, ch) && covers(i.z.len(), i.z_stride, nv * 128) && covers(i.beta.len(), i.ba_stride, nv) && covers(i.alpha.len(), i.ba_stride, nv),
            "layer {layer}: DeltaNet projections are too small for {n} tokens"
        );
        let (sd, cd) = dn.layers.get_mut(&layer).with_context(|| format!("layer {layer} has no GPU DeltaNet state"))?;
        let (snap_s, snap_c) = dn.snaps.get_mut(&layer).with_context(|| format!("layer {layer} has no DeltaNet snapshot buffers"))?;
        let sizes = [("ssm_conv1d.weight", 4 * ch), ("ssm_a", nv), ("ssm_dt.bias", nv), ("ssm_norm.weight", 128)];
        let mut cs = Vec::with_capacity(4);
        for (name, len) in sizes {
            let name = format!("blk.{layer}.{name}");
            let w = self.resident(&name)?.0;
            ensure!(w.len() == len * 4, "{name} has {} bytes, expected {len} f32 values", w.len());
            cs.push(w);
        }
        let (n_i, n_snap_i, ch_i, nk_i, nv_i, tile_i, qwen4_i) = (n as i32, n_snap as i32, ch as i32, nk as i32, nv as i32, i32::from(dn.tile), i32::from(dn.qwen4));
        let (qkv_stride, z_stride, ba_stride) = (i.qkv_stride as i32, i.z_stride as i32, i.ba_stride as i32);
        let mut mixed = self.scratch(n * ch, "DeltaNet conv output")?;
        let cfg = LaunchConfig { grid_dim: ((ch as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.dn_conv);
        l.arg(&i.qkv).arg(cs[0]).arg(&mut *cd).arg(&mut mixed).arg(&ch_i).arg(&n_i).arg(&mut *snap_c).arg(&n_snap_i).arg(&qkv_stride);
        // SAFETY: qkv holds ch floats per token at its stride and the conv weight
        // ch*4 f32 (checked above), the window 3*ch, mixed n*ch, the snapshots
        // max_snap*3*ch >= n_snap*3*ch.
        unsafe { l.launch(cfg) }.map_err(cuda_err(format!("launching layer {layer} dn_conv")))?;
        let mut o = self.scratch(n * nv * 128, "DeltaNet output")?;
        let (step, threads) = if dn.qwen4 { (&self.dn_step_wide, 1024) } else { (&self.dn_step, 128) };
        let cfg = LaunchConfig { grid_dim: (nv as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(step);
        l.arg(&mixed).arg(&i.z).arg(&i.beta).arg(&i.alpha).arg(cs[1]).arg(cs[2]).arg(cs[3]).arg(&mut *sd).arg(&mut o).arg(&n_i).arg(&nk_i).arg(&nv_i).arg(&eps).arg(&tile_i);
        l.arg(&mut *snap_s).arg(&n_snap_i).arg(&z_stride).arg(&ba_stride).arg(&qwen4_i);
        // SAFETY: mixed n*ch; z, beta and alpha hold every token at their strides
        // and the constants have the right sizes (checked above); S nv*128*128,
        // out n*nv*128, snapshots max_snap*nv*128*128 >= n_snap of them; blocks
        // of 128 or 1024 threads match head size 128.
        unsafe { l.launch(cfg) }.map_err(cuda_err(format!("launching layer {layer} dn_step")))?;
        Ok(o)
    }

    // ---- Resident pass: the hidden state stays in VRAM between layers. Only
    // the MoE inputs and router logits come down (the CPU experts and the
    // routing need them) and the CPU experts' sums go up.

    /// Starts a resident pass for these hidden states. `None` when this GPU
    /// can't run one (no GPU DeltaNet or expert cache, or a batch too large),
    /// or when OMNI_RESIDENT=0 asks for the per-layer path.
    pub fn res_begin(&self, xs: &[Vec<f32>]) -> Option<Result<()>> {
        let n = xs.len();
        if n == 0 || n > K_BATCH || std::env::var("OMNI_RESIDENT").is_ok_and(|v| v == "0") {
            return None;
        }
        let ready = self.dn.lock().ok().is_some_and(|g| g.is_some()) && self.experts.lock().ok().is_some_and(|g| g.is_some());
        if !ready {
            return None;
        }
        Some((|| {
            let hidden = xs[0].len();
            ensure!(xs.iter().all(|x| x.len() == hidden), "resident pass: hidden states have different sizes");
            let flat: Vec<f32> = xs.iter().flatten().copied().collect();
            let x = self.stream.clone_htod(&flat).map_err(cuda_err("copying the embeddings to the GPU"))?;
            let hs = self.stream.alloc_zeros::<f32>(n * hidden).map_err(cuda_err("allocating the normed hidden state"))?;
            *self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))? = Some(Resident { x, hs, n, hidden });
            Ok(())
        })())
    }

    /// hs = RMSNorm(x) * w on the device.
    fn res_norm_dev(&self, r: &mut Resident, norm: &str) -> Result<()> {
        let (w, t) = self.resident(norm)?;
        ensure!(t.ty == WType::F32 && w.len() == r.hidden * 4, "{norm}: expected {} f32 weights on the GPU, found {} bytes of {:?}", r.hidden, w.len(), t.ty);
        let eps = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?.as_ref().map(|d| d.eps).context("GPU DeltaNet was never enabled")?;
        let cols = r.hidden as i32;
        let cfg = LaunchConfig { grid_dim: (r.n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.rmsnorm_rows);
        let groups = 1i32;
        l.arg(&r.x).arg(w).arg(&mut r.hs).arg(&cols).arg(&eps).arg(&groups);
        // SAFETY: x and hs hold n*hidden floats, w hidden f32 (checked above).
        unsafe { l.launch(cfg) }.map_err(cuda_err(format!("launching rmsnorm with {norm}")))?;
        Ok(())
    }

    /// x += y for n*hidden values on the device.
    fn res_add_dev(&self, r: &mut Resident, y: &CudaSlice<f32>, what: &str) -> Result<()> {
        let len = r.n * r.hidden;
        ensure!(y.len() >= len, "{what}: {} values to add, the hidden state has {len}", y.len());
        let len_i = len as i32;
        let cfg = LaunchConfig { grid_dim: ((len as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.add_into);
        l.arg(&mut r.x).arg(y).arg(&len_i);
        // SAFETY: both hold at least len floats (checked above).
        unsafe { l.launch(cfg) }.map_err(cuda_err(format!("launching the residual add for {what}")))?;
        Ok(())
    }

    /// Norm, DeltaNet and residual add for one layer, all on the device. With
    /// `snapshot`, also keeps the state after each of the first tokens (up to
    /// the snapshot room) so `rollback_kv` can undo later ones. Returns how
    /// many positions after pos0 can be restored that way.
    pub fn res_deltanet(&self, layer: usize, seq: u64, pos0: usize, snapshot: bool) -> Result<usize> {
        let mut rg = self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))?;
        let r = rg.as_mut().context("no resident pass in flight")?;
        ensure!(r.n <= self.dn_batch(layer)?, "layer {layer}: {} tokens is more than one DeltaNet launch takes", r.n);
        self.res_norm_dev(r, &format!("blk.{layer}.attn_norm.weight"))?;
        let mut guard = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let dn = guard.as_mut().context("GPU DeltaNet was never enabled")?;
        self.dn_begin(dn, layer, seq, pos0)?;
        let n_snap = if snapshot { dn.max_snap.min(r.n - 1) } else { 0 };
        let yd = self.dn_core(dn, layer, &r.hs, r.n, r.hidden, n_snap)?;
        dn.owner.insert(layer, (seq, pos0 + r.n));
        if n_snap > 0 {
            dn.snap_at.insert(layer, (seq, pos0, n_snap));
        } else {
            dn.snap_at.remove(&layer);
        }
        self.res_add_dev(r, &yd, &format!("layer {layer} DeltaNet"))?;
        Ok(n_snap)
    }

    /// Norms x with `norm` on the device and downloads the result, plus the
    /// router's logits for it when `router` is given.
    pub fn res_norm(&self, norm: &str, router: Option<&str>) -> Result<crate::model::NormedAndLogits> {
        let mut rg = self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))?;
        let r = rg.as_mut().context("no resident pass in flight")?;
        self.res_norm_dev(r, norm)?;
        let logits = match router {
            Some(name) => {
                let (w, t) = self.resident(name)?;
                ensure!(t.cols == r.hidden, "{name}: router expects {} inputs, hidden size is {}", t.cols, r.hidden);
                let mut ld = self.scratch(r.n * t.rows, name)?;
                self.launch_any(name, t.ty, &w.slice(..), t.rows, t.cols, &r.hs.slice(..), &mut ld.slice_mut(..), r.n)?;
                Some((ld, t.rows))
            }
            None => None,
        };
        // The GPU now has this layer's work queued: do the last MoE call's cache
        // upkeep meanwhile instead of before it.
        self.flush_upkeep()?;
        let hs = self.stream.clone_dtoh(&r.hs).map_err(cuda_err(format!("copying the {norm} output back")))?;
        let hs: Vec<Vec<f32>> = hs.chunks_exact(r.hidden).map(<[f32]>::to_vec).collect();
        let logits = match logits {
            Some((ld, rows)) => Some(self.stream.clone_dtoh(&ld).map_err(cuda_err("copying router logits back"))?.chunks_exact(rows).map(<[f32]>::to_vec).collect()),
            None => None,
        };
        Ok((hs, logits))
    }

    /// x += ys, with ys computed on the host (attention layers).
    pub fn res_add(&self, ys: &[Vec<f32>]) -> Result<()> {
        let mut rg = self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))?;
        let r = rg.as_mut().context("no resident pass in flight")?;
        ensure!(ys.len() == r.n && ys.iter().all(|y| y.len() == r.hidden), "resident add: got {} rows, expected {} of {}", ys.len(), r.n, r.hidden);
        let flat: Vec<f32> = ys.iter().flatten().copied().collect();
        let yd = self.stream.clone_htod(&flat).map_err(cuda_err("copying the mixer output to the GPU"))?;
        self.res_add_dev(r, &yd, "the attention output")
    }

    /// One MoE layer on the normed input already on the device (`hs` is its
    /// host copy, for the CPU experts); the sum goes straight into x.
    pub fn res_moe(&self, layer: usize, hs: &[Vec<f32>], routes: &[crate::model::Routes], shared_scale: &[f32], cpu: &crate::model::CpuExperts) -> Result<()> {
        let mut rg = self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))?;
        let r = rg.as_mut().context("no resident pass in flight")?;
        ensure!(hs.len() == r.n, "layer {layer}: {} MoE inputs for {} tokens in flight", hs.len(), r.n);
        let done = self.moe_core(layer, hs, Some(&r.hs), routes, shared_scale, cpu)?;
        let flat: Vec<f32> = done.out.iter().flatten().copied().collect();
        ensure!(flat.len() == r.n * r.hidden, "layer {layer}: CPU experts returned {} values, expected {}", flat.len(), r.n * r.hidden);
        let cd = self.stream.clone_htod(&flat).map_err(cuda_err(format!("copying layer {layer} CPU expert sums to the GPU")))?;
        let (n_jobs, hid) = (done.job_tokens.len() as i32, r.hidden as i32);
        let cfg = LaunchConfig { grid_dim: ((r.hidden as u32).div_ceil(256), r.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.moe_accum);
        l.arg(&mut r.x).arg(&cd).arg(&done.yd).arg(&done.jd).arg(&n_jobs).arg(&hid);
        // SAFETY: x and cd hold n*hidden floats, yd n_jobs*hidden, jd n_jobs
        // 48-byte jobs whose token indices are < n (built in moe_core).
        unsafe { l.launch(cfg) }.map_err(cuda_err(format!("launching layer {layer} moe_accum")))?;
        Ok(())
    }

    /// Cuts conversation `seq` back to `len` positions on the device: KV caches
    /// are shortened, and DeltaNet states past `len` are restored from the
    /// snapshots of the last pass (an error when none covers `len`).
    pub fn rollback(&self, seq: u64, len: usize) -> Result<()> {
        if let Some(kv) = self.kv.lock().map_err(|_| anyhow!("KV lock poisoned"))?.as_mut() {
            for (id, held) in kv.owner.values_mut() {
                if *id == seq {
                    // Positions past `len` are left in place and overwritten later;
                    // attention never reads past the owner's length.
                    *held = (*held).min(len);
                }
            }
        }
        let mut guard = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let Some(dn) = guard.as_mut() else { return Ok(()) };
        let (nv, ch) = (dn.nv, dn.ch);
        let s_len = nv * 128 * 128;
        let mut layers: Vec<usize> = dn.owner.keys().copied().collect();
        layers.sort_unstable();
        for l in layers {
            let Some(&(id, held)) = dn.owner.get(&l) else { continue };
            if id != seq || held <= len {
                continue;
            }
            let (sid, base, count) = dn.snap_at.get(&l).copied().with_context(|| format!("layer {l}: GPU DeltaNet state is at position {held} with no snapshots; can't roll back to {len}"))?;
            ensure!(sid == seq && len > base && len - base <= count, "layer {l}: GPU DeltaNet snapshots cover positions {}..={} of conversation {sid}; can't roll back conversation {seq} to {len}", base + 1, base + count);
            let k = len - base - 1;
            let (sd, cd) = dn.layers.get_mut(&l).with_context(|| format!("layer {l} has no GPU DeltaNet state"))?;
            let (snap_s, snap_c) = dn.snaps.get(&l).with_context(|| format!("layer {l} has no DeltaNet snapshot buffers"))?;
            self.stream.memcpy_dtod(&snap_s.slice(k * s_len..(k + 1) * s_len), sd).map_err(cuda_err(format!("restoring layer {l} DeltaNet state to position {len}")))?;
            self.stream.memcpy_dtod(&snap_c.slice(k * 3 * ch..(k + 1) * 3 * ch), cd).map_err(cuda_err(format!("restoring layer {l} conv window to position {len}")))?;
            dn.owner.insert(l, (seq, len));
            // Later snapshots describe positions that no longer exist.
            dn.snap_at.insert(l, (seq, base, k + 1));
        }
        Ok(())
    }

    /// Copies conversation `seq`'s KV caches (and the MTP draft cache,
    /// conversation 0) up to their used length, and its DeltaNet states, to
    /// host memory. The device keeps its copy.
    pub fn park(&self, seq: u64) -> Result<ParkedGpu> {
        let mut out = ParkedGpu { kv: Vec::new(), dn: Vec::new() };
        if let Some(kv) = self.kv.lock().map_err(|_| anyhow!("KV lock poisoned"))?.as_ref() {
            let row = kv.nkv * kv.hd;
            let mut layers: Vec<(usize, u64, usize)> = kv.owner.iter().filter(|(_, (id, _))| *id == seq || *id == 0).map(|(&l, &(id, len))| (l, id, len)).collect();
            layers.sort_unstable();
            for (l, id, len) in layers {
                let cache = kv.layers.get(&l).with_context(|| format!("layer {l} has no GPU KV cache"))?;
                let (n, ns) = (len * row, len * row / 32);
                let what = |part: &str| format!("parking {part} of layer {l} ({len} positions)");
                let data = match cache {
                    KvLayer::F16 { k, v } => ParkedKv::F16 {
                        k: self.stream.clone_dtoh(&k.slice(0..n)).map_err(cuda_err(what("keys")))?,
                        v: self.stream.clone_dtoh(&v.slice(0..n)).map_err(cuda_err(what("values")))?,
                    },
                    KvLayer::Q8 { k, v, ks, vs } => ParkedKv::Q8 {
                        k: self.stream.clone_dtoh(&k.slice(0..n)).map_err(cuda_err(what("keys")))?,
                        v: self.stream.clone_dtoh(&v.slice(0..n)).map_err(cuda_err(what("values")))?,
                        ks: self.stream.clone_dtoh(&ks.slice(0..ns)).map_err(cuda_err(what("key scales")))?,
                        vs: self.stream.clone_dtoh(&vs.slice(0..ns)).map_err(cuda_err(what("value scales")))?,
                    },
                };
                out.kv.push((l, id == 0, len, data));
            }
        }
        if let Some(dn) = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?.as_ref() {
            let mut layers: Vec<(usize, usize)> = dn.owner.iter().filter(|(_, (id, _))| *id == seq).map(|(&l, &(_, len))| (l, len)).collect();
            layers.sort_unstable();
            for (l, len) in layers {
                let (sd, cd) = dn.layers.get(&l).with_context(|| format!("layer {l} has no GPU DeltaNet state"))?;
                let st = self.stream.clone_dtoh(sd).map_err(cuda_err(format!("parking the DeltaNet state of layer {l}")))?;
                let conv = self.stream.clone_dtoh(cd).map_err(cuda_err(format!("parking the conv window of layer {l}")))?;
                out.dn.push((l, len, st, conv));
            }
        }
        Ok(out)
    }

    /// Reads a parked state written by `ParkedGpu::write`, checking every
    /// layer and size against this GPU's caches.
    fn read_parked_gpu(&self, r: &mut crate::persist::R) -> Result<ParkedGpu> {
        let mut out = ParkedGpu { kv: Vec::new(), dn: Vec::new() };
        {
            let guard = self.kv.lock().map_err(|_| anyhow!("KV lock poisoned"))?;
            let n_kv = r.usize()?;
            ensure!(n_kv == 0 || guard.is_some(), "the saved chat has GPU KV caches, but this GPU keeps none");
            for _ in 0..n_kv {
                let kv = guard.as_ref().context("no GPU KV cache")?;
                let (l, is_mtp, len) = (r.usize()?, r.bool()?, r.usize()?);
                let cache = kv.layers.get(&l).with_context(|| format!("the saved chat has KV for layer {l}, which has no GPU cache here"))?;
                ensure!(len <= kv.max_ctx, "layer {l}: the saved chat has {len} positions, past this server's --ctx {}", kv.max_ctx);
                let (n, ns) = (len * kv.nkv * kv.hd, len * kv.nkv * kv.hd / 32);
                let data = match (r.u64()?, cache) {
                    (0, KvLayer::F16 { .. }) => ParkedKv::F16 { k: r.vec()?, v: r.vec()? },
                    (1, KvLayer::Q8 { .. }) => ParkedKv::Q8 { k: r.vec()?, v: r.vec()?, ks: r.vec()?, vs: r.vec()? },
                    _ => bail!("layer {l}: the saved chat's KV format doesn't match this server's (--kv8)"),
                };
                let ok = match &data {
                    ParkedKv::F16 { k, v } => k.len() == n && v.len() == n,
                    ParkedKv::Q8 { k, v, ks, vs } => k.len() == n && v.len() == n && ks.len() == ns && vs.len() == ns,
                };
                ensure!(ok, "layer {l}: saved KV sizes don't match {len} positions");
                out.kv.push((l, is_mtp, len, data));
            }
        }
        let guard = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let n_dn = r.usize()?;
        ensure!(n_dn == 0 || guard.is_some(), "the saved chat has GPU DeltaNet states, but this GPU keeps none");
        for _ in 0..n_dn {
            let dn = guard.as_ref().context("no GPU DeltaNet state")?;
            let (l, len) = (r.usize()?, r.usize()?);
            let (sd, cd) = dn.layers.get(&l).with_context(|| format!("the saved chat has a DeltaNet state for layer {l}, which the GPU doesn't run here"))?;
            let (st, conv): (Vec<f32>, Vec<f32>) = (r.vec()?, r.vec()?);
            ensure!(st.len() == sd.len() && conv.len() == cd.len(), "layer {l}: saved DeltaNet state has the wrong size");
            out.dn.push((l, len, st, conv));
        }
        Ok(out)
    }

    /// Writes a parked state back for conversation `seq`. Every layer's owner
    /// is reset first, so nothing of another conversation can be read after.
    pub fn unpark(&self, seq: u64, p: &ParkedGpu) -> Result<()> {
        if let Some(kv) = self.kv.lock().map_err(|_| anyhow!("KV lock poisoned"))?.as_mut() {
            kv.owner.clear();
            let row = kv.nkv * kv.hd;
            for (l, is_mtp, len, data) in &p.kv {
                let cache = kv.layers.get_mut(l).with_context(|| format!("layer {l} has no GPU KV cache"))?;
                let (n, ns) = (len * row, len * row / 32);
                let what = |part: &str| format!("restoring {part} of layer {l} ({len} positions)");
                match (cache, data) {
                    (KvLayer::F16 { k, v }, ParkedKv::F16 { k: hk, v: hv }) => {
                        ensure!(hk.len() == n && hv.len() == n, "layer {l}: parked KV has {} values, expected {n}", hk.len());
                        self.stream.memcpy_htod(hk, &mut k.slice_mut(0..n)).map_err(cuda_err(what("keys")))?;
                        self.stream.memcpy_htod(hv, &mut v.slice_mut(0..n)).map_err(cuda_err(what("values")))?;
                    }
                    (KvLayer::Q8 { k, v, ks, vs }, ParkedKv::Q8 { k: hk, v: hv, ks: hks, vs: hvs }) => {
                        ensure!(hk.len() == n && hv.len() == n && hks.len() == ns && hvs.len() == ns, "layer {l}: parked KV has {} values, expected {n}", hk.len());
                        self.stream.memcpy_htod(hk, &mut k.slice_mut(0..n)).map_err(cuda_err(what("keys")))?;
                        self.stream.memcpy_htod(hv, &mut v.slice_mut(0..n)).map_err(cuda_err(what("values")))?;
                        self.stream.memcpy_htod(hks, &mut ks.slice_mut(0..ns)).map_err(cuda_err(what("key scales")))?;
                        self.stream.memcpy_htod(hvs, &mut vs.slice_mut(0..ns)).map_err(cuda_err(what("value scales")))?;
                    }
                    _ => bail!("layer {l}: the parked KV format doesn't match the GPU cache (f16 vs --kv8)"),
                }
                kv.owner.insert(*l, (if *is_mtp { 0 } else { seq }, *len));
            }
        }
        if let Some(dn) = self.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?.as_mut() {
            dn.owner.clear();
            // Snapshots belong to the last pass of whichever conversation ran.
            dn.snap_at.clear();
            for (l, len, st, conv) in &p.dn {
                let (sd, cd) = dn.layers.get_mut(l).with_context(|| format!("layer {l} has no GPU DeltaNet state"))?;
                ensure!(st.len() == sd.len() && conv.len() == cd.len(), "layer {l}: parked DeltaNet state doesn't match the GPU's size");
                self.stream.memcpy_htod(st, sd).map_err(cuda_err(format!("restoring the DeltaNet state of layer {l}")))?;
                self.stream.memcpy_htod(conv, cd).map_err(cuda_err(format!("restoring the conv window of layer {l}")))?;
                dn.owner.insert(*l, (seq, *len));
            }
        }
        self.stream.synchronize().map_err(cuda_err("finishing the restore"))?;
        Ok(())
    }

    /// The hidden states of the resident pass in flight (for debugging).
    pub fn res_peek(&self) -> Result<Vec<Vec<f32>>> {
        let rg = self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))?;
        let r = rg.as_ref().context("no resident pass in flight")?;
        let x = self.stream.clone_dtoh(&r.x).map_err(cuda_err("copying the hidden state back"))?;
        Ok(x.chunks_exact(r.hidden).map(<[f32]>::to_vec).collect())
    }

    /// Ends the resident pass and returns the hidden states.
    pub fn res_end(&self) -> Result<Vec<Vec<f32>>> {
        let r = self.res.lock().map_err(|_| anyhow!("resident lock poisoned"))?.take().context("no resident pass in flight")?;
        self.flush_upkeep()?;
        let x = self.stream.clone_dtoh(&r.x).map_err(cuda_err("copying the final hidden state back"))?;
        Ok(x.chunks_exact(r.hidden).map(<[f32]>::to_vec).collect())
    }

    /// Reserves an f16 KV cache in VRAM for these attention layers, for up to
    /// `max_ctx` positions. Their attention then runs on the GPU.
    /// With `q8`, the caches hold int8 values with a scale per 32 (half the VRAM).
    pub fn enable_kv(&mut self, layers: &[usize], max_ctx: usize, nkv: usize, hd: usize, q8: bool) -> Result<()> {
        ensure!(hd == 256, "the GPU attention kernel is written for head size 256, this model has {hd}");
        ensure!(max_ctx >= 1, "--ctx must be at least 1");
        let n = max_ctx * nkv * hd;
        let per_layer = if q8 { 2 * (n + 2 * (n / 32)) } else { 4 * n };
        let mut map = HashMap::new();
        for &l in layers {
            let why = |what: &str| {
                format!(
                    "reserving the {what} cache of layer {l} ({:.0} MB for {max_ctx} positions) next to {:.2} GB of weights (lower --ctx or --vram-gb, or try --kv8)",
                    per_layer as f64 / 2e6,
                    self.bytes as f64 / 1e9
                )
            };
            let layer = if q8 {
                KvLayer::Q8 {
                    k: self.stream.alloc_zeros::<u8>(n).map_err(cuda_err(why("K")))?,
                    v: self.stream.alloc_zeros::<u8>(n).map_err(cuda_err(why("V")))?,
                    ks: self.stream.alloc_zeros::<u16>(n / 32).map_err(cuda_err(why("K scale")))?,
                    vs: self.stream.alloc_zeros::<u16>(n / 32).map_err(cuda_err(why("V scale")))?,
                }
            } else {
                KvLayer::F16 { k: self.stream.alloc_zeros::<u16>(n).map_err(cuda_err(why("K")))?, v: self.stream.alloc_zeros::<u16>(n).map_err(cuda_err(why("V")))? }
            };
            map.insert(l, layer);
            self.kv_bytes += per_layer as u64;
        }
        *self.kv.lock().map_err(|_| anyhow!("KV lock poisoned"))? = Some(KvCache { layers: map, max_ctx, nkv, hd, owner: HashMap::new() });
        Ok(())
    }

    pub fn attention_gpu(&self, layer: usize, seq: u64, pos0: usize, qs: &[Vec<f32>], ks: &[Vec<f32>], vs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let mut guard = self.kv.lock().map_err(|_| anyhow!("KV lock poisoned"))?;
        let kv = guard.as_mut().context("the GPU KV cache was never enabled")?;
        let (nkv, hd, max_ctx) = (kv.nkv, kv.hd, kv.max_ctx);
        let t = qs.len();
        ensure!(t > 0 && ks.len() == t && vs.len() == t, "layer {layer}: got {} queries, {} keys, {} values", t, ks.len(), vs.len());
        ensure!(pos0 + t <= max_ctx, "the conversation reached {} tokens, past the --ctx limit of {max_ctx}; start a new chat (/reset) or restart with a larger --ctx", pos0 + t);
        let row = nkv * hd;
        let nh = qs[0].len() / hd;
        ensure!(qs.iter().all(|q| q.len() == nh * hd) && ks.iter().chain(vs).all(|k| k.len() == row), "layer {layer}: q/k/v sizes don't match {nh} heads, {nkv} KV heads of {hd}");

        // Track whose positions the cache holds. A new conversation may only
        // start at position 0; anything else would read someone else's cache.
        match kv.owner.get(&layer).copied() {
            Some((id, len)) if id == seq => ensure!(pos0 <= len, "layer {layer}: GPU KV cache holds {len} positions but position {pos0} was asked for"),
            _ => ensure!(pos0 == 0, "the GPU KV cache belongs to another conversation; a new one must start at position 0, not {pos0}"),
        }
        let cache = kv.layers.get_mut(&layer).with_context(|| format!("layer {layer} has no GPU KV cache"))?;
        let range = pos0 * row..(pos0 + t) * row;
        let srange = pos0 * row / 32..(pos0 + t) * row / 32;
        let append = |what: &str| format!("appending {what} to the GPU cache of layer {layer}");
        match cache {
            KvLayer::F16 { k, v } => {
                let to_f16 = |rows: &[Vec<f32>]| -> Vec<u16> { rows.iter().flatten().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
                self.stream.memcpy_htod(&to_f16(ks), &mut k.slice_mut(range.clone())).map_err(cuda_err(append("keys")))?;
                self.stream.memcpy_htod(&to_f16(vs), &mut v.slice_mut(range)).map_err(cuda_err(append("values")))?;
            }
            KvLayer::Q8 { k, v, ks: kd, vs: vd } => {
                ensure!(row.is_multiple_of(32), "layer {layer}: KV row of {row} values is not a multiple of 32");
                let (kq, kscale) = quantize_q8_rows(ks);
                let (vq, vscale) = quantize_q8_rows(vs);
                self.stream.memcpy_htod(&kq, &mut k.slice_mut(range.clone())).map_err(cuda_err(append("keys")))?;
                self.stream.memcpy_htod(&vq, &mut v.slice_mut(range)).map_err(cuda_err(append("values")))?;
                self.stream.memcpy_htod(&kscale, &mut kd.slice_mut(srange.clone())).map_err(cuda_err(append("key scales")))?;
                self.stream.memcpy_htod(&vscale, &mut vd.slice_mut(srange)).map_err(cuda_err(append("value scales")))?;
            }
        }

        let qflat: Vec<f32> = qs.iter().flatten().copied().collect();
        let qd = self.stream.clone_htod(&qflat).map_err(cuda_err(format!("copying queries of layer {layer} to the GPU")))?;
        let mut od = self.stream.alloc_zeros::<f32>(t * nh * hd).map_err(cuda_err(format!("allocating attention output of layer {layer}")))?;
        let (p0, nh_i, nkv_i) = (pos0 as i32, nh as i32, nkv as i32);
        let scale = 1.0f32 / (hd as f32).sqrt();
        if nh == 8 * nkv && !self.attn_old {
            // Grouped kernel: one block per (KV head, token, split). Split long
            // ranges until there are about two blocks per multiprocessor, with
            // at least 8 tiles (256 positions) per split.
            let n_max = pos0 + t;
            let blocks = nkv * t;
            let target = 2 * self.sms;
            let splits = if blocks >= target { 1 } else { target.div_ceil(blocks).min(n_max.div_ceil(256)).max(1) };
            let per = n_max.div_ceil(splits).div_ceil(32) * 32;
            let mut part_o = self.stream.alloc_zeros::<f32>(splits * t * nh * hd).map_err(cuda_err(format!("allocating attention partials of layer {layer}")))?;
            let mut part_ml = self.stream.alloc_zeros::<f32>(splits * t * nh * 2).map_err(cuda_err(format!("allocating attention partials of layer {layer}")))?;
            let per_i = per as i32;
            let cfg = LaunchConfig { grid_dim: (nkv as u32, t as u32, splits as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            match &*cache {
                KvLayer::F16 { k, v } => {
                    let mut launch = self.stream.launch_builder(&self.attn_gqa_f16);
                    launch.arg(&qd).arg(k).arg(v).arg(&mut part_o).arg(&mut part_ml).arg(&p0).arg(&nh_i).arg(&nkv_i).arg(&scale).arg(&per_i);
                    // SAFETY: q holds t*nh*256 floats; the caches hold max_ctx*nkv*256 values,
                    // written up to pos0+t-1 < max_ctx above, and the kernel reads positions
                    // below pos0+t only; the partials hold splits*t*nh*256 and *2 floats,
                    // indexed by the grid (nkv, t, splits) with 8 heads per KV head.
                    unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching grouped attention for layer {layer}")))?;
                }
                KvLayer::Q8 { k, v, ks: kd, vs: vd } => {
                    let mut launch = self.stream.launch_builder(&self.attn_gqa_q8);
                    launch.arg(&qd).arg(k).arg(v).arg(kd).arg(vd).arg(&mut part_o).arg(&mut part_ml).arg(&p0).arg(&nh_i).arg(&nkv_i).arg(&scale).arg(&per_i);
                    // SAFETY: as for f16, with int8 values and one f16 scale per 32.
                    unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching grouped Q8 attention for layer {layer}")))?;
                }
            }
            let splits_i = splits as i32;
            let mcfg = LaunchConfig { grid_dim: (nh as u32, t as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut launch = self.stream.launch_builder(&self.attn_merge);
            launch.arg(&part_o).arg(&part_ml).arg(&mut od).arg(&nh_i).arg(&splits_i);
            // SAFETY: the partials were written for (splits, t, nh) above; out holds t*nh*256.
            unsafe { launch.launch(mcfg) }.map_err(cuda_err(format!("launching the attention merge for layer {layer}")))?;
        } else {
            let cfg = LaunchConfig { grid_dim: (nh as u32, t as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            match &*cache {
                KvLayer::F16 { k, v } => {
                    let mut launch = self.stream.launch_builder(&self.attn);
                    launch.arg(&qd).arg(k).arg(v).arg(&mut od).arg(&p0).arg(&nh_i).arg(&nkv_i).arg(&scale);
                    // SAFETY: q holds t*nh*256 floats, the caches hold max_ctx*nkv*256 values and
                    // positions up to pos0+t-1 < max_ctx were written above, out holds t*nh*256.
                    unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching attention for layer {layer}")))?;
                }
                KvLayer::Q8 { k, v, ks: kd, vs: vd } => {
                    let mut launch = self.stream.launch_builder(&self.attn_q8);
                    launch.arg(&qd).arg(k).arg(v).arg(kd).arg(vd).arg(&mut od).arg(&p0).arg(&nh_i).arg(&nkv_i).arg(&scale);
                    // SAFETY: as for f16, with max_ctx*nkv*256 int8 values and one f16
                    // scale per 32 of them; written up to pos0+t-1 above.
                    unsafe { launch.launch(cfg) }.map_err(cuda_err(format!("launching Q8 attention for layer {layer}")))?;
                }
            }
        }
        let out = self.stream.clone_dtoh(&od).map_err(cuda_err(format!("copying attention output of layer {layer} back")))?;
        kv.owner.insert(layer, (seq, pos0 + t));
        Ok(out.chunks_exact(nh * hd).map(<[f32]>::to_vec).collect())
    }

    /// (copies, bytes) streamed over PCIe so far.
    pub fn streamed_totals(&self) -> (u64, u64) {
        match self.staging.lock().ok().as_deref() {
            Some(Some(st)) => (st.copies, st.bytes),
            _ => (0, 0),
        }
    }

    /// Times `reps` products on a resident tensor; returns GB/s of weights read.
    pub fn bench(&self, name: &str, reps: usize) -> Result<f64> {
        let t = self.tensors.get(name).with_context(|| format!("{name} is not on the GPU"))?;
        let x = vec![0.01f32; t.cols];
        self.matvec(name, &x)?;
        let t0 = Instant::now();
        for _ in 0..reps {
            self.matvec(name, &x)?;
        }
        let bytes = (t.rows * t.cols / 32 * 34 * reps) as f64;
        Ok(bytes / t0.elapsed().as_secs_f64() / 1e9)
    }

    /// Times `reps` batched products of `n` inputs on a resident tensor; returns
    /// GB/s of weights read (weights are read once per batch).
    pub fn bench_batch(&self, name: &str, n: usize, reps: usize) -> Result<f64> {
        let t = self.tensors.get(name).with_context(|| format!("{name} is not on the GPU"))?;
        let xs = vec![vec![0.01f32; t.cols]; n];
        self.matmul(name, &xs)?;
        let t0 = Instant::now();
        for _ in 0..reps {
            self.matmul(name, &xs)?;
        }
        let bytes = (t.rows * t.cols / 32 * 34 * reps) as f64;
        Ok(bytes / t0.elapsed().as_secs_f64() / 1e9)
    }

    /// Times pinned RAM -> VRAM copies of `mb` megabytes; returns GB/s.
    pub fn bench_pcie(&self, mb: usize, reps: usize) -> Result<f64> {
        let n = mb * 1_000_000;
        // SAFETY: only copied from, never read on the host; contents don't matter.
        let host = unsafe { self.ctx.alloc_pinned::<u8>(n) }.map_err(cuda_err(format!("pinning {mb} MB for the PCIe test")))?;
        let mut dev = self.copy_stream.alloc_zeros::<u8>(n).map_err(cuda_err(format!("allocating {mb} MB of VRAM for the PCIe test")))?;
        self.copy_stream.memcpy_htod(&host, &mut dev).map_err(cuda_err("warm-up copy"))?;
        self.copy_stream.synchronize().map_err(cuda_err("waiting for the warm-up copy"))?;
        let t0 = Instant::now();
        for _ in 0..reps {
            self.copy_stream.memcpy_htod(&host, &mut dev).map_err(cuda_err("PCIe test copy"))?;
        }
        self.copy_stream.synchronize().map_err(cuda_err("waiting for the PCIe test copies"))?;
        Ok((n * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9)
    }
}

impl Accel for Gpu {
    fn res_begin(&self, xs: &[Vec<f32>]) -> Option<Result<()>> {
        Gpu::res_begin(self, xs)
    }
    fn res_deltanet(&self, layer: usize, seq: u64, pos0: usize, snapshot: bool) -> Result<usize> {
        Gpu::res_deltanet(self, layer, seq, pos0, snapshot)
    }
    fn res_norm(&self, norm: &str, router: Option<&str>) -> Result<crate::model::NormedAndLogits> {
        Gpu::res_norm(self, norm, router)
    }
    fn res_add(&self, ys: &[Vec<f32>]) -> Result<()> {
        Gpu::res_add(self, ys)
    }
    fn res_moe(&self, layer: usize, hs: &[Vec<f32>], routes: &[crate::model::Routes], shared_scale: &[f32], cpu: &crate::model::CpuExperts) -> Result<()> {
        Gpu::res_moe(self, layer, hs, routes, shared_scale, cpu)
    }
    fn res_end(&self) -> Result<Vec<Vec<f32>>> {
        Gpu::res_end(self)
    }
    fn res_peek(&self) -> Result<Vec<Vec<f32>>> {
        Gpu::res_peek(self)
    }
    fn save_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<Option<usize>> {
        if self.experts.lock().map_err(|_| anyhow!("expert lock poisoned"))?.is_none() {
            return Ok(None);
        }
        Gpu::save_hot(self, path, fingerprint).map(Some)
    }
    fn matvec(&self, name: &str, x: &[f32]) -> Option<Result<Vec<f32>>> {
        if !self.has(name) {
            return None;
        }
        Some(Gpu::matvec(self, name, x))
    }

    fn matmul(&self, name: &str, xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        if !self.has(name) {
            return None;
        }
        Some(Gpu::matmul(self, name, xs))
    }

    fn attention(&self, layer: usize, seq: u64, pos0: usize, qs: &[Vec<f32>], ks: &[Vec<f32>], vs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        let on_gpu = self.kv.lock().ok()?.as_ref().is_some_and(|kv| kv.layers.contains_key(&layer));
        if !on_gpu {
            return None;
        }
        Some(self.attention_gpu(layer, seq, pos0, qs, ks, vs))
    }

    fn split_matmul(&self, name: &str, xs: &[Vec<f32>], cpu: &dyn Fn(usize) -> Result<Vec<Vec<f32>>>) -> Option<Result<Vec<Vec<f32>>>> {
        if !self.splits.contains_key(name) {
            return None;
        }
        Some(Gpu::split_matmul(self, name, xs, cpu))
    }

    fn deltanet(&self, layer: usize, seq: u64, pos0: usize, xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        let on = self.dn.lock().ok()?.as_ref().is_some_and(|d| d.layers.contains_key(&layer));
        if !on {
            return None;
        }
        Some(self.deltanet_gpu(layer, seq, pos0, xs))
    }

    fn matmul_many(&self, names: &[&str], xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<Vec<f32>>>>> {
        if !names.iter().all(|n| matches!(self.tensors.get(*n), Some(DevTensor { loc: Loc::Resident { .. }, .. }))) {
            return None;
        }
        Some(Gpu::matmul_many(self, names, xs))
    }

    fn moe(&self, layer: usize, xs: &[Vec<f32>], routes: &[crate::model::Routes], shared_scale: &[f32], cpu: &crate::model::CpuExperts) -> Option<Result<Vec<Vec<f32>>>> {
        let ready = self.experts.lock().ok()?.as_ref().is_some_and(|ec| layer < ec.map.len());
        if !ready {
            return None;
        }
        Some(self.moe_gpu(layer, xs, routes, shared_scale, cpu))
    }

    fn rollback_kv(&self, seq: u64, len: usize) -> Result<()> {
        Gpu::rollback(self, seq, len)
    }
    fn park(&self, seq: u64) -> Result<Option<crate::model::Parked>> {
        let p = Gpu::park(self, seq)?;
        Ok(Some(crate::model::Parked { bytes: p.bytes(), data: Box::new(p) }))
    }
    fn unpark(&self, seq: u64, p: &crate::model::Parked) -> Result<()> {
        let g = p.data.downcast_ref::<ParkedGpu>().context("the parked state wasn't made by this GPU backend")?;
        Gpu::unpark(self, seq, g)
    }
    fn write_parked(&self, p: &crate::model::Parked, w: &mut crate::persist::W) -> Result<()> {
        p.data.downcast_ref::<ParkedGpu>().context("the parked state wasn't made by this GPU backend")?.write(w)
    }
    fn read_parked(&self, r: &mut crate::persist::R) -> Result<crate::model::Parked> {
        let p = self.read_parked_gpu(r)?;
        Ok(crate::model::Parked { bytes: p.bytes(), data: Box::new(p) })
    }

    fn report(&self) -> Option<String> {
        let (copies, bytes) = self.streamed_totals();
        let split = match self.split_fracs() {
            Some(f) => format!(
                "; row sharing: {:.2} GB pinned, GPU share by batch 1/2/3-4/5-8/9+ = {}",
                self.split_pinned as f64 / 1e9,
                f.iter().map(|v| format!("{:.0}%", v * 100.0)).collect::<Vec<_>>().join("/")
            ),
            None => String::new(),
        };
        let split = match self.expert_stats() {
            Some(s) => format!("{split}; {s}"),
            None => split,
        };
        Some(format!(
            "GPU: {:.2} GB weights + {:.2} GB KV cache resident, {:.2} GB streamed from pinned RAM in {copies} layer copies ({:.2} GB total over PCIe){split}",
            self.bytes as f64 / 1e9,
            self.kv_bytes as f64 / 1e9,
            self.pinned_bytes as f64 / 1e9,
            bytes as f64 / 1e9
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{quantize_q8_rows, stream_count};

    #[test]
    fn q8_kv_round_trip_is_within_half_a_step() {
        let rows: Vec<Vec<f32>> = (0..4).map(|r| (0..512).map(|i| ((i * 37 + r * 11) % 97) as f32 * 0.013 - 0.6).collect()).collect();
        let (q, d) = quantize_q8_rows(&rows);
        assert_eq!(q.len(), 4 * 512);
        assert_eq!(d.len(), 4 * 512 / 32);
        for (b, block) in rows.iter().flat_map(|r| r.chunks(32)).enumerate() {
            let scale = half::f16::from_bits(d[b]).to_f32();
            for (i, &x) in block.iter().enumerate() {
                let back = scale * (q[b * 32 + i] as i8) as f32;
                assert!((back - x).abs() <= scale * 0.5 + 1e-6, "block {b} value {i}: {x} came back as {back}");
            }
        }
        // An all-zero block must not divide by zero.
        let (q0, d0) = quantize_q8_rows(&[vec![0.0; 32]]);
        assert!(q0.iter().all(|&v| v == 0) && half::f16::from_bits(d0[0]).to_f32() == 0.0);
    }

    #[test]
    fn stream_split_follows_cpu_rounds() {
        // Default cost: 0.19 ms per CPU round of 2 experts, 0.085 ms per copy.
        assert_eq!(stream_count(1, 1, 2), 1, "one miss: a copy beats a whole CPU round");
        assert_eq!(stream_count(3, 3, 2), 1, "three misses: CPU takes 2 (one round), GPU 1");
        assert_eq!(stream_count(3, 0, 2), 0, "nothing in the tier: all on the CPU");
        assert_eq!(stream_count(4, 4, 2), 2, "four misses: one CPU round + two copies");
    }

    /// The kernels compile (nvrtc only, no GPU needed), so a mistake shows
    /// here instead of when the server starts.
    #[test]
    fn kernels_compile() {
        super::compile_ptx_with_opts(super::kernel_source(), super::CompileOptions { use_fast_math: Some(false), arch: Some("compute_80"), ..Default::default() }).unwrap();
    }
}
