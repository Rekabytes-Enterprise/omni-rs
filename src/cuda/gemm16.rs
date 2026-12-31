//! Products with many inputs on the card's tensor cores, for every model.

use cudarc::driver::DeviceRepr;

/// Rows and tokens of a tile (GT in the kernels).
pub(super) const TILE: usize = 128;

/// One block's work in the `gemm16` kernel. Addresses are in VRAM.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Tile16 {
    pub(super) w: u64,
    pub(super) x: u64,
    pub(super) scale: u64,
    pub(super) tok: u64,
    pub(super) y: u64,
    pub(super) rows: i32,
    pub(super) n: i32,
    pub(super) cols: i32,
    pub(super) stride: i32,
    pub(super) from: i32,
    pub(super) to: i32,
    pub(super) ty: i32,
    pub(super) pad: i32,
}

// SAFETY: plain numbers in C layout, the same as the kernel's struct.
unsafe impl DeviceRepr for Tile16 {}

/// The code around it brings `half_to_float`, `float_to_half`, `warp_max` and GT. A
/// weight format is a `Raw` with its `load16` and `weights16`.
pub(super) const KERNELS: &str = r#"// The same products on the tensor cores, for many inputs. They multiply 16-bit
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
"#;
