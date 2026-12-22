//! Qwen4 on the GPU. Everything but the experts that miss VRAM runs there, and
//! the residual streams stay there between layers.
//!
//! Follows `crate::reference`, which the tests compare each part with. Attention
//! reads every cached token. That equals Qwen4's sparse attention up to its
//! budget of 2,048 tokens, so longer contexts are refused.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, DevicePtr, LaunchConfig, PushKernelArg};

use super::{cuda_err, DevTensor, DnInputs, Gpu, Loc, WType};
use crate::config::{LayerKind, ModelConfig};
use crate::gguf::GgufFile;
use crate::model::{experts_cpu, top_experts};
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
                                          int heads, int stride, int half, int pos0, float eps) {
    const int HD = 256;
    __shared__ float red[8], v[256];
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float a = x[((size_t)t * heads + h) * stride + d];
    float inv = 1.0f / sqrtf(block_sum256(a * a, red) / (float)HD + eps);
    v[d] = a * inv * w[d];
    __syncthreads();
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
// attn_gate: o[t][h] *= sigmoid(gate). qg is [n][nh][query, gate].
extern "C" __global__ void attn_gate(float* __restrict__ o, const float* __restrict__ qg, int nh) {
    const int HD = 256;
    size_t at = (size_t)blockIdx.y * nh + blockIdx.x;
    o[at * HD + threadIdx.x] *= sigmoidf(qg[at * 2 * HD + HD + threadIdx.x]);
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
"#;

/// Tokens in one page of the KV cache (KV_PAGE in the kernels). At 2 KV heads a
/// page takes 1.67 MB, just under one expert, so either can use the other's room.
const PAGE_TOKENS: usize = 1536;
const HEAD: usize = 256;
/// VRAM left for the buffers of a pass. Measured: 0.1 GB at MAX_BATCH tokens.
const SCRATCH: u64 = 150_000_000;
/// Tokens run through the model at once.
pub const MAX_BATCH: usize = 512;

fn grid(x: usize, y: usize, z: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (x as u32, y as u32, z as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

struct Kernels {
    hc_split: CudaFunction,
    hc_mix: CudaFunction,
    hc_combine: CudaFunction,
    head_norm_rope: CudaFunction,
    kv_store: CudaFunction,
    attn_gqa_paged: CudaFunction,
    attn_gate: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    moe_sum: CudaFunction,
}

/// One attention layer's 8-bit KV cache. Pages are added as the text grows.
#[derive(Default)]
struct PagedKv {
    pages: Vec<CudaSlice<u8>>,
    /// The pages' addresses, for the kernels.
    table: Option<CudaSlice<u64>>,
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
    pos: usize,
    context: usize,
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
        ensure!(o.context >= 1 && o.context <= q.indexer_top_k, "the GPU runs contexts of up to {} tokens so far, not {} (longer ones need sparse attention, phase 4 of docs/qwen4-plan.md)", q.indexer_top_k, o.context);
        if let Some(g) = &q.ngram {
            ensure!(g.conv_kernel == 4 && g.size == 3, "the n-gram kernel is written for 4 taps, 3 tokens apart, not {} and {}", g.conv_kernel, g.size);
        }

        let merged = ["blk.0.hc_attn_down_inject.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"];
        ensure!(merged.iter().all(|n| file.header.tensor(n).is_some()), "the GPU reads files with merged matrices only, such as {}; `omni reference` reads this one", merged[0]);

        let mut gpu = Gpu::new(0)?;
        let f = |n: &str| gpu.module.load_function(n).map_err(cuda_err(format!("finding kernel {n}")));
        let k = Kernels {
            hc_split: f("hc_split")?,
            hc_mix: f("hc_mix")?,
            hc_combine: f("hc_combine")?,
            head_norm_rope: f("head_norm_rope")?,
            kv_store: f("kv_store")?,
            attn_gqa_paged: f("attn_gqa_paged")?,
            attn_gate: f("attn_gate")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            moe_sum: f("moe_sum")?,
        };
        let skip = |n: &str| n.contains("_exps.") || n.contains(".indexer.") || n == "token_embd.weight" || n == NGRAM_TABLE;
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

        // Experts get the VRAM that is left once the cache is full.
        let attention = kind(LayerKind::Attention);
        let kv = (attention.len() * o.context.div_ceil(PAGE_TOKENS) * page_bytes(cfg.n_head_kv)) as u64;
        let mut slot = 0;
        for part in ["gate", "up", "down"] {
            let sizes = (0..cfg.n_layers).map(|i| file.header.tensor(&format!("blk.{i}.ffn_{part}_exps.weight")).context("an expert tensor is missing")?.size_bytes());
            slot += sizes.collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(0) / cfg.n_expert as u64;
        }
        gpu.stream.synchronize().map_err(cuda_err("waiting for the weights"))?;
        let (free, total) = gpu.mem_info()?;
        let used = (total - free) as u64;
        let room = o.vram.min(total as u64).saturating_sub(used + kv + SCRATCH);
        let fits = (room / (slot * cfg.n_layers as u64)) as usize;
        let experts = o.experts.unwrap_or(fits).min(cfg.n_expert);
        ensure!(experts >= 1 && experts <= fits.max(1), "{experts} experts per layer don't fit in {:.2} GB of VRAM; there is room for {fits}", o.vram as f64 / 1e9);
        gpu.enable_experts(file, cfg.n_layers, experts, 0, 0)?;
        let recent = q.ngram.as_ref().map_or(vec![], |g| vec![g.eos_token; g.size - 1]);
        let kv = attention.into_iter().map(|i| (i, PagedKv::default())).collect();
        let least_free = gpu.mem_info()?.0.into();
        Ok(Self { gpu, file, cfg, q, k, kv, freqs, ngram, recent, shared_gates, pos: 0, context: o.context, experts_per_layer: experts, profile: o.profile, times: vec![], since: Instant::now(), least_free })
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
        self.kv.values_mut().for_each(|c| *c = PagedKv::default());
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
        let batches = tokens.len().div_ceil(MAX_BATCH);
        for (b, chunk) in tokens.chunks(MAX_BATCH).enumerate() {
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
            if all || b + 1 == batches {
                let keep = if all { chunk.len() } else { 1 };
                let from = (chunk.len() - keep) * self.wide();
                let (h, _) = self.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", &x.slice(from..), keep, false)?;
                // A few rows at a time: one row of scores takes 1 MB.
                for from in (0..keep).step_by(16) {
                    let to = (from + 16).min(keep);
                    let mut part = self.gpu.scratch((to - from) * self.cfg.hidden, "output head input")?;
                    self.gpu.stream.memcpy_dtod(&h.slice(from * self.cfg.hidden..to * self.cfg.hidden), &mut part).map_err(cuda_err("copying the output head's input"))?;
                    out.data.extend(self.fetch(&self.mul("output.weight", &part, to - from)?)?);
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
        ensure!(inputs.len() == self.cfg.n_layers && tokens.len() <= MAX_BATCH, "expected inputs for {} layers and at most {MAX_BATCH} tokens", self.cfg.n_layers);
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

    fn layer(&mut self, i: usize, x: &mut CudaSlice<f32>, n: usize, ngram_rows: &[u64]) -> Result<()> {
        if self.ngram.as_ref().is_some_and(|g| g.cfg.layer == i) {
            self.ngram(x, n, ngram_rows).context("n-gram embedding")?;
            self.lap("n-gram")?;
        }
        let (h, share) = self.mix_block(i, "attn", x, n)?;
        self.lap("hyper-connections")?;
        let y = match self.cfg.layer_kind(i) {
            LayerKind::DeltaNet => self.deltanet(i, &h, n)?,
            LayerKind::Attention => self.attention(i, &h, n)?,
            LayerKind::NextN => bail!("the MTP block is not part of the main pass"),
        };
        self.lap(if self.cfg.layer_kind(i) == LayerKind::Attention { "attention" } else { "DeltaNet" })?;
        self.combine(x, &y, &share, n)?;
        let (h, share) = self.mix_block(i, "ffn", x, n)?;
        self.lap("hyper-connections")?;
        let y = self.experts(i, &h, n)?;
        self.lap("experts")?;
        self.combine(x, &y, &share, n)?;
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
        let mut s = format!(
            "VRAM: {:.2} GB in use, {:.2} GB at most, of {:.2} GB; KV cache {:.1} MB in {} pages",
            gb(total - free),
            gb(total - self.least_free.get()),
            gb(total),
            self.kv.values().flat_map(|c| &c.pages).map(|p| p.len()).sum::<usize>() as f64 / 1e6,
            self.kv.values().map(|c| c.pages.len()).sum::<usize>()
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

    /// W x for `n` tokens.
    fn mul(&self, name: &str, x: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (w, t) = self.gpu.resident(name)?;
        ensure!(x.len() == n * t.cols, "{name} takes {n} x {} values, got {}", t.cols, x.len());
        let mut y = self.gpu.scratch(n * t.rows, name)?;
        for from in (0..n).step_by(t.ty.batch()) {
            let to = (from + t.ty.batch()).min(n);
            self.gpu.launch_any(name, t.ty, &w.slice(..), t.rows, t.cols, &x.slice(from * t.cols..to * t.cols), &mut y.slice_mut(from * t.rows..to * t.rows), to - from)?;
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

    fn mix_block(&self, layer: usize, block: &str, x: &CudaSlice<f32>, n: usize) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let p = format!("blk.{layer}.hc_{block}");
        self.mix(&format!("{p}_norm.weight"), &format!("{p}_down_inject.weight"), &format!("{p}_up.weight"), &x.slice(..), n, true)
    }

    /// Adds a block's output to every stream.
    fn combine(&self, x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, share: &CudaSlice<f32>, n: usize) -> Result<()> {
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

    /// Norms and rotates heads of 256 values that start every `stride` values.
    fn norm_rope(&self, norm: &str, x: &CudaSlice<f32>, heads: usize, stride: usize, n: usize) -> Result<CudaSlice<f32>> {
        ensure!(x.len() == n * heads * stride && stride >= HEAD, "{norm}: {} values for {n} tokens of {heads} heads", x.len());
        let w = self.vector(norm, HEAD)?;
        let mut out = self.gpu.scratch(n * heads * HEAD, norm)?;
        let (heads_i, stride_i, half, pos0, eps) = (heads as i32, stride as i32, self.freqs.len() as i32, self.pos as i32, self.cfg.rms_eps);
        let mut l = self.gpu.stream.launch_builder(&self.k.head_norm_rope);
        l.arg(x).arg(w).arg(&self.freqs).arg(&mut out).arg(&heads_i).arg(&stride_i).arg(&half).arg(&pos0).arg(&eps);
        // SAFETY: x holds n * heads * stride values and w 256 (checked); out n * heads * 256;
        // 2 * half <= 256 (checked in `new`).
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
                let page = s.alloc_zeros::<u8>(page_bytes(self.cfg.n_head_kv)).map_err(cuda_err(format!("adding KV page {} to layer {layer} (out of VRAM?)", kv.pages.len())))?;
                kv.pages.push(page);
            }
            // The kernels run on this stream only, so later work can't pass the pages' setup.
            let ptrs: Vec<u64> = kv.pages.iter().map(|p| p.device_ptr(s).0).collect();
            kv.table = Some(s.clone_htod(&ptrs).map_err(cuda_err("copying the KV page table"))?);
        }
        Ok(())
    }

    fn attention(&mut self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (nh, nkv) = (self.cfg.n_head, self.cfg.n_head_kv);
        self.grow(layer, self.pos + n)?;
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        // attn_q holds, for each head, the query and then its output gate.
        let qg = self.mul(&name("attn_q"), h, n)?;
        let q = self.norm_rope(&name("attn_q_norm"), &qg, nh, 2 * HEAD, n)?;
        let k = self.norm_rope(&name("attn_k_norm"), &self.mul(&name("attn_k"), h, n)?, nkv, HEAD, n)?;
        let v = self.mul(&name("attn_v"), h, n)?;
        ensure!(v.len() == k.len(), "layer {layer}: {} values for {} keys", v.len(), k.len());

        let table = self.kv[&layer].table.as_ref().context("the KV cache has no pages")?;
        let s = &self.gpu.stream;
        let (nh_i, nkv_i, pos0) = (nh as i32, nkv as i32, self.pos as i32);
        let mut l = s.launch_builder(&self.k.kv_store);
        l.arg(&k).arg(&v).arg(table).arg(&nkv_i).arg(&pos0);
        // SAFETY: k and v hold n * nkv * 256 values, and `grow` made pages for
        // every position up to pos + n.
        unsafe { l.launch(grid(nkv, n, 2)) }.map_err(cuda_err("launching kv_store"))?;

        // Few tokens don't fill the GPU, so their range of positions is split.
        let seen = self.pos + n;
        let target = 2 * self.gpu.sms;
        let splits = if nkv * n >= target { 1 } else { target.div_ceil(nkv * n).min(seen.div_ceil(256)).max(1) };
        let per_split = seen.div_ceil(splits).next_multiple_of(32) as i32;
        let mut part_o = self.gpu.scratch(splits * n * nh * HEAD, "attention parts")?;
        let mut part_ml = self.gpu.scratch(splits * n * nh * 2, "attention parts")?;
        let scale = 1.0 / (HEAD as f32).sqrt();
        let mut l = s.launch_builder(&self.k.attn_gqa_paged);
        l.arg(&q).arg(table).arg(&mut part_o).arg(&mut part_ml).arg(&pos0).arg(&nh_i).arg(&nkv_i).arg(&scale).arg(&per_split);
        // SAFETY: q holds n * nh * 256 values; the kernel reads positions below
        // pos + n, which are written, through the page table; the parts hold every
        // (split, token, head), and each KV head has 8 query heads (checked in `new`).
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
    fn ngram(&mut self, x: &mut CudaSlice<f32>, n: usize, rows: &[u64]) -> Result<()> {
        let t0 = Instant::now();
        let g = self.ngram.as_mut().context("the model has no n-gram layer")?;
        let e = g.table.get(rows)?;
        g.wait += t0.elapsed();
        let name = |s: &str| format!("blk.{}.ple_{s}.weight", g.cfg.layer);
        let (key, value, norms, conv) = (name("key"), name("value"), ["key", "query", "conv"].map(|s| name(&format!("norm_{s}"))), name("conv1d"));
        let wide = self.wide();
        let e = self.send(&e.data)?;
        let key = self.norm(&norms[0], &self.mul(&key, &e, n)?.slice(..), n)?;
        let query = self.norm(&norms[1], &x.slice(..), n)?;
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
}

/// Longest text the GPU can run: where dense and sparse attention still agree.
pub fn max_context(file: &GgufFile) -> Result<usize> {
    Ok(ModelConfig::from_header(&file.header)?.qwen4.context("not a Qwen4 model")?.indexer_top_k)
}

fn page_bytes(nkv: usize) -> usize {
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
