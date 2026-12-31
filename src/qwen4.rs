//! Qwen4 (`qwen4exp`): its extra settings, the tensors a file must have, and
//! where each part goes on a machine with a small GPU.
//!
//! `reference` runs the model.

use std::collections::HashSet;

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::config::{LayerKind, ModelConfig};
use crate::gguf::{GgmlType, GgufFile, Header, TensorInfo, Value};
use crate::ops::{quantize_q8_0, row_to_f32};

const ARCH: &str = "qwen4exp";

/// What its vision file calls itself.
pub const PROJECTOR: &str = "qwen3vl_merger";

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    /// Parallel residual streams (hyper-connections).
    pub hc_count: usize,
    /// Width of the hyper-connection bottleneck.
    pub hc_low_rank: usize,
    /// Sparse attention: query heads and head size of the block scorer.
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    /// Tokens each attention layer may read, besides the unfinished block.
    pub indexer_top_k: usize,
    /// Tokens per scored block.
    pub indexer_block: usize,
    /// How the rotary dimensions divide over time, height and width.
    pub rope_sections: Vec<usize>,
    pub ngram: Option<NgramConfig>,
}

/// The n-gram embedding: each token looks up `heads()` rows of a large table.
#[derive(Debug, Clone, PartialEq)]
pub struct NgramConfig {
    /// The layer that adds it (counted from 0).
    pub layer: usize,
    /// Longest n-gram; 3 means the last 2 and the last 3 tokens are hashed.
    pub size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub eos_token: u32,
    pub image_token: Option<u32>,
    /// Values per table row.
    pub row_dim: usize,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_sizes: Vec<u64>,
}

impl NgramConfig {
    /// Table rows each token reads.
    pub fn heads(&self) -> usize {
        (self.size - 1) * self.heads_per_ngram
    }

    /// Table rows the hashes can reach.
    pub fn min_rows(&self) -> u64 {
        self.head_offsets.iter().zip(&self.head_sizes).map(|(o, n)| o + n).max().unwrap_or(0)
    }
}

fn key(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn num(h: &Header, k: &str) -> Result<usize> {
    let k = key(k);
    let v = h.get(&k).with_context(|| format!("{k} missing"))?.as_u64().with_context(|| format!("{k} is not a whole number"))?;
    ensure!((1..=1 << 32).contains(&v), "{k} = {v} is not plausible");
    Ok(v as usize)
}

fn list(h: &Header, k: &str) -> Result<Vec<u64>> {
    let k = key(k);
    h.get(&k)
        .and_then(Value::as_array)
        .with_context(|| format!("{k} missing"))?
        .iter()
        .map(|v| match v {
            Value::Bool(b) => Ok(*b as u64),
            v => v.as_u64().with_context(|| format!("{k} holds {}, not a whole number", v.summary())),
        })
        .collect()
}

impl Qwen4Config {
    /// `cfg` holds the settings shared with the older architectures.
    pub fn from_header(h: &Header, cfg: &ModelConfig) -> Result<Self> {
        ensure!(cfg.is_moe(), "{ARCH} models without experts are not supported");
        ensure!(cfg.n_expert_used >= 1 && cfg.n_expert_used <= cfg.n_expert, "{} of {} experts per token is not possible", cfg.n_expert_used, cfg.n_expert);
        ensure!(cfg.expert_ffn > 0 && cfg.shared_ffn > 0, "the expert sizes are missing");
        ensure!(cfg.n_nextn <= 1, "{} MTP blocks, expected at most 1", cfg.n_nextn);

        let all = cfg.n_layers + cfg.n_nextn;
        let recurrent = list(h, "attention.recurrent_layers")?;
        let ratios = list(h, "attention.compress_ratios")?;
        ensure!(recurrent.len() == all && ratios.len() == all, "the per-layer lists have {} and {} entries for {all} layers", recurrent.len(), ratios.len());
        let mut block = 0;
        for i in 0..all {
            let linear = cfg.layer_kind(i) == LayerKind::DeltaNet;
            ensure!((recurrent[i] != 0) == linear, "layer {i}: attention.recurrent_layers disagrees with full_attention_interval {}", cfg.full_attn_interval);
            ensure!((ratios[i] == 0) == linear, "layer {i}: attention.compress_ratios is {} for a {:?} layer", ratios[i], cfg.layer_kind(i));
            if !linear {
                ensure!(block == 0 || ratios[i] == block, "attention layers use different block sizes ({block} and {})", ratios[i]);
                block = ratios[i];
            }
        }
        let top_k = num(h, "attention.indexer.top_k")?;
        ensure!(block >= 2 && (top_k as u64).is_multiple_of(block), "attention budget {top_k} doesn't divide into blocks of {block}");

        let q = Self {
            hc_count: num(h, "hyper_connection.count")?,
            hc_low_rank: num(h, "hyper_connection.low_rank")?,
            indexer_heads: num(h, "attention.indexer.head_count")?,
            indexer_head_dim: num(h, "attention.indexer.key_length")?,
            indexer_top_k: top_k,
            indexer_block: block as usize,
            rope_sections: list(h, "rope.dimension_sections")?.into_iter().map(|v| v as usize).collect(),
            ngram: if h.get(&key("ple.layers")).is_some() { Some(Self::ngram(h, cfg)?) } else { None },
        };
        ensure!(q.hc_count >= 2, "{} residual stream, expected at least 2", q.hc_count);
        ensure!(2 * q.rope_sections.iter().sum::<usize>() == cfg.rope_dims, "RoPE sections {:?} don't add up to {} dimensions", q.rope_sections, cfg.rope_dims);
        Ok(q)
    }

    fn ngram(h: &Header, cfg: &ModelConfig) -> Result<NgramConfig> {
        let layers = list(h, "ple.layers")?;
        let [layer] = layers[..] else { bail!("the n-gram embedding is on layers {layers:?}, only one is supported") };
        let n = NgramConfig {
            layer: layer as usize,
            size: num(h, "ple.ngram_size")?,
            heads_per_ngram: num(h, "ple.heads_per_ngram")?,
            conv_kernel: num(h, "ple.conv_kernel")?,
            eos_token: num(h, "ple.eos_token_id")? as u32,
            image_token: h.get(&key("ple.image_token_id")).and_then(Value::as_u64).map(|v| v as u32),
            row_dim: num(h, "embedding_length_per_layer_input")?,
            multipliers: list(h, "ple.layer_multipliers")?,
            head_offsets: list(h, "ple.head_offsets")?,
            head_sizes: list(h, "ple.head_vocab_sizes")?,
        };
        ensure!(n.layer < cfg.n_layers && cfg.layer_kind(n.layer) == LayerKind::DeltaNet, "the n-gram embedding is on layer {}, which is not a DeltaNet layer", n.layer);
        ensure!((2..=8).contains(&n.size) && n.heads_per_ngram <= 64, "n-grams of {} tokens with {} hashes are not plausible", n.size, n.heads_per_ngram);
        ensure!(n.heads() * n.row_dim == cfg.hidden, "{} rows of {} values don't fill the hidden size {}", n.heads(), n.row_dim, cfg.hidden);
        ensure!(n.multipliers.len() == n.size, "{} hash multipliers for n-grams of {} tokens", n.multipliers.len(), n.size);
        ensure!(n.head_offsets.len() == n.heads() && n.head_sizes.len() == n.heads(), "{} offsets and {} sizes for {} hashes", n.head_offsets.len(), n.head_sizes.len(), n.heads());
        // Each hash owns its own rows. An overlap means the numbers were damaged,
        // for example rounded by a converter.
        let mut ranges: Vec<(u64, u64)> = n.head_offsets.iter().copied().zip(n.head_sizes.iter().copied()).collect();
        ranges.sort_unstable();
        let mut end = 0;
        for (o, len) in ranges {
            ensure!(len > 0 && o >= end && len < 1 << 31 && o < 1 << 31, "the n-gram hash ranges are damaged (rows {o} + {len} after row {end})");
            end = o + len;
        }
        Ok(n)
    }
}

/// Where a tensor's data belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// Read by every token: always in VRAM.
    Gpu,
    /// Routed experts: the busiest in VRAM, the rest in RAM.
    Expert,
    /// One row per token: in RAM.
    Ram,
    /// A few rows per token out of gigabytes: read from the disk.
    Disk,
}

/// A tensor the model needs, with its dims in ggml order.
pub(crate) struct Need {
    pub(crate) names: Vec<String>,
    /// One shape per name. Several names mean "the first alone, or all others".
    pub(crate) dims: Vec<Vec<u64>>,
    pub(crate) place: Place,
}

pub(crate) fn needs(cfg: &ModelConfig, q: &Qwen4Config) -> Vec<Need> {
    let u = |v: usize| v as u64;
    let (hidden, vocab, hc, low) = (u(cfg.hidden), u(cfg.vocab), u(q.hc_count), u(q.hc_low_rank));
    let wide = hidden * hc;
    let mut out = Vec::new();
    let mut one = |name: String, dims: &[u64], place| out.push(Need { names: vec![name], dims: vec![dims.to_vec()], place });

    one("token_embd.weight".into(), &[hidden, vocab], Place::Ram);
    one("output.weight".into(), &[hidden, vocab], Place::Gpu);
    one("output_hc_norm.weight".into(), &[wide], Place::Gpu);
    one("output_hc_down.weight".into(), &[wide, low], Place::Gpu);
    one("output_hc_up.weight".into(), &[low, wide], Place::Gpu);

    let (key_dim, value_dim) = (u(cfg.ssm_state * cfg.ssm_groups), u(cfg.ssm_state * cfg.ssm_dt_rank));
    let (conv, vh) = (2 * key_dim + value_dim, u(cfg.ssm_dt_rank));
    let (qd, kd, vd) = (u(cfg.n_head * cfg.head_dim), u(cfg.n_head_kv * cfg.head_dim), u(cfg.n_head_kv * cfg.value_dim));
    let (n_exp, ff, sh) = (u(cfg.n_expert), u(cfg.expert_ffn), u(cfg.shared_ffn));
    let mut merged = Vec::new();
    for i in 0..cfg.n_layers + cfg.n_nextn {
        let n = |s: &str| format!("blk.{i}.{s}");
        let mut both = |m: &str, a: &str, b: &str, cols: u64, ra: u64, rb: u64| {
            merged.push(Need { names: vec![n(m), n(a), n(b)], dims: vec![vec![cols, ra + rb], vec![cols, ra], vec![cols, rb]], place: Place::Gpu });
        };
        both("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", wide, low, hc);
        both("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", wide, low, hc);
        let kind = cfg.layer_kind(i);
        if kind == LayerKind::DeltaNet {
            both("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", hidden, conv, value_dim);
            both("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", hidden, vh, vh);
        }
        let mut gpu = |s: &str, dims: &[u64]| one(n(s), dims, Place::Gpu);
        for m in ["attn", "ffn"] {
            gpu(&format!("hc_{m}_norm.weight"), &[wide]);
            gpu(&format!("hc_{m}_up.weight"), &[low, wide]);
        }
        if kind == LayerKind::DeltaNet {
            gpu("ssm_conv1d.weight", &[u(cfg.ssm_conv_kernel), conv]);
            gpu("ssm_dt.bias", &[vh]);
            gpu("ssm_a", &[vh]);
            gpu("ssm_norm.weight", &[u(cfg.ssm_state)]);
            gpu("ssm_out.weight", &[value_dim, hidden]);
        } else {
            gpu("attn_q.weight", &[hidden, 2 * qd]);
            gpu("attn_k.weight", &[hidden, kd]);
            gpu("attn_v.weight", &[hidden, vd]);
            gpu("attn_output.weight", &[qd, hidden]);
            gpu("attn_q_norm.weight", &[u(cfg.head_dim)]);
            gpu("attn_k_norm.weight", &[u(cfg.head_dim)]);
            let d = u(q.indexer_head_dim);
            gpu("indexer.q_proj.weight", &[hidden, u(q.indexer_heads) * d]);
            gpu("indexer.k_proj.weight", &[hidden, d]);
            gpu("indexer.q_norm.weight", &[d]);
            gpu("indexer.k_norm.weight", &[d]);
        }
        if let Some(g) = q.ngram.as_ref().filter(|g| g.layer == i) {
            gpu("ple_key.weight", &[hidden, wide]);
            gpu("ple_value.weight", &[hidden, hidden]);
            for m in ["key", "query", "conv"] {
                gpu(&format!("ple_norm_{m}.weight"), &[wide]);
            }
            gpu("ple_conv1d.weight", &[u(g.conv_kernel), wide]);
        }
        gpu("ffn_gate_inp.weight", &[hidden, n_exp]);
        gpu("ffn_gate_inp_shexp.weight", &[hidden]);
        gpu("ffn_gate_shexp.weight", &[hidden, sh]);
        gpu("ffn_up_shexp.weight", &[hidden, sh]);
        gpu("ffn_down_shexp.weight", &[sh, hidden]);
        if kind == LayerKind::NextN {
            gpu("nextn.eh_proj.weight", &[2 * hidden, hidden]);
            gpu("nextn.enorm.weight", &[hidden]);
            gpu("nextn.hnorm.weight", &[wide]);
            gpu("nextn.hc_head_norm.weight", &[wide]);
            gpu("nextn.hc_head_down.weight", &[wide, low]);
            gpu("nextn.hc_head_up.weight", &[low, wide]);
        }
        one(n("ffn_gate_exps.weight"), &[hidden, ff, n_exp], Place::Expert);
        one(n("ffn_up_exps.weight"), &[hidden, ff, n_exp], Place::Expert);
        one(n("ffn_down_exps.weight"), &[ff, hidden, n_exp], Place::Expert);
    }
    out.append(&mut merged);
    out
}

/// Sizes of 1 don't count: [4, 8192] and [4, 1, 8192] hold the same matrix, and
/// a [2048, 4] norm is stored flat as [8192].
fn same_shape(have: &[u64], want: &[u64]) -> bool {
    let squeeze = |d: &[u64]| d.iter().copied().filter(|&v| v != 1).collect::<Vec<_>>();
    squeeze(have) == squeeze(want) || (want.len() == 1 && have.iter().product::<u64>() == want[0])
}

/// The model's tensors, checked and sorted by where they belong.
#[derive(Debug)]
pub struct Tensors<'a> {
    pub placed: Vec<(Place, &'a TensorInfo)>,
    /// Tensors in the file that this engine doesn't know.
    pub unknown: Vec<&'a str>,
}

/// Checks that every tensor the model needs is there, with the right shape and
/// a format whose size is known. Reports all problems at once.
pub fn check_tensors<'a>(h: &'a Header, cfg: &ModelConfig, q: &Qwen4Config) -> Result<Tensors<'a>> {
    let (mut needs, mut problems) = (needs(cfg, q), vec![]);
    if let Some(g) = &q.ngram {
        let name = "per_layer_token_embd.weight";
        match h.tensor(name).map(|t| t.rows()) {
            Some(rows) if rows < g.min_rows() => problems.push(format!("{name} has {rows} rows, but the hashes reach row {}", g.min_rows())),
            rows => needs.push(Need { names: vec![name.into()], dims: vec![vec![g.row_dim as u64, rows.unwrap_or(0)]], place: Place::Disk }),
        }
    }
    check_needs(h, needs, problems)
}

/// Finds the tensors in `needs`. `problems` are ones the caller already knows.
pub(crate) fn check_needs<'a>(h: &'a Header, needs: Vec<Need>, mut problems: Vec<String>) -> Result<Tensors<'a>> {
    let by_name: std::collections::HashMap<&str, &TensorInfo> = h.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let (mut placed, mut used) = (Vec::new(), HashSet::new());
    let mut take = |name: &str, dims: &[u64], place: Place, problems: &mut Vec<String>| {
        let Some(&t) = by_name.get(name) else { return problems.push(format!("{name} is missing")) };
        used.insert(t.name.as_str());
        if !same_shape(&t.dims, dims) {
            problems.push(format!("{name} has shape {:?}, expected {dims:?}", t.dims));
        } else if let Err(e) = t.size_bytes() {
            problems.push(format!("{e:#}"));
        } else {
            placed.push((place, t));
        }
    };
    for n in needs {
        // The merged tensor alone, or its separate halves.
        let halves = n.names.len() > 1 && !by_name.contains_key(n.names[0].as_str()) && by_name.contains_key(n.names[1].as_str());
        let range = if halves { 1..n.names.len() } else { 0..1 };
        for i in range {
            take(&n.names[i], &n.dims[i], n.place, &mut problems);
        }
    }
    if !problems.is_empty() {
        const SHOWN: usize = 8;
        let more = problems.len().saturating_sub(SHOWN);
        let mut s = problems.iter().take(SHOWN).map(|p| format!("\n  {p}")).collect::<String>();
        if more > 0 {
            s += &format!("\n  and {more} more");
        }
        bail!("this file can't be used ({} problems):{s}", problems.len());
    }
    let unknown = h.tensors.iter().map(|t| t.name.as_str()).filter(|n| !used.contains(n)).collect();
    Ok(Tensors { placed, unknown })
}

/// Checks that `h` holds an MTP block for the model with settings `cfg`.
pub fn check_mtp(h: &Header, cfg: &ModelConfig, q: &Qwen4Config) -> Result<()> {
    let m = ModelConfig::from_header(h)?;
    let mq = m.qwen4.clone().context("the file with the MTP block isn't for a Qwen4 model")?;
    ensure!(m.n_nextn == 1, "the file has no MTP block");
    let sizes = |c: &ModelConfig, q: &Qwen4Config| {
        let a = [c.n_layers, c.hidden, c.n_head, c.n_head_kv, c.head_dim, c.value_dim, c.rope_dims, c.n_expert, c.n_expert_used, c.expert_ffn, c.shared_ffn];
        let b = [q.hc_count, q.hc_low_rank, q.indexer_heads, q.indexer_head_dim, q.indexer_top_k, q.indexer_block];
        (a, b, c.rope_base.to_bits())
    };
    ensure!(sizes(&m, &mq) == sizes(cfg, q), "the MTP block is for a model of another size");
    let prefix = format!("blk.{}.", cfg.n_layers);
    for n in needs(&m, &mq).iter().filter(|n| n.names[0].starts_with(&prefix)) {
        let t = h.tensor(&n.names[0]).with_context(|| format!("the MTP block's {} is missing", n.names[0]))?;
        ensure!(same_shape(&t.dims, &n.dims[0]), "{} has shape {:?}, expected {:?}", t.name, t.dims, n.dims[0]);
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct MemoryOptions {
    pub vram_budget: u64,
    pub ram_budget: u64,
    pub context: usize,
    /// Keep attention keys and values in 8 bits, not 16.
    pub kv8: bool,
}

/// VRAM for scratch buffers and CUDA's own use.
pub const VRAM_RESERVE: u64 = 300_000_000;
/// RAM for the program itself: tokenizer, pinned buffers, thread stacks.
pub const RAM_RESERVE: u64 = 300_000_000;

#[derive(Debug, Clone)]
pub struct MemoryPlan {
    /// Weights every token reads, as stored in VRAM.
    pub dense: u64,
    /// The part of `dense` that hyper-connections take.
    pub hyper: u64,
    pub kv: u64,
    /// DeltaNet states and the n-gram convolution's history.
    pub state: u64,
    /// One expert in every layer.
    pub expert_round: u64,
    pub n_expert: usize,
    pub experts_on_gpu: usize,
    /// All experts of all layers.
    pub experts: u64,
    pub embed: u64,
    pub ngram: u64,
    pub ngram_read_per_token: u64,
    pub vram: u64,
    pub ram: u64,
    pub fits_vram: bool,
    pub fits_ram: bool,
}

/// BF16 matrices are stored as Q8_0 in VRAM, which reuses the Q8_0 kernels.
/// Other formats are kept.
fn becomes_q8_0(t: &TensorInfo) -> bool {
    t.ty == GgmlType::BF16 && t.dims.len() == 2 && t.cols().is_multiple_of(32)
}

/// Bytes a tensor takes in VRAM.
fn vram_bytes(t: &TensorInfo) -> Result<u64> {
    if becomes_q8_0(t) {
        return Ok(t.n_elements() / 32 * 34);
    }
    t.size_bytes()
}

/// The matrix rounded to Q8_0, if it is one of those stored that way.
pub(crate) fn bf16_to_q8_0(file: &GgufFile, name: &str) -> Result<Option<Vec<u8>>> {
    let (t, d) = file.tensor_data(name)?;
    if !becomes_q8_0(t) {
        return Ok(None);
    }
    let cols = t.cols() as usize;
    let mut out = vec![0; vram_bytes(t)? as usize];
    out.par_chunks_mut(cols / 32 * 34).enumerate().try_for_each(|(r, o)| {
        let mut row = vec![0.0; cols];
        row_to_f32(t.ty, d, cols, r, &mut row)?;
        o.copy_from_slice(&quantize_q8_0(&row));
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(Some(out))
}

/// The n-gram table rows of each token.
pub(crate) fn ngram_rows(g: &NgramConfig, recent: &[u32], tokens: &[u32]) -> Vec<u64> {
    let all: Vec<u32> = recent.iter().chain(tokens).copied().collect();
    let mut rows = Vec::with_capacity(tokens.len() * g.heads());
    for i in recent.len()..all.len() {
        // A token before the last end-of-text token counts as end-of-text.
        let back = |n: usize| if all[i - n..i].contains(&g.eos_token) { g.eos_token } else { all[i - n] };
        for size in 2..=g.size {
            let hash = (0..size).fold(0u64, |h, n| h ^ (back(n) as u64).wrapping_mul(g.multipliers[n]));
            let first = (size - 2) * g.heads_per_ngram;
            rows.extend((first..first + g.heads_per_ngram).map(|h| hash % g.head_sizes[h] + g.head_offsets[h]));
        }
    }
    rows
}

pub fn plan_memory(h: &Header, cfg: &ModelConfig, q: &Qwen4Config, o: &MemoryOptions) -> Result<MemoryPlan> {
    let tensors = check_tensors(h, cfg, q)?;
    let (mut dense, mut hyper, mut experts, mut embed, mut ngram) = (0, 0, 0, 0, 0);
    for (place, t) in &tensors.placed {
        match place {
            Place::Gpu => {
                let b = vram_bytes(t)?;
                dense += b;
                if t.name.contains("hc_") {
                    hyper += b;
                }
            }
            Place::Expert => experts += t.size_bytes()?,
            Place::Ram => embed += t.size_bytes()?,
            Place::Disk => ngram += t.size_bytes()?,
        }
    }
    let count = |k| (0..cfg.n_layers + cfg.n_nextn).filter(|&i| cfg.layer_kind(i) == k).count() as u64;
    let attn = count(LayerKind::Attention) + count(LayerKind::NextN);
    // 8-bit entries hold 32 values and an f16 scale in 34 bytes, against 64.
    let kv_token = if o.kv8 { cfg.kv_bytes_per_token() * 34 / 64 } else { cfg.kv_bytes_per_token() };
    // One averaged f16 key per finished block; raw keys are needed only until then.
    let index_block = 2 * q.indexer_head_dim as u64;
    let ctx = o.context as u64;
    let kv = attn * (kv_token * ctx + index_block * ctx.div_ceil(q.indexer_block as u64));
    let history = q.ngram.as_ref().map_or(0, |g| ((g.conv_kernel - 1) * g.size * cfg.hidden * q.hc_count * 4) as u64);
    let state = count(LayerKind::DeltaNet) * cfg.deltanet_state_bytes() + history;

    let expert_round = experts / cfg.n_expert as u64;
    let fixed = dense + kv + state + VRAM_RESERVE;
    let experts_on_gpu = ((o.vram_budget.saturating_sub(fixed) / expert_round) as usize).min(cfg.n_expert);
    let vram = fixed + experts_on_gpu as u64 * expert_round;
    let ram = embed + (cfg.n_expert - experts_on_gpu) as u64 * expert_round + RAM_RESERVE;
    let ngram_read_per_token = match (&q.ngram, h.tensor("per_layer_token_embd.weight")) {
        (Some(g), Some(t)) => ngram / t.rows() * g.heads() as u64,
        _ => 0,
    };
    Ok(MemoryPlan {
        dense,
        hyper,
        kv,
        state,
        expert_round,
        n_expert: cfg.n_expert,
        experts_on_gpu,
        experts,
        embed,
        ngram,
        ngram_read_per_token,
        vram,
        ram,
        // Every token's experts must be able to be in VRAM at once.
        fits_vram: vram <= o.vram_budget && experts_on_gpu >= cfg.n_expert_used,
        fits_ram: ram <= o.ram_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settings of Qwen4-35B-A3B, as its Q4_K_M file stores them, and all
    /// tensors the model needs (Q8_0 and f32, experts in Q4_K).
    fn header() -> Header {
        let mut m = std::collections::BTreeMap::new();
        let mut set = |k: &str, v: Value| m.insert(if k.starts_with("general") { k.to_string() } else { key(k) }, v);
        set("general.architecture", Value::Str(ARCH.into()));
        for (k, v) in [
            ("block_count", 40),
            ("context_length", 1 << 20),
            ("embedding_length", 2048),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("full_attention_interval", 4),
            ("rope.dimension_count", 64),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248044),
            ("embedding_length_per_layer_input", 128),
        ] {
            set(k, Value::U32(v));
        }
        set("rope.freq_base", Value::F32(1e7));
        set("attention.layer_norm_rms_epsilon", Value::F32(1e-6));
        let nums = |v: Vec<u64>| Value::Array(v.into_iter().map(Value::U64).collect());
        set("attention.recurrent_layers", Value::Array((1..=40).map(|i| Value::Bool(i % 4 != 0)).collect()));
        set("attention.compress_ratios", nums((1..=40).map(|i| if i % 4 == 0 { 4 } else { 0 }).collect()));
        set("rope.dimension_sections", nums(vec![11, 11, 10, 0]));
        set("ple.layers", nums(vec![1]));
        set("ple.layer_multipliers", nums(vec![23703573157769, 20109073645365, 8052911324071]));
        set("ple.head_offsets", nums((0..16).map(|i| i * 10_000_300).collect()));
        set("ple.head_vocab_sizes", nums(vec![10_000_300; 16]));

        let t = |name: &str, dims: Vec<u64>, ty| TensorInfo { name: name.into(), dims, ty, offset: 0, part: 0 };
        let mut h = Header { version: 3, metadata: m, tensors: vec![t("token_embd.weight", vec![2048, 248320], GgmlType::Q8_0)], data_offsets: vec![0] };
        let cfg = ModelConfig::from_header(&h).unwrap();
        let q = cfg.qwen4.clone().unwrap();
        h.tensors.clear();
        for n in needs(&cfg, &q) {
            let ty = match n.place {
                Place::Expert => GgmlType::Q4K,
                _ if n.dims[0].len() == 1 || n.dims[0][0] % 32 != 0 => GgmlType::F32,
                _ => GgmlType::Q8_0,
            };
            h.tensors.push(t(&n.names[0], n.dims[0].clone(), ty));
        }
        h.tensors.push(t("per_layer_token_embd.weight", vec![128, 160_004_800], GgmlType::IQ4NL));
        h
    }

    fn settings(h: &Header) -> Result<(ModelConfig, Qwen4Config)> {
        let c = ModelConfig::from_header(h)?;
        let q = c.qwen4.clone().context("no qwen4 settings")?;
        Ok((c, q))
    }

    fn options(ctx: usize) -> MemoryOptions {
        MemoryOptions { vram_budget: 8_200_000_000, ram_budget: 18_000_000_000, context: ctx, kv8: false }
    }

    #[test]
    fn reads_settings_and_accepts_a_complete_file() {
        let h = header();
        let (c, q) = settings(&h).unwrap();
        assert_eq!((q.hc_count, q.hc_low_rank, q.indexer_block, q.indexer_top_k), (4, 256, 4, 2048));
        let g = q.ngram.as_ref().unwrap();
        assert_eq!((g.layer, g.heads(), g.min_rows()), (1, 16, 160_004_800));
        let t = check_tensors(&h, &c, &q).unwrap();
        assert_eq!(t.placed.len(), h.tensors.len());
        assert!(t.unknown.is_empty());
    }

    #[test]
    fn damaged_settings_are_errors() {
        for (k, v, want) in [
            ("hyper_connection.count", None, "hyper_connection.count missing"),
            ("hyper_connection.count", Some(Value::U32(1)), "at least 2"),
            ("attention.indexer.top_k", Some(Value::U32(2047)), "doesn't divide"),
            ("full_attention_interval", Some(Value::U32(5)), "disagrees"),
            ("full_attention_interval", Some(Value::U32(0)), "full_attention_interval"),
            ("ple.layers", Some(Value::Array(vec![Value::U32(3)])), "not a DeltaNet layer"),
            ("ple.ngram_size", Some(Value::U32(0)), "not plausible"),
            ("ple.head_offsets", Some(Value::Array(vec![Value::U64(5); 16])), "damaged"),
            ("ple.layer_multipliers", Some(Value::Array(vec![Value::F32(2.4e13); 3])), "not a whole number"),
            ("nextn_predict_layers", Some(Value::U32(99)), "nextn_predict_layers"),
        ] {
            let mut h = header();
            match v {
                Some(v) => h.metadata.insert(key(k), v),
                None => h.metadata.remove(&key(k)),
            };
            let e = format!("{:#}", settings(&h).err().unwrap_or_else(|| panic!("{k} was accepted")));
            assert!(e.contains(want), "{k}: {e}");
        }
    }

    #[test]
    fn damaged_tensors_are_errors() {
        let (c, q) = settings(&header()).unwrap();
        let problem = |f: &dyn Fn(&mut Header)| {
            let mut h = header();
            f(&mut h);
            format!("{:#}", check_tensors(&h, &c, &q).unwrap_err())
        };
        let at = |h: &Header, n: &str| h.tensors.iter().position(|t| t.name == n).unwrap();
        let e = problem(&|h| drop(h.tensors.remove(at(h, "blk.7.indexer.k_proj.weight"))));
        assert!(e.contains("blk.7.indexer.k_proj.weight is missing"), "{e}");
        let e = problem(&|h| {
            let i = at(h, "blk.0.attn_qkv_gate.weight");
            h.tensors[i].dims.reverse();
        });
        assert!(e.contains("has shape [12288, 2048], expected [2048, 12288]"), "{e}");
        let e = problem(&|h| {
            let i = at(h, "blk.2.ffn_up_exps.weight");
            h.tensors[i].ty = GgmlType::Other(23);
        });
        assert!(e.contains("unsupported tensor type"), "{e}");
        let e = problem(&|h| {
            let i = at(h, "per_layer_token_embd.weight");
            h.tensors[i].dims[1] = 1000;
        });
        assert!(e.contains("1000 rows"), "{e}");
        let e = problem(&|h| h.tensors.clear());
        assert!(e.contains("more"), "{e}");
    }

    #[test]
    fn separate_halves_replace_a_merged_tensor() {
        let mut h = header();
        let (c, q) = settings(&h).unwrap();
        let i = h.tensors.iter().position(|t| t.name == "blk.0.ssm_beta_alpha.weight").unwrap();
        let mut t = h.tensors.remove(i);
        t.dims = vec![2048, 32];
        for n in ["ssm_beta", "ssm_alpha"] {
            t.name = format!("blk.0.{n}.weight");
            h.tensors.push(t.clone());
        }
        assert!(check_tensors(&h, &c, &q).unwrap().unknown.is_empty());
        h.tensors.pop();
        assert!(format!("{:#}", check_tensors(&h, &c, &q).unwrap_err()).contains("blk.0.ssm_alpha.weight is missing"));
    }

    #[test]
    fn plan_accounts_for_every_expert_and_respects_budgets() {
        let h = header();
        let (c, q) = settings(&h).unwrap();
        let p = plan_memory(&h, &c, &q, &options(32768)).unwrap();
        // 3 matrices of 512 x 2048 in Q4_K, 40 layers.
        assert_eq!(p.expert_round, 40 * 3 * 512 * 2048 / 256 * 144);
        assert_eq!(p.experts, p.expert_round * 256);
        assert!(p.fits_vram && p.fits_ram && p.vram <= 8_200_000_000);
        // One more expert per layer would not fit.
        assert!(p.vram + p.expert_round > 8_200_000_000);
        // 10 layers: 2048 bytes of KV per token, 256 bytes of index per 4 tokens.
        assert_eq!(p.kv, 10 * (2048 * 32768 + 256 * 8192));
        assert_eq!(p.ngram_read_per_token, 16 * 72);

        let long = plan_memory(&h, &c, &q, &options(131072)).unwrap();
        assert!(long.experts_on_gpu < p.experts_on_gpu && long.ram > p.ram);
        let small = MemoryOptions { vram_budget: 1_000_000_000, ram_budget: 8_000_000_000, ..options(8192) };
        let small = plan_memory(&h, &c, &q, &small).unwrap();
        assert!(!small.fits_vram && !small.fits_ram && small.experts_on_gpu == 0);
    }
}
