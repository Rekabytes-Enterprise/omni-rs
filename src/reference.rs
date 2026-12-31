//! Qwen4 on the CPU, written to be right rather than fast. The GPU kernels are
//! checked against this.
//!
//! The maths follows Qwen's published model code: Hugging Face transformers,
//! `models/qwen4_moe/modeling_qwen4_moe.py`. `tests/qwen4_reference.rs` compares
//! the two on a small random model.
//!
//! Weights are expanded to f32 and nothing else is rounded: inputs are not
//! quantized (the fast CPU kernels do that), and the KV cache is f32.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::config::{LayerKind, ModelConfig};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::ops::{l2norm_sq, rmsnorm, row_to_f32, sigmoid, silu, softmax, softplus, swiglu};
use crate::qwen4::{bf16_to_q8_0, check_tensors, ngram_rows, NgramConfig, Qwen4Config};

/// One row of `dim` values per token.
#[derive(Clone, Debug)]
pub struct Rows {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Rows {
    pub(crate) fn zeros(n: usize, dim: usize) -> Self {
        Self { dim, data: vec![0.0; n * dim] }
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn row(&self, t: usize) -> &[f32] {
        &self.data[t * self.dim..(t + 1) * self.dim]
    }

    /// The last token's row alone.
    pub fn last(&self) -> Rows {
        Rows { dim: self.dim, data: self.data[self.data.len() - self.dim..].to_vec() }
    }

    pub(crate) fn row_mut(&mut self, t: usize) -> &mut [f32] {
        &mut self.data[t * self.dim..(t + 1) * self.dim]
    }

    /// Columns `0..at` and `at..dim`.
    fn split(&self, at: usize) -> (Rows, Rows) {
        let (mut a, mut b) = (Rows { dim: at, data: Vec::new() }, Rows { dim: self.dim - at, data: Vec::new() });
        for r in self.data.chunks_exact(self.dim) {
            a.data.extend_from_slice(&r[..at]);
            b.data.extend_from_slice(&r[at..]);
        }
        (a, b)
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0.0f32; LANES];
    let (ca, cb) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Rounds values to whole steps of max|x| / 127, a step stored in 16 bits.
fn round_to_8_bits(x: &mut [f32]) {
    let step = half::f16::from_f32(x.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0).to_f32();
    if step == 0.0 {
        return x.fill(0.0);
    }
    x.iter_mut().for_each(|v| *v = (*v * (1.0 / step)).round().clamp(-127.0, 127.0) * step);
}

#[derive(Clone)]
pub(crate) enum LayerState {
    /// `s`: a key x value matrix per value head. `conv`: the last inputs of the
    /// convolution, oldest first.
    DeltaNet { s: Vec<f32>, conv: Vec<f32> },
    /// `index`: one key per finished block. `open`: the raw index keys of the
    /// block still being filled.
    Attention { k: Vec<f32>, v: Vec<f32>, index: Vec<f32>, open: Vec<f32> },
}

/// What the model remembers of a conversation.
#[derive(Clone)]
pub struct State {
    pub pos: usize,
    pub(crate) layers: Vec<LayerState>,
    /// The last tokens, as many as the longest n-gram looks back.
    recent: Vec<u32>,
    /// Past inputs of the n-gram convolution, oldest first.
    ngram_conv: Vec<f32>,
}

/// A model file's tensors, expanded to f32 when they are used.
pub struct Weights<'a> {
    pub file: &'a GgufFile,
    /// Norm weights and other vectors, read once.
    vectors: Mutex<HashMap<String, Vec<f32>>>,
    /// BF16 matrices rounded to Q8_0, when asked to round as the GPU does.
    rounded: HashMap<String, Vec<u8>>,
}

impl<'a> Weights<'a> {
    pub fn new(file: &'a GgufFile) -> Self {
        Self { file, vectors: Mutex::default(), rounded: HashMap::new() }
    }

    /// A tensor's shape, format and data, after any rounding.
    fn data(&self, name: &str) -> Result<(&TensorInfo, GgmlType, &[u8])> {
        let (t, d) = self.file.tensor_data(name)?;
        Ok(self.rounded.get(name).map_or((t, t.ty, d), |b| (t, GgmlType::Q8_0, b)))
    }

    pub(crate) fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let mut cache = self.vectors.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = cache.get(name) {
            return Ok(v.clone());
        }
        let (t, d) = self.file.tensor_data(name)?;
        let mut out = vec![0.0; t.n_elements() as usize];
        row_to_f32(t.ty, d, out.len(), 0, &mut out).with_context(|| format!("reading {name}"))?;
        cache.insert(name.to_string(), out.clone());
        Ok(out)
    }

    /// One matrix row per token, by row number.
    pub(crate) fn lookup(&self, name: &str, rows: &[u64]) -> Result<Rows> {
        let (t, d) = self.file.tensor_data(name)?;
        let mut out = Rows::zeros(rows.len(), t.cols() as usize);
        for (i, &r) in rows.iter().enumerate() {
            ensure!(r < t.rows(), "{name} has {} rows, no row {r}", t.rows());
            row_to_f32(t.ty, d, t.cols() as usize, r as usize, out.row_mut(i))?;
        }
        Ok(out)
    }

    pub(crate) fn mul(&self, name: &str, x: &Rows) -> Result<Rows> {
        self.mul_slice(name, 0, x)
    }

    /// W x for every token. `slice` picks one expert of a stacked tensor.
    pub(crate) fn mul_slice(&self, name: &str, slice: usize, x: &Rows) -> Result<Rows> {
        let (t, ty, d) = self.data(name)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims.get(1).map_or(1, |&r| r as usize);
        let slices = t.dims.get(2).map_or(1, |&n| n as usize);
        ensure!(x.dim == cols, "{name} takes {cols} values, got {}", x.dim);
        ensure!(slice < slices, "{name} has {slices} slices, no slice {slice}");
        let n = x.len();
        // By matrix row first, so each row is expanded once for all tokens.
        let mut by_row = vec![0.0f32; rows * n];
        by_row.par_chunks_mut(n).enumerate().try_for_each_init(
            || vec![0.0f32; cols],
            |w, (r, out)| {
                row_to_f32(ty, d, cols, slice * rows + r, w)?;
                out.iter_mut().enumerate().for_each(|(i, o)| *o = dot(w, x.row(i)));
                Ok::<_, anyhow::Error>(())
            },
        )?;
        let mut out = Rows::zeros(n, rows);
        for (r, vals) in by_row.chunks_exact(n).enumerate() {
            vals.iter().enumerate().for_each(|(i, v)| out.data[i * rows + r] = *v);
        }
        Ok(out)
    }
}

pub struct Reference<'a> {
    weights: Weights<'a>,
    pub cfg: ModelConfig,
    q: Qwen4Config,
    /// Round cached keys and values to 8 bits.
    kv8: bool,
    /// Pictures in the text, and what the model reads for each of their tokens.
    pub(crate) pictures: Vec<(crate::image::Spot, Rows)>,
}

impl<'a> std::ops::Deref for Reference<'a> {
    type Target = Weights<'a>;

    fn deref(&self) -> &Weights<'a> {
        &self.weights
    }
}

impl<'a> Reference<'a> {
    pub fn new(file: &'a GgufFile) -> Result<Self> {
        let cfg = ModelConfig::from_header(&file.header)?;
        let q = cfg.qwen4.clone().with_context(|| format!("the CPU reference runs Qwen4 only, not {:?}", cfg.arch))?;
        check_tensors(&file.header, &cfg, &q)?;
        ensure!(cfg.ssm_inner == cfg.ssm_dt_rank * cfg.ssm_state, "DeltaNet value size {} is not {} heads of {}", cfg.ssm_inner, cfg.ssm_dt_rank, cfg.ssm_state);
        ensure!(cfg.ssm_dt_rank.is_multiple_of(cfg.ssm_groups), "{} value heads can't share {} key heads", cfg.ssm_dt_rank, cfg.ssm_groups);
        ensure!(cfg.n_head.is_multiple_of(cfg.n_head_kv), "{} query heads can't share {} KV heads", cfg.n_head, cfg.n_head_kv);
        ensure!(cfg.value_dim == cfg.head_dim, "value heads of {} and key heads of {} are not supported", cfg.value_dim, cfg.head_dim);
        ensure!(cfg.rope_dims.is_multiple_of(2) && cfg.rope_dims <= cfg.head_dim.min(q.indexer_head_dim), "RoPE over {} dims doesn't fit the heads", cfg.rope_dims);
        ensure!(cfg.ssm_conv_kernel >= 2, "a convolution over {} token is not supported", cfg.ssm_conv_kernel);
        Ok(Self { weights: Weights::new(file), cfg, q, kv8: false, pictures: vec![] })
    }

    /// Rounds what the GPU rounds: BF16 matrices to Q8_0, and cached keys and
    /// values to 8 bits.
    pub fn round_like_gpu(mut self) -> Result<Self> {
        self.kv8 = true;
        for t in &self.file.header.tensors {
            if let Some(b) = bf16_to_q8_0(self.file, &t.name)? {
                self.weights.rounded.insert(t.name.clone(), b);
            }
        }
        Ok(self)
    }

    pub fn state(&self) -> State {
        let c = &self.cfg;
        let layers = (0..c.n_layers)
            .map(|i| match c.layer_kind(i) {
                LayerKind::Attention => LayerState::Attention { k: vec![], v: vec![], index: vec![], open: vec![] },
                _ => LayerState::DeltaNet {
                    s: vec![0.0; c.ssm_dt_rank * c.ssm_state * c.ssm_state],
                    conv: vec![0.0; (c.ssm_conv_kernel - 1) * self.conv_width()],
                },
            })
            .collect();
        let (recent, ngram_conv) = match &self.q.ngram {
            Some(g) => (vec![g.eos_token; g.size - 1], vec![0.0; (g.conv_kernel - 1) * g.size * self.wide()]),
            None => (vec![], vec![]),
        };
        State { pos: 0, layers, recent, ngram_conv }
    }

    /// Values in all residual streams of one token.
    fn wide(&self) -> usize {
        self.cfg.hidden * self.q.hc_count
    }

    fn conv_width(&self) -> usize {
        2 * self.cfg.ssm_groups * self.cfg.ssm_state + self.cfg.ssm_inner
    }

    /// Two matrices on the same input. Files hold them merged or apart.
    fn mul_pair(&self, layer: usize, merged: &str, a: &str, b: &str, a_rows: usize, x: &Rows) -> Result<(Rows, Rows)> {
        let n = |s: &str| format!("blk.{layer}.{s}.weight");
        if self.file.header.tensor(&n(merged)).is_some() {
            return Ok(self.mul(&n(merged), x)?.split(a_rows));
        }
        Ok((self.mul(&n(a), x)?, self.mul(&n(b), x)?))
    }

    /// RMSNorm over groups of `size` values. `w` covers one group or all of them.
    pub(crate) fn norm(&self, name: &str, x: &Rows, size: usize) -> Result<Rows> {
        let w = self.vector(name)?;
        ensure!((w.len() == size || w.len() == x.dim) && x.dim.is_multiple_of(size), "{name} has {} weights for {} values", w.len(), x.dim);
        let mut out = Rows::zeros(x.len(), x.dim);
        for (o, r) in out.data.chunks_exact_mut(x.dim).zip(x.data.chunks_exact(x.dim)) {
            for (g, (og, rg)) in o.chunks_exact_mut(size).zip(r.chunks_exact(size)).enumerate() {
                let wg = if w.len() == size { &w[..] } else { &w[g * size..(g + 1) * size] };
                rmsnorm(rg, wg, self.cfg.rms_eps, og);
            }
        }
        Ok(out)
    }

    /// Rotates the first `rope_dims` values of a head.
    pub(crate) fn rope(&self, head: &mut [f32], pos: usize) {
        let (d, half) = (self.cfg.rope_dims, self.cfg.rope_dims / 2);
        let spots: Vec<_> = self.pictures.iter().map(|p| p.0).collect();
        let pos = crate::image::position(&spots, pos);
        for i in 0..half {
            let freq = 1.0 / self.cfg.rope_base.powf((2 * i) as f32 / d as f32);
            let (s, c) = (pos[i % 3] as f32 * freq).sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * c - b * s;
            head[i + half] = b * c + a * s;
        }
    }

    /// Mixes the residual streams into one input for a block. `prefix` names the
    /// matrices. Also returns the normed streams, which the inject weights read.
    pub(crate) fn mix(&self, norm: &str, up: &str, x: &Rows, down: impl FnOnce(&Rows) -> Result<(Rows, Option<Rows>)>) -> Result<(Rows, Option<Rows>)> {
        let (hidden, n) = (self.cfg.hidden, self.q.hc_count as f32);
        let normed = self.norm(norm, x, hidden)?;
        let (mut low, inject) = down(&normed)?;
        low.data.iter_mut().for_each(|v| *v = silu(*v / n));
        let gate = self.mul(up, &low)?;
        let mut out = Rows::zeros(x.len(), hidden);
        for t in 0..x.len() {
            let o = &mut out.data[t * hidden..(t + 1) * hidden];
            for (i, (v, g)) in normed.row(t).iter().zip(gate.row(t)).enumerate() {
                o[i % hidden] += v * sigmoid(*g) / n;
            }
        }
        let inject = inject.map(|mut w| {
            w.data.iter_mut().for_each(|v| *v = 2.0 * sigmoid(*v / n));
            w
        });
        Ok((out, inject))
    }

    /// The mix before a layer's `attn` or `ffn` block, and each stream's share of
    /// the block's output.
    pub(crate) fn mix_block(&self, layer: usize, block: &str, x: &Rows) -> Result<(Rows, Rows)> {
        let p = format!("hc_{block}");
        let (h, w) = self.mix(&format!("blk.{layer}.{p}_norm.weight"), &format!("blk.{layer}.{p}_up.weight"), x, |normed| {
            let (low, inject) = self.mul_pair(layer, &format!("{p}_down_inject"), &format!("{p}_down"), &format!("{p}_inject"), self.q.hc_low_rank, normed)?;
            Ok((low, Some(inject)))
        })?;
        Ok((h, w.context("no inject weights")?))
    }

    /// Adds a block's output to every stream.
    pub(crate) fn combine(&self, x: &mut Rows, out: &Rows, share: &Rows) {
        let hidden = self.cfg.hidden;
        for t in 0..x.len() {
            for (s, stream) in x.row_mut(t).chunks_exact_mut(hidden).enumerate() {
                let w = share.row(t)[s];
                stream.iter_mut().zip(out.row(t)).for_each(|(a, b)| *a += w * b);
            }
        }
    }

    pub(crate) fn deltanet(&self, layer: usize, x: &Rows, st: &mut LayerState) -> Result<Rows> {
        let LayerState::DeltaNet { s, conv } = st else { bail!("the state is not a DeltaNet state") };
        let c = &self.cfg;
        let (nk, d, nv, kernel, width) = (c.ssm_groups, c.ssm_state, c.ssm_dt_rank, c.ssm_conv_kernel, self.conv_width());
        let v = |n: &str| self.vector(&format!("blk.{layer}.{n}"));
        let (qkv, z) = self.mul_pair(layer, "attn_qkv_gate", "attn_qkv", "attn_gate", width, x)?;
        let (b, a) = self.mul_pair(layer, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", nv, x)?;
        let (conv_w, a_neg, bias, norm_w) = (v("ssm_conv1d.weight")?, v("ssm_a")?, v("ssm_dt.bias")?, v("ssm_norm.weight")?);

        let mut out = Rows::zeros(x.len(), c.ssm_inner);
        for t in 0..x.len() {
            conv.extend_from_slice(qkv.row(t));
            let mut m: Vec<f32> = (0..width).map(|j| silu((0..kernel).map(|i| conv_w[j * kernel + i] * conv[i * width + j]).sum())).collect();
            conv.drain(..width);
            let (q, rest) = m.split_at_mut(nk * d);
            let (k, vals) = rest.split_at_mut(nk * d);
            q.chunks_exact_mut(d).chain(k.chunks_exact_mut(d)).for_each(|h| l2norm_sq(h, 1e-6));
            let (q, k, vals) = (&*q, &*k, &*vals);
            let (zt, bt, at) = (z.row(t), b.row(t), a.row(t));
            s.par_chunks_mut(d * d).zip(out.row_mut(t).par_chunks_mut(d)).enumerate().for_each(|(h, (sh, oh))| {
                // The file stores value heads so that head h uses key head h % nk.
                let kh = (h % nk) * d;
                let (qh, khv) = (&q[kh..kh + d], &k[kh..kh + d]);
                let decay = (a_neg[h] * softplus(at[h] + bias[h])).exp();
                sh.iter_mut().for_each(|v| *v *= decay);
                let mut read = vec![0.0f32; d];
                for (row, ki) in sh.chunks_exact(d).zip(khv) {
                    read.iter_mut().zip(row).for_each(|(r, v)| *r += v * ki);
                }
                let beta = sigmoid(bt[h]);
                let delta: Vec<f32> = vals[h * d..(h + 1) * d].iter().zip(&read).map(|(v, r)| (v - r) * beta).collect();
                let mut o = vec![0.0f32; d];
                for ((row, ki), qi) in sh.chunks_exact_mut(d).zip(khv).zip(qh) {
                    row.iter_mut().zip(&delta).for_each(|(v, dv)| *v += ki * dv);
                    o.iter_mut().zip(row.iter()).for_each(|(o, v)| *o += v * qi);
                }
                let scale = 1.0 / (d as f32).sqrt();
                o.iter_mut().for_each(|v| *v *= scale);
                rmsnorm(&o, &norm_w, c.rms_eps, oh);
                oh.iter_mut().zip(&zt[h * d..(h + 1) * d]).for_each(|(v, g)| *v *= sigmoid(*g));
            });
        }
        self.mul(&format!("blk.{layer}.ssm_out.weight"), &out)
    }

    pub(crate) fn attention(&self, layer: usize, x: &Rows, pos0: usize, st: &mut LayerState) -> Result<Rows> {
        let LayerState::Attention { k: kc, v: vc, index, open } = st else { bail!("the state is not an attention state") };
        let c = &self.cfg;
        let (nh, nkv, hd, id) = (c.n_head, c.n_head_kv, c.head_dim, self.q.indexer_head_dim);
        let block = self.q.indexer_block;
        let n = |s: &str| format!("blk.{layer}.{s}.weight");

        // attn_q holds, for each head, the query and then its output gate.
        let qg = self.mul(&n("attn_q"), x)?;
        let (mut q, mut gate) = (Rows { dim: nh * hd, data: vec![] }, vec![]);
        for h in qg.data.chunks_exact(2 * hd) {
            q.data.extend_from_slice(&h[..hd]);
            gate.extend(h[hd..].iter().map(|g| sigmoid(*g)));
        }
        let mut q = self.norm(&n("attn_q_norm"), &q, hd)?;
        let mut k = self.norm(&n("attn_k_norm"), &self.mul(&n("attn_k"), x)?, hd)?;
        let v = self.mul(&n("attn_v"), x)?;
        let mut iq = self.norm(&n("indexer.q_norm"), &self.mul(&n("indexer.q_proj"), x)?, id)?;
        let ik = self.mul(&n("indexer.k_proj"), x)?;
        for t in 0..x.len() {
            q.row_mut(t).chunks_exact_mut(hd).for_each(|h| self.rope(h, pos0 + t));
            k.row_mut(t).chunks_exact_mut(hd).for_each(|h| self.rope(h, pos0 + t));
            iq.row_mut(t).chunks_exact_mut(id).for_each(|h| self.rope(h, pos0 + t));
        }
        ensure!(kc.len() == pos0 * nkv * hd, "the KV cache doesn't end at position {pos0}");
        let mut v = v;
        if self.kv8 {
            k.data.chunks_exact_mut(32).chain(v.data.chunks_exact_mut(32)).for_each(round_to_8_bits);
        }
        kc.extend_from_slice(&k.data);
        vc.extend_from_slice(&v.data);

        // One key per finished block: the average of its raw keys, normed, then
        // rotated to the position of its first token.
        for t in 0..x.len() {
            open.extend_from_slice(ik.row(t));
            if open.len() == block * id {
                let mut mean = Rows::zeros(1, id);
                open.chunks_exact(id).for_each(|r| mean.data.iter_mut().zip(r).for_each(|(m, v)| *m += v / block as f32));
                let mut key = self.norm(&n("indexer.k_norm"), &mean, id)?;
                self.rope(&mut key.data, pos0 + t + 1 - block);
                if self.kv8 {
                    key.data.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
                }
                index.extend_from_slice(&key.data);
                open.clear();
            }
        }

        let mut out = Rows::zeros(x.len(), nh * hd);
        let (kc, vc, index) = (&*kc, &*vc, &*index);
        out.data.par_chunks_mut(nh * hd).enumerate().try_for_each(|(t, out)| {
            let cells = self.select(iq.row(t), index, pos0 + t + 1)?;
            for (h, o) in out.chunks_exact_mut(hd).enumerate() {
                let kv = |cell: usize| {
                    let at = (cell * nkv + h / (nh / nkv)) * hd;
                    at..at + hd
                };
                let qh = &q.row(t)[h * hd..(h + 1) * hd];
                let mut w: Vec<f32> = cells.iter().map(|&i| dot(qh, &kc[kv(i)]) / (hd as f32).sqrt()).collect();
                softmax(&mut w);
                for (&i, w) in cells.iter().zip(&w) {
                    o.iter_mut().zip(&vc[kv(i)]).for_each(|(o, v)| *o += w * v);
                }
            }
            Ok::<_, anyhow::Error>(())
        })?;
        out.data.iter_mut().zip(&gate).for_each(|(o, g)| *o *= g);
        self.mul(&n("attn_output"), &out)
    }

    /// The cached tokens a token reads, when `seen` tokens are in the cache with
    /// it: the best-scoring finished blocks, and all of the unfinished one.
    pub(crate) fn select(&self, query: &[f32], index: &[f32], seen: usize) -> Result<Vec<usize>> {
        let (block, id) = (self.q.indexer_block, self.q.indexer_head_dim);
        let (done, budget) = (seen / block, self.q.indexer_top_k / block);
        let mut blocks: Vec<usize> = (0..done).collect();
        if done > budget {
            let scores: Vec<f32> = index[..done * id].chunks_exact(id).map(|k| query.chunks_exact(id).map(|q| dot(q, k).max(0.0)).sum()).collect();
            ensure!(scores.iter().all(|s| s.is_finite()), "a block score is not a finite number");
            // On a tie the earlier block wins. Qwen's code leaves ties open.
            blocks.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            blocks.truncate(budget);
            blocks.sort_unstable();
        }
        Ok(blocks.into_iter().flat_map(|b| b * block..(b + 1) * block).chain(done * block..seen).collect())
    }

    pub(crate) fn experts(&self, layer: usize, x: &Rows) -> Result<Rows> {
        let c = &self.cfg;
        let n = |s: &str| format!("blk.{layer}.{s}.weight");
        let mut scores = self.mul(&n("ffn_gate_inp"), x)?;
        let mut users: Vec<Vec<(usize, f32)>> = vec![vec![]; c.n_expert];
        for t in 0..x.len() {
            let p = scores.row_mut(t);
            softmax(p);
            let mut top: Vec<usize> = (0..p.len()).collect();
            top.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            top.truncate(c.n_expert_used);
            let sum: f32 = top.iter().map(|&e| p[e]).sum();
            top.iter().for_each(|&e| users[e].push((t, p[e] / sum)));
        }
        let ffn = |x: &Rows, e: usize, kind: &str| -> Result<Rows> {
            let mut g = self.mul_slice(&n(&format!("ffn_gate_{kind}")), e, x)?;
            swiglu(&mut g.data, &self.mul_slice(&n(&format!("ffn_up_{kind}")), e, x)?.data);
            self.mul_slice(&n(&format!("ffn_down_{kind}")), e, &g)
        };
        let mut out = ffn(x, 0, "shexp")?;
        let gate = self.vector(&n("ffn_gate_inp_shexp"))?;
        for t in 0..x.len() {
            let g = sigmoid(dot(&gate, x.row(t)));
            out.row_mut(t).iter_mut().for_each(|v| *v *= g);
        }
        for (e, users) in users.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            let mine = Rows { dim: x.dim, data: users.iter().flat_map(|&(t, _)| x.row(t).iter().copied()).collect() };
            let y = ffn(&mine, e, "exps")?;
            for (i, &(t, w)) in users.iter().enumerate() {
                out.row_mut(t).iter_mut().zip(y.row(i)).for_each(|(o, v)| *o += w * v);
            }
        }
        Ok(out)
    }

    /// What the n-gram embedding adds to the residual streams.
    pub(crate) fn ngram(&self, g: &NgramConfig, x: &Rows, tokens: &[u32], st: &mut State) -> Result<Rows> {
        let (hidden, wide) = (self.cfg.hidden, self.wide());
        let n = |s: &str| format!("blk.{}.ple_{s}.weight", g.layer);
        let mut e = self.lookup("per_layer_token_embd.weight", &ngram_rows(g, &st.recent, tokens))?;
        e.dim *= g.heads();
        st.recent.extend_from_slice(tokens);
        st.recent.drain(..tokens.len());

        let key = self.norm(&n("norm_key"), &self.mul(&n("key"), &e)?, hidden)?;
        let query = self.norm(&n("norm_query"), x, hidden)?;
        let value = self.mul(&n("value"), &e)?;
        let mut gated = Rows::zeros(x.len(), wide);
        for t in 0..x.len() {
            for (s, out) in gated.row_mut(t).chunks_exact_mut(hidden).enumerate() {
                let r = s * hidden..(s + 1) * hidden;
                let m = dot(&key.row(t)[r.clone()], &query.row(t)[r]) / (hidden as f32).sqrt();
                // m = 0 gives 0, as sign(0) does.
                let m = if m == 0.0 { 0.0 } else { m.abs().max(1e-6).sqrt().copysign(m) };
                let w = sigmoid(m);
                out.iter_mut().zip(value.row(t)).for_each(|(o, v)| *o = w * v);
            }
        }
        let normed = self.norm(&n("norm_conv"), &gated, hidden)?;
        let conv = self.vector(&n("conv1d"))?;
        let past = (g.conv_kernel - 1) * g.size;
        st.ngram_conv.extend_from_slice(&normed.data);
        for t in 0..x.len() {
            for (j, o) in gated.row_mut(t).iter_mut().enumerate() {
                // The last tap is the token itself; each one before it is `size` tokens older.
                let sum = (0..g.conv_kernel).map(|i| conv[j * g.conv_kernel + i] * st.ngram_conv[(t + i * g.size) * wide + j]).sum();
                *o += silu(sum);
            }
        }
        st.ngram_conv.drain(..st.ngram_conv.len() - past * wide);
        Ok(gated)
    }

    /// The residual streams entering the first layer: copies of the embedding.
    pub fn streams(&self, tokens: &[u32]) -> Result<Rows> {
        let e = self.lookup("token_embd.weight", &tokens.iter().map(|&t| t as u64).collect::<Vec<_>>())?;
        Ok(Rows { dim: self.wide(), data: e.data.chunks_exact(e.dim).flat_map(|r| r.repeat(self.q.hc_count)).collect() })
    }

    /// Runs tokens through the model and returns the output head's input for
    /// each. `seen` gets the residual streams after every layer.
    pub fn forward(&self, st: &mut State, tokens: &[u32], mut seen: impl FnMut(usize, &Rows)) -> Result<Rows> {
        ensure!(!tokens.is_empty(), "no tokens to run");
        let mut x = self.streams(tokens)?;
        for (spot, rows) in &self.pictures {
            for t in 0..tokens.len() {
                if let Some(i) = (st.pos + t).checked_sub(spot.at).filter(|&i| i < rows.len()) {
                    x.row_mut(t).chunks_exact_mut(rows.dim).for_each(|s| s.copy_from_slice(rows.row(i)));
                }
            }
        }
        for i in 0..self.cfg.n_layers {
            self.layer(i, &mut x, tokens, st).with_context(|| format!("layer {i} at positions {}..{}", st.pos, st.pos + tokens.len()))?;
            ensure!(x.data.iter().all(|v| v.is_finite()), "layer {i} gives NaN or infinity at positions {}..{}", st.pos, st.pos + tokens.len());
            seen(i, &x);
        }
        st.pos += tokens.len();
        let (h, _) = self.mix("output_hc_norm.weight", "output_hc_up.weight", &x, |normed| Ok((self.mul("output_hc_down.weight", normed)?, None)))?;
        Ok(h)
    }

    pub(crate) fn layer(&self, i: usize, x: &mut Rows, tokens: &[u32], st: &mut State) -> Result<()> {
        if let Some(g) = self.q.ngram.as_ref().filter(|g| g.layer == i) {
            let add = self.ngram(g, x, tokens, st)?;
            x.data.iter_mut().zip(&add.data).for_each(|(a, b)| *a += b);
        }
        let (h, share) = self.mix_block(i, "attn", x)?;
        let out = match self.cfg.layer_kind(i) {
            LayerKind::DeltaNet => self.deltanet(i, &h, &mut st.layers[i])?,
            LayerKind::Attention => self.attention(i, &h, st.pos, &mut st.layers[i])?,
            LayerKind::NextN => bail!("the MTP block is not part of the main pass"),
        };
        self.combine(x, &out, &share);
        let (h, share) = self.mix_block(i, "ffn", x)?;
        let out = self.experts(i, &h)?;
        self.combine(x, &out, &share);
        Ok(())
    }

    /// Next-token scores for each row `forward` returned.
    pub fn logits(&self, h: &Rows) -> Result<Rows> {
        let l = self.mul("output.weight", h)?;
        ensure!(l.data.iter().all(|v| v.is_finite()), "the output has NaN or infinity");
        Ok(l)
    }
}
