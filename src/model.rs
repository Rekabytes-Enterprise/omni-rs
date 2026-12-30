//! The older models' (qwen35) forward pass on the CPU, one token at a time.
//!
//! Tensor shapes per layer, from the Q8_0 file (ggml order [cols, rows]):
//!
//! DeltaNet layer (i % 4 != 3):
//!   attn_qkv      [4096, 8192]  q 16x128 | k 16x128 | v 32x128
//!   attn_gate     [4096, 4096]  output gate z, 32x128
//!   ssm_alpha     [4096, 32]    decay input a, per value head
//!   ssm_beta      [4096, 32]    write strength b, per value head
//!   ssm_a         [32]          stored as -exp(A_log): all values are negative
//!   ssm_dt.bias   [32]
//!   ssm_conv1d    [4, 8192]     causal depthwise conv over qkv, kernel 4
//!   ssm_norm      [128]         gated RMSNorm on each head's output
//!   ssm_out       [4096, 4096]
//!
//! Attention layer (i % 4 == 3):
//!   attn_q        [4096, 8192]  16 heads x (256 query + 256 output gate)
//!   attn_k / v    [4096, 1024]  4 KV heads x 256
//!   attn_q_norm / attn_k_norm [256]
//!   attn_output   [4096, 4096]
//!
//! Every layer: attn_norm, post_attention_norm, ffn_gate/up [4096, 12288], ffn_down [12288, 4096].
//!
//! Norm weights in the file are centred near 1.0 (measured with `omni stats`),
//! so every RMSNorm multiplies by the stored weight as-is.
//!
//! Two layouts can't be read from the file, so they are options (see `Options`).
//! Tested on "The capital of France is": Tile + PerHead predicts " Paris" at 64%;
//! the other three combinations miss it. Those two are the defaults.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use half::f16;
use rayon::prelude::*;

use crate::config::{LayerKind, ModelConfig};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::ops;

/// How the 32 DeltaNet value heads share the 16 query/key heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum HeadMap {
    /// Value head h uses key head h / 2 (heads 0,1 -> 0; 2,3 -> 1; ...).
    Interleave,
    /// Value head h uses key head h % 16 (heads 0,16 -> 0; 1,17 -> 1; ...).
    Tile,
}

/// How attn_q's 8192 outputs split into query and output gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum QLayout {
    /// Per head: 256 query values, then 256 gate values.
    PerHead,
    /// All 16 query heads first, then all 16 gate heads.
    Halves,
}

/// Which main-model hidden state the MTP block reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum MtpHidden {
    /// The last layer's output, before the final norm.
    Pre,
    /// After the final norm (output_norm).
    Post,
}

/// Order of the two halves fed to the MTP block's eh_proj.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum MtpOrder {
    /// [normed embedding, normed hidden]
    EmbedFirst,
    /// [normed hidden, normed embedding]
    HiddenFirst,
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub head_map: HeadMap,
    pub q_layout: QLayout,
    pub mtp_hidden: MtpHidden,
    pub mtp_order: MtpOrder,
    /// Renormalize the top-k expert weights to sum to 1.
    pub moe_norm_topk: bool,
    /// Print the RMS of the hidden state after every layer to stderr.
    pub trace: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { head_map: HeadMap::Tile, q_layout: QLayout::PerHead, mtp_hidden: MtpHidden::Pre, mtp_order: MtpOrder::EmbedFirst, moe_norm_topk: true, trace: false }
    }
}

/// The MTP block's guess for the next token, and its output hidden state.
pub struct MtpOut {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
}

/// Row chunks per expert matrix on the CPU: half the pool's threads (the
/// physical cores with hyperthreading), or OMNI_EXPERT_SPLIT for experiments.
/// Measured on 4 threads / 2 cores, 35B, two prompts: split 1 31.9/33.2
/// tokens/s, 2 32.2/34.2, 4 30.2/32.8, 8 28.2/30.7 (smaller chunks pay more
/// per-task overhead than they gain in balance).
pub fn expert_split() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("OMNI_EXPERT_SPLIT").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n >= 1).unwrap_or_else(|| (rayon::current_num_threads() / 2).max(1)))
}

/// One stacked expert tensor's bytes and shape, safe to share across threads.
struct ExpertTensor<'d> {
    name: String,
    data: &'d [u8],
    ty: GgmlType,
    cols: usize,
    rows: usize,
    n: usize,
}

impl ExpertTensor<'_> {
    /// Rows `rows` of expert `e` times each input, on the calling thread.
    fn matmul_rows(&self, e: usize, xs: &[Vec<f32>], rows: std::ops::Range<usize>) -> Result<Vec<Vec<f32>>> {
        ensure!(e < self.n, "{}: expert {e} out of {}", self.name, self.n);
        ensure!(rows.end <= self.rows && rows.start <= rows.end, "{}: rows {rows:?} out of {}", self.name, self.rows);
        let per = self.data.len() / self.n;
        let rb = per / self.rows;
        let w = &self.data[e * per + rows.start * rb..e * per + rows.end * rb];
        let n = rows.len();
        match self.ty {
            GgmlType::Q4K | GgmlType::Q6K => crate::kquant::matmul_serial(self.ty == GgmlType::Q6K, w, n, self.cols, xs),
            GgmlType::Q8_0 => crate::q8::matmul(w, n, self.cols, xs),
            GgmlType::Q4_0 => crate::q8::matmul(&ops::q4_0_to_q8_0(w), n, self.cols, xs),
            other => bail!("{}: expert weights of type {other:?} are not supported", self.name),
        }
        .with_context(|| format!("{}, expert {e}", self.name))
    }
}

/// A DeltaNet layer's (S, conv) at some point.
type DeltaSnap = (Vec<f32>, Vec<f32>);

/// Saved DeltaNet states (one entry per layer; `None` for attention layers
/// and for layers the device holds), for undoing rejected draft tokens.
pub struct Checkpoint {
    snaps: Vec<Option<DeltaSnap>>,
    /// Position of the pass's first token.
    base: usize,
    /// The CPU snapshots are the state after token `base + i` (save_after).
    cpu_after: Option<usize>,
    /// The device can restore positions base+1..=base+device (its DeltaNet
    /// snapshots); 0 when it holds no DeltaNet layers or took none.
    device: usize,
    /// The device holds the DeltaNet layers (their `snaps` are None).
    device_dn: bool,
}

impl Checkpoint {
    /// Whether `rollback` can return to position `pos` without re-running tokens.
    pub fn restores(&self, pos: usize) -> bool {
        if self.device_dn {
            pos > self.base && pos - self.base <= self.device
        } else {
            self.cpu_after.is_some_and(|i| pos == self.base + i + 1)
        }
    }
}

/// Normed hidden states and, when a router was asked for, its logits.
pub type NormedAndLogits = (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>);

/// One token's routed experts: (expert id, weight).
pub type Routes = Vec<(u32, f32)>;
/// Computes the given routes on the CPU; returns each token's weighted sum.
pub type CpuExperts<'a> = dyn Fn(&[Routes]) -> Result<Vec<Vec<f32>>> + Sync + 'a;

/// Something that can compute some matrix-vector products faster than the CPU
/// (the CUDA backend). Returns `None` for tensors it doesn't hold, and the
/// model falls back to the CPU for those.
pub trait Accel: Sync {
    fn matvec(&self, name: &str, x: &[f32]) -> Option<Result<Vec<f32>>>;
    /// One product per input vector; `None` falls back to the CPU.
    fn matmul(&self, _name: &str, _xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        None
    }
    /// A whole DeltaNet layer (projections through output projection) with the
    /// recurrent state kept on the device. `None` when the device doesn't run it.
    fn deltanet(&self, _layer: usize, _seq: u64, _pos0: usize, _xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        None
    }
    /// Several matrices applied to the same inputs in one submission (one wait
    /// instead of one per matrix). `None` unless the device holds all of them.
    fn matmul_many(&self, _names: &[&str], _xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<Vec<f32>>>>> {
        None
    }
    /// Attention for consecutive tokens at `pos0..`, with the layer's KV cache
    /// kept on the device: appends `ks`/`vs`, returns one output per query.
    /// `seq` is the conversation's id. `None` means this layer runs on the CPU.
    fn attention(&self, _layer: usize, _seq: u64, _pos0: usize, _qs: &[Vec<f32>], _ks: &[Vec<f32>], _vs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        None
    }
    /// A product where the device computes the last rows while `cpu(r)` computes
    /// the first `r` rows at the same time. `None` when the device holds no
    /// rows of this tensor.
    fn split_matmul(&self, _name: &str, _xs: &[Vec<f32>], _cpu: &dyn Fn(usize) -> Result<Vec<Vec<f32>>>) -> Option<Result<Vec<Vec<f32>>>> {
        None
    }
    /// A MoE layer: the device computes the routed experts it holds plus the
    /// shared expert (scaled by `shared_scale`), and calls `cpu` with the routes
    /// it doesn't hold, at the same time. Returns each token's full MoE output.
    fn moe(&self, _layer: usize, _xs: &[Vec<f32>], _routes: &[Routes], _shared_scale: &[f32], _cpu: &CpuExperts) -> Option<Result<Vec<Vec<f32>>>> {
        None
    }
    /// Runs tokens at `pos0..` of conversation `seq` through a whole model that
    /// lives on the device. Returns next-token scores after the last one.
    fn run_model(&self, _seq: u64, _pos0: usize, _tokens: &[u32]) -> Result<Vec<f32>> {
        bail!("this device doesn't run whole models")
    }
    /// Opens the file that lets the device read pictures.
    fn open_eyes(&self, _path: &std::path::Path) -> Result<()> {
        bail!("this device doesn't read pictures")
    }
    fn can_see(&self) -> bool {
        false
    }
    /// `run_model` for tokens with pictures: each starts at a token (by its number in
    /// `tokens`) and takes the place of `Patches::tokens` of them.
    fn run_pictures(&self, _seq: u64, _pos0: usize, _tokens: &[u32], _pictures: &[(usize, crate::image::Patches)]) -> Result<Vec<f32>> {
        bail!("this device doesn't read pictures")
    }
    /// Guesses up to `max` tokens that follow `token` at position `pos` of a whole
    /// model on the device. `judge` gets the confidence in each guess.
    fn draft(&self, _seq: u64, _pos: usize, _token: u32, _max: usize, _judge: &mut dyn FnMut(f32) -> crate::pace::Verdict) -> Result<Vec<u32>> {
        bail!("this device makes no guesses")
    }
    /// Like `run_model`, but returns the best next token after every token, and
    /// `rollback_kv` can then take the last tokens back.
    fn run_drafts(&self, _seq: u64, _pos0: usize, _tokens: &[u32]) -> Result<Vec<u32>> {
        bail!("this device doesn't run whole models")
    }
    /// Like `run_drafts`, but `pick` chooses the next token from the scores after each token.
    fn run_drafts_with(&self, _seq: u64, _pos0: usize, _tokens: &[u32], _pick: &mut dyn FnMut(&[f32]) -> Result<u32>) -> Result<Vec<u32>> {
        bail!("this device doesn't run whole models")
    }
    /// Starts a resident pass: the device keeps these hidden states between
    /// layers (norms, DeltaNet and residual adds run there). `None` when the
    /// device can't run one; then the model uses the per-layer path.
    fn res_begin(&self, _xs: &[Vec<f32>]) -> Option<Result<()>> {
        None
    }
    /// Resident pass: norm, DeltaNet layer and residual add on the device. With
    /// `snapshot`, keeps states for undoing tokens of this pass; returns how
    /// many positions after pos0 can be restored.
    fn res_deltanet(&self, _layer: usize, _seq: u64, _pos0: usize, _snapshot: bool) -> Result<usize> {
        bail!("this device has no resident pass")
    }
    /// Resident pass: norms the hidden states with `norm` and returns them,
    /// plus the logits of `router` applied to them.
    fn res_norm(&self, _norm: &str, _router: Option<&str>) -> Result<NormedAndLogits> {
        bail!("this device has no resident pass")
    }
    /// Resident pass: adds host-computed outputs to the hidden states.
    fn res_add(&self, _ys: &[Vec<f32>]) -> Result<()> {
        bail!("this device has no resident pass")
    }
    /// Resident pass: a MoE layer on the last normed states (`hs` is their
    /// host copy, for `cpu`); the output is added to the hidden states.
    fn res_moe(&self, _layer: usize, _hs: &[Vec<f32>], _routes: &[Routes], _shared_scale: &[f32], _cpu: &CpuExperts) -> Result<()> {
        bail!("this device has no resident pass")
    }
    /// Ends the resident pass and returns the hidden states.
    fn res_end(&self) -> Result<Vec<Vec<f32>>> {
        bail!("this device has no resident pass")
    }
    /// Saves which experts the device caches, for preloading on the next start.
    /// `None` when the device has no expert cache.
    fn save_hot(&self, _path: &std::path::Path, _fingerprint: u64) -> Result<Option<usize>> {
        Ok(None)
    }
    /// The resident pass's hidden states so far, without ending it (--trace).
    fn res_peek(&self) -> Result<Vec<Vec<f32>>> {
        bail!("this device has no resident pass")
    }
    /// Cuts conversation `seq` back to `len` positions on the device: KV caches,
    /// and DeltaNet states from the last pass's snapshots.
    fn rollback_kv(&self, _seq: u64, _len: usize) -> Result<()> {
        Ok(())
    }
    /// Copies conversation `seq`'s device state (its KV caches and DeltaNet
    /// states, plus the MTP draft cache) to host memory. The device keeps its
    /// copy, so the conversation can go on. `None`: the device holds nothing
    /// for conversations.
    fn park(&self, _seq: u64) -> Result<Option<Parked>> {
        Ok(None)
    }
    /// Writes a parked state back to the device for conversation `seq` (which
    /// may differ from the parked conversation's id, to start a copy of it).
    /// Whatever the device held for other conversations is gone afterwards.
    fn unpark(&self, _seq: u64, _p: &Parked) -> Result<()> {
        Ok(())
    }
    /// Copies what `unpark_at` needs to bring conversation `seq` back to where it
    /// is now, later on: all but the KV caches, which only grow. `None`: the
    /// device can't go back.
    fn mark(&self, _seq: u64) -> Result<Option<Parked>> {
        Ok(None)
    }
    /// Like `unpark`, but as the conversation was at `mark`, which must have been
    /// made on the way to `p`.
    fn unpark_at(&self, _seq: u64, _p: &Parked, _mark: &Parked) -> Result<()> {
        bail!("this device can't go back in a conversation")
    }
    /// Writes a parked state made by this device (to save a chat to disk).
    fn write_parked(&self, _p: &Parked, _w: &mut crate::persist::W) -> Result<()> {
        bail!("this device has no parked state to write")
    }
    /// Reads a parked state written by `write_parked`, checked against this
    /// device's caches.
    fn read_parked(&self, _r: &mut crate::persist::R) -> Result<Parked> {
        bail!("this device can't read a parked state")
    }
    /// One-line summary for the end of a run (memory used, data moved).
    fn report(&self) -> Option<String> {
        None
    }
}

/// A conversation's device state in host memory (see `Accel::park`).
pub struct Parked {
    /// Host bytes held.
    pub bytes: usize,
    /// The device's own format.
    pub data: Box<dyn std::any::Any + Send>,
}

/// Routed experts on the CPU: `routes[t]` lists (expert, weight) for token t.
/// Tokens are grouped by expert so each expert's weights are read once.
/// Returns each token's weighted sum.
pub fn experts_cpu(file: &GgufFile, hidden: usize, layer: usize, xs: &[Vec<f32>], routes: &[Routes]) -> Result<Vec<Vec<f32>>> {
    let p = format!("blk.{layer}.");
    let mut by_expert: std::collections::BTreeMap<u32, Vec<(usize, f32)>> = Default::default();
    for (t, r) in routes.iter().enumerate() {
        for &(e, w) in r {
            by_expert.entry(e).or_default().push((t, w));
        }
    }
    // Every matrix is split into `expert_split()` row chunks, so the work
    // spreads more evenly over the pool when only 1-3 experts miss.
    // The tasks only see plain weight slices (the model holds the GPU handle,
    // which can't be shared across threads).
    let part = |n: &str| -> Result<ExpertTensor> {
        let name = format!("{p}ffn_{n}_exps.weight");
        let (t, d) = file.tensor_data(&name)?;
        ensure!(t.dims.len() == 3, "{name} is not a stacked expert tensor: dims {:?}", t.dims);
        Ok(ExpertTensor { name, data: d, ty: t.ty, cols: t.dims[0] as usize, rows: t.dims[1] as usize, n: t.dims[2] as usize })
    };
    let (gate, up, down) = (part("gate")?, part("up")?, part("down")?);
    ensure!(gate.rows == up.rows && down.cols == gate.rows, "layer {layer}: expert shapes don't chain (gate {} rows, up {}, down {} cols)", gate.rows, up.rows, down.cols);
    let groups: Vec<(u32, Vec<(usize, f32)>)> = by_expert.into_iter().collect();
    let inputs: Vec<Vec<Vec<f32>>> = groups.iter().map(|(_, users)| users.iter().map(|&(t, _)| xs[t].clone()).collect()).collect();
    let split = expert_split();
    let chunk = |rows: usize, c: usize| -> std::ops::Range<usize> { rows * c / split..rows * (c + 1) / split };
    // Phase 1: gate and up of every expert, `split` row chunks each.
    let per_expert = 2 * split;
    let gu: Vec<Result<Vec<Vec<f32>>>> = (0..groups.len() * per_expert)
        .into_par_iter()
        .map(|i| {
            let (e, _) = &groups[i / per_expert];
            let j = i % per_expert;
            let part = if j < split { &gate } else { &up };
            part.matmul_rows(*e as usize, &inputs[i / per_expert], chunk(part.rows, j % split))
        })
        .collect();
    // Joins consecutive row chunks of one matrix back into full outputs.
    fn join(chunks: &mut impl Iterator<Item = Result<Vec<Vec<f32>>>>, n: usize) -> Result<Vec<Vec<f32>>> {
        let mut first = chunks.next().context("missing expert row chunk")??;
        for _ in 1..n {
            let next = chunks.next().context("missing expert row chunk")??;
            for (a, b) in first.iter_mut().zip(next) {
                a.extend(b);
            }
        }
        Ok(first)
    }
    let mut gu = gu.into_iter();
    let mut hs = Vec::with_capacity(groups.len());
    for _ in 0..groups.len() {
        let mut g = join(&mut gu, split)?;
        let u = join(&mut gu, split)?;
        for (gi, ui) in g.iter_mut().zip(&u) {
            ensure!(gi.len() == gate.rows && ui.len() == up.rows, "layer {layer}: gate/up outputs have {} and {} values, expected {}", gi.len(), ui.len(), gate.rows);
            ops::swiglu(gi, ui);
        }
        hs.push(g);
    }
    // Phase 2: down, `split` row chunks per expert.
    let dn: Vec<Result<Vec<Vec<f32>>>> = (0..groups.len() * split)
        .into_par_iter()
        .map(|i| {
            let (e, _) = &groups[i / split];
            down.matmul_rows(*e as usize, &hs[i / split], chunk(down.rows, i % split))
        })
        .collect();
    let mut dn = dn.into_iter();
    type Done = Result<(Vec<(usize, f32)>, Vec<Vec<f32>>)>;
    let mut results: Vec<Done> = Vec::with_capacity(groups.len());
    for (_, users) in groups {
        results.push(join(&mut dn, split).map(|y| (users, y)));
    }
    let mut out = vec![vec![0.0f32; hidden]; xs.len()];
    for r in results {
        let (users, y) = r?;
        for (&(t, w), yv) in users.iter().zip(&y) {
            ensure!(yv.len() == hidden, "layer {layer}: expert output has {} values", yv.len());
            for (o, v) in out[t].iter_mut().zip(yv) {
                *o += w * v;
            }
        }
    }
    Ok(out)
}

/// Each token's `k` best experts from its router logits: softmax over all
/// experts, then weights that sum to 1 if `renormalize`.
pub fn top_experts(logits: Vec<Vec<f32>>, k: usize, renormalize: bool) -> Result<Vec<Routes>> {
    ensure!(k >= 1 && logits.iter().all(|l| k <= l.len()), "{k} experts per token is not possible");
    Ok(logits
        .into_iter()
        .map(|mut l| {
            ops::softmax(&mut l);
            let mut idx: Vec<usize> = (0..l.len()).collect();
            idx.select_nth_unstable_by(k - 1, |&a, &b| l[b].total_cmp(&l[a]));
            idx.truncate(k);
            idx.sort_unstable_by(|&a, &b| l[b].total_cmp(&l[a]));
            let sum: f32 = idx.iter().map(|&i| l[i]).sum();
            let norm = if renormalize && sum > 0.0 { sum } else { 1.0 };
            idx.into_iter().map(|i| (i as u32, l[i] / norm)).collect()
        })
        .collect())
}

/// Most tokens to guess at once when text is copied. With the token before them they fill
/// a group, whose missed experts the GPU computes: 5.6 ms a token, against 7 for 17 tokens.
pub const MAX_COPY: usize = 63;

/// Time spent in each part of the forward pass, for `--profile`.
#[derive(Default)]
pub struct Profile {
    gpu_matmul: AtomicU64,
    cpu_matmul: AtomicU64,
    deltanet: AtomicU64,
    attention: AtomicU64,
    /// Whole MTP block runs (overlaps the matmul and attention lines).
    mtp: AtomicU64,
    /// Whole MoE layers (overlaps the matmul lines).
    moe: AtomicU64,
    /// Routed experts computed on the CPU (part of the CPU matmul line).
    cpu_experts: AtomicU64,
    /// MoE routers (part of the CPU matmul line).
    router: AtomicU64,
    total: AtomicU64,
}

impl Profile {
    fn add(slot: &AtomicU64, since: Instant) {
        slot.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub fn reset(&self) {
        for s in [&self.gpu_matmul, &self.cpu_matmul, &self.deltanet, &self.attention, &self.mtp, &self.moe, &self.cpu_experts, &self.router, &self.total] {
            s.store(0, Ordering::Relaxed);
        }
    }

    pub fn summary(&self) -> String {
        let ms = |s: &AtomicU64| s.load(Ordering::Relaxed) as f64 / 1e6;
        let total = ms(&self.total);
        let parts = [("GPU matmul", ms(&self.gpu_matmul)), ("CPU matmul", ms(&self.cpu_matmul)), ("DeltaNet recurrence", ms(&self.deltanet)), ("attention", ms(&self.attention))];
        let known: f64 = parts.iter().map(|p| p.1).sum();
        let mut out = format!("forward pass {total:.0} ms:");
        for (name, t) in parts.iter().chain([("other (norms, copies, embeddings)", total - known)].iter()) {
            out.push_str(&format!("\n  {name:<34} {t:>8.0} ms  {:>5.1}%", 100.0 * t / total.max(1e-9)));
        }
        let moe = ms(&self.moe);
        if moe > 0.0 {
            out.push_str(&format!("\n  (of which MoE layers, GPU+CPU          {moe:>8.0} ms  {:>5.1}%)", 100.0 * moe / total.max(1e-9)));
            let ce = ms(&self.cpu_experts);
            let ro = ms(&self.router);
            out.push_str(&format!("\n  (of which CPU experts                  {ce:>8.0} ms  {:>5.1}%)", 100.0 * ce / total.max(1e-9)));
            out.push_str(&format!("\n  (of which routers                      {ro:>8.0} ms  {:>5.1}%)", 100.0 * ro / total.max(1e-9)));
        }
        let mtp = ms(&self.mtp);
        if mtp > 0.0 {
            out.push_str(&format!("\n  (of which the MTP draft block      {mtp:>8.0} ms  {:>5.1}%)", 100.0 * mtp / total.max(1e-9)));
        }
        out
    }
}

pub struct Model<'a> {
    pub file: &'a GgufFile,
    pub cfg: ModelConfig,
    pub opt: Options,
    pub accel: Option<&'a dyn Accel>,
    pub profile: Profile,
    /// Small f32 tensors (norms, gates) read once from the file.
    vectors: std::sync::RwLock<std::collections::HashMap<String, Vec<f32>>>,
}

/// Per-sequence state: the KV cache of each attention layer and the recurrent
/// state of each DeltaNet layer.
pub struct State {
    /// Identifies this conversation, so a GPU KV cache knows whose positions it holds.
    pub id: u64,
    pub pos: usize,
    pub layers: Vec<LayerState>,
}

static NEXT_STATE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub enum LayerState {
    /// f16 K and V for every past position, `n_head_kv * head_dim` values per
    /// position. Stays empty when the GPU holds this layer's KV cache.
    Attention { k: Vec<f16>, v: Vec<f16> },
    /// `s`: one [key_dim x value_dim] matrix per value head.
    /// `conv`: the last (kernel - 1) qkv inputs, oldest first.
    DeltaNet { s: Vec<f32>, conv: Vec<f32> },
}

impl State {
    /// A copy under a new id: an independent conversation that continues from
    /// the same point. The device state, if any, has to be put back separately
    /// (`Accel::unpark` with the new id).
    pub fn fork(&self) -> Self {
        Self { id: NEXT_STATE_ID.fetch_add(1, Ordering::Relaxed), pos: self.pos, layers: self.layers.clone() }
    }

    pub fn new(cfg: &ModelConfig) -> Self {
        // Qwen4's state is all on the device.
        let on_device = cfg.qwen4.is_some();
        let dv = cfg.ssm_inner / cfg.ssm_dt_rank;
        let layers = (0..cfg.n_layers)
            .map(|i| match cfg.layer_kind(i) {
                LayerKind::Attention => LayerState::Attention { k: Vec::new(), v: Vec::new() },
                _ if on_device => LayerState::DeltaNet { s: Vec::new(), conv: Vec::new() },
                _ => {
                    let conv_ch = 2 * cfg.ssm_groups * cfg.ssm_state + cfg.ssm_inner;
                    LayerState::DeltaNet {
                        s: vec![0.0; cfg.ssm_dt_rank * cfg.ssm_state * dv],
                        conv: vec![0.0; cfg.ssm_conv_kernel.saturating_sub(1) * conv_ch],
                    }
                }
            })
            .collect();
        Self { id: NEXT_STATE_ID.fetch_add(1, Ordering::Relaxed), pos: 0, layers }
    }

    /// Bytes of KV cache held in RAM (layers whose cache is on the GPU hold none).
    pub fn ram_kv_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Attention { k, v } => (k.len() + v.len()) * 2,
                _ => 0,
            })
            .sum()
    }
}

impl<'a> Model<'a> {
    pub fn new(file: &'a GgufFile, opt: Options) -> Result<Self> {
        let cfg = ModelConfig::from_header(&file.header)?;
        ensure!(cfg.ssm_inner % cfg.ssm_dt_rank == 0, "ssm.inner_size {} is not divisible by {} value heads", cfg.ssm_inner, cfg.ssm_dt_rank);
        ensure!(cfg.ssm_dt_rank % cfg.ssm_groups == 0, "{} value heads cannot share {} key heads evenly", cfg.ssm_dt_rank, cfg.ssm_groups);
        ensure!(cfg.n_head % cfg.n_head_kv == 0, "{} query heads cannot share {} KV heads evenly", cfg.n_head, cfg.n_head_kv);
        ensure!(cfg.ssm_conv_kernel >= 2, "conv kernel {} is too small (need at least 2)", cfg.ssm_conv_kernel);
        ensure!(cfg.rope_dims <= cfg.head_dim && cfg.rope_dims % 2 == 0, "RoPE dims {} don't fit head size {}", cfg.rope_dims, cfg.head_dim);
        Ok(Self { cfg, file, opt, accel: None, profile: Profile::default(), vectors: Default::default() })
    }

    fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        self.file.tensor_data(name)
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>> {
        if let Some(v) = self.vectors.read().ok().and_then(|c| c.get(name).cloned()) {
            return Ok(v);
        }
        let v = self.read_vector(name)?;
        if let Ok(mut c) = self.vectors.write() {
            c.insert(name.to_string(), v.clone());
        }
        Ok(v)
    }

    fn read_vector(&self, name: &str) -> Result<Vec<f32>> {
        let (t, d) = self.tensor(name)?;
        let n = t.n_elements() as usize;
        let mut out = vec![0.0; n];
        ops::row_to_f32(t.ty, d, n, 0, &mut out).with_context(|| format!("reading {name}"))?;
        Ok(out)
    }

    fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        if let Some(r) = self.accel.and_then(|a| a.matvec(name, x)) {
            Profile::add(&self.profile.gpu_matmul, t0);
            return r.with_context(|| format!("GPU matvec {name}"));
        }
        let (t, d) = self.tensor(name)?;
        if let Some(r) = self.split(name, t, d, std::slice::from_ref(&x.to_vec())) {
            Profile::add(&self.profile.cpu_matmul, t0);
            return r.map(|mut v| v.remove(0));
        }
        let mut out = vec![0.0; t.rows() as usize];
        ops::matvec(t.ty, d, t.rows() as usize, t.cols() as usize, x, &mut out).with_context(|| format!("matvec {name} {:?}", t.dims))?;
        Profile::add(&self.profile.cpu_matmul, t0);
        Ok(out)
    }

    /// One product per input vector, reading the weights once for the whole batch.
    fn matmul(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if xs.len() == 1 {
            return Ok(vec![self.matvec(name, &xs[0])?]);
        }
        let t0 = Instant::now();
        if let Some(r) = self.accel.and_then(|a| a.matmul(name, xs)) {
            Profile::add(&self.profile.gpu_matmul, t0);
            return r.with_context(|| format!("GPU matmul {name} on {} vectors", xs.len()));
        }
        let (t, d) = self.tensor(name)?;
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        if let Some(r) = self.split(name, t, d, xs) {
            Profile::add(&self.profile.cpu_matmul, t0);
            return r;
        }
        if matches!(t.ty, GgmlType::Q4K | GgmlType::Q6K) {
            let r = crate::kquant::matmul(t.ty == GgmlType::Q6K, d, rows, cols, xs).with_context(|| format!("matmul {name} {:?} on {} vectors", t.dims, xs.len()));
            Profile::add(&self.profile.cpu_matmul, t0);
            return r;
        }
        if t.ty == GgmlType::Q8_0 {
            let r = crate::q8::matmul(d, rows, cols, xs).with_context(|| format!("matmul {name} {:?} on {} vectors", t.dims, xs.len()));
            Profile::add(&self.profile.cpu_matmul, t0);
            return r;
        }
        xs.iter().map(|x| self.matvec(name, x)).collect()
    }

    /// Row sharing: when the accelerator holds pinned rows of this Q8_0 matrix,
    /// it computes the last rows while the CPU computes the first ones.
    fn split(&self, name: &str, t: &TensorInfo, d: &[u8], xs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>>> {
        if t.ty != GgmlType::Q8_0 {
            return None;
        }
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let rb = cols / crate::q8::BLOCK * crate::q8::BLOCK_BYTES;
        let cpu = |r: usize| -> Result<Vec<Vec<f32>>> {
            ensure!(r <= rows, "{name}: CPU part of {r} rows, matrix has {rows}");
            if r == 0 {
                return Ok(vec![Vec::new(); xs.len()]);
            }
            crate::q8::matmul(&d[..r * rb], r, cols, xs).with_context(|| format!("CPU rows 0..{r} of {name}"))
        };
        self.accel.and_then(|a| a.split_matmul(name, xs, &cpu)).map(|r| r.with_context(|| format!("shared product {name}")))
    }

    /// Several projections of the same inputs; batched on the device when it
    /// holds all of them. Checks each output's length.
    fn project_many(&self, names: &[&str], xs: &[Vec<f32>], wants: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        let t0 = Instant::now();
        if let Some(r) = self.accel.and_then(|a| a.matmul_many(names, xs)) {
            Profile::add(&self.profile.gpu_matmul, t0);
            let outs = r.with_context(|| format!("GPU matmul of {names:?}"))?;
            ensure!(outs.len() == names.len(), "{} results for {} matrices", outs.len(), names.len());
            for ((ys, name), want) in outs.iter().zip(names).zip(wants) {
                ensure!(ys.len() == xs.len() && ys.iter().all(|y| y.len() == *want), "{name} gives the wrong output shape, expected {want} values per input");
            }
            return Ok(outs);
        }
        names.iter().zip(wants).map(|(n, w)| self.project(n, xs, *w)).collect()
    }

    /// matmul, then check every output has the length the architecture expects.
    fn project(&self, name: &str, xs: &[Vec<f32>], want: usize) -> Result<Vec<Vec<f32>>> {
        let ys = self.matmul(name, xs)?;
        ensure!(ys.len() == xs.len(), "{name} returned {} outputs for {} inputs", ys.len(), xs.len());
        if let Some(y) = ys.iter().find(|y| y.len() != want) {
            bail!("{name} gives {} values, expected {want}", y.len());
        }
        Ok(ys)
    }

    fn norm(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let w = self.vector(name)?;
        xs.iter()
            .map(|x| {
                ensure!(w.len() == x.len(), "{name} has {} weights for a vector of {}", w.len(), x.len());
                let mut out = vec![0.0; x.len()];
                ops::rmsnorm(x, &w, self.cfg.rms_eps, &mut out);
                Ok(out)
            })
            .collect()
    }

    pub fn embed(&self, token: u32) -> Result<Vec<f32>> {
        let (t, d) = self.tensor("token_embd.weight")?;
        if token as u64 >= t.rows() {
            bail!("token id {token} is outside the vocabulary of {}", t.rows());
        }
        let mut out = vec![0.0; t.cols() as usize];
        ops::row_to_f32(t.ty, d, t.cols() as usize, token as usize, &mut out)?;
        Ok(out)
    }

    /// One product per input for expert `e` of a stacked expert tensor
    /// (`[cols, rows, n_expert]`), reading only that expert's bytes.
    pub fn expert_matmul(&self, name: &str, e: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let (t, d) = self.tensor(name)?;
        ensure!(t.dims.len() == 3, "{name} is not a stacked expert tensor: dims {:?}", t.dims);
        let (cols, rows, n) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
        ensure!(e < n, "{name}: expert {e} out of {n}");
        let per = d.len() / n;
        let w = &d[e * per..(e + 1) * per];
        match t.ty {
            GgmlType::Q4K | GgmlType::Q6K => crate::kquant::matmul(t.ty == GgmlType::Q6K, w, rows, cols, xs),
            GgmlType::Q8_0 => crate::q8::matmul(w, rows, cols, xs),
            other => bail!("{name}: expert weights of type {other:?} are not supported"),
        }
        .with_context(|| format!("{name}, expert {e}"))
    }

    /// See the free function `experts_cpu`.
    pub fn experts_cpu(&self, layer: usize, xs: &[Vec<f32>], routes: &[Routes]) -> Result<Vec<Vec<f32>>> {
        experts_cpu(self.file, self.cfg.hidden, layer, xs, routes)
    }

    /// The router: softmax over all experts, the top `n_expert_used`, weights
    /// renormalized to sum to 1 (unless --moe-norm-topk false).
    fn route(&self, layer: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<(u32, f32)>>> {
        let logits = self.project(&format!("blk.{layer}.ffn_gate_inp.weight"), xs, self.cfg.n_expert)?;
        self.route_logits(layer, logits)
    }

    /// Top-k routing from router logits (see `route`).
    fn route_logits(&self, layer: usize, logits: Vec<Vec<f32>>) -> Result<Vec<Vec<(u32, f32)>>> {
        let c = &self.cfg;
        ensure!(logits.iter().all(|l| l.len() == c.n_expert), "layer {layer}: router gave logits of the wrong size (expected {})", c.n_expert);
        top_experts(logits, c.n_expert_used, self.opt.moe_norm_topk).with_context(|| format!("layer {layer}"))
    }

    /// sigmoid(gate_inp_shexp . x) per token: the shared expert's scale.
    fn shared_scale(&self, layer: usize, xs: &[Vec<f32>]) -> Result<Vec<f32>> {
        let sg = self.vector(&format!("blk.{layer}.ffn_gate_inp_shexp.weight"))?;
        ensure!(sg.len() == self.cfg.hidden, "layer {layer}: shared expert gate has {} weights", sg.len());
        Ok(xs.iter().map(|x| ops::sigmoid(x.iter().zip(&sg).map(|(a, b)| a * b).sum())).collect())
    }

    /// Mixture-of-experts FFN: routed experts plus a shared expert scaled by
    /// sigmoid(gate_inp_shexp . x).
    fn moe(&self, layer: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let p = format!("blk.{layer}.");
        let t_r = Instant::now();
        let routes = self.route(layer, xs)?;
        Profile::add(&self.profile.router, t_r);
        let shared_scale = self.shared_scale(layer, xs)?;
        if let Some(a) = self.accel {
            let cpu = |r: &[Vec<(u32, f32)>]| -> Result<Vec<Vec<f32>>> {
                let t0 = Instant::now();
                let out = self.experts_cpu(layer, xs, r);
                Profile::add(&self.profile.cpu_matmul, t0);
                Profile::add(&self.profile.cpu_experts, t0);
                out
            };
            let t0 = Instant::now();
            if let Some(r) = a.moe(layer, xs, &routes, &shared_scale, &cpu) {
                Profile::add(&self.profile.moe, t0);
                return r.with_context(|| format!("layer {layer} MoE on GPU + CPU"));
            }
        }
        let t0 = Instant::now();
        let mut out = self.experts_cpu(layer, xs, &routes)?;
        let mut g = self.project(&format!("{p}ffn_gate_shexp.weight"), xs, self.cfg.shared_ffn)?;
        let u = self.project(&format!("{p}ffn_up_shexp.weight"), xs, self.cfg.shared_ffn)?;
        for (gi, ui) in g.iter_mut().zip(&u) {
            ops::swiglu(gi, ui);
        }
        let s = self.project(&format!("{p}ffn_down_shexp.weight"), &g, self.cfg.hidden)?;
        for ((o, sv), sc) in out.iter_mut().zip(&s).zip(&shared_scale) {
            for (a, b) in o.iter_mut().zip(sv) {
                *a += sc * b;
            }
        }
        Profile::add(&self.profile.moe, t0);
        Ok(out)
    }

    pub fn ffn(&self, layer: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if self.cfg.is_moe() {
            return self.moe(layer, xs);
        }
        let p = format!("blk.{layer}.");
        let mut gates = self.project(&format!("{p}ffn_gate.weight"), xs, self.cfg.ffn)?;
        let ups = self.project(&format!("{p}ffn_up.weight"), xs, self.cfg.ffn)?;
        for (g, u) in gates.iter_mut().zip(&ups) {
            ops::swiglu(g, u);
        }
        self.project(&format!("{p}ffn_down.weight"), &gates, self.cfg.hidden)
    }

    pub fn logits(&self, x: &[f32]) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let h = self.norm("output_norm.weight", &[x.to_vec()])?;
        let l = self.project("output.weight", &h, self.cfg.vocab)?.remove(0);
        Profile::add(&self.profile.total, t0);
        Ok(l)
    }

    /// Gated DeltaNet for a run of consecutive tokens.
    ///
    /// The projections run as one batch. The recurrence then runs token by token:
    /// 1. qkv goes through a causal depthwise conv (kernel 4) and SiLU.
    /// 2. q and k are L2-normalised per head; q is scaled by 1/sqrt(dk).
    /// 3. Per value head: beta = sigmoid(b), decay = exp(A * softplus(a + dt_bias)),
    ///    S = decay * S;  S += k (x) (beta * (v - S^T k));  o = S^T q.
    /// 4. o = RMSNorm(o) * silu(z) per head; all o go through W_out as one batch.
    ///
    /// With `save_after = Some(i)`, also returns a copy of (S, conv) right after token i.
    fn deltanet(&self, layer: usize, xs: &[Vec<f32>], st: &mut LayerState, save_after: Option<usize>) -> Result<(Vec<Vec<f32>>, Option<DeltaSnap>)> {
        let c = &self.cfg;
        let p = format!("blk.{layer}.");
        let (nk, dk, nv) = (c.ssm_groups, c.ssm_state, c.ssm_dt_rank);
        let dv = c.ssm_inner / nv;
        let key_dim = nk * dk;
        let ch = 2 * key_dim + c.ssm_inner;
        let kernel = c.ssm_conv_kernel;

        let LayerState::DeltaNet { s, conv } = st else {
            bail!("layer {layer}: state is not DeltaNet state");
        };
        ensure!(s.len() == nv * dk * dv, "layer {layer}: DeltaNet state has {} floats, expected {}", s.len(), nv * dk * dv);
        ensure!(conv.len() == (kernel - 1) * ch, "layer {layer}: conv window has {} floats, expected {}", conv.len(), (kernel - 1) * ch);

        let names = [format!("{p}attn_qkv.weight"), format!("{p}attn_gate.weight"), format!("{p}ssm_beta.weight"), format!("{p}ssm_alpha.weight")];
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let [qkvs, zs, bs, as_]: [Vec<Vec<f32>>; 4] =
            self.project_many(&refs, xs, &[ch, c.ssm_inner, nv, nv])?.try_into().map_err(|_| anyhow::anyhow!("layer {layer}: wrong number of DeltaNet projections"))?;
        let a_neg = self.vector(&format!("{p}ssm_a"))?;
        let dt_bias = self.vector(&format!("{p}ssm_dt.bias"))?;
        let conv_w = self.vector(&format!("{p}ssm_conv1d.weight"))?;
        let norm_w = self.vector(&format!("{p}ssm_norm.weight"))?;
        ensure!(a_neg.len() == nv && dt_bias.len() == nv, "layer {layer}: ssm_a/ssm_dt.bias should have {nv} values");
        ensure!(conv_w.len() == ch * kernel, "layer {layer}: ssm_conv1d has {} weights, expected {}", conv_w.len(), ch * kernel);
        ensure!(norm_w.len() == dv, "layer {layer}: ssm_norm has {} weights, expected {dv}", norm_w.len());

        let group = nv / nk;
        let scale = 1.0 / (dk as f32).sqrt();
        let t_rec = Instant::now();
        let mut outs = Vec::with_capacity(xs.len());
        let mut mixed = vec![0.0f32; ch];
        let mut snap = None;
        for (ti, ((qkv, z), (b, a))) in qkvs.iter().zip(&zs).zip(bs.iter().zip(&as_)).enumerate() {
            // Causal conv: tap kernel-1 multiplies the current input, tap 0 the oldest.
            for (j, m) in mixed.iter_mut().enumerate() {
                let w = &conv_w[j * kernel..(j + 1) * kernel];
                let mut acc = w[kernel - 1] * qkv[j];
                for t in 0..kernel - 1 {
                    acc += w[t] * conv[t * ch + j];
                }
                *m = ops::silu(acc);
            }
            conv.copy_within(ch.., 0);
            conv[(kernel - 2) * ch..].copy_from_slice(qkv);

            let (q, rest) = mixed.split_at_mut(key_dim);
            let (k, v) = rest.split_at_mut(key_dim);
            for h in 0..nk {
                ops::l2norm(&mut q[h * dk..(h + 1) * dk], 1e-6);
                ops::l2norm(&mut k[h * dk..(h + 1) * dk], 1e-6);
                q[h * dk..(h + 1) * dk].iter_mut().for_each(|v| *v *= scale);
            }

            // Heads are independent, so they run in parallel on the CPU thread pool.
            let (q, k, v) = (&*q, &*k, &*v);
            let (head_map, eps) = (self.opt.head_map, c.rms_eps);
            let mut o = vec![0.0f32; nv * dv];
            s.par_chunks_mut(dk * dv).zip(o.par_chunks_mut(dv)).enumerate().for_each(|(h, (sh, oh))| {
                let kh = match head_map {
                    HeadMap::Interleave => h / group,
                    HeadMap::Tile => h % nk,
                };
                let qh = &q[kh * dk..(kh + 1) * dk];
                let khv = &k[kh * dk..(kh + 1) * dk];
                let vh = &v[h * dv..(h + 1) * dv];
                let beta = ops::sigmoid(b[h]);
                let decay = (a_neg[h] * ops::softplus(a[h] + dt_bias[h])).exp();

                sh.iter_mut().for_each(|v| *v *= decay);
                // delta = beta * (v - S^T k)
                let mut delta = vh.to_vec();
                for (i, &ki) in khv.iter().enumerate() {
                    for (d, r) in delta.iter_mut().zip(&sh[i * dv..(i + 1) * dv]) {
                        *d -= r * ki;
                    }
                }
                delta.iter_mut().for_each(|d| *d *= beta);
                // S += k (x) delta, then o = S^T q
                for (i, (&ki, &qi)) in khv.iter().zip(qh).enumerate() {
                    for ((r, d), out) in sh[i * dv..(i + 1) * dv].iter_mut().zip(&delta).zip(oh.iter_mut()) {
                        *r += ki * d;
                        *out += *r * qi;
                    }
                }
                // Gated RMSNorm on this head.
                let mut normed = vec![0.0f32; dv];
                ops::rmsnorm(oh, &norm_w, eps, &mut normed);
                for ((out, n), zv) in oh.iter_mut().zip(&normed).zip(&z[h * dv..(h + 1) * dv]) {
                    *out = n * ops::silu(*zv);
                }
            });
            outs.push(o);
            if save_after == Some(ti) {
                snap = Some((s.clone(), conv.clone()));
            }
        }
        Profile::add(&self.profile.deltanet, t_rec);
        Ok((self.project(&format!("{p}ssm_out.weight"), &outs, c.hidden)?, snap))
    }

    /// Gated attention for a run of consecutive tokens starting at position `pos0`.
    ///
    /// q and its output gate come from attn_q; q and k get a per-head RMSNorm and
    /// RoPE on their first `rope_dims` values; 16 query heads share 4 KV heads.
    /// Each token attends to the cache up to and including itself (causal), and
    /// its output is multiplied by sigmoid(gate) before attn_output.
    ///
    /// The KV cache is f16. It lives in VRAM, with attention computed by the GPU,
    /// when the accelerator holds this layer; otherwise it lives in RAM and the
    /// CPU thread pool computes attention with one task per head.
    fn attention(&self, layer: usize, xs: &[Vec<f32>], pos0: usize, seq: u64, st: &mut LayerState) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let p = format!("blk.{layer}.");
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);

        let names = [format!("{p}attn_q.weight"), format!("{p}attn_k.weight"), format!("{p}attn_v.weight")];
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let [qgs, mut ks, vs]: [Vec<Vec<f32>>; 3] =
            self.project_many(&refs, xs, &[2 * nh * hd, nkv * hd, nkv * hd])?.try_into().map_err(|_| anyhow::anyhow!("layer {layer}: wrong number of attention projections"))?;
        let qn = self.vector(&format!("{p}attn_q_norm.weight"))?;
        let kn = self.vector(&format!("{p}attn_k_norm.weight"))?;
        ensure!(qn.len() == hd && kn.len() == hd, "layer {layer}: q/k norm should have {hd} weights");

        // Split q from its gate, then norm and rotate q and k.
        let mut tmp = vec![0.0f32; hd];
        let mut qs = Vec::with_capacity(xs.len());
        let mut gates = Vec::with_capacity(xs.len());
        for (t, (qg, k)) in qgs.iter().zip(ks.iter_mut()).enumerate() {
            let pos = pos0 + t;
            let (mut q, gate) = match self.opt.q_layout {
                QLayout::PerHead => {
                    let mut q = Vec::with_capacity(nh * hd);
                    let mut g = Vec::with_capacity(nh * hd);
                    for h in 0..nh {
                        q.extend_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
                        g.extend_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
                    }
                    (q, g)
                }
                QLayout::Halves => (qg[..nh * hd].to_vec(), qg[nh * hd..].to_vec()),
            };
            for h in 0..nh {
                let head = &mut q[h * hd..(h + 1) * hd];
                ops::rmsnorm(head, &qn, c.rms_eps, &mut tmp);
                head.copy_from_slice(&tmp);
                ops::rope(head, pos, c.rope_dims, c.rope_base);
            }
            for h in 0..nkv {
                let head = &mut k[h * hd..(h + 1) * hd];
                ops::rmsnorm(head, &kn, c.rms_eps, &mut tmp);
                head.copy_from_slice(&tmp);
                ops::rope(head, pos, c.rope_dims, c.rope_base);
            }
            qs.push(q);
            gates.push(gate);
        }

        let t_att = Instant::now();
        let mut outs = match self.accel.and_then(|a| a.attention(layer, seq, pos0, &qs, &ks, &vs)) {
            Some(r) => r.with_context(|| format!("GPU attention, layer {layer}"))?,
            None => self.attention_cpu(layer, pos0, &qs, &ks, &vs, st)?,
        };
        ensure!(outs.len() == xs.len(), "layer {layer}: attention returned {} outputs for {} tokens", outs.len(), xs.len());
        for (out, gate) in outs.iter_mut().zip(&gates) {
            ensure!(out.len() == nh * hd, "layer {layer}: attention output has {} values, expected {}", out.len(), nh * hd);
            for (o, g) in out.iter_mut().zip(gate) {
                *o *= ops::sigmoid(*g);
            }
        }
        Profile::add(&self.profile.attention, t_att);
        self.project(&format!("{p}attn_output.weight"), &outs, c.hidden)
    }

    /// Attention on the CPU with an f16 KV cache in RAM, one thread-pool task per head.
    fn attention_cpu(&self, layer: usize, pos0: usize, qs: &[Vec<f32>], ks: &[Vec<f32>], vs: &[Vec<f32>], st: &mut LayerState) -> Result<Vec<Vec<f32>>> {
        use half::slice::HalfFloatSliceExt;
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let LayerState::Attention { k: kc, v: vc } = st else {
            bail!("layer {layer}: state is not an attention KV cache");
        };
        ensure!(kc.len() == pos0 * nkv * hd, "layer {layer}: KV cache holds {} positions but the next one is {pos0}", kc.len() / (nkv * hd));

        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut outs = Vec::with_capacity(qs.len());
        for (t, ((q, k), v)) in qs.iter().zip(ks).zip(vs).enumerate() {
            let start = kc.len();
            kc.resize(start + nkv * hd, f16::ZERO);
            vc.resize(start + nkv * hd, f16::ZERO);
            kc[start..].convert_from_f32_slice(k);
            vc[start..].convert_from_f32_slice(v);

            let n_pos = pos0 + t + 1;
            let (kc, vc) = (&*kc, &*vc);
            let mut out = vec![0.0f32; nh * hd];
            out.par_chunks_mut(hd).enumerate().for_each(|(h, oh)| {
                let kvh = h / group;
                let qh = &q[h * hd..(h + 1) * hd];
                let mut row = vec![0.0f32; hd];
                let mut scores = vec![0.0f32; n_pos];
                for (j, sc) in scores.iter_mut().enumerate() {
                    kc[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd].convert_to_f32_slice(&mut row);
                    *sc = qh.iter().zip(&row).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                ops::softmax(&mut scores);
                for (j, &w) in scores.iter().enumerate() {
                    vc[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd].convert_to_f32_slice(&mut row);
                    for (o, vv) in oh.iter_mut().zip(&row) {
                        *o += w * vv;
                    }
                }
            });
            outs.push(out);
        }
        Ok(outs)
    }

    /// One token through every layer; returns logits.
    pub fn forward(&self, state: &mut State, token: u32) -> Result<Vec<f32>> {
        self.forward_batch(state, &[token])
    }

    /// A run of consecutive tokens through every layer as one batch (each weight
    /// matrix is read once for the whole run). Returns the logits after the last token.
    pub fn forward_batch(&self, state: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        let (xs, _) = self.run_layers(state, tokens, None)?;
        let last = xs.last().context("no hidden state after the last layer")?;
        let logits = self.logits(last)?;
        ensure!(logits.iter().all(|v| v.is_finite()), "logits contain NaN or inf at position {}", state.pos - 1);
        Ok(logits)
    }

    /// DeltaNet on the device, timed; `None` when the device doesn't run it.
    fn gpu_deltanet(&self, layer: usize, seq: u64, pos0: usize, xs: &[Vec<f32>]) -> Option<(Result<Vec<Vec<f32>>>, Instant)> {
        let t0 = Instant::now();
        self.accel.and_then(|a| a.deltanet(layer, seq, pos0, xs)).map(|r| (r, t0))
    }

    /// Runs tokens through all layers. Returns each token's hidden state after
    /// the last layer (before the final norm), and, when `save_after` is given,
    /// a checkpoint of the recurrent state right after that token, so the
    /// tokens after it can be undone with `rollback`.
    pub fn run_layers(&self, state: &mut State, tokens: &[u32], save_after: Option<usize>) -> Result<(Vec<Vec<f32>>, Checkpoint)> {
        ensure!(!tokens.is_empty(), "run_layers got no tokens");
        self.cfg.ensure_runnable()?;
        ensure!(state.layers.len() == self.cfg.n_layers, "state has {} layers, model has {}", state.layers.len(), self.cfg.n_layers);
        if let Some(i) = save_after {
            ensure!(i < tokens.len(), "checkpoint after token {i} of a batch of {}", tokens.len());
        }
        let pos0 = state.pos;
        let t_total = Instant::now();
        let mut xs = tokens.iter().map(|&t| self.embed(t)).collect::<Result<Vec<_>>>()?;
        if self.cfg.is_moe() {
            if let Some(a) = self.accel {
                if let Some(r) = a.res_begin(&xs) {
                    r.context("starting a resident GPU pass")?;
                    let (xs, device) = self.run_layers_resident(a, state, tokens.len(), pos0, save_after.is_some())?;
                    state.pos += tokens.len();
                    Profile::add(&self.profile.total, t_total);
                    let snaps = (0..self.cfg.n_layers).map(|_| None).collect();
                    return Ok((xs, Checkpoint { snaps, base: pos0, cpu_after: None, device, device_dn: true }));
                }
            }
        }
        let mut cp = Checkpoint { snaps: Vec::with_capacity(self.cfg.n_layers), base: pos0, cpu_after: save_after, device: 0, device_dn: false };
        for i in 0..self.cfg.n_layers {
            let kind = self.cfg.layer_kind(i);
            let p = format!("blk.{i}.");
            let hs = self.norm(&format!("{p}attn_norm.weight"), &xs)?;
            let mixed = match kind {
                LayerKind::DeltaNet => match self.gpu_deltanet(i, state.id, pos0, &hs) {
                    Some((r, t0)) => {
                        if save_after.is_some() {
                            bail!("layer {i}: drafts of {} tokens are too many to verify on the GPU path (at most 8 per pass)", tokens.len());
                        }
                        cp.snaps.push(None);
                        let r = r.with_context(|| format!("layer {i} DeltaNet on the GPU"));
                        Profile::add(&self.profile.deltanet, t0);
                        r
                    }
                    None => self.deltanet(i, &hs, &mut state.layers[i], save_after).map(|(o, snap)| {
                        cp.snaps.push(snap);
                        o
                    }),
                },
                LayerKind::Attention => {
                    cp.snaps.push(None);
                    self.attention(i, &hs, pos0, state.id, &mut state.layers[i])
                }
                LayerKind::NextN => bail!("layer {i} is the MTP block and is not part of the main pass"),
            }
            .with_context(|| format!("layer {i} ({kind:?}) at positions {pos0}..{}", pos0 + tokens.len()))?;
            for (t, (x, m)) in xs.iter_mut().zip(&mixed).enumerate() {
                check_finite(m, i, kind, "mixer output", pos0 + t)?;
                add(x, m);
            }
            let hs = self.norm(&format!("{p}post_attention_norm.weight"), &xs)?;
            let fs = self.ffn(i, &hs).with_context(|| format!("layer {i} FFN at positions {pos0}..{}", pos0 + tokens.len()))?;
            for (t, (x, f)) in xs.iter_mut().zip(&fs).enumerate() {
                check_finite(f, i, kind, "FFN output", pos0 + t)?;
                add(x, f);
            }
            if self.opt.trace {
                let last = xs.len() - 1;
                eprintln!(
                    "  pos {:>4} layer {:>2} {:<9} rms {:>9.4}  mixer {:>9.4}  ffn {:>9.4}",
                    pos0 + last,
                    i,
                    format!("{kind:?}"),
                    rms(&xs[last]),
                    rms(&mixed[last]),
                    rms(&fs[last])
                );
            }
        }
        state.pos += tokens.len();
        Profile::add(&self.profile.total, t_total);
        Ok((xs, cp))
    }

    /// `run_layers` with the hidden states kept on the device (`res_begin` was
    /// called). Per MoE layer only the normed input and router logits come
    /// back (routing and the CPU experts need them); DeltaNet layers, norms and
    /// residual adds stay on the device. NaN/inf checks run on what comes back:
    /// the MoE input of layer i covers the residual after layer i's mixer.
    /// With `snapshot`, the device keeps DeltaNet states for undoing this
    /// pass's tokens; the second value is how many positions after pos0 it can
    /// restore (the least over all DeltaNet layers).
    fn run_layers_resident(&self, a: &dyn Accel, state: &mut State, n: usize, pos0: usize, snapshot: bool) -> Result<(Vec<Vec<f32>>, usize)> {
        let mut restorable = usize::MAX;
        for i in 0..self.cfg.n_layers {
            let kind = self.cfg.layer_kind(i);
            let p = format!("blk.{i}.");
            let span = || format!("layer {i} ({kind:?}) at positions {pos0}..{}", pos0 + n);
            match kind {
                LayerKind::DeltaNet => {
                    let t0 = Instant::now();
                    restorable = restorable.min(a.res_deltanet(i, state.id, pos0, snapshot).with_context(span)?);
                    Profile::add(&self.profile.deltanet, t0);
                }
                LayerKind::Attention => {
                    let (hs, _) = a.res_norm(&format!("{p}attn_norm.weight"), None).with_context(span)?;
                    let mixed = self.attention(i, &hs, pos0, state.id, &mut state.layers[i]).with_context(span)?;
                    for (t, m) in mixed.iter().enumerate() {
                        check_finite(m, i, kind, "mixer output", pos0 + t)?;
                    }
                    a.res_add(&mixed).with_context(span)?;
                }
                LayerKind::NextN => bail!("layer {i} is the MTP block and is not part of the main pass"),
            }
            let t_r = Instant::now();
            let (hs, logits) = a.res_norm(&format!("{p}post_attention_norm.weight"), Some(&format!("{p}ffn_gate_inp.weight"))).with_context(span)?;
            for (t, h) in hs.iter().enumerate() {
                check_finite(h, i, kind, "FFN input (the residual after the mixer)", pos0 + t)?;
            }
            let routes = self.route_logits(i, logits.context("the device returned no router logits")?).with_context(span)?;
            Profile::add(&self.profile.router, t_r);
            let shared_scale = self.shared_scale(i, &hs)?;
            let hs_ref = &hs;
            let cpu = |r: &[Vec<(u32, f32)>]| -> Result<Vec<Vec<f32>>> {
                let t0 = Instant::now();
                let out = self.experts_cpu(i, hs_ref, r);
                Profile::add(&self.profile.cpu_matmul, t0);
                Profile::add(&self.profile.cpu_experts, t0);
                out
            };
            let t0 = Instant::now();
            a.res_moe(i, &hs, &routes, &shared_scale, &cpu).with_context(|| format!("layer {i} MoE on GPU + CPU at positions {pos0}..{}", pos0 + n))?;
            Profile::add(&self.profile.moe, t0);
            if self.opt.trace {
                let xs = a.res_peek()?;
                let last = xs.len() - 1;
                eprintln!("  pos {:>4} layer {:>2} {:<9} rms {:>9.4}  (resident)", pos0 + last, i, format!("{kind:?}"), rms(&xs[last]));
            }
        }
        let xs = a.res_end()?;
        ensure!(xs.len() == n, "the resident pass returned {} hidden states for {n} tokens", xs.len());
        for (t, x) in xs.iter().enumerate() {
            ensure!(x.iter().all(|v| v.is_finite()), "the hidden state after the last layer has NaN or inf at position {}", pos0 + t);
        }
        Ok((xs, if restorable == usize::MAX { 0 } else { restorable }))
    }

    /// Logits for several hidden states, reading the output head once.
    pub fn logits_batch(&self, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let t0 = Instant::now();
        let hs = self.norm("output_norm.weight", xs)?;
        let ls = self.project("output.weight", &hs, self.cfg.vocab)?;
        ensure!(ls.iter().flatten().all(|v| v.is_finite()), "logits contain NaN or inf");
        Profile::add(&self.profile.total, t0);
        Ok(ls)
    }

    /// Undoes the tokens after a checkpoint: restores DeltaNet states, cuts the KV
    /// caches back to `pos` positions, and sets the position to `pos`.
    pub fn rollback(&self, state: &mut State, cp: Checkpoint, pos: usize) -> Result<()> {
        ensure!(pos <= state.pos, "rollback to position {pos}, but the state is only at {}", state.pos);
        ensure!(cp.restores(pos), "the checkpoint of the pass at position {} can't restore position {pos}", cp.base);
        ensure!(cp.snaps.len() == state.layers.len(), "checkpoint has {} layers, state has {}", cp.snaps.len(), state.layers.len());
        let row = self.cfg.n_head_kv * self.cfg.head_dim;
        for (i, (layer, snap)) in state.layers.iter_mut().zip(cp.snaps).enumerate() {
            match (layer, snap) {
                (LayerState::DeltaNet { s, conv }, Some((s2, c2))) => {
                    *s = s2;
                    *conv = c2;
                }
                // The device restores its own DeltaNet layers (rollback_kv below).
                (LayerState::DeltaNet { .. }, None) if cp.device_dn => {}
                (LayerState::DeltaNet { .. }, None) => bail!("layer {i}: checkpoint has no DeltaNet snapshot"),
                (LayerState::Attention { k, v }, _) => {
                    // Empty when the GPU holds this layer's cache.
                    if !k.is_empty() {
                        k.truncate(pos * row);
                        v.truncate(pos * row);
                    }
                }
            }
        }
        if let Some(a) = self.accel {
            a.rollback_kv(state.id, pos).context("rolling back the GPU KV cache")?;
        }
        state.pos = pos;
        Ok(())
    }

    /// Most draft tokens one verification pass may carry (the GPU path checks
    /// at most 8 tokens per pass, the draft's first token included).
    pub fn max_drafts(&self) -> usize {
        if self.cfg.qwen4.is_some() {
            MAX_COPY
        } else if self.cfg.is_moe() && self.accel.is_some() {
            7
        } else {
            usize::MAX
        }
    }

    /// Whether the file has a multi-token-prediction block.
    pub fn has_mtp(&self) -> bool {
        self.cfg.n_nextn > 0 && self.file.header.tensor(&format!("blk.{}.nextn.eh_proj.weight", self.cfg.n_layers)).is_some()
    }

    /// Runs the MTP block on (token, hidden) pairs. Pair k combines the
    /// embedding of the token at main position k+1 with the main model's hidden
    /// state at position k, and lands at MTP cache index `k0 + i`. Returns the
    /// MTP's logits for the last pair when `want_logits` (its guess for the
    /// token after that one).
    /// The second value of the result is the MTP block's own output hidden state
    /// for the last pair (before its final norm); chained drafting feeds it back
    /// in as the "hidden state" of the next guess.
    pub fn mtp_forward(&self, mst: &mut LayerState, k0: usize, toks: &[u32], hidden: &[Vec<f32>], want_logits: bool) -> Result<Option<MtpOut>> {
        ensure!(!toks.is_empty() && toks.len() == hidden.len(), "MTP got {} tokens and {} hidden states", toks.len(), hidden.len());
        let t0 = Instant::now();
        let r = self.mtp_inner(mst, k0, toks, hidden, want_logits);
        Profile::add(&self.profile.total, t0);
        Profile::add(&self.profile.mtp, t0);
        r
    }

    fn mtp_inner(&self, mst: &mut LayerState, k0: usize, toks: &[u32], hidden: &[Vec<f32>], want_logits: bool) -> Result<Option<MtpOut>> {
        let n = self.cfg.n_layers;
        let p = format!("blk.{n}.");
        let embeds = toks.iter().map(|&t| self.embed(t)).collect::<Result<Vec<_>>>()?;
        let hs: Vec<Vec<f32>> = match self.opt.mtp_hidden {
            MtpHidden::Pre => hidden.to_vec(),
            MtpHidden::Post => self.norm("output_norm.weight", hidden)?,
        };
        let e = self.norm(&format!("{p}nextn.enorm.weight"), &embeds)?;
        let h = self.norm(&format!("{p}nextn.hnorm.weight"), &hs)?;
        let cat: Vec<Vec<f32>> = e
            .iter()
            .zip(&h)
            .map(|(e, h)| match self.opt.mtp_order {
                MtpOrder::EmbedFirst => [e.as_slice(), h.as_slice()].concat(),
                MtpOrder::HiddenFirst => [h.as_slice(), e.as_slice()].concat(),
            })
            .collect();
        let mut xs = self.project(&format!("{p}nextn.eh_proj.weight"), &cat, self.cfg.hidden)?;
        let a_in = self.norm(&format!("{p}attn_norm.weight"), &xs)?;
        let a = self.attention(n, &a_in, k0, 0, mst).context("MTP attention")?;
        for (x, v) in xs.iter_mut().zip(&a) {
            add(x, v);
        }
        let f_in = self.norm(&format!("{p}post_attention_norm.weight"), &xs)?;
        let f = self.ffn(n, &f_in).context("MTP FFN")?;
        for (x, v) in xs.iter_mut().zip(&f) {
            add(x, v);
        }
        if !want_logits {
            return Ok(None);
        }
        let last = xs.last().context("MTP produced no hidden state")?;
        let normed = self.norm(&format!("{p}nextn.shared_head_norm.weight"), std::slice::from_ref(last))?;
        let logits = self.project("output.weight", &normed, self.cfg.vocab)?.remove(0);
        Ok(Some(MtpOut { logits, hidden: last.clone() }))
    }

    pub fn weight_type(&self) -> Option<GgmlType> {
        self.file.header.tensor("blk.0.ffn_up.weight").map(|t| t.ty)
    }
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|a| a * a).sum::<f32>() / v.len().max(1) as f32).sqrt()
}

fn check_finite(v: &[f32], layer: usize, kind: LayerKind, what: &str, pos: usize) -> Result<()> {
    if let Some(i) = v.iter().position(|x| !x.is_finite()) {
        bail!("layer {layer} ({kind:?}) at position {pos}: {what} has a non-finite value {} at index {i}", v[i]);
    }
    Ok(())
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
