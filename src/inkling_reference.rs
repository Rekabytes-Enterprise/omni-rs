//! Inkling 2 on the CPU, written to be right rather than fast. The GPU kernels
//! are checked against this.
//!
//! The maths follows the published model code: Hugging Face transformers,
//! `models/inkling2_loop/modeling_inkling2_loop.py`.
//! `tests/inkling_reference.rs` compares the two on a small random model.

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

use crate::config::ModelConfig;
use crate::gguf::GgufFile;
use crate::inkling::{check_tensors, InklingConfig, Visit, MESSAGES};
use crate::ops::{rmsnorm, sigmoid, softmax};
use crate::reference::{dot, Rows, Weights};

/// The epsilon of the norms without weights, inside the block and message mixes.
const MIX_EPS: f32 = 1e-6;

/// What one visit remembers: keys and values, and the last inputs of its four
/// convolutions, oldest first.
#[derive(Clone)]
struct Memory {
    k: Vec<f32>,
    v: Vec<f32>,
    /// Position of the first token in `k` and `v`.
    from: usize,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
}

/// What the model remembers of a conversation.
#[derive(Clone)]
pub struct State {
    pub pos: usize,
    visits: Vec<Memory>,
}

pub struct InklingReference<'a> {
    w: Weights<'a>,
    pub cfg: ModelConfig,
    pub c: InklingConfig,
}

/// Shortens a vector that is longer than `most`.
fn clip(x: &mut [f32], most: f32) {
    let len = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (most / (len + 1e-6)).min(1.0);
    x.iter_mut().for_each(|v| *v *= f);
}

fn cap(x: f32, most: f32) -> f32 {
    (x / most).tanh() * most
}

/// RMSNorm without weights.
fn plain_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

/// A convolution over the last tokens, each value on its own, plus the input itself. `extra(t, i, tap)` adds to the
/// weights; tap 0 is the oldest token. `past` holds the inputs before the first token.
fn convolve(x: &Rows, w: &[f32], past: &mut Vec<f32>, scale: f32, extra: impl Fn(usize, usize, usize) -> f32) -> Rows {
    let (dim, taps) = (x.dim, w.len() / x.dim);
    past.extend_from_slice(&x.data);
    let mut out = Rows::zeros(x.len(), dim);
    for (t, o) in out.data.chunks_exact_mut(dim).enumerate() {
        for (i, o) in o.iter_mut().enumerate() {
            let sum: f32 = (0..taps).map(|tap| (w[i * taps + tap] + extra(t, i, tap)) * past[(t + tap) * dim + i]).sum();
            *o = (sum + x.row(t)[i]) * scale;
        }
    }
    past.drain(..past.len() - (taps - 1) * dim);
    out
}

impl<'a> InklingReference<'a> {
    pub fn new(file: &'a GgufFile) -> Result<Self> {
        let cfg = ModelConfig::from_header(&file.header)?;
        let c = cfg.inkling.clone().with_context(|| format!("not an Inkling 2 model: {:?}", cfg.arch))?;
        check_tensors(&file.header, &cfg, &c)?;
        Ok(Self { w: Weights::new(file), cfg, c })
    }

    pub fn state(&self) -> State {
        let past = self.c.conv - 1;
        let (kd, hidden) = (self.cfg.n_head_kv * self.cfg.head_dim, self.cfg.hidden);
        let kv = || vec![0.0; past * kd];
        let wide = || vec![0.0; past * hidden];
        let one = Memory { k: vec![], v: vec![], from: 0, k_conv: kv(), v_conv: kv(), attn_conv: wide(), ffn_conv: wide() };
        State { pos: 0, visits: vec![one; self.c.visits().len()] }
    }

    fn norm(&self, name: &str, x: &Rows) -> Result<Rows> {
        let w = self.w.vector(name)?;
        let mut out = Rows::zeros(x.len(), x.dim);
        out.data.chunks_exact_mut(x.dim).zip(x.data.chunks_exact(x.dim)).for_each(|(o, r)| rmsnorm(r, &w, self.cfg.rms_eps, o));
        Ok(out)
    }

    /// Reads the states put aside and the current one, for each query in the tensor.
    fn mix(&self, name: &str, states: &[&Rows]) -> Result<Vec<Rows>> {
        let (queries, dim) = (self.w.vector(name)?, self.cfg.hidden);
        let n = states[0].len();
        let normed: Vec<Vec<f32>> = states.iter().map(|s| s.data.chunks_exact(dim).flat_map(|r| plain_norm(r, MIX_EPS)).collect()).collect();
        Ok(queries
            .chunks_exact(dim)
            .map(|q| {
                let mut out = Rows::zeros(n, dim);
                for (t, o) in out.data.chunks_exact_mut(dim).enumerate() {
                    let r = t * dim..(t + 1) * dim;
                    let mut w: Vec<f32> = normed.iter().map(|s| dot(q, &s[r.clone()]) / (dim as f32).sqrt()).collect();
                    softmax(&mut w);
                    for (s, w) in normed.iter().zip(&w) {
                        o.iter_mut().zip(&s[r.clone()]).for_each(|(o, v)| *o += w * v);
                    }
                }
                out
            })
            .collect())
    }

    /// Mixes a message of the pass before into one input of a layer.
    fn take_message(&self, layer: usize, which: &str, x: &Rows, message: &Rows) -> Result<Rows> {
        let n = |s: &str| format!("blk.{layer}.loop_{which}_ctrl_{s}.weight");
        let both = x.data.chunks_exact(x.dim).zip(message.data.chunks_exact(x.dim));
        let both = both.flat_map(|(a, b)| [plain_norm(a, self.cfg.rms_eps), plain_norm(b, self.cfg.rms_eps)].concat()).collect();
        let low = self.w.mul(&n("down"), &Rows { dim: 2 * x.dim, data: both })?;
        let (forget, mut out) = (self.w.mul(&n("forget"), &low)?, self.w.mul(&n("gain"), &low)?);
        for (((o, f), x), m) in out.data.iter_mut().zip(&forget.data).zip(&x.data).zip(&message.data) {
            *o = (1.0 - f.tanh()) * x + o.tanh() * m;
        }
        Ok(out)
    }

    /// Keys or values: a matrix, then a convolution.
    fn key_or_value(&self, layer: usize, which: &str, x: &Rows, past: &mut Vec<f32>) -> Result<Rows> {
        let (taps, hd) = (self.c.conv, self.cfg.head_dim);
        let n = |s: &str| format!("blk.{layer}.attn_{which}{s}.weight");
        let (y, w) = (self.w.mul(&n(""), x)?, self.w.vector(&n("_conv"))?);
        if self.c.local[layer] {
            return Ok(convolve(&y, &w, past, 1.0 / ((taps + 1) as f32).sqrt(), |_, _, _| 0.0));
        }
        // Global layers add weights that depend on the token, newest token first.
        let own = self.w.mul(&n("_conv_proj"), x)?;
        Ok(convolve(&y, &w, past, 1.0 / ((2 * taps + 1) as f32).sqrt(), |t, i, tap| own.row(t)[i / hd * taps + taps - 1 - tap]))
    }

    /// Heads of queries or position vectors: scaled, clipped, and longer at late positions in global layers.
    fn heads(&self, layer: usize, name: &str, scale: &str, x: &Rows, size: usize, most: f32, pos0: usize) -> Result<Rows> {
        let mut y = self.w.mul(&format!("blk.{layer}.{name}.weight"), x)?;
        let scale = self.w.vector(&format!("blk.{layer}.{scale}.weight"))?;
        for (t, r) in y.data.chunks_exact_mut(y.dim).enumerate() {
            r.iter_mut().zip(&scale).for_each(|(v, s)| *v *= s);
            let grow = if self.c.local[layer] { 1.0 } else { 1.0 + self.c.log_alpha * (((pos0 + t + 1) as f32 / self.c.log_floor).max(1.0)).ln() };
            for h in r.chunks_exact_mut(size) {
                clip(h, most);
                h.iter_mut().for_each(|v| *v *= grow);
            }
        }
        Ok(y)
    }

    fn attention(&self, layer: usize, [xq, xk, xv]: [&Rows; 3], pos0: usize, m: &mut Memory) -> Result<Rows> {
        let (cfg, c) = (&self.cfg, &self.c);
        let (nh, nkv, hd, kd) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
        let n = |s: &str| format!("blk.{layer}.{s}.weight");
        let q = self.heads(layer, "attn_q", "attn_q_clip", xq, hd, c.qk_clip, pos0)?;
        let rel = self.heads(layer, "attn_rel", "attn_rel_clip", xq, c.rel_dim, c.rel_clip, pos0)?;
        let mut k = self.key_or_value(layer, "k", xk, &mut m.k_conv)?;
        k.data.chunks_exact_mut(hd).for_each(|h| clip(h, c.qk_clip));
        let v = self.key_or_value(layer, "v", xv, &mut m.v_conv)?;
        ensure!(m.from + m.k.len() / kd == pos0, "the KV cache doesn't end at position {pos0}");
        m.k.extend_from_slice(&k.data);
        m.v.extend(v.data.chunks_exact(hd).flat_map(|h| plain_norm(h, cfg.rms_eps)));

        let sink = self.w.mul(&n("attn_sink_proj"), xq)?;
        let gate = self.w.mul(&n("attn_gate"), xq)?;
        let curves = self.w.vector(&n("attn_rel_bias"))?;
        let mut out = Rows::zeros(xq.len(), nh * hd);
        let (keys, vals, from) = (&m.k, &m.v, m.from);
        out.data.par_chunks_mut(nh * hd).enumerate().for_each(|(t, out)| {
            let pos = pos0 + t;
            let first = if c.local[layer] { (pos + 1).saturating_sub(c.window) } else { 0 };
            for (h, o) in out.chunks_exact_mut(hd).enumerate() {
                let at = |p: usize| ((p - from) * nkv + h / (nh / nkv)) * hd;
                let qh = &q.row(t)[h * hd..(h + 1) * hd];
                let rh = &rel.row(t)[h * c.rel_dim..(h + 1) * c.rel_dim];
                let mut w: Vec<f32> = (first..=pos)
                    .map(|p| {
                        let bias = if pos - p < curves.len() / c.rel_dim { dot(rh, &curves[(pos - p) * c.rel_dim..(pos - p + 1) * c.rel_dim]) } else { 0.0 };
                        dot(qh, &keys[at(p)..at(p) + hd]) / (hd as f32).sqrt() + bias
                    })
                    .collect();
                // One more score takes a share of the attention and adds nothing.
                w.push(sink.row(t)[h]);
                softmax(&mut w);
                for (p, w) in (first..=pos).zip(&w) {
                    o.iter_mut().zip(&vals[at(p)..at(p) + hd]).for_each(|(o, v)| *o += w * v);
                }
            }
        });
        if c.local[layer] {
            let old = (m.k.len() / kd).saturating_sub(c.window);
            m.k.drain(..old * kd);
            m.v.drain(..old * kd);
            m.from += old;
        }
        out.data.iter_mut().zip(&gate.data).for_each(|(o, g)| *o *= sigmoid(*g));
        self.w.mul(&n("attn_output"), &out)
    }

    /// The experts each token uses, with their shares.
    pub(crate) fn route(&self, layer: usize, x: &Rows) -> Result<Vec<Vec<(usize, f32)>>> {
        let scores = self.w.mul(&format!("blk.{layer}.ffn_gate_inp.weight"), x)?;
        let bias = self.w.vector(&format!("blk.{layer}.exp_probs_b.bias"))?;
        Ok(scores
            .data
            .chunks_exact(scores.dim)
            .map(|s| {
                let p: Vec<f32> = s.iter().map(|&v| sigmoid(v)).collect();
                let mut top: Vec<usize> = (0..p.len()).collect();
                top.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])));
                top.truncate(self.cfg.n_expert_used);
                let sum: f32 = top.iter().map(|&e| p[e]).sum::<f32>() + 1e-20;
                top.iter().map(|&e| (e, p[e] / sum * self.c.expert_scale)).collect()
            })
            .collect())
    }

    /// One matrix of one expert. NVFP4 experts have a scale of their own.
    fn expert(&self, layer: usize, which: &str, e: usize, x: &Rows) -> Result<Rows> {
        let mut y = self.w.mul_slice(&format!("blk.{layer}.ffn_{which}_exps.weight"), e, x)?;
        let scale = format!("blk.{layer}.ffn_{which}_exps.scale");
        if self.w.file.header.tensor(&scale).is_some() {
            let s = self.w.vector(&scale)?[e];
            y.data.iter_mut().for_each(|v| *v *= s);
        }
        Ok(y)
    }

    fn experts(&self, layer: usize, x: &Rows) -> Result<Rows> {
        let mut users: Vec<Vec<(usize, f32)>> = vec![vec![]; self.cfg.n_expert];
        for (t, picks) in self.route(layer, x)?.iter().enumerate() {
            picks.iter().for_each(|&(e, w)| users[e].push((t, w)));
        }
        let ff = self.cfg.expert_ffn;
        let mut out = Rows::zeros(x.len(), x.dim);
        for (e, users) in users.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            let mine = Rows { dim: x.dim, data: users.iter().flat_map(|&(t, _)| x.row(t).iter().copied()).collect() };
            let both = self.expert(layer, "gate_up", e, &mine)?;
            let mid = both.data.chunks_exact(2 * ff).flat_map(|r| {
                let (g, u) = r.split_at(ff);
                g.iter().zip(u).map(|(&g, &u)| cap(g, self.c.gate_cap) * sigmoid(g) * cap(u, self.c.up_cap)).collect::<Vec<_>>()
            });
            let y = self.expert(layer, "down", e, &Rows { dim: ff, data: mid.collect() })?;
            for (i, &(t, w)) in users.iter().enumerate() {
                out.row_mut(t).iter_mut().zip(y.row(i)).for_each(|(o, v)| *o += w * v);
            }
        }
        Ok(out)
    }

    /// One run of a layer. `aside` holds the states put aside so far, `messages` what the pass before says.
    fn layer(&self, layer: usize, x: &Rows, aside: &mut Vec<Rows>, messages: Option<&[Rows]>, pos0: usize, m: &mut Memory) -> Result<Rows> {
        let n = |s: &str| format!("blk.{layer}.{s}.weight");
        let local = self.c.local[layer];
        let own_scale = 1.0 / ((self.c.conv + 1) as f32).sqrt();
        let inputs = if layer == 0 {
            vec![x.clone()]
        } else {
            let states: Vec<&Rows> = aside.iter().chain([x]).collect();
            self.mix(&n("attn_res_query"), &states)?
        };
        let input = |i: usize| -> Result<Rows> {
            let x = inputs.get(i).unwrap_or(&inputs[0]);
            let norm = if local { n("attn_norm") } else { n(&format!("attn_{}_inp_norm", MESSAGES[i])) };
            match messages {
                Some(m) => self.norm(&norm, &self.take_message(layer, MESSAGES[i], x, &m[i])?),
                None => self.norm(&norm, x),
            }
        };
        let y = self.attention(layer, [&input(0)?, &input(1)?, &input(2)?], pos0, m)?;
        let mut after = convolve(&y, &self.w.vector(&n("attn_post_conv"))?, &mut m.attn_conv, own_scale, |_, _, _| 0.0);
        // The first layer of a block puts its input aside and starts a new sum.
        if layer.is_multiple_of(self.c.block_layers) {
            aside.push(x.clone());
        } else {
            after.data.iter_mut().zip(&x.data).for_each(|(a, x)| *a += x);
        }
        let states: Vec<&Rows> = aside.iter().chain([&after]).collect();
        let mut h = self.mix(&n("ffn_res_query"), &states)?.swap_remove(0);
        if let Some(m) = messages {
            h = self.take_message(layer, MESSAGES[3], &h, &m[3])?;
        }
        let y = self.experts(layer, &self.norm(&n("ffn_norm"), &h)?)?;
        let mut out = convolve(&y, &self.w.vector(&n("ffn_post_conv"))?, &mut m.ffn_conv, own_scale, |_, _, _| 0.0);
        out.data.iter_mut().zip(&after.data).for_each(|(o, a)| *o += a);
        Ok(out)
    }

    /// Runs tokens through the model and returns the output head's input for
    /// each. `seen` gets the hidden state after every visit.
    pub fn forward(&self, st: &mut State, tokens: &[u32], mut seen: impl FnMut(usize, &Rows)) -> Result<Rows> {
        ensure!(!tokens.is_empty(), "no tokens to run");
        let e = self.w.lookup("token_embd.weight", &tokens.iter().map(|&t| t as u64).collect::<Vec<_>>())?;
        let mut x = self.norm("token_embd_norm.weight", &e)?;
        let mut aside: Vec<Rows> = vec![];
        // The state in front of the loop, and what the last pass left behind.
        let (mut before, mut last): (Option<(Rows, usize)>, Vec<Rows>) = (None, vec![]);
        for (i, Visit { layer, pass }) in self.c.visits().into_iter().enumerate() {
            if layer == self.c.loop_start {
                if let Some((start, kept)) = &before {
                    // Every pass starts from the same state. The states that the last one put aside become
                    // messages, except the first, which is that same start.
                    last = aside.drain(kept..).skip(1).collect();
                    last.push(std::mem::replace(&mut x, start.clone()));
                } else {
                    before = Some((x.clone(), aside.len()));
                }
            }
            let messages = if pass > 0 { Some(self.mix(&format!("blk.{layer}.loop_msg_query.weight"), &last.iter().collect::<Vec<_>>())?) } else { None };
            x = self.layer(layer, &x, &mut aside, messages.as_deref(), st.pos, &mut st.visits[i]).with_context(|| format!("layer {layer}, pass {pass}, at positions {}..{}", st.pos, st.pos + tokens.len()))?;
            ensure!(x.data.iter().all(|v| v.is_finite()), "layer {layer} gives NaN or infinity in pass {pass}");
            seen(i, &x);
        }
        st.pos += tokens.len();
        let states: Vec<&Rows> = aside.iter().chain([&x]).collect();
        self.norm("output_norm.weight", &self.mix("output_res_query.weight", &states)?[0])
    }

    /// Next-token scores for each row `forward` returned.
    pub fn logits(&self, h: &Rows) -> Result<Rows> {
        let l = self.w.mul("output.weight", h)?;
        let vocab = self.cfg.vocab;
        // The rows after the last token are padding.
        let data: Vec<f32> = l.data.chunks_exact(l.dim).flat_map(|r| r[..vocab].iter().map(|&v| cap(v, self.c.logit_cap))).collect();
        ensure!(data.iter().all(|v| v.is_finite()), "the output has NaN or infinity");
        Ok(Rows { dim: vocab, data })
    }
}
