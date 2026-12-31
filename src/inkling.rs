//! Inkling 2 (`inkling2_loop`): its settings and the tensors a file must have.
//!
//! The middle layers run several times with the same weights. Every run has its
//! own cache, so the model is a list of visits: which layer, and in which pass.
//!
//! `inkling_reference` runs the model.

use anyhow::{ensure, Context, Result};

use crate::config::ModelConfig;
use crate::gguf::{GgmlType, Header, Value};
use crate::qwen4::{check_needs, Need, Place, Tensors};

pub const ARCH: &str = "inkling2_loop";
/// What its vision file calls itself.
pub const PROJECTOR: &str = "inkling2v";

#[derive(Debug, Clone, PartialEq)]
pub struct InklingConfig {
    /// Layers `loop_start..loop_end` run `passes` times.
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    /// Width of the gates that mix in the messages of the pass before.
    pub gate_rank: usize,
    /// For each layer, whether it sees only the last `window` tokens.
    pub local: Vec<bool>,
    pub window: usize,
    /// The position bias mixes `rel_dim` curves over the last `rel_extent` tokens, or over the window in local layers.
    pub rel_dim: usize,
    pub rel_extent: usize,
    /// Longest query, key and position vectors. Longer ones are shortened.
    pub qk_clip: f32,
    pub rel_clip: f32,
    /// Queries of the global layers grow with the logarithm of the position, from this position on.
    pub log_floor: f32,
    pub log_alpha: f32,
    /// Tokens the short convolutions read.
    pub conv: usize,
    /// Every so many layers, the hidden state is put aside and later layers can read it.
    pub block_layers: usize,
    /// Limits of the two halves of an expert, and of the output.
    pub gate_cap: f32,
    pub up_cap: f32,
    pub logit_cap: f32,
    pub expert_scale: f32,
}

/// One run of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
}

impl InklingConfig {
    /// The layers in the order they run.
    pub fn visits(&self) -> Vec<Visit> {
        let once = |layer| Visit { layer, pass: 0 };
        let looped = (0..self.passes).flat_map(|pass| (self.loop_start..self.loop_end).map(move |layer| Visit { layer, pass }));
        (0..self.loop_start).map(once).chain(looped).chain((self.loop_end..self.local.len()).map(once)).collect()
    }

    pub fn is_looped(&self, layer: usize) -> bool {
        (self.loop_start..self.loop_end).contains(&layer)
    }

    fn from_header(h: &Header, n_layers: usize) -> Result<Self> {
        let get = |k: &str| h.get(&format!("{ARCH}.{k}")).with_context(|| format!("{ARCH}.{k} missing"));
        let u = |k: &str| get(k)?.as_u64().map(|v| v as usize).with_context(|| format!("{ARCH}.{k} is not a whole number"));
        let f = |k: &str| get(k)?.as_f64().map(|v| v as f32).with_context(|| format!("{ARCH}.{k} is not a number"));
        let local = get("attention.sliding_window_pattern")?.as_array().context("sliding_window_pattern is not a list")?;
        let local = local.iter().map(|v| if let Value::Bool(b) = v { Ok(*b) } else { anyhow::bail!("sliding_window_pattern holds {v:?}") }).collect::<Result<Vec<_>>>()?;
        let c = Self {
            loop_start: u("loop.start")?,
            loop_end: u("loop.end")?,
            passes: u("loop.count")?,
            gate_rank: u("loop.gate_rank")?,
            local,
            window: u("attention.sliding_window")?,
            rel_dim: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            log_floor: f("attention.log_scale_floor")?,
            log_alpha: f("attention.log_scale_alpha")?,
            conv: u("shortconv.l_cache")?,
            block_layers: u("attn_res.block_size")?,
            gate_cap: f("activation.situ_beta")?,
            up_cap: f("activation.situ_linear_beta")?,
            logit_cap: f("final_logit_softcapping")?,
            expert_scale: f("expert_weights_scale")?,
        };
        ensure!(c.local.len() == n_layers, "sliding_window_pattern covers {} layers, not {n_layers}", c.local.len());
        ensure!((1..=16).contains(&c.passes), "{} passes through the loop are not plausible", c.passes);
        ensure!(0 < c.loop_start && c.loop_start < c.loop_end && c.loop_end <= n_layers, "a loop over layers {}..{} of {n_layers} is not possible", c.loop_start, c.loop_end);
        ensure!(c.block_layers > 0 && c.loop_start.is_multiple_of(c.block_layers) && c.loop_end.is_multiple_of(c.block_layers), "the loop {}..{} doesn't start and end with a block of {} layers", c.loop_start, c.loop_end, c.block_layers);
        ensure!((2..=16).contains(&c.conv) && c.window > 0 && c.rel_extent > 0 && c.rel_dim > 0 && c.gate_rank > 0, "the attention settings are not plausible");
        ensure!(c.log_floor > 0.0 && c.gate_cap > 0.0 && c.up_cap > 0.0 && c.logit_cap > 0.0, "a limit in the settings is not above 0");
        Ok(c)
    }
}

/// The settings that all models share.
pub(crate) fn model_config(h: &Header) -> Result<ModelConfig> {
    // Some settings are lists with a value per layer. Omni needs them to be equal.
    let u = |k: &str| -> Result<usize> {
        let v = h.get(&format!("{ARCH}.{k}")).with_context(|| format!("{ARCH}.{k} missing"))?;
        let v = match v.as_array() {
            Some([first, rest @ ..]) => {
                ensure!(rest.iter().all(|r| r == first), "{ARCH}.{k} differs between layers, which is not supported");
                first
            }
            _ => v,
        };
        v.as_u64().map(|v| v as usize).with_context(|| format!("{ARCH}.{k} is not a whole number"))
    };
    let n_layers = u("block_count")?;
    ensure!((1..=1 << 10).contains(&n_layers), "{n_layers} layers are not plausible");
    let cfg = ModelConfig {
        arch: ARCH.into(),
        name: h.get("general.name").and_then(Value::as_str).unwrap_or("?").into(),
        n_layers,
        n_nextn: 0,
        hidden: u("embedding_length")?,
        ffn: 0,
        n_expert: u("expert_count")?,
        n_expert_used: u("expert_used_count")?,
        expert_ffn: u("expert_feed_forward_length")?,
        shared_ffn: 0,
        n_head: u("attention.head_count")?,
        n_head_kv: u("attention.head_count_kv")?,
        head_dim: u("attention.key_length")?,
        value_dim: u("attention.value_length")?,
        rope_base: 0.0,
        rope_dims: 0,
        rms_eps: h.get(&format!("{ARCH}.attention.layer_norm_rms_epsilon")).and_then(Value::as_f64).context("layer_norm_rms_epsilon missing")? as f32,
        full_attn_interval: 1,
        ssm_conv_kernel: 0,
        ssm_state: 0,
        ssm_groups: 0,
        ssm_dt_rank: 0,
        ssm_inner: 0,
        context_length: u("context_length")?,
        vocab: h.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(<[Value]>::len).map_or_else(|| u("vocab_size_unpadded"), Ok)?,
        eos_token: h.get("tokenizer.ggml.eos_token_id").and_then(Value::as_u64).map(|v| v as u32),
        qwen4: None,
        inkling: Some(InklingConfig::from_header(h, n_layers)?),
    };
    ensure!(cfg.n_head_kv > 0 && cfg.n_head.is_multiple_of(cfg.n_head_kv), "{} query heads can't share {} KV heads", cfg.n_head, cfg.n_head_kv);
    ensure!(cfg.value_dim == cfg.head_dim, "value heads of {} and key heads of {} are not supported", cfg.value_dim, cfg.head_dim);
    ensure!(cfg.n_expert_used > 0 && cfg.n_expert_used <= cfg.n_expert, "{} of {} experts per token is not possible", cfg.n_expert_used, cfg.n_expert);
    for (k, want) in [("attention.key_length_swa", cfg.head_dim), ("attention.value_length_swa", cfg.head_dim)] {
        ensure!(u(k)? == want, "{ARCH}.{k} differs from the size of the global heads, which is not supported");
    }
    Ok(cfg)
}

/// The four inputs of a looped layer that messages of the pass before go into, in the file's order.
pub const MESSAGES: [&str; 4] = ["q", "k", "v", "ffn"];

fn needs(h: &Header, cfg: &ModelConfig, c: &InklingConfig) -> Vec<Need> {
    let u = |v: usize| v as u64;
    let (hidden, conv) = (u(cfg.hidden), u(c.conv));
    let (qd, kd, heads, kv_heads) = (u(cfg.n_head * cfg.head_dim), u(cfg.n_head_kv * cfg.head_dim), u(cfg.n_head), u(cfg.n_head_kv));
    let (rel, n_exp, ff, rank) = (u(c.rel_dim), u(cfg.n_expert), u(cfg.expert_ffn), u(c.gate_rank));
    let mut out = Vec::new();
    let mut one = |name: String, dims: &[u64], place| out.push(Need { names: vec![name], dims: vec![dims.to_vec()], place });
    // The word tables have more rows than there are tokens.
    let rows = |name: &str| h.tensor(name).map_or(u(cfg.vocab), |t| t.rows()).max(u(cfg.vocab));
    one("token_embd.weight".into(), &[hidden, rows("token_embd.weight")], Place::Ram);
    one("token_embd_norm.weight".into(), &[hidden], Place::Ram);
    one("output.weight".into(), &[hidden, rows("output.weight")], Place::Gpu);
    one("output_norm.weight".into(), &[hidden], Place::Gpu);
    one("output_res_query.weight".into(), &[hidden], Place::Gpu);
    for (i, &local) in c.local.iter().enumerate() {
        let mut gpu = |s: &str, dims: &[u64]| one(format!("blk.{i}.{s}"), dims, Place::Gpu);
        gpu("attn_q.weight", &[hidden, qd]);
        gpu("attn_k.weight", &[hidden, kd]);
        gpu("attn_v.weight", &[hidden, kd]);
        gpu("attn_gate.weight", &[hidden, qd]);
        gpu("attn_output.weight", &[qd, hidden]);
        gpu("attn_sink_proj.weight", &[hidden, heads]);
        gpu("attn_q_clip.weight", &[u(cfg.head_dim), heads]);
        gpu("attn_rel.weight", &[hidden, heads * rel]);
        gpu("attn_rel_clip.weight", &[rel, heads]);
        gpu("attn_rel_bias.weight", &[rel, u(if local { c.window } else { c.rel_extent })]);
        gpu("attn_k_conv.weight", &[conv, kd]);
        gpu("attn_v_conv.weight", &[conv, kd]);
        gpu("attn_post_conv.weight", &[conv, hidden]);
        gpu("ffn_post_conv.weight", &[conv, hidden]);
        if local {
            gpu("attn_norm.weight", &[hidden]);
        } else {
            for x in ["q", "k", "v"] {
                gpu(&format!("attn_{x}_inp_norm.weight"), &[hidden]);
            }
            gpu("attn_k_conv_proj.weight", &[hidden, kv_heads * conv]);
            gpu("attn_v_conv_proj.weight", &[hidden, kv_heads * conv]);
        }
        if i > 0 {
            gpu("attn_res_query.weight", &[hidden, if local { 1 } else { 3 }]);
        }
        if c.is_looped(i) {
            gpu("loop_msg_query.weight", &[hidden, 4]);
            for x in MESSAGES {
                gpu(&format!("loop_{x}_ctrl_down.weight"), &[2 * hidden, rank]);
                gpu(&format!("loop_{x}_ctrl_forget.weight"), &[rank, hidden]);
                gpu(&format!("loop_{x}_ctrl_gain.weight"), &[rank, hidden]);
            }
        }
        gpu("ffn_res_query.weight", &[hidden]);
        gpu("ffn_norm.weight", &[hidden]);
        gpu("ffn_gate_inp.weight", &[hidden, n_exp]);
        gpu("exp_probs_b.bias", &[n_exp]);
        for (x, dims) in [("gate_up", [hidden, 2 * ff, n_exp]), ("down", [ff, hidden, n_exp])] {
            let name = format!("blk.{i}.ffn_{x}_exps.weight");
            if h.tensor(&name).is_some_and(|t| t.ty == GgmlType::NVFP4) {
                one(format!("blk.{i}.ffn_{x}_exps.scale"), &[n_exp], Place::Gpu);
            }
            one(name, &dims, Place::Expert);
        }
    }
    out
}

/// Checks that every tensor the model needs is there, with the right shape and a format whose size is known.
pub fn check_tensors<'a>(h: &'a Header, cfg: &ModelConfig, c: &InklingConfig) -> Result<Tensors<'a>> {
    check_needs(h, needs(h, cfg, c), vec![])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looped_layers_run_in_passes() {
        let file = crate::gguf::GgufFile::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny_inkling2.gguf")).unwrap();
        let cfg = ModelConfig::from_header(&file.header).unwrap();
        let c = cfg.inkling.clone().unwrap();
        let order: Vec<_> = c.visits().iter().map(|v| (v.layer, v.pass)).collect();
        let pass = |p| (2..6).map(move |l| (l, p));
        assert_eq!(order, [(0, 0), (1, 0)].into_iter().chain(pass(0)).chain(pass(1)).chain(pass(2)).chain([(6, 0), (7, 0)]).collect::<Vec<_>>());
        assert!(check_tensors(&file.header, &cfg, &c).unwrap().unknown.is_empty());
    }

    #[test]
    fn damaged_files_are_errors() {
        let file = crate::gguf::GgufFile::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny_inkling2.gguf")).unwrap();
        for (k, v, want) in [("loop.count", Value::U32(0), "passes"), ("loop.end", Value::U32(99), "not possible"), ("loop.start", Value::U32(3), "block of"), ("attention.head_count", Value::U32(3), "can't share")] {
            let mut h = file.header.clone();
            h.metadata.insert(format!("{ARCH}.{k}"), v);
            let e = format!("{:#}", ModelConfig::from_header(&h).unwrap_err());
            assert!(e.contains(want), "{k}: {e}");
        }
        let mut h = file.header.clone();
        h.tensors.retain(|t| t.name != "blk.3.loop_k_ctrl_gain.weight");
        let cfg = ModelConfig::from_header(&h).unwrap();
        let e = format!("{:#}", check_tensors(&h, &cfg, cfg.inkling.as_ref().unwrap()).unwrap_err());
        assert!(e.contains("blk.3.loop_k_ctrl_gain.weight is missing"), "{e}");
    }
}
