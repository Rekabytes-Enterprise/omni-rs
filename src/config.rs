//! Model hyperparameters, read from GGUF metadata (`qwen35.*`, `qwen35moe.*` and
//! `qwen4exp.*` keys).
//!
//! Values for an older 9B model, read from its Q8_0 file header:
//! 33 blocks (32 layers + 1 MTP/nextn block), hidden 4096, FFN 12288,
//! attention 16 query heads / 4 KV heads of size 256, partial RoPE on 64 dims
//! (base 1e7), every 4th layer full attention, DeltaNet with 16 key heads and
//! 32 value heads of size 128, conv kernel 4, vocabulary 248,320.

use crate::gguf::{Header, Value};
use crate::inkling::InklingConfig;
use crate::qwen4::Qwen4Config;
use anyhow::{bail, ensure, Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention: fixed-size recurrent state, no KV cache.
    DeltaNet,
    /// Gated full attention with a KV cache.
    Attention,
    /// Multi-token-prediction block, used only for speculative decoding.
    NextN,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    /// Main layers, not counting the nextn block(s).
    pub n_layers: usize,
    pub n_nextn: usize,
    pub hidden: usize,
    /// Dense FFN width (0 for MoE models).
    pub ffn: usize,
    /// Routed experts per layer (0 for dense models).
    pub n_expert: usize,
    /// Experts each token uses.
    pub n_expert_used: usize,
    /// Width of each routed expert's FFN.
    pub expert_ffn: usize,
    /// Width of the shared expert's FFN.
    pub shared_ffn: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub rope_base: f32,
    pub rope_dims: usize,
    pub rms_eps: f32,
    pub full_attn_interval: usize,
    pub ssm_conv_kernel: usize,
    /// DeltaNet head size (key and value).
    pub ssm_state: usize,
    /// DeltaNet key/query heads.
    pub ssm_groups: usize,
    /// DeltaNet value heads.
    pub ssm_dt_rank: usize,
    pub ssm_inner: usize,
    pub context_length: usize,
    pub vocab: usize,
    pub eos_token: Option<u32>,
    /// Set for Qwen4 only.
    pub qwen4: Option<Qwen4Config>,
    /// Set for Inkling 2 only.
    pub inkling: Option<InklingConfig>,
}

impl ModelConfig {
    pub fn from_header(h: &Header) -> Result<Self> {
        let arch = h.get("general.architecture").and_then(Value::as_str).context("general.architecture missing")?.to_string();
        if arch == crate::inkling::ARCH {
            return crate::inkling::model_config(h);
        }
        if !matches!(arch.as_str(), "qwen35" | "qwen35moe" | "qwen4exp") {
            bail!("architecture {arch:?} is not supported (expected qwen35, qwen35moe, qwen4exp or inkling2_loop)");
        }
        let u = |k: &str| -> Result<usize> {
            h.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("{arch}.{k} missing"))
        };
        let f = |k: &str| -> Result<f32> {
            h.get(&format!("{arch}.{k}")).and_then(Value::as_f64).map(|v| v as f32).with_context(|| format!("{arch}.{k} missing"))
        };
        let blocks = u("block_count")?;
        let n_nextn = u("nextn_predict_layers").unwrap_or(0);
        ensure!(blocks > n_nextn && blocks <= 1 << 16, "{arch}.block_count {blocks} with {n_nextn} nextn_predict_layers is not plausible");
        let full_attn_interval = u("full_attention_interval")?;
        ensure!(full_attn_interval >= 1, "{arch}.full_attention_interval is 0");
        let vocab = match h.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
            Some(t) => t.len(),
            None => h.tensor("token_embd.weight").map(|t| t.rows() as usize).context("vocabulary size unknown")?,
        };
        let mut cfg = Self {
            name: h.get("general.name").and_then(Value::as_str).unwrap_or("?").to_string(),
            n_layers: blocks - n_nextn,
            n_nextn,
            hidden: u("embedding_length")?,
            ffn: u("feed_forward_length").unwrap_or(0),
            n_expert: u("expert_count").unwrap_or(0),
            n_expert_used: u("expert_used_count").unwrap_or(0),
            expert_ffn: u("expert_feed_forward_length").unwrap_or(0),
            shared_ffn: u("expert_shared_feed_forward_length").unwrap_or(0),
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            value_dim: u("attention.value_length")?,
            rope_base: f("rope.freq_base")?,
            rope_dims: u("rope.dimension_count")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            full_attn_interval,
            ssm_conv_kernel: u("ssm.conv_kernel")?,
            ssm_state: u("ssm.state_size")?,
            ssm_groups: u("ssm.group_count")?,
            ssm_dt_rank: u("ssm.time_step_rank")?,
            ssm_inner: u("ssm.inner_size")?,
            context_length: u("context_length")?,
            vocab,
            eos_token: h.get("tokenizer.ggml.eos_token_id").and_then(Value::as_u64).map(|v| v as u32),
            arch,
            qwen4: None,
            inkling: None,
        };
        if cfg.arch == "qwen4exp" {
            cfg.qwen4 = Some(Qwen4Config::from_header(h, &cfg)?);
        }
        Ok(cfg)
    }

    /// Whether the whole model runs on the device, which then also holds its state.
    pub fn on_device(&self) -> bool {
        self.qwen4.is_some() || self.inkling.is_some()
    }

    /// An error for models that the older commands and the CPU don't run.
    pub fn ensure_runnable(&self) -> Result<()> {
        ensure!(self.inkling.is_none(), "this command doesn't run {:?} models; `omni serve` does with --gpu, and `omni reference` does on the CPU", self.arch);
        ensure!(self.qwen4.is_none(), "this command doesn't run {:?} models; `omni serve`, `chat`, `generate` and `top` do with --gpu, and `omni reference` does on the CPU", self.arch);
        Ok(())
    }

    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    pub fn layer_kind(&self, i: usize) -> LayerKind {
        if i >= self.n_layers {
            LayerKind::NextN
        } else if (i + 1).is_multiple_of(self.full_attn_interval) {
            LayerKind::Attention
        } else {
            LayerKind::DeltaNet
        }
    }

    /// KV cache bytes per token for one attention layer (f16 K and V).
    pub fn kv_bytes_per_token(&self) -> u64 {
        (2 * self.n_head_kv * self.head_dim * 2) as u64
    }

    /// Recurrent state bytes for one DeltaNet layer (f32 state + conv window).
    pub fn deltanet_state_bytes(&self) -> u64 {
        let state = self.ssm_dt_rank * self.ssm_state * self.ssm_state;
        let conv_channels = 2 * self.ssm_groups * self.ssm_state + self.ssm_inner;
        let conv = (self.ssm_conv_kernel - 1) * conv_channels;
        ((state + conv) * 4) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn older_9b() -> ModelConfig {
        ModelConfig {
            arch: "qwen35".into(),
            name: "test".into(),
            n_layers: 32,
            n_nextn: 1,
            hidden: 4096,
            ffn: 12288,
            n_expert: 0,
            n_expert_used: 0,
            expert_ffn: 0,
            shared_ffn: 0,
            n_head: 16,
            n_head_kv: 4,
            head_dim: 256,
            value_dim: 256,
            rope_base: 1e7,
            rope_dims: 64,
            rms_eps: 1e-6,
            full_attn_interval: 4,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            context_length: 262144,
            vocab: 248320,
            eos_token: Some(248046),
            qwen4: None,
            inkling: None,
        }
    }

    #[test]
    fn every_fourth_layer_is_attention() {
        let c = older_9b();
        let attn: Vec<_> = (0..33).filter(|&i| c.layer_kind(i) == LayerKind::Attention).collect();
        assert_eq!(attn, vec![3, 7, 11, 15, 19, 23, 27, 31]);
        assert_eq!(c.layer_kind(32), LayerKind::NextN);
    }

    #[test]
    fn state_sizes() {
        let c = older_9b();
        assert_eq!(c.kv_bytes_per_token(), 4096);
        // 32 heads x 128 x 128 f32 = 2 MiB, plus a 3-step conv window over 8192 channels
        assert_eq!(c.deltanet_state_bytes(), (32 * 128 * 128 + 3 * 8192) * 4);
    }
}
