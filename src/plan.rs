//! Decides which layers run on the GPU and which on the CPU.
//!
//! Layout, in order of priority:
//! - Token embeddings stay in RAM: each token reads one row, so VRAM would be wasted.
//! - The output head (about 1 GB at Q8_0, read in full every token) and the final
//!   norm go on the GPU first.
//! - Layers fill the GPU from layer 0 until the budget runs out (or `--gpu-layers`
//!   is reached). The rest run on the CPU. Each layer's KV cache or DeltaNet
//!   state lives on the same side as the layer.
//!
//! The speed estimate is bandwidth-bound: a dense model reads every weight once per
//! token, so time per token is roughly GPU bytes / GPU bandwidth + CPU bytes / RAM
//! bandwidth.

use crate::config::{LayerKind, ModelConfig};
use crate::gguf::Header;
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Gpu,
    Cpu,
}

#[derive(Debug, Clone)]
pub struct LayerPlan {
    pub index: usize,
    pub kind: LayerKind,
    pub weight_bytes: u64,
    /// KV cache (attention) or recurrent state (DeltaNet) at the planned context.
    pub state_bytes: u64,
    pub device: Device,
}

#[derive(Debug, Clone)]
pub struct PlanOptions {
    /// VRAM the engine may use for weights and state, in bytes.
    pub vram_budget: u64,
    /// Force this many layers onto the GPU (still checked against the budget).
    pub gpu_layers: Option<usize>,
    pub context: usize,
    pub gpu_bandwidth_gbs: f64,
    pub ram_bandwidth_gbs: f64,
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub layers: Vec<LayerPlan>,
    pub embed_bytes: u64,
    pub head_bytes: u64,
    pub gpu_bytes: u64,
    pub cpu_bytes: u64,
    pub over_budget: bool,
    /// Weight bytes read per token on each side (embeddings excluded).
    pub gpu_read_per_token: u64,
    pub cpu_read_per_token: u64,
    pub est_tokens_per_s: f64,
}

pub fn layer_weight_bytes(h: &Header, i: usize) -> Result<u64> {
    let prefix = format!("blk.{i}.");
    let mut total = 0;
    for t in h.tensors.iter().filter(|t| t.name.starts_with(&prefix)) {
        total += t.size_bytes()?;
    }
    Ok(total)
}

fn tensor_bytes(h: &Header, name: &str) -> Result<u64> {
    h.tensor(name).map(|t| t.size_bytes()).unwrap_or(Ok(0))
}

pub fn make_plan(h: &Header, cfg: &ModelConfig, opt: &PlanOptions) -> Result<Plan> {
    let embed_bytes = tensor_bytes(h, "token_embd.weight")?;
    let head_bytes = tensor_bytes(h, "output.weight")? + tensor_bytes(h, "output_norm.weight")?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for i in 0..cfg.n_layers {
        let kind = cfg.layer_kind(i);
        let state_bytes = match kind {
            LayerKind::Attention => cfg.kv_bytes_per_token() * opt.context as u64,
            LayerKind::DeltaNet => cfg.deltanet_state_bytes(),
            LayerKind::NextN => 0,
        };
        layers.push(LayerPlan { index: i, kind, weight_bytes: layer_weight_bytes(h, i)?, state_bytes, device: Device::Cpu });
    }

    let mut used = head_bytes;
    let mut over_budget = used > opt.vram_budget;
    let limit = opt.gpu_layers.unwrap_or(usize::MAX);
    for (n, l) in layers.iter_mut().enumerate() {
        if n >= limit {
            break;
        }
        let need = l.weight_bytes + l.state_bytes;
        if used + need > opt.vram_budget {
            if opt.gpu_layers.is_some() {
                over_budget = true;
            } else {
                break;
            }
        }
        l.device = Device::Gpu;
        used += need;
    }

    let gpu_bytes = used;
    let cpu_layers: u64 = layers.iter().filter(|l| l.device == Device::Cpu).map(|l| l.weight_bytes + l.state_bytes).sum();
    let cpu_bytes = embed_bytes + cpu_layers;

    let gpu_read: u64 = head_bytes + layers.iter().filter(|l| l.device == Device::Gpu).map(|l| l.weight_bytes).sum::<u64>();
    let cpu_read: u64 = layers.iter().filter(|l| l.device == Device::Cpu).map(|l| l.weight_bytes).sum();
    let secs = gpu_read as f64 / (opt.gpu_bandwidth_gbs * 1e9) + cpu_read as f64 / (opt.ram_bandwidth_gbs * 1e9);

    Ok(Plan {
        layers,
        embed_bytes,
        head_bytes,
        gpu_bytes,
        cpu_bytes,
        over_budget,
        gpu_read_per_token: gpu_read,
        cpu_read_per_token: cpu_read,
        est_tokens_per_s: if secs > 0.0 { 1.0 / secs } else { 0.0 },
    })
}

pub fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}
