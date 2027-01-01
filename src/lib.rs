//! Omni: a local inference engine for Qwen4-35B-A3B and two older architectures (`qwen35`, `qwen35moe`), which splits
//! the work between an NVIDIA card and the CPU.

pub mod cachesim;
pub mod chat;
pub mod config;
pub mod gguf;
pub mod image;
pub mod inkling;
pub mod inkling_chat;
pub mod inkling_cpu;
pub mod inkling_reference;
pub mod kquant;
pub mod model;
pub mod ops;
pub mod pace;
pub mod persist;
pub mod plan;
pub mod q8;
pub mod qwen4;
pub mod reference;
pub mod safetensors;
pub mod session;
pub mod settings;
pub mod tokenizer;

#[cfg(feature = "cuda")]
pub mod cuda;
