//! omni: an inference engine for hybrid DeltaNet/attention models (GGUF architectures `qwen35`, `qwen35moe`)
//! that splits layers between an NVIDIA GPU and the CPU.

pub mod cachesim;
pub mod chat;
pub mod config;
pub mod gguf;
pub mod image;
pub mod kquant;
pub mod model;
pub mod ops;
pub mod pace;
pub mod persist;
pub mod plan;
pub mod q8;
pub mod qwen4;
pub mod reference;
pub mod session;
pub mod tokenizer;

#[cfg(feature = "cuda")]
pub mod cuda;
