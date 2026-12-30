use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use omni::config::ModelConfig;
use omni::gguf::{GgufFile, Header};
use omni::q8::Kernel;
use omni::model::{Accel, HeadMap, Model, MtpHidden, MtpOrder, Options, QLayout, State, MAX_COPY};
#[cfg(feature = "cuda")]
use omni::cuda::qwen4::Qwen4Gpu;
use omni::reference::{Reference, Rows};
use omni::session::{DraftConfig, Session};
use omni::tokenizer::Tokenizer;
use omni::plan::{gb, make_plan, Device, PlanOptions};
use omni::chat::Effort;
use omni::qwen4::{check_tensors, plan_memory, MemoryOptions, Qwen4Config, RAM_RESERVE, VRAM_RESERVE};

mod serve;
#[cfg(target_os = "linux")]
mod setup;

#[derive(Parser)]
#[command(name = "omni", version, about = "Local LLM inference engine with CUDA kernels (GPU/CPU split)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check this PC, download the model and test it.
    #[cfg(target_os = "linux")]
    Setup(setup::SetupArgs),
    /// Start the server with the model from `omni setup`, with options that fit this PC.
    #[cfg(target_os = "linux")]
    Start(setup::StartArgs),
    /// Print the model's metadata and config (reads the header only).
    Inspect {
        model: PathBuf,
        /// Also list every tensor.
        #[arg(long)]
        tensors: bool,
    },
    /// Show what goes in VRAM, in RAM and on the disk. Reads the header only.
    Plan {
        model: PathBuf,
        /// VRAM the engine may use, in GB. Default: 8.2 for Qwen4 (a card without
        /// a display), 6.0 for older models.
        #[arg(long)]
        vram_gb: Option<f64>,
        /// RAM the engine may use, in GB (Qwen4 only).
        #[arg(long, default_value_t = 18.0)]
        ram_gb: f64,
        /// Plan for an 8-bit KV cache (Qwen4 only).
        #[arg(long)]
        kv8: bool,
        /// Force this many layers onto the GPU.
        #[arg(long)]
        gpu_layers: Option<usize>,
        /// Context length the KV cache is sized for.
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        /// GPU memory bandwidth in GB/s (RTX 3060 Ti: 448).
        #[arg(long, default_value_t = 448.0)]
        gpu_bw: f64,
        /// Effective RAM bandwidth in GB/s (dual-channel DDR4: ~40-45).
        #[arg(long, default_value_t = 45.0)]
        ram_bw: f64,
    },
    /// Run the embedding, a layer's FFN and the output head on the CPU to check
    /// that the real weights load and compute (needs the full model file).
    FfnCheck {
        model: PathBuf,
        #[arg(long, default_value_t = 0)]
        layer: usize,
        #[arg(long, default_value_t = 9707)]
        token: u32,
    },
    /// Print min, mean, max and RMS of every tensor whose name contains PATTERN.
    Stats {
        model: PathBuf,
        pattern: String,
    },
    /// Show how a text splits into tokens, and check that decoding gives it back.
    Tokenize {
        model: PathBuf,
        text: String,
    },
    /// Feed a text and print the most likely next tokens. Use it to compare the
    /// experiment options (--head-map, --q-layout) on prompts with an obvious answer.
    Top {
        model: PathBuf,
        text: String,
        #[arg(long, default_value_t = 10)]
        n: usize,
        #[command(flatten)]
        exp: ExpArgs,
        #[command(flatten)]
        gpu: GpuArgs,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// Chat with the model (greedy decoding, CPU only for now).
    Generate {
        model: PathBuf,
        #[arg(long, required_unless_present = "prompt_file", conflicts_with = "prompt_file")]
        prompt: Option<String>,
        /// Read the prompt from a file (for prompts over the shell's 128 KB
        /// argument limit, such as whole source files).
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        /// Let the model think before answering (off adds an empty think block).
        #[arg(long)]
        think: bool,
        /// Send the prompt as-is, without the chat template.
        #[arg(long)]
        raw: bool,
        #[command(flatten)]
        exp: ExpArgs,
        #[command(flatten)]
        gpu: GpuArgs,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// Chat with memory: the conversation's KV cache and DeltaNet state stay
    /// between messages, so each turn only processes the new text. Reads one
    /// message per line from stdin; /reset clears the conversation, /exit quits.
    Chat {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Let the model think before answering (off adds an empty think block).
        #[arg(long)]
        think: bool,
        #[command(flatten)]
        exp: ExpArgs,
        #[command(flatten)]
        gpu: GpuArgs,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// Run Qwen4 on the CPU reference: slow and exact, for checking faster code.
    /// Prints the most likely next tokens, then writes an answer if asked to.
    Reference {
        model: PathBuf,
        #[arg(required_unless_present = "file")]
        text: Option<String>,
        /// Read the text from a file.
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        /// Put the text in the chat template (without thinking).
        #[arg(long)]
        chat: bool,
        #[arg(long, default_value_t = 5)]
        n: usize,
        /// Tokens to generate, always taking the most likely one.
        #[arg(long, default_value_t = 0)]
        max_tokens: usize,
        /// Prompt tokens processed together.
        #[arg(long, default_value_t = 256)]
        batch: usize,
        /// Also score how well the model predicts the text itself.
        #[arg(long)]
        score: bool,
        /// Compare the GPU with the reference on this text instead. The
        /// reference then rounds weights and cached values as the GPU does.
        #[arg(long, conflicts_with_all = ["max_tokens", "score"])]
        compare_gpu: bool,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// OpenAI-compatible HTTP server for harnesses (Hibiscus and others):
    /// POST /v1/chat/completions (streaming, tool calls) and GET /v1/models.
    /// Requests run one at a time; a request that continues the previous
    /// conversation only reads its new messages.
    ///
    /// Give several models as NAME=PATH to let clients pick one by name. One
    /// model is in memory at a time: a request for another one unloads the
    /// current model and loads the requested one (the first given loads at start).
    Serve {
        #[arg(required = true, num_args = 1.., value_name = "MODEL")]
        models: Vec<String>,
        /// Address to listen on (0.0.0.0 = reachable from other machines).
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Model name for /v1/models when one model is given without NAME=.
        /// With one model, any name is accepted in requests. Default: the file
        /// name without .gguf.
        #[arg(long)]
        name: Option<String>,
        /// Longest answer when the request doesn't say (max_tokens). Thinking gets
        /// half of an answer's limit, up to 16384 tokens.
        #[arg(long, default_value_t = 32768)]
        max_tokens: usize,
        /// Let the model think before answering, unless the request turns it
        /// off (chat_template_kwargs.enable_thinking).
        #[arg(long)]
        think: bool,
        /// Require this key as "Authorization: Bearer KEY".
        #[arg(long)]
        api_key: Option<String>,
        /// Chats kept at once. Each request continues the chat whose text it
        /// extends; the others wait in RAM (their GPU state copied out), so
        /// switching between chats doesn't read them again.
        #[arg(long, default_value_t = 4)]
        chats: usize,
        /// RAM for chats waiting their turn, in GB. The least recently used
        /// chat is dropped when over it.
        #[arg(long, default_value_t = 3.0)]
        park_gb: f64,
        /// Let Qwen4 read PNG and JPEG pictures, with this file (mmproj-*.gguf).
        #[arg(long, value_name = "FILE")]
        images: Option<PathBuf>,
        #[command(flatten)]
        exp: ExpArgs,
        #[command(flatten)]
        gpu: GpuArgs,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// Check that batched prompt processing gives the same result as one token
    /// at a time, and compare their speed.
    PrefillCheck {
        model: PathBuf,
        text: String,
        #[command(flatten)]
        exp: ExpArgs,
        #[command(flatten)]
        gpu: GpuArgs,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// Compare the CPU kernels on real weights: accuracy against the f32
    /// reference and GB/s with the chosen thread count.
    CpuCheck {
        model: PathBuf,
        #[arg(long, default_value = "blk.0.ffn_up.weight")]
        tensor: String,
        #[command(flatten)]
        cpu: CpuArgs,
    },
    /// Replay a route trace (recorded with OMNI_ROUTE_TRACE=path) against
    /// expert cache policies and print each one's hit rate and loads per token.
    CacheSim {
        trace: PathBuf,
        /// Cached experts per layer.
        #[arg(long, default_value_t = 70)]
        slots: usize,
        #[arg(long, default_value_t = 256)]
        experts: usize,
    },
    /// Compare GPU and CPU results for a weight matrix, and measure GPU speed.
    GpuCheck {
        model: PathBuf,
        #[arg(long, default_value = "blk.0.ffn_up.weight")]
        tensor: String,
    },
}

#[derive(clap::Args, Clone, Copy)]
struct GpuArgs {
    /// Run the matrix products of the GPU layers (from the plan) on the GPU.
    /// Needs a build with `--features cuda`.
    #[arg(long)]
    gpu: bool,
    /// VRAM for weights, in GB.
    #[arg(long, default_value_t = 7.0)]
    vram_gb: f64,
    /// Force this many layers onto the GPU.
    #[arg(long)]
    gpu_layers: Option<usize>,
    /// What to do with layers that don't fit in VRAM.
    #[arg(long, value_enum, default_value_t = Offload::Cpu)]
    offload: Offload,
    /// Row sharing for the CPU layers (with --offload cpu): the GPU may take up to
    /// this share of each CPU-layer matrix's rows, copied from pinned RAM, while
    /// the CPU does the rest at the same time. The share tunes itself per batch
    /// size; one-token products (where RAM speed is the limit) stay on the CPU.
    /// 0 turns it off. Pins this share of the CPU layers' weights in RAM.
    /// Changes rounding a little from run to run; use 0 for byte-identical repeats.
    #[arg(long, default_value_t = 0.5)]
    pcie_frac: f64,
    /// Longest conversation, in tokens, the GPU KV cache is sized for. Each
    /// 1,000 tokens costs about 25 MB of VRAM.
    #[arg(long, default_value_t = 16384)]
    ctx: usize,
    /// Store the GPU KV cache as int8 with a scale per 32 values (Q8_0 style)
    /// instead of f16: half the VRAM per token, so twice the --ctx for the same
    /// VRAM. Near-lossless, but not bit-identical to f16.
    #[arg(long)]
    kv8: bool,
    /// MoE models: don't load the experts that were hot last time at startup,
    /// and don't save them after each answer (they go to MODEL.hot).
    #[arg(long)]
    no_hot_experts: bool,
    /// MoE models, experimental (Betelgeuse-style): pin this many GB of RAM for
    /// experts that miss VRAM. Missed experts held there are copied to the GPU
    /// and run there, while the CPU runs the rest. 0 = off. Counts against
    /// your RAM budget (the experts' file pages are released in exchange).
    /// Qwen4 pins the file pages themselves, and keeps no second copy.
    #[arg(long, default_value_t = 0.0)]
    stream_gb: f64,
}

#[derive(clap::Args, Clone)]
struct CpuArgs {
    /// CPU threads for the layers computed on the CPU.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Pin to these logical CPUs, like `taskset` (e.g. 6,7,14,15 = physical cores 6 and 7 on rkb).
    #[arg(long, value_delimiter = ',')]
    cpus: Option<Vec<usize>>,
    /// Q8_0 kernel for the CPU layers.
    #[arg(long, value_enum, default_value_t = Kernel::Auto)]
    cpu_kernel: Kernel,
}

/// Pins the process, starts the thread pool and picks the kernel.
fn setup_cpu(c: &CpuArgs) -> Result<()> {
    if let Some(cpus) = &c.cpus {
        omni::q8::pin_to_cpus(cpus)?;
        anyhow::ensure!(c.threads <= cpus.len(), "--threads {} is more than the {} CPUs given to --cpus", c.threads, cpus.len());
    }
    omni::q8::init_threads(c.threads)?;
    let k = omni::q8::set_kernel(c.cpu_kernel)?;
    let pinned = c.cpus.as_ref().map(|v| format!(", pinned to CPUs {v:?}")).unwrap_or_default();
    eprintln!("[CPU: {} threads, {k:?} kernel{pinned}]", c.threads);
    Ok(())
}

#[derive(clap::ValueEnum, Clone, Copy, PartialEq, Eq, Debug)]
enum Offload {
    /// Compute them on the CPU with --threads threads (default).
    Cpu,
    /// Keep their weights in pinned RAM and stream them to the GPU each token
    /// (uses about one CPU thread, but limited by PCIe speed).
    Stream,
}

/// Options for layouts that can't be confirmed without a reference model.
#[derive(clap::Args, Clone, Copy)]
struct ExpArgs {
    /// How DeltaNet's 32 value heads map onto its 16 key heads.
    #[arg(long, value_enum, default_value_t = HeadMap::Tile)]
    head_map: HeadMap,
    /// How attn_q splits into query and output gate.
    #[arg(long, value_enum, default_value_t = QLayout::PerHead)]
    q_layout: QLayout,
    /// Print each layer's hidden-state RMS to stderr.
    #[arg(long)]
    trace: bool,
    /// Prompt tokens processed together (each weight is read once per batch).
    /// Default: 2048 for Qwen4, 32 for other models.
    #[arg(long)]
    batch: Option<usize>,
    /// Print where the time went (GPU and CPU products, DeltaNet, attention).
    #[arg(long)]
    profile: bool,
    /// Speculative decoding with the model's MTP block: it guesses the next
    /// token, and the main model checks two tokens per pass. Same output, faster.
    #[arg(long)]
    mtp: bool,
    /// Pause MTP drafting while its running acceptance rate is below this; it
    /// retries after 32 tokens. Default: 0.65 for the 9B (its break-even on
    /// rkb), 0.4 for MoE models (measured best on the 35B). Qwen4 ignores this
    /// and --mtp-min-p: it weighs each guess by its measured cost.
    #[arg(long)]
    mtp_min: Option<f64>,
    /// Longest chain of MTP guesses per pass (1 = one guess, no chaining).
    /// Default: 2 for the 9B (code 9.5 -> 12.4 tokens/s with row sharing), 1 for
    /// MoE models (on the 35B every verified token adds its own CPU experts, so
    /// deeper chains lose: depth 1/2/3 ran at ~37/35/33 tokens/s).
    #[arg(long)]
    mtp_depth: Option<usize>,
    /// Add another chained MTP guess only when the MTP block gives it at least
    /// this probability.
    #[arg(long, default_value_t = 0.5)]
    mtp_min_p: f32,
    /// Lookup drafting: when the last 4 tokens appeared earlier in the
    /// conversation, guess up to this many tokens that followed them (0 = off).
    /// Helps when answers copy earlier text verbatim (e.g. returning a whole
    /// file with a small edit); otherwise --mtp alone is faster. Try 8.
    /// Qwen4 with --mtp guesses up to 63 by default, once 12 tokens are the same.
    #[arg(long)]
    lookup: Option<usize>,
    /// Pause lookup drafting while its running acceptance rate is below this.
    #[arg(long, default_value_t = 0.5)]
    lookup_min: f64,
    /// MoE models: renormalize the chosen experts' weights to sum to 1
    /// (experiment option).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    moe_norm_topk: bool,
    /// Which hidden state the MTP block reads (experiment option).
    #[arg(long, value_enum, default_value_t = MtpHidden::Pre)]
    mtp_hidden: MtpHidden,
    /// Order of the MTP block's two inputs (experiment option).
    #[arg(long, value_enum, default_value_t = MtpOrder::EmbedFirst)]
    mtp_order: MtpOrder,
}

impl ExpArgs {
    fn batch(self) -> usize {
        self.batch.unwrap_or(32)
    }

    fn drafts(self, cfg: &ModelConfig) -> DraftConfig {
        let (depth, min) = self.mtp_defaults(cfg.is_moe());
        DraftConfig { mtp: self.mtp, mtp_min: min, mtp_depth: depth, mtp_min_p: self.mtp_min_p, lookup: self.lookup(cfg), lookup_min: self.lookup_min }
    }

    /// --lookup, with the default for this kind of model.
    fn lookup(&self, cfg: &ModelConfig) -> usize {
        self.lookup.unwrap_or(if cfg.qwen4.is_some() && self.mtp { MAX_COPY } else { 0 })
    }

    /// --mtp-depth and --mtp-min, with the defaults for this kind of model.
    fn mtp_defaults(&self, moe: bool) -> (usize, f64) {
        let depth = self.mtp_depth.unwrap_or(if moe { 1 } else { 2 }).max(1);
        let min = self.mtp_min.unwrap_or(if moe { 0.4 } else { 0.65 });
        (depth, min)
    }

    /// Most draft tokens to keep snapshots for. Qwen4 undoes longer copies without them.
    fn max_drafts(&self, cfg: &ModelConfig) -> usize {
        let mtp = if self.mtp { self.mtp_defaults(cfg.is_moe()).0 } else { 0 };
        if cfg.qwen4.is_some() { mtp } else { mtp.max(self.lookup(cfg)) }
    }

    fn options(self) -> Options {
        Options { head_map: self.head_map, q_layout: self.q_layout, mtp_hidden: self.mtp_hidden, mtp_order: self.mtp_order, moe_norm_topk: self.moe_norm_topk, trace: self.trace }
    }
}

fn main() -> Result<()> {
    run(Cli::parse().cmd)
}

fn run(cmd: Cmd) -> Result<()> {
    match cmd {
        #[cfg(target_os = "linux")]
        Cmd::Setup(a) => setup::setup(a),
        #[cfg(target_os = "linux")]
        Cmd::Start(a) => run(Cli::parse_from(setup::start(a)?).cmd),
        Cmd::Inspect { model, tensors } => inspect(&Header::read_path(&model)?, tensors),
        Cmd::Plan { model, vram_gb, ram_gb, kv8, gpu_layers, ctx, gpu_bw, ram_bw } => {
            let h = Header::read_path(&model)?;
            let cfg = ModelConfig::from_header(&h)?;
            if let Some(q) = &cfg.qwen4 {
                let o = MemoryOptions { vram_budget: (vram_gb.unwrap_or(8.2) * 1e9) as u64, ram_budget: (ram_gb * 1e9) as u64, context: ctx, kv8 };
                return print_memory_plan(&h, &cfg, q, &o);
            }
            let opt = PlanOptions {
                vram_budget: (vram_gb.unwrap_or(6.0) * 1e9) as u64,
                gpu_layers,
                context: ctx,
                gpu_bandwidth_gbs: gpu_bw,
                ram_bandwidth_gbs: ram_bw,
            };
            print_plan(&h, &cfg, &opt)
        }
        Cmd::FfnCheck { model, layer, token } => ffn_check(&model, layer, token),
        Cmd::Stats { model, pattern } => stats(&model, &pattern),
        Cmd::Tokenize { model, text } => tokenize(&model, &text),
        Cmd::Top { model, text, n, exp, gpu, cpu } => {
            setup_cpu(&cpu)?;
            if is_qwen4(&model)? {
                return qwen4_gpu(&model, &text, Predict { top: n, max_tokens: 0, batch: exp.batch(), score: false, limit: 0 }, exp, gpu);
            }
            top(&model, &text, n, exp, gpu)
        }
        Cmd::Generate { model, prompt, prompt_file, max_tokens, think, raw, exp, gpu, cpu } => {
            setup_cpu(&cpu)?;
            let prompt = match (prompt, prompt_file) {
                (Some(p), _) => p,
                (None, Some(f)) => std::fs::read_to_string(&f).with_context(|| format!("reading the prompt from {}", f.display()))?,
                (None, None) => anyhow::bail!("give --prompt or --prompt-file"),
            };
            if is_qwen4(&model)? {
                let text = if raw { prompt } else { chat_turn_text(&prompt, think, true, true) };
                return qwen4_gpu(&model, &text, Predict { top: 0, max_tokens, batch: exp.batch(), score: false, limit: 0 }, exp, gpu);
            }
            generate(&model, &prompt, max_tokens, think, raw, exp, gpu)
        }
        Cmd::Chat { model, max_tokens, think, exp, gpu, cpu } => {
            setup_cpu(&cpu)?;
            chat(&model, max_tokens, think, exp, gpu)
        }
        Cmd::Serve { models, host, port, name, max_tokens, think, api_key, chats, park_gb, images, exp, gpu, cpu } => {
            setup_cpu(&cpu)?;
            serve::serve(serve::ServeOptions { models, host, port, name, max_tokens, think, api_key, keep: serve::Keep { chats, park_bytes: (park_gb.max(0.0) * 1e9) as usize }, images, exp, gpu })
        }
        Cmd::Reference { model, text, file, chat, n, max_tokens, batch, score, compare_gpu, cpu } => {
            setup_cpu(&cpu)?;
            let text = match (text, file) {
                (Some(t), _) => t,
                (None, Some(f)) => std::fs::read_to_string(&f).with_context(|| format!("reading the text from {}", f.display()))?,
                (None, None) => anyhow::bail!("give a text or --file"),
            };
            let text = if chat { chat_turn_text(&text, false, true, true) } else { text };
            if compare_gpu {
                return compare_qwen4(&model, &text, batch);
            }
            let file = GgufFile::open(&model)?;
            let m = Reference::new(&file)?;
            let mut st = m.state();
            let run = |ids: &[u32], all: bool| {
                let h = m.forward(&mut st, ids, |_, _| {})?;
                m.logits(&if all { h } else { h.last() })
            };
            predict(&file, &m.cfg, run, &text, Predict { top: n, max_tokens, batch, score, limit: usize::MAX })?;
            Ok(())
        }
        Cmd::PrefillCheck { model, text, exp, gpu, cpu } => {
            setup_cpu(&cpu)?;
            prefill_check(&model, &text, exp, gpu)
        }
        Cmd::CpuCheck { model, tensor, cpu } => {
            setup_cpu(&cpu)?;
            cpu_check(&model, &tensor)
        }
        Cmd::GpuCheck { model, tensor } => gpu_check(&model, &tensor),
        Cmd::CacheSim { trace, slots, experts } => cache_sim(&trace, slots, experts),
    }
}

fn inspect(h: &Header, tensors: bool) -> Result<()> {
    println!("GGUF v{}  {} tensors in {} file(s)", h.version, h.tensors.len(), h.data_offsets.len());
    for (k, v) in &h.metadata {
        println!("  {k} = {}", v.summary());
    }
    let cfg = ModelConfig::from_header(h)?;
    println!("\n{cfg:#?}");
    println!("file size implied by tensor table: {:.2} GB", gb(h.expected_file_size()?));
    if let Some(q) = &cfg.qwen4 {
        let t = check_tensors(h, &cfg, q)?;
        println!("tensor check: all {} tensors Qwen4 needs are there with the right shapes", t.placed.len());
        if !t.unknown.is_empty() {
            println!("  {} tensors are not known to Omni and would be ignored: {}", t.unknown.len(), t.unknown.join(", "));
        }
    }
    if tensors {
        for t in &h.tensors {
            println!("  {:<44} {:?} {:?} {:>8.1} MB", t.name, t.dims, t.ty, t.size_bytes().unwrap_or(0) as f64 / 1e6);
        }
    }
    Ok(())
}

fn print_memory_plan(h: &Header, cfg: &ModelConfig, q: &Qwen4Config, o: &MemoryOptions) -> Result<()> {
    let p = plan_memory(h, cfg, q, o)?;
    let row = |name: &str, bytes: u64| println!("  {name:<44} {:>6.2} GB", gb(bytes));
    println!("{}  ·  {} layers  ·  context {}  ·  {} KV cache\n", cfg.name, cfg.n_layers, o.context, if o.kv8 { "8-bit" } else { "16-bit" });
    println!("VRAM");
    row("hyper-connections", p.hyper);
    row("attention, DeltaNet, shared experts, head", p.dense - p.hyper);
    row("KV cache and sparse-attention index", p.kv);
    row("DeltaNet states", p.state);
    row("scratch buffers and CUDA", VRAM_RESERVE);
    row(&format!("experts: {} of {} per layer", p.experts_on_gpu, p.n_expert), p.experts_on_gpu as u64 * p.expert_round);
    println!("  {:<44} {:>6.2} of {:.2} GB{}\n", "total", gb(p.vram), gb(o.vram_budget), if p.fits_vram { "" } else { "  DOES NOT FIT" });
    println!("RAM");
    row(&format!("experts: the other {} per layer", p.n_expert - p.experts_on_gpu), (p.n_expert - p.experts_on_gpu) as u64 * p.expert_round);
    row("token embeddings", p.embed);
    row("the program itself", RAM_RESERVE);
    println!("  {:<44} {:>6.2} of {:.2} GB{}\n", "total", gb(p.ram), gb(o.ram_budget), if p.fits_ram { "" } else { "  DOES NOT FIT" });
    println!("Disk (use an SSD)");
    row("n-gram table", p.ngram);
    println!("  {} rows, {} bytes, read per token\n", q.ngram.as_ref().map_or(0, |g| g.heads()), p.ngram_read_per_token);
    println!("Experts per layer in VRAM, by context length:");
    println!("  {:>8}  {:>12}  {:>12}", "context", "16-bit KV", "8-bit KV");
    for ctx in [8192, 32768, 65536, 131072, 262144] {
        let cell = |kv8| -> Result<String> {
            let p = plan_memory(h, cfg, q, &MemoryOptions { context: ctx, kv8, ..o.clone() })?;
            Ok(if p.fits_vram && p.fits_ram { p.experts_on_gpu.to_string() } else { "doesn't fit".into() })
        };
        println!("  {ctx:>8}  {:>12}  {:>12}", cell(false)?, cell(true)?);
    }
    Ok(())
}

fn print_plan(h: &Header, cfg: &ModelConfig, opt: &PlanOptions) -> Result<()> {
    let p = make_plan(h, cfg, opt)?;
    println!("{}  ·  {} layers  ·  context {}  ·  VRAM budget {:.1} GB\n", cfg.name, cfg.n_layers, opt.context, gb(opt.vram_budget));
    println!("  {:>5}  {:<9}  {:>9}  {:>9}  device", "layer", "kind", "weights", "state");
    for l in &p.layers {
        println!(
            "  {:>5}  {:<9}  {:>6.0} MB  {:>6.1} MB  {}",
            l.index,
            format!("{:?}", l.kind),
            l.weight_bytes as f64 / 1e6,
            l.state_bytes as f64 / 1e6,
            if l.device == Device::Gpu { "GPU" } else { "CPU" }
        );
    }
    let on_gpu = p.layers.iter().filter(|l| l.device == Device::Gpu).count();
    println!("\n  output head on GPU: {:.2} GB   embeddings in RAM: {:.2} GB", gb(p.head_bytes), gb(p.embed_bytes));
    println!("  GPU: {on_gpu} layers, {:.2} GB   CPU: {} layers, {:.2} GB (incl. embeddings)", gb(p.gpu_bytes), cfg.n_layers - on_gpu, gb(p.cpu_bytes));
    println!(
        "  read per token: {:.2} GB on GPU, {:.2} GB from RAM  ->  about {:.0} tokens/s (bandwidth bound, before overheads)",
        gb(p.gpu_read_per_token),
        gb(p.cpu_read_per_token),
        p.est_tokens_per_s
    );
    if p.over_budget {
        println!("  WARNING: this plan does not fit in the VRAM budget.");
    }
    Ok(())
}

fn ffn_check(path: &std::path::Path, layer: usize, token: u32) -> Result<()> {
    let file = GgufFile::open(path)?;
    ModelConfig::from_header(&file.header)?.ensure_runnable()?;
    let m = Model::new(&file, Options::default())?;
    let t0 = Instant::now();
    let x = m.embed(token)?;
    let y = m.ffn(layer, std::slice::from_ref(&x))?.remove(0);
    let t1 = t0.elapsed();
    let logits = m.logits(&y)?;
    let t2 = t0.elapsed();
    let rms = |v: &[f32]| (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32).sqrt();
    println!("weights: {:?}", m.weight_type());
    println!("embed rms {:.4}  ffn out rms {:.4}  ({:.1} ms)", rms(&x), rms(&y), t1.as_secs_f64() * 1e3);
    println!("logits: {} values, argmax {}  ({:.1} ms total)", logits.len(), omni::ops::argmax(&logits), t2.as_secs_f64() * 1e3);
    println!("Finite: {}", logits.iter().all(|v| v.is_finite()));
    Ok(())
}

fn stats(path: &std::path::Path, pattern: &str) -> Result<()> {
    let file = GgufFile::open(path)?;
    let mut found = 0;
    for t in file.header.tensors.iter().filter(|t| t.name.contains(pattern)) {
        found += 1;
        let (_, data) = file.tensor_data(&t.name)?;
        let (cols, rows) = (t.cols() as usize, t.rows() as usize);
        let mut row = vec![0.0f32; cols];
        let (mut min, mut max, mut sum, mut sq) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0.0f64);
        for r in 0..rows {
            omni::ops::row_to_f32(t.ty, data, cols, r, &mut row)
                .with_context(|| format!("reading row {r} of {}", t.name))?;
            for &v in &row {
                min = min.min(v);
                max = max.max(v);
                sum += v as f64;
                sq += (v as f64) * (v as f64);
            }
        }
        let n = (cols * rows) as f64;
        println!("{:<40} {:>10?} min {:>9.4} mean {:>9.4} max {:>9.4} rms {:>8.4}", t.name, t.dims, min, sum / n, max, (sq / n).sqrt());
    }
    if found == 0 {
        anyhow::bail!("no tensor name contains {pattern:?}; run `omni inspect --tensors` to list them");
    }
    Ok(())
}

fn tokenize(path: &std::path::Path, text: &str) -> Result<()> {
    let h = Header::read_path(path)?;
    let tok = Tokenizer::from_header(&h)?;
    let ids = tok.encode(text)?;
    for id in &ids {
        println!("{id:>7}  {:?}", tok.token_str(*id));
    }
    let back = tok.decode(&ids)?;
    println!("{} tokens; decodes back to the same text: {}", ids.len(), back == text);
    if back != text {
        println!("decoded: {back:?}");
    }
    Ok(())
}

/// Runs `ids` through the model in batches and returns the logits after the last one.
fn prefill(m: &Model, st: &mut State, ids: &[u32], batch: usize) -> Result<Vec<f32>> {
    anyhow::ensure!(!ids.is_empty(), "the prompt encoded to zero tokens");
    anyhow::ensure!(batch >= 1, "--batch must be at least 1");
    let t0 = Instant::now();
    let start = st.pos;
    let mut logits = Vec::new();
    for chunk in ids.chunks(batch) {
        let at = st.pos;
        logits = m.forward_batch(st, chunk).with_context(|| format!("prompt tokens {}..{}", at - start, at - start + chunk.len()))?;
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("[prompt: {} tokens in {:.2} s, {:.1} tokens/s, batch {batch}]", ids.len(), secs, ids.len() as f64 / secs.max(1e-9));
    Ok(logits)
}

/// Greedy generation until a stop token or `max_tokens`, printing as it goes.
/// Returns (tokens, seconds, whether a stop token is already in the state).
fn respond(sess: &mut Session, tok: &Tokenizer, max_tokens: usize, stop: &[u32]) -> Result<(usize, f64, bool)> {
    use std::io::Write;
    let t0 = Instant::now();
    let mut pending = Vec::new();
    let mut out = std::io::stdout().lock();
    let mut n = 0;
    let mut stop_fed = false;
    while n < max_tokens {
        let step = sess.next(stop, max_tokens - n).with_context(|| format!("generating token {}", n + 1))?;
        for &id in &step.tokens {
            // Print only complete UTF-8; a character can span several tokens.
            pending.extend(tok.token_bytes(id)?);
            match std::str::from_utf8(&pending) {
                Ok(s) => {
                    write!(out, "{s}")?;
                    pending.clear();
                }
                Err(e) if e.error_len().is_some() => {
                    write!(out, "{}", String::from_utf8_lossy(&pending))?;
                    pending.clear();
                }
                Err(_) => {}
            }
            n += 1;
        }
        out.flush()?;
        if step.stopped {
            stop_fed = step.stop_fed;
            break;
        }
    }
    writeln!(out)?;
    Ok((n, t0.elapsed().as_secs_f64(), stop_fed))
}

/// Feeds prompt tokens and reports the speed.
fn feed_prompt(sess: &mut Session, ids: &[u32], batch: usize) -> Result<()> {
    let t0 = Instant::now();
    sess.feed(ids)?;
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("[prompt: {} tokens in {:.2} s, {:.1} tokens/s, batch {batch}]", ids.len(), secs, ids.len() as f64 / secs.max(1e-9));
    Ok(())
}

/// One user message as prompt text. `first`: it starts the conversation.
fn chat_turn_text(msg: &str, think: bool, qwen4: bool, first: bool) -> String {
    if qwen4 {
        let setup = if first { omni::chat::qwen4_setup(if think { Effort::High } else { Effort::Off }, None) } else { String::new() };
        return format!("{setup}<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>{}", if think { "" } else { "</think>" });
    }
    let mut t = format!("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n");
    if !think {
        t.push_str("<think>\n\n</think>\n\n");
    }
    t
}

fn stop_tokens(m: &Model, tok: &Tokenizer) -> Result<Vec<u32>> {
    let im_end = tok.token_id("<|im_end|>").context("the vocabulary has no <|im_end|> token, so the chat template can't be used; try --raw")?;
    Ok([m.cfg.eos_token, Some(im_end)].into_iter().flatten().collect())
}

struct Predict {
    /// Most likely next tokens to print.
    top: usize,
    max_tokens: usize,
    /// Prompt tokens run together.
    batch: usize,
    score: bool,
    /// Longest text, prompt and answer together.
    limit: usize,
}

/// Reads a text with a Qwen4 model, then continues it with the most likely
/// tokens. `run` takes tokens and returns next-token scores for all of them, or
/// for the last one.
fn predict(file: &GgufFile, cfg: &ModelConfig, mut run: impl FnMut(&[u32], bool) -> Result<Rows>, text: &str, o: Predict) -> Result<()> {
    use std::io::Write;
    let Predict { top, max_tokens, batch, score, limit } = o;
    anyhow::ensure!(batch >= 1, "--batch must be at least 1");
    let tok = Tokenizer::from_header(&file.header)?;
    let ids = tok.encode(text)?;
    anyhow::ensure!(!ids.is_empty(), "the text encoded to zero tokens");
    anyhow::ensure!(ids.len() <= limit, "the text has {} tokens, over the limit of {limit}", ids.len());
    let t0 = Instant::now();
    let mut logits = Vec::new();
    let (mut loss, mut right, mut scored) = (0.0f64, 0, 0);
    for (c, chunk) in ids.chunks(batch).enumerate() {
        let l = run(chunk, score)?;
        for (t, &next) in ids.iter().skip(c * batch + 1).take(if score { l.len() } else { 0 }).enumerate() {
            let mut p = l.row(t).to_vec();
            right += (omni::ops::argmax(&p) == next as usize) as usize;
            omni::ops::softmax(&mut p);
            loss -= (p[next as usize].max(f32::MIN_POSITIVE) as f64).ln();
            scored += 1;
        }
        logits = l.row(l.len() - 1).to_vec();
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("[prompt: {} tokens in {secs:.2} s, {:.1} tokens/s]", ids.len(), ids.len() as f64 / secs);
    if scored > 0 {
        println!("predicted {right} of {scored} tokens ({:.0}%), perplexity {:.2}", 100.0 * right as f64 / scored as f64, (loss / scored as f64).exp());
    }
    let mut p = logits.clone();
    omni::ops::softmax(&mut p);
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    for &i in order.iter().take(top) {
        println!("{:>6.2}%  {i:>7}  {:?}", 100.0 * p[i], tok.token_str(i as u32));
    }
    let stop: Vec<u32> = [cfg.eos_token, tok.token_id("<|im_end|>")].into_iter().flatten().collect();
    let (t0, mut made, mut pending) = (Instant::now(), 0, Vec::new());
    while made < max_tokens {
        let id = omni::ops::argmax(&logits) as u32;
        if stop.contains(&id) {
            break;
        }
        made += 1;
        pending.extend(tok.token_bytes(id)?);
        // A character can span several tokens.
        if let Ok(s) = std::str::from_utf8(&pending) {
            print!("{s}");
            std::io::stdout().flush()?;
            pending.clear();
        }
        if ids.len() + made >= limit {
            eprintln!("\n[stopped at the limit of {limit} tokens]");
            break;
        }
        logits = run(&[id], false)?.data;
    }
    if made > 0 {
        println!("{}", String::from_utf8_lossy(&pending));
        let secs = t0.elapsed().as_secs_f64();
        eprintln!("[generated {made} tokens in {secs:.2} s, {:.2} tokens/s]", made as f64 / secs);
    }
    Ok(())
}

/// `top` and `generate` for Qwen4, on the GPU.
#[cfg(feature = "cuda")]
fn qwen4_gpu(path: &std::path::Path, text: &str, mut o: Predict, exp: ExpArgs, g: GpuArgs) -> Result<()> {
    anyhow::ensure!(g.gpu, "Qwen4 needs --gpu here; `omni reference` runs it on the CPU");
    anyhow::ensure!(!exp.mtp && exp.lookup.unwrap_or(0) == 0 && g.stream_gb == 0.0, "--mtp, --lookup and --stream-gb don't work with Qwen4 yet");
    let file: &'static GgufFile = Box::leak(Box::new(GgufFile::open(path)?));
    let context = g.ctx.min(omni::cuda::qwen4::max_context(file)?);
    o.limit = context;
    o.batch = exp.batch.unwrap_or(omni::cuda::qwen4::GROUP);
    let t0 = Instant::now();
    let mut m = Qwen4Gpu::new(file, qwen4_options(&g, context, None, exp.profile))?;
    eprintln!("[Qwen4 on the GPU: {} of {} experts per layer in VRAM, up to {context} tokens; ready in {:.1} s]", m.experts_per_layer, m.cfg.n_expert, t0.elapsed().as_secs_f64());
    let cfg = m.cfg.clone();
    let mut parts = Vec::new();
    let run = |ids: &[u32], all: bool| {
        let out = m.forward(ids, all);
        if exp.profile {
            parts.push((ids.len(), m.take_times()));
        }
        out
    };
    predict(file, &cfg, run, text, o)?;
    for (what, one) in [("prompt", false), ("generation", true)] {
        let mut sum: Vec<(&str, f64)> = Vec::new();
        let steps = parts.iter().filter(|(n, _)| (*n == 1) == one);
        let tokens: usize = steps.clone().map(|(n, _)| n).sum();
        for (part, t) in steps.flat_map(|(_, t)| t) {
            match sum.iter_mut().find(|(p, _)| p == part) {
                Some((_, s)) => *s += t.as_secs_f64(),
                None => sum.push((part, t.as_secs_f64())),
            }
        }
        if tokens > 0 {
            let list: Vec<String> = sum.iter().map(|(p, s)| format!("{p} {:.2}", s * 1e3 / tokens as f64)).collect();
            eprintln!("[{what}, ms per token: {}]", list.join(", "));
        }
    }
    eprintln!("[{}]", m.report()?);
    if let Some(r) = ram_report() {
        eprintln!("[{r}]");
    }
    Ok(())
}

/// Qwen4's MTP block is in a file of its own: `mtp-*.gguf` in the model's folder.
#[cfg(feature = "cuda")]
fn find_mtp(model: &std::path::Path) -> Result<PathBuf> {
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let is_mtp = |p: &PathBuf| p.extension().is_some_and(|e| e == "gguf") && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mtp-"));
    let files = std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?;
    let mut found: Vec<PathBuf> = files.filter_map(|f| Some(f.ok()?.path())).filter(is_mtp).collect();
    anyhow::ensure!(found.len() == 1, "--mtp needs one mtp-*.gguf file in {}, found {}", dir.display(), found.len());
    Ok(found.remove(0))
}

#[cfg(feature = "cuda")]
fn qwen4_options(g: &GpuArgs, context: usize, mtp: Option<(&'static GgufFile, usize)>, profile: bool) -> omni::cuda::qwen4::Options {
    omni::cuda::qwen4::Options { vram: (g.vram_gb * 1e9) as u64, context, experts: None, mtp, pin: (g.stream_gb.max(0.0) * 1e9) as u64, profile }
}

#[cfg(not(feature = "cuda"))]
fn qwen4_gpu(_: &std::path::Path, _: &str, _: Predict, _: ExpArgs, _: GpuArgs) -> Result<()> {
    anyhow::bail!("this build has no CUDA support; rebuild with `cargo build --release --features cuda`")
}

/// Runs a text on the CPU reference and on the GPU. First each layer alone, from
/// the reference's input, then the whole model.
#[cfg(feature = "cuda")]
fn compare_qwen4(path: &std::path::Path, text: &str, batch: usize) -> Result<()> {
    use omni::cuda::qwen4::{max_context, Options, GROUP};
    use omni::ops::{argmax, softmax};
    anyhow::ensure!((1..=GROUP).contains(&batch), "--batch must be between 1 and {GROUP}");
    let file: &'static GgufFile = Box::leak(Box::new(GgufFile::open(path)?));
    let ids = Tokenizer::from_header(&file.header)?.encode(text)?;
    let context = max_context(file)?.min(ids.len());
    let r = Reference::new(file)?.round_like_gpu()?;
    let mut m = Qwen4Gpu::new(file, Options { vram: 8_200_000_000, context, experts: None, mtp: None, pin: 0, profile: false })?;
    let layers = r.cfg.n_layers;
    // Per layer: squared difference and squared size of what the layer adds.
    let add = |sums: &mut [(f64, f64)], got: &[Rows], xs: &[Rows]| {
        for (i, g) in got.iter().enumerate() {
            for ((a, b), before) in g.data.iter().zip(&xs[i + 1].data).zip(&xs[i].data) {
                sums[i].0 += ((a - b) as f64).powi(2);
                sums[i].1 += ((b - before) as f64).powi(2);
            }
        }
    };
    let show = |sums: &[(f64, f64)]| {
        for (i, (d, s)) in sums.iter().enumerate() {
            print!("  {i:>2} {:?} {:.4}%{}", r.cfg.layer_kind(i), 100.0 * (d / s).sqrt(), if i % 4 == 3 { "\n" } else { "" });
        }
    };
    println!("error of each layer alone, relative to what the layer adds");
    // The CPU's expert kernel rounds its inputs. Repeating a few tokens brings
    // all their experts into VRAM, which leaves only the GPU's own error.
    let few = &ids[..ids.len().min(m.experts_per_layer / r.cfg.n_expert_used)];
    let mut xs = vec![r.streams(few)?];
    r.forward(&mut r.state(), few, |_, x| xs.push(x.clone()))?;
    let (mut sums, mut on_cpu) = (vec![], u64::MAX);
    for _ in 0..40 {
        if on_cpu == 0 {
            break;
        }
        let before = m.expert_misses()?;
        let got = m.each_layer(&xs[..layers], few)?;
        on_cpu = m.expert_misses()? - before;
        sums = vec![(0.0, 0.0); layers];
        add(&mut sums, &got, &xs);
        m.reset()?;
    }
    println!("first {} tokens, {on_cpu} experts on the CPU:", few.len());
    show(&sums);
    let mut st = r.state();
    let mut want = Vec::new();
    let mut sums = vec![(0.0, 0.0); layers];
    for chunk in ids.chunks(batch) {
        let mut xs = vec![r.streams(chunk)?];
        let h = r.forward(&mut st, chunk, |_, x| xs.push(x.clone()))?;
        want.extend(r.logits(&h)?.data);
        add(&mut sums, &m.each_layer(&xs[..layers], chunk)?, &xs);
    }
    println!("all {} tokens, with experts that miss VRAM on the CPU:", ids.len());
    show(&sums);
    m.reset()?;
    let got = m.forward(&ids, true)?;
    let (mut same, mut kl, mut loss) = (0, 0.0f64, [0.0f64; 2]);
    let vocab = got.dim;
    for (t, (a, b)) in got.data.chunks_exact(vocab).zip(want.chunks_exact(vocab)).enumerate() {
        let (mut a, mut b) = (a.to_vec(), b.to_vec());
        same += (argmax(&a) == argmax(&b)) as usize;
        softmax(&mut a);
        softmax(&mut b);
        kl += b.iter().zip(&a).filter(|(b, _)| **b > 0.0).map(|(b, a)| *b as f64 * (*b as f64 / a.max(f32::MIN_POSITIVE) as f64).ln()).sum::<f64>();
        if let Some(&next) = ids.get(t + 1) {
            for (l, p) in loss.iter_mut().zip([&a, &b]) {
                *l -= (p[next as usize].max(f32::MIN_POSITIVE) as f64).ln();
            }
        }
    }
    let n = ids.len() as f64;
    println!("whole model over {} tokens: same first choice {same}, mean KL divergence {:.5}", ids.len(), kl / n);
    let ppl = loss.map(|l| (l / (n - 1.0).max(1.0)).exp());
    println!("perplexity: GPU {:.4}, reference {:.4}", ppl[0], ppl[1]);
    println!("{}", m.report()?);
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn compare_qwen4(_: &std::path::Path, _: &str, _: usize) -> Result<()> {
    anyhow::bail!("this build has no CUDA support; rebuild with `cargo build --release --features cuda`")
}

fn is_qwen4(path: &std::path::Path) -> Result<bool> {
    Ok(ModelConfig::from_header(&Header::read_path(path)?)?.qwen4.is_some())
}

fn top(path: &std::path::Path, text: &str, n: usize, exp: ExpArgs, g: GpuArgs) -> Result<()> {
    let opt = exp.options();
    let file = open_static(path)?;
    let tok = Tokenizer::from_header(&file.header)?;
    let gpu = setup_gpu(path, file, g, false, 0, None)?;
    let mut m = Model::new(file, opt)?;
    m.accel = gpu.as_deref();
    let ids = tok.encode(text)?;
    let mut st = State::new(&m.cfg);
    let mut p = prefill(&m, &mut st, &ids, exp.batch())?;
    omni::ops::softmax(&mut p);
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
    println!("options: {:?} / {:?}", opt.head_map, opt.q_layout);
    if let Some(r) = m.accel.and_then(|a| a.report()) {
        eprintln!("[{r}]");
    }
    for &i in order.iter().take(n) {
        println!("  {:>6.2}%  {:>7}  {:?}", p[i] * 100.0, i, tok.token_str(i as u32));
    }
    Ok(())
}

fn generate(path: &std::path::Path, prompt: &str, max_tokens: usize, think: bool, raw: bool, exp: ExpArgs, g: GpuArgs) -> Result<()> {
    let file = open_static(path)?;
    let tok = Tokenizer::from_header(&file.header)?;
    let cfg = ModelConfig::from_header(&file.header)?;
    let hot = HotList::for_model(path, file, &g);
    let gpu = setup_gpu(path, file, g, exp.mtp, exp.max_drafts(&cfg), hot.as_ref())?;
    let mut m = Model::new(file, exp.options())?;
    m.accel = gpu.as_deref();

    let text = if raw { prompt.to_string() } else { chat_turn_text(prompt, think, false, true) };
    let stop = if raw { m.cfg.eos_token.into_iter().collect() } else { stop_tokens(&m, &tok)? };
    let ids = tok.encode(&text)?;
    let mut sess = Session::new(&m, exp.drafts(&m.cfg), exp.batch())?;
    feed_prompt(&mut sess, &ids, exp.batch())?;
    if exp.profile {
        eprintln!("[profile, prompt] {}", m.profile.summary());
        m.profile.reset();
    }
    let (n, secs, _) = respond(&mut sess, &tok, max_tokens, &stop)?;
    if exp.profile {
        eprintln!("[profile, generation] {}", m.profile.summary());
    }
    eprintln!("[generated {n} tokens in {:.1} s, {:.2} tokens/s]", secs, n as f64 / secs.max(1e-9));
    save_hot(m.accel, hot.as_ref());
    if let Some(r) = ram_report() {
        eprintln!("[{r}]");
    }
    if let Some(a) = sess.draft_summary() {
        eprintln!("[{a}]");
    }
    if let Some(r) = m.accel.and_then(|a| a.report()) {
        eprintln!("[{r}]");
    }
    Ok(())
}

fn chat(path: &std::path::Path, max_tokens: usize, think: bool, exp: ExpArgs, g: GpuArgs) -> Result<()> {
    use std::io::{BufRead, IsTerminal, Write};
    let file = open_static(path)?;
    let tok = Tokenizer::from_header(&file.header)?;
    let cfg = ModelConfig::from_header(&file.header)?;
    let hot = HotList::for_model(path, file, &g);
    let gpu = setup_gpu(path, file, g, exp.mtp, exp.max_drafts(&cfg), hot.as_ref())?;
    let mut m = Model::new(file, exp.options())?;
    m.accel = gpu.as_deref();
    let stop = stop_tokens(&m, &tok)?;
    let close = tok.encode("<|im_end|>\n")?;

    let newline = tok.encode("\n")?;
    let stdin = std::io::stdin();
    let interactive = stdin.is_terminal();
    eprintln!(
        "[chat: one message per line. /reset clears the conversation, /exit quits; drafting: MTP {}, lookup {}]",
        if exp.mtp { "on" } else { "off" },
        if exp.lookup(&m.cfg) > 0 { format!("up to {} tokens", exp.lookup(&m.cfg)) } else { "off".to_string() }
    );
    let mut sess = Session::new(&m, exp.drafts(&m.cfg), exp.batch())?;
    let mut turn = 0;
    let mut lines = stdin.lock().lines();
    loop {
        if interactive {
            eprint!("\n> ");
            std::io::stderr().flush()?;
        }
        let Some(line) = lines.next() else { break };
        let line = line.context("reading a message from stdin")?;
        let msg = line.trim();
        match msg {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                sess = Session::new(&m, exp.drafts(&m.cfg), exp.batch())?;
                turn = 0;
                eprintln!("[conversation cleared]");
                continue;
            }
            _ => {}
        }
        turn += 1;
        if !interactive {
            println!("\n> {msg}");
        }
        let result = (|| -> Result<(usize, f64)> {
            let ids = tok.encode(&chat_turn_text(msg, think, m.cfg.qwen4.is_some(), sess.pos() == 0))?;
            eprintln!("[turn {turn}: {} tokens already in the cache, {} new]", sess.pos(), ids.len());
            feed_prompt(&mut sess, &ids, exp.batch())?;
            let (n, secs, stop_fed) = respond(&mut sess, &tok, max_tokens, &stop)?;
            // Close the assistant's turn so the next message continues the same
            // conversation. An accepted MTP draft may have fed <|im_end|> already.
            sess.feed(if stop_fed { &newline } else { &close }).context("closing the turn")?;
            Ok((n, secs))
        })();
        match result {
            Ok((n, secs)) => {
                let mtp = sess.draft_summary().map(|a| format!("; {a}")).unwrap_or_default();
                eprintln!("[answer: {n} tokens in {:.1} s, {:.2} tokens/s; conversation is {} tokens{mtp}]", secs, n as f64 / secs.max(1e-9), sess.pos());
                save_hot(m.accel, hot.as_ref());
            }
            Err(e) => {
                // A failed turn may leave the state half-updated, so start fresh
                // rather than continue from something inconsistent.
                eprintln!("[turn {turn} failed: {e:#}]");
                eprintln!("[the conversation was cleared so the next message starts fresh]");
                sess = Session::new(&m, exp.drafts(&m.cfg), exp.batch())?;
                turn = 0;
            }
        }
    }
    if let Some(r) = m.accel.and_then(|a| a.report()) {
        eprintln!("[{r}]");
    }
    Ok(())
}

fn prefill_check(path: &std::path::Path, text: &str, exp: ExpArgs, g: GpuArgs) -> Result<()> {
    let file = open_static(path)?;
    let tok = Tokenizer::from_header(&file.header)?;
    let gpu = setup_gpu(path, file, g, false, 0, None)?;
    let mut m = Model::new(file, exp.options())?;
    m.accel = gpu.as_deref();
    let ids = tok.encode(text)?;
    anyhow::ensure!(ids.len() >= 2, "use a longer text: it encodes to {} token(s)", ids.len());

    // Run the two passes one after the other (a GPU KV cache follows one
    // conversation at a time). Each continues 16 tokens past the prompt, so the
    // caches must agree too, not just the last logits.
    let continue_16 = |st: &mut State, mut l: Vec<f32>| -> Result<(Vec<f32>, Vec<u32>)> {
        let first = l.clone();
        let mut gen = Vec::new();
        for _ in 0..16 {
            let next = omni::ops::argmax(&l) as u32;
            gen.push(next);
            l = m.forward(st, next)?;
        }
        Ok((first, gen))
    };
    let mut a = State::new(&m.cfg);
    let t0 = Instant::now();
    let mut l = Vec::new();
    for &id in &ids {
        l = m.forward(&mut a, id)?;
    }
    let seq = t0.elapsed().as_secs_f64();
    eprintln!("[one at a time: {} tokens in {:.2} s, {:.1} tokens/s]", ids.len(), seq, ids.len() as f64 / seq);
    if exp.profile {
        eprintln!("[profile, one at a time] {}", m.profile.summary());
    }
    let (la, ga) = continue_16(&mut a, l)?;
    drop(a);
    m.profile.reset();
    let mut b = State::new(&m.cfg);
    let l = prefill(&m, &mut b, &ids, exp.batch())?;
    if exp.profile {
        eprintln!("[profile, batched] {}", m.profile.summary());
    }
    let (lb, gb) = continue_16(&mut b, l)?;

    let scale = la.iter().fold(0.0f32, |acc, v| acc.max(v.abs())).max(1e-12);
    let diff = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) / scale;
    let top = |l: &[f32]| {
        let mut o: Vec<usize> = (0..l.len()).collect();
        o.sort_unstable_by(|&i, &j| l[j].total_cmp(&l[i]));
        o.truncate(5);
        o
    };
    let (ta, tb) = (top(&la), top(&lb));
    println!("tokens: {}   batch: {}", ids.len(), exp.batch());
    println!("last-token logits differ by {diff:.1e} of the largest; top 5 the same: {}", ta == tb);
    println!("next 16 tokens the same: {}  ({:?})", ga == gb, tok.decode(&gb)?);
    anyhow::ensure!(ta == tb && ga == gb, "batched and one-at-a-time processing disagree");
    println!("Batched prompt processing matches.");
    Ok(())
}

/// Uploads the GPU part of the plan, and pins the rest for streaming when
/// `--offload stream`. Returns None when --gpu is off.
#[cfg(feature = "cuda")]
/// `max_drafts`: most draft tokens a verify pass carries (0 without drafting).
/// `hot`: the hot-expert list to preload (MoE models), with the model's fingerprint.
fn setup_gpu(path: &std::path::Path, file: &'static GgufFile, g: GpuArgs, mtp: bool, max_drafts: usize, hot: Option<&HotList>) -> Result<Option<Box<dyn Accel>>> {
    let cfg = ModelConfig::from_header(&file.header)?;
    if cfg.qwen4.is_some() {
        anyhow::ensure!(g.gpu, "Qwen4 needs --gpu here; `omni reference` runs it on the CPU");
        let mtp = if mtp { Some((open_static(&find_mtp(path)?)?, max_drafts)) } else { None };
        let t0 = Instant::now();
        let context = g.ctx.min(cfg.context_length);
        let m = Qwen4Gpu::new(file, qwen4_options(&g, context, mtp, false))?;
        eprintln!("[Qwen4 on the GPU: {} of {} experts per layer in VRAM, up to {context} tokens; ready in {:.1} s]", m.experts_per_layer, m.cfg.n_expert, t0.elapsed().as_secs_f64());
        let m = omni::cuda::qwen4::Hosted::new(m);
        if let Some(h) = hot.filter(|h| h.path.exists()) {
            let t0 = Instant::now();
            match m.load_hot(&h.path, h.fingerprint) {
                Ok(n) => eprintln!("[expert cache: preloaded {n} experts that were hot last time, in {:.1} s]", t0.elapsed().as_secs_f64()),
                Err(e) => eprintln!("[expert cache: not preloading ({e:#}); starting empty]"),
            }
        }
        return Ok(Some(Box::new(m)));
    }
    if !g.gpu {
        return Ok(None);
    }
    if cfg.is_moe() {
        return setup_gpu_moe(file, &cfg, g, mtp, max_drafts, hot);
    }
    // With --mtp the draft block's matrices go on the GPU too: each draft step
    // then costs a few ms instead of ~15 on the CPU.
    let mtp_bytes = if mtp && cfg.n_nextn > 0 { omni::plan::layer_weight_bytes(&file.header, cfg.n_layers)? } else { 0 };
    // Streaming needs two staging buffers, each the size of the largest layer.
    let staging = if g.offload == Offload::Stream {
        let mut max = 0;
        for i in 0..cfg.n_layers {
            max = max.max(omni::plan::layer_weight_bytes(&file.header, i)?);
        }
        2 * max
    } else {
        0
    };
    let budget = (g.vram_gb * 1e9) as u64;
    anyhow::ensure!(budget > staging + mtp_bytes, "--vram-gb {} leaves no room next to the {:.2} GB of staging buffers and MTP block", g.vram_gb, gb(staging + mtp_bytes));
    let opt = PlanOptions { vram_budget: budget - staging - mtp_bytes, gpu_layers: g.gpu_layers, context: g.ctx, gpu_bandwidth_gbs: 448.0, ram_bandwidth_gbs: 45.0 };
    let plan = make_plan(&file.header, &cfg, &opt)?;
    if plan.over_budget {
        anyhow::bail!("--gpu-layers {:?} doesn't fit in --vram-gb {} (with {:.2} GB of staging buffers); lower one or raise the other", g.gpu_layers, g.vram_gb, gb(staging));
    }

    let t0 = Instant::now();
    let mut gpu = omni::cuda::Gpu::new(0)?;
    gpu.upload(file, "output.weight").context("uploading the output head")?;
    let (mut resident, mut other) = (Vec::new(), Vec::new());
    for l in &plan.layers {
        if l.device == Device::Gpu {
            gpu.upload_prefix(file, &format!("blk.{}.", l.index)).with_context(|| format!("uploading layer {}", l.index))?;
            resident.push(l.index);
        } else {
            if g.offload == Offload::Stream {
                gpu.add_streamed_layer(file, l.index).with_context(|| format!("pinning layer {} for streaming", l.index))?;
            }
            other.push(l.index);
        }
    }
    gpu.start_streaming()?;
    anyhow::ensure!((0.0..=1.0).contains(&g.pcie_frac), "--pcie-frac must be between 0 and 1, got {}", g.pcie_frac);
    if g.offload == Offload::Cpu && g.pcie_frac > 0.0 && !other.is_empty() {
        for &l in &other {
            gpu.add_split_prefix(file, &format!("blk.{l}."), g.pcie_frac).with_context(|| format!("pinning rows of layer {l} for row sharing"))?;
        }
        gpu.start_split(g.pcie_frac)?;
    }
    if mtp_bytes > 0 {
        gpu.upload_prefix(file, &format!("blk.{}.", cfg.n_layers)).context("uploading the MTP block")?;
    }
    let attn_layers: Vec<usize> = resident.iter().copied().filter(|&i| cfg.layer_kind(i) == omni::config::LayerKind::Attention).collect();
    gpu.enable_kv(&attn_layers, g.ctx, cfg.n_head_kv, cfg.head_dim, g.kv8).context("reserving the GPU KV cache")?;
    let span = |v: &[usize]| match (v.first(), v.last()) {
        (Some(a), Some(b)) => format!("{a}-{b}"),
        _ => "none".to_string(),
    };
    let where_rest = match g.offload {
        Offload::Stream => format!("layers {} streamed from pinned RAM ({:.2} GB)", span(&other), gb(gpu.pinned_bytes)),
        Offload::Cpu if gpu.split_pinned > 0 => format!("layers {} on the CPU, sharing up to {:.0}% of their rows with the GPU ({:.2} GB pinned)", span(&other), g.pcie_frac * 100.0, gb(gpu.split_pinned)),
        Offload::Cpu => format!("layers {} on the CPU", span(&other)),
    };
    eprintln!(
        "[GPU: output head + layers {} in VRAM ({:.2} GB + {:.2} GB staging); KV cache for attention layers {:?} on the GPU ({:.2} GB, up to {} tokens); {where_rest}; ready in {:.1} s]",
        span(&resident),
        gb(gpu.bytes),
        gb(gpu.staging_bytes()),
        attn_layers,
        gb(gpu.kv_bytes),
        g.ctx,
        t0.elapsed().as_secs_f64()
    );
    Ok(Some(Box::new(gpu)))
}

#[cfg(not(feature = "cuda"))]
fn setup_gpu(_path: &std::path::Path, file: &'static GgufFile, g: GpuArgs, _mtp: bool, _max_drafts: usize, _hot: Option<&HotList>) -> Result<Option<Box<dyn Accel>>> {
    anyhow::ensure!(g.gpu || ModelConfig::from_header(&file.header)?.qwen4.is_none(), "Qwen4 needs --gpu here; `omni reference` runs it on the CPU");
    if g.gpu {
        anyhow::bail!("this build has no CUDA support; rebuild with `cargo build --release --features cuda`");
    }
    Ok(None)
}

#[cfg(feature = "cuda")]
fn gpu_check(path: &std::path::Path, tensor: &str) -> Result<()> {
    let file = GgufFile::open(path)?;
    let mut gpu = omni::cuda::Gpu::new(0)?;
    for name in [tensor, "output.weight"] {
        gpu.upload(&file, name)?;
        let (t, d) = file.tensor_data(name)?;
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        // Compare with the exact f32 CPU path (dequantize each row, then dot): the
        // default CPU kernels quantize the input to int8, which differs by design.
        let mut cpu = vec![0.0f32; rows];
        let mut row = vec![0.0f32; cols];
        for (r, o) in cpu.iter_mut().enumerate() {
            omni::ops::row_to_f32(t.ty, d, cols, r, &mut row)?;
            *o = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        }
        let g = gpu.matvec(name, &x)?;
        let scale = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
        let max_diff = cpu.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let gbs = gpu.bench(name, 20)?;
        println!("{name:<24} {rows}x{cols}  max diff {max_diff:.2e} ({:.2e} of the largest output)  GPU {gbs:.0} GB/s incl. copies", max_diff / scale);
        for n in [2, 4, 16] {
            println!("  batch of {n:>2}: {:.0} GB/s of weights", gpu.bench_batch(name, n, 20)?);
        }
        anyhow::ensure!(max_diff / scale < 1e-3, "{name}: GPU and CPU disagree by {:.2e} of the largest output", max_diff / scale);
    }
    println!("GPU and CPU agree.");
    let pcie = gpu.bench_pcie(232, 10)?;
    println!("PCIe pinned RAM -> VRAM: {pcie:.1} GB/s (232 MB copies, the size of one layer)");
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn gpu_check(_path: &std::path::Path, _tensor: &str) -> Result<()> {
    anyhow::bail!("this build has no CUDA support; rebuild with `cargo build --release --features cuda`")
}

fn cpu_check(path: &std::path::Path, tensor: &str) -> Result<()> {
    use omni::q8::{matvec_with, supported};
    let file = GgufFile::open(path)?;
    for name in [tensor, "output.weight"] {
        let (t, d) = file.tensor_data(name)?;
        if matches!(t.ty, omni::gguf::GgmlType::Q4K | omni::gguf::GgmlType::Q6K) {
            kquant_check(name, t, d)?;
            continue;
        }
        anyhow::ensure!(t.ty == omni::gguf::GgmlType::Q8_0, "{name} is {:?}, not Q8_0", t.ty);
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut want = vec![0.0f32; rows];
        matvec_with(Kernel::Reference, d, rows, cols, &x, &mut want)?;
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
        let best = omni::ops::argmax(&want);
        println!("{name} ({rows}x{cols}, {:.0} MB)", d.len() as f64 / 1e6);
        for k in [Kernel::Reference, Kernel::Int8, Kernel::Avx2, Kernel::Vnni] {
            if !supported(k) {
                println!("  {:<10} not supported on this CPU", format!("{k:?}"));
                continue;
            }
            let mut got = vec![0.0f32; rows];
            matvec_with(k, d, rows, cols, &x, &mut got)?;
            let err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale;
            let reps = 10;
            let t0 = Instant::now();
            for _ in 0..reps {
                matvec_with(k, d, rows, cols, &x, &mut got)?;
            }
            let gbs = (d.len() * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            let same_top = omni::ops::argmax(&got) == best;
            println!("  {:<10} {gbs:>6.1} GB/s   max error {err:.1e} of the largest output   same top row: {same_top}", format!("{k:?}"));
        }
    }
    Ok(())
}

/// Opens the model for the rest of the run (the GPU expert cache keeps reading
/// expert weights from the mapping, so it must outlive everything).
/// Where the hot-expert list of a model lives (MODEL.hot next to the file),
/// and the fingerprint (file size) that ties it to that file.
struct HotList {
    path: PathBuf,
    fingerprint: u64,
}

impl HotList {
    /// `None` when --no-hot-experts or without --gpu.
    fn for_model(model: &std::path::Path, file: &GgufFile, g: &GpuArgs) -> Option<Self> {
        (!g.no_hot_experts && g.gpu).then(|| Self { path: model.with_extension("hot"), fingerprint: file.fingerprint() })
    }
}

/// Saves the hot-expert list after an answer. Failing to save only costs the
/// next start its preload, so it warns instead of failing the answer.
fn save_hot(accel: Option<&dyn Accel>, hot: Option<&HotList>) {
    let (Some(a), Some(h)) = (accel, hot) else { return };
    if let Err(e) = a.save_hot(&h.path, h.fingerprint) {
        eprintln!("[expert cache: couldn't save the hot-expert list to {}: {e:#}]", h.path.display());
    }
}

fn open_static(path: &std::path::Path) -> Result<&'static GgufFile> {
    Ok(Box::leak(Box::new(GgufFile::open(path)?)))
}

/// Resident and file-backed RAM of this process, from /proc/self/status (Linux).
fn ram_report() -> Option<String> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = |key: &str| -> Option<f64> { s.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<f64>().ok() };
    Some(format!(
        "RAM: {:.2} GB resident ({:.2} GB model file pages, {:.2} GB other); peak {:.2} GB",
        kb("VmRSS:")? / 1e6,
        kb("RssFile:")? / 1e6,
        kb("RssAnon:")? / 1e6,
        kb("VmHWM:")? / 1e6
    ))
}

/// MoE models: dense parts, head and KV cache in VRAM, then as many experts per
/// layer as the remaining budget holds; the rest stay in RAM for the CPU.
#[cfg(feature = "cuda")]
/// GPU placement for MoE models. With `mtp`, the MTP block (layer n_layers)
/// goes up as well: its dense matrices, a KV cache and a layer of the expert
/// cache. With drafting (`max_drafts` > 0), DeltaNet snapshots for that many
/// positions per pass, so rejected drafts are undone without re-running them.
fn setup_gpu_moe(file: &'static GgufFile, cfg: &ModelConfig, g: GpuArgs, mtp: bool, max_drafts: usize, hot: Option<&HotList>) -> Result<Option<Box<dyn Accel>>> {
    let t0 = Instant::now();
    let mut gpu = omni::cuda::Gpu::new(0)?;
    let mtp = mtp && cfg.n_nextn > 0;
    // Layers with weights on the GPU, and with an expert cache.
    let gpu_layers = cfg.n_layers + usize::from(mtp);
    let mut dense = 0usize;
    for t in &file.header.tensors {
        let in_main = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| i < gpu_layers);
        let quant = matches!(t.ty, omni::gguf::GgmlType::Q8_0 | omni::gguf::GgmlType::Q4K | omni::gguf::GgmlType::Q6K);
        // The f32 routers go up too: scoring 256 experts per layer is faster there.
        let router = t.ty == omni::gguf::GgmlType::F32 && t.name.ends_with(".ffn_gate_inp.weight");
        if in_main && (quant || router) && !t.name.contains("_exps") && t.rows() > 1 {
            gpu.upload(file, &t.name).with_context(|| format!("uploading {}", t.name))?;
            file.release(file.tensor_offset(&t.name)?, t.size_bytes()? as usize);
            dense += 1;
        }
    }
    gpu.upload(file, "output.weight").context("uploading the output head")?;
    if let Some(t) = file.header.tensor("output.weight") {
        file.release(file.tensor_offset("output.weight")?, t.size_bytes()? as usize);
    }
    let mut attn: Vec<usize> = (0..cfg.n_layers).filter(|&i| cfg.layer_kind(i) == omni::config::LayerKind::Attention).collect();
    if mtp {
        attn.push(cfg.n_layers);
    }
    gpu.enable_kv(&attn, g.ctx, cfg.n_head_kv, cfg.head_dim, g.kv8).context("reserving the GPU KV cache")?;
    // DeltaNet layers run entirely on the GPU: their f32 constants go up too.
    let dn: Vec<usize> = (0..cfg.n_layers).filter(|&i| cfg.layer_kind(i) == omni::config::LayerKind::DeltaNet).collect();
    for &l in &dn {
        for n in ["ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight"] {
            gpu.upload_raw_f32(file, &format!("blk.{l}.{n}")).with_context(|| format!("uploading layer {l} {n}"))?;
        }
    }
    // Layer norms too: generation keeps the hidden state on the GPU.
    for l in 0..cfg.n_layers {
        for n in ["attn_norm.weight", "post_attention_norm.weight"] {
            gpu.upload_raw_f32(file, &format!("blk.{l}.{n}")).with_context(|| format!("uploading layer {l} {n}"))?;
        }
    }
    // One snapshot per draft token (~2 MB per layer each); a verify pass carries
    // at most 7 drafts on this path.
    let snaps = max_drafts.min(7);
    gpu.enable_deltanet(&dn, cfg.ssm_groups, cfg.ssm_dt_rank, cfg.ssm_state, cfg.ssm_inner / cfg.ssm_dt_rank, cfg.ssm_conv_kernel, cfg.rms_eps, true, snaps, false)
        .context("setting up GPU DeltaNet")?;

    // Experts: whatever the budget and the card's free memory leave, minus room
    // for scratch buffers.
    // A slot fits each part's largest size over all layers (formats can differ).
    let mut slot_bytes = 0u64;
    for part in ["gate", "up", "down"] {
        let mut most = 0;
        for l in 0..gpu_layers {
            let t = file.header.tensor(&format!("blk.{l}.ffn_{part}_exps.weight")).with_context(|| format!("no routed {part} experts in layer {l}"))?;
            most = most.max(t.size_bytes()? / cfg.n_expert as u64);
        }
        slot_bytes += most;
    }
    let (free, total) = gpu.mem_info()?;
    let budget = (g.vram_gb * 1e9) as u64;
    let used = gpu.bytes + gpu.kv_bytes;
    // Room left for scratch buffers and the CUDA context's own allocations.
    // OMNI_VRAM_MARGIN_MB overrides it for experiments.
    let margin = std::env::var("OMNI_VRAM_MARGIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(300) * 1_000_000;
    // VRAM slots that streamed experts are copied into (with --stream-gb).
    const STREAM_RING: usize = 24;
    let (tier_bytes, ring) = if g.stream_gb > 0.0 { ((g.stream_gb * 1e9) as u64, STREAM_RING) } else { (0, 0) };
    let avail = budget.saturating_sub(used).min((free as u64).saturating_sub(margin)).saturating_sub(ring as u64 * slot_bytes);
    let slots = (avail / (slot_bytes * gpu_layers as u64)) as usize;
    gpu.enable_experts(vec![file; gpu_layers], slots, tier_bytes, ring, omni::cuda::CachePolicy::OLDER).context("setting up the expert cache")?;
    // Experts that were hot last time go in now, not one miss at a time.
    if let Some(h) = hot.filter(|h| h.path.exists()) {
        let t_hot = Instant::now();
        match gpu.load_hot(&h.path, h.fingerprint) {
            Ok(n) => eprintln!("[expert cache: preloaded {n} experts that were hot last time, from {}, in {:.1} s]", h.path.display(), t_hot.elapsed().as_secs_f64()),
            Err(e) => eprintln!("[expert cache: not preloading ({e:#}); starting empty]"),
        }
    }
    let slots = slots.min(cfg.n_expert);
    let cpu_experts = (cfg.n_expert - slots) as u64 * slot_bytes * gpu_layers as u64;
    eprintln!(
        "[GPU: {dense} dense matrices + output head + KV for {} attention layers{} ({:.2} GB) and {slots} of {} experts per layer ({:.2} GB); {:.2} GB of experts stay in RAM for the CPU; {:.2} of {:.2} GB VRAM in use; ready in {:.1} s]",
        attn.len(),
        if mtp { " incl. the MTP block" } else { "" },
        gb(used),
        cfg.n_expert,
        gb(slots as u64 * slot_bytes * gpu_layers as u64),
        gb(cpu_experts),
        gb((total - gpu.mem_info()?.0) as u64),
        gb(total as u64),
        t0.elapsed().as_secs_f64()
    );
    Ok(Some(Box::new(gpu)))
}

/// Accuracy and speed of the K-quant CPU kernels on a real tensor (2-D, or the
/// first expert of a stacked one).
fn kquant_check(name: &str, t: &omni::gguf::TensorInfo, d: &[u8]) -> Result<()> {
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let per = d.len() / t.dims.iter().skip(2).product::<u64>().max(1) as usize;
    let w = &d[..per];
    let q6 = t.ty == omni::gguf::GgmlType::Q6K;
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut want = vec![0.0f32; rows];
    let mut row = vec![0.0f32; cols];
    for (r, o) in want.iter_mut().enumerate() {
        omni::ops::row_to_f32(t.ty, w, cols, r, &mut row)?;
        *o = row.iter().zip(&x).map(|(a, b)| a * b).sum();
    }
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let got = omni::kquant::matmul(q6, w, rows, cols, std::slice::from_ref(&x))?.remove(0);
    let err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale;
    let reps = 20;
    let t0 = Instant::now();
    for _ in 0..reps {
        omni::kquant::matmul(q6, w, rows, cols, std::slice::from_ref(&x))?;
    }
    let gbs = (w.len() * reps) as f64 / t0.elapsed().as_secs_f64() / 1e9;
    println!("{name} ({:?}, {rows}x{cols}, {:.1} MB): {:?} kernel {gbs:.1} GB/s, max error {err:.1e} of the largest output", t.ty, w.len() as f64 / 1e6, omni::q8::active());
    anyhow::ensure!(err < 0.02, "{name}: K-quant kernel differs from the f32 reference by {err:.1e}");
    Ok(())
}

fn cache_sim(path: &std::path::Path, slots: usize, n_expert: usize) -> Result<()> {
    use omni::cachesim::{read_trace, simulate, Policy};
    let steps = read_trace(path)?;
    let layers = steps.iter().map(|s| s.layer).max().unwrap_or(0) + 1;
    let tokens = steps.len() as f64 / layers as f64;
    println!("{} steps, {layers} layers, ~{tokens:.0} tokens, {slots} of {n_expert} experts cached per layer", steps.len());
    let mut policies = vec![("rounds 16/4 (current)".to_string(), Policy::Rounds { every: 16, count: 4 })];
    for (e, c) in [(4, 4), (8, 8), (2, 2)] {
        policies.push((format!("rounds {e}/{c}"), Policy::Rounds { every: e, count: c }));
    }
    for k in [1, 2, 8] {
        policies.push((format!("lru k={k}"), Policy::Lru { k }));
    }
    for fill in [1, 4, 16] {
        for decay in [0.95f32, 0.97, 0.98, 0.99, 0.995] {
            for margin in [1.0f32, 2.0, 3.0] {
                for k in [1, 2] {
                    policies.push((format!("lfu d={decay} m={margin} k={k} f={fill}"), Policy::Lfu { decay, margin, k, fill }));
                }
            }
        }
    }
    policies.push(("belady (upper bound)".to_string(), Policy::Belady));
    // A load costs about as much as one CPU-computed miss (measured: ~0.17 ms
    // each), so "cost" = warm misses + loads per token is what to minimize.
    println!("{:<28} {:>8} {:>10} {:>12} {:>12} {:>8}", "policy", "hit %", "warm hit %", "misses/tok", "loads/token", "cost");
    for (name, p) in policies {
        let o = simulate(&steps, n_expert, slots, p).with_context(|| format!("simulating {name}"))?;
        let warm_tokens = tokens / 2.0;
        let warm_misses = (o.warm_lookups - o.warm_hits) as f64 / warm_tokens;
        let loads = o.loads as f64 / tokens;
        println!(
            "{name:<28} {:>8.1} {:>10.1} {:>12.1} {:>12.2} {:>8.1}",
            100.0 * o.hits as f64 / o.lookups.max(1) as f64,
            100.0 * o.warm_hits as f64 / o.warm_lookups.max(1) as f64,
            warm_misses,
            loads,
            warm_misses + loads
        );
    }
    Ok(())
}
