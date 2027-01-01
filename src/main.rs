use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use omni::config::ModelConfig;
use omni::gguf::{GgufFile, Header};
use omni::q8::Kernel;
use omni::model::{Accel, HeadMap, Model, MtpHidden, MtpOrder, Options, QLayout, State};
#[cfg(feature = "cuda")]
use omni::{cuda::{inkling::InklingGpu, qwen4::Qwen4Gpu}, safetensors::Safetensors};
use omni::inkling_reference::InklingReference;
use omni::reference::{Reference, Rows};
use omni::session::{DraftConfig, Session};
use omni::settings;
use omni::tokenizer::Tokenizer;
use serve::Format;
use omni::plan::{gb, make_plan, Device, PlanOptions};
use omni::chat::{Delta, Effort};
use omni::inkling_chat;
use omni::qwen4::{check_tensors, plan_memory, MemoryOptions, Qwen4Config, RAM_RESERVE, VRAM_RESERVE};

mod serve;
#[cfg(target_os = "linux")]
mod protect;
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
    /// Limit the card's power, so that hours of work don't overload it.
    #[cfg(target_os = "linux")]
    Protect(protect::ProtectArgs),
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
        /// RAM bandwidth in GB/s (two channels of DDR4: about 40 to 45).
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
    /// Ask the model one question.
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
        /// Let the model think before answering. Inkling 2 thinks a little without it too.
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
    /// Chat in the terminal. The model remembers the conversation, so each turn only reads the new text. Takes
    /// one message per line; /reset clears the conversation, /exit quits.
    Chat {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Let the model think before answering. Inkling 2 thinks a little without it too.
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
    /// Start a server that speaks the OpenAI API, for coding tools and other apps: POST /v1/chat/completions
    /// (streaming, tool calls) and GET /v1/models. Requests run one at a time. One that continues an earlier
    /// conversation only reads its new messages.
    ///
    /// Give several models as NAME=PATH to let apps pick one by name. One model is in memory at a time: a request
    /// for another one unloads the current model and loads that one. The first one given loads at the start.
    Serve {
        #[arg(required = true, num_args = 1.., value_name = "MODEL")]
        models: Vec<String>,
        /// Address to listen on (0.0.0.0 = reachable from other machines).
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = settings::SERVE_PORT)]
        port: u16,
        /// Model name for /v1/models when one model is given without NAME=. Default: the file name without
        /// .gguf.
        #[arg(long)]
        name: Option<String>,
        /// Longest answer when the request doesn't say (max_tokens). Thinking gets at most half of an answer's limit.
        #[arg(long, default_value_t = settings::LONGEST_ANSWER)]
        max_tokens: usize,
        /// Let the model think before answering, unless the request turns it
        /// off (chat_template_kwargs.enable_thinking).
        #[arg(long)]
        think: bool,
        /// Require this key as "Authorization: Bearer KEY".
        #[arg(long)]
        api_key: Option<String>,
        /// Chats kept at once. The others wait in RAM, so switching between chats doesn't read them again.
        #[arg(long, default_value_t = settings::CHATS)]
        chats: usize,
        /// RAM for chats waiting their turn, in GB. The least recently used
        /// chat is dropped when over it.
        #[arg(long, default_value_t = settings::PARK_GB)]
        park_gb: f64,
        /// Read PNG and JPEG pictures, with this file (mmproj-*.gguf). Each kind of model needs its own, so this can be
        /// given more than once.
        #[arg(long, value_name = "FILE")]
        images: Vec<PathBuf>,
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
    /// Compare expert cache policies on a trace recorded with OMNI_ROUTE_TRACE=path: each one's hit rate and
    /// loads per token.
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
    /// Use the graphics card. Needs a build with `--features cuda`.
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
    /// With --offload cpu: the GPU computes up to this share of each CPU layer's rows, copied from pinned RAM.
    /// The share tunes itself. 0 turns it off, and repeats are then the same to the byte.
    #[arg(long, default_value_t = 0.5)]
    pcie_frac: f64,
    /// Longest conversation, in tokens. Longer ones take more VRAM.
    #[arg(long, default_value_t = 16384)]
    ctx: usize,
    /// Store the conversation's cache in 8 bits instead of 16: half the VRAM per token, with almost the same
    /// results.
    #[arg(long)]
    kv8: bool,
    /// MoE models: don't load the experts that were used most last time, and don't save them after each answer
    /// (they go to MODEL.hot).
    #[arg(long)]
    no_hot_experts: bool,
    /// MoE models: pin this many GB of RAM, so that the GPU can compute some of the experts that aren't in VRAM.
    /// 0 turns it off.
    #[arg(long, default_value_t = 0.0)]
    stream_gb: f64,
}

#[derive(clap::Args, Clone)]
struct CpuArgs {
    /// CPU threads for the layers computed on the CPU.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Use only these logical CPUs, like `taskset` (example: 6,7,14,15).
    #[arg(long, value_delimiter = ',')]
    cpus: Option<Vec<usize>>,
    /// Q8_0 kernel for the CPU layers.
    #[arg(long, value_enum, default_value_t = Kernel::Auto)]
    cpu_kernel: Kernel,
}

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
    /// Keep their weights in pinned RAM and copy them to the GPU for each token. PCIe speed limits this.
    Stream,
}

/// Options for trying out other layouts, and for guessing ahead.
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
    /// Prompt tokens read together. Each kind of model has its own default.
    #[arg(long)]
    batch: Option<usize>,
    /// Print where the time went (GPU and CPU products, DeltaNet, attention).
    #[arg(long)]
    profile: bool,
    /// Guess the next token with the model's MTP block, and check it in the same pass. Same output, faster.
    #[arg(long)]
    mtp: bool,
    /// Pause MTP guesses while fewer than this share are right. Each kind of model has its own default. Qwen4
    /// ignores this and --mtp-min-p, and weighs each guess by its measured cost.
    #[arg(long)]
    mtp_min: Option<f64>,
    /// Most MTP guesses in a row per pass. Each kind of model has its own default.
    #[arg(long)]
    mtp_depth: Option<usize>,
    /// Add another MTP guess only when the block gives it at least this probability.
    #[arg(long, default_value_t = 0.5)]
    mtp_min_p: f32,
    /// When the last tokens appeared earlier in the conversation, guess up to this many tokens that followed them
    /// (0 turns it off). Helps when an answer copies earlier text. On by default for Qwen4 with --mtp, and for Inkling 2.
    #[arg(long)]
    lookup: Option<usize>,
    /// Pause lookup guesses while fewer than this share are right.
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
        self.lookup.unwrap_or(if cfg.inkling.is_some() || cfg.qwen4.is_some() && self.mtp { settings::MOST_COPY } else { 0 })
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
        #[cfg(target_os = "linux")]
        Cmd::Protect(a) => protect::protect(a),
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
            let o = Predict { top: n, max_tokens: 0, batch: exp.batch(), score: false, limit: 0 };
            match format_of(&model)? {
                Format::Qwen4 => return qwen4_gpu(&model, &text, o, exp, gpu),
                Format::Inkling => return inkling_top(&model, &text, o, exp, gpu),
                Format::Older => {}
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
            if format_of(&model)? == Format::Qwen4 {
                let text = if raw { prompt } else { chat_turn_text(&prompt, think, Format::Qwen4, true) };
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
            let text = if chat { chat_turn_text(&text, false, format_of(&model)?, true) } else { text };
            if compare_gpu {
                return compare_qwen4(&model, &text, batch);
            }
            let file = GgufFile::open(&model)?;
            if ModelConfig::from_header(&file.header)?.inkling.is_some() {
                let m = InklingReference::new(&file)?;
                let mut st = m.state();
                let run = |ids: &[u32], all: bool| {
                    let h = m.forward(&mut st, ids, |_, _| {})?;
                    m.logits(&if all { h } else { h.last() })
                };
                return predict(&file, &m.cfg, run, &text, Predict { top: n, max_tokens, batch, score, limit: usize::MAX });
            }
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
    if let Some(c) = &cfg.inkling {
        let t = omni::inkling::check_tensors(h, &cfg, c)?;
        println!("tensor check: all {} tensors Inkling 2 needs are there with the right shapes", t.placed.len());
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

struct Answer {
    tokens: usize,
    secs: f64,
    /// Whether a stop token is already in the state.
    stop_fed: bool,
    text: String,
}

/// Prints an answer while it is written. Inkling's messages are printed the way Qwen4 writes them: the thinking,
/// `</think>` and the text.
struct Printer {
    inkling: Option<inkling_chat::Parser>,
    thought: bool,
}

impl Printer {
    fn new(format: Format, raw: bool) -> Self {
        Self { inkling: (format == Format::Inkling && !raw).then(Default::default), thought: false }
    }

    fn shown(&mut self, text: &str) -> String {
        let Some(p) = &mut self.inkling else { return text.to_string() };
        let deltas = p.push(text);
        self.join(deltas)
    }

    /// What was held back at the end of the answer.
    fn rest(&mut self) -> String {
        let deltas = self.inkling.as_mut().map(|p| p.finish().0).unwrap_or_default();
        self.join(deltas)
    }

    fn join(&mut self, deltas: Vec<Delta>) -> String {
        let mut out = String::new();
        for d in deltas {
            match d {
                Delta::Reasoning(s) => {
                    self.thought = true;
                    out.push_str(&s);
                }
                Delta::Content(s) => {
                    if std::mem::take(&mut self.thought) {
                        out.push_str("\n</think>\n\n");
                    }
                    out.push_str(&s);
                }
            }
        }
        out
    }
}

/// Writes the most likely tokens until a stop token or `max_tokens`, printing as it goes.
fn respond(sess: &mut Session, tok: &Tokenizer, max_tokens: usize, stop: &[u32], mut printer: Printer) -> Result<Answer> {
    use std::io::Write;
    let t0 = Instant::now();
    let mut pending = Vec::new();
    let mut out = std::io::stdout().lock();
    let mut n = 0;
    let mut stop_fed = false;
    let mut text = String::new();
    while n < max_tokens {
        let step = sess.next(stop, max_tokens - n).with_context(|| format!("generating token {}", n + 1))?;
        for &id in &step.tokens {
            // Print only complete UTF-8; a character can span several tokens.
            pending.extend(tok.token_bytes(id)?);
            match std::str::from_utf8(&pending) {
                Ok(s) => {
                    write!(out, "{}", printer.shown(s))?;
                    text.push_str(s);
                    pending.clear();
                }
                Err(e) if e.error_len().is_some() => {
                    let s = String::from_utf8_lossy(&pending);
                    write!(out, "{}", printer.shown(&s))?;
                    text.push_str(&s);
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
    writeln!(out, "{}", printer.rest())?;
    Ok(Answer { tokens: n, secs: t0.elapsed().as_secs_f64(), stop_fed, text })
}

fn feed_prompt(sess: &mut Session, ids: &[u32], batch: usize) -> Result<()> {
    let t0 = Instant::now();
    sess.feed(ids)?;
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("[prompt: {} tokens in {:.2} s, {:.1} tokens/s, batch {batch}]", ids.len(), secs, ids.len() as f64 / secs.max(1e-9));
    Ok(())
}

/// One user message as prompt text. `first`: it starts the conversation.
fn chat_turn_text(msg: &str, think: bool, format: Format, first: bool) -> String {
    let effort = if think { Effort::High } else { Effort::Off };
    if format == Format::Inkling {
        return inkling_chat::user_turn(msg, first.then_some(effort));
    }
    if format == Format::Qwen4 {
        let setup = if first { omni::chat::qwen4_setup(effort, None) } else { String::new() };
        return format!("{setup}<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>{}", if think { "" } else { "</think>" });
    }
    let mut t = format!("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n");
    if !think {
        t.push_str("<think>\n\n</think>\n\n");
    }
    t
}

fn stop_tokens(m: &Model, tok: &Tokenizer) -> Result<Vec<u32>> {
    if m.cfg.inkling.is_some() {
        return Ok(vec![tok.token_id(inkling_chat::STOP).context("the vocabulary has no token that ends an answer")?]);
    }
    let im_end = tok.token_id("<|im_end|>").context("the vocabulary has no <|im_end|> token, so the chat template can't be used; try --raw")?;
    Ok([m.cfg.eos_token, Some(im_end)].into_iter().flatten().collect())
}

struct Predict {
    /// Most likely next tokens to print.
    top: usize,
    max_tokens: usize,
    batch: usize,
    score: bool,
    /// Longest text, prompt and answer together.
    limit: usize,
}

/// Reads a text with a Qwen4 or Inkling 2 model, then continues it with the most likely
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

/// `top` for Inkling 2, on the GPU.
#[cfg(feature = "cuda")]
fn inkling_top(path: &std::path::Path, text: &str, mut o: Predict, exp: ExpArgs, g: GpuArgs) -> Result<()> {
    anyhow::ensure!(g.gpu, "this model needs --gpu here; `omni reference` runs it on the CPU");
    let file = open_static(path)?;
    let mut m = open_inkling(file, &g, None)?;
    o.limit = g.ctx.min(m.cfg.context_length);
    o.batch = exp.batch.unwrap_or(omni::cuda::inkling::GROUP);
    let cfg = m.cfg.clone();
    predict(file, &cfg, |ids, all| m.forward(ids, all), text, o)?;
    eprintln!("[{}]", m.report());
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn inkling_top(_: &std::path::Path, _: &str, _: Predict, _: ExpArgs, _: GpuArgs) -> Result<()> {
    anyhow::bail!("this build has no CUDA support; rebuild with `cargo build --release --features cuda`")
}

#[cfg(feature = "cuda")]
fn open_inkling(file: &'static GgufFile, g: &GpuArgs, mtp: Option<&'static Safetensors>) -> Result<InklingGpu> {
    let context = g.ctx.min(ModelConfig::from_header(&file.header)?.context_length);
    InklingGpu::new(file, omni::cuda::inkling::Options { vram: (g.vram_gb * 1e9) as u64, context, kv8: g.kv8, pin: (g.stream_gb.max(0.0) * 1e9) as u64, profile: false, mtp: mtp.map(|f| (f, omni::cuda::inkling::READS)) })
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

/// Inkling's file for guessing ahead, as its maker names it, in the model's folder.
#[cfg(feature = "cuda")]
fn open_inkling_mtp(model: &std::path::Path) -> Result<&'static Safetensors> {
    let path = model.with_file_name(settings::INKLING_MTP);
    anyhow::ensure!(path.exists(), "--mtp needs the file {}. `omni setup --model inkling` downloads it", path.display());
    Ok(Box::leak(Box::new(Safetensors::open(&path)?)))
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
    // The CPU's expert kernel rounds its inputs. Repeating a few tokens brings all their experts into VRAM, which
    // leaves only the GPU's own error.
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

fn format_of(path: &std::path::Path) -> Result<Format> {
    Ok(Format::of(&ModelConfig::from_header(&Header::read_path(path)?)?))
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

    let text = if raw { prompt.to_string() } else { chat_turn_text(prompt, think, Format::of(&cfg), true) };
    let stop = if raw { m.cfg.eos_token.into_iter().collect() } else { stop_tokens(&m, &tok)? };
    let ids = tok.encode(&text)?;
    let mut sess = Session::new(&m, exp.drafts(&m.cfg), exp.batch())?;
    feed_prompt(&mut sess, &ids, exp.batch())?;
    if exp.profile {
        eprintln!("[profile, prompt] {}", m.profile.summary());
        m.profile.reset();
    }
    let Answer { tokens: n, secs, .. } = respond(&mut sess, &tok, max_tokens, &stop, Printer::new(Format::of(&cfg), raw))?;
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
    let format = Format::of(&cfg);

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
            let ids = tok.encode(&chat_turn_text(msg, think, format, sess.pos() == 0))?;
            eprintln!("[turn {turn}: {} tokens already in the cache, {} new]", sess.pos(), ids.len());
            feed_prompt(&mut sess, &ids, exp.batch())?;
            sess.set_temperature(format.temperature(None));
            let a = respond(&mut sess, &tok, max_tokens, &stop, Printer::new(format, false))?;
            // Close the turn so that the next message continues the conversation. An accepted guess may
            // have added the token that ends an answer already.
            let rest = tok.encode(format.close(&a.text))?.split_off(usize::from(a.stop_fed));
            if !rest.is_empty() {
                sess.feed(&rest).context("closing the turn")?;
            }
            Ok((a.tokens, a.secs))
        })();
        match result {
            Ok((n, secs)) => {
                let mtp = sess.draft_summary().map(|a| format!("; {a}")).unwrap_or_default();
                eprintln!("[answer: {n} tokens in {:.1} s, {:.2} tokens/s; conversation is {} tokens{mtp}]", secs, n as f64 / secs.max(1e-9), sess.pos());
                save_hot(m.accel, hot.as_ref());
            }
            Err(e) => {
                // A failed turn may leave the state half updated, so start fresh.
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

    // One pass after the other, because the GPU's cache follows one conversation at a time. Each continues 16
    // tokens past the prompt, so that the caches must agree too.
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
/// `max_drafts`: most guesses a pass checks. `hot`: the list of experts to load, with the model's fingerprint.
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
    if cfg.inkling.is_some() {
        anyhow::ensure!(g.gpu, "this model needs --gpu here; `omni reference` runs it on the CPU");
        let mtp = if mtp { Some(open_inkling_mtp(path)?) } else { None };
        let t0 = Instant::now();
        let context = g.ctx.min(cfg.context_length);
        let m = omni::cuda::inkling::Hosted::new(open_inkling(file, &g, mtp)?);
        if let Some(h) = hot.filter(|h| h.path.exists()) {
            match m.load_hot(&h.path, h.fingerprint) {
                Ok(n) => eprintln!("[expert cache: preloaded {n} experts that were hot last time]"),
                Err(e) => eprintln!("[expert cache: not preloading ({e:#}); starting empty]"),
            }
        }
        eprintln!("[Inkling 2 on the GPU, up to {context} tokens; ready in {:.1} s; {}]", t0.elapsed().as_secs_f64(), m.report().unwrap_or_default());
        return Ok(Some(Box::new(m)));
    }
    if !g.gpu {
        return Ok(None);
    }
    if cfg.is_moe() {
        return setup_gpu_moe(file, &cfg, g, mtp, max_drafts, hot);
    }
    // With --mtp the block's matrices go on the GPU too, which makes a guess faster.
    let mtp_bytes = if mtp && cfg.n_nextn > 0 { omni::plan::layer_weight_bytes(&file.header, cfg.n_layers)? } else { 0 };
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
    anyhow::ensure!(g.gpu || !ModelConfig::from_header(&file.header)?.on_device(), "this model needs --gpu here; `omni reference` runs it on the CPU");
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
        // Compare with the exact f32 CPU path. The default CPU kernels round the input to int8.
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

/// The list of a model's most used experts (MODEL.hot next to the file), and the fingerprint that ties it to that
/// file.
struct HotList {
    path: PathBuf,
    fingerprint: u64,
}

impl HotList {
    fn for_model(model: &std::path::Path, file: &GgufFile, g: &GpuArgs) -> Option<Self> {
        (!g.no_hot_experts && g.gpu).then(|| Self { path: model.with_extension("hot"), fingerprint: file.fingerprint() })
    }
}

/// Saves the list of experts after an answer. Failing only makes the next start slower, so it warns.
fn save_hot(accel: Option<&dyn Accel>, hot: Option<&HotList>) {
    let (Some(a), Some(h)) = (accel, hot) else { return };
    if let Err(e) = a.save_hot(&h.path, h.fingerprint) {
        eprintln!("[expert cache: couldn't save the hot-expert list to {}: {e:#}]", h.path.display());
    }
}

fn open_static(path: &std::path::Path) -> Result<&'static GgufFile> {
    Ok(Box::leak(Box::new(GgufFile::open(path)?)))
}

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

/// MoE models: dense parts, head and KV cache in VRAM, then as many experts per layer as fit. The rest stay in RAM
/// for the CPU.
#[cfg(feature = "cuda")]
/// GPU placement for MoE models. With `mtp`, the MTP block goes up as well. With `max_drafts` > 0, there is room for
/// a DeltaNet snapshot per guess, so that wrong ones are undone without a new pass.
fn setup_gpu_moe(file: &'static GgufFile, cfg: &ModelConfig, g: GpuArgs, mtp: bool, max_drafts: usize, hot: Option<&HotList>) -> Result<Option<Box<dyn Accel>>> {
    let t0 = Instant::now();
    let mut gpu = omni::cuda::Gpu::new(0)?;
    let mtp = mtp && cfg.n_nextn > 0;
    let gpu_layers = cfg.n_layers + usize::from(mtp);
    let mut dense = 0usize;
    for t in &file.header.tensors {
        let in_main = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| i < gpu_layers);
        let quant = matches!(t.ty, omni::gguf::GgmlType::Q8_0 | omni::gguf::GgmlType::Q4K | omni::gguf::GgmlType::Q6K);
        // The f32 routers too: scoring 256 experts per layer is faster there.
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
    // One snapshot per guess, about 2 MB per layer.
    let snaps = max_drafts.min(7);
    gpu.enable_deltanet(&dn, cfg.ssm_groups, cfg.ssm_dt_rank, cfg.ssm_state, cfg.ssm_inner / cfg.ssm_dt_rank, cfg.ssm_conv_kernel, cfg.rms_eps, true, snaps, false)
        .context("setting up GPU DeltaNet")?;

    // Experts get what the budget and the card's free memory leave. A slot fits each part's largest size over all
    // layers.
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
    // Room for scratch buffers and CUDA itself. OMNI_VRAM_MARGIN_MB overrides it.
    let margin = std::env::var("OMNI_VRAM_MARGIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(300) * 1_000_000;
    const STREAM_RING: usize = 24;
    let (tier_bytes, ring) = if g.stream_gb > 0.0 { ((g.stream_gb * 1e9) as u64, STREAM_RING) } else { (0, 0) };
    let avail = budget.saturating_sub(used).min((free as u64).saturating_sub(margin)).saturating_sub(ring as u64 * slot_bytes);
    let slots = (avail / (slot_bytes * gpu_layers as u64)) as usize;
    gpu.enable_experts(vec![file; gpu_layers], slots, tier_bytes, ring, omni::cuda::CachePolicy::OLDER).context("setting up the expert cache")?;
    // Experts that were used most last time go in now, not one miss at a time.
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
    // A load costs about as much as a miss that the CPU computes, so cost = misses + loads per token.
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
