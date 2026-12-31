//! Inkling 2 on the card. The CPU computes the experts that aren't in VRAM.
//!
//! `inkling_reference` holds the same maths in plain Rust, and the tests compare the two.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig, PinnedHostSlice, PushKernelArg, ValidAsZeroBits};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use super::blocks::{Block, Span, BLOCK};
use super::gemm16::{self, Tile16, TILE};
use super::{cuda_err, keep_freed_memory};
use crate::config::ModelConfig;
use crate::gguf::{GgmlType, GgufFile};
use crate::image::Patches;
use crate::inkling::{check_tensors, InklingConfig, Visit, MESSAGES};
use crate::model::{Accel, Parked};
use crate::ops::row_to_f32;
use crate::persist::{R, W};
use crate::reference::Rows;

#[path = "inkling_experts.rs"]
mod experts;
#[path = "inkling_eyes.rs"]
mod eyes;
#[path = "inkling_kernels.rs"]
mod kernels;

use experts::Experts;
use eyes::Eyes;

/// The epsilon of the norms without weights, inside the mixes.
const MIX_EPS: f32 = 1e-6;
/// Tokens that attention takes at once. The caches of the local layers have room for this many more than their window.
const CHUNK: usize = 256;
/// Tokens run through the model at once. Longer texts are read group by group.
pub const GROUP: usize = 2048;
/// Most hidden states that a mix reads (MOST_STATES in the kernels).
const MOST_STATES: usize = 8;
/// Positions that a block of the attention kernel takes at least, before the range is split over more blocks.
const LEAST_SPLIT: usize = 128;
/// Tokens that a block of the tensor cores' attention takes (AT in the kernels), and those from which it is used.
const TOGETHER: usize = 16;
const TOGETHER_FROM: usize = 8;
/// Blocks that keep the whole card busy, and the positions that each of them takes at least.
const BUSY: usize = 512;
const LEAST_TOGETHER: usize = 2048;
/// Tokens from which products run on the tensor cores. Below, reading the weights takes most of the time.
const MANY: usize = 16;
/// Blocks that a cache may hold without using them, before they go back to the experts.
const MOST_IDLE: usize = 8;
/// VRAM left for the buffers of a pass.
const SCRATCH: u64 = 600_000_000;

#[derive(Clone, Copy)]
pub struct Options {
    /// VRAM to use, in bytes.
    pub vram: u64,
    /// Longest text, in tokens.
    pub context: usize,
    /// RAM to pin, in bytes, for missed experts that the card copies by itself.
    pub pin: u64,
    /// Measure the time of each part. Slower: it waits for the GPU after each.
    pub profile: bool,
}

/// A kernel's argument.
#[derive(Clone, Copy)]
enum Arg {
    At(u64),
    I(i32),
    F(f32),
}
use Arg::{At, F, I};

/// The card, and the kernels for one model's sizes.
struct Card {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Copies experts while the kernels run.
    copies: Arc<CudaStream>,
    kernels: HashMap<&'static str, CudaFunction>,
    /// The time of each part so far, when it is measured.
    times: Option<Mutex<Times>>,
}

/// The end of the last part, and the parts with their times.
type Times = (Instant, Vec<(&'static str, Duration)>);

const NAMES: [&str; 33] = [
    "dense_f32", "dense_q8", "norm_rows", "mix", "message_low", "message_out", "soft_cap", "conv", "kv_put", "heads", "attend", "attend_many", "attn_join", "up_f32", "up_nvfp4", "up_q5k", "up_q8", "down_f32", "down_nvfp4", "down_q5k", "down_q8", "gather", "add_to", "expert_act", "half_rows", "gemm16_f32", "gemm16_q8", "gemm16_nvfp4", "gemm16_q5k", "eye_norm", "eye_act", "eye_heads", "eye_soft",
];

fn source(cfg: &ModelConfig, c: &InklingConfig) -> String {
    let sizes = [("H", cfg.hidden), ("HD", cfg.head_dim), ("NH", cfg.n_head), ("NKV", cfg.n_head_kv), ("REL", c.rel_dim), ("TAPS", c.conv), ("FF", cfg.expert_ffn), ("RANK", c.gate_rank)];
    let defines: String = sizes.iter().map(|(n, v)| format!("#define {n} {v}\n")).collect();
    defines + kernels::KERNELS + gemm16::KERNELS + kernels::DECODERS + kernels::ATTEND + "\n#define EYE_EPS 1e-5f\n#define block_sum256 block_sum\n" + super::qwen4::EYE_KERNELS
}

impl Card {
    fn new(source: String, profile: bool) -> Result<Self> {
        let ctx = CudaContext::new(0).map_err(cuda_err("opening the card (does `nvidia-smi` see it?)"))?;
        keep_freed_memory(&ctx).map_err(cuda_err("setting up the GPU's memory pool"))?;
        let ptx = compile_ptx_with_opts(source, CompileOptions { use_fast_math: Some(false), arch: Some("compute_80"), ..Default::default() }).map_err(cuda_err("compiling the CUDA kernels with NVRTC"))?;
        let module = ctx.load_module(ptx).map_err(cuda_err("loading the compiled kernels"))?;
        let find = |n: &'static str| Ok((n, module.load_function(n).map_err(cuda_err(format!("finding kernel {n}")))?));
        let kernels = NAMES.into_iter().map(find).collect::<Result<_>>()?;
        Ok(Self { stream: ctx.default_stream(), copies: ctx.new_stream().map_err(cuda_err("creating the copy stream"))?, ctx, kernels, times: profile.then(|| Mutex::new((Instant::now(), vec![]))) })
    }

    /// Starts a kernel on blocks of 256 threads.
    ///
    /// # Safety
    /// The arguments must be the kernel's, in order, with addresses that are valid for everything it reads and writes.
    /// All buffers belong to `stream`, so one that is dropped is only freed after the kernel.
    unsafe fn run(&self, name: &str, grid: (usize, usize, usize), args: &[Arg]) -> Result<()> {
        let kernel = self.kernels.get(name).with_context(|| format!("there is no kernel {name}"))?;
        let mut l = self.stream.launch_builder(kernel);
        for a in args {
            match a {
                At(v) => l.arg(v),
                I(v) => l.arg(v),
                F(v) => l.arg(v),
            };
        }
        let cfg = LaunchConfig { grid_dim: (grid.0 as u32, grid.1 as u32, grid.2 as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        l.launch(cfg).map_err(cuda_err(format!("launching {name}")))?;
        Ok(())
    }

    /// Adds the time since the last call to `part`, when measuring.
    fn lap(&self, part: &'static str) -> Result<()> {
        let Some(times) = &self.times else { return Ok(()) };
        self.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
        let mut t = times.lock().map_err(|_| anyhow!("the times' lock is poisoned"))?;
        let took = t.0.elapsed();
        match t.1.iter_mut().find(|p| p.0 == part) {
            Some(p) => p.1 += took,
            None => t.1.push((part, took)),
        }
        t.0 = Instant::now();
        Ok(())
    }

    /// `n` rows of `cols` inputs as `gemm16` reads them.
    fn halves(&self, x: u64, n: usize, cols: usize) -> Result<Halves> {
        // SAFETY: half_rows writes every value before anything reads it.
        let half = unsafe { self.stream.alloc::<u16>(n * cols) }.map_err(cuda_err("reserving VRAM for 16-bit inputs"))?;
        let h = Halves { x: half, scale: self.room(n)?, cols };
        // SAFETY: x and h.x hold n rows of `cols` values, h.scale one for each.
        unsafe { self.run("half_rows", (n, 1, 1), &[At(x), At(self.at(&h.x)), At(self.at(&h.scale)), I(cols as i32)]) }?;
        Ok(h)
    }

    /// Products on the tensor cores, with the kernel for the weights' format.
    ///
    /// # Safety
    /// Each product's weights must be whole matrices of `rows` rows with as many columns as `h`, its tokens (if any)
    /// name rows of `h`, and its output has room for its rows, `rows` apart.
    unsafe fn gemm(&self, kernel: &str, h: &Halves, products: &[Product]) -> Result<()> {
        let (x, scale) = (self.at(&h.x), self.at(&h.scale));
        let mut tiles = vec![];
        for p in products {
            for (from, row) in (0..p.n).step_by(TILE).flat_map(|f| (0..p.rows).step_by(TILE).map(move |r| (f, r))) {
                let skip = |bytes: usize| if p.tokens == 0 { (from * bytes) as u64 } else { 0 };
                tiles.push(Tile16 {
                    w: p.w + (row * p.row_bytes) as u64,
                    x: x + skip(h.cols * 2),
                    scale: scale + skip(4),
                    tok: if p.tokens == 0 { 0 } else { p.tokens + from as u64 * 4 },
                    y: p.y + ((from * p.rows + row) * 4) as u64,
                    rows: TILE.min(p.rows - row) as i32,
                    n: TILE.min(p.n - from) as i32,
                    cols: h.cols as i32,
                    stride: p.rows as i32,
                    to: h.cols as i32,
                    ..Default::default()
                });
            }
        }
        let table = self.send(&tiles)?;
        self.run(kernel, (tiles.len(), 1, 1), &[At(self.at(&table))])
    }

    fn at<T>(&self, b: &CudaSlice<T>) -> u64 {
        b.device_ptr(&self.stream).0
    }

    /// Room for `n` values, not cleared: only for outputs that a kernel fills.
    fn room(&self, n: usize) -> Result<CudaSlice<f32>> {
        // SAFETY: as above.
        unsafe { self.stream.alloc::<f32>(n) }.map_err(cuda_err(format!("reserving VRAM for {n} values")))
    }

    fn zeros<T: DeviceRepr + ValidAsZeroBits>(&self, n: usize, what: &str) -> Result<CudaSlice<T>> {
        self.stream.alloc_zeros(n).map_err(cuda_err(format!("reserving {:.2} GB of VRAM for {what}", (n * size_of::<T>()) as f64 / 1e9)))
    }

    fn send<T: DeviceRepr>(&self, x: &[T]) -> Result<CudaSlice<T>> {
        self.stream.clone_htod(x).map_err(cuda_err("copying values to the GPU"))
    }

    fn fetch<T: DeviceRepr>(&self, x: &CudaSlice<T>) -> Result<Vec<T>> {
        self.stream.clone_dtoh(x).map_err(cuda_err("copying values from the GPU"))
    }
}

/// Rows of inputs as 16-bit values, and what each row was divided by.
struct Halves {
    x: CudaSlice<u16>,
    scale: CudaSlice<f32>,
    cols: usize,
}

/// A matrix times `n` rows of inputs: the first ones, or those that a list at `tokens` names. Addresses are in VRAM.
struct Product {
    w: u64,
    rows: usize,
    row_bytes: usize,
    tokens: u64,
    n: usize,
    y: u64,
}

/// A matrix or a vector in VRAM.
struct Tensor {
    data: CudaSlice<u8>,
    rows: usize,
    cols: usize,
    /// In Q8_0 rather than f32.
    rounded: bool,
}

/// What one visit remembers: keys and values as 16-bit numbers, and the last inputs of its four convolutions.
struct Memory {
    kv: Rows16,
    /// Positions that fit. Later ones take the place of the oldest.
    room: usize,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    attn_conv: CudaSlice<f32>,
    ffn_conv: CudaSlice<f32>,
}

enum Rows16 {
    /// A local layer only looks back over its window.
    Ring([CudaSlice<u16>; 2]),
    /// The others keep everything, and take VRAM from the experts as the text grows.
    Grows([Span; 2]),
}

/// A text's state in RAM. A save point has no keys and values of the global layers, which only grow.
struct Copied {
    pos: usize,
    visits: Vec<CopiedVisit>,
}

struct CopiedVisit {
    /// The keys and the values of the positions from `from`.
    from: usize,
    kv: [Vec<u16>; 2],
    convs: [Vec<f32>; 4],
}

impl Copied {
    fn bytes(&self) -> usize {
        self.visits.iter().map(|v| v.kv.iter().map(|x| x.len() * 2).sum::<usize>() + v.convs.iter().map(|x| x.len() * 4).sum::<usize>()).sum()
    }
}

/// What it takes to go back into the last pass: its inputs to the convolutions, and the ones before them. The keys and
/// values need nothing, because later tokens overwrite them.
struct Undo {
    /// Where the pass started.
    pos: usize,
    /// For each visit the keys, the values, and the outputs of attention and experts, each after its earlier inputs.
    inputs: Vec<[CudaSlice<f32>; 2]>,
}

/// A hidden state of a group of tokens.
type Hidden = Arc<CudaSlice<f32>>;

pub struct InklingGpu {
    card: Card,
    file: &'static GgufFile,
    pub cfg: ModelConfig,
    pub c: InklingConfig,
    visits: Vec<Visit>,
    tensors: HashMap<String, Tensor>,
    memory: Vec<Memory>,
    experts: Experts,
    pos: usize,
    context: usize,
    /// Reads pictures, once given its file.
    eyes: Option<Eyes>,
    /// During a pass: the position of each of its pictures, and what the model reads there.
    seen: Vec<(usize, Rows)>,
    undo: Option<Undo>,
}

impl InklingGpu {
    pub fn new(file: &'static GgufFile, o: Options) -> Result<Self> {
        let cfg = ModelConfig::from_header(&file.header)?;
        let c = cfg.inkling.clone().with_context(|| format!("not an Inkling 2 model: {:?}", cfg.arch))?;
        check_tensors(&file.header, &cfg, &c)?;
        ensure!(o.context >= 1 && o.context <= cfg.context_length, "the model reads up to {} tokens, not {}", cfg.context_length, o.context);
        ensure!(c.rel_dim <= 32 && c.gate_rank <= 1024 && (cfg.head_dim <= 32 || cfg.head_dim.is_multiple_of(32)) && cfg.head_dim <= 256, "the GPU kernels don't take heads of {} values with {} curves", cfg.head_dim, c.rel_dim);
        ensure!(cfg.n_layers.div_ceil(c.block_layers) < MOST_STATES, "the GPU mixes up to {MOST_STATES} states, too few for {} layers in blocks of {}", cfg.n_layers, c.block_layers);

        let card = Card::new(source(&cfg, &c), o.profile)?;
        let mut tensors = HashMap::new();
        for t in file.header.tensors.iter().filter(|t| !t.name.contains("_exps.") && !t.name.ends_with("exp_probs_b.bias") && t.name != "token_embd.weight") {
            let (_, d) = file.tensor_data(&t.name)?;
            let (rows, cols) = (t.rows() as usize, t.cols() as usize);
            let rounded = t.ty == GgmlType::Q8_0 && rows > 1;
            let data = if rounded {
                card.send(d)
            } else {
                let mut v = vec![0.0f32; rows * cols];
                v.chunks_exact_mut(cols).enumerate().try_for_each(|(r, o)| row_to_f32(t.ty, d, cols, r, o)).with_context(|| format!("reading {}", t.name))?;
                if t.name.ends_with("_ctrl_forget.weight") || t.name.ends_with("_ctrl_gain.weight") {
                    v = (0..cols).flat_map(|i| (0..rows).map(move |r| (r, i))).map(|(r, i)| v[r * cols + i]).collect();
                }
                card.send(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            };
            tensors.insert(t.name.clone(), Tensor { data: data.with_context(|| format!("copying {} to the GPU", t.name))?, rows, cols, rounded });
            file.release(file.tensor_offset(&t.name)?, d.len());
        }

        let visits = c.visits();
        let (kd, keep) = (cfg.n_head_kv * cfg.head_dim, c.conv - 1);
        let memory = visits
            .iter()
            .map(|v| {
                let room = if c.local[v.layer] { (c.window + CHUNK).min(o.context) } else { o.context };
                Ok(Memory {
                    kv: if c.local[v.layer] {
                        Rows16::Ring([card.zeros(room * kd, "keys")?, card.zeros(room * kd, "values")?])
                    } else {
                        let start = || {
                            let mut s = Span::new(&card.ctx, room * kd * 2)?;
                            s.push(Block::new(&card.ctx)?)?;
                            anyhow::Ok(s)
                        };
                        Rows16::Grows([start()?, start()?])
                    },
                    room,
                    k_conv: card.zeros(keep * kd, "convolutions")?,
                    v_conv: card.zeros(keep * kd, "convolutions")?,
                    attn_conv: card.zeros(keep * cfg.hidden, "convolutions")?,
                    ffn_conv: card.zeros(keep * cfg.hidden, "convolutions")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        card.stream.synchronize().map_err(cuda_err("waiting for the weights"))?;
        let (free, total) = card.ctx.mem_get_info().map_err(cuda_err("asking the GPU for its free memory"))?;
        let used = (total - free) as u64;
        let room = o.vram.min(total as u64).saturating_sub(used + SCRATCH);
        let experts = Experts::new(&card, file, &cfg, &c, room, o.pin).with_context(|| format!("{:.2} GB of VRAM are left for experts; lower --ctx or raise --vram-gb", room as f64 / 1e9))?;
        let m = Self { card, file, cfg, c, visits, tensors, memory, experts, pos: 0, context: o.context, eyes: None, seen: vec![], undo: None };
        let grown = (m.blocks_for(o.context) - 1) * m.memory.iter().filter(|m| matches!(m.kv, Rows16::Grows(_))).count() * 2;
        ensure!(m.experts.can_give() >= grown, "a text of {} tokens leaves too little VRAM for experts; lower --ctx or raise --vram-gb", o.context);
        Ok(m)
    }

    /// Values of the keys, or the values, of one position.
    fn row16(&self) -> usize {
        self.cfg.n_head_kv * self.cfg.head_dim
    }

    /// Blocks for the keys, or the values, of a global layer.
    fn blocks_for(&self, len: usize) -> usize {
        (len * self.row16() * 2).div_ceil(BLOCK).max(1)
    }

    /// Makes the caches of the global layers fit `len` positions. All of them are the same size.
    fn fit(&mut self, len: usize) -> Result<()> {
        let want = self.blocks_for(len);
        let mut spans: Vec<&mut Span> = self.memory.iter_mut().filter_map(|m| if let Rows16::Grows(s) = &mut m.kv { Some(s) } else { None }).flatten().collect();
        // An error can leave some of them larger.
        let missing = spans.iter().map(|s| want.saturating_sub(s.blocks())).sum::<usize>();
        if missing > 0 {
            let mut blocks = self.experts.take(&self.card, missing)?;
            for s in &mut spans {
                while s.blocks() < want {
                    s.push(blocks.pop().context("too few blocks")?)?;
                }
            }
        }
        if spans.iter().any(|s| s.blocks() > want + MOST_IDLE) {
            self.card.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
            let mut blocks = vec![];
            for s in &mut spans {
                while s.blocks() > want {
                    // SAFETY: the card is idle, and later positions belong to no text.
                    blocks.push(unsafe { s.pop() }?);
                }
            }
            self.experts.give(blocks)?;
        }
        Ok(())
    }

    /// Where a visit's keys and values are.
    fn kv_at(&self, visit: usize) -> [u64; 2] {
        match &self.memory[visit].kv {
            Rows16::Ring(b) => [self.card.at(&b[0]), self.card.at(&b[1])],
            Rows16::Grows(s) => [s[0].at(), s[1].at()],
        }
    }

    /// First row in a visit's caches, and rows, of the positions `from..to`, in one or two pieces.
    fn pieces(&self, visit: usize, from: usize, to: usize) -> Vec<(usize, usize)> {
        let room = self.memory[visit].room;
        let first = (from % room, (to - from).min(room - from % room));
        [first, (0, to - from - first.1)].into_iter().filter(|p| p.1 > 0).collect()
    }

    /// First position that a visit still needs at `pos`.
    fn needs_from(&self, visit: usize, pos: usize) -> usize {
        if self.c.local[self.visits[visit].layer] { pos.saturating_sub(self.c.window) } else { 0 }
    }

    /// Copies the text's state to RAM.
    fn copy_out(&self, whole: bool) -> Result<Copied> {
        let row = self.row16();
        self.card.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
        let copy = |i: usize| -> Result<CopiedVisit> {
            let m = &self.memory[i];
            let local = matches!(m.kv, Rows16::Ring(_));
            let from = if local || whole { self.needs_from(i, self.pos) } else { self.pos };
            let read = |base: u64| -> Result<Vec<u16>> {
                let mut out = vec![0u16; (self.pos - from) * row];
                let mut rest = &mut out[..];
                for (first, rows) in self.pieces(i, from, self.pos) {
                    let (now, later) = std::mem::take(&mut rest).split_at_mut(rows * row);
                    // SAFETY: the cache holds these rows.
                    unsafe { cudarc::driver::result::memcpy_dtoh_sync(now, base + (first * row * 2) as u64) }.map_err(cuda_err("copying keys and values to RAM"))?;
                    rest = later;
                }
                Ok(out)
            };
            let [k, v] = self.kv_at(i);
            let c = |s: &CudaSlice<f32>| self.card.fetch(s);
            Ok(CopiedVisit { from, kv: [read(k)?, read(v)?], convs: [c(&m.k_conv)?, c(&m.v_conv)?, c(&m.attn_conv)?, c(&m.ffn_conv)?] })
        };
        self.card.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        Ok(Copied { pos: self.pos, visits: (0..self.visits.len()).map(copy).collect::<Result<_>>()? })
    }

    /// Restores `c`, with the global layers' keys and values of `from`: the same copy, or a later one of the same text.
    fn copy_in(&mut self, c: &Copied, from: &Copied) -> Result<()> {
        self.check_copy(c, from)?;
        self.pos = 0;
        self.fit(c.pos)?;
        let row = self.row16();
        self.card.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        self.card.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
        for i in 0..self.visits.len() {
            let local = matches!(self.memory[i].kv, Rows16::Ring(_));
            let saved = if local { &c.visits[i] } else { &from.visits[i] };
            for (base, data) in self.kv_at(i).into_iter().zip(&saved.kv) {
                let mut rest = &data[..];
                for (first, rows) in self.pieces(i, saved.from, c.pos) {
                    let (now, later) = rest.split_at(rows * row);
                    // SAFETY: `fit` made room for these rows, and nothing on the card runs.
                    unsafe { cudarc::driver::result::memcpy_htod_sync(base + (first * row * 2) as u64, now) }.map_err(cuda_err("restoring keys and values"))?;
                    rest = later;
                }
            }
            let [k, v, attn, ffn] = &c.visits[i].convs;
            let (k_conv, v_conv, attn_conv, ffn_conv) = (self.card.send(k)?, self.card.send(v)?, self.card.send(attn)?, self.card.send(ffn)?);
            let m = &mut self.memory[i];
            (m.k_conv, m.v_conv, m.attn_conv, m.ffn_conv) = (k_conv, v_conv, attn_conv, ffn_conv);
        }
        self.pos = c.pos;
        Ok(())
    }

    /// Checks that a copy fits this model, as one read from a file may not.
    fn check_copy(&self, c: &Copied, from: &Copied) -> Result<()> {
        ensure!(c.pos <= self.context, "the saved chat has {} tokens, over the limit of {}", c.pos, self.context);
        ensure!(c.pos <= from.pos, "the save point is at {} tokens, the chat only at {}", c.pos, from.pos);
        ensure!(c.visits.len() == self.visits.len() && from.visits.len() == self.visits.len(), "the saved chat has {} caches, the model {}", c.visits.len(), self.visits.len());
        for (i, m) in self.memory.iter().enumerate() {
            let (saved, end) = if matches!(m.kv, Rows16::Ring(_)) { (&c.visits[i], c.pos) } else { (&from.visits[i], from.pos) };
            let len = end.checked_sub(saved.from).context("a saved cache starts after its end")? * self.row16();
            ensure!(saved.from == self.needs_from(i, end) && saved.kv.iter().all(|x| x.len() == len), "saved cache {i} doesn't fit {end} tokens");
            ensure!([&m.k_conv, &m.v_conv, &m.attn_conv, &m.ffn_conv].into_iter().zip(&c.visits[i].convs).all(|(a, b)| a.len() == b.len()), "the convolutions of saved cache {i} have the wrong size");
        }
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Takes the measured times, longest first.
    pub fn take_times(&self) -> Vec<(&'static str, Duration)> {
        let mut t = self.card.times.as_ref().and_then(|t| t.lock().ok().map(|mut t| std::mem::take(&mut t.1))).unwrap_or_default();
        t.sort_by_key(|t| std::cmp::Reverse(t.1));
        t
    }

    pub fn report(&self) -> String {
        self.experts.report()
    }

    /// Forgets the text.
    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        let s = &self.card.stream;
        for m in &mut self.memory {
            for past in [&mut m.k_conv, &mut m.v_conv, &mut m.attn_conv, &mut m.ffn_conv] {
                s.memset_zeros(past).map_err(cuda_err("clearing the convolutions"))?;
            }
        }
        Ok(())
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("{name} is not on the GPU"))
    }

    fn weights(&self, name: &str) -> Result<u64> {
        Ok(self.card.at(&self.tensor(name)?.data))
    }

    /// The matrix times each of `n` rows at `x`.
    fn mul(&self, name: &str, x: u64, n: usize) -> Result<CudaSlice<f32>> {
        let t = self.tensor(name)?;
        let y = self.card.room(n * t.rows)?;
        if n >= MANY && t.cols.is_multiple_of(64) {
            let h = self.card.halves(x, n, t.cols)?;
            let (kernel, row_bytes) = if t.rounded { ("gemm16_q8", t.cols / 32 * 34) } else { ("gemm16_f32", t.cols * 4) };
            // SAFETY: the matrix has these sizes, and y room for n rows of results.
            unsafe { self.card.gemm(kernel, &h, &[Product { w: self.card.at(&t.data), rows: t.rows, row_bytes, tokens: 0, n, y: self.card.at(&y) }]) }?;
            return Ok(y);
        }
        let kernel = if t.rounded { "dense_q8" } else { "dense_f32" };
        // SAFETY: the matrix has these sizes, x has n rows of `cols` values, and y n of `rows`.
        unsafe { self.card.run(kernel, (t.rows.div_ceil(8), n.div_ceil(4), 1), &[At(self.card.at(&t.data)), At(x), At(self.card.at(&y)), I(t.rows as i32), I(t.cols as i32), I(n as i32)]) }?;
        Ok(y)
    }

    fn norm(&self, name: &str, x: u64, n: usize) -> Result<CudaSlice<f32>> {
        let y = self.card.room(n * self.cfg.hidden)?;
        // SAFETY: x and y hold n rows of the hidden size, and the weights one.
        unsafe { self.card.run("norm_rows", (n, 1, 1), &[At(x), At(self.weights(name)?), At(self.card.at(&y)), F(self.cfg.rms_eps)]) }?;
        Ok(y)
    }

    /// Bytes of `n` rows of a hidden state.
    fn row(&self, n: usize) -> u64 {
        (n * self.cfg.hidden * 4) as u64
    }

    /// Reads the states at these addresses, for each query in the tensor. All tokens of the first query come first.
    fn mix(&self, name: &str, states: &[u64], n: usize) -> Result<CudaSlice<f32>> {
        ensure!((1..=MOST_STATES).contains(&states.len()), "{} states can't be mixed", states.len());
        let q = self.tensor(name)?;
        let table = self.card.send(states)?;
        let y = self.card.room(q.rows * n * self.cfg.hidden)?;
        // SAFETY: every state holds n rows of the hidden size, y that for each query.
        unsafe { self.card.run("mix", (q.rows, n, 1), &[At(self.card.at(&table)), At(self.card.at(&q.data)), At(self.card.at(&y)), I(states.len() as i32), I(n as i32), F(MIX_EPS)]) }?;
        Ok(y)
    }

    /// Mixes messages into inputs of a layer, and norms the results. Each is named with its norm, the addresses of the
    /// input and the message.
    fn take_messages(&self, layer: usize, which: &[(&str, String, u64, u64)], n: usize) -> Result<Vec<CudaSlice<f32>>> {
        let hidden = self.cfg.hidden;
        let mixed = self.card.room(which.len() * n * hidden)?;
        let low = self.card.room(which.len() * n * self.c.gate_rank)?;
        let mut table = vec![];
        for (i, (which, _, x, message)) in which.iter().enumerate() {
            let w = |s: &str| self.weights(&format!("blk.{layer}.loop_{which}_ctrl_{s}.weight"));
            let low = self.card.at(&low) + (i * n * self.c.gate_rank * 4) as u64;
            table.extend([*x, *message, w("down")?, w("forget")?, w("gain")?, low, self.card.at(&mixed) + self.row(i * n)]);
        }
        let table = self.card.send(&table)?;
        // SAFETY: inputs, messages and results hold n rows of the hidden size, low n rows of the rank, for each input; the
        // weights have the sizes that `check_tensors` checked.
        unsafe {
            self.card.run("message_low", (self.c.gate_rank.div_ceil(8), n, which.len()), &[At(self.card.at(&table)), F(self.cfg.rms_eps)])?;
            self.card.run("message_out", (hidden.div_ceil(256), n, which.len()), &[At(self.card.at(&table))])?;
        }
        which.iter().enumerate().map(|(i, w)| self.norm(&w.1, self.card.at(&mixed) + self.row(i * n), n)).collect()
    }

    /// A convolution of `n` rows of `dim` values, into `y`. Returns the inputs that the next one needs.
    #[allow(clippy::too_many_arguments)]
    fn convolve(&self, name: &str, x: u64, past: &CudaSlice<f32>, own: Option<u64>, add: Option<u64>, y: u64, dim: usize, n: usize) -> Result<CudaSlice<f32>> {
        let taps = self.c.conv;
        let next = self.card.room((taps - 1) * dim)?;
        let scale = 1.0 / ((if own.is_some() { 2 * taps } else { taps } + 1) as f32).sqrt();
        let args = [At(x), At(self.weights(name)?), At(self.card.at(past)), At(self.card.at(&next)), At(own.unwrap_or(0)), At(add.unwrap_or(0)), At(y), I(dim as i32), I(n as i32), F(scale)];
        // SAFETY: x, y and add hold n rows of `dim` values, past and next taps - 1, own n rows of a weight per key head and tap.
        unsafe { self.card.run("conv", (dim.div_ceil(256), n, 1), &args) }?;
        Ok(next)
    }

    /// Attention of up to CHUNK tokens from `pos`, before its convolution.
    fn attention(&mut self, visit: usize, [xq, xk, xv]: [u64; 3], pos: usize, n: usize) -> Result<CudaSlice<f32>> {
        let layer = self.visits[visit].layer;
        let (nh, nkv, hd, kd) = (self.cfg.n_head, self.cfg.n_head_kv, self.cfg.head_dim, self.cfg.n_head_kv * self.cfg.head_dim);
        let local = self.c.local[layer];
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let (c, card) = (&self.c, &self.card);

        let (k, v) = (self.mul(&name("attn_k"), xk, n)?, self.mul(&name("attn_v"), xv, n)?);
        let own = if local { None } else { Some((self.mul(&name("attn_k_conv_proj"), xk, n)?, self.mul(&name("attn_v_conv_proj"), xv, n)?)) };
        let (ky, vy) = (card.room(n * kd)?, card.room(n * kd)?);
        let (m, kv) = (&self.memory[visit], self.kv_at(visit));
        let k_conv = self.convolve(&name("attn_k_conv"), card.at(&k), &m.k_conv, own.as_ref().map(|o| card.at(&o.0)), None, card.at(&ky), kd, n)?;
        let v_conv = self.convolve(&name("attn_v_conv"), card.at(&v), &m.v_conv, own.as_ref().map(|o| card.at(&o.1)), None, card.at(&vy), kd, n)?;
        let (ks, vs) = (At(kv[0]), At(kv[1]));
        // SAFETY: ky and vy hold n rows of keys and values, and the caches `room` rows.
        unsafe { card.run("kv_put", (nkv, n, 2), &[At(card.at(&ky)), At(card.at(&vy)), ks, vs, I(pos as i32), I(m.room as i32), F(c.qk_clip), F(self.cfg.rms_eps)]) }?;

        let (q, rel) = (self.mul(&name("attn_q"), xq, n)?, self.mul(&name("attn_rel"), xq, n)?);
        let (sink, gate) = (self.mul(&name("attn_sink_proj"), xq, n)?, self.mul(&name("attn_gate"), xq, n)?);
        let (q_at, rel_at) = (At(card.at(&q)), At(card.at(&rel)));
        let alpha = if local { 0.0 } else { c.log_alpha };
        // SAFETY: q and rel hold a vector for each token and head, their scales one per head.
        unsafe { card.run("heads", (nh, n, 2), &[q_at, At(self.weights(&name("attn_q_clip"))?), rel_at, At(self.weights(&name("attn_rel_clip"))?), I(pos as i32), F(c.qk_clip), F(c.rel_clip), F(alpha), F(c.log_floor)]) }?;

        card.lap("queries, keys and values")?;
        let seen = if local { c.window.min(pos + n) } else { pos + n };
        let together = n >= TOGETHER_FROM;
        // Few tokens don't fill the card, so their range of positions is split.
        let splits = if together {
            (BUSY / (nkv * n.div_ceil(TOGETHER))).clamp(1, seen.div_ceil(LEAST_TOGETHER).min(16))
        } else {
            (128 / (nkv * n)).clamp(1, seen.div_ceil(LEAST_SPLIT).min(16))
        };
        let (parts, tops) = (card.room(splits * n * nh * hd)?, card.room(splits * n * nh * 2)?);
        let curves = self.tensor(&name("attn_rel_bias"))?;
        let (parts_at, tops_at) = (At(card.at(&parts)), At(card.at(&tops)));
        let args = [
            q_at, rel_at, At(card.at(&curves.data)), ks, vs, parts_at, tops_at, I(pos as i32), I(n as i32), I(m.room as i32),
            I(if local { c.window as i32 } else { 0 }), I(curves.rows as i32), I(splits as i32),
        ];
        // SAFETY: the positions read are below pos + n and still in the caches, as local ones have room for the window and
        // a chunk. The parts hold every range, token and head.
        unsafe {
            if together {
                card.run("attend_many", (nkv, n.div_ceil(TOGETHER), splits), &args)
            } else {
                card.run("attend", (nkv, n, splits), &args)
            }
        }?;
        let out = card.room(n * nh * hd)?;
        // SAFETY: as above; sink holds a score and gate a vector for each token and head.
        unsafe { card.run("attn_join", (nh, n, 1), &[parts_at, tops_at, At(card.at(&sink)), At(card.at(&gate)), At(card.at(&out)), I(n as i32), I(splits as i32)]) }?;
        card.lap("attention")?;
        let y = self.mul(&name("attn_output"), card.at(&out), n)?;
        let m = &mut self.memory[visit];
        let before = [std::mem::replace(&mut m.k_conv, k_conv), std::mem::replace(&mut m.v_conv, v_conv)];
        if let Some(u) = &mut self.undo {
            u.inputs.extend(before.into_iter().zip([k, v]).map(|(before, x)| [before, x]));
        }
        Ok(y)
    }

    /// One run of a layer over a group. `aside` holds the states put aside so far, `messages` what the pass before says,
    /// for each of the four inputs.
    fn layer(&mut self, visit: usize, x: &Hidden, aside: &mut Vec<Hidden>, messages: Option<&CudaSlice<f32>>, n: usize) -> Result<Hidden> {
        let (layer, hidden) = (self.visits[visit].layer, self.cfg.hidden);
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let local = self.c.local[layer];
        let first_of_block = layer.is_multiple_of(self.c.block_layers);
        let x_at = self.card.at(x);
        let states: Vec<u64> = aside.iter().map(|s| self.card.at(s)).chain([x_at]).collect();
        let message = messages.map(|m| self.card.at(m));

        let after = self.card.room(n * hidden)?;
        let after_at = self.card.at(&after);
        for from in (0..n).step_by(CHUNK) {
            let (m, skip) = (CHUNK.min(n - from), self.row(from));
            let mixed = if layer == 0 { None } else { Some(self.mix(&name("attn_res_query"), &states.iter().map(|s| s + skip).collect::<Vec<_>>(), m)?) };
            let input = |i: usize| match &mixed {
                Some(b) => self.card.at(b) + if local { 0 } else { self.row(i * m) },
                None => x_at + skip,
            };
            let norm = |i: usize| if local { name("attn_norm") } else { name(&format!("attn_{}_inp_norm", MESSAGES[i])) };
            let inputs = match message {
                Some(at) => self.take_messages(layer, &[0, 1, 2].map(|i| (MESSAGES[i], norm(i), input(i), at + self.row(i * n + from))), m)?,
                // Without messages, a local layer has one input.
                None => (0..if local { 1 } else { 3 }).map(|i| self.norm(&norm(i), input(i), m)).collect::<Result<_>>()?,
            };
            let of = |i: usize| self.card.at(inputs.get(i).unwrap_or(&inputs[0]));
            self.card.lap("mixes and messages")?;
            let y = self.attention(visit, [of(0), of(1), of(2)], self.pos + from, m)?;
            // The first layer of a block puts its input aside and starts a new sum.
            let add = if first_of_block { None } else { Some(x_at + skip) };
            let next = self.convolve(&name("attn_post_conv"), self.card.at(&y), &self.memory[visit].attn_conv, None, add, after_at + skip, hidden, m)?;
            let before = std::mem::replace(&mut self.memory[visit].attn_conv, next);
            if let Some(u) = &mut self.undo {
                u.inputs.push([before, y]);
            }
            self.card.lap("attention output")?;
        }
        if first_of_block {
            aside.push(x.clone());
        }

        let states: Vec<u64> = aside.iter().map(|s| self.card.at(s)).chain([after_at]).collect();
        let h = self.mix(&name("ffn_res_query"), &states, n)?;
        let h = match message {
            Some(at) => self.take_messages(layer, &[(MESSAGES[3], name("ffn_norm"), self.card.at(&h), at + self.row(3 * n))], n)?.swap_remove(0),
            None => self.norm(&name("ffn_norm"), self.card.at(&h), n)?,
        };
        self.card.lap("mixes and messages")?;
        let scores = self.mul(&name("ffn_gate_inp"), self.card.at(&h), n)?;
        let y = self.experts.run(&self.card, layer, &h, &scores, n)?;
        let out = self.card.room(n * hidden)?;
        let next = self.convolve(&name("ffn_post_conv"), self.card.at(&y), &self.memory[visit].ffn_conv, None, Some(after_at), self.card.at(&out), hidden, n)?;
        let before = std::mem::replace(&mut self.memory[visit].ffn_conv, next);
        if let Some(u) = &mut self.undo {
            u.inputs.push([before, y]);
        }
        self.card.lap("expert output")?;
        Ok(Arc::new(out))
    }

    /// Runs tokens through the model. Returns next-token scores for each of them, or for the last one alone.
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<Rows> {
        self.undo = None;
        self.forward_seen(tokens, all, None)
    }

    /// `forward` with scores for each token, after which `take_back` can take the last ones back.
    fn forward_guesses(&mut self, tokens: &[u32]) -> Result<Rows> {
        // More would go through the convolutions in parts, and could push positions out of the local layers' caches.
        ensure!(tokens.len() <= CHUNK, "{} tokens are too many to take back", tokens.len());
        self.undo = Some(Undo { pos: self.pos, inputs: Vec::with_capacity(4 * self.visits.len()) });
        self.forward_seen(tokens, true, None)
    }

    /// Shortens the text to `len` tokens, at least one of them from the last pass.
    fn take_back(&mut self, len: usize) -> Result<()> {
        if len == self.pos {
            return Ok(());
        }
        let u = self.undo.take().filter(|u| len > u.pos && len < self.pos).with_context(|| format!("can't go from {} tokens back to {len}", self.pos))?;
        ensure!(u.inputs.len() == 4 * self.visits.len(), "the last pass left too few inputs");
        let (keep, rows) = (self.c.conv - 1, len - u.pos);
        let last = |[before, x]: [CudaSlice<f32>; 2]| -> Result<CudaSlice<f32>> {
            let dim = before.len() / keep;
            let mut out = self.card.room(keep * dim)?;
            let s = &self.card.stream;
            let old = keep.saturating_sub(rows);
            if old > 0 {
                s.memcpy_dtod(&before.slice(rows * dim..keep * dim), &mut out.slice_mut(..old * dim)).map_err(cuda_err("taking tokens back"))?;
            }
            s.memcpy_dtod(&x.slice((rows + old - keep) * dim..rows * dim), &mut out.slice_mut(old * dim..)).map_err(cuda_err("taking tokens back"))?;
            Ok(out)
        };
        let mut convs = u.inputs.into_iter().map(last).collect::<Result<Vec<_>>>()?.into_iter();
        for m in &mut self.memory {
            for c in [&mut m.k_conv, &mut m.v_conv, &mut m.attn_conv, &mut m.ffn_conv] {
                *c = convs.next().context("too few inputs")?;
            }
        }
        self.pos = len;
        Ok(())
    }

    /// `forward` for a text with pictures. Each starts at one of the tokens, and takes the place of as many as it has.
    fn forward_pictures(&mut self, tokens: &[u32], pictures: &[(usize, Patches)]) -> Result<Rows> {
        let eyes = self.eyes.as_ref().context("no vision file was given")?;
        let (mut free, mut seen) = (0, vec![]);
        for (at, p) in pictures {
            ensure!(*at >= free && at + p.tokens() <= tokens.len(), "a picture of {} tokens doesn't fit at token {at} of {}", p.tokens(), tokens.len());
            free = at + p.tokens();
            seen.push((self.pos + at, eyes.see(&self.card, p).context("looking at a picture")?));
        }
        self.seen = seen;
        let out = self.forward(tokens, false);
        self.seen.clear();
        out
    }

    /// `seen` gets the hidden state after every visit, and gives back the one to go on with.
    fn forward_seen(&mut self, tokens: &[u32], all: bool, mut seen: Option<&mut dyn FnMut(usize, Vec<f32>) -> Vec<f32>>) -> Result<Rows> {
        ensure!(!tokens.is_empty(), "no tokens to run");
        ensure!(self.pos + tokens.len() <= self.context, "the text reaches {} tokens, over the limit of {}", self.pos + tokens.len(), self.context);
        let mut out = Rows { dim: self.cfg.vocab, data: vec![] };
        let groups = tokens.len().div_ceil(GROUP);
        self.card.lap("between passes")?;
        for (g, group) in tokens.chunks(GROUP).enumerate() {
            let n = group.len();
            self.fit(self.pos + n)?;
            let (mut x, mut aside) = (Arc::new(self.embed(group)?), Vec::<Hidden>::new());
            // The state in front of the loop, and what the last pass left behind.
            let (mut before, mut last): (Option<(Hidden, usize)>, Vec<Hidden>) = (None, vec![]);
            for i in 0..self.visits.len() {
                let Visit { layer, pass } = self.visits[i];
                if layer == self.c.loop_start {
                    if let Some((start, kept)) = &before {
                        // Every pass starts from the same state. The states that the last one put aside become messages,
                        // except the first, which is that same start.
                        last = aside.drain(kept..).skip(1).collect();
                        last.push(std::mem::replace(&mut x, start.clone()));
                    } else {
                        before = Some((x.clone(), aside.len()));
                    }
                }
                let messages = if pass > 0 { Some(self.mix(&format!("blk.{layer}.loop_msg_query.weight"), &last.iter().map(|s| self.card.at(s)).collect::<Vec<_>>(), n)?) } else { None };
                x = self.layer(i, &x, &mut aside, messages.as_ref(), n).with_context(|| format!("layer {layer}, pass {pass}, at positions {}..{}", self.pos, self.pos + n))?;
                if let Some(seen) = &mut seen {
                    x = Arc::new(self.card.send(&seen(i, self.card.fetch(&x)?))?);
                }
            }
            self.pos += n;
            self.experts.passed(n);
            if !all && g + 1 < groups {
                continue;
            }
            let from = if all { 0 } else { n - 1 };
            let states: Vec<u64> = aside.iter().chain([&x]).map(|s| self.card.at(s) + self.row(from)).collect();
            let h = self.mix("output_res_query.weight", &states, n - from)?;
            let h = self.norm("output_norm.weight", self.card.at(&h), n - from)?;
            // A few rows at a time: one row of scores takes almost 1 MB.
            for r in (0..n - from).step_by(16) {
                let m = 16.min(n - from - r);
                let y = self.mul("output.weight", self.card.at(&h) + self.row(r), m)?;
                // SAFETY: y holds this many scores.
                unsafe { self.card.run("soft_cap", (y.len().div_ceil(256), 1, 1), &[At(self.card.at(&y)), I(y.len() as i32), F(self.c.logit_cap)]) }?;
                // The scores after the last token are padding.
                out.data.extend(self.card.fetch(&y)?.chunks_exact(y.len() / m).flat_map(|r| &r[..self.cfg.vocab]));
            }
        }
        self.card.lap("output head")?;
        ensure!(out.data.iter().all(|v| v.is_finite()), "the output has NaN or infinity");
        Ok(out)
    }

    fn embed(&self, tokens: &[u32]) -> Result<CudaSlice<f32>> {
        let (t, d) = self.file.tensor_data("token_embd.weight")?;
        let hidden = self.cfg.hidden;
        let mut x = vec![0.0; tokens.len() * hidden];
        for (o, &id) in x.chunks_exact_mut(hidden).zip(tokens) {
            ensure!((id as usize) < self.cfg.vocab, "token {id} is outside the vocabulary of {}", self.cfg.vocab);
            row_to_f32(t.ty, d, hidden, id as usize, o)?;
        }
        let x = self.card.send(&x)?;
        let mut x = self.norm("token_embd_norm.weight", self.card.at(&x), tokens.len())?;
        // Pictures take the place of their tokens, without that norm.
        for (at, rows) in &self.seen {
            let (from, to) = ((*at).max(self.pos), (at + rows.data.len() / hidden).min(self.pos + tokens.len()));
            if from < to {
                let values = &rows.data[(from - at) * hidden..(to - at) * hidden];
                self.card.stream.memcpy_htod(values, &mut x.slice_mut((from - self.pos) * hidden..(to - self.pos) * hidden)).map_err(cuda_err("copying a picture to the GPU"))?;
            }
        }
        Ok(x)
    }
}

/// The model behind the interface that chats and the server use. It holds one conversation at a time.
pub struct Hosted(Mutex<(Option<u64>, InklingGpu)>);

impl Hosted {
    pub fn new(m: InklingGpu) -> Self {
        Self(Mutex::new((None, m)))
    }

    /// Loads the experts that were used most last time. Returns how many.
    pub fn load_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<usize> {
        let m = &mut self.lock()?.1;
        m.experts.load_hot(&m.card, path, fingerprint)
    }

    /// Runs `f` for conversation `seq`, which must be at `pos`.
    fn with<T>(&self, seq: u64, pos: usize, f: impl FnOnce(&mut InklingGpu) -> Result<T>) -> Result<T> {
        let mut g = self.lock()?;
        let (owner, m) = &mut *g;
        if *owner != Some(seq) {
            ensure!(pos == 0, "the GPU no longer holds this conversation");
            m.reset()?;
        }
        ensure!(m.pos == pos, "the GPU is at position {}, the conversation at {pos}", m.pos);
        // A failed run leaves the state half done, so nobody owns it until it succeeds.
        *owner = None;
        let out = f(m)?;
        *owner = Some(seq);
        Ok(out)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, (Option<u64>, InklingGpu)>> {
        self.0.lock().map_err(|_| anyhow!("the model's lock is poisoned"))
    }

    fn copy(&self, seq: u64, whole: bool) -> Result<Option<Parked>> {
        let g = self.lock()?;
        ensure!(g.0 == Some(seq), "the GPU no longer holds this conversation");
        let c = g.1.copy_out(whole)?;
        Ok(Some(Parked { bytes: c.bytes(), data: Box::new(c) }))
    }
}

fn copied(p: &Parked) -> Result<&Copied> {
    p.data.downcast_ref().context("the saved state is from another kind of model")
}

impl Accel for Hosted {
    fn matvec(&self, _: &str, _: &[f32]) -> Option<Result<Vec<f32>>> {
        None
    }

    fn run_model(&self, seq: u64, pos0: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.with(seq, pos0, |m| Ok(m.forward(tokens, false)?.data))
    }

    fn open_eyes(&self, path: &std::path::Path) -> Result<()> {
        let eyes = Eyes::open(path)?;
        let m = &mut self.lock()?.1;
        ensure!(eyes.out == m.cfg.hidden, "{} gives {} values per token, the model takes {}", path.display(), eyes.out, m.cfg.hidden);
        m.eyes = Some(eyes);
        Ok(())
    }

    fn can_see(&self) -> bool {
        self.lock().is_ok_and(|g| g.1.eyes.is_some())
    }

    fn run_pictures(&self, seq: u64, pos0: usize, tokens: &[u32], pictures: &[(usize, Patches)]) -> Result<Vec<f32>> {
        self.with(seq, pos0, |m| Ok(m.forward_pictures(tokens, pictures)?.data))
    }

    fn run_drafts(&self, seq: u64, pos0: usize, tokens: &[u32]) -> Result<Vec<u32>> {
        self.run_drafts_with(seq, pos0, tokens, &mut |s| Ok(crate::ops::argmax(s) as u32))
    }

    fn run_drafts_with(&self, seq: u64, pos0: usize, tokens: &[u32], pick: &mut dyn FnMut(&[f32]) -> Result<u32>) -> Result<Vec<u32>> {
        self.with(seq, pos0, |m| {
            let scores = m.forward_guesses(tokens)?;
            scores.data.chunks_exact(scores.dim).map(pick).collect()
        })
    }

    fn rollback_kv(&self, seq: u64, len: usize) -> Result<()> {
        let pos = self.lock()?.1.pos;
        self.with(seq, pos, |m| m.take_back(len))
    }

    fn save_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<Option<usize>> {
        self.lock()?.1.experts.save_hot(path, fingerprint).map(Some)
    }

    fn park(&self, seq: u64) -> Result<Option<Parked>> {
        self.copy(seq, true)
    }

    fn mark(&self, seq: u64) -> Result<Option<Parked>> {
        self.copy(seq, false)
    }

    fn unpark(&self, seq: u64, p: &Parked) -> Result<()> {
        self.unpark_at(seq, p, p)
    }

    fn unpark_at(&self, seq: u64, p: &Parked, mark: &Parked) -> Result<()> {
        let (c, from) = (copied(mark)?, copied(p)?);
        let mut g = self.lock()?;
        g.0 = None;
        g.1.copy_in(c, from)?;
        g.0 = Some(seq);
        Ok(())
    }

    fn write_parked(&self, p: &Parked, w: &mut W) -> Result<()> {
        let c = copied(p)?;
        w.usize(c.pos)?;
        w.usize(c.visits.len())?;
        for v in &c.visits {
            w.usize(v.from)?;
            v.kv.iter().try_for_each(|x| w.slice(x))?;
            v.convs.iter().try_for_each(|x| w.slice(x))?;
        }
        Ok(())
    }

    fn read_parked(&self, r: &mut R) -> Result<Parked> {
        let (pos, n) = (r.usize()?, r.usize()?);
        let mut visits = vec![];
        for _ in 0..n {
            visits.push(CopiedVisit { from: r.usize()?, kv: [r.vec()?, r.vec()?], convs: [r.vec()?, r.vec()?, r.vec()?, r.vec()?] });
        }
        let c = Copied { pos, visits };
        self.lock()?.1.check_copy(&c, &c)?;
        Ok(Parked { bytes: c.bytes(), data: Box::new(c) })
    }

    fn report(&self) -> Option<String> {
        Some(self.lock().ok()?.1.report())
    }
}

#[cfg(test)]
#[path = "inkling_tests.rs"]
mod tests;
