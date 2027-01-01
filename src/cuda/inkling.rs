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
use crate::pace::Verdict;
use crate::persist::{R, W};
use crate::reference::Rows;
use crate::safetensors::Safetensors;

#[path = "inkling_drafts.rs"]
mod drafts;
#[path = "inkling_experts.rs"]
mod experts;
#[path = "inkling_eyes.rs"]
mod eyes;
#[path = "inkling_kernels.rs"]
mod kernels;

pub use drafts::READS;
use drafts::{Guesser, Turns};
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
/// Most products that a launch takes, and inputs of a layer (MOST_DENSE and MOST_INPUTS in the kernels).
const MOST_DENSE: usize = 8;
const MOST_INPUTS: usize = 4;
/// Tokens that a block of `attend_few` and `attend_many` takes (AT in the kernels).
const FEW: usize = 8;
const TOGETHER: usize = 16;
/// Blocks that keep the whole card busy, and the positions that each of them takes at least.
const BUSY: usize = 512;
const LEAST_SPLIT: usize = 128;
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
    /// Keep the keys and values of the global layers in 8 bits instead of 16. The others are small.
    pub kv8: bool,
    /// RAM to pin, in bytes, for missed experts that the card copies by itself.
    pub pin: u64,
    /// Measure the time of each part. Slower: it waits for the GPU after each.
    pub profile: bool,
    /// The file that guesses ahead, and the visits whose results it reads (`READS`).
    pub mtp: Option<(&'static Safetensors, [usize; 3])>,
}

/// A kernel's argument.
#[derive(Clone, Copy)]
enum Arg<'a> {
    At(u64),
    I(i32),
    F(f32),
    Mix(&'a States),
    Mul(&'a Dense),
    Norm(&'a Norms),
    Tell(&'a Messages),
    Turn(&'a Turns),
}

/// Tables that go along with a launch, laid out as in the kernels.
#[repr(C)]
struct States([u64; MOST_STATES]);
#[repr(C)]
#[derive(Default)]
struct Dense {
    w: [u64; MOST_DENSE],
    x: [u64; MOST_DENSE],
    y: [u64; MOST_DENSE],
    rows: [i32; MOST_DENSE],
    cols: [i32; MOST_DENSE],
    rounded: [i32; MOST_DENSE],
}
#[repr(C)]
#[derive(Default)]
struct Norms {
    x: [u64; MOST_INPUTS],
    w: [u64; MOST_INPUTS],
    y: [u64; MOST_INPUTS],
}
/// For each input: its address, the message's, the weights down, forget and gain, room for the low values, the result.
#[repr(C)]
#[derive(Default)]
struct Messages([[u64; 7]; MOST_INPUTS]);
// SAFETY: plain numbers in C layout, the same as the kernels' structs.
unsafe impl DeviceRepr for States {}
unsafe impl DeviceRepr for Dense {}
unsafe impl DeviceRepr for Norms {}
unsafe impl DeviceRepr for Messages {}
use Arg::{At, Mix, Mul, Norm, Tell, Turn, F, I};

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

const NAMES: [&str; 41] = [
    "dense", "norm_rows", "mix", "message_low", "message_out", "soft_cap", "conv", "kv_put", "kv_put8", "heads", "attend_few", "attend_few8", "attend_many", "attend_many8", "attn_join", "up_f32", "up_nvfp4", "up_q5k", "up_q8", "down_f32", "down_nvfp4", "down_q5k", "down_q8", "gather", "add_to", "expert_act", "half_rows", "gemm16_f32", "gemm16_q8", "gemm16_nvfp4", "gemm16_q5k", "eye_norm", "eye_act", "eye_heads", "eye_soft",
    "guess_fuse", "guess_heads", "guess_attend", "guess_act", "guess_step", "guess_best",
];

/// Bytes of a head's keys, or its values, for one position in 8 bits: a 16-bit scale for every 32 comes after them.
fn row8(head_dim: usize) -> usize {
    (head_dim + head_dim.div_ceil(32) * 2).next_multiple_of(8)
}

fn source(cfg: &ModelConfig, c: &InklingConfig) -> String {
    let sizes = [("H", cfg.hidden), ("HD", cfg.head_dim), ("ROW8", row8(cfg.head_dim)), ("NH", cfg.n_head), ("NKV", cfg.n_head_kv), ("REL", c.rel_dim), ("TAPS", c.conv), ("FF", cfg.expert_ffn), ("RANK", c.gate_rank)];
    let defines: String = sizes.iter().map(|(n, v)| format!("#define {n} {v}\n")).collect();
    defines + kernels::KERNELS + kernels::GUESS + gemm16::KERNELS + kernels::DECODERS + kernels::ATTEND + "\n#define EYE_EPS 1e-5f\n#define block_sum256 block_sum\n" + super::qwen4::EYE_KERNELS
}

impl Card {
    fn new(source: String, profile: bool) -> Result<Self> {
        let ctx = CudaContext::new(0).map_err(cuda_err("opening the card (does `nvidia-smi` see it?)"))?;
        // Otherwise each use of a buffer records an event, which costs more than many of the kernels.
        // SAFETY: buffers are only used on `stream`. What `copies` reads and writes has events of its own (see `Experts`).
        unsafe { ctx.disable_event_tracking() };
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
                Mix(v) => l.arg(*v),
                Mul(v) => l.arg(*v),
                Norm(v) => l.arg(*v),
                Tell(v) => l.arg(*v),
                Turn(v) => l.arg(*v),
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
        let half = self.reserve::<u16>(n * cols)?;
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

    /// Room for `n` values, not cleared: only for outputs that a kernel or a copy fills.
    fn reserve<T: DeviceRepr>(&self, n: usize) -> Result<CudaSlice<T>> {
        // SAFETY: as above.
        let get = || unsafe { self.stream.alloc::<T>(n) };
        // Freed buffers are kept for the next ones, and can be in pieces too small for this one.
        let out = get().or_else(|_| super::trim_pool(&self.ctx).and_then(|_| get().map_err(cuda_err("after giving memory back"))));
        out.with_context(|| format!("reserving VRAM for {n} values"))
    }

    fn room(&self, n: usize) -> Result<CudaSlice<f32>> {
        self.reserve(n)
    }

    fn zeros<T: DeviceRepr + ValidAsZeroBits>(&self, n: usize, what: &str) -> Result<CudaSlice<T>> {
        let mut out = self.reserve(n).with_context(|| format!("reserving {:.2} GB of VRAM for {what}", (n * size_of::<T>()) as f64 / 1e9))?;
        self.stream.memset_zeros(&mut out).map_err(cuda_err(format!("clearing VRAM for {what}")))?;
        Ok(out)
    }

    fn send<T: DeviceRepr>(&self, x: &[T]) -> Result<CudaSlice<T>> {
        let mut out = self.reserve(x.len())?;
        self.stream.memcpy_htod(x, &mut out).map_err(cuda_err("copying values to the GPU"))?;
        Ok(out)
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

/// What one visit remembers: keys and values in 16 bits or, in a global layer with `kv8`, in 8, and the last inputs of its four convolutions. The layers
/// that guess ahead come after the visits (see `drafts`).
struct Memory {
    kv: Kept,
    /// What the keys, or the values, of one position take, in 16-bit numbers.
    row: usize,
    /// Tokens that it looks back on.
    window: usize,
    /// Positions that fit. Later ones take the place of the oldest.
    room: usize,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    attn_conv: CudaSlice<f32>,
    ffn_conv: CudaSlice<f32>,
    /// The same four before the last pass, for `take_back`. A pass writes the new ones here and swaps the two, so that all of
    /// them stay where they are: small buffers that move all the time keep large pieces of VRAM from being used.
    before: [CudaSlice<f32>; 4],
}

enum Kept {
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

/// What it takes to go back into the last pass: its inputs to the convolutions. The ones before them are in `Memory`. The
/// keys and values need nothing, because later tokens overwrite them.
struct Undo {
    /// Where the pass started.
    pos: usize,
    /// For each visit the keys, the values, and the outputs of attention and experts.
    inputs: Vec<CudaSlice<f32>>,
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
    kv8: bool,
    /// `Memory::row` of the global layers.
    grown_row: usize,
    /// Reads pictures, once given its file.
    eyes: Option<Eyes>,
    /// During a pass: the position of each of its pictures, and what the model reads there.
    seen: Vec<(usize, Rows)>,
    undo: Option<Undo>,
    guesser: Option<Guesser>,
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
        ensure!(!o.kv8 || cfg.head_dim.is_multiple_of(2), "--kv8 needs heads of an even size, not {}", cfg.head_dim);
        let grown_row = if o.kv8 { cfg.n_head_kv * row8(cfg.head_dim) / 2 } else { kd };
        let mut memory = visits
            .iter()
            .map(|v| {
                let room = if c.local[v.layer] { (c.window + CHUNK).min(o.context) } else { o.context };
                Ok(Memory {
                    row: if c.local[v.layer] { kd } else { grown_row },
                    kv: if c.local[v.layer] {
                        Kept::Ring([card.zeros(room * kd, "keys")?, card.zeros(room * kd, "values")?])
                    } else {
                        let start = || {
                            let mut s = Span::new(&card.ctx, room * grown_row * 2)?;
                            s.push(Block::new(&card.ctx)?)?;
                            anyhow::Ok(s)
                        };
                        Kept::Grows([start()?, start()?])
                    },
                    window: if c.local[v.layer] { c.window } else { usize::MAX },
                    room,
                    k_conv: card.zeros(keep * kd, "convolutions")?,
                    v_conv: card.zeros(keep * kd, "convolutions")?,
                    attn_conv: card.zeros(keep * cfg.hidden, "convolutions")?,
                    ffn_conv: card.zeros(keep * cfg.hidden, "convolutions")?,
                    before: [card.zeros(keep * kd, "convolutions")?, card.zeros(keep * kd, "convolutions")?, card.zeros(keep * cfg.hidden, "convolutions")?, card.zeros(keep * cfg.hidden, "convolutions")?],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let guesser = o.mtp.map(|(file, reads)| Guesser::new(&card, &cfg, file, reads, visits.len(), &mut tensors, &mut memory)).transpose().context("the file that guesses ahead")?;

        card.stream.synchronize().map_err(cuda_err("waiting for the weights"))?;
        let (free, total) = card.ctx.mem_get_info().map_err(cuda_err("asking the GPU for its free memory"))?;
        let used = (total - free) as u64;
        let room = o.vram.min(total as u64).saturating_sub(used + SCRATCH + if o.mtp.is_some() { drafts::SCRATCH } else { 0 });
        let experts = Experts::new(&card, file, &cfg, &c, room, o.pin).with_context(|| format!("{:.2} GB of VRAM are left for experts; lower --ctx or raise --vram-gb", room as f64 / 1e9))?;
        let m = Self { card, file, cfg, c, visits, tensors, memory, experts, pos: 0, context: o.context, kv8: o.kv8, grown_row, eyes: None, seen: vec![], undo: None, guesser };
        let grown = (m.blocks_for(o.context) - 1) * m.memory.iter().filter(|m| matches!(m.kv, Kept::Grows(_))).count() * 2;
        ensure!(m.experts.can_give() >= grown, "a text of {} tokens leaves too little VRAM for experts; lower --ctx or raise --vram-gb", o.context);
        Ok(m)
    }

    /// Blocks for the keys, or the values, of a global layer.
    fn blocks_for(&self, len: usize) -> usize {
        (len * self.grown_row * 2).div_ceil(BLOCK).max(1)
    }

    /// Makes the caches of the global layers fit `len` positions. All of them are the same size.
    fn fit(&mut self, len: usize) -> Result<()> {
        let want = self.blocks_for(len);
        let mut spans: Vec<&mut Span> = self.memory.iter_mut().filter_map(|m| if let Kept::Grows(s) = &mut m.kv { Some(s) } else { None }).flatten().collect();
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
            Kept::Ring(b) => [self.card.at(&b[0]), self.card.at(&b[1])],
            Kept::Grows(s) => [s[0].at(), s[1].at()],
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
        pos.saturating_sub(self.memory[visit].window)
    }

    /// Copies the text's state to RAM.
    fn copy_out(&self, whole: bool) -> Result<Copied> {
        self.card.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
        let copy = |i: usize| -> Result<CopiedVisit> {
            let m = &self.memory[i];
            let row = m.row;
            let local = matches!(m.kv, Kept::Ring(_));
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
        Ok(Copied { pos: self.pos, visits: (0..self.memory.len()).map(copy).collect::<Result<_>>()? })
    }

    /// Restores `c`, with the global layers' keys and values of `from`: the same copy, or a later one of the same text.
    fn copy_in(&mut self, c: &Copied, from: &Copied) -> Result<()> {
        self.check_copy(c, from)?;
        self.forget_states();
        self.pos = 0;
        self.fit(c.pos)?;
        self.card.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        self.card.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
        for i in 0..self.memory.len() {
            let (local, row) = (matches!(self.memory[i].kv, Kept::Ring(_)), self.memory[i].row);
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
            let m = &mut self.memory[i];
            for (to, from) in [&mut m.k_conv, &mut m.v_conv, &mut m.attn_conv, &mut m.ffn_conv].into_iter().zip(&c.visits[i].convs) {
                self.card.stream.memcpy_htod(from, to).map_err(cuda_err("restoring the convolutions"))?;
            }
        }
        self.pos = c.pos;
        Ok(())
    }

    /// Checks that a copy fits this model, as one read from a file may not.
    fn check_copy(&self, c: &Copied, from: &Copied) -> Result<()> {
        ensure!(c.pos <= self.context, "the saved chat has {} tokens, over the limit of {}", c.pos, self.context);
        ensure!(c.pos <= from.pos, "the save point is at {} tokens, the chat only at {}", c.pos, from.pos);
        ensure!(c.visits.len() == self.memory.len() && from.visits.len() == self.memory.len(), "the saved chat has {} caches, the model {}", c.visits.len(), self.memory.len());
        for (i, m) in self.memory.iter().enumerate() {
            let (saved, end) = if matches!(m.kv, Kept::Ring(_)) { (&c.visits[i], c.pos) } else { (&from.visits[i], from.pos) };
            let len = end.checked_sub(saved.from).context("a saved cache starts after its end")? * m.row;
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
        self.forget_states();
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
        let [y] = self.mul_all([(name, x)], n)?;
        Ok(y)
    }

    /// `mul` for some matrices at once, each with its own rows.
    fn mul_all<const N: usize>(&self, all: [(&str, u64); N], n: usize) -> Result<[CudaSlice<f32>; N]> {
        const { assert!(N <= MOST_DENSE) };
        let (mut table, mut blocks, mut out) = (Dense::default(), 0, vec![]);
        for (i, (name, x)) in all.into_iter().enumerate() {
            let t = self.tensor(name)?;
            if n >= MANY && t.cols.is_multiple_of(64) {
                out.push(self.mul_many(t, x, n)?);
                continue;
            }
            let y = self.card.room(n * t.rows)?;
            (table.w[i], table.x[i], table.y[i]) = (self.card.at(&t.data), x, self.card.at(&y));
            (table.rows[i], table.cols[i], table.rounded[i]) = (t.rows as i32, t.cols as i32, i32::from(t.rounded));
            blocks += t.rows.div_ceil(8);
            out.push(y);
        }
        if blocks > 0 {
            // SAFETY: the matrices have these sizes, x has n rows of `cols` values, and y n of `rows`. A matrix that is done
            // already has no rows here.
            unsafe { self.card.run("dense", (blocks, n.div_ceil(4), 1), &[Mul(&table), I(n as i32)]) }?;
        }
        out.try_into().map_err(|_| anyhow!("a product is missing"))
    }

    /// `mul` on the tensor cores.
    fn mul_many(&self, t: &Tensor, x: u64, n: usize) -> Result<CudaSlice<f32>> {
        let y = self.card.room(n * t.rows)?;
        let h = self.card.halves(x, n, t.cols)?;
        let (kernel, row_bytes) = if t.rounded { ("gemm16_q8", t.cols / 32 * 34) } else { ("gemm16_f32", t.cols * 4) };
        // SAFETY: the matrix has these sizes, and y room for n rows of results.
        unsafe { self.card.gemm(kernel, &h, &[Product { w: self.card.at(&t.data), rows: t.rows, row_bytes, tokens: 0, n, y: self.card.at(&y) }]) }?;
        Ok(y)
    }

    fn norm(&self, name: &str, x: u64, n: usize) -> Result<CudaSlice<f32>> {
        Ok(self.norms(&[(name, x)], n)?.swap_remove(0))
    }

    /// `norm` for some inputs at once.
    fn norms(&self, all: &[(&str, u64)], n: usize) -> Result<Vec<CudaSlice<f32>>> {
        ensure!((1..=MOST_INPUTS).contains(&all.len()), "{} inputs can't be normed at once", all.len());
        let (mut table, mut out) = (Norms::default(), vec![]);
        for (i, (name, x)) in all.iter().enumerate() {
            let y = self.card.room(n * self.cfg.hidden)?;
            (table.x[i], table.w[i], table.y[i]) = (*x, self.weights(name)?, self.card.at(&y));
            out.push(y);
        }
        // SAFETY: every x and y holds n rows of the hidden size, and the weights one.
        unsafe { self.card.run("norm_rows", (n, all.len(), 1), &[Norm(&table), F(self.cfg.rms_eps)]) }?;
        Ok(out)
    }

    /// Bytes of `n` rows of a hidden state.
    fn row(&self, n: usize) -> u64 {
        (n * self.cfg.hidden * 4) as u64
    }

    /// Reads the states at these addresses, for each query in the tensor. All tokens of the first query come first.
    fn mix(&self, name: &str, states: &[u64], n: usize) -> Result<CudaSlice<f32>> {
        ensure!((1..=MOST_STATES).contains(&states.len()), "{} states can't be mixed", states.len());
        let q = self.tensor(name)?;
        let mut table = States([0; MOST_STATES]);
        table.0[..states.len()].copy_from_slice(states);
        let y = self.card.room(q.rows * n * self.cfg.hidden)?;
        // SAFETY: every state holds n rows of the hidden size, y that for each query.
        unsafe { self.card.run("mix", (q.rows, n, 1), &[Mix(&table), At(self.card.at(&q.data)), At(self.card.at(&y)), I(states.len() as i32), I(n as i32), F(MIX_EPS)]) }?;
        Ok(y)
    }

    /// Mixes messages into inputs of a layer, and norms the results. Each is named with its norm, the addresses of the
    /// input and the message.
    fn take_messages(&self, layer: usize, which: &[(&str, String, u64, u64)], n: usize) -> Result<Vec<CudaSlice<f32>>> {
        let hidden = self.cfg.hidden;
        let mixed = self.card.room(which.len() * n * hidden)?;
        let low = self.card.room(which.len() * n * self.c.gate_rank)?;
        ensure!(which.len() <= MOST_INPUTS, "a layer has no {} inputs", which.len());
        let mut table = Messages::default();
        for (i, (which, _, x, message)) in which.iter().enumerate() {
            let w = |s: &str| self.weights(&format!("blk.{layer}.loop_{which}_ctrl_{s}.weight"));
            let low = self.card.at(&low) + (i * n * self.c.gate_rank * 4) as u64;
            table.0[i] = [*x, *message, w("down")?, w("forget")?, w("gain")?, low, self.card.at(&mixed) + self.row(i * n)];
        }
        // SAFETY: inputs, messages and results hold n rows of the hidden size, low n rows of the rank, for each input; the
        // weights have the sizes that `check_tensors` checked.
        unsafe {
            self.card.run("message_low", (self.c.gate_rank.div_ceil(8), n, which.len()), &[Tell(&table), F(self.cfg.rms_eps)])?;
            self.card.run("message_out", (hidden.div_ceil(256), n, which.len()), &[Tell(&table)])?;
        }
        self.norms(&which.iter().enumerate().map(|(i, w)| (&w.1[..], self.card.at(&mixed) + self.row(i * n))).collect::<Vec<_>>(), n)
    }

    /// Convolutions of `n` rows of `dim` values: the name, the input, the inputs before it and room for those that the next
    /// ones need, a token's own weights if there are any, and where the result goes, after `add` is added.
    fn convolve<const N: usize>(&self, all: [(&str, u64, [&CudaSlice<f32>; 2], Option<u64>, u64); N], add: Option<u64>, dim: usize, n: usize) -> Result<()> {
        const { assert!(N <= 2) };
        let taps = self.c.conv;
        let mut tables = [At(0); 12];
        for (i, (name, x, past, own, y)) in all.into_iter().enumerate() {
            tables[6 * i..][..6].copy_from_slice(&[x, self.weights(name)?, self.card.at(past[0]), own.unwrap_or(0), self.card.at(past[1]), y].map(At));
        }
        let scale = 1.0 / ((if all[0].3.is_some() { 2 * taps } else { taps } + 1) as f32).sqrt();
        let args = [&[At(add.unwrap_or(0)), I(dim as i32), I(n as i32), F(scale)], &tables[..]].concat();
        // SAFETY: x, y and add hold n rows of `dim` values, past and next taps - 1, own n rows of a weight per key head and tap.
        unsafe { self.card.run("conv", (dim.div_ceil(256), n, N), &args) }
    }

    /// Attention of up to CHUNK tokens from `pos`, before its convolution.
    fn attention(&mut self, visit: usize, [xq, xk, xv]: [u64; 3], pos: usize, n: usize) -> Result<CudaSlice<f32>> {
        let layer = self.visits[visit].layer;
        let (nh, nkv, hd, kd) = (self.cfg.n_head, self.cfg.n_head_kv, self.cfg.head_dim, self.cfg.n_head_kv * self.cfg.head_dim);
        let local = self.c.local[layer];
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let (c, card) = (&self.c, &self.card);

        let names = ["attn_k", "attn_v", "attn_q", "attn_rel", "attn_sink_proj", "attn_gate"].map(name);
        let [nk, nv, nq, nr, ns, ng] = &names;
        let all = [(&nk[..], xk), (nv, xv), (nq, xq), (nr, xq), (ns, xq), (ng, xq)];
        let ([k, v, q, rel, sink, gate], own) = if local {
            (self.mul_all(all, n)?, None)
        } else {
            let [a, b, c, d, e, f] = all;
            let [k, v, q, rel, sink, gate, ko, vo] = self.mul_all([a, b, c, d, e, f, (&name("attn_k_conv_proj"), xk), (&name("attn_v_conv_proj"), xv)], n)?;
            ([k, v, q, rel, sink, gate], Some((ko, vo)))
        };
        let (ky, vy) = (card.room(n * kd)?, card.room(n * kd)?);
        let (m, kv) = (&self.memory[visit], self.kv_at(visit));
        let convs = [
            (&name("attn_k_conv")[..], card.at(&k), [&m.k_conv, &m.before[0]], own.as_ref().map(|o| card.at(&o.0)), card.at(&ky)),
            (&name("attn_v_conv"), card.at(&v), [&m.v_conv, &m.before[1]], own.as_ref().map(|o| card.at(&o.1)), card.at(&vy)),
        ];
        self.convolve(convs, None, kd, n)?;
        let (ks, vs) = (At(kv[0]), At(kv[1]));
        let eight = self.kv8 && !local;
        // SAFETY: ky and vy hold n rows of keys and values, and the caches `room` rows.
        unsafe { card.run(if eight { "kv_put8" } else { "kv_put" }, (nkv, n, 2), &[At(card.at(&ky)), At(card.at(&vy)), ks, vs, I(pos as i32), I(m.room as i32), F(c.qk_clip), F(self.cfg.rms_eps)]) }?;

        let (q_at, rel_at) = (At(card.at(&q)), At(card.at(&rel)));
        let alpha = if local { 0.0 } else { c.log_alpha };
        // SAFETY: q and rel hold a vector for each token and head, their scales one per head.
        unsafe { card.run("heads", (nh, n, 2), &[q_at, At(self.weights(&name("attn_q_clip"))?), rel_at, At(self.weights(&name("attn_rel_clip"))?), I(pos as i32), F(c.qk_clip), F(c.rel_clip), F(alpha), F(c.log_floor)]) }?;

        card.lap("queries, keys and values")?;
        let seen = if local { c.window.min(pos + n) } else { pos + n };
        let (kernel, tokens) = if n <= FEW { (["attend_few", "attend_few8"], FEW) } else { (["attend_many", "attend_many8"], TOGETHER) };
        // Few tokens don't fill the card, so their range of positions is split.
        let blocks = n.div_ceil(tokens);
        let splits = (BUSY / (nkv * blocks)).clamp(1, seen.div_ceil(LEAST_SPLIT));
        let (parts, tops) = (card.room(splits * n * nh * hd)?, card.room(splits * n * nh * 2)?);
        let curves = self.tensor(&name("attn_rel_bias"))?;
        let (parts_at, tops_at) = (At(card.at(&parts)), At(card.at(&tops)));
        let args = [
            q_at, rel_at, At(card.at(&curves.data)), ks, vs, parts_at, tops_at, I(pos as i32), I(n as i32), I(m.room as i32),
            I(if local { c.window as i32 } else { 0 }), I(curves.rows as i32), I(splits as i32),
        ];
        // SAFETY: the positions read are below pos + n and still in the caches, as local ones have room for the window and
        // a chunk. The parts hold every range, token and head.
        unsafe { card.run(kernel[usize::from(eight)], (nkv, blocks, splits), &args) }?;
        let out = card.room(n * nh * hd)?;
        // SAFETY: as above; sink holds a score and gate a vector for each token and head.
        unsafe { card.run("attn_join", (nh, n, 1), &[parts_at, tops_at, At(card.at(&sink)), At(card.at(&gate)), At(card.at(&out)), I(n as i32), I(splits as i32)]) }?;
        card.lap("attention")?;
        let y = self.mul(&name("attn_output"), card.at(&out), n)?;
        let m = &mut self.memory[visit];
        std::mem::swap(&mut m.k_conv, &mut m.before[0]);
        std::mem::swap(&mut m.v_conv, &mut m.before[1]);
        if let Some(u) = &mut self.undo {
            u.inputs.extend([k, v]);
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
                None if local => vec![self.norm(&norm(0), input(0), m)?],
                None => self.norms(&[(&norm(0), input(0)), (&norm(1), input(1)), (&norm(2), input(2))], m)?,
            };
            let of = |i: usize| self.card.at(inputs.get(i).unwrap_or(&inputs[0]));
            self.card.lap("mixes and messages")?;
            let y = self.attention(visit, [of(0), of(1), of(2)], self.pos + from, m)?;
            // The first layer of a block puts its input aside and starts a new sum.
            let add = if first_of_block { None } else { Some(x_at + skip) };
            let past = &self.memory[visit];
            self.convolve([(&name("attn_post_conv"), self.card.at(&y), [&past.attn_conv, &past.before[2]], None, after_at + skip)], add, hidden, m)?;
            let past = &mut self.memory[visit];
            std::mem::swap(&mut past.attn_conv, &mut past.before[2]);
            if let Some(u) = &mut self.undo {
                u.inputs.push(y);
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
        // What the next layer's router says about this input foresees most of its choices.
        let next = if n < experts::ALL_FROM { self.visits.get(visit + 1).map(|v| v.layer) } else { None };
        let gate = name("ffn_gate_inp");
        let (scores, next) = match next {
            Some(l) => {
                let [now, then] = self.mul_all([(&gate, self.card.at(&h)), (&format!("blk.{l}.ffn_gate_inp.weight"), self.card.at(&h))], n)?;
                (now, Some((l, then)))
            }
            None => (self.mul(&gate, self.card.at(&h), n)?, None),
        };
        let y = self.experts.run(&self.card, layer, &h, &scores, next.as_ref().map(|(l, s)| (*l, s)), n)?;
        let out = self.card.room(n * hidden)?;
        let past = &self.memory[visit];
        self.convolve([(&name("ffn_post_conv"), self.card.at(&y), [&past.ffn_conv, &past.before[3]], None, self.card.at(&out))], Some(after_at), hidden, n)?;
        let past = &mut self.memory[visit];
        std::mem::swap(&mut past.ffn_conv, &mut past.before[3]);
        if let Some(u) = &mut self.undo {
            u.inputs.push(y);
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
        let old = keep.saturating_sub(rows);
        let s = &self.card.stream;
        let mut inputs = u.inputs.iter();
        for m in &mut self.memory[..self.visits.len()] {
            for (now, before) in [&mut m.k_conv, &mut m.v_conv, &mut m.attn_conv, &mut m.ffn_conv].into_iter().zip(&m.before) {
                let (x, dim) = (inputs.next().context("too few inputs")?, before.len() / keep);
                if old > 0 {
                    s.memcpy_dtod(&before.slice(rows * dim..keep * dim), &mut now.slice_mut(..old * dim)).map_err(cuda_err("taking tokens back"))?;
                }
                s.memcpy_dtod(&x.slice((rows + old - keep) * dim..rows * dim), &mut now.slice_mut(old * dim..)).map_err(cuda_err("taking tokens back"))?;
            }
        }
        self.pos = len;
        self.drop_states();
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
            self.make_room_for_states()?;
            if n > CHUNK {
                // Small passes leave the freed memory in pieces, and this one needs large buffers.
                super::trim_pool(&self.card.ctx)?;
            }
            let mut read = self.reads(n, tokens.len() - g * GROUP - n);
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
                if let Some(r) = &mut read {
                    r.see(&self.card, i, &x)?;
                }
                if let Some(seen) = &mut seen {
                    x = Arc::new(self.card.send(&seen(i, self.card.fetch(&x)?))?);
                }
            }
            self.pos += n;
            self.experts.passed(n);
            let skip = !all && g + 1 < groups;
            if skip && read.is_none() {
                continue;
            }
            // The guesser reads the last state of more tokens than the scores may need.
            let last = if all { 0 } else { n - 1 };
            let from = read.as_ref().map_or(last, |r| r.skip.min(last));
            let states: Vec<u64> = aside.iter().chain([&x]).map(|s| self.card.at(s) + self.row(from)).collect();
            let h = self.mix("output_res_query.weight", &states, n - from)?;
            let h = Arc::new(self.norm("output_norm.weight", self.card.at(&h), n - from)?);
            if let Some(r) = read {
                self.keep_states(r, h.clone(), n - from)?;
            }
            if skip {
                continue;
            }
            // A few rows at a time: one row of scores takes almost 1 MB.
            for r in (last - from..n - from).step_by(16) {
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
        let mut g = self.lock()?;
        ensure!(g.0 == Some(seq), "the GPU no longer holds this conversation");
        g.1.read_states()?;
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

    fn draft(&self, seq: u64, pos: usize, token: u32, max: usize, judge: &mut dyn FnMut(f32) -> Verdict) -> Result<Vec<u32>> {
        self.with(seq, pos, |m| m.draft(token, max, judge))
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
