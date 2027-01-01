//! Inkling's experts: some in VRAM, the rest computed by the CPU.
//!
//! All layers with experts of the same size share their slots in VRAM, so the
//! layers that run in every pass get more of them. For a long text the missing
//! experts are copied to the card instead, each once for all tokens that use it.

use super::super::split::how_many;
use super::*;
use crate::cuda::HOT_MAGIC;
use crate::inkling_cpu::{self, row_bytes, Caps, Matrix, Work};
use crate::ops::sigmoid;
use cudarc::driver::{CudaEvent, HostSlice};

/// Tokens from which every expert runs on the card.
pub(super) const ALL_FROM: usize = 32;
/// Experts copied to the card at once for a long text. There is room for two such rounds, so one can be copied while
/// the other runs.
const ROUND: usize = 6;
/// Expert jobs run at once, each for up to 4 tokens (MOST_JOBS in the kernels), and rows of results at once on the tensor
/// cores.
const JOBS: usize = 32;
const ROWS: usize = 2048;
/// How much of an expert's count is left after a token.
const DECAY: f64 = 0.95;
/// An expert that the CPU computed takes the place of another when it was used this much more often. One that was copied
/// to the card anyway only has to be used as often.
const MARGIN: f64 = 1.5;
/// Experts brought into VRAM per call, while there is free room and afterwards.
const FILLS: usize = 4;
const SWAPS: usize = 1;
/// Experts pinned per call of a layer, when few tokens run. It takes about as long as computing one.
const PINS: usize = 1;
/// Experts copied to the card for the next layer while this one runs, at most. With more, those that the layer turns out to
/// need as well wait too long for their turn.
const AHEAD: usize = 2;
/// How much of an expert's count of misses is left after a token.
const LACK_DECAY: f64 = 0.9995;
/// An expert is pinned in place of another when it was missing this many times more. The change takes as long as the CPU
/// needs for about 5 experts.
const PIN_MARGIN: f64 = 8.0;
/// Buffers for experts that aren't pinned, on their way to the card.
const STAGING: usize = 2 * ROUND;

/// One of a layer's two stacks of matrices in the file.
struct Stack {
    data: &'static [u8],
    offset: usize,
    ty: GgmlType,
    cols: usize,
    /// Bytes of one expert's matrix.
    per: usize,
    scales: Vec<f32>,
}

impl Stack {
    fn new(file: &'static GgufFile, layer: usize, which: &str, experts: usize) -> Result<Self> {
        let name = format!("blk.{layer}.ffn_{which}_exps");
        let (t, data) = file.tensor_data(&format!("{name}.weight"))?;
        let cols = t.dims[0] as usize;
        ensure!(data.len() == t.dims[1] as usize * row_bytes(t.ty, cols)? * experts, "{name}.weight has the wrong size");
        let mut scales = vec![1.0; experts];
        if file.header.tensor(&format!("{name}.scale")).is_some() {
            let (s, d) = file.tensor_data(&format!("{name}.scale"))?;
            row_to_f32(s.ty, d, experts, 0, &mut scales)?;
        }
        Ok(Self { data, offset: file.tensor_offset(&format!("{name}.weight"))?, ty: t.ty, cols, per: data.len() / experts, scales })
    }

    fn of(&self, e: usize) -> &'static [u8] {
        &self.data[e * self.per..(e + 1) * self.per]
    }

    fn matrix(&self, e: usize) -> Matrix<'static> {
        Matrix { data: self.of(e), ty: self.ty, cols: self.cols, scale: self.scales[e] }
    }

    /// The tensor-core kernel for the weights, and what its results still have to be multiplied by.
    fn gemm(&self) -> (&'static str, f32) {
        match self.ty {
            GgmlType::NVFP4 => ("gemm16_nvfp4", 16.0),
            GgmlType::Q5K => ("gemm16_q5k", 1.0),
            GgmlType::Q8_0 => ("gemm16_q8", 1.0),
            _ => ("gemm16_f32", 1.0),
        }
    }

    fn kernel(&self, part: &str) -> &'static str {
        match (part, self.ty) {
            ("up", GgmlType::NVFP4) => "up_nvfp4",
            ("up", GgmlType::Q5K) => "up_q5k",
            ("up", GgmlType::Q8_0) => "up_q8",
            ("up", _) => "up_f32",
            (_, GgmlType::NVFP4) => "down_nvfp4",
            (_, GgmlType::Q5K) => "down_q5k",
            (_, GgmlType::Q8_0) => "down_q8",
            _ => "down_f32",
        }
    }
}

struct Layer {
    gate_up: Stack,
    down: Stack,
    pool: usize,
    bias: Vec<f32>,
    /// Each expert's slot, if it has one, and how often it was used lately.
    slot: Vec<Option<usize>>,
    count: Vec<f64>,
    /// Whether an expert is pinned in RAM, right where the file is mapped, so that the card can copy it by itself.
    pinned: Vec<bool>,
    /// How often an expert was missing lately, over many more tokens than `count`.
    lacked: Vec<f64>,
}

impl Layer {
    /// Where the second matrix starts in a slot.
    fn down_at(&self) -> usize {
        self.gate_up.per.next_multiple_of(64)
    }

    fn bytes(&self) -> usize {
        self.down_at() + self.down.per
    }
}

/// Slots of one size.
struct Pool {
    bytes: usize,
    arena: Span,
    /// Slots that every expert of this size would fill, and how often the layers that use them run.
    most: usize,
    runs: usize,
    /// The layer and expert in each slot, and when its copy is done.
    owner: Vec<Option<(usize, usize)>>,
    ready: Vec<Option<CudaEvent>>,
}

impl Pool {
    /// Makes the list of slots match the memory. Returns the experts of slots that are gone.
    fn fit(&mut self) -> Vec<(usize, usize)> {
        let slots = (self.arena.bytes() / self.bytes).min(self.most);
        let gone = self.owner.split_off(slots.min(self.owner.len()));
        self.owner.resize(slots, None);
        self.ready.resize_with(slots, || None);
        gone.into_iter().flatten().collect()
    }
}

/// One block's work in the `up` and `down` kernels.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Job {
    gate_up: u64,
    down: u64,
    gate_up_scale: f32,
    down_scale: f32,
    token: [i32; 4],
    weight: [f32; 4],
    n: i32,
    pad: i32,
}
// SAFETY: plain numbers in C layout, the same as the kernel's struct.
unsafe impl DeviceRepr for Job {}

/// The jobs of one launch, and for each token its rows of the results: order[start[t]..start[t + 1]].
#[repr(C)]
struct Few {
    jobs: [Job; JOBS],
    order: [i32; 4 * JOBS],
    start: [i32; ALL_FROM + 1],
}
// SAFETY: as above.
unsafe impl DeviceRepr for Few {}

/// An expert on its way to the card before its layer runs.
struct Early {
    expert: usize,
    at: u64,
    ready: CudaEvent,
}

/// Tokens that use an expert, with their weights.
type Users = Vec<(usize, f32)>;

pub(super) struct Experts {
    file: &'static GgufFile,
    layers: Vec<Layer>,
    pools: Vec<Pool>,
    /// Blocks that no pool needs.
    spare: Vec<Block>,
    hidden: usize,
    ff: usize,
    used: usize,
    weight: f32,
    caps: Caps,
    /// What a use counts now. It grows with every token, so older uses count less.
    worth: f64,
    /// The same for a miss.
    lack_worth: f64,
    /// The end of the last kernels that read the pools.
    read: Option<CudaEvent>,
    /// Each with the end of the last copy from it.
    staging: Vec<(PinnedHostSlice<u8>, Option<CudaEvent>)>,
    next: usize,
    ring: [CudaSlice<u8>; 2],
    inputs: PinnedHostSlice<f32>,
    /// Room for the next layer's experts. One is filled while the experts in the other run.
    ahead: [CudaSlice<u8>; 2],
    /// The layer that the last ones are for.
    early: Option<(usize, Vec<Early>)>,
    /// Likely experts of that layer that aren't pinned, the likeliest last. The CPU has to copy them first, which it does
    /// while it waits for the card.
    likely: Vec<usize>,
    /// The next layer's scores for the input of this one.
    foreseen: PinnedHostSlice<f32>,
    /// This layer's scores.
    scores: PinnedHostSlice<f32>,
    ctx: Arc<CudaContext>,
    /// Bytes of experts that may still be pinned.
    unpinned: u64,
    /// Measured: ms to copy the largest expert to the card, and for the CPU to compute one for one token.
    copy_ms: f32,
    cpu_ms: f32,
    hits: u64,
    missed: u64,
    copied: u64,
    loads: u64,
    /// Experts copied ahead, and those of them that were used.
    sent: u64,
    useful: u64,
}

impl Experts {
    pub(super) fn new(card: &Card, file: &'static GgufFile, cfg: &ModelConfig, c: &InklingConfig, room: u64, pin: u64) -> Result<Self> {
        let n = cfg.n_expert;
        let mut sizes: Vec<usize> = vec![];
        let mut layers = vec![];
        for i in 0..cfg.n_layers {
            let mut bias = vec![0.0; n];
            let (t, d) = file.tensor_data(&format!("blk.{i}.exp_probs_b.bias"))?;
            row_to_f32(t.ty, d, n, 0, &mut bias)?;
            let mut l = Layer { gate_up: Stack::new(file, i, "gate_up", n)?, down: Stack::new(file, i, "down", n)?, pool: 0, bias, slot: vec![None; n], count: vec![0.0; n], pinned: vec![false; n], lacked: vec![0.0; n] };
            l.pool = sizes.iter().position(|&s| s == l.bytes()).unwrap_or_else(|| {
                sizes.push(l.bytes());
                sizes.len() - 1
            });
            layers.push(l);
        }
        let most = sizes.iter().copied().max().context("the model has no layers")?;
        let room = room.saturating_sub((2 * (ROUND + AHEAD) * most) as u64);
        // Each pool gets VRAM by how often its layers run.
        let runs = |pool: Option<usize>| c.visits().iter().filter(|v| pool.is_none_or(|p| layers[v.layer].pool == p)).count() as u64;
        let mut pools = vec![];
        for (p, &bytes) in sizes.iter().enumerate() {
            let all = layers.iter().filter(|l| l.pool == p).count() * n;
            let blocks = ((room * runs(Some(p)) / runs(None)) as usize / BLOCK).min((all * bytes).div_ceil(BLOCK));
            let mut pool = Pool { bytes, arena: Span::new(&card.ctx, all * bytes)?, most: all, runs: runs(Some(p)) as usize, owner: vec![], ready: vec![] };
            (0..blocks).try_for_each(|_| pool.arena.push(Block::new(&card.ctx)?))?;
            pool.fit();
            ensure!(pool.owner.len() > cfg.n_expert_used, "only {} experts of {:.1} MB fit", pool.owner.len(), bytes as f64 / 1e6);
            pools.push(pool);
        }
        // SAFETY: a buffer is filled before it is copied from.
        let staging: Vec<_> = (0..STAGING).map(|_| unsafe { card.ctx.alloc_pinned::<u8>(most) }.map(|b| (b, None))).collect::<std::result::Result<_, _>>().map_err(cuda_err("pinning RAM for experts"))?;
        // Normal cached memory: the CPU reads it. SAFETY: read only after a copy fills it.
        let inputs = unsafe { card.ctx.alloc_pinned_with_flags(ALL_FROM * cfg.hidden, 0) }.map_err(cuda_err("pinning RAM for expert inputs"))?;
        let ring = [card.zeros(ROUND * most, "experts in passing")?, card.zeros(ROUND * most, "experts in passing")?];
        let ahead = [card.zeros(AHEAD * most, "experts ahead")?, card.zeros(AHEAD * most, "experts ahead")?];
        // SAFETY: as above.
        let foreseen = unsafe { card.ctx.alloc_pinned_with_flags(ALL_FROM * n, 0) }.map_err(cuda_err("pinning RAM for scores"))?;
        // SAFETY: as above.
        let scores = unsafe { card.ctx.alloc_pinned_with_flags(ALL_FROM * n, 0) }.map_err(cuda_err("pinning RAM for scores"))?;
        let mut copy_ms = 0.0;
        // The first round wakes the link up.
        for _ in 0..2 {
            let t = Instant::now();
            for (s, _) in &staging {
                // SAFETY: both sides hold an expert of the largest size.
                unsafe { sys::cuMemcpyHtoDAsync_v2(card.at(&ring[0]), s.as_ptr().map_err(cuda_err("timing a copy"))?.cast(), most, card.copies.cu_stream()) }.result().map_err(cuda_err("timing a copy"))?;
            }
            card.copies.synchronize().map_err(cuda_err("timing copies"))?;
            copy_ms = t.elapsed().as_secs_f32() * 1e3 / staging.len() as f32;
        }
        let caps = Caps { gate: c.gate_cap, up: c.up_cap };
        Ok(Self { file, layers, pools, spare: vec![], hidden: cfg.hidden, ff: cfg.expert_ffn, used: cfg.n_expert_used, weight: c.expert_scale, caps, worth: 1.0, lack_worth: 1.0, read: None, staging, next: 0, ring, inputs, ahead, early: None, likely: vec![], foreseen, scores, ctx: card.ctx.clone(), unpinned: pin, copy_ms, cpu_ms: 0.3, hits: 0, missed: 0, copied: 0, loads: 0, sent: 0, useful: 0 })
    }

    pub(super) fn report(&self) -> String {
        let (held, slots) = (self.pools.iter().flat_map(|p| &p.owner).flatten().count(), self.pools.iter().map(|p| p.owner.len()).sum::<usize>());
        let all = (self.hits + self.missed).max(1);
        let pinned = self.layers.iter().flat_map(|l| &l.pinned).filter(|p| **p).count();
        format!(
            "experts: {held} of {slots} slots in VRAM filled; {:.1}% of {all} uses found there; {} copied for one call, {} loaded; {} of {} copied ahead were used; {pinned} pinned in RAM; one takes the CPU {:.3} ms and a copy {:.3} ms",
            100.0 * self.hits as f64 / all as f64,
            self.copied,
            self.loads,
            self.useful,
            self.sent,
            self.cpu_ms,
            self.copy_ms
        )
    }

    /// Leaves fewer slots, so that some experts are always missing.
    #[cfg(test)]
    pub(super) fn limit(&mut self, slots: usize) {
        self.pools.iter_mut().for_each(|p| p.owner.truncate(slots));
    }

    /// Blocks that could be taken.
    pub(super) fn can_give(&self) -> usize {
        let least = |p: &Pool| ((self.used + 1) * p.bytes).div_ceil(BLOCK);
        self.spare.len() + self.pools.iter().map(|p| p.arena.blocks().saturating_sub(least(p))).sum::<usize>()
    }

    /// Takes blocks away for other buffers. The experts in them are forgotten.
    pub(super) fn take(&mut self, card: &Card, blocks: usize) -> Result<Vec<Block>> {
        ensure!(self.can_give() >= blocks, "no VRAM is left for a longer text; lower --ctx or raise --vram-gb");
        let mut out = self.spare.split_off(self.spare.len() - blocks.min(self.spare.len()));
        if out.len() < blocks {
            card.stream.synchronize().map_err(cuda_err("waiting for the GPU"))?;
            card.copies.synchronize().map_err(cuda_err("waiting for copies"))?;
        }
        while out.len() < blocks {
            let least = (self.used + 1, BLOCK);
            let share = |p: &Pool| p.arena.blocks() as f64 / p.runs as f64;
            let richest = self.pools.iter_mut().filter(|p| p.arena.blocks() > (least.0 * p.bytes).div_ceil(least.1)).max_by(|a, b| share(a).total_cmp(&share(b)));
            let pool = richest.context("no experts are left to make room")?;
            // SAFETY: the card is idle.
            out.push(unsafe { pool.arena.pop() }?);
        }
        for (l, e) in self.pools.iter_mut().flat_map(Pool::fit).collect::<Vec<_>>() {
            self.layers[l].slot[e] = None;
        }
        Ok(out)
    }

    /// Takes blocks back that other buffers no longer need.
    pub(super) fn give(&mut self, blocks: Vec<Block>) -> Result<()> {
        for b in blocks {
            let share = |p: &Pool| p.arena.blocks() as f64 / p.runs as f64;
            match self.pools.iter_mut().filter(|p| p.arena.bytes() < p.most * p.bytes).min_by(|a, b| share(a).total_cmp(&share(b))) {
                Some(p) => p.arena.push(b)?,
                None => self.spare.push(b),
            }
        }
        self.pools.iter_mut().for_each(|p| drop(p.fit()));
        Ok(())
    }

    /// Saves how often each expert was used lately.
    pub(super) fn save_hot(&self, path: &std::path::Path, fingerprint: u64) -> Result<usize> {
        let mut out = format!("{HOT_MAGIC}\nfingerprint {fingerprint}\n");
        for l in &self.layers {
            out.push_str(&l.count.iter().map(|c| format!("{:.4}", c / self.worth)).collect::<Vec<_>>().join(" "));
            out.push('\n');
        }
        // A crash never leaves half a list.
        let tmp = path.with_extension("hot.tmp");
        std::fs::write(&tmp, out).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
        Ok(self.pools.iter().flat_map(|p| &p.owner).flatten().count())
    }

    /// Fills VRAM with the experts that such a list has the most uses for, and pins the next ones in RAM. Returns how many
    /// are in VRAM.
    pub(super) fn load_hot(&mut self, card: &Card, path: &std::path::Path, fingerprint: u64) -> Result<usize> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut lines = text.lines();
        ensure!(lines.next() == Some(HOT_MAGIC), "{} is not a list of experts", path.display());
        ensure!(lines.next() == Some(format!("fingerprint {fingerprint}").as_str()), "{} was saved for another model file", path.display());
        let counts: Vec<Vec<f64>> = lines.map(|l| l.split(' ').map(str::parse).collect()).collect::<std::result::Result<_, _>>().with_context(|| format!("a count in {}", path.display()))?;
        let fits = counts.len() == self.layers.len() && counts.iter().zip(&self.layers).all(|(c, l)| c.len() == l.count.len() && c.iter().all(|c| c.is_finite() && *c >= 0.0));
        ensure!(fits, "{} has counts for another model", path.display());
        for (l, c) in self.layers.iter_mut().zip(counts) {
            l.count = c.iter().map(|c| c * self.worth).collect();
        }
        let mut order: Vec<(usize, usize)> = self.layers.iter().enumerate().flat_map(|(i, l)| (0..l.count.len()).map(move |e| (i, e))).filter(|&(i, e)| self.layers[i].count[e] > 0.0 && self.layers[i].slot[e].is_none()).collect();
        order.sort_by(|a, b| self.layers[b.0].count[b.1].total_cmp(&self.layers[a.0].count[a.1]));
        // The disk is fastest with many reads at once.
        let room: usize = self.pools.iter().map(|p| p.arena.bytes()).sum::<usize>() + self.unpinned as usize;
        let mut asked = 0;
        for &(layer, e) in &order {
            let l = &self.layers[layer];
            asked += l.bytes();
            if asked > room {
                break;
            }
            [&l.gate_up, &l.down].iter().for_each(|s| self.file.prefetch(s.offset + e * s.per, s.per));
        }
        let mut loaded = 0;
        for (layer, e) in order {
            let p = self.layers[layer].pool;
            let Some(slot) = self.pools[p].owner.iter().position(Option::is_none) else {
                self.pin(layer, e)?;
                continue;
            };
            self.place(card, layer, e, slot)?;
            loaded += 1;
        }
        card.copies.synchronize().map_err(cuda_err("waiting for experts"))?;
        Ok(loaded)
    }

    /// Queues the copy of an expert into a slot that no kernel reads, in place of the one there.
    fn place(&mut self, card: &Card, layer: usize, e: usize, slot: usize) -> Result<()> {
        let p = self.layers[layer].pool;
        let to = self.pools[p].arena.at() + (slot * self.pools[p].bytes) as u64;
        self.copy(card, layer, e, to)?;
        let pool = &mut self.pools[p];
        pool.ready[slot] = Some(card.copies.record_event(None).map_err(cuda_err("recording an expert's copy"))?);
        if let Some((l, old)) = pool.owner[slot].replace((layer, e)) {
            self.layers[l].slot[old] = None;
        }
        self.layers[layer].slot[e] = Some(slot);
        Ok(())
    }

    /// Counts tokens that went through the whole model.
    pub(super) fn passed(&mut self, tokens: usize) {
        self.worth *= DECAY.powi(-(tokens.min(64) as i32));
        if self.worth > 1e100 {
            self.layers.iter_mut().flat_map(|l| &mut l.count).for_each(|c| *c /= self.worth);
            self.worth = 1.0;
        }
        self.lack_worth *= LACK_DECAY.powi(-(tokens.min(64) as i32));
        if self.lack_worth > 1e100 {
            self.layers.iter_mut().flat_map(|l| &mut l.lacked).for_each(|c| *c /= self.lack_worth);
            self.lack_worth = 1.0;
        }
    }

    /// Who uses each expert, from the router's scores.
    fn route(&self, layer: usize, scores: &[f32], n: usize) -> Result<Vec<(usize, Users)>> {
        let bias = &self.layers[layer].bias;
        let mut users = vec![vec![]; bias.len()];
        for (t, s) in scores.chunks_exact(bias.len()).enumerate() {
            let p: Vec<f32> = s.iter().map(|&v| sigmoid(v)).collect();
            ensure!(p.iter().all(|v| v.is_finite()), "the expert choice has NaN or infinity");
            let mut top: Vec<usize> = (0..p.len()).collect();
            let by = |a: &usize, b: &usize| (p[*b] + bias[*b]).total_cmp(&(p[*a] + bias[*a])).then(a.cmp(b));
            top.select_nth_unstable_by(self.used - 1, by);
            top.truncate(self.used);
            let sum: f32 = top.iter().map(|&e| p[e]).sum::<f32>() + 1e-20;
            top.iter().for_each(|&e| users[e].push((t, p[e] / sum * self.weight)));
        }
        ensure!(users.iter().map(Vec::len).sum::<usize>() == n * self.used, "the router gave {} scores for {n} tokens", scores.len());
        Ok(users.into_iter().enumerate().filter(|(_, u)| !u.is_empty()).collect())
    }

    /// The experts' summed output for `n` rows of h. `next` is the next layer with its router's scores for the same rows, to
    /// foresee which experts it needs.
    pub(super) fn run(&mut self, card: &Card, layer: usize, h: &CudaSlice<f32>, scores: &CudaSlice<f32>, next: Option<(usize, &CudaSlice<f32>)>, n: usize) -> Result<CudaSlice<f32>> {
        let few = n < ALL_FROM;
        if few {
            // Queued before the wait for the scores, so that it adds none.
            // SAFETY: both sides hold n rows. The copy is done before the scores, which come after it, so before anyone reads.
            unsafe {
                let (to, _) = self.inputs.stream_synced_mut_slice(&card.stream);
                cudarc::driver::result::memcpy_dtoh_async(&mut to[..n * self.hidden], card.at(h), card.stream.cu_stream()).map_err(cuda_err("queueing a copy to RAM"))?;
            }
        }
        if let Some((l, s)) = next {
            let len = n * self.layers[l].bias.len();
            // SAFETY: as above, with a row of scores for each token.
            unsafe {
                let (to, _) = self.foreseen.stream_synced_mut_slice(&card.stream);
                cudarc::driver::result::memcpy_dtoh_async(&mut to[..len], card.at(s), card.stream.cu_stream()).map_err(cuda_err("queueing a copy to RAM"))?;
            }
        }
        let users = if few {
            self.wait_for_scores(card, layer, scores, n)?;
            self.route(layer, &self.scores.as_slice().map_err(cuda_err("reading the scores"))?[..n * self.layers[layer].bias.len()], n)?
        } else {
            self.route(layer, &card.fetch(scores)?, n)?
        };
        card.lap("expert choice")?;
        let share = 64.0f64.min(n as f64) / n as f64;
        let l = &mut self.layers[layer];
        users.iter().for_each(|(e, u)| l.count[*e] += self.worth * share * u.len() as f64);

        let out = card.zeros::<f32>(n * self.hidden, "expert sums")?;
        let l = &self.layers[layer];
        let pool = &self.pools[l.pool];
        let base = pool.arena.at();
        let (held, missing): (Vec<_>, Vec<_>) = users.into_iter().partition(|(e, _)| l.slot[*e].is_some());
        let early = self.early.take().filter(|(l, _)| *l == layer).map_or(vec![], |(_, e)| e);
        let count = |v: &[(usize, Users)]| v.iter().map(|(_, u)| u.len() as u64).sum::<u64>();
        (self.hits, self.missed) = (self.hits + count(&held), self.missed + count(&missing));
        if few {
            missing.iter().for_each(|(e, u)| self.layers[layer].lacked[*e] += self.lack_worth * u.len() as f64);
        }
        let l = &self.layers[layer];
        let mut at = vec![];
        for (e, u) in &held {
            let slot = l.slot[*e].context("the expert left VRAM")?;
            if let Some(ready) = pool.ready[slot].as_ref().filter(|r| !r.is_complete()) {
                card.stream.wait(ready).map_err(cuda_err("waiting for an expert"))?;
            }
            at.push((*e, base + (slot * pool.bytes) as u64, &u[..]));
        }
        // Experts that were foreseen and are here already run with these, the others when they arrive.
        let (foreseen, missing): (Vec<_>, Vec<_>) = missing.into_iter().partition(|(e, _)| early.iter().any(|f| f.expert == *e));
        let mut late = vec![];
        for (e, u) in &foreseen {
            let f = early.iter().find(|f| f.expert == *e).context("a foreseen expert is gone")?;
            if f.ready.is_complete() { &mut at } else { &mut late }.push((*e, f.at, &u[..]));
        }
        self.launch(card, layer, h, &out, &at, n)?;
        for (e, ..) in &late {
            let f = early.iter().find(|f| f.expert == *e).context("a foreseen expert is gone")?;
            card.stream.wait(&f.ready).map_err(cuda_err("waiting for a foreseen expert"))?;
        }
        if !late.is_empty() {
            self.launch(card, layer, h, &out, &late, n)?;
        }
        if !at.is_empty() || !late.is_empty() {
            self.read = Some(card.stream.record_event(None).map_err(cuda_err("recording the expert kernels"))?);
        }
        card.lap("experts in VRAM")?;
        // With few tokens, the card copies some of the pinned experts while the CPU computes the others.
        let (mut copied, mut computed) = (missing, vec![]);
        if few {
            let l = &self.layers[layer];
            copied.sort_by(|(a, u), (b, v)| l.pinned[*b].cmp(&l.pinned[*a]).then(v.len().cmp(&u.len())).then(l.count[*b].total_cmp(&l.count[*a])));
            let can: Vec<usize> = copied.iter().filter(|(e, _)| l.pinned[*e]).map(|(_, u)| u.len()).collect();
            let all = copied.iter().map(|(_, u)| u.len()).sum();
            computed = copied.split_off(how_many(&can, all, self.cpu_ms, self.copy_ms).min(ROUND));
        }
        // Everything queued before the router's scores has run, so the card reads no slot but those of `held`.
        let mut busy: Vec<usize> = held.iter().map(|(e, _)| *e).collect();
        self.useful += foreseen.len() as u64;
        for (e, _) in &foreseen {
            let from = early.iter().find(|f| f.expert == *e).context("a foreseen expert is gone")?.at;
            if self.stay(card, layer, *e, from, &busy)? {
                busy.push(*e);
            }
        }
        for (e, _) in copied.iter().filter(|_| few) {
            let stays = self.weakest(layer, &busy).filter(|&(_, least)| self.layers[layer].count[*e] >= least);
            if let Some((slot, _)) = stays {
                self.place(card, layer, *e, slot)?;
                self.loads += 1;
                busy.push(*e);
            }
        }
        self.pass_through(card, layer, h, &out, &copied, n)?;
        if let Some((l, _)) = next {
            self.look_ahead(card, l, n)?;
        }
        if !computed.is_empty() {
            let l = &self.layers[layer];
            let work: Vec<Work> = computed.iter().map(|(e, u)| Work { gate_up: l.gate_up.matrix(*e), down: l.down.matrix(*e), users: u.clone() }).collect();
            let h = &self.inputs.as_slice().map_err(cuda_err("reading expert inputs"))?[..n * self.hidden];
            let mut sums = vec![0.0; n * self.hidden];
            let t = Instant::now();
            inkling_cpu::experts(&work, h, self.hidden, self.ff, self.caps, &mut sums)?;
            let ms = t.elapsed().as_secs_f32() * 1e3 / work.iter().map(|w| w.users.len()).sum::<usize>() as f32;
            // Reading from the disk says nothing about the next call.
            self.cpu_ms += (ms.min(2.0 * self.cpu_ms) - self.cpu_ms) * 0.02;
            let sums = card.send(&sums)?;
            // SAFETY: both hold n rows.
            unsafe { card.run("add_to", (sums.len().div_ceil(256), 1, 1), &[At(card.at(&sums)), At(card.at(&out)), I(sums.len() as i32)]) }?;
        }
        let missing: Vec<usize> = foreseen.iter().chain(&copied).chain(&computed).map(|m| m.0).filter(|&e| self.layers[layer].slot[e].is_none()).collect();
        card.lap("missing experts")?;
        self.keep(card, layer, missing)?;
        card.lap("loading experts")?;
        Ok(out)
    }

    /// Makes room to pin an expert, if another was missing much less often.
    fn unpin_for(&mut self, card: &Card, layer: usize, e: usize) -> Result<()> {
        let bytes = self.layers[layer].bytes();
        if self.unpinned >= bytes as u64 {
            return Ok(());
        }
        let most = self.layers[layer].lacked[e] - PIN_MARGIN * self.lack_worth;
        let rare = self.layers.iter().enumerate().filter(|(_, l)| l.bytes() >= bytes).flat_map(|(i, l)| (0..l.pinned.len()).filter(|&o| l.pinned[o] && l.lacked[o] <= most).map(move |o| (i, o)));
        let Some((i, old)) = rare.min_by(|a, b| self.layers[a.0].lacked[a.1].total_cmp(&self.layers[b.0].lacked[b.1])) else { return Ok(()) };
        // A copy may still read its pages.
        card.copies.synchronize().map_err(cuda_err("waiting for copies"))?;
        let l = &mut self.layers[i];
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        unpin(l.gate_up.of(old)).and(unpin(l.down.of(old)))?;
        l.pinned[old] = false;
        self.unpinned += l.bytes() as u64;
        Ok(())
    }

    /// Keeps an expert that was copied ahead in VRAM, if it was used as often as the one it replaces.
    fn stay(&mut self, card: &Card, layer: usize, e: usize, from: u64, busy: &[usize]) -> Result<bool> {
        let Some((slot, _)) = self.weakest(layer, busy).filter(|&(_, least)| self.layers[layer].count[e] >= least) else { return Ok(false) };
        let pool = &mut self.pools[self.layers[layer].pool];
        if let Some(ready) = pool.ready[slot].as_ref().filter(|r| !r.is_complete()) {
            card.stream.wait(ready).map_err(cuda_err("waiting for an expert"))?;
        }
        // SAFETY: both hold an expert of this size. The kernels that read the slot came before this on the same stream.
        unsafe { sys::cuMemcpyDtoDAsync_v2(pool.arena.at() + (slot * pool.bytes) as u64, from, pool.bytes, card.stream.cu_stream()) }.result().map_err(cuda_err("keeping an expert"))?;
        pool.ready[slot] = Some(card.stream.record_event(None).map_err(cuda_err("recording an expert's copy"))?);
        if let Some((l, old)) = pool.owner[slot].replace((layer, e)) {
            self.layers[l].slot[old] = None;
        }
        self.layers[layer].slot[e] = Some(slot);
        self.read = Some(card.stream.record_event(None).map_err(cuda_err("recording an expert's copy"))?);
        self.loads += 1;
        Ok(true)
    }

    /// Starts to copy pinned experts that `layer`, the next one, will probably use.
    fn look_ahead(&mut self, card: &Card, layer: usize, n: usize) -> Result<()> {
        let l = &self.layers[layer];
        let mut likely = self.route(layer, &self.foreseen.as_slice().map_err(cuda_err("reading the next scores"))?[..n * l.bias.len()], n)?;
        likely.retain(|(e, _)| l.slot[*e].is_none());
        let weight = |u: &Users| u.iter().map(|u| u.1).sum::<f32>();
        likely.sort_by(|(_, a), (_, b)| weight(b).total_cmp(&weight(a)));
        let (likely, mut rest): (Vec<_>, Vec<_>) = likely.into_iter().partition(|(e, _)| l.pinned[*e]);
        rest.reverse();
        self.likely = rest.into_iter().map(|(e, _)| e).collect();
        // The kernels of the layer before, which read this one, are done: its scores came after them.
        self.ahead.swap(0, 1);
        self.early = Some((layer, vec![]));
        likely.into_iter().take(AHEAD).try_for_each(|(e, _)| self.send_early(card, layer, e))
    }

    /// Queues the copy of an expert into the room for the next layer, if there is any left.
    fn send_early(&mut self, card: &Card, layer: usize, e: usize) -> Result<()> {
        let sent = self.early.as_ref().map_or(0, |(_, all)| all.len());
        if sent < AHEAD {
            let at = card.at(&self.ahead[0]) + (sent * self.layers[layer].bytes()) as u64;
            self.copy(card, layer, e, at)?;
            let ready = card.copies.record_event(None).map_err(cuda_err("recording an expert's copy"))?;
            if let Some((_, all)) = &mut self.early {
                all.push(Early { expert: e, at, ready });
                self.sent += 1;
            }
        }
        Ok(())
    }

    /// Copies a few tokens' scores to RAM. While the card still works on what comes before them, the CPU brings experts that
    /// this layer will probably use.
    fn wait_for_scores(&mut self, card: &Card, layer: usize, scores: &CudaSlice<f32>, n: usize) -> Result<()> {
        let len = n * self.layers[layer].bias.len();
        // SAFETY: both sides hold a row of scores for each token, and the copy is done before anyone reads or leaves.
        unsafe {
            let (to, _) = self.scores.stream_synced_mut_slice(&card.stream);
            cudarc::driver::result::memcpy_dtoh_async(&mut to[..len], card.at(scores), card.stream.cu_stream()).map_err(cuda_err("queueing a copy to RAM"))?;
        }
        let done = card.stream.record_event(None).map_err(cuda_err("recording the scores"))?;
        let mut likely = std::mem::take(&mut self.likely);
        if self.early.as_ref().is_some_and(|(l, _)| *l == layer) {
            while !done.is_complete() {
                let Some(e) = likely.pop() else { break };
                self.send_early(card, layer, e)?;
            }
        }
        done.synchronize().map_err(cuda_err("waiting for the scores"))
    }

    /// Pins an expert's pages, if there is room for more.
    fn pin(&mut self, layer: usize, e: usize) -> Result<()> {
        let l = &mut self.layers[layer];
        let bytes = l.bytes() as u64;
        if l.pinned[e] || self.unpinned < bytes {
            return Ok(());
        }
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        for (i, d) in [l.gate_up.of(e), l.down.of(e)].into_iter().enumerate() {
            // SAFETY: the bytes lie in the file's mapping, which is never unmapped. Read-only, as the mapping is.
            let done = unsafe { sys::cuMemHostRegister_v2(d.as_ptr() as *mut _, d.len(), sys::CU_MEMHOSTREGISTER_READ_ONLY) };
            if done != sys::CUresult::CUDA_SUCCESS {
                eprintln!("[experts: pinning one in RAM failed ({done:?}); no more are pinned]");
                self.unpinned = 0;
                return if i == 1 { unpin(l.gate_up.of(e)) } else { Ok(()) };
            }
        }
        l.pinned[e] = true;
        self.unpinned -= bytes;
        Ok(())
    }

    /// Copies missing experts to the card for this call only, and runs them there.
    fn pass_through(&mut self, card: &Card, layer: usize, h: &CudaSlice<f32>, out: &CudaSlice<f32>, missing: &[(usize, Users)], n: usize) -> Result<()> {
        let mut done: [Option<CudaEvent>; 2] = [None, None];
        if n >= ALL_FROM {
            missing.iter().try_for_each(|(e, _)| self.pin(layer, *e))?;
        }
        let bytes = self.layers[layer].bytes();
        let pool_at = self.pools[self.layers[layer].pool].arena.at();
        for (i, round) in missing.chunks(ROUND).enumerate() {
            let l = &self.layers[layer];
            for (e, _) in missing.chunks(ROUND).nth(i + 1).unwrap_or(&[]) {
                [&l.gate_up, &l.down].iter().for_each(|s| self.file.prefetch(s.offset + e * s.per, s.per));
            }
            let base = card.at(&self.ring[i % 2]);
            if let Some(d) = &done[i % 2] {
                card.copies.wait(d).map_err(cuda_err("waiting for a round of experts"))?;
            }
            let mut at = vec![];
            for (j, (e, users)) in round.iter().enumerate() {
                let to = match self.layers[layer].slot[*e] {
                    // Its copy into VRAM is queued already.
                    Some(slot) => pool_at + (slot * bytes) as u64,
                    None => {
                        let to = base + (j * bytes) as u64;
                        self.copy(card, layer, *e, to)?;
                        to
                    }
                };
                at.push((*e, to, &users[..]));
            }
            self.copied += round.len() as u64;
            let ready = card.copies.record_event(None).map_err(cuda_err("recording a round of experts"))?;
            card.stream.wait(&ready).map_err(cuda_err("waiting for a round of experts"))?;
            self.launch(card, layer, h, out, &at, n)?;
            done[i % 2] = Some(card.stream.record_event(None).map_err(cuda_err("recording the expert kernels"))?);
        }
        // The next layer writes to the ring again.
        if let Some(d) = done.into_iter().flatten().last() {
            card.copies.wait(&d).map_err(cuda_err("waiting for a round of experts"))?;
            self.read = Some(d);
        }
        Ok(())
    }

    /// Queues the copy of an expert to VRAM.
    fn copy(&mut self, card: &Card, layer: usize, e: usize, to: u64) -> Result<()> {
        use rayon::prelude::*;
        let l = &self.layers[layer];
        let (at, bytes) = (l.down_at(), l.bytes());
        card.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        if l.pinned[e] {
            for (d, to) in [(l.gate_up.of(e), to), (l.down.of(e), to + at as u64)] {
                // SAFETY: the pinned pages stay where they are, and the slot has room for both parts.
                unsafe { sys::cuMemcpyHtoDAsync_v2(to, d.as_ptr().cast(), d.len(), card.copies.cu_stream()) }.result().map_err(cuda_err("copying an expert"))?;
            }
            return Ok(());
        }
        let (buffer, done) = &mut self.staging[self.next];
        self.next = (self.next + 1) % STAGING;
        if let Some(d) = done.take() {
            d.synchronize().map_err(cuda_err("waiting for pinned RAM"))?;
        }
        let host = &mut buffer.as_mut_slice().map_err(cuda_err("writing to pinned RAM"))?[..bytes];
        let (a, b) = host.split_at_mut(at);
        const PIECE: usize = 256 * 1024;
        let pieces: Vec<_> = a.chunks_mut(PIECE).zip(l.gate_up.of(e).chunks(PIECE)).chain(b.chunks_mut(PIECE).zip(l.down.of(e).chunks(PIECE))).collect();
        pieces.into_par_iter().for_each(|(d, s)| d[..s.len()].copy_from_slice(s));
        // SAFETY: both sides hold `bytes` bytes, and the next user of the buffer waits for this copy.
        unsafe { sys::cuMemcpyHtoDAsync_v2(to, host.as_ptr().cast(), bytes, card.copies.cu_stream()) }.result().map_err(cuda_err("copying an expert"))?;
        *done = Some(card.copies.record_event(None).map_err(cuda_err("recording an expert's copy"))?);
        Ok(())
    }

    /// Runs experts, given with their address and users, and adds their outputs to `out`.
    fn launch(&self, card: &Card, layer: usize, h: &CudaSlice<f32>, out: &CudaSlice<f32>, experts: &[(usize, u64, &[(usize, f32)])], n: usize) -> Result<()> {
        let l = &self.layers[layer];
        if n >= ALL_FROM && self.hidden.is_multiple_of(64) && self.ff.is_multiple_of(64) {
            return self.launch_many(card, l, h, out, experts, n);
        }
        for from in (0..n).step_by(ALL_FROM) {
            let n = ALL_FROM.min(n - from);
            let mut jobs = vec![];
            for (e, at, users) in experts {
                let users: Vec<_> = users.iter().filter(|u| (from..from + n).contains(&u.0)).map(|u| (u.0 - from, u.1)).collect();
                l.jobs(*e, *at, &users, &mut jobs);
            }
            let skip = (from * self.hidden * 4) as u64;
            self.launch_few(card, l, card.at(h) + skip, card.at(out) + skip, &jobs, n)?;
        }
        Ok(())
    }

    /// Runs jobs for up to ALL_FROM tokens, with inputs at `h` and results added to `out`.
    fn launch_few(&self, card: &Card, l: &Layer, h: u64, out: u64, jobs: &[Job], n: usize) -> Result<()> {
        for jobs in jobs.chunks(JOBS) {
            let (mid, y) = (card.room(jobs.len() * 4 * self.ff)?, card.room(jobs.len() * 4 * self.hidden)?);
            let mut few = Few { jobs: [Job::default(); JOBS], order: [0; 4 * JOBS], start: [0; ALL_FROM + 1] };
            few.jobs[..jobs.len()].copy_from_slice(jobs);
            let mut rows = 0;
            for t in 0..n {
                for (j, job) in jobs.iter().enumerate() {
                    for u in (0..job.n as usize).filter(|&u| job.token[u] as usize == t) {
                        few.order[rows] = (j * 4 + u) as i32;
                        rows += 1;
                    }
                }
                few.start[t + 1] = rows as i32;
            }
            let few = card.send(std::slice::from_ref(&few))?;
            let (order, start) = (card.at(&few) + std::mem::offset_of!(Few, order) as u64, card.at(&few) + std::mem::offset_of!(Few, start) as u64);
            let (few, mid_at, y_at) = (At(card.at(&few)), At(card.at(&mid)), At(card.at(&y)));
            // SAFETY: the jobs hold the addresses of whole matrices in the layer's formats and rows of h; mid and y have a
            // row for each job's 4 tokens; order names rows of y, and start its bounds for each row of out.
            unsafe {
                card.run(l.gate_up.kernel("up"), (self.ff.div_ceil(8), jobs.len(), 1), &[few, At(h), mid_at, F(self.caps.gate), F(self.caps.up)])?;
                card.run(l.down.kernel("down"), (self.hidden.div_ceil(8), jobs.len(), 1), &[few, mid_at, y_at])?;
                card.run("gather", (self.hidden.div_ceil(256), n, 1), &[y_at, At(order), At(start), At(out), At(0)])?;
            }
        }
        Ok(())
    }

    /// `launch` on the tensor cores.
    fn launch_many(&self, card: &Card, l: &Layer, h: &CudaSlice<f32>, out: &CudaSlice<f32>, experts: &[(usize, u64, &[(usize, f32)])], n: usize) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let inputs = card.halves(card.at(h), n, self.hidden)?;
        // Pieces of experts that together have up to ROWS users.
        let mut rounds: Vec<Vec<(usize, u64, &[(usize, f32)])>> = vec![];
        let mut room = 0;
        for &(e, at, mut users) in experts {
            while !users.is_empty() {
                if room == 0 {
                    rounds.push(vec![]);
                    room = ROWS;
                }
                let (now, rest) = users.split_at(room.min(users.len()));
                if let Some(r) = rounds.last_mut() {
                    r.push((e, at, now));
                }
                room -= now.len();
                users = rest;
            }
        }
        let ((up_kernel, up_by), (down_kernel, down_by)) = (l.gate_up.gemm(), l.down.gemm());
        let (up_bytes, down_bytes) = (row_bytes(l.gate_up.ty, self.hidden)?, row_bytes(l.down.ty, self.ff)?);
        for round in rounds {
            let all: Vec<(usize, usize, f32)> = round.iter().flat_map(|(e, _, u)| u.iter().map(|&(t, w)| (*e, t, w))).collect();
            let rows = all.len();
            let tokens = card.send(&all.iter().map(|a| a.1 as i32).collect::<Vec<_>>())?;
            let scales = card.send(&all.iter().map(|a| l.gate_up.scales[a.0] * up_by).collect::<Vec<_>>())?;
            let weights = card.send(&all.iter().map(|a| l.down.scales[a.0] * a.2 * down_by).collect::<Vec<_>>())?;
            let mut of = vec![vec![]; n];
            all.iter().enumerate().for_each(|(r, a)| of[a.1].push(r as i32));
            let mut start = vec![0i32];
            of.iter().for_each(|r| start.push(start[start.len() - 1] + r.len() as i32));
            let (order, start) = (card.send(&of.concat())?, card.send(&start)?);
            let (both, mid, y) = (card.room(rows * 2 * self.ff)?, card.room(rows * self.ff)?, card.room(rows * self.hidden)?);
            let products = |up: bool| {
                let (rows, row_bytes, skip, y) = if up { (2 * self.ff, up_bytes, 0, card.at(&both)) } else { (self.hidden, down_bytes, l.down_at(), card.at(&y)) };
                let mut first = 0;
                let one = |(_, at, u): &(usize, u64, &[(usize, f32)])| {
                    let from = first as u64 * 4;
                    first += u.len();
                    // The second matrix reads its own rows of `mid`, by number too.
                    Product { w: at + skip as u64, rows, row_bytes, tokens: from, n: u.len(), y: y + from * rows as u64 }
                };
                round.iter().map(one).collect::<Vec<_>>()
            };
            let numbers = card.send(&(0..rows as i32).collect::<Vec<_>>())?;
            let named = |mut p: Vec<Product>, list: u64| {
                p.iter_mut().for_each(|p| p.tokens += list);
                p
            };
            // SAFETY: the experts are whole matrices in the layer's formats; `tokens` names rows of h and `numbers` rows of
            // mid; both, mid and y have a row for each user; order names rows of y, and start its bounds for each token.
            unsafe {
                card.gemm(up_kernel, &inputs, &named(products(true), card.at(&tokens)))?;
                card.run("expert_act", (self.ff.div_ceil(256), rows, 1), &[At(card.at(&both)), At(card.at(&scales)), At(card.at(&mid)), F(self.caps.gate), F(self.caps.up)])?;
                let mids = card.halves(card.at(&mid), rows, self.ff)?;
                card.gemm(down_kernel, &mids, &named(products(false), card.at(&numbers)))?;
                card.run("gather", (self.hidden.div_ceil(256), n, 1), &[At(card.at(&y)), At(card.at(&order)), At(card.at(&start)), At(card.at(out)), At(card.at(&weights))])?;
            }
        }
        Ok(())
    }

    /// The slot for a layer's next expert, and how often the one there was used: below 0 for an empty slot. Experts of the
    /// layer in `busy` stay.
    fn weakest(&self, layer: usize, busy: &[usize]) -> Option<(usize, f64)> {
        let used = |o: &Option<(usize, usize)>| match *o {
            Some((l, e)) if l == layer && busy.contains(&e) => f64::INFINITY,
            Some((l, e)) => self.layers[l].count[e],
            None => -1.0,
        };
        self.pools[self.layers[layer].pool].owner.iter().map(used).enumerate().min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Pins missed experts, and brings the most used of them into VRAM.
    fn keep(&mut self, card: &Card, layer: usize, mut missed: Vec<usize>) -> Result<()> {
        missed.sort_by(|&a, &b| self.layers[layer].count[b].total_cmp(&self.layers[layer].count[a]));
        let new: Vec<usize> = missed.iter().copied().filter(|&e| !self.layers[layer].pinned[e]).take(PINS).collect();
        for e in new {
            self.unpin_for(card, layer, e)?;
            self.pin(layer, e)?;
        }
        let mut swaps = SWAPS;
        for &e in missed.iter().take(FILLS) {
            let Some((slot, least)) = self.weakest(layer, &[]) else { break };
            if least >= 0.0 {
                if swaps == 0 || self.layers[layer].count[e] < least + MARGIN * self.worth {
                    break;
                }
                swaps -= 1;
            }
            // The slot may still be read.
            if let Some(read) = &self.read {
                card.copies.wait(read).map_err(cuda_err("waiting for the expert kernels"))?;
            }
            self.place(card, layer, e, slot)?;
            self.loads += 1;
        }
        Ok(())
    }
}

impl Layer {
    /// Jobs for the users of expert `e`, whose matrices are at `at`.
    fn jobs(&self, e: usize, at: u64, users: &[(usize, f32)], jobs: &mut Vec<Job>) {
        for u in users.chunks(4) {
            let mut j = Job { gate_up: at, down: at + self.down_at() as u64, gate_up_scale: self.gate_up.scales[e], down_scale: self.down.scales[e], n: u.len() as i32, ..Default::default() };
            u.iter().enumerate().for_each(|(i, &(t, w))| (j.token[i], j.weight[i]) = (t as i32, w));
            jobs.push(j);
        }
    }
}

fn unpin(d: &'static [u8]) -> Result<()> {
    // SAFETY: pinned by `pin` with this address, and no copy uses it any more.
    unsafe { sys::cuMemHostUnregister(d.as_ptr() as *mut _) }.result().map_err(cuda_err("unpinning an expert"))
}

impl Drop for Experts {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_err() || self.ctx.synchronize().is_err() {
            return;
        }
        for l in &self.layers {
            for e in (0..l.pinned.len()).filter(|&e| l.pinned[e]) {
                let _ = unpin(l.gate_up.of(e)).and(unpin(l.down.of(e)));
            }
        }
    }
}
