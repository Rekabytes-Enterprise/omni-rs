//! Guessing ahead for Inkling 2, with the file that its maker trained for that (`mtp.safetensors`).
//!
//! Three small layers look back on states that the model had at earlier tokens, and work on SLOTS positions at once: the
//! next token to run, and the empty places after it. A recurrent step then turns each place into a guess, which depends on
//! the guess before it.
//!
//! The layers' keys and values of earlier tokens are caches like those of the visits, and come after them in `memory`.
//! States of new tokens wait in `unread` until a guess needs them, so tokens that are taken back never get there.

use rayon::prelude::*;

use super::*;
use crate::ops::quantize_q8_0;

/// Visits whose results the official file reads. It also reads the model's last state.
pub const READS: [usize; 3] = [4, 22, 40];
/// Positions of a run: the next token, and one for each guess that is possible.
const SLOTS: usize = 8;
/// Tokens that each layer looks back on. The second one was made for the whole text, but this much is as good.
const WINDOWS: [usize; 3] = [1024, 2048, 1024];
const MOST_BACK: usize = 2048;
/// VRAM for the states that a pass over many tokens leaves.
pub(super) const SCRATCH: u64 = 120_000_000;
/// Tokens whose states may wait. Those of a long text take 75 MB.
const MOST_UNREAD: usize = 32;
/// Speed of the slowest turn of a head, as the file was trained.
const TURN_BASE: f32 = 1e6;
/// Most inputs of `guess_heads` (MOST_TURNS in the kernels), and its blocks when it looks for the best score.
const MOST_TURNS: usize = 6;
const BEST_BLOCKS: usize = 64;
/// The recurrent step's own vector for each token. It stays in the file, as a guess needs one row.
const WORDS: &str = "markov_head.markov_w1.weight";

pub(super) struct Guesser {
    file: &'static Safetensors,
    reads: [usize; 3],
    /// Shape of WORDS.
    words: [usize; 2],
    /// Shares of the 4 states, for each layer and for the recurrent step.
    shares: CudaSlice<f32>,
    /// How fast the pairs of a head turn with the position.
    speed: CudaSlice<f32>,
    /// Input of the first layer. The first row is the next token's.
    slots: CudaSlice<f32>,
    pub(super) unread: Vec<Unread>,
}

/// States of the tokens at `pos..pos + n`: the results of the visits in `reads`, and the last state.
pub(super) struct Unread {
    pub(super) pos: usize,
    pub(super) n: usize,
    pub(super) states: [Hidden; 4],
}

/// Collects them during a pass.
pub(super) struct Reads {
    visits: [usize; 3],
    states: Vec<Hidden>,
    /// Tokens of the group that are too far back for any guess.
    pub(super) skip: usize,
    n: usize,
}

impl Reads {
    pub(super) fn see(&mut self, card: &Card, visit: usize, x: &Hidden) -> Result<()> {
        if !self.visits.contains(&visit) {
            return Ok(());
        }
        // A copy of the rest, so that the whole state can go.
        let kept = if self.skip == 0 {
            x.clone()
        } else {
            let from = x.len() / self.n * self.skip;
            let mut some = card.room(x.len() - from)?;
            card.stream.memcpy_dtod(&x.slice(from..), &mut some).map_err(cuda_err("keeping a state"))?;
            Arc::new(some)
        };
        self.states.push(kept);
        Ok(())
    }
}

#[repr(C)]
#[derive(Default)]
pub(super) struct Turns {
    x: [u64; MOST_TURNS],
    w: [u64; MOST_TURNS],
    cache: [u64; MOST_TURNS],
    heads: [i32; MOST_TURNS],
    room: [i32; MOST_TURNS],
}
// SAFETY: plain numbers in C layout, the same as the kernels' struct.
unsafe impl DeviceRepr for Turns {}

/// One input of `guess_heads`: its address, the norm's name if it has one, the heads, and the cache's address and rows if
/// the result goes there.
type Head<'a> = (u64, Option<String>, usize, Option<(u64, usize)>);

fn name(s: &str) -> String {
    format!("mtp.{s}")
}

impl Guesser {
    /// Puts the file's weights in `tensors`, named with `mtp.`, and its caches at the end of `memory`.
    pub(super) fn new(card: &Card, cfg: &ModelConfig, file: &'static Safetensors, reads: [usize; 3], visits: usize, tensors: &mut HashMap<String, Tensor>, memory: &mut Vec<Memory>) -> Result<Self> {
        ensure!(reads.is_sorted() && reads[2] < visits, "it reads visits {reads:?}, the model has {visits}");
        ensure!(cfg.hidden.is_multiple_of(32) && cfg.head_dim.is_multiple_of(2) && cfg.head_dim <= 256, "it doesn't fit a model with {} values and heads of {}", cfg.hidden, cfg.head_dim);
        let (hidden, q, kv) = (cfg.hidden, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
        let words = file.matrix(WORDS)?;
        let [ffn, _] = file.matrix("layers.0.mlp.up_proj.weight")?;
        let step = words[1];
        ensure!(words[0] >= cfg.vocab, "it knows {} tokens, the model {}", words[0], cfg.vocab);
        ensure!(step.is_multiple_of(32) && ffn.is_multiple_of(32) && q.is_multiple_of(32), "its sizes {step}, {ffn} and {q} aren't whole blocks of 32");

        let mut all = vec![
            ("norm.weight".to_string(), 1, hidden),
            ("markov_head.dflare_norm.weight".into(), 1, hidden),
            ("markov_head.hidden_out.weight".into(), hidden, step),
            ("markov_head.hidden_out.bias".into(), 1, hidden),
            ("markov_head.rnn_proj.weight".into(), 3 * step, 2 * (step + hidden)),
            ("markov_head.rnn_proj.bias".into(), 1, 3 * step),
        ];
        for l in 0..WINDOWS.len() {
            let sizes = [
                ("dflare_norm", 1, hidden),
                ("input_layernorm", 1, hidden),
                ("post_attention_layernorm", 1, hidden),
                ("self_attn.q_norm", 1, cfg.head_dim),
                ("self_attn.k_norm", 1, cfg.head_dim),
                ("self_attn.k_norm_ctx", 1, cfg.head_dim),
                ("self_attn.q_proj", q, hidden),
                ("self_attn.k_proj", kv, hidden),
                ("self_attn.v_proj", kv, hidden),
                ("self_attn.k_proj_ctx", kv, hidden),
                ("self_attn.v_proj_ctx", kv, hidden),
                ("self_attn.o_proj", hidden, q),
                ("mlp.gate_proj", ffn, hidden),
                ("mlp.up_proj", ffn, hidden),
                ("mlp.down_proj", hidden, ffn),
            ];
            all.extend(sizes.map(|(n, rows, cols)| (format!("layers.{l}.{n}.weight"), rows, cols)));
        }
        for (n, rows, cols) in all {
            let rounded = rows > 1;
            let v = file.values(&n, &[rows, cols][usize::from(!rounded)..])?;
            let bytes: Vec<u8> = if rounded { v.par_chunks(cols).flat_map_iter(quantize_q8_0).collect() } else { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
            tensors.insert(name(&n), Tensor { data: card.send(&bytes)?, rows, cols, rounded });
        }

        let shares = file.values("fuse_weight", &[4, 4])?;
        let shares: Vec<f32> = shares.chunks_exact(4).flat_map(|r| r.iter().map(|v| v.exp() / r.iter().map(|v| v.exp()).sum::<f32>())).collect();
        let speed: Vec<f32> = (0..cfg.head_dim / 2).map(|i| 1.0 / TURN_BASE.powf(2.0 * i as f32 / cfg.head_dim as f32)).collect();
        let slots = file.values("mask_embed", &[hidden])?.repeat(SLOTS);
        for (l, window) in WINDOWS.into_iter().enumerate() {
            let room = window + CHUNK;
            memory.push(Memory {
                row: kv,
                kv: Kept::Ring([card.zeros(room * kv, "keys")?, card.zeros(room * kv, "values")?]),
                window,
                room,
                // The first of them keeps what the recurrent step reads of the last token. The others have no use for these.
                k_conv: card.zeros(if l == 0 { hidden } else { 1 }, "the last state")?,
                v_conv: card.zeros(1, "the last state")?,
                attn_conv: card.zeros(1, "the last state")?,
                ffn_conv: card.zeros(1, "the last state")?,
                before: [card.zeros(1, "the last state")?, card.zeros(1, "the last state")?, card.zeros(1, "the last state")?, card.zeros(1, "the last state")?],
            });
        }
        Ok(Self { file, reads, words, shares: card.send(&shares)?, speed: card.send(&speed)?, slots: card.send(&slots)?, unread: vec![] })
    }
}

impl InklingGpu {
    /// What to keep of a pass over `n` tokens that `later` ones follow, if it matters for guesses.
    pub(super) fn reads(&self, n: usize, later: usize) -> Option<Reads> {
        self.guesser.as_ref().filter(|_| later < MOST_BACK).map(|g| Reads { visits: g.reads, states: vec![], skip: n.saturating_sub(MOST_BACK), n })
    }

    /// Keeps the states of the last tokens. `last` are the `rows` ones after the last norm.
    pub(super) fn keep_states(&mut self, r: Reads, last: Hidden, rows: usize) -> Result<()> {
        let n = r.n - r.skip;
        ensure!(rows == n, "{rows} last states for {n} tokens");
        let g = self.guesser.as_mut().context("nothing guesses ahead")?;
        let states = r.states.into_iter().chain([last]).collect::<Vec<_>>().try_into().map_err(|_| anyhow!("a state is missing"))?;
        g.unread.push(Unread { pos: self.pos - n, n, states });
        Ok(())
    }

    /// Reads the waiting states before a pass, if they are many.
    pub(super) fn make_room_for_states(&mut self) -> Result<()> {
        let many = self.guesser.as_ref().is_some_and(|g| g.unread.iter().map(|u| u.n).sum::<usize>() > MOST_UNREAD);
        if many { self.read_states() } else { Ok(()) }
    }

    /// Drops the states of tokens that were taken back.
    pub(super) fn drop_states(&mut self) {
        let pos = self.pos;
        if let Some(g) = &mut self.guesser {
            g.unread.retain(|u| u.pos < pos);
            g.unread.iter_mut().for_each(|u| u.n = u.n.min(pos - u.pos));
        }
    }

    pub(super) fn forget_states(&mut self) {
        if let Some(g) = &mut self.guesser {
            g.unread.clear();
        }
    }

    /// Turns the waiting states into keys and values.
    pub(super) fn read_states(&mut self) -> Result<()> {
        let Some(g) = &mut self.guesser else { return Ok(()) };
        for u in std::mem::take(&mut g.unread) {
            for from in (0..u.n).step_by(CHUNK) {
                self.read_some(&u, from, CHUNK.min(u.n - from))?;
            }
        }
        Ok(())
    }

    fn read_some(&mut self, u: &Unread, from: usize, n: usize) -> Result<()> {
        let g = self.guesser.as_ref().context("nothing guesses ahead")?;
        let (first, hidden) = (self.visits.len(), self.cfg.hidden);
        let (mut states, mut norms) = (States([0; MOST_STATES]), States([0; MOST_STATES]));
        for (i, s) in u.states.iter().enumerate() {
            states.0[i] = self.card.at(s) + self.row(from);
            norms.0[i] = self.weights(&if i < 3 { name(&format!("layers.{i}.dflare_norm.weight")) } else { name("markov_head.dflare_norm.weight") })?;
        }
        let y = self.card.room(4 * n * hidden)?;
        // SAFETY: each state holds rows up to from + n, each norm one, and y n rows for each of the 4 norms.
        unsafe { self.card.run("guess_fuse", (4, n, 1), &[Mix(&states), Mix(&norms), At(self.card.at(&g.shares)), At(self.card.at(&y)), I(n as i32), F(self.cfg.rms_eps)]) }?;
        let x = |l: usize| self.card.at(&y) + self.row(l * n);
        let names: Vec<String> = (0..3).flat_map(|l| ["k", "v"].map(|k| name(&format!("layers.{l}.self_attn.{k}_proj_ctx.weight")))).collect();
        let out = self.mul_all::<6>(std::array::from_fn(|i| (&names[i][..], x(i / 2))), n)?;
        let heads: Vec<Head> = out.iter().enumerate().map(|(i, o)| {
            let (l, m) = (i / 2, first + i / 2);
            let norm = (i % 2 == 0).then(|| name(&format!("layers.{l}.self_attn.k_norm_ctx.weight")));
            (self.card.at(o), norm, self.cfg.n_head_kv, Some((self.kv_at(m)[i % 2], self.memory[m].room)))
        }).collect();
        self.turn(&heads, u.pos + from, n)?;
        let last = (4 * n - 1) * hidden;
        self.card.stream.memcpy_dtod(&y.slice(last..last + hidden), &mut self.memory[first].k_conv).map_err(cuda_err("keeping the last state"))
    }

    /// Norms and turns `n` rows of heads from position `pos` on.
    fn turn(&self, heads: &[Head], pos: usize, n: usize) -> Result<()> {
        ensure!(heads.len() <= MOST_TURNS, "{} inputs can't be turned at once", heads.len());
        let g = self.guesser.as_ref().context("nothing guesses ahead")?;
        let mut t = Turns::default();
        for (i, (x, norm, count, cache)) in heads.iter().enumerate() {
            let (at, room) = cache.unwrap_or((0, 1));
            (t.x[i], t.w[i], t.cache[i]) = (*x, norm.as_ref().map_or(Ok(0), |n| self.weights(n))?, at);
            (t.heads[i], t.room[i]) = (*count as i32, room as i32);
        }
        let most = heads.iter().map(|h| h.2).max().unwrap_or(0);
        // SAFETY: each input holds n rows of its heads, a norm one head, and a cache `room` rows, more than n.
        unsafe { self.card.run("guess_heads", (most, n, heads.len()), &[Turn(&t), At(self.card.at(&g.speed)), I(pos as i32), F(self.cfg.rms_eps)]) }
    }

    fn add(&self, x: u64, y: &CudaSlice<f32>) -> Result<()> {
        // SAFETY: every caller's x has as many values as y.
        unsafe { self.card.run("add_to", (y.len().div_ceil(256), 1, 1), &[At(x), At(self.card.at(y)), I(y.len() as i32)]) }
    }

    /// Runs the three layers for `token` at the next position and the places after it.
    fn think(&mut self, token: u32) -> Result<CudaSlice<f32>> {
        let (hidden, pos) = (self.cfg.hidden, self.pos);
        let (nh, nkv, hd) = (self.cfg.n_head, self.cfg.n_head_kv, self.cfg.head_dim);
        let e = self.embed(&[token])?;
        let g = self.guesser.as_mut().context("nothing guesses ahead")?;
        self.card.stream.memcpy_dtod(&e, &mut g.slots.slice_mut(..hidden)).map_err(cuda_err("copying the next token"))?;
        let g = self.guesser.as_ref().context("nothing guesses ahead")?;
        let card = &self.card;
        let mut before: Option<CudaSlice<f32>> = None;
        for l in 0..WINDOWS.len() {
            let w = |s: &str| name(&format!("layers.{l}.{s}.weight"));
            let x = card.at(before.as_ref().unwrap_or(&g.slots));
            let h = self.norm(&w("input_layernorm"), x, SLOTS)?;
            let h = card.at(&h);
            let [q, k, v] = self.mul_all([(&w("self_attn.q_proj")[..], h), (&w("self_attn.k_proj"), h), (&w("self_attn.v_proj"), h)], SLOTS)?;
            // The places' own keys and values go behind the text's, and the next tokens write over them.
            let at = self.visits.len() + l;
            let (room, [ks, vs]) = (self.memory[at].room, self.kv_at(at));
            self.turn(&[(card.at(&q), Some(w("self_attn.q_norm")), nh, None), (card.at(&k), Some(w("self_attn.k_norm")), nkv, Some((ks, room))), (card.at(&v), None, nkv, Some((vs, room)))], pos, SLOTS)?;
            let (from, end) = (self.needs_from(at, pos), pos + SLOTS);
            let splits = (BUSY / (nkv * SLOTS)).clamp(1, (end - from).div_ceil(LEAST_SPLIT));
            let (parts, tops) = (card.room(splits * SLOTS * nh * hd)?, card.room(splits * SLOTS * nh * 2)?);
            let out = card.room(SLOTS * nh * hd)?;
            let (parts_at, tops_at) = (At(card.at(&parts)), At(card.at(&tops)));
            // SAFETY: the caches have room for the window and a chunk, more than the places. The parts hold every range, place
            // and head.
            unsafe {
                card.run("guess_attend", (nkv, SLOTS, splits), &[At(card.at(&q)), At(ks), At(vs), parts_at, tops_at, I(from as i32), I(end as i32), I(SLOTS as i32), I(room as i32), I(splits as i32)])?;
                card.run("attn_join", (nh, SLOTS, 1), &[parts_at, tops_at, At(0), At(0), At(card.at(&out)), I(SLOTS as i32), I(splits as i32)])?;
            }
            let y = self.mul(&w("self_attn.o_proj"), card.at(&out), SLOTS)?;
            self.add(x, &y)?;
            let h = self.norm(&w("post_attention_layernorm"), card.at(&y), SLOTS)?;
            let [gate, up] = self.mul_all([(&w("mlp.gate_proj")[..], card.at(&h)), (&w("mlp.up_proj"), card.at(&h))], SLOTS)?;
            // SAFETY: both hold the same number of values.
            unsafe { card.run("guess_act", (gate.len().div_ceil(256), 1, 1), &[At(card.at(&gate)), At(card.at(&up)), I(gate.len() as i32)]) }?;
            let z = self.mul(&w("mlp.down_proj"), card.at(&gate), SLOTS)?;
            self.add(card.at(&y), &z)?;
            before = Some(z);
        }
        self.norm(&name("norm.weight"), card.at(&before.context("no layers")?), SLOTS)
    }

    /// Guesses up to `max` tokens after `token`, the next one to run, as far as `judge` allows by the confidence in each.
    pub(super) fn draft(&mut self, token: u32, max: usize, judge: &mut dyn FnMut(f32) -> Verdict) -> Result<Vec<u32>> {
        let mut guesses = vec![];
        let max = max.min(SLOTS - 1).min(self.context.saturating_sub(self.pos + 1));
        if self.guesser.is_none() || max == 0 || self.pos == 0 {
            return Ok(guesses);
        }
        self.card.lap("between passes")?;
        self.read_states()?;
        self.card.lap("guessing: reading states")?;
        let x = self.think(token)?;
        self.card.lap("guessing: layers")?;

        let g = self.guesser.as_ref().context("nothing guesses ahead")?;
        let (card, hidden, step) = (&self.card, self.cfg.hidden, g.words[1]);
        let s = &card.stream;
        let failed = || cuda_err("copying a guess's input");
        // The recurrent state, the word before, the place and the last token's states.
        let mut input = card.zeros::<f32>(2 * (step + hidden), "a guess")?;
        s.memcpy_dtod(&self.memory[self.visits.len()].k_conv, &mut input.slice_mut(2 * step + hidden..)).map_err(failed())?;
        let mut word = token;
        while guesses.len() < max {
            let place = (guesses.len() + 1) * hidden;
            s.memcpy_htod(&g.file.row(WORDS, g.words, word as usize)?, &mut input.slice_mut(step..2 * step)).map_err(failed())?;
            s.memcpy_dtod(&x.slice(place..place + hidden), &mut input.slice_mut(2 * step..2 * step + hidden)).map_err(failed())?;
            let y = self.mul(&name("markov_head.rnn_proj.weight"), card.at(&input), 1)?;
            self.add(self.weights(&name("markov_head.rnn_proj.bias"))?, &y)?;
            let out = card.room(step)?;
            // SAFETY: y holds three times `step` values, the others at least as many.
            unsafe { card.run("guess_step", (step.div_ceil(256), 1, 1), &[At(card.at(&y)), At(card.at(&input)), At(card.at(&out)), I(step as i32)]) }?;
            let h = self.mul(&name("markov_head.hidden_out.weight"), card.at(&out), 1)?;
            self.add(self.weights(&name("markov_head.hidden_out.bias"))?, &h)?;
            self.add(card.at(&x) + self.row(guesses.len() + 1), &h)?;
            let scores = self.mul("output.weight", card.at(&h), 1)?;
            let (best, p) = self.best_guess(&scores)?;
            let verdict = judge(p);
            if verdict != Verdict::Drop {
                guesses.push(best);
            }
            if verdict != Verdict::More {
                break;
            }
            word = best;
        }
        card.lap("guessing: tokens")?;
        Ok(guesses)
    }

    /// The best token of a row of scores, and its share of the odds.
    fn best_guess(&self, scores: &CudaSlice<f32>) -> Result<(u32, f32)> {
        let best = self.card.room(3 * BEST_BLOCKS)?;
        // SAFETY: the scores are at least as many as the vocabulary, and each block leaves 3 values.
        unsafe { self.card.run("guess_best", (BEST_BLOCKS, 1, 1), &[At(self.card.at(scores)), At(self.card.at(&best)), I(self.cfg.vocab as i32), F(self.c.logit_cap)]) }?;
        let best = self.card.fetch(&best)?;
        let top = best.chunks_exact(3).fold([f32::MIN, 0.0, 0.0], |a, b| if b[0] > a[0] { [b[0], b[1], a[2] + b[2]] } else { [a[0], a[1], a[2] + b[2]] });
        let p = (top[0] - self.c.logit_cap).exp() / top[2];
        ensure!(p.is_finite(), "a guess has NaN or infinity");
        Ok((top[1].to_bits(), p))
    }
}
