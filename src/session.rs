//! A conversation: the model state, the token history, and with `--mtp` the
//! MTP block's own cache, kept in step with each other.
//!
//! Each step makes one token `t0` with the main model (greedy). A drafter may
//! then guess the tokens after it, and the main model checks `[t0, guesses...]`
//! in one batched pass:
//!
//! - **Lookup** (`--lookup N`): if the last 4 tokens appeared earlier in the
//!   conversation, guess the tokens that followed them. The guess length starts
//!   at 2, doubles after a fully accepted guess and halves after a rejection
//!   (at most N). Strong when code or text is copied from earlier on.
//! - **MTP** (`--mtp`): the model's MTP block guesses the token after t0 from
//!   (t0, the hidden state before t0), then keeps going: each guess is fed back
//!   with the MTP block's own output hidden state to guess the next, up to
//!   `--mtp-depth` tokens, stopping when its confidence falls under `--mtp-min-p`.
//!   Those chained steps leave temporary entries in the MTP cache, which are
//!   cut off again before verification.
//!
//! For Qwen4, lookup works differently: see `copy_ahead`.
//!
//! The longest run of guesses the main model agrees with is kept; the rest is
//! undone (DeltaNet states restored, KV caches cut back). The main model chooses
//! every token, so the text is the same as without drafting.
//!
//! Each drafter is adaptive: it tracks a running acceptance rate and pauses
//! when that drops below break-even, then tries again after a while.
//!
//! MTP cache rule: main position j (j >= 1) has one MTP entry, at index j - 1,
//! built from (token j, hidden state of position j - 1). Entries are queued in
//! `pending` and computed in one batch the next time a draft is needed.

use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Context, Result};

use crate::image::Patches;
use crate::model::{LayerState, Model, MtpOut, State, MAX_COPY};
use crate::pace::Pace;
use crate::persist::{R, W};
use crate::ops::{argmax, top_prob};

/// Writes one layer's host state. DeltaNet states that are all zero (the
/// GPU holds the real one) are written as their length only.
fn write_layer(w: &mut W, l: &LayerState) -> Result<()> {
    match l {
        LayerState::Attention { k, v } => {
            w.u64(0)?;
            w.slice(k)?;
            w.slice(v)
        }
        LayerState::DeltaNet { s, conv } => {
            w.u64(1)?;
            for x in [s, conv] {
                let zero = x.iter().all(|v| *v == 0.0);
                w.bool(zero)?;
                if zero {
                    w.usize(x.len())?;
                } else {
                    w.slice(x)?;
                }
            }
            Ok(())
        }
    }
}

fn read_layer(r: &mut R) -> Result<LayerState> {
    match r.u64()? {
        0 => Ok(LayerState::Attention { k: r.vec()?, v: r.vec()? }),
        1 => {
            let mut part = || -> Result<Vec<f32>> {
                if r.bool()? {
                    let n = r.usize()?;
                    ensure!(n <= 1 << 28, "a saved DeltaNet state of {n} values is too large");
                    Ok(vec![0.0; n])
                } else {
                    r.vec()
                }
            };
            let s = part()?;
            Ok(LayerState::DeltaNet { s, conv: part()? })
        }
        t => Err(anyhow!("unknown layer kind {t} in the saved chat")),
    }
}

/// Checks a loaded layer against a fresh one of this model.
fn check_layer(fresh: &LayerState, got: &LayerState) -> Result<()> {
    match (fresh, got) {
        (LayerState::Attention { .. }, LayerState::Attention { k, v }) => ensure!(k.len() == v.len(), "saved K and V differ in length"),
        (LayerState::DeltaNet { s: s0, conv: c0 }, LayerState::DeltaNet { s, conv }) => {
            ensure!(s.len() == s0.len() && conv.len() == c0.len(), "saved DeltaNet state has the wrong size")
        }
        _ => anyhow::bail!("saved layer kind doesn't match this model"),
    }
    Ok(())
}

/// How many drafts the main model agrees with, up to the first stop token, and
/// whether that was one. `best[j]` is its own choice in place of draft j.
fn accepted(drafts: &[u32], best: &[u32], stop: &[u32]) -> (usize, bool) {
    for (j, d) in drafts.iter().enumerate() {
        if best[j] != *d {
            return (j, false);
        }
        if stop.contains(d) {
            return (j + 1, true);
        }
    }
    (drafts.len(), false)
}

/// Puts `phrase` through once its first token is written: `best[i]`, the choice after
/// `toks[..=i]`, becomes the phrase's next token. `before` is the text up to `toks`.
fn keep_to(phrase: &[u32], before: &[u32], toks: &[u32], best: &mut [u32]) {
    let text = [&before[before.len().saturating_sub(phrase.len())..], toks].concat();
    for (i, b) in best.iter_mut().enumerate() {
        let read = &text[..text.len() - toks.len() + i + 1];
        if let Some(k) = (1..phrase.len()).rev().find(|&k| read.ends_with(&phrase[..k])) {
            *b = phrase[k];
        }
    }
}

/// The tokens that followed the last time the text was as it is now, up to `max`.
/// `text` ends with the token written last. Of all earlier places, this takes the one
/// where most tokens before it are the same, the latest if several are, and guesses as
/// many tokens as were the same. So a copy starts small and grows, and stops at an edit.
fn copy_ahead(text: &[u32], max: usize) -> Vec<u32> {
    let end = text.len();
    let Some(last) = text.last() else { return vec![] };
    let (mut same, mut from) = (COPY_AFTER - 1, 0);
    for at in (1..end).rev().filter(|&i| text[i - 1] == *last) {
        // A longer match must also agree this far back.
        if at <= same || text[at - 1 - same] != text[end - 1 - same] {
            continue;
        }
        let n = text[..at].iter().rev().zip(text.iter().rev()).take(MAX_COPY).take_while(|(a, b)| a == b).count();
        if n > same {
            (same, from) = (n, at);
            if n == MAX_COPY {
                break;
            }
        }
    }
    // Past the end of the text, what lies between the two places repeats.
    if from == 0 { vec![] } else { (0..same.min(max)).map(|i| text[from + i % (end - from)]).collect() }
}

/// Tokens that must be the same before `copy_ahead` guesses that a copy goes on. With
/// fewer, new code is written slower, because its short phrases repeat by chance.
const COPY_AFTER: usize = 12;

/// Shortest repeated run (in tokens) that lookup drafting acts on.
const LOOKUP_MATCH: usize = 4;
/// With MTP on, lookup drafts only while its running rate is above this
/// (otherwise MTP's cheaper one-token guess wins on average).
const LOOKUP_OVER_MTP: f64 = 0.6;
/// Tokens a paused drafter waits before trying again.
const COOLDOWN: usize = 32;
/// Weight of the newest result in the running acceptance rate.
const EMA_RATE: f64 = 0.15;

#[derive(Clone)]
struct MtpCache {
    st: LayerState,
    len: usize,
    pending: Vec<(u32, Vec<f32>)>,
}

/// Running acceptance rate and pause state for one drafter.
#[derive(Debug, Clone, Copy)]
pub struct Adapt {
    pub min_rate: f64,
    pub rate: f64,
    pub cooldown: usize,
    pub drafts: u64,
    pub proposed: u64,
    pub accepted: u64,
    pub paused_tokens: u64,
}

impl Adapt {
    fn new(min_rate: f64) -> Self {
        // Start optimistic so the drafter gets a chance to prove itself.
        Self { min_rate, rate: 1.0, cooldown: 0, drafts: 0, proposed: 0, accepted: 0, paused_tokens: 0 }
    }

    fn active(&self) -> bool {
        self.cooldown == 0
    }

    /// `sample` is this draft's success in 0..=1 (what the pause rule averages).
    fn record(&mut self, proposed: usize, accepted: usize, sample: f64) {
        self.drafts += 1;
        self.proposed += proposed as u64;
        self.accepted += accepted as u64;
        self.rate = (1.0 - EMA_RATE) * self.rate + EMA_RATE * sample;
        if self.rate < self.min_rate {
            self.cooldown = COOLDOWN;
        }
    }

    /// Called once per generated token while paused.
    fn tick(&mut self) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            self.paused_tokens += 1;
            if self.cooldown == 0 {
                // Try again from just above the threshold.
                self.rate = self.min_rate + 0.1;
            }
        }
    }

    fn summary(&self, name: &str) -> String {
        let pct = if self.proposed > 0 { 100.0 * self.accepted as f64 / self.proposed as f64 } else { 0.0 };
        format!("{name}: {} drafts, {}/{} tokens accepted ({pct:.0}%), paused for {} tokens", self.drafts, self.accepted, self.proposed, self.paused_tokens)
    }
}

/// What one `next` call produced.
pub struct Step {
    /// Tokens to show, in order. All of them are already in the state.
    pub tokens: Vec<u32>,
    /// The model chose a stop token.
    pub stopped: bool,
    /// The stop token is already in the state (it was an accepted draft).
    pub stop_fed: bool,
}

/// Chooses the next token: the most likely one at temperature 0, else a random
/// one by its probability.
#[derive(Debug, Clone, Copy, Default)]
struct Picker {
    temperature: f32,
    /// Where the random numbers are (splitmix64).
    state: u64,
}

impl Picker {
    fn new(temperature: f32) -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        Self { temperature, state: t }
    }

    fn pick(&mut self, logits: &[f32]) -> Result<u32> {
        if self.temperature <= 0.0 {
            return Ok(argmax(logits) as u32);
        }
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        Ok(crate::ops::sample(logits, self.temperature, (z >> 11) as f64 / (1u64 << 53) as f64)? as u32)
    }
}

/// Scores that leave no choice but `token`: it's already chosen.
fn only(token: u32) -> Vec<f32> {
    let mut scores = vec![f32::NEG_INFINITY; token as usize + 1];
    scores[token as usize] = 0.0;
    scores
}

/// Drafting settings for a session.
#[derive(Debug, Clone, Copy)]
pub struct DraftConfig {
    pub mtp: bool,
    /// Pause MTP while its running acceptance is below this.
    pub mtp_min: f64,
    /// Longest MTP draft chain, in tokens.
    pub mtp_depth: usize,
    /// Add another chained MTP guess only when its top probability is at least this.
    pub mtp_min_p: f32,
    /// Longest lookup draft, in tokens (0 turns lookup off).
    pub lookup: usize,
    pub lookup_min: f64,
}

pub struct Session<'m, 'a> {
    m: &'m Model<'a>,
    pub st: State,
    history: Vec<u32>,
    mtp: Option<MtpCache>,
    logits: Option<Vec<f32>>,
    h_last: Option<Vec<f32>>,
    batch: usize,
    cfg: DraftConfig,
    pub mtp_stats: Adapt,
    pub lookup_stats: Adapt,
    /// How far to guess, for a model that runs on the device as a whole.
    pace: Pace,
    /// Current lookup guess length (adapts between 1 and cfg.lookup).
    lookup_len: usize,
    picker: Picker,
    /// Tokens that always follow each other in an answer, once the first is written.
    phrase: Vec<u32>,
}

impl<'m, 'a> Session<'m, 'a> {
    pub fn new(m: &'m Model<'a>, cfg: DraftConfig, batch: usize) -> Result<Self> {
        ensure!(batch >= 1, "--batch must be at least 1");
        // A device that runs whole models has the MTP block and its cache.
        let own = m.cfg.qwen4.is_none();
        ensure!(own || cfg.lookup == 0 || cfg.mtp, "--lookup needs --mtp with Qwen4");
        ensure!(!cfg.mtp || !own || m.has_mtp(), "--mtp: this model file has no MTP block (blk.{}.nextn)", m.cfg.n_layers);
        let mtp = (cfg.mtp && own).then(|| MtpCache { st: LayerState::Attention { k: Vec::new(), v: Vec::new() }, len: 0, pending: Vec::new() });
        Ok(Self {
            m,
            st: State::new(&m.cfg),
            history: Vec::new(),
            mtp,
            logits: None,
            h_last: None,
            batch,
            cfg,
            mtp_stats: Adapt::new(cfg.mtp_min),
            lookup_stats: Adapt::new(cfg.lookup_min),
            pace: Pace::default(),
            lookup_len: cfg.lookup.min(2),
            picker: Picker::default(),
            phrase: Vec::new(),
        })
    }

    /// How freely the next answer is written: 0 always takes the most likely token.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.picker = Picker::new(temperature);
    }

    /// Once the next answer has the first of these tokens, the others follow it.
    /// Empty for none. Only for a model that runs on the device as a whole.
    pub fn set_phrase(&mut self, phrase: &[u32]) {
        self.phrase = phrase.to_vec();
    }

    pub fn pos(&self) -> usize {
        self.st.pos
    }

    /// Writes the session's host-side state. The device state, if any, is
    /// saved separately (`Accel::park` then `Accel::write_parked`).
    pub fn save(&self, w: &mut W) -> Result<()> {
        w.usize(self.st.pos)?;
        w.usize(self.st.layers.len())?;
        for l in &self.st.layers {
            write_layer(w, l)?;
        }
        w.slice(&self.history)?;
        w.bool(self.mtp.is_some())?;
        if let Some(c) = &self.mtp {
            write_layer(w, &c.st)?;
            w.usize(c.len)?;
            w.usize(c.pending.len())?;
            for (t, h) in &c.pending {
                w.u64(*t as u64)?;
                w.slice(h)?;
            }
        }
        for v in [&self.logits, &self.h_last] {
            w.bool(v.is_some())?;
            if let Some(v) = v {
                w.slice(v)?;
            }
        }
        for a in [&self.mtp_stats, &self.lookup_stats] {
            for f in [a.min_rate, a.rate] {
                w.f64(f)?;
            }
            for n in [a.cooldown as u64, a.drafts, a.proposed, a.accepted, a.paused_tokens] {
                w.u64(n)?;
            }
        }
        w.usize(self.lookup_len)
    }

    /// Reads a session written by `save`, under a new conversation id, with
    /// this server's drafting settings. Checks that it fits model `m`.
    pub fn load(m: &'m Model<'a>, cfg: DraftConfig, batch: usize, r: &mut R) -> Result<Self> {
        let mut s = Self::new(m, cfg, batch)?;
        let pos = r.usize()?;
        let n = r.usize()?;
        ensure!(n == s.st.layers.len(), "the saved chat has {n} layers, this model {}", s.st.layers.len());
        for i in 0..n {
            let l = read_layer(r).with_context(|| format!("layer {i}"))?;
            check_layer(&s.st.layers[i], &l).with_context(|| format!("layer {i}"))?;
            s.st.layers[i] = l;
        }
        s.st.pos = pos;
        s.history = r.vec()?;
        ensure!(s.history.len() == pos, "the saved chat has {} tokens of history at position {pos}", s.history.len());
        let has_mtp = r.bool()?;
        let mtp = if has_mtp {
            let st = read_layer(r).context("MTP cache")?;
            let len = r.usize()?;
            let mut pending = Vec::new();
            for _ in 0..r.usize()? {
                let t = u32::try_from(r.u64()?).context("a pending MTP token is out of range")?;
                pending.push((t, r.vec()?));
            }
            Some(MtpCache { st, len, pending })
        } else {
            None
        };
        // A chat saved without MTP can't draft with it (its MTP cache would
        // be missing); one saved with MTP works without, by dropping it.
        ensure!(!(s.mtp.is_some() && mtp.is_none()), "the chat was saved without --mtp");
        s.mtp = s.mtp.and(mtp);
        let mut opt = || -> Result<Option<Vec<f32>>> { Ok(if r.bool()? { Some(r.vec()?) } else { None }) };
        s.logits = opt()?;
        s.h_last = opt()?;
        for a in [&mut s.mtp_stats, &mut s.lookup_stats] {
            a.min_rate = r.f64()?;
            a.rate = r.f64()?;
            a.cooldown = r.usize()?;
            a.drafts = r.u64()?;
            a.proposed = r.u64()?;
            a.accepted = r.u64()?;
            a.paused_tokens = r.u64()?;
        }
        // The settings may have changed since; keep this server's thresholds.
        s.mtp_stats.min_rate = cfg.mtp_min;
        s.lookup_stats.min_rate = cfg.lookup_min;
        s.lookup_len = r.usize()?.clamp(1, cfg.lookup.max(1));
        Ok(s)
    }

    /// A copy under a new conversation id that continues from the same point.
    /// On a device that holds conversation state, unpark this session's
    /// parked state under `fork.st.id` before using the fork.
    pub fn fork(&self) -> Self {
        Self {
            m: self.m,
            st: self.st.fork(),
            history: self.history.clone(),
            mtp: self.mtp.clone(),
            logits: self.logits.clone(),
            h_last: self.h_last.clone(),
            batch: self.batch,
            cfg: self.cfg,
            mtp_stats: self.mtp_stats,
            lookup_stats: self.lookup_stats,
            pace: self.pace.clone(),
            lookup_len: self.lookup_len,
            picker: self.picker,
            phrase: self.phrase.clone(),
        }
    }

    fn check_sync(&self) -> Result<()> {
        ensure!(self.history.len() == self.st.pos, "token history has {} entries but the conversation is at position {}", self.history.len(), self.st.pos);
        if let Some(c) = &self.mtp {
            let want = self.st.pos.saturating_sub(1);
            ensure!(
                c.len + c.pending.len() == want,
                "MTP cache out of step: {} entries + {} queued, but the conversation is at position {} (expected {want})",
                c.len,
                c.pending.len(),
                self.st.pos
            );
        }
        Ok(())
    }

    /// Queues MTP entries for tokens just added at positions `start..`, given
    /// their hidden states and the hidden state before them.
    fn queue_mtp(&mut self, tokens: &[u32], hs: &[Vec<f32>], before: Option<Vec<f32>>) {
        let Some(c) = self.mtp.as_mut() else { return };
        for (j, &tok) in tokens.iter().enumerate() {
            let prev = if j == 0 { before.clone() } else { Some(hs[j - 1].clone()) };
            if let Some(h) = prev {
                c.pending.push((tok, h));
            }
        }
    }

    /// Computes the queued MTP entries plus `extra`, in batches; returns the
    /// MTP's guess and output hidden state for the last one.
    fn mtp_draft(&mut self, extra: (u32, Vec<f32>)) -> Result<MtpOut> {
        let c = self.mtp.as_mut().context("MTP is off")?;
        let mut pairs = std::mem::take(&mut c.pending);
        pairs.push(extra);
        let n = pairs.len();
        let mut out = None;
        for (ci, chunk) in pairs.chunks(self.batch).enumerate() {
            let toks: Vec<u32> = chunk.iter().map(|p| p.0).collect();
            let hs: Vec<Vec<f32>> = chunk.iter().map(|p| p.1.clone()).collect();
            let last = (ci + 1) * self.batch >= n;
            out = self.m.mtp_forward(&mut c.st, c.len, &toks, &hs, last).with_context(|| format!("MTP block at index {}", c.len))?;
            c.len += chunk.len();
        }
        out.context("MTP returned no logits")
    }

    /// Adds tokens to the conversation (prompt text, or a forced token), in batches.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        self.feed_pictures(tokens, &[])
    }

    /// `feed` for tokens with pictures (see `Accel::run_pictures`).
    pub fn feed_pictures(&mut self, tokens: &[u32], pictures: &[(usize, Patches)]) -> Result<()> {
        ensure!(!tokens.is_empty(), "nothing to feed");
        if self.m.cfg.qwen4.is_some() {
            let device = self.m.accel.context("Qwen4 needs --gpu")?;
            let at = self.st.pos;
            let run = if pictures.is_empty() { device.run_model(self.st.id, at, tokens) } else { device.run_pictures(self.st.id, at, tokens, pictures) };
            let logits = run.with_context(|| format!("tokens at positions {at}..{}", at + tokens.len()))?;
            self.logits = Some(logits);
            self.st.pos += tokens.len();
            self.history.extend_from_slice(tokens);
            return self.check_sync();
        }
        ensure!(pictures.is_empty(), "this model doesn't read pictures");
        for chunk in tokens.chunks(self.batch) {
            let at = self.st.pos;
            let (hs, _) = self.m.run_layers(&mut self.st, chunk, None).with_context(|| format!("tokens at positions {at}..{}", at + chunk.len()))?;
            let before = self.h_last.take();
            self.queue_mtp(chunk, &hs, before);
            self.history.extend_from_slice(chunk);
            self.h_last = hs.last().cloned();
        }
        let h = self.h_last.as_ref().context("no hidden state after feeding")?;
        self.logits = Some(self.m.logits(h)?);
        self.check_sync()
    }

    /// Finds the last `LOOKUP_MATCH` tokens of history + [t0] earlier on, and
    /// returns up to `max` tokens that followed them.
    fn lookup_draft(&self, t0: u32, max: usize) -> Vec<u32> {
        let n = LOOKUP_MATCH;
        let h = &self.history;
        if max == 0 || h.len() < n {
            return Vec::new();
        }
        // The pattern ends with t0, so the tail of history supplies the first n-1.
        let mut pat: Vec<u32> = h[h.len() - (n - 1)..].to_vec();
        pat.push(t0);
        // Scan backwards for the most recent earlier occurrence. Position `s` is
        // where the match starts; the draft is what followed it.
        let last_start = h.len() - (n - 1);
        for s in (0..last_start.saturating_sub(1)).rev() {
            if s + n <= h.len() && h[s..s + n] == pat[..] {
                let from = s + n;
                let end = (from + max).min(h.len());
                if from < end {
                    return h[from..end].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Produces the next token, plus any accepted draft tokens. `max_new` is how
    /// many tokens this step may produce (at least 1).
    pub fn next(&mut self, stop: &[u32], max_new: usize) -> Result<Step> {
        let logits = self.logits.as_ref().context("next() before any text was fed")?;
        let t0 = self.picker.pick(logits)?;
        if stop.contains(&t0) {
            return Ok(Step { tokens: vec![], stopped: true, stop_fed: false });
        }
        let room = max_new.saturating_sub(1).min(self.m.max_drafts());
        if self.m.cfg.qwen4.is_some() {
            return self.next_on_device(t0, stop, room);
        }

        // Pick a drafter: lookup when it finds a match, otherwise MTP.
        let mut drafts: Vec<u32> = Vec::new();
        let mut used_lookup = false;
        let mtp_ready = self.mtp.is_some() && self.mtp_stats.active();
        let lookup_ok = self.lookup_stats.active() && (!mtp_ready || self.lookup_stats.rate > LOOKUP_OVER_MTP);
        if self.cfg.lookup > 0 && lookup_ok && room > 0 {
            drafts = self.lookup_draft(t0, self.lookup_len.min(room));
            used_lookup = !drafts.is_empty();
        }
        let mut t0_in_mtp = false;
        if drafts.is_empty() && self.mtp.is_some() && self.mtp_stats.active() && room > 0 {
            let h = self.h_last.clone().context("no hidden state to draft from")?;
            let first = self.mtp_draft((t0, h))?;
            drafts.push(argmax(&first.logits) as u32);
            t0_in_mtp = true;
            let depth = self.cfg.mtp_depth.min(room);
            if depth > 1 {
                self.chain_mtp(&mut drafts, first.hidden, depth)?;
            }
        }
        if !used_lookup {
            self.lookup_stats.tick();
        }
        if drafts.is_empty() {
            self.mtp_stats.tick();
            self.feed(&[t0])?;
            return Ok(Step { tokens: vec![t0], stopped: false, stop_fed: false });
        }

        let step = self.verify(t0, &drafts, stop, t0_in_mtp)?;
        let accepted = step.tokens.len() - 1 + usize::from(step.stop_fed);
        if used_lookup {
            self.lookup_stats.record(drafts.len(), accepted, accepted as f64 / drafts.len() as f64);
            self.lookup_len = if accepted == drafts.len() { (self.lookup_len * 2).min(self.cfg.lookup) } else { (self.lookup_len / 2).max(1) };
            self.mtp_stats.tick();
        } else {
            // Judge MTP by its first guess: deeper guesses are less likely by
            // nature and are already gated by --mtp-min-p.
            self.mtp_stats.record(drafts.len(), accepted, if accepted > 0 { 1.0 } else { 0.0 });
        }
        Ok(step)
    }

    /// `next` for a model that runs on the device as a whole, drafting included.
    fn next_on_device(&mut self, t0: u32, stop: &[u32], room: usize) -> Result<Step> {
        let device = self.m.accel.context("Qwen4 needs --gpu")?;
        let (id, p) = (self.st.id, self.st.pos);
        let mut toks = vec![t0];
        let (max, start, mut made) = (self.cfg.mtp_depth.min(room), Instant::now(), 0);
        let copy = self.cfg.lookup.min(room);
        if copy > 0 && self.lookup_stats.active() {
            self.history.push(t0);
            toks.extend(copy_ahead(&self.history, copy));
            self.history.pop();
        }
        let copied = toks.len() > 1;
        // A copy says nothing about what the MTP block's guesses cost, so they are kept apart.
        let guess = self.cfg.mtp && max > 0 && !copied;
        if guess && self.pace.start() {
            let mut judge = |p| {
                made += 1;
                self.pace.judge(p)
            };
            toks.extend(device.draft(id, p, t0, max, &mut judge).context("guessing the next tokens")?);
        }
        let guessing = start.elapsed();
        let drafts = &toks[1..];
        let best = if self.picker.temperature > 0.0 {
            // A guess stays when the draw gives the same token, so guessing doesn't change the odds.
            let picker = &mut self.picker;
            device.run_drafts_with(id, p, &toks, &mut |scores| picker.pick(scores))
        } else {
            device.run_drafts(id, p, &toks)
        };
        let mut best = best.with_context(|| format!("verifying {} draft token(s) at position {p}", drafts.len()))?;
        ensure!(best.len() == toks.len(), "verification returned {} choices for {} tokens", best.len(), toks.len());
        keep_to(&self.phrase, &self.history, &toks, &mut best);
        let (j, stopped) = accepted(drafts, &best, stop);
        if j < drafts.len() {
            device.rollback_kv(id, p + j + 1).context("taking back rejected drafts")?;
        }
        if guess {
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            self.pace.done(j, made, ms(guessing), ms(start.elapsed() - guessing));
        }
        if copied {
            self.lookup_stats.record(drafts.len(), j, j as f64 / drafts.len() as f64);
        } else {
            self.lookup_stats.tick();
            if !drafts.is_empty() {
                self.mtp_stats.record(drafts.len(), j, if j > 0 { 1.0 } else { 0.0 });
            }
        }
        toks.truncate(j + 1);
        self.st.pos += toks.len();
        self.history.extend_from_slice(&toks);
        self.logits = Some(only(best[j]));
        self.check_sync()?;
        if stopped {
            toks.pop();
        }
        Ok(Step { tokens: toks, stopped, stop_fed: stopped })
    }

    /// Extends an MTP draft: each guess plus the MTP block's own output hidden
    /// state gives the next guess. The temporary MTP cache entries are removed
    /// afterwards, so the cache again holds only real positions.
    fn chain_mtp(&mut self, drafts: &mut Vec<u32>, mut hidden: Vec<f32>, depth: usize) -> Result<()> {
        let min_p = self.cfg.mtp_min_p;
        let row = self.m.cfg.n_head_kv * self.m.cfg.head_dim;
        let c = self.mtp.as_mut().context("MTP is off")?;
        let real_len = c.len;
        let mut result = Ok(());
        while drafts.len() < depth {
            let prev = *drafts.last().context("empty draft")?;
            let out = match self.m.mtp_forward(&mut c.st, c.len, &[prev], std::slice::from_ref(&hidden), true) {
                Ok(Some(o)) => o,
                Ok(None) => break,
                Err(e) => {
                    result = Err(e).with_context(|| format!("chained MTP guess {}", drafts.len() + 1));
                    break;
                }
            };
            c.len += 1;
            let (tok, p) = top_prob(&out.logits);
            if p < min_p {
                break;
            }
            drafts.push(tok);
            hidden = out.hidden;
        }
        // Remove the chained steps' cache entries, even after an error.
        if let LayerState::Attention { k, v } = &mut c.st {
            k.truncate(real_len * row);
            v.truncate(real_len * row);
        }
        c.len = real_len;
        result
    }

    /// Runs `[t0, drafts...]` in one pass and keeps t0 plus the longest run of
    /// drafts the main model agrees with (ending early at a stop token).
    /// `t0_in_mtp`: the MTP entry for t0 was already computed while drafting.
    fn verify(&mut self, t0: u32, drafts: &[u32], stop: &[u32], t0_in_mtp: bool) -> Result<Step> {
        let p = self.st.pos;
        let mut toks = Vec::with_capacity(drafts.len() + 1);
        toks.push(t0);
        toks.extend_from_slice(drafts);
        let before = self.h_last.take();
        let (hs, cp) = self.m.run_layers(&mut self.st, &toks, Some(0)).with_context(|| format!("verifying {} draft token(s) at position {p}", drafts.len()))?;
        let ls = self.m.logits_batch(&hs)?;
        ensure!(hs.len() == toks.len() && ls.len() == toks.len(), "verification returned {} hidden states and {} logits for {} tokens", hs.len(), ls.len(), toks.len());

        let best = ls[..drafts.len()].iter().map(|l| self.picker.pick(l)).collect::<Result<Vec<u32>>>()?;
        let (j, hit_stop) = accepted(drafts, &best, stop);
        let kept = &toks[..=j];
        if j < drafts.len() {
            let keep_to = p + j + 1;
            if cp.restores(keep_to) {
                // The checkpoint holds the state right after the last kept token.
                self.m.rollback(&mut self.st, cp, keep_to).with_context(|| format!("rolling back rejected drafts to position {keep_to}"))?;
            } else {
                // Undo everything after t0, then re-run the accepted drafts to
                // rebuild the state. Their hidden states and logits from this
                // pass stay valid.
                self.m.rollback(&mut self.st, cp, p + 1).with_context(|| format!("rolling back rejected drafts at position {}", p + 1))?;
                if j > 0 {
                    self.m.run_layers(&mut self.st, &drafts[..j], None).with_context(|| format!("re-running {j} accepted draft token(s)"))?;
                }
            }
        }
        ensure!(self.st.pos == p + j + 1, "after verification the conversation is at position {}, expected {}", self.st.pos, p + j + 1);
        if t0_in_mtp {
            self.queue_mtp(&kept[1..], &hs[1..=j], Some(hs[0].clone()));
        } else {
            self.queue_mtp(kept, &hs[..=j], before);
        }
        self.history.extend_from_slice(kept);
        self.h_last = Some(hs[j].clone());
        // After a rejected draft the next token is the one drawn instead.
        let drawn = best.get(j).filter(|_| self.picker.temperature > 0.0 && !hit_stop);
        self.logits = Some(match drawn {
            Some(&t) => only(t),
            None => ls.into_iter().nth(j).ok_or_else(|| anyhow!("missing logits for position {j}"))?,
        });
        self.check_sync()?;

        let mut tokens = kept.to_vec();
        if hit_stop {
            tokens.pop();
        }
        Ok(Step { tokens, stopped: hit_stop, stop_fed: hit_stop })
    }

    /// One-line drafting summary, if any drafter is on.
    pub fn draft_summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if self.cfg.mtp {
            parts.push(self.mtp_stats.summary("MTP"));
            if self.m.cfg.qwen4.is_some() {
                parts.push(self.pace.summary());
            }
        }
        if self.cfg.lookup > 0 {
            parts.push(self.lookup_stats.summary("lookup"));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapt_pauses_below_threshold_and_resumes() {
        let mut a = Adapt::new(0.65);
        for _ in 0..30 {
            a.record(1, 0, 0.0);
            if !a.active() {
                break;
            }
        }
        assert!(!a.active(), "should pause after repeated rejections");
        for _ in 0..COOLDOWN {
            a.tick();
        }
        assert!(a.active(), "should resume after the cooldown");
        assert!(a.rate > a.min_rate);
    }

    #[test]
    fn adapt_stays_on_when_accepting() {
        let mut a = Adapt::new(0.65);
        for _ in 0..100 {
            a.record(1, 1, 1.0);
        }
        assert!(a.active());
        assert_eq!(a.accepted, 100);
    }

    #[test]
    fn a_copy_goes_on_as_long_as_it_matched() {
        let file: Vec<u32> = (100..300).collect();
        let after = |n: usize| [&file[..], &[7, 8], &file[..n]].concat();
        // Too little is the same yet, then as many tokens as are the same, up to a limit.
        assert!(copy_ahead(&after(COPY_AFTER - 1), 63).is_empty());
        assert_eq!(copy_ahead(&after(12), 63), &file[12..24]);
        assert_eq!(copy_ahead(&after(30), 63), &file[30..60]);
        assert_eq!(copy_ahead(&after(100), 63), &file[100..163]);
        assert_eq!(copy_ahead(&after(100), 5), &file[100..105]);
        // An edit starts it over.
        let edited = [&after(50)[..], &[9], &file[51..60]].concat();
        assert!(copy_ahead(&edited, 63).is_empty());
        let edited = [&after(50)[..], &[9], &file[51..70]].concat();
        assert_eq!(copy_ahead(&edited, 63), &file[70..89]);
        // The place with the longest match wins over a later one.
        let two = [&file[..60], &[5], &file[20..40], &[6, 6], &file[..40]].concat();
        assert_eq!(copy_ahead(&two, 3), &file[40..43]);
        // Of equal ones, the latest.
        let two = [&file[..20], &[5], &file[..20], &[6], &file[..20]].concat();
        assert_eq!(copy_ahead(&two, 1), [6]);
        // A text that repeats goes on repeating, and short texts are fine.
        assert_eq!(copy_ahead(&[4; 40], 3), [4; 3]);
        assert_eq!(copy_ahead(&[1, 2, 3].repeat(6), 4), [1, 2, 3, 1]);
        assert!(copy_ahead(&[], 63).is_empty());
        assert!(copy_ahead(&[1], 63).is_empty());
    }

    #[test]
    fn a_phrase_goes_on_once_it_starts() {
        let run = |before: &[u32], toks: &[u32], best: &[u32]| {
            let mut best = best.to_vec();
            keep_to(&[7, 1, 2, 3], before, toks, &mut best);
            best
        };
        // Its first token brings the second, whatever the model chose.
        assert_eq!(run(&[5], &[7], &[9]), [1]);
        // Guesses along the phrase are checked against it, and the token after it is free.
        assert_eq!(run(&[5], &[7, 1, 2, 3], &[9, 9, 9, 9]), [1, 2, 3, 9]);
        // It goes on in the next pass.
        assert_eq!(run(&[5, 7, 1], &[2], &[9]), [3]);
        // Its later tokens alone don't start it, and a wrong guess doesn't carry it on.
        assert_eq!(run(&[5], &[1, 2], &[9, 9]), [9, 9]);
        assert_eq!(run(&[], &[7, 4, 2], &[9, 9, 9]), [1, 9, 9]);
        let mut best = [9];
        keep_to(&[], &[7], &[7], &mut best);
        assert_eq!(best, [9]);
    }
}
