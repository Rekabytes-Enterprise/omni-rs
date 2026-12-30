//! Guessing ahead for Qwen4: its MTP block guesses the next tokens, the model
//! checks them in one pass, and `undo` takes back the ones it disagrees with.
//!
//! The block is one more layer. Entry j - 1 of its KV cache is made from the token
//! at position j and the model's residual streams at j - 1. `learn` adds an entry
//! for every token the model reads. `draft` works past the end of that cache, and
//! the next `learn` writes over what it left there.

use super::*;

/// Tokens the MTP block reads at once. Small, because VRAM is nearly full.
const LEARN_BATCH: usize = 128;

/// The MTP block's file and what it needs from the last pass.
pub(super) struct Mtp {
    pub(super) file: &'static GgufFile,
    /// The residual streams after the last token read.
    pub(super) last: Option<CudaSlice<f32>>,
}

/// What `undo` needs from the last pass.
pub(super) struct Undo {
    from: usize,
    tokens: Vec<u32>,
    recent: Vec<u32>,
    /// The n-gram convolution's history before the pass, then its new inputs.
    past: Option<CudaSlice<f32>>,
    pub(super) conv: Option<CudaSlice<f32>>,
    /// The residual streams after each token.
    streams: Option<CudaSlice<f32>>,
    /// The DeltaNet layers' inputs, when there are more tokens than snapshots.
    /// The first snapshot is then the state before the pass.
    inputs: Vec<(usize, CudaSlice<f32>)>,
}

impl Qwen4Gpu {
    /// Positions that `layer`'s KV cache holds.
    pub(super) fn kv_len(&self, layer: usize, pos: usize) -> usize {
        if layer == self.cfg.n_layers { pos.saturating_sub(1) } else { pos }
    }

    /// Joins tokens at `pos..` with the streams before them into the MTP block's input.
    fn mtp_input(&self, tokens: &[u32], pos: usize, before: &CudaView<f32>) -> Result<CudaSlice<f32>> {
        let (n, hidden, streams) = (tokens.len(), self.cfg.hidden, self.q.hc_count);
        let name = |s: &str| format!("blk.{}.nextn.{s}.weight", self.cfg.n_layers);
        let e = self.send(&self.embed(tokens, pos, 1)?)?;
        let e = self.norm_groups(&name("enorm"), &e.slice(..), n, 1)?;
        let h = self.norm(&name("hnorm"), before, n)?;
        let mut both = self.gpu.scratch(2 * n * self.wide(), "the MTP block's input")?;
        let (streams_i, hidden_i) = (streams as i32, hidden as i32);
        let mut l = self.gpu.stream.launch_builder(&self.k.mtp_join);
        l.arg(&e).arg(&h).arg(&mut both).arg(&streams_i).arg(&hidden_i);
        // SAFETY: e holds n rows of `hidden` values, h n * streams, and `both` twice that.
        unsafe { l.launch(grid(hidden.div_ceil(256), n, 1)) }.map_err(cuda_err("launching mtp_join"))?;
        self.mul(&name("eh_proj"), &both, n * streams)
    }

    /// Adds the MTP block's KV entries for tokens at `self.pos..`, given the
    /// streams after each of them.
    pub(super) fn learn(&mut self, tokens: &[u32], x: &CudaSlice<f32>) -> Result<()> {
        let Some(mtp) = &mut self.mtp else { return Ok(()) };
        let last = mtp.last.take();
        let (n, wide, layer, s) = (tokens.len(), self.wide(), self.cfg.n_layers, self.gpu.stream.clone());
        let copy = |from: &CudaView<f32>, to: &mut CudaViewMut<f32>| s.memcpy_dtod(from, to).map_err(cuda_err("copying residual streams"));
        // The first token of a text has nothing before it.
        let skip = usize::from(self.pos == 0);
        let mut from = skip;
        while from < n {
            let m = LEARN_BATCH.min(n - from);
            let part = &tokens[from..from + m];
            let input = if from > 0 {
                self.mtp_input(part, self.pos + from, &x.slice((from - 1) * wide..(from - 1 + m) * wide))?
            } else {
                let last = last.as_ref().context("the MTP block doesn't know the token before")?;
                let mut before = self.gpu.scratch(m * wide, "residual streams")?;
                copy(&last.slice(..), &mut before.slice_mut(..wide))?;
                if m > 1 {
                    copy(&x.slice(..(m - 1) * wide), &mut before.slice_mut(wide..))?;
                }
                self.mtp_input(part, self.pos, &before.slice(..))?
            };
            let (h, _) = self.mix_block(layer, "attn", &input.slice(..), m)?;
            self.store_kv(layer, &h, self.pos + from - 1, m)?;
            from += m;
        }
        let mut last = self.gpu.scratch(wide, "residual streams")?;
        copy(&x.slice((n - 1) * wide..n * wide), &mut last.slice_mut(..))?;
        self.mtp.as_mut().context("no MTP block")?.last = Some(last);
        self.lap("MTP block, reading")
    }

    /// Runs the MTP block for one token, as entry `at` of its cache. Returns its
    /// residual streams and the scores for the token after.
    pub(super) fn guess(&mut self, token: u32, before: &CudaSlice<f32>, at: usize) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let layer = self.cfg.n_layers;
        let mut x = self.mtp_input(&[token], at + 1, &before.slice(..))?;
        let (h, share) = self.mix_block(layer, "attn", &x.slice(..), 1)?;
        self.store_kv(layer, &h, at, 1)?;
        let y = self.attend(layer, &h, at, 1)?;
        self.combine(&mut x.slice_mut(..), &y.slice(..), &share.slice(..), 1)?;
        let (h, share) = self.mix_block(layer, "ffn", &x.slice(..), 1)?;
        let y = self.experts(layer, &h, 1)?;
        self.combine(&mut x.slice_mut(..), &y.slice(..), &share.slice(..), 1)?;
        let name = |s: &str| format!("blk.{layer}.nextn.hc_head_{s}.weight");
        let (h, _) = self.mix(&name("norm"), &name("down"), &name("up"), &x.slice(..), 1, false)?;
        let scores = self.mul("output.weight", &h, 1)?;
        Ok((x, scores))
    }

    /// Guesses up to `max` tokens after `token`, the next one to run, as far as
    /// `judge` allows by the confidence in each.
    pub fn draft(&mut self, token: u32, max: usize, judge: &mut dyn FnMut(f32) -> Verdict) -> Result<Vec<u32>> {
        self.since = Instant::now();
        self.undo = None;
        let max = max.min(self.max_drafts).min(self.context.saturating_sub(self.pos + 1));
        let mut guesses = Vec::new();
        let layer = self.cfg.n_layers;
        let Some(first) = self.mtp.as_ref().and_then(|m| m.last.as_ref()) else { return Ok(guesses) };
        if max == 0 {
            return Ok(guesses);
        }
        let clone = |v: &CudaSlice<f32>| v.try_clone().map_err(cuda_err("copying the MTP block's state"));
        let mut before = clone(first)?;
        let open = self.kv.get(&layer).context("the MTP block has no KV cache")?.open.as_ref().map(clone).transpose()?;
        let mut token = token;
        while guesses.len() < max {
            let at = self.pos - 1 + guesses.len();
            let (x, scores) = self.guess(token, &before, at)?;
            let (best, p) = self.best(&scores, 1).context("MTP block")?[0];
            let verdict = judge(p);
            if verdict == Verdict::Drop {
                break;
            }
            guesses.push(best);
            if verdict == Verdict::Last {
                break;
            }
            token = best;
            before = x;
        }
        self.kv.get_mut(&layer).context("the MTP block has no KV cache")?.open = open;
        self.lap("MTP block, guessing")?;
        Ok(guesses)
    }

    /// Reads tokens and returns the best next token after each. `undo` can take
    /// back all but the first.
    pub fn check(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let mut best = Vec::new();
        self.run_undoable(tokens, &mut |m, scores, n| {
            best.extend(m.best(scores, n)?.into_iter().map(|b| b.0));
            Ok(())
        })?;
        Ok(best)
    }

    /// `check` with `pick` choosing each next token from the scores.
    pub(super) fn check_with(&mut self, tokens: &[u32], pick: &mut dyn FnMut(&[f32]) -> Result<u32>) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.run_undoable(tokens, &mut |m, scores, _| {
            for row in m.fetch(scores)?.chunks_exact(m.cfg.vocab) {
                out.push(pick(row)?);
            }
            Ok(())
        })?;
        Ok(out)
    }

    pub(super) fn run_undoable(&mut self, tokens: &[u32], take: &mut dyn FnMut(&Self, &CudaSlice<f32>, usize) -> Result<()>) -> Result<()> {
        ensure!(tokens.len() <= if self.max_drafts > 0 { crate::settings::MOST_COPY + 1 } else { 1 }, "{} tokens are too many to check at once", tokens.len());
        let past = self.ngram.as_ref().map(|g| g.past.try_clone()).transpose().map_err(cuda_err("keeping the n-gram history"))?;
        self.undo = Some(Undo { from: self.pos, tokens: tokens.to_vec(), recent: self.recent.clone(), past, conv: None, streams: None, inputs: vec![] });
        let out = self.run(tokens, true, take);
        if out.is_err() {
            self.undo = None;
        }
        out
    }

    /// Keeps the streams for `undo`, when it may be called.
    pub(super) fn keep_streams(&mut self, x: CudaSlice<f32>) {
        if let Some(u) = &mut self.undo {
            u.streams = Some(x);
        }
    }

    /// Keeps what `undo` needs to run a DeltaNet layer again from before this pass,
    /// when the pass has more tokens than there is room for snapshots.
    pub(super) fn keep_deltanet(&mut self, layer: usize, h: &CudaSlice<f32>, n: usize) -> Result<()> {
        let Some(u) = self.undo.as_mut().filter(|_| n > self.max_drafts + 1) else { return Ok(()) };
        let s = &self.gpu.stream;
        let mut dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
        let dn = dn.as_mut().context("GPU DeltaNet was never enabled")?;
        let (state, conv) = dn.layers.get(&layer).context("a DeltaNet layer has no state")?;
        let (states, convs) = dn.snaps.get_mut(&layer).context("a DeltaNet layer has no snapshots")?;
        for (from, to) in [(state, states), (conv, convs)] {
            s.memcpy_dtod(from, &mut to.slice_mut(..from.len())).map_err(cuda_err("keeping the DeltaNet state"))?;
        }
        u.inputs.push((layer, h.try_clone().map_err(cuda_err("keeping a DeltaNet layer's input"))?));
        Ok(())
    }

    /// Goes back to `len` tokens, within the last `check`.
    pub fn undo(&mut self, len: usize) -> Result<()> {
        let u = self.undo.take().context("the last pass can't be undone")?;
        ensure!(len > u.from && len <= self.pos && self.pos == u.from + u.tokens.len(), "can't go back to {len} tokens from {}, only as far as {}", self.pos, u.from + 1);
        if len == self.pos {
            return Ok(());
        }
        let (kept, wide, s) = (len - u.from, self.wide(), self.gpu.stream.clone());
        let copy = |from: &CudaView<f32>, to: &mut CudaViewMut<f32>| s.memcpy_dtod(from, to).map_err(cuda_err("undoing tokens"));
        {
            let mut dn = self.gpu.dn.lock().map_err(|_| anyhow!("DeltaNet lock poisoned"))?;
            let dn = dn.as_mut().context("GPU DeltaNet was never enabled")?;
            for (l, (state, conv)) in &mut dn.layers {
                let (states, convs) = dn.snaps.get(l).with_context(|| format!("layer {l} has no DeltaNet snapshots"))?;
                // With inputs to run again, the first snapshot is from before the pass.
                let i = if u.inputs.is_empty() { kept - 1 } else { 0 };
                for (from, to) in [(states, state), (convs, conv)] {
                    let size = to.len();
                    copy(&from.slice(i * size..(i + 1) * size), &mut to.slice_mut(..))?;
                }
            }
        }
        for (layer, h) in &u.inputs {
            let mut part = self.gpu.scratch(kept * self.cfg.hidden, "a DeltaNet layer's input")?;
            copy(&h.slice(..kept * self.cfg.hidden), &mut part.slice_mut(..))?;
            self.deltanet(*layer, &part, kept).with_context(|| format!("running layer {layer} again"))?;
        }
        let dim = self.q.indexer_head_dim;
        for layer in self.kv.keys().copied().collect::<Vec<_>>() {
            let left = self.kv_len(layer, len) % 4;
            let first = self.kv_len(layer, len) - left;
            let kv = self.kv.get_mut(&layer).context("a KV cache is missing")?;
            if let (Some((from, raw)), true) = (&kv.raw, left > 0) {
                if kv.open.is_none() {
                    kv.open = Some(s.alloc_zeros(3 * dim).map_err(cuda_err("allocating the unfinished block's keys"))?);
                }
                let open = kv.open.as_mut().context("the unfinished block's keys are missing")?;
                let row = first.checked_sub(*from).context("a block's keys are missing")?;
                copy(&raw.slice(row * dim..(row + left) * dim), &mut open.slice_mut(..left * dim))?;
            }
        }
        if let (Some(g), Some(past), Some(conv)) = (&mut self.ngram, &u.past, &u.conv) {
            // The last `rows` of the old history and the kept inputs.
            let rows = past.len() / wide;
            let (old, new) = (rows.saturating_sub(kept), kept.min(rows));
            if old > 0 {
                copy(&past.slice((rows - old) * wide..), &mut g.past.slice_mut(..old * wide))?;
            }
            copy(&conv.slice((kept - new) * wide..kept * wide), &mut g.past.slice_mut(old * wide..))?;
        }
        let window = self.recent.len();
        let read: Vec<u32> = u.recent.iter().chain(&u.tokens[..kept]).copied().collect();
        self.recent = read[read.len() - window..].to_vec();
        if let Some(last) = self.mtp.as_mut().and_then(|m| m.last.as_mut()) {
            let x = u.streams.as_ref().context("the residual streams are missing")?;
            copy(&x.slice((kept - 1) * wide..kept * wide), &mut last.slice_mut(..))?;
        }
        self.pos = len;
        Ok(())
    }
}
