//! Replays a route trace (OMNI_ROUTE_TRACE) against expert cache policies, so
//! policies can be compared offline on real routing instead of by full runs.
//!
//! Each trace line is "layer e1 e2 ...": the experts one token used in one MoE
//! layer. Consecutive lines of the same layer are one MoE call (a prompt batch;
//! in generation the layers alternate). Hits are counted at lookup; loads
//! (fills and swaps) happen after the call's lookups, as in the engine.

use anyhow::{bail, ensure, Context, Result};

/// One token's experts in one layer.
pub struct Step {
    pub layer: usize,
    pub experts: Vec<usize>,
}

pub fn read_trace(path: &std::path::Path) -> Result<Vec<Step>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading route trace {}", path.display()))?;
    let mut steps = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let mut it = line.split_whitespace().map(str::parse::<usize>);
        let Some(layer) = it.next() else { continue };
        let layer = layer.with_context(|| format!("{} line {}: bad layer number", path.display(), i + 1))?;
        let experts = it.collect::<Result<Vec<_>, _>>().with_context(|| format!("{} line {}: bad expert number", path.display(), i + 1))?;
        ensure!(!experts.is_empty(), "{} line {}: no experts", path.display(), i + 1);
        steps.push(Step { layer, experts });
    }
    ensure!(!steps.is_empty(), "{} has no routes", path.display());
    Ok(steps)
}

#[derive(Clone, Copy, Debug)]
pub enum Policy {
    /// The engine's policy before this module: fill free slots (up to 4 per
    /// call), then every `every` calls swap up to `count` experts whose decayed
    /// use count beats the weakest cached one by more than 2; counts halve each round.
    Rounds { every: u32, count: usize },
    /// Least recently used, at most `k` loads per call.
    Lru { k: usize },
    /// Use counts decayed by `decay` per token. Up to `fill` missed experts go
    /// into free slots per call; then up to `k` replace the lowest-count cached
    /// expert (not used this call) when their count is higher by more than `margin`.
    Lfu { decay: f32, margin: f32, k: usize, fill: usize },
    /// Belady's optimum with bypass: unlimited loads, evicts the expert used
    /// furthest in the future. An upper bound on the hit rate.
    Belady,
}

pub struct Outcome {
    pub hits: u64,
    pub lookups: u64,
    /// Hits and lookups over the second half of the trace (cache warm).
    pub warm_hits: u64,
    pub warm_lookups: u64,
    pub loads: u64,
}

struct LayerCache {
    map: Vec<i32>,
    owner: Vec<i32>,
    count: Vec<f32>,
    last: Vec<u64>,
    calls: u32,
}

pub fn simulate(steps: &[Step], n_expert: usize, slots: usize, policy: Policy) -> Result<Outcome> {
    let n_layers = steps.iter().map(|s| s.layer).max().unwrap_or(0) + 1;
    ensure!(slots >= 1 && slots <= n_expert, "slots must be 1..={n_expert}, got {slots}");
    for (i, s) in steps.iter().enumerate() {
        if let Some(&e) = s.experts.iter().find(|&&e| e >= n_expert) {
            bail!("trace step {i}: expert {e} out of range for {n_expert} experts");
        }
    }
    let mut caches: Vec<LayerCache> = (0..n_layers)
        .map(|_| LayerCache { map: vec![-1; n_expert], owner: vec![-1; slots], count: vec![0.0; n_expert], last: vec![0; n_expert], calls: 0 })
        .collect();
    // Belady needs each step's next use of every expert in its layer.
    let next_use = if matches!(policy, Policy::Belady) { Some(next_uses(steps, n_layers, n_expert)) } else { None };
    let half = steps.len() / 2;
    let mut out = Outcome { hits: 0, lookups: 0, warm_hits: 0, warm_lookups: 0, loads: 0 };
    let mut i = 0;
    while i < steps.len() {
        let layer = steps[i].layer;
        let end = i + steps[i..].iter().take_while(|s| s.layer == layer).count();
        let call = &steps[i..end];
        let used: Vec<usize> = call.iter().flat_map(|s| s.experts.iter().copied()).collect();
        let c = &mut caches[layer];
        let mut missed = Vec::new();
        for (j, s) in call.iter().enumerate() {
            for &e in &s.experts {
                let hit = c.map[e] >= 0;
                out.lookups += 1;
                out.hits += u64::from(hit);
                if i + j >= half {
                    out.warm_lookups += 1;
                    out.warm_hits += u64::from(hit);
                }
                if !hit {
                    missed.push(e);
                }
            }
        }
        missed.sort_unstable();
        missed.dedup();
        match policy {
            Policy::Rounds { every, count } => {
                for &e in &used {
                    c.count[e] += 1.0;
                }
                c.calls += 1;
                missed.sort_by(|&a, &b| c.count[b].total_cmp(&c.count[a]));
                for &e in missed.iter().take(4) {
                    let Some(free) = c.owner.iter().position(|&o| o < 0) else { break };
                    load(c, e, free);
                    out.loads += 1;
                }
                if c.calls.is_multiple_of(every.max(1)) {
                    for _ in 0..count {
                        let best = (0..n_expert).filter(|&e| c.map[e] < 0).max_by(|&a, &b| c.count[a].total_cmp(&c.count[b]));
                        let worst = (0..slots).filter(|&s| c.owner[s] >= 0).min_by(|&a, &b| c.count[c.owner[a] as usize].total_cmp(&c.count[c.owner[b] as usize]));
                        match (best, worst) {
                            (Some(b), Some(w)) if c.count[b] > c.count[c.owner[w] as usize] + 2.0 => {
                                load(c, b, w);
                                out.loads += 1;
                            }
                            _ => break,
                        }
                    }
                    for v in c.count.iter_mut() {
                        *v *= 0.5;
                    }
                }
            }
            Policy::Lru { k } => {
                for &e in &used {
                    c.last[e] = end as u64;
                }
                for &e in missed.iter().take(k) {
                    let slot = match c.owner.iter().position(|&o| o < 0) {
                        Some(f) => f,
                        None => (0..slots).filter(|&sl| !used.contains(&(c.owner[sl] as usize))).min_by_key(|&sl| c.last[c.owner[sl] as usize]).context("no slot to evict")?,
                    };
                    load(c, e, slot);
                    out.loads += 1;
                }
            }
            Policy::Lfu { decay, margin, k, fill } => {
                let d = decay.powi(call.len() as i32);
                for v in c.count.iter_mut() {
                    *v *= d;
                }
                for &e in &used {
                    c.count[e] += 1.0;
                }
                missed.sort_by(|&a, &b| c.count[b].total_cmp(&c.count[a]));
                let mut rest = missed.iter().copied();
                let mut filled = 0;
                let mut swapped = 0;
                for e in rest.by_ref() {
                    if filled < fill {
                        if let Some(f) = c.owner.iter().position(|&o| o < 0) {
                            load(c, e, f);
                            out.loads += 1;
                            filled += 1;
                            continue;
                        }
                    }
                    if swapped >= k {
                        break;
                    }
                    let victim = (0..slots).filter(|&sl| c.owner[sl] >= 0 && !used.contains(&(c.owner[sl] as usize))).min_by(|&a, &b| c.count[c.owner[a] as usize].total_cmp(&c.count[c.owner[b] as usize]));
                    match victim {
                        Some(v) if c.count[e] > c.count[c.owner[v] as usize] + margin => {
                            load(c, e, v);
                            out.loads += 1;
                            swapped += 1;
                        }
                        _ => break,
                    }
                }
            }
            Policy::Belady => {
                let nu = next_use.as_ref().context("Belady needs the next-use table")?;
                let at = end - 1;
                for &e in &missed {
                    let next_e = nu[at][e];
                    if next_e == u64::MAX {
                        continue;
                    }
                    let slot = match c.owner.iter().position(|&o| o < 0) {
                        Some(f) => f,
                        None => {
                            let (far, far_next) = (0..slots).map(|sl| (sl, nu[at][c.owner[sl] as usize])).max_by_key(|&(_, n)| n).context("no slot to evict")?;
                            if far_next <= next_e {
                                continue;
                            }
                            far
                        }
                    };
                    load(c, e, slot);
                    out.loads += 1;
                }
            }
        }
        i = end;
    }
    Ok(out)
}

fn load(c: &mut LayerCache, e: usize, slot: usize) {
    let old = c.owner[slot];
    if old >= 0 {
        c.map[old as usize] = -1;
    }
    c.owner[slot] = e as i32;
    c.map[e] = slot as i32;
}

/// For each step, the step index of each expert's next use in that step's layer
/// strictly after it (u64::MAX for never). Stored sparsely per layer would be
/// smaller; the dense table is fine for traces of a few thousand tokens.
fn next_uses(steps: &[Step], n_layers: usize, n_expert: usize) -> Vec<Vec<u64>> {
    let mut next = vec![vec![u64::MAX; n_expert]; n_layers];
    let mut out = vec![Vec::new(); steps.len()];
    for (i, s) in steps.iter().enumerate().rev() {
        out[i] = next[s.layer].clone();
        for &e in &s.experts {
            next[s.layer][e] = i as u64;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Layer 0 gets `rows`; layer 1 uses expert 7 every time, so the layers
    /// alternate as in generation and each line is its own call.
    fn trace(rows: &[&[usize]]) -> Vec<Step> {
        rows.iter().flat_map(|r| [Step { layer: 0, experts: r.to_vec() }, Step { layer: 1, experts: vec![7] }]).collect()
    }

    #[test]
    fn belady_beats_or_ties_lru() -> Result<()> {
        let t = trace(&[&[0, 1], &[2, 3], &[0, 1], &[4, 5], &[0, 1], &[2, 3]]);
        let b = simulate(&t, 8, 2, Policy::Belady)?;
        let l = simulate(&t, 8, 2, Policy::Lru { k: 8 })?;
        assert!(b.hits >= l.hits, "belady {} < lru {}", b.hits, l.hits);
        // Layer 0: 4 hits (0 and 1 kept, 2/3 and 4/5 bypassed); layer 1: 5.
        assert_eq!(b.hits, 9);
        assert_eq!(l.hits, 5);
        Ok(())
    }

    #[test]
    fn prompt_batch_is_one_call() -> Result<()> {
        // Three lines of layer 0 in a row are one call: with fill 1, only one
        // of the missed experts is loaded.
        let t = vec![Step { layer: 0, experts: vec![0] }, Step { layer: 0, experts: vec![1] }, Step { layer: 0, experts: vec![2] }];
        let o = simulate(&t, 8, 4, Policy::Lfu { decay: 1.0, margin: 0.0, k: 0, fill: 1 })?;
        assert_eq!(o.loads, 1);
        Ok(())
    }
}
