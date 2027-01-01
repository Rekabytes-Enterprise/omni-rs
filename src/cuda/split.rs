//! Sharing a layer's missed experts between the CPU and the GPU.
//!
//! The experts the CPU computes most often stay pinned in RAM, right where the
//! model file is mapped, so the GPU can copy them without the CPU's help and
//! without a second copy in RAM. For each layer, some of the missed experts
//! are copied to the GPU while the CPU computes the rest. How many depends on
//! the measured cost of both, so that they finish together.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use cudarc::driver::{sys, CudaContext, CudaEvent, CudaSlice, CudaStream, CudaViewMut, DevicePtrMut};

use super::{cuda_err, ExpertPart};

/// What a launch of its own for the copied experts costs, on top of the copies.
const START_MS: f32 = 0.05;
/// Pinning an expert takes as long as computing it three times, and a copy
/// saves only part of the time: an expert must have missed VRAM this often.
const WORTH: f32 = 6.0;
/// Every this many calls of a layer, its miss counts are halved.
const FORGET: u32 = 512;
/// Most missed experts copied to the GPU per call.
pub(super) const MOST: usize = 16;

/// The parts of one expert in the mapped file.
pub(super) type Images = [&'static [u8]; 3];

struct Leaving {
    done: CudaEvent,
    layer: usize,
    expert: usize,
    images: Images,
}

pub(super) struct Split {
    ctx: Arc<CudaContext>,
    /// [layer][expert]: the pinned parts, if it is pinned.
    pinned: Vec<Vec<Option<Images>>>,
    /// [layer][expert]: how often it missed VRAM lately.
    missed: Vec<Vec<f32>>,
    calls: Vec<u32>,
    /// Most pinned experts per layer.
    per_layer: usize,
    /// Experts to unpin once the copies before the event are done.
    leaving: VecDeque<Leaving>,
    /// VRAM for the experts copied for one call.
    pub(super) ring: CudaSlice<u8>,
    /// Measured cost of copying one expert to the GPU.
    copy_ms: f32,
    /// Measured cost of computing one expert for one token on the CPU.
    cpu_ms: f32,
    pub(super) pins: u64,
    pub(super) copied: u64,
}

/// How many experts to copy to the GPU, given the tokens that use each expert
/// that can be copied (most first) and those of all missed experts together.
pub(super) fn how_many(users: &[usize], all: usize, cpu_ms: f32, copy_ms: f32) -> usize {
    let mut left = all;
    let mut best = (0, all as f32 * cpu_ms);
    for (i, u) in users.iter().take(MOST).enumerate() {
        left -= u;
        let ms = (left as f32 * cpu_ms).max((i + 1) as f32 * copy_ms + START_MS);
        if ms < best.1 {
            best = (i + 1, ms);
        }
    }
    best.0
}

impl Split {
    pub(super) fn new(ctx: Arc<CudaContext>, layers: usize, experts: usize, per_layer: usize, ring: CudaSlice<u8>, copy_ms: f32) -> Self {
        Self { ctx, pinned: vec![vec![None; experts]; layers], missed: vec![vec![0.0; experts]; layers], calls: vec![0; layers], per_layer: per_layer.min(experts), leaving: VecDeque::new(), ring, copy_ms, cpu_ms: 0.15, pins: 0, copied: 0 }
    }

    pub(super) fn costs(&self) -> (f32, f32) {
        (self.cpu_ms, self.copy_ms)
    }

    #[cfg(test)]
    pub(super) fn set_costs(&mut self, cpu_ms: f32, copy_ms: f32) {
        (self.cpu_ms, self.copy_ms) = (cpu_ms, copy_ms);
    }

    pub(super) fn has(&self, layer: usize, e: usize) -> bool {
        self.pinned[layer][e].is_some()
    }

    /// The pinned experts of a layer with their counts, most missed first.
    pub(super) fn list(&self, layer: usize) -> Vec<(usize, f32)> {
        let mut v: Vec<_> = (0..self.pinned[layer].len()).filter(|&e| self.has(layer, e)).map(|e| (e, self.missed[layer][e])).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// Pins an expert from a saved list, if there is room.
    pub(super) fn preload(&mut self, layer: usize, e: usize, count: f32, images: Images) -> Result<bool> {
        self.missed[layer][e] = count;
        Ok(!self.has(layer, e) && self.list(layer).len() < self.per_layer && self.pin(layer, e, images)?)
    }

    /// Counts the experts that missed VRAM, and names the one worth pinning
    /// now, if any, after making room for it.
    pub(super) fn update(&mut self, layer: usize, missed: &[usize], stream: &CudaStream) -> Result<Option<usize>> {
        self.let_go()?;
        self.calls[layer] += 1;
        if self.calls[layer].is_multiple_of(FORGET) {
            self.missed[layer].iter_mut().for_each(|c| *c *= 0.5);
        }
        missed.iter().for_each(|&e| self.missed[layer][e] += 1.0);
        let counts = &self.missed[layer];
        let Some(e) = missed.iter().copied().filter(|&e| !self.has(layer, e)).max_by(|&a, &b| counts[a].total_cmp(&counts[b])) else { return Ok(None) };
        let count = counts[e];
        if self.per_layer == 0 || count < WORTH {
            return Ok(None);
        }
        // Only the least missed expert is needed. Break ties as list().last() does.
        let pinned = (0..counts.len()).filter(|&i| self.has(layer, i));
        if pinned.clone().count() >= self.per_layer {
            let old = pinned.rev().min_by(|&a, &b| counts[a].total_cmp(&counts[b])).context("empty pinned expert cache")?;
            if count < 2.0 * counts[old] + WORTH {
                return Ok(None);
            }
            self.leave(layer, old, stream)?;
        }
        Ok(Some(e))
    }

    /// The missed experts to run on the GPU. `users`: (expert, tokens using it).
    pub(super) fn choose(&self, layer: usize, users: &[(usize, usize)]) -> Vec<usize> {
        let mut can: Vec<_> = users.iter().copied().filter(|&(e, _)| self.has(layer, e)).collect();
        can.sort_by_key(|&(e, n)| (std::cmp::Reverse(n), e));
        let counts: Vec<usize> = can.iter().map(|c| c.1).collect();
        let n = how_many(&counts, users.iter().map(|u| u.1).sum(), self.cpu_ms, self.copy_ms);
        can[..n].iter().map(|c| c.0).collect()
    }

    /// Notes that the CPU took this long for `jobs` pairs of token and expert.
    pub(super) fn learn(&mut self, jobs: usize, took: Duration) {
        if jobs > 0 {
            let ms = took.as_secs_f32() * 1e3 / jobs as f32;
            // A page read from the disk says nothing about the next call.
            self.cpu_ms += (ms.min(2.0 * self.cpu_ms) - self.cpu_ms) * 0.02;
        }
    }

    /// Pins an expert's pages. False if the system refuses, or if its last
    /// copy isn't done yet.
    pub(super) fn pin(&mut self, layer: usize, e: usize, images: Images) -> Result<bool> {
        if self.leaving.iter().any(|l| (l.layer, l.expert) == (layer, e)) {
            return Ok(false);
        }
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        for (k, d) in images.iter().enumerate() {
            // SAFETY: the bytes lie in the file's mapping, which is never unmapped.
            // Read-only, as the mapping is. Neighbours may share a page.
            let r = unsafe { sys::cuMemHostRegister_v2(d.as_ptr() as *mut _, d.len(), sys::CU_MEMHOSTREGISTER_READ_ONLY) };
            if r != sys::CUresult::CUDA_SUCCESS {
                eprintln!("[split] pinning expert {e} of layer {layer} failed ({r:?}); no more experts are pinned");
                unpin(&images[..k])?;
                self.per_layer = 0;
                return Ok(false);
            }
        }
        self.pinned[layer][e] = Some(images);
        self.pins += 1;
        Ok(true)
    }

    /// Queues a pinned expert's copy into a slot of the expert cache.
    pub(super) fn copy_to(&self, layer: usize, e: usize, parts: &[ExpertPart; 3], slot: &mut CudaViewMut<u8>, stream: &Arc<CudaStream>) -> Result<()> {
        let images = self.pinned[layer][e].as_ref().with_context(|| format!("expert {e} of layer {layer} is not pinned"))?;
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        let room = slot.len();
        let (to, _guard) = slot.device_ptr_mut(stream);
        copy(images, parts, to, room, stream).with_context(|| format!("copying expert {e} of layer {layer} into the VRAM cache"))
    }

    /// Copies the chosen experts into the ring, in order.
    pub(super) fn fill_ring(&mut self, layer: usize, experts: &[usize], parts: &[ExpertPart; 3], slot_bytes: usize, stream: &Arc<CudaStream>) -> Result<()> {
        ensure!(experts.len() * slot_bytes <= self.ring.len(), "{} experts don't fit in the ring", experts.len());
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        // The guard orders the ring's users.
        let (to, _guard) = self.ring.device_ptr_mut(stream);
        for (i, &e) in experts.iter().enumerate() {
            let images = self.pinned[layer][e].as_ref().with_context(|| format!("expert {e} of layer {layer} is not pinned"))?;
            copy(images, parts, to + (i * slot_bytes) as u64, slot_bytes, stream).with_context(|| format!("copying expert {e} of layer {layer} for one call"))?;
        }
        self.copied += experts.len() as u64;
        Ok(())
    }

    /// Lets go of an expert, once the copies queued so far on `stream` are done.
    fn leave(&mut self, layer: usize, expert: usize, stream: &CudaStream) -> Result<()> {
        if let Some(images) = self.pinned[layer][expert].take() {
            let done = stream.record_event(None).map_err(cuda_err("recording an expert's last copy"))?;
            self.leaving.push_back(Leaving { done, layer, expert, images });
        }
        Ok(())
    }

    /// Unpins the experts whose copies are done.
    fn let_go(&mut self) -> Result<()> {
        while self.leaving.front().is_some_and(|l| l.done.is_complete()) {
            if let Some(l) = self.leaving.pop_front() {
                self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
                unpin(&l.images)?;
            }
        }
        Ok(())
    }
}

/// Queues the copy of an expert to `to`, the start of a slot of `room` bytes.
fn copy(images: &Images, parts: &[ExpertPart; 3], to: u64, room: usize, stream: &CudaStream) -> Result<()> {
    for (d, part) in images.iter().zip(parts) {
        ensure!(d.len() == part.1 && part.0 + d.len() <= room, "an expert of {} bytes doesn't fit its slot", d.len());
        // SAFETY: source and slot hold these bytes (checked), and the source is never unmapped.
        unsafe { sys::cuMemcpyHtoDAsync_v2(to + part.0 as u64, d.as_ptr() as *const _, d.len(), stream.cu_stream()) }.result().map_err(cuda_err("copying part of an expert"))?;
    }
    Ok(())
}

fn unpin(images: &[&'static [u8]]) -> Result<()> {
    for d in images {
        // SAFETY: pinned by `pin` with this address, and no copy uses it any more.
        unsafe { sys::cuMemHostUnregister(d.as_ptr() as *mut _) }.result().map_err(cuda_err("unpinning an expert"))?;
    }
    Ok(())
}

impl Drop for Split {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_err() || self.ctx.synchronize().is_err() {
            return;
        }
        let pinned = self.pinned.iter().flatten().flatten();
        for images in pinned.chain(self.leaving.iter().map(|l| &l.images)) {
            let _ = unpin(images);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_is_shared_by_cost() {
        assert_eq!(how_many(&[1; 5], 5, 0.13, 0.233), 2, "three on the CPU take 0.39 ms, two copies 0.47");
        assert_eq!(how_many(&[1; 5], 5, 0.13, 0.07), 3, "a faster link takes more");
        assert_eq!(how_many(&[1], 1, 0.13, 0.233), 0, "one miss is quicker on the CPU");
        assert_eq!(how_many(&[4, 1], 5, 0.13, 0.233), 1, "an expert that serves four tokens is worth a copy");
        assert_eq!(how_many(&[], 5, 0.13, 0.07), 0, "nothing is pinned");
    }
}
