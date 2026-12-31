//! VRAM in blocks that can move from one buffer to another while the addresses in both stay in one piece.
//!
//! A `Span` reserves addresses for its largest size, and blocks of memory are mapped to its start. Reference: CUDA
//! Driver API, "Virtual Memory Management".

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use cudarc::driver::{sys, CudaContext};

use super::cuda_err;

/// Bytes of a block: the card's page size for large buffers.
pub(super) const BLOCK: usize = 2 << 20;

/// Memory on the card without an address.
pub(super) struct Block {
    handle: sys::CUmemGenericAllocationHandle,
    ctx: Arc<CudaContext>,
}

impl Block {
    pub(super) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        // SAFETY: a struct of numbers and a pointer, for which zeros mean "none".
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType_enum::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = place(ctx);
        let (mut handle, mut least) = (0, 0);
        // SAFETY: prop names memory on this context's card, and both results are written to locals.
        unsafe {
            sys::cuMemGetAllocationGranularity(&mut least, &prop, sys::CUmemAllocationGranularity_flags_enum::CU_MEM_ALLOC_GRANULARITY_MINIMUM).result().map_err(cuda_err("asking for the GPU's page size"))?;
            ensure!(least > 0 && BLOCK.is_multiple_of(least), "the GPU has pages of {least} bytes, which blocks of {BLOCK} don't fit");
            sys::cuMemCreate(&mut handle, BLOCK, &prop, 0).result().map_err(cuda_err("reserving a block of VRAM"))?;
        }
        Ok(Self { handle, ctx: ctx.clone() })
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            // SAFETY: made by `new` and released once. A span unmaps its blocks before it drops them.
            let _ = unsafe { sys::cuMemRelease(self.handle) };
        }
    }
}

fn place(ctx: &Arc<CudaContext>) -> sys::CUmemLocation {
    // SAFETY: a struct of numbers.
    let mut at: sys::CUmemLocation = unsafe { std::mem::zeroed() };
    at.type_ = sys::CUmemLocationType_enum::CU_MEM_LOCATION_TYPE_DEVICE;
    at.id = ctx.ordinal() as i32;
    at
}

/// A buffer of blocks.
pub(super) struct Span {
    base: u64,
    most: usize,
    blocks: Vec<Block>,
    ctx: Arc<CudaContext>,
}

impl Span {
    /// Room for up to `most` bytes. It has no memory yet.
    pub(super) fn new(ctx: &Arc<CudaContext>, most: usize) -> Result<Self> {
        ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        let (most, mut base) = (most.max(1).div_ceil(BLOCK), 0);
        // SAFETY: only reserves addresses, and writes the first one to `base`.
        unsafe { sys::cuMemAddressReserve(&mut base, most * BLOCK, BLOCK, 0, 0) }.result().map_err(cuda_err("reserving addresses on the GPU"))?;
        Ok(Self { base, most, blocks: vec![], ctx: ctx.clone() })
    }

    pub(super) fn at(&self) -> u64 {
        self.base
    }

    pub(super) fn blocks(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn bytes(&self) -> usize {
        self.blocks.len() * BLOCK
    }

    /// Adds a block at the end.
    pub(super) fn push(&mut self, b: Block) -> Result<()> {
        ensure!(self.blocks.len() < self.most, "a buffer on the GPU is full at {} blocks", self.most);
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        let at = self.base + self.bytes() as u64;
        let open = sys::CUmemAccessDesc { location: place(&self.ctx), flags: sys::CUmemAccess_flags_enum::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
        // SAFETY: `at` starts a free part of the reserved range, and the block isn't mapped anywhere.
        unsafe {
            sys::cuMemMap(at, BLOCK, 0, b.handle, 0).result().map_err(cuda_err("mapping a block of VRAM"))?;
            if let Err(e) = sys::cuMemSetAccess(at, BLOCK, &open, 1).result() {
                let _ = sys::cuMemUnmap(at, BLOCK);
                return Err(cuda_err("opening a block of VRAM")(e));
            }
        }
        self.blocks.push(b);
        Ok(())
    }

    /// Takes the last block away.
    ///
    /// # Safety
    /// Nothing on the card may still use it.
    pub(super) unsafe fn pop(&mut self) -> Result<Block> {
        ensure!(!self.blocks.is_empty(), "a buffer on the GPU has no block to give");
        self.ctx.bind_to_thread().map_err(cuda_err("binding the GPU context"))?;
        sys::cuMemUnmap(self.base + (self.bytes() - BLOCK) as u64, BLOCK).result().map_err(cuda_err("unmapping a block of VRAM"))?;
        self.blocks.pop().context("no block")
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_err() || self.ctx.synchronize().is_err() {
            return;
        }
        // SAFETY: the card is idle, and each block is unmapped the way it was mapped.
        unsafe {
            for i in 0..self.blocks.len() {
                let _ = sys::cuMemUnmap(self.base + (i * BLOCK) as u64, BLOCK);
            }
            let _ = sys::cuMemAddressFree(self.base, self.most * BLOCK);
        }
    }
}
