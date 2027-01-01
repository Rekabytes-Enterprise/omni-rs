//! Q8_0 matrix-vector kernels for the CPU.
//!
//! The input vector is quantized to int8 once per product (32-value blocks with
//! one f32 scale each, the same layout as the weights). Each weight block then
//! takes one int8 dot product of 32 values:
//!
//! - `vnni`: AVX-512 VNNI (`vpdpbusd`): 32 int8 multiply-adds into int32 in one instruction.
//! - `avx2`: AVX2 (`vpmaddubsw` + `vpmaddwd`), for CPUs without VNNI.
//! - `int8`: the same maths in plain Rust, for any CPU.
//! - `reference`: the original f32 path (no input quantization), for checking.
//!
//! Rows are split across a fixed rayon thread pool, sized by `init_threads`.

use std::sync::atomic::{AtomicU8, Ordering};

use anyhow::{anyhow, bail, ensure, Result};
use half::f16;
use rayon::prelude::*;

pub const BLOCK: usize = 32;
pub const BLOCK_BYTES: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Kernel {
    Auto,
    Vnni,
    Avx2,
    Int8,
    Reference,
}

static ACTIVE: AtomicU8 = AtomicU8::new(0);

fn to_u8(k: Kernel) -> u8 {
    match k {
        Kernel::Auto => 0,
        Kernel::Vnni => 1,
        Kernel::Avx2 => 2,
        Kernel::Int8 => 3,
        Kernel::Reference => 4,
    }
}

fn from_u8(v: u8) -> Kernel {
    match v {
        1 => Kernel::Vnni,
        2 => Kernel::Avx2,
        3 => Kernel::Int8,
        4 => Kernel::Reference,
        _ => Kernel::Auto,
    }
}

pub fn supported(k: Kernel) -> bool {
    match k {
        Kernel::Auto | Kernel::Int8 | Kernel::Reference => true,
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => {
            is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        }
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"),
        #[cfg(not(target_arch = "x86_64"))]
        Kernel::Vnni | Kernel::Avx2 => false,
    }
}

pub fn detect() -> Kernel {
    [Kernel::Vnni, Kernel::Avx2].into_iter().find(|k| supported(*k)).unwrap_or(Kernel::Int8)
}

/// Selects the kernel for all later products. Fails if the CPU can't run it.
pub fn set_kernel(k: Kernel) -> Result<Kernel> {
    let k = if k == Kernel::Auto { detect() } else { k };
    if !supported(k) {
        bail!("--cpu-kernel {k:?} isn't supported by this CPU; the best it supports is {:?}", detect());
    }
    ACTIVE.store(to_u8(k), Ordering::Relaxed);
    Ok(k)
}

pub fn active() -> Kernel {
    match from_u8(ACTIVE.load(Ordering::Relaxed)) {
        Kernel::Auto => {
            let k = detect();
            ACTIVE.store(to_u8(k), Ordering::Relaxed);
            k
        }
        k => k,
    }
}

/// Sizes the CPU thread pool. Call once, before the first product.
pub fn init_threads(n: usize) -> Result<()> {
    ensure!(n >= 1, "--threads must be at least 1");
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("omni-cpu-{i}"))
        .build_global()
        .map_err(|e| anyhow!("starting the CPU thread pool with {n} threads: {e}"))
}

/// The input vector quantized to int8 blocks, with per-block sums (used by the
/// K-quant kernels to subtract mins and offsets).
pub struct QVec {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    /// Sum of the int8 values of each 32-value block.
    pub s32: Vec<i32>,
    /// Sum of the int8 values of each 16-value half block.
    pub s16: Vec<i32>,
}

pub fn quantize(x: &[f32]) -> QVec {
    let mut q = vec![0i8; x.len()];
    let mut d = Vec::with_capacity(x.len() / BLOCK);
    for (xs, qs) in x.chunks_exact(BLOCK).zip(q.chunks_exact_mut(BLOCK)) {
        let amax = xs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (o, v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        d.push(scale);
    }
    let s16: Vec<i32> = q.chunks_exact(16).map(|c| c.iter().map(|&v| v as i32).sum()).collect();
    let s32 = s16.chunks_exact(2).map(|p| p[0] + p[1]).collect();
    QVec { q, d, s32, s16 }
}

fn scale_of(blk: &[u8]) -> f32 {
    f16::from_le_bytes([blk[0], blk[1]]).to_f32()
}

fn dot_reference(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xs) in row.chunks_exact(BLOCK_BYTES).zip(x.chunks_exact(BLOCK)) {
        let acc: f32 = blk[2..].iter().zip(xs).map(|(q, xv)| (*q as i8) as f32 * xv).sum();
        sum += scale_of(blk) * acc;
    }
    sum
}

fn dot_int8(row: &[u8], x: &QVec) -> f32 {
    let mut sum = 0.0f32;
    for ((blk, xs), dx) in row.chunks_exact(BLOCK_BYTES).zip(x.q.chunks_exact(BLOCK)).zip(&x.d) {
        let acc: i32 = blk[2..].iter().zip(xs).map(|(w, v)| (*w as i8) as i32 * *v as i32).sum();
        sum += scale_of(blk) * dx * acc as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{QVec, BLOCK, BLOCK_BYTES};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,f16c")]
    unsafe fn half(blk: *const u8) -> f32 {
        let h = u16::from_le_bytes([*blk, *blk.add(1)]);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(_mm_hadd_ps(s, s))
    }

    /// # Safety
    /// The CPU must support AVX2, FMA and F16C, and `row.len() == x.d.len() * 34`,
    /// `x.q.len() == x.d.len() * 32` (checked by the caller).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_avx2(row: &[u8], x: &QVec) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(), _mm256_setzero_ps()];
        for b in 0..x.d.len() {
            let blk = row.as_ptr().add(b * BLOCK_BYTES);
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let v = _mm256_loadu_si256(x.q.as_ptr().add(b * BLOCK) as *const __m256i);
            // |w| (unsigned) times v with w's sign gives w * v, in the u8 x i8 form the instruction needs.
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(v, w));
            let p32 = _mm256_madd_epi16(p16, ones);
            let s = _mm256_set1_ps(half(blk) * x.d[b]);
            acc[b & 1] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(p32), acc[b & 1]);
        }
        hsum(_mm256_add_ps(acc[0], acc[1]))
    }

    /// # Safety
    /// As `dot_avx2`, plus AVX-512F, AVX-512VL and AVX-512 VNNI.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot_vnni(row: &[u8], x: &QVec) -> f32 {
        let mut acc = [_mm256_setzero_ps(), _mm256_setzero_ps()];
        for b in 0..x.d.len() {
            let blk = row.as_ptr().add(b * BLOCK_BYTES);
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let v = _mm256_loadu_si256(x.q.as_ptr().add(b * BLOCK) as *const __m256i);
            let p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(w, w), _mm256_sign_epi8(v, w));
            let s = _mm256_set1_ps(half(blk) * x.d[b]);
            acc[b & 1] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(p32), acc[b & 1]);
        }
        hsum(_mm256_add_ps(acc[0], acc[1]))
    }

    /// One row against exactly N inputs (N fixed at compile time, so the
    /// accumulators stay in registers): each weight block is loaded, made
    /// unsigned and its scale decoded once, then used for every input.
    ///
    /// # Safety
    /// As `dot_vnni`, for every input, and `xs.len() == out.len() == N`.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot_vnni_n<const N: usize>(row: &[u8], xs: &[QVec], out: &mut [f32]) {
        // Two accumulators per input, alternating by block as in dot_vnni, so that batched and single results
        // are the same to the bit.
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        for b in 0..xs[0].d.len() {
            let blk = row.as_ptr().add(b * BLOCK_BYTES);
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            let dw = half(blk);
            for t in 0..N {
                let x = xs.get_unchecked(t);
                let v = _mm256_loadu_si256(x.q.as_ptr().add(b * BLOCK) as *const __m256i);
                let p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, _mm256_sign_epi8(v, w));
                let a = &mut acc[t][b & 1];
                *a = _mm256_fmadd_ps(_mm256_set1_ps(dw * *x.d.get_unchecked(b)), _mm256_cvtepi32_ps(p32), *a);
            }
        }
        for t in 0..N {
            *out.get_unchecked_mut(t) = hsum(_mm256_add_ps(acc[t][0], acc[t][1]));
        }
    }

    /// Dispatches a chunk of 1-8 inputs to the matching `dot_vnni_n`.
    ///
    /// # Safety
    /// As `dot_vnni_n`, with `xs.len() == out.len()` in 1..=8.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot_vnni_chunk(row: &[u8], xs: &[QVec], out: &mut [f32]) {
        match xs.len() {
            1 => dot_vnni_n::<1>(row, xs, out),
            2 => dot_vnni_n::<2>(row, xs, out),
            3 => dot_vnni_n::<3>(row, xs, out),
            4 => dot_vnni_n::<4>(row, xs, out),
            5 => dot_vnni_n::<5>(row, xs, out),
            6 => dot_vnni_n::<6>(row, xs, out),
            7 => dot_vnni_n::<7>(row, xs, out),
            _ => dot_vnni_n::<8>(row, xs, out),
        }
    }
}

/// One row times one input. `kernel` must be one that this CPU supports.
pub(crate) fn dot(kernel: Kernel, row: &[u8], x: &QVec) -> f32 {
    assert!(row.len() == x.d.len() * BLOCK_BYTES, "a row of {} bytes for {} blocks", row.len(), x.d.len());
    match kernel {
        // SAFETY: the caller checked the CPU, and the sizes were checked above.
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { x86::dot_vnni(row, x) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { x86::dot_avx2(row, x) },
        _ => dot_int8(row, x),
    }
}

pub fn matvec(w: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
    run(active(), w, rows, cols, x, out)
}

/// out = W x with the given kernel, for checks and benchmarks.
pub fn matvec_with(k: Kernel, w: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
    let k = if k == Kernel::Auto { detect() } else { k };
    ensure!(supported(k), "kernel {k:?} isn't supported by this CPU; the best it supports is {:?}", detect());
    run(k, w, rows, cols, x, out)
}

fn run(kernel: Kernel, w: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
    ensure!(cols.is_multiple_of(BLOCK), "Q8_0 row length {cols} is not a multiple of 32");
    ensure!(x.len() == cols && out.len() == rows, "matvec shape: W {rows}x{cols}, x {}, out {}", x.len(), out.len());
    let rb = cols / BLOCK * BLOCK_BYTES;
    ensure!(w.len() == rows * rb, "Q8_0 weight has {} bytes, expected {} for {rows}x{cols}", w.len(), rows * rb);

    if kernel == Kernel::Reference {
        out.par_iter_mut().enumerate().with_min_len(32).for_each(|(r, o)| *o = dot_reference(&w[r * rb..(r + 1) * rb], x));
        return Ok(());
    }
    let xq = quantize(x);
    out.par_iter_mut().enumerate().with_min_len(32).for_each(|(r, o)| {
        let row = &w[r * rb..(r + 1) * rb];
        *o = match kernel {
            // SAFETY: callers only pass these when supported() confirmed the CPU
            // features, and the lengths were checked above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Vnni => unsafe { x86::dot_vnni(row, &xq) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot_avx2(row, &xq) },
            _ => dot_int8(row, &xq),
        };
    });
    Ok(())
}

/// One product per input vector. Each weight row is read from RAM once for all of them.
pub fn matmul(w: &[u8], rows: usize, cols: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let kernel = active();
    ensure!(cols.is_multiple_of(BLOCK), "Q8_0 row length {cols} is not a multiple of 32");
    let rb = cols / BLOCK * BLOCK_BYTES;
    ensure!(w.len() == rows * rb, "Q8_0 weight has {} bytes, expected {} for {rows}x{cols}", w.len(), rows * rb);
    if let Some((i, x)) = xs.iter().enumerate().find(|(_, x)| x.len() != cols) {
        bail!("input {i} has {} values, the matrix expects {cols}", x.len());
    }
    let n = xs.len();
    // flat[r * n + t] = row r times input t
    let mut flat = vec![0.0f32; rows * n];
    if kernel == Kernel::Reference {
        flat.par_chunks_mut(n).enumerate().with_min_len(8).for_each(|(r, o)| {
            let row = &w[r * rb..(r + 1) * rb];
            for (v, x) in o.iter_mut().zip(xs) {
                *v = dot_reference(row, x);
            }
        });
    } else {
        let xq: Vec<QVec> = xs.iter().map(|x| quantize(x)).collect();
        flat.par_chunks_mut(n).enumerate().with_min_len(8).for_each(|(r, o)| {
            let row = &w[r * rb..(r + 1) * rb];
            #[cfg(target_arch = "x86_64")]
            if kernel == Kernel::Vnni {
                for (oc, xc) in o.chunks_mut(8).zip(xq.chunks(8)) {
                    // SAFETY: VNNI support was confirmed by supported(); lengths
                    // were checked above and chunks hold at most 8 inputs.
                    unsafe { x86::dot_vnni_chunk(row, xc, oc) };
                }
                return;
            }
            for (v, x) in o.iter_mut().zip(&xq) {
                *v = match kernel {
                    // SAFETY: active() only returns these when supported() confirmed
                    // the CPU features; lengths were checked above.
                    #[cfg(target_arch = "x86_64")]
                    Kernel::Vnni => unsafe { x86::dot_vnni(row, x) },
                    #[cfg(target_arch = "x86_64")]
                    Kernel::Avx2 => unsafe { x86::dot_avx2(row, x) },
                    _ => dot_int8(row, x),
                };
            }
        });
    }
    Ok((0..n).map(|t| (0..rows).map(|r| flat[r * n + t]).collect()).collect())
}

/// Pins this process (and the threads it starts later) to the given logical CPUs.
#[cfg(target_os = "linux")]
pub fn pin_to_cpus(cpus: &[usize]) -> Result<()> {
    ensure!(!cpus.is_empty(), "--cpus needs at least one CPU number");
    // SAFETY: cpu_set_t is plain data; CPU_ZERO/CPU_SET only write inside it, and
    // sched_setaffinity reads it for this process (pid 0).
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            ensure!(c < libc::CPU_SETSIZE as usize, "CPU number {c} is too large");
            libc::CPU_SET(c, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            bail!("pinning to CPUs {cpus:?} failed: {} (check the numbers against `nproc`)", std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(windows)]
pub fn pin_to_cpus(cpus: &[usize]) -> Result<()> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
    ensure!(!cpus.is_empty(), "--cpus needs at least one CPU number");
    let mut mask = 0usize;
    for &c in cpus {
        ensure!(c < usize::BITS as usize, "CPU number {c} is too large");
        mask |= 1usize << c;
    }
    // SAFETY: the pseudo-handle identifies this process.
    if unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } == 0 {
        bail!("pinning to CPUs {cpus:?} failed: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn pin_to_cpus(_cpus: &[usize]) -> Result<()> {
    bail!("--cpus is only supported on Linux and Windows")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::quantize_q8_0;

    #[cfg(windows)]
    #[test]
    fn rejects_invalid_affinity_masks() {
        assert!(pin_to_cpus(&[]).is_err());
        assert!(pin_to_cpus(&[usize::BITS as usize]).is_err());
    }

    fn matrix(rows: usize, cols: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919) % 211) as f32 / 100.0 - 1.05).collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        (w.clone(), quantize_q8_0(&w), x)
    }

    #[test]
    fn every_supported_kernel_matches_reference() {
        let (rows, cols) = (67, 256);
        let (_, q, x) = matrix(rows, cols);
        let mut want = vec![0.0; rows];
        matvec_with(Kernel::Reference, &q, rows, cols, &x, &mut want).unwrap();
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for k in [Kernel::Int8, Kernel::Avx2, Kernel::Vnni] {
            if !supported(k) {
                continue;
            }
            let mut got = vec![0.0; rows];
            matvec_with(k, &q, rows, cols, &x, &mut got).unwrap();
            for r in 0..rows {
                assert!((got[r] - want[r]).abs() <= 0.01 * scale, "{k:?} row {r}: {} vs {}", got[r], want[r]);
            }
        }
    }

    #[test]
    fn simd_kernels_equal_int8_exactly() {
        // Same int8 maths, so results should agree to float rounding.
        let (rows, cols) = (33, 512);
        let (_, q, x) = matrix(rows, cols);
        let mut base = vec![0.0; rows];
        matvec_with(Kernel::Int8, &q, rows, cols, &x, &mut base).unwrap();
        for k in [Kernel::Avx2, Kernel::Vnni] {
            if !supported(k) {
                continue;
            }
            let mut got = vec![0.0; rows];
            matvec_with(k, &q, rows, cols, &x, &mut got).unwrap();
            for r in 0..rows {
                assert!((got[r] - base[r]).abs() <= 1e-4 * (1.0 + base[r].abs()), "{k:?} row {r}: {} vs {}", got[r], base[r]);
            }
        }
    }

    #[test]
    fn matmul_equals_one_matvec_per_input() {
        let (rows, cols) = (41, 128);
        let (_, q, x0) = matrix(rows, cols);
        let xs: Vec<Vec<f32>> = (0..5).map(|t| x0.iter().map(|v| v * (t as f32 + 1.0) - 0.1).collect()).collect();
        let batch = matmul(&q, rows, cols, &xs).unwrap();
        for (t, x) in xs.iter().enumerate() {
            let mut one = vec![0.0; rows];
            matvec(&q, rows, cols, x, &mut one).unwrap();
            assert_eq!(batch[t], one, "input {t}");
        }
    }

    #[test]
    fn bad_shapes_are_errors() {
        let mut out = vec![0.0; 2];
        assert!(matvec(&[0u8; 68], 2, 32, &[0.0; 31], &mut out).is_err());
        assert!(matvec(&[0u8; 60], 2, 32, &[0.0; 32], &mut out).is_err());
    }
}
