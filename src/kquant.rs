//! Q4_K and Q6_K: the "K-quant" formats of Q4_K_M files, CPU side.
//!
//! Both pack 256 values per block.
//!
//! Q4_K (144 bytes): f16 d, f16 dmin, 12 bytes of packed 6-bit scales and mins
//! for 8 sub-blocks of 32, then 128 bytes of 4-bit values. Value = d*sc*q - dmin*m.
//! Sub-block 2c is the low nibbles of bytes 32c..32c+32, sub-block 2c+1 the high
//! nibbles of the same bytes.
//!
//! Q6_K (210 bytes): 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8
//! scales (one per 16 values), f16 d. Value = d*sc*(q - 32).
//!
//! The dot kernels quantize the input to int8 in 32-value blocks (`q8::QVec`)
//! and multiply with VNNI (`vpdpbusd`) or AVX2 (`vpmaddubsw`); the stored values
//! are unsigned (0..15, 0..63), and the offsets (mins, the -32) are subtracted
//! afterwards using the input's per-block sums.

use anyhow::{ensure, Result};
use half::f16;
use rayon::prelude::*;

use crate::q8::{active, quantize, Kernel, QVec};

pub const QK_K: usize = 256;
pub const Q4K_BYTES: usize = 144;
pub const Q5K_BYTES: usize = 176;
pub const Q6K_BYTES: usize = 210;

fn h(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Scale and min of Q4_K sub-block j (0..8) from the 12 packed bytes.
#[inline]
pub fn q4k_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
    }
}

pub fn dequant_q4k(blocks: &[u8], out: &mut [f32]) {
    for (blk, y) in blocks.chunks_exact(Q4K_BYTES).zip(out.chunks_exact_mut(QK_K)) {
        let (d, dmin) = (h(&blk[0..2]), h(&blk[2..4]));
        let (sc, qs) = (&blk[4..16], &blk[16..144]);
        for c in 0..4 {
            let (s0, m0) = q4k_scale_min(sc, 2 * c);
            let (s1, m1) = q4k_scale_min(sc, 2 * c + 1);
            let (d0, mm0, d1, mm1) = (d * s0 as f32, dmin * m0 as f32, d * s1 as f32, dmin * m1 as f32);
            for l in 0..32 {
                let q = qs[32 * c + l];
                y[64 * c + l] = d0 * (q & 0x0F) as f32 - mm0;
                y[64 * c + 32 + l] = d1 * (q >> 4) as f32 - mm1;
            }
        }
    }
}

/// Q5_K (176 bytes): scales and mins as in Q4_K, then 32 bytes with the fifth bit of every value, then the low 4 bits
/// laid out as in Q4_K. Bit 2c of high byte l belongs to value l of sub-block 2c, bit 2c+1 to sub-block 2c+1.
pub fn dequant_q5k(blocks: &[u8], out: &mut [f32]) {
    for (blk, y) in blocks.chunks_exact(Q5K_BYTES).zip(out.chunks_exact_mut(QK_K)) {
        let (d, dmin) = (h(&blk[0..2]), h(&blk[2..4]));
        let (sc, high, low) = (&blk[4..16], &blk[16..48], &blk[48..176]);
        for (j, y) in y.chunks_exact_mut(32).enumerate() {
            let (s, m) = q4k_scale_min(sc, j);
            let (s, m) = (d * f32::from(s), dmin * f32::from(m));
            for (l, y) in y.iter_mut().enumerate() {
                let q = (low[32 * (j / 2) + l] >> (4 * (j % 2))) & 15 | ((high[l] >> j) & 1) << 4;
                *y = s * f32::from(q) - m;
            }
        }
    }
}

pub fn dequant_q6k(blocks: &[u8], out: &mut [f32]) {
    for (blk, y) in blocks.chunks_exact(Q6K_BYTES).zip(out.chunks_exact_mut(QK_K)) {
        let d = h(&blk[208..210]);
        for n in 0..2 {
            let ql = &blk[64 * n..64 * n + 64];
            let qh = &blk[128 + 32 * n..128 + 32 * n + 32];
            let sc = &blk[192 + 8 * n..192 + 8 * n + 8];
            let yo = &mut y[128 * n..128 * n + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                yo[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                yo[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                yo[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                yo[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// Exact f32 dot (dequantize, then multiply), the reference for the fast kernels.
pub fn dot_reference(q6: bool, row: &[u8], x: &[f32]) -> f32 {
    let mut buf = vec![0.0f32; x.len()];
    if q6 {
        dequant_q6k(row, &mut buf);
    } else {
        dequant_q4k(row, &mut buf);
    }
    buf.iter().zip(x).map(|(a, b)| a * b).sum()
}

/// Integer dot with the quantized input, plain Rust (any CPU).
fn dot_int8(q6: bool, row: &[u8], x: &QVec) -> f32 {
    let mut sum = 0.0f32;
    if !q6 {
        for (b, blk) in row.chunks_exact(Q4K_BYTES).enumerate() {
            let (d, dmin) = (h(&blk[0..2]), h(&blk[2..4]));
            let (sc, qs) = (&blk[4..16], &blk[16..144]);
            for c in 0..4 {
                for half in 0..2 {
                    let j = 2 * c + half;
                    let xb = b * 8 + j;
                    let (s, m) = q4k_scale_min(sc, j);
                    let xs = &x.q[xb * 32..xb * 32 + 32];
                    let dot: i32 = (0..32).map(|l| (if half == 0 { qs[32 * c + l] & 0x0F } else { qs[32 * c + l] >> 4 }) as i32 * xs[l] as i32).sum();
                    sum += x.d[xb] * (d * s as f32 * dot as f32 - dmin * m as f32 * x.s32[xb] as f32);
                }
            }
        }
    } else {
        for (b, blk) in row.chunks_exact(Q6K_BYTES).enumerate() {
            let d = h(&blk[208..210]);
            for n in 0..2 {
                let ql = &blk[64 * n..64 * n + 64];
                let qh = &blk[128 + 32 * n..128 + 32 * n + 32];
                let sc = &blk[192 + 8 * n..192 + 8 * n + 8];
                for k in 0..4 {
                    let xb = b * 8 + n * 4 + k;
                    let xs = &x.q[xb * 32..xb * 32 + 32];
                    let mut acc = 0.0f32;
                    for l in 0..32 {
                        let q = match k {
                            0 => (ql[l] & 0x0F) | ((qh[l] & 3) << 4),
                            1 => (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4),
                            2 => (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4),
                            _ => (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4),
                        } as i32
                            - 32;
                        acc += (sc[2 * k + l / 16] as i8) as f32 * (q * xs[l] as i32) as f32;
                    }
                    sum += d * x.d[xb] * acc;
                }
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{q4k_scale_min, QVec, Q4K_BYTES, Q6K_BYTES};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,f16c")]
    unsafe fn half(p: *const u8) -> f32 {
        let h = u16::from_le_bytes([*p, *p.add(1)]);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(_mm_hadd_ps(s, s))
    }

    /// u8 x i8 dot of 32 bytes into 8 int32 lanes.
    #[inline(always)]
    unsafe fn dot32<const VNNI: bool>(u: __m256i, s: __m256i) -> __m256i {
        if VNNI {
            _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s)
        } else {
            _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1))
        }
    }

    #[inline(always)]
    unsafe fn q4k_row<const VNNI: bool>(row: &[u8], x: &QVec) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut minsum = 0.0f32;
        for b in 0..row.len() / Q4K_BYTES {
            let blk = row.as_ptr().add(b * Q4K_BYTES);
            let (d, dmin) = (half(blk), half(blk.add(2)));
            let sc = std::slice::from_raw_parts(blk.add(4), 12);
            let qs = blk.add(16);
            for c in 0..4 {
                let q = _mm256_loadu_si256(qs.add(32 * c) as *const __m256i);
                let lo = _mm256_and_si256(q, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4);
                for (half_i, v) in [lo, hi].into_iter().enumerate() {
                    let j = 2 * c + half_i;
                    let xb = b * 8 + j;
                    let (s, m) = q4k_scale_min(sc, j);
                    let xv = _mm256_loadu_si256(x.q.as_ptr().add(xb * 32) as *const __m256i);
                    let p = dot32::<VNNI>(v, xv);
                    let dx = *x.d.get_unchecked(xb);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s as f32 * dx), acc);
                    minsum += dmin * m as f32 * dx * *x.s32.get_unchecked(xb) as f32;
                }
            }
        }
        hsum(acc) - minsum
    }

    #[inline(always)]
    unsafe fn q6k_row<const VNNI: bool>(row: &[u8], x: &QVec) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let m2 = _mm256_set1_epi8(0x03);
        let mut acc = _mm256_setzero_ps();
        let mut offset = 0.0f32;
        for b in 0..row.len() / Q6K_BYTES {
            let blk = row.as_ptr().add(b * Q6K_BYTES);
            let d = half(blk.add(208));
            for n in 0..2 {
                let ql = blk.add(64 * n);
                let qh = _mm256_loadu_si256(blk.add(128 + 32 * n) as *const __m256i);
                let sc = blk.add(192 + 8 * n) as *const i8;
                let l0 = _mm256_loadu_si256(ql as *const __m256i);
                let l1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                let v = [
                    _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16::<4>(_mm256_and_si256(qh, m2))),
                    _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh), m2))),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(l0), m4), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh), m2))),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(l1), m4), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh), m2))),
                ];
                for (k, vk) in v.into_iter().enumerate() {
                    let xb = b * 8 + n * 4 + k;
                    let xv = _mm256_loadu_si256(x.q.as_ptr().add(xb * 32) as *const __m256i);
                    let p = dot32::<VNNI>(vk, xv);
                    let (sa, sb) = (*sc.add(2 * k) as f32, *sc.add(2 * k + 1) as f32);
                    let dd = d * *x.d.get_unchecked(xb);
                    // Lanes 0-3 hold the first 16 values, lanes 4-7 the second 16.
                    let sv = _mm256_setr_ps(sa, sa, sa, sa, sb, sb, sb, sb);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(sv, _mm256_set1_ps(dd)), acc);
                    offset += 32.0 * dd * (sa * *x.s16.get_unchecked(2 * xb) as f32 + sb * *x.s16.get_unchecked(2 * xb + 1) as f32);
                }
            }
        }
        hsum(acc) - offset
    }

    /// # Safety
    /// AVX-512 VNNI + VL + F, AVX2, FMA and F16C must be available; the row is
    /// whole blocks and `x` has the matching number of 32-value blocks.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot_vnni(q6: bool, row: &[u8], x: &QVec) -> f32 {
        if q6 {
            q6k_row::<true>(row, x)
        } else {
            q4k_row::<true>(row, x)
        }
    }

    /// # Safety
    /// AVX2, FMA and F16C must be available; lengths as for `dot_vnni`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_avx2(q6: bool, row: &[u8], x: &QVec) -> f32 {
        if q6 {
            q6k_row::<false>(row, x)
        } else {
            q4k_row::<false>(row, x)
        }
    }
}

fn dot(kernel: Kernel, q6: bool, row: &[u8], x: &QVec, xf: &[f32]) -> f32 {
    match kernel {
        // SAFETY: q8::active()/supported() only select these when the CPU has the
        // features; callers check row and input lengths.
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { x86::dot_vnni(q6, row, x) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { x86::dot_avx2(q6, row, x) },
        Kernel::Reference => dot_reference(q6, row, xf),
        _ => dot_int8(q6, row, x),
    }
}

pub fn block_bytes(q6: bool) -> usize {
    if q6 {
        Q6K_BYTES
    } else {
        Q4K_BYTES
    }
}

/// One product per input on the calling thread only (for small matrices run
/// many at a time, such as MoE experts, where splitting rows costs more than it
/// saves).
pub fn matmul_serial(q6: bool, w: &[u8], rows: usize, cols: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    ensure!(cols.is_multiple_of(QK_K), "K-quant row length {cols} is not a multiple of 256");
    let rb = cols / QK_K * block_bytes(q6);
    ensure!(w.len() == rows * rb, "K-quant weight has {} bytes, expected {} for {rows}x{cols}", w.len(), rows * rb);
    if let Some((i, x)) = xs.iter().enumerate().find(|(_, x)| x.len() != cols) {
        anyhow::bail!("input {i} has {} values, the matrix expects {cols}", x.len());
    }
    let kernel = active();
    let xq: Vec<QVec> = xs.iter().map(|x| quantize(x)).collect();
    let mut out = vec![vec![0.0f32; rows]; xs.len()];
    for (r, row) in w.chunks_exact(rb).enumerate() {
        for (t, (x, xf)) in xq.iter().zip(xs).enumerate() {
            out[t][r] = dot(kernel, q6, row, x, xf);
        }
    }
    Ok(out)
}

/// One product per input for a Q4_K or Q6_K matrix, rows split across the CPU pool.
pub fn matmul(q6: bool, w: &[u8], rows: usize, cols: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    ensure!(cols.is_multiple_of(QK_K), "K-quant row length {cols} is not a multiple of 256");
    let rb = cols / QK_K * block_bytes(q6);
    ensure!(w.len() == rows * rb, "K-quant weight has {} bytes, expected {} for {rows}x{cols}", w.len(), rows * rb);
    if let Some((i, x)) = xs.iter().enumerate().find(|(_, x)| x.len() != cols) {
        anyhow::bail!("input {i} has {} values, the matrix expects {cols}", x.len());
    }
    let kernel = active();
    let xq: Vec<QVec> = xs.iter().map(|x| quantize(x)).collect();
    let n = xs.len();
    let mut flat = vec![0.0f32; rows * n];
    flat.par_chunks_mut(n).enumerate().with_min_len(16).for_each(|(r, o)| {
        let row = &w[r * rb..(r + 1) * rb];
        for ((v, x), xf) in o.iter_mut().zip(&xq).zip(xs) {
            *v = dot(kernel, q6, row, x, xf);
        }
    });
    Ok((0..n).map(|t| (0..rows).map(|r| flat[r * n + t]).collect()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q8::supported;

    /// Random-looking but valid blocks: any bytes are a valid K-quant block once
    /// the f16 scales are set to sensible values.
    fn fake_blocks(q6: bool, nblocks: usize, seed: u32) -> Vec<u8> {
        let bb = block_bytes(q6);
        let mut v: Vec<u8> = (0..nblocks * bb).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8).collect();
        for b in 0..nblocks {
            let blk = &mut v[b * bb..(b + 1) * bb];
            if q6 {
                blk[208..210].copy_from_slice(&f16::from_f32(0.004).to_le_bytes());
            } else {
                blk[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                blk[2..4].copy_from_slice(&f16::from_f32(0.005).to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn kernels_match_reference() {
        let cols = 512;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        let xq = quantize(&x);
        for q6 in [false, true] {
            let row = fake_blocks(q6, cols / QK_K, 7);
            let want = dot_reference(q6, &row, &x);
            let scale = want.abs().max(1.0);
            for k in [Kernel::Int8, Kernel::Avx2, Kernel::Vnni] {
                if !supported(k) {
                    continue;
                }
                let got = dot(k, q6, &row, &xq, &x);
                assert!((got - want).abs() < 0.02 * scale, "q6={q6} {k:?}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn simd_equals_int8() {
        let cols = 768;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 97) as f32 - 48.0) / 10.0).collect();
        let xq = quantize(&x);
        for q6 in [false, true] {
            let row = fake_blocks(q6, cols / QK_K, 3);
            let base = dot_int8(q6, &row, &xq);
            for k in [Kernel::Avx2, Kernel::Vnni] {
                if !supported(k) {
                    continue;
                }
                let got = dot(k, q6, &row, &xq, &x);
                assert!((got - base).abs() <= 1e-3 * (1.0 + base.abs()), "q6={q6} {k:?}: {got} vs {base}");
            }
        }
    }

    #[test]
    fn q4k_scale_unpacking_covers_high_bits() {
        let mut sc = [0u8; 12];
        sc[0] = 0b1100_0001; // j=0 scale 1, contributes top bits to j=4's scale
        sc[8] = 0b0101_0011; // j=4: low scale bits 3, low min bits 5
        sc[4] = 0b1000_0010; // j=0 min 2, top bits to j=4's min
        assert_eq!(q4k_scale_min(&sc, 0), (1, 2));
        assert_eq!(q4k_scale_min(&sc, 4), (3 | (3 << 4), 5 | (2 << 4)));
    }
}
