//! CPU maths: dequantization, matvec dispatch, norms and activations.
//!
//! Matrices follow ggml layout: a weight with dims [cols, rows] stores `rows`
//! rows of `cols` values each, and `matvec` computes out[r] = sum_c W[r][c] * x[c].
//! Q8_0 products go to the SIMD kernels in `q8`.

use anyhow::{bail, ensure, Result};
use half::{bf16, f16};

use crate::gguf::GgmlType;

pub const Q8_0_BLOCK: usize = 32;
pub const Q8_0_BYTES: usize = 34;

/// Dequantises one row of Q8_0 data: per block, an f16 scale and 32 int8 values.
pub fn dequant_q8_0(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(src.len() / Q8_0_BYTES * Q8_0_BLOCK, out.len());
    for (blk, o) in src.chunks_exact(Q8_0_BYTES).zip(out.chunks_exact_mut(Q8_0_BLOCK)) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for (q, v) in blk[2..].iter().zip(o.iter_mut()) {
            *v = d * (*q as i8) as f32;
        }
    }
}

/// Reads one row of a weight of any supported dense or Q8_0 type into f32.
pub fn row_to_f32(ty: GgmlType, data: &[u8], cols: usize, row: usize, out: &mut [f32]) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            let b = &data[row * cols * 4..(row + 1) * cols * 4];
            for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            let b = &data[row * cols * 2..(row + 1) * cols * 2];
            for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            let b = &data[row * cols * 2..(row + 1) * cols * 2];
            for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
                *o = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            let rb = cols / Q8_0_BLOCK * Q8_0_BYTES;
            dequant_q8_0(&data[row * rb..(row + 1) * rb], out);
        }
        GgmlType::Q4_0 => {
            let rb = cols / 32 * 18;
            dequant_q8_0(&q4_0_to_q8_0(&data[row * rb..(row + 1) * rb]), out);
        }
        GgmlType::Q5_0 => {
            let rb = cols / 32 * 22;
            let bytes = &data[row * rb..(row + 1) * rb];
            for (block, values) in bytes.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
                // Each packed byte holds the low four bits of values i and i + 16.
                let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
                for (i, &packed) in block[6..].iter().enumerate() {
                    let first = (packed & 15) | (((high >> i) & 1) as u8) << 4;
                    let second = (packed >> 4) | (((high >> (i + 16)) & 1) as u8) << 4;
                    values[i] = (first as i8 - 16) as f32 * scale;
                    values[i + 16] = (second as i8 - 16) as f32 * scale;
                }
            }
        }
        GgmlType::Q4K => {
            let rb = cols / crate::kquant::QK_K * crate::kquant::Q4K_BYTES;
            crate::kquant::dequant_q4k(&data[row * rb..(row + 1) * rb], out);
        }
        GgmlType::Q5K => {
            let rb = cols / crate::kquant::QK_K * crate::kquant::Q5K_BYTES;
            crate::kquant::dequant_q5k(&data[row * rb..(row + 1) * rb], out);
        }
        GgmlType::Q6K => {
            let rb = cols / crate::kquant::QK_K * crate::kquant::Q6K_BYTES;
            crate::kquant::dequant_q6k(&data[row * rb..(row + 1) * rb], out);
        }
        GgmlType::NVFP4 => {
            let rb = cols / 64 * 36;
            dequant_nvfp4(&data[row * rb..(row + 1) * rb], out);
        }
        GgmlType::IQ4NL => {
            let rb = cols / 32 * 18;
            dequant_iq4nl(&data[row * rb..(row + 1) * rb], out);
        }
        t => bail!("row_to_f32: {t:?} not implemented yet"),
    }
    Ok(())
}

/// The 16 values an IQ4_NL code stands for, before the block's scale.
const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL blocks: f16 scale, then 16 bytes. The low nibbles are values 0..16,
/// the high nibbles values 16..32.
pub fn dequant_iq4nl(blocks: &[u8], out: &mut [f32]) {
    for (b, y) in blocks.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for (j, q) in b[2..].iter().enumerate() {
            y[j] = d * IQ4NL_VALUES[(q & 15) as usize] as f32;
            y[j + 16] = d * IQ4NL_VALUES[(q >> 4) as usize] as f32;
        }
    }
}

/// The 16 values an NVFP4 code stands for, before the scales.
const NVFP4_VALUES: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// An 8-bit float with 4 exponent and 3 mantissa bits.
pub fn e4m3(b: u8) -> f32 {
    let (exp, mant) = ((b >> 3) & 15, f32::from(b & 7) / 8.0);
    let v = if exp == 0 { mant / 64.0 } else { (1.0 + mant) * 2.0f32.powi(i32::from(exp) - 7) };
    if b >> 7 == 1 { -v } else { v }
}

/// NVFP4 blocks: 4 scales, then 8 bytes for each group of 16 values. The low nibbles are the first 8 values of the
/// group, the high ones the other 8. The expert's own scale is not applied.
pub fn dequant_nvfp4(blocks: &[u8], out: &mut [f32]) {
    for (b, y) in blocks.chunks_exact(36).zip(out.chunks_exact_mut(64)) {
        let (scales, codes) = b.split_at(4);
        for ((s, codes), y) in scales.iter().zip(codes.chunks_exact(8)).zip(y.chunks_exact_mut(16)) {
            let d = e4m3(*s);
            for (j, q) in codes.iter().enumerate() {
                y[j] = d * NVFP4_VALUES[(q & 15) as usize];
                y[j + 8] = d * NVFP4_VALUES[(q >> 4) as usize];
            }
        }
    }
}

/// Q4_0 blocks as Q8_0 blocks with exactly the same values. Q4_0: an f16 scale,
/// then 16 bytes; the low nibbles are values 0..16, the high ones 16..32, and a
/// code q stands for scale * (q - 8).
pub fn q4_0_to_q8_0(blocks: &[u8]) -> Vec<u8> {
    let mut out = vec![0; blocks.len() / 18 * Q8_0_BYTES];
    for (b, o) in blocks.chunks_exact(18).zip(out.chunks_exact_mut(Q8_0_BYTES)) {
        let (scale, codes) = o.split_at_mut(2);
        scale.copy_from_slice(&b[..2]);
        let (low, high) = codes.split_at_mut(16);
        for ((q, l), h) in b[2..].iter().zip(low).zip(high) {
            *l = (q & 15).wrapping_sub(8);
            *h = (q >> 4).wrapping_sub(8);
        }
    }
    out
}

/// out = W x, split across threads by rows.
pub fn matvec(ty: GgmlType, w: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
    if x.len() != cols || out.len() != rows {
        bail!("matvec shape: W {rows}x{cols}, x {}, out {}", x.len(), out.len());
    }
    match ty {
        GgmlType::Q8_0 => crate::q8::matvec(w, rows, cols, x, out)?,
        GgmlType::Q4K | GgmlType::Q6K => {
            let y = crate::kquant::matmul(ty == GgmlType::Q6K, w, rows, cols, std::slice::from_ref(&x.to_vec()))?;
            out.copy_from_slice(&y[0]);
        }
        GgmlType::F32 if (w.as_ptr() as usize).is_multiple_of(4) && w.len() == rows * cols * 4 => {
            // SAFETY: the pointer is 4-byte aligned and the slice holds exactly
            // rows*cols f32 values in little-endian order (x86 and ARM are LE).
            let wf = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const f32, rows * cols) };
            use rayon::prelude::*;
            out.par_iter_mut().enumerate().with_min_len(32).for_each(|(r, o)| {
                *o = wf[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum();
            });
        }
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
            let mut row = vec![0.0f32; cols];
            for (r, o) in out.iter_mut().enumerate() {
                row_to_f32(ty, w, cols, r, &mut row)?;
                *o = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
        }
        t => bail!("matvec: {t:?} not implemented yet"),
    }
    Ok(())
}

/// RMSNorm: x / rms(x) * w. The GGUF stores w ready to multiply (measured: the
/// weights are centred near 1).
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * inv * g;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// gate <- silu(gate) * up
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

pub fn l2norm(x: &mut [f32], eps: f32) {
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    for v in x.iter_mut() {
        *v /= n;
    }
}

/// x / sqrt(sum(x^2) + eps), the form Qwen4 uses.
pub fn l2norm_sq(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// NeoX-style RoPE on the first `rot_dims` values of one head (pairs i, i + rot_dims/2).
pub fn rope(head: &mut [f32], pos: usize, rot_dims: usize, base: f32) {
    let half = rot_dims / 2;
    for i in 0..half {
        let theta = pos as f32 * base.powf(-(2.0 * i as f32) / rot_dims as f32);
        let (s, c) = theta.sin_cos();
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

pub fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0
}

/// How much of the probability `sample` draws from. The rest is spread over many
/// unlikely tokens, which put foreign characters into the text.
const LIKELY: f64 = 0.95;

/// Draws a token by its probability at `temperature` (above 0), from the likeliest
/// ones that make up `LIKELY` together. `u` is a random number from 0 up to 1.
pub fn sample(logits: &[f32], temperature: f32, u: f64) -> Result<usize> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    ensure!(max.is_finite() && temperature > 0.0 && !logits.iter().any(|v| v.is_nan()), "can't draw a token: the scores or the temperature are not usable");
    let weights = logits.iter().map(|&v| ((v - max) as f64 / temperature as f64).exp());
    let all: f64 = weights.clone().sum();
    // Tokens this unlikely are never needed; leaving them out makes sorting quick.
    let mut top: Vec<(f64, usize)> = weights.enumerate().map(|(i, w)| (w, i)).filter(|w| w.0 > 1e-7 * all).collect();
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut sum = 0.0;
    let mut n = 0;
    while n < top.len() && sum < LIKELY * all {
        sum += top[n].0;
        n += 1;
    }
    let mut left = u * sum;
    for &(w, i) in &top[..n] {
        left -= w;
        if left < 0.0 {
            return Ok(i);
        }
    }
    // Rounding can leave a rest at the very end.
    Ok(argmax(logits))
}

/// The most likely token and its probability.
pub fn top_prob(logits: &[f32]) -> (u32, f32) {
    let i = argmax(logits);
    let max = logits[i];
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    (i as u32, 1.0 / sum)
}

/// Q8_0 blocks: each 32 values share an f16 scale.
pub(crate) fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in x.chunks_exact(Q8_0_BLOCK) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend(f16::from_f32(d).to_le_bytes());
        out.extend(blk.iter().map(|v| (v * id).round() as i8 as u8));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q5_0_embedding_row() {
        let ty = GgmlType::from_u32(6);
        assert_eq!(ty.block(), Some((32, 22)));
        let mut data = [0u8; 44];
        data[22..24].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        data[24..28].copy_from_slice(&0x80000001u32.to_le_bytes());
        data[28] = 0x21;
        data[43] = 0xff;
        let mut values = [0.0; 32];
        row_to_f32(ty, &data, 32, 1, &mut values).unwrap();
        assert_eq!([values[0], values[15], values[16], values[31]], [0.5, -0.5, -7.0, 7.5]);
    }

    #[test]
    fn tokens_are_drawn_by_their_odds() {
        // Odds of 50, 30, 16, 3 and 1%: the first three make up 96%.
        let odds = [0.03f64, 0.5, 0.01, 0.16, 0.3];
        let logits: Vec<f32> = odds.iter().map(|p| p.ln() as f32).collect();
        let mut n = [0usize; 5];
        (0..100_000).for_each(|i| n[sample(&logits, 1.0, i as f64 / 1e5).unwrap()] += 1);
        for (n, want) in n.iter().zip([0.0, 0.5 / 0.96, 0.0, 0.16 / 0.96, 0.3 / 0.96]) {
            assert!((*n as f64 / 1e5 - want).abs() < 1e-4, "{n}, expected {want}");
        }
        // At half the temperature the odds are squared: 25, 9 and 2.56 of 36.66 are needed for 95%.
        let mut n = [0usize; 5];
        (0..100_000).for_each(|i| n[sample(&logits, 0.5, i as f64 / 1e5).unwrap()] += 1);
        for (n, want) in n.iter().zip([0.0, 25.0 / 36.56, 0.0, 2.56 / 36.56, 9.0 / 36.56]) {
            assert!((*n as f64 / 1e5 - want).abs() < 1e-4, "{n}, expected {want}");
        }
        assert_eq!(sample(&logits, 1e-3, 0.999999).unwrap(), 1);
        assert_eq!(sample(&[f32::NEG_INFINITY, 0.0], 2.0, 0.0).unwrap(), 1);
        assert!(sample(&[1.0, f32::NAN], 1.0, 0.5).is_err());
        assert!(sample(&[f32::INFINITY], 1.0, 0.5).is_err());
    }

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + b.abs())
    }

    #[test]
    fn iq4nl_low_nibbles_come_first() {
        let mut b = vec![0u8; 36];
        b[18..20].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        b[20] = 0xF0; // second block, byte 0: code 0 for value 0, code 15 for value 16
        let mut y = [9.0f32; 64];
        row_to_f32(GgmlType::IQ4NL, &b, 64, 0, &mut y).unwrap();
        assert!(y[..32].iter().all(|&v| v == 0.0));
        assert_eq!((y[32], y[48], y[33], y[49]), (-63.5, 56.5, -63.5, -63.5));
    }

    #[test]
    fn q8_0_roundtrip() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 10.0).collect();
        let q = quantize_q8_0(&x);
        assert_eq!(q.len(), 2 * Q8_0_BYTES);
        let mut y = vec![0.0; 64];
        dequant_q8_0(&q, &mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!(close(*a, *b, 0.01), "{a} vs {b}");
        }
    }

    #[test]
    fn matvec_q8_0_matches_f32() {
        let (rows, cols) = (37, 96);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0).collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let q = quantize_q8_0(&w);
        let mut out = vec![0.0; rows];
        matvec(GgmlType::Q8_0, &q, rows, cols, &x, &mut out).unwrap();
        for r in 0..rows {
            let exact: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!(close(out[r], exact, 0.02), "row {r}: {} vs {exact}", out[r]);
        }
    }

    #[test]
    fn rmsnorm_unit_weight_gives_unit_rms() {
        let x = [1.0, -2.0, 3.0, -4.0];
        let mut o = [0.0; 4];
        rmsnorm(&x, &[1.0; 4], 0.0, &mut o);
        let rms = (o.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!(close(rms, 1.0, 1e-5));
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0, 2.0, 3.0, 1000.0];
        softmax(&mut x);
        assert!(close(x.iter().sum(), 1.0, 1e-6));
        assert_eq!(argmax(&x), 3);
    }

    #[test]
    fn rope_keeps_length_and_is_identity_at_zero() {
        let mut h: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
        let orig = h.clone();
        rope(&mut h, 0, 4, 1e7);
        assert_eq!(h, orig);
        rope(&mut h, 5, 4, 1e7);
        let n0: f32 = orig[..4].iter().map(|v| v * v).sum();
        let n1: f32 = h[..4].iter().map(|v| v * v).sum();
        assert!(close(n0, n1, 1e-5));
        assert_eq!(&h[4..], &orig[4..]);
    }

    #[test]
    fn nvfp4_matches_the_official_weights() {
        // The first group of Inkling 2 Mini's first expert, as the GGUF file has it, and the same 16 values
        // from the official file, where the two values of a byte follow each other, low one first.
        let mut block = vec![0x75, 0, 0, 0, 0x32, 0x0f, 0x44, 0x5c, 0xac, 0x18, 0xc5, 0x1d];
        block.resize(36, 0);
        let official = [0xf2u8, 0xc4, 0x8c, 0xd5, 0x03, 0x54, 0x1a, 0x1c];
        let want: Vec<f32> = official.iter().flat_map(|b| [b & 15, b >> 4]).map(|q| 208.0 * NVFP4_VALUES[q as usize]).collect();
        let mut got = vec![0.0; 64];
        row_to_f32(GgmlType::NVFP4, &block, 64, 0, &mut got).unwrap();
        assert_eq!(got[..16], want[..]);
        assert!(got[16..].iter().all(|v| *v == 0.0));
        assert_eq!((e4m3(0), e4m3(1), e4m3(0x38), e4m3(0x7e), e4m3(0xb8)), (0.0, 1.0 / 512.0, 1.0, 448.0, -1.0));
    }
}
