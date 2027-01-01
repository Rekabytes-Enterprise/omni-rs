//! Inkling's experts on the CPU, for those that aren't on the card.
//!
//! Inputs are rounded to 8 bits, as for the other models (see `q8`). An NVFP4
//! code times two is a whole number, so its products are exact in int32.

use anyhow::{bail, ensure, Result};
use rayon::prelude::*;

use crate::gguf::GgmlType;
use crate::kquant::{q4k_scale_min, Q5K_BYTES};
use crate::ops::{e4m3, sigmoid};
use crate::q8::{self, quantize, Kernel, QVec};

/// Twice the values of the 16 codes.
const TWICE: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// One of an expert's two matrices.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub cols: usize,
    /// What the whole matrix is multiplied by.
    pub scale: f32,
}

/// An expert, and the tokens that use it with their weights.
pub struct Work<'a> {
    pub gate_up: Matrix<'a>,
    pub down: Matrix<'a>,
    pub users: Vec<(usize, f32)>,
}

/// Limits of the two halves of an expert.
#[derive(Clone, Copy)]
pub struct Caps {
    pub gate: f32,
    pub up: f32,
}

impl Caps {
    fn join(self, g: f32, u: f32) -> f32 {
        (g / self.gate).tanh() * self.gate * sigmoid(g) * (u / self.up).tanh() * self.up
    }
}

/// Bytes of a row, for the formats that experts come in.
pub fn row_bytes(ty: GgmlType, cols: usize) -> Result<usize> {
    let (values, bytes) = match ty {
        GgmlType::NVFP4 => (64, 36),
        GgmlType::Q5K => (256, Q5K_BYTES),
        GgmlType::Q8_0 => (q8::BLOCK, q8::BLOCK_BYTES),
        GgmlType::F32 => (1, 4),
        _ => bail!("experts in {ty:?} are not supported"),
    };
    ensure!(cols.is_multiple_of(values), "{ty:?} rows of {cols} values are not possible");
    Ok(cols / values * bytes)
}

/// The scales of all possible NVFP4 groups, halved because the codes are doubled.
static SCALES: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| std::array::from_fn(|b| e4m3(b as u8) / 2.0));

fn dot_nvfp4(row: &[u8], x: &QVec) -> f32 {
    let mut sum = 0.0;
    for (b, blk) in row.chunks_exact(36).enumerate() {
        for g in 0..4 {
            let q = &x.q[b * 64 + g * 16..][..16];
            let codes = &blk[4 + g * 8..][..8];
            let s: i32 = codes.iter().enumerate().map(|(j, c)| i32::from(TWICE[usize::from(c & 15)]) * i32::from(q[j]) + i32::from(TWICE[usize::from(c >> 4)]) * i32::from(q[j + 8])).sum();
            sum += SCALES[usize::from(blk[g])] * x.d[b * 2 + g / 2] * s as f32;
        }
    }
    sum
}

/// The scales and mins of the 8 sub-blocks of a Q5_K block: the block's f16 ones times the 6-bit ones.
fn q5k_scales(blk: &[u8]) -> [(f32, f32); 8] {
    let h = |i: usize| half::f16::from_le_bytes([blk[i], blk[i + 1]]).to_f32();
    let (scale, min) = (h(0), h(2));
    std::array::from_fn(|j| {
        let (s, m) = q4k_scale_min(&blk[4..16], j);
        (scale * f32::from(s), min * f32::from(m))
    })
}

fn dot_q5k(row: &[u8], x: &QVec) -> f32 {
    let mut sum = 0.0;
    for (b, blk) in row.chunks_exact(Q5K_BYTES).enumerate() {
        let (high, low) = (&blk[16..48], &blk[48..176]);
        for (j, (scale, min)) in q5k_scales(blk).into_iter().enumerate() {
            let at = b * 8 + j;
            let q = &x.q[at * 32..][..32];
            let s: i32 = (0..32).map(|l| i32::from((low[32 * (j / 2) + l] >> (4 * (j % 2))) & 15 | ((high[l] >> j) & 1) << 4) * i32::from(q[l])).sum();
            sum += x.d[at] * (scale * s as f32 - min * x.s32[at] as f32);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{q5k_scales, Wide, Q5K_BYTES, SCALES, TWICE};
    use crate::q8::QVec;
    use std::arch::x86_64::*;

    /// Sums of products of four neighbours. `a` is unsigned, and must be below 128, or a pair could overflow.
    #[target_feature(enable = "avx2")]
    unsafe fn four_avx2(a: __m256i, b: __m256i) -> __m256i {
        _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))
    }

    #[target_feature(enable = "avx2")]
    unsafe fn total(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(_mm_hadd_ps(s, s))
    }

    /// # Safety
    /// The CPU must have the features, `row` whole blocks and `x` as many values as the row.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn nvfp4_avx2(row: &[u8], x: &QVec) -> f32 {
        let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(TWICE.as_ptr().cast()));
        let low = _mm_set1_epi8(15);
        let mut acc = [_mm256_setzero_ps(); 2];
        for b in 0..row.len() / 36 {
            let blk = row.as_ptr().add(b * 36);
            for (i, acc) in acc.iter_mut().enumerate() {
                let codes = _mm_loadu_si128(blk.add(4 + i * 16).cast());
                let (lo, hi) = (_mm_and_si128(codes, low), _mm_and_si128(_mm_srli_epi16::<4>(codes), low));
                // The low codes of a group come before its high ones.
                let w = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
                let w = _mm256_shuffle_epi8(table, w);
                let v = _mm256_loadu_si256(x.q.as_ptr().add(b * 64 + i * 32).cast());
                let s = four_avx2(_mm256_sign_epi8(w, w), _mm256_sign_epi8(v, w));
                let d = *x.d.get_unchecked(b * 2 + i);
                let (s0, s1) = (SCALES[usize::from(*blk.add(2 * i))], SCALES[usize::from(*blk.add(2 * i + 1))]);
                let d = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0)));
                *acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), *acc);
            }
        }
        total(_mm256_add_ps(acc[0], acc[1]))
    }

    /// # Safety
    /// As above.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q5k_avx2(row: &[u8], x: &QVec) -> f32 {
        let (low, bit) = (_mm256_set1_epi8(15), _mm256_set1_epi8(16));
        let (mut acc, mut mins) = (_mm256_setzero_ps(), 0.0);
        for b in 0..row.len() / Q5K_BYTES {
            let blk = &row[b * Q5K_BYTES..(b + 1) * Q5K_BYTES];
            let high = _mm256_loadu_si256(blk.as_ptr().add(16).cast());
            for (j, (scale, min)) in q5k_scales(blk).into_iter().enumerate() {
                let codes = _mm256_loadu_si256(blk.as_ptr().add(48 + 32 * (j / 2)).cast());
                let codes = if j % 2 == 0 { codes } else { _mm256_srli_epi16::<4>(codes) };
                // Bit j of each high byte, as 16.
                let mask = _mm256_set1_epi8((1u8 << j) as i8);
                let fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(high, mask), mask), bit);
                let w = _mm256_or_si256(_mm256_and_si256(codes, low), fifth);
                let at = b * 8 + j;
                let s = four_avx2(w, _mm256_loadu_si256(x.q.as_ptr().add(at * 32).cast()));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(scale * x.d[at]), _mm256_cvtepi32_ps(s), acc);
                mins += min * x.d[at] * x.s32[at] as f32;
            }
        }
        total(acc) - mins
    }

    /// How far ahead weights are fetched from RAM, in bytes. The CPU itself stops at the end of a page.
    const AHEAD: usize = 2048;

    /// `nvfp4_avx2` for 64 values at a time.
    ///
    /// # Safety
    /// The CPU must have the features, `row` whole blocks and `x` as many values as the row.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn nvfp4_wide(row: &[u8], q: &QVec, x: &Wide) -> f32 {
        // The codes' doubled values plus 12, so that they are unsigned. `x.start` takes the 12 off again.
        let table: [i8; 16] = std::array::from_fn(|i| TWICE[i] + 12);
        let table = _mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast()));
        let low = _mm512_set1_epi8(15);
        // Every 8 codes twice: the low halves come before the high ones.
        let (twice, shift) = (_mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_setr_epi64(0, 4, 0, 4, 0, 4, 0, 4));
        // Scale g, in the highest byte of the 4 sums of group g.
        let to_top = _mm512_broadcast_i32x4(_mm_set_epi8(0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1));
        let group = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let bits = _mm512_set1_epi32(0x87F0_0000u32 as i32);
        let mut acc = [_mm512_setzero_ps(); 2];
        for b in 0..row.len() / 36 {
            let blk = row.as_ptr().add(b * 36);
            _mm_prefetch::<_MM_HINT_T0>(blk.wrapping_add(AHEAD).cast());
            let codes = _mm512_permutexvar_epi64(twice, _mm512_castsi256_si512(_mm256_loadu_si256(blk.add(4).cast())));
            let w = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srlv_epi64(codes, shift), low));
            let s = _mm512_dpbusd_epi32(_mm512_loadu_si512(x.start.as_ptr().add(b * 16).cast()), w, _mm512_loadu_si512(q.q.as_ptr().add(b * 64).cast()));
            // An 8-bit float's bits at a float's place are its value times 2^-120, which `x.by` makes up for.
            let bytes = _mm512_srlv_epi32(_mm512_set1_epi32(blk.cast::<i32>().read_unaligned()), _mm512_slli_epi32::<3>(group));
            let scale = _mm512_and_si512(_mm512_srai_epi32::<4>(_mm512_shuffle_epi8(bytes, to_top)), bits);
            let d = _mm512_mul_ps(_mm512_castsi512_ps(scale), _mm512_loadu_ps(x.by.as_ptr().add(b * 16)));
            acc[b % 2] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(s), acc[b % 2]);
        }
        _mm512_reduce_add_ps(_mm512_add_ps(acc[0], acc[1]))
    }

    /// `q5k_avx2` for 64 values at a time.
    ///
    /// # Safety
    /// As above.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn q5k_wide(row: &[u8], x: &QVec) -> f32 {
        let (low, bit) = (_mm512_set1_epi8(15), _mm512_set1_epi8(16));
        let (mut acc, mut mins) = (_mm512_setzero_ps(), 0.0);
        let halves = |a: f32, b: f32| _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(a), _mm512_set1_ps(b));
        for b in 0..row.len() / Q5K_BYTES {
            let blk = &row[b * Q5K_BYTES..(b + 1) * Q5K_BYTES];
            (0..3).for_each(|i| _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(AHEAD + 64 * i).cast()));
            let high = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk.as_ptr().add(16).cast()));
            let scales = q5k_scales(blk);
            for j in 0..4 {
                let codes = _mm256_loadu_si256(blk.as_ptr().add(48 + 32 * j).cast());
                let codes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(codes), _mm256_srli_epi16::<4>(codes));
                // Bits 2j and 2j + 1 of each high byte, as 16.
                let mask = _mm512_mask_blend_epi8(!0 << 32, _mm512_set1_epi8(1 << (2 * j)), _mm512_set1_epi8((2u8 << (2 * j)) as i8));
                let codes = _mm512_and_si512(codes, low);
                let w = _mm512_mask_add_epi8(codes, _mm512_test_epi8_mask(high, mask), codes, bit);
                let at = b * 8 + 2 * j;
                let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512(x.q.as_ptr().add(at * 32).cast()));
                let ((s0, m0), (s1, m1)) = (scales[2 * j], scales[2 * j + 1]);
                acc = _mm512_fmadd_ps(halves(s0 * x.d[at], s1 * x.d[at + 1]), _mm512_cvtepi32_ps(s), acc);
                mins += m0 * x.d[at] * x.s32[at] as f32 + m1 * x.d[at + 1] * x.s32[at + 1] as f32;
            }
        }
        _mm512_reduce_add_ps(acc) - mins
    }
}

/// What `nvfp4_wide` needs of an input, for each sum of 4 products.
struct Wide {
    /// -12 times the sum of the 4 values.
    start: Vec<i32>,
    /// The values' scale, times 2^120, and halved because the codes are doubled.
    by: Vec<f32>,
}

impl Wide {
    fn new(x: &QVec) -> Self {
        let start = x.q.chunks_exact(4).map(|v| -12 * v.iter().map(|&v| i32::from(v)).sum::<i32>()).collect();
        Self { start, by: x.d.iter().flat_map(|d| [d * 2f32.powi(119); 8]).collect() }
    }
}

/// Whether the CPU has the kernels for 64 values at a time.
static WIDE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni");
    #[cfg(not(target_arch = "x86_64"))]
    false
});

/// Inputs of a product, as each format needs them.
enum Input {
    Exact(Vec<f32>),
    Rounded(QVec, Option<Wide>),
}

impl Input {
    fn new(ty: GgmlType, x: &[f32]) -> Self {
        if ty == GgmlType::F32 {
            return Self::Exact(x.to_vec());
        }
        let q = quantize(x);
        let wide = (*WIDE && ty == GgmlType::NVFP4).then(|| Wide::new(&q));
        Self::Rounded(q, wide)
    }
}

/// `kernel` must be one that this CPU supports.
fn dot(kernel: Kernel, ty: GgmlType, row: &[u8], x: &Input) -> f32 {
    let (x, wide) = match x {
        Input::Exact(x) => return row.chunks_exact(4).zip(x).map(|(b, x)| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * x).sum(),
        Input::Rounded(x, wide) => (x, wide),
    };
    match (ty, kernel) {
        // SAFETY: the caller checked the CPU, and `experts` the sizes.
        #[cfg(target_arch = "x86_64")]
        (GgmlType::NVFP4, Kernel::Vnni) if wide.is_some() => wide.as_ref().map_or(0.0, |w| unsafe { x86::nvfp4_wide(row, x, w) }),
        #[cfg(target_arch = "x86_64")]
        (GgmlType::Q5K, Kernel::Vnni) if *WIDE => unsafe { x86::q5k_wide(row, x) },
        #[cfg(target_arch = "x86_64")]
        (GgmlType::NVFP4, Kernel::Vnni | Kernel::Avx2) => unsafe { x86::nvfp4_avx2(row, x) },
        #[cfg(target_arch = "x86_64")]
        (GgmlType::Q5K, Kernel::Vnni | Kernel::Avx2) => unsafe { x86::q5k_avx2(row, x) },
        (GgmlType::NVFP4, _) => dot_nvfp4(row, x),
        (GgmlType::Q5K, _) => dot_q5k(row, x),
        _ => q8::dot(kernel, row, x),
    }
}

/// Rows that one thread takes at a time.
const ROWS: usize = 64;

/// Adds the experts' weighted outputs to `out`, which has a row for each row of
/// `h`. Both are `hidden` wide, and experts are `ff` wide inside.
pub fn experts(work: &[Work], h: &[f32], hidden: usize, ff: usize, caps: Caps, out: &mut [f32]) -> Result<()> {
    let kernel = match q8::active() {
        Kernel::Reference => Kernel::Int8,
        k => k,
    };
    for w in work {
        for (m, rows, cols) in [(w.gate_up, 2 * ff, hidden), (w.down, hidden, ff)] {
            ensure!(m.cols == cols && m.data.len() == rows * row_bytes(m.ty, cols)?, "an expert's matrix has {} bytes, which is not {rows} x {cols} in {:?}", m.data.len(), m.ty);
        }
    }
    ensure!(h.len() == out.len() && work.iter().flat_map(|w| &w.users).all(|&(t, _)| (t + 1) * hidden <= h.len()), "an expert's input is missing");
    // A row of results for each row of the matrix, with a value per input.
    let run = |m: &Matrix, rows: usize, inputs: &[Input]| -> Vec<f32> {
        let rb = m.data.len() / rows;
        let mut y = vec![0.0; rows * inputs.len()];
        y.par_chunks_mut(ROWS * inputs.len()).enumerate().for_each(|(c, y)| {
            for (i, o) in y.chunks_exact_mut(inputs.len()).enumerate() {
                let row = &m.data[(c * ROWS + i) * rb..(c * ROWS + i + 1) * rb];
                o.iter_mut().zip(inputs).for_each(|(o, x)| *o = m.scale * dot(kernel, m.ty, row, x));
            }
        });
        y
    };
    let done: Vec<Vec<f32>> = work
        .par_iter()
        .map(|w| {
            let n = w.users.len();
            let inputs: Vec<Input> = w.users.iter().map(|&(t, _)| Input::new(w.gate_up.ty, &h[t * hidden..(t + 1) * hidden])).collect();
            let both = run(&w.gate_up, 2 * ff, &inputs);
            let mids: Vec<Input> = (0..n).map(|u| Input::new(w.down.ty, &(0..ff).into_par_iter().with_min_len(ROWS).map(|i| caps.join(both[i * n + u], both[(ff + i) * n + u])).collect::<Vec<_>>())).collect();
            run(&w.down, hidden, &mids)
        })
        .collect();
    for (w, y) in work.iter().zip(&done) {
        let n = w.users.len();
        for (u, &(t, share)) in w.users.iter().enumerate() {
            out[t * hidden..(t + 1) * hidden].iter_mut().enumerate().for_each(|(i, o)| *o += share * y[i * n + u]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::row_to_f32;

    fn noise(n: usize, seed: u32) -> impl Iterator<Item = u32> {
        let mut s = seed;
        (0..n).map(move |_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        })
    }

    /// Random weights that are valid in `ty`, `cols` to a row.
    pub(crate) fn weights(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
        let mut d: Vec<u8> = noise(rows * row_bytes(ty, cols).unwrap(), seed).map(|v| (v >> 9) as u8).collect();
        let small = |v: u8| half::f16::from_f32(0.001 + f32::from(v) * 1e-5).to_le_bytes();
        match ty {
            GgmlType::NVFP4 => d.chunks_exact_mut(36).for_each(|b| b[..4].iter_mut().for_each(|s| *s = 40 + *s % 24)),
            GgmlType::Q5K => d.chunks_exact_mut(Q5K_BYTES).for_each(|b| {
                let (s, m) = (small(b[0]), small(b[2]));
                b[..4].copy_from_slice(&[s[0], s[1], m[0], m[1]]);
            }),
            GgmlType::Q8_0 => d.chunks_exact_mut(34).for_each(|b| {
                let s = small(b[0]);
                b[..2].copy_from_slice(&s);
            }),
            _ => d = noise(rows * cols, seed).flat_map(|v| ((v % 1000) as f32 / 1000.0 - 0.5).to_le_bytes()).collect(),
        }
        d
    }

    #[test]
    fn kernels_match_the_exact_weights() {
        const COLS: usize = 768;
        let x: Vec<f32> = noise(COLS, 5).map(|v| (v % 2001) as f32 / 1000.0 - 1.0).collect();
        for ty in [GgmlType::NVFP4, GgmlType::Q5K, GgmlType::Q8_0] {
            let (d, rb) = (weights(ty, 20, COLS, 77), row_bytes(ty, COLS).unwrap());
            let input = Input::new(ty, &x);
            for r in 0..20 {
                let mut w = vec![0.0; COLS];
                row_to_f32(ty, &d, COLS, r, &mut w).unwrap();
                let want: f32 = w.iter().zip(&x).map(|(w, x)| w * x).sum();
                let size = w.iter().zip(&x).map(|(w, x)| (w * x).powi(2)).sum::<f32>().sqrt();
                let row = &d[r * rb..(r + 1) * rb];
                let plain = dot(Kernel::Int8, ty, row, &input);
                assert!((plain - want).abs() < 0.03 * size, "{ty:?} row {r}: {plain}, not {want}");
                for k in [Kernel::Avx2, Kernel::Vnni].into_iter().filter(|k| q8::supported(*k)) {
                    let got = dot(k, ty, row, &input);
                    assert!((got - plain).abs() < 1e-4 * size, "{ty:?} row {r}, {k:?}: {got}, not {plain}");
                }
            }
        }
    }

    /// OMNI_INKLING=model.gguf cargo test --release bench_missed -- --ignored --nocapture
    #[test]
    #[ignore = "needs the model file"]
    fn bench_missed() {
        crate::q8::init_threads(4).unwrap();
        let file = crate::gguf::GgufFile::open(std::path::Path::new(&std::env::var("OMNI_INKLING").unwrap())).unwrap();
        let (hidden, ff, n) = (2304, 1152, 128);
        let h: Vec<f32> = noise(hidden, 3).map(|v| (v % 2001) as f32 / 1000.0 - 1.0).collect();
        let caps = Caps { gate: 4.0, up: 25.0 };
        for (layer, missed) in [(7, 1), (7, 2), (7, 4), (20, 2)] {
            let part = |s: &str, cols: usize| {
                let (t, d) = file.tensor_data(&format!("blk.{layer}.ffn_{s}_exps.weight")).unwrap();
                (0..n).map(|e| Matrix { data: &d[e * d.len() / n..(e + 1) * d.len() / n], ty: t.ty, cols, scale: 1.0 }).collect::<Vec<_>>()
            };
            let (up, down) = (part("gate_up", hidden), part("down", ff));
            let mut out = vec![0.0; hidden];
            let mut times = vec![];
            // The first round reads the file.
            for _ in 0..4 {
                let t = std::time::Instant::now();
                for e in (0..n).step_by(missed) {
                    let work: Vec<Work> = (e..e + missed).map(|e| Work { gate_up: up[e], down: down[e], users: vec![(0, 1.0)] }).collect();
                    experts(&work, &h, hidden, ff, caps, &mut out).unwrap();
                }
                times.push(t.elapsed().as_secs_f64() * 1e3 / n as f64);
            }
            println!("layer {layer}, {missed} at a time: {times:.3?} ms per expert of {:.1} MB", (up[0].data.len() + down[0].data.len()) as f64 / 1e6);
        }
    }
}
