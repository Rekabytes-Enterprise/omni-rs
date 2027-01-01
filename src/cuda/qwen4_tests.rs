//! Each part of Qwen4 on the GPU against the CPU reference, on a small random
//! model with GPU-sized heads. Without a CUDA device the tests do nothing.

use std::io::Write;

use half::{bf16, f16};

use super::*;
use crate::gguf::{GgmlType, Header, TensorInfo, Value};
use crate::ops::quantize_q8_0;
use crate::qwen4::{needs, Place};
use crate::reference::{Reference, State};

/// Repeatable random numbers.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn uniform(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32
    }

    fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.uniform()).sum::<f32>() - 6.0
    }

    fn rows(&mut self, n: usize, dim: usize) -> Rows {
        Rows { dim, data: (0..n * dim).map(|_| self.normal()).collect() }
    }
}

fn metadata() -> std::collections::BTreeMap<String, Value> {
    let mut m = std::collections::BTreeMap::new();
    m.insert("general.architecture".to_string(), Value::Str("qwen4exp".into()));
    let mut set = |k: &str, v| m.insert(format!("qwen4exp.{k}"), v);
    for (k, v) in [
        ("block_count", 4),
        ("context_length", 8192),
        ("embedding_length", 256),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("expert_count", 16),
        ("expert_used_count", 4),
        ("expert_feed_forward_length", 256),
        ("expert_shared_feed_forward_length", 256),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 4),
        ("ssm.time_step_rank", 8),
        ("ssm.inner_size", 1024),
        ("full_attention_interval", 4),
        ("rope.dimension_count", 32),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 32),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 256),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 2),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 5),
        ("embedding_length_per_layer_input", 64),
    ] {
        set(k, Value::U32(v));
    }
    set("rope.freq_base", Value::F32(1e7));
    set("attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    let mut list = |k: &str, v: &[u64]| set(k, Value::Array(v.iter().map(|&v| Value::U64(v)).collect()));
    list("attention.recurrent_layers", &[1, 1, 1, 0]);
    list("attention.compress_ratios", &[0, 0, 0, 4]);
    list("rope.dimension_sections", &[6, 5, 5, 0]);
    list("ple.layers", &[1]);
    list("ple.layer_multipliers", &[23703573157769, 20109073645365, 8052911324071]);
    list("ple.head_offsets", &[0, 101, 204, 311]);
    list("ple.head_vocab_sizes", &[101, 103, 107, 109]);
    m
}

/// A random model in the formats of the real file.
fn model() -> &'static GgufFile {
    static FILE: std::sync::OnceLock<GgufFile> = std::sync::OnceLock::new();
    FILE.get_or_init(|| build(metadata()))
}

/// Another one, with an MTP block.
fn model_mtp() -> &'static GgufFile {
    static FILE: std::sync::OnceLock<GgufFile> = std::sync::OnceLock::new();
    FILE.get_or_init(|| {
        let mut m = metadata();
        m.insert("qwen4exp.block_count".into(), Value::U32(5));
        m.insert("qwen4exp.nextn_predict_layers".into(), Value::U32(1));
        for (k, v) in [("recurrent_layers", 0), ("compress_ratios", 4)] {
            let Some(Value::Array(a)) = m.get_mut(&format!("qwen4exp.attention.{k}")) else { unreachable!() };
            a.push(Value::U64(v));
        }
        build(m)
    })
}

fn build(meta: std::collections::BTreeMap<String, Value>) -> GgufFile {
    {
        let embed = TensorInfo { name: "token_embd.weight".into(), dims: vec![256, 512], ty: GgmlType::Q8_0, offset: 0, part: 0 };
        let h = Header { version: 3, metadata: meta.clone(), tensors: vec![embed], data_offsets: vec![0] };
        let cfg = ModelConfig::from_header(&h).unwrap();
        let mut list: Vec<(String, Vec<u64>, Place)> = needs(&cfg, cfg.qwen4.as_ref().unwrap()).into_iter().map(|n| (n.names[0].clone(), n.dims[0].clone(), n.place)).collect();
        list.push((NGRAM_TABLE.into(), vec![64, 420], Place::Disk));

        let mut rng = Rng(1);
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let mut head = [&b"GGUF"[..], &3u32.to_le_bytes(), &(list.len() as u64).to_le_bytes(), &(meta.len() as u64).to_le_bytes()].concat();
        for (k, v) in &meta {
            head.extend(text(k));
            match v {
                Value::Str(s) => head.extend([&8u32.to_le_bytes()[..], &text(s)].concat()),
                Value::U32(v) => head.extend([4u32.to_le_bytes(), v.to_le_bytes()].concat()),
                Value::F32(v) => head.extend([6u32.to_le_bytes(), v.to_le_bytes()].concat()),
                Value::Array(a) => {
                    head.extend([&9u32.to_le_bytes()[..], &10u32.to_le_bytes(), &(a.len() as u64).to_le_bytes()].concat());
                    a.iter().for_each(|v| head.extend(v.as_u64().unwrap().to_le_bytes()));
                }
                _ => unreachable!(),
            }
        }
        let mut data = Vec::new();
        for (name, dims, place) in &list {
            let n = dims.iter().product::<u64>() as usize;
            let cols = dims[0] as usize;
            let mut values = |f: &mut dyn FnMut(&mut Rng) -> f32| (0..n).map(|_| f(&mut rng)).collect::<Vec<f32>>();
            let spread = 1.5 / (cols as f32).sqrt();
            let f32s = |v: Vec<f32>| (0u32, v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            let bf16_name = ["hc_ffn_", "output_hc_", "ssm_beta_alpha", "indexer", "ple_conv1d"].iter().any(|s| name.contains(s));
            let four_bit = *place == Place::Expert && name.starts_with("blk.4.") || ["blk.4.hc_ffn_down", "blk.4.hc_ffn_up", "eh_proj", "hc_head_down", "hc_head_up"].iter().any(|s| name.contains(s));
            let (ty, bytes) = if four_bit {
                let mut b: Vec<u8> = (0..n / 32 * 18).map(|_| rng.next() as u8).collect();
                b.chunks_exact_mut(18).for_each(|b| b[..2].copy_from_slice(&f16::from_f32(spread / 5.0).to_le_bytes()));
                (2, b)
            } else if *place == Place::Expert {
                // Any bytes are valid Q4_K once the two scales are sensible.
                let mut b: Vec<u8> = (0..n / 256 * 144).map(|_| rng.next() as u8).collect();
                for blk in b.chunks_exact_mut(144) {
                    blk[..2].copy_from_slice(&f16::from_f32(5e-4).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(3.7e-3).to_le_bytes());
                }
                (12, b)
            } else if *place == Place::Disk {
                let mut b: Vec<u8> = (0..n / 32 * 18).map(|_| rng.next() as u8).collect();
                b.chunks_exact_mut(18).for_each(|b| b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()));
                (20, b)
            } else if name.contains("norm") {
                f32s(values(&mut |r| 1.0 + 0.3 * r.normal()))
            } else if name.ends_with("ssm_a") {
                f32s(values(&mut |r| -(-3.0 * r.uniform()).exp()))
            } else if name.contains("conv1d") && !bf16_name || dims.len() == 1 || name.ends_with("ffn_gate_inp.weight") {
                f32s(values(&mut |r| spread.min(0.7) * r.normal()))
            } else if bf16_name {
                (30, values(&mut |r| spread * r.normal()).iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect())
            } else {
                (8, quantize_q8_0(&values(&mut |r| spread * r.normal())))
            };
            head.extend(text(name));
            head.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| head.extend(d.to_le_bytes()));
            head.extend(ty.to_le_bytes());
            head.extend((data.len() as u64).to_le_bytes());
            data.extend(bytes);
            data.resize(data.len().next_multiple_of(32), 0);
        }
        head.resize(head.len().next_multiple_of(32), 0);
        let path = std::env::temp_dir().join(format!("omni-gpu-test-{}-{}.gguf", std::process::id(), meta.len()));
        std::fs::File::create(&path).unwrap().write_all(&[head, data].concat()).unwrap();
        let file = GgufFile::open(&path).unwrap();
        // The open mapping keeps the data.
        std::fs::remove_file(&path).unwrap();
        file
    }
}

/// The model on the GPU, with `experts` of 16 in VRAM per layer, all loaded.
fn gpu(experts: usize) -> Option<Qwen4Gpu> {
    gpu_of(model(), experts, None)
}

/// With an MTP block and room for 3 guesses.
fn gpu_mtp(experts: usize) -> Option<Qwen4Gpu> {
    gpu_of(model_mtp(), experts, Some((model_mtp(), 3)))
}

fn gpu_of(file: &'static GgufFile, experts: usize, mtp: Option<(&'static GgufFile, usize)>) -> Option<Qwen4Gpu> {
    if !cudarc::driver::CudaContext::device_count().is_ok_and(|n| n > 0) {
        eprintln!("no CUDA device: nothing tested");
        return None;
    }
    let g = Qwen4Gpu::new(file, Options { vram: 8_000_000_000, context: 8192, experts: Some(experts), mtp, pin: 0, profile: false }).unwrap();
    {
        let mut ec = g.gpu.experts.lock().unwrap();
        for (layer, e) in (0..4 + mtp.iter().len()).flat_map(|l| (0..experts).map(move |e| (l, e))) {
            g.gpu.load_expert(ec.as_mut().unwrap(), layer, e, e).unwrap();
        }
    }
    Some(g)
}

fn reference() -> Reference<'static> {
    Reference::new(model()).unwrap().round_like_gpu().unwrap()
}

/// Largest difference, relative to the size of the expected values.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
    assert!(size > 0.0 && got.iter().all(|v| v.is_finite()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / size
}

#[track_caller]
fn same(what: &str, got: &[f32], want: &[f32], limit: f32) {
    let e = error(got, want);
    println!("{what}: {e:.1e}");
    assert!(e < limit, "{what}: off by {e:.1e}, limit {limit:.0e}");
}

/// As `same`, for each row of `dim` values. Rounding can turn a near tie between two
/// experts or two blocks around, which changes one token's output: up to `turned` may differ.
#[track_caller]
fn same_rows(what: &str, got: &[f32], want: &[f32], dim: usize, limit: f32, turned: usize) {
    let mut e: Vec<f32> = got.chunks_exact(dim).zip(want.chunks_exact(dim)).map(|(a, b)| error(a, b)).collect();
    e.sort_by(f32::total_cmp);
    let far = e.iter().filter(|e| **e >= limit).count();
    println!("{what}: {far} of {} rows off by {limit:.0e}, half within {:.1e}, worst {:.1e}", e.len(), e[e.len() / 2], e[e.len() - 1]);
    assert!(got.len() == want.len() && far <= turned, "{what}: {far} of {} rows off by {limit:.0e}", e.len());
}

const CHUNKS: [usize; 6] = [1, 2, 5, 40, 1, 17];

/// The limit for a pass over `n` tokens. From GEMM_FROM tokens on, the tensor cores
/// round weights and inputs to 11 bits, and what a chat keeps from such a pass stays so.
struct Limit { exact: f32, rounded: f32, now: f32 }

impl Limit {
    fn new(exact: f32, rounded: f32) -> Limit {
        Limit { exact, rounded, now: exact }
    }
    fn after(&mut self, n: usize) -> f32 {
        if n >= GEMM_FROM { self.now = self.rounded }
        self.now
    }
    fn restart(&mut self) {
        self.now = self.exact;
    }
}

/// The tensor-core products do what they say: round each weight and each scaled input to
/// 11 bits once, and nothing worse.
#[test]
fn tiles_only_round() {
    let Some(g) = gpu(1) else { return };
    let round = |v: f32| f16::from_f32(v).to_f32() as f64;
    let (rows, cols, n) = (130, 512, 131);
    let mut rng = Rng(61);
    let s = &g.gpu.stream;
    let x = rng.rows(n + 3, cols).data;
    // The rows of x that the tokens use: some twice, some never.
    let tok: Vec<i32> = (0..n).map(|_| (rng.next() as usize % (n + 3)) as i32).collect();
    for ty in [WType::F32, WType::Q4K, WType::Q6K, WType::Q8] {
        let (ty_i, row_bytes) = layout(ty, cols).unwrap();
        // Weights as stored, and as the kernel should see them, times UP = 256.
        let mut bytes = vec![0u8; rows * row_bytes];
        let mut w = vec![0.0f32; rows * cols];
        match ty {
            WType::F32 => {
                w = rng.rows(rows, cols).data.iter().map(|v| v * 0.1).collect();
                bytes = w.iter().flat_map(|v| v.to_le_bytes()).collect();
                w.iter_mut().for_each(|v| *v = round(*v * 256.0) as f32);
            }
            WType::Q4K => {
                bytes.iter_mut().for_each(|b| *b = rng.next() as u8);
                for b in bytes.chunks_exact_mut(144) {
                    b[..2].copy_from_slice(&f16::from_f32(3e-4).to_le_bytes());
                    b[2..4].copy_from_slice(&f16::from_f32(2e-3).to_le_bytes());
                }
                crate::kquant::dequant_q4k(&bytes, &mut w);
                w.iter_mut().for_each(|v| *v = round(*v * 256.0) as f32);
            }
            WType::Q6K => {
                bytes.iter_mut().for_each(|b| *b = rng.next() as u8);
                for b in bytes.chunks_exact_mut(210) {
                    b[208..].copy_from_slice(&f16::from_f32(3e-5).to_le_bytes());
                }
                crate::kquant::dequant_q6k(&bytes, &mut w);
                w.iter_mut().for_each(|v| *v = round(*v * 256.0) as f32);
            }
            _ => {
                bytes.iter_mut().for_each(|b| *b = rng.next() as u8);
                for (b, w) in bytes.chunks_exact_mut(34).zip(w.chunks_exact_mut(32)) {
                    let d = 1e-4 + (rng.next() % 1000) as f32 * 1e-6;
                    b[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                    let d = f16::from_f32(d).to_f32() * 256.0;
                    w.iter_mut().zip(&b[2..]).for_each(|(w, b)| *w = round(*b as i8 as f32 * d) as f32);
                }
            }
        }
        let (wd, xd, td) = (s.clone_htod(&bytes).unwrap(), g.send(&x).unwrap(), s.clone_htod(&tok).unwrap());
        let h = g.halves(&xd.slice(..), n + 3, cols).unwrap();
        let mut y = s.alloc_zeros::<f32>(n * rows).unwrap();
        {
            let ((w, _a), (xp, _b), (sp, _c), (tp, _d), (yp, _e)) = (wd.device_ptr(s), h.x.device_ptr(s), h.scale.device_ptr(s), td.device_ptr(s), y.device_ptr_mut(s));
            let mut tiles = vec![];
            for from in (0..n).step_by(TILE) {
                for row in (0..rows).step_by(TILE) {
                    tiles.push(Tile16 {
                        w: w + (row * row_bytes) as u64,
                        x: xp,
                        scale: sp,
                        tok: tp + from as u64 * 4,
                        y: yp + ((from * rows + row) * 4) as u64,
                        rows: TILE.min(rows - row) as i32,
                        n: TILE.min(n - from) as i32,
                        cols: cols as i32,
                        stride: rows as i32,
                        to: cols as i32,
                        ty: ty_i,
                        ..Default::default()
                    });
                }
            }
            // SAFETY: the tiles cover the buffers made above.
            unsafe { g.gemm16(&tiles) }.unwrap();
        }
        let mut want = vec![];
        for &t in &tok {
            let row = &x[t as usize * cols..][..cols];
            let top = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let xr: Vec<f64> = row.iter().map(|v| round(v * (1.0 / top))).collect();
            want.extend(w.chunks_exact(cols).map(|w| (w.iter().zip(&xr).map(|(w, x)| *w as f64 * x).sum::<f64>() * top as f64 / 256.0) as f32));
        }
        same(&format!("{ty:?} tiles"), &g.fetch(&y).unwrap(), &want, 3e-5);
    }
}

#[test]
fn hyper_connections() {
    let (Some(g), r) = (gpu(1), reference()) else { return };
    let mut rng = Rng(2);
    for n in [1, 3, 40] {
        for block in ["attn", "ffn"] {
            let mut x = rng.rows(n, 1024);
            let mut xd = g.send(&x.data).unwrap();
            let (h, share) = g.mix_block(2, block, &xd.slice(..), n).unwrap();
            let (h_want, share_want) = r.mix_block(2, block, &x).unwrap();
            let limit = if n < GEMM_FROM { 1e-5 } else { 1e-3 };
            same("mix", &g.fetch(&h).unwrap(), &h_want.data, limit);
            same("shares", &g.fetch(&share).unwrap(), &share_want.data, limit);
            g.combine(&mut xd.slice_mut(..), &h.slice(..), &share.slice(..), n).unwrap();
            r.combine(&mut x, &h_want, &share_want);
            same("combine", &g.fetch(&xd).unwrap(), &x.data, limit);
        }
    }
}

#[test]
fn deltanet() {
    let (Some(mut g), r) = (gpu(1), reference()) else { return };
    let (mut rng, mut st) = (Rng(3), r.state());
    let mut limit = Limit::new(1e-4, 5e-3);
    // Batches of 8 use every kernel but the rounding ones.
    for n in [8; 12].into_iter().chain([0]).chain(CHUNKS) {
        if n == 0 {
            g.reset().unwrap();
            st = r.state();
            limit.restart();
            continue;
        }
        let x = rng.rows(n, 256);
        let y = g.deltanet(0, &g.send(&x.data).unwrap(), n).unwrap();
        same("DeltaNet", &g.fetch(&y).unwrap(), &r.deltanet(0, &x, &mut st.layers[0]).unwrap().data, limit.after(n));
    }
}

/// Cached keys and values, read back from the pages: [key or value][token][head * 256].
fn cached(g: &Qwen4Gpu, layer: usize) -> [Vec<f32>; 2] {
    let row = 2 * HEAD;
    let mut out = [vec![], vec![]];
    for (p, page) in g.kv[&layer].pages.iter().enumerate() {
        let b = page.read(&g.gpu, page_bytes(2, 128)).unwrap();
        let here = (g.pos - p * PAGE_TOKENS).min(PAGE_TOKENS);
        for (z, out) in out.iter_mut().enumerate() {
            for i in z * PAGE_TOKENS * row..(z * PAGE_TOKENS + here) * row {
                let at = 2 * PAGE_TOKENS * row + i / 32 * 2;
                out.push(b[i] as i8 as f32 * f16::from_le_bytes([b[at], b[at + 1]]).to_f32());
            }
        }
    }
    out
}

/// Also crosses into the second KV page. A cached value close to a half step can
/// round either way, and one such value moves an output by about 1e-3.
#[test]
fn attention() {
    // Batches of 8 use every kernel but the rounding ones.
    attention_in(vec![8; 197]);
    attention_in(CHUNKS.into_iter().chain([512, 512, 440, 1, 33]).collect());
}

fn attention_in(chunks: Vec<usize>) {
    let (Some(mut g), r) = (gpu(1), reference()) else { return };
    let (mut rng, mut st) = (Rng(4), r.state());
    let (mut limit, mut turned) = (Limit::new(3e-3, 3e-2), 0);
    for n in chunks {
        let limit = limit.after(n);
        let x = rng.rows(n, 256);
        let xd = g.send(&x.data).unwrap();
        let y = g.attention(3, &xd, g.pos, n).unwrap();
        same_rows(&format!("attention at {}", g.pos), &g.fetch(&y).unwrap(), &r.attention(3, &x, g.pos, &mut st.layers[3]).unwrap().data, 256, limit, if limit > 3e-3 { n.div_ceil(20) } else { 0 });
        g.pos += n;
        // The picked blocks themselves.
        let Some(picked) = g.pick(3, &xd, g.pos - n, n).unwrap() else { continue };
        let picked = g.gpu.stream.clone_dtoh(&picked).unwrap();
        let mut q = r.norm("blk.3.indexer.q_norm.weight", &r.mul("blk.3.indexer.q_proj.weight", &x).unwrap(), 128).unwrap();
        let crate::reference::LayerState::Attention { index, .. } = &st.layers[3] else { unreachable!() };
        for (t, got) in picked.chunks_exact(64).enumerate() {
            let seen = g.pos - n + t + 1;
            q.row_mut(t).chunks_exact_mut(128).for_each(|h| r.rope(h, seen - 1));
            let want: Vec<i32> = r.select(q.row(t), index, seen).unwrap().chunks_exact(4).map(|c| c[0] as i32 / 4).collect();
            if limit > 3e-3 {
                turned += usize::from(got[..want.len().min(64)] != want[..want.len().min(64)]);
            } else {
                assert_eq!(got[..want.len().min(64)], want[..want.len().min(64)], "blocks read at position {}", seen - 1);
            }
        }
    }
    println!("{turned} of {} tokens read other blocks", g.pos);
    assert!(turned < g.pos / 25);
    assert_eq!(g.kv[&3].pages.len(), 2);
    let crate::reference::LayerState::Attention { k, v, .. } = &st.layers[3] else { unreachable!() };
    for (what, got, want) in [("keys", &cached(&g, 3)[0], k), ("values", &cached(&g, 3)[1], v)] {
        assert_eq!(got.len(), want.len());
        let mut steps = [0usize; 3];
        for (a, b) in got.chunks_exact(32).zip(want.chunks_exact(32)) {
            let step = b.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            a.iter().zip(b).for_each(|(a, b)| steps[(((a - b) / step).abs().round() as usize).min(2)] += 1);
        }
        println!("{what}: {steps:?} values are 0, 1 and more steps off");
        assert!(steps[2] == 0 && steps[1] < got.len() / if limit.now > limit.exact { 50 } else { 10_000 });
    }
}

#[test]
fn ngram() {
    let (Some(mut g), r) = (gpu(1), reference()) else { return };
    let (mut rng, mut st) = (Rng(5), r.state());
    let cfg = g.q.ngram.clone().unwrap();
    let mut limit = Limit::new(1e-4, 5e-3);
    for n in CHUNKS {
        // Few different tokens, so that some rows repeat and some tokens are EOS (5).
        let tokens: Vec<u32> = (0..n).map(|_| rng.next() % 12).collect();
        let mut x = rng.rows(n, 1024);
        let mut xd = g.send(&x.data).unwrap();
        let rows = g.start_ngram(&tokens);
        g.ngram(&mut xd.slice_mut(..), n, &rows).unwrap();
        let add = r.ngram(&cfg, &x, &tokens, &mut st).unwrap();
        x.data.iter_mut().zip(&add.data).for_each(|(a, b)| *a += b);
        same("n-gram", &g.fetch(&xd).unwrap(), &x.data, limit.after(n));
    }
    let t = &g.ngram.as_ref().unwrap().table;
    assert!(t.hits > 0 && t.reads > 0);
}

#[test]
fn ngram_rows_survive_a_small_cache() {
    let mut t = NgramTable::new(model(), 8).unwrap();
    let mut rng = Rng(6);
    for _ in 0..50 {
        let rows: Vec<u64> = (0..12).map(|_| (rng.next() % 30) as u64).collect();
        t.prefetch(&rows);
        assert_eq!(t.get(&rows).unwrap().data, reference().lookup(NGRAM_TABLE, &rows).unwrap().data);
        assert!(t.new.len() <= 8 && t.old.len() <= 8);
    }
    assert!(t.hits > 0 && t.reads > 30);
}

#[test]
fn experts() {
    // A group runs every expert on the GPU, whether it is in VRAM or not.
    for count in [16, 5] {
        let (Some(g), r) = (gpu(count), reference()) else { return };
        let mut rng = Rng(11);
        for n in [64, 700, 2048] {
            let x = rng.rows(n, 256);
            let y = g.experts_group(1, &g.send(&x.data).unwrap(), n).unwrap();
            same_rows(&format!("{count} experts in VRAM, {n} tokens"), &g.fetch(&y).unwrap(), &r.experts(1, &x).unwrap().data, 256, 1e-2, n / 100);
        }
    }
    // All in VRAM: exact for few tokens. Some on the CPU, which rounds its inputs to 8 bits: close.
    for (count, limit) in [(16, 1e-5), (5, 0.02)] {
        let (Some(g), r) = (gpu(count), reference()) else { return };
        let mut rng = Rng(7);
        for n in [1, 2, 3, 1, 7, 60] {
            let x = rng.rows(n, 256);
            let y = g.experts(1, &g.send(&x.data).unwrap(), n).unwrap();
            let e = rms_error(&g.fetch(&y).unwrap(), &r.experts(1, &x).unwrap().data);
            println!("{count} experts in VRAM: {e:.1e}");
            let limit = if n < GEMM_FROM { limit } else { 0.04 };
            assert!(e < limit, "{count} experts in VRAM: off by {e:.1e}");
        }
    }
}

/// The GPU picks the experts itself, so the CPU has to notice when that went wrong.
#[test]
fn bad_expert_inputs_are_errors() {
    let Some(g) = gpu(5) else { return };
    let mut rng = Rng(12);
    for bad in [f32::NAN, f32::INFINITY] {
        let mut x = rng.rows(3, 256);
        assert!(g.experts(1, &g.send(&x.data).unwrap(), 3).is_ok());
        x.row_mut(1)[17] = bad;
        // Leave memory full of odd values behind for the jobs, which aren't cleared.
        drop([1, 2, 3, 4].map(|k| g.gpu.stream.clone_htod(&vec![0x5bad_beefu32; k * 512]).unwrap()));
        assert!(g.experts(1, &g.send(&x.data).unwrap(), 3).unwrap_err().to_string().contains("NaN or infinity"));
    }
}

fn run_reference(r: &Reference, st: &mut State, tokens: &[u32]) -> Rows {
    let h = r.forward(st, tokens, |_, _| {}).unwrap();
    r.logits(&h).unwrap()
}

#[test]
fn whole_model() {
    let r = reference();
    let mut rng = Rng(8);
    let tokens: Vec<u32> = (0..4300).map(|_| rng.next() % 512).collect();
    let mut st = r.state();
    let want = run_reference(&r, &mut st, &tokens);
    // Two groups with experts passing through VRAM, then small batches with all of them there,
    // the last ones too small for the rounding kernels.
    for (experts, size) in [(5, 4300), (16, 33), (16, 8)] {
        let Some(mut g) = gpu(experts) else { return };
        let got: Vec<f32> = tokens.chunks(size).flat_map(|c| g.forward(c, true).unwrap().data).collect();
        let per: Vec<f32> = got.chunks_exact(512).zip(want.data.chunks_exact(512)).map(|(a, b)| error(a, b)).collect();
        let far = per.iter().filter(|e| **e > 1e-3).count();
        let mut sorted = per.clone();
        sorted.sort_by(f32::total_cmp);
        let half = sorted[per.len() / 2];
        println!("logits, {size} at a time: {far} of {} tokens off by more than 1e-3, half within {half:.1e}, worst {:.1e}", per.len(), per.iter().fold(0.0, |a, b| f32::max(a, *b)));
        // A block that scores just as well as the last one picked can take its place.
        // Rounding turns more of them in larger batches: this model's weights are random, so
        // its choices are often close.
        assert!(if size < GEMM_FROM { far < 26 } else { half < 2e-2 });
        g.reset().unwrap();
        let last = g.forward(&tokens[..700], false).unwrap();
        same("last logits alone", &last.data, &want.data[699 * 512..700 * 512], 1e-2);
        assert!(g.forward(&vec![0; 7493], false).unwrap_err().to_string().contains("over the limit"));
    }
}

/// The kernel shares its code with older models: check their variant too.
#[test]
fn deltanet_step_of_older_models() {
    let Some(g) = gpu(1) else { return };
    let (nk, nv, d, n) = (4, 8, 128, 6);
    let ch = (2 * nk + nv) * d;
    let mut rng = Rng(9);
    let (qkv, z, b, a) = (rng.rows(n, ch), rng.rows(n, nv * d), rng.rows(n, nv), rng.rows(n, nv));
    let v = |s: &str| reference().lookup(&format!("blk.0.{s}"), &(0..reference_rows(s)).collect::<Vec<_>>()).unwrap().data;
    let (conv, a_neg, bias, norm) = (v("ssm_conv1d.weight"), v("ssm_a"), v("ssm_dt.bias"), v("ssm_norm.weight"));
    let mut dn = g.gpu.dn.lock().unwrap();
    let dn = dn.as_mut().unwrap();
    dn.qwen4 = false;
    let send = |r: &Rows| g.send(&r.data).unwrap();
    let (qd, zd, bd, ad) = (send(&qkv), send(&z), send(&b), send(&a));
    let i = DnInputs { qkv: qd.slice(..), qkv_stride: ch, z: zd.slice(..), z_stride: nv * d, beta: bd.slice(..), alpha: ad.slice(..), ba_stride: nv };
    let got = g.fetch(&g.gpu.dn_launch(dn, 0, &i, n, 0).unwrap()).unwrap();

    use crate::ops::{l2norm, rmsnorm, silu, softplus};
    let mut s = vec![0.0f32; nv * d * d];
    let mut want = vec![];
    for t in 0..n {
        let m: Vec<f32> = (0..ch).map(|c| silu((0..4).filter(|i| t + i >= 3).map(|i| conv[c * 4 + i] * qkv.row(t + i - 3)[c]).sum())).collect();
        for h in 0..nv {
            let at = |k: usize| m[k * d..(k + 1) * d].to_vec();
            let (mut q, mut k, val) = (at(h % nk), at(nk + h % nk), at(2 * nk + h));
            l2norm(&mut q, 1e-6);
            l2norm(&mut k, 1e-6);
            let sh = &mut s[h * d * d..(h + 1) * d * d];
            let decay = (a_neg[h] * softplus(a.row(t)[h] + bias[h])).exp();
            sh.iter_mut().for_each(|v| *v *= decay);
            let mut o = vec![0.0; d];
            for j in 0..d {
                let read: f32 = (0..d).map(|i| sh[i * d + j] * k[i]).sum();
                let delta = sigmoid(b.row(t)[h]) * (val[j] - read);
                for i in 0..d {
                    sh[i * d + j] += k[i] * delta;
                    o[j] += sh[i * d + j] * q[i] / (d as f32).sqrt();
                }
            }
            let mut y = vec![0.0; d];
            rmsnorm(&o, &norm, 1e-6, &mut y);
            want.extend(y.iter().zip(&z.row(t)[h * d..]).map(|(y, z)| y * silu(*z)));
        }
    }
    same("older DeltaNet step", &got, &want, 1e-4);
}

fn reference_rows(s: &str) -> u64 {
    model().header.tensor(&format!("blk.0.{s}")).unwrap().rows()
}

/// Size of the difference, relative to the size of the expected values.
fn rms_error(got: &[f32], want: &[f32]) -> f32 {
    let sq = |i: &mut dyn Iterator<Item = f32>| i.map(|v| v * v).sum::<f32>().sqrt();
    sq(&mut got.iter().zip(want).map(|(a, b)| a - b)) / sq(&mut want.iter().copied())
}

/// Speed of products on the real model: `OMNI_BENCH=model cargo test bench_mul -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_mul() {
    let file: &'static GgufFile = Box::leak(Box::new(GgufFile::open(std::path::Path::new(&std::env::var("OMNI_BENCH").unwrap())).unwrap()));
    let g = Qwen4Gpu::new(file, Options { vram: 8_000_000_000, context: 2048, experts: Some(8), mtp: None, pin: 0, profile: false }).unwrap();
    for k in &g.k.gemm16 {
        println!("gemm16: {} registers a thread, {} bytes spilled", k.num_regs().unwrap(), k.local_size_bytes().unwrap());
    }
    for name in ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.hc_attn_up.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.ssm_beta_alpha.weight", "output.weight"] {
        let cols = g.gpu.resident(name).unwrap().1.cols;
        for n in [1, 16, 128, 512] {
            let x = g.send(&vec![0.5; n * cols]).unwrap();
            let run = |way: Way| {
                let mut best = f64::MAX;
                for _ in 0..12 {
                    g.gpu.stream.synchronize().unwrap();
                    let t0 = Instant::now();
                    // Several in a row, as launching and waiting take time too.
                    (0..4).for_each(|_| drop(g.mul_with(name, &x, n, way).unwrap()));
                    g.gpu.stream.synchronize().unwrap();
                    best = best.min(t0.elapsed().as_secs_f64() / 4.0);
                }
                best * 1e6
            };
            println!("{name:<34} n {n:>3}: few {:.0} us, rows {:.0}, tiles {:.0}", if n <= 8 { run(Way::Few) } else { 0.0 }, if n <= 8 { run(Way::Rows) } else { 0.0 }, run(Way::Tiles));
        }
    }
}

/// Many ties, more blocks than a thread can count at once, and short texts.
#[test]
fn picks_the_best_blocks() {
    let Some(g) = gpu(1) else { return };
    let mut rng = Rng(12);
    let (n, budget, pos0) = (40, 64, 4 * 1200 - 13);
    for spread in [1, 3, 5000, u32::MAX] {
        let stride = (pos0 + n) / 4;
        let scores: Vec<f32> = (0..n * stride).map(|_| (rng.next() % spread) as f32 * 0.37).collect();
        for pos0 in [pos0, 230] {
            let mut out = g.gpu.stream.alloc_zeros::<i32>(n * budget).unwrap();
            let sd = g.send(&scores).unwrap();
            let (stride_i, budget_i, pos_i) = (stride as i32, budget as i32, pos0 as i32);
            let mut l = g.gpu.stream.launch_builder(&g.k.qsa_pick);
            l.arg(&sd).arg(&mut out).arg(&stride_i).arg(&budget_i).arg(&pos_i);
            // SAFETY: scores and out have the sizes the kernel reads and writes.
            unsafe { l.launch(grid(n, 1, 1)) }.unwrap();
            let got = g.gpu.stream.clone_dtoh(&out).unwrap();
            for t in 0..n {
                let (row, done) = (&scores[t * stride..], (pos0 + t + 1) / 4);
                let mut want: Vec<usize> = (0..done).collect();
                want.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                want.truncate(budget);
                want.sort_unstable();
                let got: Vec<usize> = got[t * budget..][..want.len()].iter().map(|&b| b as usize).collect();
                assert_eq!(got, want, "token {t} of {spread} different scores");
            }
        }
    }
}

/// A chat goes on the same after others used the GPU, also through a file.
#[test]
fn chats_take_turns() {
    let Some(g) = gpu(16) else { return };
    let host = Hosted::new(g);
    let mut rng = Rng(31);
    let mut text = |n: usize| (0..n).map(|_| rng.next() % 512).collect::<Vec<u32>>();
    // Past a page of the KV cache, past the block budget and inside a block.
    let (a, b, next) = (text(1701), text(90), text(6));
    host.run_model(1, 0, &a).unwrap();
    let parked = host.park(1).unwrap().unwrap();
    let want: Vec<Vec<f32>> = next.iter().enumerate().map(|(i, t)| host.run_model(1, a.len() + i, &[*t]).unwrap()).collect();

    host.run_model(2, 0, &b).unwrap();
    assert!(host.run_model(1, a.len(), &next).is_err(), "chat 1 is not on the GPU");
    assert!(host.park(1).is_err());

    let mut file = Vec::new();
    host.write_parked(&parked, &mut W::new(&mut file)).unwrap();
    let mut read = std::io::Cursor::new(&file);
    let mut r = R::new(&mut read, file.len() as u64);
    let loaded = host.read_parked(&mut r).unwrap();
    r.finish().unwrap();
    assert_eq!(loaded.bytes, parked.bytes);
    for (seq, p) in [(1, &parked), (3, &loaded)] {
        host.run_model(9, 0, &b).unwrap();
        host.unpark(seq, p).unwrap();
        for (i, t) in next.iter().enumerate() {
            assert_eq!(host.run_model(seq, a.len() + i, &[*t]).unwrap(), want[i], "token {i} after restoring");
        }
    }
    // A failed run leaves the chat unusable instead of wrong.
    assert!(host.run_model(3, a.len() + next.len(), &[9999]).is_err());
    assert!(host.run_model(3, a.len() + next.len(), &next).is_err());
}

/// A chat can go back to a save point after it has gone on, with the same scores and
/// guesses as the first time. Also under another id, and from an earlier point again.
#[test]
fn chats_go_back_to_save_points() {
    let Some(g) = gpu_mtp(16) else { return };
    let host = Hosted::new(g);
    let mut rng = Rng(53);
    let mut text = |n: usize| (0..n).map(|_| rng.next() % 512).collect::<Vec<u32>>();
    let play = |seq: u64, at: usize, t: &[u32]| {
        let first: Vec<Vec<f32>> = t.iter().enumerate().map(|(i, t)| host.run_model(seq, at + i, &[*t]).unwrap()).collect();
        let at = at + t.len();
        let made = host.draft(seq, at, 7, 3, &mut |_| Verdict::More).unwrap();
        let best = host.run_drafts(seq, at, &[&[7], &made[..]].concat()).unwrap();
        host.rollback_kv(seq, at + 1).unwrap();
        (first, made, best)
    };
    // Inside a block, at the end of a page, and one past it, where the MTP block's cache has a page less.
    let (parts, next) = ([text(91), text(1445), text(1), text(900)], text(6));
    let (mut at, mut marks) = (0, vec![]);
    for p in &parts {
        host.run_model(1, at, p).unwrap();
        at += p.len();
        marks.push((at, host.mark(1).unwrap().unwrap()));
    }
    let parked = host.park(1).unwrap().unwrap();
    assert!(marks.iter().all(|(_, m)| m.bytes < parked.bytes));
    let mut want = vec![];
    for (k, (at, m)) in marks.iter().enumerate() {
        // The first time: read as far as the save point, and go on from there.
        let mut pos = 0;
        for p in &parts[..=k] {
            host.run_model(2, pos, p).unwrap();
            pos += p.len();
        }
        want.push(play(2, *at, &next));
        host.run_model(9, 0, &[1, 2, 3]).unwrap();
        host.unpark_at(3, &parked, m).unwrap();
        assert!(play(3, *at, &next) == want[k], "from {at}");
        host.run_model(9, 0, &[1, 2, 3]).unwrap();
    }
    // From a branch that itself went back, to a point before that.
    host.unpark_at(4, &parked, &marks[2].1).unwrap();
    play(4, marks[2].0, &next);
    let branch = host.park(4).unwrap().unwrap();
    host.unpark_at(5, &branch, &marks[0].1).unwrap();
    assert!(play(5, marks[0].0, &next) == want[0]);
    // A save point past the end of the chat doesn't fit.
    assert!(host.unpark_at(6, &branch, &marks[3].1).is_err());
}

/// Choosing from the scores in RAM gives the same tokens as choosing on the GPU, and can be undone.
#[test]
fn tokens_can_be_chosen_from_scores() {
    let Some(g) = gpu_mtp(16) else { return };
    let host = Hosted::new(g);
    let t = [5u32, 9, 100];
    for seq in [1, 2] {
        host.run_model(seq, 0, &[1, 2, 3, 4]).unwrap();
        let got = if seq == 1 { host.run_drafts(seq, 4, &t) } else { host.run_drafts_with(seq, 4, &t, &mut |s| Ok(crate::ops::argmax(s) as u32)) }.unwrap();
        host.rollback_kv(seq, 5).unwrap();
        let after = host.run_model(seq, 5, &[7]).unwrap();
        host.run_model(9, 0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(got, host.run_drafts(9, 4, &t).unwrap());
        host.rollback_kv(9, 5).unwrap();
        assert_eq!(after, host.run_model(9, 5, &[7]).unwrap());
    }
}

/// The MTP block on the CPU, for tokens given with the streams before them.
/// Returns its streams and its scores for the last one.
fn reference_guess(r: &Reference, st: &mut crate::reference::LayerState, pos: usize, tokens: &[u32], before: &Rows) -> (Rows, Rows) {
    let e = r.lookup("token_embd.weight", &tokens.iter().map(|&t| t as u64).collect::<Vec<_>>()).unwrap();
    let e = r.norm("blk.4.nextn.enorm.weight", &e, 256).unwrap();
    let h = r.norm("blk.4.nextn.hnorm.weight", before, 256).unwrap();
    let both = h.data.chunks_exact(256).enumerate().flat_map(|(i, h)| [e.row(i / 4), h].concat()).collect();
    let mut x = r.mul("blk.4.nextn.eh_proj.weight", &Rows { dim: 512, data: both }).unwrap();
    x.dim = 1024;
    let (h, share) = r.mix_block(4, "attn", &x).unwrap();
    let y = r.attention(4, &h, pos, st).unwrap();
    r.combine(&mut x, &y, &share);
    let (h, share) = r.mix_block(4, "ffn", &x).unwrap();
    let y = r.experts(4, &h).unwrap();
    r.combine(&mut x, &y, &share);
    let x = x.last();
    let (h, _) = r.mix("blk.4.nextn.hc_head_norm.weight", "blk.4.nextn.hc_head_up.weight", &x, |n| Ok((r.mul("blk.4.nextn.hc_head_down.weight", n)?, None))).unwrap();
    (x, r.logits(&h).unwrap())
}

#[test]
fn mtp_block() {
    let r = Reference::new(model_mtp()).unwrap().round_like_gpu().unwrap();
    let mut rng = Rng(41);
    let tokens: Vec<u32> = (0..803).map(|_| rng.next() % 512).collect();
    let mut st = r.state();
    let mut streams = Vec::new();
    r.forward(&mut st, &tokens[..800], |i, x| if i == 3 { streams = x.data.clone() }).unwrap();
    // With experts in VRAM, and most of them on the CPU.
    // The CPU rounds its inputs to 8 bits.
    for (experts, limit) in [(16, 5e-4), (3, 0.02)] {
        let mut limit = Limit::new(limit, limit.max(5e-3));
        let Some(mut g) = gpu_mtp(experts) else { return };
        let mut mst = crate::reference::LayerState::Attention { k: vec![], v: vec![], index: vec![], open: vec![] };
        let mut done = 0;
        // Below the block budget of 256 tokens and past it, read in uneven parts.
        for len in [1, 2, 7, 255, 259, 800] {
            // The model's own small errors stay out of this: the streams are exact.
            let x = g.send(&streams[done * 1024..len * 1024]).unwrap();
            g.learn(&tokens[done..len], &x).unwrap();
            // One row for each of the four streams.
            let limit = limit.after(4 * (len - done));
            g.pos = len;
            // The block has read tokens 1..done so far.
            let from = done.max(1);
            if len > from {
                let before = Rows { dim: 1024, data: streams[(from - 1) * 1024..(len - 1) * 1024].to_vec() };
                reference_guess(&r, &mut mst, from - 1, &tokens[from..len], &before);
            }
            done = len;
            let mut chain = mst.clone();
            let mut before = Rows { dim: 1024, data: streams[(len - 1) * 1024..len * 1024].to_vec() };
            let open = g.kv[&4].open.as_ref().map(|o| g.fetch(o).unwrap());
            for (i, &t) in tokens[800..].iter().enumerate() {
                let (x, want) = reference_guess(&r, &mut chain, len - 1 + i, &[t], &before);
                // From the same streams each time, so errors don't add up.
                let (gx, got) = g.guess(t, &g.send(&before.data).unwrap(), len - 1 + i).unwrap();
                same(&format!("guess {i} after {len} tokens"), &g.fetch(&got).unwrap(), &want.data, limit);
                same("its streams", &g.fetch(&gx).unwrap(), &x.data, limit);
                before = x;
            }
            if let Some(o) = open {
                g.kv.get_mut(&4).unwrap().open = Some(g.send(&o).unwrap());
            }
        }
    }
}

fn read_undoable(g: &mut Qwen4Gpu, tokens: &[u32]) -> Rows {
    let mut out = Rows::zeros(0, 512);
    g.run_undoable(tokens, &mut |m, s, _| Ok(out.data.extend(m.fetch(s)?))).unwrap();
    out
}

#[test]
fn best_tokens() {
    let Some(g) = gpu(1) else { return };
    let mut rng = Rng(51);
    let mut x = rng.rows(5, 512);
    x.row_mut(1).fill(2.0);
    x.row_mut(2)[511] = 30.0;
    x.row_mut(3)[70] = 9.0;
    x.row_mut(3)[400] = 9.0;
    let got = g.best(&g.send(&x.data).unwrap(), 5).unwrap();
    for (t, (best, p)) in got.into_iter().enumerate() {
        let want = crate::ops::top_prob(x.row(t));
        assert!(best == want.0 && (p / want.1 - 1.0).abs() < 1e-5, "row {t}: {best} {p}, expected {want:?}");
    }
    for bad in [f32::NAN, f32::INFINITY] {
        x.row_mut(4)[300] = bad;
        assert!(g.best(&g.send(&x.data).unwrap(), 5).is_err());
    }
}

/// Taking guesses back leaves the model as if it had never read them.
#[test]
fn undone_guesses_leave_no_trace() {
    let (Some(mut g), Some(mut plain)) = (gpu_mtp(16), gpu_mtp(16)) else { return };
    let mut rng = Rng(43);
    for start in [1, 3, 250, 1534] {
        let text: Vec<u32> = (0..start + 300).map(|_| rng.next() % 512).collect();
        g.reset().unwrap();
        plain.reset().unwrap();
        g.forward(&text[..start], false).unwrap();
        plain.forward(&text[..start], false).unwrap();
        let mut pos = start;
        while pos + 64 < text.len() {
            // Some right tokens, then wrong ones: up to 4, or up to 63 as when text is copied.
            // Large batches round differently, so they are compared with a batch of the right
            // tokens. A whole group rounds differently again.
            let long = rng.next() % 3 == 0;
            let (n, kept) = if long { (GEMM_FROM + 1 + rng.next() as usize % (GROUP_FROM - 1 - GEMM_FROM), GEMM_FROM + rng.next() as usize % 55) } else { (2 + rng.next() as usize % 3, 1 + rng.next() as usize % 4) };
            let kept = kept.min(n);
            let mut tokens = text[pos..pos + n].to_vec();
            tokens[kept..].iter_mut().for_each(|t| *t = (*t + 1) % 512);
            let made = g.draft(tokens[0], 3, &mut |_| Verdict::More).unwrap();
            assert_eq!(made, plain.draft(tokens[0], 3, &mut |_| Verdict::More).unwrap(), "guesses at {pos}");
            assert_eq!(made.len(), 3);
            let got = read_undoable(&mut g, &tokens);
            if kept < n {
                g.undo(pos + kept).unwrap();
                assert!(g.undo(pos + 1).is_err());
            }
            let step = if long { kept } else { 1 };
            let want: Vec<f32> = text[pos..pos + kept].chunks(step).flat_map(|t| plain.forward(t, true).unwrap().data).collect();
            for (i, want) in want.chunks_exact(512).enumerate() {
                let e = error(got.row(i), want);
                assert!(e < 5e-3, "token {} read in a batch of {n}: off by {e:.1e}", pos + i);
            }
            pos += kept;
            assert_eq!((g.pos, &g.recent), (plain.pos, &plain.recent));
            let (a, b) = (g.copy_out(true).unwrap(), plain.copy_out(true).unwrap());
            let close = |what: &str, a: &[f32], b: &[f32]| {
                let e = if b.iter().all(|v| *v == 0.0) { a.iter().fold(0.0, |m, v| f32::max(m, v.abs())) } else { error(a, b) };
                assert!(e < 5e-3, "{what} at {pos}: off by {e:.1e}");
            };
            close("n-gram history", &a.past, &b.past);
            close("streams", &a.last, &b.last);
            for ((l, s, c), (_, s1, c1)) in a.deltanet.iter().zip(&b.deltanet) {
                close(&format!("state {l}"), s, s1);
                close(&format!("history {l}"), c, c1);
            }
            for ((l, p, o), (_, p1, o1)) in a.kv.iter().zip(&b.kv) {
                assert_eq!(p.len(), p1.len(), "pages of layer {l} at {pos}");
                let left = g.kv_len(*l, pos) % 4 * 128;
                if left > 0 {
                    close(&format!("open block {l}"), &o[..left], &o1[..left]);
                }
            }
        }
    }
}

/// Chats with an MTP block survive a trip through a file, guesses included.
#[test]
fn drafting_chats_can_be_saved() {
    let Some(g) = gpu_mtp(16) else { return };
    let host = Hosted::new(g);
    let mut rng = Rng(47);
    // 1537 tokens: the MTP block's cache has a page less than the others.
    for n in [1, 90, 1537] {
        let a: Vec<u32> = (0..n).map(|_| rng.next() % 512).collect();
        host.run_model(1, 0, &a).unwrap();
        let parked = host.park(1).unwrap().unwrap();
        let mut file = Vec::new();
        host.write_parked(&parked, &mut W::new(&mut file)).unwrap();
        let play = |seq: u64| {
            let made = host.draft(seq, n, 7, 3, &mut |_| Verdict::More).unwrap();
            let scores = host.run_drafts(seq, n, &[&[7], &made[..]].concat()).unwrap();
            host.rollback_kv(seq, n + 2).unwrap();
            (made, scores, host.run_model(seq, n + 2, &[9]).unwrap())
        };
        let want = play(1);
        host.run_model(2, 0, &[1, 2, 3]).unwrap();
        let mut read = std::io::Cursor::new(&file);
        let loaded = host.read_parked(&mut R::new(&mut read, file.len() as u64)).unwrap();
        host.unpark(3, &loaded).unwrap();
        assert_eq!(play(3), want);
        assert!(host.draft(1, n, 7, 3, &mut |_| Verdict::More).is_err());
    }
}

/// Time per pass when writing, by tokens checked at once. OMNI_BENCH: a model with
/// its MTP block's file in OMNI_BENCH_MTP, and a text in OMNI_BENCH_TEXT.
#[test]
#[ignore]
fn bench_passes() {
    let open = |k: &str| &*Box::leak(Box::new(GgufFile::open(std::path::Path::new(&std::env::var(k).unwrap())).unwrap()));
    let (file, mtp) = (open("OMNI_BENCH"), open("OMNI_BENCH_MTP"));
    crate::q8::init_threads(std::env::var("OMNI_BENCH_THREADS").map_or(4, |t| t.parse().unwrap())).unwrap();
    let text = std::fs::read_to_string(std::env::var("OMNI_BENCH_TEXT").unwrap()).unwrap();
    let ids = crate::tokenizer::Tokenizer::from_header(&file.header).unwrap().encode(&text).unwrap();
    let mut g = Qwen4Gpu::new(file, Options { vram: 8_200_000_000, context: 131072, experts: None, mtp: Some((mtp, 3)), pin: 0, profile: false }).unwrap();
    for n in [1, 2, 4] {
        for profile in [true, false] {
            if profile && std::env::var("OMNI_BENCH_BRIEF").is_ok() {
                continue;
            }
            // The same text each time, after the cache has settled on it.
            g.profile = false;
            g.reset().unwrap();
            g.forward(&ids[..ids.len() / 2], false).unwrap();
            let rest = &ids[ids.len() / 2..];
            rest[..96].iter().for_each(|&t| drop(g.forward(&[t], false).unwrap()));
            g.profile = profile;
            g.take_times();
            let (misses, t0) = (g.expert_misses().unwrap(), Instant::now());
            let mut guessing = Duration::ZERO;
            let passes: Vec<&[u32]> = rest[96..].chunks_exact(n).take(if n == 4 { 36 } else { 48 }).collect();
            for p in &passes {
                let t = Instant::now();
                g.draft(p[0], 1, &mut |_| Verdict::More).unwrap();
                guessing += t.elapsed();
                g.check(p).unwrap();
            }
            let (all, count) = (t0.elapsed().as_secs_f64() * 1e3, passes.len() as f64);
            let missed = (g.expert_misses().unwrap() - misses) as f64 / count;
            println!("{n} tokens: {:.1} ms a pass, and {:.1} for one guess; {missed:.0} lookups missed", all / count - guessing.as_secs_f64() * 1e3 / count, guessing.as_secs_f64() * 1e3 / count);
            for (part, t) in g.take_times() {
                println!("    {part}: {:.2}", t.as_secs_f64() * 1e3 / count);
            }
        }
    }
}

/// Missed experts that the GPU takes give exact results. The CPU rounds its inputs.
#[test]
fn shared_experts() {
    let (Some(all), Some(mut g)) = (gpu_mtp(16), gpu_mtp(4)) else { return };
    g.gpu.enable_split(20_000_000).unwrap();
    // As if the CPU were very slow: the GPU takes every expert that is pinned.
    g.gpu.experts.lock().unwrap().as_mut().unwrap().split.as_mut().unwrap().set_costs(1e6, 1e-3);
    let copied = |g: &Qwen4Gpu| g.gpu.experts.lock().unwrap().as_ref().unwrap().split.as_ref().unwrap().copied;
    let mut rng = Rng(53);
    for round in 0..150 {
        for n in [1, 2, 4] {
            let h = rng.rows(n, 256);
            let run = |g: &Qwen4Gpu| {
                let y = g.experts(round % 5, &g.send(&h.data).unwrap(), n).unwrap();
                g.fetch(&y).unwrap()
            };
            let e = rms_error(&run(&g), &run(&all));
            // By then every expert has missed often enough to be pinned.
            let limit = if round < 100 { 0.03 } else { 1e-5 };
            assert!(e < limit, "round {round}, {n} tokens: off by {e:.1e}");
        }
    }
    let n = copied(&g);
    println!("{n} experts copied");
    assert!(n > 50, "only {n} experts were copied");
    // The list of a chat's experts brings the pinned ones back.
    let list = std::env::temp_dir().join(format!("omni-hot-test-{}", std::process::id()));
    let saved = g.gpu.save_hot(&list, 7).unwrap();
    drop(g);
    let mut g = gpu_mtp(4).unwrap();
    g.gpu.enable_split(20_000_000).unwrap();
    let loaded = g.gpu.load_hot(&list, 7).unwrap();
    std::fs::remove_file(&list).unwrap();
    // `gpu_mtp` fills the VRAM slots itself.
    assert_eq!(loaded, saved - 5 * 4);
}

/// How often guessed passes choose the token that reading in groups chooses, with
/// a real model (see `bench_passes`). Plain writing gives the measure: its experts
/// also run partly on the CPU, which rounds.
#[test]
#[ignore]
fn check_passes() {
    let open = |k: &str| &*Box::leak(Box::new(GgufFile::open(std::path::Path::new(&std::env::var(k).unwrap())).unwrap()));
    let (file, mtp) = (open("OMNI_BENCH"), open("OMNI_BENCH_MTP"));
    crate::q8::init_threads(4).unwrap();
    let text = std::fs::read_to_string(std::env::var("OMNI_BENCH_TEXT").unwrap()).unwrap();
    let mut ids = crate::tokenizer::Tokenizer::from_header(&file.header).unwrap().encode(&text).unwrap();
    ids.truncate(700);
    let mut g = Qwen4Gpu::new(file, Options { vram: 8_200_000_000, context: 131072, experts: None, mtp: Some((mtp, 3)), pin: 8_000_000_000, profile: false }).unwrap();
    let rows = g.forward(&ids, true).unwrap();
    let dim = rows.dim;
    let want: Vec<u32> = rows.data.chunks_exact(dim).map(|r| crate::ops::argmax(r) as u32).collect();
    for n in [1, 3] {
        g.reset().unwrap();
        let mut got = vec![];
        for p in ids.chunks(n) {
            got.extend(g.check(p).unwrap());
        }
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        println!("{n} at once: {same} of {} tokens agree", ids.len());
    }
}

/// A small random vision file: 2 layers of 96 values, 2 heads, 4 x 4 learned places.
fn eyes() -> Eyes {
    const WIDTH: usize = 96;
    let mut list: Vec<(String, usize, usize, u32)> = [("patch_embd.weight", 768, WIDTH, 1), ("patch_embd.weight.1", 768, WIDTH, 1), ("patch_embd.bias", WIDTH, 1, 0), ("position_embd.weight", WIDTH, 16, 0), ("post_ln.weight", WIDTH, 1, 0), ("post_ln.bias", WIDTH, 1, 0)]
        .map(|(n, c, r, t)| (format!("v.{n}"), c, r, t))
        .to_vec();
    for (i, (n, c, r, t)) in (0..2).flat_map(|i| [("attn_qkv", WIDTH, 3 * WIDTH, 8), ("attn_out", WIDTH, WIDTH, 8), ("ffn_up", WIDTH, 80, 8), ("ffn_down", 80, WIDTH, 1)].map(|x| (i, x))) {
        list.extend([(format!("v.blk.{i}.{n}.weight"), c, r, t), (format!("v.blk.{i}.{n}.bias"), r, 1, 0)]);
    }
    list.extend((0..2).flat_map(|i| ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].map(|n| (format!("v.blk.{i}.{n}"), WIDTH, 1, 0))));
    list.extend([("mm.0", 384, 384), ("mm.2", 384, 64)].iter().flat_map(|&(n, c, r)| [(format!("{n}.weight"), c, r, 8), (format!("{n}.bias"), r, 1, 0)]));

    let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    let numbers = [("block_count", 2u32), ("embedding_length", WIDTH as u32), ("attention.head_count", 2), ("projection_dim", 64), ("patch_size", 16), ("spatial_merge_size", 2)];
    let mut head = [&b"GGUF"[..], &3u32.to_le_bytes(), &(list.len() as u64).to_le_bytes(), &(numbers.len() as u64 + 2).to_le_bytes()].concat();
    for (k, v) in [("general.architecture", "clip"), ("clip.projector_type", "qwen3vl_merger")] {
        head.extend([text(k), 8u32.to_le_bytes().to_vec(), text(v)].concat());
    }
    for (k, v) in numbers {
        head.extend([text(&format!("clip.vision.{k}")), 4u32.to_le_bytes().to_vec(), v.to_le_bytes().to_vec()].concat());
    }
    let (mut rng, mut data) = (Rng(5), Vec::new());
    for (name, cols, rows, ty) in &list {
        let (middle, spread) = if name.contains("ln") && name.ends_with("weight") { (1.0, 0.3) } else { (0.0, 1.5 / (*cols as f32).sqrt()) };
        let v: Vec<f32> = (0..rows * cols).map(|_| middle + spread * rng.normal()).collect();
        head.extend([text(name), 2u32.to_le_bytes().to_vec(), (*cols as u64).to_le_bytes().to_vec(), (*rows as u64).to_le_bytes().to_vec(), ty.to_le_bytes().to_vec(), (data.len() as u64).to_le_bytes().to_vec()].concat());
        match ty {
            8 => data.extend(quantize_q8_0(&v)),
            1 => data.extend(v.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes())),
            _ => data.extend(v.iter().flat_map(|v| v.to_le_bytes())),
        }
        data.resize(data.len().next_multiple_of(32), 0);
    }
    head.resize(head.len().next_multiple_of(32), 0);
    let path = std::env::temp_dir().join(format!("omni-eyes-test-{}.gguf", std::process::id()));
    std::fs::write(&path, [head, data].concat()).unwrap();
    let eyes = Eyes::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    eyes
}

/// The vision part in plain code, written from Qwen's own: no tiles, no scaling.
fn seen(eyes: &Eyes, p: &crate::image::Patches) -> Vec<f32> {
    use rayon::prelude::*;
    let get = |n: &str| eyes.values(n).unwrap();
    let (n, width, dim) = (p.count(), 96, 48);
    let times = |name: &str, x: &[f32], cols: usize| -> Vec<f32> {
        let (w, b) = (get(&format!("{name}.weight")), get(&format!("{name}.bias")));
        x.par_chunks_exact(cols).flat_map_iter(|x| w.chunks_exact(cols).zip(&b).map(move |(w, b)| w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b)).collect()
    };
    let norm = |name: &str, x: &[f32]| -> Vec<f32> {
        let (w, b) = (get(&format!("{name}.weight")), get(&format!("{name}.bias")));
        x.chunks_exact(width).flat_map(|r| {
            let mean = r.iter().sum::<f32>() / width as f32;
            let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / width as f32;
            r.iter().zip(w.iter().zip(&b)).map(|(v, (w, b))| (v - mean) / (var + 1e-6).sqrt() * w + b).collect::<Vec<_>>()
        }).collect()
    };
    let add = |x: &mut [f32], y: Vec<f32>| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
    let table = get("v.position_embd.weight");
    let mut x = times("v.patch_embd", &p.data, 768);
    let second = get("v.patch_embd.weight.1");
    let more: Vec<f32> = p.data.par_chunks_exact(768).flat_map_iter(|x| second.chunks_exact(768).map(move |w| w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())).collect();
    add(&mut x, more);
    for i in 0..n {
        let (row, col) = p.place(i);
        let (y, z) = (row as f32 * 3.0 / (p.rows - 1) as f32, col as f32 * 3.0 / (p.cols - 1) as f32);
        for (r, c) in (0..4).flat_map(|r| (0..4).map(move |c| (r, c))) {
            let share = (1.0 - (y - r as f32).abs()).max(0.0) * (1.0 - (z - c as f32).abs()).max(0.0);
            (0..width).for_each(|k| x[i * width + k] += share * table[(r * 4 + c) * width + k]);
        }
    }
    // Pairs `dim / 2` apart turn by the row (first half) or the column.
    let turn = |v: &[f32], i: usize| -> Vec<f32> {
        let (row, col) = p.place(i);
        let mut out = v.to_vec();
        for j in 0..dim / 2 {
            let at = if j < dim / 4 { row } else { col } as f32;
            let (s, c) = (at / 10000f32.powf((j % (dim / 4)) as f32 / (dim / 4) as f32)).sin_cos();
            let (a, b) = (v[j], v[j + dim / 2]);
            (out[j], out[j + dim / 2]) = (a * c - b * s, b * c + a * s);
        }
        out
    };
    for l in 0..2 {
        let qkv = times(&format!("v.blk.{l}.attn_qkv"), &norm(&format!("v.blk.{l}.ln1"), &x), width);
        let part = |i: usize, which: usize, h: usize| &qkv[i * 3 * width + which * width + h * dim..][..dim];
        let mut y = vec![0.0; n * width];
        for h in 0..2 {
            let keys: Vec<Vec<f32>> = (0..n).map(|i| turn(part(i, 1, h), i)).collect();
            y.par_chunks_exact_mut(width).enumerate().for_each(|(i, y)| {
                let q = turn(part(i, 0, h), i);
                let s: Vec<f32> = keys.iter().map(|k| k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / (dim as f32).sqrt()).collect();
                let most = s.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = s.iter().map(|s| (s - most).exp()).sum();
                for (j, s) in s.iter().enumerate() {
                    y[h * dim..][..dim].iter_mut().zip(part(j, 2, h)).for_each(|(y, v)| *y += (s - most).exp() / sum * v);
                }
            });
        }
        add(&mut x, times(&format!("v.blk.{l}.attn_out"), &y, width));
        let mut h = times(&format!("v.blk.{l}.ffn_up"), &norm(&format!("v.blk.{l}.ln2"), &x), width);
        h.iter_mut().for_each(|v| *v = 0.5 * *v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (*v + 0.044715 * v.powi(3))).tanh()));
        add(&mut x, times(&format!("v.blk.{l}.ffn_down"), &h, 80));
    }
    // erf by its series: the values here are small.
    let erf = |x: f64| (0..60).fold((0.0, x), |(sum, t), k| (sum + t / (2 * k + 1) as f64, -t * x * x / (k + 1) as f64)).0 * 2.0 / std::f64::consts::PI.sqrt();
    let mut h = times("mm.0", &norm("v.post_ln", &x), 384);
    h.iter_mut().for_each(|v| *v = (0.5 * *v as f64 * (1.0 + erf((*v as f64 / 2f64.sqrt()).clamp(-4.0, 4.0)))) as f32);
    times("mm.2", &h, 384)
}

/// Pictures smaller and larger than what a layer's matrices take at once.
#[test]
fn pictures() {
    let Some(g) = gpu(16) else { return };
    let eyes = eyes();
    let mut rng = Rng(9);
    for (rows, cols) in [(2, 2), (6, 10), (50, 44)] {
        let p = crate::image::Patches { rows, cols, data: (0..rows * cols * 768).map(|_| rng.uniform() * 2.0 - 1.0).collect() };
        let got = g.see(&eyes, &p).unwrap();
        assert_eq!((got.dim, got.data.len()), (64, p.tokens() * 64));
        same(&format!("{rows} x {cols} patches"), &got.data, &seen(&eyes, &p), 0.02);
    }
    let bad = crate::image::Patches { rows: 2, cols: 3, data: vec![0.0; 6 * 768] };
    assert!(g.see(&eyes, &bad).is_err());
}

/// Against Qwen's own code on real pictures: OMNI_EYES is a folder with pictures in
/// `pics`, what Qwen's code makes of each in `ref`, and the vision file OMNI_EYES_FILE.
#[test]
#[ignore]
fn sees_as_qwen_does() {
    let dir = std::path::PathBuf::from(std::env::var("OMNI_EYES").unwrap());
    let eyes = Eyes::open(std::path::Path::new(&std::env::var("OMNI_EYES_FILE").unwrap())).unwrap();
    let g = gpu(16).unwrap();
    let floats = |f: &str| std::fs::read(dir.join("ref").join(f)).map(|b| b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>());
    let used = || {
        use cudarc::driver::sys;
        let (mut pool, mut most, mut zero) = (std::ptr::null_mut(), 0u64, 0u64);
        // SAFETY: the device is open, and the attribute is one u64.
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, g.gpu.ctx.cu_device()).result().unwrap();
            sys::cuMemPoolGetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH, (&raw mut most).cast()).result().unwrap();
            sys::cuMemPoolSetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH, (&raw mut zero).cast()).result().unwrap();
            sys::cuMemPoolGetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT, (&raw mut zero).cast()).result().unwrap();
        }
        (most.saturating_sub(zero)) >> 20
    };
    for f in std::fs::read_dir(dir.join("pics")).unwrap() {
        let f = f.unwrap();
        let name = f.file_name().into_string().unwrap().replace('.', "_");
        let mut p = crate::image::Picture::open(&std::fs::read(f.path()).unwrap()).unwrap().patches(16384).unwrap();
        if let Ok(v) = floats(&format!("{name}.patches")) {
            p.data = v;
        }
        used();
        let times: Vec<u128> = (0..3).map(|_| { let t = std::time::Instant::now(); g.see(&eyes, &p).unwrap(); t.elapsed().as_millis() }).collect();
        let got = g.see(&eyes, &p).unwrap();
        println!("{name}: {} x {} patches, {} tokens, {times:?} ms, {} MB", p.rows, p.cols, p.tokens(), used());
        let Ok(want) = floats(&format!("{name}.q8")) else { continue };
        let cos: Vec<f32> = got.data.chunks_exact(got.dim).zip(want.chunks_exact(got.dim)).map(|(a, b)| {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
        }).collect();
        let (mean, worst) = (cos.iter().sum::<f32>() / cos.len() as f32, cos.iter().copied().fold(1.0, f32::min));
        let off = rms_error(&got.data, &want);
        println!("  off by {off:.1e}, cosine {mean:.6}, worst token {worst:.5}");
        assert!(off < 0.02 && worst > 0.99, "{name} differs");
    }
}

/// A text with two pictures, against the reference: read at once, in pieces, and after
/// the chat was copied to a file and back.
#[test]
fn texts_with_pictures() {
    let mut r = reference();
    let mut rng = Rng(21);
    let spots = [Spot { at: 70, rows: 9, cols: 14 }, Spot { at: 201, rows: 20, cols: 8 }];
    let seen: Vec<(usize, Rows)> = spots.iter().map(|s| (s.at, rng.rows(s.rows * s.cols, 256))).collect();
    let tokens: Vec<u32> = (0..700).map(|i| if spots.iter().any(|s| (s.at..s.at + s.rows * s.cols).contains(&i)) { 7 } else { rng.next() % 512 }).collect();
    let plain = run_reference(&r, &mut r.state(), &tokens);
    r.pictures = spots.iter().copied().zip(seen.iter().map(|s| s.1.clone())).collect();
    let want = run_reference(&r, &mut r.state(), &tokens);
    assert!(rms_error(&plain.data[699 * 512..], &want.data[699 * 512..]) > 0.05, "the pictures change nothing");

    let Some(mut g) = gpu(16) else { return };
    for sizes in [vec![700], vec![100, 50, 250, 290, 1, 1, 8]] {
        g.reset().unwrap();
        let (mut at, mut got) = (0, vec![]);
        for n in sizes {
            // As `forward_pictures` does it, with every picture that has begun.
            g.spots = spots.iter().copied().filter(|s| s.at < at + n).collect();
            g.seen = seen.clone();
            got.extend(g.forward(&tokens[at..at + n], true).unwrap().data);
            g.seen.clear();
            at += n;
        }
        // Rounding turns a few close choices around, without pictures too. With wrong
        // positions half of the rows are off by 4e-2.
        same_rows("with pictures", &got, &want.data, 512, 3e-2, 60);
        let mut e: Vec<f32> = got.chunks_exact(512).zip(want.data.chunks_exact(512)).skip(361).map(|(a, b)| error(a, b)).collect();
        e.sort_by(f32::total_cmp);
        assert!(e[e.len() / 2] < 1e-2, "after the pictures half of the rows are off by {:.1e}", e[e.len() / 2]);
    }

    // The next tokens are the same after a copy, which knows where the pictures are.
    let next = [3, 1, 4, 1, 5];
    let host = Hosted(Mutex::new((Some(1), g)));
    let now = host.park(1).unwrap().unwrap();
    let want = host.run_model(1, 700, &next).unwrap();
    let mut file = vec![];
    host.write_parked(&now, &mut W::new(&mut file)).unwrap();
    let (len, mut file) = (file.len() as u64, std::io::Cursor::new(file));
    let mut r = R::new(&mut file, len);
    let loaded = host.read_parked(&mut r).unwrap();
    r.finish().unwrap();
    host.run_model(2, 0, &[1, 2, 3]).unwrap();
    assert!(host.lock().unwrap().1.spots.is_empty());
    host.unpark(3, &loaded).unwrap();
    assert_eq!(host.lock().unwrap().1.spots, spots);
    assert_eq!(host.run_model(3, 700, &next).unwrap(), want);
}
