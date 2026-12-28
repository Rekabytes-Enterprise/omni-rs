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
    FILE.get_or_init(|| {
        let meta = metadata();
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
            let (ty, bytes) = if *place == Place::Expert {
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
        let path = std::env::temp_dir().join(format!("omni-gpu-test-{}.gguf", std::process::id()));
        std::fs::File::create(&path).unwrap().write_all(&[head, data].concat()).unwrap();
        let file = GgufFile::open(&path).unwrap();
        // The open mapping keeps the data.
        std::fs::remove_file(&path).unwrap();
        file
    })
}

/// The model on the GPU, with `experts` of 16 in VRAM per layer, all loaded.
fn gpu(experts: usize) -> Option<Qwen4Gpu> {
    if !cudarc::driver::CudaContext::device_count().is_ok_and(|n| n > 0) {
        eprintln!("no CUDA device: nothing tested");
        return None;
    }
    let g = Qwen4Gpu::new(model(), Options { vram: 8_000_000_000, context: 8192, experts: Some(experts), profile: false }).unwrap();
    {
        let mut ec = g.gpu.experts.lock().unwrap();
        for (layer, e) in (0..4).flat_map(|l| (0..experts).map(move |e| (l, e))) {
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

const CHUNKS: [usize; 6] = [1, 2, 5, 40, 1, 17];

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
            same("mix", &g.fetch(&h).unwrap(), &h_want.data, 1e-5);
            same("shares", &g.fetch(&share).unwrap(), &share_want.data, 1e-5);
            g.combine(&mut xd.slice_mut(..), &h.slice(..), &share.slice(..), n).unwrap();
            r.combine(&mut x, &h_want, &share_want);
            same("combine", &g.fetch(&xd).unwrap(), &x.data, 1e-5);
        }
    }
}

#[test]
fn deltanet() {
    let (Some(g), r) = (gpu(1), reference()) else { return };
    let (mut rng, mut st) = (Rng(3), r.state());
    for n in CHUNKS {
        let x = rng.rows(n, 256);
        let y = g.deltanet(0, &g.send(&x.data).unwrap(), n).unwrap();
        same("DeltaNet", &g.fetch(&y).unwrap(), &r.deltanet(0, &x, &mut st.layers[0]).unwrap().data, 1e-4);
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
    let (Some(mut g), r) = (gpu(1), reference()) else { return };
    let (mut rng, mut st) = (Rng(4), r.state());
    for n in CHUNKS.into_iter().chain([512, 512, 440, 1, 33]) {
        let x = rng.rows(n, 256);
        let xd = g.send(&x.data).unwrap();
        let y = g.attention(3, &xd, g.pos, n).unwrap();
        same(&format!("attention at {}", g.pos), &g.fetch(&y).unwrap(), &r.attention(3, &x, g.pos, &mut st.layers[3]).unwrap().data, 3e-3);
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
            assert_eq!(got[..want.len().min(64)], want[..want.len().min(64)], "blocks read at position {}", seen - 1);
        }
    }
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
        assert!(steps[2] == 0 && steps[1] < got.len() / 10_000);
    }
}

#[test]
fn ngram() {
    let (Some(mut g), r) = (gpu(1), reference()) else { return };
    let (mut rng, mut st) = (Rng(5), r.state());
    let cfg = g.q.ngram.clone().unwrap();
    for n in CHUNKS {
        // Few different tokens, so that some rows repeat and some tokens are EOS (5).
        let tokens: Vec<u32> = (0..n).map(|_| rng.next() % 12).collect();
        let mut x = rng.rows(n, 1024);
        let mut xd = g.send(&x.data).unwrap();
        let rows = g.start_ngram(&tokens);
        g.ngram(&mut xd.slice_mut(..), n, &rows).unwrap();
        let add = r.ngram(&cfg, &x, &tokens, &mut st).unwrap();
        x.data.iter_mut().zip(&add.data).for_each(|(a, b)| *a += b);
        same("n-gram", &g.fetch(&xd).unwrap(), &x.data, 1e-4);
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
    // A group runs every expert on the GPU, whether it is in VRAM or not: exact.
    for count in [16, 5] {
        let (Some(g), r) = (gpu(count), reference()) else { return };
        let mut rng = Rng(11);
        for n in [64, 700, 2048] {
            let x = rng.rows(n, 256);
            let y = g.experts_group(1, &g.send(&x.data).unwrap(), n).unwrap();
            same(&format!("{count} experts in VRAM, {n} tokens"), &g.fetch(&y).unwrap(), &r.experts(1, &x).unwrap().data, 3e-5);
        }
    }
    // All in VRAM: exact. Some on the CPU, which rounds its inputs to 8 bits: close.
    for (count, limit) in [(16, 1e-5), (5, 0.02)] {
        let (Some(g), r) = (gpu(count), reference()) else { return };
        let mut rng = Rng(7);
        for n in [1, 7, 60] {
            let x = rng.rows(n, 256);
            let y = g.experts(1, &g.send(&x.data).unwrap(), n).unwrap();
            let e = rms_error(&g.fetch(&y).unwrap(), &r.experts(1, &x).unwrap().data);
            println!("{count} experts in VRAM: {e:.1e}");
            assert!(e < limit, "{count} experts in VRAM: off by {e:.1e}");
        }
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
    // Two groups with experts passing through VRAM, then small batches with all of them there.
    for (experts, size) in [(5, 4300), (16, 33)] {
        let Some(mut g) = gpu(experts) else { return };
        let got: Vec<f32> = tokens.chunks(size).flat_map(|c| g.forward(c, true).unwrap().data).collect();
        let per: Vec<f32> = got.chunks_exact(512).zip(want.data.chunks_exact(512)).map(|(a, b)| error(a, b)).collect();
        let far = per.iter().filter(|e| **e > 1e-3).count();
        println!("logits, {size} at a time: {far} of {} tokens off by more than 1e-3, worst {:.1e}", per.len(), per.iter().fold(0.0, |a, b| f32::max(a, *b)));
        // A block that scores just as well as the last one picked can take its place.
        assert!(far < 26);
        g.reset().unwrap();
        let last = g.forward(&tokens[..700], false).unwrap();
        same("last logits alone", &last.data, &want.data[699 * 512..700 * 512], 1e-3);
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
    let g = Qwen4Gpu::new(file, Options { vram: 8_000_000_000, context: 2048, experts: Some(8), profile: false }).unwrap();
    for name in ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.hc_attn_up.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.ffn_gate_inp.weight"] {
        let (rows, cols) = { let t = g.gpu.resident(name).unwrap().1; (t.rows, t.cols) };
        for n in [16, 24, 32, 128, 512] {
            let x = g.send(&vec![0.5; n * cols]).unwrap();
            let run = |old: bool| {
                let mut best = f64::MAX;
                for _ in 0..8 {
                    g.gpu.stream.synchronize().unwrap();
                    let t0 = Instant::now();
                    let _y = g.mul_with(name, &x, n, old).unwrap();
                    g.gpu.stream.synchronize().unwrap();
                    best = best.min(t0.elapsed().as_secs_f64());
                }
                (rows * cols * n) as f64 / best / 1e12
            };
            println!("{name:<34} n {n:>3}: old {:.2}  new {:.2}  tera-products/s", run(true), run(false));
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
