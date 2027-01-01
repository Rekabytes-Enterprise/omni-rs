use super::*;
use crate::inkling_reference::InklingReference;

/// Keys and values are 16-bit numbers on the card, which the reference's aren't, or 8-bit ones in the global layers.
const ROUNDING: f32 = 5e-3;
const ROUNDING_8: f32 = 2e-2;

fn tiny() -> &'static GgufFile {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny_inkling2.gguf");
    Box::leak(Box::new(GgufFile::open(&path).unwrap()))
}

/// This needs no card.
#[test]
fn kernels_compile() {
    let cfg = ModelConfig::from_header(&tiny().header).unwrap();
    let source = source(&cfg, cfg.inkling.as_ref().unwrap());
    if let Err(e) = compile_ptx_with_opts(source, CompileOptions { arch: Some("compute_80"), ..Default::default() }) {
        panic!("{}", format!("{e:?}").replace("\\n", "\n"));
    }
}

fn size(v: &[f32]) -> f32 {
    (v.iter().map(|v| v * v).sum::<f32>() / v.len() as f32).sqrt()
}

/// The rows of `got` that differ from `want`, with their error relative to all of `want`.
fn wrong(got: &[f32], want: &[f32], dim: usize, most: f32) -> Vec<(usize, f32)> {
    assert_eq!(got.len(), want.len());
    let rows = got.chunks_exact(dim).zip(want.chunks_exact(dim));
    let all = size(want);
    rows.map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / all).enumerate().filter(|(_, e)| e.is_nan() || *e > most).collect()
}

/// Every visit starts from the reference's state, so that an error can't spread. Two experts with almost the same score
/// can change places by rounding, which moves a token and, through the convolution, the 3 after it.
#[test]
fn matches_the_reference() {
    compare(false, ROUNDING);
    compare(true, ROUNDING_8);
}

fn compare(kv8: bool, most: f32) {
    let file = tiny();
    let reference = InklingReference::new(file).unwrap();
    let mut m = InklingGpu::new(file, Options { vram: u64::MAX, context: 512, kv8, pin: 30_000, profile: false, mtp: None }).unwrap();
    // Room for 20 of the 64 experts, so that the CPU computes others and they change places.
    m.experts.limit(20);
    let tokens: Vec<u32> = (0..340).map(|i| 2 + (i * 37 + i / 7) % 88).collect();
    let (visits, dim) = (m.visits.len(), m.cfg.hidden);
    for chunk in [340, 40, 7, 1] {
        m.reset().unwrap();
        let mut st = reference.state();
        let mut off = vec![];
        for c in tokens.chunks(chunk) {
            let mut want = vec![vec![]; visits];
            let from = st.pos;
            let h = reference.forward(&mut st, c, |i, x| want[i] = x.data.clone()).unwrap();
            let scores = reference.logits(&h).unwrap();
            let got = m
                .forward_seen(c, true, Some(&mut |i, x| {
                    off.extend(wrong(&x, &want[i], dim, most).into_iter().map(|(t, e)| (i, from + t, e)));
                    want[i].clone()
                }))
                .unwrap();
            assert_eq!(wrong(&got.data, &scores.data, scores.dim, most), [], "chunks of {chunk}: scores");
        }
        println!("chunks of {chunk}: {} of {} rows off: {off:?}", off.len(), tokens.len() * visits);
        assert!(off.len() <= tokens.len() * visits / 200, "chunks of {chunk}: {} rows are off", off.len());
    }
    println!("{}", m.report());
}

fn real() -> &'static GgufFile {
    let path = std::env::var("OMNI_INKLING").expect("OMNI_INKLING names the model file");
    Box::leak(Box::new(GgufFile::open(std::path::Path::new(&path)).unwrap()))
}

/// The real model in all its number formats, against the reference:
/// OMNI_INKLING=model.gguf cargo test --release --features cuda real_model_matches -- --ignored --nocapture
#[test]
#[ignore = "needs the model file and a free card"]
fn real_model_matches_the_reference() {
    let file = real();
    let reference = InklingReference::new(file).unwrap();
    let mut m = InklingGpu::new(file, Options { vram: 8_200_000_000, context: 4096, kv8: true, pin: 8_000_000_000, profile: false, mtp: None }).unwrap();
    let text = "fn merge(a: &[i32], b: &[i32]) -> Vec<i32> {\n    let (mut i, mut j) = (0, 0);\n    let mut out = Vec::with_capacity(a.len() + b.len());\n    while i < a.len() && j < b.len() {";
    let tokens = crate::tokenizer::Tokenizer::from_header(&file.header).unwrap().encode(text).unwrap();
    let (visits, dim) = (m.visits.len(), m.cfg.hidden);
    // First together, all on the card, then a few at a time, with the CPU.
    for chunk in [tokens.len(), 5] {
        m.reset().unwrap();
        let mut st = reference.state();
        let mut errors = vec![vec![]; visits];
        for c in tokens.chunks(chunk) {
            let mut want = vec![vec![]; visits];
            let h = reference.forward(&mut st, c, |i, x| want[i] = x.data.clone()).unwrap();
            let scores = reference.logits(&h).unwrap();
            let got = m
                .forward_seen(c, true, Some(&mut |i, x| {
                    for (a, b) in x.chunks_exact(dim).zip(want[i].chunks_exact(dim)) {
                        errors[i].push(size(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()) / size(b));
                    }
                    want[i].clone()
                }))
                .unwrap();
            let e = size(&got.data.iter().zip(&scores.data).map(|(a, b)| a - b).collect::<Vec<_>>()) / size(&scores.data);
            assert!(e < 1e-3, "scores: {e}");
        }
        let mut worst = 0.0f32;
        for (i, e) in errors.iter_mut().enumerate() {
            e.sort_by(f32::total_cmp);
            let Visit { layer, pass } = m.visits[i];
            println!("layer {layer:2} pass {pass}: median error {:.5}, largest {:.5}", e[e.len() / 2], e[e.len() - 1]);
            assert!(e.iter().all(|e| e.is_finite()), "layer {layer} pass {pass}: NaN or infinity");
            worst = worst.max(e[e.len() / 2]);
        }
        println!("{} tokens in chunks of {chunk}: worst median {worst}\n{}", tokens.len(), m.report());
        assert!(worst < 0.01, "{worst}");
    }
}

/// Goes away from a chat and back, to its end and to a save point, and compares with a chat that never stopped. `far` is
/// where the save point is.
fn goes_back(m: InklingGpu, tokens: &[u32], far: usize, close: f32) {
    let m = Hosted::new(m);
    let run = |id, at: usize, to: usize| m.run_model(id, at, &tokens[at..to]).unwrap();
    let same = |a: &[f32], b: &[f32]| {
        let e = size(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()) / size(b);
        println!("off by {e}");
        assert!(e < close, "{e}");
    };
    // Bit for bit, so rounding in a run can't hide a wrong copy.
    let copy = |p: &Parked| {
        let mut out = vec![];
        m.write_parked(p, &mut W::new(&mut out)).unwrap();
        out
    };
    let end = tokens.len();
    run(1, 0, far);
    let mark = m.mark(1).unwrap().unwrap();
    let early = m.park(1).unwrap().unwrap();
    let middle = run(1, far, end - 20);
    let whole = m.park(1).unwrap().unwrap();
    let last = run(1, end - 20, end);
    // Another chat uses the card in between.
    run(2, 0, 30);
    assert!(m.run_model(1, end - 20, &tokens[..1]).is_err());
    // To the end, by way of a file.
    let mut file = vec![];
    m.write_parked(&whole, &mut W::new(&mut file)).unwrap();
    let read = m.read_parked(&mut R::new(&mut &file[..], file.len() as u64)).unwrap();
    assert_eq!(read.bytes, whole.bytes);
    m.unpark(3, &read).unwrap();
    assert!(copy(&m.park(3).unwrap().unwrap()) == file);
    same(&run(3, end - 20, end), &last);
    // To the save point, with the later copy.
    m.unpark_at(4, &whole, &mark).unwrap();
    assert!(copy(&m.mark(4).unwrap().unwrap()) == copy(&mark));
    assert!(copy(&m.park(4).unwrap().unwrap()) == copy(&early));
    same(&run(4, far, end - 20), &middle);
    same(&run(4, end - 20, end), &last);
    assert!(m.unpark_at(5, &mark, &mark).is_err() && m.read_parked(&mut R::new(&mut &file[..], file.len() as u64 - 4)).is_err());
    println!("{} MB for a chat of {} tokens, {} MB for a save point; {}", whole.bytes / 1_000_000, end - 20, mark.bytes / 1_000_000, m.report().unwrap());
}

#[test]
fn a_chat_goes_on_after_a_break() {
    let tokens: Vec<u32> = (0..400).map(|i| 2 + (i * 39 + i / 8) % 88).collect();
    for kv8 in [false, true] {
        let m = InklingGpu::new(tiny(), Options { vram: u64::MAX, context: 512, kv8, pin: 30_000, profile: false, mtp: None }).unwrap();
        // Its experts are random, so a near tie between two of them moves the scores a lot.
        goes_back(m, &tokens, 200, 0.2);
    }
}

/// Wrong guesses are taken back: what the convolutions remember is then the same as in a chat without them, but for
/// rounding, because the tokens ran in other groups.
#[test]
fn guesses_can_be_taken_back() {
    let m = Hosted::new(InklingGpu::new(tiny(), Options { vram: u64::MAX, context: 512, kv8: false, pin: 30_000, profile: false, mtp: None }).unwrap());
    let tokens: Vec<u32> = (0..400).map(|i| 2 + (i * 37 + i / 7) % 88).collect();
    for (from, right, wrong) in [(300, 1, 7), (300, 2, 1), (300, 3, 60), (300, 9, 3), (0, 1, 5)] {
        let state = |id: u64, guesses: bool| {
            if from > 0 {
                m.run_model(id, 0, &tokens[..from]).unwrap();
            }
            let mut now = tokens[from..from + right].to_vec();
            if guesses {
                now.extend((0..wrong).map(|i| 3 + i));
            }
            assert_eq!(m.run_drafts(id, from, &now).unwrap().len(), now.len());
            m.rollback_kv(id, from + right).unwrap();
            let p = m.park(id).unwrap().unwrap();
            let c = copied(&p).unwrap();
            assert_eq!(c.pos, from + right);
            c.visits.iter().flat_map(|v| v.convs.clone()).collect::<Vec<_>>()
        };
        let (got, want) = (state(1, true), state(2, false));
        let mut off: Vec<f32> = got.iter().zip(&want).map(|(a, b)| size(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()) / size(b)).collect();
        off.sort_by(f32::total_cmp);
        println!("{right} right and {wrong} wrong after {from}: off by {} (middle), {} (worst)", off[off.len() / 2], off[off.len() - 1]);
        assert!(off[off.len() / 2] < 1e-3 && off[off.len() * 9 / 10] < 0.05);
        assert!(m.rollback_kv(2, from).is_err());
    }
}

/// The same with the real model and a text that takes VRAM from the experts, with a list of experts at the end.
#[test]
#[ignore = "needs the model file and a free card"]
fn real_chat_goes_on_after_a_break() {
    let file = real();
    let new = || InklingGpu::new(file, Options { vram: 8_200_000_000, context: 131_072, kv8: true, pin: 8_000_000_000, profile: false, mtp: None }).unwrap();
    let text = std::fs::read_to_string(std::env::var("OMNI_BENCH_TEXT").unwrap()).unwrap();
    let tokens = crate::tokenizer::Tokenizer::from_header(&file.header).unwrap().encode(&text).unwrap();
    let m = new();
    let before = m.report();
    println!("{before}");
    // Which experts run on the CPU changes from run to run, and with it the rounding. The copies are compared bit for bit.
    goes_back(m, &tokens, 2048, 0.3);
    let m = Hosted::new(new());
    assert!(m.report().unwrap().split(" slots").next() == before.split(" slots").next(), "VRAM wasn't freed: {:?}", m.report());
    m.run_model(1, 0, &tokens[..300]).unwrap();
    let list = std::env::temp_dir().join(format!("omni-inkling-{}.hot", std::process::id()));
    let held = m.save_hot(&list, 7).unwrap().unwrap();
    drop(m);
    let m = Hosted::new(new());
    assert!(m.load_hot(&list, 8).is_err());
    let t = Instant::now();
    let loaded = m.load_hot(&list, 7).unwrap();
    println!("{held} experts were in VRAM, {loaded} loaded in {:.1} s", t.elapsed().as_secs_f64());
    std::fs::remove_file(&list).unwrap();
    assert!(loaded >= held);
}

/// Speed on real text, from the file OMNI_BENCH_TEXT.
#[test]
#[ignore = "needs the model file and a free card"]
fn bench_inkling() {
    let get = |k: &str, or: usize| std::env::var(k).map_or(or, |v| v.parse().unwrap());
    if let Err(e) = crate::q8::init_threads(get("OMNI_BENCH_THREADS", 4)) {
        println!("{e}");
    }
    let file = real();
    let tok = crate::tokenizer::Tokenizer::from_header(&file.header).unwrap();
    let mut m = InklingGpu::new(file, Options { vram: 8_200_000_000, context: get("OMNI_BENCH_CTX", 32_768), kv8: false, pin: get("OMNI_BENCH_PIN", 12) as u64 * 1_000_000_000, profile: get("OMNI_BENCH_PROFILE", 0) == 1, mtp: None }).unwrap();
    let text = std::fs::read_to_string(std::env::var("OMNI_BENCH_TEXT").unwrap()).unwrap();
    let text = format!("<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>{text}\n\nExplain what this code does.<|end_message|><|message_model|>");
    let tokens = tok.encode(&text).unwrap();
    let best = |r: &Rows| crate::ops::argmax(r.row(r.len() - 1)) as u32;
    let t = std::time::Instant::now();
    let mut next = best(&m.forward(&tokens, false).unwrap());
    let took = t.elapsed().as_secs_f64();
    println!("read {} tokens in {took:.2} s: {:.0} tokens/s\n{}", tokens.len(), tokens.len() as f64 / took, m.report());
    m.take_times();
    m.reset().unwrap();
    let t = std::time::Instant::now();
    m.forward(&tokens, false).unwrap();
    let took = t.elapsed().as_secs_f64();
    println!("again, with the experts in RAM: {took:.2} s: {:.0} tokens/s", tokens.len() as f64 / took);
    let times = |m: &InklingGpu, n: usize| m.take_times().iter().for_each(|(p, t)| println!("  {p:<26}{:8.2} ms", t.as_secs_f64() * 1e3 / n as f64));
    times(&m, 1);
    let mut out = vec![];
    for part in 0..get("OMNI_BENCH_PARTS", 4) {
        let t = std::time::Instant::now();
        for _ in 0..100 {
            out.push(next);
            next = best(&m.forward(&[next], false).unwrap());
        }
        println!("part {part}: {:.1} tokens/s; {}", 100.0 / t.elapsed().as_secs_f64(), m.report());
        times(&m, 100);
    }
    println!("{}", tok.decode(&out).unwrap());
}

/// What each guess adds to a pass: the same text, run 1 to OMNI_BENCH_MOST tokens at a time. OMNI_BENCH_VRAM, in MB, leaves
/// fewer experts on the card, as a long chat does.
#[test]
#[ignore = "needs the model file and a free card"]
fn bench_guesses() {
    let get = |k: &str, or: usize| std::env::var(k).map_or(or, |v| v.parse().unwrap());
    if let Err(e) = crate::q8::init_threads(get("OMNI_BENCH_THREADS", 4)) {
        println!("{e}");
    }
    let file = real();
    let tok = crate::tokenizer::Tokenizer::from_header(&file.header).unwrap();
    let mut m = InklingGpu::new(file, Options { vram: get("OMNI_BENCH_VRAM", 8200) as u64 * 1_000_000, context: 131_072, kv8: true, pin: get("OMNI_BENCH_PIN", 8) as u64 * 1_000_000_000, profile: get("OMNI_BENCH_PROFILE", 0) == 1, mtp: None }).unwrap();
    let text = std::fs::read_to_string(std::env::var("OMNI_BENCH_TEXT").unwrap()).unwrap();
    let text = format!("<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>{text}\n\nExplain what this code does.<|end_message|><|message_model|>");
    let tokens = tok.encode(&text).unwrap();
    let best = |r: &[f32]| crate::ops::argmax(r) as u32;
    let first = |m: &mut InklingGpu| {
        m.reset().unwrap();
        let r = m.forward(&tokens, false).unwrap();
        best(r.row(r.len() - 1))
    };
    let count = get("OMNI_BENCH_TOKENS", 240);
    let mut out = vec![first(&mut m)];
    while out.len() <= count {
        let r = m.forward(&out[out.len() - 1..], false).unwrap();
        out.push(best(r.row(0)));
    }
    // Twice, as the first rounds still bring experts to the card.
    for n in (1..=get("OMNI_BENCH_MOST", 3)).chain(1..=get("OMNI_BENCH_MOST", 3)) {
        first(&mut m);
        m.take_times();
        let (t, mut same, passes) = (Instant::now(), 0, count / n);
        for (i, now) in out[..count].chunks_exact(n).enumerate() {
            let r = m.forward_guesses(now).unwrap();
            same += (0..n).filter(|&j| best(r.row(j)) == out[i * n + j + 1]).count();
        }
        println!("{n} at a time: {:.2} ms per pass; {same} of {} picks the same; {}", t.elapsed().as_secs_f64() * 1e3 / passes as f64, passes * n, m.report());
        m.take_times().iter().for_each(|(p, t)| println!("  {p:<26}{:8.2} ms", t.as_secs_f64() * 1e3 / passes as f64));
    }
}

/// The sizes and the weights of a small file that guesses ahead, with random numbers.
struct Plain {
    hidden: usize,
    heads: [usize; 2],
    hd: usize,
    step: usize,
    w: HashMap<String, Vec<f32>>,
}

const TINY_READS: [usize; 3] = [1, 7, 13];

fn tiny_mtp(cfg: &ModelConfig) -> (Plain, &'static Safetensors) {
    let (h, hd, step, ffn, words) = (cfg.hidden, cfg.head_dim, 32, 64, cfg.vocab + 3);
    let (q, kv) = (cfg.n_head * hd, cfg.n_head_kv * hd);
    let mut list: Vec<(String, Vec<usize>)> = vec![
        ("fuse_weight".into(), vec![4, 4]),
        ("mask_embed".into(), vec![h]),
        ("norm.weight".into(), vec![h]),
        ("markov_head.dflare_norm.weight".into(), vec![h]),
        ("markov_head.hidden_out.weight".into(), vec![h, step]),
        ("markov_head.hidden_out.bias".into(), vec![h]),
        ("markov_head.rnn_proj.weight".into(), vec![3 * step, 2 * (step + h)]),
        ("markov_head.rnn_proj.bias".into(), vec![3 * step]),
        ("markov_head.markov_w1.weight".into(), vec![words, step]),
    ];
    for l in 0..3 {
        for (n, rows, cols) in [("q_proj", q, h), ("k_proj", kv, h), ("v_proj", kv, h), ("k_proj_ctx", kv, h), ("v_proj_ctx", kv, h), ("o_proj", h, q)] {
            list.push((format!("layers.{l}.self_attn.{n}.weight"), vec![rows, cols]));
        }
        list.extend(["q_norm", "k_norm", "k_norm_ctx"].map(|n| (format!("layers.{l}.self_attn.{n}.weight"), vec![hd])));
        list.extend(["dflare_norm", "input_layernorm", "post_attention_layernorm"].map(|n| (format!("layers.{l}.{n}.weight"), vec![h])));
        list.extend([("gate_proj", ffn, h), ("up_proj", ffn, h), ("down_proj", h, ffn)].map(|(n, r, c)| (format!("layers.{l}.mlp.{n}.weight"), vec![r, c])));
    }
    let mut seed = 7u32;
    let mut w = HashMap::new();
    let tensors: Vec<_> = list
        .into_iter()
        .map(|(name, shape)| {
            let values: Vec<f32> = random(&mut seed, shape.iter().product()).iter().map(|v| half::bf16::from_f32(if name.contains("norm.") || name.contains("k_norm_ctx") { 1.0 + 0.3 * v } else { 0.4 * v }).to_f32()).collect();
            let mut used = values.clone();
            // As the card rounds them.
            if shape.len() == 2 && !name.contains("fuse") && !name.contains("markov_w1") {
                crate::ops::dequant_q8_0(&crate::ops::quantize_q8_0(&values), &mut used);
            }
            w.insert(name.clone(), used);
            (name, shape, values)
        })
        .collect();
    let path = std::env::temp_dir().join(format!("omni-tiny-mtp-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::write(&path, crate::safetensors::tests::file(&tensors)).unwrap();
    let file = Box::leak(Box::new(Safetensors::open(&path).unwrap()));
    std::fs::remove_file(&path).unwrap();
    (Plain { hidden: h, heads: [cfg.n_head, cfg.n_head_kv], hd, step, w }, file)
}

/// Numbers from -1 to 1.
fn random(seed: &mut u32, n: usize) -> Vec<f32> {
    let mut next = || {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

impl Plain {
    fn mul(&self, name: &str, x: &[f32]) -> Vec<f32> {
        self.w[name].chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }

    fn norm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let f = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
        x.iter().zip(&self.w[name]).map(|(v, w)| v * f * w).collect()
    }

    /// Norms the heads of a token at `pos` and turns them.
    fn turn(&self, name: &str, x: &[f32], pos: usize) -> Vec<f32> {
        let half = self.hd / 2;
        let one = |h: &[f32]| {
            let v = self.norm(name, h);
            let at = |i: usize| (pos as f32 / 1e6f32.powf(i as f32 / half as f32)).sin_cos();
            let (a, b): (Vec<f32>, Vec<f32>) = (0..half).map(|i| (v[i] * at(i).1 - v[half + i] * at(i).0, v[half + i] * at(i).1 + v[i] * at(i).0)).unzip();
            [a, b].concat()
        };
        x.chunks_exact(self.hd).flat_map(one).collect()
    }

    fn fused(&self, row: usize, norm: &str, states: &[Vec<f32>; 4], t: usize) -> Vec<f32> {
        let share: Vec<f32> = self.w["fuse_weight"][row * 4..][..4].iter().map(|v| v.exp()).collect();
        let all: f32 = share.iter().sum();
        let sum: Vec<f32> = (0..self.hidden).map(|i| (0..4).map(|s| share[s] / all * states[s][t * self.hidden + i]).sum()).collect();
        self.norm(norm, &sum)
    }

    /// 7 guesses after a token with the input `first`, from the states of the tokens before it, with their confidence.
    fn draft(&self, states: &[Vec<f32>; 4], token: u32, first: Vec<f32>, head: impl Fn(&[f32]) -> Vec<f32>) -> Vec<(u32, f32)> {
        let pos = states[0].len() / self.hidden;
        let mut x = vec![self.w["mask_embed"].clone(); 8];
        x[0] = first;
        for l in 0..3 {
            let n = |s: &str| format!("layers.{l}.{s}.weight");
            let from = pos.saturating_sub([1024, 2048, 1024][l]);
            let mut kv: Vec<[Vec<f32>; 2]> = (from..pos)
                .map(|t| {
                    let c = self.fused(l, &n("dflare_norm"), states, t);
                    [self.turn(&n("self_attn.k_norm_ctx"), &self.mul(&n("self_attn.k_proj_ctx"), &c), t), self.mul(&n("self_attn.v_proj_ctx"), &c)]
                })
                .collect();
            let h: Vec<Vec<f32>> = x.iter().map(|x| self.norm(&n("input_layernorm"), x)).collect();
            kv.extend(h.iter().enumerate().map(|(i, h)| [self.turn(&n("self_attn.k_norm"), &self.mul(&n("self_attn.k_proj"), h), pos + i), self.mul(&n("self_attn.v_proj"), h)]));
            for (i, (x, h)) in x.iter_mut().zip(&h).enumerate() {
                let q = self.turn(&n("self_attn.q_norm"), &self.mul(&n("self_attn.q_proj"), h), pos + i);
                let mut out = vec![];
                for (j, q) in q.chunks_exact(self.hd).enumerate() {
                    let of = |v: &[f32]| v[j * self.heads[1] / self.heads[0] * self.hd..][..self.hd].to_vec();
                    let shares: Vec<f32> = kv.iter().map(|[k, _]| (of(k).iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (self.hd as f32).sqrt()).exp()).collect();
                    let all: f32 = shares.iter().sum();
                    out.extend((0..self.hd).map(|d| kv.iter().zip(&shares).map(|([_, v], s)| of(v)[d] * s / all).sum::<f32>()));
                }
                x.iter_mut().zip(self.mul(&n("self_attn.o_proj"), &out)).for_each(|(x, y)| *x += y);
                let h = self.norm(&n("post_attention_layernorm"), x);
                let (gate, up) = (self.mul(&n("mlp.gate_proj"), &h), self.mul(&n("mlp.up_proj"), &h));
                let mid: Vec<f32> = gate.iter().zip(up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                x.iter_mut().zip(self.mul(&n("mlp.down_proj"), &mid)).for_each(|(x, y)| *x += y);
            }
        }
        let last = self.fused(3, "markov_head.dflare_norm.weight", states, pos - 1);
        let (mut state, mut word, mut out) = (vec![0.0; self.step], token, vec![]);
        for x in &x[1..] {
            let x = self.norm("norm.weight", x);
            let input = [&state, &self.w["markov_head.markov_w1.weight"][word as usize * self.step..][..self.step], &x, &last].concat();
            let y: Vec<f32> = self.mul("markov_head.rnn_proj.weight", &input).iter().zip(&self.w["markov_head.rnn_proj.bias"]).map(|(a, b)| a + b).collect();
            let gate = |i: usize| 1.0 / (1.0 + (-y[i]).exp());
            state = (0..self.step).map(|i| gate(i) * state[i] + (1.0 - gate(i)) * y[self.step + i].tanh()).collect();
            let low: Vec<f32> = y[2 * self.step..].iter().map(|v| v.tanh()).collect();
            let add = self.mul("markov_head.hidden_out.weight", &low);
            let h: Vec<f32> = (0..self.hidden).map(|i| x[i] + add[i] + self.w["markov_head.hidden_out.bias"][i]).collect();
            let (best, p) = crate::ops::top_prob(&head(&h));
            out.push((best, p));
            word = best;
        }
        out
    }
}

/// The guesses are those of plain Rust, also after wrong ones were taken back, and after a chat went to RAM and back.
#[test]
fn guesses_match_plain_rust() {
    let file = tiny();
    let reference = InklingReference::new(file).unwrap();
    let cfg = ModelConfig::from_header(&file.header).unwrap();
    let (plain, mtp) = tiny_mtp(&cfg);
    let m = Hosted::new(InklingGpu::new(file, Options { vram: u64::MAX, context: 4096, kv8: false, pin: 30_000, profile: false, mtp: Some((mtp, TINY_READS)) }).unwrap());
    let tokens: Vec<u32> = (0..400).map(|i| 2 + (i * 37 + i / 7) % 88).collect();
    let draft = |id: u64, pos: usize| {
        let mut sure = vec![];
        let guesses = m.draft(id, pos, tokens[pos], 7, &mut |p| { sure.push(p); Verdict::More }).unwrap();
        guesses.into_iter().zip(sure).collect::<Vec<_>>()
    };
    let close = |got: &[(u32, f32)], want: &[(u32, f32)], what: &str| {
        println!("{what}: {got:?}");
        assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 0.02 * b.1), "{what}: not {want:?}");
    };

    // States of the model's own size, on more positions than the caches have.
    let mut seed = 3;
    let far = 3000;
    let states: [Vec<f32>; 4] = std::array::from_fn(|_| random(&mut seed, far * cfg.hidden));
    let of = |from: usize, to: usize| states.each_ref().map(|s| s[from * cfg.hidden..to * cfg.hidden].to_vec());
    {
        let m = &mut m.lock().unwrap().1;
        let mut at = 0;
        for (n, wrong) in [(1, 0), (6, 3), (293, 0), (2048, 0), (9, 31), (640, 0), (3, 0)] {
            let sent = of(at, at + n + wrong).map(|s| Arc::new(m.card.send(&s).unwrap()));
            m.guesser.as_mut().unwrap().unread.push(drafts::Unread { pos: at, n: n + wrong, states: sent });
            at += n;
            m.pos = at;
            m.drop_states();
            let first = m.card.fetch(&m.embed(&[5]).unwrap()).unwrap();
            let want = plain.draft(&of(0, at), 5, first, |h| reference.logits(&Rows { dim: cfg.hidden, data: h.to_vec() }).unwrap().data);
            let mut sure = vec![];
            let got = m.draft(5, 7, &mut |p| { sure.push(p); Verdict::More }).unwrap();
            close(&got.into_iter().zip(sure).collect::<Vec<_>>(), &want, &format!("after {at} tokens"));
        }
    }

    // The states that a pass keeps are the reference's. As above, every visit starts from those.
    let mut want = vec![];
    let last = reference.forward(&mut reference.state(), &tokens[..300], |_, x| want.push(x.data.clone())).unwrap();
    {
        let m = &mut m.lock().unwrap().1;
        m.reset().unwrap();
        m.forward_seen(&tokens[..300], false, Some(&mut |i, _| want[i].clone())).unwrap();
        let kept = &m.guesser.as_ref().unwrap().unread;
        assert_eq!((kept.len(), kept[0].pos, kept[0].n), (1, 0, 300));
        for (s, want) in kept[0].states.iter().zip(TINY_READS.map(|v| &want[v]).into_iter().chain([&last.data])) {
            let off = wrong(&m.card.fetch(s).unwrap(), want, cfg.hidden, ROUNDING);
            assert!(off.len() <= 6, "{off:?}");
        }
    }

    m.run_model(1, 0, &tokens[..300]).unwrap();
    assert_eq!(draft(1, 300).len(), 7);
    m.run_drafts(1, 300, &[&tokens[300..302], &[3, 4, 5]].concat()).unwrap();
    m.rollback_kv(1, 302).unwrap();
    assert_eq!(m.lock().unwrap().1.guesser.as_ref().unwrap().unread.iter().map(|u| (u.pos, u.n)).collect::<Vec<_>>(), [(300, 2)]);
    let after = draft(1, 302);
    let copy = m.park(1).unwrap().unwrap();
    m.run_model(2, 0, &tokens[..30]).unwrap();
    m.unpark(3, &copy).unwrap();
    close(&draft(3, 302), &after, "after a break");
    let mut file = vec![];
    m.write_parked(&copy, &mut W::new(&mut file)).unwrap();
    let read = m.read_parked(&mut R::new(&mut &file[..], file.len() as u64)).unwrap();
    m.unpark(4, &read).unwrap();
    close(&draft(4, 302), &after, "from a file");
    // One without guesses refuses the copy.
    let other = Hosted::new(InklingGpu::new(tiny(), Options { vram: u64::MAX, context: 4096, kv8: false, pin: 30_000, profile: false, mtp: None }).unwrap());
    assert!(other.unpark(1, &copy).is_err() && other.draft(9, 0, 5, 7, &mut |_| Verdict::More).unwrap().is_empty());
}
