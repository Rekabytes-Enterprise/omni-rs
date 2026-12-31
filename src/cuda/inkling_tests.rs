use super::*;
use crate::inkling_reference::InklingReference;

/// Keys and values are 16-bit numbers on the card, which the reference's aren't.
const ROUNDING: f32 = 5e-3;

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
fn wrong(got: &[f32], want: &[f32], dim: usize) -> Vec<(usize, f32)> {
    assert_eq!(got.len(), want.len());
    let rows = got.chunks_exact(dim).zip(want.chunks_exact(dim));
    let all = size(want);
    rows.map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / all).enumerate().filter(|(_, e)| e.is_nan() || *e > ROUNDING).collect()
}

/// Every visit starts from the reference's state, so that an error can't spread. Two experts with almost the same score
/// can change places by rounding, which moves a token and, through the convolution, the 3 after it.
#[test]
fn matches_the_reference() {
    let file = tiny();
    let reference = InklingReference::new(file).unwrap();
    let mut m = InklingGpu::new(file, Options { vram: u64::MAX, context: 512, pin: 30_000, profile: false }).unwrap();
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
                    off.extend(wrong(&x, &want[i], dim).into_iter().map(|(t, e)| (i, from + t, e)));
                    want[i].clone()
                }))
                .unwrap();
            assert_eq!(wrong(&got.data, &scores.data, scores.dim), [], "chunks of {chunk}: scores");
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
    let mut m = InklingGpu::new(file, Options { vram: 8_200_000_000, context: 4096, pin: 8_000_000_000, profile: false }).unwrap();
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
    let m = InklingGpu::new(tiny(), Options { vram: u64::MAX, context: 512, pin: 30_000, profile: false }).unwrap();
    let tokens: Vec<u32> = (0..400).map(|i| 2 + (i * 37 + i / 7) % 88).collect();
    // Its experts are random, so a near tie between two of them moves the scores a lot.
    goes_back(m, &tokens, 200, 0.2);
}

/// Wrong guesses are taken back: what the convolutions remember is then the same as in a chat without them, but for
/// rounding, because the tokens ran in other groups.
#[test]
fn guesses_can_be_taken_back() {
    let m = Hosted::new(InklingGpu::new(tiny(), Options { vram: u64::MAX, context: 512, pin: 30_000, profile: false }).unwrap());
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
    let new = || InklingGpu::new(file, Options { vram: 8_200_000_000, context: 131_072, pin: 8_000_000_000, profile: false }).unwrap();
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
    let mut m = InklingGpu::new(file, Options { vram: 8_200_000_000, context: get("OMNI_BENCH_CTX", 32_768), pin: get("OMNI_BENCH_PIN", 12) as u64 * 1_000_000_000, profile: get("OMNI_BENCH_PROFILE", 0) == 1 }).unwrap();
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
