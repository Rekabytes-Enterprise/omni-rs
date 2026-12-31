//! Omni's CPU reference against the published Inkling 2 code, on a small random
//! model with every kind of layer. `tools/make_tiny_inkling2.py` made the files.

use omni::gguf::GgufFile;
use omni::inkling_reference::InklingReference;

const TOKENS: usize = 61;
/// The published code differs this much from itself in double precision: up to 1.6e-4 after 16 visits. The rest is room
/// for other compilers.
const ROUNDING: f32 = 5e-4;

fn data(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// Largest difference, relative to the size of the expected values.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / size
}

/// Runs the tokens in chunks and returns the worst error after each visit of a
/// layer, then of the logits.
fn run(chunk: usize, change: impl Fn(&mut InklingReference)) -> Vec<f32> {
    let file = GgufFile::open(&data("tiny_inkling2.gguf")).unwrap();
    let mut m = InklingReference::new(&file).unwrap();
    change(&mut m);
    let want: Vec<f32> = std::fs::read(data("tiny_inkling2_expected.f32")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let (tokens, want) = want.split_at(TOKENS);
    let tokens: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
    let visits = m.c.visits().len();
    let mut got = vec![Vec::new(); visits + 1];
    let mut st = m.state();
    for c in tokens.chunks(chunk) {
        let h = m.forward(&mut st, c, |i, x| got[i].extend_from_slice(&x.data)).unwrap();
        got[visits].extend(m.logits(&h).unwrap().data);
    }
    assert_eq!(got.iter().map(Vec::len).sum::<usize>(), want.len());
    let mut at = 0;
    got.iter()
        .map(|g| {
            at += g.len();
            error(g, &want[at - g.len()..at])
        })
        .collect()
}

#[test]
fn matches_the_published_code() {
    let e = run(TOKENS, |_| {});
    println!("worst relative error per visit, then logits: {e:?}");
    assert!(e.iter().all(|&e| e < ROUNDING), "{e:?}");
}

#[test]
fn chunks_carry_state_over() {
    for chunk in [1, 2, 7, 40] {
        let e = run(chunk, |_| {});
        assert!(e.iter().all(|&e| e < ROUNDING), "chunks of {chunk}: {e:?}");
    }
}

#[test]
fn small_mistakes_are_noticed() {
    let changes: [(&str, fn(&mut InklingReference)); 6] = [
        ("window", |m| m.c.window -= 1),
        ("growth at late positions", |m| m.c.log_alpha *= 1.05),
        ("length of queries and keys", |m| m.c.qk_clip *= 1.01),
        ("length of position vectors", |m| m.c.rel_clip *= 1.01),
        ("limit in the experts", |m| m.c.gate_cap *= 1.01),
        ("limit of the output", |m| m.c.logit_cap *= 1.05),
    ];
    for (what, change) in changes {
        let worst = run(TOKENS, change).into_iter().fold(0.0, f32::max);
        assert!(worst > 2.0 * ROUNDING, "{what}: {worst}");
    }
}
