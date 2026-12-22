//! Omni's CPU reference against Qwen's published model code, on a small random
//! model with every kind of layer. `tools/make_tiny_qwen4.py` made the files.

use omni::gguf::GgufFile;
use omni::reference::Reference;

const TOKENS: usize = 61;

fn data(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// Largest difference, relative to the size of the expected values.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / size
}

/// Runs the tokens in chunks and returns the worst error of each layer, then of
/// the logits.
fn run(chunk: usize) -> Vec<f32> {
    let file = GgufFile::open(&data("tiny_qwen4.gguf")).unwrap();
    let m = Reference::new(&file).unwrap();
    let want: Vec<f32> = std::fs::read(data("tiny_qwen4_expected.f32")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let (tokens, want) = want.split_at(TOKENS);
    let tokens: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
    let mut got = vec![Vec::new(); m.cfg.n_layers + 1];
    let mut st = m.state();
    for c in tokens.chunks(chunk) {
        let h = m.forward(&mut st, c, |i, x| got[i].extend_from_slice(&x.data)).unwrap();
        got[m.cfg.n_layers].extend(m.logits(&h).unwrap().data);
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
fn matches_qwens_code() {
    let e = run(TOKENS);
    println!("worst relative error per layer, then logits: {e:?}");
    assert!(e.iter().all(|&e| e < 1e-4), "{e:?}");
}

#[test]
fn chunks_carry_state_over() {
    for chunk in [1, 2, 7, 40] {
        let e = run(chunk);
        assert!(e.iter().all(|&e| e < 1e-4), "chunks of {chunk}: {e:?}");
    }
}
