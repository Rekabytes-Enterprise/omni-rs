//! Byte-level BPE tokenizer built from the GGUF vocabulary (`tokenizer.ggml.*`).
//!
//! Steps for encoding:
//! 1. Split out special tokens (`<|im_start|>` and other control or user-defined tokens).
//! 2. Pre-tokenize the rest with the model's regex.
//! 3. Map each piece's bytes to GPT-2's printable characters, then apply merges
//!    in rank order.
//!
//! The pre-tokenizer regex is the Qwen3.5 one as best known; if some text
//! tokenizes differently from the original, this is the first place to look.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;

use crate::gguf::{Header, Value};

const PRETOKENIZE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Inkling 2's rule, from the `tokenizer.json` of the official model.
const PRETOKENIZE_INKLING: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    tokens: Vec<String>,
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    /// Special tokens, longest first, so longer ones match before their prefixes.
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pretok: Regex,
}

impl Tokenizer {
    pub fn from_header(h: &Header) -> Result<Self> {
        let model = h.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("?");
        if model != "gpt2" {
            bail!("tokenizer model {model:?} is not supported (expected gpt2-style BPE)");
        }
        let tokens: Vec<String> = h
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("tokenizer.ggml.tokens is missing")?
            .iter()
            .enumerate()
            .map(|(i, v)| v.as_str().map(str::to_owned).with_context(|| format!("token {i} is not a string")))
            .collect::<Result<_>>()?;
        let types: Vec<u64> = match h.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(1)).collect(),
            None => vec![1; tokens.len()],
        };
        let merges = h.get("tokenizer.ggml.merges").and_then(Value::as_array).context("tokenizer.ggml.merges is missing")?;

        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let s = m.as_str().with_context(|| format!("merge {rank} is not a string"))?;
            let (a, b) = s.split_once(' ').with_context(|| format!("merge {rank} ({s:?}) has no space"))?;
            ranks.insert((a.to_owned(), b.to_owned()), rank);
        }

        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        // Type 3 is control, 4 is user-defined: both are matched as whole strings.
        let mut specials: Vec<(String, u32)> =
            tokens.iter().enumerate().filter(|(i, _)| matches!(types.get(*i), Some(3) | Some(4))).map(|(i, t)| (t.clone(), i as u32)).collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut is_special = vec![false; tokens.len()];
        for (_, id) in &specials {
            is_special[*id as usize] = true;
        }

        let byte_to_char = gpt2_byte_chars();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let rule = match h.get("tokenizer.ggml.pre").and_then(Value::as_str) {
            Some("inkling2") => PRETOKENIZE_INKLING,
            _ => PRETOKENIZE,
        };
        let pretok = Regex::new(rule).context("compiling the pre-tokenizer regex")?;
        Ok(Self { tokens, vocab, ranks, specials, is_special, byte_to_char, char_to_byte, pretok })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find the earliest special token; ties go to the longest.
            let hit = self.specials.iter().filter_map(|(s, id)| rest.find(s.as_str()).map(|at| (at, s.len(), *id))).min_by_key(|&(at, len, _)| (at, usize::MAX - len));
            let (plain, special) = match hit {
                Some((at, len, id)) => (&rest[..at], Some((id, at + len))),
                None => (rest, None),
            };
            self.encode_plain(plain, &mut out)?;
            match special {
                Some((id, end)) => {
                    out.push(id);
                    rest = &rest[end..];
                }
                None => break,
            }
        }
        Ok(out)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for m in self.pretok.find_iter(text) {
            let piece = m.context("pre-tokenizer regex failed")?.as_str();
            let mapped: Vec<String> = piece.bytes().map(|b| self.byte_to_char[b as usize].to_string()).collect();
            for sym in self.bpe(mapped) {
                let id = self.vocab.get(&sym).with_context(|| format!("BPE produced {sym:?}, which is not in the vocabulary (piece {piece:?})"))?;
                out.push(*id);
            }
        }
        Ok(())
    }

    fn bpe(&self, mut syms: Vec<String>) -> Vec<String> {
        loop {
            let best = syms
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.ranks.get(&(w[0].clone(), w[1].clone())).map(|r| (*r, i)))
                .min();
            let Some((_, i)) = best else { return syms };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
    }

    /// Bytes a token stands for. Special tokens come back as their literal text.
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        let t = self.tokens.get(id as usize).with_context(|| format!("token id {id} is outside the vocabulary of {}", self.tokens.len()))?;
        if self.is_special[id as usize] {
            return Ok(t.as_bytes().to_vec());
        }
        t.chars()
            .map(|c| self.char_to_byte.get(&c).copied().with_context(|| format!("token {id} ({t:?}) has a character {c:?} outside the byte map")))
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn token_str(&self, id: u32) -> String {
        self.decode(&[id]).unwrap_or_else(|e| format!("<bad token {id}: {e}>"))
    }
}

/// GPT-2's map from bytes to printable unicode characters.
fn gpt2_byte_chars() -> [char; 256] {
    let mut map = ['\0'; 256];
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut next = 256u32;
    for b in 0..256u32 {
        map[b as usize] = if printable(b) {
            char::from_u32(b).unwrap_or('?')
        } else {
            let c = char::from_u32(next).unwrap_or('?');
            next += 1;
            c
        };
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_is_a_bijection() {
        let m = gpt2_byte_chars();
        let set: std::collections::HashSet<char> = m.iter().copied().collect();
        assert_eq!(set.len(), 256);
        assert_eq!(m[b' ' as usize], 'Ġ');
        assert_eq!(m[b'\n' as usize], 'Ċ');
        assert_eq!(m[b'A' as usize], 'A');
    }

    #[test]
    fn pretokenizer_splits_words_and_spaces() {
        let re = Regex::new(PRETOKENIZE).unwrap();
        let parts: Vec<&str> = re.find_iter("Hello world, it's 42!").map(|m| m.unwrap().as_str()).collect();
        assert_eq!(parts, vec!["Hello", " world", ",", " it", "'s", " ", "4", "2", "!"]);
    }
}
