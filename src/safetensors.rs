//! Reads the `.safetensors` files that a model's maker publishes. Only 16-bit numbers (BF16), which is what Inkling's
//! guessing file holds.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use half::bf16;
use memmap2::Mmap;
use serde_json::Value;

pub struct Safetensors {
    map: Mmap,
    tensors: HashMap<String, Place>,
}

struct Place {
    shape: Vec<usize>,
    from: usize,
    to: usize,
}

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the file is only read. As with the model file, nobody may change it while it is open.
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        let tensors = places(&map).with_context(|| format!("reading {}", path.display()))?;
        Ok(Self { map, tensors })
    }

    /// The values of a tensor, which must have this shape.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let p = self.place(name, shape)?;
        Ok(floats(&self.map[p.from..p.to]))
    }

    /// One row of a matrix.
    pub fn row(&self, name: &str, shape: [usize; 2], row: usize) -> Result<Vec<f32>> {
        let p = self.place(name, &shape)?;
        ensure!(row < shape[0], "{name} has {} rows, not {row}", shape[0]);
        let from = p.from + row * shape[1] * 2;
        Ok(floats(&self.map[from..from + shape[1] * 2]))
    }

    /// The shape of a matrix.
    pub fn matrix(&self, name: &str) -> Result<[usize; 2]> {
        let shape = &self.tensors.get(name).with_context(|| format!("there is no {name}"))?.shape;
        shape[..].try_into().with_context(|| format!("{name} is no matrix: {shape:?}"))
    }

    fn place(&self, name: &str, shape: &[usize]) -> Result<&Place> {
        let p = self.tensors.get(name).with_context(|| format!("there is no {name}"))?;
        ensure!(p.shape == shape, "{name} is {:?}, not {shape:?}", p.shape);
        Ok(p)
    }
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// The file starts with the length of a JSON list of its tensors, then that list.
fn places(b: &[u8]) -> Result<HashMap<String, Place>> {
    let len = b.first_chunk::<8>().context("the file is too short")?;
    let start = usize::try_from(u64::from_le_bytes(*len)).ok().and_then(|n| n.checked_add(8)).filter(|&s| s <= b.len()).context("the list of tensors is longer than the file")?;
    let list: serde_json::Map<String, Value> = serde_json::from_slice(&b[8..start]).context("the list of tensors is broken")?;
    let mut out = HashMap::new();
    for (name, t) in list.into_iter().filter(|(n, _)| n != "__metadata__") {
        let numbers = |k: &str| t[k].as_array().and_then(|a| a.iter().map(|v| v.as_u64().map(|v| v as usize)).collect::<Option<Vec<_>>>()).with_context(|| format!("{name} has no {k}"));
        ensure!(t["dtype"] == "BF16", "{name} is {}, not BF16", t["dtype"]);
        let (shape, at) = (numbers("shape")?, numbers("data_offsets")?);
        let bytes = shape.iter().try_fold(2usize, |n, d| n.checked_mul(*d));
        let ok = at.len() == 2 && at[0] <= at[1] && at[1] <= b.len() - start && bytes == Some(at[1] - at[0]);
        ensure!(ok, "{name} doesn't fit the file");
        out.insert(name, Place { shape, from: start + at[0], to: start + at[1] });
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A file with these tensors.
    pub(crate) fn file(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
        let (mut list, mut data) = (serde_json::Map::new(), vec![]);
        for (name, shape, values) in tensors {
            let from = data.len();
            data.extend(values.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()));
            list.insert(name.clone(), serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [from, data.len()]}));
        }
        let list = serde_json::to_vec(&list).unwrap();
        [&(list.len() as u64).to_le_bytes()[..], &list, &data].concat()
    }

    #[test]
    fn broken_files_are_refused() {
        let good = file(&[("a".into(), vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, -6.0]), ("b".into(), vec![1], vec![0.5])]);
        let path = std::env::temp_dir().join(format!("omni-safetensors-{}", std::process::id()));
        std::fs::write(&path, &good).unwrap();
        let f = Safetensors::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(f.row("a", [2, 3], 1).unwrap(), [4.0, 5.0, -6.0]);
        assert_eq!(f.values("b", &[1]).unwrap(), [0.5]);
        assert!(f.values("a", &[3, 2]).is_err() && f.values("c", &[1]).is_err() && f.row("a", [2, 3], 2).is_err());
        for cut in [0, 7, 20, good.len() - 1] {
            assert!(places(&good[..cut]).is_err(), "{cut}");
        }
        let mut long = good.clone();
        long[..8].fill(0xff);
        assert!(places(&long).is_err());
    }
}
