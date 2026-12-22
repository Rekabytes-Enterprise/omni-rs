//! GGUF reader: header, metadata, tensor table, and memory-mapped tensor data.
//!
//! `Header::read` reads only the header, so it also works on a partial download
//! (the first ~11 MB of the older files hold the whole header and vocabulary).
//! `GgufFile::open` maps the full file and hands out tensor bytes without copying.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Short human-readable form; long arrays and strings are summarised.
    pub fn summary(&self) -> String {
        match self {
            Value::Str(s) if s.len() > 80 => format!("{:?}… ({} chars)", &s[..s.floor_char_boundary(60)], s.len()),
            Value::Str(s) => format!("{s:?}"),
            Value::Array(a) if a.len() > 8 => format!("[{} items]", a.len()),
            Value::Array(a) => format!("[{}]", a.iter().map(|v| v.summary()).collect::<Vec<_>>().join(", ")),
            Value::F32(v) => format!("{v}"),
            Value::F64(v) => format!("{v}"),
            Value::Bool(v) => format!("{v}"),
            other => other.as_u64().map(|v| v.to_string()).unwrap_or_else(|| format!("{other:?}")),
        }
    }
}

/// The ggml tensor types this engine knows the size of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::BF16,
            o => Self::Other(o),
        }
    }

    /// (elements per block, bytes per block)
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Other(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (input) dimension, dims[1] the rows.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset from the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn size_bytes(&self) -> Result<u64> {
        let (bs, ts) = self.ty.block().with_context(|| format!("unsupported tensor type {:?} for {}", self.ty, self.name))?;
        let n = self.n_elements();
        if !n.is_multiple_of(bs) {
            bail!("{}: {} elements is not a multiple of block size {}", self.name, n, bs);
        }
        Ok(n / bs * ts)
    }

    pub fn rows(&self) -> u64 {
        self.dims.iter().skip(1).product()
    }

    pub fn cols(&self) -> u64 {
        self.dims.first().copied().unwrap_or(1)
    }
}

#[derive(Debug, Clone)]
pub struct Header {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset of the tensor data section.
    pub data_offset: u64,
}

impl Header {
    pub fn read_path(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Self::read(&mut BufReader::with_capacity(1 << 20, f))
    }

    pub fn read<R: Read>(r: &mut R) -> Result<Self> {
        let mut r = Counting { inner: r, pos: 0 };
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            bail!("not a GGUF file (magic {:?})", magic);
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            let value = r.value(ty).with_context(|| format!("metadata key {key}"))?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                bail!("tensor {name} has {n_dims} dims");
            }
            let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let ty = GgmlType::from_u32(r.u32()?);
            let offset = r.u64()?;
            tensors.push(TensorInfo { name, dims, ty, offset });
        }

        let alignment = metadata.get("general.alignment").and_then(Value::as_u64).unwrap_or(DEFAULT_ALIGNMENT);
        let data_offset = r.pos.div_ceil(alignment) * alignment;
        Ok(Header { version, metadata, tensors, data_offset })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Size of the whole file implied by the tensor table.
    pub fn expected_file_size(&self) -> Result<u64> {
        let mut end = 0;
        for t in &self.tensors {
            end = end.max(t.offset + t.size_bytes()?);
        }
        Ok(self.data_offset + end)
    }
}

/// A fully mapped GGUF file.
pub struct GgufFile {
    pub header: Header,
    mmap: Mmap,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let header = Header::read_path(path)?;
        let file = File::open(path)?;
        // SAFETY: the file is opened read-only; the engine never writes to the
        // mapping. Modifying the file on disk while it is mapped is undefined, as
        // for any mmap-based model loader.
        let mmap = unsafe { Mmap::map(&file)? };
        let need = header.expected_file_size()?;
        if (mmap.len() as u64) < need {
            bail!("{} is {} bytes but its tensor table needs {} (partial download?)", path.display(), mmap.len(), need);
        }
        Ok(Self { header, mmap })
    }

    /// Absolute file offset of a tensor's data.
    pub fn tensor_offset(&self, name: &str) -> Result<usize> {
        let t = self.header.tensor(name).with_context(|| format!("tensor {name} not in file"))?;
        Ok((self.header.data_offset + t.offset) as usize)
    }

    /// Drops this process's pages for a byte range of the file (they are read
    /// from disk again if touched later). Keeps RAM use down for weights that
    /// were copied to the GPU.
    pub fn release(&self, start: usize, len: usize) {
        const PAGE: usize = 4096;
        let s = start.div_ceil(PAGE) * PAGE;
        let e = ((start + len) / PAGE * PAGE).min(self.mmap.len());
        if e > s {
            // SAFETY: the mapping is read-only and file-backed, so dropping pages
            // only means they are read from the file again on the next access.
            let _ = unsafe { self.mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, s, e - s) };
        }
    }

    /// Drops this process's pages for the whole file (see `release`).
    pub fn release_all(&self) {
        self.release(0, self.mmap.len());
    }

    pub fn tensor_data(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.header.tensor(name).with_context(|| format!("tensor {name} not in file"))?;
        let start = (self.header.data_offset + t.offset) as usize;
        let len = t.size_bytes()? as usize;
        Ok((t, &self.mmap[start..start + len]))
    }
}

struct Counting<'a, R: Read> {
    inner: &'a mut R,
    pos: u64,
}

impl<R: Read> Counting<'_, R> {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.inner.read_exact(buf).context("unexpected end of GGUF header")?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.read_exact(&mut b)?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 1 << 26 {
            bail!("string length {n} is not plausible");
        }
        let mut b = vec![0u8; n as usize];
        self.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.bytes::<1>()?[0]),
            1 => Value::I8(self.bytes::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.bytes()?)),
            3 => Value::I16(i16::from_le_bytes(self.bytes()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.bytes()?)),
            6 => Value::F32(f32::from_le_bytes(self.bytes()?)),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 1 << 24 {
                    bail!("array length {n} is not plausible");
                }
                let mut items = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    items.push(self.value(et)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            12 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            t => bail!("unknown metadata type {t}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a tiny GGUF v3 file in memory.
    pub(crate) fn tiny_gguf() -> Vec<u8> {
        fn s(out: &mut Vec<u8>, v: &str) {
            out.extend((v.len() as u64).to_le_bytes());
            out.extend(v.as_bytes());
        }
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // kv
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen35");
        s(&mut b, "qwen35.block_count");
        b.extend(4u32.to_le_bytes());
        b.extend(33u32.to_le_bytes());
        s(&mut b, "w");
        b.extend(2u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..8 {
            b.extend((i as f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn reads_tiny_file() {
        let bytes = tiny_gguf();
        let h = Header::read(&mut bytes.as_slice()).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(h.get("general.architecture").unwrap().as_str(), Some("qwen35"));
        assert_eq!(h.get("qwen35.block_count").unwrap().as_u64(), Some(33));
        let t = h.tensor("w").unwrap();
        assert_eq!((t.cols(), t.rows()), (4, 2));
        assert_eq!(h.data_offset % 32, 0);
        assert_eq!(h.expected_file_size().unwrap(), bytes.len() as u64);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = tiny_gguf();
        bytes[0] = b'X';
        assert!(Header::read(&mut bytes.as_slice()).is_err());
    }
}
