//! GGUF reader: header, metadata, tensor table, and memory-mapped tensor data.
//!
//! `Header::read` reads only the header, so it also works on a partial download
//! (the first ~11 MB of the older models' files hold the whole header and vocabulary).
//! `GgufFile::open` maps the full file and hands out tensor bytes without copying.
//!
//! A model can be split into parts named `NAME-00001-of-00003.gguf`. Opening any
//! part opens all of them as one model: metadata comes from the first part, and
//! each tensor remembers its part.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
/// Arrays may hold arrays; a damaged file must not recurse without end.
const MAX_ARRAY_DEPTH: u32 = 4;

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
    /// 4-bit values, 32 per block, with one f16 scale.
    Q4_0,
    Q5_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// 4-bit values through a 16-entry lookup table, 32 per block.
    IQ4NL,
    /// 4-bit floats, 64 per block, with one 8-bit float scale for every 16. Each expert has one more scale, in a
    /// tensor of its own.
    NVFP4,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            30 => Self::BF16,
            40 => Self::NVFP4,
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
            Self::Q4_0 | Self::IQ4NL => (32, 18),
            Self::Q5_0 => (32, 22),
            Self::NVFP4 => (64, 36),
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
    /// Offset from the start of its part's data section.
    pub offset: u64,
    /// Which part of a split model holds the data (0 for a single file).
    pub part: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn size_bytes(&self) -> Result<u64> {
        let (bs, ts) = self.ty.block().with_context(|| format!("unsupported tensor type {:?} for {}", self.ty, self.name))?;
        let n = self.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).with_context(|| format!("{}: dimensions {:?} are not plausible", self.name, self.dims))?;
        if !self.cols().is_multiple_of(bs) {
            bail!("{}: rows of {} values don't divide into blocks of {bs}", self.name, self.cols());
        }
        (n / bs).checked_mul(ts).with_context(|| format!("{}: dimensions {:?} are not plausible", self.name, self.dims))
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
    /// Absolute file offset of the tensor data section, for each part.
    pub data_offsets: Vec<u64>,
}

impl Header {
    pub fn read_path(path: &Path) -> Result<Self> {
        Ok(Self::read_parts(path)?.0)
    }

    fn read_one(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Self::read(&mut BufReader::with_capacity(1 << 20, f)).with_context(|| format!("reading {}", path.display()))
    }

    /// The merged header and the path of every part.
    fn read_parts(path: &Path) -> Result<(Self, Vec<PathBuf>)> {
        let h = Self::read_one(path)?;
        let count = h.get("split.count").and_then(Value::as_u64).unwrap_or(1);
        if count <= 1 {
            return Ok((h, vec![path.to_path_buf()]));
        }
        let paths = split_paths(path, count)?;
        if let Some(p) = paths.iter().find(|p| !p.exists()) {
            bail!("the model is split into {count} files and {} is missing", p.display());
        }
        let mut merged: Option<Self> = None;
        for (i, p) in paths.iter().enumerate() {
            let mut h = Self::read_one(p)?;
            let (no, n) = (h.get("split.no").and_then(Value::as_u64), h.get("split.count").and_then(Value::as_u64));
            if no != Some(i as u64) || n != Some(count) {
                bail!("{} says it is part {:?} of {:?} (counted from 0), expected part {i} of {count}", p.display(), no, n);
            }
            h.tensors.iter_mut().for_each(|t| t.part = i);
            match &mut merged {
                None => merged = Some(h),
                Some(m) => {
                    m.tensors.append(&mut h.tensors);
                    m.data_offsets.append(&mut h.data_offsets);
                }
            }
        }
        let m = merged.context("split model has no parts")?;
        if let Some(want) = m.get("split.tensors.count").and_then(Value::as_u64) {
            if want != m.tensors.len() as u64 {
                bail!("the {count} parts hold {} tensors, but the first part says {want}. Are they from the same model?", m.tensors.len());
            }
        }
        m.check_unique_names()?;
        Ok((m, paths))
    }

    fn check_unique_names(&self) -> Result<()> {
        let mut seen = std::collections::HashSet::with_capacity(self.tensors.len());
        match self.tensors.iter().find(|t| !seen.insert(t.name.as_str())) {
            Some(t) => bail!("tensor {} appears twice", t.name),
            None => Ok(()),
        }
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
            let value = r.value(ty, 0).with_context(|| format!("metadata key {key}"))?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16) as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                bail!("tensor {name} has {n_dims} dims");
            }
            let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let ty = GgmlType::from_u32(r.u32()?);
            let offset = r.u64()?;
            tensors.push(TensorInfo { name, dims, ty, offset, part: 0 });
        }

        let alignment = metadata.get("general.alignment").and_then(Value::as_u64).unwrap_or(DEFAULT_ALIGNMENT);
        if !alignment.is_power_of_two() || alignment > 1 << 20 {
            bail!("alignment {alignment} is not plausible");
        }
        let data_offset = r.pos.div_ceil(alignment) * alignment;
        Ok(Header { version, metadata, tensors, data_offsets: vec![data_offset] })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Size of each part implied by the tensor table.
    pub fn expected_part_sizes(&self) -> Result<Vec<u64>> {
        let mut ends = self.data_offsets.clone();
        for t in &self.tensors {
            let start = self.data_offsets.get(t.part).with_context(|| format!("{} is in part {}, which doesn't exist", t.name, t.part))?;
            let end = start.checked_add(t.offset).and_then(|v| v.checked_add(t.size_bytes().ok()?));
            let end = match end {
                Some(e) => e,
                None => {
                    t.size_bytes()?;
                    bail!("{}: offset {} is not plausible", t.name, t.offset)
                }
            };
            ends[t.part] = ends[t.part].max(end);
        }
        Ok(ends)
    }

    pub fn expected_file_size(&self) -> Result<u64> {
        Ok(self.expected_part_sizes()?.iter().sum())
    }
}

/// The paths of all `count` parts, from the path of any one of them.
fn split_paths(path: &Path, count: u64) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let tail = format!("-of-{count:05}.gguf");
    let stem = name.strip_suffix(&tail).and_then(|s| {
        let (stem, no) = s.split_at_checked(s.len().checked_sub(6)?)?;
        (no.starts_with('-') && no[1..].bytes().all(|b| b.is_ascii_digit())).then_some(stem)
    });
    let Some(stem) = stem else {
        bail!("{} is one of {count} parts, so its name must end in -00001{tail} for the others to be found", path.display());
    };
    Ok((1..=count).map(|i| path.with_file_name(format!("{stem}-{i:05}{tail}"))).collect())
}

/// A fully mapped GGUF model (one mapping per part).
pub struct GgufFile {
    pub header: Header,
    parts: Vec<Mmap>,
    /// Where each part starts when all parts are laid end to end.
    bases: Vec<usize>,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let (header, paths) = Header::read_parts(path)?;
        let need = header.expected_part_sizes()?;
        let (mut parts, mut bases, mut base) = (Vec::new(), Vec::new(), 0usize);
        for (p, need) in paths.iter().zip(need) {
            let file = File::open(p).with_context(|| format!("open {}", p.display()))?;
            // SAFETY: the file is opened read-only; the engine never writes to the
            // mapping. Modifying the file on disk while it is mapped is undefined, as
            // for any mmap-based model loader.
            let mmap = unsafe { Mmap::map(&file)? };
            // A part without tensors may end before the aligned data offset.
            let empty = !header.tensors.iter().any(|t| t.part == parts.len());
            if !empty && (mmap.len() as u64) < need {
                bail!("{} is {} bytes but its tensor table needs {} (partial download?)", p.display(), mmap.len(), need);
            }
            bases.push(base);
            base += mmap.len();
            parts.push(mmap);
        }
        Ok(Self { header, parts, bases })
    }

    /// Size of the model in bytes, all parts together. Saved chats and lists of experts carry it to recognise
    /// their model.
    pub fn fingerprint(&self) -> u64 {
        self.parts.iter().map(|p| p.len() as u64).sum()
    }

    pub fn tensor_offset(&self, name: &str) -> Result<usize> {
        let t = self.header.tensor(name).with_context(|| format!("tensor {name} not in file"))?;
        Ok(self.bases[t.part] + (self.header.data_offsets[t.part] + t.offset) as usize)
    }

    /// Asks the OS to trim whole pages from this process's working set.
    /// The range must lie in one part.
    pub fn release(&self, start: usize, len: usize) {
        const PAGE: usize = 4096;
        let part = self.bases.partition_point(|&b| b <= start).saturating_sub(1);
        let (Some(map), Some(base)) = (self.parts.get(part), self.bases.get(part)) else { return };
        let start = start - base;
        let s = start.div_ceil(PAGE) * PAGE;
        let e = ((start + len) / PAGE * PAGE).min(map.len());
        if e > s {
            Self::release_pages(map, s, e - s);
        }
    }

    fn release_pages(map: &Mmap, from: usize, len: usize) {
        // SAFETY: these pages are backed by a read-only file and can be faulted back in.
        #[cfg(unix)]
        let _ = unsafe { map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, from, len) };
        #[cfg(windows)]
        {
            // On unlocked pages VirtualUnlock trims the working set and returns ERROR_NOT_LOCKED.
            let pages = &map[from..from + len];
            // SAFETY: the slice stays mapped for the call. VirtualUnlock doesn't write to it.
            unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(pages.as_ptr().cast(), pages.len()) };
        }
    }

    /// The part holding a byte range, and the whole pages around the range.
    fn pages_around(&self, start: usize, len: usize) -> Option<(&Mmap, usize, usize)> {
        const PAGE: usize = 4096;
        let part = self.bases.partition_point(|&b| b <= start).checked_sub(1)?;
        let map = self.parts.get(part)?;
        let start = start - self.bases[part];
        let from = start / PAGE * PAGE;
        let to = (start + len).next_multiple_of(PAGE).min(map.len());
        (to > from).then_some((map, from, to - from))
    }

    /// Tells the system that this range is read in small pieces all over, so it
    /// shouldn't read ahead.
    #[cfg(unix)]
    pub fn expect_random_reads(&self, start: usize, len: usize) {
        if let Some((map, from, n)) = self.pages_around(start, len) {
            let _ = map.advise_range(memmap2::Advice::Random, from, n);
        }
    }

    // Windows has no per-range random access hint for file mappings.
    #[cfg(windows)]
    pub fn expect_random_reads(&self, _start: usize, _len: usize) {}

    pub fn prefetch(&self, start: usize, len: usize) {
        self.prefetch_ranges([(start, len)]);
    }

    pub fn prefetch_ranges(&self, ranges: impl IntoIterator<Item = (usize, usize)>) {
        let pages = ranges.into_iter().filter_map(|(start, len)| self.pages_around(start, len));
        #[cfg(unix)]
        for (map, from, n) in pages {
            let _ = map.advise_range(memmap2::Advice::WillNeed, from, n);
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut batch = [WIN32_MEMORY_RANGE_ENTRY::default(); 64];
            let mut pages = pages.peekable();
            while pages.peek().is_some() {
                let mut count = 0;
                for (map, from, n) in pages.by_ref().take(batch.len()) {
                    batch[count] = WIN32_MEMORY_RANGE_ENTRY {
                        VirtualAddress: map[from..from + n].as_ptr().cast_mut().cast(),
                        NumberOfBytes: n,
                    };
                    count += 1;
                }
                // SAFETY: all count entries point inside live mappings of this process.
                unsafe { PrefetchVirtualMemory(GetCurrentProcess(), count, batch.as_ptr(), 0) };
            }
        }
    }

    pub fn release_expert(&self, start: usize, len: usize) {
        #[cfg(windows)]
        {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            use windows_sys::Win32::System::SystemInformation::{GetTickCount64, GlobalMemoryStatusEx, MEMORYSTATUSEX};
            // Keep recently copied weights available to CPU misses while RAM is plentiful.
            static KEEP_UNTIL: AtomicU64 = AtomicU64::new(0);
            // SAFETY: the clock takes no arguments and status is a sized output buffer.
            unsafe {
                let now = GetTickCount64();
                if now < KEEP_UNTIL.load(Relaxed) {
                    return;
                }
                let mut status = MEMORYSTATUSEX::default();
                status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                if GlobalMemoryStatusEx(&mut status) != 0 && status.ullAvailPhys > (4 << 30) {
                    KEEP_UNTIL.store(now + 250, Relaxed);
                    return;
                }
            }
        }
        self.release(start, len);
    }

    /// Like `release`, but also drops the pages at the edges of the range.
    pub fn release_around(&self, start: usize, len: usize) {
        if let Some((map, from, n)) = self.pages_around(start, len) {
            Self::release_pages(map, from, n);
        }
    }

    /// Drops this process's pages for the whole model (see `release`).
    pub fn release_all(&self) {
        for (map, &base) in self.parts.iter().zip(&self.bases) {
            self.release(base, map.len());
        }
    }

    pub fn tensor_data(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.header.tensor(name).with_context(|| format!("tensor {name} not in file"))?;
        let start = (self.header.data_offsets[t.part] + t.offset) as usize;
        let len = t.size_bytes()? as usize;
        Ok((t, &self.parts[t.part][start..start + len]))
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

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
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
                if depth >= MAX_ARRAY_DEPTH {
                    bail!("arrays nested more than {MAX_ARRAY_DEPTH} deep");
                }
                if n > 1 << 24 {
                    bail!("array length {n} is not plausible");
                }
                let mut items = Vec::with_capacity(n.min(1 << 16) as usize);
                for _ in 0..n {
                    items.push(self.value(et, depth + 1)?);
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
        assert_eq!(h.data_offsets[0] % 32, 0);
        assert_eq!(h.expected_file_size().unwrap(), bytes.len() as u64);
    }

    /// One part of a split model, holding one 4x2 F32 tensor filled with `v`.
    fn part(no: u32, count: u32, total: u32, name: &str, v: f32) -> Vec<u8> {
        let s = |out: &mut Vec<u8>, v: &str| {
            out.extend((v.len() as u64).to_le_bytes());
            out.extend(v.as_bytes());
        };
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for (k, v) in [("split.no", no), ("split.count", count), ("split.tensors.count", total)] {
            s(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        s(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().div_ceil(32) * 32, 0);
        (0..8).for_each(|_| b.extend(v.to_le_bytes()));
        b
    }

    /// A fresh folder holding the given files.
    fn folder(tag: &str, files: &[(&str, Vec<u8>)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("omni-gguf-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (n, b) in files {
            std::fs::write(dir.join(n), b).unwrap();
        }
        dir
    }

    #[test]
    fn mapped_data_survives_page_hints() {
        let mut bytes = tiny_gguf();
        bytes.resize(3 * 4096 + 17, 0x5a);
        let dir = folder("hints", &[("model.gguf", bytes.clone())]);
        let file = GgufFile::open(&dir.join("model.gguf")).unwrap();
        file.expect_random_reads(1, bytes.len() - 1);
        file.prefetch(1, bytes.len() - 1);
        file.prefetch_ranges([(1, bytes.len() - 1); 65]);
        assert_eq!(&file.parts[0][..], bytes);
        file.release(1, bytes.len() - 1);
        file.release_around(bytes.len() - 1, 1);
        assert_eq!(&file.parts[0][..], bytes);
        drop(file);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn split_model_opens_from_any_part() {
        let d = folder("ok", &[("m-00001-of-00002.gguf", part(0, 2, 2, "a", 1.5)), ("m-00002-of-00002.gguf", part(1, 2, 2, "b", 2.5))]);
        for first in ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"] {
            let f = GgufFile::open(&d.join(first)).unwrap();
            for (name, want) in [("a", 1.5f32), ("b", 2.5)] {
                let (_, bytes) = f.tensor_data(name).unwrap();
                assert!(bytes.chunks_exact(4).all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) == want), "{name}");
            }
            assert!(f.tensor_offset("b").unwrap() > f.tensor_offset("a").unwrap());
            f.release_all();
            assert_eq!(f.tensor_data("b").unwrap().1.len(), 32);
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn split_model_problems_are_clear_errors() {
        let (a, b) = ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf");
        let good = || part(1, 2, 2, "b", 2.5);
        let truncated = good()[..good().len() - 4].to_vec();
        for (tag, files, want) in [
            ("missing", vec![(a, part(0, 2, 2, "a", 1.0))], "is missing"),
            ("swapped", vec![(a, part(0, 2, 2, "a", 1.0)), (b, part(0, 2, 2, "b", 1.0))], "expected part 1"),
            ("count", vec![(a, part(0, 2, 5, "a", 1.0)), (b, good())], "same model"),
            ("twice", vec![(a, part(0, 2, 2, "b", 1.0)), (b, good())], "appears twice"),
            ("short", vec![(a, part(0, 2, 2, "a", 1.0)), (b, truncated)], "partial download"),
            ("name", vec![("model.gguf", part(0, 2, 2, "a", 1.0))], "its name must end in"),
        ] {
            let d = folder(tag, &files);
            let e = format!("{:#}", GgufFile::open(&d.join(files[0].0)).err().unwrap());
            assert!(e.contains(want), "{tag}: {e}");
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn damaged_headers_never_panic() {
        let good = tiny_gguf();
        let check = |b: &[u8]| {
            if let Ok(h) = Header::read(&mut &b[..]) {
                let _ = h.expected_file_size();
            }
        };
        for cut in 0..good.len() {
            check(&good[..cut]);
        }
        for i in 0..good.len() {
            for v in [0x00, 0x7f, 0x80, 0xff] {
                let mut b = good.clone();
                b[i] = v;
                check(&b);
            }
        }
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = tiny_gguf();
        bytes[0] = b'X';
        assert!(Header::read(&mut bytes.as_slice()).is_err());
    }
}
