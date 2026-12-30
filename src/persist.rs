//! A small binary format for saving conversation state to disk: lengths and
//! integers as little-endian u64, number arrays as their raw little-endian
//! bytes. Reads are bounded by the bytes left in the file, so a damaged file
//! fails with an error instead of a huge allocation.

use std::io::{Read, Write};

use anyhow::{bail, ensure, Context, Result};

#[cfg(not(target_endian = "little"))]
compile_error!("saved chats use raw little-endian arrays; this target is big-endian");

/// Plain number types whose bytes can be written and read as they are.
///
/// # Safety
/// Implementors must have no padding and accept any bit pattern.
pub unsafe trait Pod: Copy + Default + 'static {}
// SAFETY: integers and floats have no padding and any bit pattern is valid.
unsafe impl Pod for u8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for f32 {}
// SAFETY: half::f16 is a transparent wrapper around u16.
unsafe impl Pod for half::f16 {}

pub struct W<'a> {
    w: &'a mut dyn Write,
}

impl<'a> W<'a> {
    pub fn new(w: &'a mut dyn Write) -> Self {
        Self { w }
    }

    pub fn u64(&mut self, v: u64) -> Result<()> {
        self.w.write_all(&v.to_le_bytes()).context("writing a saved chat")
    }

    pub fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(v as u64)
    }

    pub fn f64(&mut self, v: f64) -> Result<()> {
        self.u64(v.to_bits())
    }

    pub fn bool(&mut self, v: bool) -> Result<()> {
        self.u64(v as u64)
    }

    pub fn slice<T: Pod>(&mut self, xs: &[T]) -> Result<()> {
        self.usize(xs.len())?;
        // SAFETY: T is Pod (no padding), so its memory is plain bytes.
        let bytes = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) };
        self.w.write_all(bytes).context("writing a saved chat")
    }

    pub fn str(&mut self, s: &str) -> Result<()> {
        self.slice(s.as_bytes())
    }
}

pub struct R<'a> {
    r: &'a mut dyn Read,
    /// Bytes left in the file.
    left: u64,
}

impl<'a> R<'a> {
    pub fn new(r: &'a mut dyn Read, len: u64) -> Self {
        Self { r, left: len }
    }

    fn take(&mut self, n: u64) -> Result<()> {
        ensure!(n <= self.left, "the saved chat is cut short (needs {n} more bytes, {} left)", self.left);
        self.left -= n;
        Ok(())
    }

    pub fn u64(&mut self) -> Result<u64> {
        self.take(8)?;
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b).context("reading a saved chat")?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).context("a length in the saved chat doesn't fit in memory")
    }

    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub fn bool(&mut self) -> Result<bool> {
        match self.u64()? {
            0 => Ok(false),
            1 => Ok(true),
            v => bail!("the saved chat has {v} where a yes/no belongs"),
        }
    }

    pub fn vec<T: Pod>(&mut self) -> Result<Vec<T>> {
        let n = self.usize()?;
        let bytes = (n as u64).checked_mul(std::mem::size_of::<T>() as u64).context("an array length in the saved chat overflows")?;
        self.take(bytes)?;
        let mut v = vec![T::default(); n];
        // SAFETY: T is Pod (any bit pattern is valid), and the buffer holds
        // exactly n * size_of::<T>() bytes.
        let buf = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), bytes as usize) };
        self.r.read_exact(buf).context("reading a saved chat")?;
        Ok(v)
    }

    pub fn string(&mut self) -> Result<String> {
        String::from_utf8(self.vec::<u8>()?).context("a text in the saved chat isn't UTF-8")
    }

    /// The whole file was read.
    pub fn is_done(&self) -> bool {
        self.left == 0
    }

    /// Checks that the whole file was used.
    pub fn finish(&self) -> Result<()> {
        ensure!(self.left == 0, "the saved chat has {} unexpected bytes at the end", self.left);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_bounds() {
        let mut buf = Vec::new();
        let mut w = W::new(&mut buf);
        w.u64(7).unwrap();
        w.f64(0.25).unwrap();
        w.bool(true).unwrap();
        w.slice(&[1.5f32, -2.0]).unwrap();
        w.slice(&[half::f16::from_f32(3.0)]).unwrap();
        w.str("héllo").unwrap();
        let len = buf.len() as u64;
        let mut cur = std::io::Cursor::new(buf.clone());
        let mut r = R::new(&mut cur, len);
        assert_eq!(r.u64().unwrap(), 7);
        assert_eq!(r.f64().unwrap(), 0.25);
        assert!(r.bool().unwrap());
        assert_eq!(r.vec::<f32>().unwrap(), vec![1.5, -2.0]);
        assert_eq!(r.vec::<half::f16>().unwrap()[0].to_f32(), 3.0);
        assert_eq!(r.string().unwrap(), "héllo");
        r.finish().unwrap();

        // A length past the end of the file is an error, not an allocation.
        let mut bad = Vec::new();
        W::new(&mut bad).u64(u64::MAX / 8).unwrap();
        let n = bad.len() as u64;
        let mut cur = std::io::Cursor::new(bad);
        assert!(R::new(&mut cur, n).vec::<f32>().is_err());
    }
}
