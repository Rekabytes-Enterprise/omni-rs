//! Pictures, opened and cut into patches the way each model's own processor does it: `patches` for Qwen4 (see the test
//! `same_patches_as_qwen`), `squares` for Inkling 2.

use std::io::Cursor;

use anyhow::{bail, ensure, Context, Result};
use crate::gguf::{Header, Value};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};

/// Pixels along each side of a patch.
pub const PATCH: usize = 16;
/// Patches along each side of the square that becomes one token.
pub const MERGE: usize = 2;
/// Values in a patch: 3 colours of 16 x 16 pixels.
pub const PATCH_VALUES: usize = 3 * PATCH * PATCH;
/// The same for Inkling 2.
pub const INKLING_PATCH: usize = 20;
/// What kind of model a vision file (`mmproj-*.gguf`) is for.
pub fn projector(h: &Header) -> Option<&str> {
    let text = |k: &str| h.get(k).and_then(Value::as_str);
    text("clip.projector_type").or(text("clip.vision.projector_type")).filter(|_| text("general.architecture") == Some("clip"))
}

/// Smaller pictures are enlarged to this many pixels, 64 tokens.
const LEAST_PIXELS: usize = 65_536;
/// No picture is opened that needs more memory than this.
const MOST_BYTES: u64 = 512 << 20;

/// A picture in RGB, 8 bits per colour.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// A picture cut into patches. The 4 patches of a token follow each other.
#[derive(Debug, Clone, PartialEq)]
pub struct Patches {
    /// Rows and columns of patches.
    pub rows: usize,
    pub cols: usize,
    /// The pixels of each patch, from -1 to 1: colour, then row, then column.
    pub data: Vec<f32>,
}

impl Patches {
    pub fn count(&self) -> usize {
        self.rows * self.cols
    }

    /// Tokens the model reads for this picture.
    pub fn tokens(&self) -> usize {
        self.count() / (MERGE * MERGE)
    }

    /// Row and column of patch `i`.
    pub fn place(&self, i: usize) -> (usize, usize) {
        let (token, part) = (i / (MERGE * MERGE), i % (MERGE * MERGE));
        let across = self.cols / MERGE;
        (token / across * MERGE + part / MERGE, token % across * MERGE + part % MERGE)
    }
}

/// Where a picture is in a text: its first token, and its rows and columns of tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    pub at: usize,
    pub rows: usize,
    pub cols: usize,
}

/// The three positions (time, row, column) of token `i` in a text with these pictures,
/// in order. A picture's tokens share a time, and the text after it goes on from its
/// largest position. Text has the same position three times.
pub fn position(spots: &[Spot], i: usize) -> [usize; 3] {
    let mut skipped = 0;
    for s in spots.iter().take_while(|s| s.at <= i) {
        let (from, k) = (s.at - skipped, i - s.at);
        if k < s.rows * s.cols {
            return [from, from + k / s.cols, from + k % s.cols];
        }
        skipped += s.rows * s.cols - s.rows.max(s.cols);
    }
    [i - skipped; 3]
}

/// The bytes in a `data:...;base64,` URL.
pub fn from_data_url(url: &str) -> Result<Vec<u8>> {
    let data = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")).context("a picture must be sent as a data:image/png;base64,... or data:image/jpeg;base64,... URL")?.1;
    let mut out = Vec::with_capacity(data.len() / 4 * 3);
    let (mut bits, mut n) = (0u32, 0);
    for c in data.trim_end_matches('=').bytes().filter(|c| !c.is_ascii_whitespace()) {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("the picture's data isn't base64"),
        };
        bits = bits << 6 | u32::from(v);
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    Ok(out)
}

impl Picture {
    /// Opens a PNG or JPEG file. See-through parts are put on white.
    pub fn open(bytes: &[u8]) -> Result<Self> {
        // Pillow's alpha_composite, in its fixed-point steps.
        Self::open_on(bytes, |_, _, c, a| {
            let t = c * a * 128 + 255 * (255 - a) * 128 + 0x4000;
            (t + (t >> 8)) >> 8 >> 7
        })
    }

    /// `open` with see-through parts on grey squares, as Inkling 2 has them.
    pub fn open_on_squares(bytes: &[u8]) -> Result<Self> {
        Self::open_on(bytes, |x, y, c, a| {
            let behind = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
            (c * a + behind * (255 - a) + 127) / 255
        })
    }

    /// `over` gives the colour for a pixel's column, row, colour and opacity.
    fn open_on(bytes: &[u8], over: impl Fn(u32, u32, u32, u32) -> u32) -> Result<Self> {
        let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format().context("reading the picture")?;
        ensure!(matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)), "the picture isn't a PNG or JPEG file");
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(MOST_BYTES);
        reader.limits(limits);
        let mut decoder = reader.into_decoder().context("opening the picture")?;
        let turn = decoder.orientation().context("reading the picture's orientation")?;
        let mut img = DynamicImage::from_decoder(decoder).context("opening the picture")?;
        img.apply_orientation(turn);
        let (width, height) = (img.width() as usize, img.height() as usize);
        let rgb = if img.color().has_alpha() {
            img.to_rgba8().enumerate_pixels().flat_map(|(x, y, p)| [0, 1, 2].map(|i| over(x, y, u32::from(p[i]), u32::from(p[3])).min(255) as u8)).collect()
        } else {
            img.to_rgb8().into_raw()
        };
        Ok(Self { width, height, rgb })
    }

    /// Resizes the picture to whole tokens, at most `most` of them, and cuts it up.
    pub fn patches(&self, most: usize) -> Result<Patches> {
        let (h, w) = target(self.height, self.width, most)?;
        let rgb = self.resize(h, w);
        let mut p = Patches { rows: h / PATCH, cols: w / PATCH, data: Vec::with_capacity(3 * h * w) };
        for i in 0..p.count() {
            let (row, col) = p.place(i);
            for c in 0..3 {
                for y in row * PATCH..(row + 1) * PATCH {
                    p.data.extend((col * PATCH..(col + 1) * PATCH).map(|x| f32::from(rgb[3 * (y * w + x) + c]) / 127.5 - 1.0));
                }
            }
        }
        Ok(p)
    }

    /// Cuts the picture up for Inkling 2, whose tokens are squares of 40 x 40 pixels. It keeps its size, unless it
    /// would take more than `most` tokens. The last squares are filled up.
    pub fn squares(&self, most: usize) -> Result<Patches> {
        ensure!(self.width > 0 && self.height > 0 && most > 0, "the picture is empty");
        let side = INKLING_PATCH * MERGE;
        let (mut h, mut w, mut scale) = (self.height, self.width, 1.0);
        while h.div_ceil(side) * w.div_ceil(side) > most {
            // About the right size at first, then a little smaller until it fits.
            scale *= ((most * side * side) as f64 / (h * w) as f64).sqrt().min(0.995);
            (h, w) = (((self.height as f64 * scale) as usize).max(1), ((self.width as f64 * scale) as usize).max(1));
        }
        let rgb = self.resize(h, w);
        let mut p = Patches { rows: h.div_ceil(side) * MERGE, cols: w.div_ceil(side) * MERGE, data: vec![] };
        p.data.reserve(p.count() * 3 * INKLING_PATCH * INKLING_PATCH);
        // The official processor fills with -1 before it scales 0..255 to -1..1.
        let value = |x: usize, y: usize, c: usize| if x < w && y < h { f32::from(rgb[3 * (y * w + x) + c]) } else { -1.0 } / 127.5 - 1.0;
        for i in 0..p.count() {
            let (row, col) = p.place(i);
            for (c, y) in (0..3).flat_map(|c| (0..INKLING_PATCH).map(move |y| (c, y))) {
                p.data.extend((0..INKLING_PATCH).map(|x| value(col * INKLING_PATCH + x, row * INKLING_PATCH + y, c)));
            }
        }
        Ok(p)
    }

    /// Bicubic, averaging over more pixels when the picture gets smaller. Columns
    /// first, rounded to 8 bits, then rows.
    fn resize(&self, h: usize, w: usize) -> Vec<u8> {
        let mut rgb = self.rgb.clone();
        if w != self.width {
            let taps = taps(self.width, w);
            rgb = (0..self.height).flat_map(|y| taps.iter().map(move |t| (y, t))).flat_map(|(y, (from, k))| {
                let row = &rgb[3 * y * self.width..];
                [0, 1, 2].map(|c| sum(k, |i| row[3 * (from + i) + c]))
            }).collect();
        }
        if h != self.height {
            let taps = taps(self.height, h);
            rgb = taps.iter().flat_map(|t| (0..3 * w).map(move |x| (t, x))).map(|((from, k), x)| sum(k, |i| rgb[3 * w * (from + i) + x])).collect();
        }
        rgb
    }
}

fn sum(weights: &[f64], pixel: impl Fn(usize) -> u8) -> u8 {
    let s: f64 = weights.iter().enumerate().map(|(i, k)| k * f64::from(pixel(i))).sum();
    (s + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// For each of `to` pixels: the first of the `from` pixels it is made of, and their weights.
fn taps(from: usize, to: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    let cubic = |x: f64| {
        let (x, a) = (x.abs(), -0.5);
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    (0..to)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            let first = (centre - 2.0 * wide + 0.5).max(0.0) as usize;
            let end = ((centre + 2.0 * wide + 0.5) as usize).min(from);
            let k: Vec<f64> = (first..end).map(|x| cubic((x as f64 + 0.5 - centre) / wide)).collect();
            let all: f64 = k.iter().sum();
            (first, k.into_iter().map(|v| v / all).collect())
        })
        .collect()
}

/// Height and width to resize to: steps of one token, close to the picture's shape.
fn target(h: usize, w: usize, most_tokens: usize) -> Result<(usize, usize)> {
    ensure!(h > 0 && w > 0 && h.max(w) <= 200 * h.min(w), "a picture of {w} x {h} pixels is too narrow to read");
    let step = PATCH * MERGE;
    let most = (most_tokens * step * step).max(LEAST_PIXELS);
    let (hf, wf, s) = (h as f64, w as f64, step as f64);
    let whole = |v: f64| v as usize * step;
    let (a, b) = (whole((hf / s).round_ties_even()), whole((wf / s).round_ties_even()));
    Ok(if a * b > most {
        let beta = (hf * wf / most as f64).sqrt();
        (whole((hf / beta / s).floor()).max(step), whole((wf / beta / s).floor()).max(step))
    } else if a * b < LEAST_PIXELS {
        let beta = (LEAST_PIXELS as f64 / (hf * wf)).sqrt();
        (whole((hf * beta / s).ceil()), whole((wf * beta / s).ceil()))
    } else {
        (a, b)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers are from Qwen's own `get_rope_index`.
    #[test]
    fn positions_go_on_after_a_picture() {
        let spots = [Spot { at: 2, rows: 2, cols: 3 }, Spot { at: 9, rows: 3, cols: 1 }];
        let want = [[0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 6, 6, 9, 10], [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 8, 9, 10], [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 6, 6, 9, 10]];
        for i in 0..14 {
            assert_eq!(position(&spots, i), [want[0][i], want[1][i], want[2][i]], "token {i}");
        }
        assert_eq!(position(&[], 7), [7; 3]);
    }

    #[test]
    fn data_urls() {
        for (text, want) in [("", ""), ("Zg==", "f"), ("Zm8=", "fo"), ("Zm9v", "foo"), ("Zm9vYmFy\n", "foobar")] {
            assert_eq!(from_data_url(&format!("data:image/png;base64,{text}")).unwrap(), want.as_bytes());
        }
        assert!(from_data_url("https://example.com/a.png").is_err());
        assert!(from_data_url("data:image/png;base64,a*b").is_err());
    }

    #[test]
    fn sizes_are_whole_tokens() {
        assert_eq!(target(600, 800, 4096).unwrap(), (608, 800));
        assert_eq!(target(70, 90, 4096).unwrap(), (256, 320), "a small picture grows");
        assert_eq!(target(1080, 1920, 4096).unwrap(), (1088, 1920));
        let (h, w) = target(4000, 6000, 1024).unwrap();
        assert!(h * w <= 1024 * 1024 && h % 32 == 0 && w % 32 == 0, "{h} x {w}");
        assert!(target(1, 500, 4096).is_err());
    }

    #[test]
    fn patches_of_a_token_stay_together() {
        let p = Patches { rows: 4, cols: 6, data: Vec::new() };
        let places: Vec<_> = (0..8).map(|i| p.place(i)).collect();
        assert_eq!(places, [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(p.place(12), (2, 0));
        assert_eq!(p.tokens(), 6);
    }

    #[test]
    fn resizing_keeps_a_flat_colour() {
        let p = Picture { width: 90, height: 70, rgb: [10u8, 200, 255].repeat(90 * 70) };
        assert_eq!(p.resize(256, 320), [10u8, 200, 255].repeat(256 * 320));
        let x = p.patches(4096).unwrap();
        assert_eq!((x.rows, x.cols, x.data.len()), (16, 20, 320 * PATCH_VALUES));
        assert_eq!((x.data[0], x.data[2 * PATCH * PATCH]), (10.0 / 127.5 - 1.0, 1.0));
    }

    #[test]
    fn squares_keep_the_size_and_are_filled_up() {
        let p = Picture { width: 90, height: 30, rgb: (0..90 * 30).flat_map(|i| [(i % 90) as u8, (i / 90) as u8, 255]).collect() };
        let x = p.squares(2048).unwrap();
        assert_eq!((x.rows, x.cols, x.tokens(), x.data.len()), (2, 6, 3, 12 * 1200));
        // Patch 5 is the second one of the second token: columns 60 to 79, rows 0 to 19.
        assert_eq!((x.data[5 * 1200 + 1], x.data[5 * 1200 + 400 + 20]), (61.0 / 127.5 - 1.0, 1.0 / 127.5 - 1.0));
        // Row 30 and column 90 are outside.
        assert_eq!((x.data[2 * 1200 + 9 * 20], x.data[2 * 1200 + 10 * 20]), (-1.0, -1.0 / 127.5 - 1.0));
        assert_eq!(x.data[8 * 1200 + 10], -1.0 / 127.5 - 1.0);
        for (width, height) in [(4000, 3000), (9000, 7), (41, 4000)] {
            let x = Picture { width, height, rgb: vec![9; 3 * width * height] }.squares(64).unwrap();
            assert!(x.tokens() <= 64 && x.tokens() > 40, "{width} x {height}: {} tokens", x.tokens());
        }
    }

    #[test]
    fn other_files_are_refused() {
        let e = Picture::open(b"GIF89a not a picture").unwrap_err().to_string();
        assert!(e.contains("PNG or JPEG"), "{e}");
    }

    /// Against Qwen's processor: OMNI_EYES is a folder with pictures in `pics` and
    /// its patches for each in `ref`.
    #[test]
    #[ignore]
    fn same_patches_as_qwen() {
        let dir = std::path::PathBuf::from(std::env::var("OMNI_EYES").unwrap());
        for f in std::fs::read_dir(dir.join("pics")).unwrap() {
            let f = f.unwrap();
            let name = f.file_name().into_string().unwrap().replace('.', "_");
            let Ok(want) = std::fs::read(dir.join(format!("ref/{name}.patches"))) else { continue };
            let got = Picture::open(&std::fs::read(f.path()).unwrap()).unwrap().patches(16384).unwrap();
            let off: Vec<f32> = want.chunks_exact(4).zip(&got.data).map(|(a, b)| (f32::from_le_bytes(a.try_into().unwrap()) - b).abs() * 127.5).collect();
            assert_eq!(want.len(), got.data.len() * 4, "{name}");
            let most = off.iter().fold(0.0f32, |a, &b| a.max(b));
            println!("{name}: {} x {} patches, off by at most {most:.2} of 255, {} values in {} differ", got.rows, got.cols, off.iter().filter(|&&d| d > 0.5).count(), off.len());
            assert!(most < 2.5, "{name}: off by {most}");
        }
    }
}
