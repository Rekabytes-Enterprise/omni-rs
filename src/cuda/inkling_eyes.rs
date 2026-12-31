//! Inkling 2's vision part on the card: turns a picture's patches into one row of hidden values per token, which the
//! model reads in place of token embeddings.
//!
//! The weights stay in the file, and each layer's are copied to the card just before their use. The kernels are the ones
//! of Qwen4's vision part.

use rayon::prelude::*;

use super::*;
use crate::image::{Patches, INKLING_PATCH, MERGE};

/// Pixel values of a patch.
const VALUES: usize = 3 * INKLING_PATCH * INKLING_PATCH;
/// Patches that a layer's matrices take at once.
const ROWS: usize = 1024;
/// Attention scores kept at once.
const SCORES: usize = 9 << 20;
/// `eye_act`: GELU by erf, or none and added to the output.
const GELU: i32 = 2;
const ADD: i32 = 3;

/// The vision part's file (`mmproj-*.gguf`) and its sizes.
pub(super) struct Eyes {
    file: GgufFile,
    layers: usize,
    hidden: usize,
    heads: usize,
    /// Hidden values of the text model.
    pub(super) out: usize,
    /// Rows and columns of the table of learned places.
    side: usize,
}

/// A matrix in VRAM, with a bias for each row.
struct Matrix {
    w: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    rows: usize,
    /// A multiple of 64; the file's columns are followed by zeros.
    cols: usize,
}

/// `rows` x `cols` weights at `w` times `n` rows of 16-bit inputs at `x`. The results of an input are `stride` apart.
struct Times {
    w: u64,
    rows: usize,
    cols: usize,
    x: u64,
    scale: u64,
    n: usize,
    y: u64,
    stride: usize,
}

impl Eyes {
    pub(super) fn open(path: &std::path::Path) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let h = &file.header;
        ensure!(crate::image::projector(h) == Some(crate::inkling::PROJECTOR), "{} isn't a vision file for Inkling 2", path.display());
        let num = |k: &str| h.get(&format!("clip.vision.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize).with_context(|| format!("{}: no clip.vision.{k}", path.display()));
        let table = h.tensor("v.position_embd.weight").with_context(|| format!("{}: no table of places", path.display()))?.rows() as usize;
        ensure!(num("patch_size")? == INKLING_PATCH && num("spatial_merge_size")? == MERGE, "only patches of {INKLING_PATCH} pixels, joined 2 x 2, are supported");
        let e = Self { layers: num("block_count")?, hidden: num("embedding_length")?, heads: num("attention.head_count")?, out: num("projection_dim")?, side: table.isqrt(), file };
        ensure!(e.side * e.side == table, "a table of {table} places isn't square");
        ensure!(e.heads > 0 && e.hidden.is_multiple_of(4 * e.heads) && e.hidden.is_multiple_of(64), "{} hidden values don't fit {} heads", e.hidden, e.heads);
        Ok(e)
    }

    /// The tensor's values.
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let (t, d) = self.file.tensor_data(name)?;
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let mut v = vec![0.0; rows * cols];
        v.par_chunks_exact_mut(cols).enumerate().try_for_each(|(r, out)| row_to_f32(t.ty, d, cols, r, out)).with_context(|| format!("reading {name}"))?;
        Ok(v)
    }

    fn sized(&self, name: &str, size: usize) -> Result<Vec<f32>> {
        let v = self.values(name)?;
        ensure!(v.len() == size, "{name} has {} values, not {size}", v.len());
        Ok(v)
    }

    /// A matrix of `rows` x `cols` and its bias, with each row multiplied by its value in `scales`.
    fn matrix(&self, card: &Card, name: &str, (rows, cols): (usize, usize), scales: Option<&str>) -> Result<Matrix> {
        let mut w = self.sized(&format!("{name}.weight"), rows * cols)?;
        let bias = format!("{name}.bias");
        let mut bias = if self.file.header.tensor(&bias).is_some() { self.sized(&bias, rows)? } else { vec![0.0; rows] };
        if let Some(s) = scales {
            let s = self.sized(s, rows)?;
            w.par_chunks_exact_mut(cols).zip(&s).for_each(|(row, s)| row.iter_mut().for_each(|v| *v *= s));
            bias.iter_mut().zip(&s).for_each(|(b, s)| *b *= s);
        }
        let wide = cols.next_multiple_of(64);
        Ok(Matrix { w: card.send(&padded(w, cols, wide))?, bias: card.send(&bias)?, rows, cols: wide })
    }

    /// Queries, keys and values in one matrix, as `eye_heads` reads them. It turns value i of a head together with value
    /// i + half, where Inkling turns neighbours. So the rows of queries and keys change places, both the same way.
    fn heads_matrix(&self, card: &Card, layer: usize) -> Result<Matrix> {
        let (hidden, dim) = (self.hidden, self.hidden / self.heads);
        let (mut w, mut bias) = (Vec::with_capacity(3 * hidden * hidden), Vec::with_capacity(3 * hidden));
        for part in ["q", "k", "v"] {
            let (m, b) = (self.sized(&format!("v.blk.{layer}.attn_{part}.weight"), hidden * hidden)?, self.sized(&format!("v.blk.{layer}.attn_{part}.bias"), hidden)?);
            for i in 0..hidden {
                let j = i % dim;
                let from = if part == "v" { i } else { i - j + j % (dim / 2) * 2 + j / (dim / 2) };
                w.extend(&m[from * hidden..(from + 1) * hidden]);
                bias.push(b[from]);
            }
        }
        Ok(Matrix { w: card.send(&w)?, bias: card.send(&bias)?, rows: 3 * hidden, cols: hidden })
    }

    /// The learned place of each patch: between the four nearest entries of the table.
    fn places(&self, p: &Patches, table: &[f32]) -> Vec<f32> {
        let near = |i: usize, of: usize| {
            let at = (i as f32 + 0.5) * self.side as f32 / of as f32 - 0.5;
            let low = at.floor();
            let entry = |v: f32| v.clamp(0.0, (self.side - 1) as f32) as usize;
            (entry(low), entry(low + 1.0), at - low)
        };
        let mut out = vec![0.0; p.count() * self.hidden];
        out.par_chunks_exact_mut(self.hidden).enumerate().for_each(|(i, out)| {
            let (row, col) = p.place(i);
            let ((y0, y1, fy), (x0, x1, fx)) = (near(row, p.rows), near(col, p.cols));
            for (y, x, share) in [(y0, x0, (1.0 - fy) * (1.0 - fx)), (y0, x1, (1.0 - fy) * fx), (y1, x0, fy * (1.0 - fx)), (y1, x1, fy * fx)] {
                out.iter_mut().zip(&table[(y * self.side + x) * self.hidden..]).for_each(|(o, t)| *o += t * share);
            }
        });
        out
    }

    /// Cosine and sine of each row's turns: half of a head's turn by column, half by row. The class token is at 0, 0 and
    /// the first patch at 1, 1.
    fn turns(&self, p: &Patches) -> Vec<f32> {
        let quarter = self.hidden / self.heads / 4;
        let speed: Vec<f32> = (0..quarter).map(|i| 1.0 / 10000f32.powf(i as f32 / quarter as f32)).collect();
        let places = (0..p.count()).map(|i| p.place(i)).map(|(row, col)| [col + 1, row + 1]);
        std::iter::once([0, 0]).chain(places).flatten().flat_map(|at| speed.iter().flat_map(move |s| [(at as f32 * s).cos(), (at as f32 * s).sin()])).collect()
    }

    /// What the model reads for a picture: `out` values for each token.
    pub(super) fn see(&self, card: &Card, p: &Patches) -> Result<Rows> {
        let (count, hidden) = (p.count(), self.hidden);
        ensure!(count > 0 && p.rows.is_multiple_of(MERGE) && p.cols.is_multiple_of(MERGE) && p.data.len() == count * VALUES, "{} values for {} x {} patches", p.data.len(), p.rows, p.cols);
        // The class token comes first.
        let n = count + 1;
        let row = |i: usize| (i * hidden * 4) as u64;
        super::super::trim_pool(&card.ctx)?;
        let turns = card.send(&self.turns(p))?;

        let mut start = self.sized("v.class_embd", hidden)?;
        start.iter_mut().zip(self.sized("v.class_position_embd.weight", hidden)?).for_each(|(a, b)| *a += b);
        start.extend(self.places(p, &self.sized("v.position_embd.weight", self.side * self.side * hidden)?));
        let x = card.send(&start)?;
        let first = self.matrix(card, "v.patch_embd", (hidden, VALUES), None)?;
        for (i, part) in p.data.chunks(ROWS * VALUES).enumerate() {
            let m = part.len() / VALUES;
            let part = card.send(&padded(part.to_vec(), VALUES, first.cols))?;
            let y = first.times(card, card.at(&part), m)?;
            first.act(card, &y, card.at(&x) + row(1 + i * ROWS), m, hidden, ADD)?;
        }
        let x = self.norm(card, "v.pre_ln", &x, n)?;

        for i in 0..self.layers {
            let name = |s: &str| format!("v.blk.{i}.{s}");
            let h = self.norm(card, &name("ln1"), &x, n)?;
            let y = self.look(card, i, h, &turns, n)?;
            let w = self.matrix(card, &name("attn_out"), (hidden, hidden), Some(&name("ls1.weight")))?;
            for from in (0..n).step_by(ROWS) {
                let m = ROWS.min(n - from);
                let y = w.times(card, card.at(&y) + row(from), m)?;
                w.act(card, &y, card.at(&x) + row(from), m, hidden, ADD)?;
            }
            drop(y);
            let h = self.norm(card, &name("ln2"), &x, n)?;
            let wide = self.file.header.tensor(&name("ffn_up.weight")).with_context(|| format!("no {}", name("ffn_up.weight")))?.rows() as usize;
            let up = self.matrix(card, &name("ffn_up"), (wide, hidden), None)?;
            let down = self.matrix(card, &name("ffn_down"), (hidden, wide), Some(&name("ls2.weight")))?;
            for from in (0..n).step_by(ROWS) {
                let m = ROWS.min(n - from);
                let y = up.times(card, card.at(&h) + row(from), m)?;
                let mid = card.room(m * down.cols)?;
                up.act(card, &y, card.at(&mid), m, down.cols, GELU)?;
                let y = down.times(card, card.at(&mid), m)?;
                down.act(card, &y, card.at(&x) + row(from), m, hidden, ADD)?;
            }
        }

        let joined = hidden * MERGE * MERGE;
        let wide = self.file.header.tensor("mm.1.weight").context("no mm.1.weight")?.rows() as usize;
        let (up, down) = (self.matrix(card, "mm.1", (wide, joined), None)?, self.matrix(card, "mm.2", (self.out, wide), None)?);
        let mut out = Rows { dim: self.out, data: Vec::with_capacity(p.tokens() * self.out) };
        for from in (0..p.tokens()).step_by(ROWS) {
            let m = ROWS.min(p.tokens() - from);
            let y = up.times(card, card.at(&x) + row(1 + from * MERGE * MERGE), m)?;
            let mid = card.room(m * down.cols)?;
            up.act(card, &y, card.at(&mid), m, down.cols, GELU)?;
            out.data.extend(card.fetch(&down.times(card, card.at(&mid), m)?)?);
        }
        ensure!(out.data.iter().all(|v| v.is_finite()), "the vision part gave values that aren't numbers");
        self.file.release_all();
        drop((x, up, down, turns, first));
        super::super::trim_pool(&card.ctx)?;
        Ok(out)
    }

    /// Attention of every row to every row, before the output matrix.
    fn look(&self, card: &Card, layer: usize, h: CudaSlice<f32>, turns: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (hidden, heads) = (self.hidden, self.heads);
        let dim = hidden / heads;
        // The products take multiples of 64 columns.
        let (wide, span) = (dim.next_multiple_of(64), n.next_multiple_of(64));
        let (q, key, v) = (card.zeros::<f32>(heads * n * wide, "a picture")?, card.zeros::<f32>(heads * n * wide, "a picture")?, card.zeros::<f32>(hidden * span, "a picture")?);
        let w = self.heads_matrix(card, layer)?;
        for from in (0..n).step_by(ROWS) {
            let m = ROWS.min(n - from);
            let y = w.times(card, card.at(&h) + (from * hidden * 4) as u64, m)?;
            let sizes = [from, n, span, heads, dim, wide].map(|v| I(v as i32));
            let mut args = [&y, &w.bias, turns, &q, &key, &v].map(|b| At(card.at(b))).to_vec();
            args.extend(sizes);
            // SAFETY: y holds m rows of 3 * hidden values and `turns` n rows of dim; q and key hold heads * n rows of `wide`
            // values, v `hidden` rows of `span`.
            unsafe { card.run("eye_heads", (m, 1, 1), &args) }?;
        }
        drop((h, w));
        let q = card.halves(card.at(&q), heads * n, wide)?;
        let out = card.room(n * hidden)?;
        // Whole tiles of rows at a time, for as many heads as there is room for.
        let some = (SCORES / (TILE * n)).clamp(1, heads);
        let step = (SCORES / (some * n) / TILE * TILE).max(TILE);
        for (from, first) in (0..n).step_by(step).flat_map(|f| (0..heads).step_by(some).map(move |h| (f, h))) {
            let (m, some) = (step.min(n - from), some.min(heads - first));
            let scores = card.room(some * m * n)?;
            let one = |h: usize| Times {
                w: card.at(&key) + ((first + h) * n * wide * 4) as u64,
                rows: n,
                cols: wide,
                x: card.at(&q.x) + (((first + h) * n + from) * wide * 2) as u64,
                scale: card.at(&q.scale) + (((first + h) * n + from) * 4) as u64,
                n: m,
                y: card.at(&scores) + (h * m * n * 4) as u64,
                stride: n,
            };
            // SAFETY: each head has n keys, m of its n queries and m x n scores.
            unsafe { products(card, &(0..some).map(one).collect::<Vec<_>>()) }?;
            // SAFETY: eye_soft writes every value before the products read them.
            let share = unsafe { card.stream.alloc::<u16>(some * m * span) }.map_err(cuda_err("reserving VRAM for a picture's shares"))?;
            let scale = card.room(some * m)?;
            // SAFETY: scores holds some * m rows of n values, share the same of `span`, scale one for each.
            unsafe { card.run("eye_soft", (some * m, 1, 1), &[At(card.at(&scores)), At(card.at(&share)), At(card.at(&scale)), I(n as i32), I(span as i32), I(dim as i32)]) }?;
            let one = |h: usize| Times {
                w: card.at(&v) + ((first + h) * dim * span * 4) as u64,
                rows: dim,
                cols: span,
                x: card.at(&share) + (h * m * span * 2) as u64,
                scale: card.at(&scale) + (h * m * 4) as u64,
                n: m,
                y: card.at(&out) + ((from * hidden + (first + h) * dim) * 4) as u64,
                stride: hidden,
            };
            // SAFETY: each head has dim rows of `span` values, and writes its own dim columns of m rows of `out`.
            unsafe { products(card, &(0..some).map(one).collect::<Vec<_>>()) }?;
        }
        Ok(out)
    }

    fn norm(&self, card: &Card, name: &str, x: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (w, b) = (card.send(&self.sized(&format!("{name}.weight"), self.hidden)?)?, card.send(&self.sized(&format!("{name}.bias"), self.hidden)?)?);
        let y = card.room(n * self.hidden)?;
        // SAFETY: x and y hold n rows of `hidden` values, w and b one.
        unsafe { card.run("eye_norm", (n, 1, 1), &[At(card.at(x)), At(card.at(&w)), At(card.at(&b)), At(card.at(&y)), I(self.hidden as i32)]) }?;
        Ok(y)
    }
}

impl Matrix {
    /// The matrix times `n` rows of `cols` values at `x`, without the bias.
    fn times(&self, card: &Card, x: u64, n: usize) -> Result<CudaSlice<f32>> {
        let half = card.halves(x, n, self.cols)?;
        let y = card.room(n * self.rows)?;
        // SAFETY: the sizes are those of the buffers.
        unsafe { products(card, &[Times { w: card.at(&self.w), rows: self.rows, cols: self.cols, x: card.at(&half.x), scale: card.at(&half.scale), n, y: card.at(&y), stride: self.rows }]) }?;
        Ok(y)
    }

    /// Adds the bias to `n` rows of results, and gives what `act` makes of them to rows of `cols` values at `y`.
    fn act(&self, card: &Card, x: &CudaSlice<f32>, y: u64, n: usize, cols: usize, act: i32) -> Result<()> {
        ensure!(x.len() == n * self.rows && self.rows <= cols, "{} values for {n} rows of {}", x.len(), self.rows);
        // SAFETY: x holds n rows of `rows` values, and every caller has room for n rows of `cols` at y.
        unsafe { card.run("eye_act", (n, 1, 1), &[At(card.at(x)), At(card.at(&self.bias)), At(y), I(self.rows as i32), I(cols as i32), I(act)]) }
    }
}

/// Rows of `cols` values, each followed by zeros up to `wide`.
fn padded(v: Vec<f32>, cols: usize, wide: usize) -> Vec<f32> {
    if cols == wide {
        return v;
    }
    let mut out = vec![0.0; v.len() / cols * wide];
    out.chunks_exact_mut(wide).zip(v.chunks_exact(cols)).for_each(|(o, r)| o[..cols].copy_from_slice(r));
    out
}

/// Cuts products into tiles and runs them.
///
/// # Safety
/// The addresses must be valid for each product's sizes.
unsafe fn products(card: &Card, all: &[Times]) -> Result<()> {
    let mut tiles = vec![];
    for p in all {
        for (from, row) in (0..p.n).step_by(TILE).flat_map(|f| (0..p.rows).step_by(TILE).map(move |r| (f, r))) {
            tiles.push(Tile16 {
                w: p.w + (row * p.cols * 4) as u64,
                x: p.x + (from * p.cols * 2) as u64,
                scale: p.scale + (from * 4) as u64,
                y: p.y + ((from * p.stride + row) * 4) as u64,
                rows: TILE.min(p.rows - row) as i32,
                n: TILE.min(p.n - from) as i32,
                cols: p.cols as i32,
                stride: p.stride as i32,
                to: p.cols as i32,
                ..Default::default()
            });
        }
    }
    let table = card.send(&tiles)?;
    card.run("gemm16_f32", (tiles.len(), 1, 1), &[At(card.at(&table))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Picture;

    /// Against the official code: OMNI_INKLING_EYES is the vision file, and OMNI_EYES a folder with pictures in `pics` and,
    /// for each, the official patches and results in `inkling`.
    #[test]
    #[ignore]
    fn sees_what_the_official_code_sees() {
        let dir = std::path::PathBuf::from(std::env::var("OMNI_EYES").unwrap());
        let eyes = Eyes::open(std::env::var("OMNI_INKLING_EYES").unwrap().as_ref()).unwrap();
        let tiny = GgufFile::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny_inkling2.gguf")).unwrap();
        let cfg = ModelConfig::from_header(&tiny.header).unwrap();
        let card = Card::new(source(&cfg, cfg.inkling.as_ref().unwrap()), false).unwrap();
        let read = |name: String| -> Option<Vec<f32>> { Some(std::fs::read(dir.join("inkling").join(name)).ok()?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()) };
        let mut seen = 0;
        for f in std::fs::read_dir(dir.join("pics")).unwrap() {
            let f = f.unwrap();
            let name = f.file_name().into_string().unwrap().replace('.', "_");
            let Some(want) = read(format!("{name}.patches")) else { continue };
            let p = Picture::open_on_squares(&std::fs::read(f.path()).unwrap()).unwrap().squares(usize::MAX).unwrap();
            assert_eq!(want.len(), p.data.len(), "{name}");
            let off = want.iter().zip(&p.data).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            let since = Instant::now();
            let got = eyes.see(&card, &p).unwrap();
            let took = since.elapsed();
            let want = read(format!("{name}.out")).unwrap();
            assert_eq!(want.len(), got.data.len(), "{name}");
            let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
            let mut errors: Vec<f32> = want.chunks_exact(got.dim).zip(got.data.chunks_exact(got.dim)).map(|(a, b)| (a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / a.len() as f32).sqrt() / size).collect();
            errors.sort_by(f32::total_cmp);
            println!("{name}: {} tokens in {took:.1?}; patches differ by at most {off:.5}, tokens by {:.5} (middle) and {:.5} (worst)", errors.len(), errors[errors.len() / 2], errors[errors.len() - 1]);
            assert!(off < 0.02 && errors[errors.len() / 2] < 0.01, "{name}");
            seen += 1;
        }
        assert!(seen > 0, "no pictures in {}", dir.display());
    }
}
