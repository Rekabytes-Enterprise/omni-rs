//! Qwen4's vision part on the GPU: turns a picture's patches into one row of
//! hidden values per token, which the model reads in place of token embeddings.
//!
//! VRAM is nearly full when a picture arrives, so the weights stay in the file and
//! each layer's are copied to the card just before their use. All products run on
//! the tensor cores (`gemm16`), attention included.

use super::*;
use crate::image::PATCH_VALUES;

/// Compiled together with the other kernels. One block per row in all of them.
pub(in crate::cuda) const KERNELS: &str = r#"
// eye_norm: LayerNorm.
extern "C" __global__ void eye_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                    float* __restrict__ y, int cols) {
    __shared__ float red[8];
    const float* r = x + (size_t)blockIdx.x * cols;
    float* o = y + (size_t)blockIdx.x * cols;
    float s = 0.0f, v = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 256) s += r[i];
    const float mean = block_sum256(s, red) / cols;
    for (int i = threadIdx.x; i < cols; i += 256) v += (r[i] - mean) * (r[i] - mean);
    const float inv = 1.0f / sqrtf(block_sum256(v, red) / cols + 1e-6f);
    for (int i = threadIdx.x; i < cols; i += 256) o[i] = (r[i] - mean) * inv * w[i] + b[i];
}
// eye_act: y = act(x + b), with zeros after `rows` values up to `cols`. act: 1 = GELU by
// tanh, 2 = GELU by erf, 3 = none, added to y.
extern "C" __global__ void eye_act(const float* __restrict__ x, const float* __restrict__ b, float* __restrict__ y,
                                   int rows, int cols, int act) {
    const float* r = x + (size_t)blockIdx.x * rows;
    float* o = y + (size_t)blockIdx.x * cols;
    for (int i = threadIdx.x; i < cols; i += 256) {
        if (i >= rows) { o[i] = 0.0f; continue; }
        const float v = r[i] + b[i];
        if (act == 1) o[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
        else if (act == 2) o[i] = 0.5f * v * (1.0f + erff(v * 0.7071067812f));
        else o[i] += v;
    }
}
// Keys and values are divided by this, so that large ones fit in 16 bits.
#define DOWN 16.0f
// eye_heads: splits rows of queries, keys and values into heads, and turns the first
// two by the patch's place. q and k are [head][patch][wide], v is [head][value][span].
extern "C" __global__ void eye_heads(const float* __restrict__ qkv, const float* __restrict__ bias, const float* __restrict__ turn,
                                     float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
                                     int at, int n, int span, int heads, int dim, int wide) {
    const int all = heads * dim, half = dim / 2, row = at + blockIdx.x;
    const float* r = qkv + (size_t)blockIdx.x * 3 * all;
    const float* cs = turn + (size_t)row * dim;
    for (int i = threadIdx.x; i < all; i += 256) {
        const int h = i / dim, j = i % dim, p = j % half, a = h * dim + p, b = a + half;
        const float c = cs[2 * p], s = cs[2 * p + 1];
        const size_t to = ((size_t)h * n + row) * wide + j;
        #define TURNED(o) (j < half ? (r[(o) + a] + bias[(o) + a]) * c - (r[(o) + b] + bias[(o) + b]) * s \
                                    : (r[(o) + b] + bias[(o) + b]) * c + (r[(o) + a] + bias[(o) + a]) * s)
        q[to] = TURNED(0);
        k[to] = TURNED(all) * (1.0f / DOWN);
        #undef TURNED
        v[((size_t)h * dim + j) * span + row] = (r[2 * all + i] + bias[2 * all + i]) * (1.0f / DOWN);
    }
}
// eye_soft: softmax of each row of scores, as 16-bit values up to 1 and what to multiply
// their products by.
extern "C" __global__ void eye_soft(const float* __restrict__ s, unsigned short* __restrict__ out, float* __restrict__ scale,
                                    int n, int span, int dim) {
    __shared__ float red[8];
    const float* r = s + (size_t)blockIdx.x * n;
    unsigned short* o = out + (size_t)blockIdx.x * span;
    const float k = DOWN / sqrtf((float)dim);
    float m = -3.4e38f;
    for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, r[i]);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < span; i += 256) {
        const float e = i < n ? expf((r[i] - m) * k) : 0.0f;
        sum += e;
        o[i] = float_to_half(e);
    }
    sum = block_sum256(sum, red);
    if (threadIdx.x == 0) scale[blockIdx.x] = DOWN / sum;
}
"#;

/// Patches that a layer's matrices take at once.
const ROWS: usize = 1024;
/// Attention scores kept at once.
const SCORES: usize = 9 << 20;

/// The vision part's file (`mmproj-*.gguf`) and its sizes.
pub struct Eyes {
    file: GgufFile,
    layers: usize,
    hidden: usize,
    heads: usize,
    /// Hidden values of the text model.
    out: usize,
    /// Rows and columns of the table of learned places.
    side: usize,
}

/// A matrix in VRAM, for `gemm16`.
struct Matrix {
    w: CudaSlice<u8>,
    ty: WType,
    rows: usize,
    /// A multiple of 32; the file's columns are followed by zeros.
    cols: usize,
}

/// A product for `gemm16`: `rows` x `cols` weights at `w` times `n` rows at `x`.
struct Product {
    w: u64,
    ty: WType,
    rows: usize,
    cols: usize,
    x: u64,
    scale: u64,
    n: usize,
    y: u64,
    stride: usize,
}

impl Eyes {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let h = &file.header;
        let text = |k: &str| h.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        ensure!(text("general.architecture") == "clip" && text("clip.projector_type") == "qwen3vl_merger", "{} isn't a vision file for Qwen4", path.display());
        let num = |k: &str| h.get(&format!("clip.vision.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize).with_context(|| format!("{}: no clip.vision.{k}", path.display()));
        let table = h.tensor("v.position_embd.weight").with_context(|| format!("{}: no table of places", path.display()))?.rows() as usize;
        let (layers, hidden, heads, out) = (num("block_count")?, num("embedding_length")?, num("attention.head_count")?, num("projection_dim")?);
        ensure!(num("patch_size")? == crate::image::PATCH && num("spatial_merge_size")? == MERGE, "only patches of 16 pixels, joined 2 x 2, are supported");
        let e = Self { layers, hidden, heads, out, side: table.isqrt(), file };
        ensure!(e.side * e.side == table, "a table of {table} places isn't square");
        ensure!(e.heads > 0 && e.hidden.is_multiple_of(4 * e.heads) && e.hidden.is_multiple_of(32), "{} hidden values don't fit {} heads", e.hidden, e.heads);
        Ok(e)
    }

    /// Hidden values per token, the same as the text model's.
    pub fn width(&self) -> usize {
        self.out
    }

    /// The tensor's values.
    pub(super) fn values(&self, name: &str) -> Result<Vec<f32>> {
        let (t, d) = self.file.tensor_data(name)?;
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let mut v = vec![0.0; rows * cols];
        v.chunks_exact_mut(cols).enumerate().try_for_each(|(r, out)| row_to_f32(t.ty, d, cols, r, out))?;
        Ok(v)
    }

    /// The learned place of each patch: between the four nearest entries of the table.
    fn places(&self, p: &Patches, table: &[f32]) -> Vec<f32> {
        let near = |i: usize, of: usize| {
            let at = i as f32 * (self.side - 1) as f32 / (of - 1).max(1) as f32;
            let low = at.floor();
            (low as usize, (low as usize + 1).min(self.side - 1), at - low)
        };
        let mut out = Vec::with_capacity(p.count() * self.hidden);
        for i in 0..p.count() {
            let (row, col) = p.place(i);
            let ((y0, y1, fy), (x0, x1, fx)) = (near(row, p.rows), near(col, p.cols));
            let entry = |y: usize, x: usize| &table[(y * self.side + x) * self.hidden..][..self.hidden];
            let four = [(entry(y0, x0), (1.0 - fy) * (1.0 - fx)), (entry(y0, x1), (1.0 - fy) * fx), (entry(y1, x0), fy * (1.0 - fx)), (entry(y1, x1), fy * fx)];
            out.extend((0..self.hidden).map(|k| four.iter().map(|(e, w)| e[k] * w).sum::<f32>()));
        }
        out
    }

    /// Cosine and sine of each patch's turns: half of a head's turn by row, half by column.
    fn turns(&self, p: &Patches) -> Vec<f32> {
        let quarter = self.hidden / self.heads / 4;
        let speed: Vec<f32> = (0..quarter).map(|i| 1.0 / 10000f32.powf(i as f32 / quarter as f32)).collect();
        (0..p.count())
            .flat_map(|i| {
                let (row, col) = p.place(i);
                [row, col]
            })
            .flat_map(|at| speed.iter().flat_map(move |s| [(at as f32 * s).cos(), (at as f32 * s).sin()]))
            .collect()
    }
}

/// The vision kernels.
struct EyeKernels {
    norm: CudaFunction,
    act: CudaFunction,
    heads: CudaFunction,
    soft: CudaFunction,
}

impl Qwen4Gpu {
    /// What the model reads for a picture: `eyes.width()` values for each token.
    pub fn see(&self, eyes: &Eyes, p: &Patches) -> Result<Rows> {
        let (n, hidden) = (p.count(), eyes.hidden);
        ensure!(n > 0 && p.rows.is_multiple_of(MERGE) && p.cols.is_multiple_of(MERGE) && p.data.len() == n * PATCH_VALUES, "{} values for {} x {} patches", p.data.len(), p.rows, p.cols);
        self.gpu.trim_pool()?;
        let f = |n: &str| self.gpu.module.load_function(n).map_err(cuda_err(format!("finding kernel {n}")));
        let k = EyeKernels { norm: f("eye_norm")?, act: f("eye_act")?, heads: f("eye_heads")?, soft: f("eye_soft")? };
        let turns = self.send(&eyes.turns(p))?;

        // A picture is one moment of a film that shows the same thing twice.
        let mut first = eyes.values("v.patch_embd.weight")?;
        first.iter_mut().zip(eyes.values("v.patch_embd.weight.1")?).for_each(|(a, b)| *a += b);
        ensure!(first.len() == hidden * PATCH_VALUES, "{} values in the patch matrix", first.len());
        let first = Matrix { w: self.bytes_of(&first)?, ty: WType::F32, rows: hidden, cols: PATCH_VALUES };
        let mut x = self.send(&eyes.places(p, &eyes.values("v.position_embd.weight")?))?;
        let bias = self.send(&eyes.values("v.patch_embd.bias")?)?;
        for from in (0..n).step_by(ROWS) {
            let m = ROWS.min(n - from);
            let y = self.times(&first, &self.send(&p.data[from * PATCH_VALUES..(from + m) * PATCH_VALUES])?.slice(..), m)?;
            self.act(&k, &y, &bias, &mut x.slice_mut(from * hidden..(from + m) * hidden), m, hidden, 3)?;
        }

        for i in 0..eyes.layers {
            let name = |s: &str| format!("v.blk.{i}.{s}");
            let h = self.layer_norm(&k, eyes, &name("ln1"), &x, n)?;
            let y = self.look(&k, eyes, i, h, &turns, n)?;
            let (w, bias) = self.matrix(eyes, &name("attn_out"))?;
            for from in (0..n).step_by(ROWS) {
                let m = ROWS.min(n - from);
                let y = self.times(&w, &y.slice(from * hidden..(from + m) * hidden), m)?;
                self.act(&k, &y, &bias, &mut x.slice_mut(from * hidden..(from + m) * hidden), m, hidden, 3)?;
            }
            drop(y);
            let h = self.layer_norm(&k, eyes, &name("ln2"), &x, n)?;
            let ((up, up_bias), (down, down_bias)) = (self.matrix(eyes, &name("ffn_up"))?, self.matrix(eyes, &name("ffn_down"))?);
            for from in (0..n).step_by(ROWS) {
                let m = ROWS.min(n - from);
                let y = self.times(&up, &h.slice(from * hidden..(from + m) * hidden), m)?;
                let mut g = self.gpu.scratch(m * down.cols, "a vision layer")?;
                self.act(&k, &y, &up_bias, &mut g.slice_mut(..), m, down.cols, 1)?;
                let y = self.times(&down, &g.slice(..), m)?;
                self.act(&k, &y, &down_bias, &mut x.slice_mut(from * hidden..(from + m) * hidden), m, hidden, 3)?;
            }
        }

        let h = self.layer_norm(&k, eyes, "v.post_ln", &x, n)?;
        let ((up, up_bias), (down, down_bias)) = (self.matrix(eyes, "mm.0")?, self.matrix(eyes, "mm.2")?);
        ensure!(up.cols == hidden * MERGE * MERGE && down.cols == up.rows && down.rows == eyes.out, "the vision file's last matrices don't fit");
        let mut out = Rows { dim: eyes.out, data: Vec::with_capacity(p.tokens() * eyes.out) };
        for from in (0..p.tokens()).step_by(ROWS) {
            let m = ROWS.min(p.tokens() - from);
            let y = self.times(&up, &h.slice(from * up.cols..(from + m) * up.cols), m)?;
            let mut g = self.gpu.scratch(m * down.cols, "the vision part's end")?;
            self.act(&k, &y, &up_bias, &mut g.slice_mut(..), m, down.cols, 2)?;
            let y = self.times(&down, &g.slice(..), m)?;
            let mut sum = self.gpu.stream.alloc_zeros::<f32>(m * eyes.out).map_err(cuda_err("allocating a picture's tokens"))?;
            self.act(&k, &y, &down_bias, &mut sum.slice_mut(..), m, eyes.out, 3)?;
            out.data.extend(self.fetch(&sum)?);
        }
        ensure!(out.data.iter().all(|v| v.is_finite()), "the vision part gave values that aren't numbers");
        eyes.file.release_all();
        self.gpu.trim_pool()?;
        Ok(out)
    }

    /// Attention of every patch to every patch, before the output matrix.
    fn look(&self, k: &EyeKernels, eyes: &Eyes, layer: usize, h: CudaSlice<f32>, turns: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (s, hidden, heads) = (&self.gpu.stream, eyes.hidden, eyes.heads);
        let dim = hidden / heads;
        // The kernels take multiples of 32 columns.
        let (wide, span) = (dim.next_multiple_of(32), n.next_multiple_of(32));
        let zeros = |n: usize| s.alloc_zeros::<f32>(n).map_err(cuda_err("allocating a picture's heads"));
        let (mut q, mut key, mut v) = (zeros(heads * n * wide)?, zeros(heads * n * wide)?, zeros(hidden * span)?);
        let (w, bias) = self.matrix(eyes, &format!("v.blk.{layer}.attn_qkv"))?;
        ensure!(w.rows == 3 * hidden && w.cols == hidden, "layer {layer}'s attention matrix is {} x {}", w.rows, w.cols);
        let (n_i, span_i, heads_i, dim_i, wide_i) = (n as i32, span as i32, heads as i32, dim as i32, wide as i32);
        for from in (0..n).step_by(ROWS) {
            let m = ROWS.min(n - from);
            let y = self.times(&w, &h.slice(from * hidden..(from + m) * hidden), m)?;
            let at = from as i32;
            let mut l = s.launch_builder(&k.heads);
            l.arg(&y).arg(&bias).arg(turns).arg(&mut q).arg(&mut key).arg(&mut v).arg(&at).arg(&n_i).arg(&span_i).arg(&heads_i).arg(&dim_i).arg(&wide_i);
            // SAFETY: y holds m rows of 3 * hidden values and `turns` n rows of dim; q and
            // key hold heads * n rows of `wide` values, v `hidden` rows of `span`.
            unsafe { l.launch(grid(m, 1, 1)) }.map_err(cuda_err("launching eye_heads"))?;
        }
        drop((h, w, bias));
        let q = {
            let all = q;
            self.halves(&all.slice(..), heads * n, wide)?
        };
        let mut out = self.gpu.scratch(n * hidden, "a picture's attention")?;
        // Whole tiles of patches at a time, for as many heads as there is room for.
        let some = (SCORES / (TILE * n)).clamp(1, heads);
        let step = (SCORES / (some * n) / TILE * TILE).max(TILE);
        for (from, first) in (0..n).step_by(step).flat_map(|f| (0..heads).step_by(some).map(move |h| (f, h))) {
            let (m, some) = (step.min(n - from), some.min(heads - first));
            let mut scores = self.gpu.scratch(some * m * n, "a picture's scores")?;
            // SAFETY: eye_soft writes every value before gemm16 reads them.
            let mut share = Halves { x: unsafe { s.alloc::<u16>(some * m * span) }.map_err(cuda_err("allocating a picture's shares"))?, scale: self.gpu.scratch(some * m, "a picture's shares")? };
            {
                let ((k, _g0), (x, _g1), (scale, _g2), (y, _g3)) = (key.device_ptr(s), q.x.device_ptr(s), q.scale.device_ptr(s), scores.device_ptr_mut(s));
                let one = |h: usize| Product {
                    w: k + ((first + h) * n * wide * 4) as u64,
                    ty: WType::F32,
                    rows: n,
                    cols: wide,
                    x: x + (((first + h) * n + from) * wide * 2) as u64,
                    scale: scale + (((first + h) * n + from) * 4) as u64,
                    n: m,
                    y: y + (h * m * n * 4) as u64,
                    stride: n,
                };
                // SAFETY: each head has n keys, m of its n queries and m x n scores.
                unsafe { self.products(&(0..some).map(one).collect::<Vec<_>>()) }?;
            }
            let mut l = s.launch_builder(&k.soft);
            l.arg(&scores).arg(&mut share.x).arg(&mut share.scale).arg(&n_i).arg(&span_i).arg(&dim_i);
            // SAFETY: scores holds some * m rows of n values, share.x the same of `span`.
            unsafe { l.launch(grid(some * m, 1, 1)) }.map_err(cuda_err("launching eye_soft"))?;
            let ((v, _g0), (x, _g1), (scale, _g2), (y, _g3)) = (v.device_ptr(s), share.x.device_ptr(s), share.scale.device_ptr(s), out.device_ptr_mut(s));
            let one = |h: usize| Product {
                w: v + ((first + h) * dim * span * 4) as u64,
                ty: WType::F32,
                rows: dim,
                cols: span,
                x: x + (h * m * span * 2) as u64,
                scale: scale + (h * m * 4) as u64,
                n: m,
                y: y + ((from * hidden + (first + h) * dim) * 4) as u64,
                stride: hidden,
            };
            // SAFETY: each head has dim rows of `span` values, and writes its own dim
            // columns of m rows of `out`.
            unsafe { self.products(&(0..some).map(one).collect::<Vec<_>>()) }?;
        }
        Ok(out)
    }

    /// Copies a matrix and its bias to VRAM.
    fn matrix(&self, eyes: &Eyes, name: &str) -> Result<(Matrix, CudaSlice<f32>)> {
        let weight = format!("{name}.weight");
        let (t, d) = eyes.file.tensor_data(&weight)?;
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let wide = cols.next_multiple_of(32);
        let m = if t.ty == GgmlType::Q8_0 && wide == cols {
            Matrix { w: self.gpu.stream.clone_htod(d).map_err(cuda_err(format!("copying {weight}")))?, ty: WType::Q8, rows, cols }
        } else {
            use rayon::prelude::*;
            let mut v = vec![0.0f32; rows * wide];
            v.par_chunks_exact_mut(wide).enumerate().try_for_each(|(r, out)| row_to_f32(t.ty, d, cols, r, &mut out[..cols]))?;
            Matrix { w: self.bytes_of(&v)?, ty: WType::F32, rows, cols: wide }
        };
        let bias = eyes.values(&format!("{name}.bias"))?;
        ensure!(bias.len() == rows, "{name}: {} biases for {rows} rows", bias.len());
        Ok((m, self.send(&bias)?))
    }

    fn bytes_of(&self, v: &[f32]) -> Result<CudaSlice<u8>> {
        // SAFETY: any f32 is four valid bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
        self.gpu.stream.clone_htod(bytes).map_err(cuda_err("copying weights to the GPU"))
    }

    /// W x for `n` rows of x.
    fn times(&self, m: &Matrix, x: &CudaView<f32>, n: usize) -> Result<CudaSlice<f32>> {
        ensure!(x.len() == n * m.cols, "{} values for {n} rows of {}", x.len(), m.cols);
        let s = &self.gpu.stream;
        let half = self.halves(x, n, m.cols)?;
        let mut y = self.gpu.scratch(n * m.rows, "a vision layer")?;
        {
            let ((w, _g0), (x, _g1), (scale, _g2), (y, _g3)) = (m.w.device_ptr(s), half.x.device_ptr(s), half.scale.device_ptr(s), y.device_ptr_mut(s));
            // SAFETY: the sizes are those of the buffers.
            unsafe { self.products(&[Product { w, ty: m.ty, rows: m.rows, cols: m.cols, x, scale, n, y, stride: m.rows }]) }?;
        }
        Ok(y)
    }

    /// Cuts products into tiles and runs them.
    ///
    /// # Safety
    /// As for `gemm`, for each product's sizes.
    unsafe fn products(&self, all: &[Product]) -> Result<()> {
        let mut tiles = Vec::new();
        for p in all {
            let (ty, row_bytes) = layout(p.ty, p.cols)?;
            for (from, row) in (0..p.n).step_by(TILE).flat_map(|f| (0..p.rows).step_by(TILE).map(move |r| (f, r))) {
                tiles.push(Tile16 {
                    w: p.w + (row * row_bytes) as u64,
                    x: p.x + (from * p.cols * 2) as u64,
                    scale: p.scale + (from * 4) as u64,
                    y: p.y + ((from * p.stride + row) * 4) as u64,
                    rows: TILE.min(p.rows - row) as i32,
                    n: TILE.min(p.n - from) as i32,
                    cols: p.cols as i32,
                    stride: p.stride as i32,
                    to: p.cols as i32,
                    ty,
                    ..Default::default()
                });
            }
        }
        self.gemm16(&tiles)
    }

    fn layer_norm(&self, k: &EyeKernels, eyes: &Eyes, name: &str, x: &CudaSlice<f32>, n: usize) -> Result<CudaSlice<f32>> {
        let (w, b) = (eyes.values(&format!("{name}.weight"))?, eyes.values(&format!("{name}.bias"))?);
        ensure!(w.len() == eyes.hidden && b.len() == eyes.hidden, "{name} has {} values", w.len());
        let (w, b) = (self.send(&w)?, self.send(&b)?);
        let mut y = self.gpu.scratch(n * eyes.hidden, name)?;
        let cols = eyes.hidden as i32;
        let mut l = self.gpu.stream.launch_builder(&k.norm);
        l.arg(x).arg(&w).arg(&b).arg(&mut y).arg(&cols);
        // SAFETY: x and y hold n rows of `hidden` values, w and b one.
        unsafe { l.launch(grid(n, 1, 1)) }.map_err(cuda_err("launching eye_norm"))?;
        Ok(y)
    }

    /// `eye_act` for `n` rows of `x`.
    #[allow(clippy::too_many_arguments)]
    fn act(&self, k: &EyeKernels, x: &CudaSlice<f32>, bias: &CudaSlice<f32>, y: &mut CudaViewMut<f32>, n: usize, cols: usize, act: i32) -> Result<()> {
        let rows = bias.len();
        ensure!(x.len() == n * rows && y.len() == n * cols && rows <= cols, "{} values for {n} rows of {rows}", x.len());
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        let mut l = self.gpu.stream.launch_builder(&k.act);
        l.arg(x).arg(bias).arg(y).arg(&rows_i).arg(&cols_i).arg(&act);
        // SAFETY: checked above.
        unsafe { l.launch(grid(n, 1, 1)) }.map_err(cuda_err("launching eye_act"))?;
        Ok(())
    }
}
