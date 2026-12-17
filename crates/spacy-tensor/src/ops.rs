//! Object-safe linear algebra and vector operations backend (`Ops`) and pure safe Rust
//! CPU implementation (`CpuOps`) isolating `faer` behind crate-owned types.

use std::cmp::Ordering;
use std::sync::Arc;

use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::{hash64, hash128};

use crate::array::{Array2d, DeviceId, Floats1d, Floats2d, Floats3d, Ints1d, Ints2d, Padded};

// DD:DQ-116 — Define object-safe Send+Sync Ops trait with explicit injection and no global mutable singleton.
// DD:DQ-117 — Isolate faer behind CpuOps::new() and provide fixed-order CpuOps::deterministic().
// DD:DQ-126 — Extend Ops incrementally with pure safe Rust default CPU neural network kernels.
// DD:DQ-147 — Extend Ops incrementally with state-transition step kernels (sum_state_features, backprop_sum_state_features, arg_max_if_true).
// DD:DQ-162 — Enforce host-device residency validation and explicit host-device transfer contracts across Ops.
// DD:DQ-164 — Expose feature-independent CUDA detection and creation helpers without panicking.
// DD:DQ-167 — Expose feature-independent Apple Accelerate detection and creation helpers.
// DD:DQ-169 — Provide explicit global-singleton-free prefer_gpu, require_gpu, require_cpu, and Ops::is_accelerated.
// DD:DQ-170 — Enforce deterministic accelerator selection priority and forbid silent CPU fallback in require_gpu.
// DD:DQ-3 — Hide faer types and APIs completely behind crate-owned signatures.

/// Default Mish numerical stability threshold matching Thinc's `Ops.mish` (`20.0`).
pub const MISH_DEFAULT_THRESHOLD: f32 = 20.0;

/// Default clipping bound used by Thinc's `Ops.sigmoid` and `Ops.softmax_sequences` (`20.0`).
pub const SIGMOID_CLIP_BOUND: f32 = 20.0;

/// Default LayerNorm variance epsilon matching Thinc's `LayerNorm` (`1e-8`).
pub const LAYERNORM_DEFAULT_EPS: f32 = 1e-8;

/// Return type for [`Ops::topk_rows`]: per-row `(column_indices, scores)` vectors.
pub type TopKRows = (Vec<Vec<usize>>, Vec<Vec<f32>>);

/// Return type for [`Ops::backprop_layernorm`]: `(d_x, d_g, d_b)`.
pub type LayerNormGrads = (Floats2d, Floats1d, Floats1d);

/// Identifies the concrete execution backend behind an [`Ops`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Standard CPU backend (`CpuOps`).
    Cpu,
    /// Optional NVIDIA CUDA GPU backend (`cuda` feature).
    Cuda,
    /// Optional Apple Accelerate backend (`apple-accelerate` feature).
    AppleAccelerate,
}

/// Object-safe, thread-safe tensor and linear algebra backend contract.
///
/// Designed for explicit `&dyn Ops` or `Arc<dyn Ops>` injection without global mutable
/// backend singletons. Neural network kernels carry default CPU-compatible implementations.
pub trait Ops: Send + Sync {
    /// Return the backend kind identifier.
    fn backend_kind(&self) -> BackendKind;

    /// Return the compute device associated with this backend.
    fn device(&self) -> DeviceId;

    /// Return `true` when this backend uses a hardware accelerator rather than plain CPU.
    fn is_accelerated(&self) -> bool {
        self.backend_kind() != BackendKind::Cpu
    }

    /// Transfer (or clone) a 2D `f32` matrix onto this backend's device.
    fn to_device_f32(&self, x: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("to_device_f32", x.device())?;
        Ok(x.clone())
    }

    /// Transfer (or clone) a 2D `f32` matrix back to host CPU memory.
    fn to_host_f32(&self, x: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("to_host_f32", x.device())?;
        Ok(x.clone())
    }

    /// Transfer (or clone) a 1D `f32` vector onto this backend's device.
    fn to_device_f32_1d(&self, x: &Floats1d) -> Result<Floats1d> {
        ensure_host_device("to_device_f32_1d", x.device())?;
        Ok(x.clone())
    }

    /// Transfer (or clone) a 1D `f32` vector back to host CPU memory.
    fn to_host_f32_1d(&self, x: &Floats1d) -> Result<Floats1d> {
        ensure_host_device("to_host_f32_1d", x.device())?;
        Ok(x.clone())
    }

    /// Perform General Matrix Multiplication `op(x) @ op(y)` returning a newly allocated [`Floats2d`].
    fn gemm(&self, x: &Floats2d, y: &Floats2d, trans1: bool, trans2: bool) -> Result<Floats2d> {
        ensure_same_device("gemm", x.device(), y.device())?;
        let (m, k1) = if trans1 {
            (x.ncols(), x.nrows())
        } else {
            (x.nrows(), x.ncols())
        };
        let (k2, n) = if trans2 {
            (y.ncols(), y.nrows())
        } else {
            (y.nrows(), y.ncols())
        };
        if k1 != k2 {
            return Err(SpacyError::Tensor(format!(
                "gemm inner dimension mismatch: op(x) is ({m}, {k1}) and op(y) is ({k2}, {n})"
            )));
        }
        let mut out = Floats2d::zeros(m, n)?;
        self.gemm_into(x, y, &mut out, trans1, trans2)?;
        Ok(out)
    }

    /// Perform General Matrix Multiplication `out = op(x) @ op(y)` (`beta = 0.0` overwrite).
    fn gemm_into(
        &self,
        x: &Floats2d,
        y: &Floats2d,
        out: &mut Floats2d,
        trans1: bool,
        trans2: bool,
    ) -> Result<()>;

    /// Compute `y[i] += alpha * x[i]` in place (`SAXPY`).
    fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != y.len() {
            return Err(SpacyError::Tensor(format!(
                "axpy length mismatch: x has {} elements, y has {}",
                x.len(),
                y.len()
            )));
        }
        for (dst, &src) in y.iter_mut().zip(x.iter()) {
            *dst += alpha * src;
        }
        Ok(())
    }

    /// Scale vector `x` in place by `alpha` (`SSCAL`).
    fn scal(&self, alpha: f32, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v *= alpha;
        }
    }

    /// Compute the inner product `sum_i x[i] * y[i]` (`SDOT`).
    fn dot(&self, x: &[f32], y: &[f32]) -> Result<f32> {
        if x.len() != y.len() {
            return Err(SpacyError::Tensor(format!(
                "dot length mismatch: x has {} elements, y has {}",
                x.len(),
                y.len()
            )));
        }
        let mut acc = 0.0_f64;
        for (&a, &b) in x.iter().zip(y.iter()) {
            acc += f64::from(a) * f64::from(b);
        }
        Ok(acc as f32)
    }

    /// Compute the L2 norm of each row of `x`.
    fn row_norms_l2(&self, x: &Floats2d) -> Result<Floats1d> {
        ensure_host_device("row_norms_l2", x.device())?;
        let nrows = x.nrows();
        let mut norms = Vec::with_capacity(nrows);
        for r in 0..nrows {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mut sum_sq = 0.0_f64;
            for &v in row {
                let vf = f64::from(v);
                sum_sq += vf * vf;
            }
            norms.push(if sum_sq == 0.0 {
                0.0_f32
            } else {
                sum_sq.sqrt() as f32
            });
        }
        Ok(Floats1d::from_vec(norms))
    }

    /// L2-normalize each row of `x`, preserving zero-norm rows as zero vectors without `NaN`.
    fn normalize_rows_l2(&self, x: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("normalize_rows_l2", x.device())?;
        let norms = self.row_norms_l2(x)?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        let mut data = Vec::with_capacity(x.size());
        for (r, &norm) in norms.as_slice()?.iter().enumerate().take(nrows) {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            if norm == 0.0 {
                data.extend(std::iter::repeat_n(0.0_f32, ncols));
            } else {
                for &v in row {
                    data.push(v / norm);
                }
            }
        }
        Floats2d::from_vec(nrows, ncols, data)
    }

    /// Compute cosine similarity between `a` and `b`, returning `0.0` when either vector has zero L2 norm.
    fn cosine_similarity(&self, a: &[f32], b: &[f32]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(SpacyError::Tensor(format!(
                "cosine_similarity length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        let mut dot = 0.0_f64;
        let mut norm_a_sq = 0.0_f64;
        let mut norm_b_sq = 0.0_f64;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let fa = f64::from(va);
            let fb = f64::from(vb);
            dot += fa * fb;
            norm_a_sq += fa * fa;
            norm_b_sq += fb * fb;
        }
        if norm_a_sq == 0.0 || norm_b_sq == 0.0 {
            return Ok(0.0);
        }
        Ok(dot / (norm_a_sq.sqrt() * norm_b_sq.sqrt()))
    }

    /// Return the column index of the maximum element in each row (`SpacyError::Tensor` if `ncols == 0`).
    fn argmax_rows(&self, x: &Floats2d) -> Result<Vec<usize>> {
        ensure_host_device("argmax_rows", x.device())?;
        if x.ncols() == 0 && x.nrows() > 0 {
            return Err(SpacyError::Tensor(String::from(
                "argmax_rows requires at least 1 column",
            )));
        }
        let mut out = Vec::with_capacity(x.nrows());
        for r in 0..x.nrows() {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mut best_idx = 0usize;
            let mut best_val = row[0];
            for (c, &val) in row.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_idx = c;
                }
            }
            out.push(best_idx);
        }
        Ok(out)
    }

    /// Return the top-`k` `(indices, scores)` per row of `x` (descending when `sort == true`).
    fn topk_rows(&self, x: &Floats2d, k: usize, sort: bool) -> Result<TopKRows> {
        ensure_host_device("topk_rows", x.device())?;
        if k == 0 {
            return Err(SpacyError::Tensor(String::from(
                "topk_rows requires k >= 1",
            )));
        }
        if k > x.ncols() {
            return Err(SpacyError::Tensor(format!(
                "topk_rows requested k={k}, but matrix only has {} columns",
                x.ncols()
            )));
        }

        let mut all_indices = Vec::with_capacity(x.nrows());
        let mut all_scores = Vec::with_capacity(x.nrows());
        for r in 0..x.nrows() {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            pairs.sort_by(|(idx_a, val_a), (idx_b, val_b)| {
                val_b.total_cmp(val_a).then_with(|| idx_a.cmp(idx_b))
            });
            pairs.truncate(k);
            if !sort {
                pairs.sort_by_key(|(idx, _)| *idx);
            }
            let (idxs, vals): (Vec<usize>, Vec<f32>) = pairs.into_iter().unzip();
            all_indices.push(idxs);
            all_scores.push(vals);
        }
        Ok((all_indices, all_scores))
    }

    /// Elementwise addition `a[i] + b[i]`.
    fn add_f32(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(SpacyError::Tensor(format!(
                "add_f32 length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        Ok(a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
    }

    /// Elementwise subtraction `a[i] - b[i]`.
    fn sub_f32(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(SpacyError::Tensor(format!(
                "sub_f32 length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        Ok(a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect())
    }

    /// Elementwise multiplication `a[i] * b[i]`.
    fn mul_f32(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(SpacyError::Tensor(format!(
                "mul_f32 length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        Ok(a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect())
    }

    /// Elementwise scalar multiplication `a[i] * scalar`.
    fn scale_f32(&self, a: &[f32], scalar: f32) -> Vec<f32> {
        a.iter().map(|&x| x * scalar).collect()
    }

    // -------------------------------------------------------------------------
    // ml-2 neural network kernels with pure safe Rust CPU defaults (DQ-126)
    // -------------------------------------------------------------------------

    /// ReLU activation `max(0, x)` matching Thinc's `Ops.relu`.
    fn relu(&self, x: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("relu", x.device())?;
        let data: Vec<f32> = x
            .as_slice()?
            .iter()
            .map(|&v| if v <= 0.0 { 0.0 } else { v })
            .collect();
        Floats2d::from_vec(x.nrows(), x.ncols(), data)
    }

    /// ReLU backward pass masking `d_y` to `0.0` wherever `y <= 0.0`.
    fn backprop_relu(&self, d_y: &Floats2d, y: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("backprop_relu", d_y.device())?;
        ensure_host_device("backprop_relu", y.device())?;
        ensure_same_2d_shape("backprop_relu", d_y, y)?;
        let data: Vec<f32> = d_y
            .as_slice()?
            .iter()
            .zip(y.as_slice()?.iter())
            .map(|(&dy, &yv)| if yv <= 0.0 { 0.0 } else { dy })
            .collect();
        Floats2d::from_vec(d_y.nrows(), d_y.ncols(), data)
    }

    /// Mish activation `x * tanh(ln(1 + exp(x)))` for `x < threshold`, else `x`.
    fn mish(&self, x: &Floats2d, threshold: f32) -> Result<Floats2d> {
        ensure_host_device("mish", x.device())?;
        let data: Vec<f32> = x
            .as_slice()?
            .iter()
            .map(|&v| {
                if v >= threshold {
                    v
                } else {
                    let vf = f64::from(v);
                    (vf * (1.0 + vf.exp()).ln().tanh()) as f32
                }
            })
            .collect();
        Floats2d::from_vec(x.nrows(), x.ncols(), data)
    }

    /// Mish backward pass matching Thinc's `cpu_backprop_mish` (`threshold = 20.0`).
    fn backprop_mish(&self, d_y: &Floats2d, x: &Floats2d, threshold: f32) -> Result<Floats2d> {
        ensure_host_device("backprop_mish", d_y.device())?;
        ensure_host_device("backprop_mish", x.device())?;
        ensure_same_2d_shape("backprop_mish", d_y, x)?;
        let data: Vec<f32> = d_y
            .as_slice()?
            .iter()
            .zip(x.as_slice()?.iter())
            .map(|(&dy, &xv)| {
                if xv >= threshold {
                    dy
                } else {
                    let xf = f64::from(xv);
                    let exp_x = xf.exp();
                    let exp_2x = (2.0 * xf).exp();
                    let exp_3x = (3.0 * xf).exp();
                    let omega = 4.0 * (xf + 1.0) + 4.0 * exp_2x + exp_3x + exp_x * (4.0 * xf + 6.0);
                    let delta = 2.0 * exp_x + exp_2x + 2.0;
                    let deriv = (exp_x * omega) / (delta * delta);
                    (f64::from(dy) * deriv) as f32
                }
            })
            .collect();
        Floats2d::from_vec(d_y.nrows(), d_y.ncols(), data)
    }

    /// Sigmoid activation clipped to `[-20.0, 20.0]` matching Thinc's `Ops.sigmoid`.
    fn sigmoid(&self, x: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("sigmoid", x.device())?;
        let data: Vec<f32> = x
            .as_slice()?
            .iter()
            .map(|&v| {
                let clipped = v.clamp(-SIGMOID_CLIP_BOUND, SIGMOID_CLIP_BOUND);
                (1.0_f64 / (1.0_f64 + (-f64::from(clipped)).exp())) as f32
            })
            .collect();
        Floats2d::from_vec(x.nrows(), x.ncols(), data)
    }

    /// Sigmoid backward pass `d_y * y * (1 - y)` matching Thinc's `Ops.backprop_sigmoid`.
    fn backprop_sigmoid(&self, d_y: &Floats2d, y: &Floats2d) -> Result<Floats2d> {
        ensure_host_device("backprop_sigmoid", d_y.device())?;
        ensure_host_device("backprop_sigmoid", y.device())?;
        ensure_same_2d_shape("backprop_sigmoid", d_y, y)?;
        let data: Vec<f32> = d_y
            .as_slice()?
            .iter()
            .zip(y.as_slice()?.iter())
            .map(|(&dy, &yv)| dy * yv * (1.0 - yv))
            .collect();
        Floats2d::from_vec(d_y.nrows(), d_y.ncols(), data)
    }

    /// Row-wise numerically stable softmax with positive `temperature` matching Thinc's `Ops.softmax`.
    fn softmax(&self, x: &Floats2d, temperature: f32) -> Result<Floats2d> {
        ensure_host_device("softmax", x.device())?;
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(SpacyError::Tensor(format!(
                "softmax temperature must be finite and > 0.0, got {temperature}"
            )));
        }
        let nrows = x.nrows();
        let ncols = x.ncols();
        if nrows == 0 || ncols == 0 {
            return Floats2d::zeros(nrows, ncols);
        }
        let temp = f64::from(temperature);
        let mut out = Vec::with_capacity(x.size());
        for r in 0..nrows {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mut max_val = f64::NEG_INFINITY;
            for &v in row {
                let scaled = f64::from(v) / temp;
                if scaled > max_val {
                    max_val = scaled;
                }
            }
            let mut exps = Vec::with_capacity(ncols);
            let mut sum = 0.0_f64;
            for &v in row {
                let e = (f64::from(v) / temp - max_val).exp();
                exps.push(e);
                sum += e;
            }
            for e in exps {
                out.push((e / sum) as f32);
            }
        }
        Floats2d::from_vec(nrows, ncols, out)
    }

    /// Row-wise softmax backward pass matching Thinc's `Ops.backprop_softmax`.
    fn backprop_softmax(&self, y: &Floats2d, d_y: &Floats2d, temperature: f32) -> Result<Floats2d> {
        ensure_host_device("backprop_softmax", y.device())?;
        ensure_host_device("backprop_softmax", d_y.device())?;
        ensure_same_2d_shape("backprop_softmax", y, d_y)?;
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(SpacyError::Tensor(format!(
                "softmax temperature must be finite and > 0.0, got {temperature}"
            )));
        }
        let nrows = y.nrows();
        let ncols = y.ncols();
        if nrows == 0 || ncols == 0 {
            return Floats2d::zeros(nrows, ncols);
        }
        let temp = f64::from(temperature);
        let mut out = Vec::with_capacity(y.size());
        for r in 0..nrows {
            let y_row = y
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let dy_row = d_y
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mut sum_y_dy = 0.0_f64;
            for (&yv, &dyv) in y_row.iter().zip(dy_row.iter()) {
                sum_y_dy += f64::from(yv) * (f64::from(dyv) / temp);
            }
            for (&yv, &dyv) in y_row.iter().zip(dy_row.iter()) {
                let yf = f64::from(yv);
                let dyf = f64::from(dyv) / temp;
                out.push((yf * (dyf - sum_y_dy)) as f32);
            }
        }
        Floats2d::from_vec(nrows, ncols, out)
    }

    /// Sequence-wise softmax over ragged lengths clipped to `[-20.0, 20.0]`, matching Thinc's `Ops.softmax_sequences`.
    fn softmax_sequences(&self, x: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        ensure_host_device("softmax_sequences", x.device())?;
        let total = validate_ragged_lengths(lengths, x.nrows(), false)?;
        let ncols = x.ncols();
        if total == 0 || ncols == 0 {
            return Floats2d::zeros(x.nrows(), ncols);
        }
        let mut out = vec![0.0_f32; x.size()];
        let xs = x.as_slice()?;
        let mut offset = 0usize;
        for &len_i32 in lengths {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            for c in 0..ncols {
                let mut sum = 0.0_f64;
                for i in 0..len {
                    let v =
                        xs[(offset + i) * ncols + c].clamp(-SIGMOID_CLIP_BOUND, SIGMOID_CLIP_BOUND);
                    sum += f64::from(v).exp();
                }
                for i in 0..len {
                    let idx = (offset + i) * ncols + c;
                    let v = xs[idx].clamp(-SIGMOID_CLIP_BOUND, SIGMOID_CLIP_BOUND);
                    out[idx] = (f64::from(v).exp() / sum) as f32;
                }
            }
            offset += len;
        }
        Floats2d::from_vec(x.nrows(), ncols, out)
    }

    /// Backward pass for [`Ops::softmax_sequences`], matching Thinc's `Ops.backprop_softmax_sequences`.
    fn backprop_softmax_sequences(
        &self,
        d_y: &Floats2d,
        y: &Floats2d,
        lengths: &[i32],
    ) -> Result<Floats2d> {
        ensure_host_device("backprop_softmax_sequences", d_y.device())?;
        ensure_host_device("backprop_softmax_sequences", y.device())?;
        ensure_same_2d_shape("backprop_softmax_sequences", d_y, y)?;
        let total = validate_ragged_lengths(lengths, y.nrows(), false)?;
        let ncols = y.ncols();
        if total == 0 || ncols == 0 {
            return Floats2d::zeros(y.nrows(), ncols);
        }
        let mut out = vec![0.0_f32; y.size()];
        let ys = y.as_slice()?;
        let dys = d_y.as_slice()?;
        let mut offset = 0usize;
        for &len_i32 in lengths {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            for c in 0..ncols {
                let mut sum_y_dy = 0.0_f64;
                for i in 0..len {
                    let idx = (offset + i) * ncols + c;
                    sum_y_dy += f64::from(ys[idx]) * f64::from(dys[idx]);
                }
                for i in 0..len {
                    let idx = (offset + i) * ncols + c;
                    let yf = f64::from(ys[idx]);
                    out[idx] = (yf * (f64::from(dys[idx]) - sum_y_dy)) as f32;
                }
            }
            offset += len;
        }
        Floats2d::from_vec(y.nrows(), ncols, out)
    }

    /// Maxout over the last axis of a `(B, O, P)` tensor, returning `(best: (B, O), which: (B, O))`.
    fn maxout(&self, x: &Floats3d) -> Result<(Floats2d, Ints2d)> {
        ensure_host_device("maxout", x.device())?;
        let [b, o, p] = x.shape();
        if p == 0 && b > 0 && o > 0 {
            return Err(SpacyError::Tensor(String::from(
                "maxout requires pieces dimension P >= 1",
            )));
        }
        let mut best = Vec::with_capacity(b * o);
        let mut which = Vec::with_capacity(b * o);
        let xs = x.as_slice()?;
        for idx in 0..(b * o) {
            let base = idx * p;
            let mut max_val = xs[base];
            let mut max_idx = 0_i32;
            for k in 1..p {
                let v = xs[base + k];
                if v > max_val {
                    max_val = v;
                    max_idx = k as i32;
                }
            }
            best.push(max_val);
            which.push(max_idx);
        }
        Ok((
            Floats2d::from_vec(b, o, best)?,
            Ints2d::from_vec(b, o, which)?,
        ))
    }

    /// Maxout backward pass scattering `d_y` into `(B, O, P)` using `which`.
    fn backprop_maxout(&self, d_y: &Floats2d, which: &Ints2d, pieces: usize) -> Result<Floats3d> {
        ensure_host_device("backprop_maxout", d_y.device())?;
        ensure_host_device("backprop_maxout", which.device())?;
        if d_y.shape() != which.shape() {
            return Err(SpacyError::Tensor(format!(
                "backprop_maxout shape mismatch: d_y {:?} vs which {:?}",
                d_y.shape(),
                which.shape()
            )));
        }
        let [b, o] = d_y.shape();
        let mut out = Floats3d::zeros(b, o, pieces)?;
        let out_slice = out.as_mut_slice()?;
        let dy_slice = d_y.as_slice()?;
        let w_slice = which.as_slice()?;
        for idx in 0..(b * o) {
            let k = usize::try_from(w_slice[idx]).map_err(|_| {
                SpacyError::Tensor(format!(
                    "negative maxout index {} in backprop_maxout",
                    w_slice[idx]
                ))
            })?;
            if k >= pieces {
                return Err(SpacyError::Tensor(format!(
                    "maxout index {k} out of bounds for pieces {pieces}"
                )));
            }
            out_slice[idx * pieces + k] = dy_slice[idx];
        }
        Ok(out)
    }

    /// Layer normalization across columns (axis 1) with population variance + `eps`,
    /// followed by affine scale `g` and bias `b`, matching Thinc's `LayerNorm`.
    fn layernorm(&self, x: &Floats2d, g: &Floats1d, b: &Floats1d, eps: f32) -> Result<Floats2d> {
        ensure_host_device("layernorm", x.device())?;
        ensure_host_device("layernorm", g.device())?;
        ensure_host_device("layernorm", b.device())?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        if g.len() != ncols || b.len() != ncols {
            return Err(SpacyError::Tensor(format!(
                "layernorm parameter length mismatch: ncols={ncols}, g={}, b={}",
                g.len(),
                b.len()
            )));
        }
        if nrows == 0 || ncols == 0 {
            return Floats2d::zeros(nrows, ncols);
        }
        let gs = g.as_slice()?;
        let bs = b.as_slice()?;
        let n_f64 = ncols as f64;
        let eps_f64 = f64::from(eps);
        let mut out = Vec::with_capacity(x.size());
        for r in 0..nrows {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f64;
            let var: f64 = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n_f64
                + eps_f64;
            let inv_std = var.powf(-0.5);
            for (c, &v) in row.iter().enumerate() {
                let xhat = (f64::from(v) - mean) * inv_std;
                out.push((xhat * f64::from(gs[c]) + f64::from(bs[c])) as f32);
            }
        }
        Floats2d::from_vec(nrows, ncols, out)
    }

    /// Backward pass for [`Ops::layernorm`], returning `(d_x, d_g, d_b)`.
    fn backprop_layernorm(
        &self,
        d_y: &Floats2d,
        x: &Floats2d,
        g: &Floats1d,
        eps: f32,
    ) -> Result<LayerNormGrads> {
        ensure_host_device("backprop_layernorm", d_y.device())?;
        ensure_host_device("backprop_layernorm", x.device())?;
        ensure_host_device("backprop_layernorm", g.device())?;
        ensure_same_2d_shape("backprop_layernorm", d_y, x)?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        if g.len() != ncols {
            return Err(SpacyError::Tensor(format!(
                "backprop_layernorm gain length mismatch: ncols={ncols}, g={}",
                g.len()
            )));
        }
        if nrows == 0 || ncols == 0 {
            return Ok((
                Floats2d::zeros(nrows, ncols)?,
                Floats1d::zeros(ncols),
                Floats1d::zeros(ncols),
            ));
        }
        let gs = g.as_slice()?;
        let n_f64 = ncols as f64;
        let eps_f64 = f64::from(eps);
        let mut d_g_acc = vec![0.0_f64; ncols];
        let mut d_b_acc = vec![0.0_f64; ncols];
        let mut d_x = Vec::with_capacity(x.size());

        for r in 0..nrows {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let dy_row = d_y
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f64;
            let var: f64 = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n_f64
                + eps_f64;
            let inv_std = var.powf(-0.5);
            let inv_var = 1.0 / var;

            let mut sum_dy_g = 0.0_f64;
            let mut sum_dy_g_dist = 0.0_f64;
            for c in 0..ncols {
                let dist = f64::from(row[c]) - mean;
                let xhat = dist * inv_std;
                let dyf = f64::from(dy_row[c]);
                d_b_acc[c] += dyf;
                d_g_acc[c] += dyf * xhat;
                let dy_scaled = dyf * f64::from(gs[c]);
                sum_dy_g += dy_scaled;
                sum_dy_g_dist += dy_scaled * dist;
            }
            for c in 0..ncols {
                let dist = f64::from(row[c]) - mean;
                let dy_scaled = f64::from(dy_row[c]) * f64::from(gs[c]);
                let dx_c = (n_f64 * dy_scaled - sum_dy_g - dist * inv_var * sum_dy_g_dist)
                    * inv_std
                    / n_f64;
                d_x.push(dx_c as f32);
            }
        }
        let d_g = Floats1d::from_vec(d_g_acc.into_iter().map(|v| v as f32).collect());
        let d_b = Floats1d::from_vec(d_b_acc.into_iter().map(|v| v as f32).collect());
        Ok((Floats2d::from_vec(nrows, ncols, d_x)?, d_g, d_b))
    }

    /// Add 1D bias `b` to every row of `x`.
    fn add_bias_rows(&self, x: &Floats2d, b: &Floats1d) -> Result<Floats2d> {
        ensure_host_device("add_bias_rows", x.device())?;
        ensure_host_device("add_bias_rows", b.device())?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        if b.len() != ncols {
            return Err(SpacyError::Tensor(format!(
                "add_bias_rows length mismatch: x.ncols()={ncols}, b.len()={}",
                b.len()
            )));
        }
        let bs = b.as_slice()?;
        let mut out = Vec::with_capacity(x.size());
        for r in 0..nrows {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            for (&xv, &bv) in row.iter().zip(bs.iter()) {
                out.push(xv + bv);
            }
        }
        Floats2d::from_vec(nrows, ncols, out)
    }

    /// Sum rows of `x` along axis 0, returning a length-`ncols` vector.
    fn sum_rows(&self, x: &Floats2d) -> Result<Floats1d> {
        ensure_host_device("sum_rows", x.device())?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        let mut acc = vec![0.0_f64; ncols];
        let xs = x.as_slice()?;
        for r in 0..nrows {
            let row = &xs[r * ncols..(r + 1) * ncols];
            for (dst, &v) in acc.iter_mut().zip(row.iter()) {
                *dst += f64::from(v);
            }
        }
        Ok(Floats1d::from_vec(
            acc.into_iter().map(|v| v as f32).collect(),
        ))
    }

    /// Apply a pre-scaled dropout mask (`mask.len() == x.size()` or `mask.len() == x.ncols()`).
    fn apply_dropout(&self, x: &Floats2d, mask: &[f32]) -> Result<Floats2d> {
        ensure_host_device("apply_dropout", x.device())?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        if mask.len() == x.size() {
            let data: Vec<f32> = x
                .as_slice()?
                .iter()
                .zip(mask.iter())
                .map(|(&v, &m)| v * m)
                .collect();
            Floats2d::from_vec(nrows, ncols, data)
        } else if mask.len() == ncols {
            let mut data = Vec::with_capacity(x.size());
            for r in 0..nrows {
                let row = x
                    .row(r)
                    .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
                for (&v, &m) in row.iter().zip(mask.iter()) {
                    data.push(v * m);
                }
            }
            Floats2d::from_vec(nrows, ncols, data)
        } else {
            Err(SpacyError::Tensor(format!(
                "apply_dropout mask length {} matches neither matrix size {} nor ncols {ncols}",
                mask.len(),
                x.size()
            )))
        }
    }

    /// Hash each 64-bit key into 4 `u32` buckets using MurmurHash3_x64_128, matching Thinc's `Ops.hash`.
    fn hash_ids(&self, ids: &[u64], seed: u32) -> Array2d<u32> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let (h1, h2) = hash128(&id.to_le_bytes(), seed);
            out.push((h1 & 0xffff_ffff) as u32);
            out.push((h1 >> 32) as u32);
            out.push((h2 & 0xffff_ffff) as u32);
            out.push((h2 >> 32) as u32);
        }
        // INVARIANT: `out.len() == ids.len() * 4`.
        Array2d::from_vec(ids.len(), 4, out).expect("hash_ids output shape is (len, 4)")
    }

    /// Compute contiguous `n`-gram hashes of 64-bit `keys` using MurmurHash2 64A (`seed = 0`),
    /// matching Thinc's `NumpyOps.ngrams`.
    fn ngrams(&self, n: usize, keys: &[u64]) -> Vec<u64> {
        if n == 0 || keys.len() < n {
            return Vec::new();
        }
        let count = keys.len() - (n - 1);
        let mut out = Vec::with_capacity(count);
        let mut buf = Vec::with_capacity(n * 8);
        for window in keys.windows(n) {
            buf.clear();
            for &k in window {
                buf.extend_from_slice(&k.to_le_bytes());
            }
            out.push(hash64(&buf, 0));
        }
        out
    }

    /// Sum embedding rows from `table` indexed by each row of `indices` (`(B, K)` -> `(B, O)`).
    fn gather_add(&self, table: &Floats2d, indices: &Ints2d) -> Result<Floats2d> {
        ensure_host_device("gather_add", table.device())?;
        ensure_host_device("gather_add", indices.device())?;
        let rows = indices.nrows();
        let k_cols = indices.ncols();
        let n_table = table.nrows();
        let dims = table.ncols();
        let mut out = Floats2d::zeros(rows, dims)?;
        let out_slice = out.as_mut_slice()?;
        let table_slice = table.as_slice()?;
        let idx_slice = indices.as_slice()?;

        for b in 0..rows {
            let dst = &mut out_slice[b * dims..(b + 1) * dims];
            for k in 0..k_cols {
                let raw_idx = idx_slice[b * k_cols + k];
                let t_idx = usize::try_from(raw_idx).map_err(|_| {
                    SpacyError::Tensor(format!("gather_add negative index {raw_idx}"))
                })?;
                if t_idx >= n_table {
                    return Err(SpacyError::Tensor(format!(
                        "gather_add index {t_idx} out of bounds for table with {n_table} rows"
                    )));
                }
                let src = &table_slice[t_idx * dims..(t_idx + 1) * dims];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        }
        Ok(out)
    }

    /// Scatter-add rows of `values` into `table` at non-negative `indices`, matching Thinc's `cpu_scatter_add`.
    fn scatter_add(&self, table: &mut Floats2d, indices: &[i32], values: &Floats2d) -> Result<()> {
        ensure_host_device("scatter_add", table.device())?;
        ensure_host_device("scatter_add", values.device())?;
        if indices.len() != values.nrows() {
            return Err(SpacyError::Tensor(format!(
                "scatter_add indices length {} does not match values.nrows() {}",
                indices.len(),
                values.nrows()
            )));
        }
        if table.ncols() != values.ncols() {
            return Err(SpacyError::Tensor(format!(
                "scatter_add width mismatch: table.ncols()={} vs values.ncols()={}",
                table.ncols(),
                values.ncols()
            )));
        }
        let n_table = table.nrows();
        let dims = table.ncols();
        let table_slice = table.as_mut_slice()?;
        let val_slice = values.as_slice()?;
        for (i, &raw_idx) in indices.iter().enumerate() {
            if raw_idx < 0 {
                continue;
            }
            let t_idx = raw_idx as usize;
            if t_idx >= n_table {
                return Err(SpacyError::Tensor(format!(
                    "scatter_add index {t_idx} out of bounds for table with {n_table} rows"
                )));
            }
            let dst = &mut table_slice[t_idx * dims..(t_idx + 1) * dims];
            let src = &val_slice[i * dims..(i + 1) * dims];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
        Ok(())
    }

    /// Extract sliding windows of radius `n_w` respecting optional sequence `lengths`,
    /// mapping `(B, I)` -> `(B, (2*n_w + 1) * I)`.
    fn seq2col(&self, seq: &Floats2d, n_w: usize, lengths: Option<&[i32]>) -> Result<Floats2d> {
        ensure_host_device("seq2col", seq.device())?;
        let b = seq.nrows();
        let width = seq.ncols();
        let n_f = n_w
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| SpacyError::Tensor(String::from("seq2col window width overflow")))?;
        let out_cols = n_f
            .checked_mul(width)
            .ok_or_else(|| SpacyError::Tensor(String::from("seq2col output column overflow")))?;
        let mut out = Floats2d::zeros(b, out_cols)?;
        if b == 0 || width == 0 {
            if let Some(lens) = lengths {
                validate_ragged_lengths(lens, b, false)?;
            }
            return Ok(out);
        }

        let single_len = [i32::try_from(b).map_err(|_| {
            SpacyError::Tensor(format!("seq2col batch length {b} exceeds i32::MAX"))
        })?];
        let eff_lengths: &[i32] = match lengths {
            Some(lens) => {
                validate_ragged_lengths(lens, b, false)?;
                lens
            }
            None => &single_len,
        };

        let src = seq.as_slice()?;
        let dst = out.as_mut_slice()?;
        let n_w_isize = isize::try_from(n_w).map_err(|_| {
            SpacyError::Tensor(format!("seq2col window size {n_w} exceeds isize::MAX"))
        })?;

        let mut seq_start = 0usize;
        for &len_i32 in eff_lengths {
            let len = len_i32 as usize;
            let seq_end = seq_start + len;
            for j in seq_start..seq_end {
                let j_i = j as isize;
                let win_start = j_i - n_w_isize;
                let win_end = j_i + n_w_isize + 1;
                let x_start = (seq_start as isize).max(win_start);
                let x_end = (seq_end as isize).min(win_end);
                if x_end > x_start {
                    let n_elems = (x_end - x_start) as usize;
                    let out_offset = (x_start - win_start) as usize;
                    let dst_base = j * out_cols + out_offset * width;
                    let src_base = (x_start as usize) * width;
                    let count = n_elems * width;
                    dst[dst_base..dst_base + count]
                        .copy_from_slice(&src[src_base..src_base + count]);
                }
            }
            seq_start = seq_end;
        }
        Ok(out)
    }

    /// Backward pass for [`Ops::seq2col`], mapping `(B, (2*n_w + 1) * I)` -> `(B, I)`.
    fn backprop_seq2col(
        &self,
        d_y: &Floats2d,
        n_w: usize,
        lengths: Option<&[i32]>,
    ) -> Result<Floats2d> {
        ensure_host_device("backprop_seq2col", d_y.device())?;
        let b = d_y.nrows();
        let n_f = n_w
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| SpacyError::Tensor(String::from("backprop_seq2col window overflow")))?;
        if !d_y.ncols().is_multiple_of(n_f) {
            return Err(SpacyError::Tensor(format!(
                "backprop_seq2col ncols {} is not divisible by window factor {n_f}",
                d_y.ncols()
            )));
        }
        let width = d_y.ncols() / n_f;
        let out_cols = d_y.ncols();
        let mut d_x = Floats2d::zeros(b, width)?;
        if b == 0 || width == 0 {
            if let Some(lens) = lengths {
                validate_ragged_lengths(lens, b, false)?;
            }
            return Ok(d_x);
        }

        let single_len = [i32::try_from(b).map_err(|_| {
            SpacyError::Tensor(format!(
                "backprop_seq2col batch length {b} exceeds i32::MAX"
            ))
        })?];
        let eff_lengths: &[i32] = match lengths {
            Some(lens) => {
                validate_ragged_lengths(lens, b, false)?;
                lens
            }
            None => &single_len,
        };

        let src = d_y.as_slice()?;
        let dst = d_x.as_mut_slice()?;
        let n_w_isize = isize::try_from(n_w).map_err(|_| {
            SpacyError::Tensor(format!(
                "backprop_seq2col window size {n_w} exceeds isize::MAX"
            ))
        })?;

        let mut seq_start = 0usize;
        for &len_i32 in eff_lengths {
            let len = len_i32 as usize;
            let seq_end = seq_start + len;
            for j in seq_start..seq_end {
                let j_i = j as isize;
                let win_start = j_i - n_w_isize;
                let win_end = j_i + n_w_isize + 1;
                let x_start = (seq_start as isize).max(win_start);
                let x_end = (seq_end as isize).min(win_end);
                if x_end > x_start {
                    let n_elems = (x_end - x_start) as usize;
                    let out_offset = (x_start - win_start) as usize;
                    let src_base = j * out_cols + out_offset * width;
                    let dst_base = (x_start as usize) * width;
                    let count = n_elems * width;
                    for (d, &s) in dst[dst_base..dst_base + count]
                        .iter_mut()
                        .zip(src[src_base..src_base + count].iter())
                    {
                        *d += s;
                    }
                }
            }
            seq_start = seq_end;
        }
        Ok(d_x)
    }

    /// Sum rows within each ragged sequence segment (`length == 0` yields a zero vector).
    fn reduce_sum(&self, x: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        ensure_host_device("reduce_sum", x.device())?;
        validate_ragged_lengths(lengths, x.nrows(), false)?;
        let n_seqs = lengths.len();
        let width = x.ncols();
        let mut out = Floats2d::zeros(n_seqs, width)?;
        if n_seqs == 0 || width == 0 {
            return Ok(out);
        }
        let xs = x.as_slice()?;
        let dst = out.as_mut_slice()?;
        let mut start = 0usize;
        for (i, &len_i32) in lengths.iter().enumerate() {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            let out_row = &mut dst[i * width..(i + 1) * width];
            for r in start..(start + len) {
                let row = &xs[r * width..(r + 1) * width];
                for (d, &s) in out_row.iter_mut().zip(row.iter()) {
                    *d += s;
                }
            }
            start += len;
        }
        Ok(out)
    }

    /// Backward pass for [`Ops::reduce_sum`].
    fn backprop_reduce_sum(&self, d_sums: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        ensure_host_device("backprop_reduce_sum", d_sums.device())?;
        if d_sums.nrows() != lengths.len() {
            return Err(SpacyError::Tensor(format!(
                "backprop_reduce_sum rows {} does not match lengths.len() {}",
                d_sums.nrows(),
                lengths.len()
            )));
        }
        let total = sum_validated_lengths(lengths, false)?;
        let width = d_sums.ncols();
        let mut d_x = Floats2d::zeros(total, width)?;
        if total == 0 || width == 0 {
            return Ok(d_x);
        }
        let src = d_sums.as_slice()?;
        let dst = d_x.as_mut_slice()?;
        let mut start = 0usize;
        for (i, &len_i32) in lengths.iter().enumerate() {
            let len = len_i32 as usize;
            let row = &src[i * width..(i + 1) * width];
            for r in start..(start + len) {
                dst[r * width..(r + 1) * width].copy_from_slice(row);
            }
            start += len;
        }
        Ok(d_x)
    }

    /// Average rows within each ragged sequence segment (`length == 0` yields a zero vector).
    fn reduce_mean(&self, x: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        ensure_host_device("reduce_mean", x.device())?;
        validate_ragged_lengths(lengths, x.nrows(), false)?;
        let n_seqs = lengths.len();
        let width = x.ncols();
        let mut out = Floats2d::zeros(n_seqs, width)?;
        if n_seqs == 0 || width == 0 {
            return Ok(out);
        }
        let xs = x.as_slice()?;
        let dst = out.as_mut_slice()?;
        let mut start = 0usize;
        for (i, &len_i32) in lengths.iter().enumerate() {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            let inv = 1.0_f64 / (len as f64);
            let mut acc = vec![0.0_f64; width];
            for r in start..(start + len) {
                let row = &xs[r * width..(r + 1) * width];
                for (a, &s) in acc.iter_mut().zip(row.iter()) {
                    *a += f64::from(s);
                }
            }
            let out_row = &mut dst[i * width..(i + 1) * width];
            for (d, a) in out_row.iter_mut().zip(acc) {
                *d = (a * inv) as f32;
            }
            start += len;
        }
        Ok(out)
    }

    /// Backward pass for [`Ops::reduce_mean`].
    fn backprop_reduce_mean(&self, d_means: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        ensure_host_device("backprop_reduce_mean", d_means.device())?;
        if d_means.nrows() != lengths.len() {
            return Err(SpacyError::Tensor(format!(
                "backprop_reduce_mean rows {} does not match lengths.len() {}",
                d_means.nrows(),
                lengths.len()
            )));
        }
        let total = sum_validated_lengths(lengths, false)?;
        let width = d_means.ncols();
        let mut d_x = Floats2d::zeros(total, width)?;
        if total == 0 || width == 0 {
            return Ok(d_x);
        }
        let src = d_means.as_slice()?;
        let dst = d_x.as_mut_slice()?;
        let mut start = 0usize;
        for (i, &len_i32) in lengths.iter().enumerate() {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            let scale = 1.0_f32 / (len as f32);
            let row = &src[i * width..(i + 1) * width];
            for r in start..(start + len) {
                let dst_row = &mut dst[r * width..(r + 1) * width];
                for (d, &s) in dst_row.iter_mut().zip(row.iter()) {
                    *d = s * scale;
                }
            }
            start += len;
        }
        Ok(d_x)
    }

    /// Elementwise max across rows of each ragged sequence segment (`len == 0` yields zeros).
    fn reduce_max(&self, x: &Floats2d, lengths: &[i32]) -> Result<(Floats2d, Ints2d)> {
        ensure_host_device("reduce_max", x.device())?;
        validate_ragged_lengths(lengths, x.nrows(), false)?;
        let n_seqs = lengths.len();
        let width = x.ncols();
        let mut maxes = Floats2d::zeros(n_seqs, width)?;
        let mut which = Ints2d::zeros(n_seqs, width)?;
        if n_seqs == 0 || width == 0 {
            return Ok((maxes, which));
        }
        let xs = x.as_slice()?;
        let max_slice = maxes.as_mut_slice()?;
        let which_slice = which.as_mut_slice()?;
        let mut start = 0usize;
        for (i, &len_i32) in lengths.iter().enumerate() {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            let dst_m = &mut max_slice[i * width..(i + 1) * width];
            let dst_w = &mut which_slice[i * width..(i + 1) * width];
            dst_m.copy_from_slice(&xs[start * width..(start + 1) * width]);
            for rel in 1..len {
                let row = &xs[(start + rel) * width..(start + rel + 1) * width];
                for c in 0..width {
                    if row[c] > dst_m[c] {
                        dst_m[c] = row[c];
                        dst_w[c] = rel as i32;
                    }
                }
            }
            start += len;
        }
        Ok((maxes, which))
    }

    /// Backward pass for [`Ops::reduce_max`].
    fn backprop_reduce_max(
        &self,
        d_maxes: &Floats2d,
        which: &Ints2d,
        lengths: &[i32],
    ) -> Result<Floats2d> {
        ensure_host_device("backprop_reduce_max", d_maxes.device())?;
        ensure_host_device("backprop_reduce_max", which.device())?;
        if d_maxes.shape() != which.shape() {
            return Err(SpacyError::Tensor(format!(
                "backprop_reduce_max shape mismatch: d_maxes {:?} vs which {:?}",
                d_maxes.shape(),
                which.shape()
            )));
        }
        if d_maxes.nrows() != lengths.len() {
            return Err(SpacyError::Tensor(format!(
                "backprop_reduce_max rows {} does not match lengths.len() {}",
                d_maxes.nrows(),
                lengths.len()
            )));
        }
        let total = sum_validated_lengths(lengths, false)?;
        let width = d_maxes.ncols();
        let mut d_x = Floats2d::zeros(total, width)?;
        if total == 0 || width == 0 {
            return Ok(d_x);
        }
        let dm = d_maxes.as_slice()?;
        let ws = which.as_slice()?;
        let dst = d_x.as_mut_slice()?;
        let mut start = 0usize;
        for (i, &len_i32) in lengths.iter().enumerate() {
            let len = len_i32 as usize;
            if len == 0 {
                continue;
            }
            for c in 0..width {
                let rel = usize::try_from(ws[i * width + c]).map_err(|_| {
                    SpacyError::Tensor(format!(
                        "negative index {} in backprop_reduce_max",
                        ws[i * width + c]
                    ))
                })?;
                if rel >= len {
                    return Err(SpacyError::Tensor(format!(
                        "index {rel} out of bounds for sequence length {len} in backprop_reduce_max"
                    )));
                }
                dst[(start + rel) * width + c] = dm[i * width + c];
            }
            start += len;
        }
        Ok(d_x)
    }

    /// Select the first row of each ragged sequence segment (`len == 0` yields zeros),
    /// returning `(firsts, starts_ends)`.
    fn reduce_first(&self, x: &Floats2d, lengths: &[i32]) -> Result<(Floats2d, Ints1d)> {
        ensure_host_device("reduce_first", x.device())?;
        if lengths.is_empty() {
            if x.nrows() != 0 {
                return Err(SpacyError::Tensor(format!(
                    "reduce_first lengths sum 0 does not match x.nrows() {}",
                    x.nrows()
                )));
            }
            return Ok((Floats2d::zeros(0, x.ncols())?, Ints1d::zeros(0)));
        }
        validate_ragged_lengths(lengths, x.nrows(), false)?;
        let n_seqs = lengths.len();
        let width = x.ncols();
        let mut starts_ends = Vec::with_capacity(n_seqs + 1);
        let mut out = Floats2d::zeros(n_seqs, width)?;
        let xs = x.as_slice()?;
        let dst = out.as_mut_slice()?;
        let mut acc: i32 = 0;
        starts_ends.push(0);
        for (i, &len_i32) in lengths.iter().enumerate() {
            let start = acc as usize;
            if len_i32 > 0 {
                dst[i * width..(i + 1) * width]
                    .copy_from_slice(&xs[start * width..(start + 1) * width]);
            }
            acc = acc
                .checked_add(len_i32)
                .ok_or_else(|| SpacyError::Tensor(String::from("reduce_first offset overflow")))?;
            starts_ends.push(acc);
        }
        Ok((out, Ints1d::from_vec(starts_ends)))
    }

    /// Backward pass for [`Ops::reduce_first`].
    fn backprop_reduce_first(&self, d_firsts: &Floats2d, starts_ends: &[i32]) -> Result<Floats2d> {
        ensure_host_device("backprop_reduce_first", d_firsts.device())?;
        if starts_ends.is_empty() {
            return Floats2d::zeros(0, d_firsts.ncols());
        }
        if starts_ends.len() == 1 {
            return Err(SpacyError::Tensor(String::from(
                "backprop_reduce_first starts_ends must not have size 1",
            )));
        }
        if starts_ends.len() - 1 != d_firsts.nrows() {
            return Err(SpacyError::Tensor(format!(
                "backprop_reduce_first rows {} does not match starts_ends count {}",
                d_firsts.nrows(),
                starts_ends.len() - 1
            )));
        }
        let total = usize::try_from(starts_ends[starts_ends.len() - 1]).map_err(|_| {
            SpacyError::Tensor(String::from("backprop_reduce_first negative total length"))
        })?;
        let width = d_firsts.ncols();
        let mut d_x = Floats2d::zeros(total, width)?;
        let src = d_firsts.as_slice()?;
        let dst = d_x.as_mut_slice()?;
        for i in 0..(starts_ends.len() - 1) {
            let start_i32 = starts_ends[i];
            let end_i32 = starts_ends[i + 1];
            if start_i32 == end_i32 {
                continue;
            }
            let start = usize::try_from(start_i32).map_err(|_| {
                SpacyError::Tensor(format!("negative start index {start_i32} in reduce_first"))
            })?;
            if start >= total {
                return Err(SpacyError::Tensor(format!(
                    "start index {start} out of bounds for total {total} in backprop_reduce_first"
                )));
            }
            dst[start * width..(start + 1) * width]
                .copy_from_slice(&src[i * width..(i + 1) * width]);
        }
        Ok(d_x)
    }

    /// Select the last row of each ragged sequence segment (`len == 0` yields zeros),
    /// returning `(lasts_rows, starts_ends)`.
    fn reduce_last(&self, x: &Floats2d, lengths: &[i32]) -> Result<(Floats2d, Ints1d)> {
        ensure_host_device("reduce_last", x.device())?;
        if lengths.is_empty() {
            if x.nrows() != 0 {
                return Err(SpacyError::Tensor(format!(
                    "reduce_last lengths sum 0 does not match x.nrows() {}",
                    x.nrows()
                )));
            }
            return Ok((Floats2d::zeros(0, x.ncols())?, Ints1d::zeros(0)));
        }
        validate_ragged_lengths(lengths, x.nrows(), false)?;
        let n_seqs = lengths.len();
        let width = x.ncols();
        let mut starts_ends = Vec::with_capacity(n_seqs + 1);
        let mut out = Floats2d::zeros(n_seqs, width)?;
        let xs = x.as_slice()?;
        let dst = out.as_mut_slice()?;
        let mut acc: i32 = 0;
        starts_ends.push(0);
        for (i, &len_i32) in lengths.iter().enumerate() {
            acc = acc
                .checked_add(len_i32)
                .ok_or_else(|| SpacyError::Tensor(String::from("reduce_last offset overflow")))?;
            starts_ends.push(acc);
            if len_i32 > 0 {
                let last_idx = (acc - 1) as usize;
                dst[i * width..(i + 1) * width]
                    .copy_from_slice(&xs[last_idx * width..(last_idx + 1) * width]);
            }
        }
        Ok((out, Ints1d::from_vec(starts_ends)))
    }

    /// Backward pass for [`Ops::reduce_last`].
    fn backprop_reduce_last(&self, d_lasts: &Floats2d, starts_ends: &[i32]) -> Result<Floats2d> {
        ensure_host_device("backprop_reduce_last", d_lasts.device())?;
        if starts_ends.is_empty() {
            return Floats2d::zeros(0, d_lasts.ncols());
        }
        if starts_ends.len() == 1 {
            return Err(SpacyError::Tensor(String::from(
                "backprop_reduce_last starts_ends must not have size 1",
            )));
        }
        if starts_ends.len() - 1 != d_lasts.nrows() {
            return Err(SpacyError::Tensor(format!(
                "backprop_reduce_last rows {} does not match starts_ends count {}",
                d_lasts.nrows(),
                starts_ends.len() - 1
            )));
        }
        let total = usize::try_from(starts_ends[starts_ends.len() - 1]).map_err(|_| {
            SpacyError::Tensor(String::from("backprop_reduce_last negative total length"))
        })?;
        let width = d_lasts.ncols();
        let mut d_x = Floats2d::zeros(total, width)?;
        let src = d_lasts.as_slice()?;
        let dst = d_x.as_mut_slice()?;
        for i in 0..(starts_ends.len() - 1) {
            let start_i32 = starts_ends[i];
            let end_i32 = starts_ends[i + 1];
            if start_i32 == end_i32 {
                continue;
            }
            let idx = usize::try_from(end_i32 - 1).map_err(|_| {
                SpacyError::Tensor(format!(
                    "negative index {} in backprop_reduce_last",
                    end_i32 - 1
                ))
            })?;
            if idx >= total {
                return Err(SpacyError::Tensor(format!(
                    "index {idx} out of bounds for total {total} in backprop_reduce_last"
                )));
            }
            dst[idx * width..(idx + 1) * width].copy_from_slice(&src[i * width..(i + 1) * width]);
        }
        Ok(d_x)
    }

    /// Pad a non-empty list of 2D sequences with equal width into `(batch, max_len_rounded, width)`.
    fn pad(&self, seqs: &[Floats2d], round_to: usize) -> Result<Floats3d> {
        if round_to < 1 {
            return Err(SpacyError::Tensor(format!(
                "pad round_to must be >= 1, got {round_to}"
            )));
        }
        if seqs.is_empty() {
            return Err(SpacyError::Tensor(String::from(
                "cannot pad empty sequence list",
            )));
        }
        for seq in seqs {
            ensure_host_device("pad", seq.device())?;
        }
        let width = seqs[0].ncols();
        let mut max_len = 0usize;
        for seq in seqs {
            if seq.ncols() != width {
                return Err(SpacyError::Tensor(format!(
                    "cannot pad sequences with differing widths: expected {width}, got {}",
                    seq.ncols()
                )));
            }
            if seq.nrows() > max_len {
                max_len = seq.nrows();
            }
        }
        let rem = max_len % round_to;
        if rem != 0 {
            max_len += round_to - rem;
        }
        let mut out = Floats3d::zeros(seqs.len(), max_len, width)?;
        let dst = out.as_mut_slice()?;
        for (i, seq) in seqs.iter().enumerate() {
            let base = i * max_len * width;
            let count = seq.size();
            dst[base..base + count].copy_from_slice(seq.as_slice()?);
        }
        Ok(out)
    }

    /// Unpad a `(batch, max_len, width)` tensor back into a list of 2D sequences using `lengths`.
    fn unpad(&self, padded: &Floats3d, lengths: &[usize]) -> Result<Vec<Floats2d>> {
        ensure_host_device("unpad", padded.device())?;
        let [batch, max_len, width] = padded.shape();
        if lengths.len() != batch {
            return Err(SpacyError::Tensor(format!(
                "unpad lengths count {} does not match batch {batch}",
                lengths.len()
            )));
        }
        let src = padded.as_slice()?;
        let mut out = Vec::with_capacity(batch);
        for (i, &len) in lengths.iter().enumerate() {
            if len > max_len {
                return Err(SpacyError::Tensor(format!(
                    "unpad length {len} exceeds padded max_len {max_len}"
                )));
            }
            let base = i * max_len * width;
            let count = len * width;
            out.push(Floats2d::from_vec(
                len,
                width,
                src[base..base + count].to_vec(),
            )?);
        }
        Ok(out)
    }

    /// Pack a sequence of 2D matrices into a length-sorted [`Padded<f32>`] matching Thinc's `Ops.list2padded`.
    fn list2padded(&self, seqs: &[Floats2d]) -> Result<Padded<f32>> {
        for seq in seqs {
            ensure_host_device("list2padded", seq.device())?;
        }
        if seqs.is_empty() {
            return Padded::new(
                Floats3d::zeros(0, 0, 0)?,
                Ints1d::zeros(0),
                Ints1d::zeros(0),
                Ints1d::zeros(0),
            );
        }
        let width = seqs[0].ncols();
        for seq in seqs {
            if seq.ncols() != width {
                return Err(SpacyError::Tensor(format!(
                    "list2padded width mismatch: expected {width}, got {}",
                    seq.ncols()
                )));
            }
        }
        let n_b = seqs.len();
        let mut pairs: Vec<(usize, usize)> = seqs
            .iter()
            .enumerate()
            .map(|(i, s)| (s.nrows(), i))
            .collect();
        // Match Python's `sort(reverse=True)` on `(len, idx)`: descending by length, descending by index on ties.
        pairs.sort_by(|a, b| b.cmp(a));
        let n_s = pairs[0].0;
        let mut lengths_i32 = Vec::with_capacity(n_b);
        let mut indices_i32 = Vec::with_capacity(n_b);
        for &(len, idx) in &pairs {
            lengths_i32.push(i32::try_from(len).map_err(|_| {
                SpacyError::Tensor(format!("sequence length {len} exceeds i32::MAX"))
            })?);
            indices_i32.push(
                i32::try_from(idx).map_err(|_| {
                    SpacyError::Tensor(format!("batch index {idx} exceeds i32::MAX"))
                })?,
            );
        }
        let mut data = Floats3d::zeros(n_s, n_b, width)?;
        let dst = data.as_mut_slice()?;
        for (sorted_b, &(_, orig_i)) in pairs.iter().enumerate() {
            let seq = &seqs[orig_i];
            let seq_slice = seq.as_slice()?;
            for t in 0..seq.nrows() {
                let dst_base = (t * n_b + sorted_b) * width;
                let src_base = t * width;
                dst[dst_base..dst_base + width]
                    .copy_from_slice(&seq_slice[src_base..src_base + width]);
            }
        }
        let mut size_at_t = Vec::with_capacity(n_s);
        let mut current = n_b;
        for t in 0..n_s {
            while current > 0 && t >= (lengths_i32[current - 1] as usize) {
                current -= 1;
            }
            size_at_t.push(current as i32);
        }
        Padded::new(
            data,
            Ints1d::from_vec(size_at_t),
            Ints1d::from_vec(lengths_i32),
            Ints1d::from_vec(indices_i32),
        )
    }

    /// Unpack a [`Padded<f32>`] back into original batch order matching Thinc's `Ops.padded2list`.
    fn padded2list(&self, padded: &Padded<f32>) -> Result<Vec<Floats2d>> {
        ensure_host_device("padded2list", padded.data.device())?;
        ensure_host_device("padded2list", padded.lengths.device())?;
        ensure_host_device("padded2list", padded.indices.device())?;
        let [n_s, n_b, width] = padded.data.shape();
        if n_b == 0 {
            return Ok(Vec::new());
        }
        let src = padded.data.as_slice()?;
        let lengths = padded.lengths.as_slice()?;
        let indices = padded.indices.as_slice()?;
        let mut out: Vec<Option<Floats2d>> = vec![None; n_b];
        for sorted_b in 0..n_b {
            let orig_i = usize::try_from(indices[sorted_b]).map_err(|_| {
                SpacyError::Tensor(format!("padded2list negative index {}", indices[sorted_b]))
            })?;
            let len = usize::try_from(lengths[sorted_b]).map_err(|_| {
                SpacyError::Tensor(format!("padded2list negative length {}", lengths[sorted_b]))
            })?;
            if orig_i >= n_b || len > n_s {
                return Err(SpacyError::Tensor(format!(
                    "padded2list invalid entry: orig_i={orig_i} (batch={n_b}), len={len} (steps={n_s})"
                )));
            }
            let mut buf = Vec::with_capacity(len * width);
            for t in 0..len {
                let base = (t * n_b + sorted_b) * width;
                buf.extend_from_slice(&src[base..base + width]);
            }
            out[orig_i] = Some(Floats2d::from_vec(len, width, buf)?);
        }
        out.into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    SpacyError::Tensor(String::from(
                        "padded2list indices did not cover all batch positions",
                    ))
                })
            })
            .collect()
    }

    // -------------------------------------------------------------------------
    // ml-3 transition-parser step kernels with pure safe Rust CPU defaults (DQ-147)
    // -------------------------------------------------------------------------

    /// Gather and sum precomputed per-token feature vectors for each parser state.
    ///
    /// - `cached` has shape `(n_tokens + 1, n_feats * out_width)`: row `0` stores the learned
    ///   padding vector for missing slots (`token_id < 0`), and row `1 + tid` stores token `tid`.
    /// - `token_ids` has shape `(n_states, n_feats)`.
    /// - Returns a `(n_states, out_width)` matrix where each row sums the `n_feats` selected slices.
    fn sum_state_features(
        &self,
        cached: &Floats2d,
        token_ids: &Ints2d,
        n_feats: usize,
        out_width: usize,
    ) -> Result<Floats2d> {
        ensure_host_device("sum_state_features", cached.device())?;
        ensure_host_device("sum_state_features", token_ids.device())?;
        if cached.nrows() == 0 {
            return Err(SpacyError::Tensor(String::from(
                "sum_state_features requires cached to have at least 1 row (padding row 0)",
            )));
        }
        let expected_cols = n_feats.checked_mul(out_width).ok_or_else(|| {
            SpacyError::Tensor(String::from("sum_state_features dimension overflow"))
        })?;
        if cached.ncols() != expected_cols {
            return Err(SpacyError::Tensor(format!(
                "sum_state_features cached ncols {} does not match n_feats * out_width ({n_feats} * {out_width} = {expected_cols})",
                cached.ncols()
            )));
        }
        if token_ids.ncols() != n_feats {
            return Err(SpacyError::Tensor(format!(
                "sum_state_features token_ids ncols {} does not match n_feats {n_feats}",
                token_ids.ncols()
            )));
        }

        let n_tokens = cached.nrows() - 1;
        let n_states = token_ids.nrows();
        let mut out = Floats2d::zeros(n_states, out_width)?;
        if n_states == 0 || n_feats == 0 || out_width == 0 {
            return Ok(out);
        }

        let cached_slice = cached.as_slice()?;
        let ids_slice = token_ids.as_slice()?;
        let out_slice = out.as_mut_slice()?;

        for b in 0..n_states {
            let id_row = &ids_slice[b * n_feats..(b + 1) * n_feats];
            let dst = &mut out_slice[b * out_width..(b + 1) * out_width];
            for (f, &tid) in id_row.iter().enumerate() {
                let cache_row = if tid < 0 {
                    0usize
                } else {
                    let t_idx = tid as usize;
                    if t_idx >= n_tokens {
                        return Err(SpacyError::Tensor(format!(
                            "sum_state_features token id {t_idx} out of bounds for {n_tokens} tokens"
                        )));
                    }
                    1 + t_idx
                };
                let src_start = cache_row * expected_cols + f * out_width;
                let src = &cached_slice[src_start..src_start + out_width];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        }
        Ok(out)
    }

    /// Backward pass for [`Ops::sum_state_features`], accumulating gradients into
    /// `(n_tokens + 1, n_feats * out_width)` where row `0` receives missing-slot (`< 0`) gradients.
    fn backprop_sum_state_features(
        &self,
        d_out: &Floats2d,
        token_ids: &Ints2d,
        n_tokens: usize,
        n_feats: usize,
    ) -> Result<Floats2d> {
        ensure_host_device("backprop_sum_state_features", d_out.device())?;
        ensure_host_device("backprop_sum_state_features", token_ids.device())?;
        if d_out.nrows() != token_ids.nrows() {
            return Err(SpacyError::Tensor(format!(
                "backprop_sum_state_features state count mismatch: d_out rows {} vs token_ids rows {}",
                d_out.nrows(),
                token_ids.nrows()
            )));
        }
        if token_ids.ncols() != n_feats {
            return Err(SpacyError::Tensor(format!(
                "backprop_sum_state_features token_ids ncols {} does not match n_feats {n_feats}",
                token_ids.ncols()
            )));
        }

        let out_width = d_out.ncols();
        let cached_cols = n_feats.checked_mul(out_width).ok_or_else(|| {
            SpacyError::Tensor(String::from(
                "backprop_sum_state_features dimension overflow",
            ))
        })?;
        let cached_rows = n_tokens.checked_add(1).ok_or_else(|| {
            SpacyError::Tensor(String::from(
                "backprop_sum_state_features row count overflow",
            ))
        })?;
        let mut d_cached = Floats2d::zeros(cached_rows, cached_cols)?;
        let n_states = d_out.nrows();
        if n_states == 0 || n_feats == 0 || out_width == 0 {
            return Ok(d_cached);
        }

        let d_out_slice = d_out.as_slice()?;
        let ids_slice = token_ids.as_slice()?;
        let d_cached_slice = d_cached.as_mut_slice()?;

        for b in 0..n_states {
            let id_row = &ids_slice[b * n_feats..(b + 1) * n_feats];
            let src = &d_out_slice[b * out_width..(b + 1) * out_width];
            for (f, &tid) in id_row.iter().enumerate() {
                let cache_row = if tid < 0 {
                    0usize
                } else {
                    let t_idx = tid as usize;
                    if t_idx >= n_tokens {
                        return Err(SpacyError::Tensor(format!(
                            "backprop_sum_state_features token id {t_idx} out of bounds for {n_tokens} tokens"
                        )));
                    }
                    1 + t_idx
                };
                let dst_start = cache_row * cached_cols + f * out_width;
                let dst = &mut d_cached_slice[dst_start..dst_start + out_width];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        }
        Ok(d_cached)
    }

    /// Select the highest-scoring valid action index per row using strict `>` comparison
    /// (smallest index wins ties; returns `None` when no action is valid).
    fn arg_max_if_true(
        &self,
        scores: &Floats2d,
        is_valid: &[Vec<bool>],
    ) -> Result<Vec<Option<usize>>> {
        ensure_host_device("arg_max_if_true", scores.device())?;
        let nrows = scores.nrows();
        let ncols = scores.ncols();
        if is_valid.len() != nrows {
            return Err(SpacyError::Tensor(format!(
                "arg_max_if_true row mismatch: scores has {nrows} rows, is_valid has {} rows",
                is_valid.len()
            )));
        }

        let mut out = Vec::with_capacity(nrows);
        for (r, mask) in is_valid.iter().enumerate() {
            if mask.len() != ncols {
                return Err(SpacyError::Tensor(format!(
                    "arg_max_if_true column mismatch at row {r}: scores has {ncols} cols, mask has {} cols",
                    mask.len()
                )));
            }
            let row = scores
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let mut best_idx: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for (c, (&score, &valid)) in row.iter().zip(mask.iter()).enumerate() {
                if score.is_nan() {
                    return Err(SpacyError::Tensor(format!(
                        "arg_max_if_true encountered NaN at row {r}, col {c}"
                    )));
                }
                if valid && (best_idx.is_none() || score > best_score) {
                    best_score = score;
                    best_idx = Some(c);
                }
            }
            out.push(best_idx);
        }
        Ok(out)
    }
}

pub(crate) fn ensure_host_device(op: &str, device: DeviceId) -> Result<()> {
    match device {
        DeviceId::Cpu => Ok(()),
        DeviceId::Cuda(id) => Err(SpacyError::Tensor(format!(
            "{op}: tensor resides on Cuda({id}), but this operation requires host CPU memory; transfer explicitly with Ops::to_host_f32"
        ))),
    }
}

pub(crate) fn ensure_same_device(op: &str, a: DeviceId, b: DeviceId) -> Result<DeviceId> {
    if a != b {
        return Err(SpacyError::Tensor(format!(
            "{op}: mixed device inputs are not allowed ({a:?} vs {b:?}); move tensors onto the same device explicitly"
        )));
    }
    Ok(a)
}

#[cfg(feature = "cuda")]
pub(crate) fn ensure_all_same_device(op: &str, devices: &[DeviceId]) -> Result<DeviceId> {
    let Some(&first) = devices.first() else {
        return Ok(DeviceId::Cpu);
    };
    for &dev in &devices[1..] {
        ensure_same_device(op, first, dev)?;
    }
    Ok(first)
}

fn ensure_same_2d_shape(op: &str, a: &Floats2d, b: &Floats2d) -> Result<()> {
    if a.shape() != b.shape() {
        return Err(SpacyError::Tensor(format!(
            "{op} shape mismatch: {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    Ok(())
}

fn sum_validated_lengths(lengths: &[i32], strict_positive: bool) -> Result<usize> {
    let mut total = 0usize;
    for &len in lengths {
        if strict_positive {
            if len <= 0 {
                return Err(SpacyError::Tensor(format!(
                    "all sequence lengths must be > 0, got {len}"
                )));
            }
        } else if len < 0 {
            return Err(SpacyError::Tensor(format!(
                "all sequence lengths must be >= 0, got {len}"
            )));
        }
        total = total
            .checked_add(len as usize)
            .ok_or_else(|| SpacyError::Tensor(String::from("sequence lengths sum overflow")))?;
    }
    Ok(total)
}

fn validate_ragged_lengths(
    lengths: &[i32],
    expected_rows: usize,
    strict_positive: bool,
) -> Result<usize> {
    let total = sum_validated_lengths(lengths, strict_positive)?;
    if total != expected_rows {
        return Err(SpacyError::Tensor(format!(
            "lengths sum {total} does not match row count {expected_rows}"
        )));
    }
    Ok(total)
}

/// Default CPU [`Ops`] backend supporting fast `faer` GEMM and a deterministic reference mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuOps {
    deterministic: bool,
}

impl Default for CpuOps {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuOps {
    /// Construct the default high-throughput CPU backend backed internally by `faer`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            deterministic: false,
        }
    }

    /// Construct the deterministic reference CPU backend using fixed-order scalar accumulation
    /// without external SIMD dispatch or thread splitting.
    #[must_use]
    pub const fn deterministic() -> Self {
        Self {
            deterministic: true,
        }
    }

    /// Return `true` if this instance runs in deterministic fixed-order reference mode.
    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        self.deterministic
    }
}

/// Construct a shared immutable default CPU [`Ops`] instance.
#[must_use]
pub fn default_cpu_ops() -> Arc<dyn Ops> {
    Arc::new(CpuOps::new())
}

// -------------------------------------------------------------------------
// ml-4 feature-independent accelerator detection, creation, and selection
// (DQ-164, DQ-167, DQ-169, DQ-170)
// -------------------------------------------------------------------------

/// Return `true` when the `cuda` feature is enabled, CUDA/cuBLAS dynamic libraries are present,
/// and at least one NVIDIA CUDA device is available.
///
/// Never panics when drivers or GPUs are absent.
#[must_use]
pub fn is_cuda_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::is_cuda_available_impl()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Return the number of available NVIDIA CUDA devices, or `0` when unavailable.
///
/// Never panics when drivers or GPUs are absent.
#[must_use]
pub fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::cuda_device_count_impl()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Construct a CUDA [`Ops`] backend for `device_id`.
///
/// Returns [`SpacyError::Tensor`] without panicking when the `cuda` feature is disabled,
/// drivers are missing, `device_id` is out of range, or initialization fails.
pub fn create_cuda_ops(device_id: usize) -> Result<Arc<dyn Ops>> {
    #[cfg(feature = "cuda")]
    {
        Ok(Arc::new(crate::cuda::CudaOps::new(device_id)?))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(SpacyError::Tensor(format!(
            "cannot create CUDA backend for device {device_id}: the 'cuda' Cargo feature is not enabled"
        )))
    }
}

/// Return `true` when the `apple-accelerate` feature is enabled on macOS.
#[must_use]
pub fn is_apple_accelerate_available() -> bool {
    #[cfg(feature = "apple-accelerate")]
    {
        crate::apple::is_apple_accelerate_available_impl()
    }
    #[cfg(not(feature = "apple-accelerate"))]
    {
        false
    }
}

/// Construct an Apple Accelerate [`Ops`] backend.
///
/// Returns [`SpacyError::Tensor`] when the `apple-accelerate` feature is disabled or on non-macOS targets.
pub fn create_apple_ops() -> Result<Arc<dyn Ops>> {
    #[cfg(feature = "apple-accelerate")]
    {
        Ok(Arc::new(crate::apple::AppleOps::new()?))
    }
    #[cfg(not(feature = "apple-accelerate"))]
    {
        Err(SpacyError::Tensor(String::from(
            "cannot create Apple Accelerate backend: the 'apple-accelerate' Cargo feature is not enabled",
        )))
    }
}

/// Return `true` when any optional hardware accelerator (CUDA or Apple Accelerate) is available.
#[must_use]
pub fn is_gpu_available() -> bool {
    is_cuda_available() || is_apple_accelerate_available()
}

/// Returns an accelerator [`Ops`] backend for `gpu_id` if available, falling back to CPU.
///
/// Corresponds to Python `spacy.prefer_gpu(gpu_id)`.
///
/// # Arguments
///
/// - `gpu_id`: Zero-based accelerator device index.
///
/// # Returns
///
/// An `Arc<dyn Ops>` selected in priority order:
/// 1. CUDA (`create_cuda_ops(gpu_id)`) when the `cuda` feature and runtime are available; falls back to [`default_cpu_ops`] on error without substituting another GPU.
/// 2. Apple Accelerate (`create_apple_ops()`) when `gpu_id == 0` and `apple-accelerate` is active on macOS.
/// 3. [`default_cpu_ops`] otherwise.
///
/// # Differences from Upstream
///
/// Returns an explicit `Arc<dyn Ops>` handle instead of mutating a global Thinc
/// backend singleton.
///
/// # Examples
///
/// ```rust
/// use spacy_tensor::{BackendKind, prefer_gpu};
///
/// let ops = prefer_gpu(0);
/// assert!(matches!(
///     ops.backend_kind(),
///     BackendKind::Cpu | BackendKind::Cuda | BackendKind::AppleAccelerate
/// ));
/// ```
#[must_use]
pub fn prefer_gpu(gpu_id: usize) -> Arc<dyn Ops> {
    if is_cuda_available() {
        return match create_cuda_ops(gpu_id) {
            Ok(ops) => ops,
            Err(_) => default_cpu_ops(),
        };
    }
    if gpu_id == 0
        && is_apple_accelerate_available()
        && let Ok(ops) = create_apple_ops()
    {
        return ops;
    }
    default_cpu_ops()
}

/// Requires an active hardware accelerator [`Ops`] backend for `gpu_id`, never silently falling back to CPU.
///
/// Corresponds to Python `spacy.require_gpu(gpu_id)`.
///
/// # Errors
///
/// Returns [`SpacyError::Tensor`] when no compiled accelerator feature or runtime
/// hardware device is available, or when `gpu_id` is out of range.
///
/// # Differences from Upstream
///
/// Returns `Result<Arc<dyn Ops>>` rather than mutating global Thinc ops state.
///
/// # Examples
///
/// ```rust,no_run
/// use spacy_tensor::require_gpu;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let ops = require_gpu(0)?;
/// assert!(ops.is_accelerated());
/// # Ok(())
/// # }
/// ```
pub fn require_gpu(gpu_id: usize) -> Result<Arc<dyn Ops>> {
    if is_cuda_available() {
        return create_cuda_ops(gpu_id);
    }
    if is_apple_accelerate_available() {
        if gpu_id == 0 {
            return create_apple_ops();
        }
        return Err(SpacyError::Tensor(format!(
            "Apple Accelerate backend only supports gpu_id 0, got {gpu_id}"
        )));
    }

    let cuda_enabled = cfg!(feature = "cuda");
    let apple_enabled = cfg!(feature = "apple-accelerate");
    if !cuda_enabled && !apple_enabled {
        Err(SpacyError::Tensor(format!(
            "GPU backend requested (gpu_id={gpu_id}), but no accelerator Cargo feature ('cuda' or 'apple-accelerate') is enabled"
        )))
    } else if cuda_enabled && apple_enabled {
        Err(SpacyError::Tensor(format!(
            "GPU backend requested (gpu_id={gpu_id}), but no CUDA driver/device was detected and Apple Accelerate is unavailable on this platform"
        )))
    } else if cuda_enabled {
        Err(SpacyError::Tensor(format!(
            "CUDA backend requested (gpu_id={gpu_id}), but no CUDA driver/cuBLAS library or GPU device was detected"
        )))
    } else {
        Err(SpacyError::Tensor(format!(
            "Apple Accelerate backend requested (gpu_id={gpu_id}), but Apple Accelerate is only supported on macOS"
        )))
    }
}

/// Constructs a deterministic pure-Rust CPU [`Ops`] backend.
///
/// Corresponds to Python `spacy.require_cpu()`.
///
/// # Differences from Upstream
///
/// Returns an `Arc<dyn Ops>` handle for explicit injection into pipelines and models.
///
/// # Examples
///
/// ```rust
/// use spacy_tensor::{BackendKind, require_cpu};
///
/// let ops = require_cpu();
/// assert_eq!(ops.backend_kind(), BackendKind::Cpu);
/// ```
#[must_use]
pub fn require_cpu() -> Arc<dyn Ops> {
    default_cpu_ops()
}

pub(crate) fn validate_gemm_shapes(
    x: &Floats2d,
    y: &Floats2d,
    out: &Floats2d,
    trans1: bool,
    trans2: bool,
) -> Result<(usize, usize, usize)> {
    let (m, k1) = if trans1 {
        (x.ncols(), x.nrows())
    } else {
        (x.nrows(), x.ncols())
    };
    let (k2, n) = if trans2 {
        (y.ncols(), y.nrows())
    } else {
        (y.nrows(), y.ncols())
    };
    if k1 != k2 {
        return Err(SpacyError::Tensor(format!(
            "gemm inner dimension mismatch: op(x) is ({m}, {k1}) and op(y) is ({k2}, {n})"
        )));
    }
    if out.shape() != [m, n] {
        return Err(SpacyError::Tensor(format!(
            "gemm output shape {:?} does not match expected ({m}, {n})",
            out.shape()
        )));
    }
    Ok((m, k1, n))
}

fn gemm_deterministic_into(
    x: &Floats2d,
    y: &Floats2d,
    out: &mut Floats2d,
    trans1: bool,
    trans2: bool,
    dims: (usize, usize, usize),
) -> Result<()> {
    let (m, k, n) = dims;
    let xs = x.as_slice()?;
    let ys = y.as_slice()?;
    let x_cols = x.ncols();
    let y_cols = y.ncols();
    let out_slice = out.as_mut_slice()?;

    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f32;
            for p in 0..k {
                let a = if trans1 {
                    xs[p * x_cols + i]
                } else {
                    xs[i * x_cols + p]
                };
                let b = if trans2 {
                    ys[j * y_cols + p]
                } else {
                    ys[p * y_cols + j]
                };
                acc += a * b;
            }
            out_slice[i * n + j] = acc;
        }
    }
    Ok(())
}

fn gemm_faer_into(
    x: &Floats2d,
    y: &Floats2d,
    out: &mut Floats2d,
    trans1: bool,
    trans2: bool,
    dims: (usize, usize, usize),
) -> Result<()> {
    let (m, k, n) = dims;
    let xs = x.as_slice()?;
    let ys = y.as_slice()?;
    let out_slice = out.as_mut_slice()?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        out_slice.fill(0.0);
        return Ok(());
    }

    let lhs_base = MatRef::from_row_major_slice(xs, x.nrows(), x.ncols());
    let rhs_base = MatRef::from_row_major_slice(ys, y.nrows(), y.ncols());
    let dst = MatMut::from_row_major_slice_mut(out_slice, m, n);

    match (trans1, trans2) {
        (false, false) => faer_matmul(dst, Accum::Replace, lhs_base, rhs_base, 1.0_f32, Par::Seq),
        (true, false) => faer_matmul(
            dst,
            Accum::Replace,
            lhs_base.transpose(),
            rhs_base,
            1.0_f32,
            Par::Seq,
        ),
        (false, true) => faer_matmul(
            dst,
            Accum::Replace,
            lhs_base,
            rhs_base.transpose(),
            1.0_f32,
            Par::Seq,
        ),
        (true, true) => faer_matmul(
            dst,
            Accum::Replace,
            lhs_base.transpose(),
            rhs_base.transpose(),
            1.0_f32,
            Par::Seq,
        ),
    }
    Ok(())
}

impl Ops for CpuOps {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn device(&self) -> DeviceId {
        DeviceId::Cpu
    }

    fn gemm_into(
        &self,
        x: &Floats2d,
        y: &Floats2d,
        out: &mut Floats2d,
        trans1: bool,
        trans2: bool,
    ) -> Result<()> {
        ensure_host_device("gemm_into", x.device())?;
        ensure_host_device("gemm_into", y.device())?;
        ensure_host_device("gemm_into", out.device())?;
        let dims = validate_gemm_shapes(x, y, out, trans1, trans2)?;
        if self.deterministic {
            gemm_deterministic_into(x, y, out, trans1, trans2, dims)
        } else {
            gemm_faer_into(x, y, out, trans1, trans2, dims)
        }
    }
}

/// Deterministic helper comparing `f32` scores descending with index tie-breaking.
#[allow(dead_code)]
pub(crate) fn cmp_score_desc(a: f32, b: f32) -> Ordering {
    b.total_cmp(&a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn ops_is_object_safe_and_send_sync() {
        assert_send_sync::<CpuOps>();
        assert_send_sync::<Arc<dyn Ops>>();
        let ops: Arc<dyn Ops> = default_cpu_ops();
        assert_eq!(ops.backend_kind(), BackendKind::Cpu);
        assert_eq!(ops.device(), DeviceId::Cpu);
        assert!(!ops.is_accelerated());
    }

    #[test]
    fn gemm_supports_all_transpose_combinations_and_empty_shapes() {
        let fast = CpuOps::new();
        let det = CpuOps::deterministic();

        let a = Floats2d::from_vec(
            3,
            4,
            vec![
                1.0, 2.0, -1.5, 0.5, -0.5, 3.0, 2.0, -1.0, 0.25, -1.25, 0.75, 4.0,
            ],
        )
        .unwrap();
        let b =
            Floats2d::from_vec(4, 2, vec![0.5, -1.0, 2.0, 1.5, -0.25, 0.75, 1.25, -0.5]).unwrap();

        let c_fast = fast.gemm(&a, &b, false, false).unwrap();
        let c_det = det.gemm(&a, &b, false, false).unwrap();
        assert_eq!(
            c_fast.as_slice().unwrap(),
            &[5.5, 0.625, 4.0, 7.0, 2.4375, -3.5625]
        );
        assert_eq!(c_det.as_slice().unwrap(), c_fast.as_slice().unwrap());

        // trans1 = true: A^T @ A (4x4)
        let ata_fast = fast.gemm(&a, &a, true, false).unwrap();
        let ata_det = det.gemm(&a, &a, true, false).unwrap();
        assert_eq!(ata_fast.shape(), [4, 4]);
        assert_eq!(ata_fast.as_slice().unwrap(), ata_det.as_slice().unwrap());

        // trans2 = true: B @ B^T (4x4)
        let bbt_fast = fast.gemm(&b, &b, false, true).unwrap();
        let bbt_det = det.gemm(&b, &b, false, true).unwrap();
        assert_eq!(bbt_fast.shape(), [4, 4]);
        assert_eq!(bbt_fast.as_slice().unwrap(), bbt_det.as_slice().unwrap());

        // trans1 = true, trans2 = true: B^T @ A^T == (A @ B)^T (2x3)
        let btat_fast = fast.gemm(&b, &a, true, true).unwrap();
        let btat_det = det.gemm(&b, &a, true, true).unwrap();
        assert_eq!(btat_fast.shape(), [2, 3]);
        assert_eq!(
            btat_fast.as_slice().unwrap(),
            &[5.5, 4.0, 2.4375, 0.625, 7.0, -3.5625]
        );
        assert_eq!(btat_fast.as_slice().unwrap(), btat_det.as_slice().unwrap());

        // Zero inner dimension produces zeros; zero outer dimension produces empty matrix.
        let z1 = Floats2d::zeros(2, 0).unwrap();
        let z2 = Floats2d::zeros(0, 3).unwrap();
        let zout = fast.gemm(&z1, &z2, false, false).unwrap();
        assert_eq!(zout.shape(), [2, 3]);
        assert_eq!(zout.as_slice().unwrap(), &[0.0; 6]);

        // Shape mismatch rejected with SpacyError::Tensor.
        assert!(matches!(
            fast.gemm(&b, &a, false, false),
            Err(SpacyError::Tensor(_))
        ));
    }

    #[test]
    fn vector_normalization_cosine_similarity_and_topk_handle_zero_vectors() {
        let ops = CpuOps::new();
        let v =
            Floats2d::from_vec(3, 3, vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0, 2.0]).unwrap();
        let norms = ops.row_norms_l2(&v).unwrap();
        assert_eq!(norms.as_slice().unwrap(), &[5.0, 0.0, 3.0]);

        let norm_v = ops.normalize_rows_l2(&v).unwrap();
        assert_eq!(norm_v.row(1), Some(&[0.0, 0.0, 0.0][..]));
        assert!((norm_v.row(0).unwrap()[0] - 0.6).abs() < 1e-6);

        assert_eq!(
            ops.cosine_similarity(&[0.0, 0.0, 0.0], &[3.0, 4.0, 0.0])
                .unwrap(),
            0.0
        );
        assert!(
            (ops.cosine_similarity(&[3.0, 4.0, 0.0], &[-1.0, 2.0, 2.0])
                .unwrap()
                - (1.0 / 3.0))
                .abs()
                < 1e-6
        );

        let scores = Floats2d::from_vec(2, 3, vec![0.1, 0.9, 0.5, 0.8, 0.2, 0.8]).unwrap();
        assert_eq!(ops.argmax_rows(&scores).unwrap(), vec![1, 0]);
        let (idxs, vals) = ops.topk_rows(&scores, 2, true).unwrap();
        assert_eq!(idxs, vec![vec![1, 2], vec![0, 2]]);
        assert_eq!(vals, vec![vec![0.9, 0.5], vec![0.8, 0.8]]);
    }

    #[test]
    fn multithreaded_arc_dyn_ops_gemm_is_deterministic() {
        let ops: Arc<dyn Ops> = default_cpu_ops();
        let a = Arc::new(
            Floats2d::from_vec(4, 4, (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect()).unwrap(),
        );
        let expected = ops.gemm(&a, &a, false, true).unwrap();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let ops_c = Arc::clone(&ops);
                let a_c = Arc::clone(&a);
                thread::spawn(move || ops_c.gemm(&a_c, &a_c, false, true).unwrap())
            })
            .collect();

        for h in handles {
            assert_eq!(h.join().unwrap(), expected);
        }
    }

    #[test]
    fn tier1_accelerator_selection_defaults_and_host_transfers() {
        // DD:DQ-173 — Tier 1 unit checks for feature-independent detection, fallback, and transfers.
        let cpu = require_cpu();
        assert_eq!(cpu.backend_kind(), BackendKind::Cpu);
        assert_eq!(cpu.device(), DeviceId::Cpu);
        assert!(!cpu.is_accelerated());

        let m2 = Floats2d::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let v1 = Floats1d::from_vec(vec![5.0, 6.0]);
        assert!(m2.is_host());
        assert!(v1.is_host());
        assert_eq!(cpu.to_device_f32(&m2).unwrap(), m2);
        assert_eq!(cpu.to_host_f32(&m2).unwrap(), m2);
        assert_eq!(cpu.to_device_f32_1d(&v1).unwrap(), v1);
        assert_eq!(cpu.to_host_f32_1d(&v1).unwrap(), v1);

        #[cfg(not(feature = "cuda"))]
        {
            assert!(!is_cuda_available());
            assert_eq!(cuda_device_count(), 0);
            let err = create_cuda_ops(0).err().unwrap();
            assert!(matches!(err, SpacyError::Tensor(_)));
            assert!(err.to_string().contains("cuda"));
        }

        #[cfg(not(feature = "apple-accelerate"))]
        {
            assert!(!is_apple_accelerate_available());
            let err = create_apple_ops().err().unwrap();
            assert!(matches!(err, SpacyError::Tensor(_)));
            assert!(err.to_string().contains("apple-accelerate"));
        }

        #[cfg(not(any(feature = "cuda", feature = "apple-accelerate")))]
        {
            assert!(!is_gpu_available());
            let req_err = require_gpu(0).err().unwrap();
            assert!(matches!(req_err, SpacyError::Tensor(_)));
            assert!(req_err.to_string().contains("feature"));

            let pref = prefer_gpu(0);
            assert_eq!(pref.backend_kind(), BackendKind::Cpu);
            assert_eq!(pref.device(), DeviceId::Cpu);
            assert!(!pref.is_accelerated());
        }

        #[cfg(all(feature = "cuda", not(feature = "apple-accelerate")))]
        if !is_cuda_available() {
            assert!(!is_gpu_available());
            let err = require_gpu(0).err().unwrap();
            assert!(matches!(err, SpacyError::Tensor(_)));
            assert!(err.to_string().contains("CUDA"));
            let pref = prefer_gpu(0);
            assert_eq!(pref.backend_kind(), BackendKind::Cpu);
        }

        #[cfg(all(
            feature = "apple-accelerate",
            not(feature = "cuda"),
            not(target_os = "macos")
        ))]
        {
            assert!(!is_gpu_available());
            let err = require_gpu(0).err().unwrap();
            assert!(matches!(err, SpacyError::Tensor(_)));
            assert!(err.to_string().contains("macOS"));
            let pref = prefer_gpu(0);
            assert_eq!(pref.backend_kind(), BackendKind::Cpu);
        }

        #[cfg(all(
            feature = "cuda",
            feature = "apple-accelerate",
            not(target_os = "macos")
        ))]
        if !is_cuda_available() {
            assert!(!is_gpu_available());
            let err = require_gpu(0).err().unwrap();
            assert!(matches!(err, SpacyError::Tensor(_)));
            assert!(err.to_string().contains("CUDA"));
            assert!(err.to_string().contains("Apple Accelerate"));
            let pref = prefer_gpu(0);
            assert_eq!(pref.backend_kind(), BackendKind::Cpu);
        }
    }
}
