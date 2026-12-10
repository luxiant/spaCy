//! Object-safe linear algebra and vector operations backend (`Ops`) and pure safe Rust
//! CPU implementation (`CpuOps`) isolating `faer` behind crate-owned types (`DQ-116`, `DQ-117`).

use std::cmp::Ordering;
use std::sync::Arc;

use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use spacy_infra::error::{Result, SpacyError};

use crate::array::{DeviceId, Floats1d, Floats2d};

// DD:DQ-116 — Define object-safe Send+Sync Ops trait with explicit injection and no global mutable singleton.
// DD:DQ-117 — Isolate faer behind CpuOps::new() and provide fixed-order CpuOps::deterministic().
// DD:DQ-3 — Hide faer types and APIs completely behind crate-owned signatures.

/// Return type for [`Ops::topk_rows`]: per-row `(column_indices, scores)` vectors.
pub type TopKRows = (Vec<Vec<usize>>, Vec<Vec<f32>>);

/// Identifies the concrete execution backend behind an [`Ops`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Standard CPU backend (`CpuOps`).
    Cpu,
    /// Optional CUDA GPU backend (reserved for `ml-4`).
    Cuda,
    /// Optional Apple Accelerate backend (reserved for `ml-4`).
    AppleAccelerate,
}

/// Object-safe, thread-safe tensor and linear algebra backend contract (`DQ-116`).
///
/// Designed for explicit `&dyn Ops` or `Arc<dyn Ops>` injection without global mutable
/// backend singletons. Future phases (`ml-2`..`ml-4`) extend this trait incrementally with
/// neural network kernels carrying default CPU-compatible implementations.
pub trait Ops: Send + Sync {
    /// Return the backend kind identifier.
    fn backend_kind(&self) -> BackendKind;

    /// Return the compute device associated with this backend.
    fn device(&self) -> DeviceId;

    /// Transfer (or clone) a 2D `f32` matrix onto this backend's device.
    fn to_device_f32(&self, x: &Floats2d) -> Result<Floats2d> {
        Ok(x.clone())
    }

    /// Perform General Matrix Multiplication `op(x) @ op(y)` returning a newly allocated [`Floats2d`].
    fn gemm(&self, x: &Floats2d, y: &Floats2d, trans1: bool, trans2: bool) -> Result<Floats2d> {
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
        let norms = self.row_norms_l2(x)?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        let mut data = Vec::with_capacity(x.size());
        for (r, &norm) in norms.as_slice().iter().enumerate().take(nrows) {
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
}

/// Default CPU [`Ops`] backend supporting fast `faer` GEMM and a deterministic reference mode (`DQ-117`).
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

/// Construct a shared immutable default CPU [`Ops`] instance (`DQ-116`).
#[must_use]
pub fn default_cpu_ops() -> Arc<dyn Ops> {
    Arc::new(CpuOps::new())
}

fn validate_gemm_shapes(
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
) {
    let (m, k, n) = dims;
    let xs = x.as_slice();
    let ys = y.as_slice();
    let x_cols = x.ncols();
    let y_cols = y.ncols();
    let out_slice = out.as_mut_slice();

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
}

fn gemm_faer_into(
    x: &Floats2d,
    y: &Floats2d,
    out: &mut Floats2d,
    trans1: bool,
    trans2: bool,
    dims: (usize, usize, usize),
) {
    let (m, k, n) = dims;
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.as_mut_slice().fill(0.0);
        return;
    }

    let lhs_base = MatRef::from_row_major_slice(x.as_slice(), x.nrows(), x.ncols());
    let rhs_base = MatRef::from_row_major_slice(y.as_slice(), y.nrows(), y.ncols());
    let dst = MatMut::from_row_major_slice_mut(out.as_mut_slice(), m, n);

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
        let dims = validate_gemm_shapes(x, y, out, trans1, trans2)?;
        if self.deterministic {
            gemm_deterministic_into(x, y, out, trans1, trans2, dims);
        } else {
            gemm_faer_into(x, y, out, trans1, trans2, dims);
        }
        Ok(())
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
        assert_eq!(c_fast.as_slice(), &[5.5, 0.625, 4.0, 7.0, 2.4375, -3.5625]);
        assert_eq!(c_det.as_slice(), c_fast.as_slice());

        // trans1 = true: A^T @ A (4x4)
        let ata_fast = fast.gemm(&a, &a, true, false).unwrap();
        let ata_det = det.gemm(&a, &a, true, false).unwrap();
        assert_eq!(ata_fast.shape(), [4, 4]);
        assert_eq!(ata_fast.as_slice(), ata_det.as_slice());

        // trans2 = true: B @ B^T (4x4)
        let bbt_fast = fast.gemm(&b, &b, false, true).unwrap();
        let bbt_det = det.gemm(&b, &b, false, true).unwrap();
        assert_eq!(bbt_fast.shape(), [4, 4]);
        assert_eq!(bbt_fast.as_slice(), bbt_det.as_slice());

        // trans1 = true, trans2 = true: B^T @ A^T == (A @ B)^T (2x3)
        let btat_fast = fast.gemm(&b, &a, true, true).unwrap();
        let btat_det = det.gemm(&b, &a, true, true).unwrap();
        assert_eq!(btat_fast.shape(), [2, 3]);
        assert_eq!(
            btat_fast.as_slice(),
            &[5.5, 4.0, 2.4375, 0.625, 7.0, -3.5625]
        );
        assert_eq!(btat_fast.as_slice(), btat_det.as_slice());

        // Zero inner dimension produces zeros; zero outer dimension produces empty matrix.
        let z1 = Floats2d::zeros(2, 0).unwrap();
        let z2 = Floats2d::zeros(0, 3).unwrap();
        let zout = fast.gemm(&z1, &z2, false, false).unwrap();
        assert_eq!(zout.shape(), [2, 3]);
        assert_eq!(zout.as_slice(), &[0.0; 6]);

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
        assert_eq!(norms.as_slice(), &[5.0, 0.0, 3.0]);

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
}
