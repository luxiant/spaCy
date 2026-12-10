//! Two-tier numerical parity verification harness (`DQ-118`).
//!
//! Implements NumPy `allclose` semantics (`|a - b| <= atol + rtol * |b|`) with strict
//! rejection of `NaN` and unexpected `Inf` values, shared across `CpuOps` cross-checks,
//! offline golden vector verification, and subsequent ML/accelerator phases.

use spacy_infra::error::{Result, SpacyError};

// DD:DQ-118 — Provide allclose numerical parity harness rejecting NaN and Inf for two-tier verification.

/// Absolute and relative tolerance parameters matching `numpy.allclose`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatTolerance {
    /// Absolute tolerance (`atol >= 0.0`).
    pub atol: f32,
    /// Relative tolerance (`rtol >= 0.0`).
    pub rtol: f32,
}

impl FloatTolerance {
    /// Construct a tolerance pair, validating that both values are finite and non-negative.
    pub fn new(atol: f32, rtol: f32) -> Result<Self> {
        if !atol.is_finite() || atol < 0.0 || !rtol.is_finite() || rtol < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "FloatTolerance requires finite non-negative atol/rtol, got atol={atol}, rtol={rtol}"
            )));
        }
        Ok(Self { atol, rtol })
    }

    /// Strict tolerance suitable for near-exact scalar or small matrix comparisons.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            atol: 1e-6,
            rtol: 1e-5,
        }
    }

    /// Standard BLAS `f32` tolerance allowing SIMD/FMA accumulation rounding differences.
    #[must_use]
    pub const fn blas_f32() -> Self {
        Self {
            atol: 1e-5,
            rtol: 1e-4,
        }
    }
}

impl Default for FloatTolerance {
    fn default() -> Self {
        Self::blas_f32()
    }
}

/// Summary of elementwise numerical comparison between `actual` and `expected`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityReport {
    /// Number of compared elements.
    pub len: usize,
    /// Whether every element satisfied `|a - b| <= atol + rtol * |b|` with zero non-finite values.
    pub passed: bool,
    /// Maximum absolute difference across all finite pairs.
    pub max_abs_diff: f32,
    /// Maximum relative difference `|a - b| / |b|` across finite pairs (with `|a - b|` when `b == 0`).
    pub max_rel_diff: f32,
    /// Total count of elements violating tolerance or containing `NaN`/`Inf`.
    pub mismatch_count: usize,
    /// First element index that failed comparison, if any.
    pub first_mismatch_index: Option<usize>,
    /// `true` if any `NaN` or `Inf` appeared in `actual` or `expected`.
    pub has_non_finite: bool,
}

/// Compare `actual` and `expected` slices under `tol`, strictly failing on any `NaN` or `Inf`.
pub fn compare_f32_slices(
    actual: &[f32],
    expected: &[f32],
    tol: FloatTolerance,
) -> Result<ParityReport> {
    if actual.len() != expected.len() {
        return Err(SpacyError::Tensor(format!(
            "parity slice length mismatch: actual has {} elements, expected has {}",
            actual.len(),
            expected.len()
        )));
    }
    if !tol.atol.is_finite() || tol.atol < 0.0 || !tol.rtol.is_finite() || tol.rtol < 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "invalid FloatTolerance: atol={}, rtol={}",
            tol.atol, tol.rtol
        )));
    }

    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut mismatch_count = 0usize;
    let mut first_mismatch_index = None;
    let mut has_non_finite = false;

    for (idx, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            has_non_finite = true;
            mismatch_count += 1;
            if first_mismatch_index.is_none() {
                first_mismatch_index = Some(idx);
            }
            continue;
        }

        let abs_diff = (a - b).abs();
        let rel_diff = if b == 0.0 {
            abs_diff
        } else {
            abs_diff / b.abs()
        };
        if abs_diff > max_abs {
            max_abs = abs_diff;
        }
        if rel_diff > max_rel {
            max_rel = rel_diff;
        }

        let limit = tol.atol + tol.rtol * b.abs();
        if abs_diff > limit {
            mismatch_count += 1;
            if first_mismatch_index.is_none() {
                first_mismatch_index = Some(idx);
            }
        }
    }

    Ok(ParityReport {
        len: actual.len(),
        passed: mismatch_count == 0 && !has_non_finite,
        max_abs_diff: max_abs,
        max_rel_diff: max_rel,
        mismatch_count,
        first_mismatch_index,
        has_non_finite,
    })
}

/// Return `true` when `actual` and `expected` satisfy `allclose` under `tol` with no `NaN`/`Inf`.
pub fn allclose_f32(actual: &[f32], expected: &[f32], tol: FloatTolerance) -> Result<bool> {
    Ok(compare_f32_slices(actual, expected, tol)?.passed)
}

/// Return the maximum absolute difference between `actual` and `expected`, rejecting `NaN`/`Inf`.
pub fn max_abs_diff_f32(actual: &[f32], expected: &[f32]) -> Result<f32> {
    let report = compare_f32_slices(actual, expected, FloatTolerance::strict())?;
    if report.has_non_finite {
        return Err(SpacyError::Tensor(String::from(
            "non-finite value (NaN or Inf) encountered in max_abs_diff_f32",
        )));
    }
    Ok(report.max_abs_diff)
}

/// Return the maximum relative difference between `actual` and `expected`, rejecting `NaN`/`Inf`.
pub fn max_rel_diff_f32(actual: &[f32], expected: &[f32]) -> Result<f32> {
    let report = compare_f32_slices(actual, expected, FloatTolerance::strict())?;
    if report.has_non_finite {
        return Err(SpacyError::Tensor(String::from(
            "non-finite value (NaN or Inf) encountered in max_rel_diff_f32",
        )));
    }
    Ok(report.max_rel_diff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Floats2d;
    use crate::ops::{CpuOps, Ops};

    #[test]
    fn parity_blocks_nan_and_inf_strictly() {
        let rep_nan =
            compare_f32_slices(&[f32::NAN], &[f32::NAN], FloatTolerance::default()).unwrap();
        assert!(!rep_nan.passed);
        assert!(rep_nan.has_non_finite);
        assert_eq!(rep_nan.first_mismatch_index, Some(0));

        let rep_inf = compare_f32_slices(
            &[f32::INFINITY],
            &[f32::INFINITY],
            FloatTolerance::default(),
        )
        .unwrap();
        assert!(!rep_inf.passed);
        assert!(rep_inf.has_non_finite);

        assert!(max_abs_diff_f32(&[1.0, f32::NAN], &[1.0, 1.0]).is_err());
        assert!(max_rel_diff_f32(&[f32::NEG_INFINITY], &[0.0]).is_err());
    }

    #[test]
    fn two_tier_cpuops_fast_vs_deterministic_and_numpy_golden_vectors() {
        let fast = CpuOps::new();
        let det = CpuOps::deterministic();

        // Tier 1: cross-validate faer CpuOps::new() against CpuOps::deterministic() on 32x64 @ 64x48.
        let m = 32usize;
        let k = 64usize;
        let n = 48usize;
        let x_data: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.05)
            .collect();
        let y_data: Vec<f32> = (0..(k * n))
            .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.05)
            .collect();
        let x = Floats2d::from_vec(m, k, x_data).unwrap();
        let y = Floats2d::from_vec(k, n, y_data).unwrap();

        let fast_out = fast.gemm(&x, &y, false, false).unwrap();
        let det_out = det.gemm(&x, &y, false, false).unwrap();
        let rep = compare_f32_slices(
            fast_out.as_slice(),
            det_out.as_slice(),
            FloatTolerance::blas_f32(),
        )
        .unwrap();
        assert!(rep.passed, "fast vs deterministic mismatch: {rep:?}");
        assert!(rep.max_abs_diff <= 1e-4);

        // Tier 2: compare against offline NumPy 2.4.4 golden outputs.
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
        let golden_ab: &[f32] = &[5.5, 0.625, 4.0, 7.0, 2.4375, -3.5625];
        let golden_ata: &[f32] = &[
            1.3125, 0.1875, -2.3125, 2.0, 0.1875, 14.5625, 2.0625, -7.0, -2.3125, 2.0625, 6.8125,
            0.25, 2.0, -7.0, 0.25, 17.25,
        ];
        let golden_bbt: &[f32] = &[
            1.25, -0.5, -0.875, 1.125, -0.5, 6.25, 0.625, 1.75, -0.875, 0.625, 0.625, -0.6875,
            1.125, 1.75, -0.6875, 1.8125,
        ];

        assert!(
            allclose_f32(
                fast.gemm(&a, &b, false, false).unwrap().as_slice(),
                golden_ab,
                FloatTolerance::strict()
            )
            .unwrap()
        );
        assert!(
            allclose_f32(
                fast.gemm(&a, &a, true, false).unwrap().as_slice(),
                golden_ata,
                FloatTolerance::strict()
            )
            .unwrap()
        );
        assert!(
            allclose_f32(
                fast.gemm(&b, &b, false, true).unwrap().as_slice(),
                golden_bbt,
                FloatTolerance::strict()
            )
            .unwrap()
        );

        let v =
            Floats2d::from_vec(3, 3, vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0, 2.0]).unwrap();
        let golden_v_norm: &[f32] = &[
            0.6,
            0.8,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.333_333_34,
            0.666_666_7,
            0.666_666_7,
        ];
        assert!(
            allclose_f32(
                fast.normalize_rows_l2(&v).unwrap().as_slice(),
                golden_v_norm,
                FloatTolerance::strict()
            )
            .unwrap()
        );
    }
}
