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
            fast_out.as_slice().unwrap(),
            det_out.as_slice().unwrap(),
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
                fast.gemm(&a, &b, false, false).unwrap().as_slice().unwrap(),
                golden_ab,
                FloatTolerance::strict()
            )
            .unwrap()
        );
        assert!(
            allclose_f32(
                fast.gemm(&a, &a, true, false).unwrap().as_slice().unwrap(),
                golden_ata,
                FloatTolerance::strict()
            )
            .unwrap()
        );
        assert!(
            allclose_f32(
                fast.gemm(&b, &b, false, true).unwrap().as_slice().unwrap(),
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
                fast.normalize_rows_l2(&v).unwrap().as_slice().unwrap(),
                golden_v_norm,
                FloatTolerance::strict()
            )
            .unwrap()
        );
    }

    #[test]
    fn tier1_ops_neural_kernels_python_numpy_golden_and_fast_vs_deterministic() {
        use crate::array::{Floats1d, Floats3d, Ints2d};
        use crate::ops::{LAYERNORM_DEFAULT_EPS, MISH_DEFAULT_THRESHOLD};

        let fast = CpuOps::new();
        let det = CpuOps::deterministic();
        let strict = FloatTolerance::strict();
        let norm_tol = FloatTolerance::new(1e-4, 1e-4).unwrap();

        // 1. relu + backprop_relu
        let relu_x =
            Floats2d::from_vec(2, 4, vec![-3.5, 0.0, 2.25, -0.001, 4.0, -1.2, 0.5, 0.0]).unwrap();
        let relu_dy =
            Floats2d::from_vec(2, 4, vec![1.0, -2.0, 0.5, 3.0, -0.25, 1.5, 2.0, -1.0]).unwrap();
        let relu_y_g = [0.0_f32, 0.0, 2.25, 0.0, 4.0, 0.0, 0.5, 0.0];
        let relu_dx_g = [0.0_f32, 0.0, 0.5, 0.0, -0.25, 0.0, 2.0, 0.0];
        for ops in [&fast as &dyn Ops, &det as &dyn Ops] {
            let y = ops.relu(&relu_x).unwrap();
            let dx = ops.backprop_relu(&relu_dy, &relu_x).unwrap();
            assert!(allclose_f32(y.as_slice().unwrap(), &relu_y_g, strict).unwrap());
            assert!(allclose_f32(dx.as_slice().unwrap(), &relu_dx_g, strict).unwrap());
        }

        // 2. mish + backprop_mish (threshold = 20.0, extreme +/- 25.0)
        let mish_x =
            Floats2d::from_vec(2, 4, vec![-25.0, -2.0, -0.5, 0.0, 0.5, 2.0, 19.5, 25.0]).unwrap();
        let mish_dy =
            Floats2d::from_vec(2, 4, vec![0.3, -0.7, 1.2, 0.5, -0.4, 0.8, 1.1, -0.6]).unwrap();
        let mish_y_g = [
            -3.471_986_e-10_f32,
            -2.525_015_e-1,
            -2.207_437_8e-1,
            0.0,
            3.752_452_e-1,
            1.943_959,
            19.5,
            25.0,
        ];
        let mish_dx_g = [
            -9.999_32e-11_f32,
            7.584_856_5e-2,
            3.474_128_2e-1,
            3e-1,
            -3.545_697_6e-1,
            8.554_544e-1,
            1.1,
            -0.6,
        ];
        let my_f = fast.mish(&mish_x, MISH_DEFAULT_THRESHOLD).unwrap();
        let my_d = det.mish(&mish_x, MISH_DEFAULT_THRESHOLD).unwrap();
        assert!(allclose_f32(my_f.as_slice().unwrap(), &mish_y_g, norm_tol).unwrap());
        assert!(allclose_f32(my_f.as_slice().unwrap(), my_d.as_slice().unwrap(), strict).unwrap());
        let mdx = fast
            .backprop_mish(&mish_dy, &mish_x, MISH_DEFAULT_THRESHOLD)
            .unwrap();
        assert!(allclose_f32(mdx.as_slice().unwrap(), &mish_dx_g, norm_tol).unwrap());

        // 3. sigmoid + backprop_sigmoid (clip [-20, 20])
        let sig_x =
            Floats2d::from_vec(2, 4, vec![-30.0, -2.0, 0.0, 2.0, 30.0, -0.5, 0.75, -1.25]).unwrap();
        let sig_dy =
            Floats2d::from_vec(2, 4, vec![1.0, 0.5, -1.0, 0.25, -0.5, 2.0, -0.75, 1.5]).unwrap();
        let sig_y_g = [
            2.061_153_5e-9_f32,
            1.192_029_3e-1,
            0.5,
            8.807_97e-1,
            1.0,
            3.775_406_8e-1,
            6.791_787e-1,
            2.227_001_3e-1,
        ];
        let sig_dx_g = [
            2.061_153_5e-9_f32,
            5.249_68e-2,
            -0.25,
            2.624_840_7e-2,
            0.0,
            4.700_074_2e-1,
            -1.634_212_4e-1,
            2.596_571_7e-1,
        ];
        let sy = fast.sigmoid(&sig_x).unwrap();
        let sdx = fast.backprop_sigmoid(&sig_dy, &sy).unwrap();
        assert!(allclose_f32(sy.as_slice().unwrap(), &sig_y_g, norm_tol).unwrap());
        assert!(allclose_f32(sdx.as_slice().unwrap(), &sig_dx_g, norm_tol).unwrap());

        // 4. softmax + backprop_softmax (T = 1.0 and T = 0.5)
        let sm_x = Floats2d::from_vec(2, 3, vec![100.0, 101.0, 99.5, -3.0, 0.0, 2.5]).unwrap();
        let sm_dy = Floats2d::from_vec(2, 3, vec![0.2, -0.5, 0.8, 1.0, 0.0, -0.4]).unwrap();
        let sm_y_t1_g = [
            2.312_239e-1_f32,
            6.285_317_5e-1,
            1.402_443_8e-1,
            3.762_546_2e-3,
            7.557_277e-2,
            9.206_647e-1,
        ];
        let sm_dx_t1_g = [
            8.227_538e-2_f32,
            -2.163_245_2e-1,
            1.340_491_8e-1,
            5.134_007e-3,
            2.754_652_7e-2,
            -3.268_051_5e-2,
        ];
        let sm_y_t05_g = [
            1.141_952e-1_f32,
            8.437_947e-1,
            4.201_006_5e-2,
            1.658_964_5e-5,
            6.692_739_7e-3,
            9.932_906_6e-1,
        ];
        let sm_dx_t05_g = [
            1.291_434e-1_f32,
            -2.270_647_1e-1,
            9.792_129e-2,
            4.636_141_2e-5,
            5.318_046_5e-3,
            -5.364_422_7e-3,
        ];
        let sy1 = fast.softmax(&sm_x, 1.0).unwrap();
        let sdx1 = fast.backprop_softmax(&sy1, &sm_dy, 1.0).unwrap();
        assert!(allclose_f32(sy1.as_slice().unwrap(), &sm_y_t1_g, norm_tol).unwrap());
        assert!(allclose_f32(sdx1.as_slice().unwrap(), &sm_dx_t1_g, norm_tol).unwrap());
        let sy05 = fast.softmax(&sm_x, 0.5).unwrap();
        let sdx05 = fast.backprop_softmax(&sy05, &sm_dy, 0.5).unwrap();
        assert!(allclose_f32(sy05.as_slice().unwrap(), &sm_y_t05_g, norm_tol).unwrap());
        assert!(allclose_f32(sdx05.as_slice().unwrap(), &sm_dx_t05_g, norm_tol).unwrap());

        // 5. maxout + backprop_maxout (B=2, O=3, P=3)
        let mo_x = Floats3d::from_vec(
            2,
            3,
            3,
            vec![
                1.0, 3.0, 2.0, -1.0, -0.5, -2.0, 0.0, 0.0, 0.0, 5.0, 4.0, 5.0, 0.2, 0.9, 0.8, -3.0,
                -4.0, -1.0,
            ],
        )
        .unwrap();
        let mo_dy = Floats2d::from_vec(2, 3, vec![1.5, -2.0, 0.7, -0.4, 3.0, 1.1]).unwrap();
        let (mo_y, mo_which) = fast.maxout(&mo_x).unwrap();
        assert!(
            allclose_f32(
                mo_y.as_slice().unwrap(),
                &[3.0, -0.5, 0.0, 5.0, 0.9, -1.0],
                strict
            )
            .unwrap()
        );
        assert_eq!(mo_which.as_slice().unwrap(), &[1, 1, 0, 0, 1, 2]);
        let mo_dx = fast.backprop_maxout(&mo_dy, &mo_which, 3).unwrap();
        let mo_dx_g = [
            0.0_f32, 1.5, 0.0, 0.0, -2.0, 0.0, 0.7, 0.0, 0.0, -0.4, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0,
            0.0, 1.1,
        ];
        assert!(allclose_f32(mo_dx.as_slice().unwrap(), &mo_dx_g, strict).unwrap());

        // 6. layernorm + backprop_layernorm (eps = 1e-8, including constant row)
        let ln_x = Floats2d::from_vec(
            3,
            4,
            vec![1.0, 2.0, 3.0, 4.0, -2.0, 0.5, 1.5, 4.0, 3.0, 3.0, 3.0, 3.0],
        )
        .unwrap();
        let ln_g = Floats1d::from_vec(vec![1.2, 0.8, 1.5, 0.5]);
        let ln_b = Floats1d::from_vec(vec![0.1, -0.2, 0.3, -0.4]);
        let ln_dy = Floats2d::from_vec(
            3,
            4,
            vec![
                0.5, -1.0, 2.0, 0.25, 1.0, 0.5, -0.5, -1.5, 0.1, 0.2, 0.3, 0.4,
            ],
        )
        .unwrap();
        let ln_y_g = [
            -1.509_969_f32,
            -5.577_709e-1,
            9.708_204e-1,
            2.708_203_8e-1,
            -1.573_966,
            -3.859_962_2e-1,
            6.487_429e-1,
            2.974_858_3e-1,
            0.1,
            -0.2,
            0.3,
            -0.4,
        ];
        let ln_dx_g = [
            2.012_461_3e-1_f32,
            -1.263_378_4,
            1.923_018_5,
            -8.608_861_6e-1,
            6.189_402e-2,
            9.362_647e-2,
            -2.796_227e-1,
            1.241_022_1e-1,
            -1125.0,
            -725.000_06,
            2175.0,
            -325.000_06,
        ];
        let ln_dg_g = [-2.065_792_f32, 3.309_659_7e-1, 7.781_795e-1, -1.757_047_3];
        let ln_db_g = [1.6_f32, -0.3, 1.8, -0.85];
        let ln_y = fast
            .layernorm(&ln_x, &ln_g, &ln_b, LAYERNORM_DEFAULT_EPS)
            .unwrap();
        let (ln_dx, ln_dg, ln_db) = fast
            .backprop_layernorm(&ln_dy, &ln_x, &ln_g, LAYERNORM_DEFAULT_EPS)
            .unwrap();
        assert!(allclose_f32(ln_y.as_slice().unwrap(), &ln_y_g, norm_tol).unwrap());
        assert!(
            allclose_f32(
                ln_dx.as_slice().unwrap(),
                &ln_dx_g,
                FloatTolerance::new(1e-2, 1e-4).unwrap()
            )
            .unwrap()
        );
        assert!(allclose_f32(ln_dg.as_slice().unwrap(), &ln_dg_g, norm_tol).unwrap());
        assert!(allclose_f32(ln_db.as_slice().unwrap(), &ln_db_g, norm_tol).unwrap());

        // 7. seq2col + backprop_seq2col (T=4, W=2, nW=1)
        let s2c_x = Floats2d::from_vec(4, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let s2c_dy = Floats2d::from_vec(4, 6, (1..=24).map(|i| i as f32 * 0.1).collect()).unwrap();
        let s2c_y_g = [
            0.0_f32, 0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 3.0, 4.0, 5.0, 6.0,
            7.0, 8.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0,
        ];
        let s2c_dx_g = [1.0_f32, 1.2, 2.7, 3.0, 4.5, 4.8, 3.8, 4.0];
        let s2c_y = fast.seq2col(&s2c_x, 1, None).unwrap();
        let s2c_dx = fast.backprop_seq2col(&s2c_dy, 1, None).unwrap();
        assert!(allclose_f32(s2c_y.as_slice().unwrap(), &s2c_y_g, strict).unwrap());
        assert!(allclose_f32(s2c_dx.as_slice().unwrap(), &s2c_dx_g, norm_tol).unwrap());

        // 8. Ragged reductions (lengths = [2, 0, 3, 1], width = 2)
        let red_data = Floats2d::from_vec(
            6,
            2,
            vec![
                1.0, -2.0, 3.0, 4.0, -1.0, 5.0, 2.0, -3.0, 0.5, 5.0, 7.0, -1.0,
            ],
        )
        .unwrap();
        let red_lens = [2_i32, 0, 3, 1];
        assert!(
            allclose_f32(
                fast.reduce_sum(&red_data, &red_lens)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[4.0, 2.0, 0.0, 0.0, 1.5, 7.0, 7.0, -1.0],
                strict
            )
            .unwrap()
        );
        assert!(
            allclose_f32(
                fast.reduce_mean(&red_data, &red_lens)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[2.0, 1.0, 0.0, 0.0, 0.5, 7.0 / 3.0, 7.0, -1.0],
                norm_tol
            )
            .unwrap()
        );
        let (rmax, rmax_which) = fast.reduce_max(&red_data, &red_lens).unwrap();
        assert!(
            allclose_f32(
                rmax.as_slice().unwrap(),
                &[3.0, 4.0, 0.0, 0.0, 2.0, 5.0, 7.0, -1.0],
                strict
            )
            .unwrap()
        );
        let (rfirst, rfirst_idx) = fast.reduce_first(&red_data, &red_lens).unwrap();
        assert!(
            allclose_f32(
                rfirst.as_slice().unwrap(),
                &[1.0, -2.0, 0.0, 0.0, -1.0, 5.0, 7.0, -1.0],
                strict
            )
            .unwrap()
        );
        let (rlast, rlast_idx) = fast.reduce_last(&red_data, &red_lens).unwrap();
        assert!(
            allclose_f32(
                rlast.as_slice().unwrap(),
                &[3.0, 4.0, 0.0, 0.0, 0.5, 5.0, 7.0, -1.0],
                strict
            )
            .unwrap()
        );
        // Backprop shapes & zero-length safety
        let rdy =
            Floats2d::from_vec(4, 2, vec![1.0, 2.0, 9.0, 9.0, -0.5, 1.5, 0.25, -0.75]).unwrap();
        assert_eq!(
            fast.backprop_reduce_sum(&rdy, &red_lens).unwrap().shape(),
            [6, 2]
        );
        assert_eq!(
            fast.backprop_reduce_mean(&rdy, &red_lens).unwrap().shape(),
            [6, 2]
        );
        assert_eq!(
            fast.backprop_reduce_max(&rdy, &rmax_which, &red_lens)
                .unwrap()
                .shape(),
            [6, 2]
        );
        assert_eq!(
            fast.backprop_reduce_first(&rdy, rfirst_idx.as_slice().unwrap())
                .unwrap()
                .shape(),
            [6, 2]
        );
        assert_eq!(
            fast.backprop_reduce_last(&rdy, rlast_idx.as_slice().unwrap())
                .unwrap()
                .shape(),
            [6, 2]
        );

        // 9. pad/unpad (list2padded / padded2list) + gather_add / scatter_add
        let seqs = vec![
            Floats2d::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Floats2d::from_vec(1, 2, vec![5.0, 6.0]).unwrap(),
            Floats2d::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let padded = fast.list2padded(&seqs).unwrap();
        let unpadded = fast.padded2list(&padded).unwrap();
        assert_eq!(unpadded, seqs);

        let table = Floats2d::from_vec(4, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let keys = Ints2d::from_vec(2, 2, vec![0, 2, 1, 3]).unwrap();
        let gathered = fast.gather_add(&table, &keys).unwrap();
        assert_eq!(gathered.as_slice().unwrap(), &[6.0, 8.0, 10.0, 12.0]);
        let mut grad_table = Floats2d::zeros(4, 2).unwrap();
        fast.scatter_add(&mut grad_table, &[0, 2], &gathered)
            .unwrap();
        assert_eq!(
            grad_table.as_slice().unwrap(),
            &[6.0, 8.0, 0.0, 0.0, 10.0, 12.0, 0.0, 0.0]
        );
    }

    #[test]
    fn tier1_ops_transition_kernels_parity_and_validation() {
        use crate::array::Ints2d;

        let fast = CpuOps::new();
        let det = CpuOps::deterministic();
        let strict = FloatTolerance::strict();

        // n_tokens = 3 (+1 padding row = 4 rows), n_feats = 3, out_width = 2 => cached shape (4, 6)
        let cached = Floats2d::from_vec(
            4,
            6,
            vec![
                // row 0: pad for f=0,1,2
                0.1, 0.2, 0.3, 0.4, 0.5, 0.6, // row 1: token 0
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, // row 2: token 1
                -1.0, 0.5, 2.0, -0.5, 0.25, 1.25, // row 3: token 2
                0.5, -1.5, -2.0, 3.0, 4.0, -2.5,
            ],
        )
        .unwrap();
        // 3 states with mixed valid indices and -1 missing sentinels
        let ids = Ints2d::from_vec(3, 3, vec![0, -1, 2, -1, 1, -1, 2, 0, 1]).unwrap();

        let fast_sum = fast.sum_state_features(&cached, &ids, 3, 2).unwrap();
        let det_sum = det.sum_state_features(&cached, &ids, 3, 2).unwrap();
        // State 0: tok0.f0 (1.0,2.0) + pad.f1 (0.3,0.4) + tok2.f2 (4.0,-2.5) = (5.3, -0.1)
        // State 1: pad.f0 (0.1,0.2) + tok1.f1 (2.0,-0.5) + pad.f2 (0.5,0.6) = (2.6, 0.3)
        // State 2: tok2.f0 (0.5,-1.5) + tok0.f1 (3.0,4.0) + tok1.f2 (0.25,1.25) = (3.75, 3.75)
        let expected_sum = [5.3_f32, -0.1, 2.6, 0.3, 3.75, 3.75];
        assert!(allclose_f32(fast_sum.as_slice().unwrap(), &expected_sum, strict).unwrap());
        assert!(
            allclose_f32(
                fast_sum.as_slice().unwrap(),
                det_sum.as_slice().unwrap(),
                strict
            )
            .unwrap()
        );

        let d_out = Floats2d::from_vec(3, 2, vec![1.0, -2.0, 0.5, 0.25, -1.5, 3.0]).unwrap();
        let fast_bp = fast
            .backprop_sum_state_features(&d_out, &ids, 3, 3)
            .unwrap();
        let det_bp = det.backprop_sum_state_features(&d_out, &ids, 3, 3).unwrap();
        assert!(
            allclose_f32(
                fast_bp.as_slice().unwrap(),
                det_bp.as_slice().unwrap(),
                strict
            )
            .unwrap()
        );
        // Verify inner product identity <sum_state_features(cached), d_out> == <cached, backprop(d_out)>
        let lhs: f64 = fast_sum
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_out.as_slice().unwrap())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = cached
            .as_slice()
            .unwrap()
            .iter()
            .zip(fast_bp.as_slice().unwrap())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((lhs - rhs).abs() < 1e-5, "adjoint mismatch: {lhs} vs {rhs}");

        // arg_max_if_true: strict > tie-break (smallest index wins), all-false -> None, NaN rejected
        let scores = Floats2d::from_vec(
            4,
            4,
            vec![
                1.0, 2.5, 2.5, 0.5, // tie between col 1 and 2 -> col 1
                -5.0, -1.0, -2.0, -1.0, // col 1 invalid, col 3 valid -> col 3
                0.0, 0.0, 0.0, 0.0, // all invalid -> None
                -10.0, -20.0, -30.0, -40.0, // only col 2 valid -> col 2
            ],
        )
        .unwrap();
        let masks = vec![
            vec![true, true, true, true],
            vec![true, false, true, true],
            vec![false, false, false, false],
            vec![false, false, true, false],
        ];
        assert_eq!(
            fast.arg_max_if_true(&scores, &masks).unwrap(),
            vec![Some(1), Some(3), None, Some(2)]
        );
        assert_eq!(
            det.arg_max_if_true(&scores, &masks).unwrap(),
            vec![Some(1), Some(3), None, Some(2)]
        );

        // Out-of-bounds token id, empty cached, shape mismatch, and NaN rejected with SpacyError::Tensor
        let bad_ids = Ints2d::from_vec(1, 3, vec![0, 3, 0]).unwrap();
        assert!(matches!(
            fast.sum_state_features(&cached, &bad_ids, 3, 2),
            Err(SpacyError::Tensor(_))
        ));
        assert!(matches!(
            fast.backprop_sum_state_features(&Floats2d::zeros(1, 2).unwrap(), &bad_ids, 3, 3),
            Err(SpacyError::Tensor(_))
        ));
        let empty_cached = Floats2d::zeros(0, 6).unwrap();
        assert!(matches!(
            fast.sum_state_features(&empty_cached, &ids, 3, 2),
            Err(SpacyError::Tensor(_))
        ));
        let nan_scores = Floats2d::from_vec(1, 2, vec![f32::NAN, 1.0]).unwrap();
        assert!(matches!(
            fast.arg_max_if_true(&nan_scores, &[vec![false, true]]),
            Err(SpacyError::Tensor(_))
        ));
        assert!(matches!(
            fast.arg_max_if_true(&scores, &[vec![true; 4]]),
            Err(SpacyError::Tensor(_))
        ));
    }
}
