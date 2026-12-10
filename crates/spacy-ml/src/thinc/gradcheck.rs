//! Central finite-difference gradient checker for Thinc layers, combinators, and models (`DQ-128`).

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{FloatTolerance, Floats2d, NdArray, Ops, Padded, Ragged, compare_f32_slices};

use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-128 — Provide central finite-difference gradcheck harness verifying input and parameter gradients.

/// Default central finite-difference step size (`1e-3` balances truncation and `f32` cancellation).
pub const DEFAULT_GRADCHECK_EPS: f32 = 1e-3;

/// Default numerical gradient tolerance for `f32` central finite differences.
pub const DEFAULT_GRADCHECK_TOL: FloatTolerance = FloatTolerance {
    atol: 5e-3,
    rtol: 2e-2,
};

/// Result summary returned by [`check_model_grads`] or [`check_softmax_ce_grads`].
#[derive(Debug, Clone, PartialEq)]
pub struct GradCheckReport {
    /// Maximum absolute difference observed on input gradients (if checked).
    pub max_input_abs_diff: Option<f32>,
    /// Per-parameter `(node_path_and_param, max_abs_diff)` pairs verified.
    pub param_max_abs_diffs: Vec<(String, f32)>,
}

/// Extract flat `f32` slice from a differentiable [`ThincValue`] output and compute inner product with `weights`.
fn flatten_f32_output(val: &ThincValue) -> Result<Vec<f32>> {
    match val {
        ThincValue::Floats1d(a) => Ok(a.as_slice()?.to_vec()),
        ThincValue::Floats2d(a) => Ok(a.as_slice()?.to_vec()),
        ThincValue::Floats3d(a) => Ok(a.as_slice()?.to_vec()),
        ThincValue::RaggedF32(r) => Ok(r.data.as_slice()?.to_vec()),
        ThincValue::PaddedF32(p) => Ok(p.data.as_slice()?.to_vec()),
        ThincValue::Floats2dList(xs) => {
            let mut out = Vec::new();
            for x in xs {
                out.extend_from_slice(x.as_slice()?);
            }
            Ok(out)
        }
        other => Err(SpacyError::Tensor(format!(
            "gradcheck cannot flatten non-float output variant {}",
            other.kind_name()
        ))),
    }
}

/// Build a `d_y` matching `template`'s structure filled with `weights`.
fn unflatten_f32_like(template: &ThincValue, weights: &[f32]) -> Result<ThincValue> {
    match template {
        ThincValue::Floats1d(_) => Ok(ThincValue::Floats1d(spacy_tensor::Floats1d::from_vec(
            weights.to_vec(),
        ))),
        ThincValue::Floats2d(a) => Ok(ThincValue::Floats2d(Floats2d::from_vec(
            a.nrows(),
            a.ncols(),
            weights.to_vec(),
        )?)),
        ThincValue::Floats3d(a) => {
            let [d0, d1, d2] = a.shape();
            Ok(ThincValue::Floats3d(spacy_tensor::Floats3d::from_vec(
                d0,
                d1,
                d2,
                weights.to_vec(),
            )?))
        }
        ThincValue::RaggedF32(r) => {
            let data = Floats2d::from_vec(r.data.nrows(), r.data.ncols(), weights.to_vec())?;
            Ok(ThincValue::RaggedF32(Ragged::new(data, r.lengths.clone())?))
        }
        ThincValue::PaddedF32(p) => {
            let [s, b, w] = p.data.shape();
            let data = spacy_tensor::Floats3d::from_vec(s, b, w, weights.to_vec())?;
            Ok(ThincValue::PaddedF32(Padded::new(
                data,
                p.size_at_t.clone(),
                p.lengths.clone(),
                p.indices.clone(),
            )?))
        }
        ThincValue::Floats2dList(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            let mut offset = 0usize;
            for x in xs {
                let sz = x.size();
                out.push(Floats2d::from_vec(
                    x.nrows(),
                    x.ncols(),
                    weights[offset..offset + sz].to_vec(),
                )?);
                offset += sz;
            }
            Ok(ThincValue::Floats2dList(out))
        }
        other => Err(SpacyError::Tensor(format!(
            "gradcheck cannot unflatten variant {}",
            other.kind_name()
        ))),
    }
}

fn deterministic_upstream_weights(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 19 + 7) % 23) as f32 - 11.0) * 0.13)
        .collect()
}

fn scalar_loss(out: &ThincValue, upstream: &[f32]) -> Result<f64> {
    let flat = flatten_f32_output(out)?;
    if flat.len() != upstream.len() {
        return Err(SpacyError::Tensor(format!(
            "gradcheck output length {} != upstream length {}",
            flat.len(),
            upstream.len()
        )));
    }
    Ok(flat
        .iter()
        .zip(upstream.iter())
        .map(|(&y, &w)| f64::from(y) * f64::from(w))
        .sum())
}

fn perturb_thinc_input(input: &ThincValue, flat_idx: usize, delta: f32) -> Result<ThincValue> {
    let mut flat = flatten_f32_output(input)?;
    flat[flat_idx] += delta;
    unflatten_f32_like(input, &flat)
}

/// Verify both input gradients (when `check_input` is `true`) and all trainable parameter gradients
/// of `model` via central finite differences `(L(x + eps) - L(x - eps)) / (2 * eps)`.
pub fn check_model_grads(
    model: &Model,
    input: &ThincValue,
    ctx: &ModelContext<'_>,
    check_input: bool,
    eps: f32,
    tol: FloatTolerance,
) -> Result<GradCheckReport> {
    let mut work = model.clone();
    work.zero_grads();

    let (y, bp) = work.begin_update(input.clone(), ctx)?;
    let flat_y = flatten_f32_output(&y)?;
    let upstream = deterministic_upstream_weights(flat_y.len());
    let d_y = unflatten_f32_like(&y, &upstream)?;
    let d_x = bp.apply(d_y, &mut work, ctx.ops)?;

    let mut max_input_abs_diff = None;
    if check_input {
        let analytical_dx = flatten_f32_output(&d_x)?;
        let n_in = analytical_dx.len();
        let mut numerical_dx = Vec::with_capacity(n_in);
        for idx in 0..n_in {
            let x_plus = perturb_thinc_input(input, idx, eps)?;
            let x_minus = perturb_thinc_input(input, idx, -eps)?;
            let (y_plus, _) = model.begin_update(x_plus, ctx)?;
            let (y_minus, _) = model.begin_update(x_minus, ctx)?;
            let l_plus = scalar_loss(&y_plus, &upstream)?;
            let l_minus = scalar_loss(&y_minus, &upstream)?;
            numerical_dx.push(((l_plus - l_minus) / (2.0 * f64::from(eps))) as f32);
        }
        let rep = compare_f32_slices(&analytical_dx, &numerical_dx, tol)?;
        if !rep.passed {
            return Err(SpacyError::Tensor(format!(
                "gradcheck input mismatch on '{}': max_abs={}, max_rel={}, first_idx={:?}",
                model.name, rep.max_abs_diff, rep.max_rel_diff, rep.first_mismatch_index
            )));
        }
        max_input_abs_diff = Some(rep.max_abs_diff);
    }

    let paths = work.bfs_paths();
    let mut param_max_abs_diffs = Vec::new();
    for path in &paths {
        let param_names: Vec<String> = match work.node_at_path(path) {
            Some(node) => node.params.keys().cloned().collect(),
            None => continue,
        };
        for param_name in param_names {
            let (param_len, analytical_grad): (usize, Vec<f32>) = {
                let Some(node) = work.node_at_path(path) else {
                    continue;
                };
                let Some(Some(param_arr)) = node.params.get(&param_name) else {
                    continue;
                };
                let len = param_arr.size();
                let grad = match node.get_grad(&param_name) {
                    Some(g) => g
                        .as_f32_slice()
                        .ok_or_else(|| {
                            SpacyError::Tensor(format!(
                                "gradcheck param '{param_name}' grad is not f32"
                            ))
                        })?
                        .to_vec(),
                    None => vec![0.0_f32; len],
                };
                (len, grad)
            };

            let mut numerical_grad = Vec::with_capacity(param_len);
            let mut probe = model.clone();
            for idx in 0..param_len {
                let orig = {
                    let node = probe
                        .node_at_path_mut(path)
                        .ok_or_else(|| SpacyError::Internal(String::from("missing probe node")))?;
                    let slice = node
                        .get_param_mut(&param_name)?
                        .as_f32_slice_mut()
                        .ok_or_else(|| {
                            SpacyError::Tensor(format!("param '{param_name}' is not f32"))
                        })?;
                    let v = slice[idx];
                    slice[idx] = v + eps;
                    v
                };
                let (y_plus, _) = probe.begin_update(input.clone(), ctx)?;
                let l_plus = scalar_loss(&y_plus, &upstream)?;

                {
                    let node = probe
                        .node_at_path_mut(path)
                        .ok_or_else(|| SpacyError::Internal(String::from("missing probe node")))?;
                    let slice = node
                        .get_param_mut(&param_name)?
                        .as_f32_slice_mut()
                        .ok_or_else(|| {
                            SpacyError::Tensor(format!("param '{param_name}' is not f32"))
                        })?;
                    slice[idx] = orig - eps;
                }
                let (y_minus, _) = probe.begin_update(input.clone(), ctx)?;
                let l_minus = scalar_loss(&y_minus, &upstream)?;

                {
                    let node = probe
                        .node_at_path_mut(path)
                        .ok_or_else(|| SpacyError::Internal(String::from("missing probe node")))?;
                    let slice = node
                        .get_param_mut(&param_name)?
                        .as_f32_slice_mut()
                        .ok_or_else(|| {
                            SpacyError::Tensor(format!("param '{param_name}' is not f32"))
                        })?;
                    slice[idx] = orig;
                }
                numerical_grad.push(((l_plus - l_minus) / (2.0 * f64::from(eps))) as f32);
            }

            let rep = compare_f32_slices(&analytical_grad, &numerical_grad, tol)?;
            if !rep.passed {
                return Err(SpacyError::Tensor(format!(
                    "gradcheck param '{path:?}.{param_name}' mismatch on '{}': max_abs={}, max_rel={}, first_idx={:?}",
                    model.name, rep.max_abs_diff, rep.max_rel_diff, rep.first_mismatch_index
                )));
            }
            param_max_abs_diffs.push((format!("{path:?}.{param_name}"), rep.max_abs_diff));
        }
    }

    Ok(GradCheckReport {
        max_input_abs_diff,
        param_max_abs_diffs,
    })
}

/// Verify a Thinc `Softmax` layer (which uses fused cross-entropy logit gradient `dY = Y - T`)
/// against central finite differences of the cross-entropy objective `L = -sum_i T_i * ln(Y_i)`.
pub fn check_softmax_ce_grads(
    model: &Model,
    input: &Floats2d,
    targets: &Floats2d,
    ops: &dyn Ops,
    eps: f32,
    tol: FloatTolerance,
) -> Result<GradCheckReport> {
    if targets.nrows() != input.nrows() {
        return Err(SpacyError::Tensor(format!(
            "check_softmax_ce_grads row mismatch: input {} vs targets {}",
            input.nrows(),
            targets.nrows()
        )));
    }
    let ctx = ModelContext::new(ops, &[], true);
    let mut work = model.clone();
    work.zero_grads();

    let (y_val, bp) = work.begin_update(ThincValue::Floats2d(input.clone()), &ctx)?;
    let y = y_val.into_floats2d()?;
    if y.shape() != targets.shape() {
        return Err(SpacyError::Tensor(format!(
            "check_softmax_ce_grads output shape {:?} != target shape {:?}",
            y.shape(),
            targets.shape()
        )));
    }
    let d_y_vec: Vec<f32> = y
        .as_slice()?
        .iter()
        .zip(targets.as_slice()?.iter())
        .map(|(&p, &t)| p - t)
        .collect();
    let d_y = Floats2d::from_vec(y.nrows(), y.ncols(), d_y_vec)?;
    let d_x = bp
        .apply(ThincValue::Floats2d(d_y), &mut work, ops)?
        .into_floats2d()?;

    let ce_loss = |m: &Model, x: &Floats2d| -> Result<f64> {
        let (out_val, _) = m.begin_update(ThincValue::Floats2d(x.clone()), &ctx)?;
        let probs = out_val.into_floats2d()?;
        let mut loss = 0.0_f64;
        for (&p, &t) in probs.as_slice()?.iter().zip(targets.as_slice()?.iter()) {
            if t > 0.0 {
                loss -= f64::from(t) * f64::from(p).max(1e-12).ln();
            }
        }
        Ok(loss)
    };

    let mut numerical_dx = Vec::with_capacity(input.size());
    let mut x_buf = input.as_slice()?.to_vec();
    for idx in 0..x_buf.len() {
        let orig = x_buf[idx];
        x_buf[idx] = orig + eps;
        let lp = ce_loss(
            model,
            &Floats2d::from_vec(input.nrows(), input.ncols(), x_buf.clone())?,
        )?;
        x_buf[idx] = orig - eps;
        let lm = ce_loss(
            model,
            &Floats2d::from_vec(input.nrows(), input.ncols(), x_buf.clone())?,
        )?;
        x_buf[idx] = orig;
        numerical_dx.push(((lp - lm) / (2.0 * f64::from(eps))) as f32);
    }
    let in_rep = compare_f32_slices(d_x.as_slice()?, &numerical_dx, tol)?;
    if !in_rep.passed {
        return Err(SpacyError::Tensor(format!(
            "check_softmax_ce_grads input mismatch: max_abs={}, first_idx={:?}",
            in_rep.max_abs_diff, in_rep.first_mismatch_index
        )));
    }

    let mut param_max_abs_diffs = Vec::new();
    for param_name in ["W", "b"] {
        let analytical = work
            .get_grad(param_name)
            .and_then(NdArray::as_f32_slice)
            .ok_or_else(|| SpacyError::Tensor(format!("missing grad for '{param_name}'")))?
            .to_vec();
        let mut numerical = Vec::with_capacity(analytical.len());
        let mut probe = model.clone();
        for idx in 0..analytical.len() {
            let orig = {
                let s = probe
                    .get_param_mut(param_name)?
                    .as_f32_slice_mut()
                    .ok_or_else(|| {
                        SpacyError::Tensor(format!("param '{param_name}' is not f32"))
                    })?;
                let v = s[idx];
                s[idx] = v + eps;
                v
            };
            let lp = ce_loss(&probe, input)?;
            {
                let s = probe
                    .get_param_mut(param_name)?
                    .as_f32_slice_mut()
                    .ok_or_else(|| {
                        SpacyError::Tensor(format!("param '{param_name}' is not f32"))
                    })?;
                s[idx] = orig - eps;
            }
            let lm = ce_loss(&probe, input)?;
            {
                let s = probe
                    .get_param_mut(param_name)?
                    .as_f32_slice_mut()
                    .ok_or_else(|| {
                        SpacyError::Tensor(format!("param '{param_name}' is not f32"))
                    })?;
                s[idx] = orig;
            }
            numerical.push(((lp - lm) / (2.0 * f64::from(eps))) as f32);
        }
        let rep = compare_f32_slices(&analytical, &numerical, tol)?;
        if !rep.passed {
            return Err(SpacyError::Tensor(format!(
                "check_softmax_ce_grads param '{param_name}' mismatch: max_abs={}, first_idx={:?}",
                rep.max_abs_diff, rep.first_mismatch_index
            )));
        }
        param_max_abs_diffs.push((param_name.to_string(), rep.max_abs_diff));
    }

    Ok(GradCheckReport {
        max_input_abs_diff: Some(in_rep.max_abs_diff),
        param_max_abs_diffs,
    })
}
