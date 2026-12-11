//! Shared `TrainableComponent` validation, Thinc-compatible loss/gradient functions,
//! optimizer update helpers, and tutor-model rehearsal utilities (`DQ-189`).

use std::collections::BTreeMap;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash64;
use spacy_ml::models::compute_batch_id;
use spacy_ml::pipeline::TrainablePipeCore;
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_tensor::Floats2d;

use crate::optimizer::Optimizer;

// DD:DQ-189 — Enforce common TrainableComponent validation (drop, empty batch, uninitialized, non-finite loss), Thinc loss parity, update_model_named, and rehearsal helpers.

/// Small constant matching upstream `thinc/loss.py::CosineDistance` zero-vector guard.
pub const COSINE_EPS: f32 = 1e-8;

/// Validate a dropout probability strictly in `[0.0, 1.0)` (`DQ-189`).
pub fn validate_dropout(drop: f32) -> Result<()> {
    if !drop.is_finite() || !(0.0..1.0).contains(&drop) {
        return Err(SpacyError::InvalidInput(format!(
            "dropout rate must be finite and in [0.0, 1.0), got {drop}"
        )));
    }
    Ok(())
}

/// Verify that a computed scalar loss is finite, returning [`SpacyError::Tensor`] otherwise (`DQ-189`).
pub fn validate_finite_loss(loss: f64, component: &str) -> Result<f64> {
    if !loss.is_finite() {
        return Err(SpacyError::Tensor(format!(
            "component '{component}' produced non-finite loss {loss}"
        )));
    }
    Ok(loss)
}

/// Verify that every element in `mat` is finite, returning [`SpacyError::Tensor`] otherwise (`DQ-189`).
pub fn validate_finite_floats2d(mat: &Floats2d, context: &str) -> Result<()> {
    let slice = mat.as_slice()?;
    for (idx, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "{context} encountered non-finite value {v} at flat index {idx}"
            )));
        }
    }
    Ok(())
}

/// Ensure `name` exists in `losses` (defaulting to `0.0`) when `losses` is `Some`.
pub fn ensure_loss_key(losses: Option<&mut BTreeMap<String, f64>>, name: &str) {
    if let Some(map) = losses {
        map.entry(name.to_string()).or_insert(0.0);
    }
}

/// Validate `loss` is finite and accumulate it into `losses[name]` when `losses` is `Some` (`DQ-189`).
pub fn accumulate_loss(
    losses: Option<&mut BTreeMap<String, f64>>,
    name: &str,
    loss: f64,
) -> Result<()> {
    let finite = validate_finite_loss(loss, name)?;
    if let Some(map) = losses {
        *map.entry(name.to_string()).or_insert(0.0) += finite;
    }
    Ok(())
}

/// Derive a deterministic per-step PRNG seed from optional `base_seed`, `component_name`,
/// batch token content (`compute_batch_id`), and optimizer update count (`DQ-189`).
#[must_use]
pub fn derive_step_seed(
    base_seed: Option<u64>,
    component_name: &str,
    docs: &[Doc],
    sgd: Option<&Optimizer>,
) -> u64 {
    let batch_id = compute_batch_id(docs);
    let step = sgd.map_or(0_u64, |opt| opt.max_nr_update() as u64);
    let root = base_seed.unwrap_or(0_u64);
    let mut bytes = Vec::with_capacity(24 + component_name.len());
    bytes.extend_from_slice(&root.to_le_bytes());
    bytes.extend_from_slice(&batch_id.to_le_bytes());
    bytes.extend_from_slice(&step.to_le_bytes());
    bytes.extend_from_slice(component_name.as_bytes());
    hash64(&bytes, 0x9e37_79b9_7f4a_7c15)
}

/// Apply accumulated gradients in `core` using `sgd.update_model_named(core.name(), ...)` (`DQ-189`).
pub fn finish_update_core(core: &mut TrainablePipeCore, sgd: &mut Optimizer) -> Result<()> {
    let name = core.name().to_string();
    let ops = core.ops_arc();
    sgd.update_model_named(&name, core.model_mut(), ops.as_ref())
}

/// Convert integer class indices `targets` into a `(targets.len(), n_classes)` one-hot or
/// label-smoothed probability matrix matching `thinc/util.py::to_categorical` (`DQ-189`).
pub fn to_categorical(
    targets: &[usize],
    n_classes: usize,
    label_smoothing: f32,
) -> Result<Floats2d> {
    if !label_smoothing.is_finite() || label_smoothing < 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "label_smoothing must be finite and >= 0.0, got {label_smoothing}"
        )));
    }
    let nongold_prob = if label_smoothing == 0.0 {
        if n_classes == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "n_classes must be at least 1",
            )));
        }
        0.0_f32
    } else {
        if n_classes <= 1 {
            return Err(SpacyError::InvalidInput(format!(
                "n_classes must be greater than 1 when label_smoothing > 0.0, got {n_classes}"
            )));
        }
        let max_smooth = ((n_classes - 1) as f64) / (n_classes as f64);
        if f64::from(label_smoothing) >= max_smooth {
            return Err(SpacyError::InvalidInput(format!(
                "for {n_classes} classes, label_smoothing must be less than {max_smooth}, got {label_smoothing}"
            )));
        }
        label_smoothing / ((n_classes - 1) as f32)
    };
    let gold_prob = 1.0_f32 - label_smoothing;

    let mut data = vec![nongold_prob; targets.len() * n_classes];
    for (row, &cls) in targets.iter().enumerate() {
        if cls >= n_classes {
            return Err(SpacyError::InvalidInput(format!(
                "target class index {cls} out of bounds for n_classes={n_classes}"
            )));
        }
        data[row * n_classes + cls] = gold_prob;
    }
    Floats2d::from_vec(targets.len(), n_classes, data)
}

/// Compute Thinc `CategoricalCrossentropy` gradient and squared-gradient loss (`DQ-189`).
///
/// Mirrors `thinc/loss.py::CategoricalCrossentropy`:
/// - `targets[i] == None` masks row `i` to all zeros (missing annotation).
/// - `neg_indices`: when `Some(negs)` and `negs[i] == Some(neg_cls)`, masks all columns except
///   `neg_cls` and sets target `0.0` for `neg_cls` (matching `neg_prefix`, e.g., `"!NOUN"`).
/// - `d_truth = (guesses - target) * mask`, divided by `guesses.nrows()` when `normalize == true`.
/// - `loss = sum(d_truth^2)` (computed in `f64`).
pub fn categorical_crossentropy(
    guesses: &Floats2d,
    targets: &[Option<usize>],
    neg_indices: Option<&[Option<usize>]>,
    normalize: bool,
    label_smoothing: f32,
) -> Result<(Floats2d, f64)> {
    let nrows = guesses.nrows();
    let ncols = guesses.ncols();
    if targets.len() != nrows {
        return Err(SpacyError::Tensor(format!(
            "CategoricalCrossentropy targets length {} does not match guesses rows {nrows}",
            targets.len()
        )));
    }
    if let Some(negs) = neg_indices
        && negs.len() != nrows
    {
        return Err(SpacyError::Tensor(format!(
            "CategoricalCrossentropy neg_indices length {} does not match guesses rows {nrows}",
            negs.len()
        )));
    }
    if nrows == 0 {
        return Ok((Floats2d::zeros(0, ncols)?, 0.0));
    }

    // Validate smoothing parameters even if all targets are missing.
    let mut dense_targets = Vec::with_capacity(nrows);
    for (row_idx, target_opt) in targets.iter().enumerate() {
        let neg_opt = neg_indices.and_then(|n| n[row_idx]);
        match (target_opt, neg_opt) {
            (Some(cls), _) => dense_targets.push(*cls),
            (None, Some(neg_cls)) => dense_targets.push(neg_cls),
            (None, None) => dense_targets.push(0),
        }
    }
    let target_mat = to_categorical(&dense_targets, ncols, label_smoothing)?;
    let guess_slice = guesses.as_slice()?;
    let target_slice = target_mat.as_slice()?;

    for (idx, &g) in guess_slice.iter().enumerate() {
        if !g.is_finite() || !(0.0..=1.0).contains(&g) {
            return Err(SpacyError::Tensor(format!(
                "CategoricalCrossentropy guess value {g} at flat index {idx} is outside [0, 1]"
            )));
        }
    }

    let scale = if normalize {
        1.0_f32 / (nrows as f32)
    } else {
        1.0_f32
    };
    let mut grad = vec![0.0_f32; nrows * ncols];
    let mut loss = 0.0_f64;

    for r in 0..nrows {
        let base = r * ncols;
        let neg_opt = neg_indices.and_then(|n| n[r]);
        if let Some(neg_cls) = neg_opt {
            if neg_cls >= ncols {
                return Err(SpacyError::InvalidInput(format!(
                    "negative class index {neg_cls} out of bounds for n_classes={ncols}"
                )));
            }
            // Upstream: negatives_mask[r] = 0 everywhere except neg_cls where target becomes 0.
            let g = guess_slice[base + neg_cls];
            let d = g * scale;
            grad[base + neg_cls] = d;
            loss += f64::from(d) * f64::from(d);
            continue;
        }
        if targets[r].is_none() {
            continue;
        }
        for c in 0..ncols {
            let d = (guess_slice[base + c] - target_slice[base + c]) * scale;
            grad[base + c] = d;
            loss += f64::from(d) * f64::from(d);
        }
    }

    Ok((Floats2d::from_vec(nrows, ncols, grad)?, loss))
}

/// Compute Thinc `SequenceCategoricalCrossentropy` gradients and total loss over a batch of
/// per-document score matrices (`DQ-189`).
///
/// Matches `thinc/loss.py::SequenceCategoricalCrossentropy`: inner `CategoricalCrossentropy`
/// runs with `normalize = false`, then each document gradient is divided by `guesses.len()` when
/// `normalize == true`, and total loss is `sum_doc sum(d_yh^2)`.
pub fn sequence_categorical_crossentropy(
    guesses: &[Floats2d],
    targets: &[Vec<Option<usize>>],
    neg_indices: Option<&[Vec<Option<usize>>]>,
    normalize: bool,
    label_smoothing: f32,
) -> Result<(Vec<Floats2d>, f64)> {
    if guesses.len() != targets.len() {
        return Err(SpacyError::Tensor(format!(
            "SequenceCategoricalCrossentropy batch mismatch: {} guesses vs {} targets",
            guesses.len(),
            targets.len()
        )));
    }
    if let Some(negs) = neg_indices
        && negs.len() != guesses.len()
    {
        return Err(SpacyError::Tensor(format!(
            "SequenceCategoricalCrossentropy neg_indices batch mismatch: {} vs {} guesses",
            negs.len(),
            guesses.len()
        )));
    }
    if guesses.is_empty() {
        return Ok((Vec::new(), 0.0));
    }

    let n = guesses.len() as f32;
    let mut d_scores = Vec::with_capacity(guesses.len());
    let mut total_loss = 0.0_f64;

    for (i, (yh, y)) in guesses.iter().zip(targets.iter()).enumerate() {
        let neg_slice = neg_indices.map(|all| all[i].as_slice());
        let (mut d_yh, _) = categorical_crossentropy(yh, y, neg_slice, false, label_smoothing)?;
        if normalize {
            for v in d_yh.as_mut_slice()? {
                *v /= n;
            }
        }
        for &v in d_yh.as_slice()? {
            total_loss += f64::from(v) * f64::from(v);
        }
        d_scores.push(d_yh);
    }

    Ok((d_scores, total_loss))
}

/// Compute Thinc `L2Distance` gradient `(guesses - truths) [/ nrows]` and loss `sum(d^2)` (`DQ-189`).
pub fn l2_distance(
    guesses: &Floats2d,
    truths: &Floats2d,
    normalize: bool,
) -> Result<(Floats2d, f64)> {
    if guesses.shape() != truths.shape() {
        return Err(SpacyError::Tensor(format!(
            "L2Distance shape mismatch: {:?} vs {:?}",
            guesses.shape(),
            truths.shape()
        )));
    }
    let nrows = guesses.nrows();
    let ncols = guesses.ncols();
    if nrows == 0 {
        return Ok((Floats2d::zeros(0, ncols)?, 0.0));
    }
    validate_finite_floats2d(guesses, "L2Distance guesses")?;
    validate_finite_floats2d(truths, "L2Distance truths")?;

    let scale = if normalize {
        1.0_f32 / (nrows as f32)
    } else {
        1.0_f32
    };
    let g_slice = guesses.as_slice()?;
    let t_slice = truths.as_slice()?;
    let mut grad = vec![0.0_f32; nrows * ncols];
    let mut loss = 0.0_f64;
    for i in 0..grad.len() {
        let d = (g_slice[i] - t_slice[i]) * scale;
        grad[i] = d;
        loss += f64::from(d) * f64::from(d);
    }
    Ok((Floats2d::from_vec(nrows, ncols, grad)?, loss))
}

/// Compute Thinc `CosineDistance` gradient and loss matching `thinc/loss.py::CosineDistance` (`DQ-189`).
pub fn cosine_distance(
    guesses: &Floats2d,
    truths: &Floats2d,
    normalize: bool,
    ignore_zeros: bool,
) -> Result<(Floats2d, f64)> {
    if guesses.shape() != truths.shape() {
        return Err(SpacyError::Tensor(format!(
            "CosineDistance shape mismatch: {:?} vs {:?}",
            guesses.shape(),
            truths.shape()
        )));
    }
    let nrows = guesses.nrows();
    let ncols = guesses.ncols();
    if nrows == 0 {
        return Ok((Floats2d::zeros(0, ncols)?, 0.0));
    }
    validate_finite_floats2d(guesses, "CosineDistance guesses")?;
    validate_finite_floats2d(truths, "CosineDistance truths")?;

    let scale = if normalize {
        1.0_f64 / (nrows as f64)
    } else {
        1.0_f64
    };
    let g_slice = guesses.as_slice()?;
    let t_slice = truths.as_slice()?;
    let mut grad = vec![0.0_f32; nrows * ncols];
    let mut total_loss = 0.0_f64;

    for r in 0..nrows {
        let base = r * ncols;
        if ignore_zeros {
            let abs_sum: f32 = t_slice[base..base + ncols].iter().map(|v| v.abs()).sum();
            if abs_sum == 0.0 {
                continue;
            }
        }
        let mut norm_yh_sq = 0.0_f64;
        let mut norm_y_sq = 0.0_f64;
        let mut dot = 0.0_f64;
        for c in 0..ncols {
            let yh = f64::from(g_slice[base + c] + COSINE_EPS);
            let y = f64::from(t_slice[base + c] + COSINE_EPS);
            norm_yh_sq += yh * yh;
            norm_y_sq += y * y;
            dot += yh * y;
        }
        let norm_yh = norm_yh_sq.sqrt();
        let norm_y = norm_y_sq.sqrt();
        let mul_norms = norm_yh * norm_y;
        if mul_norms == 0.0 || !mul_norms.is_finite() {
            continue;
        }
        let cosine = dot / mul_norms;
        let row_loss = (cosine - 1.0).abs() * scale;
        total_loss += row_loss;

        for c in 0..ncols {
            let yh = f64::from(g_slice[base + c] + COSINE_EPS);
            let y = f64::from(t_slice[base + c] + COSINE_EPS);
            let d_sim = (y / mul_norms) - (cosine * (yh / norm_yh_sq));
            grad[base + c] = (-d_sim * scale) as f32;
        }
    }

    Ok((Floats2d::from_vec(nrows, ncols, grad)?, total_loss))
}

/// Shared rehearsal helper for models outputting `ThincValue::Floats2dList` (`DQ-189`).
///
/// When `core.rehearsal_model()` is present, regresses current predictions toward the frozen
/// tutor model outputs using `(guesses - tutor) / n_docs` and accumulates `sum(d^2)` into
/// `losses[name]`. When absent, records `0.0` (if `losses` is `Some`) and returns cleanly.
pub fn rehearse_floats2d_list_model(
    core: &mut TrainablePipeCore,
    docs: &[Doc],
    sgd: Option<&mut Optimizer>,
    mut losses: Option<&mut BTreeMap<String, f64>>,
    seed: u64,
) -> Result<()> {
    let name = core.name().to_string();
    ensure_loss_key(losses.as_deref_mut(), &name);
    if docs.is_empty() {
        return Ok(());
    }
    let Some(tutor) = core.rehearsal_model().cloned() else {
        return Ok(());
    };
    core.require_initialized()?;

    let ops = core.ops_arc();
    let tutor_ctx = ModelContext::new(ops.as_ref(), docs, false);
    let tutor_out = tutor
        .predict(ThincValue::DocsInput, &tutor_ctx)?
        .into_floats2d_list()?;

    core.model_mut().set_dropout_rate(0.0);
    let train_ctx = ModelContext::new(ops.as_ref(), docs, true).with_seed(seed);
    let (guesses_val, bp) = core
        .model()
        .begin_update(ThincValue::DocsInput, &train_ctx)?;
    let guesses = guesses_val.into_floats2d_list()?;
    if guesses.len() != tutor_out.len() {
        return Err(SpacyError::Tensor(format!(
            "rehearse '{name}' batch length mismatch: {} guesses vs {} tutor outputs",
            guesses.len(),
            tutor_out.len()
        )));
    }

    let n_docs = docs.len() as f32;
    let mut d_list = Vec::with_capacity(guesses.len());
    let mut total_loss = 0.0_f64;
    for (g, t) in guesses.iter().zip(tutor_out.iter()) {
        if g.shape() != t.shape() {
            return Err(SpacyError::Tensor(format!(
                "rehearse '{name}' shape mismatch: {:?} vs {:?}",
                g.shape(),
                t.shape()
            )));
        }
        let g_slice = g.as_slice()?;
        let t_slice = t.as_slice()?;
        let mut diff = vec![0.0_f32; g_slice.len()];
        for i in 0..diff.len() {
            let d = (g_slice[i] - t_slice[i]) / n_docs;
            if !d.is_finite() {
                return Err(SpacyError::Tensor(format!(
                    "rehearse '{name}' produced non-finite gradient {d}"
                )));
            }
            diff[i] = d;
            total_loss += f64::from(d) * f64::from(d);
        }
        d_list.push(Floats2d::from_vec(g.nrows(), g.ncols(), diff)?);
    }

    let _d_in = bp.apply(
        ThincValue::Floats2dList(d_list),
        core.model_mut(),
        ops.as_ref(),
    )?;
    accumulate_loss(losses, &name, total_loss)?;
    if let Some(opt) = sgd {
        finish_update_core(core, opt)?;
    }
    Ok(())
}

/// Shared rehearsal helper for models outputting `ThincValue::Floats2d` (`DQ-189`).
pub fn rehearse_floats2d_model(
    core: &mut TrainablePipeCore,
    docs: &[Doc],
    sgd: Option<&mut Optimizer>,
    mut losses: Option<&mut BTreeMap<String, f64>>,
    seed: u64,
) -> Result<()> {
    let name = core.name().to_string();
    ensure_loss_key(losses.as_deref_mut(), &name);
    if docs.is_empty() {
        return Ok(());
    }
    let Some(tutor) = core.rehearsal_model().cloned() else {
        return Ok(());
    };
    core.require_initialized()?;

    let ops = core.ops_arc();
    let tutor_ctx = ModelContext::new(ops.as_ref(), docs, false);
    let tutor_out = tutor
        .predict(ThincValue::DocsInput, &tutor_ctx)?
        .into_floats2d()?;

    core.model_mut().set_dropout_rate(0.0);
    let train_ctx = ModelContext::new(ops.as_ref(), docs, true).with_seed(seed);
    let (guesses_val, bp) = core
        .model()
        .begin_update(ThincValue::DocsInput, &train_ctx)?;
    let guesses = guesses_val.into_floats2d()?;
    let (d_scores, total_loss) = l2_distance(&guesses, &tutor_out, true)?;

    let _d_in = bp.apply(
        ThincValue::Floats2d(d_scores),
        core.model_mut(),
        ops.as_ref(),
    )?;
    accumulate_loss(losses, &name, total_loss)?;
    if let Some(opt) = sgd {
        finish_update_core(core, opt)?;
    }
    Ok(())
}
