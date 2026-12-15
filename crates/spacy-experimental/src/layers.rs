//! Pure safe Rust shared neural network layers for `spacy-experimental` (`DQ-264`).
//!
//! Provides:
//! - [`FlattenerOp`] / [`flattener`] and [`build_span_finder_model`] (`spacy-experimental.SpanFinder.v1`)
//! - [`PairwiseBilinearOp`] (aliased as [`BiaffineOp`]) / [`pairwise_bilinear_layer`] / [`build_pairwise_bilinear`]
//!   (`spacy-experimental.PairwiseBilinear.v1`)
//! - [`BilinearOp`] / [`bilinear_layer`] / [`build_bilinear`]
//!   (`spacy-experimental.Bilinear.v1`)
//!
//! All operators compose existing [`spacy_tensor::Ops`] kernels with zero `unsafe` code and full
//! `Model::to_bytes`/`from_bytes` wire compatibility.

use std::sync::Arc;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::thinc::combinators::{chain, with_array, with_getitem};
use spacy_ml::thinc::layers::list2array;
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats1d, Floats2d, Floats3d, Ints1d, NdArray, Ops};

use crate::error::invalid_param;

// DD:DQ-264 — Implement pure safe Rust shared neural layers (PairwiseBilinear/Biaffine, Bilinear, Flattener/SpanFinder) over existing Ops with gradcheck and parity.

/// Padding mask value matching upstream `pytorch_pairwise_bilinear.py` (`-10000.0`).
const PADDING_MASK_VALUE: f32 = -10_000.0;

/// Alias matching `DQ-264` terminology for the all-pairs biaffine scoring operator.
pub type BiaffineOp = PairwiseBilinearOp;

fn rng_unit_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn xavier_uniform_vec(fan_in: usize, fan_out: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let denom = (fan_in + fan_out).max(1) as f64;
    let limit = (6.0_f64 / denom).sqrt();
    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        let u = rng_unit_f64(rng);
        let val = (u * 2.0 - 1.0) * limit;
        data.push(val as f32);
    }
    data
}

fn param_2d(model: &Model, name: &str) -> Result<Floats2d> {
    Floats2d::try_from(model.get_param(name)?.clone())
}

fn param_1d(model: &Model, name: &str) -> Result<Floats1d> {
    Floats1d::try_from(model.get_param(name)?.clone())
}

fn param_3d(model: &Model, name: &str) -> Result<Floats3d> {
    Floats3d::try_from(model.get_param(name)?.clone())
}

fn infer_input_width(x: Option<&ThincValue>) -> Option<usize> {
    match x? {
        ThincValue::Floats2d(m) => Some(m.ncols()),
        ThincValue::Floats2dList(xs) => xs.first().map(Floats2d::ncols),
        ThincValue::Pair(first, _) => infer_input_width(Some(first.as_ref())),
        _ => None,
    }
}

fn infer_output_width(y: Option<&ThincValue>) -> Option<usize> {
    match y? {
        ThincValue::Floats2d(m) => Some(m.ncols()),
        ThincValue::Floats3d(t) => Some(t.shape()[2]),
        ThincValue::Floats2dList(ys) => ys.first().map(Floats2d::ncols),
        _ => None,
    }
}

fn validate_dropout_rate(rate: f32, layer_name: &str) -> Result<f32> {
    if !rate.is_finite() || !(0.0..1.0).contains(&rate) {
        return Err(invalid_param(
            layer_name,
            format!("dropout must be finite and in [0.0, 1.0), got {rate}"),
        ));
    }
    Ok(rate)
}

fn get_attr_usize(model: &Model, name: &str, default: usize) -> Result<usize> {
    match model.attrs.get(name) {
        None => Ok(default),
        Some(ExtValue::Int(v)) if *v > 0 => Ok(*v as usize),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected positive integer attr '{name}', got {other:?}",
            model.name
        ))),
    }
}

fn get_attr_f32(model: &Model, name: &str, default: f32) -> Result<f32> {
    match model.attrs.get(name) {
        None => Ok(default),
        Some(ExtValue::Float(v)) => Ok(*v as f32),
        Some(ExtValue::Int(v)) => Ok(*v as f32),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected float attr '{name}', got {other:?}",
            model.name
        ))),
    }
}

fn get_attr_bool(model: &Model, name: &str, default: bool) -> Result<bool> {
    match model.attrs.get(name) {
        None => Ok(default),
        Some(ExtValue::Bool(b)) => Ok(*b),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected bool attr '{name}', got {other:?}",
            model.name
        ))),
    }
}

/// Exact row-wise softmax Jacobian backward: `d_logits[i, j] = p[i, j] * (d_p[i, j] - dot(p[i], d_p[i]))`.
fn softmax_jacobian_2d(probs: &Floats2d, d_probs: &Floats2d) -> Result<Floats2d> {
    if probs.shape() != d_probs.shape() {
        return Err(SpacyError::Tensor(format!(
            "softmax backward shape mismatch: probs {:?} vs d_probs {:?}",
            probs.shape(),
            d_probs.shape()
        )));
    }
    let rows = probs.nrows();
    let cols = probs.ncols();
    let p_slice = probs.as_slice()?;
    let dp_slice = d_probs.as_slice()?;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mut dot = 0.0_f64;
        for c in 0..cols {
            dot += f64::from(p_slice[base + c]) * f64::from(dp_slice[base + c]);
        }
        for c in 0..cols {
            let p = f64::from(p_slice[base + c]);
            let dp = f64::from(dp_slice[base + c]);
            out[base + c] = (p * (dp - dot)) as f32;
        }
    }
    Floats2d::from_vec(rows, cols, out)
}

/// Apply standard element-wise inverted dropout with mask recorded as `Vec<f32>`.
fn apply_elementwise_dropout(
    x: &Floats2d,
    rate: f32,
    rng: &mut Rng,
) -> Result<(Floats2d, Vec<f32>)> {
    let slice = x.as_slice()?;
    let scale = 1.0_f32 / (1.0_f32 - rate);
    let mut mask = Vec::with_capacity(slice.len());
    let mut out = Vec::with_capacity(slice.len());
    for &v in slice {
        let keep = (rng_unit_f64(rng) as f32) >= rate;
        let m = if keep { scale } else { 0.0_f32 };
        mask.push(m);
        out.push(v * m);
    }
    Ok((Floats2d::from_vec(x.nrows(), x.ncols(), out)?, mask))
}

/// Apply variational dropout (one shared feature mask per sequence) matching `VariationalDropout`.
fn apply_variational_dropout(
    x: &Floats2d,
    seq_lens: &[usize],
    rate: f32,
    rng: &mut Rng,
) -> Result<(Floats2d, Vec<f32>)> {
    let rows = x.nrows();
    let cols = x.ncols();
    let slice = x.as_slice()?;
    let scale = 1.0_f32 / (1.0_f32 - rate);
    let mut mask = vec![0.0_f32; rows * cols];
    let mut out = vec![0.0_f32; rows * cols];
    let mut offset = 0usize;
    for &len in seq_lens {
        let mut seq_mask = Vec::with_capacity(cols);
        for _ in 0..cols {
            let keep = (rng_unit_f64(rng) as f32) >= rate;
            seq_mask.push(if keep { scale } else { 0.0_f32 });
        }
        for r in offset..offset + len {
            let base = r * cols;
            for c in 0..cols {
                let m = seq_mask[c];
                mask[base + c] = m;
                out[base + c] = slice[base + c] * m;
            }
        }
        offset += len;
    }
    Ok((Floats2d::from_vec(rows, cols, out)?, mask))
}

fn mul_mask_2d(mat: &Floats2d, mask: &[f32]) -> Result<Floats2d> {
    let slice = mat.as_slice()?;
    if slice.len() != mask.len() {
        return Err(SpacyError::Tensor(format!(
            "dropout mask length {} != matrix size {}",
            mask.len(),
            slice.len()
        )));
    }
    let out: Vec<f32> = slice
        .iter()
        .zip(mask.iter())
        .map(|(&a, &b)| a * b)
        .collect();
    Floats2d::from_vec(mat.nrows(), mat.ncols(), out)
}

fn extract_3d_slice(w: &Floats3d, o: usize) -> Result<Floats2d> {
    let [n_o, d1, d2] = w.shape();
    if o >= n_o {
        return Err(SpacyError::Tensor(format!(
            "3D weight slice index {o} out of range (nO={n_o})"
        )));
    }
    let stride = d1 * d2;
    let start = o * stride;
    let slice = w.as_slice()?;
    Floats2d::from_vec(d1, d2, slice[start..start + stride].to_vec())
}

// -----------------------------------------------------------------------------
// Flattener & SpanFinder architecture (`spacy-experimental.SpanFinder.v1`)
// -----------------------------------------------------------------------------

/// Operator flattening `Floats2dList` into a single concatenated `Floats2d` and unflattening
/// gradients on backprop, matching `spacy_experimental.span_finder.span_finder_model.flattener`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlattenerOp;

impl LayerOp for FlattenerOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xs = input.into_floats2d_list()?;
        let mut shapes: Vec<(usize, usize)> = Vec::with_capacity(xs.len());
        let mut width: Option<usize> = None;
        let mut total_rows = 0usize;

        for mat in &xs {
            let r = mat.nrows();
            let c = mat.ncols();
            if r > 0 || c > 0 {
                match width {
                    None => width = Some(c),
                    Some(prev) if prev == c => {}
                    Some(prev) => {
                        return Err(SpacyError::Tensor(format!(
                            "Flattener input width mismatch: expected {prev}, got {c}"
                        )));
                    }
                }
            }
            shapes.push((r, c));
            total_rows += r;
        }
        let cols = width.unwrap_or(0);
        let mut data = Vec::with_capacity(total_rows * cols);
        for mat in &xs {
            if mat.nrows() > 0 {
                data.extend_from_slice(mat.as_slice()?);
            }
        }
        let flat = Floats2d::from_vec(total_rows, cols, data)?;

        let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
            let d_flat = d_y.into_floats2d()?;
            if d_flat.nrows() != total_rows || d_flat.ncols() != cols {
                return Err(SpacyError::Tensor(format!(
                    "Flattener backprop shape mismatch: expected ({total_rows}, {cols}), got {:?}",
                    d_flat.shape()
                )));
            }
            let src = d_flat.as_slice()?;
            let mut out = Vec::with_capacity(shapes.len());
            let mut row_off = 0usize;
            for (r, orig_c) in shapes {
                let c = if orig_c > 0 { orig_c } else { cols };
                if r == 0 {
                    out.push(Floats2d::zeros(0, c)?);
                } else {
                    let start = row_off * cols;
                    let end = (row_off + r) * cols;
                    out.push(Floats2d::from_vec(r, cols, src[start..end].to_vec())?);
                    row_off += r;
                }
            }
            Ok(ThincValue::Floats2dList(out))
        });

        Ok((ThincValue::Floats2d(flat), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if let Some(w) = infer_input_width(x).or_else(|| infer_output_width(y)) {
            if model.has_dim("nI").is_none() {
                model.set_dim("nI", w, true)?;
            }
            if model.has_dim("nO").is_none() {
                model.set_dim("nO", w, true)?;
            }
        }
        Ok(())
    }
}

/// Construct the `Flattener` layer (`spacy-experimental.Flattener.v1`) (`DQ-264`).
#[must_use]
pub fn flattener() -> Model {
    let mut m = Model::new("Flattener", Arc::new(FlattenerOp));
    m.register_dim("nI", None);
    m.register_dim("nO", None);
    m
}

/// Construct `spacy-experimental.SpanFinder.v1`:
/// `chain(tok2vec, with_array(scorer), flattener())` with refs `"tok2vec"`, `"scorer"`, and
/// `"logistic_layer"` (`DQ-264`, `DQ-266`).
pub fn build_span_finder_model(tok2vec: Model, scorer: Model) -> Result<Model> {
    let n_o = scorer.maybe_get_dim("nO");
    let logistic_layer = with_array(scorer, 0);
    let mut model = chain(vec![tok2vec, logistic_layer, flattener()]);
    if let Some(o) = n_o {
        model.set_dim("nO", o, true)?;
    }
    model.set_ref_path("tok2vec", Some(vec![0]))?;
    model.set_ref_path("logistic_layer", Some(vec![1]))?;
    model.set_ref_path("scorer", Some(vec![1, 0]))?;
    Ok(model)
}

// -----------------------------------------------------------------------------
// PairwiseBilinear / Biaffine (`spacy-experimental.PairwiseBilinear.v1`)
// -----------------------------------------------------------------------------

/// Pure safe Rust all-pairs biaffine scoring operator matching upstream
/// `PairwiseBilinearModel` (`ArcPredicter`) (`DQ-264`).
///
/// Input: `ThincValue::Pair(Floats2d(T, nI), Ints1d(seq_lens))`.
/// Output:
/// - When `nO == 1`: `Floats2d(T, max_seq_len)` (probabilities via `softmax(-1)` during training,
///   raw logits with `-10000.0` padding mask during inference).
/// - When `nO > 1`: `Floats3d(T, max_seq_len, nO)` (probabilities via `softmax(-1)` over `nO`
///   during training, raw logits with `-10000.0` padding mask during inference).
#[derive(Debug, Clone, Copy, Default)]
pub struct PairwiseBilinearOp;

impl LayerOp for PairwiseBilinearOp {
    #[allow(clippy::too_many_lines)]
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ThincValue::Pair(first, second) = input else {
            return Err(SpacyError::Tensor(format!(
                "pairwise_bilinear expects ThincValue::Pair(Floats2d, Ints1d), got {}",
                input.kind_name()
            )));
        };
        let x = first.into_floats2d()?;
        let seq_lens_arr = match *second {
            ThincValue::Ints1d(v) => v,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "pairwise_bilinear second pair element must be Ints1d, got {}",
                    other.kind_name()
                )));
            }
        };

        let n_i = model.get_dim("nI")?;
        let n_o = model.get_dim("nO")?;
        let hidden = get_attr_usize(model, "hidden_width", 128)?;
        let drop_rate = validate_dropout_rate(
            get_attr_f32(model, "dropout_rate", 0.1)?,
            "pairwise_bilinear",
        )?;
        let bias_u = get_attr_bool(model, "bias_u", true)?;
        let bias_v = get_attr_bool(model, "bias_v", true)?;

        let hu = hidden + usize::from(bias_u);
        let hv = hidden + usize::from(bias_v);

        let w_head = param_2d(model, "W_head")?;
        let b_head = param_1d(model, "b_head")?;
        let w_dep = param_2d(model, "W_dep")?;
        let b_dep = param_1d(model, "b_dep")?;
        let w_biaffine = param_3d(model, "W_biaffine")?;

        let mut seq_lens = Vec::with_capacity(seq_lens_arr.len());
        let mut total_from_lens = 0usize;
        let mut max_len = 0usize;
        for &l in seq_lens_arr.as_slice()? {
            if l < 0 {
                return Err(SpacyError::Tensor(format!(
                    "pairwise_bilinear sequence length must be non-negative, got {l}"
                )));
            }
            let lu = l as usize;
            seq_lens.push(lu);
            total_from_lens += lu;
            if lu > max_len {
                max_len = lu;
            }
        }

        if x.nrows() != total_from_lens {
            return Err(SpacyError::Tensor(format!(
                "pairwise_bilinear row count {} does not match sum of sequence lengths {total_from_lens}",
                x.nrows()
            )));
        }
        if x.nrows() > 0 && x.ncols() != n_i {
            return Err(SpacyError::Tensor(format!(
                "pairwise_bilinear input width {} != nI {n_i}",
                x.ncols()
            )));
        }

        let total_tokens = x.nrows();
        let n_seqs = seq_lens.len();
        if total_tokens == 0 || max_len == 0 {
            let empty_out = if n_o == 1 {
                ThincValue::Floats2d(Floats2d::zeros(0, 0)?)
            } else {
                ThincValue::Floats3d(Floats3d::zeros(0, 0, n_o)?)
            };
            let bp = Backprop::new(move |_d_y, _m, _ops| {
                Ok(ThincValue::Pair(
                    Box::new(ThincValue::Floats2d(Floats2d::zeros(0, n_i)?)),
                    Box::new(ThincValue::Ints1d(Ints1d::zeros(n_seqs))),
                ))
            });
            return Ok((empty_out, bp));
        }

        // Head and dependent projections: ReLU(Linear(x)) + optional VariationalDropout.
        let head_mm = ctx.ops.gemm(&x, &w_head, false, true)?;
        let head_pre = ctx.ops.add_bias_rows(&head_mm, &b_head)?;
        let head_act = ctx.ops.relu(&head_pre)?;

        let dep_mm = ctx.ops.gemm(&x, &w_dep, false, true)?;
        let dep_pre = ctx.ops.add_bias_rows(&dep_mm, &b_dep)?;
        let dep_act = ctx.ops.relu(&dep_pre)?;

        let (head_h, head_mask, dep_h, dep_mask) = if ctx.is_train && drop_rate > 0.0 {
            let mut rng_h = ctx.rng_for(0x7062_6864);
            let mut rng_d = ctx.rng_for(0x7062_6470);
            let (hh, hm) = apply_variational_dropout(&head_act, &seq_lens, drop_rate, &mut rng_h)?;
            let (dh, dm) = apply_variational_dropout(&dep_act, &seq_lens, drop_rate, &mut rng_d)?;
            (hh, Some(hm), dh, Some(dm))
        } else {
            (head_act, None, dep_act, None)
        };

        // Pre-slice per-output weight matrices W_o: [Hu, Hv].
        let mut w_slices = Vec::with_capacity(n_o);
        for o in 0..n_o {
            w_slices.push(extract_3d_slice(&w_biaffine, o)?);
        }

        let head_slice = head_h.as_slice()?;
        let dep_slice = dep_h.as_slice()?;

        // Store per-sentence U, V, and intermediate M_o = U @ W_o for exact backward pass.
        let mut sent_uv: Vec<(usize, Floats2d, Floats2d)> = Vec::with_capacity(n_seqs);
        let mut sent_m: Vec<Vec<Floats2d>> = Vec::with_capacity(n_seqs);
        let mut logits_data = vec![PADDING_MASK_VALUE; total_tokens * max_len * n_o];

        let mut offset = 0usize;
        for &len in &seq_lens {
            if len == 0 {
                sent_uv.push((0, Floats2d::zeros(0, hu)?, Floats2d::zeros(0, hv)?));
                sent_m.push(Vec::new());
                continue;
            }
            let mut u_data = Vec::with_capacity(len * hu);
            let mut v_data = Vec::with_capacity(len * hv);
            for r in offset..offset + len {
                let row_off = r * hidden;
                u_data.extend_from_slice(&head_slice[row_off..row_off + hidden]);
                if bias_u {
                    u_data.push(1.0_f32);
                }
                v_data.extend_from_slice(&dep_slice[row_off..row_off + hidden]);
                if bias_v {
                    v_data.push(1.0_f32);
                }
            }
            let u_mat = Floats2d::from_vec(len, hu, u_data)?;
            let v_mat = Floats2d::from_vec(len, hv, v_data)?;

            let mut m_per_o = Vec::with_capacity(n_o);
            for (o, w_o) in w_slices.iter().enumerate() {
                let m_o = ctx.ops.gemm(&u_mat, w_o, false, false)?;
                let s_o = ctx.ops.gemm(&v_mat, &m_o, false, true)?;
                let s_slice = s_o.as_slice()?;
                for dep_i in 0..len {
                    for head_j in 0..len {
                        let dst = ((offset + dep_i) * max_len + head_j) * n_o + o;
                        logits_data[dst] = s_slice[dep_i * len + head_j];
                    }
                }
                m_per_o.push(m_o);
            }
            sent_uv.push((len, u_mat, v_mat));
            sent_m.push(m_per_o);
            offset += len;
        }

        let is_train = ctx.is_train;
        let (out_val, probs_2d_opt) = if n_o == 1 {
            let logits_2d = Floats2d::from_vec(total_tokens, max_len, logits_data)?;
            if is_train {
                let probs = ctx.ops.softmax(&logits_2d, 1.0)?;
                (ThincValue::Floats2d(probs.clone()), Some(probs))
            } else {
                (ThincValue::Floats2d(logits_2d), None)
            }
        } else if is_train {
            let flat_logits = Floats2d::from_vec(total_tokens * max_len, n_o, logits_data)?;
            let flat_probs = ctx.ops.softmax(&flat_logits, 1.0)?;
            let probs_3d =
                Floats3d::from_vec(total_tokens, max_len, n_o, flat_probs.as_slice()?.to_vec())?;
            (ThincValue::Floats3d(probs_3d), Some(flat_probs))
        } else {
            let logits_3d = Floats3d::from_vec(total_tokens, max_len, n_o, logits_data)?;
            (ThincValue::Floats3d(logits_3d), None)
        };

        let bp = Backprop::new(move |d_y: ThincValue, model: &mut Model, ops: &dyn Ops| {
            let d_logits_flat: Vec<f32> = if n_o == 1 {
                let dy2 = d_y.into_floats2d()?;
                if dy2.nrows() != total_tokens || dy2.ncols() != max_len {
                    return Err(SpacyError::Tensor(format!(
                        "pairwise_bilinear backprop shape mismatch: expected ({total_tokens}, {max_len}), got {:?}",
                        dy2.shape()
                    )));
                }
                if let Some(probs) = probs_2d_opt {
                    softmax_jacobian_2d(&probs, &dy2)?.as_slice()?.to_vec()
                } else {
                    dy2.as_slice()?.to_vec()
                }
            } else {
                let dy3 = match d_y {
                    ThincValue::Floats3d(t) => t,
                    other => {
                        return Err(SpacyError::Tensor(format!(
                            "pairwise_bilinear backprop expected Floats3d for nO={n_o}, got {}",
                            other.kind_name()
                        )));
                    }
                };
                if dy3.shape() != [total_tokens, max_len, n_o] {
                    return Err(SpacyError::Tensor(format!(
                        "pairwise_bilinear backprop shape mismatch: expected [{total_tokens}, {max_len}, {n_o}], got {:?}",
                        dy3.shape()
                    )));
                }
                if let Some(flat_probs) = probs_2d_opt {
                    let dy2 =
                        Floats2d::from_vec(total_tokens * max_len, n_o, dy3.as_slice()?.to_vec())?;
                    softmax_jacobian_2d(&flat_probs, &dy2)?.as_slice()?.to_vec()
                } else {
                    dy3.as_slice()?.to_vec()
                }
            };

            let mut d_head_drop = vec![0.0_f32; total_tokens * hidden];
            let mut d_dep_drop = vec![0.0_f32; total_tokens * hidden];
            let mut d_w_biaffine = vec![0.0_f32; n_o * hu * hv];

            let mut tok_off = 0usize;
            for (s_idx, (len, u_mat, v_mat)) in sent_uv.iter().enumerate() {
                let len = *len;
                if len == 0 {
                    continue;
                }
                let mut d_u_acc = vec![0.0_f32; len * hu];
                let mut d_v_acc = vec![0.0_f32; len * hv];

                for o in 0..n_o {
                    let mut d_s_data = Vec::with_capacity(len * len);
                    for dep_i in 0..len {
                        for head_j in 0..len {
                            let idx = ((tok_off + dep_i) * max_len + head_j) * n_o + o;
                            d_s_data.push(d_logits_flat[idx]);
                        }
                    }
                    let d_s_o = Floats2d::from_vec(len, len, d_s_data)?;
                    let m_o = &sent_m[s_idx][o];
                    let w_o = &w_slices[o];

                    // dV += dS_o @ M_o
                    let dv_o = ops.gemm(&d_s_o, m_o, false, false)?;
                    for (acc, &g) in d_v_acc.iter_mut().zip(dv_o.as_slice()?.iter()) {
                        *acc += g;
                    }
                    // dM_o = dS_o^T @ V
                    let d_m_o = ops.gemm(&d_s_o, v_mat, true, false)?;
                    // dU += dM_o @ W_o^T
                    let du_o = ops.gemm(&d_m_o, w_o, false, true)?;
                    for (acc, &g) in d_u_acc.iter_mut().zip(du_o.as_slice()?.iter()) {
                        *acc += g;
                    }
                    // dW_o += U^T @ dM_o
                    let dw_o = ops.gemm(u_mat, &d_m_o, true, false)?;
                    let w_base = o * hu * hv;
                    for (acc, &g) in d_w_biaffine[w_base..w_base + hu * hv]
                        .iter_mut()
                        .zip(dw_o.as_slice()?.iter())
                    {
                        *acc += g;
                    }
                }

                for local_r in 0..len {
                    let dst_base = (tok_off + local_r) * hidden;
                    let u_base = local_r * hu;
                    let v_base = local_r * hv;
                    d_head_drop[dst_base..dst_base + hidden]
                        .copy_from_slice(&d_u_acc[u_base..u_base + hidden]);
                    d_dep_drop[dst_base..dst_base + hidden]
                        .copy_from_slice(&d_v_acc[v_base..v_base + hidden]);
                }
                tok_off += len;
            }

            let d_head_mat = Floats2d::from_vec(total_tokens, hidden, d_head_drop)?;
            let d_dep_mat = Floats2d::from_vec(total_tokens, hidden, d_dep_drop)?;

            let d_head_act = match head_mask {
                Some(ref m) => mul_mask_2d(&d_head_mat, m)?,
                None => d_head_mat,
            };
            let d_dep_act = match dep_mask {
                Some(ref m) => mul_mask_2d(&d_dep_mat, m)?,
                None => d_dep_mat,
            };

            let d_head_pre = ops.backprop_relu(&d_head_act, &head_pre)?;
            let d_dep_pre = ops.backprop_relu(&d_dep_act, &dep_pre)?;

            let d_w_head = ops.gemm(&d_head_pre, &x, true, false)?;
            let d_b_head = ops.sum_rows(&d_head_pre)?;
            let d_w_dep = ops.gemm(&d_dep_pre, &x, true, false)?;
            let d_b_dep = ops.sum_rows(&d_dep_pre)?;

            let dx_head = ops.gemm(&d_head_pre, &w_head, false, false)?;
            let dx_dep = ops.gemm(&d_dep_pre, &w_dep, false, false)?;
            let dx_vec: Vec<f32> = dx_head
                .as_slice()?
                .iter()
                .zip(dx_dep.as_slice()?.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            let d_x = Floats2d::from_vec(total_tokens, n_i, dx_vec)?;

            model.inc_grad("W_head", NdArray::from(d_w_head))?;
            model.inc_grad("b_head", NdArray::from(d_b_head))?;
            model.inc_grad("W_dep", NdArray::from(d_w_dep))?;
            model.inc_grad("b_dep", NdArray::from(d_b_dep))?;
            model.inc_grad(
                "W_biaffine",
                NdArray::from(Floats3d::from_vec(n_o, hu, hv, d_w_biaffine)?),
            )?;

            Ok(ThincValue::Pair(
                Box::new(ThincValue::Floats2d(d_x)),
                Box::new(ThincValue::Ints1d(Ints1d::zeros(n_seqs))),
            ))
        });

        Ok((out_val, bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if model.has_dim("nI").is_none()
            && let Some(ni) = infer_input_width(x)
        {
            model.set_dim("nI", ni, true)?;
        }
        if model.has_dim("nO").is_none() {
            let no = infer_output_width(y).unwrap_or(1);
            model.set_dim("nO", no, true)?;
        }
        let n_i = model.get_dim("nI")?;
        let n_o = model.get_dim("nO")?;
        let hidden = get_attr_usize(model, "hidden_width", 128)?;
        let bias_u = get_attr_bool(model, "bias_u", true)?;
        let bias_v = get_attr_bool(model, "bias_v", true)?;
        let hu = hidden + usize::from(bias_u);
        let hv = hidden + usize::from(bias_v);

        if !model.has_param("W_head") {
            let w = Floats2d::from_vec(
                hidden,
                n_i,
                xavier_uniform_vec(n_i, hidden, hidden * n_i, rng),
            )?;
            model.set_param("W_head", Some(NdArray::from(w)));
        }
        if !model.has_param("b_head") {
            model.set_param("b_head", Some(NdArray::from(Floats1d::zeros(hidden))));
        }
        if !model.has_param("W_dep") {
            let w = Floats2d::from_vec(
                hidden,
                n_i,
                xavier_uniform_vec(n_i, hidden, hidden * n_i, rng),
            )?;
            model.set_param("W_dep", Some(NdArray::from(w)));
        }
        if !model.has_param("b_dep") {
            model.set_param("b_dep", Some(NdArray::from(Floats1d::zeros(hidden))));
        }
        if !model.has_param("W_biaffine") {
            let w =
                Floats3d::from_vec(n_o, hu, hv, xavier_uniform_vec(hu, hv, n_o * hu * hv, rng))?;
            model.set_param("W_biaffine", Some(NdArray::from(w)));
        }
        Ok(())
    }
}

/// Construct a standalone [`PairwiseBilinearOp`] layer (`spacy-experimental.PairwiseBilinearLayer.v1`) (`DQ-264`).
pub fn pairwise_bilinear_layer(
    n_i: Option<usize>,
    n_o: Option<usize>,
    hidden_width: usize,
    dropout: f32,
) -> Result<Model> {
    if hidden_width == 0 {
        return Err(invalid_param(
            "pairwise_bilinear",
            "hidden_width must be >= 1",
        ));
    }
    let drop = validate_dropout_rate(dropout, "pairwise_bilinear")?;
    let mut m = Model::new("pairwise_bilinear", Arc::new(PairwiseBilinearOp));
    m.register_dim("nI", n_i);
    m.register_dim("nO", n_o);
    m.attrs.insert(
        String::from("hidden_width"),
        ExtValue::Int(hidden_width as i64),
    );
    m.attrs.insert(
        String::from("dropout_rate"),
        ExtValue::Float(f64::from(drop)),
    );
    m.attrs.insert(String::from("bias_u"), ExtValue::Bool(true));
    m.attrs.insert(String::from("bias_v"), ExtValue::Bool(true));
    m.register_param("W_head", None);
    m.register_param("b_head", None);
    m.register_param("W_dep", None);
    m.register_param("b_dep", None);
    m.register_param("W_biaffine", None);
    Ok(m)
}

/// Construct `spacy-experimental.PairwiseBilinear.v1`:
/// `chain(with_getitem(0, chain(tok2vec, list2array())), pairwise_bilinear)` with refs
/// `"tok2vec"` and `"pairwise_bilinear"` (`DQ-264`, `DQ-270`).
pub fn build_pairwise_bilinear(
    tok2vec: Model,
    n_o: Option<usize>,
    hidden_width: usize,
    dropout: f32,
) -> Result<Model> {
    let n_i = tok2vec.maybe_get_dim("nO");
    let pb = pairwise_bilinear_layer(n_i, n_o.or(Some(1)), hidden_width, dropout)?;
    let left = with_getitem(0, chain(vec![tok2vec, list2array()]));
    let mut model = chain(vec![left, pb]);
    model.set_ref_path("tok2vec", Some(vec![0, 0, 0]))?;
    model.set_ref_path("pairwise_bilinear", Some(vec![1]))?;
    Ok(model)
}

// -----------------------------------------------------------------------------
// Indexed Bilinear (`spacy-experimental.Bilinear.v1`)
// -----------------------------------------------------------------------------

/// Pure safe Rust indexed `(head, dependent)` bilinear classifier matching upstream
/// `BilinearModel` (`ArcLabeler`) (`DQ-264`).
///
/// Input: `ThincValue::Pair(Floats2d(T, nI), Ints1d(heads))`.
/// Output: `Floats2d(T, nO)` (probabilities via `softmax(-1)` during training, raw logits during
/// inference).
#[derive(Debug, Clone, Copy, Default)]
pub struct BilinearOp;

impl LayerOp for BilinearOp {
    #[allow(clippy::too_many_lines)]
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ThincValue::Pair(first, second) = input else {
            return Err(SpacyError::Tensor(format!(
                "bilinear expects ThincValue::Pair(Floats2d, Ints1d), got {}",
                input.kind_name()
            )));
        };
        let x = first.into_floats2d()?;
        let heads_arr = match *second {
            ThincValue::Ints1d(v) => v,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "bilinear second pair element must be Ints1d, got {}",
                    other.kind_name()
                )));
            }
        };

        let n_i = model.get_dim("nI")?;
        let n_o = model.get_dim("nO")?;
        let hidden = get_attr_usize(model, "hidden_width", 128)?;
        let drop_rate =
            validate_dropout_rate(get_attr_f32(model, "dropout_rate", 0.1)?, "bilinear")?;

        let w_head = param_2d(model, "W_head")?;
        let b_head = param_1d(model, "b_head")?;
        let w_dep = param_2d(model, "W_dep")?;
        let b_dep = param_1d(model, "b_dep")?;
        let w_bilinear = param_3d(model, "W_bilinear")?;
        let b_bilinear = param_1d(model, "b_bilinear")?;

        let total_tokens = x.nrows();
        let heads_slice = heads_arr.as_slice()?;
        if heads_slice.len() != total_tokens {
            return Err(SpacyError::Tensor(format!(
                "bilinear heads length {} does not match token count {total_tokens}",
                heads_slice.len()
            )));
        }
        if total_tokens > 0 && x.ncols() != n_i {
            return Err(SpacyError::Tensor(format!(
                "bilinear input width {} != nI {n_i}",
                x.ncols()
            )));
        }

        if total_tokens == 0 {
            let empty_out = ThincValue::Floats2d(Floats2d::zeros(0, n_o)?);
            let bp = Backprop::new(move |_d_y, _m, _ops| {
                Ok(ThincValue::Pair(
                    Box::new(ThincValue::Floats2d(Floats2d::zeros(0, n_i)?)),
                    Box::new(ThincValue::Ints1d(Ints1d::zeros(0))),
                ))
            });
            return Ok((empty_out, bp));
        }

        let x_slice = x.as_slice()?;
        let mut head_indices = Vec::with_capacity(total_tokens);
        let mut x_head_data = Vec::with_capacity(total_tokens * n_i);
        for &h in heads_slice {
            if h < 0 || (h as usize) >= total_tokens {
                return Err(SpacyError::Tensor(format!(
                    "bilinear head index {h} out of bounds for {total_tokens} tokens"
                )));
            }
            let hu = h as usize;
            head_indices.push(hu);
            let start = hu * n_i;
            x_head_data.extend_from_slice(&x_slice[start..start + n_i]);
        }
        let x_head = Floats2d::from_vec(total_tokens, n_i, x_head_data)?;

        let head_mm = ctx.ops.gemm(&x_head, &w_head, false, true)?;
        let head_pre = ctx.ops.add_bias_rows(&head_mm, &b_head)?;
        let head_act = ctx.ops.relu(&head_pre)?;

        let dep_mm = ctx.ops.gemm(&x, &w_dep, false, true)?;
        let dep_pre = ctx.ops.add_bias_rows(&dep_mm, &b_dep)?;
        let dep_act = ctx.ops.relu(&dep_pre)?;

        let (head_h, head_mask, dep_h, dep_mask) = if ctx.is_train && drop_rate > 0.0 {
            let mut rng_h = ctx.rng_for(0x6269_6864);
            let mut rng_d = ctx.rng_for(0x6269_6470);
            let (hh, hm) = apply_elementwise_dropout(&head_act, drop_rate, &mut rng_h)?;
            let (dh, dm) = apply_elementwise_dropout(&dep_act, drop_rate, &mut rng_d)?;
            (hh, Some(hm), dh, Some(dm))
        } else {
            (head_act, None, dep_act, None)
        };

        let mut w_slices = Vec::with_capacity(n_o);
        for o in 0..n_o {
            w_slices.push(extract_3d_slice(&w_bilinear, o)?);
        }
        let b_bi_slice = b_bilinear.as_slice()?;
        let dep_h_slice = dep_h.as_slice()?;
        let mut logits_data = vec![0.0_f32; total_tokens * n_o];

        for (o, w_o) in w_slices.iter().enumerate() {
            // q_o = head_h @ W_o: [T, H]
            let q_o = ctx.ops.gemm(&head_h, w_o, false, false)?;
            let q_slice = q_o.as_slice()?;
            let bias_o = b_bi_slice[o];
            for t in 0..total_tokens {
                let row_off = t * hidden;
                let mut acc = f64::from(bias_o);
                for k in 0..hidden {
                    acc += f64::from(q_slice[row_off + k]) * f64::from(dep_h_slice[row_off + k]);
                }
                logits_data[t * n_o + o] = acc as f32;
            }
        }

        let logits = Floats2d::from_vec(total_tokens, n_o, logits_data)?;
        let (out_val, probs_opt) = if ctx.is_train {
            let probs = ctx.ops.softmax(&logits, 1.0)?;
            (ThincValue::Floats2d(probs.clone()), Some(probs))
        } else {
            (ThincValue::Floats2d(logits), None)
        };

        let bp = Backprop::new(move |d_y: ThincValue, model: &mut Model, ops: &dyn Ops| {
            let dy2 = d_y.into_floats2d()?;
            if dy2.nrows() != total_tokens || dy2.ncols() != n_o {
                return Err(SpacyError::Tensor(format!(
                    "bilinear backprop shape mismatch: expected ({total_tokens}, {n_o}), got {:?}",
                    dy2.shape()
                )));
            }
            let d_logits = match probs_opt {
                Some(ref probs) => softmax_jacobian_2d(probs, &dy2)?,
                None => dy2,
            };
            let d_b_bilinear = ops.sum_rows(&d_logits)?;
            let d_logits_slice = d_logits.as_slice()?;
            let head_h_slice = head_h.as_slice()?;
            let dep_h_slice = dep_h.as_slice()?;

            let mut d_head_acc = vec![0.0_f32; total_tokens * hidden];
            let mut d_dep_acc = vec![0.0_f32; total_tokens * hidden];
            let mut d_w_bilinear = vec![0.0_f32; n_o * hidden * hidden];

            for (o, w_o) in w_slices.iter().enumerate() {
                let mut gd_data = Vec::with_capacity(total_tokens * hidden);
                let mut gh_data = Vec::with_capacity(total_tokens * hidden);
                for t in 0..total_tokens {
                    let g = d_logits_slice[t * n_o + o];
                    let row_off = t * hidden;
                    for k in 0..hidden {
                        gd_data.push(g * dep_h_slice[row_off + k]);
                        gh_data.push(g * head_h_slice[row_off + k]);
                    }
                }
                let gd_mat = Floats2d::from_vec(total_tokens, hidden, gd_data)?;
                let gh_mat = Floats2d::from_vec(total_tokens, hidden, gh_data)?;

                // dW_o = head_h^T @ (g_o * dep_h)
                let dw_o = ops.gemm(&head_h, &gd_mat, true, false)?;
                let w_base = o * hidden * hidden;
                d_w_bilinear[w_base..w_base + hidden * hidden].copy_from_slice(dw_o.as_slice()?);

                // d_head += (g_o * dep_h) @ W_o^T
                let dh_o = ops.gemm(&gd_mat, w_o, false, true)?;
                for (acc, &v) in d_head_acc.iter_mut().zip(dh_o.as_slice()?.iter()) {
                    *acc += v;
                }
                // d_dep += (g_o * head_h) @ W_o
                let dd_o = ops.gemm(&gh_mat, w_o, false, false)?;
                for (acc, &v) in d_dep_acc.iter_mut().zip(dd_o.as_slice()?.iter()) {
                    *acc += v;
                }
            }

            let d_head_mat = Floats2d::from_vec(total_tokens, hidden, d_head_acc)?;
            let d_dep_mat = Floats2d::from_vec(total_tokens, hidden, d_dep_acc)?;

            let d_head_act = match head_mask {
                Some(ref m) => mul_mask_2d(&d_head_mat, m)?,
                None => d_head_mat,
            };
            let d_dep_act = match dep_mask {
                Some(ref m) => mul_mask_2d(&d_dep_mat, m)?,
                None => d_dep_mat,
            };

            let d_head_pre = ops.backprop_relu(&d_head_act, &head_pre)?;
            let d_dep_pre = ops.backprop_relu(&d_dep_act, &dep_pre)?;

            let d_w_head = ops.gemm(&d_head_pre, &x_head, true, false)?;
            let d_b_head = ops.sum_rows(&d_head_pre)?;
            let d_w_dep = ops.gemm(&d_dep_pre, &x, true, false)?;
            let d_b_dep = ops.sum_rows(&d_dep_pre)?;

            let d_x_head = ops.gemm(&d_head_pre, &w_head, false, false)?;
            let d_x_dep = ops.gemm(&d_dep_pre, &w_dep, false, false)?;
            let mut d_x_data = d_x_dep.as_slice()?.to_vec();
            let d_xh_slice = d_x_head.as_slice()?;
            for (t, &hu) in head_indices.iter().enumerate() {
                let src = t * n_i;
                let dst = hu * n_i;
                for k in 0..n_i {
                    d_x_data[dst + k] += d_xh_slice[src + k];
                }
            }
            let d_x = Floats2d::from_vec(total_tokens, n_i, d_x_data)?;

            model.inc_grad("W_head", NdArray::from(d_w_head))?;
            model.inc_grad("b_head", NdArray::from(d_b_head))?;
            model.inc_grad("W_dep", NdArray::from(d_w_dep))?;
            model.inc_grad("b_dep", NdArray::from(d_b_dep))?;
            model.inc_grad(
                "W_bilinear",
                NdArray::from(Floats3d::from_vec(n_o, hidden, hidden, d_w_bilinear)?),
            )?;
            model.inc_grad("b_bilinear", NdArray::from(d_b_bilinear))?;

            Ok(ThincValue::Pair(
                Box::new(ThincValue::Floats2d(d_x)),
                Box::new(ThincValue::Ints1d(Ints1d::zeros(total_tokens))),
            ))
        });

        Ok((out_val, bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if model.has_dim("nI").is_none()
            && let Some(ni) = infer_input_width(x)
        {
            model.set_dim("nI", ni, true)?;
        }
        if model.has_dim("nO").is_none()
            && let Some(no) = infer_output_width(y)
        {
            model.set_dim("nO", no, true)?;
        }
        let n_i = model.get_dim("nI")?;
        let n_o = model.get_dim("nO")?;
        let hidden = get_attr_usize(model, "hidden_width", 128)?;

        if !model.has_param("W_head") {
            let w = Floats2d::from_vec(
                hidden,
                n_i,
                xavier_uniform_vec(n_i, hidden, hidden * n_i, rng),
            )?;
            model.set_param("W_head", Some(NdArray::from(w)));
        }
        if !model.has_param("b_head") {
            model.set_param("b_head", Some(NdArray::from(Floats1d::zeros(hidden))));
        }
        if !model.has_param("W_dep") {
            let w = Floats2d::from_vec(
                hidden,
                n_i,
                xavier_uniform_vec(n_i, hidden, hidden * n_i, rng),
            )?;
            model.set_param("W_dep", Some(NdArray::from(w)));
        }
        if !model.has_param("b_dep") {
            model.set_param("b_dep", Some(NdArray::from(Floats1d::zeros(hidden))));
        }
        if !model.has_param("W_bilinear") {
            let w = Floats3d::from_vec(
                n_o,
                hidden,
                hidden,
                xavier_uniform_vec(hidden, hidden, n_o * hidden * hidden, rng),
            )?;
            model.set_param("W_bilinear", Some(NdArray::from(w)));
        }
        if !model.has_param("b_bilinear") {
            model.set_param("b_bilinear", Some(NdArray::from(Floats1d::zeros(n_o))));
        }
        Ok(())
    }
}

/// Construct a standalone [`BilinearOp`] layer (`spacy-experimental.BilinearLayer.v1`) (`DQ-264`).
pub fn bilinear_layer(
    n_i: Option<usize>,
    n_o: Option<usize>,
    hidden_width: usize,
    dropout: f32,
) -> Result<Model> {
    if hidden_width == 0 {
        return Err(invalid_param("bilinear", "hidden_width must be >= 1"));
    }
    let drop = validate_dropout_rate(dropout, "bilinear")?;
    let mut m = Model::new("bilinear", Arc::new(BilinearOp));
    m.register_dim("nI", n_i);
    m.register_dim("nO", n_o);
    m.attrs.insert(
        String::from("hidden_width"),
        ExtValue::Int(hidden_width as i64),
    );
    m.attrs.insert(
        String::from("dropout_rate"),
        ExtValue::Float(f64::from(drop)),
    );
    m.register_param("W_head", None);
    m.register_param("b_head", None);
    m.register_param("W_dep", None);
    m.register_param("b_dep", None);
    m.register_param("W_bilinear", None);
    m.register_param("b_bilinear", None);
    Ok(m)
}

/// Construct `spacy-experimental.Bilinear.v1`:
/// `chain(with_getitem(0, chain(tok2vec, list2array())), bilinear)` with refs
/// `"tok2vec"` and `"bilinear"` (`DQ-264`, `DQ-271`).
pub fn build_bilinear(
    tok2vec: Model,
    n_o: Option<usize>,
    hidden_width: usize,
    dropout: f32,
) -> Result<Model> {
    let n_i = tok2vec.maybe_get_dim("nO");
    let bi = bilinear_layer(n_i, n_o, hidden_width, dropout)?;
    let left = with_getitem(0, chain(vec![tok2vec, list2array()]));
    let mut model = chain(vec![left, bi]);
    model.set_ref_path("tok2vec", Some(vec![0, 0, 0]))?;
    model.set_ref_path("bilinear", Some(vec![1]))?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use spacy_ml::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use spacy_tensor::{CpuOps, FloatTolerance, compare_f32_slices};

    use super::*;

    /// Thin test-only wrapper turning `Floats2d` into `Pair(Floats2d, fixed Ints1d)` so
    /// `check_model_grads(..., check_input = true)` verifies both input and parameter gradients
    /// without modifying `spacy-ml/src/thinc/gradcheck.rs`.
    #[derive(Debug)]
    struct PairAttachOp {
        aux: Vec<i32>,
    }

    impl LayerOp for PairAttachOp {
        fn begin_update(
            &self,
            _model: &Model,
            input: ThincValue,
            _ctx: &ModelContext<'_>,
        ) -> Result<(ThincValue, Backprop)> {
            let aux = Ints1d::from_vec(self.aux.clone());
            let out = ThincValue::Pair(Box::new(input), Box::new(ThincValue::Ints1d(aux)));
            let bp = Backprop::new(|d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let ThincValue::Pair(first, _) = d_y else {
                    return Err(SpacyError::Tensor(String::from("expected Pair")));
                };
                Ok(*first)
            });
            Ok((out, bp))
        }
    }

    fn wrap_with_fixed_aux(inner: Model, aux: Vec<i32>) -> Model {
        let attach = Model::new("pair_attach", Arc::new(PairAttachOp { aux }));
        chain(vec![attach, inner])
    }

    #[test]
    fn flattener_gradcheck_and_wire_roundtrip() {
        let ops = CpuOps::deterministic();
        let m = flattener();
        let input = ThincValue::Floats2dList(vec![
            Floats2d::from_vec(2, 3, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6]).unwrap(),
            Floats2d::from_vec(1, 3, vec![-0.7, 0.8, -0.9]).unwrap(),
        ]);
        let ctx = ModelContext::new(&ops, &[], true);
        let rep = check_model_grads(
            &m,
            &input,
            &ctx,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.unwrap() < 1e-4);

        let bytes = m.to_bytes().unwrap();
        let mut loaded = flattener();
        loaded.from_bytes(&bytes).unwrap();
        let y1 = m
            .predict(input.clone(), &ctx)
            .unwrap()
            .into_floats2d()
            .unwrap();
        let y2 = loaded
            .predict(input, &ctx)
            .unwrap()
            .into_floats2d()
            .unwrap();
        assert_eq!(y1, y2);
    }

    #[test]
    fn pairwise_bilinear_gradcheck_parity_and_wire_roundtrip() {
        let det_ops = CpuOps::deterministic();
        let fast_ops = CpuOps::new();

        let mut layer = pairwise_bilinear_layer(Some(4), Some(1), 5, 0.0).unwrap();
        let x = Floats2d::from_vec(
            5,
            4,
            vec![
                0.25, -0.4, 0.6, -0.15, -0.3, 0.5, -0.2, 0.7, 0.8, 0.1, -0.6, 0.35, -0.45, 0.2,
                0.55, -0.75, 0.15, -0.65, 0.3, 0.45,
            ],
        )
        .unwrap();
        let lens = vec![3, 2];
        let pair_in = ThincValue::Pair(
            Box::new(ThincValue::Floats2d(x.clone())),
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(lens.clone()))),
        );
        let ctx = ModelContext::new(&det_ops, &[], true);
        let mut rng = Rng::seed_from_u64(42);
        layer
            .initialize(Some(&pair_in), None, &ctx, &mut rng)
            .unwrap();

        // Check input AND all parameter gradients via thin Floats2d -> Pair wrapper.
        let wrapped = wrap_with_fixed_aux(layer.clone(), lens.clone());
        let rep = check_model_grads(
            &wrapped,
            &ThincValue::Floats2d(x),
            &ctx,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.is_some());
        assert_eq!(rep.param_max_abs_diffs.len(), 5);

        // Parity between CpuOps::new() and CpuOps::deterministic() on inference logits.
        let y_det = layer
            .predict(pair_in.clone(), &ModelContext::new(&det_ops, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        let y_fast = layer
            .predict(pair_in.clone(), &ModelContext::new(&fast_ops, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        let parity_rep = compare_f32_slices(
            y_det.as_slice().unwrap(),
            y_fast.as_slice().unwrap(),
            FloatTolerance {
                atol: 1e-5,
                rtol: 1e-5,
            },
        )
        .unwrap();
        assert!(parity_rep.passed);

        // Check padding column on sentence 2 (len=2, max_len=3) has exact -10000.0 mask in eval.
        assert_eq!(y_det.shape(), [5, 3]);
        assert!((y_det.as_slice().unwrap()[3 * 3 + 2] - PADDING_MASK_VALUE).abs() < 1e-6);

        // Wire serialization roundtrip.
        let bytes = layer.to_bytes().unwrap();
        let mut loaded = pairwise_bilinear_layer(Some(4), Some(1), 5, 0.0).unwrap();
        loaded.from_bytes(&bytes).unwrap();
        let y_loaded = loaded
            .predict(pair_in, &ModelContext::new(&det_ops, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        assert_eq!(y_det, y_loaded);
    }

    #[test]
    fn bilinear_gradcheck_parity_and_wire_roundtrip() {
        let det_ops = CpuOps::deterministic();
        let fast_ops = CpuOps::new();

        let mut layer = bilinear_layer(Some(4), Some(3), 5, 0.0).unwrap();
        let x = Floats2d::from_vec(
            4,
            4,
            vec![
                0.3, -0.5, 0.2, 0.7, -0.4, 0.6, -0.1, 0.25, 0.55, 0.15, -0.7, -0.35, -0.2, 0.45,
                0.65, -0.5,
            ],
        )
        .unwrap();
        let heads = vec![1, 1, 3, 1];
        let pair_in = ThincValue::Pair(
            Box::new(ThincValue::Floats2d(x.clone())),
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(heads.clone()))),
        );
        let ctx = ModelContext::new(&det_ops, &[], true);
        let mut rng = Rng::seed_from_u64(77);
        layer
            .initialize(Some(&pair_in), None, &ctx, &mut rng)
            .unwrap();

        let wrapped = wrap_with_fixed_aux(layer.clone(), heads.clone());
        let rep = check_model_grads(
            &wrapped,
            &ThincValue::Floats2d(x),
            &ctx,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.is_some());
        assert_eq!(rep.param_max_abs_diffs.len(), 6);

        let y_det = layer
            .predict(pair_in.clone(), &ModelContext::new(&det_ops, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        let y_fast = layer
            .predict(pair_in.clone(), &ModelContext::new(&fast_ops, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        let parity_rep = compare_f32_slices(
            y_det.as_slice().unwrap(),
            y_fast.as_slice().unwrap(),
            FloatTolerance {
                atol: 1e-5,
                rtol: 1e-5,
            },
        )
        .unwrap();
        assert!(parity_rep.passed);

        let bytes = layer.to_bytes().unwrap();
        let mut loaded = bilinear_layer(Some(4), Some(3), 5, 0.0).unwrap();
        loaded.from_bytes(&bytes).unwrap();
        let y_loaded = loaded
            .predict(pair_in, &ModelContext::new(&det_ops, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        assert_eq!(y_det, y_loaded);
    }
}
