//! Pure safe Rust core neural network layers matching `thinc.layers` (`DQ-129`).
//!
//! Covers dense/activation/normalization/window layers (`linear`, `maxout`, `mish`, `relu`,
//! `softmax`, `softmax_v2`, `softmax_activation`, `logistic`, `sigmoid_activation`, `layernorm`,
//! `dropout`, `expand_window`), embedding layers (`embed`, `hash_embed`, `sparse_linear`,
//! `sparse_linear_v2`, `static_vectors`), attention & pooling (`parametric_attention`,
//! `parametric_attention_v2`, `reduce_sum`/`mean`/`max`/`first`/`last`), container conversions
//! (`list2array`, `array2list`, `list2ragged`, `ragged2list`, `list2padded`, `padded2list`),
//! and utilities (`ints_getitem`, `noop`, `resizable`).

use std::sync::Arc;

use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vectors::VectorsMode;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash32;
use spacy_tensor::{
    Floats1d, Floats2d, Floats3d, Floats4d, Ints1d, Ints2d, LAYERNORM_DEFAULT_EPS,
    MISH_DEFAULT_THRESHOLD, NdArray, Ragged,
};

use crate::thinc::combinators::{
    chain, flatten_f32_list, flatten_u64_list, unflatten_f32_list, unflatten_u64_list,
};
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use crate::thinc::random::{Initializer, Rng};

// DD:DQ-129 — Implement pure safe Rust core Thinc layers with lock-free predict and full backpropagation.
// DD:F-1 — Match upstream Thinc parameter keys (W, b, E, G, Q), hashing formulas, and numerical constants.

fn infer_width(val: &ThincValue) -> Option<usize> {
    match val {
        ThincValue::Floats1d(a) => Some(a.len()),
        ThincValue::Floats2d(a) => Some(a.ncols()),
        ThincValue::RaggedF32(r) => Some(r.data.ncols()),
        ThincValue::PaddedF32(p) => Some(p.data.shape()[2]),
        ThincValue::Floats2dList(xs) => xs.first().map(Floats2d::ncols),
        _ => None,
    }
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

fn param_4d(model: &Model, name: &str) -> Result<Floats4d> {
    Floats4d::try_from(model.get_param(name)?.clone())
}

// -----------------------------------------------------------------------------
// noop
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct NoopOp;

impl LayerOp for NoopOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        Ok((input, Backprop::identity()))
    }
}

/// Identity pass-through layer matching `thinc.layers.noop`.
#[must_use]
pub fn noop() -> Model {
    Model::new("noop", Arc::new(NoopOp))
}

// -----------------------------------------------------------------------------
// ints_getitem
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct IntsGetItemOp;

impl LayerOp for IntsGetItemOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let col = usize::try_from(model.get_attr_i64("column").ok_or_else(|| {
            SpacyError::Tensor(String::from("ints-getitem missing 'column' attr"))
        })?)
        .map_err(|_| {
            SpacyError::Tensor(String::from("ints-getitem column must be non-negative"))
        })?;

        match input {
            ThincValue::Uints2d(mat) => {
                if col >= mat.ncols() {
                    return Err(SpacyError::Tensor(format!(
                        "ints-getitem column {col} out of bounds for width {}",
                        mat.ncols()
                    )));
                }
                let mut col_vals = Vec::with_capacity(mat.nrows());
                for r in 0..mat.nrows() {
                    if let Some(row) = mat.row(r) {
                        col_vals.push(row[col]);
                    }
                }
                let out = spacy_tensor::Uints2d::from_vec(mat.nrows(), 1, col_vals)?;
                Ok((ThincValue::Uints2d(out), Backprop::empty_docs()))
            }
            ThincValue::Ints2d(mat) => {
                if col >= mat.ncols() {
                    return Err(SpacyError::Tensor(format!(
                        "ints-getitem column {col} out of bounds for width {}",
                        mat.ncols()
                    )));
                }
                let mut col_vals = Vec::with_capacity(mat.nrows());
                for r in 0..mat.nrows() {
                    if let Some(row) = mat.row(r) {
                        col_vals.push(row[col]);
                    }
                }
                Ok((
                    ThincValue::Ints1d(Ints1d::from_vec(col_vals)),
                    Backprop::empty_docs(),
                ))
            }
            other => Err(SpacyError::Tensor(format!(
                "ints-getitem expects Uints2d or Ints2d, got {}",
                other.kind_name()
            ))),
        }
    }
}

/// Extract a single column `col` from a 2D integer/hash feature matrix (`thinc.layers.ints_getitem`).
#[must_use]
pub fn ints_getitem(col: usize) -> Model {
    let mut m = Model::new("ints-getitem", Arc::new(IntsGetItemOp));
    m.attrs
        .insert(String::from("column"), ExtValue::Int(col as i64));
    m
}

// -----------------------------------------------------------------------------
// Linear
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct LinearOp {
    init_w: Initializer,
    init_b: Initializer,
}

impl LayerOp for LinearOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let w = param_2d(model, "W")?;
        let b = param_1d(model, "b")?;
        let y_no_bias = ctx.ops.gemm(&x, &w, false, true)?;
        let y = ctx.ops.add_bias_rows(&y_no_bias, &b)?;

        let bp = Backprop::new(move |d_y, model, ops| {
            let dy = d_y.into_floats2d()?;
            let d_b = ops.sum_rows(&dy)?;
            let d_w = ops.gemm(&dy, &x, true, false)?;
            let d_x = ops.gemm(&dy, &w, false, false)?;
            model.inc_grad("b", NdArray::from(d_b))?;
            model.inc_grad("W", NdArray::from(d_w))?;
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
        }
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        if !model.has_param("W") {
            let w = self.init_w.init_2d(n_o, n_i, rng)?;
            model.set_param("W", Some(NdArray::from(w)));
        }
        if !model.has_param("b") {
            let b = self.init_b.init_1d(n_o, rng)?;
            model.set_param("b", Some(NdArray::from(b)));
        }
        Ok(())
    }
}

/// Dense affine layer `Y = X @ W.T + b` matching `thinc.layers.Linear` (`"linear"`, params `W`, `b`).
#[must_use]
pub fn linear(n_o: Option<usize>, n_i: Option<usize>) -> Model {
    linear_with_init(n_o, n_i, Initializer::GlorotUniform, Initializer::Zero)
}

/// Dense affine layer with explicit weight/bias [`Initializer`]s.
#[must_use]
pub fn linear_with_init(
    n_o: Option<usize>,
    n_i: Option<usize>,
    init_w: Initializer,
    init_b: Initializer,
) -> Model {
    let mut m = Model::new("linear", Arc::new(LinearOp { init_w, init_b }));
    m.register_dim("nO", n_o);
    m.register_dim("nI", n_i);
    m.register_param("W", None);
    m.register_param("b", None);
    m
}

// -----------------------------------------------------------------------------
// LayerNorm
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct LayerNormOp;

impl LayerOp for LayerNormOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let g = param_1d(model, "G")?;
        let b = param_1d(model, "b")?;
        let y = ctx.ops.layernorm(&x, &g, &b, LAYERNORM_DEFAULT_EPS)?;
        let bp = Backprop::new(move |d_y, model, ops| {
            let dy = d_y.into_floats2d()?;
            let (d_x, d_g, d_b) = ops.backprop_layernorm(&dy, &x, &g, LAYERNORM_DEFAULT_EPS)?;
            model.inc_grad("G", NdArray::from(d_g))?;
            model.inc_grad("b", NdArray::from(d_b))?;
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
            model.set_dim("nO", w, false)?;
        } else if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
            model.set_dim("nO", w, false)?;
        }
        let n_i = model.get_dim("nI")?;
        if model.maybe_get_dim("nO").is_none() {
            model.set_dim("nO", n_i, false)?;
        }
        if !model.has_param("G") {
            model.set_param(
                "G",
                Some(NdArray::from(Initializer::Ones.init_1d(n_i, rng)?)),
            );
        }
        if !model.has_param("b") {
            model.set_param(
                "b",
                Some(NdArray::from(Initializer::Zero.init_1d(n_i, rng)?)),
            );
        }
        Ok(())
    }
}

/// Layer normalization (`eps = 1e-8`, params `G` initialized to 1, `b` initialized to 0),
/// matching `thinc.layers.LayerNorm`.
#[must_use]
pub fn layernorm(n_i: Option<usize>) -> Model {
    let mut m = Model::new("layernorm", Arc::new(LayerNormOp));
    m.register_dim("nI", n_i);
    m.register_dim("nO", n_i);
    m.register_param("G", None);
    m.register_param("b", None);
    m
}

// -----------------------------------------------------------------------------
// Dropout
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct DropoutOp;

impl LayerOp for DropoutOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let rate = model.get_attr_f32("dropout_rate").unwrap_or(0.0);
        let enabled = model.get_attr_bool("is_enabled").unwrap_or(true) && ctx.is_train;
        if rate <= 0.0 || !enabled {
            return Ok((input, Backprop::identity()));
        }
        let mut rng = ctx.rng_for(0xD00D_1234);
        match input {
            ThincValue::Floats2d(x) => {
                let mask = rng.dropout_mask(x.size(), rate)?;
                let y = ctx.ops.apply_dropout(&x, &mask)?;
                let bp = Backprop::new(move |d_y, _model, ops| {
                    let dy = d_y.into_floats2d()?;
                    Ok(ThincValue::Floats2d(ops.apply_dropout(&dy, &mask)?))
                });
                Ok((ThincValue::Floats2d(y), bp))
            }
            ThincValue::RaggedF32(r) => {
                let mask = rng.dropout_mask(r.data.size(), rate)?;
                let y = ctx.ops.apply_dropout(&r.data, &mask)?;
                let out = Ragged::new(y, r.lengths)?;
                let bp = Backprop::new(move |d_y, _model, ops| {
                    let dy = d_y.into_ragged_f32()?;
                    let dx = ops.apply_dropout(&dy.data, &mask)?;
                    Ok(ThincValue::RaggedF32(Ragged::new(dx, dy.lengths)?))
                });
                Ok((ThincValue::RaggedF32(out), bp))
            }
            ThincValue::Floats2dList(xs) => {
                let mut masks = Vec::with_capacity(xs.len());
                let mut ys = Vec::with_capacity(xs.len());
                for x in xs {
                    let mask = rng.dropout_mask(x.size(), rate)?;
                    let y = ctx.ops.apply_dropout(&x, &mask)?;
                    masks.push(mask);
                    ys.push(y);
                }
                let bp = Backprop::new(move |d_y, _model, ops| {
                    let dy_list = d_y.into_floats2d_list()?;
                    let mut dxs = Vec::with_capacity(dy_list.len());
                    for (dy, mask) in dy_list.into_iter().zip(masks) {
                        dxs.push(ops.apply_dropout(&dy, &mask)?);
                    }
                    Ok(ThincValue::Floats2dList(dxs))
                });
                Ok((ThincValue::Floats2dList(ys), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "Dropout does not support input type {}",
                other.kind_name()
            ))),
        }
    }
}

/// Inverted dropout layer matching `thinc.layers.Dropout`.
#[must_use]
pub fn dropout(rate: f64) -> Model {
    let mut m = Model::new("dropout", Arc::new(DropoutOp));
    m.attrs
        .insert(String::from("dropout_rate"), ExtValue::Float(rate));
    m.attrs
        .insert(String::from("is_enabled"), ExtValue::Bool(true));
    m
}

// -----------------------------------------------------------------------------
// Maxout
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct MaxoutOp;

impl LayerOp for MaxoutOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let n_o = model.get_dim("nO")?;
        let n_p = model.get_dim("nP")?;
        let n_i = model.get_dim("nI")?;
        let w3 = param_3d(model, "W")?;
        let b2 = param_2d(model, "b")?;

        let w2 = Floats2d::from_vec(n_o * n_p, n_i, w3.into_vec()?)?;
        let b1 = Floats1d::from_vec(b2.into_vec()?);
        let y_lin = ctx.ops.gemm(&x, &w2, false, true)?;
        let y_bias = ctx.ops.add_bias_rows(&y_lin, &b1)?;
        let z = Floats3d::from_vec(x.nrows(), n_o, n_p, y_bias.into_vec()?)?;
        let (best, which) = ctx.ops.maxout(&z)?;

        let bp = Backprop::new(move |d_y, model, ops| {
            let d_best = d_y.into_floats2d()?;
            let d_z = ops.backprop_maxout(&d_best, &which, n_p)?;
            let batch = d_z.shape()[0];
            let d_y2 = Floats2d::from_vec(batch, n_o * n_p, d_z.into_vec()?)?;
            let d_b1 = ops.sum_rows(&d_y2)?;
            let d_b2 = Floats2d::from_vec(n_o, n_p, d_b1.into_vec()?)?;
            let d_w2 = ops.gemm(&d_y2, &x, true, false)?;
            let d_w3 = Floats3d::from_vec(n_o, n_p, n_i, d_w2.into_vec()?)?;
            let d_x = ops.gemm(&d_y2, &w2, false, false)?;
            model.inc_grad("b", NdArray::from(d_b2))?;
            model.inc_grad("W", NdArray::from(d_w3))?;
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(best), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
        }
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_p = model.get_dim("nP")?;
        let n_i = model.get_dim("nI")?;
        if !model.has_param("W") {
            let w = Initializer::GlorotUniform.init_3d(n_o, n_p, n_i, rng)?;
            model.set_param("W", Some(NdArray::from(w)));
        }
        if !model.has_param("b") {
            let b = Initializer::Zero.init_2d(n_o, n_p, rng)?;
            model.set_param("b", Some(NdArray::from(b)));
        }
        Ok(())
    }
}

/// Dense Maxout layer (`W: (nO, nP, nI)`, `b: (nO, nP)`) with optional `LayerNorm` and `Dropout`,
/// matching `thinc.layers.Maxout`.
#[must_use]
pub fn maxout(
    n_o: Option<usize>,
    n_i: Option<usize>,
    n_p: usize,
    drop: Option<f64>,
    normalize: bool,
) -> Model {
    let mut m = Model::new("maxout", Arc::new(MaxoutOp));
    m.register_dim("nO", n_o);
    m.register_dim("nI", n_i);
    m.register_dim("nP", Some(n_p));
    m.register_param("W", None);
    m.register_param("b", None);
    if normalize {
        m = chain(vec![m, layernorm(n_o)]);
    }
    if let Some(rate) = drop {
        m = chain(vec![m, dropout(rate)]);
    }
    m
}

// -----------------------------------------------------------------------------
// Mish (dense + mish activation)
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct MishOp;

impl LayerOp for MishOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let w = param_2d(model, "W")?;
        let b = param_1d(model, "b")?;
        let pre = ctx
            .ops
            .add_bias_rows(&ctx.ops.gemm(&x, &w, false, true)?, &b)?;
        let y = ctx.ops.mish(&pre, MISH_DEFAULT_THRESHOLD)?;

        let bp = Backprop::new(move |d_y, model, ops| {
            let dy = d_y.into_floats2d()?;
            let d_pre = ops.backprop_mish(&dy, &pre, MISH_DEFAULT_THRESHOLD)?;
            let d_w = ops.gemm(&d_pre, &x, true, false)?;
            let d_b = ops.sum_rows(&d_pre)?;
            let d_x = ops.gemm(&d_pre, &w, false, false)?;
            model.inc_grad("W", NdArray::from(d_w))?;
            model.inc_grad("b", NdArray::from(d_b))?;
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
        }
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        if !model.has_param("W") {
            model.set_param(
                "W",
                Some(NdArray::from(
                    Initializer::GlorotUniform.init_2d(n_o, n_i, rng)?,
                )),
            );
        }
        if !model.has_param("b") {
            model.set_param(
                "b",
                Some(NdArray::from(Initializer::Zero.init_1d(n_o, rng)?)),
            );
        }
        Ok(())
    }
}

/// Dense Mish layer (`W: (nO, nI)`, `b: (nO,)`) with optional `LayerNorm` and `Dropout`,
/// matching `thinc.layers.Mish`.
#[must_use]
pub fn mish(n_o: Option<usize>, n_i: Option<usize>, drop: Option<f64>, normalize: bool) -> Model {
    let mut m = Model::new("mish", Arc::new(MishOp));
    m.register_dim("nO", n_o);
    m.register_dim("nI", n_i);
    m.register_param("W", None);
    m.register_param("b", None);
    if normalize {
        m = chain(vec![m, layernorm(n_o)]);
    }
    if let Some(rate) = drop {
        m = chain(vec![m, dropout(rate)]);
    }
    m
}

// -----------------------------------------------------------------------------
// Relu (dense + relu activation)
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ReluOp;

impl LayerOp for ReluOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let w = param_2d(model, "W")?;
        let b = param_1d(model, "b")?;
        let pre = ctx
            .ops
            .add_bias_rows(&ctx.ops.gemm(&x, &w, false, true)?, &b)?;
        let y = ctx.ops.relu(&pre)?;
        let y_saved = y.clone();

        let bp = Backprop::new(move |d_y, model, ops| {
            let dy = d_y.into_floats2d()?;
            let d_pre = ops.backprop_relu(&dy, &y_saved)?;
            let d_b = ops.sum_rows(&d_pre)?;
            let d_w = ops.gemm(&d_pre, &x, true, false)?;
            let d_x = ops.gemm(&d_pre, &w, false, false)?;
            model.inc_grad("b", NdArray::from(d_b))?;
            model.inc_grad("W", NdArray::from(d_w))?;
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
        }
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        if !model.has_param("W") {
            model.set_param(
                "W",
                Some(NdArray::from(
                    Initializer::GlorotUniform.init_2d(n_o, n_i, rng)?,
                )),
            );
        }
        if !model.has_param("b") {
            model.set_param(
                "b",
                Some(NdArray::from(Initializer::Zero.init_1d(n_o, rng)?)),
            );
        }
        Ok(())
    }
}

/// Dense ReLU layer (`W: (nO, nI)`, `b: (nO,)`) with optional `LayerNorm` and `Dropout`,
/// matching `thinc.layers.Relu`.
#[must_use]
pub fn relu(n_o: Option<usize>, n_i: Option<usize>, drop: Option<f64>, normalize: bool) -> Model {
    let mut m = Model::new("relu", Arc::new(ReluOp));
    m.register_dim("nO", n_o);
    m.register_dim("nI", n_i);
    m.register_param("W", None);
    m.register_param("b", None);
    if normalize {
        m = chain(vec![m, layernorm(n_o)]);
    }
    if let Some(rate) = drop {
        m = chain(vec![m, dropout(rate)]);
    }
    m
}

// -----------------------------------------------------------------------------
// Softmax (v1 / v2) & softmax_activation
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct SoftmaxOp {
    init_w: Initializer,
    init_b: Initializer,
}

impl LayerOp for SoftmaxOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let normalize = model.get_attr_bool("softmax_normalize").unwrap_or(true) || ctx.is_train;
        let temperature = model.get_attr_f32("softmax_temperature").unwrap_or(1.0);
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(SpacyError::Tensor(format!(
                "softmax temperature must not be zero or negative, got {temperature}"
            )));
        }
        let w = param_2d(model, "W")?;
        let b = param_1d(model, "b")?;
        let logits = ctx
            .ops
            .add_bias_rows(&ctx.ops.gemm(&x, &w, false, true)?, &b)?;
        let y = if normalize {
            ctx.ops.softmax(&logits, temperature)?
        } else {
            logits
        };

        // Match Thinc's Softmax layer contract: dY is the fused cross-entropy logit gradient.
        let bp = Backprop::new(move |d_y, model, ops| {
            if !normalize {
                return Err(SpacyError::Tensor(String::from(
                    "backprop is not supported for an unnormalized Softmax layer",
                )));
            }
            let mut dy = d_y.into_floats2d()?;
            if (temperature - 1.0).abs() > f32::EPSILON {
                let scaled = ops.scale_f32(dy.as_slice()?, 1.0 / temperature);
                dy = Floats2d::from_vec(dy.nrows(), dy.ncols(), scaled)?;
            }
            let d_b = ops.sum_rows(&dy)?;
            let d_w = ops.gemm(&dy, &x, true, false)?;
            let d_x = ops.gemm(&dy, &w, false, false)?;
            model.inc_grad("b", NdArray::from(d_b))?;
            model.inc_grad("W", NdArray::from(d_w))?;
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
        }
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        if !model.has_param("W") {
            model.set_param(
                "W",
                Some(NdArray::from(self.init_w.init_2d(n_o, n_i, rng)?)),
            );
        }
        if !model.has_param("b") {
            model.set_param("b", Some(NdArray::from(self.init_b.init_1d(n_o, rng)?)));
        }
        Ok(())
    }
}

/// Dense Softmax layer (`Softmax.v1`, `normalize_outputs = true`, `temperature = 1.0`, zero-init).
#[must_use]
pub fn softmax(n_o: Option<usize>, n_i: Option<usize>) -> Model {
    softmax_v2(n_o, n_i, true, 1.0)
}

/// Dense Softmax layer (`Softmax.v2`) with configurable `normalize_outputs` and `temperature`.
#[must_use]
pub fn softmax_v2(
    n_o: Option<usize>,
    n_i: Option<usize>,
    normalize_outputs: bool,
    temperature: f64,
) -> Model {
    let mut m = Model::new(
        "softmax",
        Arc::new(SoftmaxOp {
            init_w: Initializer::Zero,
            init_b: Initializer::Zero,
        }),
    );
    m.register_dim("nO", n_o);
    m.register_dim("nI", n_i);
    m.register_param("W", None);
    m.register_param("b", None);
    m.attrs.insert(
        String::from("softmax_normalize"),
        ExtValue::Bool(normalize_outputs),
    );
    m.attrs.insert(
        String::from("softmax_temperature"),
        ExtValue::Float(temperature),
    );
    m
}

#[derive(Debug)]
struct SoftmaxActivationOp;

impl LayerOp for SoftmaxActivationOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let y = ctx.ops.softmax(&x, 1.0)?;
        let y_saved = y.clone();
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            Ok(ThincValue::Floats2d(
                ops.backprop_softmax(&y_saved, &dy, 1.0)?,
            ))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Standalone softmax activation layer with full Jacobian backpropagation (`softmax_activation.v1`).
#[must_use]
pub fn softmax_activation() -> Model {
    Model::new("softmax_activation", Arc::new(SoftmaxActivationOp))
}

// -----------------------------------------------------------------------------
// Logistic / sigmoid_activation
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct LogisticOp;

impl LayerOp for LogisticOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let y = ctx.ops.sigmoid(&x)?;
        let y_saved = y.clone();
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            Ok(ThincValue::Floats2d(ops.backprop_sigmoid(&dy, &y_saved)?))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Elementwise logistic/sigmoid activation layer matching `thinc.layers.Logistic`.
#[must_use]
pub fn logistic() -> Model {
    Model::new("logistic", Arc::new(LogisticOp))
}

/// Elementwise sigmoid activation layer matching `thinc.layers.sigmoid_activation`.
#[must_use]
pub fn sigmoid_activation() -> Model {
    Model::new("sigmoid_activation", Arc::new(LogisticOp))
}

// -----------------------------------------------------------------------------
// ExpandWindow
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ExpandWindowOp;

impl LayerOp for ExpandWindowOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let n_w =
            usize::try_from(model.get_attr_i64("window_size").unwrap_or(1)).map_err(|_| {
                SpacyError::Tensor(String::from(
                    "expand_window window_size must be non-negative",
                ))
            })?;
        match input {
            ThincValue::Floats2d(x) => {
                let y = ctx.ops.seq2col(&x, n_w, None)?;
                let bp = Backprop::new(move |d_y, _model, ops| {
                    let dy = d_y.into_floats2d()?;
                    Ok(ThincValue::Floats2d(ops.backprop_seq2col(&dy, n_w, None)?))
                });
                Ok((ThincValue::Floats2d(y), bp))
            }
            ThincValue::RaggedF32(r) => {
                let y_data = ctx.ops.seq2col(&r.data, n_w, Some(r.lengths.as_slice()?))?;
                let lengths = r.lengths.clone();
                let bp = Backprop::new(move |d_y, _model, ops| {
                    let dy_r = d_y.into_ragged_f32()?;
                    let dx_data =
                        ops.backprop_seq2col(&dy_r.data, n_w, Some(dy_r.lengths.as_slice()?))?;
                    Ok(ThincValue::RaggedF32(Ragged::new(dx_data, dy_r.lengths)?))
                });
                Ok((ThincValue::RaggedF32(Ragged::new(y_data, lengths)?), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "expand_window expects Floats2d or RaggedF32, got {}",
                other.kind_name()
            ))),
        }
    }
}

/// Sliding context window expansion layer matching `thinc.layers.expand_window`.
#[must_use]
pub fn expand_window(window_size: usize) -> Model {
    let mut m = Model::new("expand_window", Arc::new(ExpandWindowOp));
    m.attrs.insert(
        String::from("window_size"),
        ExtValue::Int(window_size as i64),
    );
    m
}

// -----------------------------------------------------------------------------
// Embed
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct EmbedOp;

impl LayerOp for EmbedOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ids: Vec<i32> = match input {
            ThincValue::Ints1d(a) => a.into_vec()?,
            ThincValue::Ints2d(a) => a.into_vec()?,
            ThincValue::Uints2d(a) => a
                .as_slice()?
                .iter()
                .map(|&v| {
                    i32::try_from(v).map_err(|_| {
                        SpacyError::Tensor(format!("Embed index {v} exceeds i32::MAX"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "Embed expects Ints1d/Ints2d/Uints2d, got {}",
                    other.kind_name()
                )));
            }
        };
        let table = param_2d(model, "E")?;
        let n_v = table.nrows();
        let n_o = table.ncols();
        let mut out_data = Vec::with_capacity(ids.len() * n_o);
        for &raw in &ids {
            let idx = usize::try_from(raw)
                .map_err(|_| SpacyError::Tensor(format!("Embed negative index {raw}")))?;
            let row = table.row(idx).ok_or_else(|| {
                SpacyError::Tensor(format!(
                    "Embed index {idx} out of bounds for table size {n_v}"
                ))
            })?;
            out_data.extend_from_slice(row);
        }
        let mut out = Floats2d::from_vec(ids.len(), n_o, out_data)?;

        let drop_mask = if ctx.is_train {
            if let Some(rate) = model.get_attr_f32("dropout_rate")
                && rate > 0.0
            {
                let mut rng = ctx.rng_for(0xE11B_ED01);
                let mask = rng.dropout_mask(n_o, rate)?;
                out = ctx.ops.apply_dropout(&out, &mask)?;
                Some(mask)
            } else {
                None
            }
        } else {
            None
        };

        let table_shape = table.shape();
        let bp = Backprop::new(move |d_y, model, ops| {
            let mut dy = d_y.into_floats2d()?;
            if let Some(ref mask) = drop_mask {
                dy = ops.apply_dropout(&dy, mask)?;
            }
            let mut d_e = Floats2d::zeros(table_shape[0], table_shape[1])?;
            ops.scatter_add(&mut d_e, &ids, &dy)?;
            model.inc_grad("E", NdArray::from(d_e))?;
            Ok(ThincValue::Ints1d(Ints1d::zeros(ids.len())))
        });
        Ok((ThincValue::Floats2d(out), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_v = model.get_dim("nV")?;
        let n_o = model.get_dim("nO")?;
        if !model.has_param("E") {
            let e = Initializer::default_uniform().init_2d(n_v, n_o, rng)?;
            model.set_param("E", Some(NdArray::from(e)));
        }
        Ok(())
    }
}

/// Fixed-size lookup table embedding layer matching `thinc.layers.Embed` (`"embed"`, param `E`).
#[must_use]
pub fn embed(
    n_o: Option<usize>,
    n_v: Option<usize>,
    column: Option<usize>,
    drop: Option<f64>,
) -> Model {
    let mut m = Model::new("embed", Arc::new(EmbedOp));
    m.register_dim("nO", n_o);
    m.register_dim("nV", n_v);
    m.register_param("E", None);
    if let Some(rate) = drop {
        m.attrs
            .insert(String::from("dropout_rate"), ExtValue::Float(rate));
    }
    if let Some(col) = column {
        m = chain(vec![ints_getitem(col), m]);
    }
    m.attrs.insert(
        String::from("column"),
        match column {
            Some(c) => ExtValue::Int(c as i64),
            None => ExtValue::Null,
        },
    );
    m
}

// -----------------------------------------------------------------------------
// HashEmbed
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct HashEmbedOp;

impl LayerOp for HashEmbedOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ids: Vec<u64> = match input {
            ThincValue::Uints2d(mat) => mat.into_vec()?,
            ThincValue::Ints1d(arr) => arr.as_slice()?.iter().map(|&v| v as u64).collect(),
            ThincValue::Ints2d(mat) => mat.as_slice()?.iter().map(|&v| v as u64).collect(),
            other => {
                return Err(SpacyError::Tensor(format!(
                    "HashEmbed expects Uints2d/Ints1d/Ints2d, got {}",
                    other.kind_name()
                )));
            }
        };
        let table = param_2d(model, "E")?;
        let n_v = table.nrows();
        let n_o = table.ncols();
        if ids.is_empty() {
            return Ok((
                ThincValue::Floats2d(Floats2d::zeros(0, n_o)?),
                Backprop::new(|_d_y, _m, _ops| Ok(ThincValue::Ints1d(Ints1d::zeros(0)))),
            ));
        }
        if n_v == 0 {
            return Err(SpacyError::Tensor(String::from(
                "HashEmbed table must have nV > 0 rows",
            )));
        }
        let seed_i64 = model.get_attr_i64("seed").unwrap_or(0);
        let seed = seed_i64 as u32;
        let hashed = ctx.ops.hash_ids(&ids, seed);
        let n_v_u32 = u32::try_from(n_v)
            .map_err(|_| SpacyError::Tensor(format!("HashEmbed nV={n_v} exceeds u32::MAX")))?;
        let keys_i32: Vec<i32> = hashed
            .as_slice()?
            .iter()
            .map(|&h| (h % n_v_u32) as i32)
            .collect();
        let keys = Ints2d::from_vec(ids.len(), 4, keys_i32)?;
        let mut output = ctx.ops.gather_add(&table, &keys)?;

        let drop_mask = if ctx.is_train {
            if let Some(rate) = model.get_attr_f32("dropout_rate")
                && rate > 0.0
            {
                let mut rng = ctx.rng_for(u64::from(seed) ^ 0x4A54_EBED);
                let mask = rng.dropout_mask(n_o, rate)?;
                output = ctx.ops.apply_dropout(&output, &mask)?;
                Some(mask)
            } else {
                None
            }
        } else {
            None
        };

        let table_shape = table.shape();
        let n_n = ids.len();
        let bp = Backprop::new(move |d_y, model, ops| {
            let mut dy = d_y.into_floats2d()?;
            if let Some(ref mask) = drop_mask {
                dy = ops.apply_dropout(&dy, mask)?;
            }
            let mut d_e = Floats2d::zeros(table_shape[0], table_shape[1])?;
            let ks = keys.as_slice()?;
            let mut col_idx = vec![0_i32; n_n];
            for col in 0..4 {
                for r in 0..n_n {
                    col_idx[r] = ks[r * 4 + col];
                }
                ops.scatter_add(&mut d_e, &col_idx, &dy)?;
            }
            model.inc_grad("E", NdArray::from(d_e))?;
            Ok(ThincValue::Ints1d(Ints1d::zeros(n_n)))
        });
        Ok((ThincValue::Floats2d(output), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let n_v = model.get_dim("nV")?;
        let n_o = model.get_dim("nO")?;
        if !model.has_param("E") {
            let e = Initializer::default_uniform().init_2d(n_v, n_o, rng)?;
            model.set_param("E", Some(NdArray::from(e)));
        }
        Ok(())
    }
}

/// 4-hash bucket embedding layer matching `thinc.layers.HashEmbed` (`"hashembed"`, param `E`).
#[must_use]
pub fn hash_embed(
    n_o: usize,
    n_v: usize,
    seed: u32,
    column: Option<usize>,
    drop: Option<f64>,
) -> Model {
    let mut m = Model::new("hashembed", Arc::new(HashEmbedOp));
    m.register_dim("nO", Some(n_o));
    m.register_dim("nV", Some(n_v));
    m.register_dim("nI", None);
    m.register_param("E", None);
    m.attrs.insert(
        String::from("column"),
        match column {
            Some(c) => ExtValue::Int(c as i64),
            None => ExtValue::Null,
        },
    );
    m.attrs
        .insert(String::from("seed"), ExtValue::Int(i64::from(seed)));
    if let Some(rate) = drop {
        m.attrs
            .insert(String::from("dropout_rate"), ExtValue::Float(rate));
    }
    if let Some(col) = column {
        m = chain(vec![ints_getitem(col), m]);
        m.attrs
            .insert(String::from("column"), ExtValue::Int(col as i64));
    }
    m
}

// -----------------------------------------------------------------------------
// SparseLinear (v1 / v2)
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct SparseLinearOp;

impl LayerOp for SparseLinearOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ThincValue::SparseFeatures {
            keys,
            values,
            lengths,
        } = input
        else {
            return Err(SpacyError::Tensor(format!(
                "SparseLinear expects SparseFeatures, got {}",
                input.kind_name()
            )));
        };
        let n_o = model.get_dim("nO")?;
        let length = model.get_dim("length")?;
        if length == 0 {
            return Err(SpacyError::Tensor(String::from(
                "SparseLinear length must be >= 1",
            )));
        }
        let w = param_1d(model, "W")?;
        let b = param_1d(model, "b")?;
        if w.len() != n_o * length || b.len() != n_o {
            return Err(SpacyError::Tensor(format!(
                "SparseLinear param shape mismatch: W={} (expected {}), b={} (expected {n_o})",
                w.len(),
                n_o * length,
                b.len()
            )));
        }
        let v1_indexing = model.get_attr_bool("v1_indexing").unwrap_or(false);
        let batch_size = lengths.len();
        let mut scores = Floats2d::zeros(batch_size, n_o)?;
        let scores_slice = scores.as_mut_slice()?;
        let ws = w.as_slice()?;
        let bs = b.as_slice()?;
        let vals = values.as_slice()?;
        let len_u32 = u32::try_from(length).map_err(|_| {
            SpacyError::Tensor(format!("SparseLinear length {length} exceeds u32::MAX"))
        })?;

        let mut offset = 0usize;
        for (doc_i, &doc_len_i32) in lengths.as_slice()?.iter().enumerate() {
            let doc_len = usize::try_from(doc_len_i32).map_err(|_| {
                SpacyError::Tensor(format!("SparseLinear negative doc length {doc_len_i32}"))
            })?;
            let dst = &mut scores_slice[doc_i * n_o..(doc_i + 1) * n_o];
            dst.copy_from_slice(bs);
            if offset + doc_len > keys.len() || offset + doc_len > vals.len() {
                return Err(SpacyError::Tensor(String::from(
                    "SparseLinear lengths exceed keys/values buffer",
                )));
            }
            for i in 0..doc_len {
                let key_bytes = keys[offset + i].to_le_bytes();
                let h1 = hash32(&key_bytes, 0);
                let h2 = hash32(&key_bytes, 1);
                let (idx1, idx2) = if v1_indexing {
                    ((h1 & (len_u32 - 1)) as usize, (h2 & (len_u32 - 1)) as usize)
                } else {
                    ((h1 % len_u32) as usize, (h2 % len_u32) as usize)
                };
                let val = vals[offset + i];
                for (clas, score_slot) in dst.iter_mut().enumerate() {
                    if v1_indexing {
                        *score_slot += ws[(idx1 + clas) % ws.len()] * val;
                        *score_slot += ws[(idx2 + clas) % ws.len()] * val;
                    } else {
                        *score_slot += ws[clas * length + idx1] * val;
                        *score_slot += ws[clas * length + idx2] * val;
                    }
                }
            }
            offset += doc_len;
        }

        let bp = Backprop::new(move |d_y, model, _ops| {
            let dy = d_y.into_floats2d()?;
            let mut d_w = vec![0.0_f32; n_o * length];
            let mut d_b = vec![0.0_f32; n_o];
            let dy_slice = dy.as_slice()?;
            let vals = values.as_slice()?;
            let mut offset = 0usize;
            for (doc_i, &doc_len_i32) in lengths.as_slice()?.iter().enumerate() {
                let doc_len = doc_len_i32 as usize;
                let dy_row = &dy_slice[doc_i * n_o..(doc_i + 1) * n_o];
                for (db, &g) in d_b.iter_mut().zip(dy_row.iter()) {
                    *db += g;
                }
                for i in 0..doc_len {
                    let key_bytes = keys[offset + i].to_le_bytes();
                    let h1 = hash32(&key_bytes, 0);
                    let h2 = hash32(&key_bytes, 1);
                    let (idx1, idx2) = if v1_indexing {
                        ((h1 & (len_u32 - 1)) as usize, (h2 & (len_u32 - 1)) as usize)
                    } else {
                        ((h1 % len_u32) as usize, (h2 % len_u32) as usize)
                    };
                    let val = vals[offset + i];
                    for (clas, &g) in dy_row.iter().enumerate() {
                        if v1_indexing {
                            let w_len = d_w.len();
                            d_w[(idx1 + clas) % w_len] += g * val;
                            d_w[(idx2 + clas) % w_len] += g * val;
                        } else {
                            d_w[clas * length + idx1] += g * val;
                            d_w[clas * length + idx2] += g * val;
                        }
                    }
                }
                offset += doc_len;
            }
            model.inc_grad("W", NdArray::from(Floats1d::from_vec(d_w)))?;
            model.inc_grad("b", NdArray::from(Floats1d::from_vec(d_b)))?;
            Ok(ThincValue::SparseFeatures {
                keys,
                values,
                lengths,
            })
        });
        Ok((ThincValue::Floats2d(scores), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let length = model.get_dim("length")?;
        if !model.has_param("W") {
            model.set_param("W", Some(NdArray::from(Floats1d::zeros(n_o * length))));
        }
        if !model.has_param("b") {
            model.set_param("b", Some(NdArray::from(Floats1d::zeros(n_o))));
        }
        Ok(())
    }
}

/// Hashed sparse linear layer (`SparseLinear.v1`, legacy v1 indexing).
#[must_use]
pub fn sparse_linear(n_o: Option<usize>, length: usize) -> Model {
    let mut m = Model::new("sparse_linear", Arc::new(SparseLinearOp));
    m.register_dim("nO", n_o);
    m.register_dim("length", Some(length));
    m.register_param("W", None);
    m.register_param("b", None);
    m.attrs
        .insert(String::from("v1_indexing"), ExtValue::Bool(true));
    m
}

/// Hashed sparse linear layer (`SparseLinear.v2`, modulo indexing matching `TextCatBOW.v3`).
#[must_use]
pub fn sparse_linear_v2(n_o: Option<usize>, length: usize) -> Model {
    let mut m = Model::new("sparse_linear", Arc::new(SparseLinearOp));
    m.register_dim("nO", n_o);
    m.register_dim("length", Some(length));
    m.register_param("W", None);
    m.register_param("b", None);
    m.attrs
        .insert(String::from("v1_indexing"), ExtValue::Bool(false));
    m
}

// -----------------------------------------------------------------------------
// StaticVectors
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct StaticVectorsOp;

impl LayerOp for StaticVectorsOp {
    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let token_count: usize = ctx.docs.iter().map(spacy_core::tokens::doc::Doc::len).sum();
        let n_o = model.get_dim("nO")?;
        if token_count == 0 {
            let empty = Ragged::new(Floats2d::zeros(0, n_o)?, Ints1d::zeros(ctx.docs.len()))?;
            return Ok((ThincValue::RaggedF32(empty), Backprop::empty_docs()));
        }
        let w = param_2d(model, "W")?;
        let vocab = ctx.docs[0].vocab();

        let (v_mat, zero_mask): (Floats2d, Vec<bool>) = vocab.with_vectors(|vecs| {
            let width = vecs.shape().1;
            if width == 0 {
                return Err(SpacyError::domain(
                    "E896",
                    String::from(
                        "There was an error using the static vectors. Ensure that the vectors of the vocab are properly initialized, or set 'include_static_vectors' to False.",
                    ),
                ));
            }
            let key_attr = vecs.attr();
            let mut flat_v = Vec::with_capacity(token_count * width);
            let mut oov_flags = Vec::with_capacity(token_count);
            for doc in ctx.docs {
                let keys = doc.to_array_single(key_attr)?;
                for (tok, key) in doc.iter().zip(keys) {
                    match vecs.mode() {
                        VectorsMode::Default => {
                            if let Ok(row) = vecs.get(key) {
                                flat_v.extend_from_slice(row);
                                oov_flags.push(false);
                            } else {
                                flat_v.extend(std::iter::repeat_n(0.0_f32, width));
                                oov_flags.push(true);
                            }
                        }
                        VectorsMode::Floret => {
                            let row = vecs.get_floret_str(tok.text())?;
                            flat_v.extend_from_slice(&row);
                            oov_flags.push(false);
                        }
                    }
                }
            }
            Ok((Floats2d::from_vec(token_count, width, flat_v)?, oov_flags))
        })??;

        let mut projected = ctx.ops.gemm(&v_mat, &w, false, true).map_err(|_| {
            SpacyError::domain(
                "E896",
                String::from(
                    "There was an error using the static vectors. Ensure that the vectors of the vocab are properly initialized, or set 'include_static_vectors' to False.",
                ),
            )
        })?;
        // Convert OOV rows in default mode to exact 0-vectors (matching staticvectors.py line 69).
        let proj_slice = projected.as_mut_slice()?;
        for (row_idx, &is_oov) in zero_mask.iter().enumerate() {
            if is_oov {
                proj_slice[row_idx * n_o..(row_idx + 1) * n_o].fill(0.0);
            }
        }

        let drop_mask = if ctx.is_train {
            if let Some(rate) = model.get_attr_f32("dropout_rate")
                && rate > 0.0
            {
                let mut rng = ctx.rng_for(0x57A7_1C00);
                let mask = rng.dropout_mask(n_o, rate)?;
                projected = ctx.ops.apply_dropout(&projected, &mask)?;
                Some(mask)
            } else {
                None
            }
        } else {
            None
        };

        let lengths = Ints1d::from_vec(ctx.docs.iter().map(|d| d.len() as i32).collect());
        let out = Ragged::new(projected, lengths)?;
        let bp = Backprop::new(move |d_y, model, ops| {
            let mut dy_data = d_y.into_ragged_f32()?.data;
            if let Some(ref mask) = drop_mask {
                dy_data = ops.apply_dropout(&dy_data, mask)?;
            }
            let d_w = ops.gemm(&dy_data, &v_mat, true, false)?;
            model.inc_grad("W", NdArray::from(d_w))?;
            Ok(ThincValue::DocsInput)
        });
        Ok((ThincValue::RaggedF32(out), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let mut n_m = model.maybe_get_dim("nM");
        let mut n_o = model.maybe_get_dim("nO");
        if !ctx.docs.is_empty() {
            let width = ctx.docs[0].vocab().vectors_length()?;
            if width > 0 {
                n_m = Some(width);
            }
        }
        if let Some(yv) = y
            && let Some(w) = infer_width(yv)
        {
            n_o = Some(w);
        }
        let n_m = n_m.ok_or_else(|| {
            SpacyError::domain(
                "E905",
                String::from(
                    "Cannot initialize StaticVectors layer: nM dimension unset. This dimension refers to the width of the vectors table.",
                ),
            )
        })?;
        let n_o = n_o.ok_or_else(|| {
            SpacyError::domain(
                "E904",
                String::from(
                    "Cannot initialize StaticVectors layer: nO dimension unset. This dimension refers to the output width, after the linear projection has been applied.",
                ),
            )
        })?;
        model.set_dim("nM", n_m, false)?;
        model.set_dim("nO", n_o, false)?;
        if !model.has_param("W") {
            let w = Initializer::GlorotUniform.init_2d(n_o, n_m, rng)?;
            model.set_param("W", Some(NdArray::from(w)));
        }
        Ok(())
    }
}

/// Static word vector projection layer matching `spacy.StaticVectors.v2` (`"static_vectors"`, param `W`).
#[must_use]
pub fn static_vectors(n_o: Option<usize>, n_m: Option<usize>, drop: Option<f64>) -> Model {
    let mut m = Model::new("static_vectors", Arc::new(StaticVectorsOp));
    m.register_dim("nO", n_o);
    m.register_dim("nM", n_m);
    m.register_param("W", None);
    m.attrs.insert(
        String::from("key_attr"),
        ExtValue::String(String::from("ORTH")),
    );
    m.attrs.insert(
        String::from("dropout_rate"),
        match drop {
            Some(r) => ExtValue::Float(r),
            None => ExtValue::Null,
        },
    );
    m
}

// -----------------------------------------------------------------------------
// ParametricAttention (v1 / v2)
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ParametricAttentionOp {
    has_key_transform: bool,
}

impl LayerOp for ParametricAttentionOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let q = param_1d(model, "Q")?;
        let n_o = q.len();
        let x = xr.data;
        let lengths = xr.lengths;
        let q_col = Floats2d::from_vec(n_o, 1, q.as_slice()?.to_vec())?;

        let (keys, key_bp) = if self.has_key_transform {
            let kt = model.layers.first().ok_or_else(|| {
                SpacyError::Internal(String::from("ParametricAttention.v2 missing key_transform"))
            })?;
            let (k_val, bp) = kt.begin_update(ThincValue::Floats2d(x.clone()), ctx)?;
            (k_val.into_floats2d()?, Some(bp))
        } else {
            (x.clone(), None)
        };

        let raw_attn = ctx.ops.gemm(&keys, &q_col, false, false)?;
        let attn = ctx.ops.softmax_sequences(&raw_attn, lengths.as_slice()?)?;

        // output = X * attention (broadcast across columns)
        let nrows = x.nrows();
        let ncols = x.ncols();
        let mut out_data = Vec::with_capacity(x.size());
        let xs = x.as_slice()?;
        let attns = attn.as_slice()?;
        for r in 0..nrows {
            let a = attns[r];
            for c in 0..ncols {
                out_data.push(xs[r * ncols + c] * a);
            }
        }
        let out_mat = Floats2d::from_vec(nrows, ncols, out_data)?;
        let out = Ragged::new(out_mat, lengths.clone())?;

        let bp = Backprop::new(move |d_y, model, ops| {
            let dyr = d_y.into_ragged_f32()?;
            let dy = dyr.data;
            let dys = dy.as_slice()?;
            let xs = x.as_slice()?;
            let attns = attn.as_slice()?;

            let mut d_attn_vec = Vec::with_capacity(nrows);
            let mut d_x_data = Vec::with_capacity(x.size());
            for r in 0..nrows {
                let mut dot_row = 0.0_f64;
                let a = attns[r];
                for c in 0..ncols {
                    let xv = xs[r * ncols + c];
                    let dyv = dys[r * ncols + c];
                    dot_row += f64::from(xv) * f64::from(dyv);
                    d_x_data.push(dyv * a);
                }
                d_attn_vec.push(dot_row as f32);
            }
            let d_attn = Floats2d::from_vec(nrows, 1, d_attn_vec)?;
            let d_raw = ops.backprop_softmax_sequences(&d_attn, &attn, dyr.lengths.as_slice()?)?;
            let d_q_mat = ops.gemm(&keys, &d_raw, true, false)?;
            let d_q = Floats1d::from_vec(d_q_mat.into_vec()?);
            model.inc_grad("Q", NdArray::from(d_q))?;

            // outer(d_raw, Q) -> (nrows, n_o)
            let qs = q.as_slice()?;
            let drs = d_raw.as_slice()?;
            let mut d_keys_data = Vec::with_capacity(nrows * n_o);
            for &dr in drs {
                for &qv in qs {
                    d_keys_data.push(dr * qv);
                }
            }
            let d_keys = Floats2d::from_vec(nrows, n_o, d_keys_data)?;
            let d_x2 = if let Some(kbp) = key_bp {
                let child = model.layers.first_mut().ok_or_else(|| {
                    SpacyError::Internal(String::from(
                        "ParametricAttention.v2 backprop missing key_transform",
                    ))
                })?;
                kbp.apply(ThincValue::Floats2d(d_keys), child, ops)?
                    .into_floats2d()?
            } else {
                d_keys
            };
            let summed = ops.add_f32(&d_x_data, d_x2.as_slice()?)?;
            let d_x = Floats2d::from_vec(nrows, ncols, summed)?;
            Ok(ThincValue::RaggedF32(Ragged::new(d_x, dyr.lengths)?))
        });
        Ok((ThincValue::RaggedF32(out), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nO").is_none()
        {
            model.set_dim("nO", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        if !model.has_param("Q") {
            let q = Initializer::default_uniform().init_1d(n_o, rng)?;
            model.set_param("Q", Some(NdArray::from(q)));
        }
        if self.has_key_transform
            && let Some(kt) = model.layers.first_mut()
        {
            let x_arr = match x {
                Some(ThincValue::RaggedF32(r)) => Some(ThincValue::Floats2d(r.data.clone())),
                _ => None,
            };
            let y_arr = match y {
                Some(ThincValue::RaggedF32(r)) => Some(ThincValue::Floats2d(r.data.clone())),
                _ => None,
            };
            kt.initialize(x_arr.as_ref(), y_arr.as_ref(), ctx, rng)?;
        }
        Ok(())
    }
}

/// Learned query attention over ragged sequences matching `thinc.layers.ParametricAttention.v1` (`"para-attn"`, param `Q`).
#[must_use]
pub fn parametric_attention(n_o: Option<usize>) -> Model {
    let mut m = Model::new(
        "para-attn",
        Arc::new(ParametricAttentionOp {
            has_key_transform: false,
        }),
    );
    m.register_dim("nO", n_o);
    m.register_param("Q", None);
    m
}

/// Parametric attention v2 with optional `key_transform` child layer (`"para-attn"`, ref `"key_transform"`).
#[must_use]
pub fn parametric_attention_v2(n_o: Option<usize>, key_transform: Option<Model>) -> Model {
    let kt = key_transform.unwrap_or_else(noop);
    let mut m = Model::new(
        "para-attn",
        Arc::new(ParametricAttentionOp {
            has_key_transform: true,
        }),
    );
    m.register_dim("nO", n_o);
    m.register_param("Q", None);
    m.layers = vec![kt];
    m.refs.insert(String::from("key_transform"), Some(vec![0]));
    m
}

// -----------------------------------------------------------------------------
// Reduction layers: reduce_sum / reduce_mean / reduce_max / reduce_first / reduce_last
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ReduceSumOp;

impl LayerOp for ReduceSumOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let y = ctx.ops.reduce_sum(&xr.data, xr.lengths.as_slice()?)?;
        let lengths = xr.lengths;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            let dx = ops.backprop_reduce_sum(&dy, lengths.as_slice()?)?;
            Ok(ThincValue::RaggedF32(Ragged::new(dx, lengths)?))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Ragged sequence sum pooling matching `thinc.layers.reduce_sum`.
#[must_use]
pub fn reduce_sum() -> Model {
    Model::new("reduce_sum", Arc::new(ReduceSumOp))
}

#[derive(Debug)]
struct ReduceMeanOp;

impl LayerOp for ReduceMeanOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let y = ctx.ops.reduce_mean(&xr.data, xr.lengths.as_slice()?)?;
        let lengths = xr.lengths;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            let dx = ops.backprop_reduce_mean(&dy, lengths.as_slice()?)?;
            Ok(ThincValue::RaggedF32(Ragged::new(dx, lengths)?))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Ragged sequence mean pooling matching `thinc.layers.reduce_mean`.
#[must_use]
pub fn reduce_mean() -> Model {
    Model::new("reduce_mean", Arc::new(ReduceMeanOp))
}

#[derive(Debug)]
struct ReduceMaxOp;

impl LayerOp for ReduceMaxOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let (y, which) = ctx.ops.reduce_max(&xr.data, xr.lengths.as_slice()?)?;
        let lengths = xr.lengths;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            let dx = ops.backprop_reduce_max(&dy, &which, lengths.as_slice()?)?;
            Ok(ThincValue::RaggedF32(Ragged::new(dx, lengths)?))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Ragged sequence max pooling matching `thinc.layers.reduce_max`.
#[must_use]
pub fn reduce_max() -> Model {
    Model::new("reduce_max", Arc::new(ReduceMaxOp))
}

#[derive(Debug)]
struct ReduceFirstOp;

impl LayerOp for ReduceFirstOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let (y, starts_ends) = ctx.ops.reduce_first(&xr.data, xr.lengths.as_slice()?)?;
        let lengths = xr.lengths;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            let dx = ops.backprop_reduce_first(&dy, starts_ends.as_slice()?)?;
            Ok(ThincValue::RaggedF32(Ragged::new(dx, lengths)?))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Select the first element of each ragged sequence matching `thinc.layers.reduce_first`.
#[must_use]
pub fn reduce_first() -> Model {
    Model::new("reduce_first", Arc::new(ReduceFirstOp))
}

#[derive(Debug)]
struct ReduceLastOp;

impl LayerOp for ReduceLastOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let (y, lasts) = ctx.ops.reduce_last(&xr.data, xr.lengths.as_slice()?)?;
        let lengths = xr.lengths;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy = d_y.into_floats2d()?;
            let dx = ops.backprop_reduce_last(&dy, lasts.as_slice()?)?;
            Ok(ThincValue::RaggedF32(Ragged::new(dx, lengths)?))
        });
        Ok((ThincValue::Floats2d(y), bp))
    }
}

/// Select the last element of each ragged sequence matching `thinc.layers.reduce_last`.
#[must_use]
pub fn reduce_last() -> Model {
    Model::new("reduce_last", Arc::new(ReduceLastOp))
}

// -----------------------------------------------------------------------------
// Container conversions: List2Array, Array2List, List2Ragged, Ragged2List, List2Padded, Padded2List
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct List2ArrayOp;

impl LayerOp for List2ArrayOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        match input {
            ThincValue::Floats2dList(xs) => {
                let (flat, lens) = flatten_f32_list(&xs, 0)?;
                let bp = Backprop::new(move |d_y, _model, _ops| {
                    let dy = d_y.into_floats2d()?;
                    Ok(ThincValue::Floats2dList(unflatten_f32_list(&dy, &lens, 0)?))
                });
                Ok((ThincValue::Floats2d(flat), bp))
            }
            ThincValue::Uints2dList(xs) => {
                let (flat, lens) = flatten_u64_list(&xs)?;
                let bp = Backprop::new(move |_d_y, _model, _ops| {
                    let zeros = lens
                        .iter()
                        .map(|&l| spacy_tensor::Uints2d::zeros(l, 0))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(ThincValue::Uints2dList(zeros))
                });
                Ok((ThincValue::Uints2d(flat), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "list2array expects Floats2dList or Uints2dList, got {}",
                other.kind_name()
            ))),
        }
    }
}

/// Flatten a list of 2D arrays into a single 2D array (`thinc.layers.list2array`).
#[must_use]
pub fn list2array() -> Model {
    Model::new("list2array", Arc::new(List2ArrayOp))
}

#[derive(Debug)]
struct Array2ListOp;

impl LayerOp for Array2ListOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let flat = input.into_floats2d()?;
        let lengths: Vec<usize> = if !ctx.docs.is_empty() {
            ctx.docs
                .iter()
                .map(spacy_core::tokens::doc::Doc::len)
                .collect()
        } else {
            vec![flat.nrows()]
        };
        let list = unflatten_f32_list(&flat, &lengths, 0)?;
        let bp = Backprop::new(move |d_y, _model, _ops| {
            let dy_list = d_y.into_floats2d_list()?;
            let (dy_flat, _) = flatten_f32_list(&dy_list, 0)?;
            Ok(ThincValue::Floats2d(dy_flat))
        });
        Ok((ThincValue::Floats2dList(list), bp))
    }
}

/// Split a flat 2D array into a list of per-document 2D arrays (`array2list`).
#[must_use]
pub fn array2list() -> Model {
    Model::new("array2list", Arc::new(Array2ListOp))
}

#[derive(Debug)]
struct List2RaggedOp;

impl LayerOp for List2RaggedOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        match input {
            ThincValue::Floats2dList(xs) => {
                let (flat, lens) = flatten_f32_list(&xs, 0)?;
                let lengths = Ints1d::from_vec(lens.iter().map(|&l| l as i32).collect());
                let out = Ragged::new(flat, lengths)?;
                let bp = Backprop::new(move |d_y, _model, _ops| {
                    let dyr = d_y.into_ragged_f32()?;
                    let dy_lens: Vec<usize> = dyr
                        .lengths
                        .as_slice()?
                        .iter()
                        .map(|&l| l as usize)
                        .collect();
                    Ok(ThincValue::Floats2dList(unflatten_f32_list(
                        &dyr.data, &dy_lens, 0,
                    )?))
                });
                Ok((ThincValue::RaggedF32(out), bp))
            }
            ThincValue::Uints2dList(xs) => {
                let (flat, lens) = flatten_u64_list(&xs)?;
                let lengths = Ints1d::from_vec(lens.iter().map(|&l| l as i32).collect());
                let out = Ragged::new(flat, lengths)?;
                let bp = Backprop::new(move |_d_y, _model, _ops| {
                    let zeros = unflatten_u64_list(
                        &spacy_tensor::Uints2d::zeros(lens.iter().sum(), 0)?,
                        &lens,
                    )?;
                    Ok(ThincValue::Uints2dList(zeros))
                });
                Ok((ThincValue::RaggedU64(out), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "list2ragged expects Floats2dList or Uints2dList, got {}",
                other.kind_name()
            ))),
        }
    }
}

/// Convert a list of 2D arrays into a [`Ragged`] batch (`thinc.layers.list2ragged`).
#[must_use]
pub fn list2ragged() -> Model {
    Model::new("list2ragged", Arc::new(List2RaggedOp))
}

#[derive(Debug)]
struct Ragged2ListOp;

impl LayerOp for Ragged2ListOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xr = input.into_ragged_f32()?;
        let lens: Vec<usize> = xr.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
        let list = unflatten_f32_list(&xr.data, &lens, 0)?;
        let bp = Backprop::new(move |d_y, _model, _ops| {
            let dy_list = d_y.into_floats2d_list()?;
            let (flat, dy_lens) = flatten_f32_list(&dy_list, 0)?;
            let lengths = Ints1d::from_vec(dy_lens.into_iter().map(|l| l as i32).collect());
            Ok(ThincValue::RaggedF32(Ragged::new(flat, lengths)?))
        });
        Ok((ThincValue::Floats2dList(list), bp))
    }
}

/// Convert a [`Ragged<f32>`] batch back into a list of 2D arrays (`thinc.layers.ragged2list`).
#[must_use]
pub fn ragged2list() -> Model {
    Model::new("ragged2list", Arc::new(Ragged2ListOp))
}

#[derive(Debug)]
struct List2PaddedOp;

impl LayerOp for List2PaddedOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xs = input.into_floats2d_list()?;
        let padded = ctx.ops.list2padded(&xs)?;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dyp = d_y.into_padded_f32()?;
            Ok(ThincValue::Floats2dList(ops.padded2list(&dyp)?))
        });
        Ok((ThincValue::PaddedF32(padded), bp))
    }
}

/// Convert a list of 2D arrays into a [`spacy_tensor::Padded<f32>`] (`thinc.layers.list2padded`).
#[must_use]
pub fn list2padded() -> Model {
    Model::new("list2padded", Arc::new(List2PaddedOp))
}

#[derive(Debug)]
struct Padded2ListOp;

impl LayerOp for Padded2ListOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let xp = input.into_padded_f32()?;
        let list = ctx.ops.padded2list(&xp)?;
        let bp = Backprop::new(move |d_y, _model, ops| {
            let dy_list = d_y.into_floats2d_list()?;
            Ok(ThincValue::PaddedF32(ops.list2padded(&dy_list)?))
        });
        Ok((ThincValue::Floats2dList(list), bp))
    }
}

/// Convert a [`spacy_tensor::Padded<f32>`] back into a list of 2D arrays (`thinc.layers.padded2list`).
#[must_use]
pub fn padded2list() -> Model {
    Model::new("padded2list", Arc::new(Padded2ListOp))
}

// -----------------------------------------------------------------------------
// resizable container
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ResizableOp;

impl LayerOp for ResizableOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let child = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("resizable missing inner layer")))?;
        let (y, inner_bp) = child.begin_update(input, ctx)?;
        let bp = Backprop::new(move |d_y, model, ops| {
            let child = model.layers.first_mut().ok_or_else(|| {
                SpacyError::Internal(String::from("resizable backprop missing inner layer"))
            })?;
            inner_bp.apply(d_y, child, ops)
        });
        Ok((y, bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(child) = model.layers.first_mut() {
            child.initialize(x, y, ctx, rng)?;
            model.dims = child.dims.clone();
        }
        Ok(())
    }
}

/// Container marking `layer` as dynamically resizable when new output labels are added (`thinc.layers.resizable`).
#[must_use]
pub fn resizable(layer: Model, fill_b: f64) -> Model {
    let mut m = Model::new(format!("resizable({})", layer.name), Arc::new(ResizableOp));
    m.dims = layer.dims.clone();
    m.attrs
        .insert(String::from("resizable_fill_b"), ExtValue::Float(fill_b));
    m.attrs
        .insert(String::from("is_resizable"), ExtValue::Bool(true));
    m.layers = vec![layer];
    m
}

/// Resize a `resizable` layer (or a `Model` containing `"output_layer"` inside a `resizable` wrapper)
/// to `new_n_o`, preserving existing weights and filling new rows with `0.0` (W) / `fill_b` (b).
pub fn resize_layer_output(layer: &mut Model, new_n_o: usize, fill_b: f32) -> Result<()> {
    let old_no = layer.maybe_get_dim("nO");
    if old_no == Some(new_n_o) {
        return Ok(());
    }
    layer.dims.insert(String::from("nO"), Some(new_n_o));

    // Resize 2D W / 1D W (SparseLinear) and 1D b when already allocated.
    if let Some(Some(old_w)) = layer.params.get("W").cloned() {
        let old_shape = old_w.shape();
        let old_slice = old_w
            .as_f32_slice()
            .ok_or_else(|| SpacyError::Tensor(String::from("resizable W is not f32")))?;
        if old_shape.len() == 2 {
            let old_rows = old_shape[0];
            let cols = old_shape[1];
            let mut new_data = vec![0.0_f32; new_n_o * cols];
            let copy_rows = old_rows.min(new_n_o);
            new_data[..copy_rows * cols].copy_from_slice(&old_slice[..copy_rows * cols]);
            layer.set_param(
                "W",
                Some(NdArray::from(Floats2d::from_vec(new_n_o, cols, new_data)?)),
            );
        } else if old_shape.len() == 1
            && let Some(length) = layer.maybe_get_dim("length")
        {
            let mut new_data = vec![0.0_f32; new_n_o * length];
            let copy_len = old_slice.len().min(new_data.len());
            new_data[..copy_len].copy_from_slice(&old_slice[..copy_len]);
            layer.set_param("W", Some(NdArray::from(Floats1d::from_vec(new_data))));
        }
    }
    if let Some(Some(old_b)) = layer.params.get("b").cloned() {
        let old_slice = old_b
            .as_f32_slice()
            .ok_or_else(|| SpacyError::Tensor(String::from("resizable b is not f32")))?;
        let mut new_b = vec![fill_b; new_n_o];
        let copy_len = old_slice.len().min(new_n_o);
        new_b[..copy_len].copy_from_slice(&old_slice[..copy_len]);
        layer.set_param("b", Some(NdArray::from(Floats1d::from_vec(new_b))));
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// PrecomputableAffine (`spacy.PrecomputableAffine.v1`, DQ-147)
// -----------------------------------------------------------------------------

// DD:DQ-147 — Implement PrecomputableAffine layer with W[nF,nO,nP,nI], b[nO,nP], pad[1,nF,nO,nP] and full backpropagation.

#[derive(Debug)]
struct PrecomputableAffineOp;

impl LayerOp for PrecomputableAffineOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let x = input.into_floats2d()?;
        let w = param_4d(model, "W")?;
        let pad = param_4d(model, "pad")?;
        let [n_f, n_o, n_p, n_i] = w.shape();
        if x.ncols() != n_i {
            return Err(SpacyError::Tensor(format!(
                "precomputable_affine input width {} != W nI {n_i}",
                x.ncols()
            )));
        }
        let flat_out = n_f
            .checked_mul(n_o)
            .and_then(|v| v.checked_mul(n_p))
            .ok_or_else(|| {
                SpacyError::Tensor(String::from(
                    "precomputable_affine output dimension overflow",
                ))
            })?;
        if pad.size() != flat_out {
            return Err(SpacyError::Tensor(format!(
                "precomputable_affine pad size {} != nF*nO*nP ({flat_out})",
                pad.size()
            )));
        }

        let n_tokens = x.nrows();
        let w_2d = Floats2d::from_vec(flat_out, n_i, w.as_slice()?.to_vec())?;
        let mut out_data = Vec::with_capacity((n_tokens + 1) * flat_out);
        out_data.extend_from_slice(pad.as_slice()?);
        if n_tokens > 0 {
            let proj = ctx.ops.gemm(&x, &w_2d, false, true)?;
            out_data.extend_from_slice(proj.as_slice()?);
        }
        Ok(ThincValue::Floats2d(Floats2d::from_vec(
            n_tokens + 1,
            flat_out,
            out_data,
        )?))
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let w = param_4d(model, "W")?;
        let pad = param_4d(model, "pad")?;
        let [n_f, n_o, n_p, n_i] = w.shape();
        if x.ncols() != n_i {
            return Err(SpacyError::Tensor(format!(
                "precomputable_affine input width {} != W nI {n_i}",
                x.ncols()
            )));
        }
        let flat_out = n_f
            .checked_mul(n_o)
            .and_then(|v| v.checked_mul(n_p))
            .ok_or_else(|| {
                SpacyError::Tensor(String::from(
                    "precomputable_affine output dimension overflow",
                ))
            })?;
        if pad.size() != flat_out {
            return Err(SpacyError::Tensor(format!(
                "precomputable_affine pad size {} != nF*nO*nP ({flat_out})",
                pad.size()
            )));
        }

        let n_tokens = x.nrows();
        let w_2d = Floats2d::from_vec(flat_out, n_i, w.as_slice()?.to_vec())?;
        let mut out_data = Vec::with_capacity((n_tokens + 1) * flat_out);
        out_data.extend_from_slice(pad.as_slice()?);
        if n_tokens > 0 {
            let proj = ctx.ops.gemm(&x, &w_2d, false, true)?;
            out_data.extend_from_slice(proj.as_slice()?);
        }
        let yf = Floats2d::from_vec(n_tokens + 1, flat_out, out_data)?;

        let bp = Backprop::new(move |d_y, model, ops| {
            let dy = d_y.into_floats2d()?;
            if dy.nrows() != n_tokens + 1 || dy.ncols() != flat_out {
                return Err(SpacyError::Tensor(format!(
                    "precomputable_affine backprop shape {:?} != expected ({}, {flat_out})",
                    dy.shape(),
                    n_tokens + 1
                )));
            }
            let dy_slice = dy.as_slice()?;
            let d_pad = Floats4d::from_vec(1, n_f, n_o, n_p, dy_slice[..flat_out].to_vec())?;
            model.inc_grad("pad", NdArray::from(d_pad))?;

            let d_x = if n_tokens > 0 {
                let dy_toks =
                    Floats2d::from_vec(n_tokens, flat_out, dy_slice[flat_out..].to_vec())?;
                let d_w_2d = ops.gemm(&dy_toks, &x, true, false)?;
                let d_w = Floats4d::from_vec(n_f, n_o, n_p, n_i, d_w_2d.into_vec()?)?;
                model.inc_grad("W", NdArray::from(d_w))?;
                ops.gemm(&dy_toks, &w_2d, false, false)?
            } else {
                let zero_w = Floats4d::zeros(n_f, n_o, n_p, n_i)?;
                model.inc_grad("W", NdArray::from(zero_w))?;
                Floats2d::zeros(0, n_i)?
            };
            Ok(ThincValue::Floats2d(d_x))
        });
        Ok((ThincValue::Floats2d(yf), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        if let Some(xv) = x
            && let Some(w) = infer_width(xv)
            && model.maybe_get_dim("nI").is_none()
        {
            model.set_dim("nI", w, false)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        let n_f = model.get_dim("nF")?;
        let n_p = model.get_dim("nP")?;

        if !model.has_param("W") {
            let flat_out = n_f
                .checked_mul(n_o)
                .and_then(|v| v.checked_mul(n_p))
                .ok_or_else(|| {
                    SpacyError::Tensor(String::from("precomputable_affine dimension overflow"))
                })?;
            let w_2d = Initializer::GlorotUniform.init_2d(flat_out, n_i, rng)?;
            let w_4d = Floats4d::from_vec(n_f, n_o, n_p, n_i, w_2d.into_vec()?)?;
            model.set_param("W", Some(NdArray::from(w_4d)));
        }
        if !model.has_param("b") {
            model.set_param("b", Some(NdArray::from(Floats2d::zeros(n_o, n_p)?)));
        }
        if !model.has_param("pad") {
            model.set_param(
                "pad",
                Some(NdArray::from(Floats4d::zeros(1, n_f, n_o, n_p)?)),
            );
        }
        Ok(())
    }
}

/// Precomputable affine projection layer matching `spacy.PrecomputableAffine.v1` (`DQ-147`).
///
/// Stores `W: Floats4d[nF, nO, nP, nI]`, `b: Floats2d[nO, nP]`, and `pad: Floats4d[1, nF, nO, nP]`.
/// Forward computes `[pad; X @ W_2d^T]` of shape `(n_tokens + 1, nF * nO * nP)` for
/// zero-copy state-feature gathering inside [`crate::models::parser::ParserStepModel`].
#[must_use]
pub fn precomputable_affine(
    n_o: Option<usize>,
    n_i: Option<usize>,
    n_f: Option<usize>,
    n_p: Option<usize>,
) -> Model {
    let mut m = Model::new("precomputable_affine", Arc::new(PrecomputableAffineOp));
    m.register_dim("nO", n_o);
    m.register_dim("nI", n_i);
    m.register_dim("nF", n_f);
    m.register_dim("nP", n_p);
    m.register_param("W", None);
    m.register_param("b", None);
    m.register_param("pad", None);
    m.attrs
        .insert(String::from("dropout_rate"), ExtValue::Float(0.0));
    m
}
