//! Functional model combinators matching `thinc.layers` (`DQ-130`).
//!
//! Includes `chain`, `concatenate`, `residual`, `add`, `clone_layer`, `with_array`,
//! `with_list`, `with_ragged`, `with_padded`, `with_flatten`, `with_getitem`, and `map_list`.

use std::sync::Arc;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Ints1d, Ops, Ragged, Uints2d};

use crate::thinc::layers::noop;
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use crate::thinc::random::Rng;

// DD:DQ-130 — Implement core Thinc combinators (chain, concatenate, residual, add, clone, with_*, map_list) preserving node names and refs.

// -----------------------------------------------------------------------------
// Value arithmetic / flatten helpers
// -----------------------------------------------------------------------------

pub(crate) fn add_thinc_values(
    a: &ThincValue,
    b: &ThincValue,
    ops: &dyn Ops,
) -> Result<ThincValue> {
    match (a, b) {
        (ThincValue::Floats2d(x), ThincValue::Floats2d(y)) => {
            if x.shape() != y.shape() {
                return Err(SpacyError::Tensor(format!(
                    "cannot add Floats2d shapes {:?} and {:?}",
                    x.shape(),
                    y.shape()
                )));
            }
            let sum = ops.add_f32(x.as_slice()?, y.as_slice()?)?;
            Ok(ThincValue::Floats2d(Floats2d::from_vec(
                x.nrows(),
                x.ncols(),
                sum,
            )?))
        }
        (ThincValue::RaggedF32(x), ThincValue::RaggedF32(y)) => {
            if x.data.shape() != y.data.shape() || x.lengths != y.lengths {
                return Err(SpacyError::Tensor(String::from(
                    "cannot add RaggedF32 values with differing shapes or lengths",
                )));
            }
            let sum = ops.add_f32(x.data.as_slice()?, y.data.as_slice()?)?;
            let data = Floats2d::from_vec(x.data.nrows(), x.data.ncols(), sum)?;
            Ok(ThincValue::RaggedF32(Ragged::new(data, x.lengths.clone())?))
        }
        (ThincValue::Floats2dList(xs), ThincValue::Floats2dList(ys)) => {
            if xs.len() != ys.len() {
                return Err(SpacyError::Tensor(format!(
                    "cannot add Floats2dList of lengths {} and {}",
                    xs.len(),
                    ys.len()
                )));
            }
            let mut out = Vec::with_capacity(xs.len());
            for (x, y) in xs.iter().zip(ys.iter()) {
                if x.shape() != y.shape() {
                    return Err(SpacyError::Tensor(format!(
                        "cannot add Floats2dList item shapes {:?} and {:?}",
                        x.shape(),
                        y.shape()
                    )));
                }
                let sum = ops.add_f32(x.as_slice()?, y.as_slice()?)?;
                out.push(Floats2d::from_vec(x.nrows(), x.ncols(), sum)?);
            }
            Ok(ThincValue::Floats2dList(out))
        }
        (ThincValue::DocsInput, _) | (_, ThincValue::DocsInput) => Ok(ThincValue::DocsInput),
        (ThincValue::Ints1d(x), ThincValue::Ints1d(_)) => Ok(ThincValue::Ints1d(x.clone())),
        (ThincValue::Ints2d(x), ThincValue::Ints2d(_)) => Ok(ThincValue::Ints2d(x.clone())),
        (ThincValue::Uints2d(x), ThincValue::Uints2d(_)) => Ok(ThincValue::Uints2d(x.clone())),
        (ThincValue::Uints2dList(x), ThincValue::Uints2dList(_)) => {
            Ok(ThincValue::Uints2dList(x.clone()))
        }
        (lhs, rhs) => Err(SpacyError::Tensor(format!(
            "unsupported addition between {} and {}",
            lhs.kind_name(),
            rhs.kind_name()
        ))),
    }
}

pub(crate) fn flatten_f32_list(xs: &[Floats2d], pad: usize) -> Result<(Floats2d, Vec<usize>)> {
    let lengths: Vec<usize> = xs.iter().map(Floats2d::nrows).collect();
    if xs.is_empty() {
        return Ok((Floats2d::zeros(0, 0)?, lengths));
    }
    let width = xs[0].ncols();
    for x in xs {
        if x.ncols() != width {
            return Err(SpacyError::Tensor(format!(
                "flatten_f32_list width mismatch: expected {width}, got {}",
                x.ncols()
            )));
        }
    }
    let non_empty_count = xs.iter().filter(|x| !x.is_empty()).count();
    if non_empty_count == 0 {
        return Ok((Floats2d::zeros(0, width)?, lengths));
    }
    let mut total_rows: usize = xs.iter().map(Floats2d::nrows).sum();
    if pad > 0 {
        total_rows += pad * (non_empty_count + 1);
    }
    let mut data = Vec::with_capacity(total_rows * width);
    if pad > 0 {
        for x in xs {
            if x.is_empty() {
                continue;
            }
            data.extend(std::iter::repeat_n(0.0_f32, pad * width));
            data.extend_from_slice(x.as_slice()?);
        }
        data.extend(std::iter::repeat_n(0.0_f32, pad * width));
    } else {
        for x in xs {
            data.extend_from_slice(x.as_slice()?);
        }
    }
    Ok((Floats2d::from_vec(total_rows, width, data)?, lengths))
}

pub(crate) fn unflatten_f32_list(
    flat: &Floats2d,
    lengths: &[usize],
    pad: usize,
) -> Result<Vec<Floats2d>> {
    let width = flat.ncols();
    let src = flat.as_slice()?;
    let mut out = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for &len in lengths {
        if len == 0 {
            out.push(Floats2d::zeros(0, width)?);
            continue;
        }
        if pad > 0 {
            offset += pad;
        }
        if offset + len > flat.nrows() {
            return Err(SpacyError::Tensor(format!(
                "unflatten_f32_list offset {} + len {len} exceeds flat rows {}",
                offset,
                flat.nrows()
            )));
        }
        let start = offset * width;
        let end = (offset + len) * width;
        out.push(Floats2d::from_vec(len, width, src[start..end].to_vec())?);
        offset += len;
    }
    Ok(out)
}

pub(crate) fn flatten_u64_list(xs: &[Uints2d]) -> Result<(Uints2d, Vec<usize>)> {
    let lengths: Vec<usize> = xs.iter().map(Uints2d::nrows).collect();
    if xs.is_empty() {
        return Ok((Uints2d::zeros(0, 0)?, lengths));
    }
    let width = xs[0].ncols();
    let total_rows: usize = lengths.iter().sum();
    let mut data = Vec::with_capacity(total_rows * width);
    for x in xs {
        if x.ncols() != width {
            return Err(SpacyError::Tensor(format!(
                "flatten_u64_list width mismatch: expected {width}, got {}",
                x.ncols()
            )));
        }
        data.extend_from_slice(x.as_slice()?);
    }
    Ok((Uints2d::from_vec(total_rows, width, data)?, lengths))
}

pub(crate) fn unflatten_u64_list(flat: &Uints2d, lengths: &[usize]) -> Result<Vec<Uints2d>> {
    let width = flat.ncols();
    let src = flat.as_slice()?;
    let mut out = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for &len in lengths {
        if offset + len > flat.nrows() {
            return Err(SpacyError::Tensor(String::from(
                "unflatten_u64_list out of bounds",
            )));
        }
        let start = offset * width;
        let end = (offset + len) * width;
        out.push(Uints2d::from_vec(len, width, src[start..end].to_vec())?);
        offset += len;
    }
    Ok(out)
}

fn hstack_f32_matrices(mats: &[Floats2d]) -> Result<(Floats2d, Vec<usize>)> {
    if mats.is_empty() {
        return Ok((Floats2d::empty(), Vec::new()));
    }
    let nrows = mats[0].nrows();
    let mut widths = Vec::with_capacity(mats.len());
    let mut total_cols = 0usize;
    for m in mats {
        if m.nrows() != nrows {
            return Err(SpacyError::Tensor(format!(
                "concatenate row mismatch: expected {nrows}, got {}",
                m.nrows()
            )));
        }
        widths.push(m.ncols());
        total_cols += m.ncols();
    }
    let mut data = Vec::with_capacity(nrows * total_cols);
    for r in 0..nrows {
        for m in mats {
            if let Some(row) = m.row(r) {
                data.extend_from_slice(row);
            }
        }
    }
    Ok((Floats2d::from_vec(nrows, total_cols, data)?, widths))
}

fn hsplit_f32_matrix(mat: &Floats2d, widths: &[usize]) -> Result<Vec<Floats2d>> {
    let nrows = mat.nrows();
    let expected_cols: usize = widths.iter().sum();
    if mat.ncols() != expected_cols {
        return Err(SpacyError::Tensor(format!(
            "concatenate backprop column mismatch: expected {expected_cols}, got {}",
            mat.ncols()
        )));
    }
    let mut buffers: Vec<Vec<f32>> = widths
        .iter()
        .map(|&w| Vec::with_capacity(nrows * w))
        .collect();
    for r in 0..nrows {
        let row = mat
            .row(r)
            .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
        let mut col = 0usize;
        for (i, &w) in widths.iter().enumerate() {
            buffers[i].extend_from_slice(&row[col..col + w]);
            col += w;
        }
    }
    let mut out = Vec::with_capacity(widths.len());
    for (buf, &w) in buffers.into_iter().zip(widths.iter()) {
        out.push(Floats2d::from_vec(nrows, w, buf)?);
    }
    Ok(out)
}

// -----------------------------------------------------------------------------
// chain
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ChainOp;

impl LayerOp for ChainOp {
    fn forward(
        &self,
        model: &Model,
        mut input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        for layer in &model.layers {
            input = layer.predict(input, ctx)?;
        }
        Ok(input)
    }

    fn begin_update(
        &self,
        model: &Model,
        mut input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let mut callbacks = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let (out, bp) = layer.begin_update(input, ctx)?;
            callbacks.push(bp);
            input = out;
        }
        let bp = Backprop::new(move |mut d_y, model, ops| {
            for (idx, cb) in callbacks.into_iter().enumerate().rev() {
                let child = model.layers.get_mut(idx).ok_or_else(|| {
                    SpacyError::Internal(format!("chain backprop missing layer {idx}"))
                })?;
                d_y = cb.apply(d_y, child, ops)?;
            }
            Ok(d_y)
        });
        Ok((input, bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let n = model.layers.len();
        if n == 0 {
            return Ok(());
        }
        if let Some(ni) = model.maybe_get_dim("nI")
            && model.layers[0].maybe_get_dim("nI").is_none()
        {
            if model.layers[0].has_dim("nI").is_none() {
                model.layers[0].set_dim("nI", ni, true)?;
            } else {
                model.layers[0].dims.insert(String::from("nI"), Some(ni));
            }
        }
        let mut cur_x: Option<ThincValue> = x.cloned();
        for i in 0..n {
            let is_last = i + 1 == n;
            let y_arg = if is_last { y } else { None };
            model.layers[i].initialize(cur_x.as_ref(), y_arg, ctx, rng)?;
            if !is_last && let Some(prev_x) = cur_x {
                cur_x = Some(model.layers[i].predict(prev_x, ctx)?);
            }
        }
        if let Some(first_ni) = model.layers[0].maybe_get_dim("nI")
            && model.has_dim("nI") != Some(false)
        {
            model.dims.insert(String::from("nI"), Some(first_ni));
        }
        if let Some(last_no) = model.layers[n - 1].maybe_get_dim("nO") {
            model.dims.insert(String::from("nO"), Some(last_no));
        }
        Ok(())
    }
}

/// Sequentially compose `layers` (`layer0 >> layer1 >> ...`), matching `thinc.layers.chain`.
#[must_use]
pub fn chain(layers: Vec<Model>) -> Model {
    let name = layers
        .iter()
        .map(|l| l.name.as_str())
        .collect::<Vec<_>>()
        .join(">>");
    let mut m = Model::new(name, Arc::new(ChainOp));
    m.register_dim("nO", None);
    if let Some(first) = layers.first() {
        match first.has_dim("nI") {
            Some(true) => m.register_dim("nI", first.maybe_get_dim("nI")),
            None => m.register_dim("nI", None),
            Some(false) => {}
        }
    }
    if let Some(last) = layers.last()
        && let Some(no) = last.maybe_get_dim("nO")
    {
        m.dims.insert(String::from("nO"), Some(no));
    }
    m.layers = layers;
    m
}

// -----------------------------------------------------------------------------
// concatenate
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ConcatenateOp;

impl LayerOp for ConcatenateOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let (out, _bp) = self.begin_update(model, input, ctx)?;
        Ok(out)
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if model.layers.is_empty() {
            return Ok((input, Backprop::identity()));
        }
        let mut outs = Vec::with_capacity(model.layers.len());
        let mut cbs = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let (y, bp) = layer.begin_update(input.clone(), ctx)?;
            outs.push(y);
            cbs.push(bp);
        }

        match &outs[0] {
            ThincValue::Floats2d(_) => {
                let mut mats = Vec::with_capacity(outs.len());
                for o in outs {
                    mats.push(o.into_floats2d()?);
                }
                let (merged, widths) = hstack_f32_matrices(&mats)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_mat = d_y.into_floats2d()?;
                    let splits = hsplit_f32_matrix(&dy_mat, &widths)?;
                    let mut acc: Option<ThincValue> = None;
                    for ((idx, cb), split) in cbs.into_iter().enumerate().zip(splits) {
                        let child = model.layers.get_mut(idx).ok_or_else(|| {
                            SpacyError::Internal(format!("concatenate missing layer {idx}"))
                        })?;
                        let dx = cb.apply(ThincValue::Floats2d(split), child, ops)?;
                        acc = match acc {
                            None => Some(dx),
                            Some(prev) => Some(add_thinc_values(&prev, &dx, ops)?),
                        };
                    }
                    acc.ok_or_else(|| SpacyError::Internal(String::from("empty concatenate")))
                });
                Ok((ThincValue::Floats2d(merged), bp))
            }
            ThincValue::RaggedF32(first_r) => {
                let lengths = first_r.lengths.clone();
                let mut mats = Vec::with_capacity(outs.len());
                for o in outs {
                    let r = o.into_ragged_f32()?;
                    if r.lengths != lengths {
                        return Err(SpacyError::Tensor(String::from(
                            "concatenate RaggedF32 branches have mismatched lengths",
                        )));
                    }
                    mats.push(r.data);
                }
                let (merged_data, widths) = hstack_f32_matrices(&mats)?;
                let merged = Ragged::new(merged_data, lengths.clone())?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_r = d_y.into_ragged_f32()?;
                    let splits = hsplit_f32_matrix(&dy_r.data, &widths)?;
                    let mut acc: Option<ThincValue> = None;
                    for ((idx, cb), split) in cbs.into_iter().enumerate().zip(splits) {
                        let child = model.layers.get_mut(idx).ok_or_else(|| {
                            SpacyError::Internal(format!("concatenate missing layer {idx}"))
                        })?;
                        let branch_dy = Ragged::new(split, dy_r.lengths.clone())?;
                        let dx = cb.apply(ThincValue::RaggedF32(branch_dy), child, ops)?;
                        acc = match acc {
                            None => Some(dx),
                            Some(prev) => Some(add_thinc_values(&prev, &dx, ops)?),
                        };
                    }
                    acc.ok_or_else(|| SpacyError::Internal(String::from("empty concatenate")))
                });
                Ok((ThincValue::RaggedF32(merged), bp))
            }
            ThincValue::Floats2dList(first_list) => {
                let n_docs = first_list.len();
                let mut lists: Vec<Vec<Floats2d>> = Vec::with_capacity(outs.len());
                for o in outs {
                    let lst = o.into_floats2d_list()?;
                    if lst.len() != n_docs {
                        return Err(SpacyError::Tensor(String::from(
                            "concatenate Floats2dList branches have mismatched batch lengths",
                        )));
                    }
                    lists.push(lst);
                }
                let mut merged_docs = Vec::with_capacity(n_docs);
                let mut per_doc_widths = Vec::with_capacity(n_docs);
                for doc_i in 0..n_docs {
                    let doc_mats: Vec<Floats2d> =
                        lists.iter().map(|branch| branch[doc_i].clone()).collect();
                    let (h, ws) = hstack_f32_matrices(&doc_mats)?;
                    merged_docs.push(h);
                    per_doc_widths.push(ws);
                }
                let n_branches = cbs.len();
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_docs = d_y.into_floats2d_list()?;
                    let mut branch_dys: Vec<Vec<Floats2d>> =
                        vec![Vec::with_capacity(dy_docs.len()); n_branches];
                    for (doc_dy, widths) in dy_docs.iter().zip(per_doc_widths.iter()) {
                        let splits = hsplit_f32_matrix(doc_dy, widths)?;
                        for (b_idx, split) in splits.into_iter().enumerate() {
                            branch_dys[b_idx].push(split);
                        }
                    }
                    let mut acc: Option<ThincValue> = None;
                    for ((idx, cb), b_dy) in cbs.into_iter().enumerate().zip(branch_dys) {
                        let child = model.layers.get_mut(idx).ok_or_else(|| {
                            SpacyError::Internal(format!("concatenate missing layer {idx}"))
                        })?;
                        let dx = cb.apply(ThincValue::Floats2dList(b_dy), child, ops)?;
                        acc = match acc {
                            None => Some(dx),
                            Some(prev) => Some(add_thinc_values(&prev, &dx, ops)?),
                        };
                    }
                    acc.ok_or_else(|| SpacyError::Internal(String::from("empty concatenate")))
                });
                Ok((ThincValue::Floats2dList(merged_docs), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "concatenate does not support branch output type {}",
                other.kind_name()
            ))),
        }
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let mut total_no: Option<usize> = Some(0);
        for layer in &mut model.layers {
            layer.initialize(x, y, ctx, rng)?;
            match (total_no, layer.maybe_get_dim("nO")) {
                (Some(acc), Some(no)) => total_no = Some(acc + no),
                _ => total_no = None,
            }
        }
        if let Some(no) = total_no {
            model.dims.insert(String::from("nO"), Some(no));
        }
        if let Some(first) = model.layers.first()
            && let Some(ni) = first.maybe_get_dim("nI")
            && model.has_dim("nI") != Some(false)
        {
            model.dims.insert(String::from("nI"), Some(ni));
        }
        Ok(())
    }
}

/// Concatenate outputs of parallel `layers` along the feature axis (`l0 | l1 | ...`).
#[must_use]
pub fn concatenate(mut layers: Vec<Model>) -> Model {
    if layers.is_empty() {
        return noop();
    }
    if layers.len() == 1
        && let Some(only) = layers.pop()
    {
        return only;
    }
    let name = layers
        .iter()
        .map(|l| l.name.as_str())
        .collect::<Vec<_>>()
        .join("|");
    let mut m = Model::new(name, Arc::new(ConcatenateOp));
    let mut total_no: Option<usize> = Some(0);
    for l in &layers {
        match (total_no, l.maybe_get_dim("nO")) {
            (Some(acc), Some(no)) => total_no = Some(acc + no),
            _ => total_no = None,
        }
    }
    m.register_dim("nO", total_no);
    if layers.iter().all(|l| l.has_dim("nI") != Some(false)) {
        m.register_dim("nI", layers.first().and_then(|l| l.maybe_get_dim("nI")));
    }
    m.layers = layers;
    m
}

// -----------------------------------------------------------------------------
// residual
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ResidualOp;

impl LayerOp for ResidualOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("residual missing inner layer")))?;
        let y = layer.predict(input.clone(), ctx)?;
        add_thinc_values(&input, &y, ctx.ops)
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("residual missing inner layer")))?;
        let (y, inner_bp) = layer.begin_update(input.clone(), ctx)?;
        let out = add_thinc_values(&input, &y, ctx.ops)?;
        let bp = Backprop::new(move |d_y, model, ops| {
            let child = model.layers.first_mut().ok_or_else(|| {
                SpacyError::Internal(String::from("residual backprop missing inner layer"))
            })?;
            let dx_inner = inner_bp.apply(d_y.clone(), child, ops)?;
            add_thinc_values(&d_y, &dx_inner, ops)
        });
        Ok((out, bp))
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
            child.initialize(x, y.or(x), ctx, rng)?;
            if let Some(no) = child.maybe_get_dim("nO") {
                model.dims.insert(String::from("nO"), Some(no));
            }
            if let Some(ni) = child.maybe_get_dim("nI") {
                model.dims.insert(String::from("nI"), Some(ni));
            }
        }
        Ok(())
    }
}

/// Residual skip connection `X + layer(X)` matching `thinc.layers.residual`.
#[must_use]
pub fn residual(layer: Model) -> Model {
    let mut m = Model::new(format!("residual({})", layer.name), Arc::new(ResidualOp));
    m.register_dim("nO", layer.maybe_get_dim("nO"));
    m.register_dim("nI", layer.maybe_get_dim("nI"));
    m.layers = vec![layer];
    m
}

// -----------------------------------------------------------------------------
// add
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct AddOp;

impl LayerOp for AddOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        if model.layers.is_empty() {
            return Ok(input);
        }
        let mut acc = model.layers[0].predict(input.clone(), ctx)?;
        for layer in &model.layers[1..] {
            let y = layer.predict(input.clone(), ctx)?;
            acc = add_thinc_values(&acc, &y, ctx.ops)?;
        }
        Ok(acc)
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if model.layers.is_empty() {
            return Ok((input, Backprop::identity()));
        }
        let mut cbs = Vec::with_capacity(model.layers.len());
        let (mut acc, first_bp) = model.layers[0].begin_update(input.clone(), ctx)?;
        cbs.push(first_bp);
        for layer in &model.layers[1..] {
            let (y, bp) = layer.begin_update(input.clone(), ctx)?;
            acc = add_thinc_values(&acc, &y, ctx.ops)?;
            cbs.push(bp);
        }
        let bp = Backprop::new(move |d_y, model, ops| {
            let mut dx_acc: Option<ThincValue> = None;
            for (idx, cb) in cbs.into_iter().enumerate() {
                let child = model.layers.get_mut(idx).ok_or_else(|| {
                    SpacyError::Internal(format!("add backprop missing layer {idx}"))
                })?;
                let dx = cb.apply(d_y.clone(), child, ops)?;
                dx_acc = match dx_acc {
                    None => Some(dx),
                    Some(prev) => Some(add_thinc_values(&prev, &dx, ops)?),
                };
            }
            dx_acc.ok_or_else(|| SpacyError::Internal(String::from("empty add combinator")))
        });
        Ok((acc, bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        for layer in &mut model.layers {
            layer.initialize(x, y, ctx, rng)?;
        }
        if let Some(first) = model.layers.first() {
            if let Some(no) = first.maybe_get_dim("nO") {
                model.dims.insert(String::from("nO"), Some(no));
            }
            if let Some(ni) = first.maybe_get_dim("nI")
                && model.has_dim("nI") != Some(false)
            {
                model.dims.insert(String::from("nI"), Some(ni));
            }
        }
        Ok(())
    }
}

/// Elementwise sum of parallel `layers` matching `thinc.layers.add`.
#[must_use]
pub fn add(layers: Vec<Model>) -> Model {
    let mut m = Model::new("add", Arc::new(AddOp));
    m.register_dim("nO", layers.first().and_then(|l| l.maybe_get_dim("nO")));
    if layers.iter().all(|l| l.has_dim("nI") != Some(false)) {
        m.register_dim("nI", layers.first().and_then(|l| l.maybe_get_dim("nI")));
    }
    m.layers = layers;
    m
}

/// Repeat `orig` `n` times in a `chain`, matching `thinc.layers.clone`.
#[must_use]
pub fn clone_layer(orig: &Model, n: usize) -> Model {
    if n == 0 {
        return noop();
    }
    if n == 1 {
        return orig.clone();
    }
    let copies: Vec<Model> = (0..n).map(|_| orig.clone()).collect();
    chain(copies)
}

// -----------------------------------------------------------------------------
// with_array
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct WithArrayOp;

impl LayerOp for WithArrayOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let (out, _bp) = self.begin_update(model, input, ctx)?;
        Ok(out)
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("with_array missing inner layer")))?;
        let pad = usize::try_from(model.get_attr_i64("pad").unwrap_or(0)).map_err(|_| {
            SpacyError::Tensor(String::from(
                "with_array pad attribute must be non-negative",
            ))
        })?;

        match input {
            ThincValue::Floats2d(x) => {
                let (y, inner_bp) = layer.begin_update(ThincValue::Floats2d(x), ctx)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_array missing inner layer"))
                    })?;
                    inner_bp.apply(d_y, child, ops)
                });
                Ok((y, bp))
            }
            ThincValue::Floats2dList(xs) => {
                let (flat, lengths) = flatten_f32_list(&xs, pad)?;
                let (flat_y_val, inner_bp) = layer.begin_update(ThincValue::Floats2d(flat), ctx)?;
                let flat_y = flat_y_val.into_floats2d()?;
                let ys = unflatten_f32_list(&flat_y, &lengths, pad)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_list = d_y.into_floats2d_list()?;
                    let (dy_flat, dy_lens) = flatten_f32_list(&dy_list, pad)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_array missing inner layer"))
                    })?;
                    let dx_flat = inner_bp
                        .apply(ThincValue::Floats2d(dy_flat), child, ops)?
                        .into_floats2d()?;
                    let dx_list = unflatten_f32_list(&dx_flat, &dy_lens, pad)?;
                    Ok(ThincValue::Floats2dList(dx_list))
                });
                Ok((ThincValue::Floats2dList(ys), bp))
            }
            ThincValue::RaggedF32(r) => {
                if pad == 0 {
                    let lengths = r.lengths.clone();
                    let (y_val, inner_bp) =
                        layer.begin_update(ThincValue::Floats2d(r.data), ctx)?;
                    let y_data = y_val.into_floats2d()?;
                    let out = Ragged::new(y_data, lengths)?;
                    let bp = Backprop::new(move |d_y, model, ops| {
                        let dy_r = d_y.into_ragged_f32()?;
                        let child = model.layers.first_mut().ok_or_else(|| {
                            SpacyError::Internal(String::from("with_array missing inner layer"))
                        })?;
                        let dx_data = inner_bp
                            .apply(ThincValue::Floats2d(dy_r.data), child, ops)?
                            .into_floats2d()?;
                        Ok(ThincValue::RaggedF32(Ragged::new(dx_data, dy_r.lengths)?))
                    });
                    Ok((ThincValue::RaggedF32(out), bp))
                } else {
                    let list_lens: Vec<usize> =
                        r.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                    let xs = unflatten_f32_list(&r.data, &list_lens, 0)?;
                    let (flat, lengths) = flatten_f32_list(&xs, pad)?;
                    let (flat_y_val, inner_bp) =
                        layer.begin_update(ThincValue::Floats2d(flat), ctx)?;
                    let flat_y = flat_y_val.into_floats2d()?;
                    let ys = unflatten_f32_list(&flat_y, &lengths, pad)?;
                    let (y_flat_unpad, _) = flatten_f32_list(&ys, 0)?;
                    let out = Ragged::new(y_flat_unpad, r.lengths.clone())?;
                    let bp = Backprop::new(move |d_y, model, ops| {
                        let dy_r = d_y.into_ragged_f32()?;
                        let dy_lens: Vec<usize> = dy_r
                            .lengths
                            .as_slice()?
                            .iter()
                            .map(|&l| l as usize)
                            .collect();
                        let dy_list = unflatten_f32_list(&dy_r.data, &dy_lens, 0)?;
                        let (dy_flat, _) = flatten_f32_list(&dy_list, pad)?;
                        let child = model.layers.first_mut().ok_or_else(|| {
                            SpacyError::Internal(String::from("with_array missing inner layer"))
                        })?;
                        let dx_flat = inner_bp
                            .apply(ThincValue::Floats2d(dy_flat), child, ops)?
                            .into_floats2d()?;
                        let dx_list = unflatten_f32_list(&dx_flat, &dy_lens, pad)?;
                        let (dx_data, _) = flatten_f32_list(&dx_list, 0)?;
                        Ok(ThincValue::RaggedF32(Ragged::new(dx_data, dy_r.lengths)?))
                    });
                    Ok((ThincValue::RaggedF32(out), bp))
                }
            }
            ThincValue::RaggedU64(r) => {
                let lengths = r.lengths.clone();
                let (y_val, inner_bp) = layer.begin_update(ThincValue::Uints2d(r.data), ctx)?;
                let y_data = y_val.into_floats2d()?;
                let out = Ragged::new(y_data, lengths)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_r = d_y.into_ragged_f32()?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_array missing inner layer"))
                    })?;
                    let _dx = inner_bp.apply(ThincValue::Floats2d(dy_r.data), child, ops)?;
                    Ok(ThincValue::DocsInput)
                });
                Ok((ThincValue::RaggedF32(out), bp))
            }
            ThincValue::Uints2dList(xs) => {
                let (flat, lengths) = flatten_u64_list(&xs)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::Uints2d(flat), ctx)?;
                let y_flat = y_val.into_floats2d()?;
                let ys = unflatten_f32_list(&y_flat, &lengths, 0)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_list = d_y.into_floats2d_list()?;
                    let (dy_flat, _) = flatten_f32_list(&dy_list, 0)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_array missing inner layer"))
                    })?;
                    let _dx = inner_bp.apply(ThincValue::Floats2d(dy_flat), child, ops)?;
                    Ok(ThincValue::DocsInput)
                });
                Ok((ThincValue::Floats2dList(ys), bp))
            }
            ThincValue::PaddedF32(p) => {
                let [steps, batch, width] = p.data.shape();
                let flat = Floats2d::from_vec(steps * batch, width, p.data.into_vec()?)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::Floats2d(flat), ctx)?;
                let y_flat = y_val.into_floats2d()?;
                let out_w = y_flat.ncols();
                let out_3d =
                    spacy_tensor::Floats3d::from_vec(steps, batch, out_w, y_flat.into_vec()?)?;
                let out = spacy_tensor::Padded::new(out_3d, p.size_at_t, p.lengths, p.indices)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_p = d_y.into_padded_f32()?;
                    let [ds, db, dw] = dy_p.data.shape();
                    let dy_flat = Floats2d::from_vec(ds * db, dw, dy_p.data.into_vec()?)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_array missing inner layer"))
                    })?;
                    let dx_flat = inner_bp
                        .apply(ThincValue::Floats2d(dy_flat), child, ops)?
                        .into_floats2d()?;
                    let dx_3d = spacy_tensor::Floats3d::from_vec(
                        ds,
                        db,
                        dx_flat.ncols(),
                        dx_flat.into_vec()?,
                    )?;
                    Ok(ThincValue::PaddedF32(spacy_tensor::Padded::new(
                        dx_3d,
                        dy_p.size_at_t,
                        dy_p.lengths,
                        dy_p.indices,
                    )?))
                });
                Ok((ThincValue::PaddedF32(out), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "with_array does not support input type {}",
                other.kind_name()
            ))),
        }
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let pad = usize::try_from(model.get_attr_i64("pad").unwrap_or(0)).map_err(|_| {
            SpacyError::Tensor(String::from(
                "with_array pad attribute must be non-negative",
            ))
        })?;
        let flat_x = match x {
            Some(ThincValue::Floats2dList(xs)) => {
                Some(ThincValue::Floats2d(flatten_f32_list(xs, pad)?.0))
            }
            Some(ThincValue::RaggedF32(r)) => Some(ThincValue::Floats2d(r.data.clone())),
            Some(ThincValue::RaggedU64(r)) => Some(ThincValue::Uints2d(r.data.clone())),
            Some(ThincValue::Uints2dList(xs)) => Some(ThincValue::Uints2d(flatten_u64_list(xs)?.0)),
            Some(ThincValue::PaddedF32(p)) => {
                let [s, b, w] = p.data.shape();
                Some(ThincValue::Floats2d(Floats2d::from_vec(
                    s * b,
                    w,
                    p.data.as_slice()?.to_vec(),
                )?))
            }
            Some(other) => Some(other.clone()),
            None => None,
        };
        let flat_y = match y {
            Some(ThincValue::Floats2dList(ys)) => {
                Some(ThincValue::Floats2d(flatten_f32_list(ys, 0)?.0))
            }
            Some(ThincValue::RaggedF32(r)) => Some(ThincValue::Floats2d(r.data.clone())),
            Some(other) => Some(other.clone()),
            None => None,
        };
        if let Some(child) = model.layers.first_mut() {
            child.initialize(flat_x.as_ref(), flat_y.as_ref(), ctx, rng)?;
            for (k, v) in &child.dims {
                model.dims.insert(k.clone(), *v);
            }
        }
        Ok(())
    }
}

/// Transform sequence containers (`Floats2dList`, `Ragged`, `Padded`) into a 2D array for `layer`,
/// matching `thinc.layers.with_array`.
#[must_use]
pub fn with_array(layer: Model, pad: usize) -> Model {
    let mut m = Model::new(format!("with_array({})", layer.name), Arc::new(WithArrayOp));
    m.dims = layer.dims.clone();
    m.attrs
        .insert(String::from("pad"), ExtValue::Int(pad as i64));
    m.layers = vec![layer];
    m
}

// -----------------------------------------------------------------------------
// with_list / with_ragged / with_padded / with_flatten / with_getitem / map_list
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct WithListOp;

impl LayerOp for WithListOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("with_list missing inner layer")))?;
        match input {
            ThincValue::Floats2dList(xs) => {
                let (y, inner_bp) = layer.begin_update(ThincValue::Floats2dList(xs), ctx)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_list missing inner layer"))
                    })?;
                    inner_bp.apply(d_y, child, ops)
                });
                Ok((y, bp))
            }
            ThincValue::RaggedF32(r) => {
                let lens: Vec<usize> = r.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                let xs = unflatten_f32_list(&r.data, &lens, 0)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::Floats2dList(xs), ctx)?;
                let ys = y_val.into_floats2d_list()?;
                let (flat, new_lens) = flatten_f32_list(&ys, 0)?;
                let lengths_i32 =
                    Ints1d::from_vec(new_lens.into_iter().map(|l| l as i32).collect());
                let out = Ragged::new(flat, lengths_i32)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_r = d_y.into_ragged_f32()?;
                    let dy_lens: Vec<usize> = dy_r
                        .lengths
                        .as_slice()?
                        .iter()
                        .map(|&l| l as usize)
                        .collect();
                    let dy_list = unflatten_f32_list(&dy_r.data, &dy_lens, 0)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_list missing inner layer"))
                    })?;
                    let dx_list = inner_bp
                        .apply(ThincValue::Floats2dList(dy_list), child, ops)?
                        .into_floats2d_list()?;
                    let (dx_flat, dx_lens) = flatten_f32_list(&dx_list, 0)?;
                    let dx_lens_i32 =
                        Ints1d::from_vec(dx_lens.into_iter().map(|l| l as i32).collect());
                    Ok(ThincValue::RaggedF32(Ragged::new(dx_flat, dx_lens_i32)?))
                });
                Ok((ThincValue::RaggedF32(out), bp))
            }
            ThincValue::PaddedF32(p) => {
                let xs = ctx.ops.padded2list(&p)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::Floats2dList(xs), ctx)?;
                let ys = y_val.into_floats2d_list()?;
                let out = ctx.ops.list2padded(&ys)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_p = d_y.into_padded_f32()?;
                    let dy_list = ops.padded2list(&dy_p)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_list missing inner layer"))
                    })?;
                    let dx_list = inner_bp
                        .apply(ThincValue::Floats2dList(dy_list), child, ops)?
                        .into_floats2d_list()?;
                    Ok(ThincValue::PaddedF32(ops.list2padded(&dx_list)?))
                });
                Ok((ThincValue::PaddedF32(out), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "with_list does not support input type {}",
                other.kind_name()
            ))),
        }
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
            let converted = match x {
                Some(ThincValue::RaggedF32(r)) => {
                    let lens: Vec<usize> =
                        r.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                    Some(ThincValue::Floats2dList(unflatten_f32_list(
                        &r.data, &lens, 0,
                    )?))
                }
                Some(ThincValue::PaddedF32(p)) => {
                    Some(ThincValue::Floats2dList(ctx.ops.padded2list(p)?))
                }
                other => other.cloned(),
            };
            child.initialize(converted.as_ref(), y, ctx, rng)?;
            model.dims = child.dims.clone();
        }
        Ok(())
    }
}

/// Transform `Ragged`/`Padded` inputs into `Floats2dList` for `layer`, matching `thinc.layers.with_list`.
#[must_use]
pub fn with_list(layer: Model) -> Model {
    let mut m = Model::new(format!("with_list({})", layer.name), Arc::new(WithListOp));
    m.dims = layer.dims.clone();
    m.layers = vec![layer];
    m
}

#[derive(Debug)]
struct WithRaggedOp;

impl LayerOp for WithRaggedOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("with_ragged missing inner layer")))?;
        match input {
            ThincValue::RaggedF32(r) => {
                let (y, inner_bp) = layer.begin_update(ThincValue::RaggedF32(r), ctx)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_ragged missing inner layer"))
                    })?;
                    inner_bp.apply(d_y, child, ops)
                });
                Ok((y, bp))
            }
            ThincValue::Floats2dList(xs) => {
                let (flat, lens) = flatten_f32_list(&xs, 0)?;
                let lengths = Ints1d::from_vec(lens.iter().map(|&l| l as i32).collect());
                let (y_val, inner_bp) =
                    layer.begin_update(ThincValue::RaggedF32(Ragged::new(flat, lengths)?), ctx)?;
                let yr = y_val.into_ragged_f32()?;
                let y_lens: Vec<usize> =
                    yr.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                let ys = unflatten_f32_list(&yr.data, &y_lens, 0)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_list = d_y.into_floats2d_list()?;
                    let (dy_flat, dy_lens) = flatten_f32_list(&dy_list, 0)?;
                    let dy_lengths = Ints1d::from_vec(dy_lens.iter().map(|&l| l as i32).collect());
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_ragged missing inner layer"))
                    })?;
                    let dx_r = inner_bp
                        .apply(
                            ThincValue::RaggedF32(Ragged::new(dy_flat, dy_lengths)?),
                            child,
                            ops,
                        )?
                        .into_ragged_f32()?;
                    let dx_lens: Vec<usize> = dx_r
                        .lengths
                        .as_slice()?
                        .iter()
                        .map(|&l| l as usize)
                        .collect();
                    Ok(ThincValue::Floats2dList(unflatten_f32_list(
                        &dx_r.data, &dx_lens, 0,
                    )?))
                });
                Ok((ThincValue::Floats2dList(ys), bp))
            }
            ThincValue::PaddedF32(p) => {
                let xs = ctx.ops.padded2list(&p)?;
                let (flat, lens) = flatten_f32_list(&xs, 0)?;
                let lengths = Ints1d::from_vec(lens.iter().map(|&l| l as i32).collect());
                let (y_val, inner_bp) =
                    layer.begin_update(ThincValue::RaggedF32(Ragged::new(flat, lengths)?), ctx)?;
                let yr = y_val.into_ragged_f32()?;
                let y_lens: Vec<usize> =
                    yr.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                let ys = unflatten_f32_list(&yr.data, &y_lens, 0)?;
                let out = ctx.ops.list2padded(&ys)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_p = d_y.into_padded_f32()?;
                    let dy_list = ops.padded2list(&dy_p)?;
                    let (dy_flat, dy_lens) = flatten_f32_list(&dy_list, 0)?;
                    let dy_lengths = Ints1d::from_vec(dy_lens.iter().map(|&l| l as i32).collect());
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_ragged missing inner layer"))
                    })?;
                    let dx_r = inner_bp
                        .apply(
                            ThincValue::RaggedF32(Ragged::new(dy_flat, dy_lengths)?),
                            child,
                            ops,
                        )?
                        .into_ragged_f32()?;
                    let dx_lens: Vec<usize> = dx_r
                        .lengths
                        .as_slice()?
                        .iter()
                        .map(|&l| l as usize)
                        .collect();
                    let dx_list = unflatten_f32_list(&dx_r.data, &dx_lens, 0)?;
                    Ok(ThincValue::PaddedF32(ops.list2padded(&dx_list)?))
                });
                Ok((ThincValue::PaddedF32(out), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "with_ragged does not support input type {}",
                other.kind_name()
            ))),
        }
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
        }
        Ok(())
    }
}

/// Transform sequence containers into [`Ragged<f32>`] for `layer`, matching `thinc.layers.with_ragged`.
#[must_use]
pub fn with_ragged(layer: Model) -> Model {
    let mut m = Model::new(
        format!("with_ragged({})", layer.name),
        Arc::new(WithRaggedOp),
    );
    m.layers = vec![layer];
    m
}

#[derive(Debug)]
struct WithPaddedOp;

impl LayerOp for WithPaddedOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("with_padded missing inner layer")))?;
        match input {
            ThincValue::PaddedF32(p) => {
                let (y, inner_bp) = layer.begin_update(ThincValue::PaddedF32(p), ctx)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_padded missing inner layer"))
                    })?;
                    inner_bp.apply(d_y, child, ops)
                });
                Ok((y, bp))
            }
            ThincValue::Floats2dList(xs) => {
                let padded = ctx.ops.list2padded(&xs)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::PaddedF32(padded), ctx)?;
                let yp = y_val.into_padded_f32()?;
                let ys = ctx.ops.padded2list(&yp)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_list = d_y.into_floats2d_list()?;
                    let dy_p = ops.list2padded(&dy_list)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_padded missing inner layer"))
                    })?;
                    let dx_p = inner_bp
                        .apply(ThincValue::PaddedF32(dy_p), child, ops)?
                        .into_padded_f32()?;
                    Ok(ThincValue::Floats2dList(ops.padded2list(&dx_p)?))
                });
                Ok((ThincValue::Floats2dList(ys), bp))
            }
            ThincValue::RaggedF32(r) => {
                let lens: Vec<usize> = r.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                let xs = unflatten_f32_list(&r.data, &lens, 0)?;
                let padded = ctx.ops.list2padded(&xs)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::PaddedF32(padded), ctx)?;
                let yp = y_val.into_padded_f32()?;
                let ys = ctx.ops.padded2list(&yp)?;
                let (y_flat, y_lens) = flatten_f32_list(&ys, 0)?;
                let y_lengths = Ints1d::from_vec(y_lens.into_iter().map(|l| l as i32).collect());
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_r = d_y.into_ragged_f32()?;
                    let dy_lens: Vec<usize> = dy_r
                        .lengths
                        .as_slice()?
                        .iter()
                        .map(|&l| l as usize)
                        .collect();
                    let dy_list = unflatten_f32_list(&dy_r.data, &dy_lens, 0)?;
                    let dy_p = ops.list2padded(&dy_list)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_padded missing inner layer"))
                    })?;
                    let dx_p = inner_bp
                        .apply(ThincValue::PaddedF32(dy_p), child, ops)?
                        .into_padded_f32()?;
                    let dx_list = ops.padded2list(&dx_p)?;
                    let (dx_flat, dx_lens) = flatten_f32_list(&dx_list, 0)?;
                    let dx_lengths =
                        Ints1d::from_vec(dx_lens.into_iter().map(|l| l as i32).collect());
                    Ok(ThincValue::RaggedF32(Ragged::new(dx_flat, dx_lengths)?))
                });
                Ok((ThincValue::RaggedF32(Ragged::new(y_flat, y_lengths)?), bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "with_padded does not support input type {}",
                other.kind_name()
            ))),
        }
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
            let converted = match x {
                Some(ThincValue::Floats2dList(xs)) => {
                    Some(ThincValue::PaddedF32(ctx.ops.list2padded(xs)?))
                }
                Some(ThincValue::RaggedF32(r)) => {
                    let lens: Vec<usize> =
                        r.lengths.as_slice()?.iter().map(|&l| l as usize).collect();
                    let xs = unflatten_f32_list(&r.data, &lens, 0)?;
                    Some(ThincValue::PaddedF32(ctx.ops.list2padded(&xs)?))
                }
                other => other.cloned(),
            };
            child.initialize(converted.as_ref(), y, ctx, rng)?;
            model.dims = child.dims.clone();
        }
        Ok(())
    }
}

/// Transform sequence containers into [`spacy_tensor::Padded<f32>`] for `layer`, matching `thinc.layers.with_padded`.
#[must_use]
pub fn with_padded(layer: Model) -> Model {
    let mut m = Model::new(
        format!("with_padded({})", layer.name),
        Arc::new(WithPaddedOp),
    );
    m.dims = layer.dims.clone();
    m.layers = vec![layer];
    m
}

#[derive(Debug)]
struct WithFlattenOp;

impl LayerOp for WithFlattenOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model.layers.first().ok_or_else(|| {
            SpacyError::Internal(String::from("with_flatten missing inner layer"))
        })?;
        match input {
            ThincValue::Floats2dList(xs) => {
                let (flat, lens) = flatten_f32_list(&xs, 0)?;
                let (y_val, inner_bp) = layer.begin_update(ThincValue::Floats2d(flat), ctx)?;
                let y_flat = y_val.into_floats2d()?;
                let ys = unflatten_f32_list(&y_flat, &lens, 0)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let dy_list = d_y.into_floats2d_list()?;
                    let (dy_flat, dy_lens) = flatten_f32_list(&dy_list, 0)?;
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_flatten missing inner layer"))
                    })?;
                    let dx_flat = inner_bp
                        .apply(ThincValue::Floats2d(dy_flat), child, ops)?
                        .into_floats2d()?;
                    Ok(ThincValue::Floats2dList(unflatten_f32_list(
                        &dx_flat, &dy_lens, 0,
                    )?))
                });
                Ok((ThincValue::Floats2dList(ys), bp))
            }
            other => {
                let (y, inner_bp) = layer.begin_update(other, ctx)?;
                let bp = Backprop::new(move |d_y, model, ops| {
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_flatten missing inner layer"))
                    })?;
                    inner_bp.apply(d_y, child, ops)
                });
                Ok((y, bp))
            }
        }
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
        }
        Ok(())
    }
}

/// Flatten sequence batches into a flat array for `layer` and unflatten the output, matching `thinc.layers.with_flatten`.
#[must_use]
pub fn with_flatten(layer: Model) -> Model {
    let mut m = Model::new(
        format!("with_flatten({})", layer.name),
        Arc::new(WithFlattenOp),
    );
    m.layers = vec![layer];
    m
}

#[derive(Debug)]
struct WithGetItemOp;

impl LayerOp for WithGetItemOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let idx = model.get_attr_i64("idx").ok_or_else(|| {
            SpacyError::Tensor(String::from("with_getitem missing integer 'idx' attribute"))
        })?;
        let layer = model.layers.first().ok_or_else(|| {
            SpacyError::Internal(String::from("with_getitem missing inner layer"))
        })?;
        let ThincValue::Pair(first, second) = input else {
            return Err(SpacyError::Tensor(format!(
                "with_getitem expects ThincValue::Pair, got {}",
                input.kind_name()
            )));
        };
        match idx {
            0 => {
                let (y0, inner_bp) = layer.begin_update(*first, ctx)?;
                let out = ThincValue::Pair(Box::new(y0), second);
                let bp = Backprop::new(move |d_y, model, ops| {
                    let ThincValue::Pair(d0, d1) = d_y else {
                        return Err(SpacyError::Tensor(format!(
                            "with_getitem backprop expects Pair, got {}",
                            d_y.kind_name()
                        )));
                    };
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_getitem missing inner layer"))
                    })?;
                    let dx0 = inner_bp.apply(*d0, child, ops)?;
                    Ok(ThincValue::Pair(Box::new(dx0), d1))
                });
                Ok((out, bp))
            }
            1 => {
                let (y1, inner_bp) = layer.begin_update(*second, ctx)?;
                let out = ThincValue::Pair(first, Box::new(y1));
                let bp = Backprop::new(move |d_y, model, ops| {
                    let ThincValue::Pair(d0, d1) = d_y else {
                        return Err(SpacyError::Tensor(format!(
                            "with_getitem backprop expects Pair, got {}",
                            d_y.kind_name()
                        )));
                    };
                    let child = model.layers.first_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("with_getitem missing inner layer"))
                    })?;
                    let dx1 = inner_bp.apply(*d1, child, ops)?;
                    Ok(ThincValue::Pair(d0, Box::new(dx1)))
                });
                Ok((out, bp))
            }
            other => Err(SpacyError::Tensor(format!(
                "with_getitem index {other} out of range for Pair (expected 0 or 1)"
            ))),
        }
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let idx = model.get_attr_i64("idx").unwrap_or(0);
        let x_sub = match x {
            Some(ThincValue::Pair(a, b)) => Some(if idx == 0 { a.as_ref() } else { b.as_ref() }),
            _ => None,
        };
        let y_sub = match y {
            Some(ThincValue::Pair(a, b)) => Some(if idx == 0 { a.as_ref() } else { b.as_ref() }),
            _ => None,
        };
        if let Some(child) = model.layers.first_mut() {
            child.initialize(x_sub, y_sub, ctx, rng)?;
        }
        Ok(())
    }
}

/// Apply `layer` to element `idx` (`0` or `1`) of a [`ThincValue::Pair`], matching `thinc.layers.with_getitem`.
#[must_use]
pub fn with_getitem(idx: usize, layer: Model) -> Model {
    let mut m = Model::new(
        format!("with_getitem({})", layer.name),
        Arc::new(WithGetItemOp),
    );
    m.attrs
        .insert(String::from("idx"), ExtValue::Int(idx as i64));
    m.layers = vec![layer];
    m
}

#[derive(Debug)]
struct MapListOp;

impl LayerOp for MapListOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layer = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("map_list missing inner layer")))?;
        let xs = input.into_floats2d_list()?;
        let mut ys = Vec::with_capacity(xs.len());
        let mut cbs = Vec::with_capacity(xs.len());
        for x in xs {
            let (y_val, bp) = layer.begin_update(ThincValue::Floats2d(x), ctx)?;
            ys.push(y_val.into_floats2d()?);
            cbs.push(bp);
        }
        let bp = Backprop::new(move |d_y, model, ops| {
            let dy_list = d_y.into_floats2d_list()?;
            if dy_list.len() != cbs.len() {
                return Err(SpacyError::Tensor(format!(
                    "map_list backprop length mismatch: {} vs {}",
                    dy_list.len(),
                    cbs.len()
                )));
            }
            let child = model.layers.first_mut().ok_or_else(|| {
                SpacyError::Internal(String::from("map_list missing inner layer"))
            })?;
            let mut dxs = Vec::with_capacity(dy_list.len());
            for (cb, dy) in cbs.into_iter().zip(dy_list) {
                dxs.push(
                    cb.apply(ThincValue::Floats2d(dy), child, ops)?
                        .into_floats2d()?,
                );
            }
            Ok(ThincValue::Floats2dList(dxs))
        });
        Ok((ThincValue::Floats2dList(ys), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let first_x = match x {
            Some(ThincValue::Floats2dList(xs)) => xs.first().cloned().map(ThincValue::Floats2d),
            _ => None,
        };
        let first_y = match y {
            Some(ThincValue::Floats2dList(ys)) => ys.first().cloned().map(ThincValue::Floats2d),
            _ => None,
        };
        if let Some(child) = model.layers.first_mut() {
            child.initialize(first_x.as_ref(), first_y.as_ref(), ctx, rng)?;
        }
        Ok(())
    }
}

/// Map `layer` independently across every item in a [`ThincValue::Floats2dList`], matching `thinc.layers.map_list`.
#[must_use]
pub fn map_list(layer: Model) -> Model {
    let mut m = Model::new("map_list", Arc::new(MapListOp));
    m.layers = vec![layer];
    m
}

// -----------------------------------------------------------------------------
// tuplify
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct TuplifyOp;

impl LayerOp for TuplifyOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let first = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("tuplify missing first layer")))?;
        let second = model
            .layers
            .get(1)
            .ok_or_else(|| SpacyError::Internal(String::from("tuplify missing second layer")))?;
        let y1 = first.predict(input.clone(), ctx)?;
        let y2 = second.predict(input, ctx)?;
        Ok(ThincValue::Pair(Box::new(y1), Box::new(y2)))
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let first = model
            .layers
            .first()
            .ok_or_else(|| SpacyError::Internal(String::from("tuplify missing first layer")))?;
        let second = model
            .layers
            .get(1)
            .ok_or_else(|| SpacyError::Internal(String::from("tuplify missing second layer")))?;
        let (y1, bp1) = first.begin_update(input.clone(), ctx)?;
        let (y2, bp2) = second.begin_update(input, ctx)?;
        let bp = Backprop::new(move |d_y, model, ops| {
            let ThincValue::Pair(d1, d2) = d_y else {
                return Err(SpacyError::Tensor(format!(
                    "tuplify backprop expects ThincValue::Pair, got {}",
                    d_y.kind_name()
                )));
            };
            let (first_slice, rest) = model.layers.split_at_mut(1);
            let child1 = first_slice
                .first_mut()
                .ok_or_else(|| SpacyError::Internal(String::from("tuplify missing first layer")))?;
            let child2 = rest.first_mut().ok_or_else(|| {
                SpacyError::Internal(String::from("tuplify missing second layer"))
            })?;
            let dx1 = bp1.apply(*d1, child1, ops)?;
            let dx2 = bp2.apply(*d2, child2, ops)?;
            add_thinc_values(&dx1, &dx2, ops)
        });
        Ok((ThincValue::Pair(Box::new(y1), Box::new(y2)), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let (y1, y2) = match y {
            Some(ThincValue::Pair(a, b)) => (Some(a.as_ref()), Some(b.as_ref())),
            _ => (None, None),
        };
        if let Some(first) = model.layers.get_mut(0) {
            first.initialize(x, y1, ctx, rng)?;
        }
        if let Some(second) = model.layers.get_mut(1) {
            second.initialize(x, y2, ctx, rng)?;
        }
        if let Some(first) = model.layers.first()
            && let Some(ni) = first.maybe_get_dim("nI")
            && model.has_dim("nI") != Some(false)
        {
            model.dims.insert(String::from("nI"), Some(ni));
        }
        Ok(())
    }
}

/// Apply two parallel layers to the same input and return a [`ThincValue::Pair`],
/// matching `thinc.layers.tuplify`.
#[must_use]
pub fn tuplify(layer1: Model, layer2: Model) -> Model {
    let name = format!("tuple({}, {})", layer1.name, layer2.name);
    let mut m = Model::new(name, Arc::new(TuplifyOp));
    if layer1.has_dim("nI") != Some(false) {
        m.register_dim("nI", layer1.maybe_get_dim("nI"));
    }
    m.layers = vec![layer1, layer2];
    m
}
