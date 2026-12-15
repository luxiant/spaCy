//! Pure safe Rust span-reconstruction neural layers and
//! `@architectures = "spacy-experimental.SpanResolver.v1"` (`DQ-277`).
//!
//! Mirrors upstream `span_resolver_model.py` and `pytorch_span_resolver_model.py` without external
//! deep-learning runtimes:
//! - `HeadDataProviderOp`: extracts per-token sentence IDs and head indices from `doc.spans`
//! - `SpanResolverOp`: same-sentence relative-distance embedding (`max_distance` buckets, even) ->
//!   3-layer FFNN (`ReLU` + `Dropout`) -> 2-layer 1D Conv (`kernel_size = 2 * window_size + 1`,
//!   `padding = window_size`) -> sentence & inference (`start <= head <= end`) masking

use std::sync::Arc;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::thinc::combinators::{chain, tuplify};
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats1d, Floats2d, Floats3d, Ints1d, Ints2d, NdArray, Ops};

use crate::coref::util::{DEFAULT_CLUSTER_HEAD_PREFIX, get_sentence_ids, matches_coref_prefix};
use crate::diag::emit_warning;
use crate::error::invalid_param;

// DD:DQ-277 — Implement pure safe Rust HeadDataProviderOp, SpanResolverOp (3-layer FFNN + 2-layer Conv1d), and SpanResolver.v1 with sentence and inference boundary masking.

fn rng_unit_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn xavier_uniform_vec(fan_in: usize, fan_out: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let denom = (fan_in + fan_out).max(1) as f64;
    let limit = (6.0_f64 / denom).sqrt();
    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        let u = rng_unit_f64(rng);
        data.push(((u * 2.0 - 1.0) * limit) as f32);
    }
    data
}

fn param_2d(model: &Model, name: &str) -> Result<Floats2d> {
    Floats2d::try_from(model.get_param(name)?.clone())
}

fn param_1d(model: &Model, name: &str) -> Result<Floats1d> {
    Floats1d::try_from(model.get_param(name)?.clone())
}

fn get_attr_usize(model: &Model, name: &str, default: usize) -> Result<usize> {
    match model.attrs.get(name) {
        None => Ok(default),
        Some(ExtValue::Int(v)) if *v >= 0 => Ok(*v as usize),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected non-negative integer attr '{name}', got {other:?}",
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

fn get_attr_string(model: &Model, name: &str, default: &str) -> Result<String> {
    match model.attrs.get(name) {
        None => Ok(default.to_string()),
        Some(ExtValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected string attr '{name}', got {other:?}",
            model.name
        ))),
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

fn infer_input_width(x: Option<&ThincValue>) -> Option<usize> {
    match x? {
        ThincValue::Floats2d(m) => Some(m.ncols()),
        ThincValue::Floats2dList(xs) => xs.first().map(Floats2d::ncols),
        ThincValue::Pair(first, _) => infer_input_width(Some(first.as_ref())),
        _ => None,
    }
}

fn sample_dropout_mask(len: usize, rate: f32, ctx: &ModelContext<'_>, salt: u64) -> Vec<f32> {
    if !ctx.is_train || rate <= 0.0 {
        return vec![1.0_f32; len];
    }
    let scale = 1.0_f32 / (1.0_f32 - rate);
    let mut rng = ctx.rng_for(salt);
    let mut mask = Vec::with_capacity(len);
    for _ in 0..len {
        let keep = (rng_unit_f64(&mut rng) as f32) >= rate;
        mask.push(if keep { scale } else { 0.0_f32 });
    }
    mask
}

fn apply_mask(mat: &Floats2d, mask: &[f32]) -> Result<Floats2d> {
    let s = mat.as_slice()?;
    let out: Vec<f32> = s.iter().zip(mask.iter()).map(|(&a, &m)| a * m).collect();
    Floats2d::from_vec(mat.nrows(), mat.ncols(), out)
}

fn add_bias_2d(mat: &Floats2d, bias: &Floats1d) -> Result<Floats2d> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let m_s = mat.as_slice()?;
    let b_s = bias.as_slice()?;
    if b_s.len() != cols {
        return Err(SpacyError::Tensor(format!(
            "bias width {} != matrix ncols {cols}",
            b_s.len()
        )));
    }
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            out[base + c] = m_s[base + c] + b_s[c];
        }
    }
    Floats2d::from_vec(rows, cols, out)
}

fn sum_rows_2d(mat: &Floats2d) -> Result<Floats1d> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let s = mat.as_slice()?;
    let mut acc = vec![0.0_f64; cols];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            acc[c] += f64::from(s[base + c]);
        }
    }
    Ok(Floats1d::from_vec(
        acc.into_iter().map(|v| v as f32).collect(),
    ))
}

fn inc_grad_1d(model: &mut Model, name: &str, grad: Floats1d) -> Result<()> {
    model.inc_grad(name, NdArray::from(grad))
}

fn inc_grad_2d(model: &mut Model, name: &str, grad: Floats2d) -> Result<()> {
    model.inc_grad(name, NdArray::from(grad))
}

/// Unfold `[batch, seq_len, in_c]` into `[batch * seq_len, in_c * kernel_size]` using zero padding
/// `pad = window_size` (stride 1, length-preserving `kernel_size = 2 * window_size + 1`).
fn im2col_1d(
    input: &Floats2d,
    batch: usize,
    seq_len: usize,
    in_c: usize,
    window_size: usize,
) -> Result<Floats2d> {
    let k = 2 * window_size + 1;
    let src = input.as_slice()?;
    let mut cols = vec![0.0_f32; batch * seq_len * in_c * k];
    for b in 0..batch {
        for p in 0..seq_len {
            let dst_base = (b * seq_len + p) * (in_c * k);
            for kw in 0..k {
                let src_p = p as isize + kw as isize - window_size as isize;
                if src_p >= 0 && (src_p as usize) < seq_len {
                    let src_base = (b * seq_len + src_p as usize) * in_c;
                    for c in 0..in_c {
                        cols[dst_base + c * k + kw] = src[src_base + c];
                    }
                }
            }
        }
    }
    Floats2d::from_vec(batch * seq_len, in_c * k, cols)
}

/// Fold `d_cols` `[batch * seq_len, in_c * kernel_size]` back to `d_input` `[batch * seq_len, in_c]`.
fn col2im_1d(
    d_cols: &Floats2d,
    batch: usize,
    seq_len: usize,
    in_c: usize,
    window_size: usize,
) -> Result<Floats2d> {
    let k = 2 * window_size + 1;
    let src = d_cols.as_slice()?;
    let mut acc = vec![0.0_f64; batch * seq_len * in_c];
    for b in 0..batch {
        for p in 0..seq_len {
            let src_base = (b * seq_len + p) * (in_c * k);
            for kw in 0..k {
                let dst_p = p as isize + kw as isize - window_size as isize;
                if dst_p >= 0 && (dst_p as usize) < seq_len {
                    let dst_base = (b * seq_len + dst_p as usize) * in_c;
                    for c in 0..in_c {
                        acc[dst_base + c] += f64::from(src[src_base + c * k + kw]);
                    }
                }
            }
        }
    }
    Floats2d::from_vec(
        batch * seq_len,
        in_c,
        acc.into_iter().map(|v| v as f32).collect(),
    )
}

/// Map relative token offset `(head_idx - word_idx)` into `[0, max_distance - 1]`.
///
/// Offsets outside `[-(max_distance - 2)/2, (max_distance - 2)/2]` map to the `"too_far"` bucket
/// `max_distance - 1`, matching `pytorch_span_resolver_model.py`.
#[must_use]
pub fn span_distance_bucket(head_idx: usize, word_idx: usize, max_distance: usize) -> usize {
    let rel = head_idx as isize - word_idx as isize;
    let half = (max_distance as isize - 2) / 2;
    let shifted = rel + half;
    if shifted < 0 || shifted > max_distance as isize - 2 {
        max_distance - 1
    } else {
        shifted as usize
    }
}

fn extract_doc_head_meta(
    doc: &spacy_core::tokens::doc::Doc,
    prefix: &str,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let sent_ids = get_sentence_ids(doc);
    let mut heads: Vec<i32> = Vec::new();
    for (key, group) in doc.spans() {
        if !matches_coref_prefix(prefix, key) {
            continue;
        }
        for rec in group.records() {
            if rec.end <= rec.start {
                return Err(SpacyError::InvalidInput(format!(
                    "HeadDataProvider encountered empty span [{}, {}) in group '{key}'",
                    rec.start, rec.end
                )));
            }
            if rec.end - rec.start > 1 {
                emit_warning(
                    "W126",
                    &format!(
                        "Input span in '{key}' has length {}, expected 1.",
                        rec.end - rec.start
                    ),
                );
            }
            heads.push(rec.start as i32);
        }
    }
    Ok((sent_ids, heads))
}

/// Metadata extraction [`LayerOp`] producing `(sent_ids, head_ids)` from `ctx.docs` for
/// [`SpanResolverOp`].
#[derive(Debug, Clone, Copy)]
pub struct HeadDataProviderOp;

impl LayerOp for HeadDataProviderOp {
    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if ctx.docs.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "HeadDataProvider requires at least 1 document",
            )));
        }
        let prefix = get_attr_string(model, "prefix", DEFAULT_CLUSTER_HEAD_PREFIX)?;
        if ctx.docs.len() == 1 {
            let (sent_ids, heads) = extract_doc_head_meta(&ctx.docs[0], &prefix)?;
            let out = ThincValue::Pair(
                Box::new(ThincValue::Ints1d(Ints1d::from_vec(sent_ids))),
                Box::new(ThincValue::Ints1d(Ints1d::from_vec(heads))),
            );
            return Ok((out, Backprop::empty_docs()));
        }

        let mut sent_list = Vec::with_capacity(ctx.docs.len());
        let mut head_list = Vec::with_capacity(ctx.docs.len());
        for doc in ctx.docs {
            let (sids, hids) = extract_doc_head_meta(doc, &prefix)?;
            let s_len = sids.len();
            let h_len = hids.len();
            sent_list.push(Ints2d::from_vec(1, s_len, sids)?);
            head_list.push(Ints2d::from_vec(1, h_len, hids)?);
        }
        let out = ThincValue::Pair(
            Box::new(ThincValue::Ints2dList(sent_list)),
            Box::new(ThincValue::Ints2dList(head_list)),
        );
        Ok((out, Backprop::empty_docs()))
    }
}

/// Construct a [`HeadDataProviderOp`] [`Model`] reading `doc.spans` matching `prefix`.
pub fn head_data_provider(prefix: impl Into<String>) -> Result<Model> {
    let prefix = prefix.into();
    if prefix.trim().is_empty() {
        return Err(invalid_param(
            "HeadDataProvider",
            "prefix must not be empty or whitespace-only",
        ));
    }
    let mut m = Model::new("HeadDataProvider", Arc::new(HeadDataProviderOp));
    m.attrs
        .insert(String::from("prefix"), ExtValue::String(prefix));
    Ok(m)
}

/// Pure safe Rust `SpanResolver` neural [`LayerOp`] (`spacy-experimental.SpanResolverLayer.v1`).
///
/// Consumes `Pair(words: Floats2d | Floats2dList, Pair(sent_ids: Ints1d, head_ids: Ints1d))`
/// and produces `Floats3d` of shape `[n_heads, n_words, 2]`.
#[derive(Debug, Clone, Copy)]
pub struct SpanResolverOp;

impl LayerOp for SpanResolverOp {
    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let input_size = match model.maybe_get_dim("nI").or_else(|| infer_input_width(x)) {
            Some(v) if v > 0 => v,
            _ => {
                return Err(SpacyError::Tensor(String::from(
                    "SpanResolver requires nI dimension or non-empty input during init",
                )));
            }
        };
        model.set_dim("nI", input_size, true)?;

        let hidden_size = get_attr_usize(model, "hidden_size", 1024)?;
        let dist_emb_size = get_attr_usize(model, "distance_embedding_size", 64)?;
        let conv_channels = get_attr_usize(model, "conv_channels", 4)?;
        let window_size = get_attr_usize(model, "window_size", 1)?;
        let max_distance = get_attr_usize(model, "max_distance", 128)?;
        let _dropout =
            validate_dropout_rate(get_attr_f32(model, "dropout_rate", 0.3)?, "SpanResolver")?;

        if hidden_size == 0 || dist_emb_size == 0 || conv_channels == 0 {
            return Err(invalid_param(
                "SpanResolver",
                "hidden_size, distance_embedding_size, and conv_channels must be > 0",
            ));
        }
        if max_distance < 2 || !max_distance.is_multiple_of(2) {
            return Err(invalid_param(
                "SpanResolver",
                format!("max_distance must be an even integer >= 2, got {max_distance}"),
            ));
        }

        if model.get_param("emb").is_err() {
            let pair_dim = input_size * 2 + dist_emb_size;
            let mid_size = hidden_size.min(256);
            let k = 2 * window_size + 1;

            model.set_param(
                "emb",
                Some(NdArray::from(Floats2d::from_vec(
                    max_distance,
                    dist_emb_size,
                    xavier_uniform_vec(
                        max_distance,
                        dist_emb_size,
                        max_distance * dist_emb_size,
                        rng,
                    ),
                )?)),
            );
            model.set_param(
                "ffnn_w1",
                Some(NdArray::from(Floats2d::from_vec(
                    hidden_size,
                    pair_dim,
                    xavier_uniform_vec(pair_dim, hidden_size, hidden_size * pair_dim, rng),
                )?)),
            );
            model.set_param("ffnn_b1", Some(NdArray::from(Floats1d::zeros(hidden_size))));

            model.set_param(
                "ffnn_w2",
                Some(NdArray::from(Floats2d::from_vec(
                    mid_size,
                    hidden_size,
                    xavier_uniform_vec(hidden_size, mid_size, mid_size * hidden_size, rng),
                )?)),
            );
            model.set_param("ffnn_b2", Some(NdArray::from(Floats1d::zeros(mid_size))));

            model.set_param(
                "ffnn_w3",
                Some(NdArray::from(Floats2d::from_vec(
                    dist_emb_size,
                    mid_size,
                    xavier_uniform_vec(mid_size, dist_emb_size, dist_emb_size * mid_size, rng),
                )?)),
            );
            model.set_param(
                "ffnn_b3",
                Some(NdArray::from(Floats1d::zeros(dist_emb_size))),
            );

            model.set_param(
                "conv1_w",
                Some(NdArray::from(Floats2d::from_vec(
                    conv_channels,
                    dist_emb_size * k,
                    xavier_uniform_vec(
                        dist_emb_size * k,
                        conv_channels,
                        conv_channels * dist_emb_size * k,
                        rng,
                    ),
                )?)),
            );
            model.set_param(
                "conv1_b",
                Some(NdArray::from(Floats1d::zeros(conv_channels))),
            );

            model.set_param(
                "conv2_w",
                Some(NdArray::from(Floats2d::from_vec(
                    2,
                    conv_channels * k,
                    xavier_uniform_vec(conv_channels * k, 2, 2 * conv_channels * k, rng),
                )?)),
            );
            model.set_param("conv2_b", Some(NdArray::from(Floats1d::zeros(2))));
        }
        Ok(())
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ThincValue::Pair(words_box, meta_box) = input else {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver expected Pair(words, (sent_ids, head_ids)), got {}",
                input.kind_name()
            )));
        };
        let ThincValue::Pair(sent_box, head_box) = *meta_box else {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver expected Pair(sent_ids, head_ids), got {}",
                meta_box.kind_name()
            )));
        };

        // Multi-document batch path: Floats2dList + Pair(Ints2dList, Ints2dList)
        if let (
            ThincValue::Floats2dList(words_list),
            ThincValue::Ints2dList(sent_list),
            ThincValue::Ints2dList(head_list),
        ) = (&*words_box, &*sent_box, &*head_box)
        {
            if words_list.len() != sent_list.len() || words_list.len() != head_list.len() {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver batch mismatch: {} words, {} sent_ids, {} head_ids",
                    words_list.len(),
                    sent_list.len(),
                    head_list.len()
                )));
            }
            let mut flat_scores_list = Vec::with_capacity(words_list.len());
            let mut shapes = Vec::with_capacity(words_list.len());
            let mut bps = Vec::with_capacity(words_list.len());
            for (doc_i, ((w_mat, s_mat), h_mat)) in words_list
                .iter()
                .zip(sent_list.iter())
                .zip(head_list.iter())
                .enumerate()
            {
                let s_arr = Ints1d::from_vec(s_mat.as_slice()?.to_vec());
                let h_arr = Ints1d::from_vec(h_mat.as_slice()?.to_vec());
                let (out, bp) = self.begin_update_single(
                    model,
                    w_mat.clone(),
                    false,
                    s_arr,
                    h_arr,
                    ctx,
                    doc_i as u64,
                )?;
                let ThincValue::Floats3d(sc3) = out else {
                    return Err(SpacyError::Internal(String::from(
                        "SpanResolver single-doc forward did not return Floats3d",
                    )));
                };
                let shape = sc3.shape();
                let flat =
                    Floats2d::from_vec(shape[0] * shape[1], shape[2], sc3.as_slice()?.to_vec())?;
                flat_scores_list.push(flat);
                shapes.push(shape);
                bps.push(bp);
            }
            let batch_bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
                let d_list = d_y.into_floats2d_list()?;
                if d_list.len() != bps.len() {
                    return Err(SpacyError::Tensor(format!(
                        "SpanResolver batch backward length mismatch: {} vs {}",
                        d_list.len(),
                        bps.len()
                    )));
                }
                let mut d_words_list = Vec::with_capacity(d_list.len());
                for ((d_flat, shape), bp) in d_list.into_iter().zip(shapes).zip(bps) {
                    let d3 = Floats3d::from_vec(
                        shape[0],
                        shape[1],
                        shape[2],
                        d_flat.as_slice()?.to_vec(),
                    )?;
                    let d_pair = bp.apply(ThincValue::Floats3d(d3), m, ops)?;
                    let ThincValue::Pair(first, _) = d_pair else {
                        return Err(SpacyError::Internal(String::from(
                            "SpanResolver single-doc backward did not return Pair",
                        )));
                    };
                    d_words_list.push(first.into_floats2d()?);
                }
                Ok(ThincValue::Pair(
                    Box::new(ThincValue::Floats2dList(d_words_list)),
                    Box::new(ThincValue::DocsInput),
                ))
            });
            return Ok((ThincValue::Floats2dList(flat_scores_list), batch_bp));
        }

        let (words, words_was_list) = match *words_box {
            ThincValue::Floats2d(m) => (m, false),
            ThincValue::Floats2dList(mut xs) => {
                if xs.len() != 1 {
                    return Err(SpacyError::InvalidInput(format!(
                        "SpanResolver expects 1 doc tensor per single call, got {}",
                        xs.len()
                    )));
                }
                (xs.remove(0), true)
            }
            other => {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver expected Floats2d or Floats2dList, got {}",
                    other.kind_name()
                )));
            }
        };
        let ThincValue::Ints1d(sent_ids_arr) = *sent_box else {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver expected Ints1d sent_ids, got {}",
                sent_box.kind_name()
            )));
        };
        let ThincValue::Ints1d(head_ids_arr) = *head_box else {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver expected Ints1d head_ids, got {}",
                head_box.kind_name()
            )));
        };
        self.begin_update_single(
            model,
            words,
            words_was_list,
            sent_ids_arr,
            head_ids_arr,
            ctx,
            0,
        )
    }
}

impl SpanResolverOp {
    #[allow(clippy::too_many_arguments)]
    fn begin_update_single(
        &self,
        model: &Model,
        words: Floats2d,
        words_was_list: bool,
        sent_ids_arr: Ints1d,
        head_ids_arr: Ints1d,
        ctx: &ModelContext<'_>,
        doc_salt: u64,
    ) -> Result<(ThincValue, Backprop)> {
        let salt_base = doc_salt.wrapping_mul(0x9E37_79B9);
        let input_size = model.get_dim("nI")?;
        if words.ncols() != input_size {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver input width mismatch: expected {input_size}, got {}",
                words.ncols()
            )));
        }

        let n_words = words.nrows();
        let sent_ids = sent_ids_arr.as_slice()?;
        let head_ids_raw = head_ids_arr.as_slice()?;
        if sent_ids.len() != n_words {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver sent_ids length {} != n_words {n_words}",
                sent_ids.len()
            )));
        }

        let n_heads = head_ids_raw.len();
        if n_heads == 0 || n_words == 0 {
            let empty_scores = Floats3d::zeros(0, n_words, 2)?;
            let bp = Backprop::new(move |_d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let d_w = Floats2d::zeros(n_words, input_size)?;
                let first = if words_was_list {
                    ThincValue::Floats2dList(vec![d_w])
                } else {
                    ThincValue::Floats2d(d_w)
                };
                Ok(ThincValue::Pair(
                    Box::new(first),
                    Box::new(ThincValue::DocsInput),
                ))
            });
            return Ok((ThincValue::Floats3d(empty_scores), bp));
        }

        let mut head_ids = Vec::with_capacity(n_heads);
        for &h in head_ids_raw {
            if h < 0 || (h as usize) >= n_words {
                return Err(SpacyError::InvalidInput(format!(
                    "SpanResolver head index {h} out of bounds for doc length {n_words}"
                )));
            }
            head_ids.push(h as usize);
        }

        let dist_emb_size = get_attr_usize(model, "distance_embedding_size", 64)?;
        let conv_channels = get_attr_usize(model, "conv_channels", 4)?;
        let window_size = get_attr_usize(model, "window_size", 1)?;
        let max_distance = get_attr_usize(model, "max_distance", 128)?;
        let dropout =
            validate_dropout_rate(get_attr_f32(model, "dropout_rate", 0.3)?, "SpanResolver")?;

        let emb = param_2d(model, "emb")?;
        let ffnn_w1 = param_2d(model, "ffnn_w1")?;
        let ffnn_b1 = param_1d(model, "ffnn_b1")?;
        let ffnn_w2 = param_2d(model, "ffnn_w2")?;
        let ffnn_b2 = param_1d(model, "ffnn_b2")?;
        let ffnn_w3 = param_2d(model, "ffnn_w3")?;
        let ffnn_b3 = param_1d(model, "ffnn_b3")?;
        let conv1_w = param_2d(model, "conv1_w")?;
        let conv1_b = param_1d(model, "conv1_b")?;
        let conv2_w = param_2d(model, "conv2_w")?;
        let conv2_b = param_1d(model, "conv2_b")?;

        // Build per-head same-sentence candidate positions.
        let mut head_cols: Vec<Vec<usize>> = Vec::with_capacity(n_heads);
        let mut max_sent_len = 0usize;
        for &h_idx in &head_ids {
            let h_sent = sent_ids[h_idx];
            let mut cols = Vec::new();
            for (w, &w_sent) in sent_ids.iter().enumerate() {
                if w_sent == h_sent {
                    cols.push(w);
                }
            }
            if cols.len() > max_sent_len {
                max_sent_len = cols.len();
            }
            head_cols.push(cols);
        }

        let pair_dim = input_size * 2 + dist_emb_size;
        let words_s = words.as_slice()?;
        let emb_s = emb.as_slice()?;
        let total_slots = n_heads * max_sent_len;
        let mut padded_pairs_vec = vec![0.0_f32; total_slots * pair_dim];
        let mut slot_buckets: Vec<Vec<usize>> = Vec::with_capacity(n_heads);

        for (h, cols) in head_cols.iter().enumerate() {
            let h_word = head_ids[h];
            let h_slice = &words_s[h_word * input_size..(h_word + 1) * input_size];
            let mut buckets_h = Vec::with_capacity(cols.len());
            for (p, &w_idx) in cols.iter().enumerate() {
                let w_slice = &words_s[w_idx * input_size..(w_idx + 1) * input_size];
                let b_id = span_distance_bucket(h_word, w_idx, max_distance);
                buckets_h.push(b_id);
                let e_slice = &emb_s[b_id * dist_emb_size..(b_id + 1) * dist_emb_size];
                let dst = &mut padded_pairs_vec
                    [(h * max_sent_len + p) * pair_dim..(h * max_sent_len + p + 1) * pair_dim];
                dst[0..input_size].copy_from_slice(h_slice);
                dst[input_size..2 * input_size].copy_from_slice(w_slice);
                dst[2 * input_size..pair_dim].copy_from_slice(e_slice);
            }
            slot_buckets.push(buckets_h);
        }

        let padded_pairs = Floats2d::from_vec(total_slots, pair_dim, padded_pairs_vec)?;

        // 3-layer FFNN: Linear -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear
        let z1 = add_bias_2d(
            &ctx.ops.gemm(&padded_pairs, &ffnn_w1, false, true)?,
            &ffnn_b1,
        )?;
        let a1 = Floats2d::from_vec(
            z1.nrows(),
            z1.ncols(),
            z1.as_slice()?.iter().map(|&v| v.max(0.0)).collect(),
        )?;
        let drop_mask1 = sample_dropout_mask(a1.size(), dropout, ctx, salt_base ^ 0x501);
        let h1 = apply_mask(&a1, &drop_mask1)?;

        let z2 = add_bias_2d(&ctx.ops.gemm(&h1, &ffnn_w2, false, true)?, &ffnn_b2)?;
        let a2 = Floats2d::from_vec(
            z2.nrows(),
            z2.ncols(),
            z2.as_slice()?.iter().map(|&v| v.max(0.0)).collect(),
        )?;
        let drop_mask2 = sample_dropout_mask(a2.size(), dropout, ctx, salt_base ^ 0x502);
        let h2 = apply_mask(&a2, &drop_mask2)?;

        let ffnn_out = add_bias_2d(&ctx.ops.gemm(&h2, &ffnn_w3, false, true)?, &ffnn_b3)?;

        // 2-layer 1D Conv (padding = window_size preserves max_sent_len)
        let col1 = im2col_1d(&ffnn_out, n_heads, max_sent_len, dist_emb_size, window_size)?;
        let conv1_out = add_bias_2d(&ctx.ops.gemm(&col1, &conv1_w, false, true)?, &conv1_b)?;

        let col2 = im2col_1d(
            &conv1_out,
            n_heads,
            max_sent_len,
            conv_channels,
            window_size,
        )?;
        let conv2_out = add_bias_2d(&ctx.ops.gemm(&col2, &conv2_w, false, true)?, &conv2_b)?;
        let conv2_s = conv2_out.as_slice()?;

        // Scatter into [n_heads, n_words, 2], -inf outside same sentence (and invalid bounds at eval)
        let mut scores_vec = vec![f32::NEG_INFINITY; n_heads * n_words * 2];
        for (h, cols) in head_cols.iter().enumerate() {
            let h_word = head_ids[h];
            for (p, &w_idx) in cols.iter().enumerate() {
                let src_base = (h * max_sent_len + p) * 2;
                let dst_base = (h * n_words + w_idx) * 2;
                let mut start_s = conv2_s[src_base];
                let mut end_s = conv2_s[src_base + 1];
                if !ctx.is_train {
                    if w_idx > h_word {
                        start_s = f32::NEG_INFINITY;
                    }
                    if w_idx < h_word {
                        end_s = f32::NEG_INFINITY;
                    }
                }
                scores_vec[dst_base] = start_s;
                scores_vec[dst_base + 1] = end_s;
            }
        }
        let scores = Floats3d::from_vec(n_heads, n_words, 2, scores_vec.clone())?;

        let bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
            let ThincValue::Floats3d(d_scores) = d_y else {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver backward expected Floats3d, got {}",
                    d_y.kind_name()
                )));
            };
            if d_scores.shape() != [n_heads, n_words, 2] {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver backward shape mismatch: got {:?}, expected [{n_heads}, {n_words}, 2]",
                    d_scores.shape()
                )));
            }
            let d_scores_s = d_scores.as_slice()?;
            let mut d_conv2_vec = vec![0.0_f32; total_slots * 2];
            for (h, cols) in head_cols.iter().enumerate() {
                for (p, &w_idx) in cols.iter().enumerate() {
                    let src_base = (h * n_words + w_idx) * 2;
                    let dst_base = (h * max_sent_len + p) * 2;
                    if scores_vec[src_base].is_finite() {
                        d_conv2_vec[dst_base] = d_scores_s[src_base];
                    }
                    if scores_vec[src_base + 1].is_finite() {
                        d_conv2_vec[dst_base + 1] = d_scores_s[src_base + 1];
                    }
                }
            }
            let d_conv2_out = Floats2d::from_vec(total_slots, 2, d_conv2_vec)?;

            let conv2_w_cur = param_2d(m, "conv2_w")?;
            let conv1_w_cur = param_2d(m, "conv1_w")?;
            let ffnn_w3_cur = param_2d(m, "ffnn_w3")?;
            let ffnn_w2_cur = param_2d(m, "ffnn_w2")?;
            let ffnn_w1_cur = param_2d(m, "ffnn_w1")?;

            // Conv2 backward
            let d_conv2_w = ops.gemm(&d_conv2_out, &col2, true, false)?;
            let d_conv2_b = sum_rows_2d(&d_conv2_out)?;
            inc_grad_2d(m, "conv2_w", d_conv2_w)?;
            inc_grad_1d(m, "conv2_b", d_conv2_b)?;
            let d_col2 = ops.gemm(&d_conv2_out, &conv2_w_cur, false, false)?;
            let d_conv1_out =
                col2im_1d(&d_col2, n_heads, max_sent_len, conv_channels, window_size)?;

            // Conv1 backward
            let d_conv1_w = ops.gemm(&d_conv1_out, &col1, true, false)?;
            let d_conv1_b = sum_rows_2d(&d_conv1_out)?;
            inc_grad_2d(m, "conv1_w", d_conv1_w)?;
            inc_grad_1d(m, "conv1_b", d_conv1_b)?;
            let d_col1 = ops.gemm(&d_conv1_out, &conv1_w_cur, false, false)?;
            let d_ffnn_out = col2im_1d(&d_col1, n_heads, max_sent_len, dist_emb_size, window_size)?;

            // FFNN layer 3 backward
            let d_w3 = ops.gemm(&d_ffnn_out, &h2, true, false)?;
            let d_b3 = sum_rows_2d(&d_ffnn_out)?;
            inc_grad_2d(m, "ffnn_w3", d_w3)?;
            inc_grad_1d(m, "ffnn_b3", d_b3)?;
            let d_h2 = ops.gemm(&d_ffnn_out, &ffnn_w3_cur, false, false)?;

            // FFNN layer 2 backward (dropout + ReLU)
            let d_a2 = apply_mask(&d_h2, &drop_mask2)?;
            let d_z2_vec: Vec<f32> = d_a2
                .as_slice()?
                .iter()
                .zip(z2.as_slice()?.iter())
                .map(|(&da, &zv)| if zv > 0.0 { da } else { 0.0 })
                .collect();
            let d_z2 = Floats2d::from_vec(d_a2.nrows(), d_a2.ncols(), d_z2_vec)?;
            let d_w2 = ops.gemm(&d_z2, &h1, true, false)?;
            let d_b2 = sum_rows_2d(&d_z2)?;
            inc_grad_2d(m, "ffnn_w2", d_w2)?;
            inc_grad_1d(m, "ffnn_b2", d_b2)?;
            let d_h1 = ops.gemm(&d_z2, &ffnn_w2_cur, false, false)?;

            // FFNN layer 1 backward (dropout + ReLU)
            let d_a1 = apply_mask(&d_h1, &drop_mask1)?;
            let d_z1_vec: Vec<f32> = d_a1
                .as_slice()?
                .iter()
                .zip(z1.as_slice()?.iter())
                .map(|(&da, &zv)| if zv > 0.0 { da } else { 0.0 })
                .collect();
            let d_z1 = Floats2d::from_vec(d_a1.nrows(), d_a1.ncols(), d_z1_vec)?;
            let d_w1 = ops.gemm(&d_z1, &padded_pairs, true, false)?;
            let d_b1 = sum_rows_2d(&d_z1)?;
            inc_grad_2d(m, "ffnn_w1", d_w1)?;
            inc_grad_1d(m, "ffnn_b1", d_b1)?;
            let d_padded_pairs = ops.gemm(&d_z1, &ffnn_w1_cur, false, false)?;

            // Scatter back into d_words and d_emb for valid same-sentence slots only
            let d_pair_s = d_padded_pairs.as_slice()?;
            let mut d_words_acc = vec![0.0_f64; n_words * input_size];
            let mut d_emb_acc = vec![0.0_f64; max_distance * dist_emb_size];
            for (h, cols) in head_cols.iter().enumerate() {
                let h_word = head_ids[h];
                let h_base = h_word * input_size;
                for (p, &w_idx) in cols.iter().enumerate() {
                    let w_base = w_idx * input_size;
                    let b_base = slot_buckets[h][p] * dist_emb_size;
                    let dp = &d_pair_s
                        [(h * max_sent_len + p) * pair_dim..(h * max_sent_len + p + 1) * pair_dim];
                    for d in 0..input_size {
                        d_words_acc[h_base + d] += f64::from(dp[d]);
                        d_words_acc[w_base + d] += f64::from(dp[input_size + d]);
                    }
                    for d in 0..dist_emb_size {
                        d_emb_acc[b_base + d] += f64::from(dp[2 * input_size + d]);
                    }
                }
            }
            inc_grad_2d(
                m,
                "emb",
                Floats2d::from_vec(
                    max_distance,
                    dist_emb_size,
                    d_emb_acc.into_iter().map(|v| v as f32).collect(),
                )?,
            )?;

            let d_words = Floats2d::from_vec(
                n_words,
                input_size,
                d_words_acc.into_iter().map(|v| v as f32).collect(),
            )?;
            let first = if words_was_list {
                ThincValue::Floats2dList(vec![d_words])
            } else {
                ThincValue::Floats2d(d_words)
            };
            Ok(ThincValue::Pair(
                Box::new(first),
                Box::new(ThincValue::DocsInput),
            ))
        });

        Ok((ThincValue::Floats3d(scores), bp))
    }
}

/// Construct the standalone `SpanResolver` layer (`spacy-experimental.SpanResolverLayer.v1`).
#[allow(clippy::too_many_arguments)]
pub fn span_resolver_layer(
    n_i: Option<usize>,
    hidden_size: usize,
    distance_embedding_size: usize,
    conv_channels: usize,
    window_size: usize,
    max_distance: usize,
    dropout: f32,
) -> Result<Model> {
    if let Some(0) = n_i {
        return Err(invalid_param("SpanResolver", "nI must be > 0"));
    }
    if hidden_size == 0 || distance_embedding_size == 0 || conv_channels == 0 {
        return Err(invalid_param(
            "SpanResolver",
            "hidden_size, distance_embedding_size, and conv_channels must be > 0",
        ));
    }
    if max_distance < 2 || !max_distance.is_multiple_of(2) {
        return Err(invalid_param(
            "SpanResolver",
            format!("max_distance must be an even integer >= 2, got {max_distance}"),
        ));
    }
    let dropout = validate_dropout_rate(dropout, "SpanResolver")?;

    let mut m = Model::new("span_resolver", Arc::new(SpanResolverOp));
    m.dims.insert(String::from("nI"), n_i);
    for pname in [
        "emb", "ffnn_w1", "ffnn_b1", "ffnn_w2", "ffnn_b2", "ffnn_w3", "ffnn_b3", "conv1_w",
        "conv1_b", "conv2_w", "conv2_b",
    ] {
        m.params.insert(String::from(pname), None);
    }
    m.attrs.insert(
        String::from("hidden_size"),
        ExtValue::Int(hidden_size as i64),
    );
    m.attrs.insert(
        String::from("distance_embedding_size"),
        ExtValue::Int(distance_embedding_size as i64),
    );
    m.attrs.insert(
        String::from("conv_channels"),
        ExtValue::Int(conv_channels as i64),
    );
    m.attrs.insert(
        String::from("window_size"),
        ExtValue::Int(window_size as i64),
    );
    m.attrs.insert(
        String::from("max_distance"),
        ExtValue::Int(max_distance as i64),
    );
    m.attrs.insert(
        String::from("dropout_rate"),
        ExtValue::Float(f64::from(dropout)),
    );
    Ok(m)
}

/// Build `@architectures = "spacy-experimental.SpanResolver.v1"` combining
/// `(tok2vec & HeadDataProvider(prefix)) >> span_resolver` with named refs `"tok2vec"`,
/// `"head_data"`, and `"span_resolver"` (`DQ-277`).
#[allow(clippy::too_many_arguments)]
pub fn build_span_resolver_model(
    tok2vec: Model,
    hidden_size: usize,
    distance_embedding_size: usize,
    conv_channels: usize,
    window_size: usize,
    max_distance: usize,
    prefix: impl Into<String>,
) -> Result<Model> {
    let n_i = tok2vec.maybe_get_dim("nO");
    let head_info = head_data_provider(prefix)?;
    let resolver = span_resolver_layer(
        n_i,
        hidden_size,
        distance_embedding_size,
        conv_channels,
        window_size,
        max_distance,
        0.3,
    )?;
    let paired = tuplify(tok2vec, head_info);
    let mut model = chain(vec![paired, resolver]);
    model.set_ref_path("tok2vec", Some(vec![0, 0]))?;
    model.set_ref_path("head_data", Some(vec![0, 1]))?;
    model.set_ref_path("span_resolver", Some(vec![1]))?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use spacy_ml::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use spacy_tensor::{CpuOps, FloatTolerance, compare_f32_slices};

    use super::*;

    /// Test-only wrapper turning `Floats2d` into `Pair(Floats2d, Pair(sent_ids, head_ids))` so
    /// `check_model_grads(..., check_input = true)` checks both input and parameter gradients.
    #[derive(Debug)]
    struct FixedHeadMetaOp {
        sent_ids: Vec<i32>,
        head_ids: Vec<i32>,
    }

    impl LayerOp for FixedHeadMetaOp {
        fn begin_update(
            &self,
            _model: &Model,
            input: ThincValue,
            _ctx: &ModelContext<'_>,
        ) -> Result<(ThincValue, Backprop)> {
            let meta = ThincValue::Pair(
                Box::new(ThincValue::Ints1d(Ints1d::from_vec(self.sent_ids.clone()))),
                Box::new(ThincValue::Ints1d(Ints1d::from_vec(self.head_ids.clone()))),
            );
            let out = ThincValue::Pair(Box::new(input), Box::new(meta));
            let bp = Backprop::new(|d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let ThincValue::Pair(first, _) = d_y else {
                    return Err(SpacyError::Tensor(String::from("expected Pair")));
                };
                Ok(*first)
            });
            Ok((out, bp))
        }
    }

    #[test]
    fn span_distance_bucket_matches_upstream_and_rejects_odd_max_distance() {
        assert_eq!(span_distance_bucket(3, 3, 8), 3); // rel=0 -> 0 + (8-2)/2 = 3
        assert_eq!(span_distance_bucket(3, 6, 8), 0); // rel=-3 -> 0
        assert_eq!(span_distance_bucket(6, 3, 8), 6); // rel=+3 -> 6
        assert_eq!(span_distance_bucket(0, 7, 8), 7); // too_far -> 7
        assert_eq!(span_distance_bucket(7, 0, 8), 7); // too_far -> 7

        assert!(matches!(
            span_resolver_layer(Some(4), 8, 4, 2, 1, 7, 0.0),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn span_resolver_layer_gradcheck_parity_eval_masking_and_wire_roundtrip() {
        let ops_det = CpuOps::deterministic();
        let ops_std = CpuOps::new();
        let mut layer = span_resolver_layer(Some(4), 6, 4, 2, 1, 8, 0.0).unwrap();
        let x = Floats2d::from_vec(
            5,
            4,
            vec![
                0.25, -0.35, 0.45, -0.15, //
                -0.21, 0.48, -0.19, 0.33, //
                0.31, 0.14, -0.42, 0.27, //
                -0.37, -0.11, 0.51, -0.29, //
                0.18, -0.44, 0.22, 0.39,
            ],
        )
        .unwrap();
        let input = ThincValue::Floats2d(x);
        let probe_in = Model::new(
            "fixed_head_meta",
            Arc::new(FixedHeadMetaOp {
                sent_ids: vec![0, 0, 0, 0, 0],
                head_ids: vec![1, 3],
            }),
        );
        let ctx_train = ModelContext::new(&ops_det, &[], true).with_seed(11);
        let mut rng = Rng::seed_from_u64(19);
        layer
            .initialize(Some(&input), None, &ctx_train, &mut rng)
            .unwrap();
        let probe = chain(vec![probe_in, layer.clone()]);

        let rep = check_model_grads(
            &probe,
            &input,
            &ctx_train,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.unwrap() < 5e-3);
        assert_eq!(rep.param_max_abs_diffs.len(), 11);

        // Inference masking enforces start <= head <= end and cross-sentence -inf
        let meta = ThincValue::Pair(
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(vec![0, 0, 0, 1, 1]))),
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(vec![1, 4]))),
        );
        let pair_in = ThincValue::Pair(Box::new(input.clone()), Box::new(meta));
        let ThincValue::Floats3d(eval_det) = layer
            .predict(pair_in.clone(), &ModelContext::new(&ops_det, &[], false))
            .unwrap()
        else {
            panic!("expected Floats3d");
        };
        let ThincValue::Floats3d(eval_std) = layer
            .predict(pair_in.clone(), &ModelContext::new(&ops_std, &[], false))
            .unwrap()
        else {
            panic!("expected Floats3d");
        };
        assert_eq!(eval_det.shape(), [2, 5, 2]);
        let s_det = eval_det.as_slice().unwrap();
        let s_std = eval_std.as_slice().unwrap();
        // Head 0 is token 1 in sent 0 (tokens 0..=2):
        // start channel (0): valid for w <= 1 -> w=0,1 finite; w=2,3,4 -inf
        assert!(s_det[0].is_finite());
        assert!(s_det[2].is_finite());
        assert!(s_det[4].is_infinite() && s_det[4].is_sign_negative());
        assert!(s_det[6].is_infinite() && s_det[6].is_sign_negative());
        // end channel (1): valid for w >= 1 in sent 0 -> w=1,2 finite; w=0,3,4 -inf
        assert!(s_det[1].is_infinite() && s_det[1].is_sign_negative());
        assert!(s_det[3].is_finite());
        assert!(s_det[5].is_finite());
        assert!(s_det[7].is_infinite() && s_det[7].is_sign_negative());

        // Parity on finite entries
        let finite_det: Vec<f32> = s_det.iter().copied().filter(|v| v.is_finite()).collect();
        let finite_std: Vec<f32> = s_std.iter().copied().filter(|v| v.is_finite()).collect();
        assert!(
            compare_f32_slices(&finite_det, &finite_std, FloatTolerance::default())
                .unwrap()
                .passed
        );

        // set_dropout_rate sync + wire roundtrip
        layer.set_dropout_rate(0.15);
        assert!((layer.get_attr_f32("dropout_rate").unwrap() - 0.15).abs() < 1e-6);

        let bytes = layer.to_bytes().unwrap();
        let mut loaded = span_resolver_layer(Some(4), 6, 4, 2, 1, 8, 0.0).unwrap();
        loaded.from_bytes(&bytes).unwrap();
        let ThincValue::Floats3d(eval_loaded) = loaded
            .predict(pair_in, &ModelContext::new(&ops_det, &[], false))
            .unwrap()
        else {
            panic!("expected Floats3d");
        };
        assert_eq!(eval_det, eval_loaded);
    }
}
