//! Subword-to-token pooling operators ([`PoolingKind`]), learnable multi-layer [`ScalarWeight`]
//! (matching `curated_transformers v0.1.1`), and [`trfs2arrays`] forward/backward bridge (`DQ-292`).

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats1d, Floats2d, Floats3d, Ints1d, Ints2d, NdArray, Ops, Ragged};

use crate::align::{AlignmentBackprop, apply_alignment};
use crate::data_classes::TransformerData;
use crate::error::ensure_all_finite_f32;

// DD:DQ-292 — Implement 4 subword pooling operations, ScalarWeight with softmax + gamma + training dropout mask, and trfs2arrays forward/backward bridge.

/// Soft-mask penalty added to dropped layer logits during `ScalarWeight` training
/// (`curated_transformers v0.1.1: scalar_weight.py`).
const SCALAR_WEIGHT_DROP_PENALTY: f32 = -10_000.0;

/// Default dropout probability for [`ScalarWeight`] (`0.1`).
pub const DEFAULT_SCALAR_WEIGHT_DROPOUT: f32 = 0.1;

/// Subword-to-token reduction mode (`DQ-292`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PoolingKind {
    /// Average all aligned subword vectors per token (`reduce_mean`).
    #[default]
    ReduceMean,
    /// Elementwise maximum across aligned subwords per token, ties breaking to first index (`reduce_max`).
    ReduceMax,
    /// Select the last aligned subword vector per token (`reduce_last`).
    ReduceLast,
    /// Select the first aligned subword vector per token (`reduce_first`).
    ReduceFirst,
}

/// Backward state returned by [`PoolingKind::forward`].
#[derive(Debug, Clone)]
pub struct PoolingBackprop {
    kind: PoolingKind,
    lengths: Ints1d,
    max_which: Option<Ints2d>,
    starts_ends: Option<Ints1d>,
}

impl PoolingBackprop {
    /// Backpropagate token-level gradients `d_y` (`[n_tokens, width]`) back into ragged subword
    /// gradients (`[total_subwords, width]`).
    pub fn backward(&self, ops: &dyn Ops, d_y: &Floats2d) -> Result<Ragged<f32>> {
        let lens = self.lengths.as_slice()?;
        let d_data = match self.kind {
            PoolingKind::ReduceMean => ops.backprop_reduce_mean(d_y, lens)?,
            PoolingKind::ReduceMax => {
                let which = self.max_which.as_ref().ok_or_else(|| {
                    SpacyError::Internal(String::from("PoolingBackprop missing max_which"))
                })?;
                ops.backprop_reduce_max(d_y, which, lens)?
            }
            PoolingKind::ReduceLast => {
                let se = self.starts_ends.as_ref().ok_or_else(|| {
                    SpacyError::Internal(String::from("PoolingBackprop missing starts_ends"))
                })?;
                ops.backprop_reduce_last(d_y, se.as_slice()?)?
            }
            PoolingKind::ReduceFirst => {
                let se = self.starts_ends.as_ref().ok_or_else(|| {
                    SpacyError::Internal(String::from("PoolingBackprop missing starts_ends"))
                })?;
                ops.backprop_reduce_first(d_y, se.as_slice()?)?
            }
        };
        Ragged::new(d_data, self.lengths.clone())
    }
}

impl PoolingKind {
    /// Pool a ragged subword tensor `[total_subwords, width]` into `[n_tokens, width]`.
    ///
    /// Zero-length token rows produce exact zero vectors on forward and zero gradients on backward.
    /// `ReduceMax` ties deterministically select the first aligned subword index.
    pub fn forward(self, ops: &dyn Ops, x: &Ragged<f32>) -> Result<(Floats2d, PoolingBackprop)> {
        let lens = x.lengths.as_slice()?;
        match self {
            Self::ReduceMean => {
                let y = ops.reduce_mean(&x.data, lens)?;
                Ok((
                    y,
                    PoolingBackprop {
                        kind: self,
                        lengths: x.lengths.clone(),
                        max_which: None,
                        starts_ends: None,
                    },
                ))
            }
            Self::ReduceMax => {
                let (y, which) = ops.reduce_max(&x.data, lens)?;
                Ok((
                    y,
                    PoolingBackprop {
                        kind: self,
                        lengths: x.lengths.clone(),
                        max_which: Some(which),
                        starts_ends: None,
                    },
                ))
            }
            Self::ReduceLast => {
                let (y, se) = ops.reduce_last(&x.data, lens)?;
                Ok((
                    y,
                    PoolingBackprop {
                        kind: self,
                        lengths: x.lengths.clone(),
                        max_which: None,
                        starts_ends: Some(se),
                    },
                ))
            }
            Self::ReduceFirst => {
                let (y, se) = ops.reduce_first(&x.data, lens)?;
                Ok((
                    y,
                    PoolingBackprop {
                        kind: self,
                        lengths: x.lengths.clone(),
                        max_which: None,
                        starts_ends: Some(se),
                    },
                ))
            }
        }
    }

    /// Return the canonical registry factory name for this pooling kind.
    #[must_use]
    pub const fn factory_name(self) -> &'static str {
        match self {
            Self::ReduceMean => "spacy-transformers.reduce_mean.v1",
            Self::ReduceMax => "spacy-transformers.reduce_max.v1",
            Self::ReduceLast => "spacy-transformers.reduce_last.v1",
            Self::ReduceFirst => "spacy-transformers.reduce_first.v1",
        }
    }
}

/// Thinc [`LayerOp`] wrapping [`PoolingKind`] (`ThincValue::RaggedF32 -> ThincValue::Floats2d`).
#[derive(Debug, Clone, Copy)]
pub struct PoolingOp {
    kind: PoolingKind,
}

impl LayerOp for PoolingOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ragged = input.into_ragged_f32()?;
        let (y, bp) = self.kind.forward(ctx.ops, &ragged)?;
        Ok((
            ThincValue::Floats2d(y),
            Backprop::new(move |d_y, _model, ops| {
                let d_y_mat = d_y.into_floats2d()?;
                let d_x = bp.backward(ops, &d_y_mat)?;
                Ok(ThincValue::RaggedF32(d_x))
            }),
        ))
    }
}

/// Construct a Thinc [`Model`] node for [`PoolingKind`] compatible with `gradcheck` and `RegistryHub`.
#[must_use]
pub fn build_pooling_model(kind: PoolingKind) -> Model {
    let mut model = Model::new(kind.factory_name(), Arc::new(PoolingOp { kind }));
    model.attrs.insert(
        String::from("pooling_kind"),
        ExtValue::String(String::from(kind.factory_name())),
    );
    model
}

// ---------------------------------------------------------------------------
// ScalarWeight (curated_transformers v0.1.1)
// ---------------------------------------------------------------------------

/// Learnable softmax-normalized scalar layer weighting with global scale `gamma`
/// (`curated_transformers v0.1.1: scalar_weight.py`, `DQ-292`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarWeight {
    /// Unnormalized per-layer log-weights of length `num_layers` (initialized to zeros).
    pub weights: Floats1d,
    /// Global scalar multiplier `gamma` (initialized to `1.0`).
    pub gamma: f32,
    /// Per-layer dropout probability during training (default `0.1`).
    pub dropout_prob: f32,
}

/// Gradients produced by [`ScalarWeight::backward`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarWeightGrads {
    /// Input gradients matching each input layer `[seq_len, width]`.
    pub d_layers: Vec<Floats2d>,
    /// Gradient w.r.t. unnormalized `weights` (`[num_layers]`).
    pub d_weights: Floats1d,
    /// Gradient w.r.t. global scale `gamma`.
    pub d_gamma: f32,
}

/// Cached forward state for [`ScalarWeight::backward`].
#[derive(Debug, Clone)]
pub struct ScalarWeightCache {
    probs: Vec<f32>,
    layers: Vec<Floats2d>,
    weighted_sum: Floats2d,
    gamma: f32,
}

impl ScalarWeight {
    /// Construct a [`ScalarWeight`] for `num_layers` (`> 0`) initialized with `weights = 0`, `gamma = 1.0`.
    pub fn new(num_layers: usize, dropout_prob: f32) -> Result<Self> {
        if num_layers == 0 {
            return Err(SpacyError::Tensor(String::from(
                "ScalarWeight requires num_layers > 0, got 0",
            )));
        }
        if !dropout_prob.is_finite() || !(0.0..1.0).contains(&dropout_prob) {
            return Err(SpacyError::InvalidInput(format!(
                "ScalarWeight dropout_prob must be finite and in [0.0, 1.0), got {dropout_prob}"
            )));
        }
        Ok(Self {
            weights: Floats1d::from_vec(vec![0.0_f32; num_layers]),
            gamma: 1.0_f32,
            dropout_prob,
        })
    }

    /// Return the configured number of input layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.weights.len()
    }

    /// Combine `layers` (`&[Floats2d]`, each `[seq_len, width]`) into a single `[seq_len, width]` matrix.
    ///
    /// Rejects empty `layers`, layer count mismatch, shape mismatch, or non-finite values with
    /// [`SpacyError::Tensor`].
    pub fn forward(
        &self,
        layers: &[Floats2d],
        is_train: bool,
        mut rng: Option<&mut Rng>,
    ) -> Result<(Floats2d, ScalarWeightCache)> {
        validate_scalar_weight_inputs(layers, self.weights.as_slice()?, self.gamma)?;
        let n_layers = layers.len();
        let rows = layers[0].nrows();
        let cols = layers[0].ncols();

        let w_slice = self.weights.as_slice()?;
        let mut masked_logits = Vec::with_capacity(n_layers);
        for &w in w_slice {
            if is_train && self.dropout_prob > 0.0 {
                let keep = match rng.as_deref_mut() {
                    Some(r) => {
                        let u = ((r.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
                        (u as f32) >= self.dropout_prob
                    }
                    None => true,
                };
                if keep {
                    masked_logits.push(w);
                } else {
                    masked_logits.push(w + SCALAR_WEIGHT_DROP_PENALTY);
                }
            } else {
                masked_logits.push(w);
            }
        }

        let probs = softmax_1d(&masked_logits);
        let mut weighted_sum = vec![0.0_f32; rows * cols];
        for (l_idx, layer) in layers.iter().enumerate() {
            let p = probs[l_idx];
            let src = layer.as_slice()?;
            for i in 0..weighted_sum.len() {
                weighted_sum[i] += p * src[i];
            }
        }
        let scaled: Vec<f32> = weighted_sum.iter().map(|&v| v * self.gamma).collect();
        let weighted_sum_mat = Floats2d::from_vec(rows, cols, weighted_sum)?;
        let out_mat = Floats2d::from_vec(rows, cols, scaled)?;

        Ok((
            out_mat,
            ScalarWeightCache {
                probs,
                layers: layers.to_vec(),
                weighted_sum: weighted_sum_mat,
                gamma: self.gamma,
            },
        ))
    }

    /// Backpropagate `d_out` (`[seq_len, width]`) through [`ScalarWeight::forward`].
    pub fn backward(
        &self,
        d_out: &Floats2d,
        cache: &ScalarWeightCache,
    ) -> Result<ScalarWeightGrads> {
        if d_out.shape() != cache.weighted_sum.shape() {
            return Err(SpacyError::Tensor(format!(
                "ScalarWeight::backward d_out shape {:?} != forward output shape {:?}",
                d_out.shape(),
                cache.weighted_sum.shape()
            )));
        }
        let d_out_slice = d_out.as_slice()?;
        ensure_all_finite_f32("ScalarWeight::backward d_out", d_out_slice)?;

        let ws_slice = cache.weighted_sum.as_slice()?;
        let mut d_gamma_acc = 0.0_f64;
        for (&dy, &ws) in d_out_slice.iter().zip(ws_slice.iter()) {
            d_gamma_acc += f64::from(dy) * f64::from(ws);
        }

        let n_layers = cache.layers.len();
        let rows = d_out.nrows();
        let cols = d_out.ncols();
        let gamma = f64::from(cache.gamma);

        let mut d_probs = Vec::with_capacity(n_layers);
        let mut d_layers = Vec::with_capacity(n_layers);

        for (layer, &prob) in cache.layers.iter().zip(cache.probs.iter()) {
            let layer_slice = layer.as_slice()?;
            let mut dot = 0.0_f64;
            for (&dy, &lv) in d_out_slice.iter().zip(layer_slice.iter()) {
                dot += f64::from(dy) * gamma * f64::from(lv);
            }
            d_probs.push(dot);

            let factor = (f64::from(prob) * gamma) as f32;
            let dl: Vec<f32> = d_out_slice.iter().map(|&dy| dy * factor).collect();
            d_layers.push(Floats2d::from_vec(rows, cols, dl)?);
        }

        // Softmax Jacobian: d_w[i] = p[i] * (d_p[i] - sum_j p[j] * d_p[j])
        let p_dot_dp: f64 = cache
            .probs
            .iter()
            .zip(d_probs.iter())
            .map(|(&p, &dp)| f64::from(p) * dp)
            .sum();
        let d_weights_vec: Vec<f32> = cache
            .probs
            .iter()
            .zip(d_probs.iter())
            .map(|(&p, &dp)| (f64::from(p) * (dp - p_dot_dp)) as f32)
            .collect();

        Ok(ScalarWeightGrads {
            d_layers,
            d_weights: Floats1d::from_vec(d_weights_vec),
            d_gamma: d_gamma_acc as f32,
        })
    }
}

fn validate_scalar_weight_inputs(layers: &[Floats2d], weights: &[f32], gamma: f32) -> Result<()> {
    if layers.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "ScalarWeight requires at least one input layer",
        )));
    }
    if layers.len() != weights.len() {
        return Err(SpacyError::Tensor(format!(
            "ScalarWeight layer count mismatch: expected {}, got {}",
            weights.len(),
            layers.len()
        )));
    }
    ensure_all_finite_f32("ScalarWeight weights", weights)?;
    if !gamma.is_finite() {
        return Err(SpacyError::Tensor(format!(
            "ScalarWeight gamma must be finite, got {gamma}"
        )));
    }
    let ref_shape = layers[0].shape();
    for (idx, layer) in layers.iter().enumerate() {
        if layer.shape() != ref_shape {
            return Err(SpacyError::Tensor(format!(
                "ScalarWeight layer {idx} shape {:?} does not match layer 0 shape {ref_shape:?}",
                layer.shape()
            )));
        }
        ensure_all_finite_f32("ScalarWeight input layer", layer.as_slice()?)?;
    }
    Ok(())
}

fn softmax_1d(logits: &[f32]) -> Vec<f32> {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&x| f64::from(x - max_val).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let uniform = 1.0_f32 / (logits.len().max(1) as f32);
        return vec![uniform; logits.len()];
    }
    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

/// Thinc [`LayerOp`] wrapping [`ScalarWeight`] (`ThincValue::Floats2dList -> ThincValue::Floats2d`),
/// compatible with `spacy_ml::thinc::gradcheck::check_model_grads`.
#[derive(Debug, Clone, Copy)]
pub struct ScalarWeightOp;

impl LayerOp for ScalarWeightOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let layers = input.into_floats2d_list()?;
        let weights = Floats1d::try_from(model.get_param("weights")?.clone())?;
        let gamma_arr = Floats1d::try_from(model.get_param("gamma")?.clone())?;
        let gamma = *gamma_arr.as_slice()?.first().ok_or_else(|| {
            SpacyError::Tensor(String::from("ScalarWeight gamma parameter is empty"))
        })?;
        let dropout_prob = match model.attrs.get("dropout_prob") {
            Some(ExtValue::Float(v)) => *v as f32,
            _ => 0.0,
        };

        let sw = ScalarWeight {
            weights,
            gamma,
            dropout_prob,
        };
        let mut rng = ctx.rng_for(0x5CA1_A877);
        let (out, cache) = sw.forward(&layers, ctx.is_train, Some(&mut rng))?;

        Ok((
            ThincValue::Floats2d(out),
            Backprop::new(move |d_y, model, _ops| {
                let d_out = d_y.into_floats2d()?;
                let grads = sw.backward(&d_out, &cache)?;
                model.inc_grad("weights", NdArray::from(grads.d_weights))?;
                model.inc_grad(
                    "gamma",
                    NdArray::from(Floats1d::from_vec(vec![grads.d_gamma])),
                )?;
                Ok(ThincValue::Floats2dList(grads.d_layers))
            }),
        ))
    }
}

/// Construct a Thinc [`Model`] node for [`ScalarWeight`] (`spacy-curated-transformers.ScalarWeight.v1`).
pub fn build_scalar_weight_model(num_layers: usize, dropout_prob: f32) -> Result<Model> {
    let sw = ScalarWeight::new(num_layers, dropout_prob)?;
    let mut model = Model::new(
        "spacy-curated-transformers.ScalarWeight.v1",
        Arc::new(ScalarWeightOp),
    );
    model.dims.insert(String::from("nL"), Some(num_layers));
    model.set_param("weights", Some(NdArray::from(sw.weights)));
    model.set_param(
        "gamma",
        Some(NdArray::from(Floats1d::from_vec(vec![sw.gamma]))),
    );
    model.attrs.insert(
        String::from("dropout_prob"),
        ExtValue::Float(f64::from(dropout_prob)),
    );
    Ok(model)
}

// ---------------------------------------------------------------------------
// trfs2arrays bridge (spacy_transformers/layers/trfs2arrays.py)
// ---------------------------------------------------------------------------

struct DocTrfs2ArraysState {
    original_shape: Option<[usize; 3]>,
    align_bp: Option<AlignmentBackprop>,
    pool_bp: Option<PoolingBackprop>,
}

/// Backward closure state returned by [`trfs2arrays`].
#[derive(Debug)]
pub struct Trfs2ArraysBackprop {
    grad_factor: f32,
    docs: Vec<DocTrfs2ArraysState>,
    templates: Vec<TransformerData>,
}

impl std::fmt::Debug for DocTrfs2ArraysState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocTrfs2ArraysState")
            .field("original_shape", &self.original_shape)
            .finish()
    }
}

impl Trfs2ArraysBackprop {
    /// Backpropagate per-document token gradients `d_outputs` into per-document
    /// [`TransformerData`] gradient containers scaled by `grad_factor`.
    pub fn backward(&self, ops: &dyn Ops, d_outputs: &[Floats2d]) -> Result<Vec<TransformerData>> {
        if d_outputs.len() != self.docs.len() {
            return Err(SpacyError::Tensor(format!(
                "trfs2arrays backward received {} doc gradients, expected {}",
                d_outputs.len(),
                self.docs.len()
            )));
        }
        let mut out = Vec::with_capacity(self.docs.len());
        for ((state, tmpl), d_doc) in self
            .docs
            .iter()
            .zip(self.templates.iter())
            .zip(d_outputs.iter())
        {
            let Some([d0, d1, d2]) = state.original_shape else {
                out.push(TransformerData::empty());
                continue;
            };
            let pool_bp = state.pool_bp.as_ref().ok_or_else(|| {
                SpacyError::Internal(String::from("trfs2arrays missing pooling backprop"))
            })?;
            let align_bp = state.align_bp.as_ref().ok_or_else(|| {
                SpacyError::Internal(String::from("trfs2arrays missing alignment backprop"))
            })?;

            let d_ragged = pool_bp.backward(ops, d_doc)?;
            let d_flat = align_bp.backward(ops, &d_ragged)?;
            let scaled: Vec<f32> = d_flat
                .as_slice()?
                .iter()
                .map(|&v| v * self.grad_factor)
                .collect();
            let d_lhs = Floats3d::from_vec(d0, d1, d2, scaled)?;
            out.push(TransformerData {
                wordpieces: tmpl.wordpieces.clone(),
                model_output: crate::data_classes::TransformerModelOutput::from_last_hidden_state(
                    d_lhs,
                ),
                align: tmpl.align.clone(),
            });
        }
        Ok(out)
    }
}

/// Bridge per-document [`TransformerData`] into token-aligned `Vec<Floats2d>` matrices
/// (`spacy_transformers/layers/trfs2arrays.py`, `DQ-292`).
pub fn trfs2arrays(
    ops: &dyn Ops,
    trf_datas: &[TransformerData],
    pooling: PoolingKind,
    grad_factor: f32,
) -> Result<(Vec<Floats2d>, Trfs2ArraysBackprop)> {
    if !grad_factor.is_finite() {
        return Err(SpacyError::InvalidInput(format!(
            "trfs2arrays grad_factor must be finite, got {grad_factor}"
        )));
    }
    let mut outputs = Vec::with_capacity(trf_datas.len());
    let mut states = Vec::with_capacity(trf_datas.len());

    for trf_data in trf_datas {
        let Some(lhs) = &trf_data.model_output.last_hidden_state else {
            outputs.push(Floats2d::zeros(0, 0)?);
            states.push(DocTrfs2ArraysState {
                original_shape: None,
                align_bp: None,
                pool_bp: None,
            });
            continue;
        };
        if lhs.size() == 0 {
            outputs.push(Floats2d::zeros(0, 0)?);
            states.push(DocTrfs2ArraysState {
                original_shape: None,
                align_bp: None,
                pool_bp: None,
            });
            continue;
        }
        let shape = lhs.shape();
        let flat_rows = shape[0] * shape[1];
        let width = shape[2];
        let src = Floats2d::from_vec(flat_rows, width, lhs.as_slice()?.to_vec())?;
        let (aligned, align_bp) = apply_alignment(ops, &trf_data.align, &src)?;
        let (pooled, pool_bp) = pooling.forward(ops, &aligned)?;
        outputs.push(pooled);
        states.push(DocTrfs2ArraysState {
            original_shape: Some(shape),
            align_bp: Some(align_bp),
            pool_bp: Some(pool_bp),
        });
    }

    Ok((
        outputs,
        Trfs2ArraysBackprop {
            grad_factor,
            docs: states,
            templates: trf_datas.to_vec(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_ml::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use spacy_tensor::{Array2d, CpuOps};

    #[test]
    fn pooling_four_kinds_handle_empty_rows_ties_and_pass_gradcheck() {
        let ops = CpuOps::new();
        // 3 tokens: len 2 (tie on col 0: 5.0 == 5.0), len 0 (empty -> zeros), len 2
        let data = Floats2d::from_vec(4, 2, vec![5.0, 1.0, 5.0, 4.0, -2.0, 3.0, 6.0, 2.0]).unwrap();
        let rag = Ragged::new(data, Ints1d::from_vec(vec![2, 0, 2])).unwrap();

        // ReduceMax tie breaks deterministically to first index (row 0, not row 1)
        let (y_max, bp_max) = PoolingKind::ReduceMax.forward(&ops, &rag).unwrap();
        assert_eq!(y_max.as_slice().unwrap(), &[5.0, 4.0, 0.0, 0.0, 6.0, 3.0]);
        let d_out = Floats2d::from_vec(3, 2, vec![1.0, 2.0, 9.0, 9.0, 3.0, 4.0]).unwrap();
        let d_in = bp_max.backward(&ops, &d_out).unwrap();
        assert_eq!(
            d_in.data.as_slice().unwrap(),
            &[1.0, 0.0, 0.0, 2.0, 0.0, 4.0, 3.0, 0.0]
        );

        // Gradcheck for ReduceMean, ReduceLast, ReduceFirst (smooth everywhere) and non-tied ReduceMax
        let smooth_data =
            Floats2d::from_vec(4, 2, vec![1.2, -0.4, 3.5, 2.1, -1.7, 0.8, 2.4, -0.9]).unwrap();
        let smooth_rag = Ragged::new(smooth_data, Ints1d::from_vec(vec![2, 0, 2])).unwrap();
        let ctx = ModelContext::new(&ops, &[], true);
        for kind in [
            PoolingKind::ReduceMean,
            PoolingKind::ReduceMax,
            PoolingKind::ReduceLast,
            PoolingKind::ReduceFirst,
        ] {
            let model = build_pooling_model(kind);
            check_model_grads(
                &model,
                &ThincValue::RaggedF32(smooth_rag.clone()),
                &ctx,
                true,
                DEFAULT_GRADCHECK_EPS,
                DEFAULT_GRADCHECK_TOL,
            )
            .unwrap();
        }
    }

    #[test]
    fn scalar_weight_matches_upstream_formula_and_passes_gradcheck() {
        let ops = CpuOps::new();
        let mut model = build_scalar_weight_model(3, 0.0).unwrap();
        // Set non-zero weights to test non-trivial softmax Jacobian
        model.set_param(
            "weights",
            Some(NdArray::from(Floats1d::from_vec(vec![0.3, -0.5, 0.7]))),
        );
        model.set_param("gamma", Some(NdArray::from(Floats1d::from_vec(vec![1.25]))));

        let l0 = Floats2d::from_vec(2, 3, vec![0.4, -0.2, 0.9, 0.1, 0.5, -0.3]).unwrap();
        let l1 = Floats2d::from_vec(2, 3, vec![-0.6, 0.7, 0.2, 0.8, -0.1, 0.4]).unwrap();
        let l2 = Floats2d::from_vec(2, 3, vec![0.2, 0.3, -0.5, -0.4, 0.6, 0.1]).unwrap();
        let ctx = ModelContext::new(&ops, &[], true);
        check_model_grads(
            &model,
            &ThincValue::Floats2dList(vec![l0.clone(), l1.clone(), l2]),
            &ctx,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();

        // Reject invalid inputs
        let sw = ScalarWeight::new(3, 0.1).unwrap();
        assert!(sw.forward(&[], false, None).is_err());
        assert!(sw.forward(&[l0.clone(), l1], false, None).is_err());
        let nan_layer = Floats2d::from_vec(2, 3, vec![f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(
            sw.forward(&[nan_layer, l0.clone(), l0], false, None)
                .is_err()
        );
    }

    #[test]
    fn trfs2arrays_forward_and_scaled_backward_work() {
        let ops = CpuOps::new();
        let lhs = Floats3d::from_vec(1, 3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let align = Ragged::new(
            Array2d::from_vec(3, 1, vec![0, 1, 2]).unwrap(),
            Ints1d::from_vec(vec![2, 1]),
        )
        .unwrap();
        let td = TransformerData {
            wordpieces: crate::tokenization::WordpieceBatch::zeros(&[3]).unwrap(),
            model_output: crate::data_classes::TransformerModelOutput::from_last_hidden_state(lhs),
            align,
        };
        let (ys, bp) = trfs2arrays(
            &ops,
            &[td, TransformerData::empty()],
            PoolingKind::ReduceMean,
            0.5,
        )
        .unwrap();
        assert_eq!(ys.len(), 2);
        assert_eq!(ys[0].as_slice().unwrap(), &[2.0, 3.0, 5.0, 6.0]);
        assert_eq!(ys[1].nrows(), 0);

        let d_ys = vec![
            Floats2d::from_vec(2, 2, vec![4.0, 2.0, 6.0, 8.0]).unwrap(),
            Floats2d::zeros(0, 0).unwrap(),
        ];
        let d_trf = bp.backward(&ops, &d_ys).unwrap();
        assert_eq!(
            d_trf[0]
                .model_output
                .last_hidden_state
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap(),
            // mean(2) -> [2.0, 1.0] each * grad_factor 0.5 => [1.0, 0.5]; mean(1) -> [6.0, 8.0] * 0.5 => [3.0, 4.0]
            &[1.0, 0.5, 1.0, 0.5, 3.0, 4.0]
        );
    }
}
