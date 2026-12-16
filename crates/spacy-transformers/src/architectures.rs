//! Thinc [`Model`] and [`LayerOp`] architectures for both `spacy-transformers` and
//! `spacy-curated-transformers` lines (`DQ-300`, `DQ-301`, `DQ-302`, STOP-0 decisions 2-B, 3-A, 5-A).
//!
//! Downstream `spacy-ml` components (`Tagger`, `EntityRecognizer`, `DependencyParser`,
//! `TextCategorizer`, `SpanCategorizer`, `Morphologizer`, `Senter`, `EditTreeLemmatizer`)
//! consume these listener and standalone architectures directly in place of `tok2vec`.

use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::ConfigSection;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats1d, Floats2d, Floats3d, NdArray, Ops};

use crate::align::{AlignmentBackprop, apply_alignment, get_alignment};
use crate::data_classes::TransformerData;
use crate::encoders::{EncoderArchitecture, EncoderBackbone, EncoderConfig};
use crate::extensions::{DEFAULT_TRF_DATA_ATTR, TrfDocExt};
use crate::pipeline::curated::{
    DEFAULT_CURATED_BATCH_SIZE, DEFAULT_CURATED_STRIDE, DEFAULT_CURATED_WINDOW,
    validate_curated_strided_params,
};
use crate::pipeline::listener_channel::{TrfListenerChannel, compute_trf_batch_id};
use crate::pooling::{DEFAULT_SCALAR_WEIGHT_DROPOUT, PoolingKind, ScalarWeight, trfs2arrays};
use crate::span_getters::{SpanGetter, SpanRecord};
use crate::tokenization::{SubwordTokenizer, TruncationPolicy, truncate_oversize_splits};

// DD:DQ-300 — Implement spacy-transformers (TransformerListener.v1, TransformerModel.v1~v3, Tok2VecTransformer.v1~v3) and spacy-curated-transformers (5 encoders, WithStridedSpans, ScalarWeight, 3 canonical listeners + 2 aliases, 6 piece encoders) architectures.
// DD:DQ-302 — Route training listener gradients through TrfListenerChannel while keeping inference lock-free and recording ScalarWeight grads in Model::grads.

// ---------------------------------------------------------------------------
// Configuration descriptors resolved by RegistryHub
// ---------------------------------------------------------------------------

/// Configuration descriptor for `spacy-transformers.TransformerModel.v1~v3` (`DQ-300`).
#[derive(Debug, Clone)]
pub struct TransformerModelSpec {
    /// Pretrained model name or local directory path.
    pub name: String,
    /// Span extraction strategy (`get_spans`).
    pub get_spans: SpanGetter,
    /// Raw tokenizer configuration map (`tokenizer_config`).
    pub tokenizer_config: ConfigSection,
    /// Raw transformer configuration map (`transformer_config`).
    pub transformer_config: ConfigSection,
    /// Mixed-precision flag (`v3`, stored for config compatibility).
    pub mixed_precision: bool,
    /// Gradient scaler config (`v3`, stored for config compatibility).
    pub grad_scaler_config: ConfigSection,
    /// Optional explicit offline [`EncoderConfig`] override for synthetic initialization.
    pub encoder_config: Option<EncoderConfig>,
    /// Deterministic seed when constructing an offline synthetic encoder.
    pub seed: u64,
}

/// Configuration descriptor for `spacy-curated-transformers.WithStridedSpans.v1` (`DQ-300`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WithStridedSpansSpec {
    /// Window size in tokens/pieces (default `128`).
    pub window: usize,
    /// Stride size in `[window/2, window]` (default `96`).
    pub stride: usize,
    /// Maximum spans processed per forward batch (default `384`).
    pub batch_size: usize,
}

impl Default for WithStridedSpansSpec {
    fn default() -> Self {
        Self {
            window: DEFAULT_CURATED_WINDOW,
            stride: DEFAULT_CURATED_STRIDE,
            batch_size: DEFAULT_CURATED_BATCH_SIZE,
        }
    }
}

impl WithStridedSpansSpec {
    /// Construct and validate a [`WithStridedSpansSpec`].
    pub fn new(window: usize, stride: usize, batch_size: usize) -> Result<Self> {
        validate_curated_strided_params(window, stride, batch_size)?;
        Ok(Self {
            window,
            stride,
            batch_size,
        })
    }
}

/// Piece encoder variant resolved from `spacy-curated-transformers.*Encoder.v1` (`DQ-300`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PieceEncoderKind {
    /// `spacy-curated-transformers.BertWordpieceEncoder.v1`
    BertWordpiece {
        /// Whether to lowercase input tokens.
        lowercase: bool,
    },
    /// `spacy-curated-transformers.WordpieceEncoder.v1`
    Wordpiece,
    /// `spacy-curated-transformers.ByteBpeEncoder.v1`
    ByteBpe,
    /// `spacy-curated-transformers.SentencepieceEncoder.v1`
    Sentencepiece,
    /// `spacy-curated-transformers.XlmrSentencepieceEncoder.v1`
    XlmrSentencepiece,
    /// `spacy-curated-transformers.CamembertSentencepieceEncoder.v1`
    CamembertSentencepiece,
}

/// Descriptor for `spacy-curated-transformers.*Encoder.v1` (`DQ-300`, STOP-0 decision 3-A).
#[derive(Debug, Clone)]
pub struct PieceEncoderSpec {
    /// Piece encoder family.
    pub kind: PieceEncoderKind,
    /// Optional local vocabulary or `tokenizer.json` path.
    pub vocab_path: Option<PathBuf>,
    /// Optional merges file path (for `ByteBpe`).
    pub merges_path: Option<PathBuf>,
}

/// Descriptor for `spacy-curated-transformers.{Albert,Bert,Camembert,Roberta,Xlmr}Transformer.v1` (`DQ-300`).
#[derive(Debug, Clone)]
pub struct CuratedEncoderSpec {
    /// Encoder architecture family.
    pub architecture: EncoderArchitecture,
    /// Validated encoder hyperparameters.
    pub config: EncoderConfig,
    /// Strided span configuration.
    pub with_spans: WithStridedSpansSpec,
    /// Piece encoder specification.
    pub piece_encoder: PieceEncoderSpec,
    /// Optional local Hugging Face model directory path (`config.json` + `model.safetensors`).
    pub model_dir: Option<PathBuf>,
    /// Deterministic seed when constructing a synthetic offline encoder.
    pub seed: u64,
}

// ---------------------------------------------------------------------------
// Internal listener helpers
// ---------------------------------------------------------------------------

fn read_doc_trf_datas(
    docs: &[Doc],
    attr_name: &str,
    expected_width: Option<usize>,
) -> Result<(Vec<Option<TransformerData>>, usize)> {
    let mut out = Vec::with_capacity(docs.len());
    let mut inferred_width = expected_width;

    for doc in docs {
        if doc.is_empty() {
            out.push(None);
            continue;
        }
        // STOP-0 decision 5-A: strictly reject missing doc._.trf_data with E203 on both inference and training.
        let maybe_trf = doc.trf_data_named(attr_name).map_err(|err| {
            if err.code() == Some("E046") {
                SpacyError::domain(
                    "E203",
                    format!(
                        "TransformerListener could not find extension 'doc._.{attr_name}': ensure an upstream Transformer or CuratedTransformer ran first."
                    ),
                )
            } else {
                err
            }
        })?;
        let trf = maybe_trf.ok_or_else(|| {
            SpacyError::domain(
                "E203",
                format!(
                    "TransformerListener found empty 'doc._.{attr_name}' on a non-empty Doc: ensure an upstream Transformer or CuratedTransformer ran first."
                ),
            )
        })?;
        if trf.model_output.is_empty() {
            return Err(SpacyError::domain(
                "E203",
                format!(
                    "TransformerListener found empty model_output in 'doc._.{attr_name}' on a non-empty Doc."
                ),
            ));
        }
        let w = trf.width()?;
        if let Some(exp) = inferred_width
            && exp != w
        {
            return Err(SpacyError::Tensor(format!(
                "TransformerListener width mismatch: expected nO={exp}, got transformer width {w}"
            )));
        }
        inferred_width = Some(w);
        out.push(Some(trf));
    }

    let width = inferred_width.unwrap_or(0);
    Ok((out, width))
}

fn validate_trf_datas_width(
    trf_datas: &[TransformerData],
    docs: &[Doc],
    expected_width: Option<usize>,
) -> Result<usize> {
    if trf_datas.len() != docs.len() {
        return Err(SpacyError::Tensor(format!(
            "TransformerListener batch length mismatch: {} docs vs {} TransformerData items",
            docs.len(),
            trf_datas.len()
        )));
    }
    let mut width = expected_width;
    for (doc, td) in docs.iter().zip(trf_datas.iter()) {
        if doc.is_empty() || td.model_output.is_empty() {
            continue;
        }
        let w = td.width()?;
        if let Some(exp) = width
            && exp != w
        {
            return Err(SpacyError::Tensor(format!(
                "TransformerListener width mismatch: expected nO={exp}, got {w}"
            )));
        }
        width = Some(w);
    }
    Ok(width.unwrap_or(0))
}

// ---------------------------------------------------------------------------
// 1. TransformerListener.v1 & LastTransformerLayerListener.v1 / LastHiddenListener.v1
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TrfLastLayerListenerOp {
    pooling: PoolingKind,
    grad_factor: f32,
    attr_name: String,
    channel: TrfListenerChannel,
}

impl TrfLastLayerListenerOp {
    fn predict_from_docs(&self, model: &Model, ctx: &ModelContext<'_>) -> Result<Vec<Floats2d>> {
        let expected_w = model.maybe_get_dim("nO");
        let (maybe_datas, width) = read_doc_trf_datas(ctx.docs, &self.attr_name, expected_w)?;
        let mut results = Vec::with_capacity(ctx.docs.len());
        for (doc, maybe_td) in ctx.docs.iter().zip(maybe_datas) {
            if doc.is_empty() {
                results.push(Floats2d::zeros(0, width)?);
            } else if let Some(td) = maybe_td {
                let (mut vecs, _) = trfs2arrays(ctx.ops, &[td], self.pooling, self.grad_factor)?;
                let mat = vecs.pop().ok_or_else(|| {
                    SpacyError::Internal(String::from("trfs2arrays returned empty vector"))
                })?;
                results.push(mat);
            } else {
                return Err(SpacyError::domain(
                    "E203",
                    "TransformerListener missing doc._.trf_data on non-empty Doc.",
                ));
            }
        }
        Ok(results)
    }
}

impl LayerOp for TrfLastLayerListenerOp {
    fn forward(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        // Lock-free inference path: reads doc._.trf_data directly without touching TrfListenerChannel.
        let out = self.predict_from_docs(model, ctx)?;
        Ok(ThincValue::Floats2dList(out))
    }

    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if !ctx.is_train {
            let out = self.predict_from_docs(model, ctx)?;
            return Ok((ThincValue::Floats2dList(out), Backprop::empty_docs()));
        }

        let batch_id = compute_trf_batch_id(ctx.docs);
        if self.channel.has_batch()? {
            let trf_datas = self.channel.read_outputs(batch_id)?;
            let _width = validate_trf_datas_width(&trf_datas, ctx.docs, model.maybe_get_dim("nO"))?;
            let (tokvecs, trf_bp) =
                trfs2arrays(ctx.ops, &trf_datas, self.pooling, self.grad_factor)?;
            let channel = self.channel.clone();
            let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, ops: &dyn Ops| {
                let d_list = d_y.into_floats2d_list()?;
                let d_trf_datas = trf_bp.backward(ops, &d_list)?;
                let mut d_last = Vec::with_capacity(d_trf_datas.len());
                for td in d_trf_datas {
                    let g = match td.model_output.last_hidden_state {
                        Some(g) => g,
                        None => Floats3d::zeros(0, 0, 0)?,
                    };
                    d_last.push(g);
                }
                channel.accumulate_last_hidden_grad(d_last)?;
                Ok(ThincValue::DocsInput)
            });
            return Ok((ThincValue::Floats2dList(tokvecs), bp));
        }

        // Frozen / pre-annotated training fallback: require doc._.trf_data strictly (E203 if missing).
        let out = self.predict_from_docs(model, ctx)?;
        Ok((ThincValue::Floats2dList(out), Backprop::empty_docs()))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if model.maybe_get_dim("nO").is_none() && !ctx.docs.is_empty() {
            let (_, width) = read_doc_trf_datas(ctx.docs, &self.attr_name, None)?;
            if width > 0 {
                model.set_dim("nO", width, true)?;
            }
        }
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Construct a `spacy-transformers.TransformerListener.v1` [`Model`] (`DQ-300`, STOP-0 decision 5-A).
#[must_use]
pub fn build_transformer_listener_v1(
    pooling: PoolingKind,
    grad_factor: f32,
    upstream: impl Into<String>,
    width: Option<usize>,
) -> Model {
    build_last_layer_listener_named(
        "transformer-listener",
        pooling,
        grad_factor,
        upstream,
        width,
        DEFAULT_TRF_DATA_ATTR,
    )
}

/// Construct a `spacy-curated-transformers.LastTransformerLayerListener.v1` (also aliased as
/// `LastHiddenListener.v1`) [`Model`] (`DQ-300`, STOP-0 decisions 2-B, 5-A).
#[must_use]
pub fn build_last_transformer_layer_listener_v1(
    width: Option<usize>,
    pooling: PoolingKind,
    upstream: impl Into<String>,
    grad_factor: f32,
) -> Model {
    build_last_layer_listener_named(
        "last_transformer_layer_listener",
        pooling,
        grad_factor,
        upstream,
        width,
        DEFAULT_TRF_DATA_ATTR,
    )
}

fn build_last_layer_listener_named(
    node_name: &str,
    pooling: PoolingKind,
    grad_factor: f32,
    upstream: impl Into<String>,
    width: Option<usize>,
    attr_name: &str,
) -> Model {
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nO"), width);
    let mut attrs = BTreeMap::new();
    attrs.insert(
        String::from("upstream_name"),
        ExtValue::String(upstream.into()),
    );
    attrs.insert(
        String::from("grad_factor"),
        ExtValue::Float(f64::from(grad_factor)),
    );
    attrs.insert(
        String::from("pooling_kind"),
        ExtValue::String(String::from(pooling.factory_name())),
    );
    Model {
        name: String::from(node_name),
        dims,
        attrs,
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(TrfLastLayerListenerOp {
            pooling,
            grad_factor,
            attr_name: String::from(attr_name),
            channel: TrfListenerChannel::new(false),
        }),
    }
}

// ---------------------------------------------------------------------------
// 2. ScalarWeightingListener.v1 / ScalarWeightListener.v1
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ScalarWeightingListenerOp {
    num_layers: usize,
    dropout_prob: f32,
    pooling: PoolingKind,
    grad_factor: f32,
    attr_name: String,
    channel: TrfListenerChannel,
}

struct ScalarDocBackprop {
    orig_shape: [usize; 3],
    n_layers: usize,
    sw: ScalarWeight,
    align_bps: Vec<AlignmentBackprop>,
    sw_cache: crate::pooling::ScalarWeightCache,
    pool_bp: crate::pooling::PoolingBackprop,
    is_empty: bool,
}

impl ScalarWeightingListenerOp {
    fn extract_scalar_weight(&self, model: &Model) -> Result<ScalarWeight> {
        let w_arr = model.get_param("weights")?;
        let g_arr = model.get_param("gamma")?;
        let w_slice = w_arr.as_f32_slice().ok_or_else(|| {
            SpacyError::Tensor(String::from(
                "ScalarWeightingListener 'weights' must be f32",
            ))
        })?;
        let g_slice = g_arr.as_f32_slice().ok_or_else(|| {
            SpacyError::Tensor(String::from("ScalarWeightingListener 'gamma' must be f32"))
        })?;
        if w_slice.len() != self.num_layers {
            return Err(SpacyError::Tensor(format!(
                "ScalarWeightingListener weights length {} != expected num_layers {}",
                w_slice.len(),
                self.num_layers
            )));
        }
        if g_slice.len() != 1 {
            return Err(SpacyError::Tensor(format!(
                "ScalarWeightingListener gamma length {} != 1",
                g_slice.len()
            )));
        }
        Ok(ScalarWeight {
            weights: Floats1d::from_vec(w_slice.to_vec()),
            gamma: g_slice[0],
            dropout_prob: self.dropout_prob,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_docs(
        &self,
        model: &Model,
        trf_datas: &[Option<TransformerData>],
        docs: &[Doc],
        width: usize,
        ops: &dyn Ops,
        is_train: bool,
        seed: u64,
    ) -> Result<(Vec<Floats2d>, Vec<ScalarDocBackprop>)> {
        let sw = self.extract_scalar_weight(model)?;
        let mut rng = Rng::seed_from_u64(seed);
        let mut outputs = Vec::with_capacity(docs.len());
        let mut bps = Vec::with_capacity(docs.len());

        for (doc, maybe_td) in docs.iter().zip(trf_datas.iter()) {
            if doc.is_empty() {
                outputs.push(Floats2d::zeros(0, width)?);
                let dummy_sw = ScalarWeight::new(1, 0.0)?;
                let z = Floats2d::zeros(0, width)?;
                let (_, dummy_cache) = dummy_sw.forward(std::slice::from_ref(&z), false, None)?;
                let dummy_ragged = spacy_tensor::Ragged::new(
                    Floats2d::zeros(0, width)?,
                    spacy_tensor::Ints1d::from_vec(Vec::new()),
                )?;
                let (_, dummy_pool_bp) = self.pooling.forward(ops, &dummy_ragged)?;
                bps.push(ScalarDocBackprop {
                    orig_shape: [0, 0, width],
                    n_layers: self.num_layers,
                    sw: dummy_sw,
                    align_bps: Vec::new(),
                    sw_cache: dummy_cache,
                    pool_bp: dummy_pool_bp,
                    is_empty: true,
                });
                continue;
            }
            let td = maybe_td.as_ref().ok_or_else(|| {
                SpacyError::domain(
                    "E203",
                    "ScalarWeightingListener missing doc._.trf_data on non-empty Doc.",
                )
            })?;
            if td.model_output.hidden_states.is_empty() {
                return Err(SpacyError::Tensor(String::from(
                    "ScalarWeightingListener requires all_layer_outputs = true on upstream CuratedTransformer, but received single-layer output",
                )));
            }
            if td.model_output.hidden_states.len() != self.num_layers {
                return Err(SpacyError::Tensor(format!(
                    "ScalarWeightingListener expected {} layers, but upstream provided {}",
                    self.num_layers,
                    td.model_output.hidden_states.len()
                )));
            }
            let orig_shape = td.model_output.hidden_states[0].shape();
            let [d0, d1, d2] = orig_shape;
            if let Some(exp_w) = model.maybe_get_dim("nO")
                && exp_w != d2
            {
                return Err(SpacyError::Tensor(format!(
                    "ScalarWeightingListener width mismatch: expected nO={exp_w}, got {d2}"
                )));
            }

            let mut aligned_layers = Vec::with_capacity(self.num_layers);
            let mut align_bps = Vec::with_capacity(self.num_layers);
            let mut ragged_lengths = td.align.lengths.clone();

            for layer_3d in &td.model_output.hidden_states {
                let flat = Floats2d::from_vec(d0 * d1, d2, layer_3d.as_slice()?.to_vec())?;
                let (ragged, abp) = apply_alignment(ops, &td.align, &flat)?;
                ragged_lengths = ragged.lengths;
                aligned_layers.push(ragged.data);
                align_bps.push(abp);
            }

            let (weighted_flat, sw_cache) = sw.forward(
                &aligned_layers,
                is_train,
                if is_train { Some(&mut rng) } else { None },
            )?;
            let weighted_ragged = spacy_tensor::Ragged::new(weighted_flat, ragged_lengths)?;
            let (pooled, pool_bp) = self.pooling.forward(ops, &weighted_ragged)?;
            outputs.push(pooled);
            bps.push(ScalarDocBackprop {
                orig_shape,
                n_layers: self.num_layers,
                sw: sw.clone(),
                align_bps,
                sw_cache,
                pool_bp,
                is_empty: false,
            });
        }
        Ok((outputs, bps))
    }
}

impl LayerOp for ScalarWeightingListenerOp {
    fn forward(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let (maybe_datas, width) =
            read_doc_trf_datas(ctx.docs, &self.attr_name, model.maybe_get_dim("nO"))?;
        let (out, _) =
            self.forward_docs(model, &maybe_datas, ctx.docs, width, ctx.ops, false, 0)?;
        Ok(ThincValue::Floats2dList(out))
    }

    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if !ctx.is_train {
            return Ok((
                self.forward(model, ThincValue::DocsInput, ctx)?,
                Backprop::empty_docs(),
            ));
        }

        let batch_id = compute_trf_batch_id(ctx.docs);
        let has_active_channel = self.channel.has_batch()?;
        let (trf_opts, width) = if has_active_channel {
            let datas = self.channel.read_outputs(batch_id)?;
            let w = validate_trf_datas_width(&datas, ctx.docs, model.maybe_get_dim("nO"))?;
            let opts: Vec<Option<TransformerData>> = datas.into_iter().map(Some).collect();
            (opts, w)
        } else {
            read_doc_trf_datas(ctx.docs, &self.attr_name, model.maybe_get_dim("nO"))?
        };

        let (outputs, doc_bps) =
            self.forward_docs(model, &trf_opts, ctx.docs, width, ctx.ops, true, ctx.seed)?;
        let channel = self.channel.clone();
        let grad_factor = self.grad_factor;
        let num_layers = self.num_layers;

        let bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
            let d_list = d_y.into_floats2d_list()?;
            if d_list.len() != doc_bps.len() {
                return Err(SpacyError::Tensor(format!(
                    "ScalarWeightingListener backprop batch length mismatch: {} vs {}",
                    d_list.len(),
                    doc_bps.len()
                )));
            }

            let mut total_dw = vec![0.0_f32; num_layers];
            let mut total_dg = 0.0_f32;
            let mut d_docs_layers: Vec<Vec<Floats3d>> = Vec::with_capacity(doc_bps.len());

            for (d_doc, dbp) in d_list.iter().zip(doc_bps.iter()) {
                if dbp.is_empty {
                    let mut empty_layers = Vec::with_capacity(dbp.n_layers);
                    for _ in 0..dbp.n_layers {
                        empty_layers.push(Floats3d::zeros(0, 0, dbp.orig_shape[2])?);
                    }
                    d_docs_layers.push(empty_layers);
                    continue;
                }
                let d_ragged = dbp.pool_bp.backward(ops, d_doc)?;
                let sw_grads = dbp.sw.backward(&d_ragged.data, &dbp.sw_cache)?;

                for (dst, &src) in total_dw
                    .iter_mut()
                    .zip(sw_grads.d_weights.as_slice()?.iter())
                {
                    *dst += src;
                }
                total_dg += sw_grads.d_gamma;

                let [d0, d1, d2] = dbp.orig_shape;
                let mut doc_layer_3ds = Vec::with_capacity(dbp.n_layers);
                for (d_layer_flat, abp) in sw_grads.d_layers.iter().zip(dbp.align_bps.iter()) {
                    let layer_ragged =
                        spacy_tensor::Ragged::new(d_layer_flat.clone(), d_ragged.lengths.clone())?;
                    let mut unaligned = abp.backward(ops, &layer_ragged)?;
                    if (grad_factor - 1.0).abs() > f32::EPSILON {
                        for v in unaligned.as_mut_slice()? {
                            *v *= grad_factor;
                        }
                    }
                    doc_layer_3ds.push(Floats3d::from_vec(
                        d0,
                        d1,
                        d2,
                        unaligned.as_slice()?.to_vec(),
                    )?);
                }
                d_docs_layers.push(doc_layer_3ds);
            }

            m.inc_grad("weights", NdArray::from(Floats1d::from_vec(total_dw)))?;
            m.inc_grad("gamma", NdArray::from(Floats1d::from_vec(vec![total_dg])))?;

            if has_active_channel {
                channel.accumulate_all_hidden_grad(d_docs_layers)?;
            }
            Ok(ThincValue::DocsInput)
        });

        Ok((ThincValue::Floats2dList(outputs), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if !model.has_param("weights") {
            model.set_param(
                "weights",
                Some(NdArray::from(Floats1d::from_vec(vec![
                    0.0_f32;
                    self.num_layers
                ]))),
            );
        }
        if !model.has_param("gamma") {
            model.set_param(
                "gamma",
                Some(NdArray::from(Floats1d::from_vec(vec![1.0_f32]))),
            );
        }
        if model.maybe_get_dim("nO").is_none() && !ctx.docs.is_empty() {
            let (_, width) = read_doc_trf_datas(ctx.docs, &self.attr_name, None)?;
            if width > 0 {
                model.set_dim("nO", width, true)?;
            }
        }
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Construct a `spacy-curated-transformers.ScalarWeightingListener.v1` (also aliased as
/// `ScalarWeightListener.v1`) [`Model`] (`DQ-300`, `DQ-302`, STOP-0 decisions 2-B, 5-A).
///
/// `num_layers` is the total number of transformer output layers (embedding + encoder hidden layers).
pub fn build_scalar_weighting_listener_v1(
    width: Option<usize>,
    num_layers: usize,
    dropout_prob: f32,
    pooling: PoolingKind,
    upstream: impl Into<String>,
    grad_factor: f32,
) -> Result<Model> {
    // DD:DQ-347 — Bind validated ScalarWeight explicitly instead of `let _ =`.
    let _validated_weight = ScalarWeight::new(num_layers, dropout_prob)?;
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nO"), width);
    dims.insert(String::from("nL"), Some(num_layers));
    let mut attrs = BTreeMap::new();
    attrs.insert(
        String::from("upstream_name"),
        ExtValue::String(upstream.into()),
    );
    attrs.insert(
        String::from("grad_factor"),
        ExtValue::Float(f64::from(grad_factor)),
    );
    attrs.insert(
        String::from("dropout_prob"),
        ExtValue::Float(f64::from(dropout_prob)),
    );
    attrs.insert(
        String::from("pooling_kind"),
        ExtValue::String(String::from(pooling.factory_name())),
    );
    let mut params = BTreeMap::new();
    params.insert(
        String::from("weights"),
        Some(NdArray::from(Floats1d::from_vec(vec![0.0_f32; num_layers]))),
    );
    params.insert(
        String::from("gamma"),
        Some(NdArray::from(Floats1d::from_vec(vec![1.0_f32]))),
    );

    Ok(Model {
        name: String::from("scalar_weighting_listener"),
        dims,
        attrs,
        params,
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(ScalarWeightingListenerOp {
            num_layers,
            dropout_prob,
            pooling,
            grad_factor,
            attr_name: String::from(DEFAULT_TRF_DATA_ATTR),
            channel: TrfListenerChannel::new(true),
        }),
    })
}

// ---------------------------------------------------------------------------
// 3. TransformerLayersListener.v1
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TransformerLayersListenerOp {
    total_layers: usize,
    pooling: PoolingKind,
    grad_factor: f32,
    attr_name: String,
    channel: TrfListenerChannel,
}

struct MultiLayerDocBp {
    orig_shape: [usize; 3],
    align_bps: Vec<AlignmentBackprop>,
    pool_bps: Vec<crate::pooling::PoolingBackprop>,
    is_empty: bool,
}

impl TransformerLayersListenerOp {
    #[allow(clippy::too_many_arguments)]
    fn forward_docs(
        &self,
        model: &Model,
        trf_datas: &[Option<TransformerData>],
        docs: &[Doc],
        width: usize,
        ops: &dyn Ops,
    ) -> Result<(Vec<Floats2d>, Vec<MultiLayerDocBp>)> {
        let mut outputs = Vec::with_capacity(docs.len());
        let mut bps = Vec::with_capacity(docs.len());
        let inv_l = 1.0_f32 / (self.total_layers as f32);

        for (doc, maybe_td) in docs.iter().zip(trf_datas.iter()) {
            if doc.is_empty() {
                outputs.push(Floats2d::zeros(0, width)?);
                bps.push(MultiLayerDocBp {
                    orig_shape: [0, 0, width],
                    align_bps: Vec::new(),
                    pool_bps: Vec::new(),
                    is_empty: true,
                });
                continue;
            }
            let td = maybe_td.as_ref().ok_or_else(|| {
                SpacyError::domain(
                    "E203",
                    "TransformerLayersListener missing doc._.trf_data on non-empty Doc.",
                )
            })?;
            if td.model_output.hidden_states.is_empty() {
                return Err(SpacyError::Tensor(String::from(
                    "TransformerLayersListener requires all_layer_outputs = true on upstream CuratedTransformer",
                )));
            }
            if td.model_output.hidden_states.len() != self.total_layers {
                return Err(SpacyError::Tensor(format!(
                    "TransformerLayersListener expected {} layers (including embedding layer), got {}",
                    self.total_layers,
                    td.model_output.hidden_states.len()
                )));
            }
            let orig_shape = td.model_output.hidden_states[0].shape();
            let [d0, d1, d2] = orig_shape;
            if let Some(exp_w) = model.maybe_get_dim("nO")
                && exp_w != d2
            {
                return Err(SpacyError::Tensor(format!(
                    "TransformerLayersListener width mismatch: expected nO={exp_w}, got {d2}"
                )));
            }

            let mut mean_tokvecs = Floats2d::zeros(doc.len(), d2)?;
            let mut align_bps = Vec::with_capacity(self.total_layers);
            let mut pool_bps = Vec::with_capacity(self.total_layers);

            for layer_3d in &td.model_output.hidden_states {
                let flat = Floats2d::from_vec(d0 * d1, d2, layer_3d.as_slice()?.to_vec())?;
                let (ragged, abp) = apply_alignment(ops, &td.align, &flat)?;
                let (pooled, pbp) = self.pooling.forward(ops, &ragged)?;
                for (dst, &src) in mean_tokvecs
                    .as_mut_slice()?
                    .iter_mut()
                    .zip(pooled.as_slice()?.iter())
                {
                    *dst += src * inv_l;
                }
                align_bps.push(abp);
                pool_bps.push(pbp);
            }

            outputs.push(mean_tokvecs);
            bps.push(MultiLayerDocBp {
                orig_shape,
                align_bps,
                pool_bps,
                is_empty: false,
            });
        }
        Ok((outputs, bps))
    }
}

impl LayerOp for TransformerLayersListenerOp {
    fn forward(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let (maybe_datas, width) =
            read_doc_trf_datas(ctx.docs, &self.attr_name, model.maybe_get_dim("nO"))?;
        let (out, _) = self.forward_docs(model, &maybe_datas, ctx.docs, width, ctx.ops)?;
        Ok(ThincValue::Floats2dList(out))
    }

    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if !ctx.is_train {
            return Ok((
                self.forward(model, ThincValue::DocsInput, ctx)?,
                Backprop::empty_docs(),
            ));
        }

        let batch_id = compute_trf_batch_id(ctx.docs);
        let has_active_channel = self.channel.has_batch()?;
        let (trf_opts, width) = if has_active_channel {
            let datas = self.channel.read_outputs(batch_id)?;
            let w = validate_trf_datas_width(&datas, ctx.docs, model.maybe_get_dim("nO"))?;
            let opts: Vec<Option<TransformerData>> = datas.into_iter().map(Some).collect();
            (opts, w)
        } else {
            read_doc_trf_datas(ctx.docs, &self.attr_name, model.maybe_get_dim("nO"))?
        };

        let (outputs, doc_bps) = self.forward_docs(model, &trf_opts, ctx.docs, width, ctx.ops)?;
        let channel = self.channel.clone();
        let total_layers = self.total_layers;
        let grad_factor = self.grad_factor;

        let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, ops: &dyn Ops| {
            let d_list = d_y.into_floats2d_list()?;
            if d_list.len() != doc_bps.len() {
                return Err(SpacyError::Tensor(format!(
                    "TransformerLayersListener backprop batch length mismatch: {} vs {}",
                    d_list.len(),
                    doc_bps.len()
                )));
            }
            let scale = grad_factor / (total_layers as f32);
            let mut d_docs_layers = Vec::with_capacity(doc_bps.len());
            for (d_doc, dbp) in d_list.iter().zip(doc_bps.iter()) {
                if dbp.is_empty {
                    let mut empty_layers = Vec::with_capacity(total_layers);
                    for _ in 0..total_layers {
                        empty_layers.push(Floats3d::zeros(0, 0, dbp.orig_shape[2])?);
                    }
                    d_docs_layers.push(empty_layers);
                    continue;
                }
                let mut scaled_d = d_doc.clone();
                for v in scaled_d.as_mut_slice()? {
                    *v *= scale;
                }
                let [d0, d1, d2] = dbp.orig_shape;
                let mut layers_3d = Vec::with_capacity(total_layers);
                for (pbp, abp) in dbp.pool_bps.iter().zip(dbp.align_bps.iter()) {
                    let d_rag = pbp.backward(ops, &scaled_d)?;
                    let unaligned = abp.backward(ops, &d_rag)?;
                    layers_3d.push(Floats3d::from_vec(
                        d0,
                        d1,
                        d2,
                        unaligned.as_slice()?.to_vec(),
                    )?);
                }
                d_docs_layers.push(layers_3d);
            }
            if has_active_channel {
                channel.accumulate_all_hidden_grad(d_docs_layers)?;
            }
            Ok(ThincValue::DocsInput)
        });
        Ok((ThincValue::Floats2dList(outputs), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if model.maybe_get_dim("nO").is_none() && !ctx.docs.is_empty() {
            let (_, width) = read_doc_trf_datas(ctx.docs, &self.attr_name, None)?;
            if width > 0 {
                model.set_dim("nO", width, true)?;
            }
        }
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Construct a `spacy-curated-transformers.TransformerLayersListener.v1` [`Model`] (`DQ-300`, STOP-0 decision 2-B).
///
/// `layers` matches upstream convention (number of encoder hidden layers; internally expects `layers + 1`
/// outputs including the embedding layer).
pub fn build_transformer_layers_listener_v1(
    layers: usize,
    width: Option<usize>,
    pooling: PoolingKind,
    upstream: impl Into<String>,
    grad_factor: f32,
) -> Result<Model> {
    if layers == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "TransformerLayersListener requires layers > 0",
        )));
    }
    let total_layers = layers + 1;
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nO"), width);
    dims.insert(String::from("nL"), Some(total_layers));
    let mut attrs = BTreeMap::new();
    attrs.insert(
        String::from("upstream_name"),
        ExtValue::String(upstream.into()),
    );
    attrs.insert(
        String::from("grad_factor"),
        ExtValue::Float(f64::from(grad_factor)),
    );
    attrs.insert(String::from("layers"), ExtValue::Int(total_layers as i64));
    Ok(Model {
        name: String::from("transformer_layers_listener"),
        dims,
        attrs,
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(TransformerLayersListenerOp {
            total_layers,
            pooling,
            grad_factor,
            attr_name: String::from(DEFAULT_TRF_DATA_ATTR),
            channel: TrfListenerChannel::new(true),
        }),
    })
}

// ---------------------------------------------------------------------------
// 4. Standalone Tok2VecTransformer.v1~v3
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Tok2VecTransformerOp {
    tokenizer: Arc<SubwordTokenizer>,
    backbone: Arc<EncoderBackbone>,
    span_getter: SpanGetter,
    pooling: PoolingKind,
    grad_factor: f32,
}

impl Tok2VecTransformerOp {
    fn encode_docs(&self, ctx: &ModelContext<'_>) -> Result<Vec<Floats2d>> {
        let width = self.backbone.hidden_size();
        if ctx.docs.is_empty() || ctx.docs.iter().all(Doc::is_empty) {
            return ctx.docs.iter().map(|_| Floats2d::zeros(0, width)).collect();
        }
        let doc_spans = self.span_getter.get_spans(ctx.docs)?;
        let flat_spans: Vec<SpanRecord> = doc_spans.iter().flatten().cloned().collect();
        if flat_spans.is_empty() {
            return ctx
                .docs
                .iter()
                .map(|d| Floats2d::zeros(d.len(), width))
                .collect();
        }
        let mut text_refs: Vec<&str> = Vec::with_capacity(flat_spans.len());
        for rec in &flat_spans {
            text_refs.push(ctx.docs[rec.doc_index].slice(rec.start, rec.end)?.text());
        }
        let max_len = self.backbone.config().model_max_length;
        let wp = self
            .tokenizer
            .encode_batch(&text_refs, Some((max_len, TruncationPolicy::TruncateRight)))?;
        let specials = self.tokenizer.special_tokens_list();
        let special_refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let align = get_alignment(ctx.docs, &doc_spans, &wp, &special_refs)?;
        let (wp, align) =
            truncate_oversize_splits(&wp, &align, max_len, TruncationPolicy::TruncateRight)?;
        let tt = if self.backbone.config().architecture.is_roberta_family() {
            None
        } else {
            wp.token_type_ids.as_ref()
        };
        let fwd = self
            .backbone
            .forward_eval(&wp.input_ids, &wp.attention_mask, tt)?;
        let full = crate::data_classes::FullTransformerBatch {
            spans: doc_spans,
            wordpieces: wp,
            model_output: crate::data_classes::TransformerModelOutput {
                last_hidden_state: Some(fwd.last_hidden_state),
                pooler_output: fwd.pooled_output,
                hidden_states: Vec::new(),
            },
            align,
        };
        let doc_datas = full.doc_data()?;
        let (tokvecs, _) = trfs2arrays(ctx.ops, &doc_datas, self.pooling, self.grad_factor)?;
        Ok(tokvecs)
    }
}

impl LayerOp for Tok2VecTransformerOp {
    fn forward(
        &self,
        _model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        Ok(ThincValue::Floats2dList(self.encode_docs(ctx)?))
    }

    fn begin_update(
        &self,
        _model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let out = self.encode_docs(ctx)?;
        Ok((ThincValue::Floats2dList(out), Backprop::empty_docs()))
    }
}

/// Construct a standalone embedded `spacy-transformers.Tok2VecTransformer.v1~v3` [`Model`] (`DQ-300`).
#[must_use]
pub fn build_tok2vec_transformer(
    tokenizer: SubwordTokenizer,
    backbone: EncoderBackbone,
    span_getter: SpanGetter,
    pooling: PoolingKind,
    grad_factor: f32,
) -> Model {
    let width = backbone.hidden_size();
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nO"), Some(width));
    let mut attrs = BTreeMap::new();
    attrs.insert(
        String::from("grad_factor"),
        ExtValue::Float(f64::from(grad_factor)),
    );
    Model {
        name: String::from("tok2vec_transformer"),
        dims,
        attrs,
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(Tok2VecTransformerOp {
            tokenizer: Arc::new(tokenizer),
            backbone: Arc::new(backbone),
            span_getter,
            pooling,
            grad_factor,
        }),
    }
}

// ---------------------------------------------------------------------------
// Listener discovery helpers (mirroring spacy_ml::models::find_listeners)
// ---------------------------------------------------------------------------

/// Extract the [`TrfListenerChannel`] from a single [`Model`] node if it is any transformer listener.
#[must_use]
pub fn extract_trf_listener_channel(model: &Model) -> Option<TrfListenerChannel> {
    let any = model.op.as_any()?;
    if let Some(op) = any.downcast_ref::<TrfLastLayerListenerOp>() {
        return Some(op.channel.clone());
    }
    if let Some(op) = any.downcast_ref::<ScalarWeightingListenerOp>() {
        return Some(op.channel.clone());
    }
    if let Some(op) = any.downcast_ref::<TransformerLayersListenerOp>() {
        return Some(op.channel.clone());
    }
    None
}

/// Walk `model` in BFS order and collect `(bfs_path, upstream_name, TrfListenerChannel)` triples
/// for every transformer listener node contained in the tree (`DQ-303`).
#[must_use]
pub fn find_trf_listeners(model: &Model) -> Vec<(Vec<usize>, String, TrfListenerChannel)> {
    let mut out = Vec::new();
    for path in model.bfs_paths() {
        if let Some(node) = model.node_at_path(&path)
            && let Some(channel) = extract_trf_listener_channel(node)
        {
            let upstream = match node.attrs.get("upstream_name") {
                Some(ExtValue::String(s)) => s.clone(),
                _ => String::from("*"),
            };
            out.push((path, upstream, channel));
        }
    }
    out
}

/// Extract [`PoolingKind`] from a resolved pooling [`Model`] node (defaulting to [`PoolingKind::ReduceMean`]).
pub fn pooling_kind_from_model(model: &Model) -> Result<PoolingKind> {
    let name = match model.attrs.get("pooling_kind") {
        Some(ExtValue::String(s)) => s.as_str(),
        _ => model.name.as_str(),
    };
    match name {
        "spacy-transformers.reduce_mean.v1" | "reduce_mean" | "reduce_mean.v1" => {
            Ok(PoolingKind::ReduceMean)
        }
        "spacy-transformers.reduce_max.v1" | "reduce_max" | "reduce_max.v1" => {
            Ok(PoolingKind::ReduceMax)
        }
        "spacy-transformers.reduce_last.v1" | "reduce_last" | "reduce_last.v1" => {
            Ok(PoolingKind::ReduceLast)
        }
        "spacy-transformers.reduce_first.v1" | "reduce_first" | "reduce_first.v1" => {
            Ok(PoolingKind::ReduceFirst)
        }
        other => Err(SpacyError::Config(format!(
            "unsupported pooling layer '{other}' for transformer listener"
        ))),
    }
}

/// Extract `(num_layers, dropout_prob)` from a resolved `ScalarWeight.v1` [`Model`] node.
pub fn scalar_weight_spec_from_model(model: &Model) -> Result<(usize, f32)> {
    let n_layers = model.get_dim("nL")?;
    let dropout = match model.attrs.get("dropout_prob") {
        Some(ExtValue::Float(f)) => *f as f32,
        _ => DEFAULT_SCALAR_WEIGHT_DROPOUT,
    };
    Ok((n_layers, dropout))
}
