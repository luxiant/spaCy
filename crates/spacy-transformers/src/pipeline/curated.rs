//! Upstream `spacy-curated-transformers`-compatible pipeline component [`CuratedTransformer`]
//! (`"curated_transformer"`) combining `StridedSpans`, `with_non_ws_tokens`, `strip_bos_eos`,
//! `all_layer_outputs`, and `frozen` (`DQ-299`, `DQ-301`, `DQ-302`, `DQ-303`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads, msgpack_dumps, msgpack_loads};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryMeta, Pipe};
use spacy_ml::thinc::model::ThincValue;
use spacy_tensor::{Floats2d, Floats3d, Ops};
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::align::{apply_alignment, get_alignment, unsplit_by_doc};
use crate::backend::{GradAccumulator, TrfAdamW, TrfAdamWConfig, TrfDevice};
use crate::data_classes::{
    DocTransformerOutput, FullTransformerBatch, TransformerData, TransformerModelOutput,
};
use crate::encoders::{EncoderBackbone, EncoderConfig, EncoderLoader, EncoderTrainHandle};
use crate::extensions::{DEFAULT_TRF_DATA_ATTR, TrfDocExt, ensure_trf_extensions_named};
use crate::pipeline::listener_channel::{
    TrfListenerChannel, add_floats3d_vecs_in_place, compute_trf_batch_id,
};
use crate::pipeline::transformer::{default_offline_wordpiece_tokenizer, slice_ints2d_rows};
use crate::span_getters::{SpanGetter, SpanRecord};
use crate::tokenization::{SubwordTokenizer, TruncationPolicy, truncate_oversize_splits};

// DD:DQ-299 — Implement CuratedTransformer ("curated_transformer") Pipe: Send + Sync combining StridedSpans, with_non_ws_tokens, strip_bos_eos, all_layer_outputs, and frozen.
// DD:DQ-301 — Implement deterministic 5-item exclude serialization on CuratedTransformer with automatic TrfEvalParams sync on restore.
// DD:DQ-302 — Implement multi-layer TrfListenerChannel publish/collect backpropagation protocol on CuratedTransformer.

/// Default `WithStridedSpans.v1` window size (`128`).
pub const DEFAULT_CURATED_WINDOW: usize = 128;
/// Default `WithStridedSpans.v1` stride (`96`).
pub const DEFAULT_CURATED_STRIDE: usize = 96;
/// Default `WithStridedSpans.v1` span batch size (`384`).
pub const DEFAULT_CURATED_BATCH_SIZE: usize = 384;

/// Validate `WithStridedSpans.v1` parameters (`window / 2 <= stride <= window`, `window > 0`, `batch_size > 0`).
pub fn validate_curated_strided_params(
    window: usize,
    stride: usize,
    batch_size: usize,
) -> Result<()> {
    if window == 0 || stride == 0 {
        return Err(SpacyError::InvalidInput(format!(
            "WithStridedSpans requires window > 0 and stride > 0, got window={window}, stride={stride}"
        )));
    }
    if stride < window / 2 || stride > window {
        return Err(SpacyError::InvalidInput(format!(
            "WithStridedSpans stride ({stride}) must be within [window/2, window] ([{}, {window}])",
            window / 2
        )));
    }
    if batch_size == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "WithStridedSpans batch_size must be > 0, got 0",
        )));
    }
    Ok(())
}

#[derive(Debug)]
struct PendingCuratedBatch {
    full_batch: FullTransformerBatch,
    handle: Option<EncoderTrainHandle>,
    n_output_layers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CuratedCfgWire {
    window: usize,
    stride: usize,
    span_batch_size: usize,
    all_layer_outputs: bool,
    frozen: bool,
    trf_attr_name: String,
    truncation_policy: TruncationPolicy,
}

#[derive(Debug, Serialize, Deserialize)]
struct CuratedBytesWire {
    cfg: Option<Vec<u8>>,
    vocab: Option<Vec<u8>>,
    tokenizer: Option<Vec<u8>>,
    encoder_config: Option<Vec<u8>>,
    model: Option<Vec<u8>>,
}

/// Upstream `spacy-curated-transformers`-compatible pipeline component (`"curated_transformer"`,
/// `DQ-299`, `DQ-301`, `DQ-302`, `DQ-303`).
pub struct CuratedTransformer {
    name: String,
    vocab: Arc<Vocab>,
    tokenizer: SubwordTokenizer,
    backbone: EncoderBackbone,
    window: usize,
    stride: usize,
    span_batch_size: usize,
    all_layer_outputs: bool,
    frozen: bool,
    trf_attr_name: String,
    truncation_policy: TruncationPolicy,
    cfg: ConfigSection,
    listeners: Vec<TrfListenerChannel>,
    optimizer: TrfAdamW,
    grad_accum: GradAccumulator,
    pending_batch: Option<PendingCuratedBatch>,
}

impl fmt::Debug for CuratedTransformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CuratedTransformer")
            .field("name", &self.name)
            .field("architecture", &self.backbone.config().architecture)
            .field("hidden_size", &self.backbone.hidden_size())
            .field("window", &self.window)
            .field("stride", &self.stride)
            .field("all_layer_outputs", &self.all_layer_outputs)
            .field("frozen", &self.frozen)
            .field("n_listeners", &self.listeners.len())
            .finish()
    }
}

impl CuratedTransformer {
    /// Construct a new [`CuratedTransformer`] with validated default strided parameters
    /// (`window = 128`, `stride = 96`, `span_batch_size = 384`, `all_layer_outputs = false`, `frozen = false`).
    pub fn new(
        vocab: Arc<Vocab>,
        tokenizer: SubwordTokenizer,
        backbone: EncoderBackbone,
        name: impl Into<String>,
    ) -> Result<Self> {
        ensure_trf_extensions_named(&vocab, DEFAULT_TRF_DATA_ATTR)?;
        let opt_cfg = TrfAdamWConfig::default().with_max_grad_norm(Some(1.0));
        let optimizer = TrfAdamW::new(opt_cfg)?;
        let mut cfg = ConfigSection::new();
        cfg.insert("frozen", ConfigValue::Bool(false));
        cfg.insert("all_layer_outputs", ConfigValue::Bool(false));
        Ok(Self {
            name: name.into(),
            vocab,
            tokenizer,
            backbone,
            window: DEFAULT_CURATED_WINDOW,
            stride: DEFAULT_CURATED_STRIDE,
            span_batch_size: DEFAULT_CURATED_BATCH_SIZE,
            all_layer_outputs: false,
            frozen: false,
            trf_attr_name: String::from(DEFAULT_TRF_DATA_ATTR),
            truncation_policy: TruncationPolicy::TruncateRight,
            cfg,
            listeners: Vec::new(),
            optimizer,
            grad_accum: GradAccumulator::new(),
            pending_batch: None,
        })
    }

    /// Configure strided span parameters (`window`, `stride`, `span_batch_size`).
    pub fn with_strided_spans(
        mut self,
        window: usize,
        stride: usize,
        span_batch_size: usize,
    ) -> Result<Self> {
        validate_curated_strided_params(window, stride, span_batch_size)?;
        self.window = window;
        self.stride = stride;
        self.span_batch_size = span_batch_size;
        Ok(self)
    }

    /// Configure whether all `num_hidden_layers + 1` layers (embedding + encoder layers) are stored.
    #[must_use]
    pub fn with_all_layer_outputs(mut self, all_layer_outputs: bool) -> Self {
        self.set_all_layer_outputs(all_layer_outputs);
        self
    }

    /// Configure frozen mode (`frozen == true` skips backpropagation and weight updates).
    #[must_use]
    pub fn with_frozen(mut self, frozen: bool) -> Self {
        self.set_frozen(frozen);
        self
    }

    /// Configure a custom `TrfAdamW` optimizer.
    #[must_use]
    pub fn with_optimizer(mut self, optimizer: TrfAdamW) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Attach component config metadata.
    #[must_use]
    pub fn with_cfg(mut self, cfg: ConfigSection) -> Self {
        self.cfg = cfg;
        self
    }

    /// Return whether `all_layer_outputs` is enabled.
    #[must_use]
    pub const fn all_layer_outputs(&self) -> bool {
        self.all_layer_outputs
    }

    /// Return the configured strided-span `window` size.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// Return the configured strided-span `stride` size.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Update `all_layer_outputs` (`&mut self`).
    pub fn set_all_layer_outputs(&mut self, all_layer_outputs: bool) {
        self.all_layer_outputs = all_layer_outputs;
        self.cfg
            .insert("all_layer_outputs", ConfigValue::Bool(all_layer_outputs));
    }

    /// Return whether this component is frozen.
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Update `frozen` (`&mut self`).
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        self.cfg.insert("frozen", ConfigValue::Bool(frozen));
    }

    /// Borrow the [`SubwordTokenizer`].
    #[must_use]
    pub const fn tokenizer(&self) -> &SubwordTokenizer {
        &self.tokenizer
    }

    /// Replace the [`SubwordTokenizer`] (`&mut self`).
    pub fn set_tokenizer(&mut self, tokenizer: SubwordTokenizer) {
        self.tokenizer = tokenizer;
    }

    /// Borrow the [`EncoderBackbone`].
    #[must_use]
    pub const fn backbone(&self) -> &EncoderBackbone {
        &self.backbone
    }

    /// Replace the [`EncoderBackbone`] (`&mut self`).
    pub fn set_backbone(&mut self, backbone: EncoderBackbone) {
        self.backbone = backbone;
    }

    /// Return the encoder hidden width.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.backbone.hidden_size()
    }

    /// Return total output layer count (`num_hidden_layers + 1`).
    #[must_use]
    pub const fn total_output_layers(&self) -> usize {
        self.backbone.config().total_output_layers()
    }

    /// Mutably borrow the training [`crate::backend::TrfVarStore`].
    pub fn var_store_mut(&mut self) -> &mut crate::backend::TrfVarStore {
        self.backbone.var_store_mut()
    }

    /// Mutably borrow the internal [`TrfAdamW`] optimizer.
    pub fn optimizer_mut(&mut self) -> &mut TrfAdamW {
        &mut self.optimizer
    }

    /// Refresh the immutable [`crate::backend::TrfEvalParams`] snapshot from [`crate::backend::TrfVarStore`].
    pub fn sync_eval_params(&mut self) -> Result<()> {
        self.backbone.sync_eval_params()
    }

    /// Register a downstream [`TrfListenerChannel`].
    pub fn add_listener(&mut self, channel: TrfListenerChannel) {
        self.listeners.push(channel);
    }

    /// Clear all registered downstream listener channels.
    pub fn clear_listeners(&mut self) {
        self.listeners.clear();
    }

    /// Return the number of connected downstream listener channels.
    #[must_use]
    pub fn listener_count(&self) -> usize {
        self.listeners.len()
    }

    /// Clear transient batch caches on every connected listener channel and drop any pending VJP handle.
    pub fn clear_batch_state(&mut self) -> Result<()> {
        self.pending_batch = None;
        for listener in &self.listeners {
            listener.clear()?;
        }
        Ok(())
    }

    /// Convert a [`TransformerData`] stored on a `Doc` into a curated [`DocTransformerOutput`]
    /// aligned to spaCy tokens (`DQ-299`).
    pub fn to_doc_transformer_output(
        &self,
        ops: &dyn Ops,
        data: &TransformerData,
    ) -> Result<DocTransformerOutput> {
        transformer_data_to_doc_output(ops, data)
    }

    /// Run lock-free `&self` forward inference over `docs` (`DQ-299`).
    pub fn predict(&self, docs: &[Doc]) -> Result<FullTransformerBatch> {
        if docs.is_empty() || docs.iter().all(Doc::is_empty) {
            return Ok(FullTransformerBatch::empty(docs.len()));
        }

        // Pure-whitespace documents safely yield empty outputs without invoking the encoder.
        if docs
            .iter()
            .all(|doc| doc.iter().all(|tok| tok.text().trim().is_empty()))
        {
            return Ok(FullTransformerBatch::empty(docs.len()));
        }

        let span_getter = SpanGetter::strided(self.window, self.stride)?;
        let doc_spans = filter_non_ws_doc_spans(docs, span_getter.get_spans(docs)?)?;
        let flat_spans: Vec<SpanRecord> = doc_spans.iter().flatten().cloned().collect();
        if flat_spans.is_empty() {
            return Ok(FullTransformerBatch::empty(docs.len()));
        }

        let mut text_refs: Vec<&str> = Vec::with_capacity(flat_spans.len());
        for rec in &flat_spans {
            let span = docs[rec.doc_index].slice(rec.start, rec.end)?;
            text_refs.push(span.text());
        }
        let max_len = self.backbone.config().model_max_length;

        let wordpieces = self
            .tokenizer
            .encode_batch(&text_refs, Some((max_len, self.truncation_policy)))?;
        let special_owned = self.tokenizer.special_tokens_list();
        let special_refs: Vec<&str> = special_owned.iter().map(String::as_str).collect();
        let align = get_alignment(docs, &doc_spans, &wordpieces, &special_refs)?;
        let (wordpieces, align) =
            truncate_oversize_splits(&wordpieces, &align, max_len, self.truncation_policy)?;

        if wordpieces.is_empty() || wordpieces.seq_len() == 0 {
            return Ok(FullTransformerBatch::empty(docs.len()));
        }

        let model_output = self.run_eval_chunked(&wordpieces)?;
        Ok(FullTransformerBatch {
            spans: doc_spans,
            wordpieces,
            model_output,
            align,
        })
    }

    fn run_eval_chunked(
        &self,
        wordpieces: &crate::tokenization::WordpieceBatch,
    ) -> Result<TransformerModelOutput> {
        let n_spans = wordpieces.len();
        let seq_len = wordpieces.seq_len();
        let hidden = self.backbone.hidden_size();
        let n_layers = self.backbone.config().total_output_layers();

        if n_spans <= self.span_batch_size {
            let tt = if self.backbone.config().architecture.is_roberta_family() {
                None
            } else {
                wordpieces.token_type_ids.as_ref()
            };
            let fwd = self.backbone.forward_eval(
                &wordpieces.input_ids,
                &wordpieces.attention_mask,
                tt,
            )?;
            return Ok(TransformerModelOutput {
                last_hidden_state: Some(fwd.last_hidden_state),
                pooler_output: fwd.pooled_output,
                hidden_states: if self.all_layer_outputs {
                    fwd.all_hidden_states
                } else {
                    Vec::new()
                },
            });
        }

        let mut all_lhs = Vec::with_capacity(n_spans * seq_len * hidden);
        let mut all_pool: Option<Vec<f32>> = None;
        let mut all_layers_buf: Vec<Vec<f32>> = if self.all_layer_outputs {
            (0..n_layers)
                .map(|_| Vec::with_capacity(n_spans * seq_len * hidden))
                .collect()
        } else {
            Vec::new()
        };

        let mut start = 0usize;
        while start < n_spans {
            let end = (start + self.span_batch_size).min(n_spans);
            let sub_ids = slice_ints2d_rows(&wordpieces.input_ids, start, end)?;
            let sub_mask = slice_ints2d_rows(&wordpieces.attention_mask, start, end)?;
            let sub_tt = if self.backbone.config().architecture.is_roberta_family() {
                None
            } else if let Some(tt) = &wordpieces.token_type_ids {
                Some(slice_ints2d_rows(tt, start, end)?)
            } else {
                None
            };
            let fwd = self
                .backbone
                .forward_eval(&sub_ids, &sub_mask, sub_tt.as_ref())?;
            all_lhs.extend_from_slice(fwd.last_hidden_state.as_slice()?);
            if let Some(pool) = fwd.pooled_output {
                all_pool
                    .get_or_insert_with(|| Vec::with_capacity(n_spans * hidden))
                    .extend_from_slice(pool.as_slice()?);
            }
            if self.all_layer_outputs {
                for (layer_buf, layer_arr) in
                    all_layers_buf.iter_mut().zip(fwd.all_hidden_states.iter())
                {
                    layer_buf.extend_from_slice(layer_arr.as_slice()?);
                }
            }
            start = end;
        }

        let last_hidden_state = Floats3d::from_vec(n_spans, seq_len, hidden, all_lhs)?;
        let pooler_output = match all_pool {
            Some(vals) => Some(Floats2d::from_vec(n_spans, hidden, vals)?),
            None => None,
        };
        let mut hidden_states = Vec::with_capacity(all_layers_buf.len());
        for buf in all_layers_buf {
            hidden_states.push(Floats3d::from_vec(n_spans, seq_len, hidden, buf)?);
        }
        Ok(TransformerModelOutput {
            last_hidden_state: Some(last_hidden_state),
            pooler_output,
            hidden_states,
        })
    }

    /// Write per-document [`TransformerData`] (carrying all layers when `all_layer_outputs == true`)
    /// onto `doc._.trf_data` (`DQ-299`).
    pub fn set_annotations(
        &self,
        docs: &mut [Doc],
        predictions: &FullTransformerBatch,
    ) -> Result<()> {
        if docs.len() != predictions.spans.len() {
            return Err(SpacyError::Tensor(format!(
                "CuratedTransformer.set_annotations batch length mismatch: {} docs vs {} predictions",
                docs.len(),
                predictions.spans.len()
            )));
        }
        ensure_trf_extensions_named(&self.vocab, &self.trf_attr_name)?;
        let doc_datas = predictions.doc_data()?;
        for (doc, data) in docs.iter_mut().zip(doc_datas) {
            ensure_trf_extensions_named(doc.vocab(), &self.trf_attr_name)?;
            if doc.is_empty() {
                doc.set_trf_data_named(&self.trf_attr_name, TransformerData::empty())?;
            } else {
                doc.set_trf_data_named(&self.trf_attr_name, data)?;
            }
        }
        Ok(())
    }

    /// Stage 1 of two-stage training: run `forward_train` (or `forward_eval` when `frozen == true`),
    /// publish per-document [`TransformerData`] to all connected listeners, and hold the active VJP
    /// handle exclusively inside `&mut self` (`DQ-302`).
    pub fn begin_batch(&mut self, examples: &[Example], drop: f32, seed: u64) -> Result<bool> {
        if !drop.is_finite() || !(0.0..1.0).contains(&drop) {
            return Err(SpacyError::InvalidInput(format!(
                "dropout rate must be finite and in [0.0, 1.0), got {drop}"
            )));
        }
        self.clear_batch_state()?;
        if examples.is_empty() {
            return Ok(false);
        }
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        if docs.iter().all(Doc::is_empty) {
            return Ok(false);
        }

        let span_getter = SpanGetter::strided(self.window, self.stride)?;
        let doc_spans = filter_non_ws_doc_spans(&docs, span_getter.get_spans(&docs)?)?;
        let flat_spans: Vec<SpanRecord> = doc_spans.iter().flatten().cloned().collect();
        if flat_spans.is_empty() {
            return Ok(false);
        }

        let mut text_refs: Vec<&str> = Vec::with_capacity(flat_spans.len());
        for rec in &flat_spans {
            let span = docs[rec.doc_index].slice(rec.start, rec.end)?;
            text_refs.push(span.text());
        }
        let max_len = self.backbone.config().model_max_length;

        let wordpieces = self
            .tokenizer
            .encode_batch(&text_refs, Some((max_len, self.truncation_policy)))?;
        let special_owned = self.tokenizer.special_tokens_list();
        let special_refs: Vec<&str> = special_owned.iter().map(String::as_str).collect();
        let align = get_alignment(&docs, &doc_spans, &wordpieces, &special_refs)?;
        let (wordpieces, align) =
            truncate_oversize_splits(&wordpieces, &align, max_len, self.truncation_policy)?;

        if wordpieces.is_empty() || wordpieces.seq_len() == 0 {
            return Ok(false);
        }

        let tt = if self.backbone.config().architecture.is_roberta_family() {
            None
        } else {
            wordpieces.token_type_ids.as_ref()
        };

        let n_output_layers = self.backbone.config().total_output_layers();
        let (model_output, handle) = if self.frozen {
            let fwd = self.backbone.forward_eval(
                &wordpieces.input_ids,
                &wordpieces.attention_mask,
                tt,
            )?;
            (
                TransformerModelOutput {
                    last_hidden_state: Some(fwd.last_hidden_state),
                    pooler_output: fwd.pooled_output,
                    hidden_states: if self.all_layer_outputs {
                        fwd.all_hidden_states
                    } else {
                        Vec::new()
                    },
                },
                None,
            )
        } else {
            self.backbone.set_dropout_rate(f64::from(drop))?;
            let (fwd, h) = self.backbone.forward_train(
                &wordpieces.input_ids,
                &wordpieces.attention_mask,
                tt,
                true,
                seed,
            )?;
            (
                TransformerModelOutput {
                    last_hidden_state: Some(fwd.last_hidden_state),
                    pooler_output: fwd.pooled_output,
                    hidden_states: if self.all_layer_outputs {
                        fwd.all_hidden_states
                    } else {
                        Vec::new()
                    },
                },
                Some(h),
            )
        };

        let full_batch = FullTransformerBatch {
            spans: doc_spans,
            wordpieces,
            model_output,
            align,
        };
        let doc_datas = full_batch.doc_data()?;
        let batch_id = compute_trf_batch_id(&docs);

        for listener in &self.listeners {
            listener.publish(batch_id, doc_datas.clone())?;
        }
        self.pending_batch = Some(PendingCuratedBatch {
            full_batch,
            handle,
            n_output_layers,
        });
        Ok(true)
    }

    /// Stage 2 of two-stage training: collect both single-layer and multi-layer listener gradients,
    /// run single-pass 3D or multi-layer VJP into [`GradAccumulator`], record loss, optionally step
    /// [`TrfAdamW`], and clear all channels (`DQ-302`, `DQ-303`).
    pub fn finish_batch(
        &mut self,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let Some(pending) = self.pending_batch.take() else {
            self.clear_batch_state()?;
            return Ok(());
        };
        let mut losses = losses;
        if let Some(map) = losses.as_deref_mut() {
            map.entry(self.name.clone()).or_insert(0.0);
        }

        let mut total_last: Option<Vec<Floats3d>> = None;
        let mut total_all: Option<Vec<Vec<Floats3d>>> = None;

        for listener in &self.listeners {
            if let Some(collected) = listener.take_grads()? {
                if let Some(d_last) = collected.d_last_hidden {
                    match &mut total_last {
                        None => total_last = Some(d_last),
                        Some(acc) => {
                            if let Err(err) = add_floats3d_vecs_in_place(acc, &d_last) {
                                self.clear_batch_state()?;
                                return Err(err);
                            }
                        }
                    }
                }
                if let Some(d_all) = collected.d_all_hidden {
                    match &mut total_all {
                        None => total_all = Some(d_all),
                        Some(acc) => {
                            if acc.len() != d_all.len() {
                                self.clear_batch_state()?;
                                return Err(SpacyError::Tensor(format!(
                                    "CuratedTransformer multi-layer gradient doc count mismatch: {} vs {}",
                                    acc.len(),
                                    d_all.len()
                                )));
                            }
                            for (dst_l, src_l) in acc.iter_mut().zip(d_all.iter()) {
                                if let Err(err) = add_floats3d_vecs_in_place(dst_l, src_l) {
                                    self.clear_batch_state()?;
                                    return Err(err);
                                }
                            }
                        }
                    }
                }
            }
            listener.clear()?;
        }

        if total_last.is_none() && total_all.is_none() {
            return Ok(());
        }

        let mut loss_sq = 0.0_f64;
        if let Some(ref d_docs) = total_last {
            for arr in d_docs {
                for &v in arr.as_slice()? {
                    let vf = f64::from(v);
                    loss_sq += vf * vf;
                }
            }
        }
        if let Some(ref d_docs_layers) = total_all {
            for layers in d_docs_layers {
                for arr in layers {
                    for &v in arr.as_slice()? {
                        let vf = f64::from(v);
                        loss_sq += vf * vf;
                    }
                }
            }
        }
        if let Some(map) = losses {
            *map.entry(self.name.clone()).or_insert(0.0) += loss_sq;
        }

        if self.frozen {
            return Ok(());
        }
        let Some(handle) = pending.handle else {
            return Ok(());
        };

        let grads = if let Some(mut d_docs_layers) = total_all {
            // Merge any last-hidden listener gradients into the final layer slot before multi-layer VJP.
            if let Some(d_last_docs) = total_last {
                for (doc_layers, d_last) in d_docs_layers.iter_mut().zip(d_last_docs.iter()) {
                    if let Some(last_slot) = doc_layers.last_mut() {
                        add_floats3d_vecs_in_place(
                            std::slice::from_mut(last_slot),
                            std::slice::from_ref(d_last),
                        )?;
                    }
                }
            }
            let n_layers = pending.n_output_layers;
            let mut full_layer_grads = Vec::with_capacity(n_layers);
            for layer_idx in 0..n_layers {
                let mut d_doc_datas = Vec::with_capacity(d_docs_layers.len());
                for doc_layers in &d_docs_layers {
                    let layer_grad = doc_layers.get(layer_idx).ok_or_else(|| {
                        SpacyError::Tensor(format!(
                            "missing layer {layer_idx} gradient out of {n_layers}"
                        ))
                    })?;
                    let mut td = TransformerData::empty();
                    td.model_output =
                        TransformerModelOutput::from_last_hidden_state(layer_grad.clone());
                    d_doc_datas.push(td);
                }
                let d_full_layer = unsplit_by_doc(&pending.full_batch, &d_doc_datas)?;
                let g3d = d_full_layer.model_output.last_hidden_state.ok_or_else(|| {
                    SpacyError::Internal(String::from("unsplit_by_doc missing layer gradient"))
                })?;
                full_layer_grads.push(g3d);
            }
            handle.backward_all_layers(&full_layer_grads, self.backbone.var_store())?
        } else if let Some(d_last_docs) = total_last {
            let mut d_doc_datas = Vec::with_capacity(d_last_docs.len());
            for d_lhs in d_last_docs {
                let mut td = TransformerData::empty();
                td.model_output = TransformerModelOutput::from_last_hidden_state(d_lhs);
                d_doc_datas.push(td);
            }
            let d_full = unsplit_by_doc(&pending.full_batch, &d_doc_datas)?;
            let d_lhs_full = d_full.model_output.last_hidden_state.ok_or_else(|| {
                SpacyError::Internal(String::from("unsplit_by_doc missing last_hidden_state"))
            })?;
            handle.backward_last_hidden(&d_lhs_full, self.backbone.var_store())?
        } else {
            return Ok(());
        };

        self.grad_accum.accumulate(&grads)?;
        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        Ok(())
    }
}

/// Convert a per-document [`TransformerData`] into a curated [`DocTransformerOutput`] (`DQ-299`).
pub fn transformer_data_to_doc_output(
    ops: &dyn Ops,
    data: &TransformerData,
) -> Result<DocTransformerOutput> {
    if !data.model_output.hidden_states.is_empty() {
        let mut all_outputs = Vec::with_capacity(data.model_output.hidden_states.len());
        for layer in &data.model_output.hidden_states {
            let [d0, d1, d2] = layer.shape();
            let flat = Floats2d::from_vec(d0 * d1, d2, layer.as_slice()?.to_vec())?;
            let (ragged, _) = apply_alignment(ops, &data.align, &flat)?;
            all_outputs.push(ragged);
        }
        Ok(DocTransformerOutput::new(all_outputs, false))
    } else if let Some(last) = &data.model_output.last_hidden_state {
        let [d0, d1, d2] = last.shape();
        let flat = Floats2d::from_vec(d0 * d1, d2, last.as_slice()?.to_vec())?;
        let (ragged, _) = apply_alignment(ops, &data.align, &flat)?;
        Ok(DocTransformerOutput::new(vec![ragged], true))
    } else {
        Ok(DocTransformerOutput::new(Vec::new(), true))
    }
}

impl Pipe for CuratedTransformer {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let preds = self.predict(docs)?;
        self.set_annotations(docs, &preds)
    }

    fn is_trainable(&self) -> bool {
        true
    }

    fn cfg(&self) -> Option<ConfigSection> {
        Some(self.cfg.clone())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        let cfg = if excl.contains("cfg") {
            None
        } else {
            let wire = CuratedCfgWire {
                window: self.window,
                stride: self.stride,
                span_batch_size: self.span_batch_size,
                all_layer_outputs: self.all_layer_outputs,
                frozen: self.frozen,
                trf_attr_name: self.trf_attr_name.clone(),
                truncation_policy: self.truncation_policy,
            };
            Some(json_dumps(&wire)?.into_bytes())
        };
        let vocab = if excl.contains("vocab") {
            None
        } else {
            Some(self.vocab.to_bytes(&[])?)
        };
        let tokenizer = if excl.contains("tokenizer") {
            None
        } else {
            Some(self.tokenizer.to_bytes()?)
        };
        let encoder_config = if excl.contains("encoder_config") {
            None
        } else {
            Some(self.backbone.config().to_hf_json()?.into_bytes())
        };
        let model = if excl.contains("model") {
            None
        } else {
            Some(self.backbone.to_safetensors_bytes()?)
        };
        msgpack_dumps(&CuratedBytesWire {
            cfg,
            vocab,
            tokenizer,
            encoder_config,
            model,
        })
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        let wire: CuratedBytesWire = msgpack_loads(bytes)?;

        if !excl.contains("cfg") {
            let raw = wire.cfg.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("CuratedTransformer payload missing required 'cfg' entry"),
            })?;
            let json_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in CuratedTransformer cfg: {err}"),
            })?;
            let parsed: CuratedCfgWire = json_loads(json_str)?;
            validate_curated_strided_params(parsed.window, parsed.stride, parsed.span_batch_size)?;
            self.window = parsed.window;
            self.stride = parsed.stride;
            self.span_batch_size = parsed.span_batch_size;
            self.set_all_layer_outputs(parsed.all_layer_outputs);
            self.set_frozen(parsed.frozen);
            ensure_trf_extensions_named(&self.vocab, &parsed.trf_attr_name)?;
            self.trf_attr_name = parsed.trf_attr_name;
            self.truncation_policy = parsed.truncation_policy;
        }
        if !excl.contains("vocab") {
            let raw = wire.vocab.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("CuratedTransformer payload missing required 'vocab' entry"),
            })?;
            self.vocab.from_bytes(&raw, &[])?;
        }
        if !excl.contains("tokenizer") {
            let raw = wire.tokenizer.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "CuratedTransformer payload missing required 'tokenizer' entry",
                ),
            })?;
            self.tokenizer = SubwordTokenizer::from_bytes(&raw)?;
        }
        let new_cfg = if !excl.contains("encoder_config") {
            let raw = wire
                .encoder_config
                .ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from(
                        "CuratedTransformer payload missing required 'encoder_config' entry",
                    ),
                })?;
            let cfg_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in encoder_config: {err}"),
            })?;
            Some(EncoderConfig::from_hf_json(cfg_str)?)
        } else {
            None
        };
        if !excl.contains("model") {
            let raw_model = wire.model.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("CuratedTransformer payload missing required 'model' entry"),
            })?;
            let cfg = new_cfg.unwrap_or_else(|| self.backbone.config().clone());
            let device = self.backbone.device();
            self.backbone =
                EncoderLoader::from_config_and_safetensors_bytes(cfg, &raw_model, device)?;
        }
        self.sync_eval_params()?;
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        fs::create_dir_all(path)?;
        if !excl.contains("cfg") {
            let wire = CuratedCfgWire {
                window: self.window,
                stride: self.stride,
                span_batch_size: self.span_batch_size,
                all_layer_outputs: self.all_layer_outputs,
                frozen: self.frozen,
                trf_attr_name: self.trf_attr_name.clone(),
                truncation_policy: self.truncation_policy,
            };
            fs::write(path.join("cfg"), json_dumps(&wire)?)?;
        }
        if !excl.contains("vocab") {
            self.vocab.to_disk(path.join("vocab"), &[])?;
        }
        if !excl.contains("tokenizer") {
            self.tokenizer.to_disk(path.join("tokenizer"))?;
        }
        if !excl.contains("encoder_config") {
            fs::write(
                path.join("encoder_config.json"),
                self.backbone.config().to_hf_json()?,
            )?;
        }
        if !excl.contains("model") {
            self.backbone
                .var_store()
                .save_safetensors(path.join("model.safetensors"))?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        if !path.is_dir() {
            return Err(SpacyError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "CuratedTransformer directory '{}' does not exist",
                    path.display()
                ),
            )));
        }
        if !excl.contains("cfg") {
            let raw =
                fs::read_to_string(path.join("cfg")).map_err(|_| SpacyError::Serialization {
                    format: "disk",
                    message: format!("missing required 'cfg' file in '{}'", path.display()),
                })?;
            let parsed: CuratedCfgWire = json_loads(&raw)?;
            validate_curated_strided_params(parsed.window, parsed.stride, parsed.span_batch_size)?;
            self.window = parsed.window;
            self.stride = parsed.stride;
            self.span_batch_size = parsed.span_batch_size;
            self.set_all_layer_outputs(parsed.all_layer_outputs);
            self.set_frozen(parsed.frozen);
            ensure_trf_extensions_named(&self.vocab, &parsed.trf_attr_name)?;
            self.trf_attr_name = parsed.trf_attr_name;
            self.truncation_policy = parsed.truncation_policy;
        }
        if !excl.contains("vocab") {
            self.vocab.from_disk(path.join("vocab"), &[])?;
        }
        if !excl.contains("tokenizer") {
            self.tokenizer = SubwordTokenizer::from_disk(path.join("tokenizer"))?;
        }
        let new_cfg = if !excl.contains("encoder_config") {
            let cfg_str = fs::read_to_string(path.join("encoder_config.json")).map_err(|_| {
                SpacyError::Serialization {
                    format: "disk",
                    message: format!(
                        "missing required 'encoder_config.json' in '{}'",
                        path.display()
                    ),
                }
            })?;
            Some(EncoderConfig::from_hf_json(&cfg_str)?)
        } else {
            None
        };
        if !excl.contains("model") {
            let model_path = path.join("model.safetensors");
            if !model_path.is_file() {
                return Err(SpacyError::domain(
                    "E149",
                    format!(
                        "Missing required 'model.safetensors' in CuratedTransformer directory '{}'.",
                        path.display()
                    ),
                ));
            }
            let cfg = new_cfg.unwrap_or_else(|| self.backbone.config().clone());
            let device = self.backbone.device();
            self.backbone = EncoderLoader::from_config_and_file(cfg, &model_path, device)?;
        }
        self.sync_eval_params()?;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl ScorablePipe for CuratedTransformer {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }
}

impl TrainableComponent for CuratedTransformer {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        _seed: u64,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.name
                ),
            ));
        }
        ensure_trf_extensions_named(&self.vocab, &self.trf_attr_name)?;
        self.sync_eval_params()?;
        Ok(())
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        ensure_trf_extensions_named(&self.vocab, &self.trf_attr_name)?;
        self.clear_batch_state()?;
        self.sync_eval_params()?;
        Ok(())
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        if self.begin_batch(examples, drop, 0)? {
            self.finish_batch(sgd, losses)?;
        }
        Ok(())
    }

    fn rehearse(
        &mut self,
        _examples: &[Example],
        _sgd: Option<&mut Optimizer>,
        _losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        Ok(())
    }

    fn get_loss(&self, _examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        Ok((0.0, scores.clone()))
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        if self.frozen || self.grad_accum.is_empty() {
            self.grad_accum.clear();
            return Ok(());
        }
        if self.optimizer.has_lr_schedule() {
            // DD:DQ-347 — Bind stepped learning rate explicitly instead of `let _ =`.
            let _stepped_lr = self.optimizer.step_schedules()?;
        } else {
            self.optimizer.set_learning_rate(sgd.learn_rate())?;
        }
        let grads = self.grad_accum.finish(false)?;
        let _stats = self.optimizer.step(self.backbone.var_store(), &grads)?;
        self.backbone.sync_eval_params()?;
        Ok(())
    }
}

/// Default [`FactoryMeta`] for `"curated_transformer"` (`assigns = ["doc._.trf_data"]`).
#[must_use]
pub fn curated_transformer_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("frozen", ConfigValue::Bool(false));
    default_cfg.insert("all_layer_outputs", ConfigValue::Bool(false));
    FactoryMeta::new("curated_transformer")
        .with_assigns(["doc._.trf_data"])
        .with_default_config(default_cfg)
}

/// Build an offline default tiny [`CuratedTransformer`] for blank/default config assembly (`DQ-299`).
pub fn build_default_offline_curated_transformer(
    vocab: Arc<Vocab>,
    name: impl Into<String>,
    seed: u64,
    device: TrfDevice,
) -> Result<CuratedTransformer> {
    let mut cfg = EncoderConfig::bert(64, 16, 2, 2, 32);
    cfg.max_position_embeddings = 64;
    cfg.model_max_length = 64;
    let backbone = EncoderLoader::from_config_random(cfg, seed, device)?;
    let tokenizer = default_offline_wordpiece_tokenizer()?;
    CuratedTransformer::new(vocab, tokenizer, backbone, name)
}

/// Remove spans whose text contains only whitespace (`with_non_ws_tokens` semantics).
fn filter_non_ws_doc_spans(
    docs: &[Doc],
    doc_spans: Vec<Vec<SpanRecord>>,
) -> Result<Vec<Vec<SpanRecord>>> {
    let mut filtered = Vec::with_capacity(doc_spans.len());
    for spans in doc_spans {
        let mut kept = Vec::with_capacity(spans.len());
        for rec in spans {
            let span = docs[rec.doc_index].slice(rec.start, rec.end)?;
            if !span.text().trim().is_empty() {
                kept.push(rec);
            }
        }
        filtered.push(kept);
    }
    Ok(filtered)
}
