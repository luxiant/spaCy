//! Upstream contextual encoder pipeline component [`Transformer`] (`"transformer"`) matching
//! `spacy-transformers` with lock-free `&self` inference, two-stage listener backpropagation,
//! and deterministic 5-item `exclude` serialization (`DQ-298`, `DQ-301`, `DQ-302`, `DQ-303`).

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
use spacy_tensor::{Floats2d, Floats3d, Ints2d};
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::align::{get_alignment, unsplit_by_doc};
use crate::backend::{GradAccumulator, TrfAdamW, TrfAdamWConfig, TrfDevice};
use crate::data_classes::{FullTransformerBatch, TransformerData, TransformerModelOutput};
use crate::encoders::{EncoderBackbone, EncoderConfig, EncoderLoader, EncoderTrainHandle};
use crate::extensions::{DEFAULT_TRF_DATA_ATTR, TrfDocExt, ensure_trf_extensions_named};
use crate::pipeline::listener_channel::{
    TrfListenerChannel, add_floats3d_vecs_in_place, compute_trf_batch_id,
};
use crate::span_getters::{SpanGetter, SpanRecord};
use crate::tokenization::{SubwordTokenizer, TruncationPolicy, truncate_oversize_splits};

// DD:DQ-298 — Implement Transformer ("transformer") Pipe: Send + Sync with max_batch_items chunking, lock-free inference, and &mut self mutation separation.
// DD:DQ-301 — Implement deterministic 5-item exclude serialization ("cfg", "vocab", "tokenizer", "encoder_config", "model") rejecting Custom callbacks and auto-syncing TrfEvalParams.
// DD:DQ-302 — Implement two-stage TrfListenerChannel publish/collect backpropagation protocol on Transformer.
// DD:DQ-303 — Coordinate TrfAdamW (FloatSchedule / Optimizer LR sync) with GradAccumulator and TrainableComponent contract.

/// Default maximum padded batch item budget (`128 * 32 = 4096`) matching `spacy-transformers`.
pub const DEFAULT_MAX_BATCH_ITEMS: usize = 4096;

/// Registry name for the default no-op extra annotation setter.
pub const NULL_ANNOTATION_SETTER_FACTORY: &str = "spacy-transformers.null_annotation_setter.v1";

/// Type-erased extra annotation setter callback (`Send + Sync`).
pub type AnnotationSetterFn =
    Arc<dyn Fn(&mut [Doc], &FullTransformerBatch) -> Result<()> + Send + Sync>;

/// Optional post-annotation hook executed after `doc._.trf_data` is written (`DQ-298`, `DQ-301`).
#[derive(Clone, Default)]
pub enum AnnotationSetter {
    /// Default no-op setter (`spacy-transformers.null_annotation_setter.v1`).
    #[default]
    Null,
    /// Non-serializable custom Rust callback (rejected during serialization with [`SpacyError::Serialization`]).
    Custom(AnnotationSetterFn),
}

impl fmt::Debug for AnnotationSetter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("AnnotationSetter::Null"),
            Self::Custom(_) => f.write_str("AnnotationSetter::Custom(<fn>)"),
        }
    }
}

impl AnnotationSetter {
    /// Apply this annotation setter to `docs` and `batch`.
    pub fn apply(&self, docs: &mut [Doc], batch: &FullTransformerBatch) -> Result<()> {
        match self {
            Self::Null => Ok(()),
            Self::Custom(func) => func(docs, batch),
        }
    }

    /// Return `true` if this setter is non-serializable [`Self::Custom`].
    #[must_use]
    pub const fn is_custom(&self) -> bool {
        matches!(self, Self::Custom(_))
    }
}

/// Group sequence indices by length so `max_len * batch_len <= max_items` matching
/// `spacy_transformers/util.py::batch_by_length` (`DQ-298`).
pub fn batch_by_length(lengths: &[usize], max_items: usize) -> Result<Vec<Vec<usize>>> {
    if max_items == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "max_batch_items must be > 0, got 0",
        )));
    }
    if lengths.is_empty() {
        return Ok(Vec::new());
    }
    let mut pairs: Vec<(usize, usize)> = lengths
        .iter()
        .enumerate()
        .map(|(idx, &len)| (len, idx))
        .collect();
    pairs.sort_unstable();

    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for (len, idx) in pairs {
        if current.is_empty() || len.saturating_mul(current.len() + 1) <= max_items {
            current.push(idx);
        } else {
            batches.push(current);
            current = vec![idx];
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    for b in &mut batches {
        b.sort_unstable();
    }
    batches.reverse();
    Ok(batches)
}

#[derive(Debug)]
struct PendingTrfBatch {
    full_batch: FullTransformerBatch,
    handle: Option<EncoderTrainHandle>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TransformerCfgWire {
    max_batch_items: usize,
    max_length: Option<usize>,
    truncation_policy: TruncationPolicy,
    trf_attr_name: String,
    span_getter_bytes: Vec<u8>,
    frozen: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct TransformerBytesWire {
    cfg: Option<Vec<u8>>,
    vocab: Option<Vec<u8>>,
    tokenizer: Option<Vec<u8>>,
    encoder_config: Option<Vec<u8>>,
    model: Option<Vec<u8>>,
}

/// Upstream `spacy-transformers`-compatible contextual encoder pipeline component (`"transformer"`,
/// `DQ-298`, `DQ-301`, `DQ-302`, `DQ-303`).
pub struct Transformer {
    name: String,
    vocab: Arc<Vocab>,
    tokenizer: SubwordTokenizer,
    backbone: EncoderBackbone,
    span_getter: SpanGetter,
    max_batch_items: usize,
    max_length: Option<usize>,
    truncation_policy: TruncationPolicy,
    trf_attr_name: String,
    annotation_setter: AnnotationSetter,
    cfg: ConfigSection,
    listeners: Vec<TrfListenerChannel>,
    optimizer: TrfAdamW,
    grad_accum: GradAccumulator,
    pending_batch: Option<PendingTrfBatch>,
    frozen: bool,
}

impl fmt::Debug for Transformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transformer")
            .field("name", &self.name)
            .field("architecture", &self.backbone.config().architecture)
            .field("hidden_size", &self.backbone.hidden_size())
            .field("max_batch_items", &self.max_batch_items)
            .field("trf_attr_name", &self.trf_attr_name)
            .field("n_listeners", &self.listeners.len())
            .field("frozen", &self.frozen)
            .finish()
    }
}

impl Transformer {
    /// Construct a new [`Transformer`] component with validated defaults (`max_batch_items = 4096`,
    /// `trf_attr_name = "trf_data"`, `TruncationPolicy::TruncateRight`, `TrfAdamW` with global L2
    /// clipping `1.0`).
    pub fn new(
        vocab: Arc<Vocab>,
        tokenizer: SubwordTokenizer,
        backbone: EncoderBackbone,
        span_getter: SpanGetter,
        name: impl Into<String>,
    ) -> Result<Self> {
        ensure_trf_extensions_named(&vocab, DEFAULT_TRF_DATA_ATTR)?;
        let opt_cfg = TrfAdamWConfig::default().with_max_grad_norm(Some(1.0));
        let optimizer = TrfAdamW::new(opt_cfg)?;
        let mut cfg = ConfigSection::new();
        cfg.insert(
            "max_batch_items",
            ConfigValue::Int(DEFAULT_MAX_BATCH_ITEMS as i64),
        );
        Ok(Self {
            name: name.into(),
            vocab,
            tokenizer,
            backbone,
            span_getter,
            max_batch_items: DEFAULT_MAX_BATCH_ITEMS,
            max_length: None,
            truncation_policy: TruncationPolicy::TruncateRight,
            trf_attr_name: String::from(DEFAULT_TRF_DATA_ATTR),
            annotation_setter: AnnotationSetter::Null,
            cfg,
            listeners: Vec::new(),
            optimizer,
            grad_accum: GradAccumulator::new(),
            pending_batch: None,
            frozen: false,
        })
    }

    /// Configure `max_batch_items`, rejecting `0` with [`SpacyError::InvalidInput`].
    pub fn with_max_batch_items(mut self, max_batch_items: usize) -> Result<Self> {
        self.set_max_batch_items(max_batch_items)?;
        Ok(self)
    }

    /// Configure optional `max_length` token truncation limit.
    #[must_use]
    pub const fn with_max_length(mut self, max_length: Option<usize>) -> Self {
        self.max_length = max_length;
        self
    }

    /// Configure [`TruncationPolicy`].
    #[must_use]
    pub const fn with_truncation_policy(mut self, policy: TruncationPolicy) -> Self {
        self.truncation_policy = policy;
        self
    }

    /// Configure a custom `Doc` extension attribute name (default `"trf_data"`).
    pub fn with_trf_attr_name(mut self, attr_name: impl Into<String>) -> Result<Self> {
        let attr = attr_name.into();
        ensure_trf_extensions_named(&self.vocab, &attr)?;
        self.trf_attr_name = attr;
        Ok(self)
    }

    /// Configure an extra [`AnnotationSetter`].
    #[must_use]
    pub fn with_annotation_setter(mut self, setter: AnnotationSetter) -> Self {
        self.annotation_setter = setter;
        self
    }

    /// Configure frozen mode (`frozen == true` skips backpropagation and parameter updates).
    #[must_use]
    pub const fn with_frozen(mut self, frozen: bool) -> Self {
        self.frozen = frozen;
        self
    }

    /// Configure a custom [`TrfAdamW`] optimizer (e.g. with an explicit [`spacy_training::schedule::FloatSchedule`]).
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

    /// Return whether this component is frozen.
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Set whether this component is frozen (`&mut self`).
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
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

    /// Borrow the underlying [`SpanGetter`].
    #[must_use]
    pub const fn span_getter(&self) -> &SpanGetter {
        &self.span_getter
    }

    /// Replace the [`SpanGetter`] (`&mut self`).
    pub fn set_span_getter(&mut self, span_getter: SpanGetter) {
        self.span_getter = span_getter;
    }

    /// Return `max_batch_items`.
    #[must_use]
    pub const fn max_batch_items(&self) -> usize {
        self.max_batch_items
    }

    /// Update `max_batch_items`, rejecting `0` with [`SpacyError::InvalidInput`].
    pub fn set_max_batch_items(&mut self, max_batch_items: usize) -> Result<()> {
        if max_batch_items == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "Transformer max_batch_items must be > 0, got 0",
            )));
        }
        self.max_batch_items = max_batch_items;
        self.cfg
            .insert("max_batch_items", ConfigValue::Int(max_batch_items as i64));
        Ok(())
    }

    /// Return the configured `Doc` extension attribute name.
    #[must_use]
    pub fn trf_attr_name(&self) -> &str {
        &self.trf_attr_name
    }

    /// Return the hidden dimension width of the underlying encoder.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.backbone.hidden_size()
    }

    /// Mutably borrow the training [`crate::backend::TrfVarStore`].
    pub fn var_store_mut(&mut self) -> &mut crate::backend::TrfVarStore {
        self.backbone.var_store_mut()
    }

    /// Mutably borrow the internal [`TrfAdamW`] optimizer.
    pub fn optimizer_mut(&mut self) -> &mut TrfAdamW {
        &mut self.optimizer
    }

    /// Refresh the immutable [`crate::backend::TrfEvalParams`] inference snapshot from [`crate::backend::TrfVarStore`].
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

    fn effective_max_length(&self) -> usize {
        let model_max = self.backbone.config().model_max_length;
        match self.max_length {
            Some(limit) if limit > 0 => limit.min(model_max),
            _ => model_max,
        }
    }

    /// Run lock-free `&self` forward inference over `docs`, returning a [`FullTransformerBatch`] (`DQ-298`).
    pub fn predict(&self, docs: &[Doc]) -> Result<FullTransformerBatch> {
        if docs.is_empty() || docs.iter().all(Doc::is_empty) {
            return Ok(FullTransformerBatch::empty(docs.len()));
        }

        let doc_spans = self.span_getter.get_spans(docs)?;
        let flat_spans: Vec<SpanRecord> = doc_spans.iter().flatten().cloned().collect();
        if flat_spans.is_empty() {
            return Ok(FullTransformerBatch::empty(docs.len()));
        }

        let mut text_refs: Vec<&str> = Vec::with_capacity(flat_spans.len());
        for rec in &flat_spans {
            let span = docs[rec.doc_index].slice(rec.start, rec.end)?;
            text_refs.push(span.text());
        }
        let max_len = self.effective_max_length();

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
        let total_items = n_spans.saturating_mul(seq_len);
        if total_items <= self.max_batch_items || n_spans <= 1 {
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
                hidden_states: Vec::new(),
            });
        }

        let max_spans_per_chunk = (self.max_batch_items / seq_len.max(1)).max(1);
        let hidden = self.backbone.hidden_size();
        let mut all_lhs = Vec::with_capacity(n_spans * seq_len * hidden);
        let mut all_pool: Option<Vec<f32>> = None;

        let mut start = 0usize;
        while start < n_spans {
            let end = (start + max_spans_per_chunk).min(n_spans);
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
            start = end;
        }

        let last_hidden_state = Floats3d::from_vec(n_spans, seq_len, hidden, all_lhs)?;
        let pooler_output = match all_pool {
            Some(vals) => Some(Floats2d::from_vec(n_spans, hidden, vals)?),
            None => None,
        };
        Ok(TransformerModelOutput {
            last_hidden_state: Some(last_hidden_state),
            pooler_output,
            hidden_states: Vec::new(),
        })
    }

    /// Write per-document [`TransformerData`] onto `doc._.trf_data` and execute any extra
    /// [`AnnotationSetter`] (`DQ-298`).
    pub fn set_annotations(
        &self,
        docs: &mut [Doc],
        predictions: &FullTransformerBatch,
    ) -> Result<()> {
        if docs.len() != predictions.spans.len() {
            return Err(SpacyError::Tensor(format!(
                "Transformer.set_annotations batch length mismatch: {} docs vs {} predictions",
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
        self.annotation_setter.apply(docs, predictions)?;
        Ok(())
    }

    /// Stage 1 of the two-stage training protocol: run `forward_train`, publish per-document
    /// [`TransformerData`] to all connected [`TrfListenerChannel`]s, and hold the active VJP handle
    /// exclusively inside `&mut self` (`DQ-302`).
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

        let doc_spans = self.span_getter.get_spans(&docs)?;
        let flat_spans: Vec<SpanRecord> = doc_spans.iter().flatten().cloned().collect();
        if flat_spans.is_empty() {
            return Ok(false);
        }

        let mut text_refs: Vec<&str> = Vec::with_capacity(flat_spans.len());
        for rec in &flat_spans {
            let span = docs[rec.doc_index].slice(rec.start, rec.end)?;
            text_refs.push(span.text());
        }
        let max_len = self.effective_max_length();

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
                    hidden_states: Vec::new(),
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
                    hidden_states: Vec::new(),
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
        self.pending_batch = Some(PendingTrfBatch { full_batch, handle });
        Ok(true)
    }

    /// Stage 2 of the two-stage training protocol: collect gradients from all listeners, run 3D VJP
    /// into [`GradAccumulator`], record squared gradient norm in `losses[name]`, optionally step
    /// [`TrfAdamW`] when `sgd.is_some()`, and clear all channels (`DQ-302`, `DQ-303`).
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

        let mut total_doc_grads: Option<Vec<Floats3d>> = None;
        for listener in &self.listeners {
            if let Some(collected) = listener.take_grads()?
                && let Some(d_last) = collected.d_last_hidden
            {
                match &mut total_doc_grads {
                    None => total_doc_grads = Some(d_last),
                    Some(acc) => {
                        if let Err(err) = add_floats3d_vecs_in_place(acc, &d_last) {
                            self.clear_batch_state()?;
                            return Err(err);
                        }
                    }
                }
            }
            listener.clear()?;
        }

        let Some(d_doc_last) = total_doc_grads else {
            return Ok(());
        };

        let mut loss_sq = 0.0_f64;
        for arr in &d_doc_last {
            for &v in arr.as_slice()? {
                let vf = f64::from(v);
                loss_sq += vf * vf;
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

        let mut d_doc_datas = Vec::with_capacity(d_doc_last.len());
        for d_lhs in d_doc_last {
            let mut td = TransformerData::empty();
            td.model_output = TransformerModelOutput::from_last_hidden_state(d_lhs);
            d_doc_datas.push(td);
        }
        let d_full = unsplit_by_doc(&pending.full_batch, &d_doc_datas)?;
        let d_lhs_full = d_full.model_output.last_hidden_state.ok_or_else(|| {
            SpacyError::Internal(String::from("unsplit_by_doc missing last_hidden_state"))
        })?;
        let grads = handle.backward_last_hidden(&d_lhs_full, self.backbone.var_store())?;
        self.grad_accum.accumulate(&grads)?;

        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        Ok(())
    }
}

impl Pipe for Transformer {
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
        let doc_lens: Vec<usize> = docs.iter().map(Doc::len).collect();
        let chunks = batch_by_length(&doc_lens, self.max_batch_items)?;
        for indices in chunks {
            let mut sub_docs: Vec<Doc> = indices.iter().map(|&i| docs[i].clone()).collect();
            let preds = self.predict(&sub_docs)?;
            self.set_annotations(&mut sub_docs, &preds)?;
            for (idx, updated) in indices.into_iter().zip(sub_docs) {
                docs[idx] = updated;
            }
        }
        Ok(())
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
        if self.annotation_setter.is_custom() {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("cannot serialize Transformer with AnnotationSetter::Custom"),
            });
        }
        let cfg = if excl.contains("cfg") {
            None
        } else {
            let sg_bytes = self.span_getter.to_bytes()?;
            let wire = TransformerCfgWire {
                max_batch_items: self.max_batch_items,
                max_length: self.max_length,
                truncation_policy: self.truncation_policy,
                trf_attr_name: self.trf_attr_name.clone(),
                span_getter_bytes: sg_bytes,
                frozen: self.frozen,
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
        msgpack_dumps(&TransformerBytesWire {
            cfg,
            vocab,
            tokenizer,
            encoder_config,
            model,
        })
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        let wire: TransformerBytesWire = msgpack_loads(bytes)?;

        if !excl.contains("cfg") {
            let raw = wire.cfg.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("Transformer payload missing required 'cfg' entry"),
            })?;
            let json_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in Transformer cfg: {err}"),
            })?;
            let parsed: TransformerCfgWire = json_loads(json_str)?;
            self.set_max_batch_items(parsed.max_batch_items)?;
            self.max_length = parsed.max_length;
            self.truncation_policy = parsed.truncation_policy;
            ensure_trf_extensions_named(&self.vocab, &parsed.trf_attr_name)?;
            self.trf_attr_name = parsed.trf_attr_name;
            self.span_getter = SpanGetter::from_bytes(&parsed.span_getter_bytes, None)?;
            self.frozen = parsed.frozen;
        }
        if !excl.contains("vocab") {
            let raw = wire.vocab.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("Transformer payload missing required 'vocab' entry"),
            })?;
            self.vocab.from_bytes(&raw, &[])?;
        }
        if !excl.contains("tokenizer") {
            let raw = wire.tokenizer.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("Transformer payload missing required 'tokenizer' entry"),
            })?;
            self.tokenizer = SubwordTokenizer::from_bytes(&raw)?;
        }

        let new_cfg = if !excl.contains("encoder_config") {
            let raw = wire
                .encoder_config
                .ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from(
                        "Transformer payload missing required 'encoder_config' entry",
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
                message: String::from("Transformer payload missing required 'model' entry"),
            })?;
            let cfg = new_cfg.unwrap_or_else(|| self.backbone.config().clone());
            let device = self.backbone.device();
            self.backbone =
                EncoderLoader::from_config_and_safetensors_bytes(cfg, &raw_model, device)?;
        } else if let Some(cfg) = new_cfg
            && cfg != *self.backbone.config()
        {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: String::from(
                    "encoder_config changed while 'model' was excluded from deserialization",
                ),
            });
        }

        self.sync_eval_params()?;
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        if self.annotation_setter.is_custom() {
            return Err(SpacyError::Serialization {
                format: "disk",
                message: String::from("cannot serialize Transformer with AnnotationSetter::Custom"),
            });
        }
        fs::create_dir_all(path)?;
        if !excl.contains("cfg") {
            let sg_bytes = self.span_getter.to_bytes()?;
            let wire = TransformerCfgWire {
                max_batch_items: self.max_batch_items,
                max_length: self.max_length,
                truncation_policy: self.truncation_policy,
                trf_attr_name: self.trf_attr_name.clone(),
                span_getter_bytes: sg_bytes,
                frozen: self.frozen,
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
                format!("Transformer directory '{}' does not exist", path.display()),
            )));
        }
        if !excl.contains("cfg") {
            let raw =
                fs::read_to_string(path.join("cfg")).map_err(|_| SpacyError::Serialization {
                    format: "disk",
                    message: format!("missing required 'cfg' file in '{}'", path.display()),
                })?;
            let parsed: TransformerCfgWire = json_loads(&raw)?;
            self.set_max_batch_items(parsed.max_batch_items)?;
            self.max_length = parsed.max_length;
            self.truncation_policy = parsed.truncation_policy;
            ensure_trf_extensions_named(&self.vocab, &parsed.trf_attr_name)?;
            self.trf_attr_name = parsed.trf_attr_name;
            self.span_getter = SpanGetter::from_bytes(&parsed.span_getter_bytes, None)?;
            self.frozen = parsed.frozen;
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
                        "Missing required 'model.safetensors' in Transformer directory '{}'.",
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

impl ScorablePipe for Transformer {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }
}

impl TrainableComponent for Transformer {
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
        // STOP-0 decision 4-A: use explicit TrfAdamW schedule if attached, else sync current Optimizer LR;
        // finish GradAccumulator without averaging (matching DQ-206 unscaled accumulation).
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

/// Default [`FactoryMeta`] for `"transformer"` (`assigns = ["doc._.trf_data"]`, `max_batch_items = 4096`).
#[must_use]
pub fn transformer_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert(
        "max_batch_items",
        ConfigValue::Int(DEFAULT_MAX_BATCH_ITEMS as i64),
    );
    FactoryMeta::new("transformer")
        .with_assigns(["doc._.trf_data"])
        .with_default_config(default_cfg)
}

pub(crate) fn slice_ints2d_rows(mat: &Ints2d, start: usize, end: usize) -> Result<Ints2d> {
    let cols = mat.ncols();
    let src = mat.as_slice()?;
    Ints2d::from_vec(end - start, cols, src[start * cols..end * cols].to_vec())
}

/// Build an offline default tiny [`Transformer`] for blank/default config assembly when no
/// pretrained directory is provided (`DQ-298`, `DQ-305`).
pub fn build_default_offline_transformer(
    vocab: Arc<Vocab>,
    name: impl Into<String>,
    seed: u64,
    device: TrfDevice,
) -> Result<Transformer> {
    let mut cfg = EncoderConfig::bert(64, 16, 2, 2, 32);
    cfg.max_position_embeddings = 64;
    cfg.model_max_length = 64;
    let backbone = EncoderLoader::from_config_random(cfg, seed, device)?;
    let tokenizer = default_offline_wordpiece_tokenizer()?;
    let span_getter = SpanGetter::strided(128, 96)?;
    Transformer::new(vocab, tokenizer, backbone, span_getter, name)
}

pub(crate) fn default_offline_wordpiece_tokenizer() -> Result<SubwordTokenizer> {
    let mut vocab = vec![
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "!", "?", "-", ":", ";", "'", "\"",
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were", "on", "for",
        "with", "as", "at", "by", "from", "hello", "world", "apple", "cat", "dog", "runs", "fast",
        "new", "york", "london", "paris", "berlin", "sat", "mat", "red", "blue", "big", "small",
        "##s", "##ed", "##ing", "##er", "##ly", "##al", "##tion", "##es", "##d", "##e", "##a",
        "##i", "##o",
    ];
    vocab.truncate(64);
    SubwordTokenizer::from_wordpiece_vocab(&vocab, "[UNK]")
}
