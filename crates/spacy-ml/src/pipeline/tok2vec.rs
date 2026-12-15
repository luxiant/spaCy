//! `Tok2Vec` neural pipeline component (`"tok2vec"`) and [`connect_tok2vec_listeners`]
//! wiring helper (`DQ-133`, `DQ-134`).

use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{
    ListenerChannel, build_hash_embed_cnn_tok2vec, compute_batch_id, find_listeners,
};
use crate::pipeline::edit_tree_lemmatizer::EditTreeLemmatizer;
use crate::pipeline::entity_linker::EntityLinker;
use crate::pipeline::morphologizer::Morphologizer;
use crate::pipeline::ner::EntityRecognizer;
use crate::pipeline::parser::DependencyParser;
use crate::pipeline::senter::Senter;
use crate::pipeline::spancat::SpanCategorizer;
use crate::pipeline::tagger::Tagger;
use crate::pipeline::textcat::TextCategorizer;
use crate::pipeline::trainable::{TrainablePipe, TrainablePipeCore, resolve_component_model};
use crate::thinc::model::{Backprop, Model, ModelContext, ThincValue};

// DD:DQ-133 — Implement Tok2Vec neural pipe populating Doc::tensor with empty-doc and row-count validation.
// DD:DQ-134 — Wire downstream Tok2VecListener channels to upstream Tok2Vec components via connect_tok2vec_listeners.
// DD:DQ-171 — Provide set_pipeline_ops to replace Ops across all 10 built-in TrainablePipe components.

/// Neural token-to-vector encoder component populating `doc.tensor` (`DQ-133`).
#[derive(Debug, Clone)]
pub struct Tok2Vec {
    core: TrainablePipeCore,
    listeners: Vec<ListenerChannel>,
}

impl Tok2Vec {
    /// Construct a new [`Tok2Vec`] component wrapping `model`.
    #[must_use]
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        cfg: ConfigSection,
    ) -> Self {
        Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            listeners: Vec::new(),
        }
    }

    /// Replace the [`Ops`] backend used by this component.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.core = self.core.with_ops(ops);
        self
    }

    /// Borrow the underlying [`TrainablePipeCore`].
    #[must_use]
    pub fn core(&self) -> &TrainablePipeCore {
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`].
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Register a downstream [`ListenerChannel`] for training gradient exchange.
    pub fn add_listener(&mut self, channel: ListenerChannel) {
        self.listeners.push(channel);
    }

    /// Remove all registered downstream listener channels.
    pub fn clear_listeners(&mut self) {
        self.listeners.clear();
    }

    /// Return the number of connected downstream listener channels.
    #[must_use]
    pub fn listener_count(&self) -> usize {
        self.listeners.len()
    }

    /// Borrow all connected downstream [`ListenerChannel`] handles (`DQ-190`).
    #[must_use]
    pub fn listeners(&self) -> &[ListenerChannel] {
        // DD:DQ-190 — Expose Tok2Vec listeners and two-stage publish/collect helpers for Layer 7 training.
        &self.listeners
    }

    /// Clear cached batch IDs, outputs, and gradients on every connected [`ListenerChannel`] (`DQ-190`).
    pub fn clear_listener_caches(&self) -> Result<()> {
        for listener in &self.listeners {
            listener.clear()?;
        }
        Ok(())
    }

    /// Stage 1 of the two-stage training protocol: run `begin_update`, publish `(batch_id, outputs)`
    /// to every connected [`ListenerChannel`], and return `(outputs, inner_backprop)` (`DQ-190`).
    pub fn begin_publish_batch(
        &self,
        docs: &[Doc],
        seed: u64,
    ) -> Result<(Vec<Floats2d>, Backprop)> {
        self.core.require_initialized()?;
        let ctx = ModelContext::new(self.core.ops(), docs, true).with_seed(seed);
        let (out_val, inner_bp) = self
            .core
            .model()
            .begin_update(ThincValue::DocsInput, &ctx)?;
        let outputs = out_val.into_floats2d_list()?;
        let batch_id = compute_batch_id(docs);
        for listener in &self.listeners {
            listener.receive(batch_id, outputs.clone())?;
        }
        Ok((outputs, inner_bp))
    }

    /// Stage 2 of the two-stage training protocol: collect accumulated downstream listener
    /// gradients, compute upstream loss `sum_l sum_i (d_tokvec_{l,i}^2)`, backpropagate through
    /// `inner_bp`, and clear all listener caches (`DQ-190`).
    ///
    /// Returns `Ok(None)` without mutating gradients when no listener contributed gradients.
    pub fn finish_collect_batch(
        &mut self,
        inner_bp: Backprop,
        shapes: &[[usize; 2]],
    ) -> Result<Option<f64>> {
        let mut total: Vec<Floats2d> = Vec::with_capacity(shapes.len());
        for &[r, c] in shapes {
            total.push(Floats2d::zeros(r, c)?);
        }

        let mut any_grad = false;
        let mut loss_sq_sum = 0.0_f64;

        for listener in &self.listeners {
            if let Some(d_listener) = listener.take_grad()? {
                if d_listener.len() != total.len() {
                    self.clear_listener_caches()?;
                    return Err(SpacyError::Tensor(format!(
                        "Tok2Vec listener gradient batch length mismatch: expected {}, got {}",
                        total.len(),
                        d_listener.len()
                    )));
                }
                any_grad = true;
                for (dst, src) in total.iter_mut().zip(d_listener.iter()) {
                    if dst.shape() != src.shape() {
                        self.clear_listener_caches()?;
                        return Err(SpacyError::Tensor(format!(
                            "Tok2Vec listener gradient shape mismatch: expected {:?}, got {:?}",
                            dst.shape(),
                            src.shape()
                        )));
                    }
                    let src_slice = src.as_slice()?;
                    let dst_slice = dst.as_mut_slice()?;
                    for (a, &b) in dst_slice.iter_mut().zip(src_slice.iter()) {
                        if !b.is_finite() {
                            self.clear_listener_caches()?;
                            return Err(SpacyError::Tensor(format!(
                                "Tok2Vec received non-finite listener gradient {b}"
                            )));
                        }
                        *a += b;
                        let bf = f64::from(b);
                        loss_sq_sum += bf * bf;
                    }
                }
            }
        }

        self.clear_listener_caches()?;
        if !any_grad {
            return Ok(None);
        }

        let ops = self.core.ops_arc();
        let _d_input = inner_bp.apply(
            ThincValue::Floats2dList(total),
            self.core.model_mut(),
            ops.as_ref(),
        )?;
        Ok(Some(loss_sq_sum))
    }

    /// Run lock-free forward inference over `docs`, returning one `(doc.len(), width)` matrix per doc.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Floats2d>> {
        self.core.require_initialized()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let out = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
        out.into_floats2d_list()
    }

    /// Write predicted contextual token tensors onto each `Doc::tensor` (`DQ-133`).
    ///
    /// Empty documents receive a `(0, width)` tensor; row count mismatches fail with [`SpacyError::Tensor`].
    pub fn set_annotations(&self, docs: &mut [Doc], tokvecs: &[Floats2d]) -> Result<()> {
        if docs.len() != tokvecs.len() {
            return Err(SpacyError::Tensor(format!(
                "Tok2Vec.set_annotations batch length mismatch: {} docs vs {} tensors",
                docs.len(),
                tokvecs.len()
            )));
        }
        let default_width = self.core.model().maybe_get_dim("nO").unwrap_or(0);
        for (doc, tv) in docs.iter_mut().zip(tokvecs.iter()) {
            if doc.is_empty() {
                let width = if tv.ncols() > 0 {
                    tv.ncols()
                } else {
                    default_width
                };
                doc.set_tensor(Floats2d::zeros(0, width)?)?;
            } else {
                if tv.nrows() != doc.len() {
                    return Err(SpacyError::Tensor(format!(
                        "Tok2Vec output row count {} does not match document length {}",
                        tv.nrows(),
                        doc.len()
                    )));
                }
                doc.set_tensor(tv.clone())?;
            }
        }
        Ok(())
    }

    /// Run a training forward pass (`begin_update`), broadcasting outputs to all connected
    /// [`ListenerChannel`]s and returning a [`Backprop`] that aggregates listener gradients (`DQ-133`).
    pub fn begin_update_batch(&self, docs: &[Doc], seed: u64) -> Result<(Vec<Floats2d>, Backprop)> {
        self.core.require_initialized()?;
        let ctx = ModelContext::new(self.core.ops(), docs, true).with_seed(seed);
        let (out_val, inner_bp) = self
            .core
            .model()
            .begin_update(ThincValue::DocsInput, &ctx)?;
        let outputs = out_val.into_floats2d_list()?;
        let batch_id = compute_batch_id(docs);
        for listener in &self.listeners {
            listener.receive(batch_id, outputs.clone())?;
        }

        let listeners = self.listeners.clone();
        let shapes: Vec<[usize; 2]> = outputs.iter().map(Floats2d::shape).collect();
        let bp = Backprop::new(move |d_y: ThincValue, model: &mut Model, ops: &dyn Ops| {
            let mut total: Vec<Floats2d> = match d_y {
                ThincValue::Floats2dList(list) => list,
                ThincValue::DocsInput => {
                    let mut zeros = Vec::with_capacity(shapes.len());
                    for &[r, c] in &shapes {
                        zeros.push(Floats2d::zeros(r, c)?);
                    }
                    zeros
                }
                other => {
                    return Err(SpacyError::Tensor(format!(
                        "Tok2Vec backprop expected Floats2dList or DocsInput, got {}",
                        other.kind_name()
                    )));
                }
            };

            for listener in &listeners {
                if let Some(d_listener) = listener.take_grad()? {
                    if d_listener.len() != total.len() {
                        return Err(SpacyError::Tensor(format!(
                            "Tok2Vec listener gradient batch length mismatch: expected {}, got {}",
                            total.len(),
                            d_listener.len()
                        )));
                    }
                    for (dst, src) in total.iter_mut().zip(d_listener.iter()) {
                        if dst.shape() != src.shape() {
                            return Err(SpacyError::Tensor(format!(
                                "Tok2Vec listener gradient shape mismatch: expected {:?}, got {:?}",
                                dst.shape(),
                                src.shape()
                            )));
                        }
                        for (a, &b) in dst.as_mut_slice()?.iter_mut().zip(src.as_slice()?.iter()) {
                            *a += b;
                        }
                    }
                }
            }
            inner_bp.apply(ThincValue::Floats2dList(total), model, ops)
        });
        Ok((outputs, bp))
    }
}

impl Pipe for Tok2Vec {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let tokvecs = self.predict(docs)?;
        self.set_annotations(docs, &tokvecs)
    }

    fn is_trainable(&self) -> bool {
        true
    }

    fn cfg(&self) -> Option<ConfigSection> {
        Some(self.core.cfg().clone())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.core.to_bytes_with_extras(exclude, Vec::new())
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.core.from_bytes_with_extras(bytes, exclude, Vec::new())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk_with_extras(path, exclude, Vec::new())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.from_disk_with_extras(path, exclude, Vec::new())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl TrainablePipe for Tok2Vec {
    fn model(&self) -> &Model {
        self.core.model()
    }

    fn model_mut(&mut self) -> &mut Model {
        self.core.model_mut()
    }

    fn ops(&self) -> &dyn Ops {
        self.core.ops()
    }

    fn set_ops(&mut self, ops: Arc<dyn Ops>) {
        self.core.set_ops(ops);
    }

    fn add_label(&mut self, _label: &str) -> Result<usize> {
        Err(SpacyError::domain(
            "E922",
            "Tok2Vec does not support adding labels.",
        ))
    }

    fn is_resizable(&self) -> bool {
        false
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        self.core.initialize_model(seed)
    }
}

/// Default [`FactoryMeta`] for `"tok2vec"` (`assigns = ["doc.tensor"]`).
#[must_use]
pub fn tok2vec_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    model_sec.insert("width", ConfigValue::Int(96));
    model_sec.insert("depth", ConfigValue::Int(4));
    model_sec.insert("embed_size", ConfigValue::Int(2000));
    model_sec.insert("window_size", ConfigValue::Int(1));
    model_sec.insert("maxout_pieces", ConfigValue::Int(3));
    model_sec.insert("subword_features", ConfigValue::Bool(true));
    model_sec.insert("pretrained_vectors", ConfigValue::Bool(false));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    FactoryMeta::new("tok2vec")
        .with_assigns(["doc.tensor"])
        .with_default_config(default_cfg)
}

/// Register the `"tok2vec"` neural factory into `registry`.
pub fn register_tok2vec_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = tok2vec_factory_meta();
    registry.register_factory("tok2vec", meta, |ctx: &FactoryContext<'_>| {
        let model = resolve_component_model(ctx, || {
            build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)
        })?;
        Ok(Box::new(Tok2Vec::new(
            Arc::clone(ctx.vocab()),
            model,
            ctx.name(),
            ConfigSection::new(),
        )))
    })
}

/// Extract the underlying [`Model`] from any built-in neural [`Pipe`] component.
fn pipe_model_ref(pipe: &dyn Pipe) -> Option<&Model> {
    let any = pipe.as_any();
    if let Some(p) = any.downcast_ref::<Tagger>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Morphologizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Senter>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<TextCategorizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<SpanCategorizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EditTreeLemmatizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<DependencyParser>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityRecognizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityLinker>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Tok2Vec>() {
        return Some(p.model());
    }
    None
}

/// Replace the [`Ops`] backend on every built-in [`TrainablePipe`] inside `nlp`, returning the
/// number of updated components (`DQ-171`).
///
/// Updates all 10 built-in neural component types (`Tok2Vec`, `Tagger`, `Morphologizer`, `Senter`,
/// `TextCategorizer`, `SpanCategorizer`, `EditTreeLemmatizer`, `DependencyParser`,
/// `EntityRecognizer`, `EntityLinker`), including currently disabled components. Returns `0`
/// without error for rule-only pipelines.
pub fn set_pipeline_ops(nlp: &mut Language, ops: Arc<dyn Ops>) -> usize {
    set_pipeline_ops_with(nlp, ops, |_, _| false)
}

/// Replace the [`Ops`] backend on every built-in [`TrainablePipe`] inside `nlp` as well as any
/// external component handled by `extra_set_ops`, returning the number of updated components
/// (`DQ-171`, `DQ-263`).
pub fn set_pipeline_ops_with<F>(
    nlp: &mut Language,
    ops: Arc<dyn Ops>,
    mut extra_set_ops: F,
) -> usize
where
    F: FnMut(&mut dyn Pipe, Arc<dyn Ops>) -> bool,
{
    // DD:DQ-263 — Provide additive set_pipeline_ops_with hook for external satellite TrainablePipe components.
    let comp_names: Vec<String> = nlp
        .component_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut updated = 0usize;
    for comp_name in comp_names {
        let Ok(pipe) = nlp.get_pipe_mut(&comp_name) else {
            continue;
        };
        let any = pipe.as_any_mut();
        if let Some(p) = any.downcast_mut::<Tok2Vec>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<Tagger>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<Morphologizer>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<Senter>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<TextCategorizer>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<DependencyParser>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if let Some(p) = any.downcast_mut::<EntityLinker>() {
            p.set_ops(Arc::clone(&ops));
            updated += 1;
        } else if extra_set_ops(pipe, Arc::clone(&ops)) {
            updated += 1;
        }
    }
    updated
}

/// Connect all downstream `Tok2VecListener` channels inside `nlp` to their matching upstream
/// `Tok2Vec` component(s) (`DQ-134`).
///
/// - Clears stale listener registrations on every `Tok2Vec` component first.
/// - Matches `upstream_name == "*"` to the nearest preceding `Tok2Vec` component in pipeline order.
/// - Matches explicit `upstream_name` to the named `Tok2Vec` component.
/// - Returns [`SpacyError::Domain`] (`E954`) if a listener references a missing or non-`Tok2Vec` upstream.
pub fn connect_tok2vec_listeners(nlp: &mut Language) -> Result<()> {
    connect_tok2vec_listeners_with(nlp, |_| None)
}

/// Connect all downstream `Tok2VecListener` channels inside `nlp` — including listeners owned by
/// external components resolved via `extra_model_ref` — to their matching upstream `Tok2Vec`
/// component(s) (`DQ-134`, `DQ-263`).
pub fn connect_tok2vec_listeners_with<F>(nlp: &mut Language, mut extra_model_ref: F) -> Result<()>
where
    F: for<'p> FnMut(&'p dyn Pipe) -> Option<&'p Model>,
{
    // DD:DQ-263 — Provide additive connect_tok2vec_listeners_with hook for external satellite TrainablePipe components.
    let pipe_names: Vec<String> = nlp.pipe_names().into_iter().map(str::to_string).collect();

    // Record upstream Tok2Vec component names & positions, plus downstream listeners.
    let mut tok2vec_positions: Vec<(usize, String)> = Vec::new();
    let mut listener_bindings: Vec<(usize, String, String, ListenerChannel)> = Vec::new();

    for (idx, comp_name) in pipe_names.iter().enumerate() {
        let pipe = nlp.get_pipe(comp_name)?;
        if pipe.as_any().downcast_ref::<Tok2Vec>().is_some() {
            tok2vec_positions.push((idx, comp_name.clone()));
        }
        if let Some(model) = pipe_model_ref(pipe).or_else(|| extra_model_ref(pipe)) {
            for (upstream_name, channel) in find_listeners(model) {
                listener_bindings.push((idx, comp_name.clone(), upstream_name, channel));
            }
        }
    }

    // Clear existing listeners on every Tok2Vec component.
    for (_, t2v_name) in &tok2vec_positions {
        let pipe = nlp.get_pipe_mut(t2v_name)?;
        if let Some(t2v) = pipe.as_any_mut().downcast_mut::<Tok2Vec>() {
            t2v.clear_listeners();
        }
    }

    // Resolve and wire each listener.
    for (comp_idx, comp_name, upstream_name, channel) in listener_bindings {
        let target_t2v_name = if upstream_name == "*" {
            tok2vec_positions
                .iter()
                .rev()
                .find(|(t_idx, _)| *t_idx < comp_idx)
                .map(|(_, name)| name.clone())
                .ok_or_else(|| {
                    SpacyError::domain(
                        "E954",
                        format!(
                            "Component '{comp_name}' has a Tok2VecListener (upstream='*'), but no preceding Tok2Vec component exists in the pipeline."
                        ),
                    )
                })?
        } else {
            let found = tok2vec_positions
                .iter()
                .find(|(_, name)| name == &upstream_name)
                .map(|(_, name)| name.clone());
            found.ok_or_else(|| {
                SpacyError::domain(
                    "E954",
                    format!(
                        "Component '{comp_name}' has a Tok2VecListener targeting upstream '{upstream_name}', which does not exist or is not a Tok2Vec component."
                    ),
                )
            })?
        };

        channel.set_connected(true)?;
        let pipe = nlp.get_pipe_mut(&target_t2v_name)?;
        if let Some(t2v) = pipe.as_any_mut().downcast_mut::<Tok2Vec>() {
            t2v.add_listener(channel);
        }
    }

    Ok(())
}
