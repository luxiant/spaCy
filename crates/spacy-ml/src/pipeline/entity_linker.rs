//! `EntityLinker` neural entity-linking pipeline component (`"entity_linker"`)
//! backed by [`spacy_rules::kb::KnowledgeBase`] and [`crate::models::entity_linker`]
//! (`DQ-153`, `DQ-154`, `DQ-155`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span::Span;
use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, ensure_path, from_bytes_map, from_disk_dir,
    to_bytes_map, to_disk_dir,
};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_rules::kb::{InMemoryLookupKB, KnowledgeBase};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{
    CandidateGenerator, KbFactory, build_hash_embed_cnn_tok2vec, build_nel_encoder_v2,
    builtin_registry_hub, resolve_candidate_generator_from_section,
    resolve_kb_factory_from_section, set_nel_n_sents,
};
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, cfg_opt_f32, cfg_opt_usize,
    cfg_section_from_json_bytes, cfg_section_to_json_bytes, resolve_component_model,
};
use crate::thinc::model::{Backprop, Model, ModelContext, ThincValue};

// DD:DQ-153 — Implement EntityLinker ("entity_linker") composing TrainablePipeCore with owned KnowledgeBase, lock-free &self inference, and strict validation.
// DD:DQ-154 — Support CandidateGenerator built-in/Custom serialization boundary, deterministic prior/context scoring, threshold, NIL, and E030 sentence-boundary checks.
// DD:DQ-155 — Provide 4-entry (cfg/vocab/model/kb) exclude-filtered serialization delegating to KnowledgeBase without modifying spacy-rules.

/// Standard spaCy identifier denoting a non-linked entity mention (`EntityLinker.NIL`).
pub const ENTITY_LINKER_NIL: &str = "NIL";

/// Configuration options for constructing an [`EntityLinker`] (`DQ-153`).
#[derive(Debug, Clone)]
pub struct EntityLinkerOptions {
    /// NER labels that automatically receive `"NIL"` without candidate lookup.
    pub labels_discard: Vec<String>,
    /// Number of neighbouring sentences on each side included in context encoding (`0` = same sentence).
    pub n_sents: usize,
    /// Whether to include prior probabilities from the KB.
    pub incl_prior: bool,
    /// Whether to include neural context cosine similarity against KB entity vectors.
    pub incl_context: bool,
    /// Dimensionality of entity vectors in the KB (default `64`).
    pub entity_vector_length: usize,
    /// Candidate generator strategy (default [`CandidateGenerator::Default`]).
    pub candidate_generator: CandidateGenerator,
    /// Whether to overwrite existing non-zero `token.ent_kb_id` values (default `true`).
    pub overwrite: bool,
    /// Whether gold entities should be used during evaluation/training (default `true`).
    pub use_gold_ents: bool,
    /// Number of mentions per candidate generation batch (`>= 1`, default `1`).
    pub candidates_batch_size: usize,
    /// Optional confidence threshold in `[0.0, 1.0]` (`None` disables thresholding).
    pub threshold: Option<f32>,
}

impl Default for EntityLinkerOptions {
    fn default() -> Self {
        Self {
            labels_discard: Vec::new(),
            n_sents: 0,
            incl_prior: true,
            incl_context: true,
            entity_vector_length: 64,
            candidate_generator: CandidateGenerator::Default,
            overwrite: true,
            use_gold_ents: true,
            candidates_batch_size: 1,
            threshold: None,
        }
    }
}

/// Neural entity-linking pipeline component (`"entity_linker"`) (`DQ-153`~`DQ-155`).
pub struct EntityLinker {
    core: TrainablePipeCore,
    kb: Option<Box<dyn KnowledgeBase>>,
    candidate_generator: CandidateGenerator,
    labels_discard: BTreeSet<String>,
    n_sents: usize,
    incl_prior: bool,
    incl_context: bool,
    entity_vector_length: usize,
    overwrite: bool,
    use_gold_ents: bool,
    candidates_batch_size: usize,
    threshold: Option<f32>,
}

impl std::fmt::Debug for EntityLinker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EntityLinker")
            .field("name", &self.core.name())
            .field("has_kb", &self.kb.is_some())
            .field("candidate_generator", &self.candidate_generator)
            .field("n_sents", &self.n_sents)
            .field("incl_prior", &self.incl_prior)
            .field("incl_context", &self.incl_context)
            .field("entity_vector_length", &self.entity_vector_length)
            .field("threshold", &self.threshold)
            .finish()
    }
}

impl EntityLinker {
    /// Construct a new [`EntityLinker`], validating `threshold` (`E1043`) and
    /// `candidates_batch_size` (`E1044`).
    pub fn new(
        vocab: Arc<Vocab>,
        mut model: Model,
        name: impl Into<String>,
        kb: Option<Box<dyn KnowledgeBase>>,
        options: EntityLinkerOptions,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        validate_threshold(options.threshold)?;
        validate_candidates_batch_size(options.candidates_batch_size)?;

        set_nel_n_sents(&mut model, options.n_sents);
        let labels_discard: BTreeSet<String> = options.labels_discard.into_iter().collect();
        let entity_vector_length = match &kb {
            Some(existing) => existing.entity_vector_length(),
            None => options.entity_vector_length,
        };

        sync_el_cfg(
            &mut cfg,
            options.overwrite,
            &labels_discard,
            options.n_sents,
            options.incl_prior,
            options.incl_context,
            entity_vector_length,
            options.use_gold_ents,
            options.candidates_batch_size,
            options.threshold,
        );

        let linker = Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            kb,
            candidate_generator: options.candidate_generator,
            labels_discard,
            n_sents: options.n_sents,
            incl_prior: options.incl_prior,
            incl_context: options.incl_context,
            entity_vector_length,
            overwrite: options.overwrite,
            use_gold_ents: options.use_gold_ents,
            candidates_batch_size: options.candidates_batch_size,
            threshold: options.threshold,
        };
        linker.validate_kb_model_dim()?;
        Ok(linker)
    }

    /// Replace the [`Ops`] backend using builder style.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.core = self.core.with_ops(ops);
        self
    }

    /// Borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core(&self) -> &TrainablePipeCore {
        // DD:DQ-190 — Expose EntityLinker core, config accessors, and differentiable context encoding for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return whether gold entities should be used during training/evaluation (`DQ-190`).
    #[must_use]
    pub const fn use_gold_ents(&self) -> bool {
        self.use_gold_ents
    }

    /// Return whether existing `token.ent_kb_id` values are overwritten (`DQ-190`).
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Return the configured entity vector length (`DQ-190`).
    #[must_use]
    pub const fn entity_vector_length(&self) -> usize {
        self.entity_vector_length
    }

    /// Return the configured candidate batch size (`DQ-190`).
    #[must_use]
    pub const fn candidates_batch_size(&self) -> usize {
        self.candidates_batch_size
    }

    /// Borrow the owned [`KnowledgeBase`], if configured.
    #[must_use]
    pub fn kb(&self) -> Option<&dyn KnowledgeBase> {
        self.kb.as_deref()
    }

    /// Mutably borrow the owned [`KnowledgeBase`], if configured.
    #[must_use]
    pub fn kb_mut(&mut self) -> Option<&mut (dyn KnowledgeBase + 'static)> {
        self.kb.as_deref_mut()
    }

    /// Replace the owned [`KnowledgeBase`] and validate dimensionality against the neural model.
    pub fn set_kb(&mut self, kb: Box<dyn KnowledgeBase>) -> Result<()> {
        let kb_dim = kb.entity_vector_length();
        if let Some(model_no) = nel_model_output_dim(self.core.model())
            && model_no != kb_dim
        {
            return Err(SpacyError::Tensor(format!(
                "EntityLinker '{}' KB entity_vector_length ({kb_dim}) does not match model output dimension nO ({model_no})",
                self.core.name()
            )));
        }
        self.entity_vector_length = kb_dim;
        self.kb = Some(kb);
        self.core.cfg_mut().insert(
            "entity_vector_length",
            ConfigValue::Int(self.entity_vector_length as i64),
        );
        Ok(())
    }

    /// Clear the owned [`KnowledgeBase`] (primarily for testing uninitialized-KB validation).
    pub fn clear_kb(&mut self) {
        self.kb = None;
    }

    /// Borrow the active [`CandidateGenerator`].
    #[must_use]
    pub fn candidate_generator(&self) -> &CandidateGenerator {
        &self.candidate_generator
    }

    /// Replace the active [`CandidateGenerator`].
    pub fn set_candidate_generator(&mut self, generator: CandidateGenerator) {
        self.candidate_generator = generator;
    }

    /// Return the configured `n_sents` context window radius.
    #[must_use]
    pub const fn n_sents(&self) -> usize {
        self.n_sents
    }

    /// Update `n_sents` on both the pipe and any embedded `span_maker` model node.
    pub fn set_n_sents(&mut self, n_sents: usize) {
        self.n_sents = n_sents;
        set_nel_n_sents(self.core.model_mut(), n_sents);
        self.core
            .cfg_mut()
            .insert("n_sents", ConfigValue::Int(n_sents as i64));
    }

    /// Return whether prior probabilities are included in candidate scoring.
    #[must_use]
    pub const fn incl_prior(&self) -> bool {
        self.incl_prior
    }

    /// Return whether neural context similarity is included in candidate scoring.
    #[must_use]
    pub const fn incl_context(&self) -> bool {
        self.incl_context
    }

    /// Return the configured `threshold`, if any.
    #[must_use]
    pub const fn threshold(&self) -> Option<f32> {
        self.threshold
    }

    /// Update `threshold` (`E1043` if outside `[0.0, 1.0]` or non-finite).
    pub fn set_threshold(&mut self, threshold: Option<f32>) -> Result<()> {
        validate_threshold(threshold)?;
        self.threshold = threshold;
        let val = match threshold {
            Some(t) => ConfigValue::Float(f64::from(t)),
            None => ConfigValue::Null,
        };
        self.core.cfg_mut().insert("threshold", val);
        Ok(())
    }

    /// Return the configured `labels_discard` set.
    #[must_use]
    pub fn labels_discard(&self) -> &BTreeSet<String> {
        &self.labels_discard
    }

    /// Validate that `self.kb` is set (`E1018`), non-empty (`E139`), and dimension-compatible.
    pub fn validate_kb(&self) -> Result<&dyn KnowledgeBase> {
        let kb = self.kb.as_deref().ok_or_else(|| {
            SpacyError::domain(
                "E1018",
                format!(
                    "Knowledge base for component '{}' is not set; call set_kb or load a serialized KB before inference.",
                    self.core.name()
                ),
            )
        })?;
        if let Some(mem_kb) = kb.as_any().downcast_ref::<InMemoryLookupKB>()
            && mem_kb.is_empty()
        {
            return Err(SpacyError::domain(
                "E139",
                format!(
                    "Knowledge base for component '{}' is empty; populate entities before inference.",
                    self.core.name()
                ),
            ));
        }
        self.validate_kb_model_dim()?;
        Ok(kb)
    }

    fn validate_kb_model_dim(&self) -> Result<()> {
        if let Some(kb) = self.kb.as_deref()
            && let Some(model_no) = nel_model_output_dim(self.core.model())
            && model_no != kb.entity_vector_length()
        {
            return Err(SpacyError::Tensor(format!(
                "EntityLinker '{}' KB entity_vector_length ({}) does not match model output dimension nO ({model_no})",
                self.core.name(),
                kb.entity_vector_length()
            )));
        }
        Ok(())
    }

    /// Predict KB entity identifiers (or `"NIL"`) for every entity across `docs` (`DQ-153`, `DQ-154`).
    ///
    /// Executes lock-free with `&self` (`Send + Sync`), deterministic tie-breaking (first maximum
    /// retained without `random.shuffle`), zero-norm cosine safety (`0.0`), `score = prior + sim - prior * sim`,
    /// and `best_score >= threshold` acceptance.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<String>> {
        let kb = self.validate_kb()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let total_ents: usize = docs.iter().map(|d| d.ents().len()).sum();
        if self.incl_context {
            for doc in docs {
                if !doc.is_empty() {
                    let _sents = doc.sents()?;
                }
            }
        }
        if total_ents == 0 {
            return Ok(Vec::new());
        }

        let context_encodings: Option<Floats2d> = if self.incl_context {
            self.core.require_initialized()?;
            let kb_dim = kb.entity_vector_length();
            let enc = self.encode_entity_contexts(docs, total_ents)?;
            if enc.nrows() != total_ents || enc.ncols() != kb_dim {
                return Err(SpacyError::Tensor(format!(
                    "EntityLinker '{}' context encoding shape {:?} does not match ({total_ents}, {kb_dim})",
                    self.core.name(),
                    enc.shape()
                )));
            }
            Some(enc)
        } else {
            None
        };

        let mut final_kb_ids = Vec::with_capacity(total_ents);
        let mut global_ent_cursor = 0usize;

        for doc in docs {
            if doc.is_empty() {
                continue;
            }
            let ents = doc.ents();
            if ents.is_empty() {
                continue;
            }

            for ent_chunk in ents.chunks(self.candidates_batch_size) {
                let mut valid_spans: Vec<Span<'_>> = Vec::new();
                let mut is_discarded: Vec<bool> = Vec::with_capacity(ent_chunk.len());

                for &ent in ent_chunk {
                    let lbl = ent.label_()?;
                    let discard = self.labels_discard.contains(lbl.as_ref());
                    is_discarded.push(discard);
                    if !discard {
                        valid_spans.push(ent);
                    }
                }

                let batch_candidates = self.candidate_generator.generate_for_spans(
                    kb,
                    doc,
                    &valid_spans,
                    self.candidates_batch_size,
                )?;
                if batch_candidates.len() != valid_spans.len() {
                    return Err(SpacyError::domain(
                        "E148",
                        format!(
                            "Candidate generator returned {} lists for {} mentions.",
                            batch_candidates.len(),
                            valid_spans.len()
                        ),
                    ));
                }

                let mut valid_cursor = 0usize;
                for &discard in &is_discarded {
                    let ent_row_idx = global_ent_cursor;
                    global_ent_cursor += 1;

                    if discard {
                        final_kb_ids.push(String::from(ENTITY_LINKER_NIL));
                        continue;
                    }

                    let candidates = &batch_candidates[valid_cursor];
                    valid_cursor += 1;

                    if candidates.is_empty() {
                        final_kb_ids.push(String::from(ENTITY_LINKER_NIL));
                        continue;
                    }
                    if candidates.len() == 1 && self.threshold.is_none() {
                        final_kb_ids.push(candidates[0].entity_()?.to_string());
                        continue;
                    }

                    let ctx_row = match &context_encodings {
                        Some(enc) => Some(enc.row(ent_row_idx).ok_or_else(|| {
                            SpacyError::Internal(String::from(
                                "EntityLinker context encoding row out of bounds",
                            ))
                        })?),
                        None => None,
                    };

                    let mut best_idx: Option<usize> = None;
                    let mut best_score = f64::NEG_INFINITY;

                    for (c_idx, cand) in candidates.iter().enumerate() {
                        let prior = if self.incl_prior {
                            f64::from(cand.prior_prob())
                        } else {
                            0.0_f64
                        };
                        let score = if let Some(ctx_vec) = ctx_row {
                            let ent_vec = cand.entity_vector()?;
                            if ent_vec.len() != ctx_vec.len() {
                                return Err(SpacyError::Tensor(format!(
                                    "EntityLinker '{}' candidate vector length {} does not match context width {}",
                                    self.core.name(),
                                    ent_vec.len(),
                                    ctx_vec.len()
                                )));
                            }
                            let sim = self.core.ops().cosine_similarity(&ent_vec, ctx_vec)?;
                            prior + sim - (prior * sim)
                        } else {
                            prior
                        };
                        if score.is_nan() {
                            return Err(SpacyError::Tensor(format!(
                                "EntityLinker '{}' produced NaN score for candidate index {c_idx}",
                                self.core.name()
                            )));
                        }
                        if best_idx.is_none() || score > best_score {
                            best_score = score;
                            best_idx = Some(c_idx);
                        }
                    }

                    let chosen = match best_idx {
                        Some(idx) => {
                            let passes = match self.threshold {
                                None => true,
                                Some(t) => best_score >= f64::from(t),
                            };
                            if passes {
                                candidates[idx].entity_()?.to_string()
                            } else {
                                String::from(ENTITY_LINKER_NIL)
                            }
                        }
                        None => String::from(ENTITY_LINKER_NIL),
                    };
                    final_kb_ids.push(chosen);
                }
            }
        }

        if final_kb_ids.len() != total_ents {
            return Err(SpacyError::domain(
                "E148",
                format!(
                    "EntityLinker produced {} KB IDs for {} entities.",
                    final_kb_ids.len(),
                    total_ents
                ),
            ));
        }
        Ok(final_kb_ids)
    }

    /// Run a differentiable training forward pass encoding entity contexts across `docs`,
    /// supporting both `EntityLinker.v2` (`include_span_maker = true`) and legacy `v1` (`DQ-190`).
    pub fn encode_entity_contexts_begin_update(
        &self,
        docs: &[Doc],
        seed: u64,
    ) -> Result<(Floats2d, Backprop)> {
        let model = self.core.model();
        let include_span_maker = model.get_attr_bool("include_span_maker").unwrap_or(false);
        if include_span_maker {
            let ctx = ModelContext::new(self.core.ops(), docs, true).with_seed(seed);
            let (out_val, bp) = model.begin_update(ThincValue::DocsInput, &ctx)?;
            Ok((out_val.into_floats2d()?, bp))
        } else {
            let mut sub_docs: Vec<Doc> = Vec::new();
            for doc in docs {
                if doc.is_empty() {
                    continue;
                }
                let sents = doc.sents()?;
                let sent_bounds: Vec<(usize, usize)> =
                    sents.iter().map(|s| (s.start(), s.end())).collect();
                for ent in doc.ents() {
                    let sent_idx = sent_bounds
                        .iter()
                        .position(|&(s, e)| ent.start() >= s && ent.start() < e)
                        .ok_or_else(|| {
                            SpacyError::domain(
                                "E030",
                                "Sentence boundaries do not cover entity mention.",
                            )
                        })?;
                    let start_sent = sent_idx.saturating_sub(self.n_sents);
                    let end_sent = (sent_idx + self.n_sents).min(sent_bounds.len() - 1);
                    let start_tok = sent_bounds[start_sent].0;
                    let end_tok = sent_bounds[end_sent].1;

                    let words: Vec<String> = (start_tok..end_tok)
                        .filter_map(|i| doc.get(i).map(|t| t.text().to_string()))
                        .collect();
                    let spaces: Vec<bool> = (start_tok..end_tok)
                        .filter_map(|i| doc.get(i).map(|t| !t.whitespace_().is_empty()))
                        .collect();
                    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
                    let sub_doc =
                        Doc::from_words(Arc::clone(doc.vocab()), &word_refs, Some(&spaces))?;
                    sub_docs.push(sub_doc);
                }
            }
            if sub_docs.is_empty() {
                return Ok((
                    Floats2d::zeros(0, self.entity_vector_length)?,
                    Backprop::empty_docs(),
                ));
            }
            let ctx = ModelContext::new(self.core.ops(), &sub_docs, true).with_seed(seed);
            let (out_val, bp) = model.begin_update(ThincValue::DocsInput, &ctx)?;
            Ok((out_val.into_floats2d()?, bp))
        }
    }

    fn encode_entity_contexts(&self, docs: &[Doc], total_ents: usize) -> Result<Floats2d> {
        let model = self.core.model();
        let include_span_maker = model.get_attr_bool("include_span_maker").unwrap_or(false);
        if include_span_maker {
            let ctx = ModelContext::new(self.core.ops(), docs, false);
            model.predict(ThincValue::DocsInput, &ctx)?.into_floats2d()
        } else {
            // Legacy EntityLinker.v1 encodes one sliced context Doc per mention.
            let mut rows: Vec<f32> = Vec::new();
            let mut width: Option<usize> = None;
            for doc in docs {
                if doc.is_empty() {
                    continue;
                }
                let sents = doc.sents()?;
                let sent_bounds: Vec<(usize, usize)> =
                    sents.iter().map(|s| (s.start(), s.end())).collect();
                for ent in doc.ents() {
                    let sent_idx = sent_bounds
                        .iter()
                        .position(|&(s, e)| ent.start() >= s && ent.start() < e)
                        .ok_or_else(|| {
                            SpacyError::domain(
                                "E030",
                                "Sentence boundaries do not cover entity mention.",
                            )
                        })?;
                    let start_sent = sent_idx.saturating_sub(self.n_sents);
                    let end_sent = (sent_idx + self.n_sents).min(sent_bounds.len() - 1);
                    let start_tok = sent_bounds[start_sent].0;
                    let end_tok = sent_bounds[end_sent].1;

                    let words: Vec<String> = (start_tok..end_tok)
                        .filter_map(|i| doc.get(i).map(|t| t.text().to_string()))
                        .collect();
                    let spaces: Vec<bool> = (start_tok..end_tok)
                        .filter_map(|i| doc.get(i).map(|t| !t.whitespace_().is_empty()))
                        .collect();
                    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
                    let sub_doc =
                        Doc::from_words(Arc::clone(doc.vocab()), &word_refs, Some(&spaces))?;
                    let single = [sub_doc];
                    let ctx = ModelContext::new(self.core.ops(), &single, false);
                    let mat = model
                        .predict(ThincValue::DocsInput, &ctx)?
                        .into_floats2d()?;
                    if mat.nrows() != 1 {
                        return Err(SpacyError::Tensor(format!(
                            "EntityLinker.v1 expected 1 context row per mention, got {}",
                            mat.nrows()
                        )));
                    }
                    let w = mat.ncols();
                    if let Some(prev_w) = width {
                        if prev_w != w {
                            return Err(SpacyError::Tensor(format!(
                                "EntityLinker.v1 inconsistent context width {w} vs {prev_w}"
                            )));
                        }
                    } else {
                        width = Some(w);
                    }
                    rows.extend_from_slice(mat.as_slice()?);
                }
            }
            let ncols = width.unwrap_or(self.entity_vector_length);
            Floats2d::from_vec(total_ents, ncols, rows)
        }
    }

    /// Write predicted KB IDs onto entity tokens in `docs`, validating count (`E148`) and
    /// respecting `self.overwrite` (`DQ-154`).
    pub fn set_annotations(&self, docs: &mut [Doc], kb_ids: &[String]) -> Result<()> {
        let total_ents: usize = docs.iter().map(|d| d.ents().len()).sum();
        if total_ents != kb_ids.len() {
            return Err(SpacyError::domain(
                "E148",
                format!(
                    "EntityLinker.set_annotations received {} KB IDs for {} entities.",
                    kb_ids.len(),
                    total_ents
                ),
            ));
        }

        let mut cursor = 0usize;
        for doc in docs.iter_mut() {
            let ent_ranges: Vec<(usize, usize)> = doc
                .ents()
                .into_iter()
                .map(|s| (s.start(), s.end()))
                .collect();
            for (start, end) in ent_ranges {
                let kb_id_str = &kb_ids[cursor];
                cursor += 1;
                let kb_hash = doc.vocab().strings().add(kb_id_str)?;
                for i in start..end {
                    let should_write =
                        self.overwrite || doc.get(i).is_some_and(|t| t.ent_kb_id() == 0);
                    if should_write && let Some(mut tm) = doc.token_mut(i) {
                        tm.set_ent_kb_id(kb_hash);
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_restored_cfg(&mut self, restored: ConfigSection) -> Result<()> {
        let overwrite = cfg_opt_bool(&restored, "overwrite", self.overwrite)?;
        let incl_prior = cfg_opt_bool(&restored, "incl_prior", self.incl_prior)?;
        let incl_context = cfg_opt_bool(&restored, "incl_context", self.incl_context)?;
        let use_gold_ents = cfg_opt_bool(&restored, "use_gold_ents", self.use_gold_ents)?;
        let n_sents =
            cfg_opt_usize(&restored, "n_sents", Some(self.n_sents))?.unwrap_or(self.n_sents);
        let entity_vector_length = cfg_opt_usize(
            &restored,
            "entity_vector_length",
            Some(self.entity_vector_length),
        )?
        .unwrap_or(self.entity_vector_length);
        let candidates_batch_size = cfg_opt_usize(
            &restored,
            "candidates_batch_size",
            Some(self.candidates_batch_size),
        )?
        .unwrap_or(self.candidates_batch_size);
        validate_candidates_batch_size(candidates_batch_size)?;

        let threshold = match restored.get("threshold") {
            None | Some(ConfigValue::Null) => None,
            Some(_) => Some(cfg_opt_f32(&restored, "threshold", 0.0)?),
        };
        validate_threshold(threshold)?;

        let labels_discard = match restored.get("labels_discard") {
            None | Some(ConfigValue::Null) => self.labels_discard.clone(),
            Some(ConfigValue::Array(items)) => {
                let mut set = BTreeSet::new();
                for item in items {
                    match item {
                        ConfigValue::String(s) => {
                            set.insert(s.clone());
                        }
                        other => {
                            return Err(SpacyError::Config(format!(
                                "expected string in EntityLinker 'labels_discard', got {other:?}"
                            )));
                        }
                    }
                }
                set
            }
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected array for EntityLinker 'labels_discard', got {other:?}"
                )));
            }
        };

        self.overwrite = overwrite;
        self.incl_prior = incl_prior;
        self.incl_context = incl_context;
        self.use_gold_ents = use_gold_ents;
        self.n_sents = n_sents;
        self.entity_vector_length = entity_vector_length;
        self.candidates_batch_size = candidates_batch_size;
        self.threshold = threshold;
        self.labels_discard = labels_discard;
        set_nel_n_sents(self.core.model_mut(), self.n_sents);

        let mut merged = restored;
        sync_el_cfg(
            &mut merged,
            self.overwrite,
            &self.labels_discard,
            self.n_sents,
            self.incl_prior,
            self.incl_context,
            self.entity_vector_length,
            self.use_gold_ents,
            self.candidates_batch_size,
            self.threshold,
        );
        self.core.set_cfg(merged);
        Ok(())
    }
}

fn validate_threshold(threshold: Option<f32>) -> Result<()> {
    if let Some(t) = threshold
        && (!t.is_finite() || !(0.0..=1.0).contains(&t))
    {
        return Err(SpacyError::domain(
            "E1043",
            format!("EntityLinker threshold must be within [0, 1], got {t}."),
        ));
    }
    Ok(())
}

fn validate_candidates_batch_size(batch_size: usize) -> Result<()> {
    if batch_size < 1 {
        return Err(SpacyError::domain(
            "E1044",
            format!("EntityLinker candidates_batch_size must be >= 1, got {batch_size}."),
        ));
    }
    Ok(())
}

fn nel_model_output_dim(model: &Model) -> Option<usize> {
    if let Ok(out) = model.get_ref("output_layer")
        && let Some(no) = out.maybe_get_dim("nO")
    {
        return Some(no);
    }
    model.maybe_get_dim("nO")
}

#[allow(clippy::too_many_arguments)]
fn sync_el_cfg(
    cfg: &mut ConfigSection,
    overwrite: bool,
    labels_discard: &BTreeSet<String>,
    n_sents: usize,
    incl_prior: bool,
    incl_context: bool,
    entity_vector_length: usize,
    use_gold_ents: bool,
    candidates_batch_size: usize,
    threshold: Option<f32>,
) {
    cfg.insert("overwrite", ConfigValue::Bool(overwrite));
    cfg.insert(
        "labels_discard",
        ConfigValue::Array(
            labels_discard
                .iter()
                .map(|s| ConfigValue::String(s.clone()))
                .collect(),
        ),
    );
    cfg.insert("n_sents", ConfigValue::Int(n_sents as i64));
    cfg.insert("incl_prior", ConfigValue::Bool(incl_prior));
    cfg.insert("incl_context", ConfigValue::Bool(incl_context));
    cfg.insert(
        "entity_vector_length",
        ConfigValue::Int(entity_vector_length as i64),
    );
    cfg.insert("use_gold_ents", ConfigValue::Bool(use_gold_ents));
    cfg.insert(
        "candidates_batch_size",
        ConfigValue::Int(candidates_batch_size as i64),
    );
    match threshold {
        Some(t) => cfg.insert("threshold", ConfigValue::Float(f64::from(t))),
        None => cfg.insert("threshold", ConfigValue::Null),
    };
}

impl Pipe for EntityLinker {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let kb_ids = self.predict(docs)?;
        self.set_annotations(docs, &kb_ids)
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
        // Reject non-serializable Custom candidate generators explicitly (DQ-154).
        let _cfg_sec = self.candidate_generator.to_config_section()?;
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert(
            "cfg",
            Box::new(|| cfg_section_to_json_bytes(self.core.cfg())),
        );
        getters.insert("vocab", Box::new(|| self.core.vocab().to_bytes(exclude)));
        getters.insert("model", Box::new(|| self.core.model().to_bytes()));
        getters.insert(
            "kb",
            Box::new(|| {
                let kb = self.kb.as_deref().ok_or_else(|| {
                    SpacyError::domain(
                        "E1018",
                        format!(
                            "Cannot serialize EntityLinker '{}': knowledge base is unset.",
                            self.core.name()
                        ),
                    )
                })?;
                kb.to_bytes()
            }),
        );
        to_bytes_map(&getters, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let vocab = Arc::clone(self.core.vocab());
        let default_vec_len = self.entity_vector_length;
        let mut loaded_cfg: Option<ConfigSection> = None;
        let mut loaded_model_bytes: Option<Vec<u8>> = None;
        let mut loaded_kb_bytes: Option<Vec<u8>> = None;
        let exclude_owned: Vec<String> = exclude.iter().map(|s| (*s).to_string()).collect();

        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            let vocab_excludes = exclude_owned.clone();
            setters.insert(
                "vocab",
                Box::new(move |b: &[u8]| {
                    let refs: Vec<&str> = vocab_excludes.iter().map(String::as_str).collect();
                    vocab.from_bytes(b, &refs)
                }),
            );
            setters.insert(
                "cfg",
                Box::new(|b: &[u8]| {
                    loaded_cfg = Some(cfg_section_from_json_bytes(b)?);
                    Ok(())
                }),
            );
            setters.insert(
                "model",
                Box::new(|b: &[u8]| {
                    loaded_model_bytes = Some(b.to_vec());
                    Ok(())
                }),
            );
            setters.insert(
                "kb",
                Box::new(|b: &[u8]| {
                    loaded_kb_bytes = Some(b.to_vec());
                    Ok(())
                }),
            );
            from_bytes_map(bytes, &mut setters, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.apply_restored_cfg(cfg)?;
        }
        if let Some(kb_bytes) = loaded_kb_bytes {
            let kb_slot = match self.kb.as_deref_mut() {
                Some(existing) => existing,
                None => {
                    let fresh =
                        InMemoryLookupKB::new(Arc::clone(self.core.vocab()), default_vec_len)?;
                    self.kb = Some(Box::new(fresh));
                    self.kb.as_deref_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("newly allocated KB missing"))
                    })?
                }
            };
            kb_slot.from_bytes(&kb_bytes)?;
            self.entity_vector_length = kb_slot.entity_vector_length();
            self.core.cfg_mut().insert(
                "entity_vector_length",
                ConfigValue::Int(self.entity_vector_length as i64),
            );
        }
        if let Some(model_bytes) = loaded_model_bytes {
            self.core.model_mut().from_bytes(&model_bytes)?;
        }
        set_nel_n_sents(self.core.model_mut(), self.n_sents);
        self.validate_kb_model_dim()?;
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        // Reject non-serializable Custom candidate generators explicitly (DQ-154).
        let _cfg_sec = self.candidate_generator.to_config_section()?;
        let dir = ensure_path(path);
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "cfg",
            Box::new(|p: &Path| {
                let bytes = cfg_section_to_json_bytes(self.core.cfg())?;
                fs::write(p, bytes)?;
                Ok(())
            }),
        );
        writers.insert(
            "vocab",
            Box::new(|p: &Path| self.core.vocab().to_disk(p, exclude)),
        );
        writers.insert("model", Box::new(|p: &Path| self.core.model().to_disk(p)));
        writers.insert(
            "kb",
            Box::new(|p: &Path| {
                let kb = self.kb.as_deref().ok_or_else(|| {
                    SpacyError::domain(
                        "E1018",
                        format!(
                            "Cannot serialize EntityLinker '{}': knowledge base is unset.",
                            self.core.name()
                        ),
                    )
                })?;
                kb.to_disk(p, &["vocab"])
            }),
        );
        to_disk_dir(&dir, &writers, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        let vocab = Arc::clone(self.core.vocab());
        let mut loaded_cfg: Option<ConfigSection> = None;
        let mut loaded_model_bytes: Option<Vec<u8>> = None;
        let mut kb_path_to_load: Option<std::path::PathBuf> = None;
        let exclude_owned: Vec<String> = exclude.iter().map(|s| (*s).to_string()).collect();

        {
            let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
            let vocab_excludes = exclude_owned.clone();
            readers.insert(
                "vocab",
                Box::new(move |p: &Path| {
                    let refs: Vec<&str> = vocab_excludes.iter().map(String::as_str).collect();
                    vocab.from_disk(p, &refs)
                }),
            );
            readers.insert(
                "cfg",
                Box::new(|p: &Path| {
                    let bytes = fs::read(p)?;
                    loaded_cfg = Some(cfg_section_from_json_bytes(&bytes)?);
                    Ok(())
                }),
            );
            readers.insert(
                "model",
                Box::new(|p: &Path| {
                    loaded_model_bytes = Some(fs::read(p)?);
                    Ok(())
                }),
            );
            readers.insert(
                "kb",
                Box::new(|p: &Path| {
                    kb_path_to_load = Some(p.to_path_buf());
                    Ok(())
                }),
            );
            from_disk_dir(&dir, &mut readers, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.apply_restored_cfg(cfg)?;
        }
        if let Some(kb_dir) = kb_path_to_load {
            let vec_len = self.entity_vector_length;
            let kb_slot = match self.kb.as_deref_mut() {
                Some(existing) => existing,
                None => {
                    let fresh = InMemoryLookupKB::new(Arc::clone(self.core.vocab()), vec_len)?;
                    self.kb = Some(Box::new(fresh));
                    self.kb.as_deref_mut().ok_or_else(|| {
                        SpacyError::Internal(String::from("newly allocated KB missing"))
                    })?
                }
            };
            kb_slot.from_disk(&kb_dir, &["vocab"])?;
            self.entity_vector_length = kb_slot.entity_vector_length();
            self.core.cfg_mut().insert(
                "entity_vector_length",
                ConfigValue::Int(self.entity_vector_length as i64),
            );
        }
        if let Some(model_bytes) = loaded_model_bytes {
            self.core.model_mut().from_bytes(&model_bytes)?;
        }
        set_nel_n_sents(self.core.model_mut(), self.n_sents);
        self.validate_kb_model_dim()?;
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl TrainablePipe for EntityLinker {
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
            "EntityLinker does not support adding labels directly; populate the KnowledgeBase instead.",
        ))
    }

    fn is_resizable(&self) -> bool {
        false
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        let vec_len = match self.kb.as_deref() {
            Some(kb) => kb.entity_vector_length(),
            None => self.entity_vector_length,
        };
        if let Ok(out_layer) = self.core.model_mut().get_ref_mut("output_layer")
            && out_layer.maybe_get_dim("nO").is_none()
        {
            out_layer.dims.insert(String::from("nO"), Some(vec_len));
        }
        self.core.initialize_model(seed)?;
        self.validate_kb_model_dim()
    }
}

fn default_nel_model_section() -> ConfigSection {
    let mut tok2vec_sec = ConfigSection::new();
    tok2vec_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    tok2vec_sec.insert("pretrained_vectors", ConfigValue::Null);
    tok2vec_sec.insert("width", ConfigValue::Int(96));
    tok2vec_sec.insert("depth", ConfigValue::Int(2));
    tok2vec_sec.insert("embed_size", ConfigValue::Int(2000));
    tok2vec_sec.insert("window_size", ConfigValue::Int(1));
    tok2vec_sec.insert("maxout_pieces", ConfigValue::Int(3));
    tok2vec_sec.insert("subword_features", ConfigValue::Bool(true));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.EntityLinker.v2")),
    );
    model_sec.insert("nO", ConfigValue::Null);
    model_sec.insert("tok2vec", ConfigValue::Section(tok2vec_sec));
    model_sec
}

/// Default [`FactoryMeta`] for `"entity_linker"` (`DQ-153`).
#[must_use]
pub fn entity_linker_factory_meta() -> FactoryMeta {
    let mut cand_sec = ConfigSection::new();
    cand_sec.insert(
        "@misc",
        ConfigValue::String(String::from("spacy.CandidateGenerator.v1")),
    );
    let mut cand_batch_sec = ConfigSection::new();
    cand_batch_sec.insert(
        "@misc",
        ConfigValue::String(String::from("spacy.CandidateBatchGenerator.v1")),
    );
    let mut kb_sec = ConfigSection::new();
    kb_sec.insert(
        "@misc",
        ConfigValue::String(String::from("spacy.EmptyKB.v2")),
    );

    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("model", ConfigValue::Section(default_nel_model_section()));
    default_cfg.insert("labels_discard", ConfigValue::Array(Vec::new()));
    default_cfg.insert("n_sents", ConfigValue::Int(0));
    default_cfg.insert("incl_prior", ConfigValue::Bool(true));
    default_cfg.insert("incl_context", ConfigValue::Bool(true));
    default_cfg.insert("entity_vector_length", ConfigValue::Int(64));
    default_cfg.insert("get_candidates", ConfigValue::Section(cand_sec));
    default_cfg.insert("get_candidates_batch", ConfigValue::Section(cand_batch_sec));
    default_cfg.insert("generate_empty_kb", ConfigValue::Section(kb_sec));
    default_cfg.insert("overwrite", ConfigValue::Bool(true));
    default_cfg.insert("use_gold_ents", ConfigValue::Bool(true));
    default_cfg.insert("candidates_batch_size", ConfigValue::Int(1));
    default_cfg.insert("threshold", ConfigValue::Null);

    let score_weights = BTreeMap::from([
        (String::from("nel_micro_f"), Some(1.0)),
        (String::from("nel_micro_r"), None),
        (String::from("nel_micro_p"), None),
    ]);

    FactoryMeta::new("entity_linker")
        .with_assigns(["token.ent_kb_id"])
        .with_requires(["doc.ents", "doc.sents", "token.ent_iob", "token.ent_type"])
        .with_default_config(default_cfg)
        .with_default_score_weights(score_weights)
}

/// Register the `"entity_linker"` factory into `registry` (`DQ-153`).
pub fn register_entity_linker_factory(registry: &mut FactoryRegistry) -> Result<()> {
    if registry.has_factory("entity_linker") {
        return Ok(());
    }
    registry.register_factory(
        "entity_linker",
        entity_linker_factory_meta(),
        |ctx: &FactoryContext<'_>| {
            let pcfg = ctx.pipe_cfg();
            let entity_vector_length =
                cfg_opt_usize(pcfg, "entity_vector_length", Some(64))?.unwrap_or(64);
            let model = resolve_component_model(ctx, || {
                let tok2vec = build_hash_embed_cnn_tok2vec(96, 2, 2000, 1, 3, true, false)?;
                build_nel_encoder_v2(tok2vec, Some(entity_vector_length))
            })?;
            let n_sents = cfg_opt_usize(pcfg, "n_sents", Some(0))?.unwrap_or(0);
            let incl_prior = cfg_opt_bool(pcfg, "incl_prior", true)?;
            let incl_context = cfg_opt_bool(pcfg, "incl_context", true)?;
            let overwrite = cfg_opt_bool(pcfg, "overwrite", true)?;
            let use_gold_ents = cfg_opt_bool(pcfg, "use_gold_ents", true)?;
            let candidates_batch_size =
                cfg_opt_usize(pcfg, "candidates_batch_size", Some(1))?.unwrap_or(1);
            let threshold = match pcfg.get("threshold") {
                None | Some(ConfigValue::Null) => None,
                Some(_) => Some(cfg_opt_f32(pcfg, "threshold", 0.0)?),
            };
            let labels_discard = match pcfg.get("labels_discard") {
                None | Some(ConfigValue::Null) => Vec::new(),
                Some(ConfigValue::Array(items)) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        match item {
                            ConfigValue::String(s) => out.push(s.clone()),
                            other => {
                                return Err(SpacyError::Config(format!(
                                    "expected string in 'labels_discard', got {other:?}"
                                )));
                            }
                        }
                    }
                    out
                }
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected array for 'labels_discard', got {other:?}"
                    )));
                }
            };

            let owned_hub = match ctx.registry_hub() {
                Some(_) => None,
                None => Some(builtin_registry_hub()?),
            };
            let hub = match (ctx.registry_hub(), &owned_hub) {
                (Some(h), _) => h,
                (None, Some(h)) => h,
                (None, None) => {
                    return Err(SpacyError::Internal(String::from(
                        "missing registry hub in entity_linker factory",
                    )));
                }
            };

            let cand_key = if candidates_batch_size > 1 {
                "get_candidates_batch"
            } else {
                "get_candidates"
            };
            let candidate_generator = match pcfg.get(cand_key) {
                Some(ConfigValue::Section(sec)) => {
                    resolve_candidate_generator_from_section(sec, hub)?
                }
                None | Some(ConfigValue::Null) => {
                    if candidates_batch_size > 1 {
                        CandidateGenerator::DefaultBatch
                    } else {
                        CandidateGenerator::Default
                    }
                }
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected section for '{cand_key}', got {other:?}"
                    )));
                }
            };

            let kb_factory = match pcfg.get("generate_empty_kb") {
                Some(ConfigValue::Section(sec)) => resolve_kb_factory_from_section(sec, hub)?,
                None | Some(ConfigValue::Null) => KbFactory::EmptyV2,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected section for 'generate_empty_kb', got {other:?}"
                    )));
                }
            };
            let kb = kb_factory.build(Arc::clone(ctx.vocab()), entity_vector_length)?;

            let opts = EntityLinkerOptions {
                labels_discard,
                n_sents,
                incl_prior,
                incl_context,
                entity_vector_length,
                candidate_generator,
                overwrite,
                use_gold_ents,
                candidates_batch_size,
                threshold,
            };
            Ok(Box::new(EntityLinker::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                Some(kb),
                opts,
                ConfigSection::new(),
            )?))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::doc::SetEntsDefault;
    use spacy_core::tokens::span_group::SpanRecord;
    use spacy_tensor::{CpuOps, Floats1d, NdArray};

    fn make_populated_kb(vocab: Arc<Vocab>) -> Box<dyn KnowledgeBase> {
        let mut kb = InMemoryLookupKB::new(vocab, 4).unwrap();
        kb.add_entity("Q1", 10.0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        kb.add_entity("Q2", 10.0, &[0.0, 1.0, 0.0, 0.0]).unwrap();
        kb.add_entity("Q3", 5.0, &[0.0, 0.0, 0.0, 0.0]).unwrap();
        kb.add_alias("Apple", &["Q1", "Q2"], &[0.4, 0.6]).unwrap();
        kb.add_alias("ZeroEnt", &["Q3", "Q1"], &[0.5, 0.5]).unwrap();
        kb.add_alias("Unique", &["Q1"], &[0.9]).unwrap();
        Box::new(kb)
    }

    fn make_doc_with_ents(vocab: Arc<Vocab>, words: &[&str], set_sents: bool) -> Doc {
        let mut doc = Doc::from_words(Arc::clone(&vocab), words, None).unwrap();
        if set_sents && !words.is_empty() {
            doc.token_mut(0)
                .unwrap()
                .set_sent_start(Some(true))
                .unwrap();
            for i in 1..words.len() {
                doc.token_mut(i)
                    .unwrap()
                    .set_sent_start(Some(false))
                    .unwrap();
            }
        }
        let org = vocab.strings().add("ORG").unwrap();
        let misc = vocab.strings().add("MISC").unwrap();
        let mut ents = vec![SpanRecord::with_label(0, 1, org)];
        if words.len() >= 3 {
            ents.push(SpanRecord::with_label(2, 3, misc));
        }
        doc.set_ents(&ents, SetEntsDefault::Outside).unwrap();
        doc
    }

    #[test]
    fn entity_linker_scoring_errors_custom_rejection_and_roundtrip() {
        let vocab = Arc::new(Vocab::new());
        let tok2vec = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model = build_nel_encoder_v2(tok2vec, Some(4)).unwrap();

        // Invalid threshold (E1043) and batch size (E1044)
        let bad_thresh = EntityLinkerOptions {
            threshold: Some(1.5),
            ..EntityLinkerOptions::default()
        };
        assert_eq!(
            EntityLinker::new(
                Arc::clone(&vocab),
                model.clone(),
                "entity_linker",
                None,
                bad_thresh,
                ConfigSection::new()
            )
            .unwrap_err()
            .code(),
            Some("E1043")
        );
        let bad_bs = EntityLinkerOptions {
            candidates_batch_size: 0,
            ..EntityLinkerOptions::default()
        };
        assert_eq!(
            EntityLinker::new(
                Arc::clone(&vocab),
                model.clone(),
                "entity_linker",
                None,
                bad_bs,
                ConfigSection::new()
            )
            .unwrap_err()
            .code(),
            Some("E1044")
        );

        let opts = EntityLinkerOptions {
            labels_discard: vec![String::from("MISC")],
            entity_vector_length: 4,
            incl_prior: true,
            incl_context: true,
            threshold: Some(0.5),
            ..EntityLinkerOptions::default()
        };
        let mut linker = EntityLinker::new(
            Arc::clone(&vocab),
            model,
            "entity_linker",
            None,
            opts,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));

        // Missing KB -> E1018
        let mut doc = make_doc_with_ents(Arc::clone(&vocab), &["Apple", "and", "Unique"], true);
        assert_eq!(linker.call(&mut doc).unwrap_err().code(), Some("E1018"));

        // Empty KB -> E139
        let empty_kb = InMemoryLookupKB::new(Arc::clone(&vocab), 4).unwrap();
        linker.set_kb(Box::new(empty_kb)).unwrap();
        assert_eq!(linker.call(&mut doc).unwrap_err().code(), Some("E139"));

        // Dimension mismatch KB -> SpacyError::Tensor
        let wrong_kb = InMemoryLookupKB::new(Arc::clone(&vocab), 8).unwrap();
        assert!(matches!(
            linker.set_kb(Box::new(wrong_kb)),
            Err(SpacyError::Tensor(_))
        ));

        // Populate KB and initialize model; force output bias toward [1, 0, 0, 0] (Q1)
        linker
            .set_kb(make_populated_kb(Arc::clone(&vocab)))
            .unwrap();
        linker.initialize(11).unwrap();
        linker
            .model_mut()
            .get_ref_mut("output_layer")
            .unwrap()
            .set_param(
                "b",
                Some(NdArray::from(Floats1d::from_vec(vec![50.0, 0.0, 0.0, 0.0]))),
            );

        // Missing sentence boundaries when incl_context == true -> E030
        let mut unsent_doc =
            make_doc_with_ents(Arc::clone(&vocab), &["Apple", "and", "Unique"], false);
        assert_eq!(
            linker.call(&mut unsent_doc).unwrap_err().code(),
            Some("E030")
        );

        // Normal prediction: "Apple" (ORG) -> Q1 (context sim ~1.0 overrides lower prior 0.4),
        // "Unique" (MISC) -> NIL (discarded by labels_discard)
        linker.call(&mut doc).unwrap();
        assert_eq!(doc.get(0).unwrap().ent_kb_id_().unwrap().as_ref(), "Q1");
        assert_eq!(doc.get(2).unwrap().ent_kb_id_().unwrap().as_ref(), "NIL");

        // Zero-norm entity vector handled safely (cosine = 0.0, no NaN)
        let mut zero_doc = make_doc_with_ents(Arc::clone(&vocab), &["ZeroEnt"], true);
        linker.call(&mut zero_doc).unwrap();
        assert_eq!(
            zero_doc.get(0).unwrap().ent_kb_id_().unwrap().as_ref(),
            "Q1"
        );

        // set_annotations count mismatch -> E148
        assert_eq!(
            linker
                .set_annotations(std::slice::from_mut(&mut doc), &[String::from("Q1")])
                .unwrap_err()
                .code(),
            Some("E148")
        );

        // 4-entry bytes & disk roundtrip with self.kb == None allocated on restore
        let bytes = linker.to_bytes(&[]).unwrap();
        let tok2vec2 = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model2 = build_nel_encoder_v2(tok2vec2, Some(4)).unwrap();
        let mut restored = EntityLinker::new(
            Arc::clone(&vocab),
            model2,
            "entity_linker",
            None,
            EntityLinkerOptions {
                entity_vector_length: 4,
                ..EntityLinkerOptions::default()
            },
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));
        restored.from_bytes(&bytes, &[]).unwrap();
        let mut doc_r = make_doc_with_ents(Arc::clone(&vocab), &["Apple", "and", "Unique"], true);
        restored.call(&mut doc_r).unwrap();
        assert_eq!(doc_r.get(0).unwrap().ent_kb_id_().unwrap().as_ref(), "Q1");
        assert_eq!(doc_r.get(2).unwrap().ent_kb_id_().unwrap().as_ref(), "NIL");

        // Disk roundtrip
        let tmp = std::env::temp_dir().join("spacy_ml3_entity_linker_roundtrip_test");
        let _ = fs::remove_dir_all(&tmp);
        linker.to_disk(&tmp, &[]).unwrap();
        let tok2vec3 = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model3 = build_nel_encoder_v2(tok2vec3, Some(4)).unwrap();
        let mut restored_disk = EntityLinker::new(
            Arc::clone(&vocab),
            model3,
            "entity_linker",
            None,
            EntityLinkerOptions {
                entity_vector_length: 4,
                ..EntityLinkerOptions::default()
            },
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));
        restored_disk.from_disk(&tmp, &[]).unwrap();
        let mut doc_d = make_doc_with_ents(Arc::clone(&vocab), &["Apple", "and", "Unique"], true);
        restored_disk.call(&mut doc_d).unwrap();
        assert_eq!(doc_d.get(0).unwrap().ent_kb_id_().unwrap().as_ref(), "Q1");
        let _ = fs::remove_dir_all(&tmp);

        // Custom candidate generator rejected on serialization
        linker.set_candidate_generator(CandidateGenerator::Custom(Arc::new(|kb, span| {
            kb.get_candidates(*span)
        })));
        assert!(matches!(
            linker.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));
    }
}
