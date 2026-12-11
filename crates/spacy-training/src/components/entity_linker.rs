//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`EntityLinker`]
//! (`"entity_linker"`) (`DQ-197`).

use std::collections::BTreeMap;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{ENTITY_LINKER_NIL, EntityLinker};
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_rules::kb::InMemoryLookupKB;
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, cosine_distance, derive_step_seed, ensure_loss_key, finish_update_core,
    l2_distance, validate_dropout, validate_finite_floats2d, validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::{ScoreMap, score_links};
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-197 — Implement EntityLinker KB validation (E1018/E139), entity-vector CosineDistance training with use_gold_ents/labels_discard/NIL/incl_context handling, rehearsal, and nel_* scoring.

/// Prepare working examples with gold entities copied onto `predicted` when `use_gold_ents == true`.
fn prepare_linker_examples(linker: &EntityLinker, examples: &[Example]) -> Result<Vec<Example>> {
    if !linker.use_gold_ents() {
        return Ok(examples.to_vec());
    }
    let mut out = Vec::with_capacity(examples.len());
    for eg in examples {
        let mut pred = eg.predicted.clone();
        // Copy aligned gold entity spans onto pred doc so span_maker / matching_ents see them.
        let gold_ents: Vec<SpanRecord> = eg
            .reference
            .ents()
            .into_iter()
            .map(SpanRecord::from_span)
            .collect();
        let aligned = eg.get_aligned_spans_y2x(&gold_ents, false);
        let mut remapped = Vec::with_capacity(aligned.len());
        for rec in aligned {
            let lbl_id = if rec.label == 0 {
                0
            } else {
                let s = eg.reference.vocab().strings().get(rec.label)?;
                pred.vocab().strings().add(s.as_ref())?
            };
            remapped.push(SpanRecord::with_label(rec.start, rec.end, lbl_id));
        }
        pred.set_ents_full(&remapped, &[], &[], &[], SetEntsDefault::Outside)?;

        // If predicted doc lacks sentence starts and reference has them, copy aligned sent_starts.
        if !pred.has_annotation(AttrId::SentStart) && eg.reference.has_annotation(AttrId::SentStart)
        {
            let aligned_starts = eg.get_aligned_sent_starts();
            for (i, opt_start) in aligned_starts.into_iter().enumerate() {
                if let Some(is_start) = opt_start
                    && let Some(mut tm) = pred.token_mut(i)
                {
                    tm.set_sent_start(Some(is_start))?;
                }
            }
        }
        out.push(Example::from_alignment(
            pred,
            eg.reference.clone(),
            eg.alignment().clone(),
        )?);
    }
    Ok(out)
}

/// Check sentence boundaries (`E030`) on all non-empty docs when `incl_context == true`.
fn validate_linker_sent_boundaries(docs: &[Doc]) -> Result<()> {
    for doc in docs {
        if !doc.is_empty() {
            let _sents = doc.sents()?;
        }
    }
    Ok(())
}

impl ScorablePipe for EntityLinker {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_links(examples, &[ENTITY_LINKER_NIL])
    }
}

impl TrainableComponent for EntityLinker {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        let kb_dim = self.validate_kb()?.entity_vector_length();
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.name()
                ),
            ));
        }

        self.core_mut().model_mut().set_dim("nO", kb_dim, true)?;
        if let Ok(out_layer) = self.core_mut().model_mut().get_ref_mut("output_layer") {
            out_layer.set_dim("nO", kb_dim, true)?;
        }

        let sample_slice = &examples[..examples.len().min(10)];
        let work_samples = prepare_linker_examples(self, sample_slice)?;
        let mut sample_docs: Vec<Doc> = Vec::with_capacity(work_samples.len());
        for mut eg in work_samples {
            if !eg.predicted.is_empty()
                && !eg.predicted.has_annotation(AttrId::SentStart)
                && let Some(mut tm) = eg.predicted.token_mut(0)
            {
                tm.set_sent_start(Some(true))?;
            }
            sample_docs.push(eg.predicted);
        }

        if self.incl_context() {
            validate_linker_sent_boundaries(&sample_docs)?;
        }

        // If no sample doc has any entity, model.initialize still works safely via fallback dims.
        let total_ents: usize = sample_docs.iter().map(|d| d.ents().len()).sum();
        if total_ents == 0 {
            sample_docs.clear();
        }
        self.core_mut().initialize_model_with_samples(
            &sample_docs,
            Some(&ThincValue::DocsInput),
            None,
            seed,
        )
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        let _kb = self.validate_kb()?;
        if self.incl_context() {
            self.core().require_initialized()?;
            self.core_mut().snapshot_rehearsal_model();
        }
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let kb = self.validate_kb()?;
        let score_mat = match scores {
            ThincValue::Floats2d(mat) => mat,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "EntityLinker::get_loss expected Floats2d scores, got {}",
                    other.kind_name()
                )));
            }
        };
        let kb_dim = kb.entity_vector_length();
        if score_mat.ncols() != kb_dim && !score_mat.is_empty() {
            return Err(SpacyError::Tensor(format!(
                "EntityLinker::get_loss score width {} does not match KB entity_vector_length {kb_dim}",
                score_mat.ncols()
            )));
        }

        let mut keep_rows: Vec<usize> = Vec::new();
        let mut target_vecs: Vec<f32> = Vec::new();
        let mut eidx = 0usize;

        for eg in examples {
            let aligned_kb_ids = eg.get_aligned_strings(AttrId::EntKbId)?;
            let matching_ents = eg.get_matching_ents(false);
            let matching_set: std::collections::BTreeSet<(usize, usize)> =
                matching_ents.iter().map(|r| (r.start, r.end)).collect();

            for ent in eg.predicted.ents() {
                let row_idx = eidx;
                eidx += 1;

                if !matching_set.contains(&(ent.start(), ent.end())) {
                    continue;
                }
                let lbl = ent.label_()?;
                if self.labels_discard().contains(lbl.as_ref()) {
                    continue;
                }
                let kb_id_opt = aligned_kb_ids.get(ent.start()).and_then(Option::as_deref);
                let Some(kb_id) = kb_id_opt else {
                    continue;
                };
                if kb_id.is_empty() || kb_id == ENTITY_LINKER_NIL {
                    continue;
                }
                if let Some(mem_kb) = kb.as_any().downcast_ref::<InMemoryLookupKB>()
                    && !mem_kb.contains_entity(kb_id)
                {
                    continue;
                }
                let ent_vec = kb.get_vector(kb_id)?;
                if ent_vec.len() != kb_dim {
                    return Err(SpacyError::Tensor(format!(
                        "EntityLinker KB vector length {} does not match expected {kb_dim}",
                        ent_vec.len()
                    )));
                }
                keep_rows.push(row_idx);
                target_vecs.extend_from_slice(&ent_vec);
            }
        }

        if keep_rows.is_empty() {
            return Ok((
                0.0,
                ThincValue::Floats2d(Floats2d::zeros(score_mat.nrows(), score_mat.ncols())?),
            ));
        }

        validate_finite_floats2d(score_mat, "EntityLinker context encodings")?;
        if score_mat.nrows() < eidx {
            return Err(SpacyError::domain(
                "E147",
                format!(
                    "EntityLinker::get_loss received {} encoding rows for {} entities.",
                    score_mat.nrows(),
                    eidx
                ),
            ));
        }

        let n_keep = keep_rows.len();
        let mut selected_flat = Vec::with_capacity(n_keep * kb_dim);
        for &row_idx in &keep_rows {
            let row = score_mat.row(row_idx).ok_or_else(|| {
                SpacyError::domain(
                    "E147",
                    format!(
                        "EntityLinker::get_loss entity row {row_idx} out of bounds for {} rows.",
                        score_mat.nrows()
                    ),
                )
            })?;
            selected_flat.extend_from_slice(row);
        }

        let selected_mat = Floats2d::from_vec(n_keep, kb_dim, selected_flat)?;
        let target_mat = Floats2d::from_vec(n_keep, kb_dim, target_vecs)?;
        // Upstream EntityLinker uses CosineDistance(normalize=False) and divides scalar loss by n_keep.
        let (sel_grad, raw_loss) = cosine_distance(&selected_mat, &target_mat, false, false)?;

        let mut full_grad = vec![0.0_f32; score_mat.nrows() * score_mat.ncols()];
        let sel_grad_slice = sel_grad.as_slice()?;
        for (k, &row_idx) in keep_rows.iter().enumerate() {
            let dst = &mut full_grad[row_idx * kb_dim..(row_idx + 1) * kb_dim];
            let src = &sel_grad_slice[k * kb_dim..(k + 1) * kb_dim];
            dst.copy_from_slice(src);
        }

        let loss = validate_finite_loss(raw_loss / (n_keep as f64), self.name())?;
        Ok((
            loss,
            ThincValue::Floats2d(Floats2d::from_vec(
                score_mat.nrows(),
                score_mat.ncols(),
                full_grad,
            )?),
        ))
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        validate_dropout(drop)?;
        let _kb = self.validate_kb()?;
        let name = self.name().to_string();
        let mut losses = losses;
        ensure_loss_key(losses.as_deref_mut(), &name);
        if examples.is_empty() {
            return Ok(());
        }
        // When incl_context == false, no neural context encoder update is performed after KB checks.
        if !self.incl_context() {
            return Ok(());
        }
        self.core().require_initialized()?;

        let work_examples = prepare_linker_examples(self, examples)?;
        let docs: Vec<Doc> = work_examples
            .iter()
            .map(|eg| eg.predicted.clone())
            .collect();
        validate_linker_sent_boundaries(&docs)?;

        let total_ents: usize = docs.iter().map(|d| d.ents().len()).sum();
        if total_ents == 0 {
            return Ok(());
        }

        self.core_mut()
            .model_mut()
            .set_dropout_rate(f64::from(drop));
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        let (encodings, bp) = self.encode_entity_contexts_begin_update(&docs, seed)?;
        let (loss, d_scores) = self.get_loss(&work_examples, &ThincValue::Floats2d(encodings))?;

        let ops = self.core().ops_arc();
        let _d_in = bp.apply(d_scores, self.core_mut().model_mut(), ops.as_ref())?;
        accumulate_loss(losses, &name, loss)?;
        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        Ok(())
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let name = self.name().to_string();
        let mut losses = losses;
        ensure_loss_key(losses.as_deref_mut(), &name);
        if examples.is_empty() || !self.incl_context() {
            return Ok(());
        }
        let Some(tutor) = self.core().rehearsal_model().cloned() else {
            return Ok(());
        };
        let _kb = self.validate_kb()?;
        self.core().require_initialized()?;

        let work_examples = prepare_linker_examples(self, examples)?;
        let docs: Vec<Doc> = work_examples
            .iter()
            .map(|eg| eg.predicted.clone())
            .collect();
        validate_linker_sent_boundaries(&docs)?;
        let total_ents: usize = docs.iter().map(|d| d.ents().len()).sum();
        if total_ents == 0 {
            return Ok(());
        }

        let ops = self.core().ops_arc();
        let include_span_maker = tutor.get_attr_bool("include_span_maker").unwrap_or(false);
        if !include_span_maker {
            // Legacy v1 rehearsal runs only when span_maker is integrated.
            return Ok(());
        }
        let tutor_ctx = ModelContext::new(ops.as_ref(), &docs, false);
        let tutor_out = tutor
            .predict(ThincValue::DocsInput, &tutor_ctx)?
            .into_floats2d()?;

        self.core_mut().model_mut().set_dropout_rate(0.0);
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        let (encodings, bp) = self.encode_entity_contexts_begin_update(&docs, seed)?;
        let (d_scores, loss) = l2_distance(&encodings, &tutor_out, true)?;
        let _d_in = bp.apply(
            ThincValue::Floats2d(d_scores),
            self.core_mut().model_mut(),
            ops.as_ref(),
        )?;
        accumulate_loss(losses, &name, loss)?;
        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        Ok(())
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut(), sgd)
    }
}
