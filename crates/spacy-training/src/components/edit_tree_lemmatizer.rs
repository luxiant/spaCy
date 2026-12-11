//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for
//! [`EditTreeLemmatizer`] (`"trainable_lemmatizer"`) (`DQ-194`).

use std::collections::BTreeMap;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::models::EditTrees;
use spacy_ml::pipeline::EditTreeLemmatizer;
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core,
    rehearse_floats2d_list_model, sequence_categorical_crossentropy, validate_dropout,
    validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::{ScoreMap, score_token_attr};
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-194 — Implement EditTreeLemmatizer edit-tree extraction with min_tree_freq filtering, read-only EditTrees::lookup loss masking, rehearsal, and lemma_acc scoring.

impl ScorablePipe for EditTreeLemmatizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_token_attr(examples, AttrId::Lemma, "lemma")
    }
}

impl TrainableComponent for EditTreeLemmatizer {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.name()
                ),
            ));
        }

        let mut doc_sample: Vec<Doc> = Vec::with_capacity(10);
        // Extract edit trees into a scratch container first so min_tree_freq filtering keeps
        // self.trees clean and deterministic.
        let mut scratch = EditTrees::new(std::sync::Arc::clone(self.core().vocab().strings()));
        let mut pair_counts: BTreeMap<u32, (usize, String, String)> = BTreeMap::new();

        for eg in examples {
            let aligned_lemmas = eg.get_aligned_strings(AttrId::Lemma)?;
            for (tok, opt_lemma) in eg.predicted.iter().zip(aligned_lemmas) {
                if let Some(ref_lemma) = opt_lemma
                    && !ref_lemma.is_empty()
                {
                    let form = tok.text();
                    let scratch_id = scratch.add(form, &ref_lemma)?;
                    let entry = pair_counts
                        .entry(scratch_id)
                        .or_insert_with(|| (0, form.to_string(), ref_lemma));
                    entry.0 += 1;
                }
            }
            if doc_sample.len() < 10 {
                doc_sample.push(eg.predicted.clone());
            }
        }

        // Sort qualifying trees by descending frequency, breaking ties by scratch_id (deterministic).
        let min_freq = self.min_tree_freq();
        let mut qualifying: Vec<(usize, u32, String, String)> = pair_counts
            .into_iter()
            .filter_map(|(sid, (count, form, lemma))| {
                if count >= min_freq {
                    Some((count, sid, form, lemma))
                } else {
                    None
                }
            })
            .collect();
        qualifying.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        if self.tree_labels().is_empty() {
            self.reset_trees_and_labels();
        }
        for (_, _, form, lemma) in qualifying {
            self.add_edit_tree(&form, &lemma)?;
        }

        let n_labels = self.tree_labels().len();
        if n_labels == 0 {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize EditTreeLemmatizer '{}' without at least one edit tree meeting min_tree_freq={min_freq}.",
                    self.name()
                ),
            ));
        }

        self.core_mut().model_mut().set_dim("nO", n_labels, true)?;
        if let Ok(sm) = self.core_mut().model_mut().get_ref_mut("softmax") {
            sm.set_dim("nO", n_labels, true)?;
        }

        let mut y_sample = Vec::with_capacity(doc_sample.len());
        for doc in &doc_sample {
            y_sample.push(Floats2d::zeros(doc.len(), n_labels)?);
        }
        let y_val = ThincValue::Floats2dList(y_sample);
        self.core_mut().initialize_model_with_samples(
            &doc_sample,
            Some(&ThincValue::DocsInput),
            Some(&y_val),
            seed,
        )
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        let n_labels = self.tree_labels().len();
        self.core().require_labels_and_dim(n_labels, n_labels)?;
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let scores_list = match scores {
            ThincValue::Floats2dList(list) => list,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "EditTreeLemmatizer::get_loss expected Floats2dList scores, got {}",
                    other.kind_name()
                )));
            }
        };
        if scores_list.len() != examples.len() {
            return Err(SpacyError::Tensor(format!(
                "EditTreeLemmatizer::get_loss batch mismatch: {} examples vs {} score matrices",
                examples.len(),
                scores_list.len()
            )));
        }

        let tree_to_class: BTreeMap<u32, usize> = self
            .tree_labels()
            .iter()
            .enumerate()
            .map(|(class_idx, &tree_id)| (tree_id, class_idx))
            .collect();

        let mut all_targets: Vec<Vec<Option<usize>>> = Vec::with_capacity(examples.len());
        for eg in examples {
            let aligned_lemmas = eg.get_aligned_strings(AttrId::Lemma)?;
            let mut targets = Vec::with_capacity(aligned_lemmas.len());
            for (tok, opt_lemma) in eg.predicted.iter().zip(aligned_lemmas) {
                let target_cls = match opt_lemma {
                    Some(ref gold_lemma) if !gold_lemma.is_empty() => {
                        match self.trees().lookup(tok.text(), gold_lemma)? {
                            Some(tree_id) => tree_to_class.get(&tree_id).copied(),
                            None => None,
                        }
                    }
                    _ => None,
                };
                targets.push(target_cls);
            }
            all_targets.push(targets);
        }

        // Upstream EditTreeLemmatizer uses SequenceCategoricalCrossentropy(normalize=False).
        let (d_scores, loss) =
            sequence_categorical_crossentropy(scores_list, &all_targets, None, false, 0.0)?;
        let loss = validate_finite_loss(loss, self.name())?;
        Ok((loss, ThincValue::Floats2dList(d_scores)))
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        validate_dropout(drop)?;
        let name = self.name().to_string();
        let mut losses = losses;
        ensure_loss_key(losses.as_deref_mut(), &name);
        if examples.is_empty() {
            return Ok(());
        }
        let n_labels = self.tree_labels().len();
        self.core().require_labels_and_dim(n_labels, n_labels)?;
        self.core().require_initialized()?;

        self.core_mut()
            .model_mut()
            .set_dropout_rate(f64::from(drop));
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        let ops = self.core().ops_arc();
        let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
        let (scores, bp) = self
            .core()
            .model()
            .begin_update(ThincValue::DocsInput, &ctx)?;
        let (loss, d_scores) = self.get_loss(examples, &scores)?;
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
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        rehearse_floats2d_list_model(self.core_mut(), &docs, sgd, losses, seed)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut(), sgd)
    }
}
