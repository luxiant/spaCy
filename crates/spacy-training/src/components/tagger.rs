//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`Tagger`] (`DQ-192`).

use std::collections::BTreeMap;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{Tagger, TrainablePipe};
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

// DD:DQ-192 — Implement Tagger initialization, aligned tag loss with missing/neg_prefix masking, rehearsal, and tag_acc scoring.

impl ScorablePipe for Tagger {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_token_attr(examples, AttrId::Tag, "tag")
    }
}

impl TrainableComponent for Tagger {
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

        let neg_prefix = self.neg_prefix().to_string();
        let mut doc_sample: Vec<Doc> = Vec::with_capacity(10);
        for eg in examples {
            for tok in eg.reference.iter() {
                if tok.tag() != 0 {
                    let tag_str = tok.tag_()?;
                    let s = tag_str.as_ref();
                    if !s.is_empty() && (neg_prefix.is_empty() || !s.starts_with(&neg_prefix)) {
                        self.add_label(s)?;
                    }
                }
            }
            if doc_sample.len() < 10 {
                doc_sample.push(eg.predicted.clone());
            }
        }

        let n_labels = self.labels().len();
        if n_labels == 0 {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize Tagger '{}' without at least one registered label.",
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
        self.core()
            .require_labels_and_dim(self.labels().len(), self.labels().len())?;
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let scores_list = match scores {
            ThincValue::Floats2dList(list) => list,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "Tagger::get_loss expected Floats2dList scores, got {}",
                    other.kind_name()
                )));
            }
        };
        if scores_list.len() != examples.len() {
            return Err(SpacyError::Tensor(format!(
                "Tagger::get_loss batch mismatch: {} examples vs {} score matrices",
                examples.len(),
                scores_list.len()
            )));
        }

        let labels = self.labels();
        let label_map: BTreeMap<&str, usize> = labels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let neg_prefix = self.neg_prefix();

        let mut all_targets: Vec<Vec<Option<usize>>> = Vec::with_capacity(examples.len());
        let mut all_negs: Vec<Vec<Option<usize>>> = Vec::with_capacity(examples.len());
        let mut has_any_neg = false;

        for eg in examples {
            let aligned = eg.get_aligned_strings(AttrId::Tag)?;
            let mut targets = Vec::with_capacity(aligned.len());
            let mut negs = Vec::with_capacity(aligned.len());
            for opt_tag in aligned {
                match opt_tag {
                    None => {
                        targets.push(None);
                        negs.push(None);
                    }
                    Some(tag) if tag.is_empty() => {
                        targets.push(None);
                        negs.push(None);
                    }
                    Some(tag) => {
                        if !neg_prefix.is_empty() && tag.starts_with(neg_prefix) {
                            let stripped = &tag[neg_prefix.len()..];
                            if let Some(&neg_idx) = label_map.get(stripped) {
                                has_any_neg = true;
                                targets.push(None);
                                negs.push(Some(neg_idx));
                            } else {
                                targets.push(None);
                                negs.push(None);
                            }
                        } else if let Some(&idx) = label_map.get(tag.as_str()) {
                            targets.push(Some(idx));
                            negs.push(None);
                        } else {
                            targets.push(None);
                            negs.push(None);
                        }
                    }
                }
            }
            all_targets.push(targets);
            all_negs.push(negs);
        }

        let neg_arg = if has_any_neg {
            Some(all_negs.as_slice())
        } else {
            None
        };
        let (d_scores, loss) = sequence_categorical_crossentropy(
            scores_list,
            &all_targets,
            neg_arg,
            true,
            self.label_smoothing(),
        )?;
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
        let n_labels = self.labels().len();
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
