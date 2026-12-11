//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`TextCategorizer`]
//! (`"textcat"` and `"textcat_multilabel"`) (`DQ-193`).

use std::collections::BTreeMap;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{TextCategorizer, TrainablePipe};
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core,
    rehearse_floats2d_model, validate_dropout, validate_finite_floats2d, validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::{ScoreMap, score_cats};
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-193 — Implement TextCategorizer exclusive/multilabel initialization, E851/E867/E895/E919/E920 validation, missing-row/cell masking, rehearsal, and score_cats evaluation.

fn validate_textcat_examples(comp: &TextCategorizer, examples: &[Example]) -> Result<()> {
    for eg in examples {
        let cats = eg.reference.cats();
        if comp.exclusive_classes() {
            let mut positives = 0usize;
            for &val in cats.values() {
                if !val.is_finite() || (val != 0.0 && val != 1.0) {
                    return Err(SpacyError::domain(
                        "E851",
                        format!(
                            "Exclusive TextCategorizer '{}' requires binary 0.0 or 1.0 category values, got {val}.",
                            comp.name()
                        ),
                    ));
                }
                if val == 1.0 {
                    positives += 1;
                }
            }
            if positives > 1 {
                return Err(SpacyError::domain(
                    "E895",
                    format!(
                        "Exclusive TextCategorizer '{}' cannot have multiple positive labels in one example ({positives} found).",
                        comp.name()
                    ),
                ));
            }
        } else {
            for &val in cats.values() {
                if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                    return Err(SpacyError::domain(
                        "E851",
                        format!(
                            "TextCategorizer '{}' requires category values in [0.0, 1.0], got {val}.",
                            comp.name()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_positive_label(comp: &TextCategorizer) -> Result<()> {
    let labels = comp.labels();
    if comp.exclusive_classes() && labels.len() < 2 {
        return Err(SpacyError::domain(
            "E867",
            format!(
                "Exclusive TextCategorizer '{}' requires at least 2 labels, got {}.",
                comp.name(),
                labels.len()
            ),
        ));
    }
    if let Some(pos_lbl) = comp.positive_label() {
        if !labels.iter().any(|l| l == pos_lbl) {
            return Err(SpacyError::domain(
                "E920",
                format!(
                    "TextCategorizer '{}' positive_label '{pos_lbl}' is not in labels {:?}.",
                    comp.name(),
                    labels
                ),
            ));
        }
        if labels.len() != 2 {
            return Err(SpacyError::domain(
                "E919",
                format!(
                    "TextCategorizer '{}' positive_label '{pos_lbl}' requires exactly 2 labels, got {}.",
                    comp.name(),
                    labels.len()
                ),
            ));
        }
    }
    Ok(())
}

fn examples_to_truth_and_mask(
    comp: &TextCategorizer,
    examples: &[Example],
) -> Result<(Floats2d, Floats2d)> {
    let labels = comp.labels();
    let n_rows = examples.len();
    let n_cols = labels.len();
    let mut truths = vec![0.0_f32; n_rows * n_cols];
    let mut not_missing = vec![1.0_f32; n_rows * n_cols];

    for (i, eg) in examples.iter().enumerate() {
        let cats = eg.reference.cats();
        let base = i * n_cols;
        if comp.exclusive_classes() {
            if cats.is_empty() {
                // Unannotated document in exclusive mode: mask entire row.
                for j in 0..n_cols {
                    not_missing[base + j] = 0.0;
                }
            } else {
                for (j, label) in labels.iter().enumerate() {
                    truths[base + j] = cats.get(label).copied().unwrap_or(0.0) as f32;
                }
            }
        } else {
            for (j, label) in labels.iter().enumerate() {
                if let Some(&val) = cats.get(label) {
                    truths[base + j] = val as f32;
                } else {
                    not_missing[base + j] = 0.0;
                }
            }
        }
    }

    Ok((
        Floats2d::from_vec(n_rows, n_cols, truths)?,
        Floats2d::from_vec(n_rows, n_cols, not_missing)?,
    ))
}

impl ScorablePipe for TextCategorizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let labels = self.labels();
        score_cats(
            examples,
            "cats",
            &labels,
            !self.exclusive_classes(),
            self.positive_label(),
            Some(f64::from(self.threshold())),
        )
    }
}

impl TrainableComponent for TextCategorizer {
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
        validate_textcat_examples(self, examples)?;

        let mut doc_sample: Vec<Doc> = Vec::with_capacity(10);
        for eg in examples {
            for cat in eg.reference.cats().keys() {
                self.add_label(cat)?;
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
                    "Cannot initialize TextCategorizer '{}' without at least one registered label.",
                    self.name()
                ),
            ));
        }
        validate_positive_label(self)?;

        self.core_mut().model_mut().set_dim("nO", n_labels, true)?;
        if let Ok(lin_model) = self.core_mut().model_mut().get_ref_mut("linear_model") {
            lin_model.set_dim("nO", n_labels, true)?;
            if let Ok(lin_out) = lin_model.get_ref_mut("output_layer") {
                lin_out.set_dim("nO", n_labels, true)?;
            }
        }
        if let Ok(out_layer) = self.core_mut().model_mut().get_ref_mut("output_layer") {
            out_layer.set_dim("nO", n_labels, true)?;
        }

        let (label_sample, _) = examples_to_truth_and_mask(self, &examples[..doc_sample.len()])?;
        let y_val = ThincValue::Floats2d(label_sample);
        self.core_mut().initialize_model_with_samples(
            &doc_sample,
            Some(&ThincValue::DocsInput),
            Some(&y_val),
            seed,
        )
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        validate_positive_label(self)?;
        self.core()
            .require_labels_and_dim(self.labels().len(), self.labels().len())?;
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        validate_positive_label(self)?;
        validate_textcat_examples(self, examples)?;

        let score_mat = match scores {
            ThincValue::Floats2d(mat) => mat,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "TextCategorizer::get_loss expected Floats2d scores, got {}",
                    other.kind_name()
                )));
            }
        };
        let n_labels = self.labels().len();
        if score_mat.nrows() != examples.len() || score_mat.ncols() != n_labels {
            return Err(SpacyError::Tensor(format!(
                "TextCategorizer::get_loss shape {:?} != expected ({}, {n_labels})",
                score_mat.shape(),
                examples.len()
            )));
        }
        if examples.is_empty() {
            return Ok((0.0, ThincValue::Floats2d(Floats2d::zeros(0, n_labels)?)));
        }

        validate_finite_floats2d(score_mat, "TextCategorizer scores")?;
        let (truths, not_missing) = examples_to_truth_and_mask(self, examples)?;

        let s_slice = score_mat.as_slice()?;
        let t_slice = truths.as_slice()?;
        let m_slice = not_missing.as_slice()?;
        let mut grad = vec![0.0_f32; s_slice.len()];
        let mut sq_sum = 0.0_f64;

        for i in 0..grad.len() {
            let d = (s_slice[i] - t_slice[i]) * m_slice[i];
            grad[i] = d;
            sq_sum += f64::from(d) * f64::from(d);
        }

        let mse = if grad.is_empty() {
            0.0
        } else {
            sq_sum / (grad.len() as f64)
        };
        let loss = validate_finite_loss(mse, self.name())?;
        Ok((
            loss,
            ThincValue::Floats2d(Floats2d::from_vec(examples.len(), n_labels, grad)?),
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
        let name = self.name().to_string();
        let mut losses = losses;
        ensure_loss_key(losses.as_deref_mut(), &name);
        if examples.is_empty() {
            return Ok(());
        }
        validate_positive_label(self)?;
        let n_labels = self.labels().len();
        self.core().require_labels_and_dim(n_labels, n_labels)?;
        self.core().require_initialized()?;

        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        if !docs.iter().any(|d| !d.is_empty()) {
            return Ok(());
        }

        self.core_mut()
            .model_mut()
            .set_dropout_rate(f64::from(drop));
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
        if !docs.iter().any(|d| !d.is_empty()) {
            ensure_loss_key(losses, &name);
            return Ok(());
        }
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        rehearse_floats2d_model(self.core_mut(), &docs, sgd, losses, seed)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut(), sgd)
    }
}
