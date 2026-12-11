//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`Senter`] (`DQ-192`).

use std::collections::BTreeMap;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::Senter;
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core,
    rehearse_floats2d_list_model, sequence_categorical_crossentropy, validate_dropout,
    validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::{ScoreMap, score_sents};
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-192 — Implement Senter initialization with fixed ["I", "S"] labels (0="I", 1="S"), aligned sent_start loss, rehearsal, and sents_* scoring.

impl ScorablePipe for Senter {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_sents(examples)
    }
}

impl TrainableComponent for Senter {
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

        self.core_mut().model_mut().set_dim("nO", 2, true)?;
        if let Ok(sm) = self.core_mut().model_mut().get_ref_mut("softmax") {
            sm.set_dim("nO", 2, true)?;
        }

        let doc_sample: Vec<Doc> = examples
            .iter()
            .take(10)
            .map(|eg| eg.predicted.clone())
            .collect();
        let mut y_sample = Vec::with_capacity(doc_sample.len());
        for doc in &doc_sample {
            y_sample.push(Floats2d::zeros(doc.len(), 2)?);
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
        self.core().require_labels_and_dim(2, 2)?;
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let scores_list = match scores {
            ThincValue::Floats2dList(list) => list,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "Senter::get_loss expected Floats2dList scores, got {}",
                    other.kind_name()
                )));
            }
        };
        if scores_list.len() != examples.len() {
            return Err(SpacyError::Tensor(format!(
                "Senter::get_loss batch mismatch: {} examples vs {} score matrices",
                examples.len(),
                scores_list.len()
            )));
        }

        let mut all_targets: Vec<Vec<Option<usize>>> = Vec::with_capacity(examples.len());
        for eg in examples {
            let aligned = eg.get_aligned_sent_starts();
            // Fixed label order ["I", "S"]: index 0 = "I" (false), index 1 = "S" (true).
            let targets: Vec<Option<usize>> = aligned
                .into_iter()
                .map(|opt| opt.map(usize::from))
                .collect();
            all_targets.push(targets);
        }

        let (d_scores, loss) =
            sequence_categorical_crossentropy(scores_list, &all_targets, None, true, 0.0)?;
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
        self.core().require_labels_and_dim(2, 2)?;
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
