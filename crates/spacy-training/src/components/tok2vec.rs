//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`Tok2Vec`]
//! using the two-stage `ListenerChannel` publish/collect protocol (`DQ-191`).

use std::collections::BTreeMap;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::Tok2Vec;
use spacy_ml::thinc::model::{Backprop, ThincValue};
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core,
    rehearse_floats2d_list_model, validate_dropout,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::ScoreMap;
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-191 — Implement Tok2Vec two-stage ListenerChannel publish/collect training protocol without Arc<RwLock<Model>>.

/// Handle carrying the live `Tok2Vec` forward-pass backpropagation closure between Stage 1
/// ([`begin_tok2vec_batch`]) and Stage 2 ([`finish_tok2vec_batch`]) (`DQ-191`).
pub struct Tok2VecBatchHandle {
    inner_bp: Backprop,
    shapes: Vec<[usize; 2]>,
    name: String,
}

impl std::fmt::Debug for Tok2VecBatchHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tok2VecBatchHandle")
            .field("name", &self.name)
            .field("n_docs", &self.shapes.len())
            .finish()
    }
}

/// Stage 1 of the [`Tok2Vec`] training protocol: run `begin_update`, broadcast outputs to all
/// connected `ListenerChannel`s, and return a handle for Stage 2 gradient collection (`DQ-191`).
pub fn begin_tok2vec_batch(
    tok2vec: &mut Tok2Vec,
    examples: &[Example],
    drop: f32,
    seed: u64,
) -> Result<Option<Tok2VecBatchHandle>> {
    validate_dropout(drop)?;
    if examples.is_empty() {
        return Ok(None);
    }
    tok2vec.core().require_initialized()?;
    tok2vec
        .core_mut()
        .model_mut()
        .set_dropout_rate(f64::from(drop));
    let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
    let (outputs, inner_bp) = tok2vec.begin_publish_batch(&docs, seed)?;
    let shapes: Vec<[usize; 2]> = outputs.iter().map(Floats2d::shape).collect();
    Ok(Some(Tok2VecBatchHandle {
        inner_bp,
        shapes,
        name: tok2vec.name().to_string(),
    }))
}

/// Stage 2 of the [`Tok2Vec`] training protocol: collect downstream listener gradients,
/// backpropagate through the upstream `Tok2Vec` model, record `losses[name]`, optionally step
/// `sgd`, and clear all listener caches (`DQ-191`).
pub fn finish_tok2vec_batch(
    tok2vec: &mut Tok2Vec,
    handle: Tok2VecBatchHandle,
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
) -> Result<()> {
    let name = handle.name;
    let mut losses = losses;
    ensure_loss_key(losses.as_deref_mut(), &name);
    let collected = tok2vec.finish_collect_batch(handle.inner_bp, &handle.shapes)?;
    if let Some(loss_val) = collected {
        accumulate_loss(losses, &name, loss_val)?;
        if let Some(opt) = sgd {
            finish_update_core(tok2vec.core_mut(), opt)?;
        }
    }
    Ok(())
}

impl ScorablePipe for Tok2Vec {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }
}

impl TrainableComponent for Tok2Vec {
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
        let sample_docs: Vec<Doc> = examples
            .iter()
            .take(10)
            .map(|eg| eg.predicted.clone())
            .collect();
        self.core_mut().initialize_model_with_samples(
            &sample_docs,
            Some(&ThincValue::DocsInput),
            None,
            seed,
        )
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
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
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        if let Some(handle) = begin_tok2vec_batch(self, examples, drop, seed)? {
            finish_tok2vec_batch(self, handle, sgd, losses)?;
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

    fn get_loss(&self, _examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        Ok((0.0, scores.clone()))
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut(), sgd)
    }
}
