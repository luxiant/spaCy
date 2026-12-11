//! Layer 7 dispatch engine resolving explicit [`TrainingDispatchRegistry`] registrations first
//! and falling back to built-in 21-factory automatic downcast dispatch (`DQ-198`).

use std::collections::BTreeMap;

use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{
    DependencyParser, EditTreeLemmatizer, EntityLinker, EntityRecognizer, Morphologizer, Senter,
    SpanCategorizer, Tagger, TextCategorizer, Tok2Vec,
};
use spacy_rules::lookups::Lookups;
use spacy_rules::pipeline::{
    AttributeRuler, EntityRuler, Lemmatizer, MergeEntities, MergeSubtokens, Sentencizer, SpanRuler,
};

use crate::components::initialize_rule_pipe;
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::registry::ScorerFn;
use crate::scorer::ScoreMap;
use crate::traits::{ScorablePipe, TrainableComponent, TrainingDispatchRegistry};

// DD:DQ-198 — Dispatch via explicit TrainingDispatchRegistry first, then built-in 21-factory concrete downcast, rejecting unregistered is_trainable() == true pipes with SpacyError::Domain.

fn unregistered_trainable_error(pipe: &dyn Pipe, op: &str) -> SpacyError {
    SpacyError::domain(
        "E955",
        format!(
            "Trainable component '{}' is not a built-in component and is not registered in TrainingDispatchRegistry for '{op}'.",
            pipe.name()
        ),
    )
}

/// Dispatch [`ScorablePipe::score`] with precedence:
/// 1. Explicit per-component `custom_scorer` (`@scorers` override),
/// 2. Explicit [`TrainingDispatchRegistry`],
/// 3. Automatic built-in downcast across all 17 concrete types (21 built-in factories),
/// 4. Empty [`ScoreMap`] for unknown non-registered components (`DQ-198`).
pub fn score_pipe_dispatched(
    pipe: &dyn Pipe,
    examples: &[Example],
    custom_scorer: Option<&ScorerFn>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<ScoreMap> {
    if let Some(scorer_fn) = custom_scorer {
        return scorer_fn.score(examples);
    }
    if let Some(reg) = dispatch
        && let Some(scores) = reg.score_pipe(pipe, examples)?
    {
        return Ok(scores);
    }

    let any = pipe.as_any();
    // Built-in neural 10 concrete types (covering 14 factories including aliases).
    if let Some(p) = any.downcast_ref::<Tok2Vec>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<Tagger>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<Morphologizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<Senter>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<TextCategorizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<SpanCategorizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<EditTreeLemmatizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<DependencyParser>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<EntityRecognizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<EntityLinker>() {
        return p.score(examples);
    }
    // Built-in rule 7 concrete types.
    if let Some(p) = any.downcast_ref::<Sentencizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<EntityRuler>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<AttributeRuler>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<SpanRuler>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<Lemmatizer>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<MergeEntities>() {
        return p.score(examples);
    }
    if let Some(p) = any.downcast_ref::<MergeSubtokens>() {
        return p.score(examples);
    }

    Ok(ScoreMap::new())
}

/// Dispatch [`TrainableComponent::initialize`] (or lightweight rule initialization) with strict
/// error on unregistered `is_trainable() == true` components (`DQ-198`).
pub fn initialize_pipe_dispatched(
    pipe: &mut dyn Pipe,
    examples: &[Example],
    nlp: Option<&Language>,
    seed: u64,
    lookups: Option<Lookups>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    if let Some(reg) = dispatch
        && reg.initialize_pipe(pipe, examples, nlp, seed)?
    {
        return Ok(());
    }

    let any = pipe.as_any_mut();
    if let Some(p) = any.downcast_mut::<Tok2Vec>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<Tagger>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<Morphologizer>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<Senter>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<TextCategorizer>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<DependencyParser>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
        return p.initialize(examples, nlp, seed);
    }
    if let Some(p) = any.downcast_mut::<EntityLinker>() {
        return p.initialize(examples, nlp, seed);
    }

    if pipe.is_trainable() {
        return Err(unregistered_trainable_error(pipe, "initialize"));
    }

    let _initialized_rule = initialize_rule_pipe(pipe, lookups)?;
    Ok(())
}

/// Dispatch [`TrainableComponent::resume_training`] with strict error on unregistered
/// `is_trainable() == true` components (`DQ-198`).
pub fn resume_training_pipe_dispatched(
    pipe: &mut dyn Pipe,
    seed: u64,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    if let Some(reg) = dispatch
        && reg.resume_training_pipe(pipe, seed)?
    {
        return Ok(());
    }

    let any = pipe.as_any_mut();
    if let Some(p) = any.downcast_mut::<Tok2Vec>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<Tagger>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<Morphologizer>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<Senter>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<TextCategorizer>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<DependencyParser>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
        return p.resume_training(seed);
    }
    if let Some(p) = any.downcast_mut::<EntityLinker>() {
        return p.resume_training(seed);
    }

    if pipe.is_trainable() {
        return Err(unregistered_trainable_error(pipe, "resume_training"));
    }
    Ok(())
}

/// Dispatch [`TrainableComponent::update`] with strict error on unregistered
/// `is_trainable() == true` components (`DQ-198`).
pub fn update_pipe_dispatched(
    pipe: &mut dyn Pipe,
    examples: &[Example],
    drop: f32,
    mut sgd: Option<&mut Optimizer>,
    mut losses: Option<&mut BTreeMap<String, f64>>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    if let Some(reg) = dispatch
        && reg.update_pipe(
            pipe,
            examples,
            drop,
            sgd.as_deref_mut(),
            losses.as_deref_mut(),
        )?
    {
        return Ok(());
    }

    let any = pipe.as_any_mut();
    if let Some(p) = any.downcast_mut::<Tok2Vec>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<Tagger>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<Morphologizer>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<Senter>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<TextCategorizer>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<DependencyParser>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
        return p.update(examples, drop, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<EntityLinker>() {
        return p.update(examples, drop, sgd, losses);
    }

    if pipe.is_trainable() {
        return Err(unregistered_trainable_error(pipe, "update"));
    }
    Ok(())
}

/// Dispatch [`TrainableComponent::rehearse`] with strict error on unregistered
/// `is_trainable() == true` components (`DQ-198`).
pub fn rehearse_pipe_dispatched(
    pipe: &mut dyn Pipe,
    examples: &[Example],
    mut sgd: Option<&mut Optimizer>,
    mut losses: Option<&mut BTreeMap<String, f64>>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    if let Some(reg) = dispatch
        && reg.rehearse_pipe(pipe, examples, sgd.as_deref_mut(), losses.as_deref_mut())?
    {
        return Ok(());
    }

    let any = pipe.as_any_mut();
    if let Some(p) = any.downcast_mut::<Tok2Vec>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<Tagger>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<Morphologizer>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<Senter>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<TextCategorizer>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<DependencyParser>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
        return p.rehearse(examples, sgd, losses);
    }
    if let Some(p) = any.downcast_mut::<EntityLinker>() {
        return p.rehearse(examples, sgd, losses);
    }

    if pipe.is_trainable() {
        return Err(unregistered_trainable_error(pipe, "rehearse"));
    }
    Ok(())
}

/// Dispatch [`TrainableComponent::finish_update`] with strict error on unregistered
/// `is_trainable() == true` components (`DQ-198`).
pub fn finish_update_pipe_dispatched(
    pipe: &mut dyn Pipe,
    sgd: &mut Optimizer,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    if let Some(reg) = dispatch
        && reg.finish_update_pipe(pipe, sgd)?
    {
        return Ok(());
    }

    let any = pipe.as_any_mut();
    if let Some(p) = any.downcast_mut::<Tok2Vec>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<Tagger>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<Morphologizer>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<Senter>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<TextCategorizer>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<DependencyParser>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
        return p.finish_update(sgd);
    }
    if let Some(p) = any.downcast_mut::<EntityLinker>() {
        return p.finish_update(sgd);
    }

    if pipe.is_trainable() {
        return Err(unregistered_trainable_error(pipe, "finish_update"));
    }
    Ok(())
}
