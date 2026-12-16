//! Layer 7 [`LanguageTrainingExt`] implementation and free-function entry points for
//! [`Language`] (`DQ-199`, `DQ-200`).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use spacy_core::tokens::doc::Doc;
use spacy_infra::config::ConfigValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{Tok2Vec, connect_tok2vec_listeners_with};

use crate::components::{
    Tok2VecBatchHandle, begin_tok2vec_batch, derive_step_seed, finish_tok2vec_batch,
    validate_dropout,
};
use crate::dispatch::{
    initialize_pipe_dispatched, rehearse_pipe_dispatched, resume_training_pipe_dispatched,
    score_pipe_dispatched, update_pipe_dispatched,
};
use crate::example::Example;
use crate::optimizer::{AdamConfig, Optimizer};
use crate::scorer::{ScoreMap, ScoreValue};
use crate::traits::{
    EvaluateOptions, InitializeOptions, LanguageTrainingExt, RehearseOptions, TokenizerScoringExt,
    TrainingDispatchRegistry, UpdateOptions,
};

// DD:DQ-199 — Implement LanguageTrainingExt (create_optimizer, initialize, resume_training, update, rehearse, evaluate, evaluate_per_component) with two-stage Tok2Vec coordination, annotating_components, and single step_schedules per minibatch.

fn annotate_examples_with_pipe(pipe: &dyn Pipe, work_examples: &mut [Example]) -> Result<()> {
    let mut pred_docs: Vec<Doc> = work_examples
        .iter()
        .map(|eg| eg.predicted.clone())
        .collect();
    pipe.pipe_batch(&mut pred_docs)?;
    for (eg, updated_doc) in work_examples.iter_mut().zip(pred_docs) {
        eg.predicted = updated_doc;
    }
    Ok(())
}

fn clear_all_pending_tok2vecs(
    nlp: &mut Language,
    pending: &[(String, Tok2VecBatchHandle)],
) -> Result<()> {
    for (name, _) in pending {
        let pipe = nlp.get_pipe_mut(name)?;
        if let Some(t2v) = pipe.as_any_mut().downcast_mut::<Tok2Vec>() {
            t2v.clear_listener_caches()?;
        }
    }
    Ok(())
}

fn clear_all_pending_upstreams(
    nlp: &mut Language,
    pending_upstreams: &[String],
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    let Some(reg) = dispatch else {
        return Ok(());
    };
    for name in pending_upstreams {
        let pipe = nlp.get_pipe_mut(name)?;
        // DD:DQ-347 — Bind upstream batch clear flag explicitly instead of `let _ =`.
        let _cleared = reg.clear_upstream_batch(pipe)?;
    }
    Ok(())
}

fn extract_component_drop(options: &UpdateOptions<'_>, comp_name: &str) -> Result<f32> {
    if let Some(sec) = options.component_cfg.get(comp_name)
        && let Some(val) = sec.get("drop")
    {
        let drop = match val {
            ConfigValue::Float(f) => *f as f32,
            ConfigValue::Int(i) => *i as f32,
            other => {
                return Err(SpacyError::Config(format!(
                    "component_cfg['{comp_name}']['drop'] expected float, got {other:?}"
                )));
            }
        };
        validate_dropout(drop)?;
        return Ok(drop);
    }
    Ok(options.drop)
}

fn run_evaluation_pipeline(nlp: &Language, examples: &[Example]) -> Result<(Vec<Example>, f64)> {
    let start = Instant::now();
    let mut pred_docs: Vec<Doc> = Vec::with_capacity(examples.len());
    for eg in examples {
        let doc = nlp.make_doc(eg.reference.text())?;
        pred_docs.push(doc);
    }

    let active_names: Vec<String> = nlp.pipe_names().into_iter().map(str::to_string).collect();
    for name in &active_names {
        let pipe = nlp.get_pipe(name)?;
        pipe.pipe_batch(&mut pred_docs)?;
    }

    let elapsed = start.elapsed().as_secs_f64();
    let n_words: usize = pred_docs.iter().map(Doc::len).sum();
    let speed = if elapsed > 0.0 {
        (n_words as f64) / elapsed
    } else {
        0.0
    };

    let mut eval_examples = Vec::with_capacity(examples.len());
    for (pred, eg) in pred_docs.into_iter().zip(examples.iter()) {
        eval_examples.push(Example::new(pred, eg.reference.clone())?);
    }
    Ok((eval_examples, speed))
}

impl LanguageTrainingExt for Language {
    fn create_optimizer(&self) -> Result<Optimizer> {
        Optimizer::adam(AdamConfig::default())
    }

    fn initialize(
        &mut self,
        examples: &[Example],
        sgd: Option<Optimizer>,
        seed: u64,
    ) -> Result<Optimizer> {
        self.initialize_with_options(
            examples,
            InitializeOptions {
                sgd,
                seed,
                dispatch: None,
                lookups: None,
            },
        )
    }

    fn initialize_with_options(
        &mut self,
        examples: &[Example],
        options: InitializeOptions<'_>,
    ) -> Result<Optimizer> {
        connect_tok2vec_listeners_with(self, |pipe| {
            options.dispatch.and_then(|reg| reg.model_ref(pipe))
        })?;
        if let Some(reg) = options.dispatch {
            reg.connect_listeners(self)?;
        }

        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();
        let mut work_examples: Vec<Example> = examples.to_vec();
        let mut lookups = options.lookups;

        for name in &active_names {
            let (is_tok2vec_builtin, is_dispatched_upstream) = {
                let pipe = self.get_pipe(name)?;
                let overridden = options.dispatch.is_some_and(|reg| reg.has_trainable(pipe));
                let t2v = !overridden && pipe.as_any().downcast_ref::<Tok2Vec>().is_some();
                let up = options
                    .dispatch
                    .is_some_and(|reg| reg.has_upstream_batch(pipe));
                (t2v, up)
            };

            let pipe_lookups = if !is_tok2vec_builtin && !is_dispatched_upstream {
                let pipe = self.get_pipe(name)?;
                if pipe
                    .as_any()
                    .downcast_ref::<spacy_rules::pipeline::Lemmatizer>()
                    .is_some()
                {
                    lookups.take()
                } else {
                    None
                }
            } else {
                None
            };

            {
                let pipe = self.get_pipe_mut(name)?;
                // Pass nlp=None while self.get_pipe_mut(name) holds the mutable borrow.
                initialize_pipe_dispatched(
                    pipe,
                    &work_examples,
                    None,
                    options.seed,
                    pipe_lookups,
                    options.dispatch,
                )?;
            }

            // Populate sample doc representations from initialized upstream Tok2Vec or registered
            // upstream publisher (e.g. Transformer/CuratedTransformer) so downstream listeners
            // can initialize cleanly without hitting E203 (DQ-199, DQ-304).
            if (is_tok2vec_builtin || is_dispatched_upstream) && !work_examples.is_empty() {
                let sample_count = work_examples.len().min(10);
                let pipe = self.get_pipe(name)?;
                annotate_examples_with_pipe(pipe, &mut work_examples[..sample_count])?;
                connect_tok2vec_listeners_with(self, |pipe| {
                    options.dispatch.and_then(|reg| reg.model_ref(pipe))
                })?;
                if let Some(reg) = options.dispatch {
                    reg.connect_listeners(self)?;
                }
            }
        }

        connect_tok2vec_listeners_with(self, |pipe| {
            options.dispatch.and_then(|reg| reg.model_ref(pipe))
        })?;
        if let Some(reg) = options.dispatch {
            reg.connect_listeners(self)?;
        }
        match options.sgd {
            Some(opt) => Ok(opt),
            None => self.create_optimizer(),
        }
    }

    fn resume_training(&mut self, sgd: Option<Optimizer>, seed: u64) -> Result<Optimizer> {
        self.resume_training_with_options(sgd, seed, None)
    }

    fn resume_training_with_options(
        &mut self,
        sgd: Option<Optimizer>,
        seed: u64,
        dispatch: Option<&TrainingDispatchRegistry>,
    ) -> Result<Optimizer> {
        connect_tok2vec_listeners_with(self, |pipe| dispatch.and_then(|reg| reg.model_ref(pipe)))?;
        if let Some(reg) = dispatch {
            reg.connect_listeners(self)?;
        }
        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();
        for name in &active_names {
            let pipe = self.get_pipe_mut(name)?;
            resume_training_pipe_dispatched(pipe, seed, dispatch)?;
        }
        match sgd {
            Some(opt) => Ok(opt),
            None => self.create_optimizer(),
        }
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
        exclude: &[&str],
        annotates: &[&str],
    ) -> Result<()> {
        let options = UpdateOptions {
            drop,
            seed: None,
            exclude,
            annotates,
            component_cfg: BTreeMap::new(),
            dispatch: None,
        };
        self.update_with_options(examples, sgd, losses, &options)
    }

    fn update_with_options(
        &mut self,
        examples: &[Example],
        mut sgd: Option<&mut Optimizer>,
        mut losses: Option<&mut BTreeMap<String, f64>>,
        options: &UpdateOptions<'_>,
    ) -> Result<()> {
        validate_dropout(options.drop)?;
        if examples.is_empty() {
            return Ok(());
        }

        let exclude_set: BTreeSet<&str> = options.exclude.iter().copied().collect();
        let annotates_set: BTreeSet<&str> = options.annotates.iter().copied().collect();
        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();

        let mut work_examples: Vec<Example> = examples.to_vec();
        let mut pending_tok2vecs: Vec<(String, Tok2VecBatchHandle)> = Vec::new();
        let mut pending_upstreams: Vec<String> = Vec::new();

        for name in &active_names {
            let is_excluded = exclude_set.contains(name.as_str());
            let is_annotating = annotates_set.contains(name.as_str());

            if is_excluded {
                if is_annotating {
                    let pipe = self.get_pipe(name)?;
                    if let Err(err) = annotate_examples_with_pipe(pipe, &mut work_examples) {
                        clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                        clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                        return Err(err);
                    }
                }
                continue;
            }

            let comp_drop = match extract_component_drop(options, name) {
                Ok(d) => d,
                Err(err) => {
                    clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                    clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                    return Err(err);
                }
            };

            let (is_builtin_tok2vec, is_dispatched_upstream) = {
                let pipe = self.get_pipe(name)?;
                let overridden = options.dispatch.is_some_and(|reg| reg.has_trainable(pipe));
                let t2v = !overridden && pipe.as_any().downcast_ref::<Tok2Vec>().is_some();
                let up = options
                    .dispatch
                    .is_some_and(|reg| reg.has_upstream_batch(pipe));
                (t2v, up)
            };

            if is_builtin_tok2vec {
                let pred_docs: Vec<Doc> = work_examples
                    .iter()
                    .map(|eg| eg.predicted.clone())
                    .collect();
                let seed = derive_step_seed(options.seed, name, &pred_docs, sgd.as_deref());
                let res = {
                    let pipe = self.get_pipe_mut(name)?;
                    match pipe.as_any_mut().downcast_mut::<Tok2Vec>() {
                        Some(t2v) => begin_tok2vec_batch(t2v, &work_examples, comp_drop, seed),
                        None => Ok(None),
                    }
                };
                match res {
                    Ok(Some(handle)) => {
                        pending_tok2vecs.push((name.clone(), handle));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                        clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                        return Err(err);
                    }
                }
                if is_annotating {
                    let pipe = self.get_pipe(name)?;
                    if let Err(err) = annotate_examples_with_pipe(pipe, &mut work_examples) {
                        clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                        clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                        return Err(err);
                    }
                }
            } else if is_dispatched_upstream {
                // DD:DQ-304 — Run Stage 1 publish for registered satellite upstream publishers.
                let pred_docs: Vec<Doc> = work_examples
                    .iter()
                    .map(|eg| eg.predicted.clone())
                    .collect();
                let seed = derive_step_seed(options.seed, name, &pred_docs, sgd.as_deref());
                let res = {
                    let pipe = self.get_pipe_mut(name)?;
                    match options.dispatch {
                        Some(reg) => {
                            reg.begin_upstream_batch(pipe, &work_examples, comp_drop, seed)
                        }
                        None => Ok(None),
                    }
                };
                match res {
                    Ok(Some(true)) => {
                        pending_upstreams.push(name.clone());
                    }
                    Ok(_) => {}
                    Err(err) => {
                        clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                        clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                        return Err(err);
                    }
                }
                if is_annotating {
                    let pipe = self.get_pipe(name)?;
                    if let Err(err) = annotate_examples_with_pipe(pipe, &mut work_examples) {
                        clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                        clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                        return Err(err);
                    }
                }
            } else {
                let step_res = {
                    let pipe = self.get_pipe_mut(name)?;
                    update_pipe_dispatched(
                        pipe,
                        &work_examples,
                        comp_drop,
                        sgd.as_deref_mut(),
                        losses.as_deref_mut(),
                        options.dispatch,
                    )
                };
                if let Err(err) = step_res {
                    clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                    clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                    return Err(err);
                }
                if is_annotating {
                    let pipe = self.get_pipe(name)?;
                    if let Err(err) = annotate_examples_with_pipe(pipe, &mut work_examples) {
                        clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                        clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                        return Err(err);
                    }
                }
            }
        }

        // Stage 2: collect listener gradients and backpropagate through upstream Tok2Vecs.
        while let Some((t2v_name, handle)) = pending_tok2vecs.pop() {
            let pipe = self.get_pipe_mut(&t2v_name)?;
            if let Some(t2v) = pipe.as_any_mut().downcast_mut::<Tok2Vec>()
                && let Err(err) =
                    finish_tok2vec_batch(t2v, handle, sgd.as_deref_mut(), losses.as_deref_mut())
            {
                clear_all_pending_tok2vecs(self, &pending_tok2vecs)?;
                clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                return Err(err);
            }
        }

        // Stage 2b: collect listener gradients and backpropagate through registered upstream publishers (DQ-304).
        if let Some(reg) = options.dispatch {
            while let Some(up_name) = pending_upstreams.pop() {
                let pipe = self.get_pipe_mut(&up_name)?;
                if let Err(err) =
                    reg.finish_upstream_batch(pipe, sgd.as_deref_mut(), losses.as_deref_mut())
                {
                    clear_all_pending_upstreams(self, &pending_upstreams, options.dispatch)?;
                    return Err(err);
                }
            }
        }

        // Advance optimizer hyperparameter schedules exactly once per minibatch (DQ-199).
        if let Some(opt) = sgd {
            opt.step_schedules();
        }
        Ok(())
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
        exclude: &[&str],
    ) -> Result<()> {
        let options = RehearseOptions {
            seed: None,
            exclude,
            dispatch: None,
        };
        self.rehearse_with_options(examples, sgd, losses, &options)
    }

    fn rehearse_with_options(
        &mut self,
        examples: &[Example],
        mut sgd: Option<&mut Optimizer>,
        mut losses: Option<&mut BTreeMap<String, f64>>,
        options: &RehearseOptions<'_>,
    ) -> Result<()> {
        if examples.is_empty() {
            return Ok(());
        }
        let exclude_set: BTreeSet<&str> = options.exclude.iter().copied().collect();
        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();
        let mut work_examples: Vec<Example> = examples.to_vec();

        for name in &active_names {
            let is_upstream = {
                let pipe = self.get_pipe(name)?;
                pipe.as_any().downcast_ref::<Tok2Vec>().is_some()
                    || options
                        .dispatch
                        .is_some_and(|reg| reg.has_upstream_batch(pipe))
            };

            if !exclude_set.contains(name.as_str()) {
                let pipe = self.get_pipe_mut(name)?;
                rehearse_pipe_dispatched(
                    pipe,
                    &work_examples,
                    sgd.as_deref_mut(),
                    losses.as_deref_mut(),
                    options.dispatch,
                )?;
            }

            // Populate doc representations on work_examples after upstream Tok2Vec/Transformer so downstream listeners can rehearse.
            if is_upstream {
                let pipe = self.get_pipe(name)?;
                annotate_examples_with_pipe(pipe, &mut work_examples)?;
            }
        }

        if let Some(opt) = sgd {
            opt.step_schedules();
        }
        Ok(())
    }

    fn evaluate(&self, examples: &[Example]) -> Result<ScoreMap> {
        let options = EvaluateOptions::default();
        self.evaluate_with_options(examples, &options)
    }

    fn evaluate_with_options(
        &self,
        examples: &[Example],
        options: &EvaluateOptions<'_>,
    ) -> Result<ScoreMap> {
        let (eval_examples, speed) = run_evaluation_pipeline(self, examples)?;
        let mut total = ScoreMap::new();
        total.extend(self.tokenizer().score(&eval_examples)?);

        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();
        for name in &active_names {
            let pipe = self.get_pipe(name)?;
            let custom = options.scorers.get(name);
            let comp_scores =
                score_pipe_dispatched(pipe, &eval_examples, custom, options.dispatch)?;
            total.extend(comp_scores);
        }
        total.insert(String::from("speed"), ScoreValue::Scalar(speed));
        Ok(total)
    }

    fn evaluate_per_component(&self, examples: &[Example]) -> Result<BTreeMap<String, ScoreMap>> {
        let options = EvaluateOptions::default();
        self.evaluate_per_component_with_options(examples, &options)
    }

    fn evaluate_per_component_with_options(
        &self,
        examples: &[Example],
        options: &EvaluateOptions<'_>,
    ) -> Result<BTreeMap<String, ScoreMap>> {
        let (eval_examples, speed) = run_evaluation_pipeline(self, examples)?;
        let mut per_comp: BTreeMap<String, ScoreMap> = BTreeMap::new();

        let mut tok_scores = self.tokenizer().score(&eval_examples)?;
        tok_scores.insert(String::from("speed"), ScoreValue::Scalar(speed));
        per_comp.insert(String::from("tokenizer"), tok_scores);

        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();
        for name in &active_names {
            let pipe = self.get_pipe(name)?;
            let custom = options.scorers.get(name);
            let comp_scores =
                score_pipe_dispatched(pipe, &eval_examples, custom, options.dispatch)?;
            per_comp.insert(name.clone(), comp_scores);
        }
        Ok(per_comp)
    }
}

// =============================================================================
// Free-function entry points (`DQ-200`)
// =============================================================================

/// Free-function entry point mirroring [`LanguageTrainingExt::initialize`] (`DQ-200`).
pub fn initialize_language(
    nlp: &mut Language,
    examples: &[Example],
    sgd: Option<Optimizer>,
    seed: u64,
) -> Result<Optimizer> {
    LanguageTrainingExt::initialize(nlp, examples, sgd, seed)
}

/// Free-function entry point mirroring [`LanguageTrainingExt::resume_training`] (`DQ-200`).
pub fn resume_training_language(
    nlp: &mut Language,
    sgd: Option<Optimizer>,
    seed: u64,
) -> Result<Optimizer> {
    LanguageTrainingExt::resume_training(nlp, sgd, seed)
}

/// Free-function entry point mirroring [`LanguageTrainingExt::update`] (`DQ-200`).
pub fn update_language(
    nlp: &mut Language,
    examples: &[Example],
    drop: f32,
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
    exclude: &[&str],
    annotates: &[&str],
) -> Result<()> {
    LanguageTrainingExt::update(nlp, examples, drop, sgd, losses, exclude, annotates)
}

/// Free-function entry point mirroring [`LanguageTrainingExt::rehearse`] (`DQ-200`).
pub fn rehearse_language(
    nlp: &mut Language,
    examples: &[Example],
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
    exclude: &[&str],
) -> Result<()> {
    LanguageTrainingExt::rehearse(nlp, examples, sgd, losses, exclude)
}

/// Free-function entry point mirroring [`LanguageTrainingExt::evaluate`] (`DQ-200`).
pub fn evaluate_language(nlp: &Language, examples: &[Example]) -> Result<ScoreMap> {
    LanguageTrainingExt::evaluate(nlp, examples)
}

/// Free-function entry point mirroring [`LanguageTrainingExt::evaluate_per_component`] (`DQ-200`).
pub fn evaluate_language_per_component(
    nlp: &Language,
    examples: &[Example],
) -> Result<BTreeMap<String, ScoreMap>> {
    LanguageTrainingExt::evaluate_per_component(nlp, examples)
}
