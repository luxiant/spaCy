//! Layer 7 extension traits resolving the Rust orphan rule for lower-layer types and
//! explicit, global-singleton-free [`TrainingDispatchRegistry`] (`DQ-176`, `DQ-181`).

use std::any::TypeId;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_infra::config::ConfigSection;
use spacy_infra::error::Result;
use spacy_infra::registry::RegistryHub;
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_language::tokenizer::DocTokenizer;
use spacy_ml::parser_internals::{StateClass, TransitionSystem};
use spacy_ml::pipeline::TrainablePipe;
use spacy_ml::thinc::model::{Model, ThincValue};
use spacy_rules::lookups::Lookups;
use spacy_tensor::{CpuOps, Ops};

use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::registry::ScorerFn;
use crate::scorer::{ScoreMap, score_tokenization};

// DD:DQ-176 — Define 5 Layer 7 extension traits and explicit TrainingDispatchRegistry using Pipe::as_any/as_any_mut without global singletons.
// DD:DQ-181 — Return neutral Result<ScoreMap> from ScorablePipe, TokenizerScoringExt, and LanguageTrainingExt::evaluate.
// DD:DQ-231 — Generalize TokenizerScoringExt and score_tokenizer over all DocTokenizer implementations.

/// Layer 7 scoring extension trait for pipeline components (`DQ-176`, `DQ-181`).
pub trait ScorablePipe: Send + Sync {
    /// Score this component against a slice of [`Example`] pairs.
    fn score(&self, examples: &[Example]) -> Result<ScoreMap>;
}

/// Layer 7 training and evaluation extension trait for trainable pipeline components (`DQ-176`).
pub trait TrainableComponent: ScorablePipe {
    /// Initialize labels, dimensions, and model weights from sample `examples`.
    fn initialize(&mut self, examples: &[Example], nlp: Option<&Language>, seed: u64)
    -> Result<()>;

    /// Prepare an already-initialized component to resume training.
    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        Ok(())
    }

    /// Perform one training update step over `examples`, accumulating per-component losses.
    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()>;

    /// Optional rehearsal step to prevent catastrophic forgetting on unlabeled/baseline examples.
    fn rehearse(
        &mut self,
        _examples: &[Example],
        _sgd: Option<&mut Optimizer>,
        _losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Compute `(loss, d_scores)` given gold `examples` and forward-pass `scores`.
    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)>;

    /// Apply accumulated gradients in this component's model using `sgd`.
    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()>;
}

/// Layer 7 dynamic oracle contract extending [`TransitionSystem`] for parser/NER training (`DQ-176`).
pub trait TransitionOracle: TransitionSystem {
    /// Component-specific compiled gold state for one example.
    type GoldState: Send + Sync;

    /// Preprocess a training [`Example`] prior to oracle initialization (returns `None` to skip).
    fn preprocess_gold(&self, example: &Example) -> Result<Option<Example>> {
        Ok(Some(example.clone()))
    }

    /// Compile per-example oracle gold states for a batch of examples.
    fn init_gold_batch(&self, examples: &[Example]) -> Result<Vec<Self::GoldState>>;

    /// Compute the dynamic oracle cost of applying `action_idx` from `state` given `gold`.
    fn get_cost(
        &self,
        state: &StateClass,
        gold: &Self::GoldState,
        action_idx: usize,
    ) -> Result<f32>;
}

/// Layer 7 tokenization scoring extension trait for any [`DocTokenizer`] (`DQ-176`, `DQ-181`, `DQ-231`).
pub trait TokenizerScoringExt {
    /// Compute tokenization accuracy and character-span PRF over `examples`.
    fn score(&self, examples: &[Example]) -> Result<ScoreMap>;
}

impl<T: DocTokenizer + ?Sized> TokenizerScoringExt for T {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_tokenizer(self, examples)
    }
}

/// Free-function entry point mirroring [`TokenizerScoringExt::score`] (`DQ-231`).
pub fn score_tokenizer<T: DocTokenizer + ?Sized>(
    _tokenizer: &T,
    examples: &[Example],
) -> Result<ScoreMap> {
    Ok(score_tokenization(examples))
}

/// Options controlling [`LanguageTrainingExt::initialize_with_options`] (`DQ-199`).
#[derive(Debug, Default)]
pub struct InitializeOptions<'a> {
    /// Optional pre-constructed [`Optimizer`] (defaults to [`LanguageTrainingExt::create_optimizer`]).
    pub sgd: Option<Optimizer>,
    /// Deterministic initialization seed (default `0`).
    pub seed: u64,
    /// Optional explicit [`TrainingDispatchRegistry`] taking priority over built-in dispatch.
    pub dispatch: Option<&'a TrainingDispatchRegistry>,
    /// Optional external [`Lookups`] injected into rule-based [`spacy_rules::pipeline::Lemmatizer`].
    pub lookups: Option<Lookups>,
}

/// Options controlling [`LanguageTrainingExt::update_with_options`] (`DQ-199`).
#[derive(Debug, Default)]
pub struct UpdateOptions<'a> {
    /// Default dropout rate applied across updated components (`[0.0, 1.0)`).
    pub drop: f32,
    /// Optional explicit per-batch PRNG seed override.
    pub seed: Option<u64>,
    /// Component names excluded from weight updates during this step.
    pub exclude: &'a [&'a str],
    /// Component names whose predictions annotate working `Doc`s before downstream components run.
    pub annotates: &'a [&'a str],
    /// Optional per-component configuration overrides (e.g., `"drop"`).
    pub component_cfg: BTreeMap<String, ConfigSection>,
    /// Optional explicit [`TrainingDispatchRegistry`] taking priority over built-in dispatch.
    pub dispatch: Option<&'a TrainingDispatchRegistry>,
}

/// Options controlling [`LanguageTrainingExt::rehearse_with_options`] (`DQ-199`).
#[derive(Debug, Default)]
pub struct RehearseOptions<'a> {
    /// Optional explicit per-batch PRNG seed override.
    pub seed: Option<u64>,
    /// Component names excluded from rehearsal during this step.
    pub exclude: &'a [&'a str],
    /// Optional explicit [`TrainingDispatchRegistry`] taking priority over built-in dispatch.
    pub dispatch: Option<&'a TrainingDispatchRegistry>,
}

/// Options controlling [`LanguageTrainingExt::evaluate_with_options`] and
/// [`LanguageTrainingExt::evaluate_per_component_with_options`] (`DQ-199`).
#[derive(Debug, Default)]
pub struct EvaluateOptions<'a> {
    /// Optional per-component custom `@scorers` overrides (keyed by component name).
    pub scorers: BTreeMap<String, ScorerFn>,
    /// Optional explicit [`TrainingDispatchRegistry`] taking priority over built-in dispatch.
    pub dispatch: Option<&'a TrainingDispatchRegistry>,
}

/// Layer 7 training and evaluation extension trait for [`Language`] (`DQ-176`, `DQ-181`, `DQ-199`).
pub trait LanguageTrainingExt {
    /// Construct a default [`Optimizer`] for this pipeline (`DQ-199`).
    fn create_optimizer(&self) -> Result<Optimizer>;

    /// Initialize all active components in the pipeline and return a ready [`Optimizer`].
    fn initialize(
        &mut self,
        examples: &[Example],
        sgd: Option<Optimizer>,
        seed: u64,
    ) -> Result<Optimizer>;

    /// Initialize all active components using explicit [`InitializeOptions`].
    fn initialize_with_options(
        &mut self,
        examples: &[Example],
        options: InitializeOptions<'_>,
    ) -> Result<Optimizer>;

    /// Resume training on an already-initialized pipeline and return an [`Optimizer`].
    fn resume_training(&mut self, sgd: Option<Optimizer>, seed: u64) -> Result<Optimizer>;

    /// Resume training on an already-initialized pipeline using an optional [`TrainingDispatchRegistry`].
    fn resume_training_with_options(
        &mut self,
        sgd: Option<Optimizer>,
        seed: u64,
        dispatch: Option<&TrainingDispatchRegistry>,
    ) -> Result<Optimizer>;

    /// Run one pipeline update step over `examples`.
    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
        exclude: &[&str],
        annotates: &[&str],
    ) -> Result<()>;

    /// Run one pipeline update step using explicit [`UpdateOptions`].
    fn update_with_options(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
        options: &UpdateOptions<'_>,
    ) -> Result<()>;

    /// Run one rehearsal step over `examples`.
    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
        exclude: &[&str],
    ) -> Result<()>;

    /// Run one rehearsal step using explicit [`RehearseOptions`].
    fn rehearse_with_options(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
        options: &RehearseOptions<'_>,
    ) -> Result<()>;

    /// Evaluate the pipeline over `examples`, returning a neutral [`ScoreMap`].
    fn evaluate(&self, examples: &[Example]) -> Result<ScoreMap>;

    /// Evaluate the pipeline over `examples` using explicit [`EvaluateOptions`].
    fn evaluate_with_options(
        &self,
        examples: &[Example],
        options: &EvaluateOptions<'_>,
    ) -> Result<ScoreMap>;

    /// Evaluate the pipeline returning individual per-component [`ScoreMap`]s keyed by name (`DQ-199`).
    fn evaluate_per_component(&self, examples: &[Example]) -> Result<BTreeMap<String, ScoreMap>>;

    /// Evaluate per-component scores using explicit [`EvaluateOptions`] (`DQ-199`).
    fn evaluate_per_component_with_options(
        &self,
        examples: &[Example],
        options: &EvaluateOptions<'_>,
    ) -> Result<BTreeMap<String, ScoreMap>>;
}

type ScoreDispatchFn = Arc<dyn Fn(&dyn Pipe, &[Example]) -> Result<ScoreMap> + Send + Sync>;
type InitDispatchFn =
    Arc<dyn Fn(&mut dyn Pipe, &[Example], Option<&Language>, u64) -> Result<()> + Send + Sync>;
type ResumeDispatchFn = Arc<dyn Fn(&mut dyn Pipe, u64) -> Result<()> + Send + Sync>;
type UpdateDispatchFn = Arc<
    dyn Fn(
            &mut dyn Pipe,
            &[Example],
            f32,
            Option<&mut Optimizer>,
            Option<&mut BTreeMap<String, f64>>,
        ) -> Result<()>
        + Send
        + Sync,
>;
type RehearseDispatchFn = Arc<
    dyn Fn(
            &mut dyn Pipe,
            &[Example],
            Option<&mut Optimizer>,
            Option<&mut BTreeMap<String, f64>>,
        ) -> Result<()>
        + Send
        + Sync,
>;
type FinishDispatchFn = Arc<dyn Fn(&mut dyn Pipe, &mut Optimizer) -> Result<()> + Send + Sync>;
type ModelRefDispatchFn = Arc<dyn for<'p> Fn(&'p dyn Pipe) -> Option<&'p Model> + Send + Sync>;
type ModelAndOpsMutDispatchFn =
    Arc<dyn for<'p> Fn(&'p mut dyn Pipe) -> Option<(&'p mut Model, Arc<dyn Ops>)> + Send + Sync>;
type SetOpsDispatchFn = Arc<dyn Fn(&mut dyn Pipe, Arc<dyn Ops>) -> bool + Send + Sync>;
type AddLabelDispatchFn = Arc<dyn Fn(&mut dyn Pipe, &str) -> Result<usize> + Send + Sync>;
type UpstreamBeginBatchFn =
    Arc<dyn Fn(&mut dyn Pipe, &[Example], f32, u64) -> Result<bool> + Send + Sync>;
type UpstreamFinishBatchFn = Arc<
    dyn Fn(&mut dyn Pipe, Option<&mut Optimizer>, Option<&mut BTreeMap<String, f64>>) -> Result<()>
        + Send
        + Sync,
>;
type UpstreamClearBatchFn = Arc<dyn Fn(&mut dyn Pipe) -> Result<()> + Send + Sync>;
type UpstreamReadyFn = Arc<dyn Fn(&dyn Pipe) -> bool + Send + Sync>;
type ListenerConnectorFn = Arc<dyn Fn(&mut Language) -> Result<()> + Send + Sync>;
type ComponentInitSectionFn =
    Arc<dyn Fn(&mut dyn Pipe, &ConfigSection, &RegistryHub) -> Result<()> + Send + Sync>;

struct TrainableHandlers {
    init: InitDispatchFn,
    resume: ResumeDispatchFn,
    update: UpdateDispatchFn,
    rehearse: RehearseDispatchFn,
    finish_update: FinishDispatchFn,
}

struct TrainablePipeHooks {
    model_ref: ModelRefDispatchFn,
    model_and_ops_mut: ModelAndOpsMutDispatchFn,
    set_ops: SetOpsDispatchFn,
    add_label: AddLabelDispatchFn,
}

struct UpstreamBatchHooks {
    begin_batch: UpstreamBeginBatchFn,
    finish_batch: UpstreamFinishBatchFn,
    clear_batch: UpstreamClearBatchFn,
    is_initialized: UpstreamReadyFn,
}

/// Explicit, `Send + Sync`, global-singleton-free dispatch registry connecting type-erased
/// `Box<dyn Pipe>` components inside [`Language`] to Layer 7 [`ScorablePipe`] and
/// [`TrainableComponent`] implementations via `Pipe::as_any` / `Pipe::as_any_mut` (`DQ-176`).
#[derive(Default)]
pub struct TrainingDispatchRegistry {
    scorers: BTreeMap<TypeId, ScoreDispatchFn>,
    trainables: BTreeMap<TypeId, TrainableHandlers>,
    pipe_hooks: BTreeMap<TypeId, TrainablePipeHooks>,
    upstream_hooks: BTreeMap<TypeId, UpstreamBatchHooks>,
    listener_connectors: Vec<ListenerConnectorFn>,
    component_init_sections: BTreeMap<TypeId, ComponentInitSectionFn>,
}

impl fmt::Debug for TrainingDispatchRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrainingDispatchRegistry")
            .field("n_scorers", &self.scorers.len())
            .field("n_trainables", &self.trainables.len())
            .field("n_pipe_hooks", &self.pipe_hooks.len())
            .field("n_upstream_hooks", &self.upstream_hooks.len())
            .field("n_listener_connectors", &self.listener_connectors.len())
            .field(
                "n_component_init_sections",
                &self.component_init_sections.len(),
            )
            .finish()
    }
}

impl TrainingDispatchRegistry {
    /// Construct an empty [`TrainingDispatchRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a [`Pipe`] concrete type implementing [`ScorablePipe`].
    pub fn register_scorable<T: Pipe + ScorablePipe + 'static>(&mut self) {
        self.scorers.insert(
            TypeId::of::<T>(),
            Arc::new(|pipe, examples| {
                let Some(concrete) = pipe.as_any().downcast_ref::<T>() else {
                    return Ok(ScoreMap::new());
                };
                concrete.score(examples)
            }),
        );
    }

    /// Register a [`Pipe`] concrete type implementing [`TrainableComponent`] (also registers it
    /// as a [`ScorablePipe`]).
    pub fn register_trainable<T: Pipe + TrainableComponent + 'static>(&mut self) {
        self.register_scorable::<T>();
        self.trainables.insert(
            TypeId::of::<T>(),
            TrainableHandlers {
                init: Arc::new(|pipe, examples, nlp, seed| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.initialize(examples, nlp, seed)?;
                    }
                    Ok(())
                }),
                resume: Arc::new(|pipe, seed| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.resume_training(seed)?;
                    }
                    Ok(())
                }),
                update: Arc::new(|pipe, examples, drop, sgd, losses| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.update(examples, drop, sgd, losses)?;
                    }
                    Ok(())
                }),
                rehearse: Arc::new(|pipe, examples, sgd, losses| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.rehearse(examples, sgd, losses)?;
                    }
                    Ok(())
                }),
                finish_update: Arc::new(|pipe, sgd| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.finish_update(sgd)?;
                    }
                    Ok(())
                }),
            },
        );
    }

    /// Register a [`TrainablePipe`] concrete type implementing [`TrainableComponent`] (`DQ-263`).
    ///
    /// In addition to [`Self::register_trainable`], registers model inspection, `Ops` injection,
    /// EMA mutable model access, and label registration hooks so external satellite components
    /// participate in `connect_tok2vec_listeners_with`, `set_pipeline_ops_with`,
    /// `with_pipeline_averages_with_dispatch`, `init_tok2vec`, and `init_labels`.
    pub fn register_trainable_pipe<T: TrainablePipe + TrainableComponent + 'static>(&mut self) {
        // DD:DQ-263 — Register external TrainablePipe model, Ops, EMA, and add_label hooks on TrainingDispatchRegistry.
        self.register_trainable::<T>();
        self.pipe_hooks.insert(
            TypeId::of::<T>(),
            TrainablePipeHooks {
                model_ref: Arc::new(|pipe| {
                    pipe.as_any().downcast_ref::<T>().map(TrainablePipe::model)
                }),
                model_and_ops_mut: Arc::new(|pipe| {
                    let concrete = pipe.as_any_mut().downcast_mut::<T>()?;
                    let ops: Arc<dyn Ops> = concrete
                        .ops_arc()
                        .unwrap_or_else(|| Arc::new(CpuOps::new()));
                    Some((concrete.model_mut(), ops))
                }),
                set_ops: Arc::new(|pipe, ops| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.set_ops(ops);
                        true
                    } else {
                        false
                    }
                }),
                add_label: Arc::new(|pipe, label| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        concrete.add_label(label)
                    } else {
                        Ok(0)
                    }
                }),
            },
        );
    }

    /// Return `true` if `pipe`'s runtime concrete type has registered [`TrainablePipe`] hooks (`DQ-263`).
    #[must_use]
    pub fn has_pipe_hooks(&self, pipe: &dyn Pipe) -> bool {
        self.pipe_hooks.contains_key(&pipe.as_any().type_id())
    }

    /// Borrow the underlying [`Model`] of a registered external [`TrainablePipe`] (`DQ-263`).
    #[must_use]
    pub fn model_ref<'p>(&self, pipe: &'p dyn Pipe) -> Option<&'p Model> {
        let hooks = self.pipe_hooks.get(&pipe.as_any().type_id())?;
        (hooks.model_ref)(pipe)
    }

    /// Mutably borrow both [`Model`] and [`Arc<dyn Ops>`] of a registered external [`TrainablePipe`] (`DQ-263`).
    #[must_use]
    pub fn model_and_ops_mut<'p>(
        &self,
        pipe: &'p mut dyn Pipe,
    ) -> Option<(&'p mut Model, Arc<dyn Ops>)> {
        let type_id = pipe.as_any().type_id();
        let hooks = self.pipe_hooks.get(&type_id)?;
        (hooks.model_and_ops_mut)(pipe)
    }

    /// Replace the [`Ops`] backend of a registered external [`TrainablePipe`], returning `true` if handled (`DQ-263`).
    pub fn set_pipe_ops(&self, pipe: &mut dyn Pipe, ops: Arc<dyn Ops>) -> bool {
        let type_id = pipe.as_any().type_id();
        let Some(hooks) = self.pipe_hooks.get(&type_id) else {
            return false;
        };
        (hooks.set_ops)(pipe, ops)
    }

    /// Dispatch [`TrainablePipe::add_label`] for a registered external [`TrainablePipe`], returning `Ok(None)` if unregistered (`DQ-263`).
    pub fn add_label_pipe(&self, pipe: &mut dyn Pipe, label: &str) -> Result<Option<usize>> {
        let type_id = pipe.as_any().type_id();
        let Some(hooks) = self.pipe_hooks.get(&type_id) else {
            return Ok(None);
        };
        Ok(Some((hooks.add_label)(pipe, label)?))
    }

    /// Return `true` if `pipe`'s runtime concrete type is registered as scorable.
    #[must_use]
    pub fn has_scorable(&self, pipe: &dyn Pipe) -> bool {
        self.scorers.contains_key(&pipe.as_any().type_id())
    }

    /// Return `true` if `pipe`'s runtime concrete type is registered as trainable.
    #[must_use]
    pub fn has_trainable(&self, pipe: &dyn Pipe) -> bool {
        self.trainables.contains_key(&pipe.as_any().type_id())
    }

    /// Dispatch [`ScorablePipe::score`] for `pipe`, returning `Ok(None)` if unregistered.
    pub fn score_pipe(&self, pipe: &dyn Pipe, examples: &[Example]) -> Result<Option<ScoreMap>> {
        let Some(handler) = self.scorers.get(&pipe.as_any().type_id()) else {
            return Ok(None);
        };
        Ok(Some(handler(pipe, examples)?))
    }

    /// Dispatch [`TrainableComponent::initialize`] for `pipe`, returning `Ok(true)` if dispatched.
    pub fn initialize_pipe(
        &self,
        pipe: &mut dyn Pipe,
        examples: &[Example],
        nlp: Option<&Language>,
        seed: u64,
    ) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(handlers) = self.trainables.get(&type_id) else {
            return Ok(false);
        };
        (handlers.init)(pipe, examples, nlp, seed)?;
        Ok(true)
    }

    /// Dispatch [`TrainableComponent::resume_training`] for `pipe`, returning `Ok(true)` if dispatched.
    pub fn resume_training_pipe(&self, pipe: &mut dyn Pipe, seed: u64) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(handlers) = self.trainables.get(&type_id) else {
            return Ok(false);
        };
        (handlers.resume)(pipe, seed)?;
        Ok(true)
    }

    /// Dispatch [`TrainableComponent::update`] for `pipe`, returning `Ok(true)` if dispatched.
    pub fn update_pipe(
        &self,
        pipe: &mut dyn Pipe,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(handlers) = self.trainables.get(&type_id) else {
            return Ok(false);
        };
        (handlers.update)(pipe, examples, drop, sgd, losses)?;
        Ok(true)
    }

    /// Dispatch [`TrainableComponent::rehearse`] for `pipe`, returning `Ok(true)` if dispatched.
    pub fn rehearse_pipe(
        &self,
        pipe: &mut dyn Pipe,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(handlers) = self.trainables.get(&type_id) else {
            return Ok(false);
        };
        (handlers.rehearse)(pipe, examples, sgd, losses)?;
        Ok(true)
    }

    /// Dispatch [`TrainableComponent::finish_update`] for `pipe`, returning `Ok(true)` if dispatched.
    pub fn finish_update_pipe(&self, pipe: &mut dyn Pipe, sgd: &mut Optimizer) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(handlers) = self.trainables.get(&type_id) else {
            return Ok(false);
        };
        (handlers.finish_update)(pipe, sgd)?;
        Ok(true)
    }

    /// Register two-stage upstream publish/collect/clear batch hooks for an external upstream
    /// component type `T` (such as a satellite transformer encoder) (`DQ-304`).
    pub fn register_upstream_batch<T, FB, FF, FC, FR>(
        &mut self,
        begin_batch: FB,
        finish_batch: FF,
        clear_batch: FC,
        is_initialized: FR,
    ) where
        T: Pipe + 'static,
        FB: Fn(&mut T, &[Example], f32, u64) -> Result<bool> + Send + Sync + 'static,
        FF: Fn(&mut T, Option<&mut Optimizer>, Option<&mut BTreeMap<String, f64>>) -> Result<()>
            + Send
            + Sync
            + 'static,
        FC: Fn(&mut T) -> Result<()> + Send + Sync + 'static,
        FR: Fn(&T) -> bool + Send + Sync + 'static,
    {
        // DD:DQ-304 — Register two-stage upstream publish/collect/clear batch hooks on TrainingDispatchRegistry for satellite upstream encoders.
        self.upstream_hooks.insert(
            TypeId::of::<T>(),
            UpstreamBatchHooks {
                begin_batch: Arc::new(move |pipe, examples, drop, seed| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        return begin_batch(concrete, examples, drop, seed);
                    }
                    Ok(false)
                }),
                finish_batch: Arc::new(move |pipe, sgd, losses| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        finish_batch(concrete, sgd, losses)?;
                    }
                    Ok(())
                }),
                clear_batch: Arc::new(move |pipe| {
                    if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                        clear_batch(concrete)?;
                    }
                    Ok(())
                }),
                is_initialized: Arc::new(move |pipe| {
                    pipe.as_any()
                        .downcast_ref::<T>()
                        .is_some_and(&is_initialized)
                }),
            },
        );
    }

    /// Return `true` if `pipe`'s concrete type has registered two-stage upstream batch hooks (`DQ-304`).
    #[must_use]
    pub fn has_upstream_batch(&self, pipe: &dyn Pipe) -> bool {
        self.upstream_hooks.contains_key(&pipe.as_any().type_id())
    }

    /// Return `true` if `pipe` is a registered upstream publisher whose model is initialized (`DQ-304`).
    #[must_use]
    pub fn is_upstream_initialized(&self, pipe: &dyn Pipe) -> bool {
        let Some(hooks) = self.upstream_hooks.get(&pipe.as_any().type_id()) else {
            return false;
        };
        (hooks.is_initialized)(pipe)
    }

    /// Execute Stage 1 (`begin_batch`) for a registered upstream publisher, returning `Ok(None)`
    /// when `pipe` is not registered as an upstream publisher (`DQ-304`).
    pub fn begin_upstream_batch(
        &self,
        pipe: &mut dyn Pipe,
        examples: &[Example],
        drop: f32,
        seed: u64,
    ) -> Result<Option<bool>> {
        let type_id = pipe.as_any().type_id();
        let Some(hooks) = self.upstream_hooks.get(&type_id) else {
            return Ok(None);
        };
        Ok(Some((hooks.begin_batch)(pipe, examples, drop, seed)?))
    }

    /// Execute Stage 2 (`finish_batch`) for a registered upstream publisher (`DQ-304`).
    pub fn finish_upstream_batch(
        &self,
        pipe: &mut dyn Pipe,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(hooks) = self.upstream_hooks.get(&type_id) else {
            return Ok(false);
        };
        (hooks.finish_batch)(pipe, sgd, losses)?;
        Ok(true)
    }

    /// Clear pending Stage 1/Stage 2 batch state on a registered upstream publisher (`DQ-304`).
    pub fn clear_upstream_batch(&self, pipe: &mut dyn Pipe) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(hooks) = self.upstream_hooks.get(&type_id) else {
            return Ok(false);
        };
        (hooks.clear_batch)(pipe)?;
        Ok(true)
    }

    /// Register an explicit listener-wiring callback invoked alongside `connect_tok2vec_listeners_with`
    /// during `initialize_with_options`, `resume_training_with_options`, and `init_nlp_with_options` (`DQ-304`).
    pub fn register_listener_connector<F>(&mut self, connector: F)
    where
        F: Fn(&mut Language) -> Result<()> + Send + Sync + 'static,
    {
        self.listener_connectors.push(Arc::new(connector));
    }

    /// Invoke all registered listener connectors on `nlp` in deterministic registration order (`DQ-304`).
    pub fn connect_listeners(&self, nlp: &mut Language) -> Result<()> {
        for connector in &self.listener_connectors {
            connector(nlp)?;
        }
        Ok(())
    }

    /// Register a custom `[initialize.components.<name>]` section handler for concrete type `T` (`DQ-304`).
    pub fn register_component_init_section<T, F>(&mut self, handler: F)
    where
        T: Pipe + 'static,
        F: Fn(&mut T, &ConfigSection, &RegistryHub) -> Result<()> + Send + Sync + 'static,
    {
        self.component_init_sections.insert(
            TypeId::of::<T>(),
            Arc::new(move |pipe, sec, hub| {
                if let Some(concrete) = pipe.as_any_mut().downcast_mut::<T>() {
                    handler(concrete, sec, hub)?;
                }
                Ok(())
            }),
        );
    }

    /// Return `true` if `pipe`'s concrete type has a registered custom `[initialize.components.<name>]` handler (`DQ-304`).
    #[must_use]
    pub fn has_component_init_section(&self, pipe: &dyn Pipe) -> bool {
        self.component_init_sections
            .contains_key(&pipe.as_any().type_id())
    }

    /// Invoke the registered `[initialize.components.<name>]` handler for `pipe`, returning `Ok(true)` if handled (`DQ-304`).
    pub fn apply_component_init_section(
        &self,
        pipe: &mut dyn Pipe,
        sec: &ConfigSection,
        hub: &RegistryHub,
    ) -> Result<bool> {
        let type_id = pipe.as_any().type_id();
        let Some(handler) = self.component_init_sections.get(&type_id) else {
            return Ok(false);
        };
        handler(pipe, sec, hub)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;

    use spacy_core::tokens::doc::Doc;
    use spacy_ml::blank;

    use crate::optimizer::{AdamConfig, Optimizer};
    use crate::scorer::ScoreValue;

    use super::*;

    #[derive(Debug)]
    struct CustomTrainablePipe {
        name: String,
        updates: usize,
        initialized: bool,
    }

    impl Pipe for CustomTrainablePipe {
        fn name(&self) -> &str {
            &self.name
        }

        fn call(&self, _doc: &mut Doc) -> Result<()> {
            Ok(())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    impl ScorablePipe for CustomTrainablePipe {
        fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
            let mut m = ScoreMap::new();
            m.insert(String::from("custom_score"), ScoreValue::Scalar(1.0));
            Ok(m)
        }
    }

    impl TrainableComponent for CustomTrainablePipe {
        fn initialize(
            &mut self,
            _examples: &[Example],
            _nlp: Option<&Language>,
            _seed: u64,
        ) -> Result<()> {
            self.initialized = true;
            Ok(())
        }

        fn update(
            &mut self,
            _examples: &[Example],
            _drop: f32,
            _sgd: Option<&mut Optimizer>,
            losses: Option<&mut BTreeMap<String, f64>>,
        ) -> Result<()> {
            self.updates += 1;
            if let Some(loss_map) = losses {
                *loss_map.entry(self.name.clone()).or_insert(0.0) += 0.25;
            }
            Ok(())
        }

        fn get_loss(
            &self,
            _examples: &[Example],
            scores: &ThincValue,
        ) -> Result<(f64, ThincValue)> {
            Ok((0.25, scores.clone()))
        }

        fn finish_update(&mut self, _sgd: &mut Optimizer) -> Result<()> {
            Ok(())
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn dispatch_registry_is_send_sync_and_dispatches_custom_pipe() {
        assert_send_sync::<TrainingDispatchRegistry>();

        let nlp = blank("xx").unwrap();
        let doc = nlp.make_doc("hello world").unwrap();
        let ex = Example::new(doc.clone(), doc).unwrap();

        // TokenizerScoringExt and score_tokenizer work on &dyn DocTokenizer and concrete Tokenizer.
        let tok_scores = nlp.tokenizer().score(std::slice::from_ref(&ex)).unwrap();
        assert_eq!(
            tok_scores.get("token_acc").and_then(ScoreValue::as_f64),
            Some(1.0)
        );
        let free_dyn = score_tokenizer(nlp.tokenizer(), std::slice::from_ref(&ex)).unwrap();
        assert_eq!(
            free_dyn.get("token_acc").and_then(ScoreValue::as_f64),
            Some(1.0)
        );
        let free_concrete =
            score_tokenizer(nlp.default_tokenizer().unwrap(), std::slice::from_ref(&ex)).unwrap();
        assert_eq!(
            free_concrete.get("token_acc").and_then(ScoreValue::as_f64),
            Some(1.0)
        );

        let mut reg = TrainingDispatchRegistry::new();
        reg.register_trainable::<CustomTrainablePipe>();

        let mut boxed: Box<dyn Pipe> = Box::new(CustomTrainablePipe {
            name: String::from("custom"),
            updates: 0,
            initialized: false,
        });
        assert!(reg.has_scorable(boxed.as_ref()));
        assert!(reg.has_trainable(boxed.as_ref()));

        let scored = reg
            .score_pipe(boxed.as_ref(), std::slice::from_ref(&ex))
            .unwrap()
            .unwrap();
        assert_eq!(
            scored.get("custom_score").and_then(ScoreValue::as_f64),
            Some(1.0)
        );

        let mut opt = Optimizer::adam(AdamConfig::default()).unwrap();
        let mut losses = BTreeMap::new();
        assert!(
            reg.initialize_pipe(boxed.as_mut(), std::slice::from_ref(&ex), Some(&nlp), 42)
                .unwrap()
        );
        assert!(
            reg.update_pipe(
                boxed.as_mut(),
                std::slice::from_ref(&ex),
                0.1,
                Some(&mut opt),
                Some(&mut losses)
            )
            .unwrap()
        );
        assert!(reg.finish_update_pipe(boxed.as_mut(), &mut opt).unwrap());

        let concrete = boxed
            .as_any()
            .downcast_ref::<CustomTrainablePipe>()
            .unwrap();
        assert!(concrete.initialized);
        assert_eq!(concrete.updates, 1);
        assert_eq!(losses.get("custom"), Some(&0.25));
    }

    #[test]
    fn additive_upstream_connector_and_init_section_hooks_dispatch() {
        use spacy_infra::config::{ConfigSection, ConfigValue};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let began = Arc::new(AtomicUsize::new(0));
        let finished = Arc::new(AtomicUsize::new(0));
        let cleared = Arc::new(AtomicUsize::new(0));
        let connected = Arc::new(AtomicUsize::new(0));
        let init_sections = Arc::new(AtomicUsize::new(0));

        let mut reg = TrainingDispatchRegistry::new();
        reg.register_trainable::<CustomTrainablePipe>();
        {
            let began_c = Arc::clone(&began);
            let finished_c = Arc::clone(&finished);
            let cleared_c = Arc::clone(&cleared);
            reg.register_upstream_batch::<CustomTrainablePipe, _, _, _, _>(
                move |_pipe, _exs, _drop, _seed| {
                    began_c.fetch_add(1, Ordering::SeqCst);
                    Ok(true)
                },
                move |_pipe, _sgd, _losses| {
                    finished_c.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
                move |_pipe| {
                    cleared_c.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
                |pipe| pipe.initialized,
            );
        }
        {
            let connected_c = Arc::clone(&connected);
            reg.register_listener_connector(move |_nlp| {
                connected_c.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
        }
        {
            let init_c = Arc::clone(&init_sections);
            reg.register_component_init_section::<CustomTrainablePipe, _>(
                move |_pipe, sec, _hub| {
                    if sec.get("custom_loader").is_some() {
                        init_c.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(())
                },
            );
        }

        let mut nlp = blank("xx").unwrap();
        let doc = nlp.make_doc("hello world").unwrap();
        let ex = Example::new(doc.clone(), doc).unwrap();
        let mut opt = Optimizer::adam(AdamConfig::default()).unwrap();
        let mut losses = BTreeMap::new();

        let mut boxed: Box<dyn Pipe> = Box::new(CustomTrainablePipe {
            name: String::from("up"),
            updates: 0,
            initialized: true,
        });
        assert!(reg.has_upstream_batch(boxed.as_ref()));
        assert!(reg.is_upstream_initialized(boxed.as_ref()));
        assert_eq!(
            reg.begin_upstream_batch(boxed.as_mut(), std::slice::from_ref(&ex), 0.1, 7)
                .unwrap(),
            Some(true)
        );
        assert!(
            reg.finish_upstream_batch(boxed.as_mut(), Some(&mut opt), Some(&mut losses))
                .unwrap()
        );
        assert!(reg.clear_upstream_batch(boxed.as_mut()).unwrap());
        reg.connect_listeners(&mut nlp).unwrap();

        let hub = spacy_infra::registry::RegistryHub::new();
        let mut sec = ConfigSection::new();
        sec.insert(
            "custom_loader",
            ConfigValue::String(String::from("my_loader")),
        );
        assert!(
            reg.apply_component_init_section(boxed.as_mut(), &sec, &hub)
                .unwrap()
        );
        assert_eq!(began.load(Ordering::SeqCst), 1);
        assert_eq!(finished.load(Ordering::SeqCst), 1);
        assert_eq!(cleared.load(Ordering::SeqCst), 1);
        assert_eq!(connected.load(Ordering::SeqCst), 1);
        assert_eq!(init_sections.load(Ordering::SeqCst), 1);

        // Unregistered component returns Ok(false) so initialize.rs rejects unknown keys.
        let empty_reg = TrainingDispatchRegistry::new();
        assert!(!empty_reg.has_upstream_batch(boxed.as_ref()));
        assert!(
            !empty_reg
                .apply_component_init_section(boxed.as_mut(), &sec, &hub)
                .unwrap()
        );
    }
}
