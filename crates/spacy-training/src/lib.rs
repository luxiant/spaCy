//! Layer 7 training and evaluation foundation for the Rust port of spaCy (`DQ-175`~`DQ-214`).
//!
//! Provides pure safe Rust token alignment, `Example` and `iob_utils`, streaming `Corpus`
//! loaders, data augmenters, minibatchers, the `Scorer` evaluation engine, `Schedule` and
//! `Optimizer` (`Adam`, `SGD`, `RAdam`, EMA averages), Layer 7 extension traits with
//! `TrainingDispatchRegistry`, full pipeline component training and dynamic oracles,
//! config-driven `init_nlp`, end-to-end supervised `train`, `ConsoleLogger`, Tok2Vec
//! `pretrain`, and built-in 8-namespace training registry integration.

#![deny(unsafe_code)]

// DD:DQ-175 — Integrate crates/spacy-training with unidirectional dependencies, #![deny(unsafe_code)], and zero new external crates.
// DD:DQ-202 — Organize training-3 into 6 focused modules (callbacks, initialize, train_loop, loggers, pretrain_objectives, pretrain) with zero lower-crate edits.
// DD:DQ-214 — Export training-3 modules, config-driven init_nlp, train, pretrain, loggers, and callbacks at crate root.
// DD:F-2 — Keep public exports free of external crate types (serde_json, tracing internals).

pub mod alignment;
pub mod augment;
pub mod batchers;
pub mod callbacks;
pub mod components;
pub mod corpus;
pub mod diag;
pub mod dispatch;
pub mod example;
pub mod initialize;
pub mod iob_utils;
pub mod language_ext;
pub mod loggers;
pub mod optimizer;
pub mod oracle;
pub mod pretrain;
pub mod pretrain_objectives;
pub mod registry;
pub mod schedule;
pub mod scorer;
pub mod train_loop;
pub mod traits;
pub mod util;

pub use alignment::{Alignment, get_alignments, get_alignments_strict};
pub use augment::{
    Augmenter, CombinedAugmenterConfig, OrthVariants, PairedOrthVariant, SingleOrthVariant,
    combined_augmenters, lower_casing_augmenter, orth_variants_augmenter,
};
pub use batchers::{minibatch_by_padded, minibatch_by_sequence, minibatch_by_words};
pub use corpus::{Corpus, CorpusConfig, JsonlCorpus, PlainTextCorpus, read_labels, walk_corpus};
pub use example::{EntityAnnotations, Example, ExampleDict, projectivize_parse};
pub use iob_utils::{
    biluo_tags_to_offsets, biluo_tags_to_spans, biluo_to_iob, doc_to_biluo_tags,
    doc_to_biluo_tags_with_partial, iob_to_biluo, offsets_to_biluo_tags,
    offsets_to_biluo_tags_with_missing, remove_bilu_prefix, remove_biluo_prefix, split_bilu_label,
    split_biluo_label, tags_to_entities,
};
pub use optimizer::{
    AdamConfig, DEFAULT_BETA1, DEFAULT_BETA2, DEFAULT_EPS, DEFAULT_GRAD_CLIP, DEFAULT_L2,
    DEFAULT_LEARN_RATE, EMA_MAX_DECAY, Optimizer, OptimizerKind, ParamKey, RAdamConfig, SgdConfig,
    compute_node_key,
};
pub use registry::{
    AugmenterFactory, BatcherFactory, CorpusReaderFactory, OptimizerFactory, ReadLabelsResult,
    ScheduleFactory, ScorerFn, builtin_training_registry_hub, register_builtin_training_registries,
};
pub use schedule::{
    CompoundingSchedule, ConstantSchedule, ConstantThenSchedule, CyclicTriangularSchedule,
    DecayingSchedule, FloatSchedule, PlateauSchedule, Schedule, SlantedTriangularSchedule,
    WarmupLinearSchedule,
};
pub use scorer::{
    PRFScore, PrfSummary, ROCAUCScore, ScoreMap, ScoreValue, Scorer, combine_score_weights,
    get_ner_prf, merge_score_weights, score_cats, score_deps, score_links,
    score_map_from_ext_value, score_map_to_ext_value, score_map_to_json_str, score_sents,
    score_spans, score_token_attr, score_token_attr_per_feat, score_tokenization,
    weighted_score_total,
};
// DD:DQ-200 — Expand spacy_training public exports with components, oracle, dispatch, language_ext, GoldState, option structs, and free-function entry points.
pub use callbacks::{
    BeforeUpdateCallback, create_copy_from_base_model, resolve_before_update_from_section,
    resolve_callback_from_section, resolve_optional_before_update_callback,
    resolve_optional_callback,
};
pub use components::{
    Tok2VecBatchHandle, begin_tok2vec_batch, categorical_crossentropy, cosine_distance,
    cpu_log_loss, finish_tok2vec_batch, initialize_lemmatizer_from_dir,
    initialize_lemmatizer_with_lookups, initialize_rule_pipe, l2_distance,
    sequence_categorical_crossentropy, to_categorical,
};
pub use dispatch::{
    finish_update_pipe_dispatched, initialize_pipe_dispatched, rehearse_pipe_dispatched,
    resume_training_pipe_dispatched, score_pipe_dispatched, update_pipe_dispatched,
};
pub use initialize::{InitNlpOptions, get_sourced_components, init_nlp, init_nlp_with_options};
pub use language_ext::{
    evaluate_language, evaluate_language_per_component, initialize_language, rehearse_language,
    resume_training_language, update_language,
};
pub use loggers::{
    ConsoleLogger, ConsoleLoggerOptions, LoggerFactory, NoopLogger, TrainingLogger,
    TrainingStepInfo, resolve_logger_from_section, validate_progress_bar,
};
pub use oracle::{
    ArcEagerGoldState, BiluoGoldState, GoldState, INVALID_ACTION_COST, set_arc_eager_costs,
    set_biluo_costs,
};
pub use pretrain::{
    DEFAULT_MLM_MASK_PROB, PretrainOptions, PretrainSummary, parse_resume_epoch, pretrain,
    pretrain_with_options,
};
pub use pretrain_objectives::{
    PretrainCharacters, PretrainObjective, PretrainObjectiveFactory, PretrainVectorLoss,
    PretrainVectors, multi_softmax, resolve_objective_from_section,
};
pub use train_loop::{
    DIR_MODEL_BEST, DIR_MODEL_LAST, TrainOptions, TrainSummary, train, train_from_config,
    train_with_options, with_pipeline_averages, with_pipeline_averages_with_dispatch,
};
pub use traits::{
    EvaluateOptions, InitializeOptions, LanguageTrainingExt, RehearseOptions, ScorablePipe,
    TokenizerScoringExt, TrainableComponent, TrainingDispatchRegistry, TransitionOracle,
    UpdateOptions, score_tokenizer,
};
