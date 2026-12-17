//! Independent MIT satellite crate implementing experimental spaCy NLP
//! components in pure safe Rust for `spacy-resf`.
//!
//! Provides character-level tokenizers, neural span boundary detection
//! (`SpanFinder`), seven `@misc` candidate span suggesters, modular Biaffine
//! dependency parsing (`ArcPredicter`, `ArcLabeler`, Chu-Liu-Edmonds MST),
//! document-level coreference resolution (`CoreferenceResolver`,
//! `SpanResolver`, `SpanCleaner`), and eight `@scorers` factories with explicit
//! global-singleton-free registration.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Pure safe Rust CPU execution with zero additional external dependencies |
//! | `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf-training/cuda` |
//! | `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf-training/apple-accelerate` |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_experimental::{blank, experimental_registry_hub};
//! use spacy_language::AddPipeOptions;
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let hub = experimental_registry_hub()?;
//! let mut nlp = blank("en")?;
//! nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
//! nlp.add_pipe_with_hub("experimental_arc_predicter", AddPipeOptions::default(), Some(&hub))?;
//! nlp.add_pipe_with_hub("experimental_arc_labeler", AddPipeOptions::default(), Some(&hub))?;
//! assert_eq!(
//!     nlp.pipe_names(),
//!     vec!["sentencizer", "experimental_arc_predicter", "experimental_arc_labeler"]
//! );
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`char_tokenizer`] | [`CharPretokenizer`], [`CharTaggerTokenizer`], and [`CharNerTokenizer`] |
//! | [`span_finder`] | Neural candidate span boundary detector ([`SpanFinder`]) |
//! | [`suggesters`] | Seven `@misc` candidate span suggester factories |
//! | [`biaffine`] | [`ArcPredicter`], [`ArcLabeler`], and [`chu_liu_edmonds`] MST decoder |
//! | [`coref`] | [`CoreferenceResolver`], [`SpanResolver`], [`SpanCleaner`], and [`lea`] scorer |
//! | [`layers`] | Shared neural layers (`PairwiseBilinearOp`, `BilinearOp`, `FlattenerOp`) |
//! | [`scorers`] | Eight `@scorers` evaluation factories |
//! | [`registry`] | Explicit builders (`experimental_factory_registry`, `experimental_registry_hub`, `experimental_dispatch_registry`) and convenience loaders |
//! | [`error`] | Error-code helpers for experimental components |

#![deny(unsafe_code)]

// DD:DQ-261 — Enforce #![deny(unsafe_code)], unidirectional core dependencies, and zero new external crates for crates/spacy-experimental.
// DD:DQ-279 — Export the complete Phase 1 and Phase 2 experimental component, layer, registry, and scorer surface.
// DD:DQ-345 — Keep Cargo.toml production dependencies strictly aligned with direct src/ usage (unused serde removed).
// DD:DQ-370 — Bundle root MIT LICENSE in this independent satellite crate archive via include "/LICENSE".

pub mod biaffine;
pub mod char_tokenizer;
pub mod coref;
pub(crate) mod diag;
pub mod error;
pub mod layers;
pub mod registry;
pub mod scorers;
pub mod span_finder;
pub mod suggesters;

pub use biaffine::{
    ArcLabeler, ArcPredicter, arc_labeler_factory_meta, arc_predicter_factory_meta,
    build_default_arc_labeler_model, build_default_arc_predicter_model, chu_liu_edmonds,
    mst_decode, register_arc_labeler_factory, register_arc_predicter_factory,
};
pub use char_tokenizer::{
    CharNerTokenizer, CharPretokenizer, CharTaggerTokenizer, char_ner_tokenizer_factory_meta,
    char_pretokenizer_factory, char_tagger_tokenizer_factory_meta,
    register_char_ner_tokenizer_factory, register_char_tagger_tokenizer_factory,
};
pub use coref::{
    COREF_DISTANCE_BUCKETS, COREF_DUMMY_EPSILON, COREF_LEAKY_RELU_SLOPE, ClusterEvaluator,
    CorefClustererOp, CoreferenceResolver, DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX,
    HeadDataProviderOp, LstmOp, MentionClusters, SpanCleaner, SpanResolver, SpanResolverOp,
    build_coref_model, build_default_coref_model, build_default_span_resolver_model,
    build_span_resolver_model, coref_clusterer_layer, coref_factory_meta, create_gold_scores,
    create_head_span_idxs, distance_bucket, doc2clusters, get_clusters_from_doc,
    get_predicted_antecedents, get_predicted_clusters, get_sentence_ids, head_data_provider, lea,
    lstm_layer, make_coref_scorer, make_default_coref_scorer, make_default_span_resolver_scorer,
    make_span_resolver_scorer, matches_coref_prefix, register_coref_factory,
    register_span_cleaner_factory, register_span_resolver_factory, score_coref_clusters,
    score_span_predictions, span_cleaner_factory_meta, span_distance_bucket,
    span_resolver_factory_meta, span_resolver_layer,
};
pub use layers::{
    BiaffineOp, BilinearOp, FlattenerOp, PairwiseBilinearOp, bilinear_layer, build_bilinear,
    build_pairwise_bilinear, build_span_finder_model, flattener, pairwise_bilinear_layer,
};
pub use registry::{
    blank, blank_with_options, experimental_dispatch_registry, experimental_factory_registry,
    experimental_registry_hub, from_config, from_config_with_options, load_from_disk,
    load_from_disk_with_options, register_experimental_dispatch, register_experimental_factories,
    register_experimental_registries,
};
pub use scorers::{
    arc_labeler_score, arc_predicter_score, biaffine_parser_score, make_arc_labeler_scorer,
    make_arc_predicter_scorer, make_biaffine_parser_scorer, make_default_span_finder_scorer,
    make_span_finder_scorer, make_tokenizer_scorer, make_tokenizer_senter_scorer,
    span_finder_score, tokenizer_score, tokenizer_senter_score,
};
pub use span_finder::{
    DEFAULT_PREDICTED_KEY, DEFAULT_SPAN_FINDER_THRESHOLD, DEFAULT_TRAINING_KEY, SpanFinder,
    build_default_span_finder_model, register_span_finder_factory, span_finder_factory_meta,
};
pub use suggesters::{
    chunk_suggester, merge_suggestions, ngram_chunk_suggester, ngram_sentence_suggester,
    ngram_subtree_suggester, sentence_suggester, span_finder_suggester, subtree_suggester,
    suggest_chunks, suggest_sentences, suggest_subtrees,
};
