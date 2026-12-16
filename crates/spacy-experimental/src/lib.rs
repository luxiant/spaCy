//! Independent MIT satellite crate porting spaCy experimental components to pure safe Rust
//! (`DQ-261`~`DQ-281`).
//!
//! Delivers:
//! - Explicit global-singleton-free registration (`FactoryRegistry`, `RegistryHub`,
//!   `TrainingDispatchRegistry`) and convenience loaders (`blank`, `from_config`, `load_from_disk`)
//! - Pure safe Rust shared neural layers (`PairwiseBilinearOp` / `BiaffineOp`, `BilinearOp`,
//!   `FlattenerOp`, `LstmOp`, `CorefClustererOp`, `HeadDataProviderOp`, `SpanResolverOp`)
//!   and all five upstream architectures (`SpanFinder.v1`, `PairwiseBilinear.v1`, `Bilinear.v1`,
//!   `Coref.v1`, `SpanResolver.v1`)
//! - Character-level tokenization (`CharPretokenizer`, `CharTaggerTokenizer`, `CharNerTokenizer`)
//! - Neural candidate span boundary detection (`SpanFinder`)
//! - Seven `@misc` candidate span suggesters and eight `@scorers` factories
//! - Modular Biaffine dependency parsing (`ArcPredicter`, `ArcLabeler`, Chu-Liu-Edmonds MST)
//! - Document-level coreference resolution (`CoreferenceResolver`), mention span reconstruction
//!   (`SpanResolver`), and intermediate span cleanup (`SpanCleaner`)

#![deny(unsafe_code)]

// DD:DQ-261 — Enforce #![deny(unsafe_code)], unidirectional core dependencies, and zero new external crates for crates/spacy-experimental.
// DD:DQ-279 — Export the complete Phase 1 and Phase 2 experimental component, layer, registry, and scorer surface.
// DD:DQ-345 — Keep Cargo.toml production dependencies strictly aligned with direct src/ usage (unused serde removed).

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
