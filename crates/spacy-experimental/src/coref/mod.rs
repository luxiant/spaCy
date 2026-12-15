//! Document-level coreference resolution (`CoreferenceResolver`), mention span reconstruction
//! (`SpanResolver`), intermediate span cleanup (`SpanCleaner`), and LEA/accuracy scorers
//! (`DQ-274`~`DQ-278`).

pub mod coref_component;
pub mod model;
pub mod scorer;
pub mod span_cleaner;
pub mod span_resolver_component;
pub mod span_resolver_model;
pub mod util;

pub use coref_component::{
    CoreferenceResolver, build_default_coref_model, coref_factory_meta, register_coref_factory,
};
pub use model::{
    COREF_DISTANCE_BUCKETS, COREF_DUMMY_EPSILON, COREF_LEAKY_RELU_SLOPE, CorefClustererOp, LstmOp,
    build_coref_model, coref_clusterer_layer, distance_bucket, lstm_layer,
};
pub use scorer::{
    ClusterEvaluator, lea, make_coref_scorer, make_default_coref_scorer,
    make_default_span_resolver_scorer, make_span_resolver_scorer, score_coref_clusters,
    score_span_predictions,
};
pub use span_cleaner::{SpanCleaner, register_span_cleaner_factory, span_cleaner_factory_meta};
pub use span_resolver_component::{
    SpanResolver, build_default_span_resolver_model, register_span_resolver_factory,
    span_resolver_factory_meta,
};
pub use span_resolver_model::{
    HeadDataProviderOp, SpanResolverOp, build_span_resolver_model, head_data_provider,
    span_distance_bucket, span_resolver_layer,
};
pub use util::{
    DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX, MentionClusters, create_gold_scores,
    create_head_span_idxs, doc2clusters, get_clusters_from_doc, get_predicted_antecedents,
    get_predicted_clusters, get_sentence_ids, matches_coref_prefix,
};
