//! Independent MIT transformer satellite crate for the Rust `spacy` workspace
//! (`DQ-283`–`DQ-306`).
//!
//! Provides:
//! - [`backend`]: `candle` tensor conversions, separated inference/training parameter views
//!   (`TrfEvalParams` / `TrfVarStore` with deterministic `safetensors` I/O), single- and
//!   multi-layer external VJP backpropagation bridge, `GradAccumulator`, peak-normalized
//!   `clip_grad_norm_l2`, decoupled `TrfAdamW` integrated with `spacy_training::schedule::FloatSchedule`,
//!   and optional `hub` client.
//! - [`encoders`]: pure safe Rust native implementations of five encoder architectures
//!   (`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`) directly on `candle-core`/`candle-nn`
//!   plus canonical `config.json` / `safetensors` (single and sharded) checkpoint loading.
//! - [`tokenization`]: opaque `Send + Sync` [`SubwordTokenizer`] supporting Hugging Face
//!   `tokenizer.json`, `curated-tokenizers` WordPiece/Byte-BPE/SentencePiece-Unigram vocabularies
//!   (including a pure safe Rust SentencePiece `.model` protobuf wire reader), [`WordpieceBatch`],
//!   [`SpecialTokenIds`], [`TruncationPolicy`], `strip_bos_eos`, and `with_non_ws_tokens`.
//! - [`span_getters`]: five-variant [`SpanGetter`] with exact upstream strided remainder windows.
//! - [`align`]: `spacy-alignments`-backed subword alignment, overlapping window accumulation,
//!   `apply_alignment`, `split_by_doc`, and `unsplit_by_doc`.
//! - [`data_classes`] & [`extensions`]: [`TransformerData`], [`TransformerModelOutput`],
//!   [`FullTransformerBatch`], [`DocTransformerOutput`], explicit `Vocab` `trf_data` registration,
//!   and strongly typed [`TrfDocExt`].
//! - [`pooling`]: [`PoolingKind`], [`ScalarWeight`], and [`trfs2arrays`].
//! - [`pipeline`] & [`architectures`]: [`Transformer`] (`"transformer"`), [`CuratedTransformer`]
//!   (`"curated_transformer"`), two-stage [`TrfListenerChannel`], [`connect_transformer_listeners`],
//!   and `spacy-transformers` / `spacy-curated-transformers` Thinc `Model` architecture families.
//! - [`registry`]: explicit global-singleton-free registration across `FactoryRegistry`,
//!   `RegistryHub`, and `TrainingDispatchRegistry`, plus convenience entry points (`blank`,
//!   `from_config`, `load_from_disk`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

// DD:DQ-283 — Integrate independent MIT satellite crate crates/spacy-transformers with #![deny(unsafe_code)] and non-colliding feature boundaries.
// DD:DQ-284 — Adopt candle as the single tensor/autograd backend with pure-Rust training extensions and strict DQ-3 external type isolation.
// DD:DQ-293 — Support reproducible 2-axis offline verification and clean 6-step CI integration.
// DD:DQ-306 — Expose sat-transformers-2 encoders, pipeline components, architectures, registries, and convenience entry points for 3-axis offline verification.

pub mod align;
pub mod architectures;
pub mod backend;
pub mod data_classes;
pub(crate) mod diag;
pub mod encoders;
pub(crate) mod error;
pub mod extensions;
pub mod pipeline;
pub mod pooling;
pub mod registry;
pub mod span_getters;
pub mod tokenization;

pub use align::{
    AlignmentBackprop, apply_alignment, get_alignment, get_alignment_from_strings,
    get_alignment_via_offset_mapping, split_by_doc, unsplit_by_doc,
};
pub use architectures::{
    CuratedEncoderSpec, PieceEncoderKind, PieceEncoderSpec, TransformerModelSpec,
    WithStridedSpansSpec, build_last_transformer_layer_listener_v1,
    build_scalar_weighting_listener_v1, build_tok2vec_transformer,
    build_transformer_layers_listener_v1, build_transformer_listener_v1,
    extract_trf_listener_channel, find_trf_listeners, pooling_kind_from_model,
    scalar_weight_spec_from_model,
};
#[cfg(feature = "hub")]
pub use backend::HfHubClient;
pub use backend::{
    GradAccumulator, LoadReport, TrfAdamW, TrfAdamWConfig, TrfDType, TrfDevice, TrfEvalParams,
    TrfGradMap, TrfOptimStepStats, TrfTensor, TrfVarStore, clip_grad_norm_l2, floats1d_to_tensor,
    floats2d_to_tensor, floats3d_to_tensor, ints2d_to_tensor, ints2d_to_u32_tensor, linear_forward,
    relu_forward, tanh_forward, tensor_to_floats1d, tensor_to_floats2d, tensor_to_floats3d,
    tensor_to_ints2d, vjp_backward_2d, vjp_backward_3d, vjp_backward_multi_3d, vjp_backward_tensor,
};
pub use data_classes::{
    DocTransformerOutput, FullTransformerBatch, TransformerData, TransformerModelOutput,
};
pub use encoders::{
    EncoderActivation, EncoderArchitecture, EncoderBackbone, EncoderConfig, EncoderForwardOutput,
    EncoderLoader, EncoderTrainHandle, normalize_hf_param_key,
};
pub use extensions::{
    DEFAULT_TRF_DATA_ATTR, TrfDocExt, ensure_trf_extensions, ensure_trf_extensions_named,
    register_trf_extensions,
};
pub use pipeline::{
    AnnotationSetter, AnnotationSetterFn, CollectedListenerGrads, CuratedTransformer,
    DEFAULT_CURATED_BATCH_SIZE, DEFAULT_CURATED_STRIDE, DEFAULT_CURATED_WINDOW,
    DEFAULT_MAX_BATCH_ITEMS, NULL_ANNOTATION_SETTER_FACTORY, Transformer, TrfListenerCache,
    TrfListenerChannel, batch_by_length, build_default_offline_curated_transformer,
    build_default_offline_transformer, compute_trf_batch_id, connect_transformer_listeners,
    connect_transformer_listeners_with, curated_transformer_factory_meta,
    transformer_data_to_doc_output, transformer_factory_meta, validate_curated_strided_params,
};
pub use pooling::{
    DEFAULT_SCALAR_WEIGHT_DROPOUT, PoolingBackprop, PoolingKind, PoolingOp, ScalarWeight,
    ScalarWeightCache, ScalarWeightGrads, ScalarWeightOp, Trfs2ArraysBackprop, build_pooling_model,
    build_scalar_weight_model, trfs2arrays,
};
pub use registry::{
    DOC_SPANS_FACTORY, GRADUAL_UNFREEZING_CALLBACK, ModelLoaderSpec, SCALAR_WEIGHT_FACTORY,
    SENT_SPANS_FACTORY, STRIDED_SPANS_FACTORY, blank, blank_with_options,
    create_gradual_transformer_unfreezing, from_config, from_config_with_options, load_from_disk,
    load_from_disk_with_options, register_transformers_dispatch, register_transformers_factories,
    register_transformers_registries, transformers_dispatch_registry,
    transformers_factory_registry, transformers_registry_hub,
};
pub use span_getters::{
    SpanGetter, SpanGetterFunc, SpanRecord, get_doc_spans, get_sent_spans, get_strided_spans,
    resolve_registered_span_getter, validate_strided_params,
};
pub use tokenization::{
    SentencePieceAdapter, SpecialTokenIds, SubwordEncoding, SubwordTokenizer, TruncationPolicy,
    WordpieceBatch, strip_bos_eos_backward, strip_bos_eos_forward, truncate_oversize_splits,
    with_non_ws_tokens_backward, with_non_ws_tokens_forward,
};
