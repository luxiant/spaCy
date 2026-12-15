//! Independent MIT transformer foundation satellite crate for the Rust `spacy` workspace
//! (`DQ-283`–`DQ-293`).
//!
//! Provides:
//! - [`backend`]: `candle` tensor conversions, separated inference/training parameter views
//!   (`TrfEvalParams` / `TrfVarStore` with deterministic `safetensors` I/O), external VJP
//!   backpropagation bridge, `GradAccumulator`, peak-normalized `clip_grad_norm_l2`, decoupled
//!   `TrfAdamW` integrated with `spacy_training::schedule::FloatSchedule`, and optional `hub` client.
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
//! - [`pooling`] & [`registry`]: [`PoolingKind`], [`ScalarWeight`], [`trfs2arrays`], and explicit
//!   [`register_transformers_registries`].

#![deny(unsafe_code)]
#![warn(missing_docs)]

// DD:DQ-283 — Integrate independent MIT satellite crate crates/spacy-transformers with #![deny(unsafe_code)] and non-colliding feature boundaries.
// DD:DQ-284 — Adopt candle as the single tensor/autograd backend with pure-Rust training extensions and strict DQ-3 external type isolation.
// DD:DQ-293 — Support reproducible 2-axis offline verification and clean 6-step CI integration.

pub mod align;
pub mod backend;
pub mod data_classes;
pub(crate) mod diag;
pub(crate) mod error;
pub mod extensions;
pub mod pooling;
pub mod registry;
pub mod span_getters;
pub mod tokenization;

pub use align::{
    AlignmentBackprop, apply_alignment, get_alignment, get_alignment_from_strings,
    get_alignment_via_offset_mapping, split_by_doc, unsplit_by_doc,
};
#[cfg(feature = "hub")]
pub use backend::HfHubClient;
pub use backend::{
    GradAccumulator, LoadReport, TrfAdamW, TrfAdamWConfig, TrfDType, TrfDevice, TrfEvalParams,
    TrfGradMap, TrfOptimStepStats, TrfTensor, TrfVarStore, clip_grad_norm_l2, floats1d_to_tensor,
    floats2d_to_tensor, floats3d_to_tensor, ints2d_to_tensor, ints2d_to_u32_tensor, linear_forward,
    relu_forward, tanh_forward, tensor_to_floats1d, tensor_to_floats2d, tensor_to_floats3d,
    tensor_to_ints2d, vjp_backward_2d, vjp_backward_3d, vjp_backward_tensor,
};
pub use data_classes::{
    DocTransformerOutput, FullTransformerBatch, TransformerData, TransformerModelOutput,
};
pub use extensions::{
    DEFAULT_TRF_DATA_ATTR, TrfDocExt, ensure_trf_extensions, ensure_trf_extensions_named,
    register_trf_extensions,
};
pub use pooling::{
    DEFAULT_SCALAR_WEIGHT_DROPOUT, PoolingBackprop, PoolingKind, PoolingOp, ScalarWeight,
    ScalarWeightCache, ScalarWeightGrads, ScalarWeightOp, Trfs2ArraysBackprop, build_pooling_model,
    build_scalar_weight_model, trfs2arrays,
};
pub use registry::{
    DOC_SPANS_FACTORY, SCALAR_WEIGHT_FACTORY, SENT_SPANS_FACTORY, STRIDED_SPANS_FACTORY,
    register_transformers_registries, transformers_registry_hub,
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
