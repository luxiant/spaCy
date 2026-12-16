//! Independent MIT LLM pipeline satellite crate for the Rust `spacy` workspace
//! (`DQ-317`–`DQ-329`).
//!
//! Provides:
//! - [`ty`]: core object-safe protocols ([`LlmBackend`], [`LlmTask`], [`ShardMapper`],
//!   [`ShardReducer`], [`Normalizer`], [`TaskResponseParser`]) and neutral prompt/example models
//!   ([`PromptInput`], [`ChatMessage`], [`FewShotExample`], [`ShardSpan`]).
//! - [`templates`]: opaque `minijinja` wrappers ([`PromptTemplate`], [`TemplateEngine`]),
//!   [`TemplateContext`], [`UndefinedPolicy`], and statically embedded `.jinja` templates.
//! - [`readers`] & [`normalizer`]: `FileReader.v1`, `FewShotReader.v1` (JSON/JSONL/YAML + `.gz`),
//!   and serializable/custom normalizers.
//! - [`tasks`]: compositional [`BuiltinTaskCore`], [`LabelledTaskCore`], sharding engine
//!   ([`ShardMapperKind`], [`WhitespaceTokenEstimator`]), and baseline tasks
//!   ([`NoOpTask`] `spacy.NoOp.v1`, [`RawTask`] `spacy.Raw.v1`).
//! - [`cache`]: deterministic `hash64`-keyed [`LlmCache`] with `DocBin(store_user_data = true)`
//!   disk persistence and independent lock concurrency.
//! - [`models`]: 4 backend modules aligned with upstream `spacy_llm/models/`:
//!   [`models::mock`] (`MockBackend`), [`models::rest`] (`HttpTransport`, 46 upstream REST
//!   identifiers, optional `UreqHttpTransport` under `--features rest`), [`models::hf`] (6 upstream
//!   HF families, `LocalTextGenerator`, optional `tokenizers`/`safetensors` directory validation
//!   under `--features hf`), and [`models::external`] (`ClosureBackend`, `ExternalBackendAdapter`).
//! - [`pipeline`]: [`LLMWrapper`] (`"llm"`) with explicit `Vocab` `doc._.llm_io` registration and
//!   3-key (`"cfg"`, `"vocab"`, `"task"`) `exclude` serialization.
//! - [`registry`]: explicit global-singleton-free registration across `FactoryRegistry`,
//!   `RegistryHub` (5 upstream namespaces), and `TrainingDispatchRegistry`, plus convenience entry
//!   points (`blank`, `from_config`, `load_from_disk`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

// DD:DQ-317 — Integrate independent MIT satellite crate crates/spacy-llm as the 18th workspace member with #![deny(unsafe_code)] and non-colliding feature boundaries.
// DD:DQ-318 — Isolate minijinja behind opaque wrappers and reuse workspace ureq under the optional rest feature.
// DD:DQ-329 — Expose sat-llm-1 public API surface supporting 2-axis offline and mock-HTTP verification.

pub mod cache;
pub(crate) mod diag;
pub(crate) mod error;
pub mod models;
pub mod normalizer;
pub mod pipeline;
pub mod readers;
pub mod registry;
pub mod tasks;
pub mod templates;
pub mod ty;

pub use cache::{
    DEFAULT_CACHE_BATCH_SIZE, DEFAULT_MAX_BATCHES_IN_MEM, LlmCache, LlmCacheConfig, LlmCacheStats,
    compute_cache_key,
};
pub use models::external::{
    ClosureBackend, ExternalBackendAdapter, reject_unsupported_python_wrapper,
};
pub use models::hf::{
    ALL_HF_MODEL_FAMILIES, HfBackend, HfModelConfig, HfModelFamily, LocalTextGenerator,
    reject_pickle_path,
};
#[cfg(feature = "hf")]
pub use models::hf::{
    HfLocalGeneratorAdapter, HfLocalModelBundle, HfLocalModelMetadata, HfTokenizerAdapter,
    TokenIdGeneratorFn,
};
pub use models::mock::MockBackend;
#[cfg(feature = "rest")]
pub use models::rest::UreqHttpTransport;
pub use models::rest::{
    DEFAULT_ANTHROPIC_VERSION, DEFAULT_AZURE_API_VERSION, DEFAULT_REST_INTERVAL,
    DEFAULT_REST_MAX_REQUEST_TIME, DEFAULT_REST_MAX_TRIES, DEFAULT_REST_STRICT, HttpMethod,
    HttpRequest, HttpResponse, HttpTransport, REST_MODEL_SPECS, RestBackend, RestConfig,
    RestModelSpec, RestProvider, known_rest_context_length, lookup_rest_model_spec,
};
pub use normalizer::{BuiltinNormalizer, NormalizerKind};
pub use pipeline::llm::{
    DEFAULT_LLM_IO_ATTR, DEFAULT_SAVE_IO, DEFAULT_VALIDATE_TYPES, LLM_FACTORY_NAME, LLMWrapper,
    ensure_llm_io_extension, llm_factory_meta, register_llm_io_extension,
};
pub use readers::{read_fewshot_examples, read_file};
pub use registry::{
    BATCH_CACHE_FACTORY, CALL_LANGCHAIN_QUERY_FACTORY, FEWSHOT_READER_FACTORY, FILE_READER_FACTORY,
    LOWERCASE_NORMALIZER_FACTORY, MOCK_MODEL_FACTORY, N_TOKEN_ESTIMATOR_FACTORY, RegisteredLlmTask,
    SHARD_MAPPER_FACTORY, STRIP_NORMALIZER_FACTORY, blank, blank_with_options, from_config,
    from_config_with_options, llm_dispatch_registry, llm_factory_registry, llm_registry_hub,
    load_from_disk, load_from_disk_with_options, register_llm_dispatch, register_llm_factories,
    register_llm_registries,
};
pub use tasks::builtin_task::{BuiltinTaskCore, LabelledTaskCore};
pub use tasks::noop::{NOOP_NO_SHARDS_TASK_NAME, NOOP_TASK_NAME, NoOpTask};
pub use tasks::raw::{
    DEFAULT_RAW_FIELD, RAW_PARSER_NAME, RAW_SHARD_REDUCER_NAME, RAW_TASK_NAME, RawShardReducer,
    RawTask, ensure_raw_field_extension, register_raw_field_extension,
};
pub use tasks::sharding::{
    DEFAULT_SHARD_BUFFER_FRAC, SerializedShardMapper, ShardMapperKind, WhitespaceTokenEstimator,
    shard_text,
};
pub use templates::{
    DEFAULT_RAW_TEMPLATE_V1, PromptTemplate, TemplateContext, TemplateEngine, UndefinedPolicy,
    builtin_template,
};
pub use ty::{
    ChatMessage, CustomResponseParserFn, DocPrompts, FewShotExample, LlmBackend, LlmTask,
    Normalizer, PromptInput, RenderShardFn, ShardMapper, ShardReducer, ShardSpan,
    TaskResponseParser, TokenEstimator,
};
