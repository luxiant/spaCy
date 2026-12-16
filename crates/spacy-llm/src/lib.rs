//! Independent MIT LLM pipeline satellite crate for the Rust `spacy` workspace
//! (`DQ-317`–`DQ-343`).
//!
//! Provides:
//! - [`ty`]: core object-safe protocols ([`LlmBackend`], [`LlmTask`], [`ShardMapper`],
//!   [`ShardReducer`], [`Normalizer`], [`TaskResponseParser`]) and neutral prompt/example models
//!   ([`PromptInput`], [`ChatMessage`], [`FewShotExample`], [`ShardSpan`]).
//! - [`templates`]: opaque `minijinja` wrappers ([`PromptTemplate`], [`TemplateEngine`]),
//!   [`TemplateContext`], [`UndefinedPolicy`], and all 16 verbatim statically embedded `.jinja`
//!   templates matching upstream `explosion/spacy-llm` v0.7.4.
//! - [`readers`] & [`normalizer`]: `FileReader.v1`, `FewShotReader.v1` (JSON/JSONL/YAML + `.gz`),
//!   and serializable/custom normalizers.
//! - [`tasks`]: compositional [`BuiltinTaskCore`], [`LabelledTaskCore`], [`SpanTaskCore`],
//!   sharding engine ([`ShardMapperKind`], [`WhitespaceTokenEstimator`]), baseline tasks
//!   ([`NoOpTask`], [`RawTask`]), and all 9 standard domain task families ([`NerTask`] v1–v3,
//!   [`SpanCatTask`] v1–v3, [`TextCatTask`] v1–v3, [`LemmaTask`] v1, [`RelTask`] v1,
//!   [`EntityLinkerTask`] v1, [`SentimentTask`] v1, [`SummarizationTask`] v1, [`TranslationTask`]
//!   v1).
//! - [`extensions`]: explicit `Vocab`-scoped registration for all 6 standard LLM `Doc` extension
//!   attributes (`llm_io`, `llm_reply`, `rel`, `sentiment`, `summary`, `translation`) and the
//!   single-storage strongly-typed [`LlmDocExt`] accessor.
//! - [`cache`]: deterministic `hash64`-keyed [`LlmCache`] with `DocBin(store_user_data = true)`
//!   disk persistence and independent lock concurrency.
//! - [`models`]: 4 backend modules aligned with upstream `spacy_llm/models/`:
//!   [`models::mock`] (`MockBackend`), [`models::rest`] (`HttpTransport`, 46 upstream REST
//!   identifiers, optional `UreqHttpTransport` under `--features rest`), [`models::hf`] (6 upstream
//!   HF families, `LocalTextGenerator`, optional `tokenizers`/`safetensors` directory validation
//!   under `--features hf`), and [`models::external`] (`ClosureBackend`, `ExternalBackendAdapter`).
//! - [`pipeline`]: [`LLMWrapper`] (`"llm"`) with explicit `Vocab` `doc._.llm_io` registration,
//!   3-key (`"cfg"`, `"vocab"`, `"task"`) `exclude` serialization, and `ScorablePipe` evaluation
//!   delegation.
//! - [`registry`]: explicit global-singleton-free registration across `FactoryRegistry`,
//!   `RegistryHub` (complete 5-namespace upstream catalog: `"llm_tasks"` 18, `"llm_misc"` 22,
//!   `"misc"` 4, `"llm_models"` 53, `"llm_queries"` 1), and `TrainingDispatchRegistry`, plus
//!   convenience entry points (`blank`, `from_config`, `load_from_disk`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

// DD:DQ-317 — Integrate independent MIT satellite crate crates/spacy-llm as the 18th workspace member with #![deny(unsafe_code)] and non-colliding feature boundaries.
// DD:DQ-318 — Isolate minijinja behind opaque wrappers and reuse workspace ureq under the optional rest feature.
// DD:DQ-329 — Expose sat-llm-1 public API surface supporting 2-axis offline and mock-HTTP verification.
// DD:DQ-340 — Expose complete 11-task family, extension trait, and 5-namespace registry surface.

pub mod cache;
pub(crate) mod diag;
pub(crate) mod error;
pub mod extensions;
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
pub use extensions::{
    DEFAULT_LLM_EXTENSION_NAMES, LlmDocExt, LlmIoRecord, ensure_llm_extension,
    ensure_llm_extensions, ensure_rel_extension, ensure_sentiment_extension,
    ensure_summary_extension, ensure_translation_extension, register_llm_extension,
    register_llm_extensions, register_rel_extension, register_sentiment_extension,
    register_summary_extension, register_translation_extension,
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
    LOWERCASE_NORMALIZER_FACTORY, MOCK_MODEL_FACTORY, N_TOKEN_ESTIMATOR_FACTORY,
    RegisteredCandidateSelector, RegisteredEntityDescReader, RegisteredLlmScorer,
    RegisteredLlmTask, SHARD_MAPPER_FACTORY, STRIP_NORMALIZER_FACTORY, blank, blank_with_options,
    from_config, from_config_with_options, llm_dispatch_registry, llm_factory_registry,
    llm_registry_hub, load_from_disk, load_from_disk_with_options, register_llm_dispatch,
    register_llm_factories, register_llm_registries,
};
pub use tasks::builtin_task::{BuiltinTaskCore, LabelledTaskCore};
pub use tasks::entity_linker::{
    CANDIDATE_SELECTOR_NAME, CandidateSelector, DEFAULT_CANDIDATE_TOP_N,
    ENTITY_DESCRIPTION_READER_NAME, ENTITY_LINKER_NIL, ENTITY_LINKER_SHARD_REDUCER_NAME,
    ENTITY_LINKER_TASK_NAME, EntityCandidate, EntityLinkerShardReducer, EntityLinkerTask,
    KB_FILE_LOADER_NAME, KB_OBJECT_LOADER_NAME, KbCandidateSelector, KbFileLoader, KbLoader,
    KbObjectLoader, UNAVAILABLE_ENTITY_DESC, parse_entity_linker_solutions,
    read_entity_descriptions_csv,
};
pub use tasks::lemma::{
    LEMMA_PARSER_NAME, LEMMA_SCORER_NAME, LEMMA_SHARD_REDUCER_NAME, LEMMA_TASK_NAME,
    LemmaShardReducer, LemmaTask, parse_lemma_pairs, score_lemmas,
};
pub use tasks::ner::{
    NER_SHARD_REDUCER_NAME, NER_TASK_V1, NER_TASK_V2, NER_TASK_V3, NerShardReducer, NerTask,
    NerVersion,
};
pub use tasks::noop::{NOOP_NO_SHARDS_TASK_NAME, NOOP_TASK_NAME, NoOpTask};
pub use tasks::raw::{
    DEFAULT_RAW_FIELD, RAW_PARSER_NAME, RAW_SHARD_REDUCER_NAME, RAW_TASK_NAME, RawShardReducer,
    RawTask, ensure_raw_field_extension, register_raw_field_extension,
};
pub use tasks::rel::{
    DEFAULT_REL_FIELD, REL_SHARD_REDUCER_NAME, REL_TASK_NAME, RelShardReducer, RelTask,
    RelationItem, extract_relations_from_doc, preannotate_doc_shard,
};
pub use tasks::sentiment::{
    DEFAULT_SENTIMENT_FIELD, SENTIMENT_SHARD_REDUCER_NAME, SENTIMENT_TASK_NAME,
    SentimentShardReducer, SentimentTask, parse_sentiment_score,
};
pub use tasks::sharding::{
    DEFAULT_SHARD_BUFFER_FRAC, SerializedShardMapper, ShardMapperKind, WhitespaceTokenEstimator,
    shard_text,
};
pub use tasks::span::{
    ExtractedSpan, LABEL_CHECK_COT_NAME, LABEL_CHECK_NAME, SpanLabelCheckKind, SpanParsingMode,
    SpanReason, SpanTaskCore, alignment_mode_str, check_label_consistency,
    check_label_consistency_cot, find_substrings_char_offsets, parse_alignment_mode,
};
pub use tasks::spancat::{
    DEFAULT_SPANS_KEY, SPANCAT_SHARD_REDUCER_NAME, SPANCAT_TASK_V1, SPANCAT_TASK_V2,
    SPANCAT_TASK_V3, SpanCatShardReducer, SpanCatTask, SpanCatVersion, validate_spans_key,
};
pub use tasks::summarization::{
    DEFAULT_SUMMARIZATION_FIELD, SUMMARIZATION_SHARD_REDUCER_NAME, SUMMARIZATION_TASK_NAME,
    SummarizationShardReducer, SummarizationTask, clean_summary_response,
};
pub use tasks::textcat::{
    TEXTCAT_SHARD_REDUCER_NAME, TEXTCAT_TASK_V1, TEXTCAT_TASK_V2, TEXTCAT_TASK_V3,
    TextCatShardReducer, TextCatTask, TextCatVersion,
};
pub use tasks::translation::{
    DEFAULT_TRANSLATION_FIELD, TRANSLATION_SHARD_REDUCER_NAME, TRANSLATION_TASK_NAME,
    TranslationShardReducer, TranslationTask,
};
pub use templates::{
    BUILTIN_TEMPLATE_NAMES, DEFAULT_ENTITY_LINKER_TEMPLATE_V1, DEFAULT_LEMMA_TEMPLATE_V1,
    DEFAULT_NER_TEMPLATE_V1, DEFAULT_NER_TEMPLATE_V2, DEFAULT_NER_TEMPLATE_V3,
    DEFAULT_RAW_TEMPLATE_V1, DEFAULT_REL_TEMPLATE_V1, DEFAULT_SENTIMENT_TEMPLATE_V1,
    DEFAULT_SPANCAT_TEMPLATE_V1, DEFAULT_SPANCAT_TEMPLATE_V2, DEFAULT_SPANCAT_TEMPLATE_V3,
    DEFAULT_SUMMARIZATION_TEMPLATE_V1, DEFAULT_TEXTCAT_TEMPLATE_V1, DEFAULT_TEXTCAT_TEMPLATE_V2,
    DEFAULT_TEXTCAT_TEMPLATE_V3, DEFAULT_TRANSLATION_TEMPLATE_V1, PromptTemplate, TemplateContext,
    TemplateEngine, UndefinedPolicy, builtin_template,
};
pub use ty::{
    ChatMessage, CustomResponseParserFn, DocPrompts, FewShotExample, LlmBackend, LlmTask,
    Normalizer, PromptInput, RenderShardFn, ShardMapper, ShardReducer, ShardSpan,
    TaskResponseParser, TokenEstimator,
};
