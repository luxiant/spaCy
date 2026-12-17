//! Independent MIT structured LLM pipeline satellite crate for `spacy-resf`.
//!
//! Implements [`LLMWrapper`] (`"llm"`), `minijinja`-backed prompt templates,
//! document sharding, deterministic [`LlmCache`], four backend families
//! (`mock`, `rest`, `hf`, `external`), all 11 standard task families with 16
//! embedded `.jinja` templates, and explicit five-namespace registries while
//! keeping core `spacy-resf` crates isolated from template and HTTP crates.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Pure CPU offline build with all 11 task families, 16 templates, `MockBackend`, `LlmCache`, `HttpTransport`, and `LocalTextGenerator` |
//! | `rest` | No | Adds synchronous HTTPS transport (`UreqHttpTransport`) via `ureq` (`rustls`, `gzip`) |
//! | `hf` | No | Adds local Hugging Face directory validation (`HfLocalModelBundle`) and tokenizer adapter via `tokenizers` and `safetensors` |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_infra::config::Config;
//! use spacy_llm::from_config;
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let cfg = Config::from_str(r#"
//! [nlp]
//! lang = "en"
//! pipeline = ["llm"]
//!
//! [components]
//!
//! [components.llm]
//! factory = "llm"
//!
//! [components.llm.task]
//! @llm_tasks = "spacy.NER.v2"
//! labels = ["PERSON", "GPE"]
//!
//! [components.llm.model]
//! @llm_models = "spacy.Mock.v1"
//! fixed_response = "PERSON: Ada\nGPE: Paris"
//! "#)?;
//!
//! let nlp = from_config(&cfg)?;
//! let doc = nlp.call("Ada visited Paris.")?;
//! assert_eq!(doc.ents().len(), 2);
//! assert_eq!(doc.ents()[0].text(), "Ada");
//! assert_eq!(doc.ents()[1].text(), "Paris");
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`ty`] | Core object-safe protocols (`LlmBackend`, `LlmTask`, `ShardMapper`, `ShardReducer`, `Normalizer`, `TaskResponseParser`) |
//! | [`templates`] | Opaque `minijinja` wrappers (`PromptTemplate`, `TemplateEngine`) and 16 embedded `.jinja` templates |
//! | [`readers`], [`normalizer`] | `FileReader.v1`, `FewShotReader.v1`, and serializable/custom string normalizers |
//! | [`tasks`] | `BuiltinTaskCore`, `LabelledTaskCore`, `SpanTaskCore`, sharding, and all 11 standard task families |
//! | [`extensions`] | Explicit `Vocab` registration for 6 LLM extensions and [`LlmDocExt`] |
//! | [`cache`] | Deterministic `hash64`-keyed [`LlmCache`] backed by `DocBin(store_user_data = true)` |
//! | [`models`] | `mock`, `rest`, `hf`, and `external` backend implementations |
//! | [`pipeline`] | [`LLMWrapper`] (`"llm"`) pipeline component and `ScorablePipe` evaluation |
//! | [`registry`] | Explicit 5-namespace registry builders and convenience entry points (`blank`, `from_config`, `load_from_disk`) |

#![deny(unsafe_code)]

// DD:DQ-317 — Integrate independent MIT satellite crate crates/spacy-llm as the 18th workspace member with #![deny(unsafe_code)] and non-colliding feature boundaries.
// DD:DQ-318 — Isolate minijinja behind opaque wrappers and reuse workspace ureq under the optional rest feature.
// DD:DQ-329 — Expose sat-llm-1 public API surface supporting 2-axis offline and mock-HTTP verification.
// DD:DQ-370 — Bundle root MIT LICENSE in this independent satellite crate archive via include "/LICENSE".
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
