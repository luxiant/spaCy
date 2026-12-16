//! Core protocols, neutral prompt/example models, and concurrency contracts for `spacy-llm`
//! (`DQ-320`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::scorer::ScoreMap;

use crate::error::ser_err;
use crate::normalizer::NormalizerKind;

// DD:DQ-320 — Define object-safe LlmBackend and LlmTask protocols, neutral PromptInput/ChatMessage/FewShotExample models, and auxiliary sharding/normalization/parsing contracts.
// DD:DQ-3 — Keep all public protocol signatures free of external crate types.

/// Single chat message in a structured multi-turn LLM prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Speaker role (for example `"system"`, `"user"`, or `"assistant"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

impl ChatMessage {
    /// Construct a new [`ChatMessage`] with the given `role` and `content`.
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Construct a `"user"` message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// Construct a `"system"` message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// Construct an `"assistant"` message.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Neutral prompt payload passed from an [`LlmTask`] to an [`LlmBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptInput {
    /// Plain-text prompt rendered from a template.
    Text(String),
    /// Structured sequence of chat messages.
    Messages(Vec<ChatMessage>),
}

impl PromptInput {
    /// Create a plain-text prompt.
    #[must_use]
    pub fn text(prompt: impl Into<String>) -> Self {
        Self::Text(prompt.into())
    }

    /// Create a structured chat-message prompt.
    #[must_use]
    pub fn messages(messages: Vec<ChatMessage>) -> Self {
        Self::Messages(messages)
    }

    /// Render this prompt as plain text for single-string backends or `save_io` diagnostics.
    #[must_use]
    pub fn as_plain_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Messages(msgs) => msgs
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content))
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    /// Convert this prompt into a chat message list, wrapping plain text as a single `"user"` turn.
    #[must_use]
    pub fn to_messages(&self) -> Vec<ChatMessage> {
        match self {
            Self::Text(s) => vec![ChatMessage::user(s.clone())],
            Self::Messages(msgs) => msgs.clone(),
        }
    }
}

impl From<String> for PromptInput {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for PromptInput {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl fmt::Display for PromptInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_plain_text())
    }
}

/// Deterministically ordered, crate-neutral few-shot example record backed by [`ExtValue`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FewShotExample {
    /// Ordered field map representing one few-shot example (for example `text`, `reply`, `entities`).
    pub fields: BTreeMap<String, ExtValue>,
}

impl FewShotExample {
    /// Create an empty [`FewShotExample`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`FewShotExample`] from an existing ordered field map.
    #[must_use]
    pub fn from_fields(fields: BTreeMap<String, ExtValue>) -> Self {
        Self { fields }
    }

    /// Insert a field and return `self` for fluent construction.
    #[must_use]
    pub fn with_field(mut self, key: impl Into<String>, value: ExtValue) -> Self {
        self.fields.insert(key.into(), value);
        self
    }

    /// Look up a field value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&ExtValue> {
        self.fields.get(key)
    }

    /// Convert this example into an [`ExtValue::Map`] for template rendering or serialization.
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        ExtValue::Map(self.fields.clone())
    }

    /// Reconstruct a [`FewShotExample`] from an [`ExtValue::Map`].
    pub fn from_ext_value(value: ExtValue) -> Result<Self> {
        match value {
            ExtValue::Map(fields) => Ok(Self { fields }),
            other => Err(spacy_infra::error::SpacyError::InvalidInput(format!(
                "expected map object for FewShotExample, got {other:?}"
            ))),
        }
    }
}

/// Output of [`LlmTask::generate_prompts`] pairing rendered shard prompts with their shard slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocPrompts {
    /// One rendered prompt per shard for a single document.
    pub prompts: Vec<PromptInput>,
    /// Token-index spans `[start, end)` corresponding 1:1 with `prompts`.
    pub shards: Vec<ShardSpan>,
}

/// Half-open token range `[start, end)` representing one shard of a [`Doc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardSpan {
    /// Inclusive start token index inside the original [`Doc`].
    pub start: usize,
    /// Exclusive end token index inside the original [`Doc`].
    pub end: usize,
}

impl ShardSpan {
    /// Construct a new [`ShardSpan`].
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Return the number of tokens covered by this shard.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` when the shard covers zero tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Object-safe LLM inference backend protocol (`&self` + `Send + Sync`).
pub trait LlmBackend: Send + Sync {
    /// Return a stable backend identifier used for diagnostics and cache fingerprinting.
    fn name(&self) -> &str;

    /// Return the model's context length in tokens when known, enabling automatic sharding.
    fn context_length(&self) -> Option<usize> {
        None
    }

    /// Execute a batch of per-document shard prompts and return 1:1 raw text responses.
    ///
    /// The outer slice has length `n_docs`; each inner slice has length `n_shards_for_doc`.
    /// Returned nested vectors must match the exact outer and inner lengths.
    fn query(&self, prompts: &[Vec<PromptInput>]) -> Result<Vec<Vec<String>>>;

    /// Upcast to `&dyn Any` for type-safe downcasting.
    fn as_any(&self) -> &dyn Any;

    /// Upcast to `&mut dyn Any` for type-safe mutable downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Object-safe LLM task protocol mapping [`Doc`] batches to prompts and parsing responses back.
pub trait LlmTask: Send + Sync {
    /// Return the task identifier (for example `"spacy.NoOp.v1"` or `"spacy.Raw.v1"`).
    fn name(&self) -> &str;

    /// Return the pipeline attributes assigned by this task (for example `["doc._.llm_reply"]`).
    fn assigns(&self) -> Vec<String> {
        Vec::new()
    }

    /// Return the pipeline attributes required by this task prior to execution.
    fn requires(&self) -> Vec<String> {
        Vec::new()
    }

    /// Return the prompt template source string when this task is template-driven.
    ///
    /// Used by [`crate::cache::LlmCache`] to detect prompt-template drift across cache reuses.
    fn prompt_template(&self) -> Option<&str> {
        None
    }

    /// Return a deterministic fingerprint string summarizing task configuration, template,
    /// labels, and few-shot examples for cache key derivation.
    fn cache_fingerprint(&self) -> String {
        match self.prompt_template() {
            Some(tpl) => format!("{}:{tpl}", self.name()),
            None => self.name().to_string(),
        }
    }

    /// Return labels configured on this task (empty for unlabelled tasks).
    fn labels(&self) -> Vec<String> {
        Vec::new()
    }

    /// Add a label (and optional definition) to a labelled task.
    ///
    /// Unlabelled tasks reject this call with [`spacy_infra::error::SpacyError::InvalidInput`].
    fn add_label(&mut self, _label: &str, _label_definition: Option<&str>) -> Result<usize> {
        Err(spacy_infra::error::SpacyError::InvalidInput(format!(
            "task '{}' does not support labels",
            self.name()
        )))
    }

    /// Generate shard prompts and shard spans for a batch of documents.
    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>>;

    /// Parse per-document, per-shard LLM text responses and mutate `docs` in place.
    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()>;

    /// Initialize task state (such as few-shot examples or labels) from training examples.
    fn initialize(&mut self, _examples: &[Example], _n_prompt_examples: isize) -> Result<()> {
        Ok(())
    }

    /// Score annotated examples when this task supports evaluation metrics.
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }

    /// Return `true` if this task can be deterministically serialized.
    fn is_serializable(&self) -> bool {
        true
    }

    /// Serialize task state to MessagePack bytes, honoring `exclude` keys.
    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>>;

    /// Deserialize task state from MessagePack bytes, honoring `exclude` keys.
    #[allow(clippy::wrong_self_convention)]
    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()>;

    /// Serialize task state to a directory on disk, honoring `exclude` keys.
    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()>;

    /// Deserialize task state from a directory on disk, honoring `exclude` keys.
    #[allow(clippy::wrong_self_convention)]
    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()>;

    /// Upcast to `&dyn Any` for type-safe downcasting.
    fn as_any(&self) -> &dyn Any;

    /// Upcast to `&mut dyn Any` for type-safe mutable downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Object-safe token-count estimator used by sharding mappers.
pub trait TokenEstimator: Send + Sync {
    /// Estimate the number of model tokens in `text`.
    fn estimate_tokens(&self, text: &str) -> usize;
}

/// Callback type for rendering a shard prompt during sharding size checks.
pub type RenderShardFn<'a> = &'a dyn Fn(ShardSpan, usize, usize) -> Result<String>;

/// Object-safe shard mapper dividing a [`Doc`] into token-index [`ShardSpan`] slices that fit
/// within a model's `context_length`.
pub trait ShardMapper: Send + Sync {
    /// Compute deterministic shard token spans covering `doc` within `context_length`.
    fn map_doc(
        &self,
        doc: &Doc,
        context_length: usize,
        render_shard: RenderShardFn<'_>,
    ) -> Result<Vec<ShardSpan>>;
}

/// Object-safe shard reducer merging per-shard parsed string outputs back into a single [`Doc`].
pub trait ShardReducer: Send + Sync {
    /// Return a stable identifier for this reducer.
    fn name(&self) -> &str;

    /// Apply per-shard `(span, parsed_response)` results onto `doc` deterministically.
    fn reduce(&self, doc: &mut Doc, shards: &[ShardSpan], shard_responses: &[String])
    -> Result<()>;
}

/// Object-safe string normalizer for task labels and parsed outputs.
pub trait Normalizer: Send + Sync {
    /// Return a stable name for diagnostics.
    fn name(&self) -> &str;

    /// Normalize `value`.
    fn normalize(&self, value: &str) -> String;
}

/// Custom response-parser function type accepting `(shards_per_doc, responses_per_doc)` and
/// returning cleaned per-shard strings for each document.
pub type CustomResponseParserFn =
    dyn Fn(&[Vec<ShardSpan>], &[Vec<String>]) -> Result<Vec<Vec<String>>> + Send + Sync;

/// Swappable task response parser supporting serializable built-in/registered variants and
/// non-serializable custom closures (`DQ-320`).
#[derive(Clone)]
pub enum TaskResponseParser {
    /// Built-in named parser (for example `"spacy.RawParser.v1"`).
    Builtin(String),
    /// Registry-backed parser carrying its registered identifier and resolved callable.
    Registered {
        /// Registered parser identifier in `RegistryHub` (`@llm_misc`).
        name: String,
        /// Resolved parser function.
        func: Arc<CustomResponseParserFn>,
    },
    /// Non-serializable custom Rust closure; serialization returns [`spacy_infra::error::SpacyError::Serialization`].
    Custom(Arc<CustomResponseParserFn>),
}

impl fmt::Debug for TaskResponseParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin(name) => f.debug_tuple("Builtin").field(name).finish(),
            Self::Registered { name, .. } => {
                f.debug_struct("Registered").field("name", name).finish()
            }
            Self::Custom(_) => f.write_str("Custom(<fn>)"),
        }
    }
}

impl TaskResponseParser {
    /// Construct a built-in response parser reference.
    #[must_use]
    pub fn builtin(name: impl Into<String>) -> Self {
        Self::Builtin(name.into())
    }

    /// Construct a custom non-serializable response parser from a closure.
    #[must_use]
    pub fn custom<F>(func: F) -> Self
    where
        F: Fn(&[Vec<ShardSpan>], &[Vec<String>]) -> Result<Vec<Vec<String>>>
            + Send
            + Sync
            + 'static,
    {
        Self::Custom(Arc::new(func))
    }

    /// Return `true` when this parser variant can be serialized.
    #[must_use]
    pub fn is_serializable(&self) -> bool {
        !matches!(self, Self::Custom(_))
    }

    /// Return the serializable parser name, or [`spacy_infra::error::SpacyError::Serialization`]
    /// for [`TaskResponseParser::Custom`].
    pub fn serializable_name(&self) -> Result<&str> {
        match self {
            Self::Builtin(name) | Self::Registered { name, .. } => Ok(name.as_str()),
            Self::Custom(_) => Err(ser_err(
                "msgpack",
                "cannot serialize custom non-serializable TaskResponseParser::Custom callback",
            )),
        }
    }

    /// Parse raw responses across all documents and shards.
    pub fn parse(
        &self,
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<Vec<Vec<String>>> {
        if shards.len() != responses.len() {
            return Err(spacy_infra::error::SpacyError::InvalidInput(format!(
                "response batch length ({}) does not match document shard batch length ({})",
                responses.len(),
                shards.len()
            )));
        }
        for (doc_idx, (doc_shards, doc_resps)) in shards.iter().zip(responses.iter()).enumerate() {
            if doc_shards.len() != doc_resps.len() {
                return Err(spacy_infra::error::SpacyError::InvalidInput(format!(
                    "response shard count ({}) does not match prompt shard count ({}) for document {doc_idx}",
                    doc_resps.len(),
                    doc_shards.len()
                )));
            }
        }
        match self {
            Self::Builtin(_) => Ok(responses.to_vec()),
            Self::Registered { func, .. } | Self::Custom(func) => func(shards, responses),
        }
    }
}

/// Ensure a normalizer kind is serializable before emitting serialized state.
pub(crate) fn ensure_normalizer_serializable(normalizer: &NormalizerKind) -> Result<()> {
    if !normalizer.is_serializable() {
        return Err(ser_err(
            "msgpack",
            "cannot serialize custom non-serializable NormalizerKind::Custom callback",
        ));
    }
    Ok(())
}
