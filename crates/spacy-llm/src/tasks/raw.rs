//! Baseline raw-response LLM task (`spacy.Raw.v1`, `spacy.RawParser.v1`, `spacy.RawShardReducer.v1`)
//! storing LLM replies into an explicit `Vocab`-registered `Doc` extension attribute (`DQ-327`).

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, ExtensionTarget, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_training::example::Example;

use crate::error::{config_err, invalid_input_err};
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::BuiltinTaskCore;
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_RAW_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-327 — Implement RawTask (spacy.Raw.v1) composing BuiltinTaskCore, explicit Vocab field extension registration, RawShardReducer, and DocBin round-trip preservation.

/// Canonical `@llm_tasks` registry identifier for [`RawTask`].
pub const RAW_TASK_NAME: &str = "spacy.Raw.v1";
/// Canonical `@llm_misc` registry identifier for the passthrough raw parser.
pub const RAW_PARSER_NAME: &str = "spacy.RawParser.v1";
/// Canonical `@llm_misc` registry identifier for [`RawShardReducer`].
pub const RAW_SHARD_REDUCER_NAME: &str = "spacy.RawShardReducer.v1";
/// Default `Doc` extension attribute name matching upstream `spacy.Raw.v1` (`"llm_reply"`).
pub const DEFAULT_RAW_FIELD: &str = "llm_reply";

fn validate_field_name(field: &str) -> Result<()> {
    if field.trim().is_empty() {
        return Err(config_err(
            "RawTask extension field name must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

/// Explicitly register the `RawTask` response extension attribute on `vocab`.
///
/// When `force` is `false` and `field` is already registered on `vocab`, returns `E090`.
pub fn register_raw_field_extension(vocab: &Vocab, field: &str, force: bool) -> Result<()> {
    validate_field_name(field)?;
    vocab.set_extension(
        ExtensionTarget::Doc,
        field,
        ExtensionSpec::default_value(ExtValue::Null),
        force,
    )
}

/// Idempotently ensure the `RawTask` response extension attribute `field` is registered on `vocab`.
pub fn ensure_raw_field_extension(vocab: &Vocab, field: &str) -> Result<()> {
    validate_field_name(field)?;
    if !vocab.has_doc_extension(field)? {
        vocab.set_doc_extension(field, ExtensionSpec::default_value(ExtValue::Null), false)?;
    }
    Ok(())
}

/// Default shard reducer for [`RawTask`] (`spacy.RawShardReducer.v1`) joining per-shard replies
/// with `" "` and storing the result in `doc._.<field>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawShardReducer {
    field: String,
}

impl RawShardReducer {
    /// Construct a [`RawShardReducer`] targeting `field`.
    pub fn new(field: impl Into<String>) -> Result<Self> {
        let field = field.into();
        validate_field_name(&field)?;
        Ok(Self { field })
    }

    /// Return the target `Doc` extension attribute name.
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }
}

impl ShardReducer for RawShardReducer {
    fn name(&self) -> &str {
        RAW_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "RawShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        ensure_raw_field_extension(doc.vocab(), &self.field)?;
        let joined = shard_responses.join(" ");
        doc.user_data_mut()
            .insert(UserDataKey::doc_ext(&self.field), ExtValue::String(joined));
        Ok(())
    }
}

/// Baseline raw-response task (`spacy.Raw.v1`) rendering prompts via [`BuiltinTaskCore`] and
/// writing raw LLM replies into `doc._.<field>`.
pub struct RawTask {
    core: BuiltinTaskCore,
    field: String,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for RawTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawTask")
            .field("field", &self.field)
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl RawTask {
    /// Construct a [`RawTask`] using the embedded `raw.v1.jinja` template and default `"llm_reply"` field.
    pub fn new_default() -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_RAW_TEMPLATE_V1)?;
        Self::new(
            template,
            DEFAULT_RAW_FIELD,
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(RAW_PARSER_NAME),
        )
    }

    /// Construct a customized [`RawTask`].
    pub fn new(
        template: PromptTemplate,
        field: impl Into<String>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
    ) -> Result<Self> {
        let field = field.into();
        validate_field_name(&field)?;
        let mut cfg = ConfigSection::new();
        cfg.insert("field", ConfigValue::String(field.clone()));
        let core = BuiltinTaskCore::new(
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            cfg,
        );
        Ok(Self {
            core,
            field,
            shard_reducer: None,
        })
    }

    /// Attach a custom [`ShardReducer`] overriding the default [`RawShardReducer`].
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the target `Doc` extension field name (default `"llm_reply"`).
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Borrow the underlying [`BuiltinTaskCore`].
    #[must_use]
    pub fn core(&self) -> &BuiltinTaskCore {
        &self.core
    }

    /// Mutably borrow the underlying [`BuiltinTaskCore`].
    pub fn core_mut(&mut self) -> &mut BuiltinTaskCore {
        &mut self.core
    }

    fn sync_field_from_cfg(&mut self) -> Result<()> {
        if let Some(ConfigValue::String(f)) = self.core.cfg.get("field") {
            validate_field_name(f)?;
            self.field = f.clone();
        }
        Ok(())
    }
}

impl LlmTask for RawTask {
    fn name(&self) -> &str {
        RAW_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![format!("doc._.{}", self.field)]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.core.cache_fingerprint(RAW_TASK_NAME)
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        self.core
            .generate_prompts_with_data(docs, context_length, |_, _, _, _, _| {
                Ok(TemplateContext::new())
            })
    }

    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()> {
        let parsed = self
            .core
            .parse_and_validate_responses(docs, shards, responses)?;
        let default_reducer = RawShardReducer::new(&self.field)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            match &self.shard_reducer {
                Some(custom) => custom.reduce(doc, doc_shards, doc_resps)?,
                None => default_reducer.reduce(doc, doc_shards, doc_resps)?,
            }
        }
        Ok(())
    }

    fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        let key = UserDataKey::doc_ext(&self.field);
        for eg in examples {
            let take_more =
                n_prompt_examples < 0 || (self.core.examples.len() as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            if let Some(ExtValue::String(reply)) = eg.reference.user_data().get(&key) {
                let fewshot = FewShotExample::new()
                    .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                    .with_field("reply", ExtValue::String(reply.clone()));
                self.core.examples.push(fewshot);
            }
        }
        Ok(())
    }

    fn is_serializable(&self) -> bool {
        self.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.core.from_bytes(bytes, exclude)?;
        self.sync_field_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.from_disk(path, exclude)?;
        self.sync_field_from_cfg()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
