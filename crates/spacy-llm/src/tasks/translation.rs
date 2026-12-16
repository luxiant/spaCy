//! Document translation LLM task (`spacy.Translation.v1`, `spacy.TranslationShardReducer.v1`)
//! requiring a non-empty `target_lang` and storing translated text in `doc._.translation`
//! (`DQ-338`).

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_training::example::Example;

use crate::error::{config_err, invalid_input_err};
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::BuiltinTaskCore;
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_TRANSLATION_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-338 — Implement TranslationTask (spacy.Translation.v1) requiring non-blank target_lang, optional source_lang, corrected translation example field, and TranslationShardReducer.v1.

/// Canonical `@llm_tasks` identifier for [`TranslationTask`].
pub const TRANSLATION_TASK_NAME: &str = "spacy.Translation.v1";
/// Canonical `@llm_misc` identifier for [`TranslationShardReducer`].
pub const TRANSLATION_SHARD_REDUCER_NAME: &str = "spacy.TranslationShardReducer.v1";
/// Default `Doc` extension attribute name matching upstream `spacy.Translation.v1`
/// (`"translation"`).
pub const DEFAULT_TRANSLATION_FIELD: &str = "translation";

fn validate_field(field: &str) -> Result<()> {
    if field.trim().is_empty() {
        return Err(config_err(
            "TranslationTask extension field name must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

fn validate_target_lang(target_lang: &str) -> Result<()> {
    if target_lang.trim().is_empty() {
        return Err(config_err(
            "TranslationTask target_lang must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

fn ensure_translation_extension(vocab: &Vocab, field: &str) -> Result<()> {
    validate_field(field)?;
    if !vocab.has_doc_extension(field)? {
        vocab.set_doc_extension(field, ExtensionSpec::default_value(ExtValue::Null), false)?;
    }
    Ok(())
}

/// Shard reducer for [`TranslationTask`] (`spacy.TranslationShardReducer.v1`) joining per-shard
/// translations with `" "` into `doc._.<field>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationShardReducer {
    field: String,
}

impl TranslationShardReducer {
    /// Construct a [`TranslationShardReducer`] targeting `field`.
    pub fn new(field: impl Into<String>) -> Result<Self> {
        let field = field.into();
        validate_field(&field)?;
        Ok(Self { field })
    }

    /// Return the target `Doc` extension attribute name.
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }
}

impl ShardReducer for TranslationShardReducer {
    fn name(&self) -> &str {
        TRANSLATION_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "TranslationShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        ensure_translation_extension(doc.vocab(), &self.field)?;
        let parts: Vec<&str> = shard_responses
            .iter()
            .map(|r| r.trim())
            .filter(|s| !s.is_empty())
            .collect();
        doc.user_data_mut().insert(
            UserDataKey::doc_ext(&self.field),
            ExtValue::String(parts.join(" ")),
        );
        Ok(())
    }
}

/// Standard document translation LLM task (`spacy.Translation.v1`) (`DQ-338`).
pub struct TranslationTask {
    core: BuiltinTaskCore,
    field: String,
    source_lang: Option<String>,
    target_lang: String,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for TranslationTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranslationTask")
            .field("field", &self.field)
            .field("source_lang", &self.source_lang)
            .field("target_lang", &self.target_lang)
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl TranslationTask {
    /// Construct a [`TranslationTask`] with the verbatim embedded `translation.v1.jinja` template
    /// and default `"translation"` field.
    pub fn new_default(
        target_lang: impl Into<String>,
        source_lang: Option<String>,
    ) -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_TRANSLATION_TEMPLATE_V1)?;
        Self::new(
            template,
            DEFAULT_TRANSLATION_FIELD,
            target_lang,
            source_lang,
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(TRANSLATION_TASK_NAME),
        )
    }

    /// Construct a customized [`TranslationTask`], rejecting empty/whitespace `target_lang` and
    /// `field`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        template: PromptTemplate,
        field: impl Into<String>,
        target_lang: impl Into<String>,
        source_lang: Option<String>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
    ) -> Result<Self> {
        let field = field.into();
        let target_lang = target_lang.into();
        validate_field(&field)?;
        validate_target_lang(&target_lang)?;
        let normalized_source = source_lang.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

        let mut cfg = ConfigSection::new();
        cfg.insert("field", ConfigValue::String(field.clone()));
        cfg.insert("target_lang", ConfigValue::String(target_lang.clone()));
        match &normalized_source {
            Some(src) => {
                cfg.insert("source_lang", ConfigValue::String(src.clone()));
            }
            None => {
                cfg.insert("source_lang", ConfigValue::Null);
            }
        }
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
            source_lang: normalized_source,
            target_lang,
            shard_reducer: None,
        })
    }

    /// Attach a custom [`ShardReducer`] overriding [`TranslationShardReducer`].
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the target `Doc` extension field name (default `"translation"`).
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Return the required target language name.
    #[must_use]
    pub fn target_lang(&self) -> &str {
        &self.target_lang
    }

    /// Return the optional source language name.
    #[must_use]
    pub fn source_lang(&self) -> Option<&str> {
        self.source_lang.as_deref()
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

    fn sync_from_cfg(&mut self) -> Result<()> {
        if let Some(ConfigValue::String(f)) = self.core.cfg.get("field") {
            validate_field(f)?;
            self.field = f.clone();
        }
        if let Some(ConfigValue::String(tl)) = self.core.cfg.get("target_lang") {
            validate_target_lang(tl)?;
            self.target_lang = tl.clone();
        }
        match self.core.cfg.get("source_lang") {
            Some(ConfigValue::String(sl)) if !sl.trim().is_empty() => {
                self.source_lang = Some(sl.trim().to_string());
            }
            Some(ConfigValue::String(_)) | Some(ConfigValue::Null) => {
                self.source_lang = None;
            }
            _ => {}
        }
        Ok(())
    }
}

impl LlmTask for TranslationTask {
    fn name(&self) -> &str {
        TRANSLATION_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![format!("doc._.{}", self.field)]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.core.cache_fingerprint(TRANSLATION_TASK_NAME)
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        let source_val = match &self.source_lang {
            Some(s) => ExtValue::String(s.clone()),
            None => ExtValue::Null,
        };
        let target_val = ExtValue::String(self.target_lang.clone());

        self.core
            .generate_prompts_with_data(docs, context_length, move |_, _, _, _, _| {
                let mut ctx = TemplateContext::new();
                ctx.insert(String::from("source_lang"), source_val.clone());
                ctx.insert(String::from("target_lang"), target_val.clone());
                Ok(ctx)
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
        let default_reducer = TranslationShardReducer::new(&self.field)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            ensure_translation_extension(doc.vocab(), &self.field)?;
            if doc.is_empty() {
                doc.user_data_mut().insert(
                    UserDataKey::doc_ext(&self.field),
                    ExtValue::String(String::new()),
                );
                continue;
            }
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
            if let Some(ExtValue::String(translated)) = eg.reference.user_data().get(&key) {
                let fewshot = FewShotExample::new()
                    .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                    .with_field("translation", ExtValue::String(translated.clone()));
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
        self.sync_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.from_disk(path, exclude)?;
        self.sync_from_cfg()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
