//! Document summarization LLM task (`spacy.Summarization.v1`,
//! `spacy.SummarizationShardReducer.v1`) storing concise summaries in `doc._.summary` (`DQ-338`).

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_training::example::Example;

use crate::diag::warn_llm;
use crate::error::{config_err, invalid_input_err};
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::BuiltinTaskCore;
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_SUMMARIZATION_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-338 — Implement SummarizationTask (spacy.Summarization.v1) rejecting max_n_words == Some(0), cleaning ''' delimiters, and joining shards via SummarizationShardReducer.v1.

/// Canonical `@llm_tasks` identifier for [`SummarizationTask`].
pub const SUMMARIZATION_TASK_NAME: &str = "spacy.Summarization.v1";
/// Canonical `@llm_misc` identifier for [`SummarizationShardReducer`].
pub const SUMMARIZATION_SHARD_REDUCER_NAME: &str = "spacy.SummarizationShardReducer.v1";
/// Default `Doc` extension attribute name matching upstream `spacy.Summarization.v1` (`"summary"`).
pub const DEFAULT_SUMMARIZATION_FIELD: &str = "summary";

fn validate_field(field: &str) -> Result<()> {
    if field.trim().is_empty() {
        return Err(config_err(
            "SummarizationTask extension field name must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

fn validate_max_n_words(max_n_words: Option<usize>) -> Result<()> {
    if max_n_words == Some(0) {
        return Err(config_err(
            "SummarizationTask max_n_words must be > 0 when specified",
        ));
    }
    Ok(())
}

fn ensure_summary_extension(vocab: &Vocab, field: &str) -> Result<()> {
    validate_field(field)?;
    if !vocab.has_doc_extension(field)? {
        vocab.set_doc_extension(field, ExtensionSpec::default_value(ExtValue::Null), false)?;
    }
    Ok(())
}

/// Clean a raw summarization response by stripping `'''` wrappers and surrounding whitespace.
#[must_use]
pub fn clean_summary_response(response: &str) -> String {
    response.replace("'''", "").trim().to_string()
}

/// Shard reducer for [`SummarizationTask`] (`spacy.SummarizationShardReducer.v1`) joining cleaned
/// per-shard summaries with `" "` into `doc._.<field>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummarizationShardReducer {
    field: String,
}

impl SummarizationShardReducer {
    /// Construct a [`SummarizationShardReducer`] targeting `field`.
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

impl ShardReducer for SummarizationShardReducer {
    fn name(&self) -> &str {
        SUMMARIZATION_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "SummarizationShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        ensure_summary_extension(doc.vocab(), &self.field)?;
        let cleaned: Vec<String> = shard_responses
            .iter()
            .map(|r| clean_summary_response(r))
            .filter(|s| !s.is_empty())
            .collect();
        doc.user_data_mut().insert(
            UserDataKey::doc_ext(&self.field),
            ExtValue::String(cleaned.join(" ")),
        );
        Ok(())
    }
}

/// Standard document summarization LLM task (`spacy.Summarization.v1`) (`DQ-338`).
pub struct SummarizationTask {
    core: BuiltinTaskCore,
    field: String,
    max_n_words: Option<usize>,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for SummarizationTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SummarizationTask")
            .field("field", &self.field)
            .field("max_n_words", &self.max_n_words)
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl SummarizationTask {
    /// Construct a [`SummarizationTask`] with the verbatim embedded `summarization.v1.jinja`
    /// template and default `"summary"` field.
    pub fn new_default(max_n_words: Option<usize>) -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_SUMMARIZATION_TEMPLATE_V1)?;
        Self::new(
            template,
            DEFAULT_SUMMARIZATION_FIELD,
            max_n_words,
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(SUMMARIZATION_TASK_NAME),
        )
    }

    /// Construct a customized [`SummarizationTask`], rejecting `max_n_words == Some(0)` and
    /// empty/whitespace `field`.
    pub fn new(
        template: PromptTemplate,
        field: impl Into<String>,
        max_n_words: Option<usize>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
    ) -> Result<Self> {
        let field = field.into();
        validate_field(&field)?;
        validate_max_n_words(max_n_words)?;

        if let Some(limit) = max_n_words {
            for ex in &examples {
                if let (Some(ExtValue::String(text)), Some(ExtValue::String(summary))) =
                    (ex.get("text"), ex.get("summary"))
                {
                    let len_summary = summary.split_whitespace().count();
                    let len_text = text.split_whitespace().count();
                    if len_text > 0 && (len_summary as f64) >= (len_text as f64) * 1.2 {
                        warn_llm(
                            "summarization",
                            "few-shot example summary is longer than its source text",
                        );
                    }
                    if (len_summary as f64) > (limit as f64) * 1.2 {
                        warn_llm(
                            "summarization",
                            &format!(
                                "few-shot example summary length ({len_summary}) exceeds max_n_words ({limit})"
                            ),
                        );
                    }
                }
            }
        }

        let mut cfg = ConfigSection::new();
        cfg.insert("field", ConfigValue::String(field.clone()));
        match max_n_words {
            Some(n) => {
                cfg.insert("max_n_words", ConfigValue::Int(n as i64));
            }
            None => {
                cfg.insert("max_n_words", ConfigValue::Null);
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
            max_n_words,
            shard_reducer: None,
        })
    }

    /// Attach a custom [`ShardReducer`] overriding [`SummarizationShardReducer`].
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the target `Doc` extension field name (default `"summary"`).
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Return the optional maximum summary word count.
    #[must_use]
    pub const fn max_n_words(&self) -> Option<usize> {
        self.max_n_words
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
        match self.core.cfg.get("max_n_words") {
            Some(ConfigValue::Int(n)) if *n > 0 => {
                let parsed = usize::try_from(*n).map_err(|_| {
                    config_err(format!(
                        "SummarizationTask max_n_words ({n}) overflows usize"
                    ))
                })?;
                self.max_n_words = Some(parsed);
            }
            Some(ConfigValue::Int(n)) => {
                return Err(config_err(format!(
                    "SummarizationTask max_n_words must be > 0, got {n}"
                )));
            }
            Some(ConfigValue::Null) => {
                self.max_n_words = None;
            }
            _ => {}
        }
        Ok(())
    }
}

impl LlmTask for SummarizationTask {
    fn name(&self) -> &str {
        SUMMARIZATION_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![format!("doc._.{}", self.field)]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.core.cache_fingerprint(SUMMARIZATION_TASK_NAME)
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        let max_n_words = self.max_n_words;
        self.core
            .generate_prompts_with_data(docs, context_length, move |_, _, _, _, n_shards| {
                let mut ctx = TemplateContext::new();
                let per_shard = match max_n_words {
                    Some(limit) => {
                        let denom = n_shards.max(1);
                        ExtValue::Int((limit / denom).max(1) as i64)
                    }
                    None => ExtValue::Null,
                };
                ctx.insert(String::from("max_n_words"), per_shard);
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
        let default_reducer = SummarizationShardReducer::new(&self.field)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            ensure_summary_extension(doc.vocab(), &self.field)?;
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
            if let Some(ExtValue::String(summary)) = eg.reference.user_data().get(&key) {
                let fewshot = FewShotExample::new()
                    .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                    .with_field("summary", ExtValue::String(summary.clone()));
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
