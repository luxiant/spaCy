//! Lemmatization LLM task (`spacy.Lemma.v1`, `spacy.LemmaParser.v1`,
//! `spacy.LemmaShardReducer.v1`, `spacy.LemmaScorer.v1`) composing [`BuiltinTaskCore`]
//! and `spacy_training::scorer::score_token_attr` (`DQ-335`, `DQ-340`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::ConfigSection;
use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, score_token_attr};

use crate::diag::warn_llm;
use crate::error::invalid_input_err;
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::BuiltinTaskCore;
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_LEMMA_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-335 — Implement LemmaTask (spacy.Lemma.v1), LemmaParser.v1, LemmaShardReducer.v1, and LemmaScorer.v1 with TokenMut::set_lemma_str and safe warning-based mismatch recovery.
// DD:DQ-340 — Connect LemmaTask::score and LemmaScorer.v1 to spacy_training::scorer::score_token_attr (lemma_acc).

/// Canonical `@llm_tasks` identifier for [`LemmaTask`].
pub const LEMMA_TASK_NAME: &str = "spacy.Lemma.v1";
/// Canonical `@llm_misc` identifier for the built-in lemma response parser.
pub const LEMMA_PARSER_NAME: &str = "spacy.LemmaParser.v1";
/// Canonical `@llm_misc` identifier for [`LemmaShardReducer`].
pub const LEMMA_SHARD_REDUCER_NAME: &str = "spacy.LemmaShardReducer.v1";
/// Canonical `@llm_misc` identifier for [`score_lemmas`].
pub const LEMMA_SCORER_NAME: &str = "spacy.LemmaScorer.v1";

/// Score lemmatization accuracy across `examples`, returning `lemma_acc` (`spacy.LemmaScorer.v1`).
pub fn score_lemmas(examples: &[Example]) -> Result<ScoreMap> {
    score_token_attr(examples, AttrId::Lemma, "lemma")
}

/// Parse a raw LLM lemmatization response into `(token_text, lemma)` pairs matching upstream
/// `spacy.LemmaParser.v1`.
///
/// Malformed lines lacking `:` or containing more than one `:` are skipped with a warning.
#[must_use]
pub fn parse_lemma_pairs(response: &str) -> Vec<(String, String)> {
    let cleaned = response
        .replace("Lemmatized text:", "")
        .replace("Lemmatized text", "")
        .replace("'''", "");
    let mut pairs = Vec::new();
    for raw_line in cleaned.trim().lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(':').map(str::trim).collect();
        if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
            warn_llm(
                "lemma_parser",
                &format!("skipping malformed lemma line: {line}"),
            );
            continue;
        }
        pairs.push((parts[0].to_string(), parts[1].to_string()));
    }
    pairs
}

/// Shard reducer for [`LemmaTask`] (`spacy.LemmaShardReducer.v1`) applying parsed per-shard
/// token lemmas back onto the full [`Doc`].
#[derive(Debug, Clone, Default)]
pub struct LemmaShardReducer;

impl LemmaShardReducer {
    /// Construct a new [`LemmaShardReducer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ShardReducer for LemmaShardReducer {
    fn name(&self) -> &str {
        LEMMA_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "LemmaShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        if doc.is_empty() {
            return Ok(());
        }
        for (&shard, resp) in shards.iter().zip(shard_responses.iter()) {
            let pairs = parse_lemma_pairs(resp);
            let shard_len = shard.len();
            if pairs.len() != shard_len {
                warn_llm(
                    "lemma_task",
                    &format!(
                        "skipping shard [{}..{}): expected {} token lemmas, parsed {}",
                        shard.start,
                        shard.end,
                        shard_len,
                        pairs.len()
                    ),
                );
                continue;
            }
            for (offset, (_, lemma)) in pairs.iter().enumerate() {
                let tok_idx = shard.start + offset;
                if let Some(mut tok) = doc.token_mut(tok_idx) {
                    tok.set_lemma_str(lemma)?;
                }
            }
        }
        Ok(())
    }
}

/// Standard lemmatization LLM task (`spacy.Lemma.v1`) (`DQ-335`).
pub struct LemmaTask {
    core: BuiltinTaskCore,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for LemmaTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LemmaTask")
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl LemmaTask {
    /// Construct a [`LemmaTask`] with the verbatim embedded `lemma.v1.jinja` template.
    pub fn new_default() -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_LEMMA_TEMPLATE_V1)?;
        Ok(Self::new(
            template,
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(LEMMA_PARSER_NAME),
        ))
    }

    /// Construct a customized [`LemmaTask`].
    #[must_use]
    pub fn new(
        template: PromptTemplate,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
    ) -> Self {
        let core = BuiltinTaskCore::new(
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            ConfigSection::new(),
        );
        Self {
            core,
            shard_reducer: None,
        }
    }

    /// Attach a custom [`ShardReducer`] overriding [`LemmaShardReducer`].
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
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
}

impl LlmTask for LemmaTask {
    fn name(&self) -> &str {
        LEMMA_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![String::from("token.lemma")]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.core.cache_fingerprint(LEMMA_TASK_NAME)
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
        let default_reducer = LemmaShardReducer::new();

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            if doc.is_empty() {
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
        for eg in examples {
            let take_more =
                n_prompt_examples < 0 || (self.core.examples.len() as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            if eg.reference.is_empty() {
                continue;
            }
            let mut lemma_items = Vec::with_capacity(eg.reference.len());
            for tok in eg.reference.iter() {
                let mut pair = BTreeMap::new();
                pair.insert(
                    tok.text().to_string(),
                    ExtValue::String(tok.lemma_()?.to_string()),
                );
                lemma_items.push(ExtValue::Map(pair));
            }
            let fewshot = FewShotExample::new()
                .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                .with_field("lemmas", ExtValue::Array(lemma_items));
            self.core.examples.push(fewshot);
        }
        Ok(())
    }

    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_lemmas(examples)
    }

    fn is_serializable(&self) -> bool {
        self.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.core.from_bytes(bytes, exclude)
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.from_disk(path, exclude)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
