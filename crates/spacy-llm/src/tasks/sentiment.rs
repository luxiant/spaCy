//! Sentiment analysis LLM task (`spacy.Sentiment.v1`, `spacy.SentimentShardReducer.v1`)
//! storing finite `f64` sentiment scores into `doc._.sentiment` with safe `ExtValue::Null`
//! fallback on non-finite/unparseable responses (`DQ-338`, `DQ-340`).

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, ScoreValue};

use crate::diag::warn_llm;
use crate::error::{config_err, invalid_input_err};
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::BuiltinTaskCore;
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_SENTIMENT_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-338 — Implement SentimentTask (spacy.Sentiment.v1) recording finite f64 or warning + ExtValue::Null recovery, and valid-shard weighted SentimentShardReducer.v1.
// DD:DQ-340 — Provide acc_sentiment scoring with zero-valid-pair NaN/division-by-zero protection.

/// Canonical `@llm_tasks` identifier for [`SentimentTask`].
pub const SENTIMENT_TASK_NAME: &str = "spacy.Sentiment.v1";
/// Canonical `@llm_misc` identifier for [`SentimentShardReducer`].
pub const SENTIMENT_SHARD_REDUCER_NAME: &str = "spacy.SentimentShardReducer.v1";
/// Default `Doc` extension attribute name matching upstream `spacy.Sentiment.v1` (`"sentiment"`).
pub const DEFAULT_SENTIMENT_FIELD: &str = "sentiment";

fn validate_field(field: &str) -> Result<()> {
    if field.trim().is_empty() {
        return Err(config_err(
            "SentimentTask extension field name must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

fn ensure_sentiment_extension(vocab: &Vocab, field: &str) -> Result<()> {
    validate_field(field)?;
    if !vocab.has_doc_extension(field)? {
        vocab.set_doc_extension(field, ExtensionSpec::default_value(ExtValue::Null), false)?;
    }
    Ok(())
}

/// Parse a raw LLM sentiment response into a finite `f64`, emitting `tracing::warn!` and
/// returning `None` for non-finite (`NaN`, `±Inf`) or unparseable responses.
#[must_use]
pub fn parse_sentiment_score(response: &str) -> Option<f64> {
    let cleaned: String = response.replace("Answer:", "").split_whitespace().collect();
    if cleaned.is_empty() {
        warn_llm(
            "sentiment_parser",
            "empty sentiment response; recording Null",
        );
        return None;
    }
    match cleaned.parse::<f64>() {
        Ok(val) if val.is_finite() => Some(val),
        Ok(non_finite) => {
            warn_llm(
                "sentiment_parser",
                &format!("non-finite sentiment score '{non_finite}'; recording Null"),
            );
            None
        }
        Err(_) => {
            warn_llm(
                "sentiment_parser",
                &format!("unparseable sentiment response '{cleaned}'; recording Null"),
            );
            None
        }
    }
}

/// Shard reducer for [`SentimentTask`] (`spacy.SentimentShardReducer.v1`) computing a
/// token-length-weighted average across valid finite shard scores (or `ExtValue::Null` when no
/// shard produced a valid finite score).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentimentShardReducer {
    field: String,
}

impl SentimentShardReducer {
    /// Construct a [`SentimentShardReducer`] targeting `field`.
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

    /// Aggregate per-shard optional sentiment scores using token-length weights over valid shards.
    #[must_use]
    pub fn aggregate_scores(shards: &[ShardSpan], scores: &[Option<f64>]) -> Option<f64> {
        let mut weighted_sum = 0.0_f64;
        let mut weight_total = 0.0_f64;
        let mut plain_sum = 0.0_f64;
        let mut valid_count = 0usize;

        for (shard, score_opt) in shards.iter().zip(scores.iter()) {
            if let Some(val) = score_opt
                && val.is_finite()
            {
                let w = shard.len() as f64;
                weighted_sum += val * w;
                weight_total += w;
                plain_sum += val;
                valid_count += 1;
            }
        }
        if valid_count == 0 {
            return None;
        }
        if weight_total > 0.0 {
            Some(weighted_sum / weight_total)
        } else {
            Some(plain_sum / valid_count as f64)
        }
    }
}

impl ShardReducer for SentimentShardReducer {
    fn name(&self) -> &str {
        SENTIMENT_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "SentimentShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        ensure_sentiment_extension(doc.vocab(), &self.field)?;
        let parsed: Vec<Option<f64>> = shard_responses
            .iter()
            .map(|r| parse_sentiment_score(r))
            .collect();
        let ext_val = match Self::aggregate_scores(shards, &parsed) {
            Some(avg) if avg.is_finite() => ExtValue::Float(avg),
            _ => ExtValue::Null,
        };
        doc.user_data_mut()
            .insert(UserDataKey::doc_ext(&self.field), ext_val);
        Ok(())
    }
}

/// Standard document sentiment analysis LLM task (`spacy.Sentiment.v1`) (`DQ-338`).
pub struct SentimentTask {
    core: BuiltinTaskCore,
    field: String,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for SentimentTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SentimentTask")
            .field("field", &self.field)
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl SentimentTask {
    /// Construct a [`SentimentTask`] with the verbatim embedded `sentiment.v1.jinja` template and
    /// default `"sentiment"` extension field.
    pub fn new_default() -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_SENTIMENT_TEMPLATE_V1)?;
        Self::new(
            template,
            DEFAULT_SENTIMENT_FIELD,
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(SENTIMENT_TASK_NAME),
        )
    }

    /// Construct a customized [`SentimentTask`].
    pub fn new(
        template: PromptTemplate,
        field: impl Into<String>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
    ) -> Result<Self> {
        let field = field.into();
        validate_field(&field)?;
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

    /// Attach a custom [`ShardReducer`] overriding [`SentimentShardReducer`].
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the target `Doc` extension field name (default `"sentiment"`).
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
            validate_field(f)?;
            self.field = f.clone();
        }
        Ok(())
    }
}

fn read_finite_ext_f64(doc: &Doc, key: &UserDataKey) -> Option<f64> {
    match doc.user_data().get(key) {
        Some(ExtValue::Float(v)) if v.is_finite() => Some(*v),
        Some(ExtValue::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

impl LlmTask for SentimentTask {
    fn name(&self) -> &str {
        SENTIMENT_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![format!("doc._.{}", self.field)]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.core.cache_fingerprint(SENTIMENT_TASK_NAME)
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
        let default_reducer = SentimentShardReducer::new(&self.field)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            ensure_sentiment_extension(doc.vocab(), &self.field)?;
            if doc.is_empty() {
                doc.user_data_mut()
                    .insert(UserDataKey::doc_ext(&self.field), ExtValue::Null);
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
            if let Some(score) = read_finite_ext_f64(&eg.reference, &key) {
                let fewshot = FewShotExample::new()
                    .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                    .with_field("score", ExtValue::Float(score));
                self.core.examples.push(fewshot);
            }
        }
        Ok(())
    }

    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let key = UserDataKey::doc_ext(&self.field);
        let mut diff_sum = 0.0_f64;
        let mut valid_pairs = 0usize;
        for eg in examples {
            if let (Some(pred), Some(gold)) = (
                read_finite_ext_f64(&eg.predicted, &key),
                read_finite_ext_f64(&eg.reference, &key),
            ) {
                diff_sum += (pred - gold).abs();
                valid_pairs += 1;
            }
        }
        let mut out = ScoreMap::new();
        if valid_pairs == 0 {
            out.insert(String::from("acc_sentiment"), ScoreValue::None);
        } else {
            out.insert(
                String::from("acc_sentiment"),
                ScoreValue::Scalar(1.0 - (diff_sum / valid_pairs as f64)),
            );
        }
        Ok(out)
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
