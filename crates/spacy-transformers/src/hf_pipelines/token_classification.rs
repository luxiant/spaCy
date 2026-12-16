//! Pretrained Hugging Face token classification pipeline component
//! ([`HFTokenClassificationPipe`], factory `"hf_token_pipe"`) (`DQ-310`, `DQ-311`).
//!
//! Supports all five Hugging Face aggregation strategies (`None`, `Simple`, `First`, `Average`,
//! `Max`), four annotation targets (`Ents`, `Spans(key)`, `Tag`, `Pos`), `Doc::char_span`
//! alignment modes (`Strict`, `Contract`, `Expand`), `SubwordTokenizer` offset + `spacy-alignments`
//! BIO/IOB2/BILUO span restoration, pure-Rust internal `filter_spans` overlap resolution, and
//! deterministic 6-item `exclude` serialization.

use std::any::Any;
use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_alignments::get_alignments;
use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::{AlignmentMode, Doc, SetEntsDefault};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads, msgpack_dumps, msgpack_loads};
use spacy_language::pipeline::{FactoryMeta, Pipe};
use spacy_tensor::Ints2d;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, score_spans, score_token_attr};
use spacy_training::traits::ScorablePipe;

use crate::backend::TrfDevice;
use crate::diag;
use crate::encoders::EncoderConfig;
use crate::hf_pipelines::heads::{LabelConfig, TokenClassificationModel};
use crate::hf_pipelines::text_classification::DEFAULT_HF_REVISION;
use crate::tokenization::{SubwordEncoding, SubwordTokenizer};

// DD:DQ-310 — Implement HFTokenClassificationPipe ("hf_token_pipe") with 5 AggregationStrategy modes, offset + spacy-alignments BIO/IOB2/BILUO span restoration, pure-Rust filter_spans, Ents/Spans/Tag/Pos targets, AlignmentMode 3 variants, and overwrite_ents.
// DD:DQ-311 — Implement 6-item exclude serialization and ScorablePipe on HFTokenClassificationPipe.

/// Default token-overlap stride matching upstream `spacy-huggingface-pipelines`.
pub const DEFAULT_TOKEN_STRIDE: usize = 16;

/// Hugging Face `TokenClassificationPipeline` subword/entity aggregation strategy (`DQ-310`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AggregationStrategy {
    /// Do not merge subwords or BIO tags; emit raw per-subword non-`"O"` predictions.
    None,
    /// Group consecutive subwords sharing the same BIO/IOB2/BILUO entity type (mean score).
    Simple,
    /// Group subwords per word using the first subword's label/score, then merge BIO spans.
    First,
    /// Average class probability vectors across subwords per word, then merge BIO spans (upstream default).
    #[default]
    Average,
    /// Select the maximum-confidence `(subword, class)` per word, then merge BIO spans.
    Max,
}

impl AggregationStrategy {
    /// Return the canonical lowercase string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Simple => "simple",
            Self::First => "first",
            Self::Average => "average",
            Self::Max => "max",
        }
    }
}

impl fmt::Display for AggregationStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AggregationStrategy {
    type Err = SpacyError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "simple" => Ok(Self::Simple),
            "first" => Ok(Self::First),
            "average" => Ok(Self::Average),
            "max" => Ok(Self::Max),
            other => Err(SpacyError::Config(format!(
                "unsupported hf_token_pipe aggregation_strategy '{other}' (expected none, simple, first, average, or max)"
            ))),
        }
    }
}

/// Target annotation destination for [`HFTokenClassificationPipe`] (`DQ-310`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TokenCatAnnotate {
    /// Write non-overlapping entity spans into `Doc::ents` via `Doc::set_ents` (upstream default).
    #[default]
    Ents,
    /// Write spans and `attrs["scores"]` into `Doc::spans[key]`.
    Spans(String),
    /// Write fine-grained tags onto covered tokens via `TokenMut::set_tag_str`.
    Tag,
    /// Write coarse-grained UPOS tags onto covered tokens via `TokenMut::set_pos_str`.
    Pos,
}

impl TokenCatAnnotate {
    /// Parse `(annotate, annotate_spans_key)` config fields into [`TokenCatAnnotate`].
    pub fn from_config(annotate: &str, spans_key: Option<&str>) -> Result<Self> {
        match annotate.trim().to_ascii_lowercase().as_str() {
            "ents" => Ok(Self::Ents),
            "spans" => match spans_key {
                Some(key) if !key.trim().is_empty() => Ok(Self::Spans(key.to_string())),
                _ => Err(SpacyError::Config(String::from(
                    "'annotate_spans_key' setting required to set spans annotations for hf_token_pipe",
                ))),
            },
            "tag" => Ok(Self::Tag),
            "pos" => Ok(Self::Pos),
            other => Err(SpacyError::Config(format!(
                "unsupported hf_token_pipe annotate target '{other}' (expected ents, spans, tag, or pos)"
            ))),
        }
    }
}

/// Character-level predicted span emitted by token classification aggregation (`DQ-310`).
#[derive(Debug, Clone, PartialEq)]
pub struct PredictedTokenSpan {
    /// Inclusive Unicode character start offset in `doc.text()`.
    pub start_char: usize,
    /// Exclusive Unicode character end offset in `doc.text()`.
    pub end_char: usize,
    /// Predicted entity/tag label string.
    pub label: String,
    /// Confidence score in `[0.0, 1.0]`.
    pub score: f64,
}

/// Return the [`FactoryMeta`] for `"hf_token_pipe"` matching upstream `spacy-huggingface-pipelines`.
#[must_use]
pub fn hf_token_pipe_factory_meta() -> FactoryMeta {
    let mut default_config = ConfigSection::new();
    default_config.insert("model", ConfigValue::String(String::new()));
    default_config.insert(
        "revision",
        ConfigValue::String(String::from(DEFAULT_HF_REVISION)),
    );
    default_config.insert("stride", ConfigValue::Int(DEFAULT_TOKEN_STRIDE as i64));
    default_config.insert(
        "aggregation_strategy",
        ConfigValue::String(String::from("average")),
    );
    default_config.insert("annotate", ConfigValue::String(String::from("ents")));
    default_config.insert("annotate_spans_key", ConfigValue::Null);
    default_config.insert(
        "alignment_mode",
        ConfigValue::String(String::from("strict")),
    );
    default_config.insert("overwrite_ents", ConfigValue::Bool(true));
    default_config.insert("scorer", ConfigValue::Null);
    default_config.insert("kwargs", ConfigValue::Section(ConfigSection::new()));

    FactoryMeta::new("hf_token_pipe").with_default_config(default_config)
}

/// Parse an alignment mode string (`"strict"`, `"contract"`, `"expand"`).
pub fn parse_alignment_mode(value: &str) -> Result<AlignmentMode> {
    match value.trim().to_ascii_lowercase().as_str() {
        "strict" => Ok(AlignmentMode::Strict),
        "contract" => Ok(AlignmentMode::Contract),
        "expand" => Ok(AlignmentMode::Expand),
        other => Err(SpacyError::Config(format!(
            "unsupported alignment_mode '{other}' (expected strict, contract, or expand)"
        ))),
    }
}

fn alignment_mode_to_str(mode: AlignmentMode) -> &'static str {
    match mode {
        AlignmentMode::Strict => "strict",
        AlignmentMode::Contract => "contract",
        AlignmentMode::Expand => "expand",
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct HfTokenPipeCfgWire {
    model_name: String,
    revision: String,
    stride: Option<usize>,
    aggregation_strategy: AggregationStrategy,
    annotate: TokenCatAnnotate,
    alignment_mode: String,
    overwrite_ents: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct HfTokenPipeBytesWire {
    cfg: Option<Vec<u8>>,
    vocab: Option<Vec<u8>>,
    tokenizer: Option<Vec<u8>>,
    encoder_config: Option<Vec<u8>>,
    label_config: Option<Vec<u8>>,
    model: Option<Vec<u8>>,
}

/// Inference-only Hugging Face token classification pipe (`"hf_token_pipe"`) (`DQ-310`, `DQ-311`).
///
/// Executes lock-free `&self` `Send + Sync` inference without mutating weights.
#[derive(Debug, Clone)]
pub struct HFTokenClassificationPipe {
    name: String,
    vocab: Arc<Vocab>,
    tokenizer: SubwordTokenizer,
    model: TokenClassificationModel,
    model_name: String,
    revision: String,
    stride: Option<usize>,
    aggregation_strategy: AggregationStrategy,
    annotate: TokenCatAnnotate,
    alignment_mode: AlignmentMode,
    overwrite_ents: bool,
    cfg: ConfigSection,
}

impl HFTokenClassificationPipe {
    /// Construct a new [`HFTokenClassificationPipe`] from a loaded tokenizer and token
    /// classification model.
    pub fn new(
        vocab: Arc<Vocab>,
        tokenizer: SubwordTokenizer,
        model: TokenClassificationModel,
        name: impl Into<String>,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "HFTokenClassificationPipe name must not be empty",
            )));
        }
        let max_len = model.encoder_config().model_max_length;
        let default_stride = if max_len > DEFAULT_TOKEN_STRIDE + 2 {
            Some(DEFAULT_TOKEN_STRIDE)
        } else {
            None
        };
        Ok(Self {
            name,
            vocab,
            tokenizer,
            model,
            model_name: String::new(),
            revision: String::from(DEFAULT_HF_REVISION),
            stride: default_stride,
            aggregation_strategy: AggregationStrategy::Average,
            annotate: TokenCatAnnotate::Ents,
            alignment_mode: AlignmentMode::Strict,
            overwrite_ents: true,
            cfg: hf_token_pipe_factory_meta().default_config,
        })
    }

    /// Load an [`HFTokenClassificationPipe`] from a local Hugging Face directory containing
    /// `config.json`, `tokenizer.json`, and `model.safetensors` (or sharded index).
    pub fn from_local_dir(
        vocab: Arc<Vocab>,
        dir: impl AsRef<Path>,
        name: impl Into<String>,
        device: TrfDevice,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let model = TokenClassificationModel::from_local_dir(dir, device)?;
        let tok_path = dir.join("tokenizer.json");
        if !tok_path.is_file() {
            return Err(SpacyError::Serialization {
                format: "json",
                message: format!(
                    "local Hugging Face token classification directory '{}' is missing 'tokenizer.json'",
                    dir.display()
                ),
            });
        }
        let tokenizer = SubwordTokenizer::from_file(&tok_path)?;
        let pipe = Self::new(vocab, tokenizer, model, name)?;
        Ok(pipe.with_model_name(dir.display().to_string()))
    }

    /// Download and construct an [`HFTokenClassificationPipe`] from Hugging Face Hub (`hub` feature only).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub(
        vocab: Arc<Vocab>,
        repo_id: &str,
        revision: Option<&str>,
        name: impl Into<String>,
        device: TrfDevice,
    ) -> Result<Self> {
        let client = crate::backend::HfHubClient::new();
        let model =
            TokenClassificationModel::from_hf_hub_with_client(&client, repo_id, revision, device)?;
        let tok_path = client.get_model_file_with_revision(repo_id, "tokenizer.json", revision)?;
        let tokenizer = SubwordTokenizer::from_file(&tok_path)?;
        let mut pipe = Self::new(vocab, tokenizer, model, name)?;
        pipe.model_name = repo_id.to_string();
        if let Some(rev) = revision {
            pipe.revision = rev.to_string();
        }
        Ok(pipe)
    }

    /// Construct a deterministic synthetic [`HFTokenClassificationPipe`] for offline CI testing.
    pub fn from_config_random(
        vocab: Arc<Vocab>,
        tokenizer: SubwordTokenizer,
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        name: impl Into<String>,
        seed: u64,
        device: TrfDevice,
    ) -> Result<Self> {
        let model =
            TokenClassificationModel::from_config_random(encoder_cfg, label_cfg, seed, device)?;
        Self::new(vocab, tokenizer, model, name)
    }

    /// Set the recorded model identifier or directory path.
    #[must_use]
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = model_name.into();
        self
    }

    /// Set the recorded revision string.
    #[must_use]
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    /// Configure the optional window-overlap stride (`None` truncates at `model_max_length`).
    pub fn with_stride(mut self, stride: Option<usize>) -> Result<Self> {
        if let Some(s) = stride {
            let max_len = self.model.encoder_config().model_max_length;
            if s >= max_len {
                return Err(SpacyError::Config(format!(
                    "hf_token_pipe stride ({s}) must be strictly smaller than model_max_length ({max_len})"
                )));
            }
        }
        self.stride = stride;
        Ok(self)
    }

    /// Set the [`AggregationStrategy`].
    #[must_use]
    pub fn with_aggregation_strategy(mut self, strategy: AggregationStrategy) -> Self {
        self.aggregation_strategy = strategy;
        self
    }

    /// Set the [`TokenCatAnnotate`] destination.
    pub fn with_annotate(mut self, annotate: TokenCatAnnotate) -> Result<Self> {
        if let TokenCatAnnotate::Spans(ref key) = annotate
            && key.trim().is_empty()
        {
            return Err(SpacyError::Config(String::from(
                "'annotate_spans_key' setting required to set spans annotations for hf_token_pipe",
            )));
        }
        self.annotate = annotate;
        Ok(self)
    }

    /// Set the `Doc::char_span` [`AlignmentMode`].
    #[must_use]
    pub fn with_alignment_mode(mut self, mode: AlignmentMode) -> Self {
        self.alignment_mode = mode;
        self
    }

    /// Configure whether `Ents` mode overwrites existing entities (`true`) or preserves them (`false`).
    #[must_use]
    pub fn with_overwrite_ents(mut self, overwrite: bool) -> Self {
        self.overwrite_ents = overwrite;
        self
    }

    /// Attach a [`ConfigSection`] snapshot for `Pipe::cfg`.
    #[must_use]
    pub fn with_cfg(mut self, cfg: ConfigSection) -> Self {
        self.cfg = cfg;
        self
    }

    /// Return the configured model name or directory path.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Return the configured revision string.
    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Return the configured overlap stride.
    #[must_use]
    pub const fn stride(&self) -> Option<usize> {
        self.stride
    }

    /// Return the configured [`AggregationStrategy`].
    #[must_use]
    pub const fn aggregation_strategy(&self) -> AggregationStrategy {
        self.aggregation_strategy
    }

    /// Return the configured [`TokenCatAnnotate`] target.
    #[must_use]
    pub const fn annotate(&self) -> &TokenCatAnnotate {
        &self.annotate
    }

    /// Return the configured [`AlignmentMode`].
    #[must_use]
    pub const fn alignment_mode(&self) -> AlignmentMode {
        self.alignment_mode
    }

    /// Return whether `Ents` mode overwrites existing entities.
    #[must_use]
    pub const fn overwrite_ents(&self) -> bool {
        self.overwrite_ents
    }

    /// Return the deterministic ordered list of label names (`0..num_labels`).
    #[must_use]
    pub fn labels(&self) -> Vec<String> {
        self.model.label_config().ordered_labels()
    }

    /// Borrow the underlying [`SubwordTokenizer`].
    #[must_use]
    pub const fn tokenizer(&self) -> &SubwordTokenizer {
        &self.tokenizer
    }

    /// Borrow the underlying [`TokenClassificationModel`].
    #[must_use]
    pub const fn model(&self) -> &TokenClassificationModel {
        &self.model
    }

    /// Borrow the shared [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Predict aggregated character-level spans for `doc` lock-free (`&self`).
    pub fn predict_doc(&self, doc: &Doc) -> Result<Vec<PredictedTokenSpan>> {
        if doc.is_empty() || doc.text().trim().is_empty() {
            return Ok(Vec::new());
        }
        let enc = self.tokenizer.encode(doc.text(), true)?;
        if enc.ids.is_empty() {
            return Ok(Vec::new());
        }

        let subword_probs = self.run_subword_probabilities(&enc)?;
        let mut subwords = Vec::new();
        for (idx, probs) in subword_probs.into_iter().enumerate() {
            let is_special = enc.special_tokens_mask.get(idx).copied().unwrap_or(0) != 0;
            if is_special {
                continue;
            }
            let (start_char, end_char) = enc.offsets.get(idx).copied().unwrap_or((0, 0));
            // DD:DQ-347 — Match encoded token lookup explicitly instead of unwrap_or_default.
            let token_str = match enc.tokens.get(idx) {
                Some(tok) => tok.clone(),
                None => String::new(),
            };
            subwords.push(SubwordPrediction {
                token: token_str,
                start_char,
                end_char,
                probs,
            });
        }

        if subwords.is_empty() {
            return Ok(Vec::new());
        }

        let doc_tokens: Vec<(&str, usize, usize)> = doc
            .iter()
            .map(|t| (t.text(), t.idx(), t.idx() + t.text().chars().count()))
            .collect();
        aggregate_subword_predictions(
            &doc_tokens,
            &subwords,
            self.model.label_config(),
            self.aggregation_strategy,
        )
    }

    fn run_subword_probabilities(&self, enc: &SubwordEncoding) -> Result<Vec<Vec<f32>>> {
        let max_len = self.model.encoder_config().model_max_length;
        let pad_id = self.model.encoder_config().pad_token_id as i32;
        let num_labels = self.model.num_labels();

        if enc.ids.len() <= max_len {
            let seq_len = enc.ids.len();
            let ids_vec = u32_slice_to_i32(&enc.ids)?;
            let mask_vec = vec![1i32; seq_len];
            let tt_opt = build_optional_type_ids(&enc.type_ids)?;
            let ids_mat = Ints2d::from_vec(1, seq_len, ids_vec)?;
            let mask_mat = Ints2d::from_vec(1, seq_len, mask_vec)?;
            let probs = self
                .model
                .predict_probabilities(&ids_mat, &mask_mat, tt_opt.as_ref())?;
            let raw = probs.as_slice()?;
            let mut out = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                out.push(raw[pos * num_labels..(pos + 1) * num_labels].to_vec());
            }
            return Ok(out);
        }

        let Some(overlap) = self.stride else {
            diag::warn_truncation(enc.ids.len(), max_len, 0);
            let ids_vec = u32_slice_to_i32(&enc.ids[..max_len])?;
            let mask_vec = vec![1i32; max_len];
            let tt_opt = build_optional_type_ids(&enc.type_ids[..max_len])?;
            let ids_mat = Ints2d::from_vec(1, max_len, ids_vec)?;
            let mask_mat = Ints2d::from_vec(1, max_len, mask_vec)?;
            let probs = self
                .model
                .predict_probabilities(&ids_mat, &mask_mat, tt_opt.as_ref())?;
            let raw = probs.as_slice()?;
            let mut out = Vec::with_capacity(enc.ids.len());
            for pos in 0..max_len {
                out.push(raw[pos * num_labels..(pos + 1) * num_labels].to_vec());
            }
            // Any truncated tail receives uniform zero-filled placeholder (ignored if special, or low-confidence).
            out.truncate(max_len);
            return Ok(out);
        };

        // Strided overlapping windows preserving leading/trailing special tokens.
        let prefix_len = enc
            .special_tokens_mask
            .iter()
            .take_while(|&&m| m != 0)
            .count();
        let suffix_len = enc
            .special_tokens_mask
            .iter()
            .rev()
            .take_while(|&&m| m != 0)
            .count();
        let total = enc.ids.len();
        let content_end = total.saturating_sub(suffix_len);
        let content_start = prefix_len.min(content_end);
        let special_budget = content_start + (total - content_end);

        if max_len <= special_budget {
            return Err(SpacyError::Config(format!(
                "model_max_length ({max_len}) must exceed special token count ({special_budget})"
            )));
        }
        let content_max = max_len - special_budget;
        let eff_overlap = overlap.min(content_max.saturating_sub(1));
        let step = content_max - eff_overlap;
        let content_len = content_end - content_start;

        let mut win_ranges: Vec<(usize, usize)> = Vec::new();
        let mut pos = 0usize;
        while pos < content_len {
            let end = (pos + content_max).min(content_len);
            win_ranges.push((pos, end));
            if end == content_len {
                break;
            }
            pos += step;
        }

        let num_win = win_ranges.len();
        let padded_wlen = win_ranges
            .iter()
            .map(|(s, e)| special_budget + (e - s))
            .max()
            .unwrap_or(0);

        let mut input_ids = Vec::with_capacity(num_win * padded_wlen);
        let mut attention_mask = Vec::with_capacity(num_win * padded_wlen);
        let mut token_type_ids = Vec::with_capacity(num_win * padded_wlen);
        let mut has_nonzero_type = false;

        for &(cs, ce) in &win_ranges {
            let mut w_ids = Vec::with_capacity(padded_wlen);
            let mut w_types = Vec::with_capacity(padded_wlen);
            w_ids.extend_from_slice(&enc.ids[..content_start]);
            w_types.extend_from_slice(&enc.type_ids[..content_start]);
            w_ids.extend_from_slice(&enc.ids[content_start + cs..content_start + ce]);
            w_types.extend_from_slice(&enc.type_ids[content_start + cs..content_start + ce]);
            w_ids.extend_from_slice(&enc.ids[content_end..]);
            w_types.extend_from_slice(&enc.type_ids[content_end..]);

            let valid_len = w_ids.len();
            for col in 0..padded_wlen {
                if col < valid_len {
                    let tid = i32::try_from(w_ids[col]).map_err(|_| {
                        SpacyError::InvalidInput(format!(
                            "subword token id {} exceeds i32::MAX",
                            w_ids[col]
                        ))
                    })?;
                    let tty = i32::try_from(w_types[col]).map_err(|_| {
                        SpacyError::InvalidInput(String::from("token_type_id exceeds i32::MAX"))
                    })?;
                    if tty != 0 {
                        has_nonzero_type = true;
                    }
                    input_ids.push(tid);
                    attention_mask.push(1);
                    token_type_ids.push(tty);
                } else {
                    input_ids.push(pad_id);
                    attention_mask.push(0);
                    token_type_ids.push(0);
                }
            }
        }

        let ids_mat = Ints2d::from_vec(num_win, padded_wlen, input_ids)?;
        let mask_mat = Ints2d::from_vec(num_win, padded_wlen, attention_mask)?;
        let tt_opt = if has_nonzero_type {
            Some(Ints2d::from_vec(num_win, padded_wlen, token_type_ids)?)
        } else {
            None
        };
        let probs_mat = self
            .model
            .predict_probabilities(&ids_mat, &mask_mat, tt_opt.as_ref())?;
        let raw = probs_mat.as_slice()?;

        // Disambiguate overlapping regions by choosing the window where each token sits farthest
        // from the interior window boundary (matching HF TokenClassificationPipeline stride rule).
        let mut resolved: Vec<Option<Vec<f32>>> = vec![None; total];
        let mut best_margin: Vec<usize> = vec![0; total];

        for (w_idx, &(cs, ce)) in win_ranges.iter().enumerate() {
            let win_len = ce - cs;
            let has_left_neighbor = w_idx > 0;
            let has_right_neighbor = w_idx + 1 < num_win;

            for local in 0..win_len {
                let global_idx = content_start + cs + local;
                let left_dist = if has_left_neighbor {
                    local + 1
                } else {
                    usize::MAX
                };
                let right_dist = if has_right_neighbor {
                    win_len - local
                } else {
                    usize::MAX
                };
                let margin = left_dist.min(right_dist);
                if resolved[global_idx].is_none() || margin > best_margin[global_idx] {
                    let col = content_start + local;
                    let flat = (w_idx * padded_wlen + col) * num_labels;
                    resolved[global_idx] = Some(raw[flat..flat + num_labels].to_vec());
                    best_margin[global_idx] = margin;
                }
            }
        }

        let mut out = Vec::with_capacity(total);
        for item in resolved {
            out.push(item.unwrap_or_else(|| vec![0.0_f32; num_labels]));
        }
        Ok(out)
    }

    fn apply_predictions(&self, doc: &mut Doc, predicted: &[PredictedTokenSpan]) -> Result<()> {
        if doc.is_empty() || doc.text().trim().is_empty() {
            if let TokenCatAnnotate::Spans(ref key) = self.annotate {
                let mut empty_group = SpanGroup::new(key.clone());
                empty_group
                    .attrs_mut()
                    .insert(String::from("scores"), ExtValue::Array(Vec::new()));
                doc.set_span_group(key.clone(), empty_group)?;
            }
            return Ok(());
        }

        // Map character spans onto spaCy token boundaries via Doc::char_span(alignment_mode).
        let mut aligned: Vec<AlignedCandidate> = Vec::new();
        for cand in predicted {
            match doc.char_span(cand.start_char, cand.end_char, self.alignment_mode)? {
                Some(span) if span.start() < span.end() => {
                    let label_id = doc.vocab().strings().add(&cand.label)?;
                    aligned.push(AlignedCandidate {
                        record: SpanRecord::with_label(span.start(), span.end(), label_id),
                        label: cand.label.clone(),
                        score: cand.score,
                    });
                }
                _ => {
                    tracing::warn!(
                        start_char = cand.start_char,
                        end_char = cand.end_char,
                        label = %cand.label,
                        "skipping hf_token_pipe annotation that could not be aligned to token boundaries"
                    );
                }
            }
        }

        match &self.annotate {
            TokenCatAnnotate::Ents => {
                let records = if self.overwrite_ents || doc.ents().is_empty() {
                    let filtered = filter_aligned_candidates(&aligned);
                    filtered.into_iter().map(|c| c.record).collect::<Vec<_>>()
                } else {
                    let existing: Vec<SpanRecord> =
                        doc.ents().into_iter().map(SpanRecord::from_span).collect();
                    let mut occupied = vec![false; doc.len()];
                    for rec in &existing {
                        for slot in &mut occupied[rec.start..rec.end] {
                            *slot = true;
                        }
                    }
                    let non_conflicting: Vec<AlignedCandidate> = aligned
                        .into_iter()
                        .filter(|c| occupied[c.record.start..c.record.end].iter().all(|&u| !u))
                        .collect();
                    let mut merged = existing;
                    for c in filter_aligned_candidates(&non_conflicting) {
                        merged.push(c.record);
                    }
                    merged.sort_by_key(|r| (r.start, r.end));
                    merged
                };
                doc.set_ents(&records, SetEntsDefault::Outside)?;
            }
            TokenCatAnnotate::Spans(key) => {
                let filtered = filter_aligned_candidates(&aligned);
                let mut records = Vec::with_capacity(filtered.len());
                let mut scores = Vec::with_capacity(filtered.len());
                for c in filtered {
                    records.push(c.record);
                    scores.push(ExtValue::Float(c.score));
                }
                let mut group = SpanGroup::with_spans(key.clone(), records);
                group
                    .attrs_mut()
                    .insert(String::from("scores"), ExtValue::Array(scores));
                doc.set_span_group(key.clone(), group)?;
            }
            TokenCatAnnotate::Tag => {
                let filtered = filter_aligned_candidates(&aligned);
                for c in filtered {
                    for tok_idx in c.record.start..c.record.end {
                        doc.token_mut(tok_idx)
                            .ok_or_else(|| {
                                SpacyError::Internal(format!(
                                    "token index {tok_idx} out of bounds for Doc"
                                ))
                            })?
                            .set_tag_str(&c.label)?;
                    }
                }
            }
            TokenCatAnnotate::Pos => {
                let filtered = filter_aligned_candidates(&aligned);
                for c in filtered {
                    for tok_idx in c.record.start..c.record.end {
                        doc.token_mut(tok_idx)
                            .ok_or_else(|| {
                                SpacyError::Internal(format!(
                                    "token index {tok_idx} out of bounds for Doc"
                                ))
                            })?
                            .set_pos_str(&c.label)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct AlignedCandidate {
    record: SpanRecord,
    label: String,
    score: f64,
}

/// Pure safe Rust `filter_spans` overlap resolver matching `spacy.util.filter_spans` and
/// `spacy_rules::matcher::filter_spans`: prioritizes `(length desc, start asc, input order)`
/// and returns non-overlapping spans sorted by `(start asc, end asc)` (`DQ-310`).
fn filter_aligned_candidates(candidates: &[AlignedCandidate]) -> Vec<AlignedCandidate> {
    let mut indexed: Vec<(usize, &AlignedCandidate)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.record.start < c.record.end)
        .collect();
    if indexed.is_empty() {
        return Vec::new();
    }

    indexed.sort_by_key(|(orig_idx, c)| {
        (
            Reverse(c.record.end - c.record.start),
            c.record.start,
            *orig_idx,
        )
    });

    let max_end = indexed.iter().map(|(_, c)| c.record.end).max().unwrap_or(0);
    let mut occupied = vec![false; max_end];
    let mut selected: Vec<AlignedCandidate> = Vec::new();

    for (_, cand) in indexed {
        let s = cand.record.start;
        let e = cand.record.end;
        if occupied[s..e].iter().all(|&used| !used) {
            for slot in &mut occupied[s..e] {
                *slot = true;
            }
            selected.push(cand.clone());
        }
    }

    selected.sort_by_key(|c| (c.record.start, c.record.end));
    selected
}

/// Per-subword prediction input to [`aggregate_subword_predictions`].
#[derive(Debug, Clone)]
pub struct SubwordPrediction {
    /// Subword token string.
    pub token: String,
    /// Inclusive Unicode character start offset in source text.
    pub start_char: usize,
    /// Exclusive Unicode character end offset in source text.
    pub end_char: usize,
    /// Softmax probability distribution over `0..num_labels`.
    pub probs: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BioTag<'a> {
    Outside,
    Begin(&'a str),
    Inside(&'a str),
    Last(&'a str),
    Unit(&'a str),
    Plain(&'a str),
}

fn parse_bio_tag(label: &str) -> BioTag<'_> {
    if label == "O" {
        return BioTag::Outside;
    }
    if let Some(rest) = label.strip_prefix("B-") {
        return BioTag::Begin(rest);
    }
    if let Some(rest) = label.strip_prefix("I-") {
        return BioTag::Inside(rest);
    }
    if let Some(rest) = label
        .strip_prefix("L-")
        .or_else(|| label.strip_prefix("E-"))
    {
        return BioTag::Last(rest);
    }
    if let Some(rest) = label
        .strip_prefix("U-")
        .or_else(|| label.strip_prefix("S-"))
    {
        return BioTag::Unit(rest);
    }
    BioTag::Plain(label)
}

fn argmax_prob(probs: &[f32]) -> Result<(usize, f64)> {
    if probs.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "empty class probability slice in token classification aggregation",
        )));
    }
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (idx, &p) in probs.iter().enumerate() {
        if !p.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "non-finite token probability ({p}) at class {idx}"
            )));
        }
        let pf = f64::from(p);
        if pf > best_val {
            best_val = pf;
            best_idx = idx;
        }
    }
    Ok((best_idx, best_val))
}

fn clean_subword_piece(token: &str) -> String {
    let trimmed = token
        .strip_prefix("##")
        .or_else(|| token.strip_prefix('\u{2581}'))
        .or_else(|| token.strip_prefix('\u{0120}'))
        .unwrap_or(token);
    if trimmed.is_empty() {
        token.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Group subword indices by spaCy `Doc` token using character offsets when available and
/// `crates/spacy-alignments` (`get_alignments`) for exact word-level fallback (`DQ-310`).
fn group_subwords_by_word(
    doc_tokens: &[(&str, usize, usize)],
    subwords: &[SubwordPrediction],
) -> Vec<(usize, usize, Vec<usize>)> {
    if doc_tokens.is_empty() || subwords.is_empty() {
        return Vec::new();
    }

    let has_valid_offsets = subwords.iter().any(|sw| sw.start_char < sw.end_char);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); doc_tokens.len()];

    if has_valid_offsets {
        let mut unassigned = Vec::new();
        for (sw_idx, sw) in subwords.iter().enumerate() {
            if sw.start_char >= sw.end_char {
                unassigned.push(sw_idx);
                continue;
            }
            let mut matched = false;
            for (tok_idx, &(_, ts, te)) in doc_tokens.iter().enumerate() {
                if sw.start_char < te && sw.end_char > ts {
                    groups[tok_idx].push(sw_idx);
                    matched = true;
                    break;
                }
            }
            if !matched {
                unassigned.push(sw_idx);
            }
        }
        if !unassigned.is_empty() {
            let doc_strs: Vec<&str> = doc_tokens.iter().map(|&(t, _, _)| t).collect();
            let sw_clean: Vec<String> = subwords
                .iter()
                .map(|s| clean_subword_piece(&s.token))
                .collect();
            let sw_refs: Vec<&str> = sw_clean.iter().map(String::as_str).collect();
            let (_a2b, b2a) = get_alignments(&doc_strs, &sw_refs);
            for sw_idx in unassigned {
                if let Some(&tok_idx) = b2a.get(sw_idx).and_then(|v| v.first())
                    && tok_idx < groups.len()
                {
                    groups[tok_idx].push(sw_idx);
                }
            }
        }
    } else {
        let doc_strs: Vec<&str> = doc_tokens.iter().map(|&(t, _, _)| t).collect();
        let sw_clean: Vec<String> = subwords
            .iter()
            .map(|s| clean_subword_piece(&s.token))
            .collect();
        let sw_refs: Vec<&str> = sw_clean.iter().map(String::as_str).collect();
        let (a2b, _b2a) = get_alignments(&doc_strs, &sw_refs);
        for (tok_idx, sw_list) in a2b.into_iter().enumerate() {
            if tok_idx < groups.len() {
                groups[tok_idx] = sw_list;
            }
        }
    }

    let mut result = Vec::new();
    for (tok_idx, mut sw_indices) in groups.into_iter().enumerate() {
        if sw_indices.is_empty() {
            continue;
        }
        sw_indices.sort_unstable();
        sw_indices.dedup();
        let (_, ts, te) = doc_tokens[tok_idx];
        let min_s = sw_indices
            .iter()
            .filter_map(|&i| {
                let sw = &subwords[i];
                (sw.start_char < sw.end_char).then_some(sw.start_char)
            })
            .min()
            .unwrap_or(ts);
        let max_e = sw_indices
            .iter()
            .filter_map(|&i| {
                let sw = &subwords[i];
                (sw.start_char < sw.end_char).then_some(sw.end_char)
            })
            .max()
            .unwrap_or(te);
        result.push((min_s, max_e, sw_indices));
    }
    result
}

struct TaggedUnit<'a> {
    start_char: usize,
    end_char: usize,
    label: &'a str,
    score: f64,
}

fn merge_bio_units(units: &[TaggedUnit<'_>]) -> Vec<PredictedTokenSpan> {
    struct Active<'a> {
        start_char: usize,
        end_char: usize,
        entity_type: &'a str,
        score_sum: f64,
        count: usize,
    }

    fn flush(active: &mut Option<Active<'_>>, out: &mut Vec<PredictedTokenSpan>) {
        if let Some(a) = active.take() {
            out.push(PredictedTokenSpan {
                start_char: a.start_char,
                end_char: a.end_char,
                label: a.entity_type.to_string(),
                score: a.score_sum / (a.count as f64),
            });
        }
    }

    let mut out = Vec::new();
    let mut active: Option<Active<'_>> = None;

    for u in units {
        match parse_bio_tag(u.label) {
            BioTag::Outside => flush(&mut active, &mut out),
            BioTag::Unit(ty) => {
                flush(&mut active, &mut out);
                out.push(PredictedTokenSpan {
                    start_char: u.start_char,
                    end_char: u.end_char,
                    label: ty.to_string(),
                    score: u.score,
                });
            }
            BioTag::Begin(ty) => {
                flush(&mut active, &mut out);
                active = Some(Active {
                    start_char: u.start_char,
                    end_char: u.end_char,
                    entity_type: ty,
                    score_sum: u.score,
                    count: 1,
                });
            }
            BioTag::Inside(ty) | BioTag::Plain(ty) => {
                if let Some(ref mut a) = active
                    && a.entity_type == ty
                {
                    a.end_char = u.end_char;
                    a.score_sum += u.score;
                    a.count += 1;
                } else {
                    flush(&mut active, &mut out);
                    active = Some(Active {
                        start_char: u.start_char,
                        end_char: u.end_char,
                        entity_type: ty,
                        score_sum: u.score,
                        count: 1,
                    });
                }
            }
            BioTag::Last(ty) => {
                if let Some(ref mut a) = active
                    && a.entity_type == ty
                {
                    a.end_char = u.end_char;
                    a.score_sum += u.score;
                    a.count += 1;
                    flush(&mut active, &mut out);
                } else {
                    flush(&mut active, &mut out);
                    out.push(PredictedTokenSpan {
                        start_char: u.start_char,
                        end_char: u.end_char,
                        label: ty.to_string(),
                        score: u.score,
                    });
                }
            }
        }
    }
    flush(&mut active, &mut out);
    out
}

/// Aggregate subword probability predictions into character-level [`PredictedTokenSpan`]s under
/// any of the 5 [`AggregationStrategy`] modes (`DQ-310`).
pub fn aggregate_subword_predictions(
    doc_tokens: &[(&str, usize, usize)],
    subwords: &[SubwordPrediction],
    label_config: &LabelConfig,
    strategy: AggregationStrategy,
) -> Result<Vec<PredictedTokenSpan>> {
    if subwords.is_empty() {
        return Ok(Vec::new());
    }
    let num_labels = label_config.num_labels();
    for (idx, sw) in subwords.iter().enumerate() {
        if sw.probs.len() != num_labels {
            return Err(SpacyError::Tensor(format!(
                "subword {idx} probability length ({}) does not match num_labels ({num_labels})",
                sw.probs.len()
            )));
        }
    }

    match strategy {
        AggregationStrategy::None => {
            let mut out = Vec::new();
            for sw in subwords {
                let (cls, score) = argmax_prob(&sw.probs)?;
                let label = label_config.label_for(cls).ok_or_else(|| {
                    SpacyError::Internal(format!("missing label for class index {cls}"))
                })?;
                if label != "O" && sw.start_char < sw.end_char {
                    out.push(PredictedTokenSpan {
                        start_char: sw.start_char,
                        end_char: sw.end_char,
                        label: label.to_string(),
                        score,
                    });
                }
            }
            Ok(out)
        }
        AggregationStrategy::Simple => {
            let mut units = Vec::with_capacity(subwords.len());
            for sw in subwords {
                let (cls, score) = argmax_prob(&sw.probs)?;
                let label = label_config.label_for(cls).ok_or_else(|| {
                    SpacyError::Internal(format!("missing label for class index {cls}"))
                })?;
                if sw.start_char < sw.end_char {
                    units.push(TaggedUnit {
                        start_char: sw.start_char,
                        end_char: sw.end_char,
                        label,
                        score,
                    });
                }
            }
            Ok(merge_bio_units(&units))
        }
        AggregationStrategy::First | AggregationStrategy::Average | AggregationStrategy::Max => {
            let word_groups = group_subwords_by_word(doc_tokens, subwords);
            let mut units = Vec::with_capacity(word_groups.len());
            for (ws, we, sw_indices) in word_groups {
                let (cls, score) = match strategy {
                    AggregationStrategy::First => argmax_prob(&subwords[sw_indices[0]].probs)?,
                    AggregationStrategy::Average => {
                        let k = sw_indices.len() as f64;
                        let mut avg = vec![0.0_f32; num_labels];
                        for &i in &sw_indices {
                            for (c, &p) in subwords[i].probs.iter().enumerate() {
                                if !p.is_finite() {
                                    return Err(SpacyError::Tensor(format!(
                                        "non-finite token probability ({p}) at subword {i} class {c}"
                                    )));
                                }
                                avg[c] += (f64::from(p) / k) as f32;
                            }
                        }
                        argmax_prob(&avg)?
                    }
                    AggregationStrategy::Max => {
                        let mut best_cls = 0usize;
                        let mut best_score = f64::NEG_INFINITY;
                        for &i in &sw_indices {
                            let (c, s) = argmax_prob(&subwords[i].probs)?;
                            if s > best_score {
                                best_score = s;
                                best_cls = c;
                            }
                        }
                        (best_cls, best_score)
                    }
                    AggregationStrategy::None | AggregationStrategy::Simple => {
                        return Err(SpacyError::Internal(String::from(
                            "unexpected non-word aggregation strategy",
                        )));
                    }
                };
                let label = label_config.label_for(cls).ok_or_else(|| {
                    SpacyError::Internal(format!("missing label for class index {cls}"))
                })?;
                units.push(TaggedUnit {
                    start_char: ws,
                    end_char: we,
                    label,
                    score,
                });
            }
            Ok(merge_bio_units(&units))
        }
    }
}

fn u32_slice_to_i32(ids: &[u32]) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(i32::try_from(id).map_err(|_| {
            SpacyError::InvalidInput(format!("subword token id {id} exceeds i32::MAX"))
        })?);
    }
    Ok(out)
}

fn build_optional_type_ids(type_ids: &[u32]) -> Result<Option<Ints2d>> {
    if type_ids.iter().all(|&t| t == 0) {
        return Ok(None);
    }
    let vals = u32_slice_to_i32(type_ids)?;
    Ok(Some(Ints2d::from_vec(1, vals.len(), vals)?))
}

impl Pipe for HFTokenClassificationPipe {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        let predicted = self.predict_doc(doc)?;
        self.apply_predictions(doc, &predicted)
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        for doc in docs {
            self.call(doc)?;
        }
        Ok(())
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn cfg(&self) -> Option<ConfigSection> {
        Some(self.cfg.clone())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        let cfg = if excl.contains("cfg") {
            None
        } else {
            let wire = HfTokenPipeCfgWire {
                model_name: self.model_name.clone(),
                revision: self.revision.clone(),
                stride: self.stride,
                aggregation_strategy: self.aggregation_strategy,
                annotate: self.annotate.clone(),
                alignment_mode: alignment_mode_to_str(self.alignment_mode).to_string(),
                overwrite_ents: self.overwrite_ents,
            };
            Some(json_dumps(&wire)?.into_bytes())
        };
        let vocab = if excl.contains("vocab") {
            None
        } else {
            Some(self.vocab.to_bytes(&[])?)
        };
        let tokenizer = if excl.contains("tokenizer") {
            None
        } else {
            Some(self.tokenizer.to_bytes()?)
        };
        let encoder_config = if excl.contains("encoder_config") {
            None
        } else {
            Some(self.model.encoder_config().to_hf_json()?.into_bytes())
        };
        let label_config = if excl.contains("label_config") {
            None
        } else {
            Some(self.model.label_config().to_hf_json()?.into_bytes())
        };
        let model = if excl.contains("model") {
            None
        } else {
            Some(self.model.to_safetensors_bytes()?)
        };

        msgpack_dumps(&HfTokenPipeBytesWire {
            cfg,
            vocab,
            tokenizer,
            encoder_config,
            label_config,
            model,
        })
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        let wire: HfTokenPipeBytesWire = msgpack_loads(bytes)?;

        if !excl.contains("cfg") {
            let raw = wire.cfg.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTokenClassificationPipe payload missing required 'cfg' entry",
                ),
            })?;
            let json_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in HFTokenClassificationPipe cfg: {err}"),
            })?;
            let cfg_wire: HfTokenPipeCfgWire = json_loads(json_str)?;
            self.model_name = cfg_wire.model_name;
            self.revision = cfg_wire.revision;
            self.stride = cfg_wire.stride;
            self.aggregation_strategy = cfg_wire.aggregation_strategy;
            self.annotate = cfg_wire.annotate;
            self.alignment_mode = parse_alignment_mode(&cfg_wire.alignment_mode)?;
            self.overwrite_ents = cfg_wire.overwrite_ents;
        }

        if !excl.contains("vocab") {
            let raw = wire.vocab.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTokenClassificationPipe payload missing required 'vocab' entry",
                ),
            })?;
            self.vocab.from_bytes(&raw, &[])?;
        }

        if !excl.contains("tokenizer") {
            let raw = wire.tokenizer.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTokenClassificationPipe payload missing required 'tokenizer' entry",
                ),
            })?;
            self.tokenizer = SubwordTokenizer::from_bytes(&raw)?;
        }

        let loaded_enc_cfg = if !excl.contains("encoder_config") {
            let raw = wire
                .encoder_config
                .ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from(
                        "HFTokenClassificationPipe payload missing required 'encoder_config' entry",
                    ),
                })?;
            let json_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in encoder_config: {err}"),
            })?;
            Some(EncoderConfig::from_hf_json(json_str)?)
        } else {
            None
        };

        let loaded_label_cfg = if !excl.contains("label_config") {
            let raw = wire.label_config.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTokenClassificationPipe payload missing required 'label_config' entry",
                ),
            })?;
            let json_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in label_config: {err}"),
            })?;
            Some(LabelConfig::from_hf_json(json_str)?)
        } else {
            None
        };

        if !excl.contains("model") {
            let raw = wire.model.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTokenClassificationPipe payload missing required 'model' entry",
                ),
            })?;
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            self.model = TokenClassificationModel::from_configs_and_safetensors_bytes(
                enc_cfg,
                lbl_cfg,
                &raw,
                self.model.device(),
            )?;
        } else if loaded_enc_cfg.is_some() || loaded_label_cfg.is_some() {
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            let existing_bytes = self.model.to_safetensors_bytes()?;
            self.model = TokenClassificationModel::from_configs_and_safetensors_bytes(
                enc_cfg,
                lbl_cfg,
                &existing_bytes,
                self.model.device(),
            )?;
        }

        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();
        fs::create_dir_all(path)?;

        if !excl.contains("cfg") {
            let wire = HfTokenPipeCfgWire {
                model_name: self.model_name.clone(),
                revision: self.revision.clone(),
                stride: self.stride,
                aggregation_strategy: self.aggregation_strategy,
                annotate: self.annotate.clone(),
                alignment_mode: alignment_mode_to_str(self.alignment_mode).to_string(),
                overwrite_ents: self.overwrite_ents,
            };
            fs::write(path.join("cfg"), json_dumps(&wire)?)?;
        }
        if !excl.contains("vocab") {
            self.vocab.to_disk(path.join("vocab"), &[])?;
        }
        if !excl.contains("tokenizer") {
            self.tokenizer.to_disk(path.join("tokenizer.json"))?;
        }
        if !excl.contains("encoder_config") {
            fs::write(
                path.join("encoder_config.json"),
                self.model.encoder_config().to_hf_json()?,
            )?;
        }
        if !excl.contains("label_config") {
            fs::write(
                path.join("label_config.json"),
                self.model.label_config().to_hf_json()?,
            )?;
        }
        if !excl.contains("model") {
            fs::write(
                path.join("model.safetensors"),
                self.model.to_safetensors_bytes()?,
            )?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let excl: BTreeSet<&str> = exclude.iter().copied().collect();

        if !excl.contains("cfg") {
            let cfg_path = path.join("cfg");
            if !cfg_path.is_file() {
                return Err(SpacyError::Serialization {
                    format: "json",
                    message: format!(
                        "HFTokenClassificationPipe directory '{}' missing required 'cfg' file",
                        path.display()
                    ),
                });
            }
            let raw = fs::read_to_string(&cfg_path)?;
            let cfg_wire: HfTokenPipeCfgWire = json_loads(&raw)?;
            self.model_name = cfg_wire.model_name;
            self.revision = cfg_wire.revision;
            self.stride = cfg_wire.stride;
            self.aggregation_strategy = cfg_wire.aggregation_strategy;
            self.annotate = cfg_wire.annotate;
            self.alignment_mode = parse_alignment_mode(&cfg_wire.alignment_mode)?;
            self.overwrite_ents = cfg_wire.overwrite_ents;
        }
        if !excl.contains("vocab") {
            let vocab_dir = path.join("vocab");
            if !vocab_dir.is_dir() {
                return Err(SpacyError::Serialization {
                    format: "msgpack",
                    message: format!(
                        "HFTokenClassificationPipe directory '{}' missing required 'vocab' directory",
                        path.display()
                    ),
                });
            }
            self.vocab.from_disk(&vocab_dir, &[])?;
        }
        if !excl.contains("tokenizer") {
            let tok_path = path.join("tokenizer.json");
            if !tok_path.is_file() {
                return Err(SpacyError::Serialization {
                    format: "json",
                    message: format!(
                        "HFTokenClassificationPipe directory '{}' missing required 'tokenizer.json'",
                        path.display()
                    ),
                });
            }
            self.tokenizer = SubwordTokenizer::from_disk(&tok_path)?;
        }

        let loaded_enc_cfg = if !excl.contains("encoder_config") {
            let p = path.join("encoder_config.json");
            if !p.is_file() {
                return Err(SpacyError::Serialization {
                    format: "json",
                    message: format!(
                        "HFTokenClassificationPipe directory '{}' missing required 'encoder_config.json'",
                        path.display()
                    ),
                });
            }
            Some(EncoderConfig::from_hf_json(&fs::read_to_string(&p)?)?)
        } else {
            None
        };

        let loaded_label_cfg = if !excl.contains("label_config") {
            let p = path.join("label_config.json");
            if !p.is_file() {
                return Err(SpacyError::Serialization {
                    format: "json",
                    message: format!(
                        "HFTokenClassificationPipe directory '{}' missing required 'label_config.json'",
                        path.display()
                    ),
                });
            }
            Some(LabelConfig::from_hf_json(&fs::read_to_string(&p)?)?)
        } else {
            None
        };

        if !excl.contains("model") {
            let model_path = path.join("model.safetensors");
            if !model_path.is_file() {
                return Err(SpacyError::Serialization {
                    format: "safetensors",
                    message: format!(
                        "HFTokenClassificationPipe directory '{}' missing required 'model.safetensors'",
                        path.display()
                    ),
                });
            }
            let raw = fs::read(&model_path)?;
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            self.model = TokenClassificationModel::from_configs_and_safetensors_bytes(
                enc_cfg,
                lbl_cfg,
                &raw,
                self.model.device(),
            )?;
        } else if loaded_enc_cfg.is_some() || loaded_label_cfg.is_some() {
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            let existing_bytes = self.model.to_safetensors_bytes()?;
            self.model = TokenClassificationModel::from_configs_and_safetensors_bytes(
                enc_cfg,
                lbl_cfg,
                &existing_bytes,
                self.model.device(),
            )?;
        }

        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl ScorablePipe for HFTokenClassificationPipe {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        match &self.annotate {
            TokenCatAnnotate::Ents => score_spans(examples, "ents", None, true, false),
            TokenCatAnnotate::Spans(key) => {
                let attr_name = format!("spans_{key}");
                score_spans(examples, &attr_name, Some(key.as_str()), true, true)
            }
            TokenCatAnnotate::Tag => score_token_attr(examples, AttrId::Tag, "tag"),
            TokenCatAnnotate::Pos => score_token_attr(examples, AttrId::Pos, "pos"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_pipelines::heads::ProblemType;
    use crate::pipeline::transformer::default_offline_wordpiece_tokenizer;

    #[test]
    fn aggregation_strategies_five_variants_and_bio_biluo_merging() {
        let label_cfg = LabelConfig::from_labels(
            &["O", "B-PER", "I-PER", "U-LOC", "B-ORG", "L-ORG"],
            ProblemType::SingleLabel,
        )
        .unwrap();

        // Word 0: "Sarah" split into two subwords "Sar" (0..3) and "##ah" (3..5)
        // Word 1: "Smith" (6..11) single subword
        // Word 2: "London" (12..18) single subword
        let doc_tokens = vec![("Sarah", 0, 5), ("Smith", 6, 11), ("London", 12, 18)];
        let subwords = vec![
            SubwordPrediction {
                token: String::from("Sar"),
                start_char: 0,
                end_char: 3,
                // B-PER = 0.60, B-ORG = 0.35
                probs: vec![0.05, 0.60, 0.0, 0.0, 0.35, 0.0],
            },
            SubwordPrediction {
                token: String::from("##ah"),
                start_char: 3,
                end_char: 5,
                // B-ORG = 0.85, B-PER = 0.10
                probs: vec![0.05, 0.10, 0.0, 0.0, 0.85, 0.0],
            },
            SubwordPrediction {
                token: String::from("Smith"),
                start_char: 6,
                end_char: 11,
                // I-PER = 0.90
                probs: vec![0.10, 0.0, 0.90, 0.0, 0.0, 0.0],
            },
            SubwordPrediction {
                token: String::from("London"),
                start_char: 12,
                end_char: 18,
                // U-LOC = 0.95
                probs: vec![0.05, 0.0, 0.0, 0.95, 0.0, 0.0],
            },
        ];

        let none_out = aggregate_subword_predictions(
            &doc_tokens,
            &subwords,
            &label_cfg,
            AggregationStrategy::None,
        )
        .unwrap();
        assert_eq!(none_out.len(), 4);
        assert_eq!(none_out[0].label, "B-PER");
        assert_eq!(none_out[1].label, "B-ORG");

        let simple_out = aggregate_subword_predictions(
            &doc_tokens,
            &subwords,
            &label_cfg,
            AggregationStrategy::Simple,
        )
        .unwrap();
        assert_eq!(simple_out.len(), 4);
        assert_eq!(simple_out[0].label, "PER");
        assert_eq!(simple_out[1].label, "ORG");

        // First picks subword 0 (B-PER 0.60) -> merges with Smith (I-PER 0.90) => "Sarah Smith" PER
        let first_out = aggregate_subword_predictions(
            &doc_tokens,
            &subwords,
            &label_cfg,
            AggregationStrategy::First,
        )
        .unwrap();
        assert_eq!(first_out.len(), 2);
        assert_eq!(first_out[0].label, "PER");
        assert_eq!((first_out[0].start_char, first_out[0].end_char), (0, 11));
        assert_eq!(first_out[1].label, "LOC");

        // Average on Sarah: B-PER=(0.60+0.10)/2=0.35, B-ORG=(0.35+0.85)/2=0.60 -> ORG
        let avg_out = aggregate_subword_predictions(
            &doc_tokens,
            &subwords,
            &label_cfg,
            AggregationStrategy::Average,
        )
        .unwrap();
        assert_eq!(avg_out.len(), 3);
        assert_eq!(avg_out[0].label, "ORG");
        assert_eq!(avg_out[1].label, "PER");
        assert_eq!(avg_out[2].label, "LOC");

        // Max on Sarah picks subword 1 (B-ORG 0.85) -> ORG
        let max_out = aggregate_subword_predictions(
            &doc_tokens,
            &subwords,
            &label_cfg,
            AggregationStrategy::Max,
        )
        .unwrap();
        assert_eq!(max_out.len(), 3);
        assert_eq!(max_out[0].label, "ORG");
        assert!((max_out[0].score - 0.85).abs() < 1e-5);
    }

    #[test]
    fn hf_token_pipe_four_annotate_targets_alignment_modes_filter_spans_and_serialization() {
        let vocab = Arc::new(Vocab::new());
        let tokenizer = default_offline_wordpiece_tokenizer().unwrap();
        let mut enc_cfg = EncoderConfig::bert(64, 8, 2, 2, 16);
        enc_cfg.max_position_embeddings = 32;
        enc_cfg.model_max_length = 24;

        // Labels without "O" so synthetic model always predicts a valid UPOS/tag/entity label
        let pos_labels =
            LabelConfig::from_labels(&["NOUN", "VERB"], ProblemType::SingleLabel).unwrap();

        // 1. Ents mode + overwrite_ents=false preservation + empty/ws safety
        let ents_pipe = HFTokenClassificationPipe::from_config_random(
            Arc::clone(&vocab),
            tokenizer.clone(),
            enc_cfg.clone(),
            pos_labels.clone(),
            "hf_token_pipe",
            7,
            TrfDevice::Cpu,
        )
        .unwrap()
        .with_alignment_mode(AlignmentMode::Expand);

        let mut doc = Doc::from_words(Arc::clone(&vocab), &["hello", "world"], None).unwrap();
        ents_pipe.call(&mut doc).unwrap();
        assert!(!doc.ents().is_empty());

        let mut empty_doc = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();
        ents_pipe.call(&mut empty_doc).unwrap();
        assert!(empty_doc.ents().is_empty());

        let mut ws_doc = Doc::from_words(Arc::clone(&vocab), &["   "], None).unwrap();
        ents_pipe.call(&mut ws_doc).unwrap();
        assert!(ws_doc.ents().is_empty());

        // 2. Spans mode with attrs["scores"]
        let spans_pipe = ents_pipe
            .clone()
            .with_annotate(TokenCatAnnotate::Spans(String::from("hf_sc")))
            .unwrap();
        let mut doc_s = Doc::from_words(Arc::clone(&vocab), &["hello", "world"], None).unwrap();
        spans_pipe.call(&mut doc_s).unwrap();
        let group = doc_s.span_group("hf_sc").unwrap();
        assert!(!group.is_empty());
        let scores_attr = group.attrs().get("scores").unwrap();
        match scores_attr {
            ExtValue::Array(arr) => assert_eq!(arr.len(), group.len()),
            other => panic!("expected ExtValue::Array for scores, got {other:?}"),
        }

        // 3. Tag mode (1-A)
        let tag_pipe = ents_pipe
            .clone()
            .with_annotate(TokenCatAnnotate::Tag)
            .unwrap();
        let mut doc_t = Doc::from_words(Arc::clone(&vocab), &["hello", "world"], None).unwrap();
        tag_pipe.call(&mut doc_t).unwrap();
        assert!(!doc_t.get(0).unwrap().tag_().unwrap().is_empty());

        // 4. Pos mode (1-A)
        let pos_pipe = ents_pipe
            .clone()
            .with_annotate(TokenCatAnnotate::Pos)
            .unwrap();
        let mut doc_p = Doc::from_words(Arc::clone(&vocab), &["hello", "world"], None).unwrap();
        pos_pipe.call(&mut doc_p).unwrap();
        assert!(!doc_p.get(0).unwrap().pos_().is_empty());

        // 5. Internal filter_spans prioritizes longer span then earlier start
        let raw_cands = vec![
            AlignedCandidate {
                record: SpanRecord::with_label(0, 1, 1),
                label: String::from("A"),
                score: 0.9,
            },
            AlignedCandidate {
                record: SpanRecord::with_label(0, 2, 2),
                label: String::from("B"),
                score: 0.8,
            },
            AlignedCandidate {
                record: SpanRecord::with_label(2, 3, 3),
                label: String::from("C"),
                score: 0.7,
            },
        ];
        let filtered = filter_aligned_candidates(&raw_cands);
        assert_eq!(filtered.len(), 2);
        assert_eq!((filtered[0].record.start, filtered[0].record.end), (0, 2));
        assert_eq!((filtered[1].record.start, filtered[1].record.end), (2, 3));

        // 6. 6-item exclude bytes & disk serialization roundtrip
        let bytes = spans_pipe.to_bytes(&[]).unwrap();
        let mut restored = HFTokenClassificationPipe::from_config_random(
            Arc::clone(&vocab),
            tokenizer,
            enc_cfg,
            pos_labels,
            "hf_token_pipe",
            99,
            TrfDevice::Cpu,
        )
        .unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.annotate(), spans_pipe.annotate());
        assert_eq!(
            spans_pipe.predict_doc(&doc_s).unwrap(),
            restored.predict_doc(&doc_s).unwrap()
        );

        let partial = spans_pipe.to_bytes(&["label_config"]).unwrap();
        assert!(matches!(
            restored.from_bytes(&partial, &[]),
            Err(SpacyError::Serialization { .. })
        ));
    }
}
