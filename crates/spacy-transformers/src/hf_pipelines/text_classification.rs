//! Pretrained Hugging Face text classification pipeline component
//! ([`HFTextClassificationPipe`], factory `"hf_text_pipe"`) (`DQ-309`, `DQ-311`).
//!
//! Runs lock-free `&self` `Send + Sync` inference over [`SequenceClassificationModel`] and
//! writes predicted `(label, f64)` scores into `Doc::cats` or a named `Doc` extension attribute.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads, msgpack_dumps, msgpack_loads};
use spacy_language::pipeline::{FactoryMeta, Pipe};
use spacy_tensor::Ints2d;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, score_cats};
use spacy_training::traits::ScorablePipe;

use crate::backend::TrfDevice;
use crate::diag;
use crate::encoders::EncoderConfig;
use crate::hf_pipelines::heads::{LabelConfig, ProblemType, SequenceClassificationModel};
use crate::tokenization::{SubwordEncoding, SubwordTokenizer, TruncationPolicy};

// DD:DQ-309 — Implement HFTextClassificationPipe ("hf_text_pipe") with lock-free Send+Sync inference, TextCatAnnotate, ScoreMode, deterministic labels(), and finite logit checks.
// DD:DQ-311 — Implement 6-item exclude serialization ("cfg", "vocab", "tokenizer", "encoder_config", "label_config", "model") and ScorablePipe (Scorer::score_cats) on HFTextClassificationPipe.

/// Default Hugging Face Hub revision matching upstream `spacy-huggingface-pipelines`.
pub const DEFAULT_HF_REVISION: &str = "main";

/// Target location where [`HFTextClassificationPipe`] writes predicted document scores (`DQ-309`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TextCatAnnotate {
    /// Write `(label, score)` pairs into `Doc::cats_mut()` (upstream default).
    #[default]
    Cats,
    /// Write `(label, score)` pairs as `ExtValue::Map` into `Doc._.<attr_name>`.
    Extension(String),
}

impl TextCatAnnotate {
    /// Parse a config string into [`TextCatAnnotate`]: `"cats"` maps to [`Self::Cats`];
    /// any other non-empty string maps to [`Self::Extension`].
    pub fn from_config_str(value: &str) -> Result<Self> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return Err(SpacyError::Config(String::from(
                "hf_text_pipe 'annotate' setting must not be empty or whitespace-only",
            )));
        }
        if trimmed.eq_ignore_ascii_case("cats") {
            Ok(Self::Cats)
        } else {
            Ok(Self::Extension(trimmed.to_string()))
        }
    }

    /// Return the string representation stored in configuration.
    #[must_use]
    pub fn as_config_str(&self) -> &str {
        match self {
            Self::Cats => "cats",
            Self::Extension(name) => name.as_str(),
        }
    }
}

/// Score activation mode for [`HFTextClassificationPipe`] (`DQ-309`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreMode {
    /// Follow the model's `LabelConfig::problem_type`.
    #[default]
    Auto,
    /// Row-wise softmax (mutually exclusive classes).
    SingleLabel,
    /// Element-wise sigmoid (independent binary classes).
    MultiLabel,
    /// Raw regression logits.
    Regression,
}

impl ScoreMode {
    /// Parse a config string into [`ScoreMode`].
    pub fn from_config_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "single_label" | "single_label_classification" => Ok(Self::SingleLabel),
            "multi_label" | "multi_label_classification" => Ok(Self::MultiLabel),
            "regression" => Ok(Self::Regression),
            other => Err(SpacyError::Config(format!(
                "unsupported hf_text_pipe score_mode '{other}' (expected auto, single_label, multi_label, or regression)"
            ))),
        }
    }

    /// Resolve the effective [`ProblemType`] given the model's declared `default_problem`.
    #[must_use]
    pub const fn resolve_problem_type(self, default_problem: ProblemType) -> ProblemType {
        match self {
            Self::Auto => default_problem,
            Self::SingleLabel => ProblemType::SingleLabel,
            Self::MultiLabel => ProblemType::MultiLabel,
            Self::Regression => ProblemType::Regression,
        }
    }

    /// Return the canonical config string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::SingleLabel => "single_label",
            Self::MultiLabel => "multi_label",
            Self::Regression => "regression",
        }
    }
}

/// Return the [`FactoryMeta`] for `"hf_text_pipe"` matching upstream `spacy-huggingface-pipelines`.
#[must_use]
pub fn hf_text_pipe_factory_meta() -> FactoryMeta {
    let mut default_config = ConfigSection::new();
    default_config.insert("model", ConfigValue::String(String::new()));
    default_config.insert(
        "revision",
        ConfigValue::String(String::from(DEFAULT_HF_REVISION)),
    );
    default_config.insert("scorer", ConfigValue::Null);
    default_config.insert("kwargs", ConfigValue::Section(ConfigSection::new()));
    default_config.insert("stride", ConfigValue::Null);
    default_config.insert("max_length", ConfigValue::Null);
    default_config.insert(
        "truncation",
        ConfigValue::String(String::from("truncate_right")),
    );
    default_config.insert("annotate", ConfigValue::String(String::from("cats")));
    default_config.insert("score_mode", ConfigValue::String(String::from("auto")));

    FactoryMeta::new("hf_text_pipe").with_default_config(default_config)
}

#[derive(Debug, Serialize, Deserialize)]
struct HfTextPipeCfgWire {
    model_name: String,
    revision: String,
    stride: Option<usize>,
    max_length: Option<usize>,
    truncation: TruncationPolicy,
    annotate: TextCatAnnotate,
    score_mode: ScoreMode,
}

#[derive(Debug, Serialize, Deserialize)]
struct HfTextPipeBytesWire {
    cfg: Option<Vec<u8>>,
    vocab: Option<Vec<u8>>,
    tokenizer: Option<Vec<u8>>,
    encoder_config: Option<Vec<u8>>,
    label_config: Option<Vec<u8>>,
    model: Option<Vec<u8>>,
}

/// Inference-only Hugging Face text classification pipe (`"hf_text_pipe"`) (`DQ-309`, `DQ-311`).
///
/// Executes lock-free `&self` `Send + Sync` inference without mutating weights.
#[derive(Debug, Clone)]
pub struct HFTextClassificationPipe {
    name: String,
    vocab: Arc<Vocab>,
    tokenizer: SubwordTokenizer,
    model: SequenceClassificationModel,
    model_name: String,
    revision: String,
    stride: Option<usize>,
    max_length: Option<usize>,
    truncation: TruncationPolicy,
    annotate: TextCatAnnotate,
    score_mode: ScoreMode,
    cfg: ConfigSection,
}

impl HFTextClassificationPipe {
    /// Construct a new [`HFTextClassificationPipe`] from a loaded tokenizer and sequence
    /// classification model.
    pub fn new(
        vocab: Arc<Vocab>,
        tokenizer: SubwordTokenizer,
        model: SequenceClassificationModel,
        name: impl Into<String>,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "HFTextClassificationPipe name must not be empty",
            )));
        }
        Ok(Self {
            name,
            vocab,
            tokenizer,
            model,
            model_name: String::new(),
            revision: String::from(DEFAULT_HF_REVISION),
            stride: None,
            max_length: None,
            truncation: TruncationPolicy::TruncateRight,
            annotate: TextCatAnnotate::Cats,
            score_mode: ScoreMode::Auto,
            cfg: hf_text_pipe_factory_meta().default_config,
        })
    }

    /// Load an [`HFTextClassificationPipe`] from a local Hugging Face model directory containing
    /// `config.json`, `tokenizer.json`, and `model.safetensors` (or sharded index).
    pub fn from_local_dir(
        vocab: Arc<Vocab>,
        dir: impl AsRef<Path>,
        name: impl Into<String>,
        device: TrfDevice,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let model = SequenceClassificationModel::from_local_dir(dir, device)?;
        let tok_path = dir.join("tokenizer.json");
        if !tok_path.is_file() {
            return Err(SpacyError::Serialization {
                format: "json",
                message: format!(
                    "local Hugging Face text classification directory '{}' is missing 'tokenizer.json'",
                    dir.display()
                ),
            });
        }
        let tokenizer = SubwordTokenizer::from_file(&tok_path)?;
        let pipe = Self::new(vocab, tokenizer, model, name)?;
        Ok(pipe.with_model_name(dir.display().to_string()))
    }

    /// Download and construct an [`HFTextClassificationPipe`] from Hugging Face Hub (`hub` feature only).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub(
        vocab: Arc<Vocab>,
        repo_id: &str,
        revision: Option<&str>,
        name: impl Into<String>,
        device: TrfDevice,
    ) -> Result<Self> {
        let client = crate::backend::HfHubClient::new();
        let model = SequenceClassificationModel::from_hf_hub_with_client(
            &client, repo_id, revision, device,
        )?;
        let tok_path = client.get_model_file_with_revision(repo_id, "tokenizer.json", revision)?;
        let tokenizer = SubwordTokenizer::from_file(&tok_path)?;
        let mut pipe = Self::new(vocab, tokenizer, model, name)?;
        pipe.model_name = repo_id.to_string();
        if let Some(rev) = revision {
            pipe.revision = rev.to_string();
        }
        Ok(pipe)
    }

    /// Construct a deterministic synthetic [`HFTextClassificationPipe`] for offline CI testing.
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
            SequenceClassificationModel::from_config_random(encoder_cfg, label_cfg, seed, device)?;
        Self::new(vocab, tokenizer, model, name)
    }

    /// Set the recorded model identifier or directory path.
    #[must_use]
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = model_name.into();
        self
    }

    /// Set the recorded model revision string.
    #[must_use]
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    /// Configure optional overlapping window stride (overlap token count) for long documents.
    pub fn with_stride(mut self, stride: Option<usize>) -> Result<Self> {
        if let Some(s) = stride {
            let eff_max = self.effective_max_length();
            if s >= eff_max {
                return Err(SpacyError::Config(format!(
                    "hf_text_pipe stride ({s}) must be strictly smaller than max_length ({eff_max})"
                )));
            }
        }
        self.stride = stride;
        Ok(self)
    }

    /// Override the maximum sequence length (must be `> 0` and `<= model_max_length`).
    pub fn with_max_length(mut self, max_length: Option<usize>) -> Result<Self> {
        if let Some(ml) = max_length {
            if ml == 0 {
                return Err(SpacyError::Config(String::from(
                    "hf_text_pipe max_length must be > 0",
                )));
            }
            let model_max = self.model.encoder_config().model_max_length;
            if ml > model_max {
                return Err(SpacyError::Config(format!(
                    "hf_text_pipe max_length ({ml}) exceeds encoder model_max_length ({model_max})"
                )));
            }
            if let Some(s) = self.stride
                && s >= ml
            {
                return Err(SpacyError::Config(format!(
                    "hf_text_pipe stride ({s}) must be strictly smaller than max_length ({ml})"
                )));
            }
        }
        self.max_length = max_length;
        Ok(self)
    }

    /// Set the oversize-sequence [`TruncationPolicy`].
    #[must_use]
    pub fn with_truncation(mut self, truncation: TruncationPolicy) -> Self {
        self.truncation = truncation;
        self
    }

    /// Set the output annotation target (`Cats` or `Extension(name)`).
    pub fn with_annotate(mut self, annotate: TextCatAnnotate) -> Result<Self> {
        if let TextCatAnnotate::Extension(ref attr) = annotate
            && attr.trim().is_empty()
        {
            return Err(SpacyError::Config(String::from(
                "hf_text_pipe extension attribute name must not be empty",
            )));
        }
        self.annotate = annotate;
        Ok(self)
    }

    /// Set the output [`ScoreMode`].
    #[must_use]
    pub fn with_score_mode(mut self, score_mode: ScoreMode) -> Self {
        self.score_mode = score_mode;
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

    /// Return the configured model revision.
    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Return the optional overlap stride.
    #[must_use]
    pub const fn stride(&self) -> Option<usize> {
        self.stride
    }

    /// Return the explicit maximum sequence length override, if any.
    #[must_use]
    pub const fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// Return the active maximum sequence length.
    #[must_use]
    pub const fn effective_max_length(&self) -> usize {
        match self.max_length {
            Some(ml) => ml,
            None => self.model.encoder_config().model_max_length,
        }
    }

    /// Return the active [`TruncationPolicy`].
    #[must_use]
    pub const fn truncation(&self) -> TruncationPolicy {
        self.truncation
    }

    /// Return the configured [`TextCatAnnotate`] target.
    #[must_use]
    pub const fn annotate(&self) -> &TextCatAnnotate {
        &self.annotate
    }

    /// Return the configured [`ScoreMode`].
    #[must_use]
    pub const fn score_mode(&self) -> ScoreMode {
        self.score_mode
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

    /// Borrow the underlying [`SequenceClassificationModel`].
    #[must_use]
    pub const fn model(&self) -> &SequenceClassificationModel {
        &self.model
    }

    /// Borrow the shared [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Predict `(label, f64 score)` mappings for a single text lock-free (`&self`).
    pub fn predict_text(&self, text: &str) -> Result<BTreeMap<String, f64>> {
        let mut results = self.predict_texts(&[text])?;
        // DD:DQ-347 — Return an explicit internal error instead of unwrap_or_default when batch output is missing.
        results.pop().ok_or_else(|| {
            SpacyError::Internal(String::from(
                "HFTextClassificationPipe::predict_texts returned empty batch for single input",
            ))
        })
    }

    /// Predict `(label, f64 score)` mappings for a batch of texts lock-free (`&self`).
    pub fn predict_texts(&self, texts: &[&str]) -> Result<Vec<BTreeMap<String, f64>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let eff_max = self.effective_max_length();
        let pad_id = self.model.encoder_config().pad_token_id as i32;
        let problem = self
            .score_mode
            .resolve_problem_type(self.model.label_config().problem_type);
        let num_labels = self.model.num_labels();

        // Build per-document windows. Standard tokenizers emit [CLS]/[SEP] even for "" or " ",
        // so empty/whitespace texts produce valid scores matching upstream test_hf_text_pipe.
        // Only a custom tokenizer that emits zero tokens safely yields an empty score map.
        let mut doc_window_ranges: Vec<(usize, usize)> = Vec::with_capacity(texts.len());
        let mut windows: Vec<Vec<u32>> = Vec::new();
        let mut window_types: Vec<Vec<u32>> = Vec::new();

        for (doc_idx, &text) in texts.iter().enumerate() {
            let mut enc = self.tokenizer.encode(text, true)?;
            if enc.ids.is_empty() {
                // If the tokenizer omits a post-processor on empty/whitespace text, synthesize
                // `[CLS] [SEP]` (or `<s> </s>`) when special tokens exist so `hf_text_pipe`
                // matches upstream `test_hf_text_pipe` (STOP-0 4-A).
                let sp = self.tokenizer.special_tokens();
                let mut synthesized = Vec::with_capacity(2);
                if let Some(cls) = sp.cls.or(sp.bos) {
                    synthesized.push(cls);
                }
                if let Some(sep) = sp.sep.or(sp.eos) {
                    synthesized.push(sep);
                }
                if synthesized.is_empty() {
                    doc_window_ranges.push((windows.len(), windows.len()));
                    continue;
                }
                let n = synthesized.len();
                enc.ids = synthesized;
                enc.type_ids = vec![0; n];
            }
            let start_win = windows.len();
            if enc.ids.len() <= eff_max {
                windows.push(enc.ids);
                window_types.push(enc.type_ids);
            } else if let Some(overlap) = self.stride {
                let slices = build_strided_windows(&enc, eff_max, overlap)?;
                for (w_ids, w_types) in slices {
                    windows.push(w_ids);
                    window_types.push(w_types);
                }
            } else {
                match self.truncation {
                    TruncationPolicy::Error => {
                        return Err(SpacyError::InvalidInput(format!(
                            "hf_text_pipe document {doc_idx} produced {} subwords, exceeding max_length {eff_max}",
                            enc.ids.len()
                        )));
                    }
                    TruncationPolicy::TruncateRight => {
                        diag::warn_truncation(enc.ids.len(), eff_max, doc_idx);
                        windows.push(enc.ids[..eff_max].to_vec());
                        window_types.push(enc.type_ids[..eff_max].to_vec());
                    }
                }
            }
            doc_window_ranges.push((start_win, windows.len()));
        }

        if windows.is_empty() {
            return Ok(vec![BTreeMap::new(); texts.len()]);
        }

        let total_win = windows.len();
        let max_wlen = windows.iter().map(Vec::len).max().unwrap_or(0);
        let mut input_ids = Vec::with_capacity(total_win * max_wlen);
        let mut attention_mask = Vec::with_capacity(total_win * max_wlen);
        let mut token_type_ids = Vec::with_capacity(total_win * max_wlen);
        let mut has_nonzero_type = false;

        for (w_ids, w_types) in windows.iter().zip(window_types.iter()) {
            for col in 0..max_wlen {
                if col < w_ids.len() {
                    let tid = i32::try_from(w_ids[col]).map_err(|_| {
                        SpacyError::InvalidInput(format!(
                            "subword token id {} exceeds i32::MAX",
                            w_ids[col]
                        ))
                    })?;
                    let tty =
                        i32::try_from(w_types.get(col).copied().unwrap_or(0)).map_err(|_| {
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

        let ids_mat = Ints2d::from_vec(total_win, max_wlen, input_ids)?;
        let mask_mat = Ints2d::from_vec(total_win, max_wlen, attention_mask)?;
        let tt_opt = if has_nonzero_type {
            Some(Ints2d::from_vec(total_win, max_wlen, token_type_ids)?)
        } else {
            None
        };

        let scores_mat =
            self.model
                .predict_scores(&ids_mat, &mask_mat, tt_opt.as_ref(), Some(problem))?;
        let raw_scores = scores_mat.as_slice()?;

        let mut outputs = Vec::with_capacity(texts.len());
        for (start_w, end_w) in doc_window_ranges {
            if start_w == end_w {
                outputs.push(BTreeMap::new());
                continue;
            }
            let win_count = (end_w - start_w) as f64;
            let mut accum = vec![0.0_f64; num_labels];
            for w in start_w..end_w {
                let row = &raw_scores[w * num_labels..(w + 1) * num_labels];
                for (c, &v) in row.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(SpacyError::Tensor(format!(
                            "hf_text_pipe score for class {c} is non-finite ({v})"
                        )));
                    }
                    accum[c] += f64::from(v);
                }
            }
            let mut map = BTreeMap::new();
            for (c, sum) in accum.into_iter().enumerate() {
                let label = self
                    .model
                    .label_config()
                    .label_for(c)
                    .ok_or_else(|| {
                        SpacyError::Internal(format!("missing label for class index {c}"))
                    })?
                    .to_string();
                let mean = sum / win_count;
                if !mean.is_finite() {
                    return Err(SpacyError::Tensor(format!(
                        "hf_text_pipe aggregated score for '{label}' is non-finite ({mean})"
                    )));
                }
                map.insert(label, mean);
            }
            outputs.push(map);
        }

        Ok(outputs)
    }

    fn apply_scores(&self, doc: &mut Doc, scores: BTreeMap<String, f64>) -> Result<()> {
        match &self.annotate {
            TextCatAnnotate::Cats => {
                for (label, score) in scores {
                    doc.cats_mut().insert(label, score);
                }
                Ok(())
            }
            TextCatAnnotate::Extension(attr_name) => {
                if !doc.vocab().has_doc_extension(attr_name)? {
                    doc.vocab().set_doc_extension(
                        attr_name,
                        ExtensionSpec::default_value(ExtValue::Null),
                        false,
                    )?;
                }
                let ext_map: BTreeMap<String, ExtValue> = scores
                    .into_iter()
                    .map(|(k, v)| (k, ExtValue::Float(v)))
                    .collect();
                doc.user_data_mut()
                    .insert(UserDataKey::doc_ext(attr_name), ExtValue::Map(ext_map));
                Ok(())
            }
        }
    }
}

pub(crate) fn build_strided_windows(
    enc: &SubwordEncoding,
    max_len: usize,
    overlap: usize,
) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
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
    let special_budget = prefix_len + (total - content_end);

    if max_len <= special_budget {
        return Err(SpacyError::Config(format!(
            "max_length ({max_len}) must exceed special token count ({special_budget})"
        )));
    }
    let content_max = max_len - special_budget;
    if overlap >= content_max {
        return Err(SpacyError::Config(format!(
            "stride overlap ({overlap}) must be < content window width ({content_max})"
        )));
    }
    let step = content_max - overlap;
    let content_ids = &enc.ids[content_start..content_end];
    let content_types = &enc.type_ids[content_start..content_end];

    let mut windows = Vec::new();
    let mut pos = 0usize;
    while pos < content_ids.len() {
        let end = (pos + content_max).min(content_ids.len());
        let mut w_ids = Vec::with_capacity(special_budget + (end - pos));
        let mut w_types = Vec::with_capacity(special_budget + (end - pos));
        w_ids.extend_from_slice(&enc.ids[..content_start]);
        w_types.extend_from_slice(&enc.type_ids[..content_start]);
        w_ids.extend_from_slice(&content_ids[pos..end]);
        w_types.extend_from_slice(&content_types[pos..end]);
        w_ids.extend_from_slice(&enc.ids[content_end..]);
        w_types.extend_from_slice(&enc.type_ids[content_end..]);
        windows.push((w_ids, w_types));
        if end == content_ids.len() {
            break;
        }
        pos += step;
    }
    Ok(windows)
}

impl Pipe for HFTextClassificationPipe {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let texts: Vec<&str> = docs.iter().map(Doc::text).collect();
        let predictions = self.predict_texts(&texts)?;
        for (doc, scores) in docs.iter_mut().zip(predictions) {
            self.apply_scores(doc, scores)?;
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
            let wire = HfTextPipeCfgWire {
                model_name: self.model_name.clone(),
                revision: self.revision.clone(),
                stride: self.stride,
                max_length: self.max_length,
                truncation: self.truncation,
                annotate: self.annotate.clone(),
                score_mode: self.score_mode,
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

        msgpack_dumps(&HfTextPipeBytesWire {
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
        let wire: HfTextPipeBytesWire = msgpack_loads(bytes)?;

        if !excl.contains("cfg") {
            let raw = wire.cfg.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTextClassificationPipe payload missing required 'cfg' entry",
                ),
            })?;
            let json_str = std::str::from_utf8(&raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in HFTextClassificationPipe cfg: {err}"),
            })?;
            let cfg_wire: HfTextPipeCfgWire = json_loads(json_str)?;
            self.model_name = cfg_wire.model_name;
            self.revision = cfg_wire.revision;
            self.stride = cfg_wire.stride;
            self.max_length = cfg_wire.max_length;
            self.truncation = cfg_wire.truncation;
            self.annotate = cfg_wire.annotate;
            self.score_mode = cfg_wire.score_mode;
        }

        if !excl.contains("vocab") {
            let raw = wire.vocab.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTextClassificationPipe payload missing required 'vocab' entry",
                ),
            })?;
            self.vocab.from_bytes(&raw, &[])?;
        }

        if !excl.contains("tokenizer") {
            let raw = wire.tokenizer.ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "HFTextClassificationPipe payload missing required 'tokenizer' entry",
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
                        "HFTextClassificationPipe payload missing required 'encoder_config' entry",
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
                    "HFTextClassificationPipe payload missing required 'label_config' entry",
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
                    "HFTextClassificationPipe payload missing required 'model' entry",
                ),
            })?;
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            self.model = SequenceClassificationModel::from_configs_and_safetensors_bytes(
                enc_cfg,
                lbl_cfg,
                &raw,
                self.model.device(),
            )?;
        } else if loaded_enc_cfg.is_some() || loaded_label_cfg.is_some() {
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            let existing_bytes = self.model.to_safetensors_bytes()?;
            self.model = SequenceClassificationModel::from_configs_and_safetensors_bytes(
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
            let wire = HfTextPipeCfgWire {
                model_name: self.model_name.clone(),
                revision: self.revision.clone(),
                stride: self.stride,
                max_length: self.max_length,
                truncation: self.truncation,
                annotate: self.annotate.clone(),
                score_mode: self.score_mode,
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
                        "HFTextClassificationPipe directory '{}' missing required 'cfg' file",
                        path.display()
                    ),
                });
            }
            let raw = fs::read_to_string(&cfg_path)?;
            let cfg_wire: HfTextPipeCfgWire = json_loads(&raw)?;
            self.model_name = cfg_wire.model_name;
            self.revision = cfg_wire.revision;
            self.stride = cfg_wire.stride;
            self.max_length = cfg_wire.max_length;
            self.truncation = cfg_wire.truncation;
            self.annotate = cfg_wire.annotate;
            self.score_mode = cfg_wire.score_mode;
        }
        if !excl.contains("vocab") {
            let vocab_dir = path.join("vocab");
            if !vocab_dir.is_dir() {
                return Err(SpacyError::Serialization {
                    format: "msgpack",
                    message: format!(
                        "HFTextClassificationPipe directory '{}' missing required 'vocab' directory",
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
                        "HFTextClassificationPipe directory '{}' missing required 'tokenizer.json'",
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
                        "HFTextClassificationPipe directory '{}' missing required 'encoder_config.json'",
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
                        "HFTextClassificationPipe directory '{}' missing required 'label_config.json'",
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
                        "HFTextClassificationPipe directory '{}' missing required 'model.safetensors'",
                        path.display()
                    ),
                });
            }
            let raw = fs::read(&model_path)?;
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            self.model = SequenceClassificationModel::from_configs_and_safetensors_bytes(
                enc_cfg,
                lbl_cfg,
                &raw,
                self.model.device(),
            )?;
        } else if loaded_enc_cfg.is_some() || loaded_label_cfg.is_some() {
            let enc_cfg = loaded_enc_cfg.unwrap_or_else(|| self.model.encoder_config().clone());
            let lbl_cfg = loaded_label_cfg.unwrap_or_else(|| self.model.label_config().clone());
            let existing_bytes = self.model.to_safetensors_bytes()?;
            self.model = SequenceClassificationModel::from_configs_and_safetensors_bytes(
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

impl ScorablePipe for HFTextClassificationPipe {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let problem = self
            .score_mode
            .resolve_problem_type(self.model.label_config().problem_type);
        let multi_label = matches!(problem, ProblemType::MultiLabel);
        score_cats(examples, "cats", &self.labels(), multi_label, None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::transformer::default_offline_wordpiece_tokenizer;

    fn make_pipe(
        problem_type: ProblemType,
        score_mode: ScoreMode,
        annotate: TextCatAnnotate,
    ) -> HFTextClassificationPipe {
        let vocab = Arc::new(Vocab::new());
        let tokenizer = default_offline_wordpiece_tokenizer().unwrap();
        let mut enc_cfg = EncoderConfig::bert(64, 8, 2, 2, 16);
        enc_cfg.max_position_embeddings = 32;
        enc_cfg.model_max_length = 16;
        enc_cfg.has_pooler = true;
        let label_cfg = LabelConfig::from_labels(&["NEGATIVE", "POSITIVE"], problem_type).unwrap();
        HFTextClassificationPipe::from_config_random(
            vocab,
            tokenizer,
            enc_cfg,
            label_cfg,
            "hf_text_pipe",
            42,
            TrfDevice::Cpu,
        )
        .unwrap()
        .with_score_mode(score_mode)
        .with_annotate(annotate)
        .unwrap()
    }

    #[test]
    fn hf_text_pipe_score_modes_empty_docs_extension_and_serialization() {
        let single = make_pipe(
            ProblemType::SingleLabel,
            ScoreMode::Auto,
            TextCatAnnotate::Cats,
        );
        assert!(!single.is_trainable());
        assert!(single.is_serializable());
        assert_eq!(single.labels(), vec!["NEGATIVE", "POSITIVE"]);

        let mut doc =
            Doc::from_words(Arc::clone(single.vocab()), &["hello", "world"], None).unwrap();
        single.call(&mut doc).unwrap();
        assert_eq!(doc.cats().len(), 2);
        let sum: f64 = doc.cats().values().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // Upstream parity (4-A): empty and whitespace-only documents still produce finite cats
        let mut empty_doc = Doc::from_words::<&str>(Arc::clone(single.vocab()), &[], None).unwrap();
        single.call(&mut empty_doc).unwrap();
        assert_eq!(empty_doc.cats().len(), 2);

        let mut ws_doc = Doc::from_words(Arc::clone(single.vocab()), &[" "], None).unwrap();
        single.call(&mut ws_doc).unwrap();
        assert_eq!(ws_doc.cats().len(), 2);

        // MultiLabel sigmoid & Regression raw modes
        let multi = make_pipe(
            ProblemType::MultiLabel,
            ScoreMode::Auto,
            TextCatAnnotate::Cats,
        );
        let mut doc_m = Doc::from_words(Arc::clone(multi.vocab()), &["hello"], None).unwrap();
        multi.call(&mut doc_m).unwrap();
        assert!(doc_m.cats().values().all(|&v| (0.0..=1.0).contains(&v)));

        let reg = make_pipe(
            ProblemType::SingleLabel,
            ScoreMode::Regression,
            TextCatAnnotate::Extension(String::from("hf_scores")),
        );
        let mut doc_ext = Doc::from_words(Arc::clone(reg.vocab()), &["hello"], None).unwrap();
        reg.call(&mut doc_ext).unwrap();
        assert!(doc_ext.cats().is_empty());
        let ext_val = doc_ext
            .user_data()
            .get(&UserDataKey::doc_ext("hf_scores"))
            .unwrap();
        assert!(matches!(ext_val, ExtValue::Map(m) if m.len() == 2));

        // 6-item exclude bytes & disk serialization roundtrip
        let bytes = single.to_bytes(&[]).unwrap();
        let mut restored = make_pipe(
            ProblemType::SingleLabel,
            ScoreMode::Auto,
            TextCatAnnotate::Cats,
        );
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(
            single.predict_text("hello world").unwrap(),
            restored.predict_text("hello world").unwrap()
        );

        // Missing non-excluded item rejected
        let partial_bytes = single.to_bytes(&["model"]).unwrap();
        assert!(matches!(
            restored.from_bytes(&partial_bytes, &[]),
            Err(SpacyError::Serialization { .. })
        ));

        let tmp_dir =
            std::env::temp_dir().join(format!("spacy_trf_hf_text_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        single.to_disk(&tmp_dir, &[]).unwrap();
        let mut disk_restored = make_pipe(
            ProblemType::SingleLabel,
            ScoreMode::Auto,
            TextCatAnnotate::Cats,
        );
        disk_restored.from_disk(&tmp_dir, &[]).unwrap();
        assert_eq!(
            single.predict_text("hello world").unwrap(),
            disk_restored.predict_text("hello world").unwrap()
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
