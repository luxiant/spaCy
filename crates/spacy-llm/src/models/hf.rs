//! Local Hugging Face LLM abstraction, 6 upstream causal LM family specifications, and
//! optional `#[cfg(feature = "hf")]` `tokenizers`/`safetensors` directory validation.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::Result;

#[cfg(feature = "hf")]
use crate::error::invalid_input_err;
use crate::error::{config_err, ser_err};
use crate::ty::{LlmBackend, PromptInput};

// DD:DQ-325 — Provide HfModelConfig, 6 upstream HF family specs, LocalTextGenerator, HfBackend, and optional hf feature infrastructure.
// DD:DQ-350 — Enforce 100 MiB safetensors header cap, pickle magic/extension rejection, checked_mul shape validation, and NaN/Inf rejection.
// DD:rej:pickle-serialization — Strictly reject .bin/.pt/.pth pickle weight files in local HF model directories.
// DD:DQ-3 — Hide tokenizers and safetensors types completely behind crate-owned structs.

/// Maximum `safetensors` JSON metadata header size accepted during local HF bundle validation
/// (100 MiB).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;

const PICKLE_EXTENSIONS: &[&str] = &["bin", "pt", "pth", "pkl", "pickle"];

/// Upstream `spacy_llm/models/hf/` causal language model families (6 total).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HfModelFamily {
    /// `spacy.Dolly.v1` (`databricks/dolly-v2-*`, context length `2048`).
    Dolly,
    /// `spacy.Falcon.v1` (`tiiuae/falcon-*`, context length `2048`).
    Falcon,
    /// `spacy.Llama2.v1` (`meta-llama/Llama-2-*`, context length `4096`).
    Llama2,
    /// `spacy.Mistral.v1` (`mistralai/Mistral-7B-*`, context length `8000`).
    Mistral,
    /// `spacy.OpenLLaMA.v1` (`openlm-research/open_llama_*`, context length `2048`).
    OpenLlama,
    /// `spacy.StableLM.v1` (`stabilityai/stablelm-*`, context length `4096`).
    StableLm,
}

/// Complete list of all 6 upstream `models/hf/` families.
pub const ALL_HF_MODEL_FAMILIES: &[HfModelFamily] = &[
    HfModelFamily::Dolly,
    HfModelFamily::Falcon,
    HfModelFamily::Llama2,
    HfModelFamily::Mistral,
    HfModelFamily::OpenLlama,
    HfModelFamily::StableLm,
];

impl HfModelFamily {
    /// Return the upstream `@llm_models` registry identifier.
    #[must_use]
    pub const fn registry_id(self) -> &'static str {
        match self {
            Self::Dolly => "spacy.Dolly.v1",
            Self::Falcon => "spacy.Falcon.v1",
            Self::Llama2 => "spacy.Llama2.v1",
            Self::Mistral => "spacy.Mistral.v1",
            Self::OpenLlama => "spacy.OpenLLaMA.v1",
            Self::StableLm => "spacy.StableLM.v1",
        }
    }

    /// Return the upstream Hugging Face organization/account name.
    #[must_use]
    pub const fn hf_account(self) -> &'static str {
        match self {
            Self::Dolly => "databricks",
            Self::Falcon => "tiiuae",
            Self::Llama2 => "meta-llama",
            Self::Mistral => "mistralai",
            Self::OpenLlama => "openlm-research",
            Self::StableLm => "stabilityai",
        }
    }

    /// Return the upstream-supported model names (without account prefix).
    #[must_use]
    pub const fn supported_models(self) -> &'static [&'static str] {
        match self {
            Self::Dolly => &["dolly-v2-3b", "dolly-v2-7b", "dolly-v2-12b"],
            Self::Falcon => &[
                "falcon-rw-1b",
                "falcon-7b",
                "falcon-7b-instruct",
                "falcon-40b-instruct",
            ],
            Self::Llama2 => &["Llama-2-7b-hf", "Llama-2-13b-hf", "Llama-2-70b-hf"],
            Self::Mistral => &["Mistral-7B-v0.1", "Mistral-7B-Instruct-v0.1"],
            Self::OpenLlama => &[
                "open_llama_3b",
                "open_llama_7b",
                "open_llama_7b_v2",
                "open_llama_13b",
            ],
            Self::StableLm => &[
                "stablelm-base-alpha-3b",
                "stablelm-base-alpha-7b",
                "stablelm-tuned-alpha-3b",
                "stablelm-tuned-alpha-7b",
            ],
        }
    }

    /// Return the upstream default context length in tokens.
    #[must_use]
    pub const fn default_context_length(self) -> usize {
        match self {
            Self::Dolly | Self::Falcon | Self::OpenLlama => 2048,
            Self::Llama2 | Self::StableLm => 4096,
            Self::Mistral => 8000,
        }
    }

    /// Validate that `model_name` (with or without `<account>/` prefix) belongs to this family.
    pub fn validate_model_name(self, model_name: &str) -> Result<String> {
        let prefix = format!("{}/", self.hf_account());
        let short_name = model_name.strip_prefix(&prefix).unwrap_or(model_name);
        if self.supported_models().contains(&short_name) {
            Ok(format!("{prefix}{short_name}"))
        } else {
            Err(config_err(format!(
                "model '{model_name}' is not supported by {}; expected one of {:?}",
                self.registry_id(),
                self.supported_models()
            )))
        }
    }
}

/// Neutral configuration for local Hugging Face text generation backends.
#[derive(Debug, Clone, PartialEq)]
pub struct HfModelConfig {
    /// Optional upstream model family specification for name and context-length validation.
    pub family: Option<HfModelFamily>,
    /// Model repository identifier or short model name.
    pub model_name: String,
    /// Optional local Hugging Face checkpoint directory containing `config.json`, `tokenizer.json`,
    /// and `*.safetensors`.
    pub model_dir: Option<PathBuf>,
    /// Initialization parameters (for example `device`, `dtype`).
    pub config_init: BTreeMap<String, ExtValue>,
    /// Generation parameters (for example `max_new_tokens`, `temperature`).
    pub config_run: BTreeMap<String, ExtValue>,
    /// Optional explicit context length overriding family defaults.
    pub context_length: Option<usize>,
}

impl HfModelConfig {
    /// Construct an [`HfModelConfig`] for a specific [`HfModelFamily`] and `model_name`, validating
    /// `model_name` against the upstream family allowlist.
    pub fn for_family(family: HfModelFamily, model_name: impl Into<String>) -> Result<Self> {
        let raw_name = model_name.into();
        let canonical = family.validate_model_name(&raw_name)?;
        Ok(Self {
            family: Some(family),
            model_name: canonical,
            model_dir: None,
            config_init: BTreeMap::new(),
            config_run: BTreeMap::new(),
            context_length: Some(family.default_context_length()),
        })
    }

    /// Construct a custom [`HfModelConfig`] without restricting to one of the 6 upstream families.
    pub fn custom(model_name: impl Into<String>) -> Result<Self> {
        let name = model_name.into();
        if name.trim().is_empty() {
            return Err(config_err("HF model_name must not be empty"));
        }
        Ok(Self {
            family: None,
            model_name: name,
            model_dir: None,
            config_init: BTreeMap::new(),
            config_run: BTreeMap::new(),
            context_length: None,
        })
    }

    /// Return the effective context length in tokens, if known.
    #[must_use]
    pub fn effective_context_length(&self) -> Option<usize> {
        self.context_length
            .or_else(|| self.family.map(HfModelFamily::default_context_length))
    }
}

/// Reject pickle weight file extensions (`.bin`, `.pt`, `.pth`, `.pkl`, `.pickle`).
pub fn reject_pickle_path(path: &Path) -> Result<()> {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if PICKLE_EXTENSIONS.contains(&lower.as_str()) {
            return Err(ser_err(
                "safetensors",
                format!(
                    "pickle weight file '{}' is forbidden; convert weights to .safetensors",
                    path.display()
                ),
            ));
        }
    }
    Ok(())
}

/// Object-safe local text generator protocol plugged into [`HfBackend`].
pub trait LocalTextGenerator: Send + Sync {
    /// Return a stable generator identifier.
    fn name(&self) -> &str;

    /// Generate a text completion for a single [`PromptInput`] using `config_run`.
    fn generate(
        &self,
        prompt: &PromptInput,
        config_run: &BTreeMap<String, ExtValue>,
    ) -> Result<String>;
}

/// Local Hugging Face [`LlmBackend`] pairing [`HfModelConfig`] with a [`LocalTextGenerator`].
pub struct HfBackend {
    backend_name: String,
    config: HfModelConfig,
    generator: Arc<dyn LocalTextGenerator>,
}

impl fmt::Debug for HfBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfBackend")
            .field("backend_name", &self.backend_name)
            .field("model_name", &self.config.model_name)
            .field("generator", &self.generator.name())
            .finish()
    }
}

impl HfBackend {
    /// Construct a new [`HfBackend`] wrapping `config` and `generator`.
    pub fn new(config: HfModelConfig, generator: Arc<dyn LocalTextGenerator>) -> Result<Self> {
        if let Some(family) = config.family {
            let _canonical = family.validate_model_name(&config.model_name)?;
        } else if config.model_name.trim().is_empty() {
            return Err(config_err("HF model_name must not be empty"));
        }
        if let Some(ref dir) = config.model_dir {
            reject_pickle_path(dir)?;
        }
        let backend_name = format!("hf:{}", config.model_name);
        Ok(Self {
            backend_name,
            config,
            generator,
        })
    }

    /// Access the immutable [`HfModelConfig`].
    #[must_use]
    pub fn config(&self) -> &HfModelConfig {
        &self.config
    }
}

impl LlmBackend for HfBackend {
    fn name(&self) -> &str {
        &self.backend_name
    }

    fn context_length(&self) -> Option<usize> {
        self.config.effective_context_length()
    }

    fn query(&self, prompts: &[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> {
        let mut out = Vec::with_capacity(prompts.len());
        for prompts_for_doc in prompts {
            let mut doc_out = Vec::with_capacity(prompts_for_doc.len());
            for prompt in prompts_for_doc {
                doc_out.push(self.generator.generate(prompt, &self.config.config_run)?);
            }
            out.push(doc_out);
        }
        Ok(out)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Validated metadata for a local Hugging Face model directory (`#[cfg(feature = "hf")]`).
#[cfg(feature = "hf")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfLocalModelMetadata {
    /// Root model directory.
    pub model_dir: PathBuf,
    /// Optional `model_type` field parsed from `config.json`.
    pub model_type: Option<String>,
    /// Tokenizer vocabulary size loaded from `tokenizer.json`.
    pub vocab_size: usize,
    /// Deterministically sorted `*.safetensors` weight files validated in `model_dir`.
    pub safetensors_files: Vec<PathBuf>,
    /// Total tensor count declared across all validated `*.safetensors` headers.
    pub tensor_count: usize,
}

/// Opaque wrapper around `tokenizers::Tokenizer` isolating external crate types (`#[cfg(feature = "hf")]`).
#[cfg(feature = "hf")]
pub struct HfTokenizerAdapter {
    inner: tokenizers::Tokenizer,
}

#[cfg(feature = "hf")]
impl fmt::Debug for HfTokenizerAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfTokenizerAdapter")
            .field("vocab_size", &self.inner.get_vocab_size(true))
            .finish()
    }
}

#[cfg(feature = "hf")]
impl HfTokenizerAdapter {
    /// Load a Hugging Face `tokenizer.json` file from `path`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        reject_pickle_path(path)?;
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|err| {
            invalid_input_err(format!(
                "failed to load Hugging Face tokenizer from '{}': {err}",
                path.display()
            ))
        })?;
        Ok(Self { inner })
    }

    /// Encode `text` into subword token IDs.
    pub fn encode_ids(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|err| invalid_input_err(format!("tokenizer encode failed: {err}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode token IDs back into a UTF-8 string.
    pub fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|err| invalid_input_err(format!("tokenizer decode failed: {err}")))
    }

    /// Return the vocabulary size including added special tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

/// Validated local Hugging Face model directory bundle pairing metadata and opaque tokenizer
/// (`config.json`, `tokenizer.json`, and `*.safetensors`; rejects pickle `.bin`/`.pt`/`.pth`).
///
/// # Examples
///
/// ```rust
/// use spacy_llm::HfLocalModelBundle;
///
/// let err = HfLocalModelBundle::load_from_dir("/nonexistent/spacy_llm_hf_dir");
/// assert!(err.is_err());
/// ```
#[cfg(feature = "hf")]
#[derive(Debug)]
pub struct HfLocalModelBundle {
    /// Validated directory, config, and safetensors metadata.
    pub metadata: HfLocalModelMetadata,
    /// Opaque Hugging Face tokenizer loaded from `tokenizer.json`.
    pub tokenizer: HfTokenizerAdapter,
}

#[cfg(feature = "hf")]
impl HfLocalModelBundle {
    /// Validate and load a local Hugging Face model directory (`config.json`, `tokenizer.json`,
    /// and one or more `*.safetensors` weight files).
    ///
    /// Strictly rejects pickle weight files (`.bin`, `.pt`, `.pth`, `.pkl`, `.pickle`) with
    /// [`spacy_infra::error::SpacyError::Serialization`].
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        reject_pickle_path(dir)?;
        if !dir.exists() || !dir.is_dir() {
            return Err(invalid_input_err(format!(
                "local HF model directory '{}' does not exist or is not a directory",
                dir.display()
            )));
        }

        let config_path = dir.join("config.json");
        if !config_path.is_file() {
            return Err(config_err(format!(
                "local HF model directory '{}' is missing config.json",
                dir.display()
            )));
        }
        let cfg_val: ExtValue = spacy_infra::serde::read_json(&config_path)?;
        let model_type = match cfg_val {
            ExtValue::Map(ref map) => match map.get("model_type") {
                Some(ExtValue::String(s)) => Some(s.clone()),
                _ => None,
            },
            other => {
                return Err(config_err(format!(
                    "expected JSON object in '{}', got {other:?}",
                    config_path.display()
                )));
            }
        };

        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(config_err(format!(
                "local HF model directory '{}' is missing tokenizer.json",
                dir.display()
            )));
        }
        let tokenizer = HfTokenizerAdapter::from_file(&tokenizer_path)?;

        let mut safetensors_files = Vec::new();
        let mut pickle_files = Vec::new();
        for entry_res in std::fs::read_dir(dir)? {
            let entry = entry_res?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if lower == "safetensors" {
                    safetensors_files.push(path);
                } else if PICKLE_EXTENSIONS.contains(&lower.as_str()) {
                    pickle_files.push(path);
                }
            }
        }
        safetensors_files.sort();
        pickle_files.sort();

        if let Some(bad_pickle) = pickle_files.first() {
            reject_pickle_path(bad_pickle)?;
        }
        if safetensors_files.is_empty() {
            return Err(config_err(format!(
                "local HF model directory '{}' contains no .safetensors weight files",
                dir.display()
            )));
        }

        let mut tensor_count = 0usize;
        for st_path in &safetensors_files {
            let raw = std::fs::read(st_path)?;
            tensor_count = tensor_count
                .checked_add(validate_safetensors_bytes(&raw, st_path)?)
                .ok_or_else(|| {
                    ser_err(
                        "safetensors",
                        format!(
                            "tensor count overflow while reading '{}'",
                            st_path.display()
                        ),
                    )
                })?;
        }

        let metadata = HfLocalModelMetadata {
            model_dir: dir.to_path_buf(),
            model_type,
            vocab_size: tokenizer.vocab_size(),
            safetensors_files,
            tensor_count,
        };
        Ok(Self {
            metadata,
            tokenizer,
        })
    }
}

/// Token-ID generation callback plugged into [`HfLocalGeneratorAdapter`] (`#[cfg(feature = "hf")]`).
#[cfg(feature = "hf")]
pub type TokenIdGeneratorFn =
    dyn Fn(&[u32], &BTreeMap<String, ExtValue>) -> Result<Vec<u32>> + Send + Sync;

/// Local generator adapter wiring a validated [`HfLocalModelBundle`] (tokenizer + safetensors
/// metadata) to a token-ID generation function (`#[cfg(feature = "hf")]`).
#[cfg(feature = "hf")]
pub struct HfLocalGeneratorAdapter {
    name: String,
    bundle: HfLocalModelBundle,
    generate_ids: Arc<TokenIdGeneratorFn>,
}

#[cfg(feature = "hf")]
impl fmt::Debug for HfLocalGeneratorAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfLocalGeneratorAdapter")
            .field("name", &self.name)
            .field("metadata", &self.bundle.metadata)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "hf")]
impl HfLocalGeneratorAdapter {
    /// Create a new [`HfLocalGeneratorAdapter`] from a validated [`HfLocalModelBundle`] and
    /// token-ID generator callback.
    #[must_use]
    pub fn new<F>(name: impl Into<String>, bundle: HfLocalModelBundle, generate_ids: F) -> Self
    where
        F: Fn(&[u32], &BTreeMap<String, ExtValue>) -> Result<Vec<u32>> + Send + Sync + 'static,
    {
        Self {
            name: name.into(),
            bundle,
            generate_ids: Arc::new(generate_ids),
        }
    }

    /// Inspect the validated local model metadata.
    #[must_use]
    pub fn metadata(&self) -> &HfLocalModelMetadata {
        &self.bundle.metadata
    }

    /// Inspect the loaded opaque tokenizer adapter.
    #[must_use]
    pub fn tokenizer(&self) -> &HfTokenizerAdapter {
        &self.bundle.tokenizer
    }
}

#[cfg(feature = "hf")]
impl LocalTextGenerator for HfLocalGeneratorAdapter {
    fn name(&self) -> &str {
        &self.name
    }

    fn generate(
        &self,
        prompt: &PromptInput,
        config_run: &BTreeMap<String, ExtValue>,
    ) -> Result<String> {
        let input_ids = self
            .bundle
            .tokenizer
            .encode_ids(&prompt.as_plain_text(), false)?;
        let output_ids = (self.generate_ids)(&input_ids, config_run)?;
        self.bundle.tokenizer.decode_ids(&output_ids, true)
    }
}

#[cfg(feature = "hf")]
fn validate_safetensors_bytes(raw: &[u8], path: &Path) -> Result<usize> {
    if raw.is_empty() {
        return Err(ser_err(
            "safetensors",
            format!("safetensors file '{}' is empty", path.display()),
        ));
    }
    if raw.len() >= 2 && (raw[0..2] == *b"PK" || raw[0] == 0x80) {
        return Err(ser_err(
            "safetensors",
            format!(
                "refusing to deserialize pickle/ZIP binary payload '{}' as safetensors",
                path.display()
            ),
        ));
    }
    if raw.len() < 8 {
        return Err(ser_err(
            "safetensors",
            format!(
                "safetensors file '{}' is too short ({} bytes; minimum 8-byte header prefix required)",
                path.display(),
                raw.len()
            ),
        ));
    }
    let header_len_bytes: [u8; 8] = raw[0..8].try_into().map_err(|_| {
        ser_err(
            "safetensors",
            String::from("failed to decode 8-byte safetensors header prefix"),
        )
    })?;
    let header_len = u64::from_le_bytes(header_len_bytes);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(ser_err(
            "safetensors",
            format!(
                "safetensors metadata header length {header_len} in '{}' exceeds maximum limit of {MAX_SAFETENSORS_HEADER_BYTES} bytes",
                path.display()
            ),
        ));
    }

    let parsed = safetensors::SafeTensors::deserialize(raw).map_err(|err| {
        ser_err(
            "safetensors",
            format!("invalid safetensors file '{}': {err}", path.display()),
        )
    })?;

    let mut names: Vec<String> = parsed.names().into_iter().map(str::to_string).collect();
    names.sort();

    for name in &names {
        let view = parsed.tensor(name).map_err(|err| {
            ser_err(
                "safetensors",
                format!(
                    "failed to read tensor '{name}' from '{}': {err}",
                    path.display()
                ),
            )
        })?;
        let elem_count = view.shape().iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or_else(|| {
                ser_err(
                    "safetensors",
                    format!(
                        "tensor '{name}' in '{}' has shape {:?} overflowing usize",
                        path.display(),
                        view.shape()
                    ),
                )
            })
        })?;
        let elem_bits = view.dtype().bitsize();
        let total_bits = elem_count.checked_mul(elem_bits).ok_or_else(|| {
            ser_err(
                "safetensors",
                format!(
                    "tensor '{name}' in '{}' bit size overflows usize",
                    path.display()
                ),
            )
        })?;
        if !total_bits.is_multiple_of(8) {
            return Err(ser_err(
                "safetensors",
                format!(
                    "tensor '{name}' in '{}' total bit size {total_bits} is not byte-aligned",
                    path.display()
                ),
            ));
        }
        let expected_bytes = total_bits / 8;
        let data = view.data();
        if data.len() != expected_bytes {
            return Err(ser_err(
                "safetensors",
                format!(
                    "tensor '{name}' in '{}' byte length {} does not match shape {:?} ({expected_bytes} bytes)",
                    path.display(),
                    data.len(),
                    view.shape()
                ),
            ));
        }

        match view.dtype() {
            safetensors::Dtype::F32 => {
                for chunk in data.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(ser_err(
                            "safetensors",
                            format!(
                                "tensor '{name}' in '{}' contains non-finite F32 value {v}",
                                path.display()
                            ),
                        ));
                    }
                }
            }
            safetensors::Dtype::F64 => {
                for chunk in data.chunks_exact(8) {
                    let v = f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    if !v.is_finite() {
                        return Err(ser_err(
                            "safetensors",
                            format!(
                                "tensor '{name}' in '{}' contains non-finite F64 value {v}",
                                path.display()
                            ),
                        ));
                    }
                }
            }
            safetensors::Dtype::F16 => {
                for chunk in data.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    if (bits & 0x7C00) == 0x7C00 {
                        return Err(ser_err(
                            "safetensors",
                            format!(
                                "tensor '{name}' in '{}' contains non-finite F16 value (0x{bits:04x})",
                                path.display()
                            ),
                        ));
                    }
                }
            }
            safetensors::Dtype::BF16 => {
                for chunk in data.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    if (bits & 0x7F80) == 0x7F80 {
                        return Err(ser_err(
                            "safetensors",
                            format!(
                                "tensor '{name}' in '{}' contains non-finite BF16 value (0x{bits:04x})",
                                path.display()
                            ),
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    Ok(names.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoGenerator;
    impl LocalTextGenerator for EchoGenerator {
        fn name(&self) -> &str {
            "echo"
        }
        fn generate(
            &self,
            prompt: &PromptInput,
            _config_run: &BTreeMap<String, ExtValue>,
        ) -> Result<String> {
            Ok(format!("hf:{}", prompt.as_plain_text()))
        }
    }

    #[test]
    fn hf_families_validate_models_and_reject_pickle_paths() {
        assert_eq!(ALL_HF_MODEL_FAMILIES.len(), 6);
        let cfg = HfModelConfig::for_family(HfModelFamily::Mistral, "Mistral-7B-v0.1").unwrap();
        assert_eq!(cfg.model_name, "mistralai/Mistral-7B-v0.1");
        assert_eq!(cfg.effective_context_length(), Some(8000));
        assert!(HfModelConfig::for_family(HfModelFamily::Dolly, "unknown-model").is_err());

        let backend = HfBackend::new(cfg, Arc::new(EchoGenerator)).unwrap();
        let out = backend.query(&[vec![PromptInput::text("ping")]]).unwrap();
        assert_eq!(out, vec![vec!["hf:ping"]]);

        assert!(reject_pickle_path(Path::new("pytorch_model.bin")).is_err());
        assert!(reject_pickle_path(Path::new("weights.pt")).is_err());
        assert!(reject_pickle_path(Path::new("weights.pth")).is_err());
        assert!(reject_pickle_path(Path::new("model.safetensors")).is_ok());
    }

    #[cfg(feature = "hf")]
    #[test]
    fn hf_safetensors_validator_rejects_oversized_header_pickle_and_non_finite() {
        assert_eq!(MAX_SAFETENSORS_HEADER_BYTES, 100 * 1024 * 1024);
        let dummy = Path::new("model.safetensors");

        // 1. Oversized header (> 100 MiB)
        let mut big_hdr = ((MAX_SAFETENSORS_HEADER_BYTES as u64) + 1)
            .to_le_bytes()
            .to_vec();
        big_hdr.extend_from_slice(b"{}");
        assert!(validate_safetensors_bytes(&big_hdr, dummy).is_err());

        // 2. Pickle / ZIP magic bytes
        assert!(validate_safetensors_bytes(b"PK\x03\x04dummy", dummy).is_err());
        assert!(validate_safetensors_bytes(b"\x80\x04\x95dummy", dummy).is_err());

        // 3. F32 NaN and F16/BF16 non-finite rejected
        let nan_f32 = f32::NAN.to_le_bytes();
        let tv_f32 =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &nan_f32)
                .unwrap();
        let st_f32 = safetensors::serialize([("w", tv_f32)], None).unwrap();
        assert!(validate_safetensors_bytes(&st_f32, dummy).is_err());

        let inf_f16 = 0x7C00_u16.to_le_bytes();
        let tv_f16 =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![1], &inf_f16)
                .unwrap();
        let st_f16 = safetensors::serialize([("w", tv_f16)], None).unwrap();
        assert!(validate_safetensors_bytes(&st_f16, dummy).is_err());

        let nan_bf16 = 0x7FC0_u16.to_le_bytes();
        let tv_bf16 =
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &nan_bf16)
                .unwrap();
        let st_bf16 = safetensors::serialize([("w", tv_bf16)], None).unwrap();
        assert!(validate_safetensors_bytes(&st_bf16, dummy).is_err());

        // 4. Valid finite F32 safetensors accepted
        let ok_f32: Vec<u8> = [1.0_f32, -2.5_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tv_ok = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], &ok_f32)
            .unwrap();
        let st_ok = safetensors::serialize([("w", tv_ok)], None).unwrap();
        assert_eq!(validate_safetensors_bytes(&st_ok, dummy).unwrap(), 1);
    }
}
