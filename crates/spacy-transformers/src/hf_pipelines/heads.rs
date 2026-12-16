//! Hugging Face classification heads ([`SequenceClassificationModel`] and
//! [`TokenClassificationModel`]) and label metadata ([`LabelConfig`], [`ProblemType`])
//! built over the five native encoder backbones (`DQ-308`).
//!
//! All inference methods execute lock-free (`&self`, `Send + Sync`) over [`TrfEvalParams`],
//! strictly reject PyTorch pickle `.bin` files (`rej:pickle-serialization`), and refuse
//! missing head weights, shape mismatches, or non-finite (`NaN`/`Inf`) tensors.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats2d, Floats3d, Ints2d};

use crate::backend::{
    TrfDevice, TrfEvalParams, TrfTensor, TrfVarStore, floats2d_to_tensor, floats3d_to_tensor,
    linear_forward, tanh_forward, tensor_to_floats2d, tensor_to_floats3d,
};
use crate::encoders::loader::{
    init_param_tensor, load_dir_safetensors_raw, read_safetensors_raw, reject_pickle_extension,
};
use crate::encoders::{EncoderBackbone, EncoderConfig, EncoderLoader};

// DD:DQ-308 — Implement LabelConfig, SequenceClassificationModel, and TokenClassificationModel over the 5 native encoder backbones with lock-free TrfEvalParams inference, safetensors/sharded loading, strict pickle/NaN/shape rejection, and deterministic from_config_random.
// DD:rej:pickle-serialization — Reject PyTorch pickle .bin checkpoint files explicitly with SpacyError::Serialization.

/// Hugging Face sequence classification problem type (`config.json` `"problem_type"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ProblemType {
    /// Mutually exclusive multi-class classification (row-wise softmax).
    #[default]
    #[serde(rename = "single_label_classification")]
    SingleLabel,
    /// Independent multi-label binary classification (element-wise sigmoid).
    #[serde(rename = "multi_label_classification")]
    MultiLabel,
    /// Continuous regression output (raw logits without squashing).
    #[serde(rename = "regression")]
    Regression,
}

impl ProblemType {
    /// Parse a Hugging Face `"problem_type"` string into [`ProblemType`].
    pub fn from_hf_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "single_label_classification" | "single_label" => Ok(Self::SingleLabel),
            "multi_label_classification" | "multi_label" => Ok(Self::MultiLabel),
            "regression" => Ok(Self::Regression),
            other => Err(SpacyError::Config(format!(
                "unsupported Hugging Face problem_type '{other}' (expected single_label_classification, multi_label_classification, or regression)"
            ))),
        }
    }

    /// Return the canonical Hugging Face `"problem_type"` string.
    #[must_use]
    pub const fn as_hf_str(self) -> &'static str {
        match self {
            Self::SingleLabel => "single_label_classification",
            Self::MultiLabel => "multi_label_classification",
            Self::Regression => "regression",
        }
    }
}

/// Deterministic label configuration parsed from Hugging Face `config.json` (`DQ-308`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelConfig {
    /// Contiguous `0..num_labels` index-to-label mapping.
    pub id2label: BTreeMap<usize, String>,
    /// Inverse label-to-index mapping.
    pub label2id: BTreeMap<String, usize>,
    /// Classification or regression problem type.
    pub problem_type: ProblemType,
}

#[derive(Debug, Serialize, Deserialize)]
struct LabelConfigWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id2label: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    num_labels: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    problem_type: Option<String>,
}

impl LabelConfig {
    /// Construct a validated [`LabelConfig`] from an ordered slice of label names (`0..labels.len()`).
    pub fn from_labels(labels: &[&str], problem_type: ProblemType) -> Result<Self> {
        let mut id2label = BTreeMap::new();
        let mut label2id = BTreeMap::new();
        for (idx, &label) in labels.iter().enumerate() {
            let owned = label.to_string();
            id2label.insert(idx, owned.clone());
            label2id.insert(owned, idx);
        }
        let cfg = Self {
            id2label,
            label2id,
            problem_type,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct a validated [`LabelConfig`] from an explicit `id2label` map and [`ProblemType`].
    pub fn from_id2label(
        id2label: BTreeMap<usize, String>,
        problem_type: ProblemType,
    ) -> Result<Self> {
        let mut label2id = BTreeMap::new();
        for (&idx, label) in &id2label {
            label2id.insert(label.clone(), idx);
        }
        let cfg = Self {
            id2label,
            label2id,
            problem_type,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Return the total number of labels (`id2label.len()`).
    #[must_use]
    pub fn num_labels(&self) -> usize {
        self.id2label.len()
    }

    /// Return label names in deterministic `0..num_labels` index order.
    #[must_use]
    pub fn ordered_labels(&self) -> Vec<String> {
        self.id2label.values().cloned().collect()
    }

    /// Look up the label string for class index `idx`.
    #[must_use]
    pub fn label_for(&self, idx: usize) -> Option<&str> {
        self.id2label.get(&idx).map(String::as_str)
    }

    /// Validate all structural invariants, rejecting empty, non-contiguous, or inconsistent mappings
    /// with [`SpacyError::Config`].
    pub fn validate(&self) -> Result<()> {
        let n = self.id2label.len();
        if n == 0 {
            return Err(SpacyError::Config(String::from(
                "LabelConfig id2label must not be empty (num_labels must be > 0)",
            )));
        }
        for expected_idx in 0..n {
            let Some(label) = self.id2label.get(&expected_idx) else {
                return Err(SpacyError::Config(format!(
                    "LabelConfig id2label must contain contiguous indices 0..{n} (missing index {expected_idx})"
                )));
            };
            if label.is_empty() {
                return Err(SpacyError::Config(format!(
                    "LabelConfig id2label[{expected_idx}] must not be empty"
                )));
            }
        }
        if self.label2id.len() != n {
            return Err(SpacyError::Config(format!(
                "LabelConfig label2id length ({}) does not match id2label length ({n}); duplicate labels or missing inverse entries",
                self.label2id.len()
            )));
        }
        for (&idx, label) in &self.id2label {
            match self.label2id.get(label) {
                Some(&rev_idx) if rev_idx == idx => {}
                Some(&rev_idx) => {
                    return Err(SpacyError::Config(format!(
                        "LabelConfig label2id['{label}'] = {rev_idx} disagrees with id2label[{idx}]"
                    )));
                }
                None => {
                    return Err(SpacyError::Config(format!(
                        "LabelConfig label2id missing inverse entry for '{label}' (index {idx})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Parse a Hugging Face `config.json` string into a strictly validated [`LabelConfig`].
    pub fn from_hf_json(json_str: &str) -> Result<Self> {
        let wire: LabelConfigWire = json_loads(json_str)?;

        if let Some(0) = wire.num_labels {
            return Err(SpacyError::Config(String::from(
                "Hugging Face config.json num_labels must be > 0",
            )));
        }

        let raw_id2label = wire.id2label.ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required 'id2label' mapping",
            ))
        })?;
        if raw_id2label.is_empty() {
            return Err(SpacyError::Config(String::from(
                "Hugging Face config.json 'id2label' must not be empty",
            )));
        }

        let mut id2label = BTreeMap::new();
        for (raw_key, label) in raw_id2label {
            let idx = raw_key.trim().parse::<usize>().map_err(|_| {
                SpacyError::Config(format!(
                    "Hugging Face config.json id2label key '{raw_key}' is not a valid non-negative integer"
                ))
            })?;
            if id2label.insert(idx, label).is_some() {
                return Err(SpacyError::Config(format!(
                    "Hugging Face config.json id2label contains duplicate numeric index {idx}"
                )));
            }
        }

        if let Some(declared_n) = wire.num_labels
            && declared_n != id2label.len()
        {
            return Err(SpacyError::Config(format!(
                "Hugging Face config.json num_labels ({declared_n}) does not match id2label length ({})",
                id2label.len()
            )));
        }

        let label2id = match wire.label2id {
            Some(map) => map,
            None => {
                let mut derived = BTreeMap::new();
                for (&idx, label) in &id2label {
                    if derived.insert(label.clone(), idx).is_some() {
                        return Err(SpacyError::Config(format!(
                            "Hugging Face config.json id2label contains duplicate label '{label}'"
                        )));
                    }
                }
                derived
            }
        };

        let problem_type = match wire.problem_type.as_deref() {
            Some(s) if !s.trim().is_empty() => ProblemType::from_hf_str(s)?,
            _ => ProblemType::SingleLabel,
        };

        let cfg = Self {
            id2label,
            label2id,
            problem_type,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serialize this [`LabelConfig`] into deterministic JSON.
    pub fn to_hf_json(&self) -> Result<String> {
        self.validate()?;
        let mut id2label_str = BTreeMap::new();
        for (&idx, label) in &self.id2label {
            id2label_str.insert(idx.to_string(), label.clone());
        }
        let wire = LabelConfigWire {
            id2label: Some(id2label_str),
            label2id: Some(self.label2id.clone()),
            num_labels: Some(self.id2label.len()),
            problem_type: Some(self.problem_type.as_hf_str().to_string()),
        };
        json_dumps(&wire)
    }
}

/// Serialize combined Hugging Face `config.json` containing both [`EncoderConfig`] and
/// [`LabelConfig`] fields deterministically.
pub(crate) fn combined_hf_config_json(
    encoder_cfg: &EncoderConfig,
    label_cfg: &LabelConfig,
) -> Result<String> {
    encoder_cfg.validate()?;
    label_cfg.validate()?;

    #[derive(Serialize)]
    struct CombinedHfConfigWire {
        model_type: String,
        vocab_size: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        embedding_size: Option<usize>,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        intermediate_size: usize,
        max_position_embeddings: usize,
        model_max_length: usize,
        type_vocab_size: usize,
        layer_norm_eps: f64,
        hidden_dropout_prob: f64,
        attention_probs_dropout_prob: f64,
        hidden_act: String,
        pad_token_id: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        num_hidden_groups: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        inner_group_num: Option<usize>,
        num_labels: usize,
        id2label: BTreeMap<String, String>,
        label2id: BTreeMap<String, usize>,
        problem_type: String,
    }

    let mut id2label_str = BTreeMap::new();
    for (&idx, label) in &label_cfg.id2label {
        id2label_str.insert(idx.to_string(), label.clone());
    }

    let wire = CombinedHfConfigWire {
        model_type: encoder_cfg.architecture.model_type().to_string(),
        vocab_size: encoder_cfg.vocab_size,
        embedding_size: if encoder_cfg.architecture.is_albert() {
            Some(encoder_cfg.embedding_size)
        } else {
            None
        },
        hidden_size: encoder_cfg.hidden_size,
        num_hidden_layers: encoder_cfg.num_hidden_layers,
        num_attention_heads: encoder_cfg.num_attention_heads,
        intermediate_size: encoder_cfg.intermediate_size,
        max_position_embeddings: encoder_cfg.max_position_embeddings,
        model_max_length: encoder_cfg.model_max_length,
        type_vocab_size: encoder_cfg.type_vocab_size,
        layer_norm_eps: encoder_cfg.layer_norm_eps,
        hidden_dropout_prob: encoder_cfg.hidden_dropout_prob,
        attention_probs_dropout_prob: encoder_cfg.attention_probs_dropout_prob,
        hidden_act: encoder_cfg.hidden_act.as_str().to_string(),
        pad_token_id: encoder_cfg.pad_token_id,
        num_hidden_groups: if encoder_cfg.architecture.is_albert() {
            Some(encoder_cfg.num_hidden_groups)
        } else {
            None
        },
        inner_group_num: if encoder_cfg.architecture.is_albert() {
            Some(encoder_cfg.inner_group_num)
        } else {
            None
        },
        num_labels: label_cfg.num_labels(),
        id2label: id2label_str,
        label2id: label_cfg.label2id.clone(),
        problem_type: label_cfg.problem_type.as_hf_str().to_string(),
    };
    json_dumps(&wire)
}

fn sequence_head_specs(
    encoder_cfg: &EncoderConfig,
    num_labels: usize,
) -> BTreeMap<String, Vec<usize>> {
    let h = encoder_cfg.hidden_size;
    let mut specs = BTreeMap::new();
    if encoder_cfg.architecture.is_roberta_family() {
        specs.insert(String::from("classifier.dense.weight"), vec![h, h]);
        specs.insert(String::from("classifier.dense.bias"), vec![h]);
        specs.insert(
            String::from("classifier.out_proj.weight"),
            vec![num_labels, h],
        );
        specs.insert(String::from("classifier.out_proj.bias"), vec![num_labels]);
    } else {
        specs.insert(String::from("classifier.weight"), vec![num_labels, h]);
        specs.insert(String::from("classifier.bias"), vec![num_labels]);
    }
    specs
}

fn token_head_specs(
    encoder_cfg: &EncoderConfig,
    num_labels: usize,
) -> BTreeMap<String, Vec<usize>> {
    let h = encoder_cfg.hidden_size;
    let mut specs = BTreeMap::new();
    specs.insert(String::from("classifier.weight"), vec![num_labels, h]);
    specs.insert(String::from("classifier.bias"), vec![num_labels]);
    specs
}

fn build_head_eval_params(
    raw_tensors: &BTreeMap<String, TrfTensor>,
    specs: &BTreeMap<String, Vec<usize>>,
    device: TrfDevice,
    head_label: &str,
) -> Result<TrfEvalParams> {
    let store = TrfVarStore::new(device);
    let mut missing = Vec::new();
    for (name, expected_shape) in specs {
        match raw_tensors.get(name) {
            Some(tensor) => {
                if !tensor.is_all_finite()? {
                    return Err(SpacyError::Tensor(format!(
                        "{head_label} weight '{name}' contains non-finite (NaN/Inf) values"
                    )));
                }
                if tensor.shape() != *expected_shape {
                    return Err(SpacyError::Tensor(format!(
                        "{head_label} weight '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
                        tensor.shape()
                    )));
                }
                store.insert_tensor(name, tensor)?;
            }
            None => missing.push(name.clone()),
        }
    }
    if !missing.is_empty() {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: format!(
                "missing {} required {head_label} parameters: [{}]",
                missing.len(),
                missing.join(", ")
            ),
        });
    }
    store.eval_view()
}

fn init_random_head_params(
    specs: &BTreeMap<String, Vec<usize>>,
    seed: u64,
    device: TrfDevice,
) -> Result<TrfEvalParams> {
    let mut rng = Rng::seed_from_u64(seed);
    let store = TrfVarStore::new(device);
    for (name, shape) in specs {
        let tensor = init_param_tensor(name, shape, &mut rng, device)?;
        store.insert_tensor(name, &tensor)?;
    }
    store.eval_view()
}

fn combine_encoder_and_head_safetensors(
    backbone: &EncoderBackbone,
    head_params: &TrfEvalParams,
) -> Result<Vec<u8>> {
    let store = TrfVarStore::new(backbone.device());
    for name in backbone.eval_params().names() {
        if let Some(tensor) = backbone.eval_params().get(name) {
            store.insert_tensor(name, tensor)?;
        }
    }
    for name in head_params.names() {
        if let Some(tensor) = head_params.get(name) {
            store.insert_tensor(name, tensor)?;
        }
    }
    store.to_safetensors_bytes()
}

fn extract_cls_2d(last_hidden: &Floats3d) -> Result<Floats2d> {
    let [batch, seq_len, hidden] = last_hidden.shape();
    if batch == 0 || seq_len == 0 {
        return Err(SpacyError::Tensor(format!(
            "cannot extract [CLS] token from empty hidden state shape [{batch}, {seq_len}, {hidden}]"
        )));
    }
    let slice = last_hidden.as_slice()?;
    let mut cls = Vec::with_capacity(batch * hidden);
    for b in 0..batch {
        let offset = b * seq_len * hidden;
        cls.extend_from_slice(&slice[offset..offset + hidden]);
    }
    Floats2d::from_vec(batch, hidden, cls)
}

fn ensure_all_finite_f32(values: &[f32], context: &str) -> Result<()> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "{context} produced non-finite value ({v}) at flat index {idx}"
            )));
        }
    }
    Ok(())
}

/// Numerically stable softmax over a single row of logits in `f64`, rejecting non-finite inputs.
pub(crate) fn softmax_row_f32(logits: &[f32]) -> Result<Vec<f32>> {
    if logits.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "cannot apply softmax to empty logit slice",
        )));
    }
    ensure_all_finite_f32(logits, "softmax input logits")?;
    let mut max_val = f64::NEG_INFINITY;
    for &v in logits {
        let vf = f64::from(v);
        if vf > max_val {
            max_val = vf;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let e = (f64::from(v) - max_val).exp();
        sum += e;
        exps.push(e);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SpacyError::Tensor(String::from(
            "softmax normalization sum is non-finite or non-positive",
        )));
    }
    let mut out = Vec::with_capacity(logits.len());
    for e in exps {
        let p = (e / sum) as f32;
        if !p.is_finite() {
            return Err(SpacyError::Tensor(String::from(
                "softmax produced non-finite probability",
            )));
        }
        out.push(p);
    }
    Ok(out)
}

/// Numerically stable element-wise sigmoid in `f64`, rejecting non-finite inputs.
pub(crate) fn sigmoid_f32(x: f32) -> Result<f32> {
    if !x.is_finite() {
        return Err(SpacyError::Tensor(format!(
            "sigmoid input logit is non-finite ({x})"
        )));
    }
    let xf = f64::from(x);
    let val = if xf >= 0.0 {
        1.0 / (1.0 + (-xf).exp())
    } else {
        let e = xf.exp();
        e / (1.0 + e)
    };
    let out = val as f32;
    if !out.is_finite() {
        return Err(SpacyError::Tensor(String::from(
            "sigmoid produced non-finite probability",
        )));
    }
    Ok(out)
}

#[cfg(feature = "hub")]
fn download_hf_hub_config_and_tensors(
    client: &crate::backend::HfHubClient,
    repo_id: &str,
    revision: Option<&str>,
    device: TrfDevice,
) -> Result<(String, BTreeMap<String, TrfTensor>)> {
    let cfg_path = client.get_model_file_with_revision(repo_id, "config.json", revision)?;
    let config_str = fs::read_to_string(&cfg_path)?;

    let raw_tensors =
        match client.get_model_file_with_revision(repo_id, "model.safetensors", revision) {
            Ok(st_path) => {
                let bytes = fs::read(&st_path)?;
                read_safetensors_raw(&bytes, device)?
            }
            Err(_) => {
                let idx_path = client.get_model_file_with_revision(
                    repo_id,
                    "model.safetensors.index.json",
                    revision,
                )?;
                let shard_names =
                    crate::encoders::loader::parse_safetensors_index_shards(&idx_path)?;
                let mut combined = BTreeMap::new();
                for shard in shard_names {
                    let shard_path =
                        client.get_model_file_with_revision(repo_id, &shard, revision)?;
                    let bytes = fs::read(&shard_path)?;
                    for (k, v) in read_safetensors_raw(&bytes, device)? {
                        combined.insert(k, v);
                    }
                }
                combined
            }
        };

    Ok((config_str, raw_tensors))
}

// ---------------------------------------------------------------------------
// SequenceClassificationModel
// ---------------------------------------------------------------------------

/// Lock-free (`&self`, `Send + Sync`) Hugging Face `AutoModelForSequenceClassification`
/// inference model built over the five native encoder backbones (`DQ-308`).
///
/// - **BERT / ALBERT**: uses `pooled_output` when present, falling back to CLS
///   `last_hidden_state[:, 0, :]`, projected through `classifier.{weight,bias}`.
/// - **RoBERTa / XLM-R / CamemBERT**: projects CLS `last_hidden_state[:, 0, :]` through
///   `classifier.dense.{weight,bias}` -> `tanh` -> `classifier.out_proj.{weight,bias}`.
#[derive(Debug, Clone)]
pub struct SequenceClassificationModel {
    backbone: EncoderBackbone,
    label_config: LabelConfig,
    head_params: TrfEvalParams,
}

impl SequenceClassificationModel {
    /// Load a [`SequenceClassificationModel`] from a local Hugging Face directory containing
    /// `config.json` and either `model.safetensors` or sharded `model.safetensors.index.json`.
    ///
    /// Rejects PyTorch pickle `.bin` files with [`SpacyError::Serialization`].
    pub fn from_local_dir(dir: impl AsRef<Path>, device: TrfDevice) -> Result<Self> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Err(SpacyError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "sequence classification directory '{}' does not exist",
                    dir.display()
                ),
            )));
        }
        let config_path = dir.join("config.json");
        if !config_path.is_file() {
            return Err(SpacyError::Serialization {
                format: "json",
                message: format!("missing required 'config.json' in '{}'", dir.display()),
            });
        }
        let config_str = fs::read_to_string(&config_path)?;
        let encoder_cfg = EncoderConfig::from_hf_json(&config_str)?;
        let label_cfg = LabelConfig::from_hf_json(&config_str)?;
        let raw_tensors = load_dir_safetensors_raw(dir, device)?;
        Self::from_configs_and_tensors(encoder_cfg, label_cfg, raw_tensors, device)
    }

    /// Load a [`SequenceClassificationModel`] from explicit configs and a single `.safetensors` file
    /// (explicitly rejecting `.bin`/`.pt`/`.pth` pickle files).
    pub fn from_configs_and_file(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        weights_path: impl AsRef<Path>,
        device: TrfDevice,
    ) -> Result<Self> {
        let path = weights_path.as_ref();
        reject_pickle_extension(path)?;
        let bytes = fs::read(path)?;
        Self::from_configs_and_safetensors_bytes(encoder_cfg, label_cfg, &bytes, device)
    }

    /// Load a [`SequenceClassificationModel`] from explicit configs and raw `safetensors` bytes.
    pub fn from_configs_and_safetensors_bytes(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        bytes: &[u8],
        device: TrfDevice,
    ) -> Result<Self> {
        let raw_tensors = read_safetensors_raw(bytes, device)?;
        Self::from_configs_and_tensors(encoder_cfg, label_cfg, raw_tensors, device)
    }

    /// Construct a deterministic synthetic [`SequenceClassificationModel`] for offline CI testing (`DQ-308`).
    pub fn from_config_random(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        seed: u64,
        device: TrfDevice,
    ) -> Result<Self> {
        encoder_cfg.validate()?;
        label_cfg.validate()?;
        let backbone = EncoderLoader::from_config_random(encoder_cfg.clone(), seed, device)?;
        let specs = sequence_head_specs(&encoder_cfg, label_cfg.num_labels());
        let head_seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let head_params = init_random_head_params(&specs, head_seed, device)?;
        Ok(Self {
            backbone,
            label_config: label_cfg,
            head_params,
        })
    }

    /// Download `config.json` and `safetensors` weights from Hugging Face Hub (`hub` feature only).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub(repo_id: &str, revision: Option<&str>, device: TrfDevice) -> Result<Self> {
        Self::from_hf_hub_with_client(
            &crate::backend::HfHubClient::new(),
            repo_id,
            revision,
            device,
        )
    }

    /// Download files using an explicit [`crate::backend::HfHubClient`] (`hub` feature only).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub_with_client(
        client: &crate::backend::HfHubClient,
        repo_id: &str,
        revision: Option<&str>,
        device: TrfDevice,
    ) -> Result<Self> {
        let (config_str, raw_tensors) =
            download_hf_hub_config_and_tensors(client, repo_id, revision, device)?;
        let encoder_cfg = EncoderConfig::from_hf_json(&config_str)?;
        let label_cfg = LabelConfig::from_hf_json(&config_str)?;
        Self::from_configs_and_tensors(encoder_cfg, label_cfg, raw_tensors, device)
    }

    fn from_configs_and_tensors(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        raw_tensors: BTreeMap<String, TrfTensor>,
        device: TrfDevice,
    ) -> Result<Self> {
        encoder_cfg.validate()?;
        label_cfg.validate()?;
        let specs = sequence_head_specs(&encoder_cfg, label_cfg.num_labels());
        let head_params =
            build_head_eval_params(&raw_tensors, &specs, device, "sequence classification head")?;
        let backbone = EncoderLoader::from_config_and_tensors(encoder_cfg, raw_tensors, device)?;
        Ok(Self {
            backbone,
            label_config: label_cfg,
            head_params,
        })
    }

    /// Borrow the underlying [`EncoderBackbone`].
    #[must_use]
    pub const fn backbone(&self) -> &EncoderBackbone {
        &self.backbone
    }

    /// Borrow the validated [`EncoderConfig`].
    #[must_use]
    pub const fn encoder_config(&self) -> &EncoderConfig {
        self.backbone.config()
    }

    /// Borrow the validated [`LabelConfig`].
    #[must_use]
    pub const fn label_config(&self) -> &LabelConfig {
        &self.label_config
    }

    /// Borrow the immutable lock-free head [`TrfEvalParams`].
    #[must_use]
    pub const fn head_params(&self) -> &TrfEvalParams {
        &self.head_params
    }

    /// Return the compute device hosting this model.
    #[must_use]
    pub const fn device(&self) -> TrfDevice {
        self.backbone.device()
    }

    /// Return the number of classification labels.
    #[must_use]
    pub fn num_labels(&self) -> usize {
        self.label_config.num_labels()
    }

    /// Serialize encoder and sequence classification head weights deterministically into `safetensors` bytes.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        combine_encoder_and_head_safetensors(&self.backbone, &self.head_params)
    }

    /// Save this model as a local Hugging Face directory (`config.json` + `model.safetensors`).
    pub fn save_local_dir(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let cfg_json = combined_hf_config_json(self.backbone.config(), &self.label_config)?;
        fs::write(dir.join("config.json"), cfg_json)?;
        let bytes = self.to_safetensors_bytes()?;
        fs::write(dir.join("model.safetensors"), bytes)?;
        Ok(())
    }

    /// Run lock-free `&self` inference returning raw logits of shape `[batch, num_labels]`.
    pub fn predict_logits(
        &self,
        input_ids: &Ints2d,
        attention_mask: &Ints2d,
        token_type_ids: Option<&Ints2d>,
    ) -> Result<Floats2d> {
        let enc_out = self
            .backbone
            .forward_eval(input_ids, attention_mask, token_type_ids)?;
        let device = self.device();

        let logits_tensor = if self.backbone.config().architecture.is_roberta_family() {
            let cls = extract_cls_2d(&enc_out.last_hidden_state)?;
            let cls_t = floats2d_to_tensor(&cls, device)?;
            let dense_w = self
                .head_params
                .get("classifier.dense.weight")
                .ok_or_else(|| {
                    SpacyError::Tensor(String::from("missing classifier.dense.weight"))
                })?;
            let dense_b = self
                .head_params
                .get("classifier.dense.bias")
                .ok_or_else(|| SpacyError::Tensor(String::from("missing classifier.dense.bias")))?;
            let out_w = self
                .head_params
                .get("classifier.out_proj.weight")
                .ok_or_else(|| {
                    SpacyError::Tensor(String::from("missing classifier.out_proj.weight"))
                })?;
            let out_b = self
                .head_params
                .get("classifier.out_proj.bias")
                .ok_or_else(|| {
                    SpacyError::Tensor(String::from("missing classifier.out_proj.bias"))
                })?;
            let hidden = linear_forward(&cls_t, dense_w, Some(dense_b))?;
            let activated = tanh_forward(&hidden)?;
            linear_forward(&activated, out_w, Some(out_b))?
        } else {
            let feat = match enc_out.pooled_output {
                Some(pooled) => pooled,
                None => extract_cls_2d(&enc_out.last_hidden_state)?,
            };
            let feat_t = floats2d_to_tensor(&feat, device)?;
            let w = self
                .head_params
                .get("classifier.weight")
                .ok_or_else(|| SpacyError::Tensor(String::from("missing classifier.weight")))?;
            let b = self
                .head_params
                .get("classifier.bias")
                .ok_or_else(|| SpacyError::Tensor(String::from("missing classifier.bias")))?;
            linear_forward(&feat_t, w, Some(b))?
        };

        let logits = tensor_to_floats2d(&logits_tensor)?;
        ensure_all_finite_f32(logits.as_slice()?, "sequence classification logits")?;
        Ok(logits)
    }

    /// Run lock-free `&self` inference returning activated scores of shape `[batch, num_labels]`
    /// according to `problem_override` (or `self.label_config.problem_type` when `None`).
    pub fn predict_scores(
        &self,
        input_ids: &Ints2d,
        attention_mask: &Ints2d,
        token_type_ids: Option<&Ints2d>,
        problem_override: Option<ProblemType>,
    ) -> Result<Floats2d> {
        let logits = self.predict_logits(input_ids, attention_mask, token_type_ids)?;
        let problem = problem_override.unwrap_or(self.label_config.problem_type);
        let [batch, num_labels] = logits.shape();
        let raw = logits.as_slice()?;

        match problem {
            ProblemType::Regression => Ok(logits),
            ProblemType::SingleLabel => {
                let mut probs = Vec::with_capacity(raw.len());
                for b in 0..batch {
                    let row = &raw[b * num_labels..(b + 1) * num_labels];
                    probs.extend_from_slice(&softmax_row_f32(row)?);
                }
                Floats2d::from_vec(batch, num_labels, probs)
            }
            ProblemType::MultiLabel => {
                let mut probs = Vec::with_capacity(raw.len());
                for &v in raw {
                    probs.push(sigmoid_f32(v)?);
                }
                Floats2d::from_vec(batch, num_labels, probs)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TokenClassificationModel
// ---------------------------------------------------------------------------

/// Lock-free (`&self`, `Send + Sync`) Hugging Face `AutoModelForTokenClassification`
/// inference model built over the five native encoder backbones (`DQ-308`).
///
/// Projects `last_hidden_state` (`[batch, seq_len, hidden_size]`) through
/// `classifier.{weight,bias}` (`[num_labels, hidden_size]`, `[num_labels]`) for all five
/// encoder architectures.
#[derive(Debug, Clone)]
pub struct TokenClassificationModel {
    backbone: EncoderBackbone,
    label_config: LabelConfig,
    head_params: TrfEvalParams,
}

impl TokenClassificationModel {
    /// Load a [`TokenClassificationModel`] from a local Hugging Face directory containing
    /// `config.json` and either `model.safetensors` or sharded `model.safetensors.index.json`.
    ///
    /// Rejects PyTorch pickle `.bin` files with [`SpacyError::Serialization`].
    pub fn from_local_dir(dir: impl AsRef<Path>, device: TrfDevice) -> Result<Self> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Err(SpacyError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "token classification directory '{}' does not exist",
                    dir.display()
                ),
            )));
        }
        let config_path = dir.join("config.json");
        if !config_path.is_file() {
            return Err(SpacyError::Serialization {
                format: "json",
                message: format!("missing required 'config.json' in '{}'", dir.display()),
            });
        }
        let config_str = fs::read_to_string(&config_path)?;
        let encoder_cfg = EncoderConfig::from_hf_json(&config_str)?;
        let label_cfg = LabelConfig::from_hf_json(&config_str)?;
        let raw_tensors = load_dir_safetensors_raw(dir, device)?;
        Self::from_configs_and_tensors(encoder_cfg, label_cfg, raw_tensors, device)
    }

    /// Load a [`TokenClassificationModel`] from explicit configs and a single `.safetensors` file
    /// (explicitly rejecting `.bin`/`.pt`/`.pth` pickle files).
    pub fn from_configs_and_file(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        weights_path: impl AsRef<Path>,
        device: TrfDevice,
    ) -> Result<Self> {
        let path = weights_path.as_ref();
        reject_pickle_extension(path)?;
        let bytes = fs::read(path)?;
        Self::from_configs_and_safetensors_bytes(encoder_cfg, label_cfg, &bytes, device)
    }

    /// Load a [`TokenClassificationModel`] from explicit configs and raw `safetensors` bytes.
    pub fn from_configs_and_safetensors_bytes(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        bytes: &[u8],
        device: TrfDevice,
    ) -> Result<Self> {
        let raw_tensors = read_safetensors_raw(bytes, device)?;
        Self::from_configs_and_tensors(encoder_cfg, label_cfg, raw_tensors, device)
    }

    /// Construct a deterministic synthetic [`TokenClassificationModel`] for offline CI testing (`DQ-308`).
    pub fn from_config_random(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        seed: u64,
        device: TrfDevice,
    ) -> Result<Self> {
        encoder_cfg.validate()?;
        label_cfg.validate()?;
        let backbone = EncoderLoader::from_config_random(encoder_cfg.clone(), seed, device)?;
        let specs = token_head_specs(&encoder_cfg, label_cfg.num_labels());
        let head_seed = seed.wrapping_add(0xBF58_476D_1CE4_E5B9);
        let head_params = init_random_head_params(&specs, head_seed, device)?;
        Ok(Self {
            backbone,
            label_config: label_cfg,
            head_params,
        })
    }

    /// Download `config.json` and `safetensors` weights from Hugging Face Hub (`hub` feature only).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub(repo_id: &str, revision: Option<&str>, device: TrfDevice) -> Result<Self> {
        Self::from_hf_hub_with_client(
            &crate::backend::HfHubClient::new(),
            repo_id,
            revision,
            device,
        )
    }

    /// Download files using an explicit [`crate::backend::HfHubClient`] (`hub` feature only).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub_with_client(
        client: &crate::backend::HfHubClient,
        repo_id: &str,
        revision: Option<&str>,
        device: TrfDevice,
    ) -> Result<Self> {
        let (config_str, raw_tensors) =
            download_hf_hub_config_and_tensors(client, repo_id, revision, device)?;
        let encoder_cfg = EncoderConfig::from_hf_json(&config_str)?;
        let label_cfg = LabelConfig::from_hf_json(&config_str)?;
        Self::from_configs_and_tensors(encoder_cfg, label_cfg, raw_tensors, device)
    }

    fn from_configs_and_tensors(
        encoder_cfg: EncoderConfig,
        label_cfg: LabelConfig,
        raw_tensors: BTreeMap<String, TrfTensor>,
        device: TrfDevice,
    ) -> Result<Self> {
        encoder_cfg.validate()?;
        label_cfg.validate()?;
        let specs = token_head_specs(&encoder_cfg, label_cfg.num_labels());
        let head_params =
            build_head_eval_params(&raw_tensors, &specs, device, "token classification head")?;
        let backbone = EncoderLoader::from_config_and_tensors(encoder_cfg, raw_tensors, device)?;
        Ok(Self {
            backbone,
            label_config: label_cfg,
            head_params,
        })
    }

    /// Borrow the underlying [`EncoderBackbone`].
    #[must_use]
    pub const fn backbone(&self) -> &EncoderBackbone {
        &self.backbone
    }

    /// Borrow the validated [`EncoderConfig`].
    #[must_use]
    pub const fn encoder_config(&self) -> &EncoderConfig {
        self.backbone.config()
    }

    /// Borrow the validated [`LabelConfig`].
    #[must_use]
    pub const fn label_config(&self) -> &LabelConfig {
        &self.label_config
    }

    /// Borrow the immutable lock-free head [`TrfEvalParams`].
    #[must_use]
    pub const fn head_params(&self) -> &TrfEvalParams {
        &self.head_params
    }

    /// Return the compute device hosting this model.
    #[must_use]
    pub const fn device(&self) -> TrfDevice {
        self.backbone.device()
    }

    /// Return the number of token labels.
    #[must_use]
    pub fn num_labels(&self) -> usize {
        self.label_config.num_labels()
    }

    /// Serialize encoder and token classification head weights deterministically into `safetensors` bytes.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        combine_encoder_and_head_safetensors(&self.backbone, &self.head_params)
    }

    /// Save this model as a local Hugging Face directory (`config.json` + `model.safetensors`).
    pub fn save_local_dir(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let cfg_json = combined_hf_config_json(self.backbone.config(), &self.label_config)?;
        fs::write(dir.join("config.json"), cfg_json)?;
        let bytes = self.to_safetensors_bytes()?;
        fs::write(dir.join("model.safetensors"), bytes)?;
        Ok(())
    }

    /// Run lock-free `&self` inference returning raw token logits of shape `[batch, seq_len, num_labels]`.
    pub fn predict_logits(
        &self,
        input_ids: &Ints2d,
        attention_mask: &Ints2d,
        token_type_ids: Option<&Ints2d>,
    ) -> Result<Floats3d> {
        let enc_out = self
            .backbone
            .forward_eval(input_ids, attention_mask, token_type_ids)?;
        let hidden_t = floats3d_to_tensor(&enc_out.last_hidden_state, self.device())?;
        let w = self
            .head_params
            .get("classifier.weight")
            .ok_or_else(|| SpacyError::Tensor(String::from("missing classifier.weight")))?;
        let b = self
            .head_params
            .get("classifier.bias")
            .ok_or_else(|| SpacyError::Tensor(String::from("missing classifier.bias")))?;
        let logits_t = linear_forward(&hidden_t, w, Some(b))?;
        let logits = tensor_to_floats3d(&logits_t)?;
        ensure_all_finite_f32(logits.as_slice()?, "token classification logits")?;
        Ok(logits)
    }

    /// Run lock-free `&self` inference returning per-token softmax probabilities of shape
    /// `[batch, seq_len, num_labels]`.
    pub fn predict_probabilities(
        &self,
        input_ids: &Ints2d,
        attention_mask: &Ints2d,
        token_type_ids: Option<&Ints2d>,
    ) -> Result<Floats3d> {
        let logits = self.predict_logits(input_ids, attention_mask, token_type_ids)?;
        let [batch, seq_len, num_labels] = logits.shape();
        let raw = logits.as_slice()?;
        let mut probs = Vec::with_capacity(raw.len());
        for token_idx in 0..(batch * seq_len) {
            let row = &raw[token_idx * num_labels..(token_idx + 1) * num_labels];
            probs.extend_from_slice(&softmax_row_f32(row)?);
        }
        Floats3d::from_vec(batch, seq_len, num_labels, probs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoders::EncoderArchitecture;

    fn tiny_encoder_cfg(arch: EncoderArchitecture, with_pooler: bool) -> EncoderConfig {
        let mut cfg = match arch {
            EncoderArchitecture::Bert => EncoderConfig::bert(32, 8, 2, 2, 16),
            EncoderArchitecture::Roberta
            | EncoderArchitecture::XlmRoberta
            | EncoderArchitecture::Camembert => {
                EncoderConfig::roberta_family(arch, 32, 8, 2, 2, 16)
            }
            EncoderArchitecture::Albert => EncoderConfig::albert(32, 6, 8, 2, 2, 16),
        };
        cfg.max_position_embeddings = 20;
        cfg.model_max_length = 16;
        cfg.hidden_dropout_prob = 0.0;
        cfg.attention_probs_dropout_prob = 0.0;
        cfg.has_pooler = with_pooler;
        cfg
    }

    #[test]
    fn label_config_validation_and_roundtrip() {
        let cfg = LabelConfig::from_labels(&["NEG", "POS"], ProblemType::SingleLabel).unwrap();
        assert_eq!(cfg.num_labels(), 2);
        assert_eq!(cfg.ordered_labels(), vec!["NEG", "POS"]);
        let json = cfg.to_hf_json().unwrap();
        let reparsed = LabelConfig::from_hf_json(&json).unwrap();
        assert_eq!(cfg, reparsed);

        // Reject empty id2label, zero num_labels, and non-contiguous indices
        assert!(matches!(
            LabelConfig::from_hf_json(r#"{"id2label":{}}"#),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            LabelConfig::from_hf_json(r#"{"num_labels":0,"id2label":{"0":"A"}}"#),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            LabelConfig::from_hf_json(r#"{"id2label":{"0":"A","2":"C"}}"#),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            LabelConfig::from_hf_json(r#"{"id2label":{"0":"A"},"problem_type":"bogus"}"#),
            Err(SpacyError::Config(_))
        ));
    }

    #[test]
    fn all_five_backbones_sequence_and_token_heads_roundtrip_and_reject_errors() {
        let ids = Ints2d::from_vec(2, 4, vec![2, 5, 6, 1, 3, 7, 1, 1]).unwrap();
        let mask = Ints2d::from_vec(2, 4, vec![1, 1, 1, 0, 1, 1, 0, 0]).unwrap();
        let seq_labels = LabelConfig::from_labels(
            &["NEGATIVE", "NEUTRAL", "POSITIVE"],
            ProblemType::SingleLabel,
        )
        .unwrap();
        let tok_labels =
            LabelConfig::from_labels(&["O", "B-PER", "I-PER", "B-ORG"], ProblemType::SingleLabel)
                .unwrap();

        let tmp_root =
            std::env::temp_dir().join(format!("spacy_trf_heads_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        for (idx, arch) in [
            EncoderArchitecture::Bert,
            EncoderArchitecture::Roberta,
            EncoderArchitecture::Albert,
            EncoderArchitecture::XlmRoberta,
            EncoderArchitecture::Camembert,
        ]
        .into_iter()
        .enumerate()
        {
            let with_pooler = matches!(
                arch,
                EncoderArchitecture::Bert | EncoderArchitecture::Albert
            );
            let enc_cfg = tiny_encoder_cfg(arch, with_pooler);

            // SequenceClassificationModel
            let seq_model = SequenceClassificationModel::from_config_random(
                enc_cfg.clone(),
                seq_labels.clone(),
                100 + idx as u64,
                TrfDevice::Cpu,
            )
            .unwrap();
            let logits = seq_model.predict_logits(&ids, &mask, None).unwrap();
            assert_eq!(logits.shape(), [2, 3]);
            let probs = seq_model
                .predict_scores(&ids, &mask, None, Some(ProblemType::SingleLabel))
                .unwrap();
            for row in 0..2 {
                let row_sum: f32 = (0..3).map(|c| probs.as_slice().unwrap()[row * 3 + c]).sum();
                assert!((row_sum - 1.0).abs() < 1e-5);
            }
            let multi = seq_model
                .predict_scores(&ids, &mask, None, Some(ProblemType::MultiLabel))
                .unwrap();
            assert!(
                multi
                    .as_slice()
                    .unwrap()
                    .iter()
                    .all(|&p| (0.0..=1.0).contains(&p))
            );
            let reg = seq_model
                .predict_scores(&ids, &mask, None, Some(ProblemType::Regression))
                .unwrap();
            assert_eq!(reg, logits);

            let seq_dir = tmp_root.join(format!("seq_{}", arch.model_type()));
            seq_model.save_local_dir(&seq_dir).unwrap();
            let reloaded_seq =
                SequenceClassificationModel::from_local_dir(&seq_dir, TrfDevice::Cpu).unwrap();
            assert_eq!(
                reloaded_seq.predict_logits(&ids, &mask, None).unwrap(),
                logits
            );

            // TokenClassificationModel
            let tok_model = TokenClassificationModel::from_config_random(
                enc_cfg,
                tok_labels.clone(),
                200 + idx as u64,
                TrfDevice::Cpu,
            )
            .unwrap();
            let tok_probs = tok_model.predict_probabilities(&ids, &mask, None).unwrap();
            assert_eq!(tok_probs.shape(), [2, 4, 4]);
            for pos in 0..8 {
                let s: f32 = (0..4)
                    .map(|c| tok_probs.as_slice().unwrap()[pos * 4 + c])
                    .sum();
                assert!((s - 1.0).abs() < 1e-5);
            }
            let tok_dir = tmp_root.join(format!("tok_{}", arch.model_type()));
            tok_model.save_local_dir(&tok_dir).unwrap();
            let reloaded_tok =
                TokenClassificationModel::from_local_dir(&tok_dir, TrfDevice::Cpu).unwrap();
            assert_eq!(
                reloaded_tok
                    .predict_probabilities(&ids, &mask, None)
                    .unwrap(),
                tok_probs
            );
        }

        // Reject pickle .bin file
        let bin_dir = tmp_root.join("pickle_seq");
        fs::create_dir_all(&bin_dir).unwrap();
        let cfg_json = combined_hf_config_json(
            &tiny_encoder_cfg(EncoderArchitecture::Bert, true),
            &seq_labels,
        )
        .unwrap();
        fs::write(bin_dir.join("config.json"), &cfg_json).unwrap();
        fs::write(bin_dir.join("pytorch_model.bin"), b"PK\x03\x04bad").unwrap();
        assert!(matches!(
            SequenceClassificationModel::from_local_dir(&bin_dir, TrfDevice::Cpu),
            Err(SpacyError::Serialization { .. })
        ));
        assert!(matches!(
            TokenClassificationModel::from_local_dir(&bin_dir, TrfDevice::Cpu),
            Err(SpacyError::Serialization { .. })
        ));

        // Reject missing head weights (encoder-only checkpoint)
        let enc_only = EncoderLoader::from_config_random(
            tiny_encoder_cfg(EncoderArchitecture::Bert, true),
            55,
            TrfDevice::Cpu,
        )
        .unwrap();
        let enc_bytes = enc_only.to_safetensors_bytes().unwrap();
        assert!(matches!(
            SequenceClassificationModel::from_configs_and_safetensors_bytes(
                enc_only.config().clone(),
                seq_labels.clone(),
                &enc_bytes,
                TrfDevice::Cpu,
            ),
            Err(SpacyError::Serialization { .. })
        ));

        // Reject shape mismatch in classifier weight
        let bad_store = TrfVarStore::new(TrfDevice::Cpu);
        for name in enc_only.eval_params().names() {
            bad_store
                .insert_tensor(name, enc_only.eval_params().get(name).unwrap())
                .unwrap();
        }
        bad_store
            .insert_floats2d("classifier.weight", &Floats2d::zeros(99, 8).unwrap())
            .unwrap();
        bad_store
            .insert_floats1d(
                "classifier.bias",
                &spacy_tensor::Floats1d::zeros(seq_labels.num_labels()),
            )
            .unwrap();
        let bad_bytes = bad_store.to_safetensors_bytes().unwrap();
        assert!(matches!(
            SequenceClassificationModel::from_configs_and_safetensors_bytes(
                enc_only.config().clone(),
                seq_labels,
                &bad_bytes,
                TrfDevice::Cpu,
            ),
            Err(SpacyError::Tensor(_))
        ));

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
