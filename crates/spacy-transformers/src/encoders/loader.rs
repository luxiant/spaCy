//! Canonical `config.json` and `safetensors` checkpoint loader (`EncoderLoader`), strict
//! pickle `.bin` rejection (`rej:pickle-serialization`), deterministic offline random
//! initialization, and optional `hub` download delegation (`DQ-297`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use safetensors::tensor::SafeTensors;
use serde::Deserialize;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::json_loads;
use spacy_ml::thinc::random::Rng;

use crate::backend::{TrfDType, TrfDevice, TrfTensor, TrfVarStore};
use crate::encoders::config::{EncoderArchitecture, EncoderConfig};
use crate::encoders::model::{EncoderBackbone, expected_param_specs};
use crate::error::map_safetensors_err;

// DD:DQ-297 — Implement local config.json + safetensors/sharded index loader, prefix & gamma/beta normalization, strict missing/shape/NaN rejection, random init, and hub delegation.
// DD:rej:pickle-serialization — Reject PyTorch pickle .bin checkpoint files explicitly with SpacyError::Serialization.

const KNOWN_ARCH_PREFIXES: [&str; 6] = [
    "bert.",
    "roberta.",
    "albert.",
    "xlm_roberta.",
    "xlm-roberta.",
    "camembert.",
];

/// Canonical loader for [`EncoderBackbone`] from local directories, `safetensors` bytes,
/// deterministic synthetic initialization, or optional Hugging Face Hub (`DQ-297`).
#[derive(Debug, Clone, Copy, Default)]
pub struct EncoderLoader;

impl EncoderLoader {
    /// Load an [`EncoderBackbone`] from a local directory containing `config.json` and either
    /// `model.safetensors` or sharded `model.safetensors.index.json` (`DQ-297`).
    ///
    /// Rejects PyTorch pickle `.bin` files (`pytorch_model.bin`, `model.bin`) with
    /// [`SpacyError::Serialization`] and refuses missing required parameters, shape mismatches,
    /// or non-finite (`NaN`/`Inf`) weights without silent random fallback.
    pub fn from_local_dir(dir: impl AsRef<Path>, device: TrfDevice) -> Result<EncoderBackbone> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Err(SpacyError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("encoder directory '{}' does not exist", dir.display()),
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
        let config = EncoderConfig::from_hf_json(&config_str)?;

        let raw_tensors = load_dir_safetensors_raw(dir, device)?;

        Self::from_config_and_tensors(config, raw_tensors, device)
    }

    /// Reject loading a single checkpoint file if it is a `.bin`/`.pt`/`.pth` pickle file, or
    /// load a `.safetensors` file paired with `config`.
    pub fn from_config_and_file(
        config: EncoderConfig,
        weights_path: impl AsRef<Path>,
        device: TrfDevice,
    ) -> Result<EncoderBackbone> {
        let path = weights_path.as_ref();
        reject_pickle_extension(path)?;
        let bytes = fs::read(path)?;
        Self::from_config_and_safetensors_bytes(config, &bytes, device)
    }

    /// Build an [`EncoderBackbone`] from a validated [`EncoderConfig`] and raw `safetensors` bytes.
    pub fn from_config_and_safetensors_bytes(
        config: EncoderConfig,
        bytes: &[u8],
        device: TrfDevice,
    ) -> Result<EncoderBackbone> {
        let raw_tensors = read_safetensors_raw(bytes, device)?;
        Self::from_config_and_tensors(config, raw_tensors, device)
    }

    /// Build an [`EncoderBackbone`] with deterministic synthetic normal/unit-LayerNorm weights
    /// for offline CI testing and training from scratch (`DQ-297`).
    pub fn from_config_random(
        config: EncoderConfig,
        seed: u64,
        device: TrfDevice,
    ) -> Result<EncoderBackbone> {
        config.validate()?;
        let (required, optional) = expected_param_specs(&config);
        let mut rng = Rng::seed_from_u64(seed);
        let store = TrfVarStore::new(device);

        for (name, shape) in required {
            let tensor = init_param_tensor(&name, &shape, &mut rng, device)?;
            store.insert_tensor(&name, &tensor)?;
        }
        if config.has_pooler {
            for (name, shape) in optional {
                let tensor = init_param_tensor(&name, &shape, &mut rng, device)?;
                store.insert_tensor(&name, &tensor)?;
            }
        }
        EncoderBackbone::from_parts(config, store)
    }

    /// Save `backbone` as a standard local Hugging Face directory (`config.json` + `model.safetensors`).
    pub fn save_local_dir(backbone: &EncoderBackbone, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let cfg_json = backbone.config().to_hf_json()?;
        fs::write(dir.join("config.json"), cfg_json)?;
        backbone
            .var_store()
            .save_safetensors(dir.join("model.safetensors"))?;
        Ok(())
    }

    /// Download `config.json` and `safetensors` weights (single or sharded) from Hugging Face Hub
    /// via [`crate::backend::HfHubClient`] into the local cache and delegate to [`Self::from_local_dir`]
    /// (`hub` feature only, `DQ-297`).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub(
        repo_id: &str,
        revision: Option<&str>,
        device: TrfDevice,
    ) -> Result<EncoderBackbone> {
        Self::from_hf_hub_with_client(
            &crate::backend::HfHubClient::new(),
            repo_id,
            revision,
            device,
        )
    }

    /// Download files using an explicit [`crate::backend::HfHubClient`] and load via the canonical
    /// local `safetensors` path (`hub` feature only, `DQ-297`).
    #[cfg(feature = "hub")]
    pub fn from_hf_hub_with_client(
        client: &crate::backend::HfHubClient,
        repo_id: &str,
        revision: Option<&str>,
        device: TrfDevice,
    ) -> Result<EncoderBackbone> {
        let cfg_path = client.get_model_file_with_revision(repo_id, "config.json", revision)?;
        let config_str = fs::read_to_string(&cfg_path)?;
        let config = EncoderConfig::from_hf_json(&config_str)?;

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
                    let shard_names = parse_safetensors_index_shards(&idx_path)?;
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

        Self::from_config_and_tensors(config, raw_tensors, device)
    }

    pub(crate) fn from_config_and_tensors(
        config: EncoderConfig,
        raw_tensors: BTreeMap<String, TrfTensor>,
        device: TrfDevice,
    ) -> Result<EncoderBackbone> {
        config.validate()?;
        let (required, optional) = expected_param_specs(&config);

        let mut normalized: BTreeMap<String, TrfTensor> = BTreeMap::new();
        for (raw_key, tensor) in raw_tensors {
            if !tensor.is_all_finite()? {
                return Err(SpacyError::Tensor(format!(
                    "checkpoint tensor '{raw_key}' contains non-finite (NaN/Inf) values"
                )));
            }
            let norm = normalize_hf_param_key(&raw_key, config.architecture);
            if required.contains_key(&norm) || optional.contains_key(&norm) {
                normalized.insert(norm, tensor);
            }
        }

        let mut missing = Vec::new();
        let store = TrfVarStore::new(device);

        for (name, expected_shape) in &required {
            match normalized.get(name) {
                Some(tensor) => {
                    if tensor.shape() != *expected_shape {
                        return Err(SpacyError::Tensor(format!(
                            "encoder weight '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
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
                    "missing {} required encoder parameters: [{}]",
                    missing.len(),
                    missing.join(", ")
                ),
            });
        }

        let mut pooler_loaded = 0usize;
        for (name, expected_shape) in &optional {
            if let Some(tensor) = normalized.get(name) {
                if tensor.shape() != *expected_shape {
                    return Err(SpacyError::Tensor(format!(
                        "encoder pooler weight '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
                        tensor.shape()
                    )));
                }
                store.insert_tensor(name, tensor)?;
                pooler_loaded += 1;
            }
        }
        if pooler_loaded != 0 && pooler_loaded != optional.len() {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: String::from(
                    "partial pooler weights in checkpoint: both weight and bias are required",
                ),
            });
        }

        EncoderBackbone::from_parts(config, store)
    }
}

/// Normalize a Hugging Face parameter key by stripping known architecture prefixes
/// (`bert.`, `roberta.`, `albert.`, `xlm_roberta.`, `camembert.`), mapping legacy
/// `LayerNorm.gamma`/`beta` suffixes to `weight`/`bias`, and normalizing ALBERT pooler keys (`DQ-297`).
#[must_use]
pub fn normalize_hf_param_key(raw: &str, architecture: EncoderArchitecture) -> String {
    let mut key = raw.trim().to_string();
    let arch_prefix = format!("{}.", architecture.model_type());
    if let Some(rest) = key.strip_prefix(&arch_prefix) {
        key = rest.to_string();
    } else {
        for pref in KNOWN_ARCH_PREFIXES {
            if let Some(rest) = key.strip_prefix(pref) {
                key = rest.to_string();
                break;
            }
        }
    }
    if let Some(stem) = key.strip_suffix(".gamma") {
        key = format!("{stem}.weight");
    } else if let Some(stem) = key.strip_suffix(".beta") {
        key = format!("{stem}.bias");
    }
    if architecture.is_albert() {
        if key == "pooler.dense.weight" {
            key = String::from("pooler.weight");
        } else if key == "pooler.dense.bias" {
            key = String::from("pooler.bias");
        }
    }
    key
}

/// Reject `.bin`, `.pt`, `.pth`, and `.pkl` paths explicitly per `rej:pickle-serialization`.
pub(crate) fn reject_pickle_extension(path: &Path) -> Result<()> {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if matches!(lower.as_str(), "bin" | "pt" | "pth" | "pkl" | "pickle") {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: format!(
                    "refusing to load unsafe PyTorch/pickle file '{}'; only safetensors checkpoints are permitted",
                    path.display()
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn load_dir_safetensors_raw(
    dir: &Path,
    device: TrfDevice,
) -> Result<BTreeMap<String, TrfTensor>> {
    let single_st = dir.join("model.safetensors");
    let index_st = dir.join("model.safetensors.index.json");

    if single_st.is_file() {
        let bytes = fs::read(&single_st)?;
        read_safetensors_raw(&bytes, device)
    } else if index_st.is_file() {
        load_sharded_safetensors(dir, &index_st, device)
    } else {
        // Check for disallowed pickle checkpoints explicitly.
        for bin_name in [
            "pytorch_model.bin",
            "model.bin",
            "pytorch_model.bin.index.json",
        ] {
            if dir.join(bin_name).is_file() {
                return Err(SpacyError::Serialization {
                    format: "safetensors",
                    message: format!(
                        "refusing to load unsafe PyTorch pickle file '{bin_name}' in '{}'; convert weights to safetensors format",
                        dir.display()
                    ),
                });
            }
        }
        Err(SpacyError::Serialization {
            format: "safetensors",
            message: format!(
                "no 'model.safetensors' or 'model.safetensors.index.json' found in '{}'",
                dir.display()
            ),
        })
    }
}

pub(crate) fn read_safetensors_raw(
    bytes: &[u8],
    device: TrfDevice,
) -> Result<BTreeMap<String, TrfTensor>> {
    if bytes.is_empty() {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: String::from("safetensors payload is empty"),
        });
    }
    // Reject ZIP/PyTorch pickle magic bytes explicitly even if renamed.
    if bytes.len() >= 2 && (bytes[0..2] == *b"PK" || bytes[0] == 0x80) {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: String::from(
                "refusing to deserialize pickle/ZIP binary payload as safetensors",
            ),
        });
    }
    let st = SafeTensors::deserialize(bytes)
        .map_err(|err| map_safetensors_err("deserialize safetensors checkpoint", err))?;
    let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    names.sort();

    let mut out = BTreeMap::new();
    for name in names {
        let view = st
            .tensor(&name)
            .map_err(|err| map_safetensors_err("read tensor from safetensors", err))?;
        let dtype = TrfDType::from_safetensors(view.dtype())?;
        let tensor = TrfTensor::from_raw_le_bytes(view.data(), view.shape(), dtype, device)?;
        out.insert(name, tensor);
    }
    Ok(out)
}

#[derive(Deserialize)]
struct SafeTensorsIndexWire {
    weight_map: BTreeMap<String, String>,
}

pub(crate) fn parse_safetensors_index_shards(index_path: &Path) -> Result<Vec<String>> {
    let raw = fs::read_to_string(index_path)?;
    let parsed: SafeTensorsIndexWire = json_loads(&raw)?;
    let mut shards = BTreeSet::new();
    for shard in parsed.weight_map.values() {
        // Guard against path traversal in shard filenames.
        let shard_path = Path::new(shard);
        if shard.trim().is_empty()
            || shard_path.is_absolute()
            || shard_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: format!("invalid shard path '{shard}' in safetensors index"),
            });
        }
        reject_pickle_extension(shard_path)?;
        shards.insert(shard.clone());
    }
    if shards.is_empty() {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: String::from("safetensors index weight_map is empty"),
        });
    }
    Ok(shards.into_iter().collect())
}

pub(crate) fn load_sharded_safetensors(
    dir: &Path,
    index_path: &Path,
    device: TrfDevice,
) -> Result<BTreeMap<String, TrfTensor>> {
    let shards = parse_safetensors_index_shards(index_path)?;
    let mut combined = BTreeMap::new();
    for shard_name in shards {
        let shard_path: PathBuf = dir.join(&shard_name);
        if !shard_path.is_file() {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: format!(
                    "missing referenced safetensors shard '{}' in '{}'",
                    shard_name,
                    dir.display()
                ),
            });
        }
        let bytes = fs::read(&shard_path)?;
        for (k, v) in read_safetensors_raw(&bytes, device)? {
            combined.insert(k, v);
        }
    }
    Ok(combined)
}

pub(crate) fn init_param_tensor(
    name: &str,
    shape: &[usize],
    rng: &mut Rng,
    device: TrfDevice,
) -> Result<TrfTensor> {
    let elem_count: usize = shape.iter().product();
    let is_ln = name.contains("LayerNorm") || name.contains("layer_norm");
    let vals: Vec<f32> = if name.ends_with(".bias") {
        vec![0.0_f32; elem_count]
    } else if is_ln && name.ends_with(".weight") {
        vec![1.0_f32; elem_count]
    } else {
        // Deterministic Box-Muller normal(0, 0.02) matching BERT/RoBERTa/ALBERT initializer_range.
        let mut out = Vec::with_capacity(elem_count);
        while out.len() < elem_count {
            let u1 = rng.next_f64_unit().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.next_f64_unit();
            let r = (-2.0 * u1.ln()).sqrt() * 0.02;
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < elem_count {
                out.push((r * theta.sin()) as f32);
            }
        }
        out
    };

    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TrfTensor::from_raw_le_bytes(&bytes, shape, TrfDType::F32, device)
}
