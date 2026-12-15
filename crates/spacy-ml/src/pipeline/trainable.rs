//! Shared [`TrainablePipeCore`], [`TrainablePipe`] trait, `cfg` JSON serialization helpers,
//! and strict label/initialization/dimension validation (`DQ-132`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, ensure_path, from_bytes_map, from_disk_dir,
    to_bytes_map, to_disk_dir,
};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::{json_dumps, json_loads};
use spacy_language::pipeline::{FactoryContext, Pipe};
use spacy_tensor::{CpuOps, Ops};

use crate::models::{builtin_registry_hub, resolve_model_from_section};
use crate::thinc::model::{Model, ModelContext, ThincValue};
use crate::thinc::random::Rng;

// DD:DQ-132 — Provide TrainablePipeCore and TrainablePipe: Pipe with deterministic 3-entry (cfg/vocab/model) exclude-filtered serialization and strict validation.

/// Neutral serde proxy converting [`ConfigValue`] to/from UTF-8 JSON without exposing `serde_json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum JsonProxy {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonProxy>),
    Object(BTreeMap<String, JsonProxy>),
}

impl JsonProxy {
    fn from_config_value(val: &ConfigValue) -> Self {
        match val {
            ConfigValue::Null => Self::Null,
            ConfigValue::Bool(b) => Self::Bool(*b),
            ConfigValue::Int(i) => Self::Int(*i),
            ConfigValue::Float(f) => Self::Float(*f),
            ConfigValue::String(s) => Self::String(s.clone()),
            ConfigValue::Array(items) => {
                Self::Array(items.iter().map(Self::from_config_value).collect())
            }
            ConfigValue::Section(sec) => Self::Object(
                sec.entries()
                    .iter()
                    .map(|(k, v)| (k.clone(), Self::from_config_value(v)))
                    .collect(),
            ),
        }
    }

    fn into_config_value(self) -> ConfigValue {
        match self {
            Self::Null => ConfigValue::Null,
            Self::Bool(b) => ConfigValue::Bool(b),
            Self::Int(i) => ConfigValue::Int(i),
            Self::Float(f) => ConfigValue::Float(f),
            Self::String(s) => ConfigValue::String(s),
            Self::Array(items) => {
                ConfigValue::Array(items.into_iter().map(Self::into_config_value).collect())
            }
            Self::Object(map) => {
                let mut sec = ConfigSection::new();
                for (k, v) in map {
                    sec.insert(k, v.into_config_value());
                }
                ConfigValue::Section(sec)
            }
        }
    }
}

/// Serialize a [`ConfigSection`] to deterministic UTF-8 JSON bytes matching spaCy component `cfg`.
pub fn cfg_section_to_json_bytes(cfg: &ConfigSection) -> Result<Vec<u8>> {
    let proxy: BTreeMap<String, JsonProxy> = cfg
        .entries()
        .iter()
        .map(|(k, v)| (k.clone(), JsonProxy::from_config_value(v)))
        .collect();
    let s = json_dumps(&proxy)?;
    Ok(s.into_bytes())
}

/// Deserialize deterministic UTF-8 JSON bytes into a [`ConfigSection`].
pub fn cfg_section_from_json_bytes(bytes: &[u8]) -> Result<ConfigSection> {
    let text = std::str::from_utf8(bytes).map_err(|err| SpacyError::Serialization {
        format: "json",
        message: format!("component cfg is not valid UTF-8: {err}"),
    })?;
    let proxy: BTreeMap<String, JsonProxy> = json_loads(text)?;
    let mut sec = ConfigSection::new();
    for (k, v) in proxy {
        sec.insert(k, v.into_config_value());
    }
    Ok(sec)
}

/// Check whether every parameter slot across `model`'s entire BFS tree has been allocated.
#[must_use]
pub fn all_params_allocated(model: &Model) -> bool {
    for path in model.bfs_paths() {
        if let Some(node) = model.node_at_path(&path)
            && node.params.values().any(Option::is_none)
        {
            return false;
        }
    }
    true
}

/// Resolve a component's `"model"` sub-section using `ctx.registry_hub()` or falling back to
/// [`builtin_registry_hub`], returning `default_builder()` when `"model"` is omitted.
pub fn resolve_component_model<F>(ctx: &FactoryContext<'_>, default_builder: F) -> Result<Model>
where
    F: FnOnce() -> Result<Model>,
{
    match ctx.pipe_cfg().get("model") {
        None | Some(ConfigValue::Null) => default_builder(),
        Some(ConfigValue::Section(sec)) => {
            if let Some(hub) = ctx.registry_hub() {
                resolve_model_from_section(sec, hub)
            } else {
                let fallback: RegistryHub = builtin_registry_hub()?;
                resolve_model_from_section(sec, &fallback)
            }
        }
        Some(other) => Err(SpacyError::Config(format!(
            "component '{}' expected a [model] section, got {other:?}",
            ctx.name()
        ))),
    }
}

/// Read an optional boolean parameter from `section`, validating type strictly.
pub fn cfg_opt_bool(section: &ConfigSection, key: &str, default: bool) -> Result<bool> {
    match section.get(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(b)) => Ok(*b),
        Some(other) => Err(SpacyError::Config(format!(
            "expected boolean for '{key}', got {other:?}"
        ))),
    }
}

/// Read an optional `f32` parameter from `section`, validating type strictly.
pub fn cfg_opt_f32(section: &ConfigSection, key: &str, default: f32) -> Result<f32> {
    match section.get(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(f)) => Ok(*f as f32),
        Some(ConfigValue::Int(i)) => Ok(*i as f32),
        Some(other) => Err(SpacyError::Config(format!(
            "expected float for '{key}', got {other:?}"
        ))),
    }
}

/// Read an optional `usize` parameter from `section`, validating type strictly.
pub fn cfg_opt_usize(
    section: &ConfigSection,
    key: &str,
    default: Option<usize>,
) -> Result<Option<usize>> {
    match section.get(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

/// Read an optional string parameter from `section`, validating type strictly.
pub fn cfg_opt_string(section: &ConfigSection, key: &str, default: &str) -> Result<String> {
    match section.get(key) {
        None | Some(ConfigValue::Null) => Ok(default.to_string()),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for '{key}', got {other:?}"
        ))),
    }
}

/// Validate a non-empty string label, returning `E187` if empty.
pub fn validate_non_empty_label(label: &str) -> Result<()> {
    if label.is_empty() {
        return Err(SpacyError::domain(
            "E187",
            "Only non-empty strings can be added as labels.",
        ));
    }
    Ok(())
}

/// Extract a string label list from `cfg["labels"]`, returning `E187` if malformed.
pub fn extract_string_labels_from_cfg(cfg: &ConfigSection) -> Result<Vec<String>> {
    match cfg.get("labels") {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => {
                        validate_non_empty_label(s)?;
                        out.push(s.clone());
                    }
                    other => {
                        return Err(SpacyError::domain(
                            "E187",
                            format!("Expected string label in cfg['labels'], got {other:?}."),
                        ));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::domain(
            "E187",
            format!("Expected array in cfg['labels'], got {other:?}."),
        )),
    }
}

/// Synchronize a `Vec<String>` label list into `cfg["labels"]`.
pub fn sync_string_labels_to_cfg(cfg: &mut ConfigSection, labels: &[String]) {
    let arr = labels
        .iter()
        .map(|s| ConfigValue::String(s.clone()))
        .collect();
    cfg.insert("labels", ConfigValue::Array(arr));
}

/// Reusable state container shared by all trainable neural pipeline components (`DQ-132`).
#[derive(Clone)]
pub struct TrainablePipeCore {
    vocab: Arc<Vocab>,
    model: Model,
    name: String,
    cfg: ConfigSection,
    ops: Arc<dyn Ops>,
    // DD:DQ-190 — Keep non-serialized rehearsal tutor model snapshot on TrainablePipeCore without changing wire format.
    rehearsal_model: Option<Model>,
}

impl std::fmt::Debug for TrainablePipeCore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainablePipeCore")
            .field("name", &self.name)
            .field("model", &self.model.name)
            .field("backend", &self.ops.backend_kind())
            .finish()
    }
}

impl TrainablePipeCore {
    /// Construct a new [`TrainablePipeCore`] using the default [`CpuOps::new`] backend.
    #[must_use]
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        cfg: ConfigSection,
    ) -> Self {
        Self {
            vocab,
            model,
            name: name.into(),
            cfg,
            ops: Arc::new(CpuOps::new()),
            rehearsal_model: None,
        }
    }

    /// Replace the [`Ops`] backend (for example, [`CpuOps::deterministic`] in tests).
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.ops = ops;
        self
    }

    /// Borrow the shared [`Vocab`].
    #[must_use]
    pub fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Borrow the underlying [`Model`].
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Mutably borrow the underlying [`Model`].
    #[must_use]
    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    /// Return the component instance name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Borrow the component's configuration section.
    #[must_use]
    pub fn cfg(&self) -> &ConfigSection {
        &self.cfg
    }

    /// Mutably borrow the component's configuration section.
    #[must_use]
    pub fn cfg_mut(&mut self) -> &mut ConfigSection {
        &mut self.cfg
    }

    /// Replace the component's configuration section.
    pub fn set_cfg(&mut self, cfg: ConfigSection) {
        self.cfg = cfg;
    }

    /// Borrow the [`Ops`] backend.
    #[must_use]
    pub fn ops(&self) -> &dyn Ops {
        self.ops.as_ref()
    }

    /// Clone the [`Arc<dyn Ops>`] handle (`DQ-190`).
    #[must_use]
    pub fn ops_arc(&self) -> Arc<dyn Ops> {
        Arc::clone(&self.ops)
    }

    /// Replace the [`Ops`] backend in place (`DQ-156`).
    pub fn set_ops(&mut self, ops: Arc<dyn Ops>) {
        self.ops = ops;
    }

    /// Borrow the optional non-serialized rehearsal tutor [`Model`] snapshot (`DQ-190`).
    #[must_use]
    pub fn rehearsal_model(&self) -> Option<&Model> {
        self.rehearsal_model.as_ref()
    }

    /// Set or clear the optional non-serialized rehearsal tutor [`Model`] snapshot (`DQ-190`).
    pub fn set_rehearsal_model(&mut self, model: Option<Model>) {
        self.rehearsal_model = model;
    }

    /// Snapshot the current [`Model`] as the non-serialized rehearsal tutor model (`DQ-190`).
    pub fn snapshot_rehearsal_model(&mut self) {
        self.rehearsal_model = Some(self.model.clone());
    }

    /// Initialize unset model dimensions and parameters deterministically using `seed`.
    pub fn initialize_model(&mut self, seed: u64) -> Result<()> {
        let ctx = ModelContext::new(self.ops.as_ref(), &[], false).with_seed(seed);
        let mut rng = Rng::seed_from_u64(seed);
        self.model.initialize(None, None, &ctx, &mut rng)
    }

    /// Initialize unset model dimensions and parameters using sample `docs` and optional `(x, y)` (`DQ-190`).
    pub fn initialize_model_with_samples(
        &mut self,
        docs: &[Doc],
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        seed: u64,
    ) -> Result<()> {
        // DD:DQ-190 — Provide sample-driven Model initialization helper for Layer 7 TrainableComponent::initialize.
        let ctx = ModelContext::new(self.ops.as_ref(), docs, false).with_seed(seed);
        let mut rng = Rng::seed_from_u64(seed);
        self.model.initialize(x, y, &ctx, &mut rng)
    }

    /// Verify that all model parameters have been allocated, returning `E143` if uninitialized.
    pub fn require_initialized(&self) -> Result<()> {
        if !all_params_allocated(&self.model) {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Component '{}' model has uninitialized parameters; initialize or load weights before inference.",
                    self.name
                ),
            ));
        }
        Ok(())
    }

    /// Verify that `n_labels > 0` and that the model's output dimension (if set) matches `expected_n_o`.
    pub fn require_labels_and_dim(&self, n_labels: usize, expected_n_o: usize) -> Result<()> {
        if n_labels == 0 {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Component '{}' has no labels registered; add labels or load a trained model before inference.",
                    self.name
                ),
            ));
        }
        if let Some(actual_n_o) = self.model.maybe_get_dim("nO")
            && actual_n_o != expected_n_o
        {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Component '{}' model output dimension nO={actual_n_o} does not match expected output size {expected_n_o}.",
                    self.name
                ),
            ));
        }
        Ok(())
    }

    /// Serialize standard `"cfg"`, `"vocab"`, `"model"` entries plus optional `extras` into MessagePack bytes.
    pub fn to_bytes_with_extras(
        &self,
        exclude: &[&str],
        extras: Vec<(&'static str, BytesGetter<'_>)>,
    ) -> Result<Vec<u8>> {
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("cfg", Box::new(|| cfg_section_to_json_bytes(&self.cfg)));
        getters.insert("vocab", Box::new(|| self.vocab.to_bytes(&[])));
        getters.insert("model", Box::new(|| self.model.to_bytes()));
        for (k, g) in extras {
            getters.insert(k, g);
        }
        to_bytes_map(&getters, exclude)
    }

    /// Deserialize standard `"cfg"`, `"vocab"`, `"model"` entries plus optional `extras` from MessagePack bytes.
    pub fn from_bytes_with_extras(
        &mut self,
        bytes: &[u8],
        exclude: &[&str],
        extras: Vec<(&'static str, BytesSetter<'_>)>,
    ) -> Result<()> {
        let vocab = Arc::clone(&self.vocab);
        let cfg_ref = &mut self.cfg;
        let model_ref = &mut self.model;

        let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
        setters.insert(
            "cfg",
            Box::new(move |b: &[u8]| {
                *cfg_ref = cfg_section_from_json_bytes(b)?;
                Ok(())
            }),
        );
        setters.insert("vocab", Box::new(move |b: &[u8]| vocab.from_bytes(b, &[])));
        setters.insert("model", Box::new(move |b: &[u8]| model_ref.from_bytes(b)));
        for (k, s) in extras {
            setters.insert(k, s);
        }
        from_bytes_map(bytes, &mut setters, exclude)
    }

    /// Serialize standard `"cfg"`, `"vocab"`, `"model"` entries plus optional `extras` to directory `path`.
    pub fn to_disk_with_extras(
        &self,
        path: impl AsRef<Path>,
        exclude: &[&str],
        extras: Vec<(&'static str, DiskWriter<'_>)>,
    ) -> Result<()> {
        let dir = ensure_path(path);
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "cfg",
            Box::new(|p: &Path| {
                let bytes = cfg_section_to_json_bytes(&self.cfg)?;
                fs::write(p, bytes)?;
                Ok(())
            }),
        );
        writers.insert("vocab", Box::new(|p: &Path| self.vocab.to_disk(p, &[])));
        writers.insert("model", Box::new(|p: &Path| self.model.to_disk(p)));
        for (k, w) in extras {
            writers.insert(k, w);
        }
        to_disk_dir(&dir, &writers, exclude)
    }

    /// Deserialize standard `"cfg"`, `"vocab"`, `"model"` entries plus optional `extras` from directory `path`.
    pub fn from_disk_with_extras(
        &mut self,
        path: impl AsRef<Path>,
        exclude: &[&str],
        extras: Vec<(&'static str, DiskReader<'_>)>,
    ) -> Result<()> {
        let dir = ensure_path(path);
        let vocab = Arc::clone(&self.vocab);
        let cfg_ref = &mut self.cfg;
        let model_ref = &mut self.model;

        let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
        readers.insert(
            "cfg",
            Box::new(move |p: &Path| {
                let bytes = fs::read(p)?;
                *cfg_ref = cfg_section_from_json_bytes(&bytes)?;
                Ok(())
            }),
        );
        readers.insert("vocab", Box::new(move |p: &Path| vocab.from_disk(p, &[])));
        readers.insert("model", Box::new(move |p: &Path| model_ref.from_disk(p)));
        for (k, r) in extras {
            readers.insert(k, r);
        }
        from_disk_dir(&dir, &mut readers, exclude)
    }
}

/// Common trait implemented by all trainable neural pipeline components (`DQ-132`).
///
/// Extends [`Pipe`] (`Send + Sync`) with read-only model/ops access and explicit `&mut self`
/// label management and deterministic initialization.
pub trait TrainablePipe: Pipe {
    /// Borrow the component's underlying [`Model`].
    fn model(&self) -> &Model;

    /// Mutably borrow the component's underlying [`Model`].
    fn model_mut(&mut self) -> &mut Model;

    /// Borrow the component's [`Ops`] backend.
    fn ops(&self) -> &dyn Ops;

    /// Replace the component's [`Ops`] backend in place (`DQ-156`).
    fn set_ops(&mut self, ops: Arc<dyn Ops>);

    /// Clone the component's [`Arc<dyn Ops>`] handle when available (`DQ-263`).
    fn ops_arc(&self) -> Option<Arc<dyn Ops>> {
        // DD:DQ-263 — Expose optional Arc<dyn Ops> cloning on TrainablePipe for external satellite EMA/training hooks.
        None
    }

    /// Register a new label, returning `1` if newly added or `0` if already present (`E187` on invalid label).
    fn add_label(&mut self, label: &str) -> Result<usize>;

    /// Return whether this component supports output-layer resizing when adding labels.
    fn is_resizable(&self) -> bool {
        true
    }

    /// Deterministically initialize unset model dimensions and parameters using `seed`.
    fn initialize(&mut self, seed: u64) -> Result<()>;
}
