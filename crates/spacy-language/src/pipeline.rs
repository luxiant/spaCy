//! Object-safe [`Pipe`] trait, component metadata ([`FactoryMeta`]), read-only
//! [`FactoryContext`], stateless [`FunctionPipe`], and explicit [`FactoryRegistry`]
//! (`DQ-72`, `DQ-73`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::util::{BytesGetter, ensure_path, to_bytes_map};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::pipe_analysis::validate_attrs;

// DD:DQ-72 — Define object-safe Pipe: Send + Sync trait with &mut Doc execution, batching, downcast, and exclude serialization.
// DD:DQ-73 — Provide global-singleton-free FactoryMeta, FactoryContext, FunctionPipe, and explicit &mut self FactoryRegistry.
// DD:DQ-41 — Follow exclude-filtered serialization contracts across pipeline components.

const SERIALIZATION_FORMAT: &str = "msgpack";

/// Object-safe interface implemented by all spaCy pipeline components.
///
/// Mutates [`Doc`] in place (`&mut Doc`) so callers retain ownership of the document
/// for error handling and diagnostics without cloning.
pub trait Pipe: Send + Sync {
    /// Return the component's instance name inside a pipeline.
    fn name(&self) -> &str;

    /// Apply this component to a single [`Doc`] in place.
    fn call(&self, doc: &mut Doc) -> Result<()>;

    /// Apply this component to a batch of [`Doc`] instances in place.
    ///
    /// Defaults to invoking [`Pipe::call`] sequentially for each document.
    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        for doc in docs {
            self.call(doc)?;
        }
        Ok(())
    }

    /// Return `true` if this component has trainable parameters.
    fn is_trainable(&self) -> bool {
        false
    }

    /// Return output label names exposed by this component (empty if none).
    fn labels(&self) -> Vec<String> {
        Vec::new()
    }

    /// Return the component's runtime configuration section, if any.
    fn cfg(&self) -> Option<ConfigSection> {
        None
    }

    /// Return `true` if this component supports binary/disk serialization.
    fn is_serializable(&self) -> bool {
        true
    }

    /// Serialize component state into an `exclude`-filtered MessagePack byte payload.
    ///
    /// Returns [`SpacyError::Serialization`] when [`Pipe::is_serializable`] is `false`.
    /// When serializable, the default implementation serializes `cfg()` under `"cfg"` if present,
    /// or returns an empty bundle when no configuration state is exposed.
    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        if !self.is_serializable() {
            return Err(SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: format!("pipeline component '{}' is not serializable", self.name()),
            });
        }
        let cfg_opt = self.cfg();
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        if let Some(ref cfg_sec) = cfg_opt {
            let rendered = config_section_to_cfg_str(cfg_sec)?;
            getters.insert("cfg", Box::new(move || msgpack_dumps(&rendered)));
        }
        to_bytes_map(&getters, exclude)
    }

    /// Deserialize component state from bytes produced by [`Pipe::to_bytes`].
    ///
    /// Returns [`SpacyError::Serialization`] when [`Pipe::is_serializable`] is `false`.
    /// When serializable, the default implementation validates the MessagePack bundle format.
    // Preserves spaCy's in-place deserialization API convention (F-1, DQ-72).
    #[allow(clippy::wrong_self_convention)]
    fn from_bytes(&mut self, bytes: &[u8], _exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: format!("pipeline component '{}' is not serializable", self.name()),
            });
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let _bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
        Ok(())
    }

    /// Persist component state to `path`.
    ///
    /// Defaults to writing [`Pipe::to_bytes`] to a single file at `path`; composite components
    /// may override this method to write a directory layout.
    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: format!("pipeline component '{}' is not serializable", self.name()),
            });
        }
        let dest = ensure_path(path);
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        let bytes = self.to_bytes(exclude)?;
        fs::write(&dest, bytes)?;
        Ok(())
    }

    /// Load component state from `path`.
    ///
    /// Defaults to reading a single binary file from `path` and delegating to [`Pipe::from_bytes`].
    // Preserves spaCy's in-place deserialization API convention (F-1, DQ-72).
    #[allow(clippy::wrong_self_convention)]
    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: format!("pipeline component '{}' is not serializable", self.name()),
            });
        }
        let src = ensure_path(path);
        let bytes = fs::read(&src)?;
        self.from_bytes(&bytes, exclude)
    }

    /// Upcast to `&dyn Any` for type-safe downcasting.
    fn as_any(&self) -> &dyn Any;

    /// Upcast to `&mut dyn Any` for type-safe mutable downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

fn config_section_to_cfg_str(section: &ConfigSection) -> Result<String> {
    let mut cfg = Config::new();
    cfg.root_mut()
        .insert("cfg", ConfigValue::Section(section.clone()));
    cfg.to_str()
}

/// Merge `overrides` recursively onto `defaults` using `spacy_infra::config::Config::merge`.
pub(crate) fn merge_config_sections(
    defaults: &ConfigSection,
    overrides: &ConfigSection,
) -> Result<ConfigSection> {
    let mut base_cfg = Config::new();
    base_cfg
        .root_mut()
        .insert("pipe", ConfigValue::Section(defaults.clone()));
    let mut over_cfg = Config::new();
    over_cfg
        .root_mut()
        .insert("pipe", ConfigValue::Section(overrides.clone()));
    let merged = base_cfg.merge(&over_cfg)?;
    Ok(merged.get_section("pipe")?.clone())
}

/// Metadata describing a registered component factory and its pipeline contract.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FactoryMeta {
    /// Registered factory name.
    pub factory: String,
    /// Default configuration parameters merged beneath user component config.
    pub default_config: ConfigSection,
    /// Attributes assigned by components created by this factory.
    pub assigns: Vec<String>,
    /// Attributes required from upstream components.
    pub requires: Vec<String>,
    /// Whether components from this factory alter tokenization.
    pub retokenizes: bool,
    /// Score names reported by this component during evaluation.
    pub scores: Vec<String>,
    /// Default score weights (`None` marks un-weighted/hidden scores).
    pub default_score_weights: BTreeMap<String, Option<f64>>,
}

impl FactoryMeta {
    /// Construct a [`FactoryMeta`] for `factory` with empty defaults.
    #[must_use]
    pub fn new(factory: impl Into<String>) -> Self {
        Self {
            factory: factory.into(),
            ..Self::default()
        }
    }

    /// Set `default_config` on this metadata builder.
    #[must_use]
    pub fn with_default_config(mut self, default_config: ConfigSection) -> Self {
        self.default_config = default_config;
        self
    }

    /// Set `assigns` attributes on this metadata builder.
    #[must_use]
    pub fn with_assigns<I, S>(mut self, assigns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.assigns = assigns.into_iter().map(Into::into).collect();
        self
    }

    /// Set `requires` attributes on this metadata builder.
    #[must_use]
    pub fn with_requires<I, S>(mut self, requires: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.requires = requires.into_iter().map(Into::into).collect();
        self
    }

    /// Set whether components from this factory retokenize documents.
    #[must_use]
    pub const fn with_retokenizes(mut self, retokenizes: bool) -> Self {
        self.retokenizes = retokenizes;
        self
    }

    /// Set explicit `scores` names on this metadata builder.
    #[must_use]
    pub fn with_scores<I, S>(mut self, scores: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.scores = scores.into_iter().map(Into::into).collect();
        self
    }

    /// Set `default_score_weights`, populating `scores` from its keys if `scores` is empty.
    #[must_use]
    pub fn with_default_score_weights(mut self, weights: BTreeMap<String, Option<f64>>) -> Self {
        if self.scores.is_empty() {
            self.scores = weights.keys().cloned().collect();
        }
        self.default_score_weights = weights;
        self
    }
}

/// Read-only instantiation context supplied to component factories without borrowing `Language`.
#[derive(Debug, Clone, Copy)]
pub struct FactoryContext<'a> {
    vocab: &'a Arc<Vocab>,
    lang: &'a str,
    name: &'a str,
    pipe_cfg: &'a ConfigSection,
    nlp_config: &'a Config,
    registry_hub: Option<&'a RegistryHub>,
}

impl<'a> FactoryContext<'a> {
    /// Construct a new read-only [`FactoryContext`] with no explicit [`RegistryHub`].
    #[must_use]
    pub const fn new(
        vocab: &'a Arc<Vocab>,
        lang: &'a str,
        name: &'a str,
        pipe_cfg: &'a ConfigSection,
        nlp_config: &'a Config,
    ) -> Self {
        Self {
            vocab,
            lang,
            name,
            pipe_cfg,
            nlp_config,
            registry_hub: None,
        }
    }

    /// Attach an optional [`RegistryHub`] for resolving `@architectures`, `@layers`, and `@misc`
    /// sub-blocks inside component configurations (`DQ-131`, `DQ-139`).
    #[must_use]
    pub const fn with_registry_hub(mut self, registry_hub: Option<&'a RegistryHub>) -> Self {
        self.registry_hub = registry_hub;
        self
    }

    /// Shared vocabulary for the target pipeline.
    #[must_use]
    pub const fn vocab(&self) -> &'a Arc<Vocab> {
        self.vocab
    }

    /// ISO language code of the target pipeline.
    #[must_use]
    pub const fn lang(&self) -> &'a str {
        self.lang
    }

    /// Instance name assigned to the component being created.
    #[must_use]
    pub const fn name(&self) -> &'a str {
        self.name
    }

    /// Merged component configuration (`default_config` overlaid with user config).
    #[must_use]
    pub const fn pipe_cfg(&self) -> &'a ConfigSection {
        self.pipe_cfg
    }

    /// Full pipeline [`Config`] snapshot.
    #[must_use]
    pub const fn nlp_config(&self) -> &'a Config {
        self.nlp_config
    }

    /// Optional [`RegistryHub`] supplied by the caller or `from_config` assembly.
    #[must_use]
    pub const fn registry_hub(&self) -> Option<&'a RegistryHub> {
        self.registry_hub
    }
}

type ComponentClosure = Arc<dyn Fn(&mut Doc) -> Result<()> + Send + Sync>;

/// Stateless closure-backed [`Pipe`] wrapper (`is_serializable() == false`).
#[derive(Clone)]
pub struct FunctionPipe {
    name: String,
    func: ComponentClosure,
}

impl fmt::Debug for FunctionPipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FunctionPipe")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl FunctionPipe {
    /// Wrap a stateless `Send + Sync` closure into a [`FunctionPipe`].
    #[must_use]
    pub fn new<F>(name: impl Into<String>, func: F) -> Self
    where
        F: Fn(&mut Doc) -> Result<()> + Send + Sync + 'static,
    {
        Self {
            name: name.into(),
            func: Arc::new(func),
        }
    }

    fn from_arc(name: impl Into<String>, func: ComponentClosure) -> Self {
        Self {
            name: name.into(),
            func,
        }
    }
}

impl Pipe for FunctionPipe {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        (self.func)(doc)
    }

    fn is_serializable(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

type PipeFactoryFn = Arc<dyn Fn(&FactoryContext<'_>) -> Result<Box<dyn Pipe>> + Send + Sync>;

#[derive(Clone)]
struct FactoryEntry {
    meta: FactoryMeta,
    factory: PipeFactoryFn,
}

/// Explicit, thread-safe registry of pipeline component factories without global singletons.
#[derive(Clone, Default)]
pub struct FactoryRegistry {
    entries: BTreeMap<String, FactoryEntry>,
}

impl fmt::Debug for FactoryRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        f.debug_struct("FactoryRegistry")
            .field("factories", &names)
            .finish()
    }
}

impl FactoryRegistry {
    /// Create an empty [`FactoryRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Create a [`FactoryRegistry`] initialized with Layer 4 built-in factories.
    #[must_use]
    pub fn with_builtins() -> Self {
        Self::new()
    }

    /// Register a new component factory under `name`.
    ///
    /// Validates `name` (empty/whitespace -> [`SpacyError::Registry`], contains `.` -> `E853`),
    /// validates `meta.assigns` and `meta.requires` via [`validate_attrs`], and rejects
    /// duplicates with [`SpacyError::Registry`].
    pub fn register_factory<F>(
        &mut self,
        name: impl Into<String>,
        meta: FactoryMeta,
        factory: F,
    ) -> Result<()>
    where
        F: Fn(&FactoryContext<'_>) -> Result<Box<dyn Pipe>> + Send + Sync + 'static,
    {
        let name = name.into();
        validate_factory_name(&name)?;
        if self.entries.contains_key(&name) {
            return Err(SpacyError::Registry(format!(
                "factory '{name}' is already registered"
            )));
        }
        let normalized_meta = normalize_and_validate_meta(&name, meta)?;
        self.entries.insert(
            name,
            FactoryEntry {
                meta: normalized_meta,
                factory: Arc::new(factory),
            },
        );
        Ok(())
    }

    /// Register or explicitly replace a component factory under `name`.
    ///
    /// Returns `Ok(true)` if an existing factory was replaced, or `Ok(false)` if newly added.
    pub fn register_factory_or_replace<F>(
        &mut self,
        name: impl Into<String>,
        meta: FactoryMeta,
        factory: F,
    ) -> Result<bool>
    where
        F: Fn(&FactoryContext<'_>) -> Result<Box<dyn Pipe>> + Send + Sync + 'static,
    {
        let name = name.into();
        validate_factory_name(&name)?;
        let normalized_meta = normalize_and_validate_meta(&name, meta)?;
        let replaced = self
            .entries
            .insert(
                name,
                FactoryEntry {
                    meta: normalized_meta,
                    factory: Arc::new(factory),
                },
            )
            .is_some();
        Ok(replaced)
    }

    /// Register a stateless function component under `name` wrapped in [`FunctionPipe`].
    pub fn register_component<F>(
        &mut self,
        name: impl Into<String>,
        meta: FactoryMeta,
        func: F,
    ) -> Result<()>
    where
        F: Fn(&mut Doc) -> Result<()> + Send + Sync + 'static,
    {
        let shared: ComponentClosure = Arc::new(func);
        self.register_factory(name, meta, move |ctx| {
            Ok(Box::new(FunctionPipe::from_arc(
                ctx.name(),
                Arc::clone(&shared),
            )))
        })
    }

    /// Register or explicitly replace a stateless function component under `name`.
    pub fn register_component_or_replace<F>(
        &mut self,
        name: impl Into<String>,
        meta: FactoryMeta,
        func: F,
    ) -> Result<bool>
    where
        F: Fn(&mut Doc) -> Result<()> + Send + Sync + 'static,
    {
        let shared: ComponentClosure = Arc::new(func);
        self.register_factory_or_replace(name, meta, move |ctx| {
            Ok(Box::new(FunctionPipe::from_arc(
                ctx.name(),
                Arc::clone(&shared),
            )))
        })
    }

    /// Return `true` if a factory named `name` is registered.
    #[must_use]
    pub fn has_factory(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Retrieve the [`FactoryMeta`] registered under `name`.
    ///
    /// Returns [`SpacyError::Domain`] (`E967`) if `name` is not registered.
    pub fn get_meta(&self, name: &str) -> Result<&FactoryMeta> {
        self.entries.get(name).map(|e| &e.meta).ok_or_else(|| {
            SpacyError::domain(
                "E967",
                format!("No factory meta information found for '{name}'."),
            )
        })
    }

    /// Return registered factory names in deterministic ascending order.
    #[must_use]
    pub fn factory_names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Return the number of registered factories.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no factories are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Instantiate a [`Pipe`] from `factory_name`, merging `meta.default_config` beneath `pipe_cfg`.
    ///
    /// Returns `(pipe, factory_meta, merged_config)` on success, or [`SpacyError::Domain`]
    /// (`E002`) when `factory_name` is not registered.
    pub fn create_pipe(
        &self,
        factory_name: &str,
        name: &str,
        vocab: &Arc<Vocab>,
        lang: &str,
        pipe_cfg: &ConfigSection,
        nlp_config: &Config,
    ) -> Result<(Box<dyn Pipe>, FactoryMeta, ConfigSection)> {
        self.create_pipe_with_hub(factory_name, name, vocab, lang, pipe_cfg, nlp_config, None)
    }

    /// Instantiate a [`Pipe`] from `factory_name` while forwarding an optional [`RegistryHub`]
    /// inside [`FactoryContext`] (`DQ-131`, `DQ-139`).
    #[allow(clippy::too_many_arguments)]
    pub fn create_pipe_with_hub(
        &self,
        factory_name: &str,
        name: &str,
        vocab: &Arc<Vocab>,
        lang: &str,
        pipe_cfg: &ConfigSection,
        nlp_config: &Config,
        registry_hub: Option<&RegistryHub>,
    ) -> Result<(Box<dyn Pipe>, FactoryMeta, ConfigSection)> {
        let Some(entry) = self.entries.get(factory_name) else {
            let opts = self.factory_names().join(", ");
            return Err(SpacyError::domain(
                "E002",
                format!(
                    "Can't find factory for '{factory_name}' for language ({lang}). Available factories: {opts}"
                ),
            ));
        };

        let merged_cfg = if entry.meta.default_config.is_empty() {
            pipe_cfg.clone()
        } else {
            merge_config_sections(&entry.meta.default_config, pipe_cfg)?
        };

        let ctx = FactoryContext::new(vocab, lang, name, &merged_cfg, nlp_config)
            .with_registry_hub(registry_hub);
        let pipe = (entry.factory)(&ctx)?;
        Ok((pipe, entry.meta.clone(), merged_cfg))
    }
}

fn validate_factory_name(name: &str) -> Result<()> {
    if name.is_empty() || name.trim() != name || name.chars().any(char::is_whitespace) {
        return Err(SpacyError::Registry(format!(
            "invalid factory name '{name}': must be non-empty without whitespace"
        )));
    }
    if name.contains('.') {
        return Err(SpacyError::domain(
            "E853",
            format!(
                "Unsupported component factory name '{name}'. The character '.' is not permitted in factory names."
            ),
        ));
    }
    Ok(())
}

fn normalize_and_validate_meta(name: &str, mut meta: FactoryMeta) -> Result<FactoryMeta> {
    validate_attrs(&meta.assigns)?;
    validate_attrs(&meta.requires)?;
    meta.factory = name.to_string();
    if meta.scores.is_empty() && !meta.default_score_weights.is_empty() {
        meta.scores = meta.default_score_weights.keys().cloned().collect();
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_file(label: &str) -> std::path::PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "spacy_lang_pipe_{label}_{}_{seq}.bin",
            std::process::id()
        ))
    }

    #[derive(Debug)]
    struct CountingPipe {
        name: String,
        tag: String,
    }

    impl Pipe for CountingPipe {
        fn name(&self) -> &str {
            &self.name
        }

        fn call(&self, doc: &mut Doc) -> Result<()> {
            doc.cats_mut().insert(self.tag.clone(), 1.0);
            Ok(())
        }

        fn labels(&self) -> Vec<String> {
            vec![self.tag.clone()]
        }

        fn cfg(&self) -> Option<ConfigSection> {
            let mut sec = ConfigSection::new();
            sec.insert("tag", ConfigValue::String(self.tag.clone()));
            Some(sec)
        }

        fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
            let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
            getters.insert("tag", Box::new(|| msgpack_dumps(&self.tag)));
            to_bytes_map(&getters, exclude)
        }

        fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
            let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
            if !exclude.contains(&"tag")
                && let Some(raw) = bundle.get("tag")
            {
                self.tag = msgpack_loads(raw)?;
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

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_object_safe(_: &dyn Pipe) {}

    #[test]
    fn pipe_trait_is_object_safe_and_send_sync() {
        assert_send_sync::<Box<dyn Pipe>>();
        assert_send_sync::<FunctionPipe>();
        assert_send_sync::<FactoryMeta>();
        assert_send_sync::<FactoryRegistry>();

        let p = FunctionPipe::new("noop", |_| Ok(()));
        assert_object_safe(&p);
    }

    #[test]
    fn function_pipe_runs_downcasts_and_rejects_serialization() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(Arc::clone(&vocab), &["hello"], None).unwrap();

        let mut pipe: Box<dyn Pipe> = Box::new(FunctionPipe::new("tagger_fn", |d| {
            d.cats_mut().insert(String::from("OK"), 1.0);
            Ok(())
        }));
        assert_eq!(pipe.name(), "tagger_fn");
        assert!(!pipe.is_serializable());
        assert!(!pipe.is_trainable());
        pipe.call(&mut doc).unwrap();
        assert_eq!(doc.cats().get("OK"), Some(&1.0));

        assert!(pipe.as_any().downcast_ref::<FunctionPipe>().is_some());
        assert!(pipe.as_any_mut().downcast_mut::<FunctionPipe>().is_some());

        assert!(matches!(
            pipe.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));
        assert!(matches!(
            pipe.from_bytes(&[], &[]),
            Err(SpacyError::Serialization { .. })
        ));
    }

    #[test]
    fn custom_serializable_pipe_roundtrips_bytes_and_disk() {
        let mut pipe = CountingPipe {
            name: String::from("counter"),
            tag: String::from("ALPHA"),
        };
        let bytes = pipe.to_bytes(&[]).unwrap();

        let mut restored = CountingPipe {
            name: String::from("counter"),
            tag: String::from("OLD"),
        };
        restored.from_bytes(&bytes, &["tag"]).unwrap();
        assert_eq!(restored.tag, "OLD");

        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.tag, "ALPHA");

        let file = temp_file("counting");
        pipe.tag = String::from("BETA");
        pipe.to_disk(&file, &[]).unwrap();
        restored.from_disk(&file, &[]).unwrap();
        assert_eq!(restored.tag, "BETA");
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn factory_registry_validates_names_attrs_duplicates_and_merges_default_config() {
        let mut reg = FactoryRegistry::with_builtins();
        assert!(reg.is_empty());

        // Invalid names
        assert!(matches!(
            reg.register_component("", FactoryMeta::new(""), |_| Ok(())),
            Err(SpacyError::Registry(_))
        ));
        assert!(matches!(
            reg.register_component("bad name", FactoryMeta::new("bad name"), |_| Ok(())),
            Err(SpacyError::Registry(_))
        ));
        assert_eq!(
            reg.register_component("a.b", FactoryMeta::new("a.b"), |_| Ok(()))
                .unwrap_err()
                .code(),
            Some("E853")
        );

        // Invalid attribute declaration rejected on registration
        assert_eq!(
            reg.register_component(
                "bad_attr",
                FactoryMeta::new("bad_attr").with_assigns(["span.label"]),
                |_| Ok(())
            )
            .unwrap_err()
            .code(),
            Some("E180")
        );

        let mut defaults = ConfigSection::new();
        defaults.insert("tag", ConfigValue::String(String::from("DEFAULT")));
        defaults.insert("threshold", ConfigValue::Float(0.5));
        let mut nested = ConfigSection::new();
        nested.insert("a", ConfigValue::Int(1));
        nested.insert("b", ConfigValue::Int(2));
        defaults.insert("nested", ConfigValue::Section(nested));

        let mut weights = BTreeMap::new();
        weights.insert(String::from("cats_f"), Some(1.0));
        let meta = FactoryMeta::new("ignored_override")
            .with_default_config(defaults)
            .with_assigns(["doc.cats"])
            .with_default_score_weights(weights);

        reg.register_factory("cat_pipe", meta.clone(), |ctx| {
            let tag = match ctx.pipe_cfg().get("tag") {
                Some(ConfigValue::String(s)) => s.clone(),
                _ => String::from("MISSING"),
            };
            Ok(Box::new(CountingPipe {
                name: ctx.name().to_string(),
                tag,
            }))
        })
        .unwrap();

        assert!(reg.has_factory("cat_pipe"));
        assert_eq!(reg.factory_names(), vec!["cat_pipe"]);
        assert_eq!(reg.get_meta("cat_pipe").unwrap().factory, "cat_pipe");
        assert_eq!(reg.get_meta("cat_pipe").unwrap().scores, vec!["cats_f"]);

        // Duplicate registration fails with Registry error
        assert!(matches!(
            reg.register_factory("cat_pipe", meta, |_| Err(SpacyError::InvalidInput(
                String::from("unused")
            ))),
            Err(SpacyError::Registry(_))
        ));

        // Missing factory meta -> E967; missing create_pipe -> E002
        assert_eq!(reg.get_meta("missing").unwrap_err().code(), Some("E967"));
        let vocab = Arc::new(Vocab::new());
        let nlp_cfg = Config::new();
        assert_eq!(
            reg.create_pipe(
                "missing",
                "missing",
                &vocab,
                "xx",
                &ConfigSection::new(),
                &nlp_cfg
            )
            .err()
            .unwrap()
            .code(),
            Some("E002")
        );

        // User config recursively overrides default_config
        let mut user_cfg = ConfigSection::new();
        user_cfg.insert("tag", ConfigValue::String(String::from("CUSTOM")));
        let mut user_nested = ConfigSection::new();
        user_nested.insert("b", ConfigValue::Int(99));
        user_cfg.insert("nested", ConfigValue::Section(user_nested));

        let (pipe, resolved_meta, merged_cfg) = reg
            .create_pipe("cat_pipe", "my_cat", &vocab, "xx", &user_cfg, &nlp_cfg)
            .unwrap();
        assert_eq!(resolved_meta.factory, "cat_pipe");
        assert_eq!(merged_cfg.get("threshold"), Some(&ConfigValue::Float(0.5)));
        assert_eq!(
            merged_cfg.get("tag"),
            Some(&ConfigValue::String(String::from("CUSTOM")))
        );
        match merged_cfg.get("nested") {
            Some(ConfigValue::Section(sec)) => {
                assert_eq!(sec.get("a"), Some(&ConfigValue::Int(1)));
                assert_eq!(sec.get("b"), Some(&ConfigValue::Int(99)));
            }
            other => panic!("expected merged nested section, got {other:?}"),
        }
        let concrete = pipe.as_any().downcast_ref::<CountingPipe>().unwrap();
        assert_eq!(concrete.name(), "my_cat");
        assert_eq!(concrete.tag, "CUSTOM");
    }
}
