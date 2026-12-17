//! Layer 4 [`Language`] pipeline orchestrator, execution engine, dynamic pipe control,
//! `Config` assembly, and `exclude`-filtered serialization.

pub mod config;
pub mod meta;
pub mod pipe_iter;
mod serialize;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vectors::Vectors;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;

use crate::defaults::LanguageDefaults;
use crate::diag::{emit_debug, emit_warning};
use crate::pipe_analysis::{PipeAnalysisReport, analyze_pipes, validate_attrs};
use crate::pipeline::{FactoryMeta, FactoryRegistry, Pipe};
use crate::tokenizer::{DocTokenizer, Tokenizer};

pub use config::FromConfigOptions;
pub use meta::{LanguageMeta, VectorsMetaInfo};
pub use pipe_iter::{PipeIter, PipeOptions, PipeTuplesIter};

// DD:DQ-74 — Separate &self Send + Sync inference from &mut self pipeline mutation without a top-level lock.
// DD:DQ-75 — Implement make_doc (E088), call, process_doc, error_handler, disable_pipes/enable_pipes, and panic-safe with_select_pipes.
// DD:DQ-76 — Expose PipePosition/AddPipeOptions dynamic pipeline CRUD while keeping Layer 7 training methods out of Layer 4.
// DD:DQ-79 — Synchronize Language.config and LanguageMeta automatically on every pipeline mutation and restore on scope exit.
// DD:DQ-122 — Expose VectorsFactory wrapper for [nlp.vectors] registry resolution and live VectorsMetaInfo sync.
// DD:DQ-231 — Store Language tokenizer as Box<dyn DocTokenizer> with polymorphic accessors, downcast helpers, and set_doc_tokenizer.
// DD:DQ-232 — Expose DocTokenizerFactory alongside TokenizerFactory for polymorphic [nlp.tokenizer] resolution.

/// Default maximum input character length (`1_000_000`) enforced by [`Language::make_doc`].
pub const DEFAULT_MAX_LENGTH: usize = 1_000_000;

/// Default batch size (`1000`) used by [`Language::pipe`].
pub const DEFAULT_BATCH_SIZE: usize = 1000;

type ErrorHandlerFn = Arc<dyn Fn(&str, &dyn Pipe, &[Doc], &SpacyError) -> Result<()> + Send + Sync>;

/// Error handling strategy invoked when a pipeline component fails during execution.
///
/// [`ErrorHandler::Default`] immediately propagates the component error. A custom handler
/// receives `(pipe_name, pipe, offending_docs, err)`: returning `Err(e)` propagates `e`,
/// while returning `Ok(())` marks the failure as recovered and allows execution to continue.
#[derive(Clone, Default)]
pub enum ErrorHandler {
    /// Propagate component errors immediately without swallowing them.
    #[default]
    Default,
    /// Custom recovery or logging handler.
    Custom(ErrorHandlerFn),
}

impl fmt::Debug for ErrorHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => f.write_str("ErrorHandler::Default"),
            Self::Custom(_) => f.write_str("ErrorHandler::Custom(<fn>)"),
        }
    }
}

impl ErrorHandler {
    /// Construct a custom [`ErrorHandler`] from a `Send + Sync` closure.
    #[must_use]
    pub fn custom<F>(func: F) -> Self
    where
        F: Fn(&str, &dyn Pipe, &[Doc], &SpacyError) -> Result<()> + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(func))
    }
}

/// Target component reference for [`PipePosition::Before`] and [`PipePosition::After`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipeTarget {
    /// Reference an existing component by name.
    Name(String),
    /// Reference an existing component by zero-based index.
    Index(usize),
}

impl From<&str> for PipeTarget {
    fn from(name: &str) -> Self {
        Self::Name(name.to_string())
    }
}

impl From<String> for PipeTarget {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

impl From<usize> for PipeTarget {
    fn from(index: usize) -> Self {
        Self::Index(index)
    }
}

/// Insertion position for [`Language::add_pipe`] and [`Language::add_pipe_instance`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PipePosition {
    /// Insert at index `0`.
    First,
    /// Append at the end of the pipeline (default).
    #[default]
    Last,
    /// Insert directly before the specified target component.
    Before(PipeTarget),
    /// Insert directly after the specified target component.
    After(PipeTarget),
}

/// Options controlling component instantiation and placement in [`Language::add_pipe`].
#[derive(Debug, Clone, Default)]
pub struct AddPipeOptions {
    /// Optional unique instance name (defaults to `factory_name`).
    pub name: Option<String>,
    /// Pipeline insertion position (defaults to [`PipePosition::Last`]).
    pub position: PipePosition,
    /// User configuration merged over `FactoryMeta::default_config`.
    pub config: ConfigSection,
}

impl AddPipeOptions {
    /// Create default [`AddPipeOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the component instance name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set the pipeline insertion position.
    #[must_use]
    pub fn with_position(mut self, position: PipePosition) -> Self {
        self.position = position;
        self
    }

    /// Set the component configuration section.
    #[must_use]
    pub fn with_config(mut self, config: ConfigSection) -> Self {
        self.config = config;
        self
    }
}

type TokenizerFactoryFn =
    Arc<dyn Fn(&LanguageDefaults, Arc<Vocab>) -> Result<Tokenizer> + Send + Sync>;

/// Public newtype wrapper registered in `RegistryHub` under `"tokenizers"` for custom
/// `[nlp.tokenizer]` `@tokenizers` resolution.
#[derive(Clone)]
pub struct TokenizerFactory(TokenizerFactoryFn);

impl fmt::Debug for TokenizerFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TokenizerFactory(<fn>)")
    }
}

impl TokenizerFactory {
    /// Wrap a tokenizer constructor closure for `RegistryHub` registration.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&LanguageDefaults, Arc<Vocab>) -> Result<Tokenizer> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Invoke the wrapped tokenizer constructor.
    pub fn call(&self, defaults: &LanguageDefaults, vocab: Arc<Vocab>) -> Result<Tokenizer> {
        (self.0)(defaults, vocab)
    }
}

/// Public newtype wrapper registered in `RegistryHub` under `"tokenizers"` for polymorphic
/// `[nlp.tokenizer]` `@tokenizers` resolution.
// Preserves the exact public tuple signature required by DQ-232.
#[allow(clippy::type_complexity)]
#[derive(Clone)]
pub struct DocTokenizerFactory(
    pub Arc<dyn Fn(&LanguageDefaults, Arc<Vocab>) -> Result<Box<dyn DocTokenizer>> + Send + Sync>,
);

impl fmt::Debug for DocTokenizerFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DocTokenizerFactory(<fn>)")
    }
}

impl DocTokenizerFactory {
    /// Wrap a polymorphic [`DocTokenizer`] constructor closure for `RegistryHub` registration.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&LanguageDefaults, Arc<Vocab>) -> Result<Box<dyn DocTokenizer>>
            + Send
            + Sync
            + 'static,
    {
        Self(Arc::new(func))
    }

    /// Invoke the wrapped polymorphic tokenizer constructor.
    pub fn call(
        &self,
        defaults: &LanguageDefaults,
        vocab: Arc<Vocab>,
    ) -> Result<Box<dyn DocTokenizer>> {
        (self.0)(defaults, vocab)
    }
}

type VectorsFactoryFn = Arc<dyn Fn(&Arc<Vocab>) -> Result<Vectors> + Send + Sync>;

/// Public newtype wrapper registered in `RegistryHub` under `"vectors"` for custom
/// `[nlp.vectors]` `@vectors` resolution.
#[derive(Clone)]
pub struct VectorsFactory(VectorsFactoryFn);

impl fmt::Debug for VectorsFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VectorsFactory(<fn>)")
    }
}

impl VectorsFactory {
    /// Wrap a vectors constructor closure for `RegistryHub` registration.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&Arc<Vocab>) -> Result<Vectors> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Invoke the wrapped vectors constructor.
    pub fn call(&self, vocab: &Arc<Vocab>) -> Result<Vectors> {
        (self.0)(vocab)
    }
}

type BeforeCreationFn = Arc<dyn Fn(LanguageDefaults) -> Result<LanguageDefaults> + Send + Sync>;

/// Public newtype wrapper registered in `RegistryHub` under `"callbacks"` for `[nlp] before_creation`.
#[derive(Clone)]
pub struct BeforeCreationCallback(BeforeCreationFn);

impl fmt::Debug for BeforeCreationCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BeforeCreationCallback(<fn>)")
    }
}

impl BeforeCreationCallback {
    /// Wrap a `before_creation` callback closure for `RegistryHub` registration.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(LanguageDefaults) -> Result<LanguageDefaults> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Execute the wrapped `before_creation` callback.
    pub fn call(&self, defaults: LanguageDefaults) -> Result<LanguageDefaults> {
        (self.0)(defaults)
    }
}

type LanguageCallbackFn = Arc<dyn Fn(Language) -> Result<Language> + Send + Sync>;

/// Public newtype wrapper registered in `RegistryHub` under `"callbacks"` for
/// `[nlp] after_creation` and `[nlp] after_pipeline_creation`.
#[derive(Clone)]
pub struct LanguageCallback(LanguageCallbackFn);

impl fmt::Debug for LanguageCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LanguageCallback(<fn>)")
    }
}

impl LanguageCallback {
    /// Wrap an `after_creation` or `after_pipeline_creation` callback closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(Language) -> Result<Language> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Execute the wrapped language lifecycle callback.
    pub fn call(&self, nlp: Language) -> Result<Language> {
        (self.0)(nlp)
    }
}

pub(crate) struct PipeEntry {
    pub(crate) name: String,
    pub(crate) pipe: Box<dyn Pipe>,
    pub(crate) meta: FactoryMeta,
    pub(crate) config: ConfigSection,
}

/// Panic-safe RAII guard restoring `disabled`, `config`, and `meta` when exiting
/// [`Language::with_select_pipes`].
struct SelectPipesGuard<'a> {
    lang: &'a mut Language,
    saved_disabled: BTreeSet<String>,
    saved_config: Config,
    saved_meta: LanguageMeta,
}

impl Drop for SelectPipesGuard<'_> {
    fn drop(&mut self) {
        self.lang.disabled = std::mem::take(&mut self.saved_disabled);
        self.lang.config = std::mem::take(&mut self.saved_config);
        self.lang.meta = std::mem::take(&mut self.saved_meta);
    }
}

/// Text-processing pipeline orchestrator holding a [`Vocab`], tokenizer, and ordered [`Pipe`] components.
///
/// Corresponds to Python `spacy.language.Language`.
///
/// # Thread Safety & Determinism
///
/// Inference and read queries borrow `&self` and satisfy `Send + Sync`, allowing
/// `Arc<Language>` sharing across threads without a top-level lock. Pipeline
/// mutations (`add_pipe`, `remove_pipe`, `disable_pipes`) require `&mut self`.
///
/// # Differences from Upstream
///
/// - Uses explicit [`Language::call`] instead of Python `__call__`.
/// - Multi-worker streaming via [`Language::pipe_with_options`] uses OS threads
///   inside one process rather than Python `multiprocessing`.
///
/// # Examples
///
/// ```rust
/// use spacy_language::blank;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("xx")?;
/// let doc = nlp.call("Hello world.")?;
/// assert_eq!(doc.len(), 3);
/// # Ok(())
/// # }
/// ```
pub struct Language {
    pub(crate) lang: String,
    pub(crate) vocab: Arc<Vocab>,
    pub(crate) tokenizer: Box<dyn DocTokenizer>,
    pub(crate) components: Vec<PipeEntry>,
    pub(crate) disabled: BTreeSet<String>,
    pub(crate) config: Config,
    pub(crate) meta: LanguageMeta,
    pub(crate) max_length: usize,
    pub(crate) batch_size: usize,
    pub(crate) factories: FactoryRegistry,
    pub(crate) error_handler: ErrorHandler,
}

impl fmt::Debug for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Language")
            .field("lang", &self.lang)
            .field("components", &self.component_names())
            .field("disabled", &self.disabled())
            .field("max_length", &self.max_length)
            .field("batch_size", &self.batch_size)
            .finish_non_exhaustive()
    }
}

impl Language {
    /// Construct a new [`Language`] pipeline from `defaults`, creating a fresh [`Vocab`] and [`Tokenizer`].
    pub fn new(defaults: &LanguageDefaults) -> Result<Self> {
        let vocab = defaults.create_vocab()?;
        Self::from_defaults_with_vocab(defaults, vocab)
    }

    /// Construct a new [`Language`] pipeline from `defaults` bound to an existing shared `vocab`.
    ///
    /// Returns [`SpacyError::Domain`] (`E150`) if both `defaults.lang` and `vocab.lang()`
    /// are non-empty and disagree.
    pub fn from_defaults_with_vocab(
        defaults: &LanguageDefaults,
        vocab: Arc<Vocab>,
    ) -> Result<Self> {
        if !defaults.lang.is_empty() && !vocab.lang().is_empty() && defaults.lang != vocab.lang() {
            return Err(SpacyError::domain(
                "E150",
                format!(
                    "The language of the `nlp` object and the `vocab` should be the same, but found '{}' and '{}' respectively.",
                    defaults.lang,
                    vocab.lang()
                ),
            ));
        }

        let lang_code = if !defaults.lang.is_empty() {
            defaults.lang.clone()
        } else {
            vocab.lang().to_string()
        };
        let tokenizer: Box<dyn DocTokenizer> =
            Box::new(defaults.create_tokenizer(Arc::clone(&vocab))?);
        let meta = LanguageMeta::for_lang(&lang_code);

        let mut nlp = Self::from_parts(
            lang_code,
            vocab,
            tokenizer,
            defaults.config.clone(),
            meta,
            DEFAULT_BATCH_SIZE,
            FactoryRegistry::with_builtins(),
        );
        nlp.sync_config_and_meta();
        Ok(nlp)
    }

    pub(crate) fn from_parts(
        lang: String,
        vocab: Arc<Vocab>,
        tokenizer: Box<dyn DocTokenizer>,
        config: Config,
        meta: LanguageMeta,
        batch_size: usize,
        factories: FactoryRegistry,
    ) -> Self {
        let mut nlp = Self {
            lang,
            vocab,
            tokenizer,
            components: Vec::new(),
            disabled: BTreeSet::new(),
            config,
            meta,
            max_length: DEFAULT_MAX_LENGTH,
            batch_size,
            factories,
            error_handler: ErrorHandler::Default,
        };
        nlp.sync_meta_dynamic_fields();
        nlp
    }

    /// Assemble a [`Language`] pipeline from a spaCy v3 [`Config`] with default options.
    pub fn from_config(config: &Config) -> Result<Self> {
        Self::from_config_with_options(config, FromConfigOptions::default())
    }

    /// Assemble a [`Language`] pipeline from a spaCy v3 [`Config`] and explicit [`FromConfigOptions`].
    pub fn from_config_with_options(
        config: &Config,
        options: FromConfigOptions<'_>,
    ) -> Result<Self> {
        config::assemble_from_config(config, options)
    }

    /// Load a complete pipeline from a saved directory by reading `meta.json` and `config.cfg`,
    /// assembling components, and loading persisted state (`E052`, `E053`, `E054`).
    pub fn load_from_disk(path: impl AsRef<Path>, options: FromConfigOptions<'_>) -> Result<Self> {
        serialize::load_language_from_disk(path, options)
    }

    // -------------------------------------------------------------------------
    // Read-only accessors (&self)
    // -------------------------------------------------------------------------

    /// Return the ISO language code of this pipeline.
    #[must_use]
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Return a shared reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return a shared reference to the active [`DocTokenizer`].
    #[must_use]
    pub fn tokenizer(&self) -> &dyn DocTokenizer {
        self.tokenizer.as_ref()
    }

    /// Return a shared reference to the built-in [`Tokenizer`] if currently installed.
    #[must_use]
    pub fn default_tokenizer(&self) -> Option<&Tokenizer> {
        self.tokenizer.as_any().downcast_ref::<Tokenizer>()
    }

    /// Downcast the active tokenizer to concrete type `&T`.
    #[must_use]
    pub fn tokenizer_as<T: 'static>(&self) -> Option<&T> {
        self.tokenizer.as_any().downcast_ref::<T>()
    }

    /// Return a shared reference to the synchronized [`LanguageMeta`].
    #[must_use]
    pub const fn meta(&self) -> &LanguageMeta {
        &self.meta
    }

    /// Return a shared reference to the synchronized spaCy v3 [`Config`].
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// Return the maximum permitted input character length enforced by [`Language::make_doc`].
    #[must_use]
    pub const fn max_length(&self) -> usize {
        self.max_length
    }

    /// Return the default batch size used by [`Language::pipe`].
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Return a shared reference to this pipeline's [`FactoryRegistry`].
    #[must_use]
    pub const fn factories(&self) -> &FactoryRegistry {
        &self.factories
    }

    /// Return active (non-disabled) pipeline component names in execution order.
    #[must_use]
    pub fn pipe_names(&self) -> Vec<&str> {
        self.components
            .iter()
            .filter(|e| !self.disabled.contains(&e.name))
            .map(|e| e.name.as_str())
            .collect()
    }

    /// Return all pipeline component names (both active and disabled) in pipeline order.
    #[must_use]
    pub fn component_names(&self) -> Vec<&str> {
        self.components.iter().map(|e| e.name.as_str()).collect()
    }

    /// Return disabled component names in pipeline order.
    #[must_use]
    pub fn disabled(&self) -> Vec<&str> {
        self.components
            .iter()
            .filter(|e| self.disabled.contains(&e.name))
            .map(|e| e.name.as_str())
            .collect()
    }

    /// Return a deterministic map from component name to factory name.
    #[must_use]
    pub fn pipe_factories(&self) -> BTreeMap<String, String> {
        self.components
            .iter()
            .map(|e| (e.name.clone(), e.meta.factory.clone()))
            .collect()
    }

    /// Return a deterministic map of component labels keyed by component name.
    #[must_use]
    pub fn pipe_labels(&self) -> BTreeMap<String, Vec<String>> {
        self.components
            .iter()
            .map(|e| (e.name.clone(), e.pipe.labels()))
            .collect()
    }

    /// Return `true` if `name` is currently an active pipeline component (`name in nlp.pipe_names`).
    #[must_use]
    pub fn has_pipe(&self, name: &str) -> bool {
        self.components
            .iter()
            .any(|e| e.name == name && !self.disabled.contains(&e.name))
    }

    /// Return `true` if `name` exists in the pipeline (whether active or disabled).
    #[must_use]
    pub fn has_component(&self, name: &str) -> bool {
        self.components.iter().any(|e| e.name == name)
    }

    /// Retrieve a shared reference to the component named `name` (`E001` if absent).
    pub fn get_pipe(&self, name: &str) -> Result<&dyn Pipe> {
        self.components
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.pipe.as_ref())
            .ok_or_else(|| self.missing_component_err(name))
    }

    /// Retrieve and downcast a shared reference to the component named `name` to `&T`.
    pub fn get_pipe_as<T: Pipe + 'static>(&self, name: &str) -> Result<&T> {
        let pipe = self.get_pipe(name)?;
        pipe.as_any().downcast_ref::<T>().ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "component '{name}' does not match requested type '{}'",
                std::any::type_name::<T>()
            ))
        })
    }

    /// Retrieve the [`FactoryMeta`] for component `name` (`E967` if absent).
    pub fn get_pipe_meta(&self, name: &str) -> Result<&FactoryMeta> {
        self.components
            .iter()
            .find(|e| e.name == name)
            .map(|e| &e.meta)
            .ok_or_else(|| {
                SpacyError::domain(
                    "E967",
                    format!("No component meta information found for '{name}'."),
                )
            })
    }

    /// Retrieve the stored [`ConfigSection`] for component `name` (`E960` if absent).
    pub fn get_pipe_config(&self, name: &str) -> Result<&ConfigSection> {
        self.components
            .iter()
            .find(|e| e.name == name)
            .map(|e| &e.config)
            .ok_or_else(|| {
                SpacyError::domain(
                    "E960",
                    format!("No config data found for component '{name}'."),
                )
            })
    }

    /// Analyze active pipeline components for attribute assignments and unmet requirements.
    pub fn analyze_pipes(&self, warn: bool) -> Result<PipeAnalysisReport> {
        let active: Vec<(&str, &FactoryMeta)> = self
            .components
            .iter()
            .filter(|e| !self.disabled.contains(&e.name))
            .map(|e| (e.name.as_str(), &e.meta))
            .collect();
        analyze_pipes(&active, warn)
    }

    // -------------------------------------------------------------------------
    // Mutable accessors (&mut self)
    // -------------------------------------------------------------------------

    /// Return a mutable reference to the active [`DocTokenizer`].
    pub fn tokenizer_mut(&mut self) -> &mut dyn DocTokenizer {
        self.tokenizer.as_mut()
    }

    /// Return a mutable reference to the built-in [`Tokenizer`] if currently installed.
    pub fn default_tokenizer_mut(&mut self) -> Option<&mut Tokenizer> {
        self.tokenizer.as_any_mut().downcast_mut::<Tokenizer>()
    }

    /// Downcast the active tokenizer to concrete mutable type `&mut T`.
    pub fn tokenizer_mut_as<T: 'static>(&mut self) -> Option<&mut T> {
        self.tokenizer.as_any_mut().downcast_mut::<T>()
    }

    /// Replace the active tokenizer with a concrete built-in [`Tokenizer`].
    pub fn set_tokenizer(&mut self, tokenizer: Tokenizer) {
        self.tokenizer = Box::new(tokenizer);
    }

    /// Replace the active tokenizer with any [`DocTokenizer`] implementation.
    pub fn set_doc_tokenizer(&mut self, tokenizer: Box<dyn DocTokenizer>) {
        self.tokenizer = tokenizer;
    }

    /// Return a mutable reference to [`LanguageMeta`].
    pub fn meta_mut(&mut self) -> &mut LanguageMeta {
        &mut self.meta
    }

    /// Return a mutable reference to the pipeline [`Config`].
    pub fn config_mut(&mut self) -> &mut Config {
        &mut self.config
    }

    /// Return a mutable reference to this pipeline's [`FactoryRegistry`].
    pub fn factories_mut(&mut self) -> &mut FactoryRegistry {
        &mut self.factories
    }

    /// Update the maximum permitted input character length.
    pub fn set_max_length(&mut self, max_length: usize) {
        self.max_length = max_length;
    }

    /// Update the default batch size and synchronize `[nlp] batch_size`.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `batch_size == 0`.
    pub fn set_batch_size(&mut self, batch_size: usize) -> Result<()> {
        if batch_size == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "batch_size must be greater than 0",
            )));
        }
        self.batch_size = batch_size;
        self.sync_config_and_meta();
        Ok(())
    }

    /// Set the pipeline [`ErrorHandler`].
    pub fn set_error_handler(&mut self, handler: ErrorHandler) {
        self.error_handler = handler;
    }

    /// Retrieve a mutable reference to the component named `name` (`E001` if absent).
    pub fn get_pipe_mut(&mut self, name: &str) -> Result<&mut dyn Pipe> {
        let idx = self
            .components
            .iter()
            .position(|e| e.name == name)
            .ok_or_else(|| self.missing_component_err(name))?;
        Ok(self.components[idx].pipe.as_mut())
    }

    /// Retrieve and downcast a mutable reference to the component named `name` to `&mut T`.
    pub fn get_pipe_mut_as<T: Pipe + 'static>(&mut self, name: &str) -> Result<&mut T> {
        let pipe = self.get_pipe_mut(name)?;
        pipe.as_any_mut().downcast_mut::<T>().ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "component '{name}' does not match requested type '{}'",
                std::any::type_name::<T>()
            ))
        })
    }

    // -------------------------------------------------------------------------
    // Execution engine (&self)
    // -------------------------------------------------------------------------

    /// Tokenize `text` into a [`Doc`] after enforcing `max_length` (character count -> `E088`).
    pub fn make_doc(&self, text: &str) -> Result<Doc> {
        let char_len = text.chars().count();
        if char_len > self.max_length {
            return Err(SpacyError::domain(
                "E088",
                format!(
                    "Text of length {char_len} exceeds maximum of {}. The limit is in number of characters.",
                    self.max_length
                ),
            ));
        }
        self.tokenizer.tokenize(text)
    }

    /// Tokenizes `text` and executes all active pipeline components in order.
    ///
    /// Corresponds to Python `nlp(text)`.
    ///
    /// # Arguments
    ///
    /// - `text`: Input UTF-8 string whose length must not exceed [`Language::max_length`].
    ///
    /// # Errors
    ///
    /// Returns `E088` if `text.len()` exceeds `max_length`, or any error raised by
    /// the tokenizer or an active pipeline component.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use spacy_language::blank;
    ///
    /// # fn main() -> spacy_infra::error::Result<()> {
    /// let nlp = blank("xx")?;
    /// let doc = nlp.call("Rust NLP.")?;
    /// assert_eq!(doc.text(), "Rust NLP.");
    /// # Ok(())
    /// # }
    /// ```
    pub fn call(&self, text: &str) -> Result<Doc> {
        let doc = self.make_doc(text)?;
        self.process_doc(doc)
    }

    /// Run all active pipeline components over an existing [`Doc`].
    pub fn process_doc(&self, doc: Doc) -> Result<Doc> {
        self.process_doc_with_disable(doc, &[])
    }

    /// Tokenize `text` and run active pipeline components while skipping names listed in `disable`.
    ///
    /// Unknown names in `disable` are ignored, matching Python spaCy's `nlp(text, disable=...)`.
    pub fn call_with_disable(&self, text: &str, disable: &[&str]) -> Result<Doc> {
        let doc = self.make_doc(text)?;
        self.process_doc_with_disable(doc, disable)
    }

    /// Run active pipeline components over `doc` while skipping names listed in `disable`.
    pub fn process_doc_with_disable(&self, mut doc: Doc, disable: &[&str]) -> Result<Doc> {
        for entry in &self.components {
            if self.disabled.contains(&entry.name) || disable.contains(&entry.name.as_str()) {
                continue;
            }
            if let Err(err) = entry.pipe.call(&mut doc) {
                self.handle_pipe_error(
                    &entry.name,
                    entry.pipe.as_ref(),
                    std::slice::from_ref(&doc),
                    err,
                )?;
            }
        }
        Ok(doc)
    }

    pub(crate) fn handle_pipe_error(
        &self,
        pipe_name: &str,
        pipe: &dyn Pipe,
        docs: &[Doc],
        err: SpacyError,
    ) -> Result<()> {
        match &self.error_handler {
            ErrorHandler::Default => Err(err),
            ErrorHandler::Custom(handler) => handler(pipe_name, pipe, docs, &err),
        }
    }

    // -------------------------------------------------------------------------
    // Batch streaming (&self)
    // -------------------------------------------------------------------------

    /// Lazily process an iterator of texts using default [`PipeOptions`].
    pub fn pipe<'a, I, S>(&'a self, texts: I) -> PipeIter<'a, I::IntoIter>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.pipe_with_options(texts, PipeOptions::default())
    }

    /// Lazily process an iterator of texts using explicit [`PipeOptions`] (including `n_process`).
    pub fn pipe_with_options<'a, I, S>(
        &'a self,
        texts: I,
        options: PipeOptions,
    ) -> PipeIter<'a, I::IntoIter>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        PipeIter::new(self, texts.into_iter(), options)
    }

    /// Lazily process an iterator of `(text, context)` pairs, preserving input order and context values.
    pub fn pipe_tuples<'a, I, S, C>(
        &'a self,
        items: I,
        options: PipeOptions,
    ) -> PipeTuplesIter<'a, I::IntoIter, C>
    where
        I: IntoIterator<Item = (S, C)>,
        S: AsRef<str>,
    {
        PipeTuplesIter::new(self, items.into_iter(), options)
    }

    // -------------------------------------------------------------------------
    // Temporary disabling & scoped selection (&mut self)
    // -------------------------------------------------------------------------

    /// Disable a single pipeline component by name (`E001` if absent).
    pub fn disable_pipe(&mut self, name: &str) -> Result<()> {
        if !self.has_component(name) {
            return Err(self.missing_component_err(name));
        }
        self.disabled.insert(name.to_string());
        self.sync_config_and_meta();
        Ok(())
    }

    /// Enable a single previously disabled pipeline component (`E001` if absent).
    pub fn enable_pipe(&mut self, name: &str) -> Result<()> {
        if !self.has_component(name) {
            return Err(self.missing_component_err(name));
        }
        self.disabled.remove(name);
        self.sync_config_and_meta();
        Ok(())
    }

    /// Disable one or more pipeline components atomically (`E001` if any name is absent).
    ///
    /// Returns the list of component names that transitioned from active to disabled.
    pub fn disable_pipes(&mut self, names: &[&str]) -> Result<Vec<String>> {
        for &name in names {
            if !self.has_component(name) {
                return Err(self.missing_component_err(name));
            }
        }
        let mut newly_disabled = Vec::new();
        for &name in names {
            if self.disabled.insert(name.to_string()) {
                newly_disabled.push(name.to_string());
            }
        }
        self.sync_config_and_meta();
        Ok(newly_disabled)
    }

    /// Enable one or more pipeline components atomically (`E001` if any name is absent).
    pub fn enable_pipes(&mut self, names: &[&str]) -> Result<()> {
        for &name in names {
            if !self.has_component(name) {
                return Err(self.missing_component_err(name));
            }
        }
        for &name in names {
            self.disabled.remove(name);
        }
        self.sync_config_and_meta();
        Ok(())
    }

    /// Temporarily select active components for the duration of closure `f`, restoring
    /// `disabled`, `config`, and `meta` via an RAII `Drop` guard even if `f` panics.
    ///
    /// Enforces `E991` (both `enable` and `disable` are `None`), `E001` (unknown component),
    /// and `E992` (conflicting `enable` and `disable` arguments).
    pub fn with_select_pipes<R>(
        &mut self,
        enable: Option<&[&str]>,
        disable: Option<&[&str]>,
        f: impl FnOnce(&Language) -> R,
    ) -> Result<R> {
        if enable.is_none() && disable.is_none() {
            return Err(SpacyError::domain(
                "E991",
                String::from(
                    "The function `nlp.select_pipes` should be called with either a `disable` argument or an `enable` argument.",
                ),
            ));
        }

        if let Some(en) = enable {
            for &name in en {
                if !self.has_component(name) {
                    return Err(self.missing_component_err(name));
                }
            }
        }
        if let Some(dis) = disable {
            for &name in dis {
                if !self.has_component(name) {
                    return Err(self.missing_component_err(name));
                }
            }
        }

        let active_names: Vec<String> = self.pipe_names().into_iter().map(str::to_string).collect();
        let to_disable: Vec<String> = match enable {
            Some(en) => {
                let en_set: BTreeSet<&str> = en.iter().copied().collect();
                let computed: Vec<String> = active_names
                    .iter()
                    .filter(|n| !en_set.contains(n.as_str()))
                    .cloned()
                    .collect();
                if let Some(dis) = disable {
                    let dis_set: BTreeSet<&str> = dis.iter().copied().collect();
                    let computed_set: BTreeSet<&str> =
                        computed.iter().map(String::as_str).collect();
                    if dis_set != computed_set {
                        return Err(SpacyError::domain(
                            "E992",
                            format!(
                                "The function `select_pipes` was called with `enable`={en:?} and `disable`={dis:?} but that information is conflicting for the `nlp` pipeline with components {active_names:?}."
                            ),
                        ));
                    }
                }
                computed
            }
            None => match disable {
                Some(dis) => dis.iter().map(|s| (*s).to_string()).collect(),
                None => Vec::new(),
            },
        };

        let saved_disabled = self.disabled.clone();
        let saved_config = self.config.clone();
        let saved_meta = self.meta.clone();

        let guard = SelectPipesGuard {
            lang: self,
            saved_disabled,
            saved_config,
            saved_meta,
        };

        for name in to_disable {
            guard.lang.disabled.insert(name);
        }
        guard.lang.sync_config_and_meta();

        let output = f(guard.lang);
        drop(guard);
        Ok(output)
    }

    // -------------------------------------------------------------------------
    // Dynamic pipeline CRUD (&mut self)
    // -------------------------------------------------------------------------

    /// Instantiates a component from `factory_name` and inserts it into the pipeline.
    ///
    /// Corresponds to Python `nlp.add_pipe(factory_name, name=..., before=..., after=..., first=..., last=..., config=...)`.
    ///
    /// # Errors
    ///
    /// Rejects duplicate names (`E007`), unknown factories (`E002`), missing
    /// `Before`/`After` targets (`E001`), and out-of-range indices (`E959`). Emits
    /// `[W119]` and ignores any `"name"` key placed inside `options.config`.
    ///
    /// # Differences from Upstream
    ///
    /// Accepts a typed [`AddPipeOptions`] builder rather than keyword arguments.
    pub fn add_pipe(&mut self, factory_name: &str, options: AddPipeOptions) -> Result<&dyn Pipe> {
        self.add_pipe_with_hub(factory_name, options, None)
    }

    /// Instantiate a component from `factory_name` while forwarding an optional [`RegistryHub`]
    /// into [`crate::pipeline::FactoryContext`] for `@architectures`/`@layers`/`@misc` resolution.
    pub fn add_pipe_with_hub(
        &mut self,
        factory_name: &str,
        mut options: AddPipeOptions,
        registry_hub: Option<&RegistryHub>,
    ) -> Result<&dyn Pipe> {
        let name = options.name.unwrap_or_else(|| factory_name.to_string());
        if self.has_component(&name) {
            return Err(self.duplicate_component_err(&name));
        }

        if let Some(val) = options.config.remove("name") {
            emit_warning(
                "W119",
                &format!(
                    "Overriding pipe name in `config` is not supported. Ignoring override '{val:?}'."
                ),
            );
        }

        let insert_idx = self.resolve_insert_index(&options.position)?;
        let (pipe, meta, merged_cfg) = self.factories.create_pipe_with_hub(
            factory_name,
            &name,
            &self.vocab,
            &self.lang,
            &options.config,
            &self.config,
            registry_hub,
        )?;

        self.components.insert(
            insert_idx,
            PipeEntry {
                name,
                pipe,
                meta,
                config: merged_cfg,
            },
        );
        self.sync_config_and_meta();
        emit_debug("language.add_pipe", "Added component to pipeline.");
        Ok(self.components[insert_idx].pipe.as_ref())
    }

    /// Insert a pre-constructed [`Pipe`] instance directly into the pipeline.
    ///
    /// Validates `meta.assigns` and `meta.requires`, checks for duplicate name (`E007`),
    /// resolves `position` (`E001`/`E959`), and synchronizes `config` and `meta`.
    pub fn add_pipe_instance(
        &mut self,
        name: impl Into<String>,
        pipe: Box<dyn Pipe>,
        mut meta: FactoryMeta,
        position: PipePosition,
    ) -> Result<()> {
        let name = name.into();
        if self.has_component(&name) {
            return Err(self.duplicate_component_err(&name));
        }
        validate_attrs(&meta.assigns)?;
        validate_attrs(&meta.requires)?;
        if meta.factory.is_empty() {
            meta.factory = name.clone();
        }
        if meta.scores.is_empty() && !meta.default_score_weights.is_empty() {
            meta.scores = meta.default_score_weights.keys().cloned().collect();
        }

        let insert_idx = self.resolve_insert_index(&position)?;
        let pipe_cfg = match pipe.cfg() {
            Some(cfg) => cfg,
            None => ConfigSection::new(),
        };
        self.components.insert(
            insert_idx,
            PipeEntry {
                name,
                pipe,
                meta,
                config: pipe_cfg,
            },
        );
        self.sync_config_and_meta();
        Ok(())
    }

    /// Copy a component from `source` into `self` under `new_name` (emits `[W113]` if vectors differ).
    pub fn add_pipe_from_source(
        &mut self,
        source_name: &str,
        source: &mut Language,
        new_name: Option<&str>,
    ) -> Result<()> {
        let target_name = new_name.unwrap_or(source_name);
        config::copy_component_from_source(self, source, source_name, target_name, true)
    }

    /// Remove and return the component named `name` (`E001` if absent).
    pub fn remove_pipe(&mut self, name: &str) -> Result<(String, Box<dyn Pipe>)> {
        let idx = self
            .components
            .iter()
            .position(|e| e.name == name)
            .ok_or_else(|| self.missing_component_err(name))?;
        let removed = self.components.remove(idx);
        self.disabled.remove(name);
        self.remove_initialize_component_entry(name);
        self.sync_config_and_meta();
        Ok((removed.name, removed.pipe))
    }

    /// Replace an existing component named `name` in place using `factory_name` and `config`.
    ///
    /// Instantiates the replacement before mutating the pipeline so failures leave the
    /// existing pipeline intact (`E001` if `name` absent, `E002` if `factory_name` absent).
    pub fn replace_pipe(
        &mut self,
        name: &str,
        factory_name: &str,
        mut config: ConfigSection,
    ) -> Result<&dyn Pipe> {
        let idx = self
            .components
            .iter()
            .position(|e| e.name == name)
            .ok_or_else(|| self.missing_component_err(name))?;

        if let Some(val) = config.remove("name") {
            emit_warning(
                "W119",
                &format!(
                    "Overriding pipe name in `config` is not supported. Ignoring override '{val:?}'."
                ),
            );
        }

        let (pipe, meta, merged_cfg) = self.factories.create_pipe(
            factory_name,
            name,
            &self.vocab,
            &self.lang,
            &config,
            &self.config,
        )?;

        self.components[idx] = PipeEntry {
            name: name.to_string(),
            pipe,
            meta,
            config: merged_cfg,
        };
        self.sync_config_and_meta();
        Ok(self.components[idx].pipe.as_ref())
    }

    /// Rename an existing pipeline component from `old_name` to `new_name`.
    ///
    /// Returns `E001` if `old_name` is absent and `E007` if `new_name` already exists.
    pub fn rename_pipe(&mut self, old_name: &str, new_name: &str) -> Result<()> {
        let idx = self
            .components
            .iter()
            .position(|e| e.name == old_name)
            .ok_or_else(|| self.missing_component_err(old_name))?;
        if self.has_component(new_name) {
            return Err(self.duplicate_component_err(new_name));
        }

        self.components[idx].name = new_name.to_string();
        if self.disabled.remove(old_name) {
            self.disabled.insert(new_name.to_string());
        }
        self.rename_initialize_component_entry(old_name, new_name);
        self.sync_config_and_meta();
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Serialization (DQ-80)
    // -------------------------------------------------------------------------

    /// Serialize pipeline state (`meta.json`, `config.cfg`, `vocab`, `tokenizer`, and
    /// serializable components) into an `exclude`-filtered MessagePack bundle.
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        serialize::language_to_bytes(self, exclude)
    }

    /// Restore pipeline state from a MessagePack bundle in explicit dependency order
    /// (`config.cfg` -> `meta.json` -> `vocab` -> `tokenizer` -> serializable components).
    pub fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        serialize::language_from_bytes(self, bytes, exclude)
    }

    /// Persist pipeline state into directory `path` using `exclude` filtering.
    pub fn to_disk(&self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        serialize::language_to_disk(self, path, exclude)
    }

    /// Load pipeline state from directory `path` in explicit dependency order
    /// (`config.cfg` -> `meta.json` -> `vocab` -> `tokenizer` -> serializable components).
    pub fn from_disk(&mut self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        serialize::language_from_disk(self, path, exclude)
    }

    // -------------------------------------------------------------------------
    // Internal helpers & synchronization (DQ-79)
    // -------------------------------------------------------------------------

    fn resolve_insert_index(&self, position: &PipePosition) -> Result<usize> {
        match position {
            PipePosition::First => Ok(0),
            PipePosition::Last => Ok(self.components.len()),
            PipePosition::Before(PipeTarget::Name(target)) => self
                .components
                .iter()
                .position(|e| e.name == *target)
                .ok_or_else(|| self.missing_component_err(target)),
            PipePosition::After(PipeTarget::Name(target)) => self
                .components
                .iter()
                .position(|e| e.name == *target)
                .map(|i| i + 1)
                .ok_or_else(|| self.missing_component_err(target)),
            PipePosition::Before(PipeTarget::Index(idx)) => {
                if *idx >= self.components.len() {
                    let opts = self.component_names().join(", ");
                    return Err(SpacyError::domain(
                        "E959",
                        format!(
                            "Can't insert component before index {idx}. Existing components: [{opts}]"
                        ),
                    ));
                }
                Ok(*idx)
            }
            PipePosition::After(PipeTarget::Index(idx)) => {
                if *idx >= self.components.len() {
                    let opts = self.component_names().join(", ");
                    return Err(SpacyError::domain(
                        "E959",
                        format!(
                            "Can't insert component after index {idx}. Existing components: [{opts}]"
                        ),
                    ));
                }
                Ok(*idx + 1)
            }
        }
    }

    fn missing_component_err(&self, name: &str) -> SpacyError {
        let opts = self.component_names().join(", ");
        SpacyError::domain(
            "E001",
            format!("No component '{name}' found in pipeline. Available names: [{opts}]"),
        )
    }

    fn duplicate_component_err(&self, name: &str) -> SpacyError {
        let opts = self.component_names().join(", ");
        SpacyError::domain(
            "E007",
            format!("'{name}' already exists in pipeline. Existing names: [{opts}]"),
        )
    }

    fn remove_initialize_component_entry(&mut self, name: &str) {
        if let Some(ConfigValue::Section(init_sec)) = self.config.root_mut().get_mut("initialize")
            && let Some(ConfigValue::Section(comps)) = init_sec.get_mut("components")
        {
            comps.remove(name);
        }
    }

    fn rename_initialize_component_entry(&mut self, old_name: &str, new_name: &str) {
        if let Some(ConfigValue::Section(init_sec)) = self.config.root_mut().get_mut("initialize")
            && let Some(ConfigValue::Section(comps)) = init_sec.get_mut("components")
            && let Some(val) = comps.remove(old_name)
        {
            comps.insert(new_name, val);
        }
    }

    pub(crate) fn sync_config_and_meta(&mut self) {
        // 1. Synchronize [nlp] section.
        let pipeline_vals: Vec<ConfigValue> = self
            .components
            .iter()
            .map(|e| ConfigValue::String(e.name.clone()))
            .collect();
        let disabled_vals: Vec<ConfigValue> = self
            .components
            .iter()
            .filter(|e| self.disabled.contains(&e.name))
            .map(|e| ConfigValue::String(e.name.clone()))
            .collect();

        if !matches!(self.config.root().get("nlp"), Some(ConfigValue::Section(_))) {
            self.config
                .root_mut()
                .insert("nlp", ConfigValue::Section(ConfigSection::new()));
        }
        if let Some(ConfigValue::Section(nlp_sec)) = self.config.root_mut().get_mut("nlp") {
            let lang_val = if self.lang.is_empty() {
                ConfigValue::Null
            } else {
                ConfigValue::String(self.lang.clone())
            };
            nlp_sec.insert("lang", lang_val);
            nlp_sec.insert("pipeline", ConfigValue::Array(pipeline_vals));
            nlp_sec.insert("disabled", ConfigValue::Array(disabled_vals));
            nlp_sec.insert(
                "batch_size",
                ConfigValue::Int(i64::try_from(self.batch_size).unwrap_or(i64::MAX)),
            );
        }

        // 2. Synchronize [components] section.
        let mut comps_sec = ConfigSection::new();
        for entry in &self.components {
            let mut pipe_sec = entry.config.clone();
            pipe_sec.insert("factory", ConfigValue::String(entry.meta.factory.clone()));
            comps_sec.insert(entry.name.clone(), ConfigValue::Section(pipe_sec));
        }
        self.config
            .root_mut()
            .insert("components", ConfigValue::Section(comps_sec));

        // 3. Synchronize [training] score_weights if [training] section exists.
        if let Some(ConfigValue::Section(training_sec)) = self.config.root_mut().get_mut("training")
        {
            let mut combined: BTreeMap<String, Option<f64>> = BTreeMap::new();
            for entry in &self.components {
                for (k, v) in &entry.meta.default_score_weights {
                    combined.insert(k.clone(), *v);
                }
            }
            if let Some(ConfigValue::Section(prev_sec)) = training_sec.get("score_weights") {
                for (k, v) in prev_sec.entries() {
                    match v {
                        ConfigValue::Null => {
                            combined.insert(k.clone(), None);
                        }
                        ConfigValue::Float(f) => {
                            combined.insert(k.clone(), Some(*f));
                        }
                        ConfigValue::Int(i) => {
                            combined.insert(k.clone(), Some(*i as f64));
                        }
                        _ => {}
                    }
                }
            }
            let weight_sum: f64 = combined.values().flatten().copied().sum();
            let mut weights_sec = ConfigSection::new();
            for (k, v) in combined {
                let cv = match v {
                    None => ConfigValue::Null,
                    Some(w) if w != 0.0 && weight_sum > 0.0 => {
                        let normalized = ((w / weight_sum) * 100.0).round() / 100.0;
                        ConfigValue::Float(normalized)
                    }
                    Some(w) => ConfigValue::Float(w),
                };
                weights_sec.insert(k, cv);
            }
            training_sec.insert("score_weights", ConfigValue::Section(weights_sec));
        }

        // 4. Synchronize LanguageMeta dynamic fields.
        self.sync_meta_dynamic_fields();
    }

    pub(crate) fn sync_meta_dynamic_fields(&mut self) {
        if self.meta.lang.is_empty() {
            self.meta.lang = if !self.vocab.lang().is_empty() {
                self.vocab.lang().to_string()
            } else {
                self.lang.clone()
            };
        }
        match VectorsMetaInfo::from_vocab(&self.vocab) {
            Ok(info) => self.meta.vectors = info,
            Err(err) => emit_debug("language.sync_meta", &err.to_string()),
        }
        self.meta.labels = self.pipe_labels();
        self.meta.pipeline = self.pipe_names().into_iter().map(str::to_string).collect();
        self.meta.components = self
            .component_names()
            .into_iter()
            .map(str::to_string)
            .collect();
        self.meta.disabled = self.disabled().into_iter().map(str::to_string).collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::any::Any;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use spacy_core::tokens::underscore::ExtValue;
    use spacy_core::util::{BytesGetter, to_bytes_map};
    use spacy_infra::registry::RegistryHub;
    use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

    use crate::defaults::LanguageSpec;
    use crate::lang::XxLanguage;
    use crate::pipeline::FunctionPipe;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_lang_test_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        dir
    }

    #[derive(Debug)]
    struct TagScorePipe {
        name: String,
        label: String,
        score: f64,
    }

    impl Pipe for TagScorePipe {
        fn name(&self) -> &str {
            &self.name
        }

        fn call(&self, doc: &mut Doc) -> Result<()> {
            doc.cats_mut().insert(self.label.clone(), self.score);
            Ok(())
        }

        fn labels(&self) -> Vec<String> {
            vec![self.label.clone()]
        }

        fn cfg(&self) -> Option<ConfigSection> {
            let mut sec = ConfigSection::new();
            sec.insert("label", ConfigValue::String(self.label.clone()));
            sec.insert("score", ConfigValue::Float(self.score));
            Some(sec)
        }

        fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
            let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
            getters.insert("label", Box::new(|| msgpack_dumps(&self.label)));
            getters.insert("score", Box::new(|| msgpack_dumps(&self.score)));
            to_bytes_map(&getters, exclude)
        }

        fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
            let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
            if !exclude.contains(&"label")
                && let Some(raw) = bundle.get("label")
            {
                self.label = msgpack_loads(raw)?;
            }
            if !exclude.contains(&"score")
                && let Some(raw) = bundle.get("score")
            {
                self.score = msgpack_loads(raw)?;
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

    fn register_tag_score_factory(reg: &mut FactoryRegistry) {
        let mut defaults = ConfigSection::new();
        defaults.insert("label", ConfigValue::String(String::from("DEFAULT")));
        defaults.insert("score", ConfigValue::Float(0.75));
        let mut weights = BTreeMap::new();
        weights.insert(String::from("cats_score"), Some(1.0));
        let meta = FactoryMeta::new("tag_score")
            .with_default_config(defaults)
            .with_assigns(["doc.cats"])
            .with_default_score_weights(weights);
        reg.register_factory("tag_score", meta, |ctx| {
            let label = match ctx.pipe_cfg().get("label") {
                Some(ConfigValue::String(s)) => s.clone(),
                _ => String::from("DEFAULT"),
            };
            let score = match ctx.pipe_cfg().get("score") {
                Some(ConfigValue::Float(f)) => *f,
                _ => 0.75,
            };
            Ok(Box::new(TagScorePipe {
                name: ctx.name().to_string(),
                label,
                score,
            }))
        })
        .unwrap();
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn language_types_satisfy_send_and_sync() {
        assert_send_sync::<Language>();
        assert_send_sync::<LanguageMeta>();
        assert_send_sync::<ErrorHandler>();
        assert_send_sync::<TokenizerFactory>();
        assert_send_sync::<DocTokenizerFactory>();
        assert_send_sync::<BeforeCreationCallback>();
        assert_send_sync::<LanguageCallback>();
    }

    #[test]
    fn execution_max_length_error_handler_and_with_select_pipes_panic_recovery() {
        let defaults = XxLanguage.defaults();
        let mut nlp = Language::new(&defaults).unwrap();
        assert_eq!(nlp.lang(), "xx");
        assert_eq!(nlp.max_length(), DEFAULT_MAX_LENGTH);
        assert_eq!(nlp.batch_size(), DEFAULT_BATCH_SIZE);

        // max_length checks Unicode character count (not byte count).
        nlp.set_max_length(3);
        assert!(nlp.make_doc("가나다").is_ok()); // 3 chars, 9 bytes
        assert_eq!(nlp.make_doc("가나다라").unwrap_err().code(), Some("E088"));
        nlp.set_max_length(DEFAULT_MAX_LENGTH);

        // batch_size == 0 rejected.
        assert!(matches!(
            nlp.set_batch_size(0),
            Err(SpacyError::InvalidInput(_))
        ));

        // Add failing component + downstream component.
        nlp.factories_mut()
            .register_component("boom", FactoryMeta::new("boom"), |doc| {
                if doc.text().contains("bad") {
                    return Err(SpacyError::InvalidInput(String::from("bad text")));
                }
                doc.cats_mut().insert(String::from("BOOM_OK"), 1.0);
                Ok(())
            })
            .unwrap();
        nlp.factories_mut()
            .register_component("tail", FactoryMeta::new("tail"), |doc| {
                doc.cats_mut().insert(String::from("TAIL"), 1.0);
                Ok(())
            })
            .unwrap();

        nlp.add_pipe("boom", AddPipeOptions::default()).unwrap();
        nlp.add_pipe("tail", AddPipeOptions::default()).unwrap();

        // Default handler propagates error immediately.
        assert!(nlp.call("very bad").is_err());

        // Custom handler inspects Doc without cloning and recovers by returning Ok(()).
        let seen_errors = Arc::new(AtomicUsize::new(0));
        let seen_clone = Arc::clone(&seen_errors);
        nlp.set_error_handler(ErrorHandler::custom(move |name, _pipe, docs, _err| {
            assert_eq!(name, "boom");
            assert_eq!(docs.len(), 1);
            assert_eq!(docs[0].text(), "very bad");
            seen_clone.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }));
        let recovered = nlp.call("very bad").unwrap();
        assert_eq!(seen_errors.load(Ordering::SeqCst), 1);
        assert!(!recovered.cats().contains_key("BOOM_OK"));
        assert_eq!(recovered.cats().get("TAIL"), Some(&1.0));

        // call_with_disable skips listed component and ignores unknown names.
        let skipped = nlp
            .call_with_disable("good", &["boom", "nonexistent"])
            .unwrap();
        assert!(!skipped.cats().contains_key("BOOM_OK"));
        assert_eq!(skipped.cats().get("TAIL"), Some(&1.0));

        // with_select_pipes normal execution and panic restoration.
        nlp.with_select_pipes(Some(&["tail"]), None, |scoped| {
            assert_eq!(scoped.pipe_names(), vec!["tail"]);
            assert_eq!(scoped.disabled(), vec!["boom"]);
            assert_eq!(scoped.meta().disabled, vec!["boom"]);
        })
        .unwrap();
        assert_eq!(nlp.pipe_names(), vec!["boom", "tail"]);
        assert!(nlp.disabled().is_empty());

        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = nlp.with_select_pipes(None, Some(&["boom"]), |scoped| {
                assert_eq!(scoped.pipe_names(), vec!["tail"]);
                panic!("simulated failure inside with_select_pipes");
            });
        }));
        assert!(panic_res.is_err());
        // Restored after panic!
        assert_eq!(nlp.pipe_names(), vec!["boom", "tail"]);
        assert!(nlp.disabled().is_empty());
        assert!(nlp.meta().disabled.is_empty());

        // with_select_pipes error codes E991, E992, E001.
        assert_eq!(
            nlp.with_select_pipes(None, None, |_| ())
                .unwrap_err()
                .code(),
            Some("E991")
        );
        assert_eq!(
            nlp.with_select_pipes(Some(&["boom"]), Some(&["boom"]), |_| ())
                .unwrap_err()
                .code(),
            Some("E992")
        );
        assert_eq!(
            nlp.with_select_pipes(None, Some(&["ghost"]), |_| ())
                .unwrap_err()
                .code(),
            Some("E001")
        );
    }

    #[test]
    fn dynamic_pipeline_crud_config_sync_and_errors() {
        let mut nlp = Language::new(&XxLanguage.defaults()).unwrap();
        register_tag_score_factory(nlp.factories_mut());
        nlp.factories_mut()
            .register_component("noop", FactoryMeta::new("noop"), |_| Ok(()))
            .unwrap();

        let mut cfg_with_name = ConfigSection::new();
        cfg_with_name.insert("name", ConfigValue::String(String::from("ignored")));
        cfg_with_name.insert("label", ConfigValue::String(String::from("L1")));
        nlp.add_pipe(
            "tag_score",
            AddPipeOptions::new()
                .with_name("c1")
                .with_config(cfg_with_name),
        )
        .unwrap();
        nlp.add_pipe(
            "noop",
            AddPipeOptions::new()
                .with_name("c0")
                .with_position(PipePosition::First),
        )
        .unwrap();
        nlp.add_pipe(
            "noop",
            AddPipeOptions::new()
                .with_name("c_mid")
                .with_position(PipePosition::Before(PipeTarget::from("c1"))),
        )
        .unwrap();
        nlp.add_pipe(
            "noop",
            AddPipeOptions::new()
                .with_name("c_after")
                .with_position(PipePosition::After(PipeTarget::from(0))),
        )
        .unwrap();
        assert_eq!(nlp.component_names(), vec!["c0", "c_after", "c_mid", "c1"]);

        // Duplicate name -> E007; missing target -> E001; out of bounds index -> E959.
        assert_eq!(
            nlp.add_pipe("noop", AddPipeOptions::new().with_name("c1"))
                .err()
                .unwrap()
                .code(),
            Some("E007")
        );
        assert_eq!(
            nlp.add_pipe(
                "noop",
                AddPipeOptions::new()
                    .with_name("x")
                    .with_position(PipePosition::Before(PipeTarget::from("missing"))),
            )
            .err()
            .unwrap()
            .code(),
            Some("E001")
        );
        assert_eq!(
            nlp.add_pipe(
                "noop",
                AddPipeOptions::new()
                    .with_name("x")
                    .with_position(PipePosition::Before(PipeTarget::from(99))),
            )
            .err()
            .unwrap()
            .code(),
            Some("E959")
        );

        // Disable, rename, replace, remove + config/meta auto-sync.
        assert_eq!(nlp.disable_pipes(&["c1"]).unwrap(), vec!["c1"]);
        assert!(!nlp.has_pipe("c1"));
        assert!(nlp.has_component("c1"));
        assert_eq!(nlp.disabled(), vec!["c1"]);

        nlp.rename_pipe("c1", "c1_renamed").unwrap();
        assert_eq!(nlp.disabled(), vec!["c1_renamed"]);
        assert_eq!(
            nlp.config().get_value("nlp.disabled").unwrap(),
            &ConfigValue::Array(vec![ConfigValue::String(String::from("c1_renamed"))])
        );
        assert_eq!(nlp.meta().disabled, vec!["c1_renamed"]);

        let mut repl_cfg = ConfigSection::new();
        repl_cfg.insert("label", ConfigValue::String(String::from("L2")));
        nlp.replace_pipe("c1_renamed", "tag_score", repl_cfg)
            .unwrap();
        assert_eq!(
            nlp.get_pipe_as::<TagScorePipe>("c1_renamed").unwrap().label,
            "L2"
        );
        assert_eq!(
            nlp.meta().labels.get("c1_renamed"),
            Some(&vec![String::from("L2")])
        );

        let (removed_name, _) = nlp.remove_pipe("c1_renamed").unwrap();
        assert_eq!(removed_name, "c1_renamed");
        assert!(nlp.disabled().is_empty());
        assert_eq!(nlp.component_names(), vec!["c0", "c_after", "c_mid"]);
    }

    #[test]
    fn pipe_and_pipe_tuples_preserve_order_across_threads_and_multithreaded_arc_language() {
        let mut nlp = Language::new(&XxLanguage.defaults()).unwrap();
        nlp.factories_mut()
            .register_component("len_tag", FactoryMeta::new("len_tag"), |doc| {
                let n = doc.len() as f64;
                doc.cats_mut().insert(String::from("tokens"), n);
                Ok(())
            })
            .unwrap();
        nlp.add_pipe("len_tag", AddPipeOptions::default()).unwrap();

        let texts: Vec<String> = (0..64)
            .map(|i| format!("item {i} has {} words", i % 5 + 1))
            .collect();

        // Single-threaded vs parallel (n_process = 4) produce identical order and annotations.
        let single: Vec<Doc> = nlp
            .pipe_with_options(
                texts.iter(),
                PipeOptions::new().with_batch_size(5).with_n_process(1),
            )
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let parallel: Vec<Doc> = nlp
            .pipe_with_options(
                texts.iter(),
                PipeOptions::new().with_batch_size(5).with_n_process(4),
            )
            .collect::<Result<Vec<_>>>()
            .unwrap();

        assert_eq!(single.len(), texts.len());
        assert_eq!(parallel.len(), texts.len());
        for ((a, b), expected) in single.iter().zip(parallel.iter()).zip(texts.iter()) {
            assert_eq!(a.text(), expected.as_str());
            assert_eq!(b.text(), expected.as_str());
            assert_eq!(a.cats(), b.cats());
        }

        // pipe_tuples preserves contexts in order even with parallel workers.
        let pairs: Vec<(String, usize)> = texts
            .iter()
            .cloned()
            .enumerate()
            .map(|(idx, t)| (t, idx * 10))
            .collect();
        let out_tuples: Vec<(Doc, usize)> = nlp
            .pipe_tuples(
                pairs,
                PipeOptions::new().with_batch_size(7).with_n_process(3),
            )
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(out_tuples.len(), texts.len());
        for (idx, (doc, ctx)) in out_tuples.iter().enumerate() {
            assert_eq!(doc.text(), texts[idx]);
            assert_eq!(*ctx, idx * 10);
        }

        // batch_size == 0 yields InvalidInput error.
        let err = nlp
            .pipe_with_options(["a"], PipeOptions::new().with_batch_size(0))
            .next()
            .unwrap();
        assert!(matches!(err, Err(SpacyError::InvalidInput(_))));

        // Shared Arc<Language> concurrent execution across threads.
        let shared = Arc::new(nlp);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t_idx in 0..4 {
                let nlp_ref = Arc::clone(&shared);
                handles.push(scope.spawn(move || {
                    for j in 0..25 {
                        let input = format!("thread {t_idx} sample {j}!");
                        let doc = nlp_ref.call(&input).unwrap();
                        assert_eq!(doc.text(), input);
                        assert!(doc.cats().contains_key("tokens"));
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn from_config_callbacks_custom_tokenizer_o4_guard_and_serialization_roundtrip() {
        let mut factories = FactoryRegistry::with_builtins();
        register_tag_score_factory(&mut factories);
        factories
            .register_component("fn_mark", FactoryMeta::new("fn_mark"), |doc| {
                doc.cats_mut().insert(String::from("FN_RAN"), 1.0);
                Ok(())
            })
            .unwrap();

        let mut hub = RegistryHub::new();
        hub.register("callbacks", "before.v1", |_| {
            Ok(Box::new(BeforeCreationCallback::new(|mut defaults| {
                defaults.stop_words.insert(String::from("customstop"));
                Ok(defaults)
            })))
        })
        .unwrap();
        hub.register("callbacks", "after.v1", |_| {
            Ok(Box::new(LanguageCallback::new(|mut nlp| {
                nlp.meta_mut()
                    .extra
                    .insert(String::from("after_creation"), ExtValue::Bool(true));
                Ok(nlp)
            })))
        })
        .unwrap();
        hub.register("callbacks", "after_pipe.v1", |_| {
            Ok(Box::new(LanguageCallback::new(|mut nlp| {
                let count = nlp.component_names().len() as i64;
                nlp.meta_mut()
                    .extra
                    .insert(String::from("pipe_count"), ExtValue::Int(count));
                Ok(nlp)
            })))
        })
        .unwrap();
        hub.register("tokenizers", "custom.v1", |_| {
            Ok(Box::new(TokenizerFactory::new(|defaults, vocab| {
                let mut tok = defaults.create_tokenizer(vocab)?;
                tok.set_faster_heuristics(false)?;
                Ok(tok)
            })))
        })
        .unwrap();

        let cfg = Config::from_str(
            r#"
[variables]
target_label = "TOPIC_A"

[nlp]
lang = "xx"
pipeline = ["scorer", "fn_mark"]
disabled = ["fn_mark"]
batch_size = 32
before_creation = {"@callbacks": "before.v1"}
after_creation = {"@callbacks": "after.v1"}
after_pipeline_creation = {"@callbacks": "after_pipe.v1"}

[nlp.tokenizer]
@tokenizers = "custom.v1"

[components]

[components.scorer]
factory = "tag_score"
label = ${variables.target_label}
score = 0.9

[components.fn_mark]
factory = "fn_mark"
"#,
        )
        .unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert(String::from("nlp.batch_size"), ConfigValue::Int(64));

        let nlp = Language::from_config_with_options(
            &cfg,
            FromConfigOptions {
                overrides,
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();

        assert_eq!(nlp.batch_size(), 64);
        assert!(nlp.vocab().is_stop_word("customstop").unwrap());
        assert!(!nlp.default_tokenizer().unwrap().faster_heuristics());
        assert_eq!(nlp.component_names(), vec!["scorer", "fn_mark"]);
        assert_eq!(nlp.pipe_names(), vec!["scorer"]);
        assert_eq!(nlp.disabled(), vec!["fn_mark"]);
        assert_eq!(
            nlp.meta().extra.get("after_creation"),
            Some(&ExtValue::Bool(true))
        );
        assert_eq!(nlp.meta().extra.get("pipe_count"), Some(&ExtValue::Int(2)));

        let doc = nlp.call("hello world").unwrap();
        assert_eq!(doc.cats().get("TOPIC_A"), Some(&0.9));
        assert!(!doc.cats().contains_key("FN_RAN"));

        // [nlp.vectors] built-in spacy.Vectors.v1 with name/shape/mode and custom VectorsFactory.
        let builtin_vec_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"

[nlp.vectors]
@vectors = "spacy.Vectors.v1"
name = "xx_custom_vecs"
shape = [4, 3]
"#,
        )
        .unwrap();
        let vec_nlp = Language::from_config(&builtin_vec_cfg).unwrap();
        assert_eq!(
            vec_nlp.meta().vectors.name.as_deref(),
            Some("xx_custom_vecs")
        );
        assert_eq!(vec_nlp.meta().vectors.vectors, 4);
        assert_eq!(vec_nlp.meta().vectors.width, 3);
        assert_eq!(vec_nlp.meta().vectors.keys, 0);
        assert_eq!(vec_nlp.meta().vectors.mode, "default");

        let floret_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"

[nlp.vectors]
@vectors = "spacy.Vectors.v1"
mode = "floret"
name = "xx_floret"
shape = [8, 4]
minn = 3
maxn = 5
hash_count = 2
"#,
        )
        .unwrap();
        let floret_nlp = Language::from_config(&floret_cfg).unwrap();
        assert_eq!(floret_nlp.meta().vectors.mode, "floret");
        assert_eq!(floret_nlp.meta().vectors.vectors, 8);
        assert_eq!(floret_nlp.meta().vectors.width, 4);
        assert_eq!(floret_nlp.meta().vectors.keys, 0);
        assert_eq!(floret_nlp.meta().vectors.name.as_deref(), Some("xx_floret"));

        // Unregistered custom @vectors returns Registry error.
        let custom_vec_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"

[nlp.vectors]
@vectors = "custom.Vectors.v1"
"#,
        )
        .unwrap();
        assert!(matches!(
            Language::from_config(&custom_vec_cfg),
            Err(SpacyError::Registry(_))
        ));

        // Registered custom VectorsFactory resolves via RegistryHub "vectors" namespace.
        hub.register("vectors", "custom.Vectors.v1", move |_cfg| {
            Ok(Box::new(VectorsFactory::new(|_vocab| {
                let mut v = Vectors::with_shape(2, 3)?;
                v.set_name(Some(String::from("factory_vecs")));
                v.add(spacy_core::strings::hash_string("cat"), &[1.0, 2.0, 3.0])?;
                Ok(v)
            })) as Box<dyn Any + Send + Sync>)
        })
        .unwrap();
        let custom_nlp = Language::from_config_with_options(
            &custom_vec_cfg,
            FromConfigOptions {
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            custom_nlp.meta().vectors.name.as_deref(),
            Some("factory_vecs")
        );
        assert_eq!(custom_nlp.meta().vectors.vectors, 2);
        assert_eq!(custom_nlp.meta().vectors.keys, 1);
        assert_eq!(custom_nlp.meta().vectors.width, 3);
        assert_eq!(
            custom_nlp.vocab().get_vector_str("cat").unwrap(),
            vec![1.0, 2.0, 3.0]
        );

        // Non-empty vocab.vectors roundtrips through to_bytes/from_bytes and to_disk/from_disk/load_from_disk.
        let vec_bytes = custom_nlp.to_bytes(&[]).unwrap();
        let mut bytes_restored = Language::new(&XxLanguage.defaults()).unwrap();
        bytes_restored.from_bytes(&vec_bytes, &[]).unwrap();
        assert_eq!(
            bytes_restored.vocab().get_vector_str("cat").unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(bytes_restored.meta().vectors.vectors, 2);
        assert_eq!(bytes_restored.meta().vectors.keys, 1);

        let vec_dir = temp_dir("vectors_roundtrip");
        let mut disk_src = Language::from_config(&builtin_vec_cfg).unwrap();
        disk_src
            .vocab()
            .set_vector_str("dog", &[4.0, 5.0, 6.0])
            .unwrap();
        disk_src.sync_meta_dynamic_fields();
        disk_src.to_disk(&vec_dir, &[]).unwrap();

        let loaded_disk = Language::load_from_disk(&vec_dir, FromConfigOptions::new()).unwrap();
        assert_eq!(
            loaded_disk.vocab().get_vector_str("dog").unwrap(),
            vec![4.0, 5.0, 6.0]
        );
        assert_eq!(
            loaded_disk.meta().vectors.name.as_deref(),
            Some("xx_custom_vecs")
        );
        assert_eq!(loaded_disk.meta().vectors.vectors, 4);
        assert_eq!(loaded_disk.meta().vectors.keys, 1);
        let _ = std::fs::remove_dir_all(&vec_dir);

        // enable/disable conflict -> E1042.
        assert_eq!(
            Language::from_config_with_options(
                &cfg,
                FromConfigOptions {
                    enable: Some(vec![String::from("fn_mark")]),
                    factory_registry: Some(&factories),
                    registry_hub: Some(&hub),
                    ..FromConfigOptions::default()
                }
            )
            .unwrap_err()
            .code(),
            Some("E1042")
        );

        // to_bytes / from_bytes roundtrip with mixed serializable + FunctionPipe.
        let payload = nlp.to_bytes(&[]).unwrap();
        let mut target = Language::new(&XxLanguage.defaults()).unwrap();
        register_tag_score_factory(target.factories_mut());
        target
            .add_pipe("tag_score", AddPipeOptions::new().with_name("scorer"))
            .unwrap();
        target
            .add_pipe_instance(
                "fn_mark",
                Box::new(FunctionPipe::new("fn_mark", |_| Ok(()))),
                FactoryMeta::new("fn_mark"),
                PipePosition::Last,
            )
            .unwrap();
        target.from_bytes(&payload, &[]).unwrap();
        assert_eq!(
            target.get_pipe_as::<TagScorePipe>("scorer").unwrap().label,
            "TOPIC_A"
        );
        assert_eq!(
            target.get_pipe_as::<TagScorePipe>("scorer").unwrap().score,
            0.9
        );

        // to_disk / load_from_disk roundtrip and local source copy.
        let dir = temp_dir("disk_rt");
        nlp.to_disk(&dir, &[]).unwrap();
        assert!(dir.join("meta.json").is_file());
        assert!(dir.join("config.cfg").is_file());
        assert!(dir.join("tokenizer").is_file());
        assert!(dir.join("vocab").is_dir());
        assert!(dir.join("scorer").is_file());
        assert!(!dir.join("fn_mark").exists()); // FunctionPipe skipped

        let loaded = Language::load_from_disk(
            &dir,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            loaded.get_pipe_as::<TagScorePipe>("scorer").unwrap().label,
            "TOPIC_A"
        );
        assert_eq!(loaded.disabled(), vec!["fn_mark"]);

        // Source component copy from saved local directory.
        let src_cfg = Config::from_str(&format!(
            r#"
[nlp]
lang = "xx"
pipeline = ["copied_scorer"]

[components]

[components.copied_scorer]
source = "{}"
component = "scorer"
"#,
            dir.display()
        ))
        .unwrap();
        let sourced_nlp = Language::from_config_with_options(
            &src_cfg,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert_eq!(sourced_nlp.pipe_names(), vec!["copied_scorer"]);
        let sourced_doc = sourced_nlp.call("sourced test").unwrap();
        assert_eq!(sourced_doc.cats().get("TOPIC_A"), Some(&0.9));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Debug)]
    struct NonSerializableMockTokenizer {
        vocab: Arc<Vocab>,
        delimiter: char,
        batch_calls: Arc<AtomicUsize>,
    }

    impl DocTokenizer for NonSerializableMockTokenizer {
        fn tokenize(&self, text: &str) -> Result<Doc> {
            if text.is_empty() {
                return Ok(Doc::new(Arc::clone(&self.vocab)));
            }
            let parts: Vec<&str> = text.split(self.delimiter).collect();
            let mut words = Vec::with_capacity(parts.len() * 2);
            let mut spaces = Vec::with_capacity(parts.len() * 2);
            let delim_str = self.delimiter.to_string();
            for (idx, part) in parts.iter().enumerate() {
                if !part.is_empty() {
                    words.push((*part).to_string());
                    spaces.push(false);
                }
                if idx + 1 < parts.len() {
                    if self.delimiter == ' ' {
                        if let Some(last_space) = spaces.last_mut() {
                            *last_space = true;
                        } else {
                            words.push(String::from(" "));
                            spaces.push(false);
                        }
                    } else {
                        words.push(delim_str.clone());
                        spaces.push(false);
                    }
                }
            }
            let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
            Doc::from_words(Arc::clone(&self.vocab), &word_refs, Some(&spaces))
        }

        fn tokenize_batch(&self, texts: &[&str]) -> Result<Vec<Doc>> {
            self.batch_calls.fetch_add(1, Ordering::Relaxed);
            let mut out = Vec::with_capacity(texts.len());
            for &text in texts {
                out.push(self.tokenize(text)?);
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

    #[derive(Debug)]
    struct SerializableMockTokenizer {
        vocab: Arc<Vocab>,
        tag: String,
    }

    impl DocTokenizer for SerializableMockTokenizer {
        fn tokenize(&self, text: &str) -> Result<Doc> {
            let mut doc = if text.is_empty() {
                Doc::new(Arc::clone(&self.vocab))
            } else {
                let words: Vec<&str> = text.split_whitespace().collect();
                let spaces: Vec<bool> = (0..words.len()).map(|idx| idx + 1 < words.len()).collect();
                Doc::from_words(Arc::clone(&self.vocab), &words, Some(&spaces))?
            };
            doc.cats_mut().insert(self.tag.clone(), 1.0);
            Ok(doc)
        }

        fn is_serializable(&self) -> bool {
            true
        }

        fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
            let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
            getters.insert("tag", Box::new(|| msgpack_dumps(&self.tag)));
            to_bytes_map(&getters, exclude)
        }

        fn from_bytes(&mut self, data: &[u8], exclude: &[&str]) -> Result<()> {
            let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(data)?;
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

    #[test]
    fn doc_tokenizer_polymorphic_slot_factories_batch_pipe_and_serialization() {
        let mut nlp = Language::new(&XxLanguage.defaults()).unwrap();
        assert!(nlp.default_tokenizer().is_some());
        assert!(nlp.default_tokenizer_mut().is_some());
        assert!(nlp.tokenizer().is_serializable());

        // Replace with non-serializable mock DocTokenizer.
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let mock = NonSerializableMockTokenizer {
            vocab: Arc::clone(nlp.vocab()),
            delimiter: '|',
            batch_calls: Arc::clone(&batch_calls),
        };
        nlp.set_doc_tokenizer(Box::new(mock));
        assert!(nlp.default_tokenizer().is_none());
        assert!(nlp.default_tokenizer_mut().is_none());
        assert!(!nlp.tokenizer().is_serializable());
        assert_eq!(
            nlp.tokenizer_as::<NonSerializableMockTokenizer>()
                .unwrap()
                .delimiter,
            '|'
        );
        nlp.tokenizer_mut_as::<NonSerializableMockTokenizer>()
            .unwrap()
            .delimiter = ':';
        assert_eq!(
            nlp.tokenizer_as::<NonSerializableMockTokenizer>()
                .unwrap()
                .delimiter,
            ':'
        );

        // Non-serializable defaults return explicit errors without silent fallback.
        assert!(matches!(
            nlp.tokenizer().explain("a:b"),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            nlp.tokenizer().to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));
        assert!(matches!(
            nlp.tokenizer_mut().from_bytes(&[], &[]),
            Err(SpacyError::Serialization { .. })
        ));
        let tmp_tok = temp_dir("non_ser_tok_file").join("tok");
        assert!(matches!(
            nlp.tokenizer().to_disk(&tmp_tok, &[]),
            Err(SpacyError::Serialization { .. })
        ));
        assert!(matches!(
            nlp.tokenizer_mut().from_disk(&tmp_tok, &[]),
            Err(SpacyError::Serialization { .. })
        ));

        // make_doc / call / parallel pipe invoke tokenize_batch and preserve E088 order.
        let single_doc = nlp.call("alpha:beta").unwrap();
        assert_eq!(single_doc.text(), "alpha:beta");
        assert_eq!(single_doc.len(), 3);

        nlp.set_max_length(10);
        let inputs = ["a:b", "0123456789X", "c:d", "e:f", "g:h"];
        let pipe_res: Vec<Result<Doc>> = nlp
            .pipe_with_options(
                inputs,
                PipeOptions::new().with_batch_size(2).with_n_process(2),
            )
            .collect();
        assert_eq!(pipe_res.len(), 5);
        assert_eq!(pipe_res[0].as_ref().unwrap().text(), "a:b");
        assert_eq!(pipe_res[1].as_ref().unwrap_err().code(), Some("E088"));
        assert_eq!(pipe_res[2].as_ref().unwrap().text(), "c:d");
        assert_eq!(pipe_res[3].as_ref().unwrap().text(), "e:f");
        assert_eq!(pipe_res[4].as_ref().unwrap().text(), "g:h");
        assert!(batch_calls.load(Ordering::Relaxed) >= 3);

        // RegistryHub DocTokenizerFactory + legacy TokenizerFactory + spacy.Tokenizer.v1 override.
        let mut factories = FactoryRegistry::with_builtins();
        register_tag_score_factory(&mut factories);
        let mut hub = RegistryHub::new();
        let hub_batch_calls = Arc::new(AtomicUsize::new(0));
        let hub_batch_calls_clone = Arc::clone(&hub_batch_calls);
        hub.register("tokenizers", "mock.non_serializable.v1", move |_| {
            let counter = Arc::clone(&hub_batch_calls_clone);
            Ok(Box::new(DocTokenizerFactory::new(move |_, vocab| {
                Ok(Box::new(NonSerializableMockTokenizer {
                    vocab,
                    delimiter: '/',
                    batch_calls: Arc::clone(&counter),
                }))
            })))
        })
        .unwrap();
        hub.register("tokenizers", "mock.serializable.v1", |args| {
            let tag = match args.get_value("tag") {
                Some(ConfigValue::String(s)) => s.clone(),
                _ => String::from("INIT_TAG"),
            };
            Ok(Box::new(DocTokenizerFactory::new(move |_, vocab| {
                Ok(Box::new(SerializableMockTokenizer {
                    vocab,
                    tag: tag.clone(),
                }))
            })))
        })
        .unwrap();
        hub.register("tokenizers", "mock.wrong_type.v1", |_| {
            Ok(Box::new(String::from("not-a-factory")))
        })
        .unwrap();

        // Non-serializable DocTokenizer disk & bytes roundtrip skips "tokenizer" while restoring vocab + pipes.
        let non_ser_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"
pipeline = ["scorer"]

[nlp.tokenizer]
@tokenizers = "mock.non_serializable.v1"

[components]

[components.scorer]
factory = "tag_score"
label = "CUSTOM_NONSER"
score = 0.85
"#,
        )
        .unwrap();
        let non_ser_nlp = Language::from_config_with_options(
            &non_ser_cfg,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        non_ser_nlp.vocab().strings().add("persisted_sym").unwrap();

        let non_ser_bytes = non_ser_nlp.to_bytes(&[]).unwrap();
        let mut non_ser_target = Language::from_config_with_options(
            &non_ser_cfg,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        non_ser_target.from_bytes(&non_ser_bytes, &[]).unwrap();
        assert!(
            non_ser_target
                .vocab()
                .strings()
                .contains_id(spacy_core::strings::get_string_id("persisted_sym"))
                .unwrap()
        );

        let non_ser_dir = temp_dir("non_ser_disk");
        non_ser_nlp.to_disk(&non_ser_dir, &[]).unwrap();
        assert!(non_ser_dir.join("meta.json").is_file());
        assert!(non_ser_dir.join("config.cfg").is_file());
        assert!(!non_ser_dir.join("tokenizer").exists());
        assert!(non_ser_dir.join("vocab").is_dir());
        assert!(non_ser_dir.join("scorer").is_file());

        let loaded_non_ser = Language::load_from_disk(
            &non_ser_dir,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert!(!loaded_non_ser.tokenizer().is_serializable());
        assert!(
            loaded_non_ser
                .vocab()
                .strings()
                .contains_id(spacy_core::strings::get_string_id("persisted_sym"))
                .unwrap()
        );
        let doc = loaded_non_ser.call("foo/bar").unwrap();
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.cats().get("CUSTOM_NONSER"), Some(&0.85));
        let _ = std::fs::remove_dir_all(&non_ser_dir);

        // Serializable mock DocTokenizer persists and restores state via to_bytes/from_bytes & to_disk/load_from_disk.
        let ser_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"
pipeline = []

[nlp.tokenizer]
@tokenizers = "mock.serializable.v1"
tag = "DEFAULT_TAG"
"#,
        )
        .unwrap();
        let mut ser_nlp = Language::from_config_with_options(
            &ser_cfg,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert!(ser_nlp.tokenizer().is_serializable());
        ser_nlp
            .tokenizer_mut_as::<SerializableMockTokenizer>()
            .unwrap()
            .tag = String::from("UPDATED_TAG");

        let ser_bytes = ser_nlp.to_bytes(&[]).unwrap();
        let mut ser_target = Language::from_config_with_options(
            &ser_cfg,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        ser_target.from_bytes(&ser_bytes, &[]).unwrap();
        assert_eq!(
            ser_target
                .tokenizer_as::<SerializableMockTokenizer>()
                .unwrap()
                .tag,
            "UPDATED_TAG"
        );

        let ser_dir = temp_dir("ser_disk");
        ser_nlp.to_disk(&ser_dir, &[]).unwrap();
        assert!(ser_dir.join("tokenizer").is_file());
        let loaded_ser = Language::load_from_disk(
            &ser_dir,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            loaded_ser
                .tokenizer_as::<SerializableMockTokenizer>()
                .unwrap()
                .tag,
            "UPDATED_TAG"
        );
        let _ = std::fs::remove_dir_all(&ser_dir);

        // Unregistered and wrong-type @tokenizers fail explicitly with SpacyError::Registry.
        let unreg_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"

[nlp.tokenizer]
@tokenizers = "mock.does_not_exist.v1"
"#,
        )
        .unwrap();
        assert!(matches!(
            Language::from_config_with_options(
                &unreg_cfg,
                FromConfigOptions {
                    registry_hub: Some(&hub),
                    ..FromConfigOptions::default()
                }
            ),
            Err(SpacyError::Registry(_))
        ));

        let wrong_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"

[nlp.tokenizer]
@tokenizers = "mock.wrong_type.v1"
"#,
        )
        .unwrap();
        assert!(matches!(
            Language::from_config_with_options(
                &wrong_cfg,
                FromConfigOptions {
                    registry_hub: Some(&hub),
                    ..FromConfigOptions::default()
                }
            ),
            Err(SpacyError::Registry(_))
        ));

        // Hub override for "spacy.Tokenizer.v1" resolves DocTokenizerFactory consistently.
        let mut override_hub = RegistryHub::new();
        override_hub
            .register("tokenizers", "spacy.Tokenizer.v1", |_| {
                Ok(Box::new(DocTokenizerFactory::new(|_, vocab| {
                    Ok(Box::new(SerializableMockTokenizer {
                        vocab,
                        tag: String::from("HUB_OVERRIDE"),
                    }))
                })))
            })
            .unwrap();
        let default_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"

[nlp.tokenizer]
@tokenizers = "spacy.Tokenizer.v1"
"#,
        )
        .unwrap();
        let overridden_nlp = Language::from_config_with_options(
            &default_cfg,
            FromConfigOptions {
                registry_hub: Some(&override_hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            overridden_nlp
                .tokenizer_as::<SerializableMockTokenizer>()
                .unwrap()
                .tag,
            "HUB_OVERRIDE"
        );
    }
}
