//! [`LLMWrapper`] (`"llm"`) pipeline component orchestrating cache lookup, prompt generation,
//! backend querying, `doc._.llm_io` recording, response parsing, and 3-key `exclude` serialization
//! (`DQ-326`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, ExtensionTarget, UserDataKey};
use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, from_bytes_map, from_disk_dir, to_bytes_map,
    to_disk_dir,
};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};
use spacy_language::pipeline::{FactoryMeta, Pipe};
use spacy_training::example::Example;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::ScorablePipe;

use crate::cache::LlmCache;
use crate::diag::{debug_llm, warn_llm};
use crate::error::{invalid_input_err, ser_err};
use crate::ty::{LlmBackend, LlmTask, PromptInput, ShardSpan};

// DD:DQ-326 — Implement LLMWrapper ("llm") Pipe with explicit Vocab doc._.llm_io registration, cache/query/parse orchestration, and 3-key ("cfg", "vocab", "task") exclude serialization without persisting credentials.

/// Canonical spaCy pipeline factory name for [`LLMWrapper`].
pub const LLM_FACTORY_NAME: &str = "llm";
/// Canonical `Doc` extension attribute name recording LLM prompts and responses when `save_io = true`.
pub const DEFAULT_LLM_IO_ATTR: &str = "llm_io";
/// Default `save_io` flag matching upstream `spacy-llm` (`false`).
pub const DEFAULT_SAVE_IO: bool = false;
/// Default `validate_types` flag matching upstream `spacy-llm` (`true`).
pub const DEFAULT_VALIDATE_TYPES: bool = true;

/// Explicitly register the `doc._.llm_io` extension attribute on `vocab`.
///
/// When `force` is `false` and `"llm_io"` is already registered on `vocab`, returns `E090`.
pub fn register_llm_io_extension(vocab: &Vocab, force: bool) -> Result<()> {
    vocab.set_extension(
        ExtensionTarget::Doc,
        DEFAULT_LLM_IO_ATTR,
        ExtensionSpec::default_value(ExtValue::Null),
        force,
    )
}

/// Idempotently ensure the `doc._.llm_io` extension attribute is registered on `vocab`.
///
/// Safe to invoke repeatedly or on a fresh [`Vocab`] after deserializing a [`spacy_core::DocBin`].
pub fn ensure_llm_io_extension(vocab: &Vocab) -> Result<()> {
    if !vocab.has_doc_extension(DEFAULT_LLM_IO_ATTR)? {
        vocab.set_doc_extension(
            DEFAULT_LLM_IO_ATTR,
            ExtensionSpec::default_value(ExtValue::Null),
            false,
        )?;
    }
    Ok(())
}

fn ensure_task_doc_extensions(vocab: &Vocab, task: &dyn LlmTask) -> Result<()> {
    for attr in task.assigns() {
        if let Some(ext_name) = attr.strip_prefix("doc._.")
            && !ext_name.trim().is_empty()
            && !vocab.has_doc_extension(ext_name)?
        {
            vocab.set_doc_extension(
                ext_name,
                ExtensionSpec::default_value(ExtValue::Null),
                false,
            )?;
        }
    }
    Ok(())
}

/// Build the default [`FactoryMeta`] for `"llm"`.
#[must_use]
pub fn llm_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("save_io", ConfigValue::Bool(DEFAULT_SAVE_IO));
    default_cfg.insert("validate_types", ConfigValue::Bool(DEFAULT_VALIDATE_TYPES));

    let mut cache_sec = ConfigSection::new();
    cache_sec.insert(
        "@llm_misc",
        ConfigValue::String(String::from("spacy.BatchCache.v1")),
    );
    cache_sec.insert("path", ConfigValue::Null);
    cache_sec.insert(
        "batch_size",
        ConfigValue::Int(crate::cache::DEFAULT_CACHE_BATCH_SIZE as i64),
    );
    cache_sec.insert(
        "max_batches_in_mem",
        ConfigValue::Int(crate::cache::DEFAULT_MAX_BATCHES_IN_MEM as i64),
    );
    default_cfg.insert("cache", ConfigValue::Section(cache_sec));

    FactoryMeta::new(LLM_FACTORY_NAME)
        .with_default_config(default_cfg)
        .with_retokenizes(false)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedLlmWrapperCfg {
    name: String,
    save_io: bool,
    validate_types: bool,
    task_name: String,
    model_name: String,
    cache_batch_size: usize,
    cache_max_batches_in_mem: usize,
}

/// Core LLM pipeline component (`"llm"`) integrating an [`LlmTask`], an [`LlmBackend`], and an
/// [`LlmCache`] into a spaCy [`spacy_language::Language`] pipeline.
pub struct LLMWrapper {
    name: String,
    vocab: Arc<Vocab>,
    task: Box<dyn LlmTask>,
    model: Arc<dyn LlmBackend>,
    cache: LlmCache,
    save_io: bool,
    validate_types: bool,
}

impl fmt::Debug for LLMWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LLMWrapper")
            .field("name", &self.name)
            .field("task", &self.task.name())
            .field("model", &self.model.name())
            .field("save_io", &self.save_io)
            .field("validate_types", &self.validate_types)
            .finish_non_exhaustive()
    }
}

impl LLMWrapper {
    /// Construct a new [`LLMWrapper`], initializing prompt-template cache consistency and
    /// registering `doc._.llm_io` on `vocab` when `save_io` is `true`.
    pub fn new(
        name: impl Into<String>,
        vocab: Arc<Vocab>,
        task: Box<dyn LlmTask>,
        model: Arc<dyn LlmBackend>,
        cache: LlmCache,
        save_io: bool,
        validate_types: bool,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(invalid_input_err(
                "LLMWrapper component name must not be empty",
            ));
        }

        if let Some(tpl) = task.prompt_template() {
            cache.initialize_prompt_template(tpl)?;
        } else if cache.is_enabled() {
            warn_llm(
                "cache",
                "task does not expose prompt_template(); cache cannot verify template consistency",
            );
        }

        if save_io {
            ensure_llm_io_extension(&vocab)?;
        }
        ensure_task_doc_extensions(&vocab, task.as_ref())?;

        if model.context_length().is_none() {
            debug_llm(
                "sharding",
                "backend does not report context_length; documents will not be sharded automatically",
            );
        }

        Ok(Self {
            name,
            vocab,
            task,
            model,
            cache,
            save_io,
            validate_types,
        })
    }

    /// Return attributes dynamically assigned by this component (task assigns plus `"doc._.llm_io"`
    /// when `save_io` is enabled).
    #[must_use]
    pub fn assigns(&self) -> Vec<String> {
        let mut out = self.task.assigns();
        if self.save_io {
            let io_attr = format!("doc._.{DEFAULT_LLM_IO_ATTR}");
            if !out.contains(&io_attr) {
                out.push(io_attr);
            }
        }
        out
    }

    /// Return attributes dynamically required by the underlying task.
    #[must_use]
    pub fn requires(&self) -> Vec<String> {
        self.task.requires()
    }

    /// Borrow the underlying [`LlmTask`].
    #[must_use]
    pub fn task(&self) -> &dyn LlmTask {
        self.task.as_ref()
    }

    /// Mutably borrow the underlying [`LlmTask`].
    pub fn task_mut(&mut self) -> &mut dyn LlmTask {
        self.task.as_mut()
    }

    /// Borrow the underlying [`LlmBackend`].
    #[must_use]
    pub fn model(&self) -> &dyn LlmBackend {
        self.model.as_ref()
    }

    /// Borrow the [`LlmCache`].
    #[must_use]
    pub fn cache(&self) -> &LlmCache {
        &self.cache
    }

    /// Return whether `save_io` (`doc._.llm_io`) recording is enabled.
    #[must_use]
    pub const fn save_io(&self) -> bool {
        self.save_io
    }

    /// Return whether type validation is enabled.
    #[must_use]
    pub const fn validate_types(&self) -> bool {
        self.validate_types
    }

    /// Delegate label registration to the underlying task.
    pub fn add_label(&mut self, label: &str, label_definition: Option<&str>) -> Result<usize> {
        self.task.add_label(label, label_definition)
    }

    /// Delegate task initialization from examples.
    pub fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        self.task.initialize(examples, n_prompt_examples)
    }

    fn serialized_cfg_struct(&self) -> SerializedLlmWrapperCfg {
        SerializedLlmWrapperCfg {
            name: self.name.clone(),
            save_io: self.save_io,
            validate_types: self.validate_types,
            task_name: self.task.name().to_string(),
            model_name: self.model.name().to_string(),
            cache_batch_size: self.cache.config().batch_size,
            cache_max_batches_in_mem: self.cache.config().max_batches_in_mem,
        }
    }

    fn record_llm_io(
        &self,
        doc: &mut Doc,
        prompts: &[PromptInput],
        responses: &[String],
    ) -> Result<()> {
        ensure_llm_io_extension(doc.vocab())?;
        let key = UserDataKey::doc_ext(DEFAULT_LLM_IO_ATTR);

        let mut root_map = match doc.user_data().get(&key) {
            Some(ExtValue::Map(existing)) => existing.clone(),
            _ => BTreeMap::new(),
        };

        let mut entry = BTreeMap::new();
        entry.insert(
            String::from("prompt"),
            ExtValue::Array(
                prompts
                    .iter()
                    .map(|p| ExtValue::String(p.as_plain_text()))
                    .collect(),
            ),
        );
        entry.insert(
            String::from("response"),
            ExtValue::Array(
                responses
                    .iter()
                    .map(|r| ExtValue::String(r.clone()))
                    .collect(),
            ),
        );
        root_map.insert(self.name.clone(), ExtValue::Map(entry));
        doc.user_data_mut().insert(key, ExtValue::Map(root_map));
        Ok(())
    }

    fn process_batch(&self, docs: &mut [Doc]) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }

        let task_fp = self.task.cache_fingerprint();
        let backend_id = self.model.name();

        let mut missed_indices: Vec<usize> = Vec::new();
        let mut missed_docs: Vec<Doc> = Vec::new();

        for (idx, doc) in docs.iter_mut().enumerate() {
            if let Some(cached) = self.cache.get(doc, &task_fp, backend_id, &self.vocab)? {
                let prior_user_data = doc.user_data().clone();
                let mut merged = cached;
                for (k, v) in prior_user_data {
                    merged.user_data_mut().entry(k).or_insert(v);
                }
                *doc = merged;
            } else {
                missed_indices.push(idx);
                missed_docs.push(doc.clone());
            }
        }

        if missed_docs.is_empty() {
            return Ok(());
        }

        let context_length = self.model.context_length();
        let doc_prompts = self.task.generate_prompts(&missed_docs, context_length)?;
        if doc_prompts.len() != missed_docs.len() {
            return Err(invalid_input_err(format!(
                "task '{}' generated {} prompt sets for {} documents",
                self.task.name(),
                doc_prompts.len(),
                missed_docs.len()
            )));
        }

        let prompt_batch: Vec<Vec<PromptInput>> =
            doc_prompts.iter().map(|dp| dp.prompts.clone()).collect();
        let shard_batch: Vec<Vec<ShardSpan>> =
            doc_prompts.iter().map(|dp| dp.shards.clone()).collect();

        let responses = self.model.query(&prompt_batch)?;
        if responses.len() != missed_docs.len() {
            return Err(invalid_input_err(format!(
                "backend '{}' returned {} response sets for {} documents",
                self.model.name(),
                responses.len(),
                missed_docs.len()
            )));
        }
        for (i, (p_vec, r_vec)) in prompt_batch.iter().zip(responses.iter()).enumerate() {
            if p_vec.len() != r_vec.len() {
                return Err(invalid_input_err(format!(
                    "backend '{}' returned {} shard responses for {} prompts on document {i}",
                    self.model.name(),
                    r_vec.len(),
                    p_vec.len()
                )));
            }
        }

        if self.save_io {
            for ((doc, p_vec), r_vec) in missed_docs
                .iter_mut()
                .zip(prompt_batch.iter())
                .zip(responses.iter())
            {
                self.record_llm_io(doc, p_vec, r_vec)?;
            }
        }

        self.task
            .parse_responses(&mut missed_docs, &shard_batch, &responses)?;

        for (orig_idx, processed_doc) in missed_indices.into_iter().zip(missed_docs) {
            self.cache.add(&processed_doc, &task_fp, backend_id)?;
            docs[orig_idx] = processed_doc;
        }
        Ok(())
    }
}

impl Pipe for LLMWrapper {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.process_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        self.process_batch(docs)
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn labels(&self) -> Vec<String> {
        self.task.labels()
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert("save_io", ConfigValue::Bool(self.save_io));
        sec.insert("validate_types", ConfigValue::Bool(self.validate_types));
        sec.insert(
            "task_name",
            ConfigValue::String(self.task.name().to_string()),
        );
        sec.insert(
            "model_name",
            ConfigValue::String(self.model.name().to_string()),
        );
        Some(sec)
    }

    fn is_serializable(&self) -> bool {
        self.task.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        if !self.is_serializable() {
            return Err(ser_err(
                "msgpack",
                format!(
                    "cannot serialize LLMWrapper '{}': attached task '{}' is not serializable",
                    self.name,
                    self.task.name()
                ),
            ));
        }
        let cfg_payload = self.serialized_cfg_struct();
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("cfg", Box::new(move || msgpack_dumps(&cfg_payload)));
        getters.insert("vocab", Box::new(|| self.vocab.to_bytes(&[])));
        getters.insert("task", Box::new(|| self.task.to_bytes(exclude)));
        to_bytes_map(&getters, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(ser_err(
                "msgpack",
                format!(
                    "cannot deserialize LLMWrapper '{}': attached task '{}' is not serializable",
                    self.name,
                    self.task.name()
                ),
            ));
        }
        let mut loaded_cfg: Option<SerializedLlmWrapperCfg> = None;
        let mut loaded_vocab: Option<Vec<u8>> = None;
        let mut loaded_task: Option<Vec<u8>> = None;

        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            setters.insert(
                "cfg",
                Box::new(|b| {
                    loaded_cfg = Some(msgpack_loads(b)?);
                    Ok(())
                }),
            );
            setters.insert(
                "vocab",
                Box::new(|b| {
                    loaded_vocab = Some(b.to_vec());
                    Ok(())
                }),
            );
            setters.insert(
                "task",
                Box::new(|b| {
                    loaded_task = Some(b.to_vec());
                    Ok(())
                }),
            );
            from_bytes_map(bytes, &mut setters, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.save_io = cfg.save_io;
            self.validate_types = cfg.validate_types;
            if self.save_io {
                ensure_llm_io_extension(&self.vocab)?;
            }
        }
        if let Some(vocab_bytes) = loaded_vocab {
            self.vocab.from_bytes(&vocab_bytes, &[])?;
        }
        if let Some(task_bytes) = loaded_task {
            self.task.from_bytes(&task_bytes, exclude)?;
            ensure_task_doc_extensions(&self.vocab, self.task.as_ref())?;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(ser_err(
                "msgpack",
                format!(
                    "cannot serialize LLMWrapper '{}' to disk: attached task '{}' is not serializable",
                    self.name,
                    self.task.name()
                ),
            ));
        }
        let cfg_payload = self.serialized_cfg_struct();
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "cfg",
            Box::new(move |p| {
                let bytes = msgpack_dumps(&cfg_payload)?;
                fs::write(p, bytes)?;
                Ok(())
            }),
        );
        writers.insert("vocab", Box::new(|p| self.vocab.to_disk(p, &[])));
        writers.insert("task", Box::new(|p| self.task.to_disk(p, exclude)));
        to_disk_dir(path, &writers, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(ser_err(
                "msgpack",
                format!(
                    "cannot deserialize LLMWrapper '{}' from disk: attached task '{}' is not serializable",
                    self.name,
                    self.task.name()
                ),
            ));
        }
        let mut loaded_cfg: Option<SerializedLlmWrapperCfg> = None;
        let mut load_vocab_path: Option<std::path::PathBuf> = None;
        let mut load_task_path: Option<std::path::PathBuf> = None;

        {
            let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
            readers.insert(
                "cfg",
                Box::new(|p| {
                    if p.exists() {
                        let bytes = fs::read(p)?;
                        loaded_cfg = Some(msgpack_loads(&bytes)?);
                    }
                    Ok(())
                }),
            );
            readers.insert(
                "vocab",
                Box::new(|p| {
                    if p.exists() {
                        load_vocab_path = Some(p.to_path_buf());
                    }
                    Ok(())
                }),
            );
            readers.insert(
                "task",
                Box::new(|p| {
                    if p.exists() {
                        load_task_path = Some(p.to_path_buf());
                    }
                    Ok(())
                }),
            );
            from_disk_dir(path, &mut readers, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.save_io = cfg.save_io;
            self.validate_types = cfg.validate_types;
            if self.save_io {
                ensure_llm_io_extension(&self.vocab)?;
            }
        }
        if let Some(vp) = load_vocab_path {
            self.vocab.from_disk(&vp, &[])?;
        }
        if let Some(tp) = load_task_path {
            self.task.from_disk(&tp, exclude)?;
            ensure_task_doc_extensions(&self.vocab, self.task.as_ref())?;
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

impl ScorablePipe for LLMWrapper {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        self.task.score(examples)
    }
}
