//! Deterministic batch response cache ([`LlmCache`]) with `hash64` keying, `DocBin` disk
//! persistence, and independent lock concurrency (`DQ-324`).

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::serialize::{DEFAULT_DOCBIN_ATTRS, DocBin};
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;
use spacy_infra::hash::{hash_string, hash64};
use spacy_infra::serde::{json_dumps, read_jsonl};

use crate::error::{config_err, internal_err, invalid_input_err};

// DD:DQ-324 — Implement deterministic hash64-keyed LlmCache with DocBin(store_user_data = true) persistence, strict zero-bound validation, Option<u64> lookup, and independent Mutex synchronization.

/// Default number of cached documents persisted per `.spacy` batch file (upstream default `64`).
pub const DEFAULT_CACHE_BATCH_SIZE: usize = 64;
/// Default maximum number of persisted batch files retained in memory (upstream default `4`).
pub const DEFAULT_MAX_BATCHES_IN_MEM: usize = 4;

const INDEX_FILE_NAME: &str = "index.jsonl";
const PROMPT_TEMPLATE_FILE_NAME: &str = "prompt_template.txt";

/// Configuration for [`LlmCache`] (`spacy.BatchCache.v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmCacheConfig {
    /// Optional cache directory path. When `None`, caching acts as a disabled no-op.
    pub path: Option<PathBuf>,
    /// Number of processed documents accumulated before flushing a `<batch_id>.spacy` batch file.
    pub batch_size: usize,
    /// Maximum number of loaded `.spacy` batches retained in memory simultaneously.
    pub max_batches_in_mem: usize,
}

impl Default for LlmCacheConfig {
    fn default() -> Self {
        Self {
            path: None,
            batch_size: DEFAULT_CACHE_BATCH_SIZE,
            max_batches_in_mem: DEFAULT_MAX_BATCHES_IN_MEM,
        }
    }
}

impl LlmCacheConfig {
    /// Validate cache configuration parameters, strictly rejecting zero batch or memory limits.
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(config_err("LlmCache batch_size must be greater than 0"));
        }
        if self.max_batches_in_mem == 0 {
            return Err(config_err(
                "LlmCache max_batches_in_mem must be greater than 0",
            ));
        }
        Ok(())
    }
}

/// Snapshot of runtime [`LlmCache`] hit/miss/persistence counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlmCacheStats {
    /// Successful cache retrievals.
    pub hit: usize,
    /// Cache misses on retrieval.
    pub missed: usize,
    /// Documents added to the cache.
    pub added: usize,
    /// Documents flushed to disk `.spacy` batches.
    pub persisted: usize,
}

struct LlmCacheState {
    prompt_template: Option<String>,
    doc_to_batch: BTreeMap<u64, u64>,
    loaded_order: VecDeque<u64>,
    loaded_batches: BTreeMap<u64, BTreeMap<u64, Doc>>,
    pending_queue: Vec<(u64, Doc)>,
    pending_index: BTreeMap<u64, usize>,
    stats: LlmCacheStats,
}

impl LlmCacheState {
    fn new() -> Self {
        Self {
            prompt_template: None,
            doc_to_batch: BTreeMap::new(),
            loaded_order: VecDeque::new(),
            loaded_batches: BTreeMap::new(),
            pending_queue: Vec::new(),
            pending_index: BTreeMap::new(),
            stats: LlmCacheStats::default(),
        }
    }
}

/// Compute a deterministic 64-bit cache key for a document under a task and backend fingerprint.
///
/// Combines document text, token sequence hashes, task/template/example fingerprint, and backend ID.
#[must_use]
pub fn compute_cache_key(doc: &Doc, task_fingerprint: &str, backend_id: &str) -> u64 {
    let mut payload = Vec::new();
    let append_len_prefixed = |buf: &mut Vec<u8>, bytes: &[u8]| {
        buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(bytes);
    };
    append_len_prefixed(&mut payload, doc.text().as_bytes());
    payload.extend_from_slice(&(doc.len() as u64).to_le_bytes());
    for tok in doc.iter() {
        let orth = hash_string(tok.text());
        payload.extend_from_slice(&orth.to_le_bytes());
        payload.extend_from_slice(&(tok.whitespace_().len() as u32).to_le_bytes());
    }
    append_len_prefixed(&mut payload, task_fingerprint.as_bytes());
    append_len_prefixed(&mut payload, backend_id.as_bytes());
    hash64(&payload, 0)
}

fn compute_batch_id(doc_keys: &[u64]) -> u64 {
    let mut bytes = Vec::with_capacity(doc_keys.len() * 8);
    for &key in doc_keys {
        bytes.extend_from_slice(&key.to_le_bytes());
    }
    hash64(&bytes, 1)
}

/// Thread-safe (`&self` + `Send + Sync`) deterministic batch cache for `LLMWrapper`.
pub struct LlmCache {
    config: LlmCacheConfig,
    state: Mutex<LlmCacheState>,
}

impl std::fmt::Debug for LlmCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCache")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl LlmCache {
    /// Construct a new [`LlmCache`], validating `config` and initializing/loading `index.jsonl`
    /// if `config.path` is configured.
    pub fn new(config: LlmCacheConfig) -> Result<Self> {
        config.validate()?;
        let mut state = LlmCacheState::new();

        if let Some(ref dir) = config.path {
            if dir.exists() && !dir.is_dir() {
                return Err(invalid_input_err(format!(
                    "cache path '{}' exists and is not a directory",
                    dir.display()
                )));
            }
            fs::create_dir_all(dir)?;

            let index_path = dir.join(INDEX_FILE_NAME);
            if index_path.exists() {
                let reader = read_jsonl::<BTreeMap<String, String>>(&index_path)?;
                for record_res in reader {
                    let record = record_res?;
                    for (doc_k_str, batch_id_str) in record {
                        let doc_k = doc_k_str.parse::<u64>().map_err(|err| {
                            invalid_input_err(format!(
                                "corrupt doc key '{doc_k_str}' in cache index '{}': {err}",
                                index_path.display()
                            ))
                        })?;
                        let batch_id = batch_id_str.parse::<u64>().map_err(|err| {
                            invalid_input_err(format!(
                                "corrupt batch id '{batch_id_str}' in cache index '{}': {err}",
                                index_path.display()
                            ))
                        })?;
                        state.doc_to_batch.insert(doc_k, batch_id);
                    }
                }
            }
        }

        Ok(Self {
            config,
            state: Mutex::new(state),
        })
    }

    /// Construct a disabled no-op cache (`path = None`).
    pub fn disabled() -> Result<Self> {
        Self::new(LlmCacheConfig::default())
    }

    /// Return the cache configuration.
    #[must_use]
    pub fn config(&self) -> &LlmCacheConfig {
        &self.config
    }

    /// Return `true` when disk/memory caching is active (`config.path.is_some()`).
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.config.path.is_some()
    }

    /// Return a snapshot of cache statistics.
    pub fn stats(&self) -> Result<LlmCacheStats> {
        let guard = self.lock_state()?;
        Ok(guard.stats)
    }

    /// Record or verify the prompt template stored in `<path>/prompt_template.txt`.
    ///
    /// Rejects cache reuse with a different prompt template via [`spacy_infra::error::SpacyError::Config`].
    pub fn initialize_prompt_template(&self, prompt_template: &str) -> Result<()> {
        let mut guard = self.lock_state()?;
        guard.prompt_template = Some(prompt_template.to_string());

        let Some(ref dir) = self.config.path else {
            return Ok(());
        };
        let tpl_path = dir.join(PROMPT_TEMPLATE_FILE_NAME);
        if tpl_path.exists() {
            let existing = fs::read_to_string(&tpl_path)?;
            if existing != prompt_template {
                return Err(config_err(format!(
                    "prompt template in cache directory '{}' does not match current task prompt template; clear or change the cache directory",
                    tpl_path.display()
                )));
            }
        } else {
            fs::write(&tpl_path, prompt_template)?;
        }
        Ok(())
    }

    /// Look up a cached processed [`Doc`] by its deterministic key, loading its `.spacy` batch
    /// from disk when needed (with bounded memory eviction and `Option<u64>` lookup so
    /// `batch_id == 0` is handled accurately).
    pub fn get(
        &self,
        doc: &Doc,
        task_fingerprint: &str,
        backend_id: &str,
        vocab: &Arc<Vocab>,
    ) -> Result<Option<Doc>> {
        if self.config.path.is_none() {
            return Ok(None);
        }
        let key = compute_cache_key(doc, task_fingerprint, backend_id);
        let mut guard = self.lock_state()?;

        if let Some(&pending_idx) = guard.pending_index.get(&key)
            && let Some(cached_doc) = guard.pending_queue.get(pending_idx).map(|(_, d)| d.clone())
        {
            guard.stats.hit += 1;
            return Ok(Some(cached_doc));
        }

        let batch_id_opt: Option<u64> = guard.doc_to_batch.get(&key).copied();
        let Some(batch_id) = batch_id_opt else {
            guard.stats.missed += 1;
            return Ok(None);
        };

        if !guard.loaded_batches.contains_key(&batch_id) {
            let dir = self
                .config
                .path
                .as_ref()
                .ok_or_else(|| config_err("cache directory path is not configured"))?;
            let batch_path = batch_file_path(dir, batch_id);
            if !batch_path.exists() {
                return Err(invalid_input_err(format!(
                    "cached batch file '{}' referenced by index is missing",
                    batch_path.display()
                )));
            }
            let doc_bin = DocBin::from_disk(&batch_path)?;
            let docs = doc_bin.get_docs(Arc::clone(vocab))?;
            let mut batch_map = BTreeMap::new();
            for loaded_doc in docs {
                let loaded_key = compute_cache_key(&loaded_doc, task_fingerprint, backend_id);
                batch_map.insert(loaded_key, loaded_doc);
            }

            while guard.loaded_batches.len() >= self.config.max_batches_in_mem {
                if let Some(evict_id) = guard.loaded_order.pop_front() {
                    guard.loaded_batches.remove(&evict_id);
                } else {
                    break;
                }
            }
            guard.loaded_order.push_back(batch_id);
            guard.loaded_batches.insert(batch_id, batch_map);
        }

        if let Some(cached) = guard
            .loaded_batches
            .get(&batch_id)
            .and_then(|batch| batch.get(&key))
            .cloned()
        {
            guard.stats.hit += 1;
            Ok(Some(cached))
        } else {
            guard.stats.missed += 1;
            Ok(None)
        }
    }

    /// Add a processed [`Doc`] to the cache queue, flushing a `.spacy` batch file to disk
    /// whenever the queue reaches `config.batch_size`.
    pub fn add(&self, doc: &Doc, task_fingerprint: &str, backend_id: &str) -> Result<()> {
        if self.config.path.is_none() {
            return Ok(());
        }
        let key = compute_cache_key(doc, task_fingerprint, backend_id);
        let mut guard = self.lock_state()?;

        if let Some(&idx) = guard.pending_index.get(&key) {
            if let Some(slot) = guard.pending_queue.get_mut(idx) {
                slot.1 = doc.clone();
            }
        } else {
            let idx = guard.pending_queue.len();
            guard.pending_queue.push((key, doc.clone()));
            guard.pending_index.insert(key, idx);
            guard.stats.added += 1;
        }

        if guard.pending_queue.len() >= self.config.batch_size {
            self.persist_locked(&mut guard)?;
        }
        Ok(())
    }

    /// Flush any pending in-memory cached documents to disk immediately.
    pub fn flush(&self) -> Result<()> {
        if self.config.path.is_none() {
            return Ok(());
        }
        let mut guard = self.lock_state()?;
        if !guard.pending_queue.is_empty() {
            self.persist_locked(&mut guard)?;
        }
        Ok(())
    }

    fn persist_locked(&self, guard: &mut LlmCacheState) -> Result<()> {
        let Some(ref dir) = self.config.path else {
            return Ok(());
        };
        if guard.pending_queue.is_empty() {
            return Ok(());
        }

        let doc_keys: Vec<u64> = guard.pending_queue.iter().map(|(k, _)| *k).collect();
        let batch_id = compute_batch_id(&doc_keys);
        let batch_path = batch_file_path(dir, batch_id);

        let mut doc_bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true)?;
        for (_, doc) in &guard.pending_queue {
            doc_bin.add(doc)?;
        }
        doc_bin.to_disk(&batch_path)?;

        let index_path = dir.join(INDEX_FILE_NAME);
        let mut index_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&index_path)?;
        for &doc_key in &doc_keys {
            let mut line_map = BTreeMap::new();
            line_map.insert(doc_key.to_string(), batch_id.to_string());
            let json_line = json_dumps(&line_map)?;
            writeln!(index_file, "{json_line}")?;
            guard.doc_to_batch.insert(doc_key, batch_id);
        }
        index_file.flush()?;

        let count = guard.pending_queue.len();
        guard.pending_queue.clear();
        guard.pending_index.clear();
        guard.stats.persisted += count;
        Ok(())
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, LlmCacheState>> {
        self.state
            .lock()
            .map_err(|_| internal_err("LlmCache internal mutex poisoned"))
    }
}

fn batch_file_path(dir: &Path, batch_id: u64) -> PathBuf {
    dir.join(format!("{batch_id}.spacy"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, UserDataKey};
    use std::sync::atomic::{AtomicU64, Ordering};

    static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_cache_dir(label: &str) -> PathBuf {
        let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_llm_cache_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        dir
    }

    #[test]
    fn cache_rejects_zero_limits_and_roundtrips_docbin_with_user_data() {
        assert!(
            LlmCache::new(LlmCacheConfig {
                path: None,
                batch_size: 0,
                max_batches_in_mem: 4,
            })
            .is_err()
        );
        assert!(
            LlmCache::new(LlmCacheConfig {
                path: None,
                batch_size: 4,
                max_batches_in_mem: 0,
            })
            .is_err()
        );

        let dir = temp_cache_dir("rt");
        let cache = LlmCache::new(LlmCacheConfig {
            path: Some(dir.clone()),
            batch_size: 2,
            max_batches_in_mem: 1,
        })
        .unwrap();
        cache
            .initialize_prompt_template("Hello {{ text }}")
            .unwrap();

        let vocab = Arc::new(Vocab::new());
        vocab
            .set_doc_extension(
                "llm_reply",
                ExtensionSpec::default_value(ExtValue::Null),
                false,
            )
            .unwrap();

        let mut d1 = Doc::from_words(Arc::clone(&vocab), &["alpha"], None).unwrap();
        d1.user_data_mut().insert(
            UserDataKey::doc_ext("llm_reply"),
            ExtValue::String(String::from("r1")),
        );
        let mut d2 = Doc::from_words(Arc::clone(&vocab), &["beta"], None).unwrap();
        d2.user_data_mut().insert(
            UserDataKey::doc_ext("llm_reply"),
            ExtValue::String(String::from("r2")),
        );

        cache.add(&d1, "task_fp", "mock").unwrap();
        cache.add(&d2, "task_fp", "mock").unwrap();
        assert_eq!(cache.stats().unwrap().persisted, 2);

        // Reload in a brand-new cache + fresh vocab
        let cache2 = LlmCache::new(LlmCacheConfig {
            path: Some(dir.clone()),
            batch_size: 2,
            max_batches_in_mem: 1,
        })
        .unwrap();
        cache2
            .initialize_prompt_template("Hello {{ text }}")
            .unwrap();
        assert!(cache2.initialize_prompt_template("DIFFERENT").is_err());

        let vocab2 = Arc::new(Vocab::new());
        let query1 = Doc::from_words(Arc::clone(&vocab2), &["alpha"], None).unwrap();
        let hit1 = cache2
            .get(&query1, "task_fp", "mock", &vocab2)
            .unwrap()
            .expect("d1 must hit cache");
        assert_eq!(
            hit1.user_data().get(&UserDataKey::doc_ext("llm_reply")),
            Some(&ExtValue::String(String::from("r1")))
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
