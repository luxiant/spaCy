//! Baseline no-op LLM task (`spacy.NoOp.v1` and `spacy.NoOpNoShards.v1` alias) (`DQ-327`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, from_bytes_map, from_disk_dir, to_bytes_map,
    to_disk_dir,
};
use spacy_infra::error::Result;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::error::invalid_input_err;
use crate::ty::{DocPrompts, LlmTask, PromptInput, ShardSpan};

// DD:DQ-327 — Implement serializable NoOpTask (spacy.NoOp.v1 and spacy.NoOpNoShards.v1) emitting empty prompts and passing Docs through unchanged.

/// Canonical `@llm_tasks` registry identifier for [`NoOpTask`].
pub const NOOP_TASK_NAME: &str = "spacy.NoOp.v1";
/// Non-sharding upstream alias `@llm_tasks` identifier for [`NoOpTask`].
pub const NOOP_NO_SHARDS_TASK_NAME: &str = "spacy.NoOpNoShards.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NoOpTaskCfg {
    name: String,
}

/// Baseline no-op task emitting an empty prompt (`""`) per document, ignoring responses, and
/// leaving documents unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoOpTask {
    name: String,
}

impl Default for NoOpTask {
    fn default() -> Self {
        Self::new()
    }
}

impl NoOpTask {
    /// Construct a new [`NoOpTask`] registered as `"spacy.NoOp.v1"`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            name: String::from(NOOP_TASK_NAME),
        }
    }

    /// Construct a new [`NoOpTask`] registered under the `"spacy.NoOpNoShards.v1"` alias.
    #[must_use]
    pub fn no_shards() -> Self {
        Self {
            name: String::from(NOOP_NO_SHARDS_TASK_NAME),
        }
    }
}

impl LlmTask for NoOpTask {
    fn name(&self) -> &str {
        &self.name
    }

    fn prompt_template(&self) -> Option<&str> {
        Some("")
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        _context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        Ok(docs
            .iter()
            .map(|doc| DocPrompts {
                prompts: vec![PromptInput::Text(String::new())],
                shards: vec![ShardSpan::new(0, doc.len())],
            })
            .collect())
    }

    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()> {
        if docs.len() != shards.len() || docs.len() != responses.len() {
            return Err(invalid_input_err(format!(
                "NoOpTask batch length mismatch: docs={}, shards={}, responses={}",
                docs.len(),
                shards.len(),
                responses.len()
            )));
        }
        for (idx, (doc_shards, doc_resps)) in shards.iter().zip(responses.iter()).enumerate() {
            if doc_shards.len() != doc_resps.len() {
                return Err(invalid_input_err(format!(
                    "NoOpTask shard length mismatch for document {idx}: shards={}, responses={}",
                    doc_shards.len(),
                    doc_resps.len()
                )));
            }
        }
        Ok(())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let payload = NoOpTaskCfg {
            name: self.name.clone(),
        };
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("cfg", Box::new(move || msgpack_dumps(&payload)));
        to_bytes_map(&getters, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let mut restored_name: Option<String> = None;
        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            setters.insert(
                "cfg",
                Box::new(|b| {
                    let parsed: NoOpTaskCfg = msgpack_loads(b)?;
                    restored_name = Some(parsed.name);
                    Ok(())
                }),
            );
            from_bytes_map(bytes, &mut setters, exclude)?;
        }
        if let Some(name) = restored_name {
            self.name = name;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let payload = NoOpTaskCfg {
            name: self.name.clone(),
        };
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "cfg",
            Box::new(move |p| {
                let data = msgpack_dumps(&payload)?;
                fs::write(p, data)?;
                Ok(())
            }),
        );
        to_disk_dir(path, &writers, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let mut restored_name: Option<String> = None;
        {
            let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
            readers.insert(
                "cfg",
                Box::new(|p| {
                    if p.exists() {
                        let data = fs::read(p)?;
                        let parsed: NoOpTaskCfg = msgpack_loads(&data)?;
                        restored_name = Some(parsed.name);
                    }
                    Ok(())
                }),
            );
            from_disk_dir(path, &mut readers, exclude)?;
        }
        if let Some(name) = restored_name {
            self.name = name;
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
