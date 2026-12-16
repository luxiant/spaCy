//! Compositional task cores ([`BuiltinTaskCore`], [`LabelledTaskCore`]) shared across built-in
//! LLM tasks (`DQ-323`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, from_bytes_map, from_disk_dir, to_bytes_map,
    to_disk_dir,
};
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::error::{domain_err, invalid_input_err};
use crate::normalizer::{BuiltinNormalizer, NormalizerKind};
use crate::tasks::sharding::{SerializedShardMapper, ShardMapperKind, shard_text};
use crate::templates::{PromptTemplate, TemplateContext};
use crate::ty::{
    DocPrompts, FewShotExample, PromptInput, ShardSpan, TaskResponseParser,
    ensure_normalizer_serializable,
};

// DD:DQ-323 — Implement compositional BuiltinTaskCore and LabelledTaskCore with deterministic exclude serialization ("cfg", "template", "examples") and strict label syncing.

/// Compositional core shared by template-driven built-in LLM tasks.
#[derive(Debug, Clone)]
pub struct BuiltinTaskCore {
    /// Compiled Jinja2 prompt template.
    pub template: PromptTemplate,
    /// Optional few-shot examples injected into prompts as `prompt_examples`.
    pub examples: Vec<FewShotExample>,
    /// Sharding mapper strategy.
    pub shard_mapper: ShardMapperKind,
    /// Output/label string normalizer.
    pub normalizer: NormalizerKind,
    /// Swappable response parser.
    pub response_parser: TaskResponseParser,
    /// Serializable task configuration section.
    pub cfg: ConfigSection,
}

impl BuiltinTaskCore {
    /// Construct a new [`BuiltinTaskCore`].
    #[must_use]
    pub fn new(
        template: PromptTemplate,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
        cfg: ConfigSection,
    ) -> Self {
        Self {
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            cfg,
        }
    }

    /// Return `true` when all attached strategies (shard mapper, normalizer, response parser)
    /// support deterministic serialization.
    #[must_use]
    pub fn is_serializable(&self) -> bool {
        self.shard_mapper.is_serializable()
            && self.normalizer.is_serializable()
            && self.response_parser.is_serializable()
    }

    /// Generate shard prompts and shard spans for `docs`, injecting `text`, `prompt_examples`
    /// (explicitly passed even when empty for [`crate::templates::UndefinedPolicy::Strict`]
    /// compatibility), and task-specific variables from `extra_data`.
    pub fn generate_prompts_with_data<F>(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
        extra_data: F,
    ) -> Result<Vec<DocPrompts>>
    where
        F: Fn(&Doc, ShardSpan, usize, usize, usize) -> Result<TemplateContext>,
    {
        let examples_val = ExtValue::Array(
            self.examples
                .iter()
                .map(FewShotExample::to_ext_value)
                .collect(),
        );
        let mut batch = Vec::with_capacity(docs.len());

        for (i_doc, doc) in docs.iter().enumerate() {
            let shards =
                self.shard_mapper
                    .map_doc(doc, context_length, &|span, i_shard, n_shards| {
                        let mut ctx = extra_data(doc, span, i_shard, i_doc, n_shards)?;
                        if !ctx.contains_key("text") {
                            ctx.insert(
                                String::from("text"),
                                ExtValue::String(shard_text(doc, span)?),
                            );
                        }
                        if !ctx.contains_key("prompt_examples") {
                            ctx.insert(String::from("prompt_examples"), examples_val.clone());
                        }
                        self.template.render(&ctx)
                    })?;

            let n_shards = shards.len();
            let mut prompts = Vec::with_capacity(n_shards);
            for (i_shard, &span) in shards.iter().enumerate() {
                let mut ctx = extra_data(doc, span, i_shard, i_doc, n_shards)?;
                if !ctx.contains_key("text") {
                    ctx.insert(
                        String::from("text"),
                        ExtValue::String(shard_text(doc, span)?),
                    );
                }
                if !ctx.contains_key("prompt_examples") {
                    ctx.insert(String::from("prompt_examples"), examples_val.clone());
                }
                let rendered = self.template.render(&ctx)?;
                prompts.push(PromptInput::Text(rendered));
            }
            batch.push(DocPrompts { prompts, shards });
        }

        Ok(batch)
    }

    /// Validate document, shard, and response alignment and run `self.response_parser`.
    pub fn parse_and_validate_responses(
        &self,
        docs: &[Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<Vec<Vec<String>>> {
        if docs.len() != shards.len() {
            return Err(invalid_input_err(format!(
                "shard batch length ({}) does not match doc batch length ({})",
                shards.len(),
                docs.len()
            )));
        }
        if docs.len() != responses.len() {
            return Err(invalid_input_err(format!(
                "response batch length ({}) does not match doc batch length ({})",
                responses.len(),
                docs.len()
            )));
        }
        for (idx, ((doc, doc_shards), doc_resps)) in docs
            .iter()
            .zip(shards.iter())
            .zip(responses.iter())
            .enumerate()
        {
            if doc_shards.len() != doc_resps.len() {
                return Err(invalid_input_err(format!(
                    "response shard count ({}) does not match shard count ({}) for document {idx}",
                    doc_resps.len(),
                    doc_shards.len()
                )));
            }
            for span in doc_shards {
                if span.end > doc.len() || span.start > span.end {
                    return Err(invalid_input_err(format!(
                        "shard span [{}..{}) out of bounds for document {idx} of length {}",
                        span.start,
                        span.end,
                        doc.len()
                    )));
                }
            }
        }
        self.response_parser.parse(shards, responses)
    }

    /// Compute a deterministic cache fingerprint string covering template, examples, and cfg.
    #[must_use]
    pub fn cache_fingerprint(&self, task_name: &str) -> String {
        let mut buf = Vec::new();
        for (k, v) in self.cfg.entries() {
            buf.extend_from_slice(k.as_bytes());
            buf.push(b'=');
            buf.extend_from_slice(format!("{v:?}").as_bytes());
            buf.push(b';');
        }
        let cfg_hash = spacy_infra::hash::hash64(&buf, 0);

        let mut ex_buf = Vec::new();
        for ex in &self.examples {
            for (k, v) in &ex.fields {
                ex_buf.extend_from_slice(k.as_bytes());
                ex_buf.push(b'=');
                ex_buf.extend_from_slice(format!("{v:?}").as_bytes());
                ex_buf.push(b';');
            }
            ex_buf.push(b'|');
        }
        let ex_hash = spacy_infra::hash::hash64(&ex_buf, 0);
        format!(
            "{task_name}|tpl:{}|ex:{ex_hash:016x}|cfg:{cfg_hash:016x}",
            self.template.source()
        )
    }

    fn ensure_serializable(&self) -> Result<(SerializedShardMapper, BuiltinNormalizer, String)> {
        let shard_ser = self.shard_mapper.to_serializable()?;
        ensure_normalizer_serializable(&self.normalizer)?;
        let norm_ser = self.normalizer.as_serializable_builtin()?;
        let parser_name = self.response_parser.serializable_name()?.to_string();
        Ok((shard_ser, norm_ser, parser_name))
    }

    fn encode_cfg_bundle(&self) -> Result<Vec<u8>> {
        let (shard_ser, norm_ser, parser_name) = self.ensure_serializable()?;
        let mut cfg_doc = Config::new();
        cfg_doc
            .root_mut()
            .insert("cfg", ConfigValue::Section(self.cfg.clone()));
        let bundle = SerializedTaskCfg {
            cfg_str: cfg_doc.to_str()?,
            shard_mapper: shard_ser,
            normalizer: norm_ser,
            response_parser_name: parser_name,
        };
        msgpack_dumps(&bundle)
    }

    fn decode_cfg_bundle(&mut self, bytes: &[u8]) -> Result<()> {
        let bundle: SerializedTaskCfg = msgpack_loads(bytes)?;
        let parsed = Config::from_str(&bundle.cfg_str)?;
        let cfg_section = match parsed.root().get("cfg") {
            Some(ConfigValue::Section(sec)) => sec.clone(),
            _ => ConfigSection::new(),
        };
        self.cfg = cfg_section;
        self.shard_mapper = ShardMapperKind::from_serializable(bundle.shard_mapper)?;
        self.normalizer = NormalizerKind::Builtin(bundle.normalizer);
        self.response_parser = TaskResponseParser::Builtin(bundle.response_parser_name);
        Ok(())
    }

    /// Deterministically serialize this task core with `exclude` keys `"cfg"`, `"template"`, `"examples"`.
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let _validated = self.ensure_serializable()?;
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("cfg", Box::new(|| self.encode_cfg_bundle()));
        getters.insert("template", Box::new(|| self.template.to_bytes()));
        getters.insert("examples", Box::new(|| msgpack_dumps(&self.examples)));
        to_bytes_map(&getters, exclude)
    }

    /// Deterministically deserialize this task core with `exclude` keys `"cfg"`, `"template"`, `"examples"`.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let mut new_cfg: Option<Vec<u8>> = None;
        let mut new_template: Option<PromptTemplate> = None;
        let mut new_examples: Option<Vec<FewShotExample>> = None;

        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            setters.insert(
                "cfg",
                Box::new(|b| {
                    new_cfg = Some(b.to_vec());
                    Ok(())
                }),
            );
            setters.insert(
                "template",
                Box::new(|b| {
                    new_template = Some(PromptTemplate::from_bytes(b)?);
                    Ok(())
                }),
            );
            setters.insert(
                "examples",
                Box::new(|b| {
                    new_examples = Some(msgpack_loads(b)?);
                    Ok(())
                }),
            );
            from_bytes_map(bytes, &mut setters, exclude)?;
        }

        if let Some(cfg_bytes) = new_cfg {
            self.decode_cfg_bundle(&cfg_bytes)?;
        }
        if let Some(tpl) = new_template {
            self.template = tpl;
        }
        if let Some(examples) = new_examples {
            self.examples = examples;
        }
        Ok(())
    }

    /// Persist this task core into a directory with `exclude` keys `"cfg"`, `"template"`, `"examples"`.
    pub fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let _validated = self.ensure_serializable()?;
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "cfg",
            Box::new(|p| {
                let data = self.encode_cfg_bundle()?;
                fs::write(p, data)?;
                Ok(())
            }),
        );
        writers.insert(
            "template",
            Box::new(|p| {
                let data = self.template.to_bytes()?;
                fs::write(p, data)?;
                Ok(())
            }),
        );
        writers.insert(
            "examples",
            Box::new(|p| {
                let data = msgpack_dumps(&self.examples)?;
                fs::write(p, data)?;
                Ok(())
            }),
        );
        to_disk_dir(path, &writers, exclude)
    }

    /// Load this task core from a directory with `exclude` keys `"cfg"`, `"template"`, `"examples"`.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let mut new_cfg: Option<Vec<u8>> = None;
        let mut new_template: Option<PromptTemplate> = None;
        let mut new_examples: Option<Vec<FewShotExample>> = None;

        {
            let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
            readers.insert(
                "cfg",
                Box::new(|p| {
                    if p.exists() {
                        new_cfg = Some(fs::read(p)?);
                    }
                    Ok(())
                }),
            );
            readers.insert(
                "template",
                Box::new(|p| {
                    if p.exists() {
                        let bytes = fs::read(p)?;
                        new_template = Some(PromptTemplate::from_bytes(&bytes)?);
                    }
                    Ok(())
                }),
            );
            readers.insert(
                "examples",
                Box::new(|p| {
                    if p.exists() {
                        let bytes = fs::read(p)?;
                        new_examples = Some(msgpack_loads(&bytes)?);
                    }
                    Ok(())
                }),
            );
            from_disk_dir(path, &mut readers, exclude)?;
        }

        if let Some(cfg_bytes) = new_cfg {
            self.decode_cfg_bundle(&cfg_bytes)?;
        }
        if let Some(tpl) = new_template {
            self.template = tpl;
        }
        if let Some(examples) = new_examples {
            self.examples = examples;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SerializedTaskCfg {
    cfg_str: String,
    shard_mapper: SerializedShardMapper,
    normalizer: BuiltinNormalizer,
    response_parser_name: String,
}

/// Compositional labelled task core extending [`BuiltinTaskCore`] with deterministic label
/// management, optional label definitions, and normalized lookup mapping (`DQ-323`).
#[derive(Debug, Clone)]
pub struct LabelledTaskCore {
    /// Underlying template, example, sharding, normalizer, and serialization core.
    pub core: BuiltinTaskCore,
    /// Deterministically sorted canonical label set.
    labels: BTreeSet<String>,
    /// Optional canonical label -> human-readable description map.
    label_definitions: BTreeMap<String, String>,
    /// Normalized label -> canonical label map for response matching.
    label_map: BTreeMap<String, String>,
}

impl LabelledTaskCore {
    /// Construct a new [`LabelledTaskCore`], validating all initial labels and synchronizing `cfg["labels"]`.
    pub fn new(
        core: BuiltinTaskCore,
        initial_labels: impl IntoIterator<Item = String>,
        label_definitions: BTreeMap<String, String>,
    ) -> Result<Self> {
        let mut this = Self {
            core,
            labels: BTreeSet::new(),
            label_definitions: BTreeMap::new(),
            label_map: BTreeMap::new(),
        };
        for label in initial_labels {
            let def = label_definitions.get(&label).map(String::as_str);
            this.add_label(&label, def)?;
        }
        for (k, v) in label_definitions {
            if !k.trim().is_empty() {
                this.label_definitions.insert(k, v);
            }
        }
        this.sync_cfg_labels();
        Ok(this)
    }

    /// Return all canonical labels in deterministic ascending order.
    #[must_use]
    pub fn labels(&self) -> Vec<String> {
        self.labels.iter().cloned().collect()
    }

    /// Return the label definitions map.
    #[must_use]
    pub fn label_definitions(&self) -> &BTreeMap<String, String> {
        &self.label_definitions
    }

    /// Return the normalized-label -> canonical-label map.
    #[must_use]
    pub fn label_map(&self) -> &BTreeMap<String, String> {
        &self.label_map
    }

    /// Resolve a raw model output label to its canonical registered label using `core.normalizer`.
    #[must_use]
    pub fn match_label(&self, raw: &str) -> Option<&str> {
        let normalized = self.core.normalizer.normalize(raw);
        self.label_map.get(&normalized).map(String::as_str)
    }

    /// Add `label` (and optional `label_definition`), rejecting empty or whitespace-only strings
    /// with spaCy error code `E187`.
    ///
    /// Returns `Ok(1)` if newly added or `Ok(0)` if already present.
    pub fn add_label(&mut self, label: &str, label_definition: Option<&str>) -> Result<usize> {
        if label.trim().is_empty() {
            return Err(domain_err(
                "E187",
                "Only non-empty strings are valid labels for labelled LLM tasks.",
            ));
        }
        if self.labels.contains(label) {
            if let Some(def) = label_definition {
                self.label_definitions
                    .insert(label.to_string(), def.to_string());
            }
            return Ok(0);
        }
        let normalized = self.core.normalizer.normalize(label);
        self.labels.insert(label.to_string());
        self.label_map.insert(normalized, label.to_string());
        if let Some(def) = label_definition {
            self.label_definitions
                .insert(label.to_string(), def.to_string());
        }
        self.sync_cfg_labels();
        Ok(1)
    }

    /// Clear all labels, definitions, and normalized lookup entries and synchronize `cfg["labels"]`.
    pub fn clear(&mut self) {
        self.labels.clear();
        self.label_definitions.clear();
        self.label_map.clear();
        self.sync_cfg_labels();
    }

    /// Rebuild `labels`, `label_map`, and `label_definitions` from `self.core.cfg` after deserialization.
    pub fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg_labels: Vec<String> = match self.core.cfg.get("labels") {
            Some(ConfigValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        ConfigValue::String(s) => out.push(s.clone()),
                        other => {
                            return Err(invalid_input_err(format!(
                                "expected string entry in cfg['labels'], got {other:?}"
                            )));
                        }
                    }
                }
                out
            }
            _ => Vec::new(),
        };
        let cfg_defs: BTreeMap<String, String> = match self.core.cfg.get("label_definitions") {
            Some(ConfigValue::Section(sec)) => {
                let mut out = BTreeMap::new();
                for (k, v) in sec.entries() {
                    if let ConfigValue::String(s) = v {
                        out.insert(k.clone(), s.clone());
                    }
                }
                out
            }
            _ => BTreeMap::new(),
        };

        self.labels.clear();
        self.label_map.clear();
        self.label_definitions = cfg_defs;
        for label in cfg_labels {
            let def = self.label_definitions.get(&label).cloned();
            self.add_label(&label, def.as_deref())?;
        }
        Ok(())
    }

    fn sync_cfg_labels(&mut self) {
        let arr = self
            .labels
            .iter()
            .cloned()
            .map(ConfigValue::String)
            .collect();
        self.core.cfg.insert("labels", ConfigValue::Array(arr));

        let mut defs_sec = ConfigSection::new();
        for (k, v) in &self.label_definitions {
            defs_sec.insert(k.clone(), ConfigValue::String(v.clone()));
        }
        self.core
            .cfg
            .insert("label_definitions", ConfigValue::Section(defs_sec));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates::DEFAULT_RAW_TEMPLATE_V1;

    #[test]
    fn labelled_task_core_syncs_cfg_and_rejects_empty_label() {
        let core = BuiltinTaskCore::new(
            PromptTemplate::from_str(DEFAULT_RAW_TEMPLATE_V1).unwrap(),
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin("spacy.RawParser.v1"),
            ConfigSection::new(),
        );
        let mut labelled = LabelledTaskCore::new(core, Vec::new(), BTreeMap::new()).unwrap();
        let err = labelled.add_label("   ", None).unwrap_err();
        assert_eq!(err.code(), Some("E187"));

        assert_eq!(
            labelled.add_label("PERSON", Some("Human being")).unwrap(),
            1
        );
        assert_eq!(labelled.add_label("PERSON", None).unwrap(), 0);
        assert_eq!(labelled.add_label("ORG", None).unwrap(), 1);
        assert_eq!(labelled.labels(), vec!["ORG", "PERSON"]);
        assert_eq!(labelled.match_label("  person "), Some("PERSON"));

        let bytes = labelled.core.to_bytes(&[]).unwrap();
        let mut restored = LabelledTaskCore::new(
            BuiltinTaskCore::new(
                PromptTemplate::from_str("{{ text }}").unwrap(),
                Vec::new(),
                ShardMapperKind::Doc,
                NormalizerKind::default(),
                TaskResponseParser::builtin("spacy.RawParser.v1"),
                ConfigSection::new(),
            ),
            Vec::new(),
            BTreeMap::new(),
        )
        .unwrap();
        restored.core.from_bytes(&bytes, &[]).unwrap();
        restored.sync_from_cfg().unwrap();
        assert_eq!(restored.labels(), vec!["ORG", "PERSON"]);
        assert_eq!(
            restored
                .label_definitions()
                .get("PERSON")
                .map(String::as_str),
            Some("Human being")
        );
    }
}
