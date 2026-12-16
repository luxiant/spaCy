//! Entity linking LLM task (`spacy.EntityLinker.v1`), unidirectional `spacy_rules::kb`
//! `KnowledgeBase` integration, stateless candidate selection (`spacy.CandidateSelector.v1`),
//! KB loaders (`spacy.KBFileLoader.v1`, `spacy.KBObjectLoader.v1`), entity description CSV reader
//! (`spacy.EntityDescriptionReader.v1`), and `spacy.EntityLinkerShardReducer.v1`
//! (`DQ-337`, `DQ-338`, `DQ-340`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::ConfigSection;
use spacy_infra::error::Result;
use spacy_infra::serde::read_yaml;
use spacy_rules::kb::{InMemoryLookupKB, KnowledgeBase, get_candidates};
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, score_links};

use crate::diag::warn_llm;
use crate::error::{config_err, invalid_input_err};
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::BuiltinTaskCore;
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_ENTITY_LINKER_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-337 — Implement EntityLinkerTask (spacy.EntityLinker.v1) consuming spacy_rules::kb::KnowledgeBase unidirectionally, stateless &self Send + Sync candidate selection, 4 auxiliary factories, strict KB validation, and safe "NIL" recovery.
// DD:DQ-340 — Connect EntityLinkerTask::score to spacy_training::scorer::score_links (nel_*).

/// Canonical `@llm_tasks` identifier for [`EntityLinkerTask`].
pub const ENTITY_LINKER_TASK_NAME: &str = "spacy.EntityLinker.v1";
/// Canonical `@llm_misc` identifier for [`EntityLinkerShardReducer`].
pub const ENTITY_LINKER_SHARD_REDUCER_NAME: &str = "spacy.EntityLinkerShardReducer.v1";
/// Canonical `@llm_misc` identifier for [`KbFileLoader`].
pub const KB_FILE_LOADER_NAME: &str = "spacy.KBFileLoader.v1";
/// Canonical `@llm_misc` identifier for [`KbObjectLoader`].
pub const KB_OBJECT_LOADER_NAME: &str = "spacy.KBObjectLoader.v1";
/// Canonical `@llm_misc` identifier for [`read_entity_descriptions_csv`].
pub const ENTITY_DESCRIPTION_READER_NAME: &str = "spacy.EntityDescriptionReader.v1";
/// Canonical `@llm_misc` identifier for [`KbCandidateSelector`].
pub const CANDIDATE_SELECTOR_NAME: &str = "spacy.CandidateSelector.v1";
/// Standard spaCy NIL identifier for unlinked entity mentions (`EntityLinker.NIL`).
pub const ENTITY_LINKER_NIL: &str = "NIL";
/// Default fallback entity description matching upstream `UNAVAILABLE_ENTITY_DESC`.
pub const UNAVAILABLE_ENTITY_DESC: &str = "This entity doesn't have a description.";
/// Default maximum number of candidates included per mention in [`KbCandidateSelector`].
pub const DEFAULT_CANDIDATE_TOP_N: usize = 5;

/// Candidate entity entry paired with its textual description.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityCandidate {
    /// Knowledge base identifier (for example `"Q42"` or `"NIL"`).
    pub id: String,
    /// Human-readable entity description presented in the prompt.
    pub description: String,
}

impl EntityCandidate {
    /// Construct a new [`EntityCandidate`].
    #[must_use]
    pub fn new(id: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
        }
    }
}

/// Object-safe, stateless candidate selector protocol (`&self` + `Send + Sync`) queried during
/// both prompt generation and response parsing without mutable per-call task state.
pub trait CandidateSelector: Send + Sync {
    /// Return top candidate entities for each entity wholly contained in `shard` of `doc`.
    fn select_candidates(&self, doc: &Doc, shard: ShardSpan) -> Result<Vec<Vec<EntityCandidate>>>;

    /// Return the description for `entity_id`, falling back to [`UNAVAILABLE_ENTITY_DESC`].
    fn get_entity_description(&self, entity_id: &str) -> String;

    /// Return `true` when the underlying knowledge base holds zero entities.
    fn is_empty_kb(&self) -> bool;
}

/// Object-safe knowledge-base loader protocol (`spacy.KBFileLoader.v1`, `spacy.KBObjectLoader.v1`).
pub trait KbLoader: Send + Sync {
    /// Load a [`KnowledgeBase`] instance together with its `entity_id -> description` map.
    fn load(&self, vocab: Arc<Vocab>)
    -> Result<(Arc<dyn KnowledgeBase>, BTreeMap<String, String>)>;
}

/// Read entity descriptions from a semicolon-delimited two-column CSV file (`id;description`),
/// matching upstream `spacy.EntityDescriptionReader.v1`.
///
/// Rejects missing files and files containing zero valid two-column rows.
pub fn read_entity_descriptions_csv(path: impl AsRef<Path>) -> Result<BTreeMap<String, String>> {
    let path = path.as_ref();
    if path.as_os_str().is_empty() {
        return Err(config_err(
            "EntityDescriptionReader CSV path must not be empty",
        ));
    }
    let content = fs::read_to_string(path)?;
    let mut descs = BTreeMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols = parse_semicolon_csv_row(line);
        if cols.len() != 2 {
            continue;
        }
        let id = cols[0].trim();
        let desc = cols[1].trim();
        if !id.is_empty() {
            descs.insert(id.to_string(), desc.to_string());
        }
    }
    if descs.is_empty() {
        return Err(invalid_input_err(format!(
            "invalid semicolon-delimited two-column entity description CSV at '{}': zero valid rows found",
            path.display()
        )));
    }
    Ok(descs)
}

fn parse_semicolon_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    let _escaped = chars.next();
                    current.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ';' if !in_quotes => {
                fields.push(std::mem::take(&mut current));
            }
            other => current.push(other),
        }
    }
    fields.push(current);
    fields
}

#[derive(Debug, Deserialize)]
struct KbYamlEntity {
    #[serde(default)]
    desc: Option<String>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct KbYamlAlias {
    alias: String,
    entities: Vec<String>,
    probabilities: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct KbYamlFile {
    entities: BTreeMap<String, KbYamlEntity>,
    #[serde(default)]
    aliases: Vec<KbYamlAlias>,
}

/// Knowledge-base file loader (`spacy.KBFileLoader.v1`) building an [`InMemoryLookupKB`] from a
/// YAML file containing `entities` and `aliases` sections (`DQ-337`).
#[derive(Debug, Clone)]
pub struct KbFileLoader {
    path: PathBuf,
}

impl KbFileLoader {
    /// Construct a [`KbFileLoader`] pointing at `path`.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if path.as_os_str().is_empty() {
            return Err(config_err("KBFileLoader path must not be empty"));
        }
        Ok(Self { path })
    }

    /// Return the configured YAML file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl KbLoader for KbFileLoader {
    fn load(
        &self,
        vocab: Arc<Vocab>,
    ) -> Result<(Arc<dyn KnowledgeBase>, BTreeMap<String, String>)> {
        if !self.path.exists() {
            return Err(config_err(format!(
                "KBFileLoader path does not exist: '{}'",
                self.path.display()
            )));
        }
        let kb_data: KbYamlFile = read_yaml(&self.path)?;
        if kb_data.entities.is_empty() {
            return Err(config_err(format!(
                "KBFileLoader YAML '{}' contains zero entities",
                self.path.display()
            )));
        }

        let mut vec_len: Option<usize> = None;
        let mut qids = Vec::with_capacity(kb_data.entities.len());
        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(kb_data.entities.len());
        let mut descs = BTreeMap::new();

        for (qid, entry) in kb_data.entities {
            if qid.trim().is_empty() {
                return Err(config_err("KBFileLoader YAML contains an empty entity ID"));
            }
            let emb = match entry.embedding {
                Some(v) if !v.is_empty() => v,
                Some(_) => {
                    return Err(config_err(format!(
                        "KBFileLoader entity '{qid}' has an empty embedding vector"
                    )));
                }
                None => vec![0.0_f32],
            };
            match vec_len {
                None => vec_len = Some(emb.len()),
                Some(expected) if expected != emb.len() => {
                    return Err(config_err(format!(
                        "KBFileLoader entity '{qid}' embedding length {} does not match expected {expected}",
                        emb.len()
                    )));
                }
                Some(_) => {}
            }
            if let Some(desc) = entry.desc {
                descs.insert(qid.clone(), desc);
            }
            qids.push(qid);
            vectors.push(emb);
        }

        let entity_vec_len = vec_len.ok_or_else(|| {
            config_err(format!(
                "KBFileLoader YAML '{}' contains zero entities",
                self.path.display()
            ))
        })?;
        let mut kb = InMemoryLookupKB::new(vocab, entity_vec_len)?;
        let qid_refs: Vec<&str> = qids.iter().map(String::as_str).collect();
        let freq_list = vec![1.0_f32; qids.len()];
        let vec_refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
        kb.set_entities(&qid_refs, &freq_list, &vec_refs)?;

        for alias in kb_data.aliases {
            let ent_refs: Vec<&str> = alias.entities.iter().map(String::as_str).collect();
            let _alias_id = kb.add_alias(&alias.alias, &ent_refs, &alias.probabilities)?;
        }

        let kb_arc: Arc<dyn KnowledgeBase> = Arc::new(kb);
        Ok((kb_arc, descs))
    }
}

/// Serialized knowledge-base directory loader (`spacy.KBObjectLoader.v1`) loading an
/// [`InMemoryLookupKB`] from disk alongside an optional semicolon CSV description file (`DQ-337`).
#[derive(Debug, Clone)]
pub struct KbObjectLoader {
    path: PathBuf,
    nlp_path: Option<PathBuf>,
    desc_path: Option<PathBuf>,
}

impl KbObjectLoader {
    /// Construct a [`KbObjectLoader`] targeting serialized KB directory `path`.
    pub fn new(
        path: impl Into<PathBuf>,
        nlp_path: Option<PathBuf>,
        desc_path: Option<PathBuf>,
    ) -> Result<Self> {
        let path = path.into();
        if path.as_os_str().is_empty() {
            return Err(config_err("KBObjectLoader path must not be empty"));
        }
        Ok(Self {
            path,
            nlp_path,
            desc_path,
        })
    }

    /// Return the serialized KB directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl KbLoader for KbObjectLoader {
    fn load(
        &self,
        vocab: Arc<Vocab>,
    ) -> Result<(Arc<dyn KnowledgeBase>, BTreeMap<String, String>)> {
        if !self.path.exists() {
            return Err(config_err(format!(
                "KBObjectLoader directory does not exist: '{}'",
                self.path.display()
            )));
        }

        let effective_vocab = if let Some(ref nlp_dir) = self.nlp_path {
            let vocab_dir = nlp_dir.join("vocab");
            if !vocab_dir.exists() {
                return Err(config_err(format!(
                    "KBObjectLoader nlp_path vocab directory does not exist: '{}'",
                    vocab_dir.display()
                )));
            }
            let loaded_vocab = Vocab::new();
            loaded_vocab.from_disk(&vocab_dir, &[])?;
            Arc::new(loaded_vocab)
        } else {
            vocab
        };

        let mut kb = InMemoryLookupKB::new(effective_vocab, 1)?;
        kb.from_disk(&self.path, &[])?;
        if kb.is_empty() {
            return Err(config_err(format!(
                "KBObjectLoader loaded an empty KnowledgeBase from '{}'",
                self.path.display()
            )));
        }

        let descs = match &self.desc_path {
            Some(dp) => read_entity_descriptions_csv(dp)?,
            None => BTreeMap::new(),
        };

        let kb_arc: Arc<dyn KnowledgeBase> = Arc::new(kb);
        Ok((kb_arc, descs))
    }
}

/// Knowledge-base candidate selector (`spacy.CandidateSelector.v1`) querying `spacy_rules::kb`
/// deterministically by descending `prior_prob` (`DQ-337`).
pub struct KbCandidateSelector {
    kb: Arc<dyn KnowledgeBase>,
    descriptions: BTreeMap<String, String>,
    top_n: usize,
}

fn kb_is_empty(kb: &dyn KnowledgeBase) -> bool {
    match kb.as_any().downcast_ref::<InMemoryLookupKB>() {
        Some(mem_kb) => mem_kb.is_empty(),
        None => kb.entity_vector_length() == 0,
    }
}

impl std::fmt::Debug for KbCandidateSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KbCandidateSelector")
            .field("is_empty_kb", &kb_is_empty(self.kb.as_ref()))
            .field("n_descriptions", &self.descriptions.len())
            .field("top_n", &self.top_n)
            .finish()
    }
}

impl KbCandidateSelector {
    /// Construct a [`KbCandidateSelector`] directly from an already-populated [`KnowledgeBase`].
    ///
    /// Rejects empty knowledge bases and `top_n == 0`.
    pub fn from_kb(
        kb: Arc<dyn KnowledgeBase>,
        descriptions: BTreeMap<String, String>,
        top_n: usize,
    ) -> Result<Self> {
        if top_n == 0 {
            return Err(config_err("CandidateSelector top_n must be > 0"));
        }
        if kb_is_empty(kb.as_ref()) {
            return Err(config_err(
                "CandidateSelector requires a non-empty KnowledgeBase",
            ));
        }
        Ok(Self {
            kb,
            descriptions,
            top_n,
        })
    }

    /// Construct a [`KbCandidateSelector`] by running a [`KbLoader`] against `vocab`.
    pub fn from_loader(loader: &dyn KbLoader, vocab: Arc<Vocab>, top_n: usize) -> Result<Self> {
        let (kb, descriptions) = loader.load(vocab)?;
        Self::from_kb(kb, descriptions, top_n)
    }

    /// Return the configured `top_n` limit.
    #[must_use]
    pub const fn top_n(&self) -> usize {
        self.top_n
    }
}

impl CandidateSelector for KbCandidateSelector {
    fn select_candidates(&self, doc: &Doc, shard: ShardSpan) -> Result<Vec<Vec<EntityCandidate>>> {
        let mut results = Vec::new();
        for ent in doc.ents() {
            if ent.start() < shard.start || ent.end() > shard.end {
                continue;
            }
            let mut cands = get_candidates(self.kb.as_ref(), ent)?;
            cands.sort_by(|a, b| {
                b.prior_prob()
                    .total_cmp(&a.prior_prob())
                    .then_with(|| a.entity().cmp(&b.entity()))
            });
            if cands.is_empty() {
                results.push(vec![EntityCandidate::new(
                    ENTITY_LINKER_NIL,
                    UNAVAILABLE_ENTITY_DESC,
                )]);
            } else {
                let mut selected = Vec::with_capacity(self.top_n.min(cands.len()));
                for cand in cands.into_iter().take(self.top_n) {
                    let ent_id = cand.entity_()?.to_string();
                    let desc = self.get_entity_description(&ent_id);
                    selected.push(EntityCandidate::new(ent_id, desc));
                }
                results.push(selected);
            }
        }
        Ok(results)
    }

    fn get_entity_description(&self, entity_id: &str) -> String {
        match self.descriptions.get(entity_id) {
            Some(desc) => desc.clone(),
            None => {
                if entity_id != ENTITY_LINKER_NIL {
                    warn_llm(
                        "entity_linker",
                        &format!("entity '{entity_id}' has no description; using fallback text"),
                    );
                }
                String::from(UNAVAILABLE_ENTITY_DESC)
            }
        }
    }

    fn is_empty_kb(&self) -> bool {
        kb_is_empty(self.kb.as_ref())
    }
}

/// Extract entities wholly contained in `shard` of `doc` as `(start_tok, end_tok, text)`.
fn shard_entity_spans(doc: &Doc, shard: ShardSpan) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for ent in doc.ents() {
        if ent.start() >= shard.start && ent.end() <= shard.end {
            out.push((ent.start(), ent.end(), ent.text().to_string()));
        }
    }
    out.sort_by_key(|(s, e, _)| (*s, *e));
    out
}

/// Highlight entities with `has_cands[i] == true` inside `shard` by wrapping them in `*...*`.
fn highlight_shard_entities(
    doc: &Doc,
    shard: ShardSpan,
    ents: &[(usize, usize, String)],
    has_cands: &[bool],
) -> Result<String> {
    if shard.is_empty() || doc.is_empty() {
        return Ok(String::new());
    }
    let mut starts: BTreeSet<usize> = BTreeSet::new();
    let mut ends: BTreeSet<usize> = BTreeSet::new();
    for (&(s, e, _), &hc) in ents.iter().zip(has_cands.iter()) {
        if hc && s < e {
            starts.insert(s);
            ends.insert(e - 1);
        }
    }

    let mut out = String::new();
    for tok_idx in shard.start..shard.end {
        let Some(tok) = doc.get(tok_idx) else {
            return Err(invalid_input_err(format!(
                "token index {tok_idx} out of bounds for Doc"
            )));
        };
        if starts.contains(&tok_idx) {
            out.push('*');
        }
        out.push_str(tok.text());
        if ends.contains(&tok_idx) {
            out.push('*');
        }
        if tok_idx + 1 < shard.end {
            out.push_str(tok.whitespace_());
        }
    }
    Ok(out)
}

/// Parse all `::: <ID>` tokens from an LLM EntityLinker response string.
#[must_use]
pub fn parse_entity_linker_solutions(response: &str) -> Vec<String> {
    let mut solutions = Vec::new();
    let mut rest = response;
    while let Some(pos) = rest.find(":::") {
        let after_colons = &rest[pos + 3..];
        let trimmed = after_colons.trim_start_matches(' ');
        if let Some(after_lt) = trimmed.strip_prefix('<')
            && let Some(end_gt) = after_lt.find('>')
        {
            let id = after_lt[..end_gt].trim();
            if !id.is_empty() {
                solutions.push(id.to_string());
            }
            rest = &after_lt[end_gt + 1..];
            continue;
        }
        rest = after_colons;
    }
    solutions
}

/// Normalize a few-shot example for `entity_linker.v1.jinja` so both `mention_str` (upstream
/// template typo) and `mentions_str`, as well as `reasons`, are always present under `Strict`.
fn normalize_el_fewshot_example(ex: &FewShotExample) -> ExtValue {
    let mut map = ex.fields.clone();
    let mentions: Vec<String> = match map.get("mentions") {
        Some(ExtValue::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                ExtValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let formatted_mentions = mentions
        .iter()
        .map(|m| format!("*{m}*"))
        .collect::<Vec<_>>()
        .join(", ");
    if !map.contains_key("mention_str") {
        map.insert(
            String::from("mention_str"),
            ExtValue::String(formatted_mentions.clone()),
        );
    }
    if !map.contains_key("mentions_str") {
        map.insert(
            String::from("mentions_str"),
            ExtValue::String(formatted_mentions),
        );
    }
    let n_solutions = match map.get("solutions") {
        Some(ExtValue::Array(arr)) => arr.len(),
        _ => mentions.len(),
    };
    let normalize_reasons = match map.get("reasons") {
        Some(ExtValue::Array(arr)) if arr.len() == n_solutions => false,
        Some(ExtValue::Array(arr)) if !arr.is_empty() => {
            warn_llm(
                "entity_linker",
                &format!(
                    "few-shot example reasons count ({}) does not match solutions count ({n_solutions}); clearing reasons",
                    arr.len()
                ),
            );
            true
        }
        _ => true,
    };
    if normalize_reasons {
        map.insert(
            String::from("reasons"),
            ExtValue::Array(vec![ExtValue::String(String::new()); n_solutions]),
        );
    }
    ExtValue::Map(map)
}

/// Shard reducer for [`EntityLinkerTask`] (`spacy.EntityLinkerShardReducer.v1`).
#[derive(Debug, Clone, Default)]
pub struct EntityLinkerShardReducer;

impl EntityLinkerShardReducer {
    /// Construct a new [`EntityLinkerShardReducer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ShardReducer for EntityLinkerShardReducer {
    fn name(&self) -> &str {
        ENTITY_LINKER_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        _doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "EntityLinkerShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        Ok(())
    }
}

/// Standard Entity Linking LLM task (`spacy.EntityLinker.v1`) (`DQ-337`).
///
/// Stateless during inference (`&self` + `Send + Sync`): candidate selection is evaluated
/// deterministically through the attached [`CandidateSelector`] without mutable task fields.
pub struct EntityLinkerTask {
    core: BuiltinTaskCore,
    candidate_selector: Option<Arc<dyn CandidateSelector>>,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for EntityLinkerTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EntityLinkerTask")
            .field("has_candidate_selector", &self.candidate_selector.is_some())
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl EntityLinkerTask {
    /// Construct an [`EntityLinkerTask`] with the verbatim embedded `entity_linker.v1.jinja`
    /// template and no candidate selector attached yet.
    pub fn new_default() -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_ENTITY_LINKER_TEMPLATE_V1)?;
        Ok(Self::new(
            template,
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(ENTITY_LINKER_TASK_NAME),
        ))
    }

    /// Construct a customized [`EntityLinkerTask`].
    #[must_use]
    pub fn new(
        template: PromptTemplate,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
    ) -> Self {
        let core = BuiltinTaskCore::new(
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            ConfigSection::new(),
        );
        Self {
            core,
            candidate_selector: None,
            shard_reducer: None,
        }
    }

    /// Attach a validated [`CandidateSelector`] to this task (builder style).
    pub fn with_candidate_selector(mut self, selector: Arc<dyn CandidateSelector>) -> Result<Self> {
        self.set_candidate_selector(selector)?;
        Ok(self)
    }

    /// Set or replace the [`CandidateSelector`], rejecting empty knowledge bases immediately.
    pub fn set_candidate_selector(&mut self, selector: Arc<dyn CandidateSelector>) -> Result<()> {
        if selector.is_empty_kb() {
            return Err(config_err(
                "EntityLinkerTask requires a non-empty KnowledgeBase",
            ));
        }
        self.candidate_selector = Some(selector);
        Ok(())
    }

    /// Attach a custom [`ShardReducer`] invoked after built-in entity KB ID assignment.
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Borrow the underlying [`BuiltinTaskCore`].
    #[must_use]
    pub fn core(&self) -> &BuiltinTaskCore {
        &self.core
    }

    /// Mutably borrow the underlying [`BuiltinTaskCore`].
    pub fn core_mut(&mut self) -> &mut BuiltinTaskCore {
        &mut self.core
    }

    fn require_selector(&self) -> Result<&dyn CandidateSelector> {
        let Some(ref sel) = self.candidate_selector else {
            return Err(config_err(
                "EntityLinkerTask has no CandidateSelector configured; attach a KnowledgeBase-backed CandidateSelector before inference",
            ));
        };
        if sel.is_empty_kb() {
            return Err(config_err(
                "EntityLinkerTask CandidateSelector holds an empty KnowledgeBase",
            ));
        }
        Ok(sel.as_ref())
    }
}

fn entity_has_candidates(cands: &[EntityCandidate]) -> bool {
    !(cands.is_empty() || (cands.len() == 1 && cands[0].id == ENTITY_LINKER_NIL))
}

impl LlmTask for EntityLinkerTask {
    fn name(&self) -> &str {
        ENTITY_LINKER_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![String::from("token.ent_kb_id")]
    }

    fn requires(&self) -> Vec<String> {
        vec![String::from("doc.ents")]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.core.cache_fingerprint(ENTITY_LINKER_TASK_NAME)
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        let selector = self.require_selector()?;
        let normalized_examples = ExtValue::Array(
            self.core
                .examples
                .iter()
                .map(normalize_el_fewshot_example)
                .collect(),
        );

        self.core
            .generate_prompts_with_data(docs, context_length, move |doc, shard, _, _, _| {
                let ents = shard_entity_spans(doc, shard);
                let cands_per_ent = selector.select_candidates(doc, shard)?;
                let has_cands: Vec<bool> = cands_per_ent
                    .iter()
                    .map(|c| entity_has_candidates(c))
                    .collect();

                let highlighted = highlight_shard_entities(doc, shard, &ents, &has_cands)?;
                let mut mentions = Vec::new();
                let mut mentions_starred = Vec::new();
                let mut ent_descs = Vec::new();
                let mut ent_ids = Vec::new();

                for ((ent, cands), &hc) in
                    ents.iter().zip(cands_per_ent.iter()).zip(has_cands.iter())
                {
                    if !hc {
                        continue;
                    }
                    mentions.push(ExtValue::String(ent.2.clone()));
                    mentions_starred.push(format!("*{}*", ent.2));
                    ent_descs.push(ExtValue::Array(
                        cands
                            .iter()
                            .map(|c| ExtValue::String(c.description.clone()))
                            .collect(),
                    ));
                    ent_ids.push(ExtValue::Array(
                        cands
                            .iter()
                            .map(|c| ExtValue::String(c.id.clone()))
                            .collect(),
                    ));
                }

                let mut ctx = TemplateContext::new();
                ctx.insert(String::from("text"), ExtValue::String(highlighted));
                ctx.insert(String::from("prompt_examples"), normalized_examples.clone());
                ctx.insert(
                    String::from("mentions_str"),
                    ExtValue::String(mentions_starred.join(", ")),
                );
                ctx.insert(String::from("mentions"), ExtValue::Array(mentions));
                ctx.insert(
                    String::from("entity_descriptions"),
                    ExtValue::Array(ent_descs),
                );
                ctx.insert(String::from("entity_ids"), ExtValue::Array(ent_ids));
                Ok(ctx)
            })
    }

    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()> {
        let selector = self.require_selector()?;
        let parsed = self
            .core
            .parse_and_validate_responses(docs, shards, responses)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            if doc.is_empty() {
                continue;
            }
            for (&shard, resp) in doc_shards.iter().zip(doc_resps.iter()) {
                let ents = shard_entity_spans(doc, shard);
                if ents.is_empty() {
                    continue;
                }
                let cands_per_ent = selector.select_candidates(doc, shard)?;
                let has_cands: Vec<bool> = cands_per_ent
                    .iter()
                    .map(|c| entity_has_candidates(c))
                    .collect();
                let n_prompted = has_cands.iter().filter(|&&b| b).count();
                let solutions = parse_entity_linker_solutions(resp);

                let all_resolved = solutions.len() == n_prompted;
                if !all_resolved && n_prompted > 0 {
                    warn_llm(
                        "entity_linker_parser",
                        &format!(
                            "entity linker parsed {} solution(s) for {} prompted mention(s); assigning NIL to all mentions in shard",
                            solutions.len(),
                            n_prompted
                        ),
                    );
                }

                let mut sol_iter = solutions.into_iter();
                let mut assignments: Vec<(usize, usize, String)> = Vec::with_capacity(ents.len());
                for ((&(start, end, _), cands), &hc) in
                    ents.iter().zip(cands_per_ent.iter()).zip(has_cands.iter())
                {
                    let kb_id = if !all_resolved || !hc {
                        String::from(ENTITY_LINKER_NIL)
                    } else if let Some(chosen) = sol_iter.next() {
                        if chosen == ENTITY_LINKER_NIL {
                            String::from(ENTITY_LINKER_NIL)
                        } else if cands.iter().any(|c| c.id == chosen) {
                            chosen
                        } else {
                            warn_llm(
                                "entity_linker_parser",
                                &format!(
                                    "LLM returned candidate ID '{chosen}' outside KB candidates; recovering with NIL"
                                ),
                            );
                            String::from(ENTITY_LINKER_NIL)
                        }
                    } else {
                        String::from(ENTITY_LINKER_NIL)
                    };
                    assignments.push((start, end, kb_id));
                }

                for (start, end, kb_id) in assignments {
                    for tok_idx in start..end {
                        if let Some(mut tok) = doc.token_mut(tok_idx) {
                            tok.set_ent_kb_id_str(&kb_id)?;
                        }
                    }
                }
            }
            if let Some(ref custom) = self.shard_reducer {
                custom.reduce(doc, doc_shards, doc_resps)?;
            }
        }
        Ok(())
    }

    fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        let selector = self.require_selector()?;
        let mut generated = Vec::new();
        for eg in examples {
            let take_more = n_prompt_examples < 0
                || ((self.core.examples.len() + generated.len()) as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            let full_shard = ShardSpan::new(0, eg.reference.len());
            let ents = shard_entity_spans(&eg.reference, full_shard);
            if ents.is_empty() {
                continue;
            }
            let cands_per_ent = selector.select_candidates(&eg.reference, full_shard)?;
            let mut mentions = Vec::new();
            let mut mentions_starred = Vec::new();
            let mut ent_descs = Vec::new();
            let mut ent_ids = Vec::new();
            let mut solutions = Vec::new();
            let mut has_flags = Vec::new();

            for (ent, mut cands) in eg.reference.ents().into_iter().zip(cands_per_ent) {
                let kb_id = ent.kb_id_()?.to_string();
                if kb_id.is_empty() {
                    has_flags.push(false);
                    continue;
                }
                if !cands.iter().any(|c| c.id == kb_id) && kb_id != ENTITY_LINKER_NIL {
                    let desc = selector.get_entity_description(&kb_id);
                    cands.push(EntityCandidate::new(kb_id.clone(), desc));
                }
                has_flags.push(true);
                mentions.push(ExtValue::String(ent.text().to_string()));
                mentions_starred.push(format!("*{}*", ent.text()));
                ent_descs.push(ExtValue::Array(
                    cands
                        .iter()
                        .map(|c| ExtValue::String(c.description.clone()))
                        .collect(),
                ));
                ent_ids.push(ExtValue::Array(
                    cands
                        .iter()
                        .map(|c| ExtValue::String(c.id.clone()))
                        .collect(),
                ));
                solutions.push(ExtValue::String(kb_id));
            }
            if solutions.is_empty() {
                continue;
            }
            let highlighted =
                highlight_shard_entities(&eg.reference, full_shard, &ents, &has_flags)?;
            let m_str = mentions_starred.join(", ");
            let reasons = vec![ExtValue::String(String::new()); solutions.len()];
            let fewshot = FewShotExample::new()
                .with_field("text", ExtValue::String(highlighted))
                .with_field("mentions", ExtValue::Array(mentions))
                .with_field("mention_str", ExtValue::String(m_str.clone()))
                .with_field("mentions_str", ExtValue::String(m_str))
                .with_field("entity_descriptions", ExtValue::Array(ent_descs))
                .with_field("entity_ids", ExtValue::Array(ent_ids))
                .with_field("solutions", ExtValue::Array(solutions))
                .with_field("reasons", ExtValue::Array(reasons));
            generated.push(fewshot);
        }
        self.core.examples.extend(generated);
        Ok(())
    }

    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_links(examples, &[ENTITY_LINKER_NIL])
    }

    fn is_serializable(&self) -> bool {
        self.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.core.from_bytes(bytes, exclude)
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.from_disk(path, exclude)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
