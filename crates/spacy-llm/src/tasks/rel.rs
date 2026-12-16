//! Relation extraction LLM task (`spacy.REL.v1`, `spacy.RELShardReducer.v1`) and crate-neutral
//! [`RelationItem`] data model storing extracted entity relations in `doc._.rel` (`DQ-336`,
//! `DQ-338`, `DQ-340`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_infra::serde::json_loads;
use spacy_training::example::Example;
use spacy_training::scorer::{PRFScore, ScoreMap, ScoreValue};

use crate::diag::warn_llm;
use crate::error::invalid_input_err;
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::{BuiltinTaskCore, LabelledTaskCore};
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{DEFAULT_REL_TEMPLATE_V1, PromptTemplate, TemplateContext};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-336 — Implement RelTask (spacy.REL.v1), neutral RelationItem { dep, dest, relation }, warning-based skip recovery, and entity-offset-aware RELShardReducer.v1.
// DD:DQ-340 — Provide PRFScore evaluation (rel_p, rel_r, rel_f, rel_per_type) for RelTask::score.

/// Canonical `@llm_tasks` identifier for [`RelTask`].
pub const REL_TASK_NAME: &str = "spacy.REL.v1";
/// Canonical `@llm_misc` identifier for [`RelShardReducer`].
pub const REL_SHARD_REDUCER_NAME: &str = "spacy.RELShardReducer.v1";
/// Default `Doc` extension attribute name storing extracted relations (`"rel"`).
pub const DEFAULT_REL_FIELD: &str = "rel";

/// Crate-neutral extracted relation record linking entity index `dep` to `dest` with `relation`
/// (`DQ-336`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RelationItem {
    /// Zero-based index of the source/dependent entity in `doc.ents`.
    pub dep: usize,
    /// Zero-based index of the target/destination entity in `doc.ents`.
    pub dest: usize,
    /// Relation label connecting `dep` and `dest`.
    pub relation: String,
}

impl RelationItem {
    /// Construct a new [`RelationItem`].
    #[must_use]
    pub fn new(dep: usize, dest: usize, relation: impl Into<String>) -> Self {
        Self {
            dep,
            dest,
            relation: relation.into(),
        }
    }

    /// Convert this [`RelationItem`] into a neutral [`ExtValue::Map`].
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        let mut map = BTreeMap::new();
        map.insert(String::from("dep"), ExtValue::Int(self.dep as i64));
        map.insert(String::from("dest"), ExtValue::Int(self.dest as i64));
        map.insert(
            String::from("relation"),
            ExtValue::String(self.relation.clone()),
        );
        ExtValue::Map(map)
    }

    /// Reconstruct a [`RelationItem`] from a neutral [`ExtValue::Map`].
    pub fn from_ext_value(val: &ExtValue) -> Result<Self> {
        let ExtValue::Map(map) = val else {
            return Err(invalid_input_err("expected ExtValue::Map for RelationItem"));
        };
        let dep = parse_entity_index_ext(map.get("dep"), "dep")?;
        let dest = parse_entity_index_ext(map.get("dest"), "dest")?;
        let relation = match map.get("relation") {
            Some(ExtValue::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => {
                return Err(invalid_input_err(
                    "RelationItem missing non-empty string 'relation'",
                ));
            }
        };
        Ok(Self {
            dep,
            dest,
            relation,
        })
    }

    /// Parse a single JSON object line emitted by an LLM (supporting integer indices or `"ENT0"`
    /// strings as in upstream `RelationItem.clean_ent`).
    pub fn parse_json_line(line: &str) -> Result<Self> {
        let parsed: ExtValue = json_loads(line)?;
        Self::from_ext_value(&parsed)
    }
}

fn parse_entity_index_ext(val: Option<&ExtValue>, field: &str) -> Result<usize> {
    match val {
        Some(ExtValue::Int(i)) if *i >= 0 => usize::try_from(*i).map_err(|_| {
            invalid_input_err(format!("RelationItem '{field}' index overflows usize"))
        }),
        Some(ExtValue::String(s)) => {
            let trimmed = s.trim();
            let stripped = trimmed
                .strip_prefix("ENT")
                .or_else(|| trimmed.strip_prefix("ent"))
                .unwrap_or(trimmed)
                .trim();
            stripped.parse::<usize>().map_err(|_| {
                invalid_input_err(format!(
                    "RelationItem '{field}' value '{s}' is not a valid entity index"
                ))
            })
        }
        other => Err(invalid_input_err(format!(
            "RelationItem '{field}' expected non-negative int or 'ENT<n>', got {other:?}"
        ))),
    }
}

fn ensure_rel_extension(vocab: &Vocab, field: &str) -> Result<()> {
    if !vocab.has_doc_extension(field)? {
        vocab.set_doc_extension(
            field,
            ExtensionSpec::default_value(ExtValue::Array(Vec::new())),
            false,
        )?;
    }
    Ok(())
}

/// Collect entity spans `(start_tok, end_tok, label)` wholly contained within `shard`.
fn shard_entities(doc: &Doc, shard: ShardSpan) -> Result<Vec<(usize, usize, String)>> {
    let mut out = Vec::new();
    for ent in doc.ents() {
        if ent.start() >= shard.start && ent.end() <= shard.end {
            out.push((ent.start(), ent.end(), ent.label_()?.to_string()));
        }
    }
    out.sort_by_key(|(s, e, _)| (*s, *e));
    Ok(out)
}

/// Preannotate `shard` of `doc` by inserting `[ENT{i}:{label}]` immediately after each entity,
/// matching upstream `RELTask._preannotate`.
pub fn preannotate_doc_shard(doc: &Doc, shard: ShardSpan) -> Result<String> {
    if shard.is_empty() || doc.is_empty() {
        return Ok(String::new());
    }
    let ents = shard_entities(doc, shard)?;
    let mut ent_end_map: BTreeMap<usize, (usize, String)> = BTreeMap::new();
    for (idx, (_, end, label)) in ents.into_iter().enumerate() {
        if end > shard.start {
            ent_end_map.insert(end - 1, (idx, label));
        }
    }

    let mut out = String::new();
    for tok_idx in shard.start..shard.end {
        let Some(tok) = doc.get(tok_idx) else {
            return Err(invalid_input_err(format!(
                "token index {tok_idx} out of bounds for Doc"
            )));
        };
        out.push_str(tok.text());
        if let Some((ent_idx, label)) = ent_end_map.get(&tok_idx) {
            out.push_str(&format!("[ENT{ent_idx}:{label}]"));
        }
        if tok_idx + 1 < shard.end {
            out.push_str(tok.whitespace_());
        }
    }
    Ok(out)
}

/// Extract [`RelationItem`] values stored on `doc` under `field` (`doc._.rel`).
pub fn extract_relations_from_doc(doc: &Doc, field: &str) -> Result<Vec<RelationItem>> {
    let key = UserDataKey::doc_ext(field);
    let Some(val) = doc.user_data().get(&key) else {
        return Ok(Vec::new());
    };
    match val {
        ExtValue::Null => Ok(Vec::new()),
        ExtValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(RelationItem::from_ext_value(item)?);
            }
            Ok(out)
        }
        other => Err(invalid_input_err(format!(
            "expected Array or Null in doc._.{field}, got {other:?}"
        ))),
    }
}

/// Shard reducer for [`RelTask`] (`spacy.RELShardReducer.v1`) adjusting per-shard entity indices
/// by the cumulative entity count of preceding shards (`ent_offset`) before storing merged
/// [`RelationItem`] records into `doc._.rel`.
#[derive(Debug, Clone)]
pub struct RelShardReducer {
    field: String,
}

impl Default for RelShardReducer {
    fn default() -> Self {
        Self {
            field: String::from(DEFAULT_REL_FIELD),
        }
    }
}

impl RelShardReducer {
    /// Construct a [`RelShardReducer`] targeting `field` (default `"rel"`).
    pub fn new(field: impl Into<String>) -> Result<Self> {
        let field = field.into();
        if field.trim().is_empty() {
            return Err(invalid_input_err(
                "RelShardReducer field name must not be empty or whitespace-only",
            ));
        }
        Ok(Self { field })
    }

    /// Return the target `Doc` extension attribute name.
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Merge per-shard relation slices into full-document [`RelationItem`] records by adding
    /// each shard's cumulative entity offset (`ent_offset`) to `dep` and `dest`.
    #[must_use]
    pub fn merge_with_entity_offsets(
        shard_entity_counts: &[usize],
        shard_relations: &[Vec<RelationItem>],
    ) -> Vec<RelationItem> {
        let mut merged = Vec::new();
        let mut ent_offset = 0usize;
        for (&count, rels) in shard_entity_counts.iter().zip(shard_relations.iter()) {
            for item in rels {
                merged.push(RelationItem {
                    dep: item.dep + ent_offset,
                    dest: item.dest + ent_offset,
                    relation: item.relation.clone(),
                });
            }
            ent_offset += count;
        }
        merged
    }
}

impl ShardReducer for RelShardReducer {
    fn name(&self) -> &str {
        REL_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "RELShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        ensure_rel_extension(doc.vocab(), &self.field)?;
        Ok(())
    }
}

/// Standard relation extraction LLM task (`spacy.REL.v1`) (`DQ-336`).
pub struct RelTask {
    labelled: LabelledTaskCore,
    field: String,
    verbose: bool,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for RelTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelTask")
            .field("field", &self.field)
            .field("verbose", &self.verbose)
            .field("labelled", &self.labelled)
            .finish_non_exhaustive()
    }
}

impl RelTask {
    /// Construct a [`RelTask`] with the verbatim embedded `rel.v1.jinja` template and default
    /// `"rel"` extension field.
    pub fn new_default(labels: impl IntoIterator<Item = String>) -> Result<Self> {
        let template = PromptTemplate::from_str(DEFAULT_REL_TEMPLATE_V1)?;
        Self::new(
            template,
            labels,
            BTreeMap::new(),
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(REL_TASK_NAME),
            false,
        )
    }

    /// Construct a customized [`RelTask`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        template: PromptTemplate,
        labels: impl IntoIterator<Item = String>,
        label_definitions: BTreeMap<String, String>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
        verbose: bool,
    ) -> Result<Self> {
        let mut cfg = ConfigSection::new();
        cfg.insert("verbose", ConfigValue::Bool(verbose));
        let core = BuiltinTaskCore::new(
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            cfg,
        );
        let labelled = LabelledTaskCore::new(core, labels, label_definitions)?;
        Ok(Self {
            labelled,
            field: String::from(DEFAULT_REL_FIELD),
            verbose,
            shard_reducer: None,
        })
    }

    /// Attach a custom [`ShardReducer`] invoked after built-in offset-adjusted merging.
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the target `Doc` extension field name (`"rel"`).
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Return whether verbose warnings are enabled.
    #[must_use]
    pub const fn verbose(&self) -> bool {
        self.verbose
    }

    /// Borrow the underlying [`LabelledTaskCore`].
    #[must_use]
    pub fn labelled(&self) -> &LabelledTaskCore {
        &self.labelled
    }

    /// Mutably borrow the underlying [`LabelledTaskCore`].
    pub fn labelled_mut(&mut self) -> &mut LabelledTaskCore {
        &mut self.labelled
    }

    fn parse_shard_relations(&self, response: &str, shard_ent_count: usize) -> Vec<RelationItem> {
        let has_labels = !self.labelled.labels().is_empty();
        let mut rels = Vec::new();
        for raw_line in response.trim().lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut item = match RelationItem::parse_json_line(line) {
                Ok(parsed) => parsed,
                Err(err) => {
                    warn_llm("rel_parser", &format!("skipping malformed REL line: {err}"));
                    continue;
                }
            };
            if item.dep >= shard_ent_count || item.dest >= shard_ent_count {
                warn_llm(
                    "rel_parser",
                    &format!(
                        "skipping out-of-range REL indices (dep={}, dest={}) for shard with {shard_ent_count} entities",
                        item.dep, item.dest
                    ),
                );
                continue;
            }
            if has_labels {
                if let Some(canonical) = self.labelled.match_label(&item.relation) {
                    item.relation = canonical.to_string();
                } else {
                    warn_llm(
                        "rel_parser",
                        &format!("skipping unregistered REL label '{}'", item.relation),
                    );
                    continue;
                }
            }
            rels.push(item);
        }
        rels
    }
}

impl LlmTask for RelTask {
    fn name(&self) -> &str {
        REL_TASK_NAME
    }

    fn assigns(&self) -> Vec<String> {
        vec![format!("doc._.{}", self.field)]
    }

    fn requires(&self) -> Vec<String> {
        vec![String::from("doc.ents")]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.labelled.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.labelled.core.cache_fingerprint(REL_TASK_NAME)
    }

    fn labels(&self) -> Vec<String> {
        self.labelled.labels()
    }

    fn add_label(&mut self, label: &str, label_definition: Option<&str>) -> Result<usize> {
        self.labelled.add_label(label, label_definition)
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        let labels_val = ExtValue::Array(
            self.labelled
                .labels()
                .into_iter()
                .map(ExtValue::String)
                .collect(),
        );
        let defs_val = ExtValue::Map(
            self.labelled
                .label_definitions()
                .iter()
                .map(|(k, v)| (k.clone(), ExtValue::String(v.clone())))
                .collect(),
        );

        self.labelled.core.generate_prompts_with_data(
            docs,
            context_length,
            move |doc, shard, _, _, _| {
                let mut ctx = TemplateContext::new();
                ctx.insert(
                    String::from("text"),
                    ExtValue::String(preannotate_doc_shard(doc, shard)?),
                );
                ctx.insert(String::from("labels"), labels_val.clone());
                ctx.insert(String::from("label_definitions"), defs_val.clone());
                Ok(ctx)
            },
        )
    }

    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()> {
        let parsed = self
            .labelled
            .core
            .parse_and_validate_responses(docs, shards, responses)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            ensure_rel_extension(doc.vocab(), &self.field)?;
            if doc.is_empty() {
                doc.user_data_mut().insert(
                    UserDataKey::doc_ext(&self.field),
                    ExtValue::Array(Vec::new()),
                );
                continue;
            }
            let mut shard_ent_counts = Vec::with_capacity(doc_shards.len());
            let mut shard_rels = Vec::with_capacity(doc_shards.len());
            for (&shard, resp) in doc_shards.iter().zip(doc_resps.iter()) {
                let ent_count = shard_entities(doc, shard)?.len();
                shard_ent_counts.push(ent_count);
                shard_rels.push(self.parse_shard_relations(resp, ent_count));
            }
            let merged = RelShardReducer::merge_with_entity_offsets(&shard_ent_counts, &shard_rels);
            let ext_items: Vec<ExtValue> = merged.iter().map(RelationItem::to_ext_value).collect();
            doc.user_data_mut().insert(
                UserDataKey::doc_ext(&self.field),
                ExtValue::Array(ext_items),
            );
            if let Some(ref custom) = self.shard_reducer {
                custom.reduce(doc, doc_shards, doc_resps)?;
            }
        }
        Ok(())
    }

    fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        for eg in examples {
            let rels = extract_relations_from_doc(&eg.reference, &self.field)?;
            for rel in &rels {
                if !rel.relation.trim().is_empty() {
                    let _added = self.labelled.add_label(&rel.relation, None)?;
                }
            }
        }

        for eg in examples {
            let take_more = n_prompt_examples < 0
                || (self.labelled.core.examples.len() as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            let rels = extract_relations_from_doc(&eg.reference, &self.field)?;
            if rels.is_empty() {
                continue;
            }
            let mut ent_vals = Vec::new();
            for ent in eg.reference.ents() {
                let mut m = BTreeMap::new();
                m.insert(
                    String::from("start_char"),
                    ExtValue::Int(ent.start_char() as i64),
                );
                m.insert(
                    String::from("end_char"),
                    ExtValue::Int(ent.end_char() as i64),
                );
                m.insert(
                    String::from("label"),
                    ExtValue::String(ent.label_()?.to_string()),
                );
                ent_vals.push(ExtValue::Map(m));
            }
            let rel_vals: Vec<ExtValue> = rels.iter().map(RelationItem::to_ext_value).collect();
            let fewshot = FewShotExample::new()
                .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                .with_field("ents", ExtValue::Array(ent_vals))
                .with_field("relations", ExtValue::Array(rel_vals));
            self.labelled.core.examples.push(fewshot);
        }
        Ok(())
    }

    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let mut overall = PRFScore::new();
        let mut per_type: BTreeMap<String, PRFScore> = BTreeMap::new();
        let mut saw_any = false;

        for eg in examples {
            let gold_items = extract_relations_from_doc(&eg.reference, &self.field)?;
            let pred_items = extract_relations_from_doc(&eg.predicted, &self.field)?;
            if gold_items.is_empty() && pred_items.is_empty() {
                continue;
            }
            saw_any = true;
            let gold_set: BTreeSet<(usize, usize, String)> = gold_items
                .iter()
                .map(|r| (r.dep, r.dest, r.relation.clone()))
                .collect();
            let pred_set: BTreeSet<(usize, usize, String)> = pred_items
                .iter()
                .map(|r| (r.dep, r.dest, r.relation.clone()))
                .collect();
            overall.score_set(&pred_set, &gold_set);

            let mut rel_types: BTreeSet<String> = BTreeSet::new();
            for r in gold_items.iter().chain(pred_items.iter()) {
                rel_types.insert(r.relation.clone());
            }
            for rt in rel_types {
                let g: BTreeSet<(usize, usize)> = gold_items
                    .iter()
                    .filter(|r| r.relation == rt)
                    .map(|r| (r.dep, r.dest))
                    .collect();
                let p: BTreeSet<(usize, usize)> = pred_items
                    .iter()
                    .filter(|r| r.relation == rt)
                    .map(|r| (r.dep, r.dest))
                    .collect();
                per_type.entry(rt).or_default().score_set(&p, &g);
            }
        }

        let mut out = ScoreMap::new();
        if !saw_any {
            out.insert(String::from("rel_p"), ScoreValue::None);
            out.insert(String::from("rel_r"), ScoreValue::None);
            out.insert(String::from("rel_f"), ScoreValue::None);
            out.insert(String::from("rel_per_type"), ScoreValue::None);
            return Ok(out);
        }

        out.insert(
            String::from("rel_p"),
            ScoreValue::Scalar(overall.precision()),
        );
        out.insert(String::from("rel_r"), ScoreValue::Scalar(overall.recall()));
        out.insert(String::from("rel_f"), ScoreValue::Scalar(overall.fscore()));
        let per_type_map = per_type
            .into_iter()
            .map(|(k, v)| (k, v.to_summary()))
            .collect();
        out.insert(
            String::from("rel_per_type"),
            ScoreValue::PerTypePrf(per_type_map),
        );
        Ok(out)
    }

    fn is_serializable(&self) -> bool {
        self.labelled.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.labelled.core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.labelled.core.from_bytes(bytes, exclude)?;
        self.labelled.sync_from_cfg()?;
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("verbose") {
            self.verbose = *v;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.labelled.core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.labelled.core.from_disk(path, exclude)?;
        self.labelled.sync_from_cfg()?;
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("verbose") {
            self.verbose = *v;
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
