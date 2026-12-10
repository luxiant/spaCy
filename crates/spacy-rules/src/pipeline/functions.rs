//! Retokenizing rule pipeline functions (`merge_entities`, `merge_subtokens`) and their
//! typed non-serializable [`Pipe`] wrappers (`MergeEntities`, `MergeSubtokens`) (`DQ-100`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, TokenAttrValue};
use spacy_core::typedefs::HashId;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryMeta, FactoryRegistry, Pipe};

use crate::matcher::{Match, MatchOptions, Matcher, PatternOp, TokenPattern, filter_match_spans};

// DD:DQ-100 — Provide free functions merge_entities/merge_subtokens alongside MergeEntities/MergeSubtokens non-serializable Pipes using atomic Retokenizer.
// DD:DQ-48 — Use explicit Doc::retokenize closure transaction for atomic retokenization.
// DD:DQ-49 — Preserve lossless text invariant and consistent tree/entity/SpanGroup remapping.

/// Default dependency label used by [`MergeSubtokens`] and [`merge_subtokens`].
pub const DEFAULT_SUBTOK_LABEL: &str = "subtok";

/// Merge all named entity spans (`doc.ents()`) into single tokens atomically.
///
/// Mirrors `spacy.pipeline.functions.merge_entities`, passing `tag`, `dep`, and `ent_type`
/// from each entity span's syntactic root and label to `Retokenizer::merge`.
pub fn merge_entities(doc: &mut Doc) -> Result<()> {
    let mut plan: Vec<(usize, usize, HashId, HashId, HashId)> = Vec::new();
    for ent in doc.ents() {
        let root = ent.root()?;
        plan.push((ent.start(), ent.end(), root.tag(), root.dep(), ent.label()));
    }
    if plan.is_empty() {
        return Ok(());
    }
    doc.retokenize(|rt| {
        for (start, end, tag, dep, ent_type) in plan {
            let mut attrs = BTreeMap::new();
            attrs.insert(AttrId::Tag, TokenAttrValue::Id(tag));
            attrs.insert(AttrId::Dep, TokenAttrValue::Id(dep));
            attrs.insert(AttrId::EntType, TokenAttrValue::Id(ent_type));
            rt.merge(start..end, attrs);
        }
        Ok(())
    })
}

/// Merge contiguous subtoken dependency chains labeled `label` (default `"subtok"`)
/// together with their immediately following head token atomically.
///
/// Returns `Ok(())` without modifying `doc` when `doc` lacks `DEP` annotations.
/// Each match `[start, end)` is expanded to `[start, min(end + 1, doc.len()))` and
/// resolved through [`filter_match_spans`] before invoking a single `Doc::retokenize` transaction.
pub fn merge_subtokens(doc: &mut Doc, label: &str) -> Result<()> {
    if doc.is_empty() || !doc.has_annotation(AttrId::Dep) {
        return Ok(());
    }
    let mut matcher = Matcher::new(Arc::clone(doc.vocab()));
    let pat = vec![
        TokenPattern::new()
            .with_dep(label)
            .with_op(PatternOp::OneOrMore),
    ];
    let subtok_id = matcher.add("SUBTOK", vec![pat])?;
    let raw_matches =
        matcher.call_with_options(doc, &MatchOptions::new().with_allow_missing(true))?;
    if raw_matches.is_empty() {
        return Ok(());
    }
    let doc_len = doc.len();
    let expanded: Vec<Match> = raw_matches
        .into_iter()
        .map(|m| Match::new(subtok_id, m.start, (m.end + 1).min(doc_len)))
        .collect();
    let spans = filter_match_spans(&expanded);
    if spans.is_empty() {
        return Ok(());
    }
    doc.retokenize(|rt| {
        for span in spans {
            rt.merge(span.start..span.end, BTreeMap::new());
        }
        Ok(())
    })
}

/// Typed, non-serializable [`Pipe`] component wrapping [`merge_entities`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeEntities {
    name: String,
}

impl MergeEntities {
    /// Construct a [`MergeEntities`] component with instance `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl Pipe for MergeEntities {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        merge_entities(doc)
    }

    fn is_trainable(&self) -> bool {
        false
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

/// Typed, non-serializable [`Pipe`] component wrapping [`merge_subtokens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeSubtokens {
    name: String,
    label: String,
}

impl MergeSubtokens {
    /// Construct a [`MergeSubtokens`] component with default label `"subtok"`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            label: String::from(DEFAULT_SUBTOK_LABEL),
        }
    }

    /// Construct a [`MergeSubtokens`] component with an explicit dependency `label`.
    #[must_use]
    pub fn with_label(name: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            label: label.into(),
        }
    }

    /// Return the subtoken dependency label matched by this component.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Update the subtoken dependency label matched by this component.
    pub fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }
}

impl Pipe for MergeSubtokens {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        merge_subtokens(doc, &self.label)
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert("label", ConfigValue::String(self.label.clone()));
        Some(sec)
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

/// Build the canonical [`FactoryMeta`] for `"merge_entities"`.
#[must_use]
pub fn merge_entities_factory_meta() -> FactoryMeta {
    FactoryMeta::new("merge_entities")
        .with_requires(["doc.ents", "token.ent_iob", "token.ent_type"])
        .with_retokenizes(true)
}

/// Build the canonical [`FactoryMeta`] for `"merge_subtokens"`.
#[must_use]
pub fn merge_subtokens_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert(
        "label",
        ConfigValue::String(String::from(DEFAULT_SUBTOK_LABEL)),
    );

    FactoryMeta::new("merge_subtokens")
        .with_requires(["token.dep"])
        .with_retokenizes(true)
        .with_default_config(default_cfg)
}

/// Register `"merge_entities"` and `"merge_subtokens"` factories in `registry`.
pub fn register_function_factories(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory("merge_entities", merge_entities_factory_meta(), |ctx| {
        Ok(Box::new(MergeEntities::new(ctx.name())))
    })?;
    registry.register_factory("merge_subtokens", merge_subtokens_factory_meta(), |ctx| {
        let label = match ctx.pipe_cfg().get("label") {
            None | Some(ConfigValue::Null) => String::from(DEFAULT_SUBTOK_LABEL),
            Some(ConfigValue::String(s)) => s.clone(),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string for merge_subtokens.label, found {other:?}"
                )));
            }
        };
        Ok(Box::new(MergeSubtokens::with_label(ctx.name(), label)))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::{SetEntsDefault, SpanRecord};
    use spacy_core::vocab::Vocab;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn merge_entities_merges_atomically_and_preserves_lossless_text() {
        assert_send_sync::<MergeEntities>();
        assert_send_sync::<MergeSubtokens>();

        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Visit", "New", "York", "City", "soon"],
            None,
        )
        .unwrap();
        let orig_text = doc.text().to_string();

        // No entities -> no-op.
        let pipe = MergeEntities::new("merge_entities");
        assert!(!pipe.is_serializable());
        assert!(!pipe.is_trainable());
        pipe.call(&mut doc).unwrap();
        assert_eq!(doc.len(), 5);

        doc.token_mut(3).unwrap().set_tag_str("NNP").unwrap();
        doc.token_mut(3).unwrap().set_dep_str("dobj").unwrap();
        doc.set_head(1, 3).unwrap();
        doc.set_head(2, 3).unwrap();
        doc.set_head(3, 0).unwrap();

        let gpe = vocab.strings().add("GPE").unwrap();
        doc.set_ents(
            &[SpanRecord::with_label(1, 4, gpe)],
            SetEntsDefault::Outside,
        )
        .unwrap();

        pipe.call(&mut doc).unwrap();
        assert_eq!(doc.text(), orig_text);
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.get(1).unwrap().text(), "New York City");
        assert_eq!(doc.get(1).unwrap().tag_().unwrap().as_ref(), "NNP");
        assert_eq!(doc.get(1).unwrap().dep_().unwrap().as_ref(), "dobj");
        assert_eq!(doc.get(1).unwrap().ent_type_().unwrap().as_ref(), "GPE");
    }

    #[test]
    fn merge_subtokens_handles_unparsed_chains_and_end_of_doc_clamping() {
        let vocab = Arc::new(Vocab::new());
        let pipe = MergeSubtokens::new("merge_subtokens");
        assert!(!pipe.is_serializable());
        assert!(!pipe.is_trainable());
        assert_eq!(pipe.label(), "subtok");

        // Unparsed doc (no DEP) passes unchanged without E155.
        let mut unparsed = Doc::from_words(Arc::clone(&vocab), &["a", "-", "b"], None).unwrap();
        pipe.call(&mut unparsed).unwrap();
        assert_eq!(unparsed.len(), 3);

        // Contiguous subtok chain merges with following token, and trailing subtok clamps safely.
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["well", "-", "known", "end", "tail"],
            Some(&[false, false, true, true, false]),
        )
        .unwrap();
        let orig_text = doc.text().to_string();
        doc.token_mut(0).unwrap().set_dep_str("subtok").unwrap();
        doc.token_mut(1).unwrap().set_dep_str("subtok").unwrap();
        doc.token_mut(2).unwrap().set_dep_str("amod").unwrap();
        doc.token_mut(3).unwrap().set_dep_str("ROOT").unwrap();
        doc.token_mut(4).unwrap().set_dep_str("subtok").unwrap();

        pipe.call(&mut doc).unwrap();
        assert_eq!(doc.text(), orig_text);
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.get(0).unwrap().text(), "well-known");
        assert_eq!(doc.get(1).unwrap().text(), "end");
        assert_eq!(doc.get(2).unwrap().text(), "tail");
    }
}
