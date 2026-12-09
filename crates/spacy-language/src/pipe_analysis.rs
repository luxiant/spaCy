//! Pure, `Language`-independent pipeline attribute validation and dependency analysis (`DQ-71`).
//!
//! Validates `doc.*`, `token.*`, and custom extension (`doc._.*`, `token._.*`, `span._.*`)
//! declarations against static attribute tables aligned with spaCy's `Doc` and `Token` surfaces,
//! and reports missing upstream requirements in deterministic `BTreeMap` order.

use std::collections::{BTreeMap, BTreeSet};

use spacy_infra::error::{Result, SpacyError};

use crate::diag::emit_warning_event;
use crate::pipeline::FactoryMeta;

// DD:DQ-71 — Provide Language-independent validate_attrs, dot_to_dict, and analyze_pipes with structured diagnostics.
// DD:DQ-59 — Emit structured warning diagnostics through crate::diag without exposing tracing types.

/// Sorted static table of 52 public spaCy `Doc` attributes (excluding leading/trailing `_`).
pub const DOC_ATTRS: &[&str] = &[
    "cats",
    "char_span",
    "copy",
    "count_by",
    "doc",
    "ents",
    "extend_tensor",
    "from_array",
    "from_bytes",
    "from_dict",
    "from_disk",
    "from_docs",
    "from_json",
    "get_extension",
    "get_lca_matrix",
    "has_annotation",
    "has_extension",
    "has_unknown_spaces",
    "has_vector",
    "is_nered",
    "is_parsed",
    "is_sentenced",
    "is_tagged",
    "lang",
    "mem",
    "noun_chunks",
    "noun_chunks_iterator",
    "remove_extension",
    "retokenize",
    "sentiment",
    "sents",
    "set_ents",
    "set_extension",
    "similarity",
    "spans",
    "tensor",
    "text",
    "text_with_ws",
    "to_array",
    "to_bytes",
    "to_dict",
    "to_disk",
    "to_json",
    "to_utf8_array",
    "user_data",
    "user_hooks",
    "user_span_hooks",
    "user_token_hooks",
    "values",
    "vector",
    "vector_norm",
    "vocab",
];

/// Sorted static table of 78 public spaCy `Token` attributes (excluding leading/trailing `_`).
pub const TOKEN_ATTRS: &[&str] = &[
    "ancestors",
    "check_flag",
    "children",
    "cluster",
    "conjuncts",
    "dep",
    "doc",
    "ent_id",
    "ent_iob",
    "ent_kb_id",
    "ent_type",
    "get_extension",
    "has_dep",
    "has_extension",
    "has_head",
    "has_morph",
    "has_vector",
    "head",
    "i",
    "idx",
    "iob_strings",
    "is_alpha",
    "is_ancestor",
    "is_ascii",
    "is_bracket",
    "is_currency",
    "is_digit",
    "is_left_punct",
    "is_lower",
    "is_oov",
    "is_punct",
    "is_quote",
    "is_right_punct",
    "is_sent_end",
    "is_sent_start",
    "is_space",
    "is_stop",
    "is_title",
    "is_upper",
    "lang",
    "left_edge",
    "lefts",
    "lemma",
    "lex",
    "lex_id",
    "like_email",
    "like_num",
    "like_url",
    "lower",
    "morph",
    "n_lefts",
    "n_rights",
    "nbor",
    "norm",
    "orth",
    "pos",
    "prefix",
    "prob",
    "rank",
    "remove_extension",
    "right_edge",
    "rights",
    "sent",
    "sent_start",
    "sentiment",
    "set_extension",
    "set_morph",
    "shape",
    "similarity",
    "subtree",
    "suffix",
    "tag",
    "tensor",
    "text",
    "text_with_ws",
    "vector",
    "vector_norm",
    "vocab",
];

/// Summary of a single component's declared metadata inside [`PipeAnalysisReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeSummary {
    /// Attributes assigned by this component.
    pub assigns: Vec<String>,
    /// Attributes required by this component from upstream components.
    pub requires: Vec<String>,
    /// Score names reported by this component.
    pub scores: Vec<String>,
    /// Whether this component modifies tokenization.
    pub retokenizes: bool,
}

/// Lists of components that assign or require a given attribute path.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AttrAnalysis {
    /// Pipeline component names (in pipeline order) declaring this attribute in `assigns`.
    pub assigns: Vec<String>,
    /// Pipeline component names (in pipeline order) declaring this attribute in `requires`.
    pub requires: Vec<String>,
}

/// Deterministic report produced by [`analyze_pipes`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipeAnalysisReport {
    /// Per-component declared metadata keyed by component name.
    pub summary: BTreeMap<String, PipeSummary>,
    /// Per-component list of unmet `requires` attributes keyed by component name.
    pub problems: BTreeMap<String, Vec<String>>,
    /// Per-attribute assigners and requirers keyed by attribute path.
    pub attrs: BTreeMap<String, AttrAnalysis>,
}

/// Convert dot-separated attribute strings into a deterministic map grouped by root object.
///
/// Mirrors spaCy's lowercase normalization in `util.dot_to_dict`:
/// `["token.pos", "token._.xyz", "doc.ents"]` maps to
/// `{"doc": {"ents"}, "token": {"_.xyz", "pos"}}`.
///
/// Returns [`SpacyError::InvalidInput`] if any entry is empty or contains an empty dot segment.
pub fn dot_to_dict(values: &[String]) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let mut result: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for raw in values {
        if raw.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "attribute path in dot_to_dict cannot be empty",
            )));
        }
        let lowered = raw.to_ascii_lowercase();
        let parts: Vec<&str> = lowered.split('.').collect();
        if parts.iter().any(|seg| seg.is_empty()) {
            return Err(SpacyError::InvalidInput(format!(
                "invalid dot-notation path '{raw}': empty segment is not allowed"
            )));
        }
        let root = parts[0].to_string();
        let entry = result.entry(root).or_default();
        if parts.len() > 1 {
            entry.insert(parts[1..].join("."));
        }
    }
    Ok(result)
}

/// Validate component attribute declarations for `assigns` and `requires`.
///
/// Accepts:
/// - Standard `doc.<attr>` (52 known attributes) and `token.<attr>` (78 known attributes)
/// - Custom extensions `doc._.<name>`, `token._.<name>`, and `span._.<name>`
///
/// Rejects invalid declarations using spaCy's domain error codes (`E180`~`E185`).
pub fn validate_attrs(attrs: &[String]) -> Result<()> {
    for raw in attrs {
        let lowered = raw.to_ascii_lowercase();
        let parts: Vec<&str> = lowered.split('.').collect();
        let obj_key = parts[0];

        if obj_key != "doc" && obj_key != "token" && obj_key != "span" {
            return Err(SpacyError::domain(
                "E181",
                format!(
                    "Received invalid attributes for unknown object {obj_key}: {raw}. Only Doc and Token attributes are supported."
                ),
            ));
        }

        if parts.len() == 1 || (parts.len() == 2 && parts[1].is_empty()) {
            return Err(SpacyError::domain(
                "E182",
                format!(
                    "Received invalid attribute declaration: {obj_key}\nDid you forget to define the attribute? For example: `{obj_key}.???`"
                ),
            ));
        }

        let attr = parts[1];
        if obj_key == "span" && attr != "_" {
            return Err(SpacyError::domain(
                "E180",
                format!(
                    "Span attributes can't be declared as required or assigned by components, since spans are only views of the Doc. Use Doc and Token attributes (or custom extension attributes) only and remove the following: {raw}"
                ),
            ));
        }

        if attr == "_" {
            if parts.len() == 2 || parts[2].is_empty() {
                return Err(SpacyError::domain(
                    "E182",
                    format!(
                        "Received invalid attribute declaration: {obj_key}._\nDid you forget to define the attribute? For example: `{obj_key}._.???`"
                    ),
                ));
            }
            if parts.len() > 3 || parts[2..].iter().any(|s| s.is_empty()) {
                let good = format!("{obj_key}._.{}", parts[2]);
                return Err(SpacyError::domain(
                    "E183",
                    format!(
                        "Received invalid attribute declaration: {lowered}\nOnly top-level attributes are supported, for example: {good}"
                    ),
                ));
            }
            continue;
        }

        if let Some(solution) = attr.strip_suffix('_') {
            return Err(SpacyError::domain(
                "E184",
                format!(
                    "Only attributes without underscores are supported in component attribute declarations (because underscore and non-underscore attributes are connected anyways): {attr} -> {solution}"
                ),
            ));
        }

        if parts.len() > 2 {
            let good = format!("{obj_key}.{attr}");
            return Err(SpacyError::domain(
                "E183",
                format!(
                    "Received invalid attribute declaration: {lowered}\nOnly top-level attributes are supported, for example: {good}"
                ),
            ));
        }

        let exists = match obj_key {
            "doc" => DOC_ATTRS.binary_search(&attr).is_ok(),
            "token" => TOKEN_ATTRS.binary_search(&attr).is_ok(),
            _ => false,
        };
        if !exists {
            return Err(SpacyError::domain(
                "E185",
                format!(
                    "Received invalid attribute in component attribute declaration: `{obj_key}.{attr}`\nAttribute '{attr}' does not exist on {obj_key}."
                ),
            ));
        }
    }
    Ok(())
}

/// Analyze an ordered slice of `(component_name, FactoryMeta)` pairs for unmet requirements.
///
/// Tracks attributes assigned by preceding components only (without implicitly injecting
/// tokenizer defaults, matching Python spaCy's `pipe_analysis.analyze_pipes`). When `warn`
/// is `true` and a component has unmet requirements, emits a structured `tracing::warn!`
/// diagnostic event via `crate::diag::emit_warning_event`.
pub fn analyze_pipes(
    components: &[(&str, &FactoryMeta)],
    warn: bool,
) -> Result<PipeAnalysisReport> {
    let mut report = PipeAnalysisReport::default();
    let mut assigned_so_far: BTreeSet<String> = BTreeSet::new();

    for &(name, meta) in components {
        validate_attrs(&meta.assigns)?;
        validate_attrs(&meta.requires)?;

        report.summary.insert(
            name.to_string(),
            PipeSummary {
                assigns: meta.assigns.clone(),
                requires: meta.requires.clone(),
                scores: meta.scores.clone(),
                retokenizes: meta.retokenizes,
            },
        );

        let mut missing = Vec::new();
        let mut seen_missing = BTreeSet::new();
        for req in &meta.requires {
            let normalized = req.to_ascii_lowercase();
            let entry = report.attrs.entry(req.clone()).or_default();
            if !entry.requires.iter().any(|c| c == name) {
                entry.requires.push(name.to_string());
            }
            if !assigned_so_far.contains(&normalized) && seen_missing.insert(normalized) {
                missing.push(req.clone());
            }
        }

        if warn && !missing.is_empty() {
            emit_warning_event(
                "pipe_analysis.missing_requires",
                &format!(
                    "Component '{name}' requirements not met: {}",
                    missing.join(", ")
                ),
            );
        }
        report.problems.insert(name.to_string(), missing);

        for assign in &meta.assigns {
            let entry = report.attrs.entry(assign.clone()).or_default();
            if !entry.assigns.iter().any(|c| c == name) {
                entry.assigns.push(name.to_string());
            }
            assigned_so_far.insert(assign.to_ascii_lowercase());
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_attr_tables_are_sorted_unique_and_expected_sizes() {
        assert_eq!(DOC_ATTRS.len(), 52);
        assert_eq!(TOKEN_ATTRS.len(), 78);
        assert!(DOC_ATTRS.windows(2).all(|w| w[0] < w[1]));
        assert!(TOKEN_ATTRS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn validate_attrs_accepts_valid_standard_and_extension_paths() {
        let valid = vec![
            String::from("doc.sents"),
            String::from("doc.ents"),
            String::from("doc.tensor"),
            String::from("token.pos"),
            String::from("token.tag"),
            String::from("token.lemma"),
            String::from("DOC.CATS"),
            String::from("doc._.custom_flag"),
            String::from("token._.custom_lemma"),
            String::from("span._.priority"),
        ];
        validate_attrs(&valid).unwrap();

        let grouped = dot_to_dict(&valid).unwrap();
        assert!(grouped["doc"].contains("ents"));
        assert!(grouped["doc"].contains("cats"));
        assert!(grouped["doc"].contains("_.custom_flag"));
        assert!(grouped["token"].contains("pos"));
        assert!(grouped["token"].contains("_.custom_lemma"));
        assert!(grouped["span"].contains("_.priority"));
    }

    #[test]
    fn validate_attrs_maps_all_six_spacy_error_codes() {
        // E180: non-extension span attribute
        assert_eq!(
            validate_attrs(&[String::from("span.label")])
                .unwrap_err()
                .code(),
            Some("E180")
        );
        // E181: unknown root object
        assert_eq!(
            validate_attrs(&[String::from("doc_ents")])
                .unwrap_err()
                .code(),
            Some("E181")
        );
        assert_eq!(
            validate_attrs(&[String::from("lexeme.orth")])
                .unwrap_err()
                .code(),
            Some("E181")
        );
        // E182: missing attribute or bare underscore
        for bad in ["doc", "token", "span", "doc._", "token._", "span._"] {
            assert_eq!(
                validate_attrs(&[String::from(bad)]).unwrap_err().code(),
                Some("E182"),
                "expected E182 for {bad}"
            );
        }
        // E183: nested path beyond top-level attribute
        for bad in ["doc.ents.label", "token.tag.xyz", "token._.xyz.abc"] {
            assert_eq!(
                validate_attrs(&[String::from(bad)]).unwrap_err().code(),
                Some("E183"),
                "expected E183 for {bad}"
            );
        }
        // E184: trailing underscore attribute
        for bad in ["token.pos_", "token.tag_", "doc.lang_"] {
            assert_eq!(
                validate_attrs(&[String::from(bad)]).unwrap_err().code(),
                Some("E184"),
                "expected E184 for {bad}"
            );
        }
        // E185: nonexistent attribute on doc/token
        for bad in ["doc.xyz", "token.xyz"] {
            assert_eq!(
                validate_attrs(&[String::from(bad)]).unwrap_err().code(),
                Some("E185"),
                "expected E185 for {bad}"
            );
        }
    }

    #[test]
    fn analyze_pipes_tracks_upstream_assigns_problems_and_does_not_inject_tokenizer_defaults() {
        let c1 = FactoryMeta::new("c1").with_assigns(["token.tag", "doc.tensor"]);
        let c2 = FactoryMeta::new("c2")
            .with_requires(["token.tag", "token.pos", "token.orth"])
            .with_assigns(["token.lemma", "doc.tensor"]);
        let c3 = FactoryMeta::new("c3")
            .with_requires(["token.lemma"])
            .with_assigns(["token._.custom_lemma"]);

        let report = analyze_pipes(&[("c1", &c1), ("c2", &c2), ("c3", &c3)], true).unwrap();
        assert!(report.problems["c1"].is_empty());
        // Tokenizer does not implicitly satisfy token.orth in spaCy pipe_analysis.
        assert_eq!(report.problems["c2"], vec!["token.pos", "token.orth"]);
        assert!(report.problems["c3"].is_empty());

        assert_eq!(report.attrs["doc.tensor"].assigns, vec!["c1", "c2"]);
        assert_eq!(report.attrs["token.pos"].requires, vec!["c2"]);
        assert_eq!(report.attrs["token.lemma"].assigns, vec!["c2"]);
        assert_eq!(report.attrs["token.lemma"].requires, vec!["c3"]);
        assert_eq!(
            report.summary["c1"].assigns,
            vec!["token.tag", "doc.tensor"]
        );
    }
}
