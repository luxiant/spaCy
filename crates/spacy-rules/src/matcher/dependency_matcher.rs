//! Semgrex dependency tree pattern matcher (`DependencyMatcher`) supporting all 20
//! upstream spaCy relation operators.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, ExtValue, Span, Token};
use spacy_core::typedefs::HashId;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_loads, msgpack_dumps, msgpack_loads};

use crate::diag::emit_warning;
use crate::matcher::pattern::{PatternOp, TokenPattern, parse_token_pattern_from_ext_value};
use crate::matcher::{MatchOptions, check_missing_annotations};

// DD:DQ-46 — Consume Layer 3 dependency tree APIs (head, children, lefts, rights, ancestors, subtree, edges).
// DD:DQ-69 — Reject serialization with SpacyError::Serialization when custom callbacks are present.
// DD:DQ-88 — Separate &mut self mutation, &self Send+Sync matching, and call/call_mut on_match safety.
// DD:DQ-91 — Implement DependencyMatcher with all 20 Semgrex operators, strict graph validation, and backtracking search.

/// Callback invoked on mutable document matching when a dependency rule triggers (`DependencyMatcher::call_mut`).
pub type DepMatchCallback =
    Arc<dyn Fn(&DependencyMatcher, &mut Doc, usize, &[DepMatch]) -> Result<()> + Send + Sync>;

/// Semgrex syntactic and linear relation operators (`REL_OP`) between `LEFT_ID` and `RIGHT_ID`.
///
/// Direction follows Python spaCy's `DependencyMatcher` (`LEFT_ID <op> RIGHT_ID`):
/// for example, `Head` (`>`) holds when `LEFT` is the immediate syntactic head of `RIGHT`
/// (`RIGHT` is a direct child of `LEFT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DepRelOp {
    /// `>` — `LEFT` is the immediate syntactic head of `RIGHT` (`RIGHT` in `LEFT.children`).
    Head,
    /// `<` — `LEFT` is an immediate syntactic child of `RIGHT` (`RIGHT == LEFT.head`, non-root).
    Child,
    /// `>>` — `LEFT` is a strict syntactic ancestor of `RIGHT` (`RIGHT` in `LEFT.subtree`, `RIGHT != LEFT`).
    Ancestor,
    /// `<<` — `LEFT` is a strict syntactic descendant of `RIGHT` (`RIGHT` in `LEFT.ancestors`).
    Descendant,
    /// `.` — `LEFT` immediately precedes `RIGHT` within the same parse tree (`RIGHT.i == LEFT.i + 1`).
    ImmediatelyPrecedes,
    /// `;` — `LEFT` immediately follows `RIGHT` within the same parse tree (`RIGHT.i == LEFT.i - 1`).
    ImmediatelyFollows,
    /// `.*` — `LEFT` precedes `RIGHT` within the same parse tree (`LEFT.i < RIGHT.i`).
    Precedes,
    /// `;*` — `LEFT` follows `RIGHT` within the same parse tree (`RIGHT.i < LEFT.i`).
    Follows,
    /// `$+` — `RIGHT` is an immediate right sibling of `LEFT` (`RIGHT.i == LEFT.i + 1`, same head).
    ImmediatelyRightSibling,
    /// `$-` — `RIGHT` is an immediate left sibling of `LEFT` (`RIGHT.i == LEFT.i - 1`, same head).
    ImmediatelyLeftSibling,
    /// `$++` — `RIGHT` is a right sibling of `LEFT` (`RIGHT.i > LEFT.i`, same head).
    RightSibling,
    /// `$--` — `RIGHT` is a left sibling of `LEFT` (`RIGHT.i < LEFT.i`, same head).
    LeftSibling,
    /// `>+` — `RIGHT` is an immediate right child of `LEFT` (`RIGHT` in `LEFT.rights`, `RIGHT.i == LEFT.i + 1`).
    ImmediatelyRightChild,
    /// `>-` — `RIGHT` is an immediate left child of `LEFT` (`RIGHT` in `LEFT.lefts`, `RIGHT.i == LEFT.i - 1`).
    ImmediatelyLeftChild,
    /// `>++` — `RIGHT` is a right child of `LEFT` (`RIGHT` in `LEFT.rights`).
    RightChild,
    /// `>--` — `RIGHT` is a left child of `LEFT` (`RIGHT` in `LEFT.lefts`).
    LeftChild,
    /// `<+` — `RIGHT` is the immediate right parent of `LEFT` (`LEFT.head.i == LEFT.i + 1`).
    ImmediatelyRightParent,
    /// `<-` — `RIGHT` is the immediate left parent of `LEFT` (`LEFT.head.i == LEFT.i - 1`).
    ImmediatelyLeftParent,
    /// `<++` — `RIGHT` is a right parent of `LEFT` (`LEFT.head.i > LEFT.i`).
    RightParent,
    /// `<--` — `RIGHT` is a left parent of `LEFT` (`LEFT.head.i < LEFT.i`).
    LeftParent,
}

impl DepRelOp {
    /// Return all 20 supported Semgrex operators in canonical order.
    #[must_use]
    pub const fn all() -> [Self; 20] {
        [
            Self::Head,
            Self::Child,
            Self::Ancestor,
            Self::Descendant,
            Self::ImmediatelyPrecedes,
            Self::ImmediatelyFollows,
            Self::Precedes,
            Self::Follows,
            Self::ImmediatelyRightSibling,
            Self::ImmediatelyLeftSibling,
            Self::RightSibling,
            Self::LeftSibling,
            Self::ImmediatelyRightChild,
            Self::ImmediatelyLeftChild,
            Self::RightChild,
            Self::LeftChild,
            Self::ImmediatelyRightParent,
            Self::ImmediatelyLeftParent,
            Self::RightParent,
            Self::LeftParent,
        ]
    }

    /// Return the exact spaCy Semgrex symbol string for this operator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Head => ">",
            Self::Child => "<",
            Self::Ancestor => ">>",
            Self::Descendant => "<<",
            Self::ImmediatelyPrecedes => ".",
            Self::ImmediatelyFollows => ";",
            Self::Precedes => ".*",
            Self::Follows => ";*",
            Self::ImmediatelyRightSibling => "$+",
            Self::ImmediatelyLeftSibling => "$-",
            Self::RightSibling => "$++",
            Self::LeftSibling => "$--",
            Self::ImmediatelyRightChild => ">+",
            Self::ImmediatelyLeftChild => ">-",
            Self::RightChild => ">++",
            Self::LeftChild => ">--",
            Self::ImmediatelyRightParent => "<+",
            Self::ImmediatelyLeftParent => "<-",
            Self::RightParent => "<++",
            Self::LeftParent => "<--",
        }
    }

    /// Parse a Semgrex operator string, returning `E1007` on unsupported symbols.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            ">" => Ok(Self::Head),
            "<" => Ok(Self::Child),
            ">>" => Ok(Self::Ancestor),
            "<<" => Ok(Self::Descendant),
            "." => Ok(Self::ImmediatelyPrecedes),
            ";" => Ok(Self::ImmediatelyFollows),
            ".*" => Ok(Self::Precedes),
            ";*" => Ok(Self::Follows),
            "$+" => Ok(Self::ImmediatelyRightSibling),
            "$-" => Ok(Self::ImmediatelyLeftSibling),
            "$++" => Ok(Self::RightSibling),
            "$--" => Ok(Self::LeftSibling),
            ">+" => Ok(Self::ImmediatelyRightChild),
            ">-" => Ok(Self::ImmediatelyLeftChild),
            ">++" => Ok(Self::RightChild),
            ">--" => Ok(Self::LeftChild),
            "<+" => Ok(Self::ImmediatelyRightParent),
            "<-" => Ok(Self::ImmediatelyLeftParent),
            "<++" => Ok(Self::RightParent),
            "<--" => Ok(Self::LeftParent),
            _ => Err(SpacyError::domain(
                "E1007",
                format!("Unsupported DependencyMatcher operator '{raw}'."),
            )),
        }
    }
}

impl fmt::Display for DepRelOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DepRelOp {
    type Err = SpacyError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Single node specification inside a dependency tree pattern.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepPatternNode {
    /// Unique identifier for this node within its pattern (`RIGHT_ID`).
    pub right_id: String,
    /// Single-token attribute constraints (`RIGHT_ATTRS`).
    pub right_attrs: TokenPattern,
    /// Identifier of a previously declared node (`LEFT_ID`; must be `None` for the anchor node).
    pub left_id: Option<String>,
    /// Semgrex relation from `left_id` to `right_id` (`REL_OP`; must be `None` for the anchor node).
    pub rel_op: Option<DepRelOp>,
}

impl DepPatternNode {
    /// Construct the anchor (first) node of a dependency pattern.
    #[must_use]
    pub fn anchor(right_id: impl Into<String>, right_attrs: TokenPattern) -> Self {
        Self {
            right_id: right_id.into(),
            right_attrs,
            left_id: None,
            rel_op: None,
        }
    }

    /// Construct a non-anchor node linked to a previously declared `left_id` via `rel_op`.
    #[must_use]
    pub fn node(
        left_id: impl Into<String>,
        rel_op: DepRelOp,
        right_id: impl Into<String>,
        right_attrs: TokenPattern,
    ) -> Self {
        Self {
            right_id: right_id.into(),
            right_attrs,
            left_id: Some(left_id.into()),
            rel_op: Some(rel_op),
        }
    }
}

/// Matched dependency tree assignment aligned 1:1 with the pattern's node declaration order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DepMatch {
    /// Interned match rule identifier (`HashId`).
    pub match_id: HashId,
    /// Document-absolute token indices corresponding 1:1 to each [`DepPatternNode`].
    pub token_ids: Vec<usize>,
}

impl DepMatch {
    /// Construct a new [`DepMatch`].
    #[must_use]
    pub fn new(match_id: HashId, token_ids: Vec<usize>) -> Self {
        Self {
            match_id,
            token_ids,
        }
    }
}

/// Parse a dependency pattern (JSON array of node objects) from a neutral [`ExtValue`].
pub fn parse_dep_pattern_from_ext_value(
    value: &ExtValue,
    validate: bool,
) -> Result<Vec<DepPatternNode>> {
    let ExtValue::Array(items) = value else {
        return Err(SpacyError::domain(
            "E1008",
            "Invalid pattern: each dependency pattern must be a list of node objects.",
        ));
    };
    if items.is_empty() {
        return Err(SpacyError::domain(
            "E012",
            "Cannot add pattern for zero tokens to DependencyMatcher.",
        ));
    }

    let mut nodes = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let ExtValue::Map(map) = item else {
            return Err(SpacyError::domain(
                "E1008",
                "Invalid pattern: each node in a dependency pattern must be an object/map.",
            ));
        };

        let has_right_id = map.contains_key("RIGHT_ID");
        let has_right_attrs = map.contains_key("RIGHT_ATTRS");
        let has_left_id = map.contains_key("LEFT_ID");
        let has_rel_op = map.contains_key("REL_OP");

        if idx == 0 {
            if !has_right_id && !has_right_attrs {
                return Err(SpacyError::domain(
                    "E098",
                    "Invalid pattern: expected both RIGHT_ID and RIGHT_ATTRS.",
                ));
            }
            if !has_right_id || !has_right_attrs || has_left_id || has_rel_op {
                return Err(SpacyError::domain(
                    "E099",
                    "Invalid pattern: the first node of pattern should be an anchor node containing only RIGHT_ID and RIGHT_ATTRS.",
                ));
            }
        } else {
            if !has_right_id && !has_right_attrs {
                return Err(SpacyError::domain(
                    "E098",
                    "Invalid pattern: expected both RIGHT_ID and RIGHT_ATTRS.",
                ));
            }
            let mut missing = Vec::new();
            for req in ["LEFT_ID", "REL_OP", "RIGHT_ATTRS", "RIGHT_ID"] {
                if !map.contains_key(req) {
                    missing.push(req);
                }
            }
            if !missing.is_empty() {
                return Err(SpacyError::domain(
                    "E100",
                    format!(
                        "Nodes other than the anchor node should all contain LEFT_ID, REL_OP, RIGHT_ATTRS, RIGHT_ID, but these are missing: {}",
                        missing.join(", ")
                    ),
                ));
            }
            let unsupported: Vec<&str> = map
                .keys()
                .map(String::as_str)
                .filter(|k| !matches!(*k, "LEFT_ID" | "REL_OP" | "RIGHT_ATTRS" | "RIGHT_ID"))
                .collect();
            if !unsupported.is_empty() {
                emit_warning(
                    "W126",
                    &format!("These keys are unsupported: {}", unsupported.join(", ")),
                );
            }
        }

        let right_id = match map.get("RIGHT_ID") {
            Some(ExtValue::String(s)) if !s.is_empty() => s.clone(),
            _ => {
                return Err(SpacyError::domain(
                    "E098",
                    "Invalid pattern: RIGHT_ID must be a non-empty string.",
                ));
            }
        };

        let right_attrs_val = map.get("RIGHT_ATTRS").ok_or_else(|| {
            SpacyError::domain(
                "E098",
                "Invalid pattern: expected both RIGHT_ID and RIGHT_ATTRS.",
            )
        })?;
        let right_attrs = parse_dep_right_attrs(right_attrs_val, validate)?;

        let (left_id, rel_op) = if idx == 0 {
            (None, None)
        } else {
            let left = match map.get("LEFT_ID") {
                Some(ExtValue::String(s)) if !s.is_empty() => s.clone(),
                _ => {
                    return Err(SpacyError::domain(
                        "E100",
                        "Invalid pattern: LEFT_ID must be a non-empty string.",
                    ));
                }
            };
            let op_str = match map.get("REL_OP") {
                Some(ExtValue::String(s)) => s.as_str(),
                _ => {
                    return Err(SpacyError::domain(
                        "E1007",
                        "Unsupported DependencyMatcher operator (expected string).",
                    ));
                }
            };
            let rel = DepRelOp::parse(op_str)?;
            (Some(left), Some(rel))
        };

        nodes.push(DepPatternNode {
            right_id,
            right_attrs,
            left_id,
            rel_op,
        });
    }

    validate_dep_nodes(&nodes, validate)?;
    Ok(nodes)
}

/// Parse a dependency pattern from a JSON array string.
pub fn parse_dep_pattern_from_json(json: &str, validate: bool) -> Result<Vec<DepPatternNode>> {
    let val: ExtValue = json_loads(json).map_err(|err| {
        SpacyError::domain(
            "E1008",
            format!("Failed to parse DependencyMatcher pattern JSON: {err}"),
        )
    })?;
    parse_dep_pattern_from_ext_value(&val, validate)
}

fn parse_dep_right_attrs(value: &ExtValue, validate: bool) -> Result<TokenPattern> {
    let ExtValue::Map(map) = value else {
        return Err(SpacyError::domain(
            "E1008",
            "RIGHT_ATTRS in DependencyMatcher must be a JSON object/map.",
        ));
    };

    // Inspect OP before invoking strict TokenPattern parser so OP="1" and "{1}" are accepted
    // while all multi-token / optional quantifiers are uniformly rejected with E1016.
    let mut sanitized = map.clone();
    let mut parsed_op = PatternOp::One;
    let op_keys: Vec<String> = sanitized
        .keys()
        .filter(|k| k.eq_ignore_ascii_case("OP"))
        .cloned()
        .collect();
    for key in op_keys {
        if let Some(op_val) = sanitized.remove(&key) {
            let ExtValue::String(op_str) = op_val else {
                return Err(SpacyError::domain(
                    "E1016",
                    "DependencyMatcher RIGHT_ATTRS 'OP' must be '1', '{1}', or '!'.",
                ));
            };
            let op = PatternOp::parse(&op_str, false)?;
            parsed_op = normalize_dep_op(op)?;
        }
    }

    let mut pattern = parse_token_pattern_from_ext_value(&ExtValue::Map(sanitized), validate)?;
    pattern.op = parsed_op;
    Ok(pattern)
}

fn normalize_dep_op(op: PatternOp) -> Result<PatternOp> {
    match op {
        PatternOp::One | PatternOp::Exact(1) => Ok(PatternOp::One),
        PatternOp::Not => Ok(PatternOp::Not),
        other => Err(SpacyError::domain(
            "E1016",
            format!(
                "The operator 'OP': '{other}' is not supported in DependencyMatcher token patterns. Only single-token '1' (default) and '!' are allowed."
            ),
        )),
    }
}

fn validate_dep_nodes(
    nodes: &[DepPatternNode],
    validate: bool,
) -> Result<Vec<Option<(usize, DepRelOp)>>> {
    if nodes.is_empty() {
        return Err(SpacyError::domain(
            "E012",
            "Cannot add pattern for zero tokens to DependencyMatcher.",
        ));
    }

    let mut declared: BTreeMap<&str, usize> = BTreeMap::new();
    let mut links = Vec::with_capacity(nodes.len());

    for (idx, node) in nodes.iter().enumerate() {
        if node.right_id.is_empty() {
            return Err(SpacyError::domain(
                "E098",
                "Invalid pattern: RIGHT_ID must not be empty.",
            ));
        }

        // Validate quantifier strictly (only One / Exact(1) / Not allowed -> E1016).
        // DD:DQ-347 — Bind validated operator explicitly instead of `let _ =` in production code.
        let _validated_op = normalize_dep_op(node.right_attrs.op)?;
        node.right_attrs.validate(validate)?;

        if idx == 0 {
            if node.left_id.is_some() || node.rel_op.is_some() {
                return Err(SpacyError::domain(
                    "E099",
                    "Invalid pattern: the first node of pattern must be an anchor node without LEFT_ID or REL_OP.",
                ));
            }
            declared.insert(node.right_id.as_str(), 0);
            links.push(None);
        } else {
            let Some(left_id) = node.left_id.as_deref() else {
                return Err(SpacyError::domain(
                    "E100",
                    "Nodes other than the anchor node must specify LEFT_ID and REL_OP (missing LEFT_ID).",
                ));
            };
            let Some(rel_op) = node.rel_op else {
                return Err(SpacyError::domain(
                    "E100",
                    "Nodes other than the anchor node must specify LEFT_ID and REL_OP (missing REL_OP).",
                ));
            };
            if declared.contains_key(node.right_id.as_str()) {
                return Err(SpacyError::domain(
                    "E101",
                    format!(
                        "RIGHT_ID '{}' is duplicated; RIGHT_ID must be a new node.",
                        node.right_id
                    ),
                ));
            }
            let Some(&left_idx) = declared.get(left_id) else {
                return Err(SpacyError::domain(
                    "E101",
                    format!("LEFT_ID '{left_id}' has not been declared in any previous node."),
                ));
            };
            declared.insert(node.right_id.as_str(), idx);
            links.push(Some((left_idx, rel_op)));
        }
    }

    Ok(links)
}

#[derive(Debug, Clone)]
struct CompiledDepPattern {
    nodes: Vec<DepPatternNode>,
    /// For each node `i > 0`, `Some((left_idx, rel_op))` where `left_idx < i`.
    links: Vec<Option<(usize, DepRelOp)>>,
}

struct DepRuleEntry {
    patterns: Vec<CompiledDepPattern>,
    on_match: Option<DepMatchCallback>,
}

impl fmt::Debug for DepRuleEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DepRuleEntry")
            .field("pattern_count", &self.patterns.len())
            .field("has_on_match", &self.on_match.is_some())
            .finish()
    }
}

/// Dependency parse tree matcher supporting all 20 Semgrex operators.
///
/// Corresponds to Python `spacy.matcher.DependencyMatcher`.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_core::Pos;
/// use spacy_rules::{DependencyMatcher, blank, matcher::parse_dep_pattern_from_json};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// let mut doc = nlp.call("Cats sleep")?;
/// if let Some(mut t) = doc.token_mut(0) {
///     t.set_pos(Pos::Noun);
///     t.set_dep_str("nsubj")?;
/// }
/// if let Some(mut t) = doc.token_mut(1) {
///     t.set_pos(Pos::Verb);
///     t.set_dep_str("ROOT")?;
/// }
/// doc.set_head(0, 1)?;
/// doc.set_head(1, 1)?;
///
/// let pat = parse_dep_pattern_from_json(r#"[
///   {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"POS": "VERB"}},
///   {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": "nsubj"}}
/// ]"#, true)?;
/// let mut dm = DependencyMatcher::new(Arc::clone(nlp.vocab()));
/// dm.add("SUBJ", vec![pat])?;
/// let hits = dm.call(&doc)?;
/// assert_eq!(hits.len(), 1);
/// # Ok(())
/// # }
/// ```
pub struct DependencyMatcher {
    vocab: Arc<Vocab>,
    rules: BTreeMap<HashId, DepRuleEntry>,
    seen_attrs: BTreeSet<AttrId>,
    validate: bool,
}

impl fmt::Debug for DependencyMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DependencyMatcher")
            .field("rule_count", &self.rules.len())
            .field("validate", &self.validate)
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
struct DependencyMatcherPayload {
    validate: bool,
    rules: BTreeMap<HashId, Vec<Vec<DepPatternNode>>>,
}

impl DependencyMatcher {
    /// Create a new [`DependencyMatcher`] with `validate = false` (matching Python spaCy's default).
    #[must_use]
    pub fn new(vocab: Arc<Vocab>) -> Self {
        Self::with_validate(vocab, false)
    }

    /// Create a new [`DependencyMatcher`] with explicit `validate` mode.
    #[must_use]
    pub fn with_validate(vocab: Arc<Vocab>, validate: bool) -> Self {
        Self {
            vocab,
            rules: BTreeMap::new(),
            seen_attrs: BTreeSet::new(),
            validate,
        }
    }

    /// Return a reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return whether strict `schemas.py` token attribute validation is enabled.
    #[must_use]
    pub const fn validate(&self) -> bool {
        self.validate
    }

    /// Return the number of registered rule IDs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Return `true` if no rules are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Return `true` if a rule with string ID `key` is registered.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        let id = self.vocab.strings().as_int(key);
        self.rules.contains_key(&id)
    }

    /// Return `true` if a rule with hash ID `key` is registered.
    #[must_use]
    pub fn contains_id(&self, key: HashId) -> bool {
        self.rules.contains_key(&key)
    }

    /// Retrieve registered node patterns for string ID `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<Vec<&[DepPatternNode]>> {
        let id = self.vocab.strings().as_int(key);
        self.get_id(id)
    }

    /// Retrieve registered node patterns for hash ID `key`.
    #[must_use]
    pub fn get_id(&self, key: HashId) -> Option<Vec<&[DepPatternNode]>> {
        self.rules
            .get(&key)
            .map(|entry| entry.patterns.iter().map(|p| p.nodes.as_slice()).collect())
    }

    /// Add one or more dependency tree patterns under `key`.
    pub fn add(&mut self, key: &str, patterns: Vec<Vec<DepPatternNode>>) -> Result<HashId> {
        self.add_with_options(key, patterns, None)
    }

    /// Add one or more dependency tree patterns under `key` with an optional `on_match` callback.
    pub fn add_with_options(
        &mut self,
        key: &str,
        patterns: Vec<Vec<DepPatternNode>>,
        on_match: Option<DepMatchCallback>,
    ) -> Result<HashId> {
        if patterns.is_empty() {
            return Err(SpacyError::domain(
                "E012",
                format!("Cannot add empty pattern list to DependencyMatcher for key '{key}'."),
            ));
        }

        let mut compiled_batch = Vec::with_capacity(patterns.len());
        let mut batch_attrs = BTreeSet::new();

        for mut nodes in patterns {
            let links = validate_dep_nodes(&nodes, self.validate)?;
            for node in &mut nodes {
                node.right_attrs.op = normalize_dep_op(node.right_attrs.op)?;
                batch_attrs.extend(node.right_attrs.referenced_attrs());
            }
            compiled_batch.push(CompiledDepPattern { nodes, links });
        }

        let key_id = self.vocab.strings().add(key)?;
        self.seen_attrs.extend(batch_attrs);

        match self.rules.get_mut(&key_id) {
            Some(entry) => {
                entry.patterns.extend(compiled_batch);
                entry.on_match = on_match;
            }
            None => {
                self.rules.insert(
                    key_id,
                    DepRuleEntry {
                        patterns: compiled_batch,
                        on_match,
                    },
                );
            }
        }

        Ok(key_id)
    }

    /// Remove rule `key` from the dependency matcher (`E175` if unregistered).
    pub fn remove(&mut self, key: &str) -> Result<()> {
        let id = self.vocab.strings().as_int(key);
        if self.rules.remove(&id).is_none() {
            return Err(SpacyError::domain(
                "E175",
                format!("Can't remove rule for unknown match pattern ID: {key}"),
            ));
        }
        self.rebuild_seen_attrs();
        Ok(())
    }

    /// Remove rule by hash ID `key` (`E175` if unregistered).
    pub fn remove_id(&mut self, key: HashId) -> Result<()> {
        if self.rules.remove(&key).is_none() {
            return Err(SpacyError::domain(
                "E175",
                format!("Can't remove rule for unknown match pattern ID: {key}"),
            ));
        }
        self.rebuild_seen_attrs();
        Ok(())
    }

    fn rebuild_seen_attrs(&mut self) {
        self.seen_attrs.clear();
        for entry in self.rules.values() {
            for pat in &entry.patterns {
                for node in &pat.nodes {
                    self.seen_attrs.extend(node.right_attrs.referenced_attrs());
                }
            }
        }
    }

    /// Find all dependency matches across `doc` with default [`MatchOptions`].
    ///
    /// Returns [`SpacyError::InvalidInput`] if any matched rule has an `on_match` callback registered.
    pub fn call(&self, doc: &Doc) -> Result<Vec<DepMatch>> {
        self.call_with_options(doc, &MatchOptions::default())
    }

    /// Find all dependency matches across `doc` with explicit [`MatchOptions`].
    pub fn call_with_options(&self, doc: &Doc, options: &MatchOptions) -> Result<Vec<DepMatch>> {
        let matches = self.find_range_matches(doc, 0, doc.len(), options)?;
        self.ensure_no_on_match(&matches)?;
        Ok(matches)
    }

    /// Find all dependency matches within `span`, returning document-absolute token indices.
    pub fn call_span(&self, span: Span<'_>) -> Result<Vec<DepMatch>> {
        self.call_span_with_options(span, &MatchOptions::default())
    }

    /// Find all dependency matches within `span` with explicit [`MatchOptions`], returning document-absolute indices.
    pub fn call_span_with_options(
        &self,
        span: Span<'_>,
        options: &MatchOptions,
    ) -> Result<Vec<DepMatch>> {
        let matches = self.find_range_matches(span.doc(), span.start(), span.end(), options)?;
        self.ensure_no_on_match(&matches)?;
        Ok(matches)
    }

    /// Find all dependency matches across `doc` and invoke registered `on_match` callbacks.
    pub fn call_mut(&self, doc: &mut Doc) -> Result<Vec<DepMatch>> {
        self.call_mut_with_options(doc, &MatchOptions::default())
    }

    /// Find all dependency matches across `doc` with explicit [`MatchOptions`] and invoke `on_match` callbacks.
    pub fn call_mut_with_options(
        &self,
        doc: &mut Doc,
        options: &MatchOptions,
    ) -> Result<Vec<DepMatch>> {
        let matches = self.find_range_matches(doc, 0, doc.len(), options)?;
        for (idx, m) in matches.iter().enumerate() {
            if let Some(cb) = self
                .rules
                .get(&m.match_id)
                .and_then(|rule| rule.on_match.as_ref())
            {
                cb(self, doc, idx, &matches)?;
            }
        }
        Ok(matches)
    }

    fn ensure_no_on_match(&self, matches: &[DepMatch]) -> Result<()> {
        for m in matches {
            if self
                .rules
                .get(&m.match_id)
                .is_some_and(|rule| rule.on_match.is_some())
            {
                return Err(SpacyError::InvalidInput(format!(
                    "matched dependency rule '{}' has an on_match callback registered; call DependencyMatcher::call_mut instead of read-only call()",
                    self.vocab
                        .strings()
                        .get(m.match_id)
                        .map(|s| s.to_string())
                        .unwrap_or_else(|_| m.match_id.to_string())
                )));
            }
        }
        Ok(())
    }

    fn find_range_matches(
        &self,
        doc: &Doc,
        range_start: usize,
        range_end: usize,
        options: &MatchOptions,
    ) -> Result<Vec<DepMatch>> {
        if self.rules.is_empty() || range_start >= range_end {
            return Ok(Vec::new());
        }

        if !options.allow_missing {
            check_missing_annotations(doc, &self.seen_attrs)?;
        }

        // Precompute root index per token inside the range so matches stay within a single tree.
        let range_len = range_end - range_start;
        let mut token_roots = Vec::with_capacity(range_len);
        for idx in range_start..range_end {
            let root_i = match doc.get(idx) {
                Some(tok) => token_root_index(tok),
                None => idx,
            };
            token_roots.push(root_i);
        }

        let mut results = Vec::new();
        let mut rel_cache: BTreeMap<(usize, DepRelOp), Vec<usize>> = BTreeMap::new();

        for (&match_id, entry) in &self.rules {
            for pat in &entry.patterns {
                let n_nodes = pat.nodes.len();
                // Precompute matching candidate token indices per pattern node within the range.
                let mut node_matches: Vec<Vec<bool>> = vec![vec![false; range_len]; n_nodes];
                for (node_idx, node) in pat.nodes.iter().enumerate() {
                    for (offset, slot) in node_matches[node_idx].iter_mut().enumerate() {
                        let tok_i = range_start + offset;
                        if let Some(tok) = doc.get(tok_i) {
                            let raw = node.right_attrs.matches_token(tok)?;
                            *slot = if node.right_attrs.op == PatternOp::Not {
                                !raw
                            } else {
                                raw
                            };
                        }
                    }
                }

                let mut assigned = vec![0usize; n_nodes];
                for offset in 0..range_len {
                    if !node_matches[0][offset] {
                        continue;
                    }
                    let anchor_tok = range_start + offset;
                    let anchor_root = token_roots[offset];
                    assigned[0] = anchor_tok;
                    backtrack_nodes(
                        doc,
                        range_start,
                        range_end,
                        anchor_root,
                        &token_roots,
                        pat,
                        &node_matches,
                        1,
                        &mut assigned,
                        &mut rel_cache,
                        match_id,
                        &mut results,
                    );
                }
            }
        }

        Ok(results)
    }

    /// Deterministically serialize this dependency matcher to MessagePack bytes.
    ///
    /// Returns [`SpacyError::Serialization`] if any rule has an `on_match` callback.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.rules.values().any(|r| r.on_match.is_some()) {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "cannot serialize DependencyMatcher containing non-serializable on_match callbacks",
                ),
            });
        }
        let mut rules_map = BTreeMap::new();
        for (&key_id, entry) in &self.rules {
            let raw: Vec<Vec<DepPatternNode>> =
                entry.patterns.iter().map(|p| p.nodes.clone()).collect();
            rules_map.insert(key_id, raw);
        }
        let payload = DependencyMatcherPayload {
            validate: self.validate,
            rules: rules_map,
        };
        msgpack_dumps(&payload)
    }

    /// Restore this dependency matcher from MessagePack bytes, atomically replacing prior state.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let payload: DependencyMatcherPayload = msgpack_loads(bytes)?;
        let mut new_rules = BTreeMap::new();
        let mut new_seen = BTreeSet::new();

        for (key_id, raw_patterns) in payload.rules {
            if raw_patterns.is_empty() {
                return Err(SpacyError::domain(
                    "E012",
                    format!("Serialized DependencyMatcher rule {key_id} has zero patterns."),
                ));
            }
            let mut compiled = Vec::with_capacity(raw_patterns.len());
            for mut nodes in raw_patterns {
                let links = validate_dep_nodes(&nodes, payload.validate)?;
                for node in &mut nodes {
                    node.right_attrs.op = normalize_dep_op(node.right_attrs.op)?;
                    new_seen.extend(node.right_attrs.referenced_attrs());
                }
                compiled.push(CompiledDepPattern { nodes, links });
            }
            new_rules.insert(
                key_id,
                DepRuleEntry {
                    patterns: compiled,
                    on_match: None,
                },
            );
        }

        self.validate = payload.validate;
        self.rules = new_rules;
        self.seen_attrs = new_seen;
        Ok(())
    }

    /// Persist this dependency matcher to a single file at `path`.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
        Ok(())
    }

    /// Load this dependency matcher from a single file at `path`.
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = fs::read(path)?;
        self.from_bytes(&bytes)
    }
}

#[allow(clippy::too_many_arguments)]
fn backtrack_nodes(
    doc: &Doc,
    range_start: usize,
    range_end: usize,
    anchor_root: usize,
    token_roots: &[usize],
    pat: &CompiledDepPattern,
    node_matches: &[Vec<bool>],
    depth: usize,
    assigned: &mut Vec<usize>,
    rel_cache: &mut BTreeMap<(usize, DepRelOp), Vec<usize>>,
    match_id: HashId,
    results: &mut Vec<DepMatch>,
) {
    if depth == pat.nodes.len() {
        results.push(DepMatch::new(match_id, assigned.clone()));
        return;
    }

    let Some((left_idx, rel_op)) = pat.links[depth] else {
        return;
    };
    let left_tok = assigned[left_idx];

    let candidates = rel_cache
        .entry((left_tok, rel_op))
        .or_insert_with(|| resolve_rel_op(doc, left_tok, rel_op))
        .clone();

    for cand in candidates {
        if cand < range_start || cand >= range_end {
            continue;
        }
        let offset = cand - range_start;
        if token_roots[offset] != anchor_root || !node_matches[depth][offset] {
            continue;
        }
        assigned[depth] = cand;
        backtrack_nodes(
            doc,
            range_start,
            range_end,
            anchor_root,
            token_roots,
            pat,
            node_matches,
            depth + 1,
            assigned,
            rel_cache,
            match_id,
            results,
        );
    }
}

fn token_root_index(token: Token<'_>) -> usize {
    let ancestors = token.ancestors();
    match ancestors.last() {
        Some(root) => root.i(),
        None => token.i(),
    }
}

fn tree_span_bounds(doc: &Doc, token: Token<'_>) -> (usize, usize) {
    let root_i = token_root_index(token);
    match doc.get(root_i) {
        Some(root) => (root.left_edge().i(), root.right_edge().i() + 1),
        None => (token.i(), token.i() + 1),
    }
}

/// Evaluate `LEFT <op> RIGHT` returning sorted, deduplicated candidate `RIGHT` token indices.
fn resolve_rel_op(doc: &Doc, left_i: usize, op: DepRelOp) -> Vec<usize> {
    let Some(tok) = doc.get(left_i) else {
        return Vec::new();
    };
    match op {
        DepRelOp::Head => tok.children().into_iter().map(|t| t.i()).collect(),
        DepRelOp::Child => {
            let head = tok.head();
            if head.i() == left_i {
                Vec::new()
            } else {
                vec![head.i()]
            }
        }
        DepRelOp::Ancestor => tok
            .subtree()
            .into_iter()
            .filter(|t| t.i() != left_i)
            .map(|t| t.i())
            .collect(),
        DepRelOp::Descendant => tok.ancestors().into_iter().map(|t| t.i()).collect(),
        DepRelOp::ImmediatelyPrecedes => {
            let (_, sent_end) = tree_span_bounds(doc, tok);
            if left_i + 1 < sent_end && left_i + 1 < doc.len() {
                vec![left_i + 1]
            } else {
                Vec::new()
            }
        }
        DepRelOp::ImmediatelyFollows => {
            let (sent_start, _) = tree_span_bounds(doc, tok);
            if left_i > sent_start {
                vec![left_i - 1]
            } else {
                Vec::new()
            }
        }
        DepRelOp::Precedes => {
            let (_, sent_end) = tree_span_bounds(doc, tok);
            let upper = sent_end.min(doc.len());
            if left_i + 1 < upper {
                ((left_i + 1)..upper).collect()
            } else {
                Vec::new()
            }
        }
        DepRelOp::Follows => {
            let (sent_start, _) = tree_span_bounds(doc, tok);
            if sent_start < left_i {
                (sent_start..left_i).collect()
            } else {
                Vec::new()
            }
        }
        DepRelOp::ImmediatelyRightSibling => {
            let head = tok.head();
            if head.i() == left_i {
                return Vec::new();
            }
            head.children()
                .into_iter()
                .filter(|c| c.i() == left_i + 1)
                .map(|c| c.i())
                .collect()
        }
        DepRelOp::ImmediatelyLeftSibling => {
            let head = tok.head();
            if head.i() == left_i {
                return Vec::new();
            }
            head.children()
                .into_iter()
                .filter(|c| left_i > 0 && c.i() == left_i - 1)
                .map(|c| c.i())
                .collect()
        }
        DepRelOp::RightSibling => {
            let head = tok.head();
            if head.i() == left_i {
                return Vec::new();
            }
            head.children()
                .into_iter()
                .filter(|c| c.i() > left_i)
                .map(|c| c.i())
                .collect()
        }
        DepRelOp::LeftSibling => {
            let head = tok.head();
            if head.i() == left_i {
                return Vec::new();
            }
            head.children()
                .into_iter()
                .filter(|c| c.i() < left_i)
                .map(|c| c.i())
                .collect()
        }
        DepRelOp::ImmediatelyRightChild => tok
            .rights()
            .into_iter()
            .filter(|c| c.i() == left_i + 1)
            .map(|c| c.i())
            .collect(),
        DepRelOp::ImmediatelyLeftChild => tok
            .lefts()
            .into_iter()
            .filter(|c| left_i > 0 && c.i() == left_i - 1)
            .map(|c| c.i())
            .collect(),
        DepRelOp::RightChild => tok.rights().into_iter().map(|c| c.i()).collect(),
        DepRelOp::LeftChild => tok.lefts().into_iter().map(|c| c.i()).collect(),
        DepRelOp::ImmediatelyRightParent => {
            let head = tok.head();
            if head.i() == left_i + 1 {
                vec![head.i()]
            } else {
                Vec::new()
            }
        }
        DepRelOp::ImmediatelyLeftParent => {
            let head = tok.head();
            if left_i > 0 && head.i() == left_i - 1 {
                vec![head.i()]
            } else {
                Vec::new()
            }
        }
        DepRelOp::RightParent => {
            let head = tok.head();
            if head.i() > left_i {
                vec![head.i()]
            } else {
                Vec::new()
            }
        }
        DepRelOp::LeftParent => {
            let head = tok.head();
            if head.i() < left_i {
                vec![head.i()]
            } else {
                Vec::new()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    fn assert_send_sync<T: Send + Sync>() {}

    fn build_sample_parsed_doc(vocab: Arc<Vocab>) -> Doc {
        // Sentence: "The(0) quick(1) brown(2) fox(3) jumps(4) over(5) dogs(6)"
        // Heads:
        //   0(The)   -> 3(fox)   [det]
        //   1(quick) -> 3(fox)   [amod]
        //   2(brown) -> 3(fox)   [amod]
        //   3(fox)   -> 4(jumps) [nsubj]
        //   4(jumps) -> 4(jumps) [ROOT]
        //   5(over)  -> 4(jumps) [prep]
        //   6(dogs)  -> 5(over)  [pobj]
        let mut doc = Doc::from_words(
            vocab,
            &["The", "quick", "brown", "fox", "jumps", "over", "dogs"],
            None,
        )
        .unwrap();
        let deps = ["det", "amod", "amod", "nsubj", "ROOT", "prep", "pobj"];
        let heads = [3, 3, 3, 4, 4, 4, 5];
        for (i, (&dep, &head)) in deps.iter().zip(heads.iter()).enumerate() {
            doc.token_mut(i).unwrap().set_dep_str(dep).unwrap();
            doc.set_head(i, head).unwrap();
        }
        doc
    }

    #[test]
    fn dependency_matcher_is_send_and_sync() {
        assert_send_sync::<DependencyMatcher>();
    }

    #[test]
    fn all_20_semgrex_operators_match_expected_directions() {
        let vocab = Arc::new(Vocab::new());
        let doc = build_sample_parsed_doc(Arc::clone(&vocab));

        let cases: &[(&str, &str, DepRelOp, Vec<usize>)] = &[
            ("jumps", "fox", DepRelOp::Head, vec![4, 3]),
            ("fox", "jumps", DepRelOp::Child, vec![3, 4]),
            ("jumps", "quick", DepRelOp::Ancestor, vec![4, 1]),
            ("quick", "jumps", DepRelOp::Descendant, vec![1, 4]),
            ("quick", "brown", DepRelOp::ImmediatelyPrecedes, vec![1, 2]),
            ("brown", "quick", DepRelOp::ImmediatelyFollows, vec![2, 1]),
            ("The", "dogs", DepRelOp::Precedes, vec![0, 6]),
            ("dogs", "The", DepRelOp::Follows, vec![6, 0]),
            (
                "quick",
                "brown",
                DepRelOp::ImmediatelyRightSibling,
                vec![1, 2],
            ),
            (
                "brown",
                "quick",
                DepRelOp::ImmediatelyLeftSibling,
                vec![2, 1],
            ),
            ("The", "brown", DepRelOp::RightSibling, vec![0, 2]),
            ("brown", "The", DepRelOp::LeftSibling, vec![2, 0]),
            ("jumps", "over", DepRelOp::ImmediatelyRightChild, vec![4, 5]),
            ("jumps", "fox", DepRelOp::ImmediatelyLeftChild, vec![4, 3]),
            ("over", "dogs", DepRelOp::RightChild, vec![5, 6]),
            ("fox", "The", DepRelOp::LeftChild, vec![3, 0]),
            ("fox", "jumps", DepRelOp::ImmediatelyRightParent, vec![3, 4]),
            ("over", "jumps", DepRelOp::ImmediatelyLeftParent, vec![5, 4]),
            ("The", "fox", DepRelOp::RightParent, vec![0, 3]),
            ("dogs", "over", DepRelOp::LeftParent, vec![6, 5]),
        ];

        assert_eq!(cases.len(), DepRelOp::all().len());

        for (left_word, right_word, op, expected_ids) in cases {
            assert_eq!(DepRelOp::parse(op.as_str()).unwrap(), *op);
            let mut dm = DependencyMatcher::new(Arc::clone(&vocab));
            let id = dm
                .add(
                    "OP_TEST",
                    vec![vec![
                        DepPatternNode::anchor("l", TokenPattern::new().with_orth(*left_word)),
                        DepPatternNode::node(
                            "l",
                            *op,
                            "r",
                            TokenPattern::new().with_orth(*right_word),
                        ),
                    ]],
                )
                .unwrap();
            let matches = dm.call(&doc).unwrap();
            assert_eq!(
                matches,
                vec![DepMatch::new(id, expected_ids.clone())],
                "failed for operator {op} ({left_word} -> {right_word})"
            );
        }
    }

    #[test]
    fn validation_json_parsing_multi_branch_unparsed_span_callbacks_and_serialization() {
        let vocab = Arc::new(Vocab::new());

        // Strict validation error codes
        assert_eq!(
            parse_dep_pattern_from_json("[]", true).unwrap_err().code(),
            Some("E012")
        );
        assert_eq!(
            parse_dep_pattern_from_json(
                r#"[{"LEFT_ID": "a", "REL_OP": ">", "RIGHT_ID": "b", "RIGHT_ATTRS": {}}]"#,
                true
            )
            .unwrap_err()
            .code(),
            Some("E099")
        );
        assert_eq!(
            parse_dep_pattern_from_json(
                r#"[{"RIGHT_ID": "a", "RIGHT_ATTRS": {}}, {"RIGHT_ID": "b", "RIGHT_ATTRS": {}}]"#,
                true
            )
            .unwrap_err()
            .code(),
            Some("E100")
        );
        assert_eq!(
            parse_dep_pattern_from_json(
                r#"[{"RIGHT_ID": "a", "RIGHT_ATTRS": {}}, {"LEFT_ID": "missing", "REL_OP": ">", "RIGHT_ID": "b", "RIGHT_ATTRS": {}}]"#,
                true
            )
            .unwrap_err()
            .code(),
            Some("E101")
        );
        assert_eq!(
            parse_dep_pattern_from_json(
                r#"[{"RIGHT_ID": "a", "RIGHT_ATTRS": {}}, {"LEFT_ID": "a", "REL_OP": ">", "RIGHT_ID": "a", "RIGHT_ATTRS": {}}]"#,
                true
            )
            .unwrap_err()
            .code(),
            Some("E101")
        );
        assert_eq!(
            parse_dep_pattern_from_json(
                r#"[{"RIGHT_ID": "a", "RIGHT_ATTRS": {}}, {"LEFT_ID": "a", "REL_OP": "???", "RIGHT_ID": "b", "RIGHT_ATTRS": {}}]"#,
                true
            )
            .unwrap_err()
            .code(),
            Some("E1007")
        );
        // Non-1 / non-! quantifiers rejected with E1016
        for bad_op in ["?", "*", "+", "{2}", "{1,2}"] {
            let json = format!(
                r#"[{{"RIGHT_ID": "a", "RIGHT_ATTRS": {{"ORTH": "x", "OP": "{bad_op}"}}}}]"#
            );
            assert_eq!(
                parse_dep_pattern_from_json(&json, true).unwrap_err().code(),
                Some("E1016"),
                "expected E1016 for OP={bad_op}"
            );
        }
        // OP="1", "{1}", and "!" are accepted
        let ok_not = parse_dep_pattern_from_json(
            r#"[{"RIGHT_ID": "v", "RIGHT_ATTRS": {"ORTH": "jumps", "OP": "1"}}, {"LEFT_ID": "v", "REL_OP": ">", "RIGHT_ID": "not_over", "RIGHT_ATTRS": {"ORTH": "over", "OP": "!"}}]"#,
            true,
        )
        .unwrap();

        let doc = build_sample_parsed_doc(Arc::clone(&vocab));
        let mut dm = DependencyMatcher::with_validate(Arc::clone(&vocab), true);
        let not_id = dm.add("NOT_OVER", vec![ok_not]).unwrap();
        let not_matches = dm.call(&doc).unwrap();
        // jumps(4) has children fox(3) and over(5); only fox(3) satisfies !("over")
        assert_eq!(not_matches, vec![DepMatch::new(not_id, vec![4, 3])]);

        // Multi-branch pattern from JSON
        let multi = parse_dep_pattern_from_json(
            r#"[
                {"RIGHT_ID": "fox", "RIGHT_ATTRS": {"ORTH": "fox"}},
                {"LEFT_ID": "fox", "REL_OP": ">", "RIGHT_ID": "q", "RIGHT_ATTRS": {"ORTH": "quick", "DEP": "amod"}},
                {"LEFT_ID": "fox", "REL_OP": ">", "RIGHT_ID": "b", "RIGHT_ATTRS": {"ORTH": "brown"}}
            ]"#,
            true,
        )
        .unwrap();
        let mut dm2 = DependencyMatcher::with_validate(Arc::clone(&vocab), true);
        let multi_id = dm2.add("FOX_MODS", vec![multi]).unwrap();
        let multi_matches = dm2.call(&doc).unwrap();
        assert_eq!(multi_matches, vec![DepMatch::new(multi_id, vec![3, 1, 2])]);

        // call_span returns document-absolute token indices
        let sub_span = doc.slice(1, 5).unwrap();
        assert_eq!(
            dm2.call_span(sub_span).unwrap(),
            vec![DepMatch::new(multi_id, vec![3, 1, 2])]
        );

        // Unparsed doc: pattern with DEP triggers E155; pattern without DEP succeeds without error
        let unparsed = Doc::from_words(Arc::clone(&vocab), &["fox", "quick"], None).unwrap();
        assert_eq!(dm2.call(&unparsed).unwrap_err().code(), Some("E155"));
        let mut no_dep_dm = DependencyMatcher::new(Arc::clone(&vocab));
        no_dep_dm
            .add(
                "NO_DEP",
                vec![vec![
                    DepPatternNode::anchor("a", TokenPattern::new().with_orth("fox")),
                    DepPatternNode::node(
                        "a",
                        DepRelOp::Head,
                        "b",
                        TokenPattern::new().with_orth("quick"),
                    ),
                ]],
            )
            .unwrap();
        assert!(no_dep_dm.call(&unparsed).unwrap().is_empty());

        // Serialization round-trip
        let bytes = dm2.to_bytes().unwrap();
        let mut restored = DependencyMatcher::new(Arc::clone(&vocab));
        restored.from_bytes(&bytes).unwrap();
        assert_eq!(restored.call(&doc).unwrap(), multi_matches);

        // on_match callback guard + call_mut + serialization rejection + remove E175
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let cb: DepMatchCallback = Arc::new(move |_m, _d, _i, _ms| {
            hits_cb.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
        dm2.add_with_options(
            "CB_RULE",
            vec![vec![DepPatternNode::anchor(
                "v",
                TokenPattern::new().with_orth("jumps"),
            )]],
            Some(cb),
        )
        .unwrap();
        assert!(matches!(dm2.call(&doc), Err(SpacyError::InvalidInput(_))));
        assert!(matches!(
            dm2.to_bytes(),
            Err(SpacyError::Serialization { .. })
        ));
        let mut doc_mut = doc.clone();
        assert_eq!(dm2.call_mut(&mut doc_mut).unwrap().len(), 2);
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        assert_eq!(dm2.remove("UNKNOWN").unwrap_err().code(), Some("E175"));
        dm2.remove("CB_RULE").unwrap();

        // Multithreaded shared &self execution
        let shared = Arc::new(restored);
        let shared_doc = Arc::new(doc);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&shared);
            let d = Arc::clone(&shared_doc);
            handles.push(thread::spawn(move || m.call(&d).unwrap()));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), multi_matches);
        }
    }
}
