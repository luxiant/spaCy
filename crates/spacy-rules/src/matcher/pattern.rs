//! Strongly typed token pattern schema, JSON / [`ExtValue`] interchange, strict
//! registration validation, and single-token evaluation (`DQ-87`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use fancy_regex::Regex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use spacy_core::attrs::AttrId;
use spacy_core::tokens::{ExtValue, Token};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads};

use crate::matcher::levenshtein::levenshtein_compare;

// DD:DQ-3 — Isolate fancy_regex and serde_json completely behind crate-owned types and SpacyError.
// DD:DQ-87 — Provide strongly typed TokenPattern, PatternOp, AttrMatcher, ExtMatcher, JSON/ExtValue interchange, and strict validation.

/// Attribute category used for schema validation and token evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PatternAttrKind {
    String,
    EntIob,
    Number,
    Bool,
}

/// Opaque compiled regular expression wrapper isolating `fancy_regex::Regex` (`DQ-3`).
#[derive(Clone)]
pub struct CompiledRegex {
    pattern: String,
    regex: Arc<Regex>,
}

impl CompiledRegex {
    /// Compile a regular expression pattern string.
    ///
    /// Returns [`SpacyError::Domain`] (`E154`) if the regular expression is invalid.
    pub fn new(pattern: impl Into<String>) -> Result<Self> {
        let pattern = pattern.into();
        let regex = Regex::new(&pattern).map_err(|err| {
            SpacyError::domain(
                "E154",
                format!("Invalid regular expression '{pattern}' in token pattern: {err}"),
            )
        })?;
        Ok(Self {
            pattern,
            regex: Arc::new(regex),
        })
    }

    /// Return the original regular expression pattern string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    /// Check whether this regular expression matches anywhere inside `text` (`search` semantics).
    pub fn is_match(&self, text: &str) -> Result<bool> {
        self.regex.is_match(text).map_err(|err| {
            SpacyError::domain(
                "E154",
                format!(
                    "Regular expression '{}' failed during token pattern evaluation: {err}",
                    self.pattern
                ),
            )
        })
    }
}

impl fmt::Debug for CompiledRegex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CompiledRegex").field(&self.pattern).finish()
    }
}

impl PartialEq for CompiledRegex {
    fn eq(&self, other: &Self) -> bool {
        self.pattern == other.pattern
    }
}

impl Eq for CompiledRegex {}

impl Serialize for CompiledRegex {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.pattern)
    }
}

impl<'de> Deserialize<'de> for CompiledRegex {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let pattern = String::deserialize(deserializer)?;
        Self::new(pattern).map_err(serde::de::Error::custom)
    }
}

/// Token quantifier operator (`OP`) supported by [`TokenPattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PatternOp {
    /// Match the token specification exactly once (default).
    #[default]
    One,
    /// Match zero or one times (`?`).
    ZeroOrOne,
    /// Match zero or more times (`*`).
    ZeroOrMore,
    /// Match one or more times (`+`).
    OneOrMore,
    /// Match a single token that does NOT satisfy the specification (`!`).
    Not,
    /// Match exactly `n` consecutive tokens (`{n}`).
    Exact(usize),
    /// Match between `min` (default 0) and `max` (default unbounded) consecutive tokens (`{n,m}`, `{n,}`, `{,m}`).
    Range {
        /// Optional lower bound (inclusive).
        min: Option<usize>,
        /// Optional upper bound (inclusive).
        max: Option<usize>,
    },
}

impl PatternOp {
    /// Parse a spaCy quantifier string (`"+"`, `"*"`, `"?"`, `"!"`, `"1"`, `"{n}"`, `"{n,m}"`, `"{n,}"`, `"{,m}"`).
    ///
    /// When `strict_validate` is `true`, rejects `"1"` (matching `schemas.py`).
    /// Returns [`SpacyError::Domain`] (`E011`) on invalid syntax or `min > max`.
    pub fn parse(raw: &str, strict_validate: bool) -> Result<Self> {
        match raw {
            "+" => Ok(Self::OneOrMore),
            "*" => Ok(Self::ZeroOrMore),
            "?" => Ok(Self::ZeroOrOne),
            "!" => Ok(Self::Not),
            "1" if !strict_validate => Ok(Self::One),
            _ if raw.starts_with('{') && raw.ends_with('}') => {
                let inner = &raw[1..raw.len() - 1];
                if let Some((left, right)) = inner.split_once(',') {
                    if right.contains(',') {
                        return Err(invalid_op_error(raw));
                    }
                    let min = if left.is_empty() {
                        None
                    } else {
                        Some(parse_ascii_usize(left).ok_or_else(|| invalid_op_error(raw))?)
                    };
                    let max = if right.is_empty() {
                        None
                    } else {
                        Some(parse_ascii_usize(right).ok_or_else(|| invalid_op_error(raw))?)
                    };
                    let op = Self::Range { min, max };
                    op.validate()?;
                    Ok(op)
                } else {
                    let count = parse_ascii_usize(inner).ok_or_else(|| invalid_op_error(raw))?;
                    Ok(Self::Exact(count))
                }
            }
            _ => Err(invalid_op_error(raw)),
        }
    }

    /// Validate range bounds (`min <= max` and at least one bound present).
    pub fn validate(&self) -> Result<()> {
        if let Self::Range { min, max } = *self {
            if min.is_none() && max.is_none() {
                return Err(invalid_op_error("{,}"));
            }
            if let (Some(lo), Some(hi)) = (min, max)
                && lo > hi
            {
                return Err(invalid_op_error(&format!("{{{lo},{hi}}}")));
            }
        }
        Ok(())
    }

    /// Format this quantifier as its spaCy JSON `OP` string (`None` for default `One`).
    #[must_use]
    pub fn to_op_string(&self) -> Option<String> {
        match *self {
            Self::One => None,
            Self::ZeroOrOne => Some(String::from("?")),
            Self::ZeroOrMore => Some(String::from("*")),
            Self::OneOrMore => Some(String::from("+")),
            Self::Not => Some(String::from("!")),
            Self::Exact(n) => Some(format!("{{{n}}}")),
            Self::Range { min, max } => match (min, max) {
                (Some(lo), Some(hi)) => Some(format!("{{{lo},{hi}}}")),
                (Some(lo), None) => Some(format!("{{{lo},}}")),
                (None, Some(hi)) => Some(format!("{{,{hi}}}")),
                (None, None) => Some(String::from("{,}")),
            },
        }
    }
}

impl fmt::Display for PatternOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.to_op_string() {
            Some(s) => f.write_str(&s),
            None => f.write_str("1"),
        }
    }
}

fn parse_ascii_usize(text: &str) -> Option<usize> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<usize>().ok()
}

fn invalid_op_error(op: &str) -> SpacyError {
    SpacyError::domain(
        "E011",
        format!(
            "Unknown operator: '{op}'. Options: *, +, ?, !, {{n}}, {{n,m}}, {{n,}}, {{,m}} where n and m are non-negative integers and n <= m."
        ),
    )
}

/// Scalar literal used inside [`AttrMatcher`] comparisons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PatternScalar {
    /// UTF-8 string value.
    String(String),
    /// Signed 64-bit integer value.
    Int(i64),
    /// 64-bit floating-point value.
    Float(f64),
    /// Boolean value.
    Bool(bool),
}

impl PatternScalar {
    /// Convert this scalar into a neutral [`ExtValue`].
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        match self {
            Self::String(s) => ExtValue::String(s.clone()),
            Self::Int(n) => ExtValue::Int(*n),
            Self::Float(f) => ExtValue::Float(*f),
            Self::Bool(b) => ExtValue::Bool(*b),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Int(n) => Some(n as f64),
            Self::Float(f) => Some(f),
            Self::String(_) | Self::Bool(_) => None,
        }
    }
}

impl From<&str> for PatternScalar {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

impl From<String> for PatternScalar {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<i64> for PatternScalar {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<usize> for PatternScalar {
    fn from(value: usize) -> Self {
        Self::Int(value as i64)
    }
}

impl From<f64> for PatternScalar {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<bool> for PatternScalar {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

/// Numeric comparison operator used inside [`AttrMatcher::Compare`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompareOp {
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

impl CompareOp {
    /// Return the canonical spaCy symbol string for this operator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    /// Evaluate `lhs <op> rhs`.
    #[must_use]
    pub fn eval(self, lhs: f64, rhs: f64) -> bool {
        match self {
            Self::Eq => (lhs - rhs).abs() == 0.0,
            Self::Ne => (lhs - rhs).abs() != 0.0,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
        }
    }
}

/// Strongly typed attribute predicate applied to a single token attribute (`DQ-87`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AttrMatcher {
    /// Exact scalar equality.
    Exact(PatternScalar),
    /// Membership in a set of candidate scalars (`IN`).
    In(Vec<PatternScalar>),
    /// Non-membership in a set of candidate scalars (`NOT_IN`).
    NotIn(Vec<PatternScalar>),
    /// Token value set is a subset of candidate values (`IS_SUBSET`).
    IsSubset(Vec<PatternScalar>),
    /// Token value set is a superset of candidate values (`IS_SUPERSET`).
    IsSuperset(Vec<PatternScalar>),
    /// Token value set shares at least one element with candidate values (`INTERSECTS`).
    Intersects(Vec<PatternScalar>),
    /// Regular expression substring match (`REGEX`).
    Regex(CompiledRegex),
    /// Nested regular expression membership (`{"REGEX": {"IN": [...]}}`).
    RegexIn(Vec<CompiledRegex>),
    /// Nested regular expression exclusion (`{"REGEX": {"NOT_IN": [...]}}`).
    RegexNotIn(Vec<CompiledRegex>),
    /// Fuzzy Levenshtein string match (`FUZZY` uses `max_dist = -1`, `FUZZY1..9` use `1..=9`).
    Fuzzy {
        /// Pattern string to compare against.
        pattern: String,
        /// Maximum edit distance (`-1` for spaCy default threshold).
        max_dist: i32,
    },
    /// Nested fuzzy membership (`{"FUZZY*": {"IN": [...]}}`).
    FuzzyIn {
        /// Candidate pattern strings.
        patterns: Vec<String>,
        /// Maximum edit distance (`-1` for spaCy default threshold).
        max_dist: i32,
    },
    /// Nested fuzzy exclusion (`{"FUZZY*": {"NOT_IN": [...]}}`).
    FuzzyNotIn {
        /// Excluded pattern strings.
        patterns: Vec<String>,
        /// Maximum edit distance (`-1` for spaCy default threshold).
        max_dist: i32,
    },
    /// Numeric ordering comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`).
    Compare {
        /// Comparison operator.
        op: CompareOp,
        /// Target numeric value.
        value: f64,
    },
    /// Logical conjunction (AND) of multiple predicates on the same attribute.
    All(Vec<AttrMatcher>),
}

impl AttrMatcher {
    /// Construct a [`Self::Regex`] predicate from a pattern string.
    pub fn regex(pattern: impl Into<String>) -> Result<Self> {
        Ok(Self::Regex(CompiledRegex::new(pattern)?))
    }

    /// Construct a [`Self::Fuzzy`] predicate using spaCy's default edit threshold (`max_dist = -1`).
    #[must_use]
    pub fn fuzzy(pattern: impl Into<String>) -> Self {
        Self::Fuzzy {
            pattern: pattern.into(),
            max_dist: -1,
        }
    }

    /// Construct a [`Self::Fuzzy`] predicate with an explicit `max_dist`.
    #[must_use]
    pub fn fuzzy_with_dist(pattern: impl Into<String>, max_dist: i32) -> Self {
        Self::Fuzzy {
            pattern: pattern.into(),
            max_dist,
        }
    }

    /// Convert this attribute matcher into a neutral [`ExtValue`] representation.
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        match self {
            Self::Exact(s) => s.to_ext_value(),
            Self::In(vals) => single_op_map("IN", scalars_to_ext_array(vals)),
            Self::NotIn(vals) => single_op_map("NOT_IN", scalars_to_ext_array(vals)),
            Self::IsSubset(vals) => single_op_map("IS_SUBSET", scalars_to_ext_array(vals)),
            Self::IsSuperset(vals) => single_op_map("IS_SUPERSET", scalars_to_ext_array(vals)),
            Self::Intersects(vals) => single_op_map("INTERSECTS", scalars_to_ext_array(vals)),
            Self::Regex(re) => single_op_map("REGEX", ExtValue::String(re.as_str().to_string())),
            Self::RegexIn(res) => single_op_map(
                "REGEX",
                single_op_map(
                    "IN",
                    ExtValue::Array(
                        res.iter()
                            .map(|r| ExtValue::String(r.as_str().to_string()))
                            .collect(),
                    ),
                ),
            ),
            Self::RegexNotIn(res) => single_op_map(
                "REGEX",
                single_op_map(
                    "NOT_IN",
                    ExtValue::Array(
                        res.iter()
                            .map(|r| ExtValue::String(r.as_str().to_string()))
                            .collect(),
                    ),
                ),
            ),
            Self::Fuzzy { pattern, max_dist } => {
                single_op_map(&fuzzy_op_name(*max_dist), ExtValue::String(pattern.clone()))
            }
            Self::FuzzyIn { patterns, max_dist } => single_op_map(
                &fuzzy_op_name(*max_dist),
                single_op_map(
                    "IN",
                    ExtValue::Array(
                        patterns
                            .iter()
                            .map(|s| ExtValue::String(s.clone()))
                            .collect(),
                    ),
                ),
            ),
            Self::FuzzyNotIn { patterns, max_dist } => single_op_map(
                &fuzzy_op_name(*max_dist),
                single_op_map(
                    "NOT_IN",
                    ExtValue::Array(
                        patterns
                            .iter()
                            .map(|s| ExtValue::String(s.clone()))
                            .collect(),
                    ),
                ),
            ),
            Self::Compare { op, value } => single_op_map(op.as_str(), number_to_ext_value(*value)),
            Self::All(items) => {
                let mut merged = BTreeMap::new();
                for item in items {
                    if let ExtValue::Map(m) = item.to_ext_value() {
                        for (k, v) in m {
                            merged.insert(k, v);
                        }
                    }
                }
                ExtValue::Map(merged)
            }
        }
    }
}

fn fuzzy_op_name(max_dist: i32) -> String {
    if (1..=9).contains(&max_dist) {
        format!("FUZZY{max_dist}")
    } else {
        String::from("FUZZY")
    }
}

fn single_op_map(key: &str, value: ExtValue) -> ExtValue {
    let mut map = BTreeMap::new();
    map.insert(key.to_string(), value);
    ExtValue::Map(map)
}

fn scalars_to_ext_array(vals: &[PatternScalar]) -> ExtValue {
    ExtValue::Array(vals.iter().map(PatternScalar::to_ext_value).collect())
}

fn number_to_ext_value(v: f64) -> ExtValue {
    if v.fract() == 0.0 && v >= i64::MIN as f64 && v <= i64::MAX as f64 {
        ExtValue::Int(v as i64)
    } else {
        ExtValue::Float(v)
    }
}

/// Predicate matching a custom token extension attribute (`token._.name`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExtMatcher {
    /// Exact equality against any neutral [`ExtValue`].
    Exact(ExtValue),
    /// Structured predicate operator ([`AttrMatcher`]) evaluated against the extension value.
    Match(AttrMatcher),
}

impl ExtMatcher {
    /// Convert this extension matcher into a neutral [`ExtValue`].
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        match self {
            Self::Exact(v) => v.clone(),
            Self::Match(m) => m.to_ext_value(),
        }
    }
}

/// Strongly typed single-token pattern specification (`DQ-87`).
///
/// An empty [`TokenPattern`] (`attrs` and `extensions` both empty) acts as a wildcard
/// matching any token (`{}`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenPattern {
    /// Standard token attribute predicates keyed by [`AttrId`].
    pub attrs: BTreeMap<AttrId, AttrMatcher>,
    /// Custom user extension predicates keyed by extension attribute name (`_`).
    pub extensions: BTreeMap<String, ExtMatcher>,
    /// Quantifier operator (`OP`).
    pub op: PatternOp,
}

#[derive(Serialize, Deserialize)]
struct TokenPatternSerde {
    attrs: BTreeMap<u64, AttrMatcher>,
    extensions: BTreeMap<String, ExtMatcher>,
    op: PatternOp,
}

impl Serialize for TokenPattern {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let attrs = self
            .attrs
            .iter()
            .map(|(k, v)| (k.as_u64(), v.clone()))
            .collect();
        let helper = TokenPatternSerde {
            attrs,
            extensions: self.extensions.clone(),
            op: self.op,
        };
        helper.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TokenPattern {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let helper = TokenPatternSerde::deserialize(deserializer)?;
        let mut attrs = BTreeMap::new();
        for (raw_id, matcher) in helper.attrs {
            let attr_id = AttrId::from_u64(raw_id).ok_or_else(|| {
                serde::de::Error::custom(format!("unknown AttrId {raw_id} in TokenPattern"))
            })?;
            attrs.insert(attr_id, matcher);
        }
        Ok(Self {
            attrs,
            extensions: helper.extensions,
            op: helper.op,
        })
    }
}

impl TokenPattern {
    /// Create a wildcard token pattern (`{}`) with default quantifier [`PatternOp::One`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the quantifier operator (`OP`).
    #[must_use]
    pub const fn with_op(mut self, op: PatternOp) -> Self {
        self.op = op;
        self
    }

    /// Add or overwrite an attribute matcher for `attr`.
    #[must_use]
    pub fn with_attr(mut self, attr: AttrId, matcher: AttrMatcher) -> Self {
        self.attrs.insert(attr, matcher);
        self
    }

    /// Match verbatim token text (`ORTH` / `TEXT`).
    #[must_use]
    pub fn with_text(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Orth,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match verbatim token text (`ORTH`).
    #[must_use]
    pub fn with_orth(self, value: impl Into<String>) -> Self {
        self.with_text(value)
    }

    /// Match lowercase token form (`LOWER`).
    #[must_use]
    pub fn with_lower(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Lower,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match token lemma (`LEMMA`).
    #[must_use]
    pub fn with_lemma(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Lemma,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match coarse Universal POS tag (`POS`).
    #[must_use]
    pub fn with_pos(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Pos,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match fine-grained POS tag (`TAG`).
    #[must_use]
    pub fn with_tag(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Tag,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match syntactic dependency label (`DEP`).
    #[must_use]
    pub fn with_dep(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Dep,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match morphological feature string (`MORPH`).
    #[must_use]
    pub fn with_morph(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Morph,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match named entity type (`ENT_TYPE`).
    #[must_use]
    pub fn with_ent_type(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::EntType,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match named entity IOB string (`""`, `"I"`, `"O"`, `"B"`).
    #[must_use]
    pub fn with_ent_iob(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::EntIob,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match normalized form (`NORM`).
    #[must_use]
    pub fn with_norm(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Norm,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match orthographic shape (`SHAPE`).
    #[must_use]
    pub fn with_shape(self, value: impl Into<String>) -> Self {
        self.with_attr(
            AttrId::Shape,
            AttrMatcher::Exact(PatternScalar::from(value.into())),
        )
    }

    /// Match exact token character length (`LENGTH`).
    #[must_use]
    pub fn with_length(self, length: usize) -> Self {
        self.with_attr(
            AttrId::Length,
            AttrMatcher::Exact(PatternScalar::Int(length as i64)),
        )
    }

    /// Match a boolean token attribute (`IS_*`, `LIKE_*`, `SPACY`, `SENT_START`).
    #[must_use]
    pub fn with_bool_attr(self, attr: AttrId, value: bool) -> Self {
        self.with_attr(attr, AttrMatcher::Exact(PatternScalar::Bool(value)))
    }

    /// Add or overwrite a custom token extension predicate (`_`).
    #[must_use]
    pub fn with_extension(mut self, name: impl Into<String>, matcher: ExtMatcher) -> Self {
        self.extensions.insert(name.into(), matcher);
        self
    }

    /// Return `true` if this pattern constrains neither standard attributes nor extensions (`{}`).
    #[must_use]
    pub fn is_any_token(&self) -> bool {
        self.attrs.is_empty() && self.extensions.is_empty()
    }

    /// Collect all standard [`AttrId`] keys referenced by this token pattern.
    #[must_use]
    pub fn referenced_attrs(&self) -> BTreeSet<AttrId> {
        self.attrs.keys().copied().collect()
    }

    /// Validate this token pattern against spaCy's schema rules.
    ///
    /// When `strict_validate` is `true`, enforces upstream `schemas.py` rules (rejecting
    /// `PREFIX`/`SUFFIX` with `E152` and non-exact `ENT_IOB` matchers with `E153`).
    pub fn validate(&self, strict_validate: bool) -> Result<()> {
        self.op.validate()?;
        for (&attr, matcher) in &self.attrs {
            let kind = pattern_attr_kind(attr, strict_validate).ok_or_else(|| {
                SpacyError::domain(
                    "E152",
                    format!(
                        "The attribute '{}' is not supported for token patterns.",
                        attr.as_str()
                    ),
                )
            })?;
            validate_attr_matcher(attr, kind, matcher, strict_validate)?;
        }
        for (name, ext) in &self.extensions {
            if name.is_empty() {
                return Err(SpacyError::domain(
                    "E152",
                    "Extension attribute name inside '_' token pattern cannot be empty.",
                ));
            }
            if let ExtMatcher::Match(m) = ext {
                validate_extension_matcher(m)?;
            }
        }
        Ok(())
    }

    /// Evaluate all attribute and extension predicates on `token` (ignoring `self.op`).
    pub fn matches_token(&self, token: Token<'_>) -> Result<bool> {
        for (&attr, matcher) in &self.attrs {
            if !eval_attr_matcher(token, attr, matcher)? {
                return Ok(false);
            }
        }
        for (ext_name, ext_matcher) in &self.extensions {
            let actual = token.ext().get(ext_name)?;
            if !eval_ext_matcher(&actual, ext_matcher)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Classify whether `attr` is allowed in token patterns under `strict_validate`.
pub(crate) const fn pattern_attr_kind(
    attr: AttrId,
    strict_validate: bool,
) -> Option<PatternAttrKind> {
    match attr {
        AttrId::Orth
        | AttrId::Lower
        | AttrId::Pos
        | AttrId::Tag
        | AttrId::Morph
        | AttrId::Dep
        | AttrId::Lemma
        | AttrId::Shape
        | AttrId::EntType
        | AttrId::EntId
        | AttrId::EntKbId
        | AttrId::Norm => Some(PatternAttrKind::String),
        AttrId::Prefix | AttrId::Suffix => {
            if strict_validate {
                None
            } else {
                Some(PatternAttrKind::String)
            }
        }
        AttrId::EntIob => Some(PatternAttrKind::EntIob),
        AttrId::Length => Some(PatternAttrKind::Number),
        AttrId::Spacy
        | AttrId::IsAlpha
        | AttrId::IsAscii
        | AttrId::IsDigit
        | AttrId::IsLower
        | AttrId::IsUpper
        | AttrId::IsTitle
        | AttrId::IsPunct
        | AttrId::IsSpace
        | AttrId::IsBracket
        | AttrId::IsQuote
        | AttrId::IsLeftPunct
        | AttrId::IsRightPunct
        | AttrId::IsCurrency
        | AttrId::IsStop
        | AttrId::SentStart
        | AttrId::LikeNum
        | AttrId::LikeUrl
        | AttrId::LikeEmail => Some(PatternAttrKind::Bool),
        _ => None,
    }
}

fn validate_attr_matcher(
    attr: AttrId,
    kind: PatternAttrKind,
    matcher: &AttrMatcher,
    strict_validate: bool,
) -> Result<()> {
    match kind {
        PatternAttrKind::String => match matcher {
            AttrMatcher::Exact(PatternScalar::String(_)) => Ok(()),
            AttrMatcher::In(vals)
            | AttrMatcher::NotIn(vals)
            | AttrMatcher::IsSubset(vals)
            | AttrMatcher::IsSuperset(vals)
            | AttrMatcher::Intersects(vals) => {
                for v in vals {
                    if !matches!(v, PatternScalar::String(_)) {
                        return Err(type_mismatch_error(attr, "string list"));
                    }
                }
                Ok(())
            }
            AttrMatcher::Regex(_) | AttrMatcher::RegexIn(_) | AttrMatcher::RegexNotIn(_) => Ok(()),
            AttrMatcher::Fuzzy { max_dist, .. }
            | AttrMatcher::FuzzyIn { max_dist, .. }
            | AttrMatcher::FuzzyNotIn { max_dist, .. } => validate_fuzzy_dist(*max_dist),
            AttrMatcher::All(items) => {
                if items.is_empty() {
                    return Err(SpacyError::domain(
                        "E154",
                        format!(
                            "Empty composite operator list for attribute '{}'.",
                            attr.as_str()
                        ),
                    ));
                }
                for item in items {
                    validate_attr_matcher(attr, kind, item, strict_validate)?;
                }
                Ok(())
            }
            _ => Err(type_mismatch_error(attr, "string or string operator")),
        },
        PatternAttrKind::EntIob => match matcher {
            AttrMatcher::Exact(PatternScalar::String(s)) => {
                if matches!(s.as_str(), "" | "I" | "O" | "B") {
                    Ok(())
                } else {
                    Err(SpacyError::domain(
                        "E153",
                        format!(
                            "Invalid ENT_IOB value '{s}'. Expected one of '', 'I', 'O', 'B', or 0..=3."
                        ),
                    ))
                }
            }
            AttrMatcher::Exact(PatternScalar::Int(code)) => {
                if (0..=3).contains(code) {
                    Ok(())
                } else {
                    Err(SpacyError::domain(
                        "E153",
                        format!("Invalid ENT_IOB integer code {code}. Expected 0, 1, 2, or 3."),
                    ))
                }
            }
            other if !strict_validate => {
                validate_attr_matcher(attr, PatternAttrKind::String, other, false)
            }
            _ => Err(SpacyError::domain(
                "E153",
                "ENT_IOB only accepts exact values '', 'I', 'O', 'B', or 0..=3 when validate=true.",
            )),
        },
        PatternAttrKind::Number => match matcher {
            AttrMatcher::Exact(PatternScalar::Int(_) | PatternScalar::Float(_)) => Ok(()),
            AttrMatcher::Compare { value, .. } => {
                if value.is_finite() {
                    Ok(())
                } else {
                    Err(type_mismatch_error(attr, "finite number"))
                }
            }
            AttrMatcher::In(vals)
            | AttrMatcher::NotIn(vals)
            | AttrMatcher::IsSubset(vals)
            | AttrMatcher::IsSuperset(vals)
            | AttrMatcher::Intersects(vals) => {
                for v in vals {
                    if !matches!(v, PatternScalar::Int(_) | PatternScalar::Float(_)) {
                        return Err(type_mismatch_error(attr, "numeric list"));
                    }
                }
                Ok(())
            }
            AttrMatcher::All(items) => {
                if items.is_empty() {
                    return Err(SpacyError::domain(
                        "E154",
                        format!(
                            "Empty composite operator list for attribute '{}'.",
                            attr.as_str()
                        ),
                    ));
                }
                for item in items {
                    validate_attr_matcher(attr, kind, item, strict_validate)?;
                }
                Ok(())
            }
            _ => Err(type_mismatch_error(attr, "number or numeric operator")),
        },
        PatternAttrKind::Bool => match matcher {
            AttrMatcher::Exact(PatternScalar::Bool(_)) => Ok(()),
            _ => Err(type_mismatch_error(attr, "bool")),
        },
    }
}

fn validate_extension_matcher(matcher: &AttrMatcher) -> Result<()> {
    match matcher {
        AttrMatcher::Fuzzy { max_dist, .. }
        | AttrMatcher::FuzzyIn { max_dist, .. }
        | AttrMatcher::FuzzyNotIn { max_dist, .. } => validate_fuzzy_dist(*max_dist),
        AttrMatcher::Compare { value, .. } => {
            if value.is_finite() {
                Ok(())
            } else {
                Err(SpacyError::domain(
                    "E153",
                    "Non-finite floating-point value is not supported in token pattern comparison.",
                ))
            }
        }
        AttrMatcher::All(items) => {
            if items.is_empty() {
                return Err(SpacyError::domain(
                    "E154",
                    "Empty composite operator list in extension token pattern.",
                ));
            }
            for item in items {
                validate_extension_matcher(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_fuzzy_dist(max_dist: i32) -> Result<()> {
    if max_dist < -1 {
        return Err(SpacyError::domain(
            "E154",
            format!(
                "Invalid fuzzy edit distance {max_dist}: expected -1 or a non-negative integer."
            ),
        ));
    }
    Ok(())
}

fn type_mismatch_error(attr: AttrId, expected: &str) -> SpacyError {
    SpacyError::domain(
        "E153",
        format!(
            "The value type for attribute '{}' is not supported for token patterns (expected {expected}).",
            attr.as_str()
        ),
    )
}

fn is_uniform_ascii_case(key: &str) -> bool {
    let has_lower = key.bytes().any(|b| b.is_ascii_lowercase());
    let has_upper = key.bytes().any(|b| b.is_ascii_uppercase());
    !(has_lower && has_upper)
}

fn resolve_pattern_attr_key(raw_key: &str, validate: bool) -> Result<Option<AttrId>> {
    if validate && !is_uniform_ascii_case(raw_key) {
        return Err(SpacyError::domain(
            "E152",
            format!(
                "The attribute '{raw_key}' has mixed casing and is not supported when validate=true."
            ),
        ));
    }
    let upper = raw_key.to_ascii_uppercase();
    if upper == "OP" || upper == "_" {
        return Ok(None);
    }
    let normalized = match upper.as_str() {
        "TEXT" => "ORTH",
        "IS_SENT_START" => "SENT_START",
        other => other,
    };
    let Some(attr) = AttrId::from_name(normalized) else {
        return Err(SpacyError::domain(
            "E152",
            format!("The attribute '{raw_key}' is not supported for token patterns."),
        ));
    };
    if pattern_attr_kind(attr, validate).is_none() {
        return Err(SpacyError::domain(
            "E152",
            format!("The attribute '{raw_key}' is not supported for token patterns."),
        ));
    }
    Ok(Some(attr))
}

/// Parse a single [`TokenPattern`] from a neutral [`ExtValue::Map`].
pub fn parse_token_pattern_from_ext_value(
    value: &ExtValue,
    validate: bool,
) -> Result<TokenPattern> {
    let ExtValue::Map(map) = value else {
        return Err(SpacyError::domain(
            "E154",
            "Each token specification in a pattern must be a JSON object/map.",
        ));
    };

    let mut pattern = TokenPattern::new();

    for (raw_key, raw_val) in map {
        if matches!(raw_val, ExtValue::Null) {
            return Err(SpacyError::domain(
                "E153",
                format!("None / null is not allowed for token pattern key '{raw_key}'."),
            ));
        }

        if raw_key == "_" {
            let ExtValue::Map(ext_map) = raw_val else {
                return Err(SpacyError::domain(
                    "E154",
                    "The '_' extension pattern value must be a JSON object/map.",
                ));
            };
            for (ext_name, ext_val) in ext_map {
                if matches!(ext_val, ExtValue::Null) {
                    return Err(SpacyError::domain(
                        "E153",
                        format!("None / null is not allowed for extension key '{ext_name}'."),
                    ));
                }
                let ext_matcher = parse_ext_matcher(ext_val, validate)?;
                pattern.extensions.insert(ext_name.clone(), ext_matcher);
            }
            continue;
        }

        if raw_key.eq_ignore_ascii_case("OP") {
            if validate && !is_uniform_ascii_case(raw_key) {
                return Err(SpacyError::domain(
                    "E152",
                    format!(
                        "The attribute '{raw_key}' has mixed casing and is not supported when validate=true."
                    ),
                ));
            }
            let ExtValue::String(op_str) = raw_val else {
                return Err(SpacyError::domain(
                    "E011",
                    "The 'OP' quantifier value must be a string.",
                ));
            };
            pattern.op = PatternOp::parse(op_str, validate)?;
            continue;
        }

        let Some(attr) = resolve_pattern_attr_key(raw_key, validate)? else {
            continue;
        };
        let Some(kind) = pattern_attr_kind(attr, validate) else {
            return Err(SpacyError::domain(
                "E152",
                format!("The attribute '{raw_key}' is not supported for token patterns."),
            ));
        };

        let matcher = parse_attr_matcher(attr, kind, raw_val, validate)?;
        pattern.attrs.insert(attr, matcher);
    }

    pattern.validate(validate)?;
    Ok(pattern)
}

/// Parse a sequence of [`TokenPattern`]s from a neutral [`ExtValue::Array`].
///
/// Rejects empty arrays with `E012` and non-arrays with `E154`.
pub fn parse_token_patterns_from_ext_value(
    value: &ExtValue,
    validate: bool,
) -> Result<Vec<TokenPattern>> {
    let ExtValue::Array(items) = value else {
        return Err(SpacyError::domain(
            "E154",
            "A token pattern must be a JSON array of token specification objects.",
        ));
    };
    if items.is_empty() {
        return Err(SpacyError::domain(
            "E012",
            "Cannot parse or add pattern for zero tokens.",
        ));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_token_pattern_from_ext_value(item, validate)?);
    }
    Ok(out)
}

/// Parse a single [`TokenPattern`] from a JSON object string.
pub fn parse_token_pattern_from_json(json: &str, validate: bool) -> Result<TokenPattern> {
    let val: ExtValue = json_loads(json).map_err(|err| {
        SpacyError::domain("E154", format!("Failed to parse token pattern JSON: {err}"))
    })?;
    parse_token_pattern_from_ext_value(&val, validate)
}

/// Parse a sequence of [`TokenPattern`]s from a JSON array string.
pub fn parse_token_patterns_from_json(json: &str, validate: bool) -> Result<Vec<TokenPattern>> {
    let val: ExtValue = json_loads(json).map_err(|err| {
        SpacyError::domain(
            "E154",
            format!("Failed to parse token patterns JSON: {err}"),
        )
    })?;
    parse_token_patterns_from_ext_value(&val, validate)
}

/// Convert a [`TokenPattern`] into a deterministic spaCy-compatible [`ExtValue::Map`].
#[must_use]
pub fn token_pattern_to_ext_value(pattern: &TokenPattern) -> ExtValue {
    let mut map = BTreeMap::new();
    for (&attr, matcher) in &pattern.attrs {
        map.insert(attr.as_str().to_string(), matcher.to_ext_value());
    }
    if !pattern.extensions.is_empty() {
        let mut ext_map = BTreeMap::new();
        for (name, matcher) in &pattern.extensions {
            ext_map.insert(name.clone(), matcher.to_ext_value());
        }
        map.insert(String::from("_"), ExtValue::Map(ext_map));
    }
    if let Some(op_str) = pattern.op.to_op_string() {
        map.insert(String::from("OP"), ExtValue::String(op_str));
    }
    ExtValue::Map(map)
}

/// Convert a slice of [`TokenPattern`]s into a neutral [`ExtValue::Array`].
#[must_use]
pub fn token_patterns_to_ext_value(patterns: &[TokenPattern]) -> ExtValue {
    ExtValue::Array(patterns.iter().map(token_pattern_to_ext_value).collect())
}

/// Serialize a slice of [`TokenPattern`]s to a deterministic JSON string.
pub fn token_patterns_to_json(patterns: &[TokenPattern]) -> Result<String> {
    json_dumps(&token_patterns_to_ext_value(patterns))
}

fn parse_ext_matcher(value: &ExtValue, validate: bool) -> Result<ExtMatcher> {
    if let ExtValue::Map(op_map) = value {
        let matcher = parse_operator_dict(None, None, op_map, validate)?;
        Ok(ExtMatcher::Match(matcher))
    } else {
        Ok(ExtMatcher::Exact(value.clone()))
    }
}

fn parse_attr_matcher(
    attr: AttrId,
    kind: PatternAttrKind,
    value: &ExtValue,
    validate: bool,
) -> Result<AttrMatcher> {
    match value {
        ExtValue::String(s) => Ok(AttrMatcher::Exact(PatternScalar::String(s.clone()))),
        ExtValue::Int(n) => Ok(AttrMatcher::Exact(PatternScalar::Int(*n))),
        ExtValue::Float(f) => Ok(AttrMatcher::Exact(PatternScalar::Float(*f))),
        ExtValue::Bool(b) => Ok(AttrMatcher::Exact(PatternScalar::Bool(*b))),
        ExtValue::Map(op_map) => {
            if kind == PatternAttrKind::EntIob && validate {
                return Err(SpacyError::domain(
                    "E153",
                    "ENT_IOB does not accept operator dictionaries when validate=true.",
                ));
            }
            if kind == PatternAttrKind::Bool {
                return Err(type_mismatch_error(attr, "bool"));
            }
            parse_operator_dict(Some(attr), Some(kind), op_map, validate)
        }
        ExtValue::Null | ExtValue::Bytes(_) | ExtValue::Array(_) => {
            Err(type_mismatch_error(attr, "scalar or operator dictionary"))
        }
    }
}

fn parse_operator_dict(
    attr: Option<AttrId>,
    kind: Option<PatternAttrKind>,
    op_map: &BTreeMap<String, ExtValue>,
    validate: bool,
) -> Result<AttrMatcher> {
    if op_map.is_empty() {
        return Err(SpacyError::domain(
            "E154",
            "Operator dictionary in token pattern cannot be empty.",
        ));
    }

    let mut parsed = Vec::with_capacity(op_map.len());
    for (raw_op, val) in op_map {
        if matches!(val, ExtValue::Null) {
            return Err(SpacyError::domain(
                "E153",
                format!("None / null is not allowed for operator '{raw_op}'."),
            ));
        }
        if validate && !is_uniform_ascii_case(raw_op) {
            return Err(SpacyError::domain(
                "E126",
                format!(
                    "Unexpected matcher predicate '{raw_op}': mixed casing is not allowed when validate=true."
                ),
            ));
        }
        let op_upper = raw_op.to_ascii_uppercase();
        let matcher = match op_upper.as_str() {
            "IN" => AttrMatcher::In(parse_scalar_list(val, kind, attr)?),
            "NOT_IN" => AttrMatcher::NotIn(parse_scalar_list(val, kind, attr)?),
            "IS_SUBSET" => AttrMatcher::IsSubset(parse_scalar_list(val, kind, attr)?),
            "IS_SUPERSET" => AttrMatcher::IsSuperset(parse_scalar_list(val, kind, attr)?),
            "INTERSECTS" => AttrMatcher::Intersects(parse_scalar_list(val, kind, attr)?),
            "REGEX" => parse_regex_op_value(val, validate)?,
            "==" => AttrMatcher::Compare {
                op: CompareOp::Eq,
                value: parse_numeric_value(val, attr)?,
            },
            "!=" => AttrMatcher::Compare {
                op: CompareOp::Ne,
                value: parse_numeric_value(val, attr)?,
            },
            "<" => AttrMatcher::Compare {
                op: CompareOp::Lt,
                value: parse_numeric_value(val, attr)?,
            },
            "<=" => AttrMatcher::Compare {
                op: CompareOp::Le,
                value: parse_numeric_value(val, attr)?,
            },
            ">" => AttrMatcher::Compare {
                op: CompareOp::Gt,
                value: parse_numeric_value(val, attr)?,
            },
            ">=" => AttrMatcher::Compare {
                op: CompareOp::Ge,
                value: parse_numeric_value(val, attr)?,
            },
            other => {
                if let Some(max_dist) = parse_fuzzy_op_key(other) {
                    parse_fuzzy_op_value(val, max_dist, validate)?
                } else {
                    return Err(SpacyError::domain(
                        "E126",
                        format!("Unexpected matcher predicate: '{raw_op}'."),
                    ));
                }
            }
        };
        parsed.push(matcher);
    }

    if parsed.len() == 1 {
        // INVARIANT: `parsed.len() == 1` guarantees `pop()` returns `Some`.
        Ok(parsed.pop().expect("single parsed operator"))
    } else {
        Ok(AttrMatcher::All(parsed))
    }
}

fn parse_fuzzy_op_key(op_upper: &str) -> Option<i32> {
    let suffix = op_upper.strip_prefix("FUZZY")?;
    if suffix.is_empty() {
        return Some(-1);
    }
    if suffix.len() == 1 {
        let byte = suffix.as_bytes()[0];
        if (b'1'..=b'9').contains(&byte) {
            return Some(i32::from(byte - b'0'));
        }
    }
    None
}

fn parse_regex_op_value(val: &ExtValue, validate: bool) -> Result<AttrMatcher> {
    match val {
        ExtValue::String(s) => Ok(AttrMatcher::Regex(CompiledRegex::new(s.as_str())?)),
        ExtValue::Map(nested) => {
            if nested.is_empty() {
                return Err(SpacyError::domain(
                    "E154",
                    "Nested REGEX operator dictionary cannot be empty.",
                ));
            }
            let mut items = Vec::with_capacity(nested.len());
            for (k, v) in nested {
                if validate && !is_uniform_ascii_case(k) {
                    return Err(SpacyError::domain(
                        "E126",
                        format!("Unexpected nested REGEX predicate '{k}' with mixed casing."),
                    ));
                }
                let strs = parse_string_list(v)?;
                let mut compiled = Vec::with_capacity(strs.len());
                for s in strs {
                    compiled.push(CompiledRegex::new(s)?);
                }
                match k.to_ascii_uppercase().as_str() {
                    "IN" => items.push(AttrMatcher::RegexIn(compiled)),
                    "NOT_IN" => items.push(AttrMatcher::RegexNotIn(compiled)),
                    _ => {
                        return Err(SpacyError::domain(
                            "E126",
                            format!(
                                "Unexpected nested REGEX predicate: '{k}' (expected IN or NOT_IN)."
                            ),
                        ));
                    }
                }
            }
            if items.len() == 1 {
                // INVARIANT: `items.len() == 1` guarantees `pop()` returns `Some`.
                Ok(items.pop().expect("single nested regex predicate"))
            } else {
                Ok(AttrMatcher::All(items))
            }
        }
        _ => Err(SpacyError::domain(
            "E153",
            "REGEX operator expects a string or nested IN/NOT_IN dictionary.",
        )),
    }
}

fn parse_fuzzy_op_value(val: &ExtValue, max_dist: i32, validate: bool) -> Result<AttrMatcher> {
    match val {
        ExtValue::String(s) => Ok(AttrMatcher::Fuzzy {
            pattern: s.clone(),
            max_dist,
        }),
        ExtValue::Map(nested) => {
            if nested.is_empty() {
                return Err(SpacyError::domain(
                    "E154",
                    "Nested FUZZY operator dictionary cannot be empty.",
                ));
            }
            let mut items = Vec::with_capacity(nested.len());
            for (k, v) in nested {
                if validate && !is_uniform_ascii_case(k) {
                    return Err(SpacyError::domain(
                        "E126",
                        format!("Unexpected nested FUZZY predicate '{k}' with mixed casing."),
                    ));
                }
                let strs = parse_string_list(v)?;
                match k.to_ascii_uppercase().as_str() {
                    "IN" => items.push(AttrMatcher::FuzzyIn {
                        patterns: strs,
                        max_dist,
                    }),
                    "NOT_IN" => items.push(AttrMatcher::FuzzyNotIn {
                        patterns: strs,
                        max_dist,
                    }),
                    _ => {
                        return Err(SpacyError::domain(
                            "E126",
                            format!(
                                "Unexpected nested FUZZY predicate: '{k}' (expected IN or NOT_IN)."
                            ),
                        ));
                    }
                }
            }
            if items.len() == 1 {
                // INVARIANT: `items.len() == 1` guarantees `pop()` returns `Some`.
                Ok(items.pop().expect("single nested fuzzy predicate"))
            } else {
                Ok(AttrMatcher::All(items))
            }
        }
        _ => Err(SpacyError::domain(
            "E153",
            "FUZZY operator expects a string or nested IN/NOT_IN dictionary.",
        )),
    }
}

fn parse_string_list(val: &ExtValue) -> Result<Vec<String>> {
    let ExtValue::Array(arr) = val else {
        return Err(SpacyError::domain(
            "E153",
            "Expected a list of strings for set operator.",
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        match item {
            ExtValue::String(s) => out.push(s.clone()),
            _ => {
                return Err(SpacyError::domain(
                    "E153",
                    "Expected only string elements inside string set operator list.",
                ));
            }
        }
    }
    Ok(out)
}

fn parse_scalar_list(
    val: &ExtValue,
    kind: Option<PatternAttrKind>,
    attr: Option<AttrId>,
) -> Result<Vec<PatternScalar>> {
    let ExtValue::Array(arr) = val else {
        return Err(SpacyError::domain(
            "E153",
            "Set operator (IN/NOT_IN/IS_SUBSET/IS_SUPERSET/INTERSECTS) expects a list.",
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let scalar = match item {
            ExtValue::String(s) => PatternScalar::String(s.clone()),
            ExtValue::Int(n) => PatternScalar::Int(*n),
            ExtValue::Float(f) => PatternScalar::Float(*f),
            ExtValue::Bool(b) => PatternScalar::Bool(*b),
            _ => {
                return Err(SpacyError::domain(
                    "E153",
                    "Unsupported element type inside set operator list.",
                ));
            }
        };
        if let (Some(k), Some(a)) = (kind, attr) {
            match k {
                PatternAttrKind::String | PatternAttrKind::EntIob => {
                    if !matches!(scalar, PatternScalar::String(_)) {
                        return Err(type_mismatch_error(a, "string list"));
                    }
                }
                PatternAttrKind::Number => {
                    if !matches!(scalar, PatternScalar::Int(_) | PatternScalar::Float(_)) {
                        return Err(type_mismatch_error(a, "numeric list"));
                    }
                }
                PatternAttrKind::Bool => {
                    if !matches!(scalar, PatternScalar::Bool(_)) {
                        return Err(type_mismatch_error(a, "bool list"));
                    }
                }
            }
        }
        out.push(scalar);
    }
    Ok(out)
}

fn parse_numeric_value(val: &ExtValue, attr: Option<AttrId>) -> Result<f64> {
    let num = match *val {
        ExtValue::Int(n) => n as f64,
        ExtValue::Float(f) => f,
        _ => {
            return match attr {
                Some(a) => Err(type_mismatch_error(a, "int or float")),
                None => Err(SpacyError::domain(
                    "E153",
                    "Comparison operator expects an int or float value.",
                )),
            };
        }
    };
    if !num.is_finite() {
        return Err(SpacyError::domain(
            "E153",
            "Comparison operator expects a finite number.",
        ));
    }
    Ok(num)
}

fn eval_attr_matcher(token: Token<'_>, attr: AttrId, matcher: &AttrMatcher) -> Result<bool> {
    if let AttrMatcher::All(items) = matcher {
        for item in items {
            if !eval_attr_matcher(token, attr, item)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    if attr == AttrId::Morph {
        return eval_morph_matcher(token, matcher);
    }

    if attr == AttrId::EntIob {
        return eval_ent_iob_matcher(token, matcher);
    }

    if attr == AttrId::Length {
        let len_val = token.len() as f64;
        return Ok(eval_numeric_matcher(len_val, matcher));
    }

    if let Some(flag_val) = read_bool_attr(token, attr) {
        return Ok(
            matches!(matcher, AttrMatcher::Exact(PatternScalar::Bool(expected)) if *expected == flag_val),
        );
    }

    let text = read_string_attr(token, attr)?;
    eval_string_matcher(&text, matcher)
}

fn read_bool_attr(token: Token<'_>, attr: AttrId) -> Option<bool> {
    match attr {
        AttrId::Spacy => Some(!token.whitespace_().is_empty()),
        AttrId::SentStart => Some(token.is_sent_start() == Some(true)),
        AttrId::IsAlpha
        | AttrId::IsAscii
        | AttrId::IsDigit
        | AttrId::IsLower
        | AttrId::IsUpper
        | AttrId::IsTitle
        | AttrId::IsPunct
        | AttrId::IsSpace
        | AttrId::IsBracket
        | AttrId::IsQuote
        | AttrId::IsLeftPunct
        | AttrId::IsRightPunct
        | AttrId::IsCurrency
        | AttrId::IsStop
        | AttrId::LikeNum
        | AttrId::LikeUrl
        | AttrId::LikeEmail => Some(token.check_flag(attr)),
        _ => None,
    }
}

fn read_string_attr(token: Token<'_>, attr: AttrId) -> Result<String> {
    let resolved = match attr {
        AttrId::Orth => return Ok(token.orth_().to_string()),
        AttrId::Pos => return Ok(token.pos_().to_string()),
        AttrId::Lower => token.lower_()?,
        AttrId::Tag => token.tag_()?,
        AttrId::Dep => token.dep_()?,
        AttrId::Lemma => token.lemma_()?,
        AttrId::Shape => token.shape_()?,
        AttrId::EntType => token.ent_type_()?,
        AttrId::EntId => token.ent_id_()?,
        AttrId::EntKbId => token.ent_kb_id_()?,
        AttrId::Norm => token.norm_()?,
        AttrId::Prefix => token.prefix_()?,
        AttrId::Suffix => token.suffix_()?,
        _ => {
            return Err(SpacyError::domain(
                "E152",
                format!(
                    "The attribute '{}' is not supported for token patterns.",
                    attr.as_str()
                ),
            ));
        }
    };
    Ok(resolved.to_string())
}

fn eval_ent_iob_matcher(token: Token<'_>, matcher: &AttrMatcher) -> Result<bool> {
    match matcher {
        AttrMatcher::Exact(PatternScalar::String(s)) => Ok(token.ent_iob_() == s.as_str()),
        AttrMatcher::Exact(PatternScalar::Int(code)) => Ok(i64::from(token.ent_iob()) == *code),
        other => eval_string_matcher(token.ent_iob_(), other),
    }
}

/// Normalize a UD FEATS string into canonical `feature -> sorted value set`.
fn parse_morph_map(feats: &str) -> BTreeMap<String, BTreeSet<String>> {
    let trimmed = feats.trim();
    if trimmed.is_empty() || trimmed == "_" {
        return BTreeMap::new();
    }
    let mut map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for part in trimmed.split('|') {
        let part = part.trim();
        if part.is_empty() || part == "_" {
            continue;
        }
        if let Some((k, vals)) = part.split_once('=') {
            let entry = map.entry(k.trim().to_string()).or_default();
            for v in vals.split(',') {
                let v = v.trim();
                if !v.is_empty() {
                    entry.insert(v.to_string());
                }
            }
        }
    }
    map
}

/// Expand a UD FEATS string into individual `"Feat=Val"` items for set operators.
fn expand_morph_feature_pairs(feats: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for (k, vals) in parse_morph_map(feats) {
        for v in vals {
            set.insert(format!("{k}={v}"));
        }
    }
    set
}

fn eval_morph_matcher(token: Token<'_>, matcher: &AttrMatcher) -> Result<bool> {
    let morph = token.morph()?;
    let actual_str = morph.to_string();
    match matcher {
        AttrMatcher::Exact(PatternScalar::String(s)) => {
            Ok(parse_morph_map(&actual_str) == parse_morph_map(s))
        }
        AttrMatcher::In(vals) => {
            let actual_map = parse_morph_map(&actual_str);
            Ok(vals.iter().any(|v| match v {
                PatternScalar::String(s) => parse_morph_map(s) == actual_map,
                _ => false,
            }))
        }
        AttrMatcher::NotIn(vals) => {
            let actual_map = parse_morph_map(&actual_str);
            Ok(!vals.iter().any(|v| match v {
                PatternScalar::String(s) => parse_morph_map(s) == actual_map,
                _ => false,
            }))
        }
        AttrMatcher::IsSubset(vals)
        | AttrMatcher::IsSuperset(vals)
        | AttrMatcher::Intersects(vals) => {
            let actual_pairs = expand_morph_feature_pairs(&actual_str);
            let mut target_pairs = BTreeSet::new();
            for v in vals {
                if let PatternScalar::String(s) = v {
                    for pair in expand_morph_feature_pairs(s) {
                        target_pairs.insert(pair);
                    }
                }
            }
            match matcher {
                AttrMatcher::IsSubset(_) => Ok(actual_pairs.is_subset(&target_pairs)),
                AttrMatcher::IsSuperset(_) => Ok(actual_pairs.is_superset(&target_pairs)),
                AttrMatcher::Intersects(_) => Ok(!actual_pairs.is_disjoint(&target_pairs)),
                _ => Ok(false),
            }
        }
        other => eval_string_matcher(&actual_str, other),
    }
}

fn eval_string_matcher(actual: &str, matcher: &AttrMatcher) -> Result<bool> {
    match matcher {
        AttrMatcher::Exact(PatternScalar::String(expected)) => Ok(actual == expected.as_str()),
        AttrMatcher::In(vals) => Ok(vals
            .iter()
            .any(|v| matches!(v, PatternScalar::String(s) if s.as_str() == actual))),
        AttrMatcher::NotIn(vals) => Ok(!vals
            .iter()
            .any(|v| matches!(v, PatternScalar::String(s) if s.as_str() == actual))),
        AttrMatcher::IsSubset(vals) => {
            let set: BTreeSet<&str> = vals
                .iter()
                .filter_map(|v| match v {
                    PatternScalar::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            Ok(set.contains(actual))
        }
        AttrMatcher::IsSuperset(vals) => {
            let set: BTreeSet<&str> = vals
                .iter()
                .filter_map(|v| match v {
                    PatternScalar::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            Ok(set.is_empty() || (set.len() == 1 && set.contains(actual)))
        }
        AttrMatcher::Intersects(vals) => Ok(vals
            .iter()
            .any(|v| matches!(v, PatternScalar::String(s) if s.as_str() == actual))),
        AttrMatcher::Regex(re) => re.is_match(actual),
        AttrMatcher::RegexIn(res) => {
            for re in res {
                if re.is_match(actual)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        AttrMatcher::RegexNotIn(res) => {
            for re in res {
                if re.is_match(actual)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        AttrMatcher::Fuzzy { pattern, max_dist } => {
            Ok(levenshtein_compare(actual, pattern, *max_dist))
        }
        AttrMatcher::FuzzyIn { patterns, max_dist } => Ok(patterns
            .iter()
            .any(|p| levenshtein_compare(actual, p, *max_dist))),
        AttrMatcher::FuzzyNotIn { patterns, max_dist } => Ok(!patterns
            .iter()
            .any(|p| levenshtein_compare(actual, p, *max_dist))),
        AttrMatcher::All(items) => {
            for item in items {
                if !eval_string_matcher(actual, item)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        AttrMatcher::Exact(_) | AttrMatcher::Compare { .. } => Ok(false),
    }
}

fn eval_numeric_matcher(actual: f64, matcher: &AttrMatcher) -> bool {
    match matcher {
        AttrMatcher::Exact(s) => s.as_f64().is_some_and(|v| (actual - v).abs() == 0.0),
        AttrMatcher::Compare { op, value } => op.eval(actual, *value),
        AttrMatcher::In(vals) => vals
            .iter()
            .filter_map(PatternScalar::as_f64)
            .any(|v| (actual - v).abs() == 0.0),
        AttrMatcher::NotIn(vals) => !vals
            .iter()
            .filter_map(PatternScalar::as_f64)
            .any(|v| (actual - v).abs() == 0.0),
        AttrMatcher::IsSubset(vals) | AttrMatcher::Intersects(vals) => vals
            .iter()
            .filter_map(PatternScalar::as_f64)
            .any(|v| (actual - v).abs() == 0.0),
        AttrMatcher::IsSuperset(vals) => {
            let nums: Vec<f64> = vals.iter().filter_map(PatternScalar::as_f64).collect();
            nums.is_empty() || nums.iter().all(|v| (actual - *v).abs() == 0.0)
        }
        AttrMatcher::All(items) => items.iter().all(|m| eval_numeric_matcher(actual, m)),
        _ => false,
    }
}

fn eval_ext_matcher(actual: &ExtValue, matcher: &ExtMatcher) -> Result<bool> {
    match matcher {
        ExtMatcher::Exact(expected) => Ok(ext_values_equal(actual, expected)),
        ExtMatcher::Match(attr_matcher) => eval_ext_attr_matcher(actual, attr_matcher),
    }
}

fn ext_values_equal(a: &ExtValue, b: &ExtValue) -> bool {
    match (a, b) {
        (ExtValue::Int(x), ExtValue::Float(y)) => (*x as f64 - *y).abs() == 0.0,
        (ExtValue::Float(x), ExtValue::Int(y)) => (*x - *y as f64).abs() == 0.0,
        _ => a == b,
    }
}

fn ext_to_scalar(value: &ExtValue) -> Option<PatternScalar> {
    match value {
        ExtValue::String(s) => Some(PatternScalar::String(s.clone())),
        ExtValue::Int(n) => Some(PatternScalar::Int(*n)),
        ExtValue::Float(f) => Some(PatternScalar::Float(*f)),
        ExtValue::Bool(b) => Some(PatternScalar::Bool(*b)),
        _ => None,
    }
}

fn scalar_matches_ext(actual: &ExtValue, scalar: &PatternScalar) -> bool {
    ext_values_equal(actual, &scalar.to_ext_value())
}

fn eval_ext_attr_matcher(actual: &ExtValue, matcher: &AttrMatcher) -> Result<bool> {
    match matcher {
        AttrMatcher::All(items) => {
            for item in items {
                if !eval_ext_attr_matcher(actual, item)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        AttrMatcher::Exact(s) => Ok(scalar_matches_ext(actual, s)),
        AttrMatcher::In(vals) => Ok(vals.iter().any(|s| scalar_matches_ext(actual, s))),
        AttrMatcher::NotIn(vals) => Ok(!vals.iter().any(|s| scalar_matches_ext(actual, s))),
        AttrMatcher::IsSubset(vals)
        | AttrMatcher::IsSuperset(vals)
        | AttrMatcher::Intersects(vals) => {
            let actual_items: Vec<PatternScalar> = match actual {
                ExtValue::Array(arr) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for elem in arr {
                        let Some(s) = ext_to_scalar(elem) else {
                            return Ok(false);
                        };
                        out.push(s);
                    }
                    out
                }
                other => match ext_to_scalar(other) {
                    Some(s) => vec![s],
                    None => return Ok(false),
                },
            };
            let contains_scalar = |haystack: &[PatternScalar], needle: &PatternScalar| {
                haystack.iter().any(|h| match (h, needle) {
                    (PatternScalar::Int(a), PatternScalar::Float(b)) => {
                        (*a as f64 - *b).abs() == 0.0
                    }
                    (PatternScalar::Float(a), PatternScalar::Int(b)) => {
                        (*a - *b as f64).abs() == 0.0
                    }
                    _ => h == needle,
                })
            };
            match matcher {
                AttrMatcher::IsSubset(_) => {
                    Ok(actual_items.iter().all(|a| contains_scalar(vals, a)))
                }
                AttrMatcher::IsSuperset(_) => {
                    Ok(vals.iter().all(|v| contains_scalar(&actual_items, v)))
                }
                AttrMatcher::Intersects(_) => {
                    Ok(actual_items.iter().any(|a| contains_scalar(vals, a)))
                }
                _ => Ok(false),
            }
        }
        AttrMatcher::Regex(_)
        | AttrMatcher::RegexIn(_)
        | AttrMatcher::RegexNotIn(_)
        | AttrMatcher::Fuzzy { .. }
        | AttrMatcher::FuzzyIn { .. }
        | AttrMatcher::FuzzyNotIn { .. } => match actual {
            ExtValue::String(s) => eval_string_matcher(s, matcher),
            _ => Ok(false),
        },
        AttrMatcher::Compare { .. } => match *actual {
            ExtValue::Int(n) => Ok(eval_numeric_matcher(n as f64, matcher)),
            ExtValue::Float(f) => Ok(eval_numeric_matcher(f, matcher)),
            _ => Ok(false),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::parts_of_speech::Pos;
    use spacy_core::tokens::{Doc, ExtensionSpec};
    use spacy_core::vocab::Vocab;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pattern_types_satisfy_send_and_sync() {
        assert_send_sync::<CompiledRegex>();
        assert_send_sync::<PatternOp>();
        assert_send_sync::<PatternScalar>();
        assert_send_sync::<CompareOp>();
        assert_send_sync::<AttrMatcher>();
        assert_send_sync::<ExtMatcher>();
        assert_send_sync::<TokenPattern>();
    }

    #[test]
    fn validate_strict_vs_relaxed_attributes_casing_ent_iob_and_errors() {
        // Strict validate=true rejects PREFIX/SUFFIX, mixed case, ENT_IOB dict, OP="1".
        assert_eq!(
            parse_token_pattern_from_json(r#"{"PREFIX": "a"}"#, true)
                .unwrap_err()
                .code(),
            Some("E152")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"Orth": "hi"}"#, true)
                .unwrap_err()
                .code(),
            Some("E152")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ORTH": {"In": ["a"]}}"#, true)
                .unwrap_err()
                .code(),
            Some("E126")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ENT_IOB": {"IN": ["B", "I"]}}"#, true)
                .unwrap_err()
                .code(),
            Some("E153")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ORTH": "a", "OP": "1"}"#, true)
                .unwrap_err()
                .code(),
            Some("E011")
        );

        // Relaxed validate=false accepts PREFIX/SUFFIX, mixed case, ENT_IOB dict, OP="1".
        let p = parse_token_pattern_from_json(
            r#"{"Prefix": "a", "Suffix": "b", "Op": "1", "Ent_Iob": {"In": ["B", "I"]}}"#,
            false,
        )
        .unwrap();
        assert_eq!(p.op, PatternOp::One);
        assert!(p.attrs.contains_key(&AttrId::Prefix));
        assert!(p.attrs.contains_key(&AttrId::Suffix));

        // Common strict errors across both modes:
        assert_eq!(
            parse_token_patterns_from_json("[]", true)
                .unwrap_err()
                .code(),
            Some("E012")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"UNKNOWN_ATTR": "x"}"#, false)
                .unwrap_err()
                .code(),
            Some("E152")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ORTH": {"BOGUS": "x"}}"#, false)
                .unwrap_err()
                .code(),
            Some("E126")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ORTH": 123}"#, true)
                .unwrap_err()
                .code(),
            Some("E153")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ORTH": null}"#, true)
                .unwrap_err()
                .code(),
            Some("E153")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"OP": "{3,1}"}"#, true)
                .unwrap_err()
                .code(),
            Some("E011")
        );
        assert_eq!(
            parse_token_pattern_from_json(r#"{"ORTH": {"REGEX": "[unclosed"}}"#, true)
                .unwrap_err()
                .code(),
            Some("E154")
        );
    }

    #[test]
    fn evaluate_regex_fuzzy_nested_morph_numeric_bool_and_extensions() {
        let vocab = Arc::new(Vocab::new());
        Token::set_extension(
            &vocab,
            "tags",
            ExtensionSpec::default_value(ExtValue::Array(vec![
                ExtValue::String(String::from("A")),
                ExtValue::String(String::from("B")),
            ])),
            false,
        )
        .unwrap();
        Token::set_extension(
            &vocab,
            "score",
            ExtensionSpec::default_value(ExtValue::Float(2.5)),
            false,
        )
        .unwrap();

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Goggle", "running", "123"],
            Some(&[true, true, false]),
        )
        .unwrap();
        doc.token_mut(0).unwrap().set_pos(Pos::Propn);
        doc.token_mut(1).unwrap().set_pos(Pos::Verb);
        doc.token_mut(1)
            .unwrap()
            .set_morph_str("Feat1=Val1,Val3|Feat2=Val2")
            .unwrap();

        // Nested FUZZY + NOT_IN composite AND
        let fuzzy_combo = parse_token_pattern_from_json(
            r#"{"ORTH": {"FUZZY": {"IN": ["Google", "Now"]}, "NOT_IN": ["Goggle"]}}"#,
            true,
        )
        .unwrap();
        assert!(!fuzzy_combo.matches_token(doc.get(0).unwrap()).unwrap());

        let fuzzy_in = parse_token_pattern_from_json(
            r#"{"ORTH": {"FUZZY1": {"IN": ["Google", "Now"]}}}"#,
            true,
        )
        .unwrap();
        assert!(fuzzy_in.matches_token(doc.get(0).unwrap()).unwrap());

        // REGEX uses search (substring) semantics
        let regex_search =
            parse_token_pattern_from_json(r#"{"ORTH": {"REGEX": "unn"}}"#, true).unwrap();
        assert!(regex_search.matches_token(doc.get(1).unwrap()).unwrap());
        assert!(!regex_search.matches_token(doc.get(0).unwrap()).unwrap());

        // Nested REGEX IN / NOT_IN
        let regex_in =
            parse_token_pattern_from_json(r#"{"ORTH": {"REGEX": {"IN": ["^Gog", "^xyz"]}}}"#, true)
                .unwrap();
        assert!(regex_in.matches_token(doc.get(0).unwrap()).unwrap());

        // MORPH order-invariant IN and multi-value expanded IS_SUPERSET
        let morph_in = parse_token_pattern_from_json(
            r#"{"MORPH": {"IN": ["Feat2=Val2|Feat1=Val3,Val1"]}}"#,
            true,
        )
        .unwrap();
        assert!(morph_in.matches_token(doc.get(1).unwrap()).unwrap());

        let morph_sup = parse_token_pattern_from_json(
            r#"{"MORPH": {"IS_SUPERSET": ["Feat1=Val1", "Feat1=Val3", "Feat2=Val2"]}}"#,
            true,
        )
        .unwrap();
        assert!(morph_sup.matches_token(doc.get(1).unwrap()).unwrap());

        // Numeric compare & bool attrs
        let num_bool = parse_token_pattern_from_json(
            r#"{"LENGTH": {">=": 3, "<=": 3}, "IS_DIGIT": true, "SPACY": false}"#,
            true,
        )
        .unwrap();
        assert!(num_bool.matches_token(doc.get(2).unwrap()).unwrap());
        assert!(!num_bool.matches_token(doc.get(0).unwrap()).unwrap());

        // Custom extension set & numeric predicates
        let ext_pat = parse_token_pattern_from_json(
            r#"{"_": {"tags": {"IS_SUPERSET": ["A"]}, "score": {">": 2.0}}}"#,
            true,
        )
        .unwrap();
        assert!(ext_pat.matches_token(doc.get(0).unwrap()).unwrap());

        // JSON round-trip via ExtValue
        let json_out = token_patterns_to_json(&[fuzzy_in.clone(), morph_sup.clone()]).unwrap();
        let reparsed = parse_token_patterns_from_json(&json_out, true).unwrap();
        assert_eq!(reparsed, vec![fuzzy_in, morph_sup]);
    }
}
