//! Opaque `minijinja` prompt template wrappers, neutral [`ExtValue`]-backed [`TemplateContext`],
//! Python-compatible template method/function bridges, and all 16 statically embedded `.jinja`
//! template assets (`DQ-3`, `DQ-318`, `DQ-321`, `DQ-331`–`DQ-338`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use minijinja::value::ValueKind;
use minijinja::{
    Environment, Error as MjError, ErrorKind as MjErrorKind, UndefinedBehavior, Value,
};
use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, msgpack_dumps, msgpack_loads};

use crate::error::{config_err, invalid_input_err};

// DD:DQ-3 — Hide minijinja Environment, Value, and Error behind crate-owned opaque wrappers.
// DD:DQ-318 — Convert neutral ExtValue directly to minijinja::Value using builtins + std_collections without serde feature.
// DD:DQ-321 — Provide Send + Sync PromptTemplate and TemplateEngine with deterministic serialization and embedded .jinja assets.

const COMPILED_TEMPLATE_NAME: &str = "prompt";

/// Built-in `raw.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_RAW_TEMPLATE_V1: &str = include_str!("templates/raw.v1.jinja");
/// Built-in `ner.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_NER_TEMPLATE_V1: &str = include_str!("templates/ner.v1.jinja");
/// Built-in `ner.v2` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_NER_TEMPLATE_V2: &str = include_str!("templates/ner.v2.jinja");
/// Built-in `ner.v3` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_NER_TEMPLATE_V3: &str = include_str!("templates/ner.v3.jinja");
/// Built-in `spancat.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_SPANCAT_TEMPLATE_V1: &str = include_str!("templates/spancat.v1.jinja");
/// Built-in `spancat.v2` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_SPANCAT_TEMPLATE_V2: &str = include_str!("templates/spancat.v2.jinja");
/// Built-in `spancat.v3` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_SPANCAT_TEMPLATE_V3: &str = include_str!("templates/spancat.v3.jinja");
/// Built-in `textcat.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_TEXTCAT_TEMPLATE_V1: &str = include_str!("templates/textcat.v1.jinja");
/// Built-in `textcat.v2` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_TEXTCAT_TEMPLATE_V2: &str = include_str!("templates/textcat.v2.jinja");
/// Built-in `textcat.v3` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_TEXTCAT_TEMPLATE_V3: &str = include_str!("templates/textcat.v3.jinja");
/// Built-in `lemma.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_LEMMA_TEMPLATE_V1: &str = include_str!("templates/lemma.v1.jinja");
/// Built-in `rel.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_REL_TEMPLATE_V1: &str = include_str!("templates/rel.v1.jinja");
/// Built-in `entity_linker.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_ENTITY_LINKER_TEMPLATE_V1: &str =
    include_str!("templates/entity_linker.v1.jinja");
/// Built-in `sentiment.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_SENTIMENT_TEMPLATE_V1: &str = include_str!("templates/sentiment.v1.jinja");
/// Built-in `summarization.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_SUMMARIZATION_TEMPLATE_V1: &str =
    include_str!("templates/summarization.v1.jinja");
/// Built-in `translation.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_TRANSLATION_TEMPLATE_V1: &str = include_str!("templates/translation.v1.jinja");

/// Ordered list of all 16 statically embedded built-in template names.
pub const BUILTIN_TEMPLATE_NAMES: &[&str] = &[
    "entity_linker.v1",
    "lemma.v1",
    "ner.v1",
    "ner.v2",
    "ner.v3",
    "raw.v1",
    "rel.v1",
    "sentiment.v1",
    "spancat.v1",
    "spancat.v2",
    "spancat.v3",
    "summarization.v1",
    "textcat.v1",
    "textcat.v2",
    "textcat.v3",
    "translation.v1",
];

/// Deterministically ordered, crate-neutral context map passed to [`PromptTemplate::render`].
pub type TemplateContext = BTreeMap<String, ExtValue>;

/// Undefined variable handling policy for [`PromptTemplate`] and [`TemplateEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UndefinedPolicy {
    /// Reject any reference to an undefined template variable with [`SpacyError::InvalidInput`].
    #[default]
    Strict,
    /// Evaluate undefined variables as empty/falsy (matching upstream `jinja2.Undefined` default).
    Lenient,
}

impl UndefinedPolicy {
    fn to_minijinja(self) -> UndefinedBehavior {
        match self {
            Self::Strict => UndefinedBehavior::Strict,
            Self::Lenient => UndefinedBehavior::Lenient,
        }
    }
}

/// Look up any of the 16 statically embedded built-in `.jinja` templates by name
/// (for example `"ner.v3"`, `"rel.v1"`, `"raw.v1"`).
pub fn builtin_template(name: &str) -> Result<&'static str> {
    match name {
        "raw.v1" => Ok(DEFAULT_RAW_TEMPLATE_V1),
        "ner.v1" => Ok(DEFAULT_NER_TEMPLATE_V1),
        "ner.v2" => Ok(DEFAULT_NER_TEMPLATE_V2),
        "ner.v3" => Ok(DEFAULT_NER_TEMPLATE_V3),
        "spancat.v1" => Ok(DEFAULT_SPANCAT_TEMPLATE_V1),
        "spancat.v2" => Ok(DEFAULT_SPANCAT_TEMPLATE_V2),
        "spancat.v3" => Ok(DEFAULT_SPANCAT_TEMPLATE_V3),
        "textcat.v1" => Ok(DEFAULT_TEXTCAT_TEMPLATE_V1),
        "textcat.v2" => Ok(DEFAULT_TEXTCAT_TEMPLATE_V2),
        "textcat.v3" => Ok(DEFAULT_TEXTCAT_TEMPLATE_V3),
        "lemma.v1" => Ok(DEFAULT_LEMMA_TEMPLATE_V1),
        "rel.v1" => Ok(DEFAULT_REL_TEMPLATE_V1),
        "entity_linker.v1" => Ok(DEFAULT_ENTITY_LINKER_TEMPLATE_V1),
        "sentiment.v1" => Ok(DEFAULT_SENTIMENT_TEMPLATE_V1),
        "summarization.v1" => Ok(DEFAULT_SUMMARIZATION_TEMPLATE_V1),
        "translation.v1" => Ok(DEFAULT_TRANSLATION_TEMPLATE_V1),
        other => Err(config_err(format!(
            "unknown built-in prompt template '{other}'"
        ))),
    }
}

/// Convert a neutral [`ExtValue`] directly into a `minijinja::Value` without requiring `minijinja/serde`.
fn ext_value_to_minijinja(value: &ExtValue) -> Result<Value> {
    match value {
        ExtValue::Null => Ok(Value::from(())),
        ExtValue::Bool(b) => Ok(Value::from(*b)),
        ExtValue::Int(i) => Ok(Value::from(*i)),
        ExtValue::Float(f) => {
            if !f.is_finite() {
                return Err(invalid_input_err(format!(
                    "template context float value must be finite, got {f}"
                )));
            }
            Ok(Value::from(*f))
        }
        ExtValue::String(s) => Ok(Value::from(s.as_str())),
        ExtValue::Bytes(bytes) => Ok(Value::from_bytes(bytes.clone())),
        ExtValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(ext_value_to_minijinja(item)?);
            }
            Ok(Value::from(out))
        }
        ExtValue::Map(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                out.insert(k.clone(), ext_value_to_minijinja(v)?);
            }
            Ok(Value::from(out))
        }
    }
}

fn context_to_minijinja(ctx: &TemplateContext) -> Result<Value> {
    let mut map = BTreeMap::new();
    for (k, v) in ctx {
        map.insert(k.clone(), ext_value_to_minijinja(v)?);
    }
    Ok(Value::from(map))
}

/// Convert a `minijinja::Value` back into a crate-neutral [`ExtValue`] for deterministic JSON
/// serialization inside `model_dump_json()`.
fn minijinja_to_ext_value(val: &Value) -> std::result::Result<ExtValue, MjError> {
    match val.kind() {
        ValueKind::Undefined | ValueKind::None => Ok(ExtValue::Null),
        ValueKind::Bool => Ok(ExtValue::Bool(val.is_true())),
        ValueKind::Number => {
            if let Ok(i) = i64::try_from(val.clone()) {
                Ok(ExtValue::Int(i))
            } else if let Ok(f) = f64::try_from(val.clone()) {
                Ok(ExtValue::Float(f))
            } else {
                Err(MjError::new(
                    MjErrorKind::InvalidOperation,
                    "cannot convert numeric template value to JSON",
                ))
            }
        }
        ValueKind::String => Ok(ExtValue::String(val.to_string())),
        ValueKind::Bytes => {
            let bytes = match val.as_bytes() {
                Some(b) => b.to_vec(),
                None => Vec::new(),
            };
            Ok(ExtValue::Bytes(bytes))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let iter = val.try_iter()?;
            let mut items = Vec::new();
            for item in iter {
                items.push(minijinja_to_ext_value(&item)?);
            }
            Ok(ExtValue::Array(items))
        }
        ValueKind::Map => {
            let iter = val.try_iter()?;
            let mut map = BTreeMap::new();
            for key in iter {
                let k_str = key.to_string();
                let v = val.get_item(&key)?;
                map.insert(k_str, minijinja_to_ext_value(&v)?);
            }
            Ok(ExtValue::Map(map))
        }
        _ => Ok(ExtValue::String(val.to_string())),
    }
}

/// Format a `SpanReason`-shaped map (`{ text, is_entity, label, reason }`) matching upstream
/// `SpanReason.to_str(sep="|")`.
fn format_span_reason_to_str(value: &Value, args: &[Value]) -> std::result::Result<Value, MjError> {
    let sep = if let Some(arg) = args.first() {
        arg.to_string()
    } else {
        String::from("|")
    };
    let text = value.get_attr("text")?;
    let is_entity = value.get_attr("is_entity")?;
    let label = value.get_attr("label")?;
    let reason = value.get_attr("reason")?;
    if text.is_undefined()
        || is_entity.is_undefined()
        || label.is_undefined()
        || reason.is_undefined()
    {
        return Err(MjError::new(
            MjErrorKind::InvalidOperation,
            "to_str() requires 'text', 'is_entity', 'label', and 'reason' attributes",
        ));
    }
    let bool_str = if is_entity.is_true() { "True" } else { "False" };
    Ok(Value::from(format!(
        "{text} {sep} {bool_str} {sep} {label} {sep} {reason}"
    )))
}

/// Serialize a map value to deterministic JSON matching upstream `item.model_dump_json()`.
fn format_model_dump_json(value: &Value) -> std::result::Result<Value, MjError> {
    let ext = minijinja_to_ext_value(value)?;
    // Specialize canonical key order for RelationItem { dep, dest, relation } when all three are present.
    if let ExtValue::Map(ref map) = ext
        && map.len() == 3
        && let (Some(dep), Some(dest), Some(relation)) =
            (map.get("dep"), map.get("dest"), map.get("relation"))
    {
        let dep_json = json_dumps(dep)
            .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))?;
        let dest_json = json_dumps(dest)
            .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))?;
        let rel_json = json_dumps(relation)
            .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))?;
        return Ok(Value::from(format!(
            "{{\"dep\": {dep_json}, \"dest\": {dest_json}, \"relation\": {rel_json}}}"
        )));
    }
    let rendered =
        json_dumps(&ext).map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))?;
    Ok(Value::from(rendered))
}

/// Jinja2 global function `preannotate(example)` used verbatim by upstream `rel.v1.jinja`.
///
/// Inserts `[ENT{idx}:{label}]` immediately after each entity span specified by character offsets
/// `(start_char, end_char, label)` in `example.ents`.
fn preannotate_rel_example(example: Value) -> std::result::Result<Value, MjError> {
    if example.kind() != ValueKind::Map {
        return Err(MjError::new(
            MjErrorKind::InvalidOperation,
            "preannotate() expects a map-like REL example with 'text' and 'ents'",
        ));
    }
    let pre = example.get_attr("preannotated_text")?;
    if !pre.is_undefined() && !pre.is_none() {
        return Ok(Value::from(pre.to_string()));
    }
    let text_val = example.get_attr("text")?;
    if text_val.is_undefined() {
        return Err(MjError::new(
            MjErrorKind::InvalidOperation,
            "preannotate() example is missing required 'text' field",
        ));
    }
    let text = text_val.to_string();
    let ents_val = example.get_attr("ents")?;
    if ents_val.is_undefined() || ents_val.is_none() {
        return Ok(Value::from(text));
    }

    let chars: Vec<char> = text.chars().collect();
    let mut ent_spans: Vec<(usize, usize, String)> = Vec::new();
    for ent in ents_val.try_iter()? {
        let start_v = ent.get_attr("start_char")?;
        let end_v = ent.get_attr("end_char")?;
        let label_v = ent.get_attr("label")?;
        let start = usize::try_from(start_v).map_err(|_| {
            MjError::new(
                MjErrorKind::InvalidOperation,
                "preannotate() entity 'start_char' must be a non-negative integer",
            )
        })?;
        let end = usize::try_from(end_v).map_err(|_| {
            MjError::new(
                MjErrorKind::InvalidOperation,
                "preannotate() entity 'end_char' must be a non-negative integer",
            )
        })?;
        let label = label_v.to_string();
        if start <= end && end <= chars.len() {
            ent_spans.push((start, end, label));
        }
    }
    ent_spans.sort_by_key(|(start, end, _)| (*start, *end));

    let mut out = String::with_capacity(text.len() + ent_spans.len() * 16);
    let mut cursor = 0usize;
    for (idx, (start, end, label)) in ent_spans.into_iter().enumerate() {
        if start < cursor {
            continue;
        }
        for ch in &chars[cursor..end] {
            out.push(*ch);
        }
        out.push_str(&format!("[ENT{idx}:{label}]"));
        cursor = end;
    }
    for ch in &chars[cursor..] {
        out.push(*ch);
    }
    Ok(Value::from(out))
}

fn compile_env(source: &str, policy: UndefinedPolicy) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_undefined_behavior(policy.to_minijinja());
    // Bridge Python-style methods used verbatim in upstream spacy-llm .jinja templates while
    // keeping all minijinja details opaque behind this module (DQ-3).
    env.set_unknown_method_callback(|state, value, method, args| match (value.kind(), method) {
        (ValueKind::Map, "items") => {
            if !args.is_empty() {
                return Err(MjError::new(
                    MjErrorKind::TooManyArguments,
                    "dict.items() takes no arguments",
                ));
            }
            state.apply_filter("items", std::slice::from_ref(value))
        }
        (ValueKind::String, "join") => {
            if args.len() != 1 {
                return Err(MjError::new(
                    MjErrorKind::MissingArgument,
                    "str.join() expects exactly 1 iterable argument",
                ));
            }
            let sep = value.to_string();
            let iter = args[0].try_iter()?;
            let parts: Vec<String> = iter.map(|item| item.to_string()).collect();
            Ok(Value::from(parts.join(&sep)))
        }
        (ValueKind::Map, "to_str") => format_span_reason_to_str(value, args),
        (ValueKind::Map, "model_dump_json") => {
            if !args.is_empty() {
                return Err(MjError::new(
                    MjErrorKind::TooManyArguments,
                    "model_dump_json() takes no arguments",
                ));
            }
            format_model_dump_json(value)
        }
        _ => Err(MjError::from(MjErrorKind::UnknownMethod)),
    });
    env.add_function("preannotate", preannotate_rel_example);
    env.add_template_owned(String::from(COMPILED_TEMPLATE_NAME), source.to_string())
        .map_err(|err| config_err(format!("invalid Jinja2 prompt template syntax: {err}")))?;
    Ok(env)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedPromptTemplate {
    source: String,
    undefined_policy: UndefinedPolicy,
}

/// Compiled, thread-safe (`&self` + `Send + Sync`) Jinja2 prompt template hiding `minijinja`
/// types and errors completely behind [`SpacyError`].
#[derive(Clone)]
pub struct PromptTemplate {
    source: String,
    undefined_policy: UndefinedPolicy,
    env: Arc<Environment<'static>>,
}

impl fmt::Debug for PromptTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PromptTemplate")
            .field("undefined_policy", &self.undefined_policy)
            .field("source_len", &self.source.len())
            .finish_non_exhaustive()
    }
}

impl PartialEq for PromptTemplate {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source && self.undefined_policy == other.undefined_policy
    }
}

impl Eq for PromptTemplate {}

impl PromptTemplate {
    /// Compile a Jinja2 prompt template string using the default [`UndefinedPolicy::Strict`].
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(source: &str) -> Result<Self> {
        Self::from_str_with_policy(source, UndefinedPolicy::Strict)
    }

    /// Compile a Jinja2 prompt template string with an explicit [`UndefinedPolicy`].
    pub fn from_str_with_policy(source: &str, undefined_policy: UndefinedPolicy) -> Result<Self> {
        let env = Arc::new(compile_env(source, undefined_policy)?);
        Ok(Self {
            source: source.to_string(),
            undefined_policy,
            env,
        })
    }

    /// Return the original Jinja2 template source string.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Return the active [`UndefinedPolicy`].
    #[must_use]
    pub const fn undefined_policy(&self) -> UndefinedPolicy {
        self.undefined_policy
    }

    /// Render the template against a neutral [`TemplateContext`].
    ///
    /// Returns [`SpacyError::InvalidInput`] on undefined variables (under [`UndefinedPolicy::Strict`])
    /// or filter/evaluation errors without falling back to an empty string.
    pub fn render(&self, ctx: &TemplateContext) -> Result<String> {
        let value = context_to_minijinja(ctx)?;
        let tmpl = self
            .env
            .get_template(COMPILED_TEMPLATE_NAME)
            .map_err(|err| {
                SpacyError::Internal(format!("compiled template missing from environment: {err}"))
            })?;
        tmpl.render(value)
            .map_err(|err| invalid_input_err(format!("failed to render prompt template: {err}")))
    }

    /// Deterministically serialize this template to MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let payload = SerializedPromptTemplate {
            source: self.source.clone(),
            undefined_policy: self.undefined_policy,
        };
        msgpack_dumps(&payload)
    }

    /// Reconstruct and recompile a [`PromptTemplate`] from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let payload: SerializedPromptTemplate = msgpack_loads(bytes)?;
        Self::from_str_with_policy(&payload.source, payload.undefined_policy)
    }
}

/// Registry-style manager of named [`PromptTemplate`] instances sharing a default [`UndefinedPolicy`].
#[derive(Debug, Clone)]
pub struct TemplateEngine {
    default_policy: UndefinedPolicy,
    templates: BTreeMap<String, PromptTemplate>,
}

impl Default for TemplateEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TemplateEngine {
    /// Create a new [`TemplateEngine`] defaulting to [`UndefinedPolicy::Strict`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_policy(UndefinedPolicy::Strict)
    }

    /// Create a new [`TemplateEngine`] with an explicit default [`UndefinedPolicy`].
    #[must_use]
    pub fn with_policy(default_policy: UndefinedPolicy) -> Self {
        Self {
            default_policy,
            templates: BTreeMap::new(),
        }
    }

    /// Compile a standalone [`PromptTemplate`] using this engine's default policy.
    pub fn compile(&self, source: &str) -> Result<PromptTemplate> {
        PromptTemplate::from_str_with_policy(source, self.default_policy)
    }

    /// Compile and register a named template. Rejects empty names or duplicate names.
    pub fn register(&mut self, name: impl Into<String>, source: &str) -> Result<()> {
        let key = name.into();
        if key.trim().is_empty() {
            return Err(config_err("template name must not be empty"));
        }
        if self.templates.contains_key(&key) {
            return Err(config_err(format!(
                "template '{key}' is already registered in TemplateEngine"
            )));
        }
        let compiled = self.compile(source)?;
        self.templates.insert(key, compiled);
        Ok(())
    }

    /// Look up a registered [`PromptTemplate`] by name.
    pub fn get(&self, name: &str) -> Result<&PromptTemplate> {
        self.templates
            .get(name)
            .ok_or_else(|| config_err(format!("template '{name}' is not registered")))
    }

    /// Render a registered template by name against `ctx`.
    pub fn render(&self, name: &str, ctx: &TemplateContext) -> Result<String> {
        self.get(name)?.render(ctx)
    }

    /// Return the deterministically sorted names of all registered templates.
    #[must_use]
    pub fn template_names(&self) -> Vec<&str> {
        self.templates.keys().map(String::as_str).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_v1_template_renders_zero_and_few_shot() {
        let tpl = PromptTemplate::from_str(DEFAULT_RAW_TEMPLATE_V1).unwrap();
        let mut ctx = TemplateContext::new();
        ctx.insert(
            String::from("text"),
            ExtValue::String(String::from("Hello")),
        );
        ctx.insert(String::from("prompt_examples"), ExtValue::Array(Vec::new()));
        let zero = tpl.render(&ctx).unwrap();
        assert!(zero.contains("Text:\nHello\nReply:"));
        assert!(!zero.contains("Below are some examples"));

        let mut ex = BTreeMap::new();
        ex.insert(String::from("text"), ExtValue::String(String::from("Q1")));
        ex.insert(String::from("reply"), ExtValue::String(String::from("A1")));
        ctx.insert(
            String::from("prompt_examples"),
            ExtValue::Array(vec![ExtValue::Map(ex)]),
        );
        let few = tpl.render(&ctx).unwrap();
        assert!(few.contains("Below are some examples"));
        assert!(few.contains("Q1"));
        assert!(few.contains("A1"));
        assert!(few.contains("Hello"));
    }

    #[test]
    fn strict_mode_rejects_undefined_and_syntax_errors() {
        assert!(PromptTemplate::from_str("{% if unclosed").is_err());

        let tpl = PromptTemplate::from_str("Hello {{ missing_var }}").unwrap();
        let err = tpl.render(&TemplateContext::new()).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        let bytes = tpl.to_bytes().unwrap();
        let restored = PromptTemplate::from_bytes(&bytes).unwrap();
        assert_eq!(tpl, restored);
    }

    #[test]
    fn all_16_builtin_templates_compile_and_python_bridges_work_under_strict() {
        assert_eq!(BUILTIN_TEMPLATE_NAMES.len(), 16);
        for &name in BUILTIN_TEMPLATE_NAMES {
            let src = builtin_template(name).unwrap();
            assert!(!src.is_empty());
            let _compiled = PromptTemplate::from_str(src).unwrap();
        }
        assert!(builtin_template("nonexistent.v1").is_err());

        // Verify ner.v3 (str.join + dict.items + SpanReason.to_str)
        let ner_v3 = PromptTemplate::from_str(DEFAULT_NER_TEMPLATE_V3).unwrap();
        let mut span = BTreeMap::new();
        span.insert(String::from("text"), ExtValue::String(String::from("Ada")));
        span.insert(String::from("is_entity"), ExtValue::Bool(true));
        span.insert(
            String::from("label"),
            ExtValue::String(String::from("PERSON")),
        );
        span.insert(
            String::from("reason"),
            ExtValue::String(String::from("is a person")),
        );
        let mut ex = BTreeMap::new();
        ex.insert(
            String::from("text"),
            ExtValue::String(String::from("Ada coded.")),
        );
        ex.insert(
            String::from("spans"),
            ExtValue::Array(vec![ExtValue::Map(span)]),
        );
        let mut defs = BTreeMap::new();
        defs.insert(
            String::from("PERSON"),
            ExtValue::String(String::from("A human individual")),
        );
        let mut ctx = TemplateContext::new();
        ctx.insert(
            String::from("labels"),
            ExtValue::Array(vec![ExtValue::String(String::from("PERSON"))]),
        );
        ctx.insert(String::from("description"), ExtValue::String(String::new()));
        ctx.insert(String::from("label_definitions"), ExtValue::Map(defs));
        ctx.insert(
            String::from("prompt_examples"),
            ExtValue::Array(vec![ExtValue::Map(ex)]),
        );
        ctx.insert(
            String::from("text"),
            ExtValue::String(String::from("Alan visited.")),
        );
        let rendered_ner = ner_v3.render(&ctx).unwrap();
        assert!(rendered_ner.contains("1. Ada | True | PERSON | is a person"));
        assert!(rendered_ner.contains("PERSON: A human individual"));

        // Verify rel.v1 (preannotate + item.model_dump_json)
        let rel_v1 = PromptTemplate::from_str(DEFAULT_REL_TEMPLATE_V1).unwrap();
        let mut ent0 = BTreeMap::new();
        ent0.insert(String::from("start_char"), ExtValue::Int(0));
        ent0.insert(String::from("end_char"), ExtValue::Int(4));
        ent0.insert(String::from("label"), ExtValue::String(String::from("ORG")));
        let mut ent1 = BTreeMap::new();
        ent1.insert(String::from("start_char"), ExtValue::Int(14));
        ent1.insert(String::from("end_char"), ExtValue::Int(20));
        ent1.insert(String::from("label"), ExtValue::String(String::from("GPE")));
        let mut rel_item = BTreeMap::new();
        rel_item.insert(String::from("dep"), ExtValue::Int(0));
        rel_item.insert(String::from("dest"), ExtValue::Int(1));
        rel_item.insert(
            String::from("relation"),
            ExtValue::String(String::from("LOCATED_IN")),
        );
        let mut rel_ex = BTreeMap::new();
        rel_ex.insert(
            String::from("text"),
            ExtValue::String(String::from("Acme is based Berlin.")),
        );
        rel_ex.insert(
            String::from("ents"),
            ExtValue::Array(vec![ExtValue::Map(ent0), ExtValue::Map(ent1)]),
        );
        rel_ex.insert(
            String::from("relations"),
            ExtValue::Array(vec![ExtValue::Map(rel_item)]),
        );
        let mut rel_ctx = TemplateContext::new();
        rel_ctx.insert(
            String::from("labels"),
            ExtValue::Array(vec![ExtValue::String(String::from("LOCATED_IN"))]),
        );
        rel_ctx.insert(
            String::from("label_definitions"),
            ExtValue::Map(BTreeMap::new()),
        );
        rel_ctx.insert(
            String::from("prompt_examples"),
            ExtValue::Array(vec![ExtValue::Map(rel_ex)]),
        );
        rel_ctx.insert(
            String::from("text"),
            ExtValue::String(String::from("Beta[ENT0:ORG] in Paris[ENT1:GPE].")),
        );
        let rendered_rel = rel_v1.render(&rel_ctx).unwrap();
        assert!(rendered_rel.contains("Acme[ENT0:ORG] is based Berlin[ENT1:GPE]."));
        assert!(rendered_rel.contains(r#"{"dep": 0, "dest": 1, "relation": "LOCATED_IN"}"#));
    }
}
