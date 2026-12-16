//! Opaque `minijinja` prompt template wrappers, neutral [`ExtValue`]-backed [`TemplateContext`],
//! and statically embedded `.jinja` template assets (`DQ-3`, `DQ-318`, `DQ-321`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use minijinja::{Environment, UndefinedBehavior, Value};
use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::error::{config_err, invalid_input_err};

// DD:DQ-3 — Hide minijinja Environment, Value, and Error behind crate-owned opaque wrappers.
// DD:DQ-318 — Convert neutral ExtValue directly to minijinja::Value using builtins + std_collections without serde feature.
// DD:DQ-321 — Provide Send + Sync PromptTemplate and TemplateEngine with deterministic serialization and embedded .jinja assets.

const COMPILED_TEMPLATE_NAME: &str = "prompt";

/// Built-in `raw.v1` Jinja2 prompt template matching upstream `spacy-llm` v0.7.4 verbatim.
pub const DEFAULT_RAW_TEMPLATE_V1: &str = include_str!("templates/raw.v1.jinja");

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

/// Look up a statically embedded built-in `.jinja` template by name (for example `"raw.v1"`).
pub fn builtin_template(name: &str) -> Result<&'static str> {
    match name {
        "raw.v1" => Ok(DEFAULT_RAW_TEMPLATE_V1),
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

fn compile_env(source: &str, policy: UndefinedPolicy) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_undefined_behavior(policy.to_minijinja());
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
}
