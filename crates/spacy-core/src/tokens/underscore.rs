//! Custom user extension attributes (`ExtValue`, `UserDataKey`, `ExtensionRegistry`,
//! `Underscore`, `UnderscoreMut`) for `Doc`, `Token`, and `Span`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::de::{self, DeserializeOwned, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::lookups::LookupValue;
use crate::tokens::doc::Doc;
use crate::tokens::span::Span;
use crate::tokens::token::{Token, TokenMut};

// DD:DQ-50 — Define crate-owned neutral ExtValue isolating external serializer value types.
// DD:DQ-51 — Store custom extension definitions in explicit Vocab-owned ExtensionRegistry without global singletons.
// DD:DQ-52 — Model mutually exclusive extension definitions via strongly typed ExtensionSpec.
// DD:DQ-53 — Provide Underscore/UnderscoreMut views and deterministic structured UserDataKey.

/// Crate-owned neutral value model for custom extension attributes, `Doc::user_data`,
/// and `SpanGroup::attrs`.
///
/// Uses a dedicated MessagePack-aware `Serialize`/`Deserialize` implementation so
/// [`ExtValue::Bytes`] and [`ExtValue::Array`] round-trip distinctly without loss.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtValue {
    /// Null / absent value.
    Null,
    /// Boolean flag.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// 64-bit IEEE-754 floating-point number.
    Float(f64),
    /// UTF-8 string.
    String(String),
    /// Raw binary byte payload.
    Bytes(Vec<u8>),
    /// Ordered sequence of nested extension values.
    Array(Vec<ExtValue>),
    /// Deterministically sorted map of string keys to nested extension values.
    Map(BTreeMap<String, ExtValue>),
}

impl ExtValue {
    /// Convert any `serde::Serialize` Rust value into a neutral [`ExtValue`].
    pub fn from_serializable<T: Serialize>(value: &T) -> Result<Self> {
        let bytes = msgpack_dumps(value)?;
        msgpack_loads(&bytes)
    }

    /// Reconstruct a strongly typed `serde::DeserializeOwned` Rust value from this [`ExtValue`].
    pub fn deserialize_as<T: DeserializeOwned>(&self) -> Result<T> {
        let bytes = msgpack_dumps(self)?;
        msgpack_loads(&bytes)
    }
}

impl From<LookupValue> for ExtValue {
    fn from(value: LookupValue) -> Self {
        match value {
            LookupValue::Null => Self::Null,
            LookupValue::Bool(v) => Self::Bool(v),
            LookupValue::Int(v) => Self::Int(v),
            LookupValue::Float(v) => Self::Float(v),
            LookupValue::String(v) => Self::String(v),
            LookupValue::Array(items) => Self::Array(items.into_iter().map(Self::from).collect()),
            LookupValue::Map(map) => {
                Self::Map(map.into_iter().map(|(k, v)| (k, Self::from(v))).collect())
            }
        }
    }
}

impl TryFrom<ExtValue> for LookupValue {
    type Error = SpacyError;

    fn try_from(value: ExtValue) -> Result<Self> {
        match value {
            ExtValue::Null => Ok(Self::Null),
            ExtValue::Bool(v) => Ok(Self::Bool(v)),
            ExtValue::Int(v) => Ok(Self::Int(v)),
            ExtValue::Float(v) => Ok(Self::Float(v)),
            ExtValue::String(v) => Ok(Self::String(v)),
            ExtValue::Bytes(_) => Err(SpacyError::InvalidInput(String::from(
                "cannot convert ExtValue::Bytes into LookupValue",
            ))),
            ExtValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(Self::try_from(item)?);
                }
                Ok(Self::Array(out))
            }
            ExtValue::Map(map) => {
                let mut out = BTreeMap::new();
                for (k, v) in map {
                    out.insert(k, Self::try_from(v)?);
                }
                Ok(Self::Map(out))
            }
        }
    }
}

impl Serialize for ExtValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(v) => serializer.serialize_bool(*v),
            Self::Int(v) => serializer.serialize_i64(*v),
            Self::Float(v) => serializer.serialize_f64(*v),
            Self::String(v) => serializer.serialize_str(v),
            Self::Bytes(v) => serializer.serialize_bytes(v),
            Self::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Map(map) => {
                let mut m = serializer.serialize_map(Some(map.len()))?;
                for (k, v) in map {
                    m.serialize_entry(k, v)?;
                }
                m.end()
            }
        }
    }
}

struct ExtValueVisitor;

impl<'de> Visitor<'de> for ExtValueVisitor {
    type Value = ExtValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .write_str("a valid ExtValue (null, bool, int, float, string, bytes, array, or map)")
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Null)
    }

    fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Null)
    }

    fn visit_some<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Int(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
        i64::try_from(v)
            .map(ExtValue::Int)
            .map_err(|_| de::Error::custom("unsigned integer exceeds i64::MAX for ExtValue::Int"))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Float(v))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::String(v.to_string()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::String(v))
    }

    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Bytes(v.to_vec()))
    }

    fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> std::result::Result<Self::Value, E> {
        Ok(ExtValue::Bytes(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(elem) = seq.next_element()? {
            items.push(elem);
        }
        Ok(ExtValue::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((k, v)) = map.next_entry::<String, ExtValue>()? {
            out.insert(k, v);
        }
        Ok(ExtValue::Map(out))
    }
}

impl<'de> Deserialize<'de> for ExtValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(ExtValueVisitor)
    }
}

/// Deterministic structured key used inside `Doc::user_data`.
///
/// Extension entries mirror Python spaCy's `("._.", name, start, end)` convention
/// using character offsets: `Doc` uses `(None, None)`, `Token` uses `(Some(idx), None)`,
/// and `Span` uses `(Some(start_char), Some(end_char))`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UserDataKey {
    /// Built-in custom extension slot keyed by extension name and optional character offsets.
    Extension {
        /// Registered extension attribute name.
        name: String,
        /// Start character offset (`None` for `Doc`, `Some(token.idx)` for `Token`, `Some(span.start_char)` for `Span`).
        start: Option<usize>,
        /// End character offset (`None` for `Doc`/`Token`, `Some(span.end_char)` for `Span`).
        end: Option<usize>,
    },
    /// Arbitrary user-supplied string key stored directly in `Doc::user_data`.
    Custom(String),
}

impl UserDataKey {
    /// Build a `Doc`-scoped extension key `(None, None)`.
    #[must_use]
    pub fn doc_ext(name: impl Into<String>) -> Self {
        Self::Extension {
            name: name.into(),
            start: None,
            end: None,
        }
    }

    /// Build a `Token`-scoped extension key `(Some(char_idx), None)`.
    #[must_use]
    pub fn token_ext(name: impl Into<String>, char_idx: usize) -> Self {
        Self::Extension {
            name: name.into(),
            start: Some(char_idx),
            end: None,
        }
    }

    /// Build a `Span`-scoped extension key `(Some(start_char), Some(end_char))`.
    #[must_use]
    pub fn span_ext(name: impl Into<String>, start_char: usize, end_char: usize) -> Self {
        Self::Extension {
            name: name.into(),
            start: Some(start_char),
            end: Some(end_char),
        }
    }
}

/// Target object kind for an extension attribute registered in [`ExtensionRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExtensionTarget {
    /// Extension attached to `Doc`.
    Doc,
    /// Extension attached to `Token`.
    Token,
    /// Extension attached to `Span`.
    Span,
}

impl ExtensionTarget {
    #[must_use]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Doc => "Doc",
            Self::Token => "Token",
            Self::Span => "Span",
        }
    }
}

/// Immutable target object passed to [`ExtensionSpec`] getter and method callbacks.
#[derive(Debug, Clone, Copy)]
pub enum ExtObject<'a> {
    /// Document target.
    Doc(&'a Doc),
    /// Token target.
    Token(Token<'a>),
    /// Span target.
    Span(Span<'a>),
}

/// Mutable target object passed to [`ExtensionSpec`] property setter callbacks.
#[derive(Debug)]
pub enum ExtObjectMut<'a> {
    /// Mutable document target.
    Doc(&'a mut Doc),
    /// Mutable single-token target.
    Token(TokenMut<'a>),
    /// Mutable document plus span token index boundaries (`[start, end)`).
    Span {
        /// Mutable owning document.
        doc: &'a mut Doc,
        /// Inclusive start token index.
        start: usize,
        /// Exclusive end token index.
        end: usize,
    },
}

/// Callback type for computed property getters on [`ExtensionSpec::Property`].
pub type ExtGetter = Arc<dyn Fn(ExtObject<'_>) -> Result<ExtValue> + Send + Sync>;

/// Callback type for computed property setters on [`ExtensionSpec::Property`].
pub type ExtSetter = Arc<dyn Fn(ExtObjectMut<'_>, ExtValue) -> Result<()> + Send + Sync>;

/// Callback type for callable methods on [`ExtensionSpec::Method`].
pub type ExtMethod = Arc<dyn Fn(ExtObject<'_>, &[ExtValue]) -> Result<ExtValue> + Send + Sync>;

/// Mutually exclusive definition of a custom extension attribute (`DQ-52`).
///
/// Prevents invalid combinations (such as registering a `setter` without a `getter`,
/// or combining `default` with `method`) at compile time.
#[derive(Clone)]
pub enum ExtensionSpec {
    /// Data attribute backed by `Doc::user_data` with a default fallback value.
    Default(ExtValue),
    /// Dynamically computed property with a required `getter` and optional `setter`.
    Property {
        /// Getter callback invoked on read.
        getter: ExtGetter,
        /// Optional setter callback invoked on write (`None` makes the property read-only).
        setter: Option<ExtSetter>,
    },
    /// Callable custom method invoked via `Underscore::call`.
    Method(ExtMethod),
}

impl fmt::Debug for ExtensionSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default(v) => f.debug_tuple("Default").field(v).finish(),
            Self::Property { setter, .. } => f
                .debug_struct("Property")
                .field("has_setter", &setter.is_some())
                .finish(),
            Self::Method(_) => f.write_str("Method(<fn>)"),
        }
    }
}

impl ExtensionSpec {
    /// Construct a default-valued extension specification.
    #[must_use]
    pub const fn default_value(value: ExtValue) -> Self {
        Self::Default(value)
    }

    /// Construct a computed property specification from generic callbacks.
    #[must_use]
    pub fn property(getter: ExtGetter, setter: Option<ExtSetter>) -> Self {
        Self::Property { getter, setter }
    }

    /// Construct a callable method specification from a generic callback.
    #[must_use]
    pub fn method(callback: ExtMethod) -> Self {
        Self::Method(callback)
    }

    /// Construct a read-only `Doc` property from a typed closure.
    #[must_use]
    pub fn doc_getter<F>(getter: F) -> Self
    where
        F: Fn(&Doc) -> Result<ExtValue> + Send + Sync + 'static,
    {
        Self::Property {
            getter: Arc::new(move |obj| match obj {
                ExtObject::Doc(doc) => getter(doc),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension getter expects a Doc target",
                ))),
            }),
            setter: None,
        }
    }

    /// Construct a read-write `Doc` property from typed getter and setter closures.
    #[must_use]
    pub fn doc_property<G, S>(getter: G, setter: S) -> Self
    where
        G: Fn(&Doc) -> Result<ExtValue> + Send + Sync + 'static,
        S: Fn(&mut Doc, ExtValue) -> Result<()> + Send + Sync + 'static,
    {
        Self::Property {
            getter: Arc::new(move |obj| match obj {
                ExtObject::Doc(doc) => getter(doc),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension getter expects a Doc target",
                ))),
            }),
            setter: Some(Arc::new(move |obj, val| match obj {
                ExtObjectMut::Doc(doc) => setter(doc, val),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension setter expects a Doc target",
                ))),
            })),
        }
    }

    /// Construct a `Doc` method from a typed closure.
    #[must_use]
    pub fn doc_method<F>(method: F) -> Self
    where
        F: Fn(&Doc, &[ExtValue]) -> Result<ExtValue> + Send + Sync + 'static,
    {
        Self::Method(Arc::new(move |obj, args| match obj {
            ExtObject::Doc(doc) => method(doc, args),
            _ => Err(SpacyError::InvalidInput(String::from(
                "extension method expects a Doc target",
            ))),
        }))
    }

    /// Construct a read-only `Token` property from a typed closure.
    #[must_use]
    pub fn token_getter<F>(getter: F) -> Self
    where
        F: Fn(Token<'_>) -> Result<ExtValue> + Send + Sync + 'static,
    {
        Self::Property {
            getter: Arc::new(move |obj| match obj {
                ExtObject::Token(tok) => getter(tok),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension getter expects a Token target",
                ))),
            }),
            setter: None,
        }
    }

    /// Construct a read-write `Token` property from typed getter and setter closures.
    #[must_use]
    pub fn token_property<G, S>(getter: G, setter: S) -> Self
    where
        G: Fn(Token<'_>) -> Result<ExtValue> + Send + Sync + 'static,
        S: Fn(TokenMut<'_>, ExtValue) -> Result<()> + Send + Sync + 'static,
    {
        Self::Property {
            getter: Arc::new(move |obj| match obj {
                ExtObject::Token(tok) => getter(tok),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension getter expects a Token target",
                ))),
            }),
            setter: Some(Arc::new(move |obj, val| match obj {
                ExtObjectMut::Token(tok) => setter(tok, val),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension setter expects a Token target",
                ))),
            })),
        }
    }

    /// Construct a `Token` method from a typed closure.
    #[must_use]
    pub fn token_method<F>(method: F) -> Self
    where
        F: Fn(Token<'_>, &[ExtValue]) -> Result<ExtValue> + Send + Sync + 'static,
    {
        Self::Method(Arc::new(move |obj, args| match obj {
            ExtObject::Token(tok) => method(tok, args),
            _ => Err(SpacyError::InvalidInput(String::from(
                "extension method expects a Token target",
            ))),
        }))
    }

    /// Construct a read-only `Span` property from a typed closure.
    #[must_use]
    pub fn span_getter<F>(getter: F) -> Self
    where
        F: Fn(Span<'_>) -> Result<ExtValue> + Send + Sync + 'static,
    {
        Self::Property {
            getter: Arc::new(move |obj| match obj {
                ExtObject::Span(span) => getter(span),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension getter expects a Span target",
                ))),
            }),
            setter: None,
        }
    }

    /// Construct a read-write `Span` property from typed getter and setter closures.
    #[must_use]
    pub fn span_property<G, S>(getter: G, setter: S) -> Self
    where
        G: Fn(Span<'_>) -> Result<ExtValue> + Send + Sync + 'static,
        S: Fn(&mut Doc, usize, usize, ExtValue) -> Result<()> + Send + Sync + 'static,
    {
        Self::Property {
            getter: Arc::new(move |obj| match obj {
                ExtObject::Span(span) => getter(span),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension getter expects a Span target",
                ))),
            }),
            setter: Some(Arc::new(move |obj, val| match obj {
                ExtObjectMut::Span { doc, start, end } => setter(doc, start, end, val),
                _ => Err(SpacyError::InvalidInput(String::from(
                    "extension setter expects a Span target",
                ))),
            })),
        }
    }

    /// Construct a `Span` method from a typed closure.
    #[must_use]
    pub fn span_method<F>(method: F) -> Self
    where
        F: Fn(Span<'_>, &[ExtValue]) -> Result<ExtValue> + Send + Sync + 'static,
    {
        Self::Method(Arc::new(move |obj, args| match obj {
            ExtObject::Span(span) => method(span, args),
            _ => Err(SpacyError::InvalidInput(String::from(
                "extension method expects a Span target",
            ))),
        }))
    }
}

/// Explicit per-`Vocab` registry of custom extension attributes (no global singletons).
#[derive(Debug, Default)]
pub struct ExtensionRegistry {
    entries: BTreeMap<(ExtensionTarget, String), ExtensionSpec>,
}

impl ExtensionRegistry {
    /// Create an empty `ExtensionRegistry`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a custom extension `name` for `target`.
    ///
    /// Returns [`SpacyError::Domain`] (`E090`) if `name` is already registered and `force` is `false`.
    pub fn set_extension(
        &mut self,
        target: ExtensionTarget,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        let name = name.into();
        let key = (target, name.clone());
        if !force && self.entries.contains_key(&key) {
            return Err(SpacyError::domain(
                "E090",
                format!(
                    "Extension '{name}' already exists on {}. To overwrite the existing extension, set `force=true`.",
                    target.as_str()
                ),
            ));
        }
        self.entries.insert(key, spec);
        Ok(())
    }

    /// Retrieve a cloned [`ExtensionSpec`] for `(target, name)`.
    ///
    /// Returns [`SpacyError::Domain`] (`E046`) if no matching extension is registered.
    pub fn get_extension(&self, target: ExtensionTarget, name: &str) -> Result<ExtensionSpec> {
        self.entries
            .get(&(target, name.to_string()))
            .cloned()
            .ok_or_else(|| {
                SpacyError::domain(
                    "E046",
                    format!(
                        "Can't retrieve unregistered extension attribute '{name}' on {}.",
                        target.as_str()
                    ),
                )
            })
    }

    /// Retrieve a cloned [`ExtensionSpec`] for a write operation, returning `E047` when unregistered.
    pub(crate) fn get_extension_for_set(
        &self,
        target: ExtensionTarget,
        name: &str,
    ) -> Result<ExtensionSpec> {
        self.entries
            .get(&(target, name.to_string()))
            .cloned()
            .ok_or_else(|| {
                SpacyError::domain(
                    "E047",
                    format!(
                        "Can't assign a value to unregistered extension attribute '{name}' on {}.",
                        target.as_str()
                    ),
                )
            })
    }

    /// Return `true` if an extension named `name` is registered for `target`.
    #[must_use]
    pub fn has_extension(&self, target: ExtensionTarget, name: &str) -> bool {
        self.entries.contains_key(&(target, name.to_string()))
    }

    /// Remove the extension definition for `(target, name)` and return its previous spec.
    ///
    /// Existing values already stored inside `Doc::user_data` are preserved.
    /// Returns [`SpacyError::Domain`] (`E046`) if `name` is not registered.
    pub fn remove_extension(
        &mut self,
        target: ExtensionTarget,
        name: &str,
    ) -> Result<ExtensionSpec> {
        self.entries
            .remove(&(target, name.to_string()))
            .ok_or_else(|| {
                SpacyError::domain(
                    "E046",
                    format!(
                        "Can't remove unregistered extension attribute '{name}' on {}.",
                        target.as_str()
                    ),
                )
            })
    }

    /// Return the total number of registered extensions across all targets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no extensions are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Read-only view for custom extension attributes on a `Doc`, `Token`, or `Span` (replaces `._`).
#[derive(Debug, Clone, Copy)]
pub struct Underscore<'a> {
    object: ExtObject<'a>,
}

impl<'a> Underscore<'a> {
    #[must_use]
    pub(crate) const fn for_doc(doc: &'a Doc) -> Self {
        Self {
            object: ExtObject::Doc(doc),
        }
    }

    #[must_use]
    pub(crate) const fn for_token(token: Token<'a>) -> Self {
        Self {
            object: ExtObject::Token(token),
        }
    }

    #[must_use]
    pub(crate) const fn for_span(span: Span<'a>) -> Self {
        Self {
            object: ExtObject::Span(span),
        }
    }

    const fn target(&self) -> ExtensionTarget {
        match self.object {
            ExtObject::Doc(_) => ExtensionTarget::Doc,
            ExtObject::Token(_) => ExtensionTarget::Token,
            ExtObject::Span(_) => ExtensionTarget::Span,
        }
    }

    const fn doc(&self) -> &'a Doc {
        match self.object {
            ExtObject::Doc(doc) => doc,
            ExtObject::Token(tok) => tok.doc(),
            ExtObject::Span(span) => span.doc(),
        }
    }

    fn user_data_key(&self, name: &str) -> UserDataKey {
        match self.object {
            ExtObject::Doc(_) => UserDataKey::doc_ext(name),
            ExtObject::Token(tok) => UserDataKey::token_ext(name, tok.idx()),
            ExtObject::Span(span) => {
                UserDataKey::span_ext(name, span.start_char(), span.end_char())
            }
        }
    }

    /// Return `true` if an extension named `name` is registered on this object's target kind.
    pub fn has(&self, name: &str) -> Result<bool> {
        self.doc().vocab().has_extension(self.target(), name)
    }

    /// Retrieve the value of extension attribute `name`.
    ///
    /// Returns [`SpacyError::Domain`] (`E046`) if `name` is unregistered.
    pub fn get(&self, name: &str) -> Result<ExtValue> {
        let spec = self.doc().vocab().get_extension(self.target(), name)?;
        match spec {
            ExtensionSpec::Default(default_val) => {
                let key = self.user_data_key(name);
                match self.doc().user_data().get(&key) {
                    Some(stored) => Ok(stored.clone()),
                    None => Ok(default_val),
                }
            }
            ExtensionSpec::Property { getter, .. } => getter(self.object),
            ExtensionSpec::Method(_) => Err(SpacyError::InvalidInput(format!(
                "extension '{name}' is a method; invoke it with call()"
            ))),
        }
    }

    /// Retrieve extension attribute `name` and deserialize it into a strongly typed Rust value `T`.
    pub fn get_as<T: DeserializeOwned>(&self, name: &str) -> Result<T> {
        self.get(name)?.deserialize_as()
    }

    /// Invoke a registered method extension `name` with `args`.
    ///
    /// Returns [`SpacyError::Domain`] (`E046`) if `name` is unregistered.
    pub fn call(&self, name: &str, args: &[ExtValue]) -> Result<ExtValue> {
        let spec = self.doc().vocab().get_extension(self.target(), name)?;
        match spec {
            ExtensionSpec::Method(callback) => callback(self.object, args),
            ExtensionSpec::Default(_) | ExtensionSpec::Property { .. } => Err(
                SpacyError::InvalidInput(format!("extension '{name}' is not a callable method")),
            ),
        }
    }
}

#[derive(Debug)]
enum MutTarget<'a> {
    Doc(&'a mut Doc),
    Token {
        doc: &'a mut Doc,
        i: usize,
    },
    Span {
        doc: &'a mut Doc,
        start: usize,
        end: usize,
    },
}

/// Mutable view for reading and writing custom extension attributes on a `Doc`, `Token`, or `Span`.
#[derive(Debug)]
pub struct UnderscoreMut<'a> {
    target: MutTarget<'a>,
}

impl<'a> UnderscoreMut<'a> {
    #[must_use]
    pub(crate) fn for_doc(doc: &'a mut Doc) -> Self {
        Self {
            target: MutTarget::Doc(doc),
        }
    }

    #[must_use]
    pub(crate) fn for_token(doc: &'a mut Doc, i: usize) -> Self {
        Self {
            target: MutTarget::Token { doc, i },
        }
    }

    #[must_use]
    pub(crate) fn for_span(doc: &'a mut Doc, start: usize, end: usize) -> Self {
        Self {
            target: MutTarget::Span { doc, start, end },
        }
    }

    const fn target_kind(&self) -> ExtensionTarget {
        match &self.target {
            MutTarget::Doc(_) => ExtensionTarget::Doc,
            MutTarget::Token { .. } => ExtensionTarget::Token,
            MutTarget::Span { .. } => ExtensionTarget::Span,
        }
    }

    fn as_readonly(&self) -> Underscore<'_> {
        match &self.target {
            MutTarget::Doc(doc) => Underscore::for_doc(doc),
            MutTarget::Token { doc, i } => Underscore::for_token(Token::new(doc, *i)),
            MutTarget::Span { doc, start, end } => {
                Underscore::for_span(Span::new(doc, *start, *end))
            }
        }
    }

    fn doc_ref(&self) -> &Doc {
        match &self.target {
            MutTarget::Doc(doc) | MutTarget::Token { doc, .. } | MutTarget::Span { doc, .. } => doc,
        }
    }

    fn user_data_key(&self, name: &str) -> UserDataKey {
        self.as_readonly().user_data_key(name)
    }

    /// Return `true` if an extension named `name` is registered on this object's target kind.
    pub fn has(&self, name: &str) -> Result<bool> {
        self.as_readonly().has(name)
    }

    /// Retrieve the value of extension attribute `name`.
    pub fn get(&self, name: &str) -> Result<ExtValue> {
        self.as_readonly().get(name)
    }

    /// Retrieve extension attribute `name` and deserialize it into a strongly typed Rust value `T`.
    pub fn get_as<T: DeserializeOwned>(&self, name: &str) -> Result<T> {
        self.as_readonly().get_as(name)
    }

    /// Invoke a registered method extension `name` with `args`.
    pub fn call(&self, name: &str, args: &[ExtValue]) -> Result<ExtValue> {
        self.as_readonly().call(name, args)
    }

    /// Assign `value` to extension attribute `name`.
    ///
    /// Returns [`SpacyError::Domain`] (`E047`) if `name` is unregistered, or (`E119`)
    /// if `name` is a read-only `Property` (without a setter) or a `Method`.
    pub fn set(&mut self, name: &str, value: ExtValue) -> Result<()> {
        let target_kind = self.target_kind();
        let spec = self
            .doc_ref()
            .vocab()
            .get_extension_for_set(target_kind, name)?;
        match spec {
            ExtensionSpec::Default(_) => {
                let key = self.user_data_key(name);
                let doc = match &mut self.target {
                    MutTarget::Doc(doc)
                    | MutTarget::Token { doc, .. }
                    | MutTarget::Span { doc, .. } => &mut **doc,
                };
                doc.user_data_mut().insert(key, value);
                Ok(())
            }
            ExtensionSpec::Property {
                setter: Some(setter),
                ..
            } => {
                let obj_mut = match &mut self.target {
                    MutTarget::Doc(doc) => ExtObjectMut::Doc(doc),
                    MutTarget::Token { doc, i } => ExtObjectMut::Token(TokenMut::new(doc, *i)),
                    MutTarget::Span { doc, start, end } => ExtObjectMut::Span {
                        doc,
                        start: *start,
                        end: *end,
                    },
                };
                setter(obj_mut, value)
            }
            ExtensionSpec::Property { setter: None, .. } | ExtensionSpec::Method(_) => {
                Err(SpacyError::domain(
                    "E119",
                    format!(
                        "Cannot set extension attribute '{name}' on {} because it has no setter.",
                        target_kind.as_str()
                    ),
                ))
            }
        }
    }

    /// Serialize `value` into [`ExtValue`] and assign it to extension attribute `name`.
    pub fn set_serializable<T: Serialize>(&mut self, name: &str, value: &T) -> Result<()> {
        let ext_val = ExtValue::from_serializable(value)?;
        self.set(name, ext_val)
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::vocab::Vocab;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct CustomMeta {
        source: String,
        confidence: f64,
        labels: Vec<String>,
    }

    #[test]
    fn ext_value_bytes_vs_array_roundtrip_and_lookup_conversion() {
        let bin = ExtValue::Bytes(vec![1, 2, 3]);
        let arr = ExtValue::Array(vec![ExtValue::Int(1), ExtValue::Int(2), ExtValue::Int(3)]);

        let bin_raw = msgpack_dumps(&bin).unwrap();
        let arr_raw = msgpack_dumps(&arr).unwrap();
        assert_eq!(msgpack_loads::<ExtValue>(&bin_raw).unwrap(), bin);
        assert_eq!(msgpack_loads::<ExtValue>(&arr_raw).unwrap(), arr);
        assert_ne!(bin_raw, arr_raw);

        // LookupValue interop: Bytes fails explicitly without silent fallback.
        let lv = LookupValue::String(String::from("hello"));
        let ev: ExtValue = lv.clone().into();
        assert_eq!(LookupValue::try_from(ev).unwrap(), lv);
        assert!(LookupValue::try_from(bin).is_err());
    }

    #[test]
    fn extensions_default_property_method_char_offsets_and_error_codes() {
        let vocab = Arc::new(Vocab::new());

        // Default, read-only Property, read-write Property, Method.
        Doc::set_extension(
            &vocab,
            "meta",
            ExtensionSpec::default_value(ExtValue::Null),
            false,
        )
        .unwrap();
        // Duplicate with force=false -> E090
        assert_eq!(
            Doc::set_extension(
                &vocab,
                "meta",
                ExtensionSpec::default_value(ExtValue::Bool(true)),
                false,
            )
            .unwrap_err()
            .code(),
            Some("E090")
        );
        // Overwrite with force=true succeeds
        Doc::set_extension(
            &vocab,
            "meta",
            ExtensionSpec::default_value(ExtValue::Bool(false)),
            true,
        )
        .unwrap();

        Token::set_extension(
            &vocab,
            "is_shout",
            ExtensionSpec::token_getter(|tok| Ok(ExtValue::Bool(tok.is_upper()))),
            false,
        )
        .unwrap();
        Token::set_extension(
            &vocab,
            "note",
            ExtensionSpec::default_value(ExtValue::String(String::from("none"))),
            false,
        )
        .unwrap();
        Span::set_extension(
            &vocab,
            "tag_val",
            ExtensionSpec::default_value(ExtValue::Int(0)),
            false,
        )
        .unwrap();
        Doc::set_extension(
            &vocab,
            "scale_len",
            ExtensionSpec::doc_method(|doc, args| {
                let factor = match args.first() {
                    Some(ExtValue::Int(n)) => *n,
                    _ => 1,
                };
                Ok(ExtValue::Int(doc.len() as i64 * factor))
            }),
            false,
        )
        .unwrap();
        Doc::set_extension(
            &vocab,
            "score_prop",
            ExtensionSpec::doc_property(
                |doc| {
                    Ok(doc
                        .cats()
                        .get("score")
                        .copied()
                        .map_or(ExtValue::Null, ExtValue::Float))
                },
                |doc, val| match val {
                    ExtValue::Float(v) => {
                        doc.cats_mut().insert(String::from("score"), v);
                        Ok(())
                    }
                    _ => Err(SpacyError::InvalidInput(String::from("expected Float"))),
                },
            ),
            false,
        )
        .unwrap();

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["안녕", "WORLD", "🦀"],
            Some(&[true, true, false]),
        )
        .unwrap();

        // Read/write default with custom struct serialization
        let custom = CustomMeta {
            source: String::from("unit-test"),
            confidence: 0.99,
            labels: vec![String::from("A"), String::from("B")],
        };
        doc.ext_mut().set_serializable("meta", &custom).unwrap();
        assert_eq!(doc.ext().get_as::<CustomMeta>("meta").unwrap(), custom);

        // Read-write property & method
        doc.ext_mut()
            .set("score_prop", ExtValue::Float(0.75))
            .unwrap();
        assert_eq!(doc.ext().get("score_prop").unwrap(), ExtValue::Float(0.75));
        assert_eq!(
            doc.ext().call("scale_len", &[ExtValue::Int(10)]).unwrap(),
            ExtValue::Int(30)
        );

        // Token & Span extensions use character offsets in user_data (STOP-0 ruling #6).
        // "안녕 WORLD 🦀" -> token 1 ("WORLD") starts at char 3, ends at char 8.
        assert_eq!(
            doc.get(1).unwrap().ext().get("is_shout").unwrap(),
            ExtValue::Bool(true)
        );
        doc.token_mut(1)
            .unwrap()
            .ext_mut()
            .set("note", ExtValue::String(String::from("hi")))
            .unwrap();
        assert_eq!(
            doc.user_data().get(&UserDataKey::token_ext("note", 3)),
            Some(&ExtValue::String(String::from("hi")))
        );

        doc.span_ext_mut(1, 3)
            .unwrap()
            .set("tag_val", ExtValue::Int(42))
            .unwrap();
        assert_eq!(
            doc.user_data()
                .get(&UserDataKey::span_ext("tag_val", 3, 10)),
            Some(&ExtValue::Int(42))
        );
        assert_eq!(
            doc.slice(1, 3).unwrap().ext().get("tag_val").unwrap(),
            ExtValue::Int(42)
        );

        // Error codes: E046 unregistered get/remove, E047 unregistered set, E119 non-writable set.
        assert_eq!(doc.ext().get("missing").unwrap_err().code(), Some("E046"));
        assert_eq!(
            doc.ext_mut()
                .set("missing", ExtValue::Null)
                .unwrap_err()
                .code(),
            Some("E047")
        );
        assert_eq!(
            doc.token_mut(1)
                .unwrap()
                .ext_mut()
                .set("is_shout", ExtValue::Bool(false))
                .unwrap_err()
                .code(),
            Some("E119")
        );
        assert_eq!(
            doc.ext_mut()
                .set("scale_len", ExtValue::Int(1))
                .unwrap_err()
                .code(),
            Some("E119")
        );

        // remove_extension removes definition but preserves existing doc.user_data!
        Doc::remove_extension(&vocab, "meta").unwrap();
        assert!(!Doc::has_extension(&vocab, "meta").unwrap());
        assert!(doc.user_data().contains_key(&UserDataKey::doc_ext("meta")));
        assert_eq!(
            Doc::remove_extension(&vocab, "meta").unwrap_err().code(),
            Some("E046")
        );
    }

    #[test]
    fn vocab_extension_isolation_and_multithreaded_access() {
        let vocab_a = Arc::new(Vocab::new());
        let vocab_b = Arc::new(Vocab::new());

        vocab_a
            .set_doc_extension(
                "only_a",
                ExtensionSpec::default_value(ExtValue::Int(1)),
                false,
            )
            .unwrap();
        assert!(vocab_a.has_doc_extension("only_a").unwrap());
        assert!(!vocab_b.has_doc_extension("only_a").unwrap());

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let v = Arc::clone(&vocab_a);
            handles.push(thread::spawn(move || {
                let name = format!("thread_ext_{tid}");
                v.set_token_extension(
                    &name,
                    ExtensionSpec::default_value(ExtValue::Int(tid as i64)),
                    false,
                )
                .unwrap();
                let doc = Doc::from_words(Arc::clone(&v), &["rust"], None).unwrap();
                assert_eq!(
                    doc.get(0).unwrap().ext().get(&name).unwrap(),
                    ExtValue::Int(tid as i64)
                );
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
