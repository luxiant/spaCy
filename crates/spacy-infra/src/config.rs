//! spaCy-compatible `.cfg` configuration system replacing `confection`.
//!
//! Provides a pure safe Rust `.cfg` parser and serializer, backend-isolated
//! neutral data types ([`Config`], [`ConfigSection`], [`ConfigValue`]),
//! variable interpolation, recursive merging, dot-path overrides, `serde`-based
//! schema validation, and bottom-up `@` registry block resolution via
//! [`RegistryHub`].

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Result, SpacyError};
use crate::registry::{FactoryOutput, RegistryHub};

// DD:DQ-24 — Parse spaCy .cfg syntax in pure safe Rust with internal serde_json literal parsing.
// DD:DQ-25 — Expose backend-isolated Config, ConfigSection, and ConfigValue data models with serde validation.
// DD:DQ-26 — Support variable interpolation, recursive merge, overrides, and bottom-up registry resolution.
// DD:rej:reflection-fill-config — Use Default + Serialize structs with Config::merge instead of runtime signature reflection.

const POSITIONAL_ARGS_SEGMENT: &str = "*";

/// Backend-isolated configuration value enum.
// DD:DQ-25 — Isolate serde_json::Value behind a neutral 7-variant ConfigValue enum.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigValue {
    /// Null literal (`null` or `None`).
    Null,
    /// Boolean literal (`true`/`false` or `True`/`False`).
    Bool(bool),
    /// Signed 64-bit integer value.
    Int(i64),
    /// 64-bit floating-point value.
    Float(f64),
    /// UTF-8 string value (including uninterpolated `${...}` references).
    String(String),
    /// Ordered sequence of configuration values.
    Array(Vec<ConfigValue>),
    /// Nested configuration section or inline JSON object.
    Section(ConfigSection),
}

/// Deterministically ordered key-value mapping representing a configuration section.
// DD:DQ-25 — Back ConfigSection with BTreeMap for deterministic serialization and schema conversion.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConfigSection {
    entries: BTreeMap<String, ConfigValue>,
}

impl ConfigSection {
    /// Create an empty configuration section.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert `value` under `key`, returning any previous value.
    pub fn insert(&mut self, key: impl Into<String>, value: ConfigValue) -> Option<ConfigValue> {
        self.entries.insert(key.into(), value)
    }

    /// Return a shared reference to the value stored under `key`.
    pub fn get(&self, key: &str) -> Option<&ConfigValue> {
        self.entries.get(key)
    }

    /// Return a mutable reference to the value stored under `key`.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut ConfigValue> {
        self.entries.get_mut(key)
    }

    /// Remove and return the value stored under `key`.
    pub fn remove(&mut self, key: &str) -> Option<ConfigValue> {
        self.entries.remove(key)
    }

    /// Return `true` if `key` exists in this section.
    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Return a shared reference to the underlying ordered entries map.
    pub fn entries(&self) -> &BTreeMap<String, ConfigValue> {
        &self.entries
    }

    /// Iterate over keys in deterministic ascending order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Return the number of entries in this section.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if this section has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Deserialize and validate this section into a strongly typed `serde` schema `T`.
    // DD:DQ-25 — Provide type-safe schema validation via internal serde_json conversion.
    pub fn deserialize_as<T: DeserializeOwned>(&self) -> Result<T> {
        let json_val = section_to_json(self)?;
        serde_json::from_value(json_val)
            .map_err(|err| SpacyError::Config(format!("failed to deserialize section: {err}")))
    }

    /// Convert a `Serialize` configuration struct into a [`ConfigSection`].
    ///
    /// Returns [`SpacyError::Config`] if `value` does not serialize as a JSON object.
    // DD:DQ-25 — Support struct-backed default config construction without exposing serde_json.
    // DD:rej:reflection-fill-config — Construct default config sections statically via Serialize.
    pub fn from_serializable<T: Serialize>(value: &T) -> Result<Self> {
        let json_val = serde_json::to_value(value).map_err(|err| {
            SpacyError::Config(format!("failed to serialize config struct: {err}"))
        })?;
        match json_val {
            serde_json::Value::Object(map) => json_object_to_section(map),
            _ => Err(SpacyError::Config(String::from(
                "top-level serializable value must be a JSON object to build a ConfigSection",
            ))),
        }
    }
}

/// Top-level spaCy `.cfg` configuration document.
// DD:DQ-24 — Parse and serialize spaCy v3 .cfg documents deterministically.
// DD:DQ-25 — Own a root ConfigSection mapping top-level section names to ConfigValue::Section.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Config {
    root: ConfigSection,
}

impl FromStr for Config {
    type Err = SpacyError;

    fn from_str(s: &str) -> Result<Self> {
        Config::from_str(s)
    }
}

impl Config {
    /// Create an empty [`Config`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a spaCy `.cfg` string without automatically running variable interpolation.
    // DD:DQ-24 — Pure safe Rust .cfg parser with line-numbered diagnostics and JSON literal support.
    // Inherent `from_str` is intentionally provided alongside `std::str::FromStr` to preserve
    // Python `confection`'s `Config.from_str` API surface (DQ-25).
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(input: &str) -> Result<Self> {
        parse_cfg(input)
    }

    /// Load and parse a spaCy `.cfg` file from `path`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_str(&content)
    }

    /// Serialize this configuration to a deterministic `.cfg` string.
    // DD:DQ-24 — Deterministic BTreeMap-ordered .cfg serialization preserving roundtrip equality.
    pub fn to_str(&self) -> Result<String> {
        serialize_cfg(self)
    }

    /// Write this configuration to `path` as UTF-8 `.cfg` text.
    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let rendered = self.to_str()?;
        std::fs::write(path, rendered)?;
        Ok(())
    }

    /// Return a shared reference to the root [`ConfigSection`].
    pub fn root(&self) -> &ConfigSection {
        &self.root
    }

    /// Return a mutable reference to the root [`ConfigSection`].
    pub fn root_mut(&mut self) -> &mut ConfigSection {
        &mut self.root
    }

    /// Look up a nested [`ConfigSection`] by dot-separated path (for example `"components.tok2vec.model"`).
    pub fn get_section(&self, path: &str) -> Result<&ConfigSection> {
        let segments = split_dotted_path(path)?;
        let mut current = &self.root;
        for segment in segments {
            match current.get(segment) {
                Some(ConfigValue::Section(sub)) => current = sub,
                Some(_) => {
                    return Err(SpacyError::Config(format!(
                        "path '{path}' encountered non-section value at '{segment}'"
                    )));
                }
                None => {
                    return Err(SpacyError::Config(format!(
                        "section path '{path}' not found (missing '{segment}')"
                    )));
                }
            }
        }
        Ok(current)
    }

    /// Look up a [`ConfigValue`] by dot-separated path (for example `"training.dropout"`).
    pub fn get_value(&self, path: &str) -> Result<&ConfigValue> {
        let segments = split_dotted_path(path)?;
        let mut current = &self.root;
        for segment in &segments[..segments.len() - 1] {
            match current.get(segment) {
                Some(ConfigValue::Section(sub)) => current = sub,
                Some(_) => {
                    return Err(SpacyError::Config(format!(
                        "path '{path}' encountered non-section value at '{segment}'"
                    )));
                }
                None => {
                    return Err(SpacyError::Config(format!(
                        "value path '{path}' not found (missing section '{segment}')"
                    )));
                }
            }
        }
        let leaf = segments[segments.len() - 1];
        current.get(leaf).ok_or_else(|| {
            SpacyError::Config(format!("value path '{path}' not found (missing '{leaf}')"))
        })
    }

    /// Resolve all `${...}` variable references and `$$` escapes, returning a new [`Config`].
    // DD:DQ-26 — Preserve types for standalone references, format scalars in templates, and reject cycles.
    pub fn interpolate(&self) -> Result<Config> {
        let mut visiting = Vec::new();
        let resolved_root = interpolate_section(&self.root, &self.root, &[], &mut visiting)?;
        Ok(Config {
            root: resolved_root,
        })
    }

    /// Deep-merge `updates` over `self`, using `self` as defaults and `updates` as overrides.
    ///
    /// When a section in `updates` declares an `@` registry key that differs from
    /// `self` (or when `self` has no `@` key in that section), the `updates`
    /// section replaces `self`'s section outright without mixing old keys.
    // DD:DQ-26 — Recursive merge aligned with confection precedence (self = defaults, updates = priority).
    pub fn merge(&self, updates: &Config) -> Result<Config> {
        let merged_root = merge_sections(&self.root, &updates.root)?;
        Ok(Config { root: merged_root })
    }

    /// Apply dot-separated key-value overrides to existing sections in `self`.
    ///
    /// Returns [`SpacyError::Config`] without modifying `self` if any path is
    /// empty, lacks a section prefix, references a missing section, or collides
    /// with a non-section value.
    // DD:DQ-26 — Apply dot-path overrides atomically with strict section existence validation.
    pub fn apply_overrides(&mut self, overrides: &BTreeMap<String, ConfigValue>) -> Result<()> {
        let mut staged = self.root.clone();
        for (path, value) in overrides {
            let segments = split_dotted_path(path)?;
            if segments.len() < 2 {
                return Err(SpacyError::Config(format!(
                    "override path '{path}' must include at least one section and key"
                )));
            }
            let mut current = &mut staged;
            for (idx, segment) in segments[..segments.len() - 1].iter().enumerate() {
                match current.get_mut(segment) {
                    Some(ConfigValue::Section(sub)) => current = sub,
                    Some(_) => {
                        return Err(SpacyError::Config(format!(
                            "override path '{path}' collides with non-section value at '{segment}'"
                        )));
                    }
                    None => {
                        let missing_prefix = segments[..=idx].join(".");
                        return Err(SpacyError::Config(format!(
                            "override section '{missing_prefix}' does not exist for path '{path}'"
                        )));
                    }
                }
            }
            let leaf = segments[segments.len() - 1];
            current.insert(leaf.to_string(), value.clone());
        }
        self.root = staged;
        Ok(())
    }

    /// Interpolate variables and resolve all `@` registry blocks bottom-up using `hub`.
    // DD:DQ-26 — Perform interpolation followed by bottom-up @ block instantiation.
    pub fn resolve(&self, hub: &RegistryHub) -> Result<ResolvedConfig> {
        let interpolated = self.interpolate()?;
        let top_at_keys: Vec<&str> = interpolated
            .root
            .keys()
            .filter(|k| k.starts_with('@'))
            .collect();
        if !top_at_keys.is_empty() {
            return Err(SpacyError::Config(format!(
                "top-level config cannot declare '@' registry reference(s): {}",
                top_at_keys.join(", ")
            )));
        }

        let mut resolved_entries = BTreeMap::new();
        for (key, value) in interpolated.root.entries {
            let node = match value {
                ConfigValue::Section(sub) => resolve_section(sub, hub, &key)?,
                other => ResolvedNode::Value(other),
            };
            resolved_entries.insert(key, node);
        }
        Ok(ResolvedConfig {
            root: ResolvedSection {
                entries: resolved_entries,
            },
        })
    }
}

/// Node stored inside a [`ResolvedSection`] after [`Config::resolve`].
// DD:DQ-26 — Represent plain values, nested resolved sections, or instantiated factory objects.
pub enum ResolvedNode {
    /// Plain configuration value (scalar or array).
    Value(ConfigValue),
    /// Nested section without an `@` factory reference.
    Section(ResolvedSection),
    /// Object instantiated by a [`RegistryHub`] factory.
    Object(FactoryOutput),
}

impl fmt::Debug for ResolvedNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(val) => f.debug_tuple("Value").field(val).finish(),
            Self::Section(sec) => f.debug_tuple("Section").field(sec).finish(),
            Self::Object(_) => f.debug_tuple("Object").field(&"<FactoryOutput>").finish(),
        }
    }
}

/// Mapping of keys to [`ResolvedNode`] values passed into [`RegistryHub`] factories.
// DD:DQ-26 — Carry resolved child values, sections, and instantiated factory objects.
#[derive(Debug, Default)]
pub struct ResolvedSection {
    entries: BTreeMap<String, ResolvedNode>,
}

impl ResolvedSection {
    /// Create an empty [`ResolvedSection`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Convert a plain [`ConfigSection`] into a [`ResolvedSection`] recursively.
    pub fn from_config_section(section: ConfigSection) -> Self {
        let mut entries = BTreeMap::new();
        for (key, value) in section.entries {
            let node = match value {
                ConfigValue::Section(sub) => ResolvedNode::Section(Self::from_config_section(sub)),
                other => ResolvedNode::Value(other),
            };
            entries.insert(key, node);
        }
        Self { entries }
    }

    /// Return a shared reference to a plain [`ConfigValue`] stored under `key`.
    pub fn get_value(&self, key: &str) -> Option<&ConfigValue> {
        match self.entries.get(key) {
            Some(ResolvedNode::Value(val)) => Some(val),
            _ => None,
        }
    }

    /// Return a shared reference to a nested [`ResolvedSection`] stored under `key`.
    pub fn get_section(&self, key: &str) -> Option<&ResolvedSection> {
        match self.entries.get(key) {
            Some(ResolvedNode::Section(sec)) => Some(sec),
            _ => None,
        }
    }

    /// Borrow a resolved factory object under `key` downcast to `&T`.
    pub fn get_object_as<T: Any + Send + Sync>(&self, key: &str) -> Result<&T> {
        match self.entries.get(key) {
            Some(ResolvedNode::Object(obj)) => obj.downcast_ref::<T>().ok_or_else(|| {
                SpacyError::Registry(format!(
                    "type mismatch for resolved object '{key}': expected '{}'",
                    std::any::type_name::<T>()
                ))
            }),
            Some(_) => Err(SpacyError::Config(format!(
                "entry '{key}' is not a resolved factory object"
            ))),
            None => Err(SpacyError::Config(format!(
                "resolved object entry '{key}' not found"
            ))),
        }
    }

    /// Take ownership of a resolved factory object under `key` downcast to `T`.
    ///
    /// Leaves the entry untouched if it is missing, not an object, or fails
    /// type checking.
    pub fn take_object_as<T: Any + Send + Sync>(&mut self, key: &str) -> Result<T> {
        match self.entries.get(key) {
            Some(ResolvedNode::Object(obj)) => {
                if !obj.is::<T>() {
                    return Err(SpacyError::Registry(format!(
                        "type mismatch taking resolved object '{key}': expected '{}'",
                        std::any::type_name::<T>()
                    )));
                }
            }
            Some(_) => {
                return Err(SpacyError::Config(format!(
                    "entry '{key}' is not a resolved factory object"
                )));
            }
            None => {
                return Err(SpacyError::Config(format!(
                    "resolved object entry '{key}' not found"
                )));
            }
        }

        match self.entries.remove(key) {
            Some(ResolvedNode::Object(obj)) => match obj.downcast::<T>() {
                Ok(boxed) => Ok(*boxed),
                Err(_) => Err(SpacyError::Internal(format!(
                    "validated downcast failed for resolved object '{key}'"
                ))),
            },
            _ => Err(SpacyError::Internal(format!(
                "validated resolved object '{key}' disappeared before removal"
            ))),
        }
    }

    /// Deserialize the non-object parameter entries of this section into `T`.
    ///
    /// Resolved factory [`ResolvedNode::Object`] entries are omitted so factories
    /// can deserialize scalar and nested data parameters independently of
    /// `take_object_as` call order.
    pub fn deserialize_params<T: DeserializeOwned>(&self) -> Result<T> {
        let data_section = resolved_section_to_config_section(self);
        data_section.deserialize_as()
    }

    /// Iterate over keys in ascending lexicographical order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Return the number of entries in this resolved section.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if this resolved section has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Top-level result produced by [`Config::resolve`].
// DD:DQ-26 — Expose typed dot-path accessors over the resolved configuration tree.
#[derive(Debug, Default)]
pub struct ResolvedConfig {
    root: ResolvedSection,
}

impl ResolvedConfig {
    /// Return a shared reference to the root [`ResolvedSection`].
    pub fn root(&self) -> &ResolvedSection {
        &self.root
    }

    /// Look up a [`ResolvedSection`] by dot-separated path.
    pub fn get_section(&self, path: &str) -> Result<&ResolvedSection> {
        let segments = split_dotted_path(path)?;
        let mut current = &self.root;
        for segment in segments {
            match current.entries.get(segment) {
                Some(ResolvedNode::Section(sub)) => current = sub,
                Some(_) => {
                    return Err(SpacyError::Config(format!(
                        "resolved path '{path}' encountered non-section node at '{segment}'"
                    )));
                }
                None => {
                    return Err(SpacyError::Config(format!(
                        "resolved section path '{path}' not found (missing '{segment}')"
                    )));
                }
            }
        }
        Ok(current)
    }

    /// Look up a plain [`ConfigValue`] by dot-separated path.
    pub fn get_value(&self, path: &str) -> Result<&ConfigValue> {
        let (parent, leaf) = self.navigate_parent(path)?;
        match parent.entries.get(leaf) {
            Some(ResolvedNode::Value(val)) => Ok(val),
            Some(_) => Err(SpacyError::Config(format!(
                "resolved path '{path}' is not a plain ConfigValue"
            ))),
            None => Err(SpacyError::Config(format!(
                "resolved value path '{path}' not found (missing '{leaf}')"
            ))),
        }
    }

    /// Borrow a resolved factory object by dot-separated path downcast to `&T`.
    pub fn get_object_as<T: Any + Send + Sync>(&self, path: &str) -> Result<&T> {
        let (parent, leaf) = self.navigate_parent(path)?;
        parent.get_object_as::<T>(leaf)
    }

    fn navigate_parent<'a>(&self, path: &'a str) -> Result<(&ResolvedSection, &'a str)> {
        let segments = split_dotted_path(path)?;
        let mut current = &self.root;
        for segment in &segments[..segments.len() - 1] {
            match current.entries.get(*segment) {
                Some(ResolvedNode::Section(sub)) => current = sub,
                Some(_) => {
                    return Err(SpacyError::Config(format!(
                        "resolved path '{path}' encountered non-section node at '{segment}'"
                    )));
                }
                None => {
                    return Err(SpacyError::Config(format!(
                        "resolved path '{path}' not found (missing section '{segment}')"
                    )));
                }
            }
        }
        Ok((current, segments[segments.len() - 1]))
    }
}

// ---------------------------------------------------------------------------
// Internal parsing helpers
// ---------------------------------------------------------------------------

struct RawSection {
    name: String,
    line_no: usize,
    entries: Vec<RawEntry>,
    seen_keys: BTreeSet<String>,
}

struct RawEntry {
    key: String,
    value: String,
    line_no: usize,
}

fn parse_cfg(input: &str) -> Result<Config> {
    let mut raw_sections: Vec<RawSection> = Vec::new();
    let mut declared_sections: BTreeSet<String> = BTreeSet::new();

    for (idx, line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }

        let is_indented = line.starts_with(' ') || line.starts_with('\t');
        if is_indented {
            let Some(section) = raw_sections.last_mut() else {
                return Err(SpacyError::Config(format!(
                    "line {line_no}: indented continuation line appears before any section header"
                )));
            };
            let Some(entry) = section.entries.last_mut() else {
                return Err(SpacyError::Config(format!(
                    "line {line_no}: indented continuation line has no preceding key in section '[{}]'",
                    section.name
                )));
            };
            if !entry.value.is_empty() {
                entry.value.push('\n');
            }
            entry.value.push_str(trimmed);
            continue;
        }

        if trimmed.starts_with('[') {
            if !trimmed.ends_with(']') {
                return Err(SpacyError::Config(format!(
                    "line {line_no}: unclosed section header '{trimmed}'"
                )));
            }
            let header = &trimmed[1..trimmed.len() - 1];
            if header.trim().is_empty() || header.contains('[') || header.contains(']') {
                return Err(SpacyError::Config(format!(
                    "line {line_no}: invalid section header '{trimmed}'"
                )));
            }
            for seg in header.split('.') {
                if seg.is_empty() || seg.trim() != seg {
                    return Err(SpacyError::Config(format!(
                        "line {line_no}: invalid empty or whitespace segment in section header '[{header}]'"
                    )));
                }
            }
            if !declared_sections.insert(header.to_string()) {
                return Err(SpacyError::Config(format!(
                    "line {line_no}: duplicate section header '[{header}]'"
                )));
            }
            raw_sections.push(RawSection {
                name: header.to_string(),
                line_no,
                entries: Vec::new(),
                seen_keys: BTreeSet::new(),
            });
            continue;
        }

        let Some(section) = raw_sections.last_mut() else {
            return Err(SpacyError::Config(format!(
                "line {line_no}: key-value entry appears before any section header"
            )));
        };

        let Some(eq_pos) = line.find('=') else {
            return Err(SpacyError::Config(format!(
                "line {line_no}: expected '=' in key-value assignment"
            )));
        };
        let key = line[..eq_pos].trim();
        let value = line[eq_pos + 1..].trim();
        if key.is_empty() {
            return Err(SpacyError::Config(format!(
                "line {line_no}: empty key name in section '[{}]'",
                section.name
            )));
        }
        if !section.seen_keys.insert(key.to_string()) {
            return Err(SpacyError::Config(format!(
                "line {line_no}: duplicate key '{key}' in section '[{}]'",
                section.name
            )));
        }
        section.entries.push(RawEntry {
            key: key.to_string(),
            value: value.to_string(),
            line_no,
        });
    }

    // Validate parent sections exist for dotted headers (with '*' implicit exception).
    for section in &raw_sections {
        let parts: Vec<&str> = section.name.split('.').collect();
        for i in 1..parts.len() {
            if parts[i - 1] == POSITIONAL_ARGS_SEGMENT {
                continue;
            }
            let parent_parts = &parts[..i];
            let parent = parent_parts.join(".");
            if !declared_sections.contains(&parent)
                && !parent_parts.contains(&POSITIONAL_ARGS_SEGMENT)
            {
                return Err(SpacyError::Config(format!(
                    "line {}: parent section '[{parent}]' is not defined for section '[{}]'",
                    section.line_no, section.name
                )));
            }
        }
    }

    // Validate that no explicit key in a section conflicts with a child subsection name.
    for section in &raw_sections {
        let prefix = format!("{}.", section.name);
        for other in &declared_sections {
            if let Some(rest) = other.strip_prefix(&prefix) {
                let first_child = match rest.split('.').next() {
                    Some(seg) => seg,
                    None => continue,
                };
                if section.seen_keys.contains(first_child) {
                    return Err(SpacyError::Config(format!(
                        "line {}: key '{first_child}' in section '[{}]' conflicts with subsection '[{other}]'",
                        section.line_no, section.name
                    )));
                }
            }
        }
    }

    // Phase 1: Build nested section skeleton in ascending depth order.
    let mut section_indices: Vec<usize> = (0..raw_sections.len()).collect();
    section_indices.sort_by_key(|&i| raw_sections[i].name.split('.').count());

    let mut root = ConfigSection::new();
    for &idx in &section_indices {
        let section = &raw_sections[idx];
        let parts: Vec<&str> = section.name.split('.').collect();
        let mut current = &mut root;
        for part in parts {
            if !current.contains_key(part) {
                current.insert(part.to_string(), ConfigValue::Section(ConfigSection::new()));
            }
            match current.get_mut(part) {
                Some(ConfigValue::Section(sub)) => current = sub,
                _ => {
                    return Err(SpacyError::Config(format!(
                        "line {}: section '[{}]' conflicts with non-section entry '{part}'",
                        section.line_no, section.name
                    )));
                }
            }
        }
    }

    // Phase 2: Parse and populate key-value entries for every declared section.
    for &idx in &section_indices {
        let section = &raw_sections[idx];
        let parts: Vec<&str> = section.name.split('.').collect();
        let mut current = &mut root;
        for part in parts {
            match current.get_mut(part) {
                Some(ConfigValue::Section(sub)) => current = sub,
                _ => {
                    return Err(SpacyError::Internal(format!(
                        "missing skeleton section '[{}]'",
                        section.name
                    )));
                }
            }
        }
        for entry in &section.entries {
            let parsed = parse_raw_value(&entry.value, &entry.key, entry.line_no)?;
            current.insert(entry.key.clone(), parsed);
        }
    }

    Ok(Config { root })
}

fn parse_raw_value(raw_value: &str, key: &str, line_no: usize) -> Result<ConfigValue> {
    let raw = raw_value.trim();
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(json_val) => json_to_config_value(json_val),
        Err(err) => {
            if raw.starts_with('"') || raw.starts_with('[') || raw.starts_with('{') {
                return Err(SpacyError::Config(format!(
                    "line {line_no}: malformed JSON literal for key '{key}': {err}"
                )));
            }
            match raw {
                "True" => Ok(ConfigValue::Bool(true)),
                "False" => Ok(ConfigValue::Bool(false)),
                "None" => Ok(ConfigValue::Null),
                _ => Ok(ConfigValue::String(raw.to_string())),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal serialization helpers
// ---------------------------------------------------------------------------

fn serialize_cfg(config: &Config) -> Result<String> {
    let mut blocks: Vec<String> = Vec::new();
    for (top_key, top_val) in config.root.entries() {
        let ConfigValue::Section(section) = top_val else {
            return Err(SpacyError::Config(format!(
                "top-level entry '{top_key}' must be a section for .cfg serialization"
            )));
        };
        if !is_valid_header_segment(top_key) {
            return Err(SpacyError::Config(format!(
                "top-level section name '{top_key}' is not a valid .cfg header segment"
            )));
        }
        let path = vec![top_key.as_str()];
        serialize_section(&path, section, &mut blocks)?;
    }
    Ok(blocks.join("\n\n"))
}

fn serialize_section(
    path: &[&str],
    section: &ConfigSection,
    blocks: &mut Vec<String>,
) -> Result<()> {
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!("[{}]", path.join(".")));

    let mut child_sections: Vec<(&str, &ConfigSection)> = Vec::new();
    for (key, value) in section.entries() {
        match value {
            ConfigValue::Section(sub) if is_valid_header_segment(key) => {
                child_sections.push((key.as_str(), sub));
            }
            _ => {
                let rendered = format_cfg_value(value)?;
                lines.push(format!("{key} = {rendered}"));
            }
        }
    }
    blocks.push(lines.join("\n"));

    for (child_key, child_section) in child_sections {
        let mut child_path = path.to_vec();
        child_path.push(child_key);
        serialize_section(&child_path, child_section, blocks)?;
    }
    Ok(())
}

fn is_valid_header_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg.trim() == seg
        && !seg.contains('.')
        && !seg.contains('[')
        && !seg.contains(']')
        && !seg.chars().any(char::is_whitespace)
}

fn format_cfg_value(value: &ConfigValue) -> Result<String> {
    match value {
        ConfigValue::String(s) => {
            if is_exact_single_var_ref(s) {
                Ok(s.clone())
            } else {
                let dumped = serde_json::to_string(s).map_err(|err| {
                    SpacyError::Config(format!("failed to serialize string value: {err}"))
                })?;
                Ok(escape_cfg_dollars(&dumped))
            }
        }
        ConfigValue::Null => Ok(String::from("null")),
        ConfigValue::Bool(b) => Ok(if *b {
            String::from("true")
        } else {
            String::from("false")
        }),
        ConfigValue::Int(i) => Ok(i.to_string()),
        ConfigValue::Float(f) => {
            if !f.is_finite() {
                return Err(SpacyError::Config(format!(
                    "cannot serialize non-finite float value: {f}"
                )));
            }
            serde_json::to_string(f).map_err(|err| {
                SpacyError::Config(format!("failed to serialize float value: {err}"))
            })
        }
        ConfigValue::Array(_) | ConfigValue::Section(_) => {
            let json_val = config_value_to_json(value)?;
            let dumped = serde_json::to_string(&json_val).map_err(|err| {
                SpacyError::Config(format!("failed to serialize JSON value: {err}"))
            })?;
            Ok(escape_cfg_dollars(&dumped))
        }
    }
}

fn is_exact_single_var_ref(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("${") else {
        return false;
    };
    let Some(expr) = rest.strip_suffix('}') else {
        return false;
    };
    !expr.contains('}') && is_valid_var_expr(expr)
}

fn escape_cfg_dollars(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '$' {
            match chars.peek() {
                Some('{') => out.push('$'),
                _ => out.push_str("$$"),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Internal interpolation helpers
// ---------------------------------------------------------------------------

enum InterpToken {
    Literal(String),
    VarRef(String),
}

fn interpolate_section(
    root: &ConfigSection,
    section: &ConfigSection,
    section_path: &[String],
    visiting: &mut Vec<Vec<String>>,
) -> Result<ConfigSection> {
    let mut out = ConfigSection::new();
    for (key, value) in section.entries() {
        let mut entry_path = section_path.to_vec();
        entry_path.push(key.clone());
        let resolved = interpolate_value(root, value, section_path, &entry_path, visiting)?;
        out.insert(key.clone(), resolved);
    }
    Ok(out)
}

fn interpolate_value(
    root: &ConfigSection,
    value: &ConfigValue,
    current_section: &[String],
    current_path: &[String],
    visiting: &mut Vec<Vec<String>>,
) -> Result<ConfigValue> {
    match value {
        ConfigValue::String(s) => {
            interpolate_string(root, s, current_section, current_path, visiting)
        }
        ConfigValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(interpolate_value(
                    root,
                    item,
                    current_section,
                    current_path,
                    visiting,
                )?);
            }
            Ok(ConfigValue::Array(out))
        }
        ConfigValue::Section(sub) => {
            let resolved = interpolate_section(root, sub, current_path, visiting)?;
            Ok(ConfigValue::Section(resolved))
        }
        ConfigValue::Null | ConfigValue::Bool(_) | ConfigValue::Int(_) | ConfigValue::Float(_) => {
            Ok(value.clone())
        }
    }
}

fn interpolate_string(
    root: &ConfigSection,
    input: &str,
    current_section: &[String],
    current_path: &[String],
    visiting: &mut Vec<Vec<String>>,
) -> Result<ConfigValue> {
    if !input.contains('$') {
        return Ok(ConfigValue::String(input.to_string()));
    }

    let tokens = tokenize_interpolation(input)?;
    if tokens.len() == 1
        && let InterpToken::VarRef(expr) = &tokens[0]
    {
        return resolve_var_ref(root, expr, current_section, current_path, visiting);
    }

    let mut rendered = String::new();
    for token in tokens {
        match token {
            InterpToken::Literal(lit) => rendered.push_str(&lit),
            InterpToken::VarRef(expr) => {
                let target = resolve_var_ref(root, &expr, current_section, current_path, visiting)?;
                match target {
                    ConfigValue::String(v) => rendered.push_str(&v),
                    ConfigValue::Int(v) => rendered.push_str(&v.to_string()),
                    ConfigValue::Float(v) => rendered.push_str(&v.to_string()),
                    ConfigValue::Bool(v) => {
                        rendered.push_str(if v { "true" } else { "false" });
                    }
                    ConfigValue::Null => {
                        return Err(SpacyError::Config(format!(
                            "cannot interpolate null value '${{{expr}}}' inside a string template"
                        )));
                    }
                    ConfigValue::Array(_) => {
                        return Err(SpacyError::Config(format!(
                            "cannot interpolate array value '${{{expr}}}' inside a string template"
                        )));
                    }
                    ConfigValue::Section(_) => {
                        return Err(SpacyError::Config(format!(
                            "cannot interpolate section '${{{expr}}}' inside a string template"
                        )));
                    }
                }
            }
        }
    }
    Ok(ConfigValue::String(rendered))
}

fn tokenize_interpolation(input: &str) -> Result<Vec<InterpToken>> {
    let mut tokens: Vec<InterpToken> = Vec::new();
    let mut literal = String::new();
    let mut idx = 0;
    let bytes = input.as_bytes();

    while idx < bytes.len() {
        if bytes[idx] == b'$' {
            if idx + 1 >= bytes.len() {
                return Err(SpacyError::Config(format!(
                    "unescaped trailing '$' in '{input}'; use '$$' for a literal dollar sign"
                )));
            }
            match bytes[idx + 1] {
                b'$' => {
                    literal.push('$');
                    idx += 2;
                }
                b'{' => {
                    if !literal.is_empty() {
                        tokens.push(InterpToken::Literal(std::mem::take(&mut literal)));
                    }
                    let rest = &input[idx + 2..];
                    let Some(close_rel) = rest.find('}') else {
                        return Err(SpacyError::Config(format!(
                            "unclosed variable reference in '{input}'"
                        )));
                    };
                    let expr = &rest[..close_rel];
                    if !is_valid_var_expr(expr) {
                        return Err(SpacyError::Config(format!(
                            "invalid variable reference '${{{expr}}}' in '{input}'"
                        )));
                    }
                    tokens.push(InterpToken::VarRef(expr.to_string()));
                    idx += 2 + close_rel + 1;
                }
                _ => {
                    return Err(SpacyError::Config(format!(
                        "unescaped '$' must be followed by '$' or '{{' in '{input}'"
                    )));
                }
            }
        } else {
            let Some(ch) = input[idx..].chars().next() else {
                break;
            };
            literal.push(ch);
            idx += ch.len_utf8();
        }
    }

    if !literal.is_empty() {
        tokens.push(InterpToken::Literal(literal));
    }
    Ok(tokens)
}

fn is_valid_var_expr(expr: &str) -> bool {
    if expr.is_empty() || expr.contains('$') || expr.contains('{') || expr.contains('}') {
        return false;
    }
    if expr.chars().any(char::is_whitespace) {
        return false;
    }
    let normalized = expr.replace(':', ".");
    normalized.split('.').all(|seg| !seg.is_empty())
}

fn resolve_var_ref(
    root: &ConfigSection,
    expr: &str,
    current_section: &[String],
    current_path: &[String],
    visiting: &mut Vec<Vec<String>>,
) -> Result<ConfigValue> {
    let normalized = expr.replace(':', ".");
    let parts: Vec<String> = normalized.split('.').map(String::from).collect();

    let target_path = if parts.len() == 1 {
        let mut same_sec_path = current_section.to_vec();
        same_sec_path.push(parts[0].clone());
        let top_path = vec![parts[0].clone()];

        if same_sec_path != current_path && lookup_raw_value(root, &same_sec_path).is_some() {
            same_sec_path
        } else if lookup_raw_value(root, &top_path).is_some() {
            top_path
        } else if same_sec_path == current_path {
            // Direct self-reference when no top-level section with the same name exists.
            same_sec_path
        } else {
            return Err(SpacyError::Config(format!(
                "undefined variable reference '${{{expr}}}'"
            )));
        }
    } else if lookup_raw_value(root, &parts).is_some() {
        parts
    } else {
        return Err(SpacyError::Config(format!(
            "undefined variable reference '${{{expr}}}'"
        )));
    };

    let current_path_vec = current_path.to_vec();
    let pushed_current = if visiting.is_empty() && !current_path_vec.is_empty() {
        visiting.push(current_path_vec);
        true
    } else {
        false
    };

    if visiting.contains(&target_path) {
        let mut chain: Vec<String> = visiting.iter().map(|p| p.join(".")).collect();
        chain.push(target_path.join("."));
        if pushed_current {
            visiting.pop();
        }
        return Err(SpacyError::Config(format!(
            "circular variable reference detected: {}",
            chain.join(" -> ")
        )));
    }

    let Some(raw_target) = lookup_raw_value(root, &target_path) else {
        if pushed_current {
            visiting.pop();
        }
        return Err(SpacyError::Config(format!(
            "undefined variable reference '${{{expr}}}'"
        )));
    };

    visiting.push(target_path.clone());
    let target_section = &target_path[..target_path.len() - 1];
    let result = interpolate_value(root, raw_target, target_section, &target_path, visiting);
    visiting.pop();
    if pushed_current {
        visiting.pop();
    }
    result
}

fn lookup_raw_value<'a>(root: &'a ConfigSection, path: &[String]) -> Option<&'a ConfigValue> {
    if path.is_empty() {
        return None;
    }
    let mut current = root;
    for segment in &path[..path.len() - 1] {
        match current.get(segment) {
            Some(ConfigValue::Section(sub)) => current = sub,
            _ => return None,
        }
    }
    current.get(&path[path.len() - 1])
}

// ---------------------------------------------------------------------------
// Internal merge & resolution helpers
// ---------------------------------------------------------------------------

fn merge_sections(defaults: &ConfigSection, updates: &ConfigSection) -> Result<ConfigSection> {
    let def_reg = find_single_registry_key(defaults)?;
    let upd_reg = find_single_registry_key(updates)?;

    if let Some((upd_key, upd_val)) = upd_reg {
        let same_factory = match def_reg {
            Some((def_key, def_val)) => def_key == upd_key && def_val == upd_val,
            None => false,
        };
        if !same_factory {
            return Ok(updates.clone());
        }
    }

    let mut merged = defaults.clone();
    for (key, upd_val) in updates.entries() {
        match (merged.get(key), upd_val) {
            (Some(ConfigValue::Section(def_sub)), ConfigValue::Section(upd_sub)) => {
                let merged_sub = merge_sections(def_sub, upd_sub)?;
                merged.insert(key.clone(), ConfigValue::Section(merged_sub));
            }
            _ => {
                merged.insert(key.clone(), upd_val.clone());
            }
        }
    }
    Ok(merged)
}

fn find_single_registry_key(section: &ConfigSection) -> Result<Option<(&str, &ConfigValue)>> {
    let mut found: Option<(&str, &ConfigValue)> = None;
    let mut duplicates: Vec<&str> = Vec::new();
    for (key, val) in section.entries() {
        if key.starts_with('@') {
            match found {
                None => found = Some((key.as_str(), val)),
                Some((first_key, _)) => {
                    if duplicates.is_empty() {
                        duplicates.push(first_key);
                    }
                    duplicates.push(key.as_str());
                }
            }
        }
    }
    if !duplicates.is_empty() {
        return Err(SpacyError::Config(format!(
            "section contains multiple '@' registry keys: {}",
            duplicates.join(", ")
        )));
    }
    Ok(found)
}

fn resolve_section(section: ConfigSection, hub: &RegistryHub, path: &str) -> Result<ResolvedNode> {
    let mut at_entries: Vec<(String, ConfigValue)> = Vec::new();
    let mut resolved_entries: BTreeMap<String, ResolvedNode> = BTreeMap::new();

    for (key, value) in section.entries {
        if key.starts_with('@') {
            at_entries.push((key, value));
            continue;
        }
        let child_path = format!("{path}.{key}");
        let node = match value {
            ConfigValue::Section(sub) => resolve_section(sub, hub, &child_path)?,
            other => ResolvedNode::Value(other),
        };
        resolved_entries.insert(key, node);
    }

    if at_entries.len() > 1 {
        let names: Vec<&str> = at_entries.iter().map(|(k, _)| k.as_str()).collect();
        return Err(SpacyError::Config(format!(
            "section '{path}' declares multiple '@' registry keys: {}",
            names.join(", ")
        )));
    }

    if let Some((at_key, at_val)) = at_entries.into_iter().next() {
        let namespace = &at_key[1..];
        if namespace.trim().is_empty() {
            return Err(SpacyError::Config(format!(
                "section '{path}' has an empty '@' registry namespace"
            )));
        }
        let ConfigValue::String(factory_name) = at_val else {
            return Err(SpacyError::Config(format!(
                "registry key '{at_key}' in section '{path}' must map to a non-empty string"
            )));
        };
        if factory_name.trim().is_empty() {
            return Err(SpacyError::Config(format!(
                "registry key '{at_key}' in section '{path}' must not be empty"
            )));
        }
        let output = hub.resolve(
            namespace,
            &factory_name,
            ResolvedSection {
                entries: resolved_entries,
            },
        )?;
        Ok(ResolvedNode::Object(output))
    } else {
        Ok(ResolvedNode::Section(ResolvedSection {
            entries: resolved_entries,
        }))
    }
}

fn resolved_section_to_config_section(section: &ResolvedSection) -> ConfigSection {
    let mut out = ConfigSection::new();
    for (key, node) in &section.entries {
        match node {
            ResolvedNode::Value(val) => {
                out.insert(key.clone(), val.clone());
            }
            ResolvedNode::Section(sub) => {
                out.insert(
                    key.clone(),
                    ConfigValue::Section(resolved_section_to_config_section(sub)),
                );
            }
            ResolvedNode::Object(_) => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Internal JSON conversion & path utilities
// ---------------------------------------------------------------------------

fn split_dotted_path(path: &str) -> Result<Vec<&str>> {
    if path.is_empty() {
        return Err(SpacyError::Config(String::from(
            "configuration path must not be empty",
        )));
    }
    let segments: Vec<&str> = path.split('.').collect();
    for segment in &segments {
        if segment.trim().is_empty() {
            return Err(SpacyError::Config(format!(
                "configuration path '{path}' contains an empty segment"
            )));
        }
    }
    Ok(segments)
}

fn section_to_json(section: &ConfigSection) -> Result<serde_json::Value> {
    let mut map = serde_json::Map::new();
    for (key, value) in section.entries() {
        map.insert(key.clone(), config_value_to_json(value)?);
    }
    Ok(serde_json::Value::Object(map))
}

fn config_value_to_json(value: &ConfigValue) -> Result<serde_json::Value> {
    match value {
        ConfigValue::Null => Ok(serde_json::Value::Null),
        ConfigValue::Bool(b) => Ok(serde_json::Value::Bool(*b)),
        ConfigValue::Int(i) => Ok(serde_json::Value::Number(serde_json::Number::from(*i))),
        ConfigValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .ok_or_else(|| {
                SpacyError::Config(format!(
                    "non-finite float cannot be represented as JSON: {f}"
                ))
            }),
        ConfigValue::String(s) => Ok(serde_json::Value::String(s.clone())),
        ConfigValue::Array(items) => {
            let mut arr = Vec::with_capacity(items.len());
            for item in items {
                arr.push(config_value_to_json(item)?);
            }
            Ok(serde_json::Value::Array(arr))
        }
        ConfigValue::Section(sub) => section_to_json(sub),
    }
}

fn json_object_to_section(
    map: serde_json::Map<String, serde_json::Value>,
) -> Result<ConfigSection> {
    let mut section = ConfigSection::new();
    for (key, value) in map {
        section.insert(key, json_to_config_value(value)?);
    }
    Ok(section)
}

fn json_to_config_value(value: serde_json::Value) -> Result<ConfigValue> {
    match value {
        serde_json::Value::Null => Ok(ConfigValue::Null),
        serde_json::Value::Bool(b) => Ok(ConfigValue::Bool(b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(ConfigValue::Int(i))
            } else if let Some(f) = n.as_f64() {
                Ok(ConfigValue::Float(f))
            } else {
                Err(SpacyError::Config(format!(
                    "JSON number out of i64/f64 range: {n}"
                )))
            }
        }
        serde_json::Value::String(s) => Ok(ConfigValue::String(s)),
        serde_json::Value::Array(items) => {
            let mut arr = Vec::with_capacity(items.len());
            for item in items {
                arr.push(json_to_config_value(item)?);
            }
            Ok(ConfigValue::Array(arr))
        }
        serde_json::Value::Object(map) => Ok(ConfigValue::Section(json_object_to_section(map)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn config_and_resolved_types_satisfy_send_and_sync() {
        assert_send_sync::<Config>();
        assert_send_sync::<ConfigSection>();
        assert_send_sync::<ConfigValue>();
        assert_send_sync::<ResolvedConfig>();
        assert_send_sync::<ResolvedSection>();
        assert_send_sync::<ResolvedNode>();
    }

    #[test]
    fn parse_and_roundtrip_nested_comments_multiline_literals_and_special_keys() {
        let input = r#"
# Top-level paths section
[paths]
train = null
dev = None
lang = en
flag_py_true = True
flag_py_false = False
quoted_py_literal = "True"
; Semicolon comment inside section

[nlp]
pipeline = [
    "tok2vec",
    "tagger"
  ]
batch_size = 1000
dropout = 0.15
enabled = true
disabled = false

[nlp.tokenizer]
@tokenizers = "spacy.Tokenizer.v1"

[nlp.tokenizer.*.first]
pattern = "[A-Z]+"

[nlp.tokenizer.*.second]
pattern = "[0-9]+"
"#;

        let cfg = Config::from_str(input).unwrap();
        assert_eq!(cfg.get_value("paths.train").unwrap(), &ConfigValue::Null);
        assert_eq!(cfg.get_value("paths.dev").unwrap(), &ConfigValue::Null);
        assert_eq!(
            cfg.get_value("paths.lang").unwrap(),
            &ConfigValue::String(String::from("en"))
        );
        assert_eq!(
            cfg.get_value("paths.flag_py_true").unwrap(),
            &ConfigValue::Bool(true)
        );
        assert_eq!(
            cfg.get_value("paths.flag_py_false").unwrap(),
            &ConfigValue::Bool(false)
        );
        assert_eq!(
            cfg.get_value("paths.quoted_py_literal").unwrap(),
            &ConfigValue::String(String::from("True"))
        );
        assert_eq!(
            cfg.get_value("nlp.pipeline").unwrap(),
            &ConfigValue::Array(vec![
                ConfigValue::String(String::from("tok2vec")),
                ConfigValue::String(String::from("tagger")),
            ])
        );
        assert_eq!(
            cfg.get_value("nlp.batch_size").unwrap(),
            &ConfigValue::Int(1000)
        );
        assert_eq!(
            cfg.get_value("nlp.dropout").unwrap(),
            &ConfigValue::Float(0.15)
        );
        assert_eq!(
            cfg.get_value("nlp.tokenizer.@tokenizers").unwrap(),
            &ConfigValue::String(String::from("spacy.Tokenizer.v1"))
        );
        assert_eq!(
            cfg.get_value("nlp.tokenizer.*.first.pattern").unwrap(),
            &ConfigValue::String(String::from("[A-Z]+"))
        );
        assert_eq!(
            cfg.get_value("nlp.tokenizer.*.second.pattern").unwrap(),
            &ConfigValue::String(String::from("[0-9]+"))
        );

        let dumped = cfg.to_str().unwrap();
        let reparsed = Config::from_str(&dumped).unwrap();
        assert_eq!(reparsed, cfg);

        // FromStr trait works identically.
        let via_trait: Config = dumped.parse().unwrap();
        assert_eq!(via_trait, cfg);
    }

    #[test]
    fn parser_rejects_structural_and_malformed_literal_errors() {
        // Key before any section header.
        assert!(matches!(
            Config::from_str("x = 1\n[a]\ny = 2"),
            Err(SpacyError::Config(_))
        ));
        // Unclosed header, empty header, empty segments, duplicate header.
        assert!(matches!(
            Config::from_str("[unclosed\nx = 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[]\nx = 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a..b]\nx = 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[.a]\nx = 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a.]\nx = 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a]\nx = 1\n[a]\ny = 2"),
            Err(SpacyError::Config(_))
        ));
        // Missing '=' / empty key / duplicate key.
        assert!(matches!(
            Config::from_str("[a]\nmissing_equals"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a]\n= 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a]\nx = 1\nx = 2"),
            Err(SpacyError::Config(_))
        ));
        // Missing parent section for dotted header.
        assert!(matches!(
            Config::from_str("[a.b]\nx = 1"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a]\nx = 1\n[a.b.c]\ny = 2"),
            Err(SpacyError::Config(_))
        ));
        // Key conflicting with subsection name.
        assert!(matches!(
            Config::from_str("[a]\nb = 1\n[a.b]\nc = 2"),
            Err(SpacyError::Config(_))
        ));
        // Malformed JSON literals starting with ", [, or { must NOT fall back to String.
        assert!(matches!(
            Config::from_str("[a]\nx = \"unterminated"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a]\nx = [1, 2"),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            Config::from_str("[a]\nx = {\"k\": 1"),
            Err(SpacyError::Config(_))
        ));
    }

    #[test]
    fn spacy_v3_default_and_component_config_compatibility() {
        let spacy_cfg = r#"
[paths]
train = "corpus/train.spacy"
dev = null
vectors = null

[system]
seed = 0
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger"]
disabled = []
batch_size = 1000

[nlp.tokenizer]
@tokenizers = "spacy.Tokenizer.v1"

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.Tok2Vec.v2"

[components.tok2vec.model.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = ${components.tok2vec.model.encode.width}
attrs = ["NORM", "PREFIX", "SUFFIX", "SHAPE"]
rows = [5000, 1000, 2500, 2500]
include_static_vectors = false

[components.tok2vec.model.encode]
@architectures = "spacy.MaxoutWindowEncoder.v2"
width = 96
depth = 4
window_size = 1
maxout_pieces = 3

[components.tagger]
factory = "tagger"
scorer = {"@scorers":"spacy.tagger_scorer.v1"}

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = ${components.tok2vec.model.encode.width}

[training]
seed = ${system.seed}
gpu_allocator = ${system.gpu_allocator}
dropout = 0.1
eps = 1e-8
score_weights = {}

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${paths.train}
"#;

        let parsed = Config::from_str(spacy_cfg).unwrap();
        let interpolated = parsed.interpolate().unwrap();

        assert_eq!(
            interpolated
                .get_value("components.tok2vec.model.embed.width")
                .unwrap(),
            &ConfigValue::Int(96)
        );
        assert_eq!(
            interpolated
                .get_value("components.tagger.model.tok2vec.width")
                .unwrap(),
            &ConfigValue::Int(96)
        );
        assert_eq!(
            interpolated.get_value("training.seed").unwrap(),
            &ConfigValue::Int(0)
        );
        assert_eq!(
            interpolated.get_value("training.gpu_allocator").unwrap(),
            &ConfigValue::Null
        );
        assert_eq!(
            interpolated.get_value("corpora.train.path").unwrap(),
            &ConfigValue::String(String::from("corpus/train.spacy"))
        );
        assert_eq!(
            interpolated
                .get_value("components.tagger.scorer.@scorers")
                .unwrap(),
            &ConfigValue::String(String::from("spacy.tagger_scorer.v1"))
        );

        let roundtrip = Config::from_str(&parsed.to_str().unwrap()).unwrap();
        assert_eq!(roundtrip, parsed);
    }

    #[test]
    fn interpolation_preserves_types_supports_colon_same_section_dollar_escape_and_rejects_errors()
    {
        let cfg = Config::from_str(
            r#"
[defaults]
int_val = 42
float_val = 2.5
bool_val = true
null_val = null
arr_val = [1, 2, 3]
str_val = "spacy"

[target]
a_int = ${defaults.int_val}
a_colon = ${defaults:float_val}
a_bool = ${defaults.bool_val}
a_null = ${defaults.null_val}
a_arr = ${defaults.arr_val}
a_section = ${defaults}
same_src = 7
same_ref = ${same_src}
chain_1 = ${target.same_ref}
chain_2 = ${target:chain_1}
template = "name=${defaults.str_val}, n=${defaults.int_val}, f=${defaults.float_val}, ok=${defaults.bool_val}"
price = "$$100"
mixed_dollar = "$$${defaults.int_val}"
"#,
        )
        .unwrap();

        let interp = cfg.interpolate().unwrap();
        assert_eq!(
            interp.get_value("target.a_int").unwrap(),
            &ConfigValue::Int(42)
        );
        assert_eq!(
            interp.get_value("target.a_colon").unwrap(),
            &ConfigValue::Float(2.5)
        );
        assert_eq!(
            interp.get_value("target.a_bool").unwrap(),
            &ConfigValue::Bool(true)
        );
        assert_eq!(
            interp.get_value("target.a_null").unwrap(),
            &ConfigValue::Null
        );
        assert_eq!(
            interp.get_value("target.a_arr").unwrap(),
            &ConfigValue::Array(vec![
                ConfigValue::Int(1),
                ConfigValue::Int(2),
                ConfigValue::Int(3),
            ])
        );
        assert_eq!(
            interp.get_section("target.a_section").unwrap(),
            interp.get_section("defaults").unwrap()
        );
        assert_eq!(
            interp.get_value("target.same_ref").unwrap(),
            &ConfigValue::Int(7)
        );
        assert_eq!(
            interp.get_value("target.chain_2").unwrap(),
            &ConfigValue::Int(7)
        );
        assert_eq!(
            interp.get_value("target.template").unwrap(),
            &ConfigValue::String(String::from("name=spacy, n=42, f=2.5, ok=true"))
        );
        assert_eq!(
            interp.get_value("target.price").unwrap(),
            &ConfigValue::String(String::from("$100"))
        );
        assert_eq!(
            interp.get_value("target.mixed_dollar").unwrap(),
            &ConfigValue::String(String::from("$42"))
        );

        // to_str reverse-escapes literal '$' back into '$$' so re-parse + interpolate roundtrips.
        let serialized = interp.to_str().unwrap();
        assert!(serialized.contains("price = \"$$100\""));
        let reparsed_interp = Config::from_str(&serialized)
            .unwrap()
            .interpolate()
            .unwrap();
        assert_eq!(reparsed_interp, interp);

        // Circular reference fails.
        let cyclic = Config::from_str("[a]\nx = ${b.y}\n[b]\ny = ${a.x}").unwrap();
        assert!(matches!(cyclic.interpolate(), Err(SpacyError::Config(_))));

        // Direct self-reference fails.
        let self_ref = Config::from_str("[a]\nx = ${x}").unwrap();
        assert!(matches!(self_ref.interpolate(), Err(SpacyError::Config(_))));

        // Undefined path fails.
        let undef = Config::from_str("[a]\nx = ${missing.key}").unwrap();
        assert!(matches!(undef.interpolate(), Err(SpacyError::Config(_))));

        // Null, array, and section inside string templates fail.
        let null_in_str = Config::from_str("[a]\nn = null\nx = \"val=${a.n}\"").unwrap();
        assert!(matches!(
            null_in_str.interpolate(),
            Err(SpacyError::Config(_))
        ));

        let arr_in_str = Config::from_str("[a]\nl = [1, 2]\nx = \"val=${a.l}\"").unwrap();
        assert!(matches!(
            arr_in_str.interpolate(),
            Err(SpacyError::Config(_))
        ));

        let sec_in_str = Config::from_str("[a]\nk = 1\n[b]\nx = \"val=${a}\"").unwrap();
        assert!(matches!(
            sec_in_str.interpolate(),
            Err(SpacyError::Config(_))
        ));

        // Bare '$' and unclosed '${' fail.
        let bare_dollar = Config::from_str("[a]\nx = \"$100\"").unwrap();
        assert!(matches!(
            bare_dollar.interpolate(),
            Err(SpacyError::Config(_))
        ));

        let unclosed = Config::from_str("[a]\nx = \"${a.b\"").unwrap();
        assert!(matches!(unclosed.interpolate(), Err(SpacyError::Config(_))));
    }

    #[test]
    fn merge_precedence_and_at_block_replacement() {
        // self = defaults, updates = priority.
        let defaults = Config::from_str(
            r#"
[training]
dropout = 0.1
max_epochs = 10

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.001
beta1 = 0.9

[components]

[components.scorer]
@scorers = "old.v1"
old_param = 5

[components.plain]
legacy_key = true
"#,
        )
        .unwrap();

        let updates = Config::from_str(
            r#"
[training]
dropout = 0.25

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.0005

[components]

[components.scorer]
@scorers = "new.v1"
new_param = 9

[components.plain]
@misc = "fresh.v1"
x = 1
"#,
        )
        .unwrap();

        let merged = defaults.merge(&updates).unwrap();
        assert_eq!(
            merged.get_value("training.dropout").unwrap(),
            &ConfigValue::Float(0.25)
        );
        assert_eq!(
            merged.get_value("training.max_epochs").unwrap(),
            &ConfigValue::Int(10)
        );
        // Same @ factory merges remaining keys from defaults.
        assert_eq!(
            merged.get_value("training.optimizer.learn_rate").unwrap(),
            &ConfigValue::Float(0.0005)
        );
        assert_eq!(
            merged.get_value("training.optimizer.beta1").unwrap(),
            &ConfigValue::Float(0.9)
        );
        // Different @ factory replaces section completely without mixing old_param.
        let scorer = merged.get_section("components.scorer").unwrap();
        assert_eq!(
            scorer.get("@scorers"),
            Some(&ConfigValue::String(String::from("new.v1")))
        );
        assert_eq!(scorer.get("new_param"), Some(&ConfigValue::Int(9)));
        assert_eq!(scorer.get("old_param"), None);
        // @ factory in updates when defaults had no @ key replaces completely.
        let plain = merged.get_section("components.plain").unwrap();
        assert_eq!(
            plain.get("@misc"),
            Some(&ConfigValue::String(String::from("fresh.v1")))
        );
        assert_eq!(plain.get("x"), Some(&ConfigValue::Int(1)));
        assert_eq!(plain.get("legacy_key"), None);
    }

    #[test]
    fn apply_overrides_updates_existing_sections_and_rejects_missing_or_colliding_paths() {
        let mut cfg = Config::from_str(
            r#"
[training]
max_epochs = 5
dropout = 0.1
"#,
        )
        .unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert(String::from("training.max_epochs"), ConfigValue::Int(20));
        cfg.apply_overrides(&overrides).unwrap();
        assert_eq!(
            cfg.get_value("training.max_epochs").unwrap(),
            &ConfigValue::Int(20)
        );

        // Missing section must error without auto-creating intermediate sections.
        let mut bad_missing = BTreeMap::new();
        bad_missing.insert(String::from("nonexistent.key"), ConfigValue::Int(1));
        assert!(matches!(
            cfg.apply_overrides(&bad_missing),
            Err(SpacyError::Config(_))
        ));
        assert!(cfg.get_section("nonexistent").is_err());

        // Scalar collision must error.
        let mut bad_collision = BTreeMap::new();
        bad_collision.insert(String::from("training.dropout.sub"), ConfigValue::Int(1));
        assert!(matches!(
            cfg.apply_overrides(&bad_collision),
            Err(SpacyError::Config(_))
        ));

        // Top-level key without section dot must error.
        let mut bad_top = BTreeMap::new();
        bad_top.insert(String::from("training"), ConfigValue::Int(1));
        assert!(matches!(
            cfg.apply_overrides(&bad_top),
            Err(SpacyError::Config(_))
        ));
    }

    #[test]
    fn default_serialize_merge_and_deserialize_schema_roundtrip() {
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        struct TrainingSchema {
            dropout: f64,
            max_epochs: i64,
            use_averages: bool,
        }

        impl Default for TrainingSchema {
            fn default() -> Self {
                Self {
                    dropout: 0.1,
                    max_epochs: 10,
                    use_averages: false,
                }
            }
        }

        let default_section = ConfigSection::from_serializable(&TrainingSchema::default()).unwrap();
        let mut base = Config::new();
        base.root_mut()
            .insert("training", ConfigValue::Section(default_section));

        let user_partial = Config::from_str("[training]\nmax_epochs = 25\n").unwrap();
        let merged = base.merge(&user_partial).unwrap();
        let validated: TrainingSchema = merged
            .get_section("training")
            .unwrap()
            .deserialize_as()
            .unwrap();
        assert_eq!(
            validated,
            TrainingSchema {
                dropout: 0.1,
                max_epochs: 25,
                use_averages: false,
            }
        );

        // Non-object serializable value is rejected.
        assert!(matches!(
            ConfigSection::from_serializable(&42_i32),
            Err(SpacyError::Config(_))
        ));
    }

    #[test]
    fn resolve_bottom_up_nested_and_inline_at_blocks() {
        #[derive(Debug, PartialEq)]
        struct EmbedLayer {
            width: i64,
        }

        #[derive(Debug, PartialEq)]
        struct EncodeLayer {
            width: i64,
            depth: i64,
        }

        #[derive(Debug, PartialEq)]
        struct Scorer {
            kind: String,
        }

        #[derive(Debug, PartialEq)]
        struct Tok2VecModel {
            embed: EmbedLayer,
            encode: EncodeLayer,
            scorer: Scorer,
            label: String,
        }

        #[derive(Deserialize)]
        struct ModelParams {
            label: String,
        }

        let mut hub = RegistryHub::new();
        hub.register("architectures", "embed.v1", |args| {
            let width = match args.get_value("width") {
                Some(ConfigValue::Int(w)) => *w,
                _ => {
                    return Err(SpacyError::Config(String::from("missing int width")));
                }
            };
            Ok(Box::new(EmbedLayer { width }))
        })
        .unwrap();

        hub.register("architectures", "encode.v1", |args| {
            let width = match args.get_value("width") {
                Some(ConfigValue::Int(w)) => *w,
                _ => {
                    return Err(SpacyError::Config(String::from("missing int width")));
                }
            };
            let depth = match args.get_value("depth") {
                Some(ConfigValue::Int(d)) => *d,
                _ => {
                    return Err(SpacyError::Config(String::from("missing int depth")));
                }
            };
            Ok(Box::new(EncodeLayer { width, depth }))
        })
        .unwrap();

        hub.register("scorers", "basic.v1", |_args| {
            Ok(Box::new(Scorer {
                kind: String::from("basic"),
            }))
        })
        .unwrap();

        hub.register("architectures", "tok2vec.v1", |mut args| {
            let params: ModelParams = args.deserialize_params()?;
            let embed = args.take_object_as::<EmbedLayer>("embed")?;
            let encode = args.take_object_as::<EncodeLayer>("encode")?;
            let scorer = args.take_object_as::<Scorer>("scorer")?;
            Ok(Box::new(Tok2VecModel {
                embed,
                encode,
                scorer,
                label: params.label,
            }))
        })
        .unwrap();

        let cfg = Config::from_str(
            r#"
[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "tok2vec.v1"
label = "shared"
scorer = {"@scorers": "basic.v1"}

[components.tok2vec.model.embed]
@architectures = "embed.v1"
width = ${components.tok2vec.model.encode.width}

[components.tok2vec.model.encode]
@architectures = "encode.v1"
width = 128
depth = 4
"#,
        )
        .unwrap();

        let resolved = cfg.resolve(&hub).unwrap();
        assert_eq!(
            resolved.get_value("components.tok2vec.factory").unwrap(),
            &ConfigValue::String(String::from("tok2vec"))
        );
        let model = resolved
            .get_object_as::<Tok2VecModel>("components.tok2vec.model")
            .unwrap();
        assert_eq!(
            model,
            &Tok2VecModel {
                embed: EmbedLayer { width: 128 },
                encode: EncodeLayer {
                    width: 128,
                    depth: 4,
                },
                scorer: Scorer {
                    kind: String::from("basic"),
                },
                label: String::from("shared"),
            }
        );

        // Duplicate '@' keys in a single section are rejected.
        let dup_at = Config::from_str(
            r#"
[bad]
@architectures = "embed.v1"
@scorers = "basic.v1"
"#,
        )
        .unwrap();
        assert!(matches!(dup_at.resolve(&hub), Err(SpacyError::Config(_))));

        // Unregistered factory returns Registry error.
        let unknown_factory = Config::from_str(
            r#"
[bad]
@architectures = "unknown.v9"
"#,
        )
        .unwrap();
        assert!(matches!(
            unknown_factory.resolve(&hub),
            Err(SpacyError::Registry(_))
        ));
    }

    #[test]
    fn file_roundtrip_writes_and_reads_cfg() {
        let cfg =
            Config::from_str("[paths]\ntrain = \"data.spacy\"\n[system]\nseed = 42\n").unwrap();
        let tmp_path = std::env::temp_dir().join(format!(
            "spacy_infra_config_test_{}.cfg",
            std::process::id()
        ));
        cfg.to_file(&tmp_path).unwrap();
        let loaded = Config::from_file(&tmp_path).unwrap();
        assert_eq!(loaded, cfg);
        std::fs::remove_file(&tmp_path).unwrap();
    }
}
