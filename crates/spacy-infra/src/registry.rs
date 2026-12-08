//! Explicit, pure safe Rust registry primitives replacing `catalogue`.
//!
//! Provides two complementary layers without linker-section magic or `unsafe`
//! code:
//! - [`Registry<T>`] for strongly typed, hierarchically namespaced entries.
//! - [`RegistryHub`] for dynamic configuration-driven factory instantiation
//!   returning type-erased [`FactoryOutput`] objects.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;

use crate::config::ResolvedSection;
use crate::error::{Result, SpacyError};

// DD:DQ-21 — Implement explicit safe Rust registries over BTreeMap without linker-section crates.
// DD:DQ-22 — Provide strongly typed Registry<T> alongside dynamic FactoryFn RegistryHub.
// DD:DQ-23 — Keep external mutability (&mut self), Send + Sync bounds, and explicit overwrite semantics.
// DD:rej:catalogue-entry-points — Omit dynamic runtime entry_points plugin discovery.

/// Type-erased, thread-safe object produced by a [`RegistryHub`] factory.
// DD:DQ-22 — Represent dynamically constructed objects from @ registry blocks.
pub type FactoryOutput = Box<dyn Any + Send + Sync>;

/// Factory closure registered inside a [`RegistryHub`].
// DD:DQ-22 — Accept a resolved configuration section and construct a FactoryOutput.
pub type FactoryFn = Box<dyn Fn(ResolvedSection) -> Result<FactoryOutput> + Send + Sync>;

/// Strongly typed, deterministically ordered registry under a hierarchical namespace.
// DD:DQ-21 — Store registry entries in a deterministic BTreeMap without global linker state.
// DD:DQ-22 — Provide compile-time type safety for homogeneous registry namespaces.
// DD:DQ-23 — Use external mutability (&mut self) with automatic Send + Sync derivation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registry<T> {
    namespace: Vec<String>,
    entries: BTreeMap<String, T>,
}

impl<T> Registry<T> {
    /// Create a new empty registry for the given hierarchical `namespace`.
    ///
    /// Returns [`SpacyError::Registry`] if the namespace is empty or contains
    /// any empty or whitespace-only segment.
    pub fn new<I, S>(namespace: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let segments: Vec<String> = namespace.into_iter().map(Into::into).collect();
        if segments.is_empty() {
            return Err(SpacyError::Registry(String::from(
                "registry namespace must contain at least one segment",
            )));
        }
        for segment in &segments {
            if segment.trim().is_empty() {
                return Err(SpacyError::Registry(String::from(
                    "registry namespace segments must not be empty or whitespace",
                )));
            }
        }
        Ok(Self {
            namespace: segments,
            entries: BTreeMap::new(),
        })
    }

    /// Return the hierarchical namespace segments identifying this registry.
    pub fn namespace(&self) -> &[String] {
        &self.namespace
    }

    /// Register `item` under `name`.
    ///
    /// Returns [`SpacyError::Registry`] if `name` is empty/whitespace or if an
    /// entry with the same name is already registered (leaving the existing
    /// entry untouched).
    // DD:DQ-23 — Reject accidental duplicate registration without silent overwrite.
    pub fn register(&mut self, name: impl Into<String>, item: T) -> Result<()> {
        let key = name.into();
        validate_non_empty("entry name", &key)?;
        if self.entries.contains_key(&key) {
            return Err(SpacyError::Registry(format!(
                "entry '{key}' is already registered in namespace '{}'",
                self.formatted_namespace()
            )));
        }
        self.entries.insert(key, item);
        Ok(())
    }

    /// Register `item` under `name`, intentionally replacing any existing entry.
    ///
    /// Returns `Ok(Some(previous))` when an existing entry was replaced, or
    /// `Ok(None)` when a new entry was inserted.
    // DD:DQ-23 — Separate intentional replacement into an explicit method.
    pub fn register_or_replace(&mut self, name: impl Into<String>, item: T) -> Result<Option<T>> {
        let key = name.into();
        validate_non_empty("entry name", &key)?;
        Ok(self.entries.insert(key, item))
    }

    /// Look up a shared reference to the entry registered under `name`.
    pub fn get(&self, name: &str) -> Result<&T> {
        self.entries.get(name).ok_or_else(|| self.missing_err(name))
    }

    /// Look up a mutable reference to the entry registered under `name`.
    pub fn get_mut(&mut self, name: &str) -> Result<&mut T> {
        if !self.entries.contains_key(name) {
            return Err(self.missing_err(name));
        }
        self.entries
            .get_mut(name)
            .ok_or_else(|| SpacyError::Internal(format!("missing validated entry '{name}'")))
    }

    /// Return `true` if an entry is registered under `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Remove and return the entry registered under `name`.
    pub fn remove(&mut self, name: &str) -> Result<T> {
        self.entries
            .remove(name)
            .ok_or_else(|| self.missing_err(name))
    }

    /// Return a reference to the underlying deterministically ordered entry map.
    pub fn get_all(&self) -> &BTreeMap<String, T> {
        &self.entries
    }

    /// Iterate over registered entry names in ascending lexicographical order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Return the number of registered entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no entries are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn formatted_namespace(&self) -> String {
        self.namespace.join(" -> ")
    }

    fn missing_err(&self, name: &str) -> SpacyError {
        let available = if self.entries.is_empty() {
            String::from("none")
        } else {
            self.entries
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        SpacyError::Registry(format!(
            "cannot find '{name}' in registry '{}'; available names: {available}",
            self.formatted_namespace()
        ))
    }
}

/// Multi-namespace hub of dynamic factories used to resolve `@` config blocks.
// DD:DQ-22 — Resolve heterogeneous @-referenced configuration blocks into FactoryOutput values.
// DD:DQ-23 — Maintain external mutability (&mut self) and Send + Sync bounds without interior locks.
#[derive(Default)]
pub struct RegistryHub {
    namespaces: BTreeMap<String, BTreeMap<String, FactoryFn>>,
}

impl fmt::Debug for RegistryHub {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for (namespace, factories) in &self.namespaces {
            let names: Vec<&str> = factories.keys().map(String::as_str).collect();
            map.entry(namespace, &names);
        }
        map.finish()
    }
}

impl RegistryHub {
    /// Create an empty [`RegistryHub`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a `factory` under `(namespace, name)`.
    ///
    /// Returns [`SpacyError::Registry`] if `namespace` or `name` is empty or
    /// whitespace, or if `(namespace, name)` is already registered.
    // DD:DQ-23 — Reject duplicate factory registration without silent overwrite.
    pub fn register<F>(
        &mut self,
        namespace: impl Into<String>,
        name: impl Into<String>,
        factory: F,
    ) -> Result<()>
    where
        F: Fn(ResolvedSection) -> Result<FactoryOutput> + Send + Sync + 'static,
    {
        let ns = namespace.into();
        let key = name.into();
        validate_non_empty("namespace", &ns)?;
        validate_non_empty("factory name", &key)?;

        let bucket = self.namespaces.entry(ns.clone()).or_default();
        if bucket.contains_key(&key) {
            return Err(SpacyError::Registry(format!(
                "factory '{key}' is already registered in namespace '{ns}'"
            )));
        }
        bucket.insert(key, Box::new(factory));
        Ok(())
    }

    /// Register a `factory` under `(namespace, name)`, replacing any previous entry.
    ///
    /// Returns `Ok(true)` if an existing factory was replaced, or `Ok(false)` if
    /// the entry was newly inserted.
    // DD:DQ-23 — Allow explicit replacement of registered factories.
    pub fn register_or_replace<F>(
        &mut self,
        namespace: impl Into<String>,
        name: impl Into<String>,
        factory: F,
    ) -> Result<bool>
    where
        F: Fn(ResolvedSection) -> Result<FactoryOutput> + Send + Sync + 'static,
    {
        let ns = namespace.into();
        let key = name.into();
        validate_non_empty("namespace", &ns)?;
        validate_non_empty("factory name", &key)?;

        let bucket = self.namespaces.entry(ns).or_default();
        let replaced = bucket.insert(key, Box::new(factory)).is_some();
        Ok(replaced)
    }

    /// Return `true` if a factory is registered under `(namespace, name)`.
    pub fn contains(&self, namespace: &str, name: &str) -> bool {
        self.namespaces
            .get(namespace)
            .is_some_and(|bucket| bucket.contains_key(name))
    }

    /// Remove the factory registered under `(namespace, name)`.
    pub fn remove(&mut self, namespace: &str, name: &str) -> Result<()> {
        let Some(bucket) = self.namespaces.get_mut(namespace) else {
            return Err(SpacyError::Registry(format!(
                "unknown registry namespace '{namespace}'"
            )));
        };
        if bucket.remove(name).is_none() {
            return Err(SpacyError::Registry(format!(
                "cannot find '{name}' in registry namespace '{namespace}'"
            )));
        }
        if bucket.is_empty() {
            self.namespaces.remove(namespace);
        }
        Ok(())
    }

    /// Return the deterministically sorted factory names within `namespace`.
    pub fn names(&self, namespace: &str) -> Vec<&str> {
        match self.namespaces.get(namespace) {
            Some(bucket) => bucket.keys().map(String::as_str).collect(),
            None => Vec::new(),
        }
    }

    /// Return all registered namespace names in ascending lexicographical order.
    pub fn namespaces(&self) -> Vec<&str> {
        self.namespaces.keys().map(String::as_str).collect()
    }

    /// Invoke the factory registered under `(namespace, name)` with `args`.
    pub fn resolve(
        &self,
        namespace: &str,
        name: &str,
        args: ResolvedSection,
    ) -> Result<FactoryOutput> {
        let Some(bucket) = self.namespaces.get(namespace) else {
            return Err(SpacyError::Registry(format!(
                "unknown registry namespace '{namespace}' while resolving '{name}'"
            )));
        };
        let Some(factory) = bucket.get(name) else {
            let available = if bucket.is_empty() {
                String::from("none")
            } else {
                bucket
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(SpacyError::Registry(format!(
                "cannot find '{name}' in registry namespace '{namespace}'; available names: {available}"
            )));
        };
        factory(args)
    }

    /// Invoke the factory registered under `(namespace, name)` and downcast its
    /// output to `T`.
    ///
    /// Returns [`SpacyError::Registry`] naming the expected type, namespace, and
    /// factory if the downcast fails.
    pub fn resolve_as<T: Any + Send + Sync>(
        &self,
        namespace: &str,
        name: &str,
        args: ResolvedSection,
    ) -> Result<T> {
        let output = self.resolve(namespace, name, args)?;
        match output.downcast::<T>() {
            Ok(boxed) => Ok(*boxed),
            Err(_) => Err(SpacyError::Registry(format!(
                "type mismatch resolving '{namespace}:{name}': expected '{}'",
                std::any::type_name::<T>()
            ))),
        }
    }
}

fn validate_non_empty(label: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(SpacyError::Registry(format!(
            "registry {label} must not be empty or whitespace"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ConfigSection, ConfigValue};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn registry_and_hub_satisfy_send_and_sync() {
        assert_send_sync::<Registry<u64>>();
        assert_send_sync::<Registry<String>>();
        assert_send_sync::<RegistryHub>();
    }

    #[test]
    fn registry_validates_namespace_segments() {
        let empty: Vec<&str> = Vec::new();
        assert!(matches!(
            Registry::<i32>::new(empty),
            Err(SpacyError::Registry(_))
        ));
        assert!(matches!(
            Registry::<i32>::new(["spacy", ""]),
            Err(SpacyError::Registry(_))
        ));
        assert!(matches!(
            Registry::<i32>::new(["spacy", "   "]),
            Err(SpacyError::Registry(_))
        ));

        let reg = Registry::<i32>::new(["spacy", "architectures"]).unwrap();
        assert_eq!(reg.namespace(), ["spacy", "architectures"]);
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);
    }

    #[test]
    fn registry_crud_and_deterministic_ordering() {
        let mut reg = Registry::new(["spacy", "schedules"]).unwrap();
        reg.register("zeta.v1", 30).unwrap();
        reg.register("alpha.v1", 10).unwrap();
        reg.register("middle.v1", 20).unwrap();

        assert_eq!(reg.len(), 3);
        assert!(!reg.is_empty());
        assert!(reg.contains("alpha.v1"));
        assert!(!reg.contains("missing.v1"));

        let keys: Vec<&str> = reg.keys().collect();
        assert_eq!(keys, vec!["alpha.v1", "middle.v1", "zeta.v1"]);

        let all_keys: Vec<&String> = reg.get_all().keys().collect();
        assert_eq!(all_keys, vec!["alpha.v1", "middle.v1", "zeta.v1"]);

        assert_eq!(reg.get("middle.v1").unwrap(), &20);
        *reg.get_mut("middle.v1").unwrap() = 25;
        assert_eq!(reg.get("middle.v1").unwrap(), &25);

        let removed = reg.remove("alpha.v1").unwrap();
        assert_eq!(removed, 10);
        assert!(!reg.contains("alpha.v1"));
        assert_eq!(reg.len(), 2);

        let missing_err = reg.get("alpha.v1").unwrap_err();
        assert!(matches!(missing_err, SpacyError::Registry(_)));
        let msg = missing_err.to_string();
        assert!(msg.contains("spacy -> schedules"));
        assert!(msg.contains("alpha.v1"));
        assert!(matches!(
            reg.remove("alpha.v1"),
            Err(SpacyError::Registry(_))
        ));
    }

    #[test]
    fn registry_duplicate_register_errors_and_replace_overwrites() {
        let mut reg = Registry::new(["spacy", "optimizers"]).unwrap();
        assert!(matches!(reg.register("", 1), Err(SpacyError::Registry(_))));
        assert!(matches!(
            reg.register_or_replace("  ", 1),
            Err(SpacyError::Registry(_))
        ));

        reg.register("Adam.v1", 100).unwrap();
        let dup = reg.register("Adam.v1", 200);
        assert!(matches!(dup, Err(SpacyError::Registry(_))));
        assert_eq!(reg.get("Adam.v1").unwrap(), &100);

        let replaced = reg.register_or_replace("Adam.v1", 200).unwrap();
        assert_eq!(replaced, Some(100));
        assert_eq!(reg.get("Adam.v1").unwrap(), &200);

        let inserted = reg.register_or_replace("SGD.v1", 300).unwrap();
        assert_eq!(inserted, None);
        assert_eq!(reg.get("SGD.v1").unwrap(), &300);
    }

    #[test]
    fn registry_hub_multi_namespace_resolve_and_downcast() {
        let mut hub = RegistryHub::new();
        hub.register("schedules", "constant.v1", |args| {
            let rate = match args.get_value("rate") {
                Some(ConfigValue::Float(v)) => *v,
                _ => {
                    return Err(SpacyError::Config(String::from(
                        "expected float parameter 'rate'",
                    )));
                }
            };
            Ok(Box::new(rate))
        })
        .unwrap();

        hub.register("architectures", "dummy.v1", |_args| {
            Ok(Box::new(String::from("dummy-model")))
        })
        .unwrap();

        assert_eq!(hub.namespaces(), vec!["architectures", "schedules"]);
        assert_eq!(hub.names("schedules"), vec!["constant.v1"]);
        assert!(hub.contains("architectures", "dummy.v1"));
        assert!(!hub.contains("architectures", "missing.v1"));

        // Duplicate registration fails; register_or_replace succeeds and reports true.
        assert!(matches!(
            hub.register("architectures", "dummy.v1", |_| Ok(Box::new(0_i32))),
            Err(SpacyError::Registry(_))
        ));
        assert!(
            hub.register_or_replace("architectures", "dummy.v1", |_| {
                Ok(Box::new(String::from("replaced-model")))
            })
            .unwrap()
        );
        assert!(
            !hub.register_or_replace("architectures", "second.v1", |_| Ok(Box::new(42_i64)))
                .unwrap()
        );
        assert_eq!(hub.names("architectures"), vec!["dummy.v1", "second.v1"]);

        let mut section = ConfigSection::new();
        section.insert("rate", ConfigValue::Float(0.001));
        let rate: f64 = hub
            .resolve_as(
                "schedules",
                "constant.v1",
                ResolvedSection::from_config_section(section.clone()),
            )
            .unwrap();
        assert!((rate - 0.001).abs() < f64::EPSILON);

        let model: String = hub
            .resolve_as("architectures", "dummy.v1", ResolvedSection::default())
            .unwrap();
        assert_eq!(model, "replaced-model");

        // Downcast mismatch includes expected type, namespace, and name.
        let wrong_type = hub.resolve_as::<u32>(
            "schedules",
            "constant.v1",
            ResolvedSection::from_config_section(section),
        );
        let err = wrong_type.unwrap_err();
        assert!(matches!(err, SpacyError::Registry(_)));
        let rendered = err.to_string();
        assert!(rendered.contains("u32"));
        assert!(rendered.contains("schedules"));
        assert!(rendered.contains("constant.v1"));

        // Unknown namespace or name returns Registry error.
        assert!(matches!(
            hub.resolve("unknown", "x", ResolvedSection::default()),
            Err(SpacyError::Registry(_))
        ));
        assert!(matches!(
            hub.resolve("schedules", "missing", ResolvedSection::default()),
            Err(SpacyError::Registry(_))
        ));

        // Removal removes empty namespaces too.
        hub.remove("schedules", "constant.v1").unwrap();
        assert!(!hub.contains("schedules", "constant.v1"));
        assert_eq!(hub.namespaces(), vec!["architectures"]);
        assert!(matches!(
            hub.remove("schedules", "constant.v1"),
            Err(SpacyError::Registry(_))
        ));

        let dbg = format!("{hub:?}");
        assert!(dbg.contains("architectures"));
        assert!(dbg.contains("dummy.v1"));
    }
}
