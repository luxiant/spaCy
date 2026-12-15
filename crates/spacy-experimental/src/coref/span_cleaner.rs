//! Non-trainable utility pipe removing intermediate `doc.spans` groups by prefix
//! (`"experimental_span_cleaner"`) (`DQ-278`).

use std::any::Any;

use spacy_core::tokens::doc::Doc;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_training::example::Example;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::ScorablePipe;

use crate::coref::util::DEFAULT_CLUSTER_HEAD_PREFIX;
use crate::error::invalid_param;

// DD:DQ-278 — Implement non-trainable non-serializable SpanCleaner (experimental_span_cleaner) with empty-prefix rejection, deterministic starts_with removal, and config.cfg prefix roundtrip.

/// Non-trainable utility pipe that deletes every `doc.spans` group whose key starts with `prefix`
/// (`"experimental_span_cleaner"`) (`DQ-278`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanCleaner {
    name: String,
    prefix: String,
}

impl SpanCleaner {
    /// Construct a new [`SpanCleaner`] rejecting empty or whitespace-only `prefix`.
    pub fn new(name: impl Into<String>, prefix: impl Into<String>) -> Result<Self> {
        let prefix = prefix.into();
        if prefix.trim().is_empty() {
            return Err(invalid_param(
                "SpanCleaner",
                "prefix must not be empty or whitespace-only",
            ));
        }
        Ok(Self {
            name: name.into(),
            prefix,
        })
    }

    /// Return the configured span key prefix removed by this component.
    #[must_use]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Update the configured span key prefix, rejecting empty or whitespace-only values.
    pub fn set_prefix(&mut self, prefix: impl Into<String>) -> Result<()> {
        let prefix = prefix.into();
        if prefix.trim().is_empty() {
            return Err(invalid_param(
                "SpanCleaner",
                "prefix must not be empty or whitespace-only",
            ));
        }
        self.prefix = prefix;
        Ok(())
    }
}

impl Pipe for SpanCleaner {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        let to_remove: Vec<String> = doc
            .spans()
            .keys()
            .filter(|key| key.starts_with(&self.prefix))
            .cloned()
            .collect();
        for key in to_remove {
            drop(doc.remove_span_group(&key));
        }
        Ok(())
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert("prefix", ConfigValue::String(self.prefix.clone()));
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

impl ScorablePipe for SpanCleaner {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }
}

/// Default [`FactoryMeta`] for `"experimental_span_cleaner"` (`DQ-278`).
#[must_use]
pub fn span_cleaner_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert(
        "prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_HEAD_PREFIX)),
    );
    FactoryMeta::new("experimental_span_cleaner")
        .with_assigns(["doc.spans"])
        .with_default_config(default_cfg)
}

/// Register `"experimental_span_cleaner"` into `registry`.
pub fn register_span_cleaner_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = span_cleaner_factory_meta();
    registry.register_factory(
        "experimental_span_cleaner",
        meta,
        |ctx: &FactoryContext<'_>| {
            let prefix = match ctx.pipe_cfg().get("prefix") {
                None | Some(ConfigValue::Null) => String::from(DEFAULT_CLUSTER_HEAD_PREFIX),
                Some(ConfigValue::String(s)) => s.clone(),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "experimental_span_cleaner expected string 'prefix', got {other:?}"
                    )));
                }
            };
            Ok(Box::new(SpanCleaner::new(ctx.name(), prefix)?))
        },
    )
}

#[cfg(test)]
mod tests {
    use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
    use spacy_ml::blank;

    use super::*;

    #[test]
    fn span_cleaner_rejects_empty_prefix_and_removes_matching_keys_deterministically() {
        assert!(matches!(
            SpanCleaner::new("cleaner", ""),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            SpanCleaner::new("cleaner", "   "),
            Err(SpacyError::InvalidInput(_))
        ));

        let cleaner = SpanCleaner::new("cleaner", DEFAULT_CLUSTER_HEAD_PREFIX).unwrap();
        assert!(!cleaner.is_trainable());
        assert!(!cleaner.is_serializable());
        assert_eq!(cleaner.prefix(), DEFAULT_CLUSTER_HEAD_PREFIX);
        assert_eq!(
            cleaner.cfg().unwrap().get("prefix"),
            Some(&ConfigValue::String(String::from(
                DEFAULT_CLUSTER_HEAD_PREFIX
            )))
        );
        assert!(cleaner.score(&[]).unwrap().is_empty());

        let nlp = blank("en").unwrap();
        let mut doc = nlp.make_doc("John Smith saw him").unwrap();
        let mut head = SpanGroup::new("coref_head_clusters_1");
        head.push(SpanRecord::new(1, 2));
        let mut full = SpanGroup::new("coref_clusters_1");
        full.push(SpanRecord::new(0, 2));
        doc.set_span_group("coref_head_clusters_1", head).unwrap();
        doc.set_span_group("coref_clusters_1", full).unwrap();

        cleaner.call(&mut doc).unwrap();
        assert!(doc.span_group("coref_head_clusters_1").is_none());
        assert!(doc.span_group("coref_clusters_1").is_some());

        // No matching keys -> no-op
        cleaner.call(&mut doc).unwrap();
        assert!(doc.span_group("coref_clusters_1").is_some());
    }
}
