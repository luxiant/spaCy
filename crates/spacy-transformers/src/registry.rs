//! Explicit, global-singleton-free `RegistryHub` registration for `spacy-transformers` (`DQ-289`, `DQ-292`).
//!
//! Registers:
//! - Built-in `SpanGetter` factories (`spacy-transformers.doc_spans.v1`, `sent_spans.v1`,
//!   `strided_spans.v1`) in **both** `"misc"` and `"span_getters"` namespaces (STOP-0 decision 3-B).
//! - Built-in pooling and `ScalarWeight` factories in `"layers"`.

use spacy_infra::config::{ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;

use crate::pooling::{
    DEFAULT_SCALAR_WEIGHT_DROPOUT, PoolingKind, build_pooling_model, build_scalar_weight_model,
};
use crate::span_getters::SpanGetter;

// DD:DQ-289 — Register built-in SpanGetter factories explicitly without global singletons.
// DD:DQ-292 — Register @misc/@span_getters span getters and @layers pooling + ScalarWeight factories in RegistryHub.

/// Registry name for [`SpanGetter::DocSpans`].
pub const DOC_SPANS_FACTORY: &str = "spacy-transformers.doc_spans.v1";
/// Registry name for [`SpanGetter::SentSpans`].
pub const SENT_SPANS_FACTORY: &str = "spacy-transformers.sent_spans.v1";
/// Registry name for [`SpanGetter::StridedSpans`].
pub const STRIDED_SPANS_FACTORY: &str = "spacy-transformers.strided_spans.v1";
/// Registry name for [`crate::pooling::ScalarWeight`].
pub const SCALAR_WEIGHT_FACTORY: &str = "spacy-curated-transformers.ScalarWeight.v1";

fn req_usize(sec: &ResolvedSection, key: &str) -> Result<usize> {
    match sec.get_value(key) {
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v).map_err(|_| {
            SpacyError::Config(format!("integer parameter '{key}' ({v}) overflows usize"))
        }),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required integer parameter '{key}'"
        ))),
    }
}

fn opt_usize(sec: &ResolvedSection, key: &str, default: usize) -> Result<usize> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v).map_err(|_| {
            SpacyError::Config(format!("integer parameter '{key}' ({v}) overflows usize"))
        }),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_f32(sec: &ResolvedSection, key: &str, default: f32) -> Result<f32> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(v)) => Ok(*v as f32),
        Some(ConfigValue::Int(v)) => Ok(*v as f32),
        Some(other) => Err(SpacyError::Config(format!(
            "expected float for '{key}', got {other:?}"
        ))),
    }
}

/// Register all `sat-transformers-1` built-in factories into `hub`.
///
/// Registers the 3 built-in span getters into both `"misc"` and `"span_getters"` namespaces,
/// and the 4 pooling operators plus `ScalarWeight` into `"layers"`. Duplicate registrations
/// fail immediately with [`SpacyError::Registry`].
pub fn register_transformers_registries(hub: &mut RegistryHub) -> Result<()> {
    for ns in ["misc", "span_getters"] {
        hub.register(ns, DOC_SPANS_FACTORY, |_sec| {
            Ok(Box::new(SpanGetter::DocSpans))
        })?;
        hub.register(ns, SENT_SPANS_FACTORY, |_sec| {
            Ok(Box::new(SpanGetter::SentSpans))
        })?;
        hub.register(ns, STRIDED_SPANS_FACTORY, |sec| {
            let window = opt_usize(&sec, "window", 128)?;
            let stride = opt_usize(&sec, "stride", 96)?;
            let getter = SpanGetter::strided(window, stride)?;
            Ok(Box::new(getter))
        })?;
    }

    for kind in [
        PoolingKind::ReduceMean,
        PoolingKind::ReduceMax,
        PoolingKind::ReduceLast,
        PoolingKind::ReduceFirst,
    ] {
        hub.register("layers", kind.factory_name(), move |_sec| {
            Ok(Box::new(build_pooling_model(kind)))
        })?;
    }

    hub.register("layers", SCALAR_WEIGHT_FACTORY, |sec| {
        let num_layers = req_usize(&sec, "num_layers")?;
        let dropout_prob = opt_f32(&sec, "dropout_prob", DEFAULT_SCALAR_WEIGHT_DROPOUT)?;
        let model = build_scalar_weight_model(num_layers, dropout_prob)?;
        Ok(Box::new(model))
    })?;

    Ok(())
}

/// Build a fresh [`RegistryHub`] populated with all `spacy-transformers` built-in factories.
pub fn transformers_registry_hub() -> Result<RegistryHub> {
    let mut hub = RegistryHub::new();
    register_transformers_registries(&mut hub)?;
    Ok(hub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use spacy_core::tokens::underscore::ExtValue;
    use spacy_infra::config::ConfigSection;
    use spacy_ml::thinc::model::Model;

    use crate::span_getters::resolve_registered_span_getter;

    #[test]
    fn registry_registers_dual_namespaces_and_rejects_duplicates_and_bad_configs() {
        let mut hub = transformers_registry_hub().unwrap();

        // Duplicate registration fails with SpacyError::Registry
        assert!(matches!(
            register_transformers_registries(&mut hub),
            Err(SpacyError::Registry(_))
        ));

        // Span getters resolvable from both "misc" and "span_getters"
        for ns in ["misc", "span_getters"] {
            assert!(hub.contains(ns, DOC_SPANS_FACTORY));
            assert!(hub.contains(ns, SENT_SPANS_FACTORY));
            assert!(hub.contains(ns, STRIDED_SPANS_FACTORY));

            let mut cfg_sec = ConfigSection::new();
            cfg_sec.insert("window", ConfigValue::Int(64));
            cfg_sec.insert("stride", ConfigValue::Int(32));
            let sec = ResolvedSection::from_config_section(cfg_sec);
            let out = hub.resolve(ns, STRIDED_SPANS_FACTORY, sec).unwrap();
            let getter = out.downcast_ref::<SpanGetter>().unwrap();
            assert!(matches!(
                getter,
                SpanGetter::StridedSpans {
                    window: 64,
                    stride: 32
                }
            ));
        }

        // Registered SpanGetter serialization + RegistryHub roundtrip
        let mut cfg = BTreeMap::new();
        cfg.insert(String::from("window"), ExtValue::Int(16));
        cfg.insert(String::from("stride"), ExtValue::Int(8));
        let reg = resolve_registered_span_getter(&hub, STRIDED_SPANS_FACTORY, &cfg).unwrap();
        let bytes = reg.to_bytes().unwrap();
        let reloaded = SpanGetter::from_bytes(&bytes, Some(&hub)).unwrap();
        assert!(matches!(reloaded, SpanGetter::Registered { .. }));

        // Invalid strided config rejected
        let mut bad_cfg = ConfigSection::new();
        bad_cfg.insert("window", ConfigValue::Int(4));
        bad_cfg.insert("stride", ConfigValue::Int(8));
        let bad_sec = ResolvedSection::from_config_section(bad_cfg);
        assert!(hub.resolve("misc", STRIDED_SPANS_FACTORY, bad_sec).is_err());

        // Layers: pooling + ScalarWeight
        let pool_out = hub
            .resolve(
                "layers",
                PoolingKind::ReduceMean.factory_name(),
                ResolvedSection::new(),
            )
            .unwrap();
        assert!(pool_out.downcast_ref::<Model>().is_some());

        let mut sw_cfg = ConfigSection::new();
        sw_cfg.insert("num_layers", ConfigValue::Int(4));
        sw_cfg.insert("dropout_prob", ConfigValue::Float(0.1));
        let sw_sec = ResolvedSection::from_config_section(sw_cfg);
        let sw_out = hub
            .resolve("layers", SCALAR_WEIGHT_FACTORY, sw_sec)
            .unwrap();
        assert_eq!(
            sw_out
                .downcast_ref::<Model>()
                .unwrap()
                .get_dim("nL")
                .unwrap(),
            4
        );

        // Missing required num_layers fails with SpacyError::Config
        assert!(matches!(
            hub.resolve("layers", SCALAR_WEIGHT_FACTORY, ResolvedSection::new()),
            Err(SpacyError::Config(_))
        ));
    }
}
