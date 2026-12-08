//! Top-level facade crate for the Rust port of spaCy.
//!
//! This crate re-exports the public API surfaces of internal workspace crates
//! so downstream users can depend on a single `spacy` package.

#![deny(unsafe_code)]

// DD:DQ-1 — Re-export internal crate surfaces through the top-level spacy facade.
// DD:DQ-4 — Root package serves as both workspace root and spacy library facade.
// DD:F-2 — Keep public exports free of external crate types and unstable features.
pub use spacy_infra::config::{
    Config, ConfigSection, ConfigValue, ResolvedConfig, ResolvedNode, ResolvedSection,
};
pub use spacy_infra::error::{Result, SpacyError};
pub use spacy_infra::registry::{FactoryFn, FactoryOutput, Registry, RegistryHub};
pub use spacy_infra::{config, error, hash, map, registry, serde};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_reexports_infra_surface() {
        let h = hash::hash_string("hello");
        assert_eq!(h, 0x530a_1bd8_a612_eb4e);

        let mut m = map::PreshMap::new();
        m.insert(h, "hello");
        assert_eq!(m.get(h), Some(&"hello"));

        let dumped = serde::json_dumps(&"hello").unwrap();
        let loaded: String = serde::json_loads(&dumped).unwrap();
        assert_eq!(loaded, "hello");

        let mut reg = Registry::new(["spacy", "misc"]).unwrap();
        reg.register("answer.v1", 42_i64).unwrap();
        assert_eq!(reg.get("answer.v1").unwrap(), &42_i64);

        let mut hub = RegistryHub::new();
        hub.register("misc", "double.v1", |args| {
            let n = match args.get_value("n") {
                Some(ConfigValue::Int(v)) => *v,
                _ => return Err(SpacyError::Config(String::from("missing int n"))),
            };
            Ok(Box::new(n * 2))
        })
        .unwrap();

        let cfg = Config::from_str("[job]\n@misc = \"double.v1\"\nn = 21\n").unwrap();
        let section: &ConfigSection = cfg.get_section("job").unwrap();
        assert_eq!(section.get("n"), Some(&ConfigValue::Int(21)));

        let resolved: ResolvedConfig = cfg.resolve(&hub).unwrap();
        assert_eq!(resolved.get_object_as::<i64>("job").unwrap(), &42);

        let err: Result<()> = Err(SpacyError::InvalidInput(String::from("bad")));
        assert!(err.is_err());

        let reg_err = SpacyError::Registry(String::from("missing"));
        assert!(reg_err.to_string().starts_with("registry error:"));

        let cfg_err = SpacyError::Config(String::from("invalid"));
        assert!(cfg_err.to_string().starts_with("configuration error:"));
    }
}
