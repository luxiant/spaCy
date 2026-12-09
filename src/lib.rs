//! Top-level facade crate for the Rust port of spaCy.
//!
//! This crate re-exports the public API surfaces of internal workspace crates
//! so downstream users can depend on a single `spacy` package.

#![deny(unsafe_code)]

// DD:DQ-1 — Re-export internal crate surfaces through the top-level spacy facade.
// DD:DQ-4 — Root package serves as both workspace root and spacy library facade.
// DD:DQ-28 — Re-export spacy-core Layer 1 and Layer 2 modules and core types through the facade.
// DD:F-2 — Keep public exports free of external crate types and unstable features.
pub use spacy_core::{
    AttrId, DEFAULT_OOV_PROB, EMPTY_LEXEME, HashId, LexAttrGetters, Lexeme, LexemeData, LookupKey,
    LookupValue, Lookups, Morphology, OOV_RANK, Pos, StringStore, SymbolId, Table, Vectors, Vocab,
    VocabOptions, WritingSystem, attrs, get_string_id, hash_string, lex_attrs, lexeme, lookups,
    morphology, parts_of_speech, strings, structs, symbols, typedefs, util, vectors, vocab,
};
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

    #[test]
    fn facade_reexports_core_layer1_and_layer2_surface() {
        assert_eq!(Pos::Noun.as_u64(), symbols::NOUN);
        assert_eq!(AttrId::Orth.as_u64(), attrs::ORTH);
        assert_eq!(hash_string("hello"), hash::hash_string("hello"));
        assert_eq!(get_string_id("NOUN"), symbols::NOUN);

        let store = StringStore::new();
        let id: HashId = store.add("spaCy").unwrap();
        assert_eq!(store.get(id).unwrap().as_ref(), "spaCy");

        let vocab = Vocab::new();
        vocab.set_stop_words(["the"]).unwrap();
        let lex: Lexeme = vocab.get_str("The").unwrap();
        assert_eq!(lex.orth_().unwrap().as_ref(), "The");
        assert!(lex.is_stop());
        assert!(lex.is_title());
        assert!(lex.is_oov());

        let morph_id = vocab.morphology().add("Number=Sing|Case=Nom").unwrap();
        assert_eq!(
            vocab
                .morphology()
                .get_by_key(morph_id, "Number")
                .unwrap()
                .as_deref(),
            Some("Sing")
        );

        let mut lkp = Lookups::new();
        let tbl: &mut Table = lkp.add_table("norm").unwrap();
        tbl.set("colour", LookupValue::String(String::from("color")));
        assert_eq!(
            tbl.get(get_string_id("colour")),
            Some(&LookupValue::String(String::from("color")))
        );

        let mut vecs = Vectors::new();
        assert!(vecs.is_empty());
        assert_eq!(vecs.shape(), (0, 0));
        assert!(matches!(
            vecs.add(id, &[0.1, 0.2]),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));

        let domain_err = SpacyError::domain("E018", "missing hash");
        assert_eq!(domain_err.code(), Some("E018"));
        assert_eq!(domain_err.to_string(), "[E018] missing hash");
    }
}
