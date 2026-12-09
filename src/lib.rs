//! Top-level facade crate for the Rust port of spaCy.
//!
//! This crate re-exports the public API surfaces of internal workspace crates
//! so downstream users can depend on a single `spacy` package.

#![deny(unsafe_code)]

// DD:DQ-1 — Re-export internal crate surfaces through the top-level spacy facade.
// DD:DQ-4 — Root package serves as both workspace root and spacy library facade.
// DD:DQ-28 — Re-export spacy-core Layer 1 and Layer 2 modules and core types through the facade.
// DD:DQ-43 — Re-export spacy-core Layer 3 tokens module and core document/token container types.
// DD:DQ-55 — Re-export zlib_compress and zlib_decompress alongside DocBin through the facade.
// DD:DQ-58 — Re-export spacy-language Layer 4 modules and core types through the top-level facade.
// DD:F-2 — Keep public exports free of external crate types and unstable features.
pub use spacy_core::{
    AlignmentMode, AttrArray, AttrId, DEFAULT_OOV_PROB, Doc, DocBin, EMPTY_LEXEME, ExtValue,
    ExtensionRegistry, ExtensionSpec, ExtensionTarget, HashId, LexAttrGetters, Lexeme, LexemeData,
    LookupKey, LookupValue, Lookups, MorphAnalysis, Morphology, OOV_RANK, Pos, Retokenizer,
    SetEntsDefault, Span, SpanGroup, SpanRecord, SplitHead, StringStore, SymbolId, Table, Token,
    TokenAttrValue, TokenData, TokenMut, Underscore, UnderscoreMut, UserDataKey, Vectors, Vocab,
    VocabOptions, WritingSystem, attrs, get_string_id, hash_string, lex_attrs, lexeme, lookups,
    morphology, parts_of_speech, strings, structs, symbols, tokens, typedefs, util, vectors, vocab,
};
pub use spacy_infra::config::{
    Config, ConfigSection, ConfigValue, ResolvedConfig, ResolvedNode, ResolvedSection,
};
pub use spacy_infra::error::{Result, SpacyError};
pub use spacy_infra::registry::{FactoryFn, FactoryOutput, Registry, RegistryHub};
pub use spacy_infra::serde::{zlib_compress, zlib_decompress};
pub use spacy_infra::{config, error, hash, map, registry, serde};
pub use spacy_language::{
    FindIterMatcher, LanguageDefaults, LanguageRegistry, LanguageSpec, SearchMatcher,
    SpecialCaseToken, Tokenizer, XxLanguage, builtin_language_spec, defaults, lang, tokenizer,
};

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

    #[test]
    fn facade_end_to_end_layer1_to_layer3_pipeline_and_docbin_roundtrip() {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        // Verify zlib helpers re-exported at both spacy::serde::* and top-level spacy::*.
        let compressed = serde::zlib_compress(b"spacy-core-2").unwrap();
        assert_eq!(zlib_decompress(&compressed).unwrap(), b"spacy-core-2");

        let vocab = Arc::new(Vocab::new());
        vocab.set_stop_words(["in", "the"]).unwrap();

        // Register custom extensions on Doc, Token, and Span.
        Doc::set_extension(
            &vocab,
            "pipeline_tag",
            ExtensionSpec::default_value(ExtValue::String(String::from("default"))),
            false,
        )
        .unwrap();
        Token::set_extension(
            &vocab,
            "char_len",
            ExtensionSpec::token_getter(|t| Ok(ExtValue::Int(t.len() as i64))),
            false,
        )
        .unwrap();
        Span::set_extension(
            &vocab,
            "priority",
            ExtensionSpec::default_value(ExtValue::Int(0)),
            false,
        )
        .unwrap();

        // Build Doc with multi-byte text and exact spaces.
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Apple", "expanded", "in", "New", "York", "don't", "!"],
            Some(&[true, true, true, true, true, false, false]),
        )
        .unwrap();
        assert_eq!(doc.text(), "Apple expanded in New York don't!");

        // Annotate tokens, morphology, dependency tree, entities, and span groups.
        doc.token_mut(0).unwrap().set_pos(Pos::Propn);
        doc.token_mut(0).unwrap().set_lemma_str("Apple").unwrap();
        doc.token_mut(0).unwrap().set_dep_str("nsubj").unwrap();
        doc.token_mut(1).unwrap().set_pos(Pos::Verb);
        doc.token_mut(1).unwrap().set_lemma_str("expand").unwrap();
        doc.token_mut(1).unwrap().set_dep_str("ROOT").unwrap();
        doc.token_mut(1)
            .unwrap()
            .set_morph_str("Tense=Past|VerbForm=Fin")
            .unwrap();
        doc.token_mut(3).unwrap().set_lemma_str("new").unwrap();
        doc.token_mut(4).unwrap().set_lemma_str("york").unwrap();
        doc.token_mut(4).unwrap().set_pos(Pos::Propn);

        doc.set_head(0, 1).unwrap();
        doc.set_head(1, 1).unwrap();
        doc.set_head(2, 1).unwrap();
        doc.set_head(3, 4).unwrap();
        doc.set_head(4, 2).unwrap();
        doc.set_head(5, 1).unwrap();
        doc.set_head(6, 1).unwrap();
        doc.set_sent_starts_from_heads();

        let org = vocab.strings().add("ORG").unwrap();
        let gpe = vocab.strings().add("GPE").unwrap();
        doc.set_ents(
            &[
                SpanRecord::with_label(0, 1, org),
                SpanRecord::with_label(3, 5, gpe),
            ],
            SetEntsDefault::Outside,
        )
        .unwrap();

        let mut sg = SpanGroup::with_spans("locations", vec![SpanRecord::with_label(3, 5, gpe)]);
        sg.attrs_mut()
            .insert(String::from("verified"), ExtValue::Bool(true));
        doc.set_span_group("locations", sg).unwrap();

        // Retokenize: merge "New York" and split "don't" -> ["do", "n't"] atomically.
        doc.retokenize(|rt| {
            let mut split_attrs = BTreeMap::new();
            split_attrs.insert(
                AttrId::Pos,
                vec![
                    TokenAttrValue::Pos(Pos::Aux),
                    TokenAttrValue::Pos(Pos::Part),
                ],
            );
            rt.merge(3..5, BTreeMap::new());
            rt.split(
                5,
                vec![String::from("do"), String::from("n't")],
                vec![SplitHead::Token(1), SplitHead::Subtoken(0)],
                split_attrs,
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(doc.text(), "Apple expanded in New York don't!");
        assert_eq!(doc.get(3).unwrap().text(), "New York");
        assert_eq!(doc.get(4).unwrap().text(), "do");
        assert_eq!(doc.get(5).unwrap().text(), "n't");

        // Set extensions after retokenization.
        doc.ext_mut()
            .set("pipeline_tag", ExtValue::String(String::from("core-2-e2e")))
            .unwrap();
        doc.span_ext_mut(3, 4)
            .unwrap()
            .set("priority", ExtValue::Int(7))
            .unwrap();
        assert_eq!(
            doc.get(3).unwrap().ext().get("char_len").unwrap(),
            ExtValue::Int(8)
        );

        // Verify MorphAnalysis and AttrArray.
        let morph: MorphAnalysis = doc.get(1).unwrap().morph().unwrap();
        assert_eq!(morph.get("Tense"), vec!["Past"]);
        let arr: AttrArray = doc
            .to_array(&[AttrId::Orth, AttrId::Pos, AttrId::Head])
            .unwrap();
        assert_eq!((arr.nrows(), arr.ncols()), (doc.len(), 3));

        // Roundtrip through DocBin into a brand-new Vocab.
        let mut bin = DocBin::with_options(&tokens::DEFAULT_DOCBIN_ATTRS, true).unwrap();
        bin.add(&doc).unwrap();
        let bytes = bin.to_bytes().unwrap();

        let fresh_vocab = Arc::new(Vocab::new());
        Doc::set_extension(
            &fresh_vocab,
            "pipeline_tag",
            ExtensionSpec::default_value(ExtValue::Null),
            false,
        )
        .unwrap();
        Span::set_extension(
            &fresh_vocab,
            "priority",
            ExtensionSpec::default_value(ExtValue::Int(0)),
            false,
        )
        .unwrap();

        let restored_docs = DocBin::from_bytes(&bytes)
            .unwrap()
            .get_docs(Arc::clone(&fresh_vocab))
            .unwrap();
        assert_eq!(restored_docs.len(), 1);
        let restored = &restored_docs[0];
        assert_eq!(restored.text(), doc.text());
        assert_eq!(restored.ents().len(), 2);
        assert_eq!(restored.ents()[1].text(), "New York");
        assert_eq!(
            restored.get(1).unwrap().morph().unwrap().to_string(),
            "Tense=Past|VerbForm=Fin"
        );
        assert_eq!(
            restored.spans_for("locations").unwrap().unwrap()[0].text(),
            "New York"
        );
        assert_eq!(
            restored.ext().get("pipeline_tag").unwrap(),
            ExtValue::String(String::from("core-2-e2e"))
        );
        assert_eq!(
            restored.slice(3, 4).unwrap().ext().get("priority").unwrap(),
            ExtValue::Int(7)
        );
    }

    #[test]
    fn facade_reexports_language_layer4_surface() {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        // Verify spacy::registry remains spacy_infra::registry alongside spacy::lang::LanguageRegistry.
        let mut lang_reg = LanguageRegistry::with_builtins();
        assert!(lang_reg.contains("xx"));
        assert_eq!(lang_reg.languages(), vec!["xx"]);
        let _xx: XxLanguage = lang::XxLanguage;
        let _ = lang_reg.register_or_replace(Arc::new(_xx)).unwrap();

        let spec: Arc<dyn LanguageSpec> = builtin_language_spec("xx").unwrap();
        let lang_defaults: LanguageDefaults = spec.defaults();
        assert_eq!(lang_defaults.lang, "xx");
        assert!(defaults::BASE_NORMS.len() == 45);

        let vocab = lang_defaults.create_vocab().unwrap();
        assert_eq!(vocab.get_str("€").unwrap().norm_().unwrap().as_ref(), "$");

        let mut tok: Tokenizer = lang_defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        tok.add_special_case(
            "spaCy-rs",
            vec![SpecialCaseToken::with_norm("spaCy-rs", "spacy-rust")],
        )
        .unwrap();

        let text = "Hello, (spaCy-rs)! Visit https://spacy.io/usage  °C.";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.text(), text);
        assert_eq!(doc.get(3).unwrap().text(), "spaCy-rs");
        assert_eq!(doc.get(3).unwrap().norm_().unwrap().as_ref(), "spacy-rust");

        let explained = tok.explain(text).unwrap();
        let non_space_tokens: Vec<&str> = doc
            .iter()
            .filter(|t| !t.is_space())
            .map(|t| t.text())
            .collect();
        let explained_tokens: Vec<&str> = explained.iter().map(|(_, s)| s.as_str()).collect();
        assert_eq!(non_space_tokens, explained_tokens);

        let bytes = tok.to_bytes(&[]).unwrap();
        let mut restored = Tokenizer::new(
            Arc::new(Vocab::new()),
            BTreeMap::new(),
            None::<SearchMatcher>,
            None,
            None::<FindIterMatcher>,
            None,
            None,
        )
        .unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.tokenize(text).unwrap().text(), text);
        assert_eq!(
            restored.tokenize(text).unwrap().len(),
            tokenizer::Tokenizer::tokenize(&tok, text).unwrap().len()
        );
    }
}
