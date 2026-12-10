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
// DD:DQ-81 — Switch spacy::util facade source to spacy_language::util preserving spacy_core::util compatibility.
// DD:DQ-82 — Re-export blank, blank_with_options, BlankOptions, and Layer 4 Language/Pipe types at crate root.
// DD:DQ-83 — Keep spacy::load omitted from the top-level facade until the ML arc.
// DD:DQ-85 — Re-export spacy-rules Layer 5 modules and core types through the top-level facade.
// DD:DQ-96 — Switch spacy::util facade source to spacy_rules::util preserving spacy_language::util and spacy_core::util compatibility.
// DD:F-2 — Keep public exports free of external crate types and unstable features.
pub use spacy_core::{
    AlignmentMode, AttrArray, AttrId, DEFAULT_OOV_PROB, Doc, DocBin, EMPTY_LEXEME, ExtValue,
    ExtensionRegistry, ExtensionSpec, ExtensionTarget, HashId, LexAttrGetters, Lexeme, LexemeData,
    LookupKey, LookupValue, Lookups, MorphAnalysis, Morphology, OOV_RANK, Pos, Retokenizer,
    SetEntsDefault, Span, SpanGroup, SpanRecord, SplitHead, StringStore, SymbolId, Table, Token,
    TokenAttrValue, TokenData, TokenMut, Underscore, UnderscoreMut, UserDataKey, Vectors, Vocab,
    VocabOptions, WritingSystem, attrs, get_string_id, hash_string, lex_attrs, lexeme, lookups,
    morphology, parts_of_speech, strings, structs, symbols, tokens, typedefs, vectors, vocab,
};
pub use spacy_infra::config::{
    Config, ConfigSection, ConfigValue, ResolvedConfig, ResolvedNode, ResolvedSection,
};
pub use spacy_infra::error::{Result, SpacyError};
pub use spacy_infra::registry::{FactoryFn, FactoryOutput, Registry, RegistryHub};
pub use spacy_infra::serde::{zlib_compress, zlib_decompress};
pub use spacy_infra::{config, error, hash, map, registry, serde};
pub use spacy_language::{
    AddPipeOptions, BeforeCreationCallback, BlankOptions, ErrorHandler, FactoryContext,
    FactoryMeta, FactoryRegistry, FindIterMatcher, FromConfigOptions, FunctionPipe, Language,
    LanguageCallback, LanguageDefaults, LanguageMeta, LanguageRegistry, LanguageSpec, Pipe,
    PipeAnalysisReport, PipeOptions, PipePosition, PipeTarget, SearchMatcher, SpecialCaseToken,
    Tokenizer, TokenizerFactory, XxLanguage, blank, blank_with_options, builtin_language_spec,
    defaults, lang, language, pipe_analysis, pipeline, tokenizer,
};
pub use spacy_rules::{
    AttrMatcher, Candidate, CompareOp, CompiledRegex, DepMatch, DepMatchCallback, DepPatternNode,
    DepRelOp, DependencyMatcher, ExtMatcher, GreedyMode, InMemoryLookupKB, KnowledgeBase, Match,
    MatchCallback, MatchOptions, Matcher, PatternOp, PatternScalar, PhraseMatchCallback,
    PhraseMatcher, TokenPattern, filter_match_spans, filter_spans, kb, levenshtein,
    levenshtein_compare, matcher, util,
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

    #[test]
    fn facade_end_to_end_layer1_to_layer4_pipeline_config_parallel_and_disk_roundtrip() {
        use std::any::Any;
        use std::collections::BTreeMap;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);

        #[derive(Debug)]
        struct KeywordCatPipe {
            name: String,
            keyword: String,
            category: String,
        }

        impl Pipe for KeywordCatPipe {
            fn name(&self) -> &str {
                &self.name
            }

            fn call(&self, doc: &mut Doc) -> Result<()> {
                let matched = doc
                    .iter()
                    .any(|t| t.text().eq_ignore_ascii_case(&self.keyword));
                doc.cats_mut()
                    .insert(self.category.clone(), if matched { 1.0 } else { 0.0 });
                Ok(())
            }

            fn labels(&self) -> Vec<String> {
                vec![self.category.clone()]
            }

            fn cfg(&self) -> Option<ConfigSection> {
                let mut sec = ConfigSection::new();
                sec.insert("keyword", ConfigValue::String(self.keyword.clone()));
                sec.insert("category", ConfigValue::String(self.category.clone()));
                Some(sec)
            }

            fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
                let mut getters: BTreeMap<&str, util::BytesGetter<'_>> = BTreeMap::new();
                getters.insert("keyword", Box::new(|| serde::msgpack_dumps(&self.keyword)));
                getters.insert(
                    "category",
                    Box::new(|| serde::msgpack_dumps(&self.category)),
                );
                util::to_bytes_map(&getters, exclude)
            }

            fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
                let bundle: BTreeMap<String, Vec<u8>> = serde::msgpack_loads(bytes)?;
                if !exclude.contains(&"keyword")
                    && let Some(raw) = bundle.get("keyword")
                {
                    self.keyword = serde::msgpack_loads(raw)?;
                }
                if !exclude.contains(&"category")
                    && let Some(raw) = bundle.get("category")
                {
                    self.category = serde::msgpack_loads(raw)?;
                }
                Ok(())
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        // Verify spacy::util retains Layer 1 low-level helpers alongside Layer 4 loaders.
        assert_eq!(util::get_lang_class("xx").unwrap().lang_code(), "xx");
        let _ = util::ensure_path("demo");

        // Build FactoryRegistry with a serializable Pipe and a stateless FunctionPipe.
        let mut factories = FactoryRegistry::with_builtins();
        let mut kw_defaults = ConfigSection::new();
        kw_defaults.insert("keyword", ConfigValue::String(String::from("rust")));
        kw_defaults.insert("category", ConfigValue::String(String::from("TECH")));
        factories
            .register_factory(
                "keyword_cat",
                FactoryMeta::new("keyword_cat")
                    .with_default_config(kw_defaults)
                    .with_assigns(["doc.cats"]),
                |ctx| {
                    let keyword = match ctx.pipe_cfg().get("keyword") {
                        Some(ConfigValue::String(s)) => s.clone(),
                        _ => String::from("rust"),
                    };
                    let category = match ctx.pipe_cfg().get("category") {
                        Some(ConfigValue::String(s)) => s.clone(),
                        _ => String::from("TECH"),
                    };
                    Ok(Box::new(KeywordCatPipe {
                        name: ctx.name().to_string(),
                        keyword,
                        category,
                    }))
                },
            )
            .unwrap();
        factories
            .register_component(
                "require_cats_and_tag",
                FactoryMeta::new("require_cats_and_tag")
                    .with_requires(["doc.cats", "token.pos"])
                    .with_assigns(["doc._.reviewed"]),
                |doc| {
                    doc.cats_mut().insert(String::from("REVIEWED"), 1.0);
                    Ok(())
                },
            )
            .unwrap();

        // Start from spacy::blank("xx") and verify dynamic pipeline + pipe_analysis.
        let mut nlp: Language = blank_with_options(
            "xx",
            BlankOptions {
                factory_registry: Some(&factories),
                ..BlankOptions::default()
            },
        )
        .unwrap();
        nlp.add_pipe("keyword_cat", AddPipeOptions::new().with_name("kw"))
            .unwrap();
        nlp.add_pipe(
            "require_cats_and_tag",
            AddPipeOptions::new()
                .with_name("checker")
                .with_position(PipePosition::After(PipeTarget::from("kw"))),
        )
        .unwrap();

        let report: PipeAnalysisReport = nlp.analyze_pipes(true).unwrap();
        assert!(report.problems["kw"].is_empty());
        assert_eq!(report.problems["checker"], vec!["token.pos"]);

        // Scoped pipe selection with panic-safe restoration.
        nlp.with_select_pipes(Some(&["kw"]), None, |scoped| {
            let d = scoped.call("Rust is fast!").unwrap();
            assert_eq!(d.cats().get("TECH"), Some(&1.0));
            assert!(!d.cats().contains_key("REVIEWED"));
        })
        .unwrap();
        assert_eq!(nlp.pipe_names(), vec!["kw", "checker"]);

        // Parallel streaming pipe + pipe_tuples + DocBin persistence.
        let inputs = [
            "Rust builds safe pipelines.",
            "spaCy processes text.",
            "Rust and spaCy together!",
            "Parallel workers keep order.",
        ];
        let docs: Vec<Doc> = nlp
            .pipe_with_options(
                inputs.iter(),
                PipeOptions::new().with_batch_size(2).with_n_process(2),
            )
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(docs.len(), 4);
        assert_eq!(docs[0].cats().get("TECH"), Some(&1.0));
        assert_eq!(docs[1].cats().get("TECH"), Some(&0.0));
        assert_eq!(docs[2].cats().get("REVIEWED"), Some(&1.0));

        let mut bin = DocBin::new();
        for doc in &docs {
            bin.add(doc).unwrap();
        }
        let bin_bytes = bin.to_bytes().unwrap();
        let reloaded_docs = DocBin::from_bytes(&bin_bytes)
            .unwrap()
            .get_docs(Arc::clone(nlp.vocab()))
            .unwrap();
        assert_eq!(reloaded_docs.len(), 4);
        assert_eq!(reloaded_docs[0].text(), inputs[0]);

        // Full disk roundtrip via to_disk -> spacy::util::load_model_from_path.
        let mut hub = RegistryHub::new();
        hub.register("callbacks", "tag_meta.v1", |_| {
            Ok(Box::new(LanguageCallback::new(|mut lang| {
                lang.meta_mut()
                    .extra
                    .insert(String::from("callback_ran"), ExtValue::Bool(true));
                Ok(lang)
            })))
        })
        .unwrap();

        let cfg = util::load_config_from_str(
            r#"
[nlp]
lang = "xx"
pipeline = ["kw", "checker"]
after_pipeline_creation = {"@callbacks": "tag_meta.v1"}

[components]

[components.kw]
factory = "keyword_cat"
keyword = "spacy"
category = "NLP"

[components.checker]
factory = "require_cats_and_tag"
"#,
            &BTreeMap::new(),
            false,
        )
        .unwrap();

        let built = util::load_model_from_config(
            &cfg,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            built.meta().extra.get("callback_ran"),
            Some(&ExtValue::Bool(true))
        );

        let dir = std::env::temp_dir().join(format!(
            "spacy_facade_e2e_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        built.to_disk(&dir, &[]).unwrap();

        let restored = util::load_model_from_path(
            &dir,
            FromConfigOptions {
                factory_registry: Some(&factories),
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        let doc = restored.call("Hello spaCy!").unwrap();
        assert_eq!(doc.cats().get("NLP"), Some(&1.0));
        assert_eq!(doc.cats().get("REVIEWED"), Some(&1.0));

        // Plain blank("xx") sanity check.
        let simple = blank("xx").unwrap();
        assert_eq!(simple.call("ok").unwrap().text(), "ok");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn facade_end_to_end_layer5_matchers_filter_spans_kb_o4_and_concurrency() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::thread;

        static KB_SEQ: AtomicU64 = AtomicU64::new(0);

        // 1. Levenshtein & fuzzy default threshold
        assert_eq!(matcher::levenshtein("Google", "Goggle"), 1);
        assert!(levenshtein_compare("Goggle", "Google", -1));
        assert!(!levenshtein_compare("Same", "same", 0));

        // 2. TokenPattern builder & JSON parsing + Matcher (call/call_mut/on_match/GreedyMode/serialization)
        let nlp = blank("xx").unwrap();
        let vocab = Arc::clone(nlp.vocab());
        let mut doc = nlp
            .call("Apple Inc expanded in New York City yesterday")
            .unwrap();
        let deps = [
            "compound", "nsubj", "ROOT", "prep", "compound", "compound", "pobj", "npadvmod",
        ];
        let heads = [1, 2, 2, 2, 6, 6, 3, 2];
        for (i, (&dep, &head)) in deps.iter().zip(heads.iter()).enumerate() {
            doc.token_mut(i).unwrap().set_dep_str(dep).unwrap();
            doc.set_head(i, head).unwrap();
        }
        doc.token_mut(2).unwrap().set_pos(Pos::Verb);

        let mut token_matcher = Matcher::new(Arc::clone(&vocab));
        let org_pat = matcher::parse_token_patterns_from_json(
            r#"[{"ORTH": {"FUZZY1": "Aple"}}, {"ORTH": "Inc", "OP": "?"}]"#,
            true,
        )
        .unwrap();
        let org_id = token_matcher
            .add_with_options("ORG", vec![org_pat], None, Some(GreedyMode::Longest))
            .unwrap();
        let token_matches = token_matcher.call(&doc).unwrap();
        assert_eq!(token_matches, vec![Match::new(org_id, 0, 2)]);

        // Serialization round-trip
        let m_bytes = token_matcher.to_bytes().unwrap();
        let mut restored_matcher = Matcher::new(Arc::clone(&vocab));
        restored_matcher.from_bytes(&m_bytes).unwrap();
        assert_eq!(restored_matcher.call(&doc).unwrap(), token_matches);

        // on_match read-only guard vs call_mut
        let cb_hits = Arc::new(AtomicUsize::new(0));
        let cb_hits_clone = Arc::clone(&cb_hits);
        let cb: MatchCallback = Arc::new(move |_m, d, i, ms| {
            cb_hits_clone.fetch_add(1, Ordering::Relaxed);
            d.cats_mut().insert(format!("org_{i}"), ms[i].len() as f64);
            Ok(())
        });
        token_matcher
            .add_with_options(
                "ORG",
                vec![vec![TokenPattern::new().with_orth("Apple")]],
                Some(cb),
                Some(GreedyMode::Longest),
            )
            .unwrap();
        assert!(matches!(
            token_matcher.call(&doc),
            Err(SpacyError::InvalidInput(_))
        ));
        let mut mut_doc = doc.clone();
        assert_eq!(token_matcher.call_mut(&mut mut_doc).unwrap().len(), 1);
        assert_eq!(cb_hits.load(Ordering::Relaxed), 1);

        // 3. PhraseMatcher + spacy::util::filter_spans
        let mut phrase_matcher =
            PhraseMatcher::with_attr(Arc::clone(&vocab), AttrId::Lower).unwrap();
        let p_ny = nlp.call("new york").unwrap();
        let p_nyc = nlp.call("new york city").unwrap();
        let gpe_id = phrase_matcher.add("GPE", &[&p_ny, &p_nyc]).unwrap();
        let raw_phrase = phrase_matcher.call(&doc).unwrap();
        assert_eq!(raw_phrase.len(), 2);

        let raw_spans: Vec<Span<'_>> = raw_phrase
            .iter()
            .map(|m| m.as_span(&doc).unwrap())
            .collect();
        let filtered_spans = util::filter_spans(&raw_spans);
        assert_eq!(filtered_spans.len(), 1);
        assert_eq!(filtered_spans[0].text(), "New York City");
        assert_eq!(filtered_spans[0].label(), gpe_id);
        assert_eq!(
            util::filter_match_spans(&raw_phrase),
            vec![Match::new(gpe_id, 4, 7)]
        );

        // Verify spacy::util preserves Layer 1 & Layer 4 exports alongside filter_spans
        assert_eq!(util::get_lang_class("xx").unwrap().lang_code(), "xx");

        // 4. DependencyMatcher
        let mut dep_matcher = DependencyMatcher::with_validate(Arc::clone(&vocab), true);
        let dep_pat = matcher::parse_dep_pattern_from_json(
            r#"[
                {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": "nsubj"}},
                {"LEFT_ID": "verb", "REL_OP": ">++", "RIGHT_ID": "prep", "RIGHT_ATTRS": {"DEP": "prep"}},
                {"LEFT_ID": "prep", "REL_OP": ">++", "RIGHT_ID": "city", "RIGHT_ATTRS": {"ORTH": "City"}},
                {"LEFT_ID": "city", "REL_OP": ">-", "RIGHT_ID": "york", "RIGHT_ATTRS": {"ORTH": "York"}}
            ]"#,
            true,
        )
        .unwrap();
        let dep_id = dep_matcher.add("ACTION", vec![dep_pat]).unwrap();
        let dep_matches = dep_matcher.call(&doc).unwrap();
        assert_eq!(
            dep_matches,
            vec![DepMatch::new(dep_id, vec![2, 1, 3, 6, 5])]
        );

        // 5. InMemoryLookupKB + Candidate + O-4 boundary + disk round-trip + multithreaded concurrency
        assert!(matches!(
            InMemoryLookupKB::new(Arc::clone(&vocab), 128),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));
        let mut kb = InMemoryLookupKB::new(Arc::clone(&vocab), 0).unwrap();
        kb.add_entity("Q312", 120.5, &[]).unwrap();
        kb.add_entity("Q60", 980.0, &[]).unwrap();
        kb.add_alias("Apple Inc", &["Q312"], &[0.95]).unwrap();
        kb.add_alias("New York City", &["Q60"], &[1.0]).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "spacy_facade_kb_{}_{}",
            std::process::id(),
            KB_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        kb.to_disk(&dir, &[]).unwrap();
        let fresh_vocab = Arc::new(Vocab::new());
        let mut reloaded_kb = InMemoryLookupKB::new(Arc::clone(&fresh_vocab), 0).unwrap();
        reloaded_kb.from_disk(&dir, &[]).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let shared_matcher = Arc::new(restored_matcher);
        let shared_phrase = Arc::new(phrase_matcher);
        let shared_dep = Arc::new(dep_matcher);
        let shared_kb: Arc<dyn KnowledgeBase> = Arc::new(reloaded_kb);
        let shared_doc = Arc::new(doc);

        let mut handles = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&shared_matcher);
            let pm = Arc::clone(&shared_phrase);
            let dm = Arc::clone(&shared_dep);
            let k = Arc::clone(&shared_kb);
            let d = Arc::clone(&shared_doc);
            handles.push(thread::spawn(move || {
                assert_eq!(m.call(&d).unwrap().len(), 1);
                assert_eq!(pm.call(&d).unwrap().len(), 2);
                assert_eq!(dm.call(&d).unwrap().len(), 1);
                let sp = d.slice(4, 7).unwrap();
                let cands = k.get_candidates(sp).unwrap();
                assert_eq!(cands.len(), 1);
                assert_eq!(cands[0].entity_().unwrap().as_ref(), "Q60");
                assert!(matches!(
                    cands[0].entity_vector(),
                    Err(SpacyError::Unimplemented { deferred_id: "O-4" })
                ));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
