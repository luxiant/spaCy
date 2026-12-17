//! Pure safe Rust implementation of spaCy for tokenization, rule matching,
//! neural NLP pipelines, training, evaluation, and displaCy visualization.
//!
//! `spacy-resf` (library crate [`spacy`](crate)) is the top-level facade crate
//! unifying the nine core workspace crates into a single public API without a
//! separate `prelude` module. Default builds run deterministically on CPU with
//! pure safe Rust and require no Python runtime, C++ FFI, or external machine
//! learning frameworks. Requires Rust `1.95` or later (`edition = "2024"`).
//!
//! # Design Guarantees
//!
//! - **Memory safety:** Every core crate enforces `#![deny(unsafe_code)]`, with
//!   optional hardware FFI isolated strictly behind opt-in accelerator features.
//! - **Deterministic execution:** Fixed-seed MurmurHash2/3, ordered maps
//!   (`BTreeMap`), and explicit PRNG seeds produce reproducible outputs across
//!   runs and threads.
//! - **Thread-safe concurrent inference:** [`Language`], [`Vocab`],
//!   [`StringStore`], and pipeline components implement `Send + Sync` without
//!   global mutable registries.
//! - **Bounded untrusted I/O:** [`DocBin`], zlib streams, and local
//!   [`displacy::serve()`] HTTP/1.1 connections enforce explicit byte, entry,
//!   concurrency, and timeout limits.
//! - **Pure-MIT core isolation:** Satellite crates (`spacy-resf-udpipe`,
//!   `spacy-resf-stanza`, `spacy-resf-layout`, `spacy-resf-experimental`,
//!   `spacy-resf-transformers`, `spacy-resf-llm`) and the `spacy-resf-cli`
//!   binary remain decoupled from the root crate.
//!
//! # Feature Flags & Dependency Impact
//!
//! | Feature | Default | Enabled Capabilities | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Complete pure-Rust CPU library API across layers 1–7 and `displacy` | Pure-MIT core workspace crates only (zero GPU/FFI crates) |
//! | `cuda` | No | NVIDIA CUDA GPU linear algebra forwarding (`spacy-resf-tensor/cuda`, `spacy-resf-ml/cuda`, `spacy-resf-training/cuda`) | Adds `cudarc` (dynamic CUDA driver/cuBLAS loading) |
//! | `apple-accelerate` | No | Apple Silicon macOS Accelerate CBLAS/AMX backend forwarding | Links Apple `Accelerate` framework on macOS |
//!
//! # Quick Start
//!
//! ## Offline Blank Pipeline, Rule Matching, and `DocBin` Round-Trip
//!
//! ```rust
//! use std::sync::Arc;
//! use spacy::{
//!     AddPipeOptions, DocBin, Matcher, Pos, TokenPattern, blank,
//! };
//!
//! # fn main() -> spacy::Result<()> {
//! let mut nlp = blank("en")?;
//! nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
//!
//! let mut doc = nlp.call("Apple builds software. Rust runs safely.")?;
//! assert_eq!(doc.sents()?.len(), 2);
//!
//! if let Some(mut tok) = doc.token_mut(0) {
//!     tok.set_pos(Pos::Propn);
//! }
//! let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
//! matcher.add("ORG", vec![vec![TokenPattern::new().with_orth("Apple")]])?;
//! let hits = matcher.call(&doc)?;
//! assert_eq!(hits.len(), 1);
//!
//! let mut bin = DocBin::new();
//! bin.add(&doc)?;
//! let bytes = bin.to_bytes()?;
//! let restored = DocBin::from_bytes(&bytes)?.get_docs(Arc::clone(nlp.vocab()))?;
//! assert_eq!(restored[0].text(), doc.text());
//! # Ok(())
//! # }
//! ```
//!
//! ## Loading a Local Model Directory
//!
//! ```rust,no_run
//! use spacy::load;
//!
//! # fn main() -> spacy::Result<()> {
//! let nlp = load("/path/to/en_core_web_sm")?;
//! let doc = nlp.call("Apple is looking at buying U.K. startup for $1 billion.")?;
//! assert!(!doc.is_empty());
//! # Ok(())
//! # }
//! ```
//!
//! # Module & Re-export Navigation
//!
//! Frequently used entry points ([`blank`], [`load`], [`Language`], [`Doc`],
//! [`Token`], [`Span`], [`Vocab`], [`Tokenizer`], [`Matcher`], [`PhraseMatcher`],
//! [`DependencyMatcher`], [`init_nlp`], [`train`], [`pretrain()`],
//! [`evaluate_language`], [`Scorer`], [`Example`], [`Optimizer`], [`render_doc`])
//! are re-exported directly at the crate root. Full subsystem modules are exposed
//! under the following namespaces:
//!
//! | Module | Crate / Responsibility |
//! | --- | --- |
//! | [`config`], [`error`], [`hash`], [`map`], [`registry`], [`serde`] | `spacy-resf-infra`: [`SpacyError`]/[`Result`], MurmurHash, `PreshMap`, [`RegistryHub`], [`Config`], bounded JSON/MessagePack/YAML/zlib codecs |
//! | [`tensor`] | `spacy-resf-tensor`: dense/ragged/padded arrays, [`Ops`], [`CpuOps`], [`prefer_gpu`]/[`require_gpu`]/[`require_cpu`], `msgpack_numpy` and `.npy` I/O |
//! | [`alignments`] | `spacy-resf-alignments`: bidirectional token alignment (`get_alignments`, `get_alignments_strict`, [`Alignment`]) |
//! | [`attrs`], [`lex_attrs`], [`lexeme`], [`lookups`], [`morphology`], [`parts_of_speech`], [`strings`], [`structs`], [`symbols`], [`tokens`], [`typedefs`], [`vectors`], [`vocab`] | `spacy-resf-core`: [`Vocab`], [`StringStore`], [`Vectors`], [`Doc`], [`Token`], [`Span`], [`SpanGroup`], [`Retokenizer`], [`Underscore`], [`DocBin`] |
//! | [`defaults`], [`language`], [`pipe_analysis`], [`tokenizer`] | `spacy-resf-language`: [`Language`], [`Tokenizer`], [`DocTokenizer`], [`Pipe`], [`FactoryRegistry`], parallel streaming |
//! | [`kb`], [`lang`], [`matcher`], [`pipeline`] | `spacy-resf-rules` + `spacy-resf-ml`: matchers, [`InMemoryLookupKB`], rule components (`Sentencizer`, `EntityRuler`, `AttributeRuler`, `SpanRuler`, `Lemmatizer`), and neural components (`Tok2Vec`, `Tagger`, `Morphologizer`, `Senter`, `TextCategorizer`, `SpanCategorizer`, `EditTreeLemmatizer`, `DependencyParser`, `EntityRecognizer`, `EntityLinker`) |
//! | [`thinc`], [`ml`], [`parser_internals`], [`util`] | `spacy-resf-ml`: Thinc-compatible [`Model`]/[`LayerOp`], architectures, transition systems (`ArcEager`, `BiluoPushDown`), [`load`], [`set_pipeline_ops`] |
//! | [`training`], [`scorer`] | `spacy-resf-training`: [`Corpus`], [`Example`], [`Scorer`], [`Optimizer`], [`Schedule`], [`init_nlp`], [`train`], [`pretrain()`], [`evaluate_language`] |
//! | [`displacy`] | `spacy-resf-displacy`: XSS-safe SVG/HTML renderers (`dep`, `ent`, `span`) and bounded loopback preview server |
//!
//! # Migration Notes from Python spaCy
//!
//! Core domain names (`Language`, `Vocab`, `StringStore`, `Lexeme`, `Doc`,
//! `Token`, `Span`, `DocBin`, `Matcher`, `Example`, `Scorer`) and `_`-suffixed
//! string getters (`orth()` -> `u64` / `orth_()` -> string, `pos()` / `pos_()`)
//! mirror Python spaCy `v3.8.x` with five structural adaptations for Rust:
//!
//! - **Typed errors:** Python exceptions become [`Result<T>`] (`Result<T, SpacyError>`)
//!   carrying upstream error codes (such as `E018`, `E050`, `E949`) where defined.
//! - **Ownership and views:** [`Doc`] owns its token buffer and `Arc<Vocab>`;
//!   [`Token`] and [`Span`] are lightweight borrowed views, and mutations use
//!   `&mut Doc` or [`Doc::token_mut`].
//! - **No global registries:** Custom factories, registries, and dispatch hooks
//!   are passed explicitly through option structs ([`BlankOptions`],
//!   [`FromConfigOptions`], [`LoadOptions`], [`InitNlpOptions`], [`TrainOptions`])
//!   so multiple pipelines execute concurrently without lock contention.
//! - **Explicit pipeline invocation:** Call [`Language::call`] in place of
//!   `nlp("text")`, and [`Language::pipe_with_options`] with [`PipeOptions`] for
//!   multi-threaded streaming (`n_process > 1` runs OS threads inside one process).
//! - **No runtime pickle or dynamic Python code:** Arbitrary Python modules
//!   (`--code`), `pickle` blobs, and `spacy project` workflows are rejected
//!   explicitly rather than emulated unsafely.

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
// DD:DQ-110 — Unify spacy facade pipeline, lang, lookups, util, and top-level assembly entry points onto spacy-rules while keeping spacy::load omitted.
// DD:DQ-112 — Re-export spacy_tensor as spacy::tensor and core tensor/vector convenience symbols through the top-level facade.
// DD:DQ-140 — Unify spacy facade pipeline, util, and top-level assembly entry points onto spacy-ml and re-export spacy::thinc and spacy::ml.
// DD:DQ-156 — Expose top-level spacy::load, spacy::load_with_options, and LoadOptions.
// DD:DQ-157 — Re-export transition parser, NER, EntityLinker, parser_internals, and 21-factory surface without introducing spacy::prelude.
// DD:DQ-172 — Re-export prefer_gpu, require_gpu, require_cpu, is_gpu_available, set_pipeline_ops, and unified spacy::tensor accelerator surface.
// DD:DQ-186 — Re-export spacy::training, spacy::scorer, and core Layer 7 convenience symbols through the top-level facade without introducing spacy::prelude.
// DD:DQ-200 — Re-export training-2 orchestration types, option structs, GoldState, TrainingDispatchRegistry, and free-function entry points through top-level spacy facade without spacy::prelude.
// DD:DQ-214 — Re-export training-3 init_nlp, train, pretrain, summaries, and TrainingLogger/ConsoleLogger through top-level spacy facade without spacy::prelude.
// DD:DQ-227 — Re-export spacy::displacy, core visualization symbols, and util::default_models_dir through the top-level spacy facade without spacy::prelude.
// DD:DQ-235 — Re-export spacy_alignments as spacy::alignments while preserving spacy::training::alignment and spacy::Alignment backward compatibility.
// DD:DQ-238 — Expose spacy::alignments, DocTokenizer, and DocTokenizerFactory through the top-level spacy facade without spacy::prelude.
// DD:DQ-356 — Rename publishable workspace packages to spacy-resf/spacy-resf-* v1.0.0 while preserving [lib] name = "spacy" and internal library paths.
// DD:DQ-359 — Declare workspace metadata, include whitelists, and workspace lints with broken_intra_doc_links denied across publishable crates.
// DD:DQ-360 — Configure portable-only [package.metadata.docs.rs] features across feature-bearing publishable crates.
// DD:DQ-361 — Gate pkg-docs-1 on Windows/wasm32 cross-target checks, portable docs.rs builds, 8 optional features, and 6-stage CI.
// DD:DQ-363 — Standardize English crate-root and endpoint Rustdoc contracts across all 17 publishable crates without internal markers.
// DD:DQ-364 — Enforce missing_docs = "deny" at workspace lint root across all 17 publishable crates.
// DD:DQ-365 — Provide offline runnable Doc-tests across all 17 publishable crates and portable docs.rs doc-test gates.
// DD:DQ-366 — Unify root and 16 subcrate README.md files with verification matrix and Cargo.toml readme/include links.
// DD:DQ-367 — Ship Keep a Changelog 1.1.0 CHANGELOG.md and three offline examples included in root package manifest.
// DD:DQ-368 — Enforce 6-part pre-release public documentation audit and full quality gate suite.
// DD:F-2 — Keep public exports free of external crate types and unstable features.
pub mod alignments {
    //! Pure safe Rust bidirectional token alignment surface re-exported from `spacy_alignments`.
    pub use spacy_alignments::*;
}
pub mod displacy {
    //! Pure safe Rust displaCy visualization surface re-exported from `spacy_displacy`.
    pub use spacy_displacy::*;
}
pub use spacy_core::{
    AlignmentMode, AttrArray, AttrId, DEFAULT_OOV_PROB, Doc, DocBin, EMPTY_LEXEME, ExtValue,
    ExtensionRegistry, ExtensionSpec, ExtensionTarget, FloretConfig, HashId, LexAttrGetters,
    Lexeme, LexemeData, LookupKey, LookupValue, Lookups, MorphAnalysis, Morphology,
    MostSimilarResult, OOV_RANK, Pos, Retokenizer, SetEntsDefault, Span, SpanGroup, SpanRecord,
    SplitHead, StringStore, SymbolId, Table, Token, TokenAttrValue, TokenData, TokenMut,
    Underscore, UnderscoreMut, UserDataKey, Vectors, VectorsFindResult, VectorsMode, Vocab,
    VocabOptions, WritingSystem, attrs, get_string_id, hash_string, lex_attrs, lexeme, morphology,
    parts_of_speech, strings, structs, symbols, tokens, typedefs, vectors, vocab,
};
pub use spacy_displacy::{
    DepRenderer, DisplacyStyle, EntRenderer, ManualRenderData, RenderOptions, SpanRenderer,
    render_doc, render_docs, render_manual, render_manual_json, render_span,
};
#[cfg(not(target_arch = "wasm32"))]
pub use spacy_displacy::{DisplacyServer, ServeOptions, serve, serve_manual};
pub use spacy_infra::config::{
    Config, ConfigSection, ConfigValue, ResolvedConfig, ResolvedNode, ResolvedSection,
};
pub use spacy_infra::error::{Result, SpacyError};
pub use spacy_infra::registry::{FactoryFn, FactoryOutput, Registry, RegistryHub};
pub use spacy_infra::serde::{zlib_compress, zlib_decompress};
pub use spacy_infra::{config, error, hash, map, registry, serde};
pub use spacy_language::{
    AddPipeOptions, BeforeCreationCallback, BlankOptions, DocTokenizer, DocTokenizerFactory,
    ErrorHandler, FactoryContext, FactoryMeta, FactoryRegistry, FindIterMatcher, FromConfigOptions,
    FunctionPipe, Language, LanguageCallback, LanguageDefaults, LanguageMeta, LanguageRegistry,
    LanguageSpec, Pipe, PipeAnalysisReport, PipeOptions, PipePosition, PipeTarget, SearchMatcher,
    SpecialCaseToken, Tokenizer, TokenizerFactory, VectorsFactory, VectorsMetaInfo, XxLanguage,
    defaults, language, pipe_analysis, tokenizer,
};
pub use spacy_ml::models as ml;
pub use spacy_ml::{
    ArcEager, ArcRecord, Backprop, BeamCandidate, BeamConfig, BeamState, BiluoPushDown,
    CandidateGenerator, CustomCandidateBatchFn, CustomCandidateFn, CustomSuggesterFn,
    DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, DEFAULT_SPANCAT_KEY, DependencyParser,
    ENTITY_LINKER_NIL, EditNode, EditTree, EditTreeLemmatizer, EditTrees, EntityLinker,
    EntityLinkerOptions, EntityRecognizer, ForbiddenSpan, GradCheckReport, Initializer, KbFactory,
    LayerOp, ListenerCache, ListenerChannel, LoadOptions, Model, ModelContext, Morphologizer,
    MovesCfg, NULL_TREE_ID, ParserStepModel, ParserStepTrainer, Rng, SENTER_LABELS, Senter,
    SpanCategorizer, SpanSuggester, StateClass, StateSpan, Tagger, TextCategorizer, ThincValue,
    Tok2Vec, TokenSnapshot, TrainablePipe, TrainablePipeCore, Transition, TransitionParserCore,
    TransitionParserOptions, TransitionSystem, blank, blank_with_options, builtin_factory_registry,
    builtin_registry_hub, check_model_grads, check_softmax_ce_grads, connect_tok2vec_listeners,
    from_config, from_config_with_options, load, load_from_disk, load_from_disk_with_options,
    load_with_options, parser_internals, pipeline, register_builtin_factories,
    register_builtin_ml_registries, set_pipeline_ops, thinc, util,
};
pub use spacy_rules::{
    AttrMatcher, AttributeRuler, AttributeRulerRule, Candidate, CompareOp, CompiledRegex,
    CustomSpanFilterFn, DEFAULT_ENT_ID_SEP, DEFAULT_PUNCT_CHARS, DEFAULT_SPANS_KEY,
    DEFAULT_SUBTOK_LABEL, DepMatch, DepMatchCallback, DepPatternNode, DepRelOp, DependencyMatcher,
    EnLanguage, EntityRuler, EntityRulerOptions, EntityRulerPattern, ExtMatcher,
    FIRST_LONGEST_SPANS_FILTER, GreedyMode, InMemoryLookupKB, KnowledgeBase, LANG_ALIASES,
    Lemmatizer, LemmatizerLangRules, LemmatizerMode, Match, MatchCallback, MatchOptions, Matcher,
    MergeEntities, MergeSubtokens, PRIORITIZE_EXISTING_ENTS_FILTER, PRIORITIZE_NEW_ENTS_FILTER,
    PatternOp, PatternScalar, PhraseMatchCallback, PhraseMatcher, RulerPattern, Sentencizer,
    SpanFilterPolicy, SpanRuler, SpanRulerOptions, SpanRulerPattern, TokenPattern,
    builtin_language_registry, builtin_language_spec, filter_match_spans, filter_spans,
    get_lang_spec_from_registry, kb, lang, levenshtein, levenshtein_compare, load_lookups_from_dir,
    load_table_from_file, lookups, matcher, merge_entities, merge_subtokens,
    register_builtin_languages, resolve_lang_alias,
};
pub use spacy_tensor as tensor;
pub use spacy_tensor::{
    CpuOps, Floats1d, Floats2d, Ops, Padded, Ragged, is_gpu_available, prefer_gpu, require_cpu,
    require_gpu,
};
pub use spacy_training as training;
pub use spacy_training::scorer;
pub use spacy_training::{
    Alignment, BeforeUpdateCallback, ConsoleLogger, ConsoleLoggerOptions, Corpus, EvaluateOptions,
    Example, ExampleDict, GoldState, InitNlpOptions, InitializeOptions, LanguageTrainingExt,
    LoggerFactory, NoopLogger, Optimizer, PRFScore, PretrainCharacters, PretrainObjective,
    PretrainObjectiveFactory, PretrainOptions, PretrainSummary, PretrainVectorLoss,
    PretrainVectors, RehearseOptions, Schedule, ScorablePipe, ScoreMap, ScoreValue, Scorer,
    TokenizerScoringExt, TrainOptions, TrainSummary, TrainableComponent, TrainingDispatchRegistry,
    TrainingLogger, TrainingStepInfo, TransitionOracle, UpdateOptions, evaluate_language,
    evaluate_language_per_component, init_nlp, init_nlp_with_options, initialize_language,
    pretrain, pretrain_with_options, rehearse_language, resume_training_language, train,
    train_from_config, train_with_options, update_language, with_pipeline_averages,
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

        let empty_vecs = Vectors::new();
        assert!(empty_vecs.is_empty());
        assert_eq!(empty_vecs.shape(), (0, 0));

        let mut vecs = Vectors::with_shape(1, 2).unwrap();
        vecs.add(id, &[0.1, 0.2]).unwrap();
        assert_eq!(vecs.get(id).unwrap(), vec![0.1, 0.2]);
        assert_eq!(
            vecs.add(hash_string("overflow"), &[0.3, 0.4])
                .unwrap_err()
                .code(),
            Some("E060")
        );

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

        // 5. InMemoryLookupKB + Candidate + entity vectors + disk round-trip + multithreaded concurrency
        let mut kb = InMemoryLookupKB::new(Arc::clone(&vocab), 2).unwrap();
        kb.add_entity("Q312", 120.5, &[0.25, 0.75]).unwrap();
        kb.add_entity("Q60", 980.0, &[1.0, 2.0]).unwrap();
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
        assert_eq!(reloaded_kb.entity_vector_length(), 2);
        assert_eq!(reloaded_kb.get_vector("Q60").unwrap(), vec![1.0, 2.0]);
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
                assert_eq!(cands[0].entity_vector().unwrap(), vec![1.0, 2.0]);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn e2e_rules_english_tokenization_aliases_and_e048() {
        let nlp_en = crate::blank("en").unwrap();
        assert_eq!(nlp_en.lang(), "en");
        let text = "Dr. Smith can't miss a 20-year plan at 9a.m. for €100 or twenty 1st prizes!";
        let doc = nlp_en.call(text).unwrap();
        assert_eq!(doc.text(), text);

        let texts: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert!(texts.contains(&"Dr."));
        assert!(texts.contains(&"ca"));
        assert!(texts.contains(&"n't"));
        assert!(texts.contains(&"20"));
        assert!(texts.contains(&"-"));
        assert!(texts.contains(&"year"));
        assert!(texts.contains(&"a.m."));

        // Stop words, like_num, and NORM.
        assert!(nlp_en.vocab().is_stop_word("n't").unwrap());
        assert!(nlp_en.vocab().is_stop_word("for").unwrap());
        assert!(nlp_en.vocab().get_str("twenty").unwrap().like_num());
        assert!(nlp_en.vocab().get_str("1st").unwrap().like_num());
        assert_eq!(
            nlp_en
                .vocab()
                .get_str("€")
                .unwrap()
                .norm_()
                .unwrap()
                .as_ref(),
            "$"
        );

        // Alias normalization through blank and util::get_lang_class, plus E048 rejection.
        let nlp_mul = crate::blank("mul").unwrap();
        assert_eq!(nlp_mul.lang(), "xx");
        let nlp_eng = crate::blank("eng").unwrap();
        assert_eq!(nlp_eng.lang(), "en");
        assert_eq!(
            crate::util::get_lang_class("mul").unwrap().lang_code(),
            "xx"
        );
        assert_eq!(
            crate::util::get_lang_class("eng").unwrap().lang_code(),
            "en"
        );
        assert_eq!(crate::util::resolve_lang_alias("fre"), "fr");
        assert_eq!(crate::blank("zz").unwrap_err().code(), Some("E048"));
        assert_eq!(
            crate::util::get_lang_class("fra").err().unwrap().code(),
            Some("E048")
        );
    }

    #[test]
    fn e2e_rules_full_7_pipe_pipeline_with_external_lookups_and_pipe_analysis() {
        use std::collections::BTreeMap;
        use std::fs;
        use std::sync::atomic::{AtomicU64, Ordering};

        static LKP_SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "spacy_e2e_lkp_{}_{}",
            std::process::id(),
            LKP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();

        // Prepare external .json and .json.gz lemmatizer tables on disk.
        let mut rules_map = BTreeMap::new();
        rules_map.insert(
            String::from("verb"),
            crate::LookupValue::Array(vec![
                crate::LookupValue::Array(vec![
                    crate::LookupValue::String(String::from("ed")),
                    crate::LookupValue::String(String::new()),
                ]),
                crate::LookupValue::Array(vec![
                    crate::LookupValue::String(String::from("es")),
                    crate::LookupValue::String(String::from("e")),
                ]),
            ]),
        );
        crate::serde::write_json(
            dir.join("en_lemma_rules.json.gz"),
            &crate::LookupValue::Map(rules_map),
        )
        .unwrap();

        let mut idx_map = BTreeMap::new();
        idx_map.insert(
            String::from("verb"),
            crate::LookupValue::Array(vec![crate::LookupValue::String(String::from("open"))]),
        );
        crate::serde::write_json(
            dir.join("en_lemma_index.json"),
            &crate::LookupValue::Map(idx_map),
        )
        .unwrap();

        let mut nlp = crate::blank("en").unwrap();
        for pipe_name in [
            "sentencizer",
            "entity_ruler",
            "span_ruler",
            "attribute_ruler",
            "lemmatizer",
            "merge_entities",
            "merge_subtokens",
        ] {
            nlp.add_pipe(pipe_name, crate::AddPipeOptions::new())
                .unwrap();
        }

        nlp.get_pipe_mut("entity_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityRuler>()
            .unwrap()
            .add_patterns(vec![
                crate::EntityRulerPattern::phrase("ORG", "Apple Inc.").with_id("org-apple"),
            ])
            .unwrap();

        nlp.get_pipe_mut("span_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::SpanRuler>()
            .unwrap()
            .add(crate::SpanRulerPattern::phrase("LOC", "New York").with_id("loc-ny"))
            .unwrap();

        let mut verb_attrs = BTreeMap::new();
        verb_attrs.insert(
            crate::AttrId::Pos,
            crate::TokenAttrValue::Pos(crate::Pos::Verb),
        );
        nlp.get_pipe_mut("attribute_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::AttributeRuler>()
            .unwrap()
            .add(
                vec![vec![crate::TokenPattern::new().with_lower("opened")]],
                verb_attrs,
                0,
            )
            .unwrap();

        let lem = nlp
            .get_pipe_mut("lemmatizer")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::Lemmatizer>()
            .unwrap();
        assert_eq!(lem.mode(), crate::LemmatizerMode::Rule);
        assert_eq!(lem.lang_rules(), crate::LemmatizerLangRules::English);
        lem.load_lookups_from_dir(&dir, Some("en")).unwrap();

        // Validate pipe_analysis reports merge_subtokens requires token.dep while merge_entities is satisfied.
        let report = nlp.analyze_pipes(false).unwrap();
        assert!(report.problems["merge_entities"].is_empty());
        assert_eq!(report.problems["merge_subtokens"], vec!["token.dep"]);

        let doc = nlp
            .call("Apple Inc. opened in New York. Hello world!")
            .unwrap();
        assert_eq!(doc.sents().unwrap().len(), 2);
        assert_eq!(doc.get(0).unwrap().text(), "Apple Inc.");
        assert_eq!(doc.get(0).unwrap().ent_type_().unwrap().as_ref(), "ORG");
        assert_eq!(doc.get(1).unwrap().pos(), crate::Pos::Verb);
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "open");
        let ruler_spans = doc.spans_for("ruler").unwrap().unwrap();
        assert_eq!(ruler_spans.len(), 1);
        assert_eq!(ruler_spans[0].text(), "New York");

        // Verify merge_subtokens standalone behavior on a DEP-annotated doc.
        let mut sub_doc = crate::Doc::from_words(
            std::sync::Arc::clone(nlp.vocab()),
            &["co", "-", "author"],
            Some(&[false, false, false]),
        )
        .unwrap();
        sub_doc.token_mut(0).unwrap().set_dep_str("subtok").unwrap();
        sub_doc.token_mut(1).unwrap().set_dep_str("subtok").unwrap();
        sub_doc.token_mut(2).unwrap().set_dep_str("ROOT").unwrap();
        crate::merge_subtokens(&mut sub_doc, crate::DEFAULT_SUBTOK_LABEL).unwrap();
        assert_eq!(sub_doc.len(), 1);
        assert_eq!(sub_doc.get(0).unwrap().text(), "co-author");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn e2e_rules_from_config_disk_and_bytes_roundtrip() {
        use std::collections::BTreeMap;
        use std::fs;
        use std::sync::atomic::{AtomicU64, Ordering};

        static RT_SEQ: AtomicU64 = AtomicU64::new(0);

        let cfg = crate::util::load_config_from_str(
            r#"
[nlp]
lang = "eng"
pipeline = ["sentencizer", "entity_ruler", "span_ruler", "attribute_ruler", "lemmatizer", "merge_entities"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.entity_ruler]
factory = "entity_ruler"
overwrite_ents = true

[components.span_ruler]
factory = "span_ruler"
spans_key = "highlights"

[components.attribute_ruler]
factory = "attribute_ruler"

[components.lemmatizer]
factory = "lemmatizer"
mode = "lookup"

[components.merge_entities]
factory = "merge_entities"
"#,
            &BTreeMap::new(),
            false,
        )
        .unwrap();

        let mut nlp = crate::from_config(&cfg).unwrap();
        assert_eq!(nlp.lang(), "en");

        nlp.get_pipe_mut("entity_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityRuler>()
            .unwrap()
            .add_patterns(vec![crate::EntityRulerPattern::phrase("ORG", "Rust Lang")])
            .unwrap();
        nlp.get_pipe_mut("span_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::SpanRuler>()
            .unwrap()
            .add(crate::SpanRulerPattern::phrase("TECH", "Rust"))
            .unwrap();
        let mut ar_attrs = BTreeMap::new();
        ar_attrs.insert(
            crate::AttrId::Pos,
            crate::TokenAttrValue::Pos(crate::Pos::Verb),
        );
        nlp.get_pipe_mut("attribute_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::AttributeRuler>()
            .unwrap()
            .add(
                vec![vec![crate::TokenPattern::new().with_lower("ships")]],
                ar_attrs,
                0,
            )
            .unwrap();
        nlp.get_pipe_mut("lemmatizer")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::Lemmatizer>()
            .unwrap()
            .lookups_mut()
            .add_table("lemma_lookup")
            .unwrap()
            .set("ships", crate::LookupValue::String(String::from("ship")));

        let sample = "Rust Lang ships fast. Great!";
        let expected = nlp.call(sample).unwrap();

        // Disk roundtrip via to_disk -> util::load_model_from_path.
        let dir = std::env::temp_dir().join(format!(
            "spacy_e2e_rt_{}_{}",
            std::process::id(),
            RT_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        nlp.to_disk(&dir, &[]).unwrap();
        let from_disk =
            crate::util::load_model_from_path(&dir, crate::FromConfigOptions::default()).unwrap();
        let disk_doc = from_disk.call(sample).unwrap();
        assert_eq!(disk_doc.text(), expected.text());
        assert_eq!(disk_doc.len(), expected.len());
        assert_eq!(
            disk_doc.sents().unwrap().len(),
            expected.sents().unwrap().len()
        );
        assert_eq!(
            disk_doc.get(1).unwrap().lemma_().unwrap().as_ref(),
            expected.get(1).unwrap().lemma_().unwrap().as_ref()
        );
        assert_eq!(
            disk_doc.spans_for("highlights").unwrap().unwrap().len(),
            expected.spans_for("highlights").unwrap().unwrap().len()
        );

        // Bytes roundtrip via to_bytes -> from_bytes.
        let bytes = nlp.to_bytes(&[]).unwrap();
        let mut from_bytes = crate::from_config(&cfg).unwrap();
        from_bytes.from_bytes(&bytes, &[]).unwrap();
        let bytes_doc = from_bytes.call(sample).unwrap();
        assert_eq!(bytes_doc.len(), expected.len());
        assert_eq!(bytes_doc.get(0).unwrap().text(), "Rust Lang");
        assert_eq!(bytes_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "ship");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn e2e_rules_multithreaded_arc_language_determinism() {
        use std::sync::Arc;
        use std::thread;

        let mut nlp = crate::blank("en").unwrap();
        nlp.add_pipe("sentencizer", crate::AddPipeOptions::new())
            .unwrap();
        nlp.add_pipe("entity_ruler", crate::AddPipeOptions::new())
            .unwrap();
        nlp.get_pipe_mut("entity_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityRuler>()
            .unwrap()
            .add_patterns(vec![
                crate::EntityRulerPattern::phrase("ORG", "Apple Inc."),
                crate::EntityRulerPattern::phrase("GPE", "New York"),
            ])
            .unwrap();

        let shared = Arc::new(nlp);
        let input = "Apple Inc. expanded to New York. It can't stop!";
        let baseline = shared.call(input).unwrap();
        let baseline_tokens: Vec<&str> = baseline.iter().map(|t| t.text()).collect();
        let baseline_ents: Vec<(usize, usize, String)> = baseline
            .ents()
            .into_iter()
            .map(|e| (e.start(), e.end(), e.label_().unwrap().to_string()))
            .collect();

        thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let lang = Arc::clone(&shared);
                let expected_toks = &baseline_tokens;
                let expected_ents = &baseline_ents;
                handles.push(s.spawn(move || {
                    for _ in 0..8 {
                        let d = lang.call(input).unwrap();
                        let toks: Vec<&str> = d.iter().map(|t| t.text()).collect();
                        let ents: Vec<(usize, usize, String)> = d
                            .ents()
                            .into_iter()
                            .map(|e| (e.start(), e.end(), e.label_().unwrap().to_string()))
                            .collect();
                        assert_eq!(toks, *expected_toks);
                        assert_eq!(ents, *expected_ents);
                        assert_eq!(d.sents().unwrap().len(), 2);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn e2e_rules_entity_ruler_kb_candidates_and_entity_vectors() {
        use std::sync::Arc;

        let mut nlp = crate::blank("en").unwrap();
        nlp.add_pipe("entity_ruler", crate::AddPipeOptions::new())
            .unwrap();
        nlp.get_pipe_mut("entity_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityRuler>()
            .unwrap()
            .add_patterns(vec![
                crate::EntityRulerPattern::phrase("ORG", "Apple Inc.").with_id("Q312"),
                crate::EntityRulerPattern::phrase("GPE", "New York City").with_id("Q60"),
            ])
            .unwrap();

        let doc = nlp
            .call("Apple Inc. opened an office in New York City.")
            .unwrap();
        let ents = doc.ents();
        assert_eq!(ents.len(), 2);

        let mut kb = crate::InMemoryLookupKB::new(Arc::clone(nlp.vocab()), 3).unwrap();
        kb.add_entity("Q312", 500.0, &[1.0, 0.5, 0.25]).unwrap();
        kb.add_entity("Q60", 900.0, &[0.0, 2.0, 4.0]).unwrap();
        kb.add_alias("Apple Inc.", &["Q312"], &[0.9]).unwrap();
        kb.add_alias("New York City", &["Q60"], &[0.95]).unwrap();

        let org_cands = kb.get_candidates(ents[0]).unwrap();
        assert_eq!(org_cands.len(), 1);
        assert_eq!(org_cands[0].entity_().unwrap().as_ref(), "Q312");
        assert_eq!(org_cands[0].entity_vector().unwrap(), vec![1.0, 0.5, 0.25]);

        let gpe_cands = kb.get_candidates(ents[1]).unwrap();
        assert_eq!(gpe_cands.len(), 1);
        assert_eq!(gpe_cands[0].entity_().unwrap().as_ref(), "Q60");
        assert_eq!(gpe_cands[0].entity_vector().unwrap(), vec![0.0, 2.0, 4.0]);

        assert_eq!(kb.get_vector("UNKNOWN").unwrap(), vec![0.0, 0.0, 0.0]);
        assert_eq!(
            kb.add_entity("BAD", 1.0, &[1.0]).unwrap_err().code(),
            Some("E141")
        );
    }

    #[test]
    fn e2e_ml_1_tensor_vectors_doc_similarity_language_and_kb() {
        use std::collections::BTreeMap;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        static ML1_SEQ: AtomicU64 = AtomicU64::new(0);

        // 1. spacy::tensor primitives, CpuOps::new() vs deterministic() parity, msgpack_numpy, .npy
        let a = Floats2d::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Floats2d::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let fast = CpuOps::new();
        let det = CpuOps::deterministic();
        let c_fast = fast.gemm(&a, &b, false, false).unwrap();
        let c_det = det.gemm(&a, &b, false, false).unwrap();
        assert!(
            tensor::parity::allclose_f32(
                c_fast.as_slice().unwrap(),
                c_det.as_slice().unwrap(),
                tensor::parity::FloatTolerance::strict(),
            )
            .unwrap()
        );

        let v1 = Floats1d::from_vec(vec![3.0, 4.0]);
        assert!(
            (fast
                .dot(v1.as_slice().unwrap(), v1.as_slice().unwrap())
                .unwrap()
                - 25.0)
                .abs()
                < 1e-6
        );
        let ragged = Ragged::new(a.clone(), tensor::Ints1d::from_vec(vec![1, 1])).unwrap();
        assert_eq!(ragged.lengths.as_slice().unwrap(), &[1, 1]);
        let padded = Padded::new(
            tensor::Floats3d::from_vec(2, 1, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            tensor::Ints1d::from_vec(vec![1, 1]),
            tensor::Ints1d::from_vec(vec![2]),
            tensor::Ints1d::from_vec(vec![0]),
        )
        .unwrap();
        assert_eq!(padded.data.shape(), [2, 1, 2]);

        let mp_bytes = tensor::msgpack_numpy::dumps_floats2d(&a).unwrap();
        assert_eq!(tensor::msgpack_numpy::loads_floats2d(&mp_bytes).unwrap(), a);
        let npy_bytes = tensor::npy::write_floats2d_npy(&a).unwrap();
        assert_eq!(tensor::npy::read_floats2d_npy(&npy_bytes).unwrap(), a);

        let tensor_err = SpacyError::Tensor(String::from("shape mismatch"));
        assert_eq!(tensor_err.to_string(), "tensor error: shape mismatch");

        // 2. Language [nlp.vectors], VectorsMode::Default + Floret, most_similar, and disk .npy roundtrip
        let cfg = Config::from_str(
            r#"
[nlp]
lang = "en"

[nlp.vectors]
@vectors = "spacy.Vectors.v1"
name = "en_ml1_vecs"
shape = [4, 3]
"#,
        )
        .unwrap();
        let nlp = from_config(&cfg).unwrap();
        nlp.vocab()
            .set_vector_str("king", &[1.0, 0.0, 0.0])
            .unwrap();
        nlp.vocab()
            .set_vector_str("queen", &[0.8, 0.6, 0.0])
            .unwrap();
        nlp.vocab()
            .set_vector_str("apple", &[0.0, 0.0, 1.0])
            .unwrap();

        // Check Lexeme similarity and Doc/Token/Span static vector similarity
        let lex_king = nlp.vocab().get_str("king").unwrap();
        let lex_queen = nlp.vocab().get_str("queen").unwrap();
        assert!(lex_king.has_vector().unwrap());
        assert!((lex_king.similarity(&lex_queen).unwrap() - 0.8).abs() < 1e-6);

        let mut doc1 = nlp.call("king queen").unwrap();
        let doc2 = nlp.call("king apple").unwrap();
        assert!(doc1.has_vector().unwrap());
        assert!(
            doc1.get(0)
                .unwrap()
                .similarity(doc1.get(0).unwrap())
                .unwrap()
                == 1.0
        );
        assert!(
            (doc1
                .get(0)
                .unwrap()
                .similarity(doc1.get(1).unwrap())
                .unwrap()
                - 0.8)
                .abs()
                < 1e-6
        );
        assert!(doc1.similarity(&doc2).unwrap() > 0.0);

        // Attach Doc.tensor, retokenize (merge), and roundtrip Doc & DocBin
        let tensor_in = Floats2d::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        doc1.set_tensor(tensor_in).unwrap();
        assert_eq!(doc1.tensor().shape(), [2, 2]);
        assert_eq!(doc1.get(1).unwrap().tensor(), Some(&[3.0_f32, 4.0][..]));

        let mut doc_bin = DocBin::new();
        doc_bin.add(&doc1).unwrap();
        doc_bin.add(&doc2).unwrap();
        let bin_bytes = doc_bin.to_bytes().unwrap();
        let restored_bin = DocBin::from_bytes(&bin_bytes).unwrap();
        let restored_docs = restored_bin.get_docs(Arc::clone(nlp.vocab())).unwrap();
        assert_eq!(restored_docs[0].tensor().shape(), [2, 2]);
        assert!(restored_docs[1].tensor().is_empty());

        doc1.retokenize(|rt| {
            rt.merge(0..2, BTreeMap::new());
            Ok(())
        })
        .unwrap();
        assert_eq!(doc1.len(), 1);
        assert_eq!(doc1.tensor().shape(), [1, 2]);
        assert_eq!(doc1.get(0).unwrap().tensor(), Some(&[3.0_f32, 4.0][..]));
        assert!(nlp.vocab().has_vector_str("king queen").unwrap());

        // Language to_disk + load_from_disk persists vocab/vectors (.npy) and meta.vectors
        let dir = std::env::temp_dir().join(format!(
            "spacy_facade_ml1_{}_{}",
            std::process::id(),
            ML1_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        nlp.to_disk(&dir, &[]).unwrap();
        assert!(dir.join("vocab").join("vectors").is_file());
        let loaded = load_from_disk(&dir).unwrap();
        assert_eq!(
            loaded.vocab().get_vector_str("king").unwrap(),
            vec![1.0, 0.0, 0.0]
        );
        assert_eq!(loaded.meta().vectors.name.as_deref(), Some("en_ml1_vecs"));
        assert_eq!(loaded.meta().vectors.vectors, 4);
        assert_eq!(loaded.meta().vectors.width, 3);
        let _ = std::fs::remove_dir_all(&dir);

        // Floret mode via Vectors::new_floret
        let floret_data =
            Floats2d::from_vec(4, 2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0]).unwrap();
        let floret = Vectors::new_floret(
            Some(floret_data),
            None,
            FloretConfig {
                minn: 3,
                maxn: 4,
                hash_count: 2,
                hash_seed: 0,
                bow: String::from("<"),
                eow: String::from(">"),
            },
            Some(String::from("floret_test")),
            AttrId::Orth,
        )
        .unwrap();
        assert_eq!(floret.mode(), VectorsMode::Floret);
        assert_eq!(floret.n_keys(), 0);
        assert_eq!(floret.n_keys_signed(), -1);
        assert_eq!(floret.get_floret_str("hello").unwrap().len(), 2);

        // InMemoryLookupKB matrix + remove_entity consistency
        let mut kb = InMemoryLookupKB::new(Arc::clone(loaded.vocab()), 2).unwrap();
        kb.add_entity("Q1", 10.0, &[1.0, 2.0]).unwrap();
        kb.add_entity("Q2", 20.0, &[3.0, 4.0]).unwrap();
        kb.remove_entity("Q1").unwrap();
        assert_eq!(kb.entity_vectors_matrix().shape(), [1, 2]);
        assert_eq!(kb.get_vector("Q2").unwrap(), vec![3.0, 4.0]);
    }

    #[test]
    fn e2e_ml_2_facade_thinc_ml_16_factories_and_neural_pipeline() {
        // Verify top-level spacy::pipeline, spacy::thinc, spacy::ml, and 16 built-in factories.
        let factories = builtin_factory_registry().unwrap();
        assert_eq!(factories.factory_names().len(), 21);
        let hub = builtin_registry_hub().unwrap();
        assert!(hub.contains("architectures", "spacy.HashEmbedCNN.v2"));
        assert!(hub.contains("architectures", "spacy.Tagger.v2"));
        assert!(hub.contains("architectures", "spacy.Tok2VecListener.v1"));
        assert!(hub.contains("layers", "Linear.v1"));
        assert!(hub.contains("misc", "spacy.ngram_suggester.v1"));

        // Direct thinc & ml usage through facade
        let ops = CpuOps::deterministic();
        let mut lin: Model = thinc::linear(Some(2), Some(3));
        let x = ThincValue::Floats2d(Floats2d::from_vec(1, 3, vec![1.0, -1.0, 0.5]).unwrap());
        let ctx = ModelContext::new(&ops, &[], false);
        let mut rng = Rng::seed_from_u64(99);
        lin.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
        let y = lin.predict(x, &ctx).unwrap().into_floats2d().unwrap();
        assert_eq!(y.shape(), [1, 2]);

        // Assemble hybrid rule + neural pipeline from config via spacy::from_config
        let cfg_str = r#"
[nlp]
lang = "en"
pipeline = ["sentencizer", "tok2vec", "tagger", "textcat_multilabel"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 8
depth = 1
embed_size = 32
window_size = 1
maxout_pieces = 2
subword_features = false
pretrained_vectors = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null
normalize = false

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
upstream = "tok2vec"

[components.textcat_multilabel]
factory = "textcat_multilabel"

[components.textcat_multilabel.model]
@architectures = "spacy.TextCatBOW.v3"
exclusive_classes = false
ngram_size = 2
no_output_layer = false
length = 64
"#;
        let cfg = Config::from_str(cfg_str).unwrap();
        let mut nlp = from_config(&cfg).unwrap();
        assert_eq!(
            nlp.pipe_names(),
            vec!["sentencizer", "tok2vec", "tagger", "textcat_multilabel"]
        );

        {
            let t2v = nlp
                .get_pipe_mut("tok2vec")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<Tok2Vec>()
                .unwrap();
            TrainablePipe::initialize(t2v, 101).unwrap();
        }
        {
            let tagger = nlp
                .get_pipe_mut("tagger")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<Tagger>()
                .unwrap();
            tagger.add_label("NOUN").unwrap();
            tagger.add_label("VERB").unwrap();
            TrainablePipe::initialize(tagger, 102).unwrap();
        }
        {
            let tc = nlp
                .get_pipe_mut("textcat_multilabel")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<TextCategorizer>()
                .unwrap();
            tc.add_label("TECH").unwrap();
            tc.add_label("NEWS").unwrap();
            TrainablePipe::initialize(tc, 103).unwrap();
        }

        let doc = nlp.call("Rust builds fast. Safe code wins.").unwrap();
        assert_eq!(doc.sents().unwrap().len(), 2);
        assert_eq!(doc.tensor().shape(), [doc.len(), 8]);
        assert_eq!(doc.cats().len(), 2);
        for tok in doc.iter() {
            assert_ne!(tok.tag(), 0);
        }

        // Disk save & load roundtrip via spacy::util::load_model_from_path
        let dir = std::env::temp_dir().join(format!("spacy_facade_ml2_{}", std::process::id()));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        nlp.to_disk(&dir, &[]).unwrap();
        let reloaded = util::load_model_from_path(&dir, FromConfigOptions::default()).unwrap();
        let doc2 = reloaded.call("Rust builds fast. Safe code wins.").unwrap();
        assert_eq!(doc.tensor(), doc2.tensor());
        assert_eq!(doc.cats(), doc2.cats());
        let _ = std::fs::remove_dir_all(&dir);

        // Verify ml re-export helper works
        let _ = ml::build_tagger_model;
    }

    #[test]
    fn facade_end_to_end_ml3_spacy_load_parser_ner_and_entity_linker() {
        use std::sync::Arc;

        // Verify top-level spacy::load("blank:en") and 21 built-in factories
        let reg = builtin_factory_registry().unwrap();
        assert_eq!(reg.factory_names().len(), 21);
        let blank_nlp = load("blank:en").unwrap();
        assert_eq!(blank_nlp.lang(), "en");

        // Verify new symbols are re-exported at top-level spacy::*
        let beam_cfg = BeamConfig::new(4, 0.01).unwrap();
        assert_eq!(beam_cfg.width, 4);
        let _cand = CandidateGenerator::Default;
        let _st = StateClass::from_doc(&blank_nlp.call("hello").unwrap());
        let _ae = ArcEager::new(Arc::clone(blank_nlp.vocab().strings())).unwrap();
        let _bp = BiluoPushDown::new(Arc::clone(blank_nlp.vocab().strings()));

        // Assemble tok2vec + parser + ner + entity_linker, save, and reload via spacy::load_with_options
        let cfg = Config::from_str(
            r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "parser", "ner", "entity_linker"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = false
width = 8
depth = 1
embed_size = 32
window_size = 1
maxout_pieces = 2
subword_features = false

[components.parser]
factory = "parser"

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
hidden_width = 8
maxout_pieces = 2
use_upper = true

[components.parser.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
hidden_width = 8
maxout_pieces = 2
use_upper = true

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

[components.entity_linker]
factory = "entity_linker"
entity_vector_length = 4

[components.entity_linker.model]
@architectures = "spacy.EntityLinker.v2"
nO = 4

[components.entity_linker.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
"#,
        )
        .unwrap();

        let mut nlp = from_config(&cfg).unwrap();
        {
            let t2v = nlp
                .get_pipe_mut("tok2vec")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<Tok2Vec>()
                .unwrap();
            TrainablePipe::initialize(t2v, 301).unwrap();
        }
        {
            let p = nlp
                .get_pipe_mut("parser")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<DependencyParser>()
                .unwrap();
            p.initialize_labels(&["nsubj"]).unwrap();
            TrainablePipe::initialize(p, 302).unwrap();
        }
        {
            let n = nlp
                .get_pipe_mut("ner")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<EntityRecognizer>()
                .unwrap();
            n.initialize_labels(&["ORG"]).unwrap();
            TrainablePipe::initialize(n, 303).unwrap();
        }
        {
            let mut kb = InMemoryLookupKB::new(Arc::clone(nlp.vocab()), 4).unwrap();
            kb.add_entity("Q312", 10.0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
            kb.add_alias("Apple", &["Q312"], &[1.0]).unwrap();
            let el = nlp
                .get_pipe_mut("entity_linker")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<EntityLinker>()
                .unwrap();
            el.set_kb(Box::new(kb)).unwrap();
            TrainablePipe::initialize(el, 304).unwrap();
        }
        connect_tok2vec_listeners(&mut nlp).unwrap();

        let dir = std::env::temp_dir().join(format!("spacy_facade_ml3_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        nlp.to_disk(&dir, &[]).unwrap();

        let loaded = load_with_options(
            &dir,
            LoadOptions {
                ops: Some(Arc::new(CpuOps::deterministic())),
                ..LoadOptions::default()
            },
        )
        .unwrap();
        let doc = loaded.call("Apple ships hardware").unwrap();
        assert_eq!(doc.len(), 3);
        assert!(!doc.sents().unwrap().is_empty());
        assert_eq!(
            load("missing_model_abc_xyz_404").unwrap_err().code(),
            Some("E050")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn facade_ml4_accelerator_selection_and_set_pipeline_ops() {
        // DD:DQ-172 — Verify top-level spacy::{prefer_gpu, require_gpu, require_cpu, is_gpu_available, set_pipeline_ops}
        // and spacy::tensor accelerator detection/creation helpers.
        let cpu = require_cpu();
        assert_eq!(cpu.backend_kind(), tensor::BackendKind::Cpu);
        assert_eq!(cpu.device(), tensor::DeviceId::Cpu);
        assert!(!cpu.is_accelerated());

        let preferred = prefer_gpu(0);
        if is_gpu_available() {
            assert!(preferred.is_accelerated());
            assert!(require_gpu(0).is_ok());
        } else {
            assert_eq!(preferred.backend_kind(), tensor::BackendKind::Cpu);
            assert!(!preferred.is_accelerated());
            assert!(matches!(require_gpu(0), Err(SpacyError::Tensor(_))));
        }

        if !tensor::is_cuda_available() {
            assert_eq!(tensor::cuda_device_count(), 0);
            assert!(matches!(
                tensor::create_cuda_ops(0),
                Err(SpacyError::Tensor(_))
            ));
        }
        if !tensor::is_apple_accelerate_available() {
            assert!(matches!(
                tensor::create_apple_ops(),
                Err(SpacyError::Tensor(_))
            ));
        }

        let mut nlp = blank("en").unwrap();
        nlp.add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();
        assert_eq!(set_pipeline_ops(&mut nlp, require_cpu()), 0);
        nlp.add_pipe("tok2vec", AddPipeOptions::default()).unwrap();
        assert_eq!(set_pipeline_ops(&mut nlp, prefer_gpu(0)), 1);
    }

    #[test]
    fn facade_end_to_end_training1_surface() {
        // DD:DQ-186 — Verify spacy::training, spacy::scorer, and all Layer 7 convenience symbols.
        let nlp = blank("en").unwrap();
        let pred = nlp.make_doc("Apple grew fast.").unwrap();
        let dict = ExampleDict::from_json_str(
            r#"{
                "words": ["Apple", "grew", "fast", "."],
                "spaces": [true, true, false, false],
                "entities": [[0, 5, "ORG"]]
            }"#,
        )
        .unwrap();
        let ex: Example = Example::from_dict(pred, &dict).unwrap();
        let align: &Alignment = ex.alignment();
        assert_eq!(align.len_x(), 4);

        let tok_scores: ScoreMap = nlp.tokenizer().score(std::slice::from_ref(&ex)).unwrap();
        assert_eq!(
            tok_scores.get("token_acc").and_then(ScoreValue::as_f64),
            Some(1.0)
        );

        let scorer_engine = Scorer::new();
        let scores = scorer_engine.score(std::slice::from_ref(&ex)).unwrap();
        assert_eq!(scores.get("token_f"), Some(&ScoreValue::Scalar(1.0)));

        let mut prf = PRFScore::new();
        prf.tp = 3.0;
        prf.fp = 1.0;
        assert!((prf.precision() - 0.75).abs() < 1e-12);
        assert!(scorer::combine_score_weights(&scores, &std::collections::BTreeMap::new()) == 0.0);

        let mut opt: Optimizer = Optimizer::adam(training::AdamConfig::default()).unwrap();
        let mut sched = training::ConstantSchedule::new(0.001).unwrap();
        let sched_ref: &mut dyn Schedule = &mut sched;
        assert!((sched_ref.step() - 0.001).abs() < 1e-12);
        opt.step_schedules();

        let _corpus_ty: fn(training::CorpusConfig) -> Corpus = Corpus::new;
        let _hub = training::builtin_training_registry_hub().unwrap();
        let _disp = training::TrainingDispatchRegistry::new();

        // Confirm extension trait symbols are exported at crate root.
        fn _assert_traits<
            A: ScorablePipe,
            B: TrainableComponent,
            C: TransitionOracle,
            D: TokenizerScoringExt,
            E: LanguageTrainingExt,
        >() {
        }
    }

    #[test]
    fn facade_end_to_end_training2_language_orchestration_and_free_functions() {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let cfg = Config::from_str(
            r#"
[nlp]
lang = "en"
pipeline = ["sentencizer", "tok2vec", "tagger"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = false
width = 8
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
"#,
        )
        .unwrap();
        let mut nlp = from_config(&cfg).unwrap();
        set_pipeline_ops(&mut nlp, Arc::new(CpuOps::deterministic()));

        let mut dict1 = ExampleDict::new();
        dict1.tags = Some(vec![String::from("NNS"), String::from("VBP")]);
        dict1.sent_starts = Some(vec![Some(true), Some(false)]);
        let ex1 = Example::from_dict(nlp.make_doc("dogs run").unwrap(), &dict1).unwrap();

        let mut dict2 = ExampleDict::new();
        dict2.tags = Some(vec![String::from("NNS"), String::from("VBP")]);
        dict2.sent_starts = Some(vec![Some(true), Some(false)]);
        let ex2 = Example::from_dict(nlp.make_doc("cats jump").unwrap(), &dict2).unwrap();
        let batch = vec![ex1, ex2];

        // Verify top-level free functions & types re-exported by training-2 (DQ-200).
        let _reg = TrainingDispatchRegistry::new();
        let _init_opts = InitializeOptions::default();
        let _upd_opts = UpdateOptions::default();
        let _reh_opts = RehearseOptions::default();
        let _eval_opts = EvaluateOptions::default();
        let _gold_ty: Option<GoldState> = None;

        let opt_cfg = training::AdamConfig {
            learn_rate: training::FloatSchedule::constant(0.05).unwrap(),
            ..training::AdamConfig::default()
        };
        let mut sgd = initialize_language(
            &mut nlp,
            &batch,
            Some(Optimizer::adam(opt_cfg).unwrap()),
            55,
        )
        .unwrap();

        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for step in 0..25 {
            let mut losses = BTreeMap::new();
            update_language(
                &mut nlp,
                &batch,
                0.0,
                Some(&mut sgd),
                Some(&mut losses),
                &[],
                &[],
            )
            .unwrap();
            if step == 0 {
                first_loss = losses["tagger"];
            }
            last_loss = losses["tagger"];
        }
        assert!(last_loss < first_loss);

        let mut reh_opt = resume_training_language(&mut nlp, None, 56).unwrap();
        rehearse_language(&mut nlp, &batch, Some(&mut reh_opt), None, &[]).unwrap();

        let scores = evaluate_language(&nlp, &batch).unwrap();
        assert_eq!(
            scores.get("tag_acc").and_then(ScoreValue::as_f64),
            Some(1.0)
        );
        let per_comp = evaluate_language_per_component(&nlp, &batch).unwrap();
        assert!(per_comp.contains_key("tagger"));
        assert!(per_comp.contains_key("tokenizer"));
    }

    #[test]
    fn facade_end_to_end_training3_pretrain_init_nlp_train_logger_and_load() {
        use std::sync::Arc;

        let dir =
            std::env::temp_dir().join(format!("spacy_facade_training3_{}", std::process::id()));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).unwrap();

        let base = blank("en").unwrap();
        let train_spacy = dir.join("train.spacy");
        let mut bin = DocBin::new();
        for (words, tags) in [
            (
                &["Alice", "visits", "Berlin"][..],
                &["NNP", "VBZ", "NNP"][..],
            ),
            (&["dogs", "run", "fast"][..], &["NNS", "VBP", "RB"][..]),
            (&["Bob", "builds", "Paris"][..], &["NNP", "VBZ", "NNP"][..]),
            (&["cats", "jump", "high"][..], &["NNS", "VBP", "RB"][..]),
        ] {
            let mut doc =
                Doc::from_words(Arc::clone(base.vocab()), words, Some(&[true, true, false]))
                    .unwrap();
            for (i, &t) in tags.iter().enumerate() {
                doc.token_mut(i).unwrap().set_tag_str(t).unwrap();
            }
            bin.add(&doc).unwrap();
        }
        bin.to_disk(&train_spacy).unwrap();

        let raw_txt = dir.join("raw.txt");
        std::fs::write(
            &raw_txt,
            "Alice visits Berlin\ndogs run fast\nBob builds Paris\n",
        )
        .unwrap();

        // 1. Pretrain Tok2Vec through top-level spacy facade (DQ-214).
        let pt_dir = dir.join("pretrain");
        let pt_cfg = Config::from_str(&format!(
            r#"
[paths]
raw_text = "{raw}"

[system]
seed = 9

[nlp]
lang = "en"
pipeline = ["tok2vec"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[corpora]

[corpora.pretrain]
@readers = "spacy.PlainTextCorpus.v1"
path = ${{paths.raw_text}}
min_length = 2
max_length = 100

[pretraining]
max_epochs = 2
dropout = 0.0
n_save_every = null
n_save_epoch = 1
component = "tok2vec"
layer = ""
corpus = "corpora.pretrain"

[pretraining.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 3

[pretraining.objective]
@architectures = "spacy.PretrainCharacters.v1"
maxout_pieces = 2
hidden_size = 16
n_characters = 2

[pretraining.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.03
use_averages = true
"#,
            raw = raw_txt.display()
        ))
        .unwrap();
        let pt_sum: PretrainSummary = pretrain_with_options(
            &pt_cfg,
            &pt_dir,
            PretrainOptions {
                mask_prob: 0.0,
                ops: Some(Arc::new(CpuOps::deterministic())),
                ..PretrainOptions::default()
            },
        )
        .unwrap();
        assert_eq!(pt_sum.epochs_completed, 2);
        assert!(pt_dir.join("model1.bin").is_file());

        // 2. init_nlp + train + ConsoleLogger + spacy::load through top-level facade (DQ-214).
        let out_dir = dir.join("trained");
        let train_cfg = Config::from_str(&format!(
            r#"
[paths]
train = "{train}"
dev = "{train}"
init_tok2vec = "{t2v}"

[system]
seed = 9

[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger"]
disabled = []

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${{paths.train}}

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${{paths.dev}}

[training]
seed = ${{system.seed}}
dropout = 0.0
accumulate_gradient = 1
patience = 0
max_epochs = 20
max_steps = 0
eval_frequency = 5
frozen_components = []
annotating_components = []
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
tag_acc = 1.0

[training.logger]
@loggers = "spacy.ConsoleLogger.v2"
console_output = false

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 4

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.04
use_averages = true

[initialize]
vectors = null
init_tok2vec = ${{paths.init_tok2vec}}
vocab_data = null
lookups = null
tokenizer = {{}}
before_init = null
after_init = null

[initialize.components]
"#,
            train = train_spacy.display(),
            t2v = pt_dir.join("model1.bin").display()
        ))
        .unwrap();

        let _logger_type_check: ConsoleLogger = ConsoleLogger::new();
        let (_nlp, summary): (Language, TrainSummary) = train_from_config(
            &train_cfg,
            Some(&out_dir),
            InitNlpOptions {
                ops: Some(Arc::new(CpuOps::deterministic())),
                ..InitNlpOptions::default()
            },
            TrainOptions {
                ops: Some(Arc::new(CpuOps::deterministic())),
                ..TrainOptions::default()
            },
        )
        .unwrap();
        let best_score = summary.best_score.unwrap();
        assert!(
            best_score >= 0.9,
            "expected facade tag_acc >= 0.9, got {best_score}"
        );

        let reloaded = load(summary.best_model_path.unwrap()).unwrap();
        let exs = Corpus::new(training::CorpusConfig::new(&train_spacy))
            .read(&reloaded)
            .unwrap();
        let eval = evaluate_language(&reloaded, &exs).unwrap();
        assert!(eval.get("tag_acc").and_then(ScoreValue::as_f64).unwrap() >= 0.9);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn facade_reexports_displacy_and_default_models_dir_training_4() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let vocab = std::sync::Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            std::sync::Arc::clone(&vocab),
            &["Apple", "builds", "Rust"],
            Some(&[true, true, false]),
        )
        .unwrap();
        let org_id = vocab.strings().add("ORG").unwrap();
        doc.set_ents(
            &[SpanRecord::with_label(0, 1, org_id)],
            SetEntsDefault::Outside,
        )
        .unwrap();

        let ent_html =
            displacy::render_doc(&doc, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
        assert!(ent_html.contains("Apple"));
        assert!(ent_html.contains("ORG"));

        let top_html = render_manual(
            &[ManualRenderData::Ent(displacy::ManualEntData {
                text: String::from("Berlin"),
                ents: vec![displacy::ManualEntSpan {
                    start: 0,
                    end: 6,
                    label: String::from("GPE"),
                    kb_id: String::new(),
                    kb_url: String::from("#"),
                }],
                title: None,
                settings: Default::default(),
            })],
            DisplacyStyle::Ent,
            &RenderOptions::default(),
        )
        .unwrap();
        assert!(top_html.contains("Berlin"));

        // Verify DisplacyServer is re-exported at both spacy::* and spacy::displacy::*.
        let server = DisplacyServer::start_docs(
            &[&doc],
            DisplacyStyle::Ent,
            &RenderOptions::default(),
            &ServeOptions {
                host: String::from("127.0.0.1"),
                port: 0,
                auto_select_port: false,
            },
        )
        .unwrap();
        let mut stream = TcpStream::connect(server.local_addr()).unwrap();
        stream
            .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(response.contains("Apple"));
        server.shutdown();

        // Verify spacy::util::default_models_dir() path parity.
        let _models_dir: Option<std::path::PathBuf> = util::default_models_dir();
        assert_eq!(
            util::default_models_dir(),
            training::util::default_models_dir()
        );
    }

    #[test]
    fn facade_end_to_end_sat_bridge_1_alignments_and_doc_tokenizer() {
        use std::any::Any;
        use std::sync::Arc;

        // 1. Verify spacy::alignments re-export and type identity with spacy::Alignment / spacy::training::alignment.
        let (a2b, b2a) = alignments::get_alignments(&["a", "bc"], &["ab", "c"]);
        assert_eq!(a2b, vec![vec![0], vec![0, 1]]);
        assert_eq!(b2a, vec![vec![0, 1], vec![1]]);
        let strict: Alignment =
            alignments::Alignment::from_strings_strict(&["a", "b"], &["ab"]).unwrap();
        let compat: training::alignment::Alignment = strict.clone();
        assert_eq!(compat.x2y_at(0), &[0]);
        assert_eq!(compat.y2x_at(0), &[0, 1]);
        assert_eq!(
            alignments::get_alignments_strict(&["foo"], &["bar"])
                .unwrap_err()
                .code(),
            Some("E949")
        );

        // 2. Verify custom non-serializable DocTokenizer + DocTokenizerFactory via top-level facade & load_with_options.
        struct FacadeMockTokenizer {
            vocab: Arc<Vocab>,
        }

        impl DocTokenizer for FacadeMockTokenizer {
            fn tokenize(&self, text: &str) -> Result<Doc> {
                if text.is_empty() {
                    return Ok(Doc::new(Arc::clone(&self.vocab)));
                }
                let words: Vec<&str> = text.split('-').filter(|s| !s.is_empty()).collect();
                let spaces = vec![false; words.len()];
                Doc::from_words(Arc::clone(&self.vocab), &words, Some(&spaces))
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        let mut hub = builtin_registry_hub().unwrap();
        hub.register("tokenizers", "facade.hyphen.v1", |_| {
            Ok(Box::new(DocTokenizerFactory::new(|_, vocab| {
                Ok(Box::new(FacadeMockTokenizer { vocab }))
            })))
        })
        .unwrap();

        let cfg = Config::from_str(
            r#"
[nlp]
lang = "en"
pipeline = ["sentencizer"]

[nlp.tokenizer]
@tokenizers = "facade.hyphen.v1"

[components]

[components.sentencizer]
factory = "sentencizer"
"#,
        )
        .unwrap();

        let nlp = from_config_with_options(
            &cfg,
            FromConfigOptions {
                registry_hub: Some(&hub),
                ..FromConfigOptions::default()
            },
        )
        .unwrap();
        assert!(nlp.default_tokenizer().is_none());
        assert!(nlp.tokenizer_as::<FacadeMockTokenizer>().is_some());
        assert!(!nlp.tokenizer().is_serializable());

        let doc = nlp.call("rust-spacy-bridge").unwrap();
        assert_eq!(doc.len(), 3);
        let ex = Example::new(doc.clone(), doc).unwrap();
        let tok_scores = nlp.tokenizer().score(std::slice::from_ref(&ex)).unwrap();
        assert_eq!(
            tok_scores.get("token_acc").and_then(ScoreValue::as_f64),
            Some(1.0)
        );

        let dir =
            std::env::temp_dir().join(format!("spacy_facade_sat_bridge_1_{}", std::process::id()));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        nlp.to_disk(&dir, &[]).unwrap();
        assert!(!dir.join("tokenizer").exists());

        let reloaded = load_with_options(
            &dir,
            LoadOptions {
                registry_hub: Some(&hub),
                ..LoadOptions::default()
            },
        )
        .unwrap();
        assert!(reloaded.tokenizer_as::<FacadeMockTokenizer>().is_some());
        assert_eq!(reloaded.call("one-two").unwrap().len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
