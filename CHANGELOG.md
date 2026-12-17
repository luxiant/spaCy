# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-17

### Added
- Release the `spacy-resf` workspace (`spacy-resf` facade with library name `spacy`, nine core internal crates, `spacy-resf-cli`, and six independent MIT satellite crates) under Rust `1.95` (`edition = "2024"`).
- Add foundational infrastructure (`spacy-resf-infra`): `SpacyError`/`Result`, deterministic MurmurHash2/3, `PreshMap`, `PreshCounter`, `BloomFilter`, typed `Registry`/`RegistryHub`, `.cfg` `Config` interpolation and resolution, and bounded JSON, JSONL, MessagePack, YAML, and zlib codecs.
- Add deterministic tensor and alignment layers (`spacy-resf-tensor`, `spacy-resf-alignments`): dense/ragged/padded arrays, `msgpack_numpy` and `.npy` codecs, object-safe `Ops` with pure-Rust `faer` `CpuOps` plus optional `cuda` (`CudaOps`) and `apple-accelerate` (`AppleOps`) features, and bidirectional token alignment (`get_alignments`, `get_alignments_strict`, `Alignment`).
- Add core linguistic containers (`spacy-resf-core`): integer symbols and attributes, `Pos`, `StringStore`, `Lexeme`, `Morphology`, `Lookups`, dense and Floret `Vectors`, thread-safe `Vocab`, `Doc`, `Token`, `Span`, `SpanGroup`, `Retokenizer`, `Underscore`, `AttrArray`, and wire-compatible `.spacy` `DocBin`.
- Add language orchestration and rule processing (`spacy-resf-language`, `spacy-resf-rules`): non-destructive `Tokenizer`, polymorphic `DocTokenizer`, `Pipe`, `FactoryRegistry`, `analyze_pipes`, multi-threaded `Language`, `Matcher`, `PhraseMatcher`, `DependencyMatcher`, `InMemoryLookupKB`, seven rule components (`Sentencizer`, `MergeEntities`, `MergeSubtokens`, `EntityRuler`, `AttributeRuler`, `SpanRuler`, `Lemmatizer`), `EnLanguage`, `LANG_ALIASES`, and external `lookups` loaders.
- Add neural pipelines, training, evaluation, visualization, and CLI (`spacy-resf-ml`, `spacy-resf-training`, `spacy-resf-displacy`, `spacy-resf-cli`): Thinc-compatible `Model`/`LayerOp`, `ArcEager`/`BiluoPushDown` transition systems, ten trainable neural components (`Tok2Vec`, `Tagger`, `Morphologizer`, `Senter`, `TextCategorizer`, `SpanCategorizer`, `EditTreeLemmatizer`, `DependencyParser`, `EntityRecognizer`, `EntityLinker`), `load`/`set_pipeline_ops`, `Corpus`/`Example`/`Scorer`/`Schedule`/`Optimizer`/`init_nlp`/`train`/`pretrain`/`ConsoleLogger`, `wasm32`-compatible displaCy renderers with loopback `serve`, and the 16-subcommand `spacy-resf` CLI.
- Add six independent MIT satellite crates isolated from the root `spacy-resf` dependency graph: `spacy-resf-udpipe`, `spacy-resf-stanza`, `spacy-resf-layout` (optional `pdf`), `spacy-resf-experimental` (optional `cuda`/`apple-accelerate`), `spacy-resf-transformers` (optional `hub`, `candle-cuda`, `candle-metal`, `candle-accelerate`), and `spacy-resf-llm` (optional `rest`, `hf`).
- Add standalone offline runnable examples (`examples/basic_pipeline.rs`, `examples/train_and_evaluate.rs`, `examples/displacy_render.rs`), crate-root Rustdoc documentation with `missing_docs = "deny"` and `broken_intra_doc_links = "deny"`, and offline Doc-tests across all 17 publishable crates.

### Security
- Enforce `#![deny(unsafe_code)]` across all publishable crates, isolating optional hardware accelerator FFI strictly behind opt-in features.
- Reject Python `pickle` deserialization (`.bin`, `.pt`, `.pth`, `.pkl`), dynamic `catalogue` `entry_points`, CLI `--code`/`-c` execution, and Python `LangChain` wrappers with typed errors.
- Enforce explicit byte, entry, concurrency, and timeout bounds across `DocBin` (512 MiB default), zlib streams, CoNLL-U inputs (256 MiB), `safetensors` headers (100 MiB) with finite-value validation, CLI HTTP/archive extraction (Zip Slip and decompression-bomb checks), and loopback `displacy::serve` connections (5-second timeouts, 16 KiB header cap, 16 concurrent connections, panic isolation).
- Escape all displaCy HTML/SVG output and restrict knowledge-base URLs to `http`/`https`.

### Scope Notes
- Core language rules ship `xx`, `en`, `LANG_ALIASES` (73 canonical codes, 94 aliases), and external `lookups` loaders; static rule packs for the remaining 73 languages and `spacy-lookups-data` tables are excluded from `1.0.0` and may be supplied via `LanguageDefaults`/`LanguageRegistry`.
- Auxiliary workflow, terminal, and legacy packages (`weasel`/`spacy project`, `wasabi`, `spacy-loggers`, `spacy-legacy`) are excluded in favor of built-in `ConsoleLogger` and `CliIo`.
- `spacy-resf-llm --features hf` validates local `safetensors` directories and exposes `tokenizers` and `LocalTextGenerator` boundaries rather than an embedded generative Causal LM inference engine.
- Default builds execute deterministically on CPU; hardware accelerators (`cuda`, `apple-accelerate`, `candle-cuda`, `candle-metal`, `candle-accelerate`) and external runtime/network integrations (`pdf`, `hub`, `rest`, `hf`) require opt-in Cargo features.
