# spacy-resf

[![Crates.io](https://img.shields.io/crates/v/spacy-resf.svg?style=flat)](https://crates.io/crates/spacy-resf)
[![docs.rs](https://img.shields.io/docsrs/spacy-resf?style=flat)](https://docs.rs/spacy-resf)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation-and-feature-flags)
[![Edition](https://img.shields.io/badge/edition-2024-blue?style=flat)](#installation-and-feature-flags)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat)](LICENSE)

`spacy-resf` (library crate `spacy`) is a pure safe Rust implementation of spaCy (`v3.8.x` baseline) for tokenization, rule matching, neural NLP pipelines, training, evaluation, and displaCy visualization. Default builds execute deterministically on CPU with `#![deny(unsafe_code)]`, requiring no Python runtime, no C++ FFI, and no external machine learning framework. This workspace is an independent pure-Rust implementation informed by Explosion AI's spaCy (`v3.8.x`) and Thinc.

## Design Guarantees and Key Capabilities

- **Safe Rust boundary:** Every publishable crate enforces `#![deny(unsafe_code)]`, with optional GPU and BLAS FFI isolated strictly behind opt-in accelerator features.
- **Deterministic execution:** Fixed-seed MurmurHash2/3, ordered `BTreeMap` collections, and explicit PRNG seeds produce repeatable outputs across runs and concurrent threads.
- **Lock-free concurrent inference:** `Language`, `Vocab`, `StringStore`, `Matcher`, and pipeline components implement `Send + Sync` without mutable global registries.
- **Bounded untrusted I/O:** `DocBin` archives, zlib streams, CoNLL-U inputs, `safetensors` checkpoints, CLI `.tar.gz`/`.whl` extraction, and loopback `displacy::serve` connections enforce explicit byte, entry, concurrency, and timeout caps.
- **Complete core pipeline and training stack:** Covers non-destructive tokenization, `Matcher`/`PhraseMatcher`/`DependencyMatcher`, `InMemoryLookupKB`, seven rule components, ten trainable neural components (`Tok2Vec`, `Tagger`, `Morphologizer`, `Senter`, `TextCategorizer`, `SpanCategorizer`, `EditTreeLemmatizer`, `DependencyParser`, `EntityRecognizer`, `EntityLinker`), `init_nlp`/`train`/`pretrain`/`Scorer`, displaCy rendering, and a 16-subcommand CLI.
- **Isolated MIT satellite crates:** Optional extensions (`spacy-resf-udpipe`, `spacy-resf-stanza`, `spacy-resf-layout`, `spacy-resf-experimental`, `spacy-resf-transformers`, `spacy-resf-llm`, `spacy-resf-community-pipeline`) live as separate workspace crates and never pollute the root `spacy-resf` dependency graph.

## Installation and Feature Flags

Requires Rust `1.95` or later (`edition = "2024"`).

```bash
cargo add spacy-resf
```

Or add the dependency directly in `Cargo.toml`:

```toml
[dependencies]
spacy-resf = "1.0"
```

The library crate name is `spacy`:

```rust
use spacy::{AddPipeOptions, blank};
```

### Feature Flags

Default builds execute on CPU using pure safe Rust (`faer`) with zero GPU or BLAS FFI dependencies.

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Complete pure-Rust CPU library API across tokenization, rules, neural pipelines, training, evaluation, and displaCy | Pure-MIT core workspace crates only (zero GPU/FFI crates) |
| `cuda` | No | NVIDIA CUDA GPU acceleration forwarded to `spacy-resf-tensor`, `spacy-resf-ml`, and `spacy-resf-training` | Adds `cudarc` (dynamic CUDA driver and cuBLAS loading) |
| `apple-accelerate` | No | Apple Silicon macOS Accelerate CBLAS/AMX acceleration forwarded to `spacy-resf-tensor`, `spacy-resf-ml`, and `spacy-resf-training` | Links Apple `Accelerate` framework on macOS |

## Quick Start

### Offline Blank Pipeline, Rule Matching, and `DocBin` Round-Trip

Run tokenization, sentence segmentation, token pattern matching, and `.spacy` binary serialization entirely in memory without downloading models:

```rust
use std::sync::Arc;
use spacy::{AddPipeOptions, DocBin, Matcher, Pos, TokenPattern, blank};

fn main() -> spacy::Result<()> {
    let mut nlp = blank("en")?;
    nlp.add_pipe("sentencizer", AddPipeOptions::default())?;

    let mut doc = nlp.call("Apple builds software. Rust runs safely.")?;
    assert_eq!(doc.sents()?.len(), 2);

    if let Some(mut tok) = doc.token_mut(0) {
        tok.set_pos(Pos::Propn);
    }
    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher.add("ORG", vec![vec![TokenPattern::new().with_orth("Apple")]])?;
    assert_eq!(matcher.call(&doc)?.len(), 1);

    let mut bin = DocBin::new();
    bin.add(&doc)?;
    let bytes = bin.to_bytes()?;
    let restored = DocBin::from_bytes(&bytes)?.get_docs(Arc::clone(nlp.vocab()))?;
    assert_eq!(restored[0].text(), doc.text());
    Ok(())
}
```

### Loading a Local Model Directory

```rust
use spacy::load;

fn main() -> spacy::Result<()> {
    let nlp = load("/path/to/en_core_web_sm")?;
    let doc = nlp.call("Apple is looking at buying U.K. startup for $1 billion.")?;
    println!("tokens={}, ents={}", doc.len(), doc.ents().len());
    Ok(())
}
```

## CLI Usage

Install the `spacy-resf` binary from `spacy-resf-cli`:

```bash
cargo install spacy-resf-cli --version 1.1.0
```

Optional accelerator and community language segmenter builds:

```bash
cargo install spacy-resf-cli --version 1.1.0 --features cuda
cargo install spacy-resf-cli --version 1.1.0 --features apple-accelerate
cargo install spacy-resf-cli --version 1.1.0 --features community-segmenters
```

Representative commands:

```bash
# Inspect environment and installed models
spacy-resf info

# List and filter community multilingual pipelines (or install with SHA-256 verification)
spacy-resf download --community --list
spacy-resf download --community --list --component ner

# Generate and fill a training configuration
spacy-resf init config config.cfg --lang en --pipeline tagger,ner
spacy-resf init fill-config base_config.cfg config.cfg

# Convert CoNLL-U or JSON data into .spacy DocBin archives
spacy-resf convert corpus.conllu ./out

# Train, evaluate, apply, and package a pipeline
spacy-resf train config.cfg --output ./output --paths.train train.spacy --paths.dev dev.spacy
spacy-resf evaluate ./output/model-best dev.spacy --output metrics.json
spacy-resf apply ./output/model-best inputs.jsonl out.spacy
spacy-resf package ./output/model-best ./packages --build sdist
```

| Subcommand Group | Commands | Purpose |
| --- | --- | --- |
| `init` | `init config`, `init fill-config`, `init labels` | Generate base configs, fill defaults, and inspect corpus labels |
| `convert` | `convert` | Convert CoNLL-U, JSON, JSONL, or `.spacy` data into `.spacy` or JSON |
| `debug` | `debug config`, `debug data`, `debug model` | Validate config graphs, corpus statistics, and neural layer shapes |
| `find-threshold` | `find-threshold` | Sweep `textcat_multilabel` / `spancat` probability thresholds |
| `info` | `info` | Print runtime and installed model metadata |
| `assemble` | `assemble` | Instantiate and persist a pipeline directly from `config.cfg` |
| `train` / `pretrain` | `train`, `pretrain` | Supervised training loop and `Tok2Vec` pretraining |
| `evaluate` / `apply` | `evaluate`, `apply` | Score pipelines against `.spacy` corpora and batch-annotate inputs |
| `benchmark` | `benchmark speed`, `benchmark accuracy` | Measure throughput (WPS/DPS) and accuracy |
| `package` / `download` | `package`, `download` | Create deterministic `.tar.gz` sdists and install official or community model archives |

## Migration from Python spaCy

Core domain names (`Language`, `Vocab`, `StringStore`, `Lexeme`, `Doc`, `Token`, `Span`, `DocBin`, `Matcher`, `Example`, `Scorer`) and `_`-suffixed string getters (`orth()` / `orth_()`, `pos()` / `pos_()`) follow Python spaCy `v3.8.x`.

| Aspect | Python spaCy (`v3.8.x`) | `spacy-resf` (`1.0`) |
| --- | --- | --- |
| Error handling | Exceptions | Typed `spacy::Result<T>` (`Result<T, SpacyError>`) with upstream codes (`E018`, `E050`, `E949`) |
| Ownership and views | Reference-counted `Token`/`Span` back-pointers | `Doc` owns tokens and `Arc<Vocab>`; `Token`/`Span` are borrowed views; mutate via `&mut Doc` or `Doc::token_mut` |
| Pipeline invocation | `nlp("text")` | `nlp.call("text")?` and `nlp.pipe_with_options(...)` |
| Registries and extensions | Global `@Language.factory`, `Doc.set_extension` | Explicit `FactoryRegistry`, `RegistryHub`, `TrainingDispatchRegistry`, and per-`Vocab` `ExtensionRegistry` |
| Concurrency | GIL-bound / `multiprocessing` | `Send + Sync` `Arc<Language>` shared across OS threads inside one process |
| Dynamic Python code & pickle | `--code`, `pickle`, `entry_points` | Rejected explicitly with typed errors |

## Architecture and Workspace Layout

The workspace enforces a strict unidirectional acyclic dependency graph across 19 members: 10 MIT core crates (root facade + 9 internal layers), 1 isolated CLI crate, 7 independent MIT satellite crates, and 1 internal `xtask` CI runner. See [docs/architecture.md](docs/architecture.md) for module contracts and dependency isolation rules.

```text
                       spacy-resf-cli (binary: spacy-resf)
                        ├── spacy-resf-community-pipeline (default = [] pure MIT; opt-in community-segmenters)
                        └── spacy-resf (root facade: lib `spacy`)
                            ├── spacy-resf-displacy
                            └── spacy-resf-training
                                    │
                                spacy-resf-ml
                                ├── spacy-resf-rules ──► spacy-resf-language ──► spacy-resf-core
                                └── spacy-resf-tensor ◄── spacy-resf-alignments
                                                            │
                                                     spacy-resf-infra

Independent MIT satellites (unidirectional onto core crates, excluded from root `spacy-resf`):
  spacy-resf-udpipe | spacy-resf-stanza | spacy-resf-layout | spacy-resf-experimental |
  spacy-resf-transformers | spacy-resf-llm | spacy-resf-community-pipeline
```

| Crate | Role | Publishable |
| --- | --- | --- |
| `spacy-resf` | Top-level public facade (`lib` name `spacy`; CPU default, optional `cuda` / `apple-accelerate`) | Yes |
| [`spacy-resf-infra`](crates/spacy-infra/README.md) | `SpacyError`, MurmurHash2/3, `PreshMap`, `RegistryHub`, `.cfg` `Config`, bounded codecs | Yes |
| [`spacy-resf-tensor`](crates/spacy-tensor/README.md) | Dense/ragged/padded tensors, `Ops`, `CpuOps`/`CudaOps`/`AppleOps`, `msgpack_numpy`, `.npy` | Yes |
| [`spacy-resf-alignments`](crates/spacy-alignments/README.md) | Pure-Rust bidirectional token and subword alignment (`get_alignments`, `Alignment`) | Yes |
| [`spacy-resf-core`](crates/spacy-core/README.md) | `Vocab`, `StringStore`, `Lexeme`, `Morphology`, `Lookups`, `Vectors`, `Doc`, `Token`, `Span`, `Retokenizer`, `Underscore`, `DocBin` | Yes |
| [`spacy-resf-language`](crates/spacy-language/README.md) | `Language`, `Tokenizer`, `DocTokenizer`, `Pipe`, `FactoryRegistry`, `analyze_pipes`, parallel streaming | Yes |
| [`spacy-resf-rules`](crates/spacy-rules/README.md) | `Matcher`, `PhraseMatcher`, `DependencyMatcher`, `InMemoryLookupKB`, 7 rule components, `en` rules, `lookups` | Yes |
| [`spacy-resf-ml`](crates/spacy-ml/README.md) | Thinc `Model`/`LayerOp`, transition systems, 10 neural components (21 built-in factories), `load`, `set_pipeline_ops` | Yes |
| [`spacy-resf-training`](crates/spacy-training/README.md) | `Corpus`, `Example`, `Scorer`, `Schedule`, `Optimizer`, `init_nlp`, `train`, `pretrain`, `ConsoleLogger` | Yes |
| [`spacy-resf-displacy`](crates/spacy-displacy/README.md) | `wasm32`-compatible SVG/HTML renderers (`dep`, `ent`, `span`) and bounded loopback preview server | Yes |
| [`spacy-resf-cli`](crates/spacy-cli/README.md) | Unified `spacy-resf` binary (16 subcommands) and `spacy_cli` library | Yes |
| [`spacy-resf-udpipe`](crates/spacy-udpipe/README.md) | Satellite `DocTokenizer` adapter backed by `udpipe-resf` (`MPL-2.0`) | Yes |
| [`spacy-resf-stanza`](crates/spacy-stanza/README.md) | Satellite `DocTokenizer` adapter backed by `stanza-resf` (`Apache-2.0`) | Yes |
| [`spacy-resf-layout`](crates/spacy-layout/README.md) | Satellite document layout preprocessor backed by `docling` (optional `pdf`) | Yes |
| [`spacy-resf-experimental`](crates/spacy-experimental/README.md) | Satellite experimental components (char tokenizers, `SpanFinder`, Biaffine parser, coreference) | Yes |
| [`spacy-resf-transformers`](crates/spacy-transformers/README.md) | Satellite `candle`-backed encoders (`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`), fine-tuning, and HF classification pipes | Yes |
| [`spacy-resf-llm`](crates/spacy-llm/README.md) | Satellite `LLMWrapper`, `minijinja` templates (16 embedded), 11 task families, `LlmCache`, REST/HF/mock/external backends | Yes |
| [`spacy-resf-community-pipeline`](crates/spacy-community-pipeline/README.md) | Satellite community multilingual registry, FIPS 180-4 SHA-256 verifier, loader, and optional `morpheme_segmentation` bridge | Yes |
| `xtask` | Workspace 6-stage CI runner, ledger checker, and dependency isolation verifier | No |

## Scope, Limitations, and Local Verification

### Supported Scope and Intentional Non-Goals (`1.0.0`)

| Category | Details |
| --- | --- |
| Supported | Full core NLP pipeline (`xx` and `en` rules, `LANG_ALIASES` routing, external `lookups`), rule matchers, `InMemoryLookupKB`, 21 built-in factories (7 rule + 10 neural + helpers), supervised training, `Tok2Vec` pretraining, `Scorer`, displaCy rendering and loopback serving, 16-subcommand CLI, 7 isolated MIT satellite crates, and the `community-models-v1` archive of 14 CPU pipelines across 13 languages |
| Community archive NER and license boundaries | Of the 14 `community-models-v1` pipelines, 7 include a statistical `ner` component (`bg_news_lg`, `cs_core_news_sm`, `fa_core_news_md`, `fa_core_news_sm`, `th_core_news_sm`, `tl_calamancy_md`, `tr_core_news_md`), while the 7 clean-room `*_dep_news_sm` packages (`ar`, `hu`, `id`, `la`, `sk`, `ur`, `vi`) are syntax-only without `ner` because Universal Dependencies treebanks omit entity spans (pair with `EntityRuler` or `spacy-resf-llm`). Six archives (`ar_dep_news_sm`, `bg_news_lg`, `cs_core_news_sm`, `hu_dep_news_sm`, `tl_calamancy_md`, `ur_dep_news_sm`) carry upstream non-commercial (`-NC`) weight license restrictions (`commercial_use: false`) |
| Auxiliary ecosystem packages excluded | Workflow runners, external loggers, terminal styling, and legacy shims (`weasel`/`spacy project`, `wasabi`, `spacy-loggers`, `spacy-legacy`) are excluded in favor of built-in `ConsoleLogger` and `CliIo` |
| Static language packs beyond `xx`/`en` excluded from core | Core `spacy-resf` ships `xx`, `en`, `LANG_ALIASES` (73 canonical codes, 94 aliases), and external `lookups` loading; additional language rule packs and morphological segmenters are isolated in `spacy-resf-community-pipeline` via `LanguageRegistry`/`RegistryHub` rather than bundled into `spacy-resf` |
| Python-runtime features permanently excluded | Python `pickle` (`.bin`/`.pt`/`.pth`/`.pkl`), dynamic `catalogue` `entry_points`, reflection-based `fill_config`, CLI `--code`/`-c`, Python `--build wheel`, and Python `LangChain` wrappers (`spacy.CallLangChain.v1`) are rejected with typed errors |
| Local generative Causal LM runtime excluded | `spacy-resf-llm --features hf` validates local `safetensors` directories and provides `tokenizers` and `LocalTextGenerator` boundaries rather than an embedded generative LLM inference runtime |
| Default CPU-only feature boundary | Default builds guarantee pure safe Rust and pure MIT CPU execution; hardware accelerators (`cuda`, `apple-accelerate`, `candle-cuda`, `candle-metal`, `candle-accelerate`), external runtime/network features (`pdf`, `hub`, `rest`, `hf`), and community morphological segmenters (`segmenter`, `bundled-dicts`, `lang-*`, `community-segmenters`) are strictly opt-in Cargo features |

### Verification Matrix and Community Contributions

| Environment / Scenario | Status | Details |
| --- | --- | --- |
| Linux `x86_64` CPU (Fedora 42 / WSL2, 7.4 GiB RAM, Rust `1.95.0`) | Verified locally | Full 6-stage `cargo xtask ci`, optional accelerator and satellite feature combinations, `cargo test --doc --workspace`, `docs.rs` portable feature builds, all 3 runnable examples, loopback `displacy::serve` HTTP/1.1 tests, `community-models-v1` 14-archive inference and HTTPS SHA-256 download smoke (`real_models_smoke`), and offline synthetic golden parity tests against Python 3.13 / NumPy 2.4.4 reference formulas |
| Windows `x86_64` (`x86_64-pc-windows-gnu`) | Cross-check only | `cargo check --workspace --target x86_64-pc-windows-gnu` passed; native Windows runtime execution not yet tested |
| WebAssembly (`wasm32-unknown-unknown`, `spacy-resf-displacy`) | Cross-check only | `cargo check -p spacy-resf-displacy --target wasm32-unknown-unknown` passed; browser/WASM runtime execution not yet tested |
| NVIDIA CUDA GPU (`--features cuda`, `spacy-resf-transformers --features candle-cuda`) | Community verification requested | Local host lacks NVIDIA GPU and CUDA Toolkit; verify `parity_cuda` and `parity_accel_pipeline` against deterministic CPU baseline |
| Apple Silicon macOS (`--features apple-accelerate`, `spacy-resf-transformers --features candle-metal`/`candle-accelerate`) | Community verification requested | Local host is Linux `x86_64`; verify `parity_apple` CBLAS/AMX kernels and `parity_accel_pipeline` on Apple Silicon macOS |
| Native Windows, macOS, and Linux `aarch64` execution | Community verification requested | Native build, 16-subcommand CLI, multithreaded `Language::pipe`, and loopback `displacy::serve` execution on non-Linux-`x86_64` hosts |
| Official pretrained spaCy pipelines and Python spaCy bidirectional cross-load (`en_core_web_sm/md/lg`) | Community verification requested | Local host lacks Python `spacy` and downloaded models, and 7.4 GiB RAM limits large-model runs; verify `SPACY_MODEL_DIR` and `SPACY_PYTHON` parity suites |
| Pretrained Hugging Face encoders, large-model fine-tuning, and live Hub downloads (`spacy-resf-transformers`) | Community verification requested | 7.4 GiB local RAM and offline CI limit full encoder checkpoints and live Hub runs; verify `parity_pretrained` (`SPACY_TRF_*`, `--features hub`) |
| Satellite live models and REST APIs (`spacy-resf-udpipe`, `spacy-resf-stanza`, `spacy-resf-layout --features pdf`, `spacy-resf-llm --features rest,hf`) | Community verification requested | Verify real `.udpipe2`/Stanza checkpoints, real PDF + ONNX Runtime conversion, live LLM REST providers, and local HF `safetensors` directories via each crate's `#[ignore]` harness |
| Earlier Rust 2024 toolchains (`1.85`–`1.94`) compatibility | Community verification requested | Local CI validates Rust `1.95.0` (declared MSRV `1.95`) |

Contributors with access to GPU hardware, macOS/Windows/aarch64 hosts, or pretrained models can run target verification suites directly:

```bash
# NVIDIA CUDA parity verification (requires CUDA Toolkit and GPU)
cargo test -p spacy-resf-tensor --features cuda -- --ignored --nocapture
cargo test -p spacy-resf-ml --features cuda --test parity_accel_pipeline -- --ignored --nocapture

# Apple Silicon macOS Accelerate verification
cargo test -p spacy-resf-tensor --features apple-accelerate -- --ignored --nocapture
cargo test -p spacy-resf-ml --features apple-accelerate --test parity_accel_pipeline -- --ignored --nocapture

# Native host verification on Windows, macOS, or Linux aarch64
cargo test --workspace --release

# Official pretrained spaCy model and Python cross-load parity
SPACY_MODEL_DIR=/path/to/en_core_web_sm SPACY_PYTHON=python3 \
  cargo test -p spacy-resf-ml --test parity_pretrained_model -- --ignored --nocapture
```

Run the bundled offline examples and canonical 6-stage local verification suite:

```bash
cargo run --example basic_pipeline
cargo run --example train_and_evaluate
cargo run --example displacy_render
cargo xtask ci
```

## License and Attribution

Licensed under the MIT License ([LICENSE](LICENSE)).

This project is an independent pure-Rust implementation informed by Explosion AI's [spaCy](https://github.com/explosion/spaCy) (`v3.8.x`, MIT) and [Thinc](https://github.com/explosion/thinc) (`MIT`). Explosion AI does not endorse or maintain this crate. Satellite crates carry additional third-party dependency license notices in their respective crate READMEs.
