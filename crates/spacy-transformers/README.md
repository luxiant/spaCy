# `spacy-transformers`

Independent MIT satellite crate bringing contextual transformer encoders, subword tokenization, alignment, pooling, upstream pipeline components, and end-to-end fine-tuning to the Rust `spacy` workspace without altering the pure-MIT core dependency graph.

## Implemented Capabilities

- **Backend & Autograd Bridge (`spacy_transformers::backend`)**:
  - Neutral `TrfDevice` and strict finite-checked `spacy-tensor` ↔ `candle` conversions (`Floats1d`–`3d`, `Ints2d`).
  - Lock-free `&self` `Send + Sync` inference snapshots (`TrfEvalParams`) separated from mutable training storage (`TrfVarStore`) with deterministic `safetensors` byte and atomic file I/O.
  - Single-output (2D/3D) and multi-layer 3D VJP backpropagation bridge (`vjp_backward_2d`, `vjp_backward_3d`, `vjp_backward_multi_3d`), `GradAccumulator`, peak-normalized global L2 norm clipping (`clip_grad_norm_l2`), and decoupled `TrfAdamW` integrated with `spacy_training::schedule::FloatSchedule`.
- **Native Encoder Backbones & Loader (`spacy_transformers::encoders`)**:
  - Pure safe Rust implementations of five encoder architectures directly over `candle-core` and `candle-nn 0.11`: `Bert`, `Roberta`, `Albert`, `XlmRoberta`, and `Camembert`.
  - Canonical `EncoderLoader` reading local `config.json`, `model.safetensors`, and sharded `model.safetensors.index.json`, normalizing Hugging Face architecture prefixes and legacy `LayerNorm.gamma`/`beta` keys, strictly rejecting PyTorch pickle `.bin` files, and providing deterministic offline random initialization (`from_config_random`) plus optional Hugging Face Hub download (`hub` feature).
- **Subword Tokenization, Spans, Alignment & Pooling (`tokenization`, `span_getters`, `align`, `pooling`)**:
  - Opaque `Send + Sync` `SubwordTokenizer` supporting Hugging Face `tokenizer.json`, WordPiece (`vocab.txt`), Byte-BPE (`vocab.json` + `merges.txt`), Unigram/SentencePiece (including Fairseq XLM-R/CamemBERT adapters and a pure-Rust minimal protobuf wire reader for `.model` binaries).
  - Five-variant `SpanGetter`, `spacy-alignments`-backed alignment with overlapping window accumulation and `split_by_doc` / `unsplit_by_doc`, `Doc._.trf_data` / `TrfDocExt` (`DocBin` round-trip), four `PoolingKind` modes, and learnable `ScalarWeight`.
- **Pipeline Components & Listener Architectures (`pipeline`, `architectures`, `registry`)**:
  - `Transformer` (`"transformer"`) and `CuratedTransformer` (`"curated_transformer"`) with lock-free `&self` inference, two-stage `TrfListenerChannel` fine-tuning, deterministic 5-item `exclude` serialization, and explicit `connect_transformer_listeners`.
  - Full `spacy-transformers` (`TransformerListener.v1`, `TransformerModel.v1~v3`, `Tok2VecTransformer.v1~v3`) and `spacy-curated-transformers` (5 encoder specs, `WithStridedSpans.v1`, `ScalarWeight.v1`, `TransformerLayersListener.v1`, `LastTransformerLayerListener.v1` / `LastHiddenListener.v1`, `ScalarWeightingListener.v1` / `ScalarWeightListener.v1`, 6 piece encoders, `gradual_transformer_unfreezing.v1`, and `@model_loaders`) registrations.
  - Explicit global-singleton-free registration builders (`transformers_factory_registry`, `transformers_registry_hub`, `transformers_dispatch_registry`) and convenience entry points (`blank`, `from_config`, `load_from_disk`).

## Cargo Features

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Enabled | CPU-only offline build with zero C/C++ or OpenSSL build dependencies. |
| `hub` | Disabled | Enables optional synchronous `hf-hub 0.4` (`ureq`) downloads behind `HfHubClient` and `EncoderLoader::from_hf_hub`. |
| `candle-cuda` | Disabled | Enables `candle-core/cuda` and `candle-nn/cuda` without conflicting with workspace `cuda`. |
| `candle-metal` | Disabled | Enables `candle-core/metal` and `candle-nn/metal`. |
| `candle-accelerate` | Disabled | Enables `candle-core/accelerate` and `candle-nn/accelerate` without conflicting with workspace `apple-accelerate`. |

## Quick Example (Config Assembly & Fine-Tuning)

```rust,no_run
use spacy_infra::config::Config;
use spacy_training::{InitNlpOptions, TrainOptions, init_nlp_with_options, train_with_options};
use spacy_transformers::{
    transformers_dispatch_registry, transformers_factory_registry, transformers_registry_hub,
};

let cfg = Config::from_str(r#"
[nlp]
lang = "en"
pipeline = ["transformer", "tagger"]

[components.transformer]
factory = "transformer"
max_batch_items = 4096

[components.transformer.model]
@architectures = "spacy-transformers.TransformerModel.v3"
name = "bert-tiny-offline"

[components.transformer.model.get_spans]
@span_getters = "spacy-transformers.strided_spans.v1"
window = 128
stride = 96

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null

[components.tagger.model.tok2vec]
@architectures = "spacy-transformers.TransformerListener.v1"
grad_factor = 1.0

[components.tagger.model.tok2vec.pooling]
@layers = "spacy-transformers.reduce_mean.v1"
"#)?;

let factories = transformers_factory_registry()?;
let hub = transformers_registry_hub()?;
let dispatch = transformers_dispatch_registry();

let mut nlp = init_nlp_with_options(
    &cfg,
    InitNlpOptions {
        factory_registry: Some(&factories),
        registry_hub: Some(&hub),
        dispatch_registry: Some(&dispatch),
        ..InitNlpOptions::default()
    },
)?;
let _ = train_with_options(
    &mut nlp,
    None,
    TrainOptions {
        registry_hub: Some(&hub),
        dispatch_registry: Some(&dispatch),
        ..TrainOptions::default()
    },
)?;
# Ok::<(), spacy_infra::error::SpacyError>(())
```

## Upstream Attribution & Third-Party License Notices

This crate is licensed under the **MIT License** and adapts specifications and interfaces from five MIT-licensed Explosion AI upstream repositories:
- `explosion/spacy-transformers` (MIT)
- `explosion/spacy-curated-transformers` (MIT)
- `explosion/curated-transformers` (MIT)
- `explosion/curated-tokenizers` (MIT; includes GPT-2 byte-BPE table attribution under MIT)
- `explosion/spacy-huggingface-pipelines` (MIT)

Direct external dependencies declared in the workspace manifest (audited for `NOTICE` files — none ship an upstream `NOTICE` file):
- `candle-core` 0.11 (`MIT OR Apache-2.0`)
- `candle-nn` 0.11 (`MIT OR Apache-2.0`)
- `tokenizers` 0.23 (`Apache-2.0`, `default-features = false, features = ["fancy-regex"]`)
- `safetensors` 0.8 (`Apache-2.0`, `default-features = false, features = ["std"]`)
- `hf-hub` 0.4 (optional `hub` feature, `Apache-2.0`, `default-features = false, features = ["ureq"]`)
