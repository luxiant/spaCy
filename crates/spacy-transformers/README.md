# `spacy-transformers`

Independent MIT satellite crate providing contextual transformer encoders, subword tokenization, span alignment, pooling, upstream fine-tuning components, and pretrained Hugging Face inference pipelines for the Rust `spacy` workspace while keeping the pure-MIT core dependency tree isolated.

## Capabilities

- **Backend and autograd bridge (`spacy_transformers::backend`)**:
  - Neutral `TrfDevice` and finite-checked `spacy-tensor` <-> `candle` conversions (`Floats1d`–`3d`, `Ints2d`).
  - Lock-free `&self` `Send + Sync` inference snapshots (`TrfEvalParams`) separated from mutable training storage (`TrfVarStore`) with deterministic `safetensors` byte and atomic file I/O.
  - Single-output (2D/3D) and multi-layer 3D VJP backpropagation bridge (`vjp_backward_2d`, `vjp_backward_3d`, `vjp_backward_multi_3d`), `GradAccumulator`, peak-normalized global L2 norm clipping (`clip_grad_norm_l2`), and decoupled `TrfAdamW` synchronized with `spacy_training::schedule::FloatSchedule`.
- **Native encoder backbones and checkpoint loader (`spacy_transformers::encoders`)**:
  - Pure safe Rust implementations of five encoder architectures directly on `candle-core` and `candle-nn 0.11`: `Bert`, `Roberta`, `Albert`, `XlmRoberta`, and `Camembert`.
  - Canonical `EncoderLoader` reading local `config.json`, single `model.safetensors`, and sharded `model.safetensors.index.json`, normalizing Hugging Face architecture prefixes (`bert.`, `roberta.`, `albert.`, `xlm_roberta.`, `xlm-roberta.`, `camembert.`) and legacy `LayerNorm.gamma`/`beta` keys, rejecting PyTorch pickle `.bin`/`.pt`/`.pth` files with `SpacyError::Serialization`, and providing deterministic offline initialization (`from_config_random`) plus optional Hugging Face Hub downloads (`hub` feature).
- **Subword tokenization, spans, alignment, and pooling (`tokenization`, `span_getters`, `align`, `pooling`)**:
  - Opaque `Send + Sync` `SubwordTokenizer` supporting Hugging Face `tokenizer.json`, WordPiece (`vocab.txt`), Byte-BPE (`vocab.json` + `merges.txt`), and SentencePiece/Unigram (including Fairseq XLM-R/CamemBERT adapters and a pure-Rust protobuf wire reader for `.model` binaries).
  - Five-variant `SpanGetter`, `spacy-alignments`-backed subword-to-token alignment with overlapping window accumulation and `split_by_doc`/`unsplit_by_doc`, `Doc._.trf_data` / `TrfDocExt` (`DocBin` round-trip), four `PoolingKind` modes, and learnable `ScalarWeight`.
- **Upstream fine-tuning components and listener architectures (`pipeline`, `architectures`)**:
  - `Transformer` (`"transformer"`) and `CuratedTransformer` (`"curated_transformer"`) with lock-free `&self` inference, two-stage `TrfListenerChannel` backpropagation, deterministic 5-item `exclude` serialization, and explicit `connect_transformer_listeners`.
  - Both architecture families: `spacy-transformers` (`TransformerListener.v1`, `TransformerModel.v1`–`v3`, `Tok2VecTransformer.v1`–`v3`) and `spacy-curated-transformers` (5 encoder specs, `WithStridedSpans.v1`, `ScalarWeight.v1`, `TransformerLayersListener.v1`, `LastTransformerLayerListener.v1` / `LastHiddenListener.v1`, `ScalarWeightingListener.v1` / `ScalarWeightListener.v1`, 6 piece encoders, `gradual_transformer_unfreezing.v1`, and 6 `@model_loaders`).
- **Pretrained Hugging Face inference pipelines (`hf_pipelines`)**:
  - Pure-Rust classification heads (`LabelConfig`, `ProblemType`, `SequenceClassificationModel`, `TokenClassificationModel`) reusing all five encoder backbones and `TrfEvalParams` with single/sharded `safetensors` loading and strict `.bin`/NaN/shape rejection.
  - `HFTextClassificationPipe` (`"hf_text_pipe"`, inference-only): supports `SingleLabel` (softmax), `MultiLabel` (sigmoid), `Regression`, `Doc.cats` or custom `Doc` extension output, optional strided windows, 6-item `exclude` serialization, and `Scorer::score_cats` evaluation.
  - `HFTokenClassificationPipe` (`"hf_token_pipe"`, inference-only): supports all five `AggregationStrategy` modes (`None`, `Simple`, `First`, `Average`, `Max`), BIO/IOB2/BILUO span merging via subword offsets and `spacy-alignments`, `Doc::char_span` `AlignmentMode` (`Strict`, `Contract`, `Expand`), pure-Rust `filter_spans` overlap resolution, four annotation targets (`Ents` with `overwrite_ents`, `Spans(key)` with `attrs["scores"]`, `Tag`, `Pos`), 6-item `exclude` serialization, and `Scorer::score_spans` / `score_token_attr` evaluation.
- **Explicit registration without global singletons (`registry`)**:
  - Three explicit builders: `transformers_factory_registry` (all 21 built-in factories plus 4 transformer factories: `"transformer"`, `"curated_transformer"`, `"hf_text_pipe"`, `"hf_token_pipe"`), `transformers_registry_hub`, and `transformers_dispatch_registry` (training + upstream batch + listener wiring + component init hooks for `Transformer`/`CuratedTransformer`, and evaluation-only `register_scorable` for `HFTextClassificationPipe`/`HFTokenClassificationPipe`), plus convenience entry points (`blank`, `from_config`, `load_from_disk`).

## Cargo Features

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Enabled | CPU-only offline build with zero C/C++ or OpenSSL build dependencies. |
| `hub` | Disabled | Enables synchronous `hf-hub 0.4` (`ureq`) downloads behind `HfHubClient`, `EncoderLoader::from_hf_hub`, `SequenceClassificationModel::from_hf_hub`, `TokenClassificationModel::from_hf_hub`, and `"hf_text_pipe"`/`"hf_token_pipe"` Hub repository names. |
| `candle-cuda` | Disabled | Enables `candle-core/cuda` and `candle-nn/cuda` without colliding with workspace `cuda`. |
| `candle-metal` | Disabled | Enables `candle-core/metal` and `candle-nn/metal`. |
| `candle-accelerate` | Disabled | Enables `candle-core/accelerate` and `candle-nn/accelerate` without colliding with workspace `apple-accelerate`. |

## Examples

### 1. Pretrained Inference (`hf_text_pipe` and `hf_token_pipe`)

```rust,no_run
use spacy_infra::config::Config;
use spacy_transformers::from_config;

let cfg = Config::from_str(r#"
[nlp]
lang = "en"
pipeline = ["hf_text_pipe", "hf_token_pipe"]

[components.hf_text_pipe]
factory = "hf_text_pipe"
model = "/path/to/local-sequence-classifier"

[components.hf_token_pipe]
factory = "hf_token_pipe"
model = "/path/to/local-token-classifier"
aggregation_strategy = "average"
annotate = "ents"
alignment_mode = "strict"
"#)?;

let nlp = from_config(&cfg)?;
let doc = nlp.call("Sarah lives in London.")?;
let _cats = doc.cats();
let _ents = doc.ents();
# Ok::<(), spacy_infra::error::SpacyError>(())
```

### 2. Config Assembly and End-to-End Fine-Tuning (`transformer` and `curated_transformer`)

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

## Tier-2 Real Pretrained Checkpoint Verification (`#[ignore]`)

Offline CI runs all Tier-1 unit and integration tests without network access or external model weights. When real Hugging Face `safetensors` checkpoints or Python `transformers` golden JSON exports are available locally, run the optional Tier-2 parity harness (`tests/parity_pretrained.rs`) with the corresponding environment variables:

```bash
# Encoder checkpoint parity (Transformer and CuratedTransformer inference, alignment, serialization)
SPACY_TRF_ENCODER_DIR=/path/to/encoder \
  cargo test -p spacy-transformers --test parity_pretrained -- --ignored --nocapture

# SequenceClassification checkpoint parity (hf_text_pipe)
SPACY_TRF_TEXT_MODEL_DIR=/path/to/seq-classifier \
  cargo test -p spacy-transformers --test parity_pretrained -- --ignored --nocapture

# TokenClassification checkpoint parity (hf_token_pipe)
SPACY_TRF_TOKEN_MODEL_DIR=/path/to/tok-classifier \
  cargo test -p spacy-transformers --test parity_pretrained -- --ignored --nocapture

# Python transformers / spacy-transformers golden JSON numerical and annotation cross-check
SPACY_TRF_PYTHON_GOLDEN=/path/to/golden.json \
  cargo test -p spacy-transformers --test parity_pretrained -- --ignored --nocapture

# Optional remote Hugging Face Hub smoke test (requires --features hub and network access)
SPACY_TRF_HUB_REPO=hf-internal-testing/tiny-random-BertModel \
  cargo test -p spacy-transformers --features hub --test parity_pretrained -- --ignored --nocapture
```

## Upstream Attribution and Third-Party License Notices

This crate is licensed under the **MIT License** and adapts interfaces and specifications from five MIT-licensed Explosion AI upstream repositories:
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
