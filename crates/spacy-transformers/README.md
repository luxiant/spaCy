# spacy-resf-transformers

Independent MIT-licensed transformer satellite crate backed by `candle-core` and `candle-nn` for [`spacy-resf`](https://github.com/luxiant/spacy).

Provides five native pure-Rust encoder architectures (`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`), `safetensors` checkpoint loading (with strict rejection of Python pickle `.bin`/`.pt`/`.pth` files), subword tokenization and alignment (`tokenizer.json`, WordPiece, Byte-BPE, SentencePiece/Unigram), fine-tunable `Transformer` and `CuratedTransformer` components with two-stage `TrfListenerChannel` backpropagation, and inference-only `HFTextClassificationPipe` (`"hf_text_pipe"`) and `HFTokenClassificationPipe` (`"hf_token_pipe"`) pipelines while keeping the core `spacy-resf` dependency graph isolated.

## Usage

```toml
[dependencies]
spacy-resf-transformers = "1.0"
```

### Offline Random Encoder Initialization

```rust
use spacy_transformers::{EncoderConfig, EncoderLoader, TrfDevice};

fn main() -> spacy_infra::error::Result<()> {
    let cfg = EncoderConfig::bert(64, 16, 1, 2, 32);
    let backbone = EncoderLoader::from_config_random(cfg, 42, TrfDevice::Cpu)?;
    assert_eq!(backbone.config().hidden_size, 16);
    Ok(())
}
```

### Pretrained Inference (`hf_text_pipe` and `hf_token_pipe`)

```rust
use spacy_infra::config::Config;
use spacy_transformers::from_config;

fn main() -> spacy_infra::error::Result<()> {
    let cfg = Config::from_str(r#"
[nlp]
lang = "en"
pipeline = ["hf_text_pipe", "hf_token_pipe"]

[components]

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
    let _ = (doc.cats(), doc.ents());
    Ok(())
}
```

### Real Pretrained Checkpoint Verification (`#[ignore]`)

When local Hugging Face `safetensors` checkpoints or Python golden JSON exports are available, run the optional parity harness:

```bash
SPACY_TRF_ENCODER_DIR=/path/to/encoder \
  cargo test -p spacy-resf-transformers --test parity_pretrained -- --ignored --nocapture

SPACY_TRF_TEXT_MODEL_DIR=/path/to/seq-classifier \
  cargo test -p spacy-resf-transformers --test parity_pretrained -- --ignored --nocapture

SPACY_TRF_TOKEN_MODEL_DIR=/path/to/tok-classifier \
  cargo test -p spacy-resf-transformers --test parity_pretrained -- --ignored --nocapture

SPACY_TRF_HUB_REPO=hf-internal-testing/tiny-random-BertModel \
  cargo test -p spacy-resf-transformers --features hub --test parity_pretrained -- --ignored --nocapture
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | CPU-only offline build with zero C/C++ or OpenSSL build dependencies |
| `hub` | No | Enables synchronous `hf-hub` (`ureq`) downloads for `HfHubClient`, `EncoderLoader::from_hf_hub`, `SequenceClassificationModel::from_hf_hub`, and `TokenClassificationModel::from_hf_hub` |
| `candle-cuda` | No | Enables `candle-core/cuda` and `candle-nn/cuda` |
| `candle-metal` | No | Enables `candle-core/metal` and `candle-nn/metal` (Apple Silicon macOS) |
| `candle-accelerate` | No | Enables `candle-core/accelerate` and `candle-nn/accelerate` (macOS) |

## License and Attribution

- This crate (`spacy-resf-transformers`) is licensed under the **MIT License**. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- Adapts interfaces and specifications from five MIT-licensed Explosion AI upstream repositories:
  - `explosion/spacy-transformers` (MIT)
  - `explosion/spacy-curated-transformers` (MIT)
  - `explosion/curated-transformers` (MIT)
  - `explosion/curated-tokenizers` (MIT; includes GPT-2 byte-BPE table attribution under MIT)
  - `explosion/spacy-huggingface-pipelines` (MIT)
- Direct external dependencies (audited for `NOTICE` files; none ship an upstream `NOTICE` file):
  - `candle-core` 0.11 (`MIT OR Apache-2.0`)
  - `candle-nn` 0.11 (`MIT OR Apache-2.0`)
  - `tokenizers` 0.23 (`Apache-2.0`, `default-features = false, features = ["fancy-regex"]`)
  - `safetensors` 0.8 (`Apache-2.0`, `default-features = false, features = ["std"]`)
  - `hf-hub` 0.4 (optional `hub` feature, `Apache-2.0`, `default-features = false, features = ["ureq"]`)
