# spacy-transformers

`spacy-transformers` is an independent MIT-licensed satellite crate for the Rust `spacy` workspace. It consolidates the foundational layers of Explosion's transformer packages into a single safe-Rust crate (`#![deny(unsafe_code)]`) backed by Hugging Face `candle` and `tokenizers`, with no dependency leak into the core `spacy` crate.

## Scope (Phase 1 Foundation)

This crate currently provides the phase-1 transformer foundation:

- **Backend and training bridge (`backend`)**: `spacy-tensor` (`Floats1d`–`Floats3d`, `Ints2d`) to `candle` tensor conversions with strict finite-value validation, lock-free immutable evaluation views separated from mutable `TrfVarStore` parameter storage (`safetensors` deterministic byte and atomic file I/O), external VJP backpropagation from downstream `spacy-ml` gradients into `candle` autograd graphs, micro-batch/multi-listener `GradAccumulator`, peak-normalized global L2 norm clipping (`clip_grad_norm_l2`), and decoupled `TrfAdamW` integrated with `spacy_training::schedule::FloatSchedule`.
- **Subword tokenization (`tokenization`)**: opaque `Send + Sync` `SubwordTokenizer` wrapping `tokenizers` without exposing external types or errors. Loads standard Hugging Face `tokenizer.json` payloads as well as `curated-tokenizers`-compatible WordPiece (`vocab.txt`), Byte-BPE (`vocab.json` + `merges.txt`), and SentencePiece/Unigram vocabularies (including Fairseq XLM-R/CamemBERT ID adapters and a pure safe Rust protobuf wire reader for `.model` binaries). Includes `SpecialTokenIds`, `TruncationPolicy::{Error, TruncateRight}` with structured truncation warnings, `strip_bos_eos`, and `with_non_ws_tokens` forward/backward pairs.
- **Span getters and alignment (`span_getters`, `align`)**: five-variant `SpanGetter` (`DocSpans`, `SentSpans` with `E030`, `StridedSpans`, `Registered`, `Custom`) matching upstream `strided_spans` remainder boundaries, plus `spacy-alignments`-backed offset and string alignment, overlapping window accumulation, `split_by_doc`, and `unsplit_by_doc`.
- **Document data classes, extensions, and pooling (`data_classes`, `extensions`, `pooling`, `registry`)**: `TransformerData`, `TransformerModelOutput`, `FullTransformerBatch`, and `DocTransformerOutput` with `msgpack_numpy` + MessagePack serialization; explicit per-`Vocab` `trf_data` extension registration (`DocBin` round-trip safe) with strongly typed `TrfDocExt`; four subword pooling operators (`ReduceMean`, `ReduceMax`, `ReduceLast`, `ReduceFirst`), learnable `ScalarWeight`, `trfs2arrays`, and explicit `RegistryHub` registration (`@misc`, `@span_getters`, `@layers`).

## Feature Flags

The default build (`default = []`) compiles purely on CPU with no C/C++ compiler, no OpenSSL, no network access, and no GPU toolkit.

| Feature | Purpose |
| --- | --- |
| `default = []` | Pure CPU, offline build using `tokenizers` with pure-Rust `fancy-regex` (no `onig` or C++ `esaxx_fast`). |
| `hub` | Enables optional synchronous Hugging Face Hub downloads via `hf-hub 0.4` (`ureq` + `rustls`, no `tokio`, no OpenSSL). |
| `candle-cuda` | Enables `candle-core/cuda` and `candle-nn/cuda` (requires CUDA toolkit / `nvcc`). Kept distinct from the workspace `cuda` feature to prevent build collisions. |
| `candle-metal` | Enables `candle-core/metal` and `candle-nn/metal` on Apple Metal targets. |
| `candle-accelerate` | Enables `candle-core/accelerate` and `candle-nn/accelerate` on macOS Accelerate targets. Kept distinct from the workspace `apple-accelerate` feature. |

## Usage Example

```rust,no_run
use std::sync::Arc;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::registry::RegistryHub;
use spacy_transformers::{
    PoolingKind, SpanGetter, SubwordTokenizer, TransformerData, TrfDocExt,
    ensure_trf_extensions, register_transformers_registries,
};

fn main() -> spacy_infra::error::Result<()> {
    let vocab = Arc::new(Vocab::new());
    ensure_trf_extensions(&vocab)?;

    let mut hub = RegistryHub::new();
    register_transformers_registries(&mut hub)?;

    let tokenizer = SubwordTokenizer::from_wordpiece_vocab(
        &["[UNK]", "[CLS]", "[SEP]", "[PAD]", "hello", "world"],
        "[UNK]",
    )?;
    let mut doc = Doc::from_words(Arc::clone(&vocab), &["hello", "world"], Some(&[true, false]))?;
    let spans = SpanGetter::DocSpans.get_spans(std::slice::from_ref(&doc))?;
    assert_eq!(spans[0].len(), 1);

    let batch = tokenizer.encode_batch(&["hello world"], None)?;
    assert_eq!(batch.lengths, vec![2]);

    doc.set_trf_data(TransformerData::empty())?;
    assert!(doc.trf_data()?.is_some());
    let _ = PoolingKind::ReduceMean;
    Ok(())
}
```

## Upstream Attribution and Third-Party Licenses

`spacy-transformers` itself is licensed under the **MIT License**.

### Explosion Upstream References (MIT)

API design, data containers, span splitting formulas, alignment conventions, and `ScalarWeight` semantics derive from five Explosion repositories, all licensed under the **MIT License** (none ships a separate `NOTICE` file):

- `explosion/spacy-transformers` (`2.0.3`, MIT, Copyright (c) 2019 ExplosionAI GmbH)
- `explosion/spacy-curated-transformers` (`0.3.1`, MIT, Copyright (C) 2021-2023 ExplosionAI GmbH)
- `explosion/curated-transformers` (`2.0.0` / `v0.1.1` `ScalarWeight`, MIT, Copyright (C) 2021-2023 ExplosionAI GmbH)
- `explosion/curated-tokenizers` (`2.0.1`, MIT, Copyright (C) 2022 ExplosionAI GmbH; includes the GPT-2 byte-BPE MIT license notice, Copyright (c) 2019 OpenAI)
- `explosion/spacy-huggingface-pipelines` (`0.0.4`, MIT, Copyright (c) 2023 ExplosionAI GmbH)

### External Rust Crates (Empirically Verified)

| Crate | Version | License | Upstream `NOTICE` File |
| --- | --- | --- | --- |
| `candle-core` | `0.11` (`0.11.1`) | `MIT OR Apache-2.0` | None present in crate package (`LICENSE` Apache-2.0 included) |
| `candle-nn` | `0.11` (`0.11.1`) | `MIT OR Apache-2.0` | None present in crate package (license declared in `Cargo.toml`) |
| `tokenizers` | `0.23` (`0.23.2`) | `Apache-2.0` | None present in crate package (`LICENSE` Apache-2.0 included) |
| `safetensors` | `0.8` (`0.8.0`) | `Apache-2.0` | None present in crate package (`LICENSE` Apache-2.0 included) |
| `hf-hub` *(optional `hub` feature)* | `0.4` (`0.4.3`) | `Apache-2.0` | None present in crate package (`LICENSE` Apache-2.0 included) |
