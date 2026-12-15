# spacy-experimental

Pure safe Rust port of experimental spaCy pipeline components, neural layers, candidate span suggesters, and evaluation scorers, distributed as an independent MIT satellite crate that depends unidirectionally on the core spaCy workspace crates.

## Provenance and License

- License: MIT (see workspace root license).
- Upstream reference: [`explosion/spacy-experimental`](https://github.com/explosion/spacy-experimental) (`v0.6.4`, MIT, `Copyright (C) 2021 ExplosionAI GmbH`).
- Implementation safety: `#![deny(unsafe_code)]`, zero additional external runtime dependencies, and no global mutable registries.

## Supported Components and Registries (Phase 1)

### Pipeline Factories (`FactoryRegistry`)
- `experimental_char_tagger_tokenizer` (`CharTaggerTokenizer`)
- `experimental_char_ner_tokenizer` (`CharNerTokenizer`)
- `experimental_span_finder` (`SpanFinder`)
- `experimental_arc_predicter` (`ArcPredicter`)
- `experimental_arc_labeler` (`ArcLabeler`)

### Registered Tokenizers, Architectures, Suggesters, and Scorers (`RegistryHub`)
- `@tokenizers`: `spacy-experimental.char_pretokenizer.v1`
- `@architectures`: `spacy-experimental.SpanFinder.v1`, `spacy-experimental.PairwiseBilinear.v1`, `spacy-experimental.Bilinear.v1`
- `@layers`: `spacy-experimental.Flattener.v1`, `spacy-experimental.PairwiseBilinearLayer.v1`, `spacy-experimental.BilinearLayer.v1`
- `@misc` (candidate span suggesters): `spacy-experimental.span_finder_suggester.v1`, `spacy-experimental.subtree_suggester.v1`, `spacy-experimental.ngram_subtree_suggester.v1`, `spacy-experimental.chunk_suggester.v1`, `spacy-experimental.ngram_chunk_suggester.v1`, `spacy-experimental.sentence_suggester.v1`, `spacy-experimental.ngram_sentence_suggester.v1`
- `@scorers`: `spacy-experimental.tokenizer_scorer.v1`, `spacy-experimental.tokenizer_senter_scorer.v1`, `spacy-experimental.span_finder_scorer.v1`, `spacy-experimental.biaffine_parser_scorer.v1`, `spacy-experimental.arc_predicter_scorer.v1`, `spacy-experimental.arc_labeler_scorer.v1`

## Installation

```bash
cargo add spacy-experimental
```

Optional hardware-acceleration features forward directly to `spacy-training`:

```bash
cargo add spacy-experimental --features cuda
cargo add spacy-experimental --features apple-accelerate
```

## Usage

Register all experimental factories, registry entries, and training dispatch hooks explicitly without global state, or use the crate-level convenience entry points:

```rust,no_run
use spacy_experimental::{
    experimental_dispatch_registry, experimental_factory_registry, experimental_registry_hub,
};

let factories = experimental_factory_registry()?;
let hub = experimental_registry_hub()?;
let dispatch = experimental_dispatch_registry();
let mut nlp = spacy_experimental::blank("en")?;
nlp.add_pipe("sentencizer", None)?;
nlp.add_pipe("experimental_arc_predicter", None)?;
nlp.add_pipe("experimental_arc_labeler", None)?;
# let _ = (factories, hub, dispatch);
# Ok::<(), spacy_infra::error::SpacyError>(())
```
