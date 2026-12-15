# spacy-experimental

Pure safe Rust port of experimental spaCy pipeline components, neural layers, candidate span suggesters, coreference resolution, and evaluation scorers, distributed as an independent MIT satellite crate that depends unidirectionally on the core spaCy workspace crates.

## Provenance and Third-Party Licenses

- Crate license: MIT (see workspace root license).
- Upstream reference: [`explosion/spacy-experimental`](https://github.com/explosion/spacy-experimental) (`v0.6.4`, MIT, `Copyright (C) 2021 ExplosionAI GmbH`).
- Third-party evaluation metric attribution: The LEA (Link-based Entity Aware, Moosavi & Strube 2016) coreference evaluation implementation in `spacy_experimental::coref::scorer` is adapted from [`coval`](https://github.com/ns-moosavi/coval) (`MIT`, `Copyright 2018 Nafise Sadat Moosavi`) via `explosion/spacy-experimental`.
- Implementation safety: `#![deny(unsafe_code)]`, zero additional external runtime dependencies, and no global mutable registries.

## Supported Components and Registries

### Pipeline Factories (`FactoryRegistry` — 8 factories)
- `experimental_char_tagger_tokenizer` (`CharTaggerTokenizer`)
- `experimental_char_ner_tokenizer` (`CharNerTokenizer`)
- `experimental_span_finder` (`SpanFinder`)
- `experimental_arc_predicter` (`ArcPredicter`)
- `experimental_arc_labeler` (`ArcLabeler`)
- `experimental_coref` (`CoreferenceResolver`)
- `experimental_span_resolver` (`SpanResolver`)
- `experimental_span_cleaner` (`SpanCleaner`)

### Registered Tokenizers, Architectures, Layers, Suggesters, and Scorers (`RegistryHub`)
- `@tokenizers` (1): `spacy-experimental.char_pretokenizer.v1`
- `@architectures` (5): `spacy-experimental.SpanFinder.v1`, `spacy-experimental.PairwiseBilinear.v1`, `spacy-experimental.Bilinear.v1`, `spacy-experimental.Coref.v1`, `spacy-experimental.SpanResolver.v1`
- `@layers` (7): `spacy-experimental.Flattener.v1`, `spacy-experimental.PairwiseBilinearLayer.v1`, `spacy-experimental.BilinearLayer.v1`, `spacy-experimental.Lstm.v1`, `spacy-experimental.CorefClusterer.v1`, `spacy-experimental.HeadDataProvider.v1`, `spacy-experimental.SpanResolverLayer.v1`
- `@misc` (7 candidate span suggesters): `spacy-experimental.span_finder_suggester.v1`, `spacy-experimental.subtree_suggester.v1`, `spacy-experimental.ngram_subtree_suggester.v1`, `spacy-experimental.chunk_suggester.v1`, `spacy-experimental.ngram_chunk_suggester.v1`, `spacy-experimental.sentence_suggester.v1`, `spacy-experimental.ngram_sentence_suggester.v1`
- `@scorers` (8): `spacy-experimental.tokenizer_scorer.v1`, `spacy-experimental.tokenizer_senter_scorer.v1`, `spacy-experimental.span_finder_scorer.v1`, `spacy-experimental.biaffine_parser_scorer.v1`, `spacy-experimental.arc_predicter_scorer.v1`, `spacy-experimental.arc_labeler_scorer.v1`, `spacy-experimental.coref_scorer.v1`, `spacy-experimental.span_resolver_scorer.v1`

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

### Modular Biaffine Parsing and Registry Setup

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

### Shared-`tok2vec` Coreference Pipeline (`CoreferenceResolver -> SpanResolver -> SpanCleaner`)

```rust,no_run
use spacy_infra::config::Config;

let cfg = Config::from_str(r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "sentencizer", "coref", "span_resolver", "span_cleaner"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.sentencizer]
factory = "sentencizer"

[components.coref]
factory = "experimental_coref"
span_cluster_prefix = "coref_head_clusters"

[components.coref.model]
@architectures = "spacy-experimental.Coref.v1"
distance_embedding_size = 20
hidden_size = 128
depth = 1
dropout = 0.3
antecedent_limit = 50
antecedent_batch_size = 512

[components.coref.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 96
upstream = "*"

[components.span_resolver]
factory = "experimental_span_resolver"
input_prefix = "coref_head_clusters"
output_prefix = "coref_clusters"

[components.span_resolver.model]
@architectures = "spacy-experimental.SpanResolver.v1"
hidden_size = 128
distance_embedding_size = 32
conv_channels = 4
window_size = 1
max_distance = 64
prefix = "coref_head_clusters"

[components.span_resolver.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 96
upstream = "*"

[components.span_cleaner]
factory = "experimental_span_cleaner"
prefix = "coref_head_clusters"
"#)?;

let nlp = spacy_experimental::from_config(&cfg)?;
# let _ = nlp;
# Ok::<(), spacy_infra::error::SpacyError>(())
```
