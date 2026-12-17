# spacy-resf-experimental

Independent MIT-licensed satellite crate porting experimental spaCy NLP components, neural layers, candidate span suggesters, modular Biaffine dependency parsing, coreference resolution, and evaluation scorers to pure safe Rust for [`spacy-resf`](https://github.com/luxiant/spacy).

Ships with `#![deny(unsafe_code)]`, zero additional external runtime dependencies, and explicit global-singleton-free registration across eight pipeline factories (`experimental_char_tagger_tokenizer`, `experimental_char_ner_tokenizer`, `experimental_span_finder`, `experimental_arc_predicter`, `experimental_arc_labeler`, `experimental_coref`, `experimental_span_resolver`, `experimental_span_cleaner`), five architectures, seven `@layers`, seven `@misc` suggesters, and eight `@scorers`.

## Usage

```toml
[dependencies]
spacy-resf-experimental = "1.0"
```

### Modular Biaffine Parsing and Explicit Registry Setup

```rust
use spacy_experimental::{
    blank, experimental_dispatch_registry, experimental_factory_registry, experimental_registry_hub,
};
use spacy_language::AddPipeOptions;

fn main() -> spacy_infra::error::Result<()> {
    let _factories = experimental_factory_registry()?;
    let hub = experimental_registry_hub()?;
    let _dispatch = experimental_dispatch_registry();

    let mut nlp = blank("en")?;
    nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
    nlp.add_pipe_with_hub("experimental_arc_predicter", AddPipeOptions::default(), Some(&hub))?;
    nlp.add_pipe_with_hub("experimental_arc_labeler", AddPipeOptions::default(), Some(&hub))?;
    assert_eq!(nlp.pipe_names().len(), 3);
    Ok(())
}
```

### Shared-`tok2vec` Coreference Pipeline (`CoreferenceResolver` -> `SpanResolver` -> `SpanCleaner`)

```rust
use spacy_experimental::from_config;
use spacy_infra::config::Config;

fn main() -> spacy_infra::error::Result<()> {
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

    let nlp = from_config(&cfg)?;
    assert_eq!(nlp.pipe_names().len(), 5);
    Ok(())
}
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Pure safe Rust CPU execution with zero additional external crates |
| `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf-training/cuda` |
| `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf-training/apple-accelerate` |

## License and Attribution

- This crate (`spacy-resf-experimental`) is licensed under the **MIT License**. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- Upstream reference: [`explosion/spacy-experimental`](https://github.com/explosion/spacy-experimental) (`v0.6.4`, MIT, `Copyright (C) 2021 ExplosionAI GmbH`).
- Third-party evaluation metric attribution: the LEA (Link-based Entity Aware, Moosavi & Strube 2016) coreference scorer in `spacy_experimental::coref::scorer` is adapted from [`coval`](https://github.com/ns-moosavi/coval) (`MIT`, `Copyright 2018 Nafise Sadat Moosavi`) via `explosion/spacy-experimental`.
