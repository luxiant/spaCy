# spacy-stanza

`spacy-stanza` is an independent MIT-licensed adapter crate that connects the pure-Rust `stanza-resf` pipeline engine to the `spacy` Rust workspace through the polymorphic `DocTokenizer` boundary.

## Scope and Isolation

- Implements `StanzaTokenizer` (`DocTokenizer + Send + Sync`) for lock-free concurrent inference with `is_serializable() == false` and explicit `explain()` rejection.
- Maps Stanza Universal Dependencies annotations (`sent_start`, `UPOS`, `XPOS`, `UFeats`, `LEMMA`, `HEAD`, `DEPREL`) and named entities (`doc.ents`) into `spacy::Doc` in strict annotation order.
- Provides an offline non-neural path (`StanzaTokenizer::from_offline_pretokenized` and `conllu_to_doc`) alongside a thin `download_model` wrapper.
- Isolates all `stanza-resf` types and errors behind opaque wrappers and `SpacyError`.
- Depends only on `stanza-resf` default CPU library features (`cli`, `cuda`, and `metal` remain disabled) and unidirectional core crates (`spacy-rules`, `spacy-language`, `spacy-core`, `spacy-infra`).

## Usage

### Load a Local Stanza Pipeline

```rust,no_run
use spacy_stanza::{StanzaDownloadMethod, StanzaOptions, load_pipeline_with_options};

fn main() -> spacy_infra::error::Result<()> {
    let options = StanzaOptions::new("en")
        .with_dir("stanza_resources")
        .with_download_method(StanzaDownloadMethod::None);
    let nlp = load_pipeline_with_options(options)?;
    let doc = nlp.call("Stanford University is in California.")?;
    assert!(!doc.is_empty());
    Ok(())
}
```

### Offline Non-Neural Pipeline

```rust
use spacy_stanza::load_offline_pretokenized;

fn main() -> spacy_infra::error::Result<()> {
    let nlp = load_offline_pretokenized("en")?;
    let doc = nlp.call("Cats sleep")?;
    assert_eq!(doc.len(), 2);
    Ok(())
}
```

## Licensing and Attribution

- This crate (`spacy-stanza`) is licensed under the **MIT License**.
- The API design draws from the original Python [explosion/spacy-stanza](https://github.com/explosion/spacy-stanza) project (MIT License).
- This crate depends on [`stanza-resf`](https://crates.io/crates/stanza-resf) (`1.0.0`), which is licensed under the **Apache License, Version 2.0 (Apache-2.0)**. Verification against the upstream `stanza-resf` `1.0.0` repository confirmed that no separate `NOTICE` file is distributed alongside its Apache-2.0 `LICENSE`. Upstream source code is available at:
  - Repository: https://github.com/luxiant/stanza
  - Crate registry: https://crates.io/crates/stanza-resf
