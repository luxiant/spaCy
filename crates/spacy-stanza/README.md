# spacy-resf-stanza

Independent MIT-licensed `DocTokenizer` adapter crate connecting the pure-Rust `stanza-resf` pipeline engine to [`spacy-resf`](https://github.com/luxiant/spacy) pipelines.

Maps Universal Dependencies annotations (`sent_start`, `UPOS`, `XPOS`, `UFeats`, `LEMMA`, `HEAD`, `DEPREL`) and named entities (`doc.ents`) into `spacy::Doc` while isolating all `stanza-resf` types and errors behind opaque wrappers (`StanzaTokenizer`, `StanzaOptions`) and `SpacyError`. Depends only on `stanza-resf` default CPU library features.

## Usage

```toml
[dependencies]
spacy-resf-stanza = "1.0"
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

### Load a Local Stanza Pipeline

```rust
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

## License and Attribution

- This crate (`spacy-resf-stanza`) is licensed under the **MIT License**. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- The API design draws from the original Python [explosion/spacy-stanza](https://github.com/explosion/spacy-stanza) project (MIT License).
- This crate depends on [`stanza-resf`](https://crates.io/crates/stanza-resf) (`1.0.0`), which is licensed under the **Apache License, Version 2.0 (Apache-2.0)**. Verification against the upstream `stanza-resf` `1.0.0` repository confirmed that no separate `NOTICE` file is distributed alongside its Apache-2.0 `LICENSE`. Upstream source code is available at:
  - Repository: <https://github.com/luxiant/stanza>
  - Crate registry: <https://crates.io/crates/stanza-resf>
