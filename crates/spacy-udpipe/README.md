# spacy-udpipe

`spacy-udpipe` is an independent MIT-licensed adapter crate that connects the pure-Rust `udpipe-resf` inference engine to the `spacy` Rust workspace through the polymorphic `DocTokenizer` boundary.

## Scope and Isolation

- Implements `UDPipeTokenizer` (`DocTokenizer + Send + Sync`) for lock-free concurrent inference with `is_serializable() == false` and explicit `explain()` rejection.
- Runs direct struct-level inference (`InputFormat::read_sentences` -> `Model::annotate_batch` -> `Doc`) without CoNLL-U string round-trips, and shares the same Universal Dependencies mapper with offline `conllu_to_doc`.
- Isolates all `udpipe-resf` types and errors behind opaque wrappers and `SpacyError`.
- Depends only on `udpipe-resf` default inference features (`train` and `candle-core` remain disabled) and unidirectional core crates (`spacy-rules`, `spacy-language`, `spacy-core`, `spacy-infra`).

## Usage

### Load a Local Model File

```rust,no_run
use spacy_udpipe::{UDPipeOptions, load_from_path_with_options};

fn main() -> spacy_infra::error::Result<()> {
    let options = UDPipeOptions::new().with_tag(true).with_parse(true);
    let nlp = load_from_path_with_options("en", "models/english-ewt.udpipe2", options)?;
    let doc = nlp.call("Cats sleep peacefully.")?;
    assert_eq!(doc.len(), 4);
    Ok(())
}
```

### Restore a Saved Pipeline via RegistryHub

```rust,no_run
use spacy_infra::registry::RegistryHub;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_rules::{builtin_factory_registry, builtin_language_registry};
use spacy_udpipe::register_udpipe_registries;

fn main() -> spacy_infra::error::Result<()> {
    let mut hub = RegistryHub::new();
    register_udpipe_registries(&mut hub)?;

    let langs = builtin_language_registry();
    let factories = builtin_factory_registry();
    let nlp = Language::load_from_disk(
        "saved_pipeline",
        FromConfigOptions {
            lang_registry: Some(&langs),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            ..FromConfigOptions::default()
        },
    )?;
    let _doc = nlp.call("Restored pipeline.")?;
    Ok(())
}
```

## Licensing and Attribution

- This crate (`spacy-udpipe`) is licensed under the **MIT License**.
- The API design draws from the original Python [TakeLab/spacy-udpipe](https://github.com/TakeLab/spacy-udpipe) project (MIT License).
- This crate depends on [`udpipe-resf`](https://crates.io/crates/udpipe-resf), which is licensed under the **Mozilla Public License 2.0 (MPL-2.0)**. Because Rust crates are statically linked into downstream binaries, consumers distributing compiled artifacts that incorporate `udpipe-resf` must preserve MPL-2.0 file-level source availability for the `udpipe-resf` component. Upstream source code is available at:
  - Repository: https://github.com/luxiant/udpipe
  - Crate registry: https://crates.io/crates/udpipe-resf
