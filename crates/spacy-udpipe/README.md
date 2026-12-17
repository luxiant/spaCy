# spacy-resf-udpipe

Independent MIT-licensed `DocTokenizer` adapter crate connecting the pure-Rust `udpipe-resf` inference engine to [`spacy-resf`](https://github.com/luxiant/spacy) pipelines.

All `udpipe-resf` types and errors are isolated behind opaque wrappers (`UDPipeTokenizer`, `UDPipeOptions`) and `SpacyError`. Default inference uses `udpipe-resf` without `train` or `candle-core` dependencies.

## Usage

```toml
[dependencies]
spacy-resf-udpipe = "1.0"
```

### Offline CoNLL-U Conversion

```rust
use std::sync::Arc;
use spacy_core::Vocab;
use spacy_udpipe::conllu_to_doc;

fn main() -> spacy_infra::error::Result<()> {
    let conllu = "1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n2\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\t_\n\n";
    let doc = conllu_to_doc(Arc::new(Vocab::new()), conllu)?;
    assert_eq!(doc.len(), 2);
    Ok(())
}
```

### Load a Local Model File

```rust
use spacy_udpipe::{UDPipeOptions, load_from_path_with_options};

fn main() -> spacy_infra::error::Result<()> {
    let options = UDPipeOptions::new().with_tag(true).with_parse(true);
    let nlp = load_from_path_with_options("en", "models/english-ewt.udpipe2", options)?;
    let doc = nlp.call("Cats sleep peacefully.")?;
    assert_eq!(doc.len(), 4);
    Ok(())
}
```

### Restore a Saved Pipeline via `RegistryHub`

```rust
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

## License and Attribution

- This crate (`spacy-resf-udpipe`) is licensed under the **MIT License**. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- The API design draws from the original Python [TakeLab/spacy-udpipe](https://github.com/TakeLab/spacy-udpipe) project (MIT License).
- This crate depends on [`udpipe-resf`](https://crates.io/crates/udpipe-resf), which is licensed under the **Mozilla Public License 2.0 (MPL-2.0)**. Because Rust crates are statically linked into downstream binaries, consumers distributing compiled artifacts that incorporate `udpipe-resf` must preserve MPL-2.0 file-level source availability for the `udpipe-resf` component. Upstream source code is available at:
  - Repository: <https://github.com/luxiant/udpipe>
  - Crate registry: <https://crates.io/crates/udpipe-resf>
