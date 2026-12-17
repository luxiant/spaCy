# spacy-resf-displacy

Pure safe Rust displaCy SVG and HTML visualizer (`DepRenderer`, `EntRenderer`, `SpanRenderer`) with strict XSS escaping, `wasm32-unknown-unknown` renderer compatibility, and a bounded loopback HTTP/1.1 preview server (`serve`) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they need standalone visualization without pipeline or training crates.

## Usage

```toml
[dependencies]
spacy-resf-displacy = "1.0"
```

```rust
use std::sync::Arc;
use spacy_core::{Doc, SetEntsDefault, SpanRecord, Vocab};
use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};

fn main() -> spacy_infra::error::Result<()> {
    let vocab = Arc::new(Vocab::new());
    let mut doc = Doc::from_words(Arc::clone(&vocab), &["Apple", "grew"], None)?;
    let org = vocab.strings().add("ORG")?;
    doc.set_ents(&[SpanRecord::with_label(0, 1, org)], SetEntsDefault::Outside)?;
    let html = render_doc(&doc, DisplacyStyle::Ent, &RenderOptions::default())?;
    assert!(html.contains("ORG"));
    Ok(())
}
```

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
