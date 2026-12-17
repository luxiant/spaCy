# spacy-resf-core

Core linguistic data structures (`Vocab`, `StringStore`, `Lexeme`, `Morphology`, `Lookups`, `Vectors`, `Doc`, `Token`, `Span`, `SpanGroup`, `Retokenizer`, `Underscore`, and `DocBin`) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they require only the document and vocabulary container layer.

## Usage

```toml
[dependencies]
spacy-resf-core = "1.0"
```

```rust
use std::sync::Arc;
use spacy_core::{Doc, Pos, Vocab};

fn main() -> spacy_infra::error::Result<()> {
    let vocab = Arc::new(Vocab::new());
    let mut doc = Doc::from_words(vocab, &["Cats", "sleep"], Some(&[true, false]))?;
    if let Some(mut tok) = doc.token_mut(0) {
        tok.set_pos(Pos::Noun);
    }
    assert_eq!(doc.text(), "Cats sleep");
    assert_eq!(doc.get(0).map(|t| t.pos()), Some(Pos::Noun));
    Ok(())
}
```

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
