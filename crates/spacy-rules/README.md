# spacy-resf-rules

Rule-based matchers (`Matcher`, `PhraseMatcher`, `DependencyMatcher`), `InMemoryLookupKB`, seven non-neural rule pipeline components, external lookup loaders, and English language rules (`EnLanguage`) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they require only rule-based NLP components without neural models.

## Usage

```toml
[dependencies]
spacy-resf-rules = "1.0"
```

```rust
use std::sync::Arc;
use spacy_rules::{Matcher, TokenPattern, blank};

fn main() -> spacy_infra::error::Result<()> {
    let nlp = blank("en")?;
    let doc = nlp.call("Hello Rust world")?;
    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher.add("RUST", vec![vec![TokenPattern::new().with_orth("Rust")]])?;
    assert_eq!(matcher.call(&doc)?.len(), 1);
    Ok(())
}
```

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
