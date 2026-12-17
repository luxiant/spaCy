# spacy-resf-language

`Language` pipeline orchestrator, rule-based `Tokenizer`, polymorphic `DocTokenizer` boundary, `Pipe` trait, `FactoryRegistry`, `analyze_pipes`, and multi-threaded `pipe` streaming for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they require only the core pipeline orchestration layer without rule matchers or neural components.

## Usage

```toml
[dependencies]
spacy-resf-language = "1.0"
```

```rust
use spacy_language::blank;

fn main() -> spacy_infra::error::Result<()> {
    let nlp = blank("xx")?;
    let doc = nlp.call("Hello, Rust!")?;
    assert_eq!(doc.len(), 4);
    Ok(())
}
```

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
