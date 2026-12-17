# spacy-resf-ml

Pure safe Rust Thinc-compatible neural layers, transition parsing engines (`ArcEager`, `BiluoPushDown`), ten trainable NLP components (`Tok2Vec`, `Tagger`, `Morphologizer`, `Senter`, `TextCategorizer`, `SpanCategorizer`, `EditTreeLemmatizer`, `DependencyParser`, `EntityRecognizer`, `EntityLinker`), and `load` / `set_pipeline_ops` entry points for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they need the neural inference layer without training loops or displaCy visualization.

## Usage

```toml
[dependencies]
spacy-resf-ml = "1.0"
```

```rust
use spacy_language::AddPipeOptions;
use spacy_ml::blank;

fn main() -> spacy_infra::error::Result<()> {
    let mut nlp = blank("en")?;
    nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
    nlp.add_pipe("tagger", AddPipeOptions::default())?;
    let doc = nlp.make_doc("Rust parses safely.")?;
    assert_eq!(doc.len(), 4);
    Ok(())
}
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Pure safe Rust CPU execution via `spacy-resf-tensor` |
| `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf-tensor/cuda` |
| `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf-tensor/apple-accelerate` |

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
