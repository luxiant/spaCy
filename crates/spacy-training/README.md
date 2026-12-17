# spacy-resf-training

Corpus readers, `Example` alignment, `Scorer` evaluation metrics, learning-rate schedules, `Optimizer` (`Adam`, `RAdam`, `SGD`), `Tok2Vec` pretraining, and deterministic supervised training loops (`init_nlp`, `train`, `pretrain`) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they require only the training and evaluation layer.

## Usage

```toml
[dependencies]
spacy-resf-training = "1.0"
```

```rust
use spacy_ml::blank;
use spacy_training::{Example, Scorer};

fn main() -> spacy_infra::error::Result<()> {
    let nlp = blank("en")?;
    let ex = Example::new(nlp.make_doc("Cats sleep.")?, nlp.make_doc("Cats sleep.")?)?;
    let scores = Scorer::new().score(&[ex])?;
    assert_eq!(scores.get("token_acc").and_then(|v| v.as_f64()), Some(1.0));
    Ok(())
}
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Pure safe Rust CPU training and evaluation |
| `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf-ml/cuda` |
| `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf-ml/apple-accelerate` |

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
