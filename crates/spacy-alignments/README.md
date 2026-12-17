# spacy-resf-alignments

Pure safe Rust bidirectional token-to-token and subword alignment (`get_alignments`, `get_alignments_strict`, `Alignment`) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they need standalone token alignment without core document or pipeline crates.

## Usage

```toml
[dependencies]
spacy-resf-alignments = "1.0"
```

```rust
use spacy_alignments::get_alignments;

fn main() {
    let (a2b, b2a) = get_alignments(&["New", "York", "City"], &["New York", "City"]);
    assert_eq!(a2b, vec![vec![0], vec![0], vec![1]]);
    assert_eq!(b2a, vec![vec![0, 1], vec![2]]);
}
```

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
