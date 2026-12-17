# spacy-resf-cli

Command-line interface (`spacy-resf` binary and testable `spacy_cli` library) implementing 16 spaCy CLI subcommands for configuration, conversion, debugging, training, pretraining, evaluation, inference, benchmarking, packaging, and model download for [`spacy-resf`](https://github.com/luxiant/spacy).

## Usage

Install the `spacy-resf` executable:

```bash
cargo install spacy-resf-cli
```

Representative commands:

```bash
spacy-resf info
spacy-resf init config config.cfg --lang en --pipeline tagger,ner
spacy-resf convert corpus.conllu ./out
spacy-resf train config.cfg --output ./output --paths.train train.spacy --paths.dev dev.spacy
spacy-resf evaluate ./output/model-best dev.spacy --output metrics.json
```

Or invoke the CLI programmatically in Rust via `spacy_cli::run_cli_from_args`:

```rust
use spacy_cli::{CliIo, EXIT_SUCCESS, run_cli_from_args};

let (io, captured) = CliIo::captured();
let code = run_cli_from_args(["spacy-resf", "--version"], &io);
assert_eq!(code, EXIT_SUCCESS);
assert!(captured.stdout().contains("spacy-resf"));
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Pure safe Rust CPU CLI across all 16 subcommands |
| `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf/cuda` |
| `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf/apple-accelerate` |

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
