# spacy-resf-cli

Command-line interface (`spacy-resf` binary and testable `spacy_cli` library) implementing 16 spaCy CLI subcommands for configuration, conversion, debugging, training, pretraining, evaluation, inference, benchmarking, packaging, and model download for [`spacy-resf`](https://github.com/luxiant/spacy).

## Usage

Install the `spacy-resf` executable (or enable `community-segmenters` to run all 13 community languages directly from the CLI):

```bash
cargo install spacy-resf-cli --version 1.1.0
cargo install spacy-resf-cli --version 1.1.0 --features community-segmenters
```

Representative commands:

```bash
spacy-resf info
spacy-resf init config config.cfg --lang en --pipeline tagger,ner
spacy-resf convert corpus.conllu ./out
spacy-resf train config.cfg --output ./output --paths.train train.spacy --paths.dev dev.spacy
spacy-resf evaluate ./output/model-best dev.spacy --output metrics.json
```

Community multilingual model discovery, filtering, and verified installation (`14` registered CPU archives across `13` languages):

```bash
# List all registered community models from the remote index or embedded offline snapshot
spacy-resf download --community --list
spacy-resf download --community --list --offline

# Filter by language, commercial usability, model origin, or required component
spacy-resf download --community --list --lang fa --commercial-only
spacy-resf download --community --list --origin cleanroom
spacy-resf download --community --list --component ner

# Stream, pre-verify FIPS 180-4 SHA-256 and size_bytes, print license/provenance notice, and install
spacy-resf download --community cs_core_news_sm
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
| `default` | Yes | Pure safe Rust and pure MIT CPU CLI across all 16 subcommands (includes `--community` listing and SHA-256 verified downloads) |
| `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf/cuda` |
| `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf/apple-accelerate` |
| `community-segmenters` | No | Injects all 13 community language rule packs, morphological segmenters, and bundled lexicons (`spacy-resf-community-pipeline`) across CLI inference, evaluation, debugging, and training commands |

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
