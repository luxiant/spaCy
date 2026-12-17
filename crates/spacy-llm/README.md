# spacy-resf-llm

Independent MIT-licensed structured LLM pipeline satellite crate for [`spacy-resf`](https://github.com/luxiant/spacy).

Implements `LLMWrapper` (`"llm"`), `minijinja`-backed prompt templates (all 16 embedded `.jinja` templates matching upstream `explosion/spacy-llm` v0.7.4), document sharding, deterministic `LlmCache`, four backend modules (`mock`, `rest`, `hf`, `external`), all 11 standard task families (18 `@llm_tasks` factories), six `Doc` extensions via `LlmDocExt`, and explicit five-namespace registries while keeping the core `spacy-resf` dependency graph free of template, HTTP, and tokenizer crates.

## Usage

```toml
[dependencies]
spacy-resf-llm = "1.0"
# Optional features:
# spacy-resf-llm = { version = "1.0", features = ["rest", "hf"] }
```

### Multi-Stage Pipeline, Extensions, and Evaluation

```rust
use spacy_core::tokens::doc::SetEntsDefault;
use spacy_core::tokens::span_group::SpanRecord;
use spacy_infra::config::Config;
use spacy_llm::{LlmDocExt, from_config, llm_dispatch_registry};
use spacy_training::example::Example;
use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};

fn main() -> spacy_infra::error::Result<()> {
    let cfg = Config::from_str(r#"
[nlp]
lang = "en"
pipeline = ["llm_ner", "llm_rel"]

[components]

[components.llm_ner]
factory = "llm"
save_io = true

[components.llm_ner.task]
@llm_tasks = "spacy.NER.v2"
labels = ["PERSON", "GPE"]

[components.llm_ner.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "PERSON: Ada\nGPE: Paris"

[components.llm_rel]
factory = "llm"

[components.llm_rel.task]
@llm_tasks = "spacy.REL.v1"
labels = ["VISITED"]

[components.llm_rel.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "{\"dep\": 0, \"dest\": 1, \"relation\": \"VISITED\"}"
"#)?;

    let nlp = from_config(&cfg)?;
    let doc = nlp.call("Ada visited Paris")?;
    assert_eq!(doc.ents().len(), 2);
    assert_eq!(doc.llm_rel()?.len(), 1);

    let mut gold = nlp.make_doc("Ada visited Paris")?;
    let per = gold.vocab().strings().add("PERSON")?;
    let gpe = gold.vocab().strings().add("GPE")?;
    gold.set_ents(
        &[SpanRecord::with_label(0, 1, per), SpanRecord::with_label(2, 3, gpe)],
        SetEntsDefault::Outside,
    )?;
    let dispatch = llm_dispatch_registry();
    let _scores = nlp.evaluate_with_options(
        &[Example::new(nlp.make_doc("Ada visited Paris")?, gold)?],
        &EvaluateOptions {
            dispatch: Some(&dispatch),
            ..EvaluateOptions::default()
        },
    )?;
    Ok(())
}
```

### Live Backend Smoke Tests (`#[ignore]`)

```bash
# Offline test suites
cargo test -p spacy-resf-llm
cargo test -p spacy-resf-llm --features "rest,hf"

# Optional live REST API smoke test (--features rest)
SPACY_LLM_REST_MODEL=spacy.GPT-4.v3 SPACY_LLM_API_KEY=... \
  cargo test -p spacy-resf-llm --features rest --test live_backends -- --ignored --nocapture

# Optional local Hugging Face safetensors directory smoke test (--features hf)
SPACY_LLM_HF_MODEL_DIR=/path/to/hf-model \
  cargo test -p spacy-resf-llm --features hf --test live_backends -- --ignored --nocapture
```

## Feature Flags

| Feature | Default | Dependencies Added | Description |
| --- | --- | --- | --- |
| `default` | Yes | `minijinja` only | Pure CPU offline build with all 11 task families, 16 embedded templates, `MockBackend`, `LlmCache`, `HttpTransport`, and `LocalTextGenerator` |
| `rest` | No | `ureq` (`rustls`, `gzip`) | Synchronous HTTPS client (`UreqHttpTransport`) without `tokio`, `reqwest`, or OpenSSL |
| `hf` | No | `tokenizers`, `safetensors` | Local Hugging Face directory validation (`HfLocalModelBundle`, rejecting pickle `.bin`/`.pt`/`.pth`) and opaque tokenizer adapter (`HfTokenizerAdapter`) |

## License and Attribution

- This crate (`spacy-resf-llm`) is licensed under the **MIT License**. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE).
- Upstream reference: `explosion/spacy-llm` v0.7.4 (`MIT License`, `Copyright (c) 2023 Explosion`).
- `minijinja` 3.1 (`Apache-2.0`; verified from the `crates.io` tarball that no `NOTICE` file is shipped; enabled with `default-features = false, features = ["builtins", "std_collections"]`).
- `ureq` 3.6 (optional `rest` feature; `MIT OR Apache-2.0`; verified from the `crates.io` tarball that no `NOTICE` file is shipped).
- `tokenizers` 0.23 and `safetensors` 0.8 (optional `hf` feature; `Apache-2.0`).
