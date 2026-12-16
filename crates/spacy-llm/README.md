# spacy-llm

`spacy-llm` is an independent MIT-licensed satellite crate for the Rust `spacy` workspace. It implements the pipeline wrapper, Jinja2 prompt templating, sharding, deterministic caching, backend protocols, and explicit registry integration corresponding to upstream `explosion/spacy-llm` (v0.7.4), while keeping the core `spacy` library crates free of template, HTTP, and tokenizer dependencies.

## Scope (Phase 1)

Phase 1 (`sat-llm-1`) delivers the foundation and baseline tasks:

- Core protocols (`spacy_llm::ty`): `PromptInput` (`Text`, `Messages`), `ChatMessage`, `FewShotExample` (`ExtValue`-backed), `ShardSpan`, `DocPrompts`, object-safe `LlmBackend: Send + Sync` and `LlmTask: Send + Sync`, `TokenEstimator`, `ShardMapper`, `ShardReducer`, `Normalizer`, and `TaskResponseParser`.
- Prompt templates (`spacy_llm::templates`): opaque `PromptTemplate` and `TemplateEngine` wrapping `minijinja` (`UndefinedPolicy::Strict` by default), neutral `TemplateContext = BTreeMap<String, ExtValue>`, deterministic serialization, and statically embedded `raw.v1.jinja`.
- Readers and normalizers (`spacy_llm::readers`, `spacy_llm::normalizer`): `spacy.FileReader.v1` (UTF-8), `spacy.FewShotReader.v1` (`.json`, `.json.gz`, `.jsonl`, `.jsonl.gz`, `.yml`, `.yaml`), and serializable built-in normalizers (`Strip`, `Lowercase`, `StripAndLowercase`, `Identity`) alongside non-serializable custom hooks.
- Compositional task cores and sharding (`spacy_llm::tasks::{builtin_task, sharding}`): `BuiltinTaskCore` (`"cfg"`, `"template"`, `"examples"` `exclude` serialization), `LabelledTaskCore` (deterministic `BTreeSet` labels, `E187` validation, `cfg["labels"]` sync), `WhitespaceTokenEstimator` (`spacy.NTokenEstimator.v1`), and greedy binary-search `ShardMapperKind::Sharded` (`spacy.ShardMapper.v1`).
- Deterministic cache (`spacy_llm::cache`): `LlmCache` (`spacy.BatchCache.v1`) keyed by `spacy_infra::hash::hash64`, persisting `prompt_template.txt`, `index.jsonl`, and `<batch_id>.spacy` (`DocBin` with `store_user_data = true`), protected by an independent `Mutex`.
- Backends (`spacy_llm::models`):
  - `models::mock`: `MockBackend` (included in default builds) with fixed, sequential, or closure responses and thread-safe prompt recording.
  - `models::rest`: feature-independent `HttpTransport`, retry policy (`429`, `500`, `502`, `503`, `504`, and timeouts with exponential backoff), all 46 upstream REST `@llm_models` identifiers across OpenAI, Anthropic, Cohere, PaLM, Azure OpenAI, and NoOp, plus synchronous `UreqHttpTransport` under `--features rest`.
  - `models::hf`: `HfModelConfig`, allowlists and context lengths for all 6 upstream causal LM families (`Dolly`, `Falcon`, `Llama2`, `Mistral`, `OpenLLaMA`, `StableLM`), `LocalTextGenerator`, `HfBackend`, and optional local directory validation (`config.json`, `tokenizer.json`, `*.safetensors`; pickle `.bin`/`.pt`/`.pth` strictly rejected) under `--features hf`.
  - `models::external`: `ClosureBackend`, `ExternalBackendAdapter`, and explicit `SpacyError::Config` rejection for Python-only LangChain wrappers.
- Pipeline component and baseline tasks (`spacy_llm::pipeline::llm`, `spacy_llm::tasks::{noop, raw}`): `LLMWrapper` (`"llm"`), explicit `Vocab` registration for `doc._.llm_io` (`save_io`), 3-key (`"cfg"`, `"vocab"`, `"task"`) `exclude` serialization without persisting credentials, `NoOpTask` (`spacy.NoOp.v1` / `spacy.NoOpNoShards.v1`), and `RawTask` (`spacy.Raw.v1`, default `field = "llm_reply"`).
- Explicit registries (`spacy_llm::registry`): `register_llm_factories` / `llm_factory_registry`, `register_llm_registries` / `llm_registry_hub` (5 upstream namespaces: `"misc"`, `"llm_tasks"`, `"llm_models"`, `"llm_misc"`, `"llm_queries"`), `register_llm_dispatch` / `llm_dispatch_registry`, and convenience entry points (`blank`, `from_config`, `load_from_disk`).

Domain-specific tasks (`NER`, `SpanCat`, `TextCat`, `Lemma`, `REL`, `Sentiment`, `Summarization`, `Translation`, `EntityLinker`) are scheduled for Phase 2 (`sat-llm-2`).

## Cargo Features

| Feature | Default | Dependencies Added | Purpose |
| --- | --- | --- | --- |
| `default` | enabled | none (`minijinja` only) | Pure CPU, offline builds with `MockBackend`, `PromptTemplate`, `LlmCache`, `HttpTransport`, and `LocalTextGenerator`. |
| `rest` | disabled | `ureq` (`rustls`, `gzip`) | Synchronous HTTPS client (`UreqHttpTransport`) without `tokio`, `reqwest`, or OpenSSL. |
| `hf` | disabled | `tokenizers`, `safetensors` | Local Hugging Face directory validation (`HfLocalModelBundle`) and opaque tokenizer adapter (`HfTokenizerAdapter`). |

`spacy-llm` does not define workspace accelerator features (`cuda`, `apple-accelerate`).

## Installation

Add `spacy-llm` alongside the workspace or as a path dependency:

```toml
[dependencies]
spacy-llm = { path = "crates/spacy-llm" }
# Optional features:
# spacy-llm = { path = "crates/spacy-llm", features = ["rest", "hf"] }
```

## Explicit Registry Usage

`spacy-llm` avoids global mutable singletons and dynamic plugin scanning. Register factories explicitly or use the convenience entry points:

```rust,no_run
use spacy_infra::config::Config;
use spacy_llm::{
    from_config, llm_dispatch_registry, llm_factory_registry, llm_registry_hub,
};

fn main() -> spacy_infra::error::Result<()> {
    let cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["llm"]

[components]

[components.llm]
factory = "llm"
save_io = true

[components.llm.task]
@llm_tasks = "spacy.Raw.v1"
field = "llm_reply"

[components.llm.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "42"
"#,
    )?;

    // Convenience entry point pre-injects all three registries.
    let nlp = from_config(&cfg)?;
    let doc = nlp.call("What is 6 * 7?")?;
    println!("tokens={}, reply={:?}", doc.len(), doc.ext().get("llm_reply")?);

    // Explicit registry builders remain available for custom composition.
    let _factories = llm_factory_registry()?;
    let _hub = llm_registry_hub()?;
    let _dispatch = llm_dispatch_registry();
    Ok(())
}
```

## Origin and Third-Party Licenses

- Upstream reference: `explosion/spacy-llm` v0.7.4 (`MIT License`, Copyright (c) 2023 Explosion).
- `minijinja` 3.1.0 (`Apache-2.0`; verified from the crates.io tarball that no `NOTICE` file is shipped; enabled with `default-features = false, features = ["builtins", "std_collections"]`, introducing zero transitive external crates).
- `ureq` 3.6.0 (optional `rest` feature; `MIT OR Apache-2.0`; verified from the crates.io tarball that no `NOTICE` file is shipped).
- `tokenizers` 0.23 and `safetensors` 0.8 (optional `hf` feature; `Apache-2.0`, reused from the workspace dependency declarations).
