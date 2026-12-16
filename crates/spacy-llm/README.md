# spacy-llm

`spacy-llm` is an independent MIT-licensed satellite crate for the Rust `spacy` workspace. It implements the structured LLM pipeline wrapper, Jinja2 prompt templating, document sharding, deterministic caching, backend protocols, explicit registries, and all 11 standard task families corresponding to upstream `explosion/spacy-llm` (v0.7.4), while keeping the core `spacy` library crates free of template, HTTP, and tokenizer dependencies.

## Features and Architecture

- **Core protocols (`spacy_llm::ty`)**: `PromptInput` (`Text`, `Messages`), `ChatMessage`, `FewShotExample` (`ExtValue`-backed), `ShardSpan`, `DocPrompts`, object-safe `LlmBackend: Send + Sync` and `LlmTask: Send + Sync` (with `score(&self, &[Example]) -> Result<ScoreMap>`), `TokenEstimator`, `ShardMapper`, `ShardReducer`, `Normalizer`, and `TaskResponseParser`.
- **Prompt templates (`spacy_llm::templates`)**: opaque `PromptTemplate` and `TemplateEngine` wrapping `minijinja` 3.1 (`UndefinedPolicy::Strict` by default), crate-neutral `TemplateContext = BTreeMap<String, ExtValue>`, Python-compatible method/function bridges (`dict.items()`, `str.join()`, `span.to_str()`, `item.model_dump_json()`, `preannotate(example)`), deterministic serialization, and all **16** statically embedded verbatim `.jinja` templates (`raw.v1`, `ner.v1`–`v3`, `spancat.v1`–`v3`, `textcat.v1`–`v3`, `lemma.v1`, `rel.v1`, `entity_linker.v1`, `sentiment.v1`, `summarization.v1`, `translation.v1`).
- **Readers and normalizers (`spacy_llm::readers`, `spacy_llm::normalizer`)**: `spacy.FileReader.v1` (UTF-8), `spacy.FewShotReader.v1` (`.json`, `.json.gz`, `.jsonl`, `.jsonl.gz`, `.yml`, `.yaml`), and serializable built-in normalizers (`Strip`, `Lowercase`, `StripAndLowercase`, `Identity`) alongside non-serializable custom closures.
- **Task cores and sharding (`spacy_llm::tasks::{builtin_task, sharding, span}`)**: `BuiltinTaskCore` (`"cfg"`, `"template"`, `"examples"` `exclude` serialization), `LabelledTaskCore` (deterministic `BTreeSet` labels, `E187` validation, `cfg["labels"]` sync), `SpanTaskCore` (standard `v1`/`v2` and Chain-of-Thought `v3` parsing, UTF-8 character-offset matching, `LabelCheck.v1` / `LabelCheckCoT.v1`), `WhitespaceTokenEstimator` (`spacy.NTokenEstimator.v1`), and greedy binary-search `ShardMapperKind::Sharded` (`spacy.ShardMapper.v1`).
- **All 11 standard task families (`18` `@llm_tasks` factories)**:
  - Baseline: `NoOpTask` (`spacy.NoOp.v1`, `spacy.NoOpNoShards.v1`), `RawTask` (`spacy.Raw.v1`).
  - Core NLP: `NerTask` (`spacy.NER.v1`–`v3`, `filter_spans` + strict `Doc::set_ents`, `get_ner_prf`), `SpanCatTask` (`spacy.SpanCat.v1`–`v3`, overlapping `SpanGroup`, `score_spans`), `TextCatTask` (`spacy.TextCat.v1`–`v3`, binary auto-exclusive promotion, `score_cats`), `LemmaTask` (`spacy.Lemma.v1`, `LemmaParser.v1`, `LemmaScorer.v1`, `score_token_attr`).
  - Extended / Relational / Linking: `RelTask` (`spacy.REL.v1`, `RelationItem`, entity-offset shard merging, `rel_p`/`rel_r`/`rel_f`/`rel_per_type`), `EntityLinkerTask` (`spacy.EntityLinker.v1`, stateless `CandidateSelector`, `spacy_rules::kb::KnowledgeBase` via `KBFileLoader.v1`/`KBObjectLoader.v1`/`EntityDescriptionReader.v1`/`CandidateSelector.v1`, `score_links`), `SentimentTask` (`spacy.Sentiment.v1`, finite `f64` / `Null` recovery, `acc_sentiment`), `SummarizationTask` (`spacy.Summarization.v1`, `max_n_words`), `TranslationTask` (`spacy.Translation.v1`, required `target_lang`, optional `source_lang`).
- **Explicit `Vocab` extensions and `LlmDocExt` (`spacy_llm::extensions`)**: global-singleton-free registration (`register_llm_extensions`, `ensure_llm_extensions`) for all 6 standard `Doc` extensions (`llm_io`, `llm_reply`, `rel`, `sentiment`, `summary`, `translation`) and strongly-typed single-storage access via `LlmDocExt`, preserved across `DocBin::with_options(attrs, true)` into fresh `Vocab` instances.
- **Deterministic cache (`spacy_llm::cache`)**: `LlmCache` (`spacy.BatchCache.v1`) keyed by `spacy_infra::hash::hash64`, persisting `prompt_template.txt`, `index.jsonl`, and `<batch_id>.spacy` (`DocBin(store_user_data = true)`), with `Option<u64>` batch lookup and strict rejection of `0` limits.
- **Backends (`spacy_llm::models`)**:
  - `models::mock`: `MockBackend` (`spacy.Mock.v1`) with fixed, sequential, or closure responses and thread-safe prompt recording.
  - `models::rest`: feature-independent `HttpTransport`, retry policy (`429`, `500`, `502`, `503`, `504`, and timeouts with exponential backoff), explicit `verify_auth(&self)`, all 46 upstream REST `@llm_models` identifiers across OpenAI, Anthropic, Cohere, PaLM, Azure OpenAI, and NoOp, plus synchronous `UreqHttpTransport` under `--features rest`.
  - `models::hf`: `HfModelConfig`, allowlists and context lengths for all 6 upstream causal LM families (`Dolly`, `Falcon`, `Llama2`, `Mistral`, `OpenLLaMA`, `StableLM`), `LocalTextGenerator`, `HfBackend`, and optional local directory validation (`config.json`, `tokenizer.json`, `*.safetensors`; pickle `.bin`/`.pt`/`.pth` strictly rejected) under `--features hf`.
  - `models::external`: `ClosureBackend`, `ExternalBackendAdapter`, and explicit `SpacyError::Config` rejection for Python-only LangChain wrappers.
- **Pipeline wrapper and 5-namespace registries (`spacy_llm::pipeline::llm`, `spacy_llm::registry`)**: `LLMWrapper` (`"llm"`, `Pipe + ScorablePipe`, 3-key `"cfg"`/`"vocab"`/`"task"` `exclude` serialization without persisting credentials), `register_llm_factories` (`"llm"` 1), `register_llm_registries` (`"llm_tasks"` 18, `"llm_misc"` 22, `"misc"` 4, `"llm_models"` 53, `"llm_queries"` 1), `register_llm_dispatch` (`ScorablePipe`), and convenience entry points (`blank`, `from_config`, `load_from_disk`).

## Cargo Features

| Feature | Default | Dependencies Added | Purpose |
| --- | --- | --- | --- |
| `default` | enabled | none (`minijinja` only) | Pure CPU, offline builds with all 11 task families, 16 templates, `MockBackend`, `LlmCache`, `HttpTransport`, and `LocalTextGenerator`. |
| `rest` | disabled | `ureq` (`rustls`, `gzip`) | Synchronous HTTPS client (`UreqHttpTransport`) without `tokio`, `reqwest`, or OpenSSL. |
| `hf` | disabled | `tokenizers`, `safetensors` | Local Hugging Face directory validation (`HfLocalModelBundle`) and opaque tokenizer adapter (`HfTokenizerAdapter`). |

`spacy-llm` does not define workspace accelerator features (`cuda`, `apple-accelerate`).

## Installation

Add `spacy-llm` as a path or workspace dependency:

```toml
[dependencies]
spacy-llm = { path = "crates/spacy-llm" }
# Optional features:
# spacy-llm = { path = "crates/spacy-llm", features = ["rest", "hf"] }
```

## Multi-Stage Pipeline, Extensions, KnowledgeBase, and Evaluation Example

```rust,no_run
use spacy_core::tokens::doc::SetEntsDefault;
use spacy_core::tokens::span_group::SpanRecord;
use spacy_infra::config::Config;
use spacy_llm::{LlmDocExt, from_config, llm_dispatch_registry};
use spacy_training::example::Example;
use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};

fn main() -> spacy_infra::error::Result<()> {
    let cfg = Config::from_str(
        r#"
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
"#,
    )?;

    let nlp = from_config(&cfg)?;
    let doc = nlp.call("Ada visited Paris")?;
    println!("ents={}, rels={:?}", doc.ents().len(), doc.llm_rel()?);

    // Evaluate LLM components through ScorablePipe dispatch.
    let mut gold = nlp.make_doc("Ada visited Paris")?;
    let per = gold.vocab().strings().add("PERSON")?;
    let gpe = gold.vocab().strings().add("GPE")?;
    gold.set_ents(
        &[SpanRecord::with_label(0, 1, per), SpanRecord::with_label(2, 3, gpe)],
        SetEntsDefault::Outside,
    )?;
    let dispatch = llm_dispatch_registry();
    let scores = nlp.evaluate_with_options(
        &[Example::new(nlp.make_doc("Ada visited Paris")?, gold)?],
        &EvaluateOptions {
            dispatch: Some(&dispatch),
            ..EvaluateOptions::default()
        },
    )?;
    println!("scores={scores:?}");
    Ok(())
}
```

## Two-Tier Testing

- **Tier 1 (always-on offline CI)**:
  ```bash
  cargo test -p spacy-llm
  cargo test -p spacy-llm --features "rest,hf"
  ```
- **Tier 2 (optional live REST API and local HF model smoke tests, `#[ignore]`)**:
  ```bash
  # Live REST API smoke test (--features rest)
  SPACY_LLM_REST_MODEL=spacy.GPT-4.v3 SPACY_LLM_API_KEY=... \
    cargo test -p spacy-llm --features rest --test live_backends -- --ignored --nocapture

  # Local Hugging Face safetensors directory smoke test (--features hf)
  SPACY_LLM_HF_MODEL_DIR=/path/to/hf-model \
    cargo test -p spacy-llm --features hf --test live_backends -- --ignored --nocapture
  ```

## Origin and Third-Party Licenses

- Upstream reference: `explosion/spacy-llm` v0.7.4 (`MIT License`, Copyright (c) 2023 Explosion).
- `minijinja` 3.1.0 (`Apache-2.0`; verified from the crates.io tarball that no `NOTICE` file is shipped; enabled with `default-features = false, features = ["builtins", "std_collections"]`, introducing zero transitive external crates).
- `ureq` 3.6.0 (optional `rest` feature; `MIT OR Apache-2.0`; verified from the crates.io tarball that no `NOTICE` file is shipped).
- `tokenizers` 0.23 and `safetensors` 0.8 (optional `hf` feature; `Apache-2.0`, reused from the workspace dependency declarations).
