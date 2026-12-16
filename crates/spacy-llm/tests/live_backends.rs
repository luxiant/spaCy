//! Tier 2 optional live-backend and local-model smoke harness (`#[ignore]`) (`DQ-341`).
//!
//! Always compiled by `--all-targets`, but never executed during offline CI unless explicitly
//! invoked with `--ignored` alongside `SPACY_LLM_*` environment variables:
//!
//! - Live REST API (`--features rest`):
//!   `SPACY_LLM_REST_MODEL=spacy.GPT-4.v3 SPACY_LLM_API_KEY=... [SPACY_LLM_REST_ENDPOINT=...] cargo test -p spacy-llm --features rest --test live_backends -- --ignored --nocapture`
//! - Local Hugging Face safetensors directory (`--features hf`):
//!   `SPACY_LLM_HF_MODEL_DIR=/path/to/hf-model cargo test -p spacy-llm --features hf --test live_backends -- --ignored --nocapture`

// DD:DQ-341 — Provide always-compiled Tier 2 #[ignore] smoke harness for live REST API and local HF model directories.

#[cfg(feature = "rest")]
#[test]
#[ignore = "requires live REST API credentials via SPACY_LLM_API_KEY and optional SPACY_LLM_REST_MODEL / SPACY_LLM_REST_ENDPOINT"]
fn tier2_live_rest_api_ner_smoke() {
    use std::sync::Arc;

    use spacy_core::tokens::doc::Doc;
    use spacy_core::vocab::Vocab;
    use spacy_language::pipeline::Pipe;
    use spacy_llm::{
        LLMWrapper, LlmCache, NerTask, NerVersion, RestBackend, RestConfig, UreqHttpTransport,
        lookup_rest_model_spec,
    };

    let model_id =
        std::env::var("SPACY_LLM_REST_MODEL").unwrap_or_else(|_| String::from("spacy.GPT-4.v3"));
    let api_key = std::env::var("SPACY_LLM_API_KEY")
        .expect("set SPACY_LLM_API_KEY to run tier2_live_rest_api_ner_smoke");
    let spec = lookup_rest_model_spec(&model_id)
        .unwrap_or_else(|| panic!("unknown SPACY_LLM_REST_MODEL '{model_id}'"));

    let mut cfg = RestConfig::from_spec(spec);
    cfg.api_key = Some(api_key);
    if let Ok(endpoint) = std::env::var("SPACY_LLM_REST_ENDPOINT") {
        cfg.endpoint = endpoint;
    }

    let backend = Arc::new(
        RestBackend::with_transport(cfg, Arc::new(UreqHttpTransport::new()))
            .expect("RestBackend::with_transport"),
    );
    let vocab = Arc::new(Vocab::new());
    let task = NerTask::new_default(
        NerVersion::V2,
        vec![String::from("PERSON"), String::from("ORG")],
    )
    .expect("NerTask::new_default");
    let wrapper = LLMWrapper::new(
        "live_ner",
        Arc::clone(&vocab),
        Box::new(task),
        backend,
        LlmCache::disabled().expect("disabled cache"),
        true,
        true,
    )
    .expect("LLMWrapper::new");

    let mut doc =
        Doc::from_words(vocab, &["Ada", "Lovelace", "worked", "at", "Acme"], None).unwrap();
    wrapper.call(&mut doc).expect("live REST call failed");
    assert!(!doc.user_data().is_empty());
}

#[cfg(feature = "hf")]
#[test]
#[ignore = "requires local Hugging Face safetensors directory via SPACY_LLM_HF_MODEL_DIR"]
fn tier2_live_local_hf_model_dir_validation_smoke() {
    use spacy_llm::HfLocalModelBundle;

    let model_dir = std::env::var("SPACY_LLM_HF_MODEL_DIR")
        .expect("set SPACY_LLM_HF_MODEL_DIR to run tier2_live_local_hf_model_dir_validation_smoke");
    let bundle = HfLocalModelBundle::load_from_dir(&model_dir)
        .expect("failed to validate local HF model directory");
    assert!(!bundle.metadata.safetensors_files.is_empty());
    let ids = bundle
        .tokenizer
        .encode_ids("Hello from spacy-llm", false)
        .expect("tokenizer encode failed");
    assert!(!ids.is_empty());
}

// DD:DQ-353 — Reject unfeatured live_backends execution explicitly instead of silently passing as a placeholder.
#[cfg(not(any(feature = "rest", feature = "hf")))]
#[test]
#[ignore = "requires --features rest (with SPACY_LLM_API_KEY) or --features hf (with SPACY_LLM_HF_MODEL_DIR)"]
fn tier2_environment_variables_reference_smoke() {
    panic!(
        "spacy-llm live_backends tests require `--features rest` (with SPACY_LLM_API_KEY and optional \
         SPACY_LLM_REST_MODEL / SPACY_LLM_REST_ENDPOINT) or `--features hf` (with SPACY_LLM_HF_MODEL_DIR); \
         re-run with `--features rest` or `--features hf`"
    );
}
