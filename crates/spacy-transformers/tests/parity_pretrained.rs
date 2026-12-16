//! Tier-2 optional real pretrained checkpoint & Python `transformers`/`spacy-transformers`
//! golden cross-parity verification harness (`DQ-313`).
//!
//! All tests in this file are marked `#[ignore]` so offline CI never accesses the network or
//! requires external model weights, while always compiling cleanly under
//! `cargo test --no-run` and `cargo clippy --workspace --all-targets -- -D warnings`.

// DD:DQ-313 — Provide always-compiling Tier-2 #[ignore] pretrained checkpoint and Python golden cross-parity tests controlled by SPACY_TRF_* environment variables.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use serde::Deserialize;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::serde::json_loads;
use spacy_language::pipeline::Pipe;
use spacy_tensor::parity::{FloatTolerance, allclose_f32};
use spacy_transformers::{
    CuratedTransformer, EncoderLoader, HFTextClassificationPipe, HFTokenClassificationPipe,
    SpanGetter, SubwordTokenizer, Transformer, TrfDevice, TrfDocExt,
};

fn require_env_dir(var: &str) -> PathBuf {
    let raw = env::var(var).unwrap_or_else(|_| {
        panic!("set environment variable {var} to a local Hugging Face safetensors directory")
    });
    let path = PathBuf::from(raw);
    assert!(
        path.is_dir(),
        "{var} path '{}' does not exist or is not a directory",
        path.display()
    );
    path
}

#[test]
#[ignore = "requires local pretrained encoder checkpoint via SPACY_TRF_ENCODER_DIR"]
fn tier2_pretrained_encoder_transformer_and_curated_parity() {
    let dir = require_env_dir("SPACY_TRF_ENCODER_DIR");
    let backbone = EncoderLoader::from_local_dir(&dir, TrfDevice::Cpu).unwrap();
    let tokenizer = SubwordTokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let vocab = Arc::new(Vocab::new());

    // Transformer inference + alignment + serialization roundtrip
    let trf = Transformer::new(
        Arc::clone(&vocab),
        tokenizer.clone(),
        backbone.clone(),
        SpanGetter::strided(128, 96).unwrap(),
        "transformer",
    )
    .unwrap();
    let mut doc = Doc::from_words(
        Arc::clone(&vocab),
        &["Sarah", "lives", "in", "London", "."],
        None,
    )
    .unwrap();
    trf.call(&mut doc).unwrap();
    let td = doc.trf_data().unwrap().expect("expected doc._.trf_data");
    assert_eq!(td.align.lengths.len(), doc.len());
    let lhs = td
        .model_output
        .last_hidden_state
        .as_ref()
        .expect("expected last_hidden_state");
    assert_eq!(lhs.shape()[2], backbone.hidden_size());

    let bytes = trf.to_bytes(&[]).unwrap();
    let mut trf_reloaded = Transformer::new(
        Arc::clone(&vocab),
        tokenizer.clone(),
        backbone.clone(),
        SpanGetter::strided(128, 96).unwrap(),
        "transformer",
    )
    .unwrap();
    trf_reloaded.from_bytes(&bytes, &[]).unwrap();
    let mut doc2 = Doc::from_words(
        Arc::clone(&vocab),
        &["Sarah", "lives", "in", "London", "."],
        None,
    )
    .unwrap();
    trf_reloaded.call(&mut doc2).unwrap();
    assert_eq!(doc.trf_data().unwrap(), doc2.trf_data().unwrap());

    // CuratedTransformer inference + all_layer_outputs
    let ctrf = CuratedTransformer::new(Arc::clone(&vocab), tokenizer, backbone, "curated_trf")
        .unwrap()
        .with_all_layer_outputs(true);
    let mut doc3 = Doc::from_words(
        Arc::clone(&vocab),
        &["Sarah", "lives", "in", "London", "."],
        None,
    )
    .unwrap();
    ctrf.call(&mut doc3).unwrap();
    let td3 = doc3.trf_data().unwrap().expect("expected curated trf_data");
    assert!(!td3.model_output.hidden_states.is_empty());
}

#[test]
#[ignore = "requires local pretrained SequenceClassification checkpoint via SPACY_TRF_TEXT_MODEL_DIR"]
fn tier2_pretrained_sequence_classification_hf_text_pipe() {
    let dir = require_env_dir("SPACY_TRF_TEXT_MODEL_DIR");
    let vocab = Arc::new(Vocab::new());
    let pipe = HFTextClassificationPipe::from_local_dir(
        Arc::clone(&vocab),
        &dir,
        "hf_text_pipe",
        TrfDevice::Cpu,
    )
    .unwrap();
    let mut doc = Doc::from_words(Arc::clone(&vocab), &["This", "is", "great", "!"], None).unwrap();
    pipe.call(&mut doc).unwrap();
    assert_eq!(doc.cats().len(), pipe.labels().len());
    assert!(doc.cats().values().all(|v| v.is_finite()));

    let bytes = pipe.to_bytes(&[]).unwrap();
    let mut reloaded = pipe.clone();
    reloaded.from_bytes(&bytes, &[]).unwrap();
    assert_eq!(
        pipe.predict_text("This is great !").unwrap(),
        reloaded.predict_text("This is great !").unwrap()
    );
}

#[test]
#[ignore = "requires local pretrained TokenClassification checkpoint via SPACY_TRF_TOKEN_MODEL_DIR"]
fn tier2_pretrained_token_classification_hf_token_pipe() {
    let dir = require_env_dir("SPACY_TRF_TOKEN_MODEL_DIR");
    let vocab = Arc::new(Vocab::new());
    let pipe = HFTokenClassificationPipe::from_local_dir(
        Arc::clone(&vocab),
        &dir,
        "hf_token_pipe",
        TrfDevice::Cpu,
    )
    .unwrap();
    let mut doc = Doc::from_words(
        Arc::clone(&vocab),
        &[
            "My", "name", "is", "Sarah", "and", "I", "live", "in", "London",
        ],
        None,
    )
    .unwrap();
    pipe.call(&mut doc).unwrap();

    let bytes = pipe.to_bytes(&[]).unwrap();
    let mut reloaded = pipe.clone();
    reloaded.from_bytes(&bytes, &[]).unwrap();
    assert_eq!(
        pipe.predict_doc(&doc).unwrap(),
        reloaded.predict_doc(&doc).unwrap()
    );
}

#[derive(Debug, Deserialize)]
struct PythonGoldenSpec {
    text: String,
    #[serde(default)]
    atol: Option<f32>,
    #[serde(default)]
    rtol: Option<f32>,
    #[serde(default)]
    encoder_dir: Option<String>,
    #[serde(default)]
    expected_cls_slice: Option<Vec<f32>>,
    #[serde(default)]
    text_model_dir: Option<String>,
    #[serde(default)]
    expected_cats: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    token_model_dir: Option<String>,
    #[serde(default)]
    expected_ents: Option<Vec<(usize, usize, String)>>,
}

#[test]
#[ignore = "requires Python transformers/spacy-transformers golden JSON via SPACY_TRF_PYTHON_GOLDEN"]
fn tier2_python_golden_json_numerical_and_annotation_parity() {
    let golden_path = env::var("SPACY_TRF_PYTHON_GOLDEN")
        .expect("set SPACY_TRF_PYTHON_GOLDEN to a Python reference golden JSON file");
    let raw = fs::read_to_string(&golden_path).unwrap();
    let spec: PythonGoldenSpec = json_loads(&raw).unwrap();
    let tol = FloatTolerance::new(spec.atol.unwrap_or(1e-3), spec.rtol.unwrap_or(1e-2)).unwrap();
    let vocab = Arc::new(Vocab::new());
    let words: Vec<&str> = spec.text.split_whitespace().collect();

    if let (Some(enc_dir), Some(expected_cls)) = (&spec.encoder_dir, &spec.expected_cls_slice) {
        let backbone = EncoderLoader::from_local_dir(enc_dir, TrfDevice::Cpu).unwrap();
        let tokenizer =
            SubwordTokenizer::from_file(PathBuf::from(enc_dir).join("tokenizer.json")).unwrap();
        let trf = Transformer::new(
            Arc::clone(&vocab),
            tokenizer,
            backbone,
            SpanGetter::DocSpans,
            "transformer",
        )
        .unwrap();
        let mut doc = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        trf.call(&mut doc).unwrap();
        let td = doc.trf_data().unwrap().unwrap();
        let lhs = td.model_output.last_hidden_state.as_ref().unwrap();
        let actual_cls = &lhs.as_slice().unwrap()[..expected_cls.len()];
        assert!(allclose_f32(actual_cls, expected_cls, tol).unwrap());
    }

    if let (Some(text_dir), Some(expected_cats)) = (&spec.text_model_dir, &spec.expected_cats) {
        let pipe = HFTextClassificationPipe::from_local_dir(
            Arc::clone(&vocab),
            text_dir,
            "hf_text_pipe",
            TrfDevice::Cpu,
        )
        .unwrap();
        let actual = pipe.predict_text(&spec.text).unwrap();
        assert_eq!(actual.len(), expected_cats.len());
        let mut act_vec = Vec::with_capacity(expected_cats.len());
        let mut exp_vec = Vec::with_capacity(expected_cats.len());
        for (label, &exp_score) in expected_cats {
            let act_score = *actual
                .get(label)
                .unwrap_or_else(|| panic!("missing predicted label '{label}'"));
            act_vec.push(act_score as f32);
            exp_vec.push(exp_score);
        }
        assert!(allclose_f32(&act_vec, &exp_vec, tol).unwrap());
    }

    if let (Some(tok_dir), Some(expected_ents)) = (&spec.token_model_dir, &spec.expected_ents) {
        let pipe = HFTokenClassificationPipe::from_local_dir(
            Arc::clone(&vocab),
            tok_dir,
            "hf_token_pipe",
            TrfDevice::Cpu,
        )
        .unwrap();
        let mut doc = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        pipe.call(&mut doc).unwrap();
        let actual_ents: Vec<(usize, usize, String)> = doc
            .ents()
            .into_iter()
            .map(|e| (e.start(), e.end(), e.label_().unwrap().to_string()))
            .collect();
        assert_eq!(&actual_ents, expected_ents);
    }
}

#[cfg(feature = "hub")]
#[test]
#[ignore = "requires network access and SPACY_TRF_HUB_REPO (e.g. hf-internal-testing/tiny-random-BertModel)"]
fn tier2_hub_remote_smoke_load() {
    let repo_id = env::var("SPACY_TRF_HUB_REPO")
        .expect("set SPACY_TRF_HUB_REPO to a Hugging Face Hub repository ID");
    let revision = env::var("SPACY_TRF_HUB_REVISION").ok();
    let backbone =
        EncoderLoader::from_hf_hub(&repo_id, revision.as_deref(), TrfDevice::Cpu).unwrap();
    assert!(backbone.hidden_size() > 0);
}
