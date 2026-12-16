//! Community hardware end-to-end neural pipeline parity suite (`DQ-173`).
//!
//! Run on an NVIDIA CUDA machine with:
//! ```text
//! cargo test --release -p spacy-resf-ml --features cuda --test parity_accel_pipeline -- --ignored --nocapture
//! ```
//!
//! Run on an Apple Silicon macOS machine with:
//! ```text
//! cargo test --release -p spacy-resf-ml --features apple-accelerate --test parity_accel_pipeline -- --ignored --nocapture
//! ```
//!
//! Optionally set `SPACY_MODEL_DIR=/path/to/en_core_web_sm` to also cross-check a real spaCy model.

use std::sync::Arc;
use std::time::Instant;

use spacy_core::lookups::LookupValue;
use spacy_infra::config::Config;
use spacy_ml::{
    DependencyParser, EntityLinker, EntityRecognizer, LoadOptions, Tagger, Tok2Vec, TrainablePipe,
    connect_tok2vec_listeners, from_config, load_with_options, set_pipeline_ops,
};
use spacy_rules::kb::InMemoryLookupKB;
use spacy_rules::pipeline::Lemmatizer;
use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
use spacy_tensor::{CpuOps, Ops, require_gpu};

// DD:DQ-173 — Community hardware end-to-end neural pipeline parity suite for CUDA and Apple Accelerate.

fn build_synthetic_six_stage_plus_linker_pipeline() -> spacy_language::Language {
    let cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner", "entity_linker"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = null
width = 16
depth = 2
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16

[components.parser]
factory = "parser"

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true
nO = null

[components.parser.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16

[components.attribute_ruler]
factory = "attribute_ruler"

[components.lemmatizer]
factory = "lemmatizer"
mode = "lookup"

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true
nO = null

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16

[components.entity_linker]
factory = "entity_linker"
entity_vector_length = 4

[components.entity_linker.model]
@architectures = "spacy.EntityLinker.v2"
nO = 4

[components.entity_linker.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
"#,
    )
    .unwrap();

    let mut nlp = from_config(&cfg).unwrap();
    nlp.get_pipe_mut("tok2vec")
        .unwrap()
        .as_any_mut()
        .downcast_mut::<Tok2Vec>()
        .unwrap()
        .initialize(501)
        .unwrap();
    {
        let tagger = nlp
            .get_pipe_mut("tagger")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Tagger>()
            .unwrap();
        tagger.add_label("NNP").unwrap();
        tagger.add_label("VBZ").unwrap();
        tagger.add_label("NNS").unwrap();
        tagger.initialize(502).unwrap();
    }
    {
        let parser = nlp
            .get_pipe_mut("parser")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<DependencyParser>()
            .unwrap();
        parser.initialize_labels(&["nsubj", "dobj"]).unwrap();
        parser.initialize(503).unwrap();
    }
    {
        let lem = nlp
            .get_pipe_mut("lemmatizer")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Lemmatizer>()
            .unwrap();
        let tbl = lem.lookups_mut().add_table("lemma_lookup").unwrap();
        tbl.set("Apple", LookupValue::String(String::from("apple")));
        tbl.set("ships", LookupValue::String(String::from("ship")));
    }
    {
        let ner = nlp
            .get_pipe_mut("ner")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<EntityRecognizer>()
            .unwrap();
        ner.initialize_labels(&["ORG", "GPE"]).unwrap();
        ner.initialize(504).unwrap();
    }
    {
        let mut kb = InMemoryLookupKB::new(Arc::clone(nlp.vocab()), 4).unwrap();
        kb.add_entity("Q312", 100.0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        kb.add_entity("Q89", 50.0, &[0.0, 1.0, 0.0, 0.0]).unwrap();
        kb.add_alias("Apple", &["Q312", "Q89"], &[0.8, 0.2])
            .unwrap();
        let linker = nlp
            .get_pipe_mut("entity_linker")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<EntityLinker>()
            .unwrap();
        linker.set_kb(Box::new(kb)).unwrap();
        linker.initialize(505).unwrap();
    }
    connect_tok2vec_listeners(&mut nlp).unwrap();
    nlp
}

fn assert_docs_parity(
    label: &str,
    cpu_doc: &spacy_core::tokens::doc::Doc,
    accel_doc: &spacy_core::tokens::doc::Doc,
) {
    let rep = compare_f32_slices(
        accel_doc.tensor().as_slice().unwrap(),
        cpu_doc.tensor().as_slice().unwrap(),
        FloatTolerance::default(),
    )
    .unwrap();
    println!(
        "[parity_accel_pipeline] {label}: max_abs={:.3e}, max_rel={:.3e}",
        rep.max_abs_diff, rep.max_rel_diff
    );
    assert!(rep.passed, "{label} tensor parity failed: {rep:?}");

    let cpu_tags: Vec<u64> = cpu_doc.iter().map(|t| t.tag()).collect();
    let accel_tags: Vec<u64> = accel_doc.iter().map(|t| t.tag()).collect();
    let cpu_heads: Vec<usize> = cpu_doc.iter().map(|t| t.head().i()).collect();
    let accel_heads: Vec<usize> = accel_doc.iter().map(|t| t.head().i()).collect();
    let cpu_deps: Vec<u64> = cpu_doc.iter().map(|t| t.dep()).collect();
    let accel_deps: Vec<u64> = accel_doc.iter().map(|t| t.dep()).collect();
    let cpu_ents: Vec<(usize, usize, u64)> = cpu_doc
        .ents()
        .iter()
        .map(|s| (s.start(), s.end(), s.label()))
        .collect();
    let accel_ents: Vec<(usize, usize, u64)> = accel_doc
        .ents()
        .iter()
        .map(|s| (s.start(), s.end(), s.label()))
        .collect();
    let cpu_kb: Vec<u64> = cpu_doc.iter().map(|t| t.ent_kb_id()).collect();
    let accel_kb: Vec<u64> = accel_doc.iter().map(|t| t.ent_kb_id()).collect();

    assert_eq!(cpu_tags, accel_tags, "{label} TAG mismatch");
    assert_eq!(cpu_heads, accel_heads, "{label} HEAD mismatch");
    assert_eq!(cpu_deps, accel_deps, "{label} DEP mismatch");
    assert_eq!(cpu_ents, accel_ents, "{label} ENT mismatch");
    assert_eq!(cpu_kb, accel_kb, "{label} ENT_KB_ID mismatch");
}

#[test]
#[ignore = "requires hardware accelerator (CUDA or Apple Accelerate)"]
fn parity_accel_synthetic_six_stage_and_entity_linker() {
    let accel_ops: Arc<dyn Ops> =
        require_gpu(0).expect("hardware accelerator required for parity_accel_pipeline");
    assert!(accel_ops.is_accelerated());
    let det_ops: Arc<dyn Ops> = Arc::new(CpuOps::deterministic());

    let mut nlp = build_synthetic_six_stage_plus_linker_pipeline();
    let dir = std::env::temp_dir().join(format!(
        "spacy_ml4_parity_accel_pipeline_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    nlp.to_disk(&dir, &[]).unwrap();

    // 1. CPU reference via set_pipeline_ops.
    assert_eq!(set_pipeline_ops(&mut nlp, Arc::clone(&det_ops)), 5);
    let cpu_doc = nlp.call("Apple ships hardware").unwrap();

    // 2. Accelerated run via set_pipeline_ops.
    assert_eq!(set_pipeline_ops(&mut nlp, Arc::clone(&accel_ops)), 5);
    let t0 = Instant::now();
    let accel_set_doc = nlp.call("Apple ships hardware").unwrap();
    println!(
        "[parity_accel_pipeline] set_pipeline_ops ({:?}) elapsed={:?}",
        accel_ops.backend_kind(),
        t0.elapsed()
    );
    assert_docs_parity("synthetic/set_pipeline_ops", &cpu_doc, &accel_set_doc);

    // 3. Accelerated run via LoadOptions::ops.
    let loaded = load_with_options(
        &dir,
        LoadOptions {
            ops: Some(Arc::clone(&accel_ops)),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let t0 = Instant::now();
    let accel_load_doc = loaded.call("Apple ships hardware").unwrap();
    println!(
        "[parity_accel_pipeline] LoadOptions::ops ({:?}) elapsed={:?}",
        accel_ops.backend_kind(),
        t0.elapsed()
    );
    assert_docs_parity("synthetic/LoadOptions::ops", &cpu_doc, &accel_load_doc);

    let _ = std::fs::remove_dir_all(&dir);
}

// DD:DQ-353 — Reject unset SPACY_MODEL_DIR explicitly instead of silently passing when ignored test runs.
#[test]
#[ignore = "requires hardware accelerator and SPACY_MODEL_DIR pointing to en_core_web_sm"]
fn parity_accel_real_en_core_web_sm_from_env() {
    let model_dir = std::env::var("SPACY_MODEL_DIR").expect(
        "set SPACY_MODEL_DIR=/path/to/en_core_web_sm to run parity_accel_real_en_core_web_sm_from_env; \
         example: SPACY_MODEL_DIR=/path/to/en_core_web_sm cargo test --release -p spacy-resf-ml --features cuda \
         --test parity_accel_pipeline parity_accel_real_en_core_web_sm_from_env -- --ignored --nocapture",
    );
    let accel_ops: Arc<dyn Ops> =
        require_gpu(0).expect("hardware accelerator required for real model parity");
    let cpu_nlp = load_with_options(
        &model_dir,
        LoadOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..LoadOptions::default()
        },
    )
    .expect("failed to load model on CpuOps::deterministic()");
    let accel_nlp = load_with_options(
        &model_dir,
        LoadOptions {
            ops: Some(Arc::clone(&accel_ops)),
            ..LoadOptions::default()
        },
    )
    .expect("failed to load model on accelerated Ops");

    let sentences = [
        "Apple is looking at buying U.K. startup for $1 billion.",
        "Autonomous cars shift insurance liability toward manufacturers.",
    ];
    for (i, text) in sentences.iter().enumerate() {
        let cpu_doc = cpu_nlp.call(text).unwrap();
        let t0 = Instant::now();
        let accel_doc = accel_nlp.call(text).unwrap();
        println!(
            "[parity_accel_pipeline] en_core_web_sm[{i}] ({:?}) elapsed={:?}",
            accel_ops.backend_kind(),
            t0.elapsed()
        );
        assert_docs_parity(&format!("en_core_web_sm[{i}]"), &cpu_doc, &accel_doc);
    }
}
