//! Three-axis offline verification suite for `training-3` (`DQ-202`~`DQ-214`).
//!
//! - Axis 1: `[initialize]` 6-stage & error paths, `@callbacks`, `ConsoleLogger`/`NoopLogger`,
//!   `PretrainCharacters`/`PretrainVectors` central finite-difference gradcheck + Python/NumPy
//!   golden parity, and offline Python (`numpy + msgpack + zlib`) wire schema audit.
//! - Axis 2: `train` control flow (`accumulate_gradient > 1`, scheduled `dropout`,
//!   `frozen_components` bit-exact invariance, `annotating_components`, `use_averages` EMA scope
//!   and error rollback, `patience` early stopping, `max_epochs`/`max_steps`, `before_update`,
//!   `before_to_disk`, `output_path: None`, `nlp.disabled()` restoration, and determinism).
//! - Axis 3: `PlainTextCorpus` -> `pretrain` (`PretrainCharacters` & `PretrainVectors`) ->
//!   `resume_path` -> `init_tok2vec` -> `init_nlp` -> `train` (shared `tok2vec` + `tagger` + `ner`) ->
//!   `evaluate` -> `spacy_ml::load` reload parity.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use spacy_core::lookups::LookupValue;
use spacy_core::tokens::doc::SetEntsDefault;
use spacy_core::tokens::serialize::DocBin;
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::SpacyError;
use spacy_infra::serde::write_json;
use spacy_language::language::{Language, LanguageCallback};
use spacy_ml::pipeline::{EntityLinker, Tok2Vec, TrainablePipe};
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_ml::{blank, load};
use spacy_rules::kb::{InMemoryLookupKB, KnowledgeBase};
use spacy_rules::pipeline::Lemmatizer;
use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
use spacy_tensor::{CpuOps, Floats2d};
use spacy_training::{
    BeforeUpdateCallback, ConsoleLogger, ConsoleLoggerOptions, Example, InitNlpOptions,
    LanguageTrainingExt, NoopLogger, PretrainCharacters, PretrainObjective, PretrainOptions,
    PretrainVectorLoss, PretrainVectors, ScoreValue, TrainOptions, TrainingLogger,
    TrainingStepInfo, builtin_training_registry_hub, init_nlp, init_nlp_with_options,
    parse_resume_epoch, pretrain, pretrain_with_options, train, train_from_config,
    train_with_options, with_pipeline_averages,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spacy_training3_{label}_{}_{id}",
        std::process::id()
    ));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Clone, Default)]
struct SharedWriter(Arc<Mutex<Vec<u8>>>);

impl SharedWriter {
    fn contents(&self) -> String {
        let guard = self.0.lock().unwrap();
        String::from_utf8(guard.clone()).unwrap()
    }
}

impl Write for SharedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self.0.lock().unwrap();
        guard.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

type TagNerSample<'a> = (&'a [&'a str], &'a [&'a str], &'a [(usize, usize, &'a str)]);

fn write_tag_ner_docbin(path: &Path, nlp: &Language) {
    let samples: &[TagNerSample<'_>] = &[
        (
            &["Alice", "visits", "Berlin"],
            &["NNP", "VBZ", "NNP"],
            &[(0, 1, "PER"), (2, 3, "LOC")],
        ),
        (
            &["Bob", "builds", "Paris"],
            &["NNP", "VBZ", "NNP"],
            &[(0, 1, "PER"), (2, 3, "LOC")],
        ),
        (
            &["Carol", "sees", "Tokyo"],
            &["NNP", "VBZ", "NNP"],
            &[(0, 1, "PER"), (2, 3, "LOC")],
        ),
        (
            &["Dave", "likes", "London"],
            &["NNP", "VBZ", "NNP"],
            &[(0, 1, "PER"), (2, 3, "LOC")],
        ),
        (&["dogs", "run", "fast"], &["NNS", "VBP", "RB"], &[]),
        (&["cats", "jump", "high"], &["NNS", "VBP", "RB"], &[]),
    ];

    let mut bin = DocBin::new();
    for (words, tags, ents) in samples {
        let spaces: Vec<bool> = (0..words.len()).map(|i| i + 1 < words.len()).collect();
        let mut doc =
            spacy_core::tokens::doc::Doc::from_words(Arc::clone(nlp.vocab()), words, Some(&spaces))
                .unwrap();
        for (i, &tag) in tags.iter().enumerate() {
            doc.token_mut(i).unwrap().set_tag_str(tag).unwrap();
            doc.token_mut(i)
                .unwrap()
                .set_sent_start(Some(i == 0))
                .unwrap();
        }
        let mut recs = Vec::new();
        for &(s, e, lbl) in *ents {
            let lbl_id = nlp.vocab().strings().add(lbl).unwrap();
            recs.push(SpanRecord::with_label(s, e, lbl_id));
        }
        doc.set_ents(&recs, SetEntsDefault::Outside).unwrap();
        bin.add(&doc).unwrap();
    }
    bin.to_disk(path).unwrap();
}

fn build_shared_t2v_tagger_ner_config(
    train_path: &Path,
    dev_path: &Path,
    init_tok2vec_path: Option<&Path>,
    max_epochs: usize,
    eval_frequency: usize,
) -> Config {
    let init_t2v_val = match init_tok2vec_path {
        Some(p) => format!("\"{}\"", p.display()),
        None => String::from("null"),
    };
    let raw = format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null
init_tok2vec = {init_t2v}

[system]
seed = 42
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger", "ner"]
disabled = []
batch_size = 16

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = ${{components.tok2vec.model.width}}
upstream = "*"

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = ${{components.tok2vec.model.width}}
upstream = "*"

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${{paths.train}}

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${{paths.dev}}

[training]
seed = ${{system.seed}}
gpu_allocator = ${{system.gpu_allocator}}
dropout = 0.0
accumulate_gradient = 1
patience = 0
max_epochs = {max_epochs}
max_steps = 0
eval_frequency = {eval_frequency}
frozen_components = []
annotating_components = []
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
tag_acc = 0.5
ents_f = 0.5

[training.logger]
@loggers = "spacy.ConsoleLogger.v2"
progress_bar = false
console_output = false
output_file = null

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 6

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.03
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
L2 = 0.0
L2_is_weight_decay = true
grad_clip = 1.0
use_averages = true

[initialize]
vectors = ${{paths.vectors}}
init_tok2vec = ${{paths.init_tok2vec}}
vocab_data = null
lookups = null
tokenizer = {{}}
before_init = null
after_init = null

[initialize.components]
"#,
        train = train_path.display(),
        dev = dev_path.display(),
        init_t2v = init_t2v_val,
    );
    Config::from_str(&raw).unwrap()
}

fn write_vectors_model(dir: &Path) -> PathBuf {
    let model_dir = dir.join("vec_model");
    let nlp = blank("en").unwrap();
    nlp.vocab()
        .set_vector_str("Alice", &[1.0, 0.0, 0.0, 0.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("Bob", &[0.0, 1.0, 0.0, 0.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("Berlin", &[0.0, 0.0, 1.0, 0.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("Paris", &[0.0, 0.0, 0.0, 1.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("visits", &[0.5, 0.5, 0.0, 0.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("builds", &[0.0, 0.5, 0.5, 0.0])
        .unwrap();
    nlp.to_disk(&model_dir, &[]).unwrap();
    model_dir
}

// =============================================================================
// Axis 1: [initialize] 6-stage & errors, loggers, gradcheck + parity, wire audit
// =============================================================================

#[test]
fn axis1_initialize_6_stages_and_error_paths() {
    let dir = temp_dir("axis1_init");
    let base_nlp = blank("en").unwrap();
    let train_spacy = dir.join("train.spacy");
    write_tag_ner_docbin(&train_spacy, &base_nlp);

    // 1. Vectors model directory.
    let vec_dir = write_vectors_model(&dir);

    // 2. vocab_data JSONL with settings header + lexeme overrides.
    let vocab_jsonl = dir.join("vocab.jsonl");
    fs::write(
        &vocab_jsonl,
        "{\"settings\": {\"lang\": \"en\"}}\n\
         {\"orth\": \"Alice\", \"prob\": -3.5, \"is_stop\": true, \"rank\": 7}\n\
         {\"orth\": \"Berlin\", \"prob\": -4.25, \"is_stop\": false}\n",
    )
    .unwrap();

    // 3. Lookups directory for vocab and Lemmatizer.
    let lookups_dir = dir.join("lookups");
    fs::create_dir_all(&lookups_dir).unwrap();
    let mut lemma_map = BTreeMap::new();
    lemma_map.insert(
        String::from("visits"),
        LookupValue::String(String::from("visit")),
    );
    write_json(
        lookups_dir.join("en_lemma_lookup.json"),
        &LookupValue::Map(lemma_map),
    )
    .unwrap();

    // 4. Pre-built EntityLinker KB directory.
    let kb_dir = dir.join("kb");
    let mut kb = InMemoryLookupKB::new(Arc::clone(base_nlp.vocab()), 4).unwrap();
    kb.add_entity("Q1", 100.0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    kb.add_alias("Alice", &["Q1"], &[1.0]).unwrap();
    kb.to_disk(&kb_dir, &[]).unwrap();

    // 5. Sourced model directory with pre-trained tagger component.
    let source_dir = dir.join("source_model");
    let mut src_nlp = blank("en").unwrap();
    src_nlp
        .add_pipe("sentencizer", spacy_language::AddPipeOptions::default())
        .unwrap();
    src_nlp.to_disk(&source_dir, &[]).unwrap();

    // 6. Labels JSON file for spacy.read_labels.v1.
    let labels_json = dir.join("labels.json");
    let mut label_table: BTreeMap<String, Vec<String>> = BTreeMap::new();
    label_table.insert(
        String::from("tagger"),
        vec![
            String::from("NNP"),
            String::from("VBZ"),
            String::from("EXTRA_TAG"),
        ],
    );
    write_json(&labels_json, &label_table).unwrap();

    // 7. Pretrained Tok2Vec weights file matching width=16.
    let mut t2v_cfg = build_shared_t2v_tagger_ner_config(&train_spacy, &train_spacy, None, 1, 1);
    let init_for_weights = init_nlp(&t2v_cfg).unwrap();
    let t2v_weights_path = dir.join("pretrained_t2v.bin");
    let t2v_pipe = init_for_weights.get_pipe_as::<Tok2Vec>("tok2vec").unwrap();
    let saved_t2v_bytes = t2v_pipe.model().to_bytes().unwrap();
    fs::write(&t2v_weights_path, &saved_t2v_bytes).unwrap();

    // Register custom before_init & after_init callbacks to verify exact stage ordering.
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let ev1 = Arc::clone(&events);
    let ev2 = Arc::clone(&events);
    let mut hub = builtin_training_registry_hub().unwrap();
    hub.register("callbacks", "test.before_init.v1", move |_sec| {
        let log = Arc::clone(&ev1);
        Ok(Box::new(LanguageCallback::new(move |nlp| {
            log.lock().unwrap().push(String::from("before_init"));
            Ok(nlp)
        })))
    })
    .unwrap();
    hub.register("callbacks", "test.after_init.v1", move |_sec| {
        let log = Arc::clone(&ev2);
        Ok(Box::new(LanguageCallback::new(move |nlp| {
            log.lock().unwrap().push(String::from("after_init"));
            Ok(nlp)
        })))
    })
    .unwrap();

    let full_cfg_str = format!(
        r#"
[system]
seed = 17

[nlp]
lang = "en"
pipeline = ["sentencizer", "tok2vec", "tagger", "lemmatizer", "entity_linker"]
disabled = []

[components]

[components.sentencizer]
source = "{source}"

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.lemmatizer]
factory = "lemmatizer"
mode = "lookup"

[components.entity_linker]
factory = "entity_linker"
incl_context = false

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = "{train}"

[training]
seed = ${{system.seed}}
train_corpus = "corpora.train"
frozen_components = ["sentencizer"]

[initialize]
vectors = "{vecs}"
vocab_data = "{vocab_data}"
lookups = "{lookups}"
init_tok2vec = "{t2v_weights}"
tokenizer = {{}}

[initialize.before_init]
@callbacks = "test.before_init.v1"

[initialize.after_init]
@callbacks = "test.after_init.v1"

[initialize.components]

[initialize.components.tagger]

[initialize.components.tagger.init_labels]
@readers = "spacy.read_labels.v1"
path = "{labels}"
require = true

[initialize.components.lemmatizer]
lookups = "{lookups}"

[initialize.components.entity_linker]

[initialize.components.entity_linker.kb]
@misc = "spacy.KBFromFile.v1"
kb_path = "{kb}"
"#,
        source = source_dir.display(),
        train = train_spacy.display(),
        vecs = vec_dir.display(),
        vocab_data = vocab_jsonl.display(),
        lookups = lookups_dir.display(),
        t2v_weights = t2v_weights_path.display(),
        labels = labels_json.display(),
        kb = kb_dir.display(),
    );
    let full_cfg = Config::from_str(&full_cfg_str).unwrap();
    let nlp = init_nlp_with_options(
        &full_cfg,
        InitNlpOptions {
            registry_hub: Some(&hub),
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();

    // Verify callbacks executed in exact order.
    assert_eq!(
        *events.lock().unwrap(),
        vec![String::from("before_init"), String::from("after_init")]
    );
    // Verify vocab_data + vectors + lookups loaded.
    let alice_lex = nlp.vocab().get_str("Alice").unwrap();
    assert!((alice_lex.prob() - (-3.5)).abs() < 1e-5);
    assert!(alice_lex.is_stop());
    assert_eq!(
        nlp.vocab().get_vector_str("Alice").unwrap(),
        vec![1.0, 0.0, 0.0, 0.0]
    );
    assert!(
        nlp.vocab()
            .with_lookups(|l| l.has_table("lemma_lookup"))
            .unwrap()
    );

    // Verify component init_labels, Lemmatizer lookups, EntityLinker KB, and init_tok2vec exact bytes.
    let tagger_labels = nlp.get_pipe("tagger").unwrap().labels();
    assert!(tagger_labels.contains(&String::from("EXTRA_TAG")));
    let lem = nlp.get_pipe_as::<Lemmatizer>("lemmatizer").unwrap();
    assert!(lem.lookups().has_table("lemma_lookup"));
    let linker = nlp.get_pipe_as::<EntityLinker>("entity_linker").unwrap();
    assert!(linker.kb().is_some());
    let kb_mem = linker
        .kb()
        .unwrap()
        .as_any()
        .downcast_ref::<InMemoryLookupKB>()
        .unwrap();
    assert_eq!(kb_mem.get_size_entities(), 1);
    let loaded_t2v_bytes = nlp
        .get_pipe_as::<Tok2Vec>("tok2vec")
        .unwrap()
        .model()
        .to_bytes()
        .unwrap();
    assert_eq!(loaded_t2v_bytes, saved_t2v_bytes);

    // Component-level [initialize.components.tok2vec] init_tok2vec also works.
    let mut comp_t2v_cfg = t2v_cfg.clone();
    if let Some(ConfigValue::Section(init_s)) = comp_t2v_cfg.root_mut().get_mut("initialize") {
        let mut comp_sec = spacy_infra::config::ConfigSection::new();
        let mut t2v_init = spacy_infra::config::ConfigSection::new();
        t2v_init.insert(
            "init_tok2vec",
            ConfigValue::String(t2v_weights_path.to_string_lossy().to_string()),
        );
        comp_sec.insert("tok2vec", ConfigValue::Section(t2v_init));
        init_s.insert("components", ConfigValue::Section(comp_sec));
    }
    let nlp_comp_t2v = init_nlp(&comp_t2v_cfg).unwrap();
    assert_eq!(
        nlp_comp_t2v
            .get_pipe_as::<Tok2Vec>("tok2vec")
            .unwrap()
            .model()
            .to_bytes()
            .unwrap(),
        saved_t2v_bytes
    );

    // Strict error paths:
    // (a) Missing vectors -> E884.
    let mut overrides = BTreeMap::new();
    overrides.insert(
        String::from("paths.vectors"),
        ConfigValue::String(dir.join("missing_vectors").to_string_lossy().to_string()),
    );
    let err = init_nlp_with_options(
        &t2v_cfg,
        InitNlpOptions {
            config_overrides: overrides,
            ..InitNlpOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), Some("E884"));

    // (b) Missing init_tok2vec -> Io.
    let mut overrides = BTreeMap::new();
    overrides.insert(
        String::from("paths.init_tok2vec"),
        ConfigValue::String(dir.join("missing_t2v.bin").to_string_lossy().to_string()),
    );
    let err = init_nlp_with_options(
        &t2v_cfg,
        InitNlpOptions {
            config_overrides: overrides,
            ..InitNlpOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, SpacyError::Io(_)));

    // (c) Corrupt init_tok2vec -> E149.
    let corrupt_path = dir.join("corrupt.bin");
    fs::write(&corrupt_path, b"not-a-valid-msgpack-model").unwrap();
    let mut overrides = BTreeMap::new();
    overrides.insert(
        String::from("paths.init_tok2vec"),
        ConfigValue::String(corrupt_path.to_string_lossy().to_string()),
    );
    let err = init_nlp_with_options(
        &t2v_cfg,
        InitNlpOptions {
            config_overrides: overrides,
            ..InitNlpOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), Some("E149"));

    // (d) Shape-mismatched init_tok2vec (width 16 loaded into width 32) -> E149.
    let mut overrides = BTreeMap::new();
    overrides.insert(
        String::from("components.tok2vec.model.width"),
        ConfigValue::Int(32),
    );
    overrides.insert(
        String::from("paths.init_tok2vec"),
        ConfigValue::String(t2v_weights_path.to_string_lossy().to_string()),
    );
    let err = init_nlp_with_options(
        &t2v_cfg,
        InitNlpOptions {
            config_overrides: overrides,
            ..InitNlpOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), Some("E149"));

    // (e) Unsupported non-empty [initialize.tokenizer] key -> Config.
    if let Some(ConfigValue::Section(init_s)) = t2v_cfg.root_mut().get_mut("initialize") {
        let mut tok_s = spacy_infra::config::ConfigSection::new();
        tok_s.insert("pkuseg_model", ConfigValue::String(String::from("default")));
        init_s.insert("tokenizer", ConfigValue::Section(tok_s));
    }
    assert!(matches!(init_nlp(&t2v_cfg), Err(SpacyError::Config(_))));

    // (f) Unregistered callback -> Registry error.
    let bad_cb_cfg = Config::from_str(
        r#"
[nlp]
lang = "xx"
pipeline = []

[initialize]

[initialize.before_init]
@callbacks = "nonexistent.callback.v1"
"#,
    )
    .unwrap();
    assert!(matches!(
        init_nlp(&bad_cb_cfg),
        Err(SpacyError::Registry(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn axis1_loggers_console_noop_and_registry() {
    let hub = builtin_training_registry_hub().unwrap();
    for version in [
        "spacy.ConsoleLogger.v1",
        "spacy.ConsoleLogger.v2",
        "spacy.ConsoleLogger.v3",
    ] {
        let cfg = Config::from_str(&format!("[logger]\n@loggers = \"{version}\"\n")).unwrap();
        let resolved = cfg.resolve(&hub).unwrap();
        let factory = resolved
            .get_object_as::<spacy_training::LoggerFactory>("logger")
            .unwrap();
        let _logger = factory.build().unwrap();
    }

    // Invalid v3 progress_bar -> E1048.
    let bad_v3 = Config::from_str(
        "[logger]\n@loggers = \"spacy.ConsoleLogger.v3\"\nprogress_bar = \"epoch\"\n",
    )
    .unwrap();
    assert_eq!(bad_v3.resolve(&hub).unwrap_err().code(), Some("E1048"));

    // Unregistered logger -> Registry error.
    let missing = Config::from_str("[logger]\n@loggers = \"spacy.UnknownLogger.v1\"\n").unwrap();
    assert!(matches!(
        missing.resolve(&hub),
        Err(SpacyError::Registry(_))
    ));

    // NoopLogger executes silently.
    let nlp = blank("xx").unwrap();
    let mut noop = NoopLogger::new();
    noop.setup(&nlp).unwrap();
    noop.log_step(None).unwrap();
    noop.finalize().unwrap();

    // ConsoleLogger::with_writer deterministic formatting & missing cell markers.
    let writer = SharedWriter::default();
    let mut logger =
        ConsoleLogger::with_writer(writer.clone(), ConsoleLoggerOptions::default()).unwrap();
    logger.setup(&nlp).unwrap();
    let info = TrainingStepInfo {
        epoch: 0,
        step: 0,
        losses: BTreeMap::new(),
        scores: BTreeMap::new(),
        other_scores: BTreeMap::new(),
        score: None,
        elapsed_secs: 0.01,
    };
    logger.log_step(Some(&info)).unwrap();
    logger.finalize().unwrap();
    let text = writer.contents();
    assert!(text.contains("SCORE"));
    assert!(text.contains("  -"));
}

#[test]
fn axis1_pretrain_objectives_gradcheck_and_python_numpy_parity() {
    let ops = CpuOps::deterministic();
    let nlp = blank("en").unwrap();
    nlp.vocab()
        .set_vector_str("cat", &[0.6, 0.8, 0.0, 0.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("dog", &[0.0, 0.5, 0.8660254, 0.0])
        .unwrap();
    nlp.vocab()
        .set_vector_str("runs", &[0.3, 0.4, 0.5, 0.7])
        .unwrap();

    let doc = nlp.make_doc("cat dog runs").unwrap();
    let docs = std::slice::from_ref(&doc);

    // 1. PretrainCharacters: central finite-difference gradcheck against exact CE scalar loss
    //    L_ce = -(1/N) * sum(target * log(p)) and Python/NumPy golden parity for get_characters_loss.
    let pc = PretrainCharacters::new(2, 6, 2).unwrap();
    let mut char_head = pc.build_head(nlp.vocab(), 4).unwrap();
    let x_raw = Floats2d::from_vec(
        3,
        4,
        vec![
            0.2, -0.4, 0.5, 0.1, // row 0
            -0.3, 0.6, -0.2, 0.4, // row 1
            0.7, 0.1, -0.5, -0.2, // row 2
        ],
    )
    .unwrap();
    let sample_x = ThincValue::Floats2dList(vec![x_raw.clone()]);
    let ctx = ModelContext::new(&ops, docs, true).with_seed(11);
    let mut rng = Rng::seed_from_u64(11);
    char_head
        .initialize(Some(&sample_x), None, &ctx, &mut rng)
        .unwrap();
    // Perturb MultiSoftmax W/b slightly away from zero so gradients through Maxout & LayerNorm are non-trivial.
    for path in char_head.bfs_paths() {
        if let Some(node) = char_head.node_at_path_mut(&path)
            && node.name == "multisoftmax"
        {
            let w_slice = node.get_param_mut("W").unwrap().as_f32_slice_mut().unwrap();
            for (idx, v) in w_slice.iter_mut().enumerate() {
                *v = (((idx * 37 + 13) % 29) as f32 - 14.0) * 0.02;
            }
            let b_slice = node.get_param_mut("b").unwrap().as_f32_slice_mut().unwrap();
            for (idx, v) in b_slice.iter_mut().enumerate() {
                *v = (((idx * 17 + 5) % 19) as f32 - 9.0) * 0.01;
            }
        }
    }

    let (pred_val, bp) = char_head.begin_update(sample_x.clone(), &ctx).unwrap();
    let pred = pred_val.into_floats2d().unwrap();
    let (rust_char_loss, d_pred_char) = pc.get_loss(nlp.vocab(), docs, &pred).unwrap();
    let d_x_val = bp
        .apply(
            ThincValue::Floats2d(d_pred_char.clone()),
            &mut char_head,
            &ops,
        )
        .unwrap();
    let d_x_analytic = d_x_val.into_floats2d_list().unwrap().remove(0);

    // Numerical finite-difference check w.r.t. input X on CE scalar loss.
    let target_bytes = spacy_ml::models::extract_utf8_bytes(&doc, 2).unwrap();
    let eval_char_ce = |m: &spacy_ml::thinc::model::Model, x: &Floats2d| -> f64 {
        let out = m
            .predict(ThincValue::Floats2dList(vec![x.clone()]), &ctx)
            .unwrap()
            .into_floats2d()
            .unwrap();
        let p = out.as_slice().unwrap();
        let tb = target_bytes.as_slice().unwrap();
        let n = out.nrows() as f64;
        let mut ce = 0.0_f64;
        for r in 0..out.nrows() {
            for c in 0..2 {
                let b = tb[r * 2 + c] as usize;
                let prob = f64::from(p[r * 512 + c * 256 + b]).max(1e-30);
                ce -= prob.ln();
            }
        }
        ce / n
    };

    let eps = 1e-3_f32;
    let mut max_char_grad_err = 0.0_f64;
    for idx in 0..x_raw.as_slice().unwrap().len() {
        let mut xp = x_raw.as_slice().unwrap().to_vec();
        let mut xm = xp.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let fp = eval_char_ce(&char_head, &Floats2d::from_vec(3, 4, xp).unwrap());
        let fm = eval_char_ce(&char_head, &Floats2d::from_vec(3, 4, xm).unwrap());
        let num = (fp - fm) / (2.0 * f64::from(eps));
        let ana = f64::from(d_x_analytic.as_slice().unwrap()[idx]);
        max_char_grad_err = max_char_grad_err.max((num - ana).abs());
    }
    assert!(
        max_char_grad_err < 2e-3,
        "PretrainCharacters input finite-diff max err = {max_char_grad_err}"
    );

    // 2. PretrainVectors (Cosine & L2): central finite-difference gradcheck + Python/NumPy golden parity.
    for loss_kind in [PretrainVectorLoss::L2, PretrainVectorLoss::Cosine] {
        let pv = PretrainVectors::new(2, 6, loss_kind).unwrap();
        let mut vec_head = pv.build_head(nlp.vocab(), 4).unwrap();
        let mut vrng = Rng::seed_from_u64(19);
        vec_head
            .initialize(Some(&sample_x), None, &ctx, &mut vrng)
            .unwrap();
        // Perturb zero-initialized final Linear W so gradients flow back through Maxout.
        for path in vec_head.bfs_paths() {
            if let Some(node) = vec_head.node_at_path_mut(&path)
                && node.name == "linear"
            {
                let w_slice = node.get_param_mut("W").unwrap().as_f32_slice_mut().unwrap();
                for (idx, v) in w_slice.iter_mut().enumerate() {
                    *v = (((idx * 23 + 7) % 17) as f32 - 8.0) * 0.08;
                }
            }
        }
        let (vpred_val, vbp) = vec_head.begin_update(sample_x.clone(), &ctx).unwrap();
        let vpred = vpred_val.into_floats2d().unwrap();
        let (v_loss, d_vpred) = pv.get_loss(nlp.vocab(), docs, &vpred).unwrap();
        assert!(v_loss.is_finite() && v_loss >= 0.0);
        let d_vx = vbp
            .apply(ThincValue::Floats2d(d_vpred.clone()), &mut vec_head, &ops)
            .unwrap()
            .into_floats2d_list()
            .unwrap()
            .remove(0);

        // Verify analytical input gradient against finite-difference of exact scalar objective.
        let targets: Vec<Vec<f32>> = doc
            .iter()
            .map(|t| nlp.vocab().get_vector(t.orth()).unwrap())
            .collect();
        let eval_vec_obj = |m: &spacy_ml::thinc::model::Model, x: &Floats2d| -> f64 {
            let out = m
                .predict(ThincValue::Floats2dList(vec![x.clone()]), &ctx)
                .unwrap()
                .into_floats2d()
                .unwrap();
            let s = out.as_slice().unwrap();
            let n = out.nrows() as f64;
            let mut total = 0.0_f64;
            for r in 0..out.nrows() {
                let row = &s[r * 4..(r + 1) * 4];
                let tgt = &targets[r];
                match loss_kind {
                    PretrainVectorLoss::L2 => {
                        let sq: f64 = row
                            .iter()
                            .zip(tgt.iter())
                            .map(|(&a, &b)| {
                                let d = f64::from(a) - f64::from(b);
                                0.5 * d * d
                            })
                            .sum();
                        total += sq / n;
                    }
                    PretrainVectorLoss::Cosine => {
                        let dot: f64 = row
                            .iter()
                            .zip(tgt.iter())
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let ng = row
                            .iter()
                            .map(|&a| f64::from(a) * f64::from(a))
                            .sum::<f64>()
                            .sqrt()
                            + 1e-8;
                        let nt = tgt
                            .iter()
                            .map(|&b| f64::from(b) * f64::from(b))
                            .sum::<f64>()
                            .sqrt()
                            + 1e-8;
                        total += (1.0 - dot / (ng * nt)) / n;
                    }
                }
            }
            total
        };

        let mut max_vec_err = 0.0_f64;
        for idx in 0..x_raw.as_slice().unwrap().len() {
            let mut xp = x_raw.as_slice().unwrap().to_vec();
            let mut xm = xp.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fp = eval_vec_obj(&vec_head, &Floats2d::from_vec(3, 4, xp).unwrap());
            let fm = eval_vec_obj(&vec_head, &Floats2d::from_vec(3, 4, xm).unwrap());
            let num = (fp - fm) / (2.0 * f64::from(eps));
            let ana = f64::from(d_vx.as_slice().unwrap()[idx]);
            max_vec_err = max_vec_err.max((num - ana).abs());
        }
        assert!(
            max_vec_err < 2e-3,
            "PretrainVectors({loss_kind:?}) input finite-diff max err = {max_vec_err}"
        );
        println!("VEC_GRADCHECK({loss_kind:?}): max_err={max_vec_err:.3e}");
    }

    // 3. Offline Python + NumPy golden parity check for PretrainCharacters & PretrainVectors.
    let pred_json = spacy_infra::serde::json_dumps(&pred.as_slice().unwrap().to_vec()).unwrap();
    let py_script = r#"
import json, sys, numpy as np

pred_flat = np.array(json.loads(sys.argv[1]), dtype=np.float32)
pred = pred_flat.reshape((3, 512))

# Interleaved UTF-8 bytes for ["cat", "dog", "runs"], nr_char=2:
# "cat" -> [ord('c'), ord('t')], "dog" -> [ord('d'), ord('g')], "runs" -> [ord('r'), ord('s')]
target_ids = np.array([[ord('c'), ord('t')], [ord('d'), ord('g')], [ord('r'), ord('s')]], dtype=np.int32).reshape((-1,))
onehot = np.zeros((target_ids.shape[0], 256), dtype=np.float32)
onehot[np.arange(target_ids.shape[0]), target_ids] = 1.0
target = onehot.reshape((3, 512))
diff = pred - target
char_loss = float((diff ** 2).sum())
char_grad = (diff / float(pred.shape[0])).reshape((-1,)).tolist()

# PretrainVectors cosine + L2 on synthetic (3, 4) predictions vs targets
vpred = np.array([[0.2, 0.7, -0.1, 0.3], [-0.4, 0.2, 0.9, 0.1], [0.5, 0.5, 0.2, 0.6]], dtype=np.float32)
vtgt  = np.array([[0.6, 0.8, 0.0, 0.0], [0.0, 0.5, 0.8660254, 0.0], [0.3, 0.4, 0.5, 0.7]], dtype=np.float32)
l2_diff = (vpred - vtgt) / 3.0
l2_loss = float((l2_diff ** 2).sum())
l2_grad = l2_diff.reshape((-1,)).tolist()

eps = np.float32(1e-8)
ng = np.linalg.norm(vpred, axis=1, keepdims=True) + eps
nt = np.linalg.norm(vtgt, axis=1, keepdims=True) + eps
sim = (vpred * vtgt).sum(axis=1, keepdims=True) / (ng * nt)
cos_d = (vpred * sim / (ng ** 2) - vtgt / (ng * nt)) / 3.0
cos_loss = float((1.0 - sim).sum() / 3.0)
cos_grad = cos_d.reshape((-1,)).tolist()

print(json.dumps({
    "char_loss": char_loss,
    "char_grad": char_grad,
    "l2_loss": l2_loss,
    "l2_grad": l2_grad,
    "cos_loss": cos_loss,
    "cos_grad": cos_grad,
}))
"#;
    let output = Command::new("python3")
        .arg("-c")
        .arg(py_script)
        .arg(&pred_json)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "python3 golden script failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: BTreeMap<String, serde_json_proxy::GoldenVal> =
        spacy_infra::serde::json_loads(std::str::from_utf8(&output.stdout).unwrap()).unwrap();

    let py_char_loss = parsed["char_loss"].as_f64();
    let py_char_grad = parsed["char_grad"].as_f32_vec();
    let char_loss_diff = (rust_char_loss - py_char_loss).abs();
    assert!(
        char_loss_diff <= 1e-4 + 1e-5 * py_char_loss.abs(),
        "char_loss mismatch: rust={rust_char_loss} py={py_char_loss}"
    );
    let char_grad_rep = compare_f32_slices(
        d_pred_char.as_slice().unwrap(),
        &py_char_grad,
        FloatTolerance::new(1e-5, 1e-5).unwrap(),
    )
    .unwrap();
    assert!(
        char_grad_rep.passed,
        "char_grad parity failed: {char_grad_rep:?}"
    );

    let vpred = Floats2d::from_vec(
        3,
        4,
        vec![0.2, 0.7, -0.1, 0.3, -0.4, 0.2, 0.9, 0.1, 0.5, 0.5, 0.2, 0.6],
    )
    .unwrap();
    let pv_l2 = PretrainVectors::new(2, 6, PretrainVectorLoss::L2).unwrap();
    let (rust_l2_loss, rust_l2_grad) = pv_l2.get_loss(nlp.vocab(), docs, &vpred).unwrap();
    let py_l2_loss = parsed["l2_loss"].as_f64();
    assert!(
        (rust_l2_loss - py_l2_loss).abs() <= 1e-5 + 1e-5 * py_l2_loss.abs(),
        "l2_loss mismatch: rust={rust_l2_loss} py={py_l2_loss}"
    );
    let l2_grad_rep = compare_f32_slices(
        rust_l2_grad.as_slice().unwrap(),
        &parsed["l2_grad"].as_f32_vec(),
        FloatTolerance::new(1e-5, 1e-5).unwrap(),
    )
    .unwrap();
    assert!(l2_grad_rep.passed, "l2_grad parity failed: {l2_grad_rep:?}");

    let pv_cos = PretrainVectors::new(2, 6, PretrainVectorLoss::Cosine).unwrap();
    let (rust_cos_loss, rust_cos_grad) = pv_cos.get_loss(nlp.vocab(), docs, &vpred).unwrap();
    let py_cos_loss = parsed["cos_loss"].as_f64();
    assert!(
        (rust_cos_loss - py_cos_loss).abs() <= 1e-5 + 1e-5 * py_cos_loss.abs(),
        "cos_loss mismatch: rust={rust_cos_loss} py={py_cos_loss}"
    );
    let cos_grad_rep = compare_f32_slices(
        rust_cos_grad.as_slice().unwrap(),
        &parsed["cos_grad"].as_f32_vec(),
        FloatTolerance::new(1e-5, 1e-5).unwrap(),
    )
    .unwrap();
    assert!(
        cos_grad_rep.passed,
        "cos_grad parity failed: {cos_grad_rep:?}"
    );
    println!(
        "PARITY_METRICS: char_gradcheck_max_err={max_char_grad_err:.3e} char_loss_diff={char_loss_diff:.3e} char_grad_max_abs={:.3e} l2_grad_max_abs={:.3e} cos_grad_max_abs={:.3e}",
        char_grad_rep.max_abs_diff, l2_grad_rep.max_abs_diff, cos_grad_rep.max_abs_diff
    );
}

mod serde_json_proxy {
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    #[serde(untagged)]
    pub enum GoldenVal {
        Float(f64),
        Vec(Vec<f32>),
    }

    impl GoldenVal {
        pub fn as_f64(&self) -> f64 {
            match self {
                Self::Float(v) => *v,
                Self::Vec(_) => panic!("expected float"),
            }
        }

        pub fn as_f32_vec(&self) -> Vec<f32> {
            match self {
                Self::Vec(v) => v.clone(),
                Self::Float(_) => panic!("expected float vec"),
            }
        }
    }
}

#[test]
fn axis1_offline_wire_schema_audit_with_python() {
    let dir = temp_dir("axis1_wire_audit");
    let base_nlp = blank("en").unwrap();
    let train_spacy = dir.join("train.spacy");
    write_tag_ner_docbin(&train_spacy, &base_nlp);

    // 1. Run pretrain producing model0.bin, model-last.bin, and log.jsonl.
    let txt_path = dir.join("raw.txt");
    fs::write(
        &txt_path,
        "Alice visits Berlin today\nBob builds Paris bridges\nCarol sees Tokyo towers\n",
    )
    .unwrap();
    let pretrain_out = dir.join("pretrain_out");
    let pretrain_cfg = Config::from_str(&format!(
        r#"
[paths]
raw_text = "{raw}"

[system]
seed = 7

[nlp]
lang = "en"
pipeline = ["tok2vec"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[corpora]

[corpora.pretrain]
@readers = "spacy.PlainTextCorpus.v1"
path = ${{paths.raw_text}}
min_length = 2
max_length = 100

[pretraining]
max_epochs = 2
dropout = 0.0
n_save_every = null
n_save_epoch = 1
component = "tok2vec"
layer = ""
corpus = "corpora.pretrain"

[pretraining.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 2

[pretraining.objective]
@architectures = "spacy.PretrainCharacters.v1"
maxout_pieces = 2
hidden_size = 16
n_characters = 2

[pretraining.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.01
use_averages = true
"#,
        raw = txt_path.display()
    ))
    .unwrap();
    let pt_summary = pretrain(&pretrain_cfg, &pretrain_out).unwrap();
    assert_eq!(pt_summary.epochs_completed, 2);

    // 2. Run train producing model-best and model-last.
    let train_out = dir.join("train_out");
    let train_cfg = build_shared_t2v_tagger_ner_config(
        &train_spacy,
        &train_spacy,
        Some(&pretrain_out.join("model1.bin")),
        3,
        1,
    );
    let (_nlp, tr_summary) = train_from_config(
        &train_cfg,
        Some(&train_out),
        InitNlpOptions::default(),
        TrainOptions::default(),
    )
    .unwrap();
    assert!(tr_summary.best_model_path.as_ref().unwrap().is_dir());
    assert!(tr_summary.last_model_path.as_ref().unwrap().is_dir());

    // 3. Audit all wire artifacts using local Python3 + numpy + msgpack + zlib.
    let audit_script = r#"
import json, pathlib, sys, zlib, msgpack, numpy as np

pretrain_dir = pathlib.Path(sys.argv[1])
train_dir = pathlib.Path(sys.argv[2])

def decode_nd(obj):
    assert isinstance(obj, dict), f"expected msgpack_numpy dict, got {type(obj)}"
    # Accept both bytes keys (srsly/msgpack_numpy canonical) and str keys.
    def g(k):
        return obj[k] if k in obj else obj[k.decode("utf-8")]
    assert g(b"nd") is True
    dtype = np.dtype(g(b"type"))
    shape = tuple(g(b"shape"))
    raw = g(b"data")
    arr = np.frombuffer(raw, dtype=dtype).reshape(shape)
    assert arr.dtype == np.float32, f"expected float32, got {arr.dtype}"
    assert np.all(np.isfinite(arr)), "non-finite float32 parameter found"
    return arr

def audit_thinc_model(path: pathlib.Path):
    raw = path.read_bytes()
    wire = msgpack.unpackb(raw, raw=False)
    assert set(wire.keys()) == {"nodes", "attrs", "params", "shims"}, f"unexpected keys: {wire.keys()}"
    n = len(wire["nodes"])
    assert n > 0 and len(wire["attrs"]) == n and len(wire["params"]) == n and len(wire["shims"]) == n
    total_floats = 0
    for pmap in wire["params"]:
        for pname, pval in pmap.items():
            if pval is not None:
                arr = decode_nd(pval)
                total_floats += arr.size
    assert total_floats > 0, f"no float32 parameters in {path}"
    return n, total_floats

# Audit pretrain model0.bin, model1.bin, model-last.bin, log.jsonl
for fname in ["model0.bin", "model1.bin", "model-last.bin"]:
    nodes, nfloats = audit_thinc_model(pretrain_dir / fname)
    assert nodes >= 3 and nfloats > 100
log_lines = [json.loads(line) for line in (pretrain_dir / "log.jsonl").read_text().splitlines() if line.strip()]
assert len(log_lines) == 3
for rec in log_lines:
    assert {"nr_word", "loss", "epoch_loss", "epoch"}.issubset(rec.keys())

# Audit train model-best and model-last
for sub in ["model-best", "model-last"]:
    d = train_dir / sub
    assert (d / "config.cfg").is_file()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["lang"] == "en"
    assert meta["pipeline"] == ["tok2vec", "tagger", "ner"]
    assert "performance" in meta and "tag_acc" in meta["performance"]
    strings = json.loads((d / "vocab" / "strings.json").read_text())
    assert isinstance(strings, list) and len(strings) > 0
    for comp in ["tok2vec", "tagger", "ner"]:
        audit_thinc_model(d / comp / "model")
    moves_raw = (d / "ner" / "moves").read_bytes()
    moves_wire = msgpack.unpackb(moves_raw, raw=False)
    assert isinstance(moves_wire, dict), f"expected MovesWire dict, got {type(moves_wire)}"
    assert "moves" in moves_wire and moves_wire["moves"] is not None
    moves_json = json.loads(moves_wire["moves"].decode("utf-8") if isinstance(moves_wire["moves"], (bytes, bytearray)) else moves_wire["moves"])
    assert isinstance(moves_json, dict) and len(moves_json) > 0
    assert "cfg" in moves_wire and isinstance(moves_wire["cfg"], dict)

print(json.dumps({
    "status": "ok",
    "pretrain_logs": len(log_lines),
    "pretrain_nodes": nodes,
    "pretrain_floats": nfloats,
    "ner_move_actions": len(moves_json),
}))
"#;
    let out = Command::new("python3")
        .arg("-c")
        .arg(audit_script)
        .arg(&pretrain_out)
        .arg(&train_out)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "Python wire audit failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("WIRE_AUDIT: {}", stdout.trim());
    assert!(stdout.contains("\"status\": \"ok\""));

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================
// Axis 2: train control flow, EMA rollback, frozen/annotating, determinism
// =============================================================================

#[test]
fn axis2_train_control_flow_ema_frozen_annotating_and_determinism() {
    let dir = temp_dir("axis2_train");
    let base_nlp = blank("en").unwrap();
    let train_spacy = dir.join("train.spacy");
    write_tag_ner_docbin(&train_spacy, &base_nlp);

    // 1. Strict [training] validation error cases.
    let base_cfg = build_shared_t2v_tagger_ner_config(&train_spacy, &train_spacy, None, 1, 1);
    let mut nlp_err = init_nlp(&base_cfg).unwrap();

    // (a) accumulate_gradient = 0 -> Config error.
    let mut bad_acc = nlp_err.config().clone();
    bad_acc
        .apply_overrides(&BTreeMap::from([(
            String::from("training.accumulate_gradient"),
            ConfigValue::Int(0),
        )]))
        .unwrap();
    *nlp_err.config_mut() = bad_acc;
    assert!(matches!(
        train(&mut nlp_err, None),
        Err(SpacyError::Config(_))
    ));

    // (b) eval_frequency = 0 -> Config error.
    let mut bad_ef = base_cfg.clone();
    bad_ef
        .apply_overrides(&BTreeMap::from([(
            String::from("training.eval_frequency"),
            ConfigValue::Int(0),
        )]))
        .unwrap();
    *nlp_err.config_mut() = bad_ef;
    assert!(matches!(
        train(&mut nlp_err, None),
        Err(SpacyError::Config(_))
    ));

    // (c) max_epochs = 0, max_steps = 0, patience = 0 -> Config error.
    let mut bad_stop = base_cfg.clone();
    bad_stop
        .apply_overrides(&BTreeMap::from([
            (String::from("training.max_epochs"), ConfigValue::Int(0)),
            (String::from("training.max_steps"), ConfigValue::Int(0)),
            (String::from("training.patience"), ConfigValue::Int(0)),
        ]))
        .unwrap();
    *nlp_err.config_mut() = bad_stop;
    assert!(matches!(
        train(&mut nlp_err, None),
        Err(SpacyError::Config(_))
    ));

    // (d) nonexistent frozen_components -> E001.
    let mut bad_frozen = base_cfg.clone();
    bad_frozen
        .apply_overrides(&BTreeMap::from([(
            String::from("training.frozen_components"),
            ConfigValue::Array(vec![ConfigValue::String(String::from("no_such_pipe"))]),
        )]))
        .unwrap();
    *nlp_err.config_mut() = bad_frozen;
    assert_eq!(train(&mut nlp_err, None).unwrap_err().code(), Some("E001"));

    // (e) non-scalar score_weights key (ents_per_type) -> E915.
    let mut bad_sw = base_cfg.clone();
    if let Some(ConfigValue::Section(t_s)) = bad_sw.root_mut().get_mut("training") {
        let mut sw = spacy_infra::config::ConfigSection::new();
        sw.insert("ents_per_type", ConfigValue::Float(1.0));
        t_s.insert("score_weights", ConfigValue::Section(sw));
    }
    *nlp_err.config_mut() = bad_sw;
    assert_eq!(train(&mut nlp_err, None).unwrap_err().code(), Some("E915"));

    // (f) empty training corpus -> E986.
    let empty_spacy = dir.join("empty.spacy");
    DocBin::new().to_disk(&empty_spacy).unwrap();
    let empty_cfg = build_shared_t2v_tagger_ner_config(&empty_spacy, &train_spacy, None, 1, 1);
    let mut nlp_empty = init_nlp(&base_cfg).unwrap();
    *nlp_empty.config_mut() = empty_cfg;
    assert_eq!(
        train(&mut nlp_empty, None).unwrap_err().code(),
        Some("E986")
    );

    // 2. Full control-flow verification:
    //    - accumulate_gradient = 2
    //    - scheduled dropout (decaying.v1)
    //    - frozen_components = ["tok2vec"], annotating_components = ["tok2vec"]
    //    - non-empty gpu_allocator = "pytorch" (warns & continues)
    //    - before_update + before_to_disk callbacks
    //    - pre-disabled component ("ner") restored after train
    //    - use_averages = true
    let cf_cfg = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"

[system]
seed = 123
gpu_allocator = "pytorch"

[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger", "ner"]
disabled = ["ner"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
hidden_width = 16
maxout_pieces = 2

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${{paths.train}}

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${{paths.dev}}

[training]
seed = ${{system.seed}}
gpu_allocator = ${{system.gpu_allocator}}
accumulate_gradient = 2
patience = 0
max_epochs = 4
max_steps = 4
eval_frequency = 2
frozen_components = ["tok2vec"]
annotating_components = ["tok2vec"]
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.dropout]
@schedules = "decaying.v1"
base_rate = 0.2
decay = 0.1

[training.score_weights]
tag_acc = 1.0

[training.logger]
@loggers = "spacy.ConsoleLogger.v1"
progress_bar = false

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 4

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.02
use_averages = true

[initialize]
vectors = null
init_tok2vec = null
vocab_data = null
lookups = null
tokenizer = {{}}
before_init = null
after_init = null

[initialize.components]
"#,
        train = train_spacy.display(),
        dev = train_spacy.display()
    ))
    .unwrap();

    // First initialize ALL components so tok2vec is initialized before we freeze it.
    let mut cf_init_cfg = cf_cfg.clone();
    cf_init_cfg
        .apply_overrides(&BTreeMap::from([(
            String::from("training.frozen_components"),
            ConfigValue::Array(Vec::new()),
        )]))
        .unwrap();
    let mut nlp_cf = init_nlp_with_options(
        &cf_init_cfg,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();
    // Restore frozen_components = ["tok2vec"] on nlp_cf.config() before train.
    nlp_cf
        .config_mut()
        .apply_overrides(&BTreeMap::from([(
            String::from("training.frozen_components"),
            ConfigValue::Array(vec![ConfigValue::String(String::from("tok2vec"))]),
        )]))
        .unwrap();

    let frozen_t2v_before = nlp_cf
        .get_pipe_as::<Tok2Vec>("tok2vec")
        .unwrap()
        .model()
        .to_bytes()
        .unwrap();

    let step_log: Arc<Mutex<Vec<(usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
    let step_log_cb = Arc::clone(&step_log);
    let before_update_cb = BeforeUpdateCallback::new(move |_nlp, ep, st| {
        step_log_cb.lock().unwrap().push((ep, st));
        Ok(())
    });
    let before_disk_cb = LanguageCallback::new(|mut nlp| {
        nlp.meta_mut().extra.insert(
            String::from("custom_marker"),
            ExtValue::String(String::from("saved_ok")),
        );
        Ok(nlp)
    });

    let cf_out = dir.join("cf_out");
    let cf_summary = train_with_options(
        &mut nlp_cf,
        Some(&cf_out),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            logger: Some(Box::new(NoopLogger::new())),
            before_update: Some(before_update_cb),
            before_to_disk: Some(before_disk_cb),
            ..TrainOptions::default()
        },
    )
    .unwrap();

    // Frozen Tok2Vec weights must remain bit-for-bit identical.
    let frozen_t2v_after = nlp_cf
        .get_pipe_as::<Tok2Vec>("tok2vec")
        .unwrap()
        .model()
        .to_bytes()
        .unwrap();
    assert_eq!(frozen_t2v_before, frozen_t2v_after);

    // Pre-disabled component ("ner") must be restored after training.
    assert_eq!(nlp_cf.disabled(), vec!["ner"]);
    // max_steps = 4 executes steps 0..=4 -> 5 steps total, eval at steps 0, 2, 4.
    assert_eq!(cf_summary.steps_completed, 5);
    assert_eq!(step_log.lock().unwrap().len(), 5);
    assert_eq!(cf_summary.history.len(), 3);
    assert_eq!(cf_summary.history[0].step, 0);
    assert_eq!(cf_summary.history[1].step, 2);
    assert_eq!(cf_summary.history[2].step, 4);

    // before_to_disk marker persisted in saved model-last/meta.json.
    let reloaded_cf = load(cf_out.join("model-last")).unwrap();
    assert_eq!(
        reloaded_cf.meta().extra.get("custom_marker"),
        Some(&ExtValue::String(String::from("saved_ok")))
    );

    // 3. Error-path disabled restoration + with_pipeline_averages rollback on Err.
    let failing_cb = BeforeUpdateCallback::new(|_nlp, _ep, st| {
        if st == 1 {
            return Err(SpacyError::InvalidInput(String::from("intentional abort")));
        }
        Ok(())
    });
    let err = train_with_options(
        &mut nlp_cf,
        None,
        TrainOptions {
            logger: Some(Box::new(NoopLogger::new())),
            before_update: Some(failing_cb),
            ..TrainOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, SpacyError::InvalidInput(_)));
    assert_eq!(nlp_cf.disabled(), vec!["ner"]);

    // Verify with_pipeline_averages restores exact training weights on closure Err.
    let mut opt = spacy_training::Optimizer::adam(spacy_training::AdamConfig {
        use_averages: true,
        ..spacy_training::AdamConfig::default()
    })
    .unwrap();
    let sample_doc = nlp_cf.make_doc("Alice visits Berlin").unwrap();
    let sample_ex = Example::new(sample_doc.clone(), sample_doc).unwrap();
    nlp_cf
        .update(
            &[sample_ex],
            0.0,
            Some(&mut opt),
            None,
            &["tok2vec", "ner"],
            &["tok2vec"],
        )
        .unwrap();
    assert!(opt.has_averages());
    let tagger_bytes_before_ema = nlp_cf
        .get_pipe("tagger")
        .unwrap()
        .to_bytes(&["vocab"])
        .unwrap();
    let ema_err: spacy_infra::error::Result<()> =
        with_pipeline_averages(&mut nlp_cf, &opt, &[String::from("tagger")], |_m| {
            Err(SpacyError::InvalidInput(String::from("forced ema failure")))
        });
    assert!(ema_err.is_err());
    let tagger_bytes_after_ema = nlp_cf
        .get_pipe("tagger")
        .unwrap()
        .to_bytes(&["vocab"])
        .unwrap();
    assert_eq!(tagger_bytes_before_ema, tagger_bytes_after_ema);

    // 4. Patience early stopping + output_path: None (zero disk I/O).
    let mut patience_cfg =
        build_shared_t2v_tagger_ner_config(&train_spacy, &train_spacy, None, 100, 1);
    patience_cfg
        .apply_overrides(&BTreeMap::from([
            (String::from("training.patience"), ConfigValue::Int(2)),
            (String::from("training.max_steps"), ConfigValue::Int(50)),
            (
                String::from("training.optimizer.learn_rate"),
                ConfigValue::Float(0.0),
            ),
        ]))
        .unwrap();
    let mut nlp_pat = init_nlp(&patience_cfg).unwrap();
    let pat_summary = train_with_options(
        &mut nlp_pat,
        None,
        TrainOptions {
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert!(pat_summary.stopped_early);
    assert_eq!(pat_summary.best_step, Some(0)); // tie keeps earliest step 0
    assert_eq!(pat_summary.steps_completed, 3); // steps 0, 1, 2 -> 2 - 0 >= patience(2)
    assert!(pat_summary.best_model_path.is_none());
    assert!(pat_summary.last_model_path.is_none());

    // 5. Identical-seed 2-run bit-for-bit determinism.
    let det_cfg = build_shared_t2v_tagger_ner_config(&train_spacy, &train_spacy, None, 4, 2);
    let (nlp_det1, sum_det1) = train_from_config(
        &det_cfg,
        None,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..InitNlpOptions::default()
        },
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    let (nlp_det2, sum_det2) = train_from_config(
        &det_cfg,
        None,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..InitNlpOptions::default()
        },
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!(sum_det1.steps_completed, sum_det2.steps_completed);
    assert_eq!(sum_det1.final_score, sum_det2.final_score);
    assert_eq!(sum_det1.best_score, sum_det2.best_score);
    assert_eq!(
        nlp_det1
            .get_pipe("tagger")
            .unwrap()
            .to_bytes(&["vocab"])
            .unwrap(),
        nlp_det2
            .get_pipe("tagger")
            .unwrap()
            .to_bytes(&["vocab"])
            .unwrap()
    );
    assert_eq!(
        nlp_det1
            .get_pipe("ner")
            .unwrap()
            .to_bytes(&["vocab"])
            .unwrap(),
        nlp_det2
            .get_pipe("ner")
            .unwrap()
            .to_bytes(&["vocab"])
            .unwrap()
    );

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================
// Axis 3: pretrain -> resume_path -> init_tok2vec -> init_nlp -> train -> spacy::load
// =============================================================================

#[test]
fn axis3_pretrain_characters_and_vectors_resume_init_tok2vec_train_and_spacy_load_e2e() {
    let dir = temp_dir("axis3_e2e");
    let base_nlp = blank("en").unwrap();
    let train_spacy = dir.join("train.spacy");
    write_tag_ner_docbin(&train_spacy, &base_nlp);

    let raw_txt = dir.join("pretrain.txt");
    fs::write(
        &raw_txt,
        "Alice visits Berlin\n\
         Bob builds Paris\n\
         Carol sees Tokyo\n\
         Dave likes London\n\
         Alice visits Paris\n\
         Bob builds Berlin\n",
    )
    .unwrap();

    // 1. PretrainCharacters with PlainTextCorpus (epochs 0..3), verify loss decrease + checkpoints.
    let pt_char_dir = dir.join("pt_char");
    let pt_char_cfg = Config::from_str(&format!(
        r#"
[paths]
raw_text = "{raw}"

[system]
seed = 21

[nlp]
lang = "en"
pipeline = ["tok2vec"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[corpora]

[corpora.pretrain]
@readers = "spacy.PlainTextCorpus.v1"
path = ${{paths.raw_text}}
min_length = 2
max_length = 100

[pretraining]
max_epochs = 4
dropout = 0.0
n_save_every = null
n_save_epoch = 1
component = "tok2vec"
layer = ""
corpus = "corpora.pretrain"

[pretraining.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 6

[pretraining.objective]
@architectures = "spacy.PretrainCharacters.v1"
maxout_pieces = 2
hidden_size = 24
n_characters = 2

[pretraining.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.05
use_averages = true
"#,
        raw = raw_txt.display()
    ))
    .unwrap();

    let sum_char = pretrain_with_options(
        &pt_char_cfg,
        &pt_char_dir,
        PretrainOptions {
            mask_prob: 0.0,
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..PretrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!(sum_char.start_epoch, 0);
    assert_eq!(sum_char.epochs_completed, 4);
    assert!(pt_char_dir.join("model0.bin").is_file());
    assert!(pt_char_dir.join("model3.bin").is_file());
    assert!(pt_char_dir.join("model-last.bin").is_file());
    assert!(
        sum_char.epoch_losses[3] < sum_char.epoch_losses[0],
        "PretrainCharacters loss should decrease: {:?}",
        sum_char.epoch_losses
    );

    // 2. Resume pretraining from model1.bin (epoch 2 -> 6) and verify error paths.
    let mut resume_cfg = pt_char_cfg.clone();
    resume_cfg
        .apply_overrides(&BTreeMap::from([(
            String::from("pretraining.max_epochs"),
            ConfigValue::Int(6),
        )]))
        .unwrap();
    let sum_resumed = pretrain_with_options(
        &resume_cfg,
        &pt_char_dir,
        PretrainOptions {
            resume_path: Some(pt_char_dir.join("model1.bin")),
            mask_prob: 0.0,
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..PretrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        parse_resume_epoch(&pt_char_dir.join("model1.bin")).unwrap(),
        2
    );
    assert_eq!(sum_resumed.start_epoch, 2);
    assert_eq!(sum_resumed.epochs_completed, 4);
    assert!(pt_char_dir.join("model5.bin").is_file());
    assert!(sum_resumed.final_loss < sum_char.epoch_losses[0]);

    // Resume error: unparseable filename without epoch_resume -> E1020.
    let bad_resume = pretrain_with_options(
        &resume_cfg,
        &pt_char_dir,
        PretrainOptions {
            resume_path: Some(pt_char_dir.join("model-last.bin")),
            ..PretrainOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(bad_resume.code(), Some("E1020"));

    // 3. PretrainVectors with PlainTextCorpus + static vectors, verify loss decrease.
    let vec_dir = write_vectors_model(&dir);
    let pt_vec_dir = dir.join("pt_vec");
    let pt_vec_cfg = Config::from_str(&format!(
        r#"
[paths]
raw_text = "{raw}"
vectors = "{vecs}"

[system]
seed = 23

[nlp]
lang = "en"
pipeline = ["tok2vec"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[corpora]

[corpora.pretrain]
@readers = "spacy.PlainTextCorpus.v1"
path = ${{paths.raw_text}}
min_length = 2
max_length = 100

[initialize]
vectors = ${{paths.vectors}}

[pretraining]
max_epochs = 5
dropout = 0.0
n_save_every = null
n_save_epoch = 1
component = "tok2vec"
layer = ""
corpus = "corpora.pretrain"

[pretraining.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 6

[pretraining.objective]
@architectures = "spacy.PretrainVectors.v1"
maxout_pieces = 2
hidden_size = 16
loss = "L2"

[pretraining.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.05
use_averages = true
"#,
        raw = raw_txt.display(),
        vecs = vec_dir.display()
    ))
    .unwrap();
    let sum_vec = pretrain_with_options(
        &pt_vec_cfg,
        &pt_vec_dir,
        PretrainOptions {
            mask_prob: 0.0,
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..PretrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!(sum_vec.epochs_completed, 5);
    assert!(pt_vec_dir.join("model4.bin").is_file());
    assert!(
        sum_vec.epoch_losses[4] < sum_vec.epoch_losses[0],
        "PretrainVectors loss should decrease: {:?}",
        sum_vec.epoch_losses
    );

    // 4. Plug pretrained weights (model5.bin) into init_tok2vec -> init_nlp -> train
    //    on shared tok2vec + tagger + ner pipeline, verify convergence and spacy::load parity.
    let e2e_out = dir.join("e2e_out");
    let e2e_cfg = build_shared_t2v_tagger_ner_config(
        &train_spacy,
        &train_spacy,
        Some(&pt_char_dir.join("model5.bin")),
        35,
        5,
    );
    let mut nlp = init_nlp_with_options(
        &e2e_cfg,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();

    let writer = SharedWriter::default();
    let log_jsonl = dir.join("train_log.jsonl");
    let logger = ConsoleLogger::with_writer(
        writer.clone(),
        ConsoleLoggerOptions {
            progress_bar: None,
            console_output: true,
            output_file: Some(log_jsonl.clone()),
        },
    )
    .unwrap();

    let summary = train_with_options(
        &mut nlp,
        Some(&e2e_out),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            logger: Some(Box::new(logger)),
            ..TrainOptions::default()
        },
    )
    .unwrap();

    assert!(summary.history.len() >= 3);
    let first_score = summary.history.first().unwrap().score.unwrap();
    let best_score = summary.best_score.unwrap();
    assert!(
        best_score > first_score && best_score >= 0.85,
        "Expected shared tok2vec+tagger+ner score to rise: first={first_score}, best={best_score}"
    );
    assert!(log_jsonl.is_file());
    assert!(writer.contents().contains("LOSS TAGGER"));

    // 5. Reload best checkpoint via spacy_ml::load and verify exact evaluate + inference match.
    let best_dir = summary.best_model_path.as_ref().unwrap();
    let reloaded = load(best_dir).unwrap();
    let corpus = spacy_training::Corpus::new(spacy_training::CorpusConfig::new(&train_spacy));
    let dev_examples = corpus.read(&reloaded).unwrap();
    let reloaded_scores = reloaded.evaluate(&dev_examples).unwrap();
    let reloaded_tag_acc = reloaded_scores
        .get("tag_acc")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let reloaded_ents_f = reloaded_scores
        .get("ents_f")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let reloaded_weighted = 0.5 * reloaded_tag_acc + 0.5 * reloaded_ents_f;
    assert!(
        (reloaded_weighted - best_score).abs() <= 1e-4 + 1e-4 * best_score.abs(),
        "reloaded_best_score mismatch: reloaded={reloaded_weighted} best={best_score}"
    );

    let pred_doc = reloaded.call("Alice visits Berlin").unwrap();
    assert_eq!(pred_doc.len(), 3);
    assert_eq!(pred_doc.get(0).unwrap().tag_().unwrap().as_ref(), "NNP");
    assert_eq!(pred_doc.ents().len(), 2);

    println!(
        "E2E_METRICS: pretrain_char={:.4}->{:.4}, pretrain_vec={:.4}->{:.4}, train_score={:.4}->{:.4}, reloaded_tag_acc={:.4}, reloaded_ents_f={:.4}",
        sum_char.epoch_losses[0],
        sum_char.epoch_losses[3],
        sum_vec.epoch_losses[0],
        sum_vec.epoch_losses[4],
        first_score,
        best_score,
        reloaded_tag_acc,
        reloaded_ents_f,
    );

    let _ = fs::remove_dir_all(&dir);
}
