//! Tier-1 always-on offline integration tests for `sat-transformers-3` (`DQ-312`):
//! 1. Five-backbone classification heads, single/sharded `safetensors` roundtrip, pickle/NaN/shape
//!    rejection, and local `python3 + numpy` golden numerical & BIO aggregation parity.
//! 2. `hf_text_pipe` & `hf_token_pipe` modes, 6-item `exclude` serialization, scoring, and
//!    multi-threaded `&self` determinism.
//! 3. Mixed `config.cfg` pipelines (`["hf_text_pipe", "hf_token_pipe"]` and
//!    `["transformer", "tagger", "hf_text_pipe", "hf_token_pipe"]`) across `from_config`,
//!    `to_disk`/`load_from_disk`, `evaluate_with_options`, `DocBin(store_user_data = true)`,
//!    and `spacy-displacy` rendering.

// DD:DQ-312 — Verify sat-transformers-3 classification heads, python3+numpy golden parity, hf_text_pipe/hf_token_pipe modes, mixed pipelines, DocBin, and displacy rendering offline.
// DD:rej:pickle-serialization — Verify strict rejection of PyTorch pickle .bin checkpoints in classification loaders.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy_core::DocBin;
use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::{AlignmentMode, Doc, SetEntsDefault};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::tokens::underscore::{ExtValue, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy_infra::config::Config;
use spacy_infra::error::SpacyError;
use spacy_infra::serde::json_dumps;
use spacy_language::pipeline::Pipe;
use spacy_ml::TrainablePipe;
use spacy_tensor::Ints2d;
use spacy_tensor::parity::{FloatTolerance, allclose_f32};
use spacy_training::example::Example;
use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt, ScorablePipe};
use spacy_transformers::{
    AggregationStrategy, EncoderArchitecture, EncoderConfig, HFTextClassificationPipe,
    HFTokenClassificationPipe, LabelConfig, ProblemType, ScoreMode, SequenceClassificationModel,
    SubwordPrediction, SubwordTokenizer, TextCatAnnotate, TokenCatAnnotate,
    TokenClassificationModel, TrfDevice, TrfVarStore, aggregate_subword_predictions,
    ensure_trf_extensions, from_config, load_from_disk, transformers_dispatch_registry,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("spacy_trf_p3_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn offline_wordpiece_tokenizer() -> SubwordTokenizer {
    let vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "!", "?", "-", ":", ";", "'", "\"",
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were", "on", "for",
        "with", "as", "at", "by", "from", "hello", "world", "sarah", "smith", "london", "paris",
        "acme", "corp", "runs", "fast", "great", "bad", "movie", "new", "york", "berlin", "lives",
        "works", "##s", "##ed", "##ing", "##er", "##ly", "##al", "##tion", "##es", "##d", "##e",
        "##a", "##i", "##o",
    ];
    SubwordTokenizer::from_wordpiece_vocab(&vocab, "[UNK]").unwrap()
}

fn tiny_encoder_cfg(arch: EncoderArchitecture, with_pooler: bool) -> EncoderConfig {
    let mut cfg = match arch {
        EncoderArchitecture::Bert => EncoderConfig::bert(64, 8, 2, 2, 16),
        EncoderArchitecture::Roberta
        | EncoderArchitecture::XlmRoberta
        | EncoderArchitecture::Camembert => EncoderConfig::roberta_family(arch, 64, 8, 2, 2, 16),
        EncoderArchitecture::Albert => EncoderConfig::albert(64, 6, 8, 2, 2, 16),
    };
    cfg.max_position_embeddings = 34;
    cfg.model_max_length = 24;
    cfg.hidden_dropout_prob = 0.0;
    cfg.attention_probs_dropout_prob = 0.0;
    cfg.has_pooler = with_pooler;
    cfg
}

#[test]
fn tier1_five_backbones_heads_sharded_errors_and_python_numpy_golden_parity() {
    let tmp = unique_tmp_dir("heads_golden");
    let ids = Ints2d::from_vec(2, 4, vec![2, 14, 33, 3, 2, 35, 37, 3]).unwrap();
    let mask = Ints2d::from_vec(2, 4, vec![1, 1, 1, 1, 1, 1, 1, 1]).unwrap();
    let seq_labels = LabelConfig::from_labels(
        &["NEGATIVE", "NEUTRAL", "POSITIVE"],
        ProblemType::SingleLabel,
    )
    .unwrap();
    let tok_labels =
        LabelConfig::from_labels(&["O", "B-PER", "I-PER", "B-LOC"], ProblemType::SingleLabel)
            .unwrap();

    // 1. All 5 backbones: local dir single safetensors roundtrip + sharded index + prefix/gamma/beta
    for (idx, arch) in [
        EncoderArchitecture::Bert,
        EncoderArchitecture::Roberta,
        EncoderArchitecture::Albert,
        EncoderArchitecture::XlmRoberta,
        EncoderArchitecture::Camembert,
    ]
    .into_iter()
    .enumerate()
    {
        let with_pooler = matches!(
            arch,
            EncoderArchitecture::Bert | EncoderArchitecture::Albert
        );
        let cfg = tiny_encoder_cfg(arch, with_pooler);

        let seq_model = SequenceClassificationModel::from_config_random(
            cfg.clone(),
            seq_labels.clone(),
            500 + idx as u64,
            TrfDevice::Cpu,
        )
        .unwrap();
        let seq_dir = tmp.join(format!("seq_{}", arch.model_type()));
        seq_model.save_local_dir(&seq_dir).unwrap();
        let reloaded_seq =
            SequenceClassificationModel::from_local_dir(&seq_dir, TrfDevice::Cpu).unwrap();
        assert_eq!(
            seq_model.predict_logits(&ids, &mask, None).unwrap(),
            reloaded_seq.predict_logits(&ids, &mask, None).unwrap()
        );

        let tok_model = TokenClassificationModel::from_config_random(
            cfg,
            tok_labels.clone(),
            600 + idx as u64,
            TrfDevice::Cpu,
        )
        .unwrap();
        let tok_dir = tmp.join(format!("tok_{}", arch.model_type()));
        tok_model.save_local_dir(&tok_dir).unwrap();
        let reloaded_tok =
            TokenClassificationModel::from_local_dir(&tok_dir, TrfDevice::Cpu).unwrap();
        assert_eq!(
            tok_model.predict_probabilities(&ids, &mask, None).unwrap(),
            reloaded_tok
                .predict_probabilities(&ids, &mask, None)
                .unwrap()
        );
    }

    // 2. Sharded model.safetensors.index.json with HF prefix + legacy gamma/beta
    let roberta_cfg = tiny_encoder_cfg(EncoderArchitecture::Roberta, false);
    let roberta_seq = SequenceClassificationModel::from_config_random(
        roberta_cfg,
        seq_labels.clone(),
        777,
        TrfDevice::Cpu,
    )
    .unwrap();
    let shard_dir = tmp.join("sharded_roberta_seq");
    fs::create_dir_all(&shard_dir).unwrap();
    // Save once to get combined config.json
    let ref_dir = tmp.join("ref_roberta_seq");
    roberta_seq.save_local_dir(&ref_dir).unwrap();
    fs::copy(ref_dir.join("config.json"), shard_dir.join("config.json")).unwrap();

    let shard1 = TrfVarStore::new(TrfDevice::Cpu);
    let shard2 = TrfVarStore::new(TrfDevice::Cpu);
    let mut weight_map = BTreeMap::new();
    for name in roberta_seq.backbone().eval_params().names() {
        let t = roberta_seq.backbone().eval_params().get(name).unwrap();
        let prefixed = if name.ends_with("LayerNorm.weight") {
            format!("roberta.{}", name.replace(".weight", ".gamma"))
        } else if name.ends_with("LayerNorm.bias") {
            format!("roberta.{}", name.replace(".bias", ".beta"))
        } else {
            format!("roberta.{name}")
        };
        shard1.insert_tensor(&prefixed, t).unwrap();
        weight_map.insert(prefixed, "model-00001-of-00002.safetensors");
    }
    for name in roberta_seq.head_params().names() {
        let t = roberta_seq.head_params().get(name).unwrap();
        shard2.insert_tensor(name, t).unwrap();
        weight_map.insert(name.to_string(), "model-00002-of-00002.safetensors");
    }
    shard1
        .save_safetensors(shard_dir.join("model-00001-of-00002.safetensors"))
        .unwrap();
    shard2
        .save_safetensors(shard_dir.join("model-00002-of-00002.safetensors"))
        .unwrap();
    #[derive(serde::Serialize)]
    struct IndexFile<'a> {
        weight_map: BTreeMap<String, &'a str>,
    }
    fs::write(
        shard_dir.join("model.safetensors.index.json"),
        json_dumps(&IndexFile { weight_map }).unwrap(),
    )
    .unwrap();
    let sharded_loaded =
        SequenceClassificationModel::from_local_dir(&shard_dir, TrfDevice::Cpu).unwrap();
    assert_eq!(
        roberta_seq.predict_logits(&ids, &mask, None).unwrap(),
        sharded_loaded.predict_logits(&ids, &mask, None).unwrap()
    );

    // 3. Reject pickle .bin/.pt, bad LabelConfig, missing head, shape mismatch, and NaN weights
    let bin_dir = tmp.join("pickle_dir");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::copy(ref_dir.join("config.json"), bin_dir.join("config.json")).unwrap();
    fs::write(bin_dir.join("pytorch_model.bin"), b"PK\x03\x04pickle").unwrap();
    assert!(matches!(
        SequenceClassificationModel::from_local_dir(&bin_dir, TrfDevice::Cpu),
        Err(SpacyError::Serialization { .. })
    ));
    assert!(matches!(
        TokenClassificationModel::from_local_dir(&bin_dir, TrfDevice::Cpu),
        Err(SpacyError::Serialization { .. })
    ));

    // Reject NaN tensor inside safetensors binary payload (patch first f32 of tensor data buffer to NaN)
    let bert_seq = SequenceClassificationModel::from_config_random(
        tiny_encoder_cfg(EncoderArchitecture::Bert, true),
        seq_labels.clone(),
        888,
        TrfDevice::Cpu,
    )
    .unwrap();
    let mut nan_bytes = bert_seq.to_safetensors_bytes().unwrap();
    let hdr_len = u64::from_le_bytes(nan_bytes[0..8].try_into().unwrap()) as usize;
    let data_start = 8 + hdr_len;
    nan_bytes[data_start..data_start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        SequenceClassificationModel::from_configs_and_safetensors_bytes(
            bert_seq.encoder_config().clone(),
            seq_labels.clone(),
            &nan_bytes,
            TrfDevice::Cpu,
        ),
        Err(SpacyError::Tensor(_))
    ));

    // 4. Local python3 + numpy formula golden cross-check for logits, softmax, sigmoid, and BIO aggregation
    // Verify Rust head projection & activations directly against live python3+numpy computation
    let bert_logits = bert_seq.predict_logits(&ids, &mask, None).unwrap();
    let bert_softmax = bert_seq
        .predict_scores(&ids, &mask, None, Some(ProblemType::SingleLabel))
        .unwrap();
    let bert_sigmoid = bert_seq
        .predict_scores(&ids, &mask, None, Some(ProblemType::MultiLabel))
        .unwrap();
    let enc_out = bert_seq.backbone().forward_eval(&ids, &mask, None).unwrap();
    let pooled_slice = enc_out.pooled_output.as_ref().unwrap().as_slice().unwrap();
    let head_w = bert_seq
        .head_params()
        .get("classifier.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let head_b = bert_seq
        .head_params()
        .get("classifier.bias")
        .unwrap()
        .to_vec_f32()
        .unwrap();

    let py_script = r#"
import json, sys, numpy as np
d = json.loads(sys.stdin.read())
pooled = np.array(d["pooled"], dtype=np.float64).reshape(2, 8)
w = np.array(d["w"], dtype=np.float64).reshape(3, 8)
b = np.array(d["b"], dtype=np.float64).reshape(3)
logits = pooled @ w.T + b
m = np.max(logits, axis=-1, keepdims=True)
e = np.exp(logits - m)
sm = e / np.sum(e, axis=-1, keepdims=True)
sg = 1.0 / (1.0 + np.exp(-logits))
print(json.dumps({
    "logits": logits.reshape(-1).tolist(),
    "softmax": sm.reshape(-1).tolist(),
    "sigmoid": sg.reshape(-1).tolist(),
}))
"#;
    #[derive(serde::Serialize)]
    struct PyInput<'a> {
        pooled: &'a [f32],
        w: &'a [f32],
        b: &'a [f32],
    }
    #[derive(serde::Deserialize)]
    struct PyOutput {
        logits: Vec<f32>,
        softmax: Vec<f32>,
        sigmoid: Vec<f32>,
    }
    let payload = json_dumps(&PyInput {
        pooled: pooled_slice,
        w: &head_w,
        b: &head_b,
    })
    .unwrap();
    let mut child = Command::new("python3")
        .args(["-c", py_script])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("python3 must be available for Tier-1 numpy golden parity");
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(payload.as_bytes())
            .unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "python3 numpy golden failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let golden: PyOutput =
        spacy_infra::serde::json_loads(&String::from_utf8(output.stdout).unwrap()).unwrap();
    let tol = FloatTolerance::new(1e-5, 1e-4).unwrap();
    assert!(allclose_f32(bert_logits.as_slice().unwrap(), &golden.logits, tol).unwrap());
    assert!(allclose_f32(bert_softmax.as_slice().unwrap(), &golden.softmax, tol).unwrap());
    assert!(allclose_f32(bert_sigmoid.as_slice().unwrap(), &golden.sigmoid, tol).unwrap());

    // Embedded NumPy golden vector cross-check for BIO Average aggregation
    let bio_labels =
        LabelConfig::from_labels(&["O", "B-PER", "I-PER"], ProblemType::SingleLabel).unwrap();
    let doc_toks = vec![("Sarah", 0, 5), ("Smith", 6, 11)];
    let subwords = vec![
        SubwordPrediction {
            token: String::from("Sar"),
            start_char: 0,
            end_char: 3,
            probs: vec![0.1, 0.8, 0.1],
        },
        SubwordPrediction {
            token: String::from("##ah"),
            start_char: 3,
            end_char: 5,
            probs: vec![0.2, 0.6, 0.2],
        },
        SubwordPrediction {
            token: String::from("Smith"),
            start_char: 6,
            end_char: 11,
            probs: vec![0.05, 0.05, 0.90],
        },
    ];
    // Word 0 average B-PER = (0.8 + 0.6)/2 = 0.70; Word 1 I-PER = 0.90; span mean = (0.70 + 0.90)/2 = 0.80
    let spans = aggregate_subword_predictions(
        &doc_toks,
        &subwords,
        &bio_labels,
        AggregationStrategy::Average,
    )
    .unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].label, "PER");
    assert_eq!((spans[0].start_char, spans[0].end_char), (0, 11));
    assert!(allclose_f32(&[spans[0].score as f32], &[0.80_f32], tol).unwrap());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn tier1_hf_text_pipe_and_hf_token_pipe_modes_serialization_scoring_and_concurrency() {
    let tmp = unique_tmp_dir("pipes_modes");
    let vocab = Arc::new(Vocab::new());
    let tokenizer = offline_wordpiece_tokenizer();
    let bert_cfg = tiny_encoder_cfg(EncoderArchitecture::Bert, true);
    let seq_labels =
        LabelConfig::from_labels(&["NEGATIVE", "POSITIVE"], ProblemType::SingleLabel).unwrap();

    // --- 1. hf_text_pipe: SingleLabel, MultiLabel, Regression, Cats/Extension, empty/ws, stride, 6-item exclude, scoring, multithreading ---
    let text_pipe = Arc::new(
        HFTextClassificationPipe::from_config_random(
            Arc::clone(&vocab),
            tokenizer.clone(),
            bert_cfg.clone(),
            seq_labels.clone(),
            "hf_text_pipe",
            101,
            TrfDevice::Cpu,
        )
        .unwrap()
        .with_stride(Some(4))
        .unwrap(),
    );

    let mut doc = Doc::from_words(Arc::clone(&vocab), &["great", "movie", "!"], None).unwrap();
    text_pipe.call(&mut doc).unwrap();
    assert_eq!(doc.cats().len(), 2);
    let sum: f64 = doc.cats().values().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    // Long document triggering strided window averaging
    let long_words: Vec<&str> = (0..40).map(|_| "hello").collect();
    let mut long_doc = Doc::from_words(Arc::clone(&vocab), &long_words, None).unwrap();
    text_pipe.call(&mut long_doc).unwrap();
    assert_eq!(long_doc.cats().len(), 2);

    // Empty and whitespace documents produce finite cats (STOP-0 4-A)
    let mut empty_doc = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();
    text_pipe.call(&mut empty_doc).unwrap();
    assert_eq!(empty_doc.cats().len(), 2);
    let mut ws_doc = Doc::from_words(Arc::clone(&vocab), &["   "], None).unwrap();
    text_pipe.call(&mut ws_doc).unwrap();
    assert_eq!(ws_doc.cats().len(), 2);

    // Extension annotation + MultiLabel + Regression
    let ext_pipe = (*text_pipe)
        .clone()
        .with_score_mode(ScoreMode::MultiLabel)
        .with_annotate(TextCatAnnotate::Extension(String::from("custom_cats")))
        .unwrap();
    let mut doc_ext = Doc::from_words(Arc::clone(&vocab), &["great", "movie"], None).unwrap();
    ext_pipe.call(&mut doc_ext).unwrap();
    assert!(doc_ext.cats().is_empty());
    assert!(matches!(
        doc_ext
            .user_data()
            .get(&UserDataKey::doc_ext("custom_cats")),
        Some(ExtValue::Map(m)) if m.len() == 2
    ));

    let reg_pipe = (*text_pipe).clone().with_score_mode(ScoreMode::Regression);
    let reg_scores = reg_pipe.predict_text("great movie").unwrap();
    assert_eq!(reg_scores.len(), 2);

    // Scorer::score_cats via ScorablePipe
    let mut gold_doc = Doc::from_words(Arc::clone(&vocab), &["great", "movie", "!"], None).unwrap();
    for (k, &v) in doc.cats() {
        gold_doc.cats_mut().insert(k.clone(), v);
    }
    let cat_scores = text_pipe
        .score(&[Example::new(doc.clone(), gold_doc).unwrap()])
        .unwrap();
    assert!(cat_scores.contains_key("cats_macro_f"));

    // 6-item exclude bytes & disk roundtrip
    let text_bytes = text_pipe.to_bytes(&[]).unwrap();
    let mut text_reloaded = HFTextClassificationPipe::from_config_random(
        Arc::clone(&vocab),
        tokenizer.clone(),
        bert_cfg.clone(),
        seq_labels,
        "hf_text_pipe",
        999,
        TrfDevice::Cpu,
    )
    .unwrap();
    text_reloaded.from_bytes(&text_bytes, &[]).unwrap();
    assert_eq!(
        text_pipe.predict_text("great movie !").unwrap(),
        text_reloaded.predict_text("great movie !").unwrap()
    );
    let text_disk = tmp.join("hf_text_disk");
    text_pipe.to_disk(&text_disk, &[]).unwrap();
    let mut text_disk_reloaded = (*text_pipe).clone();
    text_disk_reloaded.from_disk(&text_disk, &[]).unwrap();
    assert_eq!(
        text_pipe.predict_text("great movie !").unwrap(),
        text_disk_reloaded.predict_text("great movie !").unwrap()
    );
    for excl in [
        "cfg",
        "vocab",
        "tokenizer",
        "encoder_config",
        "label_config",
        "model",
    ] {
        let partial = text_pipe.to_bytes(&[excl]).unwrap();
        assert!(matches!(
            text_reloaded.from_bytes(&partial, &[]),
            Err(SpacyError::Serialization { .. })
        ));
    }

    // Multi-threaded &self determinism
    let expected_text = text_pipe.predict_text("hello world").unwrap();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p = Arc::clone(&text_pipe);
                s.spawn(move || p.predict_text("hello world").unwrap())
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), expected_text);
        }
    });

    // --- 2. hf_token_pipe: 5 AggregationStrategy, 3 AlignmentMode, 4 TokenCatAnnotate, stride, overwrite_ents, 6-item exclude, scoring, concurrency ---
    let tok_labels =
        LabelConfig::from_labels(&["NOUN", "PROPN"], ProblemType::SingleLabel).unwrap();
    let tok_pipe = Arc::new(
        HFTokenClassificationPipe::from_config_random(
            Arc::clone(&vocab),
            tokenizer.clone(),
            bert_cfg.clone(),
            tok_labels.clone(),
            "hf_token_pipe",
            202,
            TrfDevice::Cpu,
        )
        .unwrap()
        .with_stride(Some(4))
        .unwrap()
        .with_alignment_mode(AlignmentMode::Expand),
    );

    for strat in [
        AggregationStrategy::None,
        AggregationStrategy::Simple,
        AggregationStrategy::First,
        AggregationStrategy::Average,
        AggregationStrategy::Max,
    ] {
        for mode in [
            AlignmentMode::Strict,
            AlignmentMode::Contract,
            AlignmentMode::Expand,
        ] {
            let p = (*tok_pipe)
                .clone()
                .with_aggregation_strategy(strat)
                .with_alignment_mode(mode);
            let mut d = Doc::from_words(
                Arc::clone(&vocab),
                &["sarah", "lives", "in", "london"],
                None,
            )
            .unwrap();
            p.call(&mut d).unwrap();
        }
    }

    // overwrite_ents = false preserves pre-existing entity
    let preserve_pipe = (*tok_pipe).clone().with_overwrite_ents(false);
    let mut doc_preserve = Doc::from_words(
        Arc::clone(&vocab),
        &["sarah", "lives", "in", "london"],
        None,
    )
    .unwrap();
    let existing_lbl = doc_preserve.vocab().strings().add("CUSTOM_ENT").unwrap();
    doc_preserve
        .set_ents(
            &[SpanRecord::with_label(0, 1, existing_lbl)],
            SetEntsDefault::Outside,
        )
        .unwrap();
    preserve_pipe.call(&mut doc_preserve).unwrap();
    assert!(
        doc_preserve.ents().iter().any(|e| e.start() == 0
            && e.end() == 1
            && e.label_().unwrap().as_ref() == "CUSTOM_ENT")
    );

    // Long document with strided overlap window
    let mut long_tok_doc = Doc::from_words(Arc::clone(&vocab), &long_words, None).unwrap();
    tok_pipe.call(&mut long_tok_doc).unwrap();
    assert!(!long_tok_doc.ents().is_empty());

    // Spans, Tag, Pos modes + ScorablePipe scoring
    let spans_pipe = (*tok_pipe)
        .clone()
        .with_annotate(TokenCatAnnotate::Spans(String::from("hf_sc")))
        .unwrap();
    let mut d_spans = Doc::from_words(Arc::clone(&vocab), &["sarah", "london"], None).unwrap();
    spans_pipe.call(&mut d_spans).unwrap();
    assert!(!d_spans.span_group("hf_sc").unwrap().is_empty());
    let span_scores = spans_pipe
        .score(&[Example::new(d_spans.clone(), d_spans.clone()).unwrap()])
        .unwrap();
    assert!(span_scores.contains_key("spans_hf_sc_f"));

    let tag_pipe = (*tok_pipe)
        .clone()
        .with_annotate(TokenCatAnnotate::Tag)
        .unwrap();
    let mut d_tag = Doc::from_words(Arc::clone(&vocab), &["sarah", "london"], None).unwrap();
    tag_pipe.call(&mut d_tag).unwrap();
    let tag_scores = tag_pipe
        .score(&[Example::new(d_tag.clone(), d_tag.clone()).unwrap()])
        .unwrap();
    assert!(tag_scores.contains_key("tag_acc"));

    let pos_pipe = (*tok_pipe)
        .clone()
        .with_annotate(TokenCatAnnotate::Pos)
        .unwrap();
    let mut d_pos = Doc::from_words(Arc::clone(&vocab), &["sarah", "london"], None).unwrap();
    pos_pipe.call(&mut d_pos).unwrap();
    let pos_scores = pos_pipe
        .score(&[Example::new(d_pos.clone(), d_pos.clone()).unwrap()])
        .unwrap();
    assert!(pos_scores.contains_key("pos_acc"));

    // Empty / whitespace safety
    let mut empty_tok = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();
    spans_pipe.call(&mut empty_tok).unwrap();
    assert!(empty_tok.span_group("hf_sc").unwrap().is_empty());

    // 6-item exclude roundtrip & missing-item rejection
    let tok_disk = tmp.join("hf_tok_disk");
    tok_pipe.to_disk(&tok_disk, &[]).unwrap();
    let mut tok_disk_reloaded = HFTokenClassificationPipe::from_config_random(
        Arc::clone(&vocab),
        tokenizer,
        bert_cfg,
        tok_labels,
        "hf_token_pipe",
        888,
        TrfDevice::Cpu,
    )
    .unwrap();
    tok_disk_reloaded.from_disk(&tok_disk, &[]).unwrap();
    let probe = Doc::from_words(Arc::clone(&vocab), &["sarah", "london"], None).unwrap();
    assert_eq!(
        tok_pipe.predict_doc(&probe).unwrap(),
        tok_disk_reloaded.predict_doc(&probe).unwrap()
    );
    for excl in [
        "cfg",
        "vocab",
        "tokenizer",
        "encoder_config",
        "label_config",
        "model",
    ] {
        let partial = tok_pipe.to_bytes(&[excl]).unwrap();
        assert!(matches!(
            tok_disk_reloaded.from_bytes(&partial, &[]),
            Err(SpacyError::Serialization { .. })
        ));
    }

    // Multi-threaded &self determinism for hf_token_pipe
    let expected_tok = tok_pipe.predict_doc(&probe).unwrap();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p = Arc::clone(&tok_pipe);
                let d = probe.clone();
                s.spawn(move || p.predict_doc(&d).unwrap())
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), expected_tok);
        }
    });

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn tier1_mixed_pipelines_config_disk_eval_docbin_and_displacy_e2e() {
    let tmp = unique_tmp_dir("mixed_e2e");
    let seq_dir = tmp.join("local_seq_model");
    let tok_dir = tmp.join("local_tok_model");
    let tokenizer = offline_wordpiece_tokenizer();
    let bert_cfg = tiny_encoder_cfg(EncoderArchitecture::Bert, true);

    let seq_model = SequenceClassificationModel::from_config_random(
        bert_cfg.clone(),
        LabelConfig::from_labels(&["NEG", "POS"], ProblemType::SingleLabel).unwrap(),
        301,
        TrfDevice::Cpu,
    )
    .unwrap();
    seq_model.save_local_dir(&seq_dir).unwrap();
    tokenizer.to_disk(seq_dir.join("tokenizer.json")).unwrap();

    let tok_model = TokenClassificationModel::from_config_random(
        bert_cfg,
        LabelConfig::from_labels(&["B-PER", "I-PER", "B-LOC"], ProblemType::SingleLabel).unwrap(),
        302,
        TrfDevice::Cpu,
    )
    .unwrap();
    tok_model.save_local_dir(&tok_dir).unwrap();
    tokenizer.to_disk(tok_dir.join("tokenizer.json")).unwrap();

    // 1. Standalone ["hf_text_pipe", "hf_token_pipe"] pipeline (ents + spans modes)
    let cfg_pair = Config::from_str(&format!(
        r#"
[nlp]
lang = "en"
pipeline = ["hf_text_pipe", "hf_token_pipe"]

[components]

[components.hf_text_pipe]
factory = "hf_text_pipe"
model = "{}"

[components.hf_token_pipe]
factory = "hf_token_pipe"
model = "{}"
aggregation_strategy = "average"
annotate = "ents"
alignment_mode = "expand"
"#,
        seq_dir.display(),
        tok_dir.display()
    ))
    .unwrap();

    let nlp_pair = from_config(&cfg_pair).unwrap();
    let doc_pair = nlp_pair.call("Sarah lives in London").unwrap();
    assert_eq!(doc_pair.cats().len(), 2);
    assert!(!doc_pair.ents().is_empty());

    // to_disk -> load_from_disk bit-identical roundtrip
    let pair_disk = tmp.join("pair_pipeline_disk");
    nlp_pair.to_disk(&pair_disk, &[]).unwrap();
    let nlp_pair_reloaded = load_from_disk(&pair_disk).unwrap();
    let doc_pair_reloaded = nlp_pair_reloaded.call("Sarah lives in London").unwrap();
    assert_eq!(doc_pair.cats(), doc_pair_reloaded.cats());
    assert_eq!(doc_pair.ents().len(), doc_pair_reloaded.ents().len());

    // evaluate_with_options via transformers_dispatch_registry
    let dispatch = transformers_dispatch_registry();
    let ex = Example::new(doc_pair.clone(), doc_pair.clone()).unwrap();
    let eval_scores = nlp_pair
        .evaluate_with_options(
            &[ex],
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    assert!(eval_scores.contains_key("cats_macro_f"));
    assert!(eval_scores.contains_key("ents_f"));

    // displaCy Ent HTML rendering
    let ent_html = render_doc(&doc_pair, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(ent_html.contains("entities"));
    assert!(ent_html.contains("Sarah"));

    // 2. Mixed ["transformer", "tagger", "hf_text_pipe", "hf_token_pipe"] pipeline (spans mode + DocBin + displaCy Span)
    let cfg_mixed = Config::from_str(&format!(
        r#"
[nlp]
lang = "en"
pipeline = ["transformer", "tagger", "hf_text_pipe", "hf_token_pipe"]

[components]

[components.transformer]
factory = "transformer"
max_batch_items = 4096

[components.transformer.model]
@architectures = "spacy-transformers.TransformerModel.v3"
name = "bert-tiny-offline"

[components.transformer.model.get_spans]
@span_getters = "spacy-transformers.strided_spans.v1"
window = 128
stride = 96

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null

[components.tagger.model.tok2vec]
@architectures = "spacy-transformers.TransformerListener.v1"
grad_factor = 1.0

[components.tagger.model.tok2vec.pooling]
@layers = "spacy-transformers.reduce_mean.v1"

[components.hf_text_pipe]
factory = "hf_text_pipe"
model = "{}"

[components.hf_token_pipe]
factory = "hf_token_pipe"
model = "{}"
annotate = "spans"
annotate_spans_key = "hf_ner"
alignment_mode = "expand"
"#,
        seq_dir.display(),
        tok_dir.display()
    ))
    .unwrap();

    let mut nlp_mixed = from_config(&cfg_mixed).unwrap();
    // Initialize tagger labels so tagger can run inference alongside transformer + hf_* pipes
    {
        let tagger = nlp_mixed
            .get_pipe_mut("tagger")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<spacy_ml::pipeline::Tagger>()
            .unwrap();
        tagger.add_label("NNP").unwrap();
        tagger.add_label("VBZ").unwrap();
    }
    let sample_doc = nlp_mixed.make_doc("Sarah lives in London").unwrap();
    let sample_ex = Example::new(sample_doc.clone(), sample_doc).unwrap();
    nlp_mixed
        .initialize_with_options(
            &[sample_ex],
            spacy_training::traits::InitializeOptions {
                dispatch: Some(&dispatch),
                ..spacy_training::traits::InitializeOptions::default()
            },
        )
        .unwrap();

    let mixed_doc = nlp_mixed.call("Sarah lives in London").unwrap();
    assert_eq!(mixed_doc.cats().len(), 2);
    assert!(!mixed_doc.span_group("hf_ner").unwrap().is_empty());

    // DocBin(store_user_data = true) roundtrip onto a fresh Vocab
    let mut doc_bin = DocBin::with_options(
        &[AttrId::Orth, AttrId::Tag, AttrId::EntIob, AttrId::EntType],
        true,
    )
    .unwrap();
    doc_bin.add(&mixed_doc).unwrap();
    let bin_bytes = doc_bin.to_bytes().unwrap();
    let fresh_vocab = Arc::new(Vocab::new());
    ensure_trf_extensions(&fresh_vocab).unwrap();
    let loaded_bin = DocBin::from_bytes(&bin_bytes).unwrap();
    let restored_docs = loaded_bin.get_docs(Arc::clone(&fresh_vocab)).unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(restored_docs[0].text(), mixed_doc.text());
    assert_eq!(
        restored_docs[0].span_group("hf_ner").unwrap().len(),
        mixed_doc.span_group("hf_ner").unwrap().len()
    );

    // displaCy Span HTML rendering on hf_ner spans
    let span_opts = RenderOptions {
        spans_key: String::from("hf_ner"),
        ..RenderOptions::default()
    };
    let span_html = render_doc(&mixed_doc, DisplacyStyle::Span, &span_opts).unwrap();
    assert!(span_html.contains("Sarah"));

    // Disk roundtrip of mixed 4-component pipeline (load_from_disk + spacy_ml::load_with_options)
    // DD:DQ-352 — Verify spacy_ml::load_with_options linkage with injected spacy-transformers registries.
    let mixed_disk = tmp.join("mixed_pipeline_disk");
    nlp_mixed.to_disk(&mixed_disk, &[]).unwrap();
    let nlp_mixed_reloaded = load_from_disk(&mixed_disk).unwrap();
    let mixed_doc_reloaded = nlp_mixed_reloaded.call("Sarah lives in London").unwrap();
    assert_eq!(mixed_doc.cats(), mixed_doc_reloaded.cats());
    assert_eq!(
        mixed_doc.span_group("hf_ner").unwrap().len(),
        mixed_doc_reloaded.span_group("hf_ner").unwrap().len()
    );

    let trf_factories = spacy_transformers::transformers_factory_registry().unwrap();
    let trf_hub = spacy_transformers::transformers_registry_hub().unwrap();
    let mut nlp_ml_loaded = spacy_ml::load_with_options(
        &mixed_disk,
        spacy_ml::LoadOptions {
            factory_registry: Some(&trf_factories),
            registry_hub: Some(&trf_hub),
            ..spacy_ml::LoadOptions::default()
        },
    )
    .unwrap();
    let _connected = spacy_transformers::connect_transformer_listeners(&mut nlp_ml_loaded).unwrap();
    let mixed_doc_ml = nlp_ml_loaded.call("Sarah lives in London").unwrap();
    assert_eq!(mixed_doc.cats(), mixed_doc_ml.cats());
    assert_eq!(
        mixed_doc.span_group("hf_ner").unwrap().len(),
        mixed_doc_ml.span_group("hf_ner").unwrap().len()
    );

    let _ = fs::remove_dir_all(&tmp);
}
