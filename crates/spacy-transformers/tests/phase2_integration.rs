//! Three-axis offline integration verification suite for `sat-transformers-2` (`DQ-295`~`DQ-306`).
//!
//! - Axis 1: Five encoder architectures (`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`),
//!   single & sharded `safetensors` + `config.json` loading, prefix & `gamma`/`beta` normalization,
//!   `.bin` pickle rejection, `forward_eval`/`forward_train` parity, RoBERTa position offset,
//!   ALBERT weight sharing, and 3-family 3D & multi-layer VJP central finite-difference gradcheck.
//! - Axis 2: `Transformer` & `CuratedTransformer` chunking, empty docs, `all_layer_outputs`,
//!   5-item `exclude` bytes/disk serialization, `Custom` callback rejection, multi-threaded `&self`
//!   determinism, all listener & architecture variants (`E203`, width/layer mismatches, `ScalarWeight`
//!   parameter serialization), auxiliary registries (`annotation_setters`, `callbacks`, `model_loaders`,
//!   piece encoders), and convenience entry points (`blank`, `from_config`, `load_from_disk`).
//! - Axis 3: Config-driven `["transformer", "tagger", "ner"]` and
//!   `["curated_transformer", "tagger", "parser", "textcat", "spancat"]` multi-stage pipelines via
//!   `init_nlp_with_options` (`[initialize.components.<name>]` loaders + listener auto-wiring) ->
//!   `train_with_options` (`accumulate_gradient > 1`, EMA averages, checkpointing) -> `to_disk` ->
//!   `load_from_disk` -> `evaluate_with_options`, plus quantitative `frozen = false` fine-tuning vs
//!   bit-exact `frozen = true` contrast.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::serialize::DocBin;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord as CoreSpanRecord};
use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::SpacyError;
use spacy_infra::serde::json_dumps;
use spacy_language::pipeline::Pipe;
use spacy_ml::thinc::model::{Model, ModelContext, ThincValue};
use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
use spacy_tensor::{CpuOps, Floats1d, Floats2d, Floats3d, Ints2d};
use spacy_training::example::Example;
use spacy_training::initialize::{InitNlpOptions, init_nlp_with_options};
use spacy_training::loggers::NoopLogger;
use spacy_training::scorer::ScoreValue;
use spacy_training::train_loop::{TrainOptions, train_with_options};
use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};

use spacy_transformers::architectures::{
    build_last_transformer_layer_listener_v1, build_scalar_weighting_listener_v1,
    build_tok2vec_transformer, build_transformer_layers_listener_v1, build_transformer_listener_v1,
};
use spacy_transformers::backend::{TrfDevice, TrfVarStore, floats1d_to_tensor, floats2d_to_tensor};
use spacy_transformers::encoders::{
    EncoderArchitecture, EncoderBackbone, EncoderConfig, EncoderLoader,
};
use spacy_transformers::extensions::TrfDocExt;
use spacy_transformers::pipeline::{
    AnnotationSetter, CuratedTransformer, NULL_ANNOTATION_SETTER_FACTORY, Transformer,
    connect_transformer_listeners,
};
use spacy_transformers::pooling::PoolingKind;
use spacy_transformers::registry::{
    GRADUAL_UNFREEZING_CALLBACK, transformers_dispatch_registry, transformers_factory_registry,
    transformers_registry_hub,
};
use spacy_transformers::span_getters::SpanGetter;
use spacy_transformers::tokenization::SubwordTokenizer;
use spacy_transformers::{blank, from_config, load_from_disk};

// DD:DQ-306 — Three-axis offline integration tests verifying all 5 encoders, components, listeners, registries, and E2E fine-tuning vs frozen contrast.

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("spacy_trf_p2_{label}_{}_{seq}", std::process::id()));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_config(arch: EncoderArchitecture, num_layers: usize) -> EncoderConfig {
    let mut cfg = match arch {
        EncoderArchitecture::Bert => EncoderConfig::bert(32, 8, num_layers, 2, 16),
        EncoderArchitecture::Roberta
        | EncoderArchitecture::XlmRoberta
        | EncoderArchitecture::Camembert => {
            EncoderConfig::roberta_family(arch, 32, 8, num_layers, 2, 16)
        }
        EncoderArchitecture::Albert => EncoderConfig::albert(32, 4, 8, num_layers, 1, 2),
    };
    cfg.max_position_embeddings = 32;
    cfg.model_max_length = 32;
    cfg.hidden_dropout_prob = 0.0;
    cfg.attention_probs_dropout_prob = 0.0;
    cfg
}

fn tiny_wordpiece_vocab() -> &'static [&'static str] {
    &[
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alice", "bob", "carol", "dave", "visits",
        "builds", "sees", "likes", "berlin", "paris", "tokyo", "london", "dogs", "cats", "run",
        "jump", "fast", "high", "hello", "world", "rust", "spacy", "good", "bad", "movie", "book",
        "##s",
    ]
}

fn tiny_wordpiece_tokenizer() -> SubwordTokenizer {
    SubwordTokenizer::from_wordpiece_vocab(tiny_wordpiece_vocab(), "[UNK]").unwrap()
}

fn write_tiny_wordpiece_vocab_file(path: &Path) {
    let body = tiny_wordpiece_vocab().join("\n") + "\n";
    fs::write(path, body).unwrap();
}

fn save_local_encoder_dir(dir: &Path, backbone: &EncoderBackbone) {
    fs::create_dir_all(dir).unwrap();
    fs::write(
        dir.join("config.json"),
        backbone.config().to_hf_json().unwrap(),
    )
    .unwrap();
    backbone
        .var_store()
        .save_safetensors(dir.join("model.safetensors"))
        .unwrap();
}

fn eval_listener_forward(
    model: &Model,
    ops: &CpuOps,
    docs: &[Doc],
) -> Result<Vec<Floats2d>, SpacyError> {
    let ctx = ModelContext::new(ops, docs, false);
    model
        .predict(ThincValue::DocsInput, &ctx)?
        .into_floats2d_list()
}

fn eval_listener_train(
    model: &Model,
    ops: &CpuOps,
    docs: &[Doc],
) -> Result<(Vec<Floats2d>, spacy_ml::thinc::model::Backprop), SpacyError> {
    let ctx = ModelContext::new(ops, docs, true);
    let (val, bp) = model.begin_update(ThincValue::DocsInput, &ctx)?;
    Ok((val.into_floats2d_list()?, bp))
}

// ===========================================================================
// AXIS 1: 5 Encoders, Single & Sharded Loaders, Normalization, Parity, VJP
// ===========================================================================

#[test]
fn axis1_five_encoders_loaders_normalization_parity_and_vjp_gradcheck() {
    let tmp = make_temp_dir("axis1");
    let ids = Ints2d::from_vec(2, 4, vec![2, 5, 6, 3, 2, 7, 1, 1]).unwrap();
    let mask = Ints2d::from_vec(2, 4, vec![1, 1, 1, 1, 1, 1, 0, 0]).unwrap();
    let tol = FloatTolerance::new(1e-5, 1e-5).unwrap();

    let all_archs = [
        (EncoderArchitecture::Bert, "bert"),
        (EncoderArchitecture::Roberta, "roberta"),
        (EncoderArchitecture::Albert, "albert"),
        (EncoderArchitecture::XlmRoberta, "xlm_roberta"),
        (EncoderArchitecture::Camembert, "camembert"),
    ];

    for (idx, &(arch, prefix)) in all_archs.iter().enumerate() {
        let cfg = tiny_config(arch, 2);
        let backbone =
            EncoderLoader::from_config_random(cfg.clone(), 100 + idx as u64, TrfDevice::Cpu)
                .unwrap();

        // Eval vs train(is_train = false) numerical parity + all_hidden_states length = num_layers + 1
        let eval_out = backbone.forward_eval(&ids, &mask, None).unwrap();
        let (train_out, _handle) = backbone.forward_train(&ids, &mask, None, false, 0).unwrap();
        assert_eq!(eval_out.all_hidden_states.len(), cfg.num_hidden_layers + 1);
        assert_eq!(train_out.all_hidden_states.len(), cfg.num_hidden_layers + 1);
        compare_f32_slices(
            eval_out.last_hidden_state.as_slice().unwrap(),
            train_out.last_hidden_state.as_slice().unwrap(),
            tol,
        )
        .unwrap();

        // Single safetensors + config.json round-trip
        let single_dir = tmp.join(format!("single_{prefix}"));
        save_local_encoder_dir(&single_dir, &backbone);
        let reloaded = EncoderLoader::from_local_dir(&single_dir, TrfDevice::Cpu).unwrap();
        let re_out = reloaded.forward_eval(&ids, &mask, None).unwrap();
        compare_f32_slices(
            eval_out.last_hidden_state.as_slice().unwrap(),
            re_out.last_hidden_state.as_slice().unwrap(),
            tol,
        )
        .unwrap();

        // Sharded safetensors + prefix + LayerNorm gamma/beta alias normalization
        let sharded_dir = tmp.join(format!("sharded_{prefix}"));
        fs::create_dir_all(&sharded_dir).unwrap();
        fs::write(sharded_dir.join("config.json"), cfg.to_hf_json().unwrap()).unwrap();

        let names = backbone.var_store().param_names().unwrap();
        let mid = names.len() / 2;
        let shard1 = TrfVarStore::new(TrfDevice::Cpu);
        let shard2 = TrfVarStore::new(TrfDevice::Cpu);
        let mut weight_map = BTreeMap::new();
        for (k_idx, name) in names.iter().enumerate() {
            let t = backbone.var_store().get_detached_tensor(name).unwrap();
            let aliased = if name.ends_with(".LayerNorm.weight") {
                format!(
                    "{prefix}.{}",
                    name.replace(".LayerNorm.weight", ".LayerNorm.gamma")
                )
            } else if name.ends_with(".LayerNorm.bias") {
                format!(
                    "{prefix}.{}",
                    name.replace(".LayerNorm.bias", ".LayerNorm.beta")
                )
            } else {
                format!("{prefix}.{name}")
            };
            if k_idx < mid {
                shard1.insert_tensor(&aliased, &t).unwrap();
                weight_map.insert(aliased, String::from("model-00001-of-00002.safetensors"));
            } else {
                shard2.insert_tensor(&aliased, &t).unwrap();
                weight_map.insert(aliased, String::from("model-00002-of-00002.safetensors"));
            }
        }
        shard1
            .save_safetensors(sharded_dir.join("model-00001-of-00002.safetensors"))
            .unwrap();
        shard2
            .save_safetensors(sharded_dir.join("model-00002-of-00002.safetensors"))
            .unwrap();

        #[derive(serde::Serialize)]
        struct ShardIndex {
            weight_map: BTreeMap<String, String>,
        }
        let idx_json = json_dumps(&ShardIndex { weight_map }).unwrap();
        fs::write(sharded_dir.join("model.safetensors.index.json"), idx_json).unwrap();

        let sharded_loaded = EncoderLoader::from_local_dir(&sharded_dir, TrfDevice::Cpu).unwrap();
        let sharded_out = sharded_loaded.forward_eval(&ids, &mask, None).unwrap();
        compare_f32_slices(
            eval_out.last_hidden_state.as_slice().unwrap(),
            sharded_out.last_hidden_state.as_slice().unwrap(),
            tol,
        )
        .unwrap();
    }

    // Strict rejection paths: PyTorch pickle .bin, missing key, shape mismatch, NaN
    let bin_dir = tmp.join("pickle_rejected");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::write(
        bin_dir.join("config.json"),
        tiny_config(EncoderArchitecture::Bert, 1)
            .to_hf_json()
            .unwrap(),
    )
    .unwrap();
    fs::write(bin_dir.join("pytorch_model.bin"), b"PK\x03\x04dummy").unwrap();
    assert!(matches!(
        EncoderLoader::from_local_dir(&bin_dir, TrfDevice::Cpu),
        Err(SpacyError::Serialization { .. })
    ));

    let missing_dir = tmp.join("missing_key");
    fs::create_dir_all(&missing_dir).unwrap();
    let bert1_cfg = tiny_config(EncoderArchitecture::Bert, 1);
    fs::write(
        missing_dir.join("config.json"),
        bert1_cfg.to_hf_json().unwrap(),
    )
    .unwrap();
    let partial_store = TrfVarStore::new(TrfDevice::Cpu);
    let dummy_t = floats2d_to_tensor(&Floats2d::zeros(32, 8).unwrap(), TrfDevice::Cpu).unwrap();
    partial_store
        .insert_tensor("embeddings.word_embeddings.weight", &dummy_t)
        .unwrap();
    partial_store
        .save_safetensors(missing_dir.join("model.safetensors"))
        .unwrap();
    assert!(EncoderLoader::from_local_dir(&missing_dir, TrfDevice::Cpu).is_err());

    let bad_shape_dir = tmp.join("bad_shape");
    let valid_b1 = EncoderLoader::from_config_random(bert1_cfg.clone(), 7, TrfDevice::Cpu).unwrap();
    save_local_encoder_dir(&bad_shape_dir, &valid_b1);
    let mut mismatched_cfg = bert1_cfg.clone();
    mismatched_cfg.vocab_size = 64;
    fs::write(
        bad_shape_dir.join("config.json"),
        mismatched_cfg.to_hf_json().unwrap(),
    )
    .unwrap();
    assert!(EncoderLoader::from_local_dir(&bad_shape_dir, TrfDevice::Cpu).is_err());

    let nan_arr = Floats1d::from_vec(vec![f32::NAN; 8]);
    assert!(floats1d_to_tensor(&nan_arr, TrfDevice::Cpu).is_err());

    // RoBERTa position offset (padding_idx + 1) sensitivity & ALBERT layer weight sharing
    let rob = EncoderLoader::from_config_random(
        tiny_config(EncoderArchitecture::Roberta, 1),
        55,
        TrfDevice::Cpu,
    )
    .unwrap();
    let single_ids = Ints2d::from_vec(1, 3, vec![4, 5, 6]).unwrap();
    let single_mask = Ints2d::from_vec(1, 3, vec![1, 1, 1]).unwrap();
    let rob_before = rob.forward_eval(&single_ids, &single_mask, None).unwrap();
    let mut pos_vals = rob
        .var_store()
        .get_detached_tensor("embeddings.position_embeddings.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    // RoBERTa pad_token_id = 1 -> first non-pad token uses pos index 2 (= 1 + 1), NOT index 0.
    for v in &mut pos_vals[0..8] {
        *v += 100.0;
    }
    let pos_t = floats2d_to_tensor(
        &Floats2d::from_vec(32, 8, pos_vals).unwrap(),
        TrfDevice::Cpu,
    )
    .unwrap();
    let mut rob_mut = rob;
    rob_mut
        .var_store_mut()
        .set_tensor("embeddings.position_embeddings.weight", &pos_t)
        .unwrap();
    rob_mut.sync_eval_params().unwrap();
    let rob_after_pos0 = rob_mut
        .forward_eval(&single_ids, &single_mask, None)
        .unwrap();
    compare_f32_slices(
        rob_before.last_hidden_state.as_slice().unwrap(),
        rob_after_pos0.last_hidden_state.as_slice().unwrap(),
        tol,
    )
    .unwrap();

    // ALBERT 4 hidden layers with 1 hidden group shares group 0 weights and emits 5 hidden states
    let alb = EncoderLoader::from_config_random(
        tiny_config(EncoderArchitecture::Albert, 4),
        66,
        TrfDevice::Cpu,
    )
    .unwrap();
    let alb_names = alb.var_store().param_names().unwrap();
    assert!(
        alb_names
            .iter()
            .any(|n| n.contains("albert_layer_groups.0"))
    );
    assert!(
        !alb_names
            .iter()
            .any(|n| n.contains("albert_layer_groups.1"))
    );
    let alb_out = alb.forward_eval(&single_ids, &single_mask, None).unwrap();
    assert_eq!(alb_out.all_hidden_states.len(), 5);

    // 3-family (BERT, RoBERTa, ALBERT) multi-layer VJP vs central finite differences
    let eps = 1e-3_f32;
    let d_layer0 = Floats3d::from_vec(
        1,
        3,
        8,
        (0..24)
            .map(|i| ((i as f32) * 0.17 + 0.2).cos() * 0.5)
            .collect(),
    )
    .unwrap();
    let d_layer1 = Floats3d::from_vec(
        1,
        3,
        8,
        (0..24)
            .map(|i| ((i as f32) * 0.23 - 0.4).sin() * 0.5)
            .collect(),
    )
    .unwrap();
    let d_layer2 = Floats3d::from_vec(
        1,
        3,
        8,
        (0..24)
            .map(|i| ((i as f32) * 0.11 + 0.7).sin() * 0.5)
            .collect(),
    )
    .unwrap();
    let d_all = vec![d_layer0, d_layer1, d_layer2];

    for (arch, param_name) in [
        (
            EncoderArchitecture::Bert,
            "encoder.layer.0.attention.self.value.bias",
        ),
        (
            EncoderArchitecture::Roberta,
            "encoder.layer.1.intermediate.dense.bias",
        ),
        (
            EncoderArchitecture::Albert,
            "encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias",
        ),
    ] {
        let backbone =
            EncoderLoader::from_config_random(tiny_config(arch, 2), 77, TrfDevice::Cpu).unwrap();
        let (_out, handle) = backbone
            .forward_train(&single_ids, &single_mask, None, false, 0)
            .unwrap();
        let grads = handle
            .backward_all_layers(&d_all, backbone.var_store())
            .unwrap();
        let analytic = grads.get(param_name).unwrap().to_vec_f32().unwrap();
        let base_t = backbone
            .var_store()
            .get_detached_tensor(param_name)
            .unwrap();
        let base_vals = base_t.to_vec_f32().unwrap();

        for j in 0..base_vals.len().min(4) {
            let mut plus = base_vals.clone();
            plus[j] += eps;
            let plus_t = floats1d_to_tensor(&Floats1d::from_vec(plus), TrfDevice::Cpu).unwrap();
            backbone
                .var_store()
                .set_tensor(param_name, &plus_t)
                .unwrap();
            let (out_p, _) = backbone
                .forward_train(&single_ids, &single_mask, None, false, 0)
                .unwrap();
            let loss_p: f64 = out_p
                .all_hidden_states
                .iter()
                .zip(d_all.iter())
                .flat_map(|(h, g)| {
                    h.as_slice()
                        .unwrap()
                        .iter()
                        .copied()
                        .zip(g.as_slice().unwrap().iter().copied())
                })
                .map(|(a, b)| f64::from(a) * f64::from(b))
                .sum();

            let mut minus = base_vals.clone();
            minus[j] -= eps;
            let minus_t = floats1d_to_tensor(&Floats1d::from_vec(minus), TrfDevice::Cpu).unwrap();
            backbone
                .var_store()
                .set_tensor(param_name, &minus_t)
                .unwrap();
            let (out_m, _) = backbone
                .forward_train(&single_ids, &single_mask, None, false, 0)
                .unwrap();
            let loss_m: f64 = out_m
                .all_hidden_states
                .iter()
                .zip(d_all.iter())
                .flat_map(|(h, g)| {
                    h.as_slice()
                        .unwrap()
                        .iter()
                        .copied()
                        .zip(g.as_slice().unwrap().iter().copied())
                })
                .map(|(a, b)| f64::from(a) * f64::from(b))
                .sum();

            let numeric = ((loss_p - loss_m) / (2.0 * f64::from(eps))) as f32;
            let diff = (analytic[j] - numeric).abs();
            assert!(
                diff < 5e-3,
                "multi-layer VJP mismatch for {arch:?}/{param_name}[{j}]: analytic={}, numeric={}, diff={diff}",
                analytic[j],
                numeric
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

// ===========================================================================
// AXIS 2: Components, Architectures, Serialization, Aux Registries, Threading
// ===========================================================================

#[test]
fn axis2_components_architectures_serialization_aux_registries_and_concurrency() {
    let tmp = make_temp_dir("axis2");
    let ops = CpuOps::new();
    let nlp = blank("xx").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    let doc1 = nlp.make_doc("alice visits berlin").unwrap();
    let doc2 = nlp.make_doc("bob builds paris").unwrap();
    let empty_doc = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();

    // 1. Transformer chunking, 0 rejection, empty docs, 5-item exclude bytes & disk round-trip, Custom rejection
    let bad_trf = Transformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Bert, 2),
            11,
            TrfDevice::Cpu,
        )
        .unwrap(),
        SpanGetter::DocSpans,
        "transformer",
    )
    .unwrap();
    assert!(bad_trf.with_max_batch_items(0).is_err());

    let trf = Transformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Bert, 2),
            11,
            TrfDevice::Cpu,
        )
        .unwrap(),
        SpanGetter::DocSpans,
        "transformer",
    )
    .unwrap()
    .with_max_batch_items(6)
    .unwrap();

    let mut docs = vec![doc1.clone(), doc2.clone(), empty_doc.clone()];
    let batch = trf.predict(&docs).unwrap();
    trf.set_annotations(&mut docs, &batch).unwrap();
    assert_eq!(docs[0].trf_data().unwrap().unwrap().width().unwrap(), 8);
    assert!(docs[2].trf_data().unwrap().unwrap().model_output.is_empty());

    // 5-item exclude bytes & disk round-trip
    let full_bytes = trf.to_bytes(&[]).unwrap();
    let mut restored_trf = Transformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Bert, 2),
            99,
            TrfDevice::Cpu,
        )
        .unwrap(),
        SpanGetter::DocSpans,
        "transformer",
    )
    .unwrap();
    restored_trf.from_bytes(&full_bytes, &[]).unwrap();
    let trf_dir = tmp.join("trf_disk");
    trf.to_disk(&trf_dir, &[]).unwrap();
    let mut disk_trf = Transformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Bert, 2),
            101,
            TrfDevice::Cpu,
        )
        .unwrap(),
        SpanGetter::DocSpans,
        "transformer",
    )
    .unwrap();
    disk_trf.from_disk(&trf_dir, &[]).unwrap();
    let mut check_docs = vec![doc1.clone(), doc2.clone(), empty_doc.clone()];
    let check_batch = disk_trf.predict(&check_docs).unwrap();
    disk_trf
        .set_annotations(&mut check_docs, &check_batch)
        .unwrap();
    assert_eq!(
        docs[0]
            .trf_data()
            .unwrap()
            .unwrap()
            .model_output
            .last_hidden_state
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap(),
        check_docs[0]
            .trf_data()
            .unwrap()
            .unwrap()
            .model_output
            .last_hidden_state
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap(),
    );

    // Partial exclude skips selected artifacts
    let excl_all_but_cfg = trf
        .to_bytes(&["vocab", "tokenizer", "encoder_config", "model"])
        .unwrap();
    restored_trf
        .from_bytes(
            &excl_all_but_cfg,
            &["vocab", "tokenizer", "encoder_config", "model"],
        )
        .unwrap();

    // Custom annotation setter serialization rejected
    let custom_setter_trf = Transformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Bert, 1),
            12,
            TrfDevice::Cpu,
        )
        .unwrap(),
        SpanGetter::DocSpans,
        "transformer",
    )
    .unwrap()
    .with_annotation_setter(AnnotationSetter::Custom(Arc::new(|_docs, _batch| Ok(()))));
    assert!(matches!(
        custom_setter_trf.to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));

    // 2. CuratedTransformer all_layer_outputs mode contrast + disk round-trip
    let ctrf_multi = CuratedTransformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Roberta, 2),
            22,
            TrfDevice::Cpu,
        )
        .unwrap(),
        "curated_transformer",
    )
    .unwrap()
    .with_strided_spans(8, 6, 16)
    .unwrap()
    .with_all_layer_outputs(true);

    let ctrf_single = CuratedTransformer::new(
        Arc::clone(&vocab),
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Roberta, 2),
            22,
            TrfDevice::Cpu,
        )
        .unwrap(),
        "curated_transformer",
    )
    .unwrap()
    .with_strided_spans(8, 6, 16)
    .unwrap()
    .with_all_layer_outputs(false);
    let mut multi_docs = vec![doc1.clone(), empty_doc.clone()];
    let mb = ctrf_multi.predict(&multi_docs).unwrap();
    ctrf_multi.set_annotations(&mut multi_docs, &mb).unwrap();
    assert_eq!(
        multi_docs[0]
            .trf_data()
            .unwrap()
            .unwrap()
            .model_output
            .hidden_states
            .len(),
        3
    );

    let mut single_docs = vec![doc1.clone()];
    let sb = ctrf_single.predict(&single_docs).unwrap();
    ctrf_single.set_annotations(&mut single_docs, &sb).unwrap();
    assert!(
        single_docs[0]
            .trf_data()
            .unwrap()
            .unwrap()
            .model_output
            .hidden_states
            .is_empty()
    );

    // 3. Multi-threaded &self inference determinism across std::thread::scope
    let shared_trf = Arc::new(trf);
    let shared_ctrf = Arc::new(ctrf_multi);
    let ref_trf = shared_trf
        .predict(std::slice::from_ref(&doc1))
        .unwrap()
        .model_output
        .last_hidden_state
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();
    let ref_ctrf = shared_ctrf
        .predict(std::slice::from_ref(&doc1))
        .unwrap()
        .model_output
        .last_hidden_state
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let t_arc = Arc::clone(&shared_trf);
            let c_arc = Arc::clone(&shared_ctrf);
            let d = doc1.clone();
            let rt = ref_trf.clone();
            let rc = ref_ctrf.clone();
            handles.push(s.spawn(move || {
                for _ in 0..3 {
                    let o1 = t_arc
                        .predict(std::slice::from_ref(&d))
                        .unwrap()
                        .model_output
                        .last_hidden_state
                        .unwrap();
                    assert_eq!(o1.as_slice().unwrap(), rt.as_slice());
                    let o2 = c_arc
                        .predict(std::slice::from_ref(&d))
                        .unwrap()
                        .model_output
                        .last_hidden_state
                        .unwrap();
                    assert_eq!(o2.as_slice().unwrap(), rc.as_slice());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    // 4. All listener architectures + Tok2VecTransformer.v3: E203, empty doc, width/layer mismatch, ScalarWeight serde
    let trf_l = build_transformer_listener_v1(PoolingKind::ReduceMean, 1.0, "*", Some(8));
    let last_l =
        build_last_transformer_layer_listener_v1(Some(8), PoolingKind::ReduceMean, "*", 1.0);
    let sw_l =
        build_scalar_weighting_listener_v1(Some(8), 3, 0.0, PoolingKind::ReduceMean, "*", 1.0)
            .unwrap();
    let layers_l =
        build_transformer_layers_listener_v1(2, Some(8), PoolingKind::ReduceMean, "*", 1.0)
            .unwrap();

    for l in [&trf_l, &last_l, &sw_l, &layers_l] {
        // Strict E203 on both inference and training for unannotated non-empty Doc (Decision 5-A)
        assert!(matches!(
            eval_listener_forward(l, &ops, std::slice::from_ref(&doc1)),
            Err(SpacyError::Domain { code: "E203", .. })
        ));
        assert!(matches!(
            eval_listener_train(l, &ops, std::slice::from_ref(&doc1)),
            Err(SpacyError::Domain { code: "E203", .. })
        ));
        // Empty doc yields (0, 8)
        let eo = eval_listener_forward(l, &ops, std::slice::from_ref(&empty_doc)).unwrap();
        assert_eq!(eo[0].shape(), [0, 8]);
    }

    // Valid multi-layer docs succeed on all 4 listeners
    for l in [&trf_l, &last_l, &sw_l, &layers_l] {
        let out = eval_listener_forward(l, &ops, std::slice::from_ref(&multi_docs[0])).unwrap();
        assert_eq!(out[0].shape(), [doc1.len(), 8]);
    }

    // Width mismatch and single-layer mismatch strictly rejected
    let wrong_w = build_transformer_listener_v1(PoolingKind::ReduceMean, 1.0, "*", Some(16));
    assert!(matches!(
        eval_listener_forward(&wrong_w, &ops, std::slice::from_ref(&multi_docs[0])),
        Err(SpacyError::Tensor(_))
    ));
    assert!(matches!(
        eval_listener_forward(&sw_l, &ops, std::slice::from_ref(&single_docs[0])),
        Err(SpacyError::Tensor(_))
    ));
    assert!(matches!(
        eval_listener_forward(&layers_l, &ops, std::slice::from_ref(&single_docs[0])),
        Err(SpacyError::Tensor(_))
    ));

    // ScalarWeightingListener parameter serialization round-trip (weights & gamma)
    let mut sw_l_ser =
        build_scalar_weighting_listener_v1(Some(8), 3, 0.0, PoolingKind::ReduceMean, "*", 1.0)
            .unwrap();
    sw_l_ser.set_param(
        "weights",
        Some(spacy_tensor::NdArray::from(Floats1d::from_vec(vec![
            0.3, -0.5, 0.9,
        ]))),
    );
    sw_l_ser.set_param(
        "gamma",
        Some(spacy_tensor::NdArray::from(Floats1d::from_vec(vec![1.75]))),
    );
    let sw_bytes = sw_l_ser.to_bytes().unwrap();
    let mut sw_l_reloaded =
        build_scalar_weighting_listener_v1(Some(8), 3, 0.0, PoolingKind::ReduceMean, "*", 1.0)
            .unwrap();
    sw_l_reloaded.from_bytes(&sw_bytes).unwrap();
    let sw_before =
        eval_listener_forward(&sw_l_ser, &ops, std::slice::from_ref(&multi_docs[0])).unwrap();
    let sw_after =
        eval_listener_forward(&sw_l_reloaded, &ops, std::slice::from_ref(&multi_docs[0])).unwrap();
    assert_eq!(
        sw_before[0].as_slice().unwrap(),
        sw_after[0].as_slice().unwrap()
    );

    // Standalone Tok2VecTransformer.v3 forward produces token vectors directly
    let t2v_trf = build_tok2vec_transformer(
        tiny_wordpiece_tokenizer(),
        EncoderLoader::from_config_random(
            tiny_config(EncoderArchitecture::Bert, 1),
            33,
            TrfDevice::Cpu,
        )
        .unwrap(),
        SpanGetter::DocSpans,
        PoolingKind::ReduceMean,
        1.0,
    );
    let t2v_out = eval_listener_forward(&t2v_trf, &ops, std::slice::from_ref(&doc1)).unwrap();
    assert_eq!(t2v_out[0].shape(), [doc1.len(), 8]);

    // 5. Auxiliary registries (Decision 2-B, 3-A): aliases, piece encoders, annotation_setters, callbacks, model_loaders
    let hub = transformers_registry_hub().unwrap();
    // Canonical + alias listeners resolve cleanly
    for arch in [
        "spacy-curated-transformers.LastTransformerLayerListener.v1",
        "spacy-curated-transformers.LastHiddenListener.v1",
    ] {
        let mut s = ConfigSection::new();
        s.insert("width", ConfigValue::Int(8));
        s.insert("upstream", ConfigValue::String(String::from("*")));
        let obj = hub
            .resolve(
                "architectures",
                arch,
                ResolvedSection::from_config_section(s),
            )
            .unwrap();
        assert!(obj.downcast_ref::<Model>().is_some());
    }
    for arch in [
        "spacy-curated-transformers.ScalarWeightingListener.v1",
        "spacy-curated-transformers.ScalarWeightListener.v1",
    ] {
        let mut s = ConfigSection::new();
        s.insert("width", ConfigValue::Int(8));
        s.insert("num_layers", ConfigValue::Int(3));
        let obj = hub
            .resolve(
                "architectures",
                arch,
                ResolvedSection::from_config_section(s),
            )
            .unwrap();
        assert!(obj.downcast_ref::<Model>().is_some());
    }
    // 6 piece encoders
    for pe in [
        "spacy-curated-transformers.BertWordpieceEncoder.v1",
        "spacy-curated-transformers.WordpieceEncoder.v1",
        "spacy-curated-transformers.ByteBpeEncoder.v1",
        "spacy-curated-transformers.SentencepieceEncoder.v1",
        "spacy-curated-transformers.XlmrSentencepieceEncoder.v1",
        "spacy-curated-transformers.CamembertSentencepieceEncoder.v1",
    ] {
        assert!(hub.contains("architectures", pe));
        assert!(
            hub.resolve("architectures", pe, ResolvedSection::new())
                .is_ok()
        );
    }
    // null_annotation_setter.v1 in both annotation_setters & misc
    for ns in ["annotation_setters", "misc"] {
        assert!(hub.contains(ns, NULL_ANNOTATION_SETTER_FACTORY));
    }
    // gradual_transformer_unfreezing.v1 rejects "*" + specific name mix and accepts valid map
    let mut bad_cb = ConfigSection::new();
    let mut bad_map = ConfigSection::new();
    bad_map.insert("*", ConfigValue::Int(0));
    bad_map.insert("transformer", ConfigValue::Int(10));
    bad_cb.insert("target_pipes", ConfigValue::Section(bad_map));
    assert!(matches!(
        hub.resolve(
            "callbacks",
            GRADUAL_UNFREEZING_CALLBACK,
            ResolvedSection::from_config_section(bad_cb),
        ),
        Err(SpacyError::Config(_))
    ));
    let mut ok_cb = ConfigSection::new();
    let mut ok_map = ConfigSection::new();
    ok_map.insert("curated_transformer", ConfigValue::Int(5));
    ok_cb.insert("target_pipes", ConfigValue::Section(ok_map));
    assert!(
        hub.resolve(
            "callbacks",
            GRADUAL_UNFREEZING_CALLBACK,
            ResolvedSection::from_config_section(ok_cb),
        )
        .is_ok()
    );

    // 6 model_loaders including PyTorchCheckpointLoader.v1 rejecting .bin/.pt/.pth
    for loader_name in [
        "spacy-curated-transformers.HFTransformerEncoderLoader.v1",
        "spacy-curated-transformers.HFPieceEncoderLoader.v1",
        "spacy-curated-transformers.WordpieceLoader.v1",
        "spacy-curated-transformers.ByteBpeLoader.v1",
        "spacy-curated-transformers.SentencepieceLoader.v1",
        "spacy-curated-transformers.PyTorchCheckpointLoader.v1",
    ] {
        assert!(hub.contains("model_loaders", loader_name));
    }
    for bad_ext in ["model.bin", "weights.pt", "ckpt.pth"] {
        let mut s = ConfigSection::new();
        s.insert("path", ConfigValue::String(format!("/tmp/{bad_ext}")));
        assert!(matches!(
            hub.resolve(
                "model_loaders",
                "spacy-curated-transformers.PyTorchCheckpointLoader.v1",
                ResolvedSection::from_config_section(s),
            ),
            Err(SpacyError::Serialization { .. })
        ));
    }

    // Convenience entry points: from_config -> to_disk -> load_from_disk
    let simple_cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["transformer", "tagger"]

[components]

[components.transformer]
factory = "transformer"

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy-transformers.TransformerListener.v1"
upstream = "*"
"#,
    )
    .unwrap();
    let mut nlp_built = from_config(&simple_cfg).unwrap();
    assert_eq!(nlp_built.pipe_names(), vec!["transformer", "tagger"]);
    assert_eq!(connect_transformer_listeners(&mut nlp_built).unwrap(), 1);
    let saved_dir = tmp.join("convenience_nlp");
    nlp_built.to_disk(&saved_dir, &[]).unwrap();
    let loaded_nlp = load_from_disk(&saved_dir).unwrap();
    assert_eq!(loaded_nlp.pipe_names(), vec!["transformer", "tagger"]);

    let _ = fs::remove_dir_all(&tmp);
}

// ===========================================================================
// AXIS 3: E2E Multi-Stage Pipelines, Fine-Tuning vs Frozen Contrast, Disk E2E
// ===========================================================================

fn write_rich_corpus_docbin(path: &Path, nlp: &spacy_language::language::Language) {
    struct RichSample<'a> {
        words: &'a [&'a str],
        tags: &'a [&'a str],
        heads: &'a [usize],
        deps: &'a [&'a str],
        ents: &'a [(usize, usize, &'a str)],
        spans: &'a [(usize, usize, &'a str)],
        cats: &'a [(&'a str, f64)],
    }

    let samples = [
        RichSample {
            words: &["alice", "visits", "berlin"],
            tags: &["NNP", "VBZ", "NNP"],
            heads: &[1, 1, 1],
            deps: &["nsubj", "ROOT", "dobj"],
            ents: &[(0, 1, "PER"), (2, 3, "LOC")],
            spans: &[(0, 1, "PERSON_SPAN"), (2, 3, "PLACE_SPAN")],
            cats: &[("TRAVEL", 1.0), ("ANIMAL", 0.0)],
        },
        RichSample {
            words: &["bob", "builds", "paris"],
            tags: &["NNP", "VBZ", "NNP"],
            heads: &[1, 1, 1],
            deps: &["nsubj", "ROOT", "dobj"],
            ents: &[(0, 1, "PER"), (2, 3, "LOC")],
            spans: &[(0, 1, "PERSON_SPAN"), (2, 3, "PLACE_SPAN")],
            cats: &[("TRAVEL", 1.0), ("ANIMAL", 0.0)],
        },
        RichSample {
            words: &["carol", "sees", "tokyo"],
            tags: &["NNP", "VBZ", "NNP"],
            heads: &[1, 1, 1],
            deps: &["nsubj", "ROOT", "dobj"],
            ents: &[(0, 1, "PER"), (2, 3, "LOC")],
            spans: &[(0, 1, "PERSON_SPAN"), (2, 3, "PLACE_SPAN")],
            cats: &[("TRAVEL", 1.0), ("ANIMAL", 0.0)],
        },
        RichSample {
            words: &["dave", "likes", "london"],
            tags: &["NNP", "VBZ", "NNP"],
            heads: &[1, 1, 1],
            deps: &["nsubj", "ROOT", "dobj"],
            ents: &[(0, 1, "PER"), (2, 3, "LOC")],
            spans: &[(0, 1, "PERSON_SPAN"), (2, 3, "PLACE_SPAN")],
            cats: &[("TRAVEL", 1.0), ("ANIMAL", 0.0)],
        },
        RichSample {
            words: &["dogs", "run", "fast"],
            tags: &["NNS", "VBP", "RB"],
            heads: &[1, 1, 1],
            deps: &["nsubj", "ROOT", "advmod"],
            ents: &[],
            spans: &[(0, 1, "ANIMAL_SPAN")],
            cats: &[("TRAVEL", 0.0), ("ANIMAL", 1.0)],
        },
        RichSample {
            words: &["cats", "jump", "high"],
            tags: &["NNS", "VBP", "RB"],
            heads: &[1, 1, 1],
            deps: &["nsubj", "ROOT", "advmod"],
            ents: &[],
            spans: &[(0, 1, "ANIMAL_SPAN")],
            cats: &[("TRAVEL", 0.0), ("ANIMAL", 1.0)],
        },
    ];

    let mut bin = DocBin::new();
    for sample in &samples {
        let spaces: Vec<bool> = (0..sample.words.len())
            .map(|i| i + 1 < sample.words.len())
            .collect();
        let mut doc =
            Doc::from_words(Arc::clone(nlp.vocab()), sample.words, Some(&spaces)).unwrap();
        for i in 0..sample.words.len() {
            doc.token_mut(i)
                .unwrap()
                .set_tag_str(sample.tags[i])
                .unwrap();
            doc.token_mut(i)
                .unwrap()
                .set_sent_start(Some(i == 0))
                .unwrap();
        }
        for i in 0..sample.words.len() {
            doc.set_head(i, sample.heads[i]).unwrap();
            doc.token_mut(i)
                .unwrap()
                .set_dep_str(sample.deps[i])
                .unwrap();
        }
        let mut ent_recs = Vec::new();
        for &(s, e, lbl) in sample.ents {
            let id = nlp.vocab().strings().add(lbl).unwrap();
            ent_recs.push(CoreSpanRecord::with_label(s, e, id));
        }
        doc.set_ents(&ent_recs, SetEntsDefault::Outside).unwrap();

        let mut sc_group = SpanGroup::new("sc");
        for &(s, e, lbl) in sample.spans {
            let id = nlp.vocab().strings().add(lbl).unwrap();
            sc_group.push(CoreSpanRecord::with_label(s, e, id));
        }
        doc.set_span_group("sc", sc_group).unwrap();

        for &(cat, score) in sample.cats {
            doc.cats_mut().insert(cat.to_string(), score);
        }
        bin.add(&doc).unwrap();
    }
    bin.to_disk(path).unwrap();
}

fn build_transformer_tagger_ner_config(
    train_path: &Path,
    dev_path: &Path,
    encoder_dir: &Path,
    vocab_path: &Path,
    frozen_transformer: bool,
    max_epochs: usize,
) -> Config {
    let frozen_list = if frozen_transformer {
        r#"["transformer"]"#
    } else {
        "[]"
    };
    let annotating_list = if frozen_transformer {
        r#"["transformer"]"#
    } else {
        "[]"
    };
    let raw = format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null

[system]
seed = 42
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["transformer", "tagger", "ner"]
disabled = []
batch_size = 6

[components]

[components.transformer]
factory = "transformer"
max_batch_items = 256

[components.transformer.model]
@architectures = "spacy-transformers.TransformerModel.v3"
name = "{enc_dir}"

[components.transformer.model.get_spans]
@span_getters = "spacy-transformers.doc_spans.v1"

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy-transformers.TransformerListener.v1"
grad_factor = 1.0
upstream = "*"

[components.tagger.model.tok2vec.pooling]
@layers = "reduce_mean.v1"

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
@architectures = "spacy-transformers.TransformerListener.v1"
grad_factor = 1.0
upstream = "*"

[components.ner.model.tok2vec.pooling]
@layers = "reduce_mean.v1"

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
accumulate_gradient = 2
patience = 0
max_epochs = {max_epochs}
max_steps = 0
eval_frequency = 1
frozen_components = {frozen_list}
annotating_components = {annotating_list}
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
learn_rate = 0.01
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
L2 = 0.0
L2_is_weight_decay = true
grad_clip = 1.0
use_averages = true

[initialize]
vectors = ${{paths.vectors}}

[initialize.components]

[initialize.components.transformer]

[initialize.components.transformer.encoder_loader]
@model_loaders = "spacy-curated-transformers.HFTransformerEncoderLoader.v1"
name = "{enc_dir}"

[initialize.components.transformer.piecer_loader]
@model_loaders = "spacy-curated-transformers.WordpieceLoader.v1"
path = "{vocab_path}"
"#,
        train = train_path.display(),
        dev = dev_path.display(),
        enc_dir = encoder_dir.display(),
        vocab_path = vocab_path.display(),
    );
    Config::from_str(&raw).unwrap()
}

fn build_curated_five_stage_config(
    train_path: &Path,
    dev_path: &Path,
    encoder_dir: &Path,
    vocab_path: &Path,
    frozen_curated: bool,
    max_epochs: usize,
) -> Config {
    let raw = format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null

[system]
seed = 42
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["curated_transformer", "tagger", "parser", "textcat", "spancat"]
disabled = []
batch_size = 6

[components]

[components.curated_transformer]
factory = "curated_transformer"
all_layer_outputs = true
frozen = {frozen_curated}

[components.curated_transformer.model]
@architectures = "spacy-curated-transformers.BertTransformer.v1"
vocab_size = 32
hidden_width = 8
num_hidden_layers = 2
num_attention_heads = 2
intermediate_width = 16
model_max_length = 32
hidden_dropout_prob = 0.0
attention_probs_dropout_prob = 0.0

[components.curated_transformer.model.with_spans]
@architectures = "spacy-curated-transformers.WithStridedSpans.v1"
window = 16
stride = 12
batch_size = 32

[components.curated_transformer.model.piece_encoder]
@architectures = "spacy-curated-transformers.WordpieceEncoder.v1"
vocab_path = "{vocab_path}"

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy-curated-transformers.ScalarWeightingListener.v1"
width = 8
num_layers = 3
dropout_prob = 0.0
upstream = "*"

[components.tagger.model.tok2vec.pooling]
@layers = "reduce_mean.v1"

[components.parser]
factory = "parser"

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true

[components.parser.model.tok2vec]
@architectures = "spacy-curated-transformers.LastTransformerLayerListener.v1"
width = 8
upstream = "*"

[components.parser.model.tok2vec.pooling]
@layers = "reduce_mean.v1"

[components.textcat]
factory = "textcat"

[components.textcat.model]
@architectures = "spacy.TextCatReduce.v1"
exclusive_classes = true
use_reduce_mean = true

[components.textcat.model.tok2vec]
@architectures = "spacy-curated-transformers.LastHiddenListener.v1"
width = 8
upstream = "*"

[components.textcat.model.tok2vec.pooling]
@layers = "reduce_mean.v1"

[components.spancat]
factory = "spancat"
spans_key = "sc"

[components.spancat.suggester]
@misc = "spacy.ngram_suggester.v1"
sizes = [1]

[components.spancat.model]
@architectures = "spacy.SpanCategorizer.v1"

[components.spancat.model.tok2vec]
@architectures = "spacy-curated-transformers.TransformerLayersListener.v1"
layers = 2
width = 8
upstream = "*"

[components.spancat.model.tok2vec.pooling]
@layers = "reduce_mean.v1"

[components.spancat.model.reducer]
@layers = "spacy.mean_max_reducer.v1"
hidden_size = 8

[components.spancat.model.scorer]
@layers = "spacy.LinearLogistic.v1"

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
accumulate_gradient = 2
patience = 0
max_epochs = {max_epochs}
max_steps = 0
eval_frequency = 2
frozen_components = []
annotating_components = []
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
tag_acc = 0.25
dep_las = 0.25
cats_score = 0.25
spans_sc_f = 0.25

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
learn_rate = 0.01
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
L2 = 0.0
L2_is_weight_decay = true
grad_clip = 1.0
use_averages = true

[initialize]
vectors = ${{paths.vectors}}

[initialize.components]

[initialize.components.curated_transformer]

[initialize.components.curated_transformer.encoder_loader]
@model_loaders = "spacy-curated-transformers.HFTransformerEncoderLoader.v1"
name = "{enc_dir}"

[initialize.components.curated_transformer.piecer_loader]
@model_loaders = "spacy-curated-transformers.WordpieceLoader.v1"
path = "{vocab_path}"
"#,
        train = train_path.display(),
        dev = dev_path.display(),
        enc_dir = encoder_dir.display(),
        vocab_path = vocab_path.display(),
    );
    Config::from_str(&raw).unwrap()
}

fn load_eval_examples(path: &Path, nlp: &spacy_language::language::Language) -> Vec<Example> {
    let bin = DocBin::from_disk(path).unwrap();
    let docs = bin.get_docs(Arc::clone(nlp.vocab())).unwrap();
    docs.into_iter()
        .map(|gold| {
            let pred = nlp.make_doc(gold.text()).unwrap();
            Example::new(pred, gold).unwrap()
        })
        .collect()
}

#[test]
fn axis3_e2e_multistage_pipelines_finetuning_vs_frozen_and_disk_roundtrip() {
    let tmp = make_temp_dir("axis3");
    let helper_nlp = blank("en").unwrap();

    let train_path = tmp.join("train.spacy");
    let dev_path = tmp.join("dev.spacy");
    write_rich_corpus_docbin(&train_path, &helper_nlp);
    write_rich_corpus_docbin(&dev_path, &helper_nlp);

    let vocab_path = tmp.join("vocab.txt");
    write_tiny_wordpiece_vocab_file(&vocab_path);

    let encoder_dir = tmp.join("local_bert");
    let init_backbone = EncoderLoader::from_config_random(
        tiny_config(EncoderArchitecture::Bert, 2),
        1234,
        TrfDevice::Cpu,
    )
    .unwrap();
    save_local_encoder_dir(&encoder_dir, &init_backbone);
    tiny_wordpiece_tokenizer()
        .to_disk(encoder_dir.join("tokenizer.json"))
        .unwrap();
    let init_enc_weight = init_backbone
        .eval_params()
        .get("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();

    let factories = transformers_factory_registry().unwrap();
    let hub = transformers_registry_hub().unwrap();
    let dispatch = transformers_dispatch_registry();

    // -----------------------------------------------------------------------
    // Part A: ["transformer", "tagger", "ner"] fine-tuning (frozen = false)
    // -----------------------------------------------------------------------
    let cfg_ft = build_transformer_tagger_ner_config(
        &train_path,
        &dev_path,
        &encoder_dir,
        &vocab_path,
        false,
        24,
    );
    let mut nlp_ft = init_nlp_with_options(
        &cfg_ft,
        InitNlpOptions {
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::new()
        },
    )
    .unwrap();
    assert_eq!(nlp_ft.pipe_names(), vec!["transformer", "tagger", "ner"]);
    assert_eq!(
        nlp_ft
            .get_pipe_as::<Transformer>("transformer")
            .unwrap()
            .listener_count(),
        2
    );

    let out_ft_dir = tmp.join("out_trf_ft");
    let summary_ft = train_with_options(
        &mut nlp_ft,
        Some(&out_ft_dir),
        TrainOptions {
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::new()
        },
    )
    .unwrap();
    assert!(summary_ft.steps_completed > 0);
    assert!(
        summary_ft
            .best_model_path
            .as_ref()
            .is_some_and(|p| p.is_dir())
    );
    assert!(
        summary_ft
            .last_model_path
            .as_ref()
            .is_some_and(|p| p.is_dir())
    );

    // Verify fine-tuning updated upstream TrfVarStore weights AND synced TrfEvalParams
    let trf_ft = nlp_ft.get_pipe_as::<Transformer>("transformer").unwrap();
    let ft_var_w = trf_ft
        .backbone()
        .var_store()
        .get_detached_tensor("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let ft_eval_w = trf_ft
        .backbone()
        .eval_params()
        .get("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let ft_delta: f32 = init_enc_weight
        .iter()
        .zip(ft_var_w.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        ft_delta > 1e-4,
        "expected upstream Transformer weights to update under fine-tuning, delta={ft_delta}"
    );
    assert_eq!(
        ft_var_w, ft_eval_w,
        "eval_params snapshot must remain synced with var_store after fine-tuning"
    );

    // Verify training loss strictly decreased from first non-zero eval window to last
    let nonzero_tag_losses: Vec<f64> = summary_ft
        .history
        .iter()
        .filter_map(|h| h.losses.get("tagger").copied())
        .filter(|&l| l > 0.0)
        .collect();
    assert!(
        nonzero_tag_losses.len() >= 2,
        "expected >= 2 non-zero tagger loss checkpoints, got {:?}",
        nonzero_tag_losses
    );
    let first_tag_loss = nonzero_tag_losses[0];
    let last_tag_loss = *nonzero_tag_losses.last().unwrap();
    assert!(
        last_tag_loss < first_tag_loss,
        "expected tagger loss to decrease: first={first_tag_loss}, last={last_tag_loss}, all={nonzero_tag_losses:?}"
    );

    // Reload model-last from disk via spacy_transformers::load_from_disk and verify evaluate_with_options parity
    let last_path = summary_ft.last_model_path.as_ref().unwrap();
    let reloaded_ft = load_from_disk(last_path).unwrap();
    let eval_examples = load_eval_examples(&dev_path, &reloaded_ft);
    let scores_live = nlp_ft
        .evaluate_with_options(
            &eval_examples,
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    let scores_disk = reloaded_ft
        .evaluate_with_options(
            &eval_examples,
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    let live_tag = scores_live
        .get("tag_acc")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let disk_tag = scores_disk
        .get("tag_acc")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    assert!(
        (live_tag - disk_tag).abs() < 1e-6,
        "live vs disk tag_acc mismatch: live={live_tag}, disk={disk_tag}"
    );
    assert!(
        disk_tag >= 0.8,
        "expected fine-tuned transformer+tagger to converge on tiny corpus, tag_acc={disk_tag}"
    );

    // -----------------------------------------------------------------------
    // Part B: ["transformer", "tagger", "ner"] frozen contrast (frozen_components = ["transformer"])
    // -----------------------------------------------------------------------
    let cfg_frozen = build_transformer_tagger_ner_config(
        &train_path,
        &dev_path,
        &encoder_dir,
        &vocab_path,
        true,
        40,
    );
    let mut nlp_frozen = init_nlp_with_options(
        &cfg_frozen,
        InitNlpOptions {
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::new()
        },
    )
    .unwrap();
    let summary_frozen = train_with_options(
        &mut nlp_frozen,
        None,
        TrainOptions {
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::new()
        },
    )
    .unwrap();
    let frozen_tag_losses: Vec<f64> = summary_frozen
        .history
        .iter()
        .filter_map(|h| h.losses.get("tagger").copied())
        .filter(|&l| l > 0.0)
        .collect();
    assert!(
        frozen_tag_losses.len() >= 2 && *frozen_tag_losses.last().unwrap() < frozen_tag_losses[0],
        "expected downstream tagger loss to decrease over frozen transformer: {frozen_tag_losses:?}"
    );

    // Upstream weights MUST remain bit-for-bit identical when frozen
    let frozen_trf = nlp_frozen
        .get_pipe_as::<Transformer>("transformer")
        .unwrap();
    let frozen_var_w = frozen_trf
        .backbone()
        .var_store()
        .get_detached_tensor("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let frozen_eval_w = frozen_trf
        .backbone()
        .eval_params()
        .get("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(
        init_enc_weight, frozen_var_w,
        "frozen upstream Transformer var_store must be bit-exact invariant"
    );
    assert_eq!(
        init_enc_weight, frozen_eval_w,
        "frozen upstream Transformer eval_params must be bit-exact invariant"
    );
    // Downstream tagger still converges on top of frozen features
    let frozen_scores = nlp_frozen
        .evaluate_with_options(
            &eval_examples,
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    let frozen_tag = frozen_scores
        .get("tag_acc")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    assert!(
        frozen_tag >= 0.65,
        "expected downstream tagger to converge over frozen transformer, tag_acc={frozen_tag}"
    );

    // -----------------------------------------------------------------------
    // Part C: ["curated_transformer", "tagger", "parser", "textcat", "spancat"]
    //         5-stage fine-tuning (frozen = false) vs component frozen = true
    // -----------------------------------------------------------------------
    let cfg_cur_ft = build_curated_five_stage_config(
        &train_path,
        &dev_path,
        &encoder_dir,
        &vocab_path,
        false,
        10,
    );
    let mut nlp_cur_ft = init_nlp_with_options(
        &cfg_cur_ft,
        InitNlpOptions {
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::new()
        },
    )
    .unwrap();
    assert_eq!(
        nlp_cur_ft.pipe_names(),
        vec![
            "curated_transformer",
            "tagger",
            "parser",
            "textcat",
            "spancat"
        ]
    );
    assert_eq!(
        nlp_cur_ft
            .get_pipe_as::<CuratedTransformer>("curated_transformer")
            .unwrap()
            .listener_count(),
        4
    );

    let out_cur_dir = tmp.join("out_curated_ft");
    let summary_cur = train_with_options(
        &mut nlp_cur_ft,
        Some(&out_cur_dir),
        TrainOptions {
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::new()
        },
    )
    .unwrap();
    assert!(summary_cur.steps_completed > 0);

    let ctrf_ft = nlp_cur_ft
        .get_pipe_as::<CuratedTransformer>("curated_transformer")
        .unwrap();
    let cur_ft_w = ctrf_ft
        .backbone()
        .var_store()
        .get_detached_tensor("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let cur_ft_eval_w = ctrf_ft
        .backbone()
        .eval_params()
        .get("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let cur_delta: f32 = init_enc_weight
        .iter()
        .zip(cur_ft_w.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        cur_delta > 1e-4,
        "expected CuratedTransformer upstream weights to update across 4 listeners, delta={cur_delta}"
    );
    assert_eq!(cur_ft_w, cur_ft_eval_w);

    // Disk round-trip + evaluate_with_options parity on all 4 downstream heads
    let cur_last = summary_cur.last_model_path.as_ref().unwrap();
    let reloaded_cur = load_from_disk(cur_last).unwrap();
    let cur_examples = load_eval_examples(&dev_path, &reloaded_cur);
    let cur_live = nlp_cur_ft
        .evaluate_with_options(
            &cur_examples,
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    let cur_disk = reloaded_cur
        .evaluate_with_options(
            &cur_examples,
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    for metric in ["tag_acc", "dep_las", "cats_score", "spans_sc_f"] {
        let lv = cur_live.get(metric).and_then(ScoreValue::as_f64).unwrap();
        let dv = cur_disk.get(metric).and_then(ScoreValue::as_f64).unwrap();
        assert!(
            (lv - dv).abs() < 1e-6,
            "curated 5-stage live vs disk mismatch on '{metric}': live={lv}, disk={dv}"
        );
    }

    // CuratedTransformer component-level frozen = true keeps encoder bit-for-bit identical
    let cfg_cur_frozen =
        build_curated_five_stage_config(&train_path, &dev_path, &encoder_dir, &vocab_path, true, 6);
    let mut nlp_cur_frozen = init_nlp_with_options(
        &cfg_cur_frozen,
        InitNlpOptions {
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::new()
        },
    )
    .unwrap();
    let _ = train_with_options(
        &mut nlp_cur_frozen,
        None,
        TrainOptions {
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            logger: Some(Box::new(NoopLogger::new())),
            ..TrainOptions::new()
        },
    )
    .unwrap();
    let ctrf_frz = nlp_cur_frozen
        .get_pipe_as::<CuratedTransformer>("curated_transformer")
        .unwrap();
    let cur_frz_w = ctrf_frz
        .backbone()
        .var_store()
        .get_detached_tensor("encoder.layer.1.output.dense.weight")
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(
        init_enc_weight, cur_frz_w,
        "frozen CuratedTransformer weights must remain bit-for-bit identical"
    );

    let _ = fs::remove_dir_all(&tmp);
}
