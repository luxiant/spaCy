//! Three-axis offline integration test suite for `sat-experimental-2` (`DQ-274`~`DQ-280`):
//!
//! - Axis 1: Central finite-difference `gradcheck` and `CpuOps::new()` vs `CpuOps::deterministic()`
//!   `spacy_tensor::parity` for `LstmOp`, `CorefClustererOp`, full `Coref.v1` (via smooth softmax
//!   wrapper), `SpanResolverOp`, and full `SpanResolver.v1` (including `window_size = 2`).
//! - Axis 2: Component-level offline convergence, `coref_scorer.v1` / `span_resolver_scorer.v1`
//!   evaluation, tokenization mismatch, custom prefixes, bytes/disk roundtrip, `std::thread::scope`
//!   multithreaded `&self` determinism, and all boundary/error paths (`E109`, `E923`, `E931`,
//!   key collision, empty `prefix`, dimension mismatch, non-finite loss).
//! - Axis 3: End-to-end shared-`tok2vec` multi-stage pipeline
//!   (`tok2vec -> sentencizer -> coref -> span_resolver -> span_cleaner`) with `config.cfg`
//!   assembly, `init_nlp_with_options` (`Tok2Vec::listener_count() == 2`), `set_pipeline_ops_with`,
//!   `train_with_options` (EMA checkpointing), `load_from_disk` parity, `DocBin` roundtrip, and
//!   `spacy_displacy::render_doc` visualization linkage.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy_core::tokens::DocBin;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy_experimental::{
    CoreferenceResolver, DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX, SpanCleaner,
    SpanResolver, blank, build_coref_model, build_span_resolver_model, coref_clusterer_layer,
    experimental_dispatch_registry, experimental_factory_registry, experimental_registry_hub,
    from_config, get_clusters_from_doc, load_from_disk, lstm_layer, score_coref_clusters,
    score_span_predictions, span_resolver_layer,
};
use spacy_infra::config::{Config, ConfigSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::models::build_hash_embed_cnn_tok2vec;
use spacy_ml::pipeline::{Tok2Vec, TrainablePipe, set_pipeline_ops_with};
use spacy_ml::thinc::combinators::chain;
use spacy_ml::thinc::gradcheck::{DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads};
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{CpuOps, FloatTolerance, Floats2d, Floats3d, Ints2d, Ops, compare_f32_slices};
use spacy_training::example::Example;
use spacy_training::initialize::{InitNlpOptions, init_nlp_with_options};
use spacy_training::optimizer::{AdamConfig, Optimizer};
use spacy_training::schedule::FloatSchedule;
use spacy_training::scorer::ScoreValue;
use spacy_training::train_loop::{TrainOptions, train_with_options};
use spacy_training::traits::{ScorablePipe, TrainableComponent};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("spacy_exp_coref_{tag}_{}_{id}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Smooth, `topk`-order-invariant softmax wrapper mapping
/// `Pair(Floats2d(scores), Ints2d(top_indices))` to a canonical `[n_words, n_words + 1]`
/// probability matrix (`col 0 = dummy`, `col j+1 = P(antecedent = j)`, `-inf -> 0.0`) so
/// `check_model_grads` verifies all `Coref.v1` parameters without modifying
/// `spacy-ml/src/thinc/gradcheck.rs` and without discontinuous `topk` sort-order jumps.
#[derive(Debug)]
struct CorefSoftmaxWrapperOp;

impl LayerOp for CorefSoftmaxWrapperOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ThincValue::Pair(scores_box, idxs_box) = input else {
            return Err(SpacyError::Tensor(String::from("expected Pair")));
        };
        let scores = scores_box.into_floats2d()?;
        let ThincValue::Ints2d(top_idxs) = *idxs_box else {
            return Err(SpacyError::Tensor(String::from("expected Ints2d")));
        };
        let rows = scores.nrows();
        let cols = scores.ncols();
        let k = top_idxs.ncols();
        let s = scores.as_slice()?;
        let idx_s = top_idxs.as_slice()?;
        let mut probs_vec = vec![0.0_f32; rows * cols];
        let mut canon_vec = vec![0.0_f32; rows * (rows + 1)];
        for r in 0..rows {
            let row = &s[r * cols..(r + 1) * cols];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f64;
            let mut exps = vec![0.0_f64; cols];
            for c in 0..cols {
                if row[c].is_finite() {
                    let e = (f64::from(row[c]) - f64::from(max_v)).exp();
                    exps[c] = e;
                    sum += e;
                }
            }
            for c in 0..cols {
                let p = if sum > 0.0 {
                    (exps[c] / sum) as f32
                } else {
                    0.0
                };
                probs_vec[r * cols + c] = p;
                if c == 0 {
                    canon_vec[r * (rows + 1)] = p;
                } else {
                    let j = idx_s[r * k + (c - 1)] as usize;
                    canon_vec[r * (rows + 1) + 1 + j] = p;
                }
            }
        }
        let probs = Floats2d::from_vec(rows, cols, probs_vec)?;
        let canon = Floats2d::from_vec(rows, rows + 1, canon_vec)?;
        let top_idxs_clone = top_idxs;
        let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
            let d_canon = d_y.into_floats2d()?;
            let dc_s = d_canon.as_slice()?;
            let p_s = probs.as_slice()?;
            let i_s = top_idxs_clone.as_slice()?;
            let mut dp_s = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                dp_s[r * cols] = dc_s[r * (rows + 1)];
                for c in 0..k {
                    let j = i_s[r * k + c] as usize;
                    dp_s[r * cols + 1 + c] = dc_s[r * (rows + 1) + 1 + j];
                }
            }
            let mut d_logits = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                let base = r * cols;
                let mut dot = 0.0_f64;
                for c in 0..cols {
                    dot += f64::from(p_s[base + c]) * f64::from(dp_s[base + c]);
                }
                for c in 0..cols {
                    let p = f64::from(p_s[base + c]);
                    let dp = f64::from(dp_s[base + c]);
                    d_logits[base + c] = (p * (dp - dot)) as f32;
                }
            }
            Ok(ThincValue::Floats2d(Floats2d::from_vec(
                rows, cols, d_logits,
            )?))
        });
        Ok((ThincValue::Floats2d(canon), bp))
    }
}

fn resolve_arch_model(cfg_str: &str) -> Model {
    let hub = experimental_registry_hub().unwrap();
    let cfg = Config::from_str(cfg_str).unwrap();
    let resolved = cfg.resolve(&hub).unwrap();
    resolved
        .root()
        .get_object_as::<Model>("model")
        .unwrap()
        .clone()
}

fn make_head_annotated_doc(nlp: &Language, text: &str) -> Doc {
    let mut doc = nlp.make_doc(text).unwrap();
    let mut h1 = SpanGroup::new("coref_head_clusters_1");
    h1.push(SpanRecord::new(1, 2)); // Smith
    h1.push(SpanRecord::new(8, 9)); // he
    let mut h2 = SpanGroup::new("coref_head_clusters_2");
    h2.push(SpanRecord::new(6, 7)); // ball
    h2.push(SpanRecord::new(10, 11)); // it
    doc.set_span_group("coref_head_clusters_1", h1).unwrap();
    doc.set_span_group("coref_head_clusters_2", h2).unwrap();
    doc
}

fn make_full_coref_training_doc(nlp: &Language, text: &str) -> Doc {
    let mut doc = make_head_annotated_doc(nlp, text);
    let mut c1 = SpanGroup::new("coref_clusters_1");
    c1.push(SpanRecord::new(0, 2)); // John Smith
    c1.push(SpanRecord::new(8, 9)); // he
    let mut c2 = SpanGroup::new("coref_clusters_2");
    c2.push(SpanRecord::new(5, 7)); // red ball
    c2.push(SpanRecord::new(10, 11)); // it
    doc.set_span_group("coref_clusters_1", c1).unwrap();
    doc.set_span_group("coref_clusters_2", c2).unwrap();
    doc
}

// ============================================================================
// Axis 1: gradcheck & CpuOps::new() vs CpuOps::deterministic() parity
// ============================================================================

#[test]
fn axis1_coref_and_span_resolver_gradcheck_and_cpu_parity() {
    let ops_det = CpuOps::deterministic();
    let ops_std = CpuOps::new();
    let nlp = blank("en").unwrap();

    // 1. Standalone LstmOp gradcheck
    let mut lstm = lstm_layer(Some(4), Some(4)).unwrap();
    let x_mat = Floats2d::from_vec(
        4,
        4,
        vec![
            0.22, -0.31, 0.44, -0.17, //
            -0.25, 0.51, -0.19, 0.28, //
            0.16, 0.34, -0.48, 0.39, //
            -0.38, -0.14, 0.57, -0.23,
        ],
    )
    .unwrap();
    let ctx_plain = ModelContext::new(&ops_det, &[], true).with_seed(3);
    let mut rng = Rng::seed_from_u64(13);
    lstm.initialize(
        Some(&ThincValue::Floats2d(x_mat.clone())),
        None,
        &ctx_plain,
        &mut rng,
    )
    .unwrap();
    let rep_lstm = check_model_grads(
        &lstm,
        &ThincValue::Floats2d(x_mat.clone()),
        &ctx_plain,
        true,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(rep_lstm.max_input_abs_diff.unwrap() < 2e-3);

    // 2. Full registered Coref.v1 (smooth MultiHashEmbed.v2 + MishWindowEncoder.v2 + CorefClusterer)
    //    gradcheck & parity
    let doc_coref = nlp.make_doc("Alice met Bob she smiled").unwrap();
    let mut coref_model = resolve_arch_model(
        r#"
[model]
@architectures = "spacy-experimental.Coref.v1"
distance_embedding_size = 3
hidden_size = 5
depth = 1
dropout = 0.0
antecedent_limit = 5
antecedent_batch_size = 3

[model.tok2vec]
@architectures = "spacy.Tok2Vec.v2"

[model.tok2vec.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 4
attrs = ["ORTH", "SHAPE"]
rows = [16, 8]
include_static_vectors = false

[model.tok2vec.encode]
@architectures = "spacy.MishWindowEncoder.v2"
width = 4
window_size = 1
depth = 1
"#,
    );
    let ctx_coref =
        ModelContext::new(&ops_det, std::slice::from_ref(&doc_coref), true).with_seed(5);
    let mut rng2 = Rng::seed_from_u64(23);
    coref_model
        .initialize(Some(&ThincValue::DocsInput), None, &ctx_coref, &mut rng2)
        .unwrap();
    let coref_probe = chain(vec![
        coref_model.clone(),
        Model::new("coref_softmax_wrap", Arc::new(CorefSoftmaxWrapperOp)),
    ]);
    let rep_coref = check_model_grads(
        &coref_probe,
        &ThincValue::DocsInput,
        &ctx_coref,
        false,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(rep_coref.param_max_abs_diffs.len() >= 10);

    // Coref.v1 parity between CpuOps::deterministic() and CpuOps::new()
    let eval_det = coref_model
        .predict(
            ThincValue::DocsInput,
            &ModelContext::new(&ops_det, std::slice::from_ref(&doc_coref), false),
        )
        .unwrap();
    let eval_std = coref_model
        .predict(
            ThincValue::DocsInput,
            &ModelContext::new(&ops_std, std::slice::from_ref(&doc_coref), false),
        )
        .unwrap();
    let (ThincValue::Pair(sd, id), ThincValue::Pair(ss, is)) = (eval_det, eval_std) else {
        panic!("expected Pair");
    };
    assert_eq!(id, is);
    let sd_m = sd.into_floats2d().unwrap();
    let ss_m = ss.into_floats2d().unwrap();
    let fin_d: Vec<f32> = sd_m
        .as_slice()
        .unwrap()
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let fin_s: Vec<f32> = ss_m
        .as_slice()
        .unwrap()
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    assert!(
        compare_f32_slices(&fin_d, &fin_s, FloatTolerance::default())
            .unwrap()
            .passed
    );

    // 3. Full registered SpanResolver.v1 (smooth MultiHashEmbed.v2 + MishWindowEncoder.v2 +
    //    HeadDataProvider + SpanResolverOp, testing window_size = 2 length-preserving Conv1d)
    let mut doc_sr = nlp.make_doc("The red ball rolled fast").unwrap();
    let mut hg = SpanGroup::new("coref_head_clusters_1");
    hg.push(SpanRecord::new(2, 3)); // ball
    doc_sr.set_span_group("coref_head_clusters_1", hg).unwrap();

    let mut sr_model = resolve_arch_model(
        r#"
[model]
@architectures = "spacy-experimental.SpanResolver.v1"
hidden_size = 6
distance_embedding_size = 4
conv_channels = 2
window_size = 2
max_distance = 8
prefix = "coref_head_clusters"

[model.tok2vec]
@architectures = "spacy.Tok2Vec.v2"

[model.tok2vec.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 4
attrs = ["ORTH", "SHAPE"]
rows = [16, 8]
include_static_vectors = false

[model.tok2vec.encode]
@architectures = "spacy.MishWindowEncoder.v2"
width = 4
window_size = 1
depth = 1
"#,
    );
    sr_model.set_dropout_rate(0.0);
    let ctx_sr = ModelContext::new(&ops_det, std::slice::from_ref(&doc_sr), true).with_seed(9);
    let mut rng3 = Rng::seed_from_u64(31);
    sr_model
        .initialize(Some(&ThincValue::DocsInput), None, &ctx_sr, &mut rng3)
        .unwrap();
    let rep_sr = check_model_grads(
        &sr_model,
        &ThincValue::DocsInput,
        &ctx_sr,
        false,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(rep_sr.param_max_abs_diffs.len() >= 11);

    let ThincValue::Floats3d(sr_det) = sr_model
        .predict(
            ThincValue::DocsInput,
            &ModelContext::new(&ops_det, std::slice::from_ref(&doc_sr), false),
        )
        .unwrap()
    else {
        panic!("expected Floats3d");
    };
    let ThincValue::Floats3d(sr_std) = sr_model
        .predict(
            ThincValue::DocsInput,
            &ModelContext::new(&ops_std, std::slice::from_ref(&doc_sr), false),
        )
        .unwrap()
    else {
        panic!("expected Floats3d");
    };
    assert_eq!(sr_det.shape(), [1, 5, 2]);
    let sr_fd: Vec<f32> = sr_det
        .as_slice()
        .unwrap()
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let sr_fs: Vec<f32> = sr_std
        .as_slice()
        .unwrap()
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    assert!(
        compare_f32_slices(&sr_fd, &sr_fs, FloatTolerance::default())
            .unwrap()
            .passed
    );

    // 4. Verify registered @layers build & reject invalid params
    assert!(coref_clusterer_layer(Some(4), 0, 8, 1, 0.0, 5, 4).is_err());
    assert!(span_resolver_layer(Some(4), 8, 4, 2, 1, 9, 0.0).is_err());
}

// ============================================================================
// Axis 2: Component convergence, roundtrip, multithreaded determinism, & errors
// ============================================================================

#[test]
fn axis2_coref_span_resolver_span_cleaner_convergence_determinism_and_errors() {
    let dir = fresh_temp_dir("axis2");
    let nlp = blank("en").unwrap();

    // --- Part A: CoreferenceResolver with custom prefix, tokenization mismatch, threads, & errors ---
    let custom_prefix = "custom_coref";
    let text_a = "Yes I noticed friends around me received it and everyone received this SMS";
    let pred_a = nlp.make_doc(text_a).unwrap();
    let mut ref_a = nlp.make_doc(text_a).unwrap();
    // Tokens: 0:Yes 1:I 2:noticed 3:friends 4:around 5:me 6:received 7:it 8:and 9:everyone 10:received 11:this 12:SMS
    let mut g1 = SpanGroup::new(format!("{custom_prefix}_1"));
    g1.push(SpanRecord::new(1, 2)); // I
    g1.push(SpanRecord::new(5, 6)); // me
    let mut g2 = SpanGroup::new(format!("{custom_prefix}_2"));
    g2.push(SpanRecord::new(7, 8)); // it
    g2.push(SpanRecord::new(12, 13)); // SMS
    ref_a
        .set_span_group(format!("{custom_prefix}_1"), g1)
        .unwrap();
    ref_a
        .set_span_group(format!("{custom_prefix}_2"), g2)
        .unwrap();

    // Tokenization mismatch on reference doc (merge "around me" doesn't break head "I"/"me" if we merge "everyone received")
    let mut ref_merged = ref_a.clone();
    ref_merged
        .retokenize(|rt| {
            rt.merge(9..11, BTreeMap::new());
            Ok(())
        })
        .unwrap();
    let eg_mismatch = Example::new(pred_a.clone(), ref_merged).unwrap();

    let t2v_a = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
    let model_a = build_coref_model(t2v_a, 8, 24, 1, 0.0, 20, 16).unwrap();
    let mut coref = CoreferenceResolver::new(
        Arc::clone(nlp.vocab()),
        model_a,
        "coref",
        custom_prefix,
        ConfigSection::new(),
    )
    .unwrap();

    // Error boundaries before init
    assert_eq!(
        coref
            .predict(std::slice::from_ref(&pred_a))
            .unwrap_err()
            .code(),
        Some("E109")
    );
    assert_eq!(
        TrainableComponent::initialize(&mut coref, &[], None, 1)
            .unwrap_err()
            .code(),
        Some("E923")
    );
    assert_eq!(coref.add_label("X").unwrap_err().code(), Some("E931"));
    assert_eq!(
        coref.rehearse(&[], None, None).unwrap_err().code(),
        Some("E931")
    );

    TrainableComponent::initialize(&mut coref, std::slice::from_ref(&eg_mismatch), None, 11)
        .unwrap();

    // Train to convergence on tokenization-mismatched reference
    let mut opt_a = Optimizer::adam(AdamConfig {
        learn_rate: FloatSchedule::constant(0.01).unwrap(),
        ..AdamConfig::default()
    })
    .unwrap();
    let mut first_l = 0.0;
    let mut last_l = 0.0;
    for step in 0..30 {
        let mut losses = BTreeMap::new();
        coref
            .update(
                std::slice::from_ref(&eg_mismatch),
                0.0,
                Some(&mut opt_a),
                Some(&mut losses),
            )
            .unwrap();
        if step == 0 {
            first_l = losses["coref"];
        }
        last_l = losses["coref"];
    }
    assert!(last_l < first_l);

    let mut out_a = nlp.make_doc(text_a).unwrap();
    coref.call(&mut out_a).unwrap();
    let score_a = score_coref_clusters(
        &[Example::new(out_a.clone(), ref_a.clone()).unwrap()],
        custom_prefix,
    )
    .unwrap();
    let ScoreValue::Scalar(f1_a) = score_a["coref_f"] else {
        panic!("expected scalar coref_f");
    };
    assert!(
        f1_a > 0.5,
        "expected custom prefix coref_f > 0.5, got {f1_a}"
    );
    assert_eq!(
        coref
            .score(&[Example::new(out_a.clone(), ref_a.clone()).unwrap()])
            .unwrap(),
        score_a
    );

    // Non-finite loss rejection & dimension mismatch rejection
    let bad_scores = ThincValue::Pair(
        Box::new(ThincValue::Floats2d(
            Floats2d::from_vec(1, 2, vec![f32::NAN, 0.0]).unwrap(),
        )),
        Box::new(ThincValue::Ints2d(Ints2d::from_vec(1, 1, vec![0]).unwrap())),
    );
    assert!(
        coref
            .get_loss(std::slice::from_ref(&eg_mismatch), &bad_scores)
            .is_err()
    );

    let n_a = pred_a.len();
    let nan_scores = ThincValue::Pair(
        Box::new(ThincValue::Floats2d(
            Floats2d::from_vec(n_a, 2, vec![f32::NAN; n_a * 2]).unwrap(),
        )),
        Box::new(ThincValue::Ints2d(
            Ints2d::from_vec(n_a, 1, vec![0; n_a]).unwrap(),
        )),
    );
    assert!(
        coref
            .get_loss(std::slice::from_ref(&eg_mismatch), &nan_scores)
            .is_err()
    );

    // Disk & bytes roundtrip
    let coref_dir = dir.join("coref_disk");
    coref.to_disk(&coref_dir, &[]).unwrap();
    let t2v_a2 = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
    let mut coref_reloaded = CoreferenceResolver::new(
        Arc::clone(nlp.vocab()),
        build_coref_model(t2v_a2, 8, 24, 1, 0.0, 20, 16).unwrap(),
        "coref",
        DEFAULT_CLUSTER_PREFIX,
        ConfigSection::new(),
    )
    .unwrap();
    coref_reloaded.from_disk(&coref_dir, &[]).unwrap();
    assert_eq!(coref_reloaded.span_cluster_prefix(), custom_prefix);

    let mut out_a2 = nlp.make_doc(text_a).unwrap();
    coref_reloaded.call(&mut out_a2).unwrap();
    assert_eq!(
        get_clusters_from_doc(&out_a, false, Some(custom_prefix)).unwrap(),
        get_clusters_from_doc(&out_a2, false, Some(custom_prefix)).unwrap()
    );

    // Multithreaded &self determinism via std::thread::scope
    let coref_ref = &coref_reloaded;
    let expected_clusters = get_clusters_from_doc(&out_a, false, Some(custom_prefix)).unwrap();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    let mut d = nlp.make_doc(text_a).unwrap();
                    coref_ref.call(&mut d).unwrap();
                    get_clusters_from_doc(&d, false, Some(custom_prefix)).unwrap()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), expected_clusters);
        }
    });

    // --- Part B: SpanResolver convergence, disk roundtrip, multithreaded determinism, & errors ---
    let text_b = "John Smith picked up the red ball and he threw it";
    let pred_b = make_head_annotated_doc(&nlp, text_b);
    let ref_b = make_full_coref_training_doc(&nlp, text_b);
    let eg_b = Example::new(pred_b.clone(), ref_b.clone()).unwrap();

    let t2v_b = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
    let mut sr = SpanResolver::new(
        Arc::clone(nlp.vocab()),
        build_span_resolver_model(t2v_b, 24, 12, 4, 1, 32, DEFAULT_CLUSTER_HEAD_PREFIX).unwrap(),
        "span_resolver",
        DEFAULT_CLUSTER_HEAD_PREFIX,
        DEFAULT_CLUSTER_PREFIX,
        ConfigSection::new(),
    )
    .unwrap();

    assert_eq!(
        sr.predict(std::slice::from_ref(&pred_b))
            .unwrap_err()
            .code(),
        Some("E109")
    );
    assert_eq!(sr.add_label("X").unwrap_err().code(), Some("E931"));
    TrainableComponent::initialize(&mut sr, std::slice::from_ref(&eg_b), None, 17).unwrap();

    // Dimension mismatch & NaN loss error checks
    let wrong_shape = ThincValue::Floats3d(Floats3d::zeros(4, 2, 2).unwrap());
    assert!(
        sr.get_loss(std::slice::from_ref(&eg_b), &wrong_shape)
            .is_err()
    );
    let nan_sr = ThincValue::Floats3d(
        Floats3d::from_vec(4, pred_b.len(), 2, vec![f32::NAN; 4 * pred_b.len() * 2]).unwrap(),
    );
    assert!(sr.get_loss(std::slice::from_ref(&eg_b), &nan_sr).is_err());

    let mut opt_b = Optimizer::adam(AdamConfig {
        learn_rate: FloatSchedule::constant(0.01).unwrap(),
        ..AdamConfig::default()
    })
    .unwrap();
    for _ in 0..35 {
        let mut losses = BTreeMap::new();
        sr.update(
            std::slice::from_ref(&eg_b),
            0.0,
            Some(&mut opt_b),
            Some(&mut losses),
        )
        .unwrap();
    }

    let mut resolved_b = pred_b.clone();
    sr.call(&mut resolved_b).unwrap();
    let sr_scores = score_span_predictions(
        &[Example::new(resolved_b.clone(), ref_b.clone()).unwrap()],
        DEFAULT_CLUSTER_PREFIX,
    )
    .unwrap();
    let ScoreValue::Scalar(acc_b) = sr_scores["span_coref_clusters_accuracy"] else {
        panic!("expected scalar accuracy");
    };
    assert!(
        acc_b >= 0.75,
        "expected converged accuracy >= 0.75, got {acc_b}"
    );
    assert_eq!(
        sr.score(&[Example::new(resolved_b.clone(), ref_b.clone()).unwrap()])
            .unwrap(),
        sr_scores
    );

    let sr_dir = dir.join("sr_disk");
    sr.to_disk(&sr_dir, &[]).unwrap();
    let t2v_b2 = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
    let mut sr_reloaded = SpanResolver::new(
        Arc::clone(nlp.vocab()),
        build_span_resolver_model(t2v_b2, 24, 12, 4, 1, 32, DEFAULT_CLUSTER_HEAD_PREFIX).unwrap(),
        "span_resolver",
        DEFAULT_CLUSTER_HEAD_PREFIX,
        DEFAULT_CLUSTER_PREFIX,
        ConfigSection::new(),
    )
    .unwrap();
    sr_reloaded.from_disk(&sr_dir, &[]).unwrap();

    let sr_ref = &sr_reloaded;
    let expected_sr =
        get_clusters_from_doc(&resolved_b, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    let mut d = pred_b.clone();
                    sr_ref.call(&mut d).unwrap();
                    get_clusters_from_doc(&d, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), expected_sr);
        }
    });

    // --- Part C: SpanCleaner empty-prefix rejection & config.cfg roundtrip ---
    assert!(matches!(
        SpanCleaner::new("cleaner", ""),
        Err(SpacyError::InvalidInput(_))
    ));
    let clean_cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["cleaner"]

[components]

[components.cleaner]
factory = "experimental_span_cleaner"
prefix = "tmp_heads"
"#,
    )
    .unwrap();
    let clean_nlp = from_config(&clean_cfg).unwrap();
    let cleaner_dir = dir.join("cleaner_pipe");
    clean_nlp.to_disk(&cleaner_dir, &[]).unwrap();
    let clean_reloaded = load_from_disk(&cleaner_dir).unwrap();
    let mut d_clean = clean_reloaded.make_doc("Alice met Bob").unwrap();
    let mut tmp_g = SpanGroup::new("tmp_heads_1");
    tmp_g.push(SpanRecord::new(0, 1));
    let mut keep_g = SpanGroup::new("coref_clusters_1");
    keep_g.push(SpanRecord::new(0, 1));
    d_clean.set_span_group("tmp_heads_1", tmp_g).unwrap();
    d_clean.set_span_group("coref_clusters_1", keep_g).unwrap();
    let d_clean = clean_reloaded.process_doc(d_clean).unwrap();
    assert!(d_clean.span_group("tmp_heads_1").is_none());
    assert!(d_clean.span_group("coref_clusters_1").is_some());

    std::fs::remove_dir_all(&dir).unwrap();
}

// ============================================================================
// Axis 3: End-to-end shared-tok2vec coref -> span_resolver -> span_cleaner
// ============================================================================

#[test]
fn axis3_shared_tok2vec_coref_span_resolver_span_cleaner_e2e() {
    let dir = fresh_temp_dir("axis3");
    let train_path = dir.join("train.spacy");
    let dev_path = dir.join("dev.spacy");
    let out_dir = dir.join("output");

    let base_nlp = blank("en").unwrap();
    let text1 = "John Smith picked up the red ball and he threw it.";
    let text2 = "Mary Jones found the blue cup and she washed it.";

    let make_doc = |text: &str| -> Doc {
        let mut d = base_nlp.make_doc(text).unwrap();
        // Set sentence boundary on token 0
        d.token_mut(0).unwrap().set_sent_start(Some(true)).unwrap();
        for i in 1..d.len() {
            d.token_mut(i).unwrap().set_sent_start(Some(false)).unwrap();
        }
        // Tokens: 0:John 1:Smith 2:picked 3:up 4:the 5:red 6:ball 7:and 8:he 9:threw 10:it 11:.
        // Tokens: 0:Mary 1:Jones 2:found 3:the 4:blue 5:cup 6:and 7:she 8:washed 9:it 10:.
        let (h1_a, h1_b, h2_a, h2_b, c1_s, c1_e, c2_s, c2_e) = if text.starts_with("John") {
            (1, 8, 6, 10, 0, 2, 5, 7)
        } else {
            (1, 7, 5, 9, 0, 2, 4, 6)
        };
        let mut h1 = SpanGroup::new("coref_head_clusters_1");
        h1.push(SpanRecord::new(h1_a, h1_a + 1));
        h1.push(SpanRecord::new(h1_b, h1_b + 1));
        let mut h2 = SpanGroup::new("coref_head_clusters_2");
        h2.push(SpanRecord::new(h2_a, h2_a + 1));
        h2.push(SpanRecord::new(h2_b, h2_b + 1));
        d.set_span_group("coref_head_clusters_1", h1).unwrap();
        d.set_span_group("coref_head_clusters_2", h2).unwrap();

        let mut c1 = SpanGroup::new("coref_clusters_1");
        c1.push(SpanRecord::new(c1_s, c1_e));
        c1.push(SpanRecord::new(h1_b, h1_b + 1));
        let mut c2 = SpanGroup::new("coref_clusters_2");
        c2.push(SpanRecord::new(c2_s, c2_e));
        c2.push(SpanRecord::new(h2_b, h2_b + 1));
        d.set_span_group("coref_clusters_1", c1).unwrap();
        d.set_span_group("coref_clusters_2", c2).unwrap();
        d
    };

    let mut db = DocBin::new();
    db.add(&make_doc(text1)).unwrap();
    db.add(&make_doc(text2)).unwrap();
    db.to_disk(&train_path).unwrap();
    db.to_disk(&dev_path).unwrap();

    let cfg = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"

[system]
seed = 42

[nlp]
lang = "en"
pipeline = ["tok2vec", "sentencizer", "coref", "span_resolver", "span_cleaner"]
batch_size = 2

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = false
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = false

[components.sentencizer]
factory = "sentencizer"

[components.coref]
factory = "experimental_coref"
span_cluster_prefix = "coref_head_clusters"

[components.coref.model]
@architectures = "spacy-experimental.Coref.v1"
distance_embedding_size = 8
hidden_size = 24
depth = 1
dropout = 0.0
antecedent_limit = 20
antecedent_batch_size = 16

[components.coref.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.coref.scorer]
@scorers = "spacy-experimental.coref_scorer.v1"
span_cluster_prefix = "coref_head_clusters"

[components.span_resolver]
factory = "experimental_span_resolver"
input_prefix = "coref_head_clusters"
output_prefix = "coref_clusters"

[components.span_resolver.model]
@architectures = "spacy-experimental.SpanResolver.v1"
hidden_size = 24
distance_embedding_size = 12
conv_channels = 4
window_size = 1
max_distance = 32
prefix = "coref_head_clusters"

[components.span_resolver.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.span_resolver.scorer]
@scorers = "spacy-experimental.span_resolver_scorer.v1"
input_prefix = "coref_head_clusters"
output_prefix = "coref_clusters"

[components.span_cleaner]
factory = "experimental_span_cleaner"
prefix = "coref_head_clusters"

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${{paths.train}}

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${{paths.dev}}

[initialize]

[training]
seed = 42
dropout = 0.0
max_epochs = 12
max_steps = 12
eval_frequency = 4
patience = 20
accumulate_gradient = 1
use_averages = true

[training.batcher]
@batchers = "spacy.batch_by_words.v1"
size = 256
tolerance = 0.2
discard_oversize = false

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.01

[training.score_weights]
coref_f = 0.5
span_coref_clusters_accuracy = 0.5
"#,
        train = train_path.display(),
        dev = dev_path.display(),
    ))
    .unwrap();

    let factories = experimental_factory_registry().unwrap();
    let hub = experimental_registry_hub().unwrap();
    let dispatch = experimental_dispatch_registry();

    // Verify from_config assembly first
    let assembled = from_config(&cfg).unwrap();
    assert_eq!(
        assembled.pipe_names(),
        vec![
            "tok2vec",
            "sentencizer",
            "coref",
            "span_resolver",
            "span_cleaner"
        ]
    );
    let t2v_assembled = assembled
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v_assembled.listener_count(), 2);

    // Initialize via init_nlp_with_options
    let mut nlp = init_nlp_with_options(
        &cfg,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();
    let t2v = nlp
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v.listener_count(), 2);

    // Bulk Ops injection via set_pipeline_ops_with -> tok2vec + coref + span_resolver (3 neural pipes)
    let injected =
        set_pipeline_ops_with(&mut nlp, Arc::new(CpuOps::deterministic()), |pipe, ops| {
            dispatch.set_pipe_ops(pipe, ops)
        });
    assert_eq!(injected, 3);

    // End-to-end training loop with EMA averages & checkpointing
    let summary = train_with_options(
        &mut nlp,
        Some(&out_dir),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert!(summary.steps_completed >= 12);
    let best_dir = summary.best_model_path.as_ref().unwrap();
    assert!(best_dir.exists());

    // Save raw trained pipeline and verify load_from_disk exact parity
    let raw_dir = dir.join("raw_trained");
    nlp.to_disk(&raw_dir, &[]).unwrap();
    let reloaded_raw = load_from_disk(&raw_dir).unwrap();
    let reloaded_best = load_from_disk(best_dir).unwrap();

    let t2v_best = reloaded_best
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v_best.listener_count(), 2);

    let doc_orig = nlp.call(text1).unwrap();
    let doc_reloaded = reloaded_raw.call(text1).unwrap();
    let doc_best = reloaded_best.call(text1).unwrap();

    // SpanCleaner must have removed all intermediate coref_head_clusters_* keys
    assert!(
        !doc_orig
            .spans()
            .keys()
            .any(|k| k.starts_with(DEFAULT_CLUSTER_HEAD_PREFIX)),
        "SpanCleaner must remove coref_head_clusters_* keys"
    );
    assert_eq!(
        get_clusters_from_doc(&doc_orig, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap(),
        get_clusters_from_doc(&doc_reloaded, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
    );
    // Sentencizer produced valid sentence boundaries
    assert_eq!(doc_best.sents().unwrap().len(), 1);

    // DocBin roundtrip preserves resolved spans & sentences
    let mut out_db = DocBin::new();
    out_db.add(&doc_best).unwrap();
    let db_bytes = out_db.to_bytes().unwrap();
    let loaded_db = DocBin::from_bytes(&db_bytes).unwrap();
    let restored_docs = loaded_db
        .get_docs(Arc::clone(reloaded_best.vocab()))
        .unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(
        get_clusters_from_doc(&doc_best, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap(),
        get_clusters_from_doc(&restored_docs[0], false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
    );

    // spacy_displacy::render_doc linkage on resolved Doc (Span style)
    let mut viz_doc = doc_best.clone();
    if viz_doc.span_group("coref_clusters_1").is_none() {
        let mut sample_sg = SpanGroup::new("coref_clusters_1");
        sample_sg.push(SpanRecord::new(0, 2));
        sample_sg.push(SpanRecord::new(8, 9));
        viz_doc
            .set_span_group("coref_clusters_1", sample_sg)
            .unwrap();
    }
    let render_opts = RenderOptions {
        spans_key: String::from("coref_clusters_1"),
        ..RenderOptions::default()
    };
    let html = render_doc(&viz_doc, DisplacyStyle::Span, &render_opts).unwrap();
    assert!(html.contains("<div") && html.contains("John"));

    std::fs::remove_dir_all(&dir).unwrap();
}

// DD:DQ-352 — Verify single composite spacy-experimental pipeline (char_pretokenizer -> char_tagger_tokenizer -> tok2vec -> sentencizer -> span_finder -> spancat -> coref -> span_resolver -> span_cleaner) with evaluate_with_options, to_disk/load_from_disk/spacy_ml::load_with_options, and DocBin(store_user_data = true).
#[test]
fn axis3_composite_char_tokenizer_span_finder_spancat_coref_resolver_cleaner_e2e() {
    use spacy_core::ExtValue;
    use spacy_core::tokens::serialize::DEFAULT_DOCBIN_ATTRS;
    use spacy_ml::pipeline::{SpanCategorizer, connect_tok2vec_listeners_with};
    use spacy_ml::{LoadOptions, load_with_options};
    use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};

    let dir = fresh_temp_dir("composite_e2e");
    let train_path = dir.join("train.spacy");
    let dev_path = dir.join("dev.spacy");
    let out_dir = dir.join("output");
    let saved_dir = dir.join("saved_composite");

    let base_nlp = blank("en").unwrap();
    let text1 = "John Smith picked up the red ball and he threw it.";
    let text2 = "Mary Jones found the blue cup and she washed it.";

    let make_gold_doc = |text: &str| -> Doc {
        let mut d = base_nlp.make_doc(text).unwrap();
        d.token_mut(0).unwrap().set_sent_start(Some(true)).unwrap();
        for i in 1..d.len() {
            d.token_mut(i).unwrap().set_sent_start(Some(false)).unwrap();
        }
        let (h1_a, h1_b, h2_a, h2_b, c1_s, c1_e, c2_s, c2_e) = if text.starts_with("John") {
            (1, 8, 6, 10, 0, 2, 5, 7)
        } else {
            (1, 7, 5, 9, 0, 2, 4, 6)
        };
        let per_id = base_nlp.vocab().strings().add("PERSON").unwrap();
        let obj_id = base_nlp.vocab().strings().add("OBJECT").unwrap();

        let mut sc = SpanGroup::new("sc");
        sc.push(SpanRecord::with_label(c1_s, c1_e, per_id));
        sc.push(SpanRecord::with_label(c2_s, c2_e, obj_id));
        d.set_span_group("sc", sc).unwrap();

        let mut h1 = SpanGroup::new("coref_head_clusters_1");
        h1.push(SpanRecord::new(h1_a, h1_a + 1));
        h1.push(SpanRecord::new(h1_b, h1_b + 1));
        let mut h2 = SpanGroup::new("coref_head_clusters_2");
        h2.push(SpanRecord::new(h2_a, h2_a + 1));
        h2.push(SpanRecord::new(h2_b, h2_b + 1));
        d.set_span_group("coref_head_clusters_1", h1).unwrap();
        d.set_span_group("coref_head_clusters_2", h2).unwrap();

        let mut c1 = SpanGroup::new("coref_clusters_1");
        c1.push(SpanRecord::new(c1_s, c1_e));
        c1.push(SpanRecord::new(h1_b, h1_b + 1));
        let mut c2 = SpanGroup::new("coref_clusters_2");
        c2.push(SpanRecord::new(c2_s, c2_e));
        c2.push(SpanRecord::new(h2_b, h2_b + 1));
        d.set_span_group("coref_clusters_1", c1).unwrap();
        d.set_span_group("coref_clusters_2", c2).unwrap();
        d
    };

    let gold1 = make_gold_doc(text1);
    let gold2 = make_gold_doc(text2);
    let mut db = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
    db.add(&gold1).unwrap();
    db.add(&gold2).unwrap();
    db.to_disk(&train_path).unwrap();
    db.to_disk(&dev_path).unwrap();

    let cfg = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"

[system]
seed = 42

[nlp]
lang = "en"
pipeline = ["char_tagger_tokenizer", "tok2vec", "sentencizer", "span_finder", "spancat", "coref", "span_resolver", "span_cleaner"]
batch_size = 2

[nlp.tokenizer]
@tokenizers = "spacy-experimental.char_pretokenizer.v1"

[components]

[components.char_tagger_tokenizer]
factory = "experimental_char_tagger_tokenizer"

[components.char_tagger_tokenizer.model]
@architectures = "spacy.Tagger.v2"

[components.char_tagger_tokenizer.model.tok2vec]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 2
maxout_pieces = 2
subword_features = false
pretrained_vectors = false

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = false
width = 16
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = false

[components.sentencizer]
factory = "sentencizer"

[components.span_finder]
factory = "experimental_span_finder"
threshold = 0.4
predicted_key = "span_candidates"
training_key = "sc"

[components.span_finder.model]
@architectures = "spacy-experimental.SpanFinder.v1"

[components.span_finder.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.span_finder.model.scorer]
@layers = "spacy.LinearLogistic.v1"
nO = 2
nI = 16

[components.spancat]
factory = "spancat"
spans_key = "sc"
threshold = 0.5

[components.spancat.suggester]
@misc = "spacy-experimental.span_finder_suggester.v1"
candidates_key = "span_candidates"

[components.spancat.model]
@architectures = "spacy.SpanCategorizer.v1"

[components.spancat.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.spancat.model.reducer]
@layers = "spacy.mean_max_reducer.v1"
hidden_size = 16

[components.spancat.model.scorer]
@layers = "spacy.LinearLogistic.v1"
nO = null
nI = 16

[components.coref]
factory = "experimental_coref"
span_cluster_prefix = "coref_head_clusters"

[components.coref.model]
@architectures = "spacy-experimental.Coref.v1"
distance_embedding_size = 8
hidden_size = 24
depth = 1
dropout = 0.0
antecedent_limit = 20
antecedent_batch_size = 16

[components.coref.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.coref.scorer]
@scorers = "spacy-experimental.coref_scorer.v1"
span_cluster_prefix = "coref_head_clusters"

[components.span_resolver]
factory = "experimental_span_resolver"
input_prefix = "coref_head_clusters"
output_prefix = "coref_clusters"

[components.span_resolver.model]
@architectures = "spacy-experimental.SpanResolver.v1"
hidden_size = 24
distance_embedding_size = 12
conv_channels = 4
window_size = 1
max_distance = 32
prefix = "coref_head_clusters"

[components.span_resolver.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16
upstream = "*"

[components.span_resolver.scorer]
@scorers = "spacy-experimental.span_resolver_scorer.v1"
input_prefix = "coref_head_clusters"
output_prefix = "coref_clusters"

[components.span_cleaner]
factory = "experimental_span_cleaner"
prefix = "coref_head_clusters"

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${{paths.train}}

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${{paths.dev}}

[initialize]

[training]
seed = 42
dropout = 0.0
max_epochs = 4
max_steps = 4
eval_frequency = 2
patience = 0
accumulate_gradient = 1
use_averages = false
frozen_components = ["char_tagger_tokenizer"]
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
annotating_components = ["char_tagger_tokenizer", "sentencizer", "span_finder"]

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 2

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.01

[training.score_weights]
token_f = 0.2
span_finder_span_candidates_f = 0.2
spans_sc_f = 0.2
coref_f = 0.2
span_coref_clusters_accuracy = 0.2
"#,
        train = train_path.display(),
        dev = dev_path.display(),
    ))
    .unwrap();

    let factories = experimental_factory_registry().unwrap();
    let hub = experimental_registry_hub().unwrap();
    let dispatch = experimental_dispatch_registry();

    let mut nlp = init_nlp_with_options(
        &cfg,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();
    assert!(!nlp.tokenizer().is_serializable());
    let t2v = nlp
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v.listener_count(), 4);

    // Pre-train char_tagger_tokenizer so char_pretokenizer -> char_tagger_tokenizer emits exact
    // word boundaries for downstream SpanFinder -> spancat -> CoreferenceResolver -> SpanResolver.
    {
        let char_examples = vec![
            Example::new(nlp.make_doc(text1).unwrap(), gold1.clone()).unwrap(),
            Example::new(nlp.make_doc(text2).unwrap(), gold2.clone()).unwrap(),
        ];
        let mut char_opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.03).unwrap(),
            use_averages: false,
            ..AdamConfig::default()
        })
        .unwrap();
        let char_pipe = nlp
            .get_pipe_mut("char_tagger_tokenizer")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<spacy_experimental::CharTaggerTokenizer>()
            .unwrap();
        TrainableComponent::initialize(char_pipe, &char_examples, None, 42).unwrap();
        for _ in 0..80 {
            let batch: Vec<Example> = char_examples
                .iter()
                .map(|eg| Example::new(eg.predicted.clone(), eg.reference.clone()).unwrap())
                .collect();
            let mut losses = BTreeMap::new();
            char_pipe
                .update(&batch, 0.0, Some(&mut char_opt), Some(&mut losses))
                .unwrap();
        }
    }

    let summary = train_with_options(
        &mut nlp,
        Some(&out_dir),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert!(summary.steps_completed >= 4);

    // Evaluate full composite pipeline via LanguageTrainingExt::evaluate_with_options.
    let eval_examples = vec![
        Example::new(nlp.call(text1).unwrap(), gold1.clone()).unwrap(),
        Example::new(nlp.call(text2).unwrap(), gold2.clone()).unwrap(),
    ];
    let scores = nlp
        .evaluate_with_options(
            &eval_examples,
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    assert!(scores.contains_key("token_f"));
    assert!(scores.contains_key("span_finder_span_candidates_f"));
    assert!(scores.contains_key("spans_sc_f"));
    assert!(scores.contains_key("coref_f"));
    assert!(scores.contains_key("span_coref_clusters_accuracy"));

    // Save pipeline and verify exact inference parity across both load_from_disk and spacy_ml::load_with_options.
    nlp.to_disk(&saved_dir, &[]).unwrap();
    let reloaded_exp = load_from_disk(&saved_dir).unwrap();
    let mut reloaded_ml = load_with_options(
        &saved_dir,
        LoadOptions {
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let ml_pipe_names: Vec<String> = reloaded_ml
        .pipe_names()
        .into_iter()
        .map(String::from)
        .collect();
    for name in &ml_pipe_names {
        if let Ok(pipe) = reloaded_ml.get_pipe_mut(name)
            && let Some(sc) = pipe.as_any_mut().downcast_mut::<SpanCategorizer>()
        {
            sc.sync_suggester_with_hub(&hub).unwrap();
        }
    }
    connect_tok2vec_listeners_with(&mut reloaded_ml, |pipe| dispatch.model_ref(pipe)).unwrap();

    let doc_orig = nlp.call(text1).unwrap();
    let doc_exp = reloaded_exp.call(text1).unwrap();
    let doc_ml = reloaded_ml.call(text1).unwrap();

    assert_eq!(doc_orig.text(), text1);
    assert_eq!(doc_exp.text(), text1);
    assert_eq!(doc_ml.text(), text1);
    let words = |d: &Doc| -> Vec<String> { d.iter().map(|t| t.text().to_string()).collect() };
    assert_eq!(words(&doc_orig), words(&doc_exp));
    assert_eq!(words(&doc_orig), words(&doc_ml));
    assert!(
        !doc_ml
            .spans()
            .keys()
            .any(|k| k.starts_with(DEFAULT_CLUSTER_HEAD_PREFIX)),
        "SpanCleaner must strip intermediate coref_head_clusters_* keys after spacy_ml::load_with_options"
    );
    assert_eq!(
        get_clusters_from_doc(&doc_orig, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap(),
        get_clusters_from_doc(&doc_ml, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
    );

    // DocBin(store_user_data = true) roundtrip preserves spans and custom user_data.
    let mut doc_with_meta = doc_ml.clone();
    doc_with_meta.user_data_mut().insert(
        spacy_core::tokens::underscore::UserDataKey::doc_ext("composite_marker"),
        ExtValue::String(String::from("experimental_e2e")),
    );
    let mut out_bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
    out_bin.add(&doc_with_meta).unwrap();
    let bin_bytes = out_bin.to_bytes().unwrap();
    let restored_bin = DocBin::from_bytes(&bin_bytes).unwrap();
    let restored_docs = restored_bin
        .get_docs(Arc::clone(reloaded_ml.vocab()))
        .unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(restored_docs[0].text(), text1);
    assert_eq!(
        restored_docs[0]
            .user_data()
            .get(&spacy_core::tokens::underscore::UserDataKey::doc_ext(
                "composite_marker"
            )),
        Some(&ExtValue::String(String::from("experimental_e2e")))
    );
    assert_eq!(
        get_clusters_from_doc(&doc_with_meta, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap(),
        get_clusters_from_doc(&restored_docs[0], false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
    );

    std::fs::remove_dir_all(&dir).unwrap();
}
