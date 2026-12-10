//! Offline multi-case Python/NumPy/upstream-spaCy/Thinc golden parity and integration test suite
//! for `spacy-training` (`DQ-175`~`DQ-185`).

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::serialize::DocBin;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::vocab::Vocab;
use spacy_infra::config::Config;
use spacy_infra::error::SpacyError;
use spacy_ml::blank;
use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
use spacy_training::{
    AdamConfig, Alignment, Augmenter, AugmenterFactory, BatcherFactory, CombinedAugmenterConfig,
    CompoundingSchedule, ConstantSchedule, ConstantThenSchedule, Corpus, CorpusConfig,
    CorpusReaderFactory, CyclicTriangularSchedule, DecayingSchedule, EntityAnnotations, Example,
    ExampleDict, FloatSchedule, JsonlCorpus, Optimizer, OptimizerFactory, OptimizerKind,
    OrthVariants, PRFScore, PlainTextCorpus, PlateauSchedule, PrfSummary, RAdamConfig, ROCAUCScore,
    ReadLabelsResult, Schedule, ScheduleFactory, ScoreMap, ScoreValue, Scorer, ScorerFn, SgdConfig,
    SingleOrthVariant, SlantedTriangularSchedule, TrainingDispatchRegistry, WarmupLinearSchedule,
    biluo_tags_to_offsets, biluo_to_iob, builtin_training_registry_hub, combine_score_weights,
    combined_augmenters, compute_node_key, get_alignments, get_alignments_strict, get_ner_prf,
    iob_to_biluo, lower_casing_augmenter, merge_score_weights, minibatch_by_padded,
    minibatch_by_sequence, minibatch_by_words, offsets_to_biluo_tags, orth_variants_augmenter,
    projectivize_parse, remove_bilu_prefix, remove_biluo_prefix, score_cats, score_deps,
    score_links, score_map_from_ext_value, score_map_to_ext_value, score_map_to_json_str,
    score_sents, score_spans, score_token_attr, score_token_attr_per_feat, score_tokenization,
    split_bilu_label, split_biluo_label, tags_to_entities, weighted_score_total,
};

type AlignmentCase<'a> = (Vec<&'a str>, Vec<&'a str>, Vec<Vec<usize>>, Vec<Vec<usize>>);

#[test]
fn golden_alignments_multi_case_and_strict_vs_diff() {
    // 1:1, many-to-one, one-to-many, many-to-many, Unicode, case-folding, leading/trailing spaces.
    let cases: Vec<AlignmentCase<'_>> = vec![
        (
            vec!["I", "listened", "to", "obama", "'", "s", "podcasts", "."],
            vec!["i", "listened", "to", "Obama", "'s", "PODCASTS", "."],
            vec![
                vec![0],
                vec![1],
                vec![2],
                vec![3],
                vec![4],
                vec![4],
                vec![5],
                vec![6],
            ],
            vec![
                vec![0],
                vec![1],
                vec![2],
                vec![3],
                vec![4, 5],
                vec![6],
                vec![7],
            ],
        ),
        (
            vec!["i listened to", "obama", "'", "s", "podcasts", "."],
            vec!["i", "listened", "to", "obama", "'s", "podcasts."],
            vec![vec![0, 1, 2], vec![3], vec![4], vec![4], vec![5], vec![5]],
            vec![vec![0], vec![0], vec![0], vec![1], vec![2, 3], vec![4, 5]],
        ),
        (
            vec![" ", " ", "a", "b", " "],
            vec![" ", "ab", "  "],
            vec![vec![0], vec![], vec![1], vec![1], vec![2]],
            vec![vec![0], vec![2, 3], vec![4]],
        ),
        (
            vec!["서울", "특별시", "강남구"],
            vec!["서울특별시", "강남", "구"],
            vec![vec![0], vec![0], vec![1, 2]],
            vec![vec![0, 1], vec![2], vec![2]],
        ),
    ];

    for (a, b, exp_a2b, exp_b2a) in cases {
        let (a2b, b2a) = get_alignments(&a, &b);
        assert_eq!((&a2b, &b2a), (&exp_a2b, &exp_b2a));
        let (sa2b, sb2a) = get_alignments_strict(&a, &b).unwrap();
        assert_eq!((sa2b, sb2a), (exp_a2b.clone(), exp_b2a.clone()));
        // Check symmetry.
        let (rev_b2a, rev_a2b) = get_alignments(&b, &a);
        assert_eq!((rev_a2b, rev_b2a), (exp_a2b, exp_b2a));
    }

    // Strict rejects different non-whitespace text with E949; non-strict uses LCS diff.
    let err = get_alignments_strict(&["fø", "o"], &["foo"]).unwrap_err();
    assert_eq!(err.code(), Some("E949"));
    let (da2b, db2a) = get_alignments(&["fø", "o"], &["foo"]);
    assert_eq!(da2b, vec![vec![0], vec![0]]);
    assert_eq!(db2a, vec![vec![0, 1]]);
}

#[test]
fn golden_iob_utils_and_example_dict_error_codes() {
    let vocab = Arc::new(Vocab::new());
    let doc = Doc::from_words(
        Arc::clone(&vocab),
        &["Apple", "Inc.", "is", "in", "New", "York"],
        Some(&[true, true, true, true, true, false]),
    )
    .unwrap();
    assert_eq!(doc.text(), "Apple Inc. is in New York");

    let biluo = offsets_to_biluo_tags(&doc, &[(0, 10, "ORG"), (17, 25, "GPE")]).unwrap();
    assert_eq!(biluo, vec!["B-ORG", "L-ORG", "O", "O", "B-GPE", "L-GPE"]);

    let biluo_refs: Vec<&str> = biluo.iter().map(String::as_str).collect();
    let iob = biluo_to_iob(&biluo_refs).unwrap();
    assert_eq!(iob, vec!["B-ORG", "I-ORG", "O", "O", "B-GPE", "I-GPE"]);

    let iob_refs: Vec<&str> = iob.iter().map(String::as_str).collect();
    assert_eq!(iob_to_biluo(&iob_refs).unwrap(), biluo);

    assert_eq!(
        tags_to_entities(&biluo_refs).unwrap(),
        vec![(String::from("ORG"), 0, 1), (String::from("GPE"), 4, 5),]
    );
    assert_eq!(
        biluo_tags_to_offsets(&doc, &biluo_refs).unwrap(),
        vec![(0, 10, String::from("ORG")), (17, 25, String::from("GPE"))]
    );
    assert_eq!(remove_biluo_prefix("B-ORG"), "ORG");
    assert_eq!(remove_bilu_prefix("L-GPE"), "GPE");
    assert_eq!(split_biluo_label("U-PER"), ("U", "PER"));
    assert_eq!(split_bilu_label("I-LOC"), ("I", "LOC"));

    // Error codes in ExampleDict parsing and Example::from_dict.
    assert_eq!(
        ExampleDict::from_json_str(r#"{"unknown_key": [1, 2]}"#)
            .unwrap_err()
            .code(),
        Some("E983")
    );
    assert_eq!(
        ExampleDict::from_json_str(r#"{"doc_annotation": {"bad_doc_key": 1}}"#)
            .unwrap_err()
            .code(),
        Some("E974")
    );
    assert_eq!(
        ExampleDict::from_json_str(r#"{"spans": "not_a_map"}"#)
            .unwrap_err()
            .code(),
        Some("E879")
    );
    assert_eq!(
        ExampleDict::from_json_str(r#"{"entities": 123}"#)
            .unwrap_err()
            .code(),
        Some("E973")
    );

    // Ambiguous links -> E980, unaligned link offsets -> E981.
    let ambig_link =
        ExampleDict::from_json_str(r#"{"links": {"0:5": {"Q1": 1.0, "Q2": 1.0}}}"#).unwrap();
    assert_eq!(
        Example::from_dict(doc.clone(), &ambig_link)
            .unwrap_err()
            .code(),
        Some("E980")
    );
    let bad_link_off = ExampleDict::from_json_str(r#"{"links": {"1:5": {"Q1": 1.0}}}"#).unwrap();
    assert_eq!(
        Example::from_dict(doc.clone(), &bad_link_off)
            .unwrap_err()
            .code(),
        Some("E981")
    );

    // Example::new strict E949 vs Example::from_alignment diff.
    let other_doc = Doc::from_words(Arc::clone(&vocab), &["Banana"], Some(&[false])).unwrap();
    assert_eq!(
        Example::new(doc.clone(), other_doc.clone())
            .unwrap_err()
            .code(),
        Some("E949")
    );
    let diff_align =
        Alignment::from_strings(&["Apple", "Inc.", "is", "in", "New", "York"], &["Banana"]);
    let ex_diff = Example::from_alignment(doc, other_doc, diff_align).unwrap();
    assert_eq!(ex_diff.len(), 6);
}

#[test]
fn golden_schedules_8_trajectories_match_upstream_python_numpy() {
    // 1. constant.v1
    let mut c = ConstantSchedule::new(0.005).unwrap();
    for _ in 0..4 {
        assert!((c.step() - 0.005).abs() < 1e-12);
    }

    // 2. constant_then.v1
    let inner = FloatSchedule::from_boxed(Box::new(DecayingSchedule::new(0.01, 0.25, 0).unwrap()));
    let mut ct = ConstantThenSchedule::new(0.05, 2, inner).unwrap();
    let ct_vals: Vec<f64> = (0..5).map(|_| ct.step()).collect();
    assert!((ct_vals[0] - 0.05).abs() < 1e-12);
    assert!((ct_vals[1] - 0.05).abs() < 1e-12);
    assert!((ct_vals[2] - 0.01).abs() < 1e-12);
    assert!((ct_vals[3] - 0.008).abs() < 1e-12);

    // 3. decaying.v1
    let mut d = DecayingSchedule::new(0.01, 0.25, 0).unwrap();
    let exp_d = [
        0.01,
        0.008,
        0.006_666_666_667,
        0.005_714_285_714,
        0.005,
        0.004_444_444_444,
    ];
    for &e in &exp_d {
        assert!((d.step() - e).abs() < 1e-10);
    }

    // 4. compounding.v1
    let mut comp = CompoundingSchedule::new(1.0, 5.0, 1.5).unwrap();
    let exp_comp = [1.0, 1.5, 2.25, 3.375, 5.0, 5.0];
    for &e in &exp_comp {
        assert!((comp.step() - e).abs() < 1e-12);
    }

    // 5. slanted_triangular.v1 (matches upstream for t <= num_steps; clamps >= 0.0 after)
    let mut st = SlantedTriangularSchedule::new(0.01, 20, 0.2, 10.0, 1.0, 0.0).unwrap();
    let exp_st = [
        0.00325, 0.0055, 0.00775, 0.01, 0.0094375, 0.008875, 0.0083125, 0.00775,
    ];
    for &e in &exp_st {
        assert!((st.step() - e).abs() < 1e-12);
    }
    for _ in 0..30 {
        assert!(st.step() >= 0.0);
    }

    // 6. warmup_linear.v1
    let mut wl = WarmupLinearSchedule::new(0.01, 3, 8).unwrap();
    let exp_wl = [
        0.0,
        0.003_333_333_333,
        0.006_666_666_667,
        0.01,
        0.008,
        0.006,
        0.004,
        0.002,
        0.0,
        0.0,
    ];
    for &e in &exp_wl {
        assert!((wl.step() - e).abs() < 1e-10);
    }

    // 7. cyclic_triangular.v1
    let mut cyc = CyclicTriangularSchedule::new(0.001, 0.01, 3).unwrap();
    let exp_cyc = [0.004, 0.007, 0.01, 0.007, 0.004, 0.001, 0.004, 0.007];
    for &e in &exp_cyc {
        assert!((cyc.step() - e).abs() < 1e-12);
    }

    // 8. plateau.v1
    let mut pl = PlateauSchedule::new(0.02, 0.5, 2, 0.005).unwrap();
    assert!((pl.step() - 0.02).abs() < 1e-12);
    pl.record_score(0.5).unwrap();
    pl.record_score(0.5).unwrap();
    pl.record_score(0.4).unwrap();
    assert!((pl.step() - 0.01).abs() < 1e-12);
}

#[test]
fn golden_optimizer_trajectories_match_upstream_thinc_with_parity_harness() {
    let grads: [[f32; 4]; 6] = [
        [0.5, -0.25, 1.2, -0.8],
        [-0.1, 0.4, 0.3, -0.2],
        [0.9, 0.1, -0.7, 0.6],
        [0.2, -0.5, 0.1, 0.3],
        [-0.3, 0.2, 0.4, -0.1],
        [0.15, -0.05, -0.25, 0.45],
    ];
    let tol = FloatTolerance::new(1e-5, 1e-4).unwrap();
    let key = (compute_node_key("test", &[0]), String::from("W"));

    // 1. AdamW (L2=0.01, L2_is_weight_decay=true, grad_clip=0.5, use_averages=true)
    let mut opt_adamw = Optimizer::adam(AdamConfig {
        learn_rate: FloatSchedule::constant(0.01).unwrap(),
        l2: FloatSchedule::constant(0.01).unwrap(),
        l2_is_weight_decay: true,
        grad_clip: FloatSchedule::constant(0.5).unwrap(),
        use_averages: true,
        ..AdamConfig::default()
    })
    .unwrap();
    let mut w = [1.0_f32, -0.5, 0.25, -2.0];
    for g_in in grads {
        let mut g = g_in;
        opt_adamw.step_param(&key, &mut w, &mut g).unwrap();
        assert_eq!(g, [0.0; 4]);
    }
    let exp_w_adamw = [0.9685744_f32, -0.50004303, 0.2148015, -1.9818335];
    let exp_ema_adamw = [0.9700728_f32, -0.49944395, 0.2171279, -1.9786603];
    assert!(compare_f32_slices(&w, &exp_w_adamw, tol).unwrap().passed);
    assert!(
        compare_f32_slices(opt_adamw.average_for(&key).unwrap(), &exp_ema_adamw, tol)
            .unwrap()
            .passed
    );

    // 2. Adam with coupled L2 before grad_clip (L2=0.05, L2_is_weight_decay=false, grad_clip=0.5)
    let mut opt_adam_l2 = Optimizer::adam(AdamConfig {
        learn_rate: FloatSchedule::constant(0.01).unwrap(),
        l2: FloatSchedule::constant(0.05).unwrap(),
        l2_is_weight_decay: false,
        grad_clip: FloatSchedule::constant(0.5).unwrap(),
        use_averages: true,
        ..AdamConfig::default()
    })
    .unwrap();
    let mut w2 = [1.0_f32, -0.5, 0.25, -2.0];
    for g_in in grads {
        let mut g = g_in;
        opt_adam_l2.step_param(&key, &mut w2, &mut g).unwrap();
    }
    let exp_w_l2 = [0.96191657_f32, -0.49737927, 0.21486731, -1.9735013];
    let exp_ema_l2 = [0.9643966_f32, -0.49732777, 0.2171917, -1.9719415];
    assert!(compare_f32_slices(&w2, &exp_w_l2, tol).unwrap().passed);
    assert!(
        compare_f32_slices(opt_adam_l2.average_for(&key).unwrap(), &exp_ema_l2, tol)
            .unwrap()
            .passed
    );

    // 3. SGD with weight decay (lr=0.1, L2=0.02, grad_clip=1.0)
    let mut opt_sgd = Optimizer::sgd(SgdConfig {
        learn_rate: FloatSchedule::constant(0.1).unwrap(),
        l2: FloatSchedule::constant(0.02).unwrap(),
        l2_is_weight_decay: true,
        grad_clip: FloatSchedule::constant(1.0).unwrap(),
        use_averages: true,
    })
    .unwrap();
    let mut w3 = [1.0_f32, -0.5, 0.25, -2.0];
    for g_in in grads {
        let mut g = g_in;
        opt_sgd.step_param(&key, &mut w3, &mut g).unwrap();
    }
    let exp_w_sgd = [0.8919621_f32, -0.4905678, 0.1695644, -2.016045];
    let exp_ema_sgd = [0.8962268_f32, -0.49230653, 0.16543561, -1.9965398];
    assert!(compare_f32_slices(&w3, &exp_w_sgd, tol).unwrap().passed);
    assert!(
        compare_f32_slices(opt_sgd.average_for(&key).unwrap(), &exp_ema_sgd, tol)
            .unwrap()
            .passed
    );

    // 4. RAdam (L2=0.01, L2_is_weight_decay=true, grad_clip=0.5)
    let mut opt_radam = Optimizer::radam(RAdamConfig {
        learn_rate: FloatSchedule::constant(0.01).unwrap(),
        l2: FloatSchedule::constant(0.01).unwrap(),
        l2_is_weight_decay: true,
        grad_clip: FloatSchedule::constant(0.5).unwrap(),
        use_averages: true,
        ..RAdamConfig::default()
    })
    .unwrap();
    let mut w4 = [1.0_f32, -0.5, 0.25, -2.0];
    for g_in in grads {
        let mut g = g_in;
        opt_radam.step_param(&key, &mut w4, &mut g).unwrap();
    }
    let exp_w_radam = [0.99578345_f32, -0.5009363, 0.24361217, -1.9958874];
    let exp_ema_radam = [0.995134_f32, -0.50052786, 0.24355432, -1.9942282];
    assert!(compare_f32_slices(&w4, &exp_w_radam, tol).unwrap().passed);
    assert!(
        compare_f32_slices(opt_radam.average_for(&key).unwrap(), &exp_ema_radam, tol)
            .unwrap()
            .passed
    );
}

#[test]
fn golden_scorer_all_annotations_roc_ties_and_weights() {
    // 1. ROC-AUC with ties matches upstream scikit-learn / spaCy formula (0.5833333333333333).
    let mut roc = ROCAUCScore::new();
    let y_true = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y_score = [0.9, 0.8, 0.8, 0.5, 0.5, 0.2, 0.1];
    for (&s, &g) in y_score.iter().zip(y_true.iter()) {
        roc.score_set(s, g);
    }
    assert!((roc.score().unwrap() - (7.0 / 12.0)).abs() < 1e-12);

    // 2. Full annotated example scored across every metric family.
    let vocab = Arc::new(Vocab::new());
    let mut pred = Doc::from_words(
        Arc::clone(&vocab),
        &["Apple", "grew", "."],
        Some(&[true, false, false]),
    )
    .unwrap();
    pred.token_mut(0).unwrap().set_tag_str("NNP").unwrap();
    pred.token_mut(0).unwrap().set_pos(Pos::Propn);
    pred.token_mut(0).unwrap().set_lemma_str("Apple").unwrap();
    pred.token_mut(0)
        .unwrap()
        .set_morph_str("Number=Sing")
        .unwrap();
    pred.token_mut(0).unwrap().set_dep_str("nsubj").unwrap();
    pred.token_mut(1).unwrap().set_tag_str("VBD").unwrap();
    pred.token_mut(1).unwrap().set_pos(Pos::Verb);
    pred.token_mut(1).unwrap().set_lemma_str("grow").unwrap();
    pred.token_mut(1)
        .unwrap()
        .set_morph_str("Tense=Past|VerbForm=Fin")
        .unwrap();
    pred.token_mut(1).unwrap().set_dep_str("ROOT").unwrap();
    pred.token_mut(2).unwrap().set_tag_str(".").unwrap();
    pred.token_mut(2).unwrap().set_pos(Pos::Punct);
    pred.token_mut(2).unwrap().set_lemma_str(".").unwrap();
    pred.token_mut(2).unwrap().set_dep_str("punct").unwrap();
    pred.set_head(0, 1).unwrap();
    pred.set_head(1, 1).unwrap();
    pred.set_head(2, 1).unwrap();
    pred.set_sent_starts_from_heads();

    let org = vocab.strings().add("ORG").unwrap();
    let q312 = vocab.strings().add("Q312").unwrap();
    pred.set_ents(
        &[SpanRecord {
            start: 0,
            end: 1,
            label: org,
            kb_id: q312,
            id: 0,
        }],
        SetEntsDefault::Outside,
    )
    .unwrap();
    pred.set_span_group(
        "sc",
        SpanGroup::with_spans("sc", vec![SpanRecord::with_label(0, 1, org)]),
    )
    .unwrap();
    pred.cats_mut().insert(String::from("TECH"), 0.9);
    pred.cats_mut().insert(String::from("NEWS"), 0.1);

    let mut gold = pred.clone();
    // Perturb one tag on gold to verify partial accuracy (< 1.0).
    gold.token_mut(2).unwrap().set_tag_str("PUNCT").unwrap();

    let ex = Example::new(pred, gold).unwrap();
    let mut scorer = Scorer::new();
    scorer.spans_keys = vec![String::from("sc")];
    let scores = scorer.score(std::slice::from_ref(&ex)).unwrap();

    assert_eq!(
        scores.get("token_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert!(
        (scores.get("tag_acc").and_then(ScoreValue::as_f64).unwrap() - (2.0 / 3.0)).abs() < 1e-12
    );
    assert_eq!(
        scores.get("pos_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("morph_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("morph_micro_f").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("lemma_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("sents_f").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("dep_uas").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("dep_las").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(scores.get("ents_f").and_then(ScoreValue::as_f64), Some(1.0));
    assert_eq!(
        scores.get("spans_sc_f").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("nel_score").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        scores.get("nel_score_desc"),
        Some(&ScoreValue::Text(String::from("micro F")))
    );

    // Binary exclusive textcat with positive_label sets cats_score_desc = "F (TECH)".
    let cat_bin = score_cats(
        std::slice::from_ref(&ex),
        "cats",
        &[String::from("TECH"), String::from("NEWS")],
        false,
        Some("TECH"),
        None,
    )
    .unwrap();
    assert_eq!(
        cat_bin.get("cats_score_desc"),
        Some(&ScoreValue::Text(String::from("F (TECH)")))
    );
    assert_eq!(
        cat_bin.get("cats_score").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    // ScoreMap ExtValue & JSON roundtrip.
    let ext = score_map_to_ext_value(&scores);
    let back = score_map_from_ext_value(&ext).unwrap();
    assert_eq!(back.get("ents_f"), scores.get("ents_f"));
    let json = score_map_to_json_str(&scores).unwrap();
    assert!(json.contains("\"ents_f\":1.0"));

    // Empty examples produce None for token/attr/dep/sent/span/ner.
    let empty_scores = Scorer::new().score(&[]).unwrap();
    assert_eq!(empty_scores.get("token_acc"), Some(&ScoreValue::None));
    assert_eq!(empty_scores.get("tag_acc"), Some(&ScoreValue::None));
    assert_eq!(empty_scores.get("dep_las"), Some(&ScoreValue::None));
    assert_eq!(empty_scores.get("ents_f"), Some(&ScoreValue::None));
    assert_eq!(empty_scores.get("sents_f"), Some(&ScoreValue::None));

    // Weight combination helpers.
    let weights = BTreeMap::from([
        (String::from("ents_f"), Some(0.5)),
        (String::from("dep_las"), Some(0.5)),
    ]);
    assert!((combine_score_weights(&scores, &weights) - 1.0).abs() < 1e-12);
    assert!((weighted_score_total(&scores, &weights).unwrap() - 1.0).abs() < 1e-12);
    let merged = merge_score_weights(&[weights], &BTreeMap::new());
    assert_eq!(merged.get("ents_f"), Some(&Some(0.5)));

    // Keep direct scoring functions exercised.
    let _ = (
        score_tokenization(&[]),
        score_token_attr(&[], AttrId::Tag, "tag").unwrap(),
        score_token_attr_per_feat(&[], AttrId::Morph, "morph").unwrap(),
        score_deps(&[], "dep", &["p", "punct"]).unwrap(),
        score_sents(&[]).unwrap(),
        score_spans(&[], "spans_sc", Some("sc"), true, true).unwrap(),
        get_ner_prf(&[]).unwrap(),
        score_links(&[], &["NIL"]).unwrap(),
    );
}

#[test]
fn integration_v3_config_resolution_corpus_batcher_augmenter_and_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<Alignment>();
    assert_send_sync::<Example>();
    assert_send_sync::<ExampleDict>();
    assert_send_sync::<EntityAnnotations>();
    assert_send_sync::<CorpusConfig>();
    assert_send_sync::<Corpus>();
    assert_send_sync::<JsonlCorpus>();
    assert_send_sync::<PlainTextCorpus>();
    assert_send_sync::<Augmenter>();
    assert_send_sync::<OrthVariants>();
    assert_send_sync::<SingleOrthVariant>();
    assert_send_sync::<CombinedAugmenterConfig>();
    assert_send_sync::<PRFScore>();
    assert_send_sync::<PrfSummary>();
    assert_send_sync::<ROCAUCScore>();
    assert_send_sync::<ScoreValue>();
    assert_send_sync::<ScoreMap>();
    assert_send_sync::<Scorer>();
    assert_send_sync::<FloatSchedule>();
    assert_send_sync::<Optimizer>();
    assert_send_sync::<OptimizerKind>();
    assert_send_sync::<TrainingDispatchRegistry>();
    assert_send_sync::<CorpusReaderFactory>();
    assert_send_sync::<ReadLabelsResult>();
    assert_send_sync::<BatcherFactory>();
    assert_send_sync::<AugmenterFactory>();
    assert_send_sync::<ScorerFn>();
    assert_send_sync::<ScheduleFactory>();
    assert_send_sync::<OptimizerFactory>();

    let nlp = blank("xx").unwrap();
    let dir =
        std::env::temp_dir().join(format!("spacy_training_golden_cfg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let spacy_path = dir.join("train.spacy");
    let mut bin = DocBin::new();
    for text in ["Alpha one.", "Beta two three.", "Gamma four five six."] {
        bin.add(&nlp.make_doc(text).unwrap()).unwrap();
    }
    bin.to_disk(&spacy_path).unwrap();

    let cfg_str = format!(
        r#"
[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = "{}"
gold_preproc = true
max_length = 0
limit = 0

[corpora.train.augmenter]
@augmenters = "spacy.lower_case.v1"
level = 1.0
seed = 7

[training]

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 2

[training.optimizer]
@optimizers = "RAdam.v1"
learn_rate = 0.002
L2 = 0.01

[components]

[components.parser]

[components.parser.scorer]
@scorers = "spacy.parser_scorer.v1"
"#,
        spacy_path.display()
    );

    let hub = builtin_training_registry_hub().unwrap();
    let cfg = Config::from_str(&cfg_str).unwrap();
    let resolved = cfg.resolve(&hub).unwrap();

    let reader = resolved
        .get_object_as::<CorpusReaderFactory>("corpora.train")
        .unwrap();
    let examples = reader.read(&nlp).unwrap();
    assert_eq!(examples.len(), 3);
    assert_eq!(examples[0].text(), "alpha one.");

    let batcher = resolved
        .get_object_as::<BatcherFactory>("training.batcher")
        .unwrap();
    let batches = batcher.batch(examples.clone()).unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].len(), 2);
    assert_eq!(batches[1].len(), 1);

    let opt = resolved
        .get_object_as::<OptimizerFactory>("training.optimizer")
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(opt.kind(), OptimizerKind::RAdam);

    let scorer = resolved
        .get_object_as::<ScorerFn>("components.parser.scorer")
        .unwrap();
    let scored = scorer.score(&examples).unwrap();
    assert!(scored.contains_key("dep_las"));

    // Verify all batcher/augmenter/projectivize public functions remain linked.
    let _ = (
        lower_casing_augmenter(0.5, 1).unwrap(),
        orth_variants_augmenter(0.5, 0.0, OrthVariants::default(), 1).unwrap(),
        combined_augmenters(CombinedAugmenterConfig::default()).unwrap(),
        minibatch_by_words(
            vec![1usize, 2],
            FloatSchedule::constant(3.0).unwrap(),
            0.2,
            false,
            |&x| x,
        )
        .unwrap(),
        minibatch_by_padded(
            vec![1usize, 2],
            FloatSchedule::constant(4.0).unwrap(),
            4,
            false,
            |&x| x,
        )
        .unwrap(),
        minibatch_by_sequence(vec![1usize, 2], FloatSchedule::constant(2.0).unwrap()).unwrap(),
        projectivize_parse(&[0], &[String::from("ROOT")]).unwrap(),
    );

    // Invalid missing path in @readers -> E913.
    let bad_cfg = Config::from_str(
        r#"
[corpora]
[corpora.train]
@readers = "spacy.Corpus.v1"
path = null
"#,
    )
    .unwrap();
    assert_eq!(bad_cfg.resolve(&hub).unwrap_err().code(), Some("E913"));
    let _ = SpacyError::InvalidInput(String::from("ok"));
    let _ = std::fs::remove_dir_all(&dir);
}
