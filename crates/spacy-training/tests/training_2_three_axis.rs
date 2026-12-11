//! Three-axis offline verification suite for `training-2` (`DQ-188`~`DQ-200`):
//! - Axis 1: Python/NumPy golden parity (`spacy_tensor::parity`) and central finite-difference
//!   verification for `thinc/loss.py` losses (`label_smoothing` included), `cpu_log_loss`,
//!   and `ArcEager`/`BiluoPushDown` dynamic oracles.
//! - Axis 2: Evaluation of `Tokenizer` + all 7 rule pipes and synthetic convergence, rehearsal,
//!   and error-path verification across all 10 neural components (14 factories including aliases).
//! - Axis 3: Full `LanguageTrainingExt` E2E with shared `Tok2Vec` + multi-listener pipeline
//!   (`tagger`, `parser`, `ner`), `annotating_components`, `exclude`, `with_averages_named`,
//!   `evaluate`/`evaluate_per_component`, `to_disk`/`load`, and `TrainingDispatchRegistry`.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy_core::attrs::AttrId;
use spacy_core::lookups::{LookupValue, Lookups};
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_infra::config::{Config, ConfigSection};
use spacy_infra::error::Result;
use spacy_language::language::{Language, PipePosition};
use spacy_language::pipeline::{FactoryMeta, Pipe};
use spacy_ml::models::{
    SpanSuggester, build_bow_text_classifier, build_edit_tree_lemmatizer_model,
    build_hash_embed_cnn_tok2vec, build_linear_logistic, build_mean_max_reducer,
    build_nel_encoder_v2, build_spancat_model, build_tagger_model, build_tb_parser_model,
    build_tok2vec_model, character_embed, maxout_window_encoder, tok2vec_listener,
};
use spacy_ml::parser_internals::arc_eager::{BREAK, LEFT, REDUCE, RIGHT, SHIFT};
use spacy_ml::parser_internals::ner::{BEGIN, IN, LAST, OUT, UNIT};
use spacy_ml::parser_internals::{ArcEager, BiluoPushDown, TransitionSystem};
use spacy_ml::pipeline::{
    DependencyParser, EditTreeLemmatizer, EntityLinker, EntityLinkerOptions, EntityRecognizer,
    Morphologizer, Senter, SpanCategorizer, Tagger, TextCategorizer, Tok2Vec, TrainablePipe,
    TransitionParserOptions, connect_tok2vec_listeners,
};
use spacy_ml::thinc::layers::softmax;
use spacy_ml::thinc::model::ThincValue;
use spacy_ml::{LoadOptions, blank, from_config, load_with_options};
use spacy_rules::kb::InMemoryLookupKB;
use spacy_rules::pipeline::{
    AttributeRuler, AttributeRulerRule, EntityRuler, EntityRulerPattern, Lemmatizer,
    LemmatizerLangRules, LemmatizerMode, MergeEntities, MergeSubtokens, Sentencizer, SpanRuler,
    SpanRulerOptions, SpanRulerPattern,
};
use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
use spacy_tensor::{CpuOps, Floats2d};
use spacy_training::components::{
    begin_tok2vec_batch, categorical_crossentropy, cosine_distance, cpu_log_loss,
    finish_tok2vec_batch, initialize_lemmatizer_with_lookups, l2_distance,
    sequence_categorical_crossentropy, to_categorical,
};
use spacy_training::example::{Example, ExampleDict};
use spacy_training::optimizer::{AdamConfig, Optimizer};
use spacy_training::oracle::{INVALID_ACTION_COST, set_arc_eager_costs, set_biluo_costs};
use spacy_training::registry::ScorerFn;
use spacy_training::schedule::{DecayingSchedule, FloatSchedule};
use spacy_training::scorer::{ScoreMap, ScoreValue};
use spacy_training::traits::{
    EvaluateOptions, InitializeOptions, LanguageTrainingExt, RehearseOptions, ScorablePipe,
    TokenizerScoringExt, TrainableComponent, TrainingDispatchRegistry, TransitionOracle,
    UpdateOptions,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "spacy_training_2_{prefix}_{}_{id}",
        std::process::id()
    ))
}

fn make_adam(lr: f64) -> Optimizer {
    let cfg = AdamConfig {
        learn_rate: FloatSchedule::constant(lr).unwrap(),
        l2: FloatSchedule::constant(0.0).unwrap(),
        ..AdamConfig::default()
    };
    Optimizer::adam(cfg).unwrap()
}

// =============================================================================
// AXIS 1: Python/NumPy Golden Parity + Central Finite Differences + Oracles
// =============================================================================

#[test]
fn axis1_thinc_losses_and_cpu_log_loss_match_python_numpy_goldens_and_finite_diff() {
    let tol = FloatTolerance::new(1e-5, 1e-4).unwrap();

    // 1. to_categorical + CategoricalCrossentropy (label_smoothing=0.15, missing, neg_prefix)
    let guesses = Floats2d::from_vec(
        4,
        3,
        vec![0.7, 0.2, 0.1, 0.1, 0.6, 0.3, 0.2, 0.3, 0.5, 0.25, 0.5, 0.25],
    )
    .unwrap();
    let targets = [Some(0), None, Some(2), None];
    let negs = [None, None, None, Some(1)];
    let (grad_cc, loss_cc) =
        categorical_crossentropy(&guesses, &targets, Some(&negs), true, 0.15).unwrap();
    let expected_cc_grad: [f32; 12] = [
        -0.03750001,
        0.03125,
        0.00625,
        0.0,
        0.0,
        0.0,
        0.03125,
        0.05625,
        -0.08750001,
        0.0,
        0.125,
        0.0,
    ];
    let report = compare_f32_slices(grad_cc.as_slice().unwrap(), &expected_cc_grad, tol).unwrap();
    assert!(report.passed, "CC grad mismatch: {report:?}");
    assert!((loss_cc - 0.02984375196043414_f64).abs() < 1e-6);

    // to_categorical validation bounds
    assert!(to_categorical(&[0], 1, 0.1).is_err());
    assert!(to_categorical(&[0], 3, 0.7).is_err());
    assert!(to_categorical(&[0], 3, -0.01).is_err());

    // SequenceCategoricalCrossentropy normalization check (2 docs -> divide inner unnorm by 2)
    let (seq_grads, seq_loss) = sequence_categorical_crossentropy(
        &[guesses.clone(), guesses.clone()],
        &[targets.to_vec(), targets.to_vec()],
        Some(&[negs.to_vec(), negs.to_vec()]),
        true,
        0.15,
    )
    .unwrap();
    assert_eq!(seq_grads.len(), 2);
    assert!(seq_loss > 0.0 && seq_loss.is_finite());

    // 2. L2Distance (normalize=true)
    let g_l2 = Floats2d::from_vec(2, 3, vec![0.5, -1.0, 2.0, 1.5, 0.25, -0.5]).unwrap();
    let t_l2 = Floats2d::from_vec(2, 3, vec![1.0, -0.5, 1.0, 0.5, 0.75, 0.5]).unwrap();
    let (grad_l2, loss_l2) = l2_distance(&g_l2, &t_l2, true).unwrap();
    let expected_l2_grad = [-0.25_f32, -0.25, 0.5, 0.5, -0.25, -0.5];
    let report_l2 =
        compare_f32_slices(grad_l2.as_slice().unwrap(), &expected_l2_grad, tol).unwrap();
    assert!(report_l2.passed, "L2 grad mismatch: {report_l2:?}");
    assert!((loss_l2 - 0.9375_f64).abs() < 1e-7);

    // 3. CosineDistance (normalize=false, ignore_zeros=true) + central finite differences
    let g_cos =
        Floats2d::from_vec(3, 3, vec![1.0, 2.0, -1.0, 0.5, -0.5, 1.5, 2.0, 1.0, 0.0]).unwrap();
    let t_cos =
        Floats2d::from_vec(3, 3, vec![0.5, 1.0, 0.5, 0.0, 0.0, 0.0, -1.0, 2.0, 1.0]).unwrap();
    let (grad_cos, loss_cos) = cosine_distance(&g_cos, &t_cos, false, true).unwrap();
    let expected_cos_grad: [f32; 9] = [
        -0.05555556,
        -0.11111111,
        -0.277_777_8,
        0.0,
        0.0,
        0.0,
        0.18257419,
        -0.36514837,
        -0.18257419,
    ];
    let report_cos =
        compare_f32_slices(grad_cos.as_slice().unwrap(), &expected_cos_grad, tol).unwrap();
    assert!(report_cos.passed, "Cosine grad mismatch: {report_cos:?}");
    assert!((loss_cos - 1.3333333219824017_f64).abs() < 1e-5);

    // Central finite-difference verification of CosineDistance gradient
    let eps = 1e-4_f32;
    let base_g = g_cos.as_slice().unwrap().to_vec();
    for idx in 0..base_g.len() {
        let mut plus = base_g.clone();
        let mut minus = base_g.clone();
        plus[idx] += eps;
        minus[idx] -= eps;
        let (_, lp) = cosine_distance(
            &Floats2d::from_vec(3, 3, plus).unwrap(),
            &t_cos,
            false,
            true,
        )
        .unwrap();
        let (_, lm) = cosine_distance(
            &Floats2d::from_vec(3, 3, minus).unwrap(),
            &t_cos,
            false,
            true,
        )
        .unwrap();
        let num_grad = ((lp - lm) / f64::from(2.0 * eps)) as f32;
        let ana_grad = grad_cos.as_slice().unwrap()[idx];
        assert!(
            (num_grad - ana_grad).abs() < 2e-3,
            "Cosine finite diff mismatch at {idx}: num={num_grad}, ana={ana_grad}"
        );
    }

    // 4. cpu_log_loss golden + central finite difference of log(Z) - log(gZ)
    let scores = [1.2_f32, -0.5, 0.8, 2.1, 0.3];
    let costs = [0.0_f32, 1.0, 0.0, 9000.0, 2.0];
    let valid = [true, true, true, false, true];
    let mut d_log = [0.0_f32; 5];
    cpu_log_loss(&scores, &costs, &valid, &mut d_log).unwrap();
    let expected_log: [f32; 5] = [-0.38678628, 0.03871089, -0.25927059, 0.5211933, 0.08615267];
    let report_log = compare_f32_slices(&d_log, &expected_log, tol).unwrap();
    assert!(report_log.passed, "cpu_log_loss mismatch: {report_log:?}");

    let log_obj = |s: &[f64]| -> f64 {
        let max_s = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z = 1e-10 + s.iter().map(|&x| (x - max_s).exp()).sum::<f64>();
        let gmax = s[0].max(s[2]);
        let gz = 1e-10 + (s[0] - gmax).exp() + (s[2] - gmax).exp();
        (z.ln() + max_s) - (gz.ln() + gmax)
    };
    let s64: Vec<f64> = scores.iter().map(|&v| f64::from(v)).collect();
    let h = 1e-6_f64;
    for i in 0..5 {
        let mut sp = s64.clone();
        let mut sm = s64.clone();
        sp[i] += h;
        sm[i] -= h;
        let num = (log_obj(&sp) - log_obj(&sm)) / (2.0 * h);
        assert!(
            (num - f64::from(d_log[i])).abs() < 1e-5,
            "cpu_log_loss finite diff mismatch at {i}: num={num}, ana={}",
            d_log[i]
        );
    }
}

#[test]
fn axis1_arc_eager_and_biluo_dynamic_oracle_goldens() {
    let nlp = blank("en").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    // --- ArcEager oracle: "Dogs chase cats" (heads: [1, 1, 1], deps: ["nsubj", "ROOT", "dobj"]) ---
    let pred = Doc::from_words(Arc::clone(&vocab), &["Dogs", "chase", "cats"], None).unwrap();
    let mut gold = pred.clone();
    gold.set_head(0, 1).unwrap();
    gold.set_head(1, 1).unwrap();
    gold.set_head(2, 1).unwrap();
    gold.token_mut(0).unwrap().set_dep_str("nsubj").unwrap();
    gold.token_mut(1).unwrap().set_dep_str("ROOT").unwrap();
    gold.token_mut(2).unwrap().set_dep_str("dobj").unwrap();
    gold.set_sent_starts_from_heads();
    let eg = Example::new(pred.clone(), gold).unwrap();

    let mut ae = ArcEager::new(Arc::clone(vocab.strings())).unwrap();
    ae.initialize_with_labels(&["nsubj", "dobj", "ROOT"], false)
        .unwrap();
    let gs = ae.init_gold_batch(&[eg]).unwrap().pop().unwrap();
    let mut st = ae.init_state(&pred, 0);

    let find_move = |m: u8, lbl: &str| -> usize {
        let h = if lbl.is_empty() {
            0
        } else {
            vocab.strings().add(lbl).unwrap()
        };
        ae.transitions()
            .iter()
            .position(|t| t.move_id == m && t.label == h)
            .unwrap()
    };

    // Initial state: stack=[], buffer=[0, 1, 2]. Only SHIFT is valid & 0-cost.
    let shift_idx = find_move(SHIFT, "");
    let reduce_idx = find_move(REDUCE, "");
    let left_nsubj = find_move(LEFT, "nsubj");
    let left_dobj = find_move(LEFT, "dobj");
    let right_dobj = find_move(RIGHT, "dobj");
    let break_root = find_move(BREAK, "ROOT");

    assert_eq!(ae.get_cost(&st, &gs, shift_idx).unwrap(), 0.0);
    assert_eq!(
        ae.get_cost(&st, &gs, reduce_idx).unwrap(),
        INVALID_ACTION_COST
    );
    assert_eq!(ae.get_cost(&st, &gs, break_root).unwrap(), 1.0); // B(1) is not sent_start

    // Apply SHIFT -> stack=[0], buffer=[1, 2].
    ae.transition(&mut st, shift_idx).unwrap();
    // LEFT-nsubj attaches 1 -> 0 (gold arc & gold label) => cost 0.0!
    assert_eq!(ae.get_cost(&st, &gs, left_nsubj).unwrap(), 0.0);
    // LEFT-dobj attaches 1 -> 0 (gold arc, wrong label) => cost 1.0!
    assert_eq!(ae.get_cost(&st, &gs, left_dobj).unwrap(), 1.0);
    // SHIFT pushes 1 while 0 is its kid in stack => push_cost = 1.0!
    assert_eq!(ae.get_cost(&st, &gs, shift_idx).unwrap(), 1.0);

    // Apply LEFT-nsubj -> stack=[], buffer=[1, 2], then SHIFT -> stack=[1], buffer=[2].
    ae.transition(&mut st, left_nsubj).unwrap();
    ae.transition(&mut st, shift_idx).unwrap();
    // RIGHT-dobj attaches 1 -> 2 (gold arc & gold label) => cost 0.0!
    assert_eq!(ae.get_cost(&st, &gs, right_dobj).unwrap(), 0.0);

    // Missing heads/labels yield 0-cost for matching actions without panic.
    let pred_missing = Doc::from_words(Arc::clone(&vocab), &["a", "b"], None).unwrap();
    let eg_missing = Example::new(pred_missing.clone(), pred_missing.clone()).unwrap();
    let gs_missing = ae.init_gold_batch(&[eg_missing]).unwrap().pop().unwrap();
    let mut st_m = ae.init_state(&pred_missing, 0);
    ae.transition(&mut st_m, shift_idx).unwrap();
    let mut valid_m = vec![false; ae.n_moves()];
    let mut costs_m = vec![0.0_f32; ae.n_moves()];
    set_arc_eager_costs(&ae, &st_m, &gs_missing, &mut valid_m, &mut costs_m).unwrap();
    assert_eq!(costs_m[left_nsubj], 0.0);
    assert_eq!(costs_m[right_dobj], 0.0);

    // --- BiluoPushDown oracle: "Apple Inc hired Bob" -> [B-ORG, L-ORG, O, U-PERSON] ---
    let pred_ner =
        Doc::from_words(Arc::clone(&vocab), &["Apple", "Inc", "hired", "Bob"], None).unwrap();
    let mut gold_ner = pred_ner.clone();
    let org_id = vocab.strings().add("ORG").unwrap();
    let per_id = vocab.strings().add("PERSON").unwrap();
    gold_ner
        .set_ents(
            &[
                SpanRecord::with_label(0, 2, org_id),
                SpanRecord::with_label(3, 4, per_id),
            ],
            SetEntsDefault::Outside,
        )
        .unwrap();
    // Add a forbidden span (0..1, PERSON) under incorrect_spans_key = "neg"
    gold_ner
        .set_span_group(
            "neg",
            SpanGroup::with_spans("neg", vec![SpanRecord::with_label(0, 1, per_id)]),
        )
        .unwrap();
    let eg_ner = Example::new(pred_ner.clone(), gold_ner).unwrap();

    let mut ner_moves = BiluoPushDown::new(Arc::clone(vocab.strings()));
    ner_moves.set_neg_key(Some(String::from("neg")));
    ner_moves
        .initialize_with_labels(&["ORG", "PERSON"])
        .unwrap();
    let gs_ner = ner_moves.init_gold_batch(&[eg_ner]).unwrap().pop().unwrap();
    let mut st_ner = ner_moves.init_state(&pred_ner, 0);

    let b_org = ner_moves.lookup_transition(BEGIN, org_id).unwrap();
    let b_per = ner_moves.lookup_transition(BEGIN, per_id).unwrap();
    let l_org = ner_moves.lookup_transition(LAST, org_id).unwrap();
    let i_org = ner_moves.lookup_transition(IN, org_id).unwrap();
    let u_per = ner_moves.lookup_transition(UNIT, per_id).unwrap();
    let out_idx = ner_moves.lookup_transition(OUT, 0).unwrap();

    // Token 0 ("Apple"): gold B-ORG. B-ORG=0, B-PERSON=1, O=1, U-PERSON gets +1 (wrong move) +1 (forbidden neg span) = 2.0.
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, b_org).unwrap(), 0.0);
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, b_per).unwrap(), 1.0);
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, out_idx).unwrap(), 1.0);
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, u_per).unwrap(), 2.0);
    // When predicted doc also carries the forbidden span, U-PERSON is invalid (cost = 9000.0).
    let mut pred_with_neg = pred_ner.clone();
    pred_with_neg
        .set_span_group(
            "neg",
            SpanGroup::with_spans("neg", vec![SpanRecord::with_label(0, 1, per_id)]),
        )
        .unwrap();
    let st_with_neg = ner_moves.init_state(&pred_with_neg, 0);
    assert_eq!(
        ner_moves.get_cost(&st_with_neg, &gs_ner, u_per).unwrap(),
        INVALID_ACTION_COST
    );

    // Apply B-ORG -> token 1 ("Inc"): gold L-ORG. L-ORG=0, I-ORG=1 (not sunk).
    ner_moves.transition(&mut st_ner, b_org).unwrap();
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, l_org).unwrap(), 0.0);
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, i_org).unwrap(), 1.0);

    // Apply L-ORG -> token 2 ("hired"): gold O.
    ner_moves.transition(&mut st_ner, l_org).unwrap();
    assert_eq!(ner_moves.get_cost(&st_ner, &gs_ner, out_idx).unwrap(), 0.0);
    ner_moves.transition(&mut st_ner, out_idx).unwrap();
    // Token 3 ("Bob"): gold U-PERSON.
    let mut v_ner = vec![false; ner_moves.n_moves()];
    let mut c_ner = vec![0.0_f32; ner_moves.n_moves()];
    set_biluo_costs(&ner_moves, &st_ner, &gs_ner, &mut v_ner, &mut c_ner).unwrap();
    assert_eq!(c_ner[u_per], 0.0);
    assert_eq!(c_ner[out_idx], 1.0);

    // Conflicting positive & negative span triggers E868.
    let mut conflict_gold = pred_ner.clone();
    conflict_gold
        .set_ents(
            &[SpanRecord::with_label(0, 2, org_id)],
            SetEntsDefault::Outside,
        )
        .unwrap();
    conflict_gold
        .set_span_group(
            "neg",
            SpanGroup::with_spans("neg", vec![SpanRecord::with_label(0, 2, org_id)]),
        )
        .unwrap();
    let conflict_eg = Example::new(pred_ner, conflict_gold).unwrap();
    let err = ner_moves.init_gold_batch(&[conflict_eg]).unwrap_err();
    assert_eq!(err.code(), Some("E868"));
}

// =============================================================================
// AXIS 2A: Tokenizer + All 7 Rule Pipes Evaluation & Lightweight Init
// =============================================================================

#[test]
fn axis2_tokenizer_and_all_7_rule_pipes_scoring_and_lightweight_init() {
    let nlp = blank("en").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    // Build rich reference + predicted docs covering sents, ents, spans, tag, pos, morph, lemma.
    let mut pred = nlp.make_doc("Apple ran. Bob swam.").unwrap();
    let mut gold = pred.clone();

    let org_id = vocab.strings().add("ORG").unwrap();
    let per_id = vocab.strings().add("PERSON").unwrap();

    // Sentencizer
    let sentencizer = Sentencizer::new("sentencizer");
    sentencizer.call(&mut pred).unwrap();
    sentencizer.call(&mut gold).unwrap();

    // EntityRuler
    let mut ent_ruler = EntityRuler::new(Arc::clone(&vocab), "entity_ruler").unwrap();
    ent_ruler
        .add_patterns(vec![
            EntityRulerPattern::phrase("ORG", "Apple"),
            EntityRulerPattern::phrase("PERSON", "Bob"),
        ])
        .unwrap();
    ent_ruler.call(&mut pred).unwrap();
    gold.set_ents(
        &[
            SpanRecord::with_label(0, 1, org_id),
            SpanRecord::with_label(3, 4, per_id),
        ],
        SetEntsDefault::Outside,
    )
    .unwrap();

    // AttributeRuler (sets tag, pos, morph, lemma)
    let mut attr_ruler = AttributeRuler::new(Arc::clone(&vocab), "attribute_ruler");
    let pat_ran: Vec<spacy_rules::matcher::TokenPattern> =
        spacy_rules::matcher::parse_token_patterns_from_json(r#"[{"ORTH": "ran"}]"#, true).unwrap();
    let mut attrs_ran = BTreeMap::new();
    attrs_ran.insert(
        AttrId::Tag,
        spacy_core::TokenAttrValue::Text(String::from("VBD")),
    );
    attrs_ran.insert(AttrId::Pos, spacy_core::TokenAttrValue::Pos(Pos::Verb));
    attrs_ran.insert(
        AttrId::Morph,
        spacy_core::TokenAttrValue::Morph(String::from("Tense=Past|VerbForm=Fin")),
    );
    attrs_ran.insert(
        AttrId::Lemma,
        spacy_core::TokenAttrValue::Text(String::from("run")),
    );
    attr_ruler
        .add_rule(AttributeRulerRule::new(vec![pat_ran], attrs_ran, 0))
        .unwrap();
    attr_ruler.call(&mut pred).unwrap();
    attr_ruler.call(&mut gold).unwrap();

    // SpanRuler (both spans_key = Some("sc") AND annotate_ents = true)
    let mut sr_opts = SpanRulerOptions::new();
    sr_opts.spans_key = Some(String::from("sc"));
    sr_opts.annotate_ents = true;
    let mut span_ruler =
        SpanRuler::with_options(Arc::clone(&vocab), "span_ruler", sr_opts).unwrap();
    span_ruler
        .add(SpanRulerPattern::phrase("ORG", "Apple"))
        .unwrap();
    span_ruler.call(&mut pred).unwrap();
    span_ruler.call(&mut gold).unwrap();

    // Lemmatizer + lightweight lookups init
    let mut lemmatizer = Lemmatizer::with_options(
        Arc::clone(&vocab),
        "lemmatizer",
        LemmatizerMode::Lookup,
        true,
        LemmatizerLangRules::Default,
    );
    let mut lookups = Lookups::new();
    let tbl = lookups.add_table("lemma_lookup").unwrap();
    tbl.set("swam", LookupValue::String(String::from("swim")));
    initialize_lemmatizer_with_lookups(&mut lemmatizer, lookups).unwrap();
    lemmatizer.call(&mut pred).unwrap();
    lemmatizer.call(&mut gold).unwrap();
    assert_eq!(pred.get(4).unwrap().lemma_().unwrap().as_ref(), "swim");

    let ex = Example::new(pred, gold).unwrap();
    let batch = [ex];

    // TokenizerScoringExt
    let tok_s = nlp.tokenizer().score(&batch).unwrap();
    assert_eq!(
        tok_s.get("token_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    // Sentencizer
    let sent_s = sentencizer.score(&batch).unwrap();
    assert_eq!(
        sent_s.get("sents_f").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    // EntityRuler
    let er_s = ent_ruler.score(&batch).unwrap();
    assert_eq!(er_s.get("ents_f").and_then(ScoreValue::as_f64), Some(1.0));

    // AttributeRuler (tag, pos, morph, morph_micro_f, morph_per_feat, lemma)
    let ar_s = attr_ruler.score(&batch).unwrap();
    assert_eq!(ar_s.get("tag_acc").and_then(ScoreValue::as_f64), Some(1.0));
    assert_eq!(ar_s.get("pos_acc").and_then(ScoreValue::as_f64), Some(1.0));
    assert_eq!(
        ar_s.get("morph_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        ar_s.get("morph_micro_f").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert!(ar_s.contains_key("morph_per_feat"));
    assert_eq!(
        ar_s.get("lemma_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    // SpanRuler (both spans_sc_f and ents_f)
    let sr_s = span_ruler.score(&batch).unwrap();
    assert_eq!(
        sr_s.get("spans_sc_f").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(sr_s.get("ents_f").and_then(ScoreValue::as_f64), Some(1.0));

    // SpanRuler with neither spans_key nor annotate_ents -> empty ScoreMap
    let mut empty_opts = SpanRulerOptions::new();
    empty_opts.spans_key = None;
    empty_opts.annotate_ents = false;
    let empty_sr = SpanRuler::with_options(Arc::clone(&vocab), "sr_none", empty_opts).unwrap();
    assert!(empty_sr.score(&batch).unwrap().is_empty());

    // Lemmatizer
    let lem_s = lemmatizer.score(&batch).unwrap();
    assert_eq!(
        lem_s.get("lemma_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    // MergeEntities & MergeSubtokens
    let me = MergeEntities::new("merge_entities");
    let ms = MergeSubtokens::new("merge_subtokens");
    assert!(me.score(&batch).unwrap().is_empty());
    assert!(ms.score(&batch).unwrap().is_empty());
}

// =============================================================================
// AXIS 2B: All 10 Neural Components Convergence, Rehearsal, and Error Paths
// =============================================================================

#[test]
fn axis2_tok2vec_and_listener_two_stage_protocol_and_rehearse() {
    let nlp = blank("en").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    let t2v_model = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
    let mut t2v = Tok2Vec::new(
        Arc::clone(&vocab),
        t2v_model,
        "tok2vec",
        ConfigSection::new(),
    )
    .with_ops(Arc::new(CpuOps::deterministic()));

    let doc1 = nlp.make_doc("dogs run fast").unwrap();
    let doc2 = nlp.make_doc("cats jump high").unwrap();
    let exs = vec![
        Example::new(doc1.clone(), doc1).unwrap(),
        Example::new(doc2.clone(), doc2).unwrap(),
    ];

    // Error paths: empty examples -> E923, uninitialized update -> E143, invalid drop -> InvalidInput
    assert_eq!(
        TrainableComponent::initialize(&mut t2v, &[], None, 1)
            .unwrap_err()
            .code(),
        Some("E923")
    );
    assert_eq!(
        t2v.update(&exs, 0.0, None, None).unwrap_err().code(),
        Some("E143")
    );
    assert!(t2v.update(&exs, 1.0, None, None).is_err());

    TrainableComponent::initialize(&mut t2v, &exs, None, 42).unwrap();
    assert!(t2v.score(&exs).unwrap().is_empty());

    // Standalone update with 0 listeners passes cleanly with 0.0 loss.
    let mut opt = make_adam(0.01);
    let mut standalone_losses = BTreeMap::new();
    t2v.update(&exs, 0.0, Some(&mut opt), Some(&mut standalone_losses))
        .unwrap();
    assert_eq!(standalone_losses.get("tok2vec"), Some(&0.0));

    // Two-stage publish/collect with 2 downstream listeners (Tagger + Senter).
    let l1_model = build_tagger_model(tok2vec_listener(Some(8), "tok2vec"), None, false).unwrap();
    let mut tagger = Tagger::new(
        Arc::clone(&vocab),
        l1_model,
        "tagger",
        true,
        "!",
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));

    let l2_model =
        build_tagger_model(tok2vec_listener(Some(8), "tok2vec"), Some(2), false).unwrap();
    let mut senter = Senter::new(
        Arc::clone(&vocab),
        l2_model,
        "senter",
        true,
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));

    for (_, ch) in spacy_ml::models::find_listeners(tagger.model()) {
        ch.set_connected(true).unwrap();
        t2v.add_listener(ch);
    }
    for (_, ch) in spacy_ml::models::find_listeners(senter.model()) {
        ch.set_connected(true).unwrap();
        t2v.add_listener(ch);
    }

    // Build annotated examples for both listeners.
    let mut tagged_exs = exs.clone();
    for (i, tag) in ["NNS", "VBP", "RB"].iter().enumerate() {
        tagged_exs[0]
            .reference
            .token_mut(i)
            .unwrap()
            .set_tag_str(tag)
            .unwrap();
        tagged_exs[1]
            .reference
            .token_mut(i)
            .unwrap()
            .set_tag_str(tag)
            .unwrap();
    }
    tagged_exs[0]
        .reference
        .token_mut(0)
        .unwrap()
        .set_sent_start(Some(true))
        .unwrap();
    tagged_exs[0]
        .reference
        .token_mut(1)
        .unwrap()
        .set_sent_start(Some(false))
        .unwrap();
    tagged_exs[0]
        .reference
        .token_mut(2)
        .unwrap()
        .set_sent_start(Some(false))
        .unwrap();
    tagged_exs[1]
        .reference
        .token_mut(0)
        .unwrap()
        .set_sent_start(Some(true))
        .unwrap();
    tagged_exs[1]
        .reference
        .token_mut(1)
        .unwrap()
        .set_sent_start(Some(false))
        .unwrap();
    tagged_exs[1]
        .reference
        .token_mut(2)
        .unwrap()
        .set_sent_start(Some(false))
        .unwrap();

    // Populate sample doc.tensor for listener init.
    let mut sample_exs = tagged_exs.clone();
    let mut sample_docs: Vec<Doc> = sample_exs.iter().map(|e| e.predicted.clone()).collect();
    t2v.pipe_batch(&mut sample_docs).unwrap();
    for (e, d) in sample_exs.iter_mut().zip(sample_docs) {
        e.predicted = d;
    }
    TrainableComponent::initialize(&mut tagger, &sample_exs, None, 43).unwrap();
    TrainableComponent::initialize(&mut senter, &sample_exs, None, 44).unwrap();

    // Step 0 updates zero-initialized downstream Softmax weights; step 1 backprops non-zero d_tokvec.
    let mut t2v_loss = 0.0;
    for step in 0..2 {
        let mut losses = BTreeMap::new();
        let handle = begin_tok2vec_batch(&mut t2v, &tagged_exs, 0.0, 100 + step)
            .unwrap()
            .unwrap();
        tagger
            .update(&tagged_exs, 0.0, Some(&mut opt), Some(&mut losses))
            .unwrap();
        senter
            .update(&tagged_exs, 0.0, Some(&mut opt), Some(&mut losses))
            .unwrap();
        finish_tok2vec_batch(&mut t2v, handle, Some(&mut opt), Some(&mut losses)).unwrap();
        t2v_loss = *losses.get("tok2vec").unwrap();
    }
    assert!(t2v_loss > 0.0 && t2v_loss.is_finite());

    // Rehearse with snapshot after resume_training.
    t2v.resume_training(7).unwrap();
    let mut reh_losses = BTreeMap::new();
    t2v.rehearse(&tagged_exs, Some(&mut opt), Some(&mut reh_losses))
        .unwrap();
    assert!(reh_losses.contains_key("tok2vec"));
}

#[test]
fn axis2_tagger_morphologizer_senter_convergence_and_rehearse() {
    let nlp = blank("en").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    // --- 1. Tagger ---
    let t_docs = [
        (["dogs", "bark", "loudly"], ["NNS", "VBP", "RB"]),
        (["cats", "meow", "softly"], ["NNS", "VBP", "RB"]),
        (["birds", "fly", "quickly"], ["NNS", "VBP", "RB"]),
    ];
    let mut tag_exs = Vec::new();
    for (words, tags) in t_docs {
        let pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        let mut gold = pred.clone();
        for (i, t) in tags.iter().enumerate() {
            gold.token_mut(i).unwrap().set_tag_str(t).unwrap();
        }
        tag_exs.push(Example::new(pred, gold).unwrap());
    }
    let t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
    let tagger_model = build_tagger_model(t2v, None, false).unwrap();
    let mut tagger = Tagger::new(
        Arc::clone(&vocab),
        tagger_model,
        "tagger",
        true,
        "!",
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut tagger, &tag_exs, None, 11).unwrap();

    let score_tagger = |comp: &Tagger, exs: &[Example]| -> f64 {
        let eval_exs: Vec<Example> = exs
            .iter()
            .map(|e| {
                let mut d = e.predicted.clone();
                comp.call(&mut d).unwrap();
                Example::new(d, e.reference.clone()).unwrap()
            })
            .collect();
        comp.score(&eval_exs)
            .unwrap()
            .get("tag_acc")
            .and_then(ScoreValue::as_f64)
            .unwrap()
    };

    let init_tag_acc = score_tagger(&tagger, &tag_exs);
    let mut opt = make_adam(0.05);
    let mut first_loss = 0.0;
    let mut last_loss = 0.0;
    for step in 0..30 {
        let mut l = BTreeMap::new();
        tagger
            .update(&tag_exs, 0.0, Some(&mut opt), Some(&mut l))
            .unwrap();
        let v = l["tagger"];
        if step == 0 {
            first_loss = v;
        }
        last_loss = v;
    }
    let final_tag_acc = score_tagger(&tagger, &tag_exs);
    println!(
        "[AXIS2] Tagger: loss {first_loss:.4} -> {last_loss:.4}, tag_acc {init_tag_acc:.4} -> {final_tag_acc:.4}"
    );
    assert!(last_loss < first_loss, "Tagger loss did not decrease");
    assert!(final_tag_acc >= init_tag_acc && final_tag_acc >= 0.9);
    tagger.resume_training(1).unwrap();
    let mut rl = BTreeMap::new();
    tagger
        .rehearse(&tag_exs, Some(&mut opt), Some(&mut rl))
        .unwrap();
    assert!(rl["tagger"].is_finite());

    // --- 2. Morphologizer (CharacterEmbed) ---
    let m_docs = [
        (
            ["dogs", "ran"],
            [(Pos::Noun, "Number=Plur"), (Pos::Verb, "Tense=Past")],
        ),
        (
            ["cat", "runs"],
            [(Pos::Noun, "Number=Sing"), (Pos::Verb, "Tense=Pres")],
        ),
    ];
    let mut morph_exs = Vec::new();
    for (words, ann) in m_docs {
        let pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        let mut gold = pred.clone();
        for (i, (pos, morph)) in ann.iter().enumerate() {
            gold.token_mut(i).unwrap().set_pos(*pos);
            gold.token_mut(i).unwrap().set_morph_str(morph).unwrap();
        }
        morph_exs.push(Example::new(pred, gold).unwrap());
    }
    let char_emb = character_embed(8, 64, 8, 4, false, AttrId::Lower).unwrap();
    let enc = maxout_window_encoder(8, 1, 2, 1).unwrap();
    let m_t2v = build_tok2vec_model(char_emb, enc).unwrap();
    let m_model = build_tagger_model(m_t2v, None, false).unwrap();
    let mut morph = Morphologizer::new(
        Arc::clone(&vocab),
        m_model,
        "morphologizer",
        true,
        false,
        0.0,
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut morph, &morph_exs, None, 12).unwrap();

    let score_morph = |comp: &Morphologizer, exs: &[Example]| -> (f64, f64) {
        let eval_exs: Vec<Example> = exs
            .iter()
            .map(|e| {
                let mut d = e.predicted.clone();
                comp.call(&mut d).unwrap();
                Example::new(d, e.reference.clone()).unwrap()
            })
            .collect();
        let s = comp.score(&eval_exs).unwrap();
        (
            s.get("pos_acc").and_then(ScoreValue::as_f64).unwrap(),
            s.get("morph_acc").and_then(ScoreValue::as_f64).unwrap(),
        )
    };
    let (init_pos, init_morph) = score_morph(&morph, &morph_exs);
    let mut m_opt = make_adam(0.05);
    let mut m_first = 0.0;
    let mut m_last = 0.0;
    for step in 0..35 {
        let mut l = BTreeMap::new();
        morph
            .update(&morph_exs, 0.0, Some(&mut m_opt), Some(&mut l))
            .unwrap();
        let v = l["morphologizer"];
        if step == 0 {
            m_first = v;
        }
        m_last = v;
    }
    let (final_pos, final_morph) = score_morph(&morph, &morph_exs);
    println!(
        "[AXIS2] Morphologizer: loss {m_first:.4} -> {m_last:.4}, pos_acc {init_pos:.4} -> {final_pos:.4}, morph_acc {init_morph:.4} -> {final_morph:.4}"
    );
    assert!(m_last < m_first);
    assert!(final_morph >= init_morph && final_morph >= 0.75);
    morph.resume_training(2).unwrap();
    morph.rehearse(&morph_exs, Some(&mut m_opt), None).unwrap();

    // --- 3. Senter (fixed ["I", "S"]) ---
    let s_doc1_words: [&str; 4] = ["Hello", ".", "World", "."];
    let s_doc1_starts: [bool; 4] = [true, false, true, false];
    let s_doc2_words: [&str; 6] = ["Dogs", "bark", ".", "Cats", "sleep", "."];
    let s_doc2_starts: [bool; 6] = [true, false, false, true, false, false];
    let mut sent_exs = Vec::new();
    for (words, starts) in [
        (s_doc1_words.as_slice(), s_doc1_starts.as_slice()),
        (s_doc2_words.as_slice(), s_doc2_starts.as_slice()),
    ] {
        let pred = Doc::from_words(Arc::clone(&vocab), words, None).unwrap();
        let mut gold = pred.clone();
        for (i, &st) in starts.iter().enumerate() {
            gold.token_mut(i).unwrap().set_sent_start(Some(st)).unwrap();
        }
        sent_exs.push(Example::new(pred, gold).unwrap());
    }
    let s_t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
    let s_model = build_tagger_model(s_t2v, Some(2), false).unwrap();
    let mut senter = Senter::new(
        Arc::clone(&vocab),
        s_model,
        "senter",
        true,
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut senter, &sent_exs, None, 13).unwrap();

    let score_senter = |comp: &Senter, exs: &[Example]| -> f64 {
        let eval_exs: Vec<Example> = exs
            .iter()
            .map(|e| {
                let mut d = e.predicted.clone();
                comp.call(&mut d).unwrap();
                Example::new(d, e.reference.clone()).unwrap()
            })
            .collect();
        comp.score(&eval_exs)
            .unwrap()
            .get("sents_f")
            .and_then(ScoreValue::as_f64)
            .unwrap()
    };
    let init_sf = score_senter(&senter, &sent_exs);
    let mut s_opt = make_adam(0.05);
    let mut s_first = 0.0;
    let mut s_last = 0.0;
    for step in 0..35 {
        let mut l = BTreeMap::new();
        senter
            .update(&sent_exs, 0.0, Some(&mut s_opt), Some(&mut l))
            .unwrap();
        let v = l["senter"];
        if step == 0 {
            s_first = v;
        }
        s_last = v;
    }
    let final_sf = score_senter(&senter, &sent_exs);
    println!(
        "[AXIS2] Senter: loss {s_first:.4} -> {s_last:.4}, sents_f {init_sf:.4} -> {final_sf:.4}"
    );
    assert!(s_last < s_first);
    assert!(final_sf >= init_sf && final_sf >= 0.9);
    senter.resume_training(3).unwrap();
    senter.rehearse(&sent_exs, Some(&mut s_opt), None).unwrap();
}

#[test]
fn axis2_textcat_spancat_and_edit_tree_lemmatizer_convergence_and_errors() {
    let nlp = blank("en").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    // --- 4a. TextCategorizer exclusive ---
    let mut tc_exs = Vec::new();
    for (text, is_pos) in [
        ("great wonderful amazing love", true),
        ("happy bright sunny joy", true),
        ("terrible awful bad hate", false),
        ("sad dark gloomy pain", false),
    ] {
        let pred = nlp.make_doc(text).unwrap();
        let mut gold = pred.clone();
        gold.cats_mut()
            .insert(String::from("POS"), if is_pos { 1.0 } else { 0.0 });
        gold.cats_mut()
            .insert(String::from("NEG"), if is_pos { 0.0 } else { 1.0 });
        tc_exs.push(Example::new(pred, gold).unwrap());
    }
    let tc_model = build_bow_text_classifier(true, 1, false, None, 64).unwrap();
    let mut tc = TextCategorizer::new(
        Arc::clone(&vocab),
        tc_model,
        "textcat",
        true,
        0.5,
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut tc, &tc_exs, None, 21).unwrap();

    // Error paths: E851 (non-binary) & E895 (multiple positives) & empty cats row masking
    let mut bad_val_gold = nlp.make_doc("bad").unwrap();
    bad_val_gold.cats_mut().insert(String::from("POS"), 0.5);
    let bad_val_eg = Example::new(nlp.make_doc("bad").unwrap(), bad_val_gold).unwrap();
    assert_eq!(
        tc.update(&[bad_val_eg], 0.0, None, None)
            .unwrap_err()
            .code(),
        Some("E851")
    );
    let mut multi_pos_gold = nlp.make_doc("both").unwrap();
    multi_pos_gold.cats_mut().insert(String::from("POS"), 1.0);
    multi_pos_gold.cats_mut().insert(String::from("NEG"), 1.0);
    let multi_pos_eg = Example::new(nlp.make_doc("both").unwrap(), multi_pos_gold).unwrap();
    assert_eq!(
        tc.update(&[multi_pos_eg], 0.0, None, None)
            .unwrap_err()
            .code(),
        Some("E895")
    );
    // Unannotated doc in exclusive mode -> row masked -> zero loss!
    let empty_cat_eg = Example::new(
        nlp.make_doc("unannotated").unwrap(),
        nlp.make_doc("unannotated").unwrap(),
    )
    .unwrap();
    let mut empty_l = BTreeMap::new();
    tc.update(&[empty_cat_eg], 0.0, None, Some(&mut empty_l))
        .unwrap();
    assert_eq!(empty_l["textcat"], 0.0);

    let score_tc = |comp: &TextCategorizer, exs: &[Example]| -> f64 {
        let eval_exs: Vec<Example> = exs
            .iter()
            .map(|e| {
                let mut d = e.predicted.clone();
                comp.call(&mut d).unwrap();
                Example::new(d, e.reference.clone()).unwrap()
            })
            .collect();
        comp.score(&eval_exs)
            .unwrap()
            .get("cats_score")
            .and_then(ScoreValue::as_f64)
            .unwrap()
    };
    let init_tc_s = score_tc(&tc, &tc_exs);
    let mut tc_opt = make_adam(0.1);
    let mut tc_first = 0.0;
    let mut tc_last = 0.0;
    for step in 0..25 {
        let mut l = BTreeMap::new();
        tc.update(&tc_exs, 0.0, Some(&mut tc_opt), Some(&mut l))
            .unwrap();
        if step == 0 {
            tc_first = l["textcat"];
        }
        tc_last = l["textcat"];
    }
    let final_tc_s = score_tc(&tc, &tc_exs);
    println!(
        "[AXIS2] TextCat(exclusive): loss {tc_first:.4} -> {tc_last:.4}, cats_score {init_tc_s:.4} -> {final_tc_s:.4}"
    );
    assert!(tc_last < tc_first);
    assert!(final_tc_s >= init_tc_s && final_tc_s >= 0.9);
    tc.resume_training(1).unwrap();
    tc.rehearse(&tc_exs, Some(&mut tc_opt), None).unwrap();

    // --- 4b. TextCategorizer multilabel ---
    let mut tc_ml_exs = Vec::new();
    for (text, cats) in [
        ("rust compiler safe", &[("TECH", 1.0), ("SPORTS", 0.0)][..]),
        ("soccer goal match", &[("TECH", 0.0), ("SPORTS", 1.0)][..]),
        (
            "rust soccer analytics",
            &[("TECH", 1.0), ("SPORTS", 1.0)][..],
        ),
    ] {
        let pred = nlp.make_doc(text).unwrap();
        let mut gold = pred.clone();
        for &(k, v) in cats {
            gold.cats_mut().insert(k.to_string(), v);
        }
        tc_ml_exs.push(Example::new(pred, gold).unwrap());
    }
    let ml_model = build_bow_text_classifier(false, 1, false, None, 64).unwrap();
    let mut tc_ml = TextCategorizer::new(
        Arc::clone(&vocab),
        ml_model,
        "textcat_multilabel",
        false,
        0.5,
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut tc_ml, &tc_ml_exs, None, 22).unwrap();
    let init_ml_s = score_tc(&tc_ml, &tc_ml_exs);
    let mut ml_opt = make_adam(0.1);
    let mut ml_first = 0.0;
    let mut ml_last = 0.0;
    for step in 0..25 {
        let mut l = BTreeMap::new();
        tc_ml
            .update(&tc_ml_exs, 0.0, Some(&mut ml_opt), Some(&mut l))
            .unwrap();
        if step == 0 {
            ml_first = l["textcat_multilabel"];
        }
        ml_last = l["textcat_multilabel"];
    }
    let final_ml_s = score_tc(&tc_ml, &tc_ml_exs);
    println!(
        "[AXIS2] TextCat(multilabel): loss {ml_first:.4} -> {ml_last:.4}, cats_score {init_ml_s:.4} -> {final_ml_s:.4}"
    );
    assert!(ml_last < ml_first);
    assert!(final_ml_s >= init_ml_s);

    // --- 5a & 5b. SpanCategorizer (multi-label & single-label) ---
    let fruit_id = vocab.strings().add("FRUIT").unwrap();
    let mut sc_exs = Vec::new();
    for (words, span_start, span_end) in [
        (["eat", "fresh", "apple", "today"], 2, 3),
        (["buy", "sweet", "banana", "now"], 2, 3),
    ] {
        let pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        let mut gold = pred.clone();
        gold.set_span_group(
            "sc",
            SpanGroup::with_spans(
                "sc",
                vec![SpanRecord::with_label(span_start, span_end, fruit_id)],
            ),
        )
        .unwrap();
        sc_exs.push(Example::new(pred, gold).unwrap());
    }

    for (label_mode, singlelabel) in [("spancat(multi)", false), ("spancat_singlelabel", true)] {
        let t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
        let reducer = build_mean_max_reducer(16).unwrap();
        let scorer = if singlelabel {
            softmax(None, Some(16))
        } else {
            build_linear_logistic(None, Some(16)).unwrap()
        };
        let model = build_spancat_model(t2v, reducer, scorer).unwrap();
        let mut spancat = SpanCategorizer::new(
            Arc::clone(&vocab),
            model,
            SpanSuggester::Ngram { sizes: vec![1] },
            label_mode,
            "sc",
            if singlelabel { 0.0 } else { 0.5 },
            if singlelabel { Some(1) } else { None },
            true,
            singlelabel,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));
        TrainableComponent::initialize(&mut spancat, &sc_exs, None, 23).unwrap();

        // Zero-candidate empty doc passes safely.
        let empty_doc = Doc::from_words(Arc::clone(&vocab), &[] as &[&str], None).unwrap();
        let empty_eg = Example::new(empty_doc.clone(), empty_doc).unwrap();
        spancat.update(&[empty_eg], 0.0, None, None).unwrap();

        let score_sc = |comp: &SpanCategorizer, exs: &[Example]| -> f64 {
            let eval_exs: Vec<Example> = exs
                .iter()
                .map(|e| {
                    let mut d = e.predicted.clone();
                    comp.call(&mut d).unwrap();
                    Example::new(d, e.reference.clone()).unwrap()
                })
                .collect();
            comp.score(&eval_exs)
                .unwrap()
                .get("spans_sc_f")
                .and_then(ScoreValue::as_f64)
                .unwrap_or(0.0)
        };
        let init_f = score_sc(&spancat, &sc_exs);
        let mut opt = make_adam(0.05);
        let mut first = 0.0;
        let mut last = 0.0;
        for step in 0..35 {
            let mut l = BTreeMap::new();
            spancat
                .update(&sc_exs, 0.0, Some(&mut opt), Some(&mut l))
                .unwrap();
            if step == 0 {
                first = l[label_mode];
            }
            last = l[label_mode];
        }
        let final_f = score_sc(&spancat, &sc_exs);
        println!(
            "[AXIS2] {label_mode}: loss {first:.4} -> {last:.4}, spans_sc_f {init_f:.4} -> {final_f:.4}"
        );
        assert!(last < first, "{label_mode} loss did not decrease");
        assert!(final_f >= init_f && final_f >= 0.9);
        spancat.resume_training(1).unwrap();
        spancat.rehearse(&sc_exs, Some(&mut opt), None).unwrap();
    }

    // --- 6. EditTreeLemmatizer ---
    let mut lem_exs = Vec::new();
    for (words, lemmas) in [
        (["dogs", "cats", "walked"], ["dog", "cat", "walk"]),
        (["birds", "horses", "jumped"], ["bird", "horse", "jump"]),
    ] {
        let pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        let mut gold = pred.clone();
        for (i, lem) in lemmas.iter().enumerate() {
            gold.token_mut(i).unwrap().set_lemma_str(lem).unwrap();
        }
        lem_exs.push(Example::new(pred, gold).unwrap());
    }
    let et_t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, true, false).unwrap();
    let et_model = build_edit_tree_lemmatizer_model(et_t2v, None, false).unwrap();
    let mut et_lem = EditTreeLemmatizer::new(
        Arc::clone(&vocab),
        et_model,
        "trainable_lemmatizer",
        true,
        1,
        "orth",
        1,
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut et_lem, &lem_exs, None, 24).unwrap();
    assert_eq!(et_lem.tree_labels().len(), 2); // strip "-s" and strip "-ed"

    // Verify unregistered edit tree is masked to 0 gradient without mutating trees!
    let prev_tree_len = et_lem.trees().len();
    let mut unseen_gold = Doc::from_words(Arc::clone(&vocab), &["went"], None).unwrap();
    unseen_gold
        .token_mut(0)
        .unwrap()
        .set_lemma_str("go")
        .unwrap();
    let unseen_eg = Example::new(
        Doc::from_words(Arc::clone(&vocab), &["went"], None).unwrap(),
        unseen_gold,
    )
    .unwrap();
    let dummy_scores =
        ThincValue::Floats2dList(vec![Floats2d::from_vec(1, 2, vec![0.5, 0.5]).unwrap()]);
    let (unseen_loss, _) = et_lem.get_loss(&[unseen_eg], &dummy_scores).unwrap();
    assert_eq!(unseen_loss, 0.0);
    assert_eq!(et_lem.trees().len(), prev_tree_len);

    let score_lem = |comp: &EditTreeLemmatizer, exs: &[Example]| -> f64 {
        let eval_exs: Vec<Example> = exs
            .iter()
            .map(|e| {
                let mut d = e.predicted.clone();
                comp.call(&mut d).unwrap();
                Example::new(d, e.reference.clone()).unwrap()
            })
            .collect();
        comp.score(&eval_exs)
            .unwrap()
            .get("lemma_acc")
            .and_then(ScoreValue::as_f64)
            .unwrap()
    };
    let init_la = score_lem(&et_lem, &lem_exs);
    let mut et_opt = make_adam(0.05);
    let mut et_first = 0.0;
    let mut et_last = 0.0;
    for step in 0..30 {
        let mut l = BTreeMap::new();
        et_lem
            .update(&lem_exs, 0.0, Some(&mut et_opt), Some(&mut l))
            .unwrap();
        if step == 0 {
            et_first = l["trainable_lemmatizer"];
        }
        et_last = l["trainable_lemmatizer"];
    }
    let final_la = score_lem(&et_lem, &lem_exs);
    println!(
        "[AXIS2] EditTreeLemmatizer: loss {et_first:.4} -> {et_last:.4}, lemma_acc {init_la:.4} -> {final_la:.4}"
    );
    assert!(et_last < et_first);
    assert!(final_la >= init_la && final_la >= 0.9);
    et_lem.resume_training(1).unwrap();
    et_lem.rehearse(&lem_exs, Some(&mut et_opt), None).unwrap();
}

#[test]
fn axis2_parser_ner_greedy_and_beam_and_entity_linker_convergence() {
    let nlp = blank("en").unwrap();
    let vocab = Arc::clone(nlp.vocab());

    // --- 7. DependencyParser (greedy & beam) ---
    let mut dep_exs = Vec::new();
    for words in [["Dogs", "chase", "cats"], ["Birds", "eat", "seeds"]] {
        let pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        let mut gold = pred.clone();
        gold.set_head(0, 1).unwrap();
        gold.set_head(1, 1).unwrap();
        gold.set_head(2, 1).unwrap();
        gold.token_mut(0).unwrap().set_dep_str("nsubj").unwrap();
        gold.token_mut(1).unwrap().set_dep_str("ROOT").unwrap();
        gold.token_mut(2).unwrap().set_dep_str("dobj").unwrap();
        gold.set_sent_starts_from_heads();
        dep_exs.push(Example::new(pred, gold).unwrap());
    }

    for (mode, bw, bup) in [
        ("parser(greedy)", 1usize, 0.0_f32),
        ("parser(beam)", 4usize, 1.0_f32),
    ] {
        let t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
        let model = build_tb_parser_model(t2v, "parser", false, 8, 2, true, None).unwrap();
        let opts = TransitionParserOptions {
            min_action_freq: 1,
            beam_width: bw,
            beam_update_prob: bup,
            ..TransitionParserOptions::default()
        };
        let mut parser =
            DependencyParser::new(Arc::clone(&vocab), model, mode, opts, ConfigSection::new())
                .unwrap()
                .with_ops(Arc::new(CpuOps::deterministic()));
        TrainableComponent::initialize(&mut parser, &dep_exs, None, 31).unwrap();

        let score_dep = |comp: &DependencyParser, exs: &[Example]| -> f64 {
            let eval_exs: Vec<Example> = exs
                .iter()
                .map(|e| {
                    let mut d = e.predicted.clone();
                    comp.call(&mut d).unwrap();
                    Example::new(d, e.reference.clone()).unwrap()
                })
                .collect();
            comp.score(&eval_exs)
                .unwrap()
                .get("dep_las")
                .and_then(ScoreValue::as_f64)
                .unwrap_or(0.0)
        };
        let init_las = score_dep(&parser, &dep_exs);
        let mut opt = make_adam(0.05);
        let mut first = 0.0;
        let mut last = 0.0;
        for step in 0..40 {
            let mut l = BTreeMap::new();
            parser
                .update(&dep_exs, 0.0, Some(&mut opt), Some(&mut l))
                .unwrap();
            if step == 0 {
                first = l[mode];
            }
            last = l[mode];
        }
        let final_las = score_dep(&parser, &dep_exs);
        println!(
            "[AXIS2] {mode}: loss {first:.4} -> {last:.4}, dep_las {init_las:.4} -> {final_las:.4}"
        );
        assert!(
            last < first,
            "{mode} loss did not decrease ({first} -> {last})"
        );
        assert!(final_las >= init_las && final_las >= 0.8);
        parser.resume_training(1).unwrap();
        parser.rehearse(&dep_exs, Some(&mut opt), None).unwrap();
    }

    // --- 8. EntityRecognizer (greedy & beam) ---
    let org_id = vocab.strings().add("ORG").unwrap();
    let per_id = vocab.strings().add("PERSON").unwrap();
    let mut ner_exs = Vec::new();
    for (words, spans) in [
        (
            ["Apple", "hired", "Alice"],
            vec![
                SpanRecord::with_label(0, 1, org_id),
                SpanRecord::with_label(2, 3, per_id),
            ],
        ),
        (
            ["Google", "paid", "Bob"],
            vec![
                SpanRecord::with_label(0, 1, org_id),
                SpanRecord::with_label(2, 3, per_id),
            ],
        ),
    ] {
        let pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        let mut gold = pred.clone();
        gold.set_ents(&spans, SetEntsDefault::Outside).unwrap();
        ner_exs.push(Example::new(pred, gold).unwrap());
    }

    for (mode, bw, bup) in [
        ("ner(greedy)", 1usize, 0.0_f32),
        ("ner(beam)", 4usize, 1.0_f32),
    ] {
        let t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
        let model = build_tb_parser_model(t2v, "ner", false, 8, 2, true, None).unwrap();
        let opts = TransitionParserOptions {
            min_action_freq: 1,
            beam_width: bw,
            beam_update_prob: bup,
            ..TransitionParserOptions::default()
        };
        let mut ner =
            EntityRecognizer::new(Arc::clone(&vocab), model, mode, opts, ConfigSection::new())
                .unwrap()
                .with_ops(Arc::new(CpuOps::deterministic()));
        TrainableComponent::initialize(&mut ner, &ner_exs, None, 32).unwrap();

        let score_ner = |comp: &EntityRecognizer, exs: &[Example]| -> f64 {
            let eval_exs: Vec<Example> = exs
                .iter()
                .map(|e| {
                    let mut d = e.predicted.clone();
                    comp.call(&mut d).unwrap();
                    Example::new(d, e.reference.clone()).unwrap()
                })
                .collect();
            comp.score(&eval_exs)
                .unwrap()
                .get("ents_f")
                .and_then(ScoreValue::as_f64)
                .unwrap_or(0.0)
        };
        let init_f = score_ner(&ner, &ner_exs);
        let mut opt = make_adam(0.05);
        let mut first = 0.0;
        let mut last = 0.0;
        for step in 0..40 {
            let mut l = BTreeMap::new();
            ner.update(&ner_exs, 0.0, Some(&mut opt), Some(&mut l))
                .unwrap();
            if step == 0 {
                first = l[mode];
            }
            last = l[mode];
        }
        let final_f = score_ner(&ner, &ner_exs);
        println!(
            "[AXIS2] {mode}: loss {first:.4} -> {last:.4}, ents_f {init_f:.4} -> {final_f:.4}"
        );
        assert!(
            last < first,
            "{mode} loss did not decrease ({first} -> {last})"
        );
        assert!(final_f >= init_f && final_f >= 0.8);
        ner.resume_training(1).unwrap();
        ner.rehearse(&ner_exs, Some(&mut opt), None).unwrap();
    }

    // --- 9. EntityLinker (with KB validation, incl_context=false guard, convergence, rehearse) ---
    let mut kb = InMemoryLookupKB::new(Arc::clone(&vocab), 4).unwrap();
    kb.add_entity("Q_FRUIT", 10.0, &[1.0, 0.0, 0.0, 0.0])
        .unwrap();
    kb.add_entity("Q_TECH", 10.0, &[0.0, 1.0, 0.0, 0.0])
        .unwrap();
    kb.add_alias("Apple", &["Q_FRUIT", "Q_TECH"], &[0.5, 0.5])
        .unwrap();

    let mut el_exs = Vec::new();
    for (words, kb_id) in [
        (["eat", "sweet", "Apple", "pie"], "Q_FRUIT"),
        (["buy", "new", "Apple", "laptop"], "Q_TECH"),
    ] {
        let mut pred = Doc::from_words(Arc::clone(&vocab), &words, None).unwrap();
        pred.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        for i in 1..words.len() {
            pred.token_mut(i)
                .unwrap()
                .set_sent_start(Some(false))
                .unwrap();
        }
        pred.set_ents(
            &[SpanRecord::with_label(2, 3, org_id)],
            SetEntsDefault::Outside,
        )
        .unwrap();

        let mut gold = pred.clone();
        let kb_hash = vocab.strings().add(kb_id).unwrap();
        gold.token_mut(2).unwrap().set_ent_kb_id(kb_hash);
        el_exs.push(Example::new(pred, gold).unwrap());
    }

    // Verify E1018 when KB is unset.
    let el_t2v_no_kb = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
    let el_model_no_kb = build_nel_encoder_v2(el_t2v_no_kb, Some(4)).unwrap();
    let mut el_no_kb = EntityLinker::new(
        Arc::clone(&vocab),
        el_model_no_kb,
        "el_no_kb",
        None,
        EntityLinkerOptions {
            entity_vector_length: 4,
            ..EntityLinkerOptions::default()
        },
        ConfigSection::new(),
    )
    .unwrap();
    assert_eq!(
        TrainableComponent::initialize(&mut el_no_kb, &el_exs, None, 1)
            .unwrap_err()
            .code(),
        Some("E1018")
    );

    // Verify incl_context == false returns safely after KB check.
    let el_t2v_nc = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
    let el_model_nc = build_nel_encoder_v2(el_t2v_nc, Some(4)).unwrap();
    let mut el_nc = EntityLinker::new(
        Arc::clone(&vocab),
        el_model_nc,
        "el_no_ctx",
        Some(Box::new(kb.clone())),
        EntityLinkerOptions {
            entity_vector_length: 4,
            incl_context: false,
            ..EntityLinkerOptions::default()
        },
        ConfigSection::new(),
    )
    .unwrap();
    let mut nc_losses = BTreeMap::new();
    el_nc
        .update(&el_exs, 0.0, None, Some(&mut nc_losses))
        .unwrap();
    assert_eq!(nc_losses["el_no_ctx"], 0.0);

    // Full EntityLinker training convergence.
    let el_t2v = build_hash_embed_cnn_tok2vec(8, 1, 64, 1, 2, false, false).unwrap();
    let el_model = build_nel_encoder_v2(el_t2v, Some(4)).unwrap();
    let mut linker = EntityLinker::new(
        Arc::clone(&vocab),
        el_model,
        "entity_linker",
        Some(Box::new(kb)),
        EntityLinkerOptions {
            entity_vector_length: 4,
            incl_prior: false,
            incl_context: true,
            ..EntityLinkerOptions::default()
        },
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::deterministic()));
    TrainableComponent::initialize(&mut linker, &el_exs, None, 33).unwrap();

    let score_el = |comp: &EntityLinker, exs: &[Example]| -> f64 {
        let eval_exs: Vec<Example> = exs
            .iter()
            .map(|e| {
                let mut d = e.predicted.clone();
                comp.call(&mut d).unwrap();
                Example::new(d, e.reference.clone()).unwrap()
            })
            .collect();
        comp.score(&eval_exs)
            .unwrap()
            .get("nel_micro_f")
            .and_then(ScoreValue::as_f64)
            .unwrap_or(0.0)
    };
    let init_nel = score_el(&linker, &el_exs);
    let mut el_opt = make_adam(0.05);
    let mut el_first = 0.0;
    let mut el_last = 0.0;
    for step in 0..35 {
        let mut l = BTreeMap::new();
        linker
            .update(&el_exs, 0.0, Some(&mut el_opt), Some(&mut l))
            .unwrap();
        if step == 0 {
            el_first = l["entity_linker"];
        }
        el_last = l["entity_linker"];
    }
    let final_nel = score_el(&linker, &el_exs);
    println!(
        "[AXIS2] EntityLinker: loss {el_first:.4} -> {el_last:.4}, nel_micro_f {init_nel:.4} -> {final_nel:.4}"
    );
    assert!(el_last < el_first);
    assert!(final_nel >= init_nel && final_nel >= 0.9);
    linker.resume_training(1).unwrap();
    linker.rehearse(&el_exs, Some(&mut el_opt), None).unwrap();
}

// =============================================================================
// AXIS 3: LanguageTrainingExt Shared Tok2Vec Multi-Listener E2E + Dispatch
// =============================================================================

#[derive(Debug)]
struct CustomTrainPipe {
    name: String,
    updates: usize,
}

impl Pipe for CustomTrainPipe {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, _doc: &mut Doc) -> Result<()> {
        Ok(())
    }

    fn is_trainable(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl ScorablePipe for CustomTrainPipe {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        let mut m = ScoreMap::new();
        m.insert(String::from("custom_f"), ScoreValue::Scalar(0.75));
        Ok(m)
    }
}

impl TrainableComponent for CustomTrainPipe {
    fn initialize(
        &mut self,
        _examples: &[Example],
        _nlp: Option<&Language>,
        _seed: u64,
    ) -> Result<()> {
        Ok(())
    }

    fn update(
        &mut self,
        _examples: &[Example],
        _drop: f32,
        _sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        self.updates += 1;
        if let Some(m) = losses {
            *m.entry(self.name.clone()).or_insert(0.0) += 0.5;
        }
        Ok(())
    }

    fn get_loss(&self, _examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        Ok((0.5, scores.clone()))
    }

    fn finish_update(&mut self, _sgd: &mut Optimizer) -> Result<()> {
        Ok(())
    }
}

#[test]
fn axis3_language_shared_tok2vec_multi_listener_e2e_disk_and_dispatch() {
    let cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["sentencizer", "tok2vec", "tagger", "parser", "ner"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = false
width = 8
depth = 1
embed_size = 64
window_size = 1
maxout_pieces = 2
subword_features = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

[components.parser]
factory = "parser"
min_action_freq = 1

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
hidden_width = 8
maxout_pieces = 2
use_upper = true

[components.parser.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

[components.ner]
factory = "ner"
min_action_freq = 1

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
hidden_width = 8
maxout_pieces = 2
use_upper = true

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
"#,
    )
    .unwrap();

    let mut nlp = from_config(&cfg).unwrap();
    spacy_ml::set_pipeline_ops(&mut nlp, Arc::new(CpuOps::deterministic()));

    let vocab = Arc::clone(nlp.vocab());
    let mut examples = Vec::new();
    for (text, tags, heads, deps, ents) in [
        (
            "Apple hired Alice",
            ["NNP", "VBD", "NNP"],
            [1usize, 1, 1],
            ["nsubj", "ROOT", "dobj"],
            vec![(0usize, 5usize, "ORG"), (12, 17, "PERSON")],
        ),
        (
            "Google paid Bob",
            ["NNP", "VBD", "NNP"],
            [1usize, 1, 1],
            ["nsubj", "ROOT", "dobj"],
            vec![(0usize, 6usize, "ORG"), (12, 15, "PERSON")],
        ),
    ] {
        let pred = nlp.make_doc(text).unwrap();
        let mut dict = ExampleDict::new();
        dict.tags = Some(tags.iter().map(|s| (*s).to_string()).collect());
        dict.heads = Some(heads.iter().map(|&h| Some(h)).collect());
        dict.deps = Some(deps.iter().map(|s| Some((*s).to_string())).collect());
        dict.sent_starts = Some(vec![Some(true), Some(false), Some(false)]);
        dict.entities = Some(spacy_training::example::EntityAnnotations::Offsets(
            ents.into_iter()
                .map(|(s, e, l)| (s, e, l.to_string()))
                .collect(),
        ));
        let eg = Example::from_dict(pred, &dict).unwrap();
        examples.push(eg);
    }

    // 1. Initialize entire shared Tok2Vec + 3-listener pipeline via LanguageTrainingExt::initialize!
    let opt_cfg = AdamConfig {
        learn_rate: FloatSchedule::from_boxed(Box::new(
            DecayingSchedule::new(0.05, 0.01, 0).unwrap(),
        )),
        l2: FloatSchedule::constant(0.0).unwrap(),
        use_averages: true,
        ..AdamConfig::default()
    };
    let init_opt = Optimizer::adam(opt_cfg).unwrap();
    let mut sgd = nlp.initialize(&examples, Some(init_opt), 77).unwrap();

    // Evaluate before training (confirm caller examples remain unmutated!).
    assert_eq!(examples[0].predicted.get(0).unwrap().tag(), 0);
    let before_scores = nlp.evaluate(&examples).unwrap();
    assert_eq!(examples[0].predicted.get(0).unwrap().tag(), 0);
    assert!(
        before_scores
            .get("speed")
            .and_then(ScoreValue::as_f64)
            .unwrap()
            >= 0.0
    );

    // 2. Train for 35 steps verifying:
    //    - single step_schedules() per minibatch (learn_rate decreases monotonically),
    //    - annotating_components (sentencizer annotates before downstream),
    //    - exclude skips excluded component,
    //    - upstream tok2vec receives gradients & losses from all 3 listeners!
    let lr_start = sgd.learn_rate();
    let mut first_losses = BTreeMap::new();
    let mut last_losses = BTreeMap::new();
    let mut max_tok2vec_loss = 0.0_f64;

    for step in 0..35 {
        let mut losses = BTreeMap::new();
        nlp.update(
            &examples,
            0.0,
            Some(&mut sgd),
            Some(&mut losses),
            &[],
            &["sentencizer"],
        )
        .unwrap();
        if let Some(&t2v_l) = losses.get("tok2vec") {
            max_tok2vec_loss = max_tok2vec_loss.max(t2v_l);
        }
        if step == 0 {
            first_losses = losses.clone();
        }
        last_losses = losses;
    }
    assert!(
        sgd.learn_rate() < lr_start,
        "step_schedules did not advance"
    );
    assert!(
        max_tok2vec_loss > 0.0,
        "upstream tok2vec received no non-zero listener gradients"
    );
    assert!(last_losses["tagger"] < first_losses["tagger"]);
    assert!(last_losses["parser"] < first_losses["parser"]);
    assert!(last_losses["ner"] < first_losses["ner"]);

    // Verify exclude protects excluded component from loss entry/update.
    let mut excl_losses = BTreeMap::new();
    nlp.update(
        &examples,
        0.0,
        Some(&mut sgd),
        Some(&mut excl_losses),
        &["ner"],
        &[],
    )
    .unwrap();
    assert!(!excl_losses.contains_key("ner"));
    assert!(excl_losses.contains_key("tagger"));

    // Verify evaluate & evaluate_per_component + custom @scorers override!
    let after_scores = nlp.evaluate(&examples).unwrap();
    let tag_acc = after_scores
        .get("tag_acc")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let dep_las = after_scores
        .get("dep_las")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let ents_f = after_scores
        .get("ents_f")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    println!(
        "[AXIS3] Shared Tok2Vec+3 Listeners: tag_acc={tag_acc:.4}, dep_las={dep_las:.4}, ents_f={ents_f:.4}"
    );
    assert!(tag_acc >= 0.9);
    assert!(dep_las >= 0.8);
    assert!(ents_f >= 0.8);

    let per_comp = nlp.evaluate_per_component(&examples).unwrap();
    assert!(per_comp.contains_key("tokenizer"));
    assert!(per_comp.contains_key("sentencizer"));
    assert!(per_comp.contains_key("tok2vec"));
    assert!(per_comp.contains_key("tagger"));
    assert!(per_comp.contains_key("parser"));
    assert!(per_comp.contains_key("ner"));

    let mut custom_scorers = BTreeMap::new();
    custom_scorers.insert(
        String::from("tagger"),
        ScorerFn::new(|_| {
            let mut m = ScoreMap::new();
            m.insert(String::from("custom_tag_metric"), ScoreValue::Scalar(0.99));
            Ok(m)
        }),
    );
    let custom_eval = nlp
        .evaluate_with_options(
            &examples,
            &EvaluateOptions {
                scorers: custom_scorers,
                dispatch: None,
            },
        )
        .unwrap();
    assert_eq!(
        custom_eval
            .get("custom_tag_metric")
            .and_then(ScoreValue::as_f64),
        Some(0.99)
    );

    // Verify Optimizer::with_averages_named scoped EMA evaluation!
    assert!(sgd.has_averages());
    {
        let tagger = nlp
            .get_pipe_mut("tagger")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Tagger>()
            .unwrap();
        let ops = tagger.core().ops_arc();
        let avg_ok = sgd
            .with_averages_named("tagger", tagger.model_mut(), ops.as_ref(), |m| {
                assert!(m.maybe_get_dim("nO").is_some());
                Ok(true)
            })
            .unwrap();
        assert!(avg_ok);
    }

    // 3. Resume training + rehearse across the shared pipeline.
    let mut reh_opt = nlp.resume_training(None, 88).unwrap();
    let mut reh_losses = BTreeMap::new();
    nlp.rehearse(&examples, Some(&mut reh_opt), Some(&mut reh_losses), &[])
        .unwrap();
    assert!(reh_losses.contains_key("tok2vec"));
    assert!(reh_losses.contains_key("tagger"));

    // 4. to_disk -> spacy::load roundtrip reproduces identical predictions!
    let dir = unique_temp_dir("shared_e2e");
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    nlp.to_disk(&dir, &[]).unwrap();
    let reloaded = load_with_options(
        &dir,
        LoadOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let d_orig = nlp.call("Apple hired Alice").unwrap();
    let d_reloaded = reloaded.call("Apple hired Alice").unwrap();
    assert_eq!(d_orig.len(), d_reloaded.len());
    for i in 0..d_orig.len() {
        assert_eq!(
            d_orig.get(i).unwrap().tag(),
            d_reloaded.get(i).unwrap().tag()
        );
        assert_eq!(
            d_orig.get(i).unwrap().dep(),
            d_reloaded.get(i).unwrap().dep()
        );
        assert_eq!(
            d_orig.get(i).unwrap().head().i(),
            d_reloaded.get(i).unwrap().head().i()
        );
    }
    assert_eq!(d_orig.ents().len(), d_reloaded.ents().len());
    let _ = std::fs::remove_dir_all(&dir);

    // 5. TrainingDispatchRegistry custom trainable component + unregistered trainable error (E955)!
    let mut custom_nlp = blank("xx").unwrap();
    custom_nlp
        .add_pipe_instance(
            "custom_t",
            Box::new(CustomTrainPipe {
                name: String::from("custom_t"),
                updates: 0,
            }),
            FactoryMeta::new("custom_t"),
            PipePosition::Last,
        )
        .unwrap();
    let simple_doc = Doc::from_words(Arc::clone(&vocab), &["hello"], None).unwrap();
    let simple_ex = Example::new(simple_doc.clone(), simple_doc).unwrap();

    // Unregistered is_trainable() == true MUST fail explicitly with SpacyError::Domain("E955")!
    let err_init = custom_nlp
        .initialize(std::slice::from_ref(&simple_ex), None, 1)
        .unwrap_err();
    assert_eq!(err_init.code(), Some("E955"));
    let err_upd = custom_nlp
        .update(std::slice::from_ref(&simple_ex), 0.0, None, None, &[], &[])
        .unwrap_err();
    assert_eq!(err_upd.code(), Some("E955"));
    let err_reh = custom_nlp
        .rehearse(std::slice::from_ref(&simple_ex), None, None, &[])
        .unwrap_err();
    assert_eq!(err_reh.code(), Some("E955"));

    // With explicit TrainingDispatchRegistry registration, init/update/rehearse/evaluate all succeed!
    let mut dispatch = TrainingDispatchRegistry::new();
    dispatch.register_trainable::<CustomTrainPipe>();
    let mut c_opt = custom_nlp
        .initialize_with_options(
            std::slice::from_ref(&simple_ex),
            InitializeOptions {
                sgd: None,
                seed: 1,
                dispatch: Some(&dispatch),
                lookups: None,
            },
        )
        .unwrap();
    let mut c_losses = BTreeMap::new();
    custom_nlp
        .update_with_options(
            std::slice::from_ref(&simple_ex),
            Some(&mut c_opt),
            Some(&mut c_losses),
            &UpdateOptions {
                drop: 0.0,
                seed: Some(9),
                exclude: &[],
                annotates: &[],
                component_cfg: BTreeMap::new(),
                dispatch: Some(&dispatch),
            },
        )
        .unwrap();
    assert_eq!(c_losses.get("custom_t"), Some(&0.5));
    custom_nlp
        .rehearse_with_options(
            std::slice::from_ref(&simple_ex),
            Some(&mut c_opt),
            None,
            &RehearseOptions {
                seed: Some(10),
                exclude: &[],
                dispatch: Some(&dispatch),
            },
        )
        .unwrap();
    let c_scores = custom_nlp
        .evaluate_with_options(
            &[simple_ex],
            &EvaluateOptions {
                scorers: BTreeMap::new(),
                dispatch: Some(&dispatch),
            },
        )
        .unwrap();
    assert_eq!(
        c_scores.get("custom_f").and_then(ScoreValue::as_f64),
        Some(0.75)
    );
    let _ = connect_tok2vec_listeners;
}
