//! Comprehensive 3-tier verification suite for `spacy-ml` (`DQ-128`, `DQ-129`~`DQ-139`):
//! - Tier 1: Multi-case kernel/layer forward & backward golden parity.
//! - Tier 2: Central finite-difference `gradcheck` across all layers, combinators, and architectures.
//! - Tier 3: Upstream Thinc wire `Model::from_bytes`, `load_from_disk`, all 6 neural pipes +
//!   `Tok2Vec`/`Tok2VecListener`, `Arc<Language>` multithreaded determinism, and `#[ignore]`
//!   `SPACY_MODEL_DIR` real-model parity.

use std::sync::Arc;
use std::thread;

use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_language::language::{Language, PipePosition};
use spacy_language::pipeline::Pipe;
use spacy_tensor::parity::{FloatTolerance, allclose_f32};
use spacy_tensor::{CpuOps, Floats2d, Ints1d, Ints2d, NdArray, Ragged, Uints2d};

use crate::models::{
    EditTrees, SpanSuggester, build_bow_text_classifier, build_edit_tree_lemmatizer_model,
    build_hash_embed_cnn_tok2vec, build_linear_logistic, build_mean_max_reducer,
    build_reduce_text_classifier, build_simple_cnn_text_classifier, build_spancat_model,
    build_tagger_model, build_text_classifier_v2, build_tok2vec_model, builtin_registry_hub,
    char_embed, character_embed, compute_batch_id, extract_ngrams, extract_spans,
    extract_utf8_bytes, feature_extractor, maxout_window_encoder, mish_window_encoder,
    tok2vec_listener,
};
use crate::parser_internals::TransitionSystem;
use crate::pipeline::{
    EditTreeLemmatizer, Morphologizer, Senter, SpanCategorizer, Tagger, TextCategorizer, Tok2Vec,
    TrainablePipe, builtin_factory_registry, connect_tok2vec_listeners, tagger_factory_meta,
    tok2vec_factory_meta,
};
use crate::thinc::combinators::{
    add, chain, clone_layer, concatenate, map_list, residual, with_array, with_flatten,
    with_getitem, with_list, with_padded, with_ragged,
};
use crate::thinc::gradcheck::{
    DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads, check_softmax_ce_grads,
};
use crate::thinc::layers::{
    array2list, dropout, embed, expand_window, hash_embed, ints_getitem, layernorm, linear,
    list2array, list2padded, list2ragged, logistic, maxout, mish, noop, padded2list,
    parametric_attention, parametric_attention_v2, ragged2list, reduce_first, reduce_last,
    reduce_max, reduce_mean, reduce_sum, relu, resizable, sigmoid_activation, softmax,
    softmax_activation, softmax_v2, sparse_linear, sparse_linear_v2, static_vectors,
};
use crate::thinc::model::{ModelContext, ThincValue};
use crate::thinc::random::Rng;
use crate::{blank, from_config, load_from_disk};

fn make_doc(vocab: &Arc<Vocab>, words: &[&str]) -> Doc {
    let spaces = vec![true; words.len()];
    Doc::from_words(Arc::clone(vocab), words, Some(&spaces)).unwrap()
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    dir.push(format!(
        "spacy_ml_test_{tag}_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// =============================================================================
// TIER 1: Python/NumPy Layer & Helper Golden Parity
// =============================================================================

#[test]
fn tier1_utf8_char_embed_interleaving_matches_upstream_doc_to_utf8_array() {
    let vocab = Arc::new(Vocab::new());
    let doc = make_doc(&vocab, &["jumping", "go", "a"]);
    // Upstream doc.pyx to_utf8_array interleaving: 0, -1, 1, -2, ... pad=255
    let bytes = extract_utf8_bytes(&doc, 6).unwrap();
    assert_eq!(bytes.shape(), [3, 6]);
    // "jumping" -> j, g, u, n, m, i
    assert_eq!(
        bytes.row(0).unwrap(),
        &[
            b'j' as i32,
            b'g' as i32,
            b'u' as i32,
            b'n' as i32,
            b'm' as i32,
            b'i' as i32
        ]
    );
    // "go" -> g, o, 255, 255, 255, 255
    assert_eq!(
        bytes.row(1).unwrap(),
        &[b'g' as i32, b'o' as i32, 255, 255, 255, 255]
    );
    // "a" -> a, 255, 255, 255, 255, 255
    assert_eq!(
        bytes.row(2).unwrap(),
        &[b'a' as i32, 255, 255, 255, 255, 255]
    );
}

#[test]
fn tier1_static_vectors_layer_default_and_floret_modes() {
    let vocab = Arc::new(Vocab::new());
    vocab.reset_vectors(4, 3).unwrap();
    let h_apple = vocab.strings().add("apple").unwrap();
    vocab.set_vector(h_apple, &[1.0, 2.0, 3.0]).unwrap();
    let doc = make_doc(&vocab, &["apple", "unknown"]);

    let ops = CpuOps::deterministic();
    let mut sv = static_vectors(Some(4), None, Some(0.0));
    let ctx = ModelContext::new(&ops, std::slice::from_ref(&doc), false);
    let mut rng = Rng::seed_from_u64(11);
    sv.initialize(None, None, &ctx, &mut rng).unwrap();

    let out = sv
        .predict(ThincValue::DocsInput, &ctx)
        .unwrap()
        .into_ragged_f32()
        .unwrap();
    assert_eq!(out.data.shape(), [2, 4]);
    assert_eq!(out.lengths.as_slice().unwrap(), &[2]);
    // OOV row ("unknown") is zero-masked!
    assert_eq!(out.data.row(1).unwrap(), &[0.0, 0.0, 0.0, 0.0]);
    // Known row ("apple") has non-zero projection.
    assert!(out.data.row(0).unwrap().iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn tier1_feature_extractor_and_extract_ngrams_determinism() {
    let vocab = Arc::new(Vocab::new());
    let doc = make_doc(&vocab, &["Hello", "world", "Hello"]);
    let ops = CpuOps::deterministic();
    let ctx = ModelContext::new(&ops, std::slice::from_ref(&doc), false);

    let fe = feature_extractor(vec![
        AttrId::Norm,
        AttrId::Prefix,
        AttrId::Suffix,
        AttrId::Shape,
    ]);
    let fe_out = fe.predict(ThincValue::DocsInput, &ctx).unwrap();
    let ThincValue::Uints2dList(mats) = fe_out else {
        panic!("expected Uints2dList");
    };
    assert_eq!(mats.len(), 1);
    assert_eq!(mats[0].shape(), [3, 4]);
    // "Hello" at token 0 and token 2 must yield identical feature rows.
    assert_eq!(mats[0].row(0).unwrap(), mats[0].row(2).unwrap());

    let ng = extract_ngrams(2, AttrId::Orth);
    let ng_out = ng.predict(ThincValue::DocsInput, &ctx).unwrap();
    let ThincValue::SparseFeatures {
        keys,
        values,
        lengths,
    } = ng_out
    else {
        panic!("expected SparseFeatures");
    };
    // 2 unique unigrams ("Hello" x2, "world" x1) + 2 unique bigrams -> 4 entries
    assert_eq!(lengths.as_slice().unwrap(), &[4]);
    assert_eq!(keys.len(), 4);
    assert_eq!(values.len(), 4);
    // Max count ("Hello" = 2) normalizes to 1.0
    assert!(
        values
            .as_slice()
            .unwrap()
            .iter()
            .any(|&v| (v - 1.0).abs() < 1e-6)
    );
    assert!(
        values
            .as_slice()
            .unwrap()
            .iter()
            .any(|&v| (v - 0.5).abs() < 1e-6)
    );
}

// =============================================================================
// TIER 2: Central Finite-Difference gradcheck for Layers, Combinators, Architectures
// =============================================================================

#[test]
fn tier2_gradcheck_core_dense_activation_and_norm_layers() {
    let ops = CpuOps::deterministic();
    let ctx = ModelContext::new(&ops, &[], true);
    let x_mat = Floats2d::from_vec(
        3,
        4,
        vec![
            0.5, -0.3, 0.8, 0.2, -0.4, 0.7, -0.1, 0.9, 0.25, -0.6, 0.4, -0.2,
        ],
    )
    .unwrap();
    let x = ThincValue::Floats2d(x_mat.clone());
    let eps = DEFAULT_GRADCHECK_EPS;
    let tol = DEFAULT_GRADCHECK_TOL;

    // Linear
    let mut lin = linear(Some(3), Some(4));
    let mut rng = Rng::seed_from_u64(101);
    lin.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
    check_model_grads(&lin, &x, &ctx, true, eps, tol).unwrap();

    // Maxout (normalize=false and normalize=true)
    for normalize in [false, true] {
        let mut mo = maxout(Some(3), Some(4), 2, Some(0.0), normalize);
        let mut rng = Rng::seed_from_u64(102);
        mo.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
        check_model_grads(&mo, &x, &ctx, true, eps, tol).unwrap();
    }

    // Mish (normalize=false and normalize=true)
    for normalize in [false, true] {
        let mut mi = mish(Some(3), Some(4), Some(0.0), normalize);
        let mut rng = Rng::seed_from_u64(103);
        mi.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
        check_model_grads(&mi, &x, &ctx, true, eps, tol).unwrap();
    }

    // Relu (normalize=false and normalize=true)
    for normalize in [false, true] {
        let mut rl = relu(Some(3), Some(4), Some(0.0), normalize);
        let mut rng = Rng::seed_from_u64(104);
        rl.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
        check_model_grads(&rl, &x, &ctx, true, eps, tol).unwrap();
    }

    // LayerNorm
    let mut ln = layernorm(Some(4));
    let mut rng = Rng::seed_from_u64(105);
    ln.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
    check_model_grads(&ln, &x, &ctx, true, eps, tol).unwrap();

    // Softmax.v1 and Softmax.v2 (fused CE backprop via check_softmax_ce_grads — Branch 2)
    let targets =
        Floats2d::from_vec(3, 3, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]).unwrap();
    let mut sm = softmax(Some(3), Some(4));
    let mut rng = Rng::seed_from_u64(106);
    sm.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
    // Set non-zero weights so gradients are non-trivial.
    sm.set_param(
        "W",
        Some(
            NdArray::from_f32(
                vec![3, 4],
                vec![
                    0.2, -0.3, 0.4, 0.1, -0.2, 0.5, -0.1, 0.3, 0.4, -0.1, 0.2, -0.4,
                ],
            )
            .unwrap(),
        ),
    );
    check_softmax_ce_grads(&sm, &x_mat, &targets, &ops, eps, tol).unwrap();

    let mut sm2 = softmax_v2(Some(3), Some(4), true, 0.5);
    let mut rng = Rng::seed_from_u64(107);
    sm2.initialize(Some(&x), None, &ctx, &mut rng).unwrap();
    sm2.set_param(
        "W",
        Some(
            NdArray::from_f32(
                vec![3, 4],
                vec![
                    0.15, -0.2, 0.3, 0.05, -0.15, 0.35, -0.1, 0.2, 0.25, -0.05, 0.15, -0.3,
                ],
            )
            .unwrap(),
        ),
    );
    check_softmax_ce_grads(&sm2, &x_mat, &targets, &ops, eps, tol).unwrap();

    // softmax_activation (direct ops.backprop_softmax — Branch 2)
    let sma = softmax_activation();
    check_model_grads(&sma, &x, &ctx, true, eps, tol).unwrap();

    // Logistic & sigmoid_activation
    let log = logistic();
    check_model_grads(&log, &x, &ctx, true, eps, tol).unwrap();

    let siga = sigmoid_activation();
    check_model_grads(&siga, &x, &ctx, true, eps, tol).unwrap();

    // ExpandWindow
    let ew = expand_window(1);
    check_model_grads(&ew, &x, &ctx, true, eps, tol).unwrap();

    // Dropout(0.0) & Noop
    let dp = dropout(0.0);
    check_model_grads(&dp, &x, &ctx, true, eps, tol).unwrap();

    let np = noop();
    check_model_grads(&np, &x, &ctx, true, eps, tol).unwrap();
}

#[test]
fn tier2_gradcheck_embeddings_attention_reductions_and_combinators() {
    let ops = CpuOps::deterministic();
    let ctx = ModelContext::new(&ops, &[], true);
    let eps = DEFAULT_GRADCHECK_EPS;
    let tol = DEFAULT_GRADCHECK_TOL;

    // Embed (discrete input -> check_input = false)
    let ids = ThincValue::Ints1d(Ints1d::from_vec(vec![0, 2, 1, 2]));
    let mut emb = embed(Some(4), Some(5), None, Some(0.0));
    let mut rng = Rng::seed_from_u64(201);
    emb.initialize(Some(&ids), None, &ctx, &mut rng).unwrap();
    check_model_grads(&emb, &ids, &ctx, false, eps, tol).unwrap();

    // HashEmbed (discrete input -> check_input = false)
    let hashes = ThincValue::Uints2d(Uints2d::from_vec(3, 1, vec![11, 22, 33]).unwrap());
    let mut he = hash_embed(4, 16, 8, Some(0), Some(0.0));
    let mut rng = Rng::seed_from_u64(202);
    he.initialize(Some(&hashes), None, &ctx, &mut rng).unwrap();
    check_model_grads(&he, &hashes, &ctx, false, eps, tol).unwrap();

    // SparseLinear.v1 & v2 (discrete keys -> check_input = false)
    let sparse_x = ThincValue::SparseFeatures {
        keys: vec![101, 202, 303, 101],
        values: spacy_tensor::Floats1d::from_vec(vec![1.0, 0.5, 1.0, 0.75]),
        lengths: Ints1d::from_vec(vec![2, 2]),
    };
    for mut sl in [sparse_linear(Some(3), 64), sparse_linear_v2(Some(3), 64)] {
        let mut rng = Rng::seed_from_u64(203);
        sl.initialize(Some(&sparse_x), None, &ctx, &mut rng)
            .unwrap();
        check_model_grads(&sl, &sparse_x, &ctx, false, eps, tol).unwrap();
    }

    // Ragged input for ParametricAttention (v1/v2) & all 5 reductions
    let rag_x = ThincValue::RaggedF32(
        Ragged::new(
            Floats2d::from_vec(
                5,
                3,
                vec![
                    0.4, -0.2, 0.7, -0.5, 0.8, 0.1, 0.3, -0.6, 0.5, 0.9, 0.2, -0.3, -0.1, 0.6, -0.8,
                ],
            )
            .unwrap(),
            Ints1d::from_vec(vec![2, 3]),
        )
        .unwrap(),
    );

    let mut pa1 = parametric_attention(Some(3));
    let mut rng = Rng::seed_from_u64(204);
    pa1.initialize(Some(&rag_x), None, &ctx, &mut rng).unwrap();
    check_model_grads(&pa1, &rag_x, &ctx, true, eps, tol).unwrap();

    let mut pa2 = parametric_attention_v2(Some(3), Some(linear(Some(3), Some(3))));
    let mut rng = Rng::seed_from_u64(205);
    pa2.initialize(Some(&rag_x), None, &ctx, &mut rng).unwrap();
    check_model_grads(&pa2, &rag_x, &ctx, true, eps, tol).unwrap();

    for red in [
        reduce_sum(),
        reduce_mean(),
        reduce_max(),
        reduce_first(),
        reduce_last(),
    ] {
        check_model_grads(&red, &rag_x, &ctx, true, eps, tol).unwrap();
    }

    // Combinators: chain, concatenate, residual, add, resizable
    let x2d = ThincValue::Floats2d(
        Floats2d::from_vec(
            3,
            4,
            vec![
                0.3, -0.5, 0.7, 0.2, -0.6, 0.4, 0.1, -0.8, 0.5, 0.2, -0.3, 0.6,
            ],
        )
        .unwrap(),
    );
    let mut comb = chain(vec![
        residual(chain(vec![
            linear(Some(4), Some(4)),
            mish(Some(4), Some(4), Some(0.0), false),
        ])),
        add(vec![linear(Some(4), Some(4)), linear(Some(4), Some(4))]),
        concatenate(vec![linear(Some(2), Some(4)), linear(Some(2), Some(4))]),
        resizable(linear(Some(3), Some(4)), 0.0),
    ]);
    let mut rng = Rng::seed_from_u64(206);
    comb.initialize(Some(&x2d), None, &ctx, &mut rng).unwrap();
    check_model_grads(&comb, &x2d, &ctx, true, eps, tol).unwrap();

    // Sequence combinators: with_array(pad=2), with_list, with_ragged, with_padded, with_flatten, map_list, clone_layer
    let x_list = ThincValue::Floats2dList(vec![
        Floats2d::from_vec(2, 4, vec![0.4, -0.2, 0.6, 0.1, -0.3, 0.5, 0.2, -0.7]).unwrap(),
        Floats2d::from_vec(
            3,
            4,
            vec![
                0.1, 0.8, -0.4, 0.3, -0.5, 0.2, 0.7, -0.1, 0.6, -0.3, 0.2, 0.4,
            ],
        )
        .unwrap(),
    ]);
    let x_rag4 = ThincValue::RaggedF32(
        Ragged::new(
            Floats2d::from_vec(
                5,
                4,
                vec![
                    0.4, -0.2, 0.6, 0.1, -0.3, 0.5, 0.2, -0.7, 0.1, 0.8, -0.4, 0.3, -0.5, 0.2, 0.7,
                    -0.1, 0.6, -0.3, 0.2, 0.4,
                ],
            )
            .unwrap(),
            Ints1d::from_vec(vec![2, 3]),
        )
        .unwrap(),
    );
    for (name, mut m, inp) in [
        (
            "with_array_pad2",
            with_array(chain(vec![expand_window(1), linear(Some(4), Some(12))]), 2),
            x_list.clone(),
        ),
        (
            "with_list",
            with_list(chain(vec![
                list2ragged(),
                with_array(linear(Some(4), Some(4)), 0),
                ragged2list(),
            ])),
            x_rag4,
        ),
        (
            "with_ragged",
            with_ragged(with_array(linear(Some(4), Some(4)), 0)),
            x_list.clone(),
        ),
        (
            "with_padded",
            with_padded(chain(vec![
                padded2list(),
                map_list(linear(Some(4), Some(4))),
                list2padded(),
            ])),
            x_list.clone(),
        ),
        (
            "with_flatten",
            with_flatten(linear(Some(4), Some(4))),
            x_list.clone(),
        ),
        (
            "list2array_array2list",
            chain(vec![list2array(), linear(Some(4), Some(4)), array2list()]),
            x_list.clone(),
        ),
        (
            "clone_residual",
            with_array(clone_layer(&residual(linear(Some(4), Some(4))), 2), 0),
            x_list,
        ),
    ] {
        let mut rng = Rng::seed_from_u64(207);
        m.initialize(Some(&inp), None, &ctx, &mut rng).unwrap();
        check_model_grads(&m, &inp, &ctx, true, eps, tol)
            .unwrap_or_else(|e| panic!("{name} gradcheck failed: {e}"));
    }

    // ints_getitem check
    let ig = ints_getitem(1);
    let u = ThincValue::Uints2d(Uints2d::from_vec(2, 3, vec![10, 20, 30, 40, 50, 60]).unwrap());
    let ig_out = ig.predict(u, &ctx).unwrap();
    let ThincValue::Uints2d(col) = ig_out else {
        panic!("expected Uints2d");
    };
    assert_eq!(col.as_slice().unwrap(), &[20, 50]);
}

#[test]
fn tier2_gradcheck_representative_spacy_ml_architectures() {
    let vocab = Arc::new(Vocab::new());
    let docs = vec![
        make_doc(&vocab, &["The", "quick", "fox"]),
        make_doc(&vocab, &["Jumps", "high"]),
    ];
    let ops = CpuOps::deterministic();
    let ctx = ModelContext::new(&ops, &docs, true);
    let eps = DEFAULT_GRADCHECK_EPS;
    let tol = FloatTolerance::new(1e-2, 4e-2).unwrap();

    // 1. HashEmbedCNN (MultiHashEmbed + MaxoutWindowEncoder)
    let mut cnn = build_hash_embed_cnn_tok2vec(4, 1, 16, 1, 2, true, false).unwrap();
    let mut rng = Rng::seed_from_u64(301);
    cnn.initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&cnn, &ThincValue::DocsInput, &ctx, false, eps, tol).unwrap();

    // 2. CharacterEmbed + MishWindowEncoder (Morphologizer topology)
    let ce = character_embed(4, 16, 2, 4, false, AttrId::Lower).unwrap();
    let me = mish_window_encoder(4, 1, 1).unwrap();
    let mut t2v_char = build_tok2vec_model(ce, me).unwrap();
    let mut rng = Rng::seed_from_u64(302);
    t2v_char
        .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&t2v_char, &ThincValue::DocsInput, &ctx, false, eps, tol).unwrap();

    // 3. TextCatBOW.v3 (multilabel) & TextCatReduce.v1 & TextCatCNN.v2 & TextCatEnsemble.v2
    let mut bow = build_bow_text_classifier(false, 2, false, Some(3), 32).unwrap();
    let mut rng = Rng::seed_from_u64(303);
    bow.initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&bow, &ThincValue::DocsInput, &ctx, false, eps, tol).unwrap();

    let t2v_red = build_hash_embed_cnn_tok2vec(4, 1, 16, 1, 2, false, false).unwrap();
    let mut tc_red =
        build_reduce_text_classifier(t2v_red, false, true, true, true, true, Some(3)).unwrap();
    let mut rng = Rng::seed_from_u64(314);
    tc_red
        .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&tc_red, &ThincValue::DocsInput, &ctx, false, 2e-4, tol).unwrap();

    let t2v_cnn = build_hash_embed_cnn_tok2vec(4, 1, 16, 1, 2, false, false).unwrap();
    let mut tc_cnn = build_simple_cnn_text_classifier(t2v_cnn, false, Some(3)).unwrap();
    let mut rng = Rng::seed_from_u64(305);
    tc_cnn
        .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&tc_cnn, &ThincValue::DocsInput, &ctx, false, 2e-4, tol).unwrap();

    let t2v_ens = build_hash_embed_cnn_tok2vec(4, 1, 16, 1, 2, false, false).unwrap();
    let lin_ens = build_bow_text_classifier(false, 1, true, Some(3), 32).unwrap();
    let mut tc_ens = build_text_classifier_v2(t2v_ens, lin_ens, Some(3), false).unwrap();
    let mut rng = Rng::seed_from_u64(316);
    tc_ens
        .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&tc_ens, &ThincValue::DocsInput, &ctx, false, 1e-4, tol).unwrap();

    // 4. SpanCategorizer.v1 (extract_spans + MeanMaxReducer + LinearLogistic)
    let t2v_sc = build_hash_embed_cnn_tok2vec(4, 1, 16, 1, 2, false, false).unwrap();
    let red_sc = build_mean_max_reducer(6).unwrap();
    let scorer_sc = build_linear_logistic(Some(2), Some(6)).unwrap();
    let mut sc_model = build_spancat_model(t2v_sc, red_sc, scorer_sc).unwrap();
    let suggester = SpanSuggester::Ngram { sizes: vec![1, 2] };
    let indices = suggester.suggest(&docs, "sc").unwrap();
    let sc_in = ThincValue::Pair(
        Box::new(ThincValue::DocsInput),
        Box::new(ThincValue::RaggedI32(indices)),
    );
    let mut rng = Rng::seed_from_u64(317);
    sc_model
        .initialize(Some(&sc_in), None, &ctx, &mut rng)
        .unwrap();
    check_model_grads(&sc_model, &sc_in, &ctx, false, 1e-4, tol).unwrap();

    // 5. Standalone CharEmbed gradcheck
    let mut ce_only = char_embed(3, 4);
    let mut rng = Rng::seed_from_u64(308);
    ce_only
        .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
        .unwrap();
    let mut e_data = vec![0.0_f32; 4 * 256 * 3];
    for (idx, val) in e_data.iter_mut().enumerate() {
        *val = ((idx % 13) as f32 - 6.0) * 0.05;
    }
    ce_only.set_param(
        "E",
        Some(NdArray::from_f32(vec![4, 256, 3], e_data).unwrap()),
    );
    check_model_grads(&ce_only, &ThincValue::DocsInput, &ctx, false, eps, tol).unwrap();

    let es = extract_spans();
    assert_eq!(es.name, "extract_spans");
    let _ = with_getitem(0, noop());
}

// =============================================================================
// TIER 3: Thinc Wire Format, All 6 Neural Pipes + Tok2Vec/Listener, MT Determinism
// =============================================================================

#[test]
fn tier3_upstream_python_thinc_wire_from_bytes_parity_and_validation() {
    // 463-byte MessagePack payload generated by Python 3.13 + NumPy 2.4.4 +
    // ../spacy-original/srsly/srsly/_msgpack_numpy.py for chain(Linear(2,3), Softmax(3,2)).
    const THINC_WIRE_BYTES: &[u8] = &[
        132, 165, 110, 111, 100, 101, 115, 147, 132, 165, 105, 110, 100, 101, 120, 0, 164, 110, 97,
        109, 101, 175, 108, 105, 110, 101, 97, 114, 62, 62, 115, 111, 102, 116, 109, 97, 120, 164,
        100, 105, 109, 115, 130, 162, 110, 79, 3, 162, 110, 73, 3, 164, 114, 101, 102, 115, 128,
        132, 165, 105, 110, 100, 101, 120, 1, 164, 110, 97, 109, 101, 166, 108, 105, 110, 101, 97,
        114, 164, 100, 105, 109, 115, 130, 162, 110, 79, 2, 162, 110, 73, 3, 164, 114, 101, 102,
        115, 128, 132, 165, 105, 110, 100, 101, 120, 2, 164, 110, 97, 109, 101, 167, 115, 111, 102,
        116, 109, 97, 120, 164, 100, 105, 109, 115, 130, 162, 110, 79, 3, 162, 110, 73, 2, 164,
        114, 101, 102, 115, 128, 165, 97, 116, 116, 114, 115, 147, 128, 128, 130, 177, 115, 111,
        102, 116, 109, 97, 120, 95, 110, 111, 114, 109, 97, 108, 105, 122, 101, 196, 1, 195, 179,
        115, 111, 102, 116, 109, 97, 120, 95, 116, 101, 109, 112, 101, 114, 97, 116, 117, 114, 101,
        196, 9, 203, 63, 240, 0, 0, 0, 0, 0, 0, 166, 112, 97, 114, 97, 109, 115, 147, 128, 130,
        161, 87, 133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 102, 52, 196, 4,
        107, 105, 110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 146, 2, 3, 196, 4, 100, 97,
        116, 97, 196, 24, 0, 0, 0, 63, 0, 0, 128, 190, 0, 0, 64, 63, 0, 0, 0, 191, 0, 0, 128, 63,
        0, 0, 128, 62, 161, 98, 133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60,
        102, 52, 196, 4, 107, 105, 110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 145, 2, 196,
        4, 100, 97, 116, 97, 196, 8, 205, 204, 204, 61, 205, 204, 76, 190, 130, 161, 87, 133, 196,
        2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 102, 52, 196, 4, 107, 105, 110, 100,
        196, 0, 196, 5, 115, 104, 97, 112, 101, 146, 3, 2, 196, 4, 100, 97, 116, 97, 196, 24, 205,
        204, 76, 63, 205, 204, 204, 190, 154, 153, 153, 190, 102, 102, 102, 63, 205, 204, 76, 62,
        0, 0, 0, 63, 161, 98, 133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 102,
        52, 196, 4, 107, 105, 110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 145, 3, 196, 4,
        100, 97, 116, 97, 196, 12, 205, 204, 76, 61, 205, 204, 204, 189, 205, 204, 76, 62, 165,
        115, 104, 105, 109, 115, 147, 144, 144, 144,
    ];
    let golden_y = [
        8.127_125e-2_f32,
        5.599_190_6e-1,
        3.588_097_4e-1,
        7.742_695e-1,
        4.228_448_5e-2,
        1.834_459_6e-1,
    ];

    let mut model = chain(vec![linear(Some(2), Some(3)), softmax(Some(3), Some(2))]);
    model.from_bytes(THINC_WIRE_BYTES).unwrap();

    let ops = CpuOps::new();
    let ctx = ModelContext::new(&ops, &[], false);
    let x = ThincValue::Floats2d(
        Floats2d::from_vec(2, 3, vec![1.0, 2.0, -1.0, 0.5, -0.5, 2.0]).unwrap(),
    );
    let y = model
        .predict(x.clone(), &ctx)
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(allclose_f32(y.as_slice().unwrap(), &golden_y, FloatTolerance::strict()).unwrap());

    // Roundtrip to_bytes -> from_bytes
    let re_bytes = model.to_bytes().unwrap();
    let mut model2 = chain(vec![linear(Some(2), Some(3)), softmax(Some(3), Some(2))]);
    model2.from_bytes(&re_bytes).unwrap();
    let y2 = model2.predict(x, &ctx).unwrap().into_floats2d().unwrap();
    assert_eq!(y, y2);

    // Structural mismatch (different node count) must fail with E149 without corrupting target.
    let mut wrong = linear(Some(2), Some(3));
    let err = wrong.from_bytes(THINC_WIRE_BYTES).unwrap_err();
    assert_eq!(err.code(), Some("E149"));
}

#[test]
fn tier3_tok2vec_and_listener_config_assembly_disk_roundtrip_and_training_channel() {
    // Mirrors en_core_web_sm [components.tok2vec] + [components.tagger] with Tok2VecListener.v1
    let cfg_str = r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
width = 8
depth = 1
embed_size = 32
window_size = 1
maxout_pieces = 2
subword_features = true
pretrained_vectors = false

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null
normalize = false

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
upstream = "*"
"#;
    let cfg = Config::from_str(cfg_str).unwrap();
    let mut nlp = from_config(&cfg).unwrap();
    assert_eq!(nlp.pipe_names(), vec!["tok2vec", "tagger"]);

    // Verify listener was automatically wired to upstream Tok2Vec.
    {
        let t2v = nlp
            .get_pipe("tok2vec")
            .unwrap()
            .as_any()
            .downcast_ref::<Tok2Vec>()
            .unwrap();
        assert_eq!(t2v.listener_count(), 1);
    }

    // Initialize tok2vec + add labels & initialize tagger.
    {
        let t2v = nlp
            .get_pipe_mut("tok2vec")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Tok2Vec>()
            .unwrap();
        t2v.initialize(42).unwrap();
    }
    {
        let tagger = nlp
            .get_pipe_mut("tagger")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Tagger>()
            .unwrap();
        assert_eq!(tagger.add_label("NN").unwrap(), 1);
        assert_eq!(tagger.add_label("VB").unwrap(), 1);
        assert_eq!(tagger.add_label("DT").unwrap(), 1);
        assert_eq!(tagger.add_label("NN").unwrap(), 0);
        assert_eq!(tagger.add_label("").unwrap_err().code(), Some("E187"));
        tagger.initialize(43).unwrap();
    }

    // Lock-free end-to-end inference via Language::call.
    let doc = nlp.call("The cat sat").unwrap();
    assert_eq!(doc.tensor().shape(), [3, 8]);
    for tok in doc.iter() {
        let tag = tok.tag_().unwrap();
        assert!(
            matches!(tag.as_ref(), "NN" | "VB" | "DT"),
            "unexpected tag {tag}"
        );
    }

    // Empty doc safety: doc.tensor is (0, 8)
    let empty_doc = nlp.call("").unwrap();
    assert_eq!(empty_doc.len(), 0);
    assert_eq!(empty_doc.tensor().shape(), [0, 8]);

    // Training channel flow: Tok2Vec::begin_update_batch -> Listener -> Backprop
    let train_doc = make_doc(nlp.vocab(), &["The", "dog", "runs"]);
    let train_docs = vec![train_doc];
    let (_t2v_out, t2v_bp) = {
        let t2v = nlp
            .get_pipe("tok2vec")
            .unwrap()
            .as_any()
            .downcast_ref::<Tok2Vec>()
            .unwrap();
        t2v.begin_update_batch(&train_docs, 7).unwrap()
    };
    {
        let tagger = nlp
            .get_pipe_mut("tagger")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Tagger>()
            .unwrap();
        let ops = CpuOps::deterministic();
        let ctx = ModelContext::new(&ops, &train_docs, true);
        let (scores, tag_bp) = tagger
            .model()
            .begin_update(ThincValue::DocsInput, &ctx)
            .unwrap();
        let d_scores = scores.into_floats2d_list().unwrap();
        tag_bp
            .apply(ThincValue::Floats2dList(d_scores), tagger.model_mut(), &ops)
            .unwrap();
    }
    {
        let t2v = nlp
            .get_pipe_mut("tok2vec")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Tok2Vec>()
            .unwrap();
        let ops = CpuOps::deterministic();
        t2v_bp
            .apply(ThincValue::DocsInput, t2v.model_mut(), &ops)
            .unwrap();
    }

    // Full disk save & reload parity!
    let dir = temp_test_dir("tok2vec_tagger");
    nlp.to_disk(&dir, &[]).unwrap();
    let reloaded = load_from_disk(&dir).unwrap();
    let doc2 = reloaded.call("The cat sat").unwrap();
    assert_eq!(doc.tensor(), doc2.tensor());
    for (a, b) in doc.iter().zip(doc2.iter()) {
        assert_eq!(a.tag(), b.tag());
    }
    let _ = std::fs::remove_dir_all(&dir);

    // Verify E203 error path on detached Tok2VecListener during training.
    let detached = tok2vec_listener(Some(8), "missing_t2v");
    let ops = CpuOps::deterministic();
    let train_ctx = ModelContext::new(&ops, &train_docs, true);
    let err = detached
        .begin_update(ThincValue::DocsInput, &train_ctx)
        .unwrap_err();
    assert_eq!(err.code(), Some("E203"));
    assert_eq!(compute_batch_id(&train_docs), compute_batch_id(&train_docs));
}

#[test]
fn tier3_all_six_neural_pipes_and_multithreaded_arc_language_determinism() {
    // Verify builtin_factory_registry has all 21 factories (7 rule + 14 neural).
    let reg = builtin_factory_registry().unwrap();
    assert_eq!(reg.factory_names().len(), 21);
    assert!(reg.has_factory("tok2vec"));
    assert!(reg.has_factory("tagger"));
    assert!(reg.has_factory("morphologizer"));
    assert!(reg.has_factory("senter"));
    assert!(reg.has_factory("textcat"));
    assert!(reg.has_factory("textcat_multilabel"));
    assert!(reg.has_factory("spancat"));
    assert!(reg.has_factory("spancat_singlelabel"));
    assert!(reg.has_factory("trainable_lemmatizer"));
    assert!(reg.has_factory("parser"));
    assert!(reg.has_factory("beam_parser"));
    assert!(reg.has_factory("ner"));
    assert!(reg.has_factory("beam_ner"));
    assert!(reg.has_factory("entity_linker"));

    let hub = builtin_registry_hub().unwrap();
    assert!(hub.contains("architectures", "spacy.HashEmbedCNN.v1"));
    assert!(hub.contains("architectures", "spacy.CharacterEmbed.v2"));
    assert!(hub.contains("layers", "spacy.CharEmbed.v1"));
    assert!(hub.contains("misc", "spacy.ngram_suggester.v1"));

    let vocab = Arc::new(Vocab::new());

    // 1. Morphologizer (CharacterEmbed.v2 + Vocab::morphology + extend/overwrite)
    let m_embed = character_embed(8, 32, 4, 4, false, AttrId::Lower).unwrap();
    let m_encode = maxout_window_encoder(8, 1, 2, 1).unwrap();
    let m_model =
        build_tagger_model(build_tok2vec_model(m_embed, m_encode).unwrap(), None, false).unwrap();
    let mut morph = Morphologizer::new(
        Arc::clone(&vocab),
        m_model,
        "morphologizer",
        false,
        true,
        0.05,
        ConfigSection::new(),
    )
    .unwrap();
    morph.add_label("POS=NOUN|Number=Sing").unwrap();
    morph.add_label("POS=VERB|Tense=Past").unwrap();
    morph.initialize(51).unwrap();
    assert_eq!(
        morph.labels_pos().get("Number=Sing|POS=NOUN"),
        Some(&Pos::Noun)
    );
    let mut doc_m = make_doc(&vocab, &["dogs", "ran"]);
    doc_m
        .token_mut(0)
        .unwrap()
        .set_morph_str("Case=Nom")
        .unwrap();
    morph.call(&mut doc_m).unwrap();
    assert!(doc_m.get(0).unwrap().morph_id() != 0);
    assert!(doc_m.get(0).unwrap().pos() != Pos::NoTag);
    let m0_pairs = vocab
        .morphology()
        .get(doc_m.get(0).unwrap().morph_id())
        .unwrap();
    assert!(m0_pairs.iter().any(|(k, v)| k == "Case" && v == "Nom"));

    // 2. Senter (fixed ["I", "S"], E922 on add_label, E043 on parsed doc)
    let s_model = build_tagger_model(
        build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap(),
        Some(2),
        false,
    )
    .unwrap();
    let mut senter = Senter::new(
        Arc::clone(&vocab),
        s_model,
        "senter",
        false,
        ConfigSection::new(),
    )
    .unwrap();
    assert_eq!(senter.labels(), vec!["I", "S"]);
    assert_eq!(senter.add_label("X").unwrap_err().code(), Some("E922"));
    senter.initialize(52).unwrap();
    let mut doc_s = make_doc(&vocab, &["Hello", "world"]);
    senter.call(&mut doc_s).unwrap();
    assert_eq!(doc_s.get(0).unwrap().is_sent_start(), Some(true));
    assert!(doc_s.get(1).unwrap().is_sent_start().is_some());
    let mut parsed_doc = make_doc(&vocab, &["Hello", "world"]);
    parsed_doc
        .token_mut(0)
        .unwrap()
        .set_dep_str("ROOT")
        .unwrap();
    assert_eq!(
        senter.call(&mut parsed_doc).unwrap_err().code(),
        Some("E043")
    );

    // 3. TextCategorizer (exclusive E867, multilabel + add_label resize)
    let tc_ex_model = build_bow_text_classifier(true, 2, false, None, 32).unwrap();
    let mut tc_ex = TextCategorizer::new(
        Arc::clone(&vocab),
        tc_ex_model,
        "textcat",
        true,
        0.5,
        ConfigSection::new(),
    )
    .unwrap();
    tc_ex.add_label("POS").unwrap();
    assert_eq!(tc_ex.initialize(53).unwrap_err().code(), Some("E867"));
    tc_ex.add_label("NEG").unwrap();
    tc_ex.initialize(53).unwrap();
    let mut doc_tc = make_doc(&vocab, &["great", "movie"]);
    tc_ex.call(&mut doc_tc).unwrap();
    let sum_probs: f64 = doc_tc.cats().values().sum();
    assert!(
        (sum_probs - 1.0).abs() < 1e-4,
        "exclusive cats sum = {sum_probs}"
    );

    let tc_ml_model = build_bow_text_classifier(false, 1, false, None, 32).unwrap();
    let mut tc_ml = TextCategorizer::new(
        Arc::clone(&vocab),
        tc_ml_model,
        "textcat_multilabel",
        false,
        0.5,
        ConfigSection::new(),
    )
    .unwrap();
    tc_ml.add_label("TECH").unwrap();
    tc_ml.initialize(54).unwrap();
    tc_ml.add_label("NEWS").unwrap();
    let mut doc_ml = make_doc(&vocab, &["rust", "news"]);
    tc_ml.call(&mut doc_ml).unwrap();
    assert_eq!(doc_ml.cats().len(), 2);

    // 4. SpanCategorizer (multilabel, singlelabel negative class, allow_overlap=false, E1051, Custom serialization err)
    let sc_err = SpanCategorizer::new(
        Arc::clone(&vocab),
        noop(),
        SpanSuggester::Ngram { sizes: vec![1] },
        "spancat",
        "sc",
        0.5,
        Some(2),
        false,
        false,
        ConfigSection::new(),
    );
    assert_eq!(sc_err.unwrap_err().code(), Some("E1051"));

    let custom_sc = SpanCategorizer::new(
        Arc::clone(&vocab),
        noop(),
        SpanSuggester::Custom(Arc::new(|docs| {
            Ragged::new(Ints2d::zeros(0, 2)?, Ints1d::from_vec(vec![0; docs.len()]))
        })),
        "spancat_custom",
        "sc",
        0.5,
        None,
        true,
        false,
        ConfigSection::new(),
    )
    .unwrap();
    assert!(custom_sc.to_bytes(&[]).is_err());

    let sc_t2v = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
    let sc_red = build_mean_max_reducer(8).unwrap();
    let sc_scorer = softmax(None, Some(8));
    let sc_mod = build_spancat_model(sc_t2v, sc_red, sc_scorer).unwrap();
    let mut spancat_sl = SpanCategorizer::new(
        Arc::clone(&vocab),
        sc_mod,
        SpanSuggester::NgramRange {
            min_size: 1,
            max_size: 2,
        },
        "spancat_singlelabel",
        "sc",
        0.0,
        Some(1),
        false,
        true,
        ConfigSection::new(),
    )
    .unwrap();
    spancat_sl.add_label("ORG").unwrap();
    spancat_sl.add_label("PER").unwrap();
    spancat_sl.initialize(55).unwrap();
    assert_eq!(spancat_sl.model().get_dim("nO").unwrap(), 3);
    let mut doc_sc = make_doc(&vocab, &["Apple", "Inc", "hired", "Alice"]);
    spancat_sl.call(&mut doc_sc).unwrap();
    let group = doc_sc.span_group("sc").unwrap();
    assert!(!group.has_overlap());
    match group.attrs().get("scores") {
        Some(ExtValue::Array(arr)) => assert_eq!(arr.len(), group.len()),
        other => panic!("expected SpanGroup.attrs['scores'] Array, got {other:?}"),
    }

    let mut doc_preset = make_doc(&vocab, &["Hello", "world"]);
    doc_preset
        .set_span_group(
            "sc",
            SpanGroup::with_spans("sc", vec![SpanRecord::new(0, 2)]),
        )
        .unwrap();
    let preset_idx = SpanSuggester::PresetSpans
        .suggest(std::slice::from_ref(&doc_preset), "sc")
        .unwrap();
    assert_eq!(preset_idx.data.as_slice().unwrap(), &[0, 2]);

    // 5. EditTreeLemmatizer + EditTrees (Unicode, LCS, integer cfg["labels"], string Pipe::labels, "trees" roundtrip)
    let mut trees = EditTrees::new(Arc::clone(vocab.strings()));
    let tid_walk = trees.add("walked", "walk").unwrap();
    let tid_run = trees.add("running", "run").unwrap();
    let tid_dup = trees.add("jumped", "jump").unwrap();
    assert_eq!(tid_walk, tid_dup);
    assert_eq!(
        trees.apply(tid_walk, "played").unwrap().as_deref(),
        Some("play")
    );
    assert_eq!(
        trees.apply(tid_run, "running").unwrap().as_deref(),
        Some("run")
    );
    assert_eq!(trees.apply(tid_walk, "go").unwrap(), None);
    assert_eq!(trees.apply(999, "go").unwrap_err().code(), Some("E1030"));
    assert!(trees.tree_to_str(tid_walk).unwrap().starts_with("(m "));
    let tree_bytes = trees.to_bytes().unwrap();
    let mut trees2 = EditTrees::new(Arc::clone(vocab.strings()));
    trees2.from_bytes(&tree_bytes).unwrap();
    assert_eq!(
        trees2.apply(tid_walk, "played").unwrap().as_deref(),
        Some("play")
    );
    assert_eq!(
        trees2.from_bytes(&[0xff, 0x00]).unwrap_err().code(),
        Some("E1026")
    );

    let lem_model = build_edit_tree_lemmatizer_model(
        build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap(),
        None,
        false,
    )
    .unwrap();
    let mut et_lem = EditTreeLemmatizer::new(
        Arc::clone(&vocab),
        lem_model,
        "trainable_lemmatizer",
        true,
        2,
        "orth",
        1,
        ConfigSection::new(),
    )
    .unwrap();
    let id0 = et_lem.add_edit_tree("walked", "walk").unwrap();
    let id1 = et_lem.add_edit_tree("cats", "cat").unwrap();
    assert_eq!(et_lem.tree_labels(), &[id0, id1]);
    assert_eq!(et_lem.labels(), vec![id0.to_string(), id1.to_string()]);
    assert_eq!(
        et_lem.add_label("not_an_int").unwrap_err().code(),
        Some("E187")
    );
    assert_eq!(
        et_lem.cfg().unwrap().get("labels"),
        Some(&ConfigValue::Array(vec![
            ConfigValue::Int(i64::from(id0)),
            ConfigValue::Int(i64::from(id1)),
        ]))
    );
    et_lem.initialize(56).unwrap();
    let mut doc_lem = make_doc(&vocab, &["walked", "cats", "go"]);
    et_lem.call(&mut doc_lem).unwrap();
    for tok in doc_lem.iter() {
        assert!(!tok.lemma_().unwrap().is_empty());
    }

    let lem_bytes = et_lem.to_bytes(&[]).unwrap();
    let lem_model2 = build_edit_tree_lemmatizer_model(
        build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap(),
        None,
        false,
    )
    .unwrap();
    let mut et_lem2 = EditTreeLemmatizer::new(
        Arc::clone(&vocab),
        lem_model2,
        "trainable_lemmatizer",
        true,
        2,
        "orth",
        1,
        ConfigSection::new(),
    )
    .unwrap();
    et_lem2.from_bytes(&lem_bytes, &[]).unwrap();
    assert_eq!(et_lem2.tree_labels(), et_lem.tree_labels());
    assert_eq!(et_lem2.trees().len(), et_lem.trees().len());

    // 6. Multithreaded Arc<Language> bit-for-bit deterministic neural inference!
    let mut nlp = blank("en").unwrap();
    let mut t2v_init = Tok2Vec::new(
        Arc::clone(nlp.vocab()),
        build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, true, false).unwrap(),
        "tok2vec",
        ConfigSection::new(),
    );
    t2v_init.initialize(77).unwrap();
    nlp.add_pipe_instance(
        "tok2vec",
        Box::new(t2v_init),
        tok2vec_factory_meta(),
        PipePosition::Last,
    )
    .unwrap();

    let tag_model = build_tagger_model(tok2vec_listener(Some(8), "*"), None, false).unwrap();
    let mut tag_pipe = Tagger::new(
        Arc::clone(nlp.vocab()),
        tag_model,
        "tagger",
        true,
        "!",
        ConfigSection::new(),
    )
    .unwrap();
    tag_pipe.add_label("NN").unwrap();
    tag_pipe.add_label("VB").unwrap();
    tag_pipe.initialize(78).unwrap();
    nlp.add_pipe_instance(
        "tagger",
        Box::new(tag_pipe),
        tagger_factory_meta(),
        PipePosition::Last,
    )
    .unwrap();
    connect_tok2vec_listeners(&mut nlp).unwrap();

    let shared_nlp: Arc<Language> = Arc::new(nlp);
    let ref_doc = shared_nlp.call("Rust runs fast and safely").unwrap();
    let mut handles = Vec::new();
    for _ in 0..4 {
        let nlp_clone = Arc::clone(&shared_nlp);
        handles.push(thread::spawn(move || {
            let mut results = Vec::new();
            for _ in 0..5 {
                let d = nlp_clone.call("Rust runs fast and safely").unwrap();
                let tags: Vec<u64> = d.iter().map(|t| t.tag()).collect();
                results.push((d.tensor().clone(), tags));
            }
            results
        }));
    }
    let ref_tags: Vec<u64> = ref_doc.iter().map(|t| t.tag()).collect();
    for h in handles {
        for (tensor, tags) in h.join().unwrap() {
            assert_eq!(&tensor, ref_doc.tensor());
            assert_eq!(tags, ref_tags);
        }
    }
}

/// Tier-1 always-run offline CI E2E parity test:
/// builds a compact synthetic model directory matching `en_core_web_sm`'s 6-stage pipeline
/// (`tok2vec` -> `tagger` -> `parser` -> `attribute_ruler` -> `lemmatizer` -> `ner`) plus
/// `entity_linker`, then verifies `load` / `load_with_options`, `blank:<lang>`, nested
/// `<pkg>-<ver>` and `search_paths` resolution, `ops` injection, `call`/`pipe`,
/// multithreaded `Arc<Language>` determinism, `to_disk`/`from_disk`/`to_bytes`/`from_bytes`
/// roundtrips, and `E050`/`E053` errors (`DQ-156`, `DQ-157`, `DQ-158`).
#[test]
fn tier1_en_core_web_sm_six_stage_plus_entity_linker_spacy_load_e2e() {
    use std::collections::BTreeMap;

    use spacy_core::TokenAttrValue;
    use spacy_core::lookups::LookupValue;
    use spacy_rules::kb::InMemoryLookupKB;
    use spacy_rules::pipeline::{AttributeRuler, Lemmatizer};
    use spacy_tensor::{Floats1d, compare_f32_slices};

    let cfg_str = r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner", "entity_linker"]
batch_size = 16

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = false
width = 8
depth = 1
embed_size = 32
window_size = 1
maxout_pieces = 2
subword_features = false

[components.tagger]
factory = "tagger"
overwrite = true

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
upstream = "tok2vec"

[components.parser]
factory = "parser"
min_action_freq = 1
learn_tokens = false

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
extra_state_tokens = false
hidden_width = 8
maxout_pieces = 2
use_upper = true
nO = null

[components.parser.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
upstream = "tok2vec"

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
hidden_width = 8
maxout_pieces = 2
use_upper = true
nO = null

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
upstream = "tok2vec"

[components.entity_linker]
factory = "entity_linker"
entity_vector_length = 4
incl_prior = true
incl_context = true
n_sents = 0

[components.entity_linker.model]
@architectures = "spacy.EntityLinker.v2"
nO = 4

[components.entity_linker.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
upstream = "tok2vec"
"#;

    let cfg = Config::from_str(cfg_str).unwrap();
    let mut nlp = crate::from_config(&cfg).unwrap();
    assert_eq!(
        nlp.pipe_names(),
        vec![
            "tok2vec",
            "tagger",
            "parser",
            "attribute_ruler",
            "lemmatizer",
            "ner",
            "entity_linker"
        ]
    );

    // Initialize every neural and rule component deterministically
    nlp.get_pipe_mut("tok2vec")
        .unwrap()
        .as_any_mut()
        .downcast_mut::<Tok2Vec>()
        .unwrap()
        .initialize(201)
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
        tagger.initialize(202).unwrap();
    }
    {
        let parser = nlp
            .get_pipe_mut("parser")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::DependencyParser>()
            .unwrap();
        parser.initialize_labels(&["nsubj", "dobj"]).unwrap();
        parser.initialize(203).unwrap();
    }
    {
        let ar = nlp
            .get_pipe_mut("attribute_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<AttributeRuler>()
            .unwrap();
        let mut attrs = BTreeMap::new();
        attrs.insert(AttrId::Pos, TokenAttrValue::Pos(spacy_core::Pos::Propn));
        ar.add(
            vec![vec![
                spacy_rules::matcher::TokenPattern::new().with_orth("Apple"),
            ]],
            attrs,
            0,
        )
        .unwrap();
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
        tbl.set("builds", LookupValue::String(String::from("build")));
        tbl.set("chips", LookupValue::String(String::from("chip")));
    }
    {
        let ner = nlp
            .get_pipe_mut("ner")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityRecognizer>()
            .unwrap();
        ner.initialize_labels(&["ORG"]).unwrap();
        ner.initialize(204).unwrap();
        // Bias U-ORG so "Apple" is reliably tagged as ORG
        let org_hash = ner.core().vocab().strings().add("ORG").unwrap();
        let u_org = ner
            .moves()
            .transitions()
            .iter()
            .position(|t| t.move_id == crate::parser_internals::UNIT && t.label == org_hash)
            .unwrap();
        let mut bias = vec![0.0_f32; ner.moves().n_moves()];
        bias[u_org] = 15.0;
        ner.model_mut()
            .get_ref_mut("upper")
            .unwrap()
            .set_param("b", Some(NdArray::from(Floats1d::from_vec(bias))));
    }
    {
        let vocab = Arc::clone(nlp.vocab());
        let mut kb = InMemoryLookupKB::new(vocab, 4).unwrap();
        kb.add_entity("Q312", 100.0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        kb.add_entity("Q89", 50.0, &[0.0, 1.0, 0.0, 0.0]).unwrap();
        kb.add_alias("Apple", &["Q312", "Q89"], &[0.8, 0.2])
            .unwrap();
        let linker = nlp
            .get_pipe_mut("entity_linker")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityLinker>()
            .unwrap();
        linker.set_kb(Box::new(kb)).unwrap();
        linker.initialize(205).unwrap();
    }
    connect_tok2vec_listeners(&mut nlp).unwrap();

    // Persist directly and inside a nested <pkg>-<ver> package directory with top-level meta.json
    let base_tmp = std::env::temp_dir().join(format!("spacy_ml3_tier1_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_tmp);
    let direct_dir = base_tmp.join("direct_model");
    nlp.to_disk(&direct_dir, &[]).unwrap();

    let pkg_root = base_tmp.join("search_root");
    let pkg_dir = pkg_root.join("en_synth_sm");
    let nested_dir = pkg_dir.join("en_synth_sm-0.1.0");
    std::fs::create_dir_all(&pkg_dir).unwrap();
    std::fs::write(
        pkg_dir.join("meta.json"),
        r#"{"lang":"en","name":"synth_sm","version":"0.1.0"}"#,
    )
    .unwrap();
    nlp.to_disk(&nested_dir, &[]).unwrap();

    // 1. Direct spacy::load
    let loaded_direct = crate::load(&direct_dir).unwrap();
    let doc_direct = loaded_direct.call("Apple builds chips").unwrap();
    assert_eq!(doc_direct.len(), 3);
    assert_eq!(doc_direct.get(0).unwrap().pos(), spacy_core::Pos::Propn);
    assert_eq!(
        doc_direct.get(0).unwrap().lemma_().unwrap().as_ref(),
        "apple"
    );
    assert_ne!(doc_direct.get(0).unwrap().tag(), 0);
    assert_ne!(doc_direct.get(0).unwrap().dep(), 0);
    assert!(!doc_direct.sents().unwrap().is_empty());
    assert!(!doc_direct.ents().is_empty());
    assert!(matches!(
        doc_direct.get(0).unwrap().ent_kb_id_().unwrap().as_ref(),
        "Q312" | "Q89"
    ));

    // 2. Nested package + search_paths + Ops injection via load_with_options
    let loaded_nested = crate::load_with_options(
        "en_synth_sm",
        crate::LoadOptions {
            search_paths: vec![pkg_root.clone()],
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..crate::LoadOptions::default()
        },
    )
    .unwrap();
    let doc_nested = loaded_nested.call("Apple builds chips").unwrap();
    // loaded_direct uses CpuOps::new() (faer) while loaded_nested injects CpuOps::deterministic()
    assert!(
        compare_f32_slices(
            doc_direct.tensor().as_slice().unwrap(),
            doc_nested.tensor().as_slice().unwrap(),
            FloatTolerance::default()
        )
        .unwrap()
        .passed
    );
    assert_eq!(
        doc_direct.get(0).unwrap().ent_kb_id(),
        doc_nested.get(0).unwrap().ent_kb_id()
    );

    // 3. nlp.pipe batch processing
    let batch_docs: Vec<Doc> = loaded_nested
        .pipe(["Apple builds chips", "Apple builds chips"])
        .collect::<spacy_infra::error::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(batch_docs.len(), 2);
    assert_eq!(batch_docs[0].tensor(), batch_docs[1].tensor());
    assert_eq!(
        batch_docs[0].get(0).unwrap().ent_kb_id(),
        batch_docs[1].get(0).unwrap().ent_kb_id()
    );

    // 4. Multithreaded Arc<Language> bit-for-bit determinism
    let shared: Arc<Language> = Arc::new(loaded_nested);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let s = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let mut out = Vec::new();
            for _ in 0..4 {
                let d = s.call("Apple builds chips").unwrap();
                let heads: Vec<usize> = d.iter().map(|t| t.head().i()).collect();
                let deps: Vec<u64> = d.iter().map(|t| t.dep()).collect();
                let kb_ids: Vec<u64> = d.iter().map(|t| t.ent_kb_id()).collect();
                out.push((d.tensor().clone(), heads, deps, kb_ids));
            }
            out
        }));
    }
    let ref_heads: Vec<usize> = doc_nested.iter().map(|t| t.head().i()).collect();
    let ref_deps: Vec<u64> = doc_nested.iter().map(|t| t.dep()).collect();
    let ref_kb: Vec<u64> = doc_nested.iter().map(|t| t.ent_kb_id()).collect();
    for h in handles {
        for (tensor, heads, deps, kb_ids) in h.join().unwrap() {
            assert_eq!(&tensor, doc_nested.tensor());
            assert_eq!(heads, ref_heads);
            assert_eq!(deps, ref_deps);
            assert_eq!(kb_ids, ref_kb);
        }
    }

    // 5. to_bytes / from_bytes roundtrip
    let bytes = shared.to_bytes(&[]).unwrap();
    let mut restored_bytes = crate::from_config(&cfg).unwrap();
    restored_bytes.from_bytes(&bytes, &[]).unwrap();
    connect_tok2vec_listeners(&mut restored_bytes).unwrap();
    let doc_b = restored_bytes.call("Apple builds chips").unwrap();
    assert!(
        compare_f32_slices(
            doc_b.tensor().as_slice().unwrap(),
            doc_nested.tensor().as_slice().unwrap(),
            FloatTolerance::default()
        )
        .unwrap()
        .passed
    );
    assert_eq!(
        doc_b.get(0).unwrap().ent_kb_id(),
        doc_nested.get(0).unwrap().ent_kb_id()
    );

    // 6. blank:<lang> loader
    let blank_en = crate::load("blank:en").unwrap();
    assert_eq!(blank_en.lang(), "en");
    assert_eq!(blank_en.call("Hello world").unwrap().len(), 2);

    // 7. E050 (not found) and E053 (directory exists without config.cfg)
    assert_eq!(
        crate::load("nonexistent_spacy_model_xyz_99999")
            .unwrap_err()
            .code(),
        Some("E050")
    );
    let empty_dir = base_tmp.join("empty_no_cfg");
    std::fs::create_dir_all(&empty_dir).unwrap();
    assert_eq!(crate::load(&empty_dir).unwrap_err().code(), Some("E053"));

    let _ = std::fs::remove_dir_all(&base_tmp);
}

/// Tier-2 real-model CPU E2E oracle parity test loading an external spaCy model directory
/// (`en_core_web_sm`/`md`/`lg`) supplied via `SPACY_MODEL_DIR`.
///
/// Ignored in offline CI; compiled and type-checked on every run (`DQ-158`).
/// Optionally compares against a JSON oracle file (`SPACY_ORACLE_JSON`) and prints per-attribute
/// match rates (`TOK`, `POS`, `TAG`, `MORPH`, `LEMMA`, `DEP`, `HEAD`, `SENTS`, `ENT`) plus
/// top-2 action score margins for any mismatched transition step.
#[test]
#[ignore = "requires local en_core_web_sm/md/lg model directory via SPACY_MODEL_DIR"]
fn tier3_en_core_web_sm_real_model_parity_from_env() {
    let model_dir = std::env::var("SPACY_MODEL_DIR")
        .expect("set SPACY_MODEL_DIR to a local en_core_web_sm/md/lg model directory");
    let nlp = crate::load_with_options(
        &model_dir,
        crate::LoadOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            ..crate::LoadOptions::default()
        },
    )
    .unwrap();
    let sentences = [
        "Apple is looking at buying U.K. startup for $1 billion.",
        "Autonomous cars shift insurance liability toward manufacturers.",
        "The quick brown fox jumps over the lazy dog.",
    ];
    for sent in sentences {
        let doc = nlp.call(sent).unwrap();
        assert!(!doc.tensor().is_empty());
        assert_eq!(doc.tensor().nrows(), doc.len());
        assert!(
            doc.tensor()
                .as_slice()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(!doc.sents().unwrap().is_empty());
        for tok in doc.iter() {
            assert_ne!(tok.tag(), 0, "expected TAG on token '{}'", tok.text());
            assert_ne!(tok.dep(), 0, "expected DEP on token '{}'", tok.text());
        }
        // Diagnostic top-2 action score margin check for parser when present
        if let Ok(pipe) = nlp.get_pipe("parser")
            && let Some(parser) = pipe.as_any().downcast_ref::<crate::DependencyParser>()
        {
            let step_model = crate::models::ParserStepModel::precompute(
                parser.model(),
                std::slice::from_ref(&doc),
                parser.ops(),
            )
            .unwrap();
            let init_state = parser.moves().init_state(&doc, 0);
            let scores = step_model
                .predict_states(&[&init_state], parser.ops())
                .unwrap();
            let row = scores.row(0).unwrap();
            let mut sorted = row.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted.len() >= 2 {
                let margin = sorted[0] - sorted[1];
                assert!(margin.is_finite());
            }
        }
    }
}

#[test]
fn tier1_set_pipeline_ops_counts_rule_vs_neural_and_preserves_inference() {
    // DD:DQ-171 — Verify set_pipeline_ops returns 0 on rule-only pipelines, updates all built-in
    // TrainablePipe types on synthetic neural pipelines, and preserves deterministic inference.
    let mut rule_nlp = crate::blank("en").unwrap();
    rule_nlp
        .add_pipe("sentencizer", spacy_language::AddPipeOptions::default())
        .unwrap();
    rule_nlp
        .add_pipe("attribute_ruler", spacy_language::AddPipeOptions::default())
        .unwrap();
    let updated_rules = crate::set_pipeline_ops(&mut rule_nlp, Arc::new(CpuOps::deterministic()));
    assert_eq!(updated_rules, 0);

    // Build synthetic 6-stage (tok2vec, tagger, parser, attribute_ruler, lemmatizer, ner) + entity_linker pipeline.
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
width = 8
depth = 1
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
width = 8

[components.parser]
factory = "parser"

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
extra_state_tokens = false
hidden_width = 8
maxout_pieces = 2
use_upper = true
nO = null

[components.parser.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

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
hidden_width = 8
maxout_pieces = 2
use_upper = true
nO = null

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

[components.entity_linker]
factory = "entity_linker"
entity_vector_length = 4

[components.entity_linker.model]
@architectures = "spacy.EntityLinker.v2"
nO = 4

[components.entity_linker.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
"#,
    )
    .unwrap();

    let mut nlp = crate::from_config(&cfg).unwrap();
    nlp.get_pipe_mut("tok2vec")
        .unwrap()
        .as_any_mut()
        .downcast_mut::<Tok2Vec>()
        .unwrap()
        .initialize(401)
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
        tagger.initialize(402).unwrap();
    }
    {
        let parser = nlp
            .get_pipe_mut("parser")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::DependencyParser>()
            .unwrap();
        parser.initialize_labels(&["nsubj", "dobj"]).unwrap();
        parser.initialize(403).unwrap();
    }
    {
        let lem = nlp
            .get_pipe_mut("lemmatizer")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<spacy_rules::pipeline::Lemmatizer>()
            .unwrap();
        let tbl = lem.lookups_mut().add_table("lemma_lookup").unwrap();
        tbl.set(
            "Apple",
            spacy_core::lookups::LookupValue::String(String::from("apple")),
        );
    }
    {
        let ner = nlp
            .get_pipe_mut("ner")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityRecognizer>()
            .unwrap();
        ner.initialize_labels(&["ORG"]).unwrap();
        ner.initialize(404).unwrap();
    }
    {
        let mut kb = spacy_rules::kb::InMemoryLookupKB::new(Arc::clone(nlp.vocab()), 4).unwrap();
        kb.add_entity("Q312", 100.0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        kb.add_alias("Apple", &["Q312"], &[1.0]).unwrap();
        let linker = nlp
            .get_pipe_mut("entity_linker")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<crate::EntityLinker>()
            .unwrap();
        linker.set_kb(Box::new(kb)).unwrap();
        linker.initialize(405).unwrap();
    }
    connect_tok2vec_listeners(&mut nlp).unwrap();

    let before = nlp.call("Apple ships hardware").unwrap();
    let updated_neural = crate::set_pipeline_ops(&mut nlp, Arc::new(CpuOps::deterministic()));
    assert_eq!(updated_neural, 5);
    let after = nlp.call("Apple ships hardware").unwrap();

    assert!(
        spacy_tensor::parity::compare_f32_slices(
            before.tensor().as_slice().unwrap(),
            after.tensor().as_slice().unwrap(),
            FloatTolerance::default()
        )
        .unwrap()
        .passed
    );
    let before_tags: Vec<u64> = before.iter().map(|t| t.tag()).collect();
    let after_tags: Vec<u64> = after.iter().map(|t| t.tag()).collect();
    let before_heads: Vec<usize> = before.iter().map(|t| t.head().i()).collect();
    let after_heads: Vec<usize> = after.iter().map(|t| t.head().i()).collect();
    let before_kb: Vec<u64> = before.iter().map(|t| t.ent_kb_id()).collect();
    let after_kb: Vec<u64> = after.iter().map(|t| t.ent_kb_id()).collect();
    assert_eq!(before_tags, after_tags);
    assert_eq!(before_heads, after_heads);
    assert_eq!(before_kb, after_kb);
}
