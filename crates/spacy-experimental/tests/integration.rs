//! Three-axis offline integration test suite for `spacy-experimental` (`DQ-272`).
//!
//! - Axis 1: Neural layers (`FlattenerOp`, `PairwiseBilinearOp` / `BiaffineOp`, `BilinearOp`),
//!   full architectures (`SpanFinder.v1`, `PairwiseBilinear.v1`, `Bilinear.v1`) central
//!   finite-difference `gradcheck` and `CpuOps::new()` vs `CpuOps::deterministic()` parity, plus
//!   Chu-Liu-Edmonds MST decoding edge cases and error rejection.
//! - Axis 2: Component-level offline training convergence, scoring (`@scorers` 6x), byte & disk
//!   serialization roundtrips, `std::thread::scope` multi-threaded `&self` determinism, `@misc`
//!   suggesters (7x) with `SpanCategorizer` roundtrip, and error contracts (`E029`, `E030`,
//!   `E187`, `Registry`, `Config`, `InvalidInput`).
//! - Axis 3: End-to-end `config.cfg` assembly, `init_nlp_with_options`, `train_with_options`
//!   (with EMA checkpointing), `set_pipeline_ops_with`, and `load_from_disk` reload parity across
//!   Biaffine parsing, `SpanFinder` + `SpanCategorizer`, and `CharPretokenizer` +
//!   `CharTaggerTokenizer` / `CharNerTokenizer`.

// DD:DQ-272 — Three-axis offline integration suite covering layers/MST, component convergence/roundtrip/threads, and E2E config/init/train/reload pipelines.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy_core::Pos;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::serialize::DocBin;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_infra::config::{Config, ConfigSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_language::tokenizer::DocTokenizer;
use spacy_ml::models::{
    SpanSuggester, build_hash_embed_cnn_tok2vec, build_linear_logistic, build_mean_max_reducer,
    build_spancat_model, build_tagger_model, build_tb_parser_model,
};
use spacy_ml::pipeline::{SpanCategorizer, Tok2Vec, TrainablePipe, set_pipeline_ops_with};
use spacy_ml::thinc::combinators::chain;
use spacy_ml::thinc::gradcheck::{DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads};
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{CpuOps, FloatTolerance, Floats2d, Ints1d, Ops, compare_f32_slices};
use spacy_training::example::Example;
use spacy_training::initialize::{InitNlpOptions, init_nlp_with_options};
use spacy_training::optimizer::{AdamConfig, Optimizer};
use spacy_training::registry::ScorerFn;
use spacy_training::schedule::FloatSchedule;
use spacy_training::scorer::ScoreValue;
use spacy_training::train_loop::{TrainOptions, train_with_options};
use spacy_training::traits::TrainableComponent;

use spacy_experimental::{
    ArcLabeler, ArcPredicter, BiaffineOp, CharNerTokenizer, CharPretokenizer, CharTaggerTokenizer,
    DEFAULT_PREDICTED_KEY, DEFAULT_TRAINING_KEY, PairwiseBilinearOp, SpanFinder, bilinear_layer,
    blank, build_bilinear, build_pairwise_bilinear, build_span_finder_model, chu_liu_edmonds,
    experimental_dispatch_registry, experimental_factory_registry, experimental_registry_hub,
    flattener, from_config, load_from_disk, make_arc_labeler_scorer, make_arc_predicter_scorer,
    make_biaffine_parser_scorer, make_default_span_finder_scorer, make_tokenizer_scorer,
    make_tokenizer_senter_scorer, mst_decode, pairwise_bilinear_layer,
    register_experimental_factories, register_experimental_registries, span_finder_suggester,
    subtree_suggester,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spacy_experimental_int_{label}_{}_{id}",
        std::process::id()
    ));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Thin test-only wrapper turning `Floats2d` into `Pair(Floats2d, fixed Ints1d)` so
/// `check_model_grads(..., check_input = true)` verifies both input and parameter gradients
/// of `PairwiseBilinearOp` and `BilinearOp` without modifying `spacy-ml`.
#[derive(Debug)]
struct PairAttachOp {
    aux: Vec<i32>,
}

impl LayerOp for PairAttachOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let aux = Ints1d::from_vec(self.aux.clone());
        let out = ThincValue::Pair(Box::new(input), Box::new(ThincValue::Ints1d(aux)));
        let bp = Backprop::new(|d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
            let ThincValue::Pair(first, _) = d_y else {
                return Err(SpacyError::Tensor(String::from("expected Pair gradient")));
            };
            Ok(*first)
        });
        Ok((out, bp))
    }
}

fn wrap_with_fixed_aux(inner: Model, aux: Vec<i32>) -> Model {
    let attach = Model::new("test_pair_attach", Arc::new(PairAttachOp { aux }));
    chain(vec![attach, inner])
}

fn make_dep_doc(
    nlp: &Language,
    words: &[&str],
    heads: &[usize],
    deps: &[&str],
    sent_starts: &[bool],
) -> Doc {
    let spaces: Vec<bool> = (0..words.len()).map(|i| i + 1 < words.len()).collect();
    let mut doc = Doc::from_words(Arc::clone(nlp.vocab()), words, Some(&spaces)).unwrap();
    for (i, &ss) in sent_starts.iter().enumerate() {
        doc.token_mut(i).unwrap().set_sent_start(Some(ss)).unwrap();
    }
    for (i, &h) in heads.iter().enumerate() {
        doc.set_head(i, h).unwrap();
        doc.token_mut(i).unwrap().set_dep_str(deps[i]).unwrap();
    }
    doc
}

fn make_pred_sent_doc(nlp: &Language, words: &[&str], sent_starts: &[bool]) -> Doc {
    let spaces: Vec<bool> = (0..words.len()).map(|i| i + 1 < words.len()).collect();
    let mut doc = Doc::from_words(Arc::clone(nlp.vocab()), words, Some(&spaces)).unwrap();
    for (i, &ss) in sent_starts.iter().enumerate() {
        doc.token_mut(i).unwrap().set_sent_start(Some(ss)).unwrap();
    }
    doc
}

fn make_span_doc(nlp: &Language, words: &[&str], key: &str, spans: &[(usize, usize, &str)]) -> Doc {
    let spaces: Vec<bool> = (0..words.len()).map(|i| i + 1 < words.len()).collect();
    let mut doc = Doc::from_words(Arc::clone(nlp.vocab()), words, Some(&spaces)).unwrap();
    for i in 0..words.len() {
        doc.token_mut(i)
            .unwrap()
            .set_sent_start(Some(i == 0))
            .unwrap();
    }
    let mut group = SpanGroup::new(key);
    for &(s, e, lbl) in spans {
        if lbl.is_empty() {
            group.push(SpanRecord::new(s, e));
        } else {
            let lbl_id = nlp.vocab().strings().add(lbl).unwrap();
            group.push(SpanRecord::with_label(s, e, lbl_id));
        }
    }
    doc.set_span_group(key, group).unwrap();
    doc
}

fn make_char_examples(
    nlp: &Language,
    pretok: &CharPretokenizer,
    pairs: &[(&str, &[&str], &[bool])],
) -> Vec<Example> {
    let mut out = Vec::with_capacity(pairs.len());
    for &(text, words, sent_starts) in pairs {
        let pred = pretok.tokenize(text).unwrap();
        let spaces: Vec<bool> = (0..words.len()).map(|i| i + 1 < words.len()).collect();
        let mut gold = Doc::from_words(Arc::clone(nlp.vocab()), words, Some(&spaces)).unwrap();
        for (i, &ss) in sent_starts.iter().enumerate() {
            gold.token_mut(i).unwrap().set_sent_start(Some(ss)).unwrap();
        }
        out.push(Example::new(pred, gold).unwrap());
    }
    out
}

fn make_adam(lr: f64) -> Optimizer {
    Optimizer::adam(AdamConfig {
        learn_rate: FloatSchedule::constant(lr).unwrap(),
        use_averages: false,
        ..AdamConfig::default()
    })
    .unwrap()
}

fn resolve_arch_model(raw_cfg: &str) -> Model {
    let hub = experimental_registry_hub().unwrap();
    let cfg = Config::from_str(raw_cfg).unwrap();
    let resolved = cfg.resolve(&hub).unwrap();
    resolved
        .root()
        .get_object_as::<Model>("model")
        .unwrap()
        .clone()
}

// =========================================================================
// Axis 1: Layers, full architectures, gradcheck, CpuOps parity, and MST
// =========================================================================

#[test]
fn axis1_layers_architectures_gradcheck_parity_and_mst() {
    // Verify BiaffineOp is the exact type alias of PairwiseBilinearOp.
    assert_eq!(
        std::any::TypeId::of::<BiaffineOp>(),
        std::any::TypeId::of::<PairwiseBilinearOp>()
    );

    let ops_fast = CpuOps::new();
    let ops_det = CpuOps::deterministic();
    let tol = FloatTolerance {
        atol: 1e-5,
        rtol: 1e-5,
    };

    // 1. FlattenerOp gradcheck & parity.
    let flat_model = flattener();
    let x_list = ThincValue::Floats2dList(vec![
        Floats2d::from_vec(2, 4, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8]).unwrap(),
        Floats2d::from_vec(3, 4, vec![0.2; 12]).unwrap(),
    ]);
    let ctx_det = ModelContext::new(&ops_det, &[], true);
    let rep = check_model_grads(
        &flat_model,
        &x_list,
        &ctx_det,
        true,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(rep.max_input_abs_diff.unwrap() < 1e-4);

    let y_fast = flat_model
        .predict(x_list.clone(), &ModelContext::new(&ops_fast, &[], false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    let y_det = flat_model
        .predict(x_list, &ModelContext::new(&ops_det, &[], false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(
        compare_f32_slices(y_fast.as_slice().unwrap(), y_det.as_slice().unwrap(), tol)
            .unwrap()
            .passed
    );

    // 2. PairwiseBilinearOp gradcheck (input + all 5 params) & parity.
    let mut pb = pairwise_bilinear_layer(Some(4), Some(1), 5, 0.0).unwrap();
    let x_pb = Floats2d::from_vec(
        5,
        4,
        vec![
            0.2, -0.3, 0.4, -0.1, -0.2, 0.5, -0.4, 0.3, 0.1, 0.2, -0.3, 0.4, -0.5, 0.1, 0.2, -0.2,
            0.3, -0.1, 0.5, -0.4,
        ],
    )
    .unwrap();
    let lens = vec![3, 2];
    let pb_in = ThincValue::Pair(
        Box::new(ThincValue::Floats2d(x_pb.clone())),
        Box::new(ThincValue::Ints1d(Ints1d::from_vec(lens.clone()))),
    );
    pb.initialize(Some(&pb_in), None, &ctx_det, &mut Rng::seed_from_u64(101))
        .unwrap();
    let pb_wrapped = wrap_with_fixed_aux(pb.clone(), lens);
    let pb_rep = check_model_grads(
        &pb_wrapped,
        &ThincValue::Floats2d(x_pb),
        &ctx_det,
        true,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(pb_rep.max_input_abs_diff.is_some());
    assert_eq!(pb_rep.param_max_abs_diffs.len(), 5);

    let pb_fast = pb
        .predict(pb_in.clone(), &ModelContext::new(&ops_fast, &[], false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    let pb_det = pb
        .predict(pb_in, &ModelContext::new(&ops_det, &[], false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(
        compare_f32_slices(pb_fast.as_slice().unwrap(), pb_det.as_slice().unwrap(), tol)
            .unwrap()
            .passed
    );

    // 3. BilinearOp gradcheck (input + all 6 params) & parity.
    let mut bil = bilinear_layer(Some(4), Some(3), 5, 0.0).unwrap();
    let x_bil = Floats2d::from_vec(
        4,
        4,
        vec![
            0.3, -0.2, 0.1, 0.4, -0.1, 0.5, -0.3, 0.2, 0.2, 0.1, -0.4, 0.3, -0.3, 0.2, 0.4, -0.1,
        ],
    )
    .unwrap();
    let heads = vec![1, 1, 3, 1];
    let bil_in = ThincValue::Pair(
        Box::new(ThincValue::Floats2d(x_bil.clone())),
        Box::new(ThincValue::Ints1d(Ints1d::from_vec(heads.clone()))),
    );
    bil.initialize(Some(&bil_in), None, &ctx_det, &mut Rng::seed_from_u64(202))
        .unwrap();
    let bil_wrapped = wrap_with_fixed_aux(bil.clone(), heads);
    let bil_rep = check_model_grads(
        &bil_wrapped,
        &ThincValue::Floats2d(x_bil),
        &ctx_det,
        true,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(bil_rep.max_input_abs_diff.is_some());
    assert_eq!(bil_rep.param_max_abs_diffs.len(), 6);

    let bil_fast = bil
        .predict(bil_in.clone(), &ModelContext::new(&ops_fast, &[], false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    let bil_det = bil
        .predict(bil_in, &ModelContext::new(&ops_det, &[], false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(
        compare_f32_slices(
            bil_fast.as_slice().unwrap(),
            bil_det.as_slice().unwrap(),
            tol
        )
        .unwrap()
        .passed
    );

    // 4. Full registered architectures (SpanFinder.v1, PairwiseBilinear.v1, Bilinear.v1):
    //    registry resolution, initialization, finite-diff gradcheck, and CpuOps parity.
    let nlp = blank("en").unwrap();
    let d1 = make_dep_doc(
        &nlp,
        &["Alice", "sees", "Bob"],
        &[1, 1, 1],
        &["nsubj", "ROOT", "dobj"],
        &[true, false, false],
    );
    let d2 = make_dep_doc(
        &nlp,
        &["Cats", "sleep"],
        &[1, 1],
        &["nsubj", "ROOT"],
        &[true, false],
    );
    let docs = vec![d1, d2];
    let ctx_docs_det = ModelContext::new(&ops_det, &docs, true);

    // 4a. SpanFinder.v1
    let mut sf_arch = resolve_arch_model(
        r#"
[model]
@architectures = "spacy-experimental.SpanFinder.v1"

[model.tok2vec]
@architectures = "spacy.Tok2Vec.v2"

[model.tok2vec.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 8
attrs = ["ORTH", "SHAPE"]
rows = [32, 16]
include_static_vectors = false

[model.tok2vec.encode]
@architectures = "spacy.MishWindowEncoder.v2"
width = 8
window_size = 1
depth = 1

[model.scorer]
@layers = "spacy.LinearLogistic.v1"
nO = 2
nI = 8
"#,
    );
    sf_arch
        .initialize(
            Some(&ThincValue::DocsInput),
            None,
            &ctx_docs_det,
            &mut Rng::seed_from_u64(303),
        )
        .unwrap();
    let sf_gc = check_model_grads(
        &sf_arch,
        &ThincValue::DocsInput,
        &ctx_docs_det,
        false,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(!sf_gc.param_max_abs_diffs.is_empty());

    let sf_fast = sf_arch
        .predict(
            ThincValue::DocsInput,
            &ModelContext::new(&ops_fast, &docs, false),
        )
        .unwrap()
        .into_floats2d()
        .unwrap();
    let sf_det = sf_arch
        .predict(
            ThincValue::DocsInput,
            &ModelContext::new(&ops_det, &docs, false),
        )
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(
        compare_f32_slices(sf_fast.as_slice().unwrap(), sf_det.as_slice().unwrap(), tol)
            .unwrap()
            .passed
    );

    // 4b. PairwiseBilinear.v1
    let mut pb_arch = resolve_arch_model(
        r#"
[model]
@architectures = "spacy-experimental.PairwiseBilinear.v1"
hidden_width = 6
nO = 1
dropout = 0.0

[model.tok2vec]
@architectures = "spacy.Tok2Vec.v2"

[model.tok2vec.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 8
attrs = ["ORTH", "SHAPE"]
rows = [32, 16]
include_static_vectors = false

[model.tok2vec.encode]
@architectures = "spacy.MishWindowEncoder.v2"
width = 8
window_size = 1
depth = 1
"#,
    );
    let pb_arch_in = ThincValue::Pair(
        Box::new(ThincValue::DocsInput),
        Box::new(ThincValue::Ints1d(Ints1d::from_vec(vec![3, 2]))),
    );
    pb_arch
        .initialize(
            Some(&pb_arch_in),
            None,
            &ctx_docs_det,
            &mut Rng::seed_from_u64(404),
        )
        .unwrap();
    let pb_arch_gc = check_model_grads(
        &pb_arch,
        &pb_arch_in,
        &ctx_docs_det,
        false,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(!pb_arch_gc.param_max_abs_diffs.is_empty());

    let pba_fast = pb_arch
        .predict(
            pb_arch_in.clone(),
            &ModelContext::new(&ops_fast, &docs, false),
        )
        .unwrap()
        .into_floats2d()
        .unwrap();
    let pba_det = pb_arch
        .predict(pb_arch_in, &ModelContext::new(&ops_det, &docs, false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(
        compare_f32_slices(
            pba_fast.as_slice().unwrap(),
            pba_det.as_slice().unwrap(),
            tol
        )
        .unwrap()
        .passed
    );

    // 4c. Bilinear.v1
    let mut bil_arch = resolve_arch_model(
        r#"
[model]
@architectures = "spacy-experimental.Bilinear.v1"
hidden_width = 6
nO = 3
dropout = 0.0

[model.tok2vec]
@architectures = "spacy.Tok2Vec.v2"

[model.tok2vec.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 8
attrs = ["ORTH", "SHAPE"]
rows = [32, 16]
include_static_vectors = false

[model.tok2vec.encode]
@architectures = "spacy.MishWindowEncoder.v2"
width = 8
window_size = 1
depth = 1
"#,
    );
    let bil_arch_in = ThincValue::Pair(
        Box::new(ThincValue::DocsInput),
        Box::new(ThincValue::Ints1d(Ints1d::from_vec(vec![1, 1, 1, 4, 4]))),
    );
    bil_arch
        .initialize(
            Some(&bil_arch_in),
            None,
            &ctx_docs_det,
            &mut Rng::seed_from_u64(505),
        )
        .unwrap();
    let bil_arch_gc = check_model_grads(
        &bil_arch,
        &bil_arch_in,
        &ctx_docs_det,
        false,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();
    assert!(!bil_arch_gc.param_max_abs_diffs.is_empty());

    let bila_fast = bil_arch
        .predict(
            bil_arch_in.clone(),
            &ModelContext::new(&ops_fast, &docs, false),
        )
        .unwrap()
        .into_floats2d()
        .unwrap();
    let bila_det = bil_arch
        .predict(bil_arch_in, &ModelContext::new(&ops_det, &docs, false))
        .unwrap()
        .into_floats2d()
        .unwrap();
    assert!(
        compare_f32_slices(
            bila_fast.as_slice().unwrap(),
            bila_det.as_slice().unwrap(),
            tol
        )
        .unwrap()
        .passed
    );

    // 5. Chu-Liu-Edmonds MST decoder integration checks.
    // 0-token & 1-token boundaries.
    assert!(
        mst_decode(&Floats2d::zeros(0, 0).unwrap())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        mst_decode(&Floats2d::from_vec(1, 1, vec![0.42]).unwrap()).unwrap(),
        vec![0]
    );
    // Tie-breaking determinism: strict `>` prefers smaller head index (including virtual root 0).
    let tied = Floats2d::from_vec(3, 3, vec![1.0; 9]).unwrap();
    let tied_heads = mst_decode(&tied).unwrap();
    assert_eq!(tied_heads, vec![0, 1, 2]);
    assert_eq!(tied_heads, mst_decode(&tied).unwrap());
    let nonroot_tied = Floats2d::from_vec(
        3,
        3,
        vec![
            2.0, 0.0, 0.0, // token 0 is root
            1.0, 0.0, 1.0, // token 1 ties between head 0 and head 2 -> picks 0
            1.0, 1.0, 0.0, // token 2 ties between head 0 and head 1 -> picks 0
        ],
    )
    .unwrap();
    assert_eq!(mst_decode(&nonroot_tied).unwrap(), vec![0, 0, 0]);
    // Non-projective tree: root=1, 0->3, 2->0, 3->1.
    let nonproj = Floats2d::from_vec(
        4,
        4,
        vec![
            0.1, 0.2, 0.1, 5.0, 0.1, 6.0, 0.1, 0.1, 5.0, 0.1, 0.1, 0.1, 0.1, 5.0, 0.1, 0.1,
        ],
    )
    .unwrap();
    assert_eq!(mst_decode(&nonproj).unwrap(), vec![3, 1, 0, 1]);
    // Cycle contraction and expansion.
    let cyclic = Floats2d::from_vec(
        4,
        4,
        vec![
            0.5, 0.1, 0.1, 0.1, 0.2, 0.0, 4.0, 0.1, 0.2, 0.1, 0.0, 4.0, 0.9, 4.0, 0.1, 0.0,
        ],
    )
    .unwrap();
    let cyc_tree = chu_liu_edmonds(&cyclic, 0).unwrap();
    assert_eq!(cyc_tree[0], None);
    for v in 1..4 {
        let mut cur = v;
        let mut steps = 0;
        while let Some(p) = cyc_tree[cur] {
            cur = p;
            steps += 1;
            assert!(steps <= 4, "MST output must be acyclic");
        }
        assert_eq!(cur, 0);
    }
    // Reject non-square, OOB root, NaN, +Inf, -Inf with SpacyError::Tensor.
    assert!(matches!(
        mst_decode(&Floats2d::zeros(2, 3).unwrap()),
        Err(SpacyError::Tensor(_))
    ));
    assert!(matches!(
        chu_liu_edmonds(&Floats2d::zeros(2, 2).unwrap(), 2),
        Err(SpacyError::Tensor(_))
    ));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let m = Floats2d::from_vec(2, 2, vec![1.0, bad, 0.0, 1.0]).unwrap();
        assert!(matches!(mst_decode(&m), Err(SpacyError::Tensor(_))));
    }
}

// =========================================================================
// Axis 2a: Character tokenizers convergence, roundtrip, threads, errors
// =========================================================================

#[test]
fn axis2_char_tokenizers_convergence_roundtrip_threads_and_errors() {
    let mut nlp = blank("en").unwrap();
    let pretok = CharPretokenizer::new(Arc::clone(nlp.vocab()));
    nlp.set_doc_tokenizer(Box::new(CharPretokenizer::new(Arc::clone(nlp.vocab()))));
    assert!(!nlp.tokenizer().is_serializable());
    assert!(matches!(
        nlp.tokenizer().explain("hi"),
        Err(SpacyError::InvalidInput(_))
    ));

    // Lossless Unicode scalar splitting + empty input.
    let empty_doc = nlp.make_doc("").unwrap();
    assert_eq!(empty_doc.len(), 0);
    assert_eq!(empty_doc.text(), "");
    let uni_text = "ab 가나!";
    let uni_doc = nlp.make_doc(uni_text).unwrap();
    assert_eq!(uni_doc.len(), uni_text.chars().count());
    assert_eq!(uni_doc.text(), uni_text);

    let pairs: &[(&str, &[&str], &[bool])] = &[
        ("cat sat", &["cat", "sat"], &[true, false]),
        ("dog ran", &["dog", "ran"], &[true, false]),
        ("cat ran", &["cat", "ran"], &[true, false]),
        ("dog sat", &["dog", "sat"], &[true, false]),
    ];

    // --- CharTaggerTokenizer ---
    let make_tag_tok = || {
        let t2v = build_hash_embed_cnn_tok2vec(24, 2, 128, 2, 2, false, false).unwrap();
        let model = build_tagger_model(t2v, None, false).unwrap();
        CharTaggerTokenizer::new(
            Arc::clone(nlp.vocab()),
            model,
            "char_tagger_tokenizer",
            true,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()))
    };

    let mut tag_tok = make_tag_tok();
    let examples = make_char_examples(&nlp, &pretok, pairs);
    <CharTaggerTokenizer as TrainableComponent>::initialize(&mut tag_tok, &examples, None, 11)
        .unwrap();

    let scorer_ts = make_tokenizer_senter_scorer();
    let mut before_eval = make_char_examples(&nlp, &pretok, pairs);
    for ex in &mut before_eval {
        tag_tok.call(&mut ex.predicted).unwrap();
    }
    let before_f = scorer_ts
        .score(&before_eval)
        .unwrap()
        .get("token_f")
        .and_then(ScoreValue::as_f64)
        .unwrap_or(0.0);

    let mut opt = make_adam(0.02);
    let mut first_loss = 0.0;
    let mut last_loss = 0.0;
    for step in 0..80 {
        let batch = make_char_examples(&nlp, &pretok, pairs);
        let mut losses = BTreeMap::new();
        tag_tok
            .update(&batch, 0.0, Some(&mut opt), Some(&mut losses))
            .unwrap();
        let l = losses["char_tagger_tokenizer"];
        if step == 0 {
            first_loss = l;
        }
        last_loss = l;
    }
    assert!(
        last_loss < first_loss,
        "CharTaggerTokenizer loss must decrease: {first_loss} -> {last_loss}"
    );

    let mut after_eval = make_char_examples(&nlp, &pretok, pairs);
    for ex in &mut after_eval {
        let orig = ex.predicted.text().to_string();
        tag_tok.call(&mut ex.predicted).unwrap();
        assert_eq!(ex.predicted.text(), orig);
        assert!(ex.predicted.iter().all(|t| t.tag() == 0));
    }
    let after_f = scorer_ts
        .score(&after_eval)
        .unwrap()
        .get("token_f")
        .and_then(ScoreValue::as_f64)
        .unwrap_or(0.0);
    assert!(
        after_f >= before_f && after_f > 0.8,
        "CharTaggerTokenizer token_f must improve: {before_f} -> {after_f}"
    );

    // Byte + disk roundtrip equivalence.
    let bytes = tag_tok.to_bytes(&[]).unwrap();
    let mut restored_bytes = make_tag_tok();
    restored_bytes.from_bytes(&bytes, &[]).unwrap();

    let dir = temp_dir("char_tagger_rt");
    tag_tok.to_disk(&dir, &[]).unwrap();
    let mut restored_disk = make_tag_tok();
    restored_disk.from_disk(&dir, &[]).unwrap();

    let sample = pretok.tokenize("cat sat").unwrap();
    let mut d_ref = sample.clone();
    let mut d_b = sample.clone();
    let mut d_d = sample.clone();
    tag_tok.call(&mut d_ref).unwrap();
    restored_bytes.call(&mut d_b).unwrap();
    restored_disk.call(&mut d_d).unwrap();
    let ref_words: Vec<String> = d_ref.iter().map(|t| t.text().to_string()).collect();
    assert_eq!(
        ref_words,
        d_b.iter().map(|t| t.text().to_string()).collect::<Vec<_>>()
    );
    assert_eq!(
        ref_words,
        d_d.iter().map(|t| t.text().to_string()).collect::<Vec<_>>()
    );

    // Multi-threaded `&self` determinism via `std::thread::scope`.
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let mut d = sample.clone();
                let r = &tag_tok;
                s.spawn(move || {
                    r.call(&mut d).unwrap();
                    (
                        d.text().to_string(),
                        d.iter().map(|t| t.text().to_string()).collect::<Vec<_>>(),
                    )
                })
            })
            .collect();
        for h in handles {
            let (txt, words) = h.join().unwrap();
            assert_eq!(txt, "cat sat");
            assert_eq!(words, ref_words);
        }
    });
    let _ = fs::remove_dir_all(&dir);

    // --- CharNerTokenizer ---
    let make_ner_tok = || {
        let t2v = build_hash_embed_cnn_tok2vec(24, 1, 128, 2, 2, false, false).unwrap();
        let model = build_tb_parser_model(t2v, "ner", false, 32, 2, true, None).unwrap();
        CharNerTokenizer::new(
            Arc::clone(nlp.vocab()),
            model,
            "char_ner_tokenizer",
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()))
    };

    let mut ner_tok = make_ner_tok();
    <CharNerTokenizer as TrainableComponent>::initialize(&mut ner_tok, &examples, None, 19)
        .unwrap();
    let mut ner_opt = make_adam(0.02);
    let mut ner_first = 0.0;
    let mut ner_last = 0.0;
    for step in 0..80 {
        let batch = make_char_examples(&nlp, &pretok, pairs);
        let mut losses = BTreeMap::new();
        ner_tok
            .update(&batch, 0.0, Some(&mut ner_opt), Some(&mut losses))
            .unwrap();
        let l = losses["char_ner_tokenizer"];
        if step == 0 {
            ner_first = l;
        }
        ner_last = l;
    }
    assert!(
        ner_last < ner_first,
        "CharNerTokenizer loss must decrease: {ner_first} -> {ner_last}"
    );
    let scorer_tok = make_tokenizer_scorer();
    let mut ner_eval = make_char_examples(&nlp, &pretok, pairs);
    for ex in &mut ner_eval {
        let orig = ex.predicted.text().to_string();
        ner_tok.call(&mut ex.predicted).unwrap();
        assert_eq!(ex.predicted.text(), orig);
        assert!(ex.predicted.ents().is_empty());
    }
    let ner_f = scorer_tok
        .score(&ner_eval)
        .unwrap()
        .get("token_f")
        .and_then(ScoreValue::as_f64)
        .unwrap_or(0.0);
    assert!(
        ner_f > 0.8,
        "CharNerTokenizer token_f expected >0.8, got {ner_f}"
    );

    let ner_bytes = ner_tok.to_bytes(&[]).unwrap();
    let mut ner_rt_b = make_ner_tok();
    ner_rt_b.from_bytes(&ner_bytes, &[]).unwrap();

    let ner_dir = temp_dir("char_ner_rt");
    ner_tok.to_disk(&ner_dir, &[]).unwrap();
    let mut ner_rt_d = make_ner_tok();
    ner_rt_d.from_disk(&ner_dir, &[]).unwrap();

    let mut n_ref = sample.clone();
    let mut n_b = sample.clone();
    let mut n_d = sample.clone();
    ner_tok.call(&mut n_ref).unwrap();
    ner_rt_b.call(&mut n_b).unwrap();
    ner_rt_d.call(&mut n_d).unwrap();
    let ner_ref_words: Vec<String> = n_ref.iter().map(|t| t.text().to_string()).collect();
    assert_eq!(
        ner_ref_words,
        n_b.iter().map(|t| t.text().to_string()).collect::<Vec<_>>()
    );
    assert_eq!(
        ner_ref_words,
        n_d.iter().map(|t| t.text().to_string()).collect::<Vec<_>>()
    );
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let mut d = sample.clone();
                let r = &ner_tok;
                s.spawn(move || {
                    r.call(&mut d).unwrap();
                    d.iter().map(|t| t.text().to_string()).collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), ner_ref_words);
        }
    });
    let _ = fs::remove_dir_all(&ner_dir);
}

// =========================================================================
// Axis 2b: SpanFinder, all 7 @misc suggesters + SpanCategorizer RT, 6 @scorers
// =========================================================================

#[test]
fn axis2_span_finder_suggesters_spancat_and_scorers() {
    let nlp = blank("en").unwrap();
    let hub = experimental_registry_hub().unwrap();

    // Error contracts on registry & config.
    let mut factories = experimental_factory_registry().unwrap();
    assert!(matches!(
        register_experimental_factories(&mut factories),
        Err(SpacyError::Registry { .. })
    ));
    let mut hub_dup = experimental_registry_hub().unwrap();
    assert!(matches!(
        register_experimental_registries(&mut hub_dup),
        Err(SpacyError::Registry { .. })
    ));
    let missing_key_cfg = Config::from_str(
        r#"
[s]
@misc = "spacy-experimental.span_finder_suggester.v1"
"#,
    )
    .unwrap();
    assert!(matches!(
        missing_key_cfg.resolve(&hub),
        Err(SpacyError::Config(_))
    ));
    let unknown_misc_cfg = Config::from_str(
        r#"
[s]
@misc = "spacy-experimental.no_such_suggester.v1"
"#,
    )
    .unwrap();
    assert!(matches!(
        unknown_misc_cfg.resolve(&hub),
        Err(SpacyError::Registry { .. })
    ));

    let make_sf = |min_len: usize, max_len: usize| {
        let t2v = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        let scorer = build_linear_logistic(Some(2), Some(16)).unwrap();
        let model = build_span_finder_model(t2v, scorer).unwrap();
        SpanFinder::new(
            Arc::clone(nlp.vocab()),
            model,
            "span_finder",
            0.3,
            DEFAULT_PREDICTED_KEY,
            DEFAULT_TRAINING_KEY,
            min_len,
            max_len,
            ConfigSection::new(),
        )
    };

    // Invalid SpanFinder bounds -> SpacyError::InvalidInput.
    assert!(matches!(make_sf(5, 2), Err(SpacyError::InvalidInput(_))));

    // SpanFinder convergence, threshold mutation, roundtrip, and multi-thread determinism.
    let mut sf = make_sf(1, 3)
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));
    sf.set_threshold(0.4).unwrap();
    assert!((sf.threshold() - 0.4).abs() < 1e-6);

    let make_sf_examples = || {
        vec![
            Example::new(
                nlp.make_doc("Alice likes green apples").unwrap(),
                make_span_doc(
                    &nlp,
                    &["Alice", "likes", "green", "apples"],
                    "sc",
                    &[(2, 4, "FOOD")],
                ),
            )
            .unwrap(),
            Example::new(
                nlp.make_doc("Bob eats red cherries").unwrap(),
                make_span_doc(
                    &nlp,
                    &["Bob", "eats", "red", "cherries"],
                    "sc",
                    &[(2, 4, "FOOD")],
                ),
            )
            .unwrap(),
        ]
    };
    let init_ex = make_sf_examples();
    <SpanFinder as TrainableComponent>::initialize(&mut sf, &init_ex, None, 13).unwrap();

    let sf_scorer = make_default_span_finder_scorer();
    let mut before_ex = make_sf_examples();
    for ex in &mut before_ex {
        sf.call(&mut ex.predicted).unwrap();
    }
    let before_f = sf_scorer
        .score(&before_ex)
        .unwrap()
        .get("span_finder_span_candidates_f")
        .and_then(ScoreValue::as_f64)
        .unwrap_or(0.0);

    let mut opt = make_adam(0.02);
    let mut first_loss = 0.0;
    let mut last_loss = 0.0;
    for step in 0..80 {
        let batch = make_sf_examples();
        let mut losses = BTreeMap::new();
        sf.update(&batch, 0.0, Some(&mut opt), Some(&mut losses))
            .unwrap();
        let l = losses["span_finder"];
        if step == 0 {
            first_loss = l;
        }
        last_loss = l;
    }
    assert!(
        last_loss < first_loss * 0.25,
        "SpanFinder loss must decrease: {first_loss} -> {last_loss}"
    );
    let mut after_ex = make_sf_examples();
    for ex in &mut after_ex {
        sf.call(&mut ex.predicted).unwrap();
    }
    let after_f = sf_scorer
        .score(&after_ex)
        .unwrap()
        .get("span_finder_span_candidates_f")
        .and_then(ScoreValue::as_f64)
        .unwrap_or(0.0);
    assert!(
        after_f >= before_f && after_f > 0.8,
        "SpanFinder F1 must improve: {before_f} -> {after_f}"
    );

    // Byte + disk roundtrip & thread determinism.
    let sf_bytes = sf.to_bytes(&[]).unwrap();
    let mut sf_b = make_sf(0, 0).unwrap();
    sf_b.from_bytes(&sf_bytes, &[]).unwrap();
    assert!((sf_b.threshold() - 0.4).abs() < 1e-6);

    let sf_dir = temp_dir("span_finder_rt");
    sf.to_disk(&sf_dir, &[]).unwrap();
    let mut sf_d = make_sf(0, 0).unwrap();
    sf_d.from_disk(&sf_dir, &[]).unwrap();

    let probe = nlp.make_doc("Alice likes green apples").unwrap();
    let mut d_ref = probe.clone();
    let mut d_b = probe.clone();
    let mut d_d = probe.clone();
    sf.call(&mut d_ref).unwrap();
    sf_b.call(&mut d_b).unwrap();
    sf_d.call(&mut d_d).unwrap();
    let ref_spans: Vec<(usize, usize)> = d_ref
        .span_group("span_candidates")
        .unwrap()
        .records()
        .iter()
        .map(|r| (r.start, r.end))
        .collect();
    let b_spans: Vec<(usize, usize)> = d_b
        .span_group("span_candidates")
        .unwrap()
        .records()
        .iter()
        .map(|r| (r.start, r.end))
        .collect();
    let d_spans: Vec<(usize, usize)> = d_d
        .span_group("span_candidates")
        .unwrap()
        .records()
        .iter()
        .map(|r| (r.start, r.end))
        .collect();
    assert_eq!(ref_spans, b_spans);
    assert_eq!(ref_spans, d_spans);

    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let mut d = probe.clone();
                let r = &sf;
                s.spawn(move || {
                    r.call(&mut d).unwrap();
                    d.span_group("span_candidates")
                        .unwrap()
                        .records()
                        .iter()
                        .map(|rec| (rec.start, rec.end))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), ref_spans);
        }
    });
    let _ = fs::remove_dir_all(&sf_dir);

    // Resolve and exercise all 7 @misc suggesters via RegistryHub.
    let mut parsed_doc = make_dep_doc(
        &nlp,
        &["The", "dog", "barked", ".", "The", "cat", "slept", "."],
        &[1, 2, 2, 2, 5, 6, 6, 6],
        &[
            "det", "nsubj", "ROOT", "punct", "det", "nsubj", "ROOT", "punct",
        ],
        &[true, false, false, false, true, false, false, false],
    );
    for (i, pos) in [
        Pos::Det,
        Pos::Noun,
        Pos::Verb,
        Pos::Punct,
        Pos::Det,
        Pos::Noun,
        Pos::Verb,
        Pos::Punct,
    ]
    .iter()
    .enumerate()
    {
        parsed_doc.token_mut(i).unwrap().set_pos(*pos);
    }
    let mut cand_group = SpanGroup::new("span_candidates");
    cand_group.push(SpanRecord::new(0, 2));
    cand_group.push(SpanRecord::new(4, 6));
    parsed_doc
        .set_span_group("span_candidates", cand_group)
        .unwrap();
    let mut sc_group = SpanGroup::new("sc");
    sc_group.push(SpanRecord::new(0, 2));
    sc_group.push(SpanRecord::new(4, 6));
    parsed_doc.set_span_group("sc", sc_group).unwrap();

    let all_suggester_cfgs = [
        r#"[s]
@misc = "spacy-experimental.span_finder_suggester.v1"
candidates_key = "span_candidates"
"#,
        r#"[s]
@misc = "spacy-experimental.subtree_suggester.v1"
"#,
        r#"[s]
@misc = "spacy-experimental.ngram_subtree_suggester.v1"
sizes = [1, 2]
"#,
        r#"[s]
@misc = "spacy-experimental.chunk_suggester.v1"
"#,
        r#"[s]
@misc = "spacy-experimental.ngram_chunk_suggester.v1"
sizes = [1, 2]
"#,
        r#"[s]
@misc = "spacy-experimental.sentence_suggester.v1"
"#,
        r#"[s]
@misc = "spacy-experimental.ngram_sentence_suggester.v1"
sizes = [1, 2]
"#,
    ];
    for raw in all_suggester_cfgs {
        let resolved = Config::from_str(raw).unwrap().resolve(&hub).unwrap();
        let sug = resolved.root().get_object_as::<SpanSuggester>("s").unwrap();
        let ragged = sug
            .suggest(std::slice::from_ref(&parsed_doc), "sc")
            .unwrap();
        assert!(
            ragged.data.nrows() > 0,
            "suggester produced 0 spans for:\n{raw}"
        );
    }

    // Error contracts E029 (chunk_suggester on unparsed doc) and E030 (sentence_suggester on unsentencized doc).
    let unannotated = nlp.make_doc("The dog ran.").unwrap();
    let chunk_sug = Config::from_str(
        r#"[s]
@misc = "spacy-experimental.chunk_suggester.v1"
"#,
    )
    .unwrap()
    .resolve(&hub)
    .unwrap()
    .root()
    .get_object_as::<SpanSuggester>("s")
    .unwrap()
    .clone();
    assert_eq!(
        chunk_sug
            .suggest(std::slice::from_ref(&unannotated), "sc")
            .unwrap_err()
            .code(),
        Some("E029")
    );
    let sent_sug = Config::from_str(
        r#"[s]
@misc = "spacy-experimental.sentence_suggester.v1"
"#,
    )
    .unwrap()
    .resolve(&hub)
    .unwrap()
    .root()
    .get_object_as::<SpanSuggester>("s")
    .unwrap()
    .clone();
    assert_eq!(
        sent_sug
            .suggest(std::slice::from_ref(&unannotated), "sc")
            .unwrap_err()
            .code(),
        Some("E030")
    );

    // SpanCategorizer with Registered experimental suggester: byte AND disk roundtrip preservation.
    let make_spancat = |sug: SpanSuggester| {
        let t2v = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        let reducer = build_mean_max_reducer(16).unwrap();
        let scorer = build_linear_logistic(None, Some(16)).unwrap();
        let model = build_spancat_model(t2v, reducer, scorer).unwrap();
        SpanCategorizer::new(
            Arc::clone(nlp.vocab()),
            model,
            sug,
            "spancat",
            "sc",
            0.0,
            None,
            true,
            false,
            ConfigSection::new(),
        )
        .unwrap()
    };

    let sf_sug = span_finder_suggester("span_candidates").unwrap();
    let mut sc = make_spancat(sf_sug.clone());
    sc.add_label("NP").unwrap();
    TrainablePipe::initialize(&mut sc, 7).unwrap();

    let sc_bytes = sc.to_bytes(&[]).unwrap();
    let mut sc_from_bytes = make_spancat(sf_sug.clone());
    sc_from_bytes.from_bytes(&sc_bytes, &[]).unwrap();

    let sc_dir = temp_dir("spancat_suggester_rt");
    sc.to_disk(&sc_dir, &[]).unwrap();
    let mut sc_from_disk = make_spancat(sf_sug);
    sc_from_disk.from_disk(&sc_dir, &[]).unwrap();
    sc_from_disk.sync_suggester_with_hub(&hub).unwrap();

    // Also verify non-matching suggester can be re-synced via sync_suggester_with_hub.
    let mut sc_resync = make_spancat(subtree_suggester());
    let _ = sc_resync.from_disk(&sc_dir, &[]);
    sc_resync.sync_suggester_with_hub(&hub).unwrap();

    let mut d_orig = parsed_doc.clone();
    let mut d_bytes = parsed_doc.clone();
    let mut d_disk = parsed_doc.clone();
    sc.call(&mut d_orig).unwrap();
    sc_from_bytes.call(&mut d_bytes).unwrap();
    sc_from_disk.call(&mut d_disk).unwrap();
    assert_eq!(
        d_orig.span_group("sc").unwrap().records(),
        d_bytes.span_group("sc").unwrap().records()
    );
    assert_eq!(
        d_orig.span_group("sc").unwrap().records(),
        d_disk.span_group("sc").unwrap().records()
    );
    let _ = fs::remove_dir_all(&sc_dir);

    // Resolve and invoke all 6 @scorers via RegistryHub.
    let perfect_ex = Example::new(parsed_doc.clone(), parsed_doc.clone()).unwrap();
    let scorer_cfgs = [
        (
            r#"[sc]
@scorers = "spacy-experimental.tokenizer_scorer.v1"
"#,
            "token_acc",
        ),
        (
            r#"[sc]
@scorers = "spacy-experimental.tokenizer_senter_scorer.v1"
"#,
            "sents_f",
        ),
        (
            r#"[sc]
@scorers = "spacy-experimental.span_finder_scorer.v1"
predicted_key = "span_candidates"
training_key = "sc"
"#,
            "span_finder_span_candidates_f",
        ),
        (
            r#"[sc]
@scorers = "spacy-experimental.biaffine_parser_scorer.v1"
"#,
            "dep_las",
        ),
        (
            r#"[sc]
@scorers = "spacy-experimental.arc_predicter_scorer.v1"
"#,
            "dep_uas",
        ),
        (
            r#"[sc]
@scorers = "spacy-experimental.arc_labeler_scorer.v1"
"#,
            "dep_las",
        ),
    ];
    for (raw, expected_key) in scorer_cfgs {
        let resolved = Config::from_str(raw).unwrap().resolve(&hub).unwrap();
        let scorer = resolved.root().get_object_as::<ScorerFn>("sc").unwrap();
        let scores = scorer.score(std::slice::from_ref(&perfect_ex)).unwrap();
        assert_eq!(
            scores.get(expected_key).and_then(ScoreValue::as_f64),
            Some(1.0),
            "scorer {expected_key} expected 1.0, got {scores:?}"
        );
    }
}

// =========================================================================
// Axis 2c: ArcPredicter + ArcLabeler convergence, roundtrip, threads, errors
// =========================================================================

#[test]
fn axis2_biaffine_parser_convergence_roundtrip_threads_and_errors() {
    let nlp = blank("en").unwrap();

    let make_pred = || {
        let t2v = build_hash_embed_cnn_tok2vec(24, 2, 64, 1, 2, false, false).unwrap();
        let model = build_pairwise_bilinear(t2v, Some(1), 24, 0.0).unwrap();
        ArcPredicter::new(
            Arc::clone(nlp.vocab()),
            model,
            "arc_predicter",
            false,
            ConfigSection::new(),
        )
        .with_ops(Arc::new(CpuOps::deterministic()))
    };
    let make_lab = || {
        let t2v = build_hash_embed_cnn_tok2vec(24, 2, 64, 1, 2, false, false).unwrap();
        let model = build_bilinear(t2v, None, 24, 0.0).unwrap();
        ArcLabeler::new(
            Arc::clone(nlp.vocab()),
            model,
            "arc_labeler",
            false,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()))
    };

    let mut pred = make_pred();
    let mut lab = make_lab();

    // Error contract E187 on empty label before init; E030 on unsentencized doc after init.
    let mut unset1 = nlp.make_doc("Alice sees Bob").unwrap();
    let mut unset2 = nlp.make_doc("Alice sees Bob").unwrap();
    assert_eq!(lab.add_label("").unwrap_err().code(), Some("E187"));

    let make_dep_examples = || {
        vec![
            Example::new(
                make_pred_sent_doc(&nlp, &["Alice", "sees", "Bob"], &[true, false, false]),
                make_dep_doc(
                    &nlp,
                    &["Alice", "sees", "Bob"],
                    &[1, 1, 1],
                    &["nsubj", "ROOT", "dobj"],
                    &[true, false, false],
                ),
            )
            .unwrap(),
            Example::new(
                make_pred_sent_doc(&nlp, &["Dogs", "chase", "cats"], &[true, false, false]),
                make_dep_doc(
                    &nlp,
                    &["Dogs", "chase", "cats"],
                    &[1, 1, 1],
                    &["nsubj", "ROOT", "dobj"],
                    &[true, false, false],
                ),
            )
            .unwrap(),
        ]
    };

    let init_ex = make_dep_examples();
    <ArcPredicter as TrainableComponent>::initialize(&mut pred, &init_ex, None, 29).unwrap();
    <ArcLabeler as TrainableComponent>::initialize(&mut lab, &init_ex, None, 31).unwrap();
    assert_eq!(pred.call(&mut unset1).unwrap_err().code(), Some("E030"));
    assert_eq!(lab.call(&mut unset2).unwrap_err().code(), Some("E030"));

    let mut opt_p = make_adam(0.01);
    let mut opt_l = make_adam(0.01);
    let mut p_first = 0.0;
    let mut p_last = 0.0;
    let mut l_first = 0.0;
    let mut l_last = 0.0;
    for step in 0..100 {
        let batch = make_dep_examples();
        let mut lp = BTreeMap::new();
        pred.update(&batch, 0.0, Some(&mut opt_p), Some(&mut lp))
            .unwrap();
        let mut ll = BTreeMap::new();
        lab.update(&batch, 0.0, Some(&mut opt_l), Some(&mut ll))
            .unwrap();
        if step == 0 {
            p_first = lp["arc_predicter"];
            l_first = ll["arc_labeler"];
        }
        p_last = lp["arc_predicter"];
        l_last = ll["arc_labeler"];
    }
    assert!(
        p_last < p_first && p_last < 0.05,
        "ArcPredicter did not converge: {p_first} -> {p_last}"
    );
    assert!(
        l_last < l_first && l_last < 0.05,
        "ArcLabeler did not converge: {l_first} -> {l_last}"
    );

    let mut eval_ex = make_dep_examples();
    for ex in &mut eval_ex {
        pred.call(&mut ex.predicted).unwrap();
        lab.call(&mut ex.predicted).unwrap();
    }
    let uas = make_arc_predicter_scorer()
        .score(&eval_ex)
        .unwrap()
        .get("dep_uas")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let las = make_arc_labeler_scorer()
        .score(&eval_ex)
        .unwrap()
        .get("dep_las")
        .and_then(ScoreValue::as_f64)
        .unwrap();
    let bi_scores = make_biaffine_parser_scorer().score(&eval_ex).unwrap();
    assert_eq!(uas, 1.0);
    assert_eq!(las, 1.0);
    assert_eq!(
        bi_scores.get("dep_uas").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    assert_eq!(
        bi_scores.get("dep_las").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    // Byte & disk roundtrip equivalence.
    let p_bytes = pred.to_bytes(&[]).unwrap();
    let l_bytes = lab.to_bytes(&[]).unwrap();
    let mut p_rt_b = make_pred();
    p_rt_b.from_bytes(&p_bytes, &[]).unwrap();
    let mut l_rt_b = make_lab();
    l_rt_b.from_bytes(&l_bytes, &[]).unwrap();

    let dir = temp_dir("biaffine_rt");
    let p_dir = dir.join("pred");
    let l_dir = dir.join("lab");
    pred.to_disk(&p_dir, &[]).unwrap();
    lab.to_disk(&l_dir, &[]).unwrap();
    let mut p_rt_d = make_pred();
    p_rt_d.from_disk(&p_dir, &[]).unwrap();
    let mut l_rt_d = make_lab();
    l_rt_d.from_disk(&l_dir, &[]).unwrap();

    let probe = make_pred_sent_doc(&nlp, &["Alice", "sees", "Bob"], &[true, false, false]);
    let extract_parse = |d: &Doc| -> Vec<(usize, String)> {
        d.iter()
            .map(|t| (t.head().i(), t.dep_().unwrap().to_string()))
            .collect()
    };
    let mut d_ref = probe.clone();
    let mut d_b = probe.clone();
    let mut d_d = probe.clone();
    pred.call(&mut d_ref).unwrap();
    lab.call(&mut d_ref).unwrap();
    p_rt_b.call(&mut d_b).unwrap();
    l_rt_b.call(&mut d_b).unwrap();
    p_rt_d.call(&mut d_d).unwrap();
    l_rt_d.call(&mut d_d).unwrap();

    let ref_parse = extract_parse(&d_ref);
    assert_eq!(ref_parse, extract_parse(&d_b));
    assert_eq!(ref_parse, extract_parse(&d_d));

    // Multi-threaded `&self` inference determinism.
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let mut d = probe.clone();
                let pr = &pred;
                let lr = &lab;
                s.spawn(move || {
                    pr.call(&mut d).unwrap();
                    lr.call(&mut d).unwrap();
                    d.iter()
                        .map(|t| (t.head().i(), t.dep_().unwrap().to_string()))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), ref_parse);
        }
    });
    let _ = fs::remove_dir_all(&dir);
}

// =========================================================================
// Axis 3a: E2E Biaffine config.cfg -> init_nlp -> train (EMA) -> load_from_disk
// =========================================================================

fn write_dep_corpus(path: &Path, nlp: &Language) {
    let samples: &[(&[&str], &[usize], &[&str])] = &[
        (
            &["Alice", "sees", "Bob", "."],
            &[1, 1, 1, 1],
            &["nsubj", "ROOT", "dobj", "punct"],
        ),
        (
            &["Dogs", "chase", "cats", "."],
            &[1, 1, 1, 1],
            &["nsubj", "ROOT", "dobj", "punct"],
        ),
        (
            &["Carol", "likes", "tea", "."],
            &[1, 1, 1, 1],
            &["nsubj", "ROOT", "dobj", "punct"],
        ),
        (
            &["Birds", "build", "nests", "."],
            &[1, 1, 1, 1],
            &["nsubj", "ROOT", "dobj", "punct"],
        ),
    ];
    let mut bin = DocBin::new();
    for &(words, heads, deps) in samples {
        let ss = [true, false, false, false];
        let doc = make_dep_doc(nlp, words, heads, deps, &ss);
        bin.add(&doc).unwrap();
    }
    bin.to_disk(path).unwrap();
}

#[test]
fn axis3_e2e_biaffine_init_train_ema_ops_and_load_from_disk() {
    let dir = temp_dir("e2e_biaffine");
    let train_path = dir.join("train.spacy");
    let dev_path = dir.join("dev.spacy");
    let out_dir = dir.join("out");

    let helper_nlp = blank("en").unwrap();
    write_dep_corpus(&train_path, &helper_nlp);
    write_dep_corpus(&dev_path, &helper_nlp);

    let cfg = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null
init_tok2vec = null

[system]
seed = 42
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["tok2vec", "sentencizer", "arc_predicter", "arc_labeler"]
disabled = []
batch_size = 4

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

[components.sentencizer]
factory = "sentencizer"

[components.arc_predicter]
factory = "experimental_arc_predicter"

[components.arc_predicter.model]
@architectures = "spacy-experimental.PairwiseBilinear.v1"
hidden_width = 12
nO = 1
dropout = 0.0

[components.arc_predicter.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = ${{components.tok2vec.model.width}}
upstream = "*"

[components.arc_labeler]
factory = "experimental_arc_labeler"

[components.arc_labeler.model]
@architectures = "spacy-experimental.Bilinear.v1"
hidden_width = 12
dropout = 0.0

[components.arc_labeler.model.tok2vec]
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
max_epochs = 20
max_steps = 0
eval_frequency = 5
frozen_components = []
annotating_components = ["sentencizer"]
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
dep_uas = 0.5
dep_las = 0.5

[training.logger]
@loggers = "spacy.ConsoleLogger.v2"
progress_bar = false
console_output = false
output_file = null

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 4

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
before_init = null
after_init = null

[initialize.components]

[initialize.tokenizer]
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

    // Verify Tok2VecListener wiring for both experimental pipes.
    let t2v = nlp
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v.listener_count(), 2);

    // Verify set_pipeline_ops_with injects Ops into tok2vec + both satellite neural pipes.
    let injected_count =
        set_pipeline_ops_with(&mut nlp, Arc::new(CpuOps::deterministic()), |pipe, ops| {
            dispatch.set_pipe_ops(pipe, ops)
        });
    assert_eq!(
        injected_count, 3,
        "tok2vec + arc_predicter + arc_labeler must all receive Ops"
    );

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
    assert!(summary.steps_completed >= 20);
    assert!(summary.best_score.unwrap_or(0.0) > 0.5);
    let best_dir = summary.best_model_path.as_ref().unwrap();
    assert!(best_dir.exists());

    // Save raw trained nlp and compare against load_from_disk for exact inference parity.
    let raw_save = dir.join("raw_trained");
    nlp.to_disk(&raw_save, &[]).unwrap();
    let reloaded_raw = load_from_disk(&raw_save).unwrap();
    let reloaded_best = load_from_disk(best_dir).unwrap();

    let t2v_best = reloaded_best
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v_best.listener_count(), 2);

    let extract = |model: &Language, text: &str| -> Vec<(usize, String)> {
        model
            .call(text)
            .unwrap()
            .iter()
            .map(|t| (t.head().i(), t.dep_().unwrap().to_string()))
            .collect()
    };
    assert_eq!(
        extract(&nlp, "Alice sees Bob."),
        extract(&reloaded_raw, "Alice sees Bob.")
    );
    assert_eq!(
        extract(&reloaded_best, "Alice sees Bob."),
        vec![
            (1, "nsubj".to_string()),
            (1, "ROOT".to_string()),
            (1, "dobj".to_string()),
            (1, "punct".to_string()),
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

// =========================================================================
// Axis 3b: E2E SpanFinder -> SpanCategorizer AND CharPretokenizer + Char*
// =========================================================================

fn write_span_corpus(path: &Path, nlp: &Language) {
    type SpanSample<'a> = (&'a [&'a str], &'a [(usize, usize, &'a str)]);
    let samples: &[SpanSample<'_>] = &[
        (&["Alice", "likes", "green", "apples"], &[(2, 4, "FOOD")]),
        (&["Bob", "eats", "red", "cherries"], &[(2, 4, "FOOD")]),
        (&["Carol", "buys", "fresh", "peaches"], &[(2, 4, "FOOD")]),
        (&["Dave", "wants", "sweet", "plums"], &[(2, 4, "FOOD")]),
    ];
    let mut bin = DocBin::new();
    for &(words, spans) in samples {
        let mut doc = make_span_doc(nlp, words, "sc", spans);
        let mut cand_group = SpanGroup::new("span_candidates");
        for &(s, e, _) in spans {
            cand_group.push(SpanRecord::new(s, e));
        }
        doc.set_span_group("span_candidates", cand_group).unwrap();
        bin.add(&doc).unwrap();
    }
    bin.to_disk(path).unwrap();
}

fn write_char_corpus(path: &Path, nlp: &Language) {
    let samples: &[(&[&str], &[bool])] = &[
        (&["cat", "sat"], &[true, false]),
        (&["dog", "ran"], &[true, false]),
        (&["cat", "ran"], &[true, false]),
        (&["dog", "sat"], &[true, false]),
    ];
    let mut bin = DocBin::new();
    for &(words, ss) in samples {
        let spaces: Vec<bool> = (0..words.len()).map(|i| i + 1 < words.len()).collect();
        let mut doc = Doc::from_words(Arc::clone(nlp.vocab()), words, Some(&spaces)).unwrap();
        for (i, &s) in ss.iter().enumerate() {
            doc.token_mut(i).unwrap().set_sent_start(Some(s)).unwrap();
        }
        bin.add(&doc).unwrap();
    }
    bin.to_disk(path).unwrap();
}

#[test]
fn axis3_e2e_span_finder_spancat_and_char_tokenizers_config_train_reload() {
    let factories = experimental_factory_registry().unwrap();
    let hub = experimental_registry_hub().unwrap();
    let dispatch = experimental_dispatch_registry();
    let helper = blank("en").unwrap();

    // --- Pipeline A: tok2vec -> experimental_span_finder -> spancat (span_finder_suggester.v1) ---
    let dir_a = temp_dir("e2e_sf_spancat");
    let train_a = dir_a.join("train.spacy");
    let dev_a = dir_a.join("dev.spacy");
    let out_a = dir_a.join("out");
    write_span_corpus(&train_a, &helper);
    write_span_corpus(&dev_a, &helper);

    let cfg_a = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null
init_tok2vec = null

[system]
seed = 11
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["tok2vec", "span_finder", "spancat"]
disabled = []
batch_size = 4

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

[components.span_finder]
factory = "experimental_span_finder"
threshold = 0.4
predicted_key = "span_candidates"
training_key = "sc"

[components.span_finder.model]
@architectures = "spacy-experimental.SpanFinder.v1"

[components.span_finder.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = ${{components.tok2vec.model.width}}
upstream = "*"

[components.span_finder.model.scorer]
@layers = "spacy.LinearLogistic.v1"
nO = 2
nI = ${{components.tok2vec.model.width}}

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
width = ${{components.tok2vec.model.width}}
upstream = "*"

[components.spancat.model.reducer]
@layers = "spacy.mean_max_reducer.v1"
hidden_size = 16

[components.spancat.model.scorer]
@layers = "spacy.LinearLogistic.v1"
nO = null
nI = 16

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
max_epochs = 8
max_steps = 0
eval_frequency = 4
frozen_components = []
annotating_components = ["span_finder"]
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
span_finder_span_candidates_f = 0.5
spans_sc_f = 0.5

[training.logger]
@loggers = "spacy.ConsoleLogger.v2"
progress_bar = false
console_output = false
output_file = null

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 4

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.03
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
L2 = 0.0
L2_is_weight_decay = true
grad_clip = 1.0
use_averages = false

[initialize]
vectors = ${{paths.vectors}}
init_tok2vec = ${{paths.init_tok2vec}}
vocab_data = null
lookups = null
before_init = null
after_init = null

[initialize.components]

[initialize.tokenizer]
"#,
        train = train_a.display(),
        dev = dev_a.display(),
    ))
    .unwrap();

    let mut nlp_a = init_nlp_with_options(
        &cfg_a,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();
    let t2v_a = nlp_a
        .get_pipe("tok2vec")
        .unwrap()
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .unwrap();
    assert_eq!(t2v_a.listener_count(), 2);

    let sum_a = train_with_options(
        &mut nlp_a,
        Some(&out_a),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert!(sum_a.steps_completed >= 8);
    let last_a = sum_a.last_model_path.as_ref().unwrap();
    let reloaded_a = load_from_disk(last_a).unwrap();

    let doc_orig = nlp_a.call("Alice likes green apples").unwrap();
    let doc_reloaded = reloaded_a.call("Alice likes green apples").unwrap();
    let span_tuples = |d: &Doc, key: &str| -> Vec<(usize, usize, u64)> {
        d.span_group(key)
            .map(|g| {
                g.records()
                    .iter()
                    .map(|r| (r.start, r.end, r.label))
                    .collect()
            })
            .unwrap_or_default()
    };
    assert_eq!(
        span_tuples(&doc_orig, "span_candidates"),
        span_tuples(&doc_reloaded, "span_candidates")
    );
    assert_eq!(
        span_tuples(&doc_orig, "sc"),
        span_tuples(&doc_reloaded, "sc")
    );
    let _ = fs::remove_dir_all(&dir_a);

    // --- Pipeline B: char_pretokenizer.v1 + experimental_char_tagger_tokenizer ---
    let dir_b = temp_dir("e2e_char_tagger");
    let train_b = dir_b.join("train.spacy");
    let dev_b = dir_b.join("dev.spacy");
    let out_b = dir_b.join("out");
    write_char_corpus(&train_b, &helper);
    write_char_corpus(&dev_b, &helper);

    let cfg_b = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null
init_tok2vec = null

[system]
seed = 22
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["char_tagger_tokenizer"]
disabled = []
batch_size = 4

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
max_epochs = 8
max_steps = 0
eval_frequency = 4
frozen_components = []
annotating_components = []
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
token_f = 1.0

[training.logger]
@loggers = "spacy.ConsoleLogger.v2"
progress_bar = false
console_output = false
output_file = null

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 4

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.04
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
L2 = 0.0
L2_is_weight_decay = true
grad_clip = 1.0
use_averages = false

[initialize]
vectors = ${{paths.vectors}}
init_tok2vec = ${{paths.init_tok2vec}}
vocab_data = null
lookups = null
before_init = null
after_init = null

[initialize.components]

[initialize.tokenizer]
"#,
        train = train_b.display(),
        dev = dev_b.display(),
    ))
    .unwrap();

    let mut nlp_b = init_nlp_with_options(
        &cfg_b,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();
    assert!(!nlp_b.tokenizer().is_serializable());
    let sum_b = train_with_options(
        &mut nlp_b,
        Some(&out_b),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert!(sum_b.steps_completed >= 8);
    let reloaded_b = load_from_disk(sum_b.last_model_path.as_ref().unwrap()).unwrap();
    let out_b_orig = nlp_b.call("cat sat").unwrap();
    let out_b_re = reloaded_b.call("cat sat").unwrap();
    assert_eq!(out_b_orig.text(), "cat sat");
    assert_eq!(
        out_b_orig.iter().map(|t| t.text()).collect::<Vec<_>>(),
        out_b_re.iter().map(|t| t.text()).collect::<Vec<_>>()
    );
    let _ = fs::remove_dir_all(&dir_b);

    // --- Pipeline C: char_pretokenizer.v1 + experimental_char_ner_tokenizer ---
    let dir_c = temp_dir("e2e_char_ner");
    let train_c = dir_c.join("train.spacy");
    let dev_c = dir_c.join("dev.spacy");
    let out_c = dir_c.join("out");
    write_char_corpus(&train_c, &helper);
    write_char_corpus(&dev_c, &helper);

    let cfg_c = Config::from_str(&format!(
        r#"
[paths]
train = "{train}"
dev = "{dev}"
vectors = null
init_tok2vec = null

[system]
seed = 33
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["char_ner_tokenizer"]
disabled = []
batch_size = 4

[nlp.tokenizer]
@tokenizers = "spacy-experimental.char_pretokenizer.v1"

[components]

[components.char_ner_tokenizer]
factory = "experimental_char_ner_tokenizer"

[components.char_ner_tokenizer.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true

[components.char_ner_tokenizer.model.tok2vec]
@architectures = "spacy.HashEmbedCNN.v2"
width = 16
depth = 1
embed_size = 64
window_size = 2
maxout_pieces = 2
subword_features = false
pretrained_vectors = false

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
max_epochs = 8
max_steps = 0
eval_frequency = 4
frozen_components = []
annotating_components = []
train_corpus = "corpora.train"
dev_corpus = "corpora.dev"
before_to_disk = null
before_update = null

[training.score_weights]
token_f = 1.0

[training.logger]
@loggers = "spacy.ConsoleLogger.v2"
progress_bar = false
console_output = false
output_file = null

[training.batcher]
@batchers = "spacy.batch_by_sequence.v1"
size = 4

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.04
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
L2 = 0.0
L2_is_weight_decay = true
grad_clip = 1.0
use_averages = false

[initialize]
vectors = ${{paths.vectors}}
init_tok2vec = ${{paths.init_tok2vec}}
vocab_data = null
lookups = null
before_init = null
after_init = null

[initialize.components]

[initialize.tokenizer]
"#,
        train = train_c.display(),
        dev = dev_c.display(),
    ))
    .unwrap();

    // Verify from_config also builds the pipeline cleanly before init_nlp_with_options.
    let assembled_c = from_config(&cfg_c).unwrap();
    assert!(!assembled_c.tokenizer().is_serializable());

    let mut nlp_c = init_nlp_with_options(
        &cfg_c,
        InitNlpOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..InitNlpOptions::default()
        },
    )
    .unwrap();
    let sum_c = train_with_options(
        &mut nlp_c,
        Some(&out_c),
        TrainOptions {
            ops: Some(Arc::new(CpuOps::deterministic())),
            registry_hub: Some(&hub),
            dispatch_registry: Some(&dispatch),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert!(sum_c.steps_completed >= 8);
    let reloaded_c = load_from_disk(sum_c.last_model_path.as_ref().unwrap()).unwrap();
    let out_c_orig = nlp_c.call("dog ran").unwrap();
    let out_c_re = reloaded_c.call("dog ran").unwrap();
    assert_eq!(out_c_orig.text(), "dog ran");
    assert!(out_c_re.ents().is_empty());
    assert_eq!(
        out_c_orig.iter().map(|t| t.text()).collect::<Vec<_>>(),
        out_c_re.iter().map(|t| t.text()).collect::<Vec<_>>()
    );
    let _ = fs::remove_dir_all(&dir_c);
}
