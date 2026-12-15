//! Two-axis offline integration test suite for `spacy-transformers` (`sat-transformers-1`, `DQ-293`).
//!
//! - **Axis 1 (Backend, Numerics, Backpropagation, Parity)**: tensor conversions, lock-free
//!   `TrfEvalParams` vs mutable `TrfVarStore`, deterministic `safetensors` I/O, external VJP
//!   backpropagation vs central finite differences, `GradAccumulator` + peak-normalized L2
//!   clipping + `TrfAdamW` + `FloatSchedule` convergence, and `PoolingKind` / `ScalarWeight` /
//!   `trfs2arrays` / `strip_bos_eos` / `with_non_ws_tokens` gradcheck + `CpuOps` parity.
//! - **Axis 2 (Tokenization, Span Getters, Alignment, Extensions, Serialization, Concurrency)**:
//!   WordPiece / Byte-BPE / Unigram / synthetic SentencePiece `.model` protobuf loaders and
//!   disk/bytes roundtrips, `TruncationPolicy` and `truncate_oversize_splits`, `SpanGetter`
//!   variants + dual-namespace `RegistryHub`, `spacy-alignments`-backed multilingual & overlapping
//!   strided alignment + `split_by_doc` / `unsplit_by_doc`, `Doc._.trf_data` + `TrfDocExt` +
//!   `DocBin` roundtrip, and `std::thread::scope` lock-free `&self` determinism.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::serialize::{DEFAULT_DOCBIN_ATTRS, DocBin};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::SpacyError;
use spacy_infra::registry::RegistryHub;
use spacy_ml::thinc::gradcheck::{DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads};
use spacy_ml::thinc::model::{Model, ModelContext, ThincValue};
use spacy_tensor::{
    CpuOps, FloatTolerance, Floats1d, Floats2d, Floats3d, Ints1d, Ints2d, NdArray, Ragged,
    compare_f32_slices,
};
use spacy_training::schedule::{FloatSchedule, WarmupLinearSchedule};
use spacy_transformers::{
    DEFAULT_TRF_DATA_ATTR, DOC_SPANS_FACTORY, DocTransformerOutput, FullTransformerBatch,
    GradAccumulator, PoolingKind, SCALAR_WEIGHT_FACTORY, SENT_SPANS_FACTORY, STRIDED_SPANS_FACTORY,
    ScalarWeight, SentencePieceAdapter, SpanGetter, SubwordTokenizer, TransformerData,
    TransformerModelOutput, TrfAdamW, TrfAdamWConfig, TrfDevice, TrfDocExt, TrfEvalParams,
    TrfGradMap, TrfVarStore, TruncationPolicy, WordpieceBatch, apply_alignment,
    build_pooling_model, build_scalar_weight_model, clip_grad_norm_l2, ensure_trf_extensions,
    floats1d_to_tensor, floats2d_to_tensor, floats3d_to_tensor, get_alignment,
    get_alignment_from_strings, get_alignment_via_offset_mapping, ints2d_to_tensor,
    ints2d_to_u32_tensor, linear_forward, register_transformers_registries,
    register_trf_extensions, resolve_registered_span_getter, split_by_doc, strip_bos_eos_backward,
    strip_bos_eos_forward, tanh_forward, tensor_to_floats1d, tensor_to_floats2d,
    tensor_to_floats3d, tensor_to_ints2d, trfs2arrays, truncate_oversize_splits, unsplit_by_doc,
    vjp_backward_2d, vjp_backward_3d, with_non_ws_tokens_backward, with_non_ws_tokens_forward,
};

// DD:DQ-293 — Two-axis offline integration test suite without network or large model downloads.

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("spacy_trf_it_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_doc(vocab: &Arc<Vocab>, words: &[&str], spaces: Option<&[bool]>) -> Doc {
    Doc::from_words(Arc::clone(vocab), words, spaces).unwrap()
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn build_synthetic_sp_model_proto(pieces: &[(&str, f32, u32)], byte_fallback: bool) -> Vec<u8> {
    let mut model = Vec::new();
    for &(piece, score, ptype) in pieces {
        let mut msg = Vec::new();
        encode_varint((1 << 3) | 2, &mut msg);
        encode_varint(piece.len() as u64, &mut msg);
        msg.extend_from_slice(piece.as_bytes());
        encode_varint((2 << 3) | 5, &mut msg);
        msg.extend_from_slice(&score.to_le_bytes());
        encode_varint(3 << 3, &mut msg);
        encode_varint(u64::from(ptype), &mut msg);

        encode_varint((1 << 3) | 2, &mut model);
        encode_varint(msg.len() as u64, &mut model);
        model.extend_from_slice(&msg);
    }

    let mut trainer = Vec::new();
    for (fno, val) in [(40u64, 0u64), (41, 1), (42, 2), (43, 3)] {
        encode_varint(fno << 3, &mut trainer);
        encode_varint(val, &mut trainer);
    }
    if byte_fallback {
        encode_varint(35 << 3, &mut trainer);
        encode_varint(1, &mut trainer);
    }
    encode_varint((2 << 3) | 2, &mut model);
    encode_varint(trainer.len() as u64, &mut model);
    model.extend_from_slice(&trainer);
    model
}

fn assert_allclose(actual: &[f32], expected: &[f32], tol: FloatTolerance, label: &str) {
    let report = compare_f32_slices(actual, expected, tol).unwrap();
    assert!(
        report.passed,
        "{label} parity failed: max_abs={}, max_rel={}, mismatches={}",
        report.max_abs_diff, report.max_rel_diff, report.mismatch_count
    );
}

// ===========================================================================
// AXIS 1: Backend, Numerics, Backpropagation, and Parity
// ===========================================================================

#[test]
fn axis1_tensor_conversions_varstore_eval_params_and_safetensors_determinism() {
    let dev = TrfDevice::cpu();

    // Floats1d / Floats2d / Floats3d / Ints2d roundtrips
    let f1 = Floats1d::from_vec(vec![0.25, -1.5, 2.75]);
    let f2 = Floats2d::from_vec(2, 3, vec![1.0, -2.0, 3.0, 4.0, -5.0, 6.0]).unwrap();
    let f3 = Floats3d::from_vec(2, 2, 2, vec![0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4]).unwrap();
    let i2 = Ints2d::from_vec(2, 3, vec![0, 5, 12, 3, 7, 1]).unwrap();

    let t1 = floats1d_to_tensor(&f1, dev).unwrap();
    let t2 = floats2d_to_tensor(&f2, dev).unwrap();
    let t3 = floats3d_to_tensor(&f3, dev).unwrap();
    let ti2 = ints2d_to_tensor(&i2, dev).unwrap();
    let tu2 = ints2d_to_u32_tensor(&i2, dev).unwrap();

    assert_eq!(tensor_to_floats1d(&t1).unwrap(), f1);
    assert_eq!(tensor_to_floats2d(&t2).unwrap(), f2);
    assert_eq!(tensor_to_floats3d(&t3).unwrap(), f3);
    assert_eq!(tensor_to_ints2d(&ti2).unwrap(), i2);
    assert_eq!(tu2.shape(), vec![2, 3]);

    // Rank/shape mismatches, negative u32 index, NaN/Inf rejected with SpacyError::Tensor
    assert!(matches!(
        tensor_to_floats2d(&t1),
        Err(SpacyError::Tensor(_))
    ));
    assert!(matches!(
        tensor_to_floats3d(&t2),
        Err(SpacyError::Tensor(_))
    ));
    assert!(matches!(
        tensor_to_floats1d(&t3),
        Err(SpacyError::Tensor(_))
    ));

    let neg = Ints2d::from_vec(1, 2, vec![1, -3]).unwrap();
    assert!(matches!(
        ints2d_to_u32_tensor(&neg, dev),
        Err(SpacyError::Tensor(_))
    ));
    let nan2 = Floats2d::from_vec(1, 2, vec![f32::NAN, 0.0]).unwrap();
    assert!(matches!(
        floats2d_to_tensor(&nan2, dev),
        Err(SpacyError::Tensor(_))
    ));
    let inf3 = Floats3d::from_vec(1, 1, 2, vec![1.0, f32::NEG_INFINITY]).unwrap();
    assert!(matches!(
        floats3d_to_tensor(&inf3, dev),
        Err(SpacyError::Tensor(_))
    ));

    // TrfVarStore <-> lock-free TrfEvalParams snapshot isolation + safetensors determinism
    let store = TrfVarStore::new(dev);
    store.insert_floats2d("encoder.w", &f2).unwrap();
    store.insert_floats1d("encoder.b", &f1).unwrap();

    let eval_snapshot = store.eval_view().unwrap();
    assert_eq!(eval_snapshot.len(), 2);
    assert_eq!(
        tensor_to_floats2d(eval_snapshot.get("encoder.w").unwrap()).unwrap(),
        f2
    );

    // Mutating the mutable VarStore must not alter the previously snapshotted TrfEvalParams
    let f2_updated = Floats2d::from_vec(2, 3, vec![9.0, 8.0, 7.0, 6.0, 5.0, 4.0]).unwrap();
    store
        .set_tensor("encoder.w", &floats2d_to_tensor(&f2_updated, dev).unwrap())
        .unwrap();
    assert_eq!(
        tensor_to_floats2d(eval_snapshot.get("encoder.w").unwrap()).unwrap(),
        f2
    );
    assert_eq!(
        tensor_to_floats2d(&store.get_detached_tensor("encoder.w").unwrap()).unwrap(),
        f2_updated
    );

    // Deterministic bytes + atomic file roundtrip + strict load validation
    let bytes_a = store.to_safetensors_bytes().unwrap();
    let bytes_b = store.to_safetensors_bytes().unwrap();
    assert_eq!(bytes_a, bytes_b);

    let tmp = temp_test_dir("safetensors");
    let st_path = tmp.join("model.safetensors");
    store.save_safetensors(&st_path).unwrap();

    let restored = TrfVarStore::new(dev);
    restored
        .insert_floats2d("encoder.w", &Floats2d::zeros(2, 3).unwrap())
        .unwrap();
    restored
        .insert_floats1d("encoder.b", &Floats1d::zeros(3))
        .unwrap();
    let report = restored.load_safetensors(&st_path, true).unwrap();
    assert!(report.is_exact());
    assert_eq!(
        tensor_to_floats2d(&restored.get_detached_tensor("encoder.w").unwrap()).unwrap(),
        f2_updated
    );
    assert_eq!(
        tensor_to_floats1d(&restored.get_detached_tensor("encoder.b").unwrap()).unwrap(),
        f1
    );

    // Strict load rejects missing/unexpected keys
    let partial = TrfVarStore::new(dev);
    partial
        .insert_floats2d("encoder.w", &Floats2d::zeros(2, 3).unwrap())
        .unwrap();
    assert!(partial.load_safetensors(&st_path, true).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn axis1_vjp_backprop_central_finite_diff_and_training_loop_convergence() {
    let dev = TrfDevice::cpu();
    let store = TrfVarStore::new(dev);
    let w1 = Floats2d::from_vec(2, 3, vec![0.35, -0.25, 0.45, -0.30, 0.15, 0.55]).unwrap();
    let b1 = Floats1d::from_vec(vec![0.04, -0.08]);
    let w2 = Floats2d::from_vec(2, 2, vec![0.50, -0.35, -0.20, 0.65]).unwrap();
    let b2 = Floats1d::from_vec(vec![0.02, 0.07]);
    store.insert_floats2d("l1.weight", &w1).unwrap();
    store.insert_floats1d("l1.bias", &b1).unwrap();
    store.insert_floats2d("l2.weight", &w2).unwrap();
    store.insert_floats1d("l2.bias", &b2).unwrap();

    let x_arr = Floats2d::from_vec(2, 3, vec![0.7, -0.4, 0.2, -0.5, 0.8, -0.3]).unwrap();
    let x = floats2d_to_tensor(&x_arr, dev).unwrap();
    let d_y = Floats2d::from_vec(2, 2, vec![0.9, -0.6, 0.4, 1.1]).unwrap();

    let run_mlp = |s: &TrfVarStore| {
        let vw1 = s.get_train_tensor("l1.weight").unwrap();
        let vb1 = s.get_train_tensor("l1.bias").unwrap();
        let vw2 = s.get_train_tensor("l2.weight").unwrap();
        let vb2 = s.get_train_tensor("l2.bias").unwrap();
        let h = tanh_forward(&linear_forward(&x, &vw1, Some(&vb1)).unwrap()).unwrap();
        linear_forward(&h, &vw2, Some(&vb2)).unwrap()
    };

    let y = run_mlp(&store);
    let grads = vjp_backward_2d(&y, &d_y, &store).unwrap();
    assert_eq!(grads.len(), 4);

    // Verify 3D VJP path as well
    let x3 = floats3d_to_tensor(
        &Floats3d::from_vec(1, 2, 3, vec![0.7, -0.4, 0.2, -0.5, 0.8, -0.3]).unwrap(),
        dev,
    )
    .unwrap();
    let vw1 = store.get_train_tensor("l1.weight").unwrap();
    let vb1 = store.get_train_tensor("l1.bias").unwrap();
    let y3 = linear_forward(&x3, &vw1, Some(&vb1)).unwrap();
    let d_y3 = Floats3d::from_vec(1, 2, 2, vec![0.5, -0.5, 0.25, 0.75]).unwrap();
    let grads3 = vjp_backward_3d(&y3, &d_y3, &store).unwrap();
    assert!(grads3.get("l1.weight").is_some() && grads3.get("l1.bias").is_some());

    // Central finite-difference verification of 2-layer MLP VJP via public API only
    let scalar_obj = |s: &TrfVarStore| -> f64 {
        let out = tensor_to_floats2d(&run_mlp(s)).unwrap();
        out.as_slice()
            .unwrap()
            .iter()
            .zip(d_y.as_slice().unwrap().iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };

    let eps = 1e-3_f32;
    for name in ["l1.weight", "l1.bias", "l2.weight", "l2.bias"] {
        let analytical = grads.get(name).unwrap().to_vec_f32().unwrap();
        let orig = store.get_detached_tensor(name).unwrap();
        let shape = orig.shape();
        let base = orig.to_vec_f32().unwrap();
        for idx in 0..base.len() {
            let mut plus = base.clone();
            plus[idx] += eps;
            let t_plus = if shape.len() == 1 {
                floats1d_to_tensor(&Floats1d::from_vec(plus), dev).unwrap()
            } else {
                floats2d_to_tensor(&Floats2d::from_vec(shape[0], shape[1], plus).unwrap(), dev)
                    .unwrap()
            };
            store.set_tensor(name, &t_plus).unwrap();
            let l_plus = scalar_obj(&store);

            let mut minus = base.clone();
            minus[idx] -= eps;
            let t_minus = if shape.len() == 1 {
                floats1d_to_tensor(&Floats1d::from_vec(minus), dev).unwrap()
            } else {
                floats2d_to_tensor(&Floats2d::from_vec(shape[0], shape[1], minus).unwrap(), dev)
                    .unwrap()
            };
            store.set_tensor(name, &t_minus).unwrap();
            let l_minus = scalar_obj(&store);

            store.set_tensor(name, &orig).unwrap();
            let num = (l_plus - l_minus) / (2.0 * f64::from(eps));
            let diff = (f64::from(analytical[idx]) - num).abs();
            assert!(
                diff < 2e-3,
                "VJP mismatch at {name}[{idx}]: analytical={}, numerical={num}",
                analytical[idx]
            );
        }
    }

    // GradAccumulator rejection & peak-normalized L2 clip overflow safety
    let mut empty_acc = GradAccumulator::new();
    assert!(empty_acc.finish(true).is_err());

    let mut huge_grads = TrfGradMap::new();
    huge_grads
        .insert(
            "w",
            floats1d_to_tensor(&Floats1d::from_vec(vec![3.0e20, 4.0e20]), dev).unwrap(),
        )
        .unwrap();
    assert!(clip_grad_norm_l2(&mut huge_grads, 0.0).is_err());
    assert!(clip_grad_norm_l2(&mut huge_grads, -1.0).is_err());
    let norm = clip_grad_norm_l2(&mut huge_grads, 2.5).unwrap();
    assert!((norm - 5.0e20).abs() / 5.0e20 < 1e-5);
    let clipped = huge_grads.get("w").unwrap().to_vec_f32().unwrap();
    assert!((clipped[0] - 1.5).abs() < 1e-4 && (clipped[1] - 2.0).abs() < 1e-4);

    // Multi-listener accumulation + clip + decoupled TrfAdamW + FloatSchedule convergence
    let target = Floats2d::from_vec(2, 2, vec![0.8, -0.5, -0.2, 0.6]).unwrap();
    let cfg = TrfAdamWConfig::new(0.08)
        .with_weight_decay(0.01)
        .with_max_grad_norm(Some(1.0));
    let sched =
        FloatSchedule::from_boxed(Box::new(WarmupLinearSchedule::new(0.08, 3, 35).unwrap()));
    let mut opt = TrfAdamW::new(cfg).unwrap().with_lr_schedule(sched);

    let mut losses = Vec::new();
    for _step in 0..35 {
        opt.step_schedules().unwrap();
        let mut acc = GradAccumulator::new();
        // Simulate two downstream listeners contributing gradients for the same step
        for listener_scale in [0.6_f32, 0.4_f32] {
            let pred_t = run_mlp(&store);
            let pred = tensor_to_floats2d(&pred_t).unwrap();
            let diff_vec: Vec<f32> = pred
                .as_slice()
                .unwrap()
                .iter()
                .zip(target.as_slice().unwrap().iter())
                .map(|(&p, &t)| 2.0 * listener_scale * (p - t) / 4.0)
                .collect();
            let d_out = Floats2d::from_vec(2, 2, diff_vec).unwrap();
            let g = vjp_backward_2d(&pred_t, &d_out, &store).unwrap();
            acc.accumulate(&g).unwrap();
        }
        let pred_now = tensor_to_floats2d(&run_mlp(&store)).unwrap();
        let mse: f32 = pred_now
            .as_slice()
            .unwrap()
            .iter()
            .zip(target.as_slice().unwrap().iter())
            .map(|(&p, &t)| (p - t) * (p - t))
            .sum::<f32>()
            / 4.0;
        losses.push(mse);

        let merged = acc.finish(false).unwrap();
        let stats = opt.step(&store, &merged).unwrap();
        assert_eq!(stats.updated_params, 4);
        assert!(stats.pre_clip_norm.is_some());
    }
    assert!(
        losses.last().unwrap() < &(losses[0] * 0.05),
        "expected strong MSE convergence, start={} end={}",
        losses[0],
        losses.last().unwrap()
    );
}

#[test]
fn axis1_pooling_scalar_weight_trfs2arrays_and_subword_layers_gradcheck_and_parity() {
    let ops_fast = CpuOps::new();
    let ops_det = CpuOps::deterministic();
    let strict = FloatTolerance::strict();

    // 1. All 4 PoolingKind variants: gradcheck + empty row safety + ReduceMax tie determinism + parity
    let smooth_rag = Ragged::new(
        Floats2d::from_vec(
            5,
            3,
            vec![
                0.2, 0.9, -0.4, // row 0: 0
                -0.6, 0.1, 0.7, // row 0: 1
                0.5, -0.3, 0.2, // row 0: 2
                0.8, 0.4, -0.9, // row 2: 0
                -0.1, -0.7, 0.6, // row 2: 1
            ],
        )
        .unwrap(),
        Ints1d::from_vec(vec![3, 0, 2]),
    )
    .unwrap();

    for kind in [
        PoolingKind::ReduceMean,
        PoolingKind::ReduceMax,
        PoolingKind::ReduceLast,
        PoolingKind::ReduceFirst,
    ] {
        let model = build_pooling_model(kind);
        let ctx_fast = ModelContext::new(&ops_fast, &[], true);
        let ctx_det = ModelContext::new(&ops_det, &[], true);

        check_model_grads(
            &model,
            &ThincValue::RaggedF32(smooth_rag.clone()),
            &ctx_fast,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();

        let (y_fast, _) = model
            .begin_update(ThincValue::RaggedF32(smooth_rag.clone()), &ctx_fast)
            .unwrap();
        let (y_det, _) = model
            .begin_update(ThincValue::RaggedF32(smooth_rag.clone()), &ctx_det)
            .unwrap();
        let a_fast = y_fast.into_floats2d().unwrap();
        let a_det = y_det.into_floats2d().unwrap();
        // Empty middle row must be zero
        assert_eq!(&a_fast.as_slice().unwrap()[3..6], &[0.0, 0.0, 0.0]);
        assert_allclose(
            a_fast.as_slice().unwrap(),
            a_det.as_slice().unwrap(),
            strict,
            kind.factory_name(),
        );
    }

    // ReduceMax exact tie breaks deterministically to first index
    let tie_rag = Ragged::new(
        Floats2d::from_vec(2, 2, vec![5.0, 1.0, 5.0, 1.0]).unwrap(),
        Ints1d::from_vec(vec![2]),
    )
    .unwrap();
    let (_, bp) = PoolingKind::ReduceMax.forward(&ops_det, &tie_rag).unwrap();
    let d_in = bp
        .backward(&ops_det, &Floats2d::from_vec(1, 2, vec![3.0, 7.0]).unwrap())
        .unwrap();
    assert_eq!(d_in.data.as_slice().unwrap(), &[3.0, 7.0, 0.0, 0.0]);

    // 2. ScalarWeight: gradcheck, default init, invalid rejection, parity
    let mut sw_model = build_scalar_weight_model(3, 0.0).unwrap();
    sw_model.set_param(
        "weights",
        Some(NdArray::from(Floats1d::from_vec(vec![0.25, -0.4, 0.6]))),
    );
    sw_model.set_param("gamma", Some(NdArray::from(Floats1d::from_vec(vec![1.15]))));
    let layers = vec![
        Floats2d::from_vec(2, 3, vec![0.3, -0.2, 0.8, 0.1, 0.4, -0.5]).unwrap(),
        Floats2d::from_vec(2, 3, vec![-0.5, 0.6, 0.2, 0.7, -0.1, 0.3]).unwrap(),
        Floats2d::from_vec(2, 3, vec![0.2, 0.1, -0.6, -0.3, 0.5, 0.4]).unwrap(),
    ];
    let ctx_fast = ModelContext::new(&ops_fast, &[], true);
    let ctx_det = ModelContext::new(&ops_det, &[], true);
    check_model_grads(
        &sw_model,
        &ThincValue::Floats2dList(layers.clone()),
        &ctx_fast,
        true,
        DEFAULT_GRADCHECK_EPS,
        DEFAULT_GRADCHECK_TOL,
    )
    .unwrap();

    let (sw_fast, _) = sw_model
        .begin_update(ThincValue::Floats2dList(layers.clone()), &ctx_fast)
        .unwrap();
    let (sw_det, _) = sw_model
        .begin_update(ThincValue::Floats2dList(layers), &ctx_det)
        .unwrap();
    assert_allclose(
        sw_fast.into_floats2d().unwrap().as_slice().unwrap(),
        sw_det.into_floats2d().unwrap().as_slice().unwrap(),
        strict,
        "ScalarWeight",
    );

    let sw_default = ScalarWeight::new(3, 0.1).unwrap();
    assert_eq!(sw_default.weights.as_slice().unwrap(), &[0.0, 0.0, 0.0]);
    assert!((sw_default.gamma - 1.0).abs() < f32::EPSILON);
    assert!(sw_default.forward(&[], false, None).is_err());

    // 3. trfs2arrays: central finite-difference check + CpuOps parity
    let make_trf = |vals: Vec<f32>| -> TransformerData {
        let wp = WordpieceBatch::zeros(&[4]).unwrap();
        let lhs = Floats3d::from_vec(1, 4, 2, vals).unwrap();
        let align = Ragged::new(
            Ints2d::from_vec(4, 1, vec![0, 1, 2, 3]).unwrap(),
            Ints1d::from_vec(vec![2, 0, 2]),
        )
        .unwrap();
        TransformerData {
            wordpieces: wp,
            model_output: TransformerModelOutput::from_last_hidden_state(lhs),
            align,
        }
    };
    let base_vals = vec![0.4, -0.2, 0.6, 0.8, -0.5, 0.3, 0.9, -0.7];
    let trf = make_trf(base_vals.clone());
    let (outs_fast, bp_fast) = trfs2arrays(
        &ops_fast,
        std::slice::from_ref(&trf),
        PoolingKind::ReduceMean,
        0.5,
    )
    .unwrap();
    let (outs_det, _) = trfs2arrays(&ops_det, &[trf], PoolingKind::ReduceMean, 0.5).unwrap();
    assert_allclose(
        outs_fast[0].as_slice().unwrap(),
        outs_det[0].as_slice().unwrap(),
        strict,
        "trfs2arrays",
    );

    let d_out = Floats2d::from_vec(3, 2, vec![0.5, -0.4, 0.1, 0.2, -0.3, 0.7]).unwrap();
    let d_trf = bp_fast
        .backward(&ops_fast, std::slice::from_ref(&d_out))
        .unwrap();
    let analytical = d_trf[0]
        .model_output
        .last_hidden_state
        .as_ref()
        .unwrap()
        .as_slice()
        .unwrap();
    let eps = 1e-3_f32;
    for idx in 0..base_vals.len() {
        let mut p = base_vals.clone();
        p[idx] += eps;
        let (yp, _) = trfs2arrays(&ops_det, &[make_trf(p)], PoolingKind::ReduceMean, 0.5).unwrap();
        let mut m = base_vals.clone();
        m[idx] -= eps;
        let (ym, _) = trfs2arrays(&ops_det, &[make_trf(m)], PoolingKind::ReduceMean, 0.5).unwrap();
        let lp: f64 = yp[0]
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_out.as_slice().unwrap().iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let lm: f64 = ym[0]
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_out.as_slice().unwrap().iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let num = 0.5 * (lp - lm) / (2.0 * f64::from(eps));
        assert!(
            (f64::from(analytical[idx]) - num).abs() < 2e-3,
            "trfs2arrays grad mismatch at {idx}: analytical={}, num={num}",
            analytical[idx]
        );
    }

    // 4. strip_bos_eos and with_non_ws_tokens forward/backward finite-difference check
    let seq_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let rag = Ragged::new(
        Floats2d::from_vec(4, 2, seq_vals.clone()).unwrap(),
        Ints1d::from_vec(vec![1, 1, 1, 1]),
    )
    .unwrap();
    let stripped = strip_bos_eos_forward(&rag).unwrap();
    assert_eq!(stripped.data.nrows(), 2);
    let d_stripped_vals = vec![0.3, -0.2, 0.7, 0.5];
    let d_stripped = Ragged::new(
        Floats2d::from_vec(2, 2, d_stripped_vals.clone()).unwrap(),
        Ints1d::from_vec(vec![1, 1]),
    )
    .unwrap();
    let d_seq = strip_bos_eos_backward(&d_stripped).unwrap();
    let d_seq_slice = d_seq.data.as_slice().unwrap();
    for idx in 0..seq_vals.len() {
        let mut p = seq_vals.clone();
        p[idx] += eps;
        let yp = strip_bos_eos_forward(
            &Ragged::new(
                Floats2d::from_vec(4, 2, p).unwrap(),
                Ints1d::from_vec(vec![1, 1, 1, 1]),
            )
            .unwrap(),
        )
        .unwrap();
        let mut m = seq_vals.clone();
        m[idx] -= eps;
        let ym = strip_bos_eos_forward(
            &Ragged::new(
                Floats2d::from_vec(4, 2, m).unwrap(),
                Ints1d::from_vec(vec![1, 1, 1, 1]),
            )
            .unwrap(),
        )
        .unwrap();
        let lp: f64 = yp
            .data
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_stripped_vals.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let lm: f64 = ym
            .data
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_stripped_vals.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let num = (lp - lm) / (2.0 * f64::from(eps));
        assert!((f64::from(d_seq_slice[idx]) - num).abs() < 2e-3);
    }

    let is_space = [false, true, false];
    let non_ws_vals = vec![0.4, -0.1, 0.8, 0.2];
    let feats = Floats2d::from_vec(2, 2, non_ws_vals.clone()).unwrap();
    let expanded = with_non_ws_tokens_forward(&is_space, &feats).unwrap();
    assert_eq!(
        expanded.as_slice().unwrap(),
        &[0.4, -0.1, 0.0, 0.0, 0.8, 0.2]
    );
    let d_exp_vals = vec![0.5, -0.3, 9.9, -8.8, 0.2, 0.6];
    let d_exp = Floats2d::from_vec(3, 2, d_exp_vals.clone()).unwrap();
    let d_feats = with_non_ws_tokens_backward(&is_space, &d_exp).unwrap();
    let d_feats_slice = d_feats.as_slice().unwrap();
    for idx in 0..non_ws_vals.len() {
        let mut p = non_ws_vals.clone();
        p[idx] += eps;
        let yp =
            with_non_ws_tokens_forward(&is_space, &Floats2d::from_vec(2, 2, p).unwrap()).unwrap();
        let mut m = non_ws_vals.clone();
        m[idx] -= eps;
        let ym =
            with_non_ws_tokens_forward(&is_space, &Floats2d::from_vec(2, 2, m).unwrap()).unwrap();
        let lp: f64 = yp
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_exp_vals.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let lm: f64 = ym
            .as_slice()
            .unwrap()
            .iter()
            .zip(d_exp_vals.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let num = (lp - lm) / (2.0 * f64::from(eps));
        assert!((f64::from(d_feats_slice[idx]) - num).abs() < 2e-3);
    }
}

// ===========================================================================
// AXIS 2: Tokenization, Span Getters, Alignment, Extensions, Serialization, Concurrency
// ===========================================================================

#[test]
fn axis2_tokenizers_four_formats_truncation_and_disk_roundtrip() {
    let tmp = temp_test_dir("tokenizers");

    // 1. WordPiece vocab.txt file loader + disk/bytes roundtrip
    let wp_vocab_path = tmp.join("vocab.txt");
    fs::write(
        &wp_vocab_path,
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\nplay\n##ing\n",
    )
    .unwrap();
    let wp = SubwordTokenizer::from_wordpiece_vocab_file(&wp_vocab_path, "[UNK]").unwrap();
    let wp_enc = wp.encode("hello playing world", false).unwrap();
    assert_eq!(wp_enc.tokens, vec!["hello", "play", "##ing", "world"]);

    let wp_dir = tmp.join("wp_saved");
    wp.to_disk(&wp_dir).unwrap();
    let wp_reloaded = SubwordTokenizer::from_disk(&wp_dir).unwrap();
    assert_eq!(wp.to_bytes().unwrap(), wp_reloaded.to_bytes().unwrap());
    assert_eq!(
        wp_reloaded
            .encode("hello playing world", false)
            .unwrap()
            .ids,
        wp_enc.ids
    );

    // 2. Byte-BPE vocab.json + merges.txt file loader
    let bpe_vocab_path = tmp.join("vocab.json");
    let bpe_merges_path = tmp.join("merges.txt");
    fs::write(
        &bpe_vocab_path,
        r#"{"<unk>":0,"h":1,"e":2,"l":3,"o":4,"Ġ":5,"w":6,"r":7,"d":8,"he":9,"ll":10,"hell":11,"hello":12}"#,
    )
    .unwrap();
    fs::write(&bpe_merges_path, "#version: 0.2\nh e\nl l\nhe ll\nhell o\n").unwrap();
    let bpe =
        SubwordTokenizer::from_byte_bpe_files(&bpe_vocab_path, &bpe_merges_path, Some("<unk>"))
            .unwrap();
    let bpe_enc = bpe.encode("hello", false).unwrap();
    assert_eq!(bpe_enc.tokens, vec!["hello"]);
    let bpe_rt = SubwordTokenizer::from_bytes(&bpe.to_bytes().unwrap()).unwrap();
    assert_eq!(bpe_rt.encode("hello", false).unwrap().ids, bpe_enc.ids);

    // 3. Unigram JSON + Fairseq XLM-R & CamemBERT adapters + HF tokenizer.json
    let uni_json = r#"{
        "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["▁hello", -1.0], ["▁world", -1.2], ["▁", -3.0]],
        "unk_id": 0,
        "byte_fallback": false
    }"#;
    let uni_xlmr =
        SubwordTokenizer::from_unigram_json_str(uni_json, SentencePieceAdapter::XlmrFairseq)
            .unwrap();
    let xlmr_enc = uni_xlmr.encode("hello world", false).unwrap();
    assert_eq!(xlmr_enc.ids, vec![4, 5]); // raw 3->4, 4->5 under XlmrFairseq (+1)

    let uni_camem =
        SubwordTokenizer::from_unigram_json_str(uni_json, SentencePieceAdapter::CamembertFairseq)
            .unwrap();
    let camem_enc = uni_camem.encode("hello world", false).unwrap();
    assert_eq!(camem_enc.ids, vec![7, 8]); // raw 3->7, 4->8 under CamembertFairseq (+4)

    // HF tokenizer.json (Unigram) direct roundtrip via from_json_str and from_file
    let hf_unigram_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "post_processor": null,
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [["<unk>", 0.0], ["▁hello", -1.0], ["▁play", -1.2], ["ing", -1.5]],
            "byte_fallback": false
        }
    }"#;
    let hf_json_path = tmp.join("tokenizer.json");
    fs::write(&hf_json_path, hf_unigram_json).unwrap();
    let hf_tok = SubwordTokenizer::from_json_str(hf_unigram_json).unwrap();
    let hf_tok_file = SubwordTokenizer::from_file(&hf_json_path).unwrap();
    assert_eq!(
        hf_tok.encode("hello playing", false).unwrap().tokens,
        vec!["▁hello", "▁play", "ing"]
    );
    assert_eq!(
        hf_tok_file.encode("hello playing", false).unwrap().ids,
        hf_tok.encode("hello playing", false).unwrap().ids
    );

    // 4. Synthetic SentencePiece .model protobuf binary loader (file & bytes)
    let sp_bytes = build_synthetic_sp_model_proto(
        &[
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("</s>", 0.0, 3),
            ("<pad>", 0.0, 3),
            ("▁hello", -1.0, 1),
            ("▁world", -1.1, 1),
        ],
        false,
    );
    let sp_path = tmp.join("spiece.model");
    fs::write(&sp_path, &sp_bytes).unwrap();
    let sp_tok =
        SubwordTokenizer::from_sentencepiece_model_file(&sp_path, SentencePieceAdapter::None)
            .unwrap();
    assert_eq!(sp_tok.special_tokens().bos, Some(1));
    assert_eq!(sp_tok.special_tokens().eos, Some(2));
    assert_eq!(sp_tok.special_tokens().pad, Some(3));
    let sp_enc = sp_tok.encode("hello world", false).unwrap();
    assert_eq!(sp_enc.ids, vec![4, 5]);

    let sp_bytes_rt = SubwordTokenizer::from_bytes(&sp_tok.to_bytes().unwrap()).unwrap();
    assert_eq!(
        sp_bytes_rt.encode("hello world", false).unwrap().ids,
        sp_enc.ids
    );

    // 5. TruncationPolicy::{Error, TruncateRight} + truncate_oversize_splits alignment remapping
    assert!(
        wp.encode_batch(&["hello playing world"], Some((2, TruncationPolicy::Error)))
            .is_err()
    );
    let batch = wp
        .encode_batch(&["hello playing world", "hello world"], None)
        .unwrap();
    assert_eq!(batch.seq_len(), 4);
    let align = Ragged::new(
        Ints2d::from_vec(6, 1, vec![0, 1, 2, 3, 4, 5]).unwrap(),
        Ints1d::from_vec(vec![1, 2, 1, 1, 1]),
    )
    .unwrap();
    assert!(truncate_oversize_splits(&batch, &align, 2, TruncationPolicy::Error).is_err());
    let (trunc_wp, trunc_align) =
        truncate_oversize_splits(&batch, &align, 2, TruncationPolicy::TruncateRight).unwrap();
    assert_eq!(trunc_wp.seq_len(), 2);
    assert_eq!(trunc_wp.lengths, vec![2, 2]);
    // Span 0 keeps columns 0, 1 (remapped 0, 1); span 1 keeps columns 4, 5 (remapped 2, 3)
    assert_eq!(trunc_align.data.as_slice().unwrap(), &[0, 1, 2, 3]);
    assert_eq!(trunc_align.lengths.as_slice().unwrap(), &[1, 1, 0, 1, 1]);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn axis2_span_getters_registry_alignment_and_split_unsplit_end_to_end() {
    let vocab = Arc::new(Vocab::new());
    let ops = CpuOps::new();

    // 1. SpanGetter variants: DocSpans, SentSpans (E030), StridedSpans (golden tail & invalid), Custom
    let unsent = make_doc(&vocab, &["alpha", "beta", "gamma"], None);
    let err = SpanGetter::SentSpans
        .get_spans(std::slice::from_ref(&unsent))
        .unwrap_err();
    assert_eq!(err.code(), Some("E030"));

    assert!(matches!(
        SpanGetter::strided(0, 1),
        Err(SpacyError::InvalidInput(_))
    ));
    assert!(matches!(
        SpanGetter::strided(4, 0),
        Err(SpacyError::InvalidInput(_))
    ));
    assert!(matches!(
        SpanGetter::strided(4, 5),
        Err(SpacyError::InvalidInput(_))
    ));

    let d6 = make_doc(&vocab, &["0", "1", "2", "3", "4", "5"], None);
    let empty_doc = make_doc(&vocab, &[], None);
    let strided = SpanGetter::strided(4, 2).unwrap();
    let spans = strided.get_spans(&[d6.clone(), empty_doc]).unwrap();
    let ranges: Vec<(usize, usize)> = spans[0].iter().map(|s| (s.start, s.end)).collect();
    assert_eq!(ranges, vec![(0, 4), (2, 6)]);
    assert!(spans[1].is_empty());

    let custom = SpanGetter::custom(|docs| SpanGetter::DocSpans.get_spans(docs));
    assert!(matches!(
        custom.to_bytes(),
        Err(SpacyError::Serialization { .. })
    ));

    // 2. RegistryHub dual-namespace ("misc" & "span_getters") + "layers" pooling & ScalarWeight
    let mut hub = RegistryHub::new();
    register_transformers_registries(&mut hub).unwrap();
    for ns in ["misc", "span_getters"] {
        assert!(hub.contains(ns, DOC_SPANS_FACTORY));
        assert!(hub.contains(ns, SENT_SPANS_FACTORY));
        assert!(hub.contains(ns, STRIDED_SPANS_FACTORY));

        let mut cfg = ConfigSection::new();
        cfg.insert("window", ConfigValue::Int(4));
        cfg.insert("stride", ConfigValue::Int(2));
        let out = hub
            .resolve(
                ns,
                STRIDED_SPANS_FACTORY,
                ResolvedSection::from_config_section(cfg),
            )
            .unwrap();
        let g = out.downcast_ref::<SpanGetter>().unwrap();
        assert_eq!(g.get_spans(std::slice::from_ref(&d6)).unwrap()[0].len(), 2);
    }

    let mut reg_cfg = BTreeMap::new();
    reg_cfg.insert(String::from("window"), ExtValue::Int(4));
    reg_cfg.insert(String::from("stride"), ExtValue::Int(2));
    let reg_getter = resolve_registered_span_getter(&hub, STRIDED_SPANS_FACTORY, &reg_cfg).unwrap();
    let reg_bytes = reg_getter.to_bytes().unwrap();
    let reg_reloaded = SpanGetter::from_bytes(&reg_bytes, Some(&hub)).unwrap();
    assert_eq!(reg_reloaded.get_spans(&[d6]).unwrap()[0].len(), 2);

    for kind in [
        PoolingKind::ReduceMean,
        PoolingKind::ReduceMax,
        PoolingKind::ReduceLast,
        PoolingKind::ReduceFirst,
    ] {
        let out = hub
            .resolve("layers", kind.factory_name(), ResolvedSection::new())
            .unwrap();
        assert!(out.downcast_ref::<Model>().is_some());
    }
    let mut sw_cfg = ConfigSection::new();
    sw_cfg.insert("num_layers", ConfigValue::Int(3));
    let sw_out = hub
        .resolve(
            "layers",
            SCALAR_WEIGHT_FACTORY,
            ResolvedSection::from_config_section(sw_cfg),
        )
        .unwrap();
    assert_eq!(
        sw_out
            .downcast_ref::<Model>()
            .unwrap()
            .get_dim("nL")
            .unwrap(),
        3
    );

    // 3. Multilingual Unicode + many-to-one + one-to-many + overlapping StridedSpans alignment
    let wp = SubwordTokenizer::from_wordpiece_vocab(
        &[
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "안녕",
            "##하세요",
            "café",
            "play",
            "##ing",
            "!",
        ],
        "[UNK]",
    )
    .unwrap();
    let doc_multi = make_doc(&vocab, &["안녕하세요", "café", "playing", "!"], None);
    let doc_empty = make_doc(&vocab, &[], None);
    let docs = vec![doc_multi, doc_empty];
    let getter = SpanGetter::strided(3, 2).unwrap();
    let doc_spans = getter.get_spans(&docs).unwrap();
    assert_eq!(doc_spans[0].len(), 2); // [0..3] and [2..4] overlapping on token 2 ("playing")
    assert!(doc_spans[1].is_empty());

    let span_texts: Vec<String> = doc_spans
        .iter()
        .flat_map(|s| s.iter().map(|r| r.text.clone()))
        .collect();
    let span_refs: Vec<&str> = span_texts.iter().map(String::as_str).collect();
    let wordpieces = wp.encode_batch(&span_refs, None).unwrap();

    // Verify both offset-mapping and string-alignment paths agree
    let align_offset = get_alignment_via_offset_mapping(&docs, &doc_spans, &wordpieces).unwrap();
    let align_str =
        get_alignment_from_strings(&docs, &doc_spans, &wordpieces, &["[CLS]", "[SEP]"]).unwrap();
    let align_auto = get_alignment(&docs, &doc_spans, &wordpieces, &["[CLS]", "[SEP]"]).unwrap();
    assert_eq!(align_offset, align_auto);
    assert_eq!(align_offset.lengths, align_str.lengths);
    // Token 2 ("playing") appears in both overlapping windows -> 4 subword hits (play, ##ing x2)
    assert_eq!(align_offset.lengths.as_slice().unwrap()[2], 4);

    // apply_alignment + split_by_doc + unsplit_by_doc batch gradient re-summation
    let batch_len = wordpieces.len();
    let seq_w = wordpieces.seq_len();
    let hidden_vals: Vec<f32> = (0..(batch_len * seq_w * 2))
        .map(|i| (i as f32 + 1.0) * 0.1)
        .collect();
    let flat_hidden = Floats2d::from_vec(batch_len * seq_w, 2, hidden_vals.clone()).unwrap();
    let (aligned_rag, bp) = apply_alignment(&ops, &align_offset, &flat_hidden).unwrap();
    let d_flat = bp.backward(&ops, &aligned_rag).unwrap();
    assert_eq!(d_flat.shape(), flat_hidden.shape());

    let lhs_tensor = Floats3d::from_vec(batch_len, seq_w, 2, hidden_vals).unwrap();
    let model_out = TransformerModelOutput::from_last_hidden_state(lhs_tensor.clone());
    let full = FullTransformerBatch {
        spans: doc_spans,
        wordpieces,
        model_output: model_out,
        align: align_offset,
    };
    let per_doc = split_by_doc(&full).unwrap();
    assert_eq!(per_doc.len(), 2);
    assert_eq!(per_doc[0].align.lengths.len(), 4);
    assert!(per_doc[1].wordpieces.is_empty());
    assert_eq!(per_doc[1].align.lengths.len(), 0);

    let unsplit = unsplit_by_doc(&full, &per_doc).unwrap();
    assert_eq!(unsplit.model_output.last_hidden_state, Some(lhs_tensor));

    // Out-of-range alignment index rejected with SpacyError::Tensor
    let bad_align = Ragged::new(
        Ints2d::from_vec(1, 1, vec![999]).unwrap(),
        Ints1d::from_vec(vec![1]),
    )
    .unwrap();
    assert!(matches!(
        apply_alignment(&ops, &bad_align, &flat_hidden),
        Err(SpacyError::Tensor(_))
    ));
}

#[test]
fn axis2_extensions_docbin_roundtrip_and_multithreaded_concurrency() {
    let vocab = Arc::new(Vocab::new());

    // Invalid empty/whitespace extension names rejected
    assert!(matches!(
        register_trf_extensions(&vocab, "", false),
        Err(SpacyError::InvalidInput(_))
    ));
    assert!(matches!(
        register_trf_extensions(&vocab, " \t ", false),
        Err(SpacyError::InvalidInput(_))
    ));

    // Register, duplicate E090 check, and idempotent ensure
    register_trf_extensions(&vocab, DEFAULT_TRF_DATA_ATTR, false).unwrap();
    let dup = register_trf_extensions(&vocab, DEFAULT_TRF_DATA_ATTR, false).unwrap_err();
    assert_eq!(dup.code(), Some("E090"));
    ensure_trf_extensions(&vocab).unwrap();

    // DocTransformerOutput serialization determinism
    let r0 = Ragged::new(
        Floats2d::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        Ints1d::from_vec(vec![1, 1]),
    )
    .unwrap();
    let r1 = Ragged::new(
        Floats2d::from_vec(2, 3, vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]).unwrap(),
        Ints1d::from_vec(vec![1, 1]),
    )
    .unwrap();
    let d_out = DocTransformerOutput::new(vec![r0.clone(), r1.clone()], false);
    assert_eq!(d_out.embedding_layer(), Some(&r0));
    assert_eq!(d_out.last_hidden_layer_state(), Some(&r1));
    assert_eq!(d_out.all_hidden_layer_states().len(), 1);
    let d_out_b1 = d_out.to_bytes().unwrap();
    let d_out_b2 = d_out.to_bytes().unwrap();
    assert_eq!(d_out_b1, d_out_b2);
    assert_eq!(DocTransformerOutput::from_bytes(&d_out_b1).unwrap(), d_out);

    // Single storage consistency between Doc._.trf_data and TrfDocExt + DocBin roundtrip
    let mut doc = make_doc(&vocab, &["rust", "transformers"], None);
    let trf = TransformerData::zeros(2, 4).unwrap();
    doc.set_trf_data(trf.clone()).unwrap();

    let raw_ext = doc.ext().get(DEFAULT_TRF_DATA_ATTR).unwrap();
    assert!(matches!(raw_ext, ExtValue::Bytes(_)));
    assert_eq!(doc.trf_data().unwrap(), Some(trf.clone()));

    let mut db = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
    db.add(&doc).unwrap();
    let db_bytes = db.to_bytes().unwrap();

    let fresh_vocab = Arc::new(Vocab::new());
    ensure_trf_extensions(&fresh_vocab).unwrap();
    let restored_docs = DocBin::from_bytes(&db_bytes)
        .unwrap()
        .get_docs(fresh_vocab)
        .unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(restored_docs[0].trf_data().unwrap(), Some(trf));

    doc.clear_trf_data().unwrap();
    assert_eq!(doc.trf_data().unwrap(), None);

    // Multi-threaded lock-free &self determinism across 8 threads
    let tok = Arc::new(
        SubwordTokenizer::from_wordpiece_vocab(
            &["[PAD]", "[UNK]", "rust", "trans", "##form", "##ers", "fast"],
            "[UNK]",
        )
        .unwrap(),
    );
    let getter = Arc::new(SpanGetter::strided(2, 1).unwrap());
    let store = TrfVarStore::new(TrfDevice::cpu());
    let weight = Floats2d::from_vec(2, 3, vec![0.2, -0.3, 0.4, -0.1, 0.5, 0.6]).unwrap();
    store.insert_floats2d("proj.weight", &weight).unwrap();
    let eval_params: Arc<TrfEvalParams> = Arc::new(store.eval_view().unwrap());

    let expected_ids = tok.encode("rust transformers fast", false).unwrap().ids;
    let expected_weight = tensor_to_floats2d(eval_params.get("proj.weight").unwrap()).unwrap();

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..8 {
            let tok_c = Arc::clone(&tok);
            let getter_c = Arc::clone(&getter);
            let eval_c = Arc::clone(&eval_params);
            let exp_ids = expected_ids.clone();
            let exp_w = expected_weight.clone();
            handles.push(scope.spawn(move || {
                let local_vocab = Arc::new(Vocab::new());
                let local_doc = make_doc(&local_vocab, &["rust", "transformers", "fast"], None);
                let spans = getter_c.get_spans(&[local_doc]).unwrap();
                assert_eq!(spans[0].len(), 2);
                let enc = tok_c.encode("rust transformers fast", false).unwrap();
                assert_eq!(enc.ids, exp_ids);
                let w = tensor_to_floats2d(eval_c.get("proj.weight").unwrap()).unwrap();
                assert_eq!(w, exp_w);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}
