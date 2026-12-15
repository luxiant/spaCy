//! `candle` tensor, parameter, VJP backpropagation, and pure safe Rust training backend (`DQ-284`, `DQ-285`).

pub mod convert;
pub mod device;
#[cfg(feature = "hub")]
pub mod hub;
pub mod params;
pub mod train;
pub mod vjp;

pub use convert::{
    floats1d_to_tensor, floats2d_to_tensor, floats3d_to_tensor, ints2d_to_tensor,
    ints2d_to_u32_tensor, tensor_to_floats1d, tensor_to_floats2d, tensor_to_floats3d,
    tensor_to_ints2d,
};
pub use device::{TrfDType, TrfDevice, TrfTensor};
#[cfg(feature = "hub")]
pub use hub::HfHubClient;
pub use params::{LoadReport, TrfEvalParams, TrfVarStore};
pub use train::{
    DEFAULT_TRF_BETA1, DEFAULT_TRF_BETA2, DEFAULT_TRF_EPS, DEFAULT_TRF_LR,
    DEFAULT_TRF_WEIGHT_DECAY, GradAccumulator, TrfAdamW, TrfAdamWConfig, TrfOptimStepStats,
    clip_grad_norm_l2,
};
pub use vjp::{
    TrfGradMap, linear_forward, relu_forward, tanh_forward, vjp_backward_2d, vjp_backward_3d,
    vjp_backward_multi_3d, vjp_backward_tensor,
};

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_tensor::{Floats1d, Floats2d, Floats3d, Ints2d};
    use spacy_training::schedule::{ConstantSchedule, FloatSchedule, WarmupLinearSchedule};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn backend_public_types_are_send_and_sync() {
        assert_send_sync::<TrfDevice>();
        assert_send_sync::<TrfDType>();
        assert_send_sync::<TrfTensor>();
        assert_send_sync::<TrfEvalParams>();
        assert_send_sync::<TrfVarStore>();
        assert_send_sync::<TrfGradMap>();
        assert_send_sync::<GradAccumulator>();
        assert_send_sync::<TrfAdamWConfig>();
        assert_send_sync::<TrfAdamW>();
    }

    #[test]
    fn spacy_tensor_candle_conversions_roundtrip_and_reject_non_finite() {
        let dev = TrfDevice::cpu();

        let f1 = Floats1d::from_vec(vec![1.0, -2.5, 3.25]);
        let t1 = floats1d_to_tensor(&f1, dev).unwrap();
        assert_eq!(tensor_to_floats1d(&t1).unwrap(), f1);

        let f2 = Floats2d::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t2 = floats2d_to_tensor(&f2, dev).unwrap();
        assert_eq!(tensor_to_floats2d(&t2).unwrap(), f2);

        let f3 = Floats3d::from_vec(2, 2, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let t3 = floats3d_to_tensor(&f3, dev).unwrap();
        assert_eq!(tensor_to_floats3d(&t3).unwrap(), f3);

        let i2 = Ints2d::from_vec(2, 3, vec![10, 20, 30, 0, 5, -1]).unwrap();
        let ti2 = ints2d_to_tensor(&i2, dev).unwrap();
        assert_eq!(tensor_to_ints2d(&ti2).unwrap(), i2);

        // Negative index rejected by u32 converter
        assert!(ints2d_to_u32_tensor(&i2, dev).is_err());

        // NaN and Inf rejected
        let nan_arr = Floats2d::from_vec(1, 2, vec![f32::NAN, 1.0]).unwrap();
        assert!(floats2d_to_tensor(&nan_arr, dev).is_err());
        let inf_arr = Floats1d::from_vec(vec![f32::INFINITY]);
        assert!(floats1d_to_tensor(&inf_arr, dev).is_err());

        // Rank mismatch rejected
        assert!(tensor_to_floats2d(&t1).is_err());
        assert!(tensor_to_floats3d(&t2).is_err());
    }

    #[test]
    fn safetensors_deterministic_bytes_and_atomic_file_roundtrip() {
        let dev = TrfDevice::cpu();
        let store = TrfVarStore::new(dev);
        let w = Floats2d::from_vec(2, 3, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6]).unwrap();
        let b = Floats1d::from_vec(vec![0.01, -0.02]);
        store.insert_floats2d("layer.weight", &w).unwrap();
        store.insert_floats1d("layer.bias", &b).unwrap();

        let bytes1 = store.to_safetensors_bytes().unwrap();
        let bytes2 = store.to_safetensors_bytes().unwrap();
        assert_eq!(bytes1, bytes2);

        let reloaded = TrfVarStore::from_safetensors_bytes(&bytes1, dev).unwrap();
        assert_eq!(
            reloaded.param_names().unwrap(),
            vec!["layer.bias", "layer.weight"]
        );
        assert_eq!(
            tensor_to_floats2d(&reloaded.get_detached_tensor("layer.weight").unwrap()).unwrap(),
            w
        );
        assert_eq!(
            tensor_to_floats1d(&reloaded.get_detached_tensor("layer.bias").unwrap()).unwrap(),
            b
        );

        // Eval view is lock-free and matches detached weights
        let eval = store.eval_view().unwrap();
        assert_eq!(eval.len(), 2);
        assert_eq!(
            tensor_to_floats2d(eval.get("layer.weight").unwrap()).unwrap(),
            w
        );

        // Atomic file roundtrip & strict load validation
        let tmp_dir =
            std::env::temp_dir().join(format!("spacy_trf_st_test_{}", std::process::id()));
        let path = tmp_dir.join("weights.safetensors");
        store.save_safetensors(&path).unwrap();

        let target = TrfVarStore::new(dev);
        target
            .insert_floats2d("layer.weight", &Floats2d::zeros(2, 3).unwrap())
            .unwrap();
        target
            .insert_floats1d("layer.bias", &Floats1d::zeros(2))
            .unwrap();
        let report = target.load_safetensors(&path, true).unwrap();
        assert!(report.is_exact());
        assert_eq!(
            tensor_to_floats2d(&target.get_detached_tensor("layer.weight").unwrap()).unwrap(),
            w
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn vjp_backward_matches_central_finite_differences_on_two_layer_mlp() {
        let dev = TrfDevice::cpu();
        let store = TrfVarStore::new(dev);
        let w1_data = vec![0.3, -0.2, 0.5, -0.4, 0.1, 0.6]; // 2 x 3
        let b1_data = vec![0.05, -0.1]; // 2
        let w2_data = vec![0.4, -0.3, -0.2, 0.7]; // 2 x 2
        let b2_data = vec![-0.05, 0.08]; // 2

        store
            .insert_floats2d("l1.weight", &Floats2d::from_vec(2, 3, w1_data).unwrap())
            .unwrap();
        store
            .insert_floats1d("l1.bias", &Floats1d::from_vec(b1_data))
            .unwrap();
        store
            .insert_floats2d("l2.weight", &Floats2d::from_vec(2, 2, w2_data).unwrap())
            .unwrap();
        store
            .insert_floats1d("l2.bias", &Floats1d::from_vec(b2_data))
            .unwrap();

        let x = Floats2d::from_vec(2, 3, vec![1.0, -0.5, 0.25, -0.75, 0.4, 0.9]).unwrap();
        let d_y = Floats2d::from_vec(2, 2, vec![0.6, -0.4, 0.2, 0.8]).unwrap();

        let run_mlp = |s: &TrfVarStore| -> TrfTensor {
            let xt = floats2d_to_tensor(&x, dev).unwrap();
            let h1 = linear_forward(
                &xt,
                &s.get_train_tensor("l1.weight").unwrap(),
                Some(&s.get_train_tensor("l1.bias").unwrap()),
            )
            .unwrap();
            let a1 = tanh_forward(&h1).unwrap();
            linear_forward(
                &a1,
                &s.get_train_tensor("l2.weight").unwrap(),
                Some(&s.get_train_tensor("l2.bias").unwrap()),
            )
            .unwrap()
        };

        let y = run_mlp(&store);
        let grads = vjp_backward_2d(&y, &d_y, &store).unwrap();
        assert_eq!(grads.len(), 4);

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
            let base_vals = orig.to_vec_f32().unwrap();
            for idx in 0..base_vals.len() {
                let mut plus = base_vals.clone();
                plus[idx] += eps;
                let t_plus = TrfTensor::from_candle(
                    candle_core::Tensor::from_vec(
                        plus,
                        shape.as_slice(),
                        &candle_core::Device::Cpu,
                    )
                    .unwrap(),
                );
                store.set_tensor(name, &t_plus).unwrap();
                let l_plus = scalar_obj(&store);

                let mut minus = base_vals.clone();
                minus[idx] -= eps;
                let t_minus = TrfTensor::from_candle(
                    candle_core::Tensor::from_vec(
                        minus,
                        shape.as_slice(),
                        &candle_core::Device::Cpu,
                    )
                    .unwrap(),
                );
                store.set_tensor(name, &t_minus).unwrap();
                let l_minus = scalar_obj(&store);

                store.set_tensor(name, &orig).unwrap();
                let num_grad = (l_plus - l_minus) / (2.0 * f64::from(eps));
                let diff = (f64::from(analytical[idx]) - num_grad).abs();
                assert!(
                    diff < 2e-3,
                    "VJP gradient mismatch for {name}[{idx}]: analytical={}, numerical={num_grad}",
                    analytical[idx]
                );
            }
        }
    }

    #[test]
    fn grad_accumulator_peak_clip_and_adamw_converge_with_schedule() {
        let dev = TrfDevice::cpu();
        let mut acc = GradAccumulator::new();
        assert!(acc.finish(true).is_err());

        let mut g1 = TrfGradMap::new();
        g1.insert(
            "w",
            floats1d_to_tensor(&Floats1d::from_vec(vec![3.0, 4.0]), dev).unwrap(),
        )
        .unwrap();
        let mut g2 = TrfGradMap::new();
        g2.insert(
            "w",
            floats1d_to_tensor(&Floats1d::from_vec(vec![9.0, 12.0]), dev).unwrap(),
        )
        .unwrap();
        acc.accumulate(&g1).unwrap();
        acc.accumulate(&g2).unwrap();
        assert_eq!(acc.steps(), 2);
        let mut avg = acc.finish(true).unwrap();
        assert_eq!(avg.get("w").unwrap().to_vec_f32().unwrap(), vec![6.0, 8.0]);

        let norm = clip_grad_norm_l2(&mut avg, 5.0).unwrap();
        assert!((norm - 10.0).abs() < 1e-5);
        assert_eq!(avg.get("w").unwrap().to_vec_f32().unwrap(), vec![3.0, 4.0]);

        // Reject invalid max_norm and non-finite gradients
        assert!(clip_grad_norm_l2(&mut avg, 0.0).is_err());
        let mut bad = TrfGradMap::new();
        bad.insert_unchecked(
            "w",
            TrfTensor::from_candle(
                candle_core::Tensor::from_slice(
                    &[f32::NAN, 1.0_f32],
                    (2,),
                    &candle_core::Device::Cpu,
                )
                .unwrap(),
            ),
        );
        assert!(clip_grad_norm_l2(&mut bad, 1.0).is_err());

        // AdamW convergence on quadratic objective with FloatSchedule
        let store = TrfVarStore::new(dev);
        store
            .insert_floats2d("w", &Floats2d::from_vec(1, 2, vec![0.0, 0.0]).unwrap())
            .unwrap();
        let target = Floats2d::from_vec(1, 2, vec![2.0, -1.5]).unwrap();
        let sched =
            FloatSchedule::from_boxed(Box::new(WarmupLinearSchedule::new(0.15, 5, 120).unwrap()));
        let cfg = TrfAdamWConfig::new(0.15)
            .with_weight_decay(0.0)
            .with_max_grad_norm(Some(2.0));
        let mut opt = TrfAdamW::new(cfg).unwrap().with_lr_schedule(sched);

        let mut initial_loss = 0.0_f32;
        let mut final_loss = 0.0_f32;
        for step_idx in 0..80 {
            opt.step_schedules().unwrap();
            let w_t = store.get_train_tensor("w").unwrap();
            let w_host = tensor_to_floats2d(&w_t).unwrap();
            let diff: Vec<f32> = w_host
                .as_slice()
                .unwrap()
                .iter()
                .zip(target.as_slice().unwrap().iter())
                .map(|(&a, &b)| a - b)
                .collect();
            let loss: f32 = diff.iter().map(|d| d * d).sum();
            if step_idx == 0 {
                initial_loss = loss;
            }
            final_loss = loss;
            // d(loss)/d(w) = 2 * (w - target)
            let d_w = Floats2d::from_vec(1, 2, diff.iter().map(|d| 2.0 * d).collect()).unwrap();
            let step_grads = vjp_backward_2d(&w_t, &d_w, &store).unwrap();
            let stats = opt.step(&store, &step_grads).unwrap();
            assert_eq!(stats.updated_params, 1);
            assert!(stats.pre_clip_norm.is_some());
        }
        assert!(
            final_loss < initial_loss * 1e-2,
            "expected AdamW convergence: initial={initial_loss}, final={final_loss}"
        );

        // Constant schedule also works cleanly
        let const_sched = FloatSchedule::from_boxed(Box::new(ConstantSchedule::new(1e-3).unwrap()));
        let mut opt2 = TrfAdamW::new(TrfAdamWConfig::default())
            .unwrap()
            .with_lr_schedule(const_sched);
        assert!((opt2.step_schedules().unwrap() - 1e-3).abs() < 1e-12);
    }
}
