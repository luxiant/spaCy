//! Community hardware parity suite for Apple Silicon Accelerate (`AppleOps`) vs `CpuOps::deterministic()` (`DQ-173`).
//!
//! Run on an Apple Silicon macOS machine with:
//! ```text
//! cargo test --release -p spacy-tensor --features apple-accelerate --test parity_apple -- --ignored --nocapture
//! ```

#![cfg(feature = "apple-accelerate")]

// DD:DQ-173 — Community hardware parity suite for AppleOps vs CpuOps::deterministic().

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
mod apple_parity_impl {
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
    use spacy_tensor::{
        AppleOps, BackendKind, CpuOps, DeviceId, Floats2d, Ops, create_apple_ops,
        is_apple_accelerate_available,
    };

    fn deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let bits = ((state >> 32) as u32) as f32 / (u32::MAX as f32);
            out.push(bits * 2.0 - 1.0);
        }
        out
    }

    pub fn run_cblas_kernels_parity() {
        assert!(
            is_apple_accelerate_available(),
            "Apple Accelerate must be available on macOS to run parity_apple"
        );

        let cpu = CpuOps::deterministic();
        let apple = AppleOps::new().expect("failed to initialize AppleOps");
        assert_eq!(apple.backend_kind(), BackendKind::AppleAccelerate);
        assert_eq!(apple.device(), DeviceId::Cpu);
        assert!(apple.is_accelerated());

        let tol = FloatTolerance::default();
        let gemm_cases: &[(&str, usize, usize, usize, bool, bool)] = &[
            ("square_nn_16", 16, 16, 16, false, false),
            ("rect_nn_17x23x11", 17, 23, 11, false, false),
            ("rect_tn_15x19x13", 15, 19, 13, true, false),
            ("rect_nt_19x17x12", 19, 17, 12, false, true),
            ("rect_tt_14x21x9", 14, 21, 9, true, true),
            ("large_nn_256x192x128", 256, 192, 128, false, false),
            ("large_nt_128x256x96", 128, 256, 96, false, true),
            ("zero_m", 0, 8, 5, false, false),
            ("zero_k", 4, 0, 6, false, false),
            ("zero_n", 4, 8, 0, false, false),
        ];

        for (idx, &(label, m, k, n, t1, t2)) in gemm_cases.iter().enumerate() {
            let (a_rows, a_cols) = if t1 { (k, m) } else { (m, k) };
            let (b_rows, b_cols) = if t2 { (n, k) } else { (k, n) };
            let a = Floats2d::from_vec(
                a_rows,
                a_cols,
                deterministic_vec(a_rows * a_cols, 20 + idx as u64),
            )
            .unwrap();
            let b = Floats2d::from_vec(
                b_rows,
                b_cols,
                deterministic_vec(b_rows * b_cols, 200 + idx as u64),
            )
            .unwrap();

            let ref_c = cpu.gemm(&a, &b, t1, t2).unwrap();
            let t0 = Instant::now();
            let got_c = apple.gemm(&a, &b, t1, t2).unwrap();
            let elapsed = t0.elapsed();

            let rep = compare_f32_slices(got_c.as_slice().unwrap(), ref_c.as_slice().unwrap(), tol)
                .unwrap();
            println!(
                "[parity_apple] gemm {label}: max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
                rep.max_abs_diff, rep.max_rel_diff
            );
            assert!(rep.passed, "gemm {label} parity failed: {rep:?}");

            let mut out_into = Floats2d::zeros(m, n).unwrap();
            apple.gemm_into(&a, &b, &mut out_into, t1, t2).unwrap();
            let rep_into =
                compare_f32_slices(out_into.as_slice().unwrap(), ref_c.as_slice().unwrap(), tol)
                    .unwrap();
            assert!(
                rep_into.passed,
                "gemm_into {label} parity failed: {rep_into:?}"
            );
        }

        // Vector CBLAS ops + 0-norm / zero-length boundaries.
        let x_vec = deterministic_vec(512, 301);
        let y_init = deterministic_vec(512, 302);

        let mut y_cpu = y_init.clone();
        let mut y_apple = y_init.clone();
        cpu.axpy(1.375, &x_vec, &mut y_cpu).unwrap();
        let t0 = Instant::now();
        apple.axpy(1.375, &x_vec, &mut y_apple).unwrap();
        let elapsed = t0.elapsed();
        let rep_axpy = compare_f32_slices(&y_apple, &y_cpu, tol).unwrap();
        println!(
            "[parity_apple] axpy(512): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
            rep_axpy.max_abs_diff, rep_axpy.max_rel_diff
        );
        assert!(rep_axpy.passed);

        let mut empty = Vec::<f32>::new();
        apple.axpy(2.0, &[], &mut empty).unwrap();
        apple.scal(2.0, &mut empty);
        assert_eq!(apple.dot(&[], &[]).unwrap(), 0.0);

        let mut s_cpu = y_init.clone();
        let mut s_apple = y_init;
        cpu.scal(-0.625, &mut s_cpu);
        let t0 = Instant::now();
        apple.scal(-0.625, &mut s_apple);
        let elapsed = t0.elapsed();
        let rep_scal = compare_f32_slices(&s_apple, &s_cpu, tol).unwrap();
        println!(
            "[parity_apple] scal(512): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
            rep_scal.max_abs_diff, rep_scal.max_rel_diff
        );
        assert!(rep_scal.passed);

        let dot_cpu = cpu.dot(&x_vec, &y_cpu).unwrap();
        let t0 = Instant::now();
        let dot_apple = apple.dot(&x_vec, &y_cpu).unwrap();
        let elapsed = t0.elapsed();
        let rep_dot = compare_f32_slices(&[dot_apple], &[dot_cpu], tol).unwrap();
        println!(
            "[parity_apple] dot(512): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
            rep_dot.max_abs_diff, rep_dot.max_rel_diff
        );
        assert!(rep_dot.passed);

        let mut rows_data = deterministic_vec(64 * 48, 401);
        rows_data[48..96].fill(0.0);
        let mat = Floats2d::from_vec(64, 48, rows_data).unwrap();
        let norms_cpu = cpu.row_norms_l2(&mat).unwrap();
        let t0 = Instant::now();
        let norms_apple = apple.row_norms_l2(&mat).unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(norms_apple.as_slice().unwrap()[1], 0.0);
        let rep_norms = compare_f32_slices(
            norms_apple.as_slice().unwrap(),
            norms_cpu.as_slice().unwrap(),
            tol,
        )
        .unwrap();
        println!(
            "[parity_apple] row_norms_l2(64x48): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
            rep_norms.max_abs_diff, rep_norms.max_rel_diff
        );
        assert!(rep_norms.passed);

        assert_eq!(
            apple.cosine_similarity(&[0.0; 16], &x_vec[..16]).unwrap(),
            0.0
        );
        assert_eq!(apple.cosine_similarity(&[], &[]).unwrap(), 0.0);
        let cos_cpu = cpu.cosine_similarity(&x_vec, &y_cpu).unwrap();
        let cos_apple = apple.cosine_similarity(&x_vec, &y_cpu).unwrap();
        assert!(
            (cos_cpu - cos_apple).abs() < 1e-4,
            "cosine_similarity mismatch: cpu={cos_cpu}, apple={cos_apple}"
        );
    }

    pub fn run_multithreaded_lock_free_safety() {
        let cpu = CpuOps::deterministic();
        let apple: Arc<dyn Ops> = create_apple_ops().expect("failed to create AppleOps");
        let tol = FloatTolerance::default();

        let a = Arc::new(Floats2d::from_vec(64, 64, deterministic_vec(64 * 64, 501)).unwrap());
        let b = Arc::new(Floats2d::from_vec(64, 32, deterministic_vec(64 * 32, 502)).unwrap());
        let expected = cpu.gemm(&a, &b, false, false).unwrap();

        let t0 = Instant::now();
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let ops_c = Arc::clone(&apple);
                let a_c = Arc::clone(&a);
                let b_c = Arc::clone(&b);
                thread::spawn(move || ops_c.gemm(&a_c, &b_c, false, false).unwrap())
            })
            .collect();
        for h in handles {
            let out = h.join().unwrap();
            let rep =
                compare_f32_slices(out.as_slice().unwrap(), expected.as_slice().unwrap(), tol)
                    .unwrap();
            assert!(rep.passed);
        }
        println!(
            "[parity_apple] 8-thread concurrent lock-free gemm(64x64x32): elapsed={:?}",
            t0.elapsed()
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Apple Silicon macOS with Accelerate.framework"]
fn parity_apple_cblas_kernels_vs_deterministic_cpu() {
    apple_parity_impl::run_cblas_kernels_parity();
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Apple Silicon macOS with Accelerate.framework"]
fn parity_apple_multithreaded_lock_free_safety() {
    apple_parity_impl::run_multithreaded_lock_free_safety();
}
