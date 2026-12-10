//! Community hardware parity suite for NVIDIA CUDA (`CudaOps`) vs `CpuOps::deterministic()` (`DQ-173`).
//!
//! Run on an NVIDIA CUDA-capable machine with:
//! ```text
//! cargo test --release -p spacy-tensor --features cuda --test parity_cuda -- --ignored --nocapture
//! ```

#![cfg(feature = "cuda")]

use std::sync::Arc;
use std::thread;
use std::time::Instant;

use spacy_infra::error::SpacyError;
use spacy_tensor::parity::{FloatTolerance, compare_f32_slices};
use spacy_tensor::{
    BackendKind, CpuOps, CudaOps, DeviceId, Floats1d, Floats2d, Ops, create_cuda_ops,
    cuda_device_count, is_cuda_available,
};

// DD:DQ-173 — Community hardware parity suite for CudaOps vs CpuOps::deterministic().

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

#[test]
#[ignore = "requires NVIDIA CUDA driver and GPU hardware"]
fn parity_cuda_blas_kernels_vs_deterministic_cpu() {
    assert!(
        is_cuda_available(),
        "CUDA driver/device must be available to run parity_cuda"
    );
    assert!(cuda_device_count() >= 1);

    let cpu = CpuOps::deterministic();
    let cuda = CudaOps::new(0).expect("failed to initialize CudaOps(0)");
    assert_eq!(cuda.backend_kind(), BackendKind::Cuda);
    assert_eq!(cuda.device(), DeviceId::Cuda(0));
    assert!(cuda.is_accelerated());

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
            deterministic_vec(a_rows * a_cols, 10 + idx as u64),
        )
        .unwrap();
        let b = Floats2d::from_vec(
            b_rows,
            b_cols,
            deterministic_vec(b_rows * b_cols, 100 + idx as u64),
        )
        .unwrap();

        let ref_c = cpu.gemm(&a, &b, t1, t2).unwrap();
        let t0 = Instant::now();
        let got_c = cuda.gemm(&a, &b, t1, t2).unwrap();
        let elapsed = t0.elapsed();

        assert_eq!(got_c.device(), DeviceId::Cpu);
        let rep =
            compare_f32_slices(got_c.as_slice().unwrap(), ref_c.as_slice().unwrap(), tol).unwrap();
        println!(
            "[parity_cuda] gemm {label}: max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
            rep.max_abs_diff, rep.max_rel_diff
        );
        assert!(rep.passed, "gemm {label} parity failed: {rep:?}");

        let mut out_into = Floats2d::zeros(m, n).unwrap();
        cuda.gemm_into(&a, &b, &mut out_into, t1, t2).unwrap();
        let rep_into =
            compare_f32_slices(out_into.as_slice().unwrap(), ref_c.as_slice().unwrap(), tol)
                .unwrap();
        assert!(
            rep_into.passed,
            "gemm_into {label} parity failed: {rep_into:?}"
        );
    }

    // Vector BLAS operations: axpy, scal, dot, row_norms_l2, cosine_similarity.
    let x_vec = deterministic_vec(512, 701);
    let y_init = deterministic_vec(512, 702);

    let mut y_cpu = y_init.clone();
    let mut y_cuda = y_init.clone();
    cpu.axpy(1.375, &x_vec, &mut y_cpu).unwrap();
    let t0 = Instant::now();
    cuda.axpy(1.375, &x_vec, &mut y_cuda).unwrap();
    let elapsed = t0.elapsed();
    let rep_axpy = compare_f32_slices(&y_cuda, &y_cpu, tol).unwrap();
    println!(
        "[parity_cuda] axpy(512): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
        rep_axpy.max_abs_diff, rep_axpy.max_rel_diff
    );
    assert!(rep_axpy.passed);

    let mut s_cpu = y_init.clone();
    let mut s_cuda = y_init;
    cpu.scal(-0.625, &mut s_cpu);
    let t0 = Instant::now();
    cuda.scal(-0.625, &mut s_cuda);
    let elapsed = t0.elapsed();
    let rep_scal = compare_f32_slices(&s_cuda, &s_cpu, tol).unwrap();
    println!(
        "[parity_cuda] scal(512): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
        rep_scal.max_abs_diff, rep_scal.max_rel_diff
    );
    assert!(rep_scal.passed);

    let dot_cpu = cpu.dot(&x_vec, &y_cpu).unwrap();
    let t0 = Instant::now();
    let dot_cuda = cuda.dot(&x_vec, &y_cpu).unwrap();
    let elapsed = t0.elapsed();
    let rep_dot = compare_f32_slices(&[dot_cuda], &[dot_cpu], tol).unwrap();
    println!(
        "[parity_cuda] dot(512): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
        rep_dot.max_abs_diff, rep_dot.max_rel_diff
    );
    assert!(rep_dot.passed);

    let mut rows_data = deterministic_vec(64 * 48, 801);
    rows_data[48..96].fill(0.0); // explicit zero-norm row
    let mat = Floats2d::from_vec(64, 48, rows_data).unwrap();
    let norms_cpu = cpu.row_norms_l2(&mat).unwrap();
    let t0 = Instant::now();
    let norms_cuda = cuda.row_norms_l2(&mat).unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(norms_cuda.as_slice().unwrap()[1], 0.0);
    let rep_norms = compare_f32_slices(
        norms_cuda.as_slice().unwrap(),
        norms_cpu.as_slice().unwrap(),
        tol,
    )
    .unwrap();
    println!(
        "[parity_cuda] row_norms_l2(64x48): max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
        rep_norms.max_abs_diff, rep_norms.max_rel_diff
    );
    assert!(rep_norms.passed);

    assert_eq!(
        cuda.cosine_similarity(&[0.0; 16], &x_vec[..16]).unwrap(),
        0.0
    );
    assert_eq!(cuda.cosine_similarity(&[], &[]).unwrap(), 0.0);
    let cos_cpu = cpu.cosine_similarity(&x_vec, &y_cpu).unwrap();
    let cos_cuda = cuda.cosine_similarity(&x_vec, &y_cpu).unwrap();
    assert!(
        (cos_cpu - cos_cuda).abs() < 1e-4,
        "cosine_similarity mismatch: cpu={cos_cpu}, cuda={cos_cuda}"
    );
}

#[test]
#[ignore = "requires NVIDIA CUDA driver and GPU hardware"]
fn parity_cuda_device_residency_guards_and_multithreaded_safety() {
    let cpu = CpuOps::deterministic();
    let cuda: Arc<dyn Ops> = create_cuda_ops(0).expect("failed to create CudaOps(0)");
    let tol = FloatTolerance::default();

    let a_host = Floats2d::from_vec(24, 32, deterministic_vec(24 * 32, 901)).unwrap();
    let b_host = Floats2d::from_vec(32, 16, deterministic_vec(32 * 16, 902)).unwrap();
    let v_host = Floats1d::from_vec(deterministic_vec(16, 903));

    // Explicit host -> device -> host lossless roundtrip.
    let a_dev = cuda.to_device_f32(&a_host).unwrap();
    let b_dev = cuda.to_device_f32(&b_host).unwrap();
    let v_dev = cuda.to_device_f32_1d(&v_host).unwrap();
    assert_eq!(a_dev.device(), DeviceId::Cuda(0));
    assert!(!a_dev.is_host());
    assert_eq!(cuda.to_host_f32(&a_dev).unwrap(), a_host);
    assert_eq!(cuda.to_host_f32_1d(&v_dev).unwrap(), v_host);

    // Direct host slice access on CUDA tensor must fail without hidden DtoH copy.
    assert!(matches!(a_dev.as_slice(), Err(SpacyError::Tensor(_))));
    let mut a_dev_mut = a_dev.clone();
    assert!(matches!(
        a_dev_mut.as_mut_slice(),
        Err(SpacyError::Tensor(_))
    ));
    assert!(a_dev.row(0).is_none());

    // Mixed-device inputs must fail with SpacyError::Tensor.
    assert!(matches!(
        cuda.gemm(&a_dev, &b_host, false, false),
        Err(SpacyError::Tensor(_))
    ));
    assert!(matches!(
        cpu.gemm(&a_dev, &b_dev, false, false),
        Err(SpacyError::Tensor(_))
    ));

    // Device-resident computation preserves DeviceId::Cuda(0) residency.
    let t0 = Instant::now();
    let c_dev = cuda.gemm(&a_dev, &b_dev, false, false).unwrap();
    let c_bias_dev = cuda.add_bias_rows(&c_dev, &v_dev).unwrap();
    let c_relu_dev = cuda.relu(&c_bias_dev).unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(c_dev.device(), DeviceId::Cuda(0));
    assert_eq!(c_relu_dev.device(), DeviceId::Cuda(0));

    let c_ref = cpu
        .relu(
            &cpu.add_bias_rows(&cpu.gemm(&a_host, &b_host, false, false).unwrap(), &v_host)
                .unwrap(),
        )
        .unwrap();
    let c_back = cuda.to_host_f32(&c_relu_dev).unwrap();
    let rep =
        compare_f32_slices(c_back.as_slice().unwrap(), c_ref.as_slice().unwrap(), tol).unwrap();
    println!(
        "[parity_cuda] device-resident gemm+bias+relu: max_abs={:.3e}, max_rel={:.3e}, elapsed={elapsed:?}",
        rep.max_abs_diff, rep.max_rel_diff
    );
    assert!(rep.passed);

    // Concurrent Arc<dyn Ops> execution across 4 threads.
    let shared_a = Arc::new(a_host);
    let shared_b = Arc::new(b_host);
    let ref_gemm = cpu.gemm(&shared_a, &shared_b, false, false).unwrap();
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let ops_c = Arc::clone(&cuda);
            let a_c = Arc::clone(&shared_a);
            let b_c = Arc::clone(&shared_b);
            thread::spawn(move || ops_c.gemm(&a_c, &b_c, false, false).unwrap())
        })
        .collect();
    for h in handles {
        let out = h.join().unwrap();
        let r =
            compare_f32_slices(out.as_slice().unwrap(), ref_gemm.as_slice().unwrap(), tol).unwrap();
        assert!(r.passed);
    }
}
