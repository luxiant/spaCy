//! Optional Apple Silicon Accelerate [`Ops`] backend using direct macOS `Accelerate.framework`
//! CBLAS linkage without external binding crates (`DQ-161`, `DQ-166`, `DQ-167`, `DQ-168`).
//!
//! On non-macOS targets, the framework link is omitted and [`AppleOps::new`] returns an explicit
//! platform-unsupported [`SpacyError::Tensor`], enabling warning-free feature compilation and error
//! path verification on Linux amd64 CI.

use spacy_infra::error::{Result, SpacyError};

use crate::array::{DeviceId, Floats1d, Floats2d};
use crate::ops::{BackendKind, CpuOps, Ops, ensure_host_device};

// DD:DQ-161 — Keep crate-level #![deny(unsafe_code)] and isolate Apple Accelerate CBLAS FFI under #[cfg(all(feature = "apple-accelerate", target_os = "macos"))].
// DD:DQ-166 — Link Accelerate.framework directly with core::ffi::c_int CBLAS 5-symbol declarations and zero new external crates.
// DD:DQ-167 — Implement lock-free Send+Sync immutable AppleOps reporting BackendKind::AppleAccelerate and DeviceId::Cpu.
// DD:DQ-168 — Accelerate gemm, gemm_into, axpy, scal, dot, row_norms_l2, and cosine_similarity with 4-stage FFI safety guards and zero-copy CpuOps delegation.

#[cfg(target_os = "macos")]
mod macos_cblas {
    use core::ffi::c_int;

    use spacy_infra::error::{Result, SpacyError};

    use crate::array::{Floats1d, Floats2d};
    use crate::ops::{ensure_host_device, validate_gemm_shapes};

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    // SAFETY: These five CBLAS symbols are part of macOS's system `Accelerate.framework` ABI
    // with `core::ffi::c_int` matching C `int` and `f32` matching C `float`. All call sites
    // validate pointers, lengths, strides, and `c_int` bounds prior to invocation.
    #[allow(unsafe_code)]
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );

        fn cblas_saxpy(n: c_int, alpha: f32, x: *const f32, incx: c_int, y: *mut f32, incy: c_int);

        fn cblas_sscal(n: c_int, alpha: f32, x: *mut f32, incx: c_int);

        fn cblas_sdot(n: c_int, x: *const f32, incx: c_int, y: *const f32, incy: c_int) -> f32;

        fn cblas_snrm2(n: c_int, x: *const f32, incx: c_int) -> f32;
    }

    fn checked_c_int(label: &str, value: usize) -> Result<c_int> {
        c_int::try_from(value).map_err(|_| {
            SpacyError::Tensor(format!(
                "Apple Accelerate CBLAS dimension '{label}' ({value}) exceeds c_int::MAX"
            ))
        })
    }

    #[allow(unsafe_code)]
    pub(super) fn sgemm_into(
        x: &Floats2d,
        y: &Floats2d,
        out: &mut Floats2d,
        trans1: bool,
        trans2: bool,
    ) -> Result<()> {
        // Stage 1: validate host CPU residency (reject DeviceId::Cuda(_)).
        ensure_host_device("AppleOps::gemm_into", x.device())?;
        ensure_host_device("AppleOps::gemm_into", y.device())?;
        ensure_host_device("AppleOps::gemm_into", out.device())?;

        // Stage 2: validate matrix shapes, strides, and backing slice lengths.
        let (m, k, n) = validate_gemm_shapes(x, y, out, trans1, trans2)?;
        let xs = x.as_slice()?;
        let ys = y.as_slice()?;
        let out_slice = out.as_mut_slice()?;
        let lda_usize = x.ncols();
        let ldb_usize = y.ncols();
        let ldc_usize = out.ncols();
        if xs.len() != x.nrows().saturating_mul(lda_usize)
            || ys.len() != y.nrows().saturating_mul(ldb_usize)
            || out_slice.len() != m.saturating_mul(ldc_usize)
        {
            return Err(SpacyError::Tensor(String::from(
                "AppleOps::gemm_into slice length does not match matrix dimensions",
            )));
        }

        // Stage 4: zero-length safe Rust fast path before FFI entry.
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            out_slice.fill(0.0);
            return Ok(());
        }

        // Stage 3: reject c_int dimension/stride overflows.
        let m_i = checked_c_int("m", m)?;
        let n_i = checked_c_int("n", n)?;
        let k_i = checked_c_int("k", k)?;
        let lda_i = checked_c_int("lda", lda_usize)?;
        let ldb_i = checked_c_int("ldb", ldb_usize)?;
        let ldc_i = checked_c_int("ldc", ldc_usize)?;

        let ta = if trans1 { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let tb = if trans2 { CBLAS_TRANS } else { CBLAS_NO_TRANS };

        // SAFETY: All three tensors are host-resident (`DeviceId::Cpu`), shapes and row-major
        // leading dimensions were validated against contiguous Rust slice lengths, `m, n, k > 0`
        // and all `c_int` bounds were checked, and `out_slice` is exclusively mutably borrowed so
        // it cannot alias `xs` or `ys`.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                ta,
                tb,
                m_i,
                n_i,
                k_i,
                1.0_f32,
                xs.as_ptr(),
                lda_i,
                ys.as_ptr(),
                ldb_i,
                0.0_f32,
                out_slice.as_mut_ptr(),
                ldc_i,
            );
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    pub(super) fn saxpy(alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != y.len() {
            return Err(SpacyError::Tensor(format!(
                "axpy length mismatch: x has {} elements, y has {}",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let n = checked_c_int("axpy len", x.len())?;

        // SAFETY: `x` and `y` are valid non-empty host slices of equal length `n` (`n <= c_int::MAX`)
        // with unit stride, and Rust's borrow checker guarantees `y` does not alias `x`.
        unsafe {
            cblas_saxpy(n, alpha, x.as_ptr(), 1, y.as_mut_ptr(), 1);
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    pub(super) fn sscal(alpha: f32, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        // Chunk safely by `c_int::MAX` so `scal` never overflows or panics.
        for chunk in x.chunks_mut(c_int::MAX as usize) {
            let n = chunk.len() as c_int;
            // SAFETY: `chunk` is a valid non-empty exclusively borrowed host slice of length `n`
            // (`1 <= n <= c_int::MAX`) with unit stride.
            unsafe {
                cblas_sscal(n, alpha, chunk.as_mut_ptr(), 1);
            }
        }
    }

    #[allow(unsafe_code)]
    pub(super) fn sdot(x: &[f32], y: &[f32]) -> Result<f32> {
        if x.len() != y.len() {
            return Err(SpacyError::Tensor(format!(
                "dot length mismatch: x has {} elements, y has {}",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Ok(0.0);
        }
        let n = checked_c_int("dot len", x.len())?;

        // SAFETY: `x` and `y` are valid non-empty host slices of equal length `n` (`n <= c_int::MAX`)
        // read immutably with unit stride.
        Ok(unsafe { cblas_sdot(n, x.as_ptr(), 1, y.as_ptr(), 1) })
    }

    #[allow(unsafe_code)]
    pub(super) fn snrm2(x: &[f32]) -> Result<f32> {
        if x.is_empty() {
            return Ok(0.0);
        }
        let n = checked_c_int("nrm2 len", x.len())?;

        // SAFETY: `x` is a valid non-empty host slice of length `n` (`n <= c_int::MAX`) read
        // immutably with unit stride.
        Ok(unsafe { cblas_snrm2(n, x.as_ptr(), 1) })
    }

    pub(super) fn row_norms_l2(x: &Floats2d) -> Result<Floats1d> {
        ensure_host_device("AppleOps::row_norms_l2", x.device())?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        if nrows == 0 {
            return Ok(Floats1d::zeros(0));
        }
        if ncols == 0 {
            return Ok(Floats1d::zeros(nrows));
        }
        let mut norms = Vec::with_capacity(nrows);
        for r in 0..nrows {
            let row = x
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("row index out of bounds")))?;
            let norm = snrm2(row)?;
            norms.push(if norm == 0.0 { 0.0_f32 } else { norm });
        }
        Ok(Floats1d::from_vec(norms))
    }

    pub(super) fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(SpacyError::Tensor(format!(
                "cosine_similarity length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        if a.is_empty() {
            return Ok(0.0);
        }
        let norm_a = snrm2(a)?;
        let norm_b = snrm2(b)?;
        if norm_a == 0.0 || norm_b == 0.0 {
            return Ok(0.0);
        }
        let dot = sdot(a, b)?;
        Ok(f64::from(dot) / (f64::from(norm_a) * f64::from(norm_b)))
    }
}

pub(crate) const fn is_apple_accelerate_available_impl() -> bool {
    cfg!(target_os = "macos")
}

/// Optional Apple Silicon Accelerate [`Ops`] backend (`DQ-166`, `DQ-167`, `DQ-168`).
///
/// Immutable and lock-free (`Send + Sync`), operating directly on unified host memory
/// (`DeviceId::Cpu`) via macOS `Accelerate.framework` CBLAS and delegating all remaining
/// neural/transition kernels zero-copy to [`CpuOps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppleOps {
    cpu: CpuOps,
}

impl AppleOps {
    /// Construct an [`AppleOps`] backend on macOS, or return [`SpacyError::Tensor`] on non-macOS targets (`DQ-166`, `DQ-167`).
    pub fn new() -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self { cpu: CpuOps::new() })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(SpacyError::Tensor(String::from(
                "Apple Accelerate backend is only supported on macOS",
            )))
        }
    }
}

impl Ops for AppleOps {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::AppleAccelerate
    }

    fn device(&self) -> DeviceId {
        DeviceId::Cpu
    }

    fn gemm_into(
        &self,
        x: &Floats2d,
        y: &Floats2d,
        out: &mut Floats2d,
        trans1: bool,
        trans2: bool,
    ) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            macos_cblas::sgemm_into(x, y, out, trans1, trans2)
        }
        #[cfg(not(target_os = "macos"))]
        {
            ensure_host_device("AppleOps::gemm_into", x.device())?;
            ensure_host_device("AppleOps::gemm_into", y.device())?;
            ensure_host_device("AppleOps::gemm_into", out.device())?;
            self.cpu.gemm_into(x, y, out, trans1, trans2)
        }
    }

    fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            macos_cblas::saxpy(alpha, x, y)
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.cpu.axpy(alpha, x, y)
        }
    }

    fn scal(&self, alpha: f32, x: &mut [f32]) {
        #[cfg(target_os = "macos")]
        {
            macos_cblas::sscal(alpha, x);
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.cpu.scal(alpha, x);
        }
    }

    fn dot(&self, x: &[f32], y: &[f32]) -> Result<f32> {
        #[cfg(target_os = "macos")]
        {
            macos_cblas::sdot(x, y)
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.cpu.dot(x, y)
        }
    }

    fn row_norms_l2(&self, x: &Floats2d) -> Result<Floats1d> {
        #[cfg(target_os = "macos")]
        {
            macos_cblas::row_norms_l2(x)
        }
        #[cfg(not(target_os = "macos"))]
        {
            ensure_host_device("AppleOps::row_norms_l2", x.device())?;
            self.cpu.row_norms_l2(x)
        }
    }

    fn cosine_similarity(&self, a: &[f32], b: &[f32]) -> Result<f64> {
        #[cfg(target_os = "macos")]
        {
            macos_cblas::cosine_similarity(a, b)
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.cpu.cosine_similarity(a, b)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{create_apple_ops, is_apple_accelerate_available, prefer_gpu, require_gpu};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn apple_ops_is_send_and_sync_and_platform_guards_behave_correctly() {
        assert_send_sync::<AppleOps>();

        #[cfg(not(target_os = "macos"))]
        {
            assert!(!is_apple_accelerate_available());
            assert!(matches!(AppleOps::new(), Err(SpacyError::Tensor(_))));
            assert!(matches!(create_apple_ops(), Err(SpacyError::Tensor(_))));
            if !crate::ops::is_cuda_available() {
                assert!(matches!(require_gpu(0), Err(SpacyError::Tensor(_))));
                let fallback = prefer_gpu(0);
                assert_eq!(fallback.backend_kind(), BackendKind::Cpu);
                assert!(!fallback.is_accelerated());
            }
        }

        #[cfg(target_os = "macos")]
        {
            assert!(is_apple_accelerate_available());
            let ops = AppleOps::new().unwrap();
            assert_eq!(ops.backend_kind(), BackendKind::AppleAccelerate);
            assert_eq!(ops.device(), DeviceId::Cpu);
            assert!(ops.is_accelerated());
            let dyn_ops = create_apple_ops().unwrap();
            assert_eq!(dyn_ops.backend_kind(), BackendKind::AppleAccelerate);
        }
    }
}
