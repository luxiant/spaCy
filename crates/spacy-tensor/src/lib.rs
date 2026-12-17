//! Deterministic dense, ragged, and padded tensor types, wire-compatible
//! `msgpack_numpy` and `.npy` codecs, object-safe linear algebra operations
//! ([`Ops`]), and numerical parity helpers for `spacy-resf`.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Pure safe Rust CPU backend ([`CpuOps`]) using `faer` with zero FFI |
//! | `cuda` | No | Optional NVIDIA CUDA backend (`CudaOps`) via dynamic `cudarc` loading |
//! | `apple-accelerate` | No | Optional macOS Apple Accelerate CBLAS/AMX backend (`AppleOps`) |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_tensor::{CpuOps, Floats2d, Ops};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let ops = CpuOps::new();
//! let a = Floats2d::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
//! let b = Floats2d::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
//! let c = ops.gemm(&a, &b, false, false)?;
//! assert_eq!(c.as_slice()?, &[19.0, 22.0, 43.0, 50.0]);
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`mod@array`] | Dense 1D–4D arrays (`Floats1d`–`4d`, `Ints1d`–`4d`, `Uints2d`), [`Ragged`], and [`Padded`] |
//! | [`ops`] | Object-safe [`Ops`] trait, [`CpuOps`], and [`prefer_gpu`]/[`require_gpu`]/[`require_cpu`] selectors |
//! | [`msgpack_numpy`] | Wire-compatible `msgpack-numpy` binary serialization |
//! | [`npy`] | NumPy `.npy` v1.0/v2.0 reader and writer |
//! | [`parity`] | Numerical tolerance comparators (`allclose_f32`, `compare_f32_slices`) |
//! | `cuda` *(feature `cuda`)* | Optional CUDA GPU [`Ops`] implementation |
//! | `apple` *(feature `apple-accelerate`)* | Optional Apple Accelerate [`Ops`] implementation |

#![deny(unsafe_code)]

// DD:DQ-112 — Integrate crates/spacy-tensor with unidirectional dependency on spacy-infra and #![deny(unsafe_code)].
// DD:DQ-160 — Host optional default-off cuda and apple-accelerate features directly in spacy-tensor.
// DD:DQ-161 — Maintain crate-root #![deny(unsafe_code)] while isolating optional accelerator FFI inside feature-gated modules.
// DD:F-2 — Keep public exports free of external crate types (faer, cudarc, rmp-serde, serde internals).

#[cfg(feature = "apple-accelerate")]
pub mod apple;
pub mod array;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod msgpack_numpy;
pub mod npy;
pub mod ops;
pub mod parity;

#[cfg(feature = "apple-accelerate")]
pub use apple::AppleOps;
pub use array::{
    Array1d, Array2d, Array3d, Array4d, DType, DeviceId, Floats1d, Floats2d, Floats3d, Floats4d,
    Ints1d, Ints2d, Ints3d, Ints4d, NdArray, Padded, Ragged, Uints2d,
};
#[cfg(feature = "cuda")]
pub use cuda::CudaOps;
pub use msgpack_numpy::{
    MsgpackNdArray, dumps_floats1d, dumps_floats2d, dumps_ndarray, loads_floats1d, loads_floats2d,
    loads_ndarray,
};
pub use npy::{
    read_floats2d_npy, read_floats2d_npy_file, write_floats2d_npy, write_floats2d_npy_file,
};
pub use ops::{
    BackendKind, CpuOps, LAYERNORM_DEFAULT_EPS, LayerNormGrads, MISH_DEFAULT_THRESHOLD, Ops,
    SIGMOID_CLIP_BOUND, TopKRows, create_apple_ops, create_cuda_ops, cuda_device_count,
    default_cpu_ops, is_apple_accelerate_available, is_cuda_available, is_gpu_available,
    prefer_gpu, require_cpu, require_gpu,
};
pub use parity::{
    FloatTolerance, ParityReport, allclose_f32, compare_f32_slices, max_abs_diff_f32,
    max_rel_diff_f32,
};
