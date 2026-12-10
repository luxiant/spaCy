//! Tensor primitives, wire-compatible `msgpack_numpy` and `.npy` codecs,
//! object-safe linear algebra operations (`Ops`), and numerical parity testing
//! for the Rust port of spaCy.

#![deny(unsafe_code)]

// DD:DQ-112 — Integrate crates/spacy-tensor with unidirectional dependency on spacy-infra and #![deny(unsafe_code)].
// DD:F-2 — Keep public exports free of external crate types (faer, rmp-serde, serde internals).

pub mod array;
pub mod msgpack_numpy;
pub mod npy;
pub mod ops;
pub mod parity;

pub use array::{
    Array1d, Array2d, Array3d, Array4d, DType, DeviceId, Floats1d, Floats2d, Floats3d, Floats4d,
    Ints1d, Ints2d, Ints3d, Ints4d, NdArray, Padded, Ragged, Uints2d,
};
pub use msgpack_numpy::{
    MsgpackNdArray, dumps_floats1d, dumps_floats2d, dumps_ndarray, loads_floats1d, loads_floats2d,
    loads_ndarray,
};
pub use npy::{
    read_floats2d_npy, read_floats2d_npy_file, write_floats2d_npy, write_floats2d_npy_file,
};
pub use ops::{
    BackendKind, CpuOps, LAYERNORM_DEFAULT_EPS, LayerNormGrads, MISH_DEFAULT_THRESHOLD, Ops,
    SIGMOID_CLIP_BOUND, TopKRows, default_cpu_ops,
};
pub use parity::{
    FloatTolerance, ParityReport, allclose_f32, compare_f32_slices, max_abs_diff_f32,
    max_rel_diff_f32,
};
