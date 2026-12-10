//! Lightweight pure safe Rust `thinc` core: deterministic PRNG, `Model`/`LayerOp`/`Backprop`,
//! wire-compatible MessagePack serialization, `gradcheck`, core neural layers, and combinators
//! (`DQ-125`, `DQ-127`~`DQ-130`).

pub mod combinators;
pub mod gradcheck;
pub mod layers;
pub mod model;
pub mod random;
pub mod serialize;

pub use combinators::{
    add, chain, clone_layer, concatenate, map_list, residual, tuplify, with_array, with_flatten,
    with_getitem, with_list, with_padded, with_ragged,
};
pub use gradcheck::{
    DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, GradCheckReport, check_model_grads,
    check_softmax_ce_grads,
};
pub use layers::{
    array2list, dropout, embed, expand_window, hash_embed, ints_getitem, layernorm, linear,
    linear_with_init, list2array, list2padded, list2ragged, logistic, maxout, mish, noop,
    padded2list, parametric_attention, parametric_attention_v2, precomputable_affine, ragged2list,
    reduce_first, reduce_last, reduce_max, reduce_mean, reduce_sum, relu, resizable,
    sigmoid_activation, softmax, softmax_activation, softmax_v2, sparse_linear, sparse_linear_v2,
    static_vectors,
};
pub use model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
pub use random::{Initializer, Rng};
