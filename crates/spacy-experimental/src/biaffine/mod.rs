//! Modular Biaffine dependency parser components and Chu-Liu-Edmonds MST decoder
//! (`DQ-269`~`DQ-271`).
//!
//! - [`mst`]: Pure safe Rust Chu-Liu-Edmonds directed maximum spanning tree decoder.
//! - [`arc_predicter`]: [`ArcPredicter`] (`experimental_arc_predicter`) predicting token heads via
//!   `spacy-experimental.PairwiseBilinear.v1` + MST decoding.
//! - [`arc_labeler`]: [`ArcLabeler`] (`experimental_arc_labeler`) labeling `(head, dependent)`
//!   arcs via `spacy-experimental.Bilinear.v1`.

pub mod arc_labeler;
pub mod arc_predicter;
pub mod mst;

pub use arc_labeler::{
    ArcLabeler, arc_labeler_factory_meta, build_default_arc_labeler_model,
    register_arc_labeler_factory,
};
pub use arc_predicter::{
    ArcPredicter, arc_predicter_factory_meta, build_default_arc_predicter_model,
    register_arc_predicter_factory,
};
pub use mst::{chu_liu_edmonds, mst_decode};
