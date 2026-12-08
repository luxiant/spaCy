//! Foundational, domain-agnostic infrastructure primitives for the Rust port of spaCy.
//!
//! This crate replaces the lowest-level Explosion ecosystem utilities
//! (`murmurhash`, `preshed`, `srsly`, `catalogue`, `confection`, and standard
//! Rust ownership in place of `cymem`) without introducing any natural language
//! processing domain concepts.

#![deny(unsafe_code)]

// DD:DQ-4 — Consolidate all infra-arc foundation modules under spacy-infra.
// DD:DQ-9 — Rely on standard Rust ownership (Vec, Box, Arc) instead of a custom cymem pool.

pub mod config;
pub mod error;
pub mod hash;
pub mod map;
pub mod registry;
pub mod serde;
