//! Community multilingual pipeline metadata registry, pure safe Rust FIPS 180-4
//! SHA-256 verifier, explicit registry builders, and model loader adapters for
//! `spacy-resf`.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Pure MIT [`CommunityRegistry`], [`RegistryFilter`], and [`Sha256Hasher`] without external segmenters |
//! | `segmenter` | No | Enables the optional `morpheme_segmentation` bridge behind `SpacyError` |
//! | `bundled-dicts` | No | Enables `segmenter` plus embedded lexicons for dictionary-backed languages |
//! | `lang-<iso>` | No | Enables one of the 13 target community languages (`bg`, `cs`, `sk`, `la`, `hu`, `tr`, `fa`, `tl`, `id`, `th`, `vi`, `ar`, `ur`) |
//! | `community-mirrored` | No | Enables the 9 mirrored community language features (`bg`, `cs`, `sk`, `la`, `hu`, `tr`, `fa`, `tl`, `id`) |
//! | `community-cleanroom` | No | Enables the 4 clean-room community language features (`th`, `vi`, `ar`, `ur`) |
//! | `all-community-languages` | No | Enables all 13 target community language features |
//! | `all-segmenter-languages` | No | Enables all 60 active language codes and `bundled-dicts` in `morpheme_segmentation` |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_community_pipeline::{CommunityRegistry, RegistryFilter, sha256_hex};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let registry = CommunityRegistry::bundled_snapshot()?;
//! let matches = registry.filter(&RegistryFilter::new().with_commercial_only(true));
//! assert!(matches.len() <= registry.models().len());
//!
//! assert_eq!(
//!     sha256_hex(b"abc"),
//!     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
//! );
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-371 — Isolate spacy-resf-community-pipeline as the 19th MIT satellite crate with unidirectional core dependencies.
// DD:DQ-372 — Keep default = [] purely MIT and gate morpheme_segmentation v1.1.0 behind optional features.
// DD:DQ-373 — Hide all morpheme_segmentation types from the public API surface.
// DD:DQ-388 — Publish spacy-resf-community-pipeline 1.0.0 with offline-compatible docs.rs default feature metadata.
// DD:F-2 — Maintain strict external crate type and error isolation behind SpacyError.

pub mod index;
pub mod loader;
pub mod registry;
pub mod sha256;

pub use index::{
    CommunityModelEntry, CommunityRegistry, EXPECTED_REGISTRY_SCHEMA_VERSION,
    MAX_ARCHIVE_SIZE_BYTES, MAX_REGISTRY_BYTES, MirrorSpec, ModelOrigin, ModelProvenance,
    RegistryFilter, RuntimeTier, SegmentationGranularity, TokenizerArchetype, TokenizerBackend,
    TokenizerKind,
};
pub use loader::{
    CommunityLoadOptions, blank_community, load_community_model, load_community_model_with_options,
};
pub use registry::{
    COMMUNITY_TARGET_LANGUAGES, SEGMENTER_TOKENIZER_FACTORY_NAME, community_language_registry,
    community_registry_hub, enabled_community_languages, is_community_language_enabled,
    register_community_languages, register_community_registries,
};
pub use sha256::{Sha256Hasher, sha256_hex, sha256_reader};
