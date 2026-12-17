//! Domain-agnostic infrastructure primitives for `spacy-resf`.
//!
//! Replaces the lowest-level spaCy utility packages (`murmurhash`, `preshed`,
//! `srsly`, `catalogue`, `confection`, and standard Rust ownership in place of
//! `cymem`) without introducing NLP domain types. Every external codec crate is
//! isolated behind neutral Rust types and [`error::SpacyError`].
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_infra::config::{Config, ConfigValue};
//! use spacy_infra::hash::hash_string;
//! use spacy_infra::map::PreshMap;
//! use spacy_infra::registry::RegistryHub;
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let mut map = PreshMap::new();
//! let key = hash_string("spaCy");
//! map.insert(key, 42_i64);
//! assert_eq!(map.get(key), Some(&42_i64));
//!
//! let mut hub = RegistryHub::new();
//! hub.register("misc", "double.v1", |args| {
//!     let n = match args.get_value("n") {
//!         Some(ConfigValue::Int(v)) => *v,
//!         _ => return Err(spacy_infra::error::SpacyError::Config(String::from("missing n"))),
//!     };
//!     Ok(Box::new(n * 2))
//! })?;
//! let cfg = Config::from_str("[job]\n@misc = \"double.v1\"\nn = 21\n")?;
//! let resolved = cfg.resolve(&hub)?;
//! assert_eq!(resolved.get_object_as::<i64>("job")?, &42);
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`config`] | INI-like configuration parser, variable interpolation, and [`RegistryHub`](registry::RegistryHub) resolution |
//! | [`error`] | Unified [`SpacyError`](error::SpacyError) and [`Result`](error::Result) with upstream error-code support |
//! | [`hash`] | Deterministic 64-bit MurmurHash2/3 string and byte hashing |
//! | [`map`] | Deterministic pre-hashed map (`PreshMap`) keyed by `u64` |
//! | [`registry`] | Typed [`Registry`](registry::Registry) and multi-namespace [`RegistryHub`](registry::RegistryHub) |
//! | [`serde`] | Bounded JSON, JSONL, MessagePack, YAML, and zlib codecs |

#![deny(unsafe_code)]

// DD:DQ-4 — Consolidate all infra-arc foundation modules under spacy-infra.
// DD:DQ-9 — Rely on standard Rust ownership (Vec, Box, Arc) instead of a custom cymem pool.

pub mod config;
pub mod error;
pub mod hash;
pub mod map;
pub mod registry;
pub mod serde;
