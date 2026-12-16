//! LLM backend implementations aligned with upstream `spacy_llm/models/` boundaries (`DQ-325`).
//!
//! - [`mock`]: deterministic offline [`mock::MockBackend`] included in the default build.
//! - [`rest`]: feature-independent HTTP transport and all 46 upstream REST `@llm_models` adapters
//!   (with synchronous `ureq` transport under `#[cfg(feature = "rest")]`).
//! - [`hf`]: neutral local Hugging Face generator abstraction, 6 upstream causal LM family specs,
//!   and optional `#[cfg(feature = "hf")]` `tokenizers`/`safetensors` directory validation.
//! - [`external`]: Rust-idiomatic [`external::ClosureBackend`] and [`external::ExternalBackendAdapter`]
//!   replacing Python-only `langchain` wrappers.

pub mod external;
pub mod hf;
pub mod mock;
pub mod rest;
