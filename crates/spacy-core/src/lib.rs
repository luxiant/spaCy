//! Core natural language processing domain layer for the Rust port of spaCy.
//!
//! This crate implements Layer 1 foundational domain symbols, attributes,
//! universal part-of-speech tags, lexeme records, and low-level serialization
//! helpers, as well as Layer 2 string interning, lexical attribute getters,
//! morphology, lookup tables, placeholder word vectors, and the shared `Vocab`.

#![deny(unsafe_code)]

// DD:DQ-28 — Integrate crates/spacy-core with unidirectional dependency on spacy-infra.

pub mod attrs;
pub mod lex_attrs;
pub mod lexeme;
pub mod lookups;
pub mod morphology;
pub mod parts_of_speech;
pub mod strings;
pub mod structs;
pub mod symbols;
pub mod typedefs;
pub mod util;
pub mod vectors;
pub mod vocab;

pub use attrs::AttrId;
pub use lex_attrs::LexAttrGetters;
pub use lexeme::Lexeme;
pub use lookups::{LookupKey, LookupValue, Lookups, Table};
pub use morphology::Morphology;
pub use parts_of_speech::Pos;
pub use strings::{StringStore, get_string_id, hash_string};
pub use structs::{DEFAULT_OOV_PROB, EMPTY_LEXEME, LexemeData, OOV_RANK};
pub use typedefs::{AttrT, FlagsT, HashId, SymbolId};
pub use vectors::Vectors;
pub use vocab::{Vocab, VocabOptions, WritingSystem};
