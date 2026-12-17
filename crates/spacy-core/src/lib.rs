//! Core linguistic data structures for `spacy-resf`.
//!
//! Provides domain symbols and attributes, universal part-of-speech tags
//! ([`Pos`]), thread-safe string interning ([`StringStore`]), lexical attribute
//! getters, morphology tables, lookup tables ([`Lookups`]), word vectors
//! ([`Vectors`]), shared [`Vocab`], and document/token containers ([`Doc`],
//! [`Token`], [`Span`], [`SpanGroup`], [`Retokenizer`], [`Underscore`],
//! [`AttrArray`], and [`DocBin`]).
//!
//! # Quick Start
//!
//! ```rust
//! use std::sync::Arc;
//! use spacy_core::{Doc, DocBin, Pos, Vocab};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let vocab = Arc::new(Vocab::new());
//! let mut doc = Doc::from_words(Arc::clone(&vocab), &["Cats", "sleep", "."], Some(&[true, false, false]))?;
//! if let Some(mut tok) = doc.token_mut(0) {
//!     tok.set_pos(Pos::Noun);
//! }
//! assert_eq!(doc.text(), "Cats sleep.");
//! assert_eq!(doc.get(0).map(|t| t.pos()), Some(Pos::Noun));
//!
//! let mut bin = DocBin::new();
//! bin.add(&doc)?;
//! let bytes = bin.to_bytes()?;
//! let restored = DocBin::from_bytes(&bytes)?.get_docs(vocab)?;
//! assert_eq!(restored[0].text(), "Cats sleep.");
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`attrs`], [`symbols`], [`parts_of_speech`], [`typedefs`] | Integer attribute IDs, symbol constants, [`Pos`] enum, and hash/flag aliases |
//! | [`strings`], [`lex_attrs`], [`lexeme`], [`structs`] | [`StringStore`], lexical predicates, [`Lexeme`], and compact token/lexeme records |
//! | [`morphology`], [`lookups`], [`vectors`], [`vocab`] | [`Morphology`], [`Lookups`]/[`Table`], dense and Floret [`Vectors`], and shared [`Vocab`] |
//! | [`tokens`] | [`Doc`], [`Token`], [`Span`], [`SpanGroup`], [`Retokenizer`], [`Underscore`], [`AttrArray`], and [`DocBin`] |
//! | [`util`] | Low-level serialization and file-path helpers |

#![deny(unsafe_code)]

// DD:DQ-28 — Integrate crates/spacy-core with unidirectional dependency on spacy-infra.
// DD:DQ-112 — Consume spacy-tensor unidirectionally from spacy-core.

pub mod attrs;
pub(crate) mod diag;
pub mod lex_attrs;
pub mod lexeme;
pub mod lookups;
pub mod morphology;
pub mod parts_of_speech;
pub mod strings;
pub mod structs;
pub mod symbols;
pub mod tokens;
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
pub use structs::{DEFAULT_OOV_PROB, EMPTY_LEXEME, LexemeData, OOV_RANK, TokenData};
pub use tokens::{
    AlignmentMode, AttrArray, Doc, DocBin, ExtValue, ExtensionRegistry, ExtensionSpec,
    ExtensionTarget, MorphAnalysis, Retokenizer, SetEntsDefault, Span, SpanGroup, SpanRecord,
    SplitHead, Token, TokenAttrValue, TokenMut, Underscore, UnderscoreMut, UserDataKey,
};
pub use typedefs::{AttrT, FlagsT, HashId, SymbolId};
pub use vectors::{FloretConfig, MostSimilarResult, Vectors, VectorsFindResult, VectorsMode};
pub use vocab::{Vocab, VocabOptions, WritingSystem};
