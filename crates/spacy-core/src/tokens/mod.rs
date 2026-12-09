//! Layer 3 document, token, span, morphological analysis, span group, retokenizer,
//! custom extension (`Underscore`), and binary serialization (`DocBin`, `AttrArray`) modules.

// DD:DQ-43 — Organize Layer 3 under spacy_core::tokens with 8 submodules and direct re-exports.

pub mod doc;
pub mod morphanalysis;
pub mod retokenize;
pub mod serialize;
pub mod span;
pub mod span_group;
pub mod token;
pub mod underscore;

pub use doc::{AlignmentMode, Doc, DocIter, SetEntsDefault};
pub use morphanalysis::MorphAnalysis;
pub use retokenize::{Retokenizer, SplitHead, TokenAttrValue};
pub use serialize::{AttrArray, DEFAULT_DOCBIN_ATTRS, DOCBIN_VERSION, DocBin};
pub use span::{Span, SpanIter};
pub use span_group::{SpanGroup, SpanRecord};
pub use token::{Token, TokenMut};
pub use underscore::{
    ExtGetter, ExtMethod, ExtObject, ExtObjectMut, ExtSetter, ExtValue, ExtensionRegistry,
    ExtensionSpec, ExtensionTarget, Underscore, UnderscoreMut, UserDataKey,
};
