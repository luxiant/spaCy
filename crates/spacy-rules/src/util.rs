//! Layer 5 utility surface uniting `spacy_language::util` loaders and `spacy_core::util`
//! serialization helpers with Layer 5 `filter_spans` and `filter_match_spans` (`DQ-96`).

// DD:DQ-96 — Re-export spacy_language::util alongside filter_spans and filter_match_spans so spacy::util remains a single unified path.

pub use crate::matcher::{filter_match_spans, filter_spans};
pub use spacy_language::util::*;
