//! Top-level facade crate for the Rust port of spaCy.
//!
//! This crate re-exports the public API surfaces of internal workspace crates
//! so downstream users can depend on a single `spacy` package.

#![deny(unsafe_code)]

// DD:DQ-1 — Re-export internal crate surfaces through the top-level spacy facade.
// DD:DQ-4 — Root package serves as both workspace root and spacy library facade.
// DD:F-2 — Keep public exports free of external crate types and unstable features.
pub use spacy_infra::error::{Result, SpacyError};
pub use spacy_infra::{error, hash, map, serde};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_reexports_infra_surface() {
        let h = hash::hash_string("hello");
        assert_eq!(h, 0x530a_1bd8_a612_eb4e);

        let mut m = map::PreshMap::new();
        m.insert(h, "hello");
        assert_eq!(m.get(h), Some(&"hello"));

        let dumped = serde::json_dumps(&"hello").unwrap();
        let loaded: String = serde::json_loads(&dumped).unwrap();
        assert_eq!(loaded, "hello");

        let err: Result<()> = Err(SpacyError::InvalidInput(String::from("bad")));
        assert!(err.is_err());
    }
}
