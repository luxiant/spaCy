//! Unified error type and result alias for the `spacy` workspace.

use thiserror::Error;

/// Convenience result alias using [`SpacyError`] as the error type.
// DD:DQ-7 — Define unified thiserror-based SpacyError and Result alias isolating external errors.
pub type Result<T> = std::result::Result<T, SpacyError>;

/// Unified error type across the `spacy` workspace.
///
/// External crate error types (other than [`std::io::Error`]) are converted into
/// crate-owned variants so public API signatures remain decoupled from backend
/// dependencies.
// DD:DQ-7 — Isolate external crate errors behind SpacyError with #[non_exhaustive].
// DD:DQ-8 — Start infra-1 with six core error variants and keep Display output free of ledger tags.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SpacyError {
    /// An underlying filesystem or stream I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A serialization or deserialization failure in a specific format backend.
    #[error("{format} serialization error: {message}")]
    Serialization {
        /// Static name of the data format (for example `"json"`, `"jsonl"`, `"msgpack"`, `"yaml"`).
        format: &'static str,
        /// Human-readable error detail formatted from the underlying backend.
        message: String,
    },

    /// Caller supplied an invalid argument or malformed binary payload.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// An unrecognized symbol, tag, or vocabulary entry was encountered.
    #[error("unknown {vocabulary} entry: {value}")]
    UnknownVocabulary {
        /// Name of the domain vocabulary or enum namespace.
        vocabulary: &'static str,
        /// Raw unrecognized value preserved without silent fallback.
        value: String,
    },

    /// Functionality intentionally deferred to a later arc or phase.
    #[error("feature is not yet implemented (deferred item {deferred_id})")]
    Unimplemented {
        /// Identifier of the corresponding deferred ledger entry (for example `"O-4"`).
        deferred_id: &'static str,
    },

    /// An unexpected internal consistency failure.
    #[error("internal error: {0}")]
    Internal(String),

    /// A registry registration, lookup, removal, or downcast failure.
    // DD:DQ-20 — Separate registry and config failures from generic I/O and serialization errors.
    #[error("registry error: {0}")]
    Registry(String),

    /// A configuration parsing, interpolation, merging, validation, or resolution failure.
    // DD:DQ-20 — Separate registry and config failures from generic I/O and serialization errors.
    #[error("configuration error: {0}")]
    Config(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_outputs_never_expose_dd_markers() {
        let samples = [
            SpacyError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing file",
            )),
            SpacyError::Serialization {
                format: "json",
                message: String::from("unexpected EOF"),
            },
            SpacyError::InvalidInput(String::from("length must be positive")),
            SpacyError::UnknownVocabulary {
                vocabulary: "pos",
                value: String::from("UNKNOWN_TAG"),
            },
            SpacyError::Unimplemented { deferred_id: "O-4" },
            SpacyError::Internal(String::from("invariant check failed")),
            SpacyError::Registry(String::from("unknown factory 'demo.v1'")),
            SpacyError::Config(String::from("invalid section header at line 3")),
        ];

        for err in &samples {
            let rendered = err.to_string();
            assert!(
                !rendered.is_empty(),
                "error Display string should not be empty"
            );
            assert!(
                !rendered.contains("DD:"),
                "error Display string must never contain internal DD markers: {rendered}"
            );
        }
    }

    #[test]
    fn registry_and_config_display_prefixes_match_contract() {
        let reg_err = SpacyError::Registry(String::from("duplicate entry 'tok2vec'"));
        assert_eq!(
            reg_err.to_string(),
            "registry error: duplicate entry 'tok2vec'"
        );

        let cfg_err = SpacyError::Config(String::from("undefined variable '${paths.train}'"));
        assert_eq!(
            cfg_err.to_string(),
            "configuration error: undefined variable '${paths.train}'"
        );
    }

    #[test]
    fn io_error_converts_via_from() {
        let io_err = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
        let spacy_err: SpacyError = io_err.into();
        assert!(matches!(spacy_err, SpacyError::Io(_)));
        assert!(spacy_err.to_string().contains("denied"));
    }
}
