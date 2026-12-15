//! Internal conversion from `docling` errors to workspace [`SpacyError`].

use docling::ConversionError;
use spacy_infra::error::SpacyError;

// DD:DQ-251 — Isolate docling errors behind workspace SpacyError without leaking external types or DD markers.

/// Map a [`docling::ConversionError`] into a neutral [`SpacyError`].
pub(crate) fn map_conversion_error(err: ConversionError) -> SpacyError {
    match err {
        ConversionError::Io(io_err) => SpacyError::Io(io_err),
        ConversionError::UnknownFormat { hint } => {
            SpacyError::InvalidInput(format!("unsupported or unknown document format: {hint}"))
        }
        ConversionError::UnsupportedFormat(fmt) => SpacyError::InvalidInput(format!(
            "document format '{fmt:?}' is not enabled in this build (enable the 'pdf' feature for PDF and image inputs)"
        )),
        ConversionError::UnsupportedOption(msg)
        | ConversionError::Fetch(msg)
        | ConversionError::Streaming(msg)
        | ConversionError::Browser(msg) => SpacyError::InvalidInput(msg),
        ConversionError::Parse(msg) => SpacyError::Serialization {
            format: "docling",
            message: msg,
        },
        ConversionError::WithSource { context, source } => {
            let format = if context == "docling-json" || context.contains("json") {
                "docling-json"
            } else {
                "docling"
            };
            SpacyError::Serialization {
                format,
                message: format!("{context}: {source}"),
            }
        }
        ConversionError::Panic(msg) | ConversionError::Timeout(msg) => SpacyError::Internal(msg),
    }
}
