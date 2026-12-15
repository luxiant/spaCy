//! Internal error translation isolating `udpipe_resf::UdpipeError` behind `SpacyError`.

use spacy_infra::error::SpacyError;
use udpipe_resf::UdpipeError;

// DD:DQ-3 — Isolate third-party error types inside SpacyError without exposing them in public APIs.
// DD:DQ-8 — Keep internal decision ledger markers out of user-facing Display strings.
// DD:DQ-241 — Convert all UdpipeError variants into SpacyError without silent fallbacks.

pub(crate) fn map_udpipe_error(err: UdpipeError) -> SpacyError {
    let message = err.to_string();
    match err {
        UdpipeError::Io { .. } => SpacyError::Io(std::io::Error::other(message)),
        UdpipeError::Config(_) => {
            SpacyError::Config(format!("udpipe configuration error: {message}"))
        }
        UdpipeError::BinaryCodec(_) => SpacyError::Serialization {
            format: "udpipe",
            message,
        },
        UdpipeError::Format { .. }
        | UdpipeError::InvalidOption(_)
        | UdpipeError::Unicode(_)
        | UdpipeError::Model(_)
        | UdpipeError::Tensor(_)
        | UdpipeError::Unimplemented { .. }
        | UdpipeError::Internal(_)
        | _ => SpacyError::InvalidInput(format!("udpipe engine error: {message}")),
    }
}
