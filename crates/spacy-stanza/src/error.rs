//! Internal error translation isolating `stanza_resf::StanzaError` behind `SpacyError`.

use spacy_infra::error::SpacyError;
use stanza_resf::StanzaError;

// DD:DQ-3 — Isolate third-party error types inside SpacyError without exposing them in public APIs.
// DD:DQ-8 — Keep internal decision ledger markers out of user-facing Display strings.
// DD:DQ-245 — Convert all StanzaError variants into SpacyError without silent fallbacks.

pub(crate) fn map_stanza_error(err: StanzaError) -> SpacyError {
    let message = err.to_string();
    match err {
        StanzaError::Io { .. } => SpacyError::Io(std::io::Error::other(message)),
        StanzaError::Serialization { format, message } => {
            SpacyError::Serialization { format, message }
        }
        StanzaError::Config { .. } | StanzaError::Environment { .. } => {
            SpacyError::Config(format!("stanza configuration error: {message}"))
        }
        StanzaError::InvalidInput { .. }
        | StanzaError::Document { .. }
        | StanzaError::Conll { .. }
        | StanzaError::Tree { .. }
        | StanzaError::Vocab { .. }
        | StanzaError::Resource { .. }
        | StanzaError::Manifest { .. }
        | StanzaError::Network { .. }
        | StanzaError::Checksum { .. }
        | StanzaError::Archive { .. }
        | StanzaError::Pipeline { .. }
        | StanzaError::PipelineRequirement { .. }
        | StanzaError::Processor { .. }
        | StanzaError::Tensor { .. }
        | StanzaError::Device { .. }
        | StanzaError::Checkpoint { .. }
        | StanzaError::Layer { .. }
        | StanzaError::Optimizer { .. }
        | StanzaError::Model { .. }
        | StanzaError::QueryParse { .. }
        | StanzaError::QueryExec { .. }
        | StanzaError::Training { .. }
        | StanzaError::Dataset { .. }
        | StanzaError::Evaluation { .. }
        | StanzaError::Unimplemented { .. }
        | _ => SpacyError::InvalidInput(format!("stanza engine error: {message}")),
    }
}
