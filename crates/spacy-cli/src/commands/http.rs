//! Private HTTP transport abstraction isolating `ureq` completely inside `spacy-cli` (`DQ-3`, `DQ-224`).

use std::time::Duration;

use spacy::error::{Result, SpacyError};

// DD:DQ-3 — Isolate ureq types and errors strictly behind a private trait returning SpacyError.
// DD:DQ-224 — Use synchronous ureq with rustls/gzip TLS without OpenSSL or async runtime overhead.

/// Maximum download payload size (2 GiB) so large spaCy model archives are not truncated by ureq's 10 MiB default.
const MAX_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default global HTTP request timeout.
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(300);

/// Private HTTP transport trait enabling deterministic offline testing and full `ureq` isolation.
pub(crate) trait HttpTransport {
    /// Perform an HTTP(S) GET request and return raw response bytes, rejecting non-2xx statuses.
    fn get_bytes(&self, url: &str) -> Result<Vec<u8>>;
}

/// Production synchronous HTTP client backed by `ureq` 3 (`rustls` + `gzip`).
pub(crate) struct UreqHttpTransport {
    agent: ureq::Agent,
}

impl UreqHttpTransport {
    #[must_use]
    pub(crate) fn new() -> Self {
        let cfg = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(DEFAULT_HTTP_TIMEOUT))
            .build();
        Self {
            agent: cfg.new_agent(),
        }
    }
}

impl HttpTransport for UreqHttpTransport {
    fn get_bytes(&self, url: &str) -> Result<Vec<u8>> {
        let response = self.agent.get(url).call().map_err(|err| {
            SpacyError::InvalidInput(format!("HTTP request failed for '{url}': {err}"))
        })?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(SpacyError::InvalidInput(format!(
                "HTTP error {status} while fetching '{url}'."
            )));
        }
        let bytes = response
            .into_body()
            .with_config()
            .limit(MAX_DOWNLOAD_BYTES)
            .read_to_vec()
            .map_err(|err| {
                SpacyError::InvalidInput(format!(
                    "Failed to read HTTP response body from '{url}': {err}"
                ))
            })?;
        Ok(bytes)
    }
}
