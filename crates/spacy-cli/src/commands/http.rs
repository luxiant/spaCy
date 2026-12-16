//! Private HTTP transport abstraction isolating `ureq` completely inside `spacy-cli` (`DQ-3`, `DQ-224`).

use std::time::Duration;

use spacy::error::{Result, SpacyError};

// DD:DQ-3 — Isolate ureq types and errors strictly behind a private trait returning SpacyError.
// DD:DQ-224 — Use synchronous ureq with rustls/gzip TLS without OpenSSL or async runtime overhead.
// DD:DQ-349 — Enforce 30s connect timeout, 60s/10 MiB metadata limits, and 300s/2 GiB archive download limits.

/// TCP/TLS connection timeout shared by all HTTP requests (30 seconds).
pub(crate) const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Global request timeout for JSON metadata lookups such as `compatibility.json` (60 seconds).
pub(crate) const HTTP_METADATA_TIMEOUT: Duration = Duration::from_secs(60);
/// Global request timeout for model archive downloads (300 seconds).
pub(crate) const HTTP_ARCHIVE_TIMEOUT: Duration = Duration::from_secs(300);
/// Maximum response body size for metadata JSON lookups (10 MiB).
pub(crate) const MAX_METADATA_BYTES: u64 = 10 * 1024 * 1024;
/// Maximum response body size for model archive downloads (2 GiB).
pub(crate) const MAX_ARCHIVE_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Private HTTP transport trait enabling deterministic offline testing and full `ureq` isolation.
pub(crate) trait HttpTransport {
    /// Perform an HTTP(S) GET request with an explicit body byte cap and timeout, rejecting non-2xx statuses.
    fn get_bytes_with_limit(&self, url: &str, max_bytes: u64, timeout: Duration)
    -> Result<Vec<u8>>;

    /// Fetch JSON metadata (such as `compatibility.json`) under [`HTTP_METADATA_TIMEOUT`] and [`MAX_METADATA_BYTES`].
    fn get_metadata_bytes(&self, url: &str) -> Result<Vec<u8>> {
        self.get_bytes_with_limit(url, MAX_METADATA_BYTES, HTTP_METADATA_TIMEOUT)
    }

    /// Fetch a model archive under [`HTTP_ARCHIVE_TIMEOUT`] and [`MAX_ARCHIVE_DOWNLOAD_BYTES`].
    fn get_archive_bytes(&self, url: &str) -> Result<Vec<u8>> {
        self.get_bytes_with_limit(url, MAX_ARCHIVE_DOWNLOAD_BYTES, HTTP_ARCHIVE_TIMEOUT)
    }
}

/// Production synchronous HTTP client backed by `ureq` 3 (`rustls` + `gzip`).
pub(crate) struct UreqHttpTransport {
    metadata_agent: ureq::Agent,
    archive_agent: ureq::Agent,
}

impl UreqHttpTransport {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            metadata_agent: build_agent(HTTP_METADATA_TIMEOUT),
            archive_agent: build_agent(HTTP_ARCHIVE_TIMEOUT),
        }
    }
}

fn build_agent(global_timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(HTTP_CONNECT_TIMEOUT))
        .timeout_global(Some(global_timeout))
        .build()
        .new_agent()
}

impl HttpTransport for UreqHttpTransport {
    fn get_bytes_with_limit(
        &self,
        url: &str,
        max_bytes: u64,
        timeout: Duration,
    ) -> Result<Vec<u8>> {
        let custom_agent;
        let agent = if timeout == HTTP_METADATA_TIMEOUT {
            &self.metadata_agent
        } else if timeout == HTTP_ARCHIVE_TIMEOUT {
            &self.archive_agent
        } else {
            custom_agent = build_agent(timeout);
            &custom_agent
        };
        let response = agent.get(url).call().map_err(|err| {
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
            .limit(max_bytes)
            .read_to_vec()
            .map_err(|err| {
                SpacyError::InvalidInput(format!(
                    "Failed to read HTTP response body from '{url}' (limit {max_bytes} bytes): {err}"
                ))
            })?;
        if (bytes.len() as u64) > max_bytes {
            return Err(SpacyError::InvalidInput(format!(
                "HTTP response body from '{url}' exceeded maximum limit of {max_bytes} bytes."
            )));
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn ureq_transport_rejects_response_exceeding_byte_limit() {
        assert_eq!(HTTP_CONNECT_TIMEOUT, Duration::from_secs(30));
        assert_eq!(HTTP_METADATA_TIMEOUT, Duration::from_secs(60));
        assert_eq!(HTTP_ARCHIVE_TIMEOUT, Duration::from_secs(300));
        assert_eq!(MAX_METADATA_BYTES, 10 * 1024 * 1024);
        assert_eq!(MAX_ARCHIVE_DOWNLOAD_BYTES, 2 * 1024 * 1024 * 1024);

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 512];
                let _ = stream.read(&mut req);
                let body = vec![b'x'; 2048];
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
        });

        let transport = UreqHttpTransport::new();
        let url = format!("http://{addr}/compatibility.json");
        let err = transport
            .get_bytes_with_limit(&url, 1024, Duration::from_secs(5))
            .unwrap_err();
        assert!(
            matches!(err, SpacyError::InvalidInput(_)),
            "expected InvalidInput for oversized HTTP body, got: {err:?}"
        );
        handle.join().unwrap();
    }
}
