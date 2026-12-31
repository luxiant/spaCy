//! Private HTTP transport abstraction isolating `ureq` completely inside `spacy-cli`.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

use spacy::error::{Result, SpacyError};
use spacy_community_pipeline::Sha256Hasher;

// DD:DQ-3 — Isolate ureq types and errors strictly behind a private trait returning SpacyError.
// DD:DQ-224 — Use synchronous ureq with rustls/gzip TLS without OpenSSL or async runtime overhead.
// DD:DQ-349 — Enforce 30s connect timeout, 60s/10 MiB metadata limits, and 300s/2 GiB archive download limits.
// DD:DQ-380 — Return explicit SpacyError::Io with --offline guidance on remote community registry failures without silent snapshot fallback.
// DD:DQ-381 — Stream remote community archives directly to a temporary file while computing FIPS 180-4 SHA-256 and exact byte length.

/// TCP/TLS connection timeout shared by all HTTP requests (30 seconds).
pub(crate) const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Global request timeout for JSON metadata lookups such as `compatibility.json` and `registry.json` (60 seconds).
pub(crate) const HTTP_METADATA_TIMEOUT: Duration = Duration::from_secs(60);
/// Global request timeout for model archive downloads (300 seconds).
pub(crate) const HTTP_ARCHIVE_TIMEOUT: Duration = Duration::from_secs(300);
/// Maximum response body size for metadata JSON lookups (10 MiB).
pub(crate) const MAX_METADATA_BYTES: u64 = 10 * 1024 * 1024;
/// Maximum response body size for model archive downloads (2 GiB).
pub(crate) const MAX_ARCHIVE_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Chunk size used for streaming HTTP downloads to disk (64 KiB).
const HTTP_STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Private HTTP transport trait enabling deterministic offline testing and full `ureq` isolation.
pub(crate) trait HttpTransport {
    /// Perform an HTTP(S) GET request with an explicit body byte cap and timeout, rejecting non-2xx statuses.
    fn get_bytes_with_limit(&self, url: &str, max_bytes: u64, timeout: Duration)
    -> Result<Vec<u8>>;

    /// Fetch JSON metadata (such as `compatibility.json`) under [`HTTP_METADATA_TIMEOUT`] and [`MAX_METADATA_BYTES`].
    fn get_metadata_bytes(&self, url: &str) -> Result<Vec<u8>> {
        self.get_bytes_with_limit(url, MAX_METADATA_BYTES, HTTP_METADATA_TIMEOUT)
    }

    /// Fetch the remote community `registry.json` under [`HTTP_METADATA_TIMEOUT`] and [`MAX_METADATA_BYTES`],
    /// returning [`SpacyError::Io`] with `--offline` guidance on connection or HTTP failures.
    fn get_community_registry_bytes(&self, url: &str) -> Result<Vec<u8>> {
        let bytes = self.get_metadata_bytes(url)?;
        if (bytes.len() as u64) > MAX_METADATA_BYTES {
            return Err(SpacyError::InvalidInput(format!(
                "Community registry payload from '{url}' exceeds maximum size limit of {MAX_METADATA_BYTES} bytes."
            )));
        }
        Ok(bytes)
    }

    /// Fetch a model archive under [`HTTP_ARCHIVE_TIMEOUT`] and [`MAX_ARCHIVE_DOWNLOAD_BYTES`].
    fn get_archive_bytes(&self, url: &str) -> Result<Vec<u8>> {
        self.get_bytes_with_limit(url, MAX_ARCHIVE_DOWNLOAD_BYTES, HTTP_ARCHIVE_TIMEOUT)
    }

    /// Stream a remote community model archive into `dest_file` under [`HTTP_ARCHIVE_TIMEOUT`]
    /// and [`MAX_ARCHIVE_DOWNLOAD_BYTES`], computing `(sha256_hex, size_bytes)` simultaneously.
    fn stream_archive_to_file_with_sha256(
        &self,
        url: &str,
        dest_file: &Path,
    ) -> Result<(String, u64)> {
        let bytes = self.get_archive_bytes(url)?;
        if (bytes.len() as u64) > MAX_ARCHIVE_DOWNLOAD_BYTES {
            return Err(SpacyError::InvalidInput(format!(
                "Archive download from '{url}' exceeds maximum size limit of {MAX_ARCHIVE_DOWNLOAD_BYTES} bytes."
            )));
        }
        let mut out = File::create(dest_file)?;
        let mut hasher = Sha256Hasher::new();
        hasher.update(&bytes);
        out.write_all(&bytes)?;
        out.flush()?;
        let total = hasher.total_bytes();
        Ok((hasher.finalize_hex(), total))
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

    fn get_community_registry_bytes(&self, url: &str) -> Result<Vec<u8>> {
        let response = self.metadata_agent.get(url).call().map_err(|err| {
            SpacyError::Io(std::io::Error::other(format!(
                "Failed to fetch community model registry from '{url}': {err}. For offline listing, pass '--community --list --offline'."
            )))
        })?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(SpacyError::Io(std::io::Error::other(format!(
                "HTTP error {status} while fetching community model registry from '{url}'. For offline listing, pass '--community --list --offline'."
            ))));
        }

        let reader = response.into_body().into_reader();
        let mut limited = reader.take(MAX_METADATA_BYTES.saturating_add(1));
        let mut out = Vec::new();
        let mut chunk = [0u8; HTTP_STREAM_CHUNK_BYTES];
        loop {
            let n = limited.read(&mut chunk).map_err(|io_err| {
                SpacyError::Io(std::io::Error::new(
                    io_err.kind(),
                    format!(
                        "Failed while reading community model registry from '{url}': {io_err}. For offline listing, pass '--community --list --offline'."
                    ),
                ))
            })?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n]);
            if (out.len() as u64) > MAX_METADATA_BYTES {
                return Err(SpacyError::InvalidInput(format!(
                    "Community registry payload from '{url}' exceeds maximum metadata size limit of {MAX_METADATA_BYTES} bytes."
                )));
            }
        }
        Ok(out)
    }

    fn stream_archive_to_file_with_sha256(
        &self,
        url: &str,
        dest_file: &Path,
    ) -> Result<(String, u64)> {
        let response = self.archive_agent.get(url).call().map_err(|err| {
            SpacyError::Io(std::io::Error::other(format!(
                "Failed to download community model archive from '{url}': {err}"
            )))
        })?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(SpacyError::Io(std::io::Error::other(format!(
                "HTTP error {status} while downloading community model archive from '{url}'."
            ))));
        }

        let mut out = File::create(dest_file)?;
        let reader = response.into_body().into_reader();
        let mut limited = reader.take(MAX_ARCHIVE_DOWNLOAD_BYTES.saturating_add(1));
        let mut hasher = Sha256Hasher::new();
        let mut buf = [0u8; HTTP_STREAM_CHUNK_BYTES];
        let mut total_bytes: u64 = 0;

        loop {
            let n = limited.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total_bytes = total_bytes.saturating_add(n as u64);
            if total_bytes > MAX_ARCHIVE_DOWNLOAD_BYTES {
                return Err(SpacyError::InvalidInput(format!(
                    "Community archive download from '{url}' exceeds maximum size limit of {MAX_ARCHIVE_DOWNLOAD_BYTES} bytes."
                )));
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
        }
        out.flush()?;
        Ok((hasher.finalize_hex(), total_bytes))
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

    #[test]
    fn community_registry_connection_failure_returns_io_error_with_offline_hint() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let dead_addr = listener.local_addr().unwrap();
        drop(listener);

        let transport = UreqHttpTransport::new();
        let url = format!("http://{dead_addr}/registry.json");
        let err = transport.get_community_registry_bytes(&url).unwrap_err();
        assert!(
            matches!(err, SpacyError::Io(_)),
            "expected SpacyError::Io on connection failure, got: {err:?}"
        );
        assert!(err.to_string().contains("--offline"));
        assert!(!err.to_string().contains("DD:"));
    }
}
