//! Zero-dependency local HTTP/1.1 preview server (`std::net::TcpListener`).
//!
//! Strictly gated behind `#[cfg(not(target_arch = "wasm32"))]` so the pure rendering core
//! remains `wasm32`-compatible.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use spacy_core::tokens::Doc;
use spacy_infra::error::{Result, SpacyError};

use crate::diag::emit_warning;
use crate::render::{DisplacyStyle, ManualRenderData, RenderOptions, render_docs, render_manual};

// DD:DQ-216 — Isolate std::net and std::thread exclusively within the non-wasm32 serve module.
// DD:DQ-218 — Provide dependency-free TcpListener HTTP/1.1 preview server with DisplacyServer handle, timeouts, and header caps.
// DD:DQ-348 — Enforce explicit read/write timeouts, 16 KiB header cap (431), 16-connection RAII concurrency cap (503), and catch_unwind isolation.

/// Default bind host for [`ServeOptions`] (loopback; callers may explicitly pass `"0.0.0.0"`).
pub const DEFAULT_SERVE_HOST: &str = "127.0.0.1";
/// Default bind port for [`ServeOptions`], matching upstream `displacy.serve`.
pub const DEFAULT_SERVE_PORT: u16 = 5000;
/// Maximum HTTP request header size accepted per connection (16 KiB).
pub const MAX_REQUEST_HEADER_BYTES: usize = 16 * 1024;
/// Socket read timeout applied to client connections (5 seconds).
pub const SOCKET_READ_TIMEOUT: Duration = Duration::from_secs(5);
/// Socket write timeout applied to client connections (5 seconds).
pub const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum number of concurrent client connections / worker threads served simultaneously.
pub const MAX_CONCURRENT_CONNECTIONS: usize = 16;
/// Listener accept poll interval when checking the shutdown signal.
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Options configuring the local displaCy HTTP preview server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeOptions {
    /// Host interface to bind (default `"127.0.0.1"`; `"0.0.0.0"` is also supported).
    pub host: String,
    /// Port to bind (`0` requests an ephemeral OS-assigned port; default `5000`).
    pub port: u16,
    /// When `true` and `port` is already in use, automatically scan upward up to `65535`.
    pub auto_select_port: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            host: String::from(DEFAULT_SERVE_HOST),
            port: DEFAULT_SERVE_PORT,
            auto_select_port: false,
        }
    }
}

/// Background handle to a running local displaCy HTTP preview server.
///
/// Stopping the server via [`DisplacyServer::shutdown`] or dropping the handle closes the
/// listener and joins the serving thread cleanly.
#[derive(Debug)]
pub struct DisplacyServer {
    addr: SocketAddr,
    shutdown_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl DisplacyServer {
    /// Start serving pre-rendered HTML markup on a background thread.
    pub fn start(html: String, options: &ServeOptions) -> Result<Self> {
        let listener = bind_listener(&options.host, options.port, options.auto_select_port)?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let thread_flag = Arc::clone(&shutdown_flag);
        let body = Arc::new(html.into_bytes());

        let handle = thread::Builder::new()
            .name(String::from("spacy-displacy-serve"))
            .spawn(move || {
                serve_loop(listener, body, &thread_flag, MAX_CONCURRENT_CONNECTIONS);
            })?;

        Ok(Self {
            addr,
            shutdown_flag,
            handle: Some(handle),
        })
    }

    /// Render `docs` with `page = true` and start a background preview server.
    pub fn start_docs(
        docs: &[&Doc],
        style: DisplacyStyle,
        options: &RenderOptions,
        serve_options: &ServeOptions,
    ) -> Result<Self> {
        let mut page_opts = options.clone();
        page_opts.page = true;
        let html = render_docs(docs, style, &page_opts)?;
        Self::start(html, serve_options)
    }

    /// Render manual payloads with `page = true` and start a background preview server.
    pub fn start_manual(
        items: &[ManualRenderData],
        style: DisplacyStyle,
        options: &RenderOptions,
        serve_options: &ServeOptions,
    ) -> Result<Self> {
        let mut page_opts = options.clone();
        page_opts.page = true;
        let html = render_manual(items, style, &page_opts)?;
        Self::start(html, serve_options)
    }

    /// Return the actual bound [`SocketAddr`].
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Return the `http://<ip>:<port>` URL for the running server.
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Signal the background server to stop and wait for its thread to finish.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            if let Ok(stream) = TcpStream::connect_timeout(&self.addr, ACCEPT_POLL_INTERVAL) {
                drop(stream);
            }
            if handle.join().is_err() {
                emit_warning(
                    "W124",
                    "displaCy preview server thread terminated abnormally.",
                );
            }
        }
    }
}

impl Drop for DisplacyServer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Renders `docs` as a complete HTML page and serves them over a bounded
/// loopback HTTP/1.1 preview server until interrupted.
///
/// Corresponds to Python `spacy.displacy.serve(docs, style=..., options=..., host=..., port=...)`.
///
/// # Arguments
///
/// - `docs`: Slice of documents to render with `page = true`.
/// - `style`: Visualization style ([`DisplacyStyle`]).
/// - `options`: Rendering configuration ([`RenderOptions`]).
/// - `serve_options`: Bind host, port, and auto-port settings ([`ServeOptions`]).
///
/// # Errors
///
/// Returns an I/O error if binding the TCP listener fails or rendering errors.
///
/// # Differences from Upstream
///
/// Enforces 5-second read/write timeouts, a 16 KiB header cap (`431`), a maximum
/// of 16 concurrent connections (`503`), and panic isolation per worker thread.
/// Unavailable on `wasm32`.
///
/// # Examples
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use spacy_core::{Doc, Vocab};
/// use spacy_displacy::{DisplacyStyle, RenderOptions, ServeOptions, serve};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Arc::new(Vocab::new());
/// let doc = Doc::from_words(vocab, &["Hello", "world"], None)?;
/// serve(&[&doc], DisplacyStyle::Ent, &RenderOptions::default(), &ServeOptions::default())?;
/// # Ok(())
/// # }
/// ```
pub fn serve(
    docs: &[&Doc],
    style: DisplacyStyle,
    options: &RenderOptions,
    serve_options: &ServeOptions,
) -> Result<()> {
    let mut page_opts = options.clone();
    page_opts.page = true;
    let html = render_docs(docs, style, &page_opts)?;
    serve_blocking(html, serve_options)
}

/// Render manual payloads with `page = true` and serve them on the calling thread.
pub fn serve_manual(
    items: &[ManualRenderData],
    style: DisplacyStyle,
    options: &RenderOptions,
    serve_options: &ServeOptions,
) -> Result<()> {
    let mut page_opts = options.clone();
    page_opts.page = true;
    let html = render_manual(items, style, &page_opts)?;
    serve_blocking(html, serve_options)
}

fn serve_blocking(html: String, serve_options: &ServeOptions) -> Result<()> {
    let listener = bind_listener(
        &serve_options.host,
        serve_options.port,
        serve_options.auto_select_port,
    )?;
    let shutdown_flag = AtomicBool::new(false);
    let body = Arc::new(html.into_bytes());
    serve_loop(listener, body, &shutdown_flag, MAX_CONCURRENT_CONNECTIONS);
    Ok(())
}

fn bind_listener(host: &str, start_port: u16, auto_select: bool) -> Result<TcpListener> {
    if start_port == 0 {
        return Ok(TcpListener::bind((host, 0))?);
    }

    match TcpListener::bind((host, start_port)) {
        Ok(listener) => Ok(listener),
        Err(err) if err.kind() == ErrorKind::AddrInUse => {
            if !auto_select {
                return Err(SpacyError::domain(
                    "E1050",
                    format!(
                        "Port {start_port} is already in use. Please specify an available port or enable auto_select_port."
                    ),
                ));
            }
            let mut port = start_port;
            while port < u16::MAX {
                port += 1;
                match TcpListener::bind((host, port)) {
                    Ok(listener) => {
                        emit_warning(
                            "W124",
                            &format!(
                                "{host}:{start_port} is already in use, using the nearest available port {port} as an alternative."
                            ),
                        );
                        return Ok(listener);
                    }
                    Err(e) if e.kind() == ErrorKind::AddrInUse => continue,
                    Err(e) => return Err(SpacyError::Io(e)),
                }
            }
            Err(SpacyError::domain(
                "E1049",
                format!(
                    "No available port found for displaCy on host {host}. Please specify an available port."
                ),
            ))
        }
        Err(err) => Err(SpacyError::Io(err)),
    }
}

/// RAII slot guard decrementing the active concurrent connection counter on drop (including unwind).
struct ConnectionSlotGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnectionSlotGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_connection_slot(
    active: &Arc<AtomicUsize>,
    max_connections: usize,
) -> Option<ConnectionSlotGuard> {
    loop {
        let current = active.load(Ordering::Acquire);
        if current >= max_connections {
            return None;
        }
        if active
            .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Some(ConnectionSlotGuard {
                active: Arc::clone(active),
            });
        }
    }
}

fn run_isolated_with_guard<F>(guard: ConnectionSlotGuard, f: F) -> bool
where
    F: FnOnce(),
{
    let result = catch_unwind(AssertUnwindSafe(f));
    drop(guard);
    if result.is_err() {
        emit_warning(
            "W124",
            "displaCy preview server worker caught a panic while handling a client request.",
        );
        return false;
    }
    true
}

fn send_service_unavailable(mut stream: TcpStream) {
    if stream.set_nonblocking(false).is_ok()
        && stream.set_read_timeout(Some(SOCKET_READ_TIMEOUT)).is_ok()
        && stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT)).is_ok()
    {
        write_response(
            &mut stream,
            "503 Service Unavailable",
            "text/plain; charset=utf-8",
            None,
            b"Service Unavailable: maximum concurrent connections exceeded.\n",
        );
    }
}

fn serve_loop(
    listener: TcpListener,
    body: Arc<Vec<u8>>,
    shutdown_flag: &AtomicBool,
    max_connections: usize,
) {
    let active_connections = Arc::new(AtomicUsize::new(0));
    while !shutdown_flag.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if shutdown_flag.load(Ordering::SeqCst) {
                    break;
                }
                let Some(guard) = try_acquire_connection_slot(&active_connections, max_connections)
                else {
                    let isolated = catch_unwind(AssertUnwindSafe(|| {
                        send_service_unavailable(stream);
                    }));
                    if isolated.is_err() {
                        emit_warning(
                            "W124",
                            "displaCy preview server caught a panic while sending 503 response.",
                        );
                    }
                    continue;
                };
                let body_clone = Arc::clone(&body);
                if thread::Builder::new()
                    .name(String::from("spacy-displacy-conn"))
                    .spawn(move || {
                        let _completed = run_isolated_with_guard(guard, || {
                            handle_connection(stream, &body_clone);
                        });
                    })
                    .is_err()
                {
                    emit_warning(
                        "W124",
                        "displaCy preview server failed to spawn worker thread for client connection.",
                    );
                }
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(_) => {
                if shutdown_flag.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
        }
    }
}

fn handle_connection(mut stream: TcpStream, body: &[u8]) {
    if stream.set_nonblocking(false).is_err()
        || stream.set_read_timeout(Some(SOCKET_READ_TIMEOUT)).is_err()
        || stream
            .set_write_timeout(Some(SOCKET_WRITE_TIMEOUT))
            .is_err()
    {
        return;
    }

    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let mut header_complete = false;

    while buf.len() < MAX_REQUEST_HEADER_BYTES {
        let remaining = MAX_REQUEST_HEADER_BYTES - buf.len();
        let to_read = remaining.min(chunk.len());
        match stream.read(&mut chunk[..to_read]) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.windows(2).any(|w| w == b"\n\n")
                {
                    header_complete = true;
                    break;
                }
            }
            Err(_) => return,
        }
    }

    if !header_complete && buf.len() >= MAX_REQUEST_HEADER_BYTES {
        write_response(
            &mut stream,
            "431 Request Header Fields Too Large",
            "text/plain; charset=utf-8",
            None,
            b"Request headers exceed 16 KiB limit.\n",
        );
        return;
    }

    let request_text = String::from_utf8_lossy(&buf);
    let first_line = match request_text.lines().next() {
        Some(line) => line.trim(),
        None => return,
    };
    let mut parts = first_line.split_whitespace();
    let method = match parts.next() {
        Some(m) => m,
        None => return,
    };
    let raw_target = match parts.next() {
        Some(t) => t,
        None => return,
    };

    if method != "GET" {
        write_response(
            &mut stream,
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            Some("Allow: GET\r\n"),
            b"Method Not Allowed\n",
        );
        return;
    }

    let path = raw_target.split('?').next().unwrap_or(raw_target);
    if path == "/" || path == "/index.html" {
        write_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            None,
            body,
        );
    } else {
        write_response(
            &mut stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            None,
            b"Not Found\n",
        );
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_header: Option<&str>,
    body: &[u8],
) {
    let extra = extra_header.unwrap_or("");
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
        body.len()
    );
    if stream.write_all(header.as_bytes()).is_ok() && stream.write_all(body).is_ok() {
        let Ok(()) = stream.flush() else {
            return;
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connection_slot_guard_enforces_limit_and_recovers_after_panic() {
        assert_eq!(DEFAULT_SERVE_HOST, "127.0.0.1");
        assert_eq!(MAX_REQUEST_HEADER_BYTES, 16 * 1024);
        assert_eq!(SOCKET_READ_TIMEOUT, Duration::from_secs(5));
        assert_eq!(SOCKET_WRITE_TIMEOUT, Duration::from_secs(5));
        assert_eq!(MAX_CONCURRENT_CONNECTIONS, 16);

        let active = Arc::new(AtomicUsize::new(0));
        let g1 = try_acquire_connection_slot(&active, 2).expect("slot 1 available");
        let g2 = try_acquire_connection_slot(&active, 2).expect("slot 2 available");
        assert!(try_acquire_connection_slot(&active, 2).is_none());
        assert_eq!(active.load(Ordering::Acquire), 2);

        // Panic inside isolated request must be caught and still release the RAII slot.
        let completed = run_isolated_with_guard(g1, || {
            panic!("simulated request handler panic");
        });
        assert!(!completed);
        assert_eq!(active.load(Ordering::Acquire), 1);

        // Freed slot can immediately be re-acquired.
        let g3 = try_acquire_connection_slot(&active, 2).expect("slot freed after panic");
        assert_eq!(active.load(Ordering::Acquire), 2);

        drop(g2);
        drop(g3);
        assert_eq!(active.load(Ordering::Acquire), 0);
    }
}
