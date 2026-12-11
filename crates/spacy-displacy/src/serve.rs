//! Zero-dependency local HTTP/1.1 preview server (`std::net::TcpListener`) (`DQ-218`).
//!
//! Strictly gated behind `#[cfg(not(target_arch = "wasm32"))]` so the pure rendering core
//! remains `wasm32`-compatible (`DQ-216`).

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use spacy_core::tokens::Doc;
use spacy_infra::error::{Result, SpacyError};

use crate::diag::emit_warning;
use crate::render::{DisplacyStyle, ManualRenderData, RenderOptions, render_docs, render_manual};

// DD:DQ-216 — Isolate std::net and std::thread exclusively within the non-wasm32 serve module.
// DD:DQ-218 — Provide dependency-free TcpListener HTTP/1.1 preview server with DisplacyServer handle, timeouts, and header caps.

/// Default bind host for [`ServeOptions`] (loopback; callers may explicitly pass `"0.0.0.0"`).
pub const DEFAULT_SERVE_HOST: &str = "127.0.0.1";
/// Default bind port for [`ServeOptions`], matching upstream `displacy.serve`.
pub const DEFAULT_SERVE_PORT: u16 = 5000;
/// Maximum HTTP request header size accepted per connection (16 KiB).
pub const MAX_REQUEST_HEADER_BYTES: usize = 16 * 1024;
/// Socket read/write timeout applied to client connections.
const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(5);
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
                serve_loop(listener, &body, &thread_flag);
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

/// Render `docs` with `page = true` and serve them on the calling thread until interrupted.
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
    let body = html.into_bytes();
    serve_loop(listener, &body, &shutdown_flag);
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

fn serve_loop(listener: TcpListener, body: &[u8], shutdown_flag: &AtomicBool) {
    while !shutdown_flag.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if shutdown_flag.load(Ordering::SeqCst) {
                    break;
                }
                handle_connection(stream, body);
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
        || stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT)).is_err()
        || stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT)).is_err()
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
