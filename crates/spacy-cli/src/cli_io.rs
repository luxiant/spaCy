//! Injectable stdout/stderr I/O abstraction for in-process CLI testing (`DQ-219`, `DQ-222`).

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use spacy::error::{Result, SpacyError};

// DD:DQ-219 — Provide injectable CliIo boundary enabling deterministic in-process CLI testing.
// DD:DQ-222 — Expose SharedWriter adapter so ConsoleLogger::with_writer streams directly into CliIo.

/// Thread-safe, clonable [`Write`] handle backed by a shared mutex-protected sink.
#[derive(Clone)]
pub struct SharedWriter {
    inner: Arc<Mutex<Box<dyn Write + Send>>>,
}

impl SharedWriter {
    /// Wrap any `Write + Send + 'static` sink in a [`SharedWriter`].
    #[must_use]
    pub fn new<W: Write + Send + 'static>(writer: W) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Box::new(writer))),
        }
    }

    /// Construct a [`SharedWriter`] connected to process `stdout`.
    #[must_use]
    pub fn stdout() -> Self {
        Self::new(io::stdout())
    }

    /// Construct a [`SharedWriter`] connected to process `stderr`.
    #[must_use]
    pub fn stderr() -> Self {
        Self::new(io::stderr())
    }

    /// Write a string followed by `\n` to the underlying stream.
    pub fn writeln(&self, line: &str) -> Result<()> {
        let mut guard = self.inner.lock().map_err(|_| {
            SpacyError::Internal(String::from("CLI output writer mutex was poisoned"))
        })?;
        writeln!(*guard, "{line}")?;
        Ok(())
    }

    /// Write raw text without a trailing newline.
    pub fn write_str(&self, text: &str) -> Result<()> {
        let mut guard = self.inner.lock().map_err(|_| {
            SpacyError::Internal(String::from("CLI output writer mutex was poisoned"))
        })?;
        guard.write_all(text.as_bytes())?;
        Ok(())
    }
}

impl Write for SharedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("CLI output writer mutex was poisoned"))?;
        guard.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("CLI output writer mutex was poisoned"))?;
        guard.flush()
    }
}

/// Shared memory buffer used by [`CapturedCliIo`] for deterministic in-process assertions.
#[derive(Clone, Default)]
struct SharedBuffer {
    buf: Arc<Mutex<Vec<u8>>>,
}

impl SharedBuffer {
    fn as_string(&self) -> String {
        match self.buf.lock() {
            Ok(guard) => String::from_utf8_lossy(&guard).into_owned(),
            Err(_) => String::new(),
        }
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .buf
            .lock()
            .map_err(|_| io::Error::other("CLI capture buffer mutex was poisoned"))?;
        guard.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Standard output and standard error handles injected into all CLI subcommands.
#[derive(Clone)]
pub struct CliIo {
    stdout: SharedWriter,
    stderr: SharedWriter,
}

impl CliIo {
    /// Construct a [`CliIo`] bound to real process `stdout` and `stderr`.
    #[must_use]
    pub fn stdio() -> Self {
        Self {
            stdout: SharedWriter::stdout(),
            stderr: SharedWriter::stderr(),
        }
    }

    /// Construct a [`CliIo`] from explicit [`SharedWriter`] handles.
    #[must_use]
    pub fn with_writers(stdout: SharedWriter, stderr: SharedWriter) -> Self {
        Self { stdout, stderr }
    }

    /// Construct an in-memory capturing [`CliIo`] pair for deterministic testing.
    #[must_use]
    pub fn captured() -> (Self, CapturedOutput) {
        let out_buf = SharedBuffer::default();
        let err_buf = SharedBuffer::default();
        let io = Self {
            stdout: SharedWriter::new(out_buf.clone()),
            stderr: SharedWriter::new(err_buf.clone()),
        };
        let capture = CapturedOutput {
            stdout: out_buf,
            stderr: err_buf,
        };
        (io, capture)
    }

    /// Return a clonable [`SharedWriter`] targeting `stdout` (compatible with `ConsoleLogger::with_writer`).
    #[must_use]
    pub fn stdout_writer(&self) -> SharedWriter {
        self.stdout.clone()
    }

    /// Return a clonable [`SharedWriter`] targeting `stderr`.
    #[must_use]
    pub fn stderr_writer(&self) -> SharedWriter {
        self.stderr.clone()
    }

    /// Write one line to `stdout`.
    pub fn println(&self, line: &str) -> Result<()> {
        self.stdout.writeln(line)
    }

    /// Write raw text to `stdout`.
    pub fn print(&self, text: &str) -> Result<()> {
        self.stdout.write_str(text)
    }

    /// Write one line to `stderr`.
    pub fn eprintln(&self, line: &str) -> Result<()> {
        self.stderr.writeln(line)
    }
}

/// Handle for inspecting captured `stdout` and `stderr` produced via [`CliIo::captured`].
#[derive(Clone)]
pub struct CapturedOutput {
    stdout: SharedBuffer,
    stderr: SharedBuffer,
}

impl CapturedOutput {
    /// Return captured `stdout` decoded as UTF-8.
    #[must_use]
    pub fn stdout(&self) -> String {
        self.stdout.as_string()
    }

    /// Return captured `stderr` decoded as UTF-8.
    #[must_use]
    pub fn stderr(&self) -> String {
        self.stderr.as_string()
    }
}
