//! Training step logging contract (`TrainingLogger`, `TrainingStepInfo`, `NoopLogger`),
//! pure safe Rust [`ConsoleLogger`] with deterministic tabular and JSONL output, and
//! [`LoggerFactory`] registry wrapper (`DQ-208`, `DQ-209`, `DQ-210`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::json_dumps;
use spacy_language::language::Language;

use crate::diag;
use crate::scorer::{ScoreMap, ScoreValue};

// DD:DQ-208 — Define object-safe Send+Sync TrainingLogger, neutral TrainingStepInfo, and NoopLogger without external types.
// DD:DQ-209 — Implement pure safe Rust std::io::Write ConsoleLogger with upstream table format, missing "-" / null markers, output_file JSONL, and tracing::debug! events.
// DD:DQ-210 — Expose LoggerFactory downcast wrapper for RegistryHub "loggers" resolution with strict validation.

const MAX_HEADER_WIDTH: usize = 13;
const COLUMN_SPACING: &str = "  ";
const MISSING_CELL: &str = "-";

/// Neutral, `Send + Sync` structured report passed to [`TrainingLogger::log_step`] (`DQ-208`).
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingStepInfo {
    /// Zero-based training epoch index.
    pub epoch: usize,
    /// Zero-based optimization step index.
    pub step: usize,
    /// Accumulated per-component losses since the previous evaluation step.
    pub losses: BTreeMap<String, f64>,
    /// Scaled or extracted scalar metrics keyed by configured score column name (`None` when missing).
    pub scores: BTreeMap<String, Option<f64>>,
    /// Full unscaled evaluation [`ScoreMap`] returned by `LanguageTrainingExt::evaluate_with_options`.
    pub other_scores: ScoreMap,
    /// Weighted aggregate evaluation score (`None` when unavailable).
    pub score: Option<f64>,
    /// Elapsed wall-clock seconds since training started.
    pub elapsed_secs: f64,
}

/// Object-safe, thread-safe training logger trait (`DQ-208`).
pub trait TrainingLogger: Send + Sync {
    /// Initialize logger columns, headers, and output streams from `nlp`.
    fn setup(&mut self, nlp: &Language) -> Result<()>;

    /// Record a single training step (`None` indicates a non-evaluation step).
    fn log_step(&mut self, info: Option<&TrainingStepInfo>) -> Result<()>;

    /// Flush and release any open logging resources at the end of training.
    fn finalize(&mut self) -> Result<()>;
}

/// Silent no-op [`TrainingLogger`] suitable for tests and embedded runs (`DQ-208`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopLogger;

impl NoopLogger {
    /// Construct a [`NoopLogger`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TrainingLogger for NoopLogger {
    fn setup(&mut self, _nlp: &Language) -> Result<()> {
        Ok(())
    }

    fn log_step(&mut self, _info: Option<&TrainingStepInfo>) -> Result<()> {
        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        Ok(())
    }
}

type LoggerFactoryFn = Arc<dyn Fn() -> Result<Box<dyn TrainingLogger>> + Send + Sync>;

/// Downcast wrapper registered in [`RegistryHub`] under `"loggers"` (`DQ-210`).
#[derive(Clone)]
pub struct LoggerFactory(LoggerFactoryFn);

impl fmt::Debug for LoggerFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LoggerFactory(<fn>)")
    }
}

impl LoggerFactory {
    /// Wrap a [`TrainingLogger`] constructor closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn() -> Result<Box<dyn TrainingLogger>> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Instantiate a fresh [`TrainingLogger`].
    pub fn build(&self) -> Result<Box<dyn TrainingLogger>> {
        (self.0)()
    }
}

/// Configuration options for [`ConsoleLogger`] matching upstream `ConsoleLogger.v1/.v2/.v3` (`DQ-209`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleLoggerOptions {
    /// Progress bar mode: `None`, `Some("train")`, or `Some("eval")` (`E1048` for other values).
    pub progress_bar: Option<String>,
    /// Whether to emit formatted table rows to the console writer (default `true`).
    pub console_output: bool,
    /// Optional JSONL file path where per-evaluation step records are persisted.
    pub output_file: Option<PathBuf>,
}

impl Default for ConsoleLoggerOptions {
    fn default() -> Self {
        Self {
            progress_bar: None,
            console_output: true,
            output_file: None,
        }
    }
}

/// Validate `progress_bar` against the upstream `ConsoleLogger.v3` allowed set (`"train"`, `"eval"`).
pub fn validate_progress_bar(progress_bar: Option<&str>) -> Result<()> {
    if let Some(mode) = progress_bar
        && mode != "train"
        && mode != "eval"
    {
        return Err(SpacyError::domain(
            "E1048",
            format!(
                "Got '{mode}' as console progress bar type, but expected one of the following: ('train', 'eval')"
            ),
        ));
    }
    Ok(())
}

/// Format upstream `setup_table` headers and column widths (`max_width = 13`, uppercase, right-aligned).
fn setup_table(cols: &[String], base_widths: &[usize]) -> (Vec<String>, Vec<usize>) {
    let mut final_cols = Vec::with_capacity(cols.len());
    let mut final_widths = Vec::with_capacity(cols.len());
    for (col, &base_w) in cols.iter().zip(base_widths.iter()) {
        let char_count = col.chars().count();
        let shortened = if char_count > MAX_HEADER_WIDTH {
            let prefix: String = col.chars().take(MAX_HEADER_WIDTH - 3).collect();
            format!("{prefix}...")
        } else {
            col.clone()
        };
        let upper = shortened.to_uppercase();
        let width = upper.chars().count().max(base_w);
        final_cols.push(upper);
        final_widths.push(width);
    }
    (final_cols, final_widths)
}

fn format_table_row(cells: &[String], widths: &[usize]) -> String {
    let mut out = String::new();
    for (idx, (cell, &w)) in cells.iter().zip(widths.iter()).enumerate() {
        if idx > 0 {
            out.push_str(COLUMN_SPACING);
        }
        let len = cell.chars().count();
        if len < w {
            for _ in 0..(w - len) {
                out.push(' ');
            }
        }
        out.push_str(cell);
    }
    out
}

#[derive(Serialize)]
struct JsonlLogRecord {
    epoch: usize,
    step: usize,
    losses: BTreeMap<String, Option<f64>>,
    scores: BTreeMap<String, Option<f64>>,
    score: Option<f64>,
}

/// Pure safe Rust `std::io::Write`-backed training console logger (`DQ-209`).
///
/// Supports deterministic tabular output to `stdout` or an injected in-memory writer,
/// optional JSONL logging (`output_file`), and structured `tracing::debug!` events via
/// `spacy_training::diag`.
pub struct ConsoleLogger {
    options: ConsoleLoggerOptions,
    writer: Mutex<Box<dyn Write + Send>>,
    output_stream: Option<Mutex<File>>,
    logged_pipes: Vec<String>,
    score_cols: Vec<String>,
    table_widths: Vec<usize>,
    is_setup: bool,
}

impl fmt::Debug for ConsoleLogger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConsoleLogger")
            .field("options", &self.options)
            .field("logged_pipes", &self.logged_pipes)
            .field("score_cols", &self.score_cols)
            .field("has_output_stream", &self.output_stream.is_some())
            .finish()
    }
}

impl ConsoleLogger {
    /// Construct a default [`ConsoleLogger`] writing tabular output to `stdout`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            options: ConsoleLoggerOptions::default(),
            writer: Mutex::new(Box::new(io::stdout())),
            output_stream: None,
            logged_pipes: Vec::new(),
            score_cols: Vec::new(),
            table_widths: Vec::new(),
            is_setup: false,
        }
    }

    /// Construct a [`ConsoleLogger`] writing to `stdout` with validated [`ConsoleLoggerOptions`].
    pub fn with_options(options: ConsoleLoggerOptions) -> Result<Self> {
        validate_progress_bar(options.progress_bar.as_deref())?;
        Ok(Self {
            options,
            writer: Mutex::new(Box::new(io::stdout())),
            output_stream: None,
            logged_pipes: Vec::new(),
            score_cols: Vec::new(),
            table_widths: Vec::new(),
            is_setup: false,
        })
    }

    /// Construct a [`ConsoleLogger`] writing deterministic output into a custom `Write + Send` sink.
    pub fn with_writer<W: Write + Send + 'static>(
        writer: W,
        options: ConsoleLoggerOptions,
    ) -> Result<Self> {
        validate_progress_bar(options.progress_bar.as_deref())?;
        Ok(Self {
            options,
            writer: Mutex::new(Box::new(writer)),
            output_stream: None,
            logged_pipes: Vec::new(),
            score_cols: Vec::new(),
            table_widths: Vec::new(),
            is_setup: false,
        })
    }

    /// Return the configured [`ConsoleLoggerOptions`].
    #[must_use]
    pub const fn options(&self) -> &ConsoleLoggerOptions {
        &self.options
    }

    fn write_console_line(&self, line: &str) -> Result<()> {
        let mut guard = self.writer.lock().map_err(|_| {
            SpacyError::Internal(String::from("ConsoleLogger writer lock poisoned"))
        })?;
        writeln!(guard, "{line}")?;
        guard.flush()?;
        Ok(())
    }
}

impl Default for ConsoleLogger {
    fn default() -> Self {
        Self::new()
    }
}

impl TrainingLogger for ConsoleLogger {
    fn setup(&mut self, nlp: &Language) -> Result<()> {
        validate_progress_bar(self.options.progress_bar.as_deref())?;

        self.output_stream = None;
        if let Some(ref out_path) = self.options.output_file {
            if out_path.exists() {
                let msg = format!(
                    "Saving logs is disabled because '{}' already exists.",
                    out_path.display()
                );
                diag::emit_warning("W124", &msg);
                if self.options.console_output {
                    self.write_console_line(&format!("WARNING: {msg}"))?;
                }
            } else {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                    && !parent.exists()
                {
                    fs::create_dir_all(parent)?;
                }
                let file = File::create(out_path)?;
                self.output_stream = Some(Mutex::new(file));
                diag::emit_debug(
                    "logger.output_file",
                    &format!("Saving training logs to '{}'", out_path.display()),
                );
            }
        }

        // Log only active trainable components in pipeline order (matching spacy/training/loggers.py).
        self.logged_pipes.clear();
        for name in nlp.pipe_names() {
            let pipe = nlp.get_pipe(name)?;
            if pipe.is_trainable() {
                self.logged_pipes.push(name.to_string());
            }
        }

        // Extract score columns with non-null weights from [training] score_weights.
        self.score_cols.clear();
        if let Ok(training_sec) = nlp.config().get_section("training")
            && let Some(ConfigValue::Section(weights_sec)) = training_sec.get("score_weights")
        {
            for (col, val) in weights_sec.entries() {
                if !matches!(val, ConfigValue::Null) {
                    self.score_cols.push(col.clone());
                }
            }
        }

        let mut cols = Vec::with_capacity(3 + self.logged_pipes.len() + self.score_cols.len());
        let mut base_widths = Vec::with_capacity(cols.capacity());
        cols.push(String::from("E"));
        base_widths.push(3);
        cols.push(String::from("#"));
        base_widths.push(6);
        for pipe_name in &self.logged_pipes {
            cols.push(format!("Loss {pipe_name}"));
            base_widths.push(8);
        }
        for col in &self.score_cols {
            cols.push(col.clone());
            base_widths.push(6);
        }
        cols.push(String::from("Score"));
        base_widths.push(6);

        let (headers, widths) = setup_table(&cols, &base_widths);
        self.table_widths = widths;

        if self.options.console_output {
            let header_line = format_table_row(&headers, &self.table_widths);
            let sep_cells: Vec<String> = self.table_widths.iter().map(|&w| "-".repeat(w)).collect();
            let sep_line = format_table_row(&sep_cells, &self.table_widths);
            self.write_console_line(&header_line)?;
            self.write_console_line(&sep_line)?;
        }

        self.is_setup = true;
        Ok(())
    }

    fn log_step(&mut self, info: Option<&TrainingStepInfo>) -> Result<()> {
        let Some(step_info) = info else {
            return Ok(());
        };

        let mut cells: Vec<String> =
            Vec::with_capacity(3 + self.logged_pipes.len() + self.score_cols.len());
        cells.push(step_info.epoch.to_string());
        cells.push(step_info.step.to_string());

        let mut log_losses: BTreeMap<String, Option<f64>> = BTreeMap::new();
        for pipe_name in &self.logged_pipes {
            match step_info.losses.get(pipe_name) {
                Some(&loss) if loss.is_finite() => {
                    cells.push(format!("{loss:.2}"));
                    log_losses.insert(pipe_name.clone(), Some(loss));
                }
                Some(&loss) => {
                    return Err(SpacyError::Tensor(format!(
                        "ConsoleLogger received non-finite loss {loss} for component '{pipe_name}'"
                    )));
                }
                None => {
                    cells.push(String::from(MISSING_CELL));
                    log_losses.insert(pipe_name.clone(), None);
                }
            }
        }

        let mut log_scores: BTreeMap<String, Option<f64>> = BTreeMap::new();
        for col in &self.score_cols {
            let scaled_opt: Option<f64> = match step_info.other_scores.get(col) {
                Some(ScoreValue::Scalar(v)) => {
                    if !v.is_finite() {
                        return Err(SpacyError::Tensor(format!(
                            "ConsoleLogger received non-finite score {v} for metric '{col}'"
                        )));
                    }
                    let scaled = if col == "speed" { *v } else { *v * 100.0 };
                    Some(scaled)
                }
                Some(ScoreValue::None) => None,
                Some(other) => {
                    return Err(SpacyError::domain(
                        "E916",
                        format!(
                            "Can't log score for '{col}' in table: not a valid score ({other:?})"
                        ),
                    ));
                }
                None => match step_info.scores.get(col).copied().flatten() {
                    Some(v) => {
                        if !v.is_finite() {
                            return Err(SpacyError::Tensor(format!(
                                "ConsoleLogger received non-finite score {v} for metric '{col}'"
                            )));
                        }
                        let scaled = if col == "speed" { v } else { v * 100.0 };
                        Some(scaled)
                    }
                    None => None,
                },
            };

            match scaled_opt {
                Some(v) => {
                    cells.push(format!("{v:.2}"));
                    log_scores.insert(col.clone(), Some(v));
                }
                None => {
                    cells.push(String::from(MISSING_CELL));
                    log_scores.insert(col.clone(), None);
                }
            }
        }

        let score_opt = match step_info.score {
            Some(s) if s.is_finite() => {
                cells.push(format!("{s:.2}"));
                Some(s)
            }
            Some(s) => {
                return Err(SpacyError::Tensor(format!(
                    "ConsoleLogger received non-finite aggregate score {s}"
                )));
            }
            None => {
                cells.push(String::from(MISSING_CELL));
                None
            }
        };

        diag::emit_debug(
            "training.step",
            &format!(
                "epoch={} step={} score={:?} elapsed_secs={:.3}",
                step_info.epoch, step_info.step, score_opt, step_info.elapsed_secs
            ),
        );

        if let Some(ref stream_mutex) = self.output_stream {
            let record = JsonlLogRecord {
                epoch: step_info.epoch,
                step: step_info.step,
                losses: log_losses,
                scores: log_scores,
                score: score_opt,
            };
            let line = json_dumps(&record)?;
            let mut file_guard = stream_mutex.lock().map_err(|_| {
                SpacyError::Internal(String::from("ConsoleLogger output_file lock poisoned"))
            })?;
            writeln!(file_guard, "{line}")?;
            file_guard.flush()?;
        }

        if self.options.console_output {
            let widths = if self.table_widths.len() == cells.len() {
                self.table_widths.clone()
            } else {
                cells.iter().map(|c| c.chars().count().max(6)).collect()
            };
            let row_line = format_table_row(&cells, &widths);
            self.write_console_line(&row_line)?;
        }

        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        if let Some(stream_mutex) = self.output_stream.take() {
            let mut file_guard = stream_mutex.lock().map_err(|_| {
                SpacyError::Internal(String::from("ConsoleLogger output_file lock poisoned"))
            })?;
            file_guard.flush()?;
        }
        Ok(())
    }
}

/// Resolve a [`LoggerFactory`] from an `@loggers` [`ConfigSection`] using `hub` (`DQ-210`).
pub fn resolve_logger_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<Box<dyn TrainingLogger>> {
    if !section.contains_key("@loggers") {
        return Err(SpacyError::Config(String::from(
            "logger section must declare an '@loggers' registry key",
        )));
    }
    let mut cfg = Config::new();
    cfg.root_mut()
        .insert("logger", ConfigValue::Section(section.clone()));
    let resolved = cfg.resolve(hub)?;
    let factory = resolved.get_object_as::<LoggerFactory>("logger")?;
    factory.build()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_ml::blank;

    use super::*;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_training_loggers_{label}_{}_{id}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl SharedBuf {
        fn as_text(&self) -> String {
            let guard = self.0.lock().unwrap();
            String::from_utf8(guard.clone()).unwrap()
        }
    }

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut guard = self.0.lock().unwrap();
            guard.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn logger_types_are_send_sync_and_console_logger_formats_table_missing_and_jsonl() {
        assert_send_sync::<TrainingStepInfo>();
        assert_send_sync::<NoopLogger>();
        assert_send_sync::<LoggerFactory>();
        assert_send_sync::<ConsoleLogger>();
        assert_send_sync::<Box<dyn TrainingLogger>>();

        // Invalid v3 progress_bar rejected with E1048.
        let bad = ConsoleLogger::with_options(ConsoleLoggerOptions {
            progress_bar: Some(String::from("invalid_mode")),
            ..ConsoleLoggerOptions::default()
        });
        assert_eq!(bad.unwrap_err().code(), Some("E1048"));

        let mut nlp = blank("xx").unwrap();
        nlp.add_pipe("tagger", spacy_language::AddPipeOptions::default())
            .unwrap();
        let mut weights = ConfigSection::new();
        weights.insert("tag_acc", ConfigValue::Float(1.0));
        weights.insert("very_long_metric_name", ConfigValue::Float(0.0));
        weights.insert("speed", ConfigValue::Float(0.0));
        weights.insert("ignored_null", ConfigValue::Null);
        let mut training_sec = ConfigSection::new();
        training_sec.insert("score_weights", ConfigValue::Section(weights));
        nlp.config_mut()
            .root_mut()
            .insert("training", ConfigValue::Section(training_sec));

        let dir = temp_dir("jsonl");
        let log_path = dir.join("nested").join("train.jsonl");

        let buf = SharedBuf::default();
        let mut logger = ConsoleLogger::with_writer(
            buf.clone(),
            ConsoleLoggerOptions {
                progress_bar: Some(String::from("eval")),
                console_output: true,
                output_file: Some(log_path.clone()),
            },
        )
        .unwrap();
        logger.setup(&nlp).unwrap();
        logger.log_step(None).unwrap();

        let mut losses = BTreeMap::new();
        losses.insert(String::from("tagger"), 12.345);
        let mut other = ScoreMap::new();
        other.insert(String::from("tag_acc"), ScoreValue::Scalar(0.875));
        other.insert(String::from("speed"), ScoreValue::Scalar(4200.5));
        let info = TrainingStepInfo {
            epoch: 1,
            step: 200,
            losses,
            scores: BTreeMap::new(),
            other_scores: other,
            score: Some(0.88),
            elapsed_secs: 1.5,
        };
        logger.log_step(Some(&info)).unwrap();

        // Missing values step: missing loss, missing score, missing aggregate score -> "-" / null.
        let missing_info = TrainingStepInfo {
            epoch: 2,
            step: 400,
            losses: BTreeMap::new(),
            scores: BTreeMap::new(),
            other_scores: ScoreMap::new(),
            score: None,
            elapsed_secs: 2.0,
        };
        logger.log_step(Some(&missing_info)).unwrap();
        logger.finalize().unwrap();

        let rendered = buf.as_text();
        assert!(rendered.contains("LOSS TAGGER"));
        assert!(rendered.contains("VERY_LONG_..."));
        assert!(rendered.contains("TAG_ACC"));
        assert!(rendered.contains("SPEED"));
        assert!(rendered.contains("87.50")); // tag_acc * 100
        assert!(rendered.contains("4200.50")); // speed NOT multiplied by 100
        assert!(rendered.contains("0.88")); // aggregate score NOT multiplied by 100
        assert!(rendered.contains("  -")); // missing cell marker

        let jsonl = fs::read_to_string(&log_path).unwrap();
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"tag_acc\":87.5"));
        assert!(lines[0].contains("\"very_long_metric_name\":null"));
        assert!(lines[1].contains("\"score\":null"));

        // Existing output_file emits warning and disables overwriting.
        let buf2 = SharedBuf::default();
        let mut logger2 = ConsoleLogger::with_writer(
            buf2.clone(),
            ConsoleLoggerOptions {
                progress_bar: None,
                console_output: true,
                output_file: Some(log_path.clone()),
            },
        )
        .unwrap();
        logger2.setup(&nlp).unwrap();
        logger2.log_step(Some(&info)).unwrap();
        logger2.finalize().unwrap();
        assert!(buf2.as_text().contains("Saving logs is disabled"));
        assert_eq!(fs::read_to_string(&log_path).unwrap(), jsonl);

        let _ = fs::remove_dir_all(&dir);
    }
}
