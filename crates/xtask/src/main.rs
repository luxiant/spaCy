//! Workspace automation tasks for ledger validation, core dependency isolation checks,
//! and unified CI execution.
//!
//! Supported commands:
//! - `cargo xtask check-ledger`: validates `docs/decisions/` registers and `// DD:` markers.
//! - `cargo xtask check-isolation`: verifies root `spacy-resf` normal dependencies exclude satellite and CLI crates.
//! - `cargo xtask ci`: runs formatting, lints, tests, docs, ledger, and isolation checks sequentially.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde_json::Value;

// DD:DQ-5 — Enforce minimal core field schema across all five decision ledger registers.
// DD:DQ-6 — Implement ledger validation and unified CI runner in pure Rust xtask.
// DD:DQ-236 — Enforce unidirectional satellite-to-core isolation boundary in workspace checks.
// DD:DQ-237 — Add cargo xtask check-isolation using cargo tree and integrate it as Step 6/6 of cargo xtask ci.
// DD:DQ-286 — Extend check-isolation blacklist with transformer external crates and burn while keeping core 10 untouched.
// DD:DQ-319 — Extend check-isolation blacklist with minijinja while preserving core 10 and 81 external crates.
// DD:DQ-358 — Sync check-isolation target and core 10 whitelist to spacy-resf workspace package names.
// DD:DQ-374 — Extend check-isolation blacklist with morpheme_segmentation and verify lang-archive ledger scanning.

const EXPECTED_SCHEMA_VERSION: &str = "1.0";
const ALLOWED_DECISION_STATUSES: &[&str] = &["active", "superseded", "deprecated"];
const ALLOWED_DEFERRED_STATES: &[&str] = &["살아 있음", "발화", "닫힘"];
const REGISTERS: &[&str] = &[
    "invariants",
    "decisions",
    "deferred",
    "rejected",
    "glossary",
];
const SCAN_ROOTS: &[&str] = &["src", "crates"];
const ALLOWED_CORE_WORKSPACE_CRATES: &[&str] = &[
    "spacy-resf",
    "spacy-resf-infra",
    "spacy-resf-tensor",
    "spacy-resf-alignments",
    "spacy-resf-core",
    "spacy-resf-language",
    "spacy-resf-rules",
    "spacy-resf-ml",
    "spacy-resf-training",
    "spacy-resf-displacy",
];
const FORBIDDEN_EXTERNAL_CRATES: &[&str] = &[
    "udpipe-resf",
    "stanza-resf",
    "docling",
    "candle-core",
    "candle-nn",
    "candle-transformers",
    "tokenizers",
    "safetensors",
    "hf-hub",
    "burn",
    "ort",
    "clap",
    "ureq",
    "tar",
    "zip",
    "minijinja",
    "morpheme_segmentation",
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct LedgerReport {
    counts_by_register: BTreeMap<String, usize>,
    total_entries: usize,
    total_dd_markers: usize,
    matched_dd_ids: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedTreePackages {
    workspace_crates: BTreeSet<String>,
    external_crates: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IsolationReport {
    workspace_crates: BTreeSet<String>,
    external_crate_count: usize,
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(subcommand) = args.next() else {
        eprintln!("Usage: cargo xtask <check-ledger|check-isolation|ci>");
        return ExitCode::FAILURE;
    };

    if let Some(extra) = args.next() {
        eprintln!("Unexpected extra argument: {extra}");
        eprintln!("Usage: cargo xtask <check-ledger|check-isolation|ci>");
        return ExitCode::FAILURE;
    }

    let workspace_root = match resolve_workspace_root() {
        Ok(root) => root,
        Err(err) => {
            eprintln!("Failed to locate workspace root: {err}");
            return ExitCode::FAILURE;
        }
    };

    match subcommand.as_str() {
        "check-ledger" => match run_check_ledger(&workspace_root) {
            Ok(report) => {
                print_ledger_report(&report);
                ExitCode::SUCCESS
            }
            Err(errors) => {
                for err in &errors {
                    eprintln!("check-ledger error: {err}");
                }
                ExitCode::FAILURE
            }
        },
        "check-isolation" => match run_check_isolation(&workspace_root) {
            Ok(report) => {
                print_isolation_report(&report);
                ExitCode::SUCCESS
            }
            Err(errors) => {
                for err in &errors {
                    eprintln!("check-isolation error: {err}");
                }
                ExitCode::FAILURE
            }
        },
        "ci" => match run_ci(&workspace_root) {
            Ok(()) => {
                println!("\nAll CI gates passed.");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("CI failed: {err}");
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!("Unknown subcommand: {other}");
            eprintln!("Usage: cargo xtask <check-ledger|check-isolation|ci>");
            ExitCode::FAILURE
        }
    }
}

fn resolve_workspace_root() -> Result<PathBuf, String> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(Path::parent)
        && root.join("Cargo.toml").is_file()
    {
        return Ok(root.to_path_buf());
    }
    env::current_dir().map_err(|err| err.to_string())
}

fn print_ledger_report(report: &LedgerReport) {
    println!("check-ledger: OK");
    for reg in REGISTERS {
        let count = report.counts_by_register.get(*reg).copied().unwrap_or(0);
        println!("  {reg}.json: {count} entries");
    }
    println!("  total entries: {}", report.total_entries);
    println!("  DD markers found: {}", report.total_dd_markers);
    if !report.matched_dd_ids.is_empty() {
        let summary: Vec<String> = report
            .matched_dd_ids
            .iter()
            .map(|(id, count)| format!("{id}({count})"))
            .collect();
        println!("  matched DD IDs: {}", summary.join(", "));
    }
}

fn print_isolation_report(report: &IsolationReport) {
    println!("check-isolation: OK");
    let ws_list: Vec<&str> = report.workspace_crates.iter().map(String::as_str).collect();
    println!(
        "  workspace crates ({}): {}",
        ws_list.len(),
        ws_list.join(", ")
    );
    println!("  external normal crates: {}", report.external_crate_count);
}

fn run_ci(workspace_root: &Path) -> Result<(), String> {
    let cargo_bin = env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));

    run_command(
        workspace_root,
        &cargo_bin,
        &["fmt", "--all", "--", "--check"],
        &[],
        "Step 1/6: cargo fmt --all -- --check",
    )?;
    run_command(
        workspace_root,
        &cargo_bin,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        &[],
        "Step 2/6: cargo clippy --workspace --all-targets -- -D warnings",
    )?;
    run_command(
        workspace_root,
        &cargo_bin,
        &["test", "--workspace"],
        &[],
        "Step 3/6: cargo test --workspace",
    )?;
    run_command(
        workspace_root,
        &cargo_bin,
        &["doc", "--workspace", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings")],
        "Step 4/6: RUSTDOCFLAGS=\"-D warnings\" cargo doc --workspace --no-deps",
    )?;

    println!("\n=== Step 5/6: check-ledger ===");
    let ledger_report = run_check_ledger(workspace_root).map_err(|errors| errors.join("\n"))?;
    print_ledger_report(&ledger_report);

    println!("\n=== Step 6/6: check-isolation ===");
    let isolation_report =
        run_check_isolation(workspace_root).map_err(|errors| errors.join("\n"))?;
    print_isolation_report(&isolation_report);
    Ok(())
}

fn run_check_isolation(workspace_root: &Path) -> Result<IsolationReport, Vec<String>> {
    let cargo_bin = env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));
    let output = Command::new(&cargo_bin)
        .current_dir(workspace_root)
        .args([
            "tree",
            "-p",
            "spacy-resf",
            "--prefix",
            "none",
            "--edges",
            "normal",
        ])
        .output()
        .map_err(|err| vec![format!("failed to execute `cargo tree`: {err}")])?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(vec![format!(
            "`cargo tree -p spacy-resf --prefix none --edges normal` exited with status {}: {}",
            output.status,
            stderr.trim()
        )]);
    }

    let stdout = String::from_utf8(output.stdout)
        .map_err(|err| vec![format!("invalid UTF-8 in `cargo tree` output: {err}")])?;
    let canonical_root =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let parsed = parse_cargo_tree_packages(&stdout, &canonical_root.to_string_lossy());
    validate_spacy_isolation(&parsed)
}

fn parse_cargo_tree_packages(stdout: &str, workspace_root: &str) -> ParsedTreePackages {
    let normalized_root = workspace_root.replace('\\', "/");
    let trimmed_root = normalized_root.trim_end_matches('/');
    let ws_prefix = format!("({trimmed_root}");

    let mut workspace_crates = BTreeSet::new();
    let mut external_crates = BTreeSet::new();

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(pkg_name) = line.split_whitespace().next() else {
            continue;
        };
        let normalized_line = line.replace('\\', "/");
        let is_workspace = normalized_line.find(&ws_prefix).is_some_and(|idx| {
            let after = &normalized_line[idx + ws_prefix.len()..];
            after.starts_with(')') || after.starts_with('/')
        });
        if is_workspace {
            workspace_crates.insert(pkg_name.to_string());
        } else {
            external_crates.insert(pkg_name.to_string());
        }
    }

    ParsedTreePackages {
        workspace_crates,
        external_crates,
    }
}

fn validate_spacy_isolation(parsed: &ParsedTreePackages) -> Result<IsolationReport, Vec<String>> {
    let mut errors = Vec::new();

    if !parsed.workspace_crates.contains("spacy-resf") {
        errors.push(String::from(
            "cargo tree output did not contain root workspace package `spacy-resf`",
        ));
    }

    for pkg in &parsed.workspace_crates {
        if !ALLOWED_CORE_WORKSPACE_CRATES.contains(&pkg.as_str()) {
            errors.push(format!(
                "unapproved workspace crate `{pkg}` found in `spacy-resf` normal dependency tree (allowed: {})",
                ALLOWED_CORE_WORKSPACE_CRATES.join(", ")
            ));
        }
    }

    for pkg in parsed
        .external_crates
        .iter()
        .chain(parsed.workspace_crates.iter())
    {
        if FORBIDDEN_EXTERNAL_CRATES.contains(&pkg.as_str()) {
            errors.push(format!(
                "forbidden isolated crate `{pkg}` found in `spacy-resf` normal dependency tree"
            ));
        }
    }

    if errors.is_empty() {
        Ok(IsolationReport {
            workspace_crates: parsed.workspace_crates.clone(),
            external_crate_count: parsed.external_crates.len(),
        })
    } else {
        Err(errors)
    }
}

fn run_command(
    workspace_root: &Path,
    program: &str,
    args: &[&str],
    envs: &[(&str, &str)],
    label: &str,
) -> Result<(), String> {
    println!("\n=== {label} ===");
    let mut cmd = Command::new(program);
    cmd.current_dir(workspace_root).args(args);
    for (key, value) in envs {
        cmd.env(key, value);
    }

    let status = cmd
        .status()
        .map_err(|err| format!("failed to execute `{label}`: {err}"))?;

    if !status.success() {
        return Err(format!("`{label}` exited with status {status}"));
    }
    Ok(())
}

fn run_check_ledger(workspace_root: &Path) -> Result<LedgerReport, Vec<String>> {
    let decisions_dir = workspace_root.join("docs").join("decisions");
    let mut errors = Vec::new();
    let mut global_ids = BTreeSet::new();
    let mut counts_by_register = BTreeMap::new();
    let mut total_entries = 0usize;

    for &register in REGISTERS {
        let path = decisions_dir.join(format!("{register}.json"));
        let raw = match fs::read_to_string(&path) {
            Ok(content) => content,
            Err(err) => {
                errors.push(format!("failed to read `{}`: {err}", path.display()));
                continue;
            }
        };

        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(val) => val,
            Err(err) => {
                errors.push(format!("invalid JSON in `{}`: {err}", path.display()));
                continue;
            }
        };

        let Some(root_obj) = parsed.as_object() else {
            errors.push(format!(
                "`{}` top-level value must be a JSON object",
                path.display()
            ));
            continue;
        };

        match root_obj.get("register").and_then(Value::as_str) {
            Some(found) if found == register => {}
            Some(found) => errors.push(format!(
                "`{}` has register `{found}`, expected `{register}`",
                path.display()
            )),
            None => errors.push(format!(
                "`{}` missing string field `register`",
                path.display()
            )),
        }

        match root_obj.get("schema_version").and_then(Value::as_str) {
            Some(ver) if ver == EXPECTED_SCHEMA_VERSION => {}
            Some(ver) => errors.push(format!(
                "`{}` has schema_version `{ver}`, expected `{EXPECTED_SCHEMA_VERSION}`",
                path.display()
            )),
            None => errors.push(format!(
                "`{}` missing string field `schema_version`",
                path.display()
            )),
        }

        let Some(entries) = root_obj.get("entries").and_then(Value::as_array) else {
            errors.push(format!(
                "`{}` missing array field `entries`",
                path.display()
            ));
            continue;
        };

        counts_by_register.insert(register.to_string(), entries.len());
        total_entries += entries.len();

        for (index, entry) in entries.iter().enumerate() {
            validate_entry(register, &path, index, entry, &mut global_ids, &mut errors);
        }
    }

    let mut total_dd_markers = 0usize;
    let mut matched_dd_ids = BTreeMap::new();
    let mut rs_files = Vec::new();
    for root_name in SCAN_ROOTS {
        let dir = workspace_root.join(root_name);
        if dir.is_dir() {
            collect_rs_files(&dir, &mut rs_files, &mut errors);
        }
    }
    rs_files.sort();

    for rs_path in &rs_files {
        let content = match fs::read_to_string(rs_path) {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("failed to read `{}`: {err}", rs_path.display()));
                continue;
            }
        };

        for (line_no, marker_result) in extract_dd_markers(&content) {
            match marker_result {
                Ok(id) => {
                    total_dd_markers += 1;
                    if global_ids.contains(&id) {
                        *matched_dd_ids.entry(id).or_insert(0) += 1;
                    } else {
                        errors.push(format!(
                            "dangling DD marker `{id}` at {}:{line_no} (not found in docs/decisions/)",
                            rs_path.display()
                        ));
                    }
                }
                Err(msg) => {
                    errors.push(format!("{msg} at {}:{line_no}", rs_path.display()));
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(LedgerReport {
            counts_by_register,
            total_entries,
            total_dd_markers,
            matched_dd_ids,
        })
    } else {
        Err(errors)
    }
}

fn validate_entry(
    register: &str,
    path: &Path,
    index: usize,
    entry: &Value,
    global_ids: &mut BTreeSet<String>,
    errors: &mut Vec<String>,
) {
    let Some(obj) = entry.as_object() else {
        errors.push(format!(
            "`{}` entry #{index} must be a JSON object",
            path.display()
        ));
        return;
    };

    let ctx = format!("`{}` entry #{index}", path.display());

    if let Some(id) = require_non_empty_str(obj, "id", &ctx, errors) {
        if !is_valid_id_for_register(register, id) {
            errors.push(format!(
                "{ctx}: invalid id `{id}` for register `{register}`"
            ));
        }
        if !global_ids.insert(id.to_string()) {
            errors.push(format!("{ctx}: duplicate global id `{id}`"));
        }
    }

    if let Some(source) = require_non_empty_str(obj, "source", &ctx, errors)
        && !is_valid_source(source)
    {
        errors.push(format!(
            "{ctx}: invalid source `{source}` (expected `<arc>-<n> (YYYY-MM-DD)`)"
        ));
    }

    match register {
        "invariants" => {
            require_non_empty_str(obj, "title", &ctx, errors);
            require_non_empty_str(obj, "statement", &ctx, errors);
            require_non_empty_str(obj, "basis", &ctx, errors);
        }
        "decisions" => {
            require_non_empty_str(obj, "title", &ctx, errors);
            require_non_empty_str(obj, "statement", &ctx, errors);
            require_non_empty_str(obj, "basis", &ctx, errors);
            if let Some(status) = require_non_empty_str(obj, "status", &ctx, errors)
                && !ALLOWED_DECISION_STATUSES.contains(&status)
            {
                errors.push(format!(
                    "{ctx}: invalid status `{status}` (allowed: {})",
                    ALLOWED_DECISION_STATUSES.join(", ")
                ));
            }
        }
        "deferred" => {
            require_non_empty_str(obj, "title", &ctx, errors);
            require_non_empty_str(obj, "reason", &ctx, errors);
            require_non_empty_str(obj, "reopen_trigger", &ctx, errors);
            if let Some(state) = require_non_empty_str(obj, "state", &ctx, errors)
                && !ALLOWED_DEFERRED_STATES.contains(&state)
            {
                errors.push(format!(
                    "{ctx}: invalid state `{state}` (allowed: {})",
                    ALLOWED_DEFERRED_STATES.join(", ")
                ));
            }
        }
        "rejected" => {
            require_non_empty_str(obj, "title", &ctx, errors);
            require_non_empty_str(obj, "killing_reason", &ctx, errors);
            match obj.get("reopen_trigger") {
                Some(Value::Null) => {}
                Some(Value::String(text)) if !text.trim().is_empty() => {}
                Some(Value::String(_)) => errors.push(format!(
                    "{ctx}: field `reopen_trigger` must be null or a non-empty string"
                )),
                Some(_) => errors.push(format!(
                    "{ctx}: field `reopen_trigger` must be string or null"
                )),
                None => errors.push(format!("{ctx}: missing required field `reopen_trigger`")),
            }
        }
        "glossary" => {
            require_non_empty_str(obj, "term", &ctx, errors);
            require_non_empty_str(obj, "definition", &ctx, errors);
        }
        _ => errors.push(format!("{ctx}: unknown register `{register}`")),
    }
}

fn require_non_empty_str<'a>(
    obj: &'a serde_json::Map<String, Value>,
    field: &str,
    ctx: &str,
    errors: &mut Vec<String>,
) -> Option<&'a str> {
    match obj.get(field) {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.as_str()),
        Some(Value::String(_)) => {
            errors.push(format!("{ctx}: field `{field}` must not be empty"));
            None
        }
        Some(_) => {
            errors.push(format!("{ctx}: field `{field}` must be a string"));
            None
        }
        None => {
            errors.push(format!("{ctx}: missing required field `{field}`"));
            None
        }
    }
}

fn is_valid_id_for_register(register: &str, id: &str) -> bool {
    match register {
        "invariants" => id
            .strip_prefix("F-")
            .is_some_and(is_positive_int_no_leading_zero),
        "decisions" => id
            .strip_prefix("DQ-")
            .is_some_and(is_positive_int_no_leading_zero),
        "deferred" => id
            .strip_prefix("O-")
            .is_some_and(is_positive_int_no_leading_zero),
        "rejected" => id.strip_prefix("rej:").is_some_and(is_kebab_slug),
        "glossary" => id.strip_prefix("term:").is_some_and(is_kebab_slug),
        _ => false,
    }
}

fn is_positive_int_no_leading_zero(text: &str) -> bool {
    let mut bytes = text.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !matches!(first, b'1'..=b'9') {
        return false;
    }
    bytes.all(|b| b.is_ascii_digit())
}

fn is_kebab_slug(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    text.split('-').all(|segment| {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    })
}

fn is_valid_source(source: &str) -> bool {
    let Some((phase, rest)) = source.split_once(" (") else {
        return false;
    };
    let Some(date) = rest.strip_suffix(')') else {
        return false;
    };
    let Some((arc, num)) = phase.rsplit_once('-') else {
        return false;
    };
    if !is_lowercase_kebab_arc(arc) {
        return false;
    }
    if !is_positive_int_no_leading_zero(num) {
        return false;
    }
    is_valid_iso_date(date)
}

fn is_lowercase_kebab_arc(arc: &str) -> bool {
    !arc.is_empty()
        && arc
            .split('-')
            .all(|segment| !segment.is_empty() && segment.bytes().all(|b| b.is_ascii_lowercase()))
}

fn is_valid_iso_date(date: &str) -> bool {
    let bytes = date.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let year_ok = bytes[0..4].iter().all(u8::is_ascii_digit);
    let month = date[5..7].parse::<u32>().ok();
    let day = date[8..10].parse::<u32>().ok();
    match (year_ok, month, day) {
        (true, Some(m), Some(d)) => (1..=12).contains(&m) && (1..=31).contains(&d),
        _ => false,
    }
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>, errors: &mut Vec<String>) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            errors.push(format!("failed to read dir `{}`: {err}", dir.display()));
            return;
        }
    };

    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                errors.push(format!(
                    "failed to inspect entry in `{}`: {err}",
                    dir.display()
                ));
                continue;
            }
        };
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out, errors);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// Extract `// DD:<ID>` markers from Rust source lines, ignoring `//` inside string literals.
fn extract_dd_markers(source: &str) -> Vec<(usize, Result<String, String>)> {
    let mut results = Vec::new();
    for (idx, line) in source.lines().enumerate() {
        if let Some(comment) = find_line_comment(line) {
            let trimmed = comment.trim_start();
            if let Some(after_prefix) = trimmed.strip_prefix("DD:") {
                let id_token = after_prefix.split_whitespace().next().unwrap_or("");
                if id_token.is_empty() {
                    results.push((idx + 1, Err(String::from("empty DD marker"))));
                } else {
                    results.push((idx + 1, Ok(id_token.to_string())));
                }
            }
        }
    }
    results
}

fn find_line_comment(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    while i < bytes.len() {
        if in_string {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'"' {
            in_string = true;
            i += 1;
            continue;
        }

        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return Some(&line[i + 2..]);
        }

        i += 1;
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_workspace(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "spacy_xtask_test_{name}_{}_{id}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(dir.join("docs").join("decisions")).unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        dir
    }

    fn write_valid_ledger(root: &Path) {
        let dec_dir = root.join("docs").join("decisions");
        fs::write(
            dec_dir.join("invariants.json"),
            r#"{"register":"invariants","schema_version":"1.0","entries":[{"id":"F-1","title":"T","statement":"S","basis":"B","source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();
        fs::write(
            dec_dir.join("decisions.json"),
            r#"{"register":"decisions","schema_version":"1.0","entries":[{"id":"DQ-1","title":"T","statement":"S","basis":"B","source":"infra-1 (2026-12-09)","status":"active"}]}"#,
        )
        .unwrap();
        fs::write(
            dec_dir.join("deferred.json"),
            r#"{"register":"deferred","schema_version":"1.0","entries":[{"id":"O-1","title":"T","reason":"R","reopen_trigger":"RT","state":"살아 있음","source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();
        fs::write(
            dec_dir.join("rejected.json"),
            r#"{"register":"rejected","schema_version":"1.0","entries":[{"id":"rej:demo-item","title":"T","killing_reason":"K","reopen_trigger":null,"source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();
        fs::write(
            dec_dir.join("glossary.json"),
            r#"{"register":"glossary","schema_version":"1.0","entries":[{"id":"term:demo-term","term":"Demo","definition":"Def","source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();
    }

    #[test]
    fn valid_ledger_and_dd_markers_pass() {
        let root = temp_workspace("valid");
        write_valid_ledger(&root);
        fs::write(
            root.join("src").join("lib.rs"),
            "// DD:DQ-1 — Valid marker.\n// DD:rej:demo-item — Valid rejected marker.\n",
        )
        .unwrap();

        let report = run_check_ledger(&root).unwrap();
        assert_eq!(report.total_entries, 5);
        assert_eq!(report.total_dd_markers, 2);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn detects_duplicate_id() {
        let root = temp_workspace("dup_id");
        write_valid_ledger(&root);
        fs::write(
            root.join("docs").join("decisions").join("invariants.json"),
            r#"{"register":"invariants","schema_version":"1.0","entries":[{"id":"F-1","title":"A","statement":"S","basis":"B","source":"infra-1 (2026-12-09)"},{"id":"F-1","title":"B","statement":"S","basis":"B","source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();

        let errs = run_check_ledger(&root).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("duplicate global id")));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn detects_invalid_prefix() {
        let root = temp_workspace("bad_prefix");
        write_valid_ledger(&root);
        fs::write(
            root.join("docs").join("decisions").join("decisions.json"),
            r#"{"register":"decisions","schema_version":"1.0","entries":[{"id":"F-99","title":"T","statement":"S","basis":"B","source":"infra-1 (2026-12-09)","status":"active"}]}"#,
        )
        .unwrap();

        let errs = run_check_ledger(&root).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("invalid id")));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn detects_missing_required_field() {
        let root = temp_workspace("missing_field");
        write_valid_ledger(&root);
        fs::write(
            root.join("docs").join("decisions").join("invariants.json"),
            r#"{"register":"invariants","schema_version":"1.0","entries":[{"id":"F-1","title":"T","statement":"S","source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();

        let errs = run_check_ledger(&root).unwrap_err();
        assert!(
            errs.iter()
                .any(|e| e.contains("missing required field `basis`"))
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn detects_forbidden_status_and_state() {
        let root = temp_workspace("bad_vocab");
        write_valid_ledger(&root);
        fs::write(
            root.join("docs").join("decisions").join("decisions.json"),
            r#"{"register":"decisions","schema_version":"1.0","entries":[{"id":"DQ-1","title":"T","statement":"S","basis":"B","source":"infra-1 (2026-12-09)","status":"draft"}]}"#,
        )
        .unwrap();
        fs::write(
            root.join("docs").join("decisions").join("deferred.json"),
            r#"{"register":"deferred","schema_version":"1.0","entries":[{"id":"O-1","title":"T","reason":"R","reopen_trigger":"RT","state":"보류","source":"infra-1 (2026-12-09)"}]}"#,
        )
        .unwrap();

        let errs = run_check_ledger(&root).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("invalid status")));
        assert!(errs.iter().any(|e| e.contains("invalid state")));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn detects_dangling_dd_marker() {
        let root = temp_workspace("dangling_dd");
        write_valid_ledger(&root);
        fs::write(
            root.join("src").join("lib.rs"),
            "// DD:DQ-999 — Does not exist in ledger.\n",
        )
        .unwrap();

        let errs = run_check_ledger(&root).unwrap_err();
        assert!(
            errs.iter()
                .any(|e| e.contains("dangling DD marker `DQ-999`"))
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn ignores_dd_inside_string_literal() {
        let markers = extract_dd_markers("let msg = \"// DD:DQ-999\";\n// DD:DQ-1 — real marker\n");
        assert_eq!(markers.len(), 1);
        assert_eq!(markers[0], (2, Ok(String::from("DQ-1"))));
    }

    #[test]
    fn validates_hyphenated_arc_sources_and_rejects_malformed() {
        assert!(is_valid_source("infra-1 (2026-12-09)"));
        assert!(is_valid_source("sat-bridge-1 (2026-12-15)"));
        assert!(is_valid_source("sat-bridge-12 (2026-12-15)"));
        assert!(is_valid_source("pkg-docs-1 (2026-12-17)"));
        assert!(is_valid_source("lang-archive-1 (2026-12-31)"));

        assert!(!is_valid_source("sat--bridge-1 (2026-12-15)"));
        assert!(!is_valid_source("-sat-1 (2026-12-15)"));
        assert!(!is_valid_source("sat-0 (2026-12-15)"));
        assert!(!is_valid_source("sat-01 (2026-12-15)"));
        assert!(!is_valid_source("SAT-1 (2026-12-15)"));
        assert!(!is_valid_source("sat--1 (2026-12-15)"));
    }

    #[test]
    fn isolation_passes_for_approved_core_ten_crates() {
        let tree_out = "\
spacy-resf v1.0.0 (/ws/spacy)
spacy-resf-infra v1.0.0 (/ws/spacy/crates/spacy-infra)
spacy-resf-tensor v1.0.0 (/ws/spacy/crates/spacy-tensor)
spacy-resf-alignments v1.0.0 (/ws/spacy/crates/spacy-alignments)
spacy-resf-core v1.0.0 (/ws/spacy/crates/spacy-core)
spacy-resf-language v1.0.0 (/ws/spacy/crates/spacy-language)
spacy-resf-rules v1.0.0 (/ws/spacy/crates/spacy-rules)
spacy-resf-ml v1.0.0 (/ws/spacy/crates/spacy-ml)
spacy-resf-training v1.0.0 (/ws/spacy/crates/spacy-training)
spacy-resf-displacy v1.0.0 (/ws/spacy/crates/spacy-displacy)
serde v1.0.229
serde_derive v1.0.229 (proc-macro)
faer v0.24.4 (*)
";
        let parsed = parse_cargo_tree_packages(tree_out, "/ws/spacy");
        let report = validate_spacy_isolation(&parsed).unwrap();
        assert_eq!(report.workspace_crates.len(), 10);
        assert_eq!(report.external_crate_count, 3);
    }

    #[test]
    fn isolation_rejects_unapproved_workspace_satellite_and_cli_crates() {
        let tree_out = "\
spacy-resf v1.0.0 (/ws/spacy)
spacy-resf-infra v1.0.0 (/ws/spacy/crates/spacy-infra)
spacy-resf-udpipe v1.0.0 (/ws/spacy/crates/spacy-udpipe)
spacy-resf-stanza v1.0.0 (/ws/spacy/crates/spacy-stanza)
spacy-resf-cli v1.0.0 (/ws/spacy/crates/spacy-cli)
xtask v1.0.0 (/ws/spacy/crates/xtask)
";
        let parsed = parse_cargo_tree_packages(tree_out, "/ws/spacy");
        let errs = validate_spacy_isolation(&parsed).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("spacy-resf-udpipe")));
        assert!(errs.iter().any(|e| e.contains("spacy-resf-stanza")));
        assert!(errs.iter().any(|e| e.contains("spacy-resf-cli")));
        assert!(errs.iter().any(|e| e.contains("xtask")));
    }

    #[test]
    fn isolation_rejects_forbidden_external_crates() {
        let tree_out = "\
spacy-resf v1.0.0 (/ws/spacy)
spacy-resf-infra v1.0.0 (/ws/spacy/crates/spacy-infra)
udpipe-resf v1.0.0
stanza-resf v1.0.0
docling v2.100.0
candle-core v0.11.1
candle-nn v0.11.1
candle-transformers v0.11.1
tokenizers v0.23.2
safetensors v0.8.0
hf-hub v0.4.3
burn v0.23.0
ort v2.0.0
clap v4.6.10
ureq v3.6.0
tar v0.4.46
zip v2.6.1
minijinja v3.1.0
morpheme_segmentation v1.1.0
";
        let parsed = parse_cargo_tree_packages(tree_out, "/ws/spacy");
        let errs = validate_spacy_isolation(&parsed).unwrap_err();
        for forbidden in FORBIDDEN_EXTERNAL_CRATES {
            assert!(
                errs.iter().any(|e| e.contains(forbidden)),
                "expected error for forbidden crate `{forbidden}`, got: {errs:?}"
            );
        }
    }

    #[test]
    fn isolation_rejects_spacy_transformers_and_transformer_blacklist_entries() {
        assert!(is_valid_source("sat-transformers-1 (2026-12-16)"));
        let tree_out = "\
spacy-resf v1.0.0 (/ws/spacy)
spacy-resf-transformers v1.0.0 (/ws/spacy/crates/spacy-transformers)
candle-nn v0.11.1
candle-transformers v0.11.1
tokenizers v0.23.2
safetensors v0.8.0
hf-hub v0.4.3
burn v0.23.0
";
        let parsed = parse_cargo_tree_packages(tree_out, "/ws/spacy");
        let errs = validate_spacy_isolation(&parsed).unwrap_err();
        for expected in [
            "spacy-resf-transformers",
            "candle-nn",
            "candle-transformers",
            "tokenizers",
            "safetensors",
            "hf-hub",
            "burn",
        ] {
            assert!(
                errs.iter().any(|e| e.contains(expected)),
                "expected isolation failure for `{expected}`, got: {errs:?}"
            );
        }
    }

    #[test]
    fn isolation_rejects_spacy_llm_and_minijinja_blacklist() {
        assert!(is_valid_source("sat-llm-1 (2026-12-16)"));
        let tree_out = "\
spacy-resf v1.0.0 (/ws/spacy)
spacy-resf-llm v1.0.0 (/ws/spacy/crates/spacy-llm)
minijinja v3.1.0
";
        let parsed = parse_cargo_tree_packages(tree_out, "/ws/spacy");
        let errs = validate_spacy_isolation(&parsed).unwrap_err();
        for expected in ["spacy-resf-llm", "minijinja"] {
            assert!(
                errs.iter().any(|e| e.contains(expected)),
                "expected isolation failure for `{expected}`, got: {errs:?}"
            );
        }
    }

    #[test]
    fn isolation_rejects_spacy_community_pipeline_and_morpheme_segmentation_and_scans_dd() {
        assert!(is_valid_source("lang-archive-1 (2026-12-31)"));
        assert!(FORBIDDEN_EXTERNAL_CRATES.contains(&"morpheme_segmentation"));

        let tree_out = "\
spacy-resf v1.0.0 (/ws/spacy)
spacy-resf-community-pipeline v1.0.0 (/ws/spacy/crates/spacy-community-pipeline)
morpheme_segmentation v1.1.0
";
        let parsed = parse_cargo_tree_packages(tree_out, "/ws/spacy");
        let errs = validate_spacy_isolation(&parsed).unwrap_err();
        for expected in ["spacy-resf-community-pipeline", "morpheme_segmentation"] {
            assert!(
                errs.iter().any(|e| e.contains(expected)),
                "expected isolation failure for `{expected}`, got: {errs:?}"
            );
        }

        let root = temp_workspace("community_dd");
        write_valid_ledger(&root);
        let sat_src = root
            .join("crates")
            .join("spacy-community-pipeline")
            .join("src");
        fs::create_dir_all(&sat_src).unwrap();
        fs::write(sat_src.join("lib.rs"), "// DD:DQ-1 — Satellite marker.\n").unwrap();
        let report = run_check_ledger(&root).unwrap();
        assert_eq!(report.total_dd_markers, 1);
        fs::remove_dir_all(&root).unwrap();
    }
}
