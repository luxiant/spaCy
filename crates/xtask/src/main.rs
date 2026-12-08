//! Workspace automation tasks for ledger validation and unified CI execution.
//!
//! Supported commands:
//! - `cargo xtask check-ledger`: validates `docs/decisions/` registers and `// DD:` markers.
//! - `cargo xtask ci`: runs formatting, lints, tests, docs, and ledger checks sequentially.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde_json::Value;

// DD:DQ-5 — Enforce minimal core field schema across all five decision ledger registers.
// DD:DQ-6 — Implement ledger validation and unified CI runner in pure Rust xtask.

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct LedgerReport {
    counts_by_register: BTreeMap<String, usize>,
    total_entries: usize,
    total_dd_markers: usize,
    matched_dd_ids: BTreeMap<String, usize>,
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(subcommand) = args.next() else {
        eprintln!("Usage: cargo xtask <check-ledger|ci>");
        return ExitCode::FAILURE;
    };

    if let Some(extra) = args.next() {
        eprintln!("Unexpected extra argument: {extra}");
        eprintln!("Usage: cargo xtask <check-ledger|ci>");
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
        "ci" => match run_ci(&workspace_root) {
            Ok(report) => {
                print_ledger_report(&report);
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
            eprintln!("Usage: cargo xtask <check-ledger|ci>");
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

fn run_ci(workspace_root: &Path) -> Result<LedgerReport, String> {
    let cargo_bin = env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));

    run_command(
        workspace_root,
        &cargo_bin,
        &["fmt", "--all", "--", "--check"],
        &[],
        "Step 1/5: cargo fmt --all -- --check",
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
        "Step 2/5: cargo clippy --workspace --all-targets -- -D warnings",
    )?;
    run_command(
        workspace_root,
        &cargo_bin,
        &["test", "--workspace"],
        &[],
        "Step 3/5: cargo test --workspace",
    )?;
    run_command(
        workspace_root,
        &cargo_bin,
        &["doc", "--workspace", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings")],
        "Step 4/5: RUSTDOCFLAGS=\"-D warnings\" cargo doc --workspace --no-deps",
    )?;

    println!("\n=== Step 5/5: check-ledger ===");
    run_check_ledger(workspace_root).map_err(|errors| errors.join("\n"))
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
    let Some((arc, num)) = phase.split_once('-') else {
        return false;
    };
    if arc.is_empty() || !arc.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    if !is_positive_int_no_leading_zero(num) {
        return false;
    }
    is_valid_iso_date(date)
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
}
