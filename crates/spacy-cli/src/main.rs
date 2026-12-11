//! Thin binary entry point for the `spacy` CLI (`DQ-219`, `DQ-220`).

#![deny(unsafe_code)]

use std::process::ExitCode;

// DD:DQ-219 — Keep src/main.rs a thin wrapper delegating to spacy_cli::run_cli_from_args.
// DD:DQ-220 — Map CLI result to exit codes 0 (success), 1 (runtime error), and 2 (usage error).

fn main() -> ExitCode {
    let io = spacy_cli::CliIo::stdio();
    let code = spacy_cli::run_cli_from_args(std::env::args_os(), &io);
    ExitCode::from(code)
}
