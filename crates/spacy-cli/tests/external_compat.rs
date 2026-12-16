//! Tier 3 optional external-environment compatibility tests (`#[ignore]`, always compiled
//! with `--all-targets` to guarantee zero bit-rot) (`DQ-228`).
//!
//! Run manually when network access or a local Python `spaCy` installation is available:
//! - `cargo test -p spacy-resf-cli --test external_compat -- --ignored --nocapture`

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use spacy::LoadOptions;
use spacy::tokens::DocBin;
use spacy_cli::{CliIo, EXIT_SUCCESS, run_cli_from_args};

// DD:DQ-228 — Provide always-compiled #[ignore] Tier 3 live-network download and Python spaCy <-> Rust spacy cross-load tests.

#[test]
#[ignore = "requires live internet access to GitHub explosion/spacy-models releases"]
fn tier3_live_network_download_and_load_en_core_web_sm() {
    let install_dir =
        std::env::temp_dir().join(format!("spacy_tier3_live_dl_{}", std::process::id()));
    let _ = fs::remove_dir_all(&install_dir);
    fs::create_dir_all(&install_dir).unwrap();

    let (io, cap) = CliIo::captured();
    let code = run_cli_from_args(
        [
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        &io,
    );
    assert_eq!(
        code,
        EXIT_SUCCESS,
        "live download failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        cap.stdout(),
        cap.stderr()
    );

    let nlp = spacy::load_with_options(
        "en_core_web_sm",
        LoadOptions {
            search_paths: vec![install_dir.clone()],
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let doc = nlp
        .call("Apple is looking at buying U.K. startup for $1 billion.")
        .unwrap();
    assert!(!doc.is_empty());
    assert!(!doc.ents().is_empty());

    let _ = fs::remove_dir_all(&install_dir);
}

// DD:DQ-353 — Require explicit SPACY_PYTHON environment variable instead of implicit python3 fallback.
#[test]
#[ignore = "requires Python spaCy environment specified via SPACY_PYTHON"]
fn tier3_python_spacy_bidirectional_serialization_cross_load() {
    let py_bin = std::env::var("SPACY_PYTHON").expect(
        "set SPACY_PYTHON=/path/to/python3 (with spaCy installed) to run \
         tier3_python_spacy_bidirectional_serialization_cross_load",
    );
    let root = std::env::temp_dir().join(format!("spacy_tier3_py_compat_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let py_model_dir: PathBuf = root.join("py_model");
    let py_docbin_path: PathBuf = root.join("py_docs.spacy");
    let rs_model_dir: PathBuf = root.join("rs_model");
    let rs_docbin_path: PathBuf = root.join("rs_docs.spacy");

    // 1. Export a pipeline and DocBin from Python spaCy.
    let py_export = r#"
import sys, spacy
from spacy.tokens import DocBin

model_dir, docbin_path = sys.argv[1], sys.argv[2]
nlp = spacy.blank("en")
nlp.add_pipe("sentencizer")
nlp.to_disk(model_dir)

db = DocBin(store_user_data=True)
doc = nlp("Apple builds software. Rust runs fast.")
db.add(doc)
db.to_disk(docbin_path)
"#;
    let out = Command::new(&py_bin)
        .arg("-c")
        .arg(py_export)
        .arg(&py_model_dir)
        .arg(&py_docbin_path)
        .output()
        .expect("failed to invoke SPACY_PYTHON");
    assert!(
        out.status.success(),
        "Python export failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Load Python-exported model and DocBin in Rust spacy, run inference, and re-export.
    let nlp = spacy::load(&py_model_dir).unwrap();
    assert_eq!(nlp.lang(), "en");
    let db_in = DocBin::from_disk(&py_docbin_path).unwrap();
    let docs_in = db_in.get_docs(std::sync::Arc::clone(nlp.vocab())).unwrap();
    assert_eq!(docs_in.len(), 1);
    assert_eq!(docs_in[0].text(), "Apple builds software. Rust runs fast.");

    let rs_doc = nlp.call("Berlin grows. Tokyo shines.").unwrap();
    assert_eq!(rs_doc.sents().unwrap().len(), 2);
    nlp.to_disk(&rs_model_dir, &[]).unwrap();
    let mut db_out = DocBin::with_options(DocBin::new().attrs(), true).unwrap();
    db_out.add(&rs_doc).unwrap();
    db_out.to_disk(&rs_docbin_path).unwrap();

    // 3. Reload Rust-exported model and DocBin in Python spaCy.
    let py_import = r#"
import sys, spacy
from spacy.tokens import DocBin

model_dir, docbin_path = sys.argv[1], sys.argv[2]
nlp = spacy.load(model_dir)
doc = nlp("Hello world. Second sentence.")
assert len(list(doc.sents)) == 2

db = DocBin().from_disk(docbin_path)
docs = list(db.get_docs(nlp.vocab))
assert len(docs) == 1
assert docs[0].text == "Berlin grows. Tokyo shines."
"#;
    let out2 = Command::new(&py_bin)
        .arg("-c")
        .arg(py_import)
        .arg(&rs_model_dir)
        .arg(&rs_docbin_path)
        .output()
        .expect("failed to invoke SPACY_PYTHON for reload");
    assert!(
        out2.status.success(),
        "Python reload failed:\n{}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let _ = fs::remove_dir_all(&root);
}
