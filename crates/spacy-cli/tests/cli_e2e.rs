//! Tier 1 (offline full-lifecycle E2E + 16 subcommands + binary process + Zip Slip security)
//! and Tier 2 (offline Python `tarfile`/`json`/`zlib`/`msgpack` wire audit) tests (`DQ-228`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use spacy::displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy::tokens::{Doc, DocBin, SpanRecord};
use spacy::vocab::Vocab;
use spacy::{LoadOptions, SetEntsDefault};
use spacy_cli::{CliIo, EXIT_ERROR, EXIT_SUCCESS, EXIT_USAGE, run_cli_from_args};

// DD:DQ-228 — Verify all 16 CLI subcommands, full offline lifecycle E2E, binary exit codes, Zip Slip rejection, and Tier 2 Python wire audits.
// DD:DQ-381 — Exercise offline TcpListener E2E across community listing, SHA-256/size verification, attribution notices, and tamper/failure rejections.
// DD:DQ-382 — Validate both default MIT CLI and community-segmenters feature pipelines end-to-end offline.

fn temp_workspace(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("spacy_cli_e2e_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct MockHttpServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockHttpServer {
    fn start(routes: BTreeMap<String, (u16, Vec<u8>)>) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                        let mut buf = [0u8; 4096];
                        if let Ok(n) = stream.read(&mut buf) {
                            let req = String::from_utf8_lossy(&buf[..n]);
                            let path = req
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");
                            let (status, body) = routes
                                .get(path)
                                .cloned()
                                .unwrap_or_else(|| (404, b"Not Found".to_vec()));
                            let status_text = match status {
                                200 => "200 OK",
                                404 => "404 Not Found",
                                _ => "500 Internal Server Error",
                            };
                            let header = format!(
                                "HTTP/1.1 {status_text}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(header.as_bytes());
                            let _ = stream.write_all(&body);
                            let _ = stream.flush();
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            addr,
            stop,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn run_ok(args: &[&str]) -> (String, String) {
    let (io, cap) = CliIo::captured();
    let code = run_cli_from_args(args, &io);
    let out = cap.stdout();
    let err = cap.stderr();
    assert_eq!(
        code, EXIT_SUCCESS,
        "command {:?} failed with code {code}\nSTDOUT:\n{out}\nSTDERR:\n{err}",
        args
    );
    (out, err)
}

fn run_expect_code(args: &[&str], expected: u8) -> (String, String) {
    let (io, cap) = CliIo::captured();
    let code = run_cli_from_args(args, &io);
    let out = cap.stdout();
    let err = cap.stderr();
    assert_eq!(
        code, expected,
        "command {:?} expected exit {expected}, got {code}\nSTDOUT:\n{out}\nSTDERR:\n{err}",
        args
    );
    (out, err)
}

fn write_sample_conllu(path: &Path, repeat: usize) {
    let mut text = String::new();
    let templates = [
        "# sent = 1\n1\tApple\tapple\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\tname=B-ORG\n2\tbuilds\tbuild\tVERB\tVBZ\tNumber=Sing\t0\troot\t_\tO\n3\tfast\tfast\tADJ\tJJ\tDegree=Pos\t4\tamod\t_\tO\n4\tcode\tcode\tNOUN\tNN\tNumber=Sing\t2\tdobj\t_\tSpaceAfter=No|O\n5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\tO\n\n",
        "# sent = 2\n1\tBerlin\tberlin\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\tname=B-GPE\n2\tgrows\tgrow\tVERB\tVBZ\tNumber=Sing\t0\troot\t_\tO\n3\ttoday\ttoday\tNOUN\tNN\tNumber=Sing\t2\tdobj\t_\tSpaceAfter=No|O\n4\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\tO\n\n",
    ];
    for i in 0..repeat {
        text.push_str(templates[i % templates.len()]);
    }
    fs::write(path, text).unwrap();
}

#[test]
fn tier1_full_lifecycle_e2e_all_16_subcommands_and_tier2_python_audit() {
    let root = temp_workspace("lifecycle");

    // 1. init config (tagger + parser + ner + pretraining)
    let cfg_path = root.join("config.cfg");
    run_ok(&[
        "spacy-resf",
        "init",
        "config",
        cfg_path.to_str().unwrap(),
        "--lang",
        "en",
        "--pipeline",
        "tagger,parser,ner",
        "--optimize",
        "efficiency",
        "--pretraining",
    ]);
    assert!(cfg_path.is_file());

    // 2. init fill-config from a minimal partial config with --diff and --pretraining
    let partial_cfg = root.join("partial.cfg");
    let filled_cfg = root.join("filled.cfg");
    fs::write(
        &partial_cfg,
        "[nlp]\nlang = \"en\"\npipeline = [\"tok2vec\", \"tagger\", \"ner\"]\n\n\
         [components]\n\n\
         [components.tok2vec]\nfactory = \"tok2vec\"\n\n\
         [components.tagger]\nfactory = \"tagger\"\n\n\
         [components.ner]\nfactory = \"ner\"\n",
    )
    .unwrap();
    let (fill_out, _) = run_ok(&[
        "spacy-resf",
        "init",
        "fill-config",
        partial_cfg.to_str().unwrap(),
        filled_cfg.to_str().unwrap(),
        "--pretraining",
        "--diff",
    ]);
    assert!(fill_out.contains("START CONFIG DIFF"));
    assert!(filled_cfg.is_file());

    // 3. convert: CoNLL-U, IOB, JSONL -> .spacy, and .spacy -> JSON
    let data_dir = root.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let train_conllu = data_dir.join("train.conllu");
    let dev_conllu = data_dir.join("dev.conllu");
    // 100 docs so debug data passes BLANK_MODEL_MIN_THRESHOLD cleanly.
    write_sample_conllu(&train_conllu, 100);
    write_sample_conllu(&dev_conllu, 6);

    run_ok(&[
        "spacy-resf",
        "convert",
        train_conllu.to_str().unwrap(),
        data_dir.to_str().unwrap(),
        "--file-type",
        "spacy",
        "--n-sents",
        "1",
    ]);
    run_ok(&[
        "spacy-resf",
        "convert",
        dev_conllu.to_str().unwrap(),
        data_dir.to_str().unwrap(),
        "--file-type",
        "spacy",
        "--n-sents",
        "1",
    ]);
    let train_spacy = data_dir.join("train.spacy");
    let dev_spacy = data_dir.join("dev.spacy");
    assert!(train_spacy.is_file());
    assert!(dev_spacy.is_file());

    // Also test IOB and JSONL conversion and JSON stdout output.
    let sample_iob = data_dir.join("sample.iob");
    fs::write(&sample_iob, "Apple|NNP|B-ORG builds|VBZ|O code|NN|O\n").unwrap();
    let (iob_json, _) = run_ok(&[
        "spacy-resf",
        "convert",
        sample_iob.to_str().unwrap(),
        "-",
        "--file-type",
        "json",
        "--converter",
        "iob",
    ]);
    assert!(iob_json.contains("\"Apple\""));
    assert!(iob_json.contains("\"paragraphs\""));

    let sample_jsonl = data_dir.join("sample.jsonl");
    fs::write(
        &sample_jsonl,
        "{\"text\": \"Apple builds code.\", \"entities\": [[0, 5, \"ORG\"]]}\n",
    )
    .unwrap();
    run_ok(&[
        "spacy-resf",
        "convert",
        sample_jsonl.to_str().unwrap(),
        data_dir.to_str().unwrap(),
        "--converter",
        "jsonl",
    ]);
    assert!(data_dir.join("sample.spacy").is_file());

    // Build a fast lightweight training/pretraining config so E2E completes in ~1-2s.
    let raw_text_jsonl = data_dir.join("pretrain.jsonl");
    let mut pt_lines = String::new();
    for _ in 0..8 {
        pt_lines.push_str("{\"text\": \"Apple builds fast code in Berlin today.\"}\n");
    }
    fs::write(&raw_text_jsonl, pt_lines).unwrap();

    let fast_cfg = root.join("fast.cfg");
    fs::write(
        &fast_cfg,
        format!(
            r#"[paths]
train = "{train}"
dev = "{dev}"
vectors = null
init_tok2vec = null
raw_text = "{raw}"

[system]
seed = 42
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["tok2vec", "tagger", "parser", "ner"]
disabled = []
batch_size = 16

[nlp.tokenizer]
@tokenizers = "spacy.Tokenizer.v1"

[nlp.vectors]
@vectors = "spacy.Vectors.v1"

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.Tok2Vec.v2"

[components.tok2vec.model.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 16
attrs = ["NORM", "SHAPE"]
rows = [64, 32]
include_static_vectors = false

[components.tok2vec.model.encode]
@architectures = "spacy.MaxoutWindowEncoder.v2"
width = 16
depth = 1
window_size = 1
maxout_pieces = 2

[components.tagger]
factory = "tagger"

[components.tagger.model]
@architectures = "spacy.Tagger.v2"
nO = null

[components.tagger.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16

[components.parser]
factory = "parser"

[components.parser.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true
nO = null

[components.parser.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 16
maxout_pieces = 2
use_upper = true
nO = null

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 16

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${{paths.train}}
gold_preproc = false
max_length = 0
limit = 0

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${{paths.dev}}
gold_preproc = false
max_length = 0
limit = 0

[corpora.pretrain]
@readers = "spacy.JsonlCorpus.v1"
path = ${{paths.raw_text}}
min_length = 3
max_length = 100
limit = 0

[training]
seed = ${{system.seed}}
gpu_allocator = ${{system.gpu_allocator}}
dropout = 0.0
accumulate_gradient = 1
patience = 0
max_epochs = 2
max_steps = 8
eval_frequency = 4
frozen_components = []
annotating_components = []
dev_corpus = "corpora.dev"
train_corpus = "corpora.train"
before_to_disk = null
before_update = null

[training.score_weights]
tag_acc = 0.4
dep_las = 0.3
ents_f = 0.3

[training.logger]
@loggers = "spacy.ConsoleLogger.v1"

[training.batcher]
@batchers = "spacy.batch_by_words.v1"
discard_oversize = false
tolerance = 0.2
size = 64

[training.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.01

[pretraining]
max_epochs = 1
dropout = 0.0
n_save_every = null
n_save_epoch = 1
component = "tok2vec"
layer = ""
corpus = "corpora.pretrain"

[pretraining.batcher]
@batchers = "spacy.batch_by_words.v1"
size = 64
discard_oversize = false
tolerance = 0.2

[pretraining.objective]
@architectures = "spacy.PretrainCharacters.v1"
maxout_pieces = 2
hidden_size = 16
n_characters = 2

[pretraining.optimizer]
@optimizers = "Adam.v1"
learn_rate = 0.01

[initialize]
vectors = ${{paths.vectors}}
init_tok2vec = ${{paths.init_tok2vec}}
vocab_data = null
lookups = null
tokenizer = {{}}
before_init = null
after_init = null

[initialize.components]
"#,
            train = train_spacy.display(),
            dev = dev_spacy.display(),
            raw = raw_text_jsonl.display(),
        ),
    )
    .unwrap();

    // 4. debug config
    let (dbg_cfg_out, _) = run_ok(&[
        "spacy-resf",
        "debug",
        "config",
        fast_cfg.to_str().unwrap(),
        "--show-functions",
        "--show-variables",
    ]);
    assert!(dbg_cfg_out.contains("Config is valid"));
    assert!(dbg_cfg_out.contains("spacy.Tok2Vec.v2"));

    // 5. debug data
    let (dbg_data_out, _) = run_ok(&[
        "spacy-resf",
        "debug",
        "data",
        fast_cfg.to_str().unwrap(),
        "--verbose",
    ]);
    assert!(dbg_data_out.contains("100 training docs"));
    assert!(dbg_data_out.contains("0 errors"));

    // 6. pretrain -> produces model1.bin
    let pt_dir = root.join("pretrain_out");
    let (pt_out, _) = run_ok(&[
        "spacy-resf",
        "pretrain",
        fast_cfg.to_str().unwrap(),
        pt_dir.to_str().unwrap(),
    ]);
    assert!(pt_out.contains("Successfully finished pretrain"));
    let init_t2v = pt_dir.join("model-last.bin");
    assert!(init_t2v.is_file());

    // 7. train (with --paths.init_tok2vec override and ConsoleLogger wired to CliIo)
    let train_out_dir = root.join("trained");
    let init_t2v_override = format!("--paths.init_tok2vec={}", init_t2v.display());
    let (train_out, _) = run_ok(&[
        "spacy-resf",
        "train",
        fast_cfg.to_str().unwrap(),
        "--output",
        train_out_dir.to_str().unwrap(),
        &init_t2v_override,
    ]);
    assert!(train_out.contains("Training completed"));
    let model_best = train_out_dir.join("model-best");
    assert!(model_best.join("config.cfg").is_file());
    assert!(model_best.join("meta.json").is_file());

    // 8. debug model
    let (dbg_model_out, _) = run_ok(&[
        "spacy-resf",
        "debug",
        "model",
        fast_cfg.to_str().unwrap(),
        "tagger",
        "--dimensions",
        "--parameters",
        "--print-step1",
        "--print-step2",
        "--print-step3",
    ]);
    assert!(dbg_model_out.contains("Successfully ended analysis"));

    // 9. assemble
    let assembled_dir = root.join("assembled");
    run_ok(&[
        "spacy-resf",
        "assemble",
        fast_cfg.to_str().unwrap(),
        assembled_dir.to_str().unwrap(),
    ]);
    assert!(assembled_dir.join("config.cfg").is_file());

    // 10. evaluate --output --displacy-path (plus benchmark accuracy alias)
    let eval_json = root.join("eval.json");
    let displacy_dir = root.join("displacy_html");
    fs::create_dir_all(&displacy_dir).unwrap();
    let (eval_out, _) = run_ok(&[
        "spacy-resf",
        "evaluate",
        model_best.to_str().unwrap(),
        dev_spacy.to_str().unwrap(),
        "--output",
        eval_json.to_str().unwrap(),
        "--displacy-path",
        displacy_dir.to_str().unwrap(),
        "--displacy-limit",
        "3",
    ]);
    assert!(eval_out.contains("Results"));
    assert!(eval_json.is_file());
    assert!(displacy_dir.join("parses.html").is_file());
    assert!(displacy_dir.join("entities.html").is_file());

    // 11. find-threshold on a trained textcat_multilabel pipeline
    let tc_model_dir = root.join("tc_model");
    let tc_dev_spacy = root.join("tc_dev.spacy");
    build_tiny_textcat_model_and_dev(&tc_model_dir, &tc_dev_spacy);
    let (ft_out, _) = run_ok(&[
        "spacy-resf",
        "find-threshold",
        tc_model_dir.to_str().unwrap(),
        tc_dev_spacy.to_str().unwrap(),
        "textcat_multilabel",
        "threshold",
        "cats_macro_f",
        "--n-trials",
        "5",
    ]);
    assert!(ft_out.contains("Threshold"));

    // 12. package (--build sdist + determinism verification)
    let pkg_out_1 = root.join("pkg1");
    let pkg_out_2 = root.join("pkg2");
    fs::create_dir_all(&pkg_out_1).unwrap();
    fs::create_dir_all(&pkg_out_2).unwrap();
    run_ok(&[
        "spacy-resf",
        "package",
        model_best.to_str().unwrap(),
        pkg_out_1.to_str().unwrap(),
        "--name",
        "demo_web_sm",
        "--version",
        "0.1.0",
        "--build",
        "sdist",
    ]);
    run_ok(&[
        "spacy-resf",
        "package",
        model_best.to_str().unwrap(),
        pkg_out_2.to_str().unwrap(),
        "--name",
        "demo_web_sm",
        "--version",
        "0.1.0",
        "--build",
        "sdist",
    ]);
    let sdist_1 = pkg_out_1
        .join("en_demo_web_sm-0.1.0")
        .join("dist")
        .join("en_demo_web_sm-0.1.0.tar.gz");
    let sdist_2 = pkg_out_2
        .join("en_demo_web_sm-0.1.0")
        .join("dist")
        .join("en_demo_web_sm-0.1.0.tar.gz");
    assert!(sdist_1.is_file());
    assert_eq!(
        fs::read(&sdist_1).unwrap(),
        fs::read(&sdist_2).unwrap(),
        "deterministic package .tar.gz archives must be byte-identical"
    );

    // 13. download via local mock TcpListener HTTP server -> spacy::load
    let archive_bytes = fs::read(&sdist_1).unwrap();
    let compat_json = r#"{"spacy": {"3.8": {"en_demo_web_sm": ["0.1.0"]}}}"#;
    let mut routes = BTreeMap::new();
    routes.insert(
        String::from("/compatibility.json"),
        (200, compat_json.as_bytes().to_vec()),
    );
    routes.insert(
        String::from("/releases/en_demo_web_sm-0.1.0/en_demo_web_sm-0.1.0.tar.gz"),
        (200, archive_bytes),
    );
    let mock_http = MockHttpServer::start(routes);
    let install_dir = root.join("installed_models");
    let compat_url = format!("{}/compatibility.json", mock_http.base_url());
    let dl_base = format!("{}/releases", mock_http.base_url());

    let (dl_out, _) = run_ok(&[
        "spacy-resf",
        "download",
        "en_demo_web_sm",
        "--compatibility-url",
        &compat_url,
        "--download-url",
        &dl_base,
        "--install-dir",
        install_dir.to_str().unwrap(),
    ]);
    assert!(dl_out.contains("Download and installation successful"));

    // Verify info --url works against mock HTTP server too.
    let (info_url_out, _) = run_ok(&[
        "spacy-resf",
        "info",
        "en_demo_web_sm",
        "--url",
        "--compatibility-url",
        &compat_url,
        "--download-url",
        &dl_base,
    ]);
    assert!(info_url_out.contains("en_demo_web_sm-0.1.0.tar.gz"));

    mock_http.shutdown();

    // Load downloaded model via spacy::load_with_options(search_paths: [install_dir])
    let loaded_nlp = spacy::load_with_options(
        "en_demo_web_sm",
        LoadOptions {
            search_paths: vec![install_dir.clone()],
            ..LoadOptions::default()
        },
    )
    .unwrap();
    assert_eq!(loaded_nlp.lang(), "en");
    let pred_doc = loaded_nlp.call("Apple builds fast code.").unwrap();
    assert_eq!(pred_doc.len(), 5);

    // 14. info on installed model directory
    let installed_model_path = install_dir.join("en_demo_web_sm");
    let (info_out, _) = run_ok(&[
        "spacy-resf",
        "info",
        installed_model_path.to_str().unwrap(),
        "--markdown",
    ]);
    assert!(info_out.contains("demo_web_sm"));
    assert!(info_out.contains("0.1.0"));

    // 15. apply (JSONL -> .spacy)
    let apply_in = root.join("apply_in.jsonl");
    fs::write(
        &apply_in,
        "{\"text\": \"Apple builds fast code.\"}\n{\"text\": \"Berlin grows today.\"}\n",
    )
    .unwrap();
    let apply_out = root.join("apply_out.spacy");
    run_ok(&[
        "spacy-resf",
        "apply",
        installed_model_path.to_str().unwrap(),
        apply_in.to_str().unwrap(),
        apply_out.to_str().unwrap(),
        "--batch-size",
        "2",
    ]);
    assert!(apply_out.is_file());
    let applied_bin = DocBin::from_disk(&apply_out).unwrap();
    assert_eq!(applied_bin.len(), 2);

    // 16. benchmark speed
    let (bench_out, _) = run_ok(&[
        "spacy-resf",
        "benchmark",
        "speed",
        installed_model_path.to_str().unwrap(),
        dev_spacy.to_str().unwrap(),
        "--batches",
        "3",
        "--warmup",
        "1",
        "--batch-size",
        "2",
        "--no-shuffle",
    ]);
    assert!(bench_out.contains("words/s"));
    assert!(bench_out.contains("WPS"));
    assert!(bench_out.contains("DPS"));

    // 17. displacy::render_doc on predicted doc
    let dep_svg = render_doc(&pred_doc, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(dep_svg.contains("<svg "));
    let ent_html = render_doc(&pred_doc, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(ent_html.contains("class=\"entities\""));

    // Tier 2 Offline Python format & wire audit (tarfile, json, zlib, msgpack, html)
    let py_script = r#"
import json, msgpack, struct, sys, tarfile, zlib

sdist_path, spacy_path, parses_html, entities_html = sys.argv[1:5]

# 1. Audit deterministic .tar.gz sdist layout & metadata
with tarfile.open(sdist_path, "r:gz") as tf:
    members = tf.getmembers()
    names = [m.name for m in members]
    assert "en_demo_web_sm-0.1.0/meta.json" in names, names
    assert "en_demo_web_sm-0.1.0/README.md" in names, names
    assert "en_demo_web_sm-0.1.0/en_demo_web_sm/en_demo_web_sm-0.1.0/config.cfg" in names, names
    for m in members:
        assert m.mtime == 0, f"non-zero mtime {m.mtime} on {m.name}"
    meta = json.loads(tf.extractfile("en_demo_web_sm-0.1.0/meta.json").read().decode("utf-8"))
    assert meta["lang"] == "en" and meta["name"] == "demo_web_sm" and meta["version"] == "0.1.0"

# 2. Audit convert .spacy DocBin wire format
raw_bin = open(spacy_path, "rb").read()
docbin_payload = msgpack.unpackb(zlib.decompress(raw_bin), raw=False)
for k in ("attrs", "tokens", "spaces", "lengths", "strings"):
    assert k in docbin_payload, f"missing DocBin key {k}"
lengths = struct.unpack(f"<{len(docbin_payload['lengths']) // 4}I", docbin_payload["lengths"])
assert len(lengths) == 100 and sum(lengths) == 450, (len(lengths), sum(lengths))
assert len(docbin_payload["attrs"]) == 13

# 3. Audit evaluate displaCy HTML/SVG outputs
p_html = open(parses_html, "r", encoding="utf-8").read()
e_html = open(entities_html, "r", encoding="utf-8").read()
assert p_html.lstrip().startswith("<!DOCTYPE html>")
assert "<svg " in p_html and "</svg>" in p_html
assert e_html.lstrip().startswith("<!DOCTYPE html>")
assert 'class="entities"' in e_html
print(f"TIER2_AUDIT_OK tar_members={len(members)} docbin_docs={len(lengths)} docbin_tokens={sum(lengths)} docbin_attrs={len(docbin_payload['attrs'])}")
"#;
    let py_out = Command::new("python3")
        .arg("-c")
        .arg(py_script)
        .arg(&sdist_1)
        .arg(&train_spacy)
        .arg(displacy_dir.join("parses.html"))
        .arg(displacy_dir.join("entities.html"))
        .output()
        .expect("python3 must be available for Tier 2 wire audit");
    assert!(
        py_out.status.success(),
        "Tier 2 Python audit failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );
    let audit_stdout = String::from_utf8_lossy(&py_out.stdout);
    println!("{audit_stdout}");
    assert!(audit_stdout.contains("TIER2_AUDIT_OK"));

    let _ = fs::remove_dir_all(&root);
}

fn build_tiny_textcat_model_and_dev(model_dir: &Path, dev_spacy: &Path) {
    let mut nlp = spacy::blank("en").unwrap();
    nlp.add_pipe("textcat_multilabel", Default::default())
        .unwrap();
    let vocab = Arc::clone(nlp.vocab());
    let mut docs = Vec::new();
    for (text, pos, neg) in [
        ("great excellent happy", 1.0, 0.0),
        ("good wonderful nice", 1.0, 0.0),
        ("terrible awful bad", 0.0, 1.0),
        ("horrible sad worst", 0.0, 1.0),
    ] {
        let mut d = nlp.make_doc(text).unwrap();
        d.cats_mut().insert(String::from("POS"), pos);
        d.cats_mut().insert(String::from("NEG"), neg);
        docs.push(d);
    }
    let examples: Vec<spacy::Example> = docs
        .iter()
        .map(|gold| {
            let pred = nlp.make_doc(gold.text()).unwrap();
            let bytes = gold.to_bytes(&[]).unwrap();
            let mut g_copy = Doc::new(Arc::clone(&vocab));
            g_copy.from_bytes(&bytes, &[]).unwrap();
            spacy::Example::new(pred, g_copy).unwrap()
        })
        .collect();
    spacy::training::initialize_language(&mut nlp, &examples, None, 0).unwrap();
    let mut opt = spacy::Optimizer::adam(spacy::training::AdamConfig::default()).unwrap();
    for _ in 0..5 {
        spacy::training::update_language(&mut nlp, &examples, 0.0, Some(&mut opt), None, &[], &[])
            .unwrap();
    }
    nlp.to_disk(model_dir, &[]).unwrap();

    let mut db = DocBin::with_options(DocBin::new().attrs(), true).unwrap();
    for d in &docs {
        db.add(d).unwrap();
    }
    db.to_disk(dev_spacy).unwrap();
}

#[test]
fn tier1_real_binary_process_and_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_spacy-resf");

    // Exit 0 on --help and info.
    // DD:DQ-357 — Verify compiled spacy-resf binary reports its renamed command name in --help.
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert_eq!(help.status.code(), Some(0));
    let help_stdout = String::from_utf8_lossy(&help.stdout);
    assert!(help_stdout.contains("spaCy"));
    assert!(
        help_stdout.contains("spacy-resf"),
        "expected --help output to contain `spacy-resf`, got:
{help_stdout}"
    );

    let info = Command::new(bin).arg("info").output().unwrap();
    assert_eq!(info.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&info.stdout).contains("Info about spaCy"));

    // Exit 0 on init config to stdout.
    let init_stdout = Command::new(bin)
        .args(["init", "config", "-", "--pipeline", "tagger"])
        .output()
        .unwrap();
    assert_eq!(init_stdout.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&init_stdout.stdout).contains("[components.tagger]"));

    // Exit 2 on CLI usage error (unknown subcommand).
    let usage = Command::new(bin)
        .arg("nonexistent-subcmd")
        .output()
        .unwrap();
    assert_eq!(usage.status.code(), Some(2));

    // Exit 1 on runtime/validation error (transformer rejected, --code rejected, no DD: in stderr).
    let trf = Command::new(bin)
        .args(["init", "config", "-", "--pipeline", "transformer"])
        .output()
        .unwrap();
    assert_eq!(trf.status.code(), Some(1));
    let trf_err = String::from_utf8_lossy(&trf.stderr);
    assert!(trf_err.contains("transformer"));
    assert!(!trf_err.contains("DD:"));

    let root = temp_workspace("bin_err");
    let dummy_cfg = root.join("c.cfg");
    fs::write(&dummy_cfg, "[nlp]\nlang = \"en\"\n").unwrap();
    let code_rej = Command::new(bin)
        .args(["train", dummy_cfg.to_str().unwrap(), "--code", "custom.py"])
        .output()
        .unwrap();
    assert_eq!(code_rej.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&code_rej.stderr).contains("DD:"));

    // --build wheel rejected with exit 1.
    let wheel_rej = Command::new(bin)
        .args([
            "package",
            root.to_str().unwrap(),
            root.to_str().unwrap(),
            "--build",
            "wheel",
        ])
        .output()
        .unwrap();
    assert_eq!(wheel_rej.status.code(), Some(1));
    let wheel_err = String::from_utf8_lossy(&wheel_rej.stderr);
    assert!(wheel_err.contains("wheel"));
    assert!(!wheel_err.contains("DD:"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn tier1_security_zip_slip_and_http_error_rejections() {
    let root = temp_workspace("security");
    let install_dir = root.join("models");
    fs::create_dir_all(&install_dir).unwrap();

    // 1. Malicious tar.gz with `../escaped.txt` traversal (crafted via raw tar header bytes).
    let bad_tar_path = root.join("evil_traversal.tar.gz");
    {
        let f = fs::File::create(&bad_tar_path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::default());
        let payload = b"pwned";
        let mut raw_header = [0u8; 512];
        let name = b"../escaped.txt";
        raw_header[..name.len()].copy_from_slice(name);
        raw_header[100..108].copy_from_slice(b"0000644\0");
        raw_header[108..116].copy_from_slice(b"0000000\0");
        raw_header[116..124].copy_from_slice(b"0000000\0");
        raw_header[124..136].copy_from_slice(b"00000000005\0");
        raw_header[136..148].copy_from_slice(b"00000000000\0");
        raw_header[148..156].copy_from_slice(b"        ");
        raw_header[156] = b'0';
        let cksum: u32 = raw_header.iter().map(|&b| u32::from(b)).sum();
        let ck_str = format!("{cksum:06o}\0 ");
        raw_header[148..156].copy_from_slice(ck_str.as_bytes());
        gz.write_all(&raw_header).unwrap();
        let mut data_block = [0u8; 512];
        data_block[..payload.len()].copy_from_slice(payload);
        gz.write_all(&data_block).unwrap();
        gz.write_all(&[0u8; 1024]).unwrap();
        gz.finish().unwrap();
    }

    let (_, err_tar) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            bad_tar_path.to_str().unwrap(),
            "--direct",
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(err_tar.contains("Unsafe"));
    assert!(!err_tar.contains("DD:"));
    assert!(!root.join("escaped.txt").exists());

    // 2. Malicious tar.gz with external symlink entry.
    let bad_symlink_tar = root.join("evil_symlink.tar.gz");
    {
        let f = fs::File::create(&bad_symlink_tar).unwrap();
        let gz = GzEncoder::new(f, Compression::default());
        let mut builder = tar::Builder::new(gz);
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        header.set_cksum();
        builder
            .append_link(&mut header, "link_out", "/etc/passwd")
            .unwrap();
        let gz = builder.into_inner().unwrap();
        gz.finish().unwrap();
    }
    let (_, err_sym) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            bad_symlink_tar.to_str().unwrap(),
            "--direct",
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(err_sym.contains("symlink") || err_sym.contains("Unsafe"));
    assert!(!err_sym.contains("DD:"));

    // 3. Malicious .whl (zip) with `../zip_escape.txt`.
    let bad_zip_path = root.join("evil.whl");
    {
        let buf = Cursor::new(Vec::new());
        let mut zw = zip::ZipWriter::new(buf);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("../zip_escape.txt", opts).unwrap();
        zw.write_all(b"evil").unwrap();
        let bytes = zw.finish().unwrap().into_inner();
        fs::write(&bad_zip_path, bytes).unwrap();
    }
    let (_, err_zip) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            bad_zip_path.to_str().unwrap(),
            "--direct",
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(err_zip.contains("Unsafe"));
    assert!(!err_zip.contains("DD:"));
    assert!(!root.join("zip_escape.txt").exists());

    // 4. Mock HTTP 404 and corrupt compatibility.json rejections.
    let mut routes = BTreeMap::new();
    routes.insert(
        String::from("/bad.json"),
        (200, b"{not valid json".to_vec()),
    );
    let mock = MockHttpServer::start(routes);

    let (_, err_404) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--compatibility-url",
            &format!("{}/missing.json", mock.base_url()),
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(!err_404.contains("DD:"));
    let (_, err_bad_json) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--compatibility-url",
            &format!("{}/bad.json", mock.base_url()),
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(!err_bad_json.contains("DD:"));
    mock.shutdown();

    // 5. Usage exit code 2 via in-process parser.
    run_expect_code(&["spacy-resf", "--unknown-global-flag"], EXIT_USAGE);

    // 6. Test displacy::SpanRecord helper link sanity.
    let vocab = Arc::new(Vocab::new());
    let mut d = Doc::from_words(Arc::clone(&vocab), &["Hi"], None).unwrap();
    let lbl = vocab.strings().add("ORG").unwrap();
    d.set_ents(
        &[SpanRecord::with_label(0, 1, lbl)],
        SetEntsDefault::Outside,
    )
    .unwrap();
    assert!(render_doc(&d, DisplacyStyle::Ent, &RenderOptions::default()).is_ok());

    let _ = fs::remove_dir_all(&root);
}

// DD:DQ-352 — Exhaustively verify exit 1 (with no DD: leak in stderr) and clap exit 2 across all 16 CLI subcommands plus the benchmark accuracy alias.
#[test]
fn tier1_all_16_subcommands_error_exit1_no_dd_and_clap_exit2_matrix() {
    let root = temp_workspace("exit_matrix");
    let missing_file = root.join("missing_input.cfg");
    let missing_model = root.join("missing_model_dir");
    let missing_spacy = root.join("missing_dev.spacy");
    let out_dir = root.join("out");
    fs::create_dir_all(&out_dir).unwrap();

    // Verify `benchmark accuracy` alias also succeeds (exit 0) on a tiny valid model + dev corpus.
    let tiny_model = root.join("tiny_sent_model");
    let tiny_dev = root.join("tiny_dev.spacy");
    {
        let mut nlp = spacy::blank("en").unwrap();
        nlp.add_pipe("sentencizer", Default::default()).unwrap();
        let doc = nlp.call("Hello world. Second sentence.").unwrap();
        nlp.to_disk(&tiny_model, &[]).unwrap();
        let mut db = DocBin::with_options(DocBin::new().attrs(), true).unwrap();
        db.add(&doc).unwrap();
        db.to_disk(&tiny_dev).unwrap();
    }
    let (acc_out, _) = run_ok(&[
        "spacy-resf",
        "benchmark",
        "accuracy",
        tiny_model.to_str().unwrap(),
        tiny_dev.to_str().unwrap(),
    ]);
    assert!(acc_out.contains("Results"));

    // 1. Runtime / validation error matrix (exit 1, non-empty stderr, zero DD: leak) for all 16 subcommands + benchmark accuracy.
    let mf = missing_file.to_str().unwrap();
    let mm = missing_model.to_str().unwrap();
    let ms = missing_spacy.to_str().unwrap();
    let od = out_dir.to_str().unwrap();
    let err1_cases: &[(&str, &[&str])] = &[
        (
            "init config",
            &[
                "spacy-resf",
                "init",
                "config",
                "-",
                "--pipeline",
                "transformer",
            ],
        ),
        (
            "init fill-config",
            &["spacy-resf", "init", "fill-config", mf, "-"],
        ),
        ("convert", &["spacy-resf", "convert", mf, od]),
        ("debug config", &["spacy-resf", "debug", "config", mf]),
        ("debug data", &["spacy-resf", "debug", "data", mf]),
        (
            "debug model",
            &["spacy-resf", "debug", "model", mf, "tagger"],
        ),
        (
            "find-threshold",
            &[
                "spacy-resf",
                "find-threshold",
                mm,
                ms,
                "textcat",
                "threshold",
                "cats_macro_f",
            ],
        ),
        ("info", &["spacy-resf", "info", mm]),
        ("train", &["spacy-resf", "train", mf]),
        ("pretrain", &["spacy-resf", "pretrain", mf, od]),
        ("evaluate", &["spacy-resf", "evaluate", mm, ms]),
        (
            "benchmark accuracy",
            &["spacy-resf", "benchmark", "accuracy", mm, ms],
        ),
        ("assemble", &["spacy-resf", "assemble", mf, od]),
        ("apply", &["spacy-resf", "apply", mm, ms, od]),
        (
            "benchmark speed",
            &["spacy-resf", "benchmark", "speed", mm, ms],
        ),
        ("package", &["spacy-resf", "package", mm, od]),
        (
            "download",
            &[
                "spacy-resf",
                "download",
                mf,
                "--direct",
                "--install-dir",
                od,
            ],
        ),
    ];
    assert_eq!(err1_cases.len(), 17);
    for (label, args) in err1_cases {
        let (_, stderr) = run_expect_code(args, EXIT_ERROR);
        assert!(
            !stderr.trim().is_empty(),
            "{label} exited with 1 but produced empty stderr"
        );
        assert!(
            !stderr.contains("DD:"),
            "{label} leaked internal DD: marker into stderr: {stderr}"
        );
    }

    // 2. clap argument syntax error matrix (exit 2) for all 16 subcommands + benchmark accuracy.
    let err2_cases: &[(&str, &[&str])] = &[
        ("init config", &["spacy-resf", "init", "config"]),
        ("init fill-config", &["spacy-resf", "init", "fill-config"]),
        ("convert", &["spacy-resf", "convert"]),
        ("debug config", &["spacy-resf", "debug", "config"]),
        ("debug data", &["spacy-resf", "debug", "data"]),
        ("debug model", &["spacy-resf", "debug", "model"]),
        ("find-threshold", &["spacy-resf", "find-threshold"]),
        ("info", &["spacy-resf", "info", "--definitely-unknown-flag"]),
        ("train", &["spacy-resf", "train"]),
        ("pretrain", &["spacy-resf", "pretrain"]),
        ("evaluate", &["spacy-resf", "evaluate"]),
        (
            "benchmark accuracy",
            &["spacy-resf", "benchmark", "accuracy"],
        ),
        ("assemble", &["spacy-resf", "assemble"]),
        ("apply", &["spacy-resf", "apply"]),
        ("benchmark speed", &["spacy-resf", "benchmark", "speed"]),
        ("package", &["spacy-resf", "package"]),
        ("download", &["spacy-resf", "download"]),
    ];
    assert_eq!(err2_cases.len(), 17);
    for (label, args) in err2_cases {
        let (_, stderr) = run_expect_code(args, EXIT_USAGE);
        assert!(
            !stderr.trim().is_empty(),
            "{label} exited with 2 but produced empty stderr"
        );
        assert!(
            !stderr.contains("DD:"),
            "{label} leaked internal DD: marker into clap stderr: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

// DD:DQ-352 — Verify audit-cleanup-1 safety limits (CoNLL-U MWT/HEAD, HTTP >10 MiB metadata, >10,000 archive entries, corrupted DocBin) reject via CLI with exit 1 and no DD: leak.
#[test]
fn tier1_audit_cleanup_1_safety_limits_cli_e2e() {
    let root = temp_workspace("safety_limits");
    let out_dir = root.join("out");
    let install_dir = root.join("install");
    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&install_dir).unwrap();

    // 1. convert rejects reversed MWT, overlapping MWT, and out-of-bounds HEAD with exit 1 and no DD:.
    let bad_conllu_cases = [
        (
            "reversed_mwt.conllu",
            "2-1\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n1\tde\tde\tADP\t_\t_\t0\troot\t_\t_\n2\tel\tel\tDET\t_\t_\t1\tdet\t_\t_\n\n",
        ),
        (
            "overlapping_mwt.conllu",
            "1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n2-3\tal\t_\t_\t_\t_\t_\t_\t_\t_\n1\tde\tde\tADP\t_\t_\t0\troot\t_\t_\n2\tel\tel\tDET\t_\t_\t1\tdet\t_\t_\n3\tcafe\tcafe\tNOUN\t_\t_\t1\tobj\t_\t_\n\n",
        ),
        (
            "bad_head.conllu",
            "1\tHello\thello\tINTJ\t_\t_\t99\troot\t_\t_\n\n",
        ),
    ];
    for (name, content) in bad_conllu_cases {
        let p = root.join(name);
        fs::write(&p, content).unwrap();
        let (_, stderr) = run_expect_code(
            &[
                "spacy-resf",
                "convert",
                p.to_str().unwrap(),
                out_dir.to_str().unwrap(),
                "--converter",
                "conllu",
            ],
            EXIT_ERROR,
        );
        assert!(!stderr.trim().is_empty(), "{name} must report error");
        assert!(
            !stderr.contains("DD:"),
            "{name} leaked DD: into stderr: {stderr}"
        );
    }

    // 2. download rejects >10 MiB compatibility.json metadata via local mock TCP server.
    let oversized_meta = vec![b' '; 10 * 1024 * 1024 + 1024];
    let mut routes = BTreeMap::new();
    routes.insert(String::from("/huge_compat.json"), (200, oversized_meta));
    let mock = MockHttpServer::start(routes);
    let (_, meta_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--compatibility-url",
            &format!("{}/huge_compat.json", mock.base_url()),
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    mock.shutdown();
    assert!(
        meta_err.contains("limit") || meta_err.contains("exceed") || meta_err.contains("10485760"),
        "expected metadata limit error, got: {meta_err}"
    );
    assert!(!meta_err.contains("DD:"));

    // 3. download --direct rejects .tar.gz exceeding MAX_ARCHIVE_ENTRIES (10,000).
    let many_entries_tar = root.join("too_many_entries.tar.gz");
    {
        let f = fs::File::create(&many_entries_tar).unwrap();
        let gz = GzEncoder::new(f, Compression::fast());
        let mut builder = tar::Builder::new(gz);
        for i in 0..10_001usize {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(0);
            header.set_mode(0o644);
            header.set_cksum();
            let path = format!("pkg/f_{i}.txt");
            builder.append_data(&mut header, path, &[][..]).unwrap();
        }
        let gz = builder.into_inner().unwrap();
        gz.finish().unwrap();
    }
    let (_, entry_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            many_entries_tar.to_str().unwrap(),
            "--direct",
            "--install-dir",
            install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(
        entry_err.contains("10000") || entry_err.contains("entries") || entry_err.contains("limit"),
        "expected archive entry-limit error, got: {entry_err}"
    );
    assert!(!entry_err.contains("DD:"));

    // 4. apply and evaluate reject corrupted/malformed DocBin .spacy files with exit 1 and no DD:.
    let tiny_model = root.join("tiny_model");
    {
        let mut nlp = spacy::blank("en").unwrap();
        nlp.add_pipe("sentencizer", Default::default()).unwrap();
        nlp.to_disk(&tiny_model, &[]).unwrap();
    }
    let corrupt_spacy = root.join("corrupt.spacy");
    fs::write(&corrupt_spacy, b"not-a-valid-zlib-docbin-stream").unwrap();
    let apply_out = root.join("apply_out.spacy");

    let (_, apply_err) = run_expect_code(
        &[
            "spacy-resf",
            "apply",
            tiny_model.to_str().unwrap(),
            corrupt_spacy.to_str().unwrap(),
            apply_out.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(!apply_err.trim().is_empty());
    assert!(!apply_err.contains("DD:"));

    let (_, eval_err) = run_expect_code(
        &[
            "spacy-resf",
            "evaluate",
            tiny_model.to_str().unwrap(),
            corrupt_spacy.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(!eval_err.trim().is_empty());
    assert!(!eval_err.contains("DD:"));

    let _ = fs::remove_dir_all(&root);
}

fn package_pipeline_to_sdist_bytes(
    work_root: &Path,
    nlp: &spacy::Language,
    short_name: &str,
    version: &str,
) -> Vec<u8> {
    let raw_dir = work_root.join(format!("raw_{}_{short_name}_{version}", nlp.lang()));
    let out_dir = work_root.join(format!("pkg_{}_{short_name}_{version}", nlp.lang()));
    let _ = fs::remove_dir_all(&raw_dir);
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();
    nlp.to_disk(&raw_dir, &[]).unwrap();

    run_ok(&[
        "spacy-resf",
        "package",
        raw_dir.to_str().unwrap(),
        out_dir.to_str().unwrap(),
        "--name",
        short_name,
        "--version",
        version,
        "--build",
        "sdist",
    ]);

    let full_pkg = format!("{}_{short_name}-{version}", nlp.lang());
    let sdist_path = out_dir
        .join(&full_pkg)
        .join("dist")
        .join(format!("{full_pkg}.tar.gz"));
    fs::read(&sdist_path).unwrap()
}

fn craft_zip_slip_targz_bytes(entry_name: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut gz = GzEncoder::new(&mut out, Compression::default());
        let mut raw_header = [0u8; 512];
        let name_bytes = entry_name.as_bytes();
        raw_header[..name_bytes.len()].copy_from_slice(name_bytes);
        raw_header[100..108].copy_from_slice(b"0000644\0");
        raw_header[108..116].copy_from_slice(b"0000000\0");
        raw_header[116..124].copy_from_slice(b"0000000\0");
        let size_oct = format!("{:011o}\0", payload.len());
        raw_header[124..136].copy_from_slice(size_oct.as_bytes());
        raw_header[136..148].copy_from_slice(b"00000000000\0");
        raw_header[148..156].copy_from_slice(b"        ");
        raw_header[156] = b'0';
        let cksum: u32 = raw_header.iter().map(|&b| u32::from(b)).sum();
        let ck_str = format!("{cksum:06o}\0 ");
        raw_header[148..156].copy_from_slice(ck_str.as_bytes());
        gz.write_all(&raw_header).unwrap();
        let mut data_block = [0u8; 512];
        data_block[..payload.len()].copy_from_slice(payload);
        gz.write_all(&data_block).unwrap();
        gz.write_all(&[0u8; 1024]).unwrap();
        gz.finish().unwrap();
    }
    out
}

#[test]
fn tier1_community_download_tcp_mock_five_scenarios_e2e() {
    use spacy_community_pipeline::sha256_hex;

    let root = temp_workspace("community_e2e");

    // Build a valid synthetic `xx` community .tar.gz archive via `spacy-resf package`.
    let mut xx_nlp = spacy::blank("xx").unwrap();
    xx_nlp.add_pipe("sentencizer", Default::default()).unwrap();
    let valid_archive = package_pipeline_to_sdist_bytes(&root, &xx_nlp, "comm_demo_sm", "1.0.0");
    let valid_sha = sha256_hex(&valid_archive);
    let valid_size = valid_archive.len() as u64;

    // Craft a tampered archive (identical byte length, 1 flipped byte -> SHA-256 mismatch).
    let mut tampered_archive = valid_archive.clone();
    let last_idx = tampered_archive.len() - 1;
    tampered_archive[last_idx] ^= 0xFF;
    assert_eq!(tampered_archive.len() as u64, valid_size);
    assert_ne!(sha256_hex(&tampered_archive), valid_sha);

    // Craft a Zip Slip archive whose SHA-256 and size_bytes match its registry entry so it tests post-SHA Zip Slip blocking.
    let evil_archive = craft_zip_slip_targz_bytes("../community_escaped.txt", b"escaped");
    let evil_sha = sha256_hex(&evil_archive);
    let evil_size = evil_archive.len() as u64;

    // Reserve an ephemeral port via a preliminary listener? No — MockHttpServer binds first,
    // and we can point mirror URLs to a second MockHttpServer hosting the binary payloads!
    let mut asset_routes = BTreeMap::new();
    asset_routes.insert(
        String::from("/assets/xx_comm_demo_sm-1.0.0.tar.gz"),
        (200, valid_archive),
    );
    asset_routes.insert(
        String::from("/assets/xx_tampered_sm-1.0.0.tar.gz"),
        (200, tampered_archive),
    );
    asset_routes.insert(
        String::from("/assets/xx_evil_slip_sm-1.0.0.tar.gz"),
        (200, evil_archive),
    );
    let asset_server = MockHttpServer::start(asset_routes);
    let asset_base = asset_server.base_url();

    let registry_json = format!(
        r#"{{
  "schema_version": 1,
  "generated_at": "2026-12-31T00:00:00Z",
  "models": [
    {{
      "id": "bg_ud_btb_sm-1.0.0",
      "lang": "bg",
      "name": "ud_btb_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "cleanroom",
      "pipeline": ["sentencizer", "tagger"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "native_rule_pack",
        "archetype": "A",
        "required_features": ["lang-bg"]
      }},
      "license": "CC-BY-SA-4.0",
      "commercial_use": true,
      "provenance": {{
        "author": "Cleanroom Maintainers",
        "source_url": "https://github.com/UniversalDependencies/UD_Bulgarian-BTB",
        "dataset": "UD_Bulgarian-BTB v2.14"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/xx_comm_demo_sm-1.0.0.tar.gz",
        "sha256": "{valid_sha}",
        "size_bytes": {valid_size}
      }}
    }},
    {{
      "id": "hu_core_news_md-1.0.0",
      "lang": "hu",
      "name": "core_news_md",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "mirrored",
      "pipeline": ["sentencizer", "ner"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "morpheme_segmenter",
        "archetype": "B",
        "granularity": "clitic_split",
        "required_features": ["lang-hu", "bundled-dicts"]
      }},
      "license": "CC-BY-NC-SA-4.0",
      "commercial_use": false,
      "provenance": {{
        "author": "HuSpaCy Project",
        "source_url": "https://huggingface.co/huspacy",
        "dataset": "UD_Hungarian-Szeged + NerKor"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/xx_comm_demo_sm-1.0.0.tar.gz",
        "sha256": "{valid_sha}",
        "size_bytes": {valid_size}
      }}
    }},
    {{
      "id": "xx_bad_size_sm-1.0.0",
      "lang": "xx",
      "name": "bad_size_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "cleanroom",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "native_rule_pack",
        "archetype": "A",
        "required_features": []
      }},
      "license": "MIT",
      "commercial_use": true,
      "provenance": {{
        "author": "Size Mismatch Probe",
        "source_url": "https://example.org/size-probe",
        "dataset": "Synthetic Corpus"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/xx_comm_demo_sm-1.0.0.tar.gz",
        "sha256": "{valid_sha}",
        "size_bytes": {wrong_size}
      }}
    }},
    {{
      "id": "xx_comm_demo_sm-1.0.0",
      "lang": "xx",
      "name": "comm_demo_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "cleanroom",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "native_rule_pack",
        "archetype": "A",
        "required_features": ["lang-la"]
      }},
      "license": "CC-BY-NC-4.0",
      "commercial_use": false,
      "provenance": {{
        "author": "Cleanroom Demo Lab",
        "source_url": "https://example.org/xx-comm-demo",
        "dataset": "UD_Multilingual-Demo v2.14"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/xx_comm_demo_sm-1.0.0.tar.gz",
        "sha256": "{valid_sha}",
        "size_bytes": {valid_size}
      }}
    }},
    {{
      "id": "xx_evil_slip_sm-1.0.0",
      "lang": "xx",
      "name": "evil_slip_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "mirrored",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "native_rule_pack",
        "archetype": "A",
        "required_features": []
      }},
      "license": "MIT",
      "commercial_use": true,
      "provenance": {{
        "author": "ZipSlip Probe",
        "source_url": "https://example.org/zipslip-probe",
        "dataset": "Synthetic Corpus"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/xx_evil_slip_sm-1.0.0.tar.gz",
        "sha256": "{evil_sha}",
        "size_bytes": {evil_size}
      }}
    }},
    {{
      "id": "xx_tampered_sm-1.0.0",
      "lang": "xx",
      "name": "tampered_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "mirrored",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "native_rule_pack",
        "archetype": "A",
        "required_features": []
      }},
      "license": "MIT",
      "commercial_use": true,
      "provenance": {{
        "author": "Tamper Probe",
        "source_url": "https://example.org/tamper-probe",
        "dataset": "Synthetic Corpus"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/xx_tampered_sm-1.0.0.tar.gz",
        "sha256": "{valid_sha}",
        "size_bytes": {valid_size}
      }}
    }}
  ]
}}"#,
        wrong_size = valid_size + 32,
    );

    let oversized_registry = vec![b' '; 10 * 1024 * 1024 + 512];
    let mut reg_routes = BTreeMap::new();
    reg_routes.insert(
        String::from("/registry.json"),
        (200, registry_json.into_bytes()),
    );
    reg_routes.insert(
        String::from("/huge_registry.json"),
        (200, oversized_registry),
    );
    reg_routes.insert(
        String::from("/error500_registry.json"),
        (500, b"Internal Server Error".to_vec()),
    );
    let reg_server = MockHttpServer::start(reg_routes);
    let reg_url = format!("{}/registry.json", reg_server.base_url());
    let huge_reg_url = format!("{}/huge_registry.json", reg_server.base_url());
    let err500_reg_url = format!("{}/error500_registry.json", reg_server.base_url());

    // =========================================================================
    // Scenario 1: --community --list filtering, --offline snapshot, flag misuse, and bare download exit 2
    // =========================================================================
    let (list_all, _) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "--list",
        "--registry-url",
        &reg_url,
    ]);
    assert!(list_all.contains("bg_ud_btb_sm-1.0.0"));
    assert!(list_all.contains("hu_core_news_md-1.0.0"));
    assert!(list_all.contains("xx_comm_demo_sm-1.0.0"));

    let (list_hu, _) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "--list",
        "--lang",
        "hu",
        "--registry-url",
        &reg_url,
    ]);
    assert!(list_hu.contains("hu_core_news_md-1.0.0"));
    assert!(!list_hu.contains("bg_ud_btb_sm-1.0.0"));

    let (list_comm, _) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "--list",
        "--commercial-only",
        "--origin",
        "cleanroom",
        "--component",
        "tagger",
        "--registry-url",
        &reg_url,
    ]);
    assert!(list_comm.contains("bg_ud_btb_sm-1.0.0"));
    assert!(!list_comm.contains("hu_core_news_md-1.0.0"));
    assert!(!list_comm.contains("xx_comm_demo_sm-1.0.0"));

    let (offline_out, _) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "--list",
        "--offline",
    ]);
    assert!(offline_out.contains("ID"));
    assert!(offline_out.contains("COMMERCIAL"));

    // Invalid flag combinations -> exit 1, zero DD: leak.
    for bad_args in [
        &["spacy-resf", "download", "en_core_web_sm", "--list"][..],
        &["spacy-resf", "download", "en_core_web_sm", "--lang", "hu"][..],
        &[
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--commercial-only",
        ][..],
        &[
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--origin",
            "mirrored",
        ][..],
        &[
            "spacy-resf",
            "download",
            "en_core_web_sm",
            "--component",
            "ner",
        ][..],
        &[
            "spacy-resf",
            "download",
            "--community",
            "xx_comm_demo_sm",
            "--offline",
        ][..],
    ] {
        let (_, stderr) = run_expect_code(bad_args, EXIT_ERROR);
        assert!(!stderr.trim().is_empty());
        assert!(!stderr.contains("DD:"), "DD: leaked in stderr: {stderr}");
    }

    // Bare `spacy-resf download` without arguments preserves clap EXIT_USAGE (2).
    let (_, usage_err) = run_expect_code(&["spacy-resf", "download"], EXIT_USAGE);
    assert!(!usage_err.contains("DD:"));

    // =========================================================================
    // Scenario 2: Valid download -> SHA-256 & size pass -> license/NC warning/features -> install -> load roundtrip
    // =========================================================================
    let ok_install_dir = root.join("installed_ok");
    let (dl_out, dl_err) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "xx_comm_demo_sm",
        "--registry-url",
        &reg_url,
        "--install-dir",
        ok_install_dir.to_str().unwrap(),
    ]);
    assert!(dl_err.is_empty());
    assert!(dl_out.contains("xx_comm_demo_sm-1.0.0"));
    assert!(dl_out.contains("cleanroom"));
    assert!(dl_out.contains("Cleanroom Demo Lab"));
    assert!(dl_out.contains("https://example.org/xx-comm-demo"));
    assert!(dl_out.contains("UD_Multilingual-Demo v2.14"));
    assert!(dl_out.contains("CC-BY-NC-4.0"));
    assert!(dl_out.contains("WARNING: Non-commercial restriction"));
    assert!(dl_out.contains("lang-la"));
    assert!(
        ok_install_dir
            .join("xx_comm_demo_sm")
            .join("meta.json")
            .is_file()
    );
    assert!(
        ok_install_dir
            .join("xx_comm_demo_sm")
            .join("xx_comm_demo_sm-1.0.0")
            .join("config.cfg")
            .is_file()
    );

    let loaded_xx = spacy::load_with_options(
        "xx_comm_demo_sm",
        LoadOptions {
            search_paths: vec![ok_install_dir.clone()],
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let xx_doc = loaded_xx.call("First sentence. Second sentence.").unwrap();
    assert_eq!(xx_doc.sents().unwrap().len(), 2);

    // =========================================================================
    // Scenario 3: Tampered archive SHA-256 mismatch -> exit 1, no DD:, no temp or install dirs created
    // =========================================================================
    let tampered_install_dir = root.join("installed_tampered");
    let (_, tamper_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "--community",
            "xx_tampered_sm",
            "--registry-url",
            &reg_url,
            "--install-dir",
            tampered_install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(tamper_err.contains("SHA-256"));
    assert!(!tamper_err.contains("DD:"));
    assert!(
        !tampered_install_dir.exists(),
        "install_dir must not be created when SHA-256 verification fails"
    );

    // =========================================================================
    // Scenario 4: size_bytes mismatch, Zip Slip ../ archive, and > 10 MiB metadata limit rejection
    // =========================================================================
    let size_install_dir = root.join("installed_bad_size");
    let (_, size_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "--community",
            "xx_bad_size_sm",
            "--registry-url",
            &reg_url,
            "--install-dir",
            size_install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(size_err.contains("size mismatch") || size_err.contains("bytes"));
    assert!(!size_err.contains("DD:"));
    assert!(!size_install_dir.exists());

    let slip_install_dir = root.join("installed_evil_slip");
    let (_, slip_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "--community",
            "xx_evil_slip_sm",
            "--registry-url",
            &reg_url,
            "--install-dir",
            slip_install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(slip_err.contains("Unsafe"));
    assert!(!slip_err.contains("DD:"));
    assert!(!root.join("community_escaped.txt").exists());
    assert!(!slip_install_dir.exists());

    let huge_install_dir = root.join("installed_huge_meta");
    let (_, huge_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "--community",
            "xx_comm_demo_sm",
            "--registry-url",
            &huge_reg_url,
            "--install-dir",
            huge_install_dir.to_str().unwrap(),
        ],
        EXIT_ERROR,
    );
    assert!(
        huge_err.contains("limit") || huge_err.contains("exceed") || huge_err.contains("10485760"),
        "expected metadata byte-cap error, got: {huge_err}"
    );
    assert!(!huge_err.contains("DD:"));
    assert!(!huge_install_dir.exists());

    // =========================================================================
    // Scenario 5: Remote registry connection refusal & HTTP 500 reject without silent snapshot fallback
    // =========================================================================
    let closed_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let dead_addr = closed_listener.local_addr().unwrap();
    drop(closed_listener);
    let dead_url = format!("http://{dead_addr}/registry.json");

    let (_, conn_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "--community",
            "--list",
            "--registry-url",
            &dead_url,
        ],
        EXIT_ERROR,
    );
    assert!(
        conn_err.contains("--offline"),
        "expected --offline hint on remote connection failure, got: {conn_err}"
    );
    assert!(!conn_err.contains("DD:"));

    let (_, http500_err) = run_expect_code(
        &[
            "spacy-resf",
            "download",
            "--community",
            "--list",
            "--registry-url",
            &err500_reg_url,
        ],
        EXIT_ERROR,
    );
    assert!(http500_err.contains("--offline"));
    assert!(!http500_err.contains("DD:"));

    reg_server.shutdown();
    asset_server.shutdown();
    let _ = fs::remove_dir_all(&root);
}

#[cfg(feature = "community-segmenters")]
#[test]
fn tier1_community_segmenters_download_load_and_cli_apply_e2e() {
    use spacy_community_pipeline::{
        CommunityLoadOptions, blank_community, load_community_model_with_options, sha256_hex,
    };

    let root = temp_workspace("community_seg_e2e");

    // Package Archetype A Bulgarian (bg) and Archetype B Hungarian (hu v1.0.0 and v1.2.0) pipelines.
    let mut bg_nlp = blank_community("bg").unwrap();
    bg_nlp.add_pipe("sentencizer", Default::default()).unwrap();
    let bg_bytes = package_pipeline_to_sdist_bytes(&root, &bg_nlp, "ud_btb_sm", "1.0.0");
    let bg_sha = sha256_hex(&bg_bytes);
    let bg_size = bg_bytes.len() as u64;

    let mut hu_nlp = blank_community("hu").unwrap();
    hu_nlp.add_pipe("sentencizer", Default::default()).unwrap();
    let hu_v10_bytes = package_pipeline_to_sdist_bytes(&root, &hu_nlp, "core_news_sm", "1.0.0");
    let hu_v10_sha = sha256_hex(&hu_v10_bytes);
    let hu_v10_size = hu_v10_bytes.len() as u64;

    let hu_v12_bytes = package_pipeline_to_sdist_bytes(&root, &hu_nlp, "core_news_sm", "1.2.0");
    let hu_v12_sha = sha256_hex(&hu_v12_bytes);
    let hu_v12_size = hu_v12_bytes.len() as u64;

    let mut asset_routes = BTreeMap::new();
    asset_routes.insert(
        String::from("/assets/bg_ud_btb_sm-1.0.0.tar.gz"),
        (200, bg_bytes),
    );
    asset_routes.insert(
        String::from("/assets/hu_core_news_sm-1.0.0.tar.gz"),
        (200, hu_v10_bytes),
    );
    asset_routes.insert(
        String::from("/assets/hu_core_news_sm-1.2.0.tar.gz"),
        (200, hu_v12_bytes),
    );
    let asset_server = MockHttpServer::start(asset_routes);
    let asset_base = asset_server.base_url();

    let registry_json = format!(
        r#"{{
  "schema_version": 1,
  "generated_at": "2026-12-31T00:00:00Z",
  "models": [
    {{
      "id": "bg_ud_btb_sm-1.0.0",
      "lang": "bg",
      "name": "ud_btb_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "cleanroom",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "native_rule_pack",
        "archetype": "A",
        "required_features": ["lang-bg"]
      }},
      "license": "CC-BY-SA-4.0",
      "commercial_use": true,
      "provenance": {{
        "author": "UD Bulgarian Maintainers",
        "source_url": "https://github.com/UniversalDependencies/UD_Bulgarian-BTB",
        "dataset": "UD_Bulgarian-BTB v2.14"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/bg_ud_btb_sm-1.0.0.tar.gz",
        "sha256": "{bg_sha}",
        "size_bytes": {bg_size}
      }}
    }},
    {{
      "id": "hu_core_news_sm-1.0.0",
      "lang": "hu",
      "name": "core_news_sm",
      "version": "1.0.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "mirrored",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "morpheme_segmenter",
        "archetype": "B",
        "granularity": "clitic_split",
        "required_features": ["lang-hu", "bundled-dicts"]
      }},
      "license": "CC-BY-SA-4.0",
      "commercial_use": true,
      "provenance": {{
        "author": "HuSpaCy Project",
        "source_url": "https://huggingface.co/huspacy",
        "dataset": "UD_Hungarian-Szeged"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/hu_core_news_sm-1.0.0.tar.gz",
        "sha256": "{hu_v10_sha}",
        "size_bytes": {hu_v10_size}
      }}
    }},
    {{
      "id": "hu_core_news_sm-1.2.0",
      "lang": "hu",
      "name": "core_news_sm",
      "version": "1.2.0",
      "spacy_compat": ">=3.8.0,<3.9.0",
      "origin": "mirrored",
      "pipeline": ["sentencizer"],
      "runtime_tier": "core",
      "tokenizer_backend": {{
        "kind": "morpheme_segmenter",
        "archetype": "B",
        "granularity": "clitic_split",
        "required_features": ["lang-hu", "bundled-dicts"]
      }},
      "license": "CC-BY-SA-4.0",
      "commercial_use": true,
      "provenance": {{
        "author": "HuSpaCy Project",
        "source_url": "https://huggingface.co/huspacy",
        "dataset": "UD_Hungarian-Szeged"
      }},
      "mirror": {{
        "url": "{asset_base}/assets/hu_core_news_sm-1.2.0.tar.gz",
        "sha256": "{hu_v12_sha}",
        "size_bytes": {hu_v12_size}
      }}
    }}
  ]
}}"#
    );

    let mut reg_routes = BTreeMap::new();
    reg_routes.insert(
        String::from("/registry.json"),
        (200, registry_json.into_bytes()),
    );
    let reg_server = MockHttpServer::start(reg_routes);
    let reg_url = format!("{}/registry.json", reg_server.base_url());

    let install_dir = root.join("community_installed");
    let (bg_out, _) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "bg_ud_btb_sm",
        "--registry-url",
        &reg_url,
        "--install-dir",
        install_dir.to_str().unwrap(),
    ]);
    assert!(bg_out.contains("bg_ud_btb_sm-1.0.0"));

    // Prefix query `hu_core_news_sm` resolves latest compatible version 1.2.0!
    let (hu_out, _) = run_ok(&[
        "spacy-resf",
        "download",
        "--community",
        "hu_core_news_sm",
        "--registry-url",
        &reg_url,
        "--install-dir",
        install_dir.to_str().unwrap(),
    ]);
    assert!(hu_out.contains("hu_core_news_sm-1.2.0"));
    assert!(hu_out.contains("lang-hu, bundled-dicts"));

    reg_server.shutdown();
    asset_server.shutdown();

    // Load both via load_community_model_with_options and verify lossless tokenization.
    let loaded_bg = load_community_model_with_options(
        "bg_ud_btb_sm",
        CommunityLoadOptions::new().with_search_paths(vec![install_dir.clone()]),
    )
    .unwrap();
    let bg_text = "София е столицата на България. Здравей!";
    let bg_doc = loaded_bg.call(bg_text).unwrap();
    assert_eq!(bg_doc.text(), bg_text);
    assert_eq!(bg_doc.sents().unwrap().len(), 2);

    let loaded_hu = load_community_model_with_options(
        "hu_core_news_sm",
        CommunityLoadOptions::new().with_search_paths(vec![install_dir.clone()]),
    )
    .unwrap();
    let hu_text = "Tudod-e, hogy a víz 100°C-ben forr? Budapest szép város.";
    let hu_doc = loaded_hu.call(hu_text).unwrap();
    assert_eq!(hu_doc.text(), hu_text);
    assert_eq!(hu_doc.sents().unwrap().len(), 2);

    // Run `spacy-resf info` and `spacy-resf apply` directly on the installed Hungarian community model!
    let hu_installed_path = install_dir.join("hu_core_news_sm");
    let (info_out, _) = run_ok(&["spacy-resf", "info", hu_installed_path.to_str().unwrap()]);
    assert!(info_out.contains("1.2.0"));

    let jsonl_in = root.join("hu_in.jsonl");
    fs::write(&jsonl_in, format!("{{\"text\": \"{hu_text}\"}}\n")).unwrap();
    let spacy_out = root.join("hu_out.spacy");
    run_ok(&[
        "spacy-resf",
        "apply",
        hu_installed_path.to_str().unwrap(),
        jsonl_in.to_str().unwrap(),
        spacy_out.to_str().unwrap(),
    ]);
    let out_bin = DocBin::from_disk(&spacy_out).unwrap();
    assert_eq!(out_bin.len(), 1);

    let _ = fs::remove_dir_all(&root);
}
