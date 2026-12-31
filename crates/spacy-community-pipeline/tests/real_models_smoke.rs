//! Optional Tier 2 (local installed models) and Tier 3 (live HTTPS registry and release
//! download) smoke tests for `spacy-resf-community-pipeline` (`#[ignore]`, always compiled
//! with `--all-targets` to prevent bit-rot).
//!
//! Run manually with:
//! - `SPACY_COMMUNITY_MODEL_DIR=/path/to/installed cargo test -p spacy-resf-community-pipeline --test real_models_smoke tier2_local_installed_community_models_smoke --features all-community-languages,bundled-dicts -- --ignored --nocapture`
//! - `SPACY_LIVE_COMMUNITY_TEST=1 cargo test -p spacy-resf-community-pipeline --test real_models_smoke tier3_live_community_registry_and_download_smoke --features all-community-languages,bundled-dicts -- --ignored --nocapture`

#![deny(unsafe_code)]

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use flate2::read::GzDecoder;
use spacy_community_pipeline::{
    COMMUNITY_TARGET_LANGUAGES, CommunityLoadOptions, CommunityModelEntry, CommunityRegistry,
    MAX_ARCHIVE_SIZE_BYTES, MAX_REGISTRY_BYTES, enabled_community_languages,
    is_community_language_enabled, load_community_model_with_options, sha256_reader,
};
use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_language::language::Language;
use tar::{Archive, EntryType};

// DD:DQ-385 — Provide always-compiled #[ignore] Tier 2 local 14-model smoke and Tier 3 live HTTPS download/SHA-256/load smoke tests without silent pass.

const DEFAULT_COMMUNITY_REGISTRY_URL: &str =
    "https://raw.githubusercontent.com/luxiant/spacy/main/community-models/registry.json";
const DEFAULT_TIER3_SAMPLE_MODEL_ID: &str = "cs_core_news_sm-0.2.1";
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const HTTP_METADATA_TIMEOUT: Duration = Duration::from_secs(60);
const HTTP_ARCHIVE_TIMEOUT: Duration = Duration::from_secs(300);
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const MAX_EXTRACT_ENTRIES: usize = 10_000;
const MAX_EXTRACT_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

fn representative_test_sentence(lang: &str) -> &'static str {
    match lang {
        "ar" => "أعلنت جامعة القاهرة في مصر عن إطلاق مشروع علمي جديد يوم الثلاثاء.",
        "bg" => "Иван Вазов е роден в Сопот и живее в София, България.",
        "cs" => "Václav Havel se narodil v Praze a působil v České republice.",
        "fa" => "علی رضایی روز شنبه از تهران به اصفهان سفر کرد.",
        "hu" => "A szegedi kutatók új nyelvészeti elemzést mutattak be Budapesten.",
        "id" => {
            "Pemerintah Indonesia mengumumkan kebijakan pendidikan baru untuk sekolahnya di Jakarta."
        }
        "la" => "Omnia quae in charta scripta sunt testes manu propria firmaverunt.",
        "sk" => "Slovenská akadémia vied predstavila v Bratislave nový výskumný projekt.",
        "th" => "สมชายทำงานอยู่ที่กรุงเทพมหานครในประเทศไทย",
        "tl" => "Si Jose Rizal ay ipinanganak sa Calamba, Laguna sa Pilipinas.",
        "tr" => "Mustafa Kemal Atatürk Ankara ve İstanbul şehirlerini ziyaret etti.",
        "ur" => "پاکستان کی جامعات میں لسانیات اور کمپیوٹر سائنس پر نئی تحقیق جاری ہے۔",
        "vi" => "Các nhà nghiên cứu tại Hà Nội vừa công bố hệ thống xử lý ngôn ngữ tự nhiên mới.",
        other => panic!("no representative smoke sentence configured for language '{other}'"),
    }
}

fn verify_loaded_pipeline_inference(entry: &CommunityModelEntry, nlp: &Language, input_text: &str) {
    assert_eq!(nlp.lang(), entry.lang, "lang mismatch for {}", entry.id);
    let active_pipes: Vec<String> = nlp.pipe_names().into_iter().map(str::to_string).collect();
    assert_eq!(
        active_pipes, entry.pipeline,
        "active pipeline mismatch for {}",
        entry.id
    );

    let doc = nlp
        .call(input_text)
        .unwrap_or_else(|err| panic!("inference failed for '{}': {err}", entry.id));
    assert_eq!(
        doc.text(),
        input_text,
        "lossless Doc::text() == input violated for '{}'",
        entry.id
    );
    assert!(
        !doc.is_empty(),
        "empty Doc produced for '{}' on non-empty input",
        entry.id
    );

    for comp in &entry.pipeline {
        match comp.as_str() {
            "tagger" => {
                assert!(
                    doc.has_annotation(AttrId::Tag),
                    "model '{}' tagger did not mark TAG annotation",
                    entry.id
                );
                assert!(
                    doc.iter().all(|tok| tok.tag() != 0),
                    "model '{}' tagger left empty TAG on at least one token",
                    entry.id
                );
            }
            "morphologizer" => {
                assert!(
                    doc.has_annotation(AttrId::Pos),
                    "model '{}' morphologizer did not mark POS annotation",
                    entry.id
                );
                assert!(
                    doc.iter().all(|tok| tok.pos() != Pos::NoTag),
                    "model '{}' morphologizer left Pos::NoTag on at least one token",
                    entry.id
                );
                if !matches!(entry.lang.as_str(), "th" | "vi") {
                    let any_morph = doc.iter().any(|tok| {
                        tok.morph_id() != 0
                            && tok
                                .morph()
                                .map(|m| !m.to_string().is_empty())
                                .unwrap_or(false)
                    });
                    assert!(
                        any_morph,
                        "model '{}' morphologizer produced zero morphological features",
                        entry.id
                    );
                }
            }
            "trainable_lemmatizer" => {
                assert!(
                    doc.has_annotation(AttrId::Lemma),
                    "model '{}' lemmatizer did not mark LEMMA annotation",
                    entry.id
                );
                assert!(
                    doc.iter().all(|tok| {
                        tok.lemma() != 0 && tok.lemma_().map(|s| !s.is_empty()).unwrap_or(false)
                    }),
                    "model '{}' lemmatizer left empty LEMMA on at least one token",
                    entry.id
                );
            }
            "parser" => {
                assert!(
                    doc.has_annotation(AttrId::Dep),
                    "model '{}' parser did not mark DEP annotation",
                    entry.id
                );
                assert!(
                    doc.iter().all(|tok| tok.dep() != 0),
                    "model '{}' parser left empty DEP on at least one token",
                    entry.id
                );
                let sents = doc
                    .sents()
                    .unwrap_or_else(|err| panic!("doc.sents() failed for '{}': {err}", entry.id));
                assert!(
                    !sents.is_empty(),
                    "model '{}' parser produced zero sentence spans",
                    entry.id
                );
            }
            "ner" => {
                assert!(
                    doc.has_annotation(AttrId::EntIob),
                    "model '{}' ner did not mark ENT_IOB annotation",
                    entry.id
                );
                assert!(
                    !doc.ents().is_empty(),
                    "model '{}' ner detected zero entities on representative entity sentence",
                    entry.id
                );
            }
            "tok2vec" => {}
            other => panic!(
                "unhandled component '{other}' in smoke assertions for '{}'",
                entry.id
            ),
        }
    }

    println!(
        "  [SMOKE OK] {} (lang={}, tokens={}, sents={}, ents={})",
        entry.id,
        entry.lang,
        doc.len(),
        doc.sents().map(|s| s.len()).unwrap_or(0),
        doc.ents().len()
    );
}

fn build_http_agent(global_timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(HTTP_CONNECT_TIMEOUT))
        .timeout_global(Some(global_timeout))
        .build()
        .new_agent()
}

fn fetch_remote_registry_json(url: &str) -> String {
    let agent = build_http_agent(HTTP_METADATA_TIMEOUT);
    let response = agent
        .get(url)
        .call()
        .unwrap_or_else(|err| panic!("failed to fetch remote registry '{url}': {err}"));
    let status = response.status().as_u16();
    assert_eq!(
        status, 200,
        "remote registry '{url}' returned HTTP {status} (expected 200)"
    );

    let mut limited = response
        .into_body()
        .into_reader()
        .take((MAX_REGISTRY_BYTES as u64).saturating_add(1));
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .unwrap_or_else(|err| panic!("failed reading remote registry '{url}': {err}"));
    assert!(
        bytes.len() <= MAX_REGISTRY_BYTES,
        "remote registry '{url}' exceeded {MAX_REGISTRY_BYTES} bytes"
    );
    String::from_utf8(bytes).expect("remote registry.json must be valid UTF-8")
}

fn download_archive_to_file(url: &str, dest_path: &Path) {
    let agent = build_http_agent(HTTP_ARCHIVE_TIMEOUT);
    let response = agent
        .get(url)
        .call()
        .unwrap_or_else(|err| panic!("failed to download model archive '{url}': {err}"));
    let status = response.status().as_u16();
    assert_eq!(
        status, 200,
        "model archive '{url}' returned HTTP {status} (expected 200)"
    );

    let mut out = File::create(dest_path).expect("create temporary archive file");
    let mut limited = response
        .into_body()
        .into_reader()
        .take(MAX_ARCHIVE_SIZE_BYTES.saturating_add(1));
    let mut buf = [0u8; STREAM_CHUNK_BYTES];
    let mut downloaded: u64 = 0;

    loop {
        let n = limited
            .read(&mut buf)
            .unwrap_or_else(|err| panic!("stream read failed for '{url}': {err}"));
        if n == 0 {
            break;
        }
        downloaded = downloaded.saturating_add(n as u64);
        assert!(
            downloaded <= MAX_ARCHIVE_SIZE_BYTES,
            "archive '{url}' exceeded MAX_ARCHIVE_SIZE_BYTES ({MAX_ARCHIVE_SIZE_BYTES})"
        );
        out.write_all(&buf[..n]).expect("write archive chunk");
    }
    out.flush().expect("flush archive file");
}

fn extract_targz_safely(archive_file: &Path, dest_dir: &Path) {
    fs::create_dir_all(dest_dir).expect("create extraction root");
    let file = File::open(archive_file).expect("open downloaded archive");
    let gz = GzDecoder::new(file);
    let mut archive = Archive::new(gz);

    let mut entry_count: usize = 0;
    let mut total_unpacked: u64 = 0;

    for entry_res in archive.entries().expect("read tar entries") {
        let mut entry = entry_res.expect("valid tar header");
        entry_count += 1;
        assert!(
            entry_count <= MAX_EXTRACT_ENTRIES,
            "archive exceeded {MAX_EXTRACT_ENTRIES} entries"
        );

        let rel_path = entry.path().expect("UTF-8 tar entry path").into_owned();
        assert!(
            !rel_path.is_absolute()
                && rel_path
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
            "unsafe tar entry path rejected: {}",
            rel_path.display()
        );

        let out_path = dest_dir.join(&rel_path);
        match entry.header().entry_type() {
            EntryType::Directory => {
                fs::create_dir_all(&out_path).expect("create tar directory");
            }
            EntryType::Regular => {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent).expect("create parent directory");
                }
                let mut out_f = File::create(&out_path).expect("create extracted file");
                let mut buf = [0u8; STREAM_CHUNK_BYTES];
                loop {
                    let n = entry.read(&mut buf).expect("read tar entry body");
                    if n == 0 {
                        break;
                    }
                    total_unpacked = total_unpacked.saturating_add(n as u64);
                    assert!(
                        total_unpacked <= MAX_EXTRACT_TOTAL_BYTES,
                        "unpacked archive exceeded {MAX_EXTRACT_TOTAL_BYTES} bytes"
                    );
                    out_f.write_all(&buf[..n]).expect("write extracted file");
                }
            }
            other => panic!(
                "unsupported tar entry type {other:?} at '{}'",
                rel_path.display()
            ),
        }
    }
}

fn resolve_env_path_from_workspace_or_cwd(raw_path: &str) -> PathBuf {
    let direct = PathBuf::from(raw_path);
    if direct.exists() || direct.is_absolute() {
        return direct;
    }
    let ws_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(&direct);
    if ws_candidate.exists() {
        return ws_candidate;
    }
    direct
}

fn find_unpacked_model_root(dir: &Path) -> Option<PathBuf> {
    if dir.join("config.cfg").is_file() && dir.join("meta.json").is_file() {
        return Some(dir.to_path_buf());
    }
    let mut children: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| e.path())
        .collect();
    children.sort();
    for child in children {
        if let Some(found) = find_unpacked_model_root(&child) {
            return Some(found);
        }
    }
    None
}

#[test]
#[ignore = "requires SPACY_COMMUNITY_MODEL_DIR with all 14 installed models and --features all-community-languages,bundled-dicts"]
fn tier2_local_installed_community_models_smoke() {
    let model_dir_raw = std::env::var("SPACY_COMMUNITY_MODEL_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| {
            panic!(
                "SPACY_COMMUNITY_MODEL_DIR is not set. Run with:\n  \
                 SPACY_COMMUNITY_MODEL_DIR=/path/to/installed cargo test -p spacy-resf-community-pipeline \
                 --test real_models_smoke tier2_local_installed_community_models_smoke \
                 --features all-community-languages,bundled-dicts -- --ignored --nocapture"
            );
        });
    let has_bundled_dicts = cfg!(feature = "bundled-dicts");
    if enabled_community_languages().len() < COMMUNITY_TARGET_LANGUAGES.len() || !has_bundled_dicts
    {
        panic!(
            "tier2_local_installed_community_models_smoke requires Cargo features \
             `--features all-community-languages,bundled-dicts` on `spacy-resf-community-pipeline`"
        );
    }

    let model_root = resolve_env_path_from_workspace_or_cwd(&model_dir_raw);
    assert!(
        model_root.is_dir(),
        "SPACY_COMMUNITY_MODEL_DIR '{}' does not exist or is not a directory",
        model_root.display()
    );

    let registry = CommunityRegistry::bundled_snapshot().expect("valid bundled registry");
    assert_eq!(
        registry.models().len(),
        14,
        "expected 14 registered community models in bundled snapshot"
    );

    for entry in registry.models() {
        let pkg_name = entry.package_name();
        let candidate_dir = if model_root.join(&entry.id).join("config.cfg").is_file() {
            entry.id.clone()
        } else {
            pkg_name
        };
        let nlp = load_community_model_with_options(
            &candidate_dir,
            CommunityLoadOptions::new().with_search_paths(vec![model_root.clone()]),
        )
        .unwrap_or_else(|err| {
            panic!(
                "failed to load community model '{}' from '{}': {err}",
                entry.id,
                model_root.display()
            )
        });
        let sample = representative_test_sentence(&entry.lang);
        verify_loaded_pipeline_inference(entry, &nlp, sample);
    }
}

#[test]
#[ignore = "requires SPACY_LIVE_COMMUNITY_TEST=1, live HTTPS access, and target language Cargo features"]
fn tier3_live_community_registry_and_download_smoke() {
    let live_flag = std::env::var("SPACY_LIVE_COMMUNITY_TEST").unwrap_or_default();
    assert_eq!(
        live_flag.trim(),
        "1",
        "SPACY_LIVE_COMMUNITY_TEST=1 is required. Run with:\n  \
         SPACY_LIVE_COMMUNITY_TEST=1 cargo test -p spacy-resf-community-pipeline \
         --test real_models_smoke tier3_live_community_registry_and_download_smoke \
         --features all-community-languages,bundled-dicts -- --ignored --nocapture"
    );

    let registry = match std::env::var("SPACY_COMMUNITY_REGISTRY_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
        Some(local_path) => {
            let resolved_path = resolve_env_path_from_workspace_or_cwd(&local_path);
            println!(
                "Loading community registry from SPACY_COMMUNITY_REGISTRY_PATH='{}'",
                resolved_path.display()
            );
            CommunityRegistry::from_file(&resolved_path).unwrap_or_else(|err| {
                panic!(
                    "failed to load registry from '{}': {err}",
                    resolved_path.display()
                )
            })
        }
        None => {
            println!("Fetching remote community registry from '{DEFAULT_COMMUNITY_REGISTRY_URL}'");
            let raw = fetch_remote_registry_json(DEFAULT_COMMUNITY_REGISTRY_URL);
            CommunityRegistry::from_str(&raw)
                .unwrap_or_else(|err| panic!("failed to validate remote registry: {err}"))
        }
    };

    let target_query = std::env::var("SPACY_LIVE_COMMUNITY_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| String::from(DEFAULT_TIER3_SAMPLE_MODEL_ID));
    let entry = registry
        .resolve_model(&target_query)
        .unwrap_or_else(|err| panic!("failed to resolve '{target_query}' in registry: {err}"));

    assert!(
        is_community_language_enabled(&entry.lang),
        "target language '{}' for model '{}' is not enabled; pass `--features all-community-languages,bundled-dicts` (or `--features {}`)",
        entry.lang,
        entry.id,
        entry.tokenizer_backend.required_features.join(",")
    );

    let work_dir = std::env::temp_dir().join(format!(
        "spacy_comm_tier3_live_{}_{}",
        entry.lang,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create tier3 work_dir");

    let archive_path = work_dir.join(format!("{}.tar.gz", entry.id));
    println!(
        "Downloading '{}' ({} bytes)...",
        entry.mirror.url, entry.mirror.size_bytes
    );
    download_archive_to_file(&entry.mirror.url, &archive_path);

    let (actual_sha256, actual_bytes) =
        sha256_reader(&mut File::open(&archive_path).expect("open downloaded archive"))
            .expect("compute streaming SHA-256");
    assert_eq!(
        actual_bytes, entry.mirror.size_bytes,
        "archive byte count mismatch for '{}'",
        entry.id
    );
    assert_eq!(
        actual_sha256, entry.mirror.sha256,
        "archive SHA-256 mismatch for '{}'",
        entry.id
    );
    println!("  [VERIFY OK] size_bytes={actual_bytes} sha256={actual_sha256}");

    let unpack_dir = work_dir.join("unpacked");
    extract_targz_safely(&archive_path, &unpack_dir);
    let model_src_root = find_unpacked_model_root(&unpack_dir).unwrap_or_else(|| {
        panic!(
            "no model directory containing config.cfg and meta.json found inside '{}'",
            entry.id
        )
    });

    let install_root = work_dir.join("installed");
    fs::create_dir_all(&install_root).expect("create install_root");
    let pkg_name = entry.package_name();
    let installed_pkg_dir = install_root.join(&pkg_name);
    fs::rename(&model_src_root, &installed_pkg_dir).expect("move unpacked model into install_root");

    let nlp = load_community_model_with_options(
        &pkg_name,
        CommunityLoadOptions::new().with_search_paths(vec![install_root]),
    )
    .unwrap_or_else(|err| panic!("failed to load live-downloaded model '{}': {err}", entry.id));

    verify_loaded_pipeline_inference(entry, &nlp, representative_test_sentence(&entry.lang));

    let _ = fs::remove_dir_all(&work_dir);
}
