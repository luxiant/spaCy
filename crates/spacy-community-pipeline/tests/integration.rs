//! Integration tests for canonical `community-models/registry.json` parity,
//! feature-gated error diagnostics, and Archetype A/B/C pipeline execution.

use std::fs;
use std::path::Path;

use spacy_community_pipeline::CommunityRegistry;

// DD:DQ-375 — Verify 1:1 byte identity between canonical community-models/registry.json and embedded bundled_registry.json.
// DD:DQ-376 — Verify config.cfg tokenizer authority across Archetype A rule packs and Archetype B/C SegmenterTokenizer.v1 models.
// DD:DQ-382 — Exercise default MIT build and feature-enabled community language pipelines without silent fallback.

#[test]
fn canonical_registry_json_matches_embedded_bundled_snapshot_byte_for_byte() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let embedded_raw = include_str!("../src/bundled_registry.json");
    let snapshot = CommunityRegistry::bundled_snapshot().unwrap();
    assert_eq!(snapshot.schema_version, 1);

    let workspace_manifest = manifest_dir.join("../../Cargo.toml");
    let canonical_path = manifest_dir.join("../../community-models/registry.json");
    let in_workspace = workspace_manifest.is_file()
        && fs::read_to_string(&workspace_manifest)
            .map(|s| s.contains("[workspace]"))
            .unwrap_or(false);

    if in_workspace {
        assert!(
            canonical_path.is_file(),
            "canonical community-models/registry.json must exist in workspace root"
        );
        let canonical_raw = fs::read_to_string(&canonical_path).unwrap();
        assert_eq!(
            canonical_raw, embedded_raw,
            "community-models/registry.json and src/bundled_registry.json must be byte-identical"
        );
        assert!(!canonical_raw.contains('\r'));
        let from_disk = CommunityRegistry::from_file(&canonical_path).unwrap();
        assert_eq!(from_disk, snapshot);
    } else if canonical_path.is_file() {
        let canonical_raw = fs::read_to_string(&canonical_path).unwrap();
        assert_eq!(canonical_raw, embedded_raw);
    }
}

#[cfg(not(feature = "segmenter"))]
#[test]
fn default_mit_build_reports_explicit_config_error_without_silent_fallback() {
    use spacy_community_pipeline::{
        blank_community, community_language_registry, community_registry_hub,
        enabled_community_languages, load_community_model,
    };
    use spacy_infra::error::SpacyError;

    assert!(enabled_community_languages().is_empty());

    let reg_err = community_language_registry().unwrap_err();
    assert!(matches!(reg_err, SpacyError::Config(_)));
    assert!(reg_err.to_string().contains("segmenter"));
    assert!(!reg_err.to_string().contains("DD:"));

    let hub_err = community_registry_hub().unwrap_err();
    assert!(matches!(hub_err, SpacyError::Config(_)));
    assert!(hub_err.to_string().contains("segmenter"));

    let blank_err = blank_community("hu").unwrap_err();
    assert!(matches!(blank_err, SpacyError::Config(_)));
    let msg = blank_err.to_string();
    assert!(msg.contains("segmenter"));
    assert!(msg.contains("lang-hu"));
    assert!(msg.contains("bundled-dicts"));
    assert!(!msg.contains("DD:"));

    let load_err = load_community_model("nonexistent_hu_model").unwrap_err();
    assert!(matches!(load_err, SpacyError::Config(_)));
}

#[cfg(feature = "lang-bg")]
#[test]
fn archetype_a_bulgarian_rule_pack_loads_and_preserves_lossless_doc_text() {
    use spacy_community_pipeline::{
        SEGMENTER_TOKENIZER_FACTORY_NAME, blank_community, enabled_community_languages,
        load_community_model,
    };
    use spacy_language::AddPipeOptions;

    assert!(enabled_community_languages().contains(&"bg"));
    let mut nlp = blank_community("bg").unwrap();
    assert_eq!(nlp.lang(), "bg");
    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let text = "София е столицата на България. Здравей, свят!";
    let doc = nlp.call(text).unwrap();
    assert_eq!(doc.text(), text);
    assert!(doc.len() >= 8);
    assert_eq!(doc.sents().unwrap().len(), 2);

    // Disk roundtrip preserves native rule-pack [nlp.tokenizer] without SegmenterTokenizer.v1 override.
    let dir = std::env::temp_dir().join(format!("spacy_comm_bg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    nlp.to_disk(&dir, &[]).unwrap();
    let cfg_raw = fs::read_to_string(dir.join("config.cfg")).unwrap();
    assert!(!cfg_raw.contains(SEGMENTER_TOKENIZER_FACTORY_NAME));

    let restored = load_community_model(&dir).unwrap();
    let restored_doc = restored.call(text).unwrap();
    assert_eq!(restored_doc.text(), text);
    assert_eq!(restored_doc.len(), doc.len());
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(all(feature = "lang-hu", feature = "bundled-dicts"))]
#[test]
fn archetype_b_hungarian_segmenter_tokenizer_config_roundtrips_and_delegates_search_paths() {
    use spacy_community_pipeline::{
        CommunityLoadOptions, SEGMENTER_TOKENIZER_FACTORY_NAME, blank_community,
        enabled_community_languages, load_community_model_with_options,
    };
    use spacy_language::AddPipeOptions;

    assert!(enabled_community_languages().contains(&"hu"));
    let mut nlp = blank_community("hu").unwrap();
    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let text = "Tudod-e, hogy a víz 100°C-ben forr? Budapest szép város.";
    let doc = nlp.call(text).unwrap();
    assert_eq!(doc.text(), text);
    assert!(doc.len() >= 10);

    let root = std::env::temp_dir().join(format!("spacy_comm_hu_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let model_dir = root.join("hu_demo_sm");
    nlp.to_disk(&model_dir, &[]).unwrap();

    let cfg_raw = fs::read_to_string(model_dir.join("config.cfg")).unwrap();
    assert!(cfg_raw.contains(SEGMENTER_TOKENIZER_FACTORY_NAME));

    let loaded = load_community_model_with_options(
        "hu_demo_sm",
        CommunityLoadOptions::new().with_search_paths(vec![root.clone()]),
    )
    .unwrap();
    let loaded_doc = loaded.call(text).unwrap();
    assert_eq!(loaded_doc.text(), text);
    assert_eq!(loaded_doc.len(), doc.len());
    let _ = fs::remove_dir_all(&root);
}

#[cfg(all(feature = "lang-th", feature = "bundled-dicts"))]
#[test]
fn archetype_c_thai_unspaced_segmenter_preserves_lossless_text() {
    use spacy_community_pipeline::{blank_community, enabled_community_languages};

    assert!(enabled_community_languages().contains(&"th"));
    let nlp = blank_community("th").unwrap();
    let text = "ฉันรักภาษาไทยและเขียนโปรแกรมด้วย Rust";
    let doc = nlp.call(text).unwrap();
    assert_eq!(doc.text(), text);
    assert!(doc.len() >= 5);
}

#[cfg(all(feature = "segmenter", not(feature = "lang-hu")))]
#[test]
fn disabled_target_language_feature_returns_e048_naming_missing_feature() {
    use spacy_community_pipeline::blank_community;

    let err = blank_community("hu").unwrap_err();
    assert_eq!(err.code(), Some("E048"));
    assert!(err.to_string().contains("lang-hu"));
    assert!(!err.to_string().contains("DD:"));
}
