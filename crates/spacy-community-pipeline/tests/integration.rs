//! Integration tests for canonical `community-models/registry.json` parity,
//! `Cargo.toml` feature-gate cross-validation, clean-room recipe static checks,
//! feature-gated error diagnostics, and Archetype A/B/C pipeline execution.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use spacy_community_pipeline::{
    CommunityRegistry, ModelOrigin, RegistryFilter, SEGMENTER_TOKENIZER_FACTORY_NAME,
    SegmentationGranularity, TokenizerArchetype, TokenizerKind,
};
use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::serde::json_loads;

// DD:DQ-375 — Verify 1:1 byte identity between canonical community-models/registry.json and embedded bundled_registry.json.
// DD:DQ-376 — Verify config.cfg tokenizer authority across Archetype A rule packs and Archetype B/C SegmenterTokenizer.v1 models.
// DD:DQ-382 — Exercise default MIT build and feature-enabled community language pipelines without silent fallback.
// DD:DQ-385 — Cross-check registry required_features against Cargo.toml and statically validate cleanroom recipes against registry entries.

fn workspace_root_if_in_workspace(manifest_dir: &Path) -> Option<PathBuf> {
    let candidate = manifest_dir.join("../..");
    let workspace_manifest = candidate.join("Cargo.toml");
    let in_workspace = workspace_manifest.is_file()
        && fs::read_to_string(&workspace_manifest)
            .map(|s| s.contains("[workspace]"))
            .unwrap_or(false);
    if in_workspace { Some(candidate) } else { None }
}

fn parse_cargo_toml_features(manifest_raw: &str) -> BTreeSet<String> {
    let mut features = BTreeSet::new();
    let mut in_features = false;
    for line in manifest_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_features = trimmed == "[features]";
            continue;
        }
        if in_features
            && !line.starts_with(' ')
            && !line.starts_with('\t')
            && let Some((key, _)) = trimmed.split_once('=')
        {
            let name = key.trim().trim_matches('"');
            if !name.is_empty() {
                features.insert(String::from(name));
            }
        }
    }
    features
}

fn contains_non_commercial_spdx(spdx: &str) -> bool {
    let upper = spdx.to_ascii_uppercase();
    upper.contains("-NC-")
        || upper.ends_with("-NC")
        || upper.contains("-NC ")
        || upper.contains("BY-NC")
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeSourcesDoc {
    schema_version: u32,
    model: RecipeModelDoc,
    datasets: Vec<RecipeDatasetDoc>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeModelDoc {
    id: String,
    lang: String,
    name: String,
    version: String,
    spacy_compat: String,
    pipeline: Vec<String>,
    license: String,
    commercial_use: bool,
    tokenizer_backend: RecipeTokenizerDoc,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeTokenizerDoc {
    kind: TokenizerKind,
    archetype: TokenizerArchetype,
    #[serde(default)]
    granularity: Option<SegmentationGranularity>,
    required_features: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeDatasetDoc {
    name: String,
    role: String,
    url: String,
    #[serde(rename = "ref")]
    git_ref: String,
    commit: String,
    license: String,
    commercial_use: bool,
    #[serde(default)]
    split_policy: Option<String>,
    splits: RecipeSplitsDoc,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeSplitsDoc {
    train: u64,
    dev: u64,
    test: u64,
}

#[test]
fn canonical_registry_json_matches_embedded_bundled_snapshot_byte_for_byte() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let embedded_raw = include_str!("../src/bundled_registry.json");
    let snapshot = CommunityRegistry::bundled_snapshot().unwrap();
    assert_eq!(snapshot.schema_version, 1);
    assert_eq!(snapshot.models().len(), 14);

    let canonical_path = manifest_dir.join("../../community-models/registry.json");
    if workspace_root_if_in_workspace(manifest_dir).is_some() {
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

#[test]
fn registry_required_features_exist_in_crate_manifest() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml_raw = fs::read_to_string(manifest_dir.join("Cargo.toml")).unwrap();
    let declared_features = parse_cargo_toml_features(&cargo_toml_raw);
    assert!(
        declared_features.contains("segmenter") && declared_features.contains("bundled-dicts"),
        "failed to parse [features] table from Cargo.toml: {declared_features:?}"
    );

    let snapshot = CommunityRegistry::bundled_snapshot().unwrap();
    assert_eq!(snapshot.models().len(), 14);

    for entry in snapshot.models() {
        assert!(
            !entry.tokenizer_backend.required_features.is_empty(),
            "model '{}' must declare at least one required Cargo feature",
            entry.id
        );
        for feat in &entry.tokenizer_backend.required_features {
            assert!(
                declared_features.contains(feat),
                "model '{}' requires unknown Cargo feature '{}' not declared in crates/spacy-community-pipeline/Cargo.toml",
                entry.id,
                feat
            );
        }
    }
}

#[test]
fn cleanroom_recipes_sources_and_configs_validate_statically() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let recipes_dir = match workspace_root_if_in_workspace(manifest_dir) {
        Some(ws_root) => {
            let dir = ws_root.join("community-models/recipes");
            assert!(
                dir.is_dir(),
                "community-models/recipes/ must exist in workspace root"
            );
            dir
        }
        None => {
            let fallback = manifest_dir.join("../../community-models/recipes");
            if !fallback.is_dir() {
                // Standalone unpacked .crate directory outside workspace root.
                return;
            }
            fallback
        }
    };

    let mut lang_dirs: Vec<(String, PathBuf)> = fs::read_dir(&recipes_dir)
        .unwrap()
        .flatten()
        .filter(|entry| entry.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            if name == "scripts" {
                None
            } else {
                Some((name, entry.path()))
            }
        })
        .collect();
    lang_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    let expected_langs = ["ar", "hu", "id", "la", "sk", "th", "ur", "vi"];
    let found_langs: Vec<&str> = lang_dirs.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(
        found_langs, expected_langs,
        "unexpected clean-room recipe language directories"
    );

    let snapshot = CommunityRegistry::bundled_snapshot().unwrap();
    let cleanroom_entries =
        snapshot.filter(&RegistryFilter::new().with_origin(ModelOrigin::Cleanroom));
    assert_eq!(cleanroom_entries.len(), expected_langs.len());
    let registry_by_id: BTreeMap<&str, _> = cleanroom_entries
        .into_iter()
        .map(|entry| (entry.id.as_str(), entry))
        .collect();

    let mut recipe_ids = BTreeSet::new();
    for (lang, dir) in &lang_dirs {
        let sources_path = dir.join("sources.json");
        let config_path = dir.join("config.cfg");
        assert!(
            sources_path.is_file(),
            "missing sources.json for '{lang}' in {}",
            dir.display()
        );
        assert!(
            config_path.is_file(),
            "missing config.cfg for '{lang}' in {}",
            dir.display()
        );

        let sources_raw = fs::read_to_string(&sources_path).unwrap();
        assert!(
            !sources_raw.contains('\r'),
            "CRLF found in {}",
            sources_path.display()
        );
        let parsed: RecipeSourcesDoc = json_loads(&sources_raw)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", sources_path.display()));
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(&parsed.model.lang, lang);
        assert!(!parsed.datasets.is_empty());

        if contains_non_commercial_spdx(&parsed.model.license) {
            assert!(
                !parsed.model.commercial_use,
                "recipe '{}' model SPDX '{}' contains -NC but commercial_use == true",
                parsed.model.id, parsed.model.license
            );
        }

        let mut any_dataset_non_commercial = false;
        for ds in &parsed.datasets {
            assert!(!ds.name.trim().is_empty() && !ds.role.trim().is_empty());
            assert!(
                ds.url.starts_with("https://"),
                "dataset '{}' URL must use https://",
                ds.name
            );
            assert!(!ds.git_ref.trim().is_empty());
            assert!(
                ds.commit.len() == 40
                    && ds
                        .commit
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "dataset '{}' commit '{}' must be a 40-char lowercase SHA-1",
                ds.name,
                ds.commit
            );
            if let Some(ref policy) = ds.split_policy {
                assert!(!policy.trim().is_empty());
            }
            assert!(
                ds.splits.train > 0 && ds.splits.dev > 0 && ds.splits.test > 0,
                "dataset '{}' splits must all be positive",
                ds.name
            );
            if contains_non_commercial_spdx(&ds.license) {
                assert!(
                    !ds.commercial_use,
                    "dataset '{}' SPDX '{}' contains -NC but commercial_use == true",
                    ds.name, ds.license
                );
                any_dataset_non_commercial = true;
            }
            if !ds.commercial_use {
                any_dataset_non_commercial = true;
            }
        }
        if any_dataset_non_commercial {
            assert!(
                !parsed.model.commercial_use,
                "recipe '{}' aggregates a non-commercial dataset so model.commercial_use must be false",
                parsed.model.id
            );
        }

        // Parse and interpolate recipe config.cfg statically.
        let cfg_raw = fs::read_to_string(&config_path).unwrap();
        assert!(
            !cfg_raw.contains('\r'),
            "CRLF found in {}",
            config_path.display()
        );
        let cfg = Config::from_file(&config_path).unwrap_or_else(|e| {
            panic!(
                "Config::from_file failed for {}: {e}",
                config_path.display()
            )
        });
        let interp = cfg.interpolate().unwrap_or_else(|e| {
            panic!(
                "Config::interpolate failed for {}: {e}",
                config_path.display()
            )
        });
        assert_eq!(
            interp.get_value("nlp.lang").unwrap(),
            &ConfigValue::String(lang.clone())
        );
        let expected_pipe_cfg = ConfigValue::Array(
            parsed
                .model
                .pipeline
                .iter()
                .cloned()
                .map(ConfigValue::String)
                .collect(),
        );
        assert_eq!(
            interp.get_value("nlp.pipeline").unwrap(),
            &expected_pipe_cfg
        );

        match parsed.model.tokenizer_backend.archetype {
            TokenizerArchetype::A => {
                assert_eq!(
                    parsed.model.tokenizer_backend.kind,
                    TokenizerKind::NativeRulePack
                );
                assert!(parsed.model.tokenizer_backend.granularity.is_none());
                assert_eq!(
                    interp.get_value("nlp.tokenizer.@tokenizers").unwrap(),
                    &ConfigValue::String(String::from("spacy.Tokenizer.v1"))
                );
            }
            TokenizerArchetype::B | TokenizerArchetype::C | TokenizerArchetype::D => {
                assert_eq!(
                    parsed.model.tokenizer_backend.kind,
                    TokenizerKind::MorphemeSegmenter
                );
                let gran = parsed
                    .model
                    .tokenizer_backend
                    .granularity
                    .expect("Archetype B/C/D recipe requires granularity");
                assert_eq!(
                    interp.get_value("nlp.tokenizer.@tokenizers").unwrap(),
                    &ConfigValue::String(String::from(SEGMENTER_TOKENIZER_FACTORY_NAME))
                );
                assert_eq!(
                    interp.get_value("nlp.tokenizer.lang").unwrap(),
                    &ConfigValue::String(lang.clone())
                );
                assert_eq!(
                    interp.get_value("nlp.tokenizer.granularity").unwrap(),
                    &ConfigValue::String(String::from(gran.as_str()))
                );
            }
        }

        // Verify 1:1 correspondence against registry.json cleanroom entry.
        assert!(
            recipe_ids.insert(parsed.model.id.clone()),
            "duplicate recipe model id '{}'",
            parsed.model.id
        );
        let reg_entry = registry_by_id
            .get(parsed.model.id.as_str())
            .unwrap_or_else(|| {
                panic!(
                    "recipe model '{}' missing from registry.json cleanroom entries",
                    parsed.model.id
                )
            });
        assert_eq!(reg_entry.lang, parsed.model.lang);
        assert_eq!(reg_entry.name, parsed.model.name);
        assert_eq!(reg_entry.version, parsed.model.version);
        assert_eq!(reg_entry.spacy_compat, parsed.model.spacy_compat);
        assert_eq!(reg_entry.pipeline, parsed.model.pipeline);
        assert_eq!(reg_entry.license, parsed.model.license);
        assert_eq!(reg_entry.commercial_use, parsed.model.commercial_use);
        assert_eq!(
            reg_entry.tokenizer_backend.kind,
            parsed.model.tokenizer_backend.kind
        );
        assert_eq!(
            reg_entry.tokenizer_backend.archetype,
            parsed.model.tokenizer_backend.archetype
        );
        assert_eq!(
            reg_entry.tokenizer_backend.granularity,
            parsed.model.tokenizer_backend.granularity
        );
        assert_eq!(
            reg_entry.tokenizer_backend.required_features,
            parsed.model.tokenizer_backend.required_features
        );
        if !reg_entry.pipeline.iter().any(|c| c == "ner") {
            let desc = reg_entry.description.as_deref().unwrap_or("");
            assert!(
                desc.to_ascii_lowercase().contains("no ner"),
                "syntax-only cleanroom model '{}' description must explicitly note 'no NER', got: {desc:?}",
                reg_entry.id
            );
        }
    }

    assert_eq!(recipe_ids.len(), registry_by_id.len());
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
        blank_community, enabled_community_languages, load_community_model,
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
        CommunityLoadOptions, blank_community, enabled_community_languages,
        load_community_model_with_options,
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
