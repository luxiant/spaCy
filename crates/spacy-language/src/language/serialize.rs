//! Exclude-filtered binary and directory serialization (`to_bytes`/`from_bytes`/`to_disk`/`from_disk`)
//! and single-path [`Language::load_from_disk`] (`DQ-80`, `DQ-82`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use spacy_core::util::{BytesGetter, ensure_path, to_bytes_map};
use spacy_infra::config::Config;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads, msgpack_loads, read_json, write_json};

use crate::diag::emit_debug;

use super::Language;
use super::config::FromConfigOptions;
use super::meta::LanguageMeta;

// DD:DQ-80 — Serialize Language deterministically with exclude filtering, restore vocab before tokenizer/components, and reject missing required entries.
// DD:DQ-41 — Follow exclude-filtered key matching semantics (exact key or stem before '.').
// DD:DQ-122 — Propagate meta.json vectors.name onto Vocab::vectors after disk/bytes restoration.
// DD:DQ-233 — Skip tokenizer state serialization and restoration when DocTokenizer::is_serializable() is false.

const SERIALIZATION_FORMAT: &str = "msgpack";

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

pub(crate) fn language_to_bytes(nlp: &Language, exclude: &[&str]) -> Result<Vec<u8>> {
    let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
    getters.insert("vocab", Box::new(|| nlp.vocab.to_bytes(exclude)));
    if nlp.tokenizer.is_serializable() {
        getters.insert("tokenizer", Box::new(|| nlp.tokenizer.to_bytes(&["vocab"])));
    }
    getters.insert(
        "meta.json",
        Box::new(|| Ok(json_dumps(&nlp.meta)?.into_bytes())),
    );
    getters.insert(
        "config.cfg",
        Box::new(|| Ok(nlp.config.to_str()?.into_bytes())),
    );
    for entry in &nlp.components {
        if !entry.pipe.is_serializable() || is_excluded(&entry.name, exclude) {
            continue;
        }
        let pipe = entry.pipe.as_ref();
        getters.insert(
            entry.name.as_str(),
            Box::new(move || pipe.to_bytes(&["vocab"])),
        );
    }

    emit_debug("language.to_bytes", "Serializing Language pipeline state.");
    to_bytes_map(&getters, exclude)
}

pub(crate) fn language_from_bytes(
    nlp: &mut Language,
    bytes: &[u8],
    exclude: &[&str],
) -> Result<()> {
    let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;

    // Explicit deterministic restoration order:
    // config.cfg -> meta.json -> vocab -> tokenizer -> serializable components.
    if !is_excluded("config.cfg", exclude) {
        let payload = bundle
            .get("config.cfg")
            .ok_or_else(|| SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: String::from("missing required serialized field 'config.cfg'"),
            })?;
        let text = std::str::from_utf8(payload).map_err(|err| SpacyError::Serialization {
            format: SERIALIZATION_FORMAT,
            message: format!("invalid UTF-8 in serialized 'config.cfg': {err}"),
        })?;
        nlp.config = Config::from_str(text)?;
    }

    if !is_excluded("meta.json", exclude) {
        let payload = bundle
            .get("meta.json")
            .ok_or_else(|| SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: String::from("missing required serialized field 'meta.json'"),
            })?;
        let text = std::str::from_utf8(payload).map_err(|err| SpacyError::Serialization {
            format: SERIALIZATION_FORMAT,
            message: format!("invalid UTF-8 in serialized 'meta.json': {err}"),
        })?;
        let loaded_meta: LanguageMeta = json_loads(text)?;
        nlp.meta = loaded_meta;
    }

    if !is_excluded("vocab", exclude) {
        let payload = bundle
            .get("vocab")
            .ok_or_else(|| SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: String::from("missing required serialized field 'vocab'"),
            })?;
        nlp.vocab.from_bytes(payload, exclude)?;
    }
    if !is_excluded("meta.json", exclude)
        && let Some(meta_vec_name) = nlp.meta.vectors.name.clone()
    {
        nlp.vocab
            .with_vectors_mut(|vecs| vecs.set_name(Some(meta_vec_name)))?;
    }

    if nlp.tokenizer.is_serializable() && !is_excluded("tokenizer", exclude) {
        let payload = bundle
            .get("tokenizer")
            .ok_or_else(|| SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: String::from("missing required serialized field 'tokenizer'"),
            })?;
        nlp.tokenizer.from_bytes(payload, &["vocab"])?;
    }

    for entry in &mut nlp.components {
        if !entry.pipe.is_serializable() || is_excluded(&entry.name, exclude) {
            continue;
        }
        let payload = bundle
            .get(&entry.name)
            .ok_or_else(|| SpacyError::Serialization {
                format: SERIALIZATION_FORMAT,
                message: format!(
                    "missing required serialized component '{}' in Language payload",
                    entry.name
                ),
            })?;
        entry.pipe.from_bytes(payload, &["vocab"])?;
    }

    nlp.sync_meta_dynamic_fields();
    emit_debug("language.from_bytes", "Loaded Language pipeline state.");
    Ok(())
}

pub(crate) fn language_to_disk(
    nlp: &Language,
    path: impl AsRef<Path>,
    exclude: &[&str],
) -> Result<()> {
    let dir = ensure_path(path);
    if !dir.exists() {
        fs::create_dir_all(&dir)?;
    }

    if !is_excluded("meta.json", exclude) {
        write_json(dir.join("meta.json"), &nlp.meta)?;
    }
    if !is_excluded("config.cfg", exclude) {
        nlp.config.to_file(dir.join("config.cfg"))?;
    }
    if nlp.tokenizer.is_serializable() && !is_excluded("tokenizer", exclude) {
        nlp.tokenizer.to_disk(&dir.join("tokenizer"), &["vocab"])?;
    }
    for entry in &nlp.components {
        if !entry.pipe.is_serializable() || is_excluded(&entry.name, exclude) {
            continue;
        }
        entry.pipe.to_disk(&dir.join(&entry.name), &["vocab"])?;
    }
    if !is_excluded("vocab", exclude) {
        nlp.vocab.to_disk(dir.join("vocab"), exclude)?;
    }

    emit_debug("language.to_disk", "Persisted Language pipeline to disk.");
    Ok(())
}

pub(crate) fn language_from_disk(
    nlp: &mut Language,
    path: impl AsRef<Path>,
    exclude: &[&str],
) -> Result<()> {
    let dir = ensure_path(path);
    if !dir.exists() {
        return Err(SpacyError::domain(
            "E052",
            format!("Can't find model directory: {}", dir.display()),
        ));
    }

    // Explicit deterministic restoration order:
    // config.cfg -> meta.json -> vocab -> tokenizer -> serializable components.
    if !is_excluded("config.cfg", exclude) {
        let cfg_path = dir.join("config.cfg");
        if !cfg_path.is_file() {
            return Err(SpacyError::domain(
                "E053",
                format!("Could not read config.cfg from {}", dir.display()),
            ));
        }
        nlp.config = Config::from_file(&cfg_path)?;
    }

    if !is_excluded("meta.json", exclude) {
        let loaded_meta = load_and_validate_meta_file(&dir)?;
        nlp.meta = loaded_meta;
    }

    if !is_excluded("vocab", exclude) {
        let vocab_path = dir.join("vocab");
        if !vocab_path.exists() {
            return Err(SpacyError::domain(
                "E053",
                format!("Could not read vocab from {}", dir.display()),
            ));
        }
        nlp.vocab.from_disk(&vocab_path, exclude)?;
    }
    if !is_excluded("meta.json", exclude)
        && let Some(meta_vec_name) = nlp.meta.vectors.name.clone()
    {
        nlp.vocab
            .with_vectors_mut(|vecs| vecs.set_name(Some(meta_vec_name)))?;
    }

    if nlp.tokenizer.is_serializable() && !is_excluded("tokenizer", exclude) {
        let tok_path = dir.join("tokenizer");
        if !tok_path.exists() {
            return Err(SpacyError::domain(
                "E053",
                format!("Could not read tokenizer from {}", dir.display()),
            ));
        }
        nlp.tokenizer.from_disk(&tok_path, &["vocab"])?;
    }

    for entry in &mut nlp.components {
        if !entry.pipe.is_serializable() || is_excluded(&entry.name, exclude) {
            continue;
        }
        let comp_path = dir.join(&entry.name);
        if !comp_path.exists() {
            return Err(SpacyError::domain(
                "E053",
                format!("Could not read {} from {}", entry.name, dir.display()),
            ));
        }
        entry.pipe.from_disk(&comp_path, &["vocab"])?;
    }

    nlp.sync_meta_dynamic_fields();
    emit_debug("language.from_disk", "Loaded Language pipeline from disk.");
    Ok(())
}

pub(crate) fn load_language_from_disk(
    path: impl AsRef<Path>,
    mut options: FromConfigOptions<'_>,
) -> Result<Language> {
    let dir = ensure_path(path);
    if !dir.exists() {
        return Err(SpacyError::domain(
            "E052",
            format!("Can't find model directory: {}", dir.display()),
        ));
    }

    let exclude_owned = options.exclude.clone();
    let exclude_refs: Vec<&str> = exclude_owned.iter().map(String::as_str).collect();

    // Load and validate meta.json unless explicit options.meta was provided or "meta" is excluded.
    let meta_excluded = is_excluded("meta.json", &exclude_refs);
    if options.meta.is_none() && !meta_excluded {
        let loaded_meta = load_and_validate_meta_file(&dir)?;
        options.meta = Some(loaded_meta);
    }

    let cfg_path = dir.join("config.cfg");
    if !cfg_path.is_file() {
        return Err(SpacyError::domain(
            "E053",
            format!("Could not read config file from {}", cfg_path.display()),
        ));
    }
    let config = Config::from_file(&cfg_path)?;

    let mut nlp = Language::from_config_with_options(&config, options)?;

    // Preserve the already-merged config (with overrides) and meta during state loading.
    let mut disk_exclude: Vec<&str> = exclude_refs;
    if !is_excluded("config.cfg", &disk_exclude) {
        disk_exclude.push("config");
    }
    if !is_excluded("meta.json", &disk_exclude) {
        disk_exclude.push("meta");
    }

    nlp.from_disk(&dir, &disk_exclude)?;
    Ok(nlp)
}

fn load_and_validate_meta_file(dir: &Path) -> Result<LanguageMeta> {
    let meta_path = dir.join("meta.json");
    if !meta_path.is_file() {
        return Err(SpacyError::domain(
            "E053",
            format!("Could not read meta.json from {}", dir.display()),
        ));
    }
    let meta: LanguageMeta = read_json(&meta_path)?;
    meta.validate_required_settings()?;
    Ok(meta)
}
