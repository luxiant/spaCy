//! Layer 6 lookup table re-exports and external lemmatizer lookup loader/validator (`DQ-106`).
//!
//! Large lookup datasets (`spacy-lookups-data`) are intentionally not embedded in crate binaries;
//! callers load external `.json`, `.json.gz`, `.msgpack`, `.msgpack.gz`, or `lookups.bin` files
//! through these strict loaders.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spacy_core::util::ensure_path;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{read_json, read_msgpack};

use crate::pipeline::lemmatizer::LemmatizerMode;

pub use spacy_core::lookups::*;

// DD:DQ-106 — Re-export spacy_core::lookups and provide strict external file/directory loaders and schema validation without static datasets.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableFileFormat {
    Json,
    Msgpack,
}

fn parse_table_filename(file_name: &str) -> Option<(&str, TableFileFormat)> {
    let without_gz = file_name
        .strip_suffix(".gz")
        .or_else(|| file_name.strip_suffix(".GZ"))
        .unwrap_or(file_name);

    if let Some(stem) = without_gz
        .strip_suffix(".json")
        .or_else(|| without_gz.strip_suffix(".JSON"))
    {
        return Some((stem, TableFileFormat::Json));
    }
    if let Some(stem) = without_gz
        .strip_suffix(".msgpack")
        .or_else(|| without_gz.strip_suffix(".MSGPACK"))
    {
        return Some((stem, TableFileFormat::Msgpack));
    }
    None
}

/// Load a single [`Table`] from an external `.json`, `.json.gz`, `.msgpack`, or `.msgpack.gz` file.
///
/// The payload top level must be a string-keyed map. Missing paths, unsupported extensions,
/// non-map top-level payloads, and corrupted files return an explicit [`SpacyError`].
pub fn load_table_from_file(name: impl Into<String>, path: impl AsRef<Path>) -> Result<Table> {
    let table_name = name.into();
    if table_name.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "lookup table name must not be empty",
        )));
    }
    let file_path = ensure_path(path);
    if !file_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "lookup table file does not exist: {}",
            file_path.display()
        )));
    }
    if !file_path.is_file() {
        return Err(SpacyError::InvalidInput(format!(
            "lookup table path is not a regular file: {}",
            file_path.display()
        )));
    }

    let file_name = file_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "lookup table path has non-UTF-8 file name: {}",
                file_path.display()
            ))
        })?;

    let Some((_, format)) = parse_table_filename(file_name) else {
        return Err(SpacyError::InvalidInput(format!(
            "unsupported lookup table file extension '{}': expected .json, .json.gz, .msgpack, or .msgpack.gz",
            file_path.display()
        )));
    };

    let value: LookupValue = match format {
        TableFileFormat::Json => read_json(&file_path)?,
        TableFileFormat::Msgpack => read_msgpack(&file_path)?,
    };

    let LookupValue::Map(entries) = value else {
        let fmt_label = match format {
            TableFileFormat::Json => "json",
            TableFileFormat::Msgpack => "msgpack",
        };
        return Err(SpacyError::Serialization {
            format: fmt_label,
            message: format!(
                "lookup table '{}' in '{}' must have a top-level map/object payload",
                table_name,
                file_path.display()
            ),
        });
    };

    let mut table = Table::new(table_name);
    for (key, val) in entries {
        table.set(key, val);
    }
    Ok(table)
}

fn resolve_table_name_for_lang<'a>(stem: &'a str, lang: Option<&str>) -> Option<&'a str> {
    match lang {
        Some(code) => {
            let prefix = format!("{code}_");
            if let Some(stripped) = stem.strip_prefix(&prefix) {
                return Some(stripped);
            }
            if stem.starts_with("lemma_") {
                return Some(stem);
            }
            if stem.contains("_lemma_") {
                return None;
            }
            Some(stem)
        }
        None => {
            if stem.starts_with("lemma_") {
                return Some(stem);
            }
            if let Some(pos) = stem.find("_lemma_") {
                return Some(&stem[pos + 1..]);
            }
            Some(stem)
        }
    }
}

/// Load a [`Lookups`] container from a directory containing `lookups.bin` or external
/// table files (`.json`, `.json.gz`, `.msgpack`, `.msgpack.gz`) in deterministic sorted order.
///
/// When `lang` is provided (e.g. `Some("en")`), filenames prefixed with `<lang>_` (such as
/// `en_lemma_rules.json.gz`) are normalized to their canonical table names (`lemma_rules`)
/// while files belonging to other `<other>_lemma_*` prefixes are skipped.
/// Missing paths, non-directory paths, empty directories with no matching lookup files, and
/// malformed files return an explicit [`SpacyError`] instead of silently falling back to an
/// empty [`Lookups`].
pub fn load_lookups_from_dir(dir: impl AsRef<Path>, lang: Option<&str>) -> Result<Lookups> {
    let dir_path = ensure_path(dir);
    if !dir_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "lookups directory does not exist: {}",
            dir_path.display()
        )));
    }
    if !dir_path.is_dir() {
        return Err(SpacyError::InvalidInput(format!(
            "lookups path is not a directory: {}",
            dir_path.display()
        )));
    }

    let bin_path = dir_path.join(DEFAULT_LOOKUPS_FILENAME);
    if bin_path.is_file() {
        let bytes = fs::read(&bin_path)?;
        let mut lookups = Lookups::new();
        lookups.from_bytes(&bytes)?;
        return Ok(lookups);
    }

    let mut candidate_files: BTreeMap<String, PathBuf> = BTreeMap::new();
    for entry_res in fs::read_dir(&dir_path)? {
        let entry = entry_res?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if parse_table_filename(name).is_some() {
            candidate_files.insert(name.to_string(), path);
        }
    }

    let mut lookups = Lookups::new();
    let mut loaded_count = 0_usize;
    for (file_name, file_path) in candidate_files {
        let Some((stem, _)) = parse_table_filename(&file_name) else {
            continue;
        };
        let Some(table_name) = resolve_table_name_for_lang(stem, lang) else {
            continue;
        };
        let table = load_table_from_file(table_name, &file_path)?;
        lookups.add_table_with(table)?;
        loaded_count += 1;
    }

    if loaded_count == 0 {
        return Err(SpacyError::InvalidInput(format!(
            "no lookup table files found in directory '{}'",
            dir_path.display()
        )));
    }

    Ok(lookups)
}

/// Validate that `lookups` satisfies required table presence (`E1004`) and `LookupValue` schema
/// invariants for `mode`.
pub fn validate_lemmatizer_lookups(lookups: &Lookups, mode: LemmatizerMode) -> Result<()> {
    let required = mode.required_tables();
    for &table_name in required {
        if !lookups.has_table(table_name) {
            return Err(SpacyError::domain(
                "E1004",
                format!(
                    "Missing lemmatizer table(s) found for lemmatizer mode '{}'. Required tables: {:?}. Found: {:?}.",
                    mode.as_str(),
                    required,
                    lookups.tables()
                ),
            ));
        }
    }

    if lookups.has_table("lemma_lookup") {
        let table = lookups.get_table("lemma_lookup")?;
        validate_lemma_lookup_table(table)?;
    }
    if lookups.has_table("lemma_rules") {
        let table = lookups.get_table("lemma_rules")?;
        validate_lemma_rules_table(table)?;
    }
    if lookups.has_table("lemma_exc") {
        let table = lookups.get_table("lemma_exc")?;
        validate_lemma_exc_table(table)?;
    }
    if lookups.has_table("lemma_index") {
        let table = lookups.get_table("lemma_index")?;
        validate_lemma_index_table(table)?;
    }

    Ok(())
}

fn validate_lemma_lookup_table(table: &Table) -> Result<()> {
    for (&key_id, val) in table.entries() {
        match val {
            LookupValue::String(_) => {}
            LookupValue::Array(items)
                if items.iter().all(|v| matches!(v, LookupValue::String(_))) => {}
            _ => {
                return Err(SpacyError::InvalidInput(format!(
                    "invalid value in 'lemma_lookup' for hash {key_id}: expected string or array of strings"
                )));
            }
        }
    }
    Ok(())
}

fn validate_lemma_rules_table(table: &Table) -> Result<()> {
    for (&key_id, val) in table.entries() {
        let LookupValue::Array(rules) = val else {
            return Err(SpacyError::InvalidInput(format!(
                "invalid value in 'lemma_rules' for POS hash {key_id}: expected array of [old, new] string pairs"
            )));
        };
        for rule in rules {
            match rule {
                LookupValue::Array(pair)
                    if pair.len() == 2
                        && matches!(pair[0], LookupValue::String(_))
                        && matches!(pair[1], LookupValue::String(_)) => {}
                _ => {
                    return Err(SpacyError::InvalidInput(format!(
                        "invalid rule entry in 'lemma_rules' for POS hash {key_id}: expected [old, new] string pair"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_lemma_exc_table(table: &Table) -> Result<()> {
    for (&key_id, val) in table.entries() {
        let LookupValue::Map(exc_map) = val else {
            return Err(SpacyError::InvalidInput(format!(
                "invalid value in 'lemma_exc' for POS hash {key_id}: expected map of word -> array of strings"
            )));
        };
        for (word, forms) in exc_map {
            match forms {
                LookupValue::String(_) => {}
                LookupValue::Array(items)
                    if items.iter().all(|v| matches!(v, LookupValue::String(_))) => {}
                _ => {
                    return Err(SpacyError::InvalidInput(format!(
                        "invalid exception value in 'lemma_exc' for word '{word}': expected string or array of strings"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_lemma_index_table(table: &Table) -> Result<()> {
    for (&key_id, val) in table.entries() {
        let LookupValue::Array(words) = val else {
            return Err(SpacyError::InvalidInput(format!(
                "invalid value in 'lemma_index' for POS hash {key_id}: expected array of base-form strings"
            )));
        };
        if !words.iter().all(|v| matches!(v, LookupValue::String(_))) {
            return Err(SpacyError::InvalidInput(format!(
                "invalid element in 'lemma_index' for POS hash {key_id}: expected string entries"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_infra::serde::{write_json, write_msgpack};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_rules_lookups_{label}_{}_{id}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn load_table_and_dir_supports_json_msgpack_gzip_and_rejects_errors() {
        let dir = temp_dir("formats");

        // Write JSON, JSON.GZ, MSGPACK, and MSGPACK.GZ tables with language prefixes.
        let mut lookup_map = BTreeMap::new();
        lookup_map.insert(
            String::from("coped"),
            LookupValue::String(String::from("cope")),
        );
        write_json(
            dir.join("en_lemma_lookup.json"),
            &LookupValue::Map(lookup_map),
        )
        .unwrap();

        let mut rules_map = BTreeMap::new();
        rules_map.insert(
            String::from("verb"),
            LookupValue::Array(vec![LookupValue::Array(vec![
                LookupValue::String(String::from("ing")),
                LookupValue::String(String::new()),
            ])]),
        );
        write_json(
            dir.join("en_lemma_rules.json.gz"),
            &LookupValue::Map(rules_map),
        )
        .unwrap();

        let mut exc_inner = BTreeMap::new();
        exc_inner.insert(
            String::from("coping"),
            LookupValue::Array(vec![LookupValue::String(String::from("cope"))]),
        );
        let mut exc_map = BTreeMap::new();
        exc_map.insert(String::from("verb"), LookupValue::Map(exc_inner));
        write_msgpack(dir.join("en_lemma_exc.msgpack"), &LookupValue::Map(exc_map)).unwrap();

        let mut idx_map = BTreeMap::new();
        idx_map.insert(
            String::from("verb"),
            LookupValue::Array(vec![LookupValue::String(String::from("cope"))]),
        );
        write_msgpack(
            dir.join("en_lemma_index.msgpack.gz"),
            &LookupValue::Map(idx_map),
        )
        .unwrap();

        // Another language's table should be skipped when lang = Some("en").
        let mut de_map = BTreeMap::new();
        de_map.insert(
            String::from("ging"),
            LookupValue::String(String::from("gehen")),
        );
        write_json(dir.join("de_lemma_lookup.json"), &LookupValue::Map(de_map)).unwrap();

        let loaded = load_lookups_from_dir(&dir, Some("en")).unwrap();
        assert_eq!(
            loaded.tables(),
            vec!["lemma_exc", "lemma_index", "lemma_lookup", "lemma_rules"]
        );
        validate_lemmatizer_lookups(&loaded, LemmatizerMode::Lookup).unwrap();
        validate_lemmatizer_lookups(&loaded, LemmatizerMode::Rule).unwrap();

        // Missing path, non-object JSON, and corrupt payload fail explicitly.
        assert!(load_lookups_from_dir(dir.join("does_not_exist"), Some("en")).is_err());

        let bad_arr = dir.join("bad_array.json");
        fs::write(&bad_arr, "[1, 2, 3]").unwrap();
        assert!(matches!(
            load_table_from_file("bad", &bad_arr),
            Err(SpacyError::Serialization { .. })
        ));

        let corrupt = dir.join("corrupt.json");
        fs::write(&corrupt, "{not valid json").unwrap();
        assert!(matches!(
            load_table_from_file("corrupt", &corrupt),
            Err(SpacyError::Serialization { .. })
        ));

        let empty_dir = temp_dir("empty");
        assert!(load_lookups_from_dir(&empty_dir, Some("en")).is_err());

        // Missing required table -> E1004; invalid schema -> InvalidInput.
        let mut bad_lookups = Lookups::new();
        assert_eq!(
            validate_lemmatizer_lookups(&bad_lookups, LemmatizerMode::Rule)
                .unwrap_err()
                .code(),
            Some("E1004")
        );
        let rules_tbl = bad_lookups.add_table("lemma_rules").unwrap();
        rules_tbl.set("verb", LookupValue::Int(42));
        assert!(matches!(
            validate_lemmatizer_lookups(&bad_lookups, LemmatizerMode::Rule),
            Err(SpacyError::InvalidInput(_))
        ));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&empty_dir);
    }
}
