//! File and few-shot example readers (`spacy.FileReader.v1`, `spacy.FewShotReader.v1`) backed by
//! `spacy_infra::serde` without silent fallbacks (`DQ-322`).

use std::fs;
use std::path::Path;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{read_json, read_jsonl, read_yaml};

use crate::error::invalid_input_err;
use crate::ty::FewShotExample;

// DD:DQ-322 — Implement FileReader.v1 and FewShotReader.v1 consuming spacy_infra::serde with strict error propagation.

fn validate_path(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() || path.to_string_lossy().trim().is_empty() {
        return Err(invalid_input_err("file path must not be empty"));
    }
    if !path.exists() {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("file not found: '{}'", path.display()),
        )));
    }
    if path.is_dir() {
        return Err(invalid_input_err(format!(
            "expected file path, got directory '{}'",
            path.display()
        )));
    }
    Ok(())
}

/// Read a UTF-8 text file from `path` (`spacy.FileReader.v1`).
///
/// Rejects empty paths, missing files ([`SpacyError::Io`]), and invalid UTF-8 bytes
/// ([`SpacyError::InvalidInput`]).
pub fn read_file(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    validate_path(path)?;
    let bytes = fs::read(path)?;
    String::from_utf8(bytes).map_err(|err| {
        invalid_input_err(format!(
            "file '{}' does not contain valid UTF-8: {err}",
            path.display()
        ))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FewShotFormat {
    Json,
    Jsonl,
    Yaml,
}

fn detect_fewshot_format(path: &Path) -> Result<FewShotFormat> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| {
            invalid_input_err(format!(
                "cannot determine file extension for '{}'",
                path.display()
            ))
        })?;

    if file_name.ends_with(".json") || file_name.ends_with(".json.gz") {
        Ok(FewShotFormat::Json)
    } else if file_name.ends_with(".jsonl") || file_name.ends_with(".jsonl.gz") {
        Ok(FewShotFormat::Jsonl)
    } else if file_name.ends_with(".yml") || file_name.ends_with(".yaml") {
        Ok(FewShotFormat::Yaml)
    } else if file_name.ends_with(".yml.gz") || file_name.ends_with(".yaml.gz") {
        Err(invalid_input_err(format!(
            "gzip-compressed YAML ('{}') is not supported; use plain .yml/.yaml or .json.gz/.jsonl.gz",
            path.display()
        )))
    } else {
        Err(invalid_input_err(format!(
            "unsupported few-shot examples file format for '{}'; expected .json, .json.gz, .jsonl, .jsonl.gz, .yml, or .yaml",
            path.display()
        )))
    }
}

fn ext_array_to_examples(value: ExtValue, path: &Path) -> Result<Vec<FewShotExample>> {
    match value {
        ExtValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.into_iter().enumerate() {
                match item {
                    ExtValue::Map(fields) => out.push(FewShotExample::from_fields(fields)),
                    other => {
                        return Err(invalid_input_err(format!(
                            "few-shot example #{idx} in '{}' must be an object/map, got {other:?}",
                            path.display()
                        )));
                    }
                }
            }
            Ok(out)
        }
        other => Err(invalid_input_err(format!(
            "few-shot examples file '{}' must contain a list of map objects, got {other:?}",
            path.display()
        ))),
    }
}

/// Read few-shot examples from a `.json`, `.json.gz`, `.jsonl`, `.jsonl.gz`, `.yml`, or `.yaml`
/// file (`spacy.FewShotReader.v1`).
///
/// Rejects missing files, unsupported extensions, corrupted payloads, and non-list-of-map schemas.
pub fn read_fewshot_examples(path: impl AsRef<Path>) -> Result<Vec<FewShotExample>> {
    let path = path.as_ref();
    validate_path(path)?;
    let format = detect_fewshot_format(path)?;

    match format {
        FewShotFormat::Json => {
            let value: ExtValue = read_json(path)?;
            ext_array_to_examples(value, path)
        }
        FewShotFormat::Jsonl => {
            let reader = read_jsonl::<ExtValue>(path)?;
            let mut out = Vec::new();
            for (idx, item_res) in reader.enumerate() {
                let item = item_res?;
                match item {
                    ExtValue::Map(fields) => out.push(FewShotExample::from_fields(fields)),
                    other => {
                        return Err(invalid_input_err(format!(
                            "JSONL few-shot example #{idx} in '{}' must be a JSON object, got {other:?}",
                            path.display()
                        )));
                    }
                }
            }
            Ok(out)
        }
        FewShotFormat::Yaml => {
            let value: ExtValue = read_yaml(path)?;
            ext_array_to_examples(value, path)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_infra::serde::{write_json, write_jsonl};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("spacy_llm_readers_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn file_reader_loads_utf8_and_rejects_errors() {
        assert!(read_file("").is_err());
        let p = temp_path("tpl.jinja");
        fs::write(&p, "Hello {{ text }}").unwrap();
        assert_eq!(read_file(&p).unwrap(), "Hello {{ text }}");

        let bad = temp_path("bad.bin");
        fs::write(&bad, [0xff, 0xfe, 0xfd]).unwrap();
        assert!(matches!(
            read_file(&bad).unwrap_err(),
            SpacyError::InvalidInput(_)
        ));
    }

    #[test]
    fn fewshot_reader_supports_json_jsonl_yaml_and_gz() {
        let mut ex = std::collections::BTreeMap::new();
        ex.insert(String::from("text"), ExtValue::String(String::from("hi")));
        ex.insert(String::from("reply"), ExtValue::String(String::from("ok")));
        let arr = ExtValue::Array(vec![ExtValue::Map(ex.clone())]);

        let json_p = temp_path("eg.json");
        write_json(&json_p, &arr).unwrap();
        assert_eq!(read_fewshot_examples(&json_p).unwrap().len(), 1);

        let json_gz = temp_path("eg.json.gz");
        write_json(&json_gz, &arr).unwrap();
        assert_eq!(read_fewshot_examples(&json_gz).unwrap().len(), 1);

        let jsonl_gz = temp_path("eg.jsonl.gz");
        write_jsonl(&jsonl_gz, &[ExtValue::Map(ex)]).unwrap();
        assert_eq!(read_fewshot_examples(&jsonl_gz).unwrap().len(), 1);

        let yaml_p = temp_path("eg.yaml");
        fs::write(&yaml_p, "- text: hi\n  reply: ok\n").unwrap();
        let yaml_eg = read_fewshot_examples(&yaml_p).unwrap();
        assert_eq!(yaml_eg.len(), 1);
        assert_eq!(
            yaml_eg[0].get("reply"),
            Some(&ExtValue::String(String::from("ok")))
        );

        let unsupported = temp_path("eg.txt");
        fs::write(&unsupported, "hello").unwrap();
        assert!(read_fewshot_examples(&unsupported).is_err());
    }
}
