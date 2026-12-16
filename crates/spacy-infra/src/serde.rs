//! Multi-format serialization and file I/O layer replacing `srsly`.
//!
//! Supports JSON, JSONL (streaming), MessagePack, and YAML with transparent
//! `.gz` compression for JSON, JSONL, and MessagePack files. All backend crate
//! error types are isolated behind [`SpacyError::Serialization`].

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::path::Path;

use flate2::Compression;
use flate2::read::{GzDecoder, ZlibDecoder};
use flate2::write::{GzEncoder, ZlibEncoder};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Result, SpacyError};

// DD:DQ-15 — Expose srsly-aligned APIs for JSON, JSONL (streaming), MessagePack, and YAML.
// DD:DQ-16 — Isolate serde_json, rmp_serde, and serde_saphyr backends behind SpacyError.
// DD:rej:pickle-serialization — Intentionally omit Python pickle support.

const FORMAT_JSON: &str = "json";
const FORMAT_JSONL: &str = "jsonl";
const FORMAT_MSGPACK: &str = "msgpack";
const FORMAT_YAML: &str = "yaml";
const FORMAT_ZLIB: &str = "zlib";
const GZIP_EXTENSION: &str = "gz";

fn is_gzip_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(GZIP_EXTENSION))
}

fn ser_err(format: &'static str, err: impl std::fmt::Display) -> SpacyError {
    SpacyError::Serialization {
        format,
        message: err.to_string(),
    }
}

/// Serialize `value` to a JSON string.
pub fn json_dumps<T: Serialize>(value: &T) -> Result<String> {
    serde_json::to_string(value).map_err(|err| ser_err(FORMAT_JSON, err))
}

/// Deserialize a value from a JSON string.
pub fn json_loads<T: DeserializeOwned>(data: &str) -> Result<T> {
    serde_json::from_str(data).map_err(|err| ser_err(FORMAT_JSON, err))
}

/// Serialize `value` to MessagePack bytes using named map fields.
pub fn msgpack_dumps<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    rmp_serde::to_vec_named(value).map_err(|err| ser_err(FORMAT_MSGPACK, err))
}

/// Deserialize a value from MessagePack bytes.
pub fn msgpack_loads<T: DeserializeOwned>(data: &[u8]) -> Result<T> {
    rmp_serde::from_slice(data).map_err(|err| ser_err(FORMAT_MSGPACK, err))
}

/// Serialize `value` to a YAML string.
pub fn yaml_dumps<T: Serialize>(value: &T) -> Result<String> {
    serde_saphyr::to_string(value).map_err(|err| ser_err(FORMAT_YAML, err))
}

/// Deserialize a value from a YAML string.
pub fn yaml_loads<T: DeserializeOwned>(data: &str) -> Result<T> {
    serde_saphyr::from_str(data).map_err(|err| ser_err(FORMAT_YAML, err))
}

/// Read and deserialize a JSON file (transparently decompressing `.gz` files).
// DD:DQ-17 — Transparently decompress .gz files via flate2.
pub fn read_json<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    let file = File::open(path)?;
    if is_gzip_path(path) {
        let reader = BufReader::new(GzDecoder::new(file));
        serde_json::from_reader(reader).map_err(|err| ser_err(FORMAT_JSON, err))
    } else {
        let reader = BufReader::new(file);
        serde_json::from_reader(reader).map_err(|err| ser_err(FORMAT_JSON, err))
    }
}

/// Serialize `value` to a JSON file (transparently compressing `.gz` files).
// DD:DQ-17 — Transparently compress .gz files via flate2.
pub fn write_json<T: Serialize>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let path = path.as_ref();
    let file = File::create(path)?;
    if is_gzip_path(path) {
        let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::default());
        serde_json::to_writer_pretty(&mut encoder, value)
            .map_err(|err| ser_err(FORMAT_JSON, err))?;
        let mut writer = encoder.finish()?;
        writer.flush()?;
    } else {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, value)
            .map_err(|err| ser_err(FORMAT_JSON, err))?;
        writer.flush()?;
    }
    Ok(())
}

/// Streaming line-by-line JSONL reader returning `Result<T>` per non-empty line.
///
/// Blank lines are skipped while preserving physical line numbers in parse errors.
// DD:DQ-15 — Stream JSONL records via BufRead without buffering the entire file in memory.
pub struct JsonlReader<T> {
    reader: Box<dyn BufRead>,
    line_buf: String,
    line_no: usize,
    _marker: PhantomData<T>,
}

impl<T> std::fmt::Debug for JsonlReader<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsonlReader")
            .field("line_no", &self.line_no)
            .finish_non_exhaustive()
    }
}

impl<T: DeserializeOwned> Iterator for JsonlReader<T> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.line_buf.clear();
            match self.reader.read_line(&mut self.line_buf) {
                Ok(0) => return None,
                Ok(_) => {
                    self.line_no += 1;
                    let trimmed = self.line_buf.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let parsed = serde_json::from_str(trimmed).map_err(|err| {
                        ser_err(FORMAT_JSONL, format!("line {}: {err}", self.line_no))
                    });
                    return Some(parsed);
                }
                Err(err) => return Some(Err(SpacyError::Io(err))),
            }
        }
    }
}

/// Open a JSONL file for streaming deserialization (transparently decompressing `.gz` files).
// DD:DQ-17 — Transparently decompress .gz JSONL files via flate2.
pub fn read_jsonl<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<JsonlReader<T>> {
    let path = path.as_ref();
    let file = File::open(path)?;
    let reader: Box<dyn BufRead> = if is_gzip_path(path) {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };
    Ok(JsonlReader {
        reader,
        line_buf: String::new(),
        line_no: 0,
        _marker: PhantomData,
    })
}

/// Write an iterable of values as newline-delimited JSON (transparently compressing `.gz` files).
// DD:DQ-17 — Transparently compress .gz JSONL files via flate2.
pub fn write_jsonl<T: Serialize>(
    path: impl AsRef<Path>,
    lines: impl IntoIterator<Item = T>,
) -> Result<()> {
    let path = path.as_ref();
    let file = File::create(path)?;
    if is_gzip_path(path) {
        let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::default());
        write_jsonl_to_writer(&mut encoder, lines)?;
        let mut writer = encoder.finish()?;
        writer.flush()?;
    } else {
        let mut writer = BufWriter::new(file);
        write_jsonl_to_writer(&mut writer, lines)?;
        writer.flush()?;
    }
    Ok(())
}

fn write_jsonl_to_writer<W: Write, T: Serialize>(
    writer: &mut W,
    lines: impl IntoIterator<Item = T>,
) -> Result<()> {
    for item in lines {
        serde_json::to_writer(&mut *writer, &item).map_err(|err| ser_err(FORMAT_JSONL, err))?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

/// Read and deserialize a MessagePack file (transparently decompressing `.gz` files).
// DD:DQ-17 — Transparently decompress .gz MessagePack files via flate2.
pub fn read_msgpack<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    let file = File::open(path)?;
    if is_gzip_path(path) {
        let reader = BufReader::new(GzDecoder::new(file));
        rmp_serde::from_read(reader).map_err(|err| ser_err(FORMAT_MSGPACK, err))
    } else {
        let reader = BufReader::new(file);
        rmp_serde::from_read(reader).map_err(|err| ser_err(FORMAT_MSGPACK, err))
    }
}

/// Serialize `value` to a MessagePack file (transparently compressing `.gz` files).
// DD:DQ-17 — Transparently compress .gz MessagePack files via flate2.
pub fn write_msgpack<T: Serialize>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let path = path.as_ref();
    let file = File::create(path)?;
    if is_gzip_path(path) {
        let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::default());
        rmp_serde::encode::write_named(&mut encoder, value)
            .map_err(|err| ser_err(FORMAT_MSGPACK, err))?;
        let mut writer = encoder.finish()?;
        writer.flush()?;
    } else {
        let mut writer = BufWriter::new(file);
        rmp_serde::encode::write_named(&mut writer, value)
            .map_err(|err| ser_err(FORMAT_MSGPACK, err))?;
        writer.flush()?;
    }
    Ok(())
}

/// Read and deserialize a YAML file.
pub fn read_yaml<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    serde_saphyr::from_reader(reader).map_err(|err| ser_err(FORMAT_YAML, err))
}

/// Serialize `value` to a YAML file.
pub fn write_yaml<T: Serialize>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_saphyr::to_io_writer(&mut writer, value).map_err(|err| ser_err(FORMAT_YAML, err))?;
    writer.flush()?;
    Ok(())
}

/// Compress raw bytes using zlib (`flate2::Compression::default()`, level 6).
// DD:DQ-55 — Isolate flate2 zlib compression inside spacy_infra::serde for DocBin containers.
pub fn zlib_compress(data: &[u8]) -> Result<Vec<u8>> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(data)
        .map_err(|err| ser_err(FORMAT_ZLIB, err))?;
    encoder.finish().map_err(|err| ser_err(FORMAT_ZLIB, err))
}

/// Decompress zlib-compressed bytes into raw bytes.
// DD:DQ-55 — Isolate flate2 zlib decompression inside spacy_infra::serde for DocBin containers.
pub fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>> {
    let mut decoder = ZlibDecoder::new(data);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|err| ser_err(FORMAT_ZLIB, err))?;
    Ok(out)
}

/// Decompress zlib-compressed bytes while enforcing an upper bound of `max_bytes` output bytes
/// (`DQ-350`).
///
/// Uses `Read::take(max_bytes + 1)` so decompression bombs are stopped immediately without
/// allocating unbounded memory, returning [`SpacyError::Serialization`] on limit exceedance.
// DD:DQ-350 — Provide bounded zlib_decompress_with_limit using Read::take(max_bytes + 1).
pub fn zlib_decompress_with_limit(data: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let limit = (max_bytes as u64).saturating_add(1);
    let mut limited = ZlibDecoder::new(data).take(limit);
    let mut out = Vec::new();
    limited
        .read_to_end(&mut out)
        .map_err(|err| ser_err(FORMAT_ZLIB, err))?;
    if out.len() > max_bytes {
        return Err(ser_err(
            FORMAT_ZLIB,
            format!("decompressed zlib payload exceeds maximum limit of {max_bytes} bytes"),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde::Deserialize;

    static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(name: &str) -> Self {
            let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "spacy_infra_serde_{name}_{}_{id}",
                std::process::id()
            ));
            if path.exists() {
                fs::remove_dir_all(&path).unwrap();
            }
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn child(&self, filename: &str) -> PathBuf {
            self.path.join(filename)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            if self.path.exists() {
                let _ = fs::remove_dir_all(&self.path);
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct SampleRecord {
        id: u64,
        label: String,
        tags: Vec<String>,
        attrs: BTreeMap<String, i64>,
    }

    fn sample_record() -> SampleRecord {
        let mut attrs = BTreeMap::new();
        attrs.insert(String::from("alpha"), 1);
        attrs.insert(String::from("beta"), -42);
        attrs.insert(String::from("gamma"), 999);
        SampleRecord {
            id: 7,
            label: String::from("안녕하세요"),
            tags: vec![String::from("NOUN"), String::from("VERB")],
            attrs,
        }
    }

    #[test]
    fn memory_roundtrip_json_msgpack_yaml() {
        let record = sample_record();

        let json_str = json_dumps(&record).unwrap();
        let from_json: SampleRecord = json_loads(&json_str).unwrap();
        assert_eq!(from_json, record);

        let msgpack_bytes = msgpack_dumps(&record).unwrap();
        let from_msgpack: SampleRecord = msgpack_loads(&msgpack_bytes).unwrap();
        assert_eq!(from_msgpack, record);

        let yaml_str = yaml_dumps(&record).unwrap();
        let from_yaml: SampleRecord = yaml_loads(&yaml_str).unwrap();
        assert_eq!(from_yaml, record);
    }

    #[test]
    fn deterministic_btreemap_serialization() {
        let mut map_a = BTreeMap::new();
        map_a.insert("z", 3);
        map_a.insert("a", 1);
        map_a.insert("m", 2);

        let mut map_b = BTreeMap::new();
        map_b.insert("a", 1);
        map_b.insert("m", 2);
        map_b.insert("z", 3);

        assert_eq!(json_dumps(&map_a).unwrap(), json_dumps(&map_b).unwrap());
        assert_eq!(
            msgpack_dumps(&map_a).unwrap(),
            msgpack_dumps(&map_b).unwrap()
        );
        assert_eq!(yaml_dumps(&map_a).unwrap(), yaml_dumps(&map_b).unwrap());
    }

    #[test]
    fn file_roundtrip_plain_and_gzip() {
        let dir = TempDirGuard::new("files");
        let record = sample_record();

        let json_path = dir.child("record.json");
        write_json(&json_path, &record).unwrap();
        assert_eq!(read_json::<SampleRecord>(&json_path).unwrap(), record);

        let json_gz_path = dir.child("record.json.gz");
        write_json(&json_gz_path, &record).unwrap();
        let raw_gz = fs::read(&json_gz_path).unwrap();
        assert_eq!(&raw_gz[..2], &[0x1f, 0x8b], "expected gzip magic bytes");
        assert_eq!(read_json::<SampleRecord>(&json_gz_path).unwrap(), record);

        let msgpack_path = dir.child("record.msgpack");
        write_msgpack(&msgpack_path, &record).unwrap();
        assert_eq!(read_msgpack::<SampleRecord>(&msgpack_path).unwrap(), record);

        let msgpack_gz_path = dir.child("record.msgpack.gz");
        write_msgpack(&msgpack_gz_path, &record).unwrap();
        let raw_mp_gz = fs::read(&msgpack_gz_path).unwrap();
        assert_eq!(&raw_mp_gz[..2], &[0x1f, 0x8b], "expected gzip magic bytes");
        assert_eq!(
            read_msgpack::<SampleRecord>(&msgpack_gz_path).unwrap(),
            record
        );

        let yaml_path = dir.child("record.yaml");
        write_yaml(&yaml_path, &record).unwrap();
        assert_eq!(read_yaml::<SampleRecord>(&yaml_path).unwrap(), record);
    }

    #[test]
    fn jsonl_streaming_plain_and_gzip_and_error_propagation() {
        let dir = TempDirGuard::new("jsonl");
        let r1 = sample_record();
        let mut r2 = sample_record();
        r2.id = 8;
        r2.label = String::from("🦀Rust🚀");
        let items = vec![r1.clone(), r2.clone()];

        let plain_path = dir.child("items.jsonl");
        write_jsonl(&plain_path, items.clone()).unwrap();
        let read_plain: Vec<SampleRecord> = read_jsonl::<SampleRecord>(&plain_path)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(read_plain, items);

        let gz_path = dir.child("items.jsonl.gz");
        write_jsonl(&gz_path, items.clone()).unwrap();
        let raw_gz = fs::read(&gz_path).unwrap();
        assert_eq!(&raw_gz[..2], &[0x1f, 0x8b], "expected gzip magic bytes");
        let read_gz: Vec<SampleRecord> = read_jsonl::<SampleRecord>(&gz_path)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(read_gz, items);

        // Blank lines are skipped while broken JSON lines propagate a Serialization error with line number.
        let mixed_path = dir.child("mixed.jsonl");
        let line1 = json_dumps(&r1).unwrap();
        let line4 = json_dumps(&r2).unwrap();
        fs::write(
            &mixed_path,
            format!("{line1}\n\n   \n{{broken json\n{line4}\n"),
        )
        .unwrap();

        let mut reader = read_jsonl::<SampleRecord>(&mixed_path).unwrap();
        assert_eq!(reader.next().unwrap().unwrap(), r1);
        let err = reader.next().unwrap().unwrap_err();
        match err {
            SpacyError::Serialization { format, message } => {
                assert_eq!(format, "jsonl");
                assert!(
                    message.contains("line 4"),
                    "expected line number in error message, got: {message}"
                );
            }
            other => panic!("expected Serialization error, got {other:?}"),
        }
        assert_eq!(reader.next().unwrap().unwrap(), r2);
        assert!(reader.next().is_none());
    }

    #[test]
    fn malformed_inputs_return_serialization_errors() {
        assert!(matches!(
            json_loads::<SampleRecord>("{not valid json"),
            Err(SpacyError::Serialization { format: "json", .. })
        ));
        assert!(matches!(
            msgpack_loads::<SampleRecord>(&[0xc1]),
            Err(SpacyError::Serialization {
                format: "msgpack",
                ..
            })
        ));
        assert!(matches!(
            yaml_loads::<SampleRecord>("id: [unterminated"),
            Err(SpacyError::Serialization { format: "yaml", .. })
        ));
    }

    #[test]
    fn zlib_compress_and_decompress_roundtrip_and_corrupt_input() {
        // Empty payload
        let empty_compressed = zlib_compress(b"").unwrap();
        assert!(!empty_compressed.is_empty());
        assert_eq!(zlib_decompress(&empty_compressed).unwrap(), b"");

        // ASCII & UTF-8 payloads
        let ascii = b"The quick brown fox jumps over the lazy dog.";
        let ascii_c = zlib_compress(ascii).unwrap();
        assert_eq!(zlib_decompress(&ascii_c).unwrap(), ascii);

        let utf8 = "spaCy 한국어 테스트 🦀🚀".as_bytes();
        let utf8_c = zlib_compress(utf8).unwrap();
        assert_eq!(zlib_decompress(&utf8_c).unwrap(), utf8);

        // Large repetitive payload compresses significantly
        let repeated = "spacy-core-docbin-payload-".repeat(2048);
        let repeated_c = zlib_compress(repeated.as_bytes()).unwrap();
        assert!(repeated_c.len() < repeated.len() / 10);
        assert_eq!(zlib_decompress(&repeated_c).unwrap(), repeated.as_bytes());

        // Deterministic compression output
        assert_eq!(zlib_compress(utf8).unwrap(), utf8_c);

        // Corrupt zlib stream returns SpacyError::Serialization { format: "zlib", .. }
        assert!(matches!(
            zlib_decompress(b"not-a-valid-zlib-stream"),
            Err(SpacyError::Serialization { format: "zlib", .. })
        ));
        assert!(matches!(
            zlib_decompress(&[0x78, 0x9c, 0xff, 0xff]),
            Err(SpacyError::Serialization { format: "zlib", .. })
        ));
    }

    #[test]
    fn zlib_decompress_with_limit_rejects_decompression_bomb() {
        let bomb_plain = vec![0u8; 64 * 1024];
        let bomb_compressed = zlib_compress(&bomb_plain).unwrap();
        assert!(bomb_compressed.len() < 512);

        // Exact limit passes.
        assert_eq!(
            zlib_decompress_with_limit(&bomb_compressed, bomb_plain.len()).unwrap(),
            bomb_plain
        );

        // Smaller limit rejects cleanly with Serialization { format: "zlib", .. }.
        assert!(matches!(
            zlib_decompress_with_limit(&bomb_compressed, 1024),
            Err(SpacyError::Serialization { format: "zlib", .. })
        ));
        assert!(matches!(
            zlib_decompress_with_limit(&bomb_compressed, bomb_plain.len() - 1),
            Err(SpacyError::Serialization { format: "zlib", .. })
        ));
    }
}
