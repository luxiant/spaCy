//! Pure safe Rust NumPy `.npy` v1.0/v2.0 codec for 2D `f32` C-contiguous matrices.
//!
//! Enables direct on-disk compatibility with Python spaCy's `vocab/vectors` binary file
//! written by `numpy.save(..., allow_pickle=False)` without introducing external dependencies.

use std::fs;
use std::path::Path;

use spacy_infra::error::{Result, SpacyError};

use crate::array::Floats2d;

// DD:DQ-115 — Provide pure safe Rust NumPy binary serialization without additional dependencies.
// DD:F-1 — Maintain byte-level compatibility with Python spaCy on-disk `.npy` vector tables.

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const NPY_HEADER_ALIGN: usize = 64;

/// Serialize a 2D [`Floats2d`] matrix to NumPy `.npy` v1.0 (or v2.0 if header exceeds `u16::MAX`)
/// little-endian C-contiguous bytes.
pub fn write_floats2d_npy(array: &Floats2d) -> Result<Vec<u8>> {
    let [nrows, ncols] = array.shape();
    let base_dict =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({nrows}, {ncols}), }}");
    let raw_header = base_dict.as_bytes();

    let (major, minor, prefix_len) = if raw_header.len() + 1 + 10 <= usize::from(u16::MAX) + 10 {
        (1u8, 0u8, 10usize)
    } else {
        (2u8, 0u8, 12usize)
    };

    let unaligned_total = prefix_len + raw_header.len() + 1;
    let rem = unaligned_total % NPY_HEADER_ALIGN;
    let padding = if rem == 0 { 0 } else { NPY_HEADER_ALIGN - rem };
    let header_len = raw_header.len() + padding + 1;

    let payload_bytes = array.size().checked_mul(4).ok_or_else(|| {
        SpacyError::Tensor(String::from(".npy payload byte size overflows usize"))
    })?;
    let mut out = Vec::with_capacity(prefix_len + header_len + payload_bytes);

    out.extend_from_slice(NPY_MAGIC);
    out.push(major);
    out.push(minor);
    if major == 1 {
        let len_u16 = u16::try_from(header_len).map_err(|_| {
            SpacyError::Tensor(String::from(".npy v1.0 header length overflows u16"))
        })?;
        out.extend_from_slice(&len_u16.to_le_bytes());
    } else {
        let len_u32 = u32::try_from(header_len).map_err(|_| {
            SpacyError::Tensor(String::from(".npy v2.0 header length overflows u32"))
        })?;
        out.extend_from_slice(&len_u32.to_le_bytes());
    }

    out.extend_from_slice(raw_header);
    out.resize(out.len() + padding, b' ');
    out.push(b'\n');

    for &val in array.as_slice()? {
        out.extend_from_slice(&val.to_le_bytes());
    }
    Ok(out)
}

/// Deserialize NumPy `.npy` v1.0/v2.0 bytes into a 2D [`Floats2d`] matrix.
///
/// Supports little-endian (`<f4`, `=f4`, `f4`) and big-endian (`>f4`, byte-swapped)
/// C-contiguous 2D float32 arrays. Rejects malformed headers, unsupported versions,
/// Fortran-ordered arrays, non-2D shapes, unsupported dtypes, and length mismatches.
pub fn read_floats2d_npy(bytes: &[u8]) -> Result<Floats2d> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(SpacyError::Serialization {
            format: "npy",
            message: String::from("invalid or truncated .npy magic header"),
        });
    }

    let major = bytes[6];
    let minor = bytes[7];
    let (header_len, header_start) = match (major, minor) {
        (1, 0) => (
            usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
            10usize,
        ),
        (2, 0) => {
            if bytes.len() < 12 {
                return Err(SpacyError::Serialization {
                    format: "npy",
                    message: String::from("truncated .npy v2.0 header length"),
                });
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12usize)
        }
        _ => {
            return Err(SpacyError::Serialization {
                format: "npy",
                message: format!("unsupported .npy format version {major}.{minor}"),
            });
        }
    };

    let data_start =
        header_start
            .checked_add(header_len)
            .ok_or_else(|| SpacyError::Serialization {
                format: "npy",
                message: String::from(".npy header length overflow"),
            })?;
    if data_start > bytes.len() {
        return Err(SpacyError::Serialization {
            format: "npy",
            message: String::from(".npy header extends past end of buffer"),
        });
    }

    let header_str = std::str::from_utf8(&bytes[header_start..data_start]).map_err(|err| {
        SpacyError::Serialization {
            format: "npy",
            message: format!("non-UTF-8 .npy header: {err}"),
        }
    })?;

    let (descr, fortran_order, shape) = parse_npy_header(header_str)?;
    if fortran_order {
        return Err(SpacyError::Tensor(String::from(
            "Fortran-ordered .npy arrays are not supported (expected C-contiguous)",
        )));
    }
    let is_big_endian = match descr.as_str() {
        "<f4" | "=f4" | "f4" => false,
        ">f4" => true,
        other => {
            return Err(SpacyError::Tensor(format!(
                "unsupported .npy dtype '{other}' (expected float32 '<f4' or '>f4')"
            )));
        }
    };
    if shape.len() != 2 {
        return Err(SpacyError::Tensor(format!(
            "expected 2D .npy matrix, got shape {shape:?}"
        )));
    }

    let nrows = shape[0];
    let ncols = shape[1];
    let elem_count = nrows.checked_mul(ncols).ok_or_else(|| {
        SpacyError::Tensor(format!(".npy shape ({nrows}, {ncols}) overflows usize"))
    })?;
    let expected_bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| SpacyError::Tensor(String::from(".npy byte count overflows usize")))?;
    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(SpacyError::Tensor(format!(
            ".npy payload length mismatch for shape ({nrows}, {ncols}): expected {expected_bytes} bytes, got {}",
            payload.len()
        )));
    }

    let mut data = Vec::with_capacity(elem_count);
    for chunk in payload.chunks_exact(4) {
        let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
        data.push(if is_big_endian {
            f32::from_be_bytes(arr)
        } else {
            f32::from_le_bytes(arr)
        });
    }
    Floats2d::from_vec(nrows, ncols, data)
}

/// Write a 2D [`Floats2d`] matrix to a `.npy` file at `path`.
pub fn write_floats2d_npy_file(path: impl AsRef<Path>, array: &Floats2d) -> Result<()> {
    let bytes = write_floats2d_npy(array)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Read a 2D [`Floats2d`] matrix from a `.npy` file at `path`.
pub fn read_floats2d_npy_file(path: impl AsRef<Path>) -> Result<Floats2d> {
    let bytes = fs::read(path)?;
    read_floats2d_npy(&bytes)
}

fn parse_npy_header(header: &str) -> Result<(String, bool, Vec<usize>)> {
    let trimmed = header.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| SpacyError::Serialization {
            format: "npy",
            message: String::from("malformed .npy header dictionary"),
        })?;

    let mut descr: Option<String> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<Vec<usize>> = None;

    let mut rest = inner.trim();
    while !rest.is_empty() {
        let (key, after_key) = parse_py_string(rest)?;
        let after_colon =
            after_key
                .trim_start()
                .strip_prefix(':')
                .ok_or_else(|| SpacyError::Serialization {
                    format: "npy",
                    message: format!("missing ':' after key '{key}' in .npy header"),
                })?;
        let val_start = after_colon.trim_start();
        let after_val = match key.as_str() {
            "descr" => {
                let (s, rem) = parse_py_string(val_start)?;
                descr = Some(s);
                rem
            }
            "fortran_order" => {
                if let Some(rem) = val_start.strip_prefix("False") {
                    fortran_order = Some(false);
                    rem
                } else if let Some(rem) = val_start.strip_prefix("True") {
                    fortran_order = Some(true);
                    rem
                } else {
                    return Err(SpacyError::Serialization {
                        format: "npy",
                        message: String::from("invalid boolean for 'fortran_order' in .npy header"),
                    });
                }
            }
            "shape" => {
                let (dims, rem) = parse_py_tuple_usize(val_start)?;
                shape = Some(dims);
                rem
            }
            other => {
                return Err(SpacyError::Serialization {
                    format: "npy",
                    message: format!("unexpected key '{other}' in .npy header"),
                });
            }
        };

        let rem_trimmed = after_val.trim_start();
        if let Some(after_comma) = rem_trimmed.strip_prefix(',') {
            rest = after_comma.trim_start();
        } else {
            rest = rem_trimmed;
        }
    }

    let descr = descr.ok_or_else(|| SpacyError::Serialization {
        format: "npy",
        message: String::from(".npy header missing 'descr'"),
    })?;
    let fortran_order = fortran_order.ok_or_else(|| SpacyError::Serialization {
        format: "npy",
        message: String::from(".npy header missing 'fortran_order'"),
    })?;
    let shape = shape.ok_or_else(|| SpacyError::Serialization {
        format: "npy",
        message: String::from(".npy header missing 'shape'"),
    })?;

    Ok((descr, fortran_order, shape))
}

fn parse_py_string(input: &str) -> Result<(String, &str)> {
    let mut chars = input.char_indices();
    let Some((_, quote)) = chars.next() else {
        return Err(SpacyError::Serialization {
            format: "npy",
            message: String::from("unexpected end of .npy header while reading string"),
        });
    };
    if quote != '\'' && quote != '"' {
        return Err(SpacyError::Serialization {
            format: "npy",
            message: format!("expected quoted string in .npy header, found '{quote}'"),
        });
    }
    for (idx, ch) in chars {
        if ch == quote {
            return Ok((input[1..idx].to_string(), &input[idx + 1..]));
        }
    }
    Err(SpacyError::Serialization {
        format: "npy",
        message: String::from("unterminated string literal in .npy header"),
    })
}

fn parse_py_tuple_usize(input: &str) -> Result<(Vec<usize>, &str)> {
    let after_open = input
        .strip_prefix('(')
        .ok_or_else(|| SpacyError::Serialization {
            format: "npy",
            message: String::from("expected '(' for .npy 'shape' tuple"),
        })?;
    let close_idx = after_open
        .find(')')
        .ok_or_else(|| SpacyError::Serialization {
            format: "npy",
            message: String::from("unterminated ')' for .npy 'shape' tuple"),
        })?;
    let inside = after_open[..close_idx].trim();
    let rem = &after_open[close_idx + 1..];

    if inside.is_empty() {
        return Ok((Vec::new(), rem));
    }

    let mut dims = Vec::new();
    for part in inside.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let dim = p.parse::<usize>().map_err(|_| SpacyError::Serialization {
            format: "npy",
            message: format!("invalid dimension '{p}' in .npy shape tuple"),
        })?;
        dims.push(dim);
    }
    Ok((dims, rem))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Offline golden `.npy` bytes extracted from Python 3.13 + numpy 2.4.4 (`np.save(..., allow_pickle=False)`).
    const GOLDEN_NPY_F32_2D: &[u8] = &[
        147, 78, 85, 77, 80, 89, 1, 0, 118, 0, 123, 39, 100, 101, 115, 99, 114, 39, 58, 32, 39, 60,
        102, 52, 39, 44, 32, 39, 102, 111, 114, 116, 114, 97, 110, 95, 111, 114, 100, 101, 114, 39,
        58, 32, 70, 97, 108, 115, 101, 44, 32, 39, 115, 104, 97, 112, 101, 39, 58, 32, 40, 50, 44,
        32, 51, 41, 44, 32, 125, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 10, 0, 0, 128,
        63, 0, 0, 32, 192, 0, 0, 0, 63, 0, 0, 80, 64, 0, 0, 0, 0, 0, 0, 128, 191,
    ];
    const GOLDEN_NPY_EMPTY_2D: &[u8] = &[
        147, 78, 85, 77, 80, 89, 1, 0, 118, 0, 123, 39, 100, 101, 115, 99, 114, 39, 58, 32, 39, 60,
        102, 52, 39, 44, 32, 39, 102, 111, 114, 116, 114, 97, 110, 95, 111, 114, 100, 101, 114, 39,
        58, 32, 70, 97, 108, 115, 101, 44, 32, 39, 115, 104, 97, 112, 101, 39, 58, 32, 40, 48, 44,
        32, 52, 41, 44, 32, 125, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 10,
    ];
    const GOLDEN_NPY_BE_2D: &[u8] = &[
        147, 78, 85, 77, 80, 89, 1, 0, 118, 0, 123, 39, 100, 101, 115, 99, 114, 39, 58, 32, 39, 62,
        102, 52, 39, 44, 32, 39, 102, 111, 114, 116, 114, 97, 110, 95, 111, 114, 100, 101, 114, 39,
        58, 32, 70, 97, 108, 115, 101, 44, 32, 39, 115, 104, 97, 112, 101, 39, 58, 32, 40, 50, 44,
        32, 50, 41, 44, 32, 125, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 10, 63, 128, 0,
        0, 192, 32, 0, 0, 64, 80, 0, 0, 0, 0, 0, 0,
    ];
    const GOLDEN_NPY_FORTRAN_2D: &[u8] = &[
        147, 78, 85, 77, 80, 89, 1, 0, 118, 0, 123, 39, 100, 101, 115, 99, 114, 39, 58, 32, 39, 60,
        102, 52, 39, 44, 32, 39, 102, 111, 114, 116, 114, 97, 110, 95, 111, 114, 100, 101, 114, 39,
        58, 32, 84, 114, 117, 101, 44, 32, 39, 115, 104, 97, 112, 101, 39, 58, 32, 40, 50, 44, 32,
        50, 41, 44, 32, 125, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 10, 0, 0, 128,
        63, 0, 0, 64, 64, 0, 0, 0, 64, 0, 0, 128, 64,
    ];

    #[test]
    fn npy_writer_matches_numpy_save_byte_for_byte() {
        let arr = Floats2d::from_vec(2, 3, vec![1.0, -2.5, 0.5, 3.25, 0.0, -1.0]).unwrap();
        assert_eq!(write_floats2d_npy(&arr).unwrap(), GOLDEN_NPY_F32_2D);

        let empty = Floats2d::zeros(0, 4).unwrap();
        assert_eq!(write_floats2d_npy(&empty).unwrap(), GOLDEN_NPY_EMPTY_2D);
    }

    #[test]
    fn npy_reader_handles_le_empty_be_and_rejects_invalid_inputs() {
        let a = read_floats2d_npy(GOLDEN_NPY_F32_2D).unwrap();
        assert_eq!(a.shape(), [2, 3]);
        assert_eq!(a.as_slice().unwrap(), &[1.0, -2.5, 0.5, 3.25, 0.0, -1.0]);

        let e = read_floats2d_npy(GOLDEN_NPY_EMPTY_2D).unwrap();
        assert_eq!(e.shape(), [0, 4]);

        let be = read_floats2d_npy(GOLDEN_NPY_BE_2D).unwrap();
        assert_eq!(be.shape(), [2, 2]);
        assert_eq!(be.as_slice().unwrap(), &[1.0, -2.5, 3.25, 0.0]);

        // Reject Fortran order, corrupt magic, unsupported version, truncated payload.
        assert!(matches!(
            read_floats2d_npy(GOLDEN_NPY_FORTRAN_2D),
            Err(SpacyError::Tensor(_))
        ));
        assert!(read_floats2d_npy(b"not_npy").is_err());

        let mut bad_ver = GOLDEN_NPY_EMPTY_2D.to_vec();
        bad_ver[6] = 3;
        assert!(read_floats2d_npy(&bad_ver).is_err());

        let mut truncated = GOLDEN_NPY_F32_2D.to_vec();
        truncated.pop();
        assert!(read_floats2d_npy(&truncated).is_err());
    }
}
