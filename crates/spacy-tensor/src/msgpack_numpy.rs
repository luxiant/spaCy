//! Pure safe Rust wire-compatible codec for `srsly._msgpack_numpy` (`DQ-115`, `O-4`).
//!
//! Serializes and deserializes NumPy arrays using MessagePack binary (`bin`) map keys
//! (`b"nd"`, `b"type"`, `b"kind"`, `b"shape"`, `b"data"`), matching Explosion's `srsly`
//! format byte-for-byte on output while safely accepting legacy missing `b"kind"`,
//! big-endian byte-swapped inputs, and `b"nd": False` 0D scalars on input.

use std::fmt;

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};

use crate::array::{DType, Floats1d, Floats2d, NdArray};

// DD:DQ-115 — Consume O-4 with a zero-new-dependency pure safe Rust msgpack_numpy wire codec.
// DD:O-4 — Implement srsly.msgpack_numpy binary extension encoding and decoding.
// DD:DQ-15 — Reuse workspace serde and rmp-serde strictly isolated behind SpacyError.
// DD:F-1 — Maintain byte-level wire compatibility with Python srsly msgpack_numpy.

const FORMAT_NAME: &str = "msgpack_numpy";

const KEY_ND: &[u8] = b"nd";
const KEY_TYPE: &[u8] = b"type";
const KEY_KIND: &[u8] = b"kind";
const KEY_SHAPE: &[u8] = b"shape";
const KEY_DATA: &[u8] = b"data";

struct BinKey<'a>(&'a [u8]);

impl Serialize for BinKey<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

struct OwnedBytes(Vec<u8>);

impl<'de> Deserialize<'de> for OwnedBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct BytesVisitor;
        impl<'de> Visitor<'de> for BytesVisitor {
            type Value = OwnedBytes;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a MessagePack byte slice")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
                Ok(OwnedBytes(v.to_vec()))
            }

            fn visit_byte_buf<E: de::Error>(
                self,
                v: Vec<u8>,
            ) -> std::result::Result<Self::Value, E> {
                Ok(OwnedBytes(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(OwnedBytes(v.as_bytes().to_vec()))
            }
        }
        deserializer.deserialize_any(BytesVisitor)
    }
}

enum RawTypeField {
    Str(String),
    Structured,
}

impl<'de> Deserialize<'de> for RawTypeField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct TypeFieldVisitor;
        impl<'de> Visitor<'de> for TypeFieldVisitor {
            type Value = RawTypeField;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a NumPy dtype string or structured dtype sequence")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawTypeField::Str(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(RawTypeField::Str(v))
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
                let s = std::str::from_utf8(v)
                    .map_err(|_| de::Error::custom("non-UTF-8 dtype bytes"))?;
                Ok(RawTypeField::Str(s.to_string()))
            }

            fn visit_seq<A: de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<de::IgnoredAny>()?.is_some() {}
                Ok(RawTypeField::Structured)
            }
        }
        deserializer.deserialize_any(TypeFieldVisitor)
    }
}

struct WireNdArrayEnc<'a> {
    dtype_str: &'static str,
    shape: &'a [usize],
    data: Vec<u8>,
}

impl Serialize for WireNdArrayEnc<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(5))?;
        map.serialize_entry(&BinKey(KEY_ND), &true)?;
        map.serialize_entry(&BinKey(KEY_TYPE), self.dtype_str)?;
        map.serialize_entry(&BinKey(KEY_KIND), &BinKey(b""))?;
        map.serialize_entry(&BinKey(KEY_SHAPE), self.shape)?;
        map.serialize_entry(&BinKey(KEY_DATA), &BinKey(&self.data))?;
        map.end()
    }
}

struct WireNdArrayDec {
    nd: bool,
    type_field: RawTypeField,
    kind: Option<Vec<u8>>,
    shape: Option<Vec<i64>>,
    data: Vec<u8>,
}

impl<'de> Deserialize<'de> for WireNdArrayDec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct WireVisitor;

        impl<'de> Visitor<'de> for WireVisitor {
            type Value = WireNdArrayDec;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a srsly msgpack_numpy map")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut nd: Option<bool> = None;
                let mut type_field: Option<RawTypeField> = None;
                let mut kind: Option<Vec<u8>> = None;
                let mut shape: Option<Vec<i64>> = None;
                let mut data: Option<Vec<u8>> = None;

                while let Some(key) = map.next_key::<OwnedBytes>()? {
                    match key.0.as_slice() {
                        KEY_ND => nd = Some(map.next_value()?),
                        KEY_TYPE => type_field = Some(map.next_value()?),
                        KEY_KIND => kind = Some(map.next_value::<OwnedBytes>()?.0),
                        KEY_SHAPE => shape = Some(map.next_value()?),
                        KEY_DATA => data = Some(map.next_value::<OwnedBytes>()?.0),
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                let nd = nd.ok_or_else(|| de::Error::missing_field("b'nd'"))?;
                let type_field = type_field.ok_or_else(|| de::Error::missing_field("b'type'"))?;
                let data = data.ok_or_else(|| de::Error::missing_field("b'data'"))?;
                Ok(WireNdArrayDec {
                    nd,
                    type_field,
                    kind,
                    shape,
                    data,
                })
            }
        }

        deserializer.deserialize_map(WireVisitor)
    }
}

impl WireNdArrayDec {
    fn into_ndarray(self) -> Result<NdArray> {
        if let Some(kind) = &self.kind
            && !kind.is_empty()
        {
            return Err(SpacyError::Tensor(format!(
                "structured or non-plain msgpack_numpy kind {:?} is not supported",
                String::from_utf8_lossy(kind)
            )));
        }

        let dtype_str = match self.type_field {
            RawTypeField::Str(s) => s,
            RawTypeField::Structured => {
                return Err(SpacyError::Tensor(String::from(
                    "structured msgpack_numpy dtype descriptors are not supported",
                )));
            }
        };

        let (dtype, is_big_endian) = DType::parse_numpy_str(&dtype_str)?;

        let shape = if self.nd {
            let raw_shape = self.shape.ok_or_else(|| SpacyError::Serialization {
                format: FORMAT_NAME,
                message: String::from(
                    "msgpack_numpy ndarray payload missing required b'shape' field",
                ),
            })?;
            let mut parsed_shape = Vec::with_capacity(raw_shape.len());
            for dim in raw_shape {
                let u = usize::try_from(dim).map_err(|_| {
                    SpacyError::Tensor(format!(
                        "negative or overflowing dimension {dim} in msgpack_numpy shape"
                    ))
                })?;
                parsed_shape.push(u);
            }
            parsed_shape
        } else {
            // NumPy scalar (`b"nd": False`) maps to a 0-dimensional 1-element NdArray.
            Vec::new()
        };

        NdArray::from_raw_bytes(dtype, is_big_endian, shape, &self.data)
    }
}

/// Serde wrapper embedding an [`NdArray`] inline as a `srsly._msgpack_numpy` map inside
/// larger MessagePack payloads such as Thinc's `Model.to_bytes()` (`DQ-115`, `DQ-128`).
#[derive(Debug, Clone, PartialEq)]
pub struct MsgpackNdArray(pub NdArray);

impl Serialize for MsgpackNdArray {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let enc = WireNdArrayEnc {
            dtype_str: self.0.dtype().as_numpy_le_str(),
            shape: self.0.shape(),
            data: self.0.to_le_bytes().map_err(serde::ser::Error::custom)?,
        };
        enc.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for MsgpackNdArray {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let dec = WireNdArrayDec::deserialize(deserializer)?;
        dec.into_ndarray()
            .map(MsgpackNdArray)
            .map_err(de::Error::custom)
    }
}

/// Serialize a dynamic [`NdArray`] into `srsly._msgpack_numpy` wire bytes.
pub fn dumps_ndarray(array: &NdArray) -> Result<Vec<u8>> {
    let enc = WireNdArrayEnc {
        dtype_str: array.dtype().as_numpy_le_str(),
        shape: array.shape(),
        data: array.to_le_bytes()?,
    };
    rmp_serde::to_vec(&enc).map_err(|err| SpacyError::Serialization {
        format: FORMAT_NAME,
        message: err.to_string(),
    })
}

/// Deserialize `srsly._msgpack_numpy` wire bytes into a dynamic [`NdArray`].
///
/// Accepts legacy payloads without `b"kind"`, big-endian byte-swapped inputs, and
/// `b"nd": False` NumPy scalars (represented as 0D `NdArray` with `shape == []`).
/// Rejects structured arrays (`b"kind": b"V"`), unsupported dtypes, negative shapes,
/// and raw byte length mismatches with explicit errors.
pub fn loads_ndarray(bytes: &[u8]) -> Result<NdArray> {
    let dec: WireNdArrayDec =
        rmp_serde::from_slice(bytes).map_err(|err| SpacyError::Serialization {
            format: FORMAT_NAME,
            message: err.to_string(),
        })?;
    dec.into_ndarray()
}

/// Serialize a [`Floats2d`] matrix into `srsly._msgpack_numpy` wire bytes.
pub fn dumps_floats2d(array: &Floats2d) -> Result<Vec<u8>> {
    let nd = NdArray::from_f32(array.shape().to_vec(), array.as_slice()?.to_vec())?;
    dumps_ndarray(&nd)
}

/// Deserialize `srsly._msgpack_numpy` wire bytes into a validated 2D [`Floats2d`] matrix.
pub fn loads_floats2d(bytes: &[u8]) -> Result<Floats2d> {
    let nd = loads_ndarray(bytes)?;
    Floats2d::try_from(nd)
}

/// Serialize a [`Floats1d`] vector into `srsly._msgpack_numpy` wire bytes.
pub fn dumps_floats1d(array: &Floats1d) -> Result<Vec<u8>> {
    let nd = NdArray::from_f32(array.shape().to_vec(), array.as_slice()?.to_vec())?;
    dumps_ndarray(&nd)
}

/// Deserialize `srsly._msgpack_numpy` wire bytes into a validated 1D [`Floats1d`] vector.
pub fn loads_floats1d(bytes: &[u8]) -> Result<Floats1d> {
    let nd = loads_ndarray(bytes)?;
    Floats1d::try_from(nd)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Offline golden bytes extracted from Python 3.13 + numpy 2.4.4 + msgpack 1.1.0 + srsly/_msgpack_numpy.py.
    const GOLDEN_F32_2D: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 102, 52, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 146, 2, 2, 196, 4, 100, 97, 116, 97, 196,
        16, 0, 0, 128, 63, 0, 0, 32, 192, 0, 0, 80, 64, 0, 0, 0, 0,
    ];
    const GOLDEN_F32_EMPTY_2D: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 102, 52, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 146, 0, 3, 196, 4, 100, 97, 116, 97, 196,
        0,
    ];
    const GOLDEN_F32_0D: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 102, 52, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 144, 196, 4, 100, 97, 116, 97, 196, 4, 0,
        0, 192, 63,
    ];
    const GOLDEN_F32_SCALAR: &[u8] = &[
        131, 196, 2, 110, 100, 194, 196, 4, 116, 121, 112, 101, 163, 60, 102, 52, 196, 4, 100, 97,
        116, 97, 196, 4, 0, 0, 192, 63,
    ];
    const GOLDEN_F32_BE: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 62, 102, 52, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 145, 2, 196, 4, 100, 97, 116, 97, 196, 8,
        63, 128, 0, 0, 192, 32, 0, 0,
    ];
    const GOLDEN_I32_1D: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 105, 52, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 145, 3, 196, 4, 100, 97, 116, 97, 196,
        12, 1, 0, 0, 0, 254, 255, 255, 255, 3, 0, 0, 0,
    ];
    const GOLDEN_U64_1D: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 60, 117, 56, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 145, 2, 196, 4, 100, 97, 116, 97, 196,
        16, 10, 0, 0, 0, 0, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0,
    ];
    const GOLDEN_BOOL_1D: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 163, 124, 98, 49, 196, 4, 107, 105,
        110, 100, 196, 0, 196, 5, 115, 104, 97, 112, 101, 145, 3, 196, 4, 100, 97, 116, 97, 196, 3,
        1, 0, 1,
    ];
    const GOLDEN_STRUCTURED: &[u8] = &[
        133, 196, 2, 110, 100, 195, 196, 4, 116, 121, 112, 101, 146, 146, 161, 97, 163, 60, 105,
        52, 146, 161, 98, 163, 60, 102, 52, 196, 4, 107, 105, 110, 100, 196, 1, 86, 196, 5, 115,
        104, 97, 112, 101, 145, 1, 196, 4, 100, 97, 116, 97, 196, 8, 1, 0, 0, 0, 0, 0, 0, 64,
    ];

    #[test]
    fn encoder_matches_srsly_golden_bytes_byte_for_byte() {
        let arr = Floats2d::from_vec(2, 2, vec![1.0, -2.5, 3.25, 0.0]).unwrap();
        assert_eq!(dumps_floats2d(&arr).unwrap(), GOLDEN_F32_2D);

        let empty = Floats2d::zeros(0, 3).unwrap();
        assert_eq!(dumps_floats2d(&empty).unwrap(), GOLDEN_F32_EMPTY_2D);

        let zero_d = NdArray::from_f32(vec![], vec![1.5]).unwrap();
        assert_eq!(dumps_ndarray(&zero_d).unwrap(), GOLDEN_F32_0D);

        let i32_arr = NdArray::from_i32(vec![3], vec![1, -2, 3]).unwrap();
        assert_eq!(dumps_ndarray(&i32_arr).unwrap(), GOLDEN_I32_1D);

        let u64_arr = NdArray::from_u64(vec![2], vec![10, 20]).unwrap();
        assert_eq!(dumps_ndarray(&u64_arr).unwrap(), GOLDEN_U64_1D);

        let bool_arr = NdArray::from_bool(vec![3], vec![true, false, true]).unwrap();
        assert_eq!(dumps_ndarray(&bool_arr).unwrap(), GOLDEN_BOOL_1D);
    }

    #[test]
    fn decoder_handles_golden_le_be_empty_0d_scalar_and_legacy_missing_kind() {
        let f2 = loads_floats2d(GOLDEN_F32_2D).unwrap();
        assert_eq!(f2.shape(), [2, 2]);
        assert_eq!(f2.as_slice().unwrap(), &[1.0, -2.5, 3.25, 0.0]);

        let empty = loads_floats2d(GOLDEN_F32_EMPTY_2D).unwrap();
        assert_eq!(empty.shape(), [0, 3]);
        assert!(empty.is_empty());

        let zero_d = loads_ndarray(GOLDEN_F32_0D).unwrap();
        assert_eq!(zero_d.shape(), &[] as &[usize]);
        assert_eq!(zero_d.as_f32_slice(), Some(&[1.5][..]));

        let scalar = loads_ndarray(GOLDEN_F32_SCALAR).unwrap();
        assert_eq!(scalar.shape(), &[] as &[usize]);
        assert_eq!(scalar.as_f32_slice(), Some(&[1.5][..]));

        let be = loads_floats1d(GOLDEN_F32_BE).unwrap();
        assert_eq!(be.as_slice().unwrap(), &[1.0, -2.5]);

        let i32_arr = loads_ndarray(GOLDEN_I32_1D).unwrap();
        assert_eq!(i32_arr.as_i32_slice(), Some(&[1, -2, 3][..]));

        let u64_arr = loads_ndarray(GOLDEN_U64_1D).unwrap();
        assert_eq!(u64_arr.as_u64_slice(), Some(&[10, 20][..]));

        let bool_arr = loads_ndarray(GOLDEN_BOOL_1D).unwrap();
        assert_eq!(bool_arr.as_bool_slice(), Some(&[true, false, true][..]));
    }

    #[test]
    fn decoder_rejects_structured_arrays_and_corrupted_payloads() {
        assert!(matches!(
            loads_ndarray(GOLDEN_STRUCTURED),
            Err(SpacyError::Tensor(_))
        ));

        // Truncated raw data bytes must be rejected with explicit Tensor error.
        let mut truncated = GOLDEN_F32_2D.to_vec();
        truncated.pop();
        assert!(loads_floats2d(&truncated).is_err());

        // Dimension mismatch (1D decoded as Floats2d) must be rejected.
        assert!(matches!(
            loads_floats2d(GOLDEN_F32_BE),
            Err(SpacyError::Tensor(_))
        ));
    }
}
