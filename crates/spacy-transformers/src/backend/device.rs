//! Neutral compute device descriptor and opaque `candle` tensor wrapper (`DQ-284`, `DQ-285`).

use std::fmt;

use spacy_infra::error::{Result, SpacyError};

use crate::error::map_candle_err;

// DD:DQ-284 — Isolate candle_core::Device and candle_core::Tensor behind crate-owned opaque types.
// DD:DQ-285 — Expose neutral TrfDevice and finite-checked TrfTensor for backend operations.

/// Neutral compute device identifier for transformer execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum TrfDevice {
    /// Host CPU execution (always available in `default = []`).
    #[default]
    Cpu,
    /// NVIDIA CUDA device identified by zero-based ordinal (requires `candle-cuda`).
    #[cfg(feature = "candle-cuda")]
    Cuda(usize),
    /// Apple Metal device identified by zero-based ordinal (requires `candle-metal`).
    #[cfg(feature = "candle-metal")]
    Metal(usize),
}

impl TrfDevice {
    /// Return the default host CPU device.
    #[must_use]
    pub const fn cpu() -> Self {
        Self::Cpu
    }

    /// Convert this neutral device into a crate-internal `candle_core::Device`.
    pub(crate) fn to_candle(self) -> Result<candle_core::Device> {
        match self {
            Self::Cpu => Ok(candle_core::Device::Cpu),
            #[cfg(feature = "candle-cuda")]
            Self::Cuda(ordinal) => candle_core::Device::new_cuda(ordinal)
                .map_err(|err| map_candle_err("initialize CUDA device", err)),
            #[cfg(feature = "candle-metal")]
            Self::Metal(ordinal) => candle_core::Device::new_metal(ordinal)
                .map_err(|err| map_candle_err("initialize Metal device", err)),
        }
    }

    /// Reconstruct a neutral [`TrfDevice`] from a crate-internal `candle_core::Device`.
    pub(crate) fn from_candle(device: &candle_core::Device) -> Self {
        match device {
            candle_core::Device::Cpu => Self::Cpu,
            #[cfg(feature = "candle-cuda")]
            candle_core::Device::Cuda(cuda_dev) => Self::Cuda(cuda_dev.ordinal()),
            #[cfg(not(feature = "candle-cuda"))]
            candle_core::Device::Cuda(_) => Self::Cpu,
            #[cfg(feature = "candle-metal")]
            candle_core::Device::Metal(metal_dev) => Self::Metal(metal_dev.ordinal()),
            #[cfg(not(feature = "candle-metal"))]
            candle_core::Device::Metal(_) => Self::Cpu,
        }
    }
}

impl fmt::Display for TrfDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            #[cfg(feature = "candle-cuda")]
            Self::Cuda(id) => write!(f, "cuda:{id}"),
            #[cfg(feature = "candle-metal")]
            Self::Metal(id) => write!(f, "metal:{id}"),
        }
    }
}

/// Supported scalar dtypes for [`TrfTensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TrfDType {
    /// 32-bit IEEE 754 floating-point.
    F32,
    /// 64-bit IEEE 754 floating-point.
    F64,
    /// 64-bit signed integer.
    I64,
    /// 32-bit unsigned integer.
    U32,
    /// 8-bit unsigned integer.
    U8,
}

impl TrfDType {
    pub(crate) fn from_candle(dt: candle_core::DType) -> Result<Self> {
        match dt {
            candle_core::DType::F32 => Ok(Self::F32),
            candle_core::DType::F64 => Ok(Self::F64),
            candle_core::DType::I64 => Ok(Self::I64),
            candle_core::DType::U32 => Ok(Self::U32),
            candle_core::DType::U8 => Ok(Self::U8),
            other => Err(SpacyError::Tensor(format!(
                "unsupported candle dtype {other:?} in spacy-transformers"
            ))),
        }
    }

    pub(crate) fn to_safetensors(self) -> safetensors::Dtype {
        match self {
            Self::F32 => safetensors::Dtype::F32,
            Self::F64 => safetensors::Dtype::F64,
            Self::I64 => safetensors::Dtype::I64,
            Self::U32 => safetensors::Dtype::U32,
            Self::U8 => safetensors::Dtype::U8,
        }
    }

    pub(crate) fn from_safetensors(dt: safetensors::Dtype) -> Result<Self> {
        match dt {
            safetensors::Dtype::F32 => Ok(Self::F32),
            safetensors::Dtype::F64 => Ok(Self::F64),
            safetensors::Dtype::I64 => Ok(Self::I64),
            safetensors::Dtype::U32 => Ok(Self::U32),
            safetensors::Dtype::U8 => Ok(Self::U8),
            other => Err(SpacyError::Serialization {
                format: "safetensors",
                message: format!("unsupported safetensors dtype {other:?}"),
            }),
        }
    }
}

/// Opaque, `Send + Sync` transformer tensor isolating `candle_core::Tensor` (`DQ-3`, `DQ-285`).
#[derive(Clone)]
pub struct TrfTensor {
    inner: candle_core::Tensor,
}

impl fmt::Debug for TrfTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrfTensor")
            .field("shape", &self.inner.dims())
            .field("dtype", &self.inner.dtype())
            .field("device", &self.device())
            .finish()
    }
}

impl TrfTensor {
    pub(crate) const fn from_candle(inner: candle_core::Tensor) -> Self {
        Self { inner }
    }

    pub(crate) const fn inner(&self) -> &candle_core::Tensor {
        &self.inner
    }

    /// Return the tensor dimensions.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    /// Return the tensor rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    /// Return the total number of scalar elements.
    #[must_use]
    pub fn elem_count(&self) -> usize {
        self.inner.elem_count()
    }

    /// Return the compute device hosting this tensor.
    #[must_use]
    pub fn device(&self) -> TrfDevice {
        TrfDevice::from_candle(self.inner.device())
    }

    /// Return the scalar dtype of this tensor.
    pub fn dtype(&self) -> Result<TrfDType> {
        TrfDType::from_candle(self.inner.dtype())
    }

    /// Return a detached copy with no autograd history (safe for lock-free inference and serialization).
    #[must_use]
    pub fn detach(&self) -> Self {
        Self {
            inner: self.inner.detach(),
        }
    }

    /// Return `true` if all floating-point elements are finite (non-floating dtypes always return `true`).
    pub fn is_all_finite(&self) -> Result<bool> {
        if self.elem_count() == 0 {
            return Ok(true);
        }
        let flat = self
            .inner
            .flatten_all()
            .map_err(|err| map_candle_err("flatten tensor for finiteness check", err))?;
        match self.inner.dtype() {
            candle_core::DType::F32 => {
                let vals = flat
                    .to_vec1::<f32>()
                    .map_err(|err| map_candle_err("read f32 tensor values", err))?;
                Ok(vals.iter().all(|v| v.is_finite()))
            }
            candle_core::DType::F64 => {
                let vals = flat
                    .to_vec1::<f64>()
                    .map_err(|err| map_candle_err("read f64 tensor values", err))?;
                Ok(vals.iter().all(|v| v.is_finite()))
            }
            _ => Ok(true),
        }
    }

    /// Extract flattened `f32` values (promoting `f64` only when explicitly matching `F32`).
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        if self.inner.dtype() != candle_core::DType::F32 {
            return Err(SpacyError::Tensor(format!(
                "expected F32 tensor, got {:?}",
                self.inner.dtype()
            )));
        }
        let vals = self
            .inner
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|err| map_candle_err("extract f32 tensor data", err))?;
        Ok(vals)
    }

    /// Convert contiguous little-endian raw bytes for deterministic `safetensors` storage.
    pub(crate) fn to_raw_le_bytes(&self) -> Result<Vec<u8>> {
        let flat = self
            .inner
            .flatten_all()
            .map_err(|err| map_candle_err("flatten tensor for raw bytes", err))?;
        match self.dtype()? {
            TrfDType::F32 => {
                let vals = flat
                    .to_vec1::<f32>()
                    .map_err(|err| map_candle_err("read f32 values", err))?;
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            TrfDType::F64 => {
                let vals = flat
                    .to_vec1::<f64>()
                    .map_err(|err| map_candle_err("read f64 values", err))?;
                let mut out = Vec::with_capacity(vals.len() * 8);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            TrfDType::I64 => {
                let vals = flat
                    .to_vec1::<i64>()
                    .map_err(|err| map_candle_err("read i64 values", err))?;
                let mut out = Vec::with_capacity(vals.len() * 8);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            TrfDType::U32 => {
                let vals = flat
                    .to_vec1::<u32>()
                    .map_err(|err| map_candle_err("read u32 values", err))?;
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            TrfDType::U8 => flat
                .to_vec1::<u8>()
                .map_err(|err| map_candle_err("read u8 values", err)),
        }
    }

    /// Reconstruct a [`TrfTensor`] from raw little-endian bytes, shape, and dtype.
    pub(crate) fn from_raw_le_bytes(
        bytes: &[u8],
        shape: &[usize],
        dtype: TrfDType,
        device: TrfDevice,
    ) -> Result<Self> {
        let dev = device.to_candle()?;
        // DD:DQ-350 — Guard both shape element product and byte-length multiplication with checked_mul.
        let elem_count = shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| SpacyError::Tensor(String::from("tensor shape overflows usize")))
        })?;
        let checked_byte_len = |elem_bytes: usize| -> Result<usize> {
            elem_count
                .checked_mul(elem_bytes)
                .ok_or_else(|| SpacyError::Tensor(String::from("tensor byte size overflows usize")))
        };
        let candle_tensor = match dtype {
            TrfDType::F32 => {
                let expected_bytes = checked_byte_len(4)?;
                if bytes.len() != expected_bytes {
                    return Err(SpacyError::Serialization {
                        format: "safetensors",
                        message: format!(
                            "F32 byte length {} does not match shape {:?} ({expected_bytes} bytes)",
                            bytes.len(),
                            shape
                        ),
                    });
                }
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in bytes.chunks_exact(4) {
                    let arr: [u8; 4] = chunk.try_into().map_err(|_| {
                        SpacyError::Internal(String::from("4-byte chunk conversion failed"))
                    })?;
                    let v = f32::from_le_bytes(arr);
                    if !v.is_finite() {
                        return Err(SpacyError::Tensor(format!(
                            "non-finite F32 value {v} in safetensors payload"
                        )));
                    }
                    vals.push(v);
                }
                candle_core::Tensor::from_vec(vals, shape, &dev)
                    .map_err(|err| map_candle_err("construct F32 tensor", err))?
            }
            TrfDType::F64 => {
                let expected_bytes = checked_byte_len(8)?;
                if bytes.len() != expected_bytes {
                    return Err(SpacyError::Serialization {
                        format: "safetensors",
                        message: format!(
                            "F64 byte length {} does not match shape {:?} ({expected_bytes} bytes)",
                            bytes.len(),
                            shape
                        ),
                    });
                }
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in bytes.chunks_exact(8) {
                    let arr: [u8; 8] = chunk.try_into().map_err(|_| {
                        SpacyError::Internal(String::from("8-byte chunk conversion failed"))
                    })?;
                    let v = f64::from_le_bytes(arr);
                    if !v.is_finite() {
                        return Err(SpacyError::Tensor(format!(
                            "non-finite F64 value {v} in safetensors payload"
                        )));
                    }
                    vals.push(v);
                }
                candle_core::Tensor::from_vec(vals, shape, &dev)
                    .map_err(|err| map_candle_err("construct F64 tensor", err))?
            }
            TrfDType::I64 => {
                let expected_bytes = checked_byte_len(8)?;
                if bytes.len() != expected_bytes {
                    return Err(SpacyError::Serialization {
                        format: "safetensors",
                        message: format!(
                            "I64 byte length {} does not match shape {:?} ({expected_bytes} bytes)",
                            bytes.len(),
                            shape
                        ),
                    });
                }
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in bytes.chunks_exact(8) {
                    let arr: [u8; 8] = chunk.try_into().map_err(|_| {
                        SpacyError::Internal(String::from("8-byte chunk conversion failed"))
                    })?;
                    vals.push(i64::from_le_bytes(arr));
                }
                candle_core::Tensor::from_vec(vals, shape, &dev)
                    .map_err(|err| map_candle_err("construct I64 tensor", err))?
            }
            TrfDType::U32 => {
                let expected_bytes = checked_byte_len(4)?;
                if bytes.len() != expected_bytes {
                    return Err(SpacyError::Serialization {
                        format: "safetensors",
                        message: format!(
                            "U32 byte length {} does not match shape {:?} ({expected_bytes} bytes)",
                            bytes.len(),
                            shape
                        ),
                    });
                }
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in bytes.chunks_exact(4) {
                    let arr: [u8; 4] = chunk.try_into().map_err(|_| {
                        SpacyError::Internal(String::from("4-byte chunk conversion failed"))
                    })?;
                    vals.push(u32::from_le_bytes(arr));
                }
                candle_core::Tensor::from_vec(vals, shape, &dev)
                    .map_err(|err| map_candle_err("construct U32 tensor", err))?
            }
            TrfDType::U8 => {
                if bytes.len() != elem_count {
                    return Err(SpacyError::Serialization {
                        format: "safetensors",
                        message: format!(
                            "U8 byte length {} does not match shape {:?} ({} bytes)",
                            bytes.len(),
                            shape,
                            elem_count
                        ),
                    });
                }
                candle_core::Tensor::from_vec(bytes.to_vec(), shape, &dev)
                    .map_err(|err| map_candle_err("construct U8 tensor", err))?
            }
        };
        Ok(Self::from_candle(candle_tensor))
    }
}
