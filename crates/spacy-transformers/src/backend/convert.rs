//! Strict validated bidirectional conversions between `spacy-tensor` arrays and [`TrfTensor`] (`DQ-285`).

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats1d, Floats2d, Floats3d, Ints2d};

use crate::backend::device::{TrfDevice, TrfTensor};
use crate::error::{ensure_all_finite_f32, map_candle_err};

// DD:DQ-285 — Implement strict shape, dtype, and NaN/Inf checked conversions between spacy-tensor and candle.

/// Convert a host [`Floats1d`] into a 1D `F32` [`TrfTensor`], rejecting NaN/Inf values.
pub fn floats1d_to_tensor(arr: &Floats1d, device: TrfDevice) -> Result<TrfTensor> {
    let slice = arr.as_slice()?;
    ensure_all_finite_f32("floats1d_to_tensor", slice)?;
    let dev = device.to_candle()?;
    let t = candle_core::Tensor::from_slice(slice, (arr.len(),), &dev)
        .map_err(|err| map_candle_err("floats1d_to_tensor", err))?;
    Ok(TrfTensor::from_candle(t))
}

/// Convert a host [`Floats2d`] into a 2D `F32` [`TrfTensor`], rejecting NaN/Inf values.
pub fn floats2d_to_tensor(arr: &Floats2d, device: TrfDevice) -> Result<TrfTensor> {
    let slice = arr.as_slice()?;
    ensure_all_finite_f32("floats2d_to_tensor", slice)?;
    let dev = device.to_candle()?;
    let t = candle_core::Tensor::from_slice(slice, (arr.nrows(), arr.ncols()), &dev)
        .map_err(|err| map_candle_err("floats2d_to_tensor", err))?;
    Ok(TrfTensor::from_candle(t))
}

/// Convert a host [`Floats3d`] into a 3D `F32` [`TrfTensor`], rejecting NaN/Inf values.
pub fn floats3d_to_tensor(arr: &Floats3d, device: TrfDevice) -> Result<TrfTensor> {
    let slice = arr.as_slice()?;
    ensure_all_finite_f32("floats3d_to_tensor", slice)?;
    let [d0, d1, d2] = arr.shape();
    let dev = device.to_candle()?;
    let t = candle_core::Tensor::from_slice(slice, (d0, d1, d2), &dev)
        .map_err(|err| map_candle_err("floats3d_to_tensor", err))?;
    Ok(TrfTensor::from_candle(t))
}

/// Convert a host [`Ints2d`] into a 2D `I64` [`TrfTensor`].
pub fn ints2d_to_tensor(arr: &Ints2d, device: TrfDevice) -> Result<TrfTensor> {
    let slice = arr.as_slice()?;
    let vals: Vec<i64> = slice.iter().map(|&v| i64::from(v)).collect();
    let dev = device.to_candle()?;
    let t = candle_core::Tensor::from_vec(vals, (arr.nrows(), arr.ncols()), &dev)
        .map_err(|err| map_candle_err("ints2d_to_tensor", err))?;
    Ok(TrfTensor::from_candle(t))
}

/// Convert a non-negative host [`Ints2d`] into a 2D `U32` index [`TrfTensor`].
pub fn ints2d_to_u32_tensor(arr: &Ints2d, device: TrfDevice) -> Result<TrfTensor> {
    let slice = arr.as_slice()?;
    let mut vals = Vec::with_capacity(slice.len());
    for (idx, &v) in slice.iter().enumerate() {
        let u = u32::try_from(v).map_err(|_| {
            SpacyError::Tensor(format!(
                "ints2d_to_u32_tensor: negative index {v} at flat position {idx}"
            ))
        })?;
        vals.push(u);
    }
    let dev = device.to_candle()?;
    let t = candle_core::Tensor::from_vec(vals, (arr.nrows(), arr.ncols()), &dev)
        .map_err(|err| map_candle_err("ints2d_to_u32_tensor", err))?;
    Ok(TrfTensor::from_candle(t))
}

/// Convert a 1D `F32` [`TrfTensor`] into a host [`Floats1d`], rejecting wrong rank, dtype, or NaN/Inf.
pub fn tensor_to_floats1d(tensor: &TrfTensor) -> Result<Floats1d> {
    let dims = tensor.shape();
    if dims.len() != 1 {
        return Err(SpacyError::Tensor(format!(
            "tensor_to_floats1d expects rank-1 tensor, got shape {dims:?}"
        )));
    }
    let vals = tensor.to_vec_f32()?;
    ensure_all_finite_f32("tensor_to_floats1d", &vals)?;
    Ok(Floats1d::from_vec(vals))
}

/// Convert a 2D `F32` [`TrfTensor`] into a host [`Floats2d`], rejecting wrong rank, dtype, or NaN/Inf.
pub fn tensor_to_floats2d(tensor: &TrfTensor) -> Result<Floats2d> {
    let dims = tensor.shape();
    if dims.len() != 2 {
        return Err(SpacyError::Tensor(format!(
            "tensor_to_floats2d expects rank-2 tensor, got shape {dims:?}"
        )));
    }
    let vals = tensor.to_vec_f32()?;
    ensure_all_finite_f32("tensor_to_floats2d", &vals)?;
    Floats2d::from_vec(dims[0], dims[1], vals)
}

/// Convert a 3D `F32` [`TrfTensor`] into a host [`Floats3d`], rejecting wrong rank, dtype, or NaN/Inf.
pub fn tensor_to_floats3d(tensor: &TrfTensor) -> Result<Floats3d> {
    let dims = tensor.shape();
    if dims.len() != 3 {
        return Err(SpacyError::Tensor(format!(
            "tensor_to_floats3d expects rank-3 tensor, got shape {dims:?}"
        )));
    }
    let vals = tensor.to_vec_f32()?;
    ensure_all_finite_f32("tensor_to_floats3d", &vals)?;
    Floats3d::from_vec(dims[0], dims[1], dims[2], vals)
}

/// Convert a 2D integer (`I64` or `U32`) [`TrfTensor`] into a host [`Ints2d`].
pub fn tensor_to_ints2d(tensor: &TrfTensor) -> Result<Ints2d> {
    let dims = tensor.shape();
    if dims.len() != 2 {
        return Err(SpacyError::Tensor(format!(
            "tensor_to_ints2d expects rank-2 tensor, got shape {dims:?}"
        )));
    }
    let flat = tensor
        .inner()
        .flatten_all()
        .map_err(|err| map_candle_err("tensor_to_ints2d flatten", err))?;
    let vals: Vec<i32> = match tensor.inner().dtype() {
        candle_core::DType::I64 => {
            let raw = flat
                .to_vec1::<i64>()
                .map_err(|err| map_candle_err("tensor_to_ints2d i64", err))?;
            raw.into_iter()
                .map(|v| {
                    i32::try_from(v).map_err(|_| {
                        SpacyError::Tensor(format!("tensor_to_ints2d: i64 value {v} overflows i32"))
                    })
                })
                .collect::<Result<Vec<i32>>>()?
        }
        candle_core::DType::U32 => {
            let raw = flat
                .to_vec1::<u32>()
                .map_err(|err| map_candle_err("tensor_to_ints2d u32", err))?;
            raw.into_iter()
                .map(|v| {
                    i32::try_from(v).map_err(|_| {
                        SpacyError::Tensor(format!("tensor_to_ints2d: u32 value {v} overflows i32"))
                    })
                })
                .collect::<Result<Vec<i32>>>()?
        }
        other => {
            return Err(SpacyError::Tensor(format!(
                "tensor_to_ints2d expects I64 or U32 dtype, got {other:?}"
            )));
        }
    };
    Ints2d::from_vec(dims[0], dims[1], vals)
}
