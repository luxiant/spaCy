//! Optional NVIDIA CUDA [`Ops`] backend isolating `cudarc` and cuBLAS behind crate-owned types
//! (`DQ-161`, `DQ-162`, `DQ-163`, `DQ-164`, `DQ-165`).
//!
//! All `cudarc` types and errors remain strictly private to this module. Dynamic library presence
//! (`libcuda` and `libcublas`) is checked before invoking `cudarc` driver APIs so CPU-only systems
//! return explicit [`SpacyError::Tensor`] errors without panicking.

use std::ffi::c_int;
use std::fmt;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::sync::{Arc, Mutex};

use cudarc::cublas::{CudaBlas, result as cublas_result, sys as cublas_sys};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use spacy_infra::error::{Result, SpacyError};

use crate::array::{DeviceId, Floats1d, Floats2d, Floats3d, Ints1d, Ints2d, Padded};
use crate::ops::{
    BackendKind, CpuOps, LayerNormGrads, Ops, TopKRows, ensure_all_same_device,
    validate_gemm_shapes,
};

// DD:DQ-161 — Keep crate-level #![deny(unsafe_code)] and restrict #[allow(unsafe_code)] to minimal CUDA FFI helpers with SAFETY comments.
// DD:DQ-162 — Enforce opaque Send+Sync CUDA storage and Residency-Preserving semantics across all Ops methods.
// DD:DQ-163 — Isolate cudarc types and errors completely inside spacy-tensor::cuda behind SpacyError::Tensor.
// DD:DQ-164 — Protect CudaBlas with std::sync::Mutex for Send+Sync CudaOps and guard against missing dynamic libraries without panicking.
// DD:DQ-165 — Accelerate linear algebra with cuBLAS and delegate remaining Ops kernels to CpuOps preserving device residency.

/// Opaque, `Send + Sync`, infallible-`Clone` device memory buffer wrapping raw CUDA bytes (`DQ-162`).
pub(crate) struct CudaBuffer<T> {
    bytes: Arc<CudaSlice<u8>>,
    device_ptr: u64,
    len: usize,
    device_id: usize,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for CudaBuffer<T> {
    fn clone(&self) -> Self {
        Self {
            bytes: Arc::clone(&self.bytes),
            device_ptr: self.device_ptr,
            len: self.len,
            device_id: self.device_id,
            _marker: PhantomData,
        }
    }
}

impl<T> fmt::Debug for CudaBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("device_id", &self.device_id)
            .field("len", &self.len)
            .field("device_ptr", &self.device_ptr)
            .finish()
    }
}

impl<T> PartialEq for CudaBuffer<T> {
    fn eq(&self, other: &Self) -> bool {
        self.device_id == other.device_id
            && self.device_ptr == other.device_ptr
            && self.len == other.len
    }
}

impl<T> CudaBuffer<T> {
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    pub(crate) const fn device(&self) -> DeviceId {
        DeviceId::Cuda(self.device_id)
    }

    fn from_raw_bytes(
        stream: &Arc<CudaStream>,
        device_id: usize,
        raw: &[u8],
        len: usize,
    ) -> Result<Self> {
        let slice = if raw.is_empty() {
            stream
                .null::<u8>()
                .map_err(|err| map_driver_err("null CUDA allocation", err))?
        } else {
            stream
                .clone_htod(raw)
                .map_err(|err| map_driver_err("host-to-device copy", err))?
        };
        let device_ptr = {
            let (ptr, _rec) = slice.device_ptr(stream);
            ptr
        };
        Ok(Self {
            bytes: Arc::new(slice),
            device_ptr,
            len,
            device_id,
            _marker: PhantomData,
        })
    }

    fn alloc_zeros(stream: &Arc<CudaStream>, device_id: usize, len: usize) -> Result<Self> {
        let num_bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| {
            SpacyError::Tensor(format!("CUDA allocation byte size overflow for len={len}"))
        })?;
        let slice = if num_bytes == 0 {
            stream
                .null::<u8>()
                .map_err(|err| map_driver_err("zero-size CUDA allocation", err))?
        } else {
            stream
                .alloc_zeros::<u8>(num_bytes)
                .map_err(|err| map_driver_err("zeroed CUDA allocation", err))?
        };
        let device_ptr = {
            let (ptr, _rec) = slice.device_ptr(stream);
            ptr
        };
        Ok(Self {
            bytes: Arc::new(slice),
            device_ptr,
            len,
            device_id,
            _marker: PhantomData,
        })
    }

    fn to_host_bytes(&self, stream: &Arc<CudaStream>) -> Result<Vec<u8>> {
        if self.bytes.is_empty() {
            return Ok(Vec::new());
        }
        let out = stream
            .clone_dtoh(self.bytes.as_ref())
            .map_err(|err| map_driver_err("device-to-host copy", err))?;
        stream
            .synchronize()
            .map_err(|err| map_driver_err("stream synchronize after dtoh", err))?;
        Ok(out)
    }

    fn slice_ref(&self) -> &CudaSlice<u8> {
        self.bytes.as_ref()
    }

    fn slice_mut_unique(&mut self) -> Option<&mut CudaSlice<u8>> {
        Arc::get_mut(&mut self.bytes)
    }
}

fn map_driver_err(ctx: &str, err: impl fmt::Display) -> SpacyError {
    SpacyError::Tensor(format!("CUDA driver error during {ctx}: {err}"))
}

fn map_cublas_err(ctx: &str, err: impl fmt::Display) -> SpacyError {
    SpacyError::Tensor(format!("cuBLAS error during {ctx}: {err}"))
}

fn to_c_int(name: &str, value: usize) -> Result<c_int> {
    c_int::try_from(value).map_err(|_| {
        SpacyError::Tensor(format!(
            "CUDA/cuBLAS dimension '{name}' ({value}) exceeds c_int::MAX"
        ))
    })
}

fn f32_slice_to_ne_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(size_of::<f32>()));
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn ne_bytes_to_f32_vec(bytes: &[u8], expected_len: usize) -> Result<Vec<f32>> {
    let expected_bytes = expected_len
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| SpacyError::Tensor(String::from("f32 byte length overflow")))?;
    if bytes.len() != expected_bytes {
        return Err(SpacyError::Tensor(format!(
            "CUDA f32 buffer byte length mismatch: expected {expected_bytes}, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(size_of::<f32>()) {
        out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn i32_slice_to_ne_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(size_of::<i32>()));
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn ne_bytes_to_i32_vec(bytes: &[u8], expected_len: usize) -> Result<Vec<i32>> {
    let expected_bytes = expected_len
        .checked_mul(size_of::<i32>())
        .ok_or_else(|| SpacyError::Tensor(String::from("i32 byte length overflow")))?;
    if bytes.len() != expected_bytes {
        return Err(SpacyError::Tensor(format!(
            "CUDA i32 buffer byte length mismatch: expected {expected_bytes}, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(size_of::<i32>()) {
        out.push(i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn validate_f32_device_ptr(name: &str, ptr: u64, byte_len: usize, elem_count: usize) -> Result<()> {
    let required = elem_count
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| SpacyError::Tensor(format!("CUDA {name} byte size overflow")))?;
    if byte_len < required {
        return Err(SpacyError::Tensor(format!(
            "CUDA {name} buffer too small: has {byte_len} bytes, requires {required}"
        )));
    }
    if required > 0 && ptr == 0 {
        return Err(SpacyError::Tensor(format!(
            "CUDA {name} device pointer is null for non-empty buffer"
        )));
    }
    if !(ptr as usize).is_multiple_of(align_of::<f32>()) {
        return Err(SpacyError::Tensor(format!(
            "CUDA {name} device pointer 0x{ptr:x} is not aligned to f32"
        )));
    }
    Ok(())
}

/// Probe dynamic presence of both CUDA driver (`libcuda`/`nvcuda`) and cuBLAS (`libcublas`)
/// libraries before calling `cudarc` APIs that would otherwise panic if libraries are missing.
#[allow(unsafe_code)]
fn are_cuda_libs_present() -> bool {
    // SAFETY: `is_culib_present` attempts to open the platform shared library via `libloading`
    // and returns a boolean without dereferencing or retaining unloaded symbols.
    unsafe { cudarc::driver::sys::is_culib_present() && cudarc::cublas::sys::is_culib_present() }
}

pub(crate) fn cuda_device_count_impl() -> usize {
    if !are_cuda_libs_present() {
        return 0;
    }
    match CudaContext::device_count() {
        Ok(count) if count > 0 => count as usize,
        _ => 0,
    }
}

pub(crate) fn is_cuda_available_impl() -> bool {
    cuda_device_count_impl() > 0
}

#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
fn cublas_sgemm_raw(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    transa: cublas_sys::cublasOperation_t,
    transb: cublas_sys::cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: &CudaSlice<u8>,
    a_elems: usize,
    lda: c_int,
    b: &CudaSlice<u8>,
    b_elems: usize,
    ldb: c_int,
    beta: f32,
    c: &mut CudaSlice<u8>,
    c_elems: usize,
    ldc: c_int,
) -> Result<()> {
    let a_len = a.len();
    let b_len = b.len();
    let c_len = c.len();
    let (a_ptr, _rec_a) = a.device_ptr(stream);
    let (b_ptr, _rec_b) = b.device_ptr(stream);
    let (c_ptr, _rec_c) = c.device_ptr_mut(stream);

    validate_f32_device_ptr("sgemm_a", a_ptr, a_len, a_elems)?;
    validate_f32_device_ptr("sgemm_b", b_ptr, b_len, b_elems)?;
    validate_f32_device_ptr("sgemm_c", c_ptr, c_len, c_elems)?;

    // SAFETY: `blas.handle()` is a valid cuBLAS handle bound to `stream`; `a_ptr`, `b_ptr`, and
    // `c_ptr` are valid, f32-aligned device pointers with validated byte lengths matching
    // `(m, n, k, lda, ldb, ldc)`, and `_rec_*` remain alive for the duration of the launch.
    unsafe {
        cublas_result::sgemm(
            *blas.handle(),
            transa,
            transb,
            m,
            n,
            k,
            &alpha as *const f32,
            a_ptr as *const f32,
            lda,
            b_ptr as *const f32,
            ldb,
            &beta as *const f32,
            c_ptr as *mut f32,
            ldc,
        )
    }
    .map_err(|err| map_cublas_err("sgemm", err))
}

#[allow(unsafe_code)]
fn cublas_saxpy_raw(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    n: c_int,
    alpha: f32,
    x: &CudaSlice<u8>,
    y: &mut CudaSlice<u8>,
    elems: usize,
) -> Result<()> {
    let x_len = x.len();
    let y_len = y.len();
    let (x_ptr, _rec_x) = x.device_ptr(stream);
    let (y_ptr, _rec_y) = y.device_ptr_mut(stream);
    validate_f32_device_ptr("saxpy_x", x_ptr, x_len, elems)?;
    validate_f32_device_ptr("saxpy_y", y_ptr, y_len, elems)?;

    // SAFETY: `blas.handle()` is valid on `stream`; `x_ptr` and `y_ptr` are distinct, non-null,
    // f32-aligned device allocations of at least `elems` f32 elements with stride 1, and `&alpha`
    // is a valid host pointer under default `CUBLAS_POINTER_MODE_HOST`.
    unsafe {
        cublas_sys::cublasSaxpy_v2(
            *blas.handle(),
            n,
            &alpha as *const f32,
            x_ptr as *const f32,
            1,
            y_ptr as *mut f32,
            1,
        )
        .result()
    }
    .map_err(|err| map_cublas_err("saxpy", err))
}

#[allow(unsafe_code)]
fn cublas_sscal_raw(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    n: c_int,
    alpha: f32,
    x: &mut CudaSlice<u8>,
    elems: usize,
) -> Result<()> {
    let x_len = x.len();
    let (x_ptr, _rec_x) = x.device_ptr_mut(stream);
    validate_f32_device_ptr("sscal_x", x_ptr, x_len, elems)?;

    // SAFETY: `blas.handle()` is valid on `stream`; `x_ptr` is a valid, f32-aligned device
    // buffer containing at least `elems` f32 values with unit stride, and `&alpha` is a valid
    // host pointer under `CUBLAS_POINTER_MODE_HOST`.
    unsafe {
        cublas_sys::cublasSscal_v2(
            *blas.handle(),
            n,
            &alpha as *const f32,
            x_ptr as *mut f32,
            1,
        )
        .result()
    }
    .map_err(|err| map_cublas_err("sscal", err))
}

#[allow(unsafe_code)]
fn cublas_sdot_raw(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    n: c_int,
    x: &CudaSlice<u8>,
    y: &CudaSlice<u8>,
    elems: usize,
) -> Result<f32> {
    let (x_ptr, _rec_x) = x.device_ptr(stream);
    let (y_ptr, _rec_y) = y.device_ptr(stream);
    validate_f32_device_ptr("sdot_x", x_ptr, x.len(), elems)?;
    validate_f32_device_ptr("sdot_y", y_ptr, y.len(), elems)?;

    let mut result = 0.0_f32;
    // SAFETY: `blas.handle()` is valid on `stream`; `x_ptr` and `y_ptr` are valid f32-aligned
    // device buffers of length >= `elems`, and `&mut result` is a valid host pointer under
    // `CUBLAS_POINTER_MODE_HOST`. Stream synchronization follows immediately before returning.
    unsafe {
        cublas_sys::cublasSdot_v2(
            *blas.handle(),
            n,
            x_ptr as *const f32,
            1,
            y_ptr as *const f32,
            1,
            &mut result as *mut f32,
        )
        .result()
    }
    .map_err(|err| map_cublas_err("sdot", err))?;
    stream
        .synchronize()
        .map_err(|err| map_driver_err("stream synchronize after sdot", err))?;
    Ok(result)
}

#[allow(unsafe_code)]
fn cublas_snrm2_raw(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    n: c_int,
    x: &CudaSlice<u8>,
    byte_offset: usize,
    elems: usize,
) -> Result<f32> {
    let (base_ptr, _rec_x) = x.device_ptr(stream);
    let end_bytes = byte_offset
        .checked_add(
            elems
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| SpacyError::Tensor(String::from("snrm2 byte size overflow")))?,
        )
        .ok_or_else(|| SpacyError::Tensor(String::from("snrm2 byte offset overflow")))?;
    if end_bytes > x.len() {
        return Err(SpacyError::Tensor(format!(
            "CUDA snrm2 slice out of bounds: end {end_bytes} exceeds buffer bytes {}",
            x.len()
        )));
    }
    let row_ptr = base_ptr
        .checked_add(byte_offset as u64)
        .ok_or_else(|| SpacyError::Tensor(String::from("snrm2 device pointer overflow")))?;
    validate_f32_device_ptr("snrm2_x", row_ptr, x.len() - byte_offset, elems)?;

    let mut result = 0.0_f32;
    // SAFETY: `blas.handle()` is valid on `stream`; `row_ptr` points within the live device
    // allocation `x` at an f32-aligned offset with at least `elems` elements remaining, and
    // `&mut result` is a valid host pointer under `CUBLAS_POINTER_MODE_HOST`.
    unsafe {
        cublas_sys::cublasSnrm2_v2(
            *blas.handle(),
            n,
            row_ptr as *const f32,
            1,
            &mut result as *mut f32,
        )
        .result()
    }
    .map_err(|err| map_cublas_err("snrm2", err))?;
    stream
        .synchronize()
        .map_err(|err| map_driver_err("stream synchronize after snrm2", err))?;
    Ok(result)
}

/// Optional NVIDIA CUDA [`Ops`] implementation backed by `cudarc` and cuBLAS (`DQ-164`, `DQ-165`).
///
/// Satisfies `Send + Sync` via internal `Mutex<CudaBlas>` serialization so `Arc<CudaOps>` can be
/// safely shared across multi-threaded `Language::pipe` inference workers.
pub struct CudaOps {
    device_id: usize,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: Mutex<CudaBlas>,
    cpu: CpuOps,
}

impl fmt::Debug for CudaOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaOps")
            .field("device_id", &self.device_id)
            .finish()
    }
}

impl CudaOps {
    /// Initialize a CUDA context, default stream, and cuBLAS handle on `device_id` (`DQ-164`).
    ///
    /// Returns [`SpacyError::Tensor`] without panicking if CUDA/cuBLAS dynamic libraries are
    /// absent, no devices are present, `device_id` is out of range, or handle creation fails.
    pub fn new(device_id: usize) -> Result<Self> {
        if !are_cuda_libs_present() {
            return Err(SpacyError::Tensor(format!(
                "cannot initialize CudaOps({device_id}): CUDA driver or cuBLAS shared library is not present"
            )));
        }
        let count = cuda_device_count_impl();
        if count == 0 {
            return Err(SpacyError::Tensor(format!(
                "cannot initialize CudaOps({device_id}): no CUDA GPU devices detected"
            )));
        }
        if device_id >= count {
            return Err(SpacyError::Tensor(format!(
                "invalid CUDA device_id {device_id}: only {count} CUDA device(s) available"
            )));
        }

        let ctx = CudaContext::new(device_id)
            .map_err(|err| map_driver_err("context initialization", err))?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(Arc::clone(&stream))
            .map_err(|err| map_cublas_err("handle creation", err))?;

        Ok(Self {
            device_id,
            ctx,
            stream,
            blas: Mutex::new(blas),
            cpu: CpuOps::new(),
        })
    }

    /// Return the zero-based CUDA device ordinal owned by this backend (`DQ-164`).
    #[must_use]
    pub const fn device_id(&self) -> usize {
        self.device_id
    }

    fn bind_context(&self) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| map_driver_err("bind_to_thread", err))
    }

    fn lock_blas(&self) -> Result<std::sync::MutexGuard<'_, CudaBlas>> {
        self.blas
            .lock()
            .map_err(|_| SpacyError::Internal(String::from("CudaOps cuBLAS mutex was poisoned")))
    }

    fn ensure_my_or_host(&self, op: &str, device: DeviceId) -> Result<bool> {
        match device {
            DeviceId::Cpu => Ok(false),
            DeviceId::Cuda(id) if id == self.device_id => Ok(true),
            DeviceId::Cuda(other) => Err(SpacyError::Tensor(format!(
                "{op}: tensor resides on Cuda({other}), but CudaOps is bound to Cuda({})",
                self.device_id
            ))),
        }
    }

    fn check_devices(&self, op: &str, devices: &[DeviceId]) -> Result<bool> {
        let common = ensure_all_same_device(op, devices)?;
        self.ensure_my_or_host(op, common)
    }

    fn upload_f32_slice(&self, vals: &[f32]) -> Result<CudaBuffer<f32>> {
        self.bind_context()?;
        let raw = f32_slice_to_ne_bytes(vals);
        CudaBuffer::from_raw_bytes(&self.stream, self.device_id, &raw, vals.len())
    }

    fn download_f32_buf(&self, buf: &CudaBuffer<f32>) -> Result<Vec<f32>> {
        self.bind_context()?;
        let raw = buf.to_host_bytes(&self.stream)?;
        ne_bytes_to_f32_vec(&raw, buf.len())
    }

    fn upload_i32_slice(&self, vals: &[i32]) -> Result<CudaBuffer<i32>> {
        self.bind_context()?;
        let raw = i32_slice_to_ne_bytes(vals);
        CudaBuffer::from_raw_bytes(&self.stream, self.device_id, &raw, vals.len())
    }

    fn download_i32_buf(&self, buf: &CudaBuffer<i32>) -> Result<Vec<i32>> {
        self.bind_context()?;
        let raw = buf.to_host_bytes(&self.stream)?;
        ne_bytes_to_i32_vec(&raw, buf.len())
    }

    fn host_2d_f32(&self, x: &Floats2d, on_cuda: bool) -> Result<Floats2d> {
        if on_cuda {
            self.to_host_f32(x)
        } else {
            Ok(x.clone())
        }
    }

    fn maybe_cuda_2d_f32(&self, x: Floats2d, on_cuda: bool) -> Result<Floats2d> {
        if on_cuda {
            self.to_device_f32(&x)
        } else {
            Ok(x)
        }
    }

    fn host_1d_f32(&self, x: &Floats1d, on_cuda: bool) -> Result<Floats1d> {
        if on_cuda {
            self.to_host_f32_1d(x)
        } else {
            Ok(x.clone())
        }
    }

    fn maybe_cuda_1d_f32(&self, x: Floats1d, on_cuda: bool) -> Result<Floats1d> {
        if on_cuda {
            self.to_device_f32_1d(&x)
        } else {
            Ok(x)
        }
    }

    fn host_3d_f32(&self, x: &Floats3d, on_cuda: bool) -> Result<Floats3d> {
        if !on_cuda {
            return Ok(x.clone());
        }
        let buf = x.as_cuda_buffer().ok_or_else(|| {
            SpacyError::Internal(String::from("expected CUDA storage for device Floats3d"))
        })?;
        let vals = self.download_f32_buf(buf)?;
        let [d0, d1, d2] = x.shape();
        Floats3d::from_vec(d0, d1, d2, vals)
    }

    fn maybe_cuda_3d_f32(&self, x: Floats3d, on_cuda: bool) -> Result<Floats3d> {
        if !on_cuda {
            return Ok(x);
        }
        let [d0, d1, d2] = x.shape();
        let buf = self.upload_f32_slice(x.as_slice()?)?;
        Floats3d::from_cuda_buffer(d0, d1, d2, buf)
    }

    fn host_2d_i32(&self, x: &Ints2d, on_cuda: bool) -> Result<Ints2d> {
        if !on_cuda {
            return Ok(x.clone());
        }
        let buf = x.as_cuda_buffer().ok_or_else(|| {
            SpacyError::Internal(String::from("expected CUDA storage for device Ints2d"))
        })?;
        let vals = self.download_i32_buf(buf)?;
        Ints2d::from_vec(x.nrows(), x.ncols(), vals)
    }

    fn maybe_cuda_2d_i32(&self, x: Ints2d, on_cuda: bool) -> Result<Ints2d> {
        if !on_cuda {
            return Ok(x);
        }
        let buf = self.upload_i32_slice(x.as_slice()?)?;
        Ints2d::from_cuda_buffer(x.nrows(), x.ncols(), buf)
    }

    fn host_1d_i32(&self, x: &Ints1d, on_cuda: bool) -> Result<Ints1d> {
        if !on_cuda {
            return Ok(x.clone());
        }
        let buf = x.as_cuda_buffer().ok_or_else(|| {
            SpacyError::Internal(String::from("expected CUDA storage for device Ints1d"))
        })?;
        let vals = self.download_i32_buf(buf)?;
        Ok(Ints1d::from_vec(vals))
    }

    fn maybe_cuda_1d_i32(&self, x: Ints1d, on_cuda: bool) -> Result<Ints1d> {
        if !on_cuda {
            return Ok(x);
        }
        let len = x.len();
        let buf = self.upload_i32_slice(x.as_slice()?)?;
        Ints1d::from_cuda_buffer(len, buf)
    }

    /// Execute row-major `C = op(A) @ op(B)` directly on CUDA device slices using the
    /// column-major transpose identity `C^T = op(B)^T @ op(A)^T` (`DQ-165`).
    #[allow(clippy::too_many_arguments)]
    fn cublas_row_major_gemm(
        &self,
        a: &CudaSlice<u8>,
        a_shape: [usize; 2],
        b: &CudaSlice<u8>,
        b_shape: [usize; 2],
        c: &mut CudaSlice<u8>,
        dims: (usize, usize, usize),
        trans1: bool,
        trans2: bool,
    ) -> Result<()> {
        let (m, k, n) = dims;
        if m == 0 || n == 0 {
            return Ok(());
        }
        self.bind_context()?;
        if k == 0 {
            self.stream
                .memset_zeros(c)
                .map_err(|err| map_driver_err("memset_zeros for k == 0 gemm", err))?;
            return Ok(());
        }

        let m_cm = to_c_int("n", n)?;
        let n_cm = to_c_int("m", m)?;
        let k_cm = to_c_int("k", k)?;
        let lda_cm = to_c_int("b.ncols()", b_shape[1])?;
        let ldb_cm = to_c_int("a.ncols()", a_shape[1])?;
        let ldc_cm = to_c_int("out.ncols()", n)?;

        let transa_cm = if trans2 {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let transb_cm = if trans1 {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };

        let a_elems = a_shape[0].checked_mul(a_shape[1]).ok_or_else(|| {
            SpacyError::Tensor(String::from("CUDA gemm lhs element count overflow"))
        })?;
        let b_elems = b_shape[0].checked_mul(b_shape[1]).ok_or_else(|| {
            SpacyError::Tensor(String::from("CUDA gemm rhs element count overflow"))
        })?;
        let c_elems = m.checked_mul(n).ok_or_else(|| {
            SpacyError::Tensor(String::from("CUDA gemm output element count overflow"))
        })?;

        let blas = self.lock_blas()?;
        cublas_sgemm_raw(
            &blas,
            &self.stream,
            transa_cm,
            transb_cm,
            m_cm,
            n_cm,
            k_cm,
            1.0_f32,
            b,
            b_elems,
            lda_cm,
            a,
            a_elems,
            ldb_cm,
            0.0_f32,
            c,
            c_elems,
            ldc_cm,
        )
    }

    fn cublas_scal_host_fallible(&self, alpha: f32, x: &mut [f32]) -> Result<()> {
        if x.is_empty() {
            return Ok(());
        }
        let n = to_c_int("scal len", x.len())?;
        self.bind_context()?;
        let mut dev_x = self.upload_f32_slice(x)?;
        let slice_mut = dev_x.slice_mut_unique().ok_or_else(|| {
            SpacyError::Internal(String::from("newly allocated CUDA buffer not unique"))
        })?;
        {
            let blas = self.lock_blas()?;
            cublas_sscal_raw(&blas, &self.stream, n, alpha, slice_mut, x.len())?;
        }
        let out = self.download_f32_buf(&dev_x)?;
        x.copy_from_slice(&out);
        Ok(())
    }
}

impl Ops for CudaOps {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn device(&self) -> DeviceId {
        DeviceId::Cuda(self.device_id)
    }

    fn to_device_f32(&self, x: &Floats2d) -> Result<Floats2d> {
        match x.device() {
            DeviceId::Cpu => {
                let buf = self.upload_f32_slice(x.as_slice()?)?;
                Floats2d::from_cuda_buffer(x.nrows(), x.ncols(), buf)
            }
            DeviceId::Cuda(id) if id == self.device_id => Ok(x.clone()),
            DeviceId::Cuda(other) => Err(SpacyError::Tensor(format!(
                "to_device_f32: tensor resides on Cuda({other}), cannot transfer directly onto Cuda({})",
                self.device_id
            ))),
        }
    }

    fn to_host_f32(&self, x: &Floats2d) -> Result<Floats2d> {
        match x.device() {
            DeviceId::Cpu => Ok(x.clone()),
            DeviceId::Cuda(id) if id == self.device_id => {
                let buf = x.as_cuda_buffer().ok_or_else(|| {
                    SpacyError::Internal(String::from("expected CUDA storage for device Floats2d"))
                })?;
                let vals = self.download_f32_buf(buf)?;
                Floats2d::from_vec(x.nrows(), x.ncols(), vals)
            }
            DeviceId::Cuda(other) => Err(SpacyError::Tensor(format!(
                "to_host_f32: tensor resides on Cuda({other}), but CudaOps is bound to Cuda({})",
                self.device_id
            ))),
        }
    }

    fn to_device_f32_1d(&self, x: &Floats1d) -> Result<Floats1d> {
        match x.device() {
            DeviceId::Cpu => {
                let buf = self.upload_f32_slice(x.as_slice()?)?;
                Floats1d::from_cuda_buffer(x.len(), buf)
            }
            DeviceId::Cuda(id) if id == self.device_id => Ok(x.clone()),
            DeviceId::Cuda(other) => Err(SpacyError::Tensor(format!(
                "to_device_f32_1d: tensor resides on Cuda({other}), cannot transfer directly onto Cuda({})",
                self.device_id
            ))),
        }
    }

    fn to_host_f32_1d(&self, x: &Floats1d) -> Result<Floats1d> {
        match x.device() {
            DeviceId::Cpu => Ok(x.clone()),
            DeviceId::Cuda(id) if id == self.device_id => {
                let buf = x.as_cuda_buffer().ok_or_else(|| {
                    SpacyError::Internal(String::from("expected CUDA storage for device Floats1d"))
                })?;
                let vals = self.download_f32_buf(buf)?;
                Ok(Floats1d::from_vec(vals))
            }
            DeviceId::Cuda(other) => Err(SpacyError::Tensor(format!(
                "to_host_f32_1d: tensor resides on Cuda({other}), but CudaOps is bound to Cuda({})",
                self.device_id
            ))),
        }
    }

    fn gemm(&self, x: &Floats2d, y: &Floats2d, trans1: bool, trans2: bool) -> Result<Floats2d> {
        let on_cuda = self.check_devices("gemm", &[x.device(), y.device()])?;
        let (m, k1) = if trans1 {
            (x.ncols(), x.nrows())
        } else {
            (x.nrows(), x.ncols())
        };
        let (k2, n) = if trans2 {
            (y.ncols(), y.nrows())
        } else {
            (y.nrows(), y.ncols())
        };
        if k1 != k2 {
            return Err(SpacyError::Tensor(format!(
                "gemm inner dimension mismatch: op(x) is ({m}, {k1}) and op(y) is ({k2}, {n})"
            )));
        }

        if on_cuda {
            let total = m.checked_mul(n).ok_or_else(|| {
                SpacyError::Tensor(String::from("CUDA gemm output size overflow"))
            })?;
            let out_buf = CudaBuffer::<f32>::alloc_zeros(&self.stream, self.device_id, total)?;
            let mut out = Floats2d::from_cuda_buffer(m, n, out_buf)?;
            self.gemm_into(x, y, &mut out, trans1, trans2)?;
            Ok(out)
        } else {
            let mut out = Floats2d::zeros(m, n)?;
            self.gemm_into(x, y, &mut out, trans1, trans2)?;
            Ok(out)
        }
    }

    fn gemm_into(
        &self,
        x: &Floats2d,
        y: &Floats2d,
        out: &mut Floats2d,
        trans1: bool,
        trans2: bool,
    ) -> Result<()> {
        let on_cuda = self.check_devices("gemm_into", &[x.device(), y.device(), out.device()])?;
        let dims = validate_gemm_shapes(x, y, out, trans1, trans2)?;
        let (m, k, n) = dims;

        if on_cuda {
            if m == 0 || n == 0 {
                return Ok(());
            }
            let x_buf = x.as_cuda_buffer().ok_or_else(|| {
                SpacyError::Internal(String::from("expected CUDA storage for lhs"))
            })?;
            let y_buf = y.as_cuda_buffer().ok_or_else(|| {
                SpacyError::Internal(String::from("expected CUDA storage for rhs"))
            })?;

            // Enforce write isolation when `out` shares an Arc buffer from O(1) Clone.
            let total = m.checked_mul(n).ok_or_else(|| {
                SpacyError::Tensor(String::from("CUDA gemm_into output size overflow"))
            })?;
            let can_write_in_place = out
                .as_cuda_buffer_mut()
                .and_then(CudaBuffer::slice_mut_unique)
                .is_some();

            if can_write_in_place {
                let out_slice = out
                    .as_cuda_buffer_mut()
                    .and_then(CudaBuffer::slice_mut_unique)
                    .ok_or_else(|| {
                        SpacyError::Internal(String::from("expected unique CUDA output buffer"))
                    })?;
                self.cublas_row_major_gemm(
                    x_buf.slice_ref(),
                    x.shape(),
                    y_buf.slice_ref(),
                    y.shape(),
                    out_slice,
                    dims,
                    trans1,
                    trans2,
                )
            } else {
                let mut fresh =
                    CudaBuffer::<f32>::alloc_zeros(&self.stream, self.device_id, total)?;
                let fresh_slice = fresh.slice_mut_unique().ok_or_else(|| {
                    SpacyError::Internal(String::from("newly allocated CUDA buffer not unique"))
                })?;
                self.cublas_row_major_gemm(
                    x_buf.slice_ref(),
                    x.shape(),
                    y_buf.slice_ref(),
                    y.shape(),
                    fresh_slice,
                    dims,
                    trans1,
                    trans2,
                )?;
                out.replace_cuda_buffer(fresh)
            }
        } else {
            if m == 0 || n == 0 {
                return Ok(());
            }
            if k == 0 {
                out.as_mut_slice()?.fill(0.0);
                return Ok(());
            }
            let total = m.checked_mul(n).ok_or_else(|| {
                SpacyError::Tensor(String::from("CUDA gemm_into output size overflow"))
            })?;
            let dev_x = self.upload_f32_slice(x.as_slice()?)?;
            let dev_y = self.upload_f32_slice(y.as_slice()?)?;
            let mut dev_c = CudaBuffer::<f32>::alloc_zeros(&self.stream, self.device_id, total)?;
            let c_slice = dev_c.slice_mut_unique().ok_or_else(|| {
                SpacyError::Internal(String::from("newly allocated CUDA buffer not unique"))
            })?;
            self.cublas_row_major_gemm(
                dev_x.slice_ref(),
                x.shape(),
                dev_y.slice_ref(),
                y.shape(),
                c_slice,
                dims,
                trans1,
                trans2,
            )?;
            let host_out = self.download_f32_buf(&dev_c)?;
            out.as_mut_slice()?.copy_from_slice(&host_out);
            Ok(())
        }
    }

    fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != y.len() {
            return Err(SpacyError::Tensor(format!(
                "axpy length mismatch: x has {} elements, y has {}",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let n = to_c_int("axpy len", x.len())?;
        self.bind_context()?;
        let dev_x = self.upload_f32_slice(x)?;
        let mut dev_y = self.upload_f32_slice(y)?;
        let y_mut = dev_y.slice_mut_unique().ok_or_else(|| {
            SpacyError::Internal(String::from("newly allocated CUDA buffer not unique"))
        })?;
        {
            let blas = self.lock_blas()?;
            cublas_saxpy_raw(
                &blas,
                &self.stream,
                n,
                alpha,
                dev_x.slice_ref(),
                y_mut,
                x.len(),
            )?;
        }
        let out = self.download_f32_buf(&dev_y)?;
        y.copy_from_slice(&out);
        Ok(())
    }

    fn scal(&self, alpha: f32, x: &mut [f32]) {
        if self.cublas_scal_host_fallible(alpha, x).is_err() {
            self.cpu.scal(alpha, x);
        }
    }

    fn dot(&self, x: &[f32], y: &[f32]) -> Result<f32> {
        if x.len() != y.len() {
            return Err(SpacyError::Tensor(format!(
                "dot length mismatch: x has {} elements, y has {}",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Ok(0.0);
        }
        let n = to_c_int("dot len", x.len())?;
        self.bind_context()?;
        let dev_x = self.upload_f32_slice(x)?;
        let dev_y = self.upload_f32_slice(y)?;
        let blas = self.lock_blas()?;
        cublas_sdot_raw(
            &blas,
            &self.stream,
            n,
            dev_x.slice_ref(),
            dev_y.slice_ref(),
            x.len(),
        )
    }

    fn row_norms_l2(&self, x: &Floats2d) -> Result<Floats1d> {
        let on_cuda = self.ensure_my_or_host("row_norms_l2", x.device())?;
        let nrows = x.nrows();
        let ncols = x.ncols();
        if nrows == 0 {
            return self.maybe_cuda_1d_f32(Floats1d::zeros(0), on_cuda);
        }
        if ncols == 0 {
            return self.maybe_cuda_1d_f32(Floats1d::zeros(nrows), on_cuda);
        }

        let n = to_c_int("row_norms_l2 ncols", ncols)?;
        let row_bytes = ncols
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| SpacyError::Tensor(String::from("row_norms_l2 row byte overflow")))?;
        self.bind_context()?;

        let owned_dev;
        let slice_ref: &CudaSlice<u8> = if on_cuda {
            x.as_cuda_buffer()
                .ok_or_else(|| {
                    SpacyError::Internal(String::from("expected CUDA storage for row_norms_l2"))
                })?
                .slice_ref()
        } else {
            owned_dev = self.upload_f32_slice(x.as_slice()?)?;
            owned_dev.slice_ref()
        };

        let mut norms = Vec::with_capacity(nrows);
        {
            let blas = self.lock_blas()?;
            for r in 0..nrows {
                let offset = r.checked_mul(row_bytes).ok_or_else(|| {
                    SpacyError::Tensor(String::from("row_norms_l2 offset overflow"))
                })?;
                let norm = cublas_snrm2_raw(&blas, &self.stream, n, slice_ref, offset, ncols)?;
                norms.push(if norm == 0.0 { 0.0_f32 } else { norm });
            }
        }
        self.maybe_cuda_1d_f32(Floats1d::from_vec(norms), on_cuda)
    }

    fn cosine_similarity(&self, a: &[f32], b: &[f32]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(SpacyError::Tensor(format!(
                "cosine_similarity length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        if a.is_empty() {
            return Ok(0.0);
        }
        let n = to_c_int("cosine_similarity len", a.len())?;
        self.bind_context()?;
        let dev_a = self.upload_f32_slice(a)?;
        let dev_b = self.upload_f32_slice(b)?;
        let blas = self.lock_blas()?;
        let norm_a = cublas_snrm2_raw(&blas, &self.stream, n, dev_a.slice_ref(), 0, a.len())?;
        let norm_b = cublas_snrm2_raw(&blas, &self.stream, n, dev_b.slice_ref(), 0, b.len())?;
        if norm_a == 0.0 || norm_b == 0.0 {
            return Ok(0.0);
        }
        let dot = cublas_sdot_raw(
            &blas,
            &self.stream,
            n,
            dev_a.slice_ref(),
            dev_b.slice_ref(),
            a.len(),
        )?;
        Ok(f64::from(dot) / (f64::from(norm_a) * f64::from(norm_b)))
    }

    // -------------------------------------------------------------------------
    // Residency-Preserving CpuOps delegation for remaining Ops kernels (DQ-165)
    // -------------------------------------------------------------------------

    fn normalize_rows_l2(&self, x: &Floats2d) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("normalize_rows_l2", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.normalize_rows_l2(&hx)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn argmax_rows(&self, x: &Floats2d) -> Result<Vec<usize>> {
        let on_cuda = self.ensure_my_or_host("argmax_rows", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        self.cpu.argmax_rows(&hx)
    }

    fn topk_rows(&self, x: &Floats2d, k: usize, sort: bool) -> Result<TopKRows> {
        let on_cuda = self.ensure_my_or_host("topk_rows", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        self.cpu.topk_rows(&hx, k, sort)
    }

    fn relu(&self, x: &Floats2d) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("relu", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.relu(&hx)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_relu(&self, d_y: &Floats2d, y: &Floats2d) -> Result<Floats2d> {
        let on_cuda = self.check_devices("backprop_relu", &[d_y.device(), y.device()])?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let hy = self.host_2d_f32(y, on_cuda)?;
        let out = self.cpu.backprop_relu(&hdy, &hy)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn mish(&self, x: &Floats2d, threshold: f32) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("mish", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.mish(&hx, threshold)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_mish(&self, d_y: &Floats2d, x: &Floats2d, threshold: f32) -> Result<Floats2d> {
        let on_cuda = self.check_devices("backprop_mish", &[d_y.device(), x.device()])?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.backprop_mish(&hdy, &hx, threshold)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn sigmoid(&self, x: &Floats2d) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("sigmoid", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.sigmoid(&hx)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_sigmoid(&self, d_y: &Floats2d, y: &Floats2d) -> Result<Floats2d> {
        let on_cuda = self.check_devices("backprop_sigmoid", &[d_y.device(), y.device()])?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let hy = self.host_2d_f32(y, on_cuda)?;
        let out = self.cpu.backprop_sigmoid(&hdy, &hy)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn softmax(&self, x: &Floats2d, temperature: f32) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("softmax", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.softmax(&hx, temperature)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_softmax(&self, y: &Floats2d, d_y: &Floats2d, temperature: f32) -> Result<Floats2d> {
        let on_cuda = self.check_devices("backprop_softmax", &[y.device(), d_y.device()])?;
        let hy = self.host_2d_f32(y, on_cuda)?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let out = self.cpu.backprop_softmax(&hy, &hdy, temperature)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn softmax_sequences(&self, x: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("softmax_sequences", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.softmax_sequences(&hx, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_softmax_sequences(
        &self,
        d_y: &Floats2d,
        y: &Floats2d,
        lengths: &[i32],
    ) -> Result<Floats2d> {
        let on_cuda =
            self.check_devices("backprop_softmax_sequences", &[d_y.device(), y.device()])?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let hy = self.host_2d_f32(y, on_cuda)?;
        let out = self.cpu.backprop_softmax_sequences(&hdy, &hy, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn maxout(&self, x: &Floats3d) -> Result<(Floats2d, Ints2d)> {
        let on_cuda = self.ensure_my_or_host("maxout", x.device())?;
        let hx = self.host_3d_f32(x, on_cuda)?;
        let (best, which) = self.cpu.maxout(&hx)?;
        Ok((
            self.maybe_cuda_2d_f32(best, on_cuda)?,
            self.maybe_cuda_2d_i32(which, on_cuda)?,
        ))
    }

    fn backprop_maxout(&self, d_y: &Floats2d, which: &Ints2d, pieces: usize) -> Result<Floats3d> {
        let on_cuda = self.check_devices("backprop_maxout", &[d_y.device(), which.device()])?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let hw = self.host_2d_i32(which, on_cuda)?;
        let out = self.cpu.backprop_maxout(&hdy, &hw, pieces)?;
        self.maybe_cuda_3d_f32(out, on_cuda)
    }

    fn layernorm(&self, x: &Floats2d, g: &Floats1d, b: &Floats1d, eps: f32) -> Result<Floats2d> {
        let on_cuda = self.check_devices("layernorm", &[x.device(), g.device(), b.device()])?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let hg = self.host_1d_f32(g, on_cuda)?;
        let hb = self.host_1d_f32(b, on_cuda)?;
        let out = self.cpu.layernorm(&hx, &hg, &hb, eps)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_layernorm(
        &self,
        d_y: &Floats2d,
        x: &Floats2d,
        g: &Floats1d,
        eps: f32,
    ) -> Result<LayerNormGrads> {
        let on_cuda = self.check_devices(
            "backprop_layernorm",
            &[d_y.device(), x.device(), g.device()],
        )?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let hg = self.host_1d_f32(g, on_cuda)?;
        let (dx, dg, db) = self.cpu.backprop_layernorm(&hdy, &hx, &hg, eps)?;
        Ok((
            self.maybe_cuda_2d_f32(dx, on_cuda)?,
            self.maybe_cuda_1d_f32(dg, on_cuda)?,
            self.maybe_cuda_1d_f32(db, on_cuda)?,
        ))
    }

    fn add_bias_rows(&self, x: &Floats2d, b: &Floats1d) -> Result<Floats2d> {
        let on_cuda = self.check_devices("add_bias_rows", &[x.device(), b.device()])?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let hb = self.host_1d_f32(b, on_cuda)?;
        let out = self.cpu.add_bias_rows(&hx, &hb)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn sum_rows(&self, x: &Floats2d) -> Result<Floats1d> {
        let on_cuda = self.ensure_my_or_host("sum_rows", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.sum_rows(&hx)?;
        self.maybe_cuda_1d_f32(out, on_cuda)
    }

    fn apply_dropout(&self, x: &Floats2d, mask: &[f32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("apply_dropout", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.apply_dropout(&hx, mask)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn gather_add(&self, table: &Floats2d, indices: &Ints2d) -> Result<Floats2d> {
        let on_cuda = self.check_devices("gather_add", &[table.device(), indices.device()])?;
        let ht = self.host_2d_f32(table, on_cuda)?;
        let hi = self.host_2d_i32(indices, on_cuda)?;
        let out = self.cpu.gather_add(&ht, &hi)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn scatter_add(&self, table: &mut Floats2d, indices: &[i32], values: &Floats2d) -> Result<()> {
        let on_cuda = self.check_devices("scatter_add", &[table.device(), values.device()])?;
        if !on_cuda {
            return self.cpu.scatter_add(table, indices, values);
        }
        let mut ht = self.to_host_f32(table)?;
        let hv = self.to_host_f32(values)?;
        self.cpu.scatter_add(&mut ht, indices, &hv)?;
        let fresh = self.upload_f32_slice(ht.as_slice()?)?;
        table.replace_cuda_buffer(fresh)
    }

    fn seq2col(&self, seq: &Floats2d, n_w: usize, lengths: Option<&[i32]>) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("seq2col", seq.device())?;
        let hs = self.host_2d_f32(seq, on_cuda)?;
        let out = self.cpu.seq2col(&hs, n_w, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_seq2col(
        &self,
        d_y: &Floats2d,
        n_w: usize,
        lengths: Option<&[i32]>,
    ) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("backprop_seq2col", d_y.device())?;
        let hdy = self.host_2d_f32(d_y, on_cuda)?;
        let out = self.cpu.backprop_seq2col(&hdy, n_w, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn reduce_sum(&self, x: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("reduce_sum", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.reduce_sum(&hx, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_reduce_sum(&self, d_sums: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("backprop_reduce_sum", d_sums.device())?;
        let hd = self.host_2d_f32(d_sums, on_cuda)?;
        let out = self.cpu.backprop_reduce_sum(&hd, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn reduce_mean(&self, x: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("reduce_mean", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let out = self.cpu.reduce_mean(&hx, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_reduce_mean(&self, d_means: &Floats2d, lengths: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("backprop_reduce_mean", d_means.device())?;
        let hd = self.host_2d_f32(d_means, on_cuda)?;
        let out = self.cpu.backprop_reduce_mean(&hd, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn reduce_max(&self, x: &Floats2d, lengths: &[i32]) -> Result<(Floats2d, Ints2d)> {
        let on_cuda = self.ensure_my_or_host("reduce_max", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let (maxes, which) = self.cpu.reduce_max(&hx, lengths)?;
        Ok((
            self.maybe_cuda_2d_f32(maxes, on_cuda)?,
            self.maybe_cuda_2d_i32(which, on_cuda)?,
        ))
    }

    fn backprop_reduce_max(
        &self,
        d_maxes: &Floats2d,
        which: &Ints2d,
        lengths: &[i32],
    ) -> Result<Floats2d> {
        let on_cuda =
            self.check_devices("backprop_reduce_max", &[d_maxes.device(), which.device()])?;
        let hd = self.host_2d_f32(d_maxes, on_cuda)?;
        let hw = self.host_2d_i32(which, on_cuda)?;
        let out = self.cpu.backprop_reduce_max(&hd, &hw, lengths)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn reduce_first(&self, x: &Floats2d, lengths: &[i32]) -> Result<(Floats2d, Ints1d)> {
        let on_cuda = self.ensure_my_or_host("reduce_first", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let (firsts, starts_ends) = self.cpu.reduce_first(&hx, lengths)?;
        Ok((
            self.maybe_cuda_2d_f32(firsts, on_cuda)?,
            self.maybe_cuda_1d_i32(starts_ends, on_cuda)?,
        ))
    }

    fn backprop_reduce_first(&self, d_firsts: &Floats2d, starts_ends: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("backprop_reduce_first", d_firsts.device())?;
        let hd = self.host_2d_f32(d_firsts, on_cuda)?;
        let out = self.cpu.backprop_reduce_first(&hd, starts_ends)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn reduce_last(&self, x: &Floats2d, lengths: &[i32]) -> Result<(Floats2d, Ints1d)> {
        let on_cuda = self.ensure_my_or_host("reduce_last", x.device())?;
        let hx = self.host_2d_f32(x, on_cuda)?;
        let (lasts, starts_ends) = self.cpu.reduce_last(&hx, lengths)?;
        Ok((
            self.maybe_cuda_2d_f32(lasts, on_cuda)?,
            self.maybe_cuda_1d_i32(starts_ends, on_cuda)?,
        ))
    }

    fn backprop_reduce_last(&self, d_lasts: &Floats2d, starts_ends: &[i32]) -> Result<Floats2d> {
        let on_cuda = self.ensure_my_or_host("backprop_reduce_last", d_lasts.device())?;
        let hd = self.host_2d_f32(d_lasts, on_cuda)?;
        let out = self.cpu.backprop_reduce_last(&hd, starts_ends)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn pad(&self, seqs: &[Floats2d], round_to: usize) -> Result<Floats3d> {
        let devs: Vec<DeviceId> = seqs.iter().map(Floats2d::device).collect();
        let on_cuda = self.check_devices("pad", &devs)?;
        let host_seqs: Vec<Floats2d> = seqs
            .iter()
            .map(|s| self.host_2d_f32(s, on_cuda))
            .collect::<Result<Vec<_>>>()?;
        let out = self.cpu.pad(&host_seqs, round_to)?;
        self.maybe_cuda_3d_f32(out, on_cuda)
    }

    fn unpad(&self, padded: &Floats3d, lengths: &[usize]) -> Result<Vec<Floats2d>> {
        let on_cuda = self.ensure_my_or_host("unpad", padded.device())?;
        let hp = self.host_3d_f32(padded, on_cuda)?;
        let outs = self.cpu.unpad(&hp, lengths)?;
        outs.into_iter()
            .map(|m| self.maybe_cuda_2d_f32(m, on_cuda))
            .collect()
    }

    fn list2padded(&self, seqs: &[Floats2d]) -> Result<Padded<f32>> {
        let devs: Vec<DeviceId> = seqs.iter().map(Floats2d::device).collect();
        let on_cuda = self.check_devices("list2padded", &devs)?;
        let host_seqs: Vec<Floats2d> = seqs
            .iter()
            .map(|s| self.host_2d_f32(s, on_cuda))
            .collect::<Result<Vec<_>>>()?;
        let p = self.cpu.list2padded(&host_seqs)?;
        if !on_cuda {
            return Ok(p);
        }
        Padded::new(
            self.maybe_cuda_3d_f32(p.data, true)?,
            self.maybe_cuda_1d_i32(p.size_at_t, true)?,
            self.maybe_cuda_1d_i32(p.lengths, true)?,
            self.maybe_cuda_1d_i32(p.indices, true)?,
        )
    }

    fn padded2list(&self, padded: &Padded<f32>) -> Result<Vec<Floats2d>> {
        let on_cuda = self.check_devices(
            "padded2list",
            &[
                padded.data.device(),
                padded.size_at_t.device(),
                padded.lengths.device(),
                padded.indices.device(),
            ],
        )?;
        let hp = if on_cuda {
            Padded::new(
                self.host_3d_f32(&padded.data, true)?,
                self.host_1d_i32(&padded.size_at_t, true)?,
                self.host_1d_i32(&padded.lengths, true)?,
                self.host_1d_i32(&padded.indices, true)?,
            )?
        } else {
            padded.clone()
        };
        let outs = self.cpu.padded2list(&hp)?;
        outs.into_iter()
            .map(|m| self.maybe_cuda_2d_f32(m, on_cuda))
            .collect()
    }

    fn sum_state_features(
        &self,
        cached: &Floats2d,
        token_ids: &Ints2d,
        n_feats: usize,
        out_width: usize,
    ) -> Result<Floats2d> {
        let on_cuda =
            self.check_devices("sum_state_features", &[cached.device(), token_ids.device()])?;
        let hc = self.host_2d_f32(cached, on_cuda)?;
        let hi = self.host_2d_i32(token_ids, on_cuda)?;
        let out = self.cpu.sum_state_features(&hc, &hi, n_feats, out_width)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn backprop_sum_state_features(
        &self,
        d_out: &Floats2d,
        token_ids: &Ints2d,
        n_tokens: usize,
        n_feats: usize,
    ) -> Result<Floats2d> {
        let on_cuda = self.check_devices(
            "backprop_sum_state_features",
            &[d_out.device(), token_ids.device()],
        )?;
        let hd = self.host_2d_f32(d_out, on_cuda)?;
        let hi = self.host_2d_i32(token_ids, on_cuda)?;
        let out = self
            .cpu
            .backprop_sum_state_features(&hd, &hi, n_tokens, n_feats)?;
        self.maybe_cuda_2d_f32(out, on_cuda)
    }

    fn arg_max_if_true(
        &self,
        scores: &Floats2d,
        is_valid: &[Vec<bool>],
    ) -> Result<Vec<Option<usize>>> {
        let on_cuda = self.ensure_my_or_host("arg_max_if_true", scores.device())?;
        let hs = self.host_2d_f32(scores, on_cuda)?;
        self.cpu.arg_max_if_true(&hs, is_valid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{
        create_cuda_ops, cuda_device_count, is_cuda_available, prefer_gpu, require_gpu,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn cuda_ops_is_send_and_sync_and_no_driver_errors_without_panic() {
        assert_send_sync::<CudaOps>();
        assert_send_sync::<CudaBuffer<f32>>();
        assert_send_sync::<CudaBuffer<i32>>();

        // On CPU-only CI without CUDA drivers, detection and creation must never panic.
        if !is_cuda_available() {
            assert_eq!(cuda_device_count(), 0);
            assert!(matches!(CudaOps::new(0), Err(SpacyError::Tensor(_))));
            assert!(matches!(create_cuda_ops(0), Err(SpacyError::Tensor(_))));
            if !crate::ops::is_apple_accelerate_available() {
                assert!(matches!(require_gpu(0), Err(SpacyError::Tensor(_))));
                let fallback = prefer_gpu(0);
                assert_eq!(fallback.backend_kind(), BackendKind::Cpu);
                assert!(!fallback.is_accelerated());
            }
        }
    }
}
