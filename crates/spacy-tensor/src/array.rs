//! Fixed-rank arrays, dynamic `NdArray`, variable-length `Ragged` and `Padded`
//! batch containers, and opaque `TensorStorage` encapsulation (`DQ-114`).

use spacy_infra::error::{Result, SpacyError};

// DD:DQ-114 — Provide fixed-rank arrays, dynamic NdArray, Ragged/Padded containers, and opaque TensorStorage.
// DD:DQ-162 — Extend TensorStorage with opaque Send+Sync CUDA buffer variant and return SpacyError::Tensor on device host-slice access.
// DD:DQ-3 — Isolate all backend storage details behind crate-owned types.

/// Compute device identifier prepared for optional accelerator backends (`DQ-114`, `DQ-162`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DeviceId {
    /// Host CPU memory.
    #[default]
    Cpu,
    /// CUDA device identified by zero-based ordinal.
    Cuda(usize),
}

/// Private opaque backing storage isolating host/device buffer layout from public signatures (`DQ-114`, `DQ-162`).
enum TensorStorage<T> {
    Host(Vec<T>),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::CudaBuffer<T>),
}

impl<T: std::fmt::Debug> std::fmt::Debug for TensorStorage<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(data) => f.debug_tuple("Host").field(data).finish(),
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => f.debug_tuple("Cuda").field(buf).finish(),
        }
    }
}

impl<T: Clone> Clone for TensorStorage<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Host(data) => Self::Host(data.clone()),
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => Self::Cuda(buf.clone()),
        }
    }
}

impl<T: PartialEq> PartialEq for TensorStorage<T> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Host(a), Self::Host(b)) => a == b,
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => a == b,
            #[cfg(feature = "cuda")]
            _ => false,
        }
    }
}

impl<T> TensorStorage<T> {
    fn from_cpu_vec(data: Vec<T>) -> Self {
        Self::Host(data)
    }

    #[cfg(feature = "cuda")]
    fn from_cuda_buffer(buf: crate::cuda::CudaBuffer<T>) -> Self {
        Self::Cuda(buf)
    }

    fn as_slice(&self) -> Result<&[T]> {
        match self {
            Self::Host(data) => Ok(data.as_slice()),
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => Err(SpacyError::Tensor(format!(
                "cannot borrow host slice from tensor resident on {:?}; transfer explicitly to host first",
                buf.device()
            ))),
        }
    }

    fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        match self {
            Self::Host(data) => Ok(data.as_mut_slice()),
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => Err(SpacyError::Tensor(format!(
                "cannot mutably borrow host slice from tensor resident on {:?}; transfer explicitly to host first",
                buf.device()
            ))),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Host(data) => data.len(),
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => buf.len(),
        }
    }

    const fn device(&self) -> DeviceId {
        match self {
            Self::Host(_) => DeviceId::Cpu,
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => buf.device(),
        }
    }

    const fn is_host(&self) -> bool {
        matches!(self, Self::Host(_))
    }

    fn into_vec(self) -> Result<Vec<T>> {
        match self {
            Self::Host(data) => Ok(data),
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => Err(SpacyError::Tensor(format!(
                "cannot extract host Vec from tensor resident on {:?}; transfer explicitly to host first",
                buf.device()
            ))),
        }
    }

    #[cfg(feature = "cuda")]
    fn as_cuda_buffer(&self) -> Option<&crate::cuda::CudaBuffer<T>> {
        match self {
            Self::Cuda(buf) => Some(buf),
            Self::Host(_) => None,
        }
    }

    #[cfg(feature = "cuda")]
    fn as_cuda_buffer_mut(&mut self) -> Option<&mut crate::cuda::CudaBuffer<T>> {
        match self {
            Self::Cuda(buf) => Some(buf),
            Self::Host(_) => None,
        }
    }
}

/// Supported scalar element types for dynamic [`NdArray`] values and wire serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 floating-point (`"<f4"`).
    F32,
    /// 64-bit IEEE 754 floating-point (`"<f8"`).
    F64,
    /// 32-bit signed integer (`"<i4"`).
    I32,
    /// 64-bit signed integer (`"<i8"`).
    I64,
    /// 32-bit unsigned integer (`"<u4"`).
    U32,
    /// 64-bit unsigned integer (`"<u8"`).
    U64,
    /// 8-bit unsigned integer (`"|u1"`).
    U8,
    /// Boolean byte (`"|b1"`).
    Bool,
}

impl DType {
    /// Return the canonical little-endian NumPy array protocol type descriptor.
    #[must_use]
    pub const fn as_numpy_le_str(self) -> &'static str {
        match self {
            Self::F32 => "<f4",
            Self::F64 => "<f8",
            Self::I32 => "<i4",
            Self::I64 => "<i8",
            Self::U32 => "<u4",
            Self::U64 => "<u8",
            Self::U8 => "|u1",
            Self::Bool => "|b1",
        }
    }

    /// Return the byte size of a single scalar element of this type.
    #[must_use]
    pub const fn item_size(self) -> usize {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Parse a NumPy dtype string, returning `(DType, is_big_endian)`.
    pub fn parse_numpy_str(descr: &str) -> Result<(Self, bool)> {
        let (endian, rest) = if let Some(r) = descr.strip_prefix('<') {
            ('<', r)
        } else if let Some(r) = descr.strip_prefix('>') {
            ('>', r)
        } else if let Some(r) = descr.strip_prefix('|') {
            ('|', r)
        } else if let Some(r) = descr.strip_prefix('=') {
            ('=', r)
        } else {
            ('=', descr)
        };

        let is_big_endian = endian == '>';
        let dtype = match rest {
            "f4" | "float32" => Self::F32,
            "f8" | "float64" => Self::F64,
            "i4" | "int32" => Self::I32,
            "i8" | "int64" => Self::I64,
            "u4" | "uint32" => Self::U32,
            "u8" | "uint64" => Self::U64,
            "u1" | "uint8" => Self::U8,
            "b1" | "bool" => Self::Bool,
            _ => {
                return Err(SpacyError::Tensor(format!(
                    "unsupported NumPy dtype '{descr}'"
                )));
            }
        };
        Ok((dtype, is_big_endian))
    }
}

fn checked_shape_len(shape: &[usize]) -> Result<usize> {
    let mut total = 1usize;
    for &dim in shape {
        total = total.checked_mul(dim).ok_or_else(|| {
            SpacyError::Tensor(format!(
                "tensor shape {shape:?} overflows usize element count"
            ))
        })?;
    }
    Ok(total)
}

/// 1-dimensional contiguous row-major array.
#[derive(Debug, Clone, PartialEq)]
pub struct Array1d<T> {
    shape: [usize; 1],
    storage: TensorStorage<T>,
}

impl<T> Array1d<T> {
    /// Construct a 1D array from a flat vector.
    #[must_use]
    pub fn from_vec(data: Vec<T>) -> Self {
        let len = data.len();
        Self {
            shape: [len],
            storage: TensorStorage::from_cpu_vec(data),
        }
    }

    /// Construct a 1D array filled with `T::default()` values.
    #[must_use]
    pub fn zeros(len: usize) -> Self
    where
        T: Default + Clone,
    {
        Self {
            shape: [len],
            storage: TensorStorage::from_cpu_vec(vec![T::default(); len]),
        }
    }

    /// Return the array shape `[len]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 1] {
        self.shape
    }

    /// Return the number of elements along axis 0.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.shape[0]
    }

    /// Return `true` when the array has zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.shape[0] == 0
    }

    /// Return total element count.
    #[must_use]
    pub fn size(&self) -> usize {
        self.storage.len()
    }

    /// Return the backing compute device.
    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.storage.device()
    }

    /// Return `true` when this array's backing buffer resides in host CPU memory (`DQ-162`).
    #[must_use]
    pub const fn is_host(&self) -> bool {
        self.storage.is_host()
    }

    /// Borrow the contiguous host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_slice(&self) -> Result<&[T]> {
        self.storage.as_slice()
    }

    /// Mutably borrow the contiguous host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.storage.as_mut_slice()
    }

    /// Consume the array and return its underlying host `Vec<T>`, or [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn into_vec(self) -> Result<Vec<T>> {
        self.storage.into_vec()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_buffer(len: usize, buf: crate::cuda::CudaBuffer<T>) -> Result<Self> {
        if buf.len() != len {
            return Err(SpacyError::Tensor(format!(
                "Array1d CUDA buffer length {} does not match shape [{len}]",
                buf.len()
            )));
        }
        Ok(Self {
            shape: [len],
            storage: TensorStorage::from_cuda_buffer(buf),
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_buffer(&self) -> Option<&crate::cuda::CudaBuffer<T>> {
        self.storage.as_cuda_buffer()
    }
}

/// 2-dimensional contiguous row-major (C-order) array.
#[derive(Debug, Clone, PartialEq)]
pub struct Array2d<T> {
    shape: [usize; 2],
    storage: TensorStorage<T>,
}

impl<T> Array2d<T> {
    /// Construct an empty `(0, 0)` 2D array.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            shape: [0, 0],
            storage: TensorStorage::from_cpu_vec(Vec::new()),
        }
    }

    /// Construct a `(rows, cols)` 2D array filled with `T::default()`.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self>
    where
        T: Default + Clone,
    {
        let total = checked_shape_len(&[rows, cols])?;
        Ok(Self {
            shape: [rows, cols],
            storage: TensorStorage::from_cpu_vec(vec![T::default(); total]),
        })
    }

    /// Construct a `(rows, cols)` 2D array from a row-major flat vector, validating length.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        let expected = checked_shape_len(&[rows, cols])?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "Array2d shape ({rows}, {cols}) requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape: [rows, cols],
            storage: TensorStorage::from_cpu_vec(data),
        })
    }

    /// Return the array shape `[rows, cols]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Return the number of rows (axis 0).
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.shape[0]
    }

    /// Return the number of columns (axis 1).
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.shape[1]
    }

    /// Return the number of rows (matching NumPy/Thinc `len(arr)`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.shape[0]
    }

    /// Return `true` when the array contains zero elements (`rows == 0 || cols == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.shape[0] == 0 || self.shape[1] == 0
    }

    /// Return total element count (`rows * cols`).
    #[must_use]
    pub fn size(&self) -> usize {
        self.storage.len()
    }

    /// Return the backing compute device.
    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.storage.device()
    }

    /// Return `true` when this array's backing buffer resides in host CPU memory (`DQ-162`).
    #[must_use]
    pub const fn is_host(&self) -> bool {
        self.storage.is_host()
    }

    /// Borrow the contiguous row-major host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_slice(&self) -> Result<&[T]> {
        self.storage.as_slice()
    }

    /// Mutably borrow the contiguous row-major host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.storage.as_mut_slice()
    }

    /// Consume the array and return its underlying row-major host `Vec<T>`, or [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn into_vec(self) -> Result<Vec<T>> {
        self.storage.into_vec()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_buffer(
        rows: usize,
        cols: usize,
        buf: crate::cuda::CudaBuffer<T>,
    ) -> Result<Self> {
        let expected = checked_shape_len(&[rows, cols])?;
        if buf.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "Array2d CUDA buffer length {} does not match shape ({rows}, {cols})",
                buf.len()
            )));
        }
        Ok(Self {
            shape: [rows, cols],
            storage: TensorStorage::from_cuda_buffer(buf),
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_buffer(&self) -> Option<&crate::cuda::CudaBuffer<T>> {
        self.storage.as_cuda_buffer()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_buffer_mut(&mut self) -> Option<&mut crate::cuda::CudaBuffer<T>> {
        self.storage.as_cuda_buffer_mut()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn replace_cuda_buffer(&mut self, buf: crate::cuda::CudaBuffer<T>) -> Result<()> {
        let expected = checked_shape_len(&self.shape)?;
        if buf.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "Array2d CUDA buffer length {} does not match shape {:?}",
                buf.len(),
                self.shape
            )));
        }
        self.storage = TensorStorage::from_cuda_buffer(buf);
        Ok(())
    }

    /// Borrow row `index`, or `None` if `index >= nrows()` or if resident on a non-host device.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&[T]> {
        if index >= self.shape[0] {
            return None;
        }
        let cols = self.shape[1];
        let start = index.checked_mul(cols)?;
        let end = start.checked_add(cols)?;
        self.storage.as_slice().ok()?.get(start..end)
    }

    /// Mutably borrow row `index`, or `None` if `index >= nrows()` or if resident on a non-host device.
    #[must_use]
    pub fn row_mut(&mut self, index: usize) -> Option<&mut [T]> {
        if index >= self.shape[0] {
            return None;
        }
        let cols = self.shape[1];
        let start = index.checked_mul(cols)?;
        let end = start.checked_add(cols)?;
        self.storage.as_mut_slice().ok()?.get_mut(start..end)
    }

    /// Borrow contiguous rows `[start..end)` as a flat slice, or `None` if out of bounds or non-host.
    #[must_use]
    pub fn rows_slice(&self, start: usize, end: usize) -> Option<&[T]> {
        if start > end || end > self.shape[0] {
            return None;
        }
        let cols = self.shape[1];
        let byte_start = start.checked_mul(cols)?;
        let byte_end = end.checked_mul(cols)?;
        self.storage.as_slice().ok()?.get(byte_start..byte_end)
    }

    /// Copy rows `[start..end)` into a new owned `Array2d<T>`.
    pub fn slice_rows(&self, start: usize, end: usize) -> Result<Self>
    where
        T: Clone,
    {
        self.as_slice()?;
        let slice = self.rows_slice(start, end).ok_or_else(|| {
            SpacyError::Tensor(format!(
                "row slice {start}..{end} out of bounds for Array2d with {} rows",
                self.shape[0]
            ))
        })?;
        Self::from_vec(end - start, self.shape[1], slice.to_vec())
    }

    /// Resize the 2D array to `(new_rows, new_cols)`, copying the overlapping top-left region
    /// and zero-filling any expanded region.
    pub fn resized(&self, new_rows: usize, new_cols: usize) -> Result<Self>
    where
        T: Default + Clone,
    {
        self.as_slice()?;
        let mut out = Self::zeros(new_rows, new_cols)?;
        let copy_rows = self.shape[0].min(new_rows);
        let copy_cols = self.shape[1].min(new_cols);
        for r in 0..copy_rows {
            if let (Some(src), Some(dst)) = (self.row(r), out.row_mut(r)) {
                dst[..copy_cols].clone_from_slice(&src[..copy_cols]);
            }
        }
        Ok(out)
    }

    /// Horizontally concatenate `self` `(R, C1)` and `other` `(R, C2)` into `(R, C1 + C2)`.
    pub fn hstack(&self, other: &Self) -> Result<Self>
    where
        T: Clone,
    {
        self.as_slice()?;
        other.as_slice()?;
        if self.shape[0] != other.shape[0] {
            return Err(SpacyError::Tensor(format!(
                "cannot hstack Array2d shapes {:?} and {:?}: row counts differ",
                self.shape, other.shape
            )));
        }
        let rows = self.shape[0];
        let new_cols = self.shape[1].checked_add(other.shape[1]).ok_or_else(|| {
            SpacyError::Tensor(String::from("hstack column count overflows usize"))
        })?;
        let total = checked_shape_len(&[rows, new_cols])?;
        let mut data = Vec::with_capacity(total);
        for r in 0..rows {
            if let Some(left) = self.row(r) {
                data.extend_from_slice(left);
            }
            if let Some(right) = other.row(r) {
                data.extend_from_slice(right);
            }
        }
        Self::from_vec(rows, new_cols, data)
    }
}

impl<T> Default for Array2d<T> {
    fn default() -> Self {
        Self::empty()
    }
}

/// 3-dimensional contiguous row-major array.
#[derive(Debug, Clone, PartialEq)]
pub struct Array3d<T> {
    shape: [usize; 3],
    storage: TensorStorage<T>,
}

impl<T> Array3d<T> {
    /// Construct a `(d0, d1, d2)` 3D array filled with `T::default()`.
    pub fn zeros(d0: usize, d1: usize, d2: usize) -> Result<Self>
    where
        T: Default + Clone,
    {
        let total = checked_shape_len(&[d0, d1, d2])?;
        Ok(Self {
            shape: [d0, d1, d2],
            storage: TensorStorage::from_cpu_vec(vec![T::default(); total]),
        })
    }

    /// Construct a `(d0, d1, d2)` 3D array from a row-major flat vector, validating length.
    pub fn from_vec(d0: usize, d1: usize, d2: usize, data: Vec<T>) -> Result<Self> {
        let expected = checked_shape_len(&[d0, d1, d2])?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "Array3d shape ({d0}, {d1}, {d2}) requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape: [d0, d1, d2],
            storage: TensorStorage::from_cpu_vec(data),
        })
    }

    /// Return the array shape `[d0, d1, d2]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Return axis-0 length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.shape[0]
    }

    /// Return `true` when total element count is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.shape[0] == 0 || self.shape[1] == 0 || self.shape[2] == 0
    }

    /// Return total element count.
    #[must_use]
    pub fn size(&self) -> usize {
        self.storage.len()
    }

    /// Return the backing compute device.
    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.storage.device()
    }

    /// Return `true` when this array's backing buffer resides in host CPU memory (`DQ-162`).
    #[must_use]
    pub const fn is_host(&self) -> bool {
        self.storage.is_host()
    }

    /// Borrow the contiguous row-major host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_slice(&self) -> Result<&[T]> {
        self.storage.as_slice()
    }

    /// Mutably borrow the contiguous row-major host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.storage.as_mut_slice()
    }

    /// Consume the array and return its underlying host `Vec<T>`, or [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn into_vec(self) -> Result<Vec<T>> {
        self.storage.into_vec()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_buffer(
        d0: usize,
        d1: usize,
        d2: usize,
        buf: crate::cuda::CudaBuffer<T>,
    ) -> Result<Self> {
        let expected = checked_shape_len(&[d0, d1, d2])?;
        if buf.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "Array3d CUDA buffer length {} does not match shape ({d0}, {d1}, {d2})",
                buf.len()
            )));
        }
        Ok(Self {
            shape: [d0, d1, d2],
            storage: TensorStorage::from_cuda_buffer(buf),
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_buffer(&self) -> Option<&crate::cuda::CudaBuffer<T>> {
        self.storage.as_cuda_buffer()
    }
}

/// 4-dimensional contiguous row-major array.
#[derive(Debug, Clone, PartialEq)]
pub struct Array4d<T> {
    shape: [usize; 4],
    storage: TensorStorage<T>,
}

impl<T> Array4d<T> {
    /// Construct a `(d0, d1, d2, d3)` 4D array filled with `T::default()`.
    pub fn zeros(d0: usize, d1: usize, d2: usize, d3: usize) -> Result<Self>
    where
        T: Default + Clone,
    {
        let total = checked_shape_len(&[d0, d1, d2, d3])?;
        Ok(Self {
            shape: [d0, d1, d2, d3],
            storage: TensorStorage::from_cpu_vec(vec![T::default(); total]),
        })
    }

    /// Construct a `(d0, d1, d2, d3)` 4D array from a row-major flat vector, validating length.
    pub fn from_vec(d0: usize, d1: usize, d2: usize, d3: usize, data: Vec<T>) -> Result<Self> {
        let expected = checked_shape_len(&[d0, d1, d2, d3])?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "Array4d shape ({d0}, {d1}, {d2}, {d3}) requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape: [d0, d1, d2, d3],
            storage: TensorStorage::from_cpu_vec(data),
        })
    }

    /// Return the array shape `[d0, d1, d2, d3]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 4] {
        self.shape
    }

    /// Return axis-0 length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.shape[0]
    }

    /// Return `true` when total element count is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.shape[0] == 0 || self.shape[1] == 0 || self.shape[2] == 0 || self.shape[3] == 0
    }

    /// Return total element count.
    #[must_use]
    pub fn size(&self) -> usize {
        self.storage.len()
    }

    /// Return the backing compute device.
    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.storage.device()
    }

    /// Return `true` when this array's backing buffer resides in host CPU memory (`DQ-162`).
    #[must_use]
    pub const fn is_host(&self) -> bool {
        self.storage.is_host()
    }

    /// Borrow the contiguous row-major host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_slice(&self) -> Result<&[T]> {
        self.storage.as_slice()
    }

    /// Mutably borrow the contiguous row-major host slice, returning [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.storage.as_mut_slice()
    }

    /// Consume the array and return its underlying host `Vec<T>`, or [`SpacyError::Tensor`] if resident on a device (`DQ-162`).
    pub fn into_vec(self) -> Result<Vec<T>> {
        self.storage.into_vec()
    }
}

/// 1D `f32` array alias matching Thinc's `Floats1d`.
pub type Floats1d = Array1d<f32>;
/// 2D `f32` array alias matching Thinc's `Floats2d`.
pub type Floats2d = Array2d<f32>;
/// 3D `f32` array alias matching Thinc's `Floats3d`.
pub type Floats3d = Array3d<f32>;
/// 4D `f32` array alias matching Thinc's `Floats4d`.
pub type Floats4d = Array4d<f32>;

/// 1D `i32` array alias matching Thinc's `Ints1d`.
pub type Ints1d = Array1d<i32>;
/// 2D `i32` array alias matching Thinc's `Ints2d`.
pub type Ints2d = Array2d<i32>;
/// 3D `i32` array alias matching Thinc's `Ints3d`.
pub type Ints3d = Array3d<i32>;
/// 4D `i32` array alias matching Thinc's `Ints4d`.
pub type Ints4d = Array4d<i32>;

/// 2D `u64` array alias matching Thinc/spaCy token attribute feature matrices.
pub type Uints2d = Array2d<u64>;

/// Variable-length sequence batch stored contiguously without padding (`thinc.types.Ragged`).
#[derive(Debug, Clone, PartialEq)]
pub struct Ragged<T> {
    /// Flattened sequence rows of shape `(sum(lengths), width)`.
    pub data: Array2d<T>,
    /// Sequence lengths (`i32`, matching Thinc `Ints1d`).
    pub lengths: Ints1d,
    /// Trailing feature dimensions beyond axis 0 (e.g. `[width]`).
    pub data_shape: Vec<usize>,
}

impl<T> Ragged<T> {
    /// Construct a validated [`Ragged`] batch, ensuring non-negative lengths whose sum matches `data.nrows()`.
    pub fn new(data: Array2d<T>, lengths: Ints1d) -> Result<Self> {
        let mut total = 0usize;
        for &len in lengths.as_slice()? {
            let u = usize::try_from(len).map_err(|_| {
                SpacyError::Tensor(format!("Ragged length must be non-negative, got {len}"))
            })?;
            total = total.checked_add(u).ok_or_else(|| {
                SpacyError::Tensor(String::from("Ragged total sequence length overflows usize"))
            })?;
        }
        if total != data.nrows() {
            return Err(SpacyError::Tensor(format!(
                "Ragged sum(lengths)={total} does not match data.nrows()={}",
                data.nrows()
            )));
        }
        let data_shape = vec![data.ncols()];
        Ok(Self {
            data,
            lengths,
            data_shape,
        })
    }

    /// Return the number of sequences in the batch.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Return `true` if there are zero sequences.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// Compute prefix-sum boundaries `starts_ends` of length `len() + 1` matching Thinc's `_get_starts_ends`.
    pub fn starts_ends(&self) -> Result<Ints1d> {
        let mut out = Vec::with_capacity(self.lengths.len() + 1);
        let mut acc: i32 = 0;
        out.push(0);
        for &len in self.lengths.as_slice()? {
            acc = acc.checked_add(len).ok_or_else(|| {
                SpacyError::Tensor(String::from("Ragged starts_ends prefix sum overflows i32"))
            })?;
            out.push(acc);
        }
        Ok(Ints1d::from_vec(out))
    }
}

/// Padded sequence batch sorted by decreasing length (`thinc.types.Padded`).
#[derive(Debug, Clone, PartialEq)]
pub struct Padded<T> {
    /// Padded tensor of shape `(step, batch, width)`.
    pub data: Array3d<T>,
    /// Active batch size at each timestep (`len == step`).
    pub size_at_t: Ints1d,
    /// Original sequence lengths sorted descending (`len == batch`).
    pub lengths: Ints1d,
    /// Mapping back to original unsorted batch positions (`len == batch`).
    pub indices: Ints1d,
}

impl<T> Padded<T> {
    /// Construct a validated [`Padded`] batch verifying alignment between `data`, `size_at_t`, `lengths`, and `indices`.
    pub fn new(
        data: Array3d<T>,
        size_at_t: Ints1d,
        lengths: Ints1d,
        indices: Ints1d,
    ) -> Result<Self> {
        let [steps, batch, _width] = data.shape();
        if size_at_t.len() != steps {
            return Err(SpacyError::Tensor(format!(
                "Padded size_at_t length {} does not match data steps {steps}",
                size_at_t.len()
            )));
        }
        if lengths.len() != batch {
            return Err(SpacyError::Tensor(format!(
                "Padded lengths len {} does not match data batch {batch}",
                lengths.len()
            )));
        }
        if indices.len() != batch {
            return Err(SpacyError::Tensor(format!(
                "Padded indices len {} does not match data batch {batch}",
                indices.len()
            )));
        }
        Ok(Self {
            data,
            size_at_t,
            lengths,
            indices,
        })
    }

    /// Return the batch size (`lengths.len()`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Return `true` when the batch contains zero sequences.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
enum NdData {
    F32(TensorStorage<f32>),
    F64(TensorStorage<f64>),
    I32(TensorStorage<i32>),
    I64(TensorStorage<i64>),
    U32(TensorStorage<u32>),
    U64(TensorStorage<u64>),
    U8(TensorStorage<u8>),
    Bool(TensorStorage<bool>),
}

/// Dynamic-rank, runtime-typed N-dimensional array for `msgpack_numpy` and generic serialization (`DQ-114`).
#[derive(Debug, Clone, PartialEq)]
pub struct NdArray {
    shape: Vec<usize>,
    data: NdData,
}

impl NdArray {
    /// Construct a dynamic `f32` array validating `shape` against `data.len()`.
    pub fn from_f32(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray f32 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::F32(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `f64` array validating `shape` against `data.len()`.
    pub fn from_f64(shape: Vec<usize>, data: Vec<f64>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray f64 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::F64(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `i32` array validating `shape` against `data.len()`.
    pub fn from_i32(shape: Vec<usize>, data: Vec<i32>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray i32 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::I32(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `i64` array validating `shape` against `data.len()`.
    pub fn from_i64(shape: Vec<usize>, data: Vec<i64>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray i64 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::I64(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `u32` array validating `shape` against `data.len()`.
    pub fn from_u32(shape: Vec<usize>, data: Vec<u32>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray u32 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::U32(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `u64` array validating `shape` against `data.len()`.
    pub fn from_u64(shape: Vec<usize>, data: Vec<u64>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray u64 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::U64(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `u8` array validating `shape` against `data.len()`.
    pub fn from_u8(shape: Vec<usize>, data: Vec<u8>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray u8 shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::U8(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Construct a dynamic `bool` array validating `shape` against `data.len()`.
    pub fn from_bool(shape: Vec<usize>, data: Vec<bool>) -> Result<Self> {
        let expected = checked_shape_len(&shape)?;
        if data.len() != expected {
            return Err(SpacyError::Tensor(format!(
                "NdArray bool shape {shape:?} requires {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: NdData::Bool(TensorStorage::from_cpu_vec(data)),
        })
    }

    /// Return the element [`DType`].
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match &self.data {
            NdData::F32(_) => DType::F32,
            NdData::F64(_) => DType::F64,
            NdData::I32(_) => DType::I32,
            NdData::I64(_) => DType::I64,
            NdData::U32(_) => DType::U32,
            NdData::U64(_) => DType::U64,
            NdData::U8(_) => DType::U8,
            NdData::Bool(_) => DType::Bool,
        }
    }

    /// Return the array shape slice.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the number of dimensions (`shape().len()`).
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Return the total number of elements.
    #[must_use]
    pub fn size(&self) -> usize {
        match &self.data {
            NdData::F32(s) => s.len(),
            NdData::F64(s) => s.len(),
            NdData::I32(s) => s.len(),
            NdData::I64(s) => s.len(),
            NdData::U32(s) => s.len(),
            NdData::U64(s) => s.len(),
            NdData::U8(s) => s.len(),
            NdData::Bool(s) => s.len(),
        }
    }

    /// Return `true` when the array has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// Return the compute device.
    #[must_use]
    pub const fn device(&self) -> DeviceId {
        match &self.data {
            NdData::F32(s) => s.device(),
            NdData::F64(s) => s.device(),
            NdData::I32(s) => s.device(),
            NdData::I64(s) => s.device(),
            NdData::U32(s) => s.device(),
            NdData::U64(s) => s.device(),
            NdData::U8(s) => s.device(),
            NdData::Bool(s) => s.device(),
        }
    }

    /// Return `true` when the array's backing buffer resides in host CPU memory (`DQ-162`).
    #[must_use]
    pub const fn is_host(&self) -> bool {
        matches!(self.device(), DeviceId::Cpu)
    }

    /// Borrow elements as `&[f32]` if `dtype() == DType::F32` and host-resident.
    #[must_use]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match &self.data {
            NdData::F32(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Mutably borrow elements as `&mut [f32]` if `dtype() == DType::F32` and host-resident.
    #[must_use]
    pub fn as_f32_slice_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.data {
            NdData::F32(s) => s.as_mut_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[f64]` if `dtype() == DType::F64` and host-resident.
    #[must_use]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match &self.data {
            NdData::F64(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[i32]` if `dtype() == DType::I32` and host-resident.
    #[must_use]
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match &self.data {
            NdData::I32(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[i64]` if `dtype() == DType::I64` and host-resident.
    #[must_use]
    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match &self.data {
            NdData::I64(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[u32]` if `dtype() == DType::U32` and host-resident.
    #[must_use]
    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match &self.data {
            NdData::U32(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[u64]` if `dtype() == DType::U64` and host-resident.
    #[must_use]
    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match &self.data {
            NdData::U64(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[u8]` if `dtype() == DType::U8` and host-resident.
    #[must_use]
    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match &self.data {
            NdData::U8(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Borrow elements as `&[bool]` if `dtype() == DType::Bool` and host-resident.
    #[must_use]
    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match &self.data {
            NdData::Bool(s) => s.as_slice().ok(),
            _ => None,
        }
    }

    /// Encode raw elements as contiguous little-endian bytes, rejecting device-resident buffers.
    pub(crate) fn to_le_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.size().saturating_mul(self.dtype().item_size()));
        match &self.data {
            NdData::F32(s) => {
                for &v in s.as_slice()? {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            NdData::F64(s) => {
                for &v in s.as_slice()? {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            NdData::I32(s) => {
                for &v in s.as_slice()? {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            NdData::I64(s) => {
                for &v in s.as_slice()? {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            NdData::U32(s) => {
                for &v in s.as_slice()? {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            NdData::U64(s) => {
                for &v in s.as_slice()? {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            NdData::U8(s) => {
                out.extend_from_slice(s.as_slice()?);
            }
            NdData::Bool(s) => {
                for &v in s.as_slice()? {
                    out.push(u8::from(v));
                }
            }
        }
        Ok(out)
    }

    /// Decode raw contiguous bytes using the given `dtype`, endianness flag, and `shape`.
    pub(crate) fn from_raw_bytes(
        dtype: DType,
        is_big_endian: bool,
        shape: Vec<usize>,
        raw: &[u8],
    ) -> Result<Self> {
        let elem_count = checked_shape_len(&shape)?;
        let expected_bytes = elem_count.checked_mul(dtype.item_size()).ok_or_else(|| {
            SpacyError::Tensor(format!("byte length overflow for shape {shape:?}"))
        })?;
        if raw.len() != expected_bytes {
            return Err(SpacyError::Tensor(format!(
                "raw byte length mismatch for {dtype:?} shape {shape:?}: expected {expected_bytes} bytes, got {}",
                raw.len()
            )));
        }

        match dtype {
            DType::F32 => {
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in raw.chunks_exact(4) {
                    let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    vals.push(if is_big_endian {
                        f32::from_be_bytes(arr)
                    } else {
                        f32::from_le_bytes(arr)
                    });
                }
                Self::from_f32(shape, vals)
            }
            DType::F64 => {
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in raw.chunks_exact(8) {
                    let arr = [
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ];
                    vals.push(if is_big_endian {
                        f64::from_be_bytes(arr)
                    } else {
                        f64::from_le_bytes(arr)
                    });
                }
                Self::from_f64(shape, vals)
            }
            DType::I32 => {
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in raw.chunks_exact(4) {
                    let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    vals.push(if is_big_endian {
                        i32::from_be_bytes(arr)
                    } else {
                        i32::from_le_bytes(arr)
                    });
                }
                Self::from_i32(shape, vals)
            }
            DType::I64 => {
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in raw.chunks_exact(8) {
                    let arr = [
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ];
                    vals.push(if is_big_endian {
                        i64::from_be_bytes(arr)
                    } else {
                        i64::from_le_bytes(arr)
                    });
                }
                Self::from_i64(shape, vals)
            }
            DType::U32 => {
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in raw.chunks_exact(4) {
                    let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    vals.push(if is_big_endian {
                        u32::from_be_bytes(arr)
                    } else {
                        u32::from_le_bytes(arr)
                    });
                }
                Self::from_u32(shape, vals)
            }
            DType::U64 => {
                let mut vals = Vec::with_capacity(elem_count);
                for chunk in raw.chunks_exact(8) {
                    let arr = [
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ];
                    vals.push(if is_big_endian {
                        u64::from_be_bytes(arr)
                    } else {
                        u64::from_le_bytes(arr)
                    });
                }
                Self::from_u64(shape, vals)
            }
            DType::U8 => Self::from_u8(shape, raw.to_vec()),
            DType::Bool => Self::from_bool(shape, raw.iter().map(|&b| b != 0).collect()),
        }
    }
}

impl From<Floats1d> for NdArray {
    fn from(value: Floats1d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::F32(value.storage),
        }
    }
}

impl From<Floats2d> for NdArray {
    fn from(value: Floats2d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::F32(value.storage),
        }
    }
}

impl From<Floats3d> for NdArray {
    fn from(value: Floats3d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::F32(value.storage),
        }
    }
}

impl From<Floats4d> for NdArray {
    fn from(value: Floats4d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::F32(value.storage),
        }
    }
}

impl From<Ints1d> for NdArray {
    fn from(value: Ints1d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::I32(value.storage),
        }
    }
}

impl From<Ints2d> for NdArray {
    fn from(value: Ints2d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::I32(value.storage),
        }
    }
}

impl From<Uints2d> for NdArray {
    fn from(value: Uints2d) -> Self {
        let shape = value.shape().to_vec();
        Self {
            shape,
            data: NdData::U64(value.storage),
        }
    }
}

impl TryFrom<NdArray> for Floats1d {
    type Error = SpacyError;

    fn try_from(value: NdArray) -> Result<Self> {
        if value.shape.len() != 1 {
            return Err(SpacyError::Tensor(format!(
                "expected 1D f32 NdArray, got shape {:?}",
                value.shape
            )));
        }
        match value.data {
            NdData::F32(storage) => Ok(Self {
                shape: [value.shape[0]],
                storage,
            }),
            _ => Err(SpacyError::Tensor(format!(
                "expected DType::F32, got {:?}",
                value.dtype()
            ))),
        }
    }
}

impl TryFrom<NdArray> for Floats2d {
    type Error = SpacyError;

    fn try_from(value: NdArray) -> Result<Self> {
        if value.shape.len() != 2 {
            return Err(SpacyError::Tensor(format!(
                "expected 2D f32 NdArray, got shape {:?}",
                value.shape
            )));
        }
        match value.data {
            NdData::F32(storage) => Ok(Self {
                shape: [value.shape[0], value.shape[1]],
                storage,
            }),
            _ => Err(SpacyError::Tensor(format!(
                "expected DType::F32, got {:?}",
                value.dtype()
            ))),
        }
    }
}

impl TryFrom<NdArray> for Floats3d {
    type Error = SpacyError;

    fn try_from(value: NdArray) -> Result<Self> {
        if value.shape.len() != 3 {
            return Err(SpacyError::Tensor(format!(
                "expected 3D f32 NdArray, got shape {:?}",
                value.shape
            )));
        }
        match value.data {
            NdData::F32(storage) => Ok(Self {
                shape: [value.shape[0], value.shape[1], value.shape[2]],
                storage,
            }),
            _ => Err(SpacyError::Tensor(format!(
                "expected DType::F32, got {:?}",
                value.dtype()
            ))),
        }
    }
}

impl TryFrom<NdArray> for Floats4d {
    type Error = SpacyError;

    fn try_from(value: NdArray) -> Result<Self> {
        if value.shape.len() != 4 {
            return Err(SpacyError::Tensor(format!(
                "expected 4D f32 NdArray, got shape {:?}",
                value.shape
            )));
        }
        match value.data {
            NdData::F32(storage) => Ok(Self {
                shape: [
                    value.shape[0],
                    value.shape[1],
                    value.shape[2],
                    value.shape[3],
                ],
                storage,
            }),
            _ => Err(SpacyError::Tensor(format!(
                "expected DType::F32, got {:?}",
                value.dtype()
            ))),
        }
    }
}

impl TryFrom<NdArray> for Ints1d {
    type Error = SpacyError;

    fn try_from(value: NdArray) -> Result<Self> {
        if value.shape.len() != 1 {
            return Err(SpacyError::Tensor(format!(
                "expected 1D i32 NdArray, got shape {:?}",
                value.shape
            )));
        }
        match value.data {
            NdData::I32(storage) => Ok(Self {
                shape: [value.shape[0]],
                storage,
            }),
            _ => Err(SpacyError::Tensor(format!(
                "expected DType::I32, got {:?}",
                value.dtype()
            ))),
        }
    }
}

impl TryFrom<NdArray> for Uints2d {
    type Error = SpacyError;

    fn try_from(value: NdArray) -> Result<Self> {
        if value.shape.len() != 2 {
            return Err(SpacyError::Tensor(format!(
                "expected 2D u64 NdArray, got shape {:?}",
                value.shape
            )));
        }
        match value.data {
            NdData::U64(storage) => Ok(Self {
                shape: [value.shape[0], value.shape[1]],
                storage,
            }),
            _ => Err(SpacyError::Tensor(format!(
                "expected DType::U64, got {:?}",
                value.dtype()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn array_types_satisfy_send_and_sync() {
        assert_send_sync::<DeviceId>();
        assert_send_sync::<DType>();
        assert_send_sync::<Floats1d>();
        assert_send_sync::<Floats2d>();
        assert_send_sync::<Floats3d>();
        assert_send_sync::<Floats4d>();
        assert_send_sync::<Ints1d>();
        assert_send_sync::<Uints2d>();
        assert_send_sync::<NdArray>();
        assert_send_sync::<Ragged<f32>>();
        assert_send_sync::<Padded<f32>>();
    }

    #[test]
    fn fixed_rank_and_ndarray_conversions_and_validation() {
        let a2 = Floats2d::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(a2.shape(), [2, 3]);
        assert_eq!(a2.row(1), Some(&[4.0, 5.0, 6.0][..]));
        assert_eq!(a2.device(), DeviceId::Cpu);
        assert!(a2.is_host());

        let b2 = Floats2d::from_vec(2, 1, vec![7.0, 8.0]).unwrap();
        let stacked = a2.hstack(&b2).unwrap();
        assert_eq!(stacked.shape(), [2, 4]);
        assert_eq!(stacked.row(0), Some(&[1.0, 2.0, 3.0, 7.0][..]));

        let nd: NdArray = a2.clone().into();
        assert_eq!(nd.dtype(), DType::F32);
        assert_eq!(nd.shape(), &[2, 3]);
        let back = Floats2d::try_from(nd.clone()).unwrap();
        assert_eq!(back, a2);
        assert!(matches!(Floats1d::try_from(nd), Err(SpacyError::Tensor(_))));

        assert!(matches!(
            Floats2d::from_vec(2, 2, vec![1.0, 2.0, 3.0]),
            Err(SpacyError::Tensor(_))
        ));
    }

    #[test]
    fn ragged_and_padded_validate_shapes_and_compute_starts_ends() {
        let data = Floats2d::zeros(5, 4).unwrap();
        let lengths = Ints1d::from_vec(vec![2, 0, 3]);
        let ragged = Ragged::new(data, lengths).unwrap();
        assert_eq!(ragged.len(), 3);
        assert_eq!(
            ragged.starts_ends().unwrap().as_slice().unwrap(),
            &[0, 2, 2, 5]
        );

        let bad_ragged = Ragged::new(Floats2d::zeros(4, 2).unwrap(), Ints1d::from_vec(vec![2, 3]));
        assert!(matches!(bad_ragged, Err(SpacyError::Tensor(_))));

        let pad_data = Floats3d::zeros(3, 2, 4).unwrap();
        let padded = Padded::new(
            pad_data,
            Ints1d::from_vec(vec![2, 2, 1]),
            Ints1d::from_vec(vec![3, 2]),
            Ints1d::from_vec(vec![1, 0]),
        )
        .unwrap();
        assert_eq!(padded.len(), 2);
        assert!(!padded.is_empty());
    }
}
