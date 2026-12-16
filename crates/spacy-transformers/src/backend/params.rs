//! Separated immutable inference views ([`TrfEvalParams`]) and mutable training parameter
//! storage ([`TrfVarStore`]) with deterministic `safetensors` I/O (`DQ-284`, `DQ-285`).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use safetensors::tensor::{SafeTensors, View};
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats1d, Floats2d};

use crate::backend::convert::{floats1d_to_tensor, floats2d_to_tensor};
use crate::backend::device::{TrfDType, TrfDevice, TrfTensor};
use crate::error::map_candle_err;
use crate::error::map_safetensors_err;

// DD:DQ-285 — Separate lock-free Send+Sync inference parameter views from mutable VarMap training storage with deterministic safetensors I/O.
// DD:DQ-350 — Enforce 100 MiB safetensors metadata header cap, pickle extension/magic rejection, and non-finite float rejection consistently.

/// Maximum `safetensors` JSON metadata header size accepted by loaders (100 MiB, `DQ-350`).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

struct RawTensorView {
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for RawTensorView {
    fn dtype(&self) -> safetensors::Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed && fs::remove_file(&self.path).is_err() {
            // Best-effort cleanup during error unwind; primary error is already propagating.
        }
    }
}

/// Summary report returned when loading tensors into [`TrfVarStore`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoadReport {
    /// Parameter keys loaded in deterministic lexicographical order.
    pub loaded_keys: Vec<String>,
    /// Store keys absent from the source checkpoint.
    pub missing_keys: Vec<String>,
    /// Source checkpoint keys absent from the target store.
    pub unexpected_keys: Vec<String>,
}

impl LoadReport {
    /// Return `true` if every key matched with zero missing or unexpected entries.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.missing_keys.is_empty() && self.unexpected_keys.is_empty()
    }
}

/// Lock-free immutable parameter snapshot for concurrent `&self` inference (`Send + Sync`).
#[derive(Debug, Clone)]
pub struct TrfEvalParams {
    tensors: Arc<BTreeMap<String, TrfTensor>>,
    device: TrfDevice,
}

impl TrfEvalParams {
    /// Look up a detached parameter tensor by name without acquiring any lock.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TrfTensor> {
        self.tensors.get(name)
    }

    /// Return the number of stored parameters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Return `true` when no parameters are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Return all parameter names in deterministic sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    /// Return the device hosting these tensors.
    #[must_use]
    pub const fn device(&self) -> TrfDevice {
        self.device
    }

    /// Serialize this immutable parameter view into deterministic `safetensors` bytes.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        serialize_tensor_map_safetensors(&self.tensors)
    }
}

/// Opaque mutable parameter store for training wrapping `candle_nn::VarMap` (`Send + Sync`).
///
/// Use [`TrfVarStore::eval_view`] to freeze an immutable, lock-free [`TrfEvalParams`] snapshot
/// for multi-threaded inference.
#[derive(Clone)]
pub struct TrfVarStore {
    varmap: candle_nn::VarMap,
    device: TrfDevice,
}

impl std::fmt::Debug for TrfVarStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // DD:DQ-347 — Match explicitly instead of unwrap_or_default in production Debug formatting.
        let mut ds = f.debug_struct("TrfVarStore");
        ds.field("device", &self.device);
        match self.param_names() {
            Ok(names) => {
                ds.field("param_names", &names);
            }
            Err(_) => {
                ds.field("param_names", &"<poisoned>");
            }
        }
        ds.finish()
    }
}

impl TrfVarStore {
    /// Create an empty [`TrfVarStore`] targeting `device`.
    #[must_use]
    pub fn new(device: TrfDevice) -> Self {
        Self {
            varmap: candle_nn::VarMap::new(),
            device,
        }
    }

    /// Return the compute device configured for this store.
    #[must_use]
    pub const fn device(&self) -> TrfDevice {
        self.device
    }

    /// Return all parameter names in deterministic sorted order.
    pub fn param_names(&self) -> Result<Vec<String>> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        let mut names: Vec<String> = guard.keys().cloned().collect();
        names.sort();
        Ok(names)
    }

    /// Return the number of registered trainable variables.
    pub fn len(&self) -> Result<usize> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        Ok(guard.len())
    }

    /// Return `true` if no variables are registered.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Return whether a variable named `name` exists in this store.
    pub fn contains(&self, name: &str) -> Result<bool> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        Ok(guard.contains_key(name))
    }

    /// Register a new trainable variable from a validated [`TrfTensor`], rejecting duplicates and NaN/Inf.
    pub fn insert_tensor(&self, name: &str, tensor: &TrfTensor) -> Result<TrfTensor> {
        validate_param_name(name)?;
        if !tensor.is_all_finite()? {
            return Err(SpacyError::Tensor(format!(
                "cannot register parameter '{name}' containing non-finite values"
            )));
        }
        let var = candle_core::Var::from_tensor(tensor.inner())
            .map_err(|err| map_candle_err("create Var in TrfVarStore", err))?;
        let attached = TrfTensor::from_candle(var.as_tensor().clone());
        let mut guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        if guard.contains_key(name) {
            return Err(SpacyError::InvalidInput(format!(
                "parameter '{name}' is already registered in TrfVarStore"
            )));
        }
        guard.insert(name.to_string(), var);
        Ok(attached)
    }

    /// Register a new trainable 1D parameter from [`Floats1d`].
    pub fn insert_floats1d(&self, name: &str, arr: &Floats1d) -> Result<TrfTensor> {
        let tensor = floats1d_to_tensor(arr, self.device)?;
        self.insert_tensor(name, &tensor)
    }

    /// Register a new trainable 2D parameter from [`Floats2d`].
    pub fn insert_floats2d(&self, name: &str, arr: &Floats2d) -> Result<TrfTensor> {
        let tensor = floats2d_to_tensor(arr, self.device)?;
        self.insert_tensor(name, &tensor)
    }

    /// Retrieve an autograd-attached tensor handle for parameter `name` (for training forward passes).
    pub fn get_train_tensor(&self, name: &str) -> Result<TrfTensor> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        let var = guard.get(name).ok_or_else(|| {
            SpacyError::Tensor(format!("parameter '{name}' not found in TrfVarStore"))
        })?;
        Ok(TrfTensor::from_candle(var.as_tensor().clone()))
    }

    /// Retrieve an independent detached tensor copy for parameter `name`.
    pub fn get_detached_tensor(&self, name: &str) -> Result<TrfTensor> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        let var = guard.get(name).ok_or_else(|| {
            SpacyError::Tensor(format!("parameter '{name}' not found in TrfVarStore"))
        })?;
        let copied = var
            .as_detached_tensor()
            .copy()
            .map_err(|err| map_candle_err("copy detached tensor from TrfVarStore", err))?;
        Ok(TrfTensor::from_candle(copied))
    }

    /// Replace the value of parameter `name` after validating shape, dtype, and finiteness.
    pub fn set_tensor(&self, name: &str, value: &TrfTensor) -> Result<()> {
        if !value.is_all_finite()? {
            return Err(SpacyError::Tensor(format!(
                "refusing to assign non-finite tensor to parameter '{name}'"
            )));
        }
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        let var = guard.get(name).ok_or_else(|| {
            SpacyError::Tensor(format!("parameter '{name}' not found in TrfVarStore"))
        })?;
        if var.dims() != value.inner().dims() {
            return Err(SpacyError::Tensor(format!(
                "parameter '{name}' shape mismatch: expected {:?}, got {:?}",
                var.dims(),
                value.inner().dims()
            )));
        }
        if var.dtype() != value.inner().dtype() {
            return Err(SpacyError::Tensor(format!(
                "parameter '{name}' dtype mismatch: expected {:?}, got {:?}",
                var.dtype(),
                value.inner().dtype()
            )));
        }
        let detached = value
            .inner()
            .detach()
            .copy()
            .map_err(|err| map_candle_err("copy tensor for TrfVarStore update", err))?;
        var.set(&detached)
            .map_err(|err| map_candle_err("update Var in TrfVarStore", err))
    }

    /// Snapshot all variables into a lock-free immutable [`TrfEvalParams`] view for `&self` inference.
    pub fn eval_view(&self) -> Result<TrfEvalParams> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        let mut map = BTreeMap::new();
        for (k, v) in guard.iter() {
            let copied = v
                .as_detached_tensor()
                .copy()
                .map_err(|err| map_candle_err("snapshot Var into TrfEvalParams", err))?;
            map.insert(k.clone(), TrfTensor::from_candle(copied));
        }
        Ok(TrfEvalParams {
            tensors: Arc::new(map),
            device: self.device,
        })
    }

    /// Return deterministic sorted `(name, Var)` snapshots for internal VJP and optimizer steps.
    pub(crate) fn sorted_vars(&self) -> Result<Vec<(String, candle_core::Var)>> {
        let guard = self.varmap.data().lock().map_err(|_| {
            SpacyError::Internal(String::from("TrfVarStore internal mutex poisoned"))
        })?;
        let mut entries: Vec<(String, candle_core::Var)> =
            guard.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(entries)
    }

    /// Serialize all parameters in deterministic sorted order into `safetensors` bytes.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        let eval = self.eval_view()?;
        eval.to_safetensors_bytes()
    }

    /// Construct a fresh [`TrfVarStore`] populated from `safetensors` bytes.
    pub fn from_safetensors_bytes(bytes: &[u8], device: TrfDevice) -> Result<Self> {
        let loaded = deserialize_tensor_map_safetensors(bytes, device)?;
        let store = Self::new(device);
        for (name, tensor) in loaded {
            store.insert_tensor(&name, &tensor)?;
        }
        Ok(store)
    }

    /// Atomically load `safetensors` bytes into existing parameters of this store.
    ///
    /// Pre-validates all keys, shapes, dtypes, and finiteness before mutating any variable.
    pub fn load_safetensors_bytes(&self, bytes: &[u8], strict: bool) -> Result<LoadReport> {
        let loaded = deserialize_tensor_map_safetensors(bytes, self.device)?;
        let vars = self.sorted_vars()?;

        let mut loaded_keys = Vec::new();
        let mut missing_keys = Vec::new();
        let mut unexpected_keys = Vec::new();
        let mut staged: Vec<(candle_core::Var, TrfTensor)> = Vec::new();

        let existing_names: std::collections::BTreeSet<&str> =
            vars.iter().map(|(k, _)| k.as_str()).collect();

        for (key, var) in &vars {
            match loaded.get(key) {
                Some(src) => {
                    if var.dims() != src.inner().dims() {
                        return Err(SpacyError::Tensor(format!(
                            "parameter '{key}' shape mismatch: expected {:?}, got {:?}",
                            var.dims(),
                            src.inner().dims()
                        )));
                    }
                    if var.dtype() != src.inner().dtype() {
                        return Err(SpacyError::Tensor(format!(
                            "parameter '{key}' dtype mismatch: expected {:?}, got {:?}",
                            var.dtype(),
                            src.inner().dtype()
                        )));
                    }
                    loaded_keys.push(key.clone());
                    staged.push((var.clone(), src.detach()));
                }
                None => missing_keys.push(key.clone()),
            }
        }

        for key in loaded.keys() {
            if !existing_names.contains(key.as_str()) {
                unexpected_keys.push(key.clone());
            }
        }

        if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
            return Err(SpacyError::Serialization {
                format: "safetensors",
                message: format!(
                    "strict safetensors load failed (missing: [{}], unexpected: [{}])",
                    missing_keys.join(", "),
                    unexpected_keys.join(", ")
                ),
            });
        }

        for (var, val) in staged {
            var.set(val.inner())
                .map_err(|err| map_candle_err("commit safetensors weight", err))?;
        }

        Ok(LoadReport {
            loaded_keys,
            missing_keys,
            unexpected_keys,
        })
    }

    /// Persist all parameters atomically to a `.safetensors` file on disk.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_safetensors_bytes()?;
        write_bytes_atomically(path.as_ref(), &bytes)
    }

    /// Load a `.safetensors` file from disk into existing parameters of this store.
    pub fn load_safetensors(&self, path: impl AsRef<Path>, strict: bool) -> Result<LoadReport> {
        let path = path.as_ref();
        crate::encoders::loader::reject_pickle_extension(path)?;
        let bytes = fs::read(path)?;
        self.load_safetensors_bytes(&bytes, strict)
    }

    /// Construct a fresh [`TrfVarStore`] from a `.safetensors` file on disk.
    pub fn from_safetensors_file(path: impl AsRef<Path>, device: TrfDevice) -> Result<Self> {
        let path = path.as_ref();
        crate::encoders::loader::reject_pickle_extension(path)?;
        let bytes = fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, device)
    }
}

fn validate_param_name(name: &str) -> Result<()> {
    if name.trim().is_empty()
        || name.starts_with('.')
        || name.ends_with('.')
        || name.contains("..")
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(SpacyError::InvalidInput(format!(
            "invalid parameter name '{name}'"
        )));
    }
    Ok(())
}

fn serialize_tensor_map_safetensors(tensors: &BTreeMap<String, TrfTensor>) -> Result<Vec<u8>> {
    let mut prepared: Vec<(String, RawTensorView)> = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        if !tensor.is_all_finite()? {
            return Err(SpacyError::Tensor(format!(
                "refusing to serialize non-finite parameter '{name}'"
            )));
        }
        let dtype = tensor.dtype()?.to_safetensors();
        let shape = tensor.shape();
        let data = tensor.to_raw_le_bytes()?;
        prepared.push((name.clone(), RawTensorView { dtype, shape, data }));
    }
    let meta: HashMap<String, String> = HashMap::from([(
        String::from("format"),
        String::from("spacy-transformers-v1"),
    )]);
    safetensors::serialize(prepared, Some(meta))
        .map_err(|err| map_safetensors_err("serialize safetensors", err))
}

/// Validate raw `safetensors` framing before deserialization: non-empty, not ZIP/pickle magic,
/// 8-byte little-endian header prefix present, and declared header size within
/// [`MAX_SAFETENSORS_HEADER_BYTES`] (`DQ-350`).
pub(crate) fn validate_safetensors_header(bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: String::from("safetensors payload is empty"),
        });
    }
    if bytes.len() >= 2 && (bytes[0..2] == *b"PK" || bytes[0] == 0x80) {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: String::from(
                "refusing to deserialize pickle/ZIP binary payload as safetensors",
            ),
        });
    }
    if bytes.len() < 8 {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: format!(
                "safetensors payload too short ({} bytes; minimum 8-byte header length required)",
                bytes.len()
            ),
        });
    }
    let header_len_bytes: [u8; 8] = bytes[0..8]
        .try_into()
        .map_err(|_| SpacyError::Internal(String::from("8-byte header slice conversion failed")))?;
    let header_len = u64::from_le_bytes(header_len_bytes);
    if header_len == 0 {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: String::from("safetensors metadata header length must be > 0"),
        });
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(SpacyError::Serialization {
            format: "safetensors",
            message: format!(
                "safetensors metadata header length {header_len} exceeds maximum limit of {MAX_SAFETENSORS_HEADER_BYTES} bytes"
            ),
        });
    }
    Ok(())
}

/// Reject non-finite IEEE-754 `F16` / `BF16` bit patterns explicitly when encountered (`DQ-350`).
pub(crate) fn validate_half_float_bytes_finite(
    dtype: safetensors::Dtype,
    data: &[u8],
    name: &str,
) -> Result<()> {
    match dtype {
        safetensors::Dtype::F16 => {
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if (bits & 0x7C00) == 0x7C00 {
                    return Err(SpacyError::Tensor(format!(
                        "non-finite F16 value (0x{bits:04x}) in safetensors tensor '{name}'"
                    )));
                }
            }
        }
        safetensors::Dtype::BF16 => {
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if (bits & 0x7F80) == 0x7F80 {
                    return Err(SpacyError::Tensor(format!(
                        "non-finite BF16 value (0x{bits:04x}) in safetensors tensor '{name}'"
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn deserialize_tensor_map_safetensors(
    bytes: &[u8],
    device: TrfDevice,
) -> Result<BTreeMap<String, TrfTensor>> {
    validate_safetensors_header(bytes)?;
    let st = SafeTensors::deserialize(bytes)
        .map_err(|err| map_safetensors_err("deserialize safetensors", err))?;
    let mut sorted_names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    sorted_names.sort();

    let mut out = BTreeMap::new();
    for name in sorted_names {
        let view = st
            .tensor(&name)
            .map_err(|err| map_safetensors_err("read safetensors tensor view", err))?;
        validate_half_float_bytes_finite(view.dtype(), view.data(), &name)?;
        let dtype = TrfDType::from_safetensors(view.dtype())?;
        let tensor = TrfTensor::from_raw_le_bytes(view.data(), view.shape(), dtype, device)?;
        out.insert(name, tensor);
    }
    Ok(out)
}

fn write_bytes_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let file_name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        SpacyError::InvalidInput(format!("invalid output path '{}'", path.display()))
    })?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let mut guard = TempFileGuard::new(tmp_path.clone());
    {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_data()?;
    }
    fs::rename(&tmp_path, path)?;
    guard.disarm();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn safetensors_validation_rejects_oversized_header_pickle_and_non_finite() {
        assert_eq!(MAX_SAFETENSORS_HEADER_BYTES, 100 * 1024 * 1024);

        // 1. Oversized declared header (> 100 MiB) rejected before SafeTensors::deserialize.
        let oversized_len = (MAX_SAFETENSORS_HEADER_BYTES as u64) + 1;
        let mut bad_header = oversized_len.to_le_bytes().to_vec();
        bad_header.extend_from_slice(b"{}");
        assert!(matches!(
            TrfVarStore::from_safetensors_bytes(&bad_header, TrfDevice::Cpu),
            Err(SpacyError::Serialization {
                format: "safetensors",
                ..
            })
        ));

        // 2. Pickle/ZIP magic bytes rejected even without .bin extension.
        assert!(matches!(
            TrfVarStore::from_safetensors_bytes(b"PK\x03\x04payload", TrfDevice::Cpu),
            Err(SpacyError::Serialization {
                format: "safetensors",
                ..
            })
        ));
        assert!(matches!(
            TrfVarStore::from_safetensors_bytes(b"\x80\x04\x95payload", TrfDevice::Cpu),
            Err(SpacyError::Serialization {
                format: "safetensors",
                ..
            })
        ));

        // 3. Pickle file extension rejected before file read.
        assert!(matches!(
            TrfVarStore::from_safetensors_file("pytorch_model.bin", TrfDevice::Cpu),
            Err(SpacyError::Serialization {
                format: "safetensors",
                ..
            })
        ));
        assert!(matches!(
            TrfVarStore::from_safetensors_file("weights.pt", TrfDevice::Cpu),
            Err(SpacyError::Serialization {
                format: "safetensors",
                ..
            })
        ));

        // 4. NaN F32 tensor rejected cleanly.
        let nan_bytes = f32::NAN.to_le_bytes();
        let tv_nan = TensorView::new(safetensors::Dtype::F32, vec![1], &nan_bytes).unwrap();
        let st_nan = safetensors::serialize([("w", tv_nan)], None).unwrap();
        assert!(matches!(
            TrfVarStore::from_safetensors_bytes(&st_nan, TrfDevice::Cpu),
            Err(SpacyError::Tensor(_))
        ));

        // 5. F16/BF16 Inf/NaN bit patterns rejected cleanly.
        let f16_inf = 0x7C00_u16.to_le_bytes();
        assert!(matches!(
            validate_half_float_bytes_finite(safetensors::Dtype::F16, &f16_inf, "w_f16"),
            Err(SpacyError::Tensor(_))
        ));
        let bf16_nan = 0x7FC0_u16.to_le_bytes();
        assert!(matches!(
            validate_half_float_bytes_finite(safetensors::Dtype::BF16, &bf16_nan, "w_bf16"),
            Err(SpacyError::Tensor(_))
        ));
    }
}
