//! External VJP backpropagation bridge from downstream `spacy-ml` gradients into `candle`
//! autograd graphs (`DQ-285`).

use std::collections::BTreeMap;

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Floats3d};

use crate::backend::convert::{floats2d_to_tensor, floats3d_to_tensor};
use crate::backend::device::TrfTensor;
use crate::backend::params::TrfVarStore;
use crate::error::map_candle_err;

// DD:DQ-285 — Inject downstream d_hidden_states via VJP inner-product backward into candle autograd and extract deterministic gradients.

/// Deterministic parameter-name-keyed gradient collection (`Send + Sync`).
#[derive(Debug, Clone, Default)]
pub struct TrfGradMap {
    grads: BTreeMap<String, TrfTensor>,
}

impl TrfGradMap {
    /// Create an empty [`TrfGradMap`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the number of stored parameter gradients.
    #[must_use]
    pub fn len(&self) -> usize {
        self.grads.len()
    }

    /// Return `true` when no gradients are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }

    /// Look up the gradient for `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TrfTensor> {
        self.grads.get(name)
    }

    /// Insert or replace the detached gradient for `name` after checking finiteness.
    pub fn insert(&mut self, name: impl Into<String>, grad: TrfTensor) -> Result<()> {
        let key = name.into();
        if !grad.is_all_finite()? {
            return Err(SpacyError::Tensor(format!(
                "gradient for parameter '{key}' contains non-finite values"
            )));
        }
        self.grads.insert(key, grad.detach());
        Ok(())
    }

    /// Insert a gradient without finiteness validation (crate-internal / test use for error-path tests).
    #[cfg(test)]
    pub(crate) fn insert_unchecked(&mut self, name: impl Into<String>, grad: TrfTensor) {
        self.grads.insert(name.into(), grad.detach());
    }

    /// Iterate over `(param_name, &TrfTensor)` in deterministic lexicographical order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &TrfTensor)> {
        self.grads.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Return `true` if any stored gradient contains NaN or Inf values.
    pub fn has_non_finite(&self) -> Result<bool> {
        for grad in self.grads.values() {
            if !grad.is_all_finite()? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Uniformly scale every gradient in place by `factor`.
    pub fn scale(&mut self, factor: f64) -> Result<()> {
        if !factor.is_finite() {
            return Err(SpacyError::InvalidInput(format!(
                "gradient scale factor must be finite, got {factor}"
            )));
        }
        let mut updated = BTreeMap::new();
        for (name, grad) in &self.grads {
            let scaled = grad
                .inner()
                .affine(factor, 0.0)
                .map_err(|err| map_candle_err("scale gradient", err))?
                .detach();
            updated.insert(name.clone(), TrfTensor::from_candle(scaled));
        }
        self.grads = updated;
        Ok(())
    }

    /// Atomically add all gradients from `other` into `self`, verifying shapes and finiteness first.
    pub fn accumulate(&mut self, other: &Self) -> Result<()> {
        if other.has_non_finite()? {
            return Err(SpacyError::Tensor(String::from(
                "cannot accumulate gradients containing non-finite (NaN/Inf) values",
            )));
        }
        let mut staged: Vec<(String, TrfTensor)> = Vec::with_capacity(other.grads.len());
        for (name, incoming) in &other.grads {
            if let Some(existing) = self.grads.get(name) {
                if existing.shape() != incoming.shape() {
                    return Err(SpacyError::Tensor(format!(
                        "gradient accumulation shape mismatch for '{name}': existing {:?} vs incoming {:?}",
                        existing.shape(),
                        incoming.shape()
                    )));
                }
                let summed = existing
                    .inner()
                    .add(incoming.inner())
                    .map_err(|err| map_candle_err("accumulate gradients", err))?
                    .detach();
                let wrapped = TrfTensor::from_candle(summed);
                if !wrapped.is_all_finite()? {
                    return Err(SpacyError::Tensor(format!(
                        "accumulated gradient for '{name}' became non-finite"
                    )));
                }
                staged.push((name.clone(), wrapped));
            } else {
                staged.push((name.clone(), incoming.detach()));
            }
        }
        for (name, tensor) in staged {
            self.grads.insert(name, tensor);
        }
        Ok(())
    }
}

/// Inject downstream 2D gradient `d_output` into a `candle` autograd output tensor via VJP
/// (`(output * d_output).sum_all().backward()`) and extract all variable gradients from `store`.
pub fn vjp_backward_2d(
    output: &TrfTensor,
    d_output: &Floats2d,
    store: &TrfVarStore,
) -> Result<TrfGradMap> {
    let d_tensor = floats2d_to_tensor(d_output, output.device())?;
    vjp_backward_tensor(output, &d_tensor, store)
}

/// Inject downstream 3D gradient `d_output` into a `candle` autograd output tensor via VJP
/// (`(output * d_output).sum_all().backward()`) and extract all variable gradients from `store`.
pub fn vjp_backward_3d(
    output: &TrfTensor,
    d_output: &Floats3d,
    store: &TrfVarStore,
) -> Result<TrfGradMap> {
    let d_tensor = floats3d_to_tensor(d_output, output.device())?;
    vjp_backward_tensor(output, &d_tensor, store)
}

/// General VJP bridge injecting `d_output` into `output` and extracting gradients for `store`.
pub fn vjp_backward_tensor(
    output: &TrfTensor,
    d_output: &TrfTensor,
    store: &TrfVarStore,
) -> Result<TrfGradMap> {
    vjp_backward_multi_tensors(
        std::slice::from_ref(output),
        std::slice::from_ref(d_output),
        store,
    )
}

/// Multi-layer 3D VJP bridge summing `(outputs[k] * d_outputs[k]).sum_all()` before executing a
/// single `candle` autograd backward pass across all active layer outputs (`DQ-295`).
pub fn vjp_backward_multi_3d(
    outputs: &[TrfTensor],
    d_outputs: &[Floats3d],
    store: &TrfVarStore,
) -> Result<TrfGradMap> {
    if outputs.len() != d_outputs.len() {
        return Err(SpacyError::Tensor(format!(
            "multi-layer VJP length mismatch: {} outputs vs {} d_outputs",
            outputs.len(),
            d_outputs.len()
        )));
    }
    if outputs.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "multi-layer VJP requires at least one output tensor",
        )));
    }
    let mut d_tensors = Vec::with_capacity(d_outputs.len());
    for (out, d_arr) in outputs.iter().zip(d_outputs.iter()) {
        d_tensors.push(floats3d_to_tensor(d_arr, out.device())?);
    }
    vjp_backward_multi_tensors(outputs, &d_tensors, store)
}

/// General multi-output VJP bridge summing inner products over `(outputs[k], d_outputs[k])`
/// and extracting deterministic gradients for every variable in `store` (`DQ-295`).
pub(crate) fn vjp_backward_multi_tensors(
    outputs: &[TrfTensor],
    d_outputs: &[TrfTensor],
    store: &TrfVarStore,
) -> Result<TrfGradMap> {
    if outputs.len() != d_outputs.len() {
        return Err(SpacyError::Tensor(format!(
            "multi-output VJP length mismatch: {} outputs vs {} d_outputs",
            outputs.len(),
            d_outputs.len()
        )));
    }
    if outputs.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "multi-output VJP requires at least one output tensor",
        )));
    }
    let mut total_scalar: Option<candle_core::Tensor> = None;
    for (idx, (output, d_output)) in outputs.iter().zip(d_outputs.iter()).enumerate() {
        if output.shape() != d_output.shape() {
            return Err(SpacyError::Tensor(format!(
                "VJP shape mismatch at output {idx}: output {:?} vs d_output {:?}",
                output.shape(),
                d_output.shape()
            )));
        }
        if !d_output.is_all_finite()? {
            return Err(SpacyError::Tensor(format!(
                "VJP received non-finite d_output tensor at output {idx}"
            )));
        }
        let term = output
            .inner()
            .mul(&d_output.inner().detach())
            .and_then(|t| t.sum_all())
            .map_err(|err| map_candle_err("compute VJP scalar inner product", err))?;
        total_scalar = match total_scalar {
            None => Some(term),
            Some(acc) => Some(
                acc.add(&term)
                    .map_err(|err| map_candle_err("sum multi-output VJP scalars", err))?,
            ),
        };
    }

    let vjp_scalar = total_scalar.ok_or_else(|| {
        SpacyError::Internal(String::from("missing accumulated VJP scalar tensor"))
    })?;
    let raw_grads = vjp_scalar
        .backward()
        .map_err(|err| map_candle_err("execute candle VJP backward", err))?;

    let mut out = TrfGradMap::new();
    for (name, var) in store.sorted_vars()? {
        if let Some(raw_g) = raw_grads.get(var.as_tensor()) {
            let wrapped = TrfTensor::from_candle(raw_g.detach());
            if !wrapped.is_all_finite()? {
                return Err(SpacyError::Tensor(format!(
                    "VJP backward produced non-finite gradient for parameter '{name}'"
                )));
            }
            out.grads.insert(name, wrapped);
        }
    }
    Ok(out)
}

/// Compute differentiable linear projection `x @ weight.T + bias` over opaque [`TrfTensor`]s.
pub fn linear_forward(
    x: &TrfTensor,
    weight: &TrfTensor,
    bias: Option<&TrfTensor>,
) -> Result<TrfTensor> {
    let w_t = weight
        .inner()
        .t()
        .map_err(|err| map_candle_err("linear weight transpose", err))?;
    let mut y = x
        .inner()
        .broadcast_matmul(&w_t)
        .map_err(|err| map_candle_err("linear matmul", err))?;
    if let Some(b) = bias {
        y = y
            .broadcast_add(b.inner())
            .map_err(|err| map_candle_err("linear bias add", err))?;
    }
    Ok(TrfTensor::from_candle(y))
}

/// Apply differentiable elementwise `tanh` over an opaque [`TrfTensor`].
pub fn tanh_forward(x: &TrfTensor) -> Result<TrfTensor> {
    let y = x
        .inner()
        .tanh()
        .map_err(|err| map_candle_err("tanh activation", err))?;
    Ok(TrfTensor::from_candle(y))
}

/// Apply differentiable elementwise `relu` over an opaque [`TrfTensor`].
pub fn relu_forward(x: &TrfTensor) -> Result<TrfTensor> {
    let y = x
        .inner()
        .relu()
        .map_err(|err| map_candle_err("relu activation", err))?;
    Ok(TrfTensor::from_candle(y))
}
