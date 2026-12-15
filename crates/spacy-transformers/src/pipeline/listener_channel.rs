//! Two-stage publish/collect listener channel (`TrfListenerChannel`) for lock-free inference
//! and cycle-free multi-listener transformer fine-tuning (`DQ-302`).

use std::sync::{Arc, RwLock};

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::Floats3d;

use crate::data_classes::TransformerData;
use crate::error::ensure_all_finite_f32;

// DD:DQ-302 — Implement TrfListenerChannel (Arc<RwLock<TrfListenerCache>>) two-stage publish/collect backpropagation protocol without shared mutable VarStore locks.

/// Gradient tensors accumulated from one or more downstream transformer listeners for a single batch.
#[derive(Debug, Clone, Default)]
pub struct CollectedListenerGrads {
    /// Per-document gradients targeting `last_hidden_state` (`[n_spans, seq_len, hidden_size]`).
    pub d_last_hidden: Option<Vec<Floats3d>>,
    /// Per-document, per-layer gradients targeting `all_hidden_states` (`Vec<Vec<Floats3d>>`).
    pub d_all_hidden: Option<Vec<Vec<Floats3d>>>,
}

impl CollectedListenerGrads {
    /// Return `true` when at least one listener contributed a gradient.
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.d_last_hidden.is_some() || self.d_all_hidden.is_some()
    }
}

/// Internal transient training batch cache shared between an upstream transformer component and
/// a connected downstream listener layer (`DQ-302`).
#[derive(Debug, Default)]
pub struct TrfListenerCache {
    connected: bool,
    requires_all_layers: bool,
    batch_id: Option<u64>,
    outputs: Option<Vec<TransformerData>>,
    d_last_hidden: Option<Vec<Floats3d>>,
    d_all_hidden: Option<Vec<Vec<Floats3d>>>,
}

/// Thread-safe handle connecting an upstream `Transformer` or `CuratedTransformer` to a
/// downstream listener `Model` node (`DQ-302`).
///
/// Never consulted on the inference path (`ctx.is_train == false`), guaranteeing lock-free
/// multi-threaded inference. Lock poisoning always propagates as [`SpacyError::Internal`].
#[derive(Debug, Clone)]
pub struct TrfListenerChannel {
    inner: Arc<RwLock<TrfListenerCache>>,
}

impl Default for TrfListenerChannel {
    fn default() -> Self {
        Self::new(false)
    }
}

impl TrfListenerChannel {
    /// Create a fresh disconnected [`TrfListenerChannel`].
    #[must_use]
    pub fn new(requires_all_layers: bool) -> Self {
        Self {
            inner: Arc::new(RwLock::new(TrfListenerCache {
                connected: false,
                requires_all_layers,
                batch_id: None,
                outputs: None,
                d_last_hidden: None,
                d_all_hidden: None,
            })),
        }
    }

    /// Mark whether this channel is connected to an upstream transformer component.
    pub fn set_connected(&self, connected: bool) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel write lock poisoned"))
        })?;
        guard.connected = connected;
        Ok(())
    }

    /// Return `true` if this channel has been wired via `connect_transformer_listeners`.
    pub fn is_connected(&self) -> Result<bool> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel read lock poisoned"))
        })?;
        Ok(guard.connected)
    }

    /// Return `true` if the owning listener requires all hidden layer outputs (`all_layer_outputs = true`).
    pub fn requires_all_layers(&self) -> Result<bool> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel read lock poisoned"))
        })?;
        Ok(guard.requires_all_layers)
    }

    /// Return `true` when an active training batch has been published to this channel.
    pub fn has_batch(&self) -> Result<bool> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel read lock poisoned"))
        })?;
        Ok(guard.batch_id.is_some() && guard.outputs.is_some())
    }

    /// Stage 1 (upstream): publish `(batch_id, outputs)` and clear any prior gradient buffers.
    pub fn publish(&self, batch_id: u64, outputs: Vec<TransformerData>) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel write lock poisoned"))
        })?;
        guard.batch_id = Some(batch_id);
        guard.outputs = Some(outputs);
        guard.d_last_hidden = None;
        guard.d_all_hidden = None;
        Ok(())
    }

    /// Downstream forward read: verify `expected_batch_id` matches the published batch (`E953`/`E954`)
    /// and return cloned per-document [`TransformerData`].
    pub fn read_outputs(&self, expected_batch_id: u64) -> Result<Vec<TransformerData>> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel read lock poisoned"))
        })?;
        let Some(actual_id) = guard.batch_id else {
            return Err(SpacyError::domain(
                "E954",
                "TransformerListener received no inputs from upstream Transformer during training.",
            ));
        };
        if actual_id != expected_batch_id {
            return Err(SpacyError::domain(
                "E953",
                format!(
                    "TransformerListener batch ID mismatch: expected {actual_id}, got {expected_batch_id}."
                ),
            ));
        }
        guard.outputs.clone().ok_or_else(|| {
            SpacyError::domain(
                "E954",
                "TransformerListener missing published outputs for active batch.",
            )
        })
    }

    /// Downstream backward write: accumulate per-document `last_hidden_state` gradients.
    pub fn accumulate_last_hidden_grad(&self, d_docs: Vec<Floats3d>) -> Result<()> {
        for (idx, arr) in d_docs.iter().enumerate() {
            ensure_all_finite_f32(&format!("listener d_last_hidden[{idx}]"), arr.as_slice()?)?;
        }
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel write lock poisoned"))
        })?;
        match &mut guard.d_last_hidden {
            None => {
                guard.d_last_hidden = Some(d_docs);
            }
            Some(existing) => {
                add_floats3d_vecs_in_place(existing, &d_docs)?;
            }
        }
        Ok(())
    }

    /// Downstream backward write: accumulate per-document, per-layer gradients (`all_hidden_states`).
    pub fn accumulate_all_hidden_grad(&self, d_docs_layers: Vec<Vec<Floats3d>>) -> Result<()> {
        for (doc_idx, layers) in d_docs_layers.iter().enumerate() {
            for (layer_idx, arr) in layers.iter().enumerate() {
                ensure_all_finite_f32(
                    &format!("listener d_all_hidden[{doc_idx}][{layer_idx}]"),
                    arr.as_slice()?,
                )?;
            }
        }
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel write lock poisoned"))
        })?;
        match &mut guard.d_all_hidden {
            None => {
                guard.d_all_hidden = Some(d_docs_layers);
            }
            Some(existing) => {
                if existing.len() != d_docs_layers.len() {
                    return Err(SpacyError::Tensor(format!(
                        "listener multi-layer gradient batch length mismatch: expected {}, got {}",
                        existing.len(),
                        d_docs_layers.len()
                    )));
                }
                for (dst_layers, src_layers) in existing.iter_mut().zip(d_docs_layers.iter()) {
                    add_floats3d_vecs_in_place(dst_layers, src_layers)?;
                }
            }
        }
        Ok(())
    }

    /// Stage 2 (upstream): drain accumulated listener gradients from this channel.
    pub fn take_grads(&self) -> Result<Option<CollectedListenerGrads>> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel write lock poisoned"))
        })?;
        let d_last_hidden = guard.d_last_hidden.take();
        let d_all_hidden = guard.d_all_hidden.take();
        if d_last_hidden.is_none() && d_all_hidden.is_none() {
            Ok(None)
        } else {
            Ok(Some(CollectedListenerGrads {
                d_last_hidden,
                d_all_hidden,
            }))
        }
    }

    /// Clear transient batch ID, outputs, and gradients while preserving connection status.
    pub fn clear(&self) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("TrfListenerChannel write lock poisoned"))
        })?;
        guard.batch_id = None;
        guard.outputs = None;
        guard.d_last_hidden = None;
        guard.d_all_hidden = None;
        Ok(())
    }
}

/// Compute the deterministic spaCy transformer batch ID by wrapping-summing `token.orth` hashes (`DQ-302`).
#[must_use]
pub fn compute_trf_batch_id(docs: &[Doc]) -> u64 {
    let mut acc = 0_u64;
    for doc in docs {
        for tok in doc.iter() {
            acc = acc.wrapping_add(tok.orth());
        }
    }
    acc
}

pub(crate) fn add_floats3d_vecs_in_place(dst: &mut [Floats3d], src: &[Floats3d]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(SpacyError::Tensor(format!(
            "gradient list length mismatch: expected {}, got {}",
            dst.len(),
            src.len()
        )));
    }
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        if d.shape() != s.shape() {
            return Err(SpacyError::Tensor(format!(
                "gradient tensor shape mismatch: expected {:?}, got {:?}",
                d.shape(),
                s.shape()
            )));
        }
        let d_slice = d.as_mut_slice()?;
        let s_slice = s.as_slice()?;
        for (a, &b) in d_slice.iter_mut().zip(s_slice.iter()) {
            if !b.is_finite() {
                return Err(SpacyError::Tensor(format!(
                    "encountered non-finite listener gradient {b}"
                )));
            }
            *a += b;
        }
    }
    Ok(())
}
