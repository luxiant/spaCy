//! `Tok2VecListener` protocol (`spacy.Tok2VecListener.v1`) and thread-safe
//! training gradient exchange channel (`DQ-133`, `DQ-134`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Ops};

use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use crate::thinc::random::Rng;

// DD:DQ-133 — Implement lock-free inference reading Doc::tensor and RwLock-backed ListenerChannel for training gradient exchange.
// DD:DQ-134 — Compute deterministic batch_id from token ORTH sums and detect upstream mismatch (E953) or missing input (E954).

/// Training-time cache exchanged between an upstream `Tok2Vec` component and a downstream
/// `Tok2VecListener` layer (`DQ-133`).
#[derive(Debug, Default)]
pub struct ListenerCache {
    /// Whether this listener has been wired to an upstream `Tok2Vec` component.
    pub connected: bool,
    /// Batch identifier computed from the upstream forward pass.
    pub batch_id: Option<u64>,
    /// Cached per-doc contextual token tensors produced by upstream `Tok2Vec`.
    pub outputs: Option<Vec<Floats2d>>,
    /// Accumulated gradients pushed back by downstream components during `Backprop`.
    pub d_outputs: Option<Vec<Floats2d>>,
}

/// Shared, thread-safe channel connecting an upstream `Tok2Vec` to a `Tok2VecListener` (`DQ-133`).
///
/// Only accessed during training (`is_train == true`) or explicit listener management;
/// inference (`is_train == false`) reads `doc.tensor()` lock-free without acquiring this lock.
#[derive(Debug, Clone, Default)]
pub struct ListenerChannel {
    inner: Arc<RwLock<ListenerCache>>,
}

impl ListenerChannel {
    /// Create a fresh, disconnected [`ListenerChannel`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(ListenerCache::default())),
        }
    }

    /// Mark whether this channel is connected to an upstream `Tok2Vec` component.
    pub fn set_connected(&self, connected: bool) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel write lock poisoned"))
        })?;
        guard.connected = connected;
        Ok(())
    }

    /// Return `true` if this channel has been wired to an upstream `Tok2Vec`.
    pub fn is_connected(&self) -> Result<bool> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel read lock poisoned"))
        })?;
        Ok(guard.connected)
    }

    /// Receive upstream `Tok2Vec` training outputs for `batch_id`, clearing any previous gradients.
    pub fn receive(&self, batch_id: u64, outputs: Vec<Floats2d>) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel write lock poisoned"))
        })?;
        guard.batch_id = Some(batch_id);
        guard.outputs = Some(outputs);
        guard.d_outputs = None;
        Ok(())
    }

    /// Read cached training outputs verifying `expected_batch_id` (`E954` if absent, `E953` if mismatched).
    pub fn read_outputs(&self, expected_batch_id: u64) -> Result<Vec<Floats2d>> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel read lock poisoned"))
        })?;
        let Some(stored_id) = guard.batch_id else {
            return Err(SpacyError::domain(
                "E954",
                "Tok2VecListener received no inputs from upstream Tok2Vec during training.",
            ));
        };
        if stored_id != expected_batch_id {
            return Err(SpacyError::domain(
                "E953",
                format!(
                    "Tok2VecListener batch_id mismatch: expected {expected_batch_id}, upstream provided {stored_id}."
                ),
            ));
        }
        let Some(outputs) = guard.outputs.as_ref() else {
            return Err(SpacyError::domain(
                "E954",
                "Tok2VecListener has no cached outputs from upstream Tok2Vec.",
            ));
        };
        Ok(outputs.clone())
    }

    /// Accumulate downstream gradients (`d_outputs`) into this channel for upstream `Tok2Vec` backprop.
    pub fn accumulate_grad(&self, d_outputs: Vec<Floats2d>) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel write lock poisoned"))
        })?;
        match guard.d_outputs.as_mut() {
            None => {
                guard.d_outputs = Some(d_outputs);
            }
            Some(acc) => {
                if acc.len() != d_outputs.len() {
                    return Err(SpacyError::Tensor(format!(
                        "ListenerChannel gradient batch length mismatch: expected {}, got {}",
                        acc.len(),
                        d_outputs.len()
                    )));
                }
                for (a, b) in acc.iter_mut().zip(d_outputs.iter()) {
                    if a.shape() != b.shape() {
                        return Err(SpacyError::Tensor(format!(
                            "ListenerChannel gradient shape mismatch: expected {:?}, got {:?}",
                            a.shape(),
                            b.shape()
                        )));
                    }
                    let a_slice = a.as_mut_slice()?;
                    let b_slice = b.as_slice()?;
                    for (dst, &src) in a_slice.iter_mut().zip(b_slice.iter()) {
                        *dst += src;
                    }
                }
            }
        }
        Ok(())
    }

    /// Take and clear accumulated gradients for upstream `Tok2Vec` backprop.
    pub fn take_grad(&self) -> Result<Option<Vec<Floats2d>>> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel write lock poisoned"))
        })?;
        Ok(guard.d_outputs.take())
    }

    /// Return `true` if this channel currently holds a published upstream batch (`DQ-190`).
    pub fn has_batch(&self) -> Result<bool> {
        // DD:DQ-190 — Expose read-only batch/gradient presence probes on ListenerChannel for Layer 7 Tok2Vec protocol.
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel read lock poisoned"))
        })?;
        Ok(guard.batch_id.is_some() && guard.outputs.is_some())
    }

    /// Return `true` if this channel currently holds accumulated downstream gradients (`DQ-190`).
    pub fn has_grad(&self) -> Result<bool> {
        let guard = self.inner.read().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel read lock poisoned"))
        })?;
        Ok(guard.d_outputs.is_some())
    }

    /// Clear cached batch ID, outputs, and gradients.
    pub fn clear(&self) -> Result<()> {
        let mut guard = self.inner.write().map_err(|_| {
            SpacyError::Internal(String::from("ListenerChannel write lock poisoned"))
        })?;
        guard.batch_id = None;
        guard.outputs = None;
        guard.d_outputs = None;
        Ok(())
    }
}

/// Compute the deterministic spaCy `Tok2VecListener` batch ID by summing all `token.orth` hashes (`DQ-134`).
#[must_use]
pub fn compute_batch_id(docs: &[Doc]) -> u64 {
    let mut acc = 0_u64;
    for doc in docs {
        for tok in doc.iter() {
            acc = acc.wrapping_add(tok.orth());
        }
    }
    acc
}

#[derive(Debug)]
struct Tok2VecListenerOp {
    channel: ListenerChannel,
}

impl Tok2VecListenerOp {
    fn predict_from_doc_tensors(model: &Model, docs: &[Doc]) -> Result<Vec<Floats2d>> {
        let width_opt = model.maybe_get_dim("nO");
        let mut outputs = Vec::with_capacity(docs.len());
        for doc in docs {
            let tensor = doc.tensor();
            if tensor.is_empty() {
                let width = width_opt.ok_or_else(|| {
                    SpacyError::domain(
                        "E203",
                        "Tok2VecListener cannot infer output width because doc.tensor is empty and dim 'nO' is unset.",
                    )
                })?;
                outputs.push(Floats2d::zeros(doc.len(), width)?);
            } else {
                if tensor.nrows() != doc.len() {
                    return Err(SpacyError::Tensor(format!(
                        "Tok2VecListener doc.tensor row count {} does not match doc length {}",
                        tensor.nrows(),
                        doc.len()
                    )));
                }
                if let Some(width) = width_opt
                    && tensor.ncols() != width
                {
                    return Err(SpacyError::Tensor(format!(
                        "Tok2VecListener doc.tensor width {} does not match expected nO {width}",
                        tensor.ncols()
                    )));
                }
                outputs.push(tensor.clone());
            }
        }
        Ok(outputs)
    }
}

impl LayerOp for Tok2VecListenerOp {
    fn forward(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        // Lock-free inference path: reads doc.tensor() directly without touching ListenerChannel.
        let outputs = Self::predict_from_doc_tensors(model, ctx.docs)?;
        Ok(ThincValue::Floats2dList(outputs))
    }

    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        if !ctx.is_train {
            let outputs = Self::predict_from_doc_tensors(model, ctx.docs)?;
            return Ok((ThincValue::Floats2dList(outputs), Backprop::empty_docs()));
        }

        let batch_id = compute_batch_id(ctx.docs);
        if self.channel.has_batch()? {
            let outputs = self.channel.read_outputs(batch_id)?;
            let channel = self.channel.clone();
            let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let d_list = d_y.into_floats2d_list()?;
                channel.accumulate_grad(d_list)?;
                Ok(ThincValue::DocsInput)
            });
            return Ok((ThincValue::Floats2dList(outputs), bp));
        }

        // DD:DQ-190 — Allow frozen/pre-populated doc.tensor fallback during training when no upstream batch is active.
        let has_nonempty_doc = ctx.docs.iter().any(|d| !d.is_empty());
        let all_tensors_present = ctx
            .docs
            .iter()
            .all(|d| d.is_empty() || !d.tensor().is_empty());
        if (has_nonempty_doc && all_tensors_present)
            || (!has_nonempty_doc && model.maybe_get_dim("nO").is_some())
        {
            let outputs = Self::predict_from_doc_tensors(model, ctx.docs)?;
            return Ok((ThincValue::Floats2dList(outputs), Backprop::empty_docs()));
        }

        if !self.channel.is_connected()? {
            return Err(SpacyError::domain(
                "E203",
                "Tok2VecListener is not connected to an upstream Tok2Vec component during training.",
            ));
        }
        Err(SpacyError::domain(
            "E954",
            "Tok2VecListener received no inputs from upstream Tok2Vec during training.",
        ))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if model.maybe_get_dim("nO").is_none()
            && let Some(ThincValue::Floats2dList(ys)) = y
            && let Some(first) = ys.iter().find(|m| m.ncols() > 0)
        {
            model.set_dim("nO", first.ncols(), true)?;
        }
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Construct a `spacy.Tok2VecListener.v1` layer (`DQ-133`, `DQ-134`).
///
/// Matches upstream `Tok2VecListener(upstream_name=upstream, width=width)` with node name
/// `"tok2vec-listener"`, dimension `"nO"`, and attribute `"upstream_name"`.
#[must_use]
pub fn tok2vec_listener(width: Option<usize>, upstream: impl Into<String>) -> Model {
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nO"), width);
    let mut attrs = BTreeMap::new();
    attrs.insert(
        String::from("upstream_name"),
        ExtValue::String(upstream.into()),
    );
    Model {
        name: String::from("tok2vec-listener"),
        dims,
        attrs,
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(Tok2VecListenerOp {
            channel: ListenerChannel::new(),
        }),
    }
}

/// Extract the [`ListenerChannel`] from a single `Model` node if it is a `Tok2VecListener`.
#[must_use]
pub fn extract_listener_channel(model: &Model) -> Option<ListenerChannel> {
    let any = model.op.as_any()?;
    let op = any.downcast_ref::<Tok2VecListenerOp>()?;
    Some(op.channel.clone())
}

/// Walk `model` in BFS order and collect `(upstream_name, ListenerChannel)` pairs for every
/// `Tok2VecListener` node contained in the tree (`DQ-134`).
#[must_use]
pub fn find_listeners(model: &Model) -> Vec<(String, ListenerChannel)> {
    let mut out = Vec::new();
    for path in model.bfs_paths() {
        if let Some(node) = model.node_at_path(&path)
            && let Some(channel) = extract_listener_channel(node)
        {
            let upstream = match node.attrs.get("upstream_name") {
                Some(ExtValue::String(s)) => s.clone(),
                _ => String::from("*"),
            };
            out.push((upstream, channel));
        }
    }
    out
}
