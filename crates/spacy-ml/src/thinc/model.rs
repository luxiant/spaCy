//! Core lightweight Thinc model engine: [`ThincValue`], [`ModelContext`], [`LayerOp`],
//! [`Backprop`], and lock-free [`Model`] (`DQ-127`, `DQ-130`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{
    Floats1d, Floats2d, Floats3d, Ints1d, Ints2d, NdArray, Ops, Padded, Ragged, Uints2d,
};

use crate::thinc::random::Rng;

// DD:DQ-127 — Define ThincValue, ModelContext<'a>, LayerOp, Backprop, and lock-free Send+Sync Model separating predict(&self) from Backprop::apply(&mut Model).
// DD:DQ-130 — Support path-based Model::refs (get_ref, get_ref_mut, has_ref) without reference cycles.

/// Strongly typed tensor and sequence exchange value flowing between Thinc layers (`DQ-127`).
#[derive(Debug, Clone, PartialEq)]
pub enum ThincValue {
    /// 1D `f32` vector.
    Floats1d(Floats1d),
    /// 2D `f32` matrix.
    Floats2d(Floats2d),
    /// 3D `f32` tensor.
    Floats3d(Floats3d),
    /// 1D `i32` vector.
    Ints1d(Ints1d),
    /// 2D `i32` matrix.
    Ints2d(Ints2d),
    /// 2D `u64` attribute matrix.
    Uints2d(Uints2d),
    /// Ragged batch of `f32` matrices.
    RaggedF32(Ragged<f32>),
    /// Ragged batch of `i32` matrices.
    RaggedI32(Ragged<i32>),
    /// Ragged batch of `u64` matrices.
    RaggedU64(Ragged<u64>),
    /// Padded batch of `f32` sequences.
    PaddedF32(Padded<f32>),
    /// List of 2D `f32` matrices (one per document).
    Floats2dList(Vec<Floats2d>),
    /// List of 2D `i32` matrices.
    Ints2dList(Vec<Ints2d>),
    /// List of 2D `u64` matrices (e.g., `FeatureExtractor` output).
    Uints2dList(Vec<Uints2d>),
    /// Sparse bag-of-ngrams `(keys, values, lengths)` tuple produced by `extract_ngrams` for `SparseLinear`.
    SparseFeatures {
        /// Flattened 64-bit n-gram hash keys.
        keys: Vec<u64>,
        /// Per-key float counts / weights.
        values: Floats1d,
        /// Per-document entry counts.
        lengths: Ints1d,
    },
    /// Heterogeneous pair used by multi-input architectures such as `SpanCategorizer`.
    Pair(Box<ThincValue>, Box<ThincValue>),
    /// Unit / empty sentinel used when documents are passed solely via [`ModelContext::docs`].
    DocsInput,
}

impl ThincValue {
    /// Return a short human-readable variant label for diagnostic messages.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Floats1d(_) => "Floats1d",
            Self::Floats2d(_) => "Floats2d",
            Self::Floats3d(_) => "Floats3d",
            Self::Ints1d(_) => "Ints1d",
            Self::Ints2d(_) => "Ints2d",
            Self::Uints2d(_) => "Uints2d",
            Self::RaggedF32(_) => "RaggedF32",
            Self::RaggedI32(_) => "RaggedI32",
            Self::RaggedU64(_) => "RaggedU64",
            Self::PaddedF32(_) => "PaddedF32",
            Self::Floats2dList(_) => "Floats2dList",
            Self::Ints2dList(_) => "Ints2dList",
            Self::Uints2dList(_) => "Uints2dList",
            Self::SparseFeatures { .. } => "SparseFeatures",
            Self::Pair(_, _) => "Pair",
            Self::DocsInput => "DocsInput",
        }
    }

    /// Extract [`Floats2d`] or return a descriptive [`SpacyError::Tensor`].
    pub fn into_floats2d(self) -> Result<Floats2d> {
        match self {
            Self::Floats2d(v) => Ok(v),
            other => Err(SpacyError::Tensor(format!(
                "expected ThincValue::Floats2d, got {}",
                other.kind_name()
            ))),
        }
    }

    /// Borrow [`Floats2d`] or return [`SpacyError::Tensor`].
    pub fn as_floats2d(&self) -> Result<&Floats2d> {
        match self {
            Self::Floats2d(v) => Ok(v),
            other => Err(SpacyError::Tensor(format!(
                "expected ThincValue::Floats2d, got {}",
                other.kind_name()
            ))),
        }
    }

    /// Extract [`Vec<Floats2d>`] or return [`SpacyError::Tensor`].
    pub fn into_floats2d_list(self) -> Result<Vec<Floats2d>> {
        match self {
            Self::Floats2dList(v) => Ok(v),
            other => Err(SpacyError::Tensor(format!(
                "expected ThincValue::Floats2dList, got {}",
                other.kind_name()
            ))),
        }
    }

    /// Extract [`Ragged<f32>`] or return [`SpacyError::Tensor`].
    pub fn into_ragged_f32(self) -> Result<Ragged<f32>> {
        match self {
            Self::RaggedF32(v) => Ok(v),
            other => Err(SpacyError::Tensor(format!(
                "expected ThincValue::RaggedF32, got {}",
                other.kind_name()
            ))),
        }
    }

    /// Extract [`Padded<f32>`] or return [`SpacyError::Tensor`].
    pub fn into_padded_f32(self) -> Result<Padded<f32>> {
        match self {
            Self::PaddedF32(v) => Ok(v),
            other => Err(SpacyError::Tensor(format!(
                "expected ThincValue::PaddedF32, got {}",
                other.kind_name()
            ))),
        }
    }
}

/// Immutable forward-pass execution context supplying the [`Ops`] backend and borrowed [`Doc`] slice (`DQ-127`).
#[derive(Clone, Copy)]
pub struct ModelContext<'a> {
    /// Linear algebra and neural kernel backend.
    pub ops: &'a dyn Ops,
    /// Borrowed batch of documents (avoids cloning `Doc` during inference or training).
    pub docs: &'a [Doc],
    /// `true` during training (`begin_update`), `false` during inference (`predict`).
    pub is_train: bool,
    /// Deterministic PRNG seed for dropout masks during training.
    pub seed: u64,
}

impl<'a> ModelContext<'a> {
    /// Create a new [`ModelContext`] with default seed `0`.
    #[must_use]
    pub fn new(ops: &'a dyn Ops, docs: &'a [Doc], is_train: bool) -> Self {
        Self {
            ops,
            docs,
            is_train,
            seed: 0,
        }
    }

    /// Attach a deterministic PRNG seed for stochastic training layers such as `Dropout`.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Derive a fresh deterministic [`Rng`] mixed with a node-specific salt.
    #[must_use]
    pub fn rng_for(&self, salt: u64) -> Rng {
        Rng::seed_from_u64(self.seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }
}

impl fmt::Debug for ModelContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelContext")
            .field("backend", &self.ops.backend_kind())
            .field("n_docs", &self.docs.len())
            .field("is_train", &self.is_train)
            .field("seed", &self.seed)
            .finish()
    }
}

type BackpropFn = Box<dyn FnOnce(ThincValue, &mut Model, &dyn Ops) -> Result<ThincValue> + Send>;

/// One-shot backward-pass closure accumulating parameter gradients into `&mut Model` (`DQ-127`).
pub struct Backprop {
    func: BackpropFn,
}

impl fmt::Debug for Backprop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Backprop(<fn>)")
    }
}

impl Backprop {
    /// Construct a [`Backprop`] from a `Send` closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: FnOnce(ThincValue, &mut Model, &dyn Ops) -> Result<ThincValue> + Send + 'static,
    {
        Self {
            func: Box::new(func),
        }
    }

    /// Construct a pass-through identity [`Backprop`] returning `d_y` unchanged.
    #[must_use]
    pub fn identity() -> Self {
        Self::new(|d_y, _model, _ops| Ok(d_y))
    }

    /// Construct a terminal [`Backprop`] for doc-consuming layers that returns [`ThincValue::DocsInput`].
    #[must_use]
    pub fn empty_docs() -> Self {
        Self::new(|_d_y, _model, _ops| Ok(ThincValue::DocsInput))
    }

    /// Execute the backward pass, accumulating gradients into `model` and returning `d_x`.
    pub fn apply(self, d_y: ThincValue, model: &mut Model, ops: &dyn Ops) -> Result<ThincValue> {
        (self.func)(d_y, model, ops)
    }
}

/// Pure, thread-safe operator defining forward, backward, and optional initialization behavior for a [`Model`] node.
pub trait LayerOp: Send + Sync + fmt::Debug {
    /// Lock-free forward pass (`&Model`, `Send + Sync`).
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let (out, _bp) = self.begin_update(model, input, ctx)?;
        Ok(out)
    }

    /// Forward pass returning `(output, backprop)` for gradient computation.
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)>;

    /// Initialize unset dimensions and parameters deterministically using `rng`.
    fn init(
        &self,
        _model: &mut Model,
        _x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional downcasting hook for specialized operators such as `Tok2VecListener`.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

/// Tree-structured neural network model owning parameters, gradients, child layers, and path-based logical `refs` (`DQ-127`, `DQ-130`).
///
/// Satisfies `Send + Sync` with zero internal locks during [`Model::predict`].
#[derive(Clone)]
pub struct Model {
    /// Layer or architecture name (matching upstream Thinc node names).
    pub name: String,
    /// Named dimension registry (`None` indicates registered-but-unset dimension).
    pub dims: BTreeMap<String, Option<usize>>,
    /// Serializable layer attributes (`ExtValue`).
    pub attrs: BTreeMap<String, ExtValue>,
    /// Named learnable parameters (`None` indicates unallocated parameter).
    pub params: BTreeMap<String, Option<NdArray>>,
    /// Accumulated parameter gradients keyed identically to `params`.
    pub grads: BTreeMap<String, NdArray>,
    /// Ordered child layers.
    pub layers: Vec<Model>,
    /// Logical named references stored as child-index paths (`[]` = self, `[0, 1]` = `self.layers[0].layers[1]`).
    pub refs: BTreeMap<String, Option<Vec<usize>>>,
    /// Pure thread-safe operator implementing forward/backprop/init.
    pub op: Arc<dyn LayerOp>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("name", &self.name)
            .field("dims", &self.dims)
            .field("attrs", &self.attrs)
            .field("param_names", &self.params.keys().collect::<Vec<_>>())
            .field("n_layers", &self.layers.len())
            .field("refs", &self.refs)
            .finish()
    }
}

impl Model {
    /// Construct a new [`Model`] node with empty metadata and the given operator.
    #[must_use]
    pub fn new(name: impl Into<String>, op: Arc<dyn LayerOp>) -> Self {
        Self {
            name: name.into(),
            dims: BTreeMap::new(),
            attrs: BTreeMap::new(),
            params: BTreeMap::new(),
            grads: BTreeMap::new(),
            layers: Vec::new(),
            refs: BTreeMap::new(),
            op,
        }
    }

    /// Run lock-free inference (`is_train = false`) over `input` and `ctx`.
    pub fn predict(&self, input: ThincValue, ctx: &ModelContext<'_>) -> Result<ThincValue> {
        let infer_ctx = ModelContext {
            ops: ctx.ops,
            docs: ctx.docs,
            is_train: false,
            seed: ctx.seed,
        };
        self.op.forward(self, input, &infer_ctx)
    }

    /// Run a forward pass returning `(output, backprop)` for gradient accumulation.
    pub fn begin_update(
        &self,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        self.op.begin_update(self, input, ctx)
    }

    /// Initialize unset dimensions and parameters recursively using `rng`.
    pub fn initialize(
        &mut self,
        x: Option<&ThincValue>,
        y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let op = Arc::clone(&self.op);
        op.init(self, x, y, ctx, rng)
    }

    /// Register a dimension key (initially `value`).
    pub fn register_dim(&mut self, name: impl Into<String>, value: Option<usize>) {
        self.dims.insert(name.into(), value);
    }

    /// Return `Some(true)` if dimension is set, `Some(false)` if unregistered, `None` if registered but unset.
    #[must_use]
    pub fn has_dim(&self, name: &str) -> Option<bool> {
        match self.dims.get(name) {
            None => Some(false),
            Some(Some(_)) => Some(true),
            Some(None) => None,
        }
    }

    /// Retrieve a set dimension value, or return [`SpacyError::Tensor`].
    pub fn get_dim(&self, name: &str) -> Result<usize> {
        match self.dims.get(name) {
            Some(Some(v)) => Ok(*v),
            Some(None) => Err(SpacyError::Tensor(format!(
                "dimension '{name}' for model '{}' is unset",
                self.name
            ))),
            None => Err(SpacyError::Tensor(format!(
                "unknown dimension '{name}' for model '{}'",
                self.name
            ))),
        }
    }

    /// Retrieve a set dimension value if present, or `None`.
    #[must_use]
    pub fn maybe_get_dim(&self, name: &str) -> Option<usize> {
        self.dims.get(name).copied().flatten()
    }

    /// Set a registered dimension value, rejecting conflicting changes unless `force` is true and no params exist.
    pub fn set_dim(&mut self, name: &str, value: usize, force: bool) -> Result<()> {
        let Some(slot) = self.dims.get(name).copied() else {
            return Err(SpacyError::Tensor(format!(
                "cannot set unknown dimension '{name}' for model '{}'",
                self.name
            )));
        };
        let has_any_param = self.params.values().any(Option::is_some);
        if let Some(old) = slot
            && old != value
            && (!force || has_any_param)
        {
            return Err(SpacyError::Tensor(format!(
                "attempt to change dimension '{name}' for model '{}' from {old} to {value}",
                self.name
            )));
        }
        self.dims.insert(name.to_string(), Some(value));
        Ok(())
    }

    /// Register a parameter slot (optionally pre-populated).
    pub fn register_param(&mut self, name: impl Into<String>, value: Option<NdArray>) {
        self.params.insert(name.into(), value);
    }

    /// Return `true` if parameter `name` is allocated.
    #[must_use]
    pub fn has_param(&self, name: &str) -> bool {
        matches!(self.params.get(name), Some(Some(_)))
    }

    /// Return `true` if parameter key `name` is registered (allocated or unset).
    #[must_use]
    pub fn knows_param(&self, name: &str) -> bool {
        self.params.contains_key(name)
    }

    /// Borrow an allocated parameter by `name` or return [`SpacyError::Tensor`].
    pub fn get_param(&self, name: &str) -> Result<&NdArray> {
        match self.params.get(name) {
            Some(Some(arr)) => Ok(arr),
            Some(None) => Err(SpacyError::Tensor(format!(
                "parameter '{name}' for model '{}' has not been initialized",
                self.name
            ))),
            None => Err(SpacyError::Tensor(format!(
                "unknown parameter '{name}' for model '{}'",
                self.name
            ))),
        }
    }

    /// Mutably borrow an allocated parameter by `name`.
    pub fn get_param_mut(&mut self, name: &str) -> Result<&mut NdArray> {
        let model_name = self.name.clone();
        match self.params.get_mut(name) {
            Some(Some(arr)) => Ok(arr),
            Some(None) => Err(SpacyError::Tensor(format!(
                "parameter '{name}' for model '{model_name}' has not been initialized"
            ))),
            None => Err(SpacyError::Tensor(format!(
                "unknown parameter '{name}' for model '{model_name}'"
            ))),
        }
    }

    /// Set a parameter value (allocating or clearing the slot).
    pub fn set_param(&mut self, name: impl Into<String>, value: Option<NdArray>) {
        self.params.insert(name.into(), value);
    }

    /// Accumulate an `f32` gradient tensor into `self.grads[name]`, validating shape consistency.
    pub fn inc_grad(&mut self, name: &str, delta: NdArray) -> Result<()> {
        if !self.params.contains_key(name) {
            return Err(SpacyError::Tensor(format!(
                "cannot accumulate gradient for unknown param '{name}' in model '{}'",
                self.name
            )));
        }
        if let Some(existing) = self.grads.get_mut(name) {
            if existing.shape() != delta.shape() {
                return Err(SpacyError::Tensor(format!(
                    "gradient shape mismatch for '{name}' in '{}': existing {:?} vs delta {:?}",
                    self.name,
                    existing.shape(),
                    delta.shape()
                )));
            }
            let dst = existing.as_f32_slice_mut().ok_or_else(|| {
                SpacyError::Tensor(format!("existing gradient '{name}' is not f32"))
            })?;
            let src = delta
                .as_f32_slice()
                .ok_or_else(|| SpacyError::Tensor(format!("delta gradient '{name}' is not f32")))?;
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        } else {
            self.grads.insert(name.to_string(), delta);
        }
        Ok(())
    }

    /// Borrow accumulated gradient for `name`, if any.
    #[must_use]
    pub fn get_grad(&self, name: &str) -> Option<&NdArray> {
        self.grads.get(name)
    }

    /// Zero and clear all accumulated gradients recursively across this model tree.
    pub fn zero_grads(&mut self) {
        self.grads.clear();
        for layer in &mut self.layers {
            layer.zero_grads();
        }
    }

    /// Return `true` if every registered parameter across the entire model tree is allocated.
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        let self_ok = self.params.values().all(Option::is_some);
        self_ok && self.layers.iter().all(Self::is_initialized)
    }

    /// Register a logical reference `name` pointing to a descendant at child-index `path`.
    pub fn set_ref_path(
        &mut self,
        name: impl Into<String>,
        path: Option<Vec<usize>>,
    ) -> Result<()> {
        if let Some(ref p) = path
            && self.node_at_path(p).is_none()
        {
            return Err(SpacyError::Tensor(format!(
                "cannot set reference path {p:?}: node not in model tree '{}'",
                self.name
            )));
        }
        self.refs.insert(name.into(), path);
        Ok(())
    }

    /// Return `true` if logical reference `name` is registered and resolves to a node.
    #[must_use]
    pub fn has_ref(&self, name: &str) -> bool {
        matches!(self.refs.get(name), Some(Some(_)))
    }

    /// Retrieve a shared reference to the descendant registered under logical name `name` (`DQ-130`).
    pub fn get_ref(&self, name: &str) -> Result<&Model> {
        let Some(entry) = self.refs.get(name) else {
            return Err(SpacyError::Tensor(format!(
                "cannot get reference '{name}' for model '{}'",
                self.name
            )));
        };
        let Some(path) = entry else {
            return Err(SpacyError::Tensor(format!(
                "reference '{name}' for model '{}' is unset",
                self.name
            )));
        };
        self.node_at_path(path).ok_or_else(|| {
            SpacyError::Tensor(format!(
                "dangling reference '{name}' (path {path:?}) in model '{}'",
                self.name
            ))
        })
    }

    /// Retrieve a mutable reference to the descendant registered under logical name `name` (`DQ-130`).
    pub fn get_ref_mut(&mut self, name: &str) -> Result<&mut Model> {
        let path = match self.refs.get(name) {
            Some(Some(p)) => p.clone(),
            Some(None) => {
                return Err(SpacyError::Tensor(format!(
                    "reference '{name}' for model '{}' is unset",
                    self.name
                )));
            }
            None => {
                return Err(SpacyError::Tensor(format!(
                    "cannot get reference '{name}' for model '{}'",
                    self.name
                )));
            }
        };
        let model_name = self.name.clone();
        self.node_at_path_mut(&path).ok_or_else(|| {
            SpacyError::Tensor(format!(
                "dangling reference '{name}' (path {path:?}) in model '{model_name}'"
            ))
        })
    }

    /// Borrow the descendant node located at child-index `path`.
    #[must_use]
    pub fn node_at_path(&self, path: &[usize]) -> Option<&Model> {
        let mut cur = self;
        for &idx in path {
            cur = cur.layers.get(idx)?;
        }
        Some(cur)
    }

    /// Mutably borrow the descendant node located at child-index `path`.
    #[must_use]
    pub fn node_at_path_mut(&mut self, path: &[usize]) -> Option<&mut Model> {
        let mut cur = self;
        for &idx in path {
            cur = cur.layers.get_mut(idx)?;
        }
        Some(cur)
    }

    /// Return all `(path, &Model)` pairs in Thinc's breadth-first traversal order (`Model.walk(order="bfs")`).
    #[must_use]
    pub fn walk_bfs_paths(&self) -> Vec<(Vec<usize>, &Model)> {
        let mut out: Vec<(Vec<usize>, &Model)> = Vec::new();
        let mut queue: std::collections::VecDeque<(Vec<usize>, &Model)> =
            std::collections::VecDeque::new();
        queue.push_back((Vec::new(), self));
        while let Some((path, node)) = queue.pop_front() {
            for (idx, child) in node.layers.iter().enumerate() {
                let mut child_path = path.clone();
                child_path.push(idx);
                queue.push_back((child_path, child));
            }
            out.push((path, node));
        }
        out
    }

    /// Return all BFS paths in `self` matching the traversal order of [`Model::walk_bfs_paths`].
    #[must_use]
    pub fn bfs_paths(&self) -> Vec<Vec<usize>> {
        self.walk_bfs_paths().into_iter().map(|(p, _)| p).collect()
    }

    /// Set `"dropout_rate"` attribute recursively across all nodes that already declare it.
    pub fn set_dropout_rate(&mut self, rate: f64) {
        if self.attrs.contains_key("dropout_rate") {
            self.attrs
                .insert(String::from("dropout_rate"), ExtValue::Float(rate));
        }
        for child in &mut self.layers {
            child.set_dropout_rate(rate);
        }
    }

    /// Retrieve an `f32` attribute by key if present and numeric.
    #[must_use]
    pub fn get_attr_f32(&self, key: &str) -> Option<f32> {
        match self.attrs.get(key) {
            Some(ExtValue::Float(v)) => Some(*v as f32),
            Some(ExtValue::Int(v)) => Some(*v as f32),
            _ => None,
        }
    }

    /// Retrieve a `bool` attribute by key if present.
    #[must_use]
    pub fn get_attr_bool(&self, key: &str) -> Option<bool> {
        match self.attrs.get(key) {
            Some(ExtValue::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    /// Retrieve an `i64` attribute by key if present.
    #[must_use]
    pub fn get_attr_i64(&self, key: &str) -> Option<i64> {
        match self.attrs.get(key) {
            Some(ExtValue::Int(v)) => Some(*v),
            _ => None,
        }
    }

    /// Retrieve a `&str` attribute by key if present.
    #[must_use]
    pub fn get_attr_str(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(ExtValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }
}
