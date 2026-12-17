//! Deterministic parameter optimizer (`Adam`, `SGD`, `RAdam`, L2/AdamW, gradient clipping,
//! and panic/error-safe EMA averaging) matching `thinc/optimizers.py`.

use std::collections::BTreeMap;

use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash64;
use spacy_ml::thinc::model::Model;
use spacy_tensor::{Floats1d, Floats2d, NdArray, Ops};

use crate::schedule::FloatSchedule;

// DD:DQ-185 — Implement Optimizer (Adam, SGD, RAdam, L2/AdamW, grad_clip, EMA averages) with deterministic (namespace, bfs_path) keys and DQ-162 residency-preserving Model updates.

/// Default Adam/RAdam learning rate matching `thinc.optimizers.ADAM_DEFAULTS`.
pub const DEFAULT_LEARN_RATE: f64 = 0.001;
/// Default Adam/RAdam first-order momentum `beta1`.
pub const DEFAULT_BETA1: f64 = 0.9;
/// Default Adam/RAdam second-order momentum `beta2`.
pub const DEFAULT_BETA2: f64 = 0.999;
/// Default numerical stability epsilon `eps`.
pub const DEFAULT_EPS: f64 = 1e-8;
/// Default L2 regularization coefficient.
pub const DEFAULT_L2: f64 = 0.0;
/// Default L2-norm gradient clipping threshold.
pub const DEFAULT_GRAD_CLIP: f64 = 1.0;
/// Maximum EMA decay factor matching `thinc.backends.ops.Ops.update_averages`.
pub const EMA_MAX_DECAY: f64 = 0.9999;

/// Deterministic parameter key `(node_hash, param_name)`.
pub type ParamKey = (u64, String);

/// Compute a deterministic, collision-resistant 64-bit node identifier from `(namespace, bfs_path)`
/// using `spacy_infra::hash::hash64`.
#[must_use]
pub fn compute_node_key(namespace: &str, bfs_path: &[usize]) -> u64 {
    let mut buf = Vec::with_capacity(namespace.len() + 1 + bfs_path.len() * 8);
    buf.extend_from_slice(namespace.as_bytes());
    buf.push(0xFF);
    for &idx in bfs_path {
        buf.extend_from_slice(&(idx as u64).to_le_bytes());
    }
    hash64(&buf, 0)
}

/// Concrete optimization algorithm variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerKind {
    /// Adaptive Moment Estimation (`Adam.v1`).
    Adam,
    /// Stochastic Gradient Descent (`SGD.v1`).
    Sgd,
    /// Rectified Adam (`RAdam.v1`).
    RAdam,
}

/// Configuration for [`Optimizer::adam`] (`Adam.v1`).
#[derive(Debug, Clone)]
pub struct AdamConfig {
    /// Learning rate schedule (default constant `0.001`).
    pub learn_rate: FloatSchedule,
    /// First-order momentum schedule `beta1` in `(0.0, 1.0)` (default `0.9`).
    pub beta1: FloatSchedule,
    /// Second-order momentum schedule `beta2` in `(0.0, 1.0)` (default `0.999`).
    pub beta2: FloatSchedule,
    /// Numerical stability epsilon `> 0.0` (default `1e-8`).
    pub eps: FloatSchedule,
    /// L2 penalty / weight decay coefficient `>= 0.0` (default `0.0`).
    pub l2: FloatSchedule,
    /// Whether L2 is applied as decoupled weight decay (AdamW, default `true`).
    pub l2_is_weight_decay: bool,
    /// L2-norm gradient clipping threshold (`0.0` disables clipping, default `1.0`).
    pub grad_clip: FloatSchedule,
    /// Whether to track exponential moving averages of parameters (default `true`).
    pub use_averages: bool,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            learn_rate: FloatSchedule::constant_valid(DEFAULT_LEARN_RATE),
            beta1: FloatSchedule::constant_valid(DEFAULT_BETA1),
            beta2: FloatSchedule::constant_valid(DEFAULT_BETA2),
            eps: FloatSchedule::constant_valid(DEFAULT_EPS),
            l2: FloatSchedule::constant_valid(DEFAULT_L2),
            l2_is_weight_decay: true,
            grad_clip: FloatSchedule::constant_valid(DEFAULT_GRAD_CLIP),
            use_averages: true,
        }
    }
}

/// Configuration for [`Optimizer::sgd`] (`SGD.v1`).
#[derive(Debug, Clone)]
pub struct SgdConfig {
    /// Learning rate schedule (default constant `0.001`).
    pub learn_rate: FloatSchedule,
    /// L2 penalty / weight decay coefficient `>= 0.0` (default `0.0`).
    pub l2: FloatSchedule,
    /// Whether L2 is applied as decoupled weight decay (default `true`).
    pub l2_is_weight_decay: bool,
    /// L2-norm gradient clipping threshold (`0.0` disables clipping, default `1.0`).
    pub grad_clip: FloatSchedule,
    /// Whether to track exponential moving averages of parameters (default `true`).
    pub use_averages: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            learn_rate: FloatSchedule::constant_valid(DEFAULT_LEARN_RATE),
            l2: FloatSchedule::constant_valid(DEFAULT_L2),
            l2_is_weight_decay: true,
            grad_clip: FloatSchedule::constant_valid(DEFAULT_GRAD_CLIP),
            use_averages: true,
        }
    }
}

/// Configuration for [`Optimizer::radam`] (`RAdam.v1`).
pub type RAdamConfig = AdamConfig;

#[derive(Debug, Clone)]
struct ParamState {
    nr_update: usize,
    mom1: Vec<f32>,
    mom2: Vec<f32>,
    average: Option<Vec<f32>>,
}

/// Stateful, deterministic, `Send + Sync` optimizer supporting `Adam`, `SGD`, and `RAdam`
/// with scheduled hyperparameters, L2/AdamW regularization, gradient clipping, and EMA averaging.
///
/// Corresponds to Python `thinc.api.Optimizer` (`Adam`, `SGD`, `RAdam`).
///
/// # Examples
///
/// ```rust
/// use spacy_training::{AdamConfig, Optimizer};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let mut opt = Optimizer::adam(AdamConfig::default())?;
/// let mut weights = vec![1.0_f32, -1.0];
/// let mut grads = vec![0.5_f32, -0.5];
/// let key = (1_u64, String::from("W"));
/// opt.step_param(&key, &mut weights, &mut grads)?;
/// opt.step_schedules();
/// assert!(weights[0] < 1.0);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Optimizer {
    kind: OptimizerKind,
    learn_rate_sched: FloatSchedule,
    beta1_sched: FloatSchedule,
    beta2_sched: FloatSchedule,
    eps_sched: FloatSchedule,
    l2_sched: FloatSchedule,
    grad_clip_sched: FloatSchedule,
    learn_rate: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    l2: f64,
    grad_clip: f64,
    l2_is_weight_decay: bool,
    use_averages: bool,
    states: BTreeMap<ParamKey, ParamState>,
}

impl Optimizer {
    /// Construct a validated `Adam` optimizer (`Adam.v1`).
    pub fn adam(cfg: AdamConfig) -> Result<Self> {
        Self::build_adaptive(OptimizerKind::Adam, cfg)
    }

    /// Construct a validated `RAdam` optimizer (`RAdam.v1`).
    pub fn radam(cfg: RAdamConfig) -> Result<Self> {
        Self::build_adaptive(OptimizerKind::RAdam, cfg)
    }

    /// Construct a validated `SGD` optimizer (`SGD.v1`).
    pub fn sgd(mut cfg: SgdConfig) -> Result<Self> {
        let learn_rate = cfg.learn_rate.step();
        let l2 = cfg.l2.step();
        let grad_clip = cfg.grad_clip.step();
        validate_non_negative("learn_rate", learn_rate)?;
        validate_non_negative("l2", l2)?;
        validate_non_negative("grad_clip", grad_clip)?;
        let zero_sched = FloatSchedule::constant(0.0)?;
        let eps_sched = FloatSchedule::constant(DEFAULT_EPS)?;
        Ok(Self {
            kind: OptimizerKind::Sgd,
            learn_rate_sched: cfg.learn_rate,
            beta1_sched: zero_sched.clone(),
            beta2_sched: zero_sched,
            eps_sched,
            l2_sched: cfg.l2,
            grad_clip_sched: cfg.grad_clip,
            learn_rate,
            beta1: 0.0,
            beta2: 0.0,
            eps: DEFAULT_EPS,
            l2,
            grad_clip,
            l2_is_weight_decay: cfg.l2_is_weight_decay,
            use_averages: cfg.use_averages,
            states: BTreeMap::new(),
        })
    }

    fn build_adaptive(kind: OptimizerKind, mut cfg: AdamConfig) -> Result<Self> {
        let learn_rate = cfg.learn_rate.step();
        let beta1 = cfg.beta1.step();
        let beta2 = cfg.beta2.step();
        let eps = cfg.eps.step();
        let l2 = cfg.l2.step();
        let grad_clip = cfg.grad_clip.step();

        validate_non_negative("learn_rate", learn_rate)?;
        validate_beta("beta1", beta1)?;
        validate_beta("beta2", beta2)?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "optimizer parameter 'eps' must be finite and > 0.0, got {eps}"
            )));
        }
        validate_non_negative("l2", l2)?;
        validate_non_negative("grad_clip", grad_clip)?;

        Ok(Self {
            kind,
            learn_rate_sched: cfg.learn_rate,
            beta1_sched: cfg.beta1,
            beta2_sched: cfg.beta2,
            eps_sched: cfg.eps,
            l2_sched: cfg.l2,
            grad_clip_sched: cfg.grad_clip,
            learn_rate,
            beta1,
            beta2,
            eps,
            l2,
            grad_clip,
            l2_is_weight_decay: cfg.l2_is_weight_decay,
            use_averages: cfg.use_averages,
            states: BTreeMap::new(),
        })
    }

    /// Return the active [`OptimizerKind`].
    #[must_use]
    pub const fn kind(&self) -> OptimizerKind {
        self.kind
    }

    /// Return the current learning rate.
    #[must_use]
    pub const fn learn_rate(&self) -> f64 {
        self.learn_rate
    }

    /// Return whether exponential moving parameter averaging is enabled.
    #[must_use]
    pub const fn use_averages(&self) -> bool {
        self.use_averages
    }

    /// Return whether at least one averaged parameter vector has been recorded.
    #[must_use]
    pub fn has_averages(&self) -> bool {
        self.use_averages && self.states.values().any(|s| s.average.is_some())
    }

    /// Return the recorded EMA vector for `key`, if available.
    #[must_use]
    pub fn average_for(&self, key: &ParamKey) -> Option<&[f32]> {
        self.states.get(key).and_then(|s| s.average.as_deref())
    }

    /// Return the update counter (`nr_update`) for `key`.
    #[must_use]
    pub fn nr_update(&self, key: &ParamKey) -> usize {
        self.states.get(key).map_or(0, |s| s.nr_update)
    }

    /// Return the maximum `nr_update` across all tracked parameter states.
    #[must_use]
    pub fn max_nr_update(&self) -> usize {
        self.states.values().map(|s| s.nr_update).max().unwrap_or(0)
    }

    /// Advance all attached hyperparameter schedules by one minibatch step.
    pub fn step_schedules(&mut self) {
        self.learn_rate = self.learn_rate_sched.step();
        self.l2 = self.l2_sched.step();
        self.grad_clip = self.grad_clip_sched.step();
        if self.kind != OptimizerKind::Sgd {
            self.beta1 = self.beta1_sched.step();
            self.beta2 = self.beta2_sched.step();
            self.eps = self.eps_sched.step();
        }
    }

    /// Update a single host `f32` parameter slice in place with `lr_scale = 1.0`, zeroing `grad`
    /// on success.
    pub fn step_param(
        &mut self,
        key: &ParamKey,
        weights: &mut [f32],
        grad: &mut [f32],
    ) -> Result<()> {
        self.step_param_scaled(key, weights, grad, 1.0)
    }

    /// Update a single host `f32` parameter slice in place with explicit `lr_scale`, matching
    /// `thinc/optimizers.py::Optimizer.__call__` step-for-step.
    pub fn step_param_scaled(
        &mut self,
        key: &ParamKey,
        weights: &mut [f32],
        grad: &mut [f32],
        lr_scale: f64,
    ) -> Result<()> {
        if weights.len() != grad.len() {
            return Err(SpacyError::InvalidInput(format!(
                "optimizer weight length ({}) does not match gradient length ({}) for param '{}'",
                weights.len(),
                grad.len(),
                key.1
            )));
        }
        if !lr_scale.is_finite() || lr_scale < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "optimizer lr_scale must be finite and >= 0.0, got {lr_scale}"
            )));
        }
        if grad.iter().any(|g| !g.is_finite()) {
            return Err(SpacyError::Tensor(format!(
                "non-finite gradient (NaN or Inf) encountered for param '{}'",
                key.1
            )));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(SpacyError::Tensor(format!(
                "non-finite weights (NaN or Inf) encountered for param '{}'",
                key.1
            )));
        }
        if grad.is_empty() {
            return Ok(());
        }

        let n = weights.len();
        let use_averages = self.use_averages;
        let state = self
            .states
            .entry(key.clone())
            .or_insert_with(|| ParamState {
                nr_update: 0,
                mom1: Vec::new(),
                mom2: Vec::new(),
                average: None,
            });

        // Validate existing state vector lengths if reused across updates.
        if !state.mom1.is_empty() && state.mom1.len() != n {
            return Err(SpacyError::Tensor(format!(
                "optimizer state length {} does not match param '{}' length {n}",
                state.mom1.len(),
                key.1
            )));
        }
        if let Some(ref avg) = state.average
            && avg.len() != n
        {
            return Err(SpacyError::Tensor(format!(
                "optimizer EMA length {} does not match param '{}' length {n}",
                avg.len(),
                key.1
            )));
        }

        // 1. Increment update counter first (first step has t = 1).
        state.nr_update += 1;
        let t = state.nr_update;

        // 2. Coupled L2 regularization BEFORE gradient clipping when l2_is_weight_decay == false.
        if self.l2 != 0.0 && !self.l2_is_weight_decay {
            let l2_f = self.l2 as f32;
            for (g, &w) in grad.iter_mut().zip(weights.iter()) {
                *g += l2_f * w;
            }
        }

        // 3. L2-norm gradient clipping.
        if self.grad_clip > 0.0 {
            let norm_sq: f64 = grad.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
            let grad_norm = norm_sq.sqrt();
            if grad_norm >= self.grad_clip && grad_norm > 0.0 {
                let scale = (self.grad_clip / grad_norm) as f32;
                for g in grad.iter_mut() {
                    *g *= scale;
                }
            }
        }

        // 4. Algorithm-specific parameter update step.
        match self.kind {
            OptimizerKind::Adam => {
                if state.mom1.is_empty() {
                    state.mom1.resize(n, 0.0_f32);
                    state.mom2.resize(n, 0.0_f32);
                }
                let b1 = self.beta1;
                let b2 = self.beta2;
                let fix1 = 1.0 - b1.powf(t as f64);
                let fix2 = 1.0 - b2.powf(t as f64);
                let lr_eff = (self.learn_rate * fix2.sqrt() / fix1 * lr_scale) as f32;
                let b1_f = b1 as f32;
                let b2_f = b2 as f32;
                let one_minus_b1 = (1.0 - b1) as f32;
                let one_minus_b2 = (1.0 - b2) as f32;
                let eps_f = self.eps as f32;

                for i in 0..n {
                    let g = grad[i];
                    let m1 = b1_f * state.mom1[i] + one_minus_b1 * g;
                    let m2 = b2_f * state.mom2[i] + one_minus_b2 * g * g;
                    state.mom1[i] = m1;
                    state.mom2[i] = m2;
                    weights[i] -= lr_eff * (m1 / (m2.sqrt() + eps_f));
                }
            }
            OptimizerKind::Sgd => {
                let step_lr = (lr_scale * self.learn_rate) as f32;
                for (w, &g) in weights.iter_mut().zip(grad.iter()) {
                    *w -= step_lr * g;
                }
            }
            OptimizerKind::RAdam => {
                if state.mom1.is_empty() {
                    state.mom1.resize(n, 0.0_f32);
                    state.mom2.resize(n, 0.0_f32);
                }
                let b1 = self.beta1;
                let b2 = self.beta2;
                let b1_f = b1 as f32;
                let b2_f = b2 as f32;
                let one_minus_b1 = (1.0 - b1) as f32;
                let one_minus_b2 = (1.0 - b2) as f32;
                let eps_f = self.eps as f32;

                for ((&g, m1), m2) in grad
                    .iter()
                    .zip(state.mom1.iter_mut())
                    .zip(state.mom2.iter_mut())
                {
                    *m2 = b2_f * *m2 + one_minus_b2 * g * g;
                    *m1 = b1_f * *m1 + one_minus_b1 * g;
                }

                // Match upstream thinc/optimizers.py::_radam (lines 262 & 285): step = nr_update + 1.
                let step = (t + 1) as f64;
                let beta2_t = b2.powf(step);
                let n_sma_max = 2.0 / (1.0 - b2) - 1.0;
                let n_sma = n_sma_max - 2.0 * step * beta2_t / (1.0 - beta2_t);
                let bias_corr1 = 1.0 - b1.powf(step);

                if n_sma >= 5.0 {
                    let rect = ((1.0 - beta2_t) * (n_sma - 4.0) / (n_sma_max - 4.0)
                        * (n_sma - 2.0)
                        / n_sma
                        * n_sma_max
                        / (n_sma_max - 2.0))
                        .sqrt();
                    let step_size = (rect / bias_corr1 * self.learn_rate * lr_scale) as f32;
                    for ((w, &m1), &m2) in weights
                        .iter_mut()
                        .zip(state.mom1.iter())
                        .zip(state.mom2.iter())
                    {
                        *w -= step_size * (m1 / (m2.sqrt() + eps_f));
                    }
                } else {
                    let step_size = (1.0 / bias_corr1 * self.learn_rate * lr_scale) as f32;
                    for (w, &m1) in weights.iter_mut().zip(state.mom1.iter()) {
                        *w -= step_size * m1;
                    }
                }
            }
        }

        // 5. Zero gradients after step.
        grad.fill(0.0_f32);

        // 6. Decoupled weight decay (AdamW) AFTER parameter update and BEFORE EMA update.
        if self.l2 != 0.0 && self.l2_is_weight_decay {
            let decay_factor = (lr_scale * self.learn_rate * self.l2) as f32;
            for w in weights.iter_mut() {
                *w -= decay_factor * *w;
            }
        }

        // 7. Exponential moving average update matching thinc Ops.update_averages.
        if use_averages {
            let ema = state.average.get_or_insert_with(|| vec![0.0_f32; n]);
            let decay = ((1.0 + (t as f64)) / (10.0 + (t as f64))).min(EMA_MAX_DECAY);
            let one_minus_decay = (1.0 - decay) as f32;
            for (e, &w) in ema.iter_mut().zip(weights.iter()) {
                *e -= one_minus_decay * (*e - w);
            }
        }

        Ok(())
    }

    /// Deterministically walk `model` in BFS order and update every parameter carrying an
    /// accumulated gradient using the default namespace `""`, preserving device residency.
    pub fn update_model(&mut self, model: &mut Model, ops: &dyn Ops) -> Result<()> {
        self.update_model_named("", model, ops)
    }

    /// Deterministically walk `model` in BFS order under `namespace` (e.g. pipeline component name)
    /// to prevent key collisions across multiple components sharing one [`Optimizer`].
    pub fn update_model_named(
        &mut self,
        namespace: &str,
        model: &mut Model,
        ops: &dyn Ops,
    ) -> Result<()> {
        let paths = model.bfs_paths();
        for path in paths {
            let node_hash = compute_node_key(namespace, &path);
            let Some(node) = model.node_at_path_mut(&path) else {
                continue;
            };
            let grad_names: Vec<String> = node
                .grads
                .keys()
                .filter(|name| node.has_param(name))
                .cloned()
                .collect();

            for param_name in grad_names {
                let key = (node_hash, param_name.clone());
                let Some(Some(param_arr)) = node.params.get_mut(&param_name) else {
                    continue;
                };
                let Some(grad_arr) = node.grads.get_mut(&param_name) else {
                    continue;
                };

                if param_arr.is_host() && grad_arr.is_host() {
                    let w_slice = param_arr.as_f32_slice_mut().ok_or_else(|| {
                        SpacyError::Tensor(format!(
                            "optimizer expected host f32 parameter '{param_name}'"
                        ))
                    })?;
                    let g_slice = grad_arr.as_f32_slice_mut().ok_or_else(|| {
                        SpacyError::Tensor(format!(
                            "optimizer expected host f32 gradient '{param_name}'"
                        ))
                    })?;
                    self.step_param(&key, w_slice, g_slice)?;
                } else {
                    // DQ-162 residency-preserving host roundtrip for device-resident 1D/2D f32 tensors.
                    let param_was_device = !param_arr.is_host();
                    let (mut host_w, shape) = ndarray_to_host_vec(param_arr, ops)?;
                    let (mut host_g, grad_shape) = ndarray_to_host_vec(grad_arr, ops)?;
                    if shape != grad_shape {
                        return Err(SpacyError::Tensor(format!(
                            "optimizer shape mismatch for '{param_name}': param {shape:?} vs grad {grad_shape:?}"
                        )));
                    }
                    self.step_param(&key, &mut host_w, &mut host_g)?;
                    *param_arr = host_vec_to_ndarray(host_w, &shape, param_was_device, ops)?;
                }
                node.grads.remove(&param_name);
            }
        }
        Ok(())
    }

    /// Temporarily swap recorded EMA averages into `model` (default namespace `""`), execute `f`,
    /// and unconditionally restore the original training weights even if `f` returns `Err`.
    pub fn with_averages<R>(
        &self,
        model: &mut Model,
        ops: &dyn Ops,
        f: impl FnOnce(&Model) -> Result<R>,
    ) -> Result<R> {
        self.with_averages_named("", model, ops, f)
    }

    /// Temporarily swap recorded EMA averages under `namespace` into `model`, execute `f`,
    /// and unconditionally restore the original training weights even on error.
    pub fn with_averages_named<R>(
        &self,
        namespace: &str,
        model: &mut Model,
        ops: &dyn Ops,
        f: impl FnOnce(&Model) -> Result<R>,
    ) -> Result<R> {
        if !self.use_averages {
            return f(model);
        }

        let paths = model.bfs_paths();
        let mut backups: Vec<(Vec<usize>, String, NdArray)> = Vec::new();

        for path in &paths {
            let node_hash = compute_node_key(namespace, path);
            let Some(node) = model.node_at_path_mut(path) else {
                continue;
            };
            let param_names: Vec<String> = node.params.keys().cloned().collect();
            for param_name in param_names {
                let key = (node_hash, param_name.clone());
                let Some(avg_slice) = self.average_for(&key) else {
                    continue;
                };
                let Some(Some(cur_arr)) = node.params.get_mut(&param_name) else {
                    continue;
                };
                let was_device = !cur_arr.is_host();
                let shape = cur_arr.shape().to_vec();
                let swapped = match host_vec_to_ndarray(avg_slice.to_vec(), &shape, was_device, ops)
                {
                    Ok(arr) => arr,
                    Err(err) => {
                        restore_backups(model, backups);
                        return Err(err);
                    }
                };
                let original = std::mem::replace(cur_arr, swapped);
                backups.push((path.clone(), param_name, original));
            }
        }

        let result = f(model);
        restore_backups(model, backups);
        result
    }

    /// Permanently apply recorded EMA averages into `model` (default namespace `""`).
    pub fn apply_averages(&self, model: &mut Model, ops: &dyn Ops) -> Result<()> {
        self.apply_averages_named("", model, ops)
    }

    /// Permanently apply recorded EMA averages under `namespace` into `model`.
    pub fn apply_averages_named(
        &self,
        namespace: &str,
        model: &mut Model,
        ops: &dyn Ops,
    ) -> Result<()> {
        if !self.use_averages {
            return Ok(());
        }
        let paths = model.bfs_paths();
        for path in paths {
            let node_hash = compute_node_key(namespace, &path);
            let Some(node) = model.node_at_path_mut(&path) else {
                continue;
            };
            let param_names: Vec<String> = node.params.keys().cloned().collect();
            for param_name in param_names {
                let key = (node_hash, param_name.clone());
                let Some(avg_slice) = self.average_for(&key) else {
                    continue;
                };
                let Some(Some(cur_arr)) = node.params.get_mut(&param_name) else {
                    continue;
                };
                let was_device = !cur_arr.is_host();
                let shape = cur_arr.shape().to_vec();
                let updated = host_vec_to_ndarray(avg_slice.to_vec(), &shape, was_device, ops)?;
                *cur_arr = updated;
            }
        }
        Ok(())
    }
}

fn restore_backups(model: &mut Model, backups: Vec<(Vec<usize>, String, NdArray)>) {
    for (path, param_name, original) in backups {
        if let Some(node) = model.node_at_path_mut(&path) {
            node.params.insert(param_name, Some(original));
        }
    }
}

fn ndarray_to_host_vec(arr: &NdArray, ops: &dyn Ops) -> Result<(Vec<f32>, Vec<usize>)> {
    let shape = arr.shape().to_vec();
    if arr.is_host() {
        let slice = arr.as_f32_slice().ok_or_else(|| {
            SpacyError::Tensor(String::from("expected f32 NdArray for optimizer"))
        })?;
        return Ok((slice.to_vec(), shape));
    }
    match shape.len() {
        1 => {
            let d1 = Floats1d::try_from(arr.clone())?;
            let host = ops.to_host_f32_1d(&d1)?;
            Ok((host.into_vec()?, shape))
        }
        2 => {
            let d2 = Floats2d::try_from(arr.clone())?;
            let host = ops.to_host_f32(&d2)?;
            Ok((host.into_vec()?, shape))
        }
        rank => Err(SpacyError::Tensor(format!(
            "device-resident rank-{rank} parameter cannot be transferred to host by current Ops"
        ))),
    }
}

fn host_vec_to_ndarray(
    data: Vec<f32>,
    shape: &[usize],
    to_device: bool,
    ops: &dyn Ops,
) -> Result<NdArray> {
    if !to_device {
        return NdArray::from_f32(shape.to_vec(), data);
    }
    match shape.len() {
        1 => {
            let h = Floats1d::from_vec(data);
            let dev = ops.to_device_f32_1d(&h)?;
            Ok(dev.into())
        }
        2 => {
            let h = Floats2d::from_vec(shape[0], shape[1], data)?;
            let dev = ops.to_device_f32(&h)?;
            Ok(dev.into())
        }
        rank => Err(SpacyError::Tensor(format!(
            "cannot transfer rank-{rank} parameter back to device with current Ops"
        ))),
    }
}

fn validate_non_negative(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "optimizer parameter '{name}' must be finite and >= 0.0, got {value}"
        )));
    }
    Ok(())
}

fn validate_beta(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 || value >= 1.0 {
        return Err(SpacyError::InvalidInput(format!(
            "optimizer parameter '{name}' must be in (0.0, 1.0), got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use spacy_ml::thinc::layers::linear;
    use spacy_ml::thinc::model::ModelContext;
    use spacy_ml::thinc::random::Rng;
    use spacy_tensor::CpuOps;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn optimizer_types_are_send_and_sync() {
        assert_send_sync::<OptimizerKind>();
        assert_send_sync::<AdamConfig>();
        assert_send_sync::<SgdConfig>();
        assert_send_sync::<Optimizer>();
    }

    #[test]
    fn optimizer_validates_hyperparameters_and_nan_gradients() {
        let bad_beta = AdamConfig {
            beta1: FloatSchedule::constant(1.0).unwrap(),
            ..AdamConfig::default()
        };
        assert!(Optimizer::adam(bad_beta).is_err());

        let bad_eps = AdamConfig {
            eps: FloatSchedule::constant(0.0).unwrap(),
            ..AdamConfig::default()
        };
        assert!(Optimizer::adam(bad_eps).is_err());

        let mut opt = Optimizer::adam(AdamConfig::default()).unwrap();
        let key = (compute_node_key("tagger", &[]), String::from("W"));
        let mut w = vec![1.0_f32, 2.0];
        let mut bad_g = vec![f32::NAN, 0.1];
        assert!(matches!(
            opt.step_param(&key, &mut w, &mut bad_g),
            Err(SpacyError::Tensor(_))
        ));
        let mut wrong_len_g = vec![0.1_f32];
        assert!(matches!(
            opt.step_param(&key, &mut w, &mut wrong_len_g),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn with_averages_restores_training_weights_on_error_and_namespaces_isolate() {
        let ops = CpuOps::deterministic();
        let ctx = ModelContext::new(&ops, &[], true);
        let mut rng = Rng::seed_from_u64(42);

        let mut model_a = linear(Some(2), Some(3));
        model_a.initialize(None, None, &ctx, &mut rng).unwrap();
        let mut model_b = model_a.clone();

        let mut opt = Optimizer::adam(AdamConfig::default()).unwrap();
        model_a
            .inc_grad("W", NdArray::from_f32(vec![2, 3], vec![0.5; 6]).unwrap())
            .unwrap();
        model_b
            .inc_grad("W", NdArray::from_f32(vec![2, 3], vec![-0.5; 6]).unwrap())
            .unwrap();

        opt.update_model_named("tagger", &mut model_a, &ops)
            .unwrap();
        opt.update_model_named("ner", &mut model_b, &ops).unwrap();

        let trained_w_a = model_a.get_param("W").unwrap().clone();
        let trained_w_b = model_b.get_param("W").unwrap().clone();
        assert_ne!(trained_w_a, trained_w_b);

        // Error inside with_averages_named must still restore original training weights.
        let err_res: Result<()> = opt.with_averages_named("tagger", &mut model_a, &ops, |m| {
            assert_ne!(m.get_param("W").unwrap(), &trained_w_a);
            Err(SpacyError::InvalidInput(String::from(
                "simulated eval failure",
            )))
        });
        assert!(err_res.is_err());
        assert_eq!(model_a.get_param("W").unwrap(), &trained_w_a);

        // Permanent apply_averages_named replaces weights with EMA.
        opt.apply_averages_named("tagger", &mut model_a, &ops)
            .unwrap();
        assert_ne!(model_a.get_param("W").unwrap(), &trained_w_a);
    }
}
