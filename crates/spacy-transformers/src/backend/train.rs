//! Pure safe Rust transformer training extensions over `candle` inspired by `burn`,
//! `udpipe-resf`, and `stanza-resf`: [`GradAccumulator`], peak-normalized [`clip_grad_norm_l2`],
//! and decoupled [`TrfAdamW`] integrated with [`spacy_training::schedule::FloatSchedule`] (`DQ-284`, `DQ-285`).

use std::collections::BTreeMap;

use spacy_infra::error::{Result, SpacyError};
use spacy_training::schedule::FloatSchedule;

use crate::backend::device::TrfTensor;
use crate::backend::params::TrfVarStore;
use crate::backend::vjp::TrfGradMap;
use crate::error::map_candle_err;

// DD:DQ-284 — Implement candle training extensions (gradient accumulation, L2 norm clipping, decoupled AdamW) in pure safe Rust without adding burn as a dependency.
// DD:DQ-285 — Enforce finite gradient checks, peak-normalized global L2 clipping, and FloatSchedule integration.

/// Default AdamW learning rate (`5e-5`).
pub const DEFAULT_TRF_LR: f64 = 5e-5;
/// Default AdamW first-moment decay (`0.9`).
pub const DEFAULT_TRF_BETA1: f64 = 0.9;
/// Default AdamW second-moment decay (`0.999`).
pub const DEFAULT_TRF_BETA2: f64 = 0.999;
/// Default AdamW numerical stability epsilon (`1e-8`).
pub const DEFAULT_TRF_EPS: f64 = 1e-8;
/// Default AdamW decoupled weight decay (`0.01`).
pub const DEFAULT_TRF_WEIGHT_DECAY: f64 = 0.01;

/// Micro-batch and multi-listener gradient accumulator (`Send + Sync`).
#[derive(Debug, Clone, Default)]
pub struct GradAccumulator {
    accumulated: Option<TrfGradMap>,
    steps: usize,
}

impl GradAccumulator {
    /// Create an empty [`GradAccumulator`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the number of accumulated gradient contributions since the last [`Self::finish`] or [`Self::clear`].
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Return `true` when zero contributions have been accumulated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.steps == 0
    }

    /// Clear all accumulated gradients and reset the step count to zero.
    pub fn clear(&mut self) {
        self.accumulated = None;
        self.steps = 0;
    }

    /// Accumulate a gradient map after verifying finiteness and shape consistency.
    pub fn accumulate(&mut self, grads: &TrfGradMap) -> Result<()> {
        if grads.has_non_finite()? {
            return Err(SpacyError::Tensor(String::from(
                "GradAccumulator rejected gradients containing non-finite (NaN/Inf) values",
            )));
        }
        match &mut self.accumulated {
            Some(store) => store.accumulate(grads)?,
            None => {
                let mut fresh = TrfGradMap::new();
                fresh.accumulate(grads)?;
                self.accumulated = Some(fresh);
            }
        }
        self.steps += 1;
        Ok(())
    }

    /// Drain and return the accumulated gradients, optionally dividing by the accumulated step count.
    ///
    /// Returns [`SpacyError::InvalidInput`] if zero contributions were accumulated.
    pub fn finish(&mut self, average: bool) -> Result<TrfGradMap> {
        if self.steps == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "cannot finish GradAccumulator with zero accumulated steps",
            )));
        }
        let steps = self.steps;
        let mut store = self.accumulated.take().ok_or_else(|| {
            SpacyError::Internal(String::from("GradAccumulator internal buffer missing"))
        })?;
        self.steps = 0;
        if average && steps > 1 {
            store.scale(1.0 / (steps as f64))?;
        }
        Ok(store)
    }
}

/// Clip all gradients in `grads` jointly so their global L2 norm does not exceed `max_norm`.
///
/// Uses overflow-safe peak-normalized aggregation (`max_peak * sqrt(sum((g / max_peak)^2))`)
/// and returns the pre-clip global L2 norm. Rejects `max_norm <= 0.0` (or non-finite) with
/// [`SpacyError::InvalidInput`] and non-finite gradients with [`SpacyError::Tensor`] without
/// mutating `grads`.
pub fn clip_grad_norm_l2(grads: &mut TrfGradMap, max_norm: f64) -> Result<f64> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "clip_grad_norm_l2 requires finite max_norm > 0.0, got {max_norm}"
        )));
    }
    if grads.is_empty() {
        return Ok(0.0);
    }

    // Pass 1: validate finiteness across every gradient and find the global peak absolute value.
    let mut peaks: Vec<(&str, f64)> = Vec::with_capacity(grads.len());
    let mut max_peak = 0.0_f64;
    for (name, grad) in grads.iter() {
        let vals = grad.to_vec_f32()?;
        let mut local_peak = 0.0_f64;
        for &v in &vals {
            if !v.is_finite() {
                return Err(SpacyError::Tensor(format!(
                    "clip_grad_norm_l2 encountered non-finite gradient in parameter '{name}'"
                )));
            }
            let a = f64::from(v).abs();
            if a > local_peak {
                local_peak = a;
            }
        }
        if local_peak > max_peak {
            max_peak = local_peak;
        }
        peaks.push((name, local_peak));
    }

    if max_peak == 0.0 {
        return Ok(0.0);
    }

    // Pass 2: peak-normalized sum of squares in f64 prevents overflow on large gradients.
    let mut scaled_sq_sum = 0.0_f64;
    for (name, local_peak) in peaks {
        if local_peak == 0.0 {
            continue;
        }
        if let Some(grad) = grads.get(name) {
            let vals = grad.to_vec_f32()?;
            for &v in &vals {
                let s = f64::from(v) / max_peak;
                scaled_sq_sum += s * s;
            }
        }
    }

    let total_norm = max_peak * scaled_sq_sum.sqrt();
    if !total_norm.is_finite() {
        return Err(SpacyError::Tensor(format!(
            "clip_grad_norm_l2 computed non-finite global norm: {total_norm}"
        )));
    }

    if total_norm > max_norm {
        let scale = max_norm / total_norm;
        grads.scale(scale)?;
    }

    Ok(total_norm)
}

/// Configuration for decoupled [`TrfAdamW`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrfAdamWConfig {
    /// Base learning rate (`>= 0.0`).
    pub lr: f64,
    /// First-moment exponential decay rate in `[0.0, 1.0)`.
    pub beta1: f64,
    /// Second-moment exponential decay rate in `[0.0, 1.0)`.
    pub beta2: f64,
    /// Denominator stability constant (`> 0.0`).
    pub eps: f64,
    /// Decoupled weight decay coefficient (`>= 0.0`).
    pub weight_decay: f64,
    /// Optional global L2 gradient norm clipping threshold (`> 0.0`).
    pub max_grad_norm: Option<f64>,
    /// Parameter-name substrings excluded from decoupled weight decay (e.g. `"bias"`, `"LayerNorm"`).
    pub no_decay_patterns: Vec<String>,
}

impl Default for TrfAdamWConfig {
    fn default() -> Self {
        Self {
            lr: DEFAULT_TRF_LR,
            beta1: DEFAULT_TRF_BETA1,
            beta2: DEFAULT_TRF_BETA2,
            eps: DEFAULT_TRF_EPS,
            weight_decay: DEFAULT_TRF_WEIGHT_DECAY,
            max_grad_norm: None,
            no_decay_patterns: vec![
                String::from("bias"),
                String::from("LayerNorm"),
                String::from("layer_norm"),
            ],
        }
    }
}

impl TrfAdamWConfig {
    /// Create a configuration with the specified base learning rate.
    #[must_use]
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            ..Self::default()
        }
    }

    /// Set decoupled weight decay.
    #[must_use]
    pub const fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set optional global L2 norm clipping threshold.
    #[must_use]
    pub const fn with_max_grad_norm(mut self, max_grad_norm: Option<f64>) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    /// Validate all optimizer hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "TrfAdamW lr must be finite and >= 0.0, got {}",
                self.lr
            )));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(SpacyError::InvalidInput(format!(
                "TrfAdamW beta1 must be in [0.0, 1.0), got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(SpacyError::InvalidInput(format!(
                "TrfAdamW beta2 must be in [0.0, 1.0), got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "TrfAdamW eps must be finite and > 0.0, got {}",
                self.eps
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "TrfAdamW weight_decay must be finite and >= 0.0, got {}",
                self.weight_decay
            )));
        }
        if let Some(norm) = self.max_grad_norm
            && (!norm.is_finite() || norm <= 0.0)
        {
            return Err(SpacyError::InvalidInput(format!(
                "TrfAdamW max_grad_norm must be finite and > 0.0, got {norm}"
            )));
        }
        Ok(())
    }

    fn should_apply_decay(&self, param_name: &str) -> bool {
        self.weight_decay > 0.0
            && !self
                .no_decay_patterns
                .iter()
                .any(|pat| !pat.is_empty() && param_name.contains(pat.as_str()))
    }
}

/// Summary statistics returned by [`TrfAdamW::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrfOptimStepStats {
    /// Number of parameters updated.
    pub updated_params: usize,
    /// Number of parameters in the store skipped (no gradient present).
    pub skipped_params: usize,
    /// Pre-clip global L2 gradient norm (if clipping was enabled).
    pub pre_clip_norm: Option<f64>,
    /// Active learning rate applied during this step.
    pub learning_rate: f64,
    /// Completed optimizer global step count.
    pub global_step: u64,
}

#[derive(Debug, Clone)]
struct AdamMomentState {
    step: u64,
    exp_avg: TrfTensor,
    exp_avg_sq: TrfTensor,
}

/// Pure safe Rust decoupled AdamW optimizer for [`TrfVarStore`] with [`FloatSchedule`] integration.
#[derive(Debug, Clone)]
pub struct TrfAdamW {
    config: TrfAdamWConfig,
    lr_schedule: Option<FloatSchedule>,
    global_step: u64,
    state: BTreeMap<String, AdamMomentState>,
}

impl TrfAdamW {
    /// Construct a validated [`TrfAdamW`] optimizer.
    pub fn new(config: TrfAdamWConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            lr_schedule: None,
            global_step: 0,
            state: BTreeMap::new(),
        })
    }

    /// Attach a [`FloatSchedule`] controlling per-step learning rates.
    #[must_use]
    pub fn with_lr_schedule(mut self, schedule: FloatSchedule) -> Self {
        let initial = schedule.peek();
        if initial.is_finite() && initial >= 0.0 {
            self.config.lr = initial;
        }
        self.lr_schedule = Some(schedule);
        self
    }

    /// Return whether an explicit [`FloatSchedule`] is attached to this optimizer.
    #[must_use]
    pub const fn has_lr_schedule(&self) -> bool {
        self.lr_schedule.is_some()
    }

    /// Return the current active learning rate.
    #[must_use]
    pub const fn learning_rate(&self) -> f64 {
        self.config.lr
    }

    /// Manually update the learning rate.
    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "learning rate must be finite and >= 0.0, got {lr}"
            )));
        }
        self.config.lr = lr;
        Ok(())
    }

    /// Advance the attached [`FloatSchedule`] (if present) and update the active learning rate.
    pub fn step_schedules(&mut self) -> Result<f64> {
        if let Some(sched) = &mut self.lr_schedule {
            let next_lr = sched.step();
            if !next_lr.is_finite() || next_lr < 0.0 {
                return Err(SpacyError::InvalidInput(format!(
                    "FloatSchedule produced invalid learning rate {next_lr}"
                )));
            }
            self.config.lr = next_lr;
        }
        Ok(self.config.lr)
    }

    /// Return the number of completed optimizer steps.
    #[must_use]
    pub const fn global_step(&self) -> u64 {
        self.global_step
    }

    /// Apply one atomic decoupled AdamW update to `store` using `grads`.
    ///
    /// Stages every parameter and moment update before mutating `store` so any validation
    /// error leaves all weights and moments untouched.
    pub fn step(&mut self, store: &TrfVarStore, grads: &TrfGradMap) -> Result<TrfOptimStepStats> {
        if grads.has_non_finite()? {
            return Err(SpacyError::Tensor(String::from(
                "TrfAdamW::step rejected gradients containing non-finite (NaN/Inf) values",
            )));
        }

        let mut working_grads = grads.clone();
        let pre_clip_norm = if let Some(max_norm) = self.config.max_grad_norm {
            Some(clip_grad_norm_l2(&mut working_grads, max_norm)?)
        } else {
            None
        };

        let vars = store.sorted_vars()?;
        let lr = self.config.lr;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let eps = self.config.eps;

        let mut staged: Vec<(
            String,
            candle_core::Var,
            candle_core::Tensor,
            AdamMomentState,
        )> = Vec::new();
        let mut skipped = 0usize;

        for (name, var) in vars {
            let Some(grad_wrap) = working_grads.get(&name) else {
                skipped += 1;
                continue;
            };
            let grad = grad_wrap.inner().detach();
            if grad.dims() != var.dims() {
                return Err(SpacyError::Tensor(format!(
                    "TrfAdamW gradient shape mismatch for '{name}': expected {:?}, got {:?}",
                    var.dims(),
                    grad.dims()
                )));
            }
            if grad.dtype() != var.dtype() {
                return Err(SpacyError::Tensor(format!(
                    "TrfAdamW gradient dtype mismatch for '{name}': expected {:?}, got {:?}",
                    var.dtype(),
                    grad.dtype()
                )));
            }

            let mut p_val = var.as_detached_tensor();
            if self.config.should_apply_decay(&name) {
                p_val = p_val
                    .affine(1.0 - lr * self.config.weight_decay, 0.0)
                    .map_err(|err| map_candle_err("AdamW decoupled decay", err))?;
            }

            let prev = self.state.get(&name);
            let next_step = prev.map_or(1, |s| s.step.saturating_add(1));

            let prev_m = match prev {
                Some(s) => s.exp_avg.inner().detach(),
                None => p_val
                    .zeros_like()
                    .map_err(|err| map_candle_err("AdamW init m", err))?,
            };
            let prev_v = match prev {
                Some(s) => s.exp_avg_sq.inner().detach(),
                None => p_val
                    .zeros_like()
                    .map_err(|err| map_candle_err("AdamW init v", err))?,
            };

            let m = prev_m
                .affine(b1, 0.0)
                .and_then(|a| a.add(&grad.affine(1.0 - b1, 0.0)?))
                .map_err(|err| map_candle_err("AdamW update m", err))?
                .detach();
            let v = prev_v
                .affine(b2, 0.0)
                .and_then(|a| a.add(&grad.sqr()?.affine(1.0 - b2, 0.0)?))
                .map_err(|err| map_candle_err("AdamW update v", err))?
                .detach();

            let bc1 = 1.0 - b1.powf(next_step as f64);
            let bc2 = 1.0 - b2.powf(next_step as f64);
            let step_size = lr / bc1;

            let denom = v
                .affine(1.0 / bc2, 0.0)
                .and_then(|t| t.sqrt())
                .and_then(|t| t.affine(1.0, eps))
                .map_err(|err| map_candle_err("AdamW denominator", err))?;
            let delta = m
                .div(&denom)
                .and_then(|t| t.affine(step_size, 0.0))
                .map_err(|err| map_candle_err("AdamW delta", err))?;
            let new_param = p_val
                .sub(&delta)
                .map_err(|err| map_candle_err("AdamW parameter subtract", err))?
                .detach();

            let check_wrap = TrfTensor::from_candle(new_param.clone());
            if !check_wrap.is_all_finite()? {
                return Err(SpacyError::Tensor(format!(
                    "TrfAdamW update produced non-finite values for parameter '{name}'"
                )));
            }

            staged.push((
                name,
                var,
                new_param,
                AdamMomentState {
                    step: next_step,
                    exp_avg: TrfTensor::from_candle(m),
                    exp_avg_sq: TrfTensor::from_candle(v),
                },
            ));
        }

        let updated_params = staged.len();
        for (name, var, new_param, mstate) in staged {
            var.set(&new_param)
                .map_err(|err| map_candle_err("AdamW Var::set", err))?;
            self.state.insert(name, mstate);
        }
        self.global_step = self.global_step.saturating_add(1);

        Ok(TrfOptimStepStats {
            updated_params,
            skipped_params: skipped,
            pre_clip_norm,
            learning_rate: lr,
            global_step: self.global_step,
        })
    }
}
