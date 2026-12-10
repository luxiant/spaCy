//! Object-safe learning-rate and batch-size schedules (`Schedule`, [`FloatSchedule`],
//! and 8 built-in schedules matching `thinc/schedules.py` plus `PlateauSchedule`) (`DQ-184`).

use std::fmt;

use spacy_infra::error::{Result, SpacyError};

// DD:DQ-184 — Define object-safe Schedule: Send + Sync, FloatSchedule wrapper, and 8 validated pure safe Rust schedules.

/// Object-safe, deterministic, thread-safe scalar schedule contract (`DQ-184`).
pub trait Schedule: Send + Sync + fmt::Debug {
    /// Return the current scheduled value and advance the schedule by one step.
    fn step(&mut self) -> f64;

    /// Inspect the next scheduled value without advancing the step counter.
    fn peek(&self) -> f64;

    /// Return the number of [`Schedule::step`] calls completed so far.
    fn step_count(&self) -> usize;

    /// Reset the schedule back to its initial state (`step_count() == 0`).
    fn reset(&mut self);

    /// Clone this schedule into a new boxed trait object.
    fn clone_box(&self) -> Box<dyn Schedule>;
}

/// Cloneable, `Send + Sync` opaque wrapper around a boxed [`Schedule`] (`DQ-184`).
#[derive(Debug)]
pub struct FloatSchedule(Box<dyn Schedule>);

impl Clone for FloatSchedule {
    fn clone(&self) -> Self {
        Self(self.0.clone_box())
    }
}

impl FloatSchedule {
    /// Wrap a boxed [`Schedule`] implementation.
    #[must_use]
    pub fn from_boxed(inner: Box<dyn Schedule>) -> Self {
        Self(inner)
    }

    /// Construct a constant [`FloatSchedule`], rejecting non-finite or negative values.
    pub fn constant(rate: f64) -> Result<Self> {
        Ok(Self(Box::new(ConstantSchedule::new(rate)?)))
    }

    /// Construct a constant [`FloatSchedule`] from a crate-internal validated constant.
    pub(crate) fn constant_valid(rate: f64) -> Self {
        debug_assert!(rate.is_finite() && rate >= 0.0);
        Self(Box::new(ConstantSchedule { rate, steps: 0 }))
    }

    /// Return the current value and advance by one step.
    pub fn step(&mut self) -> f64 {
        self.0.step()
    }

    /// Inspect the current value without advancing.
    #[must_use]
    pub fn peek(&self) -> f64 {
        self.0.peek()
    }

    /// Return the number of completed steps.
    #[must_use]
    pub fn step_count(&self) -> usize {
        self.0.step_count()
    }

    /// Reset the underlying schedule to its initial state.
    pub fn reset(&mut self) {
        self.0.reset();
    }
}

fn validate_non_negative_finite(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "schedule parameter '{name}' must be finite and >= 0.0, got {value}"
        )));
    }
    Ok(())
}

/// Yield a constant value every step (`constant.v1`).
#[derive(Debug, Clone)]
pub struct ConstantSchedule {
    rate: f64,
    steps: usize,
}

impl ConstantSchedule {
    /// Create a new [`ConstantSchedule`], rejecting non-finite or negative rates.
    pub fn new(rate: f64) -> Result<Self> {
        validate_non_negative_finite("rate", rate)?;
        Ok(Self { rate, steps: 0 })
    }
}

impl Schedule for ConstantSchedule {
    fn step(&mut self) -> f64 {
        self.steps += 1;
        self.rate
    }

    fn peek(&self) -> f64 {
        self.rate
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Yield a constant `rate` for `steps` calls, then delegate to `schedule` (`constant_then.v1`).
#[derive(Debug, Clone)]
pub struct ConstantThenSchedule {
    rate: f64,
    const_steps: usize,
    schedule: FloatSchedule,
    steps: usize,
}

impl ConstantThenSchedule {
    /// Create a new [`ConstantThenSchedule`].
    pub fn new(rate: f64, steps: usize, schedule: FloatSchedule) -> Result<Self> {
        validate_non_negative_finite("rate", rate)?;
        Ok(Self {
            rate,
            const_steps: steps,
            schedule,
            steps: 0,
        })
    }
}

impl Schedule for ConstantThenSchedule {
    fn step(&mut self) -> f64 {
        if self.steps < self.const_steps {
            self.steps += 1;
            self.rate
        } else {
            self.steps += 1;
            self.schedule.step()
        }
    }

    fn peek(&self) -> f64 {
        if self.steps < self.const_steps {
            self.rate
        } else {
            self.schedule.peek()
        }
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.steps = 0;
        self.schedule.reset();
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Hyperbolic decaying schedule: `base_rate / (1.0 + decay * t)` (`decaying.v1`).
#[derive(Debug, Clone)]
pub struct DecayingSchedule {
    base_rate: f64,
    decay: f64,
    initial_t: usize,
    t: usize,
    steps: usize,
}

impl DecayingSchedule {
    /// Create a new [`DecayingSchedule`] starting at step `t` (default `0`).
    pub fn new(base_rate: f64, decay: f64, t: usize) -> Result<Self> {
        validate_non_negative_finite("base_rate", base_rate)?;
        validate_non_negative_finite("decay", decay)?;
        Ok(Self {
            base_rate,
            decay,
            initial_t: t,
            t,
            steps: 0,
        })
    }

    fn eval(&self) -> f64 {
        self.base_rate * (1.0 / (1.0 + self.decay * (self.t as f64)))
    }
}

impl Schedule for DecayingSchedule {
    fn step(&mut self) -> f64 {
        let val = self.eval();
        self.t += 1;
        self.steps += 1;
        val
    }

    fn peek(&self) -> f64 {
        self.eval()
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.t = self.initial_t;
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Compounding geometric growth schedule clamped at `stop` (`compounding.v1`).
///
/// Rejects `stop < start`, `compound <= 0.0`, negative values, or non-finite parameters (`DQ-184`).
#[derive(Debug, Clone)]
pub struct CompoundingSchedule {
    start: f64,
    stop: f64,
    compound: f64,
    curr: f64,
    steps: usize,
}

impl CompoundingSchedule {
    /// Create a new [`CompoundingSchedule`] starting at `start` and capping at `stop`.
    pub fn new(start: f64, stop: f64, compound: f64) -> Result<Self> {
        validate_non_negative_finite("start", start)?;
        validate_non_negative_finite("stop", stop)?;
        if !compound.is_finite() || compound <= 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "compounding parameter 'compound' must be finite and > 0.0, got {compound}"
            )));
        }
        if stop < start {
            return Err(SpacyError::InvalidInput(format!(
                "compounding parameter 'stop' ({stop}) must be >= 'start' ({start})"
            )));
        }
        Ok(Self {
            start,
            stop,
            compound,
            curr: start,
            steps: 0,
        })
    }
}

impl Schedule for CompoundingSchedule {
    fn step(&mut self) -> f64 {
        let val = self.curr.min(self.stop);
        let next = self.curr * self.compound;
        self.curr = if next.is_finite() {
            next.min(self.stop)
        } else {
            self.stop
        };
        self.steps += 1;
        val
    }

    fn peek(&self) -> f64 {
        self.curr.min(self.stop)
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.curr = self.start;
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Howard & Ruder slanted triangular learning rate schedule (`slanted_triangular.v1`).
///
/// Matches `thinc/schedules.py::slanted_triangular` 1:1 for `t <= num_steps` and clamps
/// to `0.0` once `t > num_steps`.
#[derive(Debug, Clone)]
pub struct SlantedTriangularSchedule {
    max_rate: f64,
    num_steps: usize,
    cut_frac: f64,
    ratio: f64,
    decay: f64,
    initial_t: f64,
    t: f64,
    cut: usize,
    steps: usize,
}

impl SlantedTriangularSchedule {
    /// Create a new [`SlantedTriangularSchedule`].
    pub fn new(
        max_rate: f64,
        num_steps: usize,
        cut_frac: f64,
        ratio: f64,
        decay: f64,
        t: f64,
    ) -> Result<Self> {
        validate_non_negative_finite("max_rate", max_rate)?;
        if num_steps == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "slanted_triangular 'num_steps' must be > 0",
            )));
        }
        if !cut_frac.is_finite() || cut_frac <= 0.0 || cut_frac >= 1.0 {
            return Err(SpacyError::InvalidInput(format!(
                "slanted_triangular 'cut_frac' must be in (0.0, 1.0), got {cut_frac}"
            )));
        }
        if !ratio.is_finite() || ratio < 1.0 {
            return Err(SpacyError::InvalidInput(format!(
                "slanted_triangular 'ratio' must be finite and >= 1.0, got {ratio}"
            )));
        }
        validate_non_negative_finite("decay", decay)?;
        validate_non_negative_finite("t", t)?;
        let cut = ((num_steps as f64) * cut_frac) as usize;
        if cut == 0 {
            return Err(SpacyError::InvalidInput(format!(
                "slanted_triangular cut = int(num_steps * cut_frac) must be >= 1 (num_steps={num_steps}, cut_frac={cut_frac})"
            )));
        }
        Ok(Self {
            max_rate,
            num_steps,
            cut_frac,
            ratio,
            decay,
            initial_t: t,
            t,
            cut,
            steps: 0,
        })
    }

    fn eval_at(&self, t_next: f64) -> f64 {
        let cut_f = self.cut as f64;
        let p = if t_next < cut_f {
            t_next / cut_f
        } else {
            1.0 - ((t_next - cut_f) / (cut_f * (1.0 / self.cut_frac - 1.0)))
        };
        let lr = self.max_rate * (1.0 + p * (self.ratio - 1.0)) * (1.0 / self.ratio);
        if t_next > (self.num_steps as f64) {
            lr.max(0.0)
        } else {
            lr
        }
    }

    /// Return the unused `decay` parameter preserved for upstream signature compatibility.
    #[must_use]
    pub const fn decay(&self) -> f64 {
        self.decay
    }
}

impl Schedule for SlantedTriangularSchedule {
    fn step(&mut self) -> f64 {
        self.t += 1.0;
        self.steps += 1;
        self.eval_at(self.t)
    }

    fn peek(&self) -> f64 {
        self.eval_at(self.t + 1.0)
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.t = self.initial_t;
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Linear warmup followed by linear decay to `0.0` (`warmup_linear.v1`).
#[derive(Debug, Clone)]
pub struct WarmupLinearSchedule {
    initial_rate: f64,
    warmup_steps: usize,
    total_steps: usize,
    steps: usize,
}

impl WarmupLinearSchedule {
    /// Create a new [`WarmupLinearSchedule`].
    pub fn new(initial_rate: f64, warmup_steps: usize, total_steps: usize) -> Result<Self> {
        validate_non_negative_finite("initial_rate", initial_rate)?;
        if total_steps == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "warmup_linear 'total_steps' must be > 0",
            )));
        }
        if warmup_steps > total_steps {
            return Err(SpacyError::InvalidInput(format!(
                "warmup_linear 'warmup_steps' ({warmup_steps}) must be <= 'total_steps' ({total_steps})"
            )));
        }
        Ok(Self {
            initial_rate,
            warmup_steps,
            total_steps,
            steps: 0,
        })
    }

    fn eval(&self) -> f64 {
        let factor = if self.steps < self.warmup_steps {
            (self.steps as f64) / (self.warmup_steps.max(1) as f64)
        } else {
            let numer = (self.total_steps as f64) - (self.steps as f64);
            let denom = ((self.total_steps - self.warmup_steps) as f64).max(1.0);
            (numer / denom).max(0.0)
        };
        factor * self.initial_rate
    }
}

impl Schedule for WarmupLinearSchedule {
    fn step(&mut self) -> f64 {
        let val = self.eval();
        self.steps += 1;
        val
    }

    fn peek(&self) -> f64 {
        self.eval()
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Cyclic triangular learning rate schedule (`cyclic_triangular.v1`).
#[derive(Debug, Clone)]
pub struct CyclicTriangularSchedule {
    min_lr: f64,
    max_lr: f64,
    period: usize,
    steps: usize,
}

impl CyclicTriangularSchedule {
    /// Create a new [`CyclicTriangularSchedule`].
    pub fn new(min_lr: f64, max_lr: f64, period: usize) -> Result<Self> {
        validate_non_negative_finite("min_lr", min_lr)?;
        validate_non_negative_finite("max_lr", max_lr)?;
        if max_lr < min_lr {
            return Err(SpacyError::InvalidInput(format!(
                "cyclic_triangular 'max_lr' ({max_lr}) must be >= 'min_lr' ({min_lr})"
            )));
        }
        if period == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "cyclic_triangular 'period' must be > 0",
            )));
        }
        Ok(Self {
            min_lr,
            max_lr,
            period,
            steps: 0,
        })
    }

    fn eval(&self) -> f64 {
        let it = (self.steps + 1) as f64;
        let p = self.period as f64;
        let cycle = (1.0 + it / (2.0 * p)).floor();
        let x = (it / p - 2.0 * cycle + 1.0).abs();
        let relative = (1.0 - x).max(0.0);
        self.min_lr + (self.max_lr - self.min_lr) * relative
    }
}

impl Schedule for CyclicTriangularSchedule {
    fn step(&mut self) -> f64 {
        let val = self.eval();
        self.steps += 1;
        val
    }

    fn peek(&self) -> f64 {
        self.eval()
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

/// Score-driven plateau decay schedule (`plateau.v1`) (`DQ-184`).
///
/// Reduces the learning rate by `factor` (clamped at `min_rate`) whenever [`Self::record_score`]
/// observes `patience` consecutive evaluations without strict improvement over the best score.
#[derive(Debug, Clone)]
pub struct PlateauSchedule {
    initial_rate: f64,
    factor: f64,
    patience: usize,
    min_rate: f64,
    current_rate: f64,
    best_score: Option<f64>,
    bad_epochs: usize,
    steps: usize,
}

impl PlateauSchedule {
    /// Create a new [`PlateauSchedule`].
    pub fn new(initial_rate: f64, factor: f64, patience: usize, min_rate: f64) -> Result<Self> {
        validate_non_negative_finite("initial_rate", initial_rate)?;
        if !factor.is_finite() || factor <= 0.0 || factor >= 1.0 {
            return Err(SpacyError::InvalidInput(format!(
                "plateau 'factor' must be in (0.0, 1.0), got {factor}"
            )));
        }
        if patience == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "plateau 'patience' must be >= 1",
            )));
        }
        validate_non_negative_finite("min_rate", min_rate)?;
        if min_rate > initial_rate {
            return Err(SpacyError::InvalidInput(format!(
                "plateau 'min_rate' ({min_rate}) must be <= 'initial_rate' ({initial_rate})"
            )));
        }
        Ok(Self {
            initial_rate,
            factor,
            patience,
            min_rate,
            current_rate: initial_rate,
            best_score: None,
            bad_epochs: 0,
            steps: 0,
        })
    }

    /// Record an evaluation score; decays the learning rate by `factor` if `patience` is reached.
    pub fn record_score(&mut self, score: f64) -> Result<()> {
        if !score.is_finite() {
            return Err(SpacyError::InvalidInput(format!(
                "plateau score must be finite, got {score}"
            )));
        }
        match self.best_score {
            None => {
                self.best_score = Some(score);
                self.bad_epochs = 0;
            }
            Some(best) if score > best => {
                self.best_score = Some(score);
                self.bad_epochs = 0;
            }
            Some(_) => {
                self.bad_epochs += 1;
                if self.bad_epochs >= self.patience {
                    self.current_rate = (self.current_rate * self.factor).max(self.min_rate);
                    self.bad_epochs = 0;
                }
            }
        }
        Ok(())
    }

    /// Return the best evaluation score observed so far, if any.
    #[must_use]
    pub const fn best_score(&self) -> Option<f64> {
        self.best_score
    }
}

impl Schedule for PlateauSchedule {
    fn step(&mut self) -> f64 {
        self.steps += 1;
        self.current_rate
    }

    fn peek(&self) -> f64 {
        self.current_rate
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn reset(&mut self) {
        self.current_rate = self.initial_rate;
        self.best_score = None;
        self.bad_epochs = 0;
        self.steps = 0;
    }

    fn clone_box(&self) -> Box<dyn Schedule> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn schedules_are_send_and_sync() {
        assert_send_sync::<FloatSchedule>();
        assert_send_sync::<ConstantSchedule>();
        assert_send_sync::<ConstantThenSchedule>();
        assert_send_sync::<DecayingSchedule>();
        assert_send_sync::<CompoundingSchedule>();
        assert_send_sync::<SlantedTriangularSchedule>();
        assert_send_sync::<WarmupLinearSchedule>();
        assert_send_sync::<CyclicTriangularSchedule>();
        assert_send_sync::<PlateauSchedule>();
    }

    #[test]
    fn schedules_reject_invalid_hyperparameters() {
        assert!(ConstantSchedule::new(-0.1).is_err());
        assert!(ConstantSchedule::new(f64::NAN).is_err());
        assert!(CompoundingSchedule::new(10.0, 5.0, 1.5).is_err());
        assert!(CompoundingSchedule::new(1.0, 10.0, 0.0).is_err());
        assert!(SlantedTriangularSchedule::new(1e-3, 0, 0.1, 32.0, 1.0, 0.0).is_err());
        assert!(WarmupLinearSchedule::new(1e-3, 10, 5).is_err());
        assert!(CyclicTriangularSchedule::new(0.1, 0.05, 10).is_err());
        assert!(CyclicTriangularSchedule::new(0.01, 0.1, 0).is_err());
        assert!(PlateauSchedule::new(0.01, 1.0, 2, 1e-4).is_err());
        assert!(PlateauSchedule::new(0.01, 0.5, 0, 1e-4).is_err());
        assert!(PlateauSchedule::new(0.01, 0.5, 2, 0.02).is_err());
    }

    #[test]
    fn plateau_decays_on_stagnation_and_clamps_to_min_rate() {
        let mut p = PlateauSchedule::new(0.1, 0.5, 2, 0.03).unwrap();
        assert!((p.step() - 0.1).abs() < 1e-12);
        p.record_score(0.8).unwrap();
        p.record_score(0.8).unwrap();
        assert!((p.peek() - 0.1).abs() < 1e-12);
        p.record_score(0.79).unwrap();
        assert!((p.peek() - 0.05).abs() < 1e-12);
        p.record_score(0.75).unwrap();
        p.record_score(0.75).unwrap();
        assert!((p.peek() - 0.03).abs() < 1e-12);
        assert!(p.record_score(f64::NAN).is_err());
        p.reset();
        assert!((p.peek() - 0.1).abs() < 1e-12);
        assert_eq!(p.step_count(), 0);
    }
}
