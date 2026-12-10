//! Deterministic pure safe Rust PRNG, weight initializers, and dropout mask generators (`DQ-125`).
//!
//! Uses SplitMix64 seeding into Xoshiro256** so initialization and dropout masks are
//! reproducible across platforms without introducing external random-number crates.

use std::f64::consts::TAU;

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats1d, Floats2d, Floats3d, NdArray};

// DD:DQ-125 — Implement seed-based pure safe Rust PRNG for weight initialization and dropout without external crates.

const DEFAULT_UNIFORM_LO: f32 = -0.1;
const DEFAULT_UNIFORM_HI: f32 = 0.1;
const MIN_BOX_MULLER_U: f64 = 1e-12;

/// Deterministic pure safe Rust pseudo-random number generator (Xoshiro256** seeded via SplitMix64).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// Create a new [`Rng`] from a 64-bit seed using SplitMix64 expansion.
    #[must_use]
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut next_splitmix = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut state = [
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
        ];
        if state == [0, 0, 0, 0] {
            state[0] = 1;
        }
        Self { state }
    }

    /// Generate the next uniform `u64` value.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generate a uniform `f64` in `[0.0, 1.0)`.
    #[must_use]
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generate a uniform `f32` in `[lo, hi)`.
    #[must_use]
    pub fn uniform_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = self.next_f64_unit();
        (f64::from(lo) + u * (f64::from(hi) - f64::from(lo))) as f32
    }

    /// Generate a standard normal `N(0, 1)` sample via Box-Muller transform.
    #[must_use]
    pub fn normal_f32(&mut self, mean: f32, std_dev: f32) -> f32 {
        let u1 = self.next_f64_unit().max(MIN_BOX_MULLER_U);
        let u2 = self.next_f64_unit();
        let z0 = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        (f64::from(mean) + f64::from(std_dev) * z0) as f32
    }

    /// Fill a vector of length `len` with uniform values in `[lo, hi)`.
    #[must_use]
    pub fn uniform_vec(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform_f32(lo, hi)).collect()
    }

    /// Fill a vector of length `len` with normal values `N(mean, std_dev^2)`.
    #[must_use]
    pub fn normal_vec(&mut self, len: usize, mean: f32, std_dev: f32) -> Vec<f32> {
        (0..len).map(|_| self.normal_f32(mean, std_dev)).collect()
    }

    /// Generate a scaled inverted-dropout mask matching Thinc's `Ops.get_dropout_mask`.
    pub fn dropout_mask(&mut self, len: usize, drop: f32) -> Result<Vec<f32>> {
        if !drop.is_finite() || !(0.0..=1.0).contains(&drop) {
            return Err(SpacyError::InvalidInput(format!(
                "dropout rate must be finite in [0.0, 1.0], got {drop}"
            )));
        }
        if drop <= 0.0 {
            return Ok(vec![1.0_f32; len]);
        }
        if drop >= 1.0 {
            return Ok(vec![0.0_f32; len]);
        }
        let scale = 1.0_f32 / (1.0_f32 - drop);
        let drop_f64 = f64::from(drop);
        Ok((0..len)
            .map(|_| {
                if self.next_f64_unit() >= drop_f64 {
                    scale
                } else {
                    0.0_f32
                }
            })
            .collect())
    }
}

/// Supported weight initialization strategies matching `thinc.initializers`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Initializer {
    /// Zero initialization (`zero_init`).
    Zero,
    /// Constant one initialization (used by `LayerNorm` gain `G`).
    Ones,
    /// Uniform initialization in `[lo, hi)` (defaults to `[-0.1, 0.1)`).
    Uniform {
        /// Lower bound (inclusive).
        lo: f32,
        /// Upper bound (exclusive).
        hi: f32,
    },
    /// Glorot/Xavier uniform `U(-sqrt(6 / (shape[0] + shape[1])), +...)`.
    GlorotUniform,
    /// Glorot/Xavier normal `N(0, sqrt(2 / (shape[0] + shape[1])))`.
    GlorotNormal,
    /// He uniform `U(-sqrt(6 / shape[1]), +...)`.
    HeUniform,
    /// He normal `N(0, sqrt(2 / shape[1]))`.
    HeNormal,
}

impl Initializer {
    /// Default Thinc `uniform_init` in `[-0.1, 0.1)`.
    #[must_use]
    pub const fn default_uniform() -> Self {
        Self::Uniform {
            lo: DEFAULT_UNIFORM_LO,
            hi: DEFAULT_UNIFORM_HI,
        }
    }

    /// Allocate and initialize an `f32` [`NdArray`] of the given `shape`.
    pub fn init_ndarray(self, shape: &[usize], rng: &mut Rng) -> Result<NdArray> {
        let mut total = 1usize;
        for &d in shape {
            total = total.checked_mul(d).ok_or_else(|| {
                SpacyError::Tensor(format!("initializer shape {shape:?} overflows usize"))
            })?;
        }
        let data = match self {
            Self::Zero => vec![0.0_f32; total],
            Self::Ones => vec![1.0_f32; total],
            Self::Uniform { lo, hi } => rng.uniform_vec(total, lo, hi),
            Self::GlorotUniform => {
                let fan_sum = shape_fan_sum(shape)?;
                let scale = (6.0_f64 / fan_sum).sqrt() as f32;
                rng.uniform_vec(total, -scale, scale)
            }
            Self::GlorotNormal => {
                let fan_sum = shape_fan_sum(shape)?;
                let scale = (2.0_f64 / fan_sum).sqrt() as f32;
                rng.normal_vec(total, 0.0, scale)
            }
            Self::HeUniform => {
                let fan_in = shape_fan_in(shape)?;
                let scale = (6.0_f64 / fan_in).sqrt() as f32;
                rng.uniform_vec(total, -scale, scale)
            }
            Self::HeNormal => {
                let fan_in = shape_fan_in(shape)?;
                let scale = (2.0_f64 / fan_in).sqrt() as f32;
                rng.normal_vec(total, 0.0, scale)
            }
        };
        NdArray::from_f32(shape.to_vec(), data)
    }

    /// Initialize a 1D `f32` vector.
    pub fn init_1d(self, len: usize, rng: &mut Rng) -> Result<Floats1d> {
        let nd = self.init_ndarray(&[len], rng)?;
        Floats1d::try_from(nd)
    }

    /// Initialize a 2D `f32` matrix.
    pub fn init_2d(self, rows: usize, cols: usize, rng: &mut Rng) -> Result<Floats2d> {
        let nd = self.init_ndarray(&[rows, cols], rng)?;
        Floats2d::try_from(nd)
    }

    /// Initialize a 3D `f32` tensor.
    pub fn init_3d(self, d0: usize, d1: usize, d2: usize, rng: &mut Rng) -> Result<Floats3d> {
        let nd = self.init_ndarray(&[d0, d1, d2], rng)?;
        Floats3d::try_from(nd)
    }
}

fn shape_fan_sum(shape: &[usize]) -> Result<f64> {
    if shape.len() < 2 {
        return Err(SpacyError::Tensor(format!(
            "Glorot initializer requires at least 2D shape, got {shape:?}"
        )));
    }
    let sum = shape[0].saturating_add(shape[1]);
    if sum == 0 {
        return Ok(1.0);
    }
    Ok(sum as f64)
}

fn shape_fan_in(shape: &[usize]) -> Result<f64> {
    if shape.len() < 2 {
        return Err(SpacyError::Tensor(format!(
            "He initializer requires at least 2D shape, got {shape:?}"
        )));
    }
    if shape[1] == 0 {
        return Ok(1.0);
    }
    Ok(shape[1] as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_within_bounds() {
        let mut r1 = Rng::seed_from_u64(42);
        let mut r2 = Rng::seed_from_u64(42);
        let a = r1.uniform_vec(16, -0.5, 0.5);
        let b = r2.uniform_vec(16, -0.5, 0.5);
        assert_eq!(a, b);
        assert!(a.iter().all(|&v| (-0.5..0.5).contains(&v)));

        let mask0 = r1.dropout_mask(8, 0.0).unwrap();
        assert_eq!(mask0, vec![1.0; 8]);
        let mask1 = r1.dropout_mask(8, 1.0).unwrap();
        assert_eq!(mask1, vec![0.0; 8]);
        let mask_half = r1.dropout_mask(100, 0.5).unwrap();
        assert!(
            mask_half
                .iter()
                .all(|&v| v == 0.0 || (v - 2.0).abs() < 1e-6)
        );
        assert!(r1.dropout_mask(4, -0.1).is_err());
        assert!(r1.dropout_mask(4, 1.5).is_err());
    }

    #[test]
    fn initializers_produce_expected_shapes_and_finite_values() {
        let mut rng = Rng::seed_from_u64(7);
        let w = Initializer::GlorotUniform.init_2d(4, 8, &mut rng).unwrap();
        assert_eq!(w.shape(), [4, 8]);
        assert!(w.as_slice().unwrap().iter().all(|v| v.is_finite()));

        let w3 = Initializer::GlorotUniform
            .init_3d(4, 3, 8, &mut rng)
            .unwrap();
        assert_eq!(w3.shape(), [4, 3, 8]);
        assert!(w3.as_slice().unwrap().iter().all(|v| v.is_finite()));

        let b = Initializer::Zero.init_1d(4, &mut rng).unwrap();
        assert_eq!(b.as_slice().unwrap(), &[0.0; 4]);
    }
}
