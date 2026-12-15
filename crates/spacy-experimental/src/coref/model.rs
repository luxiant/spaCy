//! Pure safe Rust coreference neural layers and `@architectures = "spacy-experimental.Coref.v1"`
//! (`DQ-274`).
//!
//! Mirrors upstream `coref_model.py` and `pytorch_coref_model.py` without external deep-learning
//! runtimes:
//! - Unidirectional single-layer LSTM (`LstmOp`, `dim -> dim`)
//! - 9-bucket log-distance pairwise embedding (`DistancePairwiseEncoder`)
//! - Lower-triangular bilinear pruning scorer (`RoughScorer`)
//! - Chunked FFNN anaphoricity scorer (`AnaphoricityScorer`, `LeakyReLU(0.01)` + dummy `1e-7`)

use std::sync::Arc;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::thinc::combinators::chain;
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats1d, Floats2d, Ints2d, NdArray, Ops};

use crate::error::invalid_param;

// DD:DQ-274 — Implement pure safe Rust unidirectional LSTM, 9-bucket distance embedding, RoughScorer, AnaphoricityScorer, and Coref.v1 over existing Ops.

/// Dummy null-antecedent column value matching upstream `pytorch_coref_model.EPSILON`.
pub const COREF_DUMMY_EPSILON: f32 = 1e-7;

/// Number of log-distance buckets in `DistancePairwiseEncoder` (`0..=8`).
pub const COREF_DISTANCE_BUCKETS: usize = 9;

/// Default `LeakyReLU` negative slope matching PyTorch `nn.LeakyReLU()`.
pub const COREF_LEAKY_RELU_SLOPE: f32 = 0.01;

fn rng_unit_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn xavier_uniform_vec(fan_in: usize, fan_out: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let denom = (fan_in + fan_out).max(1) as f64;
    let limit = (6.0_f64 / denom).sqrt();
    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        let u = rng_unit_f64(rng);
        data.push(((u * 2.0 - 1.0) * limit) as f32);
    }
    data
}

fn param_2d(model: &Model, name: &str) -> Result<Floats2d> {
    Floats2d::try_from(model.get_param(name)?.clone())
}

fn param_1d(model: &Model, name: &str) -> Result<Floats1d> {
    Floats1d::try_from(model.get_param(name)?.clone())
}

fn get_attr_usize(model: &Model, name: &str, default: usize) -> Result<usize> {
    match model.attrs.get(name) {
        None => Ok(default),
        Some(ExtValue::Int(v)) if *v >= 0 => Ok(*v as usize),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected non-negative integer attr '{name}', got {other:?}",
            model.name
        ))),
    }
}

fn get_attr_f32(model: &Model, name: &str, default: f32) -> Result<f32> {
    match model.attrs.get(name) {
        None => Ok(default),
        Some(ExtValue::Float(v)) => Ok(*v as f32),
        Some(ExtValue::Int(v)) => Ok(*v as f32),
        Some(other) => Err(SpacyError::Tensor(format!(
            "layer '{}' expected float attr '{name}', got {other:?}",
            model.name
        ))),
    }
}

fn validate_dropout_rate(rate: f32, layer_name: &str) -> Result<f32> {
    if !rate.is_finite() || !(0.0..1.0).contains(&rate) {
        return Err(invalid_param(
            layer_name,
            format!("dropout must be finite and in [0.0, 1.0), got {rate}"),
        ));
    }
    Ok(rate)
}

fn infer_input_width(x: Option<&ThincValue>) -> Option<usize> {
    match x? {
        ThincValue::Floats2d(m) => Some(m.ncols()),
        ThincValue::Floats2dList(xs) => xs.first().map(Floats2d::ncols),
        _ => None,
    }
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn sample_dropout_mask(len: usize, rate: f32, ctx: &ModelContext<'_>, salt: u64) -> Vec<f32> {
    if !ctx.is_train || rate <= 0.0 {
        return vec![1.0_f32; len];
    }
    let scale = 1.0_f32 / (1.0_f32 - rate);
    let mut rng = ctx.rng_for(salt);
    let mut mask = Vec::with_capacity(len);
    for _ in 0..len {
        let keep = (rng_unit_f64(&mut rng) as f32) >= rate;
        mask.push(if keep { scale } else { 0.0_f32 });
    }
    mask
}

fn apply_mask(mat: &Floats2d, mask: &[f32]) -> Result<Floats2d> {
    let s = mat.as_slice()?;
    if s.len() != mask.len() {
        return Err(SpacyError::Tensor(format!(
            "dropout mask length {} != matrix size {}",
            mask.len(),
            s.len()
        )));
    }
    let out: Vec<f32> = s.iter().zip(mask.iter()).map(|(&a, &m)| a * m).collect();
    Floats2d::from_vec(mat.nrows(), mat.ncols(), out)
}

fn add_bias_2d(mat: &Floats2d, bias: &Floats1d) -> Result<Floats2d> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let m_s = mat.as_slice()?;
    let b_s = bias.as_slice()?;
    if b_s.len() != cols {
        return Err(SpacyError::Tensor(format!(
            "bias width {} != matrix ncols {cols}",
            b_s.len()
        )));
    }
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            out[base + c] = m_s[base + c] + b_s[c];
        }
    }
    Floats2d::from_vec(rows, cols, out)
}

fn sum_rows_2d(mat: &Floats2d) -> Result<Floats1d> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let s = mat.as_slice()?;
    let mut acc = vec![0.0_f64; cols];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            acc[c] += f64::from(s[base + c]);
        }
    }
    Ok(Floats1d::from_vec(
        acc.into_iter().map(|v| v as f32).collect(),
    ))
}

fn inc_grad_1d(model: &mut Model, name: &str, grad: Floats1d) -> Result<()> {
    model.inc_grad(name, NdArray::from(grad))
}

fn inc_grad_2d(model: &mut Model, name: &str, grad: Floats2d) -> Result<()> {
    model.inc_grad(name, NdArray::from(grad))
}

/// Map a token index distance `(mention_idx - antecedent_idx)` into one of 9 log-distance buckets
/// (`0..=8`), matching `pytorch_coref_model.DistancePairwiseEncoder.forward`.
#[must_use]
pub fn distance_bucket(mention_idx: usize, antecedent_idx: usize) -> usize {
    let dist = (mention_idx as isize - antecedent_idx as isize).max(1) as usize;
    if dist < 5 {
        dist - 1
    } else {
        let log_d = (dist as f64).log2().floor().min(6.0) as usize;
        (log_d + 2).min(COREF_DISTANCE_BUCKETS - 1)
    }
}

/// Cached forward state for exact BPTT through the unidirectional single-layer LSTM.
struct LstmCache {
    x: Floats2d,
    h_prevs: Floats2d,
    i_gate: Vec<f32>,
    f_gate: Vec<f32>,
    g_gate: Vec<f32>,
    o_gate: Vec<f32>,
    c_prevs: Vec<f32>,
    tanh_c: Vec<f32>,
}

fn lstm_forward(
    x: &Floats2d,
    w_ih: &Floats2d,
    w_hh: &Floats2d,
    b: &Floats1d,
    ops: &dyn Ops,
) -> Result<(Floats2d, LstmCache)> {
    let t_len = x.nrows();
    let dim = x.ncols();
    let hidden = w_hh.ncols();
    if w_ih.nrows() != 4 * hidden
        || w_ih.ncols() != dim
        || w_hh.nrows() != 4 * hidden
        || b.len() != 4 * hidden
    {
        return Err(SpacyError::Tensor(format!(
            "LSTM parameter shape mismatch: x ({t_len}, {dim}), w_ih {:?}, w_hh {:?}, b {}",
            w_ih.shape(),
            w_hh.shape(),
            b.len()
        )));
    }
    if t_len == 0 {
        let empty_h = Floats2d::zeros(0, hidden)?;
        return Ok((
            empty_h,
            LstmCache {
                x: x.clone(),
                h_prevs: Floats2d::zeros(0, hidden)?,
                i_gate: Vec::new(),
                f_gate: Vec::new(),
                g_gate: Vec::new(),
                o_gate: Vec::new(),
                c_prevs: Vec::new(),
                tanh_c: Vec::new(),
            },
        ));
    }

    let x_proj = ops.gemm(x, w_ih, false, true)?;
    let x_proj_s = x_proj.as_slice()?;
    let b_s = b.as_slice()?;

    let mut h_out = vec![0.0_f32; t_len * hidden];
    let mut h_prevs = vec![0.0_f32; t_len * hidden];
    let mut i_gate = vec![0.0_f32; t_len * hidden];
    let mut f_gate = vec![0.0_f32; t_len * hidden];
    let mut g_gate = vec![0.0_f32; t_len * hidden];
    let mut o_gate = vec![0.0_f32; t_len * hidden];
    let mut c_prevs = vec![0.0_f32; t_len * hidden];
    let mut tanh_c = vec![0.0_f32; t_len * hidden];

    let mut h_prev = vec![0.0_f32; hidden];
    let mut c_prev = vec![0.0_f32; hidden];

    for t in 0..t_len {
        let step_base = t * hidden;
        h_prevs[step_base..step_base + hidden].copy_from_slice(&h_prev);
        c_prevs[step_base..step_base + hidden].copy_from_slice(&c_prev);

        let h_prev_mat = Floats2d::from_vec(1, hidden, h_prev.clone())?;
        let h_proj = ops.gemm(&h_prev_mat, w_hh, false, true)?;
        let h_proj_s = h_proj.as_slice()?;
        let x_row = &x_proj_s[t * 4 * hidden..(t + 1) * 4 * hidden];

        for j in 0..hidden {
            let zi = f64::from(x_row[j]) + f64::from(h_proj_s[j]) + f64::from(b_s[j]);
            let zf = f64::from(x_row[hidden + j])
                + f64::from(h_proj_s[hidden + j])
                + f64::from(b_s[hidden + j]);
            let zg = f64::from(x_row[2 * hidden + j])
                + f64::from(h_proj_s[2 * hidden + j])
                + f64::from(b_s[2 * hidden + j]);
            let zo = f64::from(x_row[3 * hidden + j])
                + f64::from(h_proj_s[3 * hidden + j])
                + f64::from(b_s[3 * hidden + j]);

            let iv = sigmoid_f64(zi);
            let fv = sigmoid_f64(zf);
            let gv = zg.tanh();
            let ov = sigmoid_f64(zo);
            let cv = fv * f64::from(c_prev[j]) + iv * gv;
            let tcv = cv.tanh();
            let hv = ov * tcv;

            i_gate[step_base + j] = iv as f32;
            f_gate[step_base + j] = fv as f32;
            g_gate[step_base + j] = gv as f32;
            o_gate[step_base + j] = ov as f32;
            tanh_c[step_base + j] = tcv as f32;
            h_out[step_base + j] = hv as f32;
            h_prev[j] = hv as f32;
            c_prev[j] = cv as f32;
        }
    }

    Ok((
        Floats2d::from_vec(t_len, hidden, h_out)?,
        LstmCache {
            x: x.clone(),
            h_prevs: Floats2d::from_vec(t_len, hidden, h_prevs)?,
            i_gate,
            f_gate,
            g_gate,
            o_gate,
            c_prevs,
            tanh_c,
        },
    ))
}

struct LstmGrads {
    d_x: Floats2d,
    d_w_ih: Floats2d,
    d_w_hh: Floats2d,
    d_b: Floats1d,
}

fn lstm_backward(
    d_h_out: &Floats2d,
    cache: &LstmCache,
    w_ih: &Floats2d,
    w_hh: &Floats2d,
    ops: &dyn Ops,
) -> Result<LstmGrads> {
    let t_len = cache.x.nrows();
    let dim = cache.x.ncols();
    let hidden = w_hh.ncols();
    if d_h_out.nrows() != t_len || d_h_out.ncols() != hidden {
        return Err(SpacyError::Tensor(format!(
            "LSTM backward shape mismatch: d_h_out {:?} vs expected ({t_len}, {hidden})",
            d_h_out.shape()
        )));
    }
    if t_len == 0 {
        return Ok(LstmGrads {
            d_x: Floats2d::zeros(0, dim)?,
            d_w_ih: Floats2d::zeros(4 * hidden, dim)?,
            d_w_hh: Floats2d::zeros(4 * hidden, hidden)?,
            d_b: Floats1d::zeros(4 * hidden),
        });
    }

    let dh_out_s = d_h_out.as_slice()?;
    let mut d_gates = vec![0.0_f32; t_len * 4 * hidden];
    let mut d_b_acc = vec![0.0_f64; 4 * hidden];
    let mut d_h_next = vec![0.0_f64; hidden];
    let mut d_c_next = vec![0.0_f64; hidden];

    for t in (0..t_len).rev() {
        let step_base = t * hidden;
        let gate_base = t * 4 * hidden;
        let mut d_gate_row = vec![0.0_f32; 4 * hidden];

        for j in 0..hidden {
            let dh = f64::from(dh_out_s[step_base + j]) + d_h_next[j];
            let iv = f64::from(cache.i_gate[step_base + j]);
            let fv = f64::from(cache.f_gate[step_base + j]);
            let gv = f64::from(cache.g_gate[step_base + j]);
            let ov = f64::from(cache.o_gate[step_base + j]);
            let cp = f64::from(cache.c_prevs[step_base + j]);
            let tcv = f64::from(cache.tanh_c[step_base + j]);

            let do_t = dh * tcv;
            let dc = dh * ov * (1.0 - tcv * tcv) + d_c_next[j];
            let di_t = dc * gv;
            let df_t = dc * cp;
            let dg_t = dc * iv;

            let d_zi = di_t * iv * (1.0 - iv);
            let d_zf = df_t * fv * (1.0 - fv);
            let d_zg = dg_t * (1.0 - gv * gv);
            let d_zo = do_t * ov * (1.0 - ov);

            d_gate_row[j] = d_zi as f32;
            d_gate_row[hidden + j] = d_zf as f32;
            d_gate_row[2 * hidden + j] = d_zg as f32;
            d_gate_row[3 * hidden + j] = d_zo as f32;

            d_b_acc[j] += d_zi;
            d_b_acc[hidden + j] += d_zf;
            d_b_acc[2 * hidden + j] += d_zg;
            d_b_acc[3 * hidden + j] += d_zo;

            d_c_next[j] = dc * fv;
        }

        d_gates[gate_base..gate_base + 4 * hidden].copy_from_slice(&d_gate_row);
        let d_gate_mat = Floats2d::from_vec(1, 4 * hidden, d_gate_row)?;
        let dh_prev_mat = ops.gemm(&d_gate_mat, w_hh, false, false)?;
        let dh_prev_s = dh_prev_mat.as_slice()?;
        for j in 0..hidden {
            d_h_next[j] = f64::from(dh_prev_s[j]);
        }
    }

    let d_gates_mat = Floats2d::from_vec(t_len, 4 * hidden, d_gates)?;
    let d_x = ops.gemm(&d_gates_mat, w_ih, false, false)?;
    let d_w_ih = ops.gemm(&d_gates_mat, &cache.x, true, false)?;
    let d_w_hh = ops.gemm(&d_gates_mat, &cache.h_prevs, true, false)?;
    let d_b = Floats1d::from_vec(d_b_acc.into_iter().map(|v| v as f32).collect());

    Ok(LstmGrads {
        d_x,
        d_w_ih,
        d_w_hh,
        d_b,
    })
}

/// Standalone pure safe Rust unidirectional single-layer LSTM [`LayerOp`] (`spacy-experimental.Lstm.v1`).
#[derive(Debug, Clone, Copy)]
pub struct LstmOp;

impl LayerOp for LstmOp {
    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let n_i = match model.maybe_get_dim("nI").or_else(|| infer_input_width(x)) {
            Some(v) if v > 0 => v,
            _ => {
                return Err(SpacyError::Tensor(String::from(
                    "Lstm requires nI dimension or non-empty input during init",
                )));
            }
        };
        let n_o = model.maybe_get_dim("nO").unwrap_or(n_i);
        if n_o == 0 {
            return Err(invalid_param("Lstm", "nO must be > 0"));
        }
        model.set_dim("nI", n_i, true)?;
        model.set_dim("nO", n_o, true)?;

        if model.get_param("W_ih").is_err() {
            let w_ih = Floats2d::from_vec(
                4 * n_o,
                n_i,
                xavier_uniform_vec(n_i, n_o, 4 * n_o * n_i, rng),
            )?;
            let w_hh = Floats2d::from_vec(
                4 * n_o,
                n_o,
                xavier_uniform_vec(n_o, n_o, 4 * n_o * n_o, rng),
            )?;
            let b = Floats1d::zeros(4 * n_o);
            model.set_param("W_ih", Some(NdArray::from(w_ih)));
            model.set_param("W_hh", Some(NdArray::from(w_hh)));
            model.set_param("b", Some(NdArray::from(b)));
        }
        Ok(())
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let w_ih = param_2d(model, "W_ih")?;
        let w_hh = param_2d(model, "W_hh")?;
        let b = param_1d(model, "b")?;
        let x = input.into_floats2d()?;
        let (h, cache) = lstm_forward(&x, &w_ih, &w_hh, &b, ctx.ops)?;
        let bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
            let d_h = d_y.into_floats2d()?;
            let w_ih_cur = param_2d(m, "W_ih")?;
            let w_hh_cur = param_2d(m, "W_hh")?;
            let grads = lstm_backward(&d_h, &cache, &w_ih_cur, &w_hh_cur, ops)?;
            inc_grad_2d(m, "W_ih", grads.d_w_ih)?;
            inc_grad_2d(m, "W_hh", grads.d_w_hh)?;
            inc_grad_1d(m, "b", grads.d_b)?;
            Ok(ThincValue::Floats2d(grads.d_x))
        });
        Ok((ThincValue::Floats2d(h), bp))
    }
}

/// Construct a standalone unidirectional single-layer LSTM [`Model`] (`spacy-experimental.Lstm.v1`).
pub fn lstm_layer(n_o: Option<usize>, n_i: Option<usize>) -> Result<Model> {
    if let Some(0) = n_o {
        return Err(invalid_param("Lstm", "nO must be > 0"));
    }
    if let Some(0) = n_i {
        return Err(invalid_param("Lstm", "nI must be > 0"));
    }
    let mut m = Model::new("lstm", Arc::new(LstmOp));
    m.dims.insert(String::from("nO"), n_o);
    m.dims.insert(String::from("nI"), n_i);
    m.params.insert(String::from("W_ih"), None);
    m.params.insert(String::from("W_hh"), None);
    m.params.insert(String::from("b"), None);
    Ok(m)
}

/// Pure safe Rust `CorefClusterer` [`LayerOp`] implementing upstream `pytorch_coref_model.py`:
/// unidirectional LSTM -> Dropout -> RoughScorer (lower-triangular bilinear + top-k) ->
/// 9-bucket DistancePairwiseEncoder -> chunked AnaphoricityScorer (`LeakyReLU(0.01)` + dummy `1e-7`).
#[derive(Debug, Clone, Copy)]
pub struct CorefClustererOp;

impl LayerOp for CorefClustererOp {
    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        let dim = match model.maybe_get_dim("nI").or_else(|| infer_input_width(x)) {
            Some(v) if v > 0 => v,
            _ => {
                return Err(SpacyError::Tensor(String::from(
                    "CorefClusterer requires nI dimension or non-empty input during init",
                )));
            }
        };
        model.set_dim("nI", dim, true)?;

        let dist_emb_size = get_attr_usize(model, "distance_embedding_size", 20)?;
        let hidden_size = get_attr_usize(model, "hidden_size", 1024)?;
        let depth = get_attr_usize(model, "depth", 1)?;
        let antecedent_limit = get_attr_usize(model, "antecedent_limit", 50)?;
        let antecedent_batch_size = get_attr_usize(model, "antecedent_batch_size", 512)?;
        let _dropout =
            validate_dropout_rate(get_attr_f32(model, "dropout_rate", 0.3)?, "CorefClusterer")?;

        if dist_emb_size == 0 {
            return Err(invalid_param(
                "CorefClusterer",
                "distance_embedding_size must be > 0",
            ));
        }
        if depth > 0 && hidden_size == 0 {
            return Err(invalid_param(
                "CorefClusterer",
                "hidden_size must be > 0 when depth > 0",
            ));
        }
        if antecedent_limit == 0 {
            return Err(invalid_param(
                "CorefClusterer",
                "antecedent_limit must be > 0",
            ));
        }
        if antecedent_batch_size == 0 {
            return Err(invalid_param(
                "CorefClusterer",
                "antecedent_batch_size must be > 0",
            ));
        }

        if model.get_param("lstm_w_ih").is_err() {
            // 1. Unidirectional LSTM (dim -> dim)
            model.set_param(
                "lstm_w_ih",
                Some(NdArray::from(Floats2d::from_vec(
                    4 * dim,
                    dim,
                    xavier_uniform_vec(dim, dim, 4 * dim * dim, rng),
                )?)),
            );
            model.set_param(
                "lstm_w_hh",
                Some(NdArray::from(Floats2d::from_vec(
                    4 * dim,
                    dim,
                    xavier_uniform_vec(dim, dim, 4 * dim * dim, rng),
                )?)),
            );
            model.set_param("lstm_b", Some(NdArray::from(Floats1d::zeros(4 * dim))));

            // 2. RoughScorer linear projection (dim -> dim)
            model.set_param(
                "rough_w",
                Some(NdArray::from(Floats2d::from_vec(
                    dim,
                    dim,
                    xavier_uniform_vec(dim, dim, dim * dim, rng),
                )?)),
            );
            model.set_param("rough_b", Some(NdArray::from(Floats1d::zeros(dim))));

            // 3. DistancePairwiseEncoder embedding table (9 x dist_emb_size)
            model.set_param(
                "dist_emb",
                Some(NdArray::from(Floats2d::from_vec(
                    COREF_DISTANCE_BUCKETS,
                    dist_emb_size,
                    xavier_uniform_vec(
                        COREF_DISTANCE_BUCKETS,
                        dist_emb_size,
                        COREF_DISTANCE_BUCKETS * dist_emb_size,
                        rng,
                    ),
                )?)),
            );

            // 4. AnaphoricityScorer FFNN
            let pair_emb_dim = dim * 3 + dist_emb_size;
            let mut in_d = pair_emb_dim;
            for l in 0..depth {
                model.set_param(
                    format!("ana_w_{l}"),
                    Some(NdArray::from(Floats2d::from_vec(
                        hidden_size,
                        in_d,
                        xavier_uniform_vec(in_d, hidden_size, hidden_size * in_d, rng),
                    )?)),
                );
                model.set_param(
                    format!("ana_b_{l}"),
                    Some(NdArray::from(Floats1d::zeros(hidden_size))),
                );
                in_d = hidden_size;
            }
            model.set_param(
                "ana_out_w",
                Some(NdArray::from(Floats2d::from_vec(
                    1,
                    in_d,
                    xavier_uniform_vec(in_d, 1, in_d, rng),
                )?)),
            );
            model.set_param("ana_out_b", Some(NdArray::from(Floats1d::zeros(1))));
        }
        Ok(())
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        match input {
            ThincValue::Floats2d(m) => self.begin_update_single(model, m, false, ctx, 0),
            ThincValue::Floats2dList(mut xs) => {
                if xs.len() == 1 {
                    return self.begin_update_single(model, xs.remove(0), true, ctx, 0);
                }
                let mut scores_list = Vec::with_capacity(xs.len());
                let mut idx_list = Vec::with_capacity(xs.len());
                let mut bps = Vec::with_capacity(xs.len());
                for (doc_i, x) in xs.into_iter().enumerate() {
                    let (out, bp) = self.begin_update_single(model, x, false, ctx, doc_i as u64)?;
                    let ThincValue::Pair(s_box, i_box) = out else {
                        return Err(SpacyError::Internal(String::from(
                            "CorefClusterer single-doc forward did not return Pair",
                        )));
                    };
                    let s_mat = s_box.into_floats2d()?;
                    let ThincValue::Ints2d(i_mat) = *i_box else {
                        return Err(SpacyError::Internal(String::from(
                            "CorefClusterer single-doc forward did not return Ints2d",
                        )));
                    };
                    scores_list.push(s_mat);
                    idx_list.push(i_mat);
                    bps.push(bp);
                }
                let batch_bp = Backprop::new(
                    move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
                        let d_list = match d_y {
                            ThincValue::Floats2dList(v) => v,
                            ThincValue::Pair(first, _) => first.into_floats2d_list()?,
                            other => {
                                return Err(SpacyError::Tensor(format!(
                                    "CorefClusterer batch backward expected Floats2dList or Pair, got {}",
                                    other.kind_name()
                                )));
                            }
                        };
                        if d_list.len() != bps.len() {
                            return Err(SpacyError::Tensor(format!(
                                "CorefClusterer batch backward length mismatch: {} vs {}",
                                d_list.len(),
                                bps.len()
                            )));
                        }
                        let mut d_xs = Vec::with_capacity(d_list.len());
                        for (d_s, bp) in d_list.into_iter().zip(bps) {
                            let d_x = bp
                                .apply(ThincValue::Floats2d(d_s), m, ops)?
                                .into_floats2d()?;
                            d_xs.push(d_x);
                        }
                        Ok(ThincValue::Floats2dList(d_xs))
                    },
                );
                Ok((
                    ThincValue::Pair(
                        Box::new(ThincValue::Floats2dList(scores_list)),
                        Box::new(ThincValue::Ints2dList(idx_list)),
                    ),
                    batch_bp,
                ))
            }
            other => Err(SpacyError::Tensor(format!(
                "CorefClusterer expected Floats2d or Floats2dList, got {}",
                other.kind_name()
            ))),
        }
    }
}

impl CorefClustererOp {
    fn begin_update_single(
        &self,
        model: &Model,
        x: Floats2d,
        input_was_list: bool,
        ctx: &ModelContext<'_>,
        doc_salt: u64,
    ) -> Result<(ThincValue, Backprop)> {
        let dim = model.get_dim("nI")?;
        if x.ncols() != dim {
            return Err(SpacyError::Tensor(format!(
                "CorefClusterer input width mismatch: expected {dim}, got {}",
                x.ncols()
            )));
        }

        let n_words = x.nrows();
        let dist_emb_size = get_attr_usize(model, "distance_embedding_size", 20)?;
        let depth = get_attr_usize(model, "depth", 1)?;
        let antecedent_limit = get_attr_usize(model, "antecedent_limit", 50)?;
        let antecedent_batch_size = get_attr_usize(model, "antecedent_batch_size", 512)?;
        let dropout =
            validate_dropout_rate(get_attr_f32(model, "dropout_rate", 0.3)?, "CorefClusterer")?;

        if n_words == 0 {
            let empty_scores = Floats2d::zeros(0, 1)?;
            let empty_idx = Ints2d::zeros(0, 0)?;
            let bp = Backprop::new(move |_d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let d_x = Floats2d::zeros(0, dim)?;
                if input_was_list {
                    Ok(ThincValue::Floats2dList(vec![d_x]))
                } else {
                    Ok(ThincValue::Floats2d(d_x))
                }
            });
            return Ok((
                ThincValue::Pair(
                    Box::new(ThincValue::Floats2d(empty_scores)),
                    Box::new(ThincValue::Ints2d(empty_idx)),
                ),
                bp,
            ));
        }

        let lstm_w_ih = param_2d(model, "lstm_w_ih")?;
        let lstm_w_hh = param_2d(model, "lstm_w_hh")?;
        let lstm_b = param_1d(model, "lstm_b")?;
        let rough_w = param_2d(model, "rough_w")?;
        let rough_b = param_1d(model, "rough_b")?;
        let dist_emb = param_2d(model, "dist_emb")?;
        let mut ana_ws = Vec::with_capacity(depth);
        let mut ana_bs = Vec::with_capacity(depth);
        for l in 0..depth {
            ana_ws.push(param_2d(model, &format!("ana_w_{l}"))?);
            ana_bs.push(param_1d(model, &format!("ana_b_{l}"))?);
        }
        let ana_out_w = param_2d(model, "ana_out_w")?;
        let ana_out_b = param_1d(model, "ana_out_b")?;

        let salt_base = doc_salt.wrapping_mul(0x9E37_79B9);
        // Step 1: Unidirectional LSTM + Dropout
        let (h_lstm, lstm_cache) = lstm_forward(&x, &lstm_w_ih, &lstm_w_hh, &lstm_b, ctx.ops)?;
        let words_mask = sample_dropout_mask(h_lstm.size(), dropout, ctx, salt_base ^ 0x101);
        let words = apply_mask(&h_lstm, &words_mask)?;

        // Step 2: RoughScorer -> lower-triangular mask + bilinear + top-k
        let rough_lin = add_bias_2d(&ctx.ops.gemm(&words, &rough_w, false, true)?, &rough_b)?;
        let rough_mask = sample_dropout_mask(rough_lin.size(), dropout, ctx, salt_base ^ 0x202);
        let rough_drop = apply_mask(&rough_lin, &rough_mask)?;
        let bilinear = ctx.ops.gemm(&rough_drop, &words, false, true)?;
        let bilinear_s = bilinear.as_slice()?;

        let k = antecedent_limit.min(n_words);
        let mut top_indices_vec = vec![0_i32; n_words * k];
        let mut top_rough_vec = vec![0.0_f32; n_words * k];
        let mut row_buf: Vec<(usize, f32)> = Vec::with_capacity(n_words);
        for i in 0..n_words {
            row_buf.clear();
            let base = i * n_words;
            for j in 0..n_words {
                let score = if i > j {
                    bilinear_s[base + j]
                } else {
                    f32::NEG_INFINITY
                };
                row_buf.push((j, score));
            }
            row_buf.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let out_base = i * k;
            for c in 0..k {
                top_indices_vec[out_base + c] = row_buf[c].0 as i32;
                top_rough_vec[out_base + c] = row_buf[c].1;
            }
        }
        let top_indices = Ints2d::from_vec(n_words, k, top_indices_vec.clone())?;

        // Step 3: DistancePairwiseEncoder (9 buckets + Dropout)
        let dist_emb_s = dist_emb.as_slice()?;
        let total_pairs = n_words * k;
        let mut buckets = vec![0usize; total_pairs];
        let mut raw_dist = vec![0.0_f32; total_pairs * dist_emb_size];
        for i in 0..n_words {
            for c in 0..k {
                let p_idx = i * k + c;
                let j = top_indices_vec[p_idx] as usize;
                let b_id = distance_bucket(i, j);
                buckets[p_idx] = b_id;
                let src = &dist_emb_s[b_id * dist_emb_size..(b_id + 1) * dist_emb_size];
                raw_dist[p_idx * dist_emb_size..(p_idx + 1) * dist_emb_size].copy_from_slice(src);
            }
        }
        let dist_mask = sample_dropout_mask(raw_dist.len(), dropout, ctx, salt_base ^ 0x303);
        let pairwise_dist = apply_mask(
            &Floats2d::from_vec(total_pairs, dist_emb_size, raw_dist)?,
            &dist_mask,
        )?;
        let pairwise_dist_s = pairwise_dist.as_slice()?;

        // Step 4: Chunked AnaphoricityScorer FFNN + add_dummy(EPSILON)
        let pair_emb_dim = 3 * dim + dist_emb_size;
        let words_s = words.as_slice()?;
        let mut coref_scores_vec = vec![0.0_f32; n_words * (k + 1)];

        // Cache per-chunk hidden activations for exact backward.
        struct ChunkCache {
            row_start: usize,
            row_end: usize,
            layer_inputs: Vec<Floats2d>,
            pre_acts: Vec<Floats2d>,
            drop_masks: Vec<Vec<f32>>,
            final_in: Floats2d,
        }
        let mut chunk_caches: Vec<ChunkCache> = Vec::new();
        let mut chunk_idx = 0u64;
        let mut row_start = 0usize;
        while row_start < n_words {
            let row_end = (row_start + antecedent_batch_size).min(n_words);
            let chunk_rows = row_end - row_start;
            let chunk_pairs = chunk_rows * k;
            let mut pair_data = vec![0.0_f32; chunk_pairs * pair_emb_dim];

            for r in 0..chunk_rows {
                let i = row_start + r;
                let a_slice = &words_s[i * dim..(i + 1) * dim];
                for c in 0..k {
                    let global_p = i * k + c;
                    let local_p = r * k + c;
                    let j = top_indices_vec[global_p] as usize;
                    let b_slice = &words_s[j * dim..(j + 1) * dim];
                    let dst = &mut pair_data[local_p * pair_emb_dim..(local_p + 1) * pair_emb_dim];
                    dst[0..dim].copy_from_slice(a_slice);
                    dst[dim..2 * dim].copy_from_slice(b_slice);
                    for d in 0..dim {
                        dst[2 * dim + d] = a_slice[d] * b_slice[d];
                    }
                    let d_slice =
                        &pairwise_dist_s[global_p * dist_emb_size..(global_p + 1) * dist_emb_size];
                    dst[3 * dim..pair_emb_dim].copy_from_slice(d_slice);
                }
            }

            let mut h = Floats2d::from_vec(chunk_pairs, pair_emb_dim, pair_data)?;
            let mut layer_inputs = Vec::with_capacity(depth);
            let mut pre_acts = Vec::with_capacity(depth);
            let mut drop_masks = Vec::with_capacity(depth);

            for l in 0..depth {
                layer_inputs.push(h.clone());
                let z = add_bias_2d(&ctx.ops.gemm(&h, &ana_ws[l], false, true)?, &ana_bs[l])?;
                let z_s = z.as_slice()?;
                let act_vec: Vec<f32> = z_s
                    .iter()
                    .map(|&v| {
                        if v > 0.0 {
                            v
                        } else {
                            COREF_LEAKY_RELU_SLOPE * v
                        }
                    })
                    .collect();
                let act = Floats2d::from_vec(z.nrows(), z.ncols(), act_vec)?;
                let salt = 0x404_u64
                    .wrapping_add(chunk_idx.wrapping_mul(31))
                    .wrapping_add(l as u64);
                let mask = sample_dropout_mask(act.size(), dropout, ctx, salt);
                h = apply_mask(&act, &mask)?;
                pre_acts.push(z);
                drop_masks.push(mask);
            }

            let ffnn_out = add_bias_2d(&ctx.ops.gemm(&h, &ana_out_w, false, true)?, &ana_out_b)?;
            let ffnn_s = ffnn_out.as_slice()?;

            for r in 0..chunk_rows {
                let i = row_start + r;
                let dst_base = i * (k + 1);
                coref_scores_vec[dst_base] = COREF_DUMMY_EPSILON;
                for c in 0..k {
                    let global_p = i * k + c;
                    let local_p = r * k + c;
                    coref_scores_vec[dst_base + 1 + c] = top_rough_vec[global_p] + ffnn_s[local_p];
                }
            }

            chunk_caches.push(ChunkCache {
                row_start,
                row_end,
                layer_inputs,
                pre_acts,
                drop_masks,
                final_in: h,
            });
            chunk_idx += 1;
            row_start = row_end;
        }

        let coref_scores = Floats2d::from_vec(n_words, k + 1, coref_scores_vec)?;

        let bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
            let d_scores = match d_y {
                ThincValue::Floats2d(mat) => mat,
                ThincValue::Pair(first, _) => first.into_floats2d()?,
                other => {
                    return Err(SpacyError::Tensor(format!(
                        "CorefClusterer backward expected Floats2d or Pair, got {}",
                        other.kind_name()
                    )));
                }
            };
            if d_scores.nrows() != n_words || d_scores.ncols() != k + 1 {
                return Err(SpacyError::Tensor(format!(
                    "CorefClusterer backward shape mismatch: got {:?}, expected ({n_words}, {})",
                    d_scores.shape(),
                    k + 1
                )));
            }
            let d_scores_s = d_scores.as_slice()?;

            let ana_out_w_cur = param_2d(m, "ana_out_w")?;
            let mut ana_ws_cur = Vec::with_capacity(depth);
            for l in 0..depth {
                ana_ws_cur.push(param_2d(m, &format!("ana_w_{l}"))?);
            }
            let rough_w_cur = param_2d(m, "rough_w")?;
            let lstm_w_ih_cur = param_2d(m, "lstm_w_ih")?;
            let lstm_w_hh_cur = param_2d(m, "lstm_w_hh")?;

            let mut d_words_acc = vec![0.0_f64; n_words * dim];
            let mut d_pairwise_dist = vec![0.0_f32; total_pairs * dist_emb_size];
            let mut d_bilinear = vec![0.0_f32; n_words * n_words];

            let words_slice = words.as_slice()?;

            // Backprop through each AnaphoricityScorer chunk.
            for cache in chunk_caches {
                let chunk_rows = cache.row_end - cache.row_start;
                let chunk_pairs = chunk_rows * k;
                let mut d_raw = vec![0.0_f32; chunk_pairs];
                for r in 0..chunk_rows {
                    let i = cache.row_start + r;
                    let src_base = i * (k + 1);
                    for c in 0..k {
                        let global_p = i * k + c;
                        let local_p = r * k + c;
                        if top_rough_vec[global_p].is_finite() {
                            let g = d_scores_s[src_base + 1 + c];
                            d_raw[local_p] = g;
                            let j = top_indices_vec[global_p] as usize;
                            d_bilinear[i * n_words + j] += g;
                        }
                    }
                }
                let d_ffnn_out = Floats2d::from_vec(chunk_pairs, 1, d_raw)?;
                let d_ana_out_w = ops.gemm(&d_ffnn_out, &cache.final_in, true, false)?;
                let d_ana_out_b = sum_rows_2d(&d_ffnn_out)?;
                inc_grad_2d(m, "ana_out_w", d_ana_out_w)?;
                inc_grad_1d(m, "ana_out_b", d_ana_out_b)?;

                let mut d_h = ops.gemm(&d_ffnn_out, &ana_out_w_cur, false, false)?;
                for l in (0..depth).rev() {
                    let d_act = apply_mask(&d_h, &cache.drop_masks[l])?;
                    let d_act_s = d_act.as_slice()?;
                    let z_s = cache.pre_acts[l].as_slice()?;
                    let d_z_vec: Vec<f32> = d_act_s
                        .iter()
                        .zip(z_s.iter())
                        .map(|(&da, &zv)| {
                            if zv > 0.0 {
                                da
                            } else {
                                da * COREF_LEAKY_RELU_SLOPE
                            }
                        })
                        .collect();
                    let d_z = Floats2d::from_vec(d_act.nrows(), d_act.ncols(), d_z_vec)?;
                    let d_wl = ops.gemm(&d_z, &cache.layer_inputs[l], true, false)?;
                    let d_bl = sum_rows_2d(&d_z)?;
                    inc_grad_2d(m, &format!("ana_w_{l}"), d_wl)?;
                    inc_grad_1d(m, &format!("ana_b_{l}"), d_bl)?;
                    d_h = ops.gemm(&d_z, &ana_ws_cur[l], false, false)?;
                }

                // Scatter d_pair_matrix into d_words_acc and d_pairwise_dist
                let d_pair_s = d_h.as_slice()?;
                for r in 0..chunk_rows {
                    let i = cache.row_start + r;
                    let a_base = i * dim;
                    for c in 0..k {
                        let global_p = i * k + c;
                        let local_p = r * k + c;
                        let j = top_indices_vec[global_p] as usize;
                        let b_base = j * dim;
                        let dp = &d_pair_s[local_p * pair_emb_dim..(local_p + 1) * pair_emb_dim];
                        for d in 0..dim {
                            let da = f64::from(dp[d]);
                            let db = f64::from(dp[dim + d]);
                            let dsim = f64::from(dp[2 * dim + d]);
                            d_words_acc[a_base + d] +=
                                da + dsim * f64::from(words_slice[b_base + d]);
                            d_words_acc[b_base + d] +=
                                db + dsim * f64::from(words_slice[a_base + d]);
                        }
                        d_pairwise_dist[global_p * dist_emb_size..(global_p + 1) * dist_emb_size]
                            .copy_from_slice(&dp[3 * dim..pair_emb_dim]);
                    }
                }
            }

            // Backprop DistancePairwiseEncoder
            let mut d_dist_emb = vec![0.0_f64; COREF_DISTANCE_BUCKETS * dist_emb_size];
            for (p_idx, &b_id) in buckets.iter().enumerate() {
                let base_p = p_idx * dist_emb_size;
                let base_b = b_id * dist_emb_size;
                for d in 0..dist_emb_size {
                    d_dist_emb[base_b + d] +=
                        f64::from(d_pairwise_dist[base_p + d] * dist_mask[base_p + d]);
                }
            }
            inc_grad_2d(
                m,
                "dist_emb",
                Floats2d::from_vec(
                    COREF_DISTANCE_BUCKETS,
                    dist_emb_size,
                    d_dist_emb.into_iter().map(|v| v as f32).collect(),
                )?,
            )?;

            // Backprop RoughScorer
            let d_bilinear_mat = Floats2d::from_vec(n_words, n_words, d_bilinear)?;
            let d_rough_drop = ops.gemm(&d_bilinear_mat, &words, false, false)?;
            let d_words_from_rough_right = ops.gemm(&d_bilinear_mat, &rough_drop, true, false)?;
            let d_rough_lin = apply_mask(&d_rough_drop, &rough_mask)?;
            let d_rough_w = ops.gemm(&d_rough_lin, &words, true, false)?;
            let d_rough_b = sum_rows_2d(&d_rough_lin)?;
            let d_words_from_rough_left = ops.gemm(&d_rough_lin, &rough_w_cur, false, false)?;
            inc_grad_2d(m, "rough_w", d_rough_w)?;
            inc_grad_1d(m, "rough_b", d_rough_b)?;

            let r_left_s = d_words_from_rough_left.as_slice()?;
            let r_right_s = d_words_from_rough_right.as_slice()?;
            let mut d_h_lstm_vec = vec![0.0_f32; n_words * dim];
            for idx in 0..(n_words * dim) {
                let d_w = d_words_acc[idx] + f64::from(r_left_s[idx]) + f64::from(r_right_s[idx]);
                d_h_lstm_vec[idx] = (d_w * f64::from(words_mask[idx])) as f32;
            }
            let d_h_lstm = Floats2d::from_vec(n_words, dim, d_h_lstm_vec)?;

            // Backprop LSTM
            let lstm_grads =
                lstm_backward(&d_h_lstm, &lstm_cache, &lstm_w_ih_cur, &lstm_w_hh_cur, ops)?;
            inc_grad_2d(m, "lstm_w_ih", lstm_grads.d_w_ih)?;
            inc_grad_2d(m, "lstm_w_hh", lstm_grads.d_w_hh)?;
            inc_grad_1d(m, "lstm_b", lstm_grads.d_b)?;

            if input_was_list {
                Ok(ThincValue::Floats2dList(vec![lstm_grads.d_x]))
            } else {
                Ok(ThincValue::Floats2d(lstm_grads.d_x))
            }
        });

        Ok((
            ThincValue::Pair(
                Box::new(ThincValue::Floats2d(coref_scores)),
                Box::new(ThincValue::Ints2d(top_indices)),
            ),
            bp,
        ))
    }
}

/// Construct the standalone `CorefClusterer` layer (`spacy-experimental.CorefClusterer.v1`).
#[allow(clippy::too_many_arguments)]
pub fn coref_clusterer_layer(
    n_i: Option<usize>,
    distance_embedding_size: usize,
    hidden_size: usize,
    depth: usize,
    dropout: f32,
    antecedent_limit: usize,
    antecedent_batch_size: usize,
) -> Result<Model> {
    if let Some(0) = n_i {
        return Err(invalid_param("CorefClusterer", "nI must be > 0"));
    }
    if distance_embedding_size == 0 {
        return Err(invalid_param(
            "CorefClusterer",
            "distance_embedding_size must be > 0",
        ));
    }
    if depth > 0 && hidden_size == 0 {
        return Err(invalid_param(
            "CorefClusterer",
            "hidden_size must be > 0 when depth > 0",
        ));
    }
    if antecedent_limit == 0 {
        return Err(invalid_param(
            "CorefClusterer",
            "antecedent_limit must be > 0",
        ));
    }
    if antecedent_batch_size == 0 {
        return Err(invalid_param(
            "CorefClusterer",
            "antecedent_batch_size must be > 0",
        ));
    }
    let dropout = validate_dropout_rate(dropout, "CorefClusterer")?;

    let mut m = Model::new("coref_clusterer", Arc::new(CorefClustererOp));
    m.dims.insert(String::from("nI"), n_i);
    m.params.insert(String::from("lstm_w_ih"), None);
    m.params.insert(String::from("lstm_w_hh"), None);
    m.params.insert(String::from("lstm_b"), None);
    m.params.insert(String::from("rough_w"), None);
    m.params.insert(String::from("rough_b"), None);
    m.params.insert(String::from("dist_emb"), None);
    for l in 0..depth {
        m.params.insert(format!("ana_w_{l}"), None);
        m.params.insert(format!("ana_b_{l}"), None);
    }
    m.params.insert(String::from("ana_out_w"), None);
    m.params.insert(String::from("ana_out_b"), None);
    m.attrs.insert(
        String::from("distance_embedding_size"),
        ExtValue::Int(distance_embedding_size as i64),
    );
    m.attrs.insert(
        String::from("hidden_size"),
        ExtValue::Int(hidden_size as i64),
    );
    m.attrs
        .insert(String::from("depth"), ExtValue::Int(depth as i64));
    m.attrs.insert(
        String::from("dropout_rate"),
        ExtValue::Float(f64::from(dropout)),
    );
    m.attrs.insert(
        String::from("antecedent_limit"),
        ExtValue::Int(antecedent_limit as i64),
    );
    m.attrs.insert(
        String::from("antecedent_batch_size"),
        ExtValue::Int(antecedent_batch_size as i64),
    );
    Ok(m)
}

/// Build `@architectures = "spacy-experimental.Coref.v1"` chaining `tok2vec >> coref_clusterer`
/// with named refs `"tok2vec"` and `"coref_clusterer"` (`DQ-274`).
#[allow(clippy::too_many_arguments)]
pub fn build_coref_model(
    tok2vec: Model,
    distance_embedding_size: usize,
    hidden_size: usize,
    depth: usize,
    dropout: f32,
    antecedent_limit: usize,
    antecedent_batch_size: usize,
) -> Result<Model> {
    let n_i = tok2vec.maybe_get_dim("nO");
    let clusterer = coref_clusterer_layer(
        n_i,
        distance_embedding_size,
        hidden_size,
        depth,
        dropout,
        antecedent_limit,
        antecedent_batch_size,
    )?;
    let mut model = chain(vec![tok2vec, clusterer]);
    model.set_ref_path("tok2vec", Some(vec![0]))?;
    model.set_ref_path("coref_clusterer", Some(vec![1]))?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use spacy_ml::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use spacy_tensor::{CpuOps, FloatTolerance, compare_f32_slices};

    use super::*;

    /// Test-only smooth softmax wrapper mapping `Pair(Floats2d(scores), Ints2d(top_indices))`
    /// to row-wise `softmax(scores)` (`-inf -> 0.0`) so `check_model_grads` verifies all
    /// differentiable parameters and input gradients without modifying `spacy-ml`.
    #[derive(Debug)]
    struct CorefSoftmaxProbeOp;

    impl LayerOp for CorefSoftmaxProbeOp {
        fn begin_update(
            &self,
            _model: &Model,
            input: ThincValue,
            _ctx: &ModelContext<'_>,
        ) -> Result<(ThincValue, Backprop)> {
            let ThincValue::Pair(scores_box, _) = input else {
                return Err(SpacyError::Tensor(String::from("expected Pair")));
            };
            let scores = scores_box.into_floats2d()?;
            let rows = scores.nrows();
            let cols = scores.ncols();
            let s = scores.as_slice()?;
            let mut probs_vec = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                let row = &s[r * cols..(r + 1) * cols];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f64;
                let mut exps = vec![0.0_f64; cols];
                for c in 0..cols {
                    if row[c].is_finite() {
                        let e = (f64::from(row[c]) - f64::from(max_v)).exp();
                        exps[c] = e;
                        sum += e;
                    }
                }
                for c in 0..cols {
                    probs_vec[r * cols + c] = if sum > 0.0 {
                        (exps[c] / sum) as f32
                    } else {
                        0.0
                    };
                }
            }
            let probs = Floats2d::from_vec(rows, cols, probs_vec)?;
            let probs_clone = probs.clone();
            let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let d_p = d_y.into_floats2d()?;
                let p_s = probs_clone.as_slice()?;
                let dp_s = d_p.as_slice()?;
                let mut d_logits = vec![0.0_f32; rows * cols];
                for r in 0..rows {
                    let base = r * cols;
                    let mut dot = 0.0_f64;
                    for c in 0..cols {
                        dot += f64::from(p_s[base + c]) * f64::from(dp_s[base + c]);
                    }
                    for c in 0..cols {
                        let p = f64::from(p_s[base + c]);
                        let dp = f64::from(dp_s[base + c]);
                        d_logits[base + c] = (p * (dp - dot)) as f32;
                    }
                }
                Ok(ThincValue::Floats2d(Floats2d::from_vec(
                    rows, cols, d_logits,
                )?))
            });
            Ok((ThincValue::Floats2d(probs), bp))
        }
    }

    #[test]
    fn distance_buckets_match_upstream_nine_bin_formula() {
        assert_eq!(distance_bucket(5, 5), 0); // clamped to 1 -> 0
        assert_eq!(distance_bucket(5, 4), 0); // d=1
        assert_eq!(distance_bucket(5, 3), 1); // d=2
        assert_eq!(distance_bucket(5, 2), 2); // d=3
        assert_eq!(distance_bucket(5, 1), 3); // d=4
        assert_eq!(distance_bucket(5, 0), 4); // d=5 -> floor(log2(5))+2 = 4
        assert_eq!(distance_bucket(10, 2), 5); // d=8 -> 3+2 = 5
        assert_eq!(distance_bucket(20, 4), 6); // d=16 -> 4+2 = 6
        assert_eq!(distance_bucket(40, 8), 7); // d=32 -> 5+2 = 7
        assert_eq!(distance_bucket(200, 0), 8); // d=200 -> clamped 6+2 = 8
    }

    #[test]
    fn lstm_layer_gradcheck_parity_and_wire_roundtrip() {
        let ops_det = CpuOps::deterministic();
        let ops_std = CpuOps::new();
        let mut m = lstm_layer(Some(3), Some(4)).unwrap();
        let x = Floats2d::from_vec(
            4,
            4,
            vec![
                0.2, -0.3, 0.5, -0.1, //
                -0.4, 0.6, -0.2, 0.3, //
                0.1, 0.2, -0.5, 0.4, //
                -0.3, -0.1, 0.7, -0.2,
            ],
        )
        .unwrap();
        let input = ThincValue::Floats2d(x);
        let ctx_det = ModelContext::new(&ops_det, &[], true);
        let mut init_rng = Rng::seed_from_u64(42);
        m.initialize(Some(&input), None, &ctx_det, &mut init_rng)
            .unwrap();
        let rep = check_model_grads(
            &m,
            &input,
            &ctx_det,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.unwrap() < 2e-3);
        assert_eq!(rep.param_max_abs_diffs.len(), 3);

        let ctx_std = ModelContext::new(&ops_std, &[], false);
        let y_det = m
            .predict(input.clone(), &ModelContext::new(&ops_det, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        let y_std = m
            .predict(input.clone(), &ctx_std)
            .unwrap()
            .into_floats2d()
            .unwrap();
        assert!(
            compare_f32_slices(
                y_det.as_slice().unwrap(),
                y_std.as_slice().unwrap(),
                FloatTolerance::default()
            )
            .unwrap()
            .passed
        );

        let bytes = m.to_bytes().unwrap();
        let mut loaded = lstm_layer(Some(3), Some(4)).unwrap();
        loaded.from_bytes(&bytes).unwrap();
        let y_loaded = loaded
            .predict(input, &ModelContext::new(&ops_det, &[], false))
            .unwrap()
            .into_floats2d()
            .unwrap();
        assert_eq!(y_det, y_loaded);
    }

    #[test]
    fn coref_clusterer_gradcheck_parity_dropout_sync_and_wire_roundtrip() {
        let ops_det = CpuOps::deterministic();
        let ops_std = CpuOps::new();
        let mut clusterer = coref_clusterer_layer(Some(4), 3, 5, 1, 0.0, 5, 2).unwrap();
        let x = Floats2d::from_vec(
            4,
            4,
            vec![
                0.35, -0.22, 0.41, -0.18, //
                -0.29, 0.53, -0.14, 0.27, //
                0.19, 0.31, -0.46, 0.38, //
                -0.41, -0.17, 0.62, -0.25,
            ],
        )
        .unwrap();
        let input = ThincValue::Floats2d(x);
        let ctx_train = ModelContext::new(&ops_det, &[], true).with_seed(7);
        let mut init_rng = Rng::seed_from_u64(42);
        clusterer
            .initialize(Some(&input), None, &ctx_train, &mut init_rng)
            .unwrap();

        let probe = chain(vec![
            clusterer.clone(),
            Model::new("coref_softmax_probe", Arc::new(CorefSoftmaxProbeOp)),
        ]);
        let rep = check_model_grads(
            &probe,
            &input,
            &ctx_train,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.unwrap() < 5e-3);
        assert_eq!(rep.param_max_abs_diffs.len(), 10);

        // Parity between CpuOps::deterministic() and CpuOps::new()
        let out_det = clusterer
            .predict(input.clone(), &ModelContext::new(&ops_det, &[], false))
            .unwrap();
        let out_std = clusterer
            .predict(input.clone(), &ModelContext::new(&ops_std, &[], false))
            .unwrap();
        let (ThincValue::Pair(sd, id), ThincValue::Pair(ss, is)) = (out_det, out_std) else {
            panic!("expected Pair outputs");
        };
        let sd_mat = sd.into_floats2d().unwrap();
        let ss_mat = ss.into_floats2d().unwrap();
        assert_eq!(id, is);
        for (&a, &b) in sd_mat
            .as_slice()
            .unwrap()
            .iter()
            .zip(ss_mat.as_slice().unwrap().iter())
        {
            if a.is_finite() || b.is_finite() {
                assert!((a - b).abs() < 1e-5, "parity diff {a} vs {b}");
            } else {
                assert_eq!(a.is_sign_negative(), b.is_sign_negative());
            }
        }

        // Model::set_dropout_rate sync
        clusterer.set_dropout_rate(0.25);
        assert!((clusterer.get_attr_f32("dropout_rate").unwrap() - 0.25).abs() < 1e-6);

        // Wire roundtrip
        let bytes = clusterer.to_bytes().unwrap();
        let mut loaded = coref_clusterer_layer(Some(4), 3, 5, 1, 0.0, 5, 2).unwrap();
        loaded.from_bytes(&bytes).unwrap();
        let out_loaded = loaded
            .predict(input, &ModelContext::new(&ops_det, &[], false))
            .unwrap();
        let ThincValue::Pair(sl, il) = out_loaded else {
            panic!("expected Pair");
        };
        assert_eq!(sl.into_floats2d().unwrap(), sd_mat);
        assert_eq!(il, id);
    }
}
