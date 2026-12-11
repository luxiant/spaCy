//! Tok2Vec pretraining objective contract ([`PretrainObjective`], [`PretrainObjectiveFactory`]),
//! pure safe Rust `MultiSoftmaxOp` (`LayerOp`), and built-in objectives
//! [`PretrainCharacters`] (`spacy.PretrainCharacters.v1`) and [`PretrainVectors`]
//! (`spacy.PretrainVectors.v1`) (`DQ-202`, `DQ-211`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vectors::VectorsMode;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_ml::models::extract_utf8_bytes;
use spacy_ml::thinc::combinators::chain;
use spacy_ml::thinc::layers::{layernorm, linear_with_init, list2array, maxout};
use spacy_ml::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::{Initializer, Rng};
use spacy_tensor::{Floats1d, Floats2d, NdArray, Ops};

use crate::components::{
    cosine_distance, l2_distance, validate_finite_floats2d, validate_finite_loss,
};

// DD:DQ-202 — Implement MultiSoftmaxOp inside spacy-training via Model::new + LayerOp without modifying spacy-ml.
// DD:DQ-211 — Define PretrainObjective, PretrainObjectiveFactory, PretrainCharacters (spacy.PretrainCharacters.v1), and PretrainVectors (spacy.PretrainVectors.v1).

const CHAR_VOCAB_SIZE: usize = 256;

/// Object-safe, thread-safe pretraining objective contract (`DQ-211`).
pub trait PretrainObjective: Send + Sync {
    /// Return the canonical objective identifier (e.g. `"spacy.PretrainCharacters.v1"`).
    fn name(&self) -> &str;

    /// Construct a standalone pretraining prediction head taking `Vec<Floats2d>` outputs of width
    /// `tok2vec_width` and producing a flat `(total_tokens, head_nO)` [`Floats2d`] matrix.
    fn build_head(&self, vocab: &Vocab, tok2vec_width: usize) -> Result<Model>;

    /// Compute `(loss, d_prediction)` for `docs` and head `prediction`, rejecting non-finite losses
    /// with [`SpacyError::Tensor`].
    fn get_loss(
        &self,
        vocab: &Vocab,
        docs: &[Doc],
        prediction: &Floats2d,
    ) -> Result<(f64, Floats2d)>;
}

type ObjectiveFactoryFn = Arc<dyn Fn() -> Result<Box<dyn PretrainObjective>> + Send + Sync>;

/// Downcast wrapper registered in [`RegistryHub`] under `"architectures"` for pretraining objectives (`DQ-211`).
#[derive(Clone)]
pub struct PretrainObjectiveFactory(ObjectiveFactoryFn);

impl fmt::Debug for PretrainObjectiveFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PretrainObjectiveFactory(<fn>)")
    }
}

impl PretrainObjectiveFactory {
    /// Wrap a [`PretrainObjective`] constructor closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn() -> Result<Box<dyn PretrainObjective>> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Instantiate a fresh [`PretrainObjective`].
    pub fn build(&self) -> Result<Box<dyn PretrainObjective>> {
        (self.0)()
    }
}

// =============================================================================
// MultiSoftmaxOp (`thinc/layers/multisoftmax.py`, DQ-202)
// =============================================================================

#[derive(Debug)]
struct MultiSoftmaxOp {
    n_os: Vec<usize>,
}

impl LayerOp for MultiSoftmaxOp {
    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let x = input.into_floats2d()?;
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        let nrows = x.nrows();
        if x.ncols() != n_i {
            return Err(SpacyError::Tensor(format!(
                "MultiSoftmax input width {} does not match expected nI={n_i}",
                x.ncols()
            )));
        }
        if nrows == 0 {
            let empty_y = Floats2d::zeros(0, n_o)?;
            let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
                let _dy = d_y.into_floats2d()?;
                Ok(ThincValue::Floats2d(Floats2d::zeros(0, n_i)?))
            });
            return Ok((ThincValue::Floats2d(empty_y), bp));
        }

        let w = Floats2d::try_from(model.get_param("W")?.clone())?;
        let b = Floats1d::try_from(model.get_param("b")?.clone())?;

        // Y = X @ W^T + b
        let linear_out = ctx.ops.gemm(&x, &w, false, true)?;
        let logits = ctx.ops.add_bias_rows(&linear_out, &b)?;
        let logits_host = if logits.is_host() {
            logits
        } else {
            ctx.ops.to_host_f32(&logits)?
        };
        let logits_slice = logits_host.as_slice()?;

        let mut y_data = vec![0.0_f32; nrows * n_o];
        let mut col_offset = 0usize;
        for &out_size in &self.n_os {
            let mut sub_data = Vec::with_capacity(nrows * out_size);
            for r in 0..nrows {
                let row_start = r * n_o + col_offset;
                sub_data.extend_from_slice(&logits_slice[row_start..row_start + out_size]);
            }
            let sub_mat = Floats2d::from_vec(nrows, out_size, sub_data)?;
            let probs = ctx.ops.softmax(&sub_mat, 1.0)?;
            let probs_host = if probs.is_host() {
                probs
            } else {
                ctx.ops.to_host_f32(&probs)?
            };
            let p_slice = probs_host.as_slice()?;
            for r in 0..nrows {
                let dst_start = r * n_o + col_offset;
                let src_start = r * out_size;
                y_data[dst_start..dst_start + out_size]
                    .copy_from_slice(&p_slice[src_start..src_start + out_size]);
            }
            col_offset += out_size;
        }
        let y = Floats2d::from_vec(nrows, n_o, y_data)?;

        let x_saved = x;
        let bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, ops: &dyn Ops| {
            let dy = d_y.into_floats2d()?;
            if dy.nrows() != x_saved.nrows() || dy.ncols() != n_o {
                return Err(SpacyError::Tensor(format!(
                    "MultiSoftmax backprop shape mismatch: expected ({}, {n_o}), got {:?}",
                    x_saved.nrows(),
                    dy.shape()
                )));
            }
            let w_param = Floats2d::try_from(m.get_param("W")?.clone())?;
            let d_w = ops.gemm(&dy, &x_saved, true, false)?;
            let d_b = ops.sum_rows(&dy)?;
            let d_x = ops.gemm(&dy, &w_param, false, false)?;
            m.inc_grad("W", d_w.into())?;
            m.inc_grad("b", d_b.into())?;
            Ok(ThincValue::Floats2d(d_x))
        });

        Ok((ThincValue::Floats2d(y), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        if model.maybe_get_dim("nI").is_none()
            && let Some(ThincValue::Floats2d(mat)) = x
        {
            model.set_dim("nI", mat.ncols(), true)?;
        }
        let n_o = model.get_dim("nO")?;
        let n_i = model.get_dim("nI")?;
        if !model.has_param("W") {
            let w = Floats2d::zeros(n_o, n_i)?;
            model.set_param("W", Some(NdArray::from(w)));
        }
        if !model.has_param("b") {
            let b = Floats1d::zeros(n_o);
            model.set_param("b", Some(NdArray::from(b)));
        }
        Ok(())
    }
}

/// Construct a Thinc `MultiSoftmax` layer applying independent softmax slices across `n_os` (`DQ-202`).
pub fn multi_softmax(n_os: Vec<usize>, n_i: Option<usize>) -> Result<Model> {
    if n_os.is_empty() || n_os.contains(&0) {
        return Err(SpacyError::InvalidInput(format!(
            "MultiSoftmax nOs must be non-empty positive sizes, got {n_os:?}"
        )));
    }
    let total_no: usize = n_os.iter().sum();
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nO"), Some(total_no));
    dims.insert(String::from("nI"), n_i);

    let mut attrs = BTreeMap::new();
    attrs.insert(
        String::from("nOs"),
        ExtValue::Array(n_os.iter().map(|&v| ExtValue::Int(v as i64)).collect()),
    );

    let mut params = BTreeMap::new();
    params.insert(String::from("W"), None);
    params.insert(String::from("b"), None);

    Ok(Model {
        name: String::from("multisoftmax"),
        dims,
        attrs,
        params,
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(MultiSoftmaxOp { n_os }),
    })
}

// =============================================================================
// PretrainCharacters (`spacy.PretrainCharacters.v1`)
// =============================================================================

/// Character-prediction Tok2Vec pretraining objective (`spacy.PretrainCharacters.v1`) (`DQ-211`).
///
/// Predicts interleaved leading and trailing UTF-8 bytes (`Doc.to_utf8_array(n_characters)`)
/// using `list2array -> Maxout -> LayerNorm -> MultiSoftmax([256] * n_characters)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PretrainCharacters {
    /// Number of maxout pieces in the hidden projection (default `3`).
    pub maxout_pieces: usize,
    /// Hidden projection width (default `300`).
    pub hidden_size: usize,
    /// Number of interleaved leading/trailing UTF-8 byte slots to predict per token (default `4`).
    pub n_characters: usize,
}

impl Default for PretrainCharacters {
    fn default() -> Self {
        Self {
            maxout_pieces: 3,
            hidden_size: 300,
            n_characters: 4,
        }
    }
}

impl PretrainCharacters {
    /// Construct and validate a [`PretrainCharacters`] objective (`DQ-211`).
    pub fn new(maxout_pieces: usize, hidden_size: usize, n_characters: usize) -> Result<Self> {
        if maxout_pieces == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainCharacters 'maxout_pieces' must be >= 1",
            )));
        }
        if hidden_size == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainCharacters 'hidden_size' must be >= 1",
            )));
        }
        if n_characters == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainCharacters 'n_characters' must be >= 1",
            )));
        }
        Ok(Self {
            maxout_pieces,
            hidden_size,
            n_characters,
        })
    }
}

impl PretrainObjective for PretrainCharacters {
    fn name(&self) -> &str {
        "spacy.PretrainCharacters.v1"
    }

    fn build_head(&self, _vocab: &Vocab, tok2vec_width: usize) -> Result<Model> {
        if tok2vec_width == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainCharacters requires tok2vec_width >= 1",
            )));
        }
        let head = chain(vec![
            list2array(),
            maxout(
                Some(self.hidden_size),
                Some(tok2vec_width),
                self.maxout_pieces,
                Some(0.0),
                false,
            ),
            layernorm(Some(self.hidden_size)),
            multi_softmax(
                vec![CHAR_VOCAB_SIZE; self.n_characters],
                Some(self.hidden_size),
            )?,
        ]);
        Ok(head)
    }

    fn get_loss(
        &self,
        _vocab: &Vocab,
        docs: &[Doc],
        prediction: &Floats2d,
    ) -> Result<(f64, Floats2d)> {
        let expected_cols = CHAR_VOCAB_SIZE * self.n_characters;
        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        if prediction.nrows() != total_tokens || prediction.ncols() != expected_cols {
            return Err(SpacyError::Tensor(format!(
                "PretrainCharacters prediction shape {:?} does not match expected ({total_tokens}, {expected_cols})",
                prediction.shape()
            )));
        }
        if total_tokens == 0 {
            return Ok((0.0, Floats2d::zeros(0, expected_cols)?));
        }
        validate_finite_floats2d(prediction, "PretrainCharacters prediction")?;

        let pred_slice = prediction.as_slice()?;
        let mut grad = Vec::with_capacity(total_tokens * expected_cols);
        grad.extend_from_slice(pred_slice);

        let mut row = 0usize;
        for doc in docs {
            if doc.is_empty() {
                continue;
            }
            let bytes_mat = extract_utf8_bytes(doc, self.n_characters)?;
            let bytes_slice = bytes_mat.as_slice()?;
            for r in 0..doc.len() {
                let row_base = row * expected_cols;
                for c in 0..self.n_characters {
                    let byte_val = bytes_slice[r * self.n_characters + c];
                    if !(0..CHAR_VOCAB_SIZE as i32).contains(&byte_val) {
                        return Err(SpacyError::Tensor(format!(
                            "PretrainCharacters byte target {byte_val} out of range [0, 255]"
                        )));
                    }
                    let col = c * CHAR_VOCAB_SIZE + (byte_val as usize);
                    grad[row_base + col] -= 1.0_f32;
                }
                row += 1;
            }
        }

        // Matches upstream multi_task.py::get_characters_loss:
        // diff = prediction - target; loss = (diff ** 2).sum(); d_target = diff / N.
        let mut loss = 0.0_f64;
        let inv_n = 1.0_f32 / (total_tokens as f32);
        for d in &mut grad {
            let df = f64::from(*d);
            loss += df * df;
            *d *= inv_n;
        }
        let loss = validate_finite_loss(loss, self.name())?;
        let d_target = Floats2d::from_vec(total_tokens, expected_cols, grad)?;
        Ok((loss, d_target))
    }
}

// =============================================================================
// PretrainVectors (`spacy.PretrainVectors.v1`)
// =============================================================================

/// Distance loss variant supported by [`PretrainVectors`] (`spacy.PretrainVectors.v1`) (`DQ-211`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PretrainVectorLoss {
    /// Normalized cosine distance ignoring zero target rows (`"cosine"`).
    Cosine,
    /// Normalized L2 squared-error distance (`"L2"`).
    L2,
}

impl PretrainVectorLoss {
    /// Parse a spaCy pretraining vector loss identifier, returning `E906` on unsupported values.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "cosine" => Ok(Self::Cosine),
            "L2" => Ok(Self::L2),
            other => Err(SpacyError::domain(
                "E906",
                format!(
                    "Unexpected `loss` value in pretraining objective: '{other}'. Supported values are: 'cosine', 'L2'"
                ),
            )),
        }
    }

    /// Return the canonical spaCy config string for this loss variant.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2 => "L2",
        }
    }
}

/// Static-vector regression Tok2Vec pretraining objective (`spacy.PretrainVectors.v1`) (`DQ-211`).
///
/// Regresses masked token representations onto `Vocab::vectors` using
/// `list2array -> Maxout(normalize=True) -> Linear(init_W=zero)` with cosine or L2 loss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PretrainVectors {
    /// Number of maxout pieces in the hidden projection (default `3`).
    pub maxout_pieces: usize,
    /// Hidden projection width (default `300`).
    pub hidden_size: usize,
    /// Regression distance metric (`"cosine"` or `"L2"`).
    pub loss: PretrainVectorLoss,
}

impl Default for PretrainVectors {
    fn default() -> Self {
        Self {
            maxout_pieces: 3,
            hidden_size: 300,
            loss: PretrainVectorLoss::Cosine,
        }
    }
}

impl PretrainVectors {
    /// Construct and validate a [`PretrainVectors`] objective (`DQ-211`).
    pub fn new(maxout_pieces: usize, hidden_size: usize, loss: PretrainVectorLoss) -> Result<Self> {
        if maxout_pieces == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainVectors 'maxout_pieces' must be >= 1",
            )));
        }
        if hidden_size == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainVectors 'hidden_size' must be >= 1",
            )));
        }
        Ok(Self {
            maxout_pieces,
            hidden_size,
            loss,
        })
    }
}

impl PretrainObjective for PretrainVectors {
    fn name(&self) -> &str {
        "spacy.PretrainVectors.v1"
    }

    fn build_head(&self, vocab: &Vocab, tok2vec_width: usize) -> Result<Model> {
        if tok2vec_width == 0 {
            return Err(SpacyError::Config(String::from(
                "PretrainVectors requires tok2vec_width >= 1",
            )));
        }
        let vec_width = vocab.vectors_length()?;
        if vec_width == 0 {
            return Err(SpacyError::domain(
                "E875",
                "To use the PretrainVectors objective, make sure that static vectors are loaded. In the config, these are defined by the initialize.vectors setting.",
            ));
        }
        let head = chain(vec![
            list2array(),
            maxout(
                Some(self.hidden_size),
                Some(tok2vec_width),
                self.maxout_pieces,
                Some(0.0),
                true,
            ),
            linear_with_init(
                Some(vec_width),
                Some(self.hidden_size),
                Initializer::Zero,
                Initializer::Zero,
            ),
        ]);
        Ok(head)
    }

    fn get_loss(
        &self,
        vocab: &Vocab,
        docs: &[Doc],
        prediction: &Floats2d,
    ) -> Result<(f64, Floats2d)> {
        let (vec_width, mode) = vocab.with_vectors(|v| (v.width(), v.mode()))?;
        if vec_width == 0 {
            return Err(SpacyError::domain(
                "E875",
                "To use the PretrainVectors objective, make sure that static vectors are loaded. In the config, these are defined by the initialize.vectors setting.",
            ));
        }
        match mode {
            VectorsMode::Default | VectorsMode::Floret => {}
        }

        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        if prediction.nrows() != total_tokens || prediction.ncols() != vec_width {
            return Err(SpacyError::Tensor(format!(
                "PretrainVectors prediction shape {:?} does not match expected ({total_tokens}, {vec_width})",
                prediction.shape()
            )));
        }
        if total_tokens == 0 {
            return Ok((0.0, Floats2d::zeros(0, vec_width)?));
        }
        validate_finite_floats2d(prediction, "PretrainVectors prediction")?;

        let mut target_data = Vec::with_capacity(total_tokens * vec_width);
        for doc in docs {
            for tok in doc.iter() {
                let vec = match mode {
                    VectorsMode::Default => vocab.get_vector(tok.orth())?,
                    VectorsMode::Floret => vocab.get_vector_str(tok.text())?,
                };
                if vec.len() != vec_width {
                    return Err(SpacyError::Tensor(format!(
                        "PretrainVectors target vector length {} does not match vectors width {vec_width}",
                        vec.len()
                    )));
                }
                target_data.extend_from_slice(&vec);
            }
        }
        let target = Floats2d::from_vec(total_tokens, vec_width, target_data)?;

        let (d_target, loss) = match self.loss {
            PretrainVectorLoss::Cosine => cosine_distance(prediction, &target, true, true)?,
            PretrainVectorLoss::L2 => l2_distance(prediction, &target, true)?,
        };
        let loss = validate_finite_loss(loss, self.name())?;
        Ok((loss, d_target))
    }
}

/// Resolve a [`PretrainObjective`] from a `[pretraining.objective]` [`ConfigSection`] (`DQ-211`).
pub fn resolve_objective_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<Box<dyn PretrainObjective>> {
    if !section.contains_key("@architectures") {
        return Err(SpacyError::Config(String::from(
            "pretraining.objective section must declare an '@architectures' registry key",
        )));
    }
    let mut cfg = Config::new();
    cfg.root_mut()
        .insert("objective", ConfigValue::Section(section.clone()));
    let resolved = cfg.resolve(hub)?;
    let factory = resolved.get_object_as::<PretrainObjectiveFactory>("objective")?;
    factory.build()
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;
    use spacy_tensor::CpuOps;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn objective_types_are_send_sync_and_validate_errors() {
        assert_send_sync::<PretrainObjectiveFactory>();
        assert_send_sync::<PretrainCharacters>();
        assert_send_sync::<PretrainVectors>();
        assert_send_sync::<Box<dyn PretrainObjective>>();

        assert_eq!(
            PretrainVectorLoss::parse("unknown").unwrap_err().code(),
            Some("E906")
        );

        let nlp = blank("xx").unwrap();
        let pv = PretrainVectors::new(2, 16, PretrainVectorLoss::Cosine).unwrap();
        // Empty vocab vectors -> E875.
        assert_eq!(
            pv.build_head(nlp.vocab(), 8).unwrap_err().code(),
            Some("E875")
        );

        // Characters head forward + backprop + loss finite check.
        let pc = PretrainCharacters::new(2, 16, 2).unwrap();
        let mut head = pc.build_head(nlp.vocab(), 8).unwrap();
        let ops = CpuOps::deterministic();
        let doc = nlp.make_doc("cat dog").unwrap();
        let sample_x = ThincValue::Floats2dList(vec![Floats2d::zeros(2, 8).unwrap()]);
        let ctx = ModelContext::new(&ops, std::slice::from_ref(&doc), true);
        let mut rng = Rng::seed_from_u64(42);
        head.initialize(Some(&sample_x), None, &ctx, &mut rng)
            .unwrap();
        let (pred_val, bp) = head.begin_update(sample_x, &ctx).unwrap();
        let pred = pred_val.into_floats2d().unwrap();
        assert_eq!(pred.shape(), [2, 512]);
        let (loss, d_pred) = pc
            .get_loss(nlp.vocab(), std::slice::from_ref(&doc), &pred)
            .unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        let d_in = bp
            .apply(ThincValue::Floats2d(d_pred), &mut head, &ops)
            .unwrap();
        let d_list = d_in.into_floats2d_list().unwrap();
        assert_eq!(d_list.len(), 1);
        assert_eq!(d_list[0].shape(), [2, 8]);
    }
}
