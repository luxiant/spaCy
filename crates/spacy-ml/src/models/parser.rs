//! Transition-based parser & NER neural network architectures (`spacy.TransitionBasedParser.v1/.v2`,
//! `spacy.TransitionModel.v1`), output resizing, and two-stage [`ParserStepModel`] execution
//! (`DQ-146`, `DQ-147`, `DQ-149`).

use std::collections::BTreeSet;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats1d, Floats2d, Floats3d, Floats4d, Ints2d, NdArray, Ops};

use crate::parser_internals::StateClass;
use crate::thinc::combinators::chain;
use crate::thinc::layers::{linear, linear_with_init, list2array, noop, precomputable_affine};
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use crate::thinc::random::{Initializer, Rng};

// DD:DQ-146 — Implement spacy.TransitionBasedParser.v1/.v2 (tok2vec, lower, upper refs) and two-stage ParserStepModel execution.
// DD:DQ-147 — Integrate PrecomputableAffine and state-transition step Ops kernels.
// DD:DQ-149 — Support dynamic resize_parser_output and unseen_classes masking on output expansion.

/// Activation rule for `ParserStepModel` hidden state vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepActivation {
    Maxout,
    Relu,
    Identity,
}

impl StepActivation {
    const fn select(n_p: usize, has_upper: bool) -> Self {
        if n_p >= 2 {
            Self::Maxout
        } else if has_upper {
            Self::Relu
        } else {
            Self::Identity
        }
    }
}

#[derive(Debug)]
struct TransitionModelOp;

impl LayerOp for TransitionModelOp {
    fn forward(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<ThincValue> {
        let tok2vec = model.get_ref("tok2vec")?;
        let lower = model.get_ref("lower")?;
        let tokvecs = tok2vec.predict(input, ctx)?;
        lower.predict(tokvecs, ctx)
    }

    fn begin_update(
        &self,
        model: &Model,
        input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let tok2vec = model.get_ref("tok2vec")?;
        let lower = model.get_ref("lower")?;
        let (tokvecs, bp_tok2vec) = tok2vec.begin_update(input, ctx)?;
        let (cached, bp_lower) = lower.begin_update(tokvecs, ctx)?;
        let bp = Backprop::new(move |d_cached, model, ops| {
            let d_tokvecs = {
                let lower_mut = model.get_ref_mut("lower")?;
                bp_lower.apply(d_cached, lower_mut, ops)?
            };
            let tok2vec_mut = model.get_ref_mut("tok2vec")?;
            bp_tok2vec.apply(d_tokvecs, tok2vec_mut, ops)
        });
        Ok((cached, bp))
    }

    fn init(
        &self,
        model: &mut Model,
        x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        ctx: &ModelContext<'_>,
        rng: &mut Rng,
    ) -> Result<()> {
        {
            let tok2vec = model.get_ref_mut("tok2vec")?;
            tok2vec.initialize(x, None, ctx, rng)?;
        }
        let lower_no = {
            let lower = model.get_ref_mut("lower")?;
            lower.initialize(None, None, ctx, rng)?;
            lower.maybe_get_dim("nO")
        };
        let has_upper = model.get_attr_bool("has_upper").unwrap_or(false);
        if has_upper {
            let state_width = lower_no.ok_or_else(|| {
                SpacyError::Tensor(String::from(
                    "TransitionModel lower layer missing nO dimension during init",
                ))
            })?;
            let dummy = ThincValue::Floats2d(Floats2d::zeros(2, state_width)?);
            let upper = model.get_ref_mut("upper")?;
            upper.initialize(Some(&dummy), None, ctx, rng)?;
        }
        Ok(())
    }
}

/// Construct a `TransitionModel` (`spacy.TransitionModel.v1`) matching `spacy.ml.tb_framework.TransitionModel`.
#[must_use]
pub fn transition_model(
    tok2vec: Model,
    lower: Model,
    upper: Option<Model>,
    unseen_classes: &[usize],
) -> Model {
    let (has_upper, upper_layer) = match upper {
        Some(u) => (true, u),
        None => (false, noop()),
    };
    let mut m = Model::new("parser_model", Arc::new(TransitionModelOp));
    m.register_dim("nI", tok2vec.maybe_get_dim("nI"));
    m.layers = vec![tok2vec, lower, upper_layer];
    m.refs.insert(String::from("tok2vec"), Some(vec![0]));
    m.refs.insert(String::from("lower"), Some(vec![1]));
    m.refs.insert(String::from("upper"), Some(vec![2]));
    m.attrs
        .insert(String::from("has_upper"), ExtValue::Bool(has_upper));
    let unseen_attr: Vec<ExtValue> = unseen_classes
        .iter()
        .map(|&c| ExtValue::Int(c as i64))
        .collect();
    m.attrs
        .insert(String::from("unseen_classes"), ExtValue::Array(unseen_attr));
    m
}

/// Build a transition-based parser or NER model matching `spacy.TransitionBasedParser.v1/.v2` (`DQ-148`).
///
/// - `state_type == "parser"` uses `13` context slots when `extra_state_tokens` is `true`, else `8`.
/// - `state_type == "ner"` uses `6` context slots when `extra_state_tokens` is `true`, else `3`.
/// - Any other `state_type` returns `[E917]`.
pub fn build_tb_parser_model(
    tok2vec: Model,
    state_type: &str,
    extra_state_tokens: bool,
    hidden_width: usize,
    maxout_pieces: usize,
    use_upper: bool,
    n_o: Option<usize>,
) -> Result<Model> {
    let nr_feature_tokens = match state_type {
        "parser" => {
            if extra_state_tokens {
                13
            } else {
                8
            }
        }
        "ner" => {
            if extra_state_tokens {
                6
            } else {
                3
            }
        }
        other => {
            return Err(SpacyError::Domain {
                code: "E917",
                message: format!(
                    "Invalid value for state_type: '{other}'. Available values: 'parser', 'ner'."
                ),
            });
        }
    };
    if hidden_width == 0 {
        return Err(SpacyError::Tensor(String::from(
            "TransitionBasedParser hidden_width must be >= 1",
        )));
    }
    if maxout_pieces == 0 {
        return Err(SpacyError::Tensor(String::from(
            "TransitionBasedParser maxout_pieces must be >= 1",
        )));
    }

    let t2v_width = tok2vec.maybe_get_dim("nO");
    let mut t2v_chain = chain(vec![
        tok2vec,
        list2array(),
        linear(Some(hidden_width), t2v_width),
    ]);
    t2v_chain
        .dims
        .insert(String::from("nO"), Some(hidden_width));

    let lower_no = if use_upper { Some(hidden_width) } else { n_o };
    let lower = precomputable_affine(
        lower_no,
        Some(hidden_width),
        Some(nr_feature_tokens),
        Some(maxout_pieces),
    );
    let upper = if use_upper {
        Some(linear_with_init(
            n_o,
            None,
            Initializer::Zero,
            Initializer::Zero,
        ))
    } else {
        None
    };

    Ok(transition_model(t2v_chain, lower, upper, &[]))
}

/// Return the action output dimension (`nO`) of a transition parser [`Model`], if configured.
#[must_use]
pub fn parser_output_dim(model: &Model) -> Option<usize> {
    let has_upper = model.get_attr_bool("has_upper").unwrap_or(false);
    if has_upper {
        model
            .get_ref("upper")
            .ok()
            .and_then(|u| u.maybe_get_dim("nO"))
    } else {
        model
            .get_ref("lower")
            .ok()
            .and_then(|l| l.maybe_get_dim("nO"))
    }
}

/// Extract the set of unseen output action indices recorded on `model`.
#[must_use]
pub fn unseen_classes_set(model: &Model) -> BTreeSet<usize> {
    let mut set = BTreeSet::new();
    if let Some(ExtValue::Array(items)) = model.attrs.get("unseen_classes") {
        for item in items {
            if let ExtValue::Int(v) = item
                && *v >= 0
            {
                set.insert(*v as usize);
            }
        }
    }
    set
}

fn store_unseen_classes(model: &mut Model, set: &BTreeSet<usize>) {
    let items: Vec<ExtValue> = set.iter().map(|&c| ExtValue::Int(c as i64)).collect();
    model
        .attrs
        .insert(String::from("unseen_classes"), ExtValue::Array(items));
}

/// Remove observed `seen` action indices from `model.attrs["unseen_classes"]` (`DQ-190`).
pub fn clear_unseen_classes(model: &mut Model, seen: &[usize]) {
    // DD:DQ-190 — Allow Layer 7 transition parser training to mark newly trained action classes as seen.
    if seen.is_empty() {
        return;
    }
    let mut unseen = unseen_classes_set(model);
    let mut changed = false;
    for &idx in seen {
        if unseen.remove(&idx) {
            changed = true;
        }
    }
    if changed {
        store_unseen_classes(model, &unseen);
    }
}

/// Resize the output dimension (`nO`) of a transition parser [`Model`] to `new_n_o`,
/// preserving existing weights and marking newly added classes in `unseen_classes` (`DQ-149`).
pub fn resize_parser_output(model: &mut Model, new_n_o: usize) -> Result<()> {
    let has_upper = model.get_attr_bool("has_upper").unwrap_or(false);
    let mut unseen = unseen_classes_set(model);

    if has_upper {
        let upper = model.get_ref_mut("upper")?;
        let old_no = upper.maybe_get_dim("nO");
        if old_no == Some(new_n_o) {
            return Ok(());
        }
        upper.dims.insert(String::from("nO"), Some(new_n_o));

        if let Some(Some(old_w)) = upper.params.get("W").cloned() {
            let w_mat = Floats2d::try_from(old_w)?;
            let old_rows = w_mat.nrows();
            let n_i = w_mat.ncols();
            let mut new_w = vec![0.0_f32; new_n_o * n_i];
            let copy_rows = old_rows.min(new_n_o);
            new_w[..copy_rows * n_i].copy_from_slice(&w_mat.as_slice()?[..copy_rows * n_i]);
            upper.set_param(
                "W",
                Some(NdArray::from(Floats2d::from_vec(new_n_o, n_i, new_w)?)),
            );

            let mut new_b = vec![0.0_f32; new_n_o];
            if let Some(Some(old_b)) = upper.params.get("b").cloned() {
                let b_vec = Floats1d::try_from(old_b)?;
                let copy_b = b_vec.len().min(new_n_o);
                new_b[..copy_b].copy_from_slice(&b_vec.as_slice()?[..copy_b]);
            }
            upper.set_param("b", Some(NdArray::from(Floats1d::from_vec(new_b))));

            if let Some(prev) = old_no {
                for idx in prev..new_n_o {
                    unseen.insert(idx);
                }
            }
        }
    } else {
        let lower = model.get_ref_mut("lower")?;
        let old_no = lower.maybe_get_dim("nO");
        if old_no == Some(new_n_o) {
            return Ok(());
        }
        lower.dims.insert(String::from("nO"), Some(new_n_o));

        if let Some(Some(old_w)) = lower.params.get("W").cloned() {
            let w_4d = Floats4d::try_from(old_w)?;
            let [n_f, old_rows, n_p, n_i] = w_4d.shape();
            let copy_rows = old_rows.min(new_n_o);

            let mut new_w = Floats4d::zeros(n_f, new_n_o, n_p, n_i)?;
            let old_w_slice = w_4d.as_slice()?;
            let new_w_slice = new_w.as_mut_slice()?;
            let stride_pi = n_p * n_i;
            for f in 0..n_f {
                let old_base = f * old_rows * stride_pi;
                let new_base = f * new_n_o * stride_pi;
                let count = copy_rows * stride_pi;
                new_w_slice[new_base..new_base + count]
                    .copy_from_slice(&old_w_slice[old_base..old_base + count]);
            }
            lower.set_param("W", Some(NdArray::from(new_w)));

            let mut new_b = Floats2d::zeros(new_n_o, n_p)?;
            if let Some(Some(old_b)) = lower.params.get("b").cloned() {
                let b_2d = Floats2d::try_from(old_b)?;
                let copy_b = b_2d.nrows().min(new_n_o);
                new_b.as_mut_slice()?[..copy_b * n_p]
                    .copy_from_slice(&b_2d.as_slice()?[..copy_b * n_p]);
            }
            lower.set_param("b", Some(NdArray::from(new_b)));

            let mut new_pad = Floats4d::zeros(1, n_f, new_n_o, n_p)?;
            if let Some(Some(old_pad)) = lower.params.get("pad").cloned() {
                let pad_4d = Floats4d::try_from(old_pad)?;
                let old_pad_rows = pad_4d.shape()[2];
                let copy_pad = old_pad_rows.min(new_n_o);
                let old_pad_slice = pad_4d.as_slice()?;
                let new_pad_slice = new_pad.as_mut_slice()?;
                for f in 0..n_f {
                    let old_base = f * old_pad_rows * n_p;
                    let new_base = f * new_n_o * n_p;
                    let count = copy_pad * n_p;
                    new_pad_slice[new_base..new_base + count]
                        .copy_from_slice(&old_pad_slice[old_base..old_base + count]);
                }
            }
            lower.set_param("pad", Some(NdArray::from(new_pad)));

            if let Some(prev) = old_no {
                for idx in prev..new_n_o {
                    unseen.insert(idx);
                }
            }
        }
    }

    store_unseen_classes(model, &unseen);
    Ok(())
}

fn mask_unseen_scores(scores: &mut Floats2d, unseen: &BTreeSet<usize>) -> Result<()> {
    if unseen.is_empty() || scores.is_empty() {
        return Ok(());
    }
    let nrows = scores.nrows();
    let ncols = scores.ncols();
    let slice = scores.as_mut_slice()?;
    let mut min_val = slice[0];
    for &v in &slice[1..] {
        if v < min_val {
            min_val = v;
        }
    }
    for r in 0..nrows {
        let base = r * ncols;
        for &cls in unseen {
            if cls < ncols {
                slice[base + cls] = min_val;
            }
        }
    }
    Ok(())
}

/// Lock-free precomputed two-stage step model for transition-based parsing and NER (`DQ-147`, `DQ-149`).
///
/// Created once per batch via [`ParserStepModel::precompute`] (running `tok2vec` and
/// `PrecomputableAffine` once), then queried repeatedly during greedy or beam decoding with
/// zero locks and zero mutations to the underlying [`Model`].
#[derive(Debug, Clone)]
pub struct ParserStepModel {
    cached: Floats2d,
    lower_b_flat: Floats1d,
    upper: Option<(Floats2d, Floats1d)>,
    n_f: usize,
    n_o_lower: usize,
    n_p: usize,
    n_o_total: usize,
    activation: StepActivation,
    unseen_classes: BTreeSet<usize>,
}

impl ParserStepModel {
    /// Precompute token representations (`tok2vec`) and per-feature affine projections (`lower`)
    /// once for a batch of `docs`.
    pub fn precompute(model: &Model, docs: &[Doc], ops: &dyn Ops) -> Result<Self> {
        let ctx = ModelContext::new(ops, docs, false);
        let tok2vec = model.get_ref("tok2vec")?;
        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        let tokvecs = if total_tokens == 0 {
            let width = tok2vec
                .maybe_get_dim("nO")
                .or_else(|| {
                    model
                        .get_ref("lower")
                        .ok()
                        .and_then(|l| l.maybe_get_dim("nI"))
                })
                .ok_or_else(|| {
                    SpacyError::Tensor(String::from(
                        "ParserStepModel cannot determine tok2vec width for empty batch",
                    ))
                })?;
            Floats2d::zeros(0, width)?
        } else {
            tok2vec
                .predict(ThincValue::DocsInput, &ctx)?
                .into_floats2d()?
        };
        Self::precompute_from_tokvecs(model, tokvecs, ops)
    }

    /// Precompute per-feature affine projections directly from precomputed token vectors `(n_tokens, hidden_width)`.
    pub fn precompute_from_tokvecs(
        model: &Model,
        tokvecs: Floats2d,
        ops: &dyn Ops,
    ) -> Result<Self> {
        let ctx = ModelContext::new(ops, &[], false);
        let lower = model.get_ref("lower")?;
        let lower_b = Floats2d::try_from(lower.get_param("b")?.clone())?;
        let n_f = lower.get_dim("nF")?;
        let n_o_lower = lower.get_dim("nO")?;
        let n_p = lower.get_dim("nP")?;
        if lower_b.shape() != [n_o_lower, n_p] {
            return Err(SpacyError::Tensor(format!(
                "lower.b shape {:?} does not match [nO={n_o_lower}, nP={n_p}]",
                lower_b.shape()
            )));
        }

        let cached = lower
            .predict(ThincValue::Floats2d(tokvecs), &ctx)?
            .into_floats2d()?;

        let has_upper = model.get_attr_bool("has_upper").unwrap_or(false);
        let (upper, n_o_total) = if has_upper {
            let upper_layer = model.get_ref("upper")?;
            let upper_w = Floats2d::try_from(upper_layer.get_param("W")?.clone())?;
            let upper_b = Floats1d::try_from(upper_layer.get_param("b")?.clone())?;
            let n_o = upper_w.nrows();
            if upper_w.ncols() != n_o_lower {
                return Err(SpacyError::Tensor(format!(
                    "upper.W nI {} does not match lower nO {n_o_lower}",
                    upper_w.ncols()
                )));
            }
            if upper_b.len() != n_o {
                return Err(SpacyError::Tensor(format!(
                    "upper.b len {} does not match upper.W nO {n_o}",
                    upper_b.len()
                )));
            }
            (Some((upper_w, upper_b)), n_o)
        } else {
            (None, n_o_lower)
        };

        let activation = StepActivation::select(n_p, has_upper);
        let unseen_classes = unseen_classes_set(model);
        let lower_b_flat = Floats1d::from_vec(lower_b.into_vec()?);

        Ok(Self {
            cached,
            lower_b_flat,
            upper,
            n_f,
            n_o_lower,
            n_p,
            n_o_total,
            activation,
            unseen_classes,
        })
    }

    /// Number of context feature slots (`nF`: 3, 6, 8, or 13).
    #[must_use]
    pub const fn n_f(&self) -> usize {
        self.n_f
    }

    /// Number of output action classes (`nO`).
    #[must_use]
    pub const fn n_o(&self) -> usize {
        self.n_o_total
    }

    /// Number of maxout pieces (`nP`).
    #[must_use]
    pub const fn n_p(&self) -> usize {
        self.n_p
    }

    /// Whether an `upper` linear projection layer is active.
    #[must_use]
    pub const fn has_upper(&self) -> bool {
        self.upper.is_some()
    }

    /// Number of precomputed tokens (excluding padding row 0).
    #[must_use]
    pub fn n_tokens(&self) -> usize {
        self.cached.nrows().saturating_sub(1)
    }

    /// Extract a `(states.len(), n_f)` matrix of batch-global token IDs (`-1` for missing slots).
    pub fn extract_token_ids(&self, states: &[&StateClass]) -> Result<Ints2d> {
        let mut ids = vec![-1_i32; states.len() * self.n_f];
        for (i, state) in states.iter().enumerate() {
            let row = &mut ids[i * self.n_f..(i + 1) * self.n_f];
            state.set_context_tokens(self.n_f, row)?;
        }
        Ints2d::from_vec(states.len(), self.n_f, ids)
    }

    /// Score a batch of parser states from their precomputed `(n_states, n_f)` context token IDs.
    pub fn predict_token_ids(&self, token_ids: &Ints2d, ops: &dyn Ops) -> Result<Floats2d> {
        let n_states = token_ids.nrows();
        if n_states == 0 {
            return Floats2d::zeros(0, self.n_o_total);
        }
        let out_width = self.n_o_lower * self.n_p;
        let summed = ops.sum_state_features(&self.cached, token_ids, self.n_f, out_width)?;
        let pre_act = ops.add_bias_rows(&summed, &self.lower_b_flat)?;

        let statevecs = match self.activation {
            StepActivation::Maxout => {
                let pre_3d =
                    Floats3d::from_vec(n_states, self.n_o_lower, self.n_p, pre_act.into_vec()?)?;
                let (best, _which) = ops.maxout(&pre_3d)?;
                best
            }
            StepActivation::Relu => ops.relu(&pre_act)?,
            StepActivation::Identity => pre_act,
        };

        let mut scores = match &self.upper {
            Some((upper_w, upper_b)) => {
                let linear_out = ops.gemm(&statevecs, upper_w, false, true)?;
                ops.add_bias_rows(&linear_out, upper_b)?
            }
            None => statevecs,
        };

        mask_unseen_scores(&mut scores, &self.unseen_classes)?;
        Ok(scores)
    }

    /// Score a slice of active parser [`StateClass`] instances, returning `(states.len(), n_o)` scores.
    pub fn predict_states(&self, states: &[&StateClass], ops: &dyn Ops) -> Result<Floats2d> {
        let token_ids = self.extract_token_ids(states)?;
        self.predict_token_ids(&token_ids, ops)
    }
}

/// Recorded per-step activations for [`ParserStepTrainer::finish_steps`].
enum SavedActivation {
    Maxout { which: Ints2d },
    Relu { post_relu: Floats2d },
    Identity,
}

struct RecordedStep {
    token_ids: Ints2d,
    statevecs: Floats2d,
    activation: SavedActivation,
    d_scores: Option<Floats2d>,
}

/// Differentiable two-stage transition-parser trainer supporting multi-step backpropagation
/// through `upper`, `maxout`/`relu`/`identity`, `PrecomputableAffine`, and `tok2vec` (`DQ-147`).
pub struct ParserStepTrainer {
    cached: Floats2d,
    lower_b_flat: Floats1d,
    upper: Option<(Floats2d, Floats1d)>,
    n_tokens: usize,
    n_f: usize,
    n_o_lower: usize,
    n_p: usize,
    n_o_total: usize,
    activation: StepActivation,
    bp_tok2vec: Option<Backprop>,
    bp_lower: Backprop,
    steps: Vec<RecordedStep>,
}

impl ParserStepTrainer {
    /// Start a differentiable transition batch from `docs` (running `tok2vec` and `lower` with `begin_update`).
    pub fn begin(model: &Model, _docs: &[Doc], ctx: &ModelContext<'_>) -> Result<Self> {
        let tok2vec = model.get_ref("tok2vec")?;
        let (tokvecs_val, bp_tok2vec) = tok2vec.begin_update(ThincValue::DocsInput, ctx)?;
        let tokvecs = tokvecs_val.into_floats2d()?;
        Self::begin_inner(model, tokvecs, Some(bp_tok2vec), ctx)
    }

    /// Start a differentiable transition batch directly from token feature matrices `(n_tokens, hidden_width)`.
    pub fn begin_from_tokvecs(
        model: &Model,
        tokvecs: Floats2d,
        ctx: &ModelContext<'_>,
    ) -> Result<Self> {
        Self::begin_inner(model, tokvecs, None, ctx)
    }

    fn begin_inner(
        model: &Model,
        tokvecs: Floats2d,
        bp_tok2vec: Option<Backprop>,
        ctx: &ModelContext<'_>,
    ) -> Result<Self> {
        let n_tokens = tokvecs.nrows();
        let lower = model.get_ref("lower")?;
        let lower_b = Floats2d::try_from(lower.get_param("b")?.clone())?;
        let n_f = lower.get_dim("nF")?;
        let n_o_lower = lower.get_dim("nO")?;
        let n_p = lower.get_dim("nP")?;
        let (cached_val, bp_lower) = lower.begin_update(ThincValue::Floats2d(tokvecs), ctx)?;
        let cached = cached_val.into_floats2d()?;

        let has_upper = model.get_attr_bool("has_upper").unwrap_or(false);
        let (upper, n_o_total) = if has_upper {
            let upper_layer = model.get_ref("upper")?;
            let upper_w = Floats2d::try_from(upper_layer.get_param("W")?.clone())?;
            let upper_b = Floats1d::try_from(upper_layer.get_param("b")?.clone())?;
            let n_o = upper_w.nrows();
            (Some((upper_w, upper_b)), n_o)
        } else {
            (None, n_o_lower)
        };

        Ok(Self {
            cached,
            lower_b_flat: Floats1d::from_vec(lower_b.into_vec()?),
            upper,
            n_tokens,
            n_f,
            n_o_lower,
            n_p,
            n_o_total,
            activation: StepActivation::select(n_p, has_upper),
            bp_tok2vec,
            bp_lower,
            steps: Vec::new(),
        })
    }

    /// Number of context feature slots (`nF`) (`DQ-190`).
    #[must_use]
    pub const fn n_f(&self) -> usize {
        // DD:DQ-190 — Expose ParserStepTrainer dimensions, context extraction, and indexed gradient attachment for Layer 7 greedy/beam training.
        self.n_f
    }

    /// Number of output action classes (`nO`) (`DQ-190`).
    #[must_use]
    pub const fn n_o(&self) -> usize {
        self.n_o_total
    }

    /// Number of precomputed tokens in the batch (`DQ-190`).
    #[must_use]
    pub const fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    /// Number of steps recorded so far (`DQ-190`).
    #[must_use]
    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    /// Extract a `(states.len(), n_f)` matrix of batch-global token IDs (`-1` for missing slots) (`DQ-190`).
    pub fn extract_token_ids(&self, states: &[&StateClass]) -> Result<Ints2d> {
        let mut ids = vec![-1_i32; states.len() * self.n_f];
        for (i, state) in states.iter().enumerate() {
            let row = &mut ids[i * self.n_f..(i + 1) * self.n_f];
            state.set_context_tokens(self.n_f, row)?;
        }
        Ints2d::from_vec(states.len(), self.n_f, ids)
    }

    /// Run one differentiable transition step over `token_ids` and record intermediate state.
    pub fn step_begin_update(&mut self, token_ids: Ints2d, ops: &dyn Ops) -> Result<Floats2d> {
        let n_states = token_ids.nrows();
        let out_width = self.n_o_lower * self.n_p;
        let summed = ops.sum_state_features(&self.cached, &token_ids, self.n_f, out_width)?;
        let pre_act = ops.add_bias_rows(&summed, &self.lower_b_flat)?;

        let (statevecs, saved_act) = match self.activation {
            StepActivation::Maxout => {
                let pre_3d =
                    Floats3d::from_vec(n_states, self.n_o_lower, self.n_p, pre_act.into_vec()?)?;
                let (best, which) = ops.maxout(&pre_3d)?;
                (best, SavedActivation::Maxout { which })
            }
            StepActivation::Relu => {
                let post = ops.relu(&pre_act)?;
                let saved = post.clone();
                (post, SavedActivation::Relu { post_relu: saved })
            }
            StepActivation::Identity => (pre_act, SavedActivation::Identity),
        };

        let scores = match &self.upper {
            Some((upper_w, upper_b)) => {
                let linear_out = ops.gemm(&statevecs, upper_w, false, true)?;
                ops.add_bias_rows(&linear_out, upper_b)?
            }
            None => statevecs.clone(),
        };

        self.steps.push(RecordedStep {
            token_ids,
            statevecs,
            activation: saved_act,
            d_scores: None,
        });
        Ok(scores)
    }

    /// Attach the loss gradient `d_scores` for the most recently recorded step.
    pub fn record_step_grad(&mut self, d_scores: Floats2d) -> Result<()> {
        let last_idx = self.steps.len().checked_sub(1).ok_or_else(|| {
            SpacyError::Internal(String::from(
                "record_step_grad called before step_begin_update",
            ))
        })?;
        self.record_step_grad_at(last_idx, d_scores)
    }

    /// Attach or accumulate loss gradient `d_scores` for recorded step `step_idx` (`DQ-190`).
    pub fn record_step_grad_at(&mut self, step_idx: usize, d_scores: Floats2d) -> Result<()> {
        let n_steps = self.steps.len();
        let step = self.steps.get_mut(step_idx).ok_or_else(|| {
            SpacyError::Internal(format!(
                "record_step_grad_at index {step_idx} out of bounds for {n_steps} recorded steps"
            ))
        })?;
        if d_scores.nrows() != step.token_ids.nrows() || d_scores.ncols() != self.n_o_total {
            return Err(SpacyError::Tensor(format!(
                "step gradient shape {:?} != expected ({}, {})",
                d_scores.shape(),
                step.token_ids.nrows(),
                self.n_o_total
            )));
        }
        match step.d_scores.as_mut() {
            None => {
                step.d_scores = Some(d_scores);
            }
            Some(existing) => {
                let dst = existing.as_mut_slice()?;
                let src = d_scores.as_slice()?;
                for (a, &b) in dst.iter_mut().zip(src.iter()) {
                    *a += b;
                }
            }
        }
        Ok(())
    }

    /// Backpropagate all recorded step gradients into `model` (`upper`, `lower`, and `tok2vec`),
    /// returning the input gradient (`d_tokvecs` if started from tokvecs, or `tok2vec` input grad).
    pub fn finish_steps(self, model: &mut Model, ops: &dyn Ops) -> Result<ThincValue> {
        let out_width = self.n_o_lower * self.n_p;
        let cached_cols = self.n_f * out_width;
        let mut total_d_cached = vec![0.0_f32; (self.n_tokens + 1) * cached_cols];
        let mut total_d_lower_b = vec![0.0_f32; out_width];

        for step in self.steps {
            let Some(d_scores) = step.d_scores else {
                continue;
            };
            let d_statevecs = if let Some((upper_w, _)) = &self.upper {
                let d_upper_b = ops.sum_rows(&d_scores)?;
                let d_upper_w = ops.gemm(&d_scores, &step.statevecs, true, false)?;
                let d_sv = ops.gemm(&d_scores, upper_w, false, false)?;
                let upper_mut = model.get_ref_mut("upper")?;
                upper_mut.inc_grad("W", NdArray::from(d_upper_w))?;
                upper_mut.inc_grad("b", NdArray::from(d_upper_b))?;
                d_sv
            } else {
                d_scores
            };

            let d_pre_act = match step.activation {
                SavedActivation::Maxout { which } => {
                    let d_3d = ops.backprop_maxout(&d_statevecs, &which, self.n_p)?;
                    Floats2d::from_vec(d_statevecs.nrows(), out_width, d_3d.into_vec()?)?
                }
                SavedActivation::Relu { post_relu } => {
                    ops.backprop_relu(&d_statevecs, &post_relu)?
                }
                SavedActivation::Identity => d_statevecs,
            };

            let step_d_b = ops.sum_rows(&d_pre_act)?;
            for (acc, &g) in total_d_lower_b.iter_mut().zip(step_d_b.as_slice()?.iter()) {
                *acc += g;
            }

            let step_d_cached = ops.backprop_sum_state_features(
                &d_pre_act,
                &step.token_ids,
                self.n_tokens,
                self.n_f,
            )?;
            for (acc, &g) in total_d_cached
                .iter_mut()
                .zip(step_d_cached.as_slice()?.iter())
            {
                *acc += g;
            }
        }

        let d_lower_b = Floats2d::from_vec(self.n_o_lower, self.n_p, total_d_lower_b)?;
        {
            let lower_mut = model.get_ref_mut("lower")?;
            lower_mut.inc_grad("b", NdArray::from(d_lower_b))?;
        }

        let d_cached_mat = Floats2d::from_vec(self.n_tokens + 1, cached_cols, total_d_cached)?;
        let d_tokvecs = {
            let lower_mut = model.get_ref_mut("lower")?;
            self.bp_lower
                .apply(ThincValue::Floats2d(d_cached_mat), lower_mut, ops)?
        };

        match self.bp_tok2vec {
            Some(bp_t2v) => {
                let tok2vec_mut = model.get_ref_mut("tok2vec")?;
                bp_t2v.apply(d_tokvecs, tok2vec_mut, ops)
            }
            None => Ok(d_tokvecs),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{builtin_registry_hub, resolve_model_from_section};
    use crate::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use crate::thinc::layers::noop;
    use crate::thinc::random::Rng;
    use spacy_infra::config::Config;
    use spacy_tensor::{CpuOps, FloatTolerance, compare_f32_slices};

    fn make_synthetic_parser_model(
        n_f: usize,
        n_o_lower: usize,
        n_p: usize,
        n_i: usize,
        use_upper: bool,
        n_o_upper: usize,
    ) -> Model {
        let lower = precomputable_affine(Some(n_o_lower), Some(n_i), Some(n_f), Some(n_p));
        let upper = if use_upper {
            Some(linear(Some(n_o_upper), Some(n_o_lower)))
        } else {
            None
        };
        let mut model = transition_model(noop(), lower, upper, &[]);
        let ops = CpuOps::deterministic();
        let ctx = ModelContext::new(&ops, &[], false);
        let mut rng = Rng::seed_from_u64(42);
        model.initialize(None, None, &ctx, &mut rng).unwrap();
        model
    }

    #[test]
    fn precomputable_affine_gradcheck() {
        let ops = CpuOps::deterministic();
        let ctx = ModelContext::new(&ops, &[], true);
        let mut rng = Rng::seed_from_u64(101);
        let mut layer = precomputable_affine(Some(2), Some(3), Some(3), Some(2));
        layer.initialize(None, None, &ctx, &mut rng).unwrap();
        let x = Floats2d::from_vec(2, 3, vec![0.4, -0.5, 0.2, -0.3, 0.7, -0.1]).unwrap();
        let rep = check_model_grads(
            &layer,
            &ThincValue::Floats2d(x),
            &ctx,
            true,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(rep.max_input_abs_diff.unwrap() < 5e-3);
        assert_eq!(rep.param_max_abs_diffs.len(), 3);
    }

    #[test]
    fn parser_step_model_matches_python_numpy_goldens() {
        let ops = CpuOps::deterministic();
        let ops_fast = CpuOps::new();
        let x = Floats2d::from_vec(2, 2, vec![0.5, -0.25, -0.75, 1.0]).unwrap();
        let ids = Ints2d::from_vec(2, 3, vec![0, -1, 1, -1, 0, -1]).unwrap();

        let w_vals: Vec<f32> = (1..=24).map(|v| (v as f32) * 0.05 - 0.35).collect();
        let b_vals = vec![-0.6_f32, 0.25, 0.3, -0.4];
        let pad_vals: Vec<f32> = (1..=12).map(|v| (v as f32) * 0.02 - 0.12).collect();
        let upper_w = Floats2d::from_vec(3, 2, vec![0.4, -0.3, -0.2, 0.5, 0.1, 0.2]).unwrap();
        let upper_b = Floats1d::from_vec(vec![0.05, -0.05, 0.1]);

        // Case 1: nP=2, use_upper=true (Maxout)
        let mut m_maxout = make_synthetic_parser_model(3, 2, 2, 2, true, 3);
        {
            let lower = m_maxout.get_ref_mut("lower").unwrap();
            lower.set_param(
                "W",
                Some(NdArray::from(
                    Floats4d::from_vec(3, 2, 2, 2, w_vals.clone()).unwrap(),
                )),
            );
            lower.set_param(
                "b",
                Some(NdArray::from(
                    Floats2d::from_vec(2, 2, b_vals.clone()).unwrap(),
                )),
            );
            lower.set_param(
                "pad",
                Some(NdArray::from(
                    Floats4d::from_vec(1, 3, 2, 2, pad_vals.clone()).unwrap(),
                )),
            );
            let upper = m_maxout.get_ref_mut("upper").unwrap();
            upper.set_param("W", Some(NdArray::from(upper_w.clone())));
            upper.set_param("b", Some(NdArray::from(upper_b.clone())));
        }
        let step_det =
            ParserStepModel::precompute_from_tokvecs(&m_maxout, x.clone(), &ops).unwrap();
        let step_fast =
            ParserStepModel::precompute_from_tokvecs(&m_maxout, x.clone(), &ops_fast).unwrap();
        let out_det = step_det.predict_token_ids(&ids, &ops).unwrap();
        let out_fast = step_fast.predict_token_ids(&ids, &ops_fast).unwrap();
        let expected_maxout = [
            0.052_749_984_f32,
            0.126_250_01,
            0.240_25,
            0.044_249_99,
            0.093_750_015,
            0.209_25,
        ];
        assert!(
            compare_f32_slices(
                out_det.as_slice().unwrap(),
                &expected_maxout,
                FloatTolerance::default()
            )
            .unwrap()
            .passed
        );
        assert!(
            compare_f32_slices(
                out_det.as_slice().unwrap(),
                out_fast.as_slice().unwrap(),
                FloatTolerance::default()
            )
            .unwrap()
            .passed
        );

        // Slice piece 0 for nP=1 cases
        let mut w1 = Vec::new();
        for f in 0..3 {
            for o in 0..2 {
                for i in 0..2 {
                    w1.push(w_vals[((f * 2 + o) * 2) * 2 + i]);
                }
            }
        }
        let b1 = vec![b_vals[0], b_vals[2]];
        let mut pad1 = Vec::new();
        for f in 0..3 {
            for o in 0..2 {
                pad1.push(pad_vals[(f * 2 + o) * 2]);
            }
        }

        // Case 2: nP=1, use_upper=true (ReLU)
        let mut m_relu = make_synthetic_parser_model(3, 2, 1, 2, true, 3);
        {
            let lower = m_relu.get_ref_mut("lower").unwrap();
            lower.set_param(
                "W",
                Some(NdArray::from(
                    Floats4d::from_vec(3, 2, 1, 2, w1.clone()).unwrap(),
                )),
            );
            lower.set_param(
                "b",
                Some(NdArray::from(Floats2d::from_vec(2, 1, b1.clone()).unwrap())),
            );
            lower.set_param(
                "pad",
                Some(NdArray::from(
                    Floats4d::from_vec(1, 3, 2, 1, pad1.clone()).unwrap(),
                )),
            );
            let upper = m_relu.get_ref_mut("upper").unwrap();
            upper.set_param("W", Some(NdArray::from(upper_w)));
            upper.set_param("b", Some(NdArray::from(upper_b)));
        }
        let step_relu = ParserStepModel::precompute_from_tokvecs(&m_relu, x.clone(), &ops).unwrap();
        let out_relu = step_relu.predict_token_ids(&ids, &ops).unwrap();
        let expected_relu = [
            -0.102_250_01_f32,
            0.203_75,
            0.201_5,
            -0.070_750_01,
            0.151_250_02,
            0.180_5,
        ];
        assert!(
            compare_f32_slices(
                out_relu.as_slice().unwrap(),
                &expected_relu,
                FloatTolerance::default()
            )
            .unwrap()
            .passed
        );

        // Case 3: nP=1, use_upper=false (Identity)
        let mut m_ident = make_synthetic_parser_model(3, 2, 1, 2, false, 2);
        {
            let lower = m_ident.get_ref_mut("lower").unwrap();
            lower.set_param(
                "W",
                Some(NdArray::from(Floats4d::from_vec(3, 2, 1, 2, w1).unwrap())),
            );
            lower.set_param(
                "b",
                Some(NdArray::from(Floats2d::from_vec(2, 1, b1).unwrap())),
            );
            lower.set_param(
                "pad",
                Some(NdArray::from(Floats4d::from_vec(1, 3, 2, 1, pad1).unwrap())),
            );
        }
        let step_ident = ParserStepModel::precompute_from_tokvecs(&m_ident, x, &ops).unwrap();
        let out_ident = step_ident.predict_token_ids(&ids, &ops).unwrap();
        let expected_ident = [-0.532_5_f32, 0.507_5, -0.627_5, 0.402_5];
        assert!(
            compare_f32_slices(
                out_ident.as_slice().unwrap(),
                &expected_ident,
                FloatTolerance::default()
            )
            .unwrap()
            .passed
        );
    }

    fn verify_step_trainer_gradcheck(use_upper: bool, n_p: usize) {
        let ops = CpuOps::deterministic();
        let ctx = ModelContext::new(&ops, &[], true);
        let mut model = make_synthetic_parser_model(3, 2, n_p, 2, use_upper, 3);
        // Set non-zero non-symmetric biases and upper W so maxout/relu stay away from kinks.
        {
            let lower = model.get_ref_mut("lower").unwrap();
            let b_vals: Vec<f32> = (0..(2 * n_p)).map(|i| 0.35 + (i as f32) * 0.17).collect();
            lower.set_param(
                "b",
                Some(NdArray::from(Floats2d::from_vec(2, n_p, b_vals).unwrap())),
            );
        }
        let x = Floats2d::from_vec(2, 2, vec![0.42, -0.31, -0.27, 0.58]).unwrap();
        let step1_ids = Ints2d::from_vec(2, 3, vec![0, -1, 1, -1, 0, -1]).unwrap();
        let step2_ids = Ints2d::from_vec(1, 3, vec![1, 0, -1]).unwrap();
        let n_o = if use_upper { 3 } else { 2 };
        let up1 = Floats2d::from_vec(
            2,
            n_o,
            (0..(2 * n_o)).map(|i| ((i as f32) - 1.5) * 0.23).collect(),
        )
        .unwrap();
        let up2 = Floats2d::from_vec(1, n_o, (0..n_o).map(|i| 0.19 - (i as f32) * 0.11).collect())
            .unwrap();

        let eval_loss = |m: &Model, xv: &Floats2d| -> f64 {
            let sm = ParserStepModel::precompute_from_tokvecs(m, xv.clone(), &ops).unwrap();
            let s1 = sm.predict_token_ids(&step1_ids, &ops).unwrap();
            let s2 = sm.predict_token_ids(&step2_ids, &ops).unwrap();
            let l1: f64 = s1
                .as_slice()
                .unwrap()
                .iter()
                .zip(up1.as_slice().unwrap().iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let l2: f64 = s2
                .as_slice()
                .unwrap()
                .iter()
                .zip(up2.as_slice().unwrap().iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            l1 + l2
        };

        let mut work = model.clone();
        work.zero_grads();
        let mut trainer = ParserStepTrainer::begin_from_tokvecs(&work, x.clone(), &ctx).unwrap();
        let _ = trainer.step_begin_update(step1_ids.clone(), &ops).unwrap();
        trainer.record_step_grad(up1.clone()).unwrap();
        let _ = trainer.step_begin_update(step2_ids.clone(), &ops).unwrap();
        trainer.record_step_grad(up2.clone()).unwrap();
        let d_x = trainer
            .finish_steps(&mut work, &ops)
            .unwrap()
            .into_floats2d()
            .unwrap();

        let eps = DEFAULT_GRADCHECK_EPS;
        let mut num_dx = Vec::with_capacity(x.size());
        for i in 0..x.size() {
            let mut xp = x.as_slice().unwrap().to_vec();
            let mut xm = x.as_slice().unwrap().to_vec();
            xp[i] += eps;
            xm[i] -= eps;
            let lp = eval_loss(&model, &Floats2d::from_vec(2, 2, xp).unwrap());
            let lm = eval_loss(&model, &Floats2d::from_vec(2, 2, xm).unwrap());
            num_dx.push(((lp - lm) / (2.0 * f64::from(eps))) as f32);
        }
        assert!(
            compare_f32_slices(d_x.as_slice().unwrap(), &num_dx, DEFAULT_GRADCHECK_TOL)
                .unwrap()
                .passed,
            "d_x mismatch for use_upper={use_upper}, n_p={n_p}"
        );

        let check_param = |ref_name: &str, pname: &str| {
            let anal = work
                .get_ref(ref_name)
                .unwrap()
                .get_grad(pname)
                .unwrap()
                .as_f32_slice()
                .unwrap()
                .to_vec();
            let mut probe = model.clone();
            let mut num = Vec::with_capacity(anal.len());
            for i in 0..anal.len() {
                let orig = {
                    let s = probe
                        .get_ref_mut(ref_name)
                        .unwrap()
                        .get_param_mut(pname)
                        .unwrap()
                        .as_f32_slice_mut()
                        .unwrap();
                    let v = s[i];
                    s[i] = v + eps;
                    v
                };
                let lp = eval_loss(&probe, &x);
                {
                    let s = probe
                        .get_ref_mut(ref_name)
                        .unwrap()
                        .get_param_mut(pname)
                        .unwrap()
                        .as_f32_slice_mut()
                        .unwrap();
                    s[i] = orig - eps;
                }
                let lm = eval_loss(&probe, &x);
                {
                    let s = probe
                        .get_ref_mut(ref_name)
                        .unwrap()
                        .get_param_mut(pname)
                        .unwrap()
                        .as_f32_slice_mut()
                        .unwrap();
                    s[i] = orig;
                }
                num.push(((lp - lm) / (2.0 * f64::from(eps))) as f32);
            }
            assert!(
                compare_f32_slices(&anal, &num, DEFAULT_GRADCHECK_TOL)
                    .unwrap()
                    .passed,
                "param {ref_name}.{pname} grad mismatch for use_upper={use_upper}, n_p={n_p}"
            );
        };

        check_param("lower", "W");
        check_param("lower", "b");
        check_param("lower", "pad");
        if use_upper {
            check_param("upper", "W");
            check_param("upper", "b");
        }
    }

    #[test]
    fn parser_step_trainer_gradcheck_all_modes() {
        verify_step_trainer_gradcheck(true, 2);
        verify_step_trainer_gradcheck(true, 3);
        verify_step_trainer_gradcheck(true, 1);
        verify_step_trainer_gradcheck(false, 2);
        verify_step_trainer_gradcheck(false, 1);
    }

    #[test]
    fn resize_parser_output_and_unseen_masking_and_registry() {
        let mut m = make_synthetic_parser_model(3, 2, 2, 2, true, 2);
        {
            let upper = m.get_ref_mut("upper").unwrap();
            upper.set_param("b", Some(NdArray::from(Floats1d::from_vec(vec![0.5, 1.0]))));
        }
        resize_parser_output(&mut m, 4).unwrap();
        assert_eq!(parser_output_dim(&m), Some(4));
        assert_eq!(unseen_classes_set(&m), BTreeSet::from([2, 3]));
        let ops = CpuOps::deterministic();
        let x = Floats2d::from_vec(1, 2, vec![0.1, 0.2]).unwrap();
        let sm = ParserStepModel::precompute_from_tokvecs(&m, x, &ops).unwrap();
        let ids = Ints2d::from_vec(1, 3, vec![0, -1, -1]).unwrap();
        let scores = sm.predict_token_ids(&ids, &ops).unwrap();
        assert_eq!(scores.shape(), [1, 4]);
        let row = scores.row(0).unwrap();
        assert!((row[2] - row[3]).abs() < 1e-6);
        assert!(row[2] <= row[0] && row[2] <= row[1]);

        // Registry resolution & E917 check
        let hub = builtin_registry_hub().unwrap();
        let cfg = Config::from_str(
            r#"
[model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "parser"
extra_state_tokens = true
hidden_width = 16
maxout_pieces = 2
use_upper = true
nO = null

[model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8
"#,
        )
        .unwrap();
        let sec = cfg.get_section("model").unwrap();
        let resolved = resolve_model_from_section(sec, &hub).unwrap();
        assert_eq!(
            resolved.get_ref("lower").unwrap().maybe_get_dim("nF"),
            Some(13)
        );

        let bad = build_tb_parser_model(noop(), "unknown", false, 8, 2, true, None);
        assert!(matches!(bad, Err(SpacyError::Domain { code: "E917", .. })));
    }
}
