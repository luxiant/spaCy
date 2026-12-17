//! Unified evaluation engine: [`PRFScore`], [`ROCAUCScore`], neutral [`ScoreValue`]/[`ScoreMap`],
//! independent per-annotation scoring functions, [`Scorer`], and weight-combination helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Add, AddAssign};

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::morphology::{FEATURE_SEP, FIELD_SEP};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::json_dumps;

use crate::example::Example;

// DD:DQ-181 — Define PRFScore, pure safe Rust trapezoidal ROCAUCScore, and neutral ScoreValue/ScoreMap isolating serde_json.
// DD:DQ-182 — Implement independent scoring functions across all annotations, Scorer, combine_score_weights, merge_score_weights, and weighted_score_total.
// DD:DQ-3 — Keep serde_json types completely isolated behind crate-owned ScoreValue/ScoreMap conversions.

const PRF_EPS: f64 = 1e-100;
const ROC_CUMSUM_RTOL: f64 = 1e-5;
const ROC_CUMSUM_ATOL: f64 = 1e-8;

/// Precision, recall, and F1 summary triple (`{"p":..., "r":..., "f":...}`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrfSummary {
    /// Precision in `[0.0, 1.0]`.
    pub p: f64,
    /// Recall in `[0.0, 1.0]`.
    pub r: f64,
    /// F1 score in `[0.0, 1.0]`.
    pub f: f64,
}

/// Precision / recall / F1 accumulator matching `spacy.scorer.PRFScore`.
///
/// Returns `0.0` instead of `NaN` whenever the denominator is zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PRFScore {
    /// True positive count.
    pub tp: f64,
    /// False positive count.
    pub fp: f64,
    /// False negative count.
    pub fn_: f64,
}

impl PRFScore {
    /// Create a zero-initialized [`PRFScore`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tp: 0.0,
            fp: 0.0,
            fn_: 0.0,
        }
    }

    /// Return the total count `tp + fp + fn_`.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.tp + self.fp + self.fn_
    }

    /// Return `true` when `tp + fp + fn_ == 0.0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total() == 0.0
    }

    /// Accumulate counts from predicted set `cand` and reference set `gold`.
    pub fn score_set<T: Ord>(&mut self, cand: &BTreeSet<T>, gold: &BTreeSet<T>) {
        let tp = cand.intersection(gold).count() as f64;
        let fp = cand.difference(gold).count() as f64;
        let fn_ = gold.difference(cand).count() as f64;
        self.tp += tp;
        self.fp += fp;
        self.fn_ += fn_;
    }

    /// Compute precision (`0.0` when `tp + fp == 0`).
    #[must_use]
    pub fn precision(&self) -> f64 {
        let denom = self.tp + self.fp;
        if denom == 0.0 {
            0.0
        } else {
            self.tp / (denom + PRF_EPS)
        }
    }

    /// Compute recall (`0.0` when `tp + fn_ == 0`).
    #[must_use]
    pub fn recall(&self) -> f64 {
        let denom = self.tp + self.fn_;
        if denom == 0.0 {
            0.0
        } else {
            self.tp / (denom + PRF_EPS)
        }
    }

    /// Compute F1 score (`0.0` when `precision + recall == 0`).
    #[must_use]
    pub fn fscore(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        let denom = p + r;
        if denom == 0.0 {
            0.0
        } else {
            2.0 * ((p * r) / (denom + PRF_EPS))
        }
    }

    /// Convert this accumulator into a [`PrfSummary`].
    #[must_use]
    pub fn to_summary(&self) -> PrfSummary {
        PrfSummary {
            p: self.precision(),
            r: self.recall(),
            f: self.fscore(),
        }
    }
}

impl Add for PRFScore {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            tp: self.tp + rhs.tp,
            fp: self.fp + rhs.fp,
            fn_: self.fn_ + rhs.fn_,
        }
    }
}

impl AddAssign for PRFScore {
    fn add_assign(&mut self, rhs: Self) {
        self.tp += rhs.tp;
        self.fp += rhs.fp;
        self.fn_ += rhs.fn_;
    }
}

/// Pure safe Rust binary ROC-AUC accumulator using trapezoidal integration.
///
/// Mirrors `spacy.scorer.ROCAUCScore` without external numerical crates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ROCAUCScore {
    cands: Vec<f64>,
    golds: Vec<f64>,
}

impl ROCAUCScore {
    /// Create an empty [`ROCAUCScore`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cands: Vec::new(),
            golds: Vec::new(),
        }
    }

    /// Append a `(predicted_score, gold_label)` observation.
    pub fn score_set(&mut self, cand: f64, gold: f64) {
        self.cands.push(cand);
        self.golds.push(gold);
    }

    /// Return `true` if exactly two distinct gold label values have been observed.
    #[must_use]
    pub fn is_binary(&self) -> bool {
        let mut distinct: BTreeSet<u64> = BTreeSet::new();
        for &g in &self.golds {
            let norm = if g == 0.0 { 0.0 } else { g };
            distinct.insert(norm.to_bits());
        }
        distinct.len() == 2
    }

    /// Compute the ROC-AUC score, returning `None` if fewer or more than 2 gold classes exist.
    #[must_use]
    pub fn score(&self) -> Option<f64> {
        self.score_strict().ok()
    }

    /// Strictly compute the ROC-AUC score, returning `E165` when gold labels are not binary.
    pub fn score_strict(&self) -> Result<f64> {
        if !self.is_binary() {
            return Err(SpacyError::domain(
                "E165",
                "Only one class (or non-binary labels) present in the gold labels for ROC AUC.",
            ));
        }

        let n = self.golds.len();
        let mut indices: Vec<usize> = (0..n).collect();
        // Sort scores descending; tied scores are collapsed at the end of each distinct run.
        indices.sort_by(|&a, &b| {
            self.cands[b]
                .total_cmp(&self.cands[a])
                .then_with(|| a.cmp(&b))
        });

        let sorted_scores: Vec<f64> = indices.iter().map(|&i| self.cands[i]).collect();
        let sorted_pos: Vec<f64> = indices
            .iter()
            .map(|&i| {
                if (self.golds[i] - 1.0).abs() < f64::EPSILON {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();

        // Extract last index of each distinct score run (handles ties identically to scikit-learn / spaCy).
        let mut threshold_idxs: Vec<usize> = Vec::new();
        for i in 0..n.saturating_sub(1) {
            if sorted_scores[i] != sorted_scores[i + 1] {
                threshold_idxs.push(i);
            }
        }
        threshold_idxs.push(n - 1);

        let mut cumsum = Vec::with_capacity(n);
        let mut running = 0.0_f64;
        for &v in &sorted_pos {
            running += v;
            cumsum.push(running);
        }
        let expected_sum: f64 = sorted_pos.iter().sum();
        if let Some(&last_sum) = cumsum.last()
            && (last_sum - expected_sum).abs()
                > ROC_CUMSUM_ATOL + ROC_CUMSUM_RTOL * expected_sum.abs()
        {
            return Err(SpacyError::domain(
                "E163",
                "cumsum was found to be unstable in ROC AUC computation.",
            ));
        }

        let mut fps = Vec::with_capacity(threshold_idxs.len() + 1);
        let mut tps = Vec::with_capacity(threshold_idxs.len() + 1);
        fps.push(0.0_f64);
        tps.push(0.0_f64);
        for &ti in &threshold_idxs {
            let tp = cumsum[ti];
            let fp = (ti + 1) as f64 - tp;
            tps.push(tp);
            fps.push(fp);
        }

        let total_fp = fps.last().copied().unwrap_or(0.0);
        let total_tp = tps.last().copied().unwrap_or(0.0);
        if total_fp <= 0.0 || total_tp <= 0.0 {
            return Err(SpacyError::domain(
                "E165",
                "ROC AUC requires both positive (1.0) and negative gold observations.",
            ));
        }

        let fpr: Vec<f64> = fps.iter().map(|&f| f / total_fp).collect();
        let tpr: Vec<f64> = tps.iter().map(|&t| t / total_tp).collect();

        // Composite trapezoidal integration along monotonically non-decreasing fpr.
        let mut area = 0.0_f64;
        for i in 0..(fpr.len() - 1) {
            let dx = fpr[i + 1] - fpr[i];
            if dx < -1e-12 {
                return Err(SpacyError::domain(
                    "E164",
                    "ROC FPR sequence is not monotonic.",
                ));
            }
            area += dx * (tpr[i] + tpr[i + 1]) * 0.5;
        }
        Ok(area)
    }
}

/// Neutral, `serde_json`-free value model representing spaCy evaluation metrics.
#[derive(Debug, Clone, PartialEq)]
pub enum ScoreValue {
    /// Numeric scalar metric (e.g. `token_acc`, `ents_f`, `dep_las`).
    Scalar(f64),
    /// Missing/inapplicable metric (`None` / JSON `null`).
    None,
    /// Descriptive text label (e.g. `cats_score_desc`, `nel_score_desc`).
    Text(String),
    /// Per-label or per-feature precision/recall/F1 map (e.g. `ents_per_type`).
    PerTypePrf(BTreeMap<String, PrfSummary>),
    /// Per-label optional scalar map (e.g. `cats_auc_per_type`).
    PerTypeScalar(BTreeMap<String, Option<f64>>),
}

/// Deterministic ordered map of evaluation metric names to [`ScoreValue`].
pub type ScoreMap = BTreeMap<String, ScoreValue>;

/// Neutral JSON proxy for serializing [`ScoreValue`] without exposing `serde_json`.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum ScoreJsonProxy {
    Null,
    Float(f64),
    Text(String),
    PerTypePrf(BTreeMap<String, PrfSummary>),
    PerTypeScalar(BTreeMap<String, Option<f64>>),
}

impl ScoreValue {
    /// Return the underlying `f64` if this is [`ScoreValue::Scalar`].
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Scalar(v) => Some(*v),
            _ => None,
        }
    }

    /// Return `true` when this value is [`ScoreValue::None`].
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Convert this [`ScoreValue`] into a crate-owned [`ExtValue`].
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        match self {
            Self::Scalar(v) => ExtValue::Float(*v),
            Self::None => ExtValue::Null,
            Self::Text(s) => ExtValue::String(s.clone()),
            Self::PerTypePrf(map) => {
                let mut outer = BTreeMap::new();
                for (k, prf) in map {
                    let mut inner = BTreeMap::new();
                    inner.insert(String::from("p"), ExtValue::Float(prf.p));
                    inner.insert(String::from("r"), ExtValue::Float(prf.r));
                    inner.insert(String::from("f"), ExtValue::Float(prf.f));
                    outer.insert(k.clone(), ExtValue::Map(inner));
                }
                ExtValue::Map(outer)
            }
            Self::PerTypeScalar(map) => {
                let mut outer = BTreeMap::new();
                for (k, opt) in map {
                    outer.insert(
                        k.clone(),
                        match opt {
                            Some(v) => ExtValue::Float(*v),
                            None => ExtValue::Null,
                        },
                    );
                }
                ExtValue::Map(outer)
            }
        }
    }

    /// Reconstruct a [`ScoreValue`] from an [`ExtValue`].
    pub fn from_ext_value(val: &ExtValue) -> Result<Self> {
        match val {
            ExtValue::Null => Ok(Self::None),
            ExtValue::Float(f) => Ok(Self::Scalar(*f)),
            ExtValue::Int(i) => Ok(Self::Scalar(*i as f64)),
            ExtValue::String(s) => Ok(Self::Text(s.clone())),
            ExtValue::Map(map) => {
                if map.is_empty() {
                    return Ok(Self::PerTypePrf(BTreeMap::new()));
                }
                let is_prf = map.values().any(|v| matches!(v, ExtValue::Map(_)));
                if is_prf {
                    let mut out = BTreeMap::new();
                    for (k, entry) in map {
                        let ExtValue::Map(inner) = entry else {
                            return Err(SpacyError::InvalidInput(format!(
                                "expected PRF map for score key '{k}'"
                            )));
                        };
                        let p = ext_as_f64(inner.get("p"))?;
                        let r = ext_as_f64(inner.get("r"))?;
                        let f = ext_as_f64(inner.get("f"))?;
                        out.insert(k.clone(), PrfSummary { p, r, f });
                    }
                    Ok(Self::PerTypePrf(out))
                } else {
                    let mut out = BTreeMap::new();
                    for (k, entry) in map {
                        match entry {
                            ExtValue::Null => {
                                out.insert(k.clone(), None);
                            }
                            ExtValue::Float(f) => {
                                out.insert(k.clone(), Some(*f));
                            }
                            ExtValue::Int(i) => {
                                out.insert(k.clone(), Some(*i as f64));
                            }
                            other => {
                                return Err(SpacyError::InvalidInput(format!(
                                    "unexpected score value {other:?} for key '{k}'"
                                )));
                            }
                        }
                    }
                    Ok(Self::PerTypeScalar(out))
                }
            }
            other => Err(SpacyError::InvalidInput(format!(
                "cannot convert ExtValue {other:?} to ScoreValue"
            ))),
        }
    }

    fn to_json_proxy(&self) -> ScoreJsonProxy {
        match self {
            Self::Scalar(v) => ScoreJsonProxy::Float(*v),
            Self::None => ScoreJsonProxy::Null,
            Self::Text(s) => ScoreJsonProxy::Text(s.clone()),
            Self::PerTypePrf(m) => ScoreJsonProxy::PerTypePrf(m.clone()),
            Self::PerTypeScalar(m) => ScoreJsonProxy::PerTypeScalar(m.clone()),
        }
    }

    /// Serialize this [`ScoreValue`] to a deterministic JSON string.
    pub fn to_json_str(&self) -> Result<String> {
        json_dumps(&self.to_json_proxy())
    }
}

fn ext_as_f64(val: Option<&ExtValue>) -> Result<f64> {
    match val {
        Some(ExtValue::Float(f)) => Ok(*f),
        Some(ExtValue::Int(i)) => Ok(*i as f64),
        other => Err(SpacyError::InvalidInput(format!(
            "expected numeric PRF field, got {other:?}"
        ))),
    }
}

/// Convert a [`ScoreMap`] into an [`ExtValue::Map`].
#[must_use]
pub fn score_map_to_ext_value(scores: &ScoreMap) -> ExtValue {
    let map = scores
        .iter()
        .map(|(k, v)| (k.clone(), v.to_ext_value()))
        .collect();
    ExtValue::Map(map)
}

/// Reconstruct a [`ScoreMap`] from an [`ExtValue::Map`].
pub fn score_map_from_ext_value(val: &ExtValue) -> Result<ScoreMap> {
    let ExtValue::Map(map) = val else {
        return Err(SpacyError::InvalidInput(String::from(
            "expected ExtValue::Map for ScoreMap",
        )));
    };
    let mut out = ScoreMap::new();
    for (k, v) in map {
        out.insert(k.clone(), ScoreValue::from_ext_value(v)?);
    }
    Ok(out)
}

/// Serialize a [`ScoreMap`] to a deterministic UTF-8 JSON object string.
pub fn score_map_to_json_str(scores: &ScoreMap) -> Result<String> {
    let proxy: BTreeMap<&String, ScoreJsonProxy> =
        scores.iter().map(|(k, v)| (k, v.to_json_proxy())).collect();
    json_dumps(&proxy)
}

/// Score tokenization accuracy and character-span PRF (`token_acc`, `token_p`, `token_r`, `token_f`).
#[must_use]
pub fn score_tokenization(examples: &[Example]) -> ScoreMap {
    let mut acc_score = PRFScore::new();
    let mut prf_score = PRFScore::new();

    for example in examples {
        let gold_doc = &example.reference;
        let pred_doc = &example.predicted;
        if gold_doc.has_unknown_spaces() {
            continue;
        }
        let align = example.alignment();
        let mut gold_spans: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut pred_spans: BTreeSet<(usize, usize)> = BTreeSet::new();

        for token in gold_doc.iter() {
            if token.text().chars().all(char::is_whitespace) {
                continue;
            }
            gold_spans.insert((token.idx(), token.idx() + token.len()));
        }
        for token in pred_doc.iter() {
            if token.text().chars().all(char::is_whitespace) {
                continue;
            }
            pred_spans.insert((token.idx(), token.idx() + token.len()));
            if align.x2y_at(token.i()).len() != 1 {
                acc_score.fp += 1.0;
            } else {
                acc_score.tp += 1.0;
            }
        }
        prf_score.score_set(&pred_spans, &gold_spans);
    }

    let mut out = ScoreMap::new();
    if !acc_score.is_empty() {
        out.insert(
            String::from("token_acc"),
            ScoreValue::Scalar(acc_score.precision()),
        );
        out.insert(
            String::from("token_p"),
            ScoreValue::Scalar(prf_score.precision()),
        );
        out.insert(
            String::from("token_r"),
            ScoreValue::Scalar(prf_score.recall()),
        );
        out.insert(
            String::from("token_f"),
            ScoreValue::Scalar(prf_score.fscore()),
        );
    } else {
        out.insert(String::from("token_acc"), ScoreValue::None);
        out.insert(String::from("token_p"), ScoreValue::None);
        out.insert(String::from("token_r"), ScoreValue::None);
        out.insert(String::from("token_f"), ScoreValue::None);
    }
    out
}

/// Score a token-level attribute (`tag`, `pos`, `morph`, `lemma`, etc.) returning `{attr_name}_acc`.
pub fn score_token_attr(examples: &[Example], attr: AttrId, attr_name: &str) -> Result<ScoreMap> {
    let mut tag_score = PRFScore::new();

    for example in examples {
        let gold_doc = &example.reference;
        let pred_doc = &example.predicted;
        let align = example.alignment();

        let mut gold_tags: BTreeSet<(usize, u64)> = BTreeSet::new();
        let mut missing_indices: BTreeSet<usize> = BTreeSet::new();

        for token in gold_doc.iter() {
            let val = token_attr_id(&token, attr);
            if val != 0 {
                gold_tags.insert((token.i(), val));
            } else {
                missing_indices.insert(token.i());
            }
        }

        let mut pred_tags: BTreeSet<(usize, u64)> = BTreeSet::new();
        for token in pred_doc.iter() {
            if token.text().chars().all(char::is_whitespace) {
                continue;
            }
            let mapped = align.x2y_at(token.i());
            if mapped.len() == 1
                && let Ok(gold_i) = usize::try_from(mapped[0])
                && !missing_indices.contains(&gold_i)
            {
                let val = token_attr_id(&token, attr);
                pred_tags.insert((gold_i, val));
            }
        }

        tag_score.score_set(&pred_tags, &gold_tags);
    }

    let key = format!("{attr_name}_acc");
    let mut out = ScoreMap::new();
    if tag_score.is_empty() {
        out.insert(key, ScoreValue::None);
    } else {
        out.insert(key, ScoreValue::Scalar(tag_score.fscore()));
    }
    Ok(out)
}

fn token_attr_id(token: &spacy_core::tokens::token::Token<'_>, attr: AttrId) -> u64 {
    match attr {
        AttrId::Pos => token.pos().as_u64(),
        AttrId::Tag => token.tag(),
        AttrId::Lemma => token.lemma(),
        AttrId::Morph => token.morph_id(),
        AttrId::Dep => token.dep(),
        AttrId::Orth => token.orth(),
        AttrId::Lower => token.lower(),
        AttrId::Norm => token.norm(),
        AttrId::Shape => token.shape(),
        AttrId::EntType => token.ent_type(),
        AttrId::EntIob => u64::from(token.ent_iob()),
        AttrId::EntId => token.ent_id(),
        AttrId::EntKbId => token.ent_kb_id(),
        _ => 0,
    }
}

/// Score UFEATS morphological features (`{attr_name}_micro_p/r/f` and `{attr_name}_per_feat`).
pub fn score_token_attr_per_feat(
    examples: &[Example],
    attr: AttrId,
    attr_name: &str,
) -> Result<ScoreMap> {
    let mut micro_score = PRFScore::new();
    let mut per_feat: BTreeMap<String, PRFScore> = BTreeMap::new();

    for example in examples {
        let gold_doc = &example.reference;
        let pred_doc = &example.predicted;
        let align = example.alignment();

        let mut gold_per_feat: BTreeMap<String, BTreeSet<(usize, String)>> = BTreeMap::new();
        let mut missing_indices: BTreeSet<usize> = BTreeSet::new();

        for token in gold_doc.iter() {
            let val = token_attr_id(&token, attr);
            if val == 0 {
                missing_indices.insert(token.i());
                continue;
            }
            let morph_str = gold_doc.vocab().strings().get(val)?;
            if morph_str.is_empty() {
                missing_indices.insert(token.i());
                continue;
            }
            for feat in morph_str.split(FEATURE_SEP) {
                if let Some((field, _values)) = feat.split_once(FIELD_SEP) {
                    per_feat.entry(field.to_string()).or_default();
                    gold_per_feat
                        .entry(field.to_string())
                        .or_default()
                        .insert((token.i(), feat.to_string()));
                }
            }
        }

        let mut pred_per_feat: BTreeMap<String, BTreeSet<(usize, String)>> = BTreeMap::new();
        for token in pred_doc.iter() {
            if token.text().chars().all(char::is_whitespace) {
                continue;
            }
            let mapped = align.x2y_at(token.i());
            if mapped.len() == 1
                && let Ok(gold_i) = usize::try_from(mapped[0])
                && !missing_indices.contains(&gold_i)
            {
                let val = token_attr_id(&token, attr);
                if val == 0 {
                    continue;
                }
                let morph_str = pred_doc.vocab().strings().get(val)?;
                if morph_str.is_empty() {
                    continue;
                }
                for feat in morph_str.split(FEATURE_SEP) {
                    if let Some((field, _values)) = feat.split_once(FIELD_SEP) {
                        per_feat.entry(field.to_string()).or_default();
                        pred_per_feat
                            .entry(field.to_string())
                            .or_default()
                            .insert((gold_i, feat.to_string()));
                    }
                }
            }
        }

        let empty_set: BTreeSet<(usize, String)> = BTreeSet::new();
        for (field, prf) in &mut per_feat {
            let pred_s = pred_per_feat.get(field).unwrap_or(&empty_set);
            let gold_s = gold_per_feat.get(field).unwrap_or(&empty_set);
            micro_score.score_set(pred_s, gold_s);
            prf.score_set(pred_s, gold_s);
        }
    }

    let mut out = ScoreMap::new();
    if !micro_score.is_empty() {
        out.insert(
            format!("{attr_name}_micro_p"),
            ScoreValue::Scalar(micro_score.precision()),
        );
        out.insert(
            format!("{attr_name}_micro_r"),
            ScoreValue::Scalar(micro_score.recall()),
        );
        out.insert(
            format!("{attr_name}_micro_f"),
            ScoreValue::Scalar(micro_score.fscore()),
        );
        out.insert(
            format!("{attr_name}_per_feat"),
            ScoreValue::PerTypePrf(
                per_feat
                    .into_iter()
                    .map(|(k, v)| (k, v.to_summary()))
                    .collect(),
            ),
        );
    } else {
        out.insert(format!("{attr_name}_micro_p"), ScoreValue::None);
        out.insert(format!("{attr_name}_micro_r"), ScoreValue::None);
        out.insert(format!("{attr_name}_micro_f"), ScoreValue::None);
        out.insert(format!("{attr_name}_per_feat"), ScoreValue::None);
    }
    Ok(out)
}

/// Score syntactic dependencies (`{attr_name}_uas`, `{attr_name}_las`, `{attr_name}_las_per_type`).
///
/// Mirrors `spacy.scorer.Scorer.score_deps` and `parser_score`: lowercases dependency labels and
/// skips labels in `ignore_labels` (typically `&["p", "punct"]`).
pub fn score_deps(
    examples: &[Example],
    attr_name: &str,
    ignore_labels: &[&str],
) -> Result<ScoreMap> {
    let ignored: BTreeSet<String> = ignore_labels.iter().map(|s| s.to_lowercase()).collect();
    let mut unlabelled = PRFScore::new();
    let mut labelled = PRFScore::new();
    let mut labelled_per_dep: BTreeMap<String, PRFScore> = BTreeMap::new();

    for example in examples {
        let gold_doc = &example.reference;
        let pred_doc = &example.predicted;
        let align = example.alignment();

        let mut missing_indices: BTreeSet<usize> = BTreeSet::new();
        let mut gold_deps: BTreeSet<(usize, usize, String)> = BTreeSet::new();
        let mut gold_deps_per_dep: BTreeMap<String, BTreeSet<(usize, usize, String)>> =
            BTreeMap::new();

        for token in gold_doc.iter() {
            let dep_id = token.dep();
            if dep_id == 0 {
                missing_indices.insert(token.i());
                continue;
            }
            let dep_str = gold_doc.vocab().strings().get(dep_id)?.to_lowercase();
            if dep_str.is_empty() {
                missing_indices.insert(token.i());
                continue;
            }
            if !ignored.contains(&dep_str) {
                let item = (token.i(), token.head().i(), dep_str.clone());
                gold_deps.insert(item.clone());
                labelled_per_dep.entry(dep_str.clone()).or_default();
                gold_deps_per_dep.entry(dep_str).or_default().insert(item);
            }
        }

        let mut pred_deps: BTreeSet<(usize, usize, String)> = BTreeSet::new();
        let mut pred_deps_per_dep: BTreeMap<String, BTreeSet<(usize, usize, String)>> =
            BTreeMap::new();

        for token in pred_doc.iter() {
            if token.text().chars().all(char::is_whitespace) {
                continue;
            }
            let mapped = align.x2y_at(token.i());
            let gold_i = if mapped.len() == 1 {
                usize::try_from(mapped[0]).ok()
            } else {
                None
            };
            if let Some(gi) = gold_i
                && missing_indices.contains(&gi)
            {
                continue;
            }
            let dep_str = if token.dep() == 0 {
                String::new()
            } else {
                pred_doc.vocab().strings().get(token.dep())?.to_lowercase()
            };
            if !ignored.contains(&dep_str) && !token.text().trim().is_empty() {
                let head_i = token.head().i();
                let mapped_head = align.x2y_at(head_i);
                let gold_head = if mapped_head.len() == 1 {
                    usize::try_from(mapped_head[0]).ok()
                } else {
                    None
                };
                match (gold_i, gold_head) {
                    (Some(gi), Some(gh)) => {
                        let item = (gi, gh, dep_str.clone());
                        pred_deps.insert(item.clone());
                        labelled_per_dep.entry(dep_str.clone()).or_default();
                        pred_deps_per_dep.entry(dep_str).or_default().insert(item);
                    }
                    _ => {
                        unlabelled.fp += 1.0;
                        labelled.fp += 1.0;
                    }
                }
            }
        }

        labelled.score_set(&pred_deps, &gold_deps);
        let empty_set: BTreeSet<(usize, usize, String)> = BTreeSet::new();
        for (dep, prf) in &mut labelled_per_dep {
            let p_set = pred_deps_per_dep.get(dep).unwrap_or(&empty_set);
            let g_set = gold_deps_per_dep.get(dep).unwrap_or(&empty_set);
            prf.score_set(p_set, g_set);
        }
        let pred_unlabelled: BTreeSet<(usize, usize)> =
            pred_deps.iter().map(|&(i, h, _)| (i, h)).collect();
        let gold_unlabelled: BTreeSet<(usize, usize)> =
            gold_deps.iter().map(|&(i, h, _)| (i, h)).collect();
        unlabelled.score_set(&pred_unlabelled, &gold_unlabelled);
    }

    let mut out = ScoreMap::new();
    if !unlabelled.is_empty() {
        out.insert(
            format!("{attr_name}_uas"),
            ScoreValue::Scalar(unlabelled.fscore()),
        );
        out.insert(
            format!("{attr_name}_las"),
            ScoreValue::Scalar(labelled.fscore()),
        );
        out.insert(
            format!("{attr_name}_las_per_type"),
            ScoreValue::PerTypePrf(
                labelled_per_dep
                    .into_iter()
                    .map(|(k, v)| (k, v.to_summary()))
                    .collect(),
            ),
        );
    } else {
        out.insert(format!("{attr_name}_uas"), ScoreValue::None);
        out.insert(format!("{attr_name}_las"), ScoreValue::None);
        out.insert(format!("{attr_name}_las_per_type"), ScoreValue::None);
    }
    Ok(out)
}

/// Score sentence segmentation (`sents_p`, `sents_r`, `sents_f`).
pub fn score_sents(examples: &[Example]) -> Result<ScoreMap> {
    let mut scores = score_spans(examples, "sents", None, true, false)?;
    scores.remove("sents_per_type");
    Ok(scores)
}

/// Score labeled or unlabeled spans (`{attr}_p`, `{attr}_r`, `{attr}_f`, and optional `{attr}_per_type`).
///
/// - When `spans_key` is `Some(key)`, reads spans from `doc.spans()[key]` and skips documents
///   whose `reference` lacks `key`.
/// - When `spans_key` is `None` and `attr == "sents"`, reads `doc.sents()` (skipping docs without `SENT_START`).
/// - When `spans_key` is `None` and `attr == "ents"`, reads `doc.ents()` (skipping docs without `ENT_IOB`).
pub fn score_spans(
    examples: &[Example],
    attr: &str,
    spans_key: Option<&str>,
    labeled: bool,
    allow_overlap: bool,
) -> Result<ScoreMap> {
    let mut score = PRFScore::new();
    let mut score_per_type: BTreeMap<String, PRFScore> = BTreeMap::new();

    for example in examples {
        let pred_doc = &example.predicted;
        let gold_doc = &example.reference;

        let (gold_has, pred_has) = match spans_key {
            Some(key) => (
                gold_doc.span_group(key).is_some(),
                pred_doc.span_group(key).is_some(),
            ),
            None if attr == "sents" => (
                gold_doc.has_annotation(AttrId::SentStart),
                pred_doc.has_annotation(AttrId::SentStart),
            ),
            None if attr == "ents" => (
                gold_doc.has_annotation(AttrId::EntIob),
                pred_doc.has_annotation(AttrId::EntIob),
            ),
            None => (true, true),
        };

        if !gold_has {
            continue;
        }

        let gold_records = extract_doc_spans(gold_doc, attr, spans_key)?;
        let pred_records = if pred_has {
            extract_doc_spans(pred_doc, attr, spans_key)?
        } else {
            Vec::new()
        };

        let mut labels: BTreeSet<String> = BTreeSet::new();
        for rec in &gold_records {
            labels.insert(resolve_span_label(gold_doc, rec.label)?);
        }
        for rec in &pred_records {
            labels.insert(resolve_span_label(pred_doc, rec.label)?);
        }

        let mut gold_per_type: BTreeMap<String, BTreeSet<(String, usize, usize)>> = BTreeMap::new();
        let mut pred_per_type: BTreeMap<String, BTreeSet<(String, usize, usize)>> = BTreeMap::new();
        for label in &labels {
            score_per_type.entry(label.clone()).or_default();
            gold_per_type.entry(label.clone()).or_default();
            pred_per_type.entry(label.clone()).or_default();
        }

        let mut gold_spans: BTreeSet<(String, usize, usize)> = BTreeSet::new();
        let mut pred_spans: BTreeSet<(String, usize, usize)> = BTreeSet::new();

        for rec in &gold_records {
            let label = resolve_span_label(gold_doc, rec.label)?;
            let key_label = if labeled {
                label.clone()
            } else {
                String::new()
            };
            let end_incl = rec.end.saturating_sub(1);
            gold_spans.insert((key_label.clone(), rec.start, end_incl));
            if let Some(bucket) = gold_per_type.get_mut(&label) {
                bucket.insert((key_label, rec.start, end_incl));
            }
        }

        if pred_has {
            let aligned_preds = example.get_aligned_spans_x2y(&pred_records, allow_overlap);
            for rec in &aligned_preds {
                let label = resolve_span_label(pred_doc, rec.label)?;
                let key_label = if labeled {
                    label.clone()
                } else {
                    String::new()
                };
                let end_incl = rec.end.saturating_sub(1);
                pred_spans.insert((key_label.clone(), rec.start, end_incl));
                if let Some(bucket) = pred_per_type.get_mut(&label) {
                    bucket.insert((key_label, rec.start, end_incl));
                }
            }
        }

        if labeled {
            for (k, prf) in &mut score_per_type {
                if let (Some(p_set), Some(g_set)) = (pred_per_type.get(k), gold_per_type.get(k)) {
                    prf.score_set(p_set, g_set);
                }
            }
        }
        score.score_set(&pred_spans, &gold_spans);
    }

    let mut out = ScoreMap::new();
    if !score.is_empty() {
        out.insert(format!("{attr}_p"), ScoreValue::Scalar(score.precision()));
        out.insert(format!("{attr}_r"), ScoreValue::Scalar(score.recall()));
        out.insert(format!("{attr}_f"), ScoreValue::Scalar(score.fscore()));
        if labeled {
            out.insert(
                format!("{attr}_per_type"),
                ScoreValue::PerTypePrf(
                    score_per_type
                        .into_iter()
                        .map(|(k, v)| (k, v.to_summary()))
                        .collect(),
                ),
            );
        }
    } else {
        out.insert(format!("{attr}_p"), ScoreValue::None);
        out.insert(format!("{attr}_r"), ScoreValue::None);
        out.insert(format!("{attr}_f"), ScoreValue::None);
        if labeled {
            out.insert(format!("{attr}_per_type"), ScoreValue::None);
        }
    }
    Ok(out)
}

fn extract_doc_spans(
    doc: &spacy_core::tokens::doc::Doc,
    attr: &str,
    spans_key: Option<&str>,
) -> Result<Vec<SpanRecord>> {
    if let Some(key) = spans_key {
        Ok(match doc.span_group(key) {
            Some(g) => g.records().to_vec(),
            None => Vec::new(),
        })
    } else if attr == "sents" {
        Ok(doc
            .sents()?
            .into_iter()
            .map(|s| SpanRecord::new(s.start(), s.end()))
            .collect())
    } else if attr == "ents" {
        Ok(doc.ents().into_iter().map(SpanRecord::from_span).collect())
    } else {
        Ok(match doc.span_group(attr) {
            Some(g) => g.records().to_vec(),
            None => Vec::new(),
        })
    }
}

fn resolve_span_label(doc: &spacy_core::tokens::doc::Doc, label_id: u64) -> Result<String> {
    if label_id == 0 {
        Ok(String::new())
    } else {
        Ok(doc.vocab().strings().get(label_id)?.to_string())
    }
}

/// Score named entities (`ents_p`, `ents_r`, `ents_f`, `ents_per_type`) matching `spacy.scorer.get_ner_prf`.
pub fn get_ner_prf(examples: &[Example]) -> Result<ScoreMap> {
    let mut score_per_type: BTreeMap<String, PRFScore> = BTreeMap::new();

    for eg in examples {
        if !eg.reference.has_annotation(AttrId::EntIob) {
            continue;
        }
        let mut golds: BTreeSet<(String, usize, usize)> = BTreeSet::new();
        for ent in eg.reference.ents() {
            let label = ent.label_()?.to_string();
            golds.insert((label, ent.start(), ent.end()));
        }

        for pred_ent in eg.predicted.ents() {
            let label = pred_ent.label_()?.to_string();
            score_per_type.entry(label.clone()).or_default();
            let indices = eg.alignment().x2y_range(pred_ent.start(), pred_ent.end());
            if let (Some(&first_i32), Some(&last_i32)) = (indices.first(), indices.last())
                && let (Ok(first), Ok(last)) =
                    (usize::try_from(first_i32), usize::try_from(last_i32))
            {
                let g_start = first;
                let g_end = last + 1;
                let all_annotated = (g_start..g_end)
                    .all(|idx| eg.reference.get(idx).is_some_and(|tok| tok.ent_iob() != 0));
                if all_annotated {
                    let key = (label.clone(), g_start, g_end);
                    if golds.remove(&key) {
                        if let Some(prf) = score_per_type.get_mut(&label) {
                            prf.tp += 1.0;
                        }
                    } else if let Some(prf) = score_per_type.get_mut(&label) {
                        prf.fp += 1.0;
                    }
                }
            }
        }

        for (label, _, _) in golds {
            score_per_type.entry(label).or_default().fn_ += 1.0;
        }
    }

    let mut totals = PRFScore::new();
    for prf in score_per_type.values() {
        totals += *prf;
    }

    let mut out = ScoreMap::new();
    if !totals.is_empty() {
        out.insert(
            String::from("ents_p"),
            ScoreValue::Scalar(totals.precision()),
        );
        out.insert(String::from("ents_r"), ScoreValue::Scalar(totals.recall()));
        out.insert(String::from("ents_f"), ScoreValue::Scalar(totals.fscore()));
        out.insert(
            String::from("ents_per_type"),
            ScoreValue::PerTypePrf(
                score_per_type
                    .into_iter()
                    .map(|(k, v)| (k, v.to_summary()))
                    .collect(),
            ),
        );
    } else {
        out.insert(String::from("ents_p"), ScoreValue::None);
        out.insert(String::from("ents_r"), ScoreValue::None);
        out.insert(String::from("ents_f"), ScoreValue::None);
        out.insert(String::from("ents_per_type"), ScoreValue::None);
    }
    Ok(out)
}

/// Score document-level text categorization (`Doc.cats`) matching `spacy.scorer.Scorer.score_cats`.
pub fn score_cats(
    examples: &[Example],
    attr: &str,
    labels: &[String],
    multi_label: bool,
    positive_label: Option<&str>,
    threshold: Option<f64>,
) -> Result<ScoreMap> {
    let eff_threshold = if !multi_label {
        0.0
    } else {
        threshold.unwrap_or(0.5)
    };
    if !eff_threshold.is_finite() {
        return Err(SpacyError::InvalidInput(format!(
            "score_cats threshold must be finite, got {eff_threshold}"
        )));
    }

    let label_set: BTreeSet<String> = if labels.is_empty() {
        let mut inferred = BTreeSet::new();
        for eg in examples {
            for k in eg.reference.cats().keys() {
                inferred.insert(k.clone());
            }
            for k in eg.predicted.cats().keys() {
                inferred.insert(k.clone());
            }
        }
        inferred
    } else {
        labels.iter().cloned().collect()
    };

    let mut f_per_type: BTreeMap<String, PRFScore> = label_set
        .iter()
        .map(|l| (l.clone(), PRFScore::new()))
        .collect();
    let mut auc_per_type: BTreeMap<String, ROCAUCScore> = label_set
        .iter()
        .map(|l| (l.clone(), ROCAUCScore::new()))
        .collect();

    for example in examples {
        let pred_cats: BTreeMap<&str, f64> = example
            .predicted
            .cats()
            .iter()
            .filter(|(k, _)| label_set.contains(k.as_str()))
            .map(|(k, &v)| (k.as_str(), v))
            .collect();
        let gold_cats: BTreeMap<&str, f64> = example
            .reference
            .cats()
            .iter()
            .filter(|(k, _)| label_set.contains(k.as_str()))
            .map(|(k, &v)| (k.as_str(), v))
            .collect();

        for label in &label_set {
            let pred_score = pred_cats.get(label.as_str()).copied().unwrap_or(0.0);
            let mut gold_score = gold_cats.get(label.as_str()).copied();
            if !multi_label && gold_score.is_none_or(|v| v == 0.0) {
                gold_score = Some(0.0);
            }
            if let Some(gs) = gold_score
                && let Some(auc) = auc_per_type.get_mut(label)
            {
                auc.score_set(pred_score, gs);
            }
        }

        if multi_label {
            for label in &label_set {
                let pred_score = pred_cats.get(label.as_str()).copied().unwrap_or(0.0);
                if let Some(&gold_score) = gold_cats.get(label.as_str())
                    && let Some(prf) = f_per_type.get_mut(label)
                {
                    if pred_score >= eff_threshold && gold_score > 0.0 {
                        prf.tp += 1.0;
                    } else if pred_score >= eff_threshold && gold_score == 0.0 {
                        prf.fp += 1.0;
                    } else if pred_score < eff_threshold && gold_score > 0.0 {
                        prf.fn_ += 1.0;
                    }
                }
            }
        } else if !pred_cats.is_empty() && !gold_cats.is_empty() {
            if let (Some((pred_label, _)), Some((gold_label, _))) =
                (max_cat_entry(&pred_cats), max_cat_entry(&gold_cats))
            {
                if pred_label == gold_label {
                    if let Some(prf) = f_per_type.get_mut(pred_label) {
                        prf.tp += 1.0;
                    }
                } else {
                    if let Some(prf) = f_per_type.get_mut(gold_label) {
                        prf.fn_ += 1.0;
                    }
                    if let Some(prf) = f_per_type.get_mut(pred_label) {
                        prf.fp += 1.0;
                    }
                }
            }
        } else if !gold_cats.is_empty() {
            if let Some((gold_label, gold_score)) = max_cat_entry(&gold_cats)
                && gold_score > 0.0
                && let Some(prf) = f_per_type.get_mut(gold_label)
            {
                prf.fn_ += 1.0;
            }
        } else if !pred_cats.is_empty()
            && let Some((pred_label, _)) = max_cat_entry(&pred_cats)
            && let Some(prf) = f_per_type.get_mut(pred_label)
        {
            prf.fp += 1.0;
        }
    }

    let mut micro_prf = PRFScore::new();
    for prf in f_per_type.values() {
        micro_prf += *prf;
    }

    let n_cats = (f_per_type.len() as f64) + PRF_EPS;
    let macro_p = f_per_type.values().map(PRFScore::precision).sum::<f64>() / n_cats;
    let macro_r = f_per_type.values().map(PRFScore::recall).sum::<f64>() / n_cats;
    let macro_f = f_per_type.values().map(PRFScore::fscore).sum::<f64>() / n_cats;

    let mut auc_map: BTreeMap<String, Option<f64>> = BTreeMap::new();
    let mut auc_sum = 0.0_f64;
    for (k, auc) in &auc_per_type {
        let val = auc.score();
        if let Some(s) = val {
            auc_sum += s;
        }
        auc_map.insert(k.clone(), val);
    }
    let macro_auc = auc_sum / n_cats;

    let f_summary_map: BTreeMap<String, PrfSummary> = f_per_type
        .iter()
        .map(|(k, v)| (k.clone(), v.to_summary()))
        .collect();

    let (overall_score, overall_desc) = if label_set.len() == 2
        && !multi_label
        && let Some(pos_lbl) = positive_label
        && let Some(pos_prf) = f_summary_map.get(pos_lbl)
    {
        (pos_prf.f, format!("F ({pos_lbl})"))
    } else if !multi_label {
        (macro_f, String::from("macro F"))
    } else {
        (macro_auc, String::from("macro AUC"))
    };

    let mut out = ScoreMap::new();
    out.insert(format!("{attr}_score"), ScoreValue::Scalar(overall_score));
    out.insert(format!("{attr}_score_desc"), ScoreValue::Text(overall_desc));
    out.insert(
        format!("{attr}_micro_p"),
        ScoreValue::Scalar(micro_prf.precision()),
    );
    out.insert(
        format!("{attr}_micro_r"),
        ScoreValue::Scalar(micro_prf.recall()),
    );
    out.insert(
        format!("{attr}_micro_f"),
        ScoreValue::Scalar(micro_prf.fscore()),
    );
    out.insert(format!("{attr}_macro_p"), ScoreValue::Scalar(macro_p));
    out.insert(format!("{attr}_macro_r"), ScoreValue::Scalar(macro_r));
    out.insert(format!("{attr}_macro_f"), ScoreValue::Scalar(macro_f));
    out.insert(format!("{attr}_macro_auc"), ScoreValue::Scalar(macro_auc));
    out.insert(
        format!("{attr}_f_per_type"),
        ScoreValue::PerTypePrf(f_summary_map),
    );
    out.insert(
        format!("{attr}_auc_per_type"),
        ScoreValue::PerTypeScalar(auc_map),
    );
    Ok(out)
}

fn max_cat_entry<'a>(cats: &BTreeMap<&'a str, f64>) -> Option<(&'a str, f64)> {
    let mut best: Option<(&'a str, f64)> = None;
    for (&k, &v) in cats {
        match best {
            None => best = Some((k, v)),
            Some((_, bv)) if v > bv => best = Some((k, v)),
            _ => {}
        }
    }
    best
}

/// Score named entity linking (`nel_score`, `nel_score_desc`, `nel_micro_p/r/f`,
/// `nel_macro_p/r/f`, `nel_f_per_type`) matching `spacy.scorer.Scorer.score_links`.
pub fn score_links(examples: &[Example], negative_labels: &[&str]) -> Result<ScoreMap> {
    let neg_set: BTreeSet<&str> = negative_labels.iter().copied().collect();
    let mut f_per_type: BTreeMap<String, PRFScore> = BTreeMap::new();

    for example in examples {
        let mut gold_by_offset: BTreeMap<(usize, usize), (String, String)> = BTreeMap::new();
        for gold_ent in example.reference.ents() {
            let label = gold_ent.label_()?.to_string();
            let kb_id = gold_ent.kb_id_()?.to_string();
            gold_by_offset.insert((gold_ent.start_char(), gold_ent.end_char()), (label, kb_id));
        }

        for pred_ent in example.predicted.ents() {
            let key = (pred_ent.start_char(), pred_ent.end_char());
            if let Some((label, gold_kb)) = gold_by_offset.get(&key) {
                let prf = f_per_type.entry(label.clone()).or_default();
                let pred_kb = pred_ent.kb_id_()?.to_string();
                let gold_neg = neg_set.contains(gold_kb.as_str());
                let pred_neg = neg_set.contains(pred_kb.as_str());

                if gold_neg && pred_neg {
                    // Ignore true negatives.
                } else if gold_kb == &pred_kb {
                    prf.tp += 1.0;
                } else if gold_neg {
                    prf.fp += 1.0;
                } else if pred_neg {
                    prf.fn_ += 1.0;
                } else {
                    prf.fp += 1.0;
                    prf.fn_ += 1.0;
                }
            }
        }
    }

    let mut micro_prf = PRFScore::new();
    for prf in f_per_type.values() {
        micro_prf += *prf;
    }

    let n_labels = (f_per_type.len() as f64) + PRF_EPS;
    let macro_p = f_per_type.values().map(PRFScore::precision).sum::<f64>() / n_labels;
    let macro_r = f_per_type.values().map(PRFScore::recall).sum::<f64>() / n_labels;
    let macro_f = f_per_type.values().map(PRFScore::fscore).sum::<f64>() / n_labels;

    let mut out = ScoreMap::new();
    out.insert(
        String::from("nel_score"),
        ScoreValue::Scalar(micro_prf.fscore()),
    );
    out.insert(
        String::from("nel_score_desc"),
        ScoreValue::Text(String::from("micro F")),
    );
    out.insert(
        String::from("nel_micro_p"),
        ScoreValue::Scalar(micro_prf.precision()),
    );
    out.insert(
        String::from("nel_micro_r"),
        ScoreValue::Scalar(micro_prf.recall()),
    );
    out.insert(
        String::from("nel_micro_f"),
        ScoreValue::Scalar(micro_prf.fscore()),
    );
    out.insert(String::from("nel_macro_p"), ScoreValue::Scalar(macro_p));
    out.insert(String::from("nel_macro_r"), ScoreValue::Scalar(macro_r));
    out.insert(String::from("nel_macro_f"), ScoreValue::Scalar(macro_f));
    out.insert(
        String::from("nel_f_per_type"),
        ScoreValue::PerTypePrf(
            f_per_type
                .into_iter()
                .map(|(k, v)| (k, v.to_summary()))
                .collect(),
        ),
    );
    Ok(out)
}

/// Immutable, `Send + Sync` pipeline evaluation engine computing tokenization,
/// tagging, parsing, NER, span, textcat, and entity-linking metrics.
///
/// Corresponds to Python `spacy.scorer.Scorer`.
///
/// # Examples
///
/// ```rust
/// use spacy_ml::blank;
/// use spacy_training::{Example, Scorer};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// let ex = Example::new(nlp.make_doc("Hello world")?, nlp.make_doc("Hello world")?)?;
/// let scores = Scorer::new().score(&[ex])?;
/// assert_eq!(scores.get("token_acc").and_then(|v| v.as_f64()), Some(1.0));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Scorer {
    /// Dependency labels ignored during UAS/LAS evaluation (default `["p", "punct"]`).
    pub ignore_dep_labels: Vec<String>,
    /// Negative labels ignored as true negatives during entity linking evaluation (default `["NIL"]`).
    pub negative_link_labels: Vec<String>,
    /// Whether `Doc.cats` evaluation uses multi-label semantics by default.
    pub cats_multi_label: bool,
    /// Optional positive label for binary exclusive textcat evaluation.
    pub cats_positive_label: Option<String>,
    /// Optional threshold override for multi-label textcat evaluation.
    pub cats_threshold: Option<f64>,
    /// Optional `Doc.spans` group keys to score (each scored as `spans_{key}`).
    pub spans_keys: Vec<String>,
}

impl Default for Scorer {
    fn default() -> Self {
        Self::new()
    }
}

impl Scorer {
    /// Create a [`Scorer`] with upstream spaCy defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ignore_dep_labels: vec![String::from("p"), String::from("punct")],
            negative_link_labels: vec![String::from("NIL")],
            cats_multi_label: true,
            cats_positive_label: None,
            cats_threshold: None,
            spans_keys: Vec::new(),
        }
    }

    /// Evaluate `examples` across tokenization, token attributes, morphology, sentences,
    /// dependencies, named entities, and (when present) categories, spans, and entity links.
    pub fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let mut scores = score_tokenization(examples);
        scores.extend(score_token_attr(examples, AttrId::Tag, "tag")?);
        scores.extend(score_token_attr(examples, AttrId::Pos, "pos")?);
        scores.extend(score_token_attr(examples, AttrId::Morph, "morph")?);
        scores.extend(score_token_attr_per_feat(examples, AttrId::Morph, "morph")?);
        scores.extend(score_token_attr(examples, AttrId::Lemma, "lemma")?);
        scores.extend(score_sents(examples)?);

        let dep_ignore: Vec<&str> = self.ignore_dep_labels.iter().map(String::as_str).collect();
        scores.extend(score_deps(examples, "dep", &dep_ignore)?);
        scores.extend(get_ner_prf(examples)?);

        let has_cats = examples
            .iter()
            .any(|eg| !eg.reference.cats().is_empty() || !eg.predicted.cats().is_empty());
        if has_cats {
            scores.extend(score_cats(
                examples,
                "cats",
                &[],
                self.cats_multi_label,
                self.cats_positive_label.as_deref(),
                self.cats_threshold,
            )?);
        }

        let has_links = examples.iter().any(|eg| {
            eg.reference.ents().iter().any(|e| e.kb_id() != 0)
                || eg.predicted.ents().iter().any(|e| e.kb_id() != 0)
        });
        if has_links {
            let neg: Vec<&str> = self
                .negative_link_labels
                .iter()
                .map(String::as_str)
                .collect();
            scores.extend(score_links(examples, &neg)?);
        }

        for key in &self.spans_keys {
            let attr = format!("spans_{key}");
            scores.extend(score_spans(examples, &attr, Some(key), true, true)?);
        }

        Ok(scores)
    }
}

/// Compute the normalized weighted average score from `scores` and `[training.score_weights]`.
///
/// Considers only keys present in both `scores` (as finite [`ScoreValue::Scalar`]) and `weights`
/// (as finite `Some(w)`). Returns `sum(s * w) / weight_sum` when `weight_sum > 0.0`, or `0.0`
/// otherwise.
#[must_use]
pub fn combine_score_weights(scores: &ScoreMap, weights: &BTreeMap<String, Option<f64>>) -> f64 {
    let mut weighted_sum = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    for (key, opt_w) in weights {
        if let Some(w) = opt_w
            && w.is_finite()
            && let Some(ScoreValue::Scalar(s)) = scores.get(key)
            && s.is_finite()
        {
            weighted_sum += s * w;
            weight_sum += w;
        }
    }
    if weight_sum > 0.0 {
        weighted_sum / weight_sum
    } else {
        0.0
    }
}

/// Combine and normalize component default score-weight dictionaries matching
/// `spacy/util.py::combine_score_weights`.
#[must_use]
pub fn merge_score_weights(
    weights: &[BTreeMap<String, Option<f64>>],
    overrides: &BTreeMap<String, Option<f64>>,
) -> BTreeMap<String, Option<f64>> {
    let mut result: BTreeMap<String, Option<f64>> = BTreeMap::new();
    for map in weights {
        for (k, &v) in map {
            result.insert(k.clone(), v);
        }
    }
    for (k, &v) in overrides {
        result.insert(k.clone(), v);
    }
    let weight_sum: f64 = result
        .values()
        .filter_map(|opt| *opt)
        .filter(|v| v.is_finite())
        .sum();
    if weight_sum > 0.0 {
        for val in result.values_mut() {
            if let Some(v) = val
                && *v != 0.0
                && v.is_finite()
            {
                *v = ((*v / weight_sum) * 100.0).round() / 100.0;
            }
        }
    }
    result
}

/// Compute the raw weighted total score matching `spacy/training/loop.py::create_evaluation_callback`.
///
/// Rejects non-scalar entries referenced by a non-`None` weight with [`SpacyError::Domain`] (`E915`).
pub fn weighted_score_total(
    scores: &ScoreMap,
    weights: &BTreeMap<String, Option<f64>>,
) -> Result<f64> {
    let mut total = 0.0_f64;
    for (key, opt_w) in weights {
        let Some(w) = opt_w else {
            continue;
        };
        let Some(val) = scores.get(key) else {
            continue;
        };
        match val {
            ScoreValue::None => {}
            ScoreValue::Scalar(s) => {
                total += s * w;
            }
            other => {
                return Err(SpacyError::domain(
                    "E915",
                    format!(
                        "Can't use score '{key}' to calculate final weighted score. Expected scalar, got {other:?}."
                    ),
                ));
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn scorer_types_are_send_and_sync() {
        assert_send_sync::<PrfSummary>();
        assert_send_sync::<PRFScore>();
        assert_send_sync::<ROCAUCScore>();
        assert_send_sync::<ScoreValue>();
        assert_send_sync::<ScoreMap>();
        assert_send_sync::<Scorer>();
    }

    #[test]
    fn prf_roc_auc_and_score_weights_edge_cases() {
        let empty = PRFScore::new();
        assert_eq!(empty.precision(), 0.0);
        assert_eq!(empty.recall(), 0.0);
        assert_eq!(empty.fscore(), 0.0);

        let mut roc = ROCAUCScore::new();
        roc.score_set(0.9, 1.0);
        roc.score_set(0.4, 1.0);
        assert!(!roc.is_binary());
        assert_eq!(roc.score(), None);
        assert_eq!(roc.score_strict().unwrap_err().code(), Some("E165"));

        // Ties + perfect separation.
        let mut roc2 = ROCAUCScore::new();
        for &(c, g) in &[(0.1, 0.0), (0.4, 0.0), (0.35, 1.0), (0.8, 1.0)] {
            roc2.score_set(c, g);
        }
        assert!((roc2.score().unwrap() - 0.75).abs() < 1e-12);

        let mut scores = ScoreMap::new();
        scores.insert(String::from("ents_f"), ScoreValue::Scalar(0.8));
        scores.insert(String::from("tag_acc"), ScoreValue::None);
        scores.insert(
            String::from("ents_per_type"),
            ScoreValue::PerTypePrf(BTreeMap::new()),
        );
        let mut weights = BTreeMap::new();
        weights.insert(String::from("ents_f"), Some(0.5));
        weights.insert(String::from("tag_acc"), Some(0.5));
        assert!((combine_score_weights(&scores, &weights) - 0.8).abs() < 1e-12);
        assert!((weighted_score_total(&scores, &weights).unwrap() - 0.4).abs() < 1e-12);

        let mut bad_weights = BTreeMap::new();
        bad_weights.insert(String::from("ents_per_type"), Some(1.0));
        assert_eq!(
            weighted_score_total(&scores, &bad_weights)
                .unwrap_err()
                .code(),
            Some("E915")
        );

        let merged = merge_score_weights(
            &[
                BTreeMap::from([
                    (String::from("a"), Some(0.5)),
                    (String::from("b"), Some(0.5)),
                ]),
                BTreeMap::from([(String::from("c"), Some(1.0)), (String::from("d"), None)]),
            ],
            &BTreeMap::new(),
        );
        assert_eq!(merged.get("a"), Some(&Some(0.25)));
        assert_eq!(merged.get("c"), Some(&Some(0.5)));
        assert_eq!(merged.get("d"), Some(&None));
    }
}
