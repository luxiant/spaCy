//! Pure safe Rust coreference (LEA) and span-resolver scorers (`DQ-276`, `DQ-277`).
//!
//! The LEA (Link-based Entity Aware, Moosavi & Strube 2016) metric implementation is adapted from
//! `coval` (MIT License, Copyright 2018 Nafise Sadat Moosavi) via `explosion/spacy-experimental`.

use std::collections::BTreeMap;

use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::registry::ScorerFn;
use spacy_training::scorer::{ScoreMap, ScoreValue};

use crate::coref::util::{
    DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX, MentionClusters, doc2clusters,
    matches_coref_prefix,
};

// DD:DQ-276 — Implement pure safe Rust LEA coref_scorer.v1 reusing ScorerFn and ScoreMap with NaN-free empty-cluster guards.
// DD:DQ-277 — Implement span_resolver_scorer.v1 returning span_{output_prefix}_accuracy with safe missing-key handling.

/// Build a deterministic map from each mention in `in_clusters` to its cluster index in `out_clusters`.
fn get_markable_assignments(
    in_clusters: &MentionClusters,
    out_clusters: &MentionClusters,
) -> BTreeMap<(usize, usize), usize> {
    let mut out_dic: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (cluster_id, cluster) in out_clusters.iter().enumerate() {
        for &m in cluster {
            out_dic.insert(m, cluster_id);
        }
    }

    let mut assignments: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for cluster in in_clusters {
        for &im in cluster {
            if let Some(&cid) = out_dic.get(&im) {
                assignments.insert(im, cid);
            }
        }
    }
    assignments
}

/// Compute LEA numerator and denominator for `input_clusters` against `output_clusters`.
///
/// Empty clusters (`c.is_empty()`) are skipped safely to prevent `0 / 0` division.
#[must_use]
pub fn lea(
    input_clusters: &MentionClusters,
    output_clusters: &MentionClusters,
    mention_to_other: &BTreeMap<(usize, usize), usize>,
) -> (f64, f64) {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for c in input_clusters {
        let len = c.len();
        if len == 0 {
            continue;
        }
        let (common_links, all_links) = if len == 1 {
            let matched = match mention_to_other.get(&c[0]) {
                Some(&other_cid) if output_clusters[other_cid].len() == 1 => 1.0_f64,
                _ => 0.0_f64,
            };
            (matched, 1.0_f64)
        } else {
            let mut common = 0.0_f64;
            let total = (len * (len - 1)) as f64 / 2.0_f64;
            for (i, &m) in c.iter().enumerate() {
                let Some(&cid_m) = mention_to_other.get(&m) else {
                    continue;
                };
                for &m2 in &c[i + 1..] {
                    if mention_to_other.get(&m2) == Some(&cid_m) {
                        common += 1.0_f64;
                    }
                }
            }
            (common, total)
        };

        num += (len as f64) * common_links / all_links;
        den += len as f64;
    }

    (num, den)
}

/// Accumulator for LEA precision, recall, and F1 across a batch of documents.
#[derive(Debug, Clone, Default)]
pub struct ClusterEvaluator {
    p_num: f64,
    p_den: f64,
    r_num: f64,
    r_den: f64,
}

impl ClusterEvaluator {
    /// Create a zeroed [`ClusterEvaluator`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            p_num: 0.0,
            p_den: 0.0,
            r_num: 0.0,
            r_den: 0.0,
        }
    }

    /// Update micro-averaged LEA precision and recall numerators/denominators for one document.
    pub fn update(
        &mut self,
        predicted_clusters: &MentionClusters,
        gold_clusters: &MentionClusters,
    ) {
        let p2g = get_markable_assignments(predicted_clusters, gold_clusters);
        let g2p = get_markable_assignments(gold_clusters, predicted_clusters);
        let (pn, pd) = lea(predicted_clusters, gold_clusters, &p2g);
        let (rn, rd) = lea(gold_clusters, predicted_clusters, &g2p);
        self.p_num += pn;
        self.p_den += pd;
        self.r_num += rn;
        self.r_den += rd;
    }

    /// Compute LEA precision (`0.0` when denominator is zero).
    #[must_use]
    pub fn precision(&self) -> f64 {
        if self.p_den == 0.0 || self.p_num == 0.0 {
            0.0
        } else {
            self.p_num / self.p_den
        }
    }

    /// Compute LEA recall (`0.0` when denominator is zero).
    #[must_use]
    pub fn recall(&self) -> f64 {
        if self.r_den == 0.0 || self.r_num == 0.0 {
            0.0
        } else {
            self.r_num / self.r_den
        }
    }

    /// Compute LEA F1 (`0.0` when precision + recall is zero).
    #[must_use]
    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }
}

/// Score a batch of coreference [`Example`]s using LEA (`spacy-experimental.coref_scorer.v1`).
///
/// Returns `coref_f`, `coref_p`, and `coref_r` in a neutral [`ScoreMap`].
pub fn score_coref_clusters(examples: &[Example], span_cluster_prefix: &str) -> Result<ScoreMap> {
    let mut evaluator = ClusterEvaluator::new();
    for ex in examples {
        let p_clusters = doc2clusters(&ex.predicted, span_cluster_prefix)?;
        let g_clusters = doc2clusters(&ex.reference, span_cluster_prefix)?;
        evaluator.update(&p_clusters, &g_clusters);
    }
    let mut scores = ScoreMap::new();
    scores.insert(String::from("coref_f"), ScoreValue::Scalar(evaluator.f1()));
    scores.insert(
        String::from("coref_p"),
        ScoreValue::Scalar(evaluator.precision()),
    );
    scores.insert(
        String::from("coref_r"),
        ScoreValue::Scalar(evaluator.recall()),
    );
    Ok(scores)
}

/// Build a [`ScorerFn`] for `spacy-experimental.coref_scorer.v1`.
#[must_use]
pub fn make_coref_scorer(span_cluster_prefix: impl Into<String>) -> ScorerFn {
    let prefix = span_cluster_prefix.into();
    ScorerFn::new(move |examples| score_coref_clusters(examples, &prefix))
}

/// Build a [`ScorerFn`] for `spacy-experimental.coref_scorer.v1` using [`DEFAULT_CLUSTER_PREFIX`].
#[must_use]
pub fn make_default_coref_scorer() -> ScorerFn {
    make_coref_scorer(DEFAULT_CLUSTER_PREFIX)
}

/// Score span reconstruction accuracy from gold heads (`spacy-experimental.span_resolver_scorer.v1`).
///
/// Returns `{ "span_{output_prefix}_accuracy": mean_accuracy }`.
/// Missing prediction keys or shorter predicted cluster groups count the missing gold mentions
/// as incorrect (`0`) instead of panicking; when there are no gold mentions across all examples,
/// returns `0.0`.
pub fn score_span_predictions(examples: &[Example], output_prefix: &str) -> Result<ScoreMap> {
    let mut doc_accuracies: Vec<f64> = Vec::new();
    for eg in examples {
        let mut total_mentions = 0usize;
        let mut correct_mentions = 0usize;

        for (key, gold_sg) in eg.reference.spans() {
            if gold_sg.is_empty() || !matches_coref_prefix(output_prefix, key) {
                continue;
            }
            let pred_records = eg.predicted.span_group(key).map(|sg| sg.records());
            for (idx, gold_rec) in gold_sg.records().iter().enumerate() {
                total_mentions += 1;
                if let Some(preds) = pred_records
                    && let Some(pred_rec) = preds.get(idx)
                    && pred_rec.start == gold_rec.start
                    && pred_rec.end == gold_rec.end
                {
                    correct_mentions += 1;
                }
            }
        }

        if total_mentions > 0 {
            doc_accuracies.push(correct_mentions as f64 / total_mentions as f64);
        }
    }

    let final_score = if doc_accuracies.is_empty() {
        0.0
    } else {
        doc_accuracies.iter().sum::<f64>() / doc_accuracies.len() as f64
    };
    let mut scores = ScoreMap::new();
    scores.insert(
        format!("span_{output_prefix}_accuracy"),
        ScoreValue::Scalar(final_score),
    );
    Ok(scores)
}

/// Build a [`ScorerFn`] for `spacy-experimental.span_resolver_scorer.v1`.
#[must_use]
pub fn make_span_resolver_scorer(
    _input_prefix: impl Into<String>,
    output_prefix: impl Into<String>,
) -> ScorerFn {
    let out = output_prefix.into();
    ScorerFn::new(move |examples| score_span_predictions(examples, &out))
}

/// Build a [`ScorerFn`] for `spacy-experimental.span_resolver_scorer.v1` using default prefixes.
#[must_use]
pub fn make_default_span_resolver_scorer() -> ScorerFn {
    make_span_resolver_scorer(DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX)
}

#[cfg(test)]
mod tests {
    use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
    use spacy_ml::blank;

    use super::*;

    #[test]
    fn lea_handles_perfect_partial_and_empty_clusters_without_nan() {
        let gold = vec![vec![(0, 1), (3, 4)], vec![(5, 6), (8, 9)]];
        let mut eval = ClusterEvaluator::new();
        eval.update(&gold, &gold);
        assert!((eval.precision() - 1.0).abs() < 1e-12);
        assert!((eval.recall() - 1.0).abs() < 1e-12);
        assert!((eval.f1() - 1.0).abs() < 1e-12);

        // Empty clusters inside inputs must not cause NaN or division by zero.
        let empty_nested: MentionClusters = vec![vec![]];
        let mut empty_eval = ClusterEvaluator::new();
        empty_eval.update(&empty_nested, &empty_nested);
        assert_eq!(empty_eval.precision(), 0.0);
        assert_eq!(empty_eval.recall(), 0.0);
        assert_eq!(empty_eval.f1(), 0.0);
        assert!(!empty_eval.f1().is_nan());

        // Singletons match only against singletons.
        let single_a = vec![vec![(0, 1)]];
        let single_b = vec![vec![(0, 1), (2, 3)]];
        let mut s_eval = ClusterEvaluator::new();
        s_eval.update(&single_a, &single_b);
        assert_eq!(s_eval.precision(), 0.0);
    }

    #[test]
    fn span_resolver_scorer_handles_exact_partial_and_missing_keys() {
        let nlp = blank("en").unwrap();
        let mut ref_doc = nlp
            .make_doc("John Smith picked up the red ball and he threw it")
            .unwrap();
        let mut pred_doc = ref_doc.clone();

        let mut g1 = SpanGroup::new("coref_clusters_1");
        g1.push(SpanRecord::new(0, 2));
        g1.push(SpanRecord::new(8, 9));
        ref_doc.set_span_group("coref_clusters_1", g1).unwrap();

        let mut g2 = SpanGroup::new("coref_clusters_2");
        g2.push(SpanRecord::new(5, 7));
        g2.push(SpanRecord::new(10, 11));
        ref_doc.set_span_group("coref_clusters_2", g2).unwrap();

        // Only cluster 1 present on pred, with 1 of 2 spans exact -> 1/4 = 0.25.
        let mut p1 = SpanGroup::new("coref_clusters_1");
        p1.push(SpanRecord::new(0, 2));
        p1.push(SpanRecord::new(7, 9));
        pred_doc.set_span_group("coref_clusters_1", p1).unwrap();

        let eg = Example::new(pred_doc, ref_doc).unwrap();
        let scores = score_span_predictions(&[eg], DEFAULT_CLUSTER_PREFIX).unwrap();
        assert_eq!(
            scores.get("span_coref_clusters_accuracy"),
            Some(&ScoreValue::Scalar(0.25))
        );

        // Empty examples -> 0.0
        let empty = score_span_predictions(&[], DEFAULT_CLUSTER_PREFIX).unwrap();
        assert_eq!(
            empty.get("span_coref_clusters_accuracy"),
            Some(&ScoreValue::Scalar(0.0))
        );
    }
}
