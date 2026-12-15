//! Shared constants and pure safe Rust utility functions for coreference resolution
//! and span reconstruction (`DQ-274`, `DQ-275`, `DQ-277`, `DQ-278`).

use std::collections::{BTreeMap, BTreeSet};

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Ints2d};

// DD:DQ-275 — Provide deterministic cluster extraction, prefix validation, connected-component decoding, and gold score matrix construction.

/// Cluster representation as a list of mention clusters, each a list of `(start, end)` token or character bounds.
pub type MentionClusters = Vec<Vec<(usize, usize)>>;

/// Default `doc.spans` prefix for resolved coreference clusters (`"coref_clusters"`).
pub const DEFAULT_CLUSTER_PREFIX: &str = "coref_clusters";

/// Default `doc.spans` prefix for intermediate head-token clusters (`"coref_head_clusters"`).
pub const DEFAULT_CLUSTER_HEAD_PREFIX: &str = "coref_head_clusters";

/// Check whether `key` strictly matches `{prefix}_{non_negative_int}`.
///
/// For prefix `"coref_clusters"`, `"coref_clusters_1"` matches, whereas
/// `"coref_clusters_foo"`, `"coref_clusters_foo_1"`, `"coref_clusters1"`, and
/// `"coref_clusters_-1"` do not match.
#[must_use]
pub fn matches_coref_prefix(prefix: &str, key: &str) -> bool {
    if prefix.is_empty() {
        return false;
    }
    let Some(rest) = key.strip_prefix(prefix) else {
        return false;
    };
    let Some(suffix) = rest.strip_prefix('_') else {
        return false;
    };
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    suffix.parse::<usize>().is_ok()
}

/// Return the 0-based sentence ID for every token in `doc`, matching upstream `get_sentence_ids`.
///
/// Mirrors `spacy_experimental.coref.coref_util.get_sentence_ids`: each token with
/// `is_sent_start() == Some(true)` increments the sentence counter (starting from `-1`).
/// When `doc` has no sentence boundaries set, all tokens receive `-1` (one shared group).
#[must_use]
pub fn get_sentence_ids(doc: &Doc) -> Vec<i32> {
    let mut out = Vec::with_capacity(doc.len());
    let mut sent_id: i32 = -1;
    for tok in doc.iter() {
        if tok.is_sent_start() == Some(true) {
            sent_id += 1;
        }
        out.push(sent_id);
    }
    out
}

/// Decode the predicted antecedent token index for every token from `(antecedent_idx, antecedent_scores)`.
///
/// `antecedent_scores` has shape `[n_mentions, k + 1]` where column `0` is the null-antecedent
/// dummy score and columns `1..=k` correspond to `antecedent_idx[i, 0..k]`.
/// Returns `-1` when the dummy column wins (no antecedent) or the corresponding candidate index.
pub fn get_predicted_antecedents(
    antecedent_idx: &Ints2d,
    antecedent_scores: &Floats2d,
) -> Result<Vec<i32>> {
    let n = antecedent_idx.nrows();
    let k = antecedent_idx.ncols();
    if antecedent_scores.nrows() != n || antecedent_scores.ncols() != k + 1 {
        return Err(SpacyError::Tensor(format!(
            "get_predicted_antecedents shape mismatch: idx ({n}, {k}) vs scores ({}, {})",
            antecedent_scores.nrows(),
            antecedent_scores.ncols()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let idx_slice = antecedent_idx.as_slice()?;
    let score_slice = antecedent_scores.as_slice()?;
    let score_cols = k + 1;
    let mut out = vec![-1_i32; n];
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        let row = &score_slice[i * score_cols..(i + 1) * score_cols];
        let mut best_col = 0usize;
        let mut best_val = row[0];
        for (c, &val) in row.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_col = c;
            }
        }
        if best_col > 0 {
            *slot = idx_slice[i * k + (best_col - 1)];
        }
    }
    Ok(out)
}

/// Convert predicted antecedent indices and scores into deterministic non-singleton mention clusters.
///
/// Mirrors upstream `get_predicted_clusters`: tokens with no predicted antecedent (`-1`) and no
/// downstream coreferent mention are omitted (singletons are not emitted).
pub fn get_predicted_clusters(
    span_starts: &[usize],
    span_ends: &[usize],
    antecedent_idx: &Ints2d,
    antecedent_scores: &Floats2d,
) -> Result<MentionClusters> {
    let n = span_starts.len();
    if span_ends.len() != n {
        return Err(SpacyError::InvalidInput(format!(
            "get_predicted_clusters span_starts ({n}) != span_ends ({})",
            span_ends.len()
        )));
    }
    let predicted_antecedents = get_predicted_antecedents(antecedent_idx, antecedent_scores)?;
    if predicted_antecedents.len() != n {
        return Err(SpacyError::Tensor(format!(
            "get_predicted_clusters length mismatch: spans ({n}) vs antecedents ({})",
            predicted_antecedents.len()
        )));
    }

    let mut mention_to_cluster_id: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut predicted_clusters: MentionClusters = Vec::new();

    for (i, &predicted_idx) in predicted_antecedents.iter().enumerate() {
        if predicted_idx < 0 {
            continue;
        }
        let ant_i = predicted_idx as usize;
        if ant_i >= i || ant_i >= n {
            return Err(SpacyError::Tensor(format!(
                "invalid predicted antecedent index {ant_i} for mention index {i}"
            )));
        }
        let antecedent = (span_starts[ant_i], span_ends[ant_i]);
        let cluster_id = match mention_to_cluster_id.get(&antecedent).copied() {
            Some(cid) => cid,
            None => {
                let cid = predicted_clusters.len();
                predicted_clusters.push(vec![antecedent]);
                mention_to_cluster_id.insert(antecedent, cid);
                cid
            }
        };
        let mention = (span_starts[i], span_ends[i]);
        predicted_clusters[cluster_id].push(mention);
        mention_to_cluster_id.insert(mention, cluster_id);
    }

    Ok(predicted_clusters)
}

/// Create single-token `[i, i + 1)` span index pairs for a document of length `doc_len`.
#[must_use]
pub fn create_head_span_idxs(doc_len: usize) -> Vec<(usize, usize)> {
    (0..doc_len).map(|i| (i, i + 1)).collect()
}

/// Extract character-offset mention clusters from `doc.spans`, sorted deterministically by span key.
///
/// Mirrors upstream `get_clusters_from_doc`:
/// - When `prefix` is `Some(p)`, only keys satisfying [`matches_coref_prefix`] are included.
/// - When `use_heads` is `true`, each mention is reduced to its syntactic `span.root()` character bounds.
/// - Duplicate character spans within a single cluster are deduplicated in deterministic order.
pub fn get_clusters_from_doc(
    doc: &Doc,
    use_heads: bool,
    prefix: Option<&str>,
) -> Result<MentionClusters> {
    let mut out: MentionClusters = Vec::new();
    for (key, group) in doc.spans() {
        if let Some(p) = prefix
            && !matches_coref_prefix(p, key)
        {
            continue;
        }
        let spans = group.iter_on(doc)?;
        let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut cluster: Vec<(usize, usize)> = Vec::new();
        for span in spans {
            if span.is_empty() {
                continue;
            }
            let char_span = if use_heads {
                let head = span.root()?;
                (head.idx(), head.idx() + head.text().len())
            } else {
                (span.start_char(), span.end_char())
            };
            if seen.insert(char_span) {
                cluster.push(char_span);
            }
        }
        out.push(cluster);
    }
    Ok(out)
}

/// Extract token-index mention clusters `(start, end)` from `doc.spans` matching `prefix`.
///
/// Mirrors upstream `coref_scorer.doc2clusters` in deterministic `BTreeMap` key order.
pub fn doc2clusters(doc: &Doc, prefix: &str) -> Result<MentionClusters> {
    let mut out: MentionClusters = Vec::new();
    for (key, group) in doc.spans() {
        if !matches_coref_prefix(prefix, key) {
            continue;
        }
        let mut cluster = Vec::with_capacity(group.len());
        for rec in group.records() {
            cluster.push((rec.start, rec.end));
        }
        out.push(cluster);
    }
    Ok(out)
}

/// Build the `[n, n]` binary gold antecedent matrix (excluding the dummy column) for `ments`
/// given token-level `clusters`.
///
/// `out[i, j] == 1.0` iff `j < i` and `ments[i]` and `ments[j]` share the same gold cluster ID.
pub fn create_gold_scores(
    ments: &[(usize, usize)],
    clusters: &MentionClusters,
) -> Result<Floats2d> {
    let mut ment2cid: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (cid, cluster) in clusters.iter().enumerate() {
        for &ment in cluster {
            ment2cid.insert(ment, cid);
        }
    }

    let n = ments.len();
    let mut data = vec![0.0_f32; n * n];
    for (i, &ment) in ments.iter().enumerate() {
        let Some(&cid) = ment2cid.get(&ment) else {
            continue;
        };
        for (j, &ante) in ments.iter().enumerate().take(i) {
            if ment2cid.get(&ante) == Some(&cid) {
                data[i * n + j] = 1.0_f32;
            }
        }
    }
    Floats2d::from_vec(n, n, data)
}

#[cfg(test)]
mod tests {
    use spacy_language::pipeline::Pipe;
    use spacy_ml::blank;
    use spacy_rules::pipeline::Sentencizer;

    use super::*;

    #[test]
    fn matches_coref_prefix_enforces_underscore_and_non_negative_integer() {
        assert!(matches_coref_prefix("coref_clusters", "coref_clusters_0"));
        assert!(matches_coref_prefix("coref_clusters", "coref_clusters_1"));
        assert!(matches_coref_prefix("coref_clusters", "coref_clusters_42"));
        assert!(!matches_coref_prefix("coref_clusters", "coref_clusters"));
        assert!(!matches_coref_prefix("coref_clusters", "coref_clusters_"));
        assert!(!matches_coref_prefix("coref_clusters", "coref_clusters1"));
        assert!(!matches_coref_prefix("coref_clusters", "coref_clustersX1"));
        assert!(!matches_coref_prefix("coref_clusters", "coref_clusters_-1"));
        assert!(!matches_coref_prefix(
            "coref_clusters",
            "coref_clusters_abc"
        ));
        assert!(!matches_coref_prefix(
            "coref_clusters",
            "coref_clusters_abc_1"
        ));
        assert!(!matches_coref_prefix("", "_1"));
    }

    #[test]
    fn sentence_ids_match_upstream_test_sentence_map() {
        let nlp = blank("en").unwrap();
        let sentencizer = Sentencizer::new("sentencizer");
        let mut doc = nlp.make_doc("I like text. This is text.").unwrap();
        sentencizer.call(&mut doc).unwrap();
        assert_eq!(get_sentence_ids(&doc), vec![0, 0, 0, 0, 1, 1, 1, 1]);

        let unsent = nlp.make_doc("I like text.").unwrap();
        assert_eq!(get_sentence_ids(&unsent), vec![0, 0, 0, 0]);
    }

    #[test]
    fn predicted_antecedents_and_clusters_omit_singletons() {
        let ant_idx = Ints2d::from_vec(3, 2, vec![0, 1, 0, 1, 0, 1]).unwrap();
        let neg_inf = f32::NEG_INFINITY;
        // Token 0: dummy wins -> -1
        // Token 1: dummy wins -> -1
        // Token 2: col 1 (ant_idx[2, 0] == 0) wins -> 0
        let ant_scores = Floats2d::from_vec(
            3,
            3,
            vec![
                1e-7, neg_inf, neg_inf, //
                1e-7, -0.5, neg_inf, //
                1e-7, 1.5, -0.2,
            ],
        )
        .unwrap();
        let preds = get_predicted_antecedents(&ant_idx, &ant_scores).unwrap();
        assert_eq!(preds, vec![-1, -1, 0]);

        let starts = vec![0, 1, 2];
        let ends = vec![1, 2, 3];
        let clusters = get_predicted_clusters(&starts, &ends, &ant_idx, &ant_scores).unwrap();
        assert_eq!(clusters, vec![vec![(0, 1), (2, 3)]]);
    }

    #[test]
    fn create_gold_scores_sets_strict_lower_triangle() {
        let ments = create_head_span_idxs(4);
        let clusters = vec![vec![(0, 1), (2, 3), (3, 4)]];
        let gold = create_gold_scores(&ments, &clusters).unwrap();
        let s = gold.as_slice().unwrap();
        assert_eq!(
            s,
            &[
                0.0, 0.0, 0.0, 0.0, // 0
                0.0, 0.0, 0.0, 0.0, // 1
                1.0, 0.0, 0.0, 0.0, // 2 -> 0
                1.0, 0.0, 1.0, 0.0, // 3 -> 0, 2
            ]
        );
    }
}
