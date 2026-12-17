//! Pure safe Rust bidirectional token-to-token and subword alignment engine
//! for `spacy-resf`.
//!
//! Implements both strict spaCy `align.pyx` alignment ([`get_alignments_strict`],
//! returning `E949` when non-whitespace lowercased text differs) and general
//! character-level LCS diff alignment ([`get_alignments`]) matching upstream
//! `spacy-alignments` (`tokenizations`) without external dependencies.
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_alignments::{Alignment, get_alignments};
//!
//! let a = ["New", "York", "City"];
//! let b = ["New York", "City"];
//! let (a2b, b2a) = get_alignments(&a, &b);
//! assert_eq!(a2b, vec![vec![0], vec![0], vec![1]]);
//! assert_eq!(b2a, vec![vec![0, 1], vec![2]]);
//!
//! let align = Alignment::from_strings(&a, &b);
//! assert_eq!(align.x2y_at(0), &[0]);
//! assert_eq!(align.y2x_at(0), &[0, 1]);
//! ```

#![deny(unsafe_code)]

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Array2d, Ints1d, Ragged};

// DD:DQ-177 — Implement pure safe Rust bidirectional get_alignments and Ragged<i32>-backed Alignment without external crates.
// DD:DQ-234 — Isolate token alignment in lightweight crates/spacy-alignments depending only on spacy-tensor and spacy-infra.
// DD:DQ-235 — Preserve exact get_alignments, get_alignments_strict, Alignment, and E949 contracts for training and facade re-exports.

/// Maximum DP table cells (`n * m`) before switching to linear-space Hirschberg LCS.
const MAX_DENSE_DP_CELLS: usize = 262_144;

/// Bidirectional token index mapping pair `(a2b, b2a)`.
pub type AlignmentPair = (Vec<Vec<usize>>, Vec<Vec<usize>>);

/// Strictly align two token sequences whose non-whitespace lowercased texts match.
///
/// Mirrors `spacy/training/align.pyx::get_alignments`: folds case via Unicode lowercase,
/// ignores whitespace differences, applies the token-boundary fast path when original tokens
/// match, and returns [`SpacyError::Domain`] (`E949`) if non-whitespace characters differ.
pub fn get_alignments_strict(a: &[&str], b: &[&str]) -> Result<AlignmentPair> {
    let mut str_a: Vec<char> = Vec::new();
    let mut char_to_token_a: Vec<usize> = Vec::new();
    let mut tok_lower_len_a: Vec<usize> = Vec::with_capacity(a.len());
    for (i, tok) in a.iter().enumerate() {
        let start = str_a.len();
        for ch in tok.to_lowercase().chars() {
            str_a.push(ch);
            char_to_token_a.push(i);
        }
        tok_lower_len_a.push(str_a.len() - start);
    }

    let mut str_b: Vec<char> = Vec::new();
    let mut char_to_token_b: Vec<usize> = Vec::new();
    let mut tok_lower_len_b: Vec<usize> = Vec::with_capacity(b.len());
    for (j, tok) in b.iter().enumerate() {
        let start = str_b.len();
        for ch in tok.to_lowercase().chars() {
            str_b.push(ch);
            char_to_token_b.push(j);
        }
        tok_lower_len_b.push(str_b.len() - start);
    }

    // Verify that the two sequences only differ in whitespace and capitalization.
    let non_ws_equal = str_a
        .iter()
        .copied()
        .filter(|c| !c.is_whitespace())
        .eq(str_b.iter().copied().filter(|c| !c.is_whitespace()));
    if !non_ws_equal {
        return Err(alignment_mismatch_error(a, b));
    }

    let mut a2b: Vec<Vec<usize>> = vec![Vec::new(); a.len()];
    let mut b2a: Vec<Vec<usize>> = vec![Vec::new(); b.len()];

    let mut char_idx_a = 0usize;
    let mut char_idx_b = 0usize;
    let len_str_a = str_a.len();
    let len_str_b = str_b.len();

    while char_idx_a < len_str_a && char_idx_b < len_str_b {
        let token_idx_a = char_to_token_a[char_idx_a];
        let token_idx_b = char_to_token_b[char_idx_b];

        let at_start_a = char_idx_a == 0 || char_to_token_a[char_idx_a - 1] < token_idx_a;
        let at_start_b = char_idx_b == 0 || char_to_token_b[char_idx_b - 1] < token_idx_b;

        if a[token_idx_a] == b[token_idx_b] && at_start_a && at_start_b {
            a2b[token_idx_a].push(token_idx_b);
            b2a[token_idx_b].push(token_idx_a);
            char_idx_a += tok_lower_len_a[token_idx_a];
            char_idx_b += tok_lower_len_b[token_idx_b];
        } else if str_a[char_idx_a] == str_b[char_idx_b] {
            a2b[token_idx_a].push(token_idx_b);
            b2a[token_idx_b].push(token_idx_a);
            char_idx_a += 1;
            char_idx_b += 1;
        } else if str_a[char_idx_a].is_whitespace() {
            char_idx_a += 1;
        } else if str_b[char_idx_b].is_whitespace() {
            char_idx_b += 1;
        } else {
            return Err(alignment_mismatch_error(a, b));
        }
    }

    for list in &mut a2b {
        list.sort_unstable();
        list.dedup();
    }
    for list in &mut b2a {
        list.sort_unstable();
        list.dedup();
    }

    Ok((a2b, b2a))
}

/// Compute bidirectional character-based token alignments between `a` and `b`.
///
/// When `a` and `b` have identical non-whitespace lowercased text, this uses the exact
/// `spacy/training/align.pyx` two-pointer algorithm. When characters differ, it falls back
/// to a deterministic pure safe Rust character-level LCS alignment so arbitrary tokenizations
/// are aligned without panicking or failing.
#[must_use]
pub fn get_alignments(a: &[&str], b: &[&str]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    if let Ok(strict) = get_alignments_strict(a, b) {
        return strict;
    }

    let mut chars_a: Vec<char> = Vec::new();
    let mut tok_a: Vec<usize> = Vec::new();
    for (i, tok) in a.iter().enumerate() {
        for ch in tok.to_lowercase().chars() {
            chars_a.push(ch);
            tok_a.push(i);
        }
    }

    let mut chars_b: Vec<char> = Vec::new();
    let mut tok_b: Vec<usize> = Vec::new();
    for (j, tok) in b.iter().enumerate() {
        for ch in tok.to_lowercase().chars() {
            chars_b.push(ch);
            tok_b.push(j);
        }
    }

    let mut a2b: Vec<Vec<usize>> = vec![Vec::new(); a.len()];
    let mut b2a: Vec<Vec<usize>> = vec![Vec::new(); b.len()];

    let pairs = lcs_char_pairs(&chars_a, &chars_b);
    for (ca, cb) in pairs {
        let ta = tok_a[ca];
        let tb = tok_b[cb];
        a2b[ta].push(tb);
        b2a[tb].push(ta);
    }

    for list in &mut a2b {
        list.sort_unstable();
        list.dedup();
    }
    for list in &mut b2a {
        list.sort_unstable();
        list.dedup();
    }

    (a2b, b2a)
}

fn alignment_mismatch_error(a: &[&str], b: &[&str]) -> SpacyError {
    let preview_a: Vec<&str> = a.iter().copied().take(10).collect();
    let preview_b: Vec<&str> = b.iter().copied().take(10).collect();
    SpacyError::domain(
        "E949",
        format!(
            "Unable to align tokens for the predicted and reference docs. Non-whitespace texts differ: x={preview_a:?}, y={preview_b:?}"
        ),
    )
}

/// Compute matched `(idx_a, idx_b)` character index pairs along a longest common subsequence.
fn lcs_char_pairs(a: &[char], b: &[char]) -> Vec<(usize, usize)> {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }
    if n.saturating_mul(m) <= MAX_DENSE_DP_CELLS {
        lcs_dense(a, b)
    } else {
        let mut out = Vec::new();
        hirschberg(a, b, 0, 0, &mut out);
        out
    }
}

fn lcs_dense(a: &[char], b: &[char]) -> Vec<(usize, usize)> {
    let n = a.len();
    let m = b.len();
    let cols = m + 1;
    let mut dp = vec![0u32; (n + 1) * cols];

    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * cols + j] = if a[i] == b[j] {
                dp[(i + 1) * cols + (j + 1)] + 1
            } else {
                dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
            };
        }
    }

    let mut pairs = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n && j < m {
        if a[i] == b[j] {
            pairs.push((i, j));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

fn lcs_last_row(a: &[char], b: &[char]) -> Vec<u32> {
    let m = b.len();
    let mut prev = vec![0u32; m + 1];
    let mut curr = vec![0u32; m + 1];
    for &ca in a {
        curr[0] = 0;
        for (j, &cb) in b.iter().enumerate() {
            curr[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev
}

fn lcs_last_row_rev(a: &[char], b: &[char]) -> Vec<u32> {
    let m = b.len();
    let mut prev = vec![0u32; m + 1];
    let mut curr = vec![0u32; m + 1];
    for &ca in a.iter().rev() {
        curr[0] = 0;
        for (j, &cb) in b.iter().rev().enumerate() {
            curr[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev
}

fn hirschberg(a: &[char], b: &[char], off_a: usize, off_b: usize, out: &mut Vec<(usize, usize)>) {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return;
    }
    if n == 1 {
        if let Some(pos) = b.iter().position(|&c| c == a[0]) {
            out.push((off_a, off_b + pos));
        }
        return;
    }
    if m == 1 {
        if let Some(pos) = a.iter().position(|&c| c == b[0]) {
            out.push((off_a + pos, off_b));
        }
        return;
    }

    let mid = n / 2;
    let left_scores = lcs_last_row(&a[..mid], b);
    let right_scores = lcs_last_row_rev(&a[mid..], b);

    let mut best_k = 0usize;
    let mut best_score = 0u32;
    for k in 0..=m {
        let score = left_scores[k] + right_scores[m - k];
        if score > best_score {
            best_score = score;
            best_k = k;
        }
    }

    hirschberg(&a[..mid], &b[..best_k], off_a, off_b, out);
    hirschberg(&a[mid..], &b[best_k..], off_a + mid, off_b + best_k, out);
}

/// Bidirectional token alignment backed by [`Ragged<i32>`].
///
/// Stores `x2y` (predicted-to-reference) and `y2x` (reference-to-predicted) token index
/// mappings contiguously with zero internal locks (`Send + Sync`).
#[derive(Debug, Clone, PartialEq)]
pub struct Alignment {
    /// Mapping from `x` token indices to sorted `y` token indices.
    pub x2y: Ragged<i32>,
    /// Mapping from `y` token indices to sorted `x` token indices.
    pub y2x: Ragged<i32>,
}

impl Alignment {
    /// Construct an [`Alignment`] from two token slices using [`get_alignments`].
    #[must_use]
    pub fn from_strings(x: &[&str], y: &[&str]) -> Self {
        let (x2y_vec, y2x_vec) = get_alignments(x, y);
        // INVARIANT: get_alignments produces valid sorted non-negative indices bounded by x.len()/y.len(),
        // and any in-memory token slice fits comfortably in i32.
        Self::from_raw_vecs(x2y_vec, y2x_vec).unwrap_or_else(|_| Self::empty())
    }

    /// Strictly construct an [`Alignment`] from two token slices, returning `E949` if
    /// non-whitespace lowercased texts differ.
    pub fn from_strings_strict(x: &[&str], y: &[&str]) -> Result<Self> {
        let (x2y_vec, y2x_vec) = get_alignments_strict(x, y)?;
        Self::from_raw_vecs(x2y_vec, y2x_vec)
    }

    /// Construct an [`Alignment`] from `x2y` index lists, deriving `y2x` automatically.
    ///
    /// Rejects duplicate targets within a single token row or indices overflowing `i32`.
    pub fn from_indices(x2y: Vec<Vec<usize>>) -> Result<Self> {
        let mut max_y: Option<usize> = None;
        let mut normalized_x2y: Vec<Vec<usize>> = Vec::with_capacity(x2y.len());

        for (i, mut row) in x2y.into_iter().enumerate() {
            let orig_len = row.len();
            row.sort_unstable();
            row.dedup();
            if row.len() != orig_len {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate target index in alignment x2y[{i}]"
                )));
            }
            if let Some(&last) = row.last() {
                max_y = Some(max_y.map_or(last, |m| m.max(last)));
            }
            normalized_x2y.push(row);
        }

        let len_y = match max_y {
            Some(m) => m.checked_add(1).ok_or_else(|| {
                SpacyError::InvalidInput(String::from("alignment y length overflows usize"))
            })?,
            None => 0,
        };

        let mut y2x: Vec<Vec<usize>> = vec![Vec::new(); len_y];
        for (i, row) in normalized_x2y.iter().enumerate() {
            for &j in row {
                y2x[j].push(i);
            }
        }

        Self::from_raw_vecs(normalized_x2y, y2x)
    }

    /// Construct an [`Alignment`] from explicit `(x2y, y2x)` index lists, validating bounds
    /// and strict bidirectional consistency (`j in x2y[i]` iff `i in y2x[j]`).
    pub fn from_both_indices(x2y: Vec<Vec<usize>>, y2x: Vec<Vec<usize>>) -> Result<Self> {
        let len_x = x2y.len();
        let len_y = y2x.len();

        let mut norm_x2y = Vec::with_capacity(len_x);
        for (i, mut row) in x2y.into_iter().enumerate() {
            let orig_len = row.len();
            row.sort_unstable();
            row.dedup();
            if row.len() != orig_len {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate target index in alignment x2y[{i}]"
                )));
            }
            for &j in &row {
                if j >= len_y {
                    return Err(SpacyError::InvalidInput(format!(
                        "alignment x2y[{i}] index {j} is out of bounds for len_y={len_y}"
                    )));
                }
            }
            norm_x2y.push(row);
        }

        let mut norm_y2x = Vec::with_capacity(len_y);
        for (j, mut row) in y2x.into_iter().enumerate() {
            let orig_len = row.len();
            row.sort_unstable();
            row.dedup();
            if row.len() != orig_len {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate target index in alignment y2x[{j}]"
                )));
            }
            for &i in &row {
                if i >= len_x {
                    return Err(SpacyError::InvalidInput(format!(
                        "alignment y2x[{j}] index {i} is out of bounds for len_x={len_x}"
                    )));
                }
            }
            norm_y2x.push(row);
        }

        let mut derived_y2x: Vec<Vec<usize>> = vec![Vec::new(); len_y];
        for (i, row) in norm_x2y.iter().enumerate() {
            for &j in row {
                derived_y2x[j].push(i);
            }
        }
        if derived_y2x != norm_y2x {
            return Err(SpacyError::InvalidInput(String::from(
                "inconsistent bidirectional alignment: x2y inverse does not match y2x",
            )));
        }

        Self::from_raw_vecs(norm_x2y, norm_y2x)
    }

    fn empty() -> Self {
        // INVARIANT: 0 * 1 == 0 elements; constructing an empty 0x1 Array2d<i32> cannot fail.
        let data_x = Array2d::from_vec(0, 1, Vec::new()).expect("0x1 empty Array2d cannot fail");
        let data_y = data_x.clone();
        let lengths_x = Ints1d::from_vec(Vec::new());
        let lengths_y = Ints1d::from_vec(Vec::new());
        Self {
            x2y: Ragged {
                data: data_x,
                lengths: lengths_x,
                data_shape: vec![1],
            },
            y2x: Ragged {
                data: data_y,
                lengths: lengths_y,
                data_shape: vec![1],
            },
        }
    }

    fn from_raw_vecs(x2y: Vec<Vec<usize>>, y2x: Vec<Vec<usize>>) -> Result<Self> {
        Ok(Self {
            x2y: build_ragged_indices(&x2y)?,
            y2x: build_ragged_indices(&y2x)?,
        })
    }

    /// Return the number of `x` tokens.
    #[must_use]
    pub const fn len_x(&self) -> usize {
        self.x2y.len()
    }

    /// Return the number of `y` tokens.
    #[must_use]
    pub const fn len_y(&self) -> usize {
        self.y2x.len()
    }

    /// Return the aligned `y` token indices for `x` token `i` (empty slice if out of bounds).
    #[must_use]
    pub fn x2y_at(&self, i: usize) -> &[i32] {
        ragged_slice_at(&self.x2y, i)
    }

    /// Return the aligned `x` token indices for `y` token `j` (empty slice if out of bounds).
    #[must_use]
    pub fn y2x_at(&self, j: usize) -> &[i32] {
        ragged_slice_at(&self.y2x, j)
    }

    /// Return the concatenated aligned `y` indices for the `x` range `[start, end)`.
    #[must_use]
    pub fn x2y_range(&self, start: usize, end: usize) -> &[i32] {
        ragged_slice_range(&self.x2y, start, end)
    }

    /// Return the concatenated aligned `x` indices for the `y` range `[start, end)`.
    #[must_use]
    pub fn y2x_range(&self, start: usize, end: usize) -> &[i32] {
        ragged_slice_range(&self.y2x, start, end)
    }
}

fn build_ragged_indices(rows: &[Vec<usize>]) -> Result<Ragged<i32>> {
    let mut lengths: Vec<i32> = Vec::with_capacity(rows.len());
    let mut total: usize = 0;
    for row in rows {
        let len_i32 = i32::try_from(row.len()).map_err(|_| {
            SpacyError::InvalidInput(format!("alignment row length {} overflows i32", row.len()))
        })?;
        lengths.push(len_i32);
        total = total.checked_add(row.len()).ok_or_else(|| {
            SpacyError::InvalidInput(String::from("alignment total length overflow"))
        })?;
    }

    let mut flat: Vec<i32> = Vec::with_capacity(total);
    for row in rows {
        for &idx in row {
            let idx_i32 = i32::try_from(idx).map_err(|_| {
                SpacyError::InvalidInput(format!("alignment index {idx} overflows i32"))
            })?;
            flat.push(idx_i32);
        }
    }

    let data = Array2d::from_vec(total, 1, flat)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

fn ragged_slice_at(ragged: &Ragged<i32>, idx: usize) -> &[i32] {
    ragged_slice_range(ragged, idx, idx.saturating_add(1))
}

fn ragged_slice_range(ragged: &Ragged<i32>, start: usize, end: usize) -> &[i32] {
    let Ok(lengths) = ragged.lengths.as_slice() else {
        return &[];
    };
    let Ok(data) = ragged.data.as_slice() else {
        return &[];
    };
    if start >= end || start >= lengths.len() {
        return &[];
    }
    let clamped_end = end.min(lengths.len());
    let mut offset = 0usize;
    for &l in &lengths[..start] {
        let Ok(u) = usize::try_from(l) else {
            return &[];
        };
        offset = offset.saturating_add(u);
    }
    let mut span_len = 0usize;
    for &l in &lengths[start..clamped_end] {
        let Ok(u) = usize::try_from(l) else {
            return &[];
        };
        span_len = span_len.saturating_add(u);
    }
    let slice_end = offset.saturating_add(span_len);
    if slice_end <= data.len() {
        &data[offset..slice_end]
    } else {
        &[]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn alignment_is_send_and_sync() {
        assert_send_sync::<Alignment>();
    }

    #[test]
    fn alignment_matches_spacy_golden_cases() {
        assert_eq!(
            get_alignments(&["a", "b", "c"], &["ab", "c"]),
            (vec![vec![0], vec![0], vec![1]], vec![vec![0, 1], vec![2]])
        );
        assert_eq!(
            get_alignments(&["a", "bc"], &["ab", "c"]),
            (vec![vec![0], vec![0, 1]], vec![vec![0, 1], vec![1]])
        );
        assert_eq!(
            get_alignments(&[" ", "a"], &["a"]),
            (vec![vec![], vec![0]], vec![vec![1]])
        );
        assert_eq!(
            get_alignments(&["a", "''", "'", ","], &["a'", "''", ","]),
            (
                vec![vec![0], vec![0, 1], vec![1], vec![2]],
                vec![vec![0, 1], vec![1, 2], vec![3]]
            )
        );
    }

    #[test]
    fn alignment_strict_rejects_mismatched_text_with_e949_while_diff_succeeds() {
        let err = Alignment::from_strings_strict(&["she", "ran"], &["he", "ran"]).unwrap_err();
        assert_eq!(err.code(), Some("E949"));

        let diff = Alignment::from_strings(&["she", "ran"], &["he", "ran"]);
        assert_eq!(diff.x2y_at(0), &[0]);
        assert_eq!(diff.x2y_at(1), &[1]);
        assert_eq!(diff.y2x_at(0), &[0]);
        assert_eq!(diff.y2x_at(1), &[1]);
    }

    #[test]
    fn alignment_from_indices_and_both_indices_validate() {
        let align = Alignment::from_indices(vec![vec![0, 1], vec![2]]).unwrap();
        assert_eq!(align.len_x(), 2);
        assert_eq!(align.len_y(), 3);
        assert_eq!(align.y2x_at(0), &[0]);
        assert_eq!(align.y2x_at(1), &[0]);
        assert_eq!(align.y2x_at(2), &[1]);

        let both = Alignment::from_both_indices(
            vec![vec![0, 1], vec![2]],
            vec![vec![0], vec![0], vec![1]],
        )
        .unwrap();
        assert_eq!(align, both);

        // Out-of-bounds y index
        assert!(Alignment::from_both_indices(vec![vec![5]], vec![vec![]]).is_err());
        // Inconsistent inverse
        assert!(Alignment::from_both_indices(vec![vec![0]], vec![vec![]]).is_err());
        // Duplicate target within row
        assert!(Alignment::from_indices(vec![vec![0, 0]]).is_err());
    }
}
