//! Schedule-driven minibatch generators (`minibatch_by_words`, `minibatch_by_padded`,
//! and `minibatch_by_sequence`) matching `spacy/training/batchers.py` (`DQ-180`).

use spacy_infra::error::{Result, SpacyError};

use crate::schedule::FloatSchedule;

// DD:DQ-180 — Implement schedule-driven minibatch_by_words, minibatch_by_padded, and minibatch_by_sequence with strict hyperparameter validation.

fn next_positive_target_f64(size: &mut FloatSchedule, name: &str) -> Result<f64> {
    let val = size.step();
    if !val.is_finite() || val <= 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "batcher '{name}' schedule produced non-positive or non-finite size {val}"
        )));
    }
    Ok(val)
}

fn next_positive_target_usize(size: &mut FloatSchedule, name: &str) -> Result<usize> {
    let val = next_positive_target_f64(size, name)?;
    let int_val = val as usize;
    if int_val == 0 {
        return Err(SpacyError::InvalidInput(format!(
            "batcher '{name}' schedule produced truncated size 0 from {val}"
        )));
    }
    Ok(int_val)
}

/// Partition `items` into minibatches targeting a scheduled number of words/tokens per batch
/// (`spacy.batch_by_words.v1`) (`DQ-180`).
///
/// Mirrors `spacy/training/batchers.py::minibatch_by_words` including the `tolerance` overflow
/// carry-over buffer and `discard_oversize` handling.
pub fn minibatch_by_words<T, I, F>(
    items: I,
    mut size: FloatSchedule,
    tolerance: f64,
    discard_oversize: bool,
    get_length: F,
) -> Result<Vec<Vec<T>>>
where
    I: IntoIterator<Item = T>,
    F: Fn(&T) -> usize,
{
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "minibatch_by_words 'tolerance' must be finite and >= 0.0, got {tolerance}"
        )));
    }
    let mut target_size = next_positive_target_f64(&mut size, "minibatch_by_words")?;
    let mut tol_size = target_size * tolerance;

    let mut out: Vec<Vec<T>> = Vec::new();
    let mut batch: Vec<T> = Vec::new();
    let mut overflow: Vec<T> = Vec::new();
    let mut batch_size: usize = 0;
    let mut overflow_size: usize = 0;

    for seq in items {
        let n_words = get_length(&seq);
        let n_words_f = n_words as f64;
        if n_words_f > target_size + tol_size {
            if !discard_oversize {
                out.push(vec![seq]);
            }
        } else if overflow_size == 0 && ((batch_size + n_words) as f64) <= target_size {
            batch.push(seq);
            batch_size += n_words;
        } else if ((batch_size + overflow_size + n_words) as f64) <= (target_size + tol_size) {
            overflow.push(seq);
            overflow_size += n_words;
        } else {
            if !batch.is_empty() {
                out.push(batch);
            }
            target_size = next_positive_target_f64(&mut size, "minibatch_by_words")?;
            tol_size = target_size * tolerance;
            batch = overflow;
            batch_size = overflow_size;
            overflow = Vec::new();
            overflow_size = 0;

            if ((batch_size + n_words) as f64) <= target_size {
                batch.push(seq);
                batch_size += n_words;
            } else if ((batch_size + n_words) as f64) <= (target_size + tol_size) {
                overflow.push(seq);
                overflow_size += n_words;
            } else {
                if !batch.is_empty() {
                    out.push(batch);
                }
                target_size = next_positive_target_f64(&mut size, "minibatch_by_words")?;
                tol_size = target_size * tolerance;
                batch = vec![seq];
                batch_size = n_words;
            }
        }
    }

    batch.extend(overflow);
    if !batch.is_empty() {
        out.push(batch);
    }

    Ok(out)
}

/// Partition `items` by padded batch size (`max_len * batch_len`) within `buffer`-sized windows
/// (`spacy.batch_by_padded.v1`) (`DQ-180`).
///
/// Mirrors `spacy/training/batchers.py::minibatch_by_padded_size`.
pub fn minibatch_by_padded<T, I, F>(
    items: I,
    mut size: FloatSchedule,
    buffer: usize,
    discard_oversize: bool,
    get_length: F,
) -> Result<Vec<Vec<T>>>
where
    I: IntoIterator<Item = T>,
    F: Fn(&T) -> usize,
{
    if buffer == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "minibatch_by_padded 'buffer' must be > 0",
        )));
    }
    // Validate initial schedule value upfront even if `items` is empty.
    let initial_check = size.peek();
    if !initial_check.is_finite() || initial_check <= 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "minibatch_by_padded schedule produced non-positive or non-finite size {initial_check}"
        )));
    }

    let mut iter = items.into_iter();
    let mut out: Vec<Vec<T>> = Vec::new();

    loop {
        let mut outer_batch: Vec<Option<T>> = Vec::with_capacity(buffer);
        for _ in 0..buffer {
            match iter.next() {
                Some(item) => outer_batch.push(Some(item)),
                None => break,
            }
        }
        if outer_batch.is_empty() {
            break;
        }

        let target_size = next_positive_target_usize(&mut size, "minibatch_by_padded")?;
        let lengths: Vec<usize> = outer_batch
            .iter()
            .map(|opt| opt.as_ref().map_or(0, &get_length))
            .collect();

        let index_batches = batch_indices_by_length(&lengths, target_size);
        for indices in index_batches {
            let mut subbatch: Vec<T> = Vec::with_capacity(indices.len());
            let mut max_len = 0usize;
            for idx in indices {
                if let Some(item) = outer_batch[idx].take() {
                    let len = get_length(&item);
                    if len > max_len {
                        max_len = len;
                    }
                    subbatch.push(item);
                }
            }
            if subbatch.is_empty() {
                continue;
            }
            let padded_size = max_len.saturating_mul(subbatch.len());
            if discard_oversize && padded_size >= target_size {
                continue;
            }
            out.push(subbatch);
        }
    }

    Ok(out)
}

fn batch_indices_by_length(lengths: &[usize], max_words: usize) -> Vec<Vec<usize>> {
    let mut lengths_indices: Vec<(usize, usize)> = lengths
        .iter()
        .copied()
        .enumerate()
        .map(|(i, l)| (l, i))
        .collect();
    lengths_indices.sort_unstable();

    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut batch: Vec<usize> = Vec::new();
    for (length, idx) in lengths_indices {
        if batch.is_empty() || length.saturating_mul(batch.len() + 1) <= max_words {
            batch.push(idx);
        } else {
            batches.push(batch);
            batch = vec![idx];
        }
    }
    if !batch.is_empty() {
        batches.push(batch);
    }
    for b in &mut batches {
        b.sort_unstable();
    }
    batches.reverse();
    batches
}

/// Partition `items` into sequential minibatches whose item count is drawn from `size`
/// (`spacy.batch_by_sequence.v1` / `spacy.util.minibatch`) (`DQ-180`).
pub fn minibatch_by_sequence<T, I>(items: I, mut size: FloatSchedule) -> Result<Vec<Vec<T>>>
where
    I: IntoIterator<Item = T>,
{
    let initial_check = size.peek();
    if !initial_check.is_finite() || (initial_check as usize) == 0 {
        return Err(SpacyError::InvalidInput(format!(
            "minibatch_by_sequence schedule must yield size >= 1, got {initial_check}"
        )));
    }

    let mut iter = items.into_iter();
    let mut out: Vec<Vec<T>> = Vec::new();

    loop {
        let batch_size = next_positive_target_usize(&mut size, "minibatch_by_sequence")?;
        let mut batch: Vec<T> = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            match iter.next() {
                Some(item) => batch.push(item),
                None => break,
            }
        }
        if batch.is_empty() {
            break;
        }
        out.push(batch);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::schedule::CompoundingSchedule;

    use super::*;

    #[test]
    fn batchers_match_upstream_behavior_and_validate() {
        let seqs = vec!["aaaa", "bb", "ccc", "dddddddddddd", "ee", "ff"];
        let batches = minibatch_by_words(
            seqs.clone(),
            FloatSchedule::constant(6.0).unwrap(),
            0.2,
            false,
            |s| s.len(),
        )
        .unwrap();
        // "dddddddddddd" (12 > 7.2) emitted alone when encountered.
        assert!(batches.iter().any(|b| b == &vec!["dddddddddddd"]));

        let discarded = minibatch_by_words(
            seqs.clone(),
            FloatSchedule::constant(6.0).unwrap(),
            0.2,
            true,
            |s| s.len(),
        )
        .unwrap();
        assert!(!discarded.iter().any(|b| b == &vec!["dddddddddddd"]));

        let padded = minibatch_by_padded(
            vec!["a", "bb", "ccc", "dddd"],
            FloatSchedule::constant(6.0).unwrap(),
            4,
            false,
            |s| s.len(),
        )
        .unwrap();
        assert_eq!(padded.iter().map(Vec::len).sum::<usize>(), 4);

        let comp =
            FloatSchedule::from_boxed(Box::new(CompoundingSchedule::new(1.0, 4.0, 2.0).unwrap()));
        let by_seq = minibatch_by_sequence(vec![1, 2, 3, 4, 5, 6, 7], comp).unwrap();
        let lens: Vec<usize> = by_seq.iter().map(Vec::len).collect();
        assert_eq!(lens, vec![1, 2, 4]);

        // Invalid params rejected.
        assert!(
            minibatch_by_words(
                vec!["a"],
                FloatSchedule::constant(4.0).unwrap(),
                f64::NAN,
                false,
                |s| s.len()
            )
            .is_err()
        );
        assert!(
            minibatch_by_padded(
                vec!["a"],
                FloatSchedule::constant(4.0).unwrap(),
                0,
                false,
                |s| s.len()
            )
            .is_err()
        );
        assert!(minibatch_by_sequence(vec![1], FloatSchedule::constant(0.0).unwrap()).is_err());
    }
}
