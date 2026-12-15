//! Bidirectional subword-to-spaCy-token alignment consuming [`spacy_alignments`], overlapping
//! strided-window offset accumulation, and `split_by_doc` / `unsplit_by_doc` (`DQ-290`).

use std::collections::{BTreeMap, BTreeSet};

use spacy_alignments::get_alignments;
use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Array2d, Floats2d, Floats3d, Ints1d, Ops, Ragged};

use crate::data_classes::{FullTransformerBatch, TransformerData, TransformerModelOutput};
use crate::span_getters::SpanRecord;
use crate::tokenization::WordpieceBatch;

// DD:DQ-290 — Consume crates/spacy-alignments directly for subword-to-token alignment, overlapping strided window accumulation, apply_alignment scatter_add backward, and split_by_doc / unsplit_by_doc.

/// Backward closure state returned by [`apply_alignment`].
#[derive(Debug, Clone)]
pub struct AlignmentBackprop {
    src_shape: (usize, usize),
    indices: Vec<i32>,
    is_empty: bool,
}

impl AlignmentBackprop {
    /// Backpropagate aligned ragged gradients `d_y` back into the unaligned subword matrix shape
    /// using [`Ops::scatter_add`].
    pub fn backward(&self, ops: &dyn Ops, d_y: &Ragged<f32>) -> Result<Floats2d> {
        let (rows, cols) = self.src_shape;
        let mut d_src = Floats2d::zeros(rows, cols)?;
        if self.is_empty || self.indices.is_empty() {
            return Ok(d_src);
        }
        if d_y.data.nrows() != self.indices.len() || d_y.data.ncols() != cols {
            return Err(SpacyError::Tensor(format!(
                "AlignmentBackprop d_y shape {:?} does not match expected ({}, {cols})",
                d_y.data.shape(),
                self.indices.len()
            )));
        }
        ops.scatter_add(&mut d_src, &self.indices, &d_y.data)?;
        Ok(d_src)
    }
}

/// Align flattened subword representations `src` (`[total_subwords, width]`) onto spaCy tokens
/// according to `align`, returning `(aligned_ragged, backprop)` (`DQ-290`).
///
/// Immediately rejects any negative or out-of-bounds alignment index with [`SpacyError::Tensor`].
/// Empty documents and zero-length alignment rows are preserved safely without panicking.
pub fn apply_alignment(
    _ops: &dyn Ops,
    align: &Ragged<i32>,
    src: &Floats2d,
) -> Result<(Ragged<f32>, AlignmentBackprop)> {
    let align_indices = align.data.as_slice()?;
    let align_lengths = align.lengths.as_slice()?;
    let src_rows = src.nrows();
    let width = src.ncols();

    // Validate lengths sum and every index upfront.
    let mut length_sum = 0usize;
    for &l in align_lengths {
        let lu = usize::try_from(l).map_err(|_| {
            SpacyError::Tensor(format!("apply_alignment received negative length {l}"))
        })?;
        length_sum = length_sum.checked_add(lu).ok_or_else(|| {
            SpacyError::Tensor(String::from("apply_alignment length sum overflow"))
        })?;
    }
    if length_sum != align_indices.len() {
        return Err(SpacyError::Tensor(format!(
            "apply_alignment lengths sum ({length_sum}) != align.data rows ({})",
            align_indices.len()
        )));
    }
    for (pos, &idx) in align_indices.iter().enumerate() {
        let idx_u = usize::try_from(idx).map_err(|_| {
            SpacyError::Tensor(format!(
                "apply_alignment negative index {idx} at position {pos}"
            ))
        })?;
        if idx_u >= src_rows {
            return Err(SpacyError::Tensor(format!(
                "apply_alignment index {idx_u} at position {pos} out of bounds for src rows {src_rows}"
            )));
        }
    }

    if align_indices.is_empty() {
        let empty_data = Floats2d::zeros(0, width)?;
        let out = Ragged::new(empty_data, align.lengths.clone())?;
        return Ok((
            out,
            AlignmentBackprop {
                src_shape: (src_rows, width),
                indices: Vec::new(),
                is_empty: true,
            },
        ));
    }

    let src_slice = src.as_slice()?;
    let mut gathered = Vec::with_capacity(align_indices.len() * width);
    for &idx in align_indices {
        let row = idx as usize;
        let base = row * width;
        gathered.extend_from_slice(&src_slice[base..base + width]);
    }
    let data = Floats2d::from_vec(align_indices.len(), width, gathered)?;
    let out = Ragged::new(data, align.lengths.clone())?;
    Ok((
        out,
        AlignmentBackprop {
            src_shape: (src_rows, width),
            indices: align_indices.to_vec(),
            is_empty: false,
        },
    ))
}

/// Compute global spaCy-token-to-subword alignment across all spans in a batch (`DQ-290`).
///
/// Automatically uses fast character-offset alignment when `wordpieces.offsets` contains
/// non-trivial character spans, and falls back to [`spacy_alignments::get_alignments`] string
/// alignment otherwise. Overlapping windows (such as `StridedSpans`) accumulate all aligned
/// global subword offsets in deterministic ascending deduplicated order.
pub fn get_alignment(
    docs: &[Doc],
    doc_spans: &[Vec<SpanRecord>],
    wordpieces: &WordpieceBatch,
    special_tokens: &[&str],
) -> Result<Ragged<i32>> {
    let has_offsets = wordpieces
        .offsets
        .iter()
        .any(|row| row.iter().any(|&(s, e)| e > s));
    if has_offsets {
        get_alignment_via_offset_mapping(docs, doc_spans, wordpieces)
    } else {
        get_alignment_from_strings(docs, doc_spans, wordpieces, special_tokens)
    }
}

/// Compute global alignment using fast character `offset_mapping` matching `spacy_transformers/align.pyx`
/// (with separate token character table and trailing whitespace fallback table).
pub fn get_alignment_via_offset_mapping(
    docs: &[Doc],
    doc_spans: &[Vec<SpanRecord>],
    wordpieces: &WordpieceBatch,
) -> Result<Ragged<i32>> {
    let flat_spans = flatten_and_validate_spans(docs, doc_spans, wordpieces.len())?;
    let (token_positions, total_tokens) = build_token_positions(docs, &flat_spans);
    let mut alignment: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); total_tokens];

    let seq_width = wordpieces.seq_len();
    let mut wp_start = 0usize;
    for (span_idx, span_rec) in flat_spans.iter().enumerate() {
        let doc = &docs[span_rec.doc_index];
        let span_offsets = &wordpieces.offsets[span_idx];
        let span_len = wordpieces.lengths[span_idx];
        let span2wp = align_span_via_offsets(doc, span_rec, &span_offsets[..span_len]);
        for (rel_tok, wp_js) in span2wp.into_iter().enumerate() {
            let tok_i = span_rec.start + rel_tok;
            if let Some(&pos) = token_positions.get(&(span_rec.doc_index, tok_i)) {
                for j in wp_js {
                    alignment[pos].insert(wp_start + j);
                }
            }
        }
        wp_start += seq_width;
    }

    build_ragged_alignment(&alignment)
}

/// Compute global alignment via [`spacy_alignments::get_alignments`] matching `spacy_transformers/align.pyx`.
///
/// Special tokens that do not appear in a span's surface text are masked to `""` before alignment
/// so markers such as `<s>` or `[CLS]` never align spuriously to text characters.
pub fn get_alignment_from_strings(
    docs: &[Doc],
    doc_spans: &[Vec<SpanRecord>],
    wordpieces: &WordpieceBatch,
    special_tokens: &[&str],
) -> Result<Ragged<i32>> {
    let flat_spans = flatten_and_validate_spans(docs, doc_spans, wordpieces.len())?;
    let (token_positions, total_tokens) = build_token_positions(docs, &flat_spans);
    let mut alignment: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); total_tokens];

    let seq_width = wordpieces.seq_len();
    let mut wp_start = 0usize;
    for (span_idx, span_rec) in flat_spans.iter().enumerate() {
        let doc = &docs[span_rec.doc_index];
        let sp_toks_owned: Vec<String> = (span_rec.start..span_rec.end)
            .filter_map(|ti| doc.get(ti).map(|t| t.text().to_string()))
            .collect();
        let sp_toks: Vec<&str> = sp_toks_owned.iter().map(String::as_str).collect();

        let span_len = wordpieces.lengths[span_idx];
        let wp_row = &wordpieces.strings[span_idx][..span_len];
        let mask_specials = !special_tokens
            .iter()
            .any(|&spec| !spec.is_empty() && span_rec.text.contains(spec));

        let wp_filtered_owned: Vec<String> = wp_row
            .iter()
            .map(|tok| {
                if mask_specials && special_tokens.contains(&tok.as_str()) {
                    String::new()
                } else {
                    normalize_subword_piece_for_alignment(tok)
                }
            })
            .collect();
        let wp_refs: Vec<&str> = wp_filtered_owned.iter().map(String::as_str).collect();

        let (span2wp, _wp2span) = get_alignments(&sp_toks, &wp_refs);
        for (rel_tok, wp_js) in span2wp.into_iter().enumerate() {
            let tok_i = span_rec.start + rel_tok;
            if let Some(&pos) = token_positions.get(&(span_rec.doc_index, tok_i)) {
                for j in wp_js {
                    alignment[pos].insert(wp_start + j);
                }
            }
        }
        wp_start += seq_width;
    }

    build_ragged_alignment(&alignment)
}

/// Strip subword continuation/metaspace prefixes (`##`, `Ġ`, `▁`) for character-level alignment.
fn normalize_subword_piece_for_alignment(piece: &str) -> String {
    let trimmed = piece
        .strip_prefix("##")
        .or_else(|| piece.strip_prefix('Ġ'))
        .or_else(|| piece.strip_prefix('▁'))
        .unwrap_or(piece);
    trimmed.to_string()
}

fn align_span_via_offsets(
    doc: &Doc,
    span_rec: &SpanRecord,
    wp_offsets: &[(usize, usize)],
) -> Vec<Vec<usize>> {
    let n_tokens = span_rec.len();
    if n_tokens == 0 {
        return Vec::new();
    }
    let span_char_len = span_rec.text.chars().count();
    let span_start_char = doc.get(span_rec.start).map_or(0, |t| t.idx());

    let mut char_to_sp_token = vec![-1i32; span_char_len + 1];
    let mut char_to_ws_token = vec![-1i32; span_char_len + 1];

    for rel_i in 0..n_tokens {
        if let Some(tok) = doc.get(span_rec.start + rel_i) {
            let rel_start = tok.idx().saturating_sub(span_start_char);
            let tok_char_len = tok.text().chars().count();
            let rel_end = (rel_start + tok_char_len).min(span_char_len);
            for slot in &mut char_to_sp_token[rel_start..rel_end] {
                *slot = rel_i as i32;
            }
            if rel_end <= span_char_len {
                char_to_ws_token[rel_end] = rel_i as i32;
            }
        }
    }

    let mut sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_tokens];
    for (wp_j, &(start_idx, end_idx)) in wp_offsets.iter().enumerate() {
        let mut aligned = false;
        let clamped_end = end_idx.min(char_to_sp_token.len());
        for &tok_i in &char_to_sp_token[start_idx.min(clamped_end)..clamped_end] {
            if tok_i >= 0 && (tok_i as usize) < n_tokens {
                sets[tok_i as usize].insert(wp_j);
                aligned = true;
            }
        }
        if !aligned {
            for &tok_i in &char_to_ws_token[start_idx.min(clamped_end)..clamped_end] {
                if tok_i >= 0 && (tok_i as usize) < n_tokens {
                    sets[tok_i as usize].insert(wp_j);
                }
            }
        }
    }

    sets.into_iter().map(|s| s.into_iter().collect()).collect()
}

fn flatten_and_validate_spans<'a>(
    docs: &[Doc],
    doc_spans: &'a [Vec<SpanRecord>],
    expected_batch_len: usize,
) -> Result<Vec<&'a SpanRecord>> {
    if docs.len() != doc_spans.len() {
        return Err(SpacyError::InvalidInput(format!(
            "docs length ({}) does not match doc_spans length ({})",
            docs.len(),
            doc_spans.len()
        )));
    }
    let mut flat = Vec::new();
    for (doc_idx, spans) in doc_spans.iter().enumerate() {
        let doc_len = docs[doc_idx].len();
        for span in spans {
            if span.doc_index != doc_idx {
                return Err(SpacyError::InvalidInput(format!(
                    "SpanRecord doc_index {} does not match batch doc position {doc_idx}",
                    span.doc_index
                )));
            }
            if span.start > span.end || span.end > doc_len {
                return Err(SpacyError::InvalidInput(format!(
                    "SpanRecord bounds {}..{} out of range for doc {doc_idx} (len {doc_len})",
                    span.start, span.end
                )));
            }
            flat.push(span);
        }
    }
    if flat.len() != expected_batch_len {
        return Err(SpacyError::InvalidInput(format!(
            "Cannot align batches of different sizes: {} spans vs {} wordpiece sequences",
            flat.len(),
            expected_batch_len
        )));
    }
    Ok(flat)
}

fn build_token_positions(
    docs: &[Doc],
    flat_spans: &[&SpanRecord],
) -> (BTreeMap<(usize, usize), usize>, usize) {
    let mut positions = BTreeMap::new();
    let mut seen_docs = BTreeSet::new();
    for span in flat_spans {
        if !seen_docs.insert(span.doc_index) {
            continue;
        }
        let doc_len = docs[span.doc_index].len();
        for tok_i in 0..doc_len {
            let next_pos = positions.len();
            positions.insert((span.doc_index, tok_i), next_pos);
        }
    }
    let total = positions.len();
    (positions, total)
}

fn build_ragged_alignment(alignment: &[BTreeSet<usize>]) -> Result<Ragged<i32>> {
    let mut lengths = Vec::with_capacity(alignment.len());
    let mut flat = Vec::new();
    for set in alignment {
        let l = i32::try_from(set.len())
            .map_err(|_| SpacyError::Tensor(String::from("alignment row length overflows i32")))?;
        lengths.push(l);
        for &idx in set {
            let idx_i32 = i32::try_from(idx)
                .map_err(|_| SpacyError::Tensor(format!("alignment index {idx} overflows i32")))?;
            flat.push(idx_i32);
        }
    }
    Ragged::new(
        Array2d::from_vec(flat.len(), 1, flat)?,
        Ints1d::from_vec(lengths),
    )
}

/// Split a [`FullTransformerBatch`] into one [`TransformerData`] per document, re-basing
/// per-document alignment offsets by subtracting prior documents' subword counts (`DQ-290`).
pub fn split_by_doc(batch: &FullTransformerBatch) -> Result<Vec<TransformerData>> {
    let align_data = batch.align.data.as_slice()?;
    let align_lengths = batch.align.lengths.as_slice()?;

    let mut outputs = Vec::with_capacity(batch.spans.len());
    let mut span_start = 0usize;
    let mut tok_cursor = 0usize;
    let mut align_data_cursor = 0usize;
    let mut prev_tokens = 0i32;

    for doc_spans in &batch.spans {
        if doc_spans.is_empty() || doc_spans.iter().all(SpanRecord::is_empty) {
            outputs.push(TransformerData::empty());
            continue;
        }

        // Number of unique document tokens covered by this document's spans.
        let doc_tok_count = doc_spans.iter().map(|s| s.end).max().unwrap_or(0);
        let tok_end = tok_cursor + doc_tok_count;
        if tok_end > align_lengths.len() {
            return Err(SpacyError::Tensor(format!(
                "split_by_doc token slice {tok_cursor}..{tok_end} exceeds batch alignment length {}",
                align_lengths.len()
            )));
        }

        let span_end = span_start + doc_spans.len();
        let doc_wordpieces = batch.wordpieces.slice(span_start, span_end)?;
        let doc_model_output = batch.model_output.slice_spans(span_start, span_end)?;

        let doc_align_lens = &align_lengths[tok_cursor..tok_end];
        let mut doc_elem_count = 0usize;
        for &l in doc_align_lens {
            let lu = usize::try_from(l).map_err(|_| {
                SpacyError::Tensor(format!("split_by_doc negative alignment length {l}"))
            })?;
            doc_elem_count += lu;
        }
        let data_end = align_data_cursor + doc_elem_count;
        if data_end > align_data.len() {
            return Err(SpacyError::Tensor(String::from(
                "split_by_doc alignment data slice out of bounds",
            )));
        }

        let mut rebased = Vec::with_capacity(doc_elem_count);
        for &idx in &align_data[align_data_cursor..data_end] {
            let local = idx.checked_sub(prev_tokens).ok_or_else(|| {
                SpacyError::Tensor(format!(
                    "split_by_doc alignment index {idx} < prev_tokens {prev_tokens}"
                ))
            })?;
            if local < 0 {
                return Err(SpacyError::Tensor(format!(
                    "split_by_doc negative rebased alignment index {local}"
                )));
            }
            rebased.push(local);
        }

        let doc_align = Ragged::new(
            Array2d::from_vec(rebased.len(), 1, rebased)?,
            Ints1d::from_vec(doc_align_lens.to_vec()),
        )?;

        let doc_subword_slots =
            i32::try_from(doc_wordpieces.input_ids.nrows() * doc_wordpieces.input_ids.ncols())
                .map_err(|_| {
                    SpacyError::Tensor(String::from("subword slot count overflows i32"))
                })?;

        outputs.push(TransformerData {
            wordpieces: doc_wordpieces,
            model_output: doc_model_output,
            align: doc_align,
        });

        prev_tokens = prev_tokens
            .checked_add(doc_subword_slots)
            .ok_or_else(|| SpacyError::Tensor(String::from("prev_tokens offset overflow")))?;
        span_start = span_end;
        tok_cursor = tok_end;
        align_data_cursor = data_end;
    }

    Ok(outputs)
}

/// Inverse of [`split_by_doc`]: stack per-document gradient [`TransformerData`] tensors back into
/// a [`FullTransformerBatch`] matching `batch`'s spans, wordpieces, and alignment (`DQ-290`).
pub fn unsplit_by_doc(
    batch: &FullTransformerBatch,
    d_doc_datas: &[TransformerData],
) -> Result<FullTransformerBatch> {
    if d_doc_datas.len() != batch.spans.len() {
        return Err(SpacyError::Tensor(format!(
            "unsplit_by_doc received {} doc gradients for batch of {} docs",
            d_doc_datas.len(),
            batch.spans.len()
        )));
    }

    let mut total_spans = 0usize;
    let mut seq_len: Option<usize> = None;
    let mut width: Option<usize> = None;
    let mut stacked_lhs: Vec<f32> = Vec::new();

    for (doc_idx, (doc_spans, d_doc)) in batch.spans.iter().zip(d_doc_datas.iter()).enumerate() {
        if doc_spans.is_empty() || doc_spans.iter().all(SpanRecord::is_empty) {
            continue;
        }
        let Some(lhs) = &d_doc.model_output.last_hidden_state else {
            return Err(SpacyError::Tensor(format!(
                "unsplit_by_doc missing last_hidden_state gradient for non-empty doc {doc_idx}"
            )));
        };
        let [d0, d1, d2] = lhs.shape();
        if d0 != doc_spans.len() {
            return Err(SpacyError::Tensor(format!(
                "unsplit_by_doc doc {doc_idx} gradient spans ({d0}) != expected ({})",
                doc_spans.len()
            )));
        }
        match (seq_len, width) {
            (Some(s), Some(w)) if s != d1 || w != d2 => {
                return Err(SpacyError::Tensor(format!(
                    "unsplit_by_doc doc {doc_idx} gradient shape [*, {d1}, {d2}] != expected [*, {s}, {w}]"
                )));
            }
            (None, None) => {
                seq_len = Some(d1);
                width = Some(d2);
            }
            _ => {}
        }
        total_spans += d0;
        stacked_lhs.extend_from_slice(lhs.as_slice()?);
    }

    let model_output =
        match (seq_len, width) {
            (Some(s), Some(w)) => TransformerModelOutput::from_last_hidden_state(
                Floats3d::from_vec(total_spans, s, w, stacked_lhs)?,
            ),
            _ => TransformerModelOutput::empty(),
        };

    Ok(FullTransformerBatch {
        spans: batch.spans.clone(),
        wordpieces: batch.wordpieces.clone(),
        model_output,
        align: batch.align.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use spacy_core::vocab::Vocab;
    use spacy_tensor::CpuOps;

    use crate::span_getters::SpanGetter;
    use crate::tokenization::SubwordTokenizer;

    #[test]
    fn alignment_overlapping_strided_spans_and_split_unsplit_roundtrip() {
        let vocab = Arc::new(Vocab::new());
        let doc1 = Doc::from_words(
            Arc::clone(&vocab),
            &["I", "like", "walking", "outdoors"],
            Some(&[true, true, true, false]),
        )
        .unwrap();
        let doc2 = Doc::new(Arc::clone(&vocab));
        let doc3 = Doc::from_words(
            Arc::clone(&vocab),
            &["hello", "world"],
            Some(&[true, false]),
        )
        .unwrap();
        let docs = vec![doc1, doc2, doc3];

        // Strided window=3, stride=2 -> doc1 has [0..3] ("I like walking") and [2..4] ("walking outdoors")
        let spans = SpanGetter::strided(3, 2).unwrap().get_spans(&docs).unwrap();
        assert_eq!(spans[0].len(), 2);
        assert!(spans[1].is_empty());
        assert_eq!(spans[2].len(), 1);

        let tok = SubwordTokenizer::from_wordpiece_vocab(
            &[
                "[UNK]", "[PAD]", "I", "like", "walk", "##ing", "outdoors", "hello", "world",
            ],
            "[UNK]",
        )
        .unwrap();
        let flat_texts: Vec<&str> = spans
            .iter()
            .flat_map(|v| v.iter().map(|s| s.text.as_str()))
            .collect();
        let wp = tok.encode_batch(&flat_texts, None).unwrap();
        let align = get_alignment(&docs, &spans, &wp, &["[PAD]", "[UNK]"]).unwrap();

        // "walking" (token 2 in doc1) appears in BOTH windows -> aligned to 4 subword slots!
        assert_eq!(align.lengths.as_slice().unwrap()[2], 4);

        let n_spans = wp.len();
        let seq_len = wp.seq_len();
        let width = 3usize;
        let lhs_vals: Vec<f32> = (0..(n_spans * seq_len * width))
            .map(|i| (i as f32) * 0.1)
            .collect();
        let lhs = Floats3d::from_vec(n_spans, seq_len, width, lhs_vals).unwrap();
        let batch = FullTransformerBatch {
            spans,
            wordpieces: wp,
            model_output: TransformerModelOutput::from_last_hidden_state(lhs.clone()),
            align,
        };

        let split = split_by_doc(&batch).unwrap();
        assert_eq!(split.len(), 3);
        assert_eq!(split[0].wordpieces.len(), 2);
        assert!(split[1].model_output.is_empty());
        assert_eq!(split[2].wordpieces.len(), 1);

        // Unsplit reproduces exact batch tensor
        let unsplit = unsplit_by_doc(&batch, &split).unwrap();
        assert_eq!(unsplit.model_output.last_hidden_state, Some(lhs));

        // Out-of-bounds alignment index rejected with SpacyError::Tensor
        let ops = CpuOps::new();
        let bad_align = Ragged::new(
            Array2d::from_vec(1, 1, vec![99]).unwrap(),
            Ints1d::from_vec(vec![1]),
        )
        .unwrap();
        let src = Floats2d::zeros(4, 2).unwrap();
        assert!(matches!(
            apply_alignment(&ops, &bad_align, &src),
            Err(SpacyError::Tensor(_))
        ));
    }
}
