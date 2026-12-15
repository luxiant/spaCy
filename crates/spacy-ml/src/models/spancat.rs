//! `spacy.ml` span categorization architectures (`extract_spans`, `LinearLogistic.v1`,
//! `mean_max_reducer.v1`, `SpanCategorizer.v1`) and built-in [`SpanSuggester`] implementations (`DQ-131`, `DQ-137`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Ints1d, Ints2d, Ops, Ragged};

use crate::thinc::combinators::{chain, concatenate, with_getitem};
use crate::thinc::layers::{
    linear, list2ragged, logistic, maxout, reduce_first, reduce_last, reduce_max, reduce_mean,
};
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};

// DD:DQ-131 — Implement extract_spans, LinearLogistic.v1, mean_max_reducer.v1, and SpanCategorizer.v1.
// DD:DQ-137 — Provide serializable built-in SpanSuggester variants and non-serializable Custom closure variant.

/// Type alias for a custom thread-safe span suggestion callback returning `[start, end]` pairs per doc.
pub type CustomSuggesterFn = Arc<dyn Fn(&[Doc]) -> Result<Ragged<i32>> + Send + Sync>;

/// Candidate span suggester used by [`crate::pipeline::SpanCategorizer`] (`DQ-137`).
///
/// The three built-in variants (`Ngram`, `NgramRange`, `PresetSpans`) serialize cleanly to
/// configuration sections, whereas [`SpanSuggester::Custom`] is intentionally non-serializable
/// and fails explicitly with [`SpacyError::Serialization`] if serialization is attempted.
#[derive(Clone)]
pub enum SpanSuggester {
    /// Generate all contiguous n-grams whose token lengths appear in `sizes` (`spacy.ngram_suggester.v1`).
    Ngram {
        /// Allowed span lengths (must be >= 1).
        sizes: Vec<usize>,
    },
    /// Generate all contiguous n-grams with length in `min_size..=max_size` (`spacy.ngram_range_suggester.v1`).
    NgramRange {
        /// Minimum span length (>= 1).
        min_size: usize,
        /// Maximum span length (>= `min_size`).
        max_size: usize,
    },
    /// Use pre-populated spans already stored under `doc.span_group(spans_key)` (`spacy.preset_spans_suggester.v1`).
    PresetSpans,
    /// Serializable custom suggester backed by a registered `@misc` [`ConfigSection`] (`DQ-263`, `DQ-267`).
    Registered {
        /// `@misc` configuration section used to serialize and identify this suggester.
        config: ConfigSection,
        /// Thread-safe candidate generation callback.
        func: CustomSuggesterFn,
    },
    /// Custom user-supplied Rust closure (non-serializable).
    Custom(CustomSuggesterFn),
}

impl fmt::Debug for SpanSuggester {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ngram { sizes } => f.debug_struct("Ngram").field("sizes", sizes).finish(),
            Self::NgramRange { min_size, max_size } => f
                .debug_struct("NgramRange")
                .field("min_size", min_size)
                .field("max_size", max_size)
                .finish(),
            Self::PresetSpans => f.write_str("PresetSpans"),
            Self::Registered { config, .. } => f
                .debug_struct("Registered")
                .field("config", config)
                .finish(),
            Self::Custom(_) => f.write_str("Custom(<fn>)"),
        }
    }
}

impl SpanSuggester {
    /// Construct a serializable [`SpanSuggester::Registered`] backed by a `@misc` config section (`DQ-263`, `DQ-267`).
    #[must_use]
    pub fn registered(config: ConfigSection, func: CustomSuggesterFn) -> Self {
        // DD:DQ-263 — Support serializable external @misc suggesters via SpanSuggester::Registered without breaking SpanSuggester::Custom.
        Self::Registered { config, func }
    }
    /// Generate candidate `(start, end)` token index pairs as a `Ragged<i32>` with 2 columns.
    pub fn suggest(&self, docs: &[Doc], spans_key: &str) -> Result<Ragged<i32>> {
        match self {
            Self::Ngram { sizes } => suggest_ngram_sizes(docs, sizes),
            Self::NgramRange { min_size, max_size } => {
                if *min_size == 0 || *max_size < *min_size {
                    return Err(SpacyError::InvalidInput(format!(
                        "invalid ngram_range_suggester bounds: min_size={min_size}, max_size={max_size}"
                    )));
                }
                let sizes: Vec<usize> = (*min_size..=*max_size).collect();
                suggest_ngram_sizes(docs, &sizes)
            }
            Self::PresetSpans => {
                let mut pairs: Vec<i32> = Vec::new();
                let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
                for doc in docs {
                    if let Some(group) = doc.span_group(spans_key) {
                        let mut count = 0_i32;
                        for rec in group.records() {
                            pairs.push(rec.start as i32);
                            pairs.push(rec.end as i32);
                            count += 1;
                        }
                        lengths.push(count);
                    } else {
                        lengths.push(0);
                    }
                }
                let nrows = pairs.len() / 2;
                let data = Ints2d::from_vec(nrows, 2, pairs)?;
                Ragged::new(data, Ints1d::from_vec(lengths))
            }
            Self::Registered { func, .. } | Self::Custom(func) => func(docs),
        }
    }

    /// Convert a built-in suggester to its `@misc` [`ConfigSection`], returning
    /// [`SpacyError::Serialization`] for [`SpanSuggester::Custom`].
    pub fn to_config_section(&self) -> Result<ConfigSection> {
        let mut sec = ConfigSection::new();
        match self {
            Self::Ngram { sizes } => {
                sec.insert(
                    "@misc",
                    ConfigValue::String(String::from("spacy.ngram_suggester.v1")),
                );
                sec.insert(
                    "sizes",
                    ConfigValue::Array(sizes.iter().map(|&s| ConfigValue::Int(s as i64)).collect()),
                );
                Ok(sec)
            }
            Self::NgramRange { min_size, max_size } => {
                sec.insert(
                    "@misc",
                    ConfigValue::String(String::from("spacy.ngram_range_suggester.v1")),
                );
                sec.insert("min_size", ConfigValue::Int(*min_size as i64));
                sec.insert("max_size", ConfigValue::Int(*max_size as i64));
                Ok(sec)
            }
            Self::PresetSpans => {
                sec.insert(
                    "@misc",
                    ConfigValue::String(String::from("spacy.preset_spans_suggester.v1")),
                );
                Ok(sec)
            }
            Self::Registered { config, .. } => Ok(config.clone()),
            Self::Custom(_) => Err(SpacyError::Serialization {
                format: "config",
                message: String::from(
                    "cannot serialize SpanSuggester::Custom closure; use a built-in suggester or exclude config serialization",
                ),
            }),
        }
    }
}

fn suggest_ngram_sizes(docs: &[Doc], sizes: &[usize]) -> Result<Ragged<i32>> {
    let mut pairs: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
    for doc in docs {
        let doc_len = doc.len();
        let mut count = 0_i32;
        for &size in sizes {
            if size == 0 || size > doc_len {
                continue;
            }
            for start in 0..=(doc_len - size) {
                pairs.push(start as i32);
                pairs.push((start + size) as i32);
                count += 1;
            }
        }
        lengths.push(count);
    }
    let nrows = pairs.len() / 2;
    let data = Ints2d::from_vec(nrows, 2, pairs)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

// -----------------------------------------------------------------------------
// extract_spans layer
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ExtractSpansOp;

impl LayerOp for ExtractSpansOp {
    fn begin_update(
        &self,
        _model: &Model,
        input: ThincValue,
        _ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ThincValue::Pair(first, second) = input else {
            return Err(SpacyError::Tensor(format!(
                "extract_spans expects ThincValue::Pair(RaggedF32, RaggedI32), got {}",
                input.kind_name()
            )));
        };
        let tokvecs = first.into_ragged_f32()?;
        let indices = match *second {
            ThincValue::RaggedI32(r) => r,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "extract_spans second pair element must be RaggedI32, got {}",
                    other.kind_name()
                )));
            }
        };
        let n_docs = tokvecs.lengths.len();
        if indices.lengths.len() != n_docs {
            return Err(SpacyError::Tensor(format!(
                "extract_spans doc count mismatch: tokvecs has {n_docs} docs, indices has {}",
                indices.lengths.len()
            )));
        }
        if indices.data.nrows() > 0 && indices.data.ncols() != 2 {
            return Err(SpacyError::Tensor(format!(
                "extract_spans indices must have 2 columns, got {}",
                indices.data.ncols()
            )));
        }

        let width = tokvecs.data.ncols();
        let tok_rows = tokvecs.data.nrows();
        let src = tokvecs.data.as_slice()?;
        let idx_slice = indices.data.as_slice()?;

        let mut span_records: Vec<(usize, usize)> = Vec::with_capacity(indices.data.nrows());
        let mut span_lengths: Vec<i32> = Vec::with_capacity(indices.data.nrows());
        let mut total_extracted_rows = 0usize;

        let mut tok_offset = 0usize;
        let mut span_offset = 0usize;
        for d in 0..n_docs {
            let doc_len = tokvecs.lengths.as_slice()?[d] as usize;
            let n_spans = indices.lengths.as_slice()?[d] as usize;
            for s in 0..n_spans {
                let base = (span_offset + s) * 2;
                let start = idx_slice[base];
                let end = idx_slice[base + 1];
                if start < 0 || end < start || (end as usize) > doc_len {
                    return Err(SpacyError::Tensor(format!(
                        "extract_spans invalid span [{start}, {end}) for doc {d} of length {doc_len}"
                    )));
                }
                let abs_start = tok_offset + start as usize;
                let abs_end = tok_offset + end as usize;
                span_records.push((abs_start, abs_end));
                let span_len = abs_end - abs_start;
                span_lengths.push(span_len as i32);
                total_extracted_rows += span_len;
            }
            tok_offset += doc_len;
            span_offset += n_spans;
        }

        let mut out_data = Vec::with_capacity(total_extracted_rows * width);
        for &(abs_start, abs_end) in &span_records {
            let start_off = abs_start * width;
            let end_off = abs_end * width;
            out_data.extend_from_slice(&src[start_off..end_off]);
        }
        let out_mat = Floats2d::from_vec(total_extracted_rows, width, out_data)?;
        let out_ragged = Ragged::new(out_mat, Ints1d::from_vec(span_lengths))?;

        let orig_tok_lengths = tokvecs.lengths;
        let orig_indices_shape = indices.data.shape();
        let orig_indices_lengths = indices.lengths;

        let bp = Backprop::new(move |d_y: ThincValue, _m: &mut Model, _ops: &dyn Ops| {
            let d_ragged = d_y.into_ragged_f32()?;
            let d_src = d_ragged.data.as_slice()?;
            let mut d_tok_data = vec![0.0_f32; tok_rows * width];
            let mut cur_row = 0usize;
            for &(abs_start, abs_end) in &span_records {
                for r in abs_start..abs_end {
                    let dst_off = r * width;
                    let src_off = cur_row * width;
                    for k in 0..width {
                        d_tok_data[dst_off + k] += d_src[src_off + k];
                    }
                    cur_row += 1;
                }
            }
            let d_tok_mat = Floats2d::from_vec(tok_rows, width, d_tok_data)?;
            let d_tok_ragged = Ragged::new(d_tok_mat, orig_tok_lengths)?;
            let d_idx_mat = Ints2d::zeros(orig_indices_shape[0], orig_indices_shape[1])?;
            let d_idx_ragged = Ragged::new(d_idx_mat, orig_indices_lengths)?;
            Ok(ThincValue::Pair(
                Box::new(ThincValue::RaggedF32(d_tok_ragged)),
                Box::new(ThincValue::RaggedI32(d_idx_ragged)),
            ))
        });

        Ok((ThincValue::RaggedF32(out_ragged), bp))
    }
}

/// Construct `extract_spans` layer extracting token vector slices for candidate span ranges (`DQ-131`).
#[must_use]
pub fn extract_spans() -> Model {
    Model {
        name: String::from("extract_spans"),
        dims: BTreeMap::new(),
        attrs: BTreeMap::new(),
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(ExtractSpansOp),
    }
}

/// Construct `spacy.LinearLogistic.v1`: `chain(Linear(nO, nI), Logistic())` (`DQ-131`).
pub fn build_linear_logistic(n_o: Option<usize>, n_i: Option<usize>) -> Result<Model> {
    let mut model = chain(vec![linear(n_o, n_i), logistic()]);
    if let Some(o) = n_o {
        model.set_dim("nO", o, true)?;
    }
    if let Some(i) = n_i {
        model.set_dim("nI", i, true)?;
    }
    Ok(model)
}

/// Construct `spacy.mean_max_reducer.v1`: `concatenate(reduce_last, reduce_first, reduce_mean, reduce_max) >> Maxout(hidden_size, normalize=true)` (`DQ-131`).
pub fn build_mean_max_reducer(hidden_size: usize) -> Result<Model> {
    let mut model = chain(vec![
        concatenate(vec![
            reduce_last(),
            reduce_first(),
            reduce_mean(),
            reduce_max(),
        ]),
        maxout(Some(hidden_size), None, 2, Some(0.0), true),
    ]);
    model.set_dim("nO", hidden_size, true)?;
    Ok(model)
}

/// Construct `spacy.SpanCategorizer.v1` (`DQ-131`).
///
/// Layout: `chain(with_getitem(0, chain(tok2vec, list2ragged())), extract_spans(), reducer, scorer)`
/// with refs `"tok2vec"`, `"reducer"`, `"scorer"`.
pub fn build_spancat_model(tok2vec: Model, reducer: Model, scorer: Model) -> Result<Model> {
    let n_o = scorer.maybe_get_dim("nO");
    let t2v_ragged = chain(vec![tok2vec, list2ragged()]);
    let mut model = chain(vec![
        with_getitem(0, t2v_ragged),
        extract_spans(),
        reducer,
        scorer,
    ]);
    if let Some(o) = n_o {
        model.set_dim("nO", o, true)?;
    }
    model.set_ref_path("tok2vec", Some(vec![0, 0, 0]))?;
    model.set_ref_path("reducer", Some(vec![2]))?;
    model.set_ref_path("scorer", Some(vec![3]))?;
    Ok(model)
}
