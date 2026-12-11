//! `spacy.ml` text classification architectures: `extract_ngrams`, `TextCatBOW` (v2/v3),
//! `TextCatReduce` (v1), `TextCatCNN` (v2), and `TextCatEnsemble` (v2) (`DQ-131`).

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats1d, Ints1d};

use crate::thinc::combinators::{chain, concatenate, residual};
use crate::thinc::layers::{
    dropout, layernorm, linear, list2ragged, logistic, maxout, parametric_attention, reduce_first,
    reduce_last, reduce_max, reduce_mean, reduce_sum, resizable, softmax, softmax_activation,
    sparse_linear_v2,
};
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};

// DD:DQ-131 — Implement extract_ngrams, TextCatBOW, TextCatReduce, TextCatCNN, and TextCatEnsemble architectures.

// -----------------------------------------------------------------------------
// extract_ngrams
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct ExtractNgramsOp {
    ngram_size: usize,
    attr: AttrId,
}

impl LayerOp for ExtractNgramsOp {
    fn begin_update(
        &self,
        _model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let mut all_keys: Vec<u64> = Vec::new();
        let mut all_values: Vec<f32> = Vec::new();
        let mut lengths: Vec<i32> = Vec::with_capacity(ctx.docs.len());

        for doc in ctx.docs {
            let unigrams = doc.to_array_single(self.attr)?;
            let mut doc_counts: BTreeMap<u64, f32> = BTreeMap::new();
            let mut max_count = 0.0_f32;
            for n in 1..=self.ngram_size {
                let hashes = ctx.ops.ngrams(n, &unigrams);
                for h in hashes {
                    let entry = doc_counts.entry(h).or_insert(0.0);
                    *entry += 1.0;
                    if *entry > max_count {
                        max_count = *entry;
                    }
                }
            }
            lengths.push(doc_counts.len() as i32);
            let denom = if max_count > 0.0 { max_count } else { 1.0 };
            for (k, v) in doc_counts {
                all_keys.push(k);
                all_values.push(v / denom);
            }
        }

        let out = ThincValue::SparseFeatures {
            keys: all_keys,
            values: Floats1d::from_vec(all_values),
            lengths: Ints1d::from_vec(lengths),
        };
        Ok((out, Backprop::empty_docs()))
    }
}

/// Construct `spacy.extract_ngrams.v1` extracting normalized n-gram counts per document (`DQ-131`).
#[must_use]
pub fn extract_ngrams(ngram_size: usize, attr: AttrId) -> Model {
    let mut attrs = BTreeMap::new();
    attrs.insert(String::from("ngram_size"), ExtValue::Int(ngram_size as i64));
    attrs.insert(String::from("attr"), ExtValue::Int(attr.as_u64() as i64));
    Model {
        name: String::from("extract_ngrams"),
        dims: BTreeMap::new(),
        attrs,
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(ExtractNgramsOp { ngram_size, attr }),
    }
}

// -----------------------------------------------------------------------------
// TextCatBOW (v1 / v2 / v3)
// -----------------------------------------------------------------------------

fn next_power_of_two_strict(length: usize) -> Result<usize> {
    if length < 1 {
        return Err(SpacyError::domain(
            "E1056",
            format!("TextCatBOW length must be at least 1, got {length}."),
        ));
    }
    Ok(length.next_power_of_two())
}

/// Construct `spacy.TextCatBOW.v3` (and `.v2`/`.v1` compatible) bag-of-ngrams classifier (`DQ-131`).
pub fn build_bow_text_classifier(
    exclusive_classes: bool,
    ngram_size: usize,
    no_output_layer: bool,
    n_o: Option<usize>,
    length: usize,
) -> Result<Model> {
    let pow2_len = next_power_of_two_strict(length)?;
    let fill_b = if no_output_layer {
        0.0_f64
    } else {
        -5000.0_f64
    };
    let sparse_layer = resizable(sparse_linear_v2(n_o, pow2_len), fill_b);

    let mut layers = vec![extract_ngrams(ngram_size, AttrId::Orth), sparse_layer];
    if !no_output_layer {
        if exclusive_classes {
            layers.push(softmax_activation());
        } else {
            layers.push(logistic());
        }
    }
    let mut model = chain(layers);
    if let Some(n_out) = n_o {
        model.set_dim("nO", n_out, true)?;
    }
    // output_layer points to the underlying SparseLinear inside resizable (layers[1].layers[0]).
    model.set_ref_path("output_layer", Some(vec![1, 0]))?;
    Ok(model)
}

// -----------------------------------------------------------------------------
// TextCatReduce (v1) & TextCatCNN (v2)
// -----------------------------------------------------------------------------

/// Construct `spacy.TextCatReduce.v1` pooling `tok2vec` via selected reductions (`E1057` if all false) (`DQ-131`).
#[allow(clippy::too_many_arguments)]
pub fn build_reduce_text_classifier(
    tok2vec: Model,
    exclusive_classes: bool,
    use_reduce_first: bool,
    use_reduce_last: bool,
    use_reduce_max: bool,
    use_reduce_mean: bool,
    n_o: Option<usize>,
) -> Result<Model> {
    if !use_reduce_first && !use_reduce_last && !use_reduce_max && !use_reduce_mean {
        return Err(SpacyError::domain(
            "E1057",
            "TextCatReduce requires at least one of use_reduce_first, use_reduce_last, use_reduce_max, or use_reduce_mean to be true.",
        ));
    }

    let mut reductions = Vec::new();
    if use_reduce_first {
        reductions.push(reduce_first());
    }
    if use_reduce_last {
        reductions.push(reduce_last());
    }
    if use_reduce_max {
        reductions.push(reduce_max());
    }
    if use_reduce_mean {
        reductions.push(reduce_mean());
    }
    let n_red = reductions.len();
    let t2v_width = tok2vec.maybe_get_dim("nO");
    let pooled_width = t2v_width.map(|w| w * n_red);

    let reducer = if reductions.len() == 1 {
        reductions.remove(0)
    } else {
        concatenate(reductions)
    };

    let mut layers = vec![tok2vec, list2ragged(), reducer];
    if exclusive_classes {
        layers.push(resizable(softmax(n_o, pooled_width), 0.0));
    } else {
        layers.push(resizable(linear(n_o, pooled_width), 0.0));
        layers.push(logistic());
    }

    let mut model = chain(layers);
    if let Some(n_out) = n_o {
        model.set_dim("nO", n_out, true)?;
    }
    model.set_ref_path("tok2vec", Some(vec![0]))?;
    model.set_ref_path("output_layer", Some(vec![3, 0]))?;
    Ok(model)
}

/// Construct `spacy.TextCatCNN.v2` (mean-pooled `TextCatReduce` over `tok2vec`) (`DQ-131`).
pub fn build_simple_cnn_text_classifier(
    tok2vec: Model,
    exclusive_classes: bool,
    n_o: Option<usize>,
) -> Result<Model> {
    build_reduce_text_classifier(tok2vec, exclusive_classes, false, false, false, true, n_o)
}

// -----------------------------------------------------------------------------
// TextCatEnsemble (v2)
// -----------------------------------------------------------------------------

/// Construct `spacy.TextCatEnsemble.v2` combining `linear_model` (BOW) and `tok2vec` +
/// `ParametricAttention` + `reduce_sum` + `residual(Maxout >> LayerNorm >> Dropout)` (`DQ-131`).
pub fn build_text_classifier_v2(
    tok2vec: Model,
    linear_model: Model,
    n_o: Option<usize>,
    exclusive_classes: bool,
) -> Result<Model> {
    let width = tok2vec.maybe_get_dim("nO");
    let attention_layer = parametric_attention(width);
    let maxout_layer = maxout(width, width, 2, Some(0.0), false);
    let norm_layer = layernorm(width);
    let res_block = residual(chain(vec![maxout_layer, norm_layer, dropout(0.0)]));

    let cnn_branch = chain(vec![
        tok2vec,
        list2ragged(),
        attention_layer,
        reduce_sum(),
        res_block,
    ]);

    let concat_branch = concatenate(vec![linear_model, cnn_branch]);

    let mut layers = vec![concat_branch];
    let output_path = if exclusive_classes {
        layers.push(softmax(n_o, None));
        vec![1]
    } else {
        layers.push(linear(n_o, None));
        layers.push(logistic());
        vec![1]
    };

    let mut model = chain(layers);
    if let Some(n_out) = n_o {
        model.set_dim("nO", n_out, true)?;
    }
    // Path layout:
    // layers[0] = concatenate([linear_model, cnn_branch])
    //   layers[0].layers[0] = linear_model
    //   layers[0].layers[1] = cnn_branch = chain([tok2vec, list2ragged, attention, reduce_sum, res_block])
    //     res_block = residual(chain([maxout, layernorm, dropout])) -> [0, 1, 4, 0, 0] / [0, 1, 4, 0, 1]
    // DD:DQ-190 — Register linear_model ref path on TextCatEnsemble for Layer 7 output resizing and initialization.
    model.set_ref_path("linear_model", Some(vec![0, 0]))?;
    model.set_ref_path("tok2vec", Some(vec![0, 1, 0]))?;
    model.set_ref_path("attention_layer", Some(vec![0, 1, 2]))?;
    model.set_ref_path("maxout_layer", Some(vec![0, 1, 4, 0, 0]))?;
    model.set_ref_path("norm_layer", Some(vec![0, 1, 4, 0, 1]))?;
    model.set_ref_path("output_layer", Some(output_path))?;
    Ok(model)
}
