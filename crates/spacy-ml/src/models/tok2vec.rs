//! `spacy.ml` token feature extraction, character embeddings, hash-embedding,
//! window encoders, and `Tok2Vec` architectures (`DQ-131`).

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Floats3d, Ints2d, NdArray, Ops, Uints2d};

use crate::thinc::combinators::{chain, clone_layer, concatenate, residual, with_array};
use crate::thinc::layers::{
    expand_window, hash_embed, list2ragged, maxout, mish, ragged2list, static_vectors,
};
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};
use crate::thinc::random::Rng;

// DD:DQ-131 — Implement FeatureExtractor, CharEmbed/CharacterEmbed, MultiHashEmbed, MaxoutWindowEncoder, MishWindowEncoder, HashEmbedCNN, and Tok2Vec.

/// Parse a spaCy attribute identifier string (e.g. `"NORM"`, `"PREFIX"`, `"SUFFIX"`, `"SHAPE"`,
/// `"LOWER"`, `"ORTH"`) into an [`AttrId`], returning `E911` on unknown names.
pub fn parse_attr_id(name: &str) -> Result<AttrId> {
    let upper = name.trim().to_ascii_uppercase();
    match upper.as_str() {
        "ORTH" => Ok(AttrId::Orth),
        "LOWER" => Ok(AttrId::Lower),
        "NORM" => Ok(AttrId::Norm),
        "SHAPE" => Ok(AttrId::Shape),
        "PREFIX" => Ok(AttrId::Prefix),
        "SUFFIX" => Ok(AttrId::Suffix),
        "LENGTH" => Ok(AttrId::Length),
        "CLUSTER" => Ok(AttrId::Cluster),
        "LEMMA" => Ok(AttrId::Lemma),
        "POS" => Ok(AttrId::Pos),
        "TAG" => Ok(AttrId::Tag),
        "MORPH" => Ok(AttrId::Morph),
        "DEP" => Ok(AttrId::Dep),
        "ENT_IOB" => Ok(AttrId::EntIob),
        "ENT_TYPE" => Ok(AttrId::EntType),
        "ENT_ID" => Ok(AttrId::EntId),
        "ENT_KB_ID" => Ok(AttrId::EntKbId),
        "LANG" => Ok(AttrId::Lang),
        "SENT_START" => Ok(AttrId::SentStart),
        _ => Err(SpacyError::domain(
            "E911",
            format!("Unknown token attribute name '{name}'."),
        )),
    }
}

/// Convert an integer attribute ID (`AttrId::as_u64`) into [`AttrId`], returning `E911` if invalid.
pub fn attr_id_from_u64(raw: u64) -> Result<AttrId> {
    AttrId::from_u64(raw).ok_or_else(|| {
        SpacyError::domain(
            "E911",
            format!("Unknown numeric token attribute ID '{raw}'."),
        )
    })
}

/// Extract a fixed-width UTF-8 byte matrix of shape `(doc.len(), nr_char)` matching
/// upstream `Doc.to_utf8_array(nr_char)` byte interleaving order (`0, -1, 1, -2, ...`, pad `255`).
pub fn extract_utf8_bytes(doc: &Doc, nr_char: usize) -> Result<Ints2d> {
    let nrows = doc.len();
    let mut data = vec![255_i32; nrows * nr_char];
    for (i, tok) in doc.iter().enumerate() {
        let bytes = tok.text().as_bytes();
        if bytes.is_empty() || nr_char == 0 {
            continue;
        }
        let row_base = i * nr_char;
        let mut j = 0usize;
        let mut start_idx = 0usize;
        let mut end_idx = bytes.len() - 1;
        while j < nr_char && start_idx <= end_idx {
            data[row_base + j] = i32::from(bytes[start_idx]);
            start_idx += 1;
            j += 1;
            if j < nr_char && start_idx <= end_idx {
                data[row_base + j] = i32::from(bytes[end_idx]);
                if end_idx == 0 {
                    break;
                }
                end_idx -= 1;
                j += 1;
            }
        }
    }
    Ints2d::from_vec(nrows, nr_char, data)
}

// -----------------------------------------------------------------------------
// FeatureExtractor
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct FeatureExtractorOp {
    attrs: Vec<AttrId>,
}

impl LayerOp for FeatureExtractorOp {
    fn begin_update(
        &self,
        _model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let ncols = self.attrs.len();
        let mut out = Vec::with_capacity(ctx.docs.len());
        for doc in ctx.docs {
            let nrows = doc.len();
            if nrows == 0 || ncols == 0 {
                out.push(Uints2d::zeros(nrows, ncols)?);
                continue;
            }
            let attr_arr = doc.to_array(&self.attrs)?;
            let mut buf = Vec::with_capacity(nrows * ncols);
            for r in 0..nrows {
                for c in 0..ncols {
                    let val = attr_arr.get(r, c).ok_or_else(|| {
                        SpacyError::Internal(String::from("AttrArray index out of bounds"))
                    })?;
                    buf.push(val);
                }
            }
            out.push(Uints2d::from_vec(nrows, ncols, buf)?);
        }
        Ok((ThincValue::Uints2dList(out), Backprop::empty_docs()))
    }
}

/// Construct a `spacy.FeatureExtractor.v1` layer extracting token attribute columns (`DQ-131`).
#[must_use]
pub fn feature_extractor(attrs: Vec<AttrId>) -> Model {
    let attr_vals: Vec<ExtValue> = attrs
        .iter()
        .map(|a| ExtValue::Int(a.as_u64() as i64))
        .collect();
    let mut model_attrs = BTreeMap::new();
    model_attrs.insert(String::from("columns"), ExtValue::Array(attr_vals));
    Model {
        name: String::from("extract_features"),
        dims: BTreeMap::new(),
        attrs: model_attrs,
        params: BTreeMap::new(),
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(FeatureExtractorOp { attrs }),
    }
}

// -----------------------------------------------------------------------------
// CharEmbed (spacy.CharEmbed.v1 / internal _character_embed.CharacterEmbed)
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct CharEmbedOp;

impl LayerOp for CharEmbedOp {
    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let n_c = model.get_dim("nC")?;
        let n_m = model.get_dim("nM")?;
        let n_o = model.get_dim("nO")?;
        let n_v = model.get_dim("nV")?;
        let e = model.get_param("E")?;
        let e_shape = e.shape();
        if e_shape != [n_c, n_v, n_m] {
            return Err(SpacyError::Tensor(format!(
                "CharEmbed E shape {e_shape:?} does not match dims (nC={n_c}, nV={n_v}, nM={n_m})"
            )));
        }
        let e_slice = e.as_f32_slice().ok_or_else(|| {
            SpacyError::Tensor(String::from("CharEmbed param 'E' must have dtype f32"))
        })?;
        let mut all_ids = Vec::with_capacity(ctx.docs.len());
        let mut outputs = Vec::with_capacity(ctx.docs.len());

        for doc in ctx.docs {
            let doc_ids = extract_utf8_bytes(doc, n_c)?;
            let nrows = doc.len();
            let mut out_data = vec![0.0_f32; nrows * n_o];
            let id_slice = doc_ids.as_slice()?;
            for i in 0..nrows {
                for c in 0..n_c {
                    let byte_val = id_slice[i * n_c + c] as usize;
                    if byte_val >= n_v {
                        return Err(SpacyError::Tensor(format!(
                            "CharEmbed byte index {byte_val} out of bounds for nV={n_v}"
                        )));
                    }
                    let e_off = (c * n_v + byte_val) * n_m;
                    let out_off = i * n_o + c * n_m;
                    out_data[out_off..out_off + n_m].copy_from_slice(&e_slice[e_off..e_off + n_m]);
                }
            }
            outputs.push(Floats2d::from_vec(nrows, n_o, out_data)?);
            all_ids.push(doc_ids);
        }

        let bp = Backprop::new(move |d_y: ThincValue, m: &mut Model, _ops: &dyn Ops| {
            let d_list = d_y.into_floats2d_list()?;
            if d_list.len() != all_ids.len() {
                return Err(SpacyError::Tensor(format!(
                    "CharEmbed backprop batch length mismatch: expected {}, got {}",
                    all_ids.len(),
                    d_list.len()
                )));
            }
            let mut d_e = vec![0.0_f32; n_c * n_v * n_m];
            for (doc_ids, d_doc) in all_ids.iter().zip(d_list.iter()) {
                let nrows = doc_ids.nrows();
                if d_doc.nrows() != nrows || d_doc.ncols() != n_o {
                    return Err(SpacyError::Tensor(format!(
                        "CharEmbed backprop shape mismatch: expected ({nrows}, {n_o}), got {:?}",
                        d_doc.shape()
                    )));
                }
                let id_slice = doc_ids.as_slice()?;
                let d_slice = d_doc.as_slice()?;
                for i in 0..nrows {
                    for c in 0..n_c {
                        let byte_val = id_slice[i * n_c + c] as usize;
                        let e_off = (c * n_v + byte_val) * n_m;
                        let d_off = i * n_o + c * n_m;
                        for k in 0..n_m {
                            d_e[e_off + k] += d_slice[d_off + k];
                        }
                    }
                }
            }
            let d_e_arr = Floats3d::from_vec(n_c, n_v, n_m, d_e)?;
            m.inc_grad("E", NdArray::from(d_e_arr))?;
            Ok(ThincValue::DocsInput)
        });
        Ok((ThincValue::Floats2dList(outputs), bp))
    }

    fn init(
        &self,
        model: &mut Model,
        _x: Option<&ThincValue>,
        _y: Option<&ThincValue>,
        _ctx: &ModelContext<'_>,
        _rng: &mut Rng,
    ) -> Result<()> {
        let n_c = model.get_dim("nC")?;
        let n_v = model.get_dim("nV")?;
        let n_m = model.get_dim("nM")?;
        if !model.has_param("E") {
            let e = Floats3d::zeros(n_c, n_v, n_m)?;
            model.set_param("E", Some(NdArray::from(e)));
        }
        Ok(())
    }
}

/// Construct the low-level `charembed` (`spacy.CharEmbed.v1`) layer (`E: (nC, 256, nM)`).
#[must_use]
pub fn char_embed(n_m: usize, n_c: usize) -> Model {
    let mut dims = BTreeMap::new();
    dims.insert(String::from("nM"), Some(n_m));
    dims.insert(String::from("nC"), Some(n_c));
    dims.insert(String::from("nO"), Some(n_m * n_c));
    dims.insert(String::from("nV"), Some(256));
    let mut params = BTreeMap::new();
    params.insert(String::from("E"), None);
    Model {
        name: String::from("charembed"),
        dims,
        attrs: BTreeMap::new(),
        params,
        grads: BTreeMap::new(),
        layers: Vec::new(),
        refs: BTreeMap::new(),
        op: Arc::new(CharEmbedOp),
    }
}

/// Construct `spacy.CharacterEmbed.v2` combining UTF-8 byte embeddings with a `LOWER`
/// (or configured `feature`) `HashEmbed` (`seed = 5`) and optional `StaticVectors`.
pub fn character_embed(
    width: usize,
    rows: usize,
    n_m: usize,
    n_c: usize,
    include_static_vectors: bool,
    feature: AttrId,
) -> Result<Model> {
    let char_branch = chain(vec![char_embed(n_m, n_c), list2ragged()]);
    let feat_branch = chain(vec![
        feature_extractor(vec![feature]),
        list2ragged(),
        with_array(hash_embed(width, rows, 5, Some(0), Some(0.0)), 0),
    ]);

    let mut model = if include_static_vectors {
        let max_out = with_array(
            maxout(Some(width), Some(n_m * n_c + 2 * width), 3, Some(0.0), true),
            0,
        );
        chain(vec![
            concatenate(vec![
                char_branch,
                feat_branch,
                static_vectors(Some(width), None, Some(0.0)),
            ]),
            max_out,
            ragged2list(),
        ])
    } else {
        let max_out = with_array(
            maxout(Some(width), Some(n_m * n_c + width), 3, Some(0.0), true),
            0,
        );
        chain(vec![
            concatenate(vec![char_branch, feat_branch]),
            max_out,
            ragged2list(),
        ])
    };
    model.set_dim("nO", width, true)?;
    Ok(model)
}

// -----------------------------------------------------------------------------
// MultiHashEmbed
// -----------------------------------------------------------------------------

/// Construct `spacy.MultiHashEmbed.v2` (and `.v1` alias) matching upstream seed progression
/// (`seed = 7`, incremented to `8, 9, 10, ...` per attribute) and `Maxout(nP=3, normalize=true)` (`DQ-131`).
pub fn multi_hash_embed(
    width: usize,
    attrs: Vec<AttrId>,
    rows: Vec<usize>,
    include_static_vectors: bool,
) -> Result<Model> {
    if rows.len() != attrs.len() {
        return Err(SpacyError::InvalidInput(format!(
            "MultiHashEmbed mismatched lengths: rows ({}) vs attrs ({})",
            rows.len(),
            attrs.len()
        )));
    }
    if attrs.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "MultiHashEmbed requires at least one attribute",
        )));
    }
    let mut seed = 7_u32;
    let mut embeddings = Vec::with_capacity(attrs.len());
    for (idx, &n_v) in rows.iter().enumerate() {
        seed += 1;
        embeddings.push(hash_embed(width, n_v, seed, Some(idx), Some(0.0)));
    }
    let concat_size = width * (embeddings.len() + usize::from(include_static_vectors));
    let max_out = with_array(
        maxout(Some(width), Some(concat_size), 3, Some(0.0), true),
        0,
    );

    let mut model = if include_static_vectors {
        let fe = chain(vec![
            feature_extractor(attrs),
            list2ragged(),
            with_array(concatenate(embeddings), 0),
        ]);
        chain(vec![
            concatenate(vec![fe, static_vectors(Some(width), None, Some(0.0))]),
            max_out,
            ragged2list(),
        ])
    } else {
        chain(vec![
            feature_extractor(attrs),
            list2ragged(),
            with_array(concatenate(embeddings), 0),
            max_out,
            ragged2list(),
        ])
    };
    model.set_dim("nO", width, true)?;
    Ok(model)
}

// -----------------------------------------------------------------------------
// MaxoutWindowEncoder & MishWindowEncoder
// -----------------------------------------------------------------------------

/// Construct `spacy.MaxoutWindowEncoder.v2` (and `.v1` alias) (`DQ-131`).
pub fn maxout_window_encoder(
    width: usize,
    window_size: usize,
    maxout_pieces: usize,
    depth: usize,
) -> Result<Model> {
    let cnn = chain(vec![
        expand_window(window_size),
        maxout(
            Some(width),
            Some(width * (2 * window_size + 1)),
            maxout_pieces,
            Some(0.0),
            true,
        ),
    ]);
    let res = residual(cnn);
    let mut layer = clone_layer(&res, depth);
    layer.set_dim("nO", width, true)?;
    let receptive_field = window_size * depth;
    let mut model = with_array(layer, receptive_field);
    model.set_dim("nO", width, true)?;
    Ok(model)
}

/// Construct `spacy.MishWindowEncoder.v2` (`DQ-131`).
pub fn mish_window_encoder(width: usize, window_size: usize, depth: usize) -> Result<Model> {
    let cnn = chain(vec![
        expand_window(window_size),
        mish(
            Some(width),
            Some(width * (2 * window_size + 1)),
            Some(0.0),
            true,
        ),
    ]);
    let res = residual(cnn);
    let mut layer = clone_layer(&res, depth);
    layer.set_dim("nO", width, true)?;
    let mut model = with_array(layer, 0);
    model.set_dim("nO", width, true)?;
    Ok(model)
}

// -----------------------------------------------------------------------------
// Tok2Vec & HashEmbedCNN
// -----------------------------------------------------------------------------

/// Construct `spacy.Tok2Vec.v2` (`chain(embed, encode)` with refs `"embed"` and `"encode"`) (`DQ-131`).
pub fn build_tok2vec_model(embed: Model, encode: Model) -> Result<Model> {
    let n_o = encode
        .maybe_get_dim("nO")
        .or_else(|| embed.maybe_get_dim("nO"));
    let mut tok2vec = chain(vec![embed, encode]);
    if let Some(w) = n_o {
        tok2vec.set_dim("nO", w, true)?;
    }
    tok2vec.set_ref_path("embed", Some(vec![0]))?;
    tok2vec.set_ref_path("encode", Some(vec![1]))?;
    Ok(tok2vec)
}

/// Construct `spacy.HashEmbedCNN.v2` (and `.v1` alias) (`DQ-131`).
pub fn build_hash_embed_cnn_tok2vec(
    width: usize,
    depth: usize,
    embed_size: usize,
    window_size: usize,
    maxout_pieces: usize,
    subword_features: bool,
    pretrained_vectors: bool,
) -> Result<Model> {
    let (attrs, row_sizes) = if subword_features {
        (
            vec![AttrId::Norm, AttrId::Prefix, AttrId::Suffix, AttrId::Shape],
            vec![embed_size, embed_size / 2, embed_size / 2, embed_size / 2],
        )
    } else {
        (vec![AttrId::Norm], vec![embed_size])
    };
    let embed = multi_hash_embed(width, attrs, row_sizes, pretrained_vectors)?;
    let encode = maxout_window_encoder(width, window_size, maxout_pieces, depth)?;
    build_tok2vec_model(embed, encode)
}

/// Helper matching upstream `get_tok2vec_width(model)`: inspects `refs["tok2vec"]` (`nO` or nested `listener`).
#[must_use]
pub fn get_tok2vec_width(model: &Model) -> Option<usize> {
    let t2v = model.get_ref("tok2vec").ok()?;
    if let Some(w) = t2v.maybe_get_dim("nO") {
        return Some(w);
    }
    t2v.get_ref("listener")
        .ok()
        .and_then(|l| l.maybe_get_dim("nO"))
}
