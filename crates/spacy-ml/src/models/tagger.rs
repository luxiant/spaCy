//! `spacy.Tagger.v2` (shared by `Tagger`, `Morphologizer`, and `Senter`) (`DQ-131`).

use spacy_infra::error::Result;

use crate::models::tok2vec::get_tok2vec_width;
use crate::thinc::combinators::{chain, with_array};
use crate::thinc::layers::{layernorm, softmax};
use crate::thinc::model::Model;

// DD:DQ-131 — Implement spacy.Tagger.v2 architecture with tok2vec, softmax, and output_layer refs.

/// Construct `spacy.Tagger.v2`: `chain(tok2vec, with_array(softmax_head))` with refs
/// `"tok2vec"`, `"softmax"`, and `"output_layer"` (`DQ-131`).
pub fn build_tagger_model(tok2vec: Model, n_o: Option<usize>, normalize: bool) -> Result<Model> {
    let t2v_width = tok2vec.maybe_get_dim("nO");
    let (head, softmax_rel_path) = if normalize {
        let c = chain(vec![layernorm(t2v_width), softmax(n_o, t2v_width)]);
        (c, vec![1, 0, 1])
    } else {
        (softmax(n_o, t2v_width), vec![1, 0])
    };

    let mut model = chain(vec![tok2vec, with_array(head, 0)]);
    if let Some(n_out) = n_o {
        model.set_dim("nO", n_out, true)?;
    }
    model.set_ref_path("tok2vec", Some(vec![0]))?;
    model.set_ref_path("softmax", Some(softmax_rel_path.clone()))?;
    model.set_ref_path("output_layer", Some(softmax_rel_path))?;

    // Ensure softmax nI is synced if tok2vec width is known.
    if let Some(w) = get_tok2vec_width(&model)
        && let Ok(sm) = model.get_ref_mut("softmax")
        && sm.maybe_get_dim("nI").is_none()
    {
        sm.set_dim("nI", w, true)?;
    }
    Ok(model)
}
