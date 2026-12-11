//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`Morphologizer`]
//! (`DQ-192`).

use std::collections::BTreeMap;

use spacy_core::attrs::AttrId;
use spacy_core::morphology::{dict_to_feats, feats_to_dict};
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{Morphologizer, TrainablePipe};
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core,
    rehearse_floats2d_list_model, sequence_categorical_crossentropy, validate_dropout,
    validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::{ScoreMap, score_token_attr, score_token_attr_per_feat};
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-192 — Implement Morphologizer POS+Morph label collection, CharEmbed/CharacterEmbed initialization, aligned loss, rehearsal, and pos/morph scoring.

const POS_FIELD: &str = "POS";

/// Compose canonical `Morphologizer` label string from `(optional_pos, optional_morph_str)`.
fn compose_canonical_label(
    pos_opt: Option<u64>,
    morph_opt: Option<&str>,
) -> Result<Option<String>> {
    let pos = match pos_opt {
        Some(id) if id != 0 => Pos::from_u64(id).unwrap_or(Pos::NoTag),
        _ => Pos::NoTag,
    };
    let has_morph = morph_opt.is_some();
    if pos == Pos::NoTag && !has_morph {
        return Ok(None);
    }
    let mut map = match morph_opt {
        Some(s) if !s.is_empty() && s != "_" => feats_to_dict(s)?,
        _ => BTreeMap::new(),
    };
    if pos != Pos::NoTag {
        map.insert(String::from(POS_FIELD), pos.as_str().to_string());
    }
    if map.is_empty() {
        Ok(Some(String::from("_")))
    } else {
        Ok(Some(dict_to_feats(&map)?))
    }
}

impl ScorablePipe for Morphologizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let mut out = ScoreMap::new();
        out.extend(score_token_attr(examples, AttrId::Pos, "pos")?);
        out.extend(score_token_attr(examples, AttrId::Morph, "morph")?);
        out.extend(score_token_attr_per_feat(examples, AttrId::Morph, "morph")?);
        Ok(out)
    }
}

impl TrainableComponent for Morphologizer {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.name()
                ),
            ));
        }

        let mut doc_sample: Vec<Doc> = Vec::with_capacity(10);
        for eg in examples {
            for tok in eg.reference.iter() {
                let pos_opt = if tok.pos() != Pos::NoTag {
                    Some(tok.pos().as_u64())
                } else {
                    None
                };
                let morph_owned = if tok.morph_id() != 0 {
                    Some(tok.morph()?.to_string())
                } else {
                    None
                };
                if let Some(label) = compose_canonical_label(pos_opt, morph_owned.as_deref())? {
                    self.add_label(&label)?;
                }
            }
            if doc_sample.len() < 10 {
                doc_sample.push(eg.predicted.clone());
            }
        }

        let n_labels = self.labels().len();
        if n_labels == 0 {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize Morphologizer '{}' without at least one registered label.",
                    self.name()
                ),
            ));
        }
        self.core_mut().model_mut().set_dim("nO", n_labels, true)?;
        if let Ok(sm) = self.core_mut().model_mut().get_ref_mut("softmax") {
            sm.set_dim("nO", n_labels, true)?;
        }

        let mut y_sample = Vec::with_capacity(doc_sample.len());
        for doc in &doc_sample {
            y_sample.push(Floats2d::zeros(doc.len(), n_labels)?);
        }
        let y_val = ThincValue::Floats2dList(y_sample);
        self.core_mut().initialize_model_with_samples(
            &doc_sample,
            Some(&ThincValue::DocsInput),
            Some(&y_val),
            seed,
        )
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        self.core()
            .require_labels_and_dim(self.labels().len(), self.labels().len())?;
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let scores_list = match scores {
            ThincValue::Floats2dList(list) => list,
            other => {
                return Err(SpacyError::Tensor(format!(
                    "Morphologizer::get_loss expected Floats2dList scores, got {}",
                    other.kind_name()
                )));
            }
        };
        if scores_list.len() != examples.len() {
            return Err(SpacyError::Tensor(format!(
                "Morphologizer::get_loss batch mismatch: {} examples vs {} score matrices",
                examples.len(),
                scores_list.len()
            )));
        }

        let labels = self.labels();
        let label_map: BTreeMap<&str, usize> = labels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();

        let mut all_targets: Vec<Vec<Option<usize>>> = Vec::with_capacity(examples.len());
        for eg in examples {
            let aligned_pos = eg.get_aligned_attr(AttrId::Pos);
            let aligned_morph = eg.get_aligned_strings(AttrId::Morph)?;
            let mut targets = Vec::with_capacity(aligned_pos.len());
            for (pos_opt, morph_opt) in aligned_pos.into_iter().zip(aligned_morph) {
                let morph_ref = morph_opt.as_deref().filter(|s| !s.is_empty());
                let label_opt = compose_canonical_label(pos_opt, morph_ref)?;
                let idx_opt = label_opt
                    .as_deref()
                    .and_then(|lbl| label_map.get(lbl).copied());
                targets.push(idx_opt);
            }
            all_targets.push(targets);
        }

        let (d_scores, loss) = sequence_categorical_crossentropy(
            scores_list,
            &all_targets,
            None,
            true,
            self.label_smoothing(),
        )?;
        let loss = validate_finite_loss(loss, self.name())?;
        Ok((loss, ThincValue::Floats2dList(d_scores)))
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        validate_dropout(drop)?;
        let name = self.name().to_string();
        let mut losses = losses;
        ensure_loss_key(losses.as_deref_mut(), &name);
        if examples.is_empty() {
            return Ok(());
        }
        let n_labels = self.labels().len();
        self.core().require_labels_and_dim(n_labels, n_labels)?;
        self.core().require_initialized()?;

        self.core_mut()
            .model_mut()
            .set_dropout_rate(f64::from(drop));
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        let ops = self.core().ops_arc();
        let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
        let (scores, bp) = self
            .core()
            .model()
            .begin_update(ThincValue::DocsInput, &ctx)?;
        let (loss, d_scores) = self.get_loss(examples, &scores)?;
        let _d_in = bp.apply(d_scores, self.core_mut().model_mut(), ops.as_ref())?;
        accumulate_loss(losses, &name, loss)?;
        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        Ok(())
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let name = self.name().to_string();
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        rehearse_floats2d_list_model(self.core_mut(), &docs, sgd, losses, seed)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut(), sgd)
    }
}
