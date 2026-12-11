//! Layer 7 [`TrainableComponent`] and [`ScorablePipe`] implementation for [`SpanCategorizer`]
//! (`"spancat"` and `"spancat_singlelabel"`) (`DQ-193`).

use std::collections::BTreeMap;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::models::SpanSuggester;
use spacy_ml::pipeline::{SpanCategorizer, TrainablePipe};
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_tensor::{Floats2d, Ragged};

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core, l2_distance,
    validate_dropout, validate_finite_floats2d, validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::scorer::{ScoreMap, score_spans};
use crate::traits::{ScorablePipe, TrainableComponent};

// DD:DQ-193 — Implement SpanCategorizer multi-label and single-label (with negative class) initialization, aligned candidate loss, zero-candidate safety, rehearsal, and score_spans evaluation.

impl ScorablePipe for SpanCategorizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let key = self.spans_key();
        let attr_name = format!("spans_{key}");
        score_spans(examples, &attr_name, Some(key), true, self.allow_overlap())
    }
}

impl TrainableComponent for SpanCategorizer {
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

        let spans_key = self.spans_key().to_string();
        let mut doc_sample: Vec<Doc> = Vec::with_capacity(10);
        for eg in examples {
            if let Some(group) = eg.reference.span_group(&spans_key) {
                for rec in group.records() {
                    if rec.label != 0 {
                        let lbl = eg.reference.vocab().strings().get(rec.label)?;
                        if !lbl.is_empty() {
                            self.add_label(lbl.as_ref())?;
                        }
                    }
                }
            }
            if doc_sample.len() < 10 {
                doc_sample.push(eg.predicted.clone());
            }
        }

        if self.labels().is_empty() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize SpanCategorizer '{}' without at least one registered label.",
                    self.name()
                ),
            ));
        }

        let n_o = self.expected_n_o();
        let hidden = self
            .core()
            .model()
            .get_ref("reducer")
            .ok()
            .and_then(|r| r.maybe_get_dim("nO"));
        self.core_mut().model_mut().set_dim("nO", n_o, true)?;
        if let Ok(scorer) = self.core_mut().model_mut().get_ref_mut("scorer") {
            scorer.set_dim("nO", n_o, true)?;
            if let Some(h) = hidden {
                if scorer.maybe_get_dim("nI").is_none() {
                    scorer.set_dim("nI", h, true)?;
                }
                if let Some(first) = scorer.layers.first_mut() {
                    first.set_dim("nO", n_o, true)?;
                    if first.maybe_get_dim("nI").is_none() {
                        first.set_dim("nI", h, true)?;
                    }
                }
            } else if let Some(first) = scorer.layers.first_mut() {
                first.set_dim("nO", n_o, true)?;
            }
        }

        let t2v_width = self
            .core()
            .model()
            .get_ref("tok2vec")
            .ok()
            .and_then(|t| t.maybe_get_dim("nO"));
        if let Some(w) = t2v_width
            && let Ok(reducer) = self.core_mut().model_mut().get_ref_mut("reducer")
            && let Some(maxout_layer) = reducer.layers.get_mut(1)
            && maxout_layer.maybe_get_dim("nI").is_none()
        {
            maxout_layer.set_dim("nI", w * 4, true)?;
        }

        let sample_suggester = SpanSuggester::Ngram { sizes: vec![1] };
        let sample_spans = sample_suggester.suggest(&doc_sample, &spans_key)?;
        let y_sample = Floats2d::zeros(sample_spans.data.nrows(), n_o)?;
        let x_val = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::RaggedI32(sample_spans)),
        );
        let y_val = ThincValue::Floats2d(y_sample);
        self.core_mut()
            .initialize_model_with_samples(&doc_sample, Some(&x_val), Some(&y_val), seed)
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        self.core()
            .require_labels_and_dim(self.labels().len(), self.expected_n_o())?;
        self.core().require_initialized()?;
        self.core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let (indices, score_mat): (&Ragged<i32>, &Floats2d) = match scores {
            ThincValue::Pair(a, b) => match (a.as_ref(), b.as_ref()) {
                (ThincValue::RaggedI32(idx), ThincValue::Floats2d(mat)) => (idx, mat),
                (other_a, other_b) => {
                    return Err(SpacyError::Tensor(format!(
                        "SpanCategorizer::get_loss expected Pair(RaggedI32, Floats2d), got Pair({}, {})",
                        other_a.kind_name(),
                        other_b.kind_name()
                    )));
                }
            },
            other => {
                return Err(SpacyError::Tensor(format!(
                    "SpanCategorizer::get_loss expected Pair(RaggedI32, Floats2d), got {}",
                    other.kind_name()
                )));
            }
        };

        let expected_n_o = self.expected_n_o();
        if indices.lengths.len() != examples.len() {
            return Err(SpacyError::Tensor(format!(
                "SpanCategorizer::get_loss batch length mismatch: {} examples vs {} candidate groups",
                examples.len(),
                indices.lengths.len()
            )));
        }
        let n_candidates = indices.data.nrows();
        if score_mat.nrows() != n_candidates || score_mat.ncols() != expected_n_o {
            return Err(SpacyError::Tensor(format!(
                "SpanCategorizer::get_loss score shape {:?} != expected ({n_candidates}, {expected_n_o})",
                score_mat.shape()
            )));
        }
        if n_candidates == 0 {
            return Ok((0.0, ThincValue::Floats2d(Floats2d::zeros(0, expected_n_o)?)));
        }

        validate_finite_floats2d(score_mat, "SpanCategorizer scores")?;

        let labels = self.labels();
        let label_map: BTreeMap<&str, usize> = labels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let spans_key = self.spans_key();
        let singlelabel = self.is_singlelabel();
        let neg_class_idx = labels.len();

        let mut target = vec![0.0_f32; n_candidates * expected_n_o];
        let mut is_negative = vec![true; n_candidates];

        let idx_slice = indices.data.as_slice()?;
        let lengths_slice = indices.lengths.as_slice()?;
        let mut offset = 0usize;

        for (i, eg) in examples.iter().enumerate() {
            let n_doc_spans = lengths_slice[i] as usize;
            let mut span_to_row: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            for j in 0..n_doc_spans {
                let row = offset + j;
                let start = idx_slice[row * 2] as usize;
                let end = idx_slice[row * 2 + 1] as usize;
                span_to_row.insert((start, end), row);
            }

            if let Some(gold_group) = eg.reference.span_group(spans_key) {
                let aligned_gold =
                    eg.get_aligned_spans_y2x(gold_group.records(), self.allow_overlap());
                for rec in aligned_gold {
                    if let Some(&row) = span_to_row.get(&(rec.start, rec.end))
                        && rec.label != 0
                    {
                        let lbl = eg.reference.vocab().strings().get(rec.label)?;
                        if let Some(&k) = label_map.get(lbl.as_ref()) {
                            target[row * expected_n_o + k] = 1.0;
                            is_negative[row] = false;
                        }
                    }
                }
            }
            offset += n_doc_spans;
        }

        if singlelabel {
            for (row, &neg) in is_negative.iter().enumerate() {
                if neg {
                    target[row * expected_n_o + neg_class_idx] = 1.0;
                }
            }
        }

        let s_slice = score_mat.as_slice()?;
        let neg_weight = self.negative_weight();
        let mut d_scores = vec![0.0_f32; n_candidates * expected_n_o];
        let mut loss = 0.0_f64;

        for (row, &is_neg) in is_negative.iter().enumerate() {
            let weight = if singlelabel && is_neg {
                neg_weight
            } else {
                1.0_f32
            };
            let base = row * expected_n_o;
            for c in 0..expected_n_o {
                let d = (s_slice[base + c] - target[base + c]) * weight;
                d_scores[base + c] = d;
                loss += f64::from(d) * f64::from(d);
            }
        }

        let loss = validate_finite_loss(loss, self.name())?;
        Ok((
            loss,
            ThincValue::Floats2d(Floats2d::from_vec(n_candidates, expected_n_o, d_scores)?),
        ))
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
        self.core()
            .require_labels_and_dim(self.labels().len(), self.expected_n_o())?;
        self.core().require_initialized()?;

        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let indices = self.suggester().suggest(&docs, self.spans_key())?;
        if indices.data.nrows() == 0 {
            return Ok(());
        }

        self.core_mut()
            .model_mut()
            .set_dropout_rate(f64::from(drop));
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        let ops = self.core().ops_arc();
        let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::RaggedI32(indices.clone())),
        );
        let (scores_val, bp) = self.core().model().begin_update(input, &ctx)?;
        let pair = ThincValue::Pair(
            Box::new(ThincValue::RaggedI32(indices)),
            Box::new(scores_val),
        );
        let (loss, d_scores) = self.get_loss(examples, &pair)?;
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
        let mut losses = losses;
        ensure_loss_key(losses.as_deref_mut(), &name);
        if examples.is_empty() {
            return Ok(());
        }
        let Some(tutor) = self.core().rehearsal_model().cloned() else {
            return Ok(());
        };
        self.core()
            .require_labels_and_dim(self.labels().len(), self.expected_n_o())?;
        self.core().require_initialized()?;

        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let indices = self.suggester().suggest(&docs, self.spans_key())?;
        if indices.data.nrows() == 0 {
            return Ok(());
        }

        let ops = self.core().ops_arc();
        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::RaggedI32(indices)),
        );
        let tutor_ctx = ModelContext::new(ops.as_ref(), &docs, false);
        let tutor_scores = tutor.predict(input.clone(), &tutor_ctx)?.into_floats2d()?;

        self.core_mut().model_mut().set_dropout_rate(0.0);
        let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
        let train_ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
        let (scores_val, bp) = self.core().model().begin_update(input, &train_ctx)?;
        let scores = scores_val.into_floats2d()?;
        let (d_scores, loss) = l2_distance(&scores, &tutor_scores, true)?;
        let _d_in = bp.apply(
            ThincValue::Floats2d(d_scores),
            self.core_mut().model_mut(),
            ops.as_ref(),
        )?;
        accumulate_loss(losses, &name, loss)?;
        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        Ok(())
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut(), sgd)
    }
}
