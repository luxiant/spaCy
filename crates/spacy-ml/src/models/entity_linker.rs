//! `spacy.ml` entity linking architectures (`spacy.EntityLinker.v1/.v2`, `span_maker`),
//! [`CandidateGenerator`], and [`KbFactory`] (`DQ-148`, `DQ-149`, `DQ-154`, `DQ-155`).

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span::Span;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_rules::kb::{Candidate, InMemoryLookupKB, KnowledgeBase};
use spacy_tensor::{Ints1d, Ints2d, Ragged};

use crate::models::spancat::extract_spans;
use crate::thinc::combinators::{chain, residual, tuplify};
use crate::thinc::layers::{linear, list2ragged, maxout, reduce_mean};
use crate::thinc::model::{Backprop, LayerOp, Model, ModelContext, ThincValue};

// DD:DQ-148 — Build spacy.EntityLinker.v1/.v2 architectures with span_maker and tuplify.
// DD:DQ-149 — Register EntityLinker architectures and @misc candidate/KB factories.
// DD:DQ-154 — Model serializable built-in CandidateGenerator variants and non-serializable Custom closures.
// DD:DQ-155 — Model built-in @misc KbFactory builders (EmptyKB.v1/.v2, KBFromFile.v1).

/// Single-mention custom candidate generator callback.
pub type CustomCandidateFn =
    Arc<dyn Fn(&dyn KnowledgeBase, &Span<'_>) -> Result<Vec<Candidate>> + Send + Sync>;

/// Batched custom candidate generator callback.
pub type CustomCandidateBatchFn =
    Arc<dyn Fn(&dyn KnowledgeBase, &[Span<'_>]) -> Result<Vec<Vec<Candidate>>> + Send + Sync>;

/// Candidate generator strategy used by [`crate::pipeline::EntityLinker`] (`DQ-154`).
///
/// Built-in variants (`Default`, `DefaultBatch`) serialize to `@misc` configuration sections,
/// whereas `Custom` and `CustomBatch` fail explicitly with [`SpacyError::Serialization`].
#[derive(Clone)]
pub enum CandidateGenerator {
    /// Upstream `spacy.CandidateGenerator.v1`: query `kb.get_alias_candidates(span.text())` per mention.
    Default,
    /// Upstream `spacy.CandidateBatchGenerator.v1`: query `kb.get_alias_candidates` across a mention batch.
    DefaultBatch,
    /// Custom per-span candidate generator closure (non-serializable).
    Custom(CustomCandidateFn),
    /// Custom batched candidate generator closure (non-serializable).
    CustomBatch(CustomCandidateBatchFn),
}

impl fmt::Debug for CandidateGenerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => f.write_str("Default"),
            Self::DefaultBatch => f.write_str("DefaultBatch"),
            Self::Custom(_) => f.write_str("Custom(<fn>)"),
            Self::CustomBatch(_) => f.write_str("CustomBatch(<fn>)"),
        }
    }
}

impl CandidateGenerator {
    /// Generate candidate lists for each `(start, end)` mention span in `doc`.
    pub fn generate_for_spans(
        &self,
        kb: &dyn KnowledgeBase,
        doc: &Doc,
        spans: &[Span<'_>],
        batch_size: usize,
    ) -> Result<Vec<Vec<Candidate>>> {
        let effective_batch = batch_size.max(1);
        match self {
            Self::Default => {
                let mut out = Vec::with_capacity(spans.len());
                for &span in spans {
                    out.push(kb.get_candidates(span)?);
                }
                Ok(out)
            }
            Self::DefaultBatch => {
                let mut out = Vec::with_capacity(spans.len());
                for chunk in spans.chunks(effective_batch) {
                    out.extend(kb.get_candidates_batch(chunk)?);
                }
                Ok(out)
            }
            Self::Custom(func) => {
                let mut out = Vec::with_capacity(spans.len());
                for span in spans {
                    out.push(func(kb, span)?);
                }
                Ok(out)
            }
            Self::CustomBatch(func) => {
                let mut out = Vec::with_capacity(spans.len());
                for chunk in spans.chunks(effective_batch) {
                    let batch_cands = func(kb, chunk)?;
                    if batch_cands.len() != chunk.len() {
                        return Err(SpacyError::Domain {
                            code: "E148",
                            message: format!(
                                "Custom candidate batch generator returned {} lists for {} spans in doc of length {}",
                                batch_cands.len(),
                                chunk.len(),
                                doc.len()
                            ),
                        });
                    }
                    out.extend(batch_cands);
                }
                Ok(out)
            }
        }
    }

    /// Serialize built-in candidate generator to a `@misc` config section, or fail with
    /// [`SpacyError::Serialization`] for custom closures.
    pub fn to_config_section(&self) -> Result<ConfigSection> {
        let mut sec = ConfigSection::new();
        match self {
            Self::Default => {
                sec.insert(
                    "@misc",
                    ConfigValue::String(String::from("spacy.CandidateGenerator.v1")),
                );
                Ok(sec)
            }
            Self::DefaultBatch => {
                sec.insert(
                    "@misc",
                    ConfigValue::String(String::from("spacy.CandidateBatchGenerator.v1")),
                );
                Ok(sec)
            }
            Self::Custom(_) | Self::CustomBatch(_) => Err(SpacyError::Serialization {
                format: "config",
                message: String::from(
                    "cannot serialize custom CandidateGenerator closure; use a built-in generator or exclude 'cfg'",
                ),
            }),
        }
    }
}

/// Built-in `@misc` KnowledgeBase factory descriptors matching upstream `EmptyKB.v1/.v2` and `KBFromFile.v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KbFactory {
    /// `spacy.EmptyKB.v1`: construct an empty [`InMemoryLookupKB`] with an explicit vector width.
    EmptyV1 {
        /// Entity embedding dimension.
        entity_vector_length: usize,
    },
    /// `spacy.EmptyKB.v2`: construct an empty [`InMemoryLookupKB`] using the pipe's configured width.
    EmptyV2,
    /// `spacy.KBFromFile.v1`: load an [`InMemoryLookupKB`] from disk.
    FromFile {
        /// Directory path containing serialized KB files.
        kb_path: PathBuf,
    },
}

impl KbFactory {
    /// Instantiate a [`KnowledgeBase`] bound to `vocab`.
    pub fn build(
        &self,
        vocab: Arc<Vocab>,
        default_entity_vector_length: usize,
    ) -> Result<Box<dyn KnowledgeBase>> {
        match self {
            Self::EmptyV1 {
                entity_vector_length,
            } => Ok(Box::new(InMemoryLookupKB::new(
                vocab,
                *entity_vector_length,
            )?)),
            Self::EmptyV2 => Ok(Box::new(InMemoryLookupKB::new(
                vocab,
                default_entity_vector_length,
            )?)),
            Self::FromFile { kb_path } => {
                let mut kb = InMemoryLookupKB::new(vocab, default_entity_vector_length.max(1))?;
                kb.from_disk(kb_path, &[])?;
                Ok(Box::new(kb))
            }
        }
    }
}

// -----------------------------------------------------------------------------
// span_maker layer
// -----------------------------------------------------------------------------

#[derive(Debug)]
struct SpanMakerOp;

impl LayerOp for SpanMakerOp {
    fn begin_update(
        &self,
        model: &Model,
        _input: ThincValue,
        ctx: &ModelContext<'_>,
    ) -> Result<(ThincValue, Backprop)> {
        let n_sents =
            usize::try_from(model.get_attr_i64("n_sents").unwrap_or(0)).map_err(|_| {
                SpacyError::Tensor(String::from("span_maker 'n_sents' must be non-negative"))
            })?;

        let mut pairs: Vec<i32> = Vec::new();
        let mut lengths: Vec<i32> = Vec::with_capacity(ctx.docs.len());

        for doc in ctx.docs {
            let ents = doc.ents();
            let sent_bounds: Vec<(usize, usize)> = match doc.sents() {
                Ok(sents) => sents.into_iter().map(|s| (s.start(), s.end())).collect(),
                Err(_) => {
                    if !ctx.is_train && !ents.is_empty() {
                        return Err(SpacyError::Domain {
                            code: "E030",
                            message: String::from(
                                "Sentence boundaries unset. EntityLinker context encoding requires sentence boundaries.",
                            ),
                        });
                    }
                    if doc.is_empty() {
                        Vec::new()
                    } else {
                        vec![(0, doc.len())]
                    }
                }
            };
            let mut count = 0_i32;
            for ent in &ents {
                if sent_bounds.is_empty() {
                    return Err(SpacyError::Domain {
                        code: "E030",
                        message: String::from(
                            "Sentence boundaries unset. EntityLinker context encoding requires sentence boundaries.",
                        ),
                    });
                }
                let sent_idx = sent_bounds
                    .iter()
                    .position(|&(s, e)| ent.start() >= s && ent.start() < e)
                    .ok_or_else(|| SpacyError::Domain {
                        code: "E030",
                        message: String::from(
                            "Sentence boundaries unset or do not cover entity mention.",
                        ),
                    })?;
                let start_sent = sent_idx.saturating_sub(n_sents);
                let end_sent = (sent_idx + n_sents).min(sent_bounds.len() - 1);
                let start_tok = sent_bounds[start_sent].0;
                let end_tok = sent_bounds[end_sent].1;
                pairs.push(start_tok as i32);
                pairs.push(end_tok as i32);
                count += 1;
            }
            lengths.push(count);
        }

        let nrows = pairs.len() / 2;
        let data = Ints2d::from_vec(nrows, 2, pairs)?;
        let out = Ragged::new(data, Ints1d::from_vec(lengths))?;
        Ok((ThincValue::RaggedI32(out), Backprop::empty_docs()))
    }
}

/// Build the `span_maker` context-window extractor used by `spacy.EntityLinker.v2`.
#[must_use]
pub fn span_maker(n_sents: usize) -> Model {
    let mut m = Model::new("span_maker", Arc::new(SpanMakerOp));
    m.attrs
        .insert(String::from("n_sents"), ExtValue::Int(n_sents as i64));
    m
}

/// Update `n_sents` on a `spacy.EntityLinker.v2` model's embedded `span_maker` node, if present.
pub fn set_nel_n_sents(model: &mut Model, n_sents: usize) {
    if model.get_attr_bool("include_span_maker").unwrap_or(false)
        && let Some(tuplify_node) = model.layers.first_mut()
        && let Some(sm) = tuplify_node.layers.get_mut(1)
        && sm.name == "span_maker"
    {
        sm.attrs
            .insert(String::from("n_sents"), ExtValue::Int(n_sents as i64));
    }
}

/// Build the `spacy.EntityLinker.v2` context encoder (`DQ-153`):
///
/// `((tok2vec >> list2ragged()) & span_maker(0)) >> extract_spans() >> reduce_mean() >> residual(Maxout(w, w, nP=2)) >> Linear(nO, w)`
pub fn build_nel_encoder_v2(tok2vec: Model, n_o: Option<usize>) -> Result<Model> {
    let token_width = tok2vec.maybe_get_dim("nO");
    let output_layer = linear(n_o, token_width);
    let t2v_ragged = chain(vec![tok2vec, list2ragged()]);
    let branch = tuplify(t2v_ragged, span_maker(0));
    let mut model = chain(vec![
        branch,
        extract_spans(),
        reduce_mean(),
        residual(maxout(token_width, token_width, 2, None, false)),
        output_layer,
    ]);
    model.set_ref_path("tok2vec", Some(vec![0, 0, 0]))?;
    model.set_ref_path("output_layer", Some(vec![4]))?;
    model
        .attrs
        .insert(String::from("include_span_maker"), ExtValue::Bool(true));
    Ok(model)
}

/// Build the legacy `spacy.EntityLinker.v1` / `spacy-legacy.EntityLinker.v1` encoder (`DQ-153`):
///
/// `tok2vec >> list2ragged() >> reduce_mean() >> residual(Maxout(w, w, nP=2)) >> Linear(nO, w)`
pub fn build_nel_encoder_v1(tok2vec: Model, n_o: Option<usize>) -> Result<Model> {
    let token_width = tok2vec.maybe_get_dim("nO");
    let output_layer = linear(n_o, token_width);
    let mut model = chain(vec![
        tok2vec,
        list2ragged(),
        reduce_mean(),
        residual(maxout(token_width, token_width, 2, None, false)),
        output_layer,
    ]);
    model.set_ref_path("tok2vec", Some(vec![0]))?;
    model.set_ref_path("output_layer", Some(vec![4]))?;
    model
        .attrs
        .insert(String::from("include_span_maker"), ExtValue::Bool(false));
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        builtin_registry_hub, resolve_candidate_generator_from_section,
        resolve_kb_factory_from_section, resolve_model_from_section,
    };
    use crate::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use crate::thinc::random::Rng;
    use spacy_core::tokens::doc::{Doc, SetEntsDefault};
    use spacy_core::tokens::span_group::SpanRecord;
    use spacy_infra::config::Config;
    use spacy_tensor::{
        CpuOps, FloatTolerance, Floats1d, Floats2d, Floats3d, NdArray, compare_f32_slices,
    };

    #[derive(Debug)]
    struct FixedTok2VecOp {
        vecs: Floats2d,
    }

    impl LayerOp for FixedTok2VecOp {
        fn begin_update(
            &self,
            _model: &Model,
            _input: ThincValue,
            ctx: &ModelContext<'_>,
        ) -> Result<(ThincValue, Backprop)> {
            let mut list = Vec::with_capacity(ctx.docs.len());
            let mut offset = 0usize;
            let width = self.vecs.ncols();
            let slice = self.vecs.as_slice()?;
            for doc in ctx.docs {
                let n = doc.len();
                let chunk = slice[offset * width..(offset + n) * width].to_vec();
                list.push(Floats2d::from_vec(n, width, chunk)?);
                offset += n;
            }
            Ok((ThincValue::Floats2dList(list), Backprop::empty_docs()))
        }
    }

    fn fixed_tok2vec(vecs: Floats2d) -> Model {
        let width = vecs.ncols();
        let mut m = Model::new("fixed_tok2vec", Arc::new(FixedTok2VecOp { vecs }));
        m.register_dim("nO", Some(width));
        m
    }

    #[test]
    fn entity_linker_v2_matches_python_numpy_golden_and_gradcheck() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Hello", "Alice", "met", "Bob"],
            Some(&[true, true, true, false]),
        )
        .unwrap();
        doc.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc.token_mut(1)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        doc.token_mut(2)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc.token_mut(3)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        let per = vocab.strings().add("PER").unwrap();
        doc.set_ents(
            &[
                SpanRecord {
                    start: 1,
                    end: 2,
                    label: per,
                    kb_id: 0,
                    id: 0,
                },
                SpanRecord {
                    start: 3,
                    end: 4,
                    label: per,
                    kb_id: 0,
                    id: 0,
                },
            ],
            SetEntsDefault::Outside,
        )
        .unwrap();

        let tokvecs =
            Floats2d::from_vec(4, 2, vec![0.2, -0.4, 0.6, 0.8, -0.5, 0.3, 0.1, -0.9]).unwrap();
        let mut model = build_nel_encoder_v2(fixed_tok2vec(tokvecs), Some(3)).unwrap();
        let ops = CpuOps::deterministic();
        let docs = [doc];
        let ctx = ModelContext::new(&ops, &docs, true);
        let mut rng = Rng::seed_from_u64(7);
        model
            .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
            .unwrap();

        // Set exact golden weights on residual(maxout) and output_layer.
        let m_w =
            Floats3d::from_vec(2, 2, 2, vec![0.5, -0.2, -0.3, 0.4, 0.1, 0.6, -0.4, -0.1]).unwrap();
        let m_b = Floats2d::from_vec(2, 2, vec![0.1, -0.05, -0.2, 0.15]).unwrap();
        let out_w = Floats2d::from_vec(3, 2, vec![0.3, -0.5, 0.7, 0.2, -0.4, 0.6]).unwrap();
        let out_b = Floats1d::from_vec(vec![0.05, -0.1, 0.2]);
        {
            let maxout_node = &mut model.layers[3].layers[0];
            maxout_node.set_param("W", Some(NdArray::from(m_w)));
            maxout_node.set_param("b", Some(NdArray::from(m_b)));
            let out_node = model.get_ref_mut("output_layer").unwrap();
            out_node.set_param("W", Some(NdArray::from(out_w)));
            out_node.set_param("b", Some(NdArray::from(out_b)));
        }

        let pred = model
            .predict(ThincValue::DocsInput, &ctx)
            .unwrap()
            .into_floats2d()
            .unwrap();
        let expected = [0.163_f32, 0.396, 0.038, 0.027_999_979, -0.206, 0.232_000_02];
        assert!(
            compare_f32_slices(
                pred.as_slice().unwrap(),
                &expected,
                FloatTolerance::default()
            )
            .unwrap()
            .passed
        );

        // Central finite-difference gradcheck on all parameters of EntityLinker.v2
        let rep = check_model_grads(
            &model,
            &ThincValue::DocsInput,
            &ctx,
            false,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert_eq!(rep.param_max_abs_diffs.len(), 4);
    }

    #[test]
    fn entity_linker_v1_gradcheck_and_registry() {
        let vocab = Arc::new(Vocab::new());
        let doc =
            Doc::from_words(Arc::clone(&vocab), &["Apple", "Inc"], Some(&[true, false])).unwrap();
        let tokvecs = Floats2d::from_vec(2, 2, vec![0.3, -0.2, 0.5, 0.1]).unwrap();
        let mut model = build_nel_encoder_v1(fixed_tok2vec(tokvecs), Some(3)).unwrap();
        let ops = CpuOps::deterministic();
        let docs = [doc];
        let ctx = ModelContext::new(&ops, &docs, true);
        let mut rng = Rng::seed_from_u64(19);
        model
            .initialize(Some(&ThincValue::DocsInput), None, &ctx, &mut rng)
            .unwrap();

        let rep = check_model_grads(
            &model,
            &ThincValue::DocsInput,
            &ctx,
            false,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert_eq!(rep.param_max_abs_diffs.len(), 4);

        let hub = builtin_registry_hub().unwrap();
        let cfg = Config::from_str(
            r#"
[model]
@architectures = "spacy.EntityLinker.v2"
nO = 4

[model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 8

[generate_candidates]
@misc = "spacy.CandidateBatchGenerator.v1"

[create_kb]
@misc = "spacy.EmptyKB.v1"
entity_vector_length = 4
"#,
        )
        .unwrap();
        let resolved_m =
            resolve_model_from_section(cfg.get_section("model").unwrap(), &hub).unwrap();
        assert_eq!(resolved_m.get_attr_bool("include_span_maker"), Some(true));
        let cand_gen = resolve_candidate_generator_from_section(
            cfg.get_section("generate_candidates").unwrap(),
            &hub,
        )
        .unwrap();
        assert!(matches!(cand_gen, CandidateGenerator::DefaultBatch));
        let kb_f =
            resolve_kb_factory_from_section(cfg.get_section("create_kb").unwrap(), &hub).unwrap();
        assert_eq!(
            kb_f,
            KbFactory::EmptyV1 {
                entity_vector_length: 4
            }
        );
    }
}
