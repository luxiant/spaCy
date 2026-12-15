//! Upstream transformer pipeline components ([`Transformer`], [`CuratedTransformer`]),
//! two-stage [`TrfListenerChannel`], and explicit listener wiring ([`connect_transformer_listeners`])
//! (`DQ-298`, `DQ-299`, `DQ-302`, `DQ-303`).

pub mod curated;
pub mod listener_channel;
pub mod transformer;

use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::pipeline::{
    DependencyParser, EditTreeLemmatizer, EntityLinker, EntityRecognizer, Morphologizer, Senter,
    SpanCategorizer, Tagger, TextCategorizer, Tok2Vec, TrainablePipe,
};
use spacy_ml::thinc::model::Model;

use crate::architectures::find_trf_listeners;

pub use curated::{
    CuratedTransformer, DEFAULT_CURATED_BATCH_SIZE, DEFAULT_CURATED_STRIDE, DEFAULT_CURATED_WINDOW,
    build_default_offline_curated_transformer, curated_transformer_factory_meta,
    transformer_data_to_doc_output, validate_curated_strided_params,
};
pub use listener_channel::{
    CollectedListenerGrads, TrfListenerCache, TrfListenerChannel, compute_trf_batch_id,
};
pub use transformer::{
    AnnotationSetter, AnnotationSetterFn, DEFAULT_MAX_BATCH_ITEMS, NULL_ANNOTATION_SETTER_FACTORY,
    Transformer, batch_by_length, build_default_offline_transformer, transformer_factory_meta,
};

// DD:DQ-303 — Implement explicit global-singleton-free connect_transformer_listeners and connect_transformer_listeners_with binding helper.

fn builtin_pipe_model_ref(pipe: &dyn Pipe) -> Option<&Model> {
    let any = pipe.as_any();
    if let Some(p) = any.downcast_ref::<Tagger>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Morphologizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Senter>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<TextCategorizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<SpanCategorizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EditTreeLemmatizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<DependencyParser>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityRecognizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityLinker>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Tok2Vec>() {
        return Some(p.model());
    }
    None
}

fn builtin_pipe_model_mut(pipe: &mut dyn Pipe) -> Option<&mut Model> {
    let tid = pipe.as_any().type_id();
    let any = pipe.as_any_mut();
    if tid == std::any::TypeId::of::<Tagger>() {
        return any.downcast_mut::<Tagger>().map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<Morphologizer>() {
        return any
            .downcast_mut::<Morphologizer>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<Senter>() {
        return any.downcast_mut::<Senter>().map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<TextCategorizer>() {
        return any
            .downcast_mut::<TextCategorizer>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<SpanCategorizer>() {
        return any
            .downcast_mut::<SpanCategorizer>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<EditTreeLemmatizer>() {
        return any
            .downcast_mut::<EditTreeLemmatizer>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<DependencyParser>() {
        return any
            .downcast_mut::<DependencyParser>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<EntityRecognizer>() {
        return any
            .downcast_mut::<EntityRecognizer>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<EntityLinker>() {
        return any
            .downcast_mut::<EntityLinker>()
            .map(TrainablePipe::model_mut);
    }
    if tid == std::any::TypeId::of::<Tok2Vec>() {
        return any.downcast_mut::<Tok2Vec>().map(TrainablePipe::model_mut);
    }
    None
}

/// Connect all downstream transformer listener channels inside `nlp` to their matching upstream
/// [`Transformer`] or [`CuratedTransformer`] components, returning the number of connected
/// listeners (`DQ-303`).
///
/// - `upstream == "*"` matches the single upstream `Transformer`/`CuratedTransformer` in `nlp`
///   and fails with `E954` if zero or multiple upstream transformer components exist.
/// - An explicit `upstream` name matches the named component and fails with `E954` if missing
///   or not a transformer component.
pub fn connect_transformer_listeners(nlp: &mut Language) -> Result<usize> {
    connect_transformer_listeners_with(nlp, |_| None)
}

/// Connect all downstream transformer listener channels inside `nlp` — including listeners owned
/// by external satellite components resolved via `extra_model_ref` — returning the number of
/// connected listeners (`DQ-303`).
pub fn connect_transformer_listeners_with<F>(
    nlp: &mut Language,
    mut extra_model_ref: F,
) -> Result<usize>
where
    F: for<'p> FnMut(&'p dyn Pipe) -> Option<&'p Model>,
{
    let pipe_names: Vec<String> = nlp
        .component_names()
        .into_iter()
        .map(str::to_string)
        .collect();

    let mut upstreams: Vec<(String, usize)> = Vec::new();
    let mut bindings: Vec<(String, Vec<usize>, String, TrfListenerChannel)> = Vec::new();

    for comp_name in &pipe_names {
        let pipe = nlp.get_pipe(comp_name)?;
        if let Some(trf) = pipe.as_any().downcast_ref::<Transformer>() {
            upstreams.push((comp_name.clone(), trf.hidden_size()));
        } else if let Some(ctrf) = pipe.as_any().downcast_ref::<CuratedTransformer>() {
            upstreams.push((comp_name.clone(), ctrf.hidden_size()));
        }
        if let Some(model) = builtin_pipe_model_ref(pipe).or_else(|| extra_model_ref(pipe)) {
            for (path, upstream_name, channel) in find_trf_listeners(model) {
                bindings.push((comp_name.clone(), path, upstream_name, channel));
            }
        }
    }

    // Clear stale listener registrations on every upstream transformer first.
    for (up_name, _) in &upstreams {
        let pipe = nlp.get_pipe_mut(up_name)?;
        if let Some(trf) = pipe.as_any_mut().downcast_mut::<Transformer>() {
            trf.clear_listeners();
        } else if let Some(ctrf) = pipe.as_any_mut().downcast_mut::<CuratedTransformer>() {
            ctrf.clear_listeners();
        }
    }

    let mut connected_count = 0usize;
    for (comp_name, node_path, upstream_name, channel) in bindings {
        let (target_name, hidden_size) = if upstream_name == "*" {
            match upstreams.len() {
                0 => {
                    return Err(SpacyError::domain(
                        "E954",
                        format!(
                            "Component '{comp_name}' has a transformer listener (upstream='*'), but no Transformer or CuratedTransformer component exists in the pipeline."
                        ),
                    ));
                }
                1 => upstreams[0].clone(),
                n => {
                    return Err(SpacyError::domain(
                        "E954",
                        format!(
                            "Component '{comp_name}' has an ambiguous transformer listener (upstream='*') with {n} upstream transformer components; specify an explicit upstream name."
                        ),
                    ));
                }
            }
        } else {
            upstreams
                .iter()
                .find(|(name, _)| name == &upstream_name)
                .cloned()
                .ok_or_else(|| {
                    SpacyError::domain(
                        "E954",
                        format!(
                            "Component '{comp_name}' has a transformer listener targeting upstream '{upstream_name}', which does not exist or is not a Transformer/CuratedTransformer."
                        ),
                    )
                })?
        };

        // Propagate upstream hidden width into unset listener nO dimension if mutable model access is available.
        if let Ok(comp_pipe) = nlp.get_pipe_mut(&comp_name)
            && let Some(model) = builtin_pipe_model_mut(comp_pipe)
            && let Some(node) = model.node_at_path_mut(&node_path)
            && node.maybe_get_dim("nO").is_none()
        {
            node.set_dim("nO", hidden_size, true)?;
        }

        channel.set_connected(true)?;
        let up_pipe = nlp.get_pipe_mut(&target_name)?;
        if let Some(trf) = up_pipe.as_any_mut().downcast_mut::<Transformer>() {
            trf.add_listener(channel);
        } else if let Some(ctrf) = up_pipe.as_any_mut().downcast_mut::<CuratedTransformer>() {
            ctrf.add_listener(channel);
        }
        connected_count += 1;
    }

    Ok(connected_count)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;
    use std::sync::Arc;

    use spacy_core::tokens::doc::Doc;
    use spacy_infra::config::{ConfigSection, ConfigValue, ResolvedSection};
    use spacy_language::language::PipePosition;
    use spacy_language::pipeline::{FactoryMeta, Pipe};
    use spacy_ml::thinc::model::{Model, ModelContext, ThincValue};
    use spacy_tensor::{CpuOps, Floats2d};
    use spacy_training::example::Example;
    use spacy_training::optimizer::{AdamConfig, Optimizer};
    use spacy_training::schedule::FloatSchedule;
    use spacy_training::traits::TrainableComponent;

    use crate::architectures::{
        WithStridedSpansSpec, build_last_transformer_layer_listener_v1,
        build_scalar_weighting_listener_v1, build_transformer_listener_v1, find_trf_listeners,
    };
    use crate::backend::{TrfAdamWConfig, TrfDevice};
    use crate::encoders::{EncoderArchitecture, EncoderConfig, EncoderLoader};
    use crate::extensions::TrfDocExt;
    use crate::pooling::PoolingKind;
    use crate::registry::{GRADUAL_UNFREEZING_CALLBACK, transformers_registry_hub};
    use crate::span_getters::SpanGetter;
    use crate::tokenization::SubwordTokenizer;

    fn tiny_vocab_tokenizer() -> SubwordTokenizer {
        SubwordTokenizer::from_wordpiece_vocab(
            &[
                "[PAD]",
                "[UNK]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "hello",
                "world",
                "rust",
                "spacy",
                "transformer",
                "test",
                "quick",
                "fox",
                "a",
                "b",
                "c",
            ],
            "[UNK]",
        )
        .unwrap()
    }

    fn tiny_backbone(
        arch: EncoderArchitecture,
        num_layers: usize,
    ) -> crate::encoders::EncoderBackbone {
        let mut cfg = match arch {
            EncoderArchitecture::Bert => EncoderConfig::bert(16, 8, num_layers, 2, 16),
            EncoderArchitecture::Roberta
            | EncoderArchitecture::XlmRoberta
            | EncoderArchitecture::Camembert => {
                EncoderConfig::roberta_family(arch, 16, 8, num_layers, 2, 16)
            }
            EncoderArchitecture::Albert => EncoderConfig::albert(16, 4, 8, num_layers, 1, 2),
        };
        cfg.hidden_dropout_prob = 0.0;
        cfg.attention_probs_dropout_prob = 0.0;
        EncoderLoader::from_config_random(cfg, 42, TrfDevice::Cpu).unwrap()
    }

    fn predict_listener(model: &Model, ops: &CpuOps, docs: &[Doc]) -> Result<Vec<Floats2d>> {
        let ctx = ModelContext::new(ops, docs, false);
        model
            .predict(ThincValue::DocsInput, &ctx)?
            .into_floats2d_list()
    }

    fn begin_update_listener(
        model: &Model,
        ops: &CpuOps,
        docs: &[Doc],
    ) -> Result<(Vec<Floats2d>, spacy_ml::thinc::model::Backprop)> {
        let ctx = ModelContext::new(ops, docs, true);
        let (val, bp) = model.begin_update(ThincValue::DocsInput, &ctx)?;
        Ok((val.into_floats2d_list()?, bp))
    }

    #[test]
    fn transformer_predict_validation_serialization_and_custom_rejection() {
        let nlp = crate::blank("xx").unwrap();
        let vocab = Arc::clone(nlp.vocab());
        let backbone = tiny_backbone(EncoderArchitecture::Bert, 2);
        let tok = tiny_vocab_tokenizer();

        // max_batch_items == 0 is rejected
        let base_trf = Transformer::new(
            Arc::clone(&vocab),
            tok.clone(),
            backbone.clone(),
            SpanGetter::DocSpans,
            "transformer",
        )
        .unwrap();
        assert!(base_trf.with_max_batch_items(0).is_err());

        // Small max_batch_items forces batch_by_length chunking
        let trf = Transformer::new(
            Arc::clone(&vocab),
            tok,
            backbone,
            SpanGetter::DocSpans,
            "transformer",
        )
        .unwrap()
        .with_max_batch_items(8)
        .unwrap();

        let doc1 = nlp.make_doc("hello world").unwrap();
        let doc2 = nlp.make_doc("rust spacy transformer").unwrap();
        let empty_doc = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();

        let mut docs = vec![doc1.clone(), doc2.clone(), empty_doc.clone()];
        let batch = trf.predict(&docs).unwrap();
        trf.set_annotations(&mut docs, &batch).unwrap();

        let td0 = docs[0].trf_data().unwrap().unwrap();
        assert!(!td0.model_output.is_empty());
        assert_eq!(td0.width().unwrap(), 8);
        let td1 = docs[1].trf_data().unwrap().unwrap();
        assert_eq!(td1.width().unwrap(), 8);
        let td2 = docs[2].trf_data().unwrap().unwrap();
        assert!(td2.model_output.is_empty());

        // Bytes and disk round-trip with 5-item exclude
        let bytes = trf.to_bytes(&[]).unwrap();
        let mut restored = Transformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Bert, 2),
            SpanGetter::DocSpans,
            "transformer",
        )
        .unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        let mut re_docs = vec![doc1.clone(), doc2.clone(), empty_doc.clone()];
        let re_batch = restored.predict(&re_docs).unwrap();
        restored.set_annotations(&mut re_docs, &re_batch).unwrap();
        assert_eq!(
            docs[0]
                .trf_data()
                .unwrap()
                .unwrap()
                .model_output
                .last_hidden_state
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap(),
            re_docs[0]
                .trf_data()
                .unwrap()
                .unwrap()
                .model_output
                .last_hidden_state
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap(),
        );

        // Partial exclude ("model") preserves existing model weights
        let before_w = restored
            .backbone()
            .eval_params()
            .get("embeddings.word_embeddings.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let no_model_bytes = trf.to_bytes(&["model"]).unwrap();
        restored.from_bytes(&no_model_bytes, &["model"]).unwrap();
        let after_w = restored
            .backbone()
            .eval_params()
            .get("embeddings.word_embeddings.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(before_w, after_w);

        // Custom SpanGetter serialization is strictly rejected
        let custom_trf = Transformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Bert, 1),
            SpanGetter::Custom(Arc::new(|docs: &[Doc]| {
                SpanGetter::DocSpans.get_spans(docs)
            })),
            "transformer",
        )
        .unwrap();
        assert!(matches!(
            custom_trf.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));
    }

    #[test]
    fn curated_transformer_all_layers_whitespace_and_with_strided_spans_validation() {
        // WithStridedSpans validation (window / 2 <= stride <= window)
        assert!(WithStridedSpansSpec::new(128, 96, 384).is_ok());
        assert!(WithStridedSpansSpec::new(128, 64, 384).is_ok());
        assert!(WithStridedSpansSpec::new(128, 63, 384).is_err());
        assert!(WithStridedSpansSpec::new(128, 129, 384).is_err());
        assert!(WithStridedSpansSpec::new(128, 96, 0).is_err());

        let nlp = crate::blank("xx").unwrap();
        let vocab = Arc::clone(nlp.vocab());
        let ctrf = CuratedTransformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Roberta, 2),
            "curated_transformer",
        )
        .unwrap()
        .with_strided_spans(8, 6, 16)
        .unwrap()
        .with_all_layer_outputs(true);

        let doc = nlp.make_doc("hello world rust").unwrap();
        let ws_doc = Doc::from_words(Arc::clone(&vocab), &["   ", "\t"], None).unwrap();
        let mut docs = vec![doc, ws_doc];
        let batch = ctrf.predict(&docs).unwrap();
        ctrf.set_annotations(&mut docs, &batch).unwrap();

        let td = docs[0].trf_data().unwrap().unwrap();
        // 2 layers + embedding layer = 3 hidden states
        assert_eq!(td.model_output.hidden_states.len(), 3);
        let ws_td = docs[1].trf_data().unwrap().unwrap();
        assert!(ws_td.model_output.is_empty());

        // Disk serialization round-trip
        let tmp_dir =
            std::env::temp_dir().join(format!("spacy_trf_curated_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        ctrf.to_disk(&tmp_dir, &[]).unwrap();
        let mut reloaded = CuratedTransformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Roberta, 2),
            "curated_transformer",
        )
        .unwrap();
        reloaded.from_disk(&tmp_dir, &[]).unwrap();
        assert!(reloaded.all_layer_outputs());
        assert_eq!(reloaded.window(), 8);
        assert_eq!(reloaded.stride(), 6);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn listener_strict_e203_scalar_weighting_and_two_stage_backprop_with_frozen_and_lr_sync() {
        let ops = CpuOps::new();
        let nlp = crate::blank("xx").unwrap();
        let vocab = Arc::clone(nlp.vocab());
        let doc = nlp.make_doc("hello world").unwrap();
        let empty_doc = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();

        // Decision 5-A: TransformerListener strictly rejects missing doc._.trf_data with E203
        // on BOTH inference (forward) and training (begin_update) for non-empty Docs,
        // while allowing (0, width) for empty Docs.
        let listener = build_transformer_listener_v1(PoolingKind::ReduceMean, 1.0, "*", Some(8));
        let err_pred = predict_listener(&listener, &ops, std::slice::from_ref(&doc));
        assert!(matches!(
            err_pred,
            Err(SpacyError::Domain { code: "E203", .. })
        ));
        let err_train = begin_update_listener(&listener, &ops, std::slice::from_ref(&doc));
        assert!(matches!(
            err_train,
            Err(SpacyError::Domain { code: "E203", .. })
        ));
        let empty_out =
            predict_listener(&listener, &ops, std::slice::from_ref(&empty_doc)).unwrap();
        assert_eq!(empty_out.len(), 1);
        assert_eq!(empty_out[0].shape(), [0, 8]);

        // Two-stage fine-tuning with CuratedTransformer + ScalarWeightingListener (Decision 4-A)
        let mut ctrf = CuratedTransformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Bert, 2),
            "curated_transformer",
        )
        .unwrap()
        .with_all_layer_outputs(true)
        .with_frozen(false);
        // Empty initialize examples rejected with E923; non-empty succeeds
        assert!(matches!(
            ctrf.initialize(&[], None, 11),
            Err(SpacyError::Domain { code: "E923", .. })
        ));
        let ex = Example::new(doc.clone(), doc.clone()).unwrap();
        ctrf.initialize(std::slice::from_ref(&ex), None, 11)
            .unwrap();

        let mut sw_listener =
            build_scalar_weighting_listener_v1(Some(8), 3, 0.0, PoolingKind::ReduceMean, "*", 1.0)
                .unwrap();
        let mut last_listener =
            build_last_transformer_layer_listener_v1(Some(8), PoolingKind::ReduceMean, "*", 1.0);

        // Connect channels directly to ctrf via find_trf_listeners
        for (_, _, chan) in find_trf_listeners(&sw_listener) {
            chan.set_connected(true).unwrap();
            ctrf.add_listener(chan);
        }
        for (_, _, chan) in find_trf_listeners(&last_listener) {
            chan.set_connected(true).unwrap();
            ctrf.add_listener(chan);
        }

        let w_before = ctrf
            .backbone()
            .eval_params()
            .get("encoder.layer.1.output.dense.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();

        let active = ctrf
            .begin_batch(std::slice::from_ref(&ex), 0.0, 99)
            .unwrap();
        assert!(active);

        // Both listeners consume cached multi-layer batch and push VJP gradients back
        let (sw_out, sw_bp) =
            begin_update_listener(&sw_listener, &ops, std::slice::from_ref(&doc)).unwrap();
        let d_sw = vec![
            Floats2d::from_vec(
                sw_out[0].nrows(),
                sw_out[0].ncols(),
                vec![0.1_f32; sw_out[0].nrows() * sw_out[0].ncols()],
            )
            .unwrap(),
        ];
        let _ = sw_bp
            .apply(ThincValue::Floats2dList(d_sw), &mut sw_listener, &ops)
            .unwrap();

        let (last_out, last_bp) =
            begin_update_listener(&last_listener, &ops, std::slice::from_ref(&doc)).unwrap();
        let d_last = vec![
            Floats2d::from_vec(
                last_out[0].nrows(),
                last_out[0].ncols(),
                vec![-0.05_f32; last_out[0].nrows() * last_out[0].ncols()],
            )
            .unwrap(),
        ];
        let _ = last_bp
            .apply(ThincValue::Floats2dList(d_last), &mut last_listener, &ops)
            .unwrap();

        // Decision 4-A: Optimizer LR sync updates encoder weights when no explicit FloatSchedule is set
        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(1e-2).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        let mut losses = BTreeMap::new();
        ctrf.finish_batch(Some(&mut opt), Some(&mut losses))
            .unwrap();
        let w_after = ctrf
            .backbone()
            .eval_params()
            .get("encoder.layer.1.output.dense.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let diff: f32 = w_before
            .iter()
            .zip(w_after.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 1e-6,
            "expected encoder weights to update after 2-stage VJP, diff={diff}"
        );

        // Explicit FloatSchedule takes precedence over Optimizer LR (Decision 4-A)
        let sched = FloatSchedule::constant(0.0).unwrap();
        let zero_lr_opt = crate::backend::TrfAdamW::new(TrfAdamWConfig::default())
            .unwrap()
            .with_lr_schedule(sched);
        assert!(zero_lr_opt.has_lr_schedule());
        *ctrf.optimizer_mut() = zero_lr_opt;
        let w_before_zero_lr = ctrf
            .backbone()
            .eval_params()
            .get("encoder.layer.1.output.dense.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert!(
            ctrf.begin_batch(std::slice::from_ref(&ex), 0.0, 100)
                .unwrap()
        );
        let (last_out2, last_bp2) =
            begin_update_listener(&last_listener, &ops, std::slice::from_ref(&doc)).unwrap();
        let d_last2 = vec![
            Floats2d::from_vec(
                last_out2[0].nrows(),
                last_out2[0].ncols(),
                vec![0.2_f32; last_out2[0].nrows() * last_out2[0].ncols()],
            )
            .unwrap(),
        ];
        let _ = last_bp2
            .apply(ThincValue::Floats2dList(d_last2), &mut last_listener, &ops)
            .unwrap();
        ctrf.finish_batch(Some(&mut opt), None).unwrap();
        let w_after_zero_lr = ctrf
            .backbone()
            .eval_params()
            .get("encoder.layer.1.output.dense.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(w_before_zero_lr, w_after_zero_lr);

        // Frozen CuratedTransformer does not mutate weights
        ctrf.set_frozen(true);
        *ctrf.optimizer_mut() = crate::backend::TrfAdamW::new(TrfAdamWConfig::default()).unwrap();
        assert!(
            ctrf.begin_batch(std::slice::from_ref(&ex), 0.0, 101)
                .unwrap()
        );
        ctrf.finish_batch(Some(&mut opt), None).unwrap();
        let w_after_frozen = ctrf
            .backbone()
            .eval_params()
            .get("encoder.layer.1.output.dense.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(w_after_zero_lr, w_after_frozen);

        // ScalarWeightingListener rejects single-layer data with SpacyError::Tensor
        let single_ctrf = CuratedTransformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Bert, 2),
            "single_ctrf",
        )
        .unwrap()
        .with_all_layer_outputs(false);
        let mut single_docs = vec![doc.clone()];
        let sb = single_ctrf.predict(&single_docs).unwrap();
        single_ctrf.set_annotations(&mut single_docs, &sb).unwrap();
        let sw_single_err = predict_listener(&sw_listener, &ops, &single_docs);
        assert!(matches!(sw_single_err, Err(SpacyError::Tensor(_))));

        // Gradual unfreezing callback rejects mixing "*" with specific pipe names
        let hub = transformers_registry_hub().unwrap();
        let mut bad_cb_sec = ConfigSection::new();
        let mut steps_sec = ConfigSection::new();
        steps_sec.insert("*", ConfigValue::Int(10));
        steps_sec.insert("curated_transformer", ConfigValue::Int(20));
        bad_cb_sec.insert("target_pipes", ConfigValue::Section(steps_sec));
        assert!(matches!(
            hub.resolve(
                "callbacks",
                GRADUAL_UNFREEZING_CALLBACK,
                ResolvedSection::from_config_section(bad_cb_sec),
            ),
            Err(SpacyError::Config(_))
        ));
    }

    #[test]
    fn connect_transformer_listeners_matches_wildcard_explicit_and_rejects_ambiguous() {
        let mut nlp = crate::blank("xx").unwrap();
        let vocab = Arc::clone(nlp.vocab());
        let trf1 = Transformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Bert, 1),
            SpanGetter::DocSpans,
            "trf_a",
        )
        .unwrap();
        let trf2 = Transformer::new(
            Arc::clone(&vocab),
            tiny_vocab_tokenizer(),
            tiny_backbone(EncoderArchitecture::Bert, 1),
            SpanGetter::DocSpans,
            "trf_b",
        )
        .unwrap();

        struct DummyDownstream {
            name: String,
            model: Model,
        }
        impl Pipe for DummyDownstream {
            fn name(&self) -> &str {
                &self.name
            }
            fn call(&self, _doc: &mut Doc) -> Result<()> {
                Ok(())
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        // Single upstream + wildcard "*" connects cleanly
        nlp.add_pipe_instance(
            "trf_a",
            Box::new(trf1),
            transformer_factory_meta(),
            PipePosition::Last,
        )
        .unwrap();
        let m_wild = build_transformer_listener_v1(PoolingKind::ReduceMean, 1.0, "*", None);
        nlp.add_pipe_instance(
            "down_wild",
            Box::new(DummyDownstream {
                name: String::from("down_wild"),
                model: m_wild,
            }),
            FactoryMeta::new("dummy_down"),
            PipePosition::Last,
        )
        .unwrap();
        let count = connect_transformer_listeners_with(&mut nlp, |pipe| {
            pipe.as_any()
                .downcast_ref::<DummyDownstream>()
                .map(|d| &d.model)
        })
        .unwrap();
        assert_eq!(count, 1);

        // Adding second upstream makes wildcard "*" ambiguous -> E954
        nlp.add_pipe_instance(
            "trf_b",
            Box::new(trf2),
            transformer_factory_meta(),
            PipePosition::Last,
        )
        .unwrap();
        let amb = connect_transformer_listeners_with(&mut nlp, |pipe| {
            pipe.as_any()
                .downcast_ref::<DummyDownstream>()
                .map(|d| &d.model)
        });
        assert!(matches!(amb, Err(SpacyError::Domain { code: "E954", .. })));

        // Explicit upstream name succeeds even with two upstream transformers
        let _ = nlp.remove_pipe("down_wild").unwrap();
        let m_exp = build_transformer_listener_v1(PoolingKind::ReduceMean, 1.0, "trf_b", Some(8));
        nlp.add_pipe_instance(
            "down_exp",
            Box::new(DummyDownstream {
                name: String::from("down_exp"),
                model: m_exp,
            }),
            FactoryMeta::new("dummy_down"),
            PipePosition::Last,
        )
        .unwrap();
        let count2 = connect_transformer_listeners_with(&mut nlp, |pipe| {
            pipe.as_any()
                .downcast_ref::<DummyDownstream>()
                .map(|d| &d.model)
        })
        .unwrap();
        assert_eq!(count2, 1);
    }
}
