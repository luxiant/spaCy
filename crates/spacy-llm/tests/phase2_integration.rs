//! Tier 1 always-on offline integration suite for `sat-llm-2` covering all 9 standard domain LLM
//! task families (`NER` v1–v3, `SpanCat` v1–v3, `TextCat` v1–v3, `Lemma` v1, `REL` v1,
//! `EntityLinker` v1, `Sentiment` v1, `Summarization` v1, `Translation` v1), 16 verbatim `.jinja`
//! templates, 6 `Vocab` extensions & `LlmDocExt`, `DocBin(store_user_data = true)`, `KnowledgeBase`
//! & `ScorablePipe` evaluation, multi-stage pipelines + `spacy-displacy`, `std::thread::scope`
//! determinism, and `--features rest` local mock TCP HTTP E2E (`DQ-341`, `DQ-342`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use spacy_core::tokens::doc::{AlignmentMode, Doc, SetEntsDefault};
use spacy_core::tokens::serialize::{DEFAULT_DOCBIN_ATTRS, DocBin};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::{ExtValue, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy_infra::config::Config;
use spacy_infra::error::SpacyError;
use spacy_language::pipeline::Pipe;
use spacy_rules::kb::{InMemoryLookupKB, KnowledgeBase};
use spacy_training::example::Example;
use spacy_training::scorer::ScoreValue;
use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt, ScorablePipe};

use spacy_llm::{
    BUILTIN_TEMPLATE_NAMES, CandidateSelector, DEFAULT_LLM_EXTENSION_NAMES,
    DEFAULT_NER_TEMPLATE_V3, DEFAULT_RAW_FIELD, DEFAULT_REL_FIELD, DEFAULT_SENTIMENT_FIELD,
    DEFAULT_SPANS_KEY, DEFAULT_SUMMARIZATION_FIELD, DEFAULT_TRANSLATION_FIELD, ENTITY_LINKER_NIL,
    EntityCandidate, EntityLinkerShardReducer, EntityLinkerTask, FewShotExample,
    KbCandidateSelector, KbFileLoader, KbLoader, KbObjectLoader, LLMWrapper, LemmaShardReducer,
    LemmaTask, LlmCache, LlmCacheConfig, LlmDocExt, LlmIoRecord, LlmTask, MockBackend,
    NerShardReducer, NerTask, NerVersion, NormalizerKind, PromptTemplate,
    RegisteredCandidateSelector, RegisteredEntityDescReader, RegisteredLlmScorer, RelShardReducer,
    RelTask, RelationItem, SentimentShardReducer, SentimentTask, ShardMapperKind, ShardSpan,
    SpanCatShardReducer, SpanCatTask, SpanCatVersion, SpanLabelCheckKind, SpanParsingMode,
    SpanReason, SpanTaskCore, SummarizationShardReducer, SummarizationTask, TaskResponseParser,
    TextCatShardReducer, TextCatTask, TextCatVersion, TranslationShardReducer, TranslationTask,
    ensure_llm_extensions, from_config, llm_dispatch_registry, llm_registry_hub, load_from_disk,
    read_entity_descriptions_csv, register_llm_extensions, score_lemmas,
};

// DD:DQ-341 — Tier 1 offline integration verification for all 9 standard domain tasks, 16 templates, extensions/DocBin, scoring, multi-stage pipelines, displacy, threads, and mock HTTP.
// DD:DQ-342 — Verify spacy-displacy dev-dependency visualization linkage without adding external crates or modifying core crates.

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spacy_llm_phase2_test_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn all_phase2_public_types_are_send_and_sync() {
    assert_send_sync::<SpanReason>();
    assert_send_sync::<SpanParsingMode>();
    assert_send_sync::<SpanLabelCheckKind>();
    assert_send_sync::<SpanTaskCore>();
    assert_send_sync::<NerVersion>();
    assert_send_sync::<NerShardReducer>();
    assert_send_sync::<NerTask>();
    assert_send_sync::<SpanCatVersion>();
    assert_send_sync::<SpanCatShardReducer>();
    assert_send_sync::<SpanCatTask>();
    assert_send_sync::<TextCatVersion>();
    assert_send_sync::<TextCatShardReducer>();
    assert_send_sync::<TextCatTask>();
    assert_send_sync::<LemmaShardReducer>();
    assert_send_sync::<LemmaTask>();
    assert_send_sync::<RelationItem>();
    assert_send_sync::<RelShardReducer>();
    assert_send_sync::<RelTask>();
    assert_send_sync::<EntityCandidate>();
    assert_send_sync::<KbFileLoader>();
    assert_send_sync::<KbObjectLoader>();
    assert_send_sync::<KbCandidateSelector>();
    assert_send_sync::<EntityLinkerShardReducer>();
    assert_send_sync::<EntityLinkerTask>();
    assert_send_sync::<SentimentShardReducer>();
    assert_send_sync::<SentimentTask>();
    assert_send_sync::<SummarizationShardReducer>();
    assert_send_sync::<SummarizationTask>();
    assert_send_sync::<TranslationShardReducer>();
    assert_send_sync::<TranslationTask>();
    assert_send_sync::<LlmIoRecord>();
    assert_send_sync::<RegisteredLlmScorer>();
    assert_send_sync::<RegisteredEntityDescReader>();
    assert_send_sync::<RegisteredCandidateSelector>();
}

#[test]
fn tier1_core_four_tasks_ner_spancat_textcat_lemma_full_lifecycle() {
    assert_eq!(BUILTIN_TEMPLATE_NAMES.len(), 16);

    let vocab = Arc::new(Vocab::new());

    // -----------------------------------------------------------------------
    // 1. NER v1, v2, v3 (CoT), filter_spans, E187, exclude round-trip, scoring
    // -----------------------------------------------------------------------
    let mut ner_v1 = NerTask::new_default(
        NerVersion::V1,
        vec![String::from("PERSON"), String::from("ORG")],
    )
    .unwrap();
    let e187 = ner_v1.add_label("   ", None).unwrap_err();
    assert_eq!(e187.code(), Some("E187"));

    // Custom non-serializable parser fails serialization explicitly
    let non_ser_ner = NerTask::new(
        NerVersion::V1,
        PromptTemplate::from_str(DEFAULT_NER_TEMPLATE_V3).unwrap(),
        vec![String::from("PERSON")],
        BTreeMap::new(),
        Vec::new(),
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::custom(|_, r| Ok(r.to_vec())),
        AlignmentMode::Contract,
        false,
        false,
        None,
    )
    .unwrap();
    assert!(!non_ser_ner.is_serializable());
    assert!(matches!(
        non_ser_ner.to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));

    // NER v2 with label definitions, few-shot LabelCheck filtering, overlap resolution, and sharding
    let mut defs = BTreeMap::new();
    defs.insert(
        String::from("PERSON"),
        String::from("Named human individual"),
    );
    defs.insert(String::from("ORG"), String::from("Organization or company"));
    let mut ex_ents = BTreeMap::new();
    ex_ents.insert(
        String::from("PERSON"),
        ExtValue::Array(vec![ExtValue::String(String::from("Ada"))]),
    );
    ex_ents.insert(
        String::from("UNDECLARED"),
        ExtValue::Array(vec![ExtValue::String(String::from("Noise"))]),
    );
    let ner_ex = FewShotExample::new()
        .with_field("text", ExtValue::String(String::from("Ada led Noise.")))
        .with_field("entities", ExtValue::Map(ex_ents));

    let ner_v2 = NerTask::new(
        NerVersion::V2,
        PromptTemplate::from_str(spacy_llm::DEFAULT_NER_TEMPLATE_V2).unwrap(),
        vec![String::from("PERSON"), String::from("ORG")],
        defs,
        vec![ner_ex],
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.NER.v2"),
        AlignmentMode::Contract,
        false,
        false,
        None,
    )
    .unwrap();
    let doc = Doc::from_words(
        Arc::clone(&vocab),
        &["Ada", "Lovelace", "worked", "at", "Acme", "Corp"],
        None,
    )
    .unwrap();
    let prompts_v2 = ner_v2
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let p_text = prompts_v2[0].prompts[0].as_plain_text();
    assert!(p_text.contains("Named human individual"));
    assert!(p_text.contains("Ada"));
    assert!(!p_text.contains("UNDECLARED"));

    // Overlapping candidates ("Ada" vs "Ada Lovelace") + malformed line + unregistered label
    let mut doc_v2 = doc.clone();
    let doc_v2_len = doc_v2.len();
    ner_v2
        .parse_responses(
            std::slice::from_mut(&mut doc_v2),
            &[vec![ShardSpan::new(0, doc_v2_len)]],
            &[vec![String::from(
                "PERSON: Ada, Ada Lovelace\nORG: Acme Corp\nBOGUS: missing\nNOT_A_VALID_LINE",
            )]],
        )
        .unwrap();
    let ents_v2 = doc_v2.ents();
    assert_eq!(ents_v2.len(), 2);
    assert_eq!(ents_v2[0].text(), "Ada Lovelace");
    assert_eq!(ents_v2[0].label_().unwrap().as_ref(), "PERSON");
    assert_eq!(ents_v2[1].text(), "Acme Corp");
    assert_eq!(ents_v2[1].label_().unwrap().as_ref(), "ORG");

    // NER v3 CoT (with LabelCheckCoT, description, and multi-shard merging)
    let cot_ex = FewShotExample::new()
        .with_field("text", ExtValue::String(String::from("Alan met Beta")))
        .with_field(
            "spans",
            ExtValue::Array(vec![
                SpanReason::new("Alan", true, "PERSON", "person name").to_ext_value(),
                SpanReason::new("met", false, "==NONE==", "verb").to_ext_value(),
                SpanReason::new("Beta", true, "UNDECLARED", "filtered out").to_ext_value(),
            ]),
        );
    let ner_v3 = NerTask::new(
        NerVersion::V3,
        PromptTemplate::from_str(DEFAULT_NER_TEMPLATE_V3).unwrap(),
        vec![String::from("PERSON"), String::from("ORG")],
        BTreeMap::new(),
        vec![cot_ex],
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.NER.v3"),
        AlignmentMode::Contract,
        false,
        false,
        Some(String::from("Extract people and organizations.")),
    )
    .unwrap();
    let prompts_v3 = ner_v3
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let p3 = prompts_v3[0].prompts[0].as_plain_text();
    assert!(p3.contains("Extract people and organizations."));
    assert!(p3.contains("1. Alan | True | PERSON | person name"));
    assert!(!p3.contains("UNDECLARED"));

    // Multi-shard NER v3 parse + empty doc safety
    let mut doc_v3 = doc.clone();
    let empty_doc = Doc::from_words::<&str>(Arc::clone(&vocab), &[], None).unwrap();
    ner_v3
        .parse_responses(
            &mut [doc_v3.clone(), empty_doc.clone()],
            &[
                vec![ShardSpan::new(0, 3), ShardSpan::new(3, 6)],
                vec![ShardSpan::new(0, 0)],
            ],
            &[
                vec![
                    String::from(
                        "1. Ada Lovelace | True | PERSON | famous mathematician\n2. worked | False | ==NONE== | verb\nmalformed",
                    ),
                    String::from("1. Acme Corp | True | ORG | company name"),
                ],
                vec![String::new()],
            ],
        )
        .unwrap();
    ner_v3
        .parse_responses(
            std::slice::from_mut(&mut doc_v3),
            &[vec![ShardSpan::new(0, 3), ShardSpan::new(3, 6)]],
            &[vec![
                String::from("1. Ada Lovelace | True | PERSON | famous mathematician"),
                String::from("1. Acme Corp | True | ORG | company name"),
            ]],
        )
        .unwrap();
    assert_eq!(doc_v3.ents().len(), 2);
    assert_eq!(empty_doc.len(), 0);
    // Exclude serialization round-trip for NerTask
    let ner_bytes = ner_v3.to_bytes(&["examples"]).unwrap();
    let mut ner_restored = NerTask::new_default(NerVersion::V3, Vec::<String>::new()).unwrap();
    ner_restored.from_bytes(&ner_bytes, &["examples"]).unwrap();
    assert_eq!(ner_restored.labels(), vec!["ORG", "PERSON"]);
    assert!(ner_restored.span_core().labelled.core.examples.is_empty());

    // NER scoring
    let mut gold_ner = doc.clone();
    let per_id = vocab.strings().add("PERSON").unwrap();
    let org_id = vocab.strings().add("ORG").unwrap();
    gold_ner
        .set_ents(
            &[
                SpanRecord::with_label(0, 2, per_id),
                SpanRecord::with_label(4, 6, org_id),
            ],
            SetEntsDefault::Outside,
        )
        .unwrap();
    let ner_eg = Example::new(doc_v3, gold_ner).unwrap();
    let ner_scores = ner_v3.score(&[ner_eg]).unwrap();
    assert_eq!(ner_scores.get("ents_f"), Some(&ScoreValue::Scalar(1.0)));

    // -----------------------------------------------------------------------
    // 2. SpanCat v1~v3 (empty spans_key rejected, overlapping SpanGroup, scoring)
    // -----------------------------------------------------------------------
    let bad_sc = SpanCatTask::new(
        SpanCatVersion::V1,
        PromptTemplate::from_str(spacy_llm::DEFAULT_SPANCAT_TEMPLATE_V1).unwrap(),
        vec![String::from("PHRASE")],
        BTreeMap::new(),
        Vec::new(),
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.SpanCat.v1"),
        AlignmentMode::Contract,
        false,
        false,
        "   ",
        None,
    );
    assert!(matches!(bad_sc, Err(SpacyError::InvalidInput(_))));

    let spancat_v3 = SpanCatTask::new_default(
        SpanCatVersion::V3,
        vec![String::from("PERSON"), String::from("FULL_NAME")],
    )
    .unwrap();
    assert_eq!(spancat_v3.spans_key(), DEFAULT_SPANS_KEY);
    let _sc_prompts = spancat_v3
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let mut doc_sc = doc.clone();
    let doc_sc_len = doc_sc.len();
    spancat_v3
        .parse_responses(
            std::slice::from_mut(&mut doc_sc),
            &[vec![ShardSpan::new(0, doc_sc_len)]],
            &[vec![String::from(
                "1. Ada | True | PERSON | first name\n2. Ada Lovelace | True | FULL_NAME | full name",
            )]],
        )
        .unwrap();
    let sc_group = doc_sc.span_group(DEFAULT_SPANS_KEY).unwrap();
    assert_eq!(sc_group.len(), 2);
    assert!(sc_group.has_overlap());

    let mut gold_sc = doc.clone();
    let full_id = vocab.strings().add("FULL_NAME").unwrap();
    gold_sc
        .set_span_group(
            DEFAULT_SPANS_KEY,
            SpanGroup::with_spans(
                DEFAULT_SPANS_KEY,
                vec![
                    SpanRecord::with_label(0, 1, per_id),
                    SpanRecord::with_label(0, 2, full_id),
                ],
            ),
        )
        .unwrap();
    let sc_eg = Example::new(doc_sc, gold_sc).unwrap();
    let sc_scores = spancat_v3.score(&[sc_eg]).unwrap();
    assert_eq!(sc_scores.get("spans_sc_f"), Some(&ScoreValue::Scalar(1.0)));

    // -----------------------------------------------------------------------
    // 3. TextCat v1~v3 (binary promotion, exclusive, multi-label, weighted shards, scoring)
    // -----------------------------------------------------------------------
    let tc_bin = TextCatTask::new_default(TextCatVersion::V1, vec![String::from("SPAM")]).unwrap();
    assert!(tc_bin.use_binary());
    assert!(tc_bin.exclusive_classes());
    assert!(tc_bin.allow_none());

    let mut doc_bin = doc.clone();
    // 2 shards: shard 0 (len 2) -> POS (1.0), shard 1 (len 4) -> NEG (0.0) => 2/6 = 0.3333...
    tc_bin
        .parse_responses(
            std::slice::from_mut(&mut doc_bin),
            &[vec![ShardSpan::new(0, 2), ShardSpan::new(2, 6)]],
            &[vec![String::from("POS"), String::from("NEG")]],
        )
        .unwrap();
    let spam_score = *doc_bin.cats().get("SPAM").unwrap();
    assert!((spam_score - (2.0 / 6.0)).abs() < 1e-9);

    let tc_excl = TextCatTask::new(
        TextCatVersion::V3,
        PromptTemplate::from_str(spacy_llm::DEFAULT_TEXTCAT_TEMPLATE_V3).unwrap(),
        vec![String::from("TECH"), String::from("SPORTS")],
        BTreeMap::new(),
        Vec::new(),
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.TextCat.v3"),
        true,
        true,
        true,
    )
    .unwrap();
    let _tc_prompts = tc_excl
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let mut doc_excl = doc.clone();
    let doc_excl_len = doc_excl.len();
    // Returning multiple labels in exclusive mode safely resets to 0.0
    tc_excl
        .parse_responses(
            std::slice::from_mut(&mut doc_excl),
            &[vec![ShardSpan::new(0, doc_excl_len)]],
            &[vec![String::from("TECH, SPORTS")]],
        )
        .unwrap();
    assert_eq!(doc_excl.cats().get("TECH"), Some(&0.0));
    assert_eq!(doc_excl.cats().get("SPORTS"), Some(&0.0));

    // Valid single label + scoring
    tc_excl
        .parse_responses(
            std::slice::from_mut(&mut doc_excl),
            &[vec![ShardSpan::new(0, doc_excl_len)]],
            &[vec![String::from("TECH")]],
        )
        .unwrap();
    assert_eq!(doc_excl.cats().get("TECH"), Some(&1.0));
    let mut gold_tc = doc.clone();
    gold_tc.cats_mut().insert(String::from("TECH"), 1.0);
    gold_tc.cats_mut().insert(String::from("SPORTS"), 0.0);
    let tc_eg = Example::new(doc_excl, gold_tc).unwrap();
    let tc_scores = tc_excl.score(&[tc_eg]).unwrap();
    assert!(tc_scores.contains_key("cats_score"));

    // -----------------------------------------------------------------------
    // 4. Lemma v1 (TokenMut::set_lemma_str, mismatch recovery, LemmaScorer.v1)
    // -----------------------------------------------------------------------
    let lemma_task = LemmaTask::new_default().unwrap();
    let lem_doc = Doc::from_words(Arc::clone(&vocab), &["Dogs", "were", "running"], None).unwrap();
    let _lem_prompts = lemma_task
        .generate_prompts(std::slice::from_ref(&lem_doc), None)
        .unwrap();
    let mut pred_lem = lem_doc.clone();
    lemma_task
        .parse_responses(
            std::slice::from_mut(&mut pred_lem),
            &[vec![ShardSpan::new(0, 3)]],
            &[vec![String::from(
                "Lemmatized text:\n'''\nDogs: dog\nwere: be\nrunning: run\n'''",
            )]],
        )
        .unwrap();
    assert_eq!(pred_lem.get(0).unwrap().lemma_().unwrap().as_ref(), "dog");
    assert_eq!(pred_lem.get(1).unwrap().lemma_().unwrap().as_ref(), "be");
    assert_eq!(pred_lem.get(2).unwrap().lemma_().unwrap().as_ref(), "run");

    // Token count mismatch safely leaves lemmas unchanged without panicking
    let mut bad_lem = lem_doc.clone();
    lemma_task
        .parse_responses(
            std::slice::from_mut(&mut bad_lem),
            &[vec![ShardSpan::new(0, 3)]],
            &[vec![String::from("Dogs: dog")]],
        )
        .unwrap();
    assert_eq!(bad_lem.get(0).unwrap().lemma(), 0);

    let mut gold_lem = lem_doc.clone();
    gold_lem.token_mut(0).unwrap().set_lemma_str("dog").unwrap();
    gold_lem.token_mut(1).unwrap().set_lemma_str("be").unwrap();
    gold_lem.token_mut(2).unwrap().set_lemma_str("run").unwrap();
    let lem_eg = Example::new(pred_lem, gold_lem).unwrap();
    let lem_scores = score_lemmas(std::slice::from_ref(&lem_eg)).unwrap();
    assert_eq!(lem_scores.get("lemma_acc"), Some(&ScoreValue::Scalar(1.0)));
    assert_eq!(lemma_task.score(&[lem_eg]).unwrap(), lem_scores);
}

#[test]
fn tier1_extended_five_tasks_rel_entity_linker_sentiment_summarization_translation() {
    let vocab = Arc::new(Vocab::new());
    let temp = unique_temp_dir("ext5");

    // -----------------------------------------------------------------------
    // 1. REL v1 (preannotate, ENT prefix parsing, multi-shard ent_offset, score)
    // -----------------------------------------------------------------------
    let rel_task =
        RelTask::new_default(vec![String::from("WORKS_AT"), String::from("LIVES_IN")]).unwrap();
    let mut doc = Doc::from_words(
        Arc::clone(&vocab),
        &["Ada", "joined", "Acme", ".", "Bob", "lives", "Paris"],
        None,
    )
    .unwrap();
    let per_id = vocab.strings().add("PERSON").unwrap();
    let org_id = vocab.strings().add("ORG").unwrap();
    let gpe_id = vocab.strings().add("GPE").unwrap();
    doc.set_ents(
        &[
            SpanRecord::with_label(0, 1, per_id), // ENT0 in doc (ENT0 in shard 0)
            SpanRecord::with_label(2, 3, org_id), // ENT1 in doc (ENT1 in shard 0)
            SpanRecord::with_label(4, 5, per_id), // ENT2 in doc (ENT0 in shard 1)
            SpanRecord::with_label(6, 7, gpe_id), // ENT3 in doc (ENT1 in shard 1)
        ],
        SetEntsDefault::Outside,
    )
    .unwrap();

    let rel_prompts = rel_task
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let rp_text = rel_prompts[0].prompts[0].as_plain_text();
    assert!(rp_text.contains("Ada[ENT0:PERSON]"));
    assert!(rp_text.contains("Acme[ENT1:ORG]"));

    // Multi-shard parse: shard 0 has 2 ents, shard 1 has 2 ents => ent_offset = 2 for shard 1
    let mut pred_rel = doc.clone();
    rel_task
        .parse_responses(
            std::slice::from_mut(&mut pred_rel),
            &[vec![ShardSpan::new(0, 4), ShardSpan::new(4, 7)]],
            &[vec![
                String::from(
                    "{\"dep\": \"ENT0\", \"dest\": 1, \"relation\": \"WORKS_AT\"}\n{\"dep\": 99, \"dest\": 0, \"relation\": \"WORKS_AT\"}\n{\"dep\": 0, \"dest\": 1, \"relation\": \"UNKNOWN\"}\nnot json",
                ),
                String::from("{\"dep\": 0, \"dest\": 1, \"relation\": \"LIVES_IN\"}"),
            ]],
        )
        .unwrap();
    let extracted_rels = pred_rel.llm_rel().unwrap();
    assert_eq!(
        extracted_rels,
        vec![
            RelationItem::new(0, 1, "WORKS_AT"),
            RelationItem::new(2, 3, "LIVES_IN"),
        ]
    );

    // REL scoring
    let mut gold_rel = doc.clone();
    ensure_llm_extensions(&vocab).unwrap();
    gold_rel.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_REL_FIELD),
        ExtValue::Array(
            extracted_rels
                .iter()
                .map(RelationItem::to_ext_value)
                .collect(),
        ),
    );
    let rel_eg = Example::new(pred_rel, gold_rel).unwrap();
    let rel_scores = rel_task.score(&[rel_eg]).unwrap();
    assert_eq!(rel_scores.get("rel_f"), Some(&ScoreValue::Scalar(1.0)));

    // -----------------------------------------------------------------------
    // 2. EntityLinker v1 (KBFileLoader, KBObjectLoader, EntityDescriptionReader,
    //    CandidateSelector, empty/missing KB errors, out-of-cand NIL recovery, score_links)
    // -----------------------------------------------------------------------
    // Unconfigured selector rejects inference explicitly
    let uninit_el = EntityLinkerTask::new_default().unwrap();
    assert!(matches!(
        uninit_el.generate_prompts(std::slice::from_ref(&doc), None),
        Err(SpacyError::Config(_))
    ));

    // Empty KB rejected explicitly
    let empty_kb: Arc<dyn KnowledgeBase> =
        Arc::new(InMemoryLookupKB::new(Arc::clone(&vocab), 2).unwrap());
    assert!(matches!(
        KbCandidateSelector::from_kb(empty_kb, BTreeMap::new(), 5),
        Err(SpacyError::Config(_))
    ));

    // KBFileLoader.v1 YAML loading + missing path rejection
    assert!(
        KbFileLoader::new(temp.join("missing.yaml"))
            .unwrap()
            .load(Arc::clone(&vocab))
            .is_err()
    );
    let kb_yaml_path = temp.join("kb.yaml");
    fs::write(
        &kb_yaml_path,
        r#"
entities:
  Q1:
    desc: "Ada Lovelace, pioneer programmer"
    embedding: [1.0, 0.0]
  Q2:
    desc: "Acme Corporation, software firm"
    embedding: [0.0, 1.0]
  Q3:
    desc: "Paris, capital of France"
    embedding: [0.5, 0.5]
aliases:
  - alias: "Ada"
    entities: ["Q1"]
    probabilities: [0.95]
  - alias: "Acme"
    entities: ["Q2"]
    probabilities: [0.90]
"#,
    )
    .unwrap();
    let file_loader = KbFileLoader::new(&kb_yaml_path).unwrap();
    let (loaded_kb, loaded_descs) = file_loader.load(Arc::clone(&vocab)).unwrap();
    assert_eq!(
        loaded_descs.get("Q1").map(String::as_str),
        Some("Ada Lovelace, pioneer programmer")
    );

    // Persist KB + descriptions CSV and reload via KBObjectLoader.v1 & EntityDescriptionReader.v1
    let kb_dir = temp.join("kb_obj");
    loaded_kb.to_disk(&kb_dir, &[]).unwrap();
    let desc_csv = temp.join("descs.csv");
    fs::write(
        &desc_csv,
        "\"Q1\";\"Ada Lovelace, pioneer programmer\"\n\"Q2\";\"Acme Corporation, software firm\"\n",
    )
    .unwrap();
    let csv_descs = read_entity_descriptions_csv(&desc_csv).unwrap();
    assert_eq!(csv_descs.len(), 2);

    let obj_loader = KbObjectLoader::new(&kb_dir, None, Some(desc_csv)).unwrap();
    let selector: Arc<dyn CandidateSelector> =
        Arc::new(KbCandidateSelector::from_loader(&obj_loader, Arc::clone(&vocab), 5).unwrap());

    // EntityLinker few-shot (verifying mention_str + mentions_str under Strict)
    let el_fewshot = FewShotExample::new()
        .with_field("text", ExtValue::String(String::from("*Ada* coded.")))
        .with_field(
            "mentions",
            ExtValue::Array(vec![ExtValue::String(String::from("Ada"))]),
        )
        .with_field(
            "entity_descriptions",
            ExtValue::Array(vec![ExtValue::Array(vec![ExtValue::String(String::from(
                "Pioneer programmer",
            ))])]),
        )
        .with_field(
            "entity_ids",
            ExtValue::Array(vec![ExtValue::Array(vec![ExtValue::String(String::from(
                "Q1",
            ))])]),
        )
        .with_field(
            "solutions",
            ExtValue::Array(vec![ExtValue::String(String::from("Q1"))]),
        );

    let el_task = EntityLinkerTask::new(
        PromptTemplate::from_str(spacy_llm::DEFAULT_ENTITY_LINKER_TEMPLATE_V1).unwrap(),
        vec![el_fewshot],
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.EntityLinker.v1"),
    )
    .with_candidate_selector(Arc::clone(&selector))
    .unwrap();

    let el_prompts = el_task
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let ep_text = el_prompts[0].prompts[0].as_plain_text();
    assert!(ep_text.contains("*Ada*"));
    assert!(ep_text.contains("*Acme*"));
    assert!(ep_text.contains("Q1. Ada Lovelace"));

    // Only "Ada" and "Acme" have candidates; "Bob" and "Paris" are auto-NIL.
    // Give Q1 (valid) for Ada and Q999 (out-of-candidates => NIL recovery) for Acme.
    let mut pred_el = doc.clone();
    let pred_el_len = pred_el.len();
    el_task
        .parse_responses(
            std::slice::from_mut(&mut pred_el),
            &[vec![ShardSpan::new(0, pred_el_len)]],
            &[vec![String::from(
                "REASONING:\n- Ada fits Q1.\nSOLUTION:\n*Ada* ::: <Q1>\n*Acme* ::: <Q999>",
            )]],
        )
        .unwrap();
    assert_eq!(pred_el.get(0).unwrap().ent_kb_id_().unwrap().as_ref(), "Q1");
    assert_eq!(
        pred_el.get(2).unwrap().ent_kb_id_().unwrap().as_ref(),
        ENTITY_LINKER_NIL
    );
    assert_eq!(
        pred_el.get(4).unwrap().ent_kb_id_().unwrap().as_ref(),
        ENTITY_LINKER_NIL
    );

    // Valid responses for both -> perfect score_links
    let mut pred_el_perfect = doc.clone();
    let pred_el_perfect_len = pred_el_perfect.len();
    el_task
        .parse_responses(
            std::slice::from_mut(&mut pred_el_perfect),
            &[vec![ShardSpan::new(0, pred_el_perfect_len)]],
            &[vec![String::from(
                "SOLUTION:\n*Ada* ::: <Q1>\n*Acme* ::: <Q2>",
            )]],
        )
        .unwrap();
    let mut gold_el = doc.clone();
    gold_el
        .token_mut(0)
        .unwrap()
        .set_ent_kb_id_str("Q1")
        .unwrap();
    gold_el
        .token_mut(2)
        .unwrap()
        .set_ent_kb_id_str("Q2")
        .unwrap();
    gold_el
        .token_mut(4)
        .unwrap()
        .set_ent_kb_id_str(ENTITY_LINKER_NIL)
        .unwrap();
    gold_el
        .token_mut(6)
        .unwrap()
        .set_ent_kb_id_str(ENTITY_LINKER_NIL)
        .unwrap();
    let el_eg = Example::new(pred_el_perfect, gold_el).unwrap();
    let el_scores = el_task.score(&[el_eg]).unwrap();
    assert_eq!(el_scores.get("nel_micro_f"), Some(&ScoreValue::Scalar(1.0)));

    // -----------------------------------------------------------------------
    // 3. Sentiment v1 (finite f64, NaN/Inf/bad -> Null, weighted shards, acc_sentiment)
    // -----------------------------------------------------------------------
    let sent_task = SentimentTask::new_default().unwrap();
    let _sp = sent_task
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let mut doc_sent = doc.clone();
    // Shard 0 (len 3) -> 0.8, shard 1 (len 4) -> NaN (ignored) => valid average = 0.8
    sent_task
        .parse_responses(
            std::slice::from_mut(&mut doc_sent),
            &[vec![ShardSpan::new(0, 3), ShardSpan::new(3, 7)]],
            &[vec![String::from("Answer: 0.8"), String::from("NaN")]],
        )
        .unwrap();
    assert!((doc_sent.llm_sentiment().unwrap().unwrap() - 0.8).abs() < 1e-9);

    // All invalid shards -> ExtValue::Null
    let mut doc_sent_null = doc.clone();
    sent_task
        .parse_responses(
            std::slice::from_mut(&mut doc_sent_null),
            &[vec![ShardSpan::new(0, 7)]],
            &[vec![String::from("infinity")]],
        )
        .unwrap();
    assert_eq!(doc_sent_null.llm_sentiment().unwrap(), None);

    // Score with 0 valid pairs returns None safely without NaN/panic
    let empty_sent_scores = sent_task.score(&[]).unwrap();
    assert_eq!(
        empty_sent_scores.get("acc_sentiment"),
        Some(&ScoreValue::None)
    );
    let mut gold_sent = doc.clone();
    gold_sent.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_SENTIMENT_FIELD),
        ExtValue::Float(1.0),
    );
    let sent_eg = Example::new(doc_sent, gold_sent).unwrap();
    let sent_scores = sent_task.score(&[sent_eg]).unwrap();
    if let Some(ScoreValue::Scalar(acc)) = sent_scores.get("acc_sentiment") {
        assert!((*acc - 0.8).abs() < 1e-9);
    } else {
        panic!("expected scalar acc_sentiment");
    }

    // -----------------------------------------------------------------------
    // 4. Summarization v1 (max_n_words == Some(0) rejected, ''' stripped, shard join)
    // -----------------------------------------------------------------------
    assert!(matches!(
        SummarizationTask::new_default(Some(0)),
        Err(SpacyError::Config(_))
    ));
    let sum_task = SummarizationTask::new_default(Some(20)).unwrap();
    let sum_prompts = sum_task
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    assert!(
        sum_prompts[0].prompts[0]
            .as_plain_text()
            .contains("20 words")
    );
    let mut doc_sum = doc.clone();
    sum_task
        .parse_responses(
            std::slice::from_mut(&mut doc_sum),
            &[vec![ShardSpan::new(0, 4), ShardSpan::new(4, 7)]],
            &[vec![
                String::from("''' Ada joined Acme. '''"),
                String::from("''' Bob lives in Paris. '''"),
            ]],
        )
        .unwrap();
    assert_eq!(
        doc_sum.llm_summary().unwrap().as_deref(),
        Some("Ada joined Acme. Bob lives in Paris.")
    );
    assert!(sum_task.score(&[]).unwrap().is_empty());

    // -----------------------------------------------------------------------
    // 5. Translation v1 (blank target_lang rejected, source_lang optional, initialize fix)
    // -----------------------------------------------------------------------
    assert!(matches!(
        TranslationTask::new_default("   ", None),
        Err(SpacyError::Config(_))
    ));
    let mut tr_task =
        TranslationTask::new_default("French", Some(String::from("English"))).unwrap();
    let mut doc_tr = doc.clone();
    tr_task
        .parse_responses(
            std::slice::from_mut(&mut doc_tr),
            &[vec![ShardSpan::new(0, 7)]],
            &[vec![String::from("Ada a rejoint Acme.")]],
        )
        .unwrap();
    assert_eq!(
        doc_tr.llm_translation().unwrap().as_deref(),
        Some("Ada a rejoint Acme.")
    );
    let tr_eg = Example::new(doc.clone(), doc_tr.clone()).unwrap();
    tr_task.initialize(&[tr_eg], 1).unwrap();
    assert_eq!(tr_task.core().examples.len(), 1);
    assert_eq!(
        tr_task.core().examples[0].get("translation"),
        Some(&ExtValue::String(String::from("Ada a rejoint Acme.")))
    );
    let tr_prompts = tr_task
        .generate_prompts(std::slice::from_ref(&doc), None)
        .unwrap();
    let tp = tr_prompts[0].prompts[0].as_plain_text();
    assert!(tp.contains("from English to French"));
    assert!(tp.contains("Ada a rejoint Acme."));
    assert!(tr_task.score(&[]).unwrap().is_empty());

    let _ = fs::remove_dir_all(&temp);
}

#[test]
fn tier1_extensions_docbin_scoring_multistage_pipelines_displacy_and_threads() {
    let temp = unique_temp_dir("multistage");

    // -----------------------------------------------------------------------
    // 1. All 6 LLM extensions + LlmDocExt + DocBin(store_user_data = true) fresh Vocab round-trip
    // -----------------------------------------------------------------------
    let vocab_a = Arc::new(Vocab::new());
    register_llm_extensions(&vocab_a, false).unwrap();
    assert_eq!(DEFAULT_LLM_EXTENSION_NAMES.len(), 6);
    assert_eq!(
        register_llm_extensions(&vocab_a, false).unwrap_err().code(),
        Some("E090")
    );

    let mut doc =
        Doc::from_words(Arc::clone(&vocab_a), &["Ada", "visited", "Paris"], None).unwrap();
    let mut io_entry = BTreeMap::new();
    io_entry.insert(
        String::from("prompt"),
        ExtValue::Array(vec![ExtValue::String(String::from("p1"))]),
    );
    io_entry.insert(
        String::from("response"),
        ExtValue::Array(vec![ExtValue::String(String::from("r1"))]),
    );
    let mut io_root = BTreeMap::new();
    io_root.insert(String::from("llm"), ExtValue::Map(io_entry));
    doc.user_data_mut()
        .insert(UserDataKey::doc_ext("llm_io"), ExtValue::Map(io_root));
    doc.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_RAW_FIELD),
        ExtValue::String(String::from("raw ok")),
    );
    doc.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_REL_FIELD),
        ExtValue::Array(vec![RelationItem::new(0, 1, "VISITED").to_ext_value()]),
    );
    doc.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_SENTIMENT_FIELD),
        ExtValue::Float(0.9),
    );
    doc.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_SUMMARIZATION_FIELD),
        ExtValue::String(String::from("Ada went to Paris.")),
    );
    doc.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_TRANSLATION_FIELD),
        ExtValue::String(String::from("Ada a visité Paris.")),
    );

    let mut docbin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
    docbin.add(&doc).unwrap();
    let bytes = docbin.to_bytes().unwrap();

    let vocab_b = Arc::new(Vocab::new());
    ensure_llm_extensions(&vocab_b).unwrap();
    let loaded_bin = DocBin::from_bytes(&bytes).unwrap();
    let restored_docs = loaded_bin.get_docs(Arc::clone(&vocab_b)).unwrap();
    let rdoc = &restored_docs[0];
    assert_eq!(rdoc.llm_io().unwrap()["llm"].prompt, vec!["p1"]);
    assert_eq!(rdoc.llm_reply().unwrap().as_deref(), Some("raw ok"));
    assert_eq!(
        rdoc.llm_rel().unwrap(),
        vec![RelationItem::new(0, 1, "VISITED")]
    );
    assert_eq!(rdoc.llm_sentiment().unwrap(), Some(0.9));
    assert_eq!(
        rdoc.llm_summary().unwrap().as_deref(),
        Some("Ada went to Paris.")
    );
    assert_eq!(
        rdoc.llm_translation().unwrap().as_deref(),
        Some("Ada a visité Paris.")
    );
    // Single storage parity between dynamic doc.ext() and LlmDocExt
    assert_eq!(
        rdoc.ext().get(DEFAULT_TRANSLATION_FIELD).unwrap(),
        ExtValue::String(String::from("Ada a visité Paris."))
    );

    // -----------------------------------------------------------------------
    // 2. Multi-stage config.cfg: ["llm_ner", "llm_rel"], LlmCache, to_disk/load_from_disk,
    //    evaluate_with_options, spacy-displacy render_doc, std::thread::scope determinism
    // -----------------------------------------------------------------------
    let cache_dir = temp.join("ner_rel_cache");
    let cfg_str = format!(
        r#"
[nlp]
lang = "en"
pipeline = ["llm_ner", "llm_rel"]

[components]

[components.llm_ner]
factory = "llm"
save_io = true

[components.llm_ner.task]
@llm_tasks = "spacy.NER.v2"
labels = ["PERSON", "GPE"]

[components.llm_ner.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "PERSON: Ada\nGPE: Paris"

[components.llm_ner.cache]
@llm_misc = "spacy.BatchCache.v1"
path = "{}"
batch_size = 4
max_batches_in_mem = 2

[components.llm_rel]
factory = "llm"
save_io = true

[components.llm_rel.task]
@llm_tasks = "spacy.REL.v1"
labels = ["VISITED"]

[components.llm_rel.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "{{\"dep\": 0, \"dest\": 1, \"relation\": \"VISITED\"}}"
"#,
        cache_dir.display()
    );
    let cfg = Config::from_str(&cfg_str).unwrap();
    let nlp = from_config(&cfg).unwrap();
    let annotated = nlp.call("Ada visited Paris").unwrap();
    assert_eq!(annotated.ents().len(), 2);
    assert_eq!(
        annotated.llm_rel().unwrap(),
        vec![RelationItem::new(0, 1, "VISITED")]
    );
    assert!(annotated.llm_io().unwrap().contains_key("llm_ner"));
    assert!(annotated.llm_io().unwrap().contains_key("llm_rel"));

    // Visualize NER output with spacy-displacy
    let html = render_doc(&annotated, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(html.contains("Ada"));
    assert!(html.contains("PERSON"));
    assert!(html.contains("Paris"));

    // Evaluate with TrainingDispatchRegistry::register_scorable (evaluate_with_options)
    let dispatch = llm_dispatch_registry();
    let mut gold = nlp.make_doc("Ada visited Paris").unwrap();
    let p_id = gold.vocab().strings().add("PERSON").unwrap();
    let g_id = gold.vocab().strings().add("GPE").unwrap();
    gold.set_ents(
        &[
            SpanRecord::with_label(0, 1, p_id),
            SpanRecord::with_label(2, 3, g_id),
        ],
        SetEntsDefault::Outside,
    )
    .unwrap();
    ensure_llm_extensions(gold.vocab()).unwrap();
    gold.user_data_mut().insert(
        UserDataKey::doc_ext(DEFAULT_REL_FIELD),
        ExtValue::Array(vec![RelationItem::new(0, 1, "VISITED").to_ext_value()]),
    );
    let eval_eg = Example::new(nlp.make_doc("Ada visited Paris").unwrap(), gold).unwrap();
    let eval_scores = nlp
        .evaluate_with_options(
            &[eval_eg],
            &EvaluateOptions {
                dispatch: Some(&dispatch),
                ..EvaluateOptions::default()
            },
        )
        .unwrap();
    assert_eq!(eval_scores.get("ents_f"), Some(&ScoreValue::Scalar(1.0)));
    assert_eq!(eval_scores.get("rel_f"), Some(&ScoreValue::Scalar(1.0)));

    // Disk persistence round-trip
    let model_dir = temp.join("saved_ner_rel");
    nlp.to_disk(&model_dir, &[]).unwrap();
    let reloaded = load_from_disk(&model_dir).unwrap();
    let doc_r = reloaded.call("Ada visited Paris").unwrap();
    assert_eq!(doc_r.ents().len(), 2);
    assert_eq!(
        doc_r.llm_rel().unwrap(),
        vec![RelationItem::new(0, 1, "VISITED")]
    );

    // Multi-threaded determinism via Arc<Language> + std::thread::scope
    let shared_nlp = Arc::new(reloaded);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let nlp_ref = Arc::clone(&shared_nlp);
            handles.push(scope.spawn(move || {
                let d = nlp_ref.call("Ada visited Paris").unwrap();
                (d.ents().len(), d.llm_rel().unwrap())
            }));
        }
        for handle in handles {
            let (n_ents, rels) = handle.join().unwrap();
            assert_eq!(n_ents, 2);
            assert_eq!(rels, vec![RelationItem::new(0, 1, "VISITED")]);
        }
    });

    // -----------------------------------------------------------------------
    // 3. Multi-stage config.cfg: ["llm_ner", "llm_entity_linker"] via KBFileLoader.v1
    //    plus mixed core rule component ("entity_ruler") + "llm"
    // -----------------------------------------------------------------------
    let kb_yaml = temp.join("el_kb.yaml");
    fs::write(
        &kb_yaml,
        r#"
entities:
  Q42:
    desc: "Ada Lovelace"
    embedding: [1.0, 0.0]
aliases:
  - alias: "Ada"
    entities: ["Q42"]
    probabilities: [1.0]
"#,
    )
    .unwrap();
    let el_cfg_str = format!(
        r#"
[nlp]
lang = "en"
pipeline = ["llm_ner", "llm_entity_linker"]

[components]

[components.llm_ner]
factory = "llm"

[components.llm_ner.task]
@llm_tasks = "spacy.NER.v1"
labels = "PERSON"

[components.llm_ner.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "PERSON: Ada"

[components.llm_entity_linker]
factory = "llm"

[components.llm_entity_linker.task]
@llm_tasks = "spacy.EntityLinker.v1"

[components.llm_entity_linker.task.candidate_selector]
@llm_misc = "spacy.CandidateSelector.v1"
top_n = 3

[components.llm_entity_linker.task.candidate_selector.kb_loader]
@llm_misc = "spacy.KBFileLoader.v1"
path = "{}"

[components.llm_entity_linker.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "SOLUTION:\n*Ada* ::: <Q42>"
"#,
        kb_yaml.display()
    );
    let el_cfg = Config::from_str(&el_cfg_str).unwrap();
    let el_nlp = from_config(&el_cfg).unwrap();
    let el_doc = el_nlp.call("Ada coded").unwrap();
    assert_eq!(el_doc.ents().len(), 1);
    assert_eq!(el_doc.get(0).unwrap().ent_kb_id_().unwrap().as_ref(), "Q42");

    // Mixed core rule component (sentencizer) + LLMWrapper (spancat) + displacy Span render
    let mixed_cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["sentencizer", "llm_spancat"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.llm_spancat]
factory = "llm"

[components.llm_spancat.task]
@llm_tasks = "spacy.SpanCat.v2"
labels = ["TOPIC"]
spans_key = "sc"

[components.llm_spancat.model]
@llm_models = "spacy.Mock.v1"
fixed_response = "TOPIC: Rust"
"#,
    )
    .unwrap();
    let mixed_nlp = from_config(&mixed_cfg).unwrap();
    let mixed_doc = mixed_nlp.call("Rust is fast. Rust is safe.").unwrap();
    assert_eq!(mixed_doc.sents().unwrap().len(), 2);
    assert_eq!(mixed_doc.span_group("sc").unwrap().len(), 2);
    let span_html = render_doc(&mixed_doc, DisplacyStyle::Span, &RenderOptions::default()).unwrap();
    assert!(span_html.contains("TOPIC"));

    // DD:DQ-352 — Verify spacy_ml::load_with_options linkage with injected spacy-llm registries.
    let llm_disk = temp.join("mixed_llm_ml_load");
    mixed_nlp.to_disk(&llm_disk, &[]).unwrap();
    let llm_factories = spacy_llm::llm_factory_registry().unwrap();
    let llm_hub = llm_registry_hub().unwrap();
    let ml_loaded_llm = spacy_ml::load_with_options(
        &llm_disk,
        spacy_ml::LoadOptions {
            factory_registry: Some(&llm_factories),
            registry_hub: Some(&llm_hub),
            ..spacy_ml::LoadOptions::default()
        },
    )
    .unwrap();
    let ml_loaded_doc = ml_loaded_llm.call("Rust is fast. Rust is safe.").unwrap();
    assert_eq!(ml_loaded_doc.sents().unwrap().len(), 2);
    assert_eq!(ml_loaded_doc.span_group("sc").unwrap().len(), 2);

    // Direct ScorablePipe trait check on LLMWrapper
    let hub = llm_registry_hub().unwrap();
    assert_eq!(hub.names("llm_tasks").len(), 18);
    assert_eq!(hub.names("llm_misc").len(), 22);
    let wrapper = LLMWrapper::new(
        "llm_direct",
        Arc::clone(&vocab_a),
        Box::new(
            TextCatTask::new_default(TextCatVersion::V2, vec![String::from("POS_CLS")]).unwrap(),
        ),
        Arc::new(MockBackend::fixed("POS")),
        LlmCache::new(LlmCacheConfig::default()).unwrap(),
        false,
        true,
    )
    .unwrap();
    let mut pred_d = Doc::from_words(Arc::clone(&vocab_a), &["Great"], None).unwrap();
    wrapper.call(&mut pred_d).unwrap();
    let mut ref_d = Doc::from_words(Arc::clone(&vocab_a), &["Great"], None).unwrap();
    ref_d.cats_mut().insert(String::from("POS_CLS"), 1.0);
    let direct_scores = wrapper
        .score(&[Example::new(pred_d, ref_d).unwrap()])
        .unwrap();
    assert!(direct_scores.contains_key("cats_score"));

    let _ = fs::remove_dir_all(&temp);
}

#[cfg(feature = "rest")]
#[test]
fn tier1_rest_mock_tcp_server_ner_and_textcat_e2e() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use spacy_llm::{RestBackend, RestConfig, UreqHttpTransport, lookup_rest_model_spec};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_handle = thread::spawn(move || {
        for reply in ["PERSON: Ada\nORG: Acme", "TECH"] {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _n = stream.read(&mut buf).unwrap();
            let body = format!(
                "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}}}}]}}",
                reply.replace('\n', "\\n")
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    let spec = lookup_rest_model_spec("spacy.GPT-4.v3").unwrap();
    let mut rest_cfg = RestConfig::from_spec(spec);
    rest_cfg.endpoint = format!("http://{addr}/v1/chat/completions");
    rest_cfg.api_key = Some(String::from("sk-mock-phase2"));
    rest_cfg.max_tries = 1;
    let backend: Arc<dyn spacy_llm::LlmBackend> = Arc::new(
        RestBackend::with_transport(rest_cfg, Arc::new(UreqHttpTransport::new())).unwrap(),
    );

    let vocab = Arc::new(Vocab::new());

    // 1. NER over real local HTTP
    let ner_wrapper = LLMWrapper::new(
        "http_ner",
        Arc::clone(&vocab),
        Box::new(
            NerTask::new_default(
                NerVersion::V1,
                vec![String::from("PERSON"), String::from("ORG")],
            )
            .unwrap(),
        ),
        Arc::clone(&backend),
        LlmCache::disabled().unwrap(),
        true,
        true,
    )
    .unwrap();
    let mut ner_doc = Doc::from_words(Arc::clone(&vocab), &["Ada", "built", "Acme"], None).unwrap();
    ner_wrapper.call(&mut ner_doc).unwrap();
    assert_eq!(ner_doc.ents().len(), 2);
    assert_eq!(ner_doc.ents()[0].text(), "Ada");
    assert_eq!(ner_doc.ents()[1].text(), "Acme");

    // 2. TextCat over real local HTTP
    let tc_wrapper = LLMWrapper::new(
        "http_textcat",
        Arc::clone(&vocab),
        Box::new(
            TextCatTask::new_default(
                TextCatVersion::V2,
                vec![String::from("TECH"), String::from("FOOD")],
            )
            .unwrap(),
        ),
        backend,
        LlmCache::disabled().unwrap(),
        false,
        true,
    )
    .unwrap();
    let mut tc_doc = Doc::from_words(Arc::clone(&vocab), &["Rust", "compiler"], None).unwrap();
    tc_wrapper.call(&mut tc_doc).unwrap();
    assert_eq!(tc_doc.cats().get("TECH"), Some(&1.0));
    assert_eq!(tc_doc.cats().get("FOOD"), Some(&0.0));

    server_handle.join().unwrap();
}
