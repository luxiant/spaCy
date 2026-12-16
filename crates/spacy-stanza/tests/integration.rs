//! Two-tier downstream pipeline integration tests for `spacy-stanza` (`DQ-248`).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::serialize::DocBin;
use spacy_core::vocab::Vocab;
use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy_infra::registry::RegistryHub;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_language::pipeline::Pipe;
use spacy_language::tokenizer::DocTokenizer;
use spacy_ml::{LoadOptions, builtin_registry_hub, load_with_options};
use spacy_rules::matcher::{
    DependencyMatcher, Matcher, PhraseMatcher, parse_dep_pattern_from_json,
};
use spacy_rules::pipeline::{EntityRuler, EntityRulerOptions, SpanRuler, SpanRulerOptions};
use spacy_rules::{builtin_factory_registry, builtin_language_registry};
use spacy_stanza::{
    StanzaDownloadMethod, StanzaOptions, StanzaTokenizer, conllu_to_doc, load_offline_pretokenized,
    load_pipeline_with_options, register_stanza_registries,
};
use spacy_training::example::Example;
use spacy_training::scorer::ScoreValue;
use spacy_training::traits::TokenizerScoringExt;

// DD:DQ-248 — Verify two-tier offline downstream integration and optional real-model E2E for spacy-stanza.

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spacy_stanza_it_{prefix}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_stanza_conllu() -> &'static str {
    concat!(
        "# sent_id = 1\n",
        "# text = Stanford University operates in California.\n",
        "1\tStanford\tStanford\tPROPN\tNNP\tNumber=Sing\t2\tcompound\t_\tNER=B-ORG\n",
        "2\tUniversity\tUniversity\tPROPN\tNNP\tNumber=Sing\t3\tnsubj\t_\tNER=E-ORG\n",
        "3\toperates\toperate\tVERB\tVBZ\tNumber=Sing|Tense=Pres\t0\troot\t_\tNER=O\n",
        "4\tin\tin\tADP\tIN\t_\t5\tcase\t_\tNER=O\n",
        "5\tCalifornia\tCalifornia\tPROPN\tNNP\tNumber=Sing\t3\tobl\t_\tSpaceAfter=No|NER=S-GPE\n",
        "6\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\tNER=O\n",
        "\n",
    )
}

#[test]
fn tier1_downstream_matchers_rulers_overwrite_policy_displacy_docbin_and_scoring() {
    let vocab = Arc::new(Vocab::new());
    let base_doc = conllu_to_doc(Arc::clone(&vocab), sample_stanza_conllu()).unwrap();
    assert_eq!(
        base_doc.text(),
        "Stanford University operates in California."
    );
    assert_eq!(base_doc.len(), 6);
    assert_eq!(base_doc.ents().len(), 2);
    assert_eq!(base_doc.ents()[0].text(), "Stanford University");
    assert_eq!(base_doc.ents()[0].label_().unwrap().as_ref(), "ORG");
    assert_eq!(base_doc.ents()[1].text(), "California");
    assert_eq!(base_doc.ents()[1].label_().unwrap().as_ref(), "GPE");

    // 1. Matcher using UD POS + LEMMA + MORPH.
    let mut matcher = Matcher::new(Arc::clone(&vocab));
    matcher
        .add_from_json(
            "PROPN_VERB",
            &[r#"[{"POS": "PROPN"}, {"POS": "VERB", "LEMMA": "operate"}]"#],
            None,
            None,
        )
        .unwrap();
    let token_hits = matcher.call(&base_doc).unwrap();
    assert_eq!(token_hits.len(), 1);
    assert_eq!(token_hits[0].start, 1);
    assert_eq!(token_hits[0].end, 3);

    // 2. DependencyMatcher using UD HEAD + DEP.
    let mut dep_matcher = DependencyMatcher::new(Arc::clone(&vocab));
    let dep_pat = parse_dep_pattern_from_json(
        r#"[
            {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"POS": "VERB", "DEP": "root"}},
            {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": "nsubj"}},
            {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "obl", "RIGHT_ATTRS": {"DEP": "obl"}}
        ]"#,
        true,
    )
    .unwrap();
    dep_matcher.add("VERB_SUBJ_OBL", vec![dep_pat]).unwrap();
    let dep_hits = dep_matcher.call(&base_doc).unwrap();
    assert_eq!(dep_hits.len(), 1);
    assert_eq!(dep_hits[0].token_ids, vec![2, 1, 4]);

    // 3. PhraseMatcher.
    let mut phrase_matcher = PhraseMatcher::new(Arc::clone(&vocab));
    let phrase_doc =
        Doc::from_words(Arc::clone(&vocab), &["Stanford", "University"], None).unwrap();
    phrase_matcher.add("UNI", &[&phrase_doc]).unwrap();
    let phrase_hits = phrase_matcher.call(&base_doc).unwrap();
    assert_eq!(phrase_hits.len(), 1);
    assert_eq!(phrase_hits[0].start, 0);
    assert_eq!(phrase_hits[0].end, 2);

    // 4. Downstream EntityRuler: preserve existing Stanza doc.ents (overwrite = false)
    //    versus overwrite existing entities (overwrite = true).
    let mut preserve_opts = EntityRulerOptions::new();
    preserve_opts.overwrite = false;
    let mut preserve_ruler =
        EntityRuler::with_options(Arc::clone(&vocab), "preserve_ruler", preserve_opts).unwrap();
    preserve_ruler
        .add_patterns_from_json(r#"[{"label": "LOC", "pattern": "California"}]"#)
        .unwrap();
    let mut preserved_doc = base_doc.clone();
    preserve_ruler.call(&mut preserved_doc).unwrap();
    assert_eq!(preserved_doc.ents().len(), 2);
    assert_eq!(preserved_doc.ents()[1].label_().unwrap().as_ref(), "GPE");

    let mut overwrite_opts = EntityRulerOptions::new();
    overwrite_opts.overwrite = true;
    let mut overwrite_ruler =
        EntityRuler::with_options(Arc::clone(&vocab), "overwrite_ruler", overwrite_opts).unwrap();
    overwrite_ruler
        .add_patterns_from_json(r#"[{"label": "LOC", "pattern": "California"}]"#)
        .unwrap();
    let mut overwritten_doc = base_doc.clone();
    overwrite_ruler.call(&mut overwritten_doc).unwrap();
    assert_eq!(overwritten_doc.ents().len(), 2);
    assert_eq!(overwritten_doc.ents()[1].label_().unwrap().as_ref(), "LOC");

    // 5. Downstream SpanRuler populating doc.spans["sc"] while preserving doc.ents.
    let mut span_opts = SpanRulerOptions::new();
    span_opts.spans_key = Some(String::from("sc"));
    span_opts.annotate_ents = false;
    let mut span_ruler =
        SpanRuler::with_options(Arc::clone(&vocab), "span_ruler", span_opts).unwrap();
    span_ruler
        .add_patterns_from_json(r#"[{"label": "PROPER", "pattern": [{"POS": "PROPN"}]}]"#)
        .unwrap();
    let mut span_doc = preserved_doc;
    span_ruler.call(&mut span_doc).unwrap();
    assert_eq!(span_doc.spans().get("sc").unwrap().len(), 3);
    assert_eq!(span_doc.ents().len(), 2);

    // 6. displaCy Dep SVG and Ent HTML rendering.
    let dep_svg = render_doc(&span_doc, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(dep_svg.contains("<svg"));
    assert!(dep_svg.contains("compound"));

    let ent_html = render_doc(&span_doc, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(ent_html.contains("Stanford University"));
    assert!(ent_html.contains("ORG"));
    assert!(ent_html.contains("GPE"));

    // 7. DocBin(store_user_data = true) serialization round-trip (DD:DQ-352).
    span_doc.user_data_mut().insert(
        spacy_core::tokens::underscore::UserDataKey::doc_ext("stanza_source"),
        spacy_core::ExtValue::String(String::from("tier1")),
    );
    let mut docbin =
        DocBin::with_options(&spacy_core::tokens::serialize::DEFAULT_DOCBIN_ATTRS, true).unwrap();
    docbin.add(&span_doc).unwrap();
    let payload = docbin.to_bytes().unwrap();
    let restored_bin = DocBin::from_bytes(&payload).unwrap();
    let restored_docs = restored_bin.get_docs(Arc::clone(&vocab)).unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(restored_docs[0].text(), span_doc.text());
    assert_eq!(restored_docs[0].ents().len(), 2);
    assert_eq!(
        restored_docs[0].get(1).unwrap().dep_().unwrap().as_ref(),
        "nsubj"
    );
    assert_eq!(
        restored_docs[0]
            .user_data()
            .get(&spacy_core::tokens::underscore::UserDataKey::doc_ext(
                "stanza_source"
            )),
        Some(&spacy_core::ExtValue::String(String::from("tier1")))
    );

    // 8. TokenizerScoringExt::score using real StanzaTokenizer::from_offline_pretokenized.
    let tok = StanzaTokenizer::from_offline_pretokenized(Arc::clone(&vocab), "en").unwrap();
    let pred = tok.tokenize("Cats sleep").unwrap();
    let gold =
        Doc::from_words(Arc::clone(&vocab), &["Cats", "sleep"], Some(&[true, false])).unwrap();
    let example = Example::new(pred, gold).unwrap();
    let scores = tok.score(&[example]).unwrap();
    assert_eq!(scores.get("token_acc"), Some(&ScoreValue::Scalar(1.0)));
}

#[test]
fn tier1_pipe_multithread_determinism_and_disk_ml_load_roundtrip() {
    let nlp = Arc::new(load_offline_pretokenized("en").unwrap());
    let inputs = ["Cats sleep\nDogs bark", "Rust Stanza bridge", "   "];

    // 1. Language::pipe batching and ordering.
    let pipe_docs: Vec<Doc> = nlp
        .pipe(inputs)
        .collect::<spacy_infra::error::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(pipe_docs.len(), 3);
    assert_eq!(pipe_docs[0].len(), 4);
    assert_eq!(pipe_docs[0].sents().unwrap().len(), 2);
    assert_eq!(pipe_docs[1].len(), 3);
    assert_eq!(pipe_docs[2].len(), 0);

    // 2. Multithreaded Arc<Language> determinism.
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let shared = Arc::clone(&nlp);
            thread::spawn(move || {
                inputs
                    .iter()
                    .map(|s| shared.call(s).unwrap().text().to_string())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    for handle in handles {
        assert_eq!(
            handle.join().unwrap(),
            vec!["Cats sleep Dogs bark", "Rust Stanza bridge", ""]
        );
    }

    // 3. to_disk -> Language::load_from_disk and spacy_ml::load_with_options round-trip.
    let tmp = unique_temp_dir("roundtrip");
    let saved_dir = tmp.join("saved_stanza_pipeline");
    nlp.to_disk(&saved_dir, &[]).unwrap();
    assert!(!saved_dir.join("tokenizer").exists());
    assert!(saved_dir.join("config.cfg").is_file());
    assert!(saved_dir.join("meta.json").is_file());

    let mut hub = RegistryHub::new();
    register_stanza_registries(&mut hub).unwrap();
    let langs = builtin_language_registry().unwrap();
    let factories = builtin_factory_registry().unwrap();

    let restored_lang = Language::load_from_disk(
        &saved_dir,
        FromConfigOptions {
            lang_registry: Some(&langs),
            factory_registry: Some(&factories),
            registry_hub: Some(&hub),
            ..FromConfigOptions::default()
        },
    )
    .unwrap();
    let restored_doc = restored_lang.call("Cats sleep\nDogs bark").unwrap();
    assert_eq!(restored_doc.len(), 4);
    assert_eq!(restored_doc.sents().unwrap().len(), 2);
    assert_eq!(
        restored_doc.get(0).unwrap().lemma_().unwrap().as_ref(),
        "Cats"
    );

    let mut ml_hub = builtin_registry_hub().unwrap();
    register_stanza_registries(&mut ml_hub).unwrap();
    let ml_loaded = load_with_options(
        &saved_dir,
        LoadOptions {
            registry_hub: Some(&ml_hub),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let ml_doc = ml_loaded.call("Rust Stanza bridge").unwrap();
    assert_eq!(ml_doc.len(), 3);
    assert_eq!(ml_doc.get(2).unwrap().lemma_().unwrap().as_ref(), "bridge");

    // DD:DQ-352 — Verify LanguageTrainingExt::evaluate_with_options on spacy_ml::load_with_options pipeline.
    use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};
    let eval_ex = Example::new(ml_doc.clone(), ml_doc.clone()).unwrap();
    let eval_scores = ml_loaded
        .evaluate_with_options(&[eval_ex], &EvaluateOptions::default())
        .unwrap();
    assert_eq!(eval_scores.get("token_acc"), Some(&ScoreValue::Scalar(1.0)));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires a real local Stanza resources directory specified via SPACY_STANZA_MODEL_DIR"]
fn tier2_real_stanza_model_end_to_end() {
    let model_dir = std::env::var("SPACY_STANZA_MODEL_DIR")
        .expect("set SPACY_STANZA_MODEL_DIR to run this ignored real-model test");
    let options = StanzaOptions::new("en")
        .with_dir(&model_dir)
        .with_download_method(StanzaDownloadMethod::None);
    let nlp = load_pipeline_with_options(options).unwrap();
    let doc = nlp.call("Stanford University is in California.").unwrap();
    assert!(!doc.is_empty());
    let svg = render_doc(&doc, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(svg.contains("<svg"));
}
