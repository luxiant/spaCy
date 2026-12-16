//! Two-tier downstream pipeline integration tests for `spacy-udpipe` (`DQ-248`).

use std::collections::BTreeMap;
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
use spacy_ml::{LoadOptions, builtin_registry_hub, load_with_options};
use spacy_rules::matcher::{
    DependencyMatcher, Matcher, PhraseMatcher, parse_dep_pattern_from_json,
};
use spacy_rules::pipeline::{EntityRuler, EntityRulerOptions, SpanRuler, SpanRulerOptions};
use spacy_rules::{builtin_factory_registry, builtin_language_registry};
use spacy_training::example::Example;
use spacy_training::scorer::ScoreValue;
use spacy_training::traits::TokenizerScoringExt;
use spacy_udpipe::{
    UDPipeOptions, UDPipeTokenizer, attach_conllu_tokenizer, conllu_to_doc, load_from_path,
    load_from_path_with_options, register_udpipe_registries,
};
use udpipe_resf::infra::container::{MultiwordSplitterSection, TokenizerSection, UdpipeContainer};
use udpipe_resf::{GruTokenizer, GruTokenizerParams, MultiwordSplitter};

// DD:DQ-248 — Verify two-tier offline downstream integration and optional real-model E2E for spacy-udpipe.

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spacy_udpipe_it_{prefix}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_conllu() -> &'static str {
    concat!(
        "# sent_id = 1\n",
        "1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
        "2\tchase\tchase\tVERB\tVBP\tTense=Pres\t0\troot\t_\t_\n",
        "3\tmice\tmouse\tNOUN\tNNS\tNumber=Plur\t2\tobj\t_\t_\n",
        "4\tin\tin\tADP\tIN\t_\t5\tcase\t_\t_\n",
        "5\tPrague\tPrague\tPROPN\tNNP\tNumber=Sing\t2\tobl\t_\tSpaceAfter=No\n",
        "6\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n",
        "\n",
    )
}

fn build_synthetic_udpipe_tokenizer_bytes() -> Vec<u8> {
    let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
    for j in 0..16 {
        params.gru_fwd.x_z.bias[j] = -10.0;
        params.gru_fwd.x.weights[j * 16 + j] = 2.0;
    }
    params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
    params.projection_fwd.weights[16] = 5.0;
    params.projection_fwd.weights[32 + 1] = 5.0;
    let mut e_eot = vec![0.0_f32; 16];
    e_eot[0] = 1.0;
    params.embeddings.insert('l', e_eot);
    let mut e_eos = vec![0.0_f32; 16];
    e_eos[1] = 1.0;
    params.embeddings.insert('.', e_eos);
    let gru = GruTokenizer::from_params(params).unwrap();
    let tok_section = TokenizerSection::Gru {
        version: 2,
        payload: gru.to_payload_bytes().unwrap(),
    };

    let mut full = BTreeMap::new();
    full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
    let splitter = MultiwordSplitter::new(2, full, BTreeMap::new()).unwrap();
    let mwt_section =
        MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();

    let container =
        UdpipeContainer::new_tokenizer_only(3, Some(tok_section), Some(mwt_section)).unwrap();
    container.to_tokenizer_only_bytes().unwrap()
}

#[test]
fn tier1_downstream_matchers_rulers_displacy_docbin_and_scoring() {
    let vocab = Arc::new(Vocab::new());
    let mut doc = conllu_to_doc(Arc::clone(&vocab), sample_conllu()).unwrap();
    assert_eq!(doc.text(), "Cats chase mice in Prague.");
    assert_eq!(doc.len(), 6);

    // 1. Matcher using UD POS + LEMMA + MORPH attributes.
    let mut matcher = Matcher::new(Arc::clone(&vocab));
    matcher
        .add_from_json(
            "VERB_NOUN",
            &[r#"[{"POS": "VERB", "LEMMA": "chase"}, {"POS": "NOUN", "TAG": "NNS"}]"#],
            None,
            None,
        )
        .unwrap();
    let token_hits = matcher.call(&doc).unwrap();
    assert_eq!(token_hits.len(), 1);
    assert_eq!(token_hits[0].start, 1);
    assert_eq!(token_hits[0].end, 3);

    // 2. DependencyMatcher using UD HEAD + DEP + POS.
    let mut dep_matcher = DependencyMatcher::new(Arc::clone(&vocab));
    let dep_pat = parse_dep_pattern_from_json(
        r#"[
            {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"POS": "VERB", "DEP": "root"}},
            {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": "nsubj"}},
            {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "obj", "RIGHT_ATTRS": {"DEP": "obj"}}
        ]"#,
        true,
    )
    .unwrap();
    dep_matcher.add("SUBJ_VERB_OBJ", vec![dep_pat]).unwrap();
    let dep_hits = dep_matcher.call(&doc).unwrap();
    assert_eq!(dep_hits.len(), 1);
    assert_eq!(dep_hits[0].token_ids, vec![1, 0, 2]);

    // 3. PhraseMatcher.
    let mut phrase_matcher = PhraseMatcher::new(Arc::clone(&vocab));
    let phrase_doc = Doc::from_words(Arc::clone(&vocab), &["in", "Prague"], None).unwrap();
    phrase_matcher.add("LOC_PHRASE", &[&phrase_doc]).unwrap();
    let phrase_hits = phrase_matcher.call(&doc).unwrap();
    assert_eq!(phrase_hits.len(), 1);
    assert_eq!(phrase_hits[0].start, 3);
    assert_eq!(phrase_hits[0].end, 5);

    // 4. Downstream EntityRuler and SpanRuler.
    let mut ent_ruler = EntityRuler::with_options(
        Arc::clone(&vocab),
        "entity_ruler",
        EntityRulerOptions::new(),
    )
    .unwrap();
    ent_ruler
        .add_patterns_from_json(r#"[{"label": "GPE", "pattern": "Prague"}]"#)
        .unwrap();
    ent_ruler.call(&mut doc).unwrap();
    assert_eq!(doc.ents().len(), 1);
    assert_eq!(doc.ents()[0].text(), "Prague");
    assert_eq!(doc.ents()[0].label_().unwrap().as_ref(), "GPE");

    let mut span_opts = SpanRulerOptions::new();
    span_opts.spans_key = Some(String::from("sc"));
    span_opts.annotate_ents = false;
    let mut span_ruler =
        SpanRuler::with_options(Arc::clone(&vocab), "span_ruler", span_opts).unwrap();
    span_ruler
        .add_patterns_from_json(r#"[{"label": "ANIMAL", "pattern": [{"POS": "NOUN"}]}]"#)
        .unwrap();
    span_ruler.call(&mut doc).unwrap();
    assert_eq!(doc.spans().get("sc").unwrap().len(), 2);

    // 5. displaCy Dep SVG and Ent HTML rendering.
    let dep_svg = render_doc(&doc, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(dep_svg.contains("<svg"));
    assert!(dep_svg.contains("nsubj"));

    let ent_html = render_doc(&doc, DisplacyStyle::Ent, &RenderOptions::default()).unwrap();
    assert!(ent_html.contains("Prague"));
    assert!(ent_html.contains("GPE"));

    // 6. DocBin(store_user_data = true) serialization round-trip (DD:DQ-352).
    doc.user_data_mut().insert(
        spacy_core::tokens::underscore::UserDataKey::doc_ext("udpipe_source"),
        spacy_core::ExtValue::String(String::from("tier1")),
    );
    let mut docbin =
        DocBin::with_options(&spacy_core::tokens::serialize::DEFAULT_DOCBIN_ATTRS, true).unwrap();
    docbin.add(&doc).unwrap();
    let payload = docbin.to_bytes().unwrap();
    let restored_bin = DocBin::from_bytes(&payload).unwrap();
    let restored_docs = restored_bin.get_docs(Arc::clone(&vocab)).unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(restored_docs[0].text(), doc.text());
    assert_eq!(
        restored_docs[0].get(0).unwrap().dep_().unwrap().as_ref(),
        "nsubj"
    );
    assert_eq!(restored_docs[0].ents().len(), 1);
    assert_eq!(
        restored_docs[0]
            .user_data()
            .get(&spacy_core::tokens::underscore::UserDataKey::doc_ext(
                "udpipe_source"
            )),
        Some(&spacy_core::ExtValue::String(String::from("tier1")))
    );

    // 7. TokenizerScoringExt::score over &dyn DocTokenizer.
    let tok =
        UDPipeTokenizer::from_conllu_processor(Arc::clone(&vocab), UDPipeOptions::new(), |_text| {
            Ok(sample_conllu().to_string())
        });
    let pred = conllu_to_doc(Arc::clone(&vocab), sample_conllu()).unwrap();
    let gold = conllu_to_doc(Arc::clone(&vocab), sample_conllu()).unwrap();
    let example = Example::new(pred, gold).unwrap();
    let scores = tok.score(&[example]).unwrap();
    assert_eq!(scores.get("token_acc"), Some(&ScoreValue::Scalar(1.0)));
}

#[test]
fn tier1_pipe_multithread_determinism_and_disk_ml_load_roundtrip() {
    // 1. Multithreaded Arc<Language> and Language::pipe determinism.
    let nlp = Arc::new(
        attach_conllu_tokenizer("en", UDPipeOptions::new(), |text| {
            let mut out = String::new();
            for (idx, word) in text.split_whitespace().enumerate() {
                let id = idx + 1;
                let head = if id == 1 { 0 } else { 1 };
                let rel = if id == 1 { "root" } else { "dep" };
                out.push_str(&format!(
                    "{id}\t{word}\t{}\tNOUN\tNN\t_\t{head}\t{rel}\t_\t_\n",
                    word.to_lowercase()
                ));
            }
            out.push('\n');
            Ok(out)
        })
        .unwrap(),
    );

    let inputs = ["Alpha beta", "Gamma delta epsilon", "Zeta"];
    let pipe_docs: Vec<Doc> = nlp
        .pipe(inputs)
        .collect::<spacy_infra::error::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(pipe_docs.len(), 3);
    assert_eq!(pipe_docs[0].text(), "Alpha beta");
    assert_eq!(pipe_docs[1].len(), 3);
    assert_eq!(
        pipe_docs[2].get(0).unwrap().dep_().unwrap().as_ref(),
        "root"
    );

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
            vec!["Alpha beta", "Gamma delta epsilon", "Zeta"]
        );
    }

    // 2. Real synthetic .udpipe model file -> to_disk -> Language::load_from_disk & spacy_ml::load_with_options.
    let tmp = unique_temp_dir("roundtrip");
    let model_file = tmp.join("synthetic.udpipe");
    fs::write(&model_file, build_synthetic_udpipe_tokenizer_bytes()).unwrap();

    let opts = UDPipeOptions::new().with_tag(false).with_parse(false);
    let model_nlp = load_from_path_with_options("en", &model_file, opts).unwrap();
    let expected = model_nlp.call("del .").unwrap();
    assert_eq!(expected.len(), 3);

    let saved_dir = tmp.join("saved_pipeline");
    model_nlp.to_disk(&saved_dir, &[]).unwrap();
    assert!(!saved_dir.join("tokenizer").exists());
    assert!(saved_dir.join("config.cfg").is_file());
    assert!(saved_dir.join("meta.json").is_file());

    let mut hub = RegistryHub::new();
    register_udpipe_registries(&mut hub).unwrap();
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
    let restored_doc = restored_lang.call("del .").unwrap();
    assert_eq!(restored_doc.text(), expected.text());
    assert_eq!(restored_doc.len(), expected.len());

    let mut ml_hub = builtin_registry_hub().unwrap();
    register_udpipe_registries(&mut ml_hub).unwrap();
    let ml_loaded = load_with_options(
        &saved_dir,
        LoadOptions {
            registry_hub: Some(&ml_hub),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let ml_doc = ml_loaded.call("del .").unwrap();
    assert_eq!(ml_doc.text(), expected.text());
    assert_eq!(ml_doc.len(), expected.len());

    // DD:DQ-352 — Verify LanguageTrainingExt::evaluate_with_options on spacy_ml::load_with_options pipeline.
    use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};
    let eval_gold = ml_loaded.call("l .").unwrap();
    let eval_ex = Example::new(eval_gold.clone(), eval_gold).unwrap();
    let eval_scores = ml_loaded
        .evaluate_with_options(&[eval_ex], &EvaluateOptions::default())
        .unwrap();
    assert_eq!(eval_scores.get("token_acc"), Some(&ScoreValue::Scalar(1.0)));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires a real local .udpipe/.udpipe2 model specified via SPACY_UDPIPE_MODEL_PATH"]
fn tier2_real_udpipe_model_end_to_end() {
    let model_path = std::env::var("SPACY_UDPIPE_MODEL_PATH")
        .expect("set SPACY_UDPIPE_MODEL_PATH to run this ignored real-model test");
    let nlp = load_from_path("en", &model_path).unwrap();
    let doc = nlp.call("Cats sleep peacefully in Prague.").unwrap();
    assert!(!doc.is_empty());
    let svg = render_doc(&doc, DisplacyStyle::Dep, &RenderOptions::default()).unwrap();
    assert!(svg.contains("<svg"));
}
