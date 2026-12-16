//! Two-axis offline integration tests, local TCP mock-HTTP REST tests (`--features rest`),
//! local HF directory validation tests (`--features hf`), and static `Send + Sync` assertions
//! for `crates/spacy-llm` (`DQ-329`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::serialize::{DEFAULT_DOCBIN_ATTRS, DocBin};
use spacy_core::tokens::underscore::{ExtValue, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::config::Config;
use spacy_infra::error::SpacyError;
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::{write_json, write_jsonl};
use spacy_language::language::FromConfigOptions;
use spacy_language::pipeline::Pipe;
use spacy_training::example::Example;

use spacy_llm::{
    BuiltinNormalizer, BuiltinTaskCore, CALL_LANGCHAIN_QUERY_FACTORY, ChatMessage, ClosureBackend,
    DEFAULT_LLM_IO_ATTR, DEFAULT_RAW_FIELD, DEFAULT_RAW_TEMPLATE_V1, DocPrompts,
    ExternalBackendAdapter, FewShotExample, HfBackend, HfModelConfig, HfModelFamily, HttpRequest,
    HttpResponse, LLMWrapper, LabelledTaskCore, LlmCache, LlmCacheConfig, LlmCacheStats,
    MockBackend, NoOpTask, Normalizer, NormalizerKind, PromptInput, PromptTemplate,
    RawShardReducer, RawTask, RegisteredLlmTask, RestBackend, RestConfig, RestProvider,
    ShardMapperKind, ShardSpan, TaskResponseParser, TemplateContext, TemplateEngine,
    UndefinedPolicy, WhitespaceTokenEstimator, blank_with_options, ensure_llm_io_extension,
    ensure_raw_field_extension, from_config, from_config_with_options, llm_dispatch_registry,
    llm_factory_registry, llm_registry_hub, load_from_disk, read_fewshot_examples, read_file,
    register_llm_io_extension, register_raw_field_extension,
};

// DD:DQ-329 — Verify 2-axis offline contracts, mock HTTP REST transport, local HF directory validation, and Send + Sync guarantees.

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("spacy_llm_it_{label}_{}_{id}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn all_public_core_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<PromptInput>();
    assert_send_sync::<ChatMessage>();
    assert_send_sync::<FewShotExample>();
    assert_send_sync::<ShardSpan>();
    assert_send_sync::<DocPrompts>();
    assert_send_sync::<TaskResponseParser>();
    assert_send_sync::<PromptTemplate>();
    assert_send_sync::<TemplateEngine>();
    assert_send_sync::<UndefinedPolicy>();
    assert_send_sync::<BuiltinNormalizer>();
    assert_send_sync::<NormalizerKind>();
    assert_send_sync::<ShardMapperKind>();
    assert_send_sync::<WhitespaceTokenEstimator>();
    assert_send_sync::<BuiltinTaskCore>();
    assert_send_sync::<LabelledTaskCore>();
    assert_send_sync::<LlmCacheConfig>();
    assert_send_sync::<LlmCache>();
    assert_send_sync::<LlmCacheStats>();
    assert_send_sync::<MockBackend>();
    assert_send_sync::<HttpRequest>();
    assert_send_sync::<HttpResponse>();
    assert_send_sync::<RestConfig>();
    assert_send_sync::<RestBackend>();
    assert_send_sync::<RestProvider>();
    assert_send_sync::<HfModelFamily>();
    assert_send_sync::<HfModelConfig>();
    assert_send_sync::<HfBackend>();
    assert_send_sync::<ClosureBackend>();
    assert_send_sync::<ExternalBackendAdapter>();
    assert_send_sync::<LLMWrapper>();
    assert_send_sync::<NoOpTask>();
    assert_send_sync::<RawTask>();
    assert_send_sync::<RawShardReducer>();
    assert_send_sync::<RegisteredLlmTask>();

    #[cfg(feature = "rest")]
    assert_send_sync::<spacy_llm::UreqHttpTransport>();

    #[cfg(feature = "hf")]
    {
        assert_send_sync::<spacy_llm::HfLocalModelMetadata>();
        assert_send_sync::<spacy_llm::HfTokenizerAdapter>();
        assert_send_sync::<spacy_llm::HfLocalModelBundle>();
        assert_send_sync::<spacy_llm::HfLocalGeneratorAdapter>();
    }
}

#[test]
fn axis1_templates_readers_builtin_core_sharding_and_cache() {
    // 1. PromptTemplate & TemplateEngine (strict undefined rejection, filters, roundtrip)
    let mut engine = TemplateEngine::new();
    engine
        .register(
            "joined",
            "{%- set n = labels | length -%}Labels({{ n }}): {{ labels | join(', ') }} | {{ text }}",
        )
        .unwrap();
    let mut ctx = TemplateContext::new();
    ctx.insert(
        String::from("labels"),
        ExtValue::Array(vec![
            ExtValue::String(String::from("POS")),
            ExtValue::String(String::from("NEG")),
        ]),
    );
    ctx.insert(
        String::from("text"),
        ExtValue::String(String::from("Great")),
    );
    assert_eq!(
        engine.render("joined", &ctx).unwrap(),
        "Labels(2): POS, NEG | Great"
    );

    // Syntax error -> SpacyError::Config
    assert!(matches!(
        PromptTemplate::from_str("{% for x in %}").unwrap_err(),
        SpacyError::Config(_)
    ));
    // Undefined variable under Strict default -> SpacyError::InvalidInput
    let strict_tpl = PromptTemplate::from_str("Hello {{ unknown_key }}").unwrap();
    assert!(matches!(
        strict_tpl.render(&TemplateContext::new()).unwrap_err(),
        SpacyError::InvalidInput(_)
    ));
    // Deterministic serialization roundtrip
    let tpl_bytes = strict_tpl.to_bytes().unwrap();
    assert_eq!(PromptTemplate::from_bytes(&tpl_bytes).unwrap(), strict_tpl);

    // 2. FileReader.v1 & FewShotReader.v1 (JSON, JSON.gz, JSONL, JSONL.gz, YAML + errors)
    let dir = temp_dir("axis1");
    let tpl_path = dir.join("prompt.jinja");
    fs::write(&tpl_path, "Prompt: {{ text }}").unwrap();
    assert_eq!(read_file(&tpl_path).unwrap(), "Prompt: {{ text }}");
    assert!(matches!(
        read_file(dir.join("missing.jinja")).unwrap_err(),
        SpacyError::Io(_)
    ));
    let non_utf8 = dir.join("invalid.utf8");
    fs::write(&non_utf8, [0x80, 0xFF]).unwrap();
    assert!(matches!(
        read_file(&non_utf8).unwrap_err(),
        SpacyError::InvalidInput(_)
    ));

    let mut eg_map = BTreeMap::new();
    eg_map.insert(String::from("text"), ExtValue::String(String::from("2+2?")));
    eg_map.insert(String::from("reply"), ExtValue::String(String::from("4")));
    let eg_arr = ExtValue::Array(vec![ExtValue::Map(eg_map.clone())]);

    let json_p = dir.join("eg.json");
    let json_gz = dir.join("eg.json.gz");
    let jsonl_p = dir.join("eg.jsonl");
    let jsonl_gz = dir.join("eg.jsonl.gz");
    let yaml_p = dir.join("eg.yml");
    write_json(&json_p, &eg_arr).unwrap();
    write_json(&json_gz, &eg_arr).unwrap();
    write_jsonl(&jsonl_p, &[ExtValue::Map(eg_map.clone())]).unwrap();
    write_jsonl(&jsonl_gz, &[ExtValue::Map(eg_map)]).unwrap();
    fs::write(&yaml_p, "- text: '2+2?'\n  reply: '4'\n").unwrap();

    for p in [&json_p, &json_gz, &jsonl_p, &jsonl_gz, &yaml_p] {
        let loaded = read_fewshot_examples(p).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(
            loaded[0].get("reply"),
            Some(&ExtValue::String(String::from("4")))
        );
    }

    let bad_ext = dir.join("eg.csv");
    fs::write(&bad_ext, "text,reply\na,b\n").unwrap();
    assert!(matches!(
        read_fewshot_examples(&bad_ext).unwrap_err(),
        SpacyError::InvalidInput(_)
    ));
    let corrupt_json = dir.join("corrupt.json");
    fs::write(&corrupt_json, "{not valid json").unwrap();
    assert!(matches!(
        read_fewshot_examples(&corrupt_json).unwrap_err(),
        SpacyError::Serialization { .. }
    ));
    let bad_schema = dir.join("bad_schema.json");
    fs::write(&bad_schema, r#"{"text":"not-a-list"}"#).unwrap();
    assert!(matches!(
        read_fewshot_examples(&bad_schema).unwrap_err(),
        SpacyError::InvalidInput(_)
    ));

    // 3. BuiltinTaskCore, LabelledTaskCore, non-serializable Custom rejection, and sharding
    struct DummyNorm;
    impl Normalizer for DummyNorm {
        fn name(&self) -> &str {
            "dummy"
        }
        fn normalize(&self, value: &str) -> String {
            value.to_uppercase()
        }
    }

    let non_ser_core = BuiltinTaskCore::new(
        PromptTemplate::from_str(DEFAULT_RAW_TEMPLATE_V1).unwrap(),
        Vec::new(),
        ShardMapperKind::default(),
        NormalizerKind::custom(DummyNorm),
        TaskResponseParser::builtin("spacy.RawParser.v1"),
        spacy_infra::config::ConfigSection::new(),
    );
    assert!(!non_ser_core.is_serializable());
    assert!(matches!(
        non_ser_core.to_bytes(&[]).unwrap_err(),
        SpacyError::Serialization { .. }
    ));

    let non_ser_parser_core = BuiltinTaskCore::new(
        PromptTemplate::from_str(DEFAULT_RAW_TEMPLATE_V1).unwrap(),
        Vec::new(),
        ShardMapperKind::default(),
        NormalizerKind::default(),
        TaskResponseParser::custom(|_, resps| Ok(resps.to_vec())),
        spacy_infra::config::ConfigSection::new(),
    );
    assert!(matches!(
        non_ser_parser_core.to_bytes(&[]).unwrap_err(),
        SpacyError::Serialization { .. }
    ));

    let mut labelled = LabelledTaskCore::new(
        BuiltinTaskCore::new(
            PromptTemplate::from_str("{{ text }}").unwrap(),
            Vec::new(),
            ShardMapperKind::sharded(Some(5), 1.0).unwrap(),
            NormalizerKind::default(),
            TaskResponseParser::builtin("spacy.RawParser.v1"),
            spacy_infra::config::ConfigSection::new(),
        ),
        vec![String::from("PER"), String::from("ORG")],
        BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(
        labelled.add_label("", None).unwrap_err().code(),
        Some("E187")
    );
    assert_eq!(labelled.labels(), vec!["ORG", "PER"]);
    assert_eq!(labelled.match_label("  per "), Some("PER"));

    // 4. LlmCache (zero rejection, disk DocBin roundtrip, multithreaded safety)
    assert!(
        LlmCache::new(LlmCacheConfig {
            path: None,
            batch_size: 0,
            max_batches_in_mem: 2,
        })
        .is_err()
    );
    assert!(
        LlmCache::new(LlmCacheConfig {
            path: None,
            batch_size: 2,
            max_batches_in_mem: 0,
        })
        .is_err()
    );

    let cache_dir = dir.join("cache");
    let cache = Arc::new(
        LlmCache::new(LlmCacheConfig {
            path: Some(cache_dir.clone()),
            batch_size: 2,
            max_batches_in_mem: 2,
        })
        .unwrap(),
    );
    cache.initialize_prompt_template("tpl_v1").unwrap();

    let vocab = Arc::new(Vocab::new());
    register_raw_field_extension(&vocab, DEFAULT_RAW_FIELD, false).unwrap();

    std::thread::scope(|scope| {
        for tid in 0..4usize {
            let cache_ref = Arc::clone(&cache);
            let vocab_ref = Arc::clone(&vocab);
            scope.spawn(move || {
                let word = format!("doc_{tid}");
                let mut doc =
                    Doc::from_words(Arc::clone(&vocab_ref), &[word.as_str()], None).unwrap();
                doc.user_data_mut().insert(
                    UserDataKey::doc_ext(DEFAULT_RAW_FIELD),
                    ExtValue::String(format!("ans_{tid}")),
                );
                cache_ref.add(&doc, "fp", "mock").unwrap();
                let hit = cache_ref
                    .get(&doc, "fp", "mock", &vocab_ref)
                    .unwrap()
                    .expect("cached doc must be retrievable");
                assert_eq!(
                    hit.user_data()
                        .get(&UserDataKey::doc_ext(DEFAULT_RAW_FIELD)),
                    Some(&ExtValue::String(format!("ans_{tid}")))
                );
            });
        }
    });
    cache.flush().unwrap();
    assert!(cache_dir.join("index.jsonl").is_file());
    assert!(cache_dir.join("prompt_template.txt").is_file());

    // Reload from disk in fresh LlmCache and fresh Vocab
    let reloaded_cache = LlmCache::new(LlmCacheConfig {
        path: Some(cache_dir.clone()),
        batch_size: 2,
        max_batches_in_mem: 2,
    })
    .unwrap();
    reloaded_cache.initialize_prompt_template("tpl_v1").unwrap();
    assert!(reloaded_cache.initialize_prompt_template("tpl_v2").is_err());
    let fresh_vocab = Arc::new(Vocab::new());
    ensure_raw_field_extension(&fresh_vocab, DEFAULT_RAW_FIELD).unwrap();
    let probe = Doc::from_words(Arc::clone(&fresh_vocab), &["doc_0"], None).unwrap();
    let restored = reloaded_cache
        .get(&probe, "fp", "mock", &fresh_vocab)
        .unwrap()
        .expect("persisted doc must hit on reload");
    assert_eq!(
        restored.ext().get(DEFAULT_RAW_FIELD).unwrap(),
        ExtValue::String(String::from("ans_0"))
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn axis2_llm_wrapper_noop_raw_config_disk_threads_and_errors() {
    let dir = temp_dir("axis2");
    let cache_dir = dir.join("llm_cache");
    let examples_path = dir.join("raw_examples.jsonl");
    let mut ex_map = BTreeMap::new();
    ex_map.insert(String::from("text"), ExtValue::String(String::from("1+1")));
    ex_map.insert(String::from("reply"), ExtValue::String(String::from("2")));
    write_jsonl(&examples_path, &[ExtValue::Map(ex_map)]).unwrap();

    // 1. Config-driven assembly with Raw.v1 + FewShotReader.v1 + Mock.v1 + BatchCache.v1 + save_io
    let cfg_str = format!(
        r#"
[nlp]
lang = "en"
pipeline = ["llm"]

[components]

[components.llm]
factory = "llm"
save_io = true

[components.llm.task]
@llm_tasks = "spacy.Raw.v1"
field = "custom_reply"

[components.llm.task.examples]
@misc = "spacy.FewShotReader.v1"
path = "{}"

[components.llm.model]
@llm_models = "spacy.Mock.v1"
responses = ["first-answer", "second-answer"]

[components.llm.cache]
@llm_misc = "spacy.BatchCache.v1"
path = "{}"
batch_size = 2
max_batches_in_mem = 2
"#,
        examples_path.display(),
        cache_dir.display()
    );
    let cfg = Config::from_str(&cfg_str).unwrap();
    let nlp = from_config(&cfg).unwrap();

    // Dynamic assigns on LLMWrapper include custom_reply + doc._.llm_io
    {
        let pipe = nlp.get_pipe("llm").unwrap();
        let wrapper = pipe.as_any().downcast_ref::<LLMWrapper>().unwrap();
        let assigns = wrapper.assigns();
        assert!(assigns.contains(&String::from("doc._.custom_reply")));
        assert!(assigns.contains(&String::from("doc._.llm_io")));
        assert!(!wrapper.is_trainable());
        assert!(wrapper.is_serializable());
    }

    // Call + pipe + DocBin(store_user_data = true) roundtrip into a fresh Vocab
    let docs: Vec<Doc> = nlp
        .pipe(vec![String::from("Alpha text"), String::from("Beta text")])
        .collect::<spacy_infra::error::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(
        docs[0].ext().get("custom_reply").unwrap(),
        ExtValue::String(String::from("first-answer"))
    );
    assert_eq!(
        docs[1].ext().get("custom_reply").unwrap(),
        ExtValue::String(String::from("second-answer"))
    );
    // Verify doc._.llm_io structure
    let io_val = docs[0].ext().get(DEFAULT_LLM_IO_ATTR).unwrap();
    match io_val {
        ExtValue::Map(root) => match root.get("llm") {
            Some(ExtValue::Map(entry)) => {
                assert!(matches!(entry.get("prompt"), Some(ExtValue::Array(_))));
                assert_eq!(
                    entry.get("response"),
                    Some(&ExtValue::Array(vec![ExtValue::String(String::from(
                        "first-answer"
                    ))]))
                );
            }
            other => panic!("unexpected llm_io entry: {other:?}"),
        },
        other => panic!("unexpected llm_io value: {other:?}"),
    }

    // DocBin roundtrip into brand-new Vocab
    let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
    for doc in &docs {
        bin.add(doc).unwrap();
    }
    let bin_bytes = bin.to_bytes().unwrap();
    let fresh_vocab = Arc::new(Vocab::new());
    ensure_llm_io_extension(&fresh_vocab).unwrap();
    ensure_raw_field_extension(&fresh_vocab, "custom_reply").unwrap();
    let restored_docs = DocBin::from_bytes(&bin_bytes)
        .unwrap()
        .get_docs(fresh_vocab)
        .unwrap();
    assert_eq!(
        restored_docs[0].ext().get("custom_reply").unwrap(),
        ExtValue::String(String::from("first-answer"))
    );
    assert!(matches!(
        restored_docs[0].ext().get(DEFAULT_LLM_IO_ATTR).unwrap(),
        ExtValue::Map(_)
    ));

    // Cache hit check: re-running same text returns cached answer without advancing mock cursor
    let cached_doc = nlp.call("Alpha text").unwrap();
    assert_eq!(
        cached_doc.ext().get("custom_reply").unwrap(),
        ExtValue::String(String::from("first-answer"))
    );

    // Disk roundtrip via to_disk -> load_from_disk
    let model_dir = dir.join("saved_nlp");
    nlp.to_disk(&model_dir, &[]).unwrap();
    let reloaded = load_from_disk(&model_dir).unwrap();
    let reloaded_doc = reloaded.call("Alpha text").unwrap();
    assert_eq!(
        reloaded_doc.ext().get("custom_reply").unwrap(),
        ExtValue::String(String::from("first-answer"))
    );

    // 2. Multithreaded Arc<Language> determinism + multi-shard RawTask reduction
    let vocab = Arc::new(Vocab::new());
    let mock = Arc::new(
        MockBackend::from_fn(|batch| {
            Ok(batch
                .iter()
                .map(|shards| {
                    shards
                        .iter()
                        .enumerate()
                        .map(|(i, _)| format!("shard{i}"))
                        .collect()
                })
                .collect())
        })
        .with_context_length(Some(10)),
    );
    let raw_task = RawTask::new(
        PromptTemplate::from_str("{{ text }}").unwrap(),
        DEFAULT_RAW_FIELD,
        Vec::new(),
        ShardMapperKind::sharded(Some(3), 1.0).unwrap(),
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.RawParser.v1"),
    )
    .unwrap();
    let wrapper = Arc::new(
        LLMWrapper::new(
            "llm_sharded",
            Arc::clone(&vocab),
            Box::new(raw_task),
            mock,
            LlmCache::disabled().unwrap(),
            true,
            true,
        )
        .unwrap(),
    );

    let thread_results: Vec<ExtValue> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let w = Arc::clone(&wrapper);
                let v = Arc::clone(&vocab);
                scope.spawn(move || {
                    let mut d =
                        Doc::from_words(v, &["one", "two", "three", "four", "five", "six"], None)
                            .unwrap();
                    w.call(&mut d).unwrap();
                    d.ext().get(DEFAULT_RAW_FIELD).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for val in &thread_results {
        assert_eq!(val, &ExtValue::String(String::from("shard0 shard1")));
    }

    // 3. NoOpTask (empty prompt, Doc unchanged) + exclude serialization + non-serializable Custom rejection
    let noop_mock = Arc::new(MockBackend::fixed("ignored"));
    let mut noop_wrapper = LLMWrapper::new(
        "llm_noop",
        Arc::clone(&vocab),
        Box::new(NoOpTask::new()),
        Arc::clone(&noop_mock) as Arc<dyn spacy_llm::LlmBackend>,
        LlmCache::disabled().unwrap(),
        false,
        true,
    )
    .unwrap();
    let mut noop_doc = Doc::from_words(Arc::clone(&vocab), &["unchanged"], Some(&[false])).unwrap();
    noop_wrapper.call(&mut noop_doc).unwrap();
    assert_eq!(noop_doc.text(), "unchanged");
    assert_eq!(
        noop_mock.recorded_prompts().unwrap()[0][0][0],
        PromptInput::text("")
    );

    // Exclude serialization roundtrip ("vocab" excluded)
    let bytes_excl = noop_wrapper.to_bytes(&["vocab"]).unwrap();
    noop_wrapper.from_bytes(&bytes_excl, &["vocab"]).unwrap();

    // Non-serializable custom parser inside RawTask -> SpacyError::Serialization
    let non_ser_task = RawTask::new(
        PromptTemplate::from_str("{{ text }}").unwrap(),
        DEFAULT_RAW_FIELD,
        Vec::new(),
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::custom(|_, r| Ok(r.to_vec())),
    )
    .unwrap();
    let non_ser_wrapper = LLMWrapper::new(
        "llm_custom",
        Arc::clone(&vocab),
        Box::new(non_ser_task),
        Arc::new(MockBackend::fixed("x")),
        LlmCache::disabled().unwrap(),
        false,
        true,
    )
    .unwrap();
    assert!(!non_ser_wrapper.is_serializable());
    assert!(matches!(
        non_ser_wrapper.to_bytes(&[]).unwrap_err(),
        SpacyError::Serialization { .. }
    ));

    // 4. Unsupported Python wrapper rejection & TrainingDispatchRegistry scoring skeleton
    let hub = llm_registry_hub().unwrap();
    let langchain_query_cfg = Config::from_str(
        r#"
[q]
@llm_queries = "spacy.CallLangChain.v1"
"#,
    )
    .unwrap();
    assert!(matches!(
        langchain_query_cfg.resolve(&hub).unwrap_err(),
        SpacyError::Config(_)
    ));

    let langchain_model_cfg = Config::from_str(
        r#"
[nlp]
lang = "en"
pipeline = ["llm"]

[components]

[components.llm]
factory = "llm"

[components.llm.task]
@llm_tasks = "spacy.NoOp.v1"

[components.llm.model]
@llm_models = "langchain.OpenAI.v1"
name = "gpt-4"
"#,
    )
    .unwrap();
    assert!(matches!(
        from_config(&langchain_model_cfg).unwrap_err(),
        SpacyError::Config(_)
    ));

    // Scorable dispatch skeleton
    let dispatch = llm_dispatch_registry();
    let pred = Doc::from_words(Arc::clone(&vocab), &["hi"], None).unwrap();
    let gold = Doc::from_words(Arc::clone(&vocab), &["hi"], None).unwrap();
    let eg = Example::new(pred, gold).unwrap();
    let scores = dispatch.score_pipe(&noop_wrapper, &[eg]).unwrap().unwrap();
    assert!(scores.is_empty());

    // Duplicate register_llm_io_extension without force returns E090
    let v_ext = Vocab::new();
    register_llm_io_extension(&v_ext, false).unwrap();
    assert_eq!(
        register_llm_io_extension(&v_ext, false).unwrap_err().code(),
        Some("E090")
    );

    // Caller custom registry precedence in blank_with_options & from_config_with_options
    let empty_hub = RegistryHub::new();
    let custom_factories = llm_factory_registry().unwrap();
    let blank_nlp =
        blank_with_options("en", None, Some(&custom_factories), Some(&empty_hub)).unwrap();
    assert_eq!(blank_nlp.lang(), "en");
    // Using empty_hub for config with @llm_tasks fails because caller's hub takes precedence
    assert!(
        from_config_with_options(
            &cfg,
            FromConfigOptions {
                factory_registry: Some(&custom_factories),
                registry_hub: Some(&empty_hub),
                ..FromConfigOptions::default()
            }
        )
        .is_err()
    );

    let _ = CALL_LANGCHAIN_QUERY_FACTORY;
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "rest")]
#[test]
fn rest_ureq_local_tcp_mock_server_auth_retry_and_strict_errors() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    use spacy_llm::{LlmBackend, UreqHttpTransport};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_auth: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_auth_srv = Arc::clone(&captured_auth);

    // Serve 5 deterministic requests:
    // 1: 429 Too Many Requests
    // 2: 500 Internal Server Error
    // 3: 200 OK (valid OpenAI chat JSON)
    // 4: 401 Unauthorized (strict error propagation)
    // 5: 200 OK with malformed schema (missing choices -> strict error)
    let server = thread::spawn(move || {
        let responses: [(&str, &str); 5] = [
            (
                "429 Too Many Requests",
                r#"{"error":{"message":"rate limit"}}"#,
            ),
            (
                "500 Internal Server Error",
                r#"{"error":{"message":"server busy"}}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"mock-http-ok"}}]}"#,
            ),
            ("401 Unauthorized", r#"{"error":{"message":"bad key"}}"#),
            ("200 OK", r#"{"unexpected_field":true}"#),
        ];

        for (status, body) in responses {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(&buf[..n]).to_string();
            for line in req_text.lines() {
                if line.to_ascii_lowercase().starts_with("authorization:") {
                    captured_auth_srv
                        .lock()
                        .unwrap()
                        .push(line.trim().to_string());
                }
            }
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(reply.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    // 1. Retry 429 -> 500 -> 200 succeeds via real UreqHttpTransport
    let mut cfg = RestConfig::new(RestProvider::OpenAiChat, "gpt-4");
    cfg.endpoint = format!("http://{addr}/v1/chat/completions");
    cfg.api_key = Some(String::from("secret-demo-token"));
    cfg.max_tries = 4;
    cfg.interval = 0.005;
    cfg.max_request_time = 5.0;
    cfg.strict = true;

    let backend =
        RestBackend::with_transport(cfg.clone(), Arc::new(UreqHttpTransport::new())).unwrap();
    let res = backend
        .query(&[vec![PromptInput::text("Hello mock server")]])
        .unwrap();
    assert_eq!(res, vec![vec!["mock-http-ok"]]);

    // 2. HTTP 401 is not retried and propagates an explicit error under strict == true
    let err_401 = backend
        .query(&[vec![PromptInput::text("trigger 401")]])
        .unwrap_err();
    assert!(matches!(err_401, SpacyError::InvalidInput(_)));
    assert!(err_401.to_string().contains("401"));

    // 3. Malformed JSON response schema fails explicitly under strict == true
    let err_schema = backend
        .query(&[vec![PromptInput::text("trigger bad schema")]])
        .unwrap_err();
    assert!(matches!(err_schema, SpacyError::InvalidInput(_)));

    server.join().unwrap();
    let auth_headers = captured_auth.lock().unwrap();
    assert!(auth_headers.len() >= 3);
    assert!(
        auth_headers
            .iter()
            .all(|h| h.to_ascii_lowercase().contains("bearer secret-demo-token"))
    );

    // 4. Missing API key under strict == true fails with SpacyError::Config
    let mut missing_key_cfg = RestConfig::new(RestProvider::Anthropic, "claude-2");
    missing_key_cfg.endpoint = format!("http://{addr}/v1/complete");
    missing_key_cfg.api_key = None;
    missing_key_cfg.strict = true;
    let missing_backend = RestBackend::new(missing_key_cfg).unwrap();
    // Only assert Config error when ANTHROPIC_API_KEY is not set in environment
    if std::env::var("ANTHROPIC_API_KEY").is_err() {
        assert!(matches!(
            missing_backend
                .query(&[vec![PromptInput::text("hi")]])
                .unwrap_err(),
            SpacyError::Config(_)
        ));
    }
}

#[cfg(feature = "hf")]
#[test]
fn hf_local_dir_validation_tokenizer_roundtrip_and_pickle_rejection() {
    use spacy_llm::{HfLocalGeneratorAdapter, HfLocalModelBundle};

    let dir = temp_dir("hf_valid");
    // Minimal config.json
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"llama","vocab_size":4}"#,
    )
    .unwrap();

    // Minimal valid Hugging Face tokenizer.json (WordLevel)
    let tokenizer_json = r###"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
  "model": {
    "type": "WordLevel",
    "vocab": {"[UNK]": 0, "hello": 1, "rust": 2, "world": 3},
    "unk_token": "[UNK]"
  }
}"###;
    fs::write(dir.join("tokenizer.json"), tokenizer_json).unwrap();

    // Minimal valid .safetensors file (1 float32 tensor of shape [2])
    let raw_f32: Vec<u8> = [1.0f32, 2.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let tensor_view =
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], &raw_f32).unwrap();
    let st_bytes = safetensors::serialize([("embed.weight", tensor_view)], None).unwrap();
    fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

    // Load and validate bundle
    let bundle = HfLocalModelBundle::load_from_dir(&dir).unwrap();
    assert_eq!(bundle.metadata.model_type.as_deref(), Some("llama"));
    assert_eq!(bundle.metadata.vocab_size, 4);
    assert_eq!(bundle.metadata.tensor_count, 1);

    let adapter = HfLocalGeneratorAdapter::new("local-llama", bundle, |ids, _| {
        // Reverse token IDs deterministically
        let mut out = ids.to_vec();
        out.reverse();
        Ok(out)
    });
    let mut hf_cfg = HfModelConfig::for_family(HfModelFamily::Llama2, "Llama-2-7b-hf").unwrap();
    hf_cfg.model_dir = Some(dir.clone());
    let hf_backend = Arc::new(HfBackend::new(hf_cfg, Arc::new(adapter)).unwrap());

    let vocab = Arc::new(Vocab::new());
    let raw_task = RawTask::new(
        PromptTemplate::from_str("{{ text }}").unwrap(),
        DEFAULT_RAW_FIELD,
        Vec::new(),
        ShardMapperKind::Doc,
        NormalizerKind::default(),
        TaskResponseParser::builtin("spacy.RawParser.v1"),
    )
    .unwrap();
    let wrapper = LLMWrapper::new(
        "llm_hf",
        Arc::clone(&vocab),
        Box::new(raw_task),
        hf_backend,
        LlmCache::disabled().unwrap(),
        false,
        true,
    )
    .unwrap();

    let mut doc = Doc::from_words(Arc::clone(&vocab), &["hello", "rust"], None).unwrap();
    wrapper.call(&mut doc).unwrap();
    assert_eq!(
        doc.ext().get(DEFAULT_RAW_FIELD).unwrap(),
        ExtValue::String(String::from("rust hello"))
    );

    // Pickle weight files (.bin, .pt, .pth) must be strictly rejected
    let pickle_dir = temp_dir("hf_pickle");
    fs::write(pickle_dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    fs::write(pickle_dir.join("tokenizer.json"), tokenizer_json).unwrap();
    fs::write(pickle_dir.join("pytorch_model.bin"), b"not-safetensors").unwrap();
    let err = HfLocalModelBundle::load_from_dir(&pickle_dir).unwrap_err();
    assert!(matches!(err, SpacyError::Serialization { .. }));

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&pickle_dir);
}
