//! `Language::from_config` and `Language::from_config_with_options` assembly (`DQ-78`, `DQ-79`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::vectors::{FloretConfig, Vectors, VectorsMode};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;

use crate::defaults::LanguageDefaults;
use crate::diag::emit_warning;
use crate::lang::{LanguageRegistry, builtin_language_spec};
use crate::pipeline::FactoryRegistry;
use crate::tokenizer::DocTokenizer;

use super::meta::LanguageMeta;
use super::{
    AddPipeOptions, BeforeCreationCallback, DEFAULT_BATCH_SIZE, DocTokenizerFactory, Language,
    LanguageCallback, PipeEntry, PipePosition, TokenizerFactory, VectorsFactory,
};

// DD:DQ-78 — Assemble Language from Config with language defaults merge, overrides, interpolation, callbacks, @tokenizers, and source copy.
// DD:rej:reflection-fill-config — Replace runtime signature reflection auto_fill with LanguageDefaults and FactoryMeta::default_config merge.
// DD:DQ-122 — Resolve [nlp.vectors] built-in spacy.Vectors.v1 and RegistryHub VectorsFactory configurations.
// DD:DQ-232 — Resolve [nlp.tokenizer] via DocTokenizerFactory first and TokenizerFactory second without silent fallback.

const DEFAULT_TOKENIZER_FACTORY: &str = "spacy.Tokenizer.v1";
const DEFAULT_VECTORS_FACTORY: &str = "spacy.Vectors.v1";

/// Options configuring [`Language::from_config_with_options`] and [`Language::load_from_disk`].
#[derive(Debug, Default)]
pub struct FromConfigOptions<'a> {
    /// Optional pre-existing shared [`Vocab`] (`E150` if its non-empty language conflicts).
    pub vocab: Option<Arc<Vocab>>,
    /// Component names to disable after assembly (merged with `[nlp] disabled`).
    pub disable: Vec<String>,
    /// Optional explicit list of components to keep enabled (`Some(vec![])` disables all).
    pub enable: Option<Vec<String>>,
    /// Component or serialization names to exclude from creation/loading.
    pub exclude: Vec<String>,
    /// Optional metadata overrides applied onto defaults.
    pub meta: Option<LanguageMeta>,
    /// Dot-path config overrides applied after merging user config over language defaults.
    pub overrides: BTreeMap<String, ConfigValue>,
    /// Optional custom [`LanguageRegistry`] (defaults to built-in `"xx"` lookup).
    pub lang_registry: Option<&'a LanguageRegistry>,
    /// Optional custom [`FactoryRegistry`] (defaults to [`FactoryRegistry::with_builtins`]).
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional [`RegistryHub`] used to resolve custom `@tokenizers` and `[nlp]` `@callbacks`.
    pub registry_hub: Option<&'a RegistryHub>,
}

impl<'a> FromConfigOptions<'a> {
    /// Create empty default [`FromConfigOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

pub(crate) fn assemble_from_config(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    // 1. Validate presence of [nlp] section (E985).
    let nlp_sec = config.get_section("nlp").map_err(|_| {
        SpacyError::domain(
            "E985",
            String::from("Can't load model from config file: no [nlp] section found."),
        )
    })?;

    // 2. Extract target language code (from overrides or [nlp] lang) -> E993 if missing/null.
    let lang_code = extract_target_lang(nlp_sec, &options.overrides)?;

    // 3. Resolve LanguageSpec via custom registry or built-in lookup -> E048 if missing.
    let spec = match options.lang_registry {
        Some(reg) => reg.get(&lang_code)?,
        None => builtin_language_spec(&lang_code)?,
    };
    let mut defaults = spec.defaults();

    // 4. Merge user config over language defaults, apply dot-path overrides, and interpolate.
    let mut merged = defaults.config.merge(config)?;
    if !options.overrides.is_empty() {
        merged.apply_overrides(&options.overrides)?;
    }
    let interpolated = merged.interpolate()?;

    let interp_nlp = interpolated.get_section("nlp").map_err(|_| {
        SpacyError::domain(
            "E985",
            String::from("Can't load model from config file: no [nlp] section found."),
        )
    })?;

    // Verify [nlp] lang matches resolved language spec (E958).
    let final_lang = match interp_nlp.get("lang") {
        Some(ConfigValue::String(s)) if !s.is_empty() => s.as_str(),
        Some(ConfigValue::Null) | None => {
            return Err(SpacyError::domain(
                "E993",
                String::from(
                    "The config for the nlp object needs to include a key `lang` specifying the code of the language to initialize it with - this can't be None.",
                ),
            ));
        }
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected string for [nlp] lang, found {other:?}"
            )));
        }
    };
    if final_lang != spec.lang_code() {
        return Err(SpacyError::domain(
            "E958",
            format!(
                "Language code defined in config ({final_lang}) does not match language code of current Language spec ({}).",
                spec.lang_code()
            ),
        ));
    }

    // 5. Execute optional [nlp] before_creation callback (E943 on wrong return type).
    if let Some(cb) = resolve_before_creation_callback(interp_nlp, options.registry_hub)? {
        defaults = cb.call(defaults)?;
    }

    // 6. Create or validate injected Vocab (E150 on language conflict).
    let vocab_injected = options.vocab.is_some();
    let vocab = match options.vocab {
        Some(v) => {
            if !defaults.lang.is_empty() && !v.lang().is_empty() && v.lang() != defaults.lang {
                return Err(SpacyError::domain(
                    "E150",
                    format!(
                        "The language of the `nlp` object and the `vocab` should be the same, but found '{}' and '{}' respectively.",
                        defaults.lang,
                        v.lang()
                    ),
                ));
            }
            v
        }
        None => defaults.create_vocab()?,
    };

    // 7. Resolve [nlp.vectors] (@vectors built-in or RegistryHub VectorsFactory).
    if let Some(resolved_vecs) = resolve_nlp_vectors(interp_nlp, &vocab, options.registry_hub)?
        && !vocab_injected
    {
        vocab.set_vectors(resolved_vecs)?;
    }

    // 8. Resolve [nlp.tokenizer] (@tokenizers factory or built-in default).
    let tokenizer = resolve_nlp_tokenizer(interp_nlp, &defaults, &vocab, options.registry_hub)?;

    // 9. Determine batch_size from [nlp] batch_size.
    let batch_size = parse_nlp_batch_size(interp_nlp)?;

    // 10. Assemble initial Language instance.
    let factories = match options.factory_registry {
        Some(reg) => reg.clone(),
        None => FactoryRegistry::with_builtins(),
    };
    let meta = match options.meta {
        Some(user_meta) => LanguageMeta::with_user_overrides(user_meta, &defaults.lang),
        None => LanguageMeta::for_lang(&defaults.lang),
    };

    let mut nlp = Language::from_parts(
        defaults.lang.clone(),
        vocab,
        tokenizer,
        interpolated.clone(),
        meta,
        batch_size,
        factories,
    );

    // 11. Execute optional [nlp] after_creation callback (E942 on wrong return type).
    if let Some(cb) = resolve_language_callback(interp_nlp, "after_creation", options.registry_hub)?
    {
        nlp = cb.call(nlp)?;
    }

    // 12. Build pipeline components in [nlp] pipeline order.
    let pipeline_names = parse_string_list(interp_nlp.get("pipeline"), "nlp.pipeline")?;
    let empty_components = ConfigSection::new();
    let components_sec = match interpolated.get_section("components") {
        Ok(sec) => sec,
        Err(_) => &empty_components,
    };
    let exclude_set: BTreeSet<&str> = options.exclude.iter().map(String::as_str).collect();
    let mut source_cache: BTreeMap<PathBuf, Language> = BTreeMap::new();

    for pipe_name in &pipeline_names {
        let Some(ConfigValue::Section(pipe_sec)) = components_sec.get(pipe_name) else {
            let opts: Vec<&str> = components_sec.keys().collect();
            return Err(SpacyError::domain(
                "E956",
                format!(
                    "Can't find component '{pipe_name}' in [components] block in the config. Available components: {}",
                    opts.join(", ")
                ),
            ));
        };

        if exclude_set.contains(pipe_name.as_str()) {
            continue;
        }

        let has_factory = pipe_sec.contains_key("factory");
        let has_source = pipe_sec.contains_key("source");
        if !has_factory && !has_source {
            return Err(SpacyError::domain(
                "E984",
                format!(
                    "Invalid component config for '{pipe_name}': component block needs either a key `factory` or a key `source`."
                ),
            ));
        }

        if has_factory {
            let factory_name = match pipe_sec.get("factory") {
                Some(ConfigValue::String(s)) => s.clone(),
                other => {
                    return Err(SpacyError::Config(format!(
                        "expected string for [components.{pipe_name}] factory, found {other:?}"
                    )));
                }
            };
            let mut pipe_cfg = pipe_sec.clone();
            pipe_cfg.remove("factory");
            nlp.add_pipe_with_hub(
                &factory_name,
                AddPipeOptions {
                    name: Some(pipe_name.clone()),
                    position: PipePosition::Last,
                    config: pipe_cfg,
                },
                options.registry_hub,
            )?;
        } else {
            let source_str = match pipe_sec.get("source") {
                Some(ConfigValue::String(s)) => s.as_str(),
                other => {
                    return Err(SpacyError::Config(format!(
                        "expected string for [components.{pipe_name}] source, found {other:?}"
                    )));
                }
            };
            let source_path = Path::new(source_str);
            if !source_path.is_dir() {
                return Err(SpacyError::domain(
                    "E050",
                    format!(
                        "Can't find model '{source_str}'. It doesn't seem to be a valid path to a local model directory."
                    ),
                ));
            }

            let source_comp_name = match pipe_sec.get("component") {
                Some(ConfigValue::String(s)) => s.as_str(),
                Some(ConfigValue::Null) | None => pipe_name.as_str(),
                other => {
                    return Err(SpacyError::Config(format!(
                        "expected string for [components.{pipe_name}] component, found {other:?}"
                    )));
                }
            };

            let canonical = source_path.to_path_buf();
            if !source_cache.contains_key(&canonical) {
                let loaded = Language::load_from_disk(
                    &canonical,
                    FromConfigOptions {
                        vocab: Some(Arc::clone(nlp.vocab())),
                        exclude: vec![String::from("lookups")],
                        lang_registry: options.lang_registry,
                        factory_registry: options.factory_registry,
                        registry_hub: options.registry_hub,
                        ..FromConfigOptions::default()
                    },
                )?;
                source_cache.insert(canonical.clone(), loaded);
            }

            // INVARIANT: `canonical` was inserted into `source_cache` immediately above if absent.
            let source_nlp = source_cache
                .get_mut(&canonical)
                .expect("cached source pipeline must exist");

            copy_component_from_source(&mut nlp, source_nlp, source_comp_name, pipe_name, false)?;
        }
    }

    // 13. Resolve disabled / enable / exclude component status (W123, E1042).
    let cfg_disabled = parse_string_list(interp_nlp.get("disabled"), "nlp.disabled")?;
    let cfg_enabled = parse_string_list(interp_nlp.get("enabled"), "nlp.enabled")?;

    let mut combined_disable: BTreeSet<String> = cfg_disabled.into_iter().collect();
    for name in &options.disable {
        combined_disable.insert(name.clone());
    }

    let resolved_disabled: BTreeSet<String> = match &options.enable {
        Some(enable_list) => {
            if !cfg_enabled.is_empty() {
                let enable_set: BTreeSet<&str> = enable_list.iter().map(String::as_str).collect();
                if !cfg_enabled.iter().all(|e| enable_set.contains(e.as_str())) {
                    emit_warning(
                        "W123",
                        &format!(
                            "Argument `enable` with value {enable_list:?} does not contain all values specified in the config option `enabled` ({cfg_enabled:?})."
                        ),
                    );
                }
            }
            resolve_component_status(&combined_disable, enable_list, &pipeline_names)?
        }
        None => combined_disable,
    };

    let present_names: BTreeSet<String> = nlp
        .components
        .iter()
        .map(|entry| entry.name.clone())
        .collect();
    nlp.disabled = resolved_disabled
        .into_iter()
        .filter(|name| !exclude_set.contains(name.as_str()) && present_names.contains(name))
        .collect();

    // Sync final config and meta state.
    nlp.sync_config_and_meta();

    // 14. Execute optional [nlp] after_pipeline_creation callback (E942 on wrong return type).
    if let Some(cb) =
        resolve_language_callback(interp_nlp, "after_pipeline_creation", options.registry_hub)?
    {
        nlp = cb.call(nlp)?;
    }

    Ok(nlp)
}

/// Copy a component (moving ownership) from `source` into `target` under `new_name`.
pub(crate) fn copy_component_from_source(
    target: &mut Language,
    source: &mut Language,
    source_name: &str,
    new_name: &str,
    warn_vectors: bool,
) -> Result<()> {
    if warn_vectors {
        let target_vecs = target.vocab().with_vectors(Clone::clone)?;
        let source_vecs = source.vocab().with_vectors(Clone::clone)?;
        if target_vecs != source_vecs {
            emit_warning(
                "W113",
                &format!(
                    "Sourced component '{source_name}' may not work as expected: source vectors are not identical to current pipeline vectors."
                ),
            );
        }
    }

    let Some(idx) = source.components.iter().position(|e| e.name == source_name) else {
        let opts = source.component_names().join(", ");
        let model_label = format!("{}_{}", source.meta().lang, source.meta().name);
        return Err(SpacyError::domain(
            "E944",
            format!(
                "Can't copy pipeline component '{source_name}' from source '{model_label}': not found in pipeline. Available components: {opts}"
            ),
        ));
    };

    if target.components.iter().any(|e| e.name == new_name) {
        let opts = target.component_names().join(", ");
        return Err(SpacyError::domain(
            "E007",
            format!("'{new_name}' already exists in pipeline. Existing names: [{opts}]"),
        ));
    }

    // Copy any strings from source vocab into target vocab if they do not share a StringStore.
    if !Arc::ptr_eq(target.vocab().strings(), source.vocab().strings()) {
        for s in source.vocab().strings().strings()? {
            target.vocab().strings().add(s.as_ref())?;
        }
    }

    let mut entry = source.components.remove(idx);
    source.disabled.remove(source_name);
    source.sync_config_and_meta();

    entry.name = new_name.to_string();
    target.components.push(PipeEntry {
        name: entry.name,
        pipe: entry.pipe,
        meta: entry.meta,
        config: entry.config,
    });
    target.sync_config_and_meta();
    Ok(())
}

fn extract_target_lang(
    nlp_sec: &ConfigSection,
    overrides: &BTreeMap<String, ConfigValue>,
) -> Result<String> {
    let val = overrides.get("nlp.lang").or_else(|| nlp_sec.get("lang"));
    match val {
        Some(ConfigValue::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(ConfigValue::Null) | None => Err(SpacyError::domain(
            "E993",
            String::from(
                "The config for the nlp object needs to include a key `lang` specifying the code of the language to initialize it with - this can't be None.",
            ),
        )),
        Some(ConfigValue::String(_)) => Err(SpacyError::domain(
            "E993",
            String::from(
                "The config for the nlp object needs to include a non-empty key `lang` specifying the code of the language to initialize it with.",
            ),
        )),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for [nlp] lang, found {other:?}"
        ))),
    }
}

fn resolve_nlp_vectors(
    nlp_sec: &ConfigSection,
    vocab: &Arc<Vocab>,
    registry_hub: Option<&RegistryHub>,
) -> Result<Option<Vectors>> {
    let Some(val) = nlp_sec.get("vectors") else {
        return Ok(None);
    };
    match val {
        ConfigValue::Null => Ok(None),
        ConfigValue::Section(sec) => {
            if sec.is_empty() {
                return Ok(None);
            }
            let Some(ConfigValue::String(factory_name)) = sec.get("@vectors") else {
                return Err(SpacyError::Config(String::from(
                    "[nlp.vectors] section must declare a string '@vectors' key",
                )));
            };

            if factory_name == DEFAULT_VECTORS_FACTORY {
                if let Some(hub) = registry_hub
                    && hub.contains("vectors", DEFAULT_VECTORS_FACTORY)
                {
                    let factory = resolve_section_object::<VectorsFactory>(sec, hub, "vectors")?;
                    return Ok(Some(factory.call(vocab)?));
                }
                return Ok(Some(build_builtin_vectors(sec)?));
            }

            let Some(hub) = registry_hub else {
                return Err(SpacyError::Registry(format!(
                    "cannot resolve @vectors = '{factory_name}' without a RegistryHub"
                )));
            };
            let factory = resolve_section_object::<VectorsFactory>(sec, hub, "vectors")?;
            Ok(Some(factory.call(vocab)?))
        }
        other => Err(SpacyError::Config(format!(
            "expected [nlp.vectors] to be a section or null, found {other:?}"
        ))),
    }
}

fn build_builtin_vectors(sec: &ConfigSection) -> Result<Vectors> {
    let name = match sec.get("name") {
        None | Some(ConfigValue::Null) => None,
        Some(ConfigValue::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected string or null for [nlp.vectors] name, found {other:?}"
            )));
        }
    };

    let mode = match sec.get("mode") {
        None | Some(ConfigValue::Null) => VectorsMode::Default,
        Some(ConfigValue::String(s)) => VectorsMode::parse(s)?,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected string for [nlp.vectors] mode, found {other:?}"
            )));
        }
    };

    let (rows, width) = parse_vectors_shape(sec)?;

    let attr = match sec.get("attr") {
        None | Some(ConfigValue::Null) => AttrId::Orth,
        Some(ConfigValue::String(s)) => AttrId::from_name(s).ok_or_else(|| {
            SpacyError::Config(format!(
                "unknown attribute name '{s}' in [nlp.vectors] attr"
            ))
        })?,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected string for [nlp.vectors] attr, found {other:?}"
            )));
        }
    };

    match mode {
        VectorsMode::Default => {
            let mut vecs = Vectors::with_shape(rows, width)?;
            vecs.set_name(name);
            vecs.set_attr(attr);
            Ok(vecs)
        }
        VectorsMode::Floret => {
            let defaults = FloretConfig::default();
            let floret = FloretConfig {
                minn: parse_optional_u32(sec, "minn", defaults.minn)?,
                maxn: parse_optional_u32(sec, "maxn", defaults.maxn)?,
                hash_count: parse_optional_u32(sec, "hash_count", defaults.hash_count)?,
                hash_seed: parse_optional_u32(sec, "hash_seed", defaults.hash_seed)?,
                bow: parse_optional_string(sec, "bow", &defaults.bow)?,
                eow: parse_optional_string(sec, "eow", &defaults.eow)?,
            };
            Vectors::new_floret_zeros(rows, width, floret, name, attr)
        }
    }
}

fn parse_vectors_shape(sec: &ConfigSection) -> Result<(usize, usize)> {
    if let Some(val) = sec.get("shape") {
        match val {
            ConfigValue::Null => {}
            ConfigValue::Array(items) if items.len() == 2 => {
                let r = parse_nonneg_usize(&items[0], "nlp.vectors.shape[0]")?;
                let w = parse_nonneg_usize(&items[1], "nlp.vectors.shape[1]")?;
                return Ok((r, w));
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "expected 2-element integer array for [nlp.vectors] shape, found {other:?}"
                )));
            }
        }
    }
    let rows = match sec.get("rows") {
        None | Some(ConfigValue::Null) => 0,
        Some(v) => parse_nonneg_usize(v, "nlp.vectors.rows")?,
    };
    let width = match sec.get("width") {
        None | Some(ConfigValue::Null) => 0,
        Some(v) => parse_nonneg_usize(v, "nlp.vectors.width")?,
    };
    Ok((rows, width))
}

fn parse_nonneg_usize(val: &ConfigValue, path: &str) -> Result<usize> {
    match val {
        ConfigValue::Int(n) if *n >= 0 => usize::try_from(*n)
            .map_err(|_| SpacyError::Config(format!("{path} value {n} exceeds platform usize"))),
        other => Err(SpacyError::Config(format!(
            "expected non-negative integer for {path}, found {other:?}"
        ))),
    }
}

fn parse_optional_u32(sec: &ConfigSection, key: &str, default: u32) -> Result<u32> {
    match sec.get(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(n)) if *n >= 0 => u32::try_from(*n)
            .map_err(|_| SpacyError::Config(format!("[nlp.vectors] {key} value {n} exceeds u32"))),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for [nlp.vectors] {key}, found {other:?}"
        ))),
    }
}

fn parse_optional_string(sec: &ConfigSection, key: &str, default: &str) -> Result<String> {
    match sec.get(key) {
        None | Some(ConfigValue::Null) => Ok(default.to_string()),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for [nlp.vectors] {key}, found {other:?}"
        ))),
    }
}

fn resolve_nlp_tokenizer(
    nlp_sec: &ConfigSection,
    defaults: &LanguageDefaults,
    vocab: &Arc<Vocab>,
    registry_hub: Option<&RegistryHub>,
) -> Result<Box<dyn DocTokenizer>> {
    let Some(val) = nlp_sec.get("tokenizer") else {
        return Ok(Box::new(defaults.create_tokenizer(Arc::clone(vocab))?));
    };
    let ConfigValue::Section(tok_sec) = val else {
        return Err(SpacyError::Config(format!(
            "expected [nlp.tokenizer] to be a section, found {val:?}"
        )));
    };
    let Some(ConfigValue::String(factory_name)) = tok_sec.get("@tokenizers") else {
        return Err(SpacyError::Config(String::from(
            "[nlp.tokenizer] section must declare a string '@tokenizers' key",
        )));
    };

    if factory_name == DEFAULT_TOKENIZER_FACTORY && tok_sec.len() == 1 {
        if let Some(hub) = registry_hub
            && hub.contains("tokenizers", DEFAULT_TOKENIZER_FACTORY)
        {
            return resolve_tokenizer_factory_section(tok_sec, hub, defaults, vocab);
        }
        return Ok(Box::new(defaults.create_tokenizer(Arc::clone(vocab))?));
    }

    let Some(hub) = registry_hub else {
        return Err(SpacyError::Registry(format!(
            "cannot resolve @tokenizers = '{factory_name}' without a RegistryHub"
        )));
    };
    resolve_tokenizer_factory_section(tok_sec, hub, defaults, vocab)
}

fn resolve_tokenizer_factory_section(
    tok_sec: &ConfigSection,
    hub: &RegistryHub,
    defaults: &LanguageDefaults,
    vocab: &Arc<Vocab>,
) -> Result<Box<dyn DocTokenizer>> {
    let mut wrapper = Config::new();
    wrapper
        .root_mut()
        .insert("tokenizer", ConfigValue::Section(tok_sec.clone()));
    let resolved = wrapper.resolve(hub)?;

    if let Ok(doc_factory) = resolved.get_object_as::<DocTokenizerFactory>("tokenizer") {
        return doc_factory.call(defaults, Arc::clone(vocab));
    }
    if let Ok(tok_factory) = resolved.get_object_as::<TokenizerFactory>("tokenizer") {
        return Ok(Box::new(tok_factory.call(defaults, Arc::clone(vocab))?));
    }
    Err(SpacyError::Registry(String::from(
        "type mismatch for resolved object 'tokenizer': expected 'DocTokenizerFactory' or 'TokenizerFactory'",
    )))
}

fn resolve_before_creation_callback(
    nlp_sec: &ConfigSection,
    registry_hub: Option<&RegistryHub>,
) -> Result<Option<BeforeCreationCallback>> {
    let Some(val) = nlp_sec.get("before_creation") else {
        return Ok(None);
    };
    match val {
        ConfigValue::Null => Ok(None),
        ConfigValue::Section(sec) => {
            let Some(hub) = registry_hub else {
                return Err(SpacyError::Registry(String::from(
                    "cannot resolve [nlp] before_creation callback without a RegistryHub",
                )));
            };
            let mut wrapper = Config::new();
            wrapper
                .root_mut()
                .insert("cb", ConfigValue::Section(sec.clone()));
            let resolved = wrapper.resolve(hub)?;
            let cb = resolved.get_object_as::<BeforeCreationCallback>("cb").map_err(|_| {
                SpacyError::domain(
                    "E943",
                    String::from(
                        "Executing `before_creation` callback failed. Expected registered factory to return a BeforeCreationCallback.",
                    ),
                )
            })?;
            Ok(Some(cb.clone()))
        }
        other => Err(SpacyError::domain(
            "E943",
            format!(
                "Executing `before_creation` callback failed. Expected null or @callbacks section, got {other:?}."
            ),
        )),
    }
}

fn resolve_language_callback(
    nlp_sec: &ConfigSection,
    key: &str,
    registry_hub: Option<&RegistryHub>,
) -> Result<Option<LanguageCallback>> {
    let Some(val) = nlp_sec.get(key) else {
        return Ok(None);
    };
    match val {
        ConfigValue::Null => Ok(None),
        ConfigValue::Section(sec) => {
            let Some(hub) = registry_hub else {
                return Err(SpacyError::Registry(format!(
                    "cannot resolve [nlp] {key} callback without a RegistryHub"
                )));
            };
            let mut wrapper = Config::new();
            wrapper
                .root_mut()
                .insert("cb", ConfigValue::Section(sec.clone()));
            let resolved = wrapper.resolve(hub)?;
            let cb = resolved.get_object_as::<LanguageCallback>("cb").map_err(|_| {
                let stage = key.strip_prefix("after_").unwrap_or(key);
                SpacyError::domain(
                    "E942",
                    format!(
                        "Executing `after_{stage}` callback failed. Expected registered factory to return a LanguageCallback."
                    ),
                )
            })?;
            Ok(Some(cb.clone()))
        }
        other => {
            let stage = key.strip_prefix("after_").unwrap_or(key);
            Err(SpacyError::domain(
                "E942",
                format!(
                    "Executing `after_{stage}` callback failed. Expected null or @callbacks section, got {other:?}."
                ),
            ))
        }
    }
}

fn resolve_section_object<T: std::any::Any + Send + Sync + Clone>(
    section: &ConfigSection,
    hub: &RegistryHub,
    label: &str,
) -> Result<T> {
    let mut wrapper = Config::new();
    wrapper
        .root_mut()
        .insert(label, ConfigValue::Section(section.clone()));
    let resolved = wrapper.resolve(hub)?;
    Ok(resolved.get_object_as::<T>(label)?.clone())
}

fn parse_nlp_batch_size(nlp_sec: &ConfigSection) -> Result<usize> {
    match nlp_sec.get("batch_size") {
        None | Some(ConfigValue::Null) => Ok(DEFAULT_BATCH_SIZE),
        Some(ConfigValue::Int(n)) if *n > 0 => usize::try_from(*n).map_err(|_| {
            SpacyError::InvalidInput(format!("batch_size {n} exceeds platform usize"))
        }),
        Some(ConfigValue::Int(n)) => Err(SpacyError::InvalidInput(format!(
            "batch_size must be greater than 0, got {n}"
        ))),
        Some(other) => Err(SpacyError::Config(format!(
            "expected positive integer or null for [nlp] batch_size, found {other:?}"
        ))),
    }
}

fn parse_string_list(value: Option<&ConfigValue>, path: &str) -> Result<Vec<String>> {
    match value {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(SpacyError::Config(format!(
                            "expected string item in {path}, found {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected array of strings for {path}, found {other:?}"
        ))),
    }
}

fn resolve_component_status(
    disable: &BTreeSet<String>,
    enable: &[String],
    pipe_names: &[String],
) -> Result<BTreeSet<String>> {
    let enable_set: BTreeSet<&str> = enable.iter().map(String::as_str).collect();
    let mut to_disable: BTreeSet<String> = disable.clone();
    for pipe in pipe_names {
        if !enable_set.contains(pipe.as_str()) {
            to_disable.insert(pipe.clone());
        }
    }
    if enable.iter().any(|e| to_disable.contains(e)) {
        return Err(SpacyError::domain(
            "E1042",
            format!(
                "`enable={enable:?}` and `disable={disable:?}` are inconsistent with each other."
            ),
        ));
    }
    Ok(to_disable)
}
