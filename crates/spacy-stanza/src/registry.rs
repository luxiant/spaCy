//! Convenience pipeline loaders, explicit [`RegistryHub`] registration, and download wrapper.

use std::path::PathBuf;
use std::sync::Arc;

use spacy_infra::config::{ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::{FactoryOutput, RegistryHub};
use spacy_language::language::{DocTokenizerFactory, Language};
use stanza_resf::{DownloadOptions, ProcessorSpec, download_with_options};

use crate::error::map_stanza_error;
use crate::options::{StanzaDownloadMethod, StanzaDownloadSummary, StanzaOptions};
use crate::tokenizer::{StanzaTokenizer, parse_package_spec};

// DD:DQ-247 — Expose load_pipeline*, sync [nlp.tokenizer], register spacy_stanza.PipelineAsTokenizer.v1, and isolate download_model.

/// Canonical `@tokenizers` registry name for [`StanzaTokenizer`].
pub const STANZA_TOKENIZER_FACTORY: &str = "spacy_stanza.PipelineAsTokenizer.v1";

/// Loads a [`Language`] pipeline for `lang` backed by `stanza-resf` using default [`StanzaOptions`].
///
/// Corresponds to Python `spacy_stanza.load_pipeline(name)`.
///
/// # Errors
///
/// Returns an error if `lang` is empty or unregistered, or if Stanza model resources
/// cannot be loaded.
///
/// # Examples
///
/// ```rust,no_run
/// use spacy_stanza::load_pipeline;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = load_pipeline("en")?;
/// let doc = nlp.call("Stanford University is in California.")?;
/// assert!(!doc.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn load_pipeline(lang: &str) -> Result<Language> {
    load_pipeline_with_options(StanzaOptions::new(lang))
}

/// Load a [`Language`] pipeline backed by a Stanza pipeline with explicit [`StanzaOptions`],
/// synchronizing `[nlp.tokenizer]` in `config.cfg`.
pub fn load_pipeline_with_options(options: StanzaOptions) -> Result<Language> {
    let lang = options.lang.trim();
    if lang.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "StanzaOptions.lang must not be empty",
        )));
    }

    let mut nlp = spacy_rules::blank(lang)?;
    let tokenizer = StanzaTokenizer::new(Arc::clone(nlp.vocab()), options.clone())?;
    nlp.set_doc_tokenizer(Box::new(tokenizer));
    sync_tokenizer_config(&mut nlp, &options, false)?;
    Ok(nlp)
}

/// Loads a deterministic offline [`Language`] pipeline for `lang` backed by
/// `stanza-resf`'s built-in non-neural processors (`PretokenizedTokenizer` and
/// `IdentityLemmatizer`).
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `lang` is empty or whitespace-only.
///
/// # Examples
///
/// ```rust
/// use spacy_stanza::load_offline_pretokenized;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = load_offline_pretokenized("en")?;
/// let doc = nlp.call("Cats sleep")?;
/// assert_eq!(doc.len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn load_offline_pretokenized(lang: &str) -> Result<Language> {
    let trimmed = lang.trim();
    if trimmed.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "Stanza language code must not be empty",
        )));
    }

    let mut nlp = spacy_rules::blank(trimmed)?;
    let tokenizer = StanzaTokenizer::from_offline_pretokenized(Arc::clone(nlp.vocab()), trimmed)?;
    let opts = tokenizer.options().clone();
    nlp.set_doc_tokenizer(Box::new(tokenizer));
    sync_tokenizer_config(&mut nlp, &opts, true)?;
    Ok(nlp)
}

/// Register `"spacy_stanza.PipelineAsTokenizer.v1"` under the `"tokenizers"` namespace in `hub`.
///
/// Does not rely on global singletons or dynamic entry points; callers explicitly inject
/// `hub` into [`spacy_language::language::FromConfigOptions`] or `spacy_ml::LoadOptions`.
pub fn register_stanza_registries(hub: &mut RegistryHub) -> Result<()> {
    hub.register("tokenizers", STANZA_TOKENIZER_FACTORY, |section| {
        build_stanza_tokenizer_factory(&section)
    })
}

/// Thin isolated wrapper around `stanza-resf`'s built-in resource downloader.
///
/// Requires no additional HTTP crates in `spacy-stanza` and isolates all `stanza_resf` types
/// behind [`StanzaOptions`], [`StanzaDownloadSummary`], and [`SpacyError`].
pub fn download_model(options: &StanzaOptions) -> Result<StanzaDownloadSummary> {
    let lang = options.lang.trim();
    if lang.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "StanzaOptions.lang must not be empty",
        )));
    }

    let mut dl_opts =
        DownloadOptions::new(lang).with_download_method(options.download_method.to_stanza());
    if let Some(dir) = &options.dir {
        dl_opts = dl_opts.with_model_dir(dir);
    }
    if let Some(package_raw) = &options.package {
        let trimmed = package_raw.trim();
        if !trimmed.is_empty() {
            dl_opts = dl_opts.with_package(parse_package_spec(trimmed));
        }
    }
    if let Some(processors_raw) = &options.processors {
        let trimmed = processors_raw.trim();
        if !trimmed.is_empty() {
            let spec = ProcessorSpec::from_comma_separated(trimmed).map_err(map_stanza_error)?;
            dl_opts = dl_opts.with_processors(spec);
        }
    }

    let report = download_with_options(&dl_opts).map_err(map_stanza_error)?;
    Ok(StanzaDownloadSummary {
        lang: report.lang().to_string(),
        model_dir: report.model_dir().to_path_buf(),
        download_method: StanzaDownloadMethod::from_stanza(report.download_method()),
        artifact_count: report.artifacts().len(),
        total_downloaded_bytes: report.total_downloaded_bytes(),
    })
}

fn build_stanza_tokenizer_factory(section: &ResolvedSection) -> Result<FactoryOutput> {
    let lang = parse_required_string(section, "lang")?;
    let dir = parse_optional_string(section, "dir")?.map(PathBuf::from);
    let package = parse_optional_string(section, "package")?;
    let processors = parse_optional_string(section, "processors")?;
    let tokenize_pretokenized = parse_optional_bool(section, "tokenize_pretokenized", false)?;
    let download_method = match parse_optional_string(section, "download_method")? {
        Some(raw) => raw.parse::<StanzaDownloadMethod>()?,
        None => StanzaDownloadMethod::default(),
    };
    let offline_pretokenized = parse_optional_bool(section, "offline_pretokenized", false)?;

    let mut options = StanzaOptions::new(lang.clone())
        .with_tokenize_pretokenized(tokenize_pretokenized)
        .with_download_method(download_method);
    if let Some(d) = dir {
        options = options.with_dir(d);
    }
    if let Some(p) = package {
        options = options.with_package(p);
    }
    if let Some(procs) = processors {
        options = options.with_processors(procs);
    }

    let factory = DocTokenizerFactory::new(move |_defaults, vocab| {
        let tokenizer = if offline_pretokenized {
            StanzaTokenizer::from_offline_pretokenized(vocab, &lang)?
        } else {
            StanzaTokenizer::new(vocab, options.clone())?
        };
        Ok(Box::new(tokenizer))
    });
    Ok(Box::new(factory))
}

fn sync_tokenizer_config(
    nlp: &mut Language,
    options: &StanzaOptions,
    offline_pretokenized: bool,
) -> Result<()> {
    let mut tok_sec = ConfigSection::new();
    tok_sec.insert(
        "@tokenizers",
        ConfigValue::String(String::from(STANZA_TOKENIZER_FACTORY)),
    );
    tok_sec.insert("lang", ConfigValue::String(options.lang.clone()));
    match &options.dir {
        Some(dir) => {
            tok_sec.insert(
                "dir",
                ConfigValue::String(dir.to_string_lossy().into_owned()),
            );
        }
        None => {
            tok_sec.insert("dir", ConfigValue::Null);
        }
    }
    match &options.package {
        Some(pkg) => {
            tok_sec.insert("package", ConfigValue::String(pkg.clone()));
        }
        None => {
            tok_sec.insert("package", ConfigValue::Null);
        }
    }
    match &options.processors {
        Some(procs) => {
            tok_sec.insert("processors", ConfigValue::String(procs.clone()));
        }
        None => {
            tok_sec.insert("processors", ConfigValue::Null);
        }
    }
    tok_sec.insert(
        "tokenize_pretokenized",
        ConfigValue::Bool(options.tokenize_pretokenized),
    );
    tok_sec.insert(
        "download_method",
        ConfigValue::String(options.download_method.as_str().to_string()),
    );
    if offline_pretokenized {
        tok_sec.insert("offline_pretokenized", ConfigValue::Bool(true));
    }

    let Some(ConfigValue::Section(nlp_sec)) = nlp.config_mut().root_mut().get_mut("nlp") else {
        return Err(SpacyError::Config(String::from(
            "expected [nlp] section in Language config",
        )));
    };
    nlp_sec.insert("tokenizer", ConfigValue::Section(tok_sec));
    Ok(())
}

fn parse_required_string(section: &ResolvedSection, key: &str) -> Result<String> {
    match section.get_value(key) {
        Some(ConfigValue::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(SpacyError::Config(format!(
                    "[nlp.tokenizer] '{key}' must be a non-empty string for '{STANZA_TOKENIZER_FACTORY}'"
                )));
            }
            Ok(trimmed.to_string())
        }
        Some(ConfigValue::Null) | None => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] missing required '{key}' for '{STANZA_TOKENIZER_FACTORY}'"
        ))),
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected string for '{key}', found {other:?}"
        ))),
    }
}

fn parse_optional_string(section: &ResolvedSection, key: &str) -> Result<Option<String>> {
    match section.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected string or null for '{key}', found {other:?}"
        ))),
    }
}

fn parse_optional_bool(section: &ResolvedSection, key: &str, default: bool) -> Result<bool> {
    match section.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(flag)) => Ok(*flag),
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected boolean for '{key}', found {other:?}"
        ))),
    }
}
