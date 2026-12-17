//! Convenience pipeline loaders and explicit [`RegistryHub`] factory registration.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_infra::config::{ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::{FactoryOutput, RegistryHub};
use spacy_language::language::{DocTokenizerFactory, Language};

use crate::options::UDPipeOptions;
use crate::tokenizer::UDPipeTokenizer;

// DD:DQ-243 — Expose load_from_path*, sync [nlp.tokenizer], and register spacy_udpipe.PipelineAsTokenizer.v1 explicitly.

/// Canonical `@tokenizers` registry name for [`UDPipeTokenizer`].
pub const UDPIPE_TOKENIZER_FACTORY: &str = "spacy_udpipe.PipelineAsTokenizer.v1";

/// Loads a [`Language`] pipeline for `lang` backed by a local `.udpipe` or `.udpipe2`
/// model using default [`UDPipeOptions`].
///
/// Corresponds to Python `spacy_udpipe.load_from_path(lang, path)`.
///
/// # Errors
///
/// Returns an error if `lang` is unregistered, `model_path` does not exist, or
/// the UDPipe model file fails validation.
///
/// # Differences from Upstream
///
/// Runs direct struct-level inference through `udpipe-resf` without CoNLL-U
/// string round-trips and keeps all engine types private.
///
/// # Examples
///
/// ```rust,no_run
/// use spacy_udpipe::load_from_path;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = load_from_path("en", "models/english-ewt.udpipe2")?;
/// let doc = nlp.call("Cats sleep.")?;
/// assert_eq!(doc.len(), 3);
/// # Ok(())
/// # }
/// ```
pub fn load_from_path(lang: &str, model_path: impl AsRef<Path>) -> Result<Language> {
    load_from_path_with_options(lang, model_path, UDPipeOptions::new())
}

/// Load a [`Language`] pipeline for `lang` using a local `.udpipe` or `.udpipe2` model
/// with explicit [`UDPipeOptions`], synchronizing `[nlp.tokenizer]` in `config.cfg`.
pub fn load_from_path_with_options(
    lang: &str,
    model_path: impl AsRef<Path>,
    mut options: UDPipeOptions,
) -> Result<Language> {
    let path_ref = model_path.as_ref();
    options.model_path = Some(path_ref.to_path_buf());

    let mut nlp = spacy_rules::blank(lang)?;
    let tokenizer = UDPipeTokenizer::from_path(Arc::clone(nlp.vocab()), path_ref, options.clone())?;
    nlp.set_doc_tokenizer(Box::new(tokenizer));
    sync_tokenizer_config(&mut nlp, &options)?;
    Ok(nlp)
}

/// Create a [`Language`] pipeline for `lang` backed by an offline deterministic CoNLL-U
/// processor closure and synchronize `[nlp.tokenizer]` metadata.
pub fn attach_conllu_tokenizer<F>(
    lang: &str,
    options: UDPipeOptions,
    processor: F,
) -> Result<Language>
where
    F: Fn(&str) -> Result<String> + Send + Sync + 'static,
{
    let mut nlp = spacy_rules::blank(lang)?;
    let tokenizer =
        UDPipeTokenizer::from_conllu_processor(Arc::clone(nlp.vocab()), options.clone(), processor);
    nlp.set_doc_tokenizer(Box::new(tokenizer));
    sync_tokenizer_config(&mut nlp, &options)?;
    Ok(nlp)
}

/// Registers `"spacy_udpipe.PipelineAsTokenizer.v1"` under `"tokenizers"` in `hub`.
///
/// # Differences from Upstream
///
/// Explicit registration replaces global Python entry-point discovery; pass `hub`
/// via [`spacy_language::language::FromConfigOptions`] or `spacy_ml::LoadOptions`.
///
/// # Examples
///
/// ```rust
/// use spacy_infra::registry::RegistryHub;
/// use spacy_udpipe::register_udpipe_registries;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let mut hub = RegistryHub::new();
/// register_udpipe_registries(&mut hub)?;
/// assert!(hub.contains("tokenizers", spacy_udpipe::UDPIPE_TOKENIZER_FACTORY));
/// # Ok(())
/// # }
/// ```
pub fn register_udpipe_registries(hub: &mut RegistryHub) -> Result<()> {
    hub.register("tokenizers", UDPIPE_TOKENIZER_FACTORY, |section| {
        build_udpipe_tokenizer_factory(&section)
    })
}

fn build_udpipe_tokenizer_factory(section: &ResolvedSection) -> Result<FactoryOutput> {
    let model_path = parse_required_path(section, "model_path")?;
    let tag = parse_optional_bool(section, "tag", true)?;
    let parse = parse_optional_bool(section, "parse", true)?;
    let pretokenized = parse_optional_bool(section, "pretokenized", false)?;

    let options = UDPipeOptions::new()
        .with_model_path(model_path.clone())
        .with_tag(tag)
        .with_parse(parse)
        .with_pretokenized(pretokenized);

    let factory = DocTokenizerFactory::new(move |_defaults, vocab| {
        let tokenizer = UDPipeTokenizer::from_path(vocab, &model_path, options.clone())?;
        Ok(Box::new(tokenizer))
    });
    Ok(Box::new(factory))
}

fn sync_tokenizer_config(nlp: &mut Language, options: &UDPipeOptions) -> Result<()> {
    let mut tok_sec = ConfigSection::new();
    tok_sec.insert(
        "@tokenizers",
        ConfigValue::String(String::from(UDPIPE_TOKENIZER_FACTORY)),
    );
    match &options.model_path {
        Some(path) => {
            tok_sec.insert(
                "model_path",
                ConfigValue::String(path.to_string_lossy().into_owned()),
            );
        }
        None => {
            tok_sec.insert("model_path", ConfigValue::Null);
        }
    }
    tok_sec.insert("tag", ConfigValue::Bool(options.tag));
    tok_sec.insert("parse", ConfigValue::Bool(options.parse));
    tok_sec.insert("pretokenized", ConfigValue::Bool(options.pretokenized));

    let Some(ConfigValue::Section(nlp_sec)) = nlp.config_mut().root_mut().get_mut("nlp") else {
        return Err(SpacyError::Config(String::from(
            "expected [nlp] section in Language config",
        )));
    };
    nlp_sec.insert("tokenizer", ConfigValue::Section(tok_sec));
    Ok(())
}

fn parse_required_path(section: &ResolvedSection, key: &str) -> Result<PathBuf> {
    match section.get_value(key) {
        Some(ConfigValue::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(SpacyError::Config(format!(
                    "[nlp.tokenizer] '{key}' must be a non-empty file path string"
                )));
            }
            Ok(PathBuf::from(trimmed))
        }
        Some(ConfigValue::Null) | None => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] missing required '{key}' for '{UDPIPE_TOKENIZER_FACTORY}'"
        ))),
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected string for '{key}', found {other:?}"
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
