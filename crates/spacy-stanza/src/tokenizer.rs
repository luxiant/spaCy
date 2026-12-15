//! Opaque `DocTokenizer` implementation backed by `stanza-resf`.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::tokenizer::DocTokenizer;
use stanza_resf::pipeline::{IdentityLemmatizer, PretokenizedTokenizer};
use stanza_resf::{DeviceSpec, PackageSpec, Pipeline, ProcessorSpec, default_pipeline_options};

use crate::error::map_stanza_error;
use crate::mapping::stanza_doc_to_spacy_doc;
use crate::options::{StanzaDownloadMethod, StanzaOptions};

// DD:DQ-245 — Implement lock-free Send + Sync StanzaTokenizer behind DocTokenizer with offline non-neural support.

/// Polymorphic [`DocTokenizer`] wrapping an immutable `stanza-resf` pipeline.
///
/// Inference borrows `&self` without top-level locks and satisfies `Send + Sync`.
pub struct StanzaTokenizer {
    vocab: Arc<Vocab>,
    options: StanzaOptions,
    pipeline: Arc<Pipeline>,
    offline_pretokenized: bool,
}

impl fmt::Debug for StanzaTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StanzaTokenizer")
            .field("lang", &self.options.lang)
            .field("options", &self.options)
            .field("processors", &self.pipeline.processor_names())
            .field("offline_pretokenized", &self.offline_pretokenized)
            .finish()
    }
}

impl StanzaTokenizer {
    /// Build a [`StanzaTokenizer`] from [`StanzaOptions`] using `stanza_resf::default_pipeline_options`
    /// so all standard neural processor factories are registered on CPU.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `options.lang` is empty, if `options.dir` does not
    /// exist under [`StanzaDownloadMethod::None`], or if `stanza-resf` pipeline initialization fails.
    pub fn new(vocab: Arc<Vocab>, options: StanzaOptions) -> Result<Self> {
        let lang = options.lang.trim();
        if lang.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "StanzaOptions.lang must not be empty",
            )));
        }

        if let Some(dir) = &options.dir
            && options.download_method == StanzaDownloadMethod::None
            && !dir.is_dir()
        {
            return Err(SpacyError::InvalidInput(format!(
                "Stanza model directory '{}' does not exist while download_method is 'none'",
                dir.display()
            )));
        }

        let mut pipe_opts = default_pipeline_options(lang)
            .with_download_method(options.download_method.to_stanza())
            .with_device(DeviceSpec::Cpu)
            .with_tokenize_pretokenized(options.tokenize_pretokenized);

        if let Some(dir) = &options.dir {
            pipe_opts = pipe_opts.with_model_dir(dir);
        }

        if let Some(package_raw) = &options.package {
            let trimmed = package_raw.trim();
            if !trimmed.is_empty() {
                let spec = parse_package_spec(trimmed);
                pipe_opts = pipe_opts.with_package(spec);
            }
        }

        if let Some(processors_raw) = &options.processors {
            let trimmed = processors_raw.trim();
            if !trimmed.is_empty() {
                let spec =
                    ProcessorSpec::from_comma_separated(trimmed).map_err(map_stanza_error)?;
                pipe_opts = pipe_opts.with_processors(spec);
            }
        }

        let pipeline = Pipeline::with_options(pipe_opts).map_err(map_stanza_error)?;
        Ok(Self {
            vocab,
            options,
            pipeline: Arc::new(pipeline),
            offline_pretokenized: false,
        })
    }

    /// Build a deterministic offline [`StanzaTokenizer`] backed by the real `stanza-resf`
    /// built-in non-neural processors (`PretokenizedTokenizer` and `IdentityLemmatizer`).
    ///
    /// Requires no downloaded models and performs no network I/O.
    pub fn from_offline_pretokenized(vocab: Arc<Vocab>, lang: impl Into<String>) -> Result<Self> {
        let raw_lang = lang.into();
        let trimmed = raw_lang.trim();
        if trimmed.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Stanza language code must not be empty",
            )));
        }

        let pipeline = Pipeline::from_processors(
            trimmed,
            vec![
                Box::new(PretokenizedTokenizer::new()),
                Box::new(IdentityLemmatizer::new()),
            ],
        )
        .map_err(map_stanza_error)?;

        let options = StanzaOptions::new(trimmed)
            .with_processors("tokenize,lemma")
            .with_tokenize_pretokenized(true)
            .with_download_method(StanzaDownloadMethod::None);

        Ok(Self {
            vocab,
            options,
            pipeline: Arc::new(pipeline),
            offline_pretokenized: true,
        })
    }

    /// Return the shared [`Vocab`] bound to this tokenizer.
    #[must_use]
    pub fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return the configured [`StanzaOptions`].
    #[must_use]
    pub const fn options(&self) -> &StanzaOptions {
        &self.options
    }

    /// Return `true` when constructed via [`StanzaTokenizer::from_offline_pretokenized`].
    #[must_use]
    pub const fn is_offline_pretokenized(&self) -> bool {
        self.offline_pretokenized
    }
}

impl DocTokenizer for StanzaTokenizer {
    fn tokenize(&self, text: &str) -> Result<Doc> {
        if text.trim().is_empty() {
            return Doc::from_words(Arc::clone(&self.vocab), &[] as &[&str], Some(&[]));
        }
        let stanza_doc = self.pipeline.process(text).map_err(map_stanza_error)?;
        stanza_doc_to_spacy_doc(Arc::clone(&self.vocab), &stanza_doc)
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Result<Vec<Doc>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut non_empty_indices = Vec::with_capacity(texts.len());
        let mut non_empty_texts = Vec::with_capacity(texts.len());
        for (idx, &text) in texts.iter().enumerate() {
            if !text.trim().is_empty() {
                non_empty_indices.push(idx);
                non_empty_texts.push(text);
            }
        }

        let stanza_docs = if non_empty_texts.is_empty() {
            Vec::new()
        } else {
            self.pipeline
                .bulk_process(non_empty_texts)
                .map_err(map_stanza_error)?
        };

        let mut slots: Vec<Option<Doc>> = (0..texts.len()).map(|_| None).collect();
        for (idx, stanza_doc) in non_empty_indices.into_iter().zip(stanza_docs.iter()) {
            slots[idx] = Some(stanza_doc_to_spacy_doc(
                Arc::clone(&self.vocab),
                stanza_doc,
            )?);
        }

        let mut out = Vec::with_capacity(texts.len());
        for slot in slots {
            match slot {
                Some(doc) => out.push(doc),
                None => out.push(Doc::from_words(
                    Arc::clone(&self.vocab),
                    &[] as &[&str],
                    Some(&[]),
                )?),
            }
        }
        Ok(out)
    }

    fn is_serializable(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn parse_package_spec(raw: &str) -> PackageSpec {
    if raw.eq_ignore_ascii_case("default") {
        PackageSpec::Default
    } else if raw.eq_ignore_ascii_case("none") {
        PackageSpec::None
    } else {
        PackageSpec::Single(raw.to_string())
    }
}
