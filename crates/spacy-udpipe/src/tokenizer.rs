//! Opaque `DocTokenizer` implementation backed by `udpipe-resf`.

use std::any::Any;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;
use spacy_language::tokenizer::DocTokenizer;
use udpipe_resf::{AnnotationTasks, AnnotatorOptions, Model};

use crate::error::map_udpipe_error;
use crate::mapping::sentences_to_doc;
use crate::options::UDPipeOptions;

// DD:DQ-241 — Implement lock-free Send + Sync UDPipeTokenizer behind DocTokenizer with is_serializable() == false.
// DD:DQ-242 — Run direct InputFormat -> Model::annotate_batch -> Doc inference and support offline CoNLL-U mock processors.

type ConlluProcessorFn = Arc<dyn Fn(&str) -> Result<String> + Send + Sync>;

enum UdpipeEngine {
    Model(Arc<Model>),
    ConlluProcessor(ConlluProcessorFn),
}

/// Polymorphic [`DocTokenizer`] wrapping a `udpipe-resf` model or offline CoNLL-U processor.
///
/// Inference borrows `&self` without top-level locks and satisfies `Send + Sync`.
pub struct UDPipeTokenizer {
    vocab: Arc<Vocab>,
    options: UDPipeOptions,
    engine: UdpipeEngine,
}

impl fmt::Debug for UDPipeTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let backend = match &self.engine {
            UdpipeEngine::Model(_) => "udpipe-model",
            UdpipeEngine::ConlluProcessor(_) => "conllu-processor",
        };
        f.debug_struct("UDPipeTokenizer")
            .field("lang", &self.vocab.lang())
            .field("options", &self.options)
            .field("backend", &backend)
            .finish()
    }
}

impl UDPipeTokenizer {
    /// Load a local `.udpipe` or `.udpipe2` model from `path` into a [`UDPipeTokenizer`].
    pub fn from_path(
        vocab: Arc<Vocab>,
        path: impl AsRef<Path>,
        mut options: UDPipeOptions,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let model = Model::load(path_ref).map_err(map_udpipe_error)?;
        if options.model_path.is_none() {
            options.model_path = Some(path_ref.to_path_buf());
        }
        Ok(Self {
            vocab,
            options,
            engine: UdpipeEngine::Model(Arc::new(model)),
        })
    }

    /// Decode a `.udpipe` or `.udpipe2` model from in-memory bytes into a [`UDPipeTokenizer`].
    pub fn from_bytes(vocab: Arc<Vocab>, bytes: &[u8], options: UDPipeOptions) -> Result<Self> {
        let model = Model::from_bytes(bytes).map_err(map_udpipe_error)?;
        Ok(Self {
            vocab,
            options,
            engine: UdpipeEngine::Model(Arc::new(model)),
        })
    }

    /// Construct an offline [`UDPipeTokenizer`] backed by a deterministic CoNLL-U producer closure.
    ///
    /// Useful for offline unit tests, mock pipelines, and pre-annotated CoNLL-U workflows.
    pub fn from_conllu_processor<F>(vocab: Arc<Vocab>, options: UDPipeOptions, processor: F) -> Self
    where
        F: Fn(&str) -> Result<String> + Send + Sync + 'static,
    {
        Self {
            vocab,
            options,
            engine: UdpipeEngine::ConlluProcessor(Arc::new(processor)),
        }
    }

    /// Return the shared [`Vocab`] bound to this tokenizer.
    #[must_use]
    pub fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return the configured [`UDPipeOptions`].
    #[must_use]
    pub const fn options(&self) -> &UDPipeOptions {
        &self.options
    }
}

impl DocTokenizer for UDPipeTokenizer {
    fn tokenize(&self, text: &str) -> Result<Doc> {
        if text.trim().is_empty() {
            return Doc::from_words(Arc::clone(&self.vocab), &[] as &[&str], Some(&[]));
        }

        match &self.engine {
            UdpipeEngine::Model(model) => {
                let mut reader = if self.options.pretokenized {
                    udpipe_resf::new_input_format("horizontal").map_err(map_udpipe_error)?
                } else {
                    model.new_tokenizer("").map_err(map_udpipe_error)?
                };
                let mut sentences = reader.read_sentences(text).map_err(map_udpipe_error)?;
                let tasks =
                    AnnotationTasks::new(self.options.tag, self.options.tag, self.options.parse);
                if !sentences.is_empty() && !tasks.is_empty() {
                    model
                        .annotate_batch(&mut sentences, tasks, &AnnotatorOptions::default())
                        .map_err(map_udpipe_error)?;
                }
                sentences_to_doc(Arc::clone(&self.vocab), &sentences, self.options.parse)
            }
            UdpipeEngine::ConlluProcessor(processor) => {
                let conllu = processor(text)?;
                if conllu.trim().is_empty() {
                    return Doc::from_words(Arc::clone(&self.vocab), &[] as &[&str], Some(&[]));
                }
                let mut reader =
                    udpipe_resf::new_input_format("conllu").map_err(map_udpipe_error)?;
                let sentences = reader.read_sentences(&conllu).map_err(map_udpipe_error)?;
                sentences_to_doc(Arc::clone(&self.vocab), &sentences, self.options.parse)
            }
        }
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Result<Vec<Doc>> {
        let mut docs = Vec::with_capacity(texts.len());
        for &text in texts {
            docs.push(self.tokenize(text)?);
        }
        Ok(docs)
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
