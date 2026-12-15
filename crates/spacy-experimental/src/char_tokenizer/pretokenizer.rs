//! Character-level pretokenizer implementing [`DocTokenizer`] (`DQ-265`).

use std::any::Any;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;
use spacy_language::language::DocTokenizerFactory;
use spacy_language::tokenizer::DocTokenizer;

// DD:DQ-265 — Implement CharPretokenizer (spacy-experimental.char_pretokenizer.v1) with DocTokenizer: Send + Sync, is_serializable() == false, and lossless text invariant.

/// Character-level [`DocTokenizer`] splitting input text into one token per Unicode scalar value
/// with `spaces = false`, matching `spacy-experimental.char_pretokenizer.v1`.
#[derive(Debug, Clone)]
pub struct CharPretokenizer {
    vocab: Arc<Vocab>,
}

impl CharPretokenizer {
    /// Construct a new [`CharPretokenizer`] backed by `vocab`.
    #[must_use]
    pub fn new(vocab: Arc<Vocab>) -> Self {
        Self { vocab }
    }

    /// Borrow the shared [`Vocab`].
    #[must_use]
    pub fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }
}

impl DocTokenizer for CharPretokenizer {
    fn tokenize(&self, text: &str) -> Result<Doc> {
        if text.is_empty() {
            return Ok(Doc::new(Arc::clone(&self.vocab)));
        }
        let words: Vec<String> = text.chars().map(|ch| ch.to_string()).collect();
        let spaces = vec![false; words.len()];
        Doc::from_words(Arc::clone(&self.vocab), &words, Some(&spaces))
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

/// Build the [`DocTokenizerFactory`] registered as `"spacy-experimental.char_pretokenizer.v1"`.
#[must_use]
pub fn char_pretokenizer_factory() -> DocTokenizerFactory {
    DocTokenizerFactory::new(|_defaults, vocab| Ok(Box::new(CharPretokenizer::new(vocab))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn char_pretokenizer_preserves_lossless_text_and_empty_input() {
        assert_send_sync::<CharPretokenizer>();
        let vocab = Arc::new(Vocab::new());
        let tok = CharPretokenizer::new(vocab);
        assert!(!tok.is_serializable());
        assert!(tok.explain("abc").is_err());

        let empty = tok.tokenize("").unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.text(), "");

        let text = "Hi, 세계! ";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.len(), text.chars().count());
        assert_eq!(doc.text(), text);
        for t in doc.iter() {
            assert_eq!(t.whitespace_(), "");
        }
    }
}
