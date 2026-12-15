//! Character-level pretokenizer and trainable neural retokenizers (`DQ-265`).
//!
//! - [`CharPretokenizer`]: `DocTokenizer` splitting every Unicode scalar into an individual token
//!   (`spacy-experimental.char_pretokenizer.v1`).
//! - [`CharTaggerTokenizer`]: `Tagger`-backed character retokenizer and optional sentence
//!   segmenter (`experimental_char_tagger_tokenizer`).
//! - [`CharNerTokenizer`]: `EntityRecognizer`-backed character retokenizer
//!   (`experimental_char_ner_tokenizer`).

pub mod ner_tokenizer;
pub mod pretokenizer;
pub mod tagger_tokenizer;

pub use ner_tokenizer::{
    CharNerTokenizer, char_ner_tokenizer_factory_meta, register_char_ner_tokenizer_factory,
};
pub use pretokenizer::{CharPretokenizer, char_pretokenizer_factory};
pub use tagger_tokenizer::{
    CharTaggerTokenizer, char_tagger_tokenizer_factory_meta, register_char_tagger_tokenizer_factory,
};

use std::collections::BTreeSet;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};

/// Normalize trailing single spaces on merged tokens into `spacy = true` whitespace flags while
/// preserving `doc.text() == orig_text` and optional sentence starts (`DQ-265`).
pub(crate) fn finalize_merged_doc(
    doc: &mut Doc,
    orig_text: &str,
    sent_starts: Option<&BTreeSet<usize>>,
) -> Result<()> {
    // Pass 2: combine any remaining non-space token followed immediately by a single " " token.
    let mut raw_tokens: Vec<(usize, String)> = Vec::with_capacity(doc.len());
    let mut i = 0usize;
    let len = doc.len();
    while i < len {
        let cur = doc
            .get(i)
            .ok_or_else(|| SpacyError::Internal(String::from("token index out of bounds")))?;
        let mut text = cur.text().to_string();
        let idx = cur.idx();
        if i + 1 < len
            && let Some(next) = doc.get(i + 1)
            && next.text() == " "
            && !text.trim().is_empty()
            && !text.ends_with(' ')
        {
            text.push(' ');
            i += 2;
        } else {
            i += 1;
        }
        raw_tokens.push((idx, text));
    }

    let mut words: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut spaces: Vec<bool> = Vec::with_capacity(raw_tokens.len());
    let mut char_starts: Vec<usize> = Vec::with_capacity(raw_tokens.len());

    for (idx, text) in raw_tokens {
        char_starts.push(idx);
        if text.chars().count() > 1 && text.ends_with(' ') && !text.trim().is_empty() {
            words.push(text[..text.len() - 1].to_string());
            spaces.push(true);
        } else {
            words.push(text);
            spaces.push(false);
        }
    }

    let mut rebuilt = Doc::from_words(Arc::clone(doc.vocab()), &words, Some(&spaces))?;
    if rebuilt.text() != orig_text {
        return Err(SpacyError::Internal(format!(
            "character retokenization broke lossless text invariant: expected {orig_text:?}, got {:?}",
            rebuilt.text()
        )));
    }

    if let Some(starts) = sent_starts {
        for (tok_i, char_idx) in char_starts.iter().enumerate() {
            if let Some(mut tok) = rebuilt.token_mut(tok_i) {
                tok.set_sent_start(Some(starts.contains(char_idx)))?;
            }
        }
    }

    *doc = rebuilt;
    Ok(())
}
