//! Lightweight `Copy` slice view (`Span<'a>`) over a contiguous token range in a [`Doc`].

use std::fmt;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::array::Floats2d;

use crate::diag::emit_warning;
use crate::structs::{ENT_IOB_BEGIN, ENT_IOB_INSIDE};
use crate::tokens::doc::{Doc, cosine_from_vectors_and_norms, l2_norm_f32, token_vector_attr};
use crate::tokens::token::Token;
use crate::tokens::underscore::{ExtensionSpec, ExtensionTarget, Underscore, UserDataKey};
use crate::typedefs::HashId;
use crate::vocab::Vocab;

// DD:DQ-45 — Provide Copy Span<'a> slice view with zero-copy text slices and Result<Arc<str>> metadata.
// DD:DQ-46 — Implement spaCy-compatible Span::root with cycle guard (E039).
// DD:DQ-120 — Implement Span::tensor, vector, has_vector, vector_norm, and similarity.
// DD:O-4 — Release O-4 vector placeholders on Span.
// DD:DQ-51 — Expose Span::set_extension/has_extension/remove_extension delegating to Vocab.
// DD:DQ-53 — Provide Span::ext() extension view.

/// Lightweight `Copy` view referencing tokens `[start, end)` inside a [`Doc`].
#[derive(Debug, Clone, Copy)]
pub struct Span<'a> {
    doc: &'a Doc,
    start: usize,
    end: usize,
    label: HashId,
    kb_id: HashId,
    id: HashId,
}

impl PartialEq for Span<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.doc, other.doc)
            && self.start == other.start
            && self.end == other.end
            && self.label == other.label
            && self.kb_id == other.kb_id
            && self.id == other.id
    }
}

impl Eq for Span<'_> {}

impl fmt::Display for Span<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.text())
    }
}

/// Iterator over the [`Token`] views inside a [`Span`].
#[derive(Debug, Clone)]
pub struct SpanIter<'a> {
    doc: &'a Doc,
    start: usize,
    end: usize,
}

impl<'a> Iterator for SpanIter<'a> {
    type Item = Token<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.start < self.end {
            let tok = Token::new(self.doc, self.start);
            self.start += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end.saturating_sub(self.start);
        (rem, Some(rem))
    }
}

impl DoubleEndedIterator for SpanIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.start < self.end {
            self.end -= 1;
            Some(Token::new(self.doc, self.end))
        } else {
            None
        }
    }
}

impl ExactSizeIterator for SpanIter<'_> {}

impl<'a> Span<'a> {
    #[must_use]
    pub(crate) const fn new(doc: &'a Doc, start: usize, end: usize) -> Self {
        Self {
            doc,
            start,
            end,
            label: 0,
            kb_id: 0,
            id: 0,
        }
    }

    #[must_use]
    pub(crate) const fn with_metadata(
        doc: &'a Doc,
        start: usize,
        end: usize,
        label: HashId,
        kb_id: HashId,
        id: HashId,
    ) -> Self {
        Self {
            doc,
            start,
            end,
            label,
            kb_id,
            id,
        }
    }

    /// Register a custom extension attribute for `Span` on `vocab`.
    pub fn set_extension(
        vocab: &Vocab,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        vocab.set_extension(ExtensionTarget::Span, name, spec, force)
    }

    /// Return `true` if a `Span` extension named `name` is registered on `vocab`.
    pub fn has_extension(vocab: &Vocab, name: &str) -> Result<bool> {
        vocab.has_extension(ExtensionTarget::Span, name)
    }

    /// Remove a registered `Span` extension from `vocab` (preserving existing `Doc::user_data`).
    pub fn remove_extension(vocab: &Vocab, name: &str) -> Result<ExtensionSpec> {
        vocab.remove_extension(ExtensionTarget::Span, name)
    }

    /// Return a read-only custom extension view ([`Underscore`]) for this span.
    #[must_use]
    pub const fn ext(&self) -> Underscore<'a> {
        Underscore::for_span(*self)
    }

    /// Return a reference to the owning [`Doc`].
    #[must_use]
    pub const fn doc(&self) -> &'a Doc {
        self.doc
    }

    /// Return the inclusive start token index.
    #[must_use]
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Return the exclusive end token index.
    #[must_use]
    pub const fn end(&self) -> usize {
        self.end
    }

    /// Return the Unicode scalar (`char`) start offset of this span in `Doc::text`.
    #[must_use]
    pub fn start_char(&self) -> usize {
        self.doc.span_char_bounds(self.start, self.end).0
    }

    /// Return the exclusive Unicode scalar (`char`) end offset of this span in `Doc::text`.
    #[must_use]
    pub fn end_char(&self) -> usize {
        self.doc.span_char_bounds(self.start, self.end).1
    }

    /// Return the number of tokens covered by this span.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` if this span covers zero tokens (`start == end`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Return a zero-copy slice of this span's text without trailing whitespace on the last token.
    #[must_use]
    pub fn text(&self) -> &'a str {
        if self.is_empty() {
            return "";
        }
        let tokens = self.doc.tokens_slice();
        let start_byte = tokens[self.start].byte_idx;
        let last = &tokens[self.end - 1];
        let end_byte = last.byte_idx + last.byte_len;
        &self.doc.text()[start_byte..end_byte]
    }

    /// Return a zero-copy slice of this span's text including trailing whitespace on the last token.
    #[must_use]
    pub fn text_with_ws(&self) -> &'a str {
        if self.is_empty() {
            return "";
        }
        let tokens = self.doc.tokens_slice();
        let start_byte = tokens[self.start].byte_idx;
        let last = &tokens[self.end - 1];
        let end_byte = last.byte_idx + last.byte_len + last.ws_byte_len;
        &self.doc.text()[start_byte..end_byte]
    }

    /// Iterate over every [`Token`] in this span.
    #[must_use]
    pub const fn iter(&self) -> SpanIter<'a> {
        SpanIter {
            doc: self.doc,
            start: self.start,
            end: self.end,
        }
    }

    /// Return the `offset`-th [`Token`] inside this span, if in bounds.
    #[must_use]
    pub const fn get(&self, offset: usize) -> Option<Token<'a>> {
        if offset < self.len() {
            Some(Token::new(self.doc, self.start + offset))
        } else {
            None
        }
    }

    /// Return the span's label hash ID (`0` when unset).
    #[must_use]
    pub const fn label(&self) -> HashId {
        self.label
    }

    /// Resolve the span's label string from `Vocab::strings`.
    pub fn label_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.label)
    }

    /// Return a copy of this span with `label` attached.
    #[must_use]
    pub const fn with_label(mut self, label: HashId) -> Self {
        self.label = label;
        self
    }

    /// Return the span's knowledge-base ID hash (`0` when unset).
    #[must_use]
    pub const fn kb_id(&self) -> HashId {
        self.kb_id
    }

    /// Resolve the span's knowledge-base ID string from `Vocab::strings`.
    pub fn kb_id_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.kb_id)
    }

    /// Return a copy of this span with `kb_id` attached.
    #[must_use]
    pub const fn with_kb_id(mut self, kb_id: HashId) -> Self {
        self.kb_id = kb_id;
        self
    }

    /// Return the span's identifier hash (`0` when unset).
    #[must_use]
    pub const fn id(&self) -> HashId {
        self.id
    }

    /// Resolve the span's identifier string from `Vocab::strings`.
    pub fn id_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.id)
    }

    /// Return a copy of this span with `id` attached.
    #[must_use]
    pub const fn with_id(mut self, id: HashId) -> Self {
        self.id = id;
        self
    }

    /// Determine the syntactic root token of this span, matching Python spaCy's `Span.root`.
    ///
    /// Returns [`SpacyError::InvalidInput`] for an empty span and [`SpacyError::Domain`]
    /// (`E039`) if a cycle is encountered in the dependency heads.
    pub fn root(&self) -> Result<Token<'a>> {
        if self.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "cannot compute root of an empty Span",
            )));
        }
        let tokens = self.doc.tokens_slice();
        let doc_len = tokens.len();

        // 1. First token that is a sentence/tree root (`head == 0`).
        for (i, tok) in tokens.iter().enumerate().take(self.end).skip(self.start) {
            if tok.head == 0 {
                return Ok(Token::new(self.doc, i));
            }
        }

        // 2. Otherwise pick the token whose head lies outside the span with minimum depth to root.
        let mut best_idx: Option<usize> = None;
        let mut best_score: usize = usize::MAX;
        for (i, td) in tokens.iter().enumerate().take(self.end).skip(self.start) {
            let tok = Token::new(self.doc, i);
            let head_idx = tok.head_index();
            if head_idx >= self.start && head_idx < self.end {
                continue;
            }
            let score = if (tok.is_space() || tok.is_punct()) && td.l_kids == 0 && td.r_kids == 0 {
                doc_len.saturating_sub(1)
            } else {
                count_words_to_root(self.doc, i)?
            };
            if score < best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }

        match best_idx {
            Some(idx) => Ok(Token::new(self.doc, idx)),
            None => Ok(Token::new(self.doc, self.start)),
        }
    }

    /// Concatenate token lemmas preserving inter-token spacing and trimming trailing whitespace.
    pub fn lemma_(&self) -> Result<String> {
        let mut out = String::new();
        for tok in self.iter() {
            let lemma = tok.lemma_()?;
            out.push_str(&lemma);
            out.push_str(tok.whitespace_());
        }
        Ok(out.trim_end().to_string())
    }

    /// Return the sentence [`Span`] spanning from the sentence of the first token to the
    /// sentence of the last token.
    ///
    /// Returns [`SpacyError::Domain`] (`E030`) if sentence boundaries are unset.
    pub fn sent(&self) -> Result<Span<'a>> {
        if self.is_empty() {
            self.doc.sents()?;
            return Ok(Span::new(self.doc, self.start, self.end));
        }
        let first = self.doc.sent_for_token(self.start)?;
        let last = self.doc.sent_for_token(self.end - 1)?;
        Ok(Span::new(self.doc, first.start(), last.end()))
    }

    /// Return all sentences overlapping this span.
    ///
    /// Returns [`SpacyError::Domain`] (`E030`) if sentence boundaries are unset.
    pub fn sents(&self) -> Result<Vec<Span<'a>>> {
        let all = self.doc.sents()?;
        if self.is_empty() {
            return Ok(Vec::new());
        }
        Ok(all
            .into_iter()
            .filter(|s| s.end() > self.start && s.start() < self.end)
            .collect())
    }

    /// Return all named entities fully contained within this span.
    #[must_use]
    pub fn ents(&self) -> Vec<Span<'a>> {
        self.doc
            .ents()
            .into_iter()
            .filter(|ent| ent.start() >= self.start && ent.end() <= self.end)
            .collect()
    }

    /// Return tokens strictly to the left of this span whose head lies inside this span.
    #[must_use]
    pub fn lefts(&self) -> Vec<Token<'a>> {
        let mut out = Vec::new();
        for i in 0..self.start {
            let tok = Token::new(self.doc, i);
            let h = tok.head_index();
            if h >= self.start && h < self.end {
                out.push(tok);
            }
        }
        out
    }

    /// Return tokens strictly to the right of this span whose head lies inside this span.
    #[must_use]
    pub fn rights(&self) -> Vec<Token<'a>> {
        let mut out = Vec::new();
        for i in self.end..self.doc.len() {
            let tok = Token::new(self.doc, i);
            let h = tok.head_index();
            if h >= self.start && h < self.end {
                out.push(tok);
            }
        }
        out
    }

    /// Return all tokens covered by the combined dependency subtrees of tokens in this span.
    #[must_use]
    pub fn subtree(&self) -> Vec<Token<'a>> {
        if self.is_empty() {
            return Vec::new();
        }
        let tokens = self.doc.tokens_slice();
        let mut min_edge = self.start;
        let mut max_edge = self.end - 1;
        for tok in &tokens[self.start..self.end] {
            min_edge = min_edge.min(tok.l_edge as usize);
            max_edge = max_edge.max(tok.r_edge as usize);
        }
        let clamped_max = max_edge.min(tokens.len().saturating_sub(1));
        (min_edge..=clamped_max)
            .map(|i| Token::new(self.doc, i))
            .collect()
    }

    /// Copy this span's tokens and annotations into a standalone [`Doc`].
    pub fn as_doc(&self, copy_user_data: bool) -> Result<Doc> {
        let words: Vec<&str> = self.iter().map(|t| t.text()).collect();
        let spaces: Vec<bool> = self
            .iter()
            .enumerate()
            .map(|(k, t)| {
                if k + 1 == words.len() {
                    false
                } else {
                    !t.whitespace_().is_empty()
                }
            })
            .collect();
        let mut new_doc = Doc::from_words(Arc::clone(self.doc.vocab()), &words, Some(&spaces))?;
        let src_tokens = self.doc.tokens_slice();
        let dst_tokens = new_doc.tokens_slice_mut();
        for (offset, dst) in dst_tokens.iter_mut().enumerate() {
            let src_i = self.start + offset;
            let src = &src_tokens[src_i];
            dst.dep = src.dep;
            dst.tag = src.tag;
            dst.pos = src.pos;
            dst.morph = src.morph;
            dst.lemma = src.lemma;
            dst.norm = src.norm;
            dst.ent_iob = src.ent_iob;
            dst.ent_type = src.ent_type;
            dst.ent_id = src.ent_id;
            dst.ent_kb_id = src.ent_kb_id;
            dst.sent_start = src.sent_start;

            let src_head_abs = src_i as isize + src.head as isize;
            if src_head_abs >= self.start as isize && src_head_abs < self.end as isize {
                dst.head = src.head;
            } else {
                dst.head = 0;
            }
        }
        if !dst_tokens.is_empty() && dst_tokens[0].ent_iob == ENT_IOB_INSIDE {
            dst_tokens[0].ent_iob = ENT_IOB_BEGIN;
        }
        new_doc.recompute_tree_caches();

        if copy_user_data {
            let span_start_char = self.start_char();
            let span_end_char = self.end_char();
            for (key, value) in self.doc.user_data() {
                match key {
                    UserDataKey::Extension {
                        name,
                        start: Some(s),
                        end: None,
                    } if *s >= span_start_char && *s < span_end_char => {
                        new_doc.user_data_mut().insert(
                            UserDataKey::token_ext(name.clone(), s - span_start_char),
                            value.clone(),
                        );
                    }
                    UserDataKey::Extension {
                        name,
                        start: Some(s),
                        end: Some(e),
                    } if *s >= span_start_char && *e <= span_end_char => {
                        new_doc.user_data_mut().insert(
                            UserDataKey::span_ext(
                                name.clone(),
                                s - span_start_char,
                                e - span_start_char,
                            ),
                            value.clone(),
                        );
                    }
                    UserDataKey::Extension {
                        name,
                        start: None,
                        end: None,
                    } => {
                        new_doc
                            .user_data_mut()
                            .insert(UserDataKey::doc_ext(name.clone()), value.clone());
                    }
                    UserDataKey::Custom(custom) => {
                        new_doc
                            .user_data_mut()
                            .insert(UserDataKey::Custom(custom.clone()), value.clone());
                    }
                    _ => {}
                }
            }
        }

        Ok(new_doc)
    }

    /// Return an owned slice of `Doc::tensor` covering `[self.start..self.end)` (or empty `(0, 0)`).
    pub fn tensor(&self) -> Result<Floats2d> {
        if self.doc.tensor().is_empty() {
            Ok(Floats2d::empty())
        } else {
            self.doc.tensor().slice_rows(self.start, self.end)
        }
    }

    /// Borrow the contiguous row slice of `Doc::tensor` covering `[self.start..self.end)`, if present.
    #[must_use]
    pub fn tensor_slice(&self) -> Option<&'a [f32]> {
        if self.doc.tensor().is_empty() {
            None
        } else {
            self.doc.tensor().rows_slice(self.start, self.end)
        }
    }

    /// Return whether this span has an associated word vector or contextual tensor.
    pub fn has_vector(&self) -> Result<bool> {
        if self.doc.vocab().vectors_size()? > 0 {
            for tok in self.iter() {
                if tok.has_vector()? {
                    return Ok(true);
                }
            }
            Ok(false)
        } else {
            Ok(!self.doc.tensor().is_empty())
        }
    }

    /// Return the L2 norm of this span's vector representation (`0.0` for empty/zero vectors).
    pub fn vector_norm(&self) -> Result<f32> {
        let vec = self.vector()?;
        Ok(l2_norm_f32(&vec))
    }

    /// Return this span's mean semantic vector over its constituent tokens.
    pub fn vector(&self) -> Result<Vec<f32>> {
        let width = self.doc.vocab().vectors_length()?;
        if self.is_empty() {
            return Ok(vec![0.0_f32; width]);
        }
        let mut iter = self.iter();
        let Some(first) = iter.next() else {
            return Ok(vec![0.0_f32; width]);
        };
        let first_vec = first.vector()?;
        let mut sum: Vec<f64> = first_vec.iter().map(|&v| f64::from(v)).collect();
        for tok in iter {
            let tv = tok.vector()?;
            for (dst, &src) in sum.iter_mut().zip(tv.iter()) {
                *dst += f64::from(src);
            }
        }
        let denom = self.len() as f64;
        Ok(sum.into_iter().map(|v| (v / denom) as f32).collect())
    }

    /// Compute semantic cosine similarity with `other` (`1.0` for identical token sequences, `0.0` on zero norm).
    pub fn similarity(&self, other: Span<'_>) -> Result<f64> {
        let (attr, n_keys_signed) = self
            .doc
            .vocab()
            .with_vectors(|v| (v.attr(), v.n_keys_signed()))?;
        if self.len() == other.len() {
            let mut identical = true;
            for offset in 0..self.len() {
                let a = token_vector_attr(&self.doc.tokens_slice()[self.start + offset], attr);
                let b = token_vector_attr(&other.doc.tokens_slice()[other.start + offset], attr);
                if a != b {
                    identical = false;
                    break;
                }
            }
            if identical {
                return Ok(1.0);
            }
        }
        if n_keys_signed == 0 {
            emit_warning(
                "W007",
                "The model you're using has no word vectors loaded, so the result of the Span.similarity method will be based on the tagger, parser and NER, which may not give useful similarity judgements.",
            );
        }
        let norm_a = self.vector_norm()?;
        let norm_b = other.vector_norm()?;
        if norm_a == 0.0 || norm_b == 0.0 {
            if !self.has_vector()? || !other.has_vector()? {
                emit_warning("W008", "Evaluating Span.similarity based on empty vectors.");
            }
            return Ok(0.0);
        }
        let vec_a = self.vector()?;
        let vec_b = other.vector()?;
        cosine_from_vectors_and_norms(&vec_a, norm_a, &vec_b, norm_b)
    }
}

fn count_words_to_root(doc: &Doc, start_idx: usize) -> Result<usize> {
    let tokens = doc.tokens_slice();
    let len = tokens.len();
    let mut cur = start_idx;
    let mut n = 0usize;
    while tokens[cur].head != 0 {
        let next = cur as isize + tokens[cur].head as isize;
        if next < 0 || next as usize >= len {
            return Err(SpacyError::domain(
                "E039",
                "Array bounds exceeded while searching for root word. This likely means the parse tree is in an invalid state.",
            ));
        }
        cur = next as usize;
        n += 1;
        if n >= len {
            return Err(SpacyError::domain(
                "E039",
                "Array bounds exceeded while searching for root word. This likely means the parse tree is in an invalid state.",
            ));
        }
    }
    Ok(n)
}
