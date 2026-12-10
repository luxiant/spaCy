//! Lightweight read-only (`Token<'a>`) and single-token mutable (`TokenMut<'a>`) views.

use std::fmt;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::attrs::AttrId;
use crate::diag::emit_warning;
use crate::lexeme::Lexeme;
use crate::parts_of_speech::Pos;
use crate::structs::{
    OOV_RANK, TokenData, ent_iob_from_str, ent_iob_to_str, sent_start_from_option,
    sent_start_to_option, validate_ent_iob,
};
use crate::symbols;
use crate::tokens::doc::{Doc, cosine_from_vectors_and_norms, l2_norm_f32, token_vector_attr};
use crate::tokens::morphanalysis::MorphAnalysis;
use crate::tokens::span::Span;
use crate::tokens::underscore::{ExtensionSpec, ExtensionTarget, Underscore, UnderscoreMut};
use crate::typedefs::HashId;
use crate::vocab::Vocab;

// DD:DQ-43 — Read lexical attributes in O(1) directly from TokenData's embedded LexemeData snapshot.
// DD:DQ-45 — Provide Copy Token<'a> read view and TokenMut<'a> single-token mutator view.
// DD:DQ-46 — Implement cycle-safe dependency traversal and MorphAnalysis access.
// DD:DQ-120 — Implement Token::tensor, vector, has_vector, vector_norm, and similarity.
// DD:O-4 — Release O-4 vector placeholders on Token.
// DD:DQ-51 — Expose Token::set_extension/has_extension/remove_extension delegating to Vocab.
// DD:DQ-53 — Provide Token::ext() and TokenMut::ext_mut() extension views.

/// Lightweight `Copy` read-only view of a single token inside a [`Doc`].
#[derive(Debug, Clone, Copy)]
pub struct Token<'a> {
    doc: &'a Doc,
    i: usize,
}

impl PartialEq for Token<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.doc, other.doc) && self.i == other.i
    }
}

impl Eq for Token<'_> {}

impl fmt::Display for Token<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.text())
    }
}

impl<'a> Token<'a> {
    #[must_use]
    pub(crate) const fn new(doc: &'a Doc, i: usize) -> Self {
        Self { doc, i }
    }

    #[inline]
    fn data(&self) -> &'a TokenData {
        &self.doc.tokens_slice()[self.i]
    }

    /// Register a custom extension attribute for `Token` on `vocab`.
    pub fn set_extension(
        vocab: &Vocab,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        vocab.set_extension(ExtensionTarget::Token, name, spec, force)
    }

    /// Return `true` if a `Token` extension named `name` is registered on `vocab`.
    pub fn has_extension(vocab: &Vocab, name: &str) -> Result<bool> {
        vocab.has_extension(ExtensionTarget::Token, name)
    }

    /// Remove a registered `Token` extension from `vocab` (preserving existing `Doc::user_data`).
    pub fn remove_extension(vocab: &Vocab, name: &str) -> Result<ExtensionSpec> {
        vocab.remove_extension(ExtensionTarget::Token, name)
    }

    /// Return a read-only custom extension view ([`Underscore`]) for this token.
    #[must_use]
    pub const fn ext(&self) -> Underscore<'a> {
        Underscore::for_token(*self)
    }

    /// Return a reference to the owning [`Doc`].
    #[must_use]
    pub const fn doc(&self) -> &'a Doc {
        self.doc
    }

    /// Return the zero-based token index within the owning [`Doc`].
    #[must_use]
    pub const fn i(&self) -> usize {
        self.i
    }

    /// Return the Unicode scalar (`char`) start offset of this token within `Doc::text`.
    #[must_use]
    pub fn idx(&self) -> usize {
        self.data().idx
    }

    /// Return the number of Unicode scalar values (`char`s) in this token's text.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data().lex.length as usize
    }

    /// Return `true` if this token has zero length.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a zero-copy slice of this token's verbatim text without trailing whitespace.
    #[must_use]
    pub fn text(&self) -> &'a str {
        let d = self.data();
        &self.doc.text()[d.byte_idx..d.byte_idx + d.byte_len]
    }

    /// Return a zero-copy slice of this token's verbatim text including any trailing space.
    #[must_use]
    pub fn text_with_ws(&self) -> &'a str {
        let d = self.data();
        &self.doc.text()[d.byte_idx..d.byte_idx + d.byte_len + d.ws_byte_len]
    }

    /// Return the trailing whitespace slice (`" "` or `""`).
    #[must_use]
    pub fn whitespace_(&self) -> &'a str {
        if self.data().spacy { " " } else { "" }
    }

    /// Return a [`Lexeme`] snapshot constructed from this token's embedded [`crate::structs::LexemeData`].
    #[must_use]
    pub fn lexeme(&self) -> Lexeme {
        Lexeme::new(self.data().lex, Arc::clone(self.doc.vocab().strings()))
    }

    /// Return the hash ID of the verbatim text (`ORTH`).
    #[must_use]
    pub fn orth(&self) -> HashId {
        self.data().lex.orth
    }

    /// Return the verbatim text slice (`ORTH`).
    #[must_use]
    pub fn orth_(&self) -> &'a str {
        self.text()
    }

    /// Return the lowercase hash ID (`LOWER`).
    #[must_use]
    pub fn lower(&self) -> HashId {
        self.data().lex.lower
    }

    /// Resolve the lowercase form string (`LOWER`) from `Vocab::strings`.
    pub fn lower_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.lower())
    }

    /// Return the normalized form hash ID (`NORM`), falling back to `lex.norm` when unset (`0`).
    #[must_use]
    pub fn norm(&self) -> HashId {
        let d = self.data();
        if d.norm != 0 { d.norm } else { d.lex.norm }
    }

    /// Resolve the normalized form string (`NORM`) from `Vocab::strings`.
    pub fn norm_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.norm())
    }

    /// Return the orthographic shape hash ID (`SHAPE`).
    #[must_use]
    pub fn shape(&self) -> HashId {
        self.data().lex.shape
    }

    /// Resolve the orthographic shape string (`SHAPE`) from `Vocab::strings`.
    pub fn shape_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.shape())
    }

    /// Return the prefix hash ID (`PREFIX`).
    #[must_use]
    pub fn prefix(&self) -> HashId {
        self.data().lex.prefix
    }

    /// Resolve the prefix string (`PREFIX`) from `Vocab::strings`.
    pub fn prefix_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.prefix())
    }

    /// Return the suffix hash ID (`SUFFIX`).
    #[must_use]
    pub fn suffix(&self) -> HashId {
        self.data().lex.suffix
    }

    /// Resolve the suffix string (`SUFFIX`) from `Vocab::strings`.
    pub fn suffix_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.suffix())
    }

    /// Return the vocabulary language code hash ID (`LANG`).
    #[must_use]
    pub fn lang(&self) -> HashId {
        self.data().lex.lang
    }

    /// Resolve the vocabulary language code string (`LANG`) from `Vocab::strings`.
    pub fn lang_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.lang())
    }

    /// Return the smoothed log-probability estimate (`PROB`).
    #[must_use]
    pub fn prob(&self) -> f32 {
        self.data().lex.prob
    }

    /// Return the scalar sentiment score.
    #[must_use]
    pub fn sentiment(&self) -> f32 {
        self.data().lex.sentiment
    }

    /// Check whether boolean lexical flag `attr` is set on this token's lexeme snapshot.
    #[must_use]
    pub fn check_flag(&self, attr: AttrId) -> bool {
        self.data().lex.check_flag(attr)
    }

    /// Return `true` if all characters in the token are alphabetic.
    #[must_use]
    pub fn is_alpha(&self) -> bool {
        self.check_flag(AttrId::IsAlpha)
    }

    /// Return `true` if all characters in the token are ASCII.
    #[must_use]
    pub fn is_ascii(&self) -> bool {
        self.check_flag(AttrId::IsAscii)
    }

    /// Return `true` if all characters in the token are digits.
    #[must_use]
    pub fn is_digit(&self) -> bool {
        self.check_flag(AttrId::IsDigit)
    }

    /// Return `true` if the token is lowercase.
    #[must_use]
    pub fn is_lower(&self) -> bool {
        self.check_flag(AttrId::IsLower)
    }

    /// Return `true` if the token is uppercase.
    #[must_use]
    pub fn is_upper(&self) -> bool {
        self.check_flag(AttrId::IsUpper)
    }

    /// Return `true` if the token is titlecase.
    #[must_use]
    pub fn is_title(&self) -> bool {
        self.check_flag(AttrId::IsTitle)
    }

    /// Return `true` if the token consists of punctuation characters.
    #[must_use]
    pub fn is_punct(&self) -> bool {
        self.check_flag(AttrId::IsPunct)
    }

    /// Return `true` if the token consists of whitespace characters.
    #[must_use]
    pub fn is_space(&self) -> bool {
        self.check_flag(AttrId::IsSpace)
    }

    /// Return `true` if the token is a bracket character.
    #[must_use]
    pub fn is_bracket(&self) -> bool {
        self.check_flag(AttrId::IsBracket)
    }

    /// Return `true` if the token is a quote character.
    #[must_use]
    pub fn is_quote(&self) -> bool {
        self.check_flag(AttrId::IsQuote)
    }

    /// Return `true` if the token is left punctuation.
    #[must_use]
    pub fn is_left_punct(&self) -> bool {
        self.check_flag(AttrId::IsLeftPunct)
    }

    /// Return `true` if the token is right punctuation.
    #[must_use]
    pub fn is_right_punct(&self) -> bool {
        self.check_flag(AttrId::IsRightPunct)
    }

    /// Return `true` if the token is a currency symbol.
    #[must_use]
    pub fn is_currency(&self) -> bool {
        self.check_flag(AttrId::IsCurrency)
    }

    /// Return `true` if the token resembles a URL.
    #[must_use]
    pub fn like_url(&self) -> bool {
        self.check_flag(AttrId::LikeUrl)
    }

    /// Return `true` if the token resembles a number.
    #[must_use]
    pub fn like_num(&self) -> bool {
        self.check_flag(AttrId::LikeNum)
    }

    /// Return `true` if the token resembles an email address.
    #[must_use]
    pub fn like_email(&self) -> bool {
        self.check_flag(AttrId::LikeEmail)
    }

    /// Return `true` if the token is marked as a stop word.
    #[must_use]
    pub fn is_stop(&self) -> bool {
        self.check_flag(AttrId::IsStop)
    }

    /// Return `true` if the token's lexeme is out of vocabulary (`lex.id == OOV_RANK`).
    #[must_use]
    pub fn is_oov(&self) -> bool {
        self.data().lex.id == OOV_RANK
    }

    /// Return the coarse Universal Dependencies part-of-speech tag ([`Pos`]).
    #[must_use]
    pub fn pos(&self) -> Pos {
        self.data().pos
    }

    /// Return the canonical string name of the coarse part-of-speech tag (`""` when unset).
    #[must_use]
    pub fn pos_(&self) -> &'static str {
        self.data().pos.as_str()
    }

    /// Return the fine-grained part-of-speech tag hash ID (`TAG`).
    #[must_use]
    pub fn tag(&self) -> HashId {
        self.data().tag
    }

    /// Resolve the fine-grained part-of-speech tag string (`TAG`) from `Vocab::strings`.
    pub fn tag_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.tag())
    }

    /// Return the syntactic dependency relation label hash ID (`DEP`).
    #[must_use]
    pub fn dep(&self) -> HashId {
        self.data().dep
    }

    /// Resolve the syntactic dependency relation label string (`DEP`) from `Vocab::strings`.
    pub fn dep_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.dep())
    }

    /// Return the lemma hash ID (`LEMMA`).
    #[must_use]
    pub fn lemma(&self) -> HashId {
        self.data().lemma
    }

    /// Resolve the lemma string (`LEMMA`) from `Vocab::strings`.
    pub fn lemma_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.lemma())
    }

    /// Return the raw interned morphological analysis hash ID (`MORPH`).
    #[must_use]
    pub fn morph_id(&self) -> HashId {
        self.data().morph
    }

    /// Return the Layer 3 [`MorphAnalysis`] view for this token.
    pub fn morph(&self) -> Result<MorphAnalysis> {
        MorphAnalysis::from_key(Arc::clone(self.doc.vocab()), self.data().morph)
    }

    /// Return the entity IOB integer code (`0=""`, `1="I"`, `2="O"`, `3="B"`).
    #[must_use]
    pub fn ent_iob(&self) -> u8 {
        self.data().ent_iob
    }

    /// Return the entity IOB string (`""`, `"I"`, `"O"`, or `"B"`).
    #[must_use]
    pub fn ent_iob_(&self) -> &'static str {
        if let Some(s) = ent_iob_to_str(self.data().ent_iob) {
            return s;
        }
        ""
    }

    /// Return the named entity type hash ID (`ENT_TYPE`).
    #[must_use]
    pub fn ent_type(&self) -> HashId {
        self.data().ent_type
    }

    /// Resolve the named entity type string (`ENT_TYPE`) from `Vocab::strings`.
    pub fn ent_type_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.ent_type())
    }

    /// Return the entity identifier hash ID (`ENT_ID`).
    #[must_use]
    pub fn ent_id(&self) -> HashId {
        self.data().ent_id
    }

    /// Resolve the entity identifier string (`ENT_ID`) from `Vocab::strings`.
    pub fn ent_id_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.ent_id())
    }

    /// Return the entity knowledge-base ID hash (`ENT_KB_ID`).
    #[must_use]
    pub fn ent_kb_id(&self) -> HashId {
        self.data().ent_kb_id
    }

    /// Resolve the entity knowledge-base ID string (`ENT_KB_ID`) from `Vocab::strings`.
    pub fn ent_kb_id_(&self) -> Result<Arc<str>> {
        self.doc.vocab().strings().get(self.ent_kb_id())
    }

    /// Return the three-state sentence-start marker (`Some(true)`, `Some(false)`, or `None`).
    #[must_use]
    pub fn is_sent_start(&self) -> Option<bool> {
        sent_start_to_option(self.data().sent_start)
    }

    /// Return whether this token terminates a sentence (`Some(true)`, `Some(false)`, or `None`).
    #[must_use]
    pub fn is_sent_end(&self) -> Option<bool> {
        let len = self.doc.len();
        if self.i + 1 < len {
            sent_start_to_option(self.doc.tokens_slice()[self.i + 1].sent_start)
        } else if self.doc.has_annotation(AttrId::SentStart) {
            Some(true)
        } else {
            None
        }
    }

    /// Return the sentence [`Span`] containing this token.
    ///
    /// Returns [`SpacyError::Domain`] (`E030`) if sentence boundaries are unset.
    pub fn sent(&self) -> Result<Span<'a>> {
        self.doc.sent_for_token(self.i)
    }

    /// Return the absolute index of this token's syntactic head.
    #[must_use]
    pub(crate) fn head_index(&self) -> usize {
        let raw = self.i as isize + self.data().head as isize;
        if raw < 0 {
            0
        } else {
            let idx = raw as usize;
            let len = self.doc.len();
            if idx < len { idx } else { self.i }
        }
    }

    /// Return this token's syntactic head [`Token`].
    #[must_use]
    pub fn head(&self) -> Token<'a> {
        Token::new(self.doc, self.head_index())
    }

    /// Return all immediate syntactic children of this token in document order.
    #[must_use]
    pub fn children(&self) -> Vec<Token<'a>> {
        let tokens = self.doc.tokens_slice();
        let d = self.data();
        let start = (d.l_edge as usize).min(self.i);
        let end = (d.r_edge as usize).max(self.i).min(tokens.len() - 1);
        let mut out = Vec::with_capacity((d.l_kids + d.r_kids) as usize);
        for (j, tok) in tokens.iter().enumerate().take(end + 1).skip(start) {
            if j != self.i {
                let h = j as isize + tok.head as isize;
                if h == self.i as isize {
                    out.push(Token::new(self.doc, j));
                }
            }
        }
        out
    }

    /// Return immediate syntactic children strictly to the left of this token in document order.
    #[must_use]
    pub fn lefts(&self) -> Vec<Token<'a>> {
        let tokens = self.doc.tokens_slice();
        let d = self.data();
        let start = (d.l_edge as usize).min(self.i);
        let mut out = Vec::with_capacity(d.l_kids as usize);
        for (j, tok) in tokens.iter().enumerate().take(self.i).skip(start) {
            if j as isize + tok.head as isize == self.i as isize {
                out.push(Token::new(self.doc, j));
            }
        }
        out
    }

    /// Return immediate syntactic children strictly to the right of this token in document order.
    #[must_use]
    pub fn rights(&self) -> Vec<Token<'a>> {
        let tokens = self.doc.tokens_slice();
        let d = self.data();
        let end = (d.r_edge as usize).min(tokens.len().saturating_sub(1));
        let mut out = Vec::with_capacity(d.r_kids as usize);
        for (j, tok) in tokens.iter().enumerate().take(end + 1).skip(self.i + 1) {
            if j as isize + tok.head as isize == self.i as isize {
                out.push(Token::new(self.doc, j));
            }
        }
        out
    }

    /// Return syntactic ancestors walking upward toward the root with cycle protection.
    #[must_use]
    pub fn ancestors(&self) -> Vec<Token<'a>> {
        let len = self.doc.len();
        let mut visited = vec![false; len];
        visited[self.i] = true;
        let mut out = Vec::new();
        let mut cur = *self;
        while out.len() < len {
            let next_idx = cur.head_index();
            if next_idx == cur.i || visited[next_idx] {
                break;
            }
            visited[next_idx] = true;
            cur = Token::new(self.doc, next_idx);
            out.push(cur);
        }
        out
    }

    /// Return all tokens in this token's contiguous dependency subtree (`l_edge..=r_edge`).
    #[must_use]
    pub fn subtree(&self) -> Vec<Token<'a>> {
        let d = self.data();
        let len = self.doc.len();
        let start = (d.l_edge as usize).min(self.i);
        let end = (d.r_edge as usize).max(self.i).min(len.saturating_sub(1));
        (start..=end).map(|j| Token::new(self.doc, j)).collect()
    }

    /// Return the cached count of immediate left syntactic children.
    #[must_use]
    pub fn n_lefts(&self) -> u32 {
        self.data().l_kids
    }

    /// Return the cached count of immediate right syntactic children.
    #[must_use]
    pub fn n_rights(&self) -> u32 {
        self.data().r_kids
    }

    /// Return the leftmost token in this token's dependency subtree.
    #[must_use]
    pub fn left_edge(&self) -> Token<'a> {
        let idx = (self.data().l_edge as usize).min(self.doc.len().saturating_sub(1));
        Token::new(self.doc, idx)
    }

    /// Return the rightmost token in this token's dependency subtree.
    #[must_use]
    pub fn right_edge(&self) -> Token<'a> {
        let idx = (self.data().r_edge as usize).min(self.doc.len().saturating_sub(1));
        Token::new(self.doc, idx)
    }

    /// Return `true` if `self` is a strict syntactic ancestor of `descendant`.
    #[must_use]
    pub fn is_ancestor(&self, descendant: Token<'a>) -> bool {
        if !std::ptr::eq(self.doc, descendant.doc) {
            return false;
        }
        descendant.ancestors().iter().any(|anc| anc.i == self.i)
    }

    /// Borrow this token's contextual tensor row from `Doc::tensor`, if present.
    #[must_use]
    pub fn tensor(&self) -> Option<&'a [f32]> {
        if self.doc.tensor().is_empty() {
            None
        } else {
            self.doc.tensor().row(self.i)
        }
    }

    /// Return whether this token has an associated word vector or contextual tensor row.
    pub fn has_vector(&self) -> Result<bool> {
        let vocab = self.doc.vocab();
        if vocab.vectors_size()? == 0 && !self.doc.tensor().is_empty() {
            return Ok(true);
        }
        let attr = vocab.with_vectors(|v| v.attr())?;
        let key = token_vector_attr(&self.doc.tokens_slice()[self.i], attr);
        vocab.has_vector(key)
    }

    /// Return the L2 norm of this token's vector representation (`0.0` for empty/zero vectors).
    pub fn vector_norm(&self) -> Result<f32> {
        let vec = self.vector()?;
        Ok(l2_norm_f32(&vec))
    }

    /// Return this token's vector (static vocab vector takes priority; falls back to `Doc::tensor[i]`).
    pub fn vector(&self) -> Result<Vec<f32>> {
        let vocab = self.doc.vocab();
        if vocab.vectors_size()? == 0 && !self.doc.tensor().is_empty() {
            let row = self.doc.tensor().row(self.i).ok_or_else(|| {
                SpacyError::Tensor(format!(
                    "token index {} out of bounds for Doc::tensor with {} rows",
                    self.i,
                    self.doc.tensor().nrows()
                ))
            })?;
            return Ok(row.to_vec());
        }
        let attr = vocab.with_vectors(|v| v.attr())?;
        let key = token_vector_attr(&self.doc.tokens_slice()[self.i], attr);
        vocab.get_vector(key)
    }

    /// Compute semantic cosine similarity with `other` (`1.0` for identical attribute hash, `0.0` on zero norm).
    pub fn similarity(&self, other: Token<'_>) -> Result<f64> {
        let (attr, n_keys_signed) = self
            .doc
            .vocab()
            .with_vectors(|v| (v.attr(), v.n_keys_signed()))?;
        if token_vector_attr(&self.doc.tokens_slice()[self.i], attr)
            == token_vector_attr(&other.doc.tokens_slice()[other.i], attr)
        {
            return Ok(1.0);
        }
        if n_keys_signed == 0 {
            emit_warning(
                "W007",
                "The model you're using has no word vectors loaded, so the result of the Token.similarity method will be based on the tagger, parser and NER, which may not give useful similarity judgements.",
            );
        }
        let norm_a = self.vector_norm()?;
        let norm_b = other.vector_norm()?;
        if norm_a == 0.0 || norm_b == 0.0 {
            if !self.has_vector()? || !other.has_vector()? {
                emit_warning(
                    "W008",
                    "Evaluating Token.similarity based on empty vectors.",
                );
            }
            return Ok(0.0);
        }
        let vec_a = self.vector()?;
        let vec_b = other.vector()?;
        cosine_from_vectors_and_norms(&vec_a, norm_a, &vec_b, norm_b)
    }
}

/// Mutable view for updating single-token annotations in place without exposing raw internals.
#[derive(Debug)]
pub struct TokenMut<'a> {
    doc: &'a mut Doc,
    i: usize,
}

impl<'a> TokenMut<'a> {
    #[must_use]
    pub(crate) fn new(doc: &'a mut Doc, i: usize) -> Self {
        Self { doc, i }
    }

    /// Return the zero-based token index within the owning [`Doc`].
    #[must_use]
    pub const fn i(&self) -> usize {
        self.i
    }

    /// Reborrow this mutable view as an immutable [`Token`].
    #[must_use]
    pub fn as_token(&self) -> Token<'_> {
        Token::new(self.doc, self.i)
    }

    /// Return a read-only custom extension view ([`Underscore`]) for this token.
    #[must_use]
    pub fn ext(&self) -> Underscore<'_> {
        Underscore::for_token(Token::new(self.doc, self.i))
    }

    /// Return a mutable custom extension view ([`UnderscoreMut`]) for this token.
    #[must_use]
    pub fn ext_mut(&mut self) -> UnderscoreMut<'_> {
        UnderscoreMut::for_token(self.doc, self.i)
    }

    /// Set the coarse Universal Dependencies part-of-speech tag.
    pub fn set_pos(&mut self, pos: Pos) {
        self.doc.tokens_slice_mut()[self.i].pos = pos;
    }

    /// Parse and set the coarse part-of-speech tag from a canonical name (`""`, `"NOUN"`, etc.).
    pub fn set_pos_str(&mut self, pos: &str) -> Result<()> {
        let parsed = Pos::from_name(pos).ok_or_else(|| {
            SpacyError::InvalidInput(format!("unknown universal POS tag '{pos}'"))
        })?;
        self.set_pos(parsed);
        Ok(())
    }

    /// Set the fine-grained part-of-speech tag hash ID.
    pub fn set_tag(&mut self, tag: HashId) {
        self.doc.tokens_slice_mut()[self.i].tag = tag;
    }

    /// Intern and set the fine-grained part-of-speech tag string.
    pub fn set_tag_str(&mut self, tag: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(tag)?;
        self.set_tag(id);
        Ok(())
    }

    /// Set the lemma hash ID.
    pub fn set_lemma(&mut self, lemma: HashId) {
        self.doc.tokens_slice_mut()[self.i].lemma = lemma;
    }

    /// Intern and set the lemma string.
    pub fn set_lemma_str(&mut self, lemma: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(lemma)?;
        self.set_lemma(id);
        Ok(())
    }

    /// Set the syntactic dependency relation label hash ID.
    pub fn set_dep(&mut self, dep: HashId) {
        self.doc.tokens_slice_mut()[self.i].dep = dep;
    }

    /// Intern and set the syntactic dependency relation label string.
    pub fn set_dep_str(&mut self, dep: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(dep)?;
        self.set_dep(id);
        Ok(())
    }

    /// Set the morphological analysis hash ID, validating registration in `Vocab::morphology`.
    pub fn set_morph(&mut self, morph_id: HashId) -> Result<()> {
        if morph_id != 0
            && morph_id != symbols::UNDERSCORE
            && !self.doc.vocab().morphology().contains_id(morph_id)?
        {
            return Err(SpacyError::domain(
                "E018",
                format!(
                    "Can't retrieve morphological analysis for hash '{morph_id}'. Register it via Vocab::morphology before assignment."
                ),
            ));
        }
        self.doc.tokens_slice_mut()[self.i].morph = morph_id;
        Ok(())
    }

    /// Parse, normalize, intern, and assign a UD FEATS string via `Vocab::morphology`.
    pub fn set_morph_str(&mut self, feats: &str) -> Result<()> {
        let id = self.doc.vocab().morphology().add(feats)?;
        self.doc.tokens_slice_mut()[self.i].morph = id;
        Ok(())
    }

    /// Set the token-level normalized form hash ID (`0` restores fallback to `lex.norm`).
    pub fn set_norm(&mut self, norm: HashId) {
        self.doc.tokens_slice_mut()[self.i].norm = norm;
    }

    /// Intern and set the token-level normalized form string.
    pub fn set_norm_str(&mut self, norm: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(norm)?;
        self.set_norm(id);
        Ok(())
    }

    /// Set the three-state sentence start marker (`Some(true)`, `Some(false)`, or `None`).
    ///
    /// Returns [`SpacyError::Domain`] (`E043`) if the document already has dependency (`DEP`)
    /// annotations, matching Python spaCy's sentence boundary mutation guard.
    pub fn set_sent_start(&mut self, value: Option<bool>) -> Result<()> {
        if self.doc.has_annotation(AttrId::Dep) {
            return Err(SpacyError::domain(
                "E043",
                "Refusing to write to token.sent_start if its document is parsed, because this may cause inconsistent state.",
            ));
        }
        self.doc.tokens_slice_mut()[self.i].sent_start = sent_start_from_option(value);
        Ok(())
    }

    /// Set the entity IOB integer code (`0..=3`).
    pub fn set_ent_iob(&mut self, iob: u8) -> Result<()> {
        let validated = validate_ent_iob(iob)?;
        self.doc.tokens_slice_mut()[self.i].ent_iob = validated;
        Ok(())
    }

    /// Parse and set the entity IOB string (`""`, `"I"`, `"O"`, or `"B"`).
    pub fn set_ent_iob_str(&mut self, iob: &str) -> Result<()> {
        let code = ent_iob_from_str(iob)?;
        self.doc.tokens_slice_mut()[self.i].ent_iob = code;
        Ok(())
    }

    /// Set the named entity type hash ID.
    pub fn set_ent_type(&mut self, ent_type: HashId) {
        self.doc.tokens_slice_mut()[self.i].ent_type = ent_type;
    }

    /// Intern and set the named entity type string.
    pub fn set_ent_type_str(&mut self, ent_type: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(ent_type)?;
        self.set_ent_type(id);
        Ok(())
    }

    /// Set the entity identifier hash ID.
    pub fn set_ent_id(&mut self, ent_id: HashId) {
        self.doc.tokens_slice_mut()[self.i].ent_id = ent_id;
    }

    /// Intern and set the entity identifier string.
    pub fn set_ent_id_str(&mut self, ent_id: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(ent_id)?;
        self.set_ent_id(id);
        Ok(())
    }

    /// Set the entity knowledge-base ID hash.
    pub fn set_ent_kb_id(&mut self, ent_kb_id: HashId) {
        self.doc.tokens_slice_mut()[self.i].ent_kb_id = ent_kb_id;
    }

    /// Intern and set the entity knowledge-base ID string.
    pub fn set_ent_kb_id_str(&mut self, ent_kb_id: &str) -> Result<()> {
        let id = self.doc.vocab().strings().add(ent_kb_id)?;
        self.set_ent_kb_id(id);
        Ok(())
    }
}
