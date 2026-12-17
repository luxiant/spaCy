//! Single-owner Layer 3 document container (`Doc`) managing tokens, annotations,
//! span groups, retokenization, custom extensions, and serialization.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::array::Floats2d;

use crate::attrs::AttrId;
use crate::diag::emit_warning;
use crate::parts_of_speech::Pos;
use crate::structs::{
    ENT_IOB_BEGIN, ENT_IOB_INSIDE, ENT_IOB_OUTSIDE, ENT_IOB_UNSET, SENT_START_FALSE,
    SENT_START_TRUE, SENT_START_UNSET, TokenData,
};
use crate::tokens::retokenize::Retokenizer;
use crate::tokens::serialize::{
    AttrArray, doc_from_array, doc_from_bytes, doc_from_disk, doc_to_array, doc_to_array_single,
    doc_to_bytes, doc_to_disk,
};
use crate::tokens::span::Span;
use crate::tokens::span_group::{SpanGroup, SpanRecord};
use crate::tokens::token::{Token, TokenMut};
use crate::tokens::underscore::{
    ExtValue, ExtensionSpec, ExtensionTarget, Underscore, UnderscoreMut, UserDataKey,
};
use crate::vocab::Vocab;

// DD:DQ-43 — Store flat TokenData records with embedded LexemeData snapshots and provide refresh_lexemes().
// DD:DQ-44 — Own Arc<Vocab>, Vec<TokenData>, lossless text cache, dual char/byte offsets, and char_span modes.
// DD:DQ-45 — Separate single-token TokenMut mutations from Doc-level set_head/set_ents invariants.
// DD:DQ-46 — Enforce strict sentence/entity validation and dependency tree caches.
// DD:DQ-120 — Own Doc::tensor and implement Doc/Token/Span vector, has_vector, vector_norm, and similarity.
// DD:O-4 — Release O-4 vector and similarity placeholders on Doc.
// DD:DQ-47 — Validate SpanGroup bounds on registration in Doc::set_span_group.
// DD:DQ-48 — Provide closure transaction Doc::retokenize without implicit Drop commits.
// DD:DQ-50 — Store Doc::user_data deterministically in BTreeMap<UserDataKey, ExtValue>.
// DD:DQ-51 — Expose Doc::set_extension/has_extension/remove_extension delegating to Vocab.
// DD:DQ-53 — Provide Doc::ext(), Doc::ext_mut(), and Doc::span_ext_mut().
// DD:DQ-54 — Expose Doc::to_array, from_array, to_bytes, from_bytes, to_disk, and from_disk.

const MAX_EDGE_CONVERGENCE_ITERS: usize = 10;

/// Character-to-token boundary alignment policy used by [`Doc::char_span`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignmentMode {
    /// Character boundaries must match exact token boundaries.
    #[default]
    Strict,
    /// Shrink inward to include only tokens completely within `[start_char, end_char)`.
    Contract,
    /// Expand outward to include every token at least partially covered by `[start_char, end_char)`.
    Expand,
}

/// Default entity IOB assignment applied by [`Doc::set_ents`] to tokens not covered by any input span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SetEntsDefault {
    /// Mark uncovered tokens as outside any entity (`O`, `ent_iob = 2`).
    #[default]
    Outside,
    /// Mark uncovered tokens as missing / unset (`""`, `ent_iob = 0`).
    Missing,
    /// Mark uncovered tokens as blocked (`ent_iob = 3`, `ent_type = 0`).
    Blocked,
    /// Preserve existing entity annotations on uncovered tokens.
    Unmodified,
}

/// Iterator over [`Token`] views inside a [`Doc`].
#[derive(Debug, Clone)]
pub struct DocIter<'a> {
    doc: &'a Doc,
    start: usize,
    end: usize,
}

impl<'a> Iterator for DocIter<'a> {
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

impl DoubleEndedIterator for DocIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.start < self.end {
            self.end -= 1;
            Some(Token::new(self.doc, self.end))
        } else {
            None
        }
    }
}

impl ExactSizeIterator for DocIter<'_> {}

/// Single-owner annotated document container (`Send + Sync`).
///
/// Corresponds to Python `spacy.tokens.Doc`.
///
/// Owns a shared [`Arc<Vocab>`], contiguous [`TokenData`] records, a lossless UTF-8
/// `text` buffer, document categories (`cats`), named [`SpanGroup`]s (`spans`), and
/// deterministic extension / user metadata (`user_data`).
///
/// # Differences from Upstream
///
/// - [`Token`] and [`Span`] are lightweight borrowed views rather than reference-counted
///   objects holding back-pointers to `Doc`.
/// - Token mutations go through `&mut Doc` or [`Doc::token_mut`].
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_core::{Doc, Pos, Vocab};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Arc::new(Vocab::new());
/// let mut doc = Doc::from_words(vocab, &["Rust", "runs"], Some(&[true, false]))?;
/// if let Some(mut tok) = doc.token_mut(0) {
///     tok.set_pos(Pos::Propn);
/// }
/// assert_eq!(doc.text(), "Rust runs");
/// assert_eq!(doc.get(0).map(|t| t.pos()), Some(Pos::Propn));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Doc {
    vocab: Arc<Vocab>,
    tokens: Vec<TokenData>,
    text: String,
    char_len: usize,
    has_unknown_spaces: bool,
    cats: BTreeMap<String, f64>,
    spans: BTreeMap<String, SpanGroup>,
    user_data: BTreeMap<UserDataKey, ExtValue>,
    tensor: Floats2d,
}

impl fmt::Display for Doc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl Doc {
    /// Register a custom extension attribute for `Doc` on `vocab`.
    pub fn set_extension(
        vocab: &Vocab,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        vocab.set_extension(ExtensionTarget::Doc, name, spec, force)
    }

    /// Return `true` if a `Doc` extension named `name` is registered on `vocab`.
    pub fn has_extension(vocab: &Vocab, name: &str) -> Result<bool> {
        vocab.has_extension(ExtensionTarget::Doc, name)
    }

    /// Remove a registered `Doc` extension from `vocab` (preserving existing `Doc::user_data`).
    pub fn remove_extension(vocab: &Vocab, name: &str) -> Result<ExtensionSpec> {
        vocab.remove_extension(ExtensionTarget::Doc, name)
    }

    /// Create a new empty `Doc` bound to `vocab`.
    #[must_use]
    pub fn new(vocab: Arc<Vocab>) -> Self {
        Self {
            vocab,
            tokens: Vec::new(),
            text: String::new(),
            char_len: 0,
            has_unknown_spaces: false,
            cats: BTreeMap::new(),
            spans: BTreeMap::new(),
            user_data: BTreeMap::new(),
            tensor: Floats2d::empty(),
        }
    }

    /// Construct a `Doc` from pre-tokenized `words` and optional trailing `spaces`.
    ///
    /// - Rejects mismatched `words`/`spaces` lengths with `SpacyError::Domain` (`E027`).
    /// - Rejects empty token strings (`""`) with `SpacyError::Domain` (`E031`).
    /// - When `spaces` is `None`, marks every token as followed by a single space and sets
    ///   `has_unknown_spaces = true`.
    /// - When `words` is non-empty, initializes `tokens[0].sent_start = 1` (`Some(true)`).
    pub fn from_words<S: AsRef<str>>(
        vocab: Arc<Vocab>,
        words: &[S],
        spaces: Option<&[bool]>,
    ) -> Result<Self> {
        if let Some(sp) = spaces
            && sp.len() != words.len()
        {
            return Err(SpacyError::domain(
                "E027",
                format!(
                    "Arguments 'words' (len {}) and 'spaces' (len {}) must have the same length.",
                    words.len(),
                    sp.len()
                ),
            ));
        }

        let mut total_bytes = 0usize;
        for (i, word) in words.iter().enumerate() {
            let s = word.as_ref();
            if s.is_empty() {
                return Err(SpacyError::domain(
                    "E031",
                    format!("Invalid token at index {i}: empty string '' is not allowed."),
                ));
            }
            let has_space = match spaces {
                Some(sp) => sp[i],
                None => true,
            };
            total_bytes += s.len() + usize::from(has_space);
        }

        let lexemes = vocab.get_lexeme_data_batch(words)?;

        let has_unknown_spaces = spaces.is_none();
        let mut text = String::with_capacity(total_bytes);
        let mut tokens = Vec::with_capacity(words.len());
        let mut char_cursor = 0usize;
        let mut byte_cursor = 0usize;

        for (i, (word, lex)) in words.iter().zip(lexemes).enumerate() {
            let s = word.as_ref();
            let spacy = match spaces {
                Some(sp) => sp[i],
                None => true,
            };
            let byte_len = s.len();
            let ws_byte_len = usize::from(spacy);

            text.push_str(s);
            if spacy {
                text.push(' ');
            }

            let mut td = TokenData::from_lexeme(
                lex,
                spacy,
                char_cursor,
                byte_cursor,
                byte_len,
                ws_byte_len,
                i,
            );
            if i == 0 {
                td.sent_start = SENT_START_TRUE;
            }
            tokens.push(td);

            char_cursor += lex.length as usize + usize::from(spacy);
            byte_cursor += byte_len + ws_byte_len;
        }

        Ok(Self {
            vocab,
            tokens,
            text,
            char_len: char_cursor,
            has_unknown_spaces,
            cats: BTreeMap::new(),
            spans: BTreeMap::new(),
            user_data: BTreeMap::new(),
            tensor: Floats2d::empty(),
        })
    }

    /// Return a reference to the backing shared [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return the lossless reconstructed document text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Return the lossless reconstructed document text (identical to [`Doc::text`]).
    #[must_use]
    pub fn text_with_ws(&self) -> &str {
        &self.text
    }

    /// Return the number of tokens in this document.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Return `true` if this document contains zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Return the total number of Unicode scalar values (`char`s) in `Doc::text`.
    #[must_use]
    pub const fn char_len(&self) -> usize {
        self.char_len
    }

    /// Return `true` if this document was constructed with unknown trailing spaces (`spaces = None`).
    #[must_use]
    pub const fn has_unknown_spaces(&self) -> bool {
        self.has_unknown_spaces
    }

    #[inline]
    pub(crate) fn tokens_slice(&self) -> &[TokenData] {
        &self.tokens
    }

    #[inline]
    pub(crate) fn tokens_slice_mut(&mut self) -> &mut [TokenData] {
        &mut self.tokens
    }

    pub(crate) fn replace_tokens_spans_and_tensor(
        &mut self,
        tokens: Vec<TokenData>,
        spans: BTreeMap<String, SpanGroup>,
        tensor: Floats2d,
    ) {
        self.tokens = tokens;
        self.spans = spans;
        self.tensor = tensor;
    }

    /// Borrow the contextual representation matrix (`Doc::tensor`, default empty `(0, 0)`).
    #[must_use]
    pub const fn tensor(&self) -> &Floats2d {
        &self.tensor
    }

    /// Replace `Doc::tensor`, rejecting non-empty tensors whose row count differs from `self.len()`.
    pub fn set_tensor(&mut self, tensor: Floats2d) -> Result<()> {
        if !tensor.is_empty() && tensor.nrows() != self.tokens.len() {
            return Err(SpacyError::Tensor(format!(
                "Doc tensor row count {} does not match document length {}",
                tensor.nrows(),
                self.tokens.len()
            )));
        }
        self.tensor = tensor;
        Ok(())
    }

    /// Horizontally append feature columns from `tensor` onto `Doc::tensor` (`hstack`).
    pub fn extend_tensor(&mut self, tensor: &Floats2d) -> Result<()> {
        if tensor.is_empty() {
            return Ok(());
        }
        if tensor.nrows() != self.tokens.len() {
            return Err(SpacyError::Tensor(format!(
                "extend_tensor row count {} does not match document length {}",
                tensor.nrows(),
                self.tokens.len()
            )));
        }
        if self.tensor.is_empty() {
            self.tensor = tensor.clone();
        } else {
            self.tensor = self.tensor.hstack(tensor)?;
        }
        Ok(())
    }

    pub(crate) fn span_char_bounds(&self, start: usize, end: usize) -> (usize, usize) {
        if start == end {
            let pos = if start < self.tokens.len() {
                self.tokens[start].idx
            } else {
                self.char_len
            };
            (pos, pos)
        } else {
            let start_char = self.tokens[start].idx;
            let last = &self.tokens[end - 1];
            let end_char = last.idx + last.lex.length as usize;
            (start_char, end_char)
        }
    }

    /// Return a read-only [`Token`] view at token index `i`, if in bounds.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<Token<'_>> {
        if i < self.tokens.len() {
            Some(Token::new(self, i))
        } else {
            None
        }
    }

    /// Return a single-token mutable view ([`TokenMut`]) at token index `i`, if in bounds.
    #[must_use]
    pub fn token_mut(&mut self, i: usize) -> Option<TokenMut<'_>> {
        if i < self.tokens.len() {
            Some(TokenMut::new(self, i))
        } else {
            None
        }
    }

    /// Iterate over every [`Token`] in this document.
    #[must_use]
    pub fn iter(&self) -> DocIter<'_> {
        DocIter {
            doc: self,
            start: 0,
            end: self.tokens.len(),
        }
    }

    /// Return a [`Span`] covering token range `[start, end)`.
    ///
    /// Returns [`SpacyError::Domain`] (`E035`) if `start > end` or `end > self.len()`.
    pub fn slice(&self, start: usize, end: usize) -> Result<Span<'_>> {
        if start > end || end > self.tokens.len() {
            return Err(SpacyError::domain(
                "E035",
                format!(
                    "Error creating span with start {start} and end {end} for Doc of length {}.",
                    self.tokens.len()
                ),
            ));
        }
        Ok(Span::new(self, start, end))
    }

    /// Find the token index whose `[idx, idx + len + spacy)` character span contains `char_idx`.
    fn token_by_char(&self, char_idx: usize) -> Option<usize> {
        if self.tokens.is_empty() || char_idx >= self.char_len {
            return None;
        }
        // Binary search for the rightmost token with `token.idx <= char_idx`.
        let pos = self.tokens.partition_point(|td| td.idx <= char_idx);
        if pos == 0 {
            return None;
        }
        let idx = pos - 1;
        let td = &self.tokens[idx];
        let end_with_ws = td.idx + td.lex.length as usize + usize::from(td.spacy);
        if char_idx < end_with_ws {
            Some(idx)
        } else {
            None
        }
    }

    /// Create a [`Span`] from Unicode character offsets `[start_char, end_char)` using `alignment_mode`.
    ///
    /// Returns `Ok(None)` when no token span aligns under the requested mode or the range is empty/invalid.
    pub fn char_span(
        &self,
        start_char: usize,
        end_char: usize,
        alignment_mode: AlignmentMode,
    ) -> Result<Option<Span<'_>>> {
        if start_char >= end_char || end_char > self.char_len || self.tokens.is_empty() {
            return Ok(None);
        }

        let Some(mut start) = self.token_by_char(start_char) else {
            return Ok(None);
        };
        if alignment_mode == AlignmentMode::Strict && start_char != self.tokens[start].idx {
            return Ok(None);
        }

        let Some(mut end) = self.token_by_char(end_char - 1) else {
            return Ok(None);
        };
        let end_tok_end = self.tokens[end].idx + self.tokens[end].lex.length as usize;
        if alignment_mode == AlignmentMode::Strict && end_char != end_tok_end {
            return Ok(None);
        }

        match alignment_mode {
            AlignmentMode::Strict => {}
            AlignmentMode::Contract => {
                if self.tokens[start].idx < start_char {
                    start += 1;
                }
                if end_char < end_tok_end {
                    if end == 0 {
                        return Ok(None);
                    }
                    end -= 1;
                }
                if end < start {
                    return Ok(None);
                }
            }
            AlignmentMode::Expand => {
                let start_tok_end = self.tokens[start].idx + self.tokens[start].lex.length as usize;
                if start_char == start_tok_end {
                    start += 1;
                }
                if start > end {
                    return Ok(None);
                }
            }
        }

        Ok(Some(Span::new(self, start, end + 1)))
    }

    /// Synchronize every token's embedded [`crate::structs::LexemeData`] snapshot with the
    /// current state of `self.vocab`.
    pub fn refresh_lexemes(&mut self) -> Result<()> {
        let mut refreshed = Vec::with_capacity(self.tokens.len());
        for td in &self.tokens {
            let latest = self.vocab.get_lexeme_data_id(td.lex.orth)?;
            refreshed.push(latest);
        }
        for (td, latest) in self.tokens.iter_mut().zip(refreshed) {
            td.lex = latest;
        }
        Ok(())
    }

    /// Check whether this document has any non-empty annotation for `attr`.
    ///
    /// Matches Python spaCy's rules:
    /// - Empty documents always return `true`.
    /// - `AttrId::Head` is mapped to `AttrId::Dep`.
    /// - `AttrId::SentStart` returns `true` for `len <= 1`, otherwise inspects indices `1..len`.
    #[must_use]
    pub fn has_annotation(&self, attr: AttrId) -> bool {
        if self.tokens.is_empty() {
            return true;
        }
        let effective = if attr == AttrId::Head {
            AttrId::Dep
        } else {
            attr
        };
        match effective {
            AttrId::SentStart => {
                if self.tokens.len() <= 1 {
                    true
                } else {
                    self.tokens[1..]
                        .iter()
                        .any(|td| td.sent_start != SENT_START_UNSET)
                }
            }
            AttrId::Tag => self.tokens.iter().any(|td| td.tag != 0),
            AttrId::Pos => self.tokens.iter().any(|td| td.pos != Pos::NoTag),
            AttrId::Morph => self.tokens.iter().any(|td| td.morph != 0),
            AttrId::Lemma => self.tokens.iter().any(|td| td.lemma != 0),
            AttrId::Dep => self.tokens.iter().any(|td| td.dep != 0),
            AttrId::EntIob => self.tokens.iter().any(|td| td.ent_iob != ENT_IOB_UNSET),
            AttrId::EntType => self.tokens.iter().any(|td| td.ent_type != 0),
            AttrId::EntId => self.tokens.iter().any(|td| td.ent_id != 0),
            AttrId::EntKbId => self.tokens.iter().any(|td| td.ent_kb_id != 0),
            AttrId::Norm => self.tokens.iter().any(|td| td.norm != 0),
            _ => false,
        }
    }

    /// Return `true` if any token has a fine-grained `TAG` annotation.
    #[must_use]
    pub fn is_tagged(&self) -> bool {
        self.has_annotation(AttrId::Tag)
    }

    /// Return `true` if any token has a dependency `DEP` annotation.
    #[must_use]
    pub fn is_parsed(&self) -> bool {
        self.has_annotation(AttrId::Dep)
    }

    /// Return `true` if sentence boundaries (`SENT_START`) are set on this document.
    #[must_use]
    pub fn is_sentenced(&self) -> bool {
        self.has_annotation(AttrId::SentStart)
    }

    /// Return `true` if named entity IOB annotations (`ENT_IOB`) are set on this document.
    #[must_use]
    pub fn is_nered(&self) -> bool {
        self.has_annotation(AttrId::EntIob)
    }

    /// Set the syntactic head of `token_i` to `head_i` and recompute dependency tree caches
    /// (`l_kids`, `r_kids`, `l_edge`, `r_edge`) while preserving existing `sent_start` markers.
    ///
    /// Returns [`SpacyError::Domain`] (`E026` / `E190`) if either index is out of bounds.
    pub fn set_head(&mut self, token_i: usize, head_i: usize) -> Result<()> {
        let len = self.tokens.len();
        if token_i >= len {
            return Err(SpacyError::domain(
                "E026",
                format!("Token index {token_i} out of bounds for Doc of length {len}."),
            ));
        }
        if head_i >= len {
            return Err(SpacyError::domain(
                "E190",
                format!("Head token index {head_i} out of bounds for Doc of length {len}."),
            ));
        }
        let rel = i32::try_from(head_i as isize - token_i as isize).map_err(|_| {
            SpacyError::domain(
                "E190",
                format!("Relative head offset from {token_i} to {head_i} exceeds i32 range."),
            )
        })?;
        self.tokens[token_i].head = rel;
        self.recompute_tree_caches();
        Ok(())
    }

    /// Recompute `l_kids`, `r_kids`, `l_edge`, and `r_edge` across all tokens, converging
    /// non-projective dependency trees in up to 10 passes without overwriting `sent_start`.
    pub(crate) fn recompute_tree_caches(&mut self) {
        let len = self.tokens.len();
        for (i, td) in self.tokens.iter_mut().enumerate() {
            td.l_kids = 0;
            td.r_kids = 0;
            td.l_edge = i as u32;
            td.r_edge = i as u32;
        }
        for i in 0..len {
            let head_raw = i as isize + self.tokens[i].head as isize;
            if head_raw < 0 || head_raw as usize >= len {
                continue;
            }
            let h = head_raw as usize;
            if i < h {
                self.tokens[h].l_kids += 1;
            } else if i > h {
                self.tokens[h].r_kids += 1;
            }
        }
        for _ in 0..MAX_EDGE_CONVERGENCE_ITERS {
            let mut changed = false;
            for i in 0..len {
                let head_raw = i as isize + self.tokens[i].head as isize;
                if head_raw < 0 || head_raw as usize >= len {
                    continue;
                }
                let h = head_raw as usize;
                let child_l = self.tokens[i].l_edge;
                let child_r = self.tokens[i].r_edge;
                if child_l < self.tokens[h].l_edge {
                    self.tokens[h].l_edge = child_l;
                    changed = true;
                }
                if child_r > self.tokens[h].r_edge {
                    self.tokens[h].r_edge = child_r;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Derive three-state `sent_start` markers from the current dependency tree heads.
    pub fn set_sent_starts_from_heads(&mut self) {
        self.recompute_tree_caches();
        let len = self.tokens.len();
        if len == 0 {
            return;
        }
        for td in &mut self.tokens {
            td.sent_start = SENT_START_FALSE;
        }
        let mut starts = vec![false; len];
        starts[0] = true;
        for i in 0..len {
            let mut cur = i;
            let mut steps = 0usize;
            while self.tokens[cur].head != 0 && steps < len {
                let next = cur as isize + self.tokens[cur].head as isize;
                if next < 0 || next as usize >= len {
                    break;
                }
                cur = next as usize;
                steps += 1;
            }
            let left_edge = (self.tokens[cur].l_edge as usize).min(len - 1);
            starts[left_edge] = true;
        }
        for (i, is_start) in starts.into_iter().enumerate() {
            if is_start {
                self.tokens[i].sent_start = SENT_START_TRUE;
            }
        }
    }

    /// Return all sentences in this document as [`Span`] views.
    ///
    /// Returns [`SpacyError::Domain`] (`E030`) if sentence boundaries have not been set.
    pub fn sents(&self) -> Result<Vec<Span<'_>>> {
        if !self.has_annotation(AttrId::SentStart) {
            return Err(SpacyError::domain(
                "E030",
                "Sentence boundaries unset. You can add the 'sentencizer' component or set token.sent_start explicitly.",
            ));
        }
        if self.tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut start = 0usize;
        for i in 1..self.tokens.len() {
            if self.tokens[i].sent_start == SENT_START_TRUE {
                out.push(Span::new(self, start, i));
                start = i;
            }
        }
        out.push(Span::new(self, start, self.tokens.len()));
        Ok(out)
    }

    pub(crate) fn sent_for_token(&self, token_i: usize) -> Result<Span<'_>> {
        if !self.has_annotation(AttrId::SentStart) {
            return Err(SpacyError::domain(
                "E030",
                "Sentence boundaries unset. You can add the 'sentencizer' component or set token.sent_start explicitly.",
            ));
        }
        let mut start = token_i;
        while start > 0 && self.tokens[start].sent_start != SENT_START_TRUE {
            start -= 1;
        }
        let mut end = token_i + 1;
        while end < self.tokens.len() && self.tokens[end].sent_start != SENT_START_TRUE {
            end += 1;
        }
        Ok(Span::new(self, start, end))
    }

    /// Return all named entities currently annotated on this document.
    #[must_use]
    pub fn ents(&self) -> Vec<Span<'_>> {
        let mut out = Vec::new();
        let mut start: Option<usize> = None;
        let mut label = 0;
        let mut kb_id = 0;
        let mut ent_id = 0;

        for (i, td) in self.tokens.iter().enumerate() {
            match td.ent_iob {
                ENT_IOB_INSIDE => {
                    if start.is_none() && td.ent_type != 0 {
                        start = Some(i);
                        label = td.ent_type;
                        kb_id = td.ent_kb_id;
                        ent_id = td.ent_id;
                    }
                }
                ENT_IOB_BEGIN if td.ent_type != 0 => {
                    if let Some(s) = start {
                        out.push(Span::with_metadata(self, s, i, label, kb_id, ent_id));
                    }
                    start = Some(i);
                    label = td.ent_type;
                    kb_id = td.ent_kb_id;
                    ent_id = td.ent_id;
                }
                _ => {
                    if let Some(s) = start.take() {
                        out.push(Span::with_metadata(self, s, i, label, kb_id, ent_id));
                    }
                    label = 0;
                    kb_id = 0;
                    ent_id = 0;
                }
            }
        }
        if let Some(s) = start {
            out.push(Span::with_metadata(
                self,
                s,
                self.tokens.len(),
                label,
                kb_id,
                ent_id,
            ));
        }
        out
    }

    /// Set named entity annotations atomically with strict validation.
    ///
    /// - Rejects empty or out-of-bounds spans with `E035`.
    /// - Rejects entity spans with `label == 0` with `E084`.
    /// - Rejects overlapping spans with `E1010`.
    pub fn set_ents(&mut self, entities: &[SpanRecord], default: SetEntsDefault) -> Result<()> {
        self.set_ents_full(entities, &[], &[], &[], default)
    }

    /// Set named entity annotations with explicit `blocked`, `missing`, and `outside` span lists.
    pub fn set_ents_full(
        &mut self,
        entities: &[SpanRecord],
        blocked: &[SpanRecord],
        missing: &[SpanRecord],
        outside: &[SpanRecord],
        default: SetEntsDefault,
    ) -> Result<()> {
        let len = self.tokens.len();
        let mut seen = vec![false; len];

        let mut validate_list = |list: &[SpanRecord], require_label: bool| -> Result<()> {
            for span in list {
                if span.start >= span.end || span.end > len {
                    return Err(SpacyError::domain(
                        "E035",
                        format!(
                            "Error creating entity span with start {} and end {} for Doc of length {len}.",
                            span.start, span.end
                        ),
                    ));
                }
                if require_label && span.label == 0 {
                    return Err(SpacyError::domain(
                        "E084",
                        format!(
                            "Entity span [{}, {}) must have a non-zero label.",
                            span.start, span.end
                        ),
                    ));
                }
                for (i, slot) in seen.iter_mut().enumerate().take(span.end).skip(span.start) {
                    if *slot {
                        return Err(SpacyError::domain(
                            "E1010",
                            format!(
                                "Unable to set entity information for token {i} which is included in more than one span."
                            ),
                        ));
                    }
                    *slot = true;
                }
            }
            Ok(())
        };

        validate_list(entities, true)?;
        validate_list(blocked, false)?;
        validate_list(missing, false)?;
        validate_list(outside, false)?;

        // Apply mutations only after every span passed validation.
        for span in entities {
            for i in span.start..span.end {
                let td = &mut self.tokens[i];
                td.ent_iob = if i == span.start {
                    ENT_IOB_BEGIN
                } else {
                    ENT_IOB_INSIDE
                };
                td.ent_type = span.label;
                td.ent_kb_id = span.kb_id;
                if span.id != 0 {
                    td.ent_id = span.id;
                }
            }
        }
        for span in blocked {
            for td in &mut self.tokens[span.start..span.end] {
                td.ent_iob = ENT_IOB_BEGIN;
                td.ent_type = 0;
                td.ent_kb_id = 0;
                td.ent_id = 0;
            }
        }
        for span in missing {
            for td in &mut self.tokens[span.start..span.end] {
                td.ent_iob = ENT_IOB_UNSET;
                td.ent_type = 0;
                td.ent_kb_id = 0;
                td.ent_id = 0;
            }
        }
        for span in outside {
            for td in &mut self.tokens[span.start..span.end] {
                td.ent_iob = ENT_IOB_OUTSIDE;
                td.ent_type = 0;
                td.ent_kb_id = 0;
                td.ent_id = 0;
            }
        }

        if default != SetEntsDefault::Unmodified {
            for (i, td) in self.tokens.iter_mut().enumerate() {
                if !seen[i] {
                    td.ent_type = 0;
                    td.ent_kb_id = 0;
                    td.ent_id = 0;
                    td.ent_iob = match default {
                        SetEntsDefault::Outside => ENT_IOB_OUTSIDE,
                        SetEntsDefault::Missing => ENT_IOB_UNSET,
                        SetEntsDefault::Blocked => ENT_IOB_BEGIN,
                        SetEntsDefault::Unmodified => td.ent_iob,
                    };
                }
            }
        }

        Ok(())
    }

    /// Return a shared reference to document-level category scores (`cats`).
    #[must_use]
    pub const fn cats(&self) -> &BTreeMap<String, f64> {
        &self.cats
    }

    /// Return a mutable reference to document-level category scores (`cats`).
    #[must_use]
    pub fn cats_mut(&mut self) -> &mut BTreeMap<String, f64> {
        &mut self.cats
    }

    /// Register a [`SpanGroup`] under `key`, validating all span bounds against `self.len()`.
    pub fn set_span_group(&mut self, key: impl Into<String>, group: SpanGroup) -> Result<()> {
        group.validate_bounds(self.tokens.len())?;
        self.spans.insert(key.into(), group);
        Ok(())
    }

    /// Look up a registered [`SpanGroup`] by `key`.
    #[must_use]
    pub fn span_group(&self, key: &str) -> Option<&SpanGroup> {
        self.spans.get(key)
    }

    /// Mutably borrow a registered [`SpanGroup`] by `key`.
    #[must_use]
    pub fn span_group_mut(&mut self, key: &str) -> Option<&mut SpanGroup> {
        self.spans.get_mut(key)
    }

    /// Materialize [`Span`] views for the [`SpanGroup`] registered under `key`.
    pub fn spans_for(&self, key: &str) -> Result<Option<Vec<Span<'_>>>> {
        match self.spans.get(key) {
            Some(group) => Ok(Some(group.iter_on(self)?)),
            None => Ok(None),
        }
    }

    /// Return a shared reference to all registered [`SpanGroup`]s.
    #[must_use]
    pub const fn spans(&self) -> &BTreeMap<String, SpanGroup> {
        &self.spans
    }

    /// Remove and return the [`SpanGroup`] registered under `key`.
    pub fn remove_span_group(&mut self, key: &str) -> Option<SpanGroup> {
        self.spans.remove(key)
    }

    /// Execute an atomic batch retokenization closure against this document.
    ///
    /// If the closure returns an error or batch validation fails, `self` remains unmodified.
    pub fn retokenize<F>(&mut self, f: F) -> Result<()>
    where
        F: FnOnce(&mut Retokenizer) -> Result<()>,
    {
        let mut rt = Retokenizer::new();
        f(&mut rt)?;
        rt.apply(self)
    }

    /// Return a shared reference to deterministic `user_data`.
    #[must_use]
    pub const fn user_data(&self) -> &BTreeMap<UserDataKey, ExtValue> {
        &self.user_data
    }

    /// Return a mutable reference to deterministic `user_data`.
    #[must_use]
    pub fn user_data_mut(&mut self) -> &mut BTreeMap<UserDataKey, ExtValue> {
        &mut self.user_data
    }

    /// Return a read-only custom extension view ([`Underscore`]) for this document.
    #[must_use]
    pub const fn ext(&self) -> Underscore<'_> {
        Underscore::for_doc(self)
    }

    /// Return a mutable custom extension view ([`UnderscoreMut`]) for this document.
    #[must_use]
    pub fn ext_mut(&mut self) -> UnderscoreMut<'_> {
        UnderscoreMut::for_doc(self)
    }

    /// Return a mutable custom extension view ([`UnderscoreMut`]) for the span `[start, end)`.
    ///
    /// Validates token index bounds (`start <= end && end <= self.len()`), returning `E035` on failure.
    pub fn span_ext_mut(&mut self, start: usize, end: usize) -> Result<UnderscoreMut<'_>> {
        if start > end || end > self.tokens.len() {
            return Err(SpacyError::domain(
                "E035",
                format!(
                    "Error creating span with start {start} and end {end} for Doc of length {}.",
                    self.tokens.len()
                ),
            ));
        }
        Ok(UnderscoreMut::for_span(self, start, end))
    }

    /// Export requested token attributes as a contiguous pure-Rust 2D [`AttrArray`].
    pub fn to_array(&self, attrs: &[AttrId]) -> Result<AttrArray> {
        doc_to_array(self, attrs)
    }

    /// Export a single token attribute column as a `Vec<u64>`.
    pub fn to_array_single(&self, attr: AttrId) -> Result<Vec<u64>> {
        doc_to_array_single(self, attr)
    }

    /// Load token attributes from a 2D [`AttrArray`] into this document with atomic validation.
    pub fn from_array(&mut self, attrs: &[AttrId], array: &AttrArray) -> Result<()> {
        doc_from_array(self, attrs, array)
    }

    /// Serialize this document into an `exclude`-filtered MessagePack byte bundle.
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        doc_to_bytes(self, exclude)
    }

    /// Deserialize an `exclude`-filtered MessagePack byte bundle into this empty document.
    ///
    /// Returns `E033` if `self` is non-empty and rejects malformed or row-mismatched tensor payloads.
    pub fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        doc_from_bytes(self, bytes, exclude)
    }

    /// Persist this document directly to a single file at `path`.
    pub fn to_disk(&self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        doc_to_disk(self, path, exclude)
    }

    /// Load this document directly from a single file at `path` into this empty document.
    pub fn from_disk(&mut self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        doc_from_disk(self, path, exclude)
    }

    /// Return whether this document has an associated word vector or contextual tensor.
    pub fn has_vector(&self) -> Result<bool> {
        if self.vocab.vectors_size()? > 0 {
            for tok in self.iter() {
                if tok.has_vector()? {
                    return Ok(true);
                }
            }
            Ok(false)
        } else {
            Ok(!self.tensor.is_empty())
        }
    }

    /// Return the L2 norm of this document's vector representation (`0.0` for empty/zero vectors).
    pub fn vector_norm(&self) -> Result<f32> {
        let vec = self.vector()?;
        Ok(l2_norm_f32(&vec))
    }

    /// Return this document's mean semantic vector (static vocab vectors take priority over `Doc::tensor`).
    pub fn vector(&self) -> Result<Vec<f32>> {
        let width = self.vocab.vectors_length()?;
        if self.tokens.is_empty() {
            return Ok(vec![0.0_f32; width]);
        }
        if self.vocab.vectors_size()? > 0 {
            let mut sum = vec![0.0_f64; width];
            for tok in self.iter() {
                let tv = tok.vector()?;
                for (dst, &src) in sum.iter_mut().zip(tv.iter()) {
                    *dst += f64::from(src);
                }
            }
            let denom = self.tokens.len() as f64;
            return Ok(sum.into_iter().map(|v| (v / denom) as f32).collect());
        }
        if !self.tensor.is_empty() {
            let t_width = self.tensor.ncols();
            let nrows = self.tensor.nrows();
            let mut sum = vec![0.0_f64; t_width];
            for r in 0..nrows {
                let row = self.tensor.row(r).ok_or_else(|| {
                    SpacyError::Internal(String::from("Doc tensor row index out of bounds"))
                })?;
                for (dst, &src) in sum.iter_mut().zip(row.iter()) {
                    *dst += f64::from(src);
                }
            }
            let denom = nrows as f64;
            return Ok(sum.into_iter().map(|v| (v / denom) as f32).collect());
        }
        Ok(vec![0.0_f32; width])
    }

    /// Compute semantic cosine similarity with `other` (`1.0` for identical token sequences, `0.0` on zero norm).
    pub fn similarity(&self, other: &Doc) -> Result<f64> {
        let (attr, n_keys_signed) = self.vocab.with_vectors(|v| (v.attr(), v.n_keys_signed()))?;
        if self.len() == other.len() {
            let mut identical = true;
            for i in 0..self.len() {
                let a = token_vector_attr(&self.tokens[i], attr);
                let b = token_vector_attr(&other.tokens[i], attr);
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
                "The model you're using has no word vectors loaded, so the result of the Doc.similarity method will be based on the tagger, parser and NER, which may not give useful similarity judgements.",
            );
        }
        let norm_a = self.vector_norm()?;
        let norm_b = other.vector_norm()?;
        if norm_a == 0.0 || norm_b == 0.0 {
            if !self.has_vector()? || !other.has_vector()? {
                emit_warning("W008", "Evaluating Doc.similarity based on empty vectors.");
            }
            return Ok(0.0);
        }
        let vec_a = self.vector()?;
        let vec_b = other.vector()?;
        cosine_from_vectors_and_norms(&vec_a, norm_a, &vec_b, norm_b)
    }
}

pub(crate) fn token_vector_attr(td: &TokenData, attr: AttrId) -> crate::typedefs::HashId {
    match attr {
        AttrId::Lower => td.lex.lower,
        AttrId::Norm => {
            if td.norm == 0 {
                td.lex.norm
            } else {
                td.norm
            }
        }
        AttrId::Shape => td.lex.shape,
        AttrId::Prefix => td.lex.prefix,
        AttrId::Suffix => td.lex.suffix,
        AttrId::Lang => td.lex.lang,
        AttrId::Lemma => td.lemma,
        _ => td.lex.orth,
    }
}

pub(crate) fn l2_norm_f32(v: &[f32]) -> f32 {
    let sum_sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if sum_sq == 0.0 {
        0.0
    } else {
        sum_sq.sqrt() as f32
    }
}

pub(crate) fn cosine_from_vectors_and_norms(
    a: &[f32],
    norm_a: f32,
    b: &[f32],
    norm_b: f32,
) -> Result<f64> {
    if a.len() != b.len() {
        return Err(SpacyError::Tensor(format!(
            "cannot compute cosine similarity for vectors of lengths {} and {}",
            a.len(),
            b.len()
        )));
    }
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&va, &vb)| f64::from(va) * f64::from(vb))
        .sum();
    Ok(dot / (f64::from(norm_a) * f64::from(norm_b)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::morphanalysis::MorphAnalysis;
    use crate::tokens::serialize::{AttrArray, DocBin};
    use crate::tokens::underscore::ExtensionRegistry;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn layer3_types_satisfy_send_and_sync() {
        assert_send_sync::<Doc>();
        assert_send_sync::<MorphAnalysis>();
        assert_send_sync::<SpanGroup>();
        assert_send_sync::<Retokenizer>();
        assert_send_sync::<DocBin>();
        assert_send_sync::<AttrArray>();
        assert_send_sync::<ExtValue>();
        assert_send_sync::<ExtensionRegistry>();
        assert_send_sync::<UserDataKey>();
    }

    #[test]
    fn doc_from_words_unicode_offsets_lossless_and_validation() {
        let vocab = Arc::new(Vocab::new());

        // Validation errors: E031 empty token, E027 spaces length mismatch.
        let err_empty = Doc::from_words(Arc::clone(&vocab), &["ok", ""], None).unwrap_err();
        assert_eq!(err_empty.code(), Some("E031"));
        let err_len = Doc::from_words(Arc::clone(&vocab), &["a", "b"], Some(&[true])).unwrap_err();
        assert_eq!(err_len.code(), Some("E027"));

        // Unknown spaces mode (`spaces = None`).
        let doc_unk = Doc::from_words(Arc::clone(&vocab), &["Hello", "world"], None).unwrap();
        assert!(doc_unk.has_unknown_spaces());
        assert_eq!(doc_unk.text(), "Hello world ");
        assert_eq!(doc_unk.get(0).unwrap().whitespace_(), " ");
        assert_eq!(doc_unk.get(1).unwrap().whitespace_(), " ");

        // Explicit spaces with multi-byte Korean + Emoji.
        let doc = Doc::from_words(
            Arc::clone(&vocab),
            &["안녕", "🦀", "spaCy", "!"],
            Some(&[true, false, false, false]),
        )
        .unwrap();
        assert!(!doc.has_unknown_spaces());
        assert_eq!(doc.text(), "안녕 🦀spaCy!");
        assert_eq!(doc.len(), 4);
        assert_eq!(doc.char_len(), "안녕 🦀spaCy!".chars().count());

        let t0 = doc.get(0).unwrap();
        let t1 = doc.get(1).unwrap();
        let t2 = doc.get(2).unwrap();
        let t3 = doc.get(3).unwrap();
        assert_eq!(
            (t0.idx(), t0.len(), t0.text(), t0.text_with_ws()),
            (0, 2, "안녕", "안녕 ")
        );
        assert_eq!(
            (t1.idx(), t1.len(), t1.text(), t1.text_with_ws()),
            (3, 1, "🦀", "🦀")
        );
        assert_eq!((t2.idx(), t2.len(), t2.text()), (4, 5, "spaCy"));
        assert_eq!((t3.idx(), t3.len(), t3.text()), (9, 1, "!"));

        assert_eq!(t0.is_sent_start(), Some(true));
        assert_eq!(t1.is_sent_start(), None);

        let sp = doc.slice(1, 3).unwrap();
        assert_eq!(sp.text(), "🦀spaCy");
        assert_eq!((sp.start_char(), sp.end_char()), (3, 9));
    }

    #[test]
    fn char_span_alignment_modes_strict_contract_expand() {
        let vocab = Arc::new(Vocab::new());
        // "안녕 🦀spaCy!"
        //  01 2 3 45678 9
        let doc = Doc::from_words(
            Arc::clone(&vocab),
            &["안녕", "🦀", "spaCy", "!"],
            Some(&[true, false, false, false]),
        )
        .unwrap();

        // Exact match in Strict
        let s = doc.char_span(3, 9, AlignmentMode::Strict).unwrap().unwrap();
        assert_eq!((s.start(), s.end(), s.text()), (1, 3, "🦀spaCy"));

        // Partial boundaries fail in Strict
        assert!(
            doc.char_span(1, 9, AlignmentMode::Strict)
                .unwrap()
                .is_none()
        );

        // Contract shrinks to completely contained tokens ("🦀", "spaCy")
        let c = doc
            .char_span(1, 9, AlignmentMode::Contract)
            .unwrap()
            .unwrap();
        assert_eq!((c.start(), c.end(), c.text()), (1, 3, "🦀spaCy"));

        // Contract returns None when no full token is inside
        assert!(
            doc.char_span(4, 7, AlignmentMode::Contract)
                .unwrap()
                .is_none()
        );

        // Expand includes partially overlapped tokens; trailing space of token 0 does not pull token 0 in
        let e1 = doc.char_span(2, 6, AlignmentMode::Expand).unwrap().unwrap();
        assert_eq!((e1.start(), e1.end(), e1.text()), (1, 3, "🦀spaCy"));

        let e2 = doc.char_span(1, 6, AlignmentMode::Expand).unwrap().unwrap();
        assert_eq!((e2.start(), e2.end(), e2.text()), (0, 3, "안녕 🦀spaCy"));
    }

    #[test]
    fn refresh_lexemes_updates_doc_snapshots() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(Arc::clone(&vocab), &["The", "cat"], None).unwrap();
        assert!(!doc.get(0).unwrap().is_stop());

        vocab.set_stop_words(["the"]).unwrap();
        let cat_id = vocab.strings().as_int("cat");
        vocab.set_lexeme_prob(cat_id, -5.5).unwrap();

        // Snapshot remains unchanged until explicit refresh_lexemes()
        assert!(!doc.get(0).unwrap().is_stop());
        doc.refresh_lexemes().unwrap();
        assert!(doc.get(0).unwrap().is_stop());
        assert!((doc.get(1).unwrap().prob() - (-5.5)).abs() < f32::EPSILON);
    }

    #[test]
    fn dependency_tree_caches_cycle_guard_and_span_root() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["The", "big", "dog", "barked", "."],
            Some(&[true, true, true, false, false]),
        )
        .unwrap();

        // Bounds validation E026 / E190
        assert_eq!(doc.set_head(5, 0).unwrap_err().code(), Some("E026"));
        assert_eq!(doc.set_head(0, 5).unwrap_err().code(), Some("E190"));

        // Build parse tree: The(0)->dog(2), big(1)->dog(2), dog(2)->barked(3), barked(3)->barked(3), .(4)->barked(3)
        doc.set_head(0, 2).unwrap();
        doc.set_head(1, 2).unwrap();
        doc.set_head(2, 3).unwrap();
        doc.set_head(3, 3).unwrap();
        doc.set_head(4, 3).unwrap();

        // set_head preserves existing sent_start state (unset on 1..len)
        assert!(!doc.has_annotation(AttrId::SentStart));

        let dog = doc.get(2).unwrap();
        let barked = doc.get(3).unwrap();
        assert_eq!(dog.n_lefts(), 2);
        assert_eq!(dog.n_rights(), 0);
        assert_eq!(dog.left_edge().i(), 0);
        assert_eq!(dog.right_edge().i(), 2);
        assert_eq!(barked.n_lefts(), 1);
        assert_eq!(barked.n_rights(), 1);
        assert_eq!(barked.left_edge().i(), 0);
        assert_eq!(barked.right_edge().i(), 4);
        assert!(barked.is_ancestor(doc.get(0).unwrap()));
        assert_eq!(
            doc.get(0)
                .unwrap()
                .ancestors()
                .iter()
                .map(|t| t.i())
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(dog.subtree().len(), 3);

        // Span::root on NP "The big dog" -> "dog" (index 2)
        assert_eq!(doc.slice(0, 3).unwrap().root().unwrap().i(), 2);
        // Span::root on full sentence -> "barked" (index 3)
        assert_eq!(doc.slice(0, 5).unwrap().root().unwrap().i(), 3);
        // Punctuation penalty: span [".", ...] or ["The", "."] chooses "The" over childless "."
        assert_eq!(doc.slice(0, 5).unwrap().root().unwrap().i(), 3);

        // Derive sentence starts explicitly from heads
        doc.set_sent_starts_from_heads();
        assert!(doc.is_sentenced());
        assert_eq!(doc.sents().unwrap().len(), 1);

        // Cycle protection: 0 -> 1 -> 0
        let mut cyc = Doc::from_words(Arc::clone(&vocab), &["a", "b", "c"], None).unwrap();
        cyc.set_head(0, 1).unwrap();
        cyc.set_head(1, 0).unwrap();
        assert_eq!(cyc.get(0).unwrap().ancestors().len(), 1);
        assert_eq!(
            cyc.slice(0, 1).unwrap().root().unwrap_err().code(),
            Some("E039")
        );
    }

    #[test]
    fn has_annotation_sents_and_e043_guard() {
        let vocab = Arc::new(Vocab::new());

        let empty = Doc::new(Arc::clone(&vocab));
        assert!(empty.has_annotation(AttrId::SentStart));
        assert!(empty.has_annotation(AttrId::Dep));
        assert!(empty.sents().unwrap().is_empty());

        let single = Doc::from_words(Arc::clone(&vocab), &["Hello"], None).unwrap();
        assert!(single.has_annotation(AttrId::SentStart));
        assert_eq!(single.sents().unwrap().len(), 1);

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Hello", ".", "World", "!"],
            Some(&[false, true, false, false]),
        )
        .unwrap();
        assert!(!doc.is_sentenced());
        assert_eq!(doc.sents().unwrap_err().code(), Some("E030"));

        doc.token_mut(1)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        doc.token_mut(2)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc.token_mut(3)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        assert!(doc.is_sentenced());

        let sents = doc.sents().unwrap();
        assert_eq!(sents.len(), 2);
        assert_eq!(sents[0].text(), "Hello.");
        assert_eq!(sents[1].text(), "World!");
        assert_eq!(doc.get(1).unwrap().is_sent_end(), Some(true));
        assert_eq!(doc.get(3).unwrap().is_sent_end(), Some(true));
        assert_eq!(doc.get(2).unwrap().sent().unwrap().text(), "World!");

        // Setting DEP locks sent_start behind E043, and Head maps to Dep in has_annotation.
        doc.token_mut(0).unwrap().set_dep_str("ROOT").unwrap();
        assert!(doc.has_annotation(AttrId::Head));
        assert!(doc.is_parsed());
        assert_eq!(
            doc.token_mut(1)
                .unwrap()
                .set_sent_start(Some(true))
                .unwrap_err()
                .code(),
            Some("E043")
        );
    }

    #[test]
    fn set_ents_validation_defaults_and_span_as_doc() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Apple", "is", "in", "New", "York"],
            Some(&[true, true, true, true, false]),
        )
        .unwrap();

        let org = vocab.strings().add("ORG").unwrap();
        let gpe = vocab.strings().add("GPE").unwrap();

        // Reject empty span (E035), unlabeled entity (E084), and overlap (E1010) atomically.
        assert_eq!(
            doc.set_ents(
                &[SpanRecord::with_label(1, 1, org)],
                SetEntsDefault::Outside
            )
            .unwrap_err()
            .code(),
            Some("E035")
        );
        assert_eq!(
            doc.set_ents(&[SpanRecord::new(0, 1)], SetEntsDefault::Outside)
                .unwrap_err()
                .code(),
            Some("E084")
        );
        assert_eq!(
            doc.set_ents(
                &[
                    SpanRecord::with_label(0, 2, org),
                    SpanRecord::with_label(1, 3, gpe),
                ],
                SetEntsDefault::Outside,
            )
            .unwrap_err()
            .code(),
            Some("E1010")
        );
        assert!(!doc.is_nered());

        // Valid entity assignment with Outside default
        doc.set_ents(
            &[
                SpanRecord::with_label(0, 1, org),
                SpanRecord::with_label(3, 5, gpe),
            ],
            SetEntsDefault::Outside,
        )
        .unwrap();
        assert!(doc.is_nered());
        let ents = doc.ents();
        assert_eq!(ents.len(), 2);
        assert_eq!(
            (ents[0].text(), ents[0].label_().unwrap().as_ref()),
            ("Apple", "ORG")
        );
        assert_eq!(
            (ents[1].text(), ents[1].label_().unwrap().as_ref()),
            ("New York", "GPE")
        );
        assert_eq!(doc.get(1).unwrap().ent_iob_(), "O");

        // Blocked & Unmodified defaults
        doc.set_ents(
            &[SpanRecord::with_label(0, 1, org)],
            SetEntsDefault::Blocked,
        )
        .unwrap();
        assert_eq!(doc.get(2).unwrap().ent_iob(), ENT_IOB_BEGIN);
        assert_eq!(doc.get(2).unwrap().ent_type(), 0);

        doc.set_ents(
            &[SpanRecord::with_label(3, 5, gpe)],
            SetEntsDefault::Unmodified,
        )
        .unwrap();
        assert_eq!(doc.ents().len(), 2);

        // Span::as_doc
        let sub = doc.slice(3, 5).unwrap().as_doc(true).unwrap();
        assert_eq!(sub.text(), "New York");
        assert_eq!(sub.ents().len(), 1);
        assert_eq!(sub.ents()[0].text(), "New York");
    }

    #[test]
    fn token_norm_fallback_vectors_tensor_and_similarity() {
        let vocab = Arc::new(Vocab::new());
        let mut doc =
            Doc::from_words(Arc::clone(&vocab), &["Colour", "cat"], Some(&[true, false])).unwrap();

        let tok = doc.get(0).unwrap();
        assert_eq!(tok.norm_().unwrap().as_ref(), "colour");
        assert!(!doc.has_vector().unwrap());
        assert_eq!(doc.vector_norm().unwrap(), 0.0);
        assert!(doc.vector().unwrap().is_empty());
        // Identical doc/token/span return 1.0 even without vectors.
        assert_eq!(doc.similarity(&doc).unwrap(), 1.0);
        assert_eq!(tok.similarity(tok).unwrap(), 1.0);
        let sp = doc.slice(0, 1).unwrap();
        assert_eq!(sp.similarity(sp).unwrap(), 1.0);

        // Contextual Doc::tensor fallback when vocab has no static vectors.
        assert!(matches!(
            doc.set_tensor(Floats2d::zeros(3, 2).unwrap()),
            Err(SpacyError::Tensor(_))
        ));
        doc.set_tensor(Floats2d::from_vec(2, 2, vec![3.0, 4.0, 0.0, 2.0]).unwrap())
            .unwrap();
        assert!(doc.has_vector().unwrap());
        assert_eq!(doc.get(0).unwrap().tensor(), Some(&[3.0, 4.0][..]));
        assert_eq!(doc.get(0).unwrap().vector().unwrap(), vec![3.0, 4.0]);
        assert!((doc.get(0).unwrap().vector_norm().unwrap() - 5.0).abs() < 1e-6);
        assert_eq!(doc.vector().unwrap(), vec![1.5, 3.0]);
        assert_eq!(doc.slice(0, 2).unwrap().tensor().unwrap().shape(), [2, 2]);

        doc.extend_tensor(&Floats2d::from_vec(2, 1, vec![1.0, -1.0]).unwrap())
            .unwrap();
        assert_eq!(doc.tensor().shape(), [2, 3]);

        // Static vocab vectors take priority over Doc::tensor.
        vocab.set_vector_str("Colour", &[1.0, 0.0]).unwrap();
        vocab.set_vector_str("cat", &[0.0, 1.0]).unwrap();
        assert_eq!(doc.get(0).unwrap().vector().unwrap(), vec![1.0, 0.0]);
        assert_eq!(doc.vector().unwrap(), vec![0.5, 0.5]);
        assert_eq!(
            doc.get(0).unwrap().similarity(doc.get(1).unwrap()).unwrap(),
            0.0
        );

        // Lexeme vector, E010, E073, similarity.
        let lex_colour = vocab.get_str("Colour").unwrap();
        let lex_cat = vocab.get_str("cat").unwrap();
        assert!(lex_colour.has_vector().unwrap());
        assert_eq!(lex_colour.vector().unwrap(), vec![1.0, 0.0]);
        assert_eq!(lex_colour.similarity(&lex_colour).unwrap(), 1.0);
        assert_eq!(lex_colour.similarity(&lex_cat).unwrap(), 0.0);
        assert_eq!(
            lex_colour.set_vector(&[1.0, 2.0, 3.0]).unwrap_err().code(),
            Some("E073")
        );

        let empty_vocab = Vocab::new();
        let lex_empty = empty_vocab.get_str("x").unwrap();
        assert_eq!(lex_empty.vector().unwrap_err().code(), Some("E010"));

        doc.token_mut(0).unwrap().set_norm_str("color").unwrap();
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "color");
    }
}
