//! Atomic batch retokenizer (`Retokenizer`) supporting `merge` and `split` without `Drop` commits.

use std::collections::BTreeMap;
use std::ops::Range;

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::array::Floats2d;

use crate::attrs::AttrId;
use crate::parts_of_speech::Pos;
use crate::structs::{
    ENT_IOB_BEGIN, ENT_IOB_INSIDE, ENT_IOB_OUTSIDE, ENT_IOB_UNSET, SENT_START_FALSE,
    SENT_START_UNSET, TokenData, ent_iob_from_str, sent_start_from_option, validate_ent_iob,
};
use crate::tokens::doc::Doc;
use crate::tokens::span_group::{SpanGroup, SpanRecord};
use crate::typedefs::HashId;

// DD:DQ-48 — Avoid implicit Drop commits; provide closure transaction Doc::retokenize and #[must_use] Retokenizer builder.
// DD:DQ-49 — Perform atomic pre-mutation validation, enforce lossless text invariant, and remap tree/ents/SpanGroup indices.
// DD:DQ-121 — Preserve Doc::tensor row-count consistency across merge (last row) and split (zero rows) and update vocab vectors on merge.

/// Strongly typed attribute override value accepted by [`Retokenizer::merge`] and [`Retokenizer::split`].
#[derive(Debug, Clone, PartialEq)]
pub enum TokenAttrValue {
    /// Pre-hashed spaCy symbol or string ID.
    Id(HashId),
    /// Raw string value to be interned into `Vocab::strings` (or parsed for POS/IOB).
    Text(String),
    /// Closed Universal Dependencies coarse part-of-speech tag.
    Pos(Pos),
    /// Universal Dependencies FEATS string (`"Number=Sing|Case=Nom"`) to intern via `Vocab::morphology`.
    Morph(String),
    /// Boolean attribute value (for example `SENT_START`).
    Bool(bool),
    /// Signed integer attribute value (for example `ENT_IOB` or `SENT_START`).
    Int(i64),
}

/// Syntactic head specification for a subtoken produced by [`Retokenizer::split`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitHead {
    /// Attach to the `k`-th subtoken within the same split operation (`0..orths.len()`).
    Subtoken(usize),
    /// Attach to an existing token index in the pre-retokenization `Doc`.
    Token(usize),
}

#[derive(Debug, Clone)]
struct MergeOp {
    range: Range<usize>,
    attrs: BTreeMap<AttrId, TokenAttrValue>,
}

#[derive(Debug, Clone)]
struct SplitOp {
    token_idx: usize,
    orths: Vec<String>,
    heads: Vec<SplitHead>,
    attrs: BTreeMap<AttrId, Vec<TokenAttrValue>>,
}

/// Batch retokenizer builder applying `merge` and `split` operations atomically to a [`Doc`].
///
/// Deliberately does not implement `Drop`: callers must explicitly invoke [`Retokenizer::apply`]
/// or use the closure transaction [`Doc::retokenize`].
#[must_use = "Retokenizer batches do nothing unless apply(doc) is called"]
#[derive(Debug, Default, Clone)]
pub struct Retokenizer {
    merges: Vec<MergeOp>,
    splits: Vec<SplitOp>,
}

impl Retokenizer {
    /// Create an empty `Retokenizer` batch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Schedule a span merge covering token indices `range` with optional attribute overrides.
    pub fn merge(
        &mut self,
        range: Range<usize>,
        attrs: BTreeMap<AttrId, TokenAttrValue>,
    ) -> &mut Self {
        self.merges.push(MergeOp { range, attrs });
        self
    }

    /// Schedule a token split of `token_idx` into `orths` with syntactic `heads` and per-subtoken `attrs`.
    pub fn split(
        &mut self,
        token_idx: usize,
        orths: Vec<String>,
        heads: Vec<SplitHead>,
        attrs: BTreeMap<AttrId, Vec<TokenAttrValue>>,
    ) -> &mut Self {
        self.splits.push(SplitOp {
            token_idx,
            orths,
            heads,
            attrs,
        });
        self
    }

    /// Validate and atomically apply all scheduled merges and splits to `doc`.
    ///
    /// If any validation rule fails (out of bounds, overlapping merges, merge/split collision,
    /// eliminated split head target, or text mismatch), `doc` is left completely unmodified.
    pub fn apply(self, doc: &mut Doc) -> Result<()> {
        if self.merges.is_empty() && self.splits.is_empty() {
            return Ok(());
        }

        let old_len = doc.len();
        let mut seen_merge = vec![false; old_len];
        let mut eliminated_by_merge = vec![false; old_len];
        let mut seen_split = vec![false; old_len];

        // 1. Validate all merges before mutating doc.
        let mut merge_by_start: BTreeMap<usize, &MergeOp> = BTreeMap::new();
        for merge in &self.merges {
            if merge.range.start == merge.range.end {
                return Err(SpacyError::domain("E199", "Can't merge an empty span."));
            }
            if merge.range.start > merge.range.end || merge.range.end > old_len {
                return Err(SpacyError::domain(
                    "E035",
                    format!(
                        "Error creating merge span with start {} and end {} for Doc of length {old_len}.",
                        merge.range.start, merge.range.end
                    ),
                ));
            }
            for i in merge.range.start..merge.range.end {
                if seen_merge[i] {
                    return Err(SpacyError::domain(
                        "E102",
                        format!(
                            "Can't merge or split overlapping tokens in retokenizer (conflict at token index {i})."
                        ),
                    ));
                }
                seen_merge[i] = true;
                if i > merge.range.start {
                    eliminated_by_merge[i] = true;
                }
            }
            // Validate root lookup (cycle detection) and attribute overrides upfront.
            let _root = doc.slice(merge.range.start, merge.range.end)?.root()?;
            validate_attr_map(&merge.attrs)?;
            merge_by_start.insert(merge.range.start, merge);
        }

        // 2. Validate all splits before mutating doc.
        let mut split_by_idx: BTreeMap<usize, &SplitOp> = BTreeMap::new();
        for split in &self.splits {
            if split.token_idx >= old_len {
                return Err(SpacyError::domain(
                    "E122",
                    format!(
                        "Cannot split token index {} in Doc of length {old_len}.",
                        split.token_idx
                    ),
                ));
            }
            if seen_split[split.token_idx] || seen_merge[split.token_idx] {
                return Err(SpacyError::domain(
                    "E102",
                    format!(
                        "Can't merge or split the same token index {} twice in a single retokenize batch.",
                        split.token_idx
                    ),
                ));
            }
            seen_split[split.token_idx] = true;

            if split.orths.is_empty() {
                return Err(SpacyError::domain("E117", "Split orths must not be empty."));
            }
            for orth in &split.orths {
                if orth.is_empty() {
                    return Err(SpacyError::domain(
                        "E031",
                        "Invalid token: empty string '' is not allowed in split orths.",
                    ));
                }
            }
            if split.heads.len() != split.orths.len() {
                return Err(SpacyError::domain(
                    "E115",
                    format!(
                        "Split heads length ({}) must match orths length ({}).",
                        split.heads.len(),
                        split.orths.len()
                    ),
                ));
            }

            let joined: String = split.orths.iter().map(String::as_str).collect();
            let orig_text = doc
                .get(split.token_idx)
                .map(|t| t.text())
                .ok_or_else(|| SpacyError::domain("E122", "Split token index out of bounds."))?;
            if joined != orig_text {
                return Err(SpacyError::domain(
                    "E117",
                    format!(
                        "The newly split tokens '{joined}' don't match the original token text '{orig_text}'."
                    ),
                ));
            }

            for head in &split.heads {
                match *head {
                    SplitHead::Subtoken(k) => {
                        if k >= split.orths.len() {
                            return Err(SpacyError::domain(
                                "E122",
                                format!(
                                    "Split subtoken head index {k} out of range for {} subtokens.",
                                    split.orths.len()
                                ),
                            ));
                        }
                    }
                    SplitHead::Token(t) => {
                        if t >= old_len {
                            return Err(SpacyError::domain(
                                "E123",
                                format!(
                                    "Split head token index {t} out of range for Doc of length {old_len}."
                                ),
                            ));
                        }
                        if eliminated_by_merge[t] {
                            return Err(SpacyError::domain(
                                "E123",
                                format!(
                                    "Split head references token index {t}, which is eliminated by a merge in the same batch."
                                ),
                            ));
                        }
                    }
                }
            }

            for (attr, values) in &split.attrs {
                if values.len() != split.orths.len() {
                    return Err(SpacyError::domain(
                        "E115",
                        format!(
                            "Split attribute '{}' list length ({}) must match orths length ({}).",
                            attr.as_str(),
                            values.len(),
                            split.orths.len()
                        ),
                    ));
                }
                for val in values {
                    validate_single_attr(*attr, val)?;
                }
            }

            split_by_idx.insert(split.token_idx, split);
        }

        // 3. Build new TokenData sequence, updated tensor rows, pending vocab vector updates,
        //    and old->new range map without mutating `doc`.
        let old_tokens = doc.tokens_slice();
        let old_tensor = doc.tensor();
        let has_tensor = !old_tensor.is_empty();
        let tensor_width = old_tensor.ncols();
        let mut new_tensor_rows: Vec<f32> = Vec::new();
        let mut pending_vocab_vectors: Vec<(String, Vec<f32>)> = Vec::new();
        let vocab_vec_len = doc.vocab().vectors_length()?;

        let mut new_tokens: Vec<TokenData> = Vec::with_capacity(old_len);
        let mut old_to_new: Vec<(usize, usize)> = vec![(0, 0); old_len];

        #[derive(Clone, Copy)]
        enum PendingHead {
            SelfRoot,
            OldToken(usize),
            NewToken(usize),
        }
        let mut pending_heads: Vec<PendingHead> = Vec::with_capacity(old_len);

        let mut i = 0usize;
        while i < old_len {
            if let Some(merge) = merge_by_start.get(&i) {
                let start = merge.range.start;
                let end = merge.range.end;
                let new_idx = new_tokens.len();
                for slot in old_to_new.iter_mut().take(end).skip(start) {
                    *slot = (new_idx, new_idx + 1);
                }

                let span = doc.slice(start, end)?;
                let root = span.root()?;
                let root_td = old_tokens[root.i()];
                let merged_text = span.text();
                if vocab_vec_len > 0 {
                    let existing_vec = doc.vocab().get_vector_str(merged_text)?;
                    if !existing_vec.iter().any(|&v| v != 0.0) {
                        let span_vec = span.vector()?;
                        if span_vec.len() == vocab_vec_len {
                            pending_vocab_vectors.push((merged_text.to_string(), span_vec));
                        }
                    }
                }
                let lex = doc.vocab().get_lexeme_data_str(merged_text)?;
                let last_td = old_tokens[end - 1];

                let mut td = TokenData::from_lexeme(
                    lex,
                    last_td.spacy,
                    old_tokens[start].idx,
                    old_tokens[start].byte_idx,
                    merged_text.len(),
                    last_td.ws_byte_len,
                    new_idx,
                );
                td.tag = root_td.tag;
                td.pos = root_td.pos;
                td.morph = root_td.morph;
                td.dep = root_td.dep;
                td.ent_type = root_td.ent_type;
                td.ent_id = root_td.ent_id;
                td.ent_kb_id = root_td.ent_kb_id;
                td.sent_start = old_tokens[start].sent_start;
                td.norm = 0;

                // Determine merged entity IOB tag matching spaCy's inheritance rules.
                td.ent_iob =
                    if root_td.ent_iob == ENT_IOB_INSIDE || root_td.ent_iob == ENT_IOB_BEGIN {
                        if start > 0
                            && old_tokens[start].ent_iob == ENT_IOB_INSIDE
                            && old_tokens[start - 1].ent_type == root_td.ent_type
                            && (old_tokens[start - 1].ent_iob == ENT_IOB_BEGIN
                                || old_tokens[start - 1].ent_iob == ENT_IOB_INSIDE)
                        {
                            ENT_IOB_INSIDE
                        } else {
                            ENT_IOB_BEGIN
                        }
                    } else {
                        root_td.ent_iob
                    };

                // Concatenate trimmed non-empty lemmas across the merged span.
                let mut lemma_parts: Vec<String> = Vec::new();
                for tok in span.iter() {
                    if tok.lemma() != 0 {
                        let l = tok.lemma_()?;
                        let trimmed = l.trim();
                        if !trimmed.is_empty() {
                            lemma_parts.push(trimmed.to_string());
                        }
                    }
                }
                if !lemma_parts.is_empty() {
                    td.lemma = doc.vocab().strings().add(&lemma_parts.join(" "))?;
                }

                // Apply explicit merge overrides.
                for (&attr, val) in &merge.attrs {
                    apply_single_attr(doc, &mut td, attr, val)?;
                }

                let root_head_abs = root.head_index();
                let pending = if root_head_abs >= start && root_head_abs < end {
                    PendingHead::SelfRoot
                } else {
                    PendingHead::OldToken(root_head_abs)
                };

                new_tokens.push(td);
                pending_heads.push(pending);
                if has_tensor {
                    let last_row = old_tensor.row(end - 1).ok_or_else(|| {
                        SpacyError::Internal(String::from("Doc tensor row out of bounds on merge"))
                    })?;
                    new_tensor_rows.extend_from_slice(last_row);
                }
                i = end;
            } else if let Some(split) = split_by_idx.get(&i) {
                let base = new_tokens.len();
                let count = split.orths.len();
                old_to_new[i] = (base, base + count);

                let orig = old_tokens[i];
                let mut cur_char = orig.idx;
                let mut cur_byte = orig.byte_idx;

                for (k, orth) in split.orths.iter().enumerate() {
                    let is_last = k + 1 == count;
                    let lex = doc.vocab().get_lexeme_data_str(orth)?;
                    let spacy = if is_last { orig.spacy } else { false };
                    let ws_byte_len = if is_last { orig.ws_byte_len } else { 0 };

                    let mut td = TokenData::from_lexeme(
                        lex,
                        spacy,
                        cur_char,
                        cur_byte,
                        orth.len(),
                        ws_byte_len,
                        base + k,
                    );
                    td.ent_type = orig.ent_type;
                    td.ent_id = orig.ent_id;
                    td.ent_kb_id = orig.ent_kb_id;
                    td.ent_iob = if orig.ent_iob == ENT_IOB_BEGIN && k > 0 {
                        ENT_IOB_INSIDE
                    } else {
                        orig.ent_iob
                    };
                    td.sent_start = if k == 0 {
                        orig.sent_start
                    } else if orig.sent_start != SENT_START_UNSET {
                        SENT_START_FALSE
                    } else {
                        SENT_START_UNSET
                    };

                    for (&attr, values) in &split.attrs {
                        apply_single_attr(doc, &mut td, attr, &values[k])?;
                    }

                    let pending = match split.heads[k] {
                        SplitHead::Subtoken(sub_k) => PendingHead::NewToken(base + sub_k),
                        SplitHead::Token(old_t) => PendingHead::OldToken(old_t),
                    };

                    cur_char += lex.length as usize;
                    cur_byte += orth.len();
                    new_tokens.push(td);
                    pending_heads.push(pending);
                }
                if has_tensor {
                    new_tensor_rows.extend(std::iter::repeat_n(
                        0.0_f32,
                        count.saturating_mul(tensor_width),
                    ));
                }
                i += 1;
            } else {
                let new_idx = new_tokens.len();
                old_to_new[i] = (new_idx, new_idx + 1);
                let mut td = old_tokens[i];
                td.l_edge = new_idx as u32;
                td.r_edge = new_idx as u32;
                td.l_kids = 0;
                td.r_kids = 0;

                let old_head_abs = doc.get(i).map(|t| t.head_index()).ok_or_else(|| {
                    SpacyError::Internal(String::from("token index out of bounds"))
                })?;
                let pending = if old_head_abs == i {
                    PendingHead::SelfRoot
                } else {
                    PendingHead::OldToken(old_head_abs)
                };

                new_tokens.push(td);
                pending_heads.push(pending);
                if has_tensor {
                    let row = old_tensor.row(i).ok_or_else(|| {
                        SpacyError::Internal(String::from("Doc tensor row out of bounds"))
                    })?;
                    new_tensor_rows.extend_from_slice(row);
                }
                i += 1;
            }
        }

        // 4. Resolve syntactic heads onto the new token indices.
        for (new_i, pending) in pending_heads.iter().enumerate() {
            let target_i = match *pending {
                PendingHead::SelfRoot => new_i,
                PendingHead::NewToken(t) => t,
                PendingHead::OldToken(old_t) => old_to_new[old_t].0,
            };
            new_tokens[new_i].head = (target_i as isize - new_i as isize) as i32;
        }

        // 5. Make IOB sequence consistent across edited boundaries.
        make_iob_consistent(&mut new_tokens);

        // 6. Verify lossless text invariant before committing.
        let mut reconstructed = String::with_capacity(doc.text().len());
        for td in &new_tokens {
            let slice = doc
                .text()
                .get(td.byte_idx..td.byte_idx + td.byte_len + td.ws_byte_len)
                .ok_or_else(|| {
                    SpacyError::Internal(String::from(
                        "retokenizer produced invalid UTF-8 byte offsets",
                    ))
                })?;
            reconstructed.push_str(slice);
        }
        if reconstructed != doc.text() {
            return Err(SpacyError::Internal(String::from(
                "retokenizer violated lossless Doc::text invariant",
            )));
        }

        // 7. Remap all SpanGroups deterministically onto the new token indices.
        let new_len = new_tokens.len();
        let mut new_spans: BTreeMap<String, SpanGroup> = BTreeMap::new();
        for (group_key, group) in doc.spans() {
            let mut remapped_records = Vec::with_capacity(group.len());
            for rec in group.records() {
                let (new_start, new_end) = if rec.start < rec.end {
                    (old_to_new[rec.start].0, old_to_new[rec.end - 1].1)
                } else if rec.start < old_len {
                    let pos = old_to_new[rec.start].0;
                    (pos, pos)
                } else {
                    (new_len, new_len)
                };
                remapped_records.push(SpanRecord {
                    start: new_start,
                    end: new_end,
                    label: rec.label,
                    kb_id: rec.kb_id,
                    id: rec.id,
                });
            }
            let mut remapped_group = SpanGroup::with_spans(group.name(), remapped_records);
            *remapped_group.attrs_mut() = group.attrs().clone();
            new_spans.insert(group_key.clone(), remapped_group);
        }

        let new_tensor = if has_tensor {
            Floats2d::from_vec(new_len, tensor_width, new_tensor_rows)?
        } else {
            Floats2d::empty()
        };

        // 8. Commit atomically (vocab vector updates use independent lock per DQ-39) and recompute caches.
        for (merged_orth, vec) in pending_vocab_vectors {
            doc.vocab().set_vector_str(&merged_orth, &vec)?;
        }
        doc.replace_tokens_spans_and_tensor(new_tokens, new_spans, new_tensor);
        doc.recompute_tree_caches();
        Ok(())
    }
}

fn make_iob_consistent(tokens: &mut [TokenData]) {
    for i in 0..tokens.len() {
        if tokens[i].ent_iob == ENT_IOB_INSIDE {
            let prev_matches = if i == 0 {
                false
            } else {
                let prev = &tokens[i - 1];
                (prev.ent_iob == ENT_IOB_BEGIN || prev.ent_iob == ENT_IOB_INSIDE)
                    && prev.ent_type == tokens[i].ent_type
            };
            if !prev_matches {
                tokens[i].ent_iob = ENT_IOB_BEGIN;
            }
        }
        if tokens[i].ent_iob == ENT_IOB_OUTSIDE || tokens[i].ent_iob == ENT_IOB_UNSET {
            tokens[i].ent_type = 0;
        }
    }
}

fn validate_attr_map(attrs: &BTreeMap<AttrId, TokenAttrValue>) -> Result<()> {
    for (&attr, val) in attrs {
        validate_single_attr(attr, val)?;
    }
    Ok(())
}

fn validate_single_attr(attr: AttrId, val: &TokenAttrValue) -> Result<()> {
    match attr {
        AttrId::Pos => match val {
            TokenAttrValue::Pos(_) => Ok(()),
            TokenAttrValue::Text(s) => Pos::from_name(s).map(|_| ()).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown universal POS tag '{s}'"))
            }),
            TokenAttrValue::Id(id) => Pos::from_u64(*id).map(|_| ()).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown universal POS id '{id}'"))
            }),
            _ => Err(SpacyError::InvalidInput(String::from(
                "POS attribute requires Pos, Text, or Id value",
            ))),
        },
        AttrId::Tag
        | AttrId::Dep
        | AttrId::Lemma
        | AttrId::Norm
        | AttrId::EntType
        | AttrId::EntId
        | AttrId::EntKbId => match val {
            TokenAttrValue::Id(_) | TokenAttrValue::Text(_) => Ok(()),
            _ => Err(SpacyError::InvalidInput(format!(
                "attribute '{}' requires Id or Text value",
                attr.as_str()
            ))),
        },
        AttrId::Morph => match val {
            TokenAttrValue::Morph(_) | TokenAttrValue::Text(_) | TokenAttrValue::Id(_) => Ok(()),
            _ => Err(SpacyError::InvalidInput(String::from(
                "MORPH attribute requires Morph, Text, or Id value",
            ))),
        },
        AttrId::EntIob => match val {
            TokenAttrValue::Text(s) => ent_iob_from_str(s).map(|_| ()),
            TokenAttrValue::Int(v) => u8::try_from(*v)
                .map_err(|_| SpacyError::domain("E982", format!("Invalid entity IOB value '{v}'.")))
                .and_then(validate_ent_iob)
                .map(|_| ()),
            TokenAttrValue::Id(v) => u8::try_from(*v)
                .map_err(|_| SpacyError::domain("E982", format!("Invalid entity IOB value '{v}'.")))
                .and_then(validate_ent_iob)
                .map(|_| ()),
            _ => Err(SpacyError::InvalidInput(String::from(
                "ENT_IOB attribute requires Text, Int, or Id value",
            ))),
        },
        AttrId::SentStart => match val {
            TokenAttrValue::Bool(_) | TokenAttrValue::Int(_) => Ok(()),
            _ => Err(SpacyError::InvalidInput(String::from(
                "SENT_START attribute requires Bool or Int value",
            ))),
        },
        _ => Err(SpacyError::InvalidInput(format!(
            "unsupported retokenizer override attribute '{}'",
            attr.as_str()
        ))),
    }
}

fn resolve_hash_attr(doc: &Doc, val: &TokenAttrValue) -> Result<HashId> {
    match val {
        TokenAttrValue::Id(id) => Ok(*id),
        TokenAttrValue::Text(s) => doc.vocab().strings().add(s),
        _ => Err(SpacyError::InvalidInput(String::from(
            "expected Id or Text attribute value",
        ))),
    }
}

fn apply_single_attr(
    doc: &Doc,
    td: &mut TokenData,
    attr: AttrId,
    val: &TokenAttrValue,
) -> Result<()> {
    match attr {
        AttrId::Pos => {
            td.pos = match val {
                TokenAttrValue::Pos(p) => *p,
                TokenAttrValue::Text(s) => Pos::from_name(s).ok_or_else(|| {
                    SpacyError::InvalidInput(format!("unknown universal POS tag '{s}'"))
                })?,
                TokenAttrValue::Id(id) => Pos::from_u64(*id).ok_or_else(|| {
                    SpacyError::InvalidInput(format!("unknown universal POS id '{id}'"))
                })?,
                _ => {
                    return Err(SpacyError::InvalidInput(String::from(
                        "invalid POS override value",
                    )));
                }
            };
        }
        AttrId::Tag => td.tag = resolve_hash_attr(doc, val)?,
        AttrId::Dep => td.dep = resolve_hash_attr(doc, val)?,
        AttrId::Lemma => td.lemma = resolve_hash_attr(doc, val)?,
        AttrId::Norm => td.norm = resolve_hash_attr(doc, val)?,
        AttrId::EntType => td.ent_type = resolve_hash_attr(doc, val)?,
        AttrId::EntId => td.ent_id = resolve_hash_attr(doc, val)?,
        AttrId::EntKbId => td.ent_kb_id = resolve_hash_attr(doc, val)?,
        AttrId::Morph => {
            td.morph = match val {
                TokenAttrValue::Morph(s) | TokenAttrValue::Text(s) => {
                    doc.vocab().morphology().add(s)?
                }
                TokenAttrValue::Id(id) => *id,
                _ => {
                    return Err(SpacyError::InvalidInput(String::from(
                        "invalid MORPH override value",
                    )));
                }
            };
        }
        AttrId::EntIob => {
            td.ent_iob = match val {
                TokenAttrValue::Text(s) => ent_iob_from_str(s)?,
                TokenAttrValue::Int(v) => {
                    let b = u8::try_from(*v).map_err(|_| {
                        SpacyError::domain("E982", format!("Invalid entity IOB value '{v}'."))
                    })?;
                    validate_ent_iob(b)?
                }
                TokenAttrValue::Id(v) => {
                    let b = u8::try_from(*v).map_err(|_| {
                        SpacyError::domain("E982", format!("Invalid entity IOB value '{v}'."))
                    })?;
                    validate_ent_iob(b)?
                }
                _ => {
                    return Err(SpacyError::InvalidInput(String::from(
                        "invalid ENT_IOB override value",
                    )));
                }
            };
        }
        AttrId::SentStart => {
            td.sent_start = match val {
                TokenAttrValue::Bool(b) => sent_start_from_option(Some(*b)),
                TokenAttrValue::Int(v) => {
                    if *v > 0 {
                        sent_start_from_option(Some(true))
                    } else if *v < 0 {
                        sent_start_from_option(Some(false))
                    } else {
                        sent_start_from_option(None)
                    }
                }
                _ => {
                    return Err(SpacyError::InvalidInput(String::from(
                        "invalid SENT_START override value",
                    )));
                }
            };
        }
        _ => {
            return Err(SpacyError::InvalidInput(format!(
                "unsupported retokenizer override attribute '{}'",
                attr.as_str()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::tokens::doc::SetEntsDefault;
    use crate::vocab::Vocab;

    #[test]
    fn retokenizer_merge_split_remapping_and_lossless_text() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["I", "live", "in", "New", "York", "don't", "."],
            Some(&[true, true, true, true, true, false, false]),
        )
        .unwrap();
        let original_text = doc.text().to_string();

        // Set lemmas, POS, heads, entities, and SpanGroup before retokenization.
        doc.token_mut(1).unwrap().set_pos(Pos::Verb);
        doc.token_mut(3).unwrap().set_lemma_str("new").unwrap();
        doc.token_mut(4).unwrap().set_lemma_str("york").unwrap();
        doc.token_mut(4).unwrap().set_pos(Pos::Propn);
        doc.set_head(0, 1).unwrap();
        doc.set_head(2, 1).unwrap();
        doc.set_head(3, 4).unwrap();
        doc.set_head(4, 2).unwrap();
        doc.set_head(5, 1).unwrap();
        doc.set_head(6, 1).unwrap();

        let gpe = vocab.strings().add("GPE").unwrap();
        doc.set_ents(
            &[SpanRecord::with_label(3, 5, gpe)],
            SetEntsDefault::Outside,
        )
        .unwrap();
        doc.set_span_group(
            "places",
            SpanGroup::with_spans(
                "places",
                vec![
                    SpanRecord::with_label(3, 5, gpe),
                    SpanRecord::new(5, 6),
                    SpanRecord::new(7, 7),
                ],
            ),
        )
        .unwrap();

        // Merge "New York" [3..5) and split "don't" (5) -> ["do", "n't"] in one atomic transaction.
        doc.retokenize(|rt| {
            let mut split_attrs = BTreeMap::new();
            split_attrs.insert(
                AttrId::Pos,
                vec![
                    TokenAttrValue::Pos(Pos::Aux),
                    TokenAttrValue::Pos(Pos::Part),
                ],
            );
            rt.merge(3..5, BTreeMap::new());
            rt.split(
                5,
                vec![String::from("do"), String::from("n't")],
                vec![SplitHead::Token(1), SplitHead::Subtoken(0)],
                split_attrs,
            );
            Ok(())
        })
        .unwrap();

        // Lossless text invariant!
        assert_eq!(doc.text(), original_text);
        let texts: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(texts, vec!["I", "live", "in", "New York", "do", "n't", "."]);

        // Merged token inherited root ("York") POS & concatenated lemma.
        let ny = doc.get(3).unwrap();
        assert_eq!(ny.pos(), Pos::Propn);
        assert_eq!(ny.lemma_().unwrap().as_ref(), "new york");
        assert_eq!(ny.head().i(), 2);

        // Split subtokens got POS and heads properly remapped.
        assert_eq!(doc.get(4).unwrap().pos(), Pos::Aux);
        assert_eq!(doc.get(4).unwrap().head().i(), 1);
        assert_eq!(doc.get(5).unwrap().pos(), Pos::Part);
        assert_eq!(doc.get(5).unwrap().head().i(), 4);

        // Entities & SpanGroups remapped cleanly.
        assert_eq!(doc.ents().len(), 1);
        assert_eq!(doc.ents()[0].text(), "New York");
        let sg = doc.span_group("places").unwrap();
        assert_eq!(sg.records()[0].start, 3);
        assert_eq!(sg.records()[0].end, 4);
        assert_eq!(sg.records()[1].start, 4);
        assert_eq!(sg.records()[1].end, 6);
        assert_eq!(sg.records()[2].start, 7);
        assert_eq!(sg.records()[2].end, 7);
    }

    #[test]
    fn retokenizer_atomic_validation_rejects_errors_without_mutation() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["New", "York", "City"],
            Some(&[true, true, false]),
        )
        .unwrap();

        // Empty merge -> E199
        let mut rt = Retokenizer::new();
        rt.merge(1..1, BTreeMap::new());
        assert_eq!(rt.apply(&mut doc).unwrap_err().code(), Some("E199"));
        assert_eq!(doc.len(), 3);

        // Overlapping merges -> E102
        let mut rt = Retokenizer::new();
        rt.merge(0..2, BTreeMap::new());
        rt.merge(1..3, BTreeMap::new());
        assert_eq!(rt.apply(&mut doc).unwrap_err().code(), Some("E102"));
        assert_eq!(doc.len(), 3);

        // Merge + split same token -> E102
        let mut rt = Retokenizer::new();
        rt.merge(0..2, BTreeMap::new());
        rt.split(
            1,
            vec![String::from("Yo"), String::from("rk")],
            vec![SplitHead::Subtoken(0), SplitHead::Subtoken(0)],
            BTreeMap::new(),
        );
        assert_eq!(rt.apply(&mut doc).unwrap_err().code(), Some("E102"));
        assert_eq!(doc.len(), 3);

        // Split head targeting merge-eliminated token (index 1 eliminated by 0..2) -> E123
        let mut rt = Retokenizer::new();
        rt.merge(0..2, BTreeMap::new());
        rt.split(
            2,
            vec![String::from("Ci"), String::from("ty")],
            vec![SplitHead::Token(1), SplitHead::Subtoken(0)],
            BTreeMap::new(),
        );
        assert_eq!(rt.apply(&mut doc).unwrap_err().code(), Some("E123"));
        assert_eq!(doc.len(), 3);

        // Split text mismatch -> E117
        let mut rt = Retokenizer::new();
        rt.split(
            2,
            vec![String::from("Ci"), String::from("tie")],
            vec![SplitHead::Subtoken(0), SplitHead::Subtoken(0)],
            BTreeMap::new(),
        );
        assert_eq!(rt.apply(&mut doc).unwrap_err().code(), Some("E117"));
        assert_eq!(doc.len(), 3);

        // Split heads length mismatch -> E115
        let mut rt = Retokenizer::new();
        rt.split(
            2,
            vec![String::from("Ci"), String::from("ty")],
            vec![SplitHead::Subtoken(0)],
            BTreeMap::new(),
        );
        assert_eq!(rt.apply(&mut doc).unwrap_err().code(), Some("E115"));
        assert_eq!(doc.len(), 3);
    }

    #[test]
    fn retokenizer_maintains_doc_tensor_and_updates_vocab_vector_on_merge() {
        let vocab = Arc::new(Vocab::new());
        vocab.set_vector_str("New", &[1.0, 0.0]).unwrap();
        vocab.set_vector_str("York", &[0.0, 3.0]).unwrap();

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["New", "York", "don't", "!"],
            Some(&[true, true, false, false]),
        )
        .unwrap();
        // Set 4x2 tensor: rows [0]=(1,1), [1]=(2,2), [2]=(3,3), [3]=(4,4).
        doc.set_tensor(
            Floats2d::from_vec(4, 2, vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]).unwrap(),
        )
        .unwrap();

        doc.retokenize(|rt| {
            rt.merge(0..2, BTreeMap::new());
            rt.split(
                2,
                vec![String::from("do"), String::from("n't")],
                vec![SplitHead::Subtoken(0), SplitHead::Subtoken(0)],
                BTreeMap::new(),
            );
            Ok(())
        })
        .unwrap();

        // New tokens: ["New York", "do", "n't", "!"] -> 4 tokens, tensor must be (4, 2).
        assert_eq!(doc.len(), 4);
        assert_eq!(doc.tensor().shape(), [4, 2]);
        // Merged span [0..2) retains last row (row 1 = [2.0, 2.0]).
        assert_eq!(doc.tensor().row(0), Some(&[2.0, 2.0][..]));
        // Split token [2] replaced with 2 zero rows.
        assert_eq!(doc.tensor().row(1), Some(&[0.0, 0.0][..]));
        assert_eq!(doc.tensor().row(2), Some(&[0.0, 0.0][..]));
        // Untouched trailing token keeps row 3 = [4.0, 4.0].
        assert_eq!(doc.tensor().row(3), Some(&[4.0, 4.0][..]));

        // Merged phrase "New York" receives mean span vector ([0.5, 1.5]) in Vocab.
        assert_eq!(vocab.get_vector_str("New York").unwrap(), vec![0.5, 1.5]);
    }
}
