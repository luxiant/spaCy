//! Owned, lock-free transition-parser state container (`StateClass`) (`DQ-142`).
//!
//! Unlike Cython's `StateC`, which stores raw pointers into `Doc.c`, this Rust
//! implementation owns flat working arrays allocated via `Vec::with_capacity` and
//! shares immutable token snapshots through `Arc<[_]>`, making `StateClass`
//! `Clone + Send + Sync` under `#![deny(unsafe_code)]`.

use std::sync::Arc;

use spacy_core::structs::{ENT_IOB_UNSET, SENT_START_FALSE, SENT_START_TRUE, SENT_START_UNSET};
use spacy_core::tokens::doc::Doc;
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};

// DD:DQ-142 — Own flat per-token parser working arrays without raw pointers or Doc lifetimes.

/// Read-only snapshot of token-level annotations consulted during transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSnapshot {
    /// Three-state sentence start marker (`1` = true, `-1` = false, `0` = unset).
    pub sent_start: i8,
    /// Entity IOB code (`0` = none, `1` = I, `2` = O, `3` = B).
    pub ent_iob: u8,
    /// Preset entity type hash ID (`0` if unset).
    pub ent_type: HashId,
    /// Preset entity KB ID hash (`0` if unset).
    pub ent_kb_id: HashId,
    /// Whether the token is whitespace (`IS_SPACE`).
    pub is_space: bool,
}

impl Default for TokenSnapshot {
    fn default() -> Self {
        Self {
            sent_start: SENT_START_UNSET,
            ent_iob: ENT_IOB_UNSET,
            ent_type: 0,
            ent_kb_id: 0,
            is_space: false,
        }
    }
}

/// Directed labeled dependency arc recorded inside [`StateClass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArcRecord {
    /// Head token index.
    pub head: usize,
    /// Dependent (child) token index.
    pub child: usize,
    /// Interned dependency relation label hash ID.
    pub label: HashId,
}

/// Entity span recorded inside [`StateClass`] during BILUO transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateSpan {
    /// Inclusive start token index.
    pub start: usize,
    /// Exclusive end token index (`None` while the entity is still open).
    pub end: Option<usize>,
    /// Entity label hash ID (`0` for blocked `"U-"` token).
    pub label: HashId,
}

/// Negative / forbidden entity span copied from `doc.span_group(incorrect_spans_key)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForbiddenSpan {
    /// Inclusive start token index.
    pub start: usize,
    /// Exclusive end token index.
    pub end: usize,
    /// Forbidden entity label hash ID.
    pub label: HashId,
}

#[derive(Debug, Clone, Copy)]
struct ArcEntry {
    head: usize,
    child: usize,
    label: HashId,
    deleted: bool,
    prev: i32,
}

static EMPTY_SNAPSHOT: TokenSnapshot = TokenSnapshot {
    sent_start: SENT_START_UNSET,
    ent_iob: ENT_IOB_UNSET,
    ent_type: 0,
    ent_kb_id: 0,
    is_space: false,
};

/// Owned transition-based parser/NER state (`DQ-142`).
#[derive(Debug, Clone)]
pub struct StateClass {
    length: usize,
    offset: usize,
    b_i: usize,
    tokens: Arc<[TokenSnapshot]>,
    forbidden_spans: Arc<[ForbiddenSpan]>,
    heads: Vec<i32>,
    stack: Vec<usize>,
    rebuffer: Vec<usize>,
    ents: Vec<StateSpan>,
    arcs: Vec<ArcEntry>,
    left_tail: Vec<i32>,
    right_tail: Vec<i32>,
    unshiftable: Vec<bool>,
    sent_starts: Vec<bool>,
}

impl StateClass {
    /// Create a fresh initial state by copying read-only token annotations from `doc` (`DQ-142`).
    #[must_use]
    pub fn from_doc(doc: &Doc) -> Self {
        Self::from_doc_with_options(doc, 0, None)
    }

    /// Create a fresh initial state at batch token `offset`, optionally copying forbidden spans
    /// from `doc.span_group(incorrect_spans_key)`.
    #[must_use]
    pub fn from_doc_with_options(
        doc: &Doc,
        offset: usize,
        incorrect_spans_key: Option<&str>,
    ) -> Self {
        let length = doc.len();
        let mut snaps = Vec::with_capacity(length);
        for tok in doc.iter() {
            let sent_start = match tok.is_sent_start() {
                Some(true) => SENT_START_TRUE,
                Some(false) => SENT_START_FALSE,
                None => SENT_START_UNSET,
            };
            snaps.push(TokenSnapshot {
                sent_start,
                ent_iob: tok.ent_iob(),
                ent_type: tok.ent_type(),
                ent_kb_id: tok.ent_kb_id(),
                is_space: tok.is_space(),
            });
        }

        let forbidden: Vec<ForbiddenSpan> = match incorrect_spans_key {
            Some(key) => match doc.span_group(key) {
                Some(group) => group
                    .records()
                    .iter()
                    .map(|rec| ForbiddenSpan {
                        start: rec.start,
                        end: rec.end,
                        label: rec.label,
                    })
                    .collect(),
                None => Vec::new(),
            },
            None => Vec::new(),
        };

        Self {
            length,
            offset,
            b_i: 0,
            tokens: Arc::from(snaps),
            forbidden_spans: Arc::from(forbidden),
            heads: vec![-1; length],
            stack: Vec::with_capacity(length),
            rebuffer: Vec::with_capacity(length.min(16)),
            ents: Vec::with_capacity(length / 4 + 1),
            arcs: Vec::with_capacity(length),
            left_tail: vec![-1; length],
            right_tail: vec![-1; length],
            unshiftable: vec![false; length],
            sent_starts: vec![false; length],
        }
    }

    /// Return the document token count.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    /// Return the batch token offset applied to emitted context feature indices.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Update the batch token offset.
    pub fn set_offset(&mut self, offset: usize) {
        self.offset = offset;
    }

    /// Return the current forward buffer cursor `_b_i`.
    #[must_use]
    pub const fn b_i(&self) -> usize {
        self.b_i
    }

    /// Return stack depth.
    #[must_use]
    pub fn stack_depth(&self) -> usize {
        self.stack.len()
    }

    /// Return `true` if the stack is empty.
    #[must_use]
    pub fn empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Return the number of remaining buffer tokens (including unshifted rebuffer tokens).
    #[must_use]
    pub fn buffer_length(&self) -> usize {
        self.length.saturating_sub(self.b_i) + self.rebuffer.len()
    }

    /// Return `true` if the buffer is exhausted.
    #[must_use]
    pub fn eol(&self) -> bool {
        self.buffer_length() == 0
    }

    /// Return `true` if both the stack and buffer are empty (terminal state).
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.stack.is_empty() && self.eol()
    }

    /// Return the `i`-th token from the top of the stack (`0` = top), or `-1` if out of bounds.
    #[must_use]
    pub fn stack_at(&self, i: usize) -> i32 {
        if i >= self.stack.len() {
            -1
        } else {
            self.stack[self.stack.len() - (i + 1)] as i32
        }
    }

    /// Return the `i`-th token in the buffer (`0` = front), or `-1` if out of bounds.
    #[must_use]
    pub fn buffer_at(&self, i: usize) -> i32 {
        if i < self.rebuffer.len() {
            self.rebuffer[self.rebuffer.len() - (i + 1)] as i32
        } else {
            let idx = self.b_i + (i - self.rebuffer.len());
            if idx >= self.length { -1 } else { idx as i32 }
        }
    }

    /// Return a read-only token snapshot for `idx`, or an empty sentinel snapshot if out of bounds.
    #[must_use]
    pub fn safe_token(&self, idx: i32) -> &TokenSnapshot {
        if idx < 0 {
            return &EMPTY_SNAPSHOT;
        }
        self.tokens.get(idx as usize).unwrap_or(&EMPTY_SNAPSHOT)
    }

    /// Return the head index of `child`, or `-1` if unassigned or out of bounds.
    #[must_use]
    pub fn head(&self, child: i32) -> i32 {
        if child < 0 || (child as usize) >= self.length {
            -1
        } else {
            self.heads[child as usize]
        }
    }

    /// Return `true` if `child` currently has an assigned syntactic head.
    #[must_use]
    pub fn has_head(&self, child: i32) -> bool {
        self.head(child) >= 0
    }

    /// Return the start token index of the most recent entity span, or `-1` if none exists.
    #[must_use]
    pub fn ent_start(&self) -> i32 {
        match self.ents.last() {
            Some(ent) => ent.start as i32,
            None => -1,
        }
    }

    /// Return `true` if an entity span is currently open (`end.is_none()`).
    #[must_use]
    pub fn entity_is_open(&self) -> bool {
        matches!(self.ents.last(), Some(ent) if ent.end.is_none())
    }

    /// Return the most recent [`StateSpan`], if any.
    #[must_use]
    pub fn last_ent(&self) -> Option<StateSpan> {
        self.ents.last().copied()
    }

    /// Return all recorded entity spans.
    #[must_use]
    pub fn ents(&self) -> &[StateSpan] {
        &self.ents
    }

    /// Check whether `(start, end, label)` matches a forbidden span from `incorrect_spans_key`.
    #[must_use]
    pub fn is_forbidden_span(&self, start: usize, end: usize, label: HashId) -> bool {
        self.forbidden_spans
            .iter()
            .any(|s| s.start == start && s.end == end && s.label == label)
    }

    /// Return the 1-based `idx`-th most recent left child of `head`, or `-1` if absent.
    #[must_use]
    pub fn left_child(&self, head: i32, idx: usize) -> i32 {
        self.nth_child(&self.left_tail, head, idx)
    }

    /// Return the 1-based `idx`-th most recent right child of `head`, or `-1` if absent.
    #[must_use]
    pub fn right_child(&self, head: i32, idx: usize) -> i32 {
        self.nth_child(&self.right_tail, head, idx)
    }

    fn nth_child(&self, tails: &[i32], head: i32, idx: usize) -> i32 {
        if idx < 1 || head < 0 || (head as usize) >= self.length {
            return -1;
        }
        let mut cur = tails[head as usize];
        let mut seen = 0usize;
        while cur >= 0 {
            let entry = &self.arcs[cur as usize];
            if !entry.deleted {
                seen += 1;
                if seen == idx {
                    return entry.child as i32;
                }
            }
            cur = entry.prev;
        }
        -1
    }

    /// Return `true` if token `word` is explicitly marked as not starting a sentence (`sent_start == -1`).
    #[must_use]
    pub fn cannot_sent_start(&self, word: i32) -> bool {
        if word < 0 || (word as usize) >= self.length {
            false
        } else {
            self.tokens[word as usize].sent_start == SENT_START_FALSE
        }
    }

    /// Return `true` if token `word` is marked as a sentence start (either preset or via `Break`).
    #[must_use]
    pub fn is_sent_start(&self, word: i32) -> bool {
        if word < 0 || (word as usize) >= self.length {
            false
        } else {
            let idx = word as usize;
            self.tokens[idx].sent_start == SENT_START_TRUE || self.sent_starts[idx]
        }
    }

    /// Mark token `word` as a sentence start during parsing (`Break` action).
    pub fn set_sent_start(&mut self, word: i32) {
        if word >= 0 && (word as usize) < self.length {
            self.sent_starts[word as usize] = true;
        }
    }

    /// Return `true` if token `item` was previously unshifted and cannot be shifted again yet.
    #[must_use]
    pub fn is_unshiftable(&self, item: i32) -> bool {
        if item < 0 || (item as usize) >= self.unshiftable.len() {
            false
        } else {
            self.unshiftable[item as usize]
        }
    }

    /// Clear the unshiftable flag on `item` once the stack changes (`LeftArc` transition).
    pub fn set_reshiftable(&mut self, item: i32) {
        if item >= 0 && (item as usize) < self.unshiftable.len() {
            self.unshiftable[item as usize] = false;
        }
    }

    /// Push `B(0)` onto the stack, advancing the buffer.
    pub fn push(&mut self) {
        let b0 = if let Some(tok) = self.rebuffer.pop() {
            tok
        } else if self.b_i < self.length {
            let tok = self.b_i;
            self.b_i += 1;
            tok
        } else {
            return;
        };
        self.stack.push(b0);
    }

    /// Pop the top element off the stack.
    pub fn pop(&mut self) {
        self.stack.pop();
    }

    /// Move `S(0)` back onto the rebuffer and mark it unshiftable (`Reduce` without head).
    pub fn unshift(&mut self) {
        if let Some(s0) = self.stack.pop() {
            self.unshiftable[s0] = true;
            self.rebuffer.push(s0);
        }
    }

    /// Force the state into a terminal configuration to escape deadlocks (`DQ-144`).
    pub fn force_final(&mut self) {
        self.stack.clear();
        self.rebuffer.clear();
        self.b_i = self.length;
    }

    /// Add a directed dependency arc `head -> child` with `label`, replacing any previous head of `child`.
    pub fn add_arc(&mut self, head: usize, child: usize, label: HashId) {
        if head >= self.length || child >= self.length {
            return;
        }
        let prev_head = self.heads[child];
        if prev_head >= 0 {
            self.del_arc(prev_head as usize, child);
        }
        let idx = self.arcs.len() as i32;
        let prev = if head > child {
            let p = self.left_tail[head];
            self.left_tail[head] = idx;
            p
        } else {
            let p = self.right_tail[head];
            self.right_tail[head] = idx;
            p
        };
        self.arcs.push(ArcEntry {
            head,
            child,
            label,
            deleted: false,
            prev,
        });
        self.heads[child] = head as i32;
    }

    /// Remove an existing arc `head -> child` if present.
    pub fn del_arc(&mut self, head: usize, child: usize) {
        if head >= self.length || child >= self.length {
            return;
        }
        let mut cur = if head > child {
            self.left_tail[head]
        } else {
            self.right_tail[head]
        };
        while cur >= 0 {
            let entry = &mut self.arcs[cur as usize];
            if !entry.deleted && entry.head == head && entry.child == child {
                entry.deleted = true;
                break;
            }
            cur = entry.prev;
        }
    }

    /// Return all active dependency arcs recorded on this state in deterministic insertion order.
    #[must_use]
    pub fn arcs(&self) -> Vec<ArcRecord> {
        self.arcs
            .iter()
            .filter(|a| !a.deleted)
            .map(|a| ArcRecord {
                head: a.head,
                child: a.child,
                label: a.label,
            })
            .collect()
    }

    /// Open a new entity span starting at `B(0)` with `label`.
    pub fn open_ent(&mut self, label: HashId) {
        let b0 = self.buffer_at(0);
        if b0 >= 0 {
            self.ents.push(StateSpan {
                start: b0 as usize,
                end: None,
                label,
            });
        }
    }

    /// Close the currently open entity span at exclusive end `B(0) + 1`.
    pub fn close_ent(&mut self) {
        let b0 = self.buffer_at(0);
        if b0 >= 0
            && let Some(last) = self.ents.last_mut()
        {
            last.end = Some((b0 as usize) + 1);
        }
    }

    /// Extract upstream-compatible context feature token indices (`1, 2, 3, 6, 8, 13`) into `out` (`DQ-142`, `F-1`).
    ///
    /// Missing slots are written as `-1`; valid slots have `self.offset` added.
    /// Matches `_state.pxd` verbatim, including the `n == 13` slot 6 override (`ids[6] = R(S(0), 1)`).
    pub fn set_context_tokens(&self, n_feats: usize, out: &mut [i32]) -> Result<()> {
        if out.len() != n_feats {
            return Err(SpacyError::InvalidInput(format!(
                "set_context_tokens output slice length {} does not match n_feats {n_feats}",
                out.len()
            )));
        }
        match n_feats {
            1 => {
                let b0 = self.buffer_at(0);
                out[0] = if b0 >= 0 { b0 } else { -1 };
            }
            2 => {
                out[0] = self.buffer_at(0);
                out[1] = self.stack_at(0);
            }
            3 => {
                let b0 = self.buffer_at(0);
                out[0] = if b0 >= 0 { b0 } else { -1 };
                out[1] = if self.entity_is_open() {
                    self.ent_start()
                } else {
                    -1
                };
                out[2] = if out[0] == -1 || out[1] == -1 {
                    -1
                } else {
                    out[0] - 1
                };
            }
            6 => {
                out.fill(-1);
                let b0 = self.buffer_at(0);
                if b0 >= 0 {
                    out[0] = b0;
                }
                if self.entity_is_open()
                    && let Some(ent) = self.last_ent()
                    && b0 >= 0
                {
                    let mut j = 1usize;
                    for i in ent.start..(b0 as usize) {
                        out[j] = i as i32;
                        j += 1;
                        if j >= 6 {
                            break;
                        }
                    }
                }
            }
            8 => {
                let b0 = self.buffer_at(0);
                let s0 = self.stack_at(0);
                out[0] = b0;
                out[1] = self.buffer_at(1);
                out[2] = s0;
                out[3] = self.stack_at(1);
                out[4] = self.stack_at(2);
                out[5] = self.left_child(b0, 1);
                out[6] = self.left_child(s0, 1);
                out[7] = self.right_child(s0, 1);
            }
            13 => {
                let b0 = self.buffer_at(0);
                let s0 = self.stack_at(0);
                let s1 = self.stack_at(1);
                out[0] = b0;
                out[1] = self.buffer_at(1);
                out[2] = s0;
                out[3] = s1;
                out[4] = self.stack_at(2);
                out[5] = self.left_child(s0, 1);
                // Upstream `_state.pxd:104-105` overwrites slot 6 (`L(S0, 2)`) with `R(S0, 1)`.
                out[6] = self.right_child(s0, 1);
                out[7] = self.left_child(b0, 1);
                out[8] = self.right_child(s0, 2);
                out[9] = self.left_child(s1, 1);
                out[10] = self.left_child(s1, 2);
                out[11] = self.right_child(s1, 1);
                out[12] = self.right_child(s1, 2);
            }
            other => {
                return Err(SpacyError::InvalidInput(format!(
                    "unsupported transition parser feature count {other}; expected one of 1, 2, 3, 6, 8, 13"
                )));
            }
        }

        let off = self.offset as i32;
        for slot in out.iter_mut() {
            if *slot >= 0 {
                *slot += off;
            } else {
                *slot = -1;
            }
        }
        Ok(())
    }
}
