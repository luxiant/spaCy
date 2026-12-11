//! Non-monotonic Arc-Eager transition system for dependency parsing (`DQ-143`, `DQ-151`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use spacy_core::strings::StringStore;
use spacy_core::tokens::doc::Doc;
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash_string;

use crate::parser_internals::nonproj::DELIMITER;
use crate::parser_internals::stateclass::StateClass;
use crate::parser_internals::transition_system::{
    MovesCfg, Transition, TransitionSystem, deserialize_moves_bundle,
    ordered_actions_from_label_freqs, record_added_action_freq, serialize_moves_bundle,
};

// DD:DQ-143 — Implement ArcEager (SHIFT, REDUCE, LEFT, RIGHT, BREAK) with preset sent_start respect and upstream moves serialization.

/// Action ID: push `B(0)` onto stack.
pub const SHIFT: u8 = 0;
/// Action ID: pop `S(0)` (or unshift to rebuffer if headless and stack depth > 1).
pub const REDUCE: u8 = 1;
/// Action ID: attach `B(0) -> S(0)` and pop `S(0)`.
pub const LEFT: u8 = 2;
/// Action ID: attach `S(0) -> B(0)` and push `B(0)`.
pub const RIGHT: u8 = 3;
/// Action ID: mark `B(1)` as a sentence start.
pub const BREAK: u8 = 4;

/// Single-letter move prefixes matching upstream `arc_eager.pyx::MOVE_NAMES`.
pub const ARC_EAGER_MOVE_NAMES: [&str; 5] = ["S", "D", "L", "R", "B"];

/// Action type ordering matching upstream `ArcEager.action_types`.
pub const ARC_EAGER_ACTION_TYPES: &[u8] = &[SHIFT, REDUCE, LEFT, RIGHT, BREAK];

/// Default number of context feature tokens for `ArcEager` (`extra_state_tokens = false`).
pub const ARC_EAGER_DEFAULT_FEATURES: usize = 8;

/// Non-monotonic Arc-Eager dependency transition system (`DQ-143`).
#[derive(Debug, Clone)]
pub struct ArcEager {
    strings: Arc<StringStore>,
    transitions: Vec<Transition>,
    labels_by_action: BTreeMap<u8, BTreeMap<String, i64>>,
    cfg: MovesCfg,
    root_label: HashId,
    subtok_label: HashId,
    n_features: usize,
}

impl ArcEager {
    /// Construct an empty [`ArcEager`] transition system backed by `strings`.
    pub fn new(strings: Arc<StringStore>) -> Result<Self> {
        let root_label = strings.add("ROOT")?;
        let subtok_label = hash_string("subtok");
        Ok(Self {
            strings,
            transitions: Vec::new(),
            labels_by_action: BTreeMap::new(),
            cfg: MovesCfg::default(),
            root_label,
            subtok_label,
            n_features: ARC_EAGER_DEFAULT_FEATURES,
        })
    }

    /// Set the context feature slot count (`8` or `13`).
    pub fn set_n_features(&mut self, n_features: usize) -> Result<()> {
        if n_features != 8 && n_features != 13 {
            return Err(SpacyError::InvalidInput(format!(
                "ArcEager supports 8 or 13 context features, got {n_features}"
            )));
        }
        self.n_features = n_features;
        Ok(())
    }

    /// Set the `neg_key` (`incorrect_spans_key`) metadata field stored in `moves`.
    pub fn set_neg_key(&mut self, neg_key: Option<String>) {
        self.cfg.neg_key = neg_key;
    }

    /// Borrow the registered transitions slice.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// Borrow the raw `labels_by_action` frequency map.
    #[must_use]
    pub fn labels_by_action(&self) -> &BTreeMap<u8, BTreeMap<String, i64>> {
        &self.labels_by_action
    }

    /// Return the interned `"ROOT"` label hash ID (`DQ-190`).
    #[must_use]
    pub const fn root_label(&self) -> HashId {
        // DD:DQ-190 — Expose ArcEager root_label, subtok_label, and strings for Layer 7 dynamic oracle.
        self.root_label
    }

    /// Return the interned `"subtok"` label hash ID (`DQ-190`).
    #[must_use]
    pub const fn subtok_label(&self) -> HashId {
        self.subtok_label
    }

    /// Borrow the backing [`StringStore`] (`DQ-190`).
    #[must_use]
    pub fn strings(&self) -> &Arc<StringStore> {
        &self.strings
    }

    /// Populate default base actions (`SHIFT`, `REDUCE`, `BREAK-ROOT`, `LEFT/RIGHT-dep`)
    /// plus `LEFT`/`RIGHT` for each supplied dependency label.
    pub fn initialize_with_labels(
        &mut self,
        dep_labels: &[&str],
        learn_tokens: bool,
    ) -> Result<()> {
        let mut by_action: BTreeMap<u8, BTreeMap<String, i64>> = BTreeMap::new();
        by_action.entry(SHIFT).or_default().insert(String::new(), 1);
        by_action
            .entry(REDUCE)
            .or_default()
            .insert(String::new(), 1);
        by_action
            .entry(BREAK)
            .or_default()
            .insert(String::from("ROOT"), 0);
        by_action
            .entry(LEFT)
            .or_default()
            .insert(String::from("dep"), 0);
        by_action
            .entry(RIGHT)
            .or_default()
            .insert(String::from("dep"), 0);
        if learn_tokens {
            by_action
                .entry(LEFT)
                .or_default()
                .insert(String::from("subtok"), 0);
            by_action
                .entry(RIGHT)
                .or_default()
                .insert(String::from("subtok"), 0);
        }
        for &lbl in dep_labels {
            if lbl.is_empty() {
                continue;
            }
            if lbl.eq_ignore_ascii_case("ROOT") {
                by_action
                    .entry(BREAK)
                    .or_default()
                    .insert(String::from("ROOT"), 1);
            } else {
                by_action
                    .entry(LEFT)
                    .or_default()
                    .insert(lbl.to_string(), 1);
                by_action
                    .entry(RIGHT)
                    .or_default()
                    .insert(lbl.to_string(), 1);
            }
        }
        self.initialize_actions(&by_action)
    }

    /// Rebuild transitions deterministically from a `labels_by_action` frequency table.
    pub fn initialize_actions(
        &mut self,
        labels_by_action: &BTreeMap<u8, BTreeMap<String, i64>>,
    ) -> Result<()> {
        self.transitions.clear();
        self.labels_by_action.clear();
        for (action, label_str, freq) in ordered_actions_from_label_freqs(labels_by_action) {
            self.add_action_with_freq(action, &label_str, freq)?;
        }
        Ok(())
    }

    fn add_action_with_freq(&mut self, action: u8, label_name: &str, freq: i64) -> Result<bool> {
        validate_arc_eager_action(action)?;
        let label_id = if label_name.is_empty() {
            0
        } else {
            self.strings.add(label_name)?
        };
        if self
            .transitions
            .iter()
            .any(|t| t.move_id == action && t.label == label_id)
        {
            return Ok(false);
        }
        let clas = self.transitions.len();
        self.transitions.push(Transition {
            clas,
            move_id: action,
            label: label_id,
        });
        self.labels_by_action
            .entry(action)
            .or_default()
            .insert(label_name.to_string(), freq);
        Ok(true)
    }

    /// Format `(move_id, label)` into upstream transition name (`"S"`, `"L-nsubj"`, etc.).
    #[must_use]
    pub fn format_move_name(&self, move_id: u8, label: HashId) -> String {
        let prefix = ARC_EAGER_MOVE_NAMES
            .get(usize::from(move_id))
            .copied()
            .unwrap_or("?");
        if label == 0 {
            return prefix.to_string();
        }
        match self.strings.get(label) {
            Ok(s) if !s.is_empty() => format!("{prefix}-{s}"),
            _ => prefix.to_string(),
        }
    }

    /// Evaluate whether `action` with `label` is valid in `state` (`arc_eager.pyx`).
    #[must_use]
    pub fn is_action_valid(&self, state: &StateClass, action: u8, label: HashId) -> bool {
        match action {
            SHIFT => shift_is_valid(state),
            REDUCE => reduce_is_valid(state),
            LEFT => left_is_valid(state, label, self.subtok_label),
            RIGHT => right_is_valid(state, label, self.subtok_label),
            BREAK => break_is_valid(state),
            _ => false,
        }
    }
}

fn validate_arc_eager_action(action: u8) -> Result<()> {
    if action <= BREAK {
        Ok(())
    } else {
        Err(SpacyError::domain(
            "E019",
            format!(
                "Can't create transition with unknown action ID: {action}. Action IDs are enumerated in arc_eager."
            ),
        ))
    }
}

#[inline]
fn shift_is_valid(st: &StateClass) -> bool {
    if st.stack_depth() == 0 {
        true
    } else if st.buffer_length() < 2 || st.is_sent_start(st.buffer_at(0)) {
        false
    } else {
        !st.is_unshiftable(st.buffer_at(0))
    }
}

#[inline]
fn reduce_is_valid(st: &StateClass) -> bool {
    if st.stack_depth() == 0 {
        false
    } else if st.buffer_length() == 0 {
        true
    } else {
        !(st.stack_depth() == 1 && st.cannot_sent_start(st.buffer_at(0)))
    }
}

#[inline]
fn left_is_valid(st: &StateClass, label: HashId, subtok_label: HashId) -> bool {
    if st.stack_depth() == 0 || st.buffer_length() == 0 || st.is_sent_start(st.buffer_at(0)) {
        false
    } else {
        !(label == subtok_label && st.stack_at(0) != st.buffer_at(0) - 1)
    }
}

#[inline]
fn right_is_valid(st: &StateClass, label: HashId, subtok_label: HashId) -> bool {
    if st.stack_depth() == 0 || st.buffer_length() == 0 || st.is_sent_start(st.buffer_at(0)) {
        false
    } else {
        !(label == subtok_label && st.stack_at(0) != st.buffer_at(0) - 1)
    }
}

#[inline]
fn break_is_valid(st: &StateClass) -> bool {
    if st.buffer_length() < 2 {
        return false;
    }
    let b0 = st.buffer_at(0);
    let b1 = st.buffer_at(1);
    if b1 != b0 + 1 {
        return false;
    }
    !st.is_sent_start(b1) && !st.cannot_sent_start(b1)
}

impl TransitionSystem for ArcEager {
    fn name(&self) -> &'static str {
        "arc_eager"
    }

    fn n_moves(&self) -> usize {
        self.transitions.len()
    }

    fn n_features(&self) -> usize {
        self.n_features
    }

    fn move_names(&self) -> Vec<String> {
        self.transitions
            .iter()
            .map(|t| self.format_move_name(t.move_id, t.label))
            .collect()
    }

    fn labels(&self) -> Vec<String> {
        let mut unique = BTreeSet::new();
        for mv in self.move_names() {
            if let Some((_, raw_lbl)) = mv.split_once('-') {
                let lbl = match raw_lbl.split_once(DELIMITER) {
                    Some((_, rhs)) => rhs,
                    None => raw_lbl,
                };
                if !lbl.is_empty() {
                    unique.insert(lbl.to_string());
                }
            }
        }
        unique.into_iter().collect()
    }

    fn action_types(&self) -> &'static [u8] {
        ARC_EAGER_ACTION_TYPES
    }

    fn add_action(&mut self, action: u8, label: &str) -> Result<bool> {
        validate_arc_eager_action(action)?;
        let label_id = if label.is_empty() {
            0
        } else {
            self.strings.add(label)?
        };
        if self
            .transitions
            .iter()
            .any(|t| t.move_id == action && t.label == label_id)
        {
            return Ok(false);
        }
        let clas = self.transitions.len();
        self.transitions.push(Transition {
            clas,
            move_id: action,
            label: label_id,
        });
        record_added_action_freq(&mut self.labels_by_action, action, label);
        Ok(true)
    }

    fn init_state(&self, doc: &Doc, offset: usize) -> StateClass {
        StateClass::from_doc_with_options(doc, offset, self.cfg.neg_key.as_deref())
    }

    fn set_valid(&self, state: &StateClass, out: &mut [bool]) -> Result<()> {
        if out.len() != self.transitions.len() {
            return Err(SpacyError::InvalidInput(format!(
                "ArcEager.set_valid buffer length {} does not match n_moves {}",
                out.len(),
                self.transitions.len()
            )));
        }
        let base_valid = [
            shift_is_valid(state),
            reduce_is_valid(state),
            left_is_valid(state, 0, self.subtok_label),
            right_is_valid(state, 0, self.subtok_label),
            break_is_valid(state),
        ];
        for (dst, t) in out.iter_mut().zip(self.transitions.iter()) {
            *dst = if t.label == self.subtok_label {
                self.is_action_valid(state, t.move_id, t.label)
            } else {
                base_valid[usize::from(t.move_id)]
            };
        }
        Ok(())
    }

    fn transition(&self, state: &mut StateClass, action_idx: usize) -> Result<()> {
        let t = self.transitions.get(action_idx).copied().ok_or_else(|| {
            SpacyError::domain(
                "E170",
                format!(
                    "Cannot apply transition index {action_idx}: out of bounds (n_moves={}).",
                    self.transitions.len()
                ),
            )
        })?;
        if !self.is_action_valid(state, t.move_id, t.label) {
            let mv_name = self.format_move_name(t.move_id, t.label);
            return Err(SpacyError::domain(
                "E170",
                format!("Cannot apply transition {mv_name}: invalid for the current state."),
            ));
        }

        match t.move_id {
            SHIFT => {
                state.push();
            }
            REDUCE => {
                let s0 = state.stack_at(0);
                if state.has_head(s0) || state.stack_depth() == 1 {
                    state.pop();
                } else {
                    state.unshift();
                }
            }
            LEFT => {
                let b0 = state.buffer_at(0);
                let s0 = state.stack_at(0);
                if b0 >= 0 && s0 >= 0 {
                    state.add_arc(b0 as usize, s0 as usize, t.label);
                    state.set_reshiftable(b0);
                    state.pop();
                }
            }
            RIGHT => {
                let s0 = state.stack_at(0);
                let b0 = state.buffer_at(0);
                if s0 >= 0 && b0 >= 0 {
                    state.add_arc(s0 as usize, b0 as usize, t.label);
                    state.push();
                }
            }
            BREAK => {
                let b1 = state.buffer_at(1);
                if b1 >= 0 {
                    state.set_sent_start(b1);
                }
            }
            other => {
                return Err(SpacyError::domain(
                    "E019",
                    format!("Can't execute unknown ArcEager action ID: {other}."),
                ));
            }
        }
        Ok(())
    }

    fn set_annotations(&self, state: &StateClass, doc: &mut Doc) -> Result<()> {
        let len = doc.len();
        if len == 0 {
            return Ok(());
        }
        // Reset every token to self-rooted initially so unattached tokens become sentence roots.
        for i in 0..len {
            doc.set_head(i, i)?;
        }
        for arc in state.arcs() {
            if arc.head < len && arc.child < len {
                doc.set_head(arc.child, arc.head)?;
                if let Some(mut tm) = doc.token_mut(arc.child) {
                    tm.set_dep(arc.label);
                }
            }
        }
        for i in 0..len {
            let is_root = doc.get(i).is_some_and(|t| t.head().i() == i);
            if is_root && let Some(mut tm) = doc.token_mut(i) {
                tm.set_dep(self.root_label);
            }
        }
        doc.set_sent_starts_from_heads();
        Ok(())
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        serialize_moves_bundle(&self.labels_by_action, &self.strings, &self.cfg, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let (labels_by_action, cfg_opt) = deserialize_moves_bundle(bytes, &self.strings, exclude)?;
        if let Some(cfg) = cfg_opt {
            self.cfg = cfg;
        }
        self.initialize_actions(&labels_by_action)
    }
}
