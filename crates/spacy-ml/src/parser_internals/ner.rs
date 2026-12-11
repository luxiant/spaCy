//! BILUO push-down transition system for named entity recognition (`DQ-143`, `DQ-152`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use spacy_core::strings::StringStore;
use spacy_core::structs::{
    ENT_IOB_BEGIN, ENT_IOB_INSIDE, ENT_IOB_OUTSIDE, ENT_IOB_UNSET, SENT_START_TRUE,
};
use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};

use crate::parser_internals::stateclass::StateClass;
use crate::parser_internals::transition_system::{
    MovesCfg, Transition, TransitionSystem, deserialize_moves_bundle,
    ordered_actions_from_label_freqs, record_added_action_freq, serialize_moves_bundle,
};

// DD:DQ-143 — Implement BiluoPushDown (MISSING, BEGIN, IN, LAST, UNIT, OUT) with preset entity preservation and upstream moves serialization.
// DD:DQ-152 — Respect preset entities, incorrect_spans_key forbidden spans, and Doc::set_ents strict validation.

/// Action ID: missing / unknown annotation (never valid at inference).
pub const MISSING: u8 = 0;
/// Action ID: start a multi-token entity (`B-<LABEL>`).
pub const BEGIN: u8 = 1;
/// Action ID: continue an open multi-token entity (`I-<LABEL>`).
pub const IN: u8 = 2;
/// Action ID: end an open multi-token entity (`L-<LABEL>`).
pub const LAST: u8 = 3;
/// Action ID: emit a single-token entity (`U-<LABEL>`) or blocked token (`U-` when `label == 0`).
pub const UNIT: u8 = 4;
/// Action ID: emit outside-of-entity (`O`).
pub const OUT: u8 = 5;

/// Single-letter move prefixes matching upstream `ner.pyx::MOVE_NAMES`.
pub const BILUO_MOVE_NAMES: [&str; 6] = ["M", "B", "I", "L", "U", "O"];

/// Action type ordering matching upstream `BiluoPushDown.action_types`.
pub const BILUO_ACTION_TYPES: &[u8] = &[BEGIN, IN, LAST, UNIT, OUT];

/// Default number of context feature tokens for `BiluoPushDown` (`extra_state_tokens = false`).
pub const BILUO_DEFAULT_FEATURES: usize = 3;

/// BILUO push-down transition system for NER (`DQ-143`, `DQ-152`).
#[derive(Debug, Clone)]
pub struct BiluoPushDown {
    strings: Arc<StringStore>,
    transitions: Vec<Transition>,
    labels_by_action: BTreeMap<u8, BTreeMap<String, i64>>,
    cfg: MovesCfg,
    n_features: usize,
}

impl BiluoPushDown {
    /// Construct an empty [`BiluoPushDown`] transition system backed by `strings`.
    #[must_use]
    pub fn new(strings: Arc<StringStore>) -> Self {
        Self {
            strings,
            transitions: Vec::new(),
            labels_by_action: BTreeMap::new(),
            cfg: MovesCfg::default(),
            n_features: BILUO_DEFAULT_FEATURES,
        }
    }

    /// Set the context feature slot count (`3` or `6`).
    pub fn set_n_features(&mut self, n_features: usize) -> Result<()> {
        if n_features != 3 && n_features != 6 {
            return Err(SpacyError::InvalidInput(format!(
                "BiluoPushDown supports 3 or 6 context features, got {n_features}"
            )));
        }
        self.n_features = n_features;
        Ok(())
    }

    /// Return the configured `neg_key` (`incorrect_spans_key`), if any.
    #[must_use]
    pub fn neg_key(&self) -> Option<&str> {
        self.cfg.neg_key.as_deref()
    }

    /// Update the `neg_key` (`incorrect_spans_key`) metadata field stored in `moves`.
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

    /// Borrow the backing [`StringStore`] (`DQ-190`).
    #[must_use]
    pub fn strings(&self) -> &Arc<StringStore> {
        // DD:DQ-190 — Expose BiluoPushDown strings and transition lookup for Layer 7 dynamic oracle.
        &self.strings
    }

    /// Look up the transition class index matching `(action, label)`, if registered (`DQ-190`).
    #[must_use]
    pub fn lookup_transition(&self, action: u8, label: HashId) -> Option<usize> {
        self.transitions
            .iter()
            .position(|t| t.move_id == action && t.label == label)
    }

    /// Populate default base actions (`O`, internal `U-`) plus `B`/`I`/`L`/`U` for each entity label.
    pub fn initialize_with_labels(&mut self, entity_types: &[&str]) -> Result<()> {
        let mut by_action: BTreeMap<u8, BTreeMap<String, i64>> = BTreeMap::new();
        by_action.entry(OUT).or_default().insert(String::new(), 1);
        by_action.entry(UNIT).or_default().insert(String::new(), 1);
        for &etype in entity_types {
            if etype.is_empty() {
                continue;
            }
            for &act in &[BEGIN, IN, LAST, UNIT] {
                by_action
                    .entry(act)
                    .or_default()
                    .insert(etype.to_string(), 1);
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
        validate_biluo_action(action)?;
        let label_id = if label_name.is_empty() {
            0
        } else {
            self.strings.add(label_name)?
        };
        if (action == OUT && label_id != 0) || action == MISSING {
            return Ok(false);
        }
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

    /// Format `(move_id, label)` into upstream BILUO transition name (`"O"`, `"B-PERSON"`, `"U-"`).
    #[must_use]
    pub fn format_move_name(&self, move_id: u8, label: HashId) -> String {
        if move_id == OUT {
            return String::from("O");
        }
        if move_id == MISSING {
            return String::from("M");
        }
        let prefix = BILUO_MOVE_NAMES
            .get(usize::from(move_id))
            .copied()
            .unwrap_or("?");
        let label_str = if label == 0 {
            String::new()
        } else {
            match self.strings.get(label) {
                Ok(s) => s.to_string(),
                Err(_) => String::new(),
            }
        };
        format!("{prefix}-{label_str}")
    }

    /// Evaluate whether `action` with `label` is valid in `state` (`ner.pyx` + `incorrect_spans_key`).
    #[must_use]
    pub fn is_action_valid(&self, state: &StateClass, action: u8, label: HashId) -> bool {
        if state.buffer_length() == 0 {
            return false;
        }
        match action {
            MISSING => false,
            BEGIN => begin_is_valid(state, label),
            IN => in_is_valid(state, label),
            LAST => last_is_valid(state, label),
            UNIT => unit_is_valid(state, label),
            OUT => out_is_valid(state),
            _ => false,
        }
    }
}

fn validate_biluo_action(action: u8) -> Result<()> {
    if action <= OUT {
        Ok(())
    } else {
        Err(SpacyError::domain(
            "E019",
            format!(
                "Can't create transition with unknown action ID: {action}. Action IDs are enumerated in ner."
            ),
        ))
    }
}

#[inline]
fn begin_is_valid(st: &StateClass, label: HashId) -> bool {
    let b0 = st.safe_token(st.buffer_at(0));
    let b1 = st.safe_token(st.buffer_at(1));
    let preset_iob = b0.ent_iob;
    let preset_label = b0.ent_type;

    if st.entity_is_open() {
        return false;
    }
    if st.buffer_length() < 2 {
        return false;
    }
    if label == 0 {
        return false;
    }
    if preset_iob == ENT_IOB_INSIDE {
        return false;
    }
    if preset_iob == ENT_IOB_BEGIN {
        if label != preset_label {
            return false;
        }
        return b1.ent_iob == ENT_IOB_INSIDE;
    }
    if b1.ent_iob == ENT_IOB_BEGIN {
        return false;
    }
    if b1.sent_start == SENT_START_TRUE {
        return false;
    }
    !b0.is_space
}

#[inline]
fn in_is_valid(st: &StateClass, label: HashId) -> bool {
    if !st.entity_is_open() || st.buffer_length() < 2 || label == 0 {
        return false;
    }
    let Some(ent) = st.last_ent() else {
        return false;
    };
    if ent.label != label {
        return false;
    }
    let b0 = st.safe_token(st.buffer_at(0));
    let b1_idx = st.buffer_at(1);
    let b1 = st.safe_token(b1_idx);
    let preset_iob = b0.ent_iob;
    let preset_label = b0.ent_type;

    if preset_iob == ENT_IOB_BEGIN {
        return false;
    }
    if b1.ent_iob == ENT_IOB_BEGIN {
        return false;
    }
    if preset_iob == ENT_IOB_INSIDE {
        if b1.ent_iob == ENT_IOB_UNSET || b1.ent_iob == ENT_IOB_OUTSIDE {
            return false;
        }
        return label == preset_label;
    }
    !(b1_idx != -1 && b1.sent_start == SENT_START_TRUE)
}

#[inline]
fn last_is_valid(st: &StateClass, label: HashId) -> bool {
    if label == 0 || !st.entity_is_open() {
        return false;
    }
    let Some(ent) = st.last_ent() else {
        return false;
    };
    let b0_idx = st.buffer_at(0);
    let b0 = st.safe_token(b0_idx);
    let b1 = st.safe_token(st.buffer_at(1));
    let preset_iob = b0.ent_iob;
    let preset_label = b0.ent_type;

    if preset_iob == ENT_IOB_INSIDE && b1.ent_iob != ENT_IOB_INSIDE {
        return label == preset_label;
    }
    if ent.label != label {
        return false;
    }
    if b1.ent_iob == ENT_IOB_INSIDE {
        return false;
    }
    // Enforce incorrect_spans_key negative span constraint for non-preset closures (DQ-152).
    if b0_idx >= 0 && st.is_forbidden_span(ent.start, (b0_idx as usize) + 1, label) {
        return false;
    }
    true
}

#[inline]
fn unit_is_valid(st: &StateClass, label: HashId) -> bool {
    let b0_idx = st.buffer_at(0);
    let b0 = st.safe_token(b0_idx);
    let b1 = st.safe_token(st.buffer_at(1));
    let preset_iob = b0.ent_iob;
    let preset_label = b0.ent_type;

    if label == 0 {
        return preset_label == 0 && preset_iob == ENT_IOB_BEGIN;
    }
    if st.entity_is_open() {
        return false;
    }
    if b1.ent_iob == ENT_IOB_INSIDE {
        return false;
    }
    if preset_iob == ENT_IOB_BEGIN {
        return label == preset_label;
    }
    if b0.is_space {
        return false;
    }
    // Enforce incorrect_spans_key negative span constraint for non-preset unit entities (DQ-152).
    if b0_idx >= 0 && st.is_forbidden_span(b0_idx as usize, (b0_idx as usize) + 1, label) {
        return false;
    }
    true
}

#[inline]
fn out_is_valid(st: &StateClass) -> bool {
    if st.entity_is_open() {
        return false;
    }
    let preset_iob = st.safe_token(st.buffer_at(0)).ent_iob;
    preset_iob != ENT_IOB_BEGIN && preset_iob != ENT_IOB_INSIDE
}

impl TransitionSystem for BiluoPushDown {
    fn name(&self) -> &'static str {
        "ner"
    }

    fn n_moves(&self) -> usize {
        self.transitions.len()
    }

    fn n_features(&self) -> usize {
        self.n_features
    }

    fn move_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(self.transitions.len());
        for t in &self.transitions {
            let name = self.format_move_name(t.move_id, t.label);
            // Hide internal "U-" blocked-entity sentinel from public move_names (upstream parity).
            if name != "U-" {
                names.push(name);
            }
        }
        names
    }

    fn labels(&self) -> Vec<String> {
        let mut unique = BTreeSet::new();
        for mv in self.move_names() {
            if let Some((prefix, lbl)) = mv.split_once('-')
                && matches!(prefix, "B" | "I" | "L" | "U")
                && !lbl.is_empty()
            {
                unique.insert(lbl.to_string());
            }
        }
        unique.into_iter().collect()
    }

    fn action_types(&self) -> &'static [u8] {
        BILUO_ACTION_TYPES
    }

    fn add_action(&mut self, action: u8, label: &str) -> Result<bool> {
        validate_biluo_action(action)?;
        let label_id = if label.is_empty() {
            0
        } else {
            self.strings.add(label)?
        };
        if (action == OUT && label_id != 0) || action == MISSING {
            return Ok(false);
        }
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
                "BiluoPushDown.set_valid buffer length {} does not match n_moves {}",
                out.len(),
                self.transitions.len()
            )));
        }
        for (dst, t) in out.iter_mut().zip(self.transitions.iter()) {
            *dst = self.is_action_valid(state, t.move_id, t.label);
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
            BEGIN => {
                state.open_ent(t.label);
                state.push();
                state.pop();
            }
            IN | OUT => {
                state.push();
                state.pop();
            }
            LAST => {
                state.close_ent();
                state.push();
                state.pop();
            }
            UNIT => {
                state.open_ent(t.label);
                state.close_ent();
                state.push();
                state.pop();
            }
            MISSING => {}
            other => {
                return Err(SpacyError::domain(
                    "E019",
                    format!("Can't execute unknown BiluoPushDown action ID: {other}."),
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
        let mut entities: Vec<SpanRecord> = Vec::new();
        let mut blocked: Vec<SpanRecord> = Vec::new();

        for ent in state.ents() {
            let Some(end) = ent.end else {
                continue;
            };
            if ent.start >= end || end > len {
                continue;
            }
            let kb_id = doc.get(ent.start).map_or(0, |t| t.ent_kb_id());
            let ent_id = doc.get(ent.start).map_or(0, |t| t.ent_id());
            if ent.label == 0 {
                blocked.push(SpanRecord::new(ent.start, end));
            } else {
                entities.push(SpanRecord {
                    start: ent.start,
                    end,
                    label: ent.label,
                    kb_id,
                    id: ent_id,
                });
            }
        }

        doc.set_ents_full(&entities, &blocked, &[], &[], SetEntsDefault::Unmodified)?;

        for i in 0..len {
            let is_unset = doc.get(i).is_some_and(|t| t.ent_iob() == ENT_IOB_UNSET);
            if is_unset && let Some(mut tm) = doc.token_mut(i) {
                tm.set_ent_iob(ENT_IOB_OUTSIDE)?;
            }
        }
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
