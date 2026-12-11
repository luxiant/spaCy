//! Owned `Send + Sync` dynamic oracle ([`ArcEagerGoldState`]) and [`TransitionOracle`]
//! implementation for [`ArcEager`] (`DQ-195`).

use std::collections::{BTreeMap, BTreeSet};

use spacy_core::attrs::AttrId;
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::parser_internals::arc_eager::{BREAK, LEFT, REDUCE, RIGHT, SHIFT};
use spacy_ml::parser_internals::{ArcEager, StateClass, TransitionSystem};

use crate::example::Example;
use crate::oracle::INVALID_ACTION_COST;
use crate::traits::TransitionOracle;

// DD:DQ-195 — Implement ArcEager dynamic oracle with projectivize_parse("||"), missing head/label zero-cost masking, and exact upstream SHIFT/REDUCE/LEFT/RIGHT/BREAK costs.

/// Fully owned, `Send + Sync` compiled gold dependency state for one document (`DQ-195`).
///
/// Stores aligned projectivized heads (`None` = missing/unknown), interned dependency labels
/// (`0` = missing), aligned sentence-start flags (`None` = unknown), and precomputed gold
/// child adjacency lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArcEagerGoldState {
    /// Gold head index per predicted token (`None` = unknown; `Some(i)` for root token `i`).
    pub heads: Vec<Option<usize>>,
    /// Interned dependency label hash per predicted token (`0` = missing/unknown).
    pub labels: Vec<HashId>,
    /// Gold sentence-start indicator per predicted token (`None` = unknown).
    pub sent_starts: Vec<Option<bool>>,
    /// Precomputed list of gold non-root children for each head token index.
    pub kids: Vec<Vec<usize>>,
}

impl ArcEagerGoldState {
    /// Compile an [`ArcEagerGoldState`] from an [`Example`] using `moves.strings()` (`DQ-195`).
    pub fn from_example(moves: &ArcEager, example: &Example) -> Result<Self> {
        let (heads, raw_labels) = example.get_aligned_parse(true)?;
        let n = heads.len();
        let mut labels = Vec::with_capacity(n);
        for lbl_opt in raw_labels {
            match lbl_opt {
                Some(s) if !s.is_empty() => {
                    labels.push(moves.strings().add(&s)?);
                }
                _ => labels.push(0),
            }
        }
        let sent_starts = arc_eager_aligned_sent_starts(example)?;
        let mut kids = vec![Vec::new(); n];
        for (child, head_opt) in heads.iter().enumerate() {
            if let Some(head) = *head_opt
                && head < n
                && head != child
            {
                kids[head].push(child);
            }
        }
        Ok(Self {
            heads,
            labels,
            sent_starts,
            kids,
        })
    }

    #[inline]
    fn is_head_unknown(&self, idx: usize) -> bool {
        self.heads.get(idx).copied().flatten().is_none()
    }

    #[inline]
    fn label_is_gold(&self, child: usize, label: HashId) -> bool {
        if self.is_head_unknown(child) || label == 0 {
            return true;
        }
        let gold_lbl = self.labels.get(child).copied().unwrap_or(0);
        gold_lbl == 0 || gold_lbl == label
    }
}

/// Align sentence start flags from `example.reference` to `example.predicted`, matching
/// upstream `arc_eager.pyx::_get_aligned_sent_starts`.
///
/// Returns all `None` when the reference lacks `SENT_START` annotations or when any predicted
/// token aligns across two different reference sentences.
pub fn arc_eager_aligned_sent_starts(example: &Example) -> Result<Vec<Option<bool>>> {
    let x_len = example.predicted.len();
    if !example.reference.has_annotation(AttrId::SentStart) {
        return Ok(vec![None; x_len]);
    }
    let mut sent_starts = vec![Some(false); x_len];
    let mut seen_words: BTreeSet<usize> = BTreeSet::new();
    let align = example.alignment();
    for y_sent in example.reference.sents()? {
        let mut first_x: Option<usize> = None;
        for y_idx in y_sent.start()..y_sent.end() {
            for &x_i32 in align.y2x_at(y_idx) {
                if let Ok(x_idx) = usize::try_from(x_i32)
                    && x_idx < x_len
                {
                    if seen_words.contains(&x_idx) {
                        return Ok(vec![None; x_len]);
                    }
                    if first_x.is_none() {
                        first_x = Some(x_idx);
                    }
                    seen_words.insert(x_idx);
                }
            }
        }
        if let Some(fx) = first_x {
            sent_starts[fx] = Some(true);
        }
    }
    Ok(sent_starts)
}

/// Return `true` if `example.reference` contains any gold parse or sentence-start annotation.
#[must_use]
pub fn arc_eager_has_gold(example: &Example) -> bool {
    if example.reference.is_empty() {
        return false;
    }
    if example.reference.has_annotation(AttrId::Dep) {
        return true;
    }
    example.reference.has_annotation(AttrId::SentStart)
}

/// Collect `ArcEager` action frequency table from `examples` applying `min_action_freq` and
/// `learn_tokens`, matching upstream `ArcEager.get_actions` (`DQ-195`, `DQ-196`).
pub fn arc_eager_get_actions(
    examples: &[Example],
    min_freq: usize,
    learn_tokens: bool,
) -> Result<BTreeMap<u8, BTreeMap<String, i64>>> {
    let mut actions: BTreeMap<u8, BTreeMap<String, i64>> = BTreeMap::new();
    actions.entry(SHIFT).or_default().insert(String::new(), 1);
    actions.entry(REDUCE).or_default().insert(String::new(), 1);

    for eg in examples {
        if eg.reference.is_empty() {
            continue;
        }
        // Use heads and labels from the reference parse directly (upstream parity).
        let self_eg = Example::new(eg.reference.clone(), eg.reference.clone())?;
        let (heads, labels) = self_eg.get_aligned_parse(true)?;
        for (child, (head_opt, label_opt)) in heads.into_iter().zip(labels).enumerate() {
            let (Some(head), Some(raw_label)) = (head_opt, label_opt) else {
                continue;
            };
            if raw_label.is_empty() {
                continue;
            }
            let label = if raw_label.eq_ignore_ascii_case("ROOT") {
                String::from("ROOT")
            } else {
                raw_label
            };
            if head == child {
                *actions.entry(BREAK).or_default().entry(label).or_insert(0) += 1;
            } else if head < child {
                *actions.entry(RIGHT).or_default().entry(label).or_insert(0) += 1;
                *actions
                    .entry(REDUCE)
                    .or_default()
                    .entry(String::new())
                    .or_insert(0) += 1;
            } else {
                *actions.entry(LEFT).or_default().entry(label).or_insert(0) += 1;
                *actions
                    .entry(SHIFT)
                    .or_default()
                    .entry(String::new())
                    .or_insert(0) += 1;
            }
        }
    }

    if min_freq > 0 {
        let min_i64 = min_freq as i64;
        for (action, label_freqs) in &mut actions {
            if *action == SHIFT || *action == REDUCE {
                continue;
            }
            label_freqs.retain(|_, freq| *freq >= min_i64);
        }
    }

    // Ensure required base actions exist.
    actions
        .entry(SHIFT)
        .or_default()
        .entry(String::new())
        .or_insert(1);
    actions
        .entry(REDUCE)
        .or_default()
        .entry(String::new())
        .or_insert(1);
    actions
        .entry(BREAK)
        .or_default()
        .entry(String::from("ROOT"))
        .or_insert(0);
    if learn_tokens {
        actions
            .entry(RIGHT)
            .or_default()
            .entry(String::from("subtok"))
            .or_insert(0);
        actions
            .entry(LEFT)
            .or_default()
            .entry(String::from("subtok"))
            .or_insert(0);
    }

    Ok(actions)
}

/// Per-state dynamic oracle view derived immutably from `(state, gold)`.
struct ArcEagerStepView {
    head_in_stack: Vec<bool>,
    head_in_buffer: Vec<bool>,
    n_kids_in_stack: Vec<i32>,
    n_kids_in_buffer: Vec<i32>,
    push_cost: i32,
    pop_cost: i32,
}

impl ArcEagerStepView {
    fn from_state(moves: &ArcEager, state: &StateClass, gold: &ArcEagerGoldState) -> Self {
        let n = gold.heads.len();
        let mut head_in_stack = vec![false; n];
        let mut head_in_buffer = vec![false; n];
        let mut n_kids_in_stack = vec![0_i32; n];
        let mut n_kids_in_buffer = vec![0_i32; n];

        for i in 0..state.stack_depth() {
            let s_i = state.stack_at(i);
            if let Ok(u) = usize::try_from(s_i)
                && u < n
            {
                if let Some(h) = gold.heads[u]
                    && h != u
                    && h < n
                {
                    n_kids_in_stack[h] += 1;
                }
                for &kid in &gold.kids[u] {
                    head_in_stack[kid] = true;
                }
            }
        }

        for i in 0..state.buffer_length() {
            let b_i = state.buffer_at(i);
            if state.is_sent_start(b_i) {
                break;
            }
            if let Ok(u) = usize::try_from(b_i)
                && u < n
            {
                if let Some(h) = gold.heads[u]
                    && h != u
                    && h < n
                {
                    n_kids_in_buffer[h] += 1;
                }
                for &kid in &gold.kids[u] {
                    head_in_buffer[kid] = true;
                }
            }
        }

        let push_cost = {
            let b0 = state.buffer_at(0);
            if let Ok(u0) = usize::try_from(b0)
                && u0 < n
            {
                let mut c = i32::from(head_in_stack[u0]) + n_kids_in_stack[u0];
                let b1 = state.buffer_at(1);
                if moves.is_action_valid(state, BREAK, 0)
                    && let Ok(u1) = usize::try_from(b1)
                    && u1 < n
                    && gold.sent_starts[u1] == Some(true)
                {
                    c += 1;
                }
                c
            } else {
                INVALID_ACTION_COST as i32
            }
        };

        let pop_cost = {
            let s0 = state.stack_at(0);
            if let Ok(u0) = usize::try_from(s0)
                && u0 < n
            {
                i32::from(head_in_buffer[u0]) + n_kids_in_buffer[u0]
            } else {
                INVALID_ACTION_COST as i32
            }
        };

        Self {
            head_in_stack,
            head_in_buffer,
            n_kids_in_stack,
            n_kids_in_buffer,
            push_cost,
            pop_cost,
        }
    }

    fn action_cost(
        &self,
        state: &StateClass,
        gold: &ArcEagerGoldState,
        move_id: u8,
        label: HashId,
    ) -> f32 {
        let n = gold.heads.len();
        match move_id {
            SHIFT => self.push_cost as f32,
            REDUCE => {
                if state.is_sent_start(state.buffer_at(0)) {
                    return 0.0;
                }
                let s0 = state.stack_at(0);
                let mut cost = self.pop_cost;
                if !state.has_head(s0)
                    && let Ok(u0) = usize::try_from(s0)
                    && u0 < n
                {
                    if self.head_in_stack[u0] {
                        cost -= 1;
                    }
                    cost -= self.n_kids_in_stack[u0];
                }
                cost as f32
            }
            LEFT => {
                let mut cost = self.pop_cost;
                let s0 = state.stack_at(0);
                let s1 = state.stack_at(1);
                let b0 = state.buffer_at(0);
                if let Ok(u_s0) = usize::try_from(s0)
                    && u_s0 < n
                {
                    if state.has_head(s0) {
                        if let Ok(u_s1) = usize::try_from(s1)
                            && gold.heads[u_s0] == Some(u_s1)
                        {
                            cost += 1;
                        }
                    } else {
                        cost += i32::from(self.head_in_stack[u_s0]);
                        cost += self.n_kids_in_stack[u_s0];
                    }
                    if let Ok(u_b0) = usize::try_from(b0)
                        && gold.heads[u_s0] == Some(u_b0)
                    {
                        cost -= 1;
                        if !gold.label_is_gold(u_s0, label) {
                            cost += 1;
                        }
                    }
                }
                cost as f32
            }
            RIGHT => {
                let mut cost = self.push_cost;
                let s0 = state.stack_at(0);
                let b0 = state.buffer_at(0);
                if let Ok(u_b0) = usize::try_from(b0)
                    && u_b0 < n
                {
                    if let Ok(u_s0) = usize::try_from(s0)
                        && gold.heads[u_b0] == Some(u_s0)
                    {
                        cost -= 1;
                        if !gold.label_is_gold(u_b0, label) {
                            cost += 1;
                        }
                    } else if self.head_in_buffer[u_b0] && !state.is_unshiftable(b0) {
                        cost += 1;
                    }
                }
                cost as f32
            }
            BREAK => {
                let b0 = state.buffer_at(0);
                let b1 = state.buffer_at(1);
                let mut cost = 0_i32;
                let u_b0 = usize::try_from(b0).ok().filter(|&u| u < n);
                for i in 0..state.stack_depth() {
                    let si = state.stack_at(i);
                    if let Ok(u_si) = usize::try_from(si)
                        && u_si < n
                    {
                        cost += i32::from(self.head_in_buffer[u_si]);
                        cost += self.n_kids_in_buffer[u_si];
                        if let Some(ub0) = u_b0 {
                            if gold.heads[ub0] == Some(u_si) {
                                cost -= 1;
                            }
                            if gold.heads[u_si] == Some(ub0) {
                                cost -= 1;
                            }
                        }
                    }
                }
                if let Ok(u_b1) = usize::try_from(b1)
                    && u_b1 < n
                    && gold.sent_starts[u_b1] == Some(false)
                {
                    cost += 1;
                }
                cost as f32
            }
            _ => INVALID_ACTION_COST,
        }
    }
}

/// Fill `is_valid` and `costs` for all transitions of `moves` in one pass (`O(n_moves)`) (`DQ-195`).
pub fn set_arc_eager_costs(
    moves: &ArcEager,
    state: &StateClass,
    gold: &ArcEagerGoldState,
    is_valid: &mut [bool],
    costs: &mut [f32],
) -> Result<()> {
    let n_moves = moves.n_moves();
    if is_valid.len() != n_moves || costs.len() != n_moves {
        return Err(SpacyError::InvalidInput(format!(
            "set_arc_eager_costs buffer length mismatch: is_valid={}, costs={}, n_moves={n_moves}",
            is_valid.len(),
            costs.len()
        )));
    }
    moves.set_valid(state, is_valid)?;
    let view = ArcEagerStepView::from_state(moves, state, gold);
    for (idx, t) in moves.transitions().iter().enumerate() {
        if is_valid[idx] {
            costs[idx] = view.action_cost(state, gold, t.move_id, t.label);
        } else {
            costs[idx] = INVALID_ACTION_COST;
        }
    }
    Ok(())
}

impl TransitionOracle for ArcEager {
    type GoldState = ArcEagerGoldState;

    fn preprocess_gold(&self, example: &Example) -> Result<Option<Example>> {
        if arc_eager_has_gold(example) {
            Ok(Some(example.clone()))
        } else {
            Ok(None)
        }
    }

    fn init_gold_batch(&self, examples: &[Example]) -> Result<Vec<Self::GoldState>> {
        let mut out = Vec::with_capacity(examples.len());
        for eg in examples {
            out.push(ArcEagerGoldState::from_example(self, eg)?);
        }
        Ok(out)
    }

    fn get_cost(
        &self,
        state: &StateClass,
        gold: &Self::GoldState,
        action_idx: usize,
    ) -> Result<f32> {
        let Some(t) = self.transitions().get(action_idx) else {
            return Err(SpacyError::domain(
                "E170",
                format!(
                    "ArcEager::get_cost action index {action_idx} out of bounds (n_moves={}).",
                    self.n_moves()
                ),
            ));
        };
        if !self.is_action_valid(state, t.move_id, t.label) {
            return Ok(INVALID_ACTION_COST);
        }
        let view = ArcEagerStepView::from_state(self, state, gold);
        Ok(view.action_cost(state, gold, t.move_id, t.label))
    }
}
