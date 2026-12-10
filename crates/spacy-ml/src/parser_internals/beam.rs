//! In-place greedy decoding ([`greedy_decode_batch`]) and deterministic beam search
//! ([`beam_decode_batch`]) with `min_density` softmax pruning and deadlock escape (`DQ-144`).

use std::cmp::Ordering;

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::{Floats2d, Ops};

use crate::parser_internals::stateclass::StateClass;
use crate::parser_internals::transition_system::TransitionSystem;

// DD:DQ-144 — Separate in-place greedy decoding from deterministic BeamSearch with density pruning and deadlock escape.

/// Configuration controlling beam-search transition decoding (`DQ-144`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamConfig {
    /// Maximum number of candidate states retained per document (`>= 1`).
    pub width: usize,
    /// Minimum probability density threshold relative to uniform (`>= 0.0`, finite).
    /// `0.0` disables density pruning.
    pub density: f32,
}

impl Default for BeamConfig {
    fn default() -> Self {
        Self {
            width: 1,
            density: 0.0,
        }
    }
}

impl BeamConfig {
    /// Construct and validate a [`BeamConfig`], rejecting `width == 0` or non-finite/negative `density`.
    pub fn new(width: usize, density: f32) -> Result<Self> {
        let cfg = Self { width, density };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate beam configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "beam_width must be >= 1, got 0",
            )));
        }
        if !self.density.is_finite() || self.density < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "beam_density must be finite and >= 0.0, got {}",
                self.density
            )));
        }
        Ok(())
    }
}

/// Single candidate hypothesis maintained inside a [`BeamState`].
#[derive(Debug, Clone)]
pub struct BeamCandidate {
    /// Current owned parser/NER state.
    pub state: StateClass,
    /// Cumulative transition score.
    pub score: f64,
    /// Sequence of applied transition action indices.
    pub history: Vec<usize>,
    /// Whether this candidate has reached a terminal state.
    pub is_done: bool,
}

/// Beam of top-`width` hypotheses for a single document.
#[derive(Debug, Clone)]
pub struct BeamState {
    /// Ranked candidate hypotheses (highest score first).
    pub candidates: Vec<BeamCandidate>,
    /// Number of beam steps executed.
    pub step: usize,
}

impl BeamState {
    /// Construct an initial 1-candidate beam for `state`.
    #[must_use]
    pub fn new(state: StateClass) -> Self {
        let is_done = state.is_final();
        Self {
            candidates: vec![BeamCandidate {
                state,
                score: 0.0,
                history: Vec::new(),
                is_done,
            }],
            step: 0,
        }
    }

    /// Return `true` if every candidate in this beam is terminal.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.candidates.iter().all(|c| c.is_done)
    }

    /// Return the highest-scoring candidate state, if any.
    #[must_use]
    pub fn best_state(&self) -> Option<&StateClass> {
        self.candidates.first().map(|c| &c.state)
    }

    /// Compute softmax probabilities across the current candidate scores (matching `Beam.probs`).
    #[must_use]
    pub fn probs(&self) -> Vec<f64> {
        if self.candidates.is_empty() {
            return Vec::new();
        }
        let max_s = self
            .candidates
            .iter()
            .map(|c| c.score)
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = self
            .candidates
            .iter()
            .map(|c| (c.score - max_s).exp())
            .collect();
        let z: f64 = exps.iter().sum();
        if z == 0.0 || !z.is_finite() {
            vec![1.0 / (self.candidates.len() as f64); self.candidates.len()]
        } else {
            exps.into_iter().map(|e| e / z).collect()
        }
    }
}

/// Run in-place greedy decoding (`beam_width == 1`) over `states` without cloning states (`DQ-144`).
///
/// `score_fn` receives references to the currently active (non-final) states and returns a
/// `(active.len(), moves.n_moves())` score matrix. If a state has zero valid actions, it is
/// safely forced to terminal via [`StateClass::force_final`].
pub fn greedy_decode_batch<T, F>(
    moves: &T,
    states: &mut [StateClass],
    ops: &dyn Ops,
    mut score_fn: F,
) -> Result<()>
where
    T: TransitionSystem + ?Sized,
    F: FnMut(&[&StateClass]) -> Result<Floats2d>,
{
    let n_moves = moves.n_moves();
    if n_moves == 0 {
        return Err(SpacyError::domain(
            "E924",
            format!(
                "Transition system '{}' has no registered moves (n_moves == 0).",
                moves.name()
            ),
        ));
    }

    let mut active_indices: Vec<usize> = (0..states.len())
        .filter(|&i| !states[i].is_final())
        .collect();
    let mut valid_masks: Vec<Vec<bool>> = Vec::with_capacity(active_indices.len());

    while !active_indices.is_empty() {
        let scores = {
            let active_refs: Vec<&StateClass> =
                active_indices.iter().map(|&idx| &states[idx]).collect();
            score_fn(&active_refs)?
        };
        if scores.nrows() != active_indices.len() || scores.ncols() != n_moves {
            return Err(SpacyError::Tensor(format!(
                "greedy_decode_batch expected scores shape ({}, {n_moves}), got {:?}",
                active_indices.len(),
                scores.shape()
            )));
        }

        valid_masks.clear();
        for &idx in &active_indices {
            let mut mask = vec![false; n_moves];
            moves.set_valid(&states[idx], &mut mask)?;
            valid_masks.push(mask);
        }

        let chosen = ops.arg_max_if_true(&scores, &valid_masks)?;

        let mut next_active = Vec::with_capacity(active_indices.len());
        for (&state_idx, best_opt) in active_indices.iter().zip(chosen) {
            let st = &mut states[state_idx];
            match best_opt {
                Some(action_idx) => {
                    moves.transition(st, action_idx)?;
                }
                None => {
                    st.force_final();
                }
            }
            if !st.is_final() {
                next_active.push(state_idx);
            }
        }
        active_indices = next_active;
    }

    for st in states.iter_mut() {
        moves.finalize_state(st);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct ExpansionEntry {
    score: f64,
    parent_idx: usize,
    action_idx: Option<usize>,
}

/// Run deterministic beam-search decoding (`beam_width >= 1`) over `init_states` (`DQ-144`).
///
/// Implements upstream `thinc.extra.search.Beam` path-average completion score adjustment,
/// `min_density` softmax pruning, deterministic `(score desc, parent_idx asc, action_idx asc)`
/// tie-breaking, and deadlock escape when zero actions are valid.
pub fn beam_decode_batch<T, F>(
    moves: &T,
    init_states: Vec<StateClass>,
    config: BeamConfig,
    mut score_fn: F,
) -> Result<Vec<BeamState>>
where
    T: TransitionSystem + ?Sized,
    F: FnMut(&[&StateClass]) -> Result<Floats2d>,
{
    config.validate()?;
    let n_moves = moves.n_moves();
    if n_moves == 0 {
        return Err(SpacyError::domain(
            "E924",
            format!(
                "Transition system '{}' has no registered moves (n_moves == 0).",
                moves.name()
            ),
        ));
    }

    let mut beams: Vec<BeamState> = init_states.into_iter().map(BeamState::new).collect();
    let mut valid_buf = vec![false; n_moves];

    loop {
        let mut active_locations: Vec<(usize, usize)> = Vec::new();
        for (b_idx, beam) in beams.iter().enumerate() {
            if beam.is_done() {
                continue;
            }
            for (c_idx, cand) in beam.candidates.iter().enumerate() {
                if !cand.is_done {
                    active_locations.push((b_idx, c_idx));
                }
            }
        }
        if active_locations.is_empty() {
            break;
        }

        let active_refs: Vec<&StateClass> = active_locations
            .iter()
            .map(|&(b_idx, c_idx)| &beams[b_idx].candidates[c_idx].state)
            .collect();
        let scores = score_fn(&active_refs)?;
        if scores.nrows() != active_locations.len() || scores.ncols() != n_moves {
            return Err(SpacyError::Tensor(format!(
                "beam_decode_batch expected scores shape ({}, {n_moves}), got {:?}",
                active_locations.len(),
                scores.shape()
            )));
        }

        let mut score_row_cursor = 0usize;
        for beam in &mut beams {
            if beam.is_done() {
                continue;
            }

            let mut entries: Vec<ExpansionEntry> = Vec::new();
            for (c_idx, cand) in beam.candidates.iter().enumerate() {
                if cand.is_done {
                    let adj_score = if !cand.history.is_empty() && beam.step > 0 {
                        cand.score + (cand.score / (beam.step as f64))
                    } else {
                        cand.score
                    };
                    entries.push(ExpansionEntry {
                        score: adj_score,
                        parent_idx: c_idx,
                        action_idx: None,
                    });
                    continue;
                }

                let row = scores.row(score_row_cursor).ok_or_else(|| {
                    SpacyError::Internal(String::from("beam score row cursor out of bounds"))
                })?;
                score_row_cursor += 1;

                moves.set_valid(&cand.state, &mut valid_buf)?;
                let mut added_for_cand = 0usize;
                for (a_idx, (&sc, &valid)) in row.iter().zip(valid_buf.iter()).enumerate() {
                    if sc.is_nan() {
                        return Err(SpacyError::Tensor(format!(
                            "beam_decode_batch encountered NaN score at action {a_idx}"
                        )));
                    }
                    if valid {
                        entries.push(ExpansionEntry {
                            score: cand.score + f64::from(sc),
                            parent_idx: c_idx,
                            action_idx: Some(a_idx),
                        });
                        added_for_cand += 1;
                    }
                }
                if added_for_cand == 0 {
                    // Deadlock escape: force candidate to terminal without infinite loop.
                    entries.push(ExpansionEntry {
                        score: cand.score,
                        parent_idx: c_idx,
                        action_idx: None,
                    });
                }
            }

            // Apply upstream `min_density` softmax cutoff when density > 0.0.
            let filtered = apply_density_pruning(entries, f64::from(config.density));

            let mut ranked = filtered;
            ranked.sort_by(compare_entries);
            ranked.truncate(config.width);

            let mut next_candidates = Vec::with_capacity(ranked.len());
            for entry in ranked {
                let parent = &beam.candidates[entry.parent_idx];
                match entry.action_idx {
                    None => {
                        let mut st = parent.state.clone();
                        if !st.is_final() {
                            st.force_final();
                        }
                        next_candidates.push(BeamCandidate {
                            state: st,
                            score: entry.score,
                            history: parent.history.clone(),
                            is_done: true,
                        });
                    }
                    Some(act_idx) => {
                        let mut st = parent.state.clone();
                        moves.transition(&mut st, act_idx)?;
                        let is_done = st.is_final();
                        let mut hist = Vec::with_capacity(parent.history.len() + 1);
                        hist.extend_from_slice(&parent.history);
                        hist.push(act_idx);
                        next_candidates.push(BeamCandidate {
                            state: st,
                            score: entry.score,
                            history: hist,
                            is_done,
                        });
                    }
                }
            }

            beam.candidates = next_candidates;
            beam.step += 1;
        }
    }

    for beam in &mut beams {
        for cand in &mut beam.candidates {
            moves.finalize_state(&mut cand.state);
        }
    }

    Ok(beams)
}

fn compare_entries(a: &ExpansionEntry, b: &ExpansionEntry) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.parent_idx.cmp(&b.parent_idx))
        .then_with(|| a.action_idx.cmp(&b.action_idx))
}

fn apply_density_pruning(entries: Vec<ExpansionEntry>, min_density: f64) -> Vec<ExpansionEntry> {
    if min_density <= 0.0 || entries.len() <= 1 {
        return entries;
    }
    let max_score = entries
        .iter()
        .map(|e| e.score)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.0_f64;
    for e in &entries {
        z += (e.score - max_score).exp();
    }
    if z <= 0.0 || !z.is_finite() {
        return entries;
    }
    let cutoff = (1.0 / z) * min_density;
    let kept: Vec<ExpansionEntry> = entries
        .iter()
        .copied()
        .filter(|e| ((e.score - max_score).exp() / z) >= cutoff)
        .collect();
    if kept.is_empty() {
        // Never allow pruning to empty the beam completely.
        let mut best_only = entries;
        best_only.sort_by(compare_entries);
        best_only.truncate(1);
        best_only
    } else {
        kept
    }
}
