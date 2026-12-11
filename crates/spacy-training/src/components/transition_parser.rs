//! Generic [`TransitionParserCore<T>`] dynamic-oracle greedy and beam training engine
//! (`cpu_log_loss`, `MaxViolation` global CRF beam loss, rehearsal) and Layer 7
//! [`TrainableComponent`]/[`ScorablePipe`] implementations for [`DependencyParser`] and
//! [`EntityRecognizer`] (`DQ-196`).

use std::collections::{BTreeMap, BTreeSet};

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::Pipe;
use spacy_ml::models::{
    ParserStepModel, ParserStepTrainer, clear_unseen_classes, unseen_classes_set,
};
use spacy_ml::parser_internals::{ArcEager, BiluoPushDown, StateClass, TransitionSystem};
use spacy_ml::pipeline::{DependencyParser, EntityRecognizer, TransitionParserCore};
use spacy_ml::thinc::model::{ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::Floats2d;

use crate::components::common::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core, validate_dropout,
    validate_finite_loss,
};
use crate::example::Example;
use crate::optimizer::Optimizer;
use crate::oracle::{
    INVALID_ACTION_COST, arc_eager_get_actions, biluo_get_actions, set_arc_eager_costs,
    set_biluo_costs,
};
use crate::scorer::{ScoreMap, get_ner_prf, score_deps, score_sents};
use crate::traits::{ScorablePipe, TrainableComponent, TransitionOracle};

// DD:DQ-196 — Implement generic TransitionParserCore<T: TransitionSystem + TransitionOracle> greedy (cpu_log_loss) and beam (MaxViolation CRF) training, rehearsal, and DependencyParser/EntityRecognizer scoring.

const LOG_LOSS_EPS: f64 = 1e-10;

/// Compute upstream `spacy/ml/parser_model.pyx::cpu_log_loss` multi-label dynamic-oracle log-loss
/// gradient in place into `d_scores` (`DQ-196`).
///
/// Finds the minimum valid cost (`min_cost <= 1.0`), picks the highest-scoring gold action
/// (`best`) among valid actions with `costs[i] <= min_cost`, and sets:
/// - `d_scores[i] = exp(s_i - max) / Z - exp(s_i - gmax) / gZ` when `costs[i] <= costs[best]`
/// - `d_scores[i] = exp(s_i - max) / Z` otherwise
pub fn cpu_log_loss(
    scores: &[f32],
    costs: &[f32],
    is_valid: &[bool],
    d_scores: &mut [f32],
) -> Result<()> {
    let n = scores.len();
    if costs.len() != n || is_valid.len() != n || d_scores.len() != n {
        return Err(SpacyError::Tensor(format!(
            "cpu_log_loss length mismatch: scores={n}, costs={}, is_valid={}, d_scores={}",
            costs.len(),
            is_valid.len(),
            d_scores.len()
        )));
    }
    d_scores.fill(0.0);
    if n == 0 {
        return Ok(());
    }

    // arg_max_if_gold: find minimum valid cost capped at 1.0, then highest-scoring valid action at <= cost.
    let mut min_cost = 1.0_f32;
    for i in 0..n {
        if is_valid[i] && costs[i] < min_cost {
            min_cost = costs[i];
        }
    }
    let mut best: Option<usize> = None;
    for i in 0..n {
        if is_valid[i] && costs[i] <= min_cost {
            let take = match best {
                None => true,
                Some(b) => scores[i] > scores[b],
            };
            if take {
                best = Some(i);
            }
        }
    }
    // Overall argmax across all scores.
    let mut guess: Option<usize> = None;
    for (i, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "cpu_log_loss encountered non-finite score {s} at class {i}"
            )));
        }
        let take = match guess {
            None => true,
            Some(g) => s > scores[g],
        };
        if take {
            guess = Some(i);
        }
    }

    let (Some(best_idx), Some(guess_idx)) = (best, guess) else {
        return Ok(());
    };

    let best_cost = costs[best_idx];
    let max_s = f64::from(scores[guess_idx]);
    let gmax_s = f64::from(scores[best_idx]);
    let mut z = LOG_LOSS_EPS;
    let mut gz = LOG_LOSS_EPS;
    for i in 0..n {
        let si = f64::from(scores[i]);
        z += (si - max_s).exp();
        if costs[i] <= best_cost {
            gz += (si - gmax_s).exp();
        }
    }
    for i in 0..n {
        let si = f64::from(scores[i]);
        let p_all = (si - max_s).exp() / z;
        if costs[i] <= best_cost {
            let p_gold = (si - gmax_s).exp() / gz;
            d_scores[i] = (p_all - p_gold) as f32;
        } else {
            d_scores[i] = p_all as f32;
        }
    }
    Ok(())
}

/// Fill `is_valid` and `costs` for a generic `TransitionSystem + TransitionOracle`.
fn compute_oracle_costs<T: TransitionSystem + TransitionOracle + ?Sized>(
    moves: &T,
    state: &StateClass,
    gold: &T::GoldState,
    is_valid: &mut [bool],
    costs: &mut [f32],
) -> Result<()> {
    moves.set_valid(state, is_valid)?;
    for i in 0..moves.n_moves() {
        if is_valid[i] {
            costs[i] = moves.get_cost(state, gold, i)?;
        } else {
            costs[i] = INVALID_ACTION_COST;
        }
    }
    Ok(())
}

/// Fast-path cost evaluator specialized for `ArcEager` (single `ArcEagerStepView` per state)
/// and `BiluoPushDown`, falling back to generic `TransitionOracle::get_cost`.
trait FastOracleCosts: TransitionSystem + TransitionOracle {
    fn fill_costs(
        &self,
        state: &StateClass,
        gold: &Self::GoldState,
        is_valid: &mut [bool],
        costs: &mut [f32],
    ) -> Result<()> {
        compute_oracle_costs(self, state, gold, is_valid, costs)
    }
}

impl FastOracleCosts for ArcEager {
    fn fill_costs(
        &self,
        state: &StateClass,
        gold: &Self::GoldState,
        is_valid: &mut [bool],
        costs: &mut [f32],
    ) -> Result<()> {
        set_arc_eager_costs(self, state, gold, is_valid, costs)
    }
}

impl FastOracleCosts for BiluoPushDown {
    fn fill_costs(
        &self,
        state: &StateClass,
        gold: &Self::GoldState,
        is_valid: &mut [bool],
        costs: &mut [f32],
    ) -> Result<()> {
        set_biluo_costs(self, state, gold, is_valid, costs)
    }
}

fn initialize_transition_model_with_samples<T: TransitionSystem>(
    core: &mut TransitionParserCore<T>,
    examples: &[Example],
    seed: u64,
) -> Result<()> {
    core.resize_output()?;
    let doc_sample: Vec<Doc> = examples
        .iter()
        .take(10)
        .map(|eg| eg.predicted.clone())
        .collect();
    if doc_sample.is_empty() {
        return Err(SpacyError::domain(
            "E923",
            format!(
                "Component '{}' requires at least one sample Example for initialize.",
                core.name()
            ),
        ));
    }
    core.core_mut().initialize_model_with_samples(
        &doc_sample,
        Some(&ThincValue::DocsInput),
        None,
        seed,
    )
}

/// Greedy dynamic-oracle training step over `examples` using `ParserStepTrainer` (`DQ-196`).
fn update_greedy<T: FastOracleCosts>(
    core: &mut TransitionParserCore<T>,
    examples: &[Example],
    seed: u64,
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
) -> Result<()> {
    let n_moves = core.validate_ready_for_inference()?;
    let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();

    let mut active_states: Vec<StateClass> = Vec::new();
    let mut active_golds: Vec<T::GoldState> = Vec::new();
    let mut offset = 0usize;
    let mut max_doc_len = 0usize;
    for (eg, doc) in examples.iter().zip(docs.iter()) {
        max_doc_len = max_doc_len.max(doc.len());
        let st = core.moves().init_state(doc, offset);
        offset += doc.len();
        if st.is_final() {
            continue;
        }
        if let Some(preproc) = core.moves().preprocess_gold(eg)? {
            let mut batch_gold = core
                .moves()
                .init_gold_batch(std::slice::from_ref(&preproc))?;
            if let Some(gold) = batch_gold.pop() {
                active_states.push(st);
                active_golds.push(gold);
            }
        }
    }

    if active_states.is_empty() {
        return Ok(());
    }

    let ops = core.core().ops_arc();
    let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
    let mut trainer = ParserStepTrainer::begin(core.model(), &docs, &ctx)?;
    let mut unseen = unseen_classes_set(core.model());
    let mut newly_seen: Vec<usize> = Vec::new();

    let mut is_valid = vec![false; n_moves];
    let mut costs = vec![0.0_f32; n_moves];
    let mut step_loss = 0.0_f64;

    let cut_limit = core.update_with_oracle_cut_size();
    let max_steps = if cut_limit > 0 {
        cut_limit.max(max_doc_len.saturating_mul(4) + 32)
    } else {
        max_doc_len.saturating_mul(4) + 32
    };

    let mut n_steps = 0usize;
    while !active_states.is_empty() && n_steps < max_steps {
        let state_refs: Vec<&StateClass> = active_states.iter().collect();
        let token_ids = trainer.extract_token_ids(&state_refs)?;
        let scores = trainer.step_begin_update(token_ids, ops.as_ref())?;

        let n_active = active_states.len();
        let mut d_scores_vec = vec![0.0_f32; n_active * n_moves];
        let mut valid_rows: Vec<Vec<bool>> = Vec::with_capacity(n_active);

        for i in 0..n_active {
            core.moves().fill_costs(
                &active_states[i],
                &active_golds[i],
                &mut is_valid,
                &mut costs,
            )?;
            if !unseen.is_empty() {
                for (j, &c) in costs.iter().enumerate() {
                    if c <= 0.0 && unseen.remove(&j) {
                        newly_seen.push(j);
                    }
                }
            }
            let score_row = scores.row(i).ok_or_else(|| {
                SpacyError::Internal(String::from("transition parser score row out of bounds"))
            })?;
            let grad_row = &mut d_scores_vec[i * n_moves..(i + 1) * n_moves];
            cpu_log_loss(score_row, &costs, &is_valid, grad_row)?;
            for &g in grad_row.iter() {
                step_loss += f64::from(g) * f64::from(g);
            }
            valid_rows.push(is_valid.clone());
        }

        let best_actions = ops.arg_max_if_true(&scores, &valid_rows)?;
        for (i, action_opt) in best_actions.into_iter().enumerate() {
            match action_opt {
                Some(action_idx) => {
                    core.moves().transition(&mut active_states[i], action_idx)?;
                }
                None => {
                    active_states[i].force_final();
                }
            }
        }

        let d_scores_mat = Floats2d::from_vec(n_active, n_moves, d_scores_vec)?;
        trainer.record_step_grad(d_scores_mat)?;

        let mut next_states = Vec::with_capacity(active_states.len());
        let mut next_golds = Vec::with_capacity(active_golds.len());
        for (st, g) in active_states.into_iter().zip(active_golds) {
            if !st.is_final() {
                next_states.push(st);
                next_golds.push(g);
            }
        }
        active_states = next_states;
        active_golds = next_golds;
        n_steps += 1;
    }

    let _d_in = trainer.finish_steps(core.model_mut(), ops.as_ref())?;
    if !newly_seen.is_empty() {
        clear_unseen_classes(core.model_mut(), &newly_seen);
    }

    let name = core.name().to_string();
    accumulate_loss(losses, &name, step_loss)?;
    if let Some(opt) = sgd {
        finish_update_core(core.core_mut(), opt)?;
    }
    Ok(())
}

/// Candidate entry inside a differentiable beam-training search (`_beam_utils.pyx`).
#[derive(Clone)]
struct TrainBeamCand {
    state: StateClass,
    history: Vec<usize>,
    score: f64,
    loss: f64,
}

#[derive(Clone)]
struct TrainBeam {
    candidates: Vec<TrainBeamCand>,
    width: usize,
    density: f32,
}

impl TrainBeam {
    fn new(init: StateClass, width: usize, density: f32) -> Self {
        Self {
            candidates: vec![TrainBeamCand {
                state: init,
                history: Vec::new(),
                score: 0.0,
                loss: 0.0,
            }],
            width: width.max(1),
            density,
        }
    }

    fn is_done(&self) -> bool {
        self.candidates.iter().all(|c| c.state.is_final())
    }

    fn top_score(&self) -> f64 {
        self.candidates.first().map_or(0.0, |c| c.score)
    }

    fn top_loss(&self) -> f64 {
        self.candidates.first().map_or(0.0, |c| c.loss)
    }

    fn advance<T: FastOracleCosts>(
        &mut self,
        moves: &T,
        gold: &T::GoldState,
        scores_rows: &[&[f32]],
        follow_gold: bool,
    ) -> Result<()> {
        if self.is_done() {
            return Ok(());
        }
        let n_moves = moves.n_moves();
        let mut is_valid = vec![false; n_moves];
        let mut costs = vec![0.0_f32; n_moves];
        let mut next: Vec<TrainBeamCand> = Vec::new();
        let mut row_cursor = 0usize;

        for cand in &self.candidates {
            if cand.state.is_final() {
                next.push(cand.clone());
                continue;
            }
            let row = scores_rows.get(row_cursor).ok_or_else(|| {
                SpacyError::Internal(String::from("beam advance score row cursor out of bounds"))
            })?;
            row_cursor += 1;

            moves.fill_costs(&cand.state, gold, &mut is_valid, &mut costs)?;
            if follow_gold {
                let mut min_cost = 0.0_f32;
                let mut found_valid = false;
                for j in 0..n_moves {
                    if is_valid[j] && (!found_valid || costs[j] < min_cost) {
                        min_cost = costs[j];
                        found_valid = true;
                    }
                }
                for j in 0..n_moves {
                    if costs[j] > min_cost {
                        is_valid[j] = false;
                    }
                }
            }

            let mut expanded_any = false;
            for j in 0..n_moves {
                if !is_valid[j] {
                    continue;
                }
                let mut child_state = cand.state.clone();
                moves.transition(&mut child_state, j)?;
                let mut hist = cand.history.clone();
                hist.push(j);
                next.push(TrainBeamCand {
                    state: child_state,
                    history: hist,
                    score: cand.score + f64::from(row[j]),
                    loss: cand.loss + f64::from(costs[j].max(0.0)),
                });
                expanded_any = true;
            }
            if !expanded_any {
                let mut forced = cand.state.clone();
                forced.force_final();
                next.push(TrainBeamCand {
                    state: forced,
                    history: cand.history.clone(),
                    score: cand.score,
                    loss: cand.loss,
                });
            }
        }

        // Deterministic sort: descending score, tie-break by history lexicographically.
        next.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.history.cmp(&b.history))
        });
        next.truncate(self.width);

        if self.density > 0.0 && next.len() > 1 {
            let max_s = next[0].score;
            let exps: Vec<f64> = next.iter().map(|c| (c.score - max_s).exp()).collect();
            let z: f64 = exps.iter().sum();
            if z > 0.0 && z.is_finite() {
                let threshold = f64::from(self.density);
                let mut kept = Vec::with_capacity(next.len());
                for (idx, (cand, e)) in next.into_iter().zip(exps).enumerate() {
                    if idx == 0 || (e / z) >= threshold {
                        kept.push(cand);
                    }
                }
                next = kept;
            }
        }

        self.candidates = next;
        Ok(())
    }
}

fn softmax_f64(nums: &[f64]) -> Vec<f64> {
    if nums.is_empty() {
        return Vec::new();
    }
    let max_v = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = nums.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![0.0; nums.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

/// Global CRF maximum-violation tracker matching `thinc/extra/search.pyx::MaxViolation`.
#[derive(Default)]
struct MaxViolation {
    cost: f64,
    delta: f64,
    p_hist: Vec<Vec<usize>>,
    g_hist: Vec<Vec<usize>>,
    p_probs: Vec<f64>,
    g_probs: Vec<f64>,
}

impl MaxViolation {
    fn check_crf(&mut self, pred: &TrainBeam, gold: &TrainBeam) {
        let d = pred.top_score() - gold.top_score();
        let pred_loss = pred.top_loss();
        if pred_loss > 0.0 && (self.cost == 0.0 || d > self.delta) {
            let seen_golds: BTreeSet<&[usize]> = gold
                .candidates
                .iter()
                .map(|c| c.history.as_slice())
                .collect();
            let mut p_hist = Vec::new();
            let mut p_scores = Vec::new();
            let mut g_hist = Vec::new();
            let mut g_scores = Vec::new();

            for c in &pred.candidates {
                if c.loss > 0.0 {
                    p_scores.push(c.score);
                    p_hist.push(c.history.clone());
                } else if !seen_golds.contains(c.history.as_slice()) {
                    g_scores.push(c.score);
                    g_hist.push(c.history.clone());
                }
            }
            for c in &gold.candidates {
                if c.loss == 0.0 {
                    g_scores.push(c.score);
                    g_hist.push(c.history.clone());
                }
            }
            if p_scores.is_empty() || g_scores.is_empty() {
                return;
            }
            let mut combined = Vec::with_capacity(p_scores.len() + g_scores.len());
            combined.extend_from_slice(&p_scores);
            combined.extend_from_slice(&g_scores);
            let all_probs = softmax_f64(&combined);
            let p_probs = all_probs[..p_scores.len()].to_vec();
            let g_probs_all = &all_probs[p_scores.len()..];
            let g_probs_only = softmax_f64(&g_scores);
            let g_probs: Vec<f64> = g_probs_all
                .iter()
                .zip(g_probs_only.iter())
                .map(|(&a, &b)| a - b)
                .collect();

            self.cost = pred_loss;
            self.delta = d;
            self.p_hist = p_hist;
            self.g_hist = g_hist;
            self.p_probs = p_probs;
            self.g_probs = g_probs;
        }
    }
}

/// Global beam-search maximum-violation CRF training step (`beam_width >= 2`) (`DQ-196`).
fn update_beam<T: FastOracleCosts>(
    core: &mut TransitionParserCore<T>,
    examples: &[Example],
    seed: u64,
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
) -> Result<()> {
    let n_moves = core.validate_ready_for_inference()?;
    let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();

    let mut pbeams: Vec<TrainBeam> = Vec::new();
    let mut gbeams: Vec<TrainBeam> = Vec::new();
    let mut golds: Vec<T::GoldState> = Vec::new();
    let mut offset = 0usize;
    let mut max_doc_len = 0usize;

    for (eg, doc) in examples.iter().zip(docs.iter()) {
        max_doc_len = max_doc_len.max(doc.len());
        let st = core.moves().init_state(doc, offset);
        offset += doc.len();
        if st.is_final() {
            continue;
        }
        if let Some(preproc) = core.moves().preprocess_gold(eg)? {
            let mut batch_gold = core
                .moves()
                .init_gold_batch(std::slice::from_ref(&preproc))?;
            if let Some(gold) = batch_gold.pop() {
                pbeams.push(TrainBeam::new(
                    st.clone(),
                    core.beam_width(),
                    core.beam_density(),
                ));
                gbeams.push(TrainBeam::new(st, core.beam_width(), 0.0));
                golds.push(gold);
            }
        }
    }

    if pbeams.is_empty() {
        return Ok(());
    }

    let ops = core.core().ops_arc();
    let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
    let mut trainer = ParserStepTrainer::begin(core.model(), &docs, &ctx)?;

    let mut beam_maps: Vec<BTreeMap<(usize, Vec<usize>), usize>> = Vec::new();
    let mut step_state_counts: Vec<usize> = Vec::new();
    let mut violns: Vec<MaxViolation> =
        (0..pbeams.len()).map(|_| MaxViolation::default()).collect();
    let mut dones = vec![false; pbeams.len()];

    let max_steps = max_doc_len.saturating_mul(4) + 32;
    let mut step_iter = 0usize;

    while (!pbeams.iter().all(TrainBeam::is_done) || !gbeams.iter().all(TrainBeam::is_done))
        && step_iter < max_steps
    {
        let mut unique_states: Vec<StateClass> = Vec::new();
        let mut p_indices: Vec<Vec<usize>> = vec![Vec::new(); pbeams.len()];
        let mut g_indices: Vec<Vec<usize>> = vec![Vec::new(); gbeams.len()];
        let mut beam_map: BTreeMap<(usize, Vec<usize>), usize> = BTreeMap::new();

        for eg_id in 0..pbeams.len() {
            if !pbeams[eg_id].is_done() {
                for cand in &pbeams[eg_id].candidates {
                    if !cand.state.is_final() {
                        let key = (eg_id, cand.history.clone());
                        let row_idx = *beam_map.entry(key).or_insert_with(|| {
                            let idx = unique_states.len();
                            unique_states.push(cand.state.clone());
                            idx
                        });
                        p_indices[eg_id].push(row_idx);
                    }
                }
            }
            if !gbeams[eg_id].is_done() {
                for cand in &gbeams[eg_id].candidates {
                    if !cand.state.is_final() {
                        let key = (eg_id, cand.history.clone());
                        let row_idx = *beam_map.entry(key).or_insert_with(|| {
                            let idx = unique_states.len();
                            unique_states.push(cand.state.clone());
                            idx
                        });
                        g_indices[eg_id].push(row_idx);
                    }
                }
            }
        }

        if unique_states.is_empty() {
            break;
        }
        beam_maps.push(beam_map);
        step_state_counts.push(unique_states.len());

        let state_refs: Vec<&StateClass> = unique_states.iter().collect();
        let token_ids = trainer.extract_token_ids(&state_refs)?;
        let scores = trainer.step_begin_update(token_ids, ops.as_ref())?;

        for eg_id in 0..pbeams.len() {
            if !pbeams[eg_id].is_done() {
                let mut rows: Vec<&[f32]> = Vec::with_capacity(p_indices[eg_id].len());
                for &r in &p_indices[eg_id] {
                    rows.push(scores.row(r).ok_or_else(|| {
                        SpacyError::Internal(String::from("beam pred score row out of bounds"))
                    })?);
                }
                pbeams[eg_id].advance(core.moves(), &golds[eg_id], &rows, false)?;
            }
            if !gbeams[eg_id].is_done() {
                let mut rows: Vec<&[f32]> = Vec::with_capacity(g_indices[eg_id].len());
                for &r in &g_indices[eg_id] {
                    rows.push(scores.row(r).ok_or_else(|| {
                        SpacyError::Internal(String::from("beam gold score row out of bounds"))
                    })?);
                }
                gbeams[eg_id].advance(core.moves(), &golds[eg_id], &rows, true)?;
            }
            if !dones[eg_id] {
                violns[eg_id].check_crf(&pbeams[eg_id], &gbeams[eg_id]);
                if pbeams[eg_id].is_done() && gbeams[eg_id].is_done() {
                    dones[eg_id] = true;
                }
            }
        }
        step_iter += 1;
    }

    // Build per-step gradients matching upstream `_beam_utils.pyx::get_gradient`.
    let mut histories: Vec<Vec<Vec<usize>>> = Vec::with_capacity(violns.len());
    let mut grad_weights: Vec<Vec<f64>> = Vec::with_capacity(violns.len());
    let mut nr_steps: Vec<usize> = Vec::with_capacity(violns.len());
    let mut max_nr_steps = 0usize;

    for v in &violns {
        if !v.p_hist.is_empty() {
            let mut h = v.p_hist.clone();
            h.extend(v.g_hist.iter().cloned());
            let mut dl: Vec<f64> = v.p_probs.iter().map(|&p| p * v.cost).collect();
            dl.extend(v.g_probs.iter().map(|&g| g * v.cost));
            let mut max_h = 0usize;
            for (w, hist) in dl.iter().zip(h.iter()) {
                if *w != 0.0 {
                    max_h = max_h.max(hist.len());
                }
            }
            max_nr_steps = max_nr_steps.max(max_h);
            nr_steps.push(max_h);
            histories.push(h);
            grad_weights.push(dl);
        } else {
            nr_steps.push(0);
            histories.push(Vec::new());
            grad_weights.push(Vec::new());
        }
    }

    let mut total_loss = 0.0_f64;
    if max_nr_steps > 0 {
        let active_steps = max_nr_steps.min(beam_maps.len());
        let mut step_grads: Vec<Vec<f32>> = (0..active_steps)
            .map(|s| vec![0.0_f32; step_state_counts[s] * n_moves])
            .collect();

        for (eg_id, (hists, wts)) in histories.iter().zip(grad_weights.iter()).enumerate() {
            for (&base_loss, hist) in wts.iter().zip(hists.iter()) {
                if !base_loss.is_finite() {
                    return Err(SpacyError::Tensor(format!(
                        "beam training produced non-finite gradient weight {base_loss}"
                    )));
                }
                if base_loss == 0.0 || hist.is_empty() {
                    continue;
                }
                let avg = base_loss / (hist.len() as f64);
                let adjusted =
                    base_loss + avg * ((nr_steps[eg_id].saturating_sub(hist.len())) as f64);
                let mut prefix: Vec<usize> = Vec::with_capacity(hist.len());
                for (step_idx, &clas) in hist.iter().enumerate() {
                    if step_idx >= active_steps {
                        break;
                    }
                    if let Some(&state_row) = beam_maps[step_idx].get(&(eg_id, prefix.clone())) {
                        step_grads[step_idx][state_row * n_moves + clas] += adjusted as f32;
                    }
                    prefix.push(clas);
                }
            }
        }

        for (step_idx, g_vec) in step_grads.into_iter().enumerate() {
            let nrows = step_state_counts[step_idx];
            if !g_vec.is_empty() {
                let sq_mean: f64 = g_vec
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / (g_vec.len() as f64);
                total_loss += sq_mean;
            }
            let mat = Floats2d::from_vec(nrows, n_moves, g_vec)?;
            trainer.record_step_grad_at(step_idx, mat)?;
        }
    }

    let _d_in = trainer.finish_steps(core.model_mut(), ops.as_ref())?;
    let name = core.name().to_string();
    accumulate_loss(losses, &name, total_loss)?;
    if let Some(opt) = sgd {
        finish_update_core(core.core_mut(), opt)?;
    }
    Ok(())
}

/// Shared `update` dispatch for `TransitionParserCore<T>` (greedy or `beam_update_prob` beam).
fn update_transition_core<T: FastOracleCosts>(
    core: &mut TransitionParserCore<T>,
    examples: &[Example],
    drop: f32,
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
) -> Result<()> {
    validate_dropout(drop)?;
    let name = core.name().to_string();
    let mut losses = losses;
    ensure_loss_key(losses.as_deref_mut(), &name);
    if examples.is_empty() {
        return Ok(());
    }
    let _n_moves = core.validate_ready_for_inference()?;
    core.model_mut().set_dropout_rate(f64::from(drop));

    let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
    let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());

    let use_beam = if core.beam_width() >= 2 && core.beam_update_prob() > 0.0 {
        let mut rng = Rng::seed_from_u64(seed ^ 0x517c_c1b7_2722_0a95);
        rng.next_f64_unit() < f64::from(core.beam_update_prob())
    } else {
        false
    };

    if use_beam {
        update_beam(core, examples, seed, sgd, losses)
    } else {
        update_greedy(core, examples, seed, sgd, losses)
    }
}

/// Shared `rehearse` implementation for `TransitionParserCore<T>` (`DQ-196`).
fn rehearse_transition_core<T: TransitionSystem>(
    core: &mut TransitionParserCore<T>,
    examples: &[Example],
    sgd: Option<&mut Optimizer>,
    losses: Option<&mut BTreeMap<String, f64>>,
) -> Result<()> {
    let name = core.name().to_string();
    let mut losses = losses;
    ensure_loss_key(losses.as_deref_mut(), &name);
    if examples.is_empty() {
        return Ok(());
    }
    let Some(tutor_model) = core.core().rehearsal_model().cloned() else {
        return Ok(());
    };
    let n_moves = core.validate_ready_for_inference()?;

    let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
    let mut active_states: Vec<StateClass> = Vec::new();
    let mut offset = 0usize;
    let mut max_doc_len = 0usize;
    for doc in &docs {
        max_doc_len = max_doc_len.max(doc.len());
        let st = core.moves().init_state(doc, offset);
        offset += doc.len();
        if !st.is_final() {
            active_states.push(st);
        }
    }
    if active_states.is_empty() {
        return Ok(());
    }

    let ops = core.core().ops_arc();
    let tutor = ParserStepModel::precompute(&tutor_model, &docs, ops.as_ref())?;
    core.model_mut().set_dropout_rate(0.0);
    let seed = derive_step_seed(None, &name, &docs, sgd.as_deref());
    let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(seed);
    let mut trainer = ParserStepTrainer::begin(core.model(), &docs, &ctx)?;

    let mut is_valid = vec![false; n_moves];
    let mut total_sq = 0.0_f64;
    let mut total_elems = 0usize;
    let max_steps = max_doc_len.saturating_mul(4) + 32;
    let mut n_steps = 0usize;

    while !active_states.is_empty() && n_steps < max_steps {
        let state_refs: Vec<&StateClass> = active_states.iter().collect();
        let token_ids = trainer.extract_token_ids(&state_refs)?;
        let targets = tutor.predict_token_ids(&token_ids, ops.as_ref())?;
        let guesses = trainer.step_begin_update(token_ids, ops.as_ref())?;

        let n_active = active_states.len();
        let scale = 1.0_f32 / (n_active as f32);
        let g_slice = guesses.as_slice()?;
        let t_slice = targets.as_slice()?;
        let mut d_vec = vec![0.0_f32; g_slice.len()];
        for i in 0..d_vec.len() {
            let d = (g_slice[i] - t_slice[i]) * scale;
            d_vec[i] = d;
            total_sq += f64::from(d) * f64::from(d);
        }
        total_elems += d_vec.len();
        let d_mat = Floats2d::from_vec(n_active, n_moves, d_vec)?;
        trainer.record_step_grad(d_mat)?;

        let mut valid_rows: Vec<Vec<bool>> = Vec::with_capacity(n_active);
        for st in &active_states {
            core.moves().set_valid(st, &mut is_valid)?;
            valid_rows.push(is_valid.clone());
        }
        let best_actions = ops.arg_max_if_true(&guesses, &valid_rows)?;
        for (i, action_opt) in best_actions.into_iter().enumerate() {
            match action_opt {
                Some(action_idx) => {
                    core.moves().transition(&mut active_states[i], action_idx)?;
                }
                None => active_states[i].force_final(),
            }
        }
        active_states.retain(|st| !st.is_final());
        n_steps += 1;
    }

    let _d_in = trainer.finish_steps(core.model_mut(), ops.as_ref())?;
    let avg_loss = if total_elems > 0 {
        total_sq / (total_elems as f64)
    } else {
        0.0
    };
    accumulate_loss(losses, &name, avg_loss)?;
    if let Some(opt) = sgd {
        finish_update_core(core.core_mut(), opt)?;
    }
    Ok(())
}

/// Shared `get_loss` helper evaluating single-step `cpu_log_loss` over initial states for
/// `(examples, Floats2d scores)` (`DQ-196`).
fn get_loss_transition_core<T: FastOracleCosts>(
    core: &TransitionParserCore<T>,
    examples: &[Example],
    scores: &ThincValue,
) -> Result<(f64, ThincValue)> {
    let n_moves = core.moves().n_moves();
    if n_moves == 0 {
        return Err(SpacyError::domain(
            "E924",
            format!(
                "Component '{}' has no transition moves registered (n_moves == 0).",
                core.name()
            ),
        ));
    }
    let score_mat = match scores {
        ThincValue::Floats2d(mat) => mat,
        other => {
            return Err(SpacyError::Tensor(format!(
                "TransitionParser::get_loss expected Floats2d scores, got {}",
                other.kind_name()
            )));
        }
    };
    if score_mat.nrows() != examples.len() || score_mat.ncols() != n_moves {
        return Err(SpacyError::Tensor(format!(
            "TransitionParser::get_loss shape {:?} != expected ({}, {n_moves})",
            score_mat.shape(),
            examples.len()
        )));
    }
    let golds = core.moves().init_gold_batch(examples)?;
    let mut is_valid = vec![false; n_moves];
    let mut costs = vec![0.0_f32; n_moves];
    let mut d_vec = vec![0.0_f32; examples.len() * n_moves];
    let mut loss = 0.0_f64;
    let mut offset = 0usize;

    for (i, (eg, gold)) in examples.iter().zip(golds.iter()).enumerate() {
        let st = core.moves().init_state(&eg.predicted, offset);
        offset += eg.predicted.len();
        if st.is_final() {
            continue;
        }
        core.moves()
            .fill_costs(&st, gold, &mut is_valid, &mut costs)?;
        let row = score_mat.row(i).ok_or_else(|| {
            SpacyError::Internal(String::from("transition get_loss score row out of bounds"))
        })?;
        let grad_row = &mut d_vec[i * n_moves..(i + 1) * n_moves];
        cpu_log_loss(row, &costs, &is_valid, grad_row)?;
        for &g in grad_row.iter() {
            loss += f64::from(g) * f64::from(g);
        }
    }
    let loss = validate_finite_loss(loss, core.name())?;
    Ok((
        loss,
        ThincValue::Floats2d(Floats2d::from_vec(examples.len(), n_moves, d_vec)?),
    ))
}

// =============================================================================
// DependencyParser
// =============================================================================

impl ScorablePipe for DependencyParser {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let mut out = score_deps(examples, "dep", &["p", "punct"])?;
        out.extend(score_sents(examples)?);
        Ok(out)
    }
}

impl TrainableComponent for DependencyParser {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.name()
                ),
            ));
        }
        let min_freq = self.core().min_action_freq();
        let learn_tokens = self.core().learn_tokens();
        let mut actions = arc_eager_get_actions(examples, min_freq, learn_tokens)?;

        // Merge any pre-existing moves already added on self.moves() (upstream parity).
        for (&action, label_map) in self.moves().labels_by_action() {
            let entry = actions.entry(action).or_default();
            for (lbl, &freq) in label_map {
                entry.entry(lbl.clone()).or_insert(freq);
            }
        }
        self.moves_mut().initialize_actions(&actions)?;
        initialize_transition_model_with_samples(self.core_mut(), examples, seed)
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        let _n_moves = self.core().validate_ready_for_inference()?;
        self.core_mut().core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        update_transition_core(self.core_mut(), examples, drop, sgd, losses)
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        rehearse_transition_core(self.core_mut(), examples, sgd, losses)
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        get_loss_transition_core(self.core(), examples, scores)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut().core_mut(), sgd)
    }
}

// =============================================================================
// EntityRecognizer
// =============================================================================

impl ScorablePipe for EntityRecognizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        get_ner_prf(examples)
    }
}

impl TrainableComponent for EntityRecognizer {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.name()
                ),
            ));
        }
        let min_freq = self.core().min_action_freq();
        let mut actions = biluo_get_actions(examples, min_freq)?;

        for (&action, label_map) in self.moves().labels_by_action() {
            let entry = actions.entry(action).or_default();
            for (lbl, &freq) in label_map {
                entry.entry(lbl.clone()).or_insert(freq);
            }
        }
        self.moves_mut().initialize_actions(&actions)?;
        initialize_transition_model_with_samples(self.core_mut(), examples, seed)
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        let _n_moves = self.core().validate_ready_for_inference()?;
        self.core_mut().core_mut().snapshot_rehearsal_model();
        Ok(())
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        update_transition_core(self.core_mut(), examples, drop, sgd, losses)
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        rehearse_transition_core(self.core_mut(), examples, sgd, losses)
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        get_loss_transition_core(self.core(), examples, scores)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(self.core_mut().core_mut(), sgd)
    }
}
