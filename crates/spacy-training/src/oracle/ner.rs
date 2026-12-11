//! Owned `Send + Sync` dynamic oracle ([`BiluoGoldState`]) and [`TransitionOracle`]
//! implementation for [`BiluoPushDown`] (`DQ-195`).

use std::collections::{BTreeMap, BTreeSet};

use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::parser_internals::ner::{BEGIN, IN, LAST, MISSING, OUT, UNIT};
use spacy_ml::parser_internals::{BiluoPushDown, StateClass, TransitionSystem};

use crate::example::Example;
use crate::iob_utils::split_biluo_label;
use crate::oracle::INVALID_ACTION_COST;
use crate::traits::TransitionOracle;

// DD:DQ-195 — Implement BiluoPushDown dynamic oracle supporting aligned BILUO tags, missing "-", preset entities, and incorrect_spans_key forbidden spans (E868/E869).

/// Compiled per-token gold BILUO move and interned entity label (`DQ-195`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoldNerToken {
    /// BILUO action ID (`MISSING`, `BEGIN`, `IN`, `LAST`, `UNIT`, `OUT`).
    pub move_id: u8,
    /// Interned entity label hash (`0` for `MISSING`/`OUT`).
    pub label: HashId,
}

/// Owned forbidden entity span from `incorrect_spans_key` (`DQ-195`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ForbiddenSpan {
    /// Start token index in predicted `Doc` (inclusive).
    pub start: usize,
    /// End token index in predicted `Doc` (exclusive).
    pub end: usize,
    /// Interned entity label hash.
    pub label: HashId,
}

/// Fully owned, `Send + Sync` compiled gold NER state for one document (`DQ-195`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BiluoGoldState {
    /// Per-token gold BILUO moves aligned to `example.predicted`.
    pub ner: Vec<GoldNerToken>,
    /// Aligned known-incorrect spans from `incorrect_spans_key`, if configured.
    pub negs: Vec<ForbiddenSpan>,
}

impl BiluoGoldState {
    /// Compile a [`BiluoGoldState`] from an [`Example`] using `moves` (`DQ-195`).
    pub fn from_example(moves: &BiluoPushDown, example: &Example) -> Result<Self> {
        let (ner_ents, ner_tags) = example.get_aligned_ents_and_ner();
        let mut ner = Vec::with_capacity(ner_tags.len());
        for tag_opt in ner_tags {
            let tok = parse_biluo_tag(moves, tag_opt.as_deref())?;
            ner.push(tok);
        }

        let mut negs = Vec::new();
        if let Some(neg_key) = moves.neg_key()
            && let Some(neg_group) = example.reference.span_group(neg_key)
        {
            let aligned_negs = example.get_aligned_spans_y2x(neg_group.records(), true);
            let mut neg_triples: BTreeSet<(usize, usize, HashId)> = BTreeSet::new();
            for rec in aligned_negs {
                // Re-intern label into moves.strings() in case reference vocab differs.
                let label_id = if rec.label == 0 {
                    0
                } else {
                    let s = example.reference.vocab().strings().get(rec.label)?;
                    moves.strings().add(s.as_ref())?
                };
                neg_triples.insert((rec.start, rec.end, label_id));
                negs.push(ForbiddenSpan {
                    start: rec.start,
                    end: rec.end,
                    label: label_id,
                });
            }
            // Reject conflicting positive and negative spans (`E868`, matching upstream ner.pyx).
            for pos in &ner_ents {
                let pos_label = if pos.label == 0 {
                    0
                } else {
                    let s = example.reference.vocab().strings().get(pos.label)?;
                    moves.strings().add(s.as_ref())?
                };
                if neg_triples.contains(&(pos.start, pos.end, pos_label)) {
                    return Err(SpacyError::domain(
                        "E868",
                        format!(
                            "Conflicting positive and negative entity span ({}, {}, label={pos_label}) in incorrect_spans_key '{neg_key}'.",
                            pos.start, pos.end
                        ),
                    ));
                }
            }
        }

        Ok(Self { ner, negs })
    }
}

fn parse_biluo_tag(moves: &BiluoPushDown, tag: Option<&str>) -> Result<GoldNerToken> {
    match tag {
        None | Some("") | Some("-") => Ok(GoldNerToken {
            move_id: MISSING,
            label: 0,
        }),
        Some("O") => Ok(GoldNerToken {
            move_id: OUT,
            label: 0,
        }),
        Some(raw) => {
            let (prefix, label_str) = split_biluo_label(raw);
            if label_str.starts_with('!') {
                return Err(SpacyError::domain(
                    "E869",
                    format!("Deprecated negative entity prefix '!' is not supported in '{raw}'."),
                ));
            }
            let move_id = match prefix {
                "B" => BEGIN,
                "I" => IN,
                "L" => LAST,
                "U" => UNIT,
                "O" => OUT,
                "M" | "-" => MISSING,
                other => {
                    return Err(SpacyError::domain(
                        "E022",
                        format!("Unknown BILUO move prefix '{other}' in tag '{raw}'."),
                    ));
                }
            };
            let label = if label_str.is_empty() || move_id == OUT || move_id == MISSING {
                0
            } else {
                moves.strings().add(label_str)?
            };
            Ok(GoldNerToken { move_id, label })
        }
    }
}

/// Return `true` if `example.reference` carries any gold entity or `incorrect_spans_key` annotation.
#[must_use]
pub fn biluo_has_gold(moves: &BiluoPushDown, example: &Example) -> bool {
    if example.reference.is_empty() {
        return false;
    }
    if let Some(neg_key) = moves.neg_key()
        && let Some(group) = example.reference.span_group(neg_key)
        && !group.is_empty()
    {
        return true;
    }
    example.reference.iter().any(|tok| tok.ent_iob() != 0)
}

/// Collect `BiluoPushDown` action frequency table from `examples`, matching upstream
/// `BiluoPushDown.get_actions` (`DQ-195`, `DQ-196`).
pub fn biluo_get_actions(
    examples: &[Example],
    min_freq: usize,
) -> Result<BTreeMap<u8, BTreeMap<String, i64>>> {
    let mut actions: BTreeMap<u8, BTreeMap<String, i64>> = BTreeMap::new();
    actions.entry(OUT).or_default().insert(String::new(), 1);
    actions.entry(UNIT).or_default().insert(String::new(), 1);

    for eg in examples {
        for tok in eg.reference.iter() {
            if tok.ent_type() != 0 {
                let etype = tok.ent_type_()?;
                let s = etype.as_ref();
                if !s.is_empty() {
                    for &act in &[BEGIN, IN, LAST, UNIT] {
                        *actions
                            .entry(act)
                            .or_default()
                            .entry(s.to_string())
                            .or_insert(0) += 1;
                    }
                }
            }
        }
    }

    if min_freq > 1 {
        let min_i64 = min_freq as i64;
        for (act, freqs) in &mut actions {
            if *act == OUT {
                continue;
            }
            freqs.retain(|lbl, freq| lbl.is_empty() || *freq >= min_i64);
        }
    }

    actions
        .entry(OUT)
        .or_default()
        .entry(String::new())
        .or_insert(1);
    actions
        .entry(UNIT)
        .or_default()
        .entry(String::new())
        .or_insert(1);
    Ok(actions)
}

#[inline]
fn entity_is_sunk(state: &StateClass, gold: &BiluoGoldState) -> bool {
    if !state.entity_is_open() {
        return false;
    }
    let Some(ent) = state.last_ent() else {
        return false;
    };
    let Some(gold_tok) = gold.ner.get(ent.start) else {
        return true;
    };
    (gold_tok.move_id != BEGIN && gold_tok.move_id != UNIT) || gold_tok.label != ent.label
}

fn biluo_action_cost(state: &StateClass, gold: &BiluoGoldState, move_id: u8, label: HashId) -> f32 {
    let b0 = state.buffer_at(0);
    let Ok(u_b0) = usize::try_from(b0) else {
        return INVALID_ACTION_COST;
    };
    let Some(g_tok) = gold.ner.get(u_b0) else {
        return INVALID_ACTION_COST;
    };
    let g_act = g_tok.move_id;
    let g_tag = g_tok.label;

    match move_id {
        MISSING => INVALID_ACTION_COST,
        BEGIN => {
            let mut cost = match g_act {
                MISSING => 0_i32,
                BEGIN => i32::from(label != g_tag),
                _ => 1_i32,
            };
            if state.buffer_length() < 3
                && gold
                    .negs
                    .iter()
                    .any(|span| span.label == label && span.start == u_b0)
            {
                cost += 1;
            }
            cost as f32
        }
        IN => {
            let b1 = state.buffer_at(1);
            let next_act = usize::try_from(b1)
                .ok()
                .and_then(|u| gold.ner.get(u))
                .map_or(OUT, |t| t.move_id);
            let sunk = entity_is_sunk(state, gold);
            let cost = match g_act {
                MISSING | BEGIN | IN => 0_i32,
                LAST => i32::from(!(sunk && (next_act == OUT || next_act == MISSING))),
                OUT => i32::from(!(next_act == OUT || next_act == MISSING)),
                UNIT => i32::from(next_act != OUT),
                _ => 1_i32,
            };
            cost as f32
        }
        LAST => {
            let mut cost = match g_act {
                MISSING | BEGIN | LAST | OUT | UNIT => 0_i32,
                IN => i32::from(!entity_is_sunk(state, gold)),
                _ => 1_i32,
            };
            if let Some(ent) = state.last_ent()
                && gold.negs.iter().any(|span| {
                    span.label == label && span.end == u_b0 + 1 && span.start == ent.start
                })
            {
                cost += 1;
            }
            cost as f32
        }
        UNIT => {
            let mut cost = match g_act {
                MISSING => 0_i32,
                UNIT => i32::from(label != g_tag),
                _ => 1_i32,
            };
            if gold
                .negs
                .iter()
                .any(|span| span.label == label && span.start == u_b0 && span.end == u_b0 + 1)
            {
                cost += 1;
            }
            cost as f32
        }
        OUT => {
            let cost = match g_act {
                MISSING | IN | LAST | OUT => 0_i32,
                BEGIN | UNIT => 1_i32,
                _ => 1_i32,
            };
            cost as f32
        }
        _ => INVALID_ACTION_COST,
    }
}

/// Fill `is_valid` and `costs` for all transitions of `moves` (`DQ-195`).
pub fn set_biluo_costs(
    moves: &BiluoPushDown,
    state: &StateClass,
    gold: &BiluoGoldState,
    is_valid: &mut [bool],
    costs: &mut [f32],
) -> Result<()> {
    let n_moves = moves.n_moves();
    if is_valid.len() != n_moves || costs.len() != n_moves {
        return Err(SpacyError::InvalidInput(format!(
            "set_biluo_costs buffer length mismatch: is_valid={}, costs={}, n_moves={n_moves}",
            is_valid.len(),
            costs.len()
        )));
    }
    moves.set_valid(state, is_valid)?;
    for (idx, t) in moves.transitions().iter().enumerate() {
        if is_valid[idx] {
            costs[idx] = biluo_action_cost(state, gold, t.move_id, t.label);
        } else {
            costs[idx] = INVALID_ACTION_COST;
        }
    }
    Ok(())
}

impl TransitionOracle for BiluoPushDown {
    type GoldState = BiluoGoldState;

    fn preprocess_gold(&self, example: &Example) -> Result<Option<Example>> {
        if biluo_has_gold(self, example) {
            Ok(Some(example.clone()))
        } else {
            Ok(None)
        }
    }

    fn init_gold_batch(&self, examples: &[Example]) -> Result<Vec<Self::GoldState>> {
        let mut out = Vec::with_capacity(examples.len());
        for eg in examples {
            out.push(BiluoGoldState::from_example(self, eg)?);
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
                    "BiluoPushDown::get_cost action index {action_idx} out of bounds (n_moves={}).",
                    self.n_moves()
                ),
            ));
        };
        if !self.is_action_valid(state, t.move_id, t.label) {
            return Ok(INVALID_ACTION_COST);
        }
        Ok(biluo_action_cost(state, gold, t.move_id, t.label))
    }
}
