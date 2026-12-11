//! Owned, `Send + Sync` dynamic oracle gold states and [`crate::traits::TransitionOracle`]
//! implementations for [`spacy_ml::parser_internals::ArcEager`] and
//! [`spacy_ml::parser_internals::BiluoPushDown`] (`DQ-195`).

pub mod arc_eager;
pub mod ner;

pub use arc_eager::{
    ArcEagerGoldState, arc_eager_aligned_sent_starts, arc_eager_get_actions, arc_eager_has_gold,
    set_arc_eager_costs,
};
pub use ner::{
    BiluoGoldState, ForbiddenSpan, GoldNerToken, biluo_get_actions, biluo_has_gold, set_biluo_costs,
};

// DD:DQ-195 — Provide owned Send + Sync GoldState variants and TransitionOracle implementations without raw pointers or Doc lifetime borrows.

/// Cost assigned to invalid or unexecutable actions in dynamic oracles (matching upstream `9000`).
pub const INVALID_ACTION_COST: f32 = 9000.0;

/// Unified owned, `Send + Sync` gold state enum covering both dependency parsing and NER oracles (`DQ-195`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoldState {
    /// Compiled gold state for [`spacy_ml::parser_internals::ArcEager`] dependency parsing.
    ArcEager(ArcEagerGoldState),
    /// Compiled gold state for [`spacy_ml::parser_internals::BiluoPushDown`] NER.
    Biluo(BiluoGoldState),
}
