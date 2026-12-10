//! Pure safe Rust transition-based parsing and NER core engine (`DQ-142`~`DQ-144`).
//!
//! Organizes owned state storage ([`StateClass`]), object-safe [`TransitionSystem`],
//! [`ArcEager`] dependency transitions, [`BiluoPushDown`] NER transitions,
//! pseudo-projective [`nonproj`] postprocessing, and greedy/beam ([`beam_decode_batch`]) decoding.

pub mod arc_eager;
pub mod beam;
pub mod ner;
pub mod nonproj;
pub mod stateclass;
pub mod transition_system;

pub use arc_eager::{
    ARC_EAGER_ACTION_TYPES, ARC_EAGER_DEFAULT_FEATURES, ARC_EAGER_MOVE_NAMES, ArcEager, BREAK,
    LEFT, REDUCE, RIGHT, SHIFT,
};
pub use beam::{BeamCandidate, BeamConfig, BeamState, beam_decode_batch, greedy_decode_batch};
pub use ner::{
    BEGIN, BILUO_ACTION_TYPES, BILUO_DEFAULT_FEATURES, BILUO_MOVE_NAMES, BiluoPushDown, IN, LAST,
    MISSING, OUT, UNIT,
};
pub use nonproj::{DELIMITER, decompose, deprojectivize, is_decorated};
pub use stateclass::{ArcRecord, ForbiddenSpan, StateClass, StateSpan, TokenSnapshot};
pub use transition_system::{
    MovesCfg, Transition, TransitionSystem, ordered_actions_from_label_freqs,
};

// DD:DQ-142 — Expose owned StateClass and parser_internals module hierarchy.
// DD:DQ-143 — Expose object-safe TransitionSystem, ArcEager, and BiluoPushDown.
// DD:DQ-144 — Expose in-place greedy decoding and deterministic BeamSearch (BeamConfig).

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use spacy_core::tokens::doc::{Doc, SetEntsDefault};
    use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
    use spacy_core::vocab::Vocab;
    use spacy_tensor::{CpuOps, Floats2d};

    use super::*;

    #[test]
    fn stateclass_context_features_match_upstream_including_13_slot_override() {
        let vocab = Arc::new(Vocab::new());
        let doc = Doc::from_words(vocab, &["a", "b", "c", "d", "e"], None).unwrap();
        let mut st = StateClass::from_doc_with_options(&doc, 10, None);
        // Push 0, 1, 2 onto stack -> stack top S0=2, S1=1, S2=0; buffer B0=3, B1=4
        st.push();
        st.push();
        st.push();
        // Add left/right arcs: S0(2) left children 0,1 (most recent = 1, 2nd = 0); right children 3,4
        st.add_arc(2, 0, 11);
        st.add_arc(2, 1, 12);
        st.add_arc(2, 3, 13);
        st.add_arc(2, 4, 14);
        st.add_arc(3, 1, 15); // moves child 1 from head 2 to head 3 (left child of B0=3)

        let mut f8 = [0_i32; 8];
        st.set_context_tokens(8, &mut f8).unwrap();
        // B0=3, B1=4, S0=2, S1=1, S2=0, L(B0,1)=1, L(S0,1)=0, R(S0,1)=4 -> +10 offset
        assert_eq!(f8, [13, 14, 12, 11, 10, 11, 10, 14]);

        let mut f13 = [0_i32; 13];
        st.set_context_tokens(13, &mut f13).unwrap();
        // Upstream `_state.pxd`: slot 6 is R(S0, 1) = 4 (+10 = 14), slot 7 is L(B0, 1) = 1 (+10 = 11), slot 8 is R(S0, 2) = 3 (+10 = 13)
        assert_eq!(f13, [13, 14, 12, 11, 10, 10, 14, 11, 13, -1, -1, -1, -1]);

        // NER 3-slot and 6-slot features with open entity
        let mut ner_st = StateClass::from_doc(&doc);
        ner_st.open_ent(100);
        ner_st.push();
        ner_st.pop();
        ner_st.push();
        ner_st.pop();
        let mut f3 = [0_i32; 3];
        ner_st.set_context_tokens(3, &mut f3).unwrap();
        assert_eq!(f3, [2, 0, 1]);
        let mut f6 = [0_i32; 6];
        ner_st.set_context_tokens(6, &mut f6).unwrap();
        assert_eq!(f6, [2, 0, 1, -1, -1, -1]);
    }

    #[test]
    fn arc_eager_transitions_preset_sent_starts_deprojectivize_and_moves_roundtrip() {
        let vocab = Arc::new(Vocab::new());
        let mut moves = ArcEager::new(Arc::clone(vocab.strings())).unwrap();
        moves
            .initialize_with_labels(&["nsubj", "dobj"], false)
            .unwrap();
        assert!(moves.n_moves() >= 7);

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Dogs", "chase", "cats", "Birds", "fly"],
            None,
        )
        .unwrap();
        // Preset sentence boundary at token 3 ("Birds")
        doc.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc.token_mut(1)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        doc.token_mut(2)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        doc.token_mut(3)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc.token_mut(4)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();

        let mut st = moves.init_state(&doc, 0);
        let idx_of = |name: &str| moves.move_names().iter().position(|n| n == name).unwrap();
        // S(0), L-nsubj(1->0), R-dobj(1->2), D(pop 2), D(pop 1 -> stack empty; B0=3 is sent_start!),
        // S(3), L-nsubj(4->3), D(pop 4 -> final)
        moves.transition(&mut st, idx_of("S")).unwrap();
        moves.transition(&mut st, idx_of("L-nsubj")).unwrap();
        moves.transition(&mut st, idx_of("S")).unwrap();
        moves.transition(&mut st, idx_of("R-dobj")).unwrap();
        // At this point B0=3 is preset sent_start: LEFT/RIGHT/SHIFT must all be invalid!
        let mut valid = vec![false; moves.n_moves()];
        moves.set_valid(&st, &mut valid).unwrap();
        assert!(!valid[idx_of("S")]);
        assert!(!valid[idx_of("L-nsubj")]);
        assert!(!valid[idx_of("R-dobj")]);
        assert!(valid[idx_of("D")]);
        // Invalid transition rejected with E170
        assert_eq!(
            moves
                .transition(&mut st, idx_of("R-dobj"))
                .unwrap_err()
                .code(),
            Some("E170")
        );

        moves.transition(&mut st, idx_of("D")).unwrap(); // pop 2
        moves.transition(&mut st, idx_of("D")).unwrap(); // pop 1
        moves.transition(&mut st, idx_of("S")).unwrap(); // push 3 (stack empty -> allowed)
        moves.transition(&mut st, idx_of("L-nsubj")).unwrap(); // 4 -> 3
        moves.transition(&mut st, idx_of("S")).unwrap(); // push 4
        moves.transition(&mut st, idx_of("D")).unwrap(); // pop 4
        assert!(st.is_final());

        moves.set_annotations(&st, &mut doc).unwrap();
        assert_eq!(doc.get(0).unwrap().head().i(), 1);
        assert_eq!(doc.get(0).unwrap().dep_().unwrap().as_ref(), "nsubj");
        assert_eq!(doc.get(1).unwrap().dep_().unwrap().as_ref(), "ROOT");
        assert_eq!(doc.get(2).unwrap().head().i(), 1);
        assert_eq!(doc.get(3).unwrap().head().i(), 4);
        assert_eq!(doc.get(4).unwrap().dep_().unwrap().as_ref(), "ROOT");
        let sents = doc.sents().unwrap();
        assert_eq!(sents.len(), 2);
        assert_eq!(sents[0].text(), "Dogs chase cats");
        assert_eq!(sents[1].text(), "Birds fly");

        // Moves serialization roundtrip preserves exact action ordering
        let bytes = moves.to_bytes(&["strings"]).unwrap();
        let mut restored = ArcEager::new(Arc::clone(vocab.strings())).unwrap();
        restored.from_bytes(&bytes, &["strings"]).unwrap();
        assert_eq!(restored.move_names(), moves.move_names());
    }

    #[test]
    fn biluo_pushdown_preset_ents_forbidden_spans_and_beam_determinism() {
        let vocab = Arc::new(Vocab::new());
        let mut moves = BiluoPushDown::new(Arc::clone(vocab.strings()));
        moves.set_neg_key(Some(String::from("incorrect")));
        moves.initialize_with_labels(&["ORG", "GPE"]).unwrap();
        // Internal U- must be hidden from move_names
        assert!(!moves.move_names().contains(&String::from("U-")));
        assert_eq!(moves.labels(), vec!["GPE", "ORG"]);

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Apple", "visited", "New", "York"],
            None,
        )
        .unwrap();
        // Preset entity on "New York" (2..4) as GPE
        let gpe = vocab.strings().add("GPE").unwrap();
        let org = vocab.strings().add("ORG").unwrap();
        doc.set_ents(
            &[SpanRecord::with_label(2, 4, gpe)],
            SetEntsDefault::Missing,
        )
        .unwrap();
        // Forbidden span on "Apple" (0..1) as ORG via incorrect_spans_key
        doc.set_span_group(
            "incorrect",
            SpanGroup::with_spans("incorrect", vec![SpanRecord::with_label(0, 1, org)]),
        )
        .unwrap();

        let st = moves.init_state(&doc, 0);
        let mut valid = vec![false; moves.n_moves()];
        moves.set_valid(&st, &mut valid).unwrap();
        let u_org = moves
            .transitions()
            .iter()
            .position(|t| t.move_id == UNIT && t.label == org)
            .unwrap();
        let u_gpe = moves
            .transitions()
            .iter()
            .position(|t| t.move_id == UNIT && t.label == gpe)
            .unwrap();
        // U-ORG on token 0 is blocked by incorrect_spans_key, while U-GPE and O remain valid
        assert!(!valid[u_org]);
        assert!(valid[u_gpe]);

        // Beam search with invalid config rejected
        assert!(BeamConfig::new(0, 0.0).is_err());
        assert!(BeamConfig::new(4, -0.1).is_err());
        assert!(BeamConfig::new(4, f32::NAN).is_err());

        // Deterministic beam search with density pruning produces identical results across runs
        let cfg = BeamConfig::new(4, 0.01).unwrap();
        let n_moves = moves.n_moves();
        let run = || {
            let init = vec![moves.init_state(&doc, 0)];
            beam_decode_batch(&moves, init, cfg, |active| {
                let mut data = Vec::with_capacity(active.len() * n_moves);
                for st_ref in active {
                    for c in 0..n_moves {
                        let base = if c == u_org { 10.0 } else { (c as f32) * 0.1 };
                        data.push(base + (st_ref.b_i() as f32) * 0.01);
                    }
                }
                Floats2d::from_vec(active.len(), n_moves, data)
            })
            .unwrap()
        };
        let b1 = run();
        let b2 = run();
        assert_eq!(b1[0].candidates[0].history, b2[0].candidates[0].history);

        let mut out_doc = doc.clone();
        moves
            .set_annotations(b1[0].best_state().unwrap(), &mut out_doc)
            .unwrap();
        // Preset GPE "New York" must be preserved, and "Apple" must NOT be ORG
        let ents = out_doc.ents();
        assert!(
            ents.iter()
                .any(|e| e.text() == "New York" && e.label() == gpe)
        );
        assert!(!ents.iter().any(|e| e.text() == "Apple" && e.label() == org));

        // Greedy decoding deadlock escape when no moves match
        let ops = CpuOps::deterministic();
        let mut greedy_states = vec![moves.init_state(&doc, 0)];
        greedy_decode_batch(&moves, &mut greedy_states, &ops, |active| {
            Floats2d::zeros(active.len(), n_moves)
        })
        .unwrap();
        assert!(greedy_states[0].is_final());

        // Verify upstream moves JSON ordering (freq desc, label desc, freq < 0 after freq >= 0)
        let mut freq_map: BTreeMap<u8, BTreeMap<String, i64>> = BTreeMap::new();
        freq_map.insert(
            BEGIN,
            BTreeMap::from([
                (String::from("A"), 5),
                (String::from("B"), 5),
                (String::from("C"), 10),
                (String::from("NEW"), -1),
            ]),
        );
        let ordered = ordered_actions_from_label_freqs(&freq_map);
        let names: Vec<&str> = ordered.iter().map(|(_, s, _)| s.as_str()).collect();
        assert_eq!(names, vec!["C", "B", "A", "NEW"]);
    }
}
