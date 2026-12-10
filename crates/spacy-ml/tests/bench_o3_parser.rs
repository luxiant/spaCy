//! Dependency-free `O-3` release benchmarks measuring pure state-transition throughput,
//! long-document latency, and `BeamSearch` cloning overhead relative to full neural
//! `DependencyParser` inference (`DQ-145`, `O-3`).
//!
//! Run with:
//! `cargo test -p spacy-ml --test bench_o3_parser --release -- --ignored --nocapture`

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::ConfigSection;
use spacy_language::pipeline::Pipe;
use spacy_ml::models::{build_hash_embed_cnn_tok2vec, build_tb_parser_model};
use spacy_ml::parser_internals::{
    ArcEager, BeamConfig, BiluoPushDown, StateClass, TransitionSystem, beam_decode_batch,
    greedy_decode_batch,
};
use spacy_ml::pipeline::{DependencyParser, TrainablePipe, TransitionParserOptions};
use spacy_tensor::{CpuOps, Floats2d};

// DD:DQ-145 — Measure 3 dependency-free release benchmarks to decide O-3 (external arena allocator).

fn make_words(n: usize) -> Vec<String> {
    const VOCAB_SAMPLE: [&str; 16] = [
        "The", "quick", "brown", "fox", "jumps", "over", "lazy", "dogs", "in", "quiet", "green",
        "valleys", "every", "bright", "spring", "morning",
    ];
    (0..n)
        .map(|i| VOCAB_SAMPLE[i % VOCAB_SAMPLE.len()].to_string())
        .collect()
}

fn make_docs(vocab: &Arc<Vocab>, n_docs: usize, doc_len: usize) -> Vec<Doc> {
    let words = make_words(doc_len);
    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let template = Doc::from_words(Arc::clone(vocab), &word_refs, None).unwrap();
    vec![template; n_docs]
}

fn make_arc_eager(vocab: &Arc<Vocab>) -> ArcEager {
    let mut ae = ArcEager::new(Arc::clone(vocab.strings())).unwrap();
    ae.initialize_with_labels(
        &[
            "nsubj", "dobj", "det", "amod", "prep", "pobj", "advmod", "aux", "conj", "cc", "punct",
            "compound", "nmod", "attr", "acomp",
        ],
        false,
    )
    .unwrap();
    ae
}

fn make_biluo(vocab: &Arc<Vocab>) -> BiluoPushDown {
    let mut bp = BiluoPushDown::new(Arc::clone(vocab.strings()));
    bp.initialize_with_labels(&[
        "PERSON", "ORG", "GPE", "LOC", "DATE", "TIME", "MONEY", "CARDINAL",
    ])
    .unwrap();
    bp
}

/// Scenario 1 (`DQ-145`): 10,000 documents of 20 tokens (200,000 tokens) pure greedy
/// state-transition throughput (`ArcEager` and `BiluoPushDown`).
#[test]
#[ignore = "O-3 release benchmark; run with --release -- --ignored --nocapture"]
fn bench_o3_scenario1_greedy_20tok_x_10000() {
    let vocab = Arc::new(Vocab::new());
    let n_docs = 10_000usize;
    let doc_len = 20usize;
    let total_tokens = n_docs * doc_len;
    let docs = make_docs(&vocab, n_docs, doc_len);

    // --- ArcEager pure state transitions ---
    let ae = make_arc_eager(&vocab);
    let n_ae = ae.n_moves();
    let mut valid_ae = vec![false; n_ae];
    let mut feats_ae = [0_i32; 8];
    let mut ae_steps = 0usize;
    let mut ae_arcs = 0usize;

    let t0 = Instant::now();
    for doc in &docs {
        let mut st: StateClass = ae.init_state(doc, 0);
        while !st.is_final() {
            ae.extract_features(&st, 8, &mut feats_ae).unwrap();
            black_box(&feats_ae);
            ae.set_valid(&st, &mut valid_ae).unwrap();
            let chosen = valid_ae.iter().position(|&v| v);
            match chosen {
                Some(idx) => {
                    ae.transition(&mut st, idx).unwrap();
                }
                None => st.force_final(),
            }
            ae_steps += 1;
        }
        ae.finalize_state(&mut st);
        ae_arcs += st.arcs().len();
    }
    let ae_elapsed = t0.elapsed();
    let ae_secs = ae_elapsed.as_secs_f64();
    let ae_tok_per_sec = (total_tokens as f64) / ae_secs;
    let ae_steps_per_sec = (ae_steps as f64) / ae_secs;
    black_box(ae_arcs);

    // --- BiluoPushDown pure state transitions ---
    let bp = make_biluo(&vocab);
    let n_bp = bp.n_moves();
    let mut valid_bp = vec![false; n_bp];
    let mut feats_bp = [0_i32; 3];
    let mut bp_steps = 0usize;
    let mut bp_ents = 0usize;

    let t1 = Instant::now();
    for doc in &docs {
        let mut st: StateClass = bp.init_state(doc, 0);
        while !st.is_final() {
            bp.extract_features(&st, 3, &mut feats_bp).unwrap();
            black_box(&feats_bp);
            bp.set_valid(&st, &mut valid_bp).unwrap();
            let chosen = valid_bp.iter().position(|&v| v);
            match chosen {
                Some(idx) => {
                    bp.transition(&mut st, idx).unwrap();
                }
                None => st.force_final(),
            }
            bp_steps += 1;
        }
        bp.finalize_state(&mut st);
        bp_ents += st.ents().len();
    }
    let bp_elapsed = t1.elapsed();
    let bp_secs = bp_elapsed.as_secs_f64();
    let bp_tok_per_sec = (total_tokens as f64) / bp_secs;
    let bp_steps_per_sec = (bp_steps as f64) / bp_secs;
    black_box(bp_ents);

    println!(
        "[O-3 Scenario 1 | ArcEager greedy 10,000 x 20 tok = {total_tokens} tok] elapsed={:.3} ms | steps={ae_steps} | {:.2} M tok/s | {:.2} M steps/s",
        ae_secs * 1e3,
        ae_tok_per_sec / 1e6,
        ae_steps_per_sec / 1e6,
    );
    println!(
        "[O-3 Scenario 1 | BiluoPushDown greedy 10,000 x 20 tok = {total_tokens} tok] elapsed={:.3} ms | steps={bp_steps} | {:.2} M tok/s | {:.2} M steps/s",
        bp_secs * 1e3,
        bp_tok_per_sec / 1e6,
        bp_steps_per_sec / 1e6,
    );
}

/// Scenario 2 (`DQ-145`): 200 long documents of 500 tokens (100,000 tokens) `ArcEager`
/// state-transition and context feature extraction latency.
#[test]
#[ignore = "O-3 release benchmark; run with --release -- --ignored --nocapture"]
fn bench_o3_scenario2_long_doc_500tok_x_200() {
    let vocab = Arc::new(Vocab::new());
    let n_docs = 200usize;
    let doc_len = 500usize;
    let total_tokens = n_docs * doc_len;
    let docs = make_docs(&vocab, n_docs, doc_len);

    let ae = make_arc_eager(&vocab);
    let n_ae = ae.n_moves();
    let mut valid = vec![false; n_ae];
    let mut feats13 = [0_i32; 13];
    let mut total_steps = 0usize;
    let mut checksum = 0_i64;

    let t0 = Instant::now();
    for doc in &docs {
        let mut st = ae.init_state(doc, 0);
        while !st.is_final() {
            ae.extract_features(&st, 13, &mut feats13).unwrap();
            checksum += i64::from(feats13[0]);
            ae.set_valid(&st, &mut valid).unwrap();
            // Alternate between first and last valid action to exercise arcs + stack depth
            let chosen = if total_steps.is_multiple_of(2) {
                valid.iter().position(|&v| v)
            } else {
                valid.iter().rposition(|&v| v)
            };
            match chosen {
                Some(idx) => ae.transition(&mut st, idx).unwrap(),
                None => st.force_final(),
            }
            total_steps += 1;
        }
        ae.finalize_state(&mut st);
    }
    let elapsed = t0.elapsed();
    let secs = elapsed.as_secs_f64();
    black_box(checksum);

    println!(
        "[O-3 Scenario 2 | ArcEager long-doc 200 x 500 tok = {total_tokens} tok (13 feats)] elapsed={:.3} ms | {:.2} us/doc | steps={total_steps} | {:.2} M tok/s",
        secs * 1e3,
        (secs * 1e6) / (n_docs as f64),
        (total_tokens as f64) / secs / 1e6,
    );
}

/// Scenario 3 (`DQ-145`): 1,000 documents of 20 tokens (20,000 tokens) comparing pure
/// greedy & `BeamSearch` (`width = 4`, `16`) state transition / cloning overhead against
/// full neural `DependencyParser` inference (`HashEmbedCNN` + `TransitionBasedParser.v2`).
#[test]
#[ignore = "O-3 release benchmark; run with --release -- --ignored --nocapture"]
fn bench_o3_scenario3_beam_and_neural_ratio_20tok_x_1000() {
    let vocab = Arc::new(Vocab::new());
    let n_docs = 1_000usize;
    let doc_len = 20usize;
    let total_tokens = n_docs * doc_len;
    let docs = make_docs(&vocab, n_docs, doc_len);

    // Build en_core_web_sm-scale DependencyParser (tok2vec width=96, depth=4, hidden=64, maxout=2)
    let tok2vec = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false).unwrap();
    let model = build_tb_parser_model(tok2vec, "parser", false, 64, 2, true, None).unwrap();
    let mut parser = DependencyParser::new(
        Arc::clone(&vocab),
        model,
        "parser",
        TransitionParserOptions::default(),
        ConfigSection::new(),
    )
    .unwrap()
    .with_ops(Arc::new(CpuOps::new()));
    parser
        .initialize_labels(&[
            "nsubj", "dobj", "det", "amod", "prep", "pobj", "advmod", "aux", "conj", "cc", "punct",
            "compound", "nmod", "attr", "acomp",
        ])
        .unwrap();
    parser.initialize(42).unwrap();

    let n_moves = parser.moves().n_moves();
    let ops = CpuOps::new();

    // 1. Measure full neural greedy DependencyParser inference on 1,000 x 20-token docs (batch=64)
    let mut neural_docs = docs.clone();
    let t_neural_greedy = Instant::now();
    for chunk in neural_docs.chunks_mut(64) {
        parser.pipe_batch(chunk).unwrap();
    }
    let neural_greedy_secs = t_neural_greedy.elapsed().as_secs_f64();
    black_box(&neural_docs);

    // 2. Measure pure state-transition greedy overhead (no neural matmuls, constant scores)
    let const_scores_row: Vec<f32> = (0..n_moves).map(|i| (i as f32) * 0.01).collect();
    let t_pure_greedy = Instant::now();
    for chunk in docs.chunks(64) {
        let mut states: Vec<StateClass> = chunk
            .iter()
            .enumerate()
            .map(|(i, d)| parser.moves().init_state(d, i * doc_len))
            .collect();
        greedy_decode_batch(parser.moves(), &mut states, &ops, |active| {
            let mut data = Vec::with_capacity(active.len() * n_moves);
            for _ in 0..active.len() {
                data.extend_from_slice(&const_scores_row);
            }
            Floats2d::from_vec(active.len(), n_moves, data)
        })
        .unwrap();
        black_box(&states);
    }
    let pure_greedy_secs = t_pure_greedy.elapsed().as_secs_f64();

    // 3. Measure BeamSearch width=4 (full neural vs pure state cloning/branching)
    parser.set_beam_width(4).unwrap();
    parser.set_beam_density(0.0).unwrap();
    let mut neural_beam4_docs = docs.clone();
    let t_neural_b4 = Instant::now();
    for chunk in neural_beam4_docs.chunks_mut(64) {
        parser.pipe_batch(chunk).unwrap();
    }
    let neural_b4_secs = t_neural_b4.elapsed().as_secs_f64();
    black_box(&neural_beam4_docs);

    let cfg4 = BeamConfig::new(4, 0.0).unwrap();
    let t_pure_b4 = Instant::now();
    for chunk in docs.chunks(64) {
        let init: Vec<StateClass> = chunk
            .iter()
            .enumerate()
            .map(|(i, d)| parser.moves().init_state(d, i * doc_len))
            .collect();
        let beams = beam_decode_batch(parser.moves(), init, cfg4, |active| {
            let mut data = Vec::with_capacity(active.len() * n_moves);
            for _ in 0..active.len() {
                data.extend_from_slice(&const_scores_row);
            }
            Floats2d::from_vec(active.len(), n_moves, data)
        })
        .unwrap();
        black_box(&beams);
    }
    let pure_b4_secs = t_pure_b4.elapsed().as_secs_f64();

    // 4. Measure BeamSearch width=16 (full neural vs pure state cloning/branching)
    parser.set_beam_width(16).unwrap();
    let mut neural_beam16_docs = docs.clone();
    let t_neural_b16 = Instant::now();
    for chunk in neural_beam16_docs.chunks_mut(64) {
        parser.pipe_batch(chunk).unwrap();
    }
    let neural_b16_secs = t_neural_b16.elapsed().as_secs_f64();
    black_box(&neural_beam16_docs);

    let cfg16 = BeamConfig::new(16, 0.0).unwrap();
    let t_pure_b16 = Instant::now();
    for chunk in docs.chunks(64) {
        let init: Vec<StateClass> = chunk
            .iter()
            .enumerate()
            .map(|(i, d)| parser.moves().init_state(d, i * doc_len))
            .collect();
        let beams = beam_decode_batch(parser.moves(), init, cfg16, |active| {
            let mut data = Vec::with_capacity(active.len() * n_moves);
            for _ in 0..active.len() {
                data.extend_from_slice(&const_scores_row);
            }
            Floats2d::from_vec(active.len(), n_moves, data)
        })
        .unwrap();
        black_box(&beams);
    }
    let pure_b16_secs = t_pure_b16.elapsed().as_secs_f64();

    let ratio_greedy = (pure_greedy_secs / neural_greedy_secs) * 100.0;
    let ratio_b4 = (pure_b4_secs / neural_b4_secs) * 100.0;
    let ratio_b16 = (pure_b16_secs / neural_b16_secs) * 100.0;

    println!(
        "[O-3 Scenario 3 | Greedy (w=1) 1,000 x 20 tok = {total_tokens} tok] full_neural={:.3} ms | pure_state={:.3} ms | state_share={:.2}%",
        neural_greedy_secs * 1e3,
        pure_greedy_secs * 1e3,
        ratio_greedy,
    );
    println!(
        "[O-3 Scenario 3 | Beam (w=4)   1,000 x 20 tok = {total_tokens} tok] full_neural={:.3} ms | pure_state={:.3} ms | state_share={:.2}%",
        neural_b4_secs * 1e3,
        pure_b4_secs * 1e3,
        ratio_b4,
    );
    println!(
        "[O-3 Scenario 3 | Beam (w=16)  1,000 x 20 tok = {total_tokens} tok] full_neural={:.3} ms | pure_state={:.3} ms | state_share={:.2}%",
        neural_b16_secs * 1e3,
        pure_b16_secs * 1e3,
        ratio_b16,
    );
}
