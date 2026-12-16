//! Dependency-free `std::time::Instant` release allocation benchmarks for `O-3` evaluation.
//!
//! Run with:
//! `cargo test -p spacy-resf-core --release -- --ignored --nocapture`

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use spacy_core::tokens::{
    Doc, DocBin, SetEntsDefault, SpanGroup, SpanRecord, SplitHead, TokenAttrValue,
};
use spacy_core::{AttrId, Pos, Vocab};

// DD:DQ-56 — Measure O-3 allocation throughput using 3 dependency-free #[ignore] Instant benchmarks.
// DD:O-3 — Collect release-mode throughput numbers to decide whether an external arena allocator is needed.

fn build_sample_words(count: usize, vocab_size: usize) -> (Vec<String>, Vec<bool>) {
    let mut words = Vec::with_capacity(count);
    let mut spaces = Vec::with_capacity(count);
    for i in 0..count {
        words.push(format!("token_{}", i % vocab_size));
        spaces.push(i + 1 < count);
    }
    (words, spaces)
}

#[test]
#[ignore = "O-3 release benchmark: run with `cargo test -p spacy-resf-core --release -- --ignored --nocapture`"]
fn bench_o3_single_large_doc_10k_tokens() {
    const N_TOKENS: usize = 10_000;
    const VOCAB_SIZE: usize = 2_000;
    let (words, spaces) = build_sample_words(N_TOKENS, VOCAB_SIZE);

    // 1. Cold Vocab (interns strings + computes all lexical attributes + builds Doc)
    let cold_vocab = Arc::new(Vocab::new());
    let cold_start = Instant::now();
    let cold_doc = Doc::from_words(Arc::clone(&cold_vocab), &words, Some(&spaces)).unwrap();
    let cold_elapsed = cold_start.elapsed();
    black_box(&cold_doc);
    let cold_tps = N_TOKENS as f64 / cold_elapsed.as_secs_f64();

    // 2. Warmed-up Vocab (average over 20 runs for stable measurement)
    const WARM_ITERS: usize = 20;
    let warm_start = Instant::now();
    for _ in 0..WARM_ITERS {
        let doc = Doc::from_words(Arc::clone(&cold_vocab), &words, Some(&spaces)).unwrap();
        black_box(doc.len());
    }
    let warm_total = warm_start.elapsed();
    let warm_avg = warm_total / WARM_ITERS as u32;
    let warm_tps = (N_TOKENS * WARM_ITERS) as f64 / warm_total.as_secs_f64();

    println!(
        "[O-3 bench 1] single_large_doc_10k_tokens:\n  \
         cold:   {:.3} ms ({:.2}M tokens/sec)\n  \
         warmed: {:.3} ms avg over {WARM_ITERS} runs ({:.2}M tokens/sec)",
        cold_elapsed.as_secs_f64() * 1_000.0,
        cold_tps / 1_000_000.0,
        warm_avg.as_secs_f64() * 1_000.0,
        warm_tps / 1_000_000.0,
    );
    assert_eq!(cold_doc.len(), N_TOKENS);
}

#[test]
#[ignore = "O-3 release benchmark: run with `cargo test -p spacy-resf-core --release -- --ignored --nocapture`"]
fn bench_o3_batch_10k_docs_20_tokens() {
    const N_DOCS: usize = 10_000;
    const TOKENS_PER_DOC: usize = 20;
    const TOTAL_TOKENS: usize = N_DOCS * TOKENS_PER_DOC;
    let words: [&str; TOKENS_PER_DOC] = [
        "The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "in", "New", "York",
        "City", "while", "Rust", "runs", "very", "fast", "today", ".",
    ];
    let spaces: [bool; TOKENS_PER_DOC] = [
        true, true, true, true, true, true, true, true, true, true, true, true, true, true, true,
        true, true, true, false, false,
    ];

    // Warm up Vocab once before measuring multi-doc creation throughput (DQ-56 criterion).
    let vocab = Arc::new(Vocab::new());
    let warmup = Doc::from_words(Arc::clone(&vocab), &words, Some(&spaces)).unwrap();
    black_box(&warmup);

    let start = Instant::now();
    let mut docs = Vec::with_capacity(N_DOCS);
    for _ in 0..N_DOCS {
        docs.push(Doc::from_words(Arc::clone(&vocab), &words, Some(&spaces)).unwrap());
    }
    let elapsed = start.elapsed();
    black_box(&docs);

    let tokens_per_sec = TOTAL_TOKENS as f64 / elapsed.as_secs_f64();
    let avg_us_per_doc = elapsed.as_secs_f64() * 1_000_000.0 / N_DOCS as f64;

    println!(
        "[O-3 bench 2] batch_10k_docs_20_tokens:\n  \
         total:      {:.3} ms for {N_DOCS} docs ({TOTAL_TOKENS} tokens)\n  \
         throughput: {:.2}M tokens/sec\n  \
         avg/doc:    {:.3} us",
        elapsed.as_secs_f64() * 1_000.0,
        tokens_per_sec / 1_000_000.0,
        avg_us_per_doc,
    );
    assert_eq!(docs.len(), N_DOCS);
}

#[test]
#[ignore = "O-3 release benchmark: run with `cargo test -p spacy-resf-core --release -- --ignored --nocapture`"]
fn bench_o3_docbin_roundtrip_and_retokenize_1k_docs() {
    const N_DOCS: usize = 1_000;
    let vocab = Arc::new(Vocab::new());
    let gpe = vocab.strings().add("GPE").unwrap();
    let words = [
        "Apple", "opened", "an", "office", "in", "New", "York", "don't", "miss", "it", ".",
    ];
    let spaces = [
        true, true, true, true, true, true, true, true, true, false, false,
    ];

    let mut docs = Vec::with_capacity(N_DOCS);
    for _ in 0..N_DOCS {
        let mut doc = Doc::from_words(Arc::clone(&vocab), &words, Some(&spaces)).unwrap();
        doc.token_mut(0).unwrap().set_pos(Pos::Propn);
        doc.token_mut(1).unwrap().set_pos(Pos::Verb);
        doc.token_mut(5).unwrap().set_pos(Pos::Propn);
        doc.token_mut(6).unwrap().set_pos(Pos::Propn);
        doc.set_head(0, 1).unwrap();
        doc.set_head(5, 6).unwrap();
        doc.set_head(6, 4).unwrap();
        doc.set_head(4, 1).unwrap();
        doc.set_head(7, 1).unwrap();
        doc.set_ents(
            &[SpanRecord::with_label(5, 7, gpe)],
            SetEntsDefault::Outside,
        )
        .unwrap();
        doc.set_span_group(
            "loc",
            SpanGroup::with_spans("loc", vec![SpanRecord::with_label(5, 7, gpe)]),
        )
        .unwrap();
        docs.push(doc);
    }

    // 1. Retokenizer batch edit across 1,000 docs (merge "New York" + split "don't")
    let rt_start = Instant::now();
    for doc in &mut docs {
        doc.retokenize(|rt| {
            let mut split_attrs = BTreeMap::new();
            split_attrs.insert(
                AttrId::Pos,
                vec![
                    TokenAttrValue::Pos(Pos::Aux),
                    TokenAttrValue::Pos(Pos::Part),
                ],
            );
            rt.merge(5..7, BTreeMap::new());
            rt.split(
                7,
                vec![String::from("do"), String::from("n't")],
                vec![SplitHead::Token(1), SplitHead::Subtoken(0)],
                split_attrs,
            );
            Ok(())
        })
        .unwrap();
    }
    let rt_elapsed = rt_start.elapsed();

    // 2. DocBin serialize + deserialize roundtrip across 1,000 docs
    let ser_start = Instant::now();
    let mut bin = DocBin::new();
    for doc in &docs {
        bin.add(doc).unwrap();
    }
    let bytes = bin.to_bytes().unwrap();
    let ser_elapsed = ser_start.elapsed();

    let dst_vocab = Arc::new(Vocab::new());
    let de_start = Instant::now();
    let loaded_bin = DocBin::from_bytes(&bytes).unwrap();
    let loaded_docs = loaded_bin.get_docs(Arc::clone(&dst_vocab)).unwrap();
    let de_elapsed = de_start.elapsed();
    black_box(&loaded_docs);

    println!(
        "[O-3 bench 3] docbin_roundtrip_and_retokenize_1k_docs:\n  \
         retokenize 1k docs: {:.3} ms ({:.3} us/doc)\n  \
         docbin serialize:   {:.3} ms ({} compressed bytes)\n  \
         docbin deserialize: {:.3} ms ({} docs restored)",
        rt_elapsed.as_secs_f64() * 1_000.0,
        rt_elapsed.as_secs_f64() * 1_000_000.0 / N_DOCS as f64,
        ser_elapsed.as_secs_f64() * 1_000.0,
        bytes.len(),
        de_elapsed.as_secs_f64() * 1_000.0,
        loaded_docs.len(),
    );
    assert_eq!(loaded_docs.len(), N_DOCS);
}
