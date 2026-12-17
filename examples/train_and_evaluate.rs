//! Offline neural tagger initialization, minibatch training, evaluation, and disk round-trip example.
//!
//! Run with: `cargo run --example train_and_evaluate`

#![deny(unsafe_code)]

// DD:DQ-367 — Provide standalone offline train_and_evaluate example using only the root spacy facade.

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use spacy::{
    AddPipeOptions, Example, Optimizer, Result, ScoreValue, Scorer, SpacyError, blank,
    evaluate_language, initialize_language, load_from_disk, training, update_language,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn build_tagged_example(nlp: &spacy::Language, text: &str, tags: &[&str]) -> Result<Example> {
    let pred = nlp.make_doc(text)?;
    let mut gold = nlp.make_doc(text)?;
    assert_eq!(gold.len(), tags.len());
    for (idx, tag) in tags.iter().enumerate() {
        gold.token_mut(idx)
            .ok_or_else(|| SpacyError::InvalidInput(format!("missing token {idx}")))?
            .set_tag_str(tag)?;
    }
    Example::new(pred, gold)
}

fn main() -> Result<()> {
    let mut nlp = blank("en")?;
    nlp.add_pipe("tagger", AddPipeOptions::default())?;

    let batch = vec![
        build_tagged_example(&nlp, "Cats sleep quickly", &["NNS", "VBP", "RB"])?,
        build_tagged_example(&nlp, "Dogs run fast", &["NNS", "VBP", "RB"])?,
    ];

    let opt_cfg = training::AdamConfig {
        learn_rate: training::FloatSchedule::constant(0.05)?,
        ..training::AdamConfig::default()
    };
    let mut sgd = initialize_language(&mut nlp, &batch, Some(Optimizer::adam(opt_cfg)?), 42)?;

    let mut first_loss = 0.0;
    let mut last_loss = 0.0;
    for step in 0..25 {
        let mut losses = BTreeMap::new();
        update_language(
            &mut nlp,
            &batch,
            0.0,
            Some(&mut sgd),
            Some(&mut losses),
            &[],
            &[],
        )?;
        let loss = losses.get("tagger").copied().unwrap_or(0.0);
        if step == 0 {
            first_loss = loss;
        }
        last_loss = loss;
    }
    assert!(last_loss < first_loss);

    let scores = evaluate_language(&nlp, &batch)?;
    let tag_acc = scores
        .get("tag_acc")
        .and_then(ScoreValue::as_f64)
        .unwrap_or(0.0);
    assert!(tag_acc >= 0.99);

    // Direct Scorer check on predicted vs reference docs.
    let scored_examples: Vec<Example> = batch
        .iter()
        .map(|ex| {
            let pred = nlp.call(ex.reference.text())?;
            Example::new(pred, ex.reference.clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let direct_scores = Scorer::new().score(&scored_examples)?;
    assert_eq!(
        direct_scores.get("tag_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );

    let out_dir = std::env::temp_dir().join(format!(
        "spacy_example_train_{}_{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if out_dir.exists() {
        fs::remove_dir_all(&out_dir)?;
    }
    nlp.to_disk(&out_dir, &[])?;
    let reloaded = load_from_disk(&out_dir)?;
    let reloaded_scores = evaluate_language(&reloaded, &batch)?;
    assert_eq!(
        reloaded_scores.get("tag_acc").and_then(ScoreValue::as_f64),
        Some(1.0)
    );
    fs::remove_dir_all(&out_dir)?;

    println!(
        "train_and_evaluate ok: loss {:.4} -> {:.4}, tag_acc={:.2}",
        first_loss, last_loss, tag_acc
    );
    Ok(())
}
