//! Deterministic data augmentation callbacks (`Augmenter` and 3 built-in augmenters) (`DQ-180`).
//!
//! Uses `spacy_ml::thinc::random::Rng` (via explicit atomic/seed progression or local seed)
//! so augmentation is reproducible across runs and platforms with zero external PRNG crates.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_ml::thinc::random::Rng;

use crate::example::{EntityAnnotations, Example, ExampleDict};
use crate::iob_utils::{doc_to_biluo_tags_with_partial, split_biluo_label};

// DD:DQ-180 — Provide opaque Clone+Send+Sync Augmenter wrapper and deterministic orth_variants, lower_casing, and combined augmenters.

/// Single-character or token orthography variant rule (`single` entries in `orth_variants`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleOrthVariant {
    /// Fine-grained POS tags eligible for replacement.
    pub tags: Vec<String>,
    /// Candidate replacement forms.
    pub variants: Vec<String>,
}

/// Paired opening/closing orthography variant rule (`paired` entries in `orth_variants`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairedOrthVariant {
    /// Fine-grained POS tags eligible for replacement.
    pub tags: Vec<String>,
    /// Candidate `[left, right]` replacement pairs.
    pub variants: Vec<[String; 2]>,
}

/// Configuration table of single and paired orthography variants (`orth_variants`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OrthVariants {
    /// Single-token replacement rules.
    pub single: Vec<SingleOrthVariant>,
    /// Paired opening/closing replacement rules.
    pub paired: Vec<PairedOrthVariant>,
}

type AugmentFn = dyn Fn(&Language, Example) -> Result<Vec<Example>> + Send + Sync;

/// Opaque, cloneable, `Send + Sync` data augmentation callback (`DQ-180`).
#[derive(Clone)]
pub struct Augmenter(Arc<AugmentFn>);

impl fmt::Debug for Augmenter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Augmenter(<fn>)")
    }
}

impl Augmenter {
    /// Wrap a custom `Send + Sync` augmentation function.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&Language, Example) -> Result<Vec<Example>> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Identity augmenter returning the input [`Example`] unchanged (`dont_augment`).
    #[must_use]
    pub fn identity() -> Self {
        Self::new(|_nlp, example| Ok(vec![example]))
    }

    /// Apply this augmenter to a single [`Example`].
    pub fn apply(&self, nlp: &Language, example: Example) -> Result<Vec<Example>> {
        (self.0)(nlp, example)
    }
}

fn validate_probability(name: &str, p: f64) -> Result<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(SpacyError::InvalidInput(format!(
            "augmenter parameter '{name}' must be finite in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

fn lock_rng<'a>(rng: &'a Mutex<Rng>) -> Result<std::sync::MutexGuard<'a, Rng>> {
    rng.lock()
        .map_err(|_| SpacyError::Internal(String::from("augmenter RNG mutex poisoned")))
}

/// Construct a deterministic lower-casing augmenter (`spacy.lower_case.v1`) (`DQ-180`).
pub fn lower_casing_augmenter(level: f64, seed: u64) -> Result<Augmenter> {
    validate_probability("level", level)?;
    let rng = Arc::new(Mutex::new(Rng::seed_from_u64(seed)));
    Ok(Augmenter::new(move |nlp, example| {
        let draw = lock_rng(&rng)?.next_f64_unit();
        if draw >= level {
            Ok(vec![example])
        } else {
            Ok(vec![make_lowercase_variant(nlp, &example)?])
        }
    }))
}

/// Construct a deterministic orthography-variant augmenter (`spacy.orth_variants.v1`) (`DQ-180`).
pub fn orth_variants_augmenter(
    level: f64,
    lower: f64,
    orth_variants: OrthVariants,
    seed: u64,
) -> Result<Augmenter> {
    validate_probability("level", level)?;
    validate_probability("lower", lower)?;
    let rng = Arc::new(Mutex::new(Rng::seed_from_u64(seed)));
    Ok(Augmenter::new(move |nlp, example| {
        let mut guard = lock_rng(&rng)?;
        if guard.next_f64_unit() >= level {
            return Ok(vec![example]);
        }
        let do_lower = guard.next_f64_unit() < lower;
        let augmented = apply_orth_variants(nlp, &example, &orth_variants, do_lower, &mut guard)?;
        Ok(vec![augmented])
    }))
}

/// Configuration for [`combined_augmenters`] (`spacy.combined_augmenter.v1`).
#[derive(Debug, Clone)]
pub struct CombinedAugmenterConfig {
    /// Probability of lower-casing each example.
    pub lower_level: f64,
    /// Probability of applying orthography variants.
    pub orth_level: f64,
    /// Optional orthography variant rules.
    pub orth_variants: Option<OrthVariants>,
    /// Probability of inserting whitespace tokens.
    pub whitespace_level: f64,
    /// Fraction of document length determining how many whitespace tokens to insert.
    pub whitespace_per_token: f64,
    /// Candidate whitespace token texts (e.g. `[" ", "\n", "\t"]`).
    pub whitespace_variants: Option<Vec<String>>,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for CombinedAugmenterConfig {
    fn default() -> Self {
        Self {
            lower_level: 0.0,
            orth_level: 0.0,
            orth_variants: None,
            whitespace_level: 0.0,
            whitespace_per_token: 0.0,
            whitespace_variants: None,
            seed: 0,
        }
    }
}

/// Construct the combined lower-case, orthography-variant, and whitespace augmenter
/// (`spacy.combined_augmenter.v1`) (`DQ-180`).
pub fn combined_augmenters(cfg: CombinedAugmenterConfig) -> Result<Augmenter> {
    validate_probability("lower_level", cfg.lower_level)?;
    validate_probability("orth_level", cfg.orth_level)?;
    validate_probability("whitespace_level", cfg.whitespace_level)?;
    if !cfg.whitespace_per_token.is_finite() || cfg.whitespace_per_token < 0.0 {
        return Err(SpacyError::InvalidInput(format!(
            "whitespace_per_token must be finite and >= 0.0, got {}",
            cfg.whitespace_per_token
        )));
    }
    let rng = Arc::new(Mutex::new(Rng::seed_from_u64(cfg.seed)));
    Ok(Augmenter::new(move |nlp, mut example| {
        let mut guard = lock_rng(&rng)?;
        if cfg.lower_level > 0.0 && guard.next_f64_unit() < cfg.lower_level {
            example = make_lowercase_variant(nlp, &example)?;
        }
        if let Some(ref ov) = cfg.orth_variants
            && cfg.orth_level > 0.0
            && guard.next_f64_unit() < cfg.orth_level
        {
            example = apply_orth_variants(nlp, &example, ov, false, &mut guard)?;
        }
        if let Some(ref ws_vars) = cfg.whitespace_variants
            && !ws_vars.is_empty()
            && cfg.whitespace_level > 0.0
            && guard.next_f64_unit() < cfg.whitespace_level
        {
            let count = ((example.reference.len() as f64) * cfg.whitespace_per_token) as usize;
            for _ in 0..count {
                if example.reference.is_empty() {
                    break;
                }
                let ws_idx = (guard.next_u64() as usize) % ws_vars.len();
                let pos = (guard.next_u64() as usize) % example.reference.len();
                example = make_whitespace_variant(nlp, &example, &ws_vars[ws_idx], pos)?;
            }
        }
        Ok(vec![example])
    }))
}

fn make_lowercase_variant(nlp: &Language, example: &Example) -> Result<Example> {
    let mut dict = example.to_dict()?;
    let partial_ents = doc_to_biluo_tags_with_partial(&example.reference)?;
    dict.entities = Some(EntityAnnotations::Tags(partial_ents));
    let lower_words: Vec<String> = example
        .reference
        .iter()
        .map(|t| t.text().to_lowercase())
        .collect();
    let lower_text = example.text().to_lowercase();
    dict.words = Some(lower_words);
    dict.text = Some(lower_text.clone());
    let pred_doc = nlp.make_doc(&lower_text)?;
    Example::from_dict(pred_doc, &dict)
}

fn apply_orth_variants(
    nlp: &Language,
    example: &Example,
    orth_variants: &OrthVariants,
    lower: bool,
    rng: &mut Rng,
) -> Result<Example> {
    let mut dict = example.to_dict()?;
    let partial_ents = doc_to_biluo_tags_with_partial(&example.reference)?;
    dict.entities = Some(EntityAnnotations::Tags(partial_ents));

    let Some(mut words) = dict.words.clone() else {
        return Ok(example.clone());
    };
    if words.is_empty() {
        return Ok(example.clone());
    }
    if lower {
        for w in &mut words {
            *w = w.to_lowercase();
        }
    }

    let tags = match &dict.tags {
        Some(t) => t.clone(),
        None => Vec::new(),
    };
    if !tags.is_empty() && tags.len() == words.len() {
        let single_choices: Vec<Option<&str>> = orth_variants
            .single
            .iter()
            .map(|rule| {
                if rule.variants.is_empty() {
                    None
                } else {
                    let pick = (rng.next_u64() as usize) % rule.variants.len();
                    Some(rule.variants[pick].as_str())
                }
            })
            .collect();

        for (word_idx, word) in words.iter_mut().enumerate() {
            for (rule_idx, rule) in orth_variants.single.iter().enumerate() {
                if let Some(choice) = single_choices[rule_idx]
                    && rule.tags.iter().any(|t| t == &tags[word_idx])
                    && rule.variants.iter().any(|v| v == word)
                {
                    *word = choice.to_string();
                }
            }
        }

        let paired_choices: Vec<Option<&[String; 2]>> = orth_variants
            .paired
            .iter()
            .map(|rule| {
                if rule.variants.is_empty() {
                    None
                } else {
                    let pick = (rng.next_u64() as usize) % rule.variants.len();
                    Some(&rule.variants[pick])
                }
            })
            .collect();

        for (word_idx, word) in words.iter_mut().enumerate() {
            for (rule_idx, rule) in orth_variants.paired.iter().enumerate() {
                let Some(choice_pair) = paired_choices[rule_idx] else {
                    continue;
                };
                let tag_matches = rule.tags.iter().any(|t| t == &tags[word_idx]);
                let word_in_pair = rule
                    .variants
                    .iter()
                    .any(|pair| pair[0] == *word || pair[1] == *word);
                if tag_matches && word_in_pair {
                    let mut pair_idx = (rng.next_u64() as usize) % 2;
                    if rule.tags.len() == 2 {
                        if let Some(pos) = rule.tags.iter().position(|t| t == &tags[word_idx]) {
                            pair_idx = pos;
                        }
                    } else {
                        for pair in &rule.variants {
                            if pair[0] == *word {
                                pair_idx = 0;
                            } else if pair[1] == *word {
                                pair_idx = 1;
                            }
                        }
                    }
                    *word = choice_pair[pair_idx].clone();
                }
            }
        }
    }

    let spaces = dict
        .spaces
        .clone()
        .unwrap_or_else(|| vec![true; words.len()]);
    let raw = construct_modified_raw_text(&words, &spaces);
    dict.words = Some(words);
    dict.text = Some(raw.clone());
    let pred_doc = nlp.make_doc(&raw)?;
    Example::from_dict(pred_doc, &dict)
}

fn make_whitespace_variant(
    nlp: &Language,
    example: &Example,
    whitespace: &str,
    position: usize,
) -> Result<Example> {
    if example.reference.is_empty()
        || !example.reference.spans().is_empty()
        || example.reference.ents().iter().any(|e| e.kb_id() != 0)
    {
        return Ok(example.clone());
    }

    let mut dict = example.to_dict()?;
    let mut partial_ents = doc_to_biluo_tags_with_partial(&example.reference)?;
    let Some(mut words) = dict.words.clone() else {
        return Ok(example.clone());
    };
    let length = words.len();
    if position > length {
        return Ok(example.clone());
    }

    let has_ent = example.reference.has_annotation(AttrId::EntType);
    if has_ent {
        let mut ent_tag = String::from("O");
        if position > 1 && position < length {
            let ent_prev = &partial_ents[position - 1];
            let ent_next = &partial_ents[position];
            if ent_prev.contains('-') && ent_next.contains('-') {
                let (iob_prev, type_prev) = split_biluo_label(ent_prev);
                let (iob_next, type_next) = split_biluo_label(ent_next);
                if (iob_prev == "B" || iob_prev == "I")
                    && (iob_next == "I" || iob_next == "L")
                    && type_prev == type_next
                {
                    ent_tag = format!("I-{type_prev}");
                }
            }
        }
        partial_ents.insert(position, ent_tag);
        dict.entities = Some(EntityAnnotations::Tags(partial_ents));
    } else {
        dict.entities = None;
    }

    words.insert(position, whitespace.to_string());
    let mut spaces = dict.spaces.unwrap_or_else(|| vec![false; length]);
    spaces.insert(position, false);

    if example.reference.has_annotation(AttrId::Tag)
        && let Some(ref mut tags) = dict.tags
    {
        tags.insert(position, String::from("_SP"));
    } else {
        dict.tags = None;
    }

    if example.reference.has_annotation(AttrId::Lemma)
        && let Some(ref mut lemmas) = dict.lemmas
    {
        lemmas.insert(position, whitespace.to_string());
    } else {
        dict.lemmas = None;
    }

    if example.reference.has_annotation(AttrId::Pos)
        && let Some(ref mut pos) = dict.pos
    {
        pos.insert(position, String::from("SPACE"));
    } else {
        dict.pos = None;
    }

    if example.reference.has_annotation(AttrId::Morph)
        && let Some(ref mut morphs) = dict.morphs
    {
        morphs.insert(position, String::new());
    } else {
        dict.morphs = None;
    }

    let all_deps_set = example.reference.has_annotation(AttrId::Dep)
        && example.reference.iter().all(|t| t.dep() != 0);
    if all_deps_set && let (Some(heads), Some(deps)) = (&mut dict.heads, &mut dict.deps) {
        let new_head = if position == 0 { 0 } else { position - 1 };
        heads.insert(position, Some(new_head));
        for h in heads.iter_mut().flatten() {
            if *h >= position {
                *h += 1;
            }
        }
        deps.insert(position, Some(String::from("dep")));
    } else {
        dict.heads = None;
        dict.deps = None;
    }

    if example.reference.has_annotation(AttrId::SentStart)
        && let Some(ref mut ss) = dict.sent_starts
    {
        ss.insert(position, Some(false));
    } else {
        dict.sent_starts = None;
    }

    let raw = construct_modified_raw_text(&words, &spaces);
    let new_dict = ExampleDict {
        text: Some(raw.clone()),
        words: Some(words),
        spaces: Some(spaces),
        sent_starts: dict.sent_starts,
        tags: dict.tags,
        pos: dict.pos,
        morphs: dict.morphs,
        lemmas: dict.lemmas,
        heads: dict.heads,
        deps: dict.deps,
        entities: dict.entities,
        links: BTreeMap::new(),
        cats: dict.cats,
        spans: BTreeMap::new(),
    };
    let pred_doc = nlp.make_doc(&raw)?;
    Example::from_dict(pred_doc, &new_dict)
}

fn construct_modified_raw_text(words: &[String], spaces: &[bool]) -> String {
    let mut raw = String::new();
    for (orth, &spacy) in words.iter().zip(spaces.iter()) {
        raw.push_str(orth);
        if spacy {
            raw.push(' ');
        }
    }
    raw
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn augmenter_types_are_send_and_sync() {
        assert_send_sync::<Augmenter>();
        assert_send_sync::<OrthVariants>();
        assert_send_sync::<CombinedAugmenterConfig>();
    }

    #[test]
    fn lower_orth_and_combined_augmenters_are_deterministic() {
        let nlp = blank("xx").unwrap();
        let doc = nlp.make_doc("Hello \"World\".").unwrap();
        let dict = ExampleDict {
            words: Some(vec![
                String::from("Hello"),
                String::from("\""),
                String::from("World"),
                String::from("\""),
                String::from("."),
            ]),
            spaces: Some(vec![true, false, false, false, false]),
            tags: Some(vec![
                String::from("UH"),
                String::from("``"),
                String::from("NNP"),
                String::from("''"),
                String::from("."),
            ]),
            ..ExampleDict::new()
        };
        let ex = Example::from_dict(doc, &dict).unwrap();

        let lower = lower_casing_augmenter(1.0, 42).unwrap();
        let out_lower = lower.apply(&nlp, ex.clone()).unwrap();
        assert_eq!(out_lower.len(), 1);
        assert_eq!(out_lower[0].text(), "hello \"world\".");

        let ov = OrthVariants {
            single: Vec::new(),
            paired: vec![PairedOrthVariant {
                tags: vec![String::from("``"), String::from("''")],
                variants: vec![[String::from("«"), String::from("»")]],
            }],
        };
        // Add original quote pair so the token matches the variant set.
        let mut ov_full = ov;
        ov_full.paired[0]
            .variants
            .push([String::from("\""), String::from("\"")]);
        let orth_a = orth_variants_augmenter(1.0, 0.0, ov_full.clone(), 7).unwrap();
        let orth_b = orth_variants_augmenter(1.0, 0.0, ov_full.clone(), 7).unwrap();
        let res_a = orth_a.apply(&nlp, ex.clone()).unwrap();
        let res_b = orth_b.apply(&nlp, ex.clone()).unwrap();
        assert_eq!(res_a[0].text(), res_b[0].text());

        let combined = combined_augmenters(CombinedAugmenterConfig {
            lower_level: 1.0,
            orth_level: 0.0,
            orth_variants: None,
            whitespace_level: 1.0,
            whitespace_per_token: 0.25,
            whitespace_variants: Some(vec![String::from(" ")]),
            seed: 99,
        })
        .unwrap();
        let res_c = combined.apply(&nlp, ex).unwrap();
        assert_eq!(res_c.len(), 1);
        assert!(res_c[0].reference.len() >= 5);
    }
}
