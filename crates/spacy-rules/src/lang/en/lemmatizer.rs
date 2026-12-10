//! Code-based English lemmatizer base-form rules matching `spacy/lang/en/lemmatizer.py`.

use spacy_core::tokens::Token;
use spacy_infra::error::Result;

// DD:DQ-108 — Port EnglishLemmatizer.is_base_form without embedding static spacy-lookups-data tables.

/// Determine whether an English token is already in an uninflected base form that
/// does not require rule-based suffix stripping, matching `EnglishLemmatizer.is_base_form`.
pub fn english_is_base_form(token: Token<'_>) -> Result<bool> {
    let univ_pos = token.pos().as_str().to_ascii_lowercase();
    let morph = token.morph()?;
    let morph_dict = morph.to_dict();

    let number = morph_dict.get("Number").map(String::as_str);
    let verb_form = morph_dict.get("VerbForm").map(String::as_str);
    let tense = morph_dict.get("Tense").map(String::as_str);
    let degree = morph_dict.get("Degree").map(String::as_str);

    if univ_pos == "noun" && number == Some("Sing") {
        return Ok(true);
    }
    if univ_pos == "verb" && verb_form == Some("Inf") {
        return Ok(true);
    }
    if univ_pos == "verb" && verb_form == Some("Fin") && tense == Some("Pres") && number.is_none() {
        return Ok(true);
    }
    if univ_pos == "adj" && degree == Some("Pos") {
        return Ok(true);
    }
    if verb_form == Some("Inf") || verb_form == Some("None") || degree == Some("Pos") {
        return Ok(true);
    }
    Ok(false)
}
