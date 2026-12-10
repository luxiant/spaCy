//! English language rules module (`EnLanguage`) matching `spacy/lang/en/` (`DQ-108`).

pub mod lemmatizer;
pub mod lex_attrs;
pub mod norm_exceptions;
pub mod punctuation;
pub mod stop_words;
pub mod syntax_iterators;
pub mod tokenizer_exceptions;

use std::collections::BTreeMap;

use spacy_core::attrs::AttrId;
use spacy_infra::config::ConfigValue;
use spacy_language::defaults::{LanguageDefaults, LanguageSpec};

pub use lemmatizer::english_is_base_form;
pub use lex_attrs::{NUM_WORDS, ORDINAL_WORDS, apply_en_lex_attrs, like_num};
pub use norm_exceptions::{EN_NORM_EXCEPTIONS, en_norm_getter, lookup_en_norm};
pub use punctuation::{tokenizer_infixes, tokenizer_prefixes, tokenizer_suffixes};
pub use stop_words::{STOP_WORDS, stop_words};
pub use syntax_iterators::noun_chunks;
pub use tokenizer_exceptions::{en_tokenizer_exceptions, tokenizer_exceptions};

// DD:DQ-108 — Implement EnLanguage: LanguageSpec combining English punctuation, exceptions, stop words, like_num, norms, and config.

/// Built-in English language specification (`lang = "en"`), equivalent to `spacy.lang.en.English`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EnLanguage;

impl LanguageSpec for EnLanguage {
    fn lang_code(&self) -> &str {
        "en"
    }

    fn defaults(&self) -> LanguageDefaults {
        let mut defaults = LanguageDefaults::base();
        defaults.lang = String::from("en");
        defaults.stop_words = stop_words();
        defaults.prefixes = tokenizer_prefixes();
        defaults.suffixes = tokenizer_suffixes();
        defaults.infixes = tokenizer_infixes();
        defaults.tokenizer_exceptions = tokenizer_exceptions();

        // INVARIANT: AttrId::LikeNum is a valid boolean lexeme attribute accepted by LexAttrGetters.
        apply_en_lex_attrs(&mut defaults.lex_attr_getters)
            .expect("AttrId::LikeNum must be accepted as a boolean lexeme attribute");
        // INVARIANT: AttrId::Norm is a valid string lexeme attribute accepted by LexAttrGetters.
        defaults
            .lex_attr_getters
            .set_str_getter(AttrId::Norm, en_norm_getter)
            .expect("AttrId::Norm must be accepted as a string lexeme attribute");

        let mut overrides = BTreeMap::new();
        overrides.insert(
            String::from("nlp.lang"),
            ConfigValue::String(String::from("en")),
        );
        // INVARIANT: DEFAULT_CONFIG_STR always contains [nlp] and accepts string overrides for `lang`.
        defaults
            .config
            .apply_overrides(&overrides)
            .expect("built-in default_config.cfg must contain [nlp] section for lang override");

        defaults
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use spacy_core::parts_of_speech::Pos;
    use spacy_core::tokens::Doc;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn en_language_counts_regex_compilation_and_tokenization_golden_cases() {
        assert_send_sync::<EnLanguage>();
        assert_eq!(STOP_WORDS.len(), 326);
        assert_eq!(stop_words().len(), 326);
        assert_eq!(en_tokenizer_exceptions().len(), 812);
        assert_eq!(tokenizer_exceptions().len(), 988);
        assert!(EN_NORM_EXCEPTIONS.is_empty());

        let spec = EnLanguage;
        assert_eq!(spec.lang_code(), "en");
        let defaults = spec.defaults();
        assert_eq!(defaults.lang, "en");
        assert_eq!(
            defaults.config.get_value("nlp.lang").unwrap(),
            &ConfigValue::String(String::from("en"))
        );

        // All English regex lists compile cleanly via fancy-regex.
        assert!(defaults.compile_prefix_regex().unwrap().is_some());
        assert!(defaults.compile_suffix_regex().unwrap().is_some());
        assert!(defaults.compile_infix_regex().unwrap().is_some());

        let vocab = defaults.create_vocab().unwrap();
        let tokenizer = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();

        // Contractions, abbreviations, possessives, hyphenated numbers, and lossless text invariant.
        let cases: &[(&str, &[&str])] = &[
            (
                "I'm sure he don't won't can't.",
                &[
                    "I", "'m", "sure", "he", "do", "n't", "wo", "n't", "ca", "n't", ".",
                ],
            ),
            (
                "Dr. Smith visited the U.S. (e.g. Apple's HQ).",
                &[
                    "Dr.", "Smith", "visited", "the", "U.S.", "(", "e.g.", "Apple", "'s", "HQ",
                    ")", ".",
                ],
            ),
            (
                "A 20-year plan at 9a.m.!",
                &["A", "20", "-", "year", "plan", "at", "9", "a.m.", "!"],
            ),
        ];
        for &(text, expected) in cases {
            let doc = tokenizer.tokenize(text).unwrap();
            assert_eq!(doc.text(), text);
            let actual: Vec<&str> = doc.iter().map(|t| t.text()).collect();
            assert_eq!(actual, expected, "mismatch on input: {text}");
        }

        // Stop words, like_num, and NORM.
        assert!(vocab.is_stop_word("The").unwrap());
        assert!(vocab.is_stop_word("n't").unwrap());
        assert!(vocab.is_stop_word("n\u{2019}t").unwrap());
        assert!(!vocab.is_stop_word("Rust").unwrap());

        for num in [
            "one", "twenty", "billion", "10th", "1st", "3/4", "-42.5", "first",
        ] {
            assert!(like_num(num), "expected like_num({num}) == true");
            assert!(vocab.get_str(num).unwrap().like_num());
        }
        assert!(!like_num("apple"));
        assert!(!like_num("10xy"));

        assert_eq!(vocab.get_str("€").unwrap().norm_().unwrap().as_ref(), "$");
        assert_eq!(vocab.get_str("—").unwrap().norm_().unwrap().as_ref(), "-");
    }

    #[test]
    fn en_is_base_form_and_noun_chunks_match_upstream() {
        let defaults = EnLanguage.defaults();
        let vocab = defaults.create_vocab().unwrap();

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["The", "fast", "cats", "eat", "big", "fish"],
            None,
        )
        .unwrap();
        // Unparsed doc -> noun_chunks returns E029.
        assert_eq!(noun_chunks(&doc).unwrap_err().code(), Some("E029"));

        // Annotate POS, Morph, and DEP for base-form and noun_chunks checks.
        doc.token_mut(0).unwrap().set_pos(Pos::Det);
        doc.token_mut(0).unwrap().set_dep_str("det").unwrap();
        doc.set_head(0, 2).unwrap();

        doc.token_mut(1).unwrap().set_pos(Pos::Adj);
        doc.token_mut(1)
            .unwrap()
            .set_morph_str("Degree=Pos")
            .unwrap();
        doc.token_mut(1).unwrap().set_dep_str("amod").unwrap();
        doc.set_head(1, 2).unwrap();

        doc.token_mut(2).unwrap().set_pos(Pos::Noun);
        doc.token_mut(2)
            .unwrap()
            .set_morph_str("Number=Plur")
            .unwrap();
        doc.token_mut(2).unwrap().set_dep_str("nsubj").unwrap();
        doc.set_head(2, 3).unwrap();

        doc.token_mut(3).unwrap().set_pos(Pos::Verb);
        doc.token_mut(3)
            .unwrap()
            .set_morph_str("VerbForm=Fin|Tense=Pres")
            .unwrap();
        doc.token_mut(3).unwrap().set_dep_str("ROOT").unwrap();
        doc.set_head(3, 3).unwrap();

        doc.token_mut(4).unwrap().set_pos(Pos::Adj);
        doc.token_mut(4).unwrap().set_dep_str("amod").unwrap();
        doc.set_head(4, 5).unwrap();

        doc.token_mut(5).unwrap().set_pos(Pos::Noun);
        doc.token_mut(5)
            .unwrap()
            .set_morph_str("Number=Sing")
            .unwrap();
        doc.token_mut(5).unwrap().set_dep_str("dobj").unwrap();
        doc.set_head(5, 3).unwrap();

        assert!(english_is_base_form(doc.get(1).unwrap()).unwrap());
        assert!(!english_is_base_form(doc.get(2).unwrap()).unwrap());
        assert!(english_is_base_form(doc.get(3).unwrap()).unwrap());
        assert!(english_is_base_form(doc.get(5).unwrap()).unwrap());

        let chunks = noun_chunks(&doc).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!((chunks[0].start, chunks[0].end), (0, 3));
        assert_eq!((chunks[1].start, chunks[1].end), (4, 6));
    }
}
