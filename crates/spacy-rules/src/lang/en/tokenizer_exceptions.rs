//! English tokenizer special-case exceptions (`TOKENIZER_EXCEPTIONS`) matching
//! `spacy/lang/en/tokenizer_exceptions.py` (176 base + 812 English = 988 entries).

use std::collections::BTreeMap;

use spacy_language::defaults::base_exceptions;
use spacy_language::tokenizer::SpecialCaseToken;

// DD:DQ-108 — Port all 812 English tokenizer exceptions (988 combined with BASE_EXCEPTIONS), ignoring legacy v2 "number" keys.

fn title_ascii(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => {
            let mut out = String::with_capacity(s.len());
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

fn tok(orth: impl Into<String>) -> SpecialCaseToken {
    SpecialCaseToken::new(orth, BTreeMap::new())
}

fn tok_norm(orth: impl Into<String>, norm: impl Into<String>) -> SpecialCaseToken {
    SpecialCaseToken::with_norm(orth, norm)
}

/// Build the 812 English-specific tokenizer exceptions (excluding `BASE_EXCEPTIONS`).
#[must_use]
pub fn en_tokenizer_exceptions() -> BTreeMap<String, Vec<SpecialCaseToken>> {
    let mut exc: BTreeMap<String, Vec<SpecialCaseToken>> = BTreeMap::new();

    // Pronouns: "i"
    for pron in ["i"] {
        for orth in [String::from(pron), title_ascii(pron)] {
            exc.insert(
                format!("{orth}'m"),
                vec![tok_norm(&orth, pron), tok_norm("'m", "am")],
            );
            exc.insert(format!("{orth}m"), vec![tok_norm(&orth, pron), tok("m")]);
            exc.insert(
                format!("{orth}'ma"),
                vec![
                    tok_norm(&orth, pron),
                    tok_norm("'m", "am"),
                    tok_norm("a", "gonna"),
                ],
            );
            exc.insert(
                format!("{orth}ma"),
                vec![
                    tok_norm(&orth, pron),
                    tok_norm("m", "am"),
                    tok_norm("a", "gonna"),
                ],
            );
        }
    }

    // Pronouns: 'll, 'll've, 'd, 'd've
    for pron in ["i", "you", "he", "she", "it", "we", "they"] {
        for orth in [String::from(pron), title_ascii(pron)] {
            exc.insert(
                format!("{orth}'ll"),
                vec![tok_norm(&orth, pron), tok_norm("'ll", "will")],
            );
            exc.insert(
                format!("{orth}ll"),
                vec![tok_norm(&orth, pron), tok_norm("ll", "will")],
            );
            exc.insert(
                format!("{orth}'ll've"),
                vec![
                    tok_norm(&orth, pron),
                    tok_norm("'ll", "will"),
                    tok_norm("'ve", "have"),
                ],
            );
            exc.insert(
                format!("{orth}llve"),
                vec![
                    tok_norm(&orth, pron),
                    tok_norm("ll", "will"),
                    tok_norm("ve", "have"),
                ],
            );
            exc.insert(
                format!("{orth}'d"),
                vec![tok_norm(&orth, pron), tok_norm("'d", "'d")],
            );
            exc.insert(
                format!("{orth}d"),
                vec![tok_norm(&orth, pron), tok_norm("d", "'d")],
            );
            exc.insert(
                format!("{orth}'d've"),
                vec![
                    tok_norm(&orth, pron),
                    tok_norm("'d", "would"),
                    tok_norm("'ve", "have"),
                ],
            );
            exc.insert(
                format!("{orth}dve"),
                vec![
                    tok_norm(&orth, pron),
                    tok_norm("d", "would"),
                    tok_norm("ve", "have"),
                ],
            );
        }
    }

    // Pronouns: 've
    for pron in ["i", "you", "we", "they"] {
        for orth in [String::from(pron), title_ascii(pron)] {
            exc.insert(
                format!("{orth}'ve"),
                vec![tok_norm(&orth, pron), tok_norm("'ve", "have")],
            );
            exc.insert(
                format!("{orth}ve"),
                vec![tok_norm(&orth, pron), tok_norm("ve", "have")],
            );
        }
    }

    // Pronouns: 're
    for pron in ["you", "we", "they"] {
        for orth in [String::from(pron), title_ascii(pron)] {
            exc.insert(
                format!("{orth}'re"),
                vec![tok_norm(&orth, pron), tok_norm("'re", "are")],
            );
            exc.insert(
                format!("{orth}re"),
                vec![tok_norm(&orth, pron), tok_norm("re", "are")],
            );
        }
    }

    // Pronouns: 's
    for pron in ["he", "she", "it"] {
        for orth in [String::from(pron), title_ascii(pron)] {
            exc.insert(
                format!("{orth}'s"),
                vec![tok_norm(&orth, pron), tok_norm("'s", "'s")],
            );
            exc.insert(format!("{orth}s"), vec![tok_norm(&orth, pron), tok("s")]);
        }
    }

    // W-words, relative pronouns, demonstratives
    let w_words: &[(&str, Option<&str>)] = &[
        ("who", None),
        ("what", None),
        ("when", None),
        ("where", None),
        ("why", None),
        ("how", None),
        ("there", None),
        ("that", Some("Number=Sing|Person=3")),
        ("this", Some("Number=Sing|Person=3")),
        ("these", Some("Number=Plur|Person=3")),
        ("those", Some("Number=Plur|Person=3")),
    ];
    for &(word, morph) in w_words {
        for orth in [String::from(word), title_ascii(word)] {
            if morph != Some("Number=Plur|Person=3") {
                exc.insert(
                    format!("{orth}'s"),
                    vec![tok_norm(&orth, word), tok_norm("'s", "'s")],
                );
                exc.insert(format!("{orth}s"), vec![tok_norm(&orth, word), tok("s")]);
            }
            exc.insert(
                format!("{orth}'ll"),
                vec![tok_norm(&orth, word), tok_norm("'ll", "will")],
            );
            exc.insert(
                format!("{orth}ll"),
                vec![tok_norm(&orth, word), tok_norm("ll", "will")],
            );
            exc.insert(
                format!("{orth}'ll've"),
                vec![
                    tok_norm(&orth, word),
                    tok_norm("'ll", "will"),
                    tok_norm("'ve", "have"),
                ],
            );
            exc.insert(
                format!("{orth}llve"),
                vec![
                    tok_norm(&orth, word),
                    tok_norm("ll", "will"),
                    tok_norm("ve", "have"),
                ],
            );
            if morph != Some("Number=Sing|Person=3") {
                exc.insert(
                    format!("{orth}'re"),
                    vec![tok_norm(&orth, word), tok_norm("'re", "are")],
                );
                exc.insert(
                    format!("{orth}re"),
                    vec![tok_norm(&orth, word), tok_norm("re", "are")],
                );
                exc.insert(
                    format!("{orth}'ve"),
                    vec![tok_norm(&orth, word), tok("'ve")],
                );
                exc.insert(
                    format!("{orth}ve"),
                    vec![tok(&orth), tok_norm("ve", "have")],
                );
            }
            exc.insert(
                format!("{orth}'d"),
                vec![tok_norm(&orth, word), tok_norm("'d", "'d")],
            );
            exc.insert(
                format!("{orth}d"),
                vec![tok_norm(&orth, word), tok_norm("d", "'d")],
            );
            exc.insert(
                format!("{orth}'d've"),
                vec![
                    tok_norm(&orth, word),
                    tok_norm("'d", "would"),
                    tok_norm("'ve", "have"),
                ],
            );
            exc.insert(
                format!("{orth}dve"),
                vec![
                    tok_norm(&orth, word),
                    tok_norm("d", "would"),
                    tok_norm("ve", "have"),
                ],
            );
        }
    }

    // Verbs: n't / nt / n't've / ntve
    let neg_verbs: &[(&str, &str)] = &[
        ("ca", "can"),
        ("could", "could"),
        ("do", "do"),
        ("does", "does"),
        ("did", "do"),
        ("had", "have"),
        ("may", "may"),
        ("might", "might"),
        ("must", "must"),
        ("need", "need"),
        ("ought", "ought"),
        ("sha", "shall"),
        ("should", "should"),
        ("wo", "will"),
        ("would", "would"),
    ];
    for &(stem, norm) in neg_verbs {
        for orth in [String::from(stem), title_ascii(stem)] {
            exc.insert(
                format!("{orth}n't"),
                vec![tok_norm(&orth, norm), tok_norm("n't", "not")],
            );
            exc.insert(
                format!("{orth}nt"),
                vec![tok_norm(&orth, norm), tok_norm("nt", "not")],
            );
            exc.insert(
                format!("{orth}n't've"),
                vec![
                    tok_norm(&orth, norm),
                    tok_norm("n't", "not"),
                    tok_norm("'ve", "have"),
                ],
            );
            exc.insert(
                format!("{orth}ntve"),
                vec![
                    tok_norm(&orth, norm),
                    tok_norm("nt", "not"),
                    tok_norm("ve", "have"),
                ],
            );
        }
    }

    // Modal verbs: 've / ve
    for stem in ["could", "might", "must", "should", "would"] {
        for orth in [String::from(stem), title_ascii(stem)] {
            exc.insert(
                format!("{orth}'ve"),
                vec![tok_norm(&orth, stem), tok("'ve")],
            );
            exc.insert(format!("{orth}ve"), vec![tok_norm(&orth, stem), tok("ve")]);
        }
    }

    // Auxiliary/copula negative contractions (legacy v2 `"number": 2` keys omitted per upstream Tokenizer)
    let aux_verbs: &[(&str, Option<&str>)] = &[
        ("ai", None),
        ("are", Some("are")),
        ("is", Some("is")),
        ("was", Some("was")),
        ("were", Some("were")),
        ("have", Some("have")),
        ("has", Some("has")),
        ("dare", Some("dare")),
    ];
    for &(stem, norm_opt) in aux_verbs {
        for orth in [String::from(stem), title_ascii(stem)] {
            let first = match norm_opt {
                Some(norm) => tok_norm(&orth, norm),
                None => tok(&orth),
            };
            exc.insert(
                format!("{orth}n't"),
                vec![first.clone(), tok_norm("n't", "not")],
            );
            exc.insert(format!("{orth}nt"), vec![first, tok_norm("nt", "not")]);
        }
    }

    // Other contractions with trailing apostrophe
    let trailing_apos: &[(&str, &str)] = &[
        ("doin", "doing"),
        ("goin", "going"),
        ("nothin", "nothing"),
        ("nuthin", "nothing"),
        ("ol", "old"),
        ("somethin", "something"),
    ];
    for &(stem, norm) in trailing_apos {
        for orth in [String::from(stem), title_ascii(stem)] {
            exc.insert(orth.clone(), vec![tok_norm(&orth, norm)]);
            let with_apos = format!("{orth}'");
            exc.insert(with_apos.clone(), vec![tok_norm(with_apos, norm)]);
        }
    }

    // Other contractions with leading apostrophe
    for &(stem, norm) in &[("em", "them"), ("ll", "will"), ("nuff", "enough")] {
        exc.insert(String::from(stem), vec![tok_norm(stem, norm)]);
        let with_apos = format!("'{stem}");
        exc.insert(with_apos.clone(), vec![tok_norm(with_apos, norm)]);
    }

    // Times: 1..=12 a.m./am/p.m./pm
    for h in 1..=12 {
        let h_str = h.to_string();
        for period in ["a.m.", "am"] {
            exc.insert(
                format!("{h_str}{period}"),
                vec![tok(&h_str), tok_norm(period, "a.m.")],
            );
        }
        for period in ["p.m.", "pm"] {
            exc.insert(
                format!("{h_str}{period}"),
                vec![tok(&h_str), tok_norm(period, "p.m.")],
            );
        }
    }

    // Multi-token miscellaneous contractions
    type MultiTokenExc<'a> = (&'a str, &'a [(&'a str, Option<&'a str>)]);
    let other_exc: &[MultiTokenExc<'_>] = &[
        ("y'all", &[("y'", Some("you")), ("all", None)]),
        ("yall", &[("y", Some("you")), ("all", None)]),
        (
            "how'd'y",
            &[("how", None), ("'d", None), ("'y", Some("you"))],
        ),
        (
            "How'd'y",
            &[("How", Some("how")), ("'d", None), ("'y", Some("you"))],
        ),
        ("not've", &[("not", None), ("'ve", Some("have"))]),
        ("notve", &[("not", None), ("ve", Some("have"))]),
        ("Not've", &[("Not", Some("not")), ("'ve", Some("have"))]),
        ("Notve", &[("Not", Some("not")), ("ve", Some("have"))]),
        ("cannot", &[("can", None), ("not", None)]),
        ("Cannot", &[("Can", Some("can")), ("not", None)]),
        ("gonna", &[("gon", Some("going")), ("na", Some("to"))]),
        ("Gonna", &[("Gon", Some("going")), ("na", Some("to"))]),
        ("gotta", &[("got", None), ("ta", Some("to"))]),
        ("Gotta", &[("Got", Some("got")), ("ta", Some("to"))]),
        ("let's", &[("let", None), ("'s", Some("us"))]),
        ("Let's", &[("Let", Some("let")), ("'s", Some("us"))]),
        ("c'mon", &[("c'm", Some("come")), ("on", None)]),
        ("C'mon", &[("C'm", Some("come")), ("on", None)]),
    ];
    for &(key, parts) in other_exc {
        let tokens = parts
            .iter()
            .map(|&(orth, norm)| match norm {
                Some(n) => tok_norm(orth, n),
                None => tok(orth),
            })
            .collect();
        exc.insert(String::from(key), tokens);
    }

    // Single-token entries with NORM
    let single_norm: &[(&str, &str)] = &[
        ("'S", "'s"),
        ("'s", "'s"),
        ("\u{2018}S", "'s"),
        ("\u{2018}s", "'s"),
        ("and/or", "and/or"),
        ("w/o", "without"),
        ("'re", "are"),
        ("'Cause", "because"),
        ("'cause", "because"),
        ("'cos", "because"),
        ("'Cos", "because"),
        ("'coz", "because"),
        ("'Coz", "because"),
        ("'cuz", "because"),
        ("'Cuz", "because"),
        ("'bout", "about"),
        ("ma'am", "madam"),
        ("Ma'am", "madam"),
        ("o'clock", "o'clock"),
        ("O'clock", "o'clock"),
        ("lovin'", "loving"),
        ("Lovin'", "loving"),
        ("lovin", "loving"),
        ("Lovin", "loving"),
        ("havin'", "having"),
        ("Havin'", "having"),
        ("havin", "having"),
        ("Havin", "having"),
        ("doin'", "doing"),
        ("Doin'", "doing"),
        ("doin", "doing"),
        ("Doin", "doing"),
        ("goin'", "going"),
        ("Goin'", "going"),
        ("goin", "going"),
        ("Goin", "going"),
        ("Mt.", "Mount"),
        ("Ak.", "Alaska"),
        ("Ala.", "Alabama"),
        ("Apr.", "April"),
        ("Ariz.", "Arizona"),
        ("Ark.", "Arkansas"),
        ("Aug.", "August"),
        ("Calif.", "California"),
        ("Colo.", "Colorado"),
        ("Conn.", "Connecticut"),
        ("Dec.", "December"),
        ("Del.", "Delaware"),
        ("Feb.", "February"),
        ("Fla.", "Florida"),
        ("Ga.", "Georgia"),
        ("Ia.", "Iowa"),
        ("Id.", "Idaho"),
        ("Ill.", "Illinois"),
        ("Ind.", "Indiana"),
        ("Jan.", "January"),
        ("Jul.", "July"),
        ("Jun.", "June"),
        ("Kan.", "Kansas"),
        ("Kans.", "Kansas"),
        ("Ky.", "Kentucky"),
        ("La.", "Louisiana"),
        ("Mar.", "March"),
        ("Mass.", "Massachusetts"),
        ("Mich.", "Michigan"),
        ("Minn.", "Minnesota"),
        ("Miss.", "Mississippi"),
        ("N.C.", "North Carolina"),
        ("N.D.", "North Dakota"),
        ("N.H.", "New Hampshire"),
        ("N.J.", "New Jersey"),
        ("N.M.", "New Mexico"),
        ("N.Y.", "New York"),
        ("Neb.", "Nebraska"),
        ("Nebr.", "Nebraska"),
        ("Nev.", "Nevada"),
        ("Nov.", "November"),
        ("Oct.", "October"),
        ("Okla.", "Oklahoma"),
        ("Ore.", "Oregon"),
        ("Pa.", "Pennsylvania"),
        ("S.C.", "South Carolina"),
        ("Sep.", "September"),
        ("Sept.", "September"),
        ("Tenn.", "Tennessee"),
        ("Va.", "Virginia"),
        ("Wash.", "Washington"),
        ("Wis.", "Wisconsin"),
    ];
    for &(orth, norm) in single_norm {
        exc.insert(String::from(orth), vec![tok_norm(orth, norm)]);
    }

    // Single-token abbreviations (ORTH only)
    let single_orth: &[&str] = &[
        "'d", "a.m.", "Adm.", "Bros.", "co.", "Co.", "Corp.", "D.C.", "Dr.", "e.g.", "E.g.",
        "E.G.", "Gen.", "Gov.", "i.e.", "I.e.", "I.E.", "Inc.", "Jr.", "Ltd.", "Md.", "Messrs.",
        "Mo.", "Mont.", "Mr.", "Mrs.", "Ms.", "p.m.", "Ph.D.", "Prof.", "Rep.", "Rev.", "Sen.",
        "St.", "vs.", "v.s.",
    ];
    for &orth in single_orth {
        exc.insert(String::from(orth), vec![tok(orth)]);
    }

    // Remove ambiguous words matching real English lexemes
    let exclude = [
        "Ill", "ill", "Its", "its", "Hell", "hell", "Shell", "shell", "Shed", "shed", "were",
        "Were", "Well", "well", "Whore", "whore",
    ];
    for key in exclude {
        exc.remove(key);
    }

    exc
}

/// Build the full English `TOKENIZER_EXCEPTIONS` table (`BASE_EXCEPTIONS` updated with
/// [`en_tokenizer_exceptions`], totaling 988 entries).
#[must_use]
pub fn tokenizer_exceptions() -> BTreeMap<String, Vec<SpecialCaseToken>> {
    let mut combined = base_exceptions();
    for (key, value) in en_tokenizer_exceptions() {
        combined.insert(key, value);
    }
    combined
}
