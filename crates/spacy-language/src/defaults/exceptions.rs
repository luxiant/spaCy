//! Language-neutral URL pattern and base tokenizer exceptions matching `spacy/lang/tokenizer_exceptions.py`.

use std::collections::BTreeMap;

use crate::tokenizer::SpecialCaseToken;

use super::char_classes::alpha_lower;

// DD:DQ-61 — Port URL_PATTERN and all 176 BASE_EXCEPTIONS deterministically from spaCy.

const EMOTICONS_RAW: &str = r"
:)
:-)
:))
:-))
:)))
:-)))
(:
(-:
=)
(=
:]
:-]
[:
[-:
[=
=]
:o)
(o:
:}
:-}
8)
8-)
(-8
;)
;-)
(;
(-;
:(
:-(
:((
:-((
:(((
:-(((
):
)-:
=(
>:(
:')
:'-)
:'(
:'-(
:/
:-/
=/
=|
:|
:-|
]=
=[
:1
:P
:-P
:p
:-p
:O
:-O
:o
:-o
:0
:-0
:()
>:o
:*
:-*
:3
:-3
=3
:>
:->
:X
:-X
:x
:-x
:D
:-D
;D
;-D
=D
xD
XD
xDD
XDD
8D
8-D

^_^
^__^
^___^
>.<
>.>
<.<
._.
;_;
-_-
-__-
v.v
V.V
v_v
V_V
o_o
o_O
O_o
O_O
0_o
o_0
0_0
o.O
O.o
O.O
o.o
0.0
o.0
0.o
@_@
<3
<33
<333
</3
(^_^)
(-_-)
(._.)
(>_<)
(*_*)
(¬_¬)
ಠ_ಠ
ಠ︵ಠ
(ಠ_ಠ)
¯\(ツ)/¯
(╯°□°）╯︵┻━┻
><(((*>
";

/// Return the default URL matching regex pattern (`"(?u)" + URL_PATTERN`).
#[must_use]
pub fn url_pattern() -> String {
    let al = alpha_lower();
    let prefix = concat!(
        r"(?u)^",
        r"(?:(?:[\w\+\-\.]{2,})://)?",
        r"(?:\S+(?::\S*)?@)?",
        r"(?:",
        r"(?!(?:10|127)(?:\.\d{1,3}){3})",
        r"(?!(?:169\.254|192\.168)(?:\.\d{1,3}){2})",
        r"(?!172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2})",
        r"(?:[1-9]\d?|1\d\d|2[01]\d|22[0-3])",
        r"(?:\.(?:1?\d{1,2}|2[0-4]\d|25[0-5])){2}",
        r"(?:\.(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-4]))",
        r"|",
        r"(?:",
        r"(?:",
        r"[A-Za-z0-9\u00a1-\uffff]",
        r"[A-Za-z0-9\u00a1-\uffff_-]{0,62}",
        r")?",
        r"[A-Za-z0-9\u00a1-\uffff]\.",
        r")+",
        r"(?:[",
    );
    let suffix = concat!(r"]{2,63})", r")", r"(?::\d{2,5})?", r"(?:[/?#]\S*)?", r"$");
    let mut out = String::with_capacity(prefix.len() + al.len() + suffix.len());
    out.push_str(prefix);
    out.push_str(&al);
    out.push_str(suffix);
    out
}

/// Build the deterministic map of 176 language-neutral base tokenizer exceptions (`BASE_EXCEPTIONS`).
#[must_use]
pub fn base_exceptions() -> BTreeMap<String, Vec<SpecialCaseToken>> {
    let mut map: BTreeMap<String, Vec<SpecialCaseToken>> = BTreeMap::new();

    for orth in [" ", "\t", r"\t", "\n", r"\n", "\u{2014}"] {
        map.insert(String::from(orth), vec![SpecialCaseToken::orth(orth)]);
    }
    map.insert(
        String::from("\u{00a0}"),
        vec![SpecialCaseToken::with_norm("\u{00a0}", "  ")],
    );

    for orth in [
        "'", r#"\")"#, "<space>", "''", "C++", "a.", "b.", "c.", "d.", "e.", "f.", "g.", "h.",
        "i.", "j.", "k.", "l.", "m.", "n.", "o.", "p.", "q.", "r.", "s.", "t.", "u.", "v.", "w.",
        "x.", "y.", "z.", "ä.", "ö.", "ü.",
    ] {
        map.insert(String::from(orth), vec![SpecialCaseToken::orth(orth)]);
    }

    for emoticon in EMOTICONS_RAW.split_whitespace() {
        map.insert(
            String::from(emoticon),
            vec![SpecialCaseToken::orth(emoticon)],
        );
    }

    for unit in ['c', 'f', 'k', 'C', 'F', 'K'] {
        let unit_str = unit.to_string();
        let key = format!("°{unit_str}.");
        map.insert(
            key,
            vec![
                SpecialCaseToken::orth("°"),
                SpecialCaseToken::orth(unit_str),
                SpecialCaseToken::orth("."),
            ],
        );
    }

    map
}
