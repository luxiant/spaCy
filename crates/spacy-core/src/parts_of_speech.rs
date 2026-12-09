//! Universal Dependencies part-of-speech tag enum matching Python spaCy's `parts_of_speech.pxd`.

// DD:DQ-30 — Model closed universal POS tags as a #[repr(u64)] enum with explicit conversions.
// DD:DQ-31 — Align universal POS integer discriminants with original spacy/parts_of_speech.pxd.

/// Universal part-of-speech tag (`univ_pos_t` in Python spaCy).
///
/// Every non-zero variant shares its exact `u64` discriminant with the
/// corresponding constant in [`crate::symbols`].
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Pos {
    /// Unset or empty part-of-speech tag (`""`).
    NoTag = 0,
    /// Adjective (`"ADJ"`).
    Adj = 84,
    /// Adposition (`"ADP"`).
    Adp = 85,
    /// Adverb (`"ADV"`).
    Adv = 86,
    /// Auxiliary (`"AUX"`).
    Aux = 87,
    /// Conjunction (`"CONJ"`).
    Conj = 88,
    /// Coordinating conjunction (`"CCONJ"`).
    Cconj = 89,
    /// Determiner (`"DET"`).
    Det = 90,
    /// Interjection (`"INTJ"`).
    Intj = 91,
    /// Noun (`"NOUN"`).
    Noun = 92,
    /// Numeral (`"NUM"`).
    Num = 93,
    /// Particle (`"PART"`).
    Part = 94,
    /// Pronoun (`"PRON"`).
    Pron = 95,
    /// Proper noun (`"PROPN"`).
    Propn = 96,
    /// Punctuation (`"PUNCT"`).
    Punct = 97,
    /// Subordinating conjunction (`"SCONJ"`).
    Sconj = 98,
    /// Symbol (`"SYM"`).
    Sym = 99,
    /// Verb (`"VERB"`).
    Verb = 100,
    /// Other (`"X"`).
    X = 101,
    /// End of line (`"EOL"`).
    Eol = 102,
    /// Whitespace (`"SPACE"`).
    Space = 103,
}

const ALL_POS: [Pos; 21] = [
    Pos::NoTag,
    Pos::Adj,
    Pos::Adp,
    Pos::Adv,
    Pos::Aux,
    Pos::Conj,
    Pos::Cconj,
    Pos::Det,
    Pos::Intj,
    Pos::Noun,
    Pos::Num,
    Pos::Part,
    Pos::Pron,
    Pos::Propn,
    Pos::Punct,
    Pos::Sconj,
    Pos::Sym,
    Pos::Verb,
    Pos::X,
    Pos::Eol,
    Pos::Space,
];

impl Pos {
    /// Return the exact `u64` spaCy symbol ID for this part-of-speech tag.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }

    /// Convert a raw spaCy integer ID into a [`Pos`] variant without silent fallback.
    #[must_use]
    pub const fn from_u64(id: u64) -> Option<Self> {
        match id {
            0 => Some(Self::NoTag),
            84 => Some(Self::Adj),
            85 => Some(Self::Adp),
            86 => Some(Self::Adv),
            87 => Some(Self::Aux),
            88 => Some(Self::Conj),
            89 => Some(Self::Cconj),
            90 => Some(Self::Det),
            91 => Some(Self::Intj),
            92 => Some(Self::Noun),
            93 => Some(Self::Num),
            94 => Some(Self::Part),
            95 => Some(Self::Pron),
            96 => Some(Self::Propn),
            97 => Some(Self::Punct),
            98 => Some(Self::Sconj),
            99 => Some(Self::Sym),
            100 => Some(Self::Verb),
            101 => Some(Self::X),
            102 => Some(Self::Eol),
            103 => Some(Self::Space),
            _ => None,
        }
    }

    /// Return the canonical spaCy string name for this part-of-speech tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoTag => "",
            Self::Adj => "ADJ",
            Self::Adp => "ADP",
            Self::Adv => "ADV",
            Self::Aux => "AUX",
            Self::Conj => "CONJ",
            Self::Cconj => "CCONJ",
            Self::Det => "DET",
            Self::Intj => "INTJ",
            Self::Noun => "NOUN",
            Self::Num => "NUM",
            Self::Part => "PART",
            Self::Pron => "PRON",
            Self::Propn => "PROPN",
            Self::Punct => "PUNCT",
            Self::Sconj => "SCONJ",
            Self::Sym => "SYM",
            Self::Verb => "VERB",
            Self::X => "X",
            Self::Eol => "EOL",
            Self::Space => "SPACE",
        }
    }

    /// Look up a [`Pos`] variant by its exact spaCy tag name (`""`, `"NOUN"`, `"VERB"`, etc.).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "" => Some(Self::NoTag),
            "ADJ" => Some(Self::Adj),
            "ADP" => Some(Self::Adp),
            "ADV" => Some(Self::Adv),
            "AUX" => Some(Self::Aux),
            "CONJ" => Some(Self::Conj),
            "CCONJ" => Some(Self::Cconj),
            "DET" => Some(Self::Det),
            "INTJ" => Some(Self::Intj),
            "NOUN" => Some(Self::Noun),
            "NUM" => Some(Self::Num),
            "PART" => Some(Self::Part),
            "PRON" => Some(Self::Pron),
            "PROPN" => Some(Self::Propn),
            "PUNCT" => Some(Self::Punct),
            "SCONJ" => Some(Self::Sconj),
            "SYM" => Some(Self::Sym),
            "VERB" => Some(Self::Verb),
            "X" => Some(Self::X),
            "EOL" => Some(Self::Eol),
            "SPACE" => Some(Self::Space),
            _ => None,
        }
    }

    /// Return a slice containing every [`Pos`] variant in ascending ID order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &ALL_POS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols;

    #[test]
    fn pos_variants_roundtrip_and_match_symbols() {
        assert_eq!(Pos::all().len(), 21);
        assert_eq!(Pos::NoTag.as_u64(), 0);
        assert_eq!(Pos::Adj.as_u64(), 84);
        assert_eq!(Pos::Noun.as_u64(), 92);
        assert_eq!(Pos::Punct.as_u64(), 97);
        assert_eq!(Pos::Verb.as_u64(), 100);
        assert_eq!(Pos::Space.as_u64(), 103);

        for &pos in Pos::all() {
            assert_eq!(Pos::from_u64(pos.as_u64()), Some(pos));
            assert_eq!(Pos::from_name(pos.as_str()), Some(pos));
            assert_eq!(symbols::name_from_id(pos.as_u64()), Some(pos.as_str()));
            assert_eq!(symbols::id_from_name(pos.as_str()), Some(pos.as_u64()));
        }

        assert_eq!(Pos::from_u64(1), None);
        assert_eq!(Pos::from_u64(104), None);
        assert_eq!(Pos::from_name("noun"), None);
        assert_eq!(Pos::from_name("UNKNOWN"), None);
    }
}
