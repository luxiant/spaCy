//! Lexical and token attribute identifiers matching Python spaCy's `attrs.pxd` and `attrs.pyx`.

use spacy_infra::error::{Result, SpacyError};

use crate::typedefs::{AttrT, FlagsT};

// DD:DQ-30 — Model closed attribute IDs as #[repr(u64)] AttrId with explicit conversions.
// DD:DQ-31 — Preserve exact Python spaCy attrs.pxd integer IDs and 64-bit flag bit indices.

/// Canonical IOB entity boundary string table (`("", "I", "O", "B")`).
pub const IOB_STRINGS: [&str; 4] = ["", "I", "O", "B"];

/// Token and lexical attribute identifier (`attr_id_t` in Python spaCy).
///
/// Values `1..=63` map directly to bit indices `1u64 << (attr as u64)` inside
/// [`crate::structs::LexemeData::flags`].
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttrId {
    /// Empty or null attribute (`0`).
    NullAttr = 0,
    /// Alphabetic character flag (`1`).
    IsAlpha = 1,
    /// ASCII character flag (`2`).
    IsAscii = 2,
    /// Digit character flag (`3`).
    IsDigit = 3,
    /// Lowercase flag (`4`).
    IsLower = 4,
    /// Punctuation flag (`5`).
    IsPunct = 5,
    /// Whitespace flag (`6`).
    IsSpace = 6,
    /// Titlecase flag (`7`).
    IsTitle = 7,
    /// Uppercase flag (`8`).
    IsUpper = 8,
    /// URL-like flag (`9`).
    LikeUrl = 9,
    /// Number-like flag (`10`).
    LikeNum = 10,
    /// Email-like flag (`11`).
    LikeEmail = 11,
    /// Stop word flag (`12`).
    IsStop = 12,
    /// Legacy OOV flag bit (`13`, alias `"IS_OOV"`).
    IsOovDeprecated = 13,
    /// Bracket flag (`14`).
    IsBracket = 14,
    /// Quote flag (`15`).
    IsQuote = 15,
    /// Left punctuation flag (`16`).
    IsLeftPunct = 16,
    /// Right punctuation flag (`17`).
    IsRightPunct = 17,
    /// Currency symbol flag (`18`).
    IsCurrency = 18,
    /// Custom user flag bit `19`.
    Flag19 = 19,
    /// Custom user flag bit `20`.
    Flag20 = 20,
    /// Custom user flag bit `21`.
    Flag21 = 21,
    /// Custom user flag bit `22`.
    Flag22 = 22,
    /// Custom user flag bit `23`.
    Flag23 = 23,
    /// Custom user flag bit `24`.
    Flag24 = 24,
    /// Custom user flag bit `25`.
    Flag25 = 25,
    /// Custom user flag bit `26`.
    Flag26 = 26,
    /// Custom user flag bit `27`.
    Flag27 = 27,
    /// Custom user flag bit `28`.
    Flag28 = 28,
    /// Custom user flag bit `29`.
    Flag29 = 29,
    /// Custom user flag bit `30`.
    Flag30 = 30,
    /// Custom user flag bit `31`.
    Flag31 = 31,
    /// Custom user flag bit `32`.
    Flag32 = 32,
    /// Custom user flag bit `33`.
    Flag33 = 33,
    /// Custom user flag bit `34`.
    Flag34 = 34,
    /// Custom user flag bit `35`.
    Flag35 = 35,
    /// Custom user flag bit `36`.
    Flag36 = 36,
    /// Custom user flag bit `37`.
    Flag37 = 37,
    /// Custom user flag bit `38`.
    Flag38 = 38,
    /// Custom user flag bit `39`.
    Flag39 = 39,
    /// Custom user flag bit `40`.
    Flag40 = 40,
    /// Custom user flag bit `41`.
    Flag41 = 41,
    /// Custom user flag bit `42`.
    Flag42 = 42,
    /// Custom user flag bit `43`.
    Flag43 = 43,
    /// Custom user flag bit `44`.
    Flag44 = 44,
    /// Custom user flag bit `45`.
    Flag45 = 45,
    /// Custom user flag bit `46`.
    Flag46 = 46,
    /// Custom user flag bit `47`.
    Flag47 = 47,
    /// Custom user flag bit `48`.
    Flag48 = 48,
    /// Custom user flag bit `49`.
    Flag49 = 49,
    /// Custom user flag bit `50`.
    Flag50 = 50,
    /// Custom user flag bit `51`.
    Flag51 = 51,
    /// Custom user flag bit `52`.
    Flag52 = 52,
    /// Custom user flag bit `53`.
    Flag53 = 53,
    /// Custom user flag bit `54`.
    Flag54 = 54,
    /// Custom user flag bit `55`.
    Flag55 = 55,
    /// Custom user flag bit `56`.
    Flag56 = 56,
    /// Custom user flag bit `57`.
    Flag57 = 57,
    /// Custom user flag bit `58`.
    Flag58 = 58,
    /// Custom user flag bit `59`.
    Flag59 = 59,
    /// Custom user flag bit `60`.
    Flag60 = 60,
    /// Custom user flag bit `61`.
    Flag61 = 61,
    /// Custom user flag bit `62`.
    Flag62 = 62,
    /// Custom user flag bit `63`.
    Flag63 = 63,
    /// Lexical rank / vector row ID (`64`).
    Id = 64,
    /// Verbatim text hash (`65`).
    Orth = 65,
    /// Lowercase form hash (`66`).
    Lower = 66,
    /// Normalized form hash (`67`).
    Norm = 67,
    /// Word shape hash (`68`).
    Shape = 68,
    /// Prefix hash (`69`).
    Prefix = 69,
    /// Suffix hash (`70`).
    Suffix = 70,
    /// Character length (`71`).
    Length = 71,
    /// Brown cluster ID (`72`).
    Cluster = 72,
    /// Lemma hash (`73`).
    Lemma = 73,
    /// Coarse Universal POS tag (`74`).
    Pos = 74,
    /// Fine-grained POS tag (`75`).
    Tag = 75,
    /// Dependency relation label (`76`).
    Dep = 76,
    /// Named entity IOB code (`77`).
    EntIob = 77,
    /// Named entity type label (`78`).
    EntType = 78,
    /// Syntactic head offset (`79`).
    Head = 79,
    /// Sentence start marker (`80`).
    SentStart = 80,
    /// Trailing space indicator (`81`).
    Spacy = 81,
    /// Log probability attribute (`82`).
    Prob = 82,
    /// Language code hash (`83`).
    Lang = 83,
    /// Knowledge base entity identifier (`452`).
    EntKbId = 452,
    /// Morphological analysis hash (`453`).
    Morph = 453,
    /// Entity identifier (`454`).
    EntId = 454,
    /// Character offset index (`455`).
    Idx = 455,
    /// Sentence end marker (`456`).
    SentEnd = 456,
}

const ALL_ATTRS: [AttrId; 89] = [
    AttrId::NullAttr,
    AttrId::IsAlpha,
    AttrId::IsAscii,
    AttrId::IsDigit,
    AttrId::IsLower,
    AttrId::IsPunct,
    AttrId::IsSpace,
    AttrId::IsTitle,
    AttrId::IsUpper,
    AttrId::LikeUrl,
    AttrId::LikeNum,
    AttrId::LikeEmail,
    AttrId::IsStop,
    AttrId::IsOovDeprecated,
    AttrId::IsBracket,
    AttrId::IsQuote,
    AttrId::IsLeftPunct,
    AttrId::IsRightPunct,
    AttrId::IsCurrency,
    AttrId::Flag19,
    AttrId::Flag20,
    AttrId::Flag21,
    AttrId::Flag22,
    AttrId::Flag23,
    AttrId::Flag24,
    AttrId::Flag25,
    AttrId::Flag26,
    AttrId::Flag27,
    AttrId::Flag28,
    AttrId::Flag29,
    AttrId::Flag30,
    AttrId::Flag31,
    AttrId::Flag32,
    AttrId::Flag33,
    AttrId::Flag34,
    AttrId::Flag35,
    AttrId::Flag36,
    AttrId::Flag37,
    AttrId::Flag38,
    AttrId::Flag39,
    AttrId::Flag40,
    AttrId::Flag41,
    AttrId::Flag42,
    AttrId::Flag43,
    AttrId::Flag44,
    AttrId::Flag45,
    AttrId::Flag46,
    AttrId::Flag47,
    AttrId::Flag48,
    AttrId::Flag49,
    AttrId::Flag50,
    AttrId::Flag51,
    AttrId::Flag52,
    AttrId::Flag53,
    AttrId::Flag54,
    AttrId::Flag55,
    AttrId::Flag56,
    AttrId::Flag57,
    AttrId::Flag58,
    AttrId::Flag59,
    AttrId::Flag60,
    AttrId::Flag61,
    AttrId::Flag62,
    AttrId::Flag63,
    AttrId::Id,
    AttrId::Orth,
    AttrId::Lower,
    AttrId::Norm,
    AttrId::Shape,
    AttrId::Prefix,
    AttrId::Suffix,
    AttrId::Length,
    AttrId::Cluster,
    AttrId::Lemma,
    AttrId::Pos,
    AttrId::Tag,
    AttrId::Dep,
    AttrId::EntIob,
    AttrId::EntType,
    AttrId::Head,
    AttrId::SentStart,
    AttrId::Spacy,
    AttrId::Prob,
    AttrId::Lang,
    AttrId::EntKbId,
    AttrId::Morph,
    AttrId::EntId,
    AttrId::Idx,
    AttrId::SentEnd,
];

impl AttrId {
    /// Return the exact `u64` spaCy attribute identifier.
    #[must_use]
    pub const fn as_u64(self) -> AttrT {
        self as AttrT
    }

    /// Convert a raw `u64` attribute code into an [`AttrId`] without silent fallback.
    #[must_use]
    pub const fn from_u64(id: AttrT) -> Option<Self> {
        match id {
            0 => Some(Self::NullAttr),
            1 => Some(Self::IsAlpha),
            2 => Some(Self::IsAscii),
            3 => Some(Self::IsDigit),
            4 => Some(Self::IsLower),
            5 => Some(Self::IsPunct),
            6 => Some(Self::IsSpace),
            7 => Some(Self::IsTitle),
            8 => Some(Self::IsUpper),
            9 => Some(Self::LikeUrl),
            10 => Some(Self::LikeNum),
            11 => Some(Self::LikeEmail),
            12 => Some(Self::IsStop),
            13 => Some(Self::IsOovDeprecated),
            14 => Some(Self::IsBracket),
            15 => Some(Self::IsQuote),
            16 => Some(Self::IsLeftPunct),
            17 => Some(Self::IsRightPunct),
            18 => Some(Self::IsCurrency),
            19 => Some(Self::Flag19),
            20 => Some(Self::Flag20),
            21 => Some(Self::Flag21),
            22 => Some(Self::Flag22),
            23 => Some(Self::Flag23),
            24 => Some(Self::Flag24),
            25 => Some(Self::Flag25),
            26 => Some(Self::Flag26),
            27 => Some(Self::Flag27),
            28 => Some(Self::Flag28),
            29 => Some(Self::Flag29),
            30 => Some(Self::Flag30),
            31 => Some(Self::Flag31),
            32 => Some(Self::Flag32),
            33 => Some(Self::Flag33),
            34 => Some(Self::Flag34),
            35 => Some(Self::Flag35),
            36 => Some(Self::Flag36),
            37 => Some(Self::Flag37),
            38 => Some(Self::Flag38),
            39 => Some(Self::Flag39),
            40 => Some(Self::Flag40),
            41 => Some(Self::Flag41),
            42 => Some(Self::Flag42),
            43 => Some(Self::Flag43),
            44 => Some(Self::Flag44),
            45 => Some(Self::Flag45),
            46 => Some(Self::Flag46),
            47 => Some(Self::Flag47),
            48 => Some(Self::Flag48),
            49 => Some(Self::Flag49),
            50 => Some(Self::Flag50),
            51 => Some(Self::Flag51),
            52 => Some(Self::Flag52),
            53 => Some(Self::Flag53),
            54 => Some(Self::Flag54),
            55 => Some(Self::Flag55),
            56 => Some(Self::Flag56),
            57 => Some(Self::Flag57),
            58 => Some(Self::Flag58),
            59 => Some(Self::Flag59),
            60 => Some(Self::Flag60),
            61 => Some(Self::Flag61),
            62 => Some(Self::Flag62),
            63 => Some(Self::Flag63),
            64 => Some(Self::Id),
            65 => Some(Self::Orth),
            66 => Some(Self::Lower),
            67 => Some(Self::Norm),
            68 => Some(Self::Shape),
            69 => Some(Self::Prefix),
            70 => Some(Self::Suffix),
            71 => Some(Self::Length),
            72 => Some(Self::Cluster),
            73 => Some(Self::Lemma),
            74 => Some(Self::Pos),
            75 => Some(Self::Tag),
            76 => Some(Self::Dep),
            77 => Some(Self::EntIob),
            78 => Some(Self::EntType),
            79 => Some(Self::Head),
            80 => Some(Self::SentStart),
            81 => Some(Self::Spacy),
            82 => Some(Self::Prob),
            83 => Some(Self::Lang),
            452 => Some(Self::EntKbId),
            453 => Some(Self::Morph),
            454 => Some(Self::EntId),
            455 => Some(Self::Idx),
            456 => Some(Self::SentEnd),
            _ => None,
        }
    }

    /// Return the canonical spaCy string name for this attribute.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NullAttr => "",
            Self::IsAlpha => "IS_ALPHA",
            Self::IsAscii => "IS_ASCII",
            Self::IsDigit => "IS_DIGIT",
            Self::IsLower => "IS_LOWER",
            Self::IsPunct => "IS_PUNCT",
            Self::IsSpace => "IS_SPACE",
            Self::IsTitle => "IS_TITLE",
            Self::IsUpper => "IS_UPPER",
            Self::LikeUrl => "LIKE_URL",
            Self::LikeNum => "LIKE_NUM",
            Self::LikeEmail => "LIKE_EMAIL",
            Self::IsStop => "IS_STOP",
            Self::IsOovDeprecated => "IS_OOV_DEPRECATED",
            Self::IsBracket => "IS_BRACKET",
            Self::IsQuote => "IS_QUOTE",
            Self::IsLeftPunct => "IS_LEFT_PUNCT",
            Self::IsRightPunct => "IS_RIGHT_PUNCT",
            Self::IsCurrency => "IS_CURRENCY",
            Self::Flag19 => "FLAG19",
            Self::Flag20 => "FLAG20",
            Self::Flag21 => "FLAG21",
            Self::Flag22 => "FLAG22",
            Self::Flag23 => "FLAG23",
            Self::Flag24 => "FLAG24",
            Self::Flag25 => "FLAG25",
            Self::Flag26 => "FLAG26",
            Self::Flag27 => "FLAG27",
            Self::Flag28 => "FLAG28",
            Self::Flag29 => "FLAG29",
            Self::Flag30 => "FLAG30",
            Self::Flag31 => "FLAG31",
            Self::Flag32 => "FLAG32",
            Self::Flag33 => "FLAG33",
            Self::Flag34 => "FLAG34",
            Self::Flag35 => "FLAG35",
            Self::Flag36 => "FLAG36",
            Self::Flag37 => "FLAG37",
            Self::Flag38 => "FLAG38",
            Self::Flag39 => "FLAG39",
            Self::Flag40 => "FLAG40",
            Self::Flag41 => "FLAG41",
            Self::Flag42 => "FLAG42",
            Self::Flag43 => "FLAG43",
            Self::Flag44 => "FLAG44",
            Self::Flag45 => "FLAG45",
            Self::Flag46 => "FLAG46",
            Self::Flag47 => "FLAG47",
            Self::Flag48 => "FLAG48",
            Self::Flag49 => "FLAG49",
            Self::Flag50 => "FLAG50",
            Self::Flag51 => "FLAG51",
            Self::Flag52 => "FLAG52",
            Self::Flag53 => "FLAG53",
            Self::Flag54 => "FLAG54",
            Self::Flag55 => "FLAG55",
            Self::Flag56 => "FLAG56",
            Self::Flag57 => "FLAG57",
            Self::Flag58 => "FLAG58",
            Self::Flag59 => "FLAG59",
            Self::Flag60 => "FLAG60",
            Self::Flag61 => "FLAG61",
            Self::Flag62 => "FLAG62",
            Self::Flag63 => "FLAG63",
            Self::Id => "ID",
            Self::Orth => "ORTH",
            Self::Lower => "LOWER",
            Self::Norm => "NORM",
            Self::Shape => "SHAPE",
            Self::Prefix => "PREFIX",
            Self::Suffix => "SUFFIX",
            Self::Length => "LENGTH",
            Self::Cluster => "CLUSTER",
            Self::Lemma => "LEMMA",
            Self::Pos => "POS",
            Self::Tag => "TAG",
            Self::Dep => "DEP",
            Self::EntIob => "ENT_IOB",
            Self::EntType => "ENT_TYPE",
            Self::Head => "HEAD",
            Self::SentStart => "SENT_START",
            Self::Spacy => "SPACY",
            Self::Prob => "PROB",
            Self::Lang => "LANG",
            Self::EntKbId => "ENT_KB_ID",
            Self::Morph => "MORPH",
            Self::EntId => "ENT_ID",
            Self::Idx => "IDX",
            Self::SentEnd => "SENT_END",
        }
    }

    /// Look up an [`AttrId`] by name (case-insensitive, supporting `"IS_OOV"` alias for bit 13).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if name.is_empty() {
            return Some(Self::NullAttr);
        }
        let upper = name.to_ascii_uppercase();
        match upper.as_str() {
            "IS_ALPHA" => Some(Self::IsAlpha),
            "IS_ASCII" => Some(Self::IsAscii),
            "IS_DIGIT" => Some(Self::IsDigit),
            "IS_LOWER" => Some(Self::IsLower),
            "IS_PUNCT" => Some(Self::IsPunct),
            "IS_SPACE" => Some(Self::IsSpace),
            "IS_TITLE" => Some(Self::IsTitle),
            "IS_UPPER" => Some(Self::IsUpper),
            "LIKE_URL" => Some(Self::LikeUrl),
            "LIKE_NUM" => Some(Self::LikeNum),
            "LIKE_EMAIL" => Some(Self::LikeEmail),
            "IS_STOP" => Some(Self::IsStop),
            "IS_OOV_DEPRECATED" | "IS_OOV" => Some(Self::IsOovDeprecated),
            "IS_BRACKET" => Some(Self::IsBracket),
            "IS_QUOTE" => Some(Self::IsQuote),
            "IS_LEFT_PUNCT" => Some(Self::IsLeftPunct),
            "IS_RIGHT_PUNCT" => Some(Self::IsRightPunct),
            "IS_CURRENCY" => Some(Self::IsCurrency),
            "FLAG19" => Some(Self::Flag19),
            "FLAG20" => Some(Self::Flag20),
            "FLAG21" => Some(Self::Flag21),
            "FLAG22" => Some(Self::Flag22),
            "FLAG23" => Some(Self::Flag23),
            "FLAG24" => Some(Self::Flag24),
            "FLAG25" => Some(Self::Flag25),
            "FLAG26" => Some(Self::Flag26),
            "FLAG27" => Some(Self::Flag27),
            "FLAG28" => Some(Self::Flag28),
            "FLAG29" => Some(Self::Flag29),
            "FLAG30" => Some(Self::Flag30),
            "FLAG31" => Some(Self::Flag31),
            "FLAG32" => Some(Self::Flag32),
            "FLAG33" => Some(Self::Flag33),
            "FLAG34" => Some(Self::Flag34),
            "FLAG35" => Some(Self::Flag35),
            "FLAG36" => Some(Self::Flag36),
            "FLAG37" => Some(Self::Flag37),
            "FLAG38" => Some(Self::Flag38),
            "FLAG39" => Some(Self::Flag39),
            "FLAG40" => Some(Self::Flag40),
            "FLAG41" => Some(Self::Flag41),
            "FLAG42" => Some(Self::Flag42),
            "FLAG43" => Some(Self::Flag43),
            "FLAG44" => Some(Self::Flag44),
            "FLAG45" => Some(Self::Flag45),
            "FLAG46" => Some(Self::Flag46),
            "FLAG47" => Some(Self::Flag47),
            "FLAG48" => Some(Self::Flag48),
            "FLAG49" => Some(Self::Flag49),
            "FLAG50" => Some(Self::Flag50),
            "FLAG51" => Some(Self::Flag51),
            "FLAG52" => Some(Self::Flag52),
            "FLAG53" => Some(Self::Flag53),
            "FLAG54" => Some(Self::Flag54),
            "FLAG55" => Some(Self::Flag55),
            "FLAG56" => Some(Self::Flag56),
            "FLAG57" => Some(Self::Flag57),
            "FLAG58" => Some(Self::Flag58),
            "FLAG59" => Some(Self::Flag59),
            "FLAG60" => Some(Self::Flag60),
            "FLAG61" => Some(Self::Flag61),
            "FLAG62" => Some(Self::Flag62),
            "FLAG63" => Some(Self::Flag63),
            "ID" => Some(Self::Id),
            "ORTH" => Some(Self::Orth),
            "LOWER" => Some(Self::Lower),
            "NORM" => Some(Self::Norm),
            "SHAPE" => Some(Self::Shape),
            "PREFIX" => Some(Self::Prefix),
            "SUFFIX" => Some(Self::Suffix),
            "LENGTH" => Some(Self::Length),
            "CLUSTER" => Some(Self::Cluster),
            "LEMMA" => Some(Self::Lemma),
            "POS" => Some(Self::Pos),
            "TAG" => Some(Self::Tag),
            "DEP" => Some(Self::Dep),
            "ENT_IOB" => Some(Self::EntIob),
            "ENT_TYPE" => Some(Self::EntType),
            "HEAD" => Some(Self::Head),
            "SENT_START" => Some(Self::SentStart),
            "SPACY" => Some(Self::Spacy),
            "PROB" => Some(Self::Prob),
            "LANG" => Some(Self::Lang),
            "ENT_KB_ID" => Some(Self::EntKbId),
            "MORPH" => Some(Self::Morph),
            "ENT_ID" => Some(Self::EntId),
            "IDX" => Some(Self::Idx),
            "SENT_END" => Some(Self::SentEnd),
            _ => None,
        }
    }

    /// Return the 64-bit flag bitmask (`1u64 << id`) for boolean lexical flag attributes (`1..=63`).
    #[must_use]
    pub const fn flag_bit(self) -> Option<FlagsT> {
        let id = self as u64;
        if id >= 1 && id < 64 {
            Some(1u64 << id)
        } else {
            None
        }
    }

    /// Return a slice containing every [`AttrId`] variant in ascending ID order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &ALL_ATTRS
    }
}

/// Convert a string attribute name into its [`AttrId`], rejecting unknown names.
pub fn intify_attr(name: &str) -> Result<AttrId> {
    AttrId::from_name(name).ok_or_else(|| SpacyError::UnknownVocabulary {
        vocabulary: "attr",
        value: name.to_string(),
    })
}

/// Module-level `AttrT` constant mirroring `spacy.attrs.NULL_ATTR`.
pub const NULL_ATTR: AttrT = AttrId::NullAttr.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_ALPHA`.
pub const IS_ALPHA: AttrT = AttrId::IsAlpha.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_ASCII`.
pub const IS_ASCII: AttrT = AttrId::IsAscii.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_DIGIT`.
pub const IS_DIGIT: AttrT = AttrId::IsDigit.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_LOWER`.
pub const IS_LOWER: AttrT = AttrId::IsLower.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_PUNCT`.
pub const IS_PUNCT: AttrT = AttrId::IsPunct.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_SPACE`.
pub const IS_SPACE: AttrT = AttrId::IsSpace.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_TITLE`.
pub const IS_TITLE: AttrT = AttrId::IsTitle.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_UPPER`.
pub const IS_UPPER: AttrT = AttrId::IsUpper.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LIKE_URL`.
pub const LIKE_URL: AttrT = AttrId::LikeUrl.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LIKE_NUM`.
pub const LIKE_NUM: AttrT = AttrId::LikeNum.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LIKE_EMAIL`.
pub const LIKE_EMAIL: AttrT = AttrId::LikeEmail.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_STOP`.
pub const IS_STOP: AttrT = AttrId::IsStop.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_OOV_DEPRECATED`.
pub const IS_OOV_DEPRECATED: AttrT = AttrId::IsOovDeprecated.as_u64();
/// Compatibility alias for `IS_OOV_DEPRECATED` (bit 13).
pub const IS_OOV: AttrT = AttrId::IsOovDeprecated.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_BRACKET`.
pub const IS_BRACKET: AttrT = AttrId::IsBracket.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_QUOTE`.
pub const IS_QUOTE: AttrT = AttrId::IsQuote.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_LEFT_PUNCT`.
pub const IS_LEFT_PUNCT: AttrT = AttrId::IsLeftPunct.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_RIGHT_PUNCT`.
pub const IS_RIGHT_PUNCT: AttrT = AttrId::IsRightPunct.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IS_CURRENCY`.
pub const IS_CURRENCY: AttrT = AttrId::IsCurrency.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.ID`.
pub const ID: AttrT = AttrId::Id.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.ORTH`.
pub const ORTH: AttrT = AttrId::Orth.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LOWER`.
pub const LOWER: AttrT = AttrId::Lower.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.NORM`.
pub const NORM: AttrT = AttrId::Norm.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.SHAPE`.
pub const SHAPE: AttrT = AttrId::Shape.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.PREFIX`.
pub const PREFIX: AttrT = AttrId::Prefix.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.SUFFIX`.
pub const SUFFIX: AttrT = AttrId::Suffix.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LENGTH`.
pub const LENGTH: AttrT = AttrId::Length.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.CLUSTER`.
pub const CLUSTER: AttrT = AttrId::Cluster.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LEMMA`.
pub const LEMMA: AttrT = AttrId::Lemma.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.POS`.
pub const POS: AttrT = AttrId::Pos.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.TAG`.
pub const TAG: AttrT = AttrId::Tag.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.DEP`.
pub const DEP: AttrT = AttrId::Dep.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.ENT_IOB`.
pub const ENT_IOB: AttrT = AttrId::EntIob.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.ENT_TYPE`.
pub const ENT_TYPE: AttrT = AttrId::EntType.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.HEAD`.
pub const HEAD: AttrT = AttrId::Head.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.SENT_START`.
pub const SENT_START: AttrT = AttrId::SentStart.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.SPACY`.
pub const SPACY: AttrT = AttrId::Spacy.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.PROB`.
pub const PROB: AttrT = AttrId::Prob.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.LANG`.
pub const LANG: AttrT = AttrId::Lang.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.ENT_KB_ID`.
pub const ENT_KB_ID: AttrT = AttrId::EntKbId.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.MORPH`.
pub const MORPH: AttrT = AttrId::Morph.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.ENT_ID`.
pub const ENT_ID: AttrT = AttrId::EntId.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.IDX`.
pub const IDX: AttrT = AttrId::Idx.as_u64();
/// Module-level `AttrT` constant mirroring `spacy.attrs.SENT_END`.
pub const SENT_END: AttrT = AttrId::SentEnd.as_u64();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols;

    #[test]
    fn attr_ids_match_spacy_pxd_and_flag_bits() {
        assert_eq!(AttrId::all().len(), 89);
        assert_eq!(NULL_ATTR, 0);
        assert_eq!(IS_ALPHA, 1);
        assert_eq!(IS_STOP, 12);
        assert_eq!(IS_OOV_DEPRECATED, 13);
        assert_eq!(IS_CURRENCY, 18);
        assert_eq!(ID, 64);
        assert_eq!(ORTH, 65);
        assert_eq!(CLUSTER, 72);
        assert_eq!(PROB, 82);
        assert_eq!(LANG, 83);
        assert_eq!(ENT_KB_ID, 452);
        assert_eq!(MORPH, 453);
        assert_eq!(ENT_ID, 454);
        assert_eq!(IDX, 455);
        assert_eq!(SENT_END, 456);

        for &attr in AttrId::all() {
            assert_eq!(AttrId::from_u64(attr.as_u64()), Some(attr));
            assert_eq!(AttrId::from_name(attr.as_str()), Some(attr));
            assert_eq!(
                AttrId::from_name(&attr.as_str().to_ascii_lowercase()),
                Some(attr)
            );
            assert_eq!(intify_attr(attr.as_str()).unwrap(), attr);

            let id = attr.as_u64();
            if (1..64).contains(&id) {
                assert_eq!(attr.flag_bit(), Some(1u64 << id));
            } else {
                assert_eq!(attr.flag_bit(), None);
            }

            if attr != AttrId::NullAttr && attr != AttrId::SentEnd {
                assert_eq!(symbols::id_from_name(attr.as_str()), Some(id));
            }
        }

        // Case-insensitive lookup and IS_OOV alias.
        assert_eq!(intify_attr("orth").unwrap(), AttrId::Orth);
        assert_eq!(intify_attr("cluster").unwrap(), AttrId::Cluster);
        assert_eq!(intify_attr("prob").unwrap(), AttrId::Prob);
        assert_eq!(intify_attr("sent_end").unwrap(), AttrId::SentEnd);
        assert_eq!(intify_attr("IS_OOV").unwrap(), AttrId::IsOovDeprecated);
        assert_eq!(intify_attr("is_oov").unwrap(), AttrId::IsOovDeprecated);
        assert!(matches!(
            intify_attr("NOT_AN_ATTR"),
            Err(SpacyError::UnknownVocabulary {
                vocabulary: "attr",
                ..
            })
        ));
    }
}
