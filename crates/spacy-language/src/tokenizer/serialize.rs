//! Exclude-filtered MessagePack and single-file disk serialization for [`Tokenizer`] (`DQ-69`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::util::{BytesGetter, BytesSetter, ensure_path, from_bytes_map, to_bytes_map};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::diag::emit_debug;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::matcher::{FindIterMatcher, SearchMatcher};
use crate::tokenizer::rules::{SpecialCaseToken, validate_special_case};

// DD:DQ-41 — Reuse spacy_core::util exclude-filtered MessagePack bundle helpers.
// DD:DQ-69 — Serialize Tokenizer with 8 spaCy keys, single-file disk I/O, cache reset, and Custom callback errors.

const SERIALIZATION_FORMAT: &str = "msgpack";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedSpecialCaseToken {
    orth: String,
    attrs: BTreeMap<u64, String>,
}

fn serialize_search_slot(slot_name: &str, matcher: Option<&SearchMatcher>) -> Result<Vec<u8>> {
    let value: Option<&str> = match matcher {
        None => None,
        Some(m) => match m.pattern() {
            Some(pat) => Some(pat),
            None => {
                return Err(SpacyError::Serialization {
                    format: SERIALIZATION_FORMAT,
                    message: format!(
                        "cannot serialize custom callback in tokenizer slot '{slot_name}'; exclude '{slot_name}' or use a regex matcher"
                    ),
                });
            }
        },
    };
    msgpack_dumps(&value)
}

fn serialize_find_iter_slot(slot_name: &str, matcher: Option<&FindIterMatcher>) -> Result<Vec<u8>> {
    let value: Option<&str> = match matcher {
        None => None,
        Some(m) => match m.pattern() {
            Some(pat) => Some(pat),
            None => {
                return Err(SpacyError::Serialization {
                    format: SERIALIZATION_FORMAT,
                    message: format!(
                        "cannot serialize custom callback in tokenizer slot '{slot_name}'; exclude '{slot_name}' or use a regex matcher"
                    ),
                });
            }
        },
    };
    msgpack_dumps(&value)
}

fn serialize_exceptions(rules: &BTreeMap<String, Vec<SpecialCaseToken>>) -> Result<Vec<u8>> {
    let mut encoded: BTreeMap<&str, Vec<SerializedSpecialCaseToken>> = BTreeMap::new();
    for (key, subtokens) in rules {
        let items = subtokens
            .iter()
            .map(|sub| SerializedSpecialCaseToken {
                orth: sub.orth.clone(),
                attrs: sub
                    .attrs
                    .iter()
                    .map(|(&attr, val)| (attr.as_u64(), val.clone()))
                    .collect(),
            })
            .collect();
        encoded.insert(key.as_str(), items);
    }
    msgpack_dumps(&encoded)
}

fn deserialize_exceptions(bytes: &[u8]) -> Result<BTreeMap<String, Vec<SpecialCaseToken>>> {
    let raw: BTreeMap<String, Vec<SerializedSpecialCaseToken>> = msgpack_loads(bytes)?;
    let mut decoded: BTreeMap<String, Vec<SpecialCaseToken>> = BTreeMap::new();
    for (key, items) in raw {
        let mut subtokens = Vec::with_capacity(items.len());
        for item in items {
            let mut attrs = BTreeMap::new();
            for (attr_u64, val) in item.attrs {
                let attr = AttrId::from_u64(attr_u64).ok_or_else(|| SpacyError::Serialization {
                    format: SERIALIZATION_FORMAT,
                    message: format!(
                        "unknown attribute id {attr_u64} in serialized tokenizer exception '{key}'"
                    ),
                })?;
                attrs.insert(attr, val);
            }
            subtokens.push(SpecialCaseToken::new(item.orth, attrs));
        }
        validate_special_case(&key, &subtokens)?;
        decoded.insert(key, subtokens);
    }
    Ok(decoded)
}

pub(crate) fn tokenizer_to_bytes(tokenizer: &Tokenizer, exclude: &[&str]) -> Result<Vec<u8>> {
    let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
    getters.insert("vocab", Box::new(|| tokenizer.vocab().to_bytes(exclude)));
    getters.insert(
        "prefix_search",
        Box::new(|| serialize_search_slot("prefix_search", tokenizer.prefix_search())),
    );
    getters.insert(
        "suffix_search",
        Box::new(|| serialize_search_slot("suffix_search", tokenizer.suffix_search())),
    );
    getters.insert(
        "infix_finditer",
        Box::new(|| serialize_find_iter_slot("infix_finditer", tokenizer.infix_finditer())),
    );
    getters.insert(
        "token_match",
        Box::new(|| serialize_search_slot("token_match", tokenizer.token_match())),
    );
    getters.insert(
        "url_match",
        Box::new(|| serialize_search_slot("url_match", tokenizer.url_match())),
    );
    getters.insert(
        "exceptions",
        Box::new(|| serialize_exceptions(tokenizer.rules())),
    );
    getters.insert(
        "faster_heuristics",
        Box::new(|| msgpack_dumps(&tokenizer.faster_heuristics())),
    );

    emit_debug("tokenizer.to_bytes", "Serializing tokenizer state.");
    to_bytes_map(&getters, exclude)
}

pub(crate) fn tokenizer_from_bytes(
    tokenizer: &mut Tokenizer,
    bytes: &[u8],
    exclude: &[&str],
) -> Result<()> {
    let mut prefix_slot: Option<Option<SearchMatcher>> = None;
    let mut suffix_slot: Option<Option<SearchMatcher>> = None;
    let mut infix_slot: Option<Option<FindIterMatcher>> = None;
    let mut token_slot: Option<Option<SearchMatcher>> = None;
    let mut url_slot: Option<Option<SearchMatcher>> = None;
    let mut rules_slot: Option<BTreeMap<String, Vec<SpecialCaseToken>>> = None;
    let mut faster_slot: Option<bool> = None;

    {
        let vocab = tokenizer.vocab().clone();
        let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
        setters.insert("vocab", Box::new(move |b| vocab.from_bytes(b, exclude)));
        setters.insert(
            "prefix_search",
            Box::new(|b| {
                let pat: Option<String> = msgpack_loads(b)?;
                prefix_slot = Some(match pat {
                    Some(p) => Some(SearchMatcher::from_pattern(p)?),
                    None => None,
                });
                Ok(())
            }),
        );
        setters.insert(
            "suffix_search",
            Box::new(|b| {
                let pat: Option<String> = msgpack_loads(b)?;
                suffix_slot = Some(match pat {
                    Some(p) => Some(SearchMatcher::from_pattern(p)?),
                    None => None,
                });
                Ok(())
            }),
        );
        setters.insert(
            "infix_finditer",
            Box::new(|b| {
                let pat: Option<String> = msgpack_loads(b)?;
                infix_slot = Some(match pat {
                    Some(p) => Some(FindIterMatcher::from_pattern(p)?),
                    None => None,
                });
                Ok(())
            }),
        );
        setters.insert(
            "token_match",
            Box::new(|b| {
                let pat: Option<String> = msgpack_loads(b)?;
                token_slot = Some(match pat {
                    Some(p) => Some(SearchMatcher::from_pattern(p)?),
                    None => None,
                });
                Ok(())
            }),
        );
        setters.insert(
            "url_match",
            Box::new(|b| {
                let pat: Option<String> = msgpack_loads(b)?;
                url_slot = Some(match pat {
                    Some(p) => Some(SearchMatcher::from_pattern(p)?),
                    None => None,
                });
                Ok(())
            }),
        );
        setters.insert(
            "exceptions",
            Box::new(|b| {
                rules_slot = Some(deserialize_exceptions(b)?);
                Ok(())
            }),
        );
        setters.insert(
            "faster_heuristics",
            Box::new(|b| {
                faster_slot = Some(msgpack_loads(b)?);
                Ok(())
            }),
        );

        from_bytes_map(bytes, &mut setters, exclude)?;
    }

    tokenizer.apply_deserialized_state(
        prefix_slot,
        suffix_slot,
        infix_slot,
        token_slot,
        url_slot,
        rules_slot,
        faster_slot,
    )?;
    emit_debug(
        "tokenizer.from_bytes",
        "Loaded tokenizer state and reset cache.",
    );
    Ok(())
}

pub(crate) fn tokenizer_to_disk(
    tokenizer: &Tokenizer,
    path: impl AsRef<Path>,
    exclude: &[&str],
) -> Result<()> {
    let dest = ensure_path(path);
    let bytes = tokenizer_to_bytes(tokenizer, exclude)?;
    fs::write(&dest, bytes)?;
    Ok(())
}

pub(crate) fn tokenizer_from_disk(
    tokenizer: &mut Tokenizer,
    path: impl AsRef<Path>,
    exclude: &[&str],
) -> Result<()> {
    let src = ensure_path(path);
    let bytes = fs::read(&src)?;
    tokenizer_from_bytes(tokenizer, &bytes, exclude)
}
