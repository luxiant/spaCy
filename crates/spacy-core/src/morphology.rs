//! Layer 2 Universal Dependencies morphological analysis table (`Morphology`).

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use spacy_infra::error::{Result, SpacyError};
use spacy_infra::map::PreshMap;

use crate::strings::StringStore;
use crate::symbols;
use crate::typedefs::HashId;

// DD:DQ-37 — Implement RwLock-backed Morphology with deterministic UD normalization and strict parsing.

/// Separator between `Feature=Value` pairs in UD FEATS strings.
pub const FEATURE_SEP: char = '|';

/// Separator between feature name and value(s) in UD FEATS strings.
pub const FIELD_SEP: char = '=';

/// Separator between multiple values of a single UD feature.
pub const VALUE_SEP: char = ',';

/// Canonical placeholder string for an explicitly empty morphological analysis (`symbols._`).
pub const EMPTY_MORPH: &str = "_";

fn normalize_value_list(raw_values: &str) -> Result<String> {
    if raw_values.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "morphological feature value must not be empty",
        )));
    }
    let mut parts: Vec<&str> = Vec::new();
    for item in raw_values.split(VALUE_SEP) {
        if item.is_empty() || item.contains(FEATURE_SEP) || item.contains(FIELD_SEP) {
            return Err(SpacyError::InvalidInput(format!(
                "malformed morphological feature value '{raw_values}'"
            )));
        }
        parts.push(item);
    }
    parts.sort_unstable();
    Ok(parts.join(","))
}

fn validate_feature_key(key: &str) -> Result<()> {
    if key.is_empty()
        || key.contains(FEATURE_SEP)
        || key.contains(FIELD_SEP)
        || key.contains(VALUE_SEP)
        || key.chars().any(char::is_whitespace)
    {
        return Err(SpacyError::InvalidInput(format!(
            "malformed morphological feature key '{key}'"
        )));
    }
    Ok(())
}

/// Parse a Universal Dependencies FEATS string (`"Number=Sing|Case=Nom"`) into a normalized map.
///
/// Empty strings (`""`) and `"_"` return an empty map. Malformed separators, empty keys,
/// empty values, or duplicate keys return [`SpacyError::InvalidInput`].
pub fn feats_to_dict(feats: &str) -> Result<BTreeMap<String, String>> {
    if feats.is_empty() || feats == EMPTY_MORPH {
        return Ok(BTreeMap::new());
    }

    let mut out = BTreeMap::new();
    for entry in feats.split(FEATURE_SEP) {
        if entry.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "empty feature segment in UD FEATS string '{feats}'"
            )));
        }
        let Some((key, raw_values)) = entry.split_once(FIELD_SEP) else {
            return Err(SpacyError::InvalidInput(format!(
                "missing '=' separator in UD feature '{entry}'"
            )));
        };
        if raw_values.contains(FIELD_SEP) {
            return Err(SpacyError::InvalidInput(format!(
                "unexpected extra '=' separator in UD feature '{entry}'"
            )));
        }
        validate_feature_key(key)?;
        let normalized_values = normalize_value_list(raw_values)?;
        if out.insert(key.to_string(), normalized_values).is_some() {
            return Err(SpacyError::InvalidInput(format!(
                "duplicate morphological feature key '{key}' in '{feats}'"
            )));
        }
    }
    Ok(out)
}

/// Format a map of UD features into a canonical, sorted FEATS string.
///
/// Returns `""` for an empty map. Validates every key and multi-value entry strictly.
pub fn dict_to_feats(map: &BTreeMap<String, String>) -> Result<String> {
    if map.is_empty() {
        return Ok(String::new());
    }
    let mut parts = Vec::with_capacity(map.len());
    for (key, raw_values) in map {
        validate_feature_key(key)?;
        let normalized_values = normalize_value_list(raw_values)?;
        parts.push(format!("{key}{FIELD_SEP}{normalized_values}"));
    }
    Ok(parts.join("|"))
}

#[derive(Debug, Default)]
struct MorphologyInner {
    tags: PreshMap<Vec<(String, String)>>,
}

/// Thread-safe mapping from interned [`HashId`]s to normalized UD morphological feature pairs.
#[derive(Debug)]
pub struct Morphology {
    strings: Arc<StringStore>,
    inner: RwLock<MorphologyInner>,
}

impl Morphology {
    /// Create a new `Morphology` table sharing `strings`.
    #[must_use]
    pub fn new(strings: Arc<StringStore>) -> Self {
        Self {
            strings,
            inner: RwLock::new(MorphologyInner::default()),
        }
    }

    fn read_inner(&self) -> Result<RwLockReadGuard<'_, MorphologyInner>> {
        self.inner
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Morphology read lock poisoned")))
    }

    fn write_inner(&self) -> Result<RwLockWriteGuard<'_, MorphologyInner>> {
        self.inner
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Morphology write lock poisoned")))
    }

    fn missing_morph_error(id: HashId) -> SpacyError {
        SpacyError::domain(
            "E018",
            format!(
                "Can't retrieve morphological analysis for hash '{id}'. This usually refers to an issue with the `Vocab` or `StringStore`."
            ),
        )
    }

    /// Parse, normalize, and intern a UD FEATS string, returning its [`HashId`].
    ///
    /// Empty strings (`""`) and `"_"` map to [`symbols::UNDERSCORE`] (`456`).
    pub fn add(&self, feats: &str) -> Result<HashId> {
        let map = feats_to_dict(feats)?;
        self.add_map(&map)
    }

    /// Normalize and intern a map of UD features, returning its [`HashId`].
    ///
    /// Empty maps map to [`symbols::UNDERSCORE`] (`456`).
    pub fn add_map(&self, feats: &BTreeMap<String, String>) -> Result<HashId> {
        if feats.is_empty() {
            return Ok(symbols::UNDERSCORE);
        }

        let normalized = dict_to_feats(feats)?;
        let normalized_map = feats_to_dict(&normalized)?;

        // Intern all strings before acquiring the Morphology write lock to prevent nested locking.
        let tag_key = self.strings.add(&normalized)?;
        for (field, values) in &normalized_map {
            self.strings.add(field)?;
            for value in values.split(VALUE_SEP) {
                self.strings.add(&format!("{field}{FIELD_SEP}{value}"))?;
            }
        }

        // Fast check under read lock.
        {
            let guard = self.read_inner()?;
            if guard.tags.contains_key(tag_key) {
                return Ok(tag_key);
            }
        }

        let pairs: Vec<(String, String)> = normalized_map.into_iter().collect();
        let mut guard = self.write_inner()?;
        if !guard.tags.contains_key(tag_key) {
            guard.tags.insert(tag_key, pairs);
        }
        Ok(tag_key)
    }

    /// Retrieve the sorted `(feature, value)` pairs for `id`.
    ///
    /// Returns an empty `Vec` for `0` or [`symbols::UNDERSCORE`] (`456`), and
    /// [`SpacyError::Domain`] (`E018`) for any other unregistered `id`.
    pub fn get(&self, id: HashId) -> Result<Vec<(String, String)>> {
        if id == 0 || id == symbols::UNDERSCORE {
            return Ok(Vec::new());
        }
        let guard = self.read_inner()?;
        guard
            .tags
            .get(id)
            .cloned()
            .ok_or_else(|| Self::missing_morph_error(id))
    }

    /// Retrieve the normalized value for `key` within morphological analysis `id`.
    ///
    /// Returns `Ok(None)` for `0` or [`symbols::UNDERSCORE`] (`456`), or when `key`
    /// is absent in a registered analysis. Returns [`SpacyError::Domain`] (`E018`)
    /// for unregistered `id`s.
    pub fn get_by_key(&self, id: HashId, key: &str) -> Result<Option<String>> {
        if id == 0 || id == symbols::UNDERSCORE {
            return Ok(None);
        }
        let guard = self.read_inner()?;
        let pairs = guard
            .tags
            .get(id)
            .ok_or_else(|| Self::missing_morph_error(id))?;
        Ok(pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()))
    }

    /// Return `true` if `id` is registered in this `Morphology` table.
    pub fn contains_id(&self, id: HashId) -> Result<bool> {
        let guard = self.read_inner()?;
        Ok(guard.tags.contains_key(id))
    }

    /// Return the number of distinct non-empty morphological analyses stored.
    pub fn len(&self) -> Result<usize> {
        let guard = self.read_inner()?;
        Ok(guard.tags.len())
    }

    /// Return `true` if no non-empty morphological analyses are stored.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn morphology_is_send_and_sync() {
        assert_send_sync::<Morphology>();
    }

    #[test]
    fn feats_normalization_order_invariance_and_strict_rejection() {
        assert!(feats_to_dict("").unwrap().is_empty());
        assert!(feats_to_dict("_").unwrap().is_empty());
        assert_eq!(dict_to_feats(&BTreeMap::new()).unwrap(), "");

        let a = feats_to_dict("Tense=Pres,Past|Case=Nom|Number=Sing").unwrap();
        let b = feats_to_dict("Case=Nom|Number=Sing|Tense=Past,Pres").unwrap();
        assert_eq!(a, b);
        assert_eq!(
            dict_to_feats(&a).unwrap(),
            "Case=Nom|Number=Sing|Tense=Past,Pres"
        );

        for bad in [
            "NoEquals",
            "=Val",
            "Key=",
            "Key=A=B",
            "Key=Val|",
            "|Key=Val",
            "Key=A||Other=B",
            "Key=A,",
            "Key=,A",
            "Key=A|Key=B",
            "Bad Key=Val",
        ] {
            assert!(
                matches!(feats_to_dict(bad), Err(SpacyError::InvalidInput(_))),
                "expected InvalidInput for malformed feats {bad:?}"
            );
        }
    }

    #[test]
    fn morphology_empty_unregistered_e018_and_multithreaded_add() {
        let strings = Arc::new(StringStore::new());
        let morph = Arc::new(Morphology::new(Arc::clone(&strings)));

        assert!(morph.is_empty().unwrap());
        assert_eq!(morph.add("").unwrap(), symbols::UNDERSCORE);
        assert_eq!(morph.add("_").unwrap(), symbols::UNDERSCORE);
        assert_eq!(morph.get(0).unwrap(), Vec::new());
        assert_eq!(morph.get(symbols::UNDERSCORE).unwrap(), Vec::new());
        assert_eq!(morph.get_by_key(0, "Case").unwrap(), None);
        assert_eq!(morph.get_by_key(symbols::UNDERSCORE, "Case").unwrap(), None);

        let err = morph.get(999_999).unwrap_err();
        assert_eq!(err.code(), Some("E018"));
        let err_key = morph.get_by_key(999_999, "Case").unwrap_err();
        assert_eq!(err_key.code(), Some("E018"));

        let id1 = morph.add("Number=Plur|Case=Acc,Nom").unwrap();
        let id2 = morph.add("Case=Nom,Acc|Number=Plur").unwrap();
        assert_eq!(id1, id2);
        assert!(morph.contains_id(id1).unwrap());
        assert_eq!(morph.len().unwrap(), 1);
        assert_eq!(
            strings.get(id1).unwrap().as_ref(),
            "Case=Acc,Nom|Number=Plur"
        );
        assert_eq!(
            morph.get(id1).unwrap(),
            vec![
                (String::from("Case"), String::from("Acc,Nom")),
                (String::from("Number"), String::from("Plur")),
            ]
        );
        assert_eq!(
            morph.get_by_key(id1, "Case").unwrap().as_deref(),
            Some("Acc,Nom")
        );
        assert_eq!(morph.get_by_key(id1, "Tense").unwrap(), None);

        std::thread::scope(|scope| {
            for t in 0..6usize {
                let m = Arc::clone(&morph);
                scope.spawn(move || {
                    for i in 0..50usize {
                        let feat = format!("Number=Sing|Custom=V{t}_{i}");
                        let id = m.add(&feat).unwrap();
                        assert_eq!(
                            m.get_by_key(id, "Custom").unwrap().as_deref(),
                            Some(format!("V{t}_{i}").as_str())
                        );
                    }
                });
            }
        });
        assert_eq!(morph.len().unwrap(), 1 + 6 * 50);
    }
}
