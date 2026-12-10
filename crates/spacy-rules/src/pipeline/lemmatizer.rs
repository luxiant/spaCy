//! Rule-based and lookup-based non-neural [`Lemmatizer`] matching `spacy/pipeline/lemmatizer.py`
//! and `spacy/lang/en/lemmatizer.py` (`DQ-105`, `DQ-106`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::lookups::{LookupValue, Lookups};
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::{Doc, Token};
use spacy_core::util::{BytesGetter, ensure_path, to_bytes_map};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::msgpack_loads;
use spacy_language::pipeline::{FactoryMeta, FactoryRegistry, Pipe};

use crate::diag::{emit_warning, emit_warning_event};
use crate::lang::en::english_is_base_form;
use crate::lookups::load_lookups_from_dir;

// DD:DQ-105 — Implement non-neural Lemmatizer (Lookup/Rule modes, owned Lookups, LemmatizerLangRules, E1003/E1004/E912/W108, exclude serialization).
// DD:DQ-106 — Support strict external directory lookup loading via from_lookups_dir and load_lookups_from_dir without static datasets.

/// Supported non-neural [`Lemmatizer`] operating modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LemmatizerMode {
    /// Direct surface-form table lookup (`lemma_lookup`).
    Lookup,
    /// POS-sensitive suffix rule stripping with exception and base-form index tables (`lemma_rules`, `lemma_exc`, `lemma_index`).
    Rule,
}

impl LemmatizerMode {
    /// Return the canonical spaCy mode string (`"lookup"` or `"rule"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lookup => "lookup",
            Self::Rule => "rule",
        }
    }

    /// Parse a spaCy lemmatizer mode string, returning `E1003` for unsupported modes.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "lookup" => Ok(Self::Lookup),
            "rule" => Ok(Self::Rule),
            _ => Err(SpacyError::domain(
                "E1003",
                format!("Unsupported lemmatizer mode '{mode}'."),
            )),
        }
    }

    /// Return the required lookup table names for this mode.
    #[must_use]
    pub const fn required_tables(self) -> &'static [&'static str] {
        match self {
            Self::Lookup => &["lemma_lookup"],
            Self::Rule => &["lemma_rules"],
        }
    }

    /// Return the optional lookup table names for this mode.
    #[must_use]
    pub const fn optional_tables(self) -> &'static [&'static str] {
        match self {
            Self::Lookup => &[],
            Self::Rule => &["lemma_exc", "lemma_index"],
        }
    }
}

/// Serializable language-specific base-form decision strategy for [`Lemmatizer::is_base_form`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LemmatizerLangRules {
    /// Language-neutral default (`is_base_form` always returns `false`).
    #[default]
    Default,
    /// English base-form rules ported from `spacy.lang.en.lemmatizer.EnglishLemmatizer`.
    English,
}

/// Non-neural rule/lookup [`Lemmatizer`] pipeline component.
#[derive(Debug, Clone)]
pub struct Lemmatizer {
    vocab: Arc<Vocab>,
    name: String,
    mode: LemmatizerMode,
    overwrite: bool,
    lookups: Lookups,
    lang_rules: LemmatizerLangRules,
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

impl Lemmatizer {
    /// Construct a [`Lemmatizer`] with `mode = LemmatizerMode::Lookup`, `overwrite = false`,
    /// empty `lookups`, and `LemmatizerLangRules::Default`.
    #[must_use]
    pub fn new(vocab: Arc<Vocab>, name: impl Into<String>) -> Self {
        Self::with_options(
            vocab,
            name,
            LemmatizerMode::Lookup,
            false,
            LemmatizerLangRules::Default,
        )
    }

    /// Construct a [`Lemmatizer`] with explicit mode, `overwrite`, and language base-form rules.
    #[must_use]
    pub fn with_options(
        vocab: Arc<Vocab>,
        name: impl Into<String>,
        mode: LemmatizerMode,
        overwrite: bool,
        lang_rules: LemmatizerLangRules,
    ) -> Self {
        Self {
            vocab,
            name: name.into(),
            mode,
            overwrite,
            lookups: Lookups::new(),
            lang_rules,
        }
    }

    /// Construct a [`Lemmatizer`] and strictly load external lookup tables from `dir`.
    pub fn from_lookups_dir(
        vocab: Arc<Vocab>,
        name: impl Into<String>,
        mode: LemmatizerMode,
        overwrite: bool,
        lang_rules: LemmatizerLangRules,
        dir: impl AsRef<Path>,
        lang: Option<&str>,
    ) -> Result<Self> {
        let mut lemmatizer = Self::with_options(vocab, name, mode, overwrite, lang_rules);
        lemmatizer.load_lookups_from_dir(dir, lang)?;
        Ok(lemmatizer)
    }

    /// Strictly load external lookup tables from `dir` into this component and validate
    /// required tables and schemas for `self.mode`.
    pub fn load_lookups_from_dir(
        &mut self,
        dir: impl AsRef<Path>,
        lang: Option<&str>,
    ) -> Result<()> {
        let loaded = load_lookups_from_dir(dir, lang)?;
        crate::lookups::validate_lemmatizer_lookups(&loaded, self.mode)?;
        self.lookups = loaded;
        Ok(())
    }

    /// Return an immutable reference to this component's owned [`Lookups`].
    #[must_use]
    pub fn lookups(&self) -> &Lookups {
        &self.lookups
    }

    /// Return a mutable reference to this component's owned [`Lookups`].
    pub fn lookups_mut(&mut self) -> &mut Lookups {
        &mut self.lookups
    }

    /// Replace this component's owned [`Lookups`].
    pub fn set_lookups(&mut self, lookups: Lookups) {
        self.lookups = lookups;
    }

    /// Return the configured [`LemmatizerMode`].
    #[must_use]
    pub const fn mode(&self) -> LemmatizerMode {
        self.mode
    }

    /// Update the configured [`LemmatizerMode`].
    pub fn set_mode(&mut self, mode: LemmatizerMode) {
        self.mode = mode;
    }

    /// Return whether existing non-empty token lemmas are overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Update the `overwrite` policy.
    pub fn set_overwrite(&mut self, overwrite: bool) {
        self.overwrite = overwrite;
    }

    /// Return the configured [`LemmatizerLangRules`].
    #[must_use]
    pub const fn lang_rules(&self) -> LemmatizerLangRules {
        self.lang_rules
    }

    /// Update the configured [`LemmatizerLangRules`].
    pub fn set_lang_rules(&mut self, lang_rules: LemmatizerLangRules) {
        self.lang_rules = lang_rules;
    }

    /// Return `true` if `token` is already an uninflected base form according to `self.lang_rules`.
    pub fn is_base_form(&self, token: Token<'_>) -> Result<bool> {
        match self.lang_rules {
            LemmatizerLangRules::Default => Ok(false),
            LemmatizerLangRules::English => english_is_base_form(token),
        }
    }

    fn validate_required_tables(&self, error_code: &'static str) -> Result<()> {
        let required = self.mode.required_tables();
        for &table_name in required {
            if !self.lookups.has_table(table_name) {
                return Err(SpacyError::domain(
                    error_code,
                    format!(
                        "Missing lemmatizer table(s) found for lemmatizer mode '{}'. Required tables: {:?}. Found: {:?}.",
                        self.mode.as_str(),
                        required,
                        self.lookups.tables()
                    ),
                ));
            }
        }
        Ok(())
    }

    fn warn_if_required_table_empty(&self) {
        for &table_name in self.mode.required_tables() {
            if let Ok(table) = self.lookups.get_table(table_name)
                && table.is_empty()
            {
                emit_warning_event(
                    "lemmatizer.empty_lookup_table",
                    &format!(
                        "Lemmatizer '{}' table '{}' is empty; falling back to default surface/lowercase lemma rules.",
                        self.name, table_name
                    ),
                );
            }
        }
    }

    /// Lemmatize a single token according to `self.mode`.
    pub fn lemmatize(&self, token: Token<'_>) -> Result<Vec<String>> {
        match self.mode {
            LemmatizerMode::Lookup => self.lookup_lemmatize(token),
            LemmatizerMode::Rule => self.rule_lemmatize(token),
        }
    }

    /// Lemmatize `token` using the `lemma_lookup` table (case-sensitive, falling back to `token.text()`).
    pub fn lookup_lemmatize(&self, token: Token<'_>) -> Result<Vec<String>> {
        let text = token.text();
        let Ok(table) = self.lookups.get_table("lemma_lookup") else {
            return Ok(vec![text.to_string()]);
        };
        match table.get(text) {
            Some(LookupValue::String(s)) => Ok(vec![s.clone()]),
            Some(LookupValue::Array(items)) => {
                let mut forms = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        LookupValue::String(s) => forms.push(s.clone()),
                        _ => {
                            return Err(SpacyError::InvalidInput(format!(
                                "invalid non-string entry in 'lemma_lookup' for token '{text}'"
                            )));
                        }
                    }
                }
                if forms.is_empty() {
                    forms.push(text.to_string());
                }
                Ok(forms)
            }
            Some(_) => Err(SpacyError::InvalidInput(format!(
                "invalid value type in 'lemma_lookup' for token '{text}'"
            ))),
            None => Ok(vec![text.to_string()]),
        }
    }

    /// Lemmatize `token` using POS-sensitive suffix stripping (`lemma_rules`),
    /// exception overrides (`lemma_exc`), and base-form index (`lemma_index`).
    pub fn rule_lemmatize(&self, token: Token<'_>) -> Result<Vec<String>> {
        let orig = token.text();
        let pos = token.pos();
        let univ_pos = pos.as_str().to_ascii_lowercase();

        if matches!(pos, Pos::NoTag | Pos::Eol | Pos::Space) {
            if pos == Pos::NoTag {
                emit_warning(
                    "W108",
                    "The rule-based lemmatizer did not find POS annotation for one or more tokens. Check that your pipeline includes components that assign token.pos.",
                );
            }
            return Ok(vec![orig.to_lowercase()]);
        }

        if self.is_base_form(token)? {
            return Ok(vec![orig.to_lowercase()]);
        }

        let index_entry = self
            .lookups
            .get_table("lemma_index")
            .ok()
            .and_then(|t| t.get(univ_pos.as_str()));
        let exc_entry = self
            .lookups
            .get_table("lemma_exc")
            .ok()
            .and_then(|t| t.get(univ_pos.as_str()));
        let rules_entry = self
            .lookups
            .get_table("lemma_rules")
            .ok()
            .and_then(|t| t.get(univ_pos.as_str()));

        if index_entry.is_none() && exc_entry.is_none() && rules_entry.is_none() {
            if pos == Pos::Propn {
                return Ok(vec![orig.to_string()]);
            }
            return Ok(vec![orig.to_lowercase()]);
        }

        let index_set = extract_index_set(index_entry)?;
        let rules = extract_suffix_rules(rules_entry)?;
        let lower = orig.to_lowercase();
        let exc_forms = extract_exception_forms(exc_entry, &lower)?;

        let mut index_forms: Vec<String> = Vec::new();
        let mut non_alpha_forms: Vec<String> = Vec::new();
        let mut oov_forms: Vec<String> = Vec::new();

        for (old, new) in rules {
            if let Some(stem) = lower.strip_suffix(old) {
                let form = format!("{stem}{new}");
                if form.is_empty() {
                    continue;
                }
                if index_set.contains(form.as_str()) {
                    index_forms.push(form);
                } else if !form.chars().all(char::is_alphabetic) {
                    non_alpha_forms.push(form);
                } else {
                    oov_forms.push(form);
                }
            }
        }

        // Deduplicate index_forms + non_alpha_forms preserving rule order.
        let mut forms: Vec<String> = Vec::new();
        for candidate in index_forms.into_iter().chain(non_alpha_forms) {
            if !forms.contains(&candidate) {
                forms.push(candidate);
            }
        }

        // Insert exceptions at the front so they take priority, matching upstream spaCy.
        for form in exc_forms {
            if !forms.contains(&form) {
                forms.insert(0, form);
            }
        }

        if forms.is_empty() {
            forms.extend(oov_forms);
        }
        if forms.is_empty() {
            forms.push(orig.to_string());
        }

        Ok(forms)
    }
}

fn extract_index_set(entry: Option<&LookupValue>) -> Result<BTreeSet<&str>> {
    let Some(val) = entry else {
        return Ok(BTreeSet::new());
    };
    let LookupValue::Array(items) = val else {
        return Err(SpacyError::InvalidInput(String::from(
            "expected array of strings in 'lemma_index' table entry",
        )));
    };
    let mut set = BTreeSet::new();
    for item in items {
        let LookupValue::String(s) = item else {
            return Err(SpacyError::InvalidInput(String::from(
                "expected string element in 'lemma_index' table entry",
            )));
        };
        set.insert(s.as_str());
    }
    Ok(set)
}

fn extract_suffix_rules(entry: Option<&LookupValue>) -> Result<Vec<(&str, &str)>> {
    let Some(val) = entry else {
        return Ok(Vec::new());
    };
    let LookupValue::Array(items) = val else {
        return Err(SpacyError::InvalidInput(String::from(
            "expected array of [old, new] pairs in 'lemma_rules' table entry",
        )));
    };
    let mut rules = Vec::with_capacity(items.len());
    for item in items {
        let LookupValue::Array(pair) = item else {
            return Err(SpacyError::InvalidInput(String::from(
                "expected [old, new] pair array in 'lemma_rules' table entry",
            )));
        };
        if pair.len() != 2 {
            return Err(SpacyError::InvalidInput(String::from(
                "expected [old, new] pair of length 2 in 'lemma_rules' table entry",
            )));
        }
        let (LookupValue::String(old), LookupValue::String(new)) = (&pair[0], &pair[1]) else {
            return Err(SpacyError::InvalidInput(String::from(
                "expected string elements in 'lemma_rules' pair",
            )));
        };
        rules.push((old.as_str(), new.as_str()));
    }
    Ok(rules)
}

fn extract_exception_forms(entry: Option<&LookupValue>, word_lower: &str) -> Result<Vec<String>> {
    let Some(val) = entry else {
        return Ok(Vec::new());
    };
    let LookupValue::Map(map) = val else {
        return Err(SpacyError::InvalidInput(String::from(
            "expected map in 'lemma_exc' table entry",
        )));
    };
    let Some(raw) = map.get(word_lower) else {
        return Ok(Vec::new());
    };
    match raw {
        LookupValue::String(s) => Ok(vec![s.clone()]),
        LookupValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let LookupValue::String(s) = item else {
                    return Err(SpacyError::InvalidInput(String::from(
                        "expected string element in 'lemma_exc' exception list",
                    )));
                };
                out.push(s.clone());
            }
            Ok(out)
        }
        _ => Err(SpacyError::InvalidInput(String::from(
            "expected string or array of strings in 'lemma_exc' entry",
        ))),
    }
}

impl Pipe for Lemmatizer {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.validate_required_tables("E1004")?;
        self.warn_if_required_table_empty();

        let len = doc.len();
        let mut updates: Vec<(usize, String)> = Vec::new();
        for i in 0..len {
            let Some(tok) = doc.get(i) else {
                continue;
            };
            if self.overwrite || tok.lemma() == 0 {
                let forms = self.lemmatize(tok)?;
                if let Some(best) = forms.into_iter().next() {
                    updates.push((i, best));
                }
            }
        }
        for (i, lemma) in updates {
            if let Some(mut tok_mut) = doc.token_mut(i) {
                tok_mut.set_lemma_str(&lemma)?;
            }
        }
        Ok(())
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert("model", ConfigValue::Null);
        sec.insert(
            "mode",
            ConfigValue::String(String::from(self.mode.as_str())),
        );
        sec.insert("overwrite", ConfigValue::Bool(self.overwrite));
        Some(sec)
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("vocab", Box::new(|| self.vocab.to_bytes(exclude)));
        getters.insert("lookups", Box::new(|| self.lookups.to_bytes()));
        to_bytes_map(&getters, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
        if !is_excluded("vocab", exclude)
            && let Some(raw_vocab) = bundle.get("vocab")
        {
            self.vocab.from_bytes(raw_vocab, exclude)?;
        }
        if !is_excluded("lookups", exclude) {
            if let Some(raw_lookups) = bundle.get("lookups") {
                self.lookups.from_bytes(raw_lookups)?;
            }
            self.validate_required_tables("E912")?;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        if !dir.exists() {
            fs::create_dir_all(&dir)?;
        }
        if !is_excluded("vocab", exclude) {
            self.vocab.to_disk(dir.join("vocab"), exclude)?;
        }
        if !is_excluded("lookups", exclude) {
            self.lookups.to_disk(dir.join("lookups"))?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        if !is_excluded("vocab", exclude) {
            let vocab_dir = dir.join("vocab");
            if vocab_dir.exists() {
                self.vocab.from_disk(&vocab_dir, exclude)?;
            }
        }
        if !is_excluded("lookups", exclude) {
            let lookups_dir = dir.join("lookups");
            self.lookups.from_disk(&lookups_dir)?;
            self.validate_required_tables("E912")?;
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Build the canonical [`FactoryMeta`] for `"lemmatizer"`.
///
/// Uses `mode = Null` in `default_config` so `"en"` automatically selects `"rule"` with
/// [`LemmatizerLangRules::English`] while other languages default to `"lookup"`.
#[must_use]
pub fn lemmatizer_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("model", ConfigValue::Null);
    default_cfg.insert("mode", ConfigValue::Null);
    default_cfg.insert("overwrite", ConfigValue::Bool(false));

    let mut weights = BTreeMap::new();
    weights.insert(String::from("lemma_acc"), Some(1.0));

    FactoryMeta::new("lemmatizer")
        .with_assigns(["token.lemma"])
        .with_default_config(default_cfg)
        .with_default_score_weights(weights)
}

/// Register the unified `"lemmatizer"` factory in `registry`.
pub fn register_lemmatizer_factory(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory("lemmatizer", lemmatizer_factory_meta(), |ctx| {
        let is_english = ctx.lang() == "en";
        let lang_rules = if is_english {
            LemmatizerLangRules::English
        } else {
            LemmatizerLangRules::Default
        };
        let mode = match ctx.pipe_cfg().get("mode") {
            None | Some(ConfigValue::Null) => {
                if is_english {
                    LemmatizerMode::Rule
                } else {
                    LemmatizerMode::Lookup
                }
            }
            Some(ConfigValue::String(s)) => LemmatizerMode::parse(s)?,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string or null for lemmatizer.mode, found {other:?}"
                )));
            }
        };
        let overwrite = match ctx.pipe_cfg().get("overwrite") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for lemmatizer.overwrite, found {other:?}"
                )));
            }
        };
        Ok(Box::new(Lemmatizer::with_options(
            Arc::clone(ctx.vocab()),
            ctx.name(),
            mode,
            overwrite,
            lang_rules,
        )))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn lemmatizer_modes_rules_english_base_form_errors_and_serialization() {
        assert_send_sync::<Lemmatizer>();
        assert_eq!(
            LemmatizerMode::parse("lookup").unwrap(),
            LemmatizerMode::Lookup
        );
        assert_eq!(LemmatizerMode::parse("rule").unwrap(), LemmatizerMode::Rule);
        assert_eq!(
            LemmatizerMode::parse("neural").unwrap_err().code(),
            Some("E1003")
        );

        let vocab = Arc::new(Vocab::new());

        // Missing required table -> E1004 on call.
        let mut lookup_lem = Lemmatizer::new(Arc::clone(&vocab), "lemmatizer");
        let mut doc = Doc::from_words(Arc::clone(&vocab), &["coped", "Apple"], None).unwrap();
        assert_eq!(lookup_lem.call(&mut doc).unwrap_err().code(), Some("E1004"));

        // Empty required table warns and falls back to surface form.
        lookup_lem.lookups_mut().add_table("lemma_lookup").unwrap();
        lookup_lem.call(&mut doc).unwrap();
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "coped");

        // Populated lookup table with overwrite = false vs true.
        lookup_lem
            .lookups_mut()
            .get_table_mut("lemma_lookup")
            .unwrap()
            .set("coped", LookupValue::String(String::from("cope")));
        lookup_lem.call(&mut doc).unwrap();
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "coped");
        lookup_lem.set_overwrite(true);
        lookup_lem.call(&mut doc).unwrap();
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "cope");

        // Rule mode with English base-form rules, rule priority, exceptions, PROPN, PUNCT, and missing POS W108.
        let mut rule_lem = Lemmatizer::with_options(
            Arc::clone(&vocab),
            "lemmatizer",
            LemmatizerMode::Rule,
            true,
            LemmatizerLangRules::English,
        );
        let idx_tbl = rule_lem.lookups_mut().add_table("lemma_index").unwrap();
        idx_tbl.set(
            "verb",
            LookupValue::Array(vec![
                LookupValue::String(String::from("ride")),
                LookupValue::String(String::from("rid")),
                LookupValue::String(String::from("cope")),
            ]),
        );
        let exc_tbl = rule_lem.lookups_mut().add_table("lemma_exc").unwrap();
        let mut verb_exc = BTreeMap::new();
        verb_exc.insert(
            String::from("went"),
            LookupValue::Array(vec![LookupValue::String(String::from("go"))]),
        );
        exc_tbl.set("verb", LookupValue::Map(verb_exc));

        let rules_tbl = rule_lem.lookups_mut().add_table("lemma_rules").unwrap();
        rules_tbl.set(
            "verb",
            LookupValue::Array(vec![
                LookupValue::Array(vec![
                    LookupValue::String(String::from("es")),
                    LookupValue::String(String::from("e")),
                ]),
                LookupValue::Array(vec![
                    LookupValue::String(String::from("es")),
                    LookupValue::String(String::new()),
                ]),
                LookupValue::Array(vec![
                    LookupValue::String(String::from("ing")),
                    LookupValue::String(String::from("e")),
                ]),
            ]),
        );

        let mut rdoc = Doc::from_words(
            Arc::clone(&vocab),
            &["rides", "went", "Apple", "cat", "!", "Untagged"],
            None,
        )
        .unwrap();
        rdoc.token_mut(0).unwrap().set_pos(Pos::Verb);
        rdoc.token_mut(1).unwrap().set_pos(Pos::Verb);
        rdoc.token_mut(2).unwrap().set_pos(Pos::Propn);
        rdoc.token_mut(3).unwrap().set_pos(Pos::Noun);
        rdoc.token_mut(3)
            .unwrap()
            .set_morph_str("Number=Sing")
            .unwrap();
        rdoc.token_mut(4).unwrap().set_pos(Pos::Punct);
        // token 5 has Pos::NoTag -> emits W108 and lowercases.

        rule_lem.call(&mut rdoc).unwrap();
        assert_eq!(rdoc.get(0).unwrap().lemma_().unwrap().as_ref(), "ride");
        assert_eq!(rdoc.get(1).unwrap().lemma_().unwrap().as_ref(), "go");
        assert_eq!(rdoc.get(2).unwrap().lemma_().unwrap().as_ref(), "Apple");
        assert_eq!(rdoc.get(3).unwrap().lemma_().unwrap().as_ref(), "cat");
        assert_eq!(rdoc.get(4).unwrap().lemma_().unwrap().as_ref(), "!");
        assert_eq!(rdoc.get(5).unwrap().lemma_().unwrap().as_ref(), "untagged");

        // Bytes & disk serialization roundtrip and E912 on missing required table during deserialize.
        let bytes = rule_lem.to_bytes(&["vocab"]).unwrap();
        let mut restored = Lemmatizer::with_options(
            Arc::clone(&vocab),
            "lemmatizer",
            LemmatizerMode::Rule,
            false,
            LemmatizerLangRules::English,
        );
        restored.from_bytes(&bytes, &["vocab"]).unwrap();
        assert!(restored.lookups().has_table("lemma_rules"));

        let empty_lem = Lemmatizer::with_options(
            Arc::clone(&vocab),
            "lemmatizer",
            LemmatizerMode::Rule,
            false,
            LemmatizerLangRules::Default,
        );
        let empty_bytes = empty_lem.to_bytes(&["vocab"]).unwrap();
        assert_eq!(
            restored
                .from_bytes(&empty_bytes, &["vocab"])
                .unwrap_err()
                .code(),
            Some("E912")
        );

        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("spacy_rules_lem_{}_{id}", std::process::id()));
        rule_lem.to_disk(&dir, &["vocab"]).unwrap();
        let mut from_disk = Lemmatizer::with_options(
            Arc::clone(&vocab),
            "lemmatizer",
            LemmatizerMode::Rule,
            false,
            LemmatizerLangRules::English,
        );
        from_disk.from_disk(&dir, &["vocab"]).unwrap();
        assert!(from_disk.lookups().has_table("lemma_rules"));
        let _ = fs::remove_dir_all(&dir);
    }
}
