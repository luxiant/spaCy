//! Opaque matcher wrappers isolating the `fancy-regex` backend and custom callbacks (`DQ-63`, `DQ-64`).

use std::fmt;
use std::sync::Arc;

use fancy_regex::Regex;
use spacy_infra::error::{Result, SpacyError};

// DD:DQ-3 — Isolate fancy-regex types and errors behind opaque wrappers and SpacyError.
// DD:DQ-63 — Use fancy-regex as the safe Rust regex backend with immediate compile-time validation.
// DD:DQ-64 — Support both serializable regex patterns and custom Send + Sync callbacks in matcher slots.

type SearchCallback = Arc<dyn Fn(&str) -> Option<(usize, usize)> + Send + Sync>;
type FindIterCallback = Arc<dyn Fn(&str) -> Vec<(usize, usize)> + Send + Sync>;

#[derive(Clone)]
enum SearchMatcherInner {
    Regex { pattern: String, regex: Arc<Regex> },
    Custom(SearchCallback),
}

/// Opaque single-match matcher used for tokenizer `prefix_search`, `suffix_search`,
/// `token_match`, and `url_match` slots.
///
/// Wraps either a compiled regex (preserving its source pattern string for lossless
/// serialization) or a thread-safe custom callback returning `(start_byte, end_byte)`.
#[derive(Clone)]
pub struct SearchMatcher {
    inner: SearchMatcherInner,
}

impl fmt::Debug for SearchMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            SearchMatcherInner::Regex { pattern, .. } => f
                .debug_struct("SearchMatcher::Regex")
                .field("pattern", pattern)
                .finish(),
            SearchMatcherInner::Custom(_) => f.write_str("SearchMatcher::Custom(<fn>)"),
        }
    }
}

impl SearchMatcher {
    /// Compile a regex pattern into a [`SearchMatcher`], preserving the source pattern.
    ///
    /// Returns [`SpacyError::InvalidInput`] if the regex pattern fails to compile.
    pub fn from_pattern(pattern: impl Into<String>) -> Result<Self> {
        let pattern = pattern.into();
        let regex = Regex::new(&pattern)
            .map_err(|err| SpacyError::InvalidInput(format!("invalid regex pattern: {err}")))?;
        Ok(Self {
            inner: SearchMatcherInner::Regex {
                pattern,
                regex: Arc::new(regex),
            },
        })
    }

    /// Wrap a custom thread-safe matching callback returning byte span `(start, end)`.
    #[must_use]
    pub fn from_custom<F>(f: F) -> Self
    where
        F: Fn(&str) -> Option<(usize, usize)> + Send + Sync + 'static,
    {
        Self {
            inner: SearchMatcherInner::Custom(Arc::new(f)),
        }
    }

    /// Return the original regex pattern string, or `None` if this matcher is a custom callback.
    #[must_use]
    pub fn pattern(&self) -> Option<&str> {
        match &self.inner {
            SearchMatcherInner::Regex { pattern, .. } => Some(pattern.as_str()),
            SearchMatcherInner::Custom(_) => None,
        }
    }

    /// Return `true` if this matcher wraps a non-serializable custom callback.
    #[must_use]
    pub const fn is_custom(&self) -> bool {
        matches!(self.inner, SearchMatcherInner::Custom(_))
    }

    /// Find the first match in `text`, returning its UTF-8 byte span `(start, end)`.
    ///
    /// Validates UTF-8 character boundaries and bounds on custom callback results.
    pub fn find(&self, text: &str) -> Result<Option<(usize, usize)>> {
        match &self.inner {
            SearchMatcherInner::Regex { regex, .. } => {
                let matched = regex
                    .find(text)
                    .map_err(|err| SpacyError::Internal(format!("regex match error: {err}")))?;
                Ok(matched.map(|m| (m.start(), m.end())))
            }
            SearchMatcherInner::Custom(cb) => match cb(text) {
                Some((start, end)) => {
                    validate_byte_span(text, start, end)?;
                    Ok(Some((start, end)))
                }
                None => Ok(None),
            },
        }
    }

    /// Evaluate Python `re.Pattern.match` semantics: succeeds only when a match starts at byte `0`.
    pub(crate) fn is_match_at_start(&self, text: &str) -> Result<bool> {
        Ok(matches!(self.find(text)?, Some((0, _))))
    }
}

#[derive(Clone)]
enum FindIterMatcherInner {
    Regex { pattern: String, regex: Arc<Regex> },
    Custom(FindIterCallback),
}

/// Opaque multi-match matcher used for the tokenizer `infix_finditer` slot.
///
/// Wraps either a compiled regex (preserving its source pattern string for lossless
/// serialization) or a thread-safe custom callback returning byte spans `Vec<(start, end)>`.
#[derive(Clone)]
pub struct FindIterMatcher {
    inner: FindIterMatcherInner,
}

impl fmt::Debug for FindIterMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            FindIterMatcherInner::Regex { pattern, .. } => f
                .debug_struct("FindIterMatcher::Regex")
                .field("pattern", pattern)
                .finish(),
            FindIterMatcherInner::Custom(_) => f.write_str("FindIterMatcher::Custom(<fn>)"),
        }
    }
}

impl FindIterMatcher {
    /// Compile a regex pattern into a [`FindIterMatcher`], preserving the source pattern.
    ///
    /// Returns [`SpacyError::InvalidInput`] if the regex pattern fails to compile.
    pub fn from_pattern(pattern: impl Into<String>) -> Result<Self> {
        let pattern = pattern.into();
        let regex = Regex::new(&pattern)
            .map_err(|err| SpacyError::InvalidInput(format!("invalid regex pattern: {err}")))?;
        Ok(Self {
            inner: FindIterMatcherInner::Regex {
                pattern,
                regex: Arc::new(regex),
            },
        })
    }

    /// Wrap a custom thread-safe callback returning UTF-8 byte spans `(start, end)`.
    #[must_use]
    pub fn from_custom<F>(f: F) -> Self
    where
        F: Fn(&str) -> Vec<(usize, usize)> + Send + Sync + 'static,
    {
        Self {
            inner: FindIterMatcherInner::Custom(Arc::new(f)),
        }
    }

    /// Return the original regex pattern string, or `None` if this matcher is a custom callback.
    #[must_use]
    pub fn pattern(&self) -> Option<&str> {
        match &self.inner {
            FindIterMatcherInner::Regex { pattern, .. } => Some(pattern.as_str()),
            FindIterMatcherInner::Custom(_) => None,
        }
    }

    /// Return `true` if this matcher wraps a non-serializable custom callback.
    #[must_use]
    pub const fn is_custom(&self) -> bool {
        matches!(self.inner, FindIterMatcherInner::Custom(_))
    }

    /// Find all non-overlapping matches in `text`, returning UTF-8 byte spans `(start, end)`.
    ///
    /// Validates UTF-8 character boundaries and bounds on every custom callback span.
    pub fn find_all(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        match &self.inner {
            FindIterMatcherInner::Regex { regex, .. } => {
                let mut spans = Vec::new();
                for item in regex.find_iter(text) {
                    let m = item
                        .map_err(|err| SpacyError::Internal(format!("regex match error: {err}")))?;
                    spans.push((m.start(), m.end()));
                }
                Ok(spans)
            }
            FindIterMatcherInner::Custom(cb) => {
                let spans = cb(text);
                for &(start, end) in &spans {
                    validate_byte_span(text, start, end)?;
                }
                Ok(spans)
            }
        }
    }
}

fn validate_byte_span(text: &str, start: usize, end: usize) -> Result<()> {
    if start > end || end > text.len() {
        return Err(SpacyError::InvalidInput(format!(
            "custom matcher returned out-of-bounds byte span ({start}, {end}) for text of length {}",
            text.len()
        )));
    }
    if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
        return Err(SpacyError::InvalidInput(format!(
            "custom matcher returned non-UTF-8 boundary byte span ({start}, {end})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn matchers_are_send_and_sync() {
        assert_send_sync::<SearchMatcher>();
        assert_send_sync::<FindIterMatcher>();
    }

    #[test]
    fn search_matcher_regex_and_start_anchor_semantics() {
        let m = SearchMatcher::from_pattern("test").unwrap();
        assert_eq!(m.pattern(), Some("test"));
        assert!(!m.is_custom());
        assert_eq!(m.find("atest").unwrap(), Some((1, 5)));
        assert!(!m.is_match_at_start("atest").unwrap());
        assert!(m.is_match_at_start("testing").unwrap());

        assert!(matches!(
            SearchMatcher::from_pattern("[unclosed"),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn custom_matchers_validate_bounds_and_utf8_boundaries() {
        let oob = SearchMatcher::from_custom(|_| Some((0, 99)));
        assert!(oob.is_custom());
        assert_eq!(oob.pattern(), None);
        assert!(matches!(oob.find("abc"), Err(SpacyError::InvalidInput(_))));

        let reversed = SearchMatcher::from_custom(|_| Some((2, 1)));
        assert!(matches!(
            reversed.find("abc"),
            Err(SpacyError::InvalidInput(_))
        ));

        let mid_char = SearchMatcher::from_custom(|_| Some((0, 1)));
        assert!(matches!(
            mid_char.find("한글"),
            Err(SpacyError::InvalidInput(_))
        ));

        let iter_bad = FindIterMatcher::from_custom(|_| vec![(0, 1)]);
        assert!(matches!(
            iter_bad.find_all("한글"),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
