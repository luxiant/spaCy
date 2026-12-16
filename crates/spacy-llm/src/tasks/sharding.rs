//! Document sharding engine (`spacy.NTokenEstimator.v1`, `spacy.ShardMapper.v1`) and shard
//! slicing helpers (`DQ-323`).

use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_infra::config::ConfigSection;
use spacy_infra::error::Result;

use crate::error::{config_err, invalid_input_err, ser_err};
use crate::ty::{RenderShardFn, ShardMapper, ShardSpan, TokenEstimator};

// DD:DQ-323 — Provide deterministic document sharding engine with strict positive bounds and non-serializable Custom rejection.

/// Default safety buffer multiplier applied to estimated prompt tokens (upstream `buffer_frac = 1.1`).
pub const DEFAULT_SHARD_BUFFER_FRAC: f64 = 1.1;

/// Default whitespace-based token estimator matching upstream `spacy.NTokenEstimator.v1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WhitespaceTokenEstimator;

impl TokenEstimator for WhitespaceTokenEstimator {
    fn estimate_tokens(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

/// Extract the lossless text substring covered by `span` inside `doc`.
pub fn shard_text(doc: &Doc, span: ShardSpan) -> Result<String> {
    if span.end > doc.len() || span.start > span.end {
        return Err(invalid_input_err(format!(
            "invalid shard span [{}..{}) for Doc of length {}",
            span.start,
            span.end,
            doc.len()
        )));
    }
    if span.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::new();
    for idx in span.start..span.end {
        let tok = doc
            .get(idx)
            .ok_or_else(|| invalid_input_err(format!("token index {idx} out of bounds for Doc")))?;
        out.push_str(tok.text());
        if idx + 1 < span.end {
            out.push_str(tok.whitespace_());
        }
    }
    Ok(out)
}

/// Serializable representation of [`ShardMapperKind`] for deterministic task persistence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SerializedShardMapper {
    /// No sharding; emit one shard per document.
    Doc,
    /// Greedy binary-search token sharding.
    Sharded {
        /// Optional explicit token ceiling overriding the backend `context_length`.
        max_tokens: Option<usize>,
        /// Safety multiplier applied to estimated token counts (default `1.1`).
        buffer_frac: f64,
    },
    /// Registry-backed mapper identifier.
    Registered {
        /// Registered `@llm_misc` name.
        name: String,
    },
}

/// Unified shard mapper supporting serializable built-in, registered, and non-serializable custom variants.
#[derive(Clone)]
pub enum ShardMapperKind {
    /// Emit the whole document as a single shard without splitting.
    Doc,
    /// Greedy binary-search sharding matching upstream `spacy.ShardMapper.v1`.
    Sharded {
        /// Optional explicit token budget; when `None`, uses the backend's `context_length`.
        max_tokens: Option<usize>,
        /// Safety multiplier applied to estimated tokens (must be finite and `> 0.0`).
        buffer_frac: f64,
        /// Token count estimator (defaults to [`WhitespaceTokenEstimator`]).
        estimator: Arc<dyn TokenEstimator>,
    },
    /// Registry-resolved shard mapper preserving its name and configuration for serialization.
    Registered {
        /// Registered name in `RegistryHub` (`@llm_misc`).
        name: String,
        /// Configuration section used to reconstruct the registered mapper.
        config: ConfigSection,
        /// Resolved mapper implementation.
        mapper: Arc<dyn ShardMapper>,
    },
    /// Non-serializable custom Rust shard mapper; serialization returns [`spacy_infra::error::SpacyError::Serialization`].
    Custom(Arc<dyn ShardMapper>),
}

impl Default for ShardMapperKind {
    fn default() -> Self {
        Self::Sharded {
            max_tokens: None,
            buffer_frac: DEFAULT_SHARD_BUFFER_FRAC,
            estimator: Arc::new(WhitespaceTokenEstimator),
        }
    }
}

impl fmt::Debug for ShardMapperKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Doc => f.write_str("Doc"),
            Self::Sharded {
                max_tokens,
                buffer_frac,
                ..
            } => f
                .debug_struct("Sharded")
                .field("max_tokens", max_tokens)
                .field("buffer_frac", buffer_frac)
                .finish_non_exhaustive(),
            Self::Registered { name, .. } => {
                f.debug_struct("Registered").field("name", name).finish()
            }
            Self::Custom(_) => f.write_str("Custom(<mapper>)"),
        }
    }
}

impl ShardMapperKind {
    /// Construct a validated [`ShardMapperKind::Sharded`] mapper.
    ///
    /// Rejects `max_tokens == Some(0)` and non-positive or non-finite `buffer_frac`.
    pub fn sharded(max_tokens: Option<usize>, buffer_frac: f64) -> Result<Self> {
        if max_tokens == Some(0) {
            return Err(config_err("shard max_tokens must be greater than 0"));
        }
        if !buffer_frac.is_finite() || buffer_frac <= 0.0 {
            return Err(config_err(format!(
                "shard buffer_frac must be finite and > 0.0, got {buffer_frac}"
            )));
        }
        Ok(Self::Sharded {
            max_tokens,
            buffer_frac,
            estimator: Arc::new(WhitespaceTokenEstimator),
        })
    }

    /// Construct a validated [`ShardMapperKind::Sharded`] mapper with a custom [`TokenEstimator`].
    pub fn sharded_with_estimator(
        max_tokens: Option<usize>,
        buffer_frac: f64,
        estimator: Arc<dyn TokenEstimator>,
    ) -> Result<Self> {
        if max_tokens == Some(0) {
            return Err(config_err("shard max_tokens must be greater than 0"));
        }
        if !buffer_frac.is_finite() || buffer_frac <= 0.0 {
            return Err(config_err(format!(
                "shard buffer_frac must be finite and > 0.0, got {buffer_frac}"
            )));
        }
        Ok(Self::Sharded {
            max_tokens,
            buffer_frac,
            estimator,
        })
    }

    /// Construct a non-serializable custom shard mapper.
    #[must_use]
    pub fn custom<M: ShardMapper + 'static>(mapper: M) -> Self {
        Self::Custom(Arc::new(mapper))
    }

    /// Return `true` when this mapper can be serialized.
    #[must_use]
    pub fn is_serializable(&self) -> bool {
        !matches!(self, Self::Custom(_))
    }

    /// Convert into a serializable representation or fail with [`spacy_infra::error::SpacyError::Serialization`].
    pub fn to_serializable(&self) -> Result<SerializedShardMapper> {
        match self {
            Self::Doc => Ok(SerializedShardMapper::Doc),
            Self::Sharded {
                max_tokens,
                buffer_frac,
                ..
            } => Ok(SerializedShardMapper::Sharded {
                max_tokens: *max_tokens,
                buffer_frac: *buffer_frac,
            }),
            Self::Registered { name, .. } => {
                Ok(SerializedShardMapper::Registered { name: name.clone() })
            }
            Self::Custom(_) => Err(ser_err(
                "msgpack",
                "cannot serialize custom non-serializable ShardMapperKind::Custom",
            )),
        }
    }

    /// Reconstruct a built-in [`ShardMapperKind`] from its serialized form.
    pub fn from_serializable(ser: SerializedShardMapper) -> Result<Self> {
        match ser {
            SerializedShardMapper::Doc => Ok(Self::Doc),
            SerializedShardMapper::Sharded {
                max_tokens,
                buffer_frac,
            } => Self::sharded(max_tokens, buffer_frac),
            SerializedShardMapper::Registered { name } => {
                if name == "spacy.ShardMapper.v1" {
                    Ok(Self::default())
                } else {
                    Err(config_err(format!(
                        "cannot reconstruct unknown registered shard mapper '{name}' without RegistryHub"
                    )))
                }
            }
        }
    }

    /// Map `doc` into deterministic [`ShardSpan`] slices respecting `context_length`.
    pub fn map_doc(
        &self,
        doc: &Doc,
        context_length: Option<usize>,
        render_shard: RenderShardFn<'_>,
    ) -> Result<Vec<ShardSpan>> {
        let full_span = ShardSpan::new(0, doc.len());
        if doc.is_empty() {
            return Ok(vec![full_span]);
        }

        match self {
            Self::Doc => Ok(vec![full_span]),
            Self::Sharded {
                max_tokens,
                buffer_frac,
                estimator,
            } => {
                let effective_limit = match (*max_tokens, context_length) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let Some(limit) = effective_limit else {
                    return Ok(vec![full_span]);
                };
                if limit == 0 {
                    return Err(config_err("context_length for sharding must be > 0"));
                }
                greedy_binary_shard(doc, limit, *buffer_frac, estimator.as_ref(), render_shard)
            }
            Self::Registered { mapper, .. } | Self::Custom(mapper) => {
                let Some(limit) = context_length else {
                    return Ok(vec![full_span]);
                };
                if limit == 0 {
                    return Err(config_err("context_length for sharding must be > 0"));
                }
                mapper.map_doc(doc, limit, render_shard)
            }
        }
    }
}

/// Greedy binary-search halving shard algorithm matching upstream `spacy.ShardMapper.v1`.
fn greedy_binary_shard(
    doc: &Doc,
    context_length: usize,
    buffer_frac: f64,
    estimator: &dyn TokenEstimator,
    render_shard: RenderShardFn<'_>,
) -> Result<Vec<ShardSpan>> {
    let full = ShardSpan::new(0, doc.len());
    let full_prompt = render_shard(full, 0, 1)?;
    let limit_f64 = context_length as f64;
    if (estimator.estimate_tokens(&full_prompt) as f64) * buffer_frac <= limit_f64 {
        return Ok(vec![full]);
    }

    let mut shards = Vec::new();
    let mut start_idx = 0usize;
    let total_tokens = doc.len();

    while start_idx < total_tokens {
        let remaining = total_tokens - start_idx;
        let mut take = if shards.is_empty() {
            (remaining / 2).max(1)
        } else {
            remaining
        };

        let chosen = loop {
            let span = ShardSpan::new(start_idx, start_idx + take);
            let est_shards = shards.len() + remaining.div_ceil(take);
            let prompt = render_shard(span, shards.len(), est_shards.max(1))?;
            let fits = (estimator.estimate_tokens(&prompt) as f64) * buffer_frac <= limit_f64;
            if fits {
                break span;
            }
            if take <= 1 {
                return Err(invalid_input_err(
                    "prompt size exceeds context_length even for a single-token shard; reduce template or few-shot size",
                ));
            }
            take = (take / 2).max(1);
        };

        shards.push(chosen);
        start_idx = chosen.end;
    }

    Ok(shards)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::vocab::Vocab;
    use std::sync::Arc;

    #[test]
    fn sharding_splits_long_doc_and_rejects_zero_or_impossible_budget() {
        assert!(ShardMapperKind::sharded(Some(0), 1.1).is_err());
        assert!(ShardMapperKind::sharded(Some(10), 0.0).is_err());
        assert!(ShardMapperKind::sharded(Some(10), f64::NAN).is_err());

        let vocab = Arc::new(Vocab::new());
        let words: Vec<&str> = vec![
            "one", "two", "three", "four", "five", "six", "seven", "eight",
        ];
        let doc = Doc::from_words(vocab, &words, None).unwrap();

        let mapper = ShardMapperKind::sharded(Some(4), 1.0).unwrap();
        let spans = mapper
            .map_doc(&doc, None, &|span, _, _| shard_text(&doc, span))
            .unwrap();
        assert!(spans.len() >= 2);
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[spans.len() - 1].end, doc.len());
        for pair in spans.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }

        // Prompt overhead larger than budget fails even on 1 token
        let impossible = ShardMapperKind::sharded(Some(2), 1.0).unwrap();
        let err = impossible
            .map_doc(&doc, None, &|span, _, _| {
                Ok(format!("prefix a b c {}", shard_text(&doc, span)?))
            })
            .unwrap_err();
        assert!(matches!(
            err,
            spacy_infra::error::SpacyError::InvalidInput(_)
        ));
    }
}
