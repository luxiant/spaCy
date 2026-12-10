//! Layer 5 Knowledge Base abstraction (`KnowledgeBase`, `Candidate`, and `InMemoryLookupKB`)
//! (`DQ-92`~`DQ-95`, `DQ-123`).

pub mod in_memory;

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::Span;
use spacy_core::typedefs::HashId;
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;

pub use in_memory::{InMemoryLookupKB, PRIOR_PROB_SUM_TOLERANCE};

// DD:DQ-92 — Define object-safe Send+Sync KnowledgeBase trait and Candidate with f32 entity_freq and exclude disk I/O.
// DD:DQ-123 — Populate real entity vectors in Candidate and KnowledgeBase backed by spacy-tensor.

/// Candidate linking a textual alias mention to a Knowledge Base entity (`DQ-92`, `DQ-123`).
#[derive(Debug, Clone)]
pub struct Candidate {
    vocab: Arc<Vocab>,
    entity: HashId,
    entity_freq: f32,
    entity_vector: Vec<f32>,
    alias: HashId,
    prior_prob: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
            && self.entity_freq.to_bits() == other.entity_freq.to_bits()
            && self.entity_vector.len() == other.entity_vector.len()
            && self
                .entity_vector
                .iter()
                .zip(other.entity_vector.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self.alias == other.alias
            && self.prior_prob.to_bits() == other.prior_prob.to_bits()
    }
}

impl Eq for Candidate {}

impl Candidate {
    /// Construct a new [`Candidate`] bound to `vocab` with an empty entity vector.
    #[must_use]
    pub const fn new(
        vocab: Arc<Vocab>,
        entity: HashId,
        entity_freq: f32,
        alias: HashId,
        prior_prob: f32,
    ) -> Self {
        Self {
            vocab,
            entity,
            entity_freq,
            entity_vector: Vec::new(),
            alias,
            prior_prob,
        }
    }

    /// Construct a new [`Candidate`] bound to `vocab` carrying an explicit `entity_vector`.
    #[must_use]
    pub const fn with_vector(
        vocab: Arc<Vocab>,
        entity: HashId,
        entity_freq: f32,
        entity_vector: Vec<f32>,
        alias: HashId,
        prior_prob: f32,
    ) -> Self {
        Self {
            vocab,
            entity,
            entity_freq,
            entity_vector,
            alias,
            prior_prob,
        }
    }

    /// Return the entity hash ID.
    #[must_use]
    pub const fn entity(&self) -> HashId {
        self.entity
    }

    /// Resolve the entity string identifier from `Vocab::strings`.
    pub fn entity_(&self) -> Result<Arc<str>> {
        self.vocab.strings().get(self.entity)
    }

    /// Return the alias hash ID.
    #[must_use]
    pub const fn alias(&self) -> HashId {
        self.alias
    }

    /// Resolve the alias string from `Vocab::strings`.
    pub fn alias_(&self) -> Result<Arc<str>> {
        self.vocab.strings().get(self.alias)
    }

    /// Return the corpus frequency / log-frequency associated with this entity (`f32`).
    #[must_use]
    pub const fn entity_freq(&self) -> f32 {
        self.entity_freq
    }

    /// Return the prior probability `P(entity | alias)`.
    #[must_use]
    pub const fn prior_prob(&self) -> f32 {
        self.prior_prob
    }

    /// Return the entity's embedding vector.
    pub fn entity_vector(&self) -> Result<Vec<f32>> {
        Ok(self.entity_vector.clone())
    }
}

/// Object-safe, thread-safe Knowledge Base interface (`DQ-92`).
///
/// Queries take `&self` (`Send + Sync`) while deserialization and concrete mutations require `&mut self`.
pub trait KnowledgeBase: Send + Sync {
    /// Return a reference to the backing shared [`Vocab`].
    fn vocab(&self) -> &Arc<Vocab>;

    /// Return the configured entity vector dimensionality.
    fn entity_vector_length(&self) -> usize;

    /// Return candidate entities matching `mention`.
    fn get_candidates(&self, mention: Span<'_>) -> Result<Vec<Candidate>>;

    /// Return candidate lists for a batch of entity mentions.
    fn get_candidates_batch(&self, mentions: &[Span<'_>]) -> Result<Vec<Vec<Candidate>>> {
        let mut out = Vec::with_capacity(mentions.len());
        for &mention in mentions {
            out.push(self.get_candidates(mention)?);
        }
        Ok(out)
    }

    /// Return the entity embedding vector (returns a zero vector of length `entity_vector_length` if unknown).
    fn get_vector(&self, entity: &str) -> Result<Vec<f32>>;

    /// Return entity embedding vectors for a batch of entity identifiers.
    fn get_vectors(&self, entities: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(entities.len());
        for &entity in entities {
            out.push(self.get_vector(entity)?);
        }
        Ok(out)
    }

    /// Serialize this Knowledge Base into a deterministic binary bundle.
    fn to_bytes(&self) -> Result<Vec<u8>>;

    /// Restore this Knowledge Base from a binary bundle, replacing existing state on success.
    // Preserves spaCy's in-place `from_bytes(&mut self, ...)` method name on the object-safe trait (`F-1`, `DQ-92`).
    #[allow(clippy::wrong_self_convention)]
    fn from_bytes(&mut self, bytes: &[u8]) -> Result<()>;

    /// Persist this Knowledge Base to directory `path`, respecting `exclude`.
    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()>;

    /// Load this Knowledge Base from directory `path`, respecting `exclude`.
    // Preserves spaCy's in-place `from_disk(&mut self, ...)` method name on the object-safe trait (`F-1`, `DQ-92`).
    #[allow(clippy::wrong_self_convention)]
    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()>;

    /// Downcast helper returning `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Mutable downcast helper returning `&mut dyn Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Free-function helper matching `spacy.kb.get_candidates`.
pub fn get_candidates(kb: &dyn KnowledgeBase, mention: Span<'_>) -> Result<Vec<Candidate>> {
    kb.get_candidates(mention)
}

/// Free-function helper matching `spacy.kb.get_candidates_batch`.
pub fn get_candidates_batch(
    kb: &dyn KnowledgeBase,
    mentions: &[Span<'_>],
) -> Result<Vec<Vec<Candidate>>> {
    kb.get_candidates_batch(mentions)
}
