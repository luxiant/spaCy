//! Deterministic in-memory lookup Knowledge Base (`InMemoryLookupKB`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::Span;
use spacy_core::typedefs::HashId;
use spacy_core::util::{BytesGetter, to_bytes_map};
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};
use spacy_tensor::array::Floats2d;
use spacy_tensor::msgpack_numpy::{dumps_floats2d, loads_floats2d};

use crate::diag::emit_warning;
use crate::kb::{Candidate, KnowledgeBase};

// DD:DQ-93 — Store entities and aliases deterministically in BTreeMap with strict domain validation.
// DD:DQ-95 — Serialize via 4-key MessagePack bundle and exclude-aware directory layout (contents + strings.json).
// DD:DQ-123 — Back InMemoryLookupKB entity vectors with Floats2d, E141 validation, and msgpack_numpy serialization.

/// Floating-point rounding tolerance matching Python spaCy's `1.00001` cumulative prior probability cap.
pub const PRIOR_PROB_SUM_TOLERANCE: f64 = 1e-5;

const MAX_PRIOR_PROB_SUM: f64 = 1.0 + PRIOR_PROB_SUM_TOLERANCE;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct EntityRecord {
    freq: f32,
    vector_row: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct AliasCandidate {
    entity: HashId,
    prior_prob: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct KbHeader {
    nr_entities: usize,
    nr_aliases: usize,
    entity_vector_length: usize,
}

/// Deterministic in-memory [`KnowledgeBase`] implementation.
///
/// Corresponds to Python `spacy.kb.InMemoryLookupKB`.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_core::Vocab;
/// use spacy_rules::{InMemoryLookupKB, KnowledgeBase};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Arc::new(Vocab::new());
/// let mut kb = InMemoryLookupKB::new(vocab, 2)?;
/// kb.add_entity("Q312", 10.0, &[1.0, 0.0])?;
/// kb.add_alias("Apple", &["Q312"], &[1.0])?;
/// assert_eq!(kb.get_size_entities(), 1);
/// assert_eq!(kb.get_size_aliases(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct InMemoryLookupKB {
    vocab: Arc<Vocab>,
    entity_vector_length: usize,
    entity_vectors: Floats2d,
    entities: BTreeMap<HashId, EntityRecord>,
    aliases: BTreeMap<HashId, Vec<AliasCandidate>>,
}

impl InMemoryLookupKB {
    /// Create an empty [`InMemoryLookupKB`] bound to `vocab` with entity vector dimensionality `entity_vector_length`.
    pub fn new(vocab: Arc<Vocab>, entity_vector_length: usize) -> Result<Self> {
        let entity_vectors = Floats2d::zeros(0, entity_vector_length)?;
        Ok(Self {
            vocab,
            entity_vector_length,
            entity_vectors,
            entities: BTreeMap::new(),
            aliases: BTreeMap::new(),
        })
    }

    /// Borrow the compact `(nr_entities, entity_vector_length)` entity vector matrix.
    #[must_use]
    pub const fn entity_vectors_matrix(&self) -> &Floats2d {
        &self.entity_vectors
    }

    /// Return the number of entities stored in this KB (equivalent to [`Self::get_size_entities`]).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Return `true` if no entities are stored in this KB.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Return the number of registered entities.
    #[must_use]
    pub fn get_size_entities(&self) -> usize {
        self.entities.len()
    }

    /// Return the number of registered aliases.
    #[must_use]
    pub fn get_size_aliases(&self) -> usize {
        self.aliases.len()
    }

    /// Return all registered entity string identifiers in deterministic hash-key order.
    pub fn get_entity_strings(&self) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(self.entities.len());
        for &entity_hash in self.entities.keys() {
            out.push(self.vocab.strings().get(entity_hash)?.to_string());
        }
        Ok(out)
    }

    /// Return all registered alias strings in deterministic hash-key order.
    pub fn get_alias_strings(&self) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(self.aliases.len());
        for &alias_hash in self.aliases.keys() {
            out.push(self.vocab.strings().get(alias_hash)?.to_string());
        }
        Ok(out)
    }

    /// Return `true` if `entity` is registered in this KB.
    #[must_use]
    pub fn contains_entity(&self, entity: &str) -> bool {
        let entity_hash = self.vocab.strings().as_int(entity);
        self.entities.contains_key(&entity_hash)
    }

    /// Return `true` if `alias` is registered in this KB.
    #[must_use]
    pub fn contains_alias(&self, alias: &str) -> bool {
        let alias_hash = self.vocab.strings().as_int(alias);
        self.aliases.contains_key(&alias_hash)
    }

    /// Add a single entity to the KB, returning its interned [`HashId`].
    ///
    /// - Duplicate entities emit `[W018]` and are ignored without overwriting prior frequency or vector.
    /// - Vector length mismatch against `entity_vector_length` returns `SpacyError::Domain` (`E141`).
    pub fn add_entity(&mut self, entity: &str, freq: f32, entity_vector: &[f32]) -> Result<HashId> {
        let existing_hash = self.vocab.strings().as_int(entity);
        if self.entities.contains_key(&existing_hash) {
            emit_warning(
                "W018",
                &format!(
                    "Entity '{entity}' already exists in the Knowledge Base - ignoring the duplicate entry."
                ),
            );
            return Ok(existing_hash);
        }
        if entity_vector.len() != self.entity_vector_length {
            return Err(SpacyError::domain(
                "E141",
                format!(
                    "Entity vectors in the Knowledge Base should be of length {}, but found a vector of length {}.",
                    self.entity_vector_length,
                    entity_vector.len()
                ),
            ));
        }

        let entity_hash = self.vocab.strings().add(entity)?;
        let vector_row = self.entity_vectors.nrows();
        let existing = self.entity_vectors.as_slice()?;
        let mut flat = Vec::with_capacity(existing.len().saturating_add(entity_vector.len()));
        flat.extend_from_slice(existing);
        flat.extend_from_slice(entity_vector);
        self.entity_vectors = Floats2d::from_vec(vector_row + 1, self.entity_vector_length, flat)?;
        self.entities
            .insert(entity_hash, EntityRecord { freq, vector_row });
        Ok(entity_hash)
    }

    /// Replace all entities (and reset existing aliases) from parallel slices.
    ///
    /// - Mismatched slice lengths return `SpacyError::Domain` (`E140`).
    /// - Any entity vector whose length differs from `entity_vector_length` returns `E141` atomically.
    /// - Duplicate entries emit `[W018]` and keep the first occurrence.
    pub fn set_entities(
        &mut self,
        entities: &[&str],
        freqs: &[f32],
        entity_vectors: &[&[f32]],
    ) -> Result<()> {
        if entities.len() != freqs.len() || entities.len() != entity_vectors.len() {
            return Err(SpacyError::domain(
                "E140",
                "The list of entities, prior probabilities/frequencies and entity vectors should be of equal length.",
            ));
        }
        for vec in entity_vectors {
            if vec.len() != self.entity_vector_length {
                return Err(SpacyError::domain(
                    "E141",
                    format!(
                        "Entity vectors in the Knowledge Base should be of length {}, but found a vector of length {}.",
                        self.entity_vector_length,
                        vec.len()
                    ),
                ));
            }
        }

        let mut new_entities = BTreeMap::new();
        let mut new_flat =
            Vec::with_capacity(entities.len().saturating_mul(self.entity_vector_length));
        let mut next_row = 0usize;
        for ((&entity, &freq), &vec) in entities.iter().zip(freqs.iter()).zip(entity_vectors.iter())
        {
            let entity_hash = self.vocab.strings().add(entity)?;
            if let std::collections::btree_map::Entry::Vacant(slot) =
                new_entities.entry(entity_hash)
            {
                slot.insert(EntityRecord {
                    freq,
                    vector_row: next_row,
                });
                new_flat.extend_from_slice(vec);
                next_row += 1;
            } else {
                emit_warning(
                    "W018",
                    &format!(
                        "Entity '{entity}' already exists in the Knowledge Base - ignoring the duplicate entry."
                    ),
                );
            }
        }

        self.entity_vectors =
            Floats2d::from_vec(new_entities.len(), self.entity_vector_length, new_flat)?;
        self.entities = new_entities;
        self.aliases.clear();
        Ok(())
    }

    /// Remove `entity` from the KB (`E134` if unregistered), compact entity vectors deterministically,
    /// and strip it from all alias candidate lists.
    ///
    /// Any alias whose remaining candidate list becomes empty is also removed.
    pub fn remove_entity(&mut self, entity: &str) -> Result<()> {
        let entity_hash = self.vocab.strings().as_int(entity);
        let Some(removed) = self.entities.remove(&entity_hash) else {
            return Err(SpacyError::domain(
                "E134",
                format!("Entity '{entity}' is not defined in the Knowledge Base."),
            ));
        };

        let width = self.entity_vector_length;
        let remaining_rows = self.entities.len();
        let mut new_flat = Vec::with_capacity(remaining_rows.saturating_mul(width));
        let old_slice = self.entity_vectors.as_slice()?;
        for row_idx in 0..self.entity_vectors.nrows() {
            if row_idx == removed.vector_row {
                continue;
            }
            let start = row_idx * width;
            new_flat.extend_from_slice(&old_slice[start..start + width]);
        }
        self.entity_vectors = Floats2d::from_vec(remaining_rows, width, new_flat)?;
        for rec in self.entities.values_mut() {
            if rec.vector_row > removed.vector_row {
                rec.vector_row -= 1;
            }
        }

        for cands in self.aliases.values_mut() {
            cands.retain(|c| c.entity != entity_hash);
        }
        self.aliases.retain(|_, cands| !cands.is_empty());
        Ok(())
    }

    /// Register a new textual `alias` mapped to candidate `entities` and `probabilities`.
    ///
    /// - Empty `alias` -> `E890`.
    /// - Length mismatch between `entities` and `probabilities` -> `E132`.
    /// - Non-finite, `< 0.0`, `> 1.0`, or sum `> 1.00001` probability -> `E133`.
    /// - Duplicate `alias` -> emits `[W017]` and returns without overwriting.
    /// - Unregistered entity in `entities` -> `E134`.
    pub fn add_alias(
        &mut self,
        alias: &str,
        entities: &[&str],
        probabilities: &[f32],
    ) -> Result<HashId> {
        if alias.is_empty() {
            return Err(SpacyError::domain(
                "E890",
                "Cannot add the alias '' to the Knowledge base. Each alias should be a meaningful string.",
            ));
        }
        if entities.len() != probabilities.len() {
            return Err(SpacyError::domain(
                "E132",
                format!(
                    "The vectors for entities and probabilities for alias '{alias}' should have equal length, but found {} and {} respectively.",
                    entities.len(),
                    probabilities.len()
                ),
            ));
        }

        let mut prob_sum = 0.0_f64;
        for &p in probabilities {
            validate_single_prob(alias, p)?;
            prob_sum += f64::from(p);
        }
        if prob_sum > MAX_PRIOR_PROB_SUM {
            return Err(SpacyError::domain(
                "E133",
                format!(
                    "The sum of prior probabilities for alias '{alias}' should not exceed 1, but found {prob_sum}."
                ),
            ));
        }

        let alias_hash = self.vocab.strings().add(alias)?;
        if self.aliases.contains_key(&alias_hash) {
            emit_warning(
                "W017",
                &format!("Alias '{alias}' already exists in the Knowledge Base."),
            );
            return Ok(alias_hash);
        }

        let mut cands = Vec::with_capacity(entities.len());
        for (&entity, &prob) in entities.iter().zip(probabilities.iter()) {
            let entity_hash = self.vocab.strings().as_int(entity);
            if !self.entities.contains_key(&entity_hash) {
                return Err(SpacyError::domain(
                    "E134",
                    format!("Entity '{entity}' is not defined in the Knowledge Base."),
                ));
            }
            cands.push(AliasCandidate {
                entity: entity_hash,
                prior_prob: prob,
            });
        }

        self.aliases.insert(alias_hash, cands);
        Ok(alias_hash)
    }

    /// Append a `(entity, prior_prob)` candidate to an existing `alias`.
    ///
    /// Emits `[W024]` if the `(alias, entity)` pair is already present.
    pub fn append_alias(&mut self, alias: &str, entity: &str, prior_prob: f32) -> Result<()> {
        self.append_alias_with_options(alias, entity, prior_prob, false)
    }

    /// Append a `(entity, prior_prob)` candidate to an existing `alias`, optionally suppressing `[W024]`.
    pub fn append_alias_with_options(
        &mut self,
        alias: &str,
        entity: &str,
        prior_prob: f32,
        ignore_warnings: bool,
    ) -> Result<()> {
        let alias_hash = self.vocab.strings().as_int(alias);
        if !self.aliases.contains_key(&alias_hash) {
            return Err(SpacyError::domain(
                "E176",
                format!("Alias '{alias}' is not defined in the Knowledge Base."),
            ));
        }
        let entity_hash = self.vocab.strings().as_int(entity);
        if !self.entities.contains_key(&entity_hash) {
            return Err(SpacyError::domain(
                "E134",
                format!("Entity '{entity}' is not defined in the Knowledge Base."),
            ));
        }
        validate_single_prob(alias, prior_prob)?;

        let Some(cands) = self.aliases.get_mut(&alias_hash) else {
            return Err(SpacyError::domain(
                "E176",
                format!("Alias '{alias}' is not defined in the Knowledge Base."),
            ));
        };

        let current_sum: f64 = cands.iter().map(|c| f64::from(c.prior_prob)).sum();
        let new_sum = current_sum + f64::from(prior_prob);
        if new_sum > MAX_PRIOR_PROB_SUM {
            return Err(SpacyError::domain(
                "E133",
                format!(
                    "The sum of prior probabilities for alias '{alias}' should not exceed 1, but found {new_sum}."
                ),
            ));
        }

        if cands.iter().any(|c| c.entity == entity_hash) {
            if !ignore_warnings {
                emit_warning(
                    "W024",
                    &format!(
                        "Entity '{entity}' - Alias '{alias}' combination already exists in the Knowledge Base."
                    ),
                );
            }
            return Ok(());
        }

        cands.push(AliasCandidate {
            entity: entity_hash,
            prior_prob,
        });
        Ok(())
    }

    /// Remove `alias` from the KB (`E176` if unregistered).
    pub fn remove_alias(&mut self, alias: &str) -> Result<()> {
        let alias_hash = self.vocab.strings().as_int(alias);
        if self.aliases.remove(&alias_hash).is_none() {
            return Err(SpacyError::domain(
                "E176",
                format!("Alias '{alias}' is not defined in the Knowledge Base."),
            ));
        }
        Ok(())
    }

    /// Return the prior probability `P(entity | alias)`, or `0.0` if unknown.
    #[must_use]
    pub fn get_prior_prob(&self, entity: &str, alias: &str) -> f32 {
        let entity_hash = self.vocab.strings().as_int(entity);
        let alias_hash = self.vocab.strings().as_int(alias);
        if !self.entities.contains_key(&entity_hash) {
            return 0.0;
        }
        let Some(cands) = self.aliases.get(&alias_hash) else {
            return 0.0;
        };
        for cand in cands {
            if cand.entity == entity_hash {
                return cand.prior_prob;
            }
        }
        0.0
    }

    /// Return all [`Candidate`] entries registered for textual `alias` (empty `Vec` if unknown).
    #[must_use]
    pub fn get_alias_candidates(&self, alias: &str) -> Vec<Candidate> {
        let alias_hash = self.vocab.strings().as_int(alias);
        let Some(cands) = self.aliases.get(&alias_hash) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(cands.len());
        for cand in cands {
            if let Some(rec) = self.entities.get(&cand.entity) {
                let entity_vec = match self.entity_vectors.row(rec.vector_row) {
                    Some(row) => row.to_vec(),
                    None => vec![0.0_f32; self.entity_vector_length],
                };
                out.push(Candidate::with_vector(
                    Arc::clone(&self.vocab),
                    cand.entity,
                    rec.freq,
                    entity_vec,
                    alias_hash,
                    cand.prior_prob,
                ));
            }
        }
        out
    }
}

impl KnowledgeBase for InMemoryLookupKB {
    fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    fn entity_vector_length(&self) -> usize {
        self.entity_vector_length
    }

    fn get_candidates(&self, mention: Span<'_>) -> Result<Vec<Candidate>> {
        Ok(self.get_alias_candidates(mention.text()))
    }

    fn get_vector(&self, entity: &str) -> Result<Vec<f32>> {
        let entity_hash = self.vocab.strings().as_int(entity);
        match self.entities.get(&entity_hash) {
            Some(rec) => {
                let row = self.entity_vectors.row(rec.vector_row).ok_or_else(|| {
                    SpacyError::Internal(format!(
                        "InMemoryLookupKB vector_row {} out of bounds ({})",
                        rec.vector_row,
                        self.entity_vectors.nrows()
                    ))
                })?;
                Ok(row.to_vec())
            }
            None => Ok(vec![0.0_f32; self.entity_vector_length]),
        }
    }

    fn to_bytes(&self) -> Result<Vec<u8>> {
        let header = KbHeader {
            nr_entities: self.entities.len(),
            nr_aliases: self.aliases.len(),
            entity_vector_length: self.entity_vector_length,
        };
        let mut entries: Vec<(HashId, f32)> = Vec::with_capacity(self.entities.len());
        let mut ordered_flat: Vec<f32> = Vec::with_capacity(
            self.entities
                .len()
                .saturating_mul(self.entity_vector_length),
        );
        for (&id, rec) in &self.entities {
            entries.push((id, rec.freq));
            let row = self.entity_vectors.row(rec.vector_row).ok_or_else(|| {
                SpacyError::Internal(format!(
                    "InMemoryLookupKB vector_row {} out of bounds ({})",
                    rec.vector_row,
                    self.entity_vectors.nrows()
                ))
            })?;
            ordered_flat.extend_from_slice(row);
        }
        let ordered_vectors =
            Floats2d::from_vec(self.entities.len(), self.entity_vector_length, ordered_flat)?;

        let aliases: Vec<(HashId, Vec<(HashId, f32)>)> = self
            .aliases
            .iter()
            .map(|(&alias_id, cands)| {
                (
                    alias_id,
                    cands.iter().map(|c| (c.entity, c.prior_prob)).collect(),
                )
            })
            .collect();

        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("header", Box::new(|| msgpack_dumps(&header)));
        getters.insert(
            "entity_vectors",
            Box::new(|| dumps_floats2d(&ordered_vectors)),
        );
        getters.insert("entries", Box::new(|| msgpack_dumps(&entries)));
        getters.insert("aliases", Box::new(|| msgpack_dumps(&aliases)));

        to_bytes_map(&getters, &[])
    }

    fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;

        let header_raw = bundle
            .get("header")
            .ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("InMemoryLookupKB payload missing required key 'header'"),
            })?;
        let vectors_raw =
            bundle
                .get("entity_vectors")
                .ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from(
                        "InMemoryLookupKB payload missing required key 'entity_vectors'",
                    ),
                })?;
        let entries_raw = bundle
            .get("entries")
            .ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("InMemoryLookupKB payload missing required key 'entries'"),
            })?;
        let aliases_raw = bundle
            .get("aliases")
            .ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("InMemoryLookupKB payload missing required key 'aliases'"),
            })?;

        let header: KbHeader = msgpack_loads(header_raw)?;
        let entity_vectors = loads_floats2d(vectors_raw)?;
        let entries_list: Vec<(HashId, f32)> = msgpack_loads(entries_raw)?;
        let aliases_list: Vec<(HashId, Vec<(HashId, f32)>)> = msgpack_loads(aliases_raw)?;

        if entries_list.len() != header.nr_entities || aliases_list.len() != header.nr_aliases {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "InMemoryLookupKB header counts ({}, {}) do not match payload lengths ({}, {})",
                    header.nr_entities,
                    header.nr_aliases,
                    entries_list.len(),
                    aliases_list.len()
                ),
            });
        }
        if entity_vectors.nrows() != header.nr_entities
            || entity_vectors.ncols() != header.entity_vector_length
        {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "InMemoryLookupKB entity_vectors shape {:?} does not match header ({}, {})",
                    entity_vectors.shape(),
                    header.nr_entities,
                    header.entity_vector_length
                ),
            });
        }

        let mut new_entities = BTreeMap::new();
        for (vector_row, (entity_hash, freq)) in entries_list.into_iter().enumerate() {
            if new_entities
                .insert(entity_hash, EntityRecord { freq, vector_row })
                .is_some()
            {
                return Err(SpacyError::Serialization {
                    format: "msgpack",
                    message: format!(
                        "InMemoryLookupKB payload contains duplicate entity hash {entity_hash}"
                    ),
                });
            }
        }

        let mut new_aliases = BTreeMap::new();
        for (alias_hash, cands) in aliases_list {
            let mut sum = 0.0_f64;
            let mut parsed_cands = Vec::with_capacity(cands.len());
            for (entity_hash, prior_prob) in cands {
                if !new_entities.contains_key(&entity_hash) {
                    return Err(SpacyError::domain(
                        "E134",
                        format!("Serialized alias references unknown entity hash {entity_hash}."),
                    ));
                }
                validate_single_prob(&alias_hash.to_string(), prior_prob)?;
                sum += f64::from(prior_prob);
                parsed_cands.push(AliasCandidate {
                    entity: entity_hash,
                    prior_prob,
                });
            }
            if sum > MAX_PRIOR_PROB_SUM {
                return Err(SpacyError::domain(
                    "E133",
                    format!("Serialized alias {alias_hash} prior probability sum {sum} exceeds 1."),
                ));
            }
            new_aliases.insert(alias_hash, parsed_cands);
        }

        self.entity_vector_length = header.entity_vector_length;
        self.entity_vectors = entity_vectors;
        self.entities = new_entities;
        self.aliases = new_aliases;
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        if path.exists() && !path.is_dir() {
            return Err(SpacyError::domain(
                "E928",
                format!(
                    "An InMemoryLookupKB can only be serialized to/from a directory, but the provided argument {} points to a file.",
                    path.display()
                ),
            ));
        }
        fs::create_dir_all(path)?;

        if !exclude.contains(&"contents") {
            let contents = self.to_bytes()?;
            fs::write(path.join("contents"), contents)?;
        }
        if !is_strings_excluded(exclude) {
            self.vocab.strings().to_disk(path.join("strings.json"))?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !path.exists() {
            return Err(SpacyError::domain(
                "E929",
                format!(
                    "Couldn't read InMemoryLookupKB from {}. The path does not seem to exist.",
                    path.display()
                ),
            ));
        }
        if !path.is_dir() {
            return Err(SpacyError::domain(
                "E928",
                format!(
                    "An InMemoryLookupKB can only be serialized to/from a directory, but the provided argument {} points to a file.",
                    path.display()
                ),
            ));
        }

        if !is_strings_excluded(exclude) {
            self.vocab.strings().from_disk(path.join("strings.json"))?;
        }
        if !exclude.contains(&"contents") {
            let bytes = fs::read(path.join("contents"))?;
            self.from_bytes(&bytes)?;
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

fn is_strings_excluded(exclude: &[&str]) -> bool {
    exclude.contains(&"strings") || exclude.contains(&"strings.json")
}

fn validate_single_prob(alias: &str, prob: f32) -> Result<()> {
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(SpacyError::domain(
            "E133",
            format!(
                "Invalid prior probability {prob} for alias '{alias}': must be finite and within [0.0, 1.0]."
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kb::{get_candidates, get_candidates_batch};
    use spacy_core::tokens::Doc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir_path(label: &str) -> std::path::PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "spacy_rules_kb_{label}_{}_{seq}",
            std::process::id()
        ))
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn kb_types_are_object_safe_and_send_sync() {
        assert_send_sync::<Candidate>();
        assert_send_sync::<InMemoryLookupKB>();
        assert_send_sync::<Arc<dyn KnowledgeBase>>();
    }

    #[test]
    fn kb_crud_probability_bounds_remove_cleanup_and_entity_vectors() {
        let vocab = Arc::new(Vocab::new());

        let mut kb = InMemoryLookupKB::new(Arc::clone(&vocab), 3).unwrap();
        assert!(kb.is_empty());
        assert_eq!(kb.entity_vector_length(), 3);
        assert_eq!(kb.entity_vectors_matrix().shape(), [0, 3]);

        // Wrong vector length triggers E141
        assert_eq!(
            kb.add_entity("Q1", 10.5, &[0.1, 0.2]).unwrap_err().code(),
            Some("E141")
        );

        // Add entities (including duplicate W018 ignore)
        kb.add_entity("Q53", 33.5, &[1.0, 2.0, 3.0]).unwrap();
        kb.add_entity("Q17", 2.0, &[4.0, 5.0, 6.0]).unwrap();
        kb.add_entity("Q53", 999.0, &[9.0, 9.0, 9.0]).unwrap(); // duplicate ignored -> freq & vec unchanged
        assert_eq!(kb.get_size_entities(), 2);
        assert_eq!(kb.entity_vectors_matrix().shape(), [2, 3]);
        assert!(kb.contains_entity("Q53"));
        assert_eq!(kb.get_vector("Q53").unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(kb.get_vector("Q17").unwrap(), vec![4.0, 5.0, 6.0]);
        // Unregistered entity returns zero vector of entity_vector_length
        assert_eq!(kb.get_vector("UNKNOWN").unwrap(), vec![0.0, 0.0, 0.0]);

        // Alias validation errors
        assert_eq!(
            kb.add_alias("", &["Q53"], &[1.0]).unwrap_err().code(),
            Some("E890")
        );
        assert_eq!(
            kb.add_alias("a", &["Q53", "Q17"], &[0.5])
                .unwrap_err()
                .code(),
            Some("E132")
        );
        assert_eq!(
            kb.add_alias("a", &["Q53"], &[-0.1]).unwrap_err().code(),
            Some("E133")
        );
        assert_eq!(
            kb.add_alias("a", &["Q53"], &[f32::NAN]).unwrap_err().code(),
            Some("E133")
        );
        assert_eq!(
            kb.add_alias("a", &["Q53", "Q17"], &[0.6, 0.5])
                .unwrap_err()
                .code(),
            Some("E133")
        );
        assert_eq!(
            kb.add_alias("a", &["MISSING"], &[0.5]).unwrap_err().code(),
            Some("E134")
        );

        // Rounding tolerance 1.0 + 1e-5 allowed; exceeding 1.00001 rejected
        kb.add_alias("bond", &["Q53", "Q17"], &[0.5, 0.5]).unwrap();
        assert_eq!(kb.get_size_aliases(), 1);
        // Duplicate alias emits W017 and keeps original candidates
        kb.add_alias("bond", &["Q17"], &[1.0]).unwrap();
        assert_eq!(kb.get_alias_candidates("bond").len(), 2);

        // append_alias checks E176, E134, E133, W024
        assert_eq!(
            kb.append_alias("unknown", "Q53", 0.1).unwrap_err().code(),
            Some("E176")
        );
        assert_eq!(
            kb.append_alias("bond", "unknown", 0.0).unwrap_err().code(),
            Some("E134")
        );
        assert_eq!(
            kb.append_alias("bond", "Q53", 0.1).unwrap_err().code(),
            Some("E133")
        );

        kb.add_entity("Q007", 7.25, &[7.0, 8.0, 9.0]).unwrap();
        kb.add_alias("spy", &["Q53"], &[0.4]).unwrap();
        kb.append_alias("spy", "Q007", 0.6).unwrap();
        // Duplicate entity-alias with 0.0 prob emits W024 and ignores
        kb.append_alias("spy", "Q007", 0.0).unwrap();
        assert_eq!(kb.get_alias_candidates("spy").len(), 2);
        assert!((kb.get_prior_prob("Q007", "spy") - 0.6).abs() < 1e-6);

        // Query via KnowledgeBase trait and free functions
        let doc = Doc::from_words(Arc::clone(&vocab), &["spy", "bond"], None).unwrap();
        let sp0 = doc.slice(0, 1).unwrap();
        let sp1 = doc.slice(1, 2).unwrap();
        let kb_dyn: &dyn KnowledgeBase = &kb;
        let cands = get_candidates(kb_dyn, sp0).unwrap();
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].entity_().unwrap().as_ref(), "Q53");
        assert!((cands[0].entity_freq() - 33.5).abs() < 1e-6);
        assert_eq!(cands[0].entity_vector().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(cands[1].entity_vector().unwrap(), vec![7.0, 8.0, 9.0]);
        assert_eq!(kb_dyn.get_vector("Q53").unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(
            kb_dyn.get_vectors(&["Q53", "MISSING"]).unwrap(),
            vec![vec![1.0, 2.0, 3.0], vec![0.0, 0.0, 0.0]]
        );
        let batch = get_candidates_batch(kb_dyn, &[sp0, sp1]).unwrap();
        assert_eq!(batch.len(), 2);

        // Candidate::new 5-arg backwards compatibility
        let legacy_cand = Candidate::new(Arc::clone(&vocab), 1, 1.0, 2, 0.5);
        assert!(legacy_cand.entity_vector().unwrap().is_empty());

        // remove_entity cleans alias references, compacts vectors deterministically, and preserves remaining entity vectors
        kb.add_alias("only_q17", &["Q17"], &[0.8]).unwrap();
        assert!(kb.contains_alias("only_q17"));
        kb.remove_entity("Q17").unwrap();
        assert!(!kb.contains_entity("Q17"));
        assert!(!kb.contains_alias("only_q17"));
        assert_eq!(kb.entity_vectors_matrix().shape(), [2, 3]);
        assert_eq!(kb.get_vector("Q53").unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(kb.get_vector("Q007").unwrap(), vec![7.0, 8.0, 9.0]);
        assert_eq!(kb.get_vector("Q17").unwrap(), vec![0.0, 0.0, 0.0]);
        assert_eq!(kb.get_alias_candidates("bond").len(), 1);
        assert_eq!(kb.remove_entity("Q17").unwrap_err().code(), Some("E134"));

        // remove_alias
        kb.remove_alias("bond").unwrap();
        assert!(!kb.contains_alias("bond"));
        assert_eq!(kb.remove_alias("bond").unwrap_err().code(), Some("E176"));

        // set_entities: E140 and E141 atomic validation, and clears existing aliases
        assert_eq!(
            kb.set_entities(&["A", "B"], &[1.0], &[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]])
                .unwrap_err()
                .code(),
            Some("E140")
        );
        assert_eq!(
            kb.set_entities(&["A"], &[1.0], &[&[1.0]])
                .unwrap_err()
                .code(),
            Some("E141")
        );
        // Atomic: previous state preserved after failed set_entities
        assert!(kb.contains_alias("spy"));
        kb.set_entities(
            &["E1", "E2"],
            &[1.5, 2.5],
            &[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]],
        )
        .unwrap();
        assert_eq!(kb.get_size_entities(), 2);
        assert_eq!(kb.get_size_aliases(), 0);
        assert_eq!(kb.get_vector("E1").unwrap(), vec![1.0, 0.0, 0.0]);
        assert_eq!(kb.get_vector("E2").unwrap(), vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn kb_serialization_bytes_disk_vectors_and_multithreaded_trait_queries() {
        let vocab = Arc::new(Vocab::new());
        let mut kb = InMemoryLookupKB::new(Arc::clone(&vocab), 2).unwrap();
        kb.add_entity("Q1", 12.5, &[0.25, -0.5]).unwrap();
        kb.add_entity("Q2", 4.0, &[1.5, 2.5]).unwrap();
        kb.add_alias("apple", &["Q1", "Q2"], &[0.7, 0.3]).unwrap();

        // to_bytes -> from_bytes replaces state atomically and deterministically
        let bytes = kb.to_bytes().unwrap();
        let bytes_again = kb.to_bytes().unwrap();
        assert_eq!(bytes, bytes_again);

        let mut restored = InMemoryLookupKB::new(Arc::clone(&vocab), 0).unwrap();
        restored.add_entity("OLD", 1.0, &[]).unwrap();
        restored.from_bytes(&bytes).unwrap();
        assert!(!restored.contains_entity("OLD"));
        assert_eq!(restored.entity_vector_length(), 2);
        assert_eq!(restored.get_size_entities(), 2);
        assert_eq!(restored.get_vector("Q1").unwrap(), vec![0.25, -0.5]);
        assert_eq!(restored.get_vector("Q2").unwrap(), vec![1.5, 2.5]);
        let cands = restored.get_alias_candidates("apple");
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].entity_vector().unwrap(), vec![0.25, -0.5]);

        // Corrupt bytes rejected
        assert!(restored.from_bytes(b"not-msgpack").is_err());

        // Mismatched entity_vectors shape vs header rejected explicitly
        let bad_header = KbHeader {
            nr_entities: 0,
            nr_aliases: 0,
            entity_vector_length: 8,
        };
        let wrong_mat = Floats2d::zeros(0, 4).unwrap();
        let empty_entries: Vec<(HashId, f32)> = Vec::new();
        let empty_aliases: Vec<(HashId, Vec<(HashId, f32)>)> = Vec::new();
        let mut bad_getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        bad_getters.insert("header", Box::new(|| msgpack_dumps(&bad_header)));
        bad_getters.insert("entity_vectors", Box::new(|| dumps_floats2d(&wrong_mat)));
        bad_getters.insert("entries", Box::new(|| msgpack_dumps(&empty_entries)));
        bad_getters.insert("aliases", Box::new(|| msgpack_dumps(&empty_aliases)));
        let bad_bytes = to_bytes_map(&bad_getters, &[]).unwrap();
        assert!(matches!(
            restored.from_bytes(&bad_bytes),
            Err(SpacyError::Serialization { .. })
        ));

        // Directory to_disk -> from_disk into fresh Vocab (restores strings.json and entity vectors)
        let dir = temp_dir_path("roundtrip");
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        kb.to_disk(&dir, &[]).unwrap();
        assert!(dir.join("contents").is_file());
        assert!(dir.join("strings.json").is_file());

        let fresh_vocab = Arc::new(Vocab::new());
        let mut disk_kb = InMemoryLookupKB::new(Arc::clone(&fresh_vocab), 0).unwrap();
        disk_kb.from_disk(&dir, &[]).unwrap();
        assert_eq!(disk_kb.entity_vector_length(), 2);
        assert_eq!(disk_kb.get_entity_strings().unwrap().len(), 2);
        assert_eq!(disk_kb.get_alias_strings().unwrap(), vec!["apple"]);
        assert_eq!(disk_kb.get_vector("Q1").unwrap(), vec![0.25, -0.5]);
        assert_eq!(disk_kb.get_vector("Q2").unwrap(), vec![1.5, 2.5]);

        // E928 when path is a regular file; E929 when path does not exist
        let file_path = dir.join("contents");
        assert_eq!(
            kb.to_disk(&file_path, &[]).unwrap_err().code(),
            Some("E928")
        );
        assert_eq!(
            disk_kb.from_disk(&file_path, &[]).unwrap_err().code(),
            Some("E928")
        );
        let missing = temp_dir_path("does_not_exist");
        assert_eq!(
            disk_kb.from_disk(&missing, &[]).unwrap_err().code(),
            Some("E929")
        );
        let _ = fs::remove_dir_all(&dir);

        // Multithreaded Arc<dyn KnowledgeBase> shared queries
        let shared_kb: Arc<dyn KnowledgeBase> = Arc::new(disk_kb);
        let doc = Arc::new(Doc::from_words(Arc::clone(&fresh_vocab), &["apple"], None).unwrap());
        let mut handles = Vec::new();
        for _ in 0..4 {
            let k = Arc::clone(&shared_kb);
            let d = Arc::clone(&doc);
            handles.push(thread::spawn(move || {
                let sp = d.slice(0, 1).unwrap();
                let c = k.get_candidates(sp).unwrap();
                (c.len(), k.get_vector("Q1").unwrap())
            }));
        }
        for h in handles {
            let (len, v) = h.join().unwrap();
            assert_eq!(len, 2);
            assert_eq!(v, vec![0.25, -0.5]);
        }
    }
}
