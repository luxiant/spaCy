//! Pure safe Rust [`EditTree`] / [`EditTrees`] string-rewrite engine and
//! `spacy.Tagger.v2`-backed `EditTreeLemmatizer` model builder (`DQ-131`, `DQ-138`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::strings::StringStore;
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::models::tagger::build_tagger_model;
use crate::thinc::model::Model;

// DD:DQ-131 — Provide EditTreeLemmatizer neural model builder backed by spacy.Tagger.v2.
// DD:DQ-138 — Implement pure safe Rust EditNode/EditTree/EditTrees with LCS DP, deterministic dedup, and MessagePack serialization.

/// Sentinel tree ID denoting an absent prefix or suffix child (`u32::MAX`, matching upstream `NULL_TREE_ID`).
pub const NULL_TREE_ID: u32 = u32::MAX;

/// A single node inside an [`EditTrees`] table (`DQ-138`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EditNode {
    /// Longest-common-substring match node splitting prefix and suffix edits.
    Match {
        /// Number of leading Unicode scalar values handled by `prefix_tree`.
        prefix_len: u32,
        /// Number of trailing Unicode scalar values handled by `suffix_tree`.
        suffix_len: u32,
        /// Tree ID rewriting the prefix (`NULL_TREE_ID` if none).
        prefix_tree: u32,
        /// Tree ID rewriting the suffix (`NULL_TREE_ID` if none).
        suffix_tree: u32,
    },
    /// Leaf substitution node replacing exact string `orig` with `subst`.
    Subst {
        /// Interned hash ID of the expected source substring.
        orig: HashId,
        /// Interned hash ID of the replacement substring.
        subst: HashId,
    },
}

/// Alias preserving plan terminology (`EditTree` / `EditNode`).
pub type EditTree = EditNode;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum EditNodeWire {
    Match {
        prefix_len: u32,
        suffix_len: u32,
        prefix_tree: u32,
        suffix_tree: u32,
    },
    Subst {
        orig: HashId,
        subst: HashId,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EditTreesWire {
    trees: Vec<EditNodeWire>,
}

#[derive(Debug, Default, Clone, Copy)]
struct LcsSpan {
    source_begin: usize,
    source_end: usize,
    target_begin: usize,
    target_end: usize,
}

impl LcsSpan {
    const fn is_empty(&self) -> bool {
        self.source_begin == self.source_end
    }
}

/// Find the longest common contiguous substring (LCS) between two Unicode char slices,
/// matching upstream `edit_trees.pyx::find_lcs` tie-breaking (`strict >`).
fn find_lcs(source: &[char], target: &[char]) -> LcsSpan {
    let target_len = target.len();
    let mut prev_aligns = vec![0usize; target_len];
    let mut cur_aligns = vec![0usize; target_len];
    let mut longest_align = 0usize;
    let mut lcs = LcsSpan::default();

    for (source_idx, &source_cp) in source.iter().enumerate() {
        for (target_idx, &target_cp) in target.iter().enumerate() {
            if source_cp == target_cp {
                let cur = if source_idx == 0 || target_idx == 0 {
                    1
                } else {
                    prev_aligns[target_idx - 1] + 1
                };
                cur_aligns[target_idx] = cur;
                if cur > longest_align {
                    longest_align = cur;
                    lcs.source_begin = source_idx + 1 - longest_align;
                    lcs.source_end = source_idx + 1;
                    lcs.target_begin = target_idx + 1 - longest_align;
                    lcs.target_end = target_idx + 1;
                }
            } else {
                cur_aligns[target_idx] = 0;
            }
        }
        std::mem::swap(&mut prev_aligns, &mut cur_aligns);
    }
    lcs
}

/// Container constructing, deduplicating, applying, and serializing edit trees (`DQ-138`).
#[derive(Debug, Clone)]
pub struct EditTrees {
    strings: Arc<StringStore>,
    trees: Vec<EditNode>,
    index: BTreeMap<EditNode, u32>,
}

impl EditTrees {
    /// Create an empty [`EditTrees`] container backed by `strings`.
    #[must_use]
    pub fn new(strings: Arc<StringStore>) -> Self {
        Self {
            strings,
            trees: Vec::new(),
            index: BTreeMap::new(),
        }
    }

    /// Return the number of stored edit tree nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trees.len()
    }

    /// Return `true` if no edit tree nodes are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// Borrow all stored [`EditNode`] entries indexed by tree ID.
    #[must_use]
    pub fn nodes(&self) -> &[EditNode] {
        &self.trees
    }

    /// Construct and intern the edit tree rewriting `form` into `lemma`, returning its `u32` ID.
    pub fn add(&mut self, form: &str, lemma: &str) -> Result<u32> {
        if form.is_empty() && lemma.is_empty() {
            return Ok(self.intern_node(EditNode::Match {
                prefix_len: 0,
                suffix_len: 0,
                prefix_tree: NULL_TREE_ID,
                suffix_tree: NULL_TREE_ID,
            }));
        }
        let form_chars: Vec<char> = form.chars().collect();
        let lemma_chars: Vec<char> = lemma.chars().collect();
        self.add_chars(&form_chars, &lemma_chars)
    }

    fn add_chars(&mut self, form: &[char], lemma: &[char]) -> Result<u32> {
        let lcs = find_lcs(form, lemma);
        if lcs.is_empty() {
            let form_s: String = form.iter().collect();
            let lemma_s: String = lemma.iter().collect();
            let orig = self.strings.add(&form_s)?;
            let subst = self.strings.add(&lemma_s)?;
            return Ok(self.intern_node(EditNode::Subst { orig, subst }));
        }

        let prefix_tree = if lcs.source_begin != 0 || lcs.target_begin != 0 {
            self.add_chars(&form[..lcs.source_begin], &lemma[..lcs.target_begin])?
        } else {
            NULL_TREE_ID
        };

        let suffix_tree = if lcs.source_end != form.len() || lcs.target_end != lemma.len() {
            self.add_chars(&form[lcs.source_end..], &lemma[lcs.target_end..])?
        } else {
            NULL_TREE_ID
        };

        let node = EditNode::Match {
            prefix_len: lcs.source_begin as u32,
            suffix_len: (form.len() - lcs.source_end) as u32,
            prefix_tree,
            suffix_tree,
        };
        Ok(self.intern_node(node))
    }

    fn intern_node(&mut self, node: EditNode) -> u32 {
        if let Some(&id) = self.index.get(&node) {
            return id;
        }
        let id = self.trees.len() as u32;
        self.trees.push(node);
        self.index.insert(node, id);
        id
    }

    /// Look up the existing edit tree ID rewriting `form` into `lemma` without mutating
    /// `self` or `StringStore`, returning `Ok(None)` if not registered (`DQ-190`).
    pub fn lookup(&self, form: &str, lemma: &str) -> Result<Option<u32>> {
        // DD:DQ-190 — Provide read-only EditTrees::lookup for &self EditTreeLemmatizer::get_loss.
        if form.is_empty() && lemma.is_empty() {
            let node = EditNode::Match {
                prefix_len: 0,
                suffix_len: 0,
                prefix_tree: NULL_TREE_ID,
                suffix_tree: NULL_TREE_ID,
            };
            return Ok(self.index.get(&node).copied());
        }
        let form_chars: Vec<char> = form.chars().collect();
        let lemma_chars: Vec<char> = lemma.chars().collect();
        Ok(self.lookup_chars(&form_chars, &lemma_chars))
    }

    fn lookup_chars(&self, form: &[char], lemma: &[char]) -> Option<u32> {
        let lcs = find_lcs(form, lemma);
        if lcs.is_empty() {
            let form_s: String = form.iter().collect();
            let lemma_s: String = lemma.iter().collect();
            let orig = self.strings.as_int(&form_s);
            let subst = self.strings.as_int(&lemma_s);
            return self.index.get(&EditNode::Subst { orig, subst }).copied();
        }
        let prefix_tree = if lcs.source_begin != 0 || lcs.target_begin != 0 {
            self.lookup_chars(&form[..lcs.source_begin], &lemma[..lcs.target_begin])?
        } else {
            NULL_TREE_ID
        };
        let suffix_tree = if lcs.source_end != form.len() || lcs.target_end != lemma.len() {
            self.lookup_chars(&form[lcs.source_end..], &lemma[lcs.target_end..])?
        } else {
            NULL_TREE_ID
        };
        let node = EditNode::Match {
            prefix_len: lcs.source_begin as u32,
            suffix_len: (form.len() - lcs.source_end) as u32,
            prefix_tree,
            suffix_tree,
        };
        self.index.get(&node).copied()
    }

    /// Apply edit tree `tree_id` to `form`.
    ///
    /// Returns:
    /// - `Ok(Some(lemma))` when the edit tree applies cleanly.
    /// - `Ok(None)` when the edit tree is structurally inapplicable to `form` (`E1029` internally).
    /// - `Err(SpacyError::Domain("E1030", ...))` when `tree_id` is out of range.
    pub fn apply(&self, tree_id: u32, form: &str) -> Result<Option<String>> {
        if (tree_id as usize) >= self.trees.len() {
            return Err(SpacyError::domain(
                "E1030",
                format!(
                    "Edit tree ID {tree_id} is out of bounds for container of length {}.",
                    self.trees.len()
                ),
            ));
        }
        let chars: Vec<char> = form.chars().collect();
        let mut out = String::new();
        match self.apply_chars(tree_id, &chars, &mut out) {
            Ok(()) => Ok(Some(out)),
            Err(err) if err.code() == Some("E1029") => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn apply_chars(&self, tree_id: u32, form: &[char], out: &mut String) -> Result<()> {
        let Some(&node) = self.trees.get(tree_id as usize) else {
            return Err(SpacyError::domain(
                "E1030",
                format!("Edit tree ID {tree_id} is out of bounds."),
            ));
        };
        match node {
            EditNode::Match {
                prefix_len,
                suffix_len,
                prefix_tree,
                suffix_tree,
            } => {
                let p = prefix_len as usize;
                let s = suffix_len as usize;
                if p.saturating_add(s) > form.len() {
                    return Err(SpacyError::domain(
                        "E1029",
                        format!(
                            "Edit tree {tree_id} requires at least {} chars, got {}.",
                            p + s,
                            form.len()
                        ),
                    ));
                }
                let suffix_start = form.len() - s;
                if prefix_tree != NULL_TREE_ID {
                    self.apply_chars(prefix_tree, &form[..p], out)?;
                }
                for &ch in &form[p..suffix_start] {
                    out.push(ch);
                }
                if suffix_tree != NULL_TREE_ID {
                    self.apply_chars(suffix_tree, &form[suffix_start..], out)?;
                }
                Ok(())
            }
            EditNode::Subst { orig, subst } => {
                let expected = self.strings.get(orig)?;
                let actual: String = form.iter().collect();
                if actual == expected.as_ref() {
                    let replacement = self.strings.get(subst)?;
                    out.push_str(replacement.as_ref());
                    Ok(())
                } else {
                    Err(SpacyError::domain(
                        "E1029",
                        format!(
                            "Edit tree substitution mismatch: expected '{}', got '{actual}'.",
                            expected.as_ref()
                        ),
                    ))
                }
            }
        }
    }

    /// Format tree `tree_id` as an S-expression matching upstream `EditTrees.tree_to_str`.
    pub fn tree_to_str(&self, tree_id: u32) -> Result<String> {
        let Some(&node) = self.trees.get(tree_id as usize) else {
            return Err(SpacyError::domain(
                "E1030",
                format!("Edit tree ID {tree_id} is out of bounds."),
            ));
        };
        match node {
            EditNode::Subst { orig, subst } => {
                let o = self.strings.get(orig)?;
                let s = self.strings.get(subst)?;
                Ok(format!("(s '{}' '{}')", o.as_ref(), s.as_ref()))
            }
            EditNode::Match {
                prefix_len,
                suffix_len,
                prefix_tree,
                suffix_tree,
            } => {
                let pt = if prefix_tree == NULL_TREE_ID {
                    String::from("()")
                } else {
                    self.tree_to_str(prefix_tree)?
                };
                let st = if suffix_tree == NULL_TREE_ID {
                    String::from("()")
                } else {
                    self.tree_to_str(suffix_tree)?
                };
                Ok(format!("(m {prefix_len} {suffix_len} {pt} {st})"))
            }
        }
    }

    /// Serialize `EditTrees` into MessagePack `{"trees": [...]}` bytes compatible with Python spaCy.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let trees = self
            .trees
            .iter()
            .map(|&n| match n {
                EditNode::Match {
                    prefix_len,
                    suffix_len,
                    prefix_tree,
                    suffix_tree,
                } => EditNodeWire::Match {
                    prefix_len,
                    suffix_len,
                    prefix_tree,
                    suffix_tree,
                },
                EditNode::Subst { orig, subst } => EditNodeWire::Subst { orig, subst },
            })
            .collect();
        msgpack_dumps(&EditTreesWire { trees })
    }

    /// Deserialize MessagePack `{"trees": [...]}` bytes atomically, returning `E1026` on malformed schema.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let wire: EditTreesWire = msgpack_loads(bytes).map_err(|err| {
            SpacyError::domain(
                "E1026",
                format!("Invalid serialized EditTrees payload: {err}"),
            )
        })?;
        let mut new_trees = Vec::with_capacity(wire.trees.len());
        let mut new_index = BTreeMap::new();
        for (i, item) in wire.trees.into_iter().enumerate() {
            let node = match item {
                EditNodeWire::Match {
                    prefix_len,
                    suffix_len,
                    prefix_tree,
                    suffix_tree,
                } => EditNode::Match {
                    prefix_len,
                    suffix_len,
                    prefix_tree,
                    suffix_tree,
                },
                EditNodeWire::Subst { orig, subst } => EditNode::Subst { orig, subst },
            };
            new_trees.push(node);
            new_index.insert(node, i as u32);
        }
        // Validate child tree references.
        let total = new_trees.len();
        for (idx, node) in new_trees.iter().enumerate() {
            if let EditNode::Match {
                prefix_tree,
                suffix_tree,
                ..
            } = *node
            {
                if prefix_tree != NULL_TREE_ID && (prefix_tree as usize) >= total {
                    return Err(SpacyError::domain(
                        "E1026",
                        format!(
                            "EditTree node {idx} references out-of-range prefix_tree {prefix_tree} (len={total})."
                        ),
                    ));
                }
                if suffix_tree != NULL_TREE_ID && (suffix_tree as usize) >= total {
                    return Err(SpacyError::domain(
                        "E1026",
                        format!(
                            "EditTree node {idx} references out-of-range suffix_tree {suffix_tree} (len={total})."
                        ),
                    ));
                }
            }
        }
        self.trees = new_trees;
        self.index = new_index;
        Ok(())
    }

    /// Write serialized `EditTrees` bytes to `path`.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        fs::write(path, bytes)?;
        Ok(())
    }

    /// Load serialized `EditTrees` from `path`.
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = fs::read(path)?;
        self.from_bytes(&bytes)
    }
}

/// Construct the neural model backing `EditTreeLemmatizer` (`spacy.Tagger.v2` topology) (`DQ-131`, `DQ-138`).
pub fn build_edit_tree_lemmatizer_model(
    tok2vec: Model,
    n_o: Option<usize>,
    normalize: bool,
) -> Result<Model> {
    build_tagger_model(tok2vec, n_o, normalize)
}
