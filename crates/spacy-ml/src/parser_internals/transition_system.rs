//! Object-safe [`TransitionSystem`] trait and upstream-compatible `moves`
//! MessagePack/JSON serialization helpers (`DQ-143`, `F-1`).

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use spacy_core::strings::StringStore;
use spacy_core::tokens::doc::Doc;
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads, msgpack_dumps, msgpack_loads};

use crate::parser_internals::stateclass::StateClass;

// DD:DQ-143 — Define object-safe Send+Sync TransitionSystem trait and upstream moves serialization format.

/// Single registered transition action mapping class index -> `(move_id, label)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transition {
    /// Dense output class index `0..n_moves`.
    pub clas: usize,
    /// System-specific move kind identifier (e.g. `SHIFT`, `LEFT`, `BEGIN`, `OUT`).
    pub move_id: u8,
    /// Interned label hash ID (`0` for unlabeled moves).
    pub label: HashId,
}

/// Object-safe, thread-safe transition system interface shared by `DependencyParser`
/// (`ArcEager`) and `EntityRecognizer` (`BiluoPushDown`) (`DQ-143`).
///
/// Training oracle methods (`init_gold_batch`, `preprocess_gold`, `get_cost`) depend
/// on Layer 7 `Example` and are intentionally excluded until the `training` arc.
pub trait TransitionSystem: Send + Sync + fmt::Debug {
    /// Short identifier of the transition system (`"arc_eager"` or `"ner"`).
    fn name(&self) -> &'static str;

    /// Number of registered transition actions (`n_moves`).
    fn n_moves(&self) -> usize;

    /// Number of context token feature slots expected by this system (`8`/`13` or `3`/`6`).
    fn n_features(&self) -> usize;

    /// Ordered human-readable transition names (`0..n_moves`), hiding internal `"U-"` on NER.
    fn move_names(&self) -> Vec<String>;

    /// Sorted unique semantic labels registered in this transition system.
    fn labels(&self) -> Vec<String>;

    /// Action type IDs iterated when adding a semantic label.
    fn action_types(&self) -> &'static [u8];

    /// Register a `(action, label)` transition idempotently, returning `true` if newly added.
    fn add_action(&mut self, action: u8, label: &str) -> Result<bool>;

    /// Construct a fresh [`StateClass`] for `doc` at batch token `offset`.
    fn init_state(&self, doc: &Doc, offset: usize) -> StateClass;

    /// Populate `out[0..n_moves]` with validity flags for `state`.
    fn set_valid(&self, state: &StateClass, out: &mut [bool]) -> Result<()>;

    /// Apply transition `action_idx` to `state`, rejecting invalid transitions with `E170`.
    fn transition(&self, state: &mut StateClass, action_idx: usize) -> Result<()>;

    /// Extract `n_feats` context token indices for `state` into `out`.
    fn extract_features(&self, state: &StateClass, n_feats: usize, out: &mut [i32]) -> Result<()> {
        state.set_context_tokens(n_feats, out)
    }

    /// Finalize state after transition decoding finishes.
    fn finalize_state(&self, _state: &mut StateClass) {}

    /// Write decoded annotations from terminal `state` onto `doc`.
    fn set_annotations(&self, state: &StateClass, doc: &mut Doc) -> Result<()>;

    /// Serialize `moves` state to upstream-compatible MessagePack bytes.
    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>>;

    /// Restore `moves` state from upstream-compatible MessagePack bytes.
    #[allow(clippy::wrong_self_convention)]
    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()>;
}

/// Optional configuration stored inside a `TransitionSystem`'s `moves` payload (`{"neg_key": ...}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovesCfg {
    /// Span group key holding known-incorrect entity spans (`incorrect_spans_key`).
    #[serde(default)]
    pub neg_key: Option<String>,
}

/// Helper accepting either MessagePack `bin` bytes or UTF-8 `str` strings when reading upstream `moves`.
#[derive(Debug, Clone)]
struct FlexBytes(Vec<u8>);

impl Serialize for FlexBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for FlexBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct FlexVisitor;
        impl<'de> Visitor<'de> for FlexVisitor {
            type Value = FlexBytes;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("MessagePack bytes or UTF-8 string")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
                Ok(FlexBytes(v.to_vec()))
            }

            fn visit_byte_buf<E: de::Error>(
                self,
                v: Vec<u8>,
            ) -> std::result::Result<Self::Value, E> {
                Ok(FlexBytes(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(FlexBytes(v.as_bytes().to_vec()))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(FlexBytes(out))
            }
        }
        deserializer.deserialize_any(FlexVisitor)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct MovesWire {
    #[serde(default)]
    moves: Option<FlexBytes>,
    #[serde(default)]
    strings: Option<FlexBytes>,
    #[serde(default)]
    cfg: Option<MovesCfg>,
}

/// Compute the exact deterministic action registration order matching upstream
/// `TransitionSystem.initialize_actions` (`transition_system.pyx:165-191`).
///
/// - Actions are iterated in ascending integer ID order.
/// - Within each action, entries are sorted by `(freq desc, label_str desc)`.
/// - Entries with `freq >= 0` are emitted first during the action pass.
/// - Entries with `freq < 0` (added post-hoc via `add_action`) are emitted afterward
///   sorted by `(freq desc, label_str desc)`, expanding each label's queued actions in order.
#[must_use]
pub fn ordered_actions_from_label_freqs(
    labels_by_action: &BTreeMap<u8, BTreeMap<String, i64>>,
) -> Vec<(u8, String, i64)> {
    let mut out: Vec<(u8, String, i64)> = Vec::new();
    let mut added_labels: Vec<(i64, String)> = Vec::new();
    let mut added_actions: BTreeMap<String, Vec<u8>> = BTreeMap::new();

    for (&action, label_freqs) in labels_by_action {
        let mut sorted_labels: Vec<(i64, String)> = label_freqs
            .iter()
            .map(|(label, &freq)| (freq, label.clone()))
            .collect();
        sorted_labels.sort();
        sorted_labels.reverse();
        for (freq, label_str) in sorted_labels {
            if freq < 0 {
                added_labels.push((freq, label_str.clone()));
                added_actions.entry(label_str).or_default().push(action);
            } else {
                out.push((action, label_str, freq));
            }
        }
    }

    added_labels.sort();
    added_labels.reverse();
    for (freq, label_str) in added_labels {
        if let Some(actions) = added_actions.get(&label_str) {
            for &action in actions {
                out.push((action, label_str.clone(), freq));
            }
        }
    }

    out
}

/// Record a newly added `(action, label)` into `labels_by_action` using upstream's negative-frequency
/// convention so re-serializing preserves exact insertion order (`transition_system.pyx:211-218`).
pub fn record_added_action_freq(
    labels_by_action: &mut BTreeMap<u8, BTreeMap<String, i64>>,
    action: u8,
    label_name: &str,
) {
    let entry = labels_by_action.entry(action).or_default();
    let min_existing = entry.values().copied().min();
    let new_freq = match min_existing {
        Some(m) => m.min(0) - 1,
        None => -2,
    };
    entry.insert(label_name.to_string(), new_freq);
}

/// Serialize `labels_by_action`, optional `strings`, and `cfg` into upstream `moves` MessagePack bytes.
pub fn serialize_moves_bundle(
    labels_by_action: &BTreeMap<u8, BTreeMap<String, i64>>,
    strings: &StringStore,
    cfg: &MovesCfg,
    exclude: &[&str],
) -> Result<Vec<u8>> {
    let moves_field = if exclude.contains(&"moves") {
        None
    } else {
        let str_keyed: BTreeMap<String, &BTreeMap<String, i64>> = labels_by_action
            .iter()
            .map(|(&act, map)| (act.to_string(), map))
            .collect();
        let json = json_dumps(&str_keyed)?;
        Some(FlexBytes(json.into_bytes()))
    };

    let strings_field = if exclude.contains(&"strings") {
        None
    } else {
        Some(FlexBytes(strings.to_bytes()?))
    };

    let cfg_field = if exclude.contains(&"cfg") {
        None
    } else {
        Some(cfg.clone())
    };

    let wire = MovesWire {
        moves: moves_field,
        strings: strings_field,
        cfg: cfg_field,
    };
    msgpack_dumps(&wire)
}

/// Deterministic action-frequency table mapping `action_id -> (label_string -> freq)`.
pub type LabelsByAction = BTreeMap<u8, BTreeMap<String, i64>>;

/// Deserialize upstream `moves` MessagePack bytes into `(labels_by_action, optional_cfg)`
/// while optionally restoring `strings`. Tolerates missing `"cfg"` for legacy models.
pub fn deserialize_moves_bundle(
    bytes: &[u8],
    strings: &StringStore,
    exclude: &[&str],
) -> Result<(LabelsByAction, Option<MovesCfg>)> {
    let wire: MovesWire = msgpack_loads(bytes)?;

    let mut labels_by_action: BTreeMap<u8, BTreeMap<String, i64>> = BTreeMap::new();
    if !exclude.contains(&"moves") {
        let moves_raw = wire.moves.ok_or_else(|| SpacyError::Serialization {
            format: "msgpack",
            message: String::from("moves payload missing required key 'moves'"),
        })?;
        let text = std::str::from_utf8(&moves_raw.0).map_err(|err| SpacyError::Serialization {
            format: "json",
            message: format!("moves JSON payload is not valid UTF-8: {err}"),
        })?;
        let raw_map: BTreeMap<String, BTreeMap<String, i64>> = json_loads(text)?;
        for (act_str, freqs) in raw_map {
            let act_id: u8 = act_str.parse().map_err(|_| SpacyError::Serialization {
                format: "json",
                message: format!("invalid action ID '{act_str}' in moves payload"),
            })?;
            labels_by_action.insert(act_id, freqs);
        }
    }

    if !exclude.contains(&"strings")
        && let Some(strings_raw) = wire.strings
    {
        strings.from_bytes(&strings_raw.0)?;
    }

    let cfg = if exclude.contains(&"cfg") {
        None
    } else {
        wire.cfg
    };

    Ok((labels_by_action, cfg))
}
