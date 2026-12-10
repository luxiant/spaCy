//! Wire-compatible Thinc `Model` MessagePack serialization (`to_bytes`, `from_bytes`,
//! `to_disk`, `from_disk`) built over `spacy_tensor::msgpack_numpy` (`DQ-128`, `F-1`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::util::ensure_path;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};
use spacy_tensor::{MsgpackNdArray, NdArray};

use crate::thinc::model::Model;

// DD:DQ-128 — Implement Thinc Model.to_bytes/from_bytes/to_disk/from_disk wire compatibility with strict mismatch rejection.
// DD:F-1 — Match Python Thinc 4-key BFS MessagePack schema (nodes, attrs, params, shims).

/// Wrapper encoding/decoding MessagePack `bin` byte strings cleanly via `serde`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BinBytes(Vec<u8>);

impl Serialize for BinBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for BinBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct BinBytesVisitor;
        impl<'de> Visitor<'de> for BinBytesVisitor {
            type Value = BinBytes;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("MessagePack binary bytes")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
                Ok(BinBytes(v.to_vec()))
            }

            fn visit_byte_buf<E: de::Error>(
                self,
                v: Vec<u8>,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BinBytes(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(BinBytes(v.as_bytes().to_vec()))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(BinBytes(out))
            }
        }
        deserializer.deserialize_any(BinBytesVisitor)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct NodeInfoWire {
    index: usize,
    name: String,
    dims: BTreeMap<String, Option<usize>>,
    refs: BTreeMap<String, Option<usize>>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelWire {
    nodes: Vec<NodeInfoWire>,
    attrs: Vec<BTreeMap<String, BinBytes>>,
    params: Vec<BTreeMap<String, Option<MsgpackNdArray>>>,
    shims: Vec<Vec<BinBytes>>,
}

impl Model {
    /// Serialize this model tree into Python Thinc-compatible MessagePack bytes (`DQ-128`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let bfs = self.walk_bfs_paths();
        let path_to_index: BTreeMap<Vec<usize>, usize> = bfs
            .iter()
            .enumerate()
            .map(|(i, (path, _))| (path.clone(), i))
            .collect();

        let mut nodes = Vec::with_capacity(bfs.len());
        let mut attrs_list = Vec::with_capacity(bfs.len());
        let mut params_list = Vec::with_capacity(bfs.len());
        let mut shims_list = Vec::with_capacity(bfs.len());

        for (i, (node_path, node)) in bfs.iter().enumerate() {
            let mut refs_wire: BTreeMap<String, Option<usize>> = BTreeMap::new();
            for (ref_name, rel_opt) in &node.refs {
                match rel_opt {
                    None => {
                        refs_wire.insert(ref_name.clone(), None);
                    }
                    Some(rel_path) => {
                        let mut abs_path = node_path.clone();
                        abs_path.extend_from_slice(rel_path);
                        let target_idx =
                            path_to_index.get(&abs_path).copied().ok_or_else(|| {
                                SpacyError::Tensor(format!(
                                    "cannot serialize out-of-tree ref '{ref_name}' on model '{}'",
                                    node.name
                                ))
                            })?;
                        refs_wire.insert(ref_name.clone(), Some(target_idx));
                    }
                }
            }

            nodes.push(NodeInfoWire {
                index: i,
                name: node.name.clone(),
                dims: node.dims.clone(),
                refs: refs_wire,
            });

            let mut node_attrs = BTreeMap::new();
            for (attr_name, attr_val) in &node.attrs {
                let encoded = msgpack_dumps(attr_val)?;
                node_attrs.insert(attr_name.clone(), BinBytes(encoded));
            }
            attrs_list.push(node_attrs);

            let mut node_params: BTreeMap<String, Option<MsgpackNdArray>> = BTreeMap::new();
            for (param_name, param_opt) in &node.params {
                node_params.insert(param_name.clone(), param_opt.clone().map(MsgpackNdArray));
            }
            params_list.push(node_params);
            shims_list.push(Vec::new());
        }

        let wire = ModelWire {
            nodes,
            attrs: attrs_list,
            params: params_list,
            shims: shims_list,
        };
        msgpack_dumps(&wire)
    }

    /// Deserialize Python Thinc-compatible MessagePack bytes into this model tree in place (`DQ-128`).
    ///
    /// Strictly validates node count, registered dimensions, reference indices, parameter names,
    /// and existing parameter shapes, returning `E149` or [`SpacyError::Tensor`] on any mismatch.
    // Preserves spaCy/Thinc in-place deserialization convention (F-1, DQ-128).
    #[allow(clippy::wrong_self_convention)]
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let wire: ModelWire = msgpack_loads(bytes).map_err(|err| {
            SpacyError::domain("E149", format!("Error deserializing model: {err}"))
        })?;

        let bfs_paths = self.bfs_paths();
        let n = bfs_paths.len();
        if wire.nodes.len() != n
            || wire.attrs.len() != n
            || wire.params.len() != n
            || wire.shims.len() != n
        {
            return Err(SpacyError::domain(
                "E149",
                format!(
                    "Error deserializing model: mismatched structure (expected {n} nodes, got nodes={}, attrs={}, params={}, shims={}).",
                    wire.nodes.len(),
                    wire.attrs.len(),
                    wire.params.len(),
                    wire.shims.len()
                ),
            ));
        }

        // Pre-validate every node before mutating self so failures remain atomic.
        for (i, path) in bfs_paths.iter().enumerate() {
            let Some(node) = self.node_at_path(path) else {
                return Err(SpacyError::Internal(format!(
                    "missing model node at BFS path {path:?}"
                )));
            };
            if !wire.shims[i].is_empty() {
                return Err(SpacyError::domain(
                    "E149",
                    format!(
                        "Error deserializing model: node '{}' has {} unsupported external shims.",
                        node.name,
                        wire.shims[i].len()
                    ),
                ));
            }
            for (dim_name, dim_val) in &wire.nodes[i].dims {
                match node.has_dim(dim_name) {
                    Some(false) => {
                        return Err(SpacyError::domain(
                            "E149",
                            format!(
                                "Error deserializing model: unknown dimension '{dim_name}' for node '{}'.",
                                node.name
                            ),
                        ));
                    }
                    Some(true) => {
                        if let Some(new_val) = dim_val
                            && let Ok(existing) = node.get_dim(dim_name)
                            && existing != *new_val
                            && node.params.values().any(Option::is_some)
                        {
                            return Err(SpacyError::domain(
                                "E149",
                                format!(
                                    "Error deserializing model: dimension '{dim_name}' mismatch on node '{}' (expected {existing}, got {new_val}).",
                                    node.name
                                ),
                            ));
                        }
                    }
                    None => {}
                }
            }
            for (ref_name, ref_idx_opt) in &wire.nodes[i].refs {
                if let Some(ref_idx) = ref_idx_opt {
                    let Some(target_path) = bfs_paths.get(*ref_idx) else {
                        return Err(SpacyError::domain(
                            "E149",
                            format!(
                                "Error deserializing model: reference '{ref_name}' index {ref_idx} out of range (len={n})."
                            ),
                        ));
                    };
                    if !target_path.starts_with(path) {
                        return Err(SpacyError::domain(
                            "E149",
                            format!(
                                "Error deserializing model: reference '{ref_name}' points outside subtree of node '{}'.",
                                node.name
                            ),
                        ));
                    }
                }
            }
            for (param_name, param_opt) in &wire.params[i] {
                if !node.knows_param(param_name) {
                    return Err(SpacyError::domain(
                        "E149",
                        format!(
                            "Error deserializing model: unexpected parameter '{param_name}' for node '{}'.",
                            node.name
                        ),
                    ));
                }
                if let Some(MsgpackNdArray(arr)) = param_opt
                    && let Ok(existing) = node.get_param(param_name)
                    && existing.shape() != arr.shape()
                {
                    return Err(SpacyError::domain(
                        "E149",
                        format!(
                            "Error deserializing model: parameter '{param_name}' shape mismatch on node '{}' (expected {:?}, got {:?}).",
                            node.name,
                            existing.shape(),
                            arr.shape()
                        ),
                    ));
                }
            }
        }

        // Decode all attrs up front so invalid attr payloads cannot partially mutate the model.
        let mut decoded_attrs: Vec<BTreeMap<String, ExtValue>> = Vec::with_capacity(n);
        for attr_map in &wire.attrs {
            let mut decoded = BTreeMap::new();
            for (k, raw) in attr_map {
                let val: ExtValue = msgpack_loads(&raw.0).map_err(|err| {
                    SpacyError::domain(
                        "E149",
                        format!("Error deserializing model attribute '{k}': {err}"),
                    )
                })?;
                decoded.insert(k.clone(), val);
            }
            decoded_attrs.push(decoded);
        }

        // Apply validated state to each BFS node.
        for (i, path) in bfs_paths.iter().enumerate() {
            let info = &wire.nodes[i];
            let Some(node) = self.node_at_path_mut(path) else {
                return Err(SpacyError::Internal(format!(
                    "missing mutable model node at BFS path {path:?}"
                )));
            };
            node.name = info.name.clone();
            for (dim_name, dim_val) in &info.dims {
                if let Some(v) = dim_val {
                    node.dims.insert(dim_name.clone(), Some(*v));
                }
            }
            for (ref_name, ref_idx_opt) in &info.refs {
                match ref_idx_opt {
                    None => {
                        node.refs.insert(ref_name.clone(), None);
                    }
                    Some(ref_idx) => {
                        let rel = bfs_paths[*ref_idx][path.len()..].to_vec();
                        node.refs.insert(ref_name.clone(), Some(rel));
                    }
                }
            }
            for (k, v) in decoded_attrs[i].clone() {
                node.attrs.insert(k, v);
            }
            for (param_name, param_opt) in &wire.params[i] {
                let val: Option<NdArray> = param_opt.as_ref().map(|m| m.0.clone());
                node.set_param(param_name.clone(), val);
            }
            node.grads.clear();
        }

        Ok(())
    }

    /// Persist this model to a single binary file at `path` (`Model.to_disk`).
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let dest = ensure_path(path);
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        let bytes = self.to_bytes()?;
        fs::write(&dest, bytes)?;
        Ok(())
    }

    /// Load model state from a single binary file at `path` (`Model.from_disk`).
    // Preserves spaCy/Thinc in-place deserialization convention (F-1, DQ-128).
    #[allow(clippy::wrong_self_convention)]
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let src = ensure_path(path);
        let bytes = fs::read(&src)?;
        self.from_bytes(&bytes)
    }
}
