//! Neutral transformer batch and per-document data containers with deterministic
//! `msgpack_numpy` + MessagePack serialization (`DQ-291`).

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};
use spacy_tensor::msgpack_numpy::{dumps_ndarray, loads_ndarray};
use spacy_tensor::{Array2d, Floats2d, Floats3d, Ints1d, NdArray, Ragged};

use crate::span_getters::SpanRecord;
use crate::tokenization::WordpieceBatch;

// DD:DQ-291 — Define TransformerModelOutput, TransformerData, FullTransformerBatch, and DocTransformerOutput with deterministic msgpack_numpy + MessagePack serialization.

/// Neutral container for transformer encoder tensor outputs (`DQ-291`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TransformerModelOutput {
    /// Final hidden state tensor of shape `[n_spans, seq_len, hidden_size]`.
    pub last_hidden_state: Option<Floats3d>,
    /// Optional pooled sequence output of shape `[n_spans, hidden_size]`.
    pub pooler_output: Option<Floats2d>,
    /// Optional per-layer hidden states (embedding + each encoder layer), each `[n_spans, seq_len, hidden_size]`.
    pub hidden_states: Vec<Floats3d>,
}

#[derive(Serialize, Deserialize)]
struct ModelOutputWire {
    last_hidden_state: Option<Vec<u8>>,
    pooler_output: Option<Vec<u8>>,
    hidden_states: Vec<Vec<u8>>,
}

impl TransformerModelOutput {
    /// Create an empty [`TransformerModelOutput`].
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Create a [`TransformerModelOutput`] containing only `last_hidden_state`.
    #[must_use]
    pub fn from_last_hidden_state(last_hidden_state: Floats3d) -> Self {
        Self {
            last_hidden_state: Some(last_hidden_state),
            pooler_output: None,
            hidden_states: Vec::new(),
        }
    }

    /// Return `true` when `last_hidden_state` is absent or contains zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.last_hidden_state
            .as_ref()
            .is_none_or(|t| t.size() == 0)
    }

    /// Return the hidden dimension width (`last_hidden_state.shape()[2]`).
    pub fn width(&self) -> Result<usize> {
        let lhs = self.last_hidden_state.as_ref().ok_or_else(|| {
            SpacyError::Tensor(String::from(
                "TransformerModelOutput has no last_hidden_state",
            ))
        })?;
        Ok(lhs.shape()[2])
    }

    /// Slice span rows `[start, end)` along axis 0 across all populated tensors.
    pub fn slice_spans(&self, start: usize, end: usize) -> Result<Self> {
        let slice_3d = |t: &Floats3d| -> Result<Floats3d> {
            let [d0, d1, d2] = t.shape();
            if start > end || end > d0 {
                return Err(SpacyError::Tensor(format!(
                    "span slice {start}..{end} out of bounds for dim0={d0}"
                )));
            }
            let stride = d1 * d2;
            let src = t.as_slice()?;
            Floats3d::from_vec(
                end - start,
                d1,
                d2,
                src[start * stride..end * stride].to_vec(),
            )
        };
        let slice_2d = |t: &Floats2d| -> Result<Floats2d> {
            if start > end || end > t.nrows() {
                return Err(SpacyError::Tensor(format!(
                    "pooler slice {start}..{end} out of bounds for nrows={}",
                    t.nrows()
                )));
            }
            let cols = t.ncols();
            let src = t.as_slice()?;
            Floats2d::from_vec(end - start, cols, src[start * cols..end * cols].to_vec())
        };

        let last_hidden_state = match &self.last_hidden_state {
            Some(t) => Some(slice_3d(t)?),
            None => None,
        };
        let pooler_output = match &self.pooler_output {
            Some(t) => Some(slice_2d(t)?),
            None => None,
        };
        let mut hidden_states = Vec::with_capacity(self.hidden_states.len());
        for h in &self.hidden_states {
            hidden_states.push(slice_3d(h)?);
        }
        Ok(Self {
            last_hidden_state,
            pooler_output,
            hidden_states,
        })
    }

    /// Serialize into deterministic `msgpack_numpy` + MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let last_hidden_state = match &self.last_hidden_state {
            Some(t) => Some(dumps_ndarray(&NdArray::from(t.clone()))?),
            None => None,
        };
        let pooler_output = match &self.pooler_output {
            Some(t) => Some(dumps_ndarray(&NdArray::from(t.clone()))?),
            None => None,
        };
        let mut hidden_states = Vec::with_capacity(self.hidden_states.len());
        for h in &self.hidden_states {
            hidden_states.push(dumps_ndarray(&NdArray::from(h.clone()))?);
        }
        msgpack_dumps(&ModelOutputWire {
            last_hidden_state,
            pooler_output,
            hidden_states,
        })
    }

    /// Deserialize from `msgpack_numpy` + MessagePack bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let wire: ModelOutputWire = msgpack_loads(bytes)?;
        let last_hidden_state = match wire.last_hidden_state {
            Some(b) => Some(Floats3d::try_from(loads_ndarray(&b)?)?),
            None => None,
        };
        let pooler_output = match wire.pooler_output {
            Some(b) => Some(Floats2d::try_from(loads_ndarray(&b)?)?),
            None => None,
        };
        let mut hidden_states = Vec::with_capacity(wire.hidden_states.len());
        for b in wire.hidden_states {
            hidden_states.push(Floats3d::try_from(loads_ndarray(&b)?)?);
        }
        Ok(Self {
            last_hidden_state,
            pooler_output,
            hidden_states,
        })
    }
}

/// Per-document transformer outputs attached to `doc._.trf_data` (`DQ-291`).
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerData {
    /// Subword tokenization slice belonging to this document.
    pub wordpieces: WordpieceBatch,
    /// Per-document transformer tensor outputs.
    pub model_output: TransformerModelOutput,
    /// Ragged alignment from `Doc` token index `i` to flat subword row indices.
    pub align: Ragged<i32>,
}

#[derive(Serialize, Deserialize)]
struct TransformerDataWire {
    wordpieces: Vec<u8>,
    model_output: Vec<u8>,
    align_data: Vec<i32>,
    align_lengths: Vec<i32>,
}

impl TransformerData {
    /// Construct an empty [`TransformerData`] for zero-length documents.
    #[must_use]
    pub fn empty() -> Self {
        let data = Array2d::zeros(0, 1).unwrap_or_else(|_| Array2d::empty());
        let align = Ragged {
            data,
            lengths: Ints1d::from_vec(Vec::new()),
            data_shape: vec![1],
        };
        Self {
            wordpieces: WordpieceBatch::empty(),
            model_output: TransformerModelOutput::empty(),
            align,
        }
    }

    /// Construct a zero-filled [`TransformerData`] container for `length` tokens and hidden `width`.
    pub fn zeros(length: usize, width: usize) -> Result<Self> {
        let wordpieces = WordpieceBatch::zeros(&[length])?;
        let lhs = Floats3d::zeros(1, length, width)?;
        let indices: Vec<i32> = (0..length)
            .map(|i| {
                i32::try_from(i)
                    .map_err(|_| SpacyError::InvalidInput(String::from("length overflows i32")))
            })
            .collect::<Result<Vec<i32>>>()?;
        let lengths = vec![1i32; length];
        let align = Ragged::new(
            Array2d::from_vec(length, 1, indices)?,
            Ints1d::from_vec(lengths),
        )?;
        Ok(Self {
            wordpieces,
            model_output: TransformerModelOutput::from_last_hidden_state(lhs),
            align,
        })
    }

    /// Return the hidden dimension width from `model_output`.
    pub fn width(&self) -> Result<usize> {
        self.model_output.width()
    }

    /// Serialize this [`TransformerData`] to deterministic `msgpack_numpy` + MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let wire = TransformerDataWire {
            wordpieces: self.wordpieces.to_bytes()?,
            model_output: self.model_output.to_bytes()?,
            align_data: self.align.data.as_slice()?.to_vec(),
            align_lengths: self.align.lengths.as_slice()?.to_vec(),
        };
        msgpack_dumps(&wire)
    }

    /// Deserialize a [`TransformerData`] from deterministic MessagePack bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let wire: TransformerDataWire = msgpack_loads(bytes)?;
        let wordpieces = WordpieceBatch::from_bytes(&wire.wordpieces)?;
        let model_output = TransformerModelOutput::from_bytes(&wire.model_output)?;
        let align = Ragged::new(
            Array2d::from_vec(wire.align_data.len(), 1, wire.align_data)?,
            Ints1d::from_vec(wire.align_lengths),
        )?;
        Ok(Self {
            wordpieces,
            model_output,
            align,
        })
    }
}

/// Whole-batch transformer inputs and outputs prior to splitting per document (`DQ-291`).
#[derive(Debug, Clone, PartialEq)]
pub struct FullTransformerBatch {
    /// Per-document span records produced by a [`crate::span_getters::SpanGetter`].
    pub spans: Vec<Vec<SpanRecord>>,
    /// Batched subword tokenization covering all flattened spans.
    pub wordpieces: WordpieceBatch,
    /// Batched transformer tensor outputs covering all flattened spans.
    pub model_output: TransformerModelOutput,
    /// Global alignment mapping every unique document token across the batch to flat subword rows.
    pub align: Ragged<i32>,
}

impl FullTransformerBatch {
    /// Construct an empty [`FullTransformerBatch`] for `nr_docs` empty documents.
    #[must_use]
    pub fn empty(nr_docs: usize) -> Self {
        let empty_align = TransformerData::empty().align;
        Self {
            spans: vec![Vec::new(); nr_docs],
            wordpieces: WordpieceBatch::empty(),
            model_output: TransformerModelOutput::empty(),
            align: empty_align,
        }
    }

    /// Split this batch into one [`TransformerData`] per document.
    pub fn doc_data(&self) -> Result<Vec<TransformerData>> {
        crate::align::split_by_doc(self)
    }

    /// Reassemble per-document gradient [`TransformerData`] items back into a [`FullTransformerBatch`].
    pub fn unsplit_by_doc(&self, d_doc_datas: &[TransformerData]) -> Result<Self> {
        crate::align::unsplit_by_doc(self, d_doc_datas)
    }
}

/// Curated-transformers-compatible per-document multi-layer ragged output container (`DQ-291`).
#[derive(Debug, Clone, PartialEq)]
pub struct DocTransformerOutput {
    /// Per-layer ragged piece representations (embedding layer + encoder hidden layers, or last layer only).
    pub all_outputs: Vec<Ragged<f32>>,
    /// When `true`, only the final hidden layer is preserved (`embedding_layer()` returns `None`).
    pub last_layer_only: bool,
}

#[derive(Serialize, Deserialize)]
struct DocTransformerOutputWire {
    layers: Vec<(Vec<u8>, Vec<i32>)>,
    last_layer_only: bool,
}

impl DocTransformerOutput {
    /// Construct a [`DocTransformerOutput`].
    #[must_use]
    pub fn new(all_outputs: Vec<Ragged<f32>>, last_layer_only: bool) -> Self {
        Self {
            all_outputs,
            last_layer_only,
        }
    }

    /// Return the embedding layer representation if `last_layer_only` is `false`.
    #[must_use]
    pub fn embedding_layer(&self) -> Option<&Ragged<f32>> {
        if self.last_layer_only {
            None
        } else {
            self.all_outputs.first()
        }
    }

    /// Return the final encoder hidden layer representation.
    #[must_use]
    pub fn last_hidden_layer_state(&self) -> Option<&Ragged<f32>> {
        self.all_outputs.last()
    }

    /// Return all encoder hidden layers (excluding the embedding layer when present).
    #[must_use]
    pub fn all_hidden_layer_states(&self) -> &[Ragged<f32>] {
        if self.last_layer_only || self.all_outputs.is_empty() {
            &self.all_outputs
        } else {
            &self.all_outputs[1..]
        }
    }

    /// Return the total number of stored output layers.
    #[must_use]
    pub fn num_outputs(&self) -> usize {
        self.all_outputs.len()
    }

    /// Serialize this [`DocTransformerOutput`] to deterministic `msgpack_numpy` + MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut layers = Vec::with_capacity(self.all_outputs.len());
        for layer in &self.all_outputs {
            let data_bytes = dumps_ndarray(&NdArray::from(layer.data.clone()))?;
            let lens = layer.lengths.as_slice()?.to_vec();
            layers.push((data_bytes, lens));
        }
        msgpack_dumps(&DocTransformerOutputWire {
            layers,
            last_layer_only: self.last_layer_only,
        })
    }

    /// Deserialize a [`DocTransformerOutput`] from deterministic MessagePack bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let wire: DocTransformerOutputWire = msgpack_loads(bytes)?;
        let mut all_outputs = Vec::with_capacity(wire.layers.len());
        for (data_bytes, lens) in wire.layers {
            let data = Floats2d::try_from(loads_ndarray(&data_bytes)?)?;
            all_outputs.push(Ragged::new(data, Ints1d::from_vec(lens))?);
        }
        Ok(Self {
            all_outputs,
            last_layer_only: wire.last_layer_only,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_classes_roundtrip_deterministically() {
        let td = TransformerData::zeros(3, 4).unwrap();
        assert_eq!(td.width().unwrap(), 4);
        let b1 = td.to_bytes().unwrap();
        let b2 = td.to_bytes().unwrap();
        assert_eq!(b1, b2);
        let reloaded = TransformerData::from_bytes(&b1).unwrap();
        assert_eq!(reloaded, td);

        let r0 = Ragged::new(
            Floats2d::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            Ints1d::from_vec(vec![1, 1]),
        )
        .unwrap();
        let r1 = Ragged::new(
            Floats2d::from_vec(2, 3, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap(),
            Ints1d::from_vec(vec![1, 1]),
        )
        .unwrap();
        let dto = DocTransformerOutput::new(vec![r0.clone(), r1.clone()], false);
        assert_eq!(dto.num_outputs(), 2);
        assert_eq!(dto.embedding_layer(), Some(&r0));
        assert_eq!(dto.last_hidden_layer_state(), Some(&r1));
        assert_eq!(dto.all_hidden_layer_states().len(), 1);
        let dto_bytes = dto.to_bytes().unwrap();
        assert_eq!(DocTransformerOutput::from_bytes(&dto_bytes).unwrap(), dto);
    }
}
