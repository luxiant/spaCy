//! Opaque `Send + Sync` subword tokenizer wrapper ([`SubwordTokenizer`]), `curated-tokenizers`
//! compatible vocabulary loaders (including a pure safe Rust SentencePiece `.model` protobuf
//! wire reader), [`WordpieceBatch`], [`SpecialTokenIds`], [`TruncationPolicy`], and
//! `strip_bos_eos` / `with_non_ws_tokens` forward/backward transforms (`DQ-287`, `DQ-288`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_loads, msgpack_dumps, msgpack_loads};
use spacy_tensor::{Array2d, Floats2d, Ints1d, Ints2d, Ragged};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::decoders::metaspace::Metaspace as MetaspaceDecoder;
use tokenizers::decoders::wordpiece::WordPiece as WordPieceDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::models::unigram::Unigram;
use tokenizers::models::wordpiece::WordPiece;
use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::pre_tokenizers::metaspace::{Metaspace as MetaspacePreTokenizer, PrependScheme};

use crate::diag;
use crate::error::{map_tokenizer_err, map_tokenizer_serde_err};

// DD:DQ-287 — Provide opaque lock-free Send+Sync SubwordTokenizer, curated-tokenizers loaders (including pure-Rust SentencePiece protobuf reader), WordpieceBatch, and deterministic serialization.
// DD:DQ-288 — Provide SpecialTokenIds, strip_bos_eos and with_non_ws_tokens forward/backward pairs, and TruncationPolicy diagnostics.

/// Fairseq vocabulary ID offset mapping applied by XLM-R and CamemBERT SentencePiece encoders
/// (`spacy_curated_transformers/tokenization/sentencepiece_adapters.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SentencePieceAdapter {
    /// Use native SentencePiece piece IDs directly.
    #[default]
    None,
    /// XLM-RoBERTa Fairseq mapping (`UNK(0)->3`, `BOS(1)->0`, `EOS(2)->2`, `id->id+1`).
    XlmrFairseq,
    /// CamemBERT Fairseq mapping (`UNK(0)->3`, `id->id+4`).
    CamembertFairseq,
}

impl SentencePieceAdapter {
    /// Map a raw SentencePiece piece ID into the target model vocabulary ID.
    #[must_use]
    pub const fn map_id(self, piece_id: u32) -> u32 {
        match self {
            Self::None => piece_id,
            Self::XlmrFairseq => match piece_id {
                0 => 3, // _SPP_UNK -> _FAIRSEQ_UNK
                1 => 0, // _SPP_BOS -> _FAIRSEQ_BOS
                2 => 2, // _SPP_EOS -> _FAIRSEQ_EOS
                other => other.saturating_add(1),
            },
            Self::CamembertFairseq => match piece_id {
                0 => 3, // _SPP_UNK -> _FAIRSEQ_UNK
                other => other.saturating_add(4),
            },
        }
    }
}

/// Architecture-neutral special token IDs (`DQ-288`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SpecialTokenIds {
    /// Beginning-of-sequence token ID (e.g., `<s>`).
    pub bos: Option<u32>,
    /// End-of-sequence token ID (e.g., `</s>`).
    pub eos: Option<u32>,
    /// Padding token ID (e.g., `[PAD]` or `<pad>`).
    pub pad: Option<u32>,
    /// Unknown token ID (e.g., `[UNK]` or `<unk>`).
    pub unk: Option<u32>,
    /// Classification token ID (e.g., `[CLS]`).
    pub cls: Option<u32>,
    /// Separator token ID (e.g., `[SEP]`).
    pub sep: Option<u32>,
    /// Masked language modeling token ID (e.g., `[MASK]` or `<mask>`).
    pub mask: Option<u32>,
}

impl SpecialTokenIds {
    /// Return the effective start-of-sequence token ID (`bos` falling back to `cls`).
    #[must_use]
    pub const fn effective_bos(&self) -> Option<u32> {
        match self.bos {
            Some(id) => Some(id),
            None => self.cls,
        }
    }

    /// Return the effective end-of-sequence token ID (`eos` falling back to `sep`).
    #[must_use]
    pub const fn effective_eos(&self) -> Option<u32> {
        match self.eos {
            Some(id) => Some(id),
            None => self.sep,
        }
    }

    /// Return `true` if `id` matches any configured special token ID.
    #[must_use]
    pub fn contains_id(&self, id: u32) -> bool {
        [
            self.bos, self.eos, self.pad, self.unk, self.cls, self.sep, self.mask,
        ]
        .into_iter()
        .flatten()
        .any(|s| s == id)
    }

    /// Auto-detect common special token IDs from a `tokenizers::Tokenizer`.
    fn detect_from_tokenizer(tok: &tokenizers::Tokenizer) -> Self {
        let lookup = |candidates: &[&str]| -> Option<u32> {
            candidates.iter().find_map(|&c| tok.token_to_id(c))
        };
        Self {
            bos: lookup(&["<s>", "<bos>", "<|begin_of_text|>"]),
            eos: lookup(&["</s>", "<eos>", "<|end_of_text|>"]),
            pad: lookup(&["[PAD]", "<pad>", "<|pad|>"]),
            unk: lookup(&["[UNK]", "<unk>"]),
            cls: lookup(&["[CLS]"]),
            sep: lookup(&["[SEP]"]),
            mask: lookup(&["[MASK]", "<mask>"]),
        }
    }
}

/// Policy controlling behavior when an encoded subword sequence exceeds `max_length` (`DQ-288`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TruncationPolicy {
    /// Return [`SpacyError::InvalidInput`] if any sequence exceeds `max_length`.
    #[default]
    Error,
    /// Drop excess subwords from the right and emit a structured `tracing::warn!` event.
    TruncateRight,
}

/// Neutral per-sequence subword encoding produced by [`SubwordTokenizer::encode`] (`DQ-287`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubwordEncoding {
    /// Subword token IDs.
    pub ids: Vec<u32>,
    /// Subword token strings.
    pub tokens: Vec<String>,
    /// Character byte offsets `(start, end)` into the input string for each subword.
    pub offsets: Vec<(usize, usize)>,
    /// Segment / token-type IDs.
    pub type_ids: Vec<u32>,
    /// Attention mask (`1` for active token, `0` for padding).
    pub attention_mask: Vec<u32>,
    /// Special-token mask (`1` for special token, `0` for regular subword).
    pub special_tokens_mask: Vec<u32>,
}

/// Padded batch of subword tokenization outputs (`DQ-287`, mirrors `spacy_transformers.WordpieceBatch`).
#[derive(Debug, Clone, PartialEq)]
pub struct WordpieceBatch {
    /// Padded token ID matrix of shape `[batch, max_seq_len]`.
    pub input_ids: Ints2d,
    /// Optional segment / token-type ID matrix of shape `[batch, max_seq_len]`.
    pub token_type_ids: Option<Ints2d>,
    /// Attention mask matrix of shape `[batch, max_seq_len]` (`1` = real token, `0` = pad).
    pub attention_mask: Ints2d,
    /// Unpadded subword sequence lengths per item.
    pub lengths: Vec<usize>,
    /// Special-token mask matrix of shape `[batch, max_seq_len]` (`1` = special token, `0` = normal).
    pub special_tokens_mask: Ints2d,
    /// Per-sequence padded subword token strings.
    pub strings: Vec<Vec<String>>,
    /// Original input texts corresponding to each sequence in the batch.
    pub input_texts: Vec<String>,
    /// Per-sequence character offsets `(start_char, end_char)` matching each subword slot.
    pub offsets: Vec<Vec<(usize, usize)>>,
}

#[derive(Serialize, Deserialize)]
struct WordpieceBatchWire {
    input_ids_shape: [usize; 2],
    input_ids: Vec<i32>,
    token_type_ids: Option<Vec<i32>>,
    attention_mask: Vec<i32>,
    lengths: Vec<usize>,
    special_tokens_mask: Vec<i32>,
    strings: Vec<Vec<String>>,
    input_texts: Vec<String>,
    offsets: Vec<Vec<(usize, usize)>>,
}

impl WordpieceBatch {
    /// Construct an empty [`WordpieceBatch`] with shape `[0, 0]`.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            input_ids: Ints2d::empty(),
            token_type_ids: None,
            attention_mask: Ints2d::empty(),
            lengths: Vec::new(),
            special_tokens_mask: Ints2d::empty(),
            strings: Vec::new(),
            input_texts: Vec::new(),
            offsets: Vec::new(),
        }
    }

    /// Construct a zero-filled [`WordpieceBatch`] for the given sequence `lengths`.
    pub fn zeros(lengths: &[usize]) -> Result<Self> {
        let batch = lengths.len();
        let max_len = lengths.iter().copied().max().unwrap_or(0);
        let mut attn = vec![0i32; batch * max_len];
        let mut strings = Vec::with_capacity(batch);
        let mut offsets = Vec::with_capacity(batch);
        for (row, &len) in lengths.iter().enumerate() {
            for col in 0..len {
                attn[row * max_len + col] = 1;
            }
            strings.push(vec![String::new(); max_len]);
            offsets.push(vec![(0, 0); max_len]);
        }
        Ok(Self {
            input_ids: Ints2d::zeros(batch, max_len)?,
            token_type_ids: None,
            attention_mask: Ints2d::from_vec(batch, max_len, attn)?,
            lengths: lengths.to_vec(),
            special_tokens_mask: Ints2d::zeros(batch, max_len)?,
            strings,
            input_texts: vec![String::new(); batch],
            offsets,
        })
    }

    /// Return the number of sequences in this batch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Return `true` if this batch contains zero sequences.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// Return the padded sequence width (`input_ids.ncols()`).
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.input_ids.ncols()
    }

    /// Slice a contiguous range of sequences `[start, end)` from this batch.
    pub fn slice(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.len() {
            return Err(SpacyError::InvalidInput(format!(
                "WordpieceBatch slice {start}..{end} out of bounds for len {}",
                self.len()
            )));
        }
        let rows = end - start;
        let cols = self.seq_len();
        let ids_slice = self.input_ids.as_slice()?;
        let attn_slice = self.attention_mask.as_slice()?;
        let spec_slice = self.special_tokens_mask.as_slice()?;
        let elem_start = start * cols;
        let elem_end = end * cols;

        let token_type_ids = match &self.token_type_ids {
            Some(tti) => Some(Ints2d::from_vec(
                rows,
                cols,
                tti.as_slice()?[elem_start..elem_end].to_vec(),
            )?),
            None => None,
        };

        Ok(Self {
            input_ids: Ints2d::from_vec(rows, cols, ids_slice[elem_start..elem_end].to_vec())?,
            token_type_ids,
            attention_mask: Ints2d::from_vec(
                rows,
                cols,
                attn_slice[elem_start..elem_end].to_vec(),
            )?,
            lengths: self.lengths[start..end].to_vec(),
            special_tokens_mask: Ints2d::from_vec(
                rows,
                cols,
                spec_slice[elem_start..elem_end].to_vec(),
            )?,
            strings: self.strings[start..end].to_vec(),
            input_texts: self.input_texts[start..end].to_vec(),
            offsets: self.offsets[start..end].to_vec(),
        })
    }

    /// Serialize this [`WordpieceBatch`] to deterministic MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let wire = WordpieceBatchWire {
            input_ids_shape: [self.input_ids.nrows(), self.input_ids.ncols()],
            input_ids: self.input_ids.as_slice()?.to_vec(),
            token_type_ids: match &self.token_type_ids {
                Some(t) => Some(t.as_slice()?.to_vec()),
                None => None,
            },
            attention_mask: self.attention_mask.as_slice()?.to_vec(),
            lengths: self.lengths.clone(),
            special_tokens_mask: self.special_tokens_mask.as_slice()?.to_vec(),
            strings: self.strings.clone(),
            input_texts: self.input_texts.clone(),
            offsets: self.offsets.clone(),
        };
        msgpack_dumps(&wire)
    }

    /// Deserialize a [`WordpieceBatch`] from MessagePack bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let wire: WordpieceBatchWire = msgpack_loads(bytes)?;
        let [rows, cols] = wire.input_ids_shape;
        let input_ids = Ints2d::from_vec(rows, cols, wire.input_ids)?;
        let token_type_ids = match wire.token_type_ids {
            Some(v) => Some(Ints2d::from_vec(rows, cols, v)?),
            None => None,
        };
        let attention_mask = Ints2d::from_vec(rows, cols, wire.attention_mask)?;
        let special_tokens_mask = Ints2d::from_vec(rows, cols, wire.special_tokens_mask)?;
        if wire.lengths.len() != rows
            || wire.strings.len() != rows
            || wire.input_texts.len() != rows
            || wire.offsets.len() != rows
        {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("WordpieceBatch row count mismatch across fields"),
            });
        }
        Ok(Self {
            input_ids,
            token_type_ids,
            attention_mask,
            lengths: wire.lengths,
            special_tokens_mask,
            strings: wire.strings,
            input_texts: wire.input_texts,
            offsets: wire.offsets,
        })
    }
}

/// Right-truncate oversize subword sequences and remap alignment indices (`spacy_transformers/truncate.py`, `DQ-288`).
///
/// Rejects `max_length == 0` with [`SpacyError::InvalidInput`]. When `policy == TruncationPolicy::Error`
/// and `wordpieces.seq_len() > max_length`, returns [`SpacyError::InvalidInput`]. When
/// `policy == TruncationPolicy::TruncateRight`, emits a structured truncation warning via `tracing`
/// for each truncated sequence, drops columns `>= max_length`, and remaps `align` indices cleanly.
pub fn truncate_oversize_splits(
    wordpieces: &WordpieceBatch,
    align: &Ragged<i32>,
    max_length: usize,
    policy: TruncationPolicy,
) -> Result<(WordpieceBatch, Ragged<i32>)> {
    if max_length == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "max_length must be greater than 0",
        )));
    }
    let rows = wordpieces.len();
    let old_cols = wordpieces.seq_len();
    if old_cols <= max_length {
        return Ok((wordpieces.clone(), align.clone()));
    }

    if policy == TruncationPolicy::Error {
        return Err(SpacyError::InvalidInput(format!(
            "subword batch width {old_cols} exceeds max_length {max_length} under TruncationPolicy::Error"
        )));
    }

    for (seq_idx, &orig_len) in wordpieces.lengths.iter().enumerate() {
        if orig_len > max_length {
            diag::warn_truncation(orig_len, max_length, seq_idx);
        }
    }

    let new_cols = max_length;
    let total_old = rows * old_cols;
    let mut keep_mask = vec![false; total_old];
    let mut idx_map = vec![-1i32; total_old];
    let mut next_new_idx = 0i32;
    for r in 0..rows {
        for c in 0..old_cols {
            let flat = r * old_cols + c;
            if c < new_cols {
                keep_mask[flat] = true;
                idx_map[flat] = next_new_idx;
                next_new_idx += 1;
            }
        }
    }

    let filter_i32 = |arr: &Ints2d| -> Result<Ints2d> {
        let src = arr.as_slice()?;
        let mut out = Vec::with_capacity(rows * new_cols);
        for (i, &val) in src.iter().enumerate() {
            if keep_mask[i] {
                out.push(val);
            }
        }
        Ints2d::from_vec(rows, new_cols, out)
    };

    let new_input_ids = filter_i32(&wordpieces.input_ids)?;
    let new_tti = match &wordpieces.token_type_ids {
        Some(t) => Some(filter_i32(t)?),
        None => None,
    };
    let new_attn = filter_i32(&wordpieces.attention_mask)?;
    let new_spec = filter_i32(&wordpieces.special_tokens_mask)?;
    let new_lengths: Vec<usize> = wordpieces
        .lengths
        .iter()
        .map(|&l| l.min(new_cols))
        .collect();
    let new_strings: Vec<Vec<String>> = wordpieces
        .strings
        .iter()
        .map(|row| row.iter().take(new_cols).cloned().collect())
        .collect();
    let new_offsets: Vec<Vec<(usize, usize)>> = wordpieces
        .offsets
        .iter()
        .map(|row| row.iter().take(new_cols).copied().collect())
        .collect();

    // Remap Ragged alignment indices and recompute per-token lengths.
    let align_data = align.data.as_slice()?;
    let align_lens = align.lengths.as_slice()?;
    let mut new_align_data = Vec::new();
    let mut new_align_lens = Vec::with_capacity(align_lens.len());
    let mut cursor = 0usize;
    for &len_i32 in align_lens {
        let len = usize::try_from(len_i32).map_err(|_| {
            SpacyError::Tensor(format!(
                "negative alignment length {len_i32} during truncation"
            ))
        })?;
        let end = cursor + len;
        if end > align_data.len() {
            return Err(SpacyError::Tensor(String::from(
                "alignment lengths exceed alignment data length during truncation",
            )));
        }
        let mut kept_for_tok = 0i32;
        for &old_idx in &align_data[cursor..end] {
            let old_u = usize::try_from(old_idx)
                .map_err(|_| SpacyError::Tensor(format!("negative alignment index {old_idx}")))?;
            if old_u >= total_old {
                return Err(SpacyError::Tensor(format!(
                    "alignment index {old_u} out of bounds for total subwords {total_old}"
                )));
            }
            let mapped = idx_map[old_u];
            if mapped >= 0 {
                new_align_data.push(mapped);
                kept_for_tok += 1;
            }
        }
        new_align_lens.push(kept_for_tok);
        cursor = end;
    }

    let new_align = Ragged::new(
        Array2d::from_vec(new_align_data.len(), 1, new_align_data)?,
        Ints1d::from_vec(new_align_lens),
    )?;
    let new_wp = WordpieceBatch {
        input_ids: new_input_ids,
        token_type_ids: new_tti,
        attention_mask: new_attn,
        lengths: new_lengths,
        special_tokens_mask: new_spec,
        strings: new_strings,
        input_texts: wordpieces.input_texts.clone(),
        offsets: new_offsets,
    };
    Ok((new_wp, new_align))
}

#[derive(Serialize, Deserialize)]
struct SubwordTokenizerBundle {
    format_version: u32,
    tokenizer_json: String,
    special_tokens: SpecialTokenIds,
    sp_adapter: SentencePieceAdapter,
}

const TOKENIZER_BUNDLE_VERSION: u32 = 1;

/// Opaque, lock-free `Send + Sync` subword tokenizer wrapping `tokenizers::Tokenizer` (`DQ-287`).
#[derive(Clone)]
pub struct SubwordTokenizer {
    inner: tokenizers::Tokenizer,
    special_tokens: SpecialTokenIds,
    sp_adapter: SentencePieceAdapter,
}

impl std::fmt::Debug for SubwordTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubwordTokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("special_tokens", &self.special_tokens)
            .field("sp_adapter", &self.sp_adapter)
            .finish()
    }
}

impl SubwordTokenizer {
    /// Load a standard Hugging Face `tokenizer.json` string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        if json.trim().is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "tokenizer JSON payload is empty",
            )));
        }
        let inner = tokenizers::Tokenizer::from_str(json)
            .map_err(|err| map_tokenizer_serde_err("parse tokenizer.json", err))?;
        if inner.get_vocab_size(true) == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "tokenizer vocabulary cannot be empty",
            )));
        }
        let special_tokens = SpecialTokenIds::detect_from_tokenizer(&inner);
        Ok(Self {
            inner,
            special_tokens,
            sp_adapter: SentencePieceAdapter::None,
        })
    }

    /// Load a [`SubwordTokenizer`] from either a serialized MessagePack bundle or raw UTF-8 `tokenizer.json` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "tokenizer byte payload is empty",
            )));
        }
        if let Ok(bundle) = msgpack_loads::<SubwordTokenizerBundle>(bytes) {
            if bundle.format_version != TOKENIZER_BUNDLE_VERSION {
                return Err(SpacyError::Serialization {
                    format: "msgpack",
                    message: format!(
                        "unsupported SubwordTokenizer bundle version {}",
                        bundle.format_version
                    ),
                });
            }
            let inner = tokenizers::Tokenizer::from_str(&bundle.tokenizer_json).map_err(|err| {
                map_tokenizer_serde_err("deserialize bundled tokenizer JSON", err)
            })?;
            if inner.get_vocab_size(true) == 0 {
                return Err(SpacyError::InvalidInput(String::from(
                    "deserialized tokenizer vocabulary is empty",
                )));
            }
            return Ok(Self {
                inner,
                special_tokens: bundle.special_tokens,
                sp_adapter: bundle.sp_adapter,
            });
        }
        let text = std::str::from_utf8(bytes).map_err(|err| SpacyError::Serialization {
            format: "tokenizer_json",
            message: format!("tokenizer bytes are neither a valid bundle nor UTF-8 JSON: {err}"),
        })?;
        Self::from_json_str(text)
    }

    /// Load a `tokenizer.json` (or serialized bundle) file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    /// Construct a `curated-tokenizers`-compatible WordPiece tokenizer from ordered vocabulary pieces (`DQ-287`).
    pub fn from_wordpiece_vocab(pieces: &[&str], unk_token: &str) -> Result<Self> {
        if pieces.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "WordPiece vocabulary cannot be empty",
            )));
        }
        if unk_token.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "WordPiece unk_token cannot be empty",
            )));
        }
        let mut vocab = std::collections::HashMap::with_capacity(pieces.len());
        for (idx, &piece) in pieces.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| {
                SpacyError::InvalidInput(String::from("WordPiece vocabulary size overflows u32"))
            })?;
            vocab.insert(piece.to_string(), id);
        }
        if !vocab.contains_key(unk_token) {
            return Err(SpacyError::InvalidInput(format!(
                "WordPiece vocabulary does not contain unk_token '{unk_token}'"
            )));
        }
        let wp = WordPiece::builder()
            .vocab(
                vocab
                    .into_iter()
                    .collect::<tokenizers::models::bpe::Vocab>(),
            )
            .unk_token(unk_token.to_string())
            .continuing_subword_prefix(String::from("##"))
            .build()
            .map_err(|err| map_tokenizer_err("build WordPiece model", err))?;

        let mut inner = tokenizers::Tokenizer::new(wp);
        inner.with_pre_tokenizer(Some(BertPreTokenizer));
        inner.with_decoder(Some(WordPieceDecoder::new(String::from("##"), true)));
        let special_tokens = SpecialTokenIds::detect_from_tokenizer(&inner);
        Ok(Self {
            inner,
            special_tokens,
            sp_adapter: SentencePieceAdapter::None,
        })
    }

    /// Load a `curated-tokenizers`-compatible WordPiece `vocab.txt` file (one token per line).
    pub fn from_wordpiece_vocab_file(path: impl AsRef<Path>, unk_token: &str) -> Result<Self> {
        let raw = fs::read_to_string(path.as_ref())?;
        let owned: Vec<String> = raw
            .lines()
            .map(|l| l.trim_end_matches('\r').to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        Self::from_wordpiece_vocab(&refs, unk_token)
    }

    /// Construct a `curated-tokenizers`-compatible Byte-BPE tokenizer from `vocab.json` and `merges.txt` strings (`DQ-287`).
    pub fn from_byte_bpe_vocab_and_merges(
        vocab_json: &str,
        merges_txt: &str,
        unk_token: Option<&str>,
    ) -> Result<Self> {
        let vocab_map: BTreeMap<String, u32> = json_loads(vocab_json)?;
        if vocab_map.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Byte-BPE vocabulary cannot be empty",
            )));
        }
        let mut merges: Vec<(String, String)> = Vec::new();
        for (line_idx, raw_line) in merges_txt.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if line_idx == 0 && line.starts_with("#version:") {
                if !line.starts_with("#version: 0.2") {
                    return Err(SpacyError::InvalidInput(format!(
                        "unsupported Byte-BPE merges header '{line}' (expected '#version: 0.2')"
                    )));
                }
                continue;
            }
            let parts: Vec<&str> = line.split(' ').collect();
            if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "malformed Byte-BPE merge at line {}: '{line}'",
                    line_idx + 1
                )));
            }
            merges.push((parts[0].to_string(), parts[1].to_string()));
        }

        let mut builder = BPE::builder().vocab_and_merges(
            vocab_map
                .into_iter()
                .collect::<tokenizers::models::bpe::Vocab>(),
            merges,
        );
        if let Some(unk) = unk_token {
            builder = builder.unk_token(unk.to_string());
        }
        let bpe = builder
            .build()
            .map_err(|err| map_tokenizer_err("build Byte-BPE model", err))?;

        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(false, true, true)));
        inner.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
        let special_tokens = SpecialTokenIds::detect_from_tokenizer(&inner);
        Ok(Self {
            inner,
            special_tokens,
            sp_adapter: SentencePieceAdapter::None,
        })
    }

    /// Load a `curated-tokenizers`-compatible Byte-BPE tokenizer from `vocab.json` and `merges.txt` files.
    pub fn from_byte_bpe_files(
        vocab_path: impl AsRef<Path>,
        merges_path: impl AsRef<Path>,
        unk_token: Option<&str>,
    ) -> Result<Self> {
        let vocab_json = fs::read_to_string(vocab_path.as_ref())?;
        let merges_txt = fs::read_to_string(merges_path.as_ref())?;
        Self::from_byte_bpe_vocab_and_merges(&vocab_json, &merges_txt, unk_token)
    }

    /// Construct a SentencePiece/Unigram tokenizer from `(piece, log_prob)` pairs (`DQ-287`).
    pub fn from_unigram_vocab(
        pieces: &[(String, f64)],
        unk_id: usize,
        byte_fallback: bool,
        adapter: SentencePieceAdapter,
    ) -> Result<Self> {
        if pieces.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Unigram vocabulary cannot be empty",
            )));
        }
        if unk_id >= pieces.len() {
            return Err(SpacyError::InvalidInput(format!(
                "Unigram unk_id {unk_id} out of bounds for vocab size {}",
                pieces.len()
            )));
        }
        for (idx, (_, score)) in pieces.iter().enumerate() {
            if !score.is_finite() {
                return Err(SpacyError::InvalidInput(format!(
                    "Unigram vocab entry {idx} has non-finite score {score}"
                )));
            }
        }
        let unigram = Unigram::from(pieces.to_vec(), Some(unk_id), byte_fallback)
            .map_err(|err| map_tokenizer_err("build Unigram model", err))?;
        let mut inner = tokenizers::Tokenizer::new(unigram);
        inner.with_pre_tokenizer(Some(MetaspacePreTokenizer::new(
            '▁',
            PrependScheme::Always,
            true,
        )));
        inner.with_decoder(Some(MetaspaceDecoder::new(
            '▁',
            PrependScheme::Always,
            true,
        )));
        let special_tokens = SpecialTokenIds::detect_from_tokenizer(&inner);
        Ok(Self {
            inner,
            special_tokens,
            sp_adapter: adapter,
        })
    }

    /// Load a SentencePiece/Unigram vocabulary from a JSON object `{"vocab": [[piece, score], ...], "unk_id": 0, "byte_fallback": false}`.
    pub fn from_unigram_json_str(json: &str, adapter: SentencePieceAdapter) -> Result<Self> {
        #[derive(Deserialize)]
        struct UnigramJson {
            vocab: Vec<(String, f64)>,
            unk_id: usize,
            #[serde(default)]
            byte_fallback: bool,
        }
        let parsed: UnigramJson = json_loads(json)?;
        Self::from_unigram_vocab(&parsed.vocab, parsed.unk_id, parsed.byte_fallback, adapter)
    }

    /// Parse a real SentencePiece `.model` binary (`ModelProto` protobuf) using a pure safe Rust
    /// wire reader with zero external protobuf or C++ dependencies (`DQ-287`).
    pub fn from_sentencepiece_model_bytes(
        bytes: &[u8],
        adapter: SentencePieceAdapter,
    ) -> Result<Self> {
        let parsed = parse_sentencepiece_model_proto(bytes)?;
        let mut tok =
            Self::from_unigram_vocab(&parsed.pieces, parsed.unk_id, parsed.byte_fallback, adapter)?;
        tok.special_tokens = SpecialTokenIds {
            bos: parsed.bos_id.map(|id| adapter.map_id(id)),
            eos: parsed.eos_id.map(|id| adapter.map_id(id)),
            pad: parsed.pad_id.map(|id| adapter.map_id(id)),
            unk: Some(adapter.map_id(parsed.unk_id as u32)),
            cls: tok.special_tokens.cls,
            sep: tok.special_tokens.sep,
            mask: tok.special_tokens.mask,
        };
        Ok(tok)
    }

    /// Load a real SentencePiece `.model` file from disk using the pure safe Rust protobuf wire reader.
    pub fn from_sentencepiece_model_file(
        path: impl AsRef<Path>,
        adapter: SentencePieceAdapter,
    ) -> Result<Self> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_sentencepiece_model_bytes(&bytes, adapter)
    }

    /// Return the total vocabulary size (including added tokens).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Look up the token ID for `token` (after applying any configured SentencePiece adapter).
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner
            .token_to_id(token)
            .map(|id| self.sp_adapter.map_id(id))
    }

    /// Look up the token string for a raw vocabulary ID.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Return the configured [`SpecialTokenIds`].
    #[must_use]
    pub const fn special_tokens(&self) -> SpecialTokenIds {
        self.special_tokens
    }

    /// Collect all known special token strings configured on this tokenizer.
    #[must_use]
    pub fn special_tokens_list(&self) -> Vec<String> {
        let mut out = Vec::new();
        for id_opt in [
            self.special_tokens.bos,
            self.special_tokens.eos,
            self.special_tokens.cls,
            self.special_tokens.sep,
            self.special_tokens.pad,
            self.special_tokens.unk,
            self.special_tokens.mask,
        ] {
            if let Some(id) = id_opt
                && let Some(tok) = self.inner.id_to_token(id)
                && !out.contains(&tok)
            {
                out.push(tok);
            }
        }
        out
    }

    /// Override the configured [`SpecialTokenIds`].
    pub fn set_special_tokens(&mut self, special_tokens: SpecialTokenIds) {
        self.special_tokens = special_tokens;
    }

    /// Return the active [`SentencePieceAdapter`].
    #[must_use]
    pub const fn sp_adapter(&self) -> SentencePieceAdapter {
        self.sp_adapter
    }

    /// Encode a single input text lock-free (`&self`).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<SubwordEncoding> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|err| map_tokenizer_err("encode text", err))?;

        let byte_to_char = build_byte_to_char_map(text);
        let ids: Vec<u32> = enc
            .get_ids()
            .iter()
            .map(|&id| self.sp_adapter.map_id(id))
            .collect();
        let tokens: Vec<String> = enc.get_tokens().to_vec();
        let offsets: Vec<(usize, usize)> = enc
            .get_offsets()
            .iter()
            .map(|&(s, e)| {
                let cs = byte_to_char.get(s).copied().unwrap_or(0);
                let ce = byte_to_char.get(e).copied().unwrap_or(cs);
                (cs, ce)
            })
            .collect();
        let type_ids = enc.get_type_ids().to_vec();
        let attention_mask = enc.get_attention_mask().to_vec();
        let special_tokens_mask = enc.get_special_tokens_mask().to_vec();

        Ok(SubwordEncoding {
            ids,
            tokens,
            offsets,
            type_ids,
            attention_mask,
            special_tokens_mask,
        })
    }

    /// Encode a batch of input texts into a padded [`WordpieceBatch`] lock-free (`&self`).
    ///
    /// When `truncation` is `Some((max_length, policy))`, enforces `max_length > 0` and either
    /// returns [`SpacyError::InvalidInput`] (`TruncationPolicy::Error`) or right-truncates
    /// oversize sequences while emitting a structured warning via `tracing` (`TruncationPolicy::TruncateRight`).
    pub fn encode_batch(
        &self,
        texts: &[&str],
        truncation: Option<(usize, TruncationPolicy)>,
    ) -> Result<WordpieceBatch> {
        if let Some((max_len, _)) = truncation
            && max_len == 0
        {
            return Err(SpacyError::InvalidInput(String::from(
                "encode_batch max_length must be greater than 0",
            )));
        }
        if texts.is_empty() {
            return Ok(WordpieceBatch::empty());
        }

        let mut encodings = Vec::with_capacity(texts.len());
        for (seq_idx, &text) in texts.iter().enumerate() {
            let mut enc = self.encode(text, true)?;
            if let Some((max_len, policy)) = truncation
                && enc.ids.len() > max_len
            {
                match policy {
                    TruncationPolicy::Error => {
                        return Err(SpacyError::InvalidInput(format!(
                            "sequence {seq_idx} produced {} subwords, exceeding max_length {max_len}",
                            enc.ids.len()
                        )));
                    }
                    TruncationPolicy::TruncateRight => {
                        diag::warn_truncation(enc.ids.len(), max_len, seq_idx);
                        enc.ids.truncate(max_len);
                        enc.tokens.truncate(max_len);
                        enc.offsets.truncate(max_len);
                        enc.type_ids.truncate(max_len);
                        enc.attention_mask.truncate(max_len);
                        enc.special_tokens_mask.truncate(max_len);
                    }
                }
            }
            encodings.push(enc);
        }

        let pad_id = self.special_tokens.pad.unwrap_or(0);
        let pad_tok = self
            .special_tokens
            .pad
            .and_then(|id| self.inner.id_to_token(id))
            .unwrap_or_else(|| String::from("[PAD]"));

        let rows = encodings.len();
        let max_len = encodings.iter().map(|e| e.ids.len()).max().unwrap_or(0);

        let mut input_ids = Vec::with_capacity(rows * max_len);
        let mut token_type_ids = Vec::with_capacity(rows * max_len);
        let mut attention_mask = Vec::with_capacity(rows * max_len);
        let mut special_tokens_mask = Vec::with_capacity(rows * max_len);
        let mut lengths = Vec::with_capacity(rows);
        let mut strings = Vec::with_capacity(rows);
        let mut offsets = Vec::with_capacity(rows);

        for enc in encodings {
            let len = enc.ids.len();
            lengths.push(len);

            let mut row_strings = Vec::with_capacity(max_len);
            let mut row_offsets = Vec::with_capacity(max_len);

            for i in 0..max_len {
                if i < len {
                    let id_i32 = i32::try_from(enc.ids[i]).map_err(|_| {
                        SpacyError::InvalidInput(format!("token ID {} overflows i32", enc.ids[i]))
                    })?;
                    let tti_i32 = i32::try_from(enc.type_ids[i]).map_err(|_| {
                        SpacyError::InvalidInput(format!(
                            "token_type_id {} overflows i32",
                            enc.type_ids[i]
                        ))
                    })?;
                    let attn_i32 = i32::try_from(enc.attention_mask[i]).unwrap_or(1);
                    let spec_i32 = i32::try_from(enc.special_tokens_mask[i]).unwrap_or(0);
                    input_ids.push(id_i32);
                    token_type_ids.push(tti_i32);
                    attention_mask.push(attn_i32);
                    special_tokens_mask.push(spec_i32);
                    row_strings.push(enc.tokens[i].clone());
                    row_offsets.push(enc.offsets[i]);
                } else {
                    let pad_i32 = i32::try_from(pad_id).map_err(|_| {
                        SpacyError::InvalidInput(format!("pad_id {pad_id} overflows i32"))
                    })?;
                    input_ids.push(pad_i32);
                    token_type_ids.push(0);
                    attention_mask.push(0);
                    special_tokens_mask.push(1);
                    row_strings.push(pad_tok.clone());
                    row_offsets.push((0, 0));
                }
            }
            strings.push(row_strings);
            offsets.push(row_offsets);
        }

        Ok(WordpieceBatch {
            input_ids: Ints2d::from_vec(rows, max_len, input_ids)?,
            token_type_ids: Some(Ints2d::from_vec(rows, max_len, token_type_ids)?),
            attention_mask: Ints2d::from_vec(rows, max_len, attention_mask)?,
            lengths,
            special_tokens_mask: Ints2d::from_vec(rows, max_len, special_tokens_mask)?,
            strings,
            input_texts: texts.iter().map(|&s| s.to_string()).collect(),
            offsets,
        })
    }

    /// Serialize this [`SubwordTokenizer`] into deterministic MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let tokenizer_json = self
            .inner
            .to_string(false)
            .map_err(|err| map_tokenizer_serde_err("serialize tokenizer to JSON", err))?;
        let bundle = SubwordTokenizerBundle {
            format_version: TOKENIZER_BUNDLE_VERSION,
            tokenizer_json,
            special_tokens: self.special_tokens,
            sp_adapter: self.sp_adapter,
        };
        msgpack_dumps(&bundle)
    }

    /// Persist this [`SubwordTokenizer`] to a file on disk.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let target = path.as_ref();
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let bytes = self.to_bytes()?;
        fs::write(target, bytes)?;
        Ok(())
    }

    /// Load a [`SubwordTokenizer`] from disk (alias for [`Self::from_file`]).
    pub fn from_disk(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(path)
    }
}

/// Build a byte-offset -> char-index lookup table of length `text.len() + 1`.
fn build_byte_to_char_map(text: &str) -> Vec<usize> {
    let mut map = vec![0usize; text.len() + 1];
    let mut char_idx = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        let next_byte = byte_idx + ch.len_utf8();
        for slot in &mut map[byte_idx..next_byte] {
            *slot = char_idx;
        }
        char_idx += 1;
    }
    map[text.len()] = char_idx;
    map
}

// ---------------------------------------------------------------------------
// Pure safe Rust SentencePiece ModelProto protobuf wire reader (Decision 4-B)
// ---------------------------------------------------------------------------

struct ParsedSentencePieceModel {
    pieces: Vec<(String, f64)>,
    unk_id: usize,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
    byte_fallback: bool,
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= bytes.len() {
            return Err(SpacyError::Serialization {
                format: "sentencepiece_protobuf",
                message: String::from("unexpected EOF while reading protobuf varint"),
            });
        }
        let b = bytes[*pos];
        *pos += 1;
        if shift >= 64 || (shift == 63 && (b & 0x7F) > 1) {
            return Err(SpacyError::Serialization {
                format: "sentencepiece_protobuf",
                message: String::from("protobuf varint overflows u64"),
            });
        }
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn read_length_delimited<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len_u64 = read_varint(bytes, pos)?;
    let len = usize::try_from(len_u64).map_err(|_| SpacyError::Serialization {
        format: "sentencepiece_protobuf",
        message: format!("protobuf field length {len_u64} overflows usize"),
    })?;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| SpacyError::Serialization {
            format: "sentencepiece_protobuf",
            message: String::from("protobuf length offset overflow"),
        })?;
    if end > bytes.len() {
        return Err(SpacyError::Serialization {
            format: "sentencepiece_protobuf",
            message: format!(
                "protobuf length-delimited field ({len} bytes) exceeds buffer ({} remaining)",
                bytes.len().saturating_sub(*pos)
            ),
        });
    }
    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

fn skip_wire_field(bytes: &[u8], pos: &mut usize, wire_type: u64) -> Result<()> {
    match wire_type {
        0 => {
            // DD:DQ-347 — Bind skipped protobuf wire values explicitly instead of `let _ =`.
            let _skipped_varint = read_varint(bytes, pos)?;
            Ok(())
        }
        1 => {
            if pos.checked_add(8).is_none_or(|end| end > bytes.len()) {
                return Err(SpacyError::Serialization {
                    format: "sentencepiece_protobuf",
                    message: String::from("unexpected EOF skipping fixed64 field"),
                });
            }
            *pos += 8;
            Ok(())
        }
        2 => {
            let _skipped_bytes = read_length_delimited(bytes, pos)?;
            Ok(())
        }
        5 => {
            if pos.checked_add(4).is_none_or(|end| end > bytes.len()) {
                return Err(SpacyError::Serialization {
                    format: "sentencepiece_protobuf",
                    message: String::from("unexpected EOF skipping fixed32 field"),
                });
            }
            *pos += 4;
            Ok(())
        }
        other => Err(SpacyError::Serialization {
            format: "sentencepiece_protobuf",
            message: format!("unsupported protobuf wire type {other}"),
        }),
    }
}

fn parse_sentencepiece_entry(payload: &[u8]) -> Result<(String, f64)> {
    let mut pos = 0usize;
    let mut piece: Option<String> = None;
    let mut score: f32 = 0.0;
    while pos < payload.len() {
        let tag = read_varint(payload, &mut pos)?;
        let field_no = tag >> 3;
        let wire_type = tag & 0x7;
        match (field_no, wire_type) {
            (1, 2) => {
                let raw = read_length_delimited(payload, &mut pos)?;
                let text = std::str::from_utf8(raw).map_err(|err| SpacyError::Serialization {
                    format: "sentencepiece_protobuf",
                    message: format!("non-UTF-8 SentencePiece entry: {err}"),
                })?;
                piece = Some(text.to_string());
            }
            (2, 5) => {
                if pos + 4 > payload.len() {
                    return Err(SpacyError::Serialization {
                        format: "sentencepiece_protobuf",
                        message: String::from("unexpected EOF reading SentencePiece score"),
                    });
                }
                let arr: [u8; 4] = payload[pos..pos + 4].try_into().map_err(|_| {
                    SpacyError::Internal(String::from("4-byte float slice conversion failed"))
                })?;
                pos += 4;
                score = f32::from_le_bytes(arr);
                if !score.is_finite() {
                    return Err(SpacyError::Serialization {
                        format: "sentencepiece_protobuf",
                        message: format!("non-finite SentencePiece score {score}"),
                    });
                }
            }
            _ => skip_wire_field(payload, &mut pos, wire_type)?,
        }
    }
    let piece_str = piece.ok_or_else(|| SpacyError::Serialization {
        format: "sentencepiece_protobuf",
        message: String::from("SentencePiece message missing required piece field (1)"),
    })?;
    Ok((piece_str, f64::from(score)))
}

fn decode_optional_sp_id(raw: u64) -> Option<u32> {
    let signed = raw as i64;
    if signed < 0 {
        None
    } else {
        u32::try_from(signed).ok()
    }
}

fn parse_sentencepiece_model_proto(bytes: &[u8]) -> Result<ParsedSentencePieceModel> {
    if bytes.is_empty() {
        return Err(SpacyError::Serialization {
            format: "sentencepiece_protobuf",
            message: String::from("SentencePiece .model payload is empty"),
        });
    }
    let mut pos = 0usize;
    let mut pieces: Vec<(String, f64)> = Vec::new();
    let mut unk_id: Option<u32> = Some(0);
    let mut bos_id: Option<u32> = Some(1);
    let mut eos_id: Option<u32> = Some(2);
    let mut pad_id: Option<u32> = None;
    let mut byte_fallback = false;

    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos)?;
        let field_no = tag >> 3;
        let wire_type = tag & 0x7;
        match (field_no, wire_type) {
            (1, 2) => {
                let entry_bytes = read_length_delimited(bytes, &mut pos)?;
                pieces.push(parse_sentencepiece_entry(entry_bytes)?);
            }
            (2, 2) => {
                let spec_bytes = read_length_delimited(bytes, &mut pos)?;
                let mut spos = 0usize;
                while spos < spec_bytes.len() {
                    let stag = read_varint(spec_bytes, &mut spos)?;
                    let sfield = stag >> 3;
                    let swire = stag & 0x7;
                    match (sfield, swire) {
                        (35, 0) => {
                            byte_fallback = read_varint(spec_bytes, &mut spos)? != 0;
                        }
                        (40, 0) => {
                            unk_id = decode_optional_sp_id(read_varint(spec_bytes, &mut spos)?);
                        }
                        (41, 0) => {
                            bos_id = decode_optional_sp_id(read_varint(spec_bytes, &mut spos)?);
                        }
                        (42, 0) => {
                            eos_id = decode_optional_sp_id(read_varint(spec_bytes, &mut spos)?);
                        }
                        (43, 0) => {
                            pad_id = decode_optional_sp_id(read_varint(spec_bytes, &mut spos)?);
                        }
                        _ => skip_wire_field(spec_bytes, &mut spos, swire)?,
                    }
                }
            }
            _ => skip_wire_field(bytes, &mut pos, wire_type)?,
        }
    }

    if pieces.is_empty() {
        return Err(SpacyError::Serialization {
            format: "sentencepiece_protobuf",
            message: String::from("SentencePiece ModelProto contains zero pieces"),
        });
    }
    let resolved_unk = unk_id.unwrap_or(0) as usize;
    if resolved_unk >= pieces.len() {
        return Err(SpacyError::Serialization {
            format: "sentencepiece_protobuf",
            message: format!(
                "SentencePiece unk_id {resolved_unk} out of bounds for {} pieces",
                pieces.len()
            ),
        });
    }
    Ok(ParsedSentencePieceModel {
        pieces,
        unk_id: resolved_unk,
        bos_id,
        eos_id,
        pad_id,
        byte_fallback,
    })
}

// ---------------------------------------------------------------------------
// strip_bos_eos and with_non_ws_tokens forward/backward pairs (DQ-288)
// ---------------------------------------------------------------------------

/// Strip leading BOS and trailing EOS entries from a per-document ragged subword tensor
/// (`spacy_curated_transformers/models/remove_eos_bos.py`, `DQ-288`).
///
/// Expects at least 2 ragged segments (leading BOS of length 1 and trailing EOS of length 1).
pub fn strip_bos_eos_forward(ragged: &Ragged<f32>) -> Result<Ragged<f32>> {
    let lens = ragged.lengths.as_slice()?;
    if lens.len() < 2 {
        return Err(SpacyError::Tensor(format!(
            "strip_bos_eos_forward requires at least 2 ragged segments (BOS and EOS), got {}",
            lens.len()
        )));
    }
    let first_len = usize::try_from(lens[0])
        .map_err(|_| SpacyError::Tensor(format!("negative BOS segment length {}", lens[0])))?;
    let last_len = usize::try_from(lens[lens.len() - 1]).map_err(|_| {
        SpacyError::Tensor(format!(
            "negative EOS segment length {}",
            lens[lens.len() - 1]
        ))
    })?;
    let total_rows = ragged.data.nrows();
    let width = ragged.data.ncols();
    if first_len + last_len > total_rows {
        return Err(SpacyError::Tensor(format!(
            "BOS ({first_len}) + EOS ({last_len}) exceeds total rows ({total_rows})"
        )));
    }
    let kept_rows = total_rows - first_len - last_len;
    let src = ragged.data.as_slice()?;
    let start_elem = first_len * width;
    let end_elem = (total_rows - last_len) * width;
    let data = Floats2d::from_vec(kept_rows, width, src[start_elem..end_elem].to_vec())?;
    let new_lens = Ints1d::from_vec(lens[1..lens.len() - 1].to_vec());
    Ragged::new(data, new_lens)
}

/// Backward pass for [`strip_bos_eos_forward`]: restore zero-gradient leading BOS and trailing EOS
/// rows with segment length `1` each (`DQ-288`).
pub fn strip_bos_eos_backward(d_stripped: &Ragged<f32>) -> Result<Ragged<f32>> {
    let width = d_stripped.data.ncols();
    let inner_rows = d_stripped.data.nrows();
    let src = d_stripped.data.as_slice()?;
    let mut out = vec![0.0_f32; (inner_rows + 2) * width];
    out[width..(inner_rows + 1) * width].copy_from_slice(src);

    let inner_lens = d_stripped.lengths.as_slice()?;
    let mut new_lens = Vec::with_capacity(inner_lens.len() + 2);
    new_lens.push(1);
    new_lens.extend_from_slice(inner_lens);
    new_lens.push(1);

    let data = Floats2d::from_vec(inner_rows + 2, width, out)?;
    Ragged::new(data, Ints1d::from_vec(new_lens))
}

/// Forward pass for `with_non_ws_tokens`: scatter non-whitespace token vectors back into the
/// full document token sequence, inserting zero vectors at whitespace-only token slots (`DQ-288`).
pub fn with_non_ws_tokens_forward(
    is_space: &[bool],
    non_ws_features: &Floats2d,
) -> Result<Floats2d> {
    let non_ws_count = is_space.iter().filter(|&&s| !s).count();
    if non_ws_features.nrows() != non_ws_count {
        return Err(SpacyError::Tensor(format!(
            "with_non_ws_tokens_forward: expected {non_ws_count} non-whitespace rows, got {}",
            non_ws_features.nrows()
        )));
    }
    let width = non_ws_features.ncols();
    let src = non_ws_features.as_slice()?;
    let mut out = vec![0.0_f32; is_space.len() * width];
    let mut src_row = 0usize;
    for (dst_row, &space) in is_space.iter().enumerate() {
        if !space {
            let s0 = src_row * width;
            let d0 = dst_row * width;
            out[d0..d0 + width].copy_from_slice(&src[s0..s0 + width]);
            src_row += 1;
        }
    }
    Floats2d::from_vec(is_space.len(), width, out)
}

/// Backward pass for [`with_non_ws_tokens_forward`]: extract gradients for non-whitespace tokens,
/// discarding gradients at whitespace-only token slots (`DQ-288`).
pub fn with_non_ws_tokens_backward(is_space: &[bool], d_full: &Floats2d) -> Result<Floats2d> {
    if d_full.nrows() != is_space.len() {
        return Err(SpacyError::Tensor(format!(
            "with_non_ws_tokens_backward: expected {} rows, got {}",
            is_space.len(),
            d_full.nrows()
        )));
    }
    let non_ws_count = is_space.iter().filter(|&&s| !s).count();
    let width = d_full.ncols();
    let src = d_full.as_slice()?;
    let mut out = Vec::with_capacity(non_ws_count * width);
    for (row_idx, &space) in is_space.iter().enumerate() {
        if !space {
            let s0 = row_idx * width;
            out.extend_from_slice(&src[s0..s0 + width]);
        }
    }
    Floats2d::from_vec(non_ws_count, width, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    /// Encode a minimal synthetic SentencePiece ModelProto protobuf binary for offline tests.
    fn encode_varint_test(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn build_synthetic_sp_model_proto(pieces: &[(&str, f32)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(p, score) in pieces {
            let mut entry = Vec::new();
            // field 1: piece (string)
            encode_varint_test((1 << 3) | 2, &mut entry);
            encode_varint_test(p.len() as u64, &mut entry);
            entry.extend_from_slice(p.as_bytes());
            // field 2: score (fixed32)
            encode_varint_test((2 << 3) | 5, &mut entry);
            entry.extend_from_slice(&score.to_le_bytes());

            encode_varint_test((1 << 3) | 2, &mut out);
            encode_varint_test(entry.len() as u64, &mut out);
            out.extend_from_slice(&entry);
        }
        // field 2: trainer_spec { unk_id=0, bos_id=1, eos_id=2, pad_id=-1 }
        let mut spec = Vec::new();
        for (fno, val) in [(40u64, 0u64), (41, 1), (42, 2), (43, u64::MAX)] {
            encode_varint_test(fno << 3, &mut spec);
            encode_varint_test(val, &mut spec);
        }
        encode_varint_test((2 << 3) | 2, &mut out);
        encode_varint_test(spec.len() as u64, &mut out);
        out.extend_from_slice(&spec);
        out
    }

    #[test]
    fn tokenization_types_are_send_and_sync() {
        assert_send_sync::<SubwordTokenizer>();
        assert_send_sync::<WordpieceBatch>();
        assert_send_sync::<SubwordEncoding>();
        assert_send_sync::<SpecialTokenIds>();
        assert_send_sync::<TruncationPolicy>();
    }

    #[test]
    fn wordpiece_byte_bpe_unigram_and_sp_protobuf_loaders_roundtrip() {
        // 1. WordPiece
        let wp = SubwordTokenizer::from_wordpiece_vocab(
            &["[UNK]", "[CLS]", "[SEP]", "[PAD]", "hello", "world", "##s"],
            "[UNK]",
        )
        .unwrap();
        let wp_batch = wp.encode_batch(&["hello worlds", "hello"], None).unwrap();
        assert_eq!(wp_batch.lengths, vec![3, 1]);
        assert_eq!(wp_batch.seq_len(), 3);
        let wp_bytes = wp.to_bytes().unwrap();
        let wp_reloaded = SubwordTokenizer::from_bytes(&wp_bytes).unwrap();
        assert_eq!(wp_reloaded.to_bytes().unwrap(), wp_bytes);

        // 2. Byte-BPE
        let vocab_json = r#"{"<unk>":0,"<s>":1,"</s>":2,"h":3,"i":4,"hi":5}"#;
        let merges_txt = "#version: 0.2\nh i\n";
        let bpe =
            SubwordTokenizer::from_byte_bpe_vocab_and_merges(vocab_json, merges_txt, Some("<unk>"))
                .unwrap();
        let enc = bpe.encode("hi", false).unwrap();
        assert_eq!(enc.tokens, vec!["hi"]);
        assert_eq!(enc.ids, vec![5]);

        // 3. Unigram + Fairseq XLM-R adapter
        let uni = SubwordTokenizer::from_unigram_vocab(
            &[
                (String::from("<unk>"), 0.0),
                (String::from("<s>"), 0.0),
                (String::from("</s>"), 0.0),
                (String::from("▁hello"), -1.0),
                (String::from("▁world"), -1.2),
            ],
            0,
            false,
            SentencePieceAdapter::XlmrFairseq,
        )
        .unwrap();
        assert_eq!(uni.token_to_id("▁hello"), Some(4)); // 3 + 1

        // 4. SentencePiece .model protobuf wire reader (Decision 4-B)
        let proto = build_synthetic_sp_model_proto(&[
            ("<unk>", 0.0),
            ("<s>", 0.0),
            ("</s>", 0.0),
            ("▁rust", -1.5),
            ("▁spacy", -1.8),
        ]);
        let sp = SubwordTokenizer::from_sentencepiece_model_bytes(
            &proto,
            SentencePieceAdapter::CamembertFairseq,
        )
        .unwrap();
        assert_eq!(sp.vocab_size(), 5);
        assert_eq!(sp.special_tokens().unk, Some(3));
        assert_eq!(sp.special_tokens().pad, None);
        let sp_enc = sp.encode("rust spacy", false).unwrap();
        assert_eq!(sp_enc.ids, vec![7, 8]); // 3+4, 4+4

        // Strict rejections
        assert!(SubwordTokenizer::from_wordpiece_vocab(&[], "[UNK]").is_err());
        assert!(SubwordTokenizer::from_json_str("{not json").is_err());
        assert!(
            SubwordTokenizer::from_sentencepiece_model_bytes(&[], SentencePieceAdapter::None)
                .is_err()
        );
        assert!(
            wp.encode_batch(&["hello"], Some((0, TruncationPolicy::Error)))
                .is_err()
        );
    }

    #[test]
    fn truncation_policy_and_strip_bos_eos_and_non_ws_roundtrip() {
        let wp = SubwordTokenizer::from_wordpiece_vocab(
            &["[UNK]", "[PAD]", "a", "b", "c", "d"],
            "[UNK]",
        )
        .unwrap();
        // Error policy rejects oversize sequence
        assert!(
            wp.encode_batch(&["a b c d"], Some((2, TruncationPolicy::Error)))
                .is_err()
        );
        // TruncateRight drops tail and preserves lengths
        let batch = wp
            .encode_batch(&["a b c d"], Some((2, TruncationPolicy::TruncateRight)))
            .unwrap();
        assert_eq!(batch.lengths, vec![2]);
        assert_eq!(batch.seq_len(), 2);

        // strip_bos_eos forward/backward
        let data = Floats2d::from_vec(4, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let rag = Ragged::new(data, Ints1d::from_vec(vec![1, 1, 1, 1])).unwrap();
        let stripped = strip_bos_eos_forward(&rag).unwrap();
        assert_eq!(stripped.data.nrows(), 2);
        assert_eq!(stripped.data.as_slice().unwrap(), &[3.0, 4.0, 5.0, 6.0]);
        let grad_back = strip_bos_eos_backward(&stripped).unwrap();
        assert_eq!(grad_back.data.nrows(), 4);
        assert_eq!(
            grad_back.data.as_slice().unwrap(),
            &[0.0, 0.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0]
        );

        // with_non_ws_tokens forward/backward
        let is_space = [false, true, false];
        let feats = Floats2d::from_vec(2, 2, vec![1.0, 2.0, 5.0, 6.0]).unwrap();
        let expanded = with_non_ws_tokens_forward(&is_space, &feats).unwrap();
        assert_eq!(
            expanded.as_slice().unwrap(),
            &[1.0, 2.0, 0.0, 0.0, 5.0, 6.0]
        );
        let grad_non_ws = with_non_ws_tokens_backward(&is_space, &expanded).unwrap();
        assert_eq!(grad_non_ws, feats);
    }
}
