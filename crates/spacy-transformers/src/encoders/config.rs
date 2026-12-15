//! Neutral configuration types and strict validation for the five supported transformer
//! encoder architectures (`DQ-295`, `DQ-296`).

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads};

// DD:DQ-295 — Define neutral EncoderArchitecture and EncoderConfig without leaking candle types.
// DD:DQ-296 — Enforce strict hyperparameter and activation validation across BERT, RoBERTa, and ALBERT families.

/// Supported transformer encoder architectures implemented natively over `candle-core`/`candle-nn` (`DQ-295`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderArchitecture {
    /// BERT encoder (0-based positions, two segment types, default `layer_norm_eps = 1e-12`).
    Bert,
    /// RoBERTa encoder (`pad_token_id + 1` position offset, single segment default, `layer_norm_eps = 1e-5`).
    Roberta,
    /// ALBERT encoder (factorized `embedding_size -> hidden_size` projection and cross-layer group weight sharing).
    Albert,
    /// XLM-RoBERTa encoder (RoBERTa family with SentencePiece Fairseq vocabulary).
    XlmRoberta,
    /// CamemBERT encoder (RoBERTa family with CamemBERT SentencePiece vocabulary).
    Camembert,
}

impl EncoderArchitecture {
    /// Parse a Hugging Face `config.json` `"model_type"` string into an [`EncoderArchitecture`].
    pub fn from_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "bert" => Ok(Self::Bert),
            "roberta" => Ok(Self::Roberta),
            "albert" => Ok(Self::Albert),
            "xlm-roberta" | "xlm_roberta" | "xlmr" => Ok(Self::XlmRoberta),
            "camembert" => Ok(Self::Camembert),
            other => Err(SpacyError::Config(format!(
                "unsupported transformer model_type '{other}' (supported: bert, roberta, albert, xlm-roberta, camembert)"
            ))),
        }
    }

    /// Return the canonical Hugging Face `model_type` identifier string.
    #[must_use]
    pub const fn model_type(self) -> &'static str {
        match self {
            Self::Bert => "bert",
            Self::Roberta => "roberta",
            Self::Albert => "albert",
            Self::XlmRoberta => "xlm-roberta",
            Self::Camembert => "camembert",
        }
    }

    /// Return `true` if this architecture belongs to the RoBERTa family (`Roberta`, `XlmRoberta`, `Camembert`).
    #[must_use]
    pub const fn is_roberta_family(self) -> bool {
        matches!(self, Self::Roberta | Self::XlmRoberta | Self::Camembert)
    }

    /// Return `true` if this architecture is ALBERT.
    #[must_use]
    pub const fn is_albert(self) -> bool {
        matches!(self, Self::Albert)
    }
}

/// Supported point-wise feed-forward activation functions (`DQ-296`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncoderActivation {
    /// Exact Gaussian Error Linear Unit (`erf` formulation, PyTorch/HF `"gelu"`).
    #[default]
    Gelu,
    /// Tanh-approximated GELU (`curated-transformers` / HF `"gelu_new"`).
    GeluNew,
    /// Fast tanh-approximated GELU (`"gelu_fast"`).
    GeluFast,
    /// Rectified Linear Unit (`"relu"`).
    Relu,
    /// Sigmoid Linear Unit (`"silu"` / `"swish"`).
    Silu,
}

impl EncoderActivation {
    /// Parse a Hugging Face `"hidden_act"` string, rejecting unsupported activations with [`SpacyError::Config`].
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gelu" => Ok(Self::Gelu),
            "gelu_new" => Ok(Self::GeluNew),
            "gelu_fast" => Ok(Self::GeluFast),
            "relu" => Ok(Self::Relu),
            "silu" | "swish" => Ok(Self::Silu),
            other => Err(SpacyError::Config(format!(
                "unsupported transformer hidden_act '{other}' (supported: gelu, gelu_new, gelu_fast, relu, silu, swish)"
            ))),
        }
    }

    /// Return the canonical Hugging Face activation string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gelu => "gelu",
            Self::GeluNew => "gelu_new",
            Self::GeluFast => "gelu_fast",
            Self::Relu => "relu",
            Self::Silu => "silu",
        }
    }
}

/// Neutral configuration describing any of the 5 supported encoder architectures (`DQ-295`, `DQ-296`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderConfig {
    /// Encoder architecture family.
    pub architecture: EncoderArchitecture,
    /// Subword vocabulary size (`> 0`).
    pub vocab_size: usize,
    /// Input embedding width (equals `hidden_size` for BERT/RoBERTa; factorized for ALBERT).
    pub embedding_size: usize,
    /// Transformer hidden representation width (`> 0`, divisible by `num_attention_heads`).
    pub hidden_size: usize,
    /// Total number of logical hidden encoder layers (`> 0`).
    pub num_hidden_layers: usize,
    /// Number of self-attention heads per layer (`> 0`).
    pub num_attention_heads: usize,
    /// Intermediate point-wise feed-forward projection width (`> 0`).
    pub intermediate_size: usize,
    /// Maximum position embedding table size (`> 0`).
    pub max_position_embeddings: usize,
    /// Maximum accepted input sequence length (`> 0`).
    pub model_max_length: usize,
    /// Token-type (segment) vocabulary size (`> 0`).
    pub type_vocab_size: usize,
    /// LayerNorm stability epsilon (`> 0.0`, finite).
    pub layer_norm_eps: f64,
    /// Embedding and feed-forward hidden dropout probability in `[0.0, 1.0)`.
    pub hidden_dropout_prob: f64,
    /// Attention probability dropout rate in `[0.0, 1.0)`.
    pub attention_probs_dropout_prob: f64,
    /// Feed-forward intermediate activation function.
    pub hidden_act: EncoderActivation,
    /// Padding token identifier (`< vocab_size`).
    pub pad_token_id: usize,
    /// ALBERT number of distinct parameter-sharing layer groups (`>= 1`, divides `num_hidden_layers`).
    pub num_hidden_groups: usize,
    /// ALBERT number of stacked sub-layers inside each group (`>= 1`).
    pub inner_group_num: usize,
    /// Whether this model includes an optional `[CLS]` pooler projection.
    pub has_pooler: bool,
}

impl EncoderConfig {
    /// Build a standard BERT configuration (`layer_norm_eps = 1e-12`, `type_vocab_size = 2`, `pad_token_id = 0`).
    #[must_use]
    pub fn bert(
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        intermediate_size: usize,
    ) -> Self {
        Self {
            architecture: EncoderArchitecture::Bert,
            vocab_size,
            embedding_size: hidden_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            max_position_embeddings: 512,
            model_max_length: 512,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            hidden_dropout_prob: 0.1,
            attention_probs_dropout_prob: 0.1,
            hidden_act: EncoderActivation::Gelu,
            pad_token_id: 0,
            num_hidden_groups: 1,
            inner_group_num: 1,
            has_pooler: false,
        }
    }

    /// Build a standard RoBERTa-family configuration (`Roberta`, `XlmRoberta`, or `Camembert`).
    #[must_use]
    pub fn roberta_family(
        architecture: EncoderArchitecture,
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        intermediate_size: usize,
    ) -> Self {
        Self {
            architecture,
            vocab_size,
            embedding_size: hidden_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            max_position_embeddings: 514,
            model_max_length: 512,
            type_vocab_size: 1,
            layer_norm_eps: 1e-5,
            hidden_dropout_prob: 0.1,
            attention_probs_dropout_prob: 0.1,
            hidden_act: EncoderActivation::Gelu,
            pad_token_id: 1,
            num_hidden_groups: 1,
            inner_group_num: 1,
            has_pooler: false,
        }
    }

    /// Build a standard ALBERT configuration (`gelu_new`, factorized `embedding_size`, cross-layer sharing).
    #[must_use]
    pub fn albert(
        vocab_size: usize,
        embedding_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        intermediate_size: usize,
    ) -> Self {
        Self {
            architecture: EncoderArchitecture::Albert,
            vocab_size,
            embedding_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            max_position_embeddings: 512,
            model_max_length: 512,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            hidden_dropout_prob: 0.0,
            attention_probs_dropout_prob: 0.0,
            hidden_act: EncoderActivation::GeluNew,
            pad_token_id: 0,
            num_hidden_groups: 1,
            inner_group_num: 1,
            has_pooler: false,
        }
    }

    /// Return the per-head attention dimension (`hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.hidden_size.checked_div(self.num_attention_heads) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Return the total number of hidden states returned by a forward pass (`num_hidden_layers + 1`,
    /// including the embedding layer at index `0`).
    #[must_use]
    pub const fn total_output_layers(&self) -> usize {
        self.num_hidden_layers + 1
    }

    /// Validate all structural and numerical invariants, rejecting invalid configurations with [`SpacyError::Config`].
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig vocab_size must be > 0",
            )));
        }
        if self.embedding_size == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig embedding_size must be > 0",
            )));
        }
        if self.hidden_size == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig hidden_size must be > 0",
            )));
        }
        if self.num_hidden_layers == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig num_hidden_layers must be > 0",
            )));
        }
        if self.num_attention_heads == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig num_attention_heads must be > 0",
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(SpacyError::Config(format!(
                "EncoderConfig hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.intermediate_size == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig intermediate_size must be > 0",
            )));
        }
        if self.max_position_embeddings == 0 || self.model_max_length == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig max_position_embeddings and model_max_length must be > 0",
            )));
        }
        if self.type_vocab_size == 0 {
            return Err(SpacyError::Config(String::from(
                "EncoderConfig type_vocab_size must be > 0",
            )));
        }
        if self.pad_token_id >= self.vocab_size {
            return Err(SpacyError::Config(format!(
                "EncoderConfig pad_token_id ({}) must be < vocab_size ({})",
                self.pad_token_id, self.vocab_size
            )));
        }
        if self.architecture.is_roberta_family()
            && self.pad_token_id + 1 >= self.max_position_embeddings
        {
            return Err(SpacyError::Config(format!(
                "RoBERTa-family EncoderConfig pad_token_id + 1 ({}) must be < max_position_embeddings ({})",
                self.pad_token_id + 1,
                self.max_position_embeddings
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(SpacyError::Config(format!(
                "EncoderConfig layer_norm_eps must be finite and > 0.0, got {}",
                self.layer_norm_eps
            )));
        }
        if !self.hidden_dropout_prob.is_finite() || !(0.0..1.0).contains(&self.hidden_dropout_prob)
        {
            return Err(SpacyError::Config(format!(
                "EncoderConfig hidden_dropout_prob must be in [0.0, 1.0), got {}",
                self.hidden_dropout_prob
            )));
        }
        if !self.attention_probs_dropout_prob.is_finite()
            || !(0.0..1.0).contains(&self.attention_probs_dropout_prob)
        {
            return Err(SpacyError::Config(format!(
                "EncoderConfig attention_probs_dropout_prob must be in [0.0, 1.0), got {}",
                self.attention_probs_dropout_prob
            )));
        }
        if self.architecture.is_albert() {
            if self.num_hidden_groups == 0 || self.inner_group_num == 0 {
                return Err(SpacyError::Config(String::from(
                    "ALBERT EncoderConfig requires num_hidden_groups > 0 and inner_group_num > 0",
                )));
            }
            if !self
                .num_hidden_layers
                .is_multiple_of(self.num_hidden_groups)
            {
                return Err(SpacyError::Config(format!(
                    "ALBERT num_hidden_layers ({}) must be divisible by num_hidden_groups ({})",
                    self.num_hidden_layers, self.num_hidden_groups
                )));
            }
        } else if self.embedding_size != self.hidden_size {
            return Err(SpacyError::Config(format!(
                "non-ALBERT architecture '{}' requires embedding_size ({}) == hidden_size ({})",
                self.architecture.model_type(),
                self.embedding_size,
                self.hidden_size
            )));
        }
        Ok(())
    }

    /// Serialize to a deterministic Hugging Face `config.json` string.
    pub fn to_hf_json(&self) -> Result<String> {
        self.validate()?;
        let wire = HfConfigWire {
            model_type: Some(self.architecture.model_type().to_string()),
            vocab_size: Some(self.vocab_size),
            embedding_size: if self.architecture.is_albert() {
                Some(self.embedding_size)
            } else {
                None
            },
            hidden_size: Some(self.hidden_size),
            num_hidden_layers: Some(self.num_hidden_layers),
            num_attention_heads: Some(self.num_attention_heads),
            intermediate_size: Some(self.intermediate_size),
            max_position_embeddings: Some(self.max_position_embeddings),
            model_max_length: Some(self.model_max_length),
            type_vocab_size: Some(self.type_vocab_size),
            layer_norm_eps: Some(self.layer_norm_eps),
            hidden_dropout_prob: Some(self.hidden_dropout_prob),
            attention_probs_dropout_prob: Some(self.attention_probs_dropout_prob),
            hidden_act: Some(self.hidden_act.as_str().to_string()),
            pad_token_id: Some(self.pad_token_id),
            num_hidden_groups: if self.architecture.is_albert() {
                Some(self.num_hidden_groups)
            } else {
                None
            },
            inner_group_num: if self.architecture.is_albert() {
                Some(self.inner_group_num)
            } else {
                None
            },
        };
        json_dumps(&wire)
    }

    /// Parse a Hugging Face `config.json` string into a strictly validated [`EncoderConfig`].
    pub fn from_hf_json(json_str: &str) -> Result<Self> {
        let wire: HfConfigWire = json_loads(json_str)?;
        let model_type = wire.model_type.as_deref().ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required string field 'model_type'",
            ))
        })?;
        let architecture = EncoderArchitecture::from_model_type(model_type)?;

        let vocab_size = wire.vocab_size.ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required integer field 'vocab_size'",
            ))
        })?;
        let hidden_size = wire.hidden_size.ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required integer field 'hidden_size'",
            ))
        })?;
        let num_hidden_layers = wire.num_hidden_layers.ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required integer field 'num_hidden_layers'",
            ))
        })?;
        let num_attention_heads = wire.num_attention_heads.ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required integer field 'num_attention_heads'",
            ))
        })?;
        let intermediate_size = wire.intermediate_size.ok_or_else(|| {
            SpacyError::Config(String::from(
                "Hugging Face config.json missing required integer field 'intermediate_size'",
            ))
        })?;

        let embedding_size = if architecture.is_albert() {
            wire.embedding_size.unwrap_or(128)
        } else {
            hidden_size
        };

        let default_max_pos = if architecture.is_roberta_family() {
            514
        } else {
            512
        };
        let max_position_embeddings = wire.max_position_embeddings.unwrap_or(default_max_pos);

        let default_pad = usize::from(architecture.is_roberta_family());
        let pad_token_id = wire.pad_token_id.unwrap_or(default_pad);

        let default_model_max_len = if architecture.is_roberta_family() {
            max_position_embeddings.saturating_sub(pad_token_id + 1)
        } else {
            max_position_embeddings
        };
        let model_max_length = wire.model_max_length.unwrap_or(default_model_max_len);

        let default_type_vocab = if architecture.is_roberta_family() {
            1
        } else {
            2
        };
        let type_vocab_size = wire.type_vocab_size.unwrap_or(default_type_vocab);

        let default_eps = if architecture.is_roberta_family() {
            1e-5
        } else {
            1e-12
        };
        let layer_norm_eps = wire.layer_norm_eps.unwrap_or(default_eps);

        let default_drop = if architecture.is_albert() { 0.0 } else { 0.1 };
        let hidden_dropout_prob = wire.hidden_dropout_prob.unwrap_or(default_drop);
        let attention_probs_dropout_prob =
            wire.attention_probs_dropout_prob.unwrap_or(default_drop);

        let default_act = if architecture.is_albert() {
            "gelu_new"
        } else {
            "gelu"
        };
        let hidden_act =
            EncoderActivation::from_name(wire.hidden_act.as_deref().unwrap_or(default_act))?;

        let num_hidden_groups = wire.num_hidden_groups.unwrap_or(1);
        let inner_group_num = wire.inner_group_num.unwrap_or(1);

        let cfg = Self {
            architecture,
            vocab_size,
            embedding_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            max_position_embeddings,
            model_max_length,
            type_vocab_size,
            layer_norm_eps,
            hidden_dropout_prob,
            attention_probs_dropout_prob,
            hidden_act,
            pad_token_id,
            num_hidden_groups,
            inner_group_num,
            has_pooler: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct HfConfigWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vocab_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    embedding_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hidden_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    num_hidden_layers: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    num_attention_heads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intermediate_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_position_embeddings: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_max_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    type_vocab_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer_norm_eps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hidden_dropout_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    attention_probs_dropout_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hidden_act: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pad_token_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    num_hidden_groups: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inner_group_num: Option<usize>,
}
