//! Pretrained Hugging Face inference pipelines (`"hf_text_pipe"`, `"hf_token_pipe"`) and
//! pure-Rust classification heads (`DQ-308`–`DQ-311`).
//!
//! Adapts `explosion/spacy-huggingface-pipelines` (MIT) onto the five native encoder backbones
//! (`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`) with lock-free `&self` `Send + Sync`
//! inference and deterministic 6-item `exclude` serialization.

pub mod heads;
pub mod text_classification;
pub mod token_classification;

pub use heads::{LabelConfig, ProblemType, SequenceClassificationModel, TokenClassificationModel};
pub use text_classification::{
    DEFAULT_HF_REVISION, HFTextClassificationPipe, ScoreMode, TextCatAnnotate,
    hf_text_pipe_factory_meta,
};
pub use token_classification::{
    AggregationStrategy, DEFAULT_TOKEN_STRIDE, HFTokenClassificationPipe, PredictedTokenSpan,
    SubwordPrediction, TokenCatAnnotate, aggregate_subword_predictions, hf_token_pipe_factory_meta,
    parse_alignment_mode,
};
