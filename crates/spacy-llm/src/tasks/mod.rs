//! Task cores, sharding engine, baseline tasks (`NoOp`, `Raw`), and all 9 standard domain LLM
//! task families (`NER`, `SpanCat`, `TextCat`, `Lemma`, `REL`, `EntityLinker`, `Sentiment`,
//! `Summarization`, `Translation`) (`DQ-323`, `DQ-327`, `DQ-331`–`DQ-338`).

pub mod builtin_task;
pub mod entity_linker;
pub mod lemma;
pub mod ner;
pub mod noop;
pub mod raw;
pub mod rel;
pub mod sentiment;
pub mod sharding;
pub mod span;
pub mod spancat;
pub mod summarization;
pub mod textcat;
pub mod translation;
