//! Subcommand implementations for `spacy-cli` (16 subcommands) (`DQ-221`~`DQ-226`).

pub mod apply;
pub mod archive;
pub mod assemble;
pub mod benchmark_speed;
pub mod convert;
pub mod debug_config;
pub mod debug_data;
pub mod debug_model;
pub mod download;
pub mod evaluate;
pub mod find_threshold;
pub(crate) mod http;
pub mod info;
pub mod init_config;
pub mod package;
pub mod pretrain;
pub mod train;
