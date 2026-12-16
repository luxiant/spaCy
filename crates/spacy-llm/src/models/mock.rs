//! Deterministic offline mock backend with thread-safe prompt recording (`DQ-325`).

use std::any::Any;
use std::fmt;
use std::sync::{Arc, Mutex};

use spacy_infra::error::Result;

use crate::error::internal_err;
use crate::ty::{LlmBackend, PromptInput};

// DD:DQ-325 — Provide offline MockBackend in the default build with Mutex-protected prompt history and lock-poisoning propagation.

type MockQueryFn = dyn Fn(&[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> + Send + Sync;

enum MockStrategy {
    Fixed(String),
    Sequence(Vec<String>),
    Func(Arc<MockQueryFn>),
}

/// Deterministic offline [`LlmBackend`] for tests and local prototyping.
///
/// Records every batch passed to [`LlmBackend::query`] behind an independent [`Mutex`],
/// propagating lock poisoning as [`spacy_infra::error::SpacyError::Internal`].
pub struct MockBackend {
    name: String,
    context_length: Option<usize>,
    strategy: MockStrategy,
    seq_cursor: Mutex<usize>,
    history: Mutex<Vec<Vec<Vec<PromptInput>>>>,
}

impl fmt::Debug for MockBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockBackend")
            .field("name", &self.name)
            .field("context_length", &self.context_length)
            .finish_non_exhaustive()
    }
}

impl MockBackend {
    /// Create a [`MockBackend`] returning the same `response` for every prompt shard.
    #[must_use]
    pub fn fixed(response: impl Into<String>) -> Self {
        Self {
            name: String::from("spacy.Mock.v1"),
            context_length: None,
            strategy: MockStrategy::Fixed(response.into()),
            seq_cursor: Mutex::new(0),
            history: Mutex::new(Vec::new()),
        }
    }

    /// Create a [`MockBackend`] cycling deterministically through `responses` per prompt shard.
    ///
    /// If `responses` is empty, an empty string is returned for each shard.
    #[must_use]
    pub fn from_responses(responses: Vec<String>) -> Self {
        Self {
            name: String::from("spacy.Mock.v1"),
            context_length: None,
            strategy: MockStrategy::Sequence(responses),
            seq_cursor: Mutex::new(0),
            history: Mutex::new(Vec::new()),
        }
    }

    /// Create a [`MockBackend`] backed by a custom Rust closure.
    #[must_use]
    pub fn from_fn<F>(func: F) -> Self
    where
        F: Fn(&[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> + Send + Sync + 'static,
    {
        Self {
            name: String::from("spacy.Mock.v1"),
            context_length: None,
            strategy: MockStrategy::Func(Arc::new(func)),
            seq_cursor: Mutex::new(0),
            history: Mutex::new(Vec::new()),
        }
    }

    /// Override the backend identifier reported by [`LlmBackend::name`].
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Configure an explicit model context length to exercise sharding offline.
    #[must_use]
    pub fn with_context_length(mut self, context_length: Option<usize>) -> Self {
        self.context_length = context_length;
        self
    }

    /// Return a cloned snapshot of all prompt batches recorded by [`LlmBackend::query`].
    pub fn recorded_prompts(&self) -> Result<Vec<Vec<Vec<PromptInput>>>> {
        let guard = self
            .history
            .lock()
            .map_err(|_| internal_err("MockBackend history mutex poisoned"))?;
        Ok(guard.clone())
    }

    /// Clear all recorded prompt history.
    pub fn clear_history(&self) -> Result<()> {
        let mut guard = self
            .history
            .lock()
            .map_err(|_| internal_err("MockBackend history mutex poisoned"))?;
        guard.clear();
        Ok(())
    }
}

impl LlmBackend for MockBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> Option<usize> {
        self.context_length
    }

    fn query(&self, prompts: &[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> {
        {
            let mut guard = self
                .history
                .lock()
                .map_err(|_| internal_err("MockBackend history mutex poisoned"))?;
            guard.push(prompts.to_vec());
        }

        match &self.strategy {
            MockStrategy::Fixed(reply) => Ok(prompts
                .iter()
                .map(|doc_prompts| vec![reply.clone(); doc_prompts.len()])
                .collect()),
            MockStrategy::Sequence(items) => {
                let mut cursor = self
                    .seq_cursor
                    .lock()
                    .map_err(|_| internal_err("MockBackend cursor mutex poisoned"))?;
                let mut out = Vec::with_capacity(prompts.len());
                for doc_prompts in prompts {
                    let mut doc_out = Vec::with_capacity(doc_prompts.len());
                    for _ in doc_prompts {
                        if items.is_empty() {
                            doc_out.push(String::new());
                        } else {
                            let idx = *cursor % items.len();
                            *cursor = cursor.wrapping_add(1);
                            doc_out.push(items[idx].clone());
                        }
                    }
                    out.push(doc_out);
                }
                Ok(out)
            }
            MockStrategy::Func(func) => func(prompts),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_backend_records_prompts_and_cycles_responses() {
        let backend = MockBackend::from_responses(vec![String::from("A"), String::from("B")]);
        let batch = vec![
            vec![PromptInput::text("p1")],
            vec![PromptInput::text("p2"), PromptInput::text("p3")],
        ];
        let res = backend.query(&batch).unwrap();
        assert_eq!(res, vec![vec!["A"], vec!["B", "A"]]);
        assert_eq!(backend.recorded_prompts().unwrap().len(), 1);
        backend.clear_history().unwrap();
        assert!(backend.recorded_prompts().unwrap().is_empty());
    }
}
