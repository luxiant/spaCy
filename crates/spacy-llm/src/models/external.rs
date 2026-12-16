//! Rust-idiomatic external backend adapters ([`ClosureBackend`], [`ExternalBackendAdapter`]) and
//! explicit rejection helpers for unsupported Python-only wrappers (`spacy.CallLangChain.v1`,
//! `langchain.*.v1`) (`DQ-325`).

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::error::config_err;
use crate::ty::{LlmBackend, PromptInput};

// DD:DQ-325 — Provide ClosureBackend and ExternalBackendAdapter while explicitly rejecting Python-only LangChain identifiers.

type BackendQueryFn = dyn Fn(&[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> + Send + Sync;
type PromptHookFn = dyn Fn(PromptInput) -> Result<PromptInput> + Send + Sync;
type ResponseHookFn = dyn Fn(String) -> Result<String> + Send + Sync;

/// Rust-idiomatic closure-backed [`LlmBackend`] for custom integrations.
pub struct ClosureBackend {
    name: String,
    context_length: Option<usize>,
    func: Arc<BackendQueryFn>,
}

impl fmt::Debug for ClosureBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClosureBackend")
            .field("name", &self.name)
            .field("context_length", &self.context_length)
            .finish_non_exhaustive()
    }
}

impl ClosureBackend {
    /// Construct a new [`ClosureBackend`] with the given `name` and query closure.
    pub fn new<F>(name: impl Into<String>, func: F) -> Result<Self>
    where
        F: Fn(&[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> + Send + Sync + 'static,
    {
        let backend_name = name.into();
        if backend_name.trim().is_empty() {
            return Err(config_err("ClosureBackend name must not be empty"));
        }
        Ok(Self {
            name: backend_name,
            context_length: None,
            func: Arc::new(func),
        })
    }

    /// Set an optional model context length for sharding.
    #[must_use]
    pub fn with_context_length(mut self, context_length: Option<usize>) -> Self {
        self.context_length = context_length;
        self
    }
}

impl LlmBackend for ClosureBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> Option<usize> {
        self.context_length
    }

    fn query(&self, prompts: &[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> {
        (self.func)(prompts)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Composable adapter wrapping an inner [`LlmBackend`] with optional prompt preprocessing and
/// response postprocessing hooks.
pub struct ExternalBackendAdapter {
    name: String,
    inner: Arc<dyn LlmBackend>,
    preprocess: Option<Arc<PromptHookFn>>,
    postprocess: Option<Arc<ResponseHookFn>>,
}

impl fmt::Debug for ExternalBackendAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalBackendAdapter")
            .field("name", &self.name)
            .field("inner", &self.inner.name())
            .finish_non_exhaustive()
    }
}

impl ExternalBackendAdapter {
    /// Wrap `inner` with an adapter identified by `name`.
    pub fn new(name: impl Into<String>, inner: Arc<dyn LlmBackend>) -> Result<Self> {
        let adapter_name = name.into();
        if adapter_name.trim().is_empty() {
            return Err(config_err("ExternalBackendAdapter name must not be empty"));
        }
        Ok(Self {
            name: adapter_name,
            inner,
            preprocess: None,
            postprocess: None,
        })
    }

    /// Attach a prompt preprocessing hook applied to every [`PromptInput`] before querying `inner`.
    #[must_use]
    pub fn with_preprocess<F>(mut self, hook: F) -> Self
    where
        F: Fn(PromptInput) -> Result<PromptInput> + Send + Sync + 'static,
    {
        self.preprocess = Some(Arc::new(hook));
        self
    }

    /// Attach a response postprocessing hook applied to every string returned by `inner`.
    #[must_use]
    pub fn with_postprocess<F>(mut self, hook: F) -> Self
    where
        F: Fn(String) -> Result<String> + Send + Sync + 'static,
    {
        self.postprocess = Some(Arc::new(hook));
        self
    }
}

impl LlmBackend for ExternalBackendAdapter {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> Option<usize> {
        self.inner.context_length()
    }

    fn query(&self, prompts: &[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> {
        let prepared = match &self.preprocess {
            Some(hook) => {
                let mut outer = Vec::with_capacity(prompts.len());
                for doc_prompts in prompts {
                    let mut inner_vec = Vec::with_capacity(doc_prompts.len());
                    for p in doc_prompts {
                        inner_vec.push(hook(p.clone())?);
                    }
                    outer.push(inner_vec);
                }
                outer
            }
            None => prompts.to_vec(),
        };

        let raw = self.inner.query(&prepared)?;
        match &self.postprocess {
            Some(hook) => {
                let mut outer = Vec::with_capacity(raw.len());
                for doc_resps in raw {
                    let mut inner_vec = Vec::with_capacity(doc_resps.len());
                    for r in doc_resps {
                        inner_vec.push(hook(r)?);
                    }
                    outer.push(inner_vec);
                }
                Ok(outer)
            }
            None => Ok(raw),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Return an explicit [`SpacyError::Config`] explaining that Python-only wrapper identifiers
/// (such as `spacy.CallLangChain.v1` or `langchain.*.v1`) are unsupported in pure-Rust `spacy-llm`.
#[must_use]
pub fn reject_unsupported_python_wrapper(identifier: &str) -> SpacyError {
    config_err(format!(
        "Python-only wrapper '{identifier}' is not supported in Rust spacy-llm; use ClosureBackend, ExternalBackendAdapter, or a native RestBackend/HfBackend instead"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::mock::MockBackend;

    #[test]
    fn closure_and_adapter_backends_transform_io_and_reject_python_wrappers() {
        let closure = ClosureBackend::new("custom.echo", |prompts| {
            Ok(prompts
                .iter()
                .map(|doc_p| doc_p.iter().map(PromptInput::as_plain_text).collect())
                .collect())
        })
        .unwrap();
        let adapter = ExternalBackendAdapter::new("wrapped", Arc::new(closure))
            .unwrap()
            .with_preprocess(|p| Ok(PromptInput::text(format!("[pre]{}", p.as_plain_text()))))
            .with_postprocess(|r| Ok(format!("{r}[post]")));

        let out = adapter.query(&[vec![PromptInput::text("hi")]]).unwrap();
        assert_eq!(out, vec![vec!["[pre]hi[post]"]]);

        let err = reject_unsupported_python_wrapper("spacy.CallLangChain.v1");
        assert!(matches!(err, SpacyError::Config(_)));
        let _ = MockBackend::fixed("ok");
    }
}
