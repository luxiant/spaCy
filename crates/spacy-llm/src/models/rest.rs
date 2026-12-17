//! REST LLM backend abstraction, synchronous `ureq` transport (`#[cfg(feature = "rest")]`),
//! retry policy, and adapters for all 46 upstream `models/rest/` `@llm_models` identifiers.

use std::any::Any;
use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads};

use crate::diag::warn_llm;
use crate::error::{config_err, invalid_input_err};
use crate::ty::{LlmBackend, PromptInput};

// DD:DQ-3 — Isolate ureq types and errors strictly behind HttpTransport and UreqHttpTransport.
// DD:DQ-318 — Reuse workspace synchronous ureq (rustls, gzip) under the optional rest feature.
// DD:DQ-325 — Implement feature-independent HttpTransport, retry/strict semantics, and all 6 upstream REST provider modules (46 @llm_models identifiers).

/// Default strict-mode setting matching upstream `REST.DEFAULT_STRICT`.
pub const DEFAULT_REST_STRICT: bool = true;
/// Default maximum retry attempts matching upstream `REST.DEFAULT_MAX_TRIES`.
pub const DEFAULT_REST_MAX_TRIES: usize = 5;
/// Default initial retry backoff interval in seconds matching upstream `REST.DEFAULT_INTERVAL`.
pub const DEFAULT_REST_INTERVAL: f64 = 1.0;
/// Default per-request timeout in seconds matching upstream `REST.DEFAULT_MAX_REQUEST_TIME`.
pub const DEFAULT_REST_MAX_REQUEST_TIME: f64 = 30.0;
/// Default Anthropic API version header value matching upstream `spacy-llm` v0.7.4.
pub const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";
/// Default Azure OpenAI API version query parameter matching upstream `spacy-llm` v0.7.4.
pub const DEFAULT_AZURE_API_VERSION: &str = "2023-05-15";

const OPENAI_CHAT_ENDPOINT: &str = "https://api.openai.com/v1/chat/completions";
const OPENAI_COMPLETIONS_ENDPOINT: &str = "https://api.openai.com/v1/completions";
const OPENAI_MODELS_ENDPOINT: &str = "https://api.openai.com/v1/models";
const ANTHROPIC_COMPLETIONS_ENDPOINT: &str = "https://api.anthropic.com/v1/complete";
const COHERE_COMPLETIONS_ENDPOINT: &str = "https://api.cohere.ai/v1/generate";
const PALM_TEXT_ENDPOINT: &str =
    "https://generativelanguage.googleapis.com/v1beta3/models/{model}:generateText?key={api_key}";
const PALM_MSG_ENDPOINT: &str = "https://generativelanguage.googleapis.com/v1beta3/models/{model}:generateMessage?key={api_key}";

#[cfg(feature = "rest")]
const MAX_REST_RESPONSE_BYTES: u64 = 64 * 1024 * 1024;

/// HTTP method used by [`HttpRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    /// HTTP GET.
    Get,
    /// HTTP POST.
    Post,
}

/// Feature-independent HTTP request descriptor passed to [`HttpTransport::send`].
#[derive(Debug, Clone, PartialEq)]
pub struct HttpRequest {
    /// HTTP method (`GET` or `POST`).
    pub method: HttpMethod,
    /// Target URL.
    pub url: String,
    /// Deterministically ordered HTTP headers.
    pub headers: BTreeMap<String, String>,
    /// Optional raw UTF-8/JSON request body bytes.
    pub body: Option<Vec<u8>>,
    /// Per-request timeout in seconds.
    pub timeout_secs: f64,
}

/// Feature-independent HTTP response returned by [`HttpTransport::send`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code (for example `200`, `429`, `500`).
    pub status: u16,
    /// Raw response body bytes.
    pub body: Vec<u8>,
}

/// Object-safe synchronous HTTP transport protocol isolating HTTP clients from the public API.
pub trait HttpTransport: Send + Sync {
    /// Send `request` synchronously and return the raw [`HttpResponse`].
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse>;
}

/// Synchronous production HTTP transport backed by `ureq` (`rustls` + `gzip`) under `--features rest`.
///
/// # Examples
///
/// ```rust
/// use spacy_llm::UreqHttpTransport;
///
/// let transport = UreqHttpTransport;
/// assert!(format!("{transport:?}").contains("UreqHttpTransport"));
/// ```
#[cfg(feature = "rest")]
pub struct UreqHttpTransport;

#[cfg(feature = "rest")]
impl fmt::Debug for UreqHttpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("UreqHttpTransport")
    }
}

#[cfg(feature = "rest")]
impl UreqHttpTransport {
    /// Construct a new [`UreqHttpTransport`].
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

#[cfg(feature = "rest")]
impl Default for UreqHttpTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "rest")]
impl HttpTransport for UreqHttpTransport {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse> {
        let timeout = Duration::from_secs_f64(request.timeout_secs.max(0.001));
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(timeout))
            .build()
            .new_agent();

        let response = match request.method {
            HttpMethod::Get => {
                let mut req = agent.get(&request.url);
                for (k, v) in &request.headers {
                    req = req.header(k, v);
                }
                req.call().map_err(map_ureq_error)?
            }
            HttpMethod::Post => {
                let mut req = agent.post(&request.url);
                for (k, v) in &request.headers {
                    req = req.header(k, v);
                }
                let body_bytes = request.body.as_deref().unwrap_or(&[]);
                req.send(body_bytes).map_err(map_ureq_error)?
            }
        };

        let status = response.status().as_u16();
        let body = response
            .into_body()
            .with_config()
            .limit(MAX_REST_RESPONSE_BYTES)
            .read_to_vec()
            .map_err(|err| {
                invalid_input_err(format!(
                    "failed to read HTTP response body from '{}': {err}",
                    request.url
                ))
            })?;
        Ok(HttpResponse { status, body })
    }
}

#[cfg(feature = "rest")]
fn map_ureq_error(err: ureq::Error) -> SpacyError {
    match err {
        ureq::Error::Timeout(kind) => SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("HTTP request timed out: {kind:?}"),
        )),
        ureq::Error::Io(io_err) => SpacyError::Io(io_err),
        other => invalid_input_err(format!("HTTP transport error: {other}")),
    }
}

/// Fallback transport used when `--features rest` is not enabled and no custom transport is supplied.
#[cfg(not(feature = "rest"))]
#[derive(Debug, Default)]
struct DisabledHttpTransport;

#[cfg(not(feature = "rest"))]
impl HttpTransport for DisabledHttpTransport {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse> {
        Err(config_err(format!(
            "REST HTTP transport for '{}' requires the `spacy-llm/rest` Cargo feature or a custom HttpTransport",
            request.url
        )))
    }
}

/// Supported upstream REST API provider protocols matching `spacy_llm/models/rest/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RestProvider {
    /// OpenAI `/v1/chat/completions` protocol.
    OpenAiChat,
    /// OpenAI `/v1/completions` protocol.
    OpenAiCompletions,
    /// Anthropic `/v1/complete` protocol.
    Anthropic,
    /// Cohere `/v1/generate` protocol.
    Cohere,
    /// Google PaLM `:generateText` protocol.
    PaLmText,
    /// Google PaLM `:generateMessage` protocol.
    PaLmChat,
    /// Azure OpenAI chat completions protocol.
    AzureOpenAiChat,
    /// Azure OpenAI legacy completions protocol.
    AzureOpenAiCompletions,
    /// Upstream `spacy.NoOp.v1` REST no-op test model (returns `""` without network calls).
    NoOp,
}

impl RestProvider {
    /// Return the environment variable name holding the provider API key, if any.
    #[must_use]
    pub const fn api_key_env_var(self) -> Option<&'static str> {
        match self {
            Self::OpenAiChat | Self::OpenAiCompletions => Some("OPENAI_API_KEY"),
            Self::Anthropic => Some("ANTHROPIC_API_KEY"),
            Self::Cohere => Some("CO_API_KEY"),
            Self::PaLmText | Self::PaLmChat => Some("PALM_API_KEY"),
            Self::AzureOpenAiChat | Self::AzureOpenAiCompletions => Some("AZURE_OPENAI_KEY"),
            Self::NoOp => None,
        }
    }

    /// Return the default endpoint URL for this provider.
    #[must_use]
    pub const fn default_endpoint(self) -> &'static str {
        match self {
            Self::OpenAiChat => OPENAI_CHAT_ENDPOINT,
            Self::OpenAiCompletions => OPENAI_COMPLETIONS_ENDPOINT,
            Self::Anthropic => ANTHROPIC_COMPLETIONS_ENDPOINT,
            Self::Cohere => COHERE_COMPLETIONS_ENDPOINT,
            Self::PaLmText => PALM_TEXT_ENDPOINT,
            Self::PaLmChat => PALM_MSG_ENDPOINT,
            Self::AzureOpenAiChat | Self::AzureOpenAiCompletions => "",
            Self::NoOp => "NoOp",
        }
    }
}

/// Specification entry for one of the 46 upstream `@llm_models` REST registrations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestModelSpec {
    /// Registered `@llm_models` identifier (for example `"spacy.GPT-4.v3"`).
    pub registry_id: &'static str,
    /// Provider wire protocol.
    pub provider: RestProvider,
    /// Default model name passed to the provider API.
    pub default_model: &'static str,
    /// Default context length in tokens when known.
    pub default_context_length: Option<usize>,
}

/// Complete table of all 46 upstream `spacy_llm/models/rest/` `@llm_models` identifiers
/// (`openai` 25, `anthropic` 14, `cohere` 2, `palm` 2, `azure` 2, `noop` 1).
pub const REST_MODEL_SPECS: &[RestModelSpec] = &[
    // OpenAI (25)
    RestModelSpec {
        registry_id: "spacy.GPT-4.v3",
        provider: RestProvider::OpenAiChat,
        default_model: "gpt-4",
        default_context_length: Some(8192),
    },
    RestModelSpec {
        registry_id: "spacy.GPT-4.v2",
        provider: RestProvider::OpenAiChat,
        default_model: "gpt-4",
        default_context_length: Some(8192),
    },
    RestModelSpec {
        registry_id: "spacy.GPT-4.v1",
        provider: RestProvider::OpenAiChat,
        default_model: "gpt-4",
        default_context_length: Some(8192),
    },
    RestModelSpec {
        registry_id: "spacy.GPT-3-5.v3",
        provider: RestProvider::OpenAiChat,
        default_model: "gpt-3.5-turbo",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.GPT-3-5.v2",
        provider: RestProvider::OpenAiChat,
        default_model: "gpt-3.5-turbo",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.GPT-3-5.v1",
        provider: RestProvider::OpenAiChat,
        default_model: "gpt-3.5-turbo",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Davinci.v3",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-davinci-003",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Davinci.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-davinci-003",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Davinci.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-davinci-003",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.Code-Davinci.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "code-davinci-002",
        default_context_length: Some(8001),
    },
    RestModelSpec {
        registry_id: "spacy.Code-Davinci.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "code-davinci-002",
        default_context_length: Some(8001),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Curie.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-curie-001",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Curie.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-curie-001",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Babbage.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-babbage-001",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Babbage.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-babbage-001",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Ada.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-ada-001",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Text-Ada.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "text-ada-001",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Davinci.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "davinci",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Davinci.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "davinci",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Curie.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "curie",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Curie.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "curie",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Babbage.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "babbage",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Babbage.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "babbage",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Ada.v2",
        provider: RestProvider::OpenAiCompletions,
        default_model: "ada",
        default_context_length: Some(2049),
    },
    RestModelSpec {
        registry_id: "spacy.Ada.v1",
        provider: RestProvider::OpenAiCompletions,
        default_model: "ada",
        default_context_length: Some(2049),
    },
    // Anthropic (14)
    RestModelSpec {
        registry_id: "spacy.Claude-2.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-2",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-2.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-2",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-1",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-1",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-instant-1.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-instant-1",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-instant-1.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-instant-1",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-instant-1-1.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-instant-1.1",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-instant-1-1.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-instant-1.1",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1-0.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-1.0",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1-0.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-1.0",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1-2.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-1.2",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1-2.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-1.2",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1-3.v2",
        provider: RestProvider::Anthropic,
        default_model: "claude-1.3",
        default_context_length: Some(100_000),
    },
    RestModelSpec {
        registry_id: "spacy.Claude-1-3.v1",
        provider: RestProvider::Anthropic,
        default_model: "claude-1.3",
        default_context_length: Some(100_000),
    },
    // Cohere (2)
    RestModelSpec {
        registry_id: "spacy.Command.v2",
        provider: RestProvider::Cohere,
        default_model: "command",
        default_context_length: Some(4096),
    },
    RestModelSpec {
        registry_id: "spacy.Command.v1",
        provider: RestProvider::Cohere,
        default_model: "command",
        default_context_length: Some(4096),
    },
    // PaLM (2)
    RestModelSpec {
        registry_id: "spacy.PaLM.v2",
        provider: RestProvider::PaLmText,
        default_model: "text-bison-001",
        default_context_length: Some(8192),
    },
    RestModelSpec {
        registry_id: "spacy.PaLM.v1",
        provider: RestProvider::PaLmText,
        default_model: "text-bison-001",
        default_context_length: Some(8192),
    },
    // Azure OpenAI (2)
    RestModelSpec {
        registry_id: "spacy.Azure.v2",
        provider: RestProvider::AzureOpenAiCompletions,
        default_model: "gpt-3.5-turbo-instruct",
        default_context_length: Some(4097),
    },
    RestModelSpec {
        registry_id: "spacy.Azure.v1",
        provider: RestProvider::AzureOpenAiCompletions,
        default_model: "gpt-3.5-turbo-instruct",
        default_context_length: Some(4097),
    },
    // NoOp (1)
    RestModelSpec {
        registry_id: "spacy.NoOp.v1",
        provider: RestProvider::NoOp,
        default_model: "NoOp",
        default_context_length: Some(usize::MAX),
    },
];

/// Look up a built-in [`RestModelSpec`] by its `@llm_models` registry identifier.
#[must_use]
pub fn lookup_rest_model_spec(registry_id: &str) -> Option<&'static RestModelSpec> {
    REST_MODEL_SPECS
        .iter()
        .find(|spec| spec.registry_id == registry_id)
}

/// Look up the upstream-specified default context length (in tokens) for a known model name.
#[must_use]
pub fn known_rest_context_length(model_name: &str) -> Option<usize> {
    match model_name {
        "gpt-4" | "gpt-4-0314" => Some(8192),
        "gpt-4-32k" | "gpt-4-32k-0314" => Some(32_768),
        "gpt-3.5-turbo"
        | "gpt-3.5-turbo-0613"
        | "gpt-3.5-turbo-instruct"
        | "text-davinci-002"
        | "text-davinci-003" => Some(4097),
        "gpt-3.5-turbo-16k" | "gpt-3.5-turbo-0613-16k" => Some(16_385),
        "code-davinci-002" => Some(8001),
        "text-curie-001" | "text-babbage-001" | "text-ada-001" | "davinci" | "curie"
        | "babbage" | "ada" => Some(2049),
        "claude-2"
        | "claude-2-100k"
        | "claude-1"
        | "claude-1-100k"
        | "claude-instant-1"
        | "claude-instant-1-100k"
        | "claude-instant-1.1"
        | "claude-instant-1.1-100k"
        | "claude-1.3"
        | "claude-1.3-100k"
        | "claude-1.0"
        | "claude-1.2" => Some(100_000),
        "command" | "command-light" | "command-light-nightly" | "command-nightly" => Some(4096),
        "text-bison-001" | "chat-bison-001" => Some(8192),
        "NoOp" => Some(usize::MAX),
        _ => None,
    }
}

/// Configuration for [`RestBackend`].
///
/// Credentials (`api_key`) are never persisted by `LLMWrapper` serialization.
#[derive(Debug, Clone, PartialEq)]
pub struct RestConfig {
    /// Upstream provider protocol.
    pub provider: RestProvider,
    /// Model identifier (for example `"gpt-4"`, `"claude-2"`, `"command"`, `"text-bison-001"`).
    pub model: String,
    /// Endpoint URL (or Azure base URL). Defaults to [`RestProvider::default_endpoint`].
    pub endpoint: String,
    /// Explicit API key; when `None`, resolved from [`RestProvider::api_key_env_var`].
    pub api_key: Option<String>,
    /// Optional OpenAI organization ID (`OPENAI_API_ORG`).
    pub api_org: Option<String>,
    /// Azure OpenAI deployment name (required when `provider` is Azure and `endpoint` is a base URL).
    pub deployment_name: Option<String>,
    /// Azure OpenAI `api-version` query parameter (defaults to `"2023-05-15"`).
    pub api_version: Option<String>,
    /// Extra custom HTTP headers merged into requests.
    pub headers: BTreeMap<String, String>,
    /// Maximum retry attempts (`>= 1`, default `5`).
    pub max_tries: usize,
    /// Initial retry backoff interval in seconds (`> 0.0`, default `1.0`).
    pub interval: f64,
    /// Per-request timeout in seconds (`> 0.0`, default `30.0`).
    pub max_request_time: f64,
    /// When `true`, missing keys, non-2xx HTTP statuses, and schema errors fail explicitly.
    pub strict: bool,
    /// Optional explicit context length overriding [`known_rest_context_length`].
    pub context_length: Option<usize>,
    /// Provider-specific JSON parameters merged into the request body (for example `temperature`).
    pub config: BTreeMap<String, ExtValue>,
}

impl RestConfig {
    /// Construct a [`RestConfig`] for `provider` and `model` with upstream defaults.
    #[must_use]
    pub fn new(provider: RestProvider, model: impl Into<String>) -> Self {
        let model_str = model.into();
        let ctx = known_rest_context_length(&model_str);
        Self {
            provider,
            model: model_str,
            endpoint: provider.default_endpoint().to_string(),
            api_key: None,
            api_org: None,
            deployment_name: None,
            api_version: None,
            headers: BTreeMap::new(),
            max_tries: DEFAULT_REST_MAX_TRIES,
            interval: DEFAULT_REST_INTERVAL,
            max_request_time: DEFAULT_REST_MAX_REQUEST_TIME,
            strict: DEFAULT_REST_STRICT,
            context_length: ctx,
            config: BTreeMap::new(),
        }
    }

    /// Construct a [`RestConfig`] from one of the 46 built-in [`RestModelSpec`] entries.
    #[must_use]
    pub fn from_spec(spec: &RestModelSpec) -> Self {
        let mut cfg = Self::new(spec.provider, spec.default_model);
        cfg.context_length = spec.default_context_length;
        cfg
    }

    /// Validate structural invariants (`max_tries >= 1`, `interval > 0`, `max_request_time > 0`).
    pub fn validate(&self) -> Result<()> {
        if self.model.trim().is_empty() {
            return Err(config_err("REST model name must not be empty"));
        }
        if self.max_tries < 1 {
            return Err(config_err("REST max_tries must be >= 1"));
        }
        if !self.interval.is_finite() || self.interval <= 0.0 {
            return Err(config_err(format!(
                "REST interval must be finite and > 0.0, got {}",
                self.interval
            )));
        }
        if !self.max_request_time.is_finite() || self.max_request_time <= 0.0 {
            return Err(config_err(format!(
                "REST max_request_time must be finite and > 0.0, got {}",
                self.max_request_time
            )));
        }
        if self.provider != RestProvider::NoOp && self.endpoint.trim().is_empty() {
            return Err(config_err("REST endpoint URL must not be empty"));
        }
        Ok(())
    }

    fn resolve_api_key(&self) -> Result<String> {
        if self.provider == RestProvider::NoOp {
            return Ok(String::new());
        }
        if let Some(ref key) = self.api_key
            && !key.trim().is_empty()
        {
            return Ok(key.clone());
        }
        if let Some(env_var) = self.provider.api_key_env_var()
            && let Ok(val) = env::var(env_var)
            && !val.trim().is_empty()
        {
            return Ok(val);
        }
        if self.strict {
            let env_hint = self.provider.api_key_env_var().unwrap_or("API_KEY");
            return Err(config_err(format!(
                "missing API key for REST provider {:?}; provide `api_key` or set environment variable '{env_hint}'",
                self.provider
            )));
        }
        warn_llm(
            "rest",
            "API key missing while strict=false; proceeding with empty credential header",
        );
        Ok(String::new())
    }
}

/// Synchronous REST [`LlmBackend`] supporting all 6 upstream provider modules and pluggable
/// [`HttpTransport`] for deterministic offline testing.
pub struct RestBackend {
    backend_name: String,
    config: RestConfig,
    transport: Arc<dyn HttpTransport>,
}

impl fmt::Debug for RestBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RestBackend")
            .field("backend_name", &self.backend_name)
            .field("provider", &self.config.provider)
            .field("model", &self.config.model)
            .field("strict", &self.config.strict)
            .finish_non_exhaustive()
    }
}

impl RestBackend {
    /// Create a [`RestBackend`] using the default transport (`UreqHttpTransport` when `--features rest`
    /// is enabled, or an explicit erroring transport otherwise).
    ///
    /// Does not perform implicit network calls during construction; call [`Self::verify_auth`]
    /// explicitly when pre-flight authentication checks are desired.
    pub fn new(config: RestConfig) -> Result<Self> {
        #[cfg(feature = "rest")]
        let transport: Arc<dyn HttpTransport> = Arc::new(UreqHttpTransport::new());
        #[cfg(not(feature = "rest"))]
        let transport: Arc<dyn HttpTransport> = Arc::new(DisabledHttpTransport);
        Self::with_transport(config, transport)
    }

    /// Create a [`RestBackend`] with an explicit [`HttpTransport`] implementation.
    pub fn with_transport(config: RestConfig, transport: Arc<dyn HttpTransport>) -> Result<Self> {
        config.validate()?;
        let backend_name = format!("rest:{:?}:{}", config.provider, config.model);
        Ok(Self {
            backend_name,
            config,
            transport,
        })
    }

    /// Override the backend identifier reported by [`LlmBackend::name`].
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.backend_name = name.into();
        self
    }

    /// Access the immutable [`RestConfig`].
    #[must_use]
    pub fn config(&self) -> &RestConfig {
        &self.config
    }

    /// Explicitly verify credentials and connectivity against the configured provider endpoint.
    pub fn verify_auth(&self) -> Result<()> {
        if self.config.provider == RestProvider::NoOp {
            return Ok(());
        }
        let api_key = self.config.resolve_api_key()?;
        match self.config.provider {
            RestProvider::OpenAiChat | RestProvider::OpenAiCompletions => {
                let mut headers = self.build_headers(&api_key);
                headers.remove("Content-Type");
                let req = HttpRequest {
                    method: HttpMethod::Get,
                    url: String::from(OPENAI_MODELS_ENDPOINT),
                    headers,
                    body: None,
                    timeout_secs: self.config.max_request_time,
                };
                let resp = self.send_with_retry(&req)?;
                if !(200..300).contains(&resp.status) {
                    return Err(invalid_input_err(format!(
                        "OpenAI authentication check failed with HTTP {}",
                        resp.status
                    )));
                }
                Ok(())
            }
            _ => {
                let probe = vec![vec![PromptInput::text("test")]];
                let _responses = self.query(&probe)?;
                Ok(())
            }
        }
    }

    fn build_headers(&self, api_key: &str) -> BTreeMap<String, String> {
        let mut headers = BTreeMap::new();
        headers.insert(
            String::from("Content-Type"),
            String::from("application/json"),
        );
        match self.config.provider {
            RestProvider::OpenAiChat | RestProvider::OpenAiCompletions => {
                headers.insert(String::from("Authorization"), format!("Bearer {api_key}"));
                let org = self.config.api_org.clone().or_else(|| {
                    env::var("OPENAI_API_ORG")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                });
                if let Some(org_val) = org {
                    headers.insert(String::from("OpenAI-Organization"), org_val);
                }
            }
            RestProvider::Anthropic => {
                headers.insert(String::from("X-API-Key"), api_key.to_string());
                let version = match self.config.config.get("anthropic-version") {
                    Some(ExtValue::String(s)) => s.clone(),
                    _ => String::from(DEFAULT_ANTHROPIC_VERSION),
                };
                headers.insert(String::from("anthropic-version"), version);
            }
            RestProvider::Cohere => {
                headers.insert(String::from("Authorization"), format!("Bearer {api_key}"));
                headers.insert(String::from("Accept"), String::from("application/json"));
            }
            RestProvider::PaLmText | RestProvider::PaLmChat => {
                headers.insert(String::from("Accept"), String::from("application/json"));
            }
            RestProvider::AzureOpenAiChat | RestProvider::AzureOpenAiCompletions => {
                headers.insert(String::from("api-key"), api_key.to_string());
            }
            RestProvider::NoOp => {}
        }
        for (k, v) in &self.config.headers {
            headers.insert(k.clone(), v.clone());
        }
        headers
    }

    fn resolved_url(&self, api_key: &str) -> Result<String> {
        match self.config.provider {
            RestProvider::PaLmText | RestProvider::PaLmChat => Ok(self
                .config
                .endpoint
                .replace("{model}", &self.config.model)
                .replace("{api_key}", api_key)),
            RestProvider::AzureOpenAiChat | RestProvider::AzureOpenAiCompletions => {
                let api_ver = self
                    .config
                    .api_version
                    .as_deref()
                    .unwrap_or(DEFAULT_AZURE_API_VERSION);
                if self.config.endpoint.contains("/completions") {
                    if self.config.endpoint.contains("api-version=") {
                        Ok(self.config.endpoint.clone())
                    } else {
                        let sep = if self.config.endpoint.contains('?') {
                            '&'
                        } else {
                            '?'
                        };
                        Ok(format!(
                            "{}{sep}api-version={api_ver}",
                            self.config.endpoint
                        ))
                    }
                } else {
                    let deployment = self
                        .config
                        .deployment_name
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            config_err(
                                "Azure OpenAI requires `deployment_name` when `endpoint` is a base URL",
                            )
                        })?;
                    let base = self.config.endpoint.trim_end_matches('/');
                    let suffix = match self.config.provider {
                        RestProvider::AzureOpenAiChat => "chat/completions",
                        _ => "completions",
                    };
                    Ok(format!(
                        "{base}/openai/deployments/{deployment}/{suffix}?api-version={api_ver}"
                    ))
                }
            }
            _ => Ok(self.config.endpoint.clone()),
        }
    }

    fn send_with_retry(&self, request: &HttpRequest) -> Result<HttpResponse> {
        let mut interval_secs = self.config.interval;
        let mut attempt = 0usize;

        loop {
            match self.transport.send(request) {
                Ok(resp) => {
                    if is_retryable_status(resp.status) && attempt + 1 < self.config.max_tries {
                        attempt += 1;
                        thread::sleep(Duration::from_secs_f64(interval_secs));
                        interval_secs *= 2.0;
                        continue;
                    }
                    return Ok(resp);
                }
                Err(SpacyError::Io(io_err))
                    if io_err.kind() == std::io::ErrorKind::TimedOut
                        && attempt + 1 < self.config.max_tries =>
                {
                    attempt += 1;
                    thread::sleep(Duration::from_secs_f64(interval_secs));
                    interval_secs *= 2.0;
                }
                Err(err) => return Err(err),
            }
        }
    }

    fn post_json(
        &self,
        url: &str,
        headers: &BTreeMap<String, String>,
        payload: &BTreeMap<String, ExtValue>,
    ) -> Result<ExtValue> {
        let body_str = json_dumps(&ExtValue::Map(payload.clone()))?;
        let req = HttpRequest {
            method: HttpMethod::Post,
            url: url.to_string(),
            headers: headers.clone(),
            body: Some(body_str.into_bytes()),
            timeout_secs: self.config.max_request_time,
        };
        let resp = self.send_with_retry(&req)?;
        let text = String::from_utf8(resp.body).map_err(|err| {
            invalid_input_err(format!("REST response body is not valid UTF-8: {err}"))
        })?;

        if !(200..300).contains(&resp.status) {
            return Err(invalid_input_err(format!(
                "REST API request to '{}' failed with HTTP {}: {}",
                url, resp.status, text
            )));
        }

        let parsed: ExtValue = json_loads(&text)?;
        Ok(parsed)
    }

    fn base_payload(&self) -> BTreeMap<String, ExtValue> {
        self.config.config.clone()
    }

    fn extract_provider_response(&self, resp: &ExtValue) -> Result<String> {
        let map = match resp {
            ExtValue::Map(m) => m,
            other => {
                if self.config.strict {
                    return Err(invalid_input_err(format!(
                        "expected JSON object from REST provider {:?}, got {other:?}",
                        self.config.provider
                    )));
                }
                return json_dumps(other);
            }
        };

        // Check provider-specific error/filter keys
        let err_key = match self.config.provider {
            RestProvider::Cohere => "message",
            RestProvider::PaLmText | RestProvider::PaLmChat => "filters",
            _ => "error",
        };
        if map.contains_key(err_key) {
            let serialized = json_dumps(resp)?;
            if self.config.strict {
                return Err(invalid_input_err(format!(
                    "REST provider {:?} returned error payload: {serialized}",
                    self.config.provider
                )));
            }
            return Ok(serialized);
        }

        let extracted = match self.config.provider {
            RestProvider::OpenAiChat | RestProvider::AzureOpenAiChat => {
                extract_openai_chat_choice(map)
            }
            RestProvider::OpenAiCompletions | RestProvider::AzureOpenAiCompletions => {
                extract_openai_completion_choice(map, 0)
            }
            RestProvider::Anthropic => match map.get("completion") {
                Some(ExtValue::String(s)) => Some(s.clone()),
                _ => None,
            },
            RestProvider::Cohere => extract_cohere_generation(map),
            RestProvider::PaLmText => extract_palm_candidate(map, "output"),
            RestProvider::PaLmChat => extract_palm_candidate(map, "content"),
            RestProvider::NoOp => Some(String::new()),
        };

        match extracted {
            Some(text) => Ok(text),
            None => {
                let raw = json_dumps(resp)?;
                if self.config.strict {
                    Err(invalid_input_err(format!(
                        "REST provider {:?} returned unexpected response schema: {raw}",
                        self.config.provider
                    )))
                } else {
                    Ok(raw)
                }
            }
        }
    }
}

impl LlmBackend for RestBackend {
    fn name(&self) -> &str {
        &self.backend_name
    }

    fn context_length(&self) -> Option<usize> {
        self.config
            .context_length
            .or_else(|| known_rest_context_length(&self.config.model))
    }

    fn query(&self, prompts: &[Vec<PromptInput>]) -> Result<Vec<Vec<String>>> {
        if self.config.provider == RestProvider::NoOp {
            return Ok(prompts
                .iter()
                .map(|doc_prompts| vec![String::new(); doc_prompts.len()])
                .collect());
        }

        let api_key = self.config.resolve_api_key()?;
        let headers = self.build_headers(&api_key);
        let url = self.resolved_url(&api_key)?;

        let mut all_responses = Vec::with_capacity(prompts.len());
        for prompts_for_doc in prompts {
            if prompts_for_doc.is_empty() {
                all_responses.push(Vec::new());
                continue;
            }

            if self.config.provider == RestProvider::OpenAiCompletions {
                let mut payload = self.base_payload();
                payload.insert(
                    String::from("model"),
                    ExtValue::String(self.config.model.clone()),
                );
                payload.insert(
                    String::from("prompt"),
                    ExtValue::Array(
                        prompts_for_doc
                            .iter()
                            .map(|p| ExtValue::String(p.as_plain_text()))
                            .collect(),
                    ),
                );
                let resp = self.post_json(&url, &headers, &payload)?;
                let mut doc_resps = Vec::with_capacity(prompts_for_doc.len());
                if let ExtValue::Map(ref map) = resp
                    && !map.contains_key("error")
                    && let Some(ExtValue::Array(choices)) = map.get("choices")
                    && choices.len() == prompts_for_doc.len()
                {
                    for (idx, choice) in choices.iter().enumerate() {
                        if let Some(txt) = extract_openai_completion_choice(map, idx) {
                            doc_resps.push(txt);
                        } else if self.config.strict {
                            return Err(invalid_input_err(format!(
                                "OpenAI completions choice #{idx} missing 'text' field"
                            )));
                        } else {
                            doc_resps.push(json_dumps(choice)?);
                        }
                    }
                    all_responses.push(doc_resps);
                    continue;
                }
                let fallback = self.extract_provider_response(&resp)?;
                all_responses.push(vec![fallback; prompts_for_doc.len()]);
                continue;
            }

            let mut doc_resps = Vec::with_capacity(prompts_for_doc.len());
            for prompt in prompts_for_doc {
                let mut payload = self.base_payload();
                match self.config.provider {
                    RestProvider::OpenAiChat => {
                        payload.insert(
                            String::from("model"),
                            ExtValue::String(self.config.model.clone()),
                        );
                        payload.insert(String::from("messages"), messages_to_ext_value(prompt));
                    }
                    RestProvider::AzureOpenAiChat => {
                        payload.insert(String::from("messages"), messages_to_ext_value(prompt));
                    }
                    RestProvider::AzureOpenAiCompletions => {
                        payload.insert(
                            String::from("prompt"),
                            ExtValue::String(prompt.as_plain_text()),
                        );
                    }
                    RestProvider::Anthropic => {
                        payload.insert(
                            String::from("model"),
                            ExtValue::String(self.config.model.clone()),
                        );
                        payload.insert(
                            String::from("prompt"),
                            ExtValue::String(format!(
                                "\n\nHuman: {}\n\nAssistant:",
                                prompt.as_plain_text()
                            )),
                        );
                    }
                    RestProvider::Cohere => {
                        payload.insert(
                            String::from("model"),
                            ExtValue::String(self.config.model.clone()),
                        );
                        payload.insert(
                            String::from("prompt"),
                            ExtValue::String(prompt.as_plain_text()),
                        );
                    }
                    RestProvider::PaLmText => {
                        let mut prompt_obj = BTreeMap::new();
                        prompt_obj.insert(
                            String::from("text"),
                            ExtValue::String(prompt.as_plain_text()),
                        );
                        payload.insert(String::from("prompt"), ExtValue::Map(prompt_obj));
                    }
                    RestProvider::PaLmChat => {
                        let mut msg_obj = BTreeMap::new();
                        msg_obj.insert(
                            String::from("content"),
                            ExtValue::String(prompt.as_plain_text()),
                        );
                        let mut prompt_obj = BTreeMap::new();
                        prompt_obj.insert(
                            String::from("messages"),
                            ExtValue::Array(vec![ExtValue::Map(msg_obj)]),
                        );
                        payload.insert(String::from("prompt"), ExtValue::Map(prompt_obj));
                    }
                    RestProvider::OpenAiCompletions | RestProvider::NoOp => {}
                }

                let resp = self.post_json(&url, &headers, &payload)?;
                doc_resps.push(self.extract_provider_response(&resp)?);
            }
            all_responses.push(doc_resps);
        }
        Ok(all_responses)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn is_retryable_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

fn messages_to_ext_value(prompt: &PromptInput) -> ExtValue {
    let msgs = prompt
        .to_messages()
        .into_iter()
        .map(|m| {
            let mut obj = BTreeMap::new();
            obj.insert(String::from("role"), ExtValue::String(m.role));
            obj.insert(String::from("content"), ExtValue::String(m.content));
            ExtValue::Map(obj)
        })
        .collect();
    ExtValue::Array(msgs)
}

fn extract_openai_chat_choice(map: &BTreeMap<String, ExtValue>) -> Option<String> {
    let ExtValue::Array(choices) = map.get("choices")? else {
        return None;
    };
    let ExtValue::Map(first) = choices.first()? else {
        return None;
    };
    let ExtValue::Map(msg) = first.get("message")? else {
        return None;
    };
    match msg.get("content") {
        Some(ExtValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn extract_openai_completion_choice(
    map: &BTreeMap<String, ExtValue>,
    idx: usize,
) -> Option<String> {
    let ExtValue::Array(choices) = map.get("choices")? else {
        return None;
    };
    let ExtValue::Map(choice) = choices.get(idx)? else {
        return None;
    };
    match choice.get("text") {
        Some(ExtValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn extract_cohere_generation(map: &BTreeMap<String, ExtValue>) -> Option<String> {
    let ExtValue::Array(gens) = map.get("generations")? else {
        return None;
    };
    let ExtValue::Map(first) = gens.first()? else {
        return None;
    };
    match first.get("text") {
        Some(ExtValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn extract_palm_candidate(map: &BTreeMap<String, ExtValue>, field: &str) -> Option<String> {
    let ExtValue::Array(cands) = map.get("candidates")? else {
        return None;
    };
    let ExtValue::Map(first) = cands.first()? else {
        return None;
    };
    match first.get(field) {
        Some(ExtValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct FakeTransport {
        responses: Mutex<Vec<HttpResponse>>,
        requests: Mutex<Vec<HttpRequest>>,
    }

    impl FakeTransport {
        fn new(responses: Vec<HttpResponse>) -> Self {
            Self {
                responses: Mutex::new(responses),
                requests: Mutex::new(Vec::new()),
            }
        }
    }

    impl HttpTransport for FakeTransport {
        fn send(&self, request: &HttpRequest) -> Result<HttpResponse> {
            self.requests.lock().unwrap().push(request.clone());
            let mut q = self.responses.lock().unwrap();
            if q.is_empty() {
                return Err(invalid_input_err("no fake response queued"));
            }
            Ok(q.remove(0))
        }
    }

    #[test]
    fn rest_model_specs_cover_all_46_upstream_identifiers() {
        assert_eq!(REST_MODEL_SPECS.len(), 46);
        assert!(lookup_rest_model_spec("spacy.GPT-4.v3").is_some());
        assert!(lookup_rest_model_spec("spacy.Claude-2.v2").is_some());
        assert!(lookup_rest_model_spec("spacy.Command.v2").is_some());
        assert!(lookup_rest_model_spec("spacy.PaLM.v2").is_some());
        assert!(lookup_rest_model_spec("spacy.Azure.v2").is_some());
        assert!(lookup_rest_model_spec("spacy.NoOp.v1").is_some());
    }

    #[test]
    fn rest_backend_retries_transient_errors_and_parses_all_provider_schemas() {
        // OpenAI Chat with 429 -> 500 -> 200 retry
        let transport = Arc::new(FakeTransport::new(vec![
            HttpResponse {
                status: 429,
                body: b"rate limited".to_vec(),
            },
            HttpResponse {
                status: 500,
                body: b"server error".to_vec(),
            },
            HttpResponse {
                status: 200,
                body: br#"{"choices":[{"message":{"content":"hello chat"}}]}"#.to_vec(),
            },
        ]));
        let mut cfg = RestConfig::new(RestProvider::OpenAiChat, "gpt-4");
        cfg.api_key = Some(String::from("test-key"));
        cfg.interval = 0.001;
        cfg.max_tries = 4;
        let backend = RestBackend::with_transport(cfg, transport.clone()).unwrap();
        let out = backend.query(&[vec![PromptInput::text("hi")]]).unwrap();
        assert_eq!(out, vec![vec!["hello chat"]]);
        assert_eq!(transport.requests.lock().unwrap().len(), 3);
        assert_eq!(
            transport.requests.lock().unwrap()[0]
                .headers
                .get("Authorization")
                .map(String::as_str),
            Some("Bearer test-key")
        );

        // Anthropic
        let anth_t = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 200,
            body: br#"{"completion":" claude reply"}"#.to_vec(),
        }]));
        let mut anth_cfg = RestConfig::new(RestProvider::Anthropic, "claude-2");
        anth_cfg.api_key = Some(String::from("anth-key"));
        let anth = RestBackend::with_transport(anth_cfg, anth_t).unwrap();
        assert_eq!(
            anth.query(&[vec![PromptInput::text("hi")]]).unwrap(),
            vec![vec![" claude reply"]]
        );

        // Cohere
        let coh_t = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 200,
            body: br#"{"generations":[{"text":"cohere reply"}]}"#.to_vec(),
        }]));
        let mut coh_cfg = RestConfig::new(RestProvider::Cohere, "command");
        coh_cfg.api_key = Some(String::from("coh-key"));
        let coh = RestBackend::with_transport(coh_cfg, coh_t).unwrap();
        assert_eq!(
            coh.query(&[vec![PromptInput::text("hi")]]).unwrap(),
            vec![vec!["cohere reply"]]
        );

        // PaLM Text
        let palm_t = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 200,
            body: br#"{"candidates":[{"output":"palm reply"}]}"#.to_vec(),
        }]));
        let mut palm_cfg = RestConfig::new(RestProvider::PaLmText, "text-bison-001");
        palm_cfg.api_key = Some(String::from("palm-key"));
        let palm = RestBackend::with_transport(palm_cfg, palm_t).unwrap();
        assert_eq!(
            palm.query(&[vec![PromptInput::text("hi")]]).unwrap(),
            vec![vec!["palm reply"]]
        );

        // Azure OpenAI
        let az_t = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 200,
            body: br#"{"choices":[{"text":"azure reply"}]}"#.to_vec(),
        }]));
        let mut az_cfg = RestConfig::new(
            RestProvider::AzureOpenAiCompletions,
            "gpt-3.5-turbo-instruct",
        );
        az_cfg.endpoint = String::from("https://example.openai.azure.com");
        az_cfg.deployment_name = Some(String::from("my-deploy"));
        az_cfg.api_key = Some(String::from("az-key"));
        let az = RestBackend::with_transport(az_cfg, az_t).unwrap();
        assert_eq!(
            az.query(&[vec![PromptInput::text("hi")]]).unwrap(),
            vec![vec!["azure reply"]]
        );

        // NoOp
        let noop = RestBackend::new(RestConfig::new(RestProvider::NoOp, "NoOp")).unwrap();
        assert_eq!(
            noop.query(&[vec![PromptInput::text("ignored")]]).unwrap(),
            vec![vec![""]]
        );
    }
}
