//! Lazy batch-streaming `pipe` and `pipe_tuples` iterators with dependency-free
//! `std::thread::scope` parallelism (`DQ-77`).

use std::collections::VecDeque;
use std::num::NonZeroUsize;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::{Result, SpacyError};

use super::Language;

// DD:DQ-77 — Implement lazy batch-streaming pipe and pipe_tuples with std::thread::scope parallelism preserving input order.

/// Execution options for [`Language::pipe_with_options`] and [`Language::pipe_tuples`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeOptions {
    /// Optional override for batch size (`None` uses `Language::batch_size`; `Some(0)` errors).
    pub batch_size: Option<usize>,
    /// Component names to skip for this stream (unknown names are ignored).
    pub disable: Vec<String>,
    /// Worker concurrency (`1` = single-threaded, `0` = available CPU cores, `> 1` = worker count).
    pub n_process: usize,
}

impl Default for PipeOptions {
    fn default() -> Self {
        Self {
            batch_size: None,
            disable: Vec::new(),
            n_process: 1,
        }
    }
}

impl PipeOptions {
    /// Create default [`PipeOptions`] (`batch_size = None`, `disable = []`, `n_process = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the batch size override.
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Set component names to disable for this stream.
    #[must_use]
    pub fn with_disable<I, S>(mut self, disable: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.disable = disable.into_iter().map(Into::into).collect();
        self
    }

    /// Set the worker count (`0` = auto-detect available CPU cores, `1` = single-threaded).
    #[must_use]
    pub const fn with_n_process(mut self, n_process: usize) -> Self {
        self.n_process = n_process;
        self
    }
}

fn resolve_worker_count(n_process: usize) -> usize {
    if n_process == 0 {
        std::thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        n_process
    }
}

/// Process a single batch of texts through `max_length` checks, `DocTokenizer::tokenize_batch`,
/// and all active pipeline components while preserving per-item `E088` positions and input order.
fn process_text_batch(
    nlp: &Language,
    texts: Vec<String>,
    disable_refs: &[&str],
) -> Vec<Result<Doc>> {
    let total = texts.len();
    let mut results: Vec<Option<Result<Doc>>> = Vec::with_capacity(total);
    let mut valid_indices: Vec<usize> = Vec::with_capacity(total);
    let mut valid_refs: Vec<&str> = Vec::with_capacity(total);

    for (idx, text) in texts.iter().enumerate() {
        let char_len = text.chars().count();
        if char_len > nlp.max_length {
            results.push(Some(Err(SpacyError::domain(
                "E088",
                format!(
                    "Text of length {char_len} exceeds maximum of {}. The limit is in number of characters.",
                    nlp.max_length
                ),
            ))));
        } else {
            valid_indices.push(idx);
            valid_refs.push(text.as_str());
            results.push(None);
        }
    }

    if !valid_refs.is_empty() {
        let mut docs = match nlp.tokenizer.tokenize_batch(&valid_refs) {
            Ok(docs) if docs.len() == valid_indices.len() => docs,
            Ok(docs) => {
                let err = SpacyError::Internal(format!(
                    "DocTokenizer::tokenize_batch returned {} docs for {} input texts",
                    docs.len(),
                    valid_indices.len()
                ));
                let mut out: Vec<Result<Doc>> = Vec::with_capacity(results.len());
                for slot in results {
                    if let Some(res) = slot {
                        out.push(res);
                    } else {
                        out.push(Err(err));
                        break;
                    }
                }
                return out;
            }
            Err(err) => {
                let mut out: Vec<Result<Doc>> = Vec::with_capacity(results.len());
                for slot in results {
                    if let Some(res) = slot {
                        out.push(res);
                    } else {
                        out.push(Err(err));
                        break;
                    }
                }
                return out;
            }
        };

        for entry in &nlp.components {
            if nlp.disabled.contains(&entry.name) || disable_refs.contains(&entry.name.as_str()) {
                continue;
            }
            if let Err(err) = entry.pipe.pipe_batch(&mut docs)
                && let Err(propagated) =
                    nlp.handle_pipe_error(&entry.name, entry.pipe.as_ref(), &docs, err)
            {
                // Propagate the component failure for the offending batch while preserving
                // any earlier max_length errors in order.
                let mut out: Vec<Result<Doc>> = Vec::with_capacity(results.len());
                for slot in results {
                    if let Some(res) = slot {
                        out.push(res);
                    } else {
                        out.push(Err(propagated));
                        break;
                    }
                }
                return out;
            }
        }

        for (idx, doc) in valid_indices.into_iter().zip(docs) {
            results[idx] = Some(Ok(doc));
        }
    }

    results.into_iter().flatten().collect()
}

/// Process a window of text batches across `workers` scoped threads and reassemble in order.
fn process_batches_parallel(
    nlp: &Language,
    batches: Vec<Vec<String>>,
    disable_refs: &[&str],
    workers: usize,
) -> Vec<Result<Doc>> {
    if batches.len() <= 1 || workers <= 1 {
        let mut out = Vec::new();
        for batch in batches {
            out.extend(process_text_batch(nlp, batch, disable_refs));
        }
        return out;
    }

    let worker_count = workers.min(batches.len());
    let mut assignments: Vec<Vec<(usize, Vec<String>)>> =
        (0..worker_count).map(|_| Vec::new()).collect();
    for (batch_idx, batch) in batches.into_iter().enumerate() {
        assignments[batch_idx % worker_count].push((batch_idx, batch));
    }

    let mut collected: Vec<(usize, Vec<Result<Doc>>)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for chunk in assignments {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (batch_idx, batch) in chunk {
                    local.push((batch_idx, process_text_batch(nlp, batch, disable_refs)));
                }
                local
            }));
        }

        let mut all_results = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(local) => all_results.extend(local),
                Err(_) => {
                    all_results.push((
                        usize::MAX,
                        vec![Err(SpacyError::Internal(String::from(
                            "worker thread panicked during Language::pipe execution",
                        )))],
                    ));
                }
            }
        }
        all_results
    });

    collected.sort_by_key(|(idx, _)| *idx);
    let mut ordered = Vec::new();
    for (_, batch_res) in collected {
        ordered.extend(batch_res);
    }
    ordered
}

/// Lazy streaming iterator returned by [`Language::pipe`] and [`Language::pipe_with_options`].
pub struct PipeIter<'a, I> {
    nlp: &'a Language,
    input: I,
    batch_size: usize,
    workers: usize,
    disable: Vec<String>,
    buffer: VecDeque<Result<Doc>>,
    exhausted: bool,
    invalid_batch_size: bool,
}

impl<'a, I, S> PipeIter<'a, I>
where
    I: Iterator<Item = S>,
    S: AsRef<str>,
{
    pub(crate) fn new(nlp: &'a Language, input: I, options: PipeOptions) -> Self {
        let batch_size = options.batch_size.unwrap_or(nlp.batch_size);
        let invalid_batch_size = batch_size == 0;
        let workers = resolve_worker_count(options.n_process);
        Self {
            nlp,
            input,
            batch_size,
            workers,
            disable: options.disable,
            buffer: VecDeque::new(),
            exhausted: false,
            invalid_batch_size,
        }
    }

    fn refill(&mut self) {
        if self.exhausted {
            return;
        }
        let max_batches = if self.workers > 1 { self.workers } else { 1 };
        let mut batches: Vec<Vec<String>> = Vec::with_capacity(max_batches);

        for _ in 0..max_batches {
            let mut batch = Vec::with_capacity(self.batch_size);
            for _ in 0..self.batch_size {
                match self.input.next() {
                    Some(text) => batch.push(text.as_ref().to_string()),
                    None => {
                        self.exhausted = true;
                        break;
                    }
                }
            }
            if !batch.is_empty() {
                batches.push(batch);
            }
            if self.exhausted {
                break;
            }
        }

        if batches.is_empty() {
            return;
        }

        let disable_refs: Vec<&str> = self.disable.iter().map(String::as_str).collect();
        let results = process_batches_parallel(self.nlp, batches, &disable_refs, self.workers);
        self.buffer.extend(results);
    }
}

impl<I, S> Iterator for PipeIter<'_, I>
where
    I: Iterator<Item = S>,
    S: AsRef<str>,
{
    type Item = Result<Doc>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.invalid_batch_size {
            self.invalid_batch_size = false;
            self.exhausted = true;
            return Some(Err(SpacyError::InvalidInput(String::from(
                "batch_size must be greater than 0",
            ))));
        }

        if self.buffer.is_empty() {
            self.refill();
        }
        self.buffer.pop_front()
    }
}

/// Lazy streaming iterator returned by [`Language::pipe_tuples`].
///
/// Keeps context values `C` on the calling thread while text batches may run across
/// scoped worker threads, so `C` does not require `Send`.
pub struct PipeTuplesIter<'a, I, C> {
    nlp: &'a Language,
    input: I,
    batch_size: usize,
    workers: usize,
    disable: Vec<String>,
    buffer: VecDeque<Result<(Doc, C)>>,
    exhausted: bool,
    invalid_batch_size: bool,
}

impl<'a, I, S, C> PipeTuplesIter<'a, I, C>
where
    I: Iterator<Item = (S, C)>,
    S: AsRef<str>,
{
    pub(crate) fn new(nlp: &'a Language, input: I, options: PipeOptions) -> Self {
        let batch_size = options.batch_size.unwrap_or(nlp.batch_size);
        let invalid_batch_size = batch_size == 0;
        let workers = resolve_worker_count(options.n_process);
        Self {
            nlp,
            input,
            batch_size,
            workers,
            disable: options.disable,
            buffer: VecDeque::new(),
            exhausted: false,
            invalid_batch_size,
        }
    }

    fn refill(&mut self) {
        if self.exhausted {
            return;
        }
        let max_batches = if self.workers > 1 { self.workers } else { 1 };
        let mut batches: Vec<Vec<String>> = Vec::with_capacity(max_batches);
        let mut contexts: Vec<Vec<C>> = Vec::with_capacity(max_batches);

        for _ in 0..max_batches {
            let mut batch = Vec::with_capacity(self.batch_size);
            let mut batch_ctx = Vec::with_capacity(self.batch_size);
            for _ in 0..self.batch_size {
                match self.input.next() {
                    Some((text, ctx)) => {
                        batch.push(text.as_ref().to_string());
                        batch_ctx.push(ctx);
                    }
                    None => {
                        self.exhausted = true;
                        break;
                    }
                }
            }
            if !batch.is_empty() {
                batches.push(batch);
                contexts.push(batch_ctx);
            }
            if self.exhausted {
                break;
            }
        }

        if batches.is_empty() {
            return;
        }

        let disable_refs: Vec<&str> = self.disable.iter().map(String::as_str).collect();
        let batch_results: Vec<Vec<Result<Doc>>> = if batches.len() <= 1 || self.workers <= 1 {
            batches
                .into_iter()
                .map(|b| process_text_batch(self.nlp, b, &disable_refs))
                .collect()
        } else {
            let worker_count = self.workers.min(batches.len());
            let mut assignments: Vec<Vec<(usize, Vec<String>)>> =
                (0..worker_count).map(|_| Vec::new()).collect();
            for (batch_idx, batch) in batches.into_iter().enumerate() {
                assignments[batch_idx % worker_count].push((batch_idx, batch));
            }
            let mut collected: Vec<(usize, Vec<Result<Doc>>)> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(worker_count);
                for chunk in assignments {
                    let disable_slice = &disable_refs;
                    let nlp = self.nlp;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (batch_idx, batch) in chunk {
                            local.push((batch_idx, process_text_batch(nlp, batch, disable_slice)));
                        }
                        local
                    }));
                }
                let mut all = Vec::new();
                for handle in handles {
                    match handle.join() {
                        Ok(local) => all.extend(local),
                        Err(_) => {
                            all.push((
                                usize::MAX,
                                vec![Err(SpacyError::Internal(String::from(
                                    "worker thread panicked during Language::pipe_tuples execution",
                                )))],
                            ));
                        }
                    }
                }
                all
            });
            collected.sort_by_key(|(idx, _)| *idx);
            collected.into_iter().map(|(_, res)| res).collect()
        };

        for (docs_res, ctx_batch) in batch_results.into_iter().zip(contexts) {
            let mut ctx_iter = ctx_batch.into_iter();
            for doc_res in docs_res {
                match (doc_res, ctx_iter.next()) {
                    (Ok(doc), Some(ctx)) => self.buffer.push_back(Ok((doc, ctx))),
                    (Err(err), _) => self.buffer.push_back(Err(err)),
                    (Ok(_), None) => self.buffer.push_back(Err(SpacyError::Internal(
                        String::from("context alignment mismatch in Language::pipe_tuples"),
                    ))),
                }
            }
        }
    }
}

impl<I, S, C> Iterator for PipeTuplesIter<'_, I, C>
where
    I: Iterator<Item = (S, C)>,
    S: AsRef<str>,
{
    type Item = Result<(Doc, C)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.invalid_batch_size {
            self.invalid_batch_size = false;
            self.exhausted = true;
            return Some(Err(SpacyError::InvalidInput(String::from(
                "batch_size must be greater than 0",
            ))));
        }

        if self.buffer.is_empty() {
            self.refill();
        }
        self.buffer.pop_front()
    }
}
