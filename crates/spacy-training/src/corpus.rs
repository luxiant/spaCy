//! Streaming `.spacy` [`Corpus`], [`JsonlCorpus`], and [`PlainTextCorpus`] loaders (`DQ-180`).
//!
//! Directory traversal uses deterministic breadth-first recursion skipping hidden entries
//! starting with `'.'`, sorted lexicographically. Missing paths return explicit errors while
//! existing directories containing zero matching files emit `[W090]` and yield an empty stream.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::serialize::DocBin;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{read_json, read_jsonl};
use spacy_language::language::Language;
use spacy_ml::thinc::random::Rng;

use crate::augment::Augmenter;
use crate::diag;
use crate::example::Example;

// DD:DQ-180 — Implement streaming Corpus (.spacy DocBin), JsonlCorpus, PlainTextCorpus, and walk_corpus with W090 empty-dir warning and deterministic shuffling.

const SPACY_FILE_EXT: &str = ".spacy";
const JSONL_FILE_EXT: &str = ".jsonl";
const JSONL_GZ_FILE_EXT: &str = ".jsonl.gz";
const TXT_FILE_EXT: &str = ".txt";

/// Recursively walk `path` in deterministic BFS order skipping hidden (`'.*'`) entries,
/// filtering by any suffix in `extensions`, and sorting matches lexicographically.
///
/// Returns an error if `path` does not exist. If `path` exists as a directory (or non-matching
/// file) and zero files match `extensions`, emits `[W090]` and returns an empty `Vec`.
pub fn walk_corpus(path: &Path, extensions: &[&str]) -> Result<Vec<PathBuf>> {
    if !path.exists() {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("corpus path '{}' does not exist", path.display()),
        )));
    }

    let matches_ext = |p: &Path| -> bool {
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        extensions.iter().any(|ext| name.ends_with(ext))
    };

    if !path.is_dir() && matches_ext(path) {
        return Ok(vec![path.to_path_buf()]);
    }

    let mut queue: VecDeque<PathBuf> = VecDeque::new();
    queue.push_back(path.to_path_buf());
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut locs: Vec<PathBuf> = Vec::new();

    while let Some(cur) = queue.pop_front() {
        if !seen.insert(cur.clone()) {
            continue;
        }
        if cur != path
            && cur
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|name| name.starts_with('.'))
        {
            continue;
        }
        if cur.is_dir() {
            let mut children: Vec<PathBuf> = Vec::new();
            for entry in std::fs::read_dir(&cur)? {
                let entry = entry?;
                children.push(entry.path());
            }
            children.sort();
            for child in children {
                queue.push_back(child);
            }
        } else if matches_ext(&cur) {
            locs.push(cur);
        }
    }

    if locs.is_empty() {
        let fmt_desc = extensions.join("/");
        diag::emit_warning(
            "W090",
            &format!(
                "Could not locate any {fmt_desc} files in path '{}'.",
                path.display()
            ),
        );
    }

    locs.sort();
    Ok(locs)
}

/// Configuration for [`Corpus`] (`.spacy` [`DocBin`] loader) (`DQ-180`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusConfig {
    /// Path to a single `.spacy` file or a directory of `.spacy` files.
    pub path: PathBuf,
    /// Maximum number of reference documents to yield (`0` means unlimited).
    pub limit: usize,
    /// If `true`, initialize `predicted` docs using gold tokenization and sentence splits.
    pub gold_preproc: bool,
    /// Maximum document token length before splitting by sentence or dropping (`0` = unlimited).
    pub max_length: usize,
    /// Whether to deterministically shuffle documents before yielding.
    pub shuffle: bool,
    /// Optional PRNG seed used when `shuffle == true` (defaults to `0`).
    pub seed: Option<u64>,
}

impl CorpusConfig {
    /// Create a [`CorpusConfig`] with spaCy defaults (`limit=0`, `gold_preproc=false`, `max_length=0`, `shuffle=false`).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            limit: 0,
            gold_preproc: false,
            max_length: 0,
            shuffle: false,
            seed: None,
        }
    }
}

/// Streaming `.spacy` [`DocBin`] corpus loader (`spacy.Corpus.v1`) (`DQ-180`).
#[derive(Debug, Clone)]
pub struct Corpus {
    config: CorpusConfig,
    augmenter: Augmenter,
}

impl Corpus {
    /// Create a new [`Corpus`] from [`CorpusConfig`].
    #[must_use]
    pub fn new(config: CorpusConfig) -> Self {
        Self {
            config,
            augmenter: Augmenter::identity(),
        }
    }

    /// Attach a data [`Augmenter`] applied to each yielded [`Example`].
    #[must_use]
    pub fn with_augmenter(mut self, augmenter: Augmenter) -> Self {
        self.augmenter = augmenter;
        self
    }

    /// Borrow this corpus's [`CorpusConfig`].
    #[must_use]
    pub const fn config(&self) -> &CorpusConfig {
        &self.config
    }

    /// Stream [`Example`] items from disk using `nlp` for tokenization and vocabulary (`DQ-180`).
    pub fn iter<'a>(
        &'a self,
        nlp: &'a Language,
    ) -> Result<Box<dyn Iterator<Item = Result<Example>> + 'a>> {
        let locs = walk_corpus(&self.config.path, &[SPACY_FILE_EXT])?;
        if self.config.shuffle {
            let mut ref_docs = Vec::new();
            let mut count = 0usize;
            for loc in locs {
                let bin = DocBin::from_disk(&loc)?;
                for doc in bin.get_docs(Arc::clone(nlp.vocab()))? {
                    if !doc.is_empty() {
                        ref_docs.push(doc);
                        count += 1;
                        if self.config.limit >= 1 && count >= self.config.limit {
                            break;
                        }
                    }
                }
                if self.config.limit >= 1 && count >= self.config.limit {
                    break;
                }
            }
            let mut rng = Rng::seed_from_u64(self.config.seed.unwrap_or(0));
            fisher_yates_shuffle(&mut ref_docs, &mut rng);
            let iter = ShuffledDocExampleIter {
                nlp,
                docs: ref_docs.into_iter(),
                pending: VecDeque::new(),
                gold_preproc: self.config.gold_preproc,
                max_length: self.config.max_length,
                augmenter: self.augmenter.clone(),
            };
            Ok(Box::new(iter))
        } else {
            let iter = StreamingDocBinIter {
                nlp,
                locs: locs.into_iter(),
                current_docs: Vec::new().into_iter(),
                pending: VecDeque::new(),
                yielded_docs: 0,
                limit: self.config.limit,
                gold_preproc: self.config.gold_preproc,
                max_length: self.config.max_length,
                augmenter: self.augmenter.clone(),
                done: false,
            };
            Ok(Box::new(iter))
        }
    }

    /// Eagerly collect all [`Example`] items from this corpus.
    pub fn read(&self, nlp: &Language) -> Result<Vec<Example>> {
        let mut out = Vec::new();
        for item in self.iter(nlp)? {
            out.push(item?);
        }
        Ok(out)
    }
}

fn fisher_yates_shuffle<T>(items: &mut [T], rng: &mut Rng) {
    if items.len() <= 1 {
        return;
    }
    for i in (1..items.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn make_example_from_ref(nlp: &Language, reference: Doc, gold_preproc: bool) -> Result<Example> {
    if gold_preproc || reference.has_unknown_spaces() {
        let words: Vec<String> = reference.iter().map(|t| t.text().to_string()).collect();
        let spaces: Vec<bool> = reference
            .iter()
            .map(|t| !t.whitespace_().is_empty())
            .collect();
        let pred = Doc::from_words(Arc::clone(nlp.vocab()), &words, Some(&spaces))?;
        Example::new(pred, reference)
    } else {
        let pred = nlp.make_doc(reference.text())?;
        Example::new(pred, reference)
    }
}

fn expand_doc_to_examples(
    nlp: &Language,
    reference: Doc,
    gold_preproc: bool,
    max_length: usize,
    augmenter: &Augmenter,
) -> Result<Vec<Example>> {
    let mut base_examples = Vec::new();
    if gold_preproc {
        let ref_sents = if reference.has_annotation(AttrId::SentStart) {
            let mut sents = Vec::new();
            for s in reference.sents()? {
                sents.push(s.as_doc(false)?);
            }
            sents
        } else {
            vec![reference]
        };
        for ref_sent in ref_sents {
            if !ref_sent.is_empty() {
                let eg = make_example_from_ref(nlp, ref_sent, true)?;
                if !eg.predicted.is_empty() {
                    base_examples.push(eg);
                }
            }
        }
    } else if !reference.is_empty() {
        if max_length == 0 || reference.len() < max_length {
            base_examples.push(make_example_from_ref(nlp, reference, false)?);
        } else if reference.has_annotation(AttrId::SentStart) {
            for ref_sent in reference.sents()? {
                if !ref_sent.is_empty() && (max_length == 0 || ref_sent.len() < max_length) {
                    base_examples.push(make_example_from_ref(nlp, ref_sent.as_doc(false)?, false)?);
                }
            }
        }
    }

    let mut augmented = Vec::with_capacity(base_examples.len());
    for eg in base_examples {
        augmented.extend(augmenter.apply(nlp, eg)?);
    }
    Ok(augmented)
}

struct ShuffledDocExampleIter<'a> {
    nlp: &'a Language,
    docs: std::vec::IntoIter<Doc>,
    pending: VecDeque<Example>,
    gold_preproc: bool,
    max_length: usize,
    augmenter: Augmenter,
}

impl Iterator for ShuffledDocExampleIter<'_> {
    type Item = Result<Example>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(eg) = self.pending.pop_front() {
                return Some(Ok(eg));
            }
            let doc = self.docs.next()?;
            match expand_doc_to_examples(
                self.nlp,
                doc,
                self.gold_preproc,
                self.max_length,
                &self.augmenter,
            ) {
                Ok(exs) => self.pending.extend(exs),
                Err(err) => return Some(Err(err)),
            }
        }
    }
}

struct StreamingDocBinIter<'a> {
    nlp: &'a Language,
    locs: std::vec::IntoIter<PathBuf>,
    current_docs: std::vec::IntoIter<Doc>,
    pending: VecDeque<Example>,
    yielded_docs: usize,
    limit: usize,
    gold_preproc: bool,
    max_length: usize,
    augmenter: Augmenter,
    done: bool,
}

impl Iterator for StreamingDocBinIter<'_> {
    type Item = Result<Example>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(eg) = self.pending.pop_front() {
                return Some(Ok(eg));
            }
            if self.done {
                return None;
            }
            if let Some(doc) = self.current_docs.next() {
                if doc.is_empty() {
                    continue;
                }
                self.yielded_docs += 1;
                if self.limit >= 1 && self.yielded_docs >= self.limit {
                    self.done = true;
                }
                match expand_doc_to_examples(
                    self.nlp,
                    doc,
                    self.gold_preproc,
                    self.max_length,
                    &self.augmenter,
                ) {
                    Ok(exs) => self.pending.extend(exs),
                    Err(err) => {
                        self.done = true;
                        return Some(Err(err));
                    }
                }
                continue;
            }
            let Some(loc) = self.locs.next() else {
                self.done = true;
                return None;
            };
            match DocBin::from_disk(&loc).and_then(|b| b.get_docs(Arc::clone(self.nlp.vocab()))) {
                Ok(docs) => self.current_docs = docs.into_iter(),
                Err(err) => {
                    self.done = true;
                    return Some(Err(err));
                }
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct JsonlTextRecord {
    text: String,
}

/// Streaming JSONL corpus reader (`spacy.JsonlCorpus.v1`, supports `.jsonl` and `.jsonl.gz`) (`DQ-180`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonlCorpus {
    /// Path to a `.jsonl`/`.jsonl.gz` file or directory.
    pub path: PathBuf,
    /// Minimum document token length (`0` = no limit).
    pub min_length: usize,
    /// Maximum document token length (`0` = no limit; documents with `len >= max_length` are skipped).
    pub max_length: usize,
    /// Maximum number of examples to yield (`0` = unlimited).
    pub limit: usize,
}

impl JsonlCorpus {
    /// Create a new [`JsonlCorpus`].
    #[must_use]
    pub fn new(
        path: impl Into<PathBuf>,
        min_length: usize,
        max_length: usize,
        limit: usize,
    ) -> Self {
        Self {
            path: path.into(),
            min_length,
            max_length,
            limit,
        }
    }

    /// Stream [`Example`] items from `.jsonl`/`.jsonl.gz` files (`DQ-180`).
    pub fn iter<'a>(
        &'a self,
        nlp: &'a Language,
    ) -> Result<Box<dyn Iterator<Item = Result<Example>> + 'a>> {
        let locs = walk_corpus(&self.path, &[JSONL_FILE_EXT, JSONL_GZ_FILE_EXT])?;
        Ok(Box::new(JsonlStreamIter {
            nlp,
            locs: locs.into_iter(),
            current: None,
            min_length: self.min_length,
            max_length: self.max_length,
            limit: self.limit,
            yielded: 0,
            done: false,
        }))
    }

    /// Eagerly collect all [`Example`] items.
    pub fn read(&self, nlp: &Language) -> Result<Vec<Example>> {
        let mut out = Vec::new();
        for item in self.iter(nlp)? {
            out.push(item?);
        }
        Ok(out)
    }
}

struct JsonlStreamIter<'a> {
    nlp: &'a Language,
    locs: std::vec::IntoIter<PathBuf>,
    current: Option<Box<dyn Iterator<Item = Result<JsonlTextRecord>>>>,
    min_length: usize,
    max_length: usize,
    limit: usize,
    yielded: usize,
    done: bool,
}

impl Iterator for JsonlStreamIter<'_> {
    type Item = Result<Example>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.done {
                return None;
            }
            if self.limit >= 1 && self.yielded >= self.limit {
                self.done = true;
                return None;
            }
            if let Some(iter) = self.current.as_mut() {
                if let Some(rec_res) = iter.next() {
                    let rec = match rec_res {
                        Ok(r) => r,
                        Err(err) => {
                            self.done = true;
                            return Some(Err(err));
                        }
                    };
                    let doc = match self.nlp.make_doc(&rec.text) {
                        Ok(d) => d,
                        Err(err) => {
                            self.done = true;
                            return Some(Err(err));
                        }
                    };
                    if self.min_length >= 1 && doc.len() < self.min_length {
                        continue;
                    }
                    if self.max_length >= 1 && doc.len() >= self.max_length {
                        continue;
                    }
                    let ref_doc = doc.clone();
                    match Example::new(doc, ref_doc) {
                        Ok(eg) => {
                            self.yielded += 1;
                            return Some(Ok(eg));
                        }
                        Err(err) => {
                            self.done = true;
                            return Some(Err(err));
                        }
                    }
                } else {
                    self.current = None;
                }
            }
            let Some(loc) = self.locs.next() else {
                self.done = true;
                return None;
            };
            match read_jsonl::<JsonlTextRecord>(&loc) {
                Ok(iter) => self.current = Some(Box::new(iter)),
                Err(err) => {
                    self.done = true;
                    return Some(Err(err));
                }
            }
        }
    }
}

/// Streaming plain-text UTF-8 corpus reader (`spacy.PlainTextCorpus.v1`, one line per doc) (`DQ-180`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlainTextCorpus {
    /// Path to a `.txt` file or directory of `.txt` files.
    pub path: PathBuf,
    /// Minimum document token length (`0` = no limit).
    pub min_length: usize,
    /// Maximum document token length (`0` = no limit; documents with `len > max_length` are skipped).
    pub max_length: usize,
}

impl PlainTextCorpus {
    /// Create a new [`PlainTextCorpus`].
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, min_length: usize, max_length: usize) -> Self {
        Self {
            path: path.into(),
            min_length,
            max_length,
        }
    }

    /// Stream [`Example`] items from `.txt` files (one non-empty line per document) (`DQ-180`).
    pub fn iter<'a>(
        &'a self,
        nlp: &'a Language,
    ) -> Result<Box<dyn Iterator<Item = Result<Example>> + 'a>> {
        let locs = walk_corpus(&self.path, &[TXT_FILE_EXT])?;
        Ok(Box::new(PlainTextStreamIter {
            nlp,
            locs: locs.into_iter(),
            reader: None,
            min_length: self.min_length,
            max_length: self.max_length,
            done: false,
        }))
    }

    /// Eagerly collect all [`Example`] items.
    pub fn read(&self, nlp: &Language) -> Result<Vec<Example>> {
        let mut out = Vec::new();
        for item in self.iter(nlp)? {
            out.push(item?);
        }
        Ok(out)
    }
}

struct PlainTextStreamIter<'a> {
    nlp: &'a Language,
    locs: std::vec::IntoIter<PathBuf>,
    reader: Option<BufReader<File>>,
    min_length: usize,
    max_length: usize,
    done: bool,
}

impl Iterator for PlainTextStreamIter<'_> {
    type Item = Result<Example>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.done {
                return None;
            }
            if let Some(reader) = self.reader.as_mut() {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        self.reader = None;
                    }
                    Ok(_) => {
                        let trimmed = line.trim_end_matches(['\r', '\n']);
                        if trimmed.is_empty() {
                            continue;
                        }
                        let doc = match self.nlp.make_doc(trimmed) {
                            Ok(d) => d,
                            Err(err) => {
                                self.done = true;
                                return Some(Err(err));
                            }
                        };
                        if self.min_length >= 1 && doc.len() < self.min_length {
                            continue;
                        }
                        if self.max_length >= 1 && doc.len() > self.max_length {
                            continue;
                        }
                        let ref_doc = doc.clone();
                        match Example::new(doc, ref_doc) {
                            Ok(eg) => return Some(Ok(eg)),
                            Err(err) => {
                                self.done = true;
                                return Some(Err(err));
                            }
                        }
                    }
                    Err(err) => {
                        self.done = true;
                        return Some(Err(SpacyError::Io(err)));
                    }
                }
            } else {
                let Some(loc) = self.locs.next() else {
                    self.done = true;
                    return None;
                };
                match File::open(&loc) {
                    Ok(file) => self.reader = Some(BufReader::new(file)),
                    Err(err) => {
                        self.done = true;
                        return Some(Err(SpacyError::Io(err)));
                    }
                }
            }
        }
    }
}

/// Read pre-initialized component labels from a JSON file (`spacy.read_labels.v1`).
///
/// If `require == false` and `path` does not exist, returns `Ok(None)`.
pub fn read_labels(
    path: impl AsRef<Path>,
    require: bool,
) -> Result<Option<BTreeMap<String, Vec<String>>>> {
    let p = path.as_ref();
    if !require && !p.exists() {
        return Ok(None);
    }
    let data: BTreeMap<String, Vec<String>> = read_json(p)?;
    Ok(Some(data))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_ml::blank;

    use super::*;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_training_corpus_{name}_{}_{id}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn corpus_types_are_send_and_sync() {
        assert_send_sync::<CorpusConfig>();
        assert_send_sync::<Corpus>();
        assert_send_sync::<JsonlCorpus>();
        assert_send_sync::<PlainTextCorpus>();
    }

    #[test]
    fn corpus_recursive_dir_limit_shuffle_and_empty_dir_w090() {
        let nlp = blank("xx").unwrap();
        let dir = temp_dir("spacy_docs");
        let sub = dir.join("nested");
        let hidden = dir.join(".hidden");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&hidden).unwrap();

        let mut bin1 = DocBin::new();
        bin1.add(&nlp.make_doc("alpha one").unwrap()).unwrap();
        bin1.add(&nlp.make_doc("beta two").unwrap()).unwrap();
        bin1.to_disk(dir.join("a.spacy")).unwrap();

        let mut bin2 = DocBin::new();
        bin2.add(&nlp.make_doc("gamma three").unwrap()).unwrap();
        bin2.to_disk(sub.join("b.spacy")).unwrap();

        // Hidden dir file must be ignored.
        let mut bin_hidden = DocBin::new();
        bin_hidden.add(&nlp.make_doc("secret").unwrap()).unwrap();
        bin_hidden.to_disk(hidden.join("c.spacy")).unwrap();

        let corpus = Corpus::new(CorpusConfig::new(&dir));
        let all = corpus.read(&nlp).unwrap();
        let texts: Vec<&str> = all.iter().map(Example::text).collect();
        assert_eq!(texts, vec!["alpha one", "beta two", "gamma three"]);

        let mut lim_cfg = CorpusConfig::new(&dir);
        lim_cfg.limit = 2;
        assert_eq!(Corpus::new(lim_cfg).read(&nlp).unwrap().len(), 2);

        let mut shuf_cfg = CorpusConfig::new(&dir);
        shuf_cfg.shuffle = true;
        shuf_cfg.seed = Some(123);
        let s1: Vec<String> = Corpus::new(shuf_cfg.clone())
            .read(&nlp)
            .unwrap()
            .into_iter()
            .map(|e| e.text().to_string())
            .collect();
        let s2: Vec<String> = Corpus::new(shuf_cfg)
            .read(&nlp)
            .unwrap()
            .into_iter()
            .map(|e| e.text().to_string())
            .collect();
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 3);

        // Existing empty directory emits W090 and returns empty vec.
        let empty = temp_dir("empty_spacy");
        assert!(
            Corpus::new(CorpusConfig::new(&empty))
                .read(&nlp)
                .unwrap()
                .is_empty()
        );

        // Missing path returns IO error.
        let missing = dir.join("does_not_exist.spacy");
        assert!(matches!(
            Corpus::new(CorpusConfig::new(missing)).read(&nlp),
            Err(SpacyError::Io(_))
        ));

        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&empty).unwrap();
    }

    #[test]
    fn jsonl_and_plain_text_corpora_stream_with_length_filters() {
        let nlp = blank("xx").unwrap();
        let dir = temp_dir("text_corpora");

        let jsonl_path = dir.join("train.jsonl");
        std::fs::write(
            &jsonl_path,
            "{\"text\": \"one\"}\n{\"text\": \"one two three\"}\n{\"text\": \"one two three four five\"}\n",
        )
        .unwrap();
        let jc = JsonlCorpus::new(&jsonl_path, 2, 5, 0);
        let j_exs = jc.read(&nlp).unwrap();
        assert_eq!(j_exs.len(), 1);
        assert_eq!(j_exs[0].text(), "one two three");

        let txt_path = dir.join("train.txt");
        std::fs::write(&txt_path, "a\n\na b c\na b c d e\n").unwrap();
        let pt = PlainTextCorpus::new(&txt_path, 2, 4);
        let t_exs = pt.read(&nlp).unwrap();
        assert_eq!(t_exs.len(), 1);
        assert_eq!(t_exs[0].text(), "a b c");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
