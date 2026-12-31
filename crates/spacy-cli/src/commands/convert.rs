//! `spacy convert` subcommand supporting CoNLL-U, CoNLL, NER, IOB, spaCy v2 JSON, JSONL,
//! and `.spacy` DocBin inputs.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy::attrs::AttrId;
use spacy::error::{Result, SpacyError};
use spacy::serde::{json_dumps, json_loads, read_json};
use spacy::tokens::{Doc, DocBin, SpanRecord, TokenAttrValue};
use spacy::training::{iob_to_biluo, offsets_to_biluo_tags, tags_to_entities};
use spacy::vocab::Vocab;

use crate::cli_io::CliIo;
use crate::common::{cli_blank_model, cli_load_model_with_ops, walk_directory};

// DD:DQ-221 — Implement deterministic convert supporting conllu/conllubio/conll/ner/iob/json/jsonl/.spacy into .spacy DocBin or JSON.
// DD:DQ-350 — Enforce 256 MiB CoNLL-U input cap and explicit InvalidInput rejection on out-of-bounds HEAD and reversed/overlapping MWT ranges.

/// Maximum single CoNLL-U input size accepted by `spacy convert` (256 MiB).
pub const MAX_CONLLU_INPUT_BYTES: usize = 256 * 1024 * 1024;

const DOC_DELIMITER: &str = "-DOCSTART- -X- O O";

/// Arguments for `spacy convert`.
#[derive(Debug, Clone)]
pub struct ConvertArgs {
    /// Input file or directory.
    pub input_path: PathBuf,
    /// Output directory or `"-"` for stdout (JSON only).
    pub output_dir: PathBuf,
    /// Output file type: `"spacy"` or `"json"`.
    pub file_type: String,
    /// Number of sentences per document (`0` = no grouping split).
    pub n_sents: usize,
    /// Segment sentences automatically (for `-c ner` / `conll`).
    pub seg_sents: bool,
    /// Optional base pipeline for sentence segmentation (`-b` / `--model`).
    pub model: Option<String>,
    /// Append morphology features to fine-grained tags (`-m`).
    pub morphology: bool,
    /// Merge CoNLL-U multiword subtokens (`-T`).
    pub merge_subtokens: bool,
    /// Converter name or `"auto"`.
    pub converter: String,
    /// Optional JSON NER label mapping file (`-nm`).
    pub ner_map: Option<PathBuf>,
    /// Optional language code (`-l`).
    pub lang: Option<String>,
    /// Concatenate all input files into one output file (`-C`).
    pub concatenate: bool,
}

/// Execute `spacy convert`.
pub fn run_convert(args: &ConvertArgs, io: &CliIo) -> Result<()> {
    let is_stdout = args.output_dir.as_os_str() == "-";
    let file_type = args.file_type.as_str();
    if file_type != "spacy" && file_type != "json" {
        return Err(SpacyError::InvalidInput(format!(
            "Unsupported --file-type '{file_type}': expected 'spacy' or 'json'."
        )));
    }
    if is_stdout && file_type != "json" {
        return Err(SpacyError::InvalidInput(format!(
            "Can't write .{file_type} data to stdout. Please specify an output directory."
        )));
    }
    if !args.input_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Input path not found: '{}'",
            args.input_path.display()
        )));
    }
    if !is_stdout && !args.output_dir.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Output directory not found: '{}'",
            args.output_dir.display()
        )));
    }

    let ner_map: Option<BTreeMap<String, String>> = match &args.ner_map {
        Some(path) => {
            if !path.is_file() {
                return Err(SpacyError::InvalidInput(format!(
                    "NER map file not found: '{}'",
                    path.display()
                )));
            }
            Some(read_json(path)?)
        }
        None => None,
    };

    let resolved_converter = resolve_converter(&args.converter, &args.input_path)?;
    let input_files = if args.input_path.is_dir() {
        let suffix = if args.converter == "auto" {
            None
        } else {
            Some(resolved_converter.as_str())
        };
        let files = walk_directory(&args.input_path, suffix)?;
        if files.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "No matching input files found in directory '{}'",
                args.input_path.display()
            )));
        }
        files
    } else {
        vec![args.input_path.clone()]
    };

    let lang = args.lang.as_deref().unwrap_or("xx");
    let nlp = match &args.model {
        Some(m) => cli_load_model_with_ops(m, None)?,
        None => cli_blank_model(lang)?,
    };
    let vocab = Arc::clone(nlp.vocab());

    let mut per_file_docs: Vec<(PathBuf, Vec<Doc>)> = Vec::new();
    for path in &input_files {
        let conv = if args.converter == "auto" {
            resolve_converter("auto", path)?
        } else {
            resolved_converter.clone()
        };
        let docs = convert_file(
            path,
            &conv,
            &nlp,
            Arc::clone(&vocab),
            args,
            ner_map.as_ref(),
        )?;
        per_file_docs.push((path.clone(), docs));
    }

    if args.concatenate {
        let mut all_docs = Vec::new();
        for (_, docs) in per_file_docs {
            all_docs.extend(docs);
        }
        per_file_docs = vec![(args.input_path.clone(), all_docs)];
    }

    for (input_loc, docs) in per_file_docs {
        if file_type == "json" {
            let json_doc = docs_to_v2_json(&docs, 0)?;
            let serialized = json_dumps(&vec![json_doc])?;
            if is_stdout {
                io.println(&serialized)?;
            } else {
                let out_path =
                    compute_output_path(&args.input_path, &input_loc, &args.output_dir, "json");
                ensure_parent_dir(&out_path)?;
                fs::write(&out_path, serialized)?;
                io.println(&format!(
                    "Generated output file ({} documents): {}",
                    docs.len(),
                    out_path.display()
                ))?;
            }
        } else {
            let mut db = DocBin::with_options(DocBin::new().attrs(), true)?;
            for doc in &docs {
                db.add(doc)?;
            }
            let out_path =
                compute_output_path(&args.input_path, &input_loc, &args.output_dir, "spacy");
            ensure_parent_dir(&out_path)?;
            db.to_disk(&out_path)?;
            io.println(&format!(
                "Generated output file ({} documents): {}",
                docs.len(),
                out_path.display()
            ))?;
        }
    }

    Ok(())
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn compute_output_path(
    input_root: &Path,
    input_loc: &Path,
    output_dir: &Path,
    ext: &str,
) -> PathBuf {
    if input_loc != input_root
        && let Ok(rel) = input_loc.strip_prefix(input_root)
    {
        return output_dir.join(rel).with_extension(ext);
    }
    let stem = input_loc
        .file_name()
        .map_or_else(|| PathBuf::from("output"), PathBuf::from);
    output_dir.join(stem).with_extension(ext)
}

fn is_supported_converter(name: &str) -> bool {
    matches!(
        name,
        "conllu" | "conllubio" | "conll" | "ner" | "iob" | "json" | "jsonl" | "spacy"
    )
}

fn resolve_converter(requested: &str, input_path: &Path) -> Result<String> {
    let sample_path = if input_path.is_dir() {
        let all_files = walk_directory(input_path, None)?;
        if all_files.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "No input files in directory '{}'",
                input_path.display()
            )));
        }
        if requested == "auto" {
            let exts: BTreeSet<String> = all_files
                .iter()
                .filter_map(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(str::to_lowercase)
                })
                .collect();
            if exts.len() > 1 {
                let joined: Vec<String> = exts.into_iter().collect();
                return Err(SpacyError::InvalidInput(format!(
                    "All input files in directory must share the same extension, found: {}",
                    joined.join(", ")
                )));
            }
        }
        all_files[0].clone()
    } else {
        input_path.to_path_buf()
    };

    let mut conv = if requested == "auto" {
        sample_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_lowercase)
            .ok_or_else(|| {
                SpacyError::InvalidInput(format!(
                    "Cannot auto-detect converter for '{}' (missing file extension).",
                    sample_path.display()
                ))
            })?
    } else {
        requested.to_lowercase()
    };

    if conv == "ner" || conv == "iob" {
        let raw = fs::read_to_string(&sample_path)?;
        if let Some(detected) = autodetect_ner_format(&raw) {
            conv = detected.to_string();
        }
    }

    if !is_supported_converter(&conv) {
        return Err(SpacyError::InvalidInput(format!(
            "Unsupported converter '{conv}'. Supported: conllu, conllubio, conll, ner, iob, json, jsonl, spacy."
        )));
    }
    Ok(conv)
}

fn autodetect_ner_format(input_data: &str) -> Option<&'static str> {
    let mut ner_hits = 0usize;
    let mut iob_hits = 0usize;
    for line in input_data.lines().take(20) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == DOC_DELIMITER {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.iter().any(|t| {
            t.contains('|')
                && (t.ends_with("|O")
                    || t.contains("|B-")
                    || t.contains("|I-")
                    || t.contains("|L-")
                    || t.contains("|U-"))
        }) {
            iob_hits += 1;
        }
        if tokens.len() >= 2
            && let Some(last) = tokens.last()
            && (*last == "O"
                || last.starts_with("B-")
                || last.starts_with("I-")
                || last.starts_with("L-")
                || last.starts_with("U-"))
        {
            ner_hits += 1;
        }
    }
    if iob_hits == 0 && ner_hits > 0 {
        Some("ner")
    } else if ner_hits == 0 && iob_hits > 0 {
        Some("iob")
    } else {
        None
    }
}

fn convert_file(
    path: &Path,
    converter: &str,
    nlp: &spacy::Language,
    vocab: Arc<Vocab>,
    args: &ConvertArgs,
    ner_map: Option<&BTreeMap<String, String>>,
) -> Result<Vec<Doc>> {
    match converter {
        "spacy" => {
            let db = DocBin::from_disk(path)?;
            db.get_docs(vocab)
        }
        "conllu" | "conllubio" => {
            let meta = fs::metadata(path)?;
            if meta.len() > MAX_CONLLU_INPUT_BYTES as u64 {
                return Err(SpacyError::InvalidInput(format!(
                    "CoNLL-U input file '{}' ({} bytes) exceeds maximum size limit of {MAX_CONLLU_INPUT_BYTES} bytes.",
                    path.display(),
                    meta.len()
                )));
            }
            let raw = fs::read_to_string(path)?;
            parse_conllu(
                &raw,
                vocab,
                args.n_sents,
                args.morphology,
                args.merge_subtokens,
                ner_map,
            )
        }
        "conll" | "ner" => {
            let raw = fs::read_to_string(path)?;
            parse_conll_ner(&raw, nlp, vocab, args.n_sents, args.seg_sents, ner_map)
        }
        "iob" => {
            let raw = fs::read_to_string(path)?;
            parse_iob(&raw, vocab, args.n_sents, ner_map)
        }
        "json" => {
            let raw = fs::read_to_string(path)?;
            parse_spacy_v2_json(&raw, nlp, vocab)
        }
        "jsonl" => {
            let raw = fs::read_to_string(path)?;
            parse_jsonl(&raw, nlp, vocab)
        }
        other => Err(SpacyError::InvalidInput(format!(
            "Unsupported converter '{other}'."
        ))),
    }
}

fn parse_conllu(
    raw: &str,
    vocab: Arc<Vocab>,
    n_sents: usize,
    append_morphology: bool,
    merge_subtokens: bool,
    ner_map: Option<&BTreeMap<String, String>>,
) -> Result<Vec<Doc>> {
    parse_conllu_with_limit(
        raw,
        vocab,
        n_sents,
        append_morphology,
        merge_subtokens,
        ner_map,
        MAX_CONLLU_INPUT_BYTES,
    )
}

fn parse_conllu_with_limit(
    raw: &str,
    vocab: Arc<Vocab>,
    n_sents: usize,
    append_morphology: bool,
    merge_subtokens: bool,
    ner_map: Option<&BTreeMap<String, String>>,
    max_input_bytes: usize,
) -> Result<Vec<Doc>> {
    if raw.len() > max_input_bytes {
        return Err(SpacyError::InvalidInput(format!(
            "CoNLL-U input length {} exceeds maximum limit of {max_input_bytes} bytes.",
            raw.len()
        )));
    }
    let normalized = raw.replace("\r\n", "\n");
    let mut sentences: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in normalized.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                sentences.push(std::mem::take(&mut current));
            }
        } else if !trimmed.starts_with('#') {
            current.push(trimmed);
        }
    }
    if !current.is_empty() {
        sentences.push(current);
    }

    let has_any_ner = sentences.iter().any(|lines| {
        lines.iter().any(|line| {
            let parts: Vec<&str> = line.split('\t').collect();
            parts.len() >= 10 && extract_misc_ner_tag(parts[9]).is_some()
        })
    });

    let mut sent_docs = Vec::with_capacity(sentences.len());
    for lines in sentences {
        let doc = conllu_sentence_to_doc(
            Arc::clone(&vocab),
            &lines,
            append_morphology,
            merge_subtokens,
            has_any_ner,
            ner_map,
        )?;
        sent_docs.push(doc);
    }

    group_sentence_docs(sent_docs, n_sents, vocab)
}

fn extract_misc_ner_tag(misc: &str) -> Option<(Option<char>, Option<String>)> {
    for part in misc.split('|') {
        let cleaned = part
            .strip_prefix("name=")
            .or_else(|| part.strip_prefix("NE="))
            .unwrap_or(part);
        if cleaned == "O" {
            return Some((None, None));
        }
        let mut chars = cleaned.chars();
        if let (Some(prefix), Some('-')) = (chars.next(), chars.next())
            && matches!(prefix, 'B' | 'I' | 'L' | 'U')
        {
            let rest = chars.as_str();
            if !rest.is_empty()
                && rest
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
            {
                return Some((Some(prefix), Some(rest.to_string())));
            }
        }
    }
    None
}

fn conllu_sentence_to_doc(
    vocab: Arc<Vocab>,
    lines: &[&str],
    append_morphology: bool,
    merge_subtokens: bool,
    set_ents: bool,
    ner_map: Option<&BTreeMap<String, String>>,
) -> Result<Doc> {
    let mut words: Vec<String> = Vec::new();
    let mut spaces: Vec<bool> = Vec::new();
    let mut tags: Vec<String> = Vec::new();
    let mut poses: Vec<String> = Vec::new();
    let mut morphs: Vec<String> = Vec::new();
    let mut lemmas: Vec<String> = Vec::new();
    let mut heads: Vec<usize> = Vec::new();
    let mut deps: Vec<String> = Vec::new();
    let mut raw_iob: Vec<String> = Vec::new();
    let mut subtok_ranges: Vec<(usize, usize, String, bool)> = Vec::new();
    let mut covered_mwt_ids: BTreeSet<usize> = BTreeSet::new();

    let mut active_subtok: Option<(usize, String, bool)> = None;

    for &line in lines {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 10 {
            return Err(SpacyError::InvalidInput(format!(
                "Invalid CoNLL-U line (expected 10 tab-separated columns, got {}): '{line}'",
                parts.len()
            )));
        }
        let id_str = parts[0];
        let word = parts[1];
        let lemma = parts[2];
        let pos = parts[3];
        let tag = parts[4];
        let morph = parts[5];
        let head_str = parts[6];
        let dep = parts[7];
        let misc = parts[9];

        if id_str.contains('.') {
            continue;
        }
        if let Some((start_s, end_s)) = id_str.split_once('-') {
            let start_id: usize = start_s.parse().map_err(|_| {
                SpacyError::InvalidInput(format!("Invalid CoNLL-U multiword ID '{id_str}'"))
            })?;
            let end_id: usize = end_s.parse().map_err(|_| {
                SpacyError::InvalidInput(format!("Invalid CoNLL-U multiword ID '{id_str}'"))
            })?;
            if start_id == 0 || end_id < start_id {
                return Err(SpacyError::InvalidInput(format!(
                    "Invalid reversed or zero-based CoNLL-U multiword token range '{id_str}'."
                )));
            }
            for wid in start_id..=end_id {
                if !covered_mwt_ids.insert(wid) {
                    return Err(SpacyError::InvalidInput(format!(
                        "Overlapping CoNLL-U multiword token range '{id_str}' at token ID {wid}."
                    )));
                }
            }
            let space_after = !misc.contains("SpaceAfter=No");
            subtok_ranges.push((start_id - 1, end_id, word.to_string(), space_after));
            active_subtok = Some((end_id, word.to_string(), space_after));
            continue;
        }

        let token_id: usize = id_str.parse().map_err(|_| {
            SpacyError::InvalidInput(format!("Invalid CoNLL-U token ID '{id_str}'"))
        })?;
        if token_id == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "CoNLL-U token IDs must be >= 1.",
            )));
        }
        let idx = words.len();

        let space = if let Some((end_id, _, subtok_space)) = &active_subtok {
            if token_id == *end_id {
                let s = *subtok_space;
                active_subtok = None;
                s
            } else {
                false
            }
        } else {
            !misc.contains("SpaceAfter=No")
        };

        let head_idx = if head_str == "0" || head_str == "_" {
            idx
        } else {
            let h: usize = head_str.parse().map_err(|_| {
                SpacyError::InvalidInput(format!("Invalid CoNLL-U head '{head_str}'"))
            })?;
            h - 1
        };
        let eff_pos = if pos == "_" { "" } else { pos };
        let eff_tag = if tag == "_" { eff_pos } else { tag };
        let eff_morph = if morph == "_" { "" } else { morph };
        let eff_lemma = if lemma == "_" { word } else { lemma };
        let eff_dep = if dep.eq_ignore_ascii_case("root") {
            "ROOT"
        } else if dep == "_" {
            ""
        } else {
            dep
        };

        let final_tag = if append_morphology && !eff_morph.is_empty() {
            format!("{eff_tag}__{eff_morph}")
        } else {
            eff_tag.to_string()
        };

        words.push(word.to_string());
        spaces.push(space);
        poses.push(eff_pos.to_string());
        tags.push(final_tag);
        morphs.push(eff_morph.to_string());
        lemmas.push(eff_lemma.to_string());
        heads.push(head_idx);
        deps.push(eff_dep.to_string());

        if set_ents {
            let iob_tag = match extract_misc_ner_tag(misc) {
                Some((Some(prefix), Some(mut label))) => {
                    if let Some(map) = ner_map
                        && let Some(mapped) = map.get(&label)
                    {
                        label = mapped.clone();
                    }
                    if label.is_empty() {
                        String::from("O")
                    } else {
                        format!("{prefix}-{label}")
                    }
                }
                _ => String::from("O"),
            };
            raw_iob.push(iob_tag);
        }
    }

    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let mut doc = Doc::from_words(Arc::clone(&vocab), &word_refs, Some(&spaces))?;
    let n = doc.len();
    for i in 0..n {
        if let Some(mut tok) = doc.token_mut(i) {
            tok.set_sent_start(Some(i == 0))?;
            if !poses[i].is_empty() {
                tok.set_pos_str(&poses[i])?;
            }
            if !tags[i].is_empty() {
                tok.set_tag_str(&tags[i])?;
            }
            if !morphs[i].is_empty() {
                tok.set_morph_str(&morphs[i])?;
            }
            if !lemmas[i].is_empty() {
                tok.set_lemma_str(&lemmas[i])?;
            }
        }
    }
    for (i, dep) in deps.iter().enumerate() {
        if !dep.is_empty()
            && let Some(mut tok) = doc.token_mut(i)
        {
            tok.set_dep_str(dep)?;
        }
    }
    for &(start, end, _, _) in &subtok_ranges {
        if end > n {
            return Err(SpacyError::InvalidInput(format!(
                "CoNLL-U multiword token range {}-{end} is out of bounds for sentence of length {n}.",
                start + 1
            )));
        }
    }
    for (i, &h) in heads.iter().enumerate() {
        if h >= n {
            return Err(SpacyError::InvalidInput(format!(
                "CoNLL-U head index {} for token {} is out of bounds for sentence of length {n}.",
                h + 1,
                i + 1
            )));
        }
        doc.set_head(i, h)?;
    }
    if set_ents && !raw_iob.is_empty() {
        let iob_refs: Vec<&str> = raw_iob.iter().map(String::as_str).collect();
        let biluo = iob_to_biluo(&iob_refs)?;
        let biluo_refs: Vec<&str> = biluo.iter().map(String::as_str).collect();
        let ents = tags_to_entities(&biluo_refs)?;
        let mut records = Vec::with_capacity(ents.len());
        for (label, start, end) in ents {
            let label_id = vocab.strings().add(&label)?;
            records.push(SpanRecord::with_label(start, end + 1, label_id));
        }
        doc.set_ents(&records, spacy::SetEntsDefault::Outside)?;
    }

    if merge_subtokens && !subtok_ranges.is_empty() {
        // Apply valid subtoken merges via Retokenizer.
        let mut merges: Vec<(usize, usize, BTreeMap<AttrId, TokenAttrValue>)> = Vec::new();
        for (start, end, surface, _space_after) in subtok_ranges {
            if start < end && end <= doc.len() && end - start > 1 {
                let mut attrs = BTreeMap::new();
                attrs.insert(AttrId::Orth, TokenAttrValue::Text(surface));
                merges.push((start, end, attrs));
            }
        }
        if !merges.is_empty() {
            doc.retokenize(|rt| {
                for (start, end, attrs) in merges {
                    rt.merge(start..end, attrs);
                }
                Ok(())
            })?;
        }
    }

    Ok(doc)
}

fn parse_conll_ner(
    raw: &str,
    nlp: &spacy::Language,
    vocab: Arc<Vocab>,
    n_sents: usize,
    seg_sents: bool,
    ner_map: Option<&BTreeMap<String, String>>,
) -> Result<Vec<Doc>> {
    let normalized = raw.replace("\r\n", "\n");
    let has_blank_lines = normalized.contains("\n\n");
    let has_docstart = normalized.contains(DOC_DELIMITER);

    // If neither sentence boundaries nor doc delimiters exist and seg_sents is set, split with Sentencizer.
    let working_text = if !has_blank_lines && seg_sents {
        segment_conll_lines(&normalized, nlp)?
    } else {
        normalized
    };

    let mut docs = Vec::new();
    let doc_blocks: Vec<&str> = if has_docstart {
        working_text.split(DOC_DELIMITER).collect()
    } else {
        vec![working_text.as_str()]
    };

    let mut sent_docs: Vec<Doc> = Vec::new();
    for block in doc_blocks {
        let trimmed_block = block.trim();
        if trimmed_block.is_empty() {
            continue;
        }
        if has_docstart {
            // Preserve explicit document boundaries.
            let mut doc_sents = Vec::new();
            for sent_block in trimmed_block.split("\n\n") {
                if let Some(d) = parse_conll_sentence(sent_block, Arc::clone(&vocab), ner_map)? {
                    doc_sents.push(d);
                }
            }
            if !doc_sents.is_empty() {
                docs.push(concat_docs(&doc_sents, Arc::clone(&vocab))?);
            }
        } else {
            for sent_block in trimmed_block.split("\n\n") {
                if let Some(d) = parse_conll_sentence(sent_block, Arc::clone(&vocab), ner_map)? {
                    sent_docs.push(d);
                }
            }
        }
    }

    if !has_docstart {
        docs = group_sentence_docs(sent_docs, n_sents, vocab)?;
    }
    Ok(docs)
}

fn segment_conll_lines(raw: &str, nlp: &spacy::Language) -> Result<String> {
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != DOC_DELIMITER)
        .collect();
    if lines.is_empty() {
        return Ok(String::new());
    }
    let words: Vec<&str> = lines
        .iter()
        .map(|l| l.split_whitespace().next().unwrap_or(""))
        .collect();
    let mut doc = Doc::from_words(Arc::clone(nlp.vocab()), &words, None)?;
    let sentencizer = spacy::Sentencizer::new("sentencizer");
    spacy::Pipe::call(&sentencizer, &mut doc)?;
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        if i > 0 && doc.get(i).and_then(|t| t.is_sent_start()).unwrap_or(false) {
            out.push('\n');
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(out)
}

fn parse_conll_sentence(
    sent_block: &str,
    vocab: Arc<Vocab>,
    ner_map: Option<&BTreeMap<String, String>>,
) -> Result<Option<Doc>> {
    let lines: Vec<&str> = sent_block
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != DOC_DELIMITER)
        .collect();
    if lines.is_empty() {
        return Ok(None);
    }
    let mut words = Vec::with_capacity(lines.len());
    let mut tags = Vec::with_capacity(lines.len());
    let mut iob = Vec::with_capacity(lines.len());
    for line in &lines {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 2 {
            return Err(SpacyError::domain(
                "E903",
                "The token-per-line NER file is not formatted correctly. Expected at least 2 whitespace-separated columns.",
            ));
        }
        words.push(cols[0]);
        tags.push(if cols.len() > 2 { cols[1] } else { "-" });
        let raw_tag = cols[cols.len() - 1];
        iob.push(apply_ner_map_to_tag(raw_tag, ner_map));
    }

    let mut doc = Doc::from_words(Arc::clone(&vocab), &words, None)?;
    for (i, tag) in tags.iter().enumerate() {
        if let Some(mut tok) = doc.token_mut(i) {
            if *tag != "-" {
                tok.set_tag_str(tag)?;
            }
            tok.set_sent_start(Some(i == 0))?;
        }
    }
    let iob_refs: Vec<&str> = iob.iter().map(String::as_str).collect();
    let biluo = iob_to_biluo(&iob_refs)?;
    let biluo_refs: Vec<&str> = biluo.iter().map(String::as_str).collect();
    let ents = tags_to_entities(&biluo_refs)?;
    let mut records = Vec::with_capacity(ents.len());
    for (label, start, end) in ents {
        let label_id = vocab.strings().add(&label)?;
        records.push(SpanRecord::with_label(start, end + 1, label_id));
    }
    doc.set_ents(&records, spacy::SetEntsDefault::Outside)?;
    Ok(Some(doc))
}

fn parse_iob(
    raw: &str,
    vocab: Arc<Vocab>,
    n_sents: usize,
    ner_map: Option<&BTreeMap<String, String>>,
) -> Result<Vec<Doc>> {
    let mut sent_docs = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut words = Vec::new();
        let mut tags = Vec::new();
        let mut iob = Vec::new();
        for tok in trimmed.split_whitespace() {
            let parts: Vec<&str> = tok.split('|').collect();
            match parts.len() {
                2 => {
                    words.push(parts[0]);
                    tags.push("-");
                    iob.push(apply_ner_map_to_tag(parts[1], ner_map));
                }
                3 => {
                    words.push(parts[0]);
                    tags.push(parts[1]);
                    iob.push(apply_ner_map_to_tag(parts[2], ner_map));
                }
                _ => {
                    return Err(SpacyError::domain(
                        "E902",
                        "The sentence-per-line IOB/IOB2 file is not formatted correctly. Expected 'word|iob' or 'word|tag|iob'.",
                    ));
                }
            }
        }
        let mut doc = Doc::from_words(Arc::clone(&vocab), &words, None)?;
        for (i, tag) in tags.iter().enumerate() {
            if let Some(mut tok) = doc.token_mut(i) {
                if *tag != "-" {
                    tok.set_tag_str(tag)?;
                }
                tok.set_sent_start(Some(i == 0))?;
            }
        }
        let iob_refs: Vec<&str> = iob.iter().map(String::as_str).collect();
        let biluo = iob_to_biluo(&iob_refs)?;
        let biluo_refs: Vec<&str> = biluo.iter().map(String::as_str).collect();
        let ents = tags_to_entities(&biluo_refs)?;
        let mut records = Vec::with_capacity(ents.len());
        for (label, start, end) in ents {
            let label_id = vocab.strings().add(&label)?;
            records.push(SpanRecord::with_label(start, end + 1, label_id));
        }
        doc.set_ents(&records, spacy::SetEntsDefault::Outside)?;
        sent_docs.push(doc);
    }
    group_sentence_docs(sent_docs, n_sents, vocab)
}

fn apply_ner_map_to_tag(tag: &str, ner_map: Option<&BTreeMap<String, String>>) -> String {
    let Some(map) = ner_map else {
        return tag.to_string();
    };
    if let Some((prefix, label)) = tag.split_once('-')
        && let Some(mapped) = map.get(label)
    {
        if mapped.is_empty() {
            return String::from("O");
        }
        return format!("{prefix}-{mapped}");
    }
    tag.to_string()
}

fn group_sentence_docs(sent_docs: Vec<Doc>, n_sents: usize, vocab: Arc<Vocab>) -> Result<Vec<Doc>> {
    if sent_docs.is_empty() {
        return Ok(Vec::new());
    }
    if n_sents == 0 {
        return Ok(vec![concat_docs(&sent_docs, vocab)?]);
    }
    if n_sents == 1 {
        return Ok(sent_docs);
    }
    let mut out = Vec::new();
    for chunk in sent_docs.chunks(n_sents) {
        out.push(concat_docs(chunk, Arc::clone(&vocab))?);
    }
    Ok(out)
}

/// Concatenate multiple sentence [`Doc`]s into one multi-sentence [`Doc`], preserving annotations.
fn concat_docs(docs: &[Doc], vocab: Arc<Vocab>) -> Result<Doc> {
    if docs.len() == 1 {
        let bytes = docs[0].to_bytes(&[])?;
        let mut copy = Doc::new(vocab);
        copy.from_bytes(&bytes, &[])?;
        return Ok(copy);
    }
    let mut words: Vec<String> = Vec::new();
    let mut spaces: Vec<bool> = Vec::new();
    let mut offsets: Vec<usize> = Vec::with_capacity(docs.len());
    for d in docs {
        offsets.push(words.len());
        for tok in d.iter() {
            words.push(tok.text().to_string());
            spaces.push(!tok.whitespace_().is_empty());
        }
    }
    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let mut merged = Doc::from_words(Arc::clone(&vocab), &word_refs, Some(&spaces))?;
    let mut all_ents: Vec<SpanRecord> = Vec::new();

    for (d_idx, d) in docs.iter().enumerate() {
        let base = offsets[d_idx];
        for tok in d.iter() {
            let target_i = base + tok.i();
            if let Some(mut mt) = merged.token_mut(target_i) {
                mt.set_sent_start(Some(tok.i() == 0))?;
                mt.set_pos(tok.pos());
                let tag = tok.tag_()?;
                if !tag.is_empty() {
                    mt.set_tag_str(&tag)?;
                }
                let lemma = tok.lemma_()?;
                if !lemma.is_empty() {
                    mt.set_lemma_str(&lemma)?;
                }
                if tok.morph_id() != 0 {
                    mt.set_morph(tok.morph_id())?;
                }
            }
        }
    }
    for (d_idx, d) in docs.iter().enumerate() {
        let base = offsets[d_idx];
        let has_dep = d.has_annotation(AttrId::Dep);
        if has_dep {
            for tok in d.iter() {
                let target_i = base + tok.i();
                let dep = tok.dep_()?;
                if !dep.is_empty()
                    && let Some(mut mt) = merged.token_mut(target_i)
                {
                    mt.set_dep_str(&dep)?;
                }
            }
            for tok in d.iter() {
                merged.set_head(base + tok.i(), base + tok.head().i())?;
            }
        }
        for ent in d.ents() {
            let mut rec = SpanRecord::with_label(base + ent.start(), base + ent.end(), ent.label());
            rec.kb_id = ent.kb_id();
            all_ents.push(rec);
        }
    }
    if !all_ents.is_empty() {
        merged.set_ents(&all_ents, spacy::SetEntsDefault::Outside)?;
    }
    Ok(merged)
}

#[derive(Debug, Deserialize, Serialize)]
struct V2JsonDoc {
    #[serde(default)]
    id: usize,
    paragraphs: Vec<V2JsonParagraph>,
}

#[derive(Debug, Deserialize, Serialize)]
struct V2JsonParagraph {
    #[serde(default)]
    raw: Option<String>,
    #[serde(default)]
    sentences: Vec<V2JsonSentence>,
    #[serde(default)]
    cats: Vec<V2JsonCat>,
    #[serde(default)]
    entities: Vec<(usize, usize, String)>,
}

#[derive(Debug, Deserialize, Serialize)]
struct V2JsonSentence {
    tokens: Vec<V2JsonToken>,
    #[serde(default)]
    brackets: Vec<BTreeMap<String, String>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct V2JsonToken {
    #[serde(default)]
    id: usize,
    orth: String,
    #[serde(default)]
    space: Option<String>,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    pos: Option<String>,
    #[serde(default)]
    morph: Option<String>,
    #[serde(default)]
    lemma: Option<String>,
    #[serde(default)]
    head: Option<isize>,
    #[serde(default)]
    dep: Option<String>,
    #[serde(default)]
    ner: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct V2JsonCat {
    label: String,
    value: f64,
}

#[derive(Debug, Deserialize)]
struct JsonlRecord {
    text: String,
    #[serde(default)]
    cats: BTreeMap<String, f64>,
    #[serde(default)]
    entities: Vec<(usize, usize, String)>,
    #[serde(default)]
    ents: Vec<(usize, usize, String)>,
}

fn parse_spacy_v2_json(raw: &str, nlp: &spacy::Language, vocab: Arc<Vocab>) -> Result<Vec<Doc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let json_docs: Vec<V2JsonDoc> = if trimmed.starts_with('[') {
        json_loads(trimmed)?
    } else {
        vec![json_loads(trimmed)?]
    };

    let mut out = Vec::new();
    for jdoc in json_docs {
        for para in jdoc.paragraphs {
            if para.sentences.is_empty() {
                if let Some(raw_text) = para.raw {
                    let mut doc = nlp.make_doc(&raw_text)?;
                    apply_cats_and_char_ents(&mut doc, &para.cats, &para.entities, &vocab)?;
                    out.push(doc);
                }
                continue;
            }
            let mut words: Vec<String> = Vec::new();
            let mut spaces: Vec<bool> = Vec::new();
            let mut tags: Vec<Option<String>> = Vec::new();
            let mut poses: Vec<Option<String>> = Vec::new();
            let mut morphs: Vec<Option<String>> = Vec::new();
            let mut lemmas: Vec<Option<String>> = Vec::new();
            let mut heads: Vec<Option<usize>> = Vec::new();
            let mut deps: Vec<Option<String>> = Vec::new();
            let mut ner_tags: Vec<Option<String>> = Vec::new();
            let mut sent_starts: Vec<bool> = Vec::new();

            for sent in &para.sentences {
                let sent_base = words.len();
                for (i, tok) in sent.tokens.iter().enumerate() {
                    let abs_idx = sent_base + i;
                    words.push(tok.orth.clone());
                    let sp = tok.space.as_deref().is_none_or(|s| !s.is_empty());
                    spaces.push(sp);
                    tags.push(tok.tag.clone());
                    poses.push(tok.pos.clone());
                    morphs.push(tok.morph.clone());
                    lemmas.push(tok.lemma.clone());
                    let head_abs = tok.head.map(|rel| {
                        let target = (abs_idx as isize) + rel;
                        if target < 0 { 0 } else { target as usize }
                    });
                    heads.push(head_abs);
                    deps.push(tok.dep.as_ref().map(|d| {
                        if d.eq_ignore_ascii_case("root") {
                            String::from("ROOT")
                        } else {
                            d.clone()
                        }
                    }));
                    ner_tags.push(tok.ner.clone());
                    sent_starts.push(i == 0);
                }
            }

            let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let mut doc = Doc::from_words(Arc::clone(&vocab), &word_refs, Some(&spaces))?;
            let n = doc.len();
            for i in 0..n {
                if let Some(mut mt) = doc.token_mut(i) {
                    mt.set_sent_start(Some(sent_starts[i]))?;
                    if let Some(p) = &poses[i]
                        && !p.is_empty()
                    {
                        mt.set_pos_str(p)?;
                    }
                    if let Some(t) = &tags[i]
                        && !t.is_empty()
                    {
                        mt.set_tag_str(t)?;
                    }
                    if let Some(m) = &morphs[i]
                        && !m.is_empty()
                    {
                        mt.set_morph_str(m)?;
                    }
                    if let Some(l) = &lemmas[i]
                        && !l.is_empty()
                    {
                        mt.set_lemma_str(l)?;
                    }
                }
            }
            for (i, d_opt) in deps.iter().enumerate() {
                if let Some(d) = d_opt
                    && !d.is_empty()
                    && let Some(mut mt) = doc.token_mut(i)
                {
                    mt.set_dep_str(d)?;
                }
            }
            for (i, h_opt) in heads.iter().enumerate() {
                if let Some(h) = h_opt
                    && *h < n
                {
                    doc.set_head(i, *h)?;
                }
            }

            if ner_tags.iter().any(Option::is_some) {
                let raw_tags: Vec<&str> = ner_tags
                    .iter()
                    .map(|t| t.as_deref().unwrap_or("O"))
                    .collect();
                let biluo = iob_to_biluo(&raw_tags)?;
                let biluo_refs: Vec<&str> = biluo.iter().map(String::as_str).collect();
                let ents = tags_to_entities(&biluo_refs)?;
                let mut recs = Vec::with_capacity(ents.len());
                for (label, s, e) in ents {
                    let lid = vocab.strings().add(&label)?;
                    recs.push(SpanRecord::with_label(s, e + 1, lid));
                }
                doc.set_ents(&recs, spacy::SetEntsDefault::Outside)?;
            } else if !para.entities.is_empty() {
                apply_cats_and_char_ents(&mut doc, &[], &para.entities, &vocab)?;
            }
            for cat in &para.cats {
                doc.cats_mut().insert(cat.label.clone(), cat.value);
            }
            out.push(doc);
        }
    }
    Ok(out)
}

fn apply_cats_and_char_ents(
    doc: &mut Doc,
    cats: &[V2JsonCat],
    entities: &[(usize, usize, String)],
    vocab: &Vocab,
) -> Result<()> {
    for cat in cats {
        doc.cats_mut().insert(cat.label.clone(), cat.value);
    }
    if !entities.is_empty() {
        let mut recs = Vec::new();
        for (start_char, end_char, label) in entities {
            if let Some(span) =
                doc.char_span(*start_char, *end_char, spacy::AlignmentMode::Contract)?
            {
                let lid = vocab.strings().add(label)?;
                recs.push(SpanRecord::with_label(span.start(), span.end(), lid));
            }
        }
        if !recs.is_empty() {
            doc.set_ents(&recs, spacy::SetEntsDefault::Outside)?;
        }
    }
    Ok(())
}

fn parse_jsonl(raw: &str, nlp: &spacy::Language, vocab: Arc<Vocab>) -> Result<Vec<Doc>> {
    let mut docs = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: JsonlRecord = json_loads(trimmed)?;
        let mut doc = nlp.make_doc(&rec.text)?;
        for (k, v) in rec.cats {
            doc.cats_mut().insert(k, v);
        }
        let ents = if !rec.entities.is_empty() {
            rec.entities
        } else {
            rec.ents
        };
        apply_cats_and_char_ents(&mut doc, &[], &ents, &vocab)?;
        docs.push(doc);
    }
    Ok(docs)
}

fn docs_to_v2_json(docs: &[Doc], doc_id: usize) -> Result<V2JsonDoc> {
    let mut paragraphs = Vec::with_capacity(docs.len());
    for doc in docs {
        let cats: Vec<V2JsonCat> = doc
            .cats()
            .iter()
            .map(|(k, &v)| V2JsonCat {
                label: k.clone(),
                value: v,
            })
            .collect();
        let mut ent_tuples: Vec<(usize, usize, String)> = Vec::new();
        for ent in doc.ents() {
            ent_tuples.push((ent.start_char(), ent.end_char(), ent.label_()?.to_string()));
        }
        let ent_refs: Vec<(usize, usize, &str)> = ent_tuples
            .iter()
            .map(|(s, e, l)| (*s, *e, l.as_str()))
            .collect();
        let biluo = offsets_to_biluo_tags(doc, &ent_refs)?;

        let has_tag = doc.has_annotation(AttrId::Tag);
        let has_pos = doc.has_annotation(AttrId::Pos);
        let has_morph = doc.has_annotation(AttrId::Morph);
        let has_lemma = doc.has_annotation(AttrId::Lemma);
        let has_dep = doc.has_annotation(AttrId::Dep);
        let has_ent = doc.has_annotation(AttrId::EntIob);

        let sent_ranges: Vec<(usize, usize)> = if doc.is_empty() {
            Vec::new()
        } else if let Ok(sents) = doc.sents() {
            sents.iter().map(|s| (s.start(), s.end())).collect()
        } else {
            vec![(0, doc.len())]
        };

        let mut sentences = Vec::with_capacity(sent_ranges.len());
        for (s_start, s_end) in sent_ranges {
            let mut tokens = Vec::with_capacity(s_end.saturating_sub(s_start));
            for i in s_start..s_end {
                if let Some(tok) = doc.get(i) {
                    let head_rel = if has_dep {
                        Some((tok.head().i() as isize) - (i as isize))
                    } else {
                        None
                    };
                    let dep_str = if has_dep {
                        Some(tok.dep_()?.to_string())
                    } else {
                        None
                    };
                    tokens.push(V2JsonToken {
                        id: i,
                        orth: tok.text().to_string(),
                        space: Some(tok.whitespace_().to_string()),
                        tag: if has_tag {
                            Some(tok.tag_()?.to_string())
                        } else {
                            None
                        },
                        pos: if has_pos {
                            Some(tok.pos_().to_string())
                        } else {
                            None
                        },
                        morph: if has_morph {
                            let m = tok.morph()?.to_string();
                            Some(m)
                        } else {
                            None
                        },
                        lemma: if has_lemma {
                            Some(tok.lemma_()?.to_string())
                        } else {
                            None
                        },
                        head: head_rel,
                        dep: dep_str,
                        ner: if has_ent { biluo.get(i).cloned() } else { None },
                    });
                }
            }
            sentences.push(V2JsonSentence {
                tokens,
                brackets: Vec::new(),
            });
        }

        paragraphs.push(V2JsonParagraph {
            raw: Some(doc.text().to_string()),
            sentences,
            cats,
            entities: ent_tuples,
        });
    }
    Ok(V2JsonDoc {
        id: doc_id,
        paragraphs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conllu_rejects_oversized_input_bad_head_and_reversed_or_overlapping_mwt() {
        assert_eq!(MAX_CONLLU_INPUT_BYTES, 256 * 1024 * 1024);
        let vocab = Arc::new(Vocab::new());

        // 1. Input size limit exceeded
        let valid_line = "1\tHello\thello\tINTJ\tUH\t_\t0\troot\t_\t_\n";
        let err = parse_conllu_with_limit(
            valid_line,
            Arc::clone(&vocab),
            0,
            false,
            false,
            None,
            valid_line.len() - 1,
        )
        .unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        // 2. Out-of-bounds HEAD rejected
        let bad_head = "1\tHello\thello\tINTJ\tUH\t_\t9\troot\t_\t_\n";
        let err = parse_conllu(bad_head, Arc::clone(&vocab), 0, false, false, None).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        // 3. Reversed MWT range rejected
        let reversed_mwt = "2-1\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n1\tde\tde\tADP\t_\t_\t2\tcase\t_\t_\n2\tel\tel\tDET\t_\t_\t0\troot\t_\t_\n";
        let err =
            parse_conllu(reversed_mwt, Arc::clone(&vocab), 0, false, false, None).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        // 4. Overlapping MWT ranges rejected
        let overlapping_mwt = "1-2\tab\t_\t_\t_\t_\t_\t_\t_\t_\n2-3\tbc\t_\t_\t_\t_\t_\t_\t_\t_\n1\ta\ta\tNOUN\t_\t_\t0\troot\t_\t_\n2\tb\tb\tNOUN\t_\t_\t1\tdep\t_\t_\n3\tc\tc\tNOUN\t_\t_\t1\tdep\t_\t_\n";
        let err =
            parse_conllu(overlapping_mwt, Arc::clone(&vocab), 0, false, false, None).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
    }
}
