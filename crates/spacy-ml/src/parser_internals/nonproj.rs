//! Pseudo-projective dependency tree deprojectivization matching
//! `spacy/pipeline/_parser_internals/nonproj.pyx` (`DQ-151`, `F-1`).

use std::collections::VecDeque;

use spacy_core::tokens::doc::Doc;
use spacy_infra::error::Result;

// DD:DQ-151 — Implement Nivre & Nilsson (2005) HEAD-scheme deprojectivization for DependencyParser postprocessing.

/// Delimiter separating base dependency label from decorated head label (`"X||Y"`).
pub const DELIMITER: &str = "||";

/// Return `true` if `label` carries a pseudo-projective head decoration (`"||"`).
#[must_use]
pub fn is_decorated(label: &str) -> bool {
    label.contains(DELIMITER)
}

/// Split a possibly decorated dependency label `"X||Y"` into `(base_label, head_label)`.
///
/// Returns `(label, "")` when no delimiter is present.
#[must_use]
pub fn decompose(label: &str) -> (&str, &str) {
    match label.split_once(DELIMITER) {
        Some((base, head)) => (base, head),
        None => (label, ""),
    }
}

/// Reattach arcs carrying decorated labels `"X||Y"` via top-down, left-to-right BFS
/// starting from each decorated token's current head, stripping the decoration afterward.
///
/// Matches `spacy/pipeline/_parser_internals/nonproj.pyx::deprojectivize`.
pub fn deprojectivize(doc: &mut Doc) -> Result<()> {
    let len = doc.len();
    if len == 0 {
        return Ok(());
    }

    let mut reattached_any = false;
    for i in 0..len {
        let Some(tok) = doc.get(i) else {
            continue;
        };
        let dep_id = tok.dep();
        if dep_id == 0 {
            continue;
        }
        let label = doc.vocab().strings().get(dep_id)?;
        if let Some((new_label, head_label)) = label.split_once(DELIMITER) {
            let current_head = tok.head().i();
            let new_head = find_new_head(doc, i, current_head, head_label)?;
            let new_label_owned = new_label.to_string();
            doc.set_head(i, new_head)?;
            if let Some(mut tm) = doc.token_mut(i) {
                tm.set_dep_str(&new_label_owned)?;
            }
            reattached_any = true;
        }
    }

    if reattached_any {
        doc.set_sent_starts_from_heads();
    }
    Ok(())
}

/// Top-down, left-to-right breadth-first search for the first non-space descendant of
/// `start_head` (excluding `token_idx`) whose dependency label equals `head_label`.
fn find_new_head(
    doc: &Doc,
    token_idx: usize,
    start_head: usize,
    head_label: &str,
) -> Result<usize> {
    let len = doc.len();
    let mut visited = vec![false; len];
    let mut queue = VecDeque::new();
    visited[start_head] = true;
    queue.push_back(start_head);

    while let Some(q_idx) = queue.pop_front() {
        let Some(q_tok) = doc.get(q_idx) else {
            continue;
        };
        for child in q_tok.children() {
            let c_idx = child.i();
            if child.is_space() || c_idx == token_idx || visited[c_idx] {
                continue;
            }
            visited[c_idx] = true;
            if child.dep() != 0 {
                let c_dep = doc.vocab().strings().get(child.dep())?;
                if c_dep.as_ref() == head_label {
                    return Ok(c_idx);
                }
            }
            queue.push_back(c_idx);
        }
    }

    Ok(start_head)
}
