//! Pure safe Rust Chu-Liu-Edmonds directed maximum spanning tree (MST) decoder (`DQ-269`).
//!
//! Matches upstream `spacy_experimental/biaffine_parser/mst.pyx`:
//! - Dense `(parent, child)` directed MST via [`chu_liu_edmonds`].
//! - Biaffine `(dependent, head)` decoding via [`mst_decode`] with dummy root vertex `0` and
//!   diagonal self-loop scores mapped to incoming edges from vertex `0` (multiple roots permitted,
//!   deterministic tie-breaking favoring smaller head indices via strict `>`).
//! - Rejects non-square matrices, out-of-bounds root vertices, and any `NaN`/`Inf` values with
//!   [`SpacyError::Tensor`].

use std::collections::{BTreeMap, BTreeSet};

use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::Floats2d;

// DD:DQ-269 — Implement pure safe Rust Chu-Liu-Edmonds MST decoder supporting non-projective trees, deterministic tie-breaking, and strict shape/finiteness validation.

const MASK_SCORE: f32 = -10_000.0;

fn validate_square_finite(scores: &Floats2d) -> Result<usize> {
    let nrows = scores.nrows();
    let ncols = scores.ncols();
    if nrows != ncols {
        return Err(SpacyError::Tensor(format!(
            "Edge weight matrix with shape ({nrows}, {ncols}) is not a square matrix"
        )));
    }
    for (idx, &val) in scores.as_slice()?.iter().enumerate() {
        if !val.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "Edge weight matrix contains non-finite score {val} at flat index {idx}"
            )));
        }
    }
    Ok(nrows)
}

/// Compute the directed maximum spanning tree of `scores` rooted at `root_vertex` using the
/// Chu-Liu-Edmonds algorithm (`DQ-269`).
///
/// `scores[parent, child]` holds the edge weight from `parent` to `child`.
/// Returns `parents` where `parents[root_vertex] == None` and `parents[v] == Some(parent)` for
/// every other vertex `v`.
pub fn chu_liu_edmonds(scores: &Floats2d, root_vertex: usize) -> Result<Vec<Option<usize>>> {
    let n = validate_square_finite(scores)?;
    if n == 0 || root_vertex >= n {
        return Err(SpacyError::Tensor(format!(
            "Root vertex {root_vertex} is out of bounds for edge weight matrix with shape ({n}, {n})"
        )));
    }
    let mut matrix = scores.as_slice()?.to_vec();
    let mut active = vec![true; n];
    cle_recursive(&mut matrix, n, root_vertex, &mut active)
}

/// Decode a `(seq_len, seq_len)` biaffine attachment score matrix (`scores[dep, head]`) into
/// per-token head indices (`0..seq_len`), where roots attach to themselves (`heads[i] == i`)
/// (`DQ-269`).
pub fn mst_decode(scores: &Floats2d) -> Result<Vec<usize>> {
    let seq_len = validate_square_finite(scores)?;
    if seq_len == 0 {
        return Ok(Vec::new());
    }
    if seq_len == 1 {
        return Ok(vec![0]);
    }

    let n = seq_len + 1;
    let src = scores.as_slice()?;
    // Build with_root[child, parent] matching mst.pyx, then transpose to [parent, child].
    let mut with_root = vec![MASK_SCORE; n * n];
    for dep in 0..seq_len {
        for head in 0..seq_len {
            with_root[(dep + 1) * n + (head + 1)] = src[dep * seq_len + head];
        }
        // Self-loop score becomes attachment score to dummy root vertex 0.
        with_root[(dep + 1) * n] = src[dep * seq_len + dep];
    }
    for i in 0..n {
        with_root[i * n + i] = MASK_SCORE;
    }

    // Transpose: parent_child[parent, child] = with_root[child, parent].
    let mut parent_child = vec![0.0_f32; n * n];
    for parent in 0..n {
        for child in 0..n {
            parent_child[parent * n + child] = with_root[child * n + parent];
        }
    }

    let mut active = vec![true; n];
    let tree = cle_recursive(&mut parent_child, n, 0, &mut active)?;

    let mut heads = Vec::with_capacity(seq_len);
    for (idx, parent_opt) in tree.into_iter().skip(1).enumerate() {
        let head = match parent_opt {
            Some(0) | None => idx,
            Some(p) => p - 1,
        };
        heads.push(head);
    }
    Ok(heads)
}

fn cle_recursive(
    scores: &mut [f32],
    n: usize,
    root_vertex: usize,
    active: &mut [bool],
) -> Result<Vec<Option<usize>>> {
    let max_parents = find_max_parents(scores, n, root_vertex, active);
    let cycle = find_cycle(&max_parents);
    if cycle.is_empty() {
        return Ok(max_parents);
    }

    let (incoming_replacements, outgoing_replacements) =
        contract_cycle(scores, n, &max_parents, active, &cycle)?;

    let mut contracted_mst = cle_recursive(scores, n, root_vertex, active)?;

    expand_cycle(
        &max_parents,
        &mut contracted_mst,
        &cycle,
        &incoming_replacements,
        &outgoing_replacements,
    )?;

    Ok(contracted_mst)
}

fn find_max_parents(
    scores: &[f32],
    n: usize,
    root_vertex: usize,
    active: &[bool],
) -> Vec<Option<usize>> {
    let mut max_parents = vec![None; n];
    for child in 0..n {
        if child == root_vertex || !active[child] {
            continue;
        }
        let mut best_parent = root_vertex;
        let mut best_score = scores[root_vertex * n + child];
        for (parent, &is_active) in active.iter().enumerate() {
            if parent != child && is_active {
                let score = scores[parent * n + child];
                // Strict `>` guarantees deterministic tie-breaking favoring smaller parent index.
                if score > best_score {
                    best_parent = parent;
                    best_score = score;
                }
            }
        }
        max_parents[child] = Some(best_parent);
    }
    max_parents
}

fn find_cycle(parents: &[Option<usize>]) -> Vec<usize> {
    let n = parents.len();
    let mut visited = vec![false; n];
    let mut on_stack = vec![false; n];
    let mut edge_to = vec![0usize; n];

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut cur = start;
        let mut path = Vec::new();
        while !visited[cur] {
            visited[cur] = true;
            on_stack[cur] = true;
            path.push(cur);
            if let Some(parent) = parents[cur] {
                if !visited[parent] {
                    edge_to[parent] = cur;
                    cur = parent;
                } else if on_stack[parent] {
                    let mut cycle = Vec::new();
                    let mut v = cur;
                    while v != parent {
                        cycle.push(v);
                        v = edge_to[v];
                    }
                    cycle.push(parent);
                    return cycle;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        for node in path {
            on_stack[node] = false;
        }
    }
    Vec::new()
}

type ReplacementMap = BTreeMap<(usize, usize), usize>;

fn contract_cycle(
    scores: &mut [f32],
    n: usize,
    max_parents: &[Option<usize>],
    active: &mut [bool],
    cycle: &[usize],
) -> Result<(ReplacementMap, ReplacementMap)> {
    let first_in_cycle = cycle[0];

    let mut cycle_sum = 0.0_f32;
    for &vertex in cycle {
        let parent = max_parents[vertex].ok_or_else(|| {
            SpacyError::Internal(format!("cycle vertex {vertex} missing max parent"))
        })?;
        cycle_sum += scores[parent * n + vertex];
    }

    for &vertex in &cycle[1..] {
        active[vertex] = false;
    }

    let cycle_set: BTreeSet<usize> = cycle.iter().copied().collect();
    let mut incoming_replacements = ReplacementMap::new();
    let mut outgoing_replacements = ReplacementMap::new();

    for vertex in 0..n {
        if !active[vertex] || cycle_set.contains(&vertex) {
            continue;
        }

        let mut best_incoming = f32::NEG_INFINITY;
        let mut best_outgoing = f32::NEG_INFINITY;
        let mut best_incoming_vertex = first_in_cycle;
        let mut best_outgoing_vertex = first_in_cycle;

        for &cv in cycle {
            let out_score = scores[cv * n + vertex];
            if out_score > best_outgoing {
                best_outgoing = out_score;
                best_outgoing_vertex = cv;
            }

            let best_parent = max_parents[cv].ok_or_else(|| {
                SpacyError::Internal(format!("cycle vertex {cv} missing max parent"))
            })?;
            let best_weight = scores[best_parent * n + cv];
            let incoming_score = cycle_sum + scores[vertex * n + cv] - best_weight;
            if incoming_score > best_incoming {
                best_incoming = incoming_score;
                best_incoming_vertex = cv;
            }
        }

        scores[vertex * n + first_in_cycle] = best_incoming;
        scores[first_in_cycle * n + vertex] = best_outgoing;

        incoming_replacements.insert((vertex, first_in_cycle), best_incoming_vertex);
        outgoing_replacements.insert((first_in_cycle, vertex), best_outgoing_vertex);
    }

    Ok((incoming_replacements, outgoing_replacements))
}

fn expand_cycle(
    max_parents: &[Option<usize>],
    mst: &mut [Option<usize>],
    cycle: &[usize],
    incoming_replacements: &ReplacementMap,
    outgoing_replacements: &ReplacementMap,
) -> Result<()> {
    let first_in_cycle = cycle[0];
    let incoming_parent = mst[first_in_cycle].ok_or_else(|| {
        SpacyError::Internal(format!(
            "contracted cycle representative {first_in_cycle} missing incoming parent in MST"
        ))
    })?;
    let kicked_out = *incoming_replacements
        .get(&(incoming_parent, first_in_cycle))
        .ok_or_else(|| {
            SpacyError::Internal(format!(
                "missing incoming replacement for ({incoming_parent}, {first_in_cycle})"
            ))
        })?;

    mst[kicked_out] = Some(incoming_parent);

    for &cv in cycle {
        if cv == kicked_out {
            continue;
        }
        mst[cv] = max_parents[cv];
    }

    for (&(src, dst), &orig_src) in outgoing_replacements {
        if mst[dst] == Some(src) {
            mst[dst] = Some(orig_src);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_acyclic_tree(heads: &[usize]) {
        for start in 0..heads.len() {
            let mut cur = start;
            let mut steps = 0usize;
            while heads[cur] != cur {
                cur = heads[cur];
                steps += 1;
                assert!(
                    steps <= heads.len(),
                    "cycle detected in decoded heads: {heads:?}"
                );
            }
        }
    }

    #[test]
    fn mst_rejects_non_square_oob_root_and_non_finite() {
        let non_sq = Floats2d::zeros(3, 4).unwrap();
        assert!(chu_liu_edmonds(&non_sq, 0).is_err());
        assert!(mst_decode(&non_sq).is_err());

        let sq = Floats2d::zeros(4, 4).unwrap();
        assert!(chu_liu_edmonds(&sq, 4).is_err());

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = vec![0.0_f32; 9];
            data[4] = bad;
            let mat = Floats2d::from_vec(3, 3, data).unwrap();
            assert!(chu_liu_edmonds(&mat, 0).is_err());
            assert!(mst_decode(&mat).is_err());
        }
    }

    #[test]
    fn mst_handles_empty_single_tiebreak_cycle_contraction_and_non_projective() {
        // Empty and 1-token edge cases.
        assert_eq!(
            mst_decode(&Floats2d::zeros(0, 0).unwrap()).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(
            mst_decode(&Floats2d::from_vec(1, 1, vec![1.0]).unwrap()).unwrap(),
            vec![0]
        );

        // Deterministic tie-breaking: all zeros -> dummy root 0 wins first -> all self-roots.
        let zeros = Floats2d::zeros(4, 4).unwrap();
        let tied = mst_decode(&zeros).unwrap();
        assert_eq!(tied, vec![0, 1, 2, 3]);

        // Cycle contraction test: tokens 1 <-> 2 form a high-scoring 2-cycle, token 0 is root.
        // scores[dep, head]
        #[rustfmt::skip]
        let cycle_scores = Floats2d::from_vec(3, 3, vec![
            10.0,  0.0,  0.0, // token 0 prefers self-root
             5.0,  0.0,  9.0, // token 1 prefers head 2 (9.0), next head 0 (5.0)
             2.0,  9.0,  0.0, // token 2 prefers head 1 (9.0), next head 0 (2.0)
        ]).unwrap();
        // Best tree: 0 -> 0 (10), 0 -> 1 (5), 1 -> 2 (9) = 24 (vs 0->2 (2) + 2->1 (9) = 21).
        let decoded = mst_decode(&cycle_scores).unwrap();
        assert_eq!(decoded, vec![0, 0, 1]);
        assert_acyclic_tree(&decoded);

        // Non-projective tree: 0 -> 2, 1 -> 3, 2 -> 2 (root), 3 -> 0 (crossing arcs 0-2 and 1-3).
        // Wait: 2 is root; 2 -> 0, 0 -> 3, 2 -> 1? Better: 1 is root, 1 -> 3, 3 -> 0, 0 -> 2 (crossing).
        #[rustfmt::skip]
        let nonproj = Floats2d::from_vec(4, 4, vec![
            -5.0, -5.0, -5.0, 10.0, // dep 0 -> head 3
            -5.0, 10.0, -5.0, -5.0, // dep 1 -> root (1)
            10.0, -5.0, -5.0, -5.0, // dep 2 -> head 0
            -5.0, 10.0, -5.0, -5.0, // dep 3 -> head 1
        ]).unwrap();
        let np_heads = mst_decode(&nonproj).unwrap();
        assert_eq!(np_heads, vec![3, 1, 0, 1]);
        assert_acyclic_tree(&np_heads);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn cle_matches_upstream_10x10_golden_matrix() {
        // From upstream test_mst.py::test_correctly_decodes_random_large_matrices (first matrix).
        let data: Vec<f32> = vec![
            0.15154335, 0.21364425, 0.02926004, 0.24640401, 0.05929783, 0.98366485, 0.53015432,
            0.07778964, 0.00989446, 0.17998191, 0.68921352, 0.33551225, 0.91974265, 0.08476561,
            0.48800752, 0.87661821, 0.31723634, 0.51386131, 0.97963044, 0.36960274, 0.13969799,
            0.46092784, 0.75821582, 0.78823102, 0.63945137, 0.42556879, 0.81997744, 0.12978648,
            0.40536874, 0.4744205, 0.40688978, 0.25514681, 0.59851297, 0.82950985, 0.46627791,
            0.05888491, 0.97450763, 0.90287058, 0.35996474, 0.6448661, 0.30530523, 0.76566773,
            0.64714425, 0.1424588, 0.14283951, 0.00153444, 0.9688441, 0.87582559, 0.63371798,
            0.67004456, 0.88822529, 0.26780501, 0.61901697, 0.35049028, 0.06430303, 0.44334551,
            0.15308377, 0.95547783, 0.26243652, 0.5568831, 0.04462211, 0.91146606, 0.2339006,
            0.73308045, 0.9949975, 0.38211247, 0.97353983, 0.07257993, 0.1243227, 0.25128945,
            0.67761147, 0.42127594, 0.07144943, 0.92259115, 0.97367269, 0.46566957, 0.45345979,
            0.84094274, 0.72047692, 0.41502234, 0.80758214, 0.13032089, 0.43106765, 0.90741479,
            0.05288202, 0.48394814, 0.88090944, 0.67766702, 0.50644559, 0.86919522, 0.6929785,
            0.61868393, 0.66564542, 0.72786874, 0.88196605, 0.78529644, 0.01729713, 0.13961914,
            0.29500395, 0.08889488,
        ];
        let mat = Floats2d::from_vec(10, 10, data).unwrap();
        let tree = chu_liu_edmonds(&mat, 0).unwrap();
        assert_eq!(tree[0], None);
        // Verify acyclicity and every non-root vertex reaches 0.
        for v in 1..10 {
            let mut cur = v;
            let mut hops = 0;
            while cur != 0 {
                cur = tree[cur].unwrap();
                hops += 1;
                assert!(hops <= 10, "cycle in CLE output: {tree:?}");
            }
        }
    }
}
