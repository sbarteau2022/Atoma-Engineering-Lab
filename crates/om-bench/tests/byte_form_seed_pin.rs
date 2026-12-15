//! Packet K-1 tests: one byte form per graph, the control seed, and a pinned
//! sampled-mode reading on a committed graph.
//!
//! Provenance: ONE_MIND.md §8.4.4 packet K-1; PR-MEM-3 and Amendment 1 in §6;
//! `evidence/review/batch-fgh-R15.txt` part 2 (the open items). The expected
//! values are computed here from the definitions with `sha2` directly, or are
//! the committed files under `tests/data/`. The second implementation of the
//! reading is `scripts/verify/mem3_sample.py`; it is run by hand and by the
//! packet's gate, not by this test (a test must not need an interpreter).

use om_bench::graph::Refuse;
use om_bench::{
    batch_seed, control_seed, largest_component, parse_edge_file, run_mem3_measure, twenty_batches,
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    let p = data(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// ---------- (a) One byte form per graph ----------

const SMALL: &[u8] = b"om-edges 1\nnodes 4\n0 1\n1 2\n2 3\n";

#[test]
fn a_file_ending_in_exactly_one_newline_is_accepted() {
    parse_edge_file(SMALL).expect("one final newline is the byte form");
}

#[test]
fn no_final_newline_is_refused_by_name() {
    let bytes = &SMALL[..SMALL.len() - 1];
    assert_eq!(
        parse_edge_file(bytes).unwrap_err(),
        Refuse::MissingFinalNewline
    );
}

#[test]
fn a_second_trailing_newline_is_refused_by_name() {
    let mut bytes = SMALL.to_vec();
    bytes.push(b'\n');
    assert_eq!(
        parse_edge_file(&bytes).unwrap_err(),
        Refuse::ExtraFinalNewline
    );
    bytes.push(b'\n');
    assert_eq!(
        parse_edge_file(&bytes).unwrap_err(),
        Refuse::ExtraFinalNewline,
        "three newlines are refused the same way"
    );
}

#[test]
fn a_carriage_return_is_refused_by_name_with_its_line() {
    let crlf = b"om-edges 1\r\nnodes 4\r\n0 1\r\n1 2\r\n2 3\r\n".to_vec();
    assert_eq!(
        parse_edge_file(&crlf).unwrap_err(),
        Refuse::CarriageReturn(1)
    );
    let late = b"om-edges 1\nnodes 4\n0 1\r\n1 2\n2 3\n".to_vec();
    assert_eq!(
        parse_edge_file(&late).unwrap_err(),
        Refuse::CarriageReturn(3)
    );
}

#[test]
fn the_refusals_are_loud_in_the_measure_entry_point_and_say_what_they_are() {
    let mut two = SMALL.to_vec();
    two.push(b'\n');
    let e = run_mem3_measure(&two).unwrap_err();
    assert!(e.to_string().contains("two or more"), "{e}");
    let e = run_mem3_measure(&SMALL[..SMALL.len() - 1]).unwrap_err();
    assert!(e.to_string().contains("ends in none"), "{e}");
}

#[test]
fn an_empty_file_is_still_a_missing_magic() {
    assert_eq!(parse_edge_file(b"").unwrap_err(), Refuse::MissingMagic);
}

// ---------- (b) The control seed ----------

fn digest_1_to_32() -> [u8; 32] {
    let mut d = [0u8; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = i as u8 + 1;
    }
    d
}

/// Amendment 1: the hashed input of the batch seed with the ASCII bytes
/// `control` and r as eight little-endian bytes added. Built here byte by byte.
#[test]
fn the_control_seed_is_the_amendment_s() {
    let file = digest_1_to_32();
    for r in 1u64..=20 {
        let mut input = file.to_vec();
        input.extend_from_slice(&[0x63, 0x6f, 0x6e, 0x74, 0x72, 0x6f, 0x6c]); // "control"
        input.extend_from_slice(&r.to_le_bytes());
        assert_eq!(input.len(), 32 + 7 + 8);
        let digest = Sha256::digest(&input);
        let want = u64::from_le_bytes(digest[..8].try_into().unwrap());
        assert_eq!(control_seed(&file, r), want, "r = {r}");
    }
}

#[test]
fn control_seeds_differ_from_each_other_and_from_batch_seeds() {
    let file = digest_1_to_32();
    let mut seen = std::collections::BTreeSet::new();
    for n in 1u64..=20 {
        assert!(seen.insert(control_seed(&file, n)), "control {n} repeats");
        assert!(seen.insert(batch_seed(&file, n)), "batch {n} repeats");
    }
    assert_eq!(seen.len(), 40);
    let mut other = file;
    other[31] ^= 1;
    assert_ne!(control_seed(&file, 1), control_seed(&other, 1));
}

// ---------- (c) A pinned sampled-mode reading ----------

/// The committed graph, by its rule. 63 nodes, numbered 0 to 62 as a heap:
/// node i > 0 has parent (i - 1) / 2, a complete binary tree of depth 5 (62
/// edges); then the 15 leaves 32..=61 are joined in pairs (32,33), (34,35),
/// ... (60,61), each pair holding two leaves of different parents, so each
/// added edge closes one cycle through the tree (15 more edges, 77 in all).
/// A tree with a few added edges: close to tree-like, not a tree. Nothing is
/// drawn at random; the file is this rule written in the edge-file format.
fn tree63_with_leaf_pairs() -> Vec<u8> {
    let mut edges: Vec<(u32, u32)> = (1..63u32).map(|i| ((i - 1) / 2, i)).collect();
    edges.extend((32..=60u32).step_by(2).map(|i| (i, i + 1)));
    edges.sort_unstable();
    let mut out = String::from("om-edges 1\nnodes 63\n");
    for (u, v) in edges {
        out.push_str(&format!("{u} {v}\n"));
    }
    out.into_bytes()
}

#[test]
fn the_committed_graph_is_its_rule_and_is_larger_than_32_nodes() {
    let file = read("tree63_chords.edges");
    assert_eq!(file, tree63_with_leaf_pairs());
    let g = parse_edge_file(&file).unwrap();
    assert!(g.nodes() > 32);
    assert_eq!(g.edges_total(), 77);
    let c = largest_component(&g).unwrap();
    assert_eq!(c.n, 63, "the graph is connected");
    let reading = twenty_batches(&c, &Sha256::digest(&file).into());
    assert!(!reading.enumerated, "63 nodes: C(63,4) > 100,000, sampled");
}

#[test]
fn the_pinned_reading_is_what_the_tool_prints() {
    let file = read("tree63_chords.edges");
    let pinned = String::from_utf8(read("tree63_chords.reading.txt")).unwrap();
    let printed = run_mem3_measure(&file).unwrap();
    assert_eq!(printed, pinned, "the tool's twenty values moved");
    assert!(printed.contains("mode sample"));
    assert!(printed.contains(&format!("edge_file_sha256 {}", sha256_hex(&file))));
    let batch_lines: Vec<&str> = printed
        .lines()
        .filter(|l| l.starts_with("batch ") && l.contains(" h "))
        .collect();
    assert_eq!(batch_lines.len(), 20);
    let values: std::collections::BTreeSet<&str> = batch_lines
        .iter()
        .map(|l| l.split(" h ").nth(1).unwrap())
        .collect();
    assert!(
        values.len() > 1,
        "twenty sampled batches must not all be equal"
    );
}

#[test]
fn the_committed_files_match_their_hashes() {
    let sums = String::from_utf8(read("SHA256SUMS")).unwrap();
    for name in ["tree63_chords.edges", "tree63_chords.reading.txt"] {
        let want = format!("{}  {}", sha256_hex(&read(name)), name);
        assert!(
            sums.lines().any(|l| l == want),
            "SHA256SUMS has no line `{want}`"
        );
    }
}
