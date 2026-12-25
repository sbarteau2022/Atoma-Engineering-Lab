//! `om-bench`: the measurements behind the geometry of an address: the
//! hyperbolicity estimator of PR-MEM-3 with its controls, code-graph
//! extractor, run and reader ([`mem3`]); the curvature fits of PR-SIG-1 and
//! the stop of PR-SIG-2 ([`signature`]); and the width fits of PR-DIM-1
//! ([`dims`]).
//!
//! Called by the `om-bench` binary, by `om-reuse` and by the crate's own
//! tests (ONE_MIND.md §6, §8.4.4). It is outside the model boundary (§3.2):
//! Rust, no fixed-point, no runtime inside the engine. No language model is
//! trained or scored here; what is fitted is coordinates for graph nodes.
//!
//! Provenance: written in this repository, from the blocks in §6. The lines
//! printed by `om-bench mem3 measure` are a file format: [`mem3`] reads them
//! and the tests pin them.

#![forbid(unsafe_code)]

pub mod controls;
pub mod corpus_code;
pub mod dims;
pub mod graph;
pub mod hyperbolicity;
pub mod mem3;
pub mod signature;

pub use graph::{
    largest_component, parse_edge_file, Component, Graph, Refuse, MAX_COMPONENT_NODES,
};
pub use hyperbolicity::{
    batch_seed, choose4, control_seed, four_point_doubled, is_distinct_quad, twenty_batches,
    BatchReading, SplitMix64, BATCH_COUNT, BATCH_SIZE,
};

use sha2::{Digest, Sha256};
use std::fmt::Write;

/// Run `mem3 measure` on an edge file's bytes and return the lines that the
/// CLI prints.
///
/// The lines are deterministic in the input bytes alone: the same `bytes`
/// gives the same `String`. The twenty batch values, the mean distance, the
/// largest four-point value seen, the diameter and the sizes are printed in a
/// fixed order so a downstream reader (P8-05) can rely on them.
pub fn run_mem3_measure(bytes: &[u8]) -> Result<String, Refuse> {
    let graph = parse_edge_file(bytes)?;
    let comp = largest_component(&graph)?;
    let digest = Sha256::digest(bytes);
    let mut digest_bytes = [0_u8; 32];
    digest_bytes.copy_from_slice(&digest);
    let reading = twenty_batches(&comp, &digest_bytes);
    Ok(format_measurement(&graph, &comp, &digest_bytes, &reading))
}

/// SHA-256 of `bytes`, hex-lower. Shared by the measurement line and by the
/// controls, the extractor and the reader so one graph has one spelling.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_lower(&Sha256::digest(bytes))
}

/// Hex-lower. Not a hash.
fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn format_measurement(
    graph: &Graph,
    comp: &Component,
    digest: &[u8; 32],
    reading: &BatchReading,
) -> String {
    let mut out = String::new();
    writeln!(out, "om-bench mem3 measure 1").unwrap();
    writeln!(out, "edge_file_sha256 {}", hex_lower(digest)).unwrap();
    writeln!(out, "nodes {}", graph.nodes()).unwrap();
    writeln!(out, "edges {}", graph.edges_total()).unwrap();
    writeln!(out, "component_nodes {}", comp.n).unwrap();
    writeln!(out, "component_edges {}", comp.edges).unwrap();
    writeln!(out, "diameter {}", comp.diameter).unwrap();
    writeln!(out, "mean_distance {}", comp.mean_distance()).unwrap();
    writeln!(
        out,
        "largest_four_point {}",
        reading.largest_doubled as f64 / 2.0
    )
    .unwrap();
    writeln!(
        out,
        "batches {} per_batch {} mode {}",
        BATCH_COUNT,
        reading.per_batch,
        if reading.enumerated {
            "enumeration"
        } else {
            "sample"
        },
    )
    .unwrap();
    for (i, h) in reading.h.iter().enumerate() {
        writeln!(out, "batch {} h {}", i + 1, h).unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_lower_round_trip() {
        let bytes = [0x00, 0x1f, 0xab, 0xff];
        assert_eq!(hex_lower(&bytes), "001fabff");
    }
}
