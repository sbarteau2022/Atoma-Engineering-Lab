//! H-PARSE-1 (every tracked `.rs` file parses) and H-PARSE-2 (the facts
//! are byte-equal across runs, round-trip exactly, and the decoder is
//! strict) on this repository's own files.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{facts_of, read, repo_facts, tracked_rs};
use om_code::bounds::{self, MAX_CHAIN, MAX_DELIMITER_DEPTH};
use om_harness::ir::code_graph::{ParseStatus, UnitFacts};
use proc_macro2::TokenStream;
use std::str::FromStr;

#[test]
fn h_parse_1_every_tracked_rs_file_parses() {
    let Some(files) = tracked_rs("h_parse_1_every_tracked_rs_file_parses") else {
        return;
    };
    assert!(
        files.len() > 500,
        "the repository has more .rs files than {}",
        files.len()
    );
    let mut refusals = Vec::new();
    let mut symbols = 0usize;
    for path in &files {
        let f = repo_facts(path, &read(path));
        match &f.status {
            ParseStatus::Parsed => symbols += f.symbols.len(),
            ParseStatus::Refused { line, reason } => refusals.push(format!(
                "{path}:{line}: {}",
                String::from_utf8_lossy(reason)
            )),
        }
    }
    eprintln!(
        "H-PARSE-1: {} tracked .rs files, {} refused, {symbols} symbols",
        files.len(),
        refusals.len()
    );
    assert!(refusals.is_empty(), "refused:\n{}", refusals.join("\n"));
}

#[test]
fn h_parse_2_two_runs_give_byte_equal_facts_and_exact_round_trips() {
    let Some(files) = tracked_rs("h_parse_2_two_runs_give_byte_equal_facts_and_exact_round_trips")
    else {
        return;
    };
    for path in &files {
        let bytes = read(path);
        let a = repo_facts(path, &bytes).encode().expect("encodes");
        let b = facts_of(path, &bytes).encode().expect("encodes");
        assert_eq!(a, b, "{path}: two runs differ");
        let back = UnitFacts::decode(&a).unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(back.encode().expect("re-encodes"), a, "{path}: round trip");
    }
}

#[test]
fn h_parse_2_decoder_refuses_cuts_and_trailing_bytes_of_real_facts() {
    let path = "crates/om-harness/src/agent/sitrep.rs";
    let enc = facts_of(path, &read(path)).encode().expect("encodes");
    // Every cut in the first 4 KiB and the last 4 KiB, and every 997th
    // cut between.
    let n = enc.len();
    let cuts = (0..n.min(4096))
        .chain((4096..n.saturating_sub(4096)).step_by(997))
        .chain(n.saturating_sub(4096)..n);
    for cut in cuts {
        assert!(
            UnitFacts::decode(&enc[..cut]).is_err(),
            "a cut at {cut} of {n} decoded"
        );
    }
    let mut longer = enc.clone();
    longer.extend_from_slice(b"x");
    assert!(UnitFacts::decode(&longer).is_err());
}

#[test]
fn bounds_hold_with_room_on_this_repository() {
    let Some(files) = tracked_rs("bounds_hold_with_room_on_this_repository") else {
        return;
    };
    let (mut depth, mut chain) = ((0, String::new()), (0, String::new()));
    for path in &files {
        let text = String::from_utf8(read(path)).expect("tracked files are UTF-8");
        let masked = om_code::rust::mask(&text);
        let reach =
            bounds::check(TokenStream::from_str(&masked).expect("lexes")).expect("within bounds");
        if reach.depth > depth.0 {
            depth = (reach.depth, format!("{path}:{}", reach.depth_line));
        }
        if reach.chain > chain.0 {
            chain = (reach.chain, format!("{path}:{}", reach.chain_line));
        }
    }
    eprintln!(
        "bounds: deepest nesting {} at {} (bound {MAX_DELIMITER_DEPTH}), longest chain {} at {} (bound {MAX_CHAIN})",
        depth.0, depth.1, chain.0, chain.1
    );
    assert!(
        depth.0 * 2 <= MAX_DELIMITER_DEPTH,
        "less than 2x room on depth"
    );
    assert!(chain.0 * 2 <= MAX_CHAIN, "less than 2x room on chain");
}
