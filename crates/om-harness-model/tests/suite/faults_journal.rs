//! The journal: what `recover_bytes` keeps of a torn end and what it calls
//! damage, and the order its writer holds its entries to.
//!
//! Provenance: written in this repository (2026-12-30), for planted faults
//! that no test noticed.

use super::common::*;
use super::report::shell;
use om_harness::agent::{header_bytes, MAX_ENTRY_BYTES};
use om_harness::JournalPort;
use om_harness_model::journal::{recover_bytes, FileJournal};

#[test]
fn an_end_is_torn_only_as_one_append_leaves_it() {
    let after = |tail: &[u8]| recover_bytes(&[&header_bytes()[..], tail].concat());
    // The longest frame: length, body and digest.
    let longest = 4 + MAX_ENTRY_BYTES + 32;
    let framed = |len: u32, rest: &[u8]| [&len.to_le_bytes()[..], rest].concat();
    let body = [b"abc".as_slice(), &sha(b"abc").0].concat();
    for (what, tail, torn) in [
        ("zeros as long as a frame", vec![0; longest], true),
        ("zeros past any frame", vec![0; longest + 1], false),
        ("a length no entry has", framed(u32::MAX, b"xx"), false),
        ("bytes past the stated end", framed(10, &[1; 56]), false),
        (
            "a frame whole but for its length",
            framed(1000, &body),
            false,
        ),
        ("a frame cut short", framed(1000, b"abc"), true),
        (
            "zeros inside a sector, then bytes",
            [vec![0; 100], vec![1; 100]].concat(),
            false,
        ),
    ] {
        match after(&tail) {
            Ok(r) => assert!(torn && r.torn_bytes == tail.len(), "{what}"),
            Err(e) => assert!(!torn, "{what}: {e}"),
        }
    }
}

#[test]
fn an_entry_that_does_not_follow_the_last_is_not_written() {
    let dir = TempDir::new("journal-order");
    let chain = |name: &str, script: &str| {
        let peer = Peer::start(&[&shell("c1", script), "finish-call"]);
        let out = dir.path().join(name);
        ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
        read_run(&out).1
    };
    let (a, b) = (chain("a", "echo a"), chain("b", "echo b"));
    let mut journal = FileJournal::create(&dir.path().join("journal")).unwrap();
    // The first entries differ by their plans' runs; `b`'s second does not
    // follow `a`'s first.
    journal.append(&a.entries()[0]).unwrap();
    let at = (1..a.entries().len())
        .find(|i| a.entries()[*i].body().prev != b.entries()[*i].body().prev)
        .expect("two runs have one chain");
    for entry in &a.entries()[1..at] {
        journal.append(entry).unwrap();
    }
    let e = journal.append(&b.entries()[at]).unwrap_err().to_string();
    assert!(e.contains("out of chain order"), "{e}");
    assert_eq!(journal.written(), at as u64);
    // As many entries as `a`'s run holds, and another head.
    let mut journal = FileJournal::create(&dir.path().join("other")).unwrap();
    for entry in b.entries() {
        journal.append(entry).unwrap();
    }
    assert_eq!(b.len(), a.len());
    let e = journal.finish(&a, dir.path()).unwrap_err().to_string();
    assert!(e.contains("does not hold the run's log"), "{e}");
}
