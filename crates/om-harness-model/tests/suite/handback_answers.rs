//! What a child is told of the handback it gives: how far it got, what was
//! taken, and a table it can read whole.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::*;
use super::handbacks::{tree, Work};
use om_contract::{Answer, Contract, Side};
use om_harness::agent::ports::{VerifierPort, VerifyAnswer};
use om_harness_model::handback::{answer, findings, table, Answered, HandbackVerifier, HANDBACK};
use om_harness_model::slice_command::{canonical_exclusions, commit_hex};
use std::path::PathBuf;

/// A tree where eight files call `a`, and the same tree with `a` changed.
fn trees(dir: &TempDir) -> [PathBuf; 2] {
    let root = dir.path().join("repo");
    write(&root, "Cargo.toml", "[package]\nname = \"many\"\n");
    let callers: Vec<String> = (1..=8).map(|n| format!("c{n}")).collect();
    let mods: String = callers.iter().map(|c| format!("pub mod {c};\n")).collect();
    write(&root, "src/lib.rs", &format!("pub mod a;\n{mods}"));
    let a = "pub fn a() -> u32 {\n    let one = 1;\n    one\n}\n";
    write(&root, "src/a.rs", a);
    for c in &callers {
        let text = format!("use crate::a::a;\n\npub fn {c}() -> u32 {{\n    a() + 1\n}}\n");
        write(&root, &format!("src/{c}.rs"), &text);
    }
    let after = dir.path().join("after");
    super::dispatch::copy_dir(&root, &after);
    write(&after, "src/a.rs", &a.replace("one = 1;", "one = 10;"));
    [root, after]
}

fn contract(work: &Work) -> Contract {
    work.contracts().1
}

#[test]
fn a_child_is_told_where_to_go_on_and_what_was_taken() {
    let dir = TempDir::new("handback-answers");
    let [base, after] = trees(&dir);
    let work = Work {
        id: "PREREG-X-1",
        slice: "packet-a",
        predictions: &[],
        touched: &[],
        earlier: &[],
        base: &base,
        after: &after,
    };
    let c = contract(&work);
    assert!(c.places.len() >= 8, "{}", c.places.len());
    let mut good = work.answers(&c);
    // Each place has a reason of its own in more than the names it writes.
    for (n, a) in good.places.iter_mut().enumerate() {
        if let Answer::Holds { because, .. } = a {
            *because = format!("it was read {} over", "again and ".repeat(n));
        }
    }
    // A handback that stops early is shown the table from the first place it
    // did not reach; one that answers every place wrongly is shown no table.
    let refused_from = |edit: &dyn Fn(&mut om_contract::Handback)| {
        let mut h = good.clone();
        edit(&mut h);
        let (held, sent) = (tree(&base), tree(&after));
        match answer(&held, &work.contracts().0, &sent, &h.render()).unwrap() {
            Answered::Refused { show_from, .. } => show_from,
            Answered::Taken(_) => panic!("taken"),
        }
    };
    assert_eq!(refused_from(&|h| h.places.truncate(1)), Some(2));
    assert_eq!(refused_from(&|h| h.places.swap(0, 1)), None);

    // A finding names at most 24 points and says how many more there are, and
    // its table holds more than a few places.
    let points = |n: usize| findings(&vec!["x".to_string(); n], &c, None);
    assert!(!points(24).contains(" more\n"), "{}", points(24));
    assert!(points(25).ends_with("and 1 more\n"), "{}", points(25));
    let shown = findings(&[], &c, Some(1));
    assert!(
        shown.len() > 1100 && !shown.contains("are shown when"),
        "{shown}"
    );

    // A place is shown when its line still fits, to the byte.
    let full = table(&c, 1, usize::MAX);
    let lines: Vec<&str> = full.split_inclusive('\n').collect();
    let first = lines.iter().position(|l| l.starts_with("place ")).unwrap();
    let room = lines[..first + 2].concat().len();
    for (room, shown) in [(room, 2), (room - 1, 1)] {
        let t = table(&c, 1, room);
        let said = format!("places {} to {} are shown", shown + 1, c.places.len());
        assert!(t.contains(&said), "{room}: {t}");
    }

    // A caller with no site is asked for a line, and for one that writes the
    // names where it has names.
    let mut odd = c.clone();
    odd.places.truncate(2);
    for (p, writes) in odd.places.iter_mut().zip([vec![], vec!["a".to_string()]]) {
        (p.side, p.sites, p.writes) = (Side::Caller, vec![], writes);
    }
    let t = table(&odd, 1, 4096);
    assert!(t.contains(": quote one whole line of it\n"), "{t}");
    assert!(
        t.contains(": quote one whole line of it that writes a\n"),
        "{t}"
    );

    // The checker of the child's run: its line names the contract, and what
    // it takes is receipted by its digests and counts.
    let file = dir.path().join("contract");
    std::fs::write(&file, work.contracts().0.render()).unwrap();
    let commit = commit_hex(super::dispatch::COMMIT).unwrap();
    let exclusions = canonical_exclusions(vec![], false).unwrap();
    let mut checker = HandbackVerifier::open(&file, &base, &after, &commit, &exclusions).unwrap();
    let line = checker.line();
    let start = format!(
        "contract: {HANDBACK} sha256={} to-change={} places={} ",
        work.contracts().0.digest(),
        work.contracts().0.touched.len(),
        work.contracts().0.places.len()
    );
    assert!(line.starts_with(&start) && line.ends_with('\n'), "{line}");
    let VerifyAnswer::Pass(receipt) = checker
        .verify(HANDBACK.as_bytes(), good.render().as_bytes())
        .unwrap()
    else {
        panic!("not taken");
    };
    let receipt = String::from_utf8(receipt).unwrap();
    let digest = om_harness::sha256(good.render().as_bytes());
    for part in [
        format!("handback taken\ncontract {}\n", c.digest()),
        format!("handback {digest}\n"),
        format!(
            "places {0}: changed 0, held {0} for {0} reasons\n",
            c.places.len()
        ),
        "also 0\nuntouched 0\nbounds 0\n".to_string(),
    ] {
        assert!(receipt.contains(&part), "{part}: {receipt}");
    }
}
