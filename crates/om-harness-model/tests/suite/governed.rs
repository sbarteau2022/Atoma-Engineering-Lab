//! Packet GOV-2 and GOV-6 (ONE_MIND.md §8.4.51): the Shadow regulator of
//! `om-loop --governed` keeps the default, proposes the option of fewest
//! tokens, writes each Decide receipt to `regulator.log` before it answers,
//! and `verify_governed` binds that log to the loop log's `Governed`
//! entries: same receipts in the same order, same points, defaults and
//! proposals, a log that replays to the last entry's receipt. Each way the
//! two can disagree is refused by name.
//!
//! Provenance: real om-regulator decisions; the loop entries are built from
//! the port's own answers, as the loop builds them (the loop side is tested
//! in om-harness's `agent_governed`).

use super::common::*;
use om_harness::agent::{LoopOption, RegulatorPort};
use om_harness::ir::harness_loop::{EntryKind, LoopPoint};
use om_harness::sha256;
use om_harness_model::regulate::{verify_governed, ShadowRegulator, REGULATOR_LOG};

fn opt(value: u16, tokens: u64) -> LoopOption {
    LoopOption { value, tokens }
}

/// Four points: a reset that is due and cheaper to make, one that is not
/// due and dearer, and two recalls. Returns the entries the loop would mint.
fn decide_four(reg: &mut ShadowRegulator) -> Vec<EntryKind> {
    let points = [
        (1, LoopPoint::Reset, 1, vec![opt(0, 60_000), opt(1, 12_000)]),
        (2, LoopPoint::Reset, 0, vec![opt(0, 3_000), opt(1, 12_000)]),
        (
            3,
            LoopPoint::Recall,
            2,
            vec![opt(0, 0), opt(1, 40), opt(2, 90)],
        ),
        (4, LoopPoint::Recall, 0, vec![opt(0, 0)]),
    ];
    points
        .into_iter()
        .map(|(turn, point, default, options)| {
            let v = reg.decide(point, turn, default, &options).unwrap();
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed: v.proposed,
                receipt: v.receipt,
            }
        })
        .collect()
}

fn refs(k: &[EntryKind]) -> Vec<&EntryKind> {
    k.iter().collect()
}

#[test]
fn the_shadow_regulator_keeps_the_default_proposes_least_tokens_and_its_log_binds_the_loop() {
    let dir = TempDir::new("gov-shadow");
    let mut reg = ShadowRegulator::create(dir.path()).unwrap();
    let kinds = decide_four(&mut reg);
    let proposed: Vec<u16> = kinds
        .iter()
        .map(|k| match k {
            EntryKind::Governed { proposed, .. } => *proposed,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(proposed, [1, 0, 0, 0]);
    let check = verify_governed(dir.path(), &refs(&kinds)).unwrap();
    assert_eq!((check.verdicts, check.moved), (4, 1));

    // A second regulator is never opened over the same run folder.
    let e = ShadowRegulator::create(dir.path())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("already holds a regulator log"), "{e}");

    // An option the regulator cannot hold is refused before a receipt.
    let e = reg
        .decide(LoopPoint::Reset, 5, 0, &[opt(0, 1), opt(2, 1)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("a reset option is not 0 or 1"), "{e}");
    assert_eq!(
        verify_governed(dir.path(), &refs(&kinds)).unwrap().verdicts,
        4
    );
}

#[test]
fn a_regulator_log_that_disagrees_with_the_loop_log_is_refused_by_name() {
    let dir = TempDir::new("gov-forged");
    let mut reg = ShadowRegulator::create(dir.path()).unwrap();
    let kinds = decide_four(&mut reg);

    let edit = |i: usize, f: &dyn Fn(&mut EntryKind)| {
        let mut k = kinds.clone();
        f(&mut k[i]);
        k
    };
    let cases: Vec<(Vec<EntryKind>, &str)> = vec![
        (
            edit(2, &|k| {
                if let EntryKind::Governed { proposed, .. } = k {
                    *proposed = 2;
                }
            }),
            "a receipt's point, default or proposal is not the governed entry's",
        ),
        (
            edit(0, &|k| {
                if let EntryKind::Governed { point, .. } = k {
                    *point = LoopPoint::Recall;
                }
            }),
            "a receipt's point, default or proposal is not the governed entry's",
        ),
        (
            edit(1, &|k| {
                if let EntryKind::Governed { receipt, .. } = k {
                    *receipt = sha256(b"another receipt");
                }
            }),
            "a governed entry names another receipt than the regulator log's",
        ),
        (
            kinds[..3].to_vec(),
            // The head the loop names is the third receipt, not the log's.
            "regulator.log",
        ),
    ];
    for (k, words) in cases {
        let e = verify_governed(dir.path(), &refs(&k))
            .err()
            .unwrap_or_else(|| panic!("accepted: {words}"))
            .to_string();
        assert!(e.contains(words), "{words}: {e}");
    }

    // A byte flipped in the log file.
    let path = dir.path().join(REGULATOR_LOG);
    let mut bytes = std::fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n - 40] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(verify_governed(dir.path(), &refs(&kinds)).is_err());
}
