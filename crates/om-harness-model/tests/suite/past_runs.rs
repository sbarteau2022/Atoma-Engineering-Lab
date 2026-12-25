//! Packet GOV-ACT (ONE_MIND.md §8.4.57): the governor that acts. What a
//! reset trigger would have cost a past run, by hand arithmetic; a past run
//! read from a real recorded session; `om-loop --governor-acts` as the
//! program it is; and every way the record of a choice can be changed
//! afterwards, refused by name.
//!
//! Provenance: written in this repository (2026-12-25). The recorded session
//! is corpus c3's s010 (`evidence/harness/enrol/c3-s010`, copied unchanged);
//! the peer is the protocol fixture of `common`, not a model.

use super::common::*;
use om_harness::ir::harness_loop::{EntryKind, LoopPoint};
use om_harness::sha256;
use om_harness_model::past_runs::{past_run, PastRun, PastRuns, PastTurn, ResetCost};
use om_harness_model::regulate::{verify_acting, PAST_RUNS, REGULATOR_LOG};
use std::fs;
use std::path::Path;

fn turn(prompt: u32, completion: u32, again: u32) -> PastTurn {
    PastTurn {
        prompt,
        completion,
        again,
    }
}

fn past(n: u8, turns: &[PastTurn]) -> PastRuns {
    PastRuns {
        cached_price_permille: 100,
        runs: (0..n)
            .map(|i| PastRun {
                head: sha256(&[i]),
                turns: turns.to_vec(),
            })
            .collect(),
    }
}

#[test]
fn a_trigger_s_price_is_the_replayed_cost_of_the_past_runs() {
    let reset = ResetCost {
        report: 50,
        output: 10,
    };
    let runs = past(
        4,
        &[turn(100, 10, 0), turn(1100, 10, 0), turn(1200, 10, 200)],
    );
    // No reset: 100 new; 100 cached and 1000 new; 1100 cached and 100 new.
    assert_eq!(runs.price(u64::MAX, reset), 100 + 10 + 1000 + 110 + 100);
    // A reset before turn 3 (1110 used and 10 out pass 1119): the readback
    // turn is 100 cached and 50 new, then 150 cached and the 200 used again.
    assert_eq!(
        runs.price(1119, reset),
        100 + 10 + 1000 + (10 + 50) + (15 + 200)
    );
    // At the size itself the loop does not reset.
    assert_eq!(runs.price(1120, reset), runs.price(u64::MAX, reset));
    // What is used again is never more than what the context held.
    let all = past(
        1,
        &[turn(100, 10, 0), turn(1100, 10, 0), turn(1200, 10, 9_000)],
    );
    assert_eq!(all.price(1119, reset), 1110 + 60 + 15 + 1100);
}

#[test]
fn a_past_runs_file_is_read_only_as_it_was_written() {
    let good = past(2, &[turn(1, 2, 3)]).encode();
    assert_eq!(PastRuns::decode(&good).unwrap().encode(), good);
    let head = sha256(&[0]).to_string();
    let other = sha256(&[1]).to_string();
    for (text, words) in [
        (good.replace("runs 1", "runs 2"), "version 1"),
        (
            good.replace("permille 100", "permille 1001"),
            "cached price",
        ),
        (good.replace(&other, &head), "given twice"),
        (good.replacen("1 2 3", "1 2", 1), "three counts"),
        (good.replacen("1 2 3", "1 2 03", 1), "canonical"),
        (good.trim_end().to_string(), "canonical"),
        (good.replacen(" 1\n1 2 3", " 2\n1 2 3", 1), "three counts"),
    ] {
        let e = PastRuns::decode(&text).unwrap_err();
        assert!(e.contains(words), "{words}: {e}");
    }
}

#[test]
fn an_accepted_recorded_session_gives_its_turns_and_an_unaccepted_one_nothing() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/harness/enrol/c3-s010");
    // Replay opens the store for writing, so it reads a copy.
    let copy = TempDir::new("past-real");
    for f in ["plan.bin", "loop.log", "loop.head"] {
        fs::copy(dir.join(f), copy.path().join(f)).unwrap();
    }
    fs::create_dir(copy.path().join("store")).unwrap();
    for f in fs::read_dir(dir.join("store")).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), copy.path().join("store").join(f.file_name())).unwrap();
    }
    let record = fs::read(dir.join("verify.txt")).unwrap();
    let run = past_run(copy.path(), Some(&record)).unwrap().unwrap();
    let (_, log) = read_run(copy.path());
    let reported: Vec<_> = turns(&log)
        .iter()
        .filter_map(|t| t.reply.as_ref())
        .map(|r| (r.usage.prompt_tokens, r.usage.completion_tokens))
        .collect();
    assert_eq!(run.head, log.head());
    assert_eq!(
        run.turns
            .iter()
            .map(|t| (t.prompt, t.completion))
            .collect::<Vec<_>>(),
        reported
    );
    assert!(run.turns.iter().any(|t| t.again > 0));
    assert_eq!(run.turns[0].again, 0);

    // No record, or one with a failed check: not a run to learn from.
    assert_eq!(past_run(copy.path(), None).unwrap(), None);
    let failed = [&record[..], b"FAIL cargo doc\n"].concat();
    assert_eq!(past_run(copy.path(), Some(&failed)).unwrap(), None);
    // A damaged chain is a fault, not a run left out.
    let log = copy.path().join("loop.log");
    let mut bytes = fs::read(&log).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 1;
    fs::write(&log, bytes).unwrap();
    assert!(past_run(copy.path(), Some(&record)).is_err());
}

/// Past runs that grow past 3,000 tokens and never look back: a low trigger
/// is the cheap one.
fn growing(n: u8) -> PastRuns {
    let t: Vec<_> = (0..40).map(|i| turn(100 + 120 * i, 20, 0)).collect();
    let mut p = past(n, &t);
    p.cached_price_permille = 1000;
    p
}

#[test]
fn the_governor_acts_and_its_choice_is_proven_from_the_run_folder() {
    let echo = "call\tc1\tshell\t{\"script\": \"echo one\"}";
    let peer = Peer::start(&[echo, "finish-call"]);
    let dir = TempDir::new("act-run");
    let out = dir.path().join("run");
    let file = dir.path().join("past.txt");
    fs::write(&file, growing(4).encode()).unwrap();
    let flags = [
        "--reset-trigger-permille",
        "800",
        "--governor-acts",
        file.to_str().unwrap(),
    ];
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));
    let text = fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("replay: the same chain"), "{text}");
    let (plan, log) = read_run(&out);
    let kinds: Vec<_> = log.entries().iter().map(|e| &e.body().kind).collect();
    let chosen = kinds
        .iter()
        .find_map(|k| match k {
            EntryKind::Governed {
                turn: 1,
                point: LoopPoint::Trigger,
                default: 800,
                proposed,
                ..
            } => Some(*proposed),
            _ => None,
        })
        .unwrap();
    assert!(chosen < 800, "{chosen}");
    assert!(
        text.contains(&format!(
            "governor: acted, reset_trigger_permille={chosen} (the plan's: 800)"
        )),
        "{text}"
    );
    // No request names the governor or its choice.
    for i in 1..=2 {
        let body = String::from_utf8_lossy(&peer.request_body(i)).into_owned();
        assert!(
            !body.contains("govern") && !body.contains("permille"),
            "{body}"
        );
    }
    let check = verify_acting(&out, &plan, &kinds).unwrap();
    assert_eq!((check.verdicts, check.moved), (1, 1));

    // Other past runs in the folder do not give this decision.
    let kept = out.join(PAST_RUNS);
    let good = fs::read_to_string(&kept).unwrap();
    assert_eq!(good, growing(4).encode());
    fs::write(
        &kept,
        growing(4).encode().replacen("100 20 0", "101 20 0", 1),
    )
    .unwrap();
    let e = verify_acting(&out, &plan, &kinds).unwrap_err().to_string();
    assert!(e.contains("not the one its past runs give"), "{e}");
    fs::write(&kept, good).unwrap();
    verify_acting(&out, &plan, &kinds).unwrap();

    // A chain that says the plan's trigger ran, under the same receipt.
    let forged: Vec<EntryKind> = kinds
        .iter()
        .map(|k| match (*k).clone() {
            EntryKind::Governed {
                turn,
                point,
                default,
                receipt,
                ..
            } => EntryKind::Governed {
                turn,
                point,
                default,
                proposed: default,
                receipt,
            },
            k => k,
        })
        .collect();
    let e = verify_acting(&out, &plan, &forged.iter().collect::<Vec<_>>())
        .unwrap_err()
        .to_string();
    assert!(e.contains("is not the governed entry's"), "{e}");
    // A byte of the regulator's log.
    let path = out.join(REGULATOR_LOG);
    let mut bytes = fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n - 40] ^= 1;
    fs::write(&path, bytes).unwrap();
    assert!(verify_acting(&out, &plan, &kinds).is_err());
}

#[test]
fn the_governor_does_not_act_without_history_or_a_trigger() {
    let dir = TempDir::new("act-refused");
    let file = dir.path().join("past.txt");
    fs::write(&file, growing(3).encode()).unwrap();
    let file = file.to_str().unwrap();
    for (i, (flags, words)) in [
        (
            &["--reset-trigger-permille", "800", "--governor-acts", file][..],
            "too few accepted past runs",
        ),
        (
            &["--governor-acts", file][..],
            "needs --reset-trigger-permille",
        ),
        (
            &[
                "--reset-trigger-permille",
                "800",
                "--governed",
                "--governor-acts",
                file,
            ][..],
            "in place of --governed",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(format!("run-{i}"));
        let r = om_loop_unlimited(&peer, &out, &task_file(&dir), flags);
        let said = String::from_utf8_lossy(&r.stderr).into_owned();
        assert!(!r.status.success(), "{words}");
        assert!(said.contains(words), "{words}: {said}");
    }
}
