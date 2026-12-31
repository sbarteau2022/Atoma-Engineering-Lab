//! Packet GOV-ACT (ONE_MIND.md §8.4.57): the governor that acts. What a
//! reset trigger would have cost a past run, by hand arithmetic; a past run
//! read from a real recorded session; `om-loop --governor-acts` as the
//! program it is; and every way the record of a choice can be changed
//! afterwards, refused by name: other past runs, another policy or mode, a
//! worker that writes to them during the run, a stored run read later.
//!
//! Provenance: written in this repository (2026-12-25). The recorded session
//! is corpus c3's s010 (`evidence/harness/enrol/c3-s010`, copied unchanged);
//! the peer is the protocol fixture of `common`, not a model.

use super::common::*;
use om_harness::agent::{trigger_options, LoopOption};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{EntryKind, LoopPlan, LoopPoint};
use om_harness::{sha256, LoopLog};
use om_harness_model::past_runs::{
    past_run, PastRun, PastRuns, PastTurn, ResetCost, Rule, MAX_PAST_RUNS_BYTES,
};
use om_harness_model::regulate::{shadow_policy, verify_acting, PAST_RUNS, REGULATOR_LOG};
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{
    Calibration, Decision, EventBody, Mode, Policy, Subject, ThrottleRule, Weights,
};
use om_regulator::receipt::RegulatorLog;
use om_regulator::regulator::Regulator;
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
        rule: Rule::Paper,
        cached_price_permille: 100,
        runs: (0..n)
            .map(|i| PastRun {
                head: sha256(&[i]),
                trigger: None,
                accepted: true,
                turns: turns.to_vec(),
            })
            .collect(),
    }
}

/// A file of the measured rule: `kept`'s runs beside as many of `turns` that
/// reset at `trigger` tokens.
fn measured(kept: PastRuns, trigger: u64, turns: &[PastTurn]) -> PastRuns {
    let mut all = PastRuns {
        rule: Rule::Measured,
        ..kept
    };
    for i in 0..all.runs.len() {
        all.runs.push(PastRun {
            head: sha256(&[100 + i as u8]),
            trigger: Some(trigger),
            accepted: true,
            turns: turns.to_vec(),
        });
    }
    all
}

/// The measured rule by hand: the paper is put right by what the runs that
/// did reset cost, in proportion to its resets.
#[test]
fn a_measured_price_holds_what_real_resets_cost() {
    let reset = ResetCost {
        report: 50,
        files: 0,
        output: 0,
        lean: true,
    };
    let options = [5000, 2500, 1000].map(|tokens| LoopOption {
        value: (tokens / 10) as u16,
        tokens,
    });
    let kept = past(4, &[turn(100, 0, 0), turn(2000, 0, 0), turn(3000, 0, 0)]);
    // By the paper, at a tenth for cached tokens. No reset: 100, then
    // 10 + 1900, then 200 + 1000, 3210 in all. At 1000: the third request
    // finds 2000 in context and is made after a reset: 100 + 1910, then the
    // readback 10 + 50, then 15 + 950 (the 1000 it grew by, less what the
    // report took the place of: nothing used again, so 15 alone).
    let paper: Vec<_> = options
        .iter()
        .map(|o| kept.price(o.tokens, reset).unwrap())
        .collect();
    assert_eq!(paper, [3210, 3210, 2085]);
    // The runs under 1000 really cost 100 + 1910 + (10 + 500) + (60 + 2000).
    let real = [
        turn(100, 0, 0),
        turn(2000, 0, 0),
        turn(600, 0, 0),
        turn(2600, 0, 0),
    ];
    let runs = measured(kept.clone(), 1000, &real);
    let prices = runs.prices(&options, reset).unwrap();
    // Without a reset nothing is charged; at the measured trigger the price
    // is what was measured. The one between was never run: a guess, so it is
    // never the cheapest.
    assert_eq!(prices, [3210, 3211, 4580]);

    // A run that failed there does not make it a trigger that was tried.
    let mut lost = runs.clone();
    let there = measured(past(1, &[]), 2500, &[turn(100, 0, 0)]);
    let failed = there.runs[1].clone();
    let head = Digest32([0xee; 32]);
    let accepted = false;
    lost.runs.push(PastRun {
        head,
        accepted,
        ..failed
    });
    assert_eq!(lost.prices(&options, reset).unwrap()[..2], [3210, 3211]);

    // Failed runs' spending is in the price of the accepted ones.
    let mut half = runs.clone();
    half.runs[4].accepted = false;
    half.runs[5].accepted = false;
    assert_eq!(half.prices(&options, reset).unwrap(), [3210, 3211, 9160]);
    half.runs[0].accepted = false;
    half.runs[1].accepted = false;
    assert_eq!(half.prices(&options, reset).unwrap()[0], 6420);

    // A trigger with more resets than were measured: what a reset really
    // cost beyond the paper is carried to it in full while it is a cost, and
    // only up to the resets measured while it is a saving.
    let costly = ResetCost {
        report: 3000,
        ..reset
    };
    let more = [20000, 6000, 500].map(|tokens| LoopOption {
        value: (tokens / 10) as u16,
        tokens,
    });
    let long: Vec<_> = (0..12).map(|i| turn(100 + 1000 * i, 0, 0)).collect();
    let long = past(4, &long);
    let dear = [100, 2000, 3000, 700, 9000, 9000, 9000].map(|p| turn(p, 0, 0));
    let saving = [100, 2000, 3000, 700, 800].map(|p| turn(p, 0, 0));
    let dear = measured(long.clone(), 6000, &dear).prices(&more, costly);
    let saved = measured(long, 6000, &saving).prices(&more, costly);
    assert_eq!(dear.unwrap(), [16710, 13990, 18310]);
    assert_eq!(saved.unwrap(), [16710, 3990, 8310]);

    // Resets that came out cheaper than the paper says lower the price.
    let cheap = measured(kept.clone(), 1000, &[turn(100, 0, 0), turn(1000, 0, 0)]);
    assert_eq!(cheap.prices(&options, reset).unwrap(), [3210, 3210, 1010]);

    // The options are steps of the plan: a trigger a person chose stands for
    // the option nearest to it within half a step, and one too far for none.
    for (chosen, may) in [(1000, true), (1040, true), (500, true), (200, false)] {
        let near = measured(kept.clone(), chosen, &[turn(100, 0, 0), turn(1000, 0, 0)]);
        let p = near.prices(&options, reset).unwrap();
        assert_eq!(p[2] < p[0], may, "{chosen}: {p:?}");
        assert!(p[1] > p[0].min(p[2]), "{chosen}: {p:?}");
    }

    // Work so long that the plan's own trigger resets too: the plan's price is
    // what its runs cost, 100 + 910 + 1100 + 1300 + 510 + 1060 + 1160, and not
    // the paper's; the lower trigger, which resets twice, what its runs did.
    let prompts = [100, 1000, 2000, 3100, 600, 1600, 2600];
    let long = measured(past(4, &prompts.map(|p| turn(p, 0, 0))), 900, &real);
    let low = [3000, 900].map(|tokens| LoopOption {
        value: tokens as u16,
        tokens,
    });
    assert_ne!(long.price(3000, reset).unwrap(), 6140);
    assert_eq!(long.prices(&low, reset).unwrap(), [6140, 4580]);

    // Neither side may be missing, too few, or without an accepted run; and a
    // trigger the paper never resets at measures no reset.
    let mut few = runs.clone();
    few.runs.pop();
    let mut none = runs.clone();
    none.runs[4..].iter_mut().for_each(|r| r.accepted = false);
    let mut early = runs.clone();
    early.runs.drain(..4);
    for (bad, words) in [
        (few, "under a lower trigger"),
        (none, "under a lower trigger"),
        (early, "at the plan's trigger or without resets"),
        (measured(kept, 4000, &real), "too near the plan's"),
    ] {
        let e = bad.prices(&options, reset).unwrap_err();
        assert!(e.contains(words), "{words}: {e}");
    }
}

/// A file of version 3 names each run's trigger and end, and version 1 has
/// neither.
#[test]
fn a_measured_file_says_how_each_run_ended() {
    let mut runs = measured(past(4, &[turn(1, 2, 3)]), 700, &[turn(4, 5, 6)]);
    runs.runs[5].accepted = false;
    let text = runs.encode();
    assert!(text.starts_with("om-past-runs 3\n"), "{text}");
    assert_eq!(PastRuns::decode(&text).unwrap(), runs);
    for (from, to) in [
        ("om-past-runs 3", "om-past-runs 1"),
        ("om-past-runs 3", "om-past-runs 2"),
        (" trigger 700 failed", ""),
        ("trigger 700 failed", "trigger 700 lost"),
        ("trigger 700 failed", "trigger 0700 failed"),
        ("trigger 700 failed", "trigger 700 failed x"),
    ] {
        assert!(
            PastRuns::decode(&text.replacen(from, to, 1)).is_err(),
            "{to}"
        );
    }
}

#[test]
fn a_trigger_s_price_is_the_replayed_cost_of_the_past_runs() {
    let reset = ResetCost {
        report: 50,
        files: 0,
        output: 10,
        lean: false,
    };
    let runs = past(
        4,
        &[turn(100, 10, 0), turn(1100, 10, 0), turn(1200, 10, 200)],
    );
    // No reset: 100 new; 100 cached and 1000 new; 1100 cached and 100 new.
    assert_eq!(runs.price(u64::MAX, reset), Ok(100 + 10 + 1000 + 110 + 100));
    // A reset before turn 3 (1110 used and 10 out pass 1119): the readback
    // turn is 100 cached and 50 new, then 150 cached and the 200 used again.
    assert_eq!(
        runs.price(1119, reset),
        Ok(100 + 10 + 1000 + (10 + 50) + (15 + 200))
    );
    // At the size itself the loop does not reset.
    assert_eq!(runs.price(1120, reset), runs.price(u64::MAX, reset));
    // What is used again is never more than what the context held.
    let all = past(
        1,
        &[turn(100, 10, 0), turn(1100, 10, 0), turn(1200, 10, 9_000)],
    );
    assert_eq!(all.price(1119, reset), Ok(1110 + 60 + 15 + 1100));
    // Pinned files are read anew at the reset and kept, as the report is.
    let pinned = ResetCost { files: 30, ..reset };
    assert_eq!(
        runs.price(1119, pinned),
        Ok(100 + 10 + 1000 + (10 + 80) + (18 + 200))
    );
    // The loop resets again once one turn after a readback has completed:
    // here before turn 3 and before turn 4.
    let twice = past(
        1,
        &[
            turn(100, 10, 0),
            turn(1100, 10, 0),
            turn(2100, 10, 900),
            turn(3100, 10, 0),
        ],
    );
    assert_eq!(
        twice.price(500, reset),
        Ok(100 + 10 + 1000 + (10 + 50) + (15 + 900) + (10 + 50) + 15)
    );
    // A lean reset waits until the context holds twice what the last one
    // dropped, 1110 before turn 3: before turn 4 it holds 260, or 1060.
    let little = past(
        1,
        &[
            turn(100, 10, 0),
            turn(1100, 10, 0),
            turn(2100, 10, 100),
            turn(3100, 10, 0),
        ],
    );
    let to_turn_3 = 100 + (10 + 1000) + (10 + 50) + (15 + 100);
    assert_eq!(little.price(250, reset), Ok(to_turn_3 + (10 + 50) + 15));
    let lean = ResetCost {
        lean: true,
        ..reset
    };
    assert_eq!(little.price(250, lean), Ok(to_turn_3 + 25 + 1000));
    assert_eq!(
        twice.price(500, lean),
        Ok(100 + 10 + 1000 + (10 + 50) + (15 + 900) + (105 + 1000))
    );
    // Counts no sum of 64 bits holds are refused, not wrapped.
    let full = ResetCost {
        report: u64::MAX,
        files: u64::MAX,
        output: u64::MAX,
        lean: false,
    };
    let e = twice.price(0, full).unwrap_err();
    assert!(e.contains("past 64 bits"), "{e}");
}

#[test]
fn a_past_runs_file_is_read_only_as_it_was_written() {
    let good = past(2, &[turn(1, 2, 3)]).encode();
    assert_eq!(PastRuns::decode(&good).unwrap().encode(), good);
    let head = sha256(&[0]).to_string();
    let other = sha256(&[1]).to_string();
    for (text, words) in [
        (good.replace("runs 1", "runs 4"), "version 1 or 3"),
        (good.replace("runs 1", "runs 2"), "make the file again"),
        (
            good.replace("permille 100", "permille 1001"),
            "cached price",
        ),
        (good.replace(&other, &head), "given twice"),
        (good.replacen("1 2 3", "1 2", 1), "three counts"),
        (good.replacen("1 2 3", "1 2 03", 1), "canonical"),
        (good.trim_end().to_string(), "canonical"),
        (good.replace("runs 1", "runs 3"), "the file's version"),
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
    let run = past_run(copy.path(), Some(&record), Rule::Paper)
        .unwrap()
        .unwrap();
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
    assert_eq!(past_run(copy.path(), None, Rule::Paper).unwrap(), None);
    let failed = [&record[..], b"FAIL cargo doc\n"].concat();
    assert_eq!(
        past_run(copy.path(), Some(&failed), Rule::Paper).unwrap(),
        None
    );
    // The measured rule takes the failed one, as failed, and still not the
    // one nobody judged.
    assert_eq!(past_run(copy.path(), None, Rule::Measured).unwrap(), None);
    let lost = past_run(copy.path(), Some(&failed), Rule::Measured);
    let lost = lost.unwrap().unwrap();
    assert!(!lost.accepted && lost.trigger.is_none());
    assert_eq!(lost.turns, run.turns);
    // A damaged chain is a fault, not a run left out.
    let log = copy.path().join("loop.log");
    let mut bytes = fs::read(&log).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 1;
    fs::write(&log, bytes).unwrap();
    assert!(past_run(copy.path(), Some(&record), Rule::Paper).is_err());
}

/// A session that answered its last user turn without a finish is judged by
/// its acceptance record; one that reset by a turn-start trigger has no place
/// in the file.
#[test]
fn a_session_without_a_finish_is_judged_by_its_record() {
    let dir = TempDir::new("past-turns-done");
    let turns_file = dir.path().join("turns.txt");
    fs::write(&turns_file, "om-loop turns v1\nturn 2 5\nmore\n\n").unwrap();
    let turns_file = turns_file.to_str().unwrap();
    let task = task_file(&dir);
    let flags = [
        "--turns",
        turns_file,
        "--text-yields",
        "--reset-trigger-permille",
        "800",
        "--turn-start-reset-permille",
        "400",
    ];
    let echo = "call\tc1\tshell\t{\"script\": \"echo one\"}";
    let go = |name: &str, script: &[&str], flags: &[&str]| {
        let peer = Peer::start(script);
        let out = dir.path().join(name);
        ok(&om_loop_unlimited(&peer, &out, &task, flags));
        out
    };
    let work = [echo, "text\tone", "text\ttwo"];
    let plain = go("plain", &work, &flags[..5]);
    let read = |out: &Path, record| past_run(out, record, Rule::Measured);
    let passed: Option<&[u8]> = Some(b"PASS cargo test\n");
    assert!(read(&plain, passed).unwrap().unwrap().accepted);
    let failed: Option<&[u8]> = Some(b"PASS cargo test\nFAIL cargo doc\n");
    assert!(!read(&plain, failed).unwrap().unwrap().accepted);
    assert_eq!(read(&plain, None).unwrap(), None);
    assert!(read(&plain, Some(b"nothing\n")).is_err());

    // Two answers and no work: the checks passed on the tree as it was.
    let idle = go("idle", &work[1..], &flags[..5]);
    assert_eq!(read(&idle, passed).unwrap(), None);

    let early = go("early", &work, &flags);
    assert_eq!(read_run(&early).0.encode()[12], 25);
    let e = read(&early, passed).unwrap_err();
    assert!(e.contains("no place for"), "{e}");
}

/// Past runs that grow past 3,000 tokens and never look back, beside as many
/// that reset at 3,000 and took no turn more for it: a low trigger is the
/// cheap one.
fn growing(n: u8) -> PastRuns {
    let prompt = |i: u32| {
        if i < 25 {
            100 + 120 * i
        } else {
            900 + 120 * (i - 25)
        }
    };
    let t: Vec<_> = (0..40).map(|i| turn(100 + 120 * i, 20, 0)).collect();
    let early: Vec<_> = (0..40).map(|i| turn(prompt(i), 20, 0)).collect();
    let mut p = measured(past(n, &t), 3000, &early);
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
    assert!(e.contains("not the ones the plan names"), "{e}");
    // Nor is the stored run read as a past run, or enrolled, until they are
    // the plan's again.
    let accept = Some(&b"PASS true\n"[..]);
    let e = past_run(&out, accept, Rule::Measured).unwrap_err();
    assert!(e.contains("not the ones the plan names"), "{e}");
    assert!(om_harness_model::enrol::enrol(&out, accept).is_err());
    fs::write(&kept, good).unwrap();
    verify_acting(&out, &plan, &kinds).unwrap();
    // The run is read with the trigger the governor chose, not the plan's.
    let run = past_run(&out, accept, Rule::Measured).unwrap().unwrap();
    let window = log.entries().iter().find_map(|e| match e.body().kind {
        EntryKind::Open { window, .. } => Some(window),
        _ => None,
    });
    let options = trigger_options(&plan, window.unwrap());
    let ran = options.iter().find(|o| o.value == chosen);
    assert_eq!(run.trigger, ran.map(|o| o.tokens));

    // A chain that says the plan's trigger ran, or that the plan's was
    // another, under the same receipt.
    for (say_default, say_proposed) in [(800, 800), (700, chosen)] {
        let mut forged: Vec<EntryKind> = kinds.iter().map(|k| (*k).clone()).collect();
        for k in &mut forged {
            if let EntryKind::Governed {
                default, proposed, ..
            } = k
            {
                (*default, *proposed) = (say_default, say_proposed);
            }
        }
        let e = refusal(&out, &plan, &forged);
        assert!(e.contains("is not the governed entry's"), "{e}");
    }
    // A byte of the regulator's log.
    let path = out.join(REGULATOR_LOG);
    let mut bytes = fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n - 40] ^= 1;
    fs::write(&path, bytes).unwrap();
    assert!(verify_acting(&out, &plan, &kinds).is_err());
}

/// The honest decision of a run, minted again under another policy: the log
/// written over the run's, and the entries that name it.
fn minted(out: &Path, log: &LoopLog, policy: Policy, decision: &Decision) -> Vec<EntryKind> {
    let mut reg = Regulator::new(policy);
    let ran = reg.decide(Subject::Engine, decision).unwrap();
    let receipt = ran.receipt.unwrap();
    let digest = receipt.digest();
    let mut forged = RegulatorLog::new(policy);
    forged.append(receipt).unwrap();
    fs::write(out.join(REGULATOR_LOG), forged.encode()).unwrap();
    let value = trigger_options(&read_run(out).0, 8192)[ran.verdict.proposed().unwrap()].value;
    let mut kinds: Vec<_> = log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect();
    for k in &mut kinds {
        if let EntryKind::Governed {
            proposed, receipt, ..
        } = k
        {
            (*proposed, *receipt) = (value, digest);
        }
    }
    kinds
}

fn refusal(out: &Path, plan: &LoopPlan, kinds: &[EntryKind]) -> String {
    verify_acting(out, plan, &kinds.iter().collect::<Vec<_>>())
        .unwrap_err()
        .to_string()
}

#[test]
fn a_choice_minted_under_another_policy_or_mode_is_refused() {
    let dir = TempDir::new("act-minted");
    // Runs a reset helps; and the same work where the runs that reset took
    // four times the turns, which the paper cannot see: the plan's own trigger is
    // the honest choice there.
    let t: Vec<_> = (0..20).map(|i| turn(100 + 120 * i, 20, 0)).collect();
    let four: Vec<_> = t.iter().flat_map(|t| [*t; 4]).collect();
    let keeps = measured(past(4, &t), 3000, &four);
    let mut earlier: Option<Decision> = None;
    for (name, runs, honest_moves) in [("moves", growing(4), true), ("keeps", keeps, false)] {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(name);
        let file = dir.path().join(format!("{name}.txt"));
        fs::write(&file, runs.encode()).unwrap();
        let flags = ["--reset-trigger-permille", "800", "--governor-acts"];
        let flags = [&flags[..], &[file.to_str().unwrap()]].concat();
        ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));
        let (plan, log) = read_run(&out);
        let bytes = fs::read(out.join(REGULATOR_LOG)).unwrap();
        let head = log
            .entries()
            .iter()
            .find_map(|e| match &e.body().kind {
                EntryKind::Governed { receipt, .. } => Some(*receipt),
                _ => None,
            })
            .unwrap();
        let written = RegulatorLog::decode_verified(&bytes, head).unwrap();
        let acting = *written.policy();
        let EventBody::Decide(d) = &written.receipts()[0].body().event else {
            panic!("not a decision");
        };
        let honest = *d.decision();

        // The same policy mints the same receipt.
        let same = minted(&out, &log, acting, &honest);
        let same: Vec<_> = same.iter().collect();
        let check = verify_acting(&out, &plan, &same).unwrap();
        assert_eq!(check.moved, usize::from(honest_moves));

        // The other run's decision, under the acting policy, is not the one
        // these past runs give.
        if let Some(other) = earlier.replace(honest) {
            let forged = minted(&out, &log, acting, &other);
            let e = refusal(&out, &plan, &forged);
            assert!(e.contains("not the one its past runs give"), "{name}: {e}");
        }

        // All weights zero: every option costs nothing, so the first wins.
        let zero = Policy::new(
            acting.version(),
            acting.bases(),
            Mode::Acting,
            ThrottleRule::StrainedBand,
            1,
            Calibration::Uncalibrated {
                value: Q32_31::HALF,
            },
            Calibration::Uncalibrated {
                value: Weights::new(Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO)
                    .unwrap(),
            },
        )
        .unwrap();
        let forged = minted(&out, &log, zero, &honest);
        let e = refusal(&out, &plan, &forged);
        assert!(e.contains("the acting governor's policy"), "{name}: {e}");

        // A shadow log: its default ran, so an entry that says the proposal
        // did is refused; where both are one value, the mode is.
        let forged = minted(&out, &log, shadow_policy().unwrap(), &honest);
        let e = refusal(&out, &plan, &forged);
        let words = if honest_moves {
            "is not the governed entry's"
        } else {
            "the acting governor's policy"
        };
        assert!(e.contains(words), "{name}: {e}");
    }
}

#[test]
fn a_worker_that_writes_to_the_past_runs_fails_the_run_and_nothing_is_enrolled() {
    let write = "call\tc1\tshell\t{\"script\": \"echo x >> ../past-runs.txt\"}";
    let peer = Peer::start(&[write, "finish-call"]);
    let dir = TempDir::new("act-tampered");
    let (out, mind) = (dir.path().join("run"), dir.path().join("mind"));
    let file = dir.path().join("past.txt");
    fs::write(&file, growing(4).encode()).unwrap();
    let flags = [
        "--reset-trigger-permille",
        "800",
        "--governor-acts",
        file.to_str().unwrap(),
        "--unjailed-shell",
    ];
    // Only a build that holds the store takes the flag.
    let enrol = ["--enrol-mind", mind.to_str().unwrap()];
    let enrol = if cfg!(feature = "mind") {
        &enrol[..]
    } else {
        &[]
    };
    let flags = [&flags[..], enrol].concat();
    let r = om_loop_unlimited(&peer, &out, &task_file(&dir), &flags);
    let said = refused(&r, 1);
    assert!(said.contains("regulator's verdicts failed"), "{said}");
    let text = fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("governor: refused: "), "{text}");
    assert!(!text.contains("enrol: "), "{text}");
    assert!(!out.join("enrol").exists() && !mind.exists());
}

/// A governor beside a graph policy: a reset costs the report, the files the
/// policy pins and the output allowance, and no trigger too low for them is
/// offered.
#[test]
fn the_governor_counts_the_files_a_graph_policy_pins() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("act-graph");
    let root = dir.path().join("checkout");
    write(&root, "src/a.rs", "pub fn a() {}\n");
    let (out, file) = (dir.path().join("run"), dir.path().join("past.txt"));
    fs::write(&file, growing(4).encode()).unwrap();
    let flags = [
        "--reset-trigger-permille",
        "800",
        "--max-output-tokens",
        "1000",
        "--governor-acts",
        file.to_str().unwrap(),
        "--workspace",
        root.to_str().unwrap(),
        "--workspace-commit",
        "0123456789abcdef0123456789abcdef01234567",
        "--graph-depth",
        "2",
        "--graph-file-budget-permille",
        "200",
    ];
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));
    let (plan, _) = read_run(&out);
    let cost = ResetCost {
        report: 819,
        files: 1638,
        output: 1000,
        lean: true,
    };
    assert_eq!(ResetCost::of(&plan, 8192), cost);
    let least = trigger_options(&plan, 8192).last().unwrap().tokens;
    assert!(least >= 819 + 1638 + 1000, "{least}");
}

#[test]
fn a_past_runs_file_is_written_new_and_never_through_a_link() {
    let dir = TempDir::new("past-new");
    let (link, there) = (dir.path().join("link"), dir.path().join("there"));
    std::os::unix::fs::symlink(&there, &link).unwrap();
    let r = om_loop_args(&["past-runs", "--out", link.to_str().unwrap()]);
    assert!(refused(&r, 1).contains("exists already"));
    let runs = growing(4);
    assert!(runs.write_new(&link).is_err());
    assert!(!there.exists());
    runs.write_new(&there).unwrap();
    let mode =
        std::os::unix::fs::PermissionsExt::mode(&fs::metadata(&there).unwrap().permissions());
    assert_eq!(mode & 0o077, 0, "for this account alone");
    assert!(runs.write_new(&there).is_err());
    assert_eq!(PastRuns::read(&there).unwrap(), runs);
    // Past the most that is read.
    let big = fs::File::create(dir.path().join("big")).unwrap();
    big.set_len(MAX_PAST_RUNS_BYTES + 1).unwrap();
    let e = PastRuns::read(&dir.path().join("big")).unwrap_err();
    assert!(e.contains("is past"), "{e}");
}

/// What a run used again, on a run whose every result is known.
#[test]
fn a_result_is_used_again_while_a_call_still_names_its_file() {
    let shell = |id: &str, script: &str| {
        let args = serde_json::json!({ "script": script });
        format!("call\t{id}\tshell\t{args}")
    };
    let peer = Peer::start(&[
        // 40,000 bytes, over the plan's clip of 16,384, about long.txt.
        &shell("c1", "yes abcdefg | head -c 40000 | tee long.txt"),
        // 2,000 bytes about once.txt, which nothing names later.
        &shell("c2", "yes abcdefg | head -c 2000 | tee once.txt"),
        &shell("c3", "wc -c < long.txt"),
        "finish-call",
    ]);
    let dir = TempDir::new("past-again");
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
    let run = past_run(&out, Some(b"PASS true\n"), Rule::Measured)
        .unwrap()
        .unwrap();
    let again: Vec<_> = run.turns.iter().map(|t| t.again).collect();
    assert_eq!(again, [0, 16_384 / 4, 16_384 / 4, 0]);
}

#[test]
fn the_governor_does_not_act_without_history_or_a_trigger() {
    let dir = TempDir::new("act-refused");
    let file = dir.path().join("past.txt");
    fs::write(&file, growing(3).encode()).unwrap();
    let file = file.to_str().unwrap();
    let paper = dir.path().join("paper.txt");
    fs::write(&paper, past(8, &[turn(1, 1, 0)]).encode()).unwrap();
    let paper = paper.to_str().unwrap();
    for (i, (flags, words)) in [
        (
            &["--reset-trigger-permille", "800", "--governor-acts", file][..],
            "too few past runs to act on",
        ),
        (
            &["--reset-trigger-permille", "800", "--governor-acts", paper][..],
            "are of version 1",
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
        (
            &["--turn-start-reset-permille", "400"][..],
            "needs --reset-trigger-permille",
        ),
        (
            &[
                "--reset-trigger-permille",
                "800",
                "--turn-start-reset-permille",
                "400",
            ][..],
            "where a user turn starts",
        ),
        (
            &[
                "--reset-trigger-permille",
                "800",
                "--turn-start-reset-permille",
                "400",
                "--governed",
            ][..],
            "stands without --governor-acts and --governed",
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

/// A file named in full and later by its path from the directory it is in is
/// one file, wherever that is, and another file's name is not. The directory
/// was once a fixed one, `/repo/`: right for the runs of corpus c3 and the
/// governor's pilots, which worked in `/c3/repo`, and for no other.
///
/// Beside a copy of the tree, only the plan can say which of the two the
/// path alone means; when it does not, the names stay apart.
#[test]
fn a_file_named_in_full_and_then_by_its_path_is_used_again() {
    let again = |task: &str, names: &[&str]| {
        let mut replies = Vec::new();
        for (i, named) in names.iter().enumerate() {
            // The first result is 2,000 bytes; the later calls print none.
            let does = ["true", "yes abcdefg | head -c 2000"][usize::from(i == 0)];
            let args = serde_json::json!({ "script": format!("{does} # {named}") });
            replies.push(format!("call\tc{i}\tshell\t{args}"));
        }
        replies.push("finish-call".into());
        let peer = Peer::start(&replies.iter().map(String::as_str).collect::<Vec<_>>());
        let dir = TempDir::new("past-both-names");
        let out = dir.path().join("run");
        let file = task_file(&dir);
        std::fs::write(&file, task).unwrap();
        ok(&om_loop_unlimited(&peer, &out, &file, &[]));
        let run = past_run(&out, Some(b"PASS true\n"), Rule::Measured);
        let turns = run.unwrap().unwrap().turns;
        turns.iter().map(|t| t.again).collect::<Vec<_>>()
    };
    let (full, silent) = ("/home/u/proj/src/a.rs", "Mend the tree.");
    assert_eq!(again(silent, &[full, "src/a.rs"]), [0, 500, 0]);
    assert_eq!(again(silent, &[full, "src/b.rs"]), [0, 0, 0]);
    let beside = [full, "/old/src/a.rs", "src/a.rs"];
    // The shorter of the two is the one a wrong choice would take.
    let shorter_first = ["/old/src/a.rs", full, "src/a.rs"];
    assert_eq!(again(silent, &shorter_first), [0, 0, 0, 0]);
    assert_eq!(again("Mend /home/u/proj.", &beside), [0, 500, 500, 0]);
    assert_eq!(again("Mend /old.", &beside), [0, 0, 0, 0]);
}

/// `past-runs --check` says what it replayed: the report and the pinned files
/// a reset costs are their shares of the window, and it never says nothing.
#[test]
fn a_check_says_what_each_reset_was_charged() {
    let dir = TempDir::new("check-lines");
    let file = dir.path().join("past");
    let kept = past(4, &[turn(100, 0, 0), turn(2000, 0, 0), turn(3000, 0, 0)]);
    fs::write(&file, kept.encode()).unwrap();
    let done = om_loop_args(&[
        "past-runs",
        "--check",
        file.to_str().unwrap(),
        "--window",
        "10000",
        "--trigger-permille",
        "500",
        "--budget-permille",
        "100",
        "--file-budget-permille",
        "50",
        "--max-output-tokens",
        "1000",
    ]);
    assert_eq!(done.status.code(), Some(0), "{done:?}");
    let said = String::from_utf8(done.stdout).unwrap();
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("check: cached_price_permille=100 report=1000 files=500 runs="),
        "{said}"
    );
}

#[test]
fn a_governed_run_leaves_the_regulator_s_log() {
    let dir = TempDir::new("governed-log");
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run");
    let o = om_loop_unlimited(&peer, &out, &task_file(&dir), &["--governed"]);
    assert!(o.status.success(), "{o:?}");
    let log = om_harness_model::regulate::REGULATOR_LOG;
    assert!(out.join(log).is_file());
}
