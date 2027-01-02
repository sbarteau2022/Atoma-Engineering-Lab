//! What the report says of a task: its verdict, its cost and its page.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

mod common;

use common::{run, run_after, Temp};
use om_harness::ir::harness::Digest32;
use om_harness_model::govern::{Review, Rollback, RolledBack, Verified};
use om_task::agent::{Agent, Recorded};
use om_task::prices::Prices;
use om_task::{order_of, Task};
use om_times::{Call, How, Side, What, Writer};
use std::path::Path;

fn task(dir: &Path, merge: Option<&str>) -> Task {
    let agent = Agent {
        name: "loop".into(),
        record: Ok(Recorded::read(dir).unwrap()),
    };
    Task {
        head: Digest32([1; 32]),
        merge: merge.map(str::to_string),
        failed_slices: merge.map(|_| Vec::new()),
        coordinator: Err("none".into()),
        order: order_of(std::slice::from_ref(&agent)),
        agents: vec![agent],
        governed: Err("none".into()),
    }
}

/// The files of the task in `dir` as text: task.json and the page.
fn files(dir: &Path, merge: Option<&str>, prices: Option<&Prices>) -> (String, String) {
    text(&task(dir, merge), prices)
}

fn text(task: &Task, prices: Option<&Prices>) -> (String, String) {
    let all = task.files_priced(prices).unwrap();
    let text = |name: &str| String::from_utf8(all[name].clone()).unwrap();
    (text("task.json"), text("index.html"))
}

fn list() -> Prices {
    let line =
        "model m read 2026-12-28 source https://example.org/p input 3 output 5 thinking in_output";
    Prices::parse(format!("om-prices v1\n{line}\n").as_bytes()).unwrap()
}

/// TSK-1.
#[test]
fn a_task_whose_merge_was_refused_has_not_passed() {
    let t = Temp::new("refused");
    run(&t.0, &[0, 1, 2, 3]);
    let (json, page) = files(&t.0, Some("refused"), None);
    assert!(json.contains("\"verdict\": \"failed\""), "{json}");
    assert!(json.contains("\"om-report task v2\""), "{json}");
    assert!(
        page.contains("failed: the dispatch's merge is refused"),
        "{page}"
    );
    let (json, _) = files(&t.0, Some("merged"), None);
    assert!(
        json.contains("\"verdict\": \"finished_unverified\""),
        "{json}"
    );
}

/// A dispatch passes only when its merge is `merged`. A slice refused at its
/// submission leaves `not-run`, and every agent's own loop finished.
#[test]
fn a_dispatch_that_did_not_merge_has_failed() {
    let t = Temp::new("not-run");
    run(&t.0, &[0, 1, 2, 3]);
    for word in ["not-run", "a word not known yet"] {
        let mut task = task(&t.0, Some(word));
        task.failed_slices = Some(vec!["packet-b".into(), "packet-c".into()]);
        let (json, page) = text(&task, None);
        assert!(json.contains("\"verdict\": \"failed\""), "{word}: {json}");
        let why = format!(
            "the dispatch's merge is {word}, not merged; slices not succeeded: packet-b packet-c"
        );
        assert!(page.contains(&why), "{page}");
    }
}

/// A governed record of `reviews`, not integrated.
fn governed(reviews: &[bool]) -> Verified {
    let review = |accept: bool| Review {
        reviewer: "r".into(),
        reviewer_model: None,
        dispatch_head: Digest32([2; 32]),
        accept,
        predictions: Vec::new(),
        attempts: Vec::new(),
        findings: Vec::new(),
        points: Vec::new(),
    };
    Verified {
        head: Digest32([3; 32]),
        head_behind: false,
        prereg: "P-1".into(),
        predictions: 0,
        dispatched: true,
        handbacks: 0,
        points: Vec::new(),
        reviews: reviews.iter().map(|&a| ("r".to_string(), a)).collect(),
        integrated: false,
        claimed: Vec::new(),
        reviewed: reviews.iter().map(|&a| review(a)).collect(),
        rollback: None,
    }
}

/// The verdict covers the governed record: a rollback or a last review that
/// rejects fails the task, and without an integration the review is not done.
#[test]
fn the_verdict_covers_the_governed_record() {
    let t = Temp::new("governed-verdict");
    run(&t.0, &[0, 1, 2, 3]);
    let mut integrated = governed(&[false, true]);
    integrated.integrated = true;
    let rolled = |finished: bool| {
        let mut v = governed(&[true]);
        v.integrated = !finished;
        v.rollback = Some(RolledBack {
            entry: 5,
            file: Rollback {
                by: "owner".into(),
                cause: "regression".into(),
                evidence: "why.txt".into(),
            },
            finished,
        });
        v
    };
    let (rolled_back, started) = (rolled(true), rolled(false));
    let cases = [
        (
            governed(&[]),
            "finished_unverified",
            "the governed review is not done",
        ),
        (
            governed(&[true]),
            "finished_unverified",
            "the governed review is not done",
        ),
        (
            governed(&[false, true]),
            "finished_unverified",
            "the governed review is not done",
        ),
        (
            governed(&[true, false]),
            "failed",
            "the last review rejects the work",
        ),
        (rolled_back, "failed", "the integration was rolled back"),
        (started, "failed", "the integration was rolled back"),
        (integrated, "finished_unverified", "with no verifier"),
    ];
    for (record, verdict, why) in cases {
        let mut task = task(&t.0, Some("merged"));
        task.governed = Ok(record);
        let (json, page) = text(&task, None);
        assert!(
            json.contains(&format!("\"verdict\": \"{verdict}\"")),
            "{why}: {json}"
        );
        assert!(page.contains(why), "{why}\n{page}");
        assert!(json.contains("a governed dispatch"), "{json}");
    }
}

/// TSK-3: one reply of two reports cached input, the other says nothing.
#[test]
fn input_some_replies_served_from_a_cache_has_no_price_in_a_list_without_one() {
    let t = Temp::new("cached");
    let plan = run_after(1, &t.0, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let model = om_harness::sha256(b"scripted model");
    om_harness_model::meter::write_model_name(&t.0, model, "m").unwrap();
    std::fs::write(t.0.join("run.txt"), "transcript: not kept\n").unwrap();
    let mut log = Writer::create(&t.0, Side::Harness, plan).unwrap();
    for (n, cached) in [(1, Some(40)), (2, None)] {
        let call = Call {
            n,
            request: om_harness::sha256(&[n as u8]),
            sent: u64::from(n),
            answered: None,
            how: How::AnsweredWhole,
            cached,
            thinking: None,
            pieces: Vec::new(),
        };
        log.append(&What::Call(call)).unwrap();
    }
    log.close().unwrap();
    let (cost, _) = Recorded::read(&t.0).unwrap().cost(Some(&list()));
    let why = cost.unwrap_err();
    assert!(why.contains("reported 40 cached input tokens"), "{why}");
}

/// TSK-2: the page says what task.json's summary holds.
#[test]
fn the_page_states_the_summary_with_what_it_lacks() {
    let t = Temp::new("page");
    run(&t.0, &[0, 1, 2, 3]);
    let model = om_harness::sha256(b"scripted model");
    om_harness_model::meter::write_model_name(&t.0, model, "m").unwrap();
    let (json, page) = files(&t.0, None, Some(&list()));
    assert!(json.contains("\"om-report task v2\""), "{json}");
    // 100 input at 3 and 10 output at 5 pico-dollars.
    for want in [
        "finished unverified",
        "0.000000000350 USD",
        "m: price read 2026-12-28 at https://example.org/p",
        "input 100<br>output 10",
        "thinking not known: ",
        "<dt>Model calls</dt><dd>1</dd>",
        "<dt>Wall time</dt><dd>not known: ",
        "loop: not known: the run kept no energy log",
    ] {
        assert!(page.contains(want), "{want}\n{page}");
    }
    let (_, page) = files(&t.0, None, None);
    assert!(page.contains("<dt>Cost</dt><dd>not known: agent loop: no price list was given"));
    assert!(!page.contains("no dated price list is kept yet"), "{page}");
}

/// The bytes that say they are a report of version 1, and no others.
#[test]
fn an_earlier_form_is_told_by_its_format_alone() {
    let form = |v: &str| format!("{{\"format\": \"{v}\"}}").into_bytes();
    assert!(om_task::earlier_form(&form("om-report task v1")));
    assert!(!om_task::earlier_form(&form("om-report task v2")));
    assert!(!om_task::earlier_form(b"not json"));
}
