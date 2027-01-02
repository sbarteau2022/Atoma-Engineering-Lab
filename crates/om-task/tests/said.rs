//! What the report says of a task: its verdict, its cost and its page.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

mod common;

use common::{run, run_after, Temp};
use om_harness::ir::harness::Digest32;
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
        coordinator: Err("none".into()),
        order: order_of(std::slice::from_ref(&agent)),
        agents: vec![agent],
        governed: Err("none".into()),
    }
}

/// The files of the task in `dir` as text: task.json and the page.
fn files(dir: &Path, merge: Option<&str>, prices: Option<&Prices>) -> (String, String) {
    let all = task(dir, merge).files_priced(prices).unwrap();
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
    assert!(page.contains("failed: the merge was refused"), "{page}");
    let (json, _) = files(&t.0, Some("merged"), None);
    assert!(
        json.contains("\"verdict\": \"finished_unverified\""),
        "{json}"
    );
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
