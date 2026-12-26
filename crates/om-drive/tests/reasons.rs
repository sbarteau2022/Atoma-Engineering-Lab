//! Reasons survive (scheduler intake audit F18): a refusal or an error that
//! the driver meets reaches its caller or a log with its cause, and work the
//! driver cannot do is refused up front instead of dropped.
//!
//! Provenance: written in this repository (first added in commit 438815f,
//! 2026-12-13, "Scheduler driver: close F6, F10 and F18 with tests, and stop
//! dropping reasons").

mod common;
use common::*;
use om_drive::{Driver, StepKind, MAX_FAILURES_KEPT};
use om_engine_sys::engine::PageId;
use om_regulator::ir::regulator::Mode;
use om_sched::abi::RT_STALE_REF;
use om_sched::record::Decision;

fn serial() -> Shape {
    Shape {
        pages: 24,
        max_running: 1,
        max_seqs_per_step: 1,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// The failed plans the decision log names, in order: `(plan_id, status)`.
fn failed_plans(d: &Driver) -> Vec<(u64, i32)> {
    d.decision_log()
        .unwrap()
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::StepFailed {
                plan_id, status, ..
            } => Some((*plan_id, *status)),
            _ => None,
        })
        .collect()
}

/// Submits `id`, steps until it holds a page, frees that page behind the
/// scheduler's back (the owner-approved fault injection) and steps until the
/// engine has refused the plan that needed it.
fn break_one(d: &mut Driver, id: u64) {
    d.submit(request(id, prompt(id as u32, 5), 3)).unwrap();
    let before = d.stats().steps_failed;
    let mut broken = false;
    for _ in 0..40 {
        let r = d.step().unwrap();
        assert!(!matches!(r.kind, StepKind::NoPlan(_)), "{r:?}");
        if !broken && d.core().running_ids() == vec![id] {
            let page = d
                .decision_log()
                .unwrap()
                .receipts()
                .iter()
                .rev()
                .find_map(|r| match &r.body().decision {
                    Decision::Granted { seq, pages } if *seq == id => pages.last().copied(),
                    _ => None,
                })
                .expect("the running request was granted a page");
            d.engine_mut()
                .free_pages(&[PageId {
                    index: page.index,
                    generation: page.generation,
                }])
                .unwrap();
            broken = true;
        }
        if d.stats().steps_failed > before {
            assert!(d.core().is_idle());
            d.take_ended();
            return;
        }
    }
    panic!("request {id} never failed");
}

#[test]
fn the_text_of_every_refused_plan_is_kept_not_only_the_last() {
    let f = Fixture::new(false);
    let mut d = open_serial(&f, serial(), Mode::Shadow);
    for id in [1u64, 2, 3] {
        break_one(&mut d, id);
    }
    let kept = d.failures();
    let log = failed_plans(&d);
    assert_eq!(kept.len(), 3);
    assert_eq!(d.failures_lost(), 0);
    for (k, (plan_id, status)) in kept.iter().zip(&log) {
        assert_eq!((k.plan_id, k.status), (*plan_id, *status), "{k:?}");
        assert_eq!(k.status, RT_STALE_REF);
        assert!(k.text.contains("stale"), "the engine's own text: {k:?}");
    }
    assert_eq!(
        kept.iter()
            .map(|k| k.plan_id)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3,
        "three different plans"
    );
    assert_eq!(d.last_failure(), Some(kept[2].text.as_str()));
}

#[test]
fn only_the_most_recent_failures_are_kept_and_the_older_ones_are_counted() {
    let f = Fixture::new(false);
    let mut d = open_serial(&f, serial(), Mode::Off);
    let total = MAX_FAILURES_KEPT + 6;
    for id in 1..=total as u64 {
        break_one(&mut d, id);
    }
    let log = failed_plans(&d);
    assert_eq!(log.len(), total);
    assert_eq!(d.failures().len(), MAX_FAILURES_KEPT);
    assert_eq!(d.failures_lost(), 6, "the ones that fell out are counted");
    let tail: Vec<u64> = log[6..].iter().map(|(p, _)| *p).collect();
    let kept: Vec<u64> = d.failures().iter().map(|k| k.plan_id).collect();
    assert_eq!(kept, tail, "the newest, oldest first");
}

#[test]
fn work_the_driver_has_no_store_for_is_refused_when_the_driver_opens() {
    let f = Fixture::new(false);
    let mut cfg = drive_config(&f, serial(), Mode::Shadow);
    cfg.sched.persist = true;
    let e = Driver::open(cfg, &f.spec, f.identity.clone())
        .err()
        .expect("persist must be refused")
        .to_string();
    assert!(e.starts_with("drive.open: "), "{e}");
    assert!(e.contains("no store") && e.contains("persist=true"), "{e}");
    // Without it the same configuration opens.
    let cfg = drive_config(&f, serial(), Mode::Shadow);
    assert!(Driver::open(cfg, &f.spec, f.identity.clone()).is_ok());
}
