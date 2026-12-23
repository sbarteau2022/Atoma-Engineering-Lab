//! A corrupted page is named by the replay at the step that reads it, on a
//! log the driver's recorder made from the reference engine.
//!
//! This is the case `om-core/tests/engine_replay.rs`
//! (`one_corrupted_page_is_named_at_the_step_that_reads_it`) ran on
//! `om_core::reference`, which PR 99 (DEL-3) deletes; it was the only test of
//! `om_core::replay::compare` on logs of real engine steps naming a step
//! (review janitor-pr99-R15 F3). Here the logs are the recorder's: the same
//! workload on two fresh drivers, one byte of one page of request 1 flipped
//! in the second between two plans, as a bad store restore would.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-OWED), after
//! the om-core case of commit 2451105.

mod common;
use common::*;
use om_core::ir::StepField;
use om_core::replay::{compare, Difference};
use om_core::{CoreLog, Entry};
use om_drive::{Driver, StepKind};
use om_engine_sys::engine::PageId;
use om_regulator::ir::regulator::Mode;
use om_sched::types::Request;

/// Three requests with prompts that share no page, so the flipped page is
/// read by request 1 alone.
fn reqs() -> Vec<Request> {
    vec![
        request(1, prompt(3, 13), 16),
        request(2, prompt(5, 9), 12),
        request(3, prompt(7, 11), 10),
    ]
}

/// The run on a fresh driver. With `flip = Some((plan, page))`, one byte of
/// `page` is flipped through the engine once plan `plan` has completed.
fn session(f: &Fixture, flip: Option<(u64, PageId)>) -> CoreLog {
    let mut d = Driver::open(
        drive_config_serial(f, Shape::small(), Mode::Shadow),
        &f.spec,
        f.identity.clone(),
    )
    .unwrap();
    for r in reqs() {
        d.submit(r).unwrap();
    }
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        assert!(d.failures().is_empty(), "{:?}", d.failures());
        if let StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
        if let Some((plan, page)) = flip {
            if r.plan_id == Some(plan) {
                let mut bytes = d.engine_mut().read_page(page).unwrap();
                bytes[0] ^= 0x01;
                d.engine_mut().write_page(page, &bytes).unwrap();
            }
        }
    }
    d.core_log().unwrap()
}

#[test]
fn one_corrupted_page_is_named_at_the_step_that_reads_it() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let recorded = session(&f, None);
        // A decode step of request 1 that reads a context page, past the
        // first plans: the step to be named, and the page it reads first.
        let (at, plan, page) = recorded
            .entries()
            .iter()
            .enumerate()
            .find_map(|(i, e)| match e {
                Entry::Step(s)
                    if s.body().request_id == 1
                        && s.body().plan_id > 4
                        && !s.body().pages_read.is_empty() =>
                {
                    Some((i, s.body().plan_id, s.body().pages_read[0].id))
                }
                _ => None,
            })
            .expect("request 1 reads a context page");
        let page = PageId {
            index: (page & 0xffff_ffff) as u32,
            generation: (page >> 32) as u32,
        };
        let tampered = session(&f, Some((plan - 1, page)));
        let report = compare(&recorded, &tampered).unwrap();
        let label = format!("recurrent={recurrent}, plan={plan}, entry={at}");
        match &report.first_difference {
            Some(Difference::Step {
                entry,
                request_id,
                fields,
                ..
            }) => {
                assert_eq!((*entry, *request_id), (at, 1), "{label}");
                assert!(
                    fields.contains(&StepField::PagesRead),
                    "{label}: {fields:?}"
                );
            }
            other => panic!("{label}: expected a step difference, got {other:?}"),
        }
        // Nothing before that step differs.
        assert_eq!(report.entries_compared, at + 1, "{label}");
    }
}
