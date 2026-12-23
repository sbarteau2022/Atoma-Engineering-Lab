//! Packet B1-REC (ONE_MIND §8.4.15): the receipt recorder digests a context
//! page only when the engine binding says the page was written since its
//! digest was taken, and reuses the digest otherwise. With the digest check
//! on, every reuse is read again and compared, and a stale digest fails the
//! step by name. These tests run with the check on and see no failure, see
//! that a decode step digests about one page instead of its whole context,
//! and see that a write behind the scheduler's back is not answered from the
//! cache.
//!
//! Provenance: written in this repository for packet B1-REC (2026-12-18).

mod common;

use common::*;
use om_drive::Driver;
use om_regulator::ir::regulator::Mode;

fn step_clean(d: &mut Driver) {
    let r = d.step();
    assert!(
        d.last_failure().is_none() && d.failures().is_empty(),
        "step failed: {:?} / {:?}",
        d.last_failure(),
        r
    );
    let r = r.unwrap();
    if let om_drive::StepKind::NoPlan(_) = r.kind {
        panic!("stalled: {r:?}");
    }
}

#[test]
fn every_reused_digest_matches_its_page_dense_and_recurrent() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let mut d = open_serial(&f, Shape::small(), Mode::Shadow);
        d.set_page_digest_check(true);
        for r in workload() {
            d.submit(r).unwrap();
        }
        while !d.core().is_idle() {
            step_clean(&mut d);
        }
        let (hashed, reused) = d.page_digest_counts();
        assert!(
            reused > hashed,
            "the cache saved less than half the reads: hashed={hashed}, reused={reused} (recurrent={recurrent})"
        );
    }
}

#[test]
fn a_decode_step_digests_at_most_one_new_page_per_sequence() {
    // One request alone, page size 4, prompt 21, chunk 8. The step after the
    // last prefill chunk re-reads the pages that chunk wrote; from then on a
    // decode step writes one row, so it re-reads at most the one page the
    // step before wrote into, and reuses every older page.
    let f = Fixture::new(false);
    let mut d = open_serial(&f, Shape::small(), Mode::Shadow);
    d.set_page_digest_check(true);
    d.submit(request(1, prompt(7, 21), 24)).unwrap();
    let mut per_step = Vec::new();
    let mut prev = d.page_digest_counts();
    while !d.core().is_idle() {
        step_clean(&mut d);
        let now = d.page_digest_counts();
        per_step.push((now.0 - prev.0, (now.0 + now.1) - (prev.0 + prev.1)));
        prev = now;
    }
    // Steps that read at least 7 context pages (past the 21-token prompt) are
    // decode steps well past the prompt's last chunk.
    let late: Vec<_> = per_step.iter().filter(|(_, looked)| *looked >= 7).collect();
    assert!(late.len() >= 10, "too few late decode steps: {per_step:?}");
    for (hashed, looked) in late {
        assert!(
            *hashed <= 1,
            "a decode step re-read {hashed} of {looked} pages: {per_step:?}"
        );
    }
}

#[test]
fn a_write_behind_the_schedulers_back_is_not_answered_from_the_cache() {
    // Planted fault: change the bytes of a live context page between steps
    // through the engine. The binding moves the slot's stamp, so the next
    // step digests the page again instead of reusing the old digest, and the
    // digest check finds nothing stale.
    let f = Fixture::new(false);
    let mut d = open_serial(&f, Shape::small(), Mode::Shadow);
    d.set_page_digest_check(true);
    d.submit(request(1, prompt(3, 21), 12)).unwrap();
    // Past the prompt: page 0 (the first the scheduler hands out) holds the
    // request's first rows and its digest is cached.
    for _ in 0..5 {
        step_clean(&mut d);
    }
    let page = om_engine_sys::engine::PageId {
        index: 0,
        generation: 1,
    };
    let before = d.page_digest_counts();
    step_clean(&mut d);
    let steady = d.page_digest_counts().0 - before.0;

    let engine = d.engine_mut();
    let stamp = engine
        .page_write_stamp(page)
        .expect("slot 0 is in the pool");
    let mut bytes = engine.read_page(page).expect("slot 0 holds the first page");
    bytes[0] ^= 0xff;
    engine.write_page(page, &bytes).unwrap();
    assert_ne!(
        engine.page_write_stamp(page),
        Some(stamp),
        "a write did not move the stamp"
    );

    let before = d.page_digest_counts();
    step_clean(&mut d);
    let after_write = d.page_digest_counts().0 - before.0;
    assert_eq!(
        after_write,
        steady + 1,
        "the written page was not digested again"
    );
}

/// The premise the cache stands on (review F1 of
/// `evidence/review/recorder-cache-R15.txt`): a step changes no page outside
/// the pages its rows land in. Every pool page is read before and after each
/// step; a page whose bytes changed must be among the step's
/// `pages_appended`. A pool of 24 pages and one of 14 (one request alone
/// needs 13), prefix cache on, dense and recurrent. This holds for the reference executor; the MLX executor's run
/// of it is the Mac's.
#[test]
fn a_step_changes_no_page_outside_the_pages_its_rows_land_in() {
    let tight = Shape {
        pages: 14,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: true,
    };
    for recurrent in [false, true] {
        for shape in [Shape::small(), tight] {
            let f = Fixture::new(recurrent);
            let mut d = open_serial(&f, shape, Mode::Shadow);
            for r in workload() {
                d.submit(r).unwrap();
            }
            let slots: Vec<om_engine_sys::engine::PageId> = (0..shape.pages)
                .map(|index| om_engine_sys::engine::PageId {
                    index,
                    generation: 1,
                })
                .collect();
            let read_all = |d: &mut Driver| -> Vec<Vec<u8>> {
                let e = d.engine_mut();
                slots.iter().map(|p| e.read_page(*p).unwrap()).collect()
            };
            let mut seen = 0usize;
            let mut checked = 0u32;
            while !d.core().is_idle() {
                let before = read_all(&mut d);
                step_clean(&mut d);
                let after = read_all(&mut d);
                let log = d.core_log().unwrap();
                let entries = log.entries();
                let mut appended = std::collections::BTreeSet::new();
                for e in &entries[seen..] {
                    if let om_core::Entry::Step(s) = e {
                        appended.extend(s.body().pages_appended.iter().map(|p| p.id));
                    }
                }
                seen = entries.len();
                for (p, (b, a)) in slots.iter().zip(before.iter().zip(&after)) {
                    if b != a {
                        checked += 1;
                        assert!(
                            appended.contains(&p.packed()),
                            "slot {} changed outside the step's written pages {appended:?} \
                             (recurrent={recurrent}, pages={})",
                            p.index,
                            shape.pages
                        );
                    }
                }
            }
            assert!(checked > 0, "no page changed at all");
        }
    }
}
