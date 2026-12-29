//! Packet MEM-8 (ONE_MIND.md §3.5.6): which state is given up first, and one
//! budget of bytes over the pages and the states.
//!
//! Provenance: written in this repository; no outside code.

use super::support::*;
use super::*;
use crate::ByteBudget;

/// A recurrent model under the DAG with one running sequence: two slots are
/// the sequence's own, the rest hold cached states.
fn valued(snapshot_count: u32) -> SchedulerConfig {
    SchedulerConfig {
        resume_value: true,
        max_running: 1,
        snapshot_count,
        checkpoint_stride: Some(1),
        ..dag_cfg(true)
    }
}

/// How many pages from the start each cached state stands at.
fn depths(c: &SchedulerCore) -> Vec<u64> {
    let mut out: Vec<u64> = c
        .snap_cache
        .keys()
        .map(|h| {
            let mut d = 1;
            let mut at = c.blocks_info.get(h).and_then(|b| b.parent);
            while let Some(p) = at {
                d += 1;
                at = c.blocks_info.get(&p).and_then(|b| b.parent);
            }
            d
        })
        .collect();
    out.sort_unstable();
    out
}

fn run_one(s: &mut Session, id: u64, prompt: Vec<u32>) {
    s.submit(req(id, prompt, 2)).unwrap();
    let (done, _) = run(s, scripted_answers);
    assert_eq!(done.len(), 1);
}

#[test]
fn the_options_are_refused_without_what_they_need() {
    let open = |c: SchedulerConfig| {
        let (pages, snaps) = pool(&c);
        Session::open(c, pages, snaps, Box::new(crate::policy::FcfsLazyLru)).map(|_| ())
    };
    let kind = |c| open(c).unwrap_err().kind;
    let no_model = SchedulerConfig {
        resume_value: true,
        ..dag_cfg(false)
    };
    assert_eq!(kind(no_model), RefusalKind::ConfigResumeValue);
    let ends = SchedulerConfig {
        prompt_end_states: true,
        ..valued(8)
    };
    assert_eq!(kind(ends), RefusalKind::ConfigResumeValue);
    let budget = |bytes| ByteBudget {
        bytes,
        page_bytes: 3,
        state_bytes: 10,
    };
    let alone = SchedulerConfig {
        resume_value: false,
        byte_budget: Some(budget(1000)),
        ..valued(8)
    };
    assert_eq!(kind(alone), RefusalKind::ConfigByteBudget);
    // Three states for the one running sequence and one page: 33 bytes.
    let with = |bytes| SchedulerConfig {
        byte_budget: Some(budget(bytes)),
        ..valued(8)
    };
    assert_eq!(kind(with(32)), RefusalKind::ConfigByteBudget);
    let zero = SchedulerConfig {
        byte_budget: Some(ByteBudget {
            page_bytes: 0,
            ..budget(1000)
        }),
        ..valued(8)
    };
    assert_eq!(kind(zero), RefusalKind::ConfigByteBudget);
    open(with(33)).unwrap();
}

/// Before the packet a page edge reached with no slot free got no state, so
/// the cache kept the states of the first edges for good. Now every edge gets
/// its state and an earlier one is given up for it.
#[test]
fn a_page_edge_gets_its_state_when_no_slot_is_free() {
    let prompt: Vec<u32> = (1..=32).collect();
    let mut longer = prompt.clone();
    longer.extend(100..104);
    let mut hit = [0u64; 2];
    for (i, on) in [false, true].into_iter().enumerate() {
        let mut s = session(SchedulerConfig {
            resume_value: on,
            ..valued(3)
        });
        run_one(&mut s, 1, prompt.clone());
        let d = depths(s.core());
        assert_eq!(d, if on { vec![8] } else { vec![1] }, "resume_value={on}");
        run_one(&mut s, 2, longer.clone());
        hit[i] = s.core().stats.prefix_hit_tokens;
    }
    assert_eq!(hit, [4, 32]);
}

/// With three slots for cached states along one chain of eight page edges:
/// the covered state of the least gap goes first and a tie goes to the
/// oldest use, so the states thin out toward the start (the worked order is
/// in the comment of `states_given_up`).
#[test]
fn the_covered_state_of_the_least_gap_goes_first() {
    let mut s = session(valued(5));
    run_one(&mut s, 1, (1..=32).collect());
    assert_eq!(depths(s.core()), vec![4, 7, 8]);
    // Plain order by last use keeps the last three edges it had a slot for.
    let mut old = session(SchedulerConfig {
        resume_value: false,
        ..valued(5)
    });
    run_one(&mut old, 1, (1..=32).collect());
    assert_eq!(depths(old.core()), vec![1, 2, 3]);
}

/// Under a budget, bytes that held pages hold states when a page edge needs
/// one, and go back to pages when a prompt needs them; what is in use never
/// passes the budget, and the largest prompt is the one the bytes hold.
#[test]
fn one_budget_of_bytes_moves_between_pages_and_states() {
    // Three states of the running sequence (12 bytes) and 12 pages; at open
    // two slots are free and the third state's bytes are pages.
    let c = SchedulerConfig {
        byte_budget: Some(ByteBudget {
            bytes: 24,
            page_bytes: 1,
            state_bytes: 4,
        }),
        ..valued(8)
    };
    let mut s = session(c);
    assert_eq!(s.core().free_pages.len(), 16);
    assert_eq!(s.core().free_snaps.len(), 2);
    assert_eq!(s.core().held_pages.len(), 16);
    assert_eq!(s.core().held_snaps.len(), 6);
    // Nine pages: a state at an edge costs four pages not in use.
    run_one(&mut s, 1, (1..=32).collect());
    let states = s.core().snap_cache.len();
    assert!(states > 0, "no state was kept under the budget");
    assert_eq!(s.core().held_snaps.len(), 6 - states);
    // Its bytes were pages; bytes not asked for again stay out of use.
    assert!(s.core().held_pages.len() >= 16 + 4 * states);
    // An unrelated prompt of eleven pages takes the bytes back.
    run_one(&mut s, 2, (200..242).collect());
    s.check_conservation().unwrap();
    assert!(s.core().stats.evicted_snapshots > 0);
    // Thirteen pages do not fit the twelve the bytes hold beside three states.
    let r = s.submit(req(3, (300..350).collect(), 2)).unwrap_err();
    assert_eq!(r.kind, RefusalKind::ExceedsPool);
    assert_eq!(r.detail[1], 12);
}
