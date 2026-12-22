//! Stage OFF (packet GDN-REPLAY, ONE_MIND.md §3.4.5.6): evicted recurrent
//! checkpoints go to disk and come back for a prefix hit.
//!
//! Provenance: written in this repository for stage OFF, 2026-12-21. The
//! engine is the scripted one of `support.rs` (input data for a pure state
//! machine, not evidence about any engine); the "disk" is the test's own
//! map from block hash to the slot that was spilled.

use super::support::*;
use super::*;

fn spill_cfg() -> SchedulerConfig {
    let mut k = cfg(true, true);
    // Two running requests need four slots; two more hold checkpoints until
    // the second request's admission evicts them.
    k.snapshot_count = 4;
    k.spill_snapshots = true;
    k
}

/// Runs to idle. Every `SpillSnapshot` is confirmed when `confirm` is set
/// (as a driver does once the bytes are on disk); every action is returned
/// in the order the core asked for it.
fn drive(c: &mut Session, confirm: bool) -> (Vec<IoAction>, Vec<Completion>) {
    let mut io = Vec::new();
    let mut done = Vec::new();
    for _ in 0..1_000 {
        let Some(plan) = c.next_step().unwrap() else {
            return (io, done);
        };
        for a in c.take_io() {
            if let (true, IoAction::SpillSnapshot { hash, .. }) = (confirm, &a) {
                c.spilled(*hash).unwrap();
            }
            io.push(a);
        }
        let answers = scripted_answers(&plan);
        done.extend(c.complete_step(result_of(&plan, &answers)).unwrap());
        done.extend(c.take_stray_completions());
        c.check_conservation().unwrap();
    }
    panic!("no idle after 1,000 steps");
}

/// A then (B and C together, which evicts A's checkpoints), then A's prompt
/// again as request 4.
fn script(confirm: bool) -> (Session, Vec<IoAction>, Vec<Completion>) {
    let mut c = session(spill_cfg());
    let prompt: Vec<u32> = (1..=13).collect();
    c.submit(req(1, prompt.clone(), 2)).unwrap();
    let (mut io, mut done) = drive(&mut c, confirm);
    assert!(
        c.cached_snapshot_count() >= 1,
        "A cached no checkpoint, so the script tests nothing"
    );
    c.submit(req(2, (101..=113).collect(), 2)).unwrap();
    c.submit(req(3, (201..=213).collect(), 2)).unwrap();
    let (more, d) = drive(&mut c, confirm);
    io.extend(more);
    done.extend(d);
    c.submit(req(4, prompt, 2)).unwrap();
    let (more, d) = drive(&mut c, confirm);
    io.extend(more);
    done.extend(d);
    (c, io, done)
}

fn admitted_hit(c: &Session, request: u64) -> u32 {
    decisions(c)
        .into_iter()
        .find_map(|d| match d {
            Decision::Admitted {
                request: r,
                hit_tokens,
                ..
            } if r == request => Some(hit_tokens),
            _ => None,
        })
        .unwrap()
}

#[test]
fn an_evicted_checkpoint_is_spilled_and_a_later_hit_restores_it() {
    let (c, io, done) = script(true);
    let spills: Vec<_> = io
        .iter()
        .filter_map(|a| match a {
            IoAction::SpillSnapshot { hash, snap } => Some((*hash, *snap)),
            _ => None,
        })
        .collect();
    assert!(
        !spills.is_empty(),
        "B and C's admission spilled nothing: {io:?}"
    );
    let restores: Vec<_> = io
        .iter()
        .filter_map(|a| match a {
            IoAction::RestoreSnapshot { hash, snap } => Some((*hash, *snap)),
            _ => None,
        })
        .collect();
    assert_eq!(
        restores.len(),
        1,
        "request 4 restores its deepest checkpoint: {io:?}"
    );
    let (hash, slot) = restores[0];
    assert!(
        spills.iter().any(|(h, _)| *h == hash),
        "the restored block is one that was spilled"
    );
    // The restore is recorded, and request 4 resumed past the restored block.
    assert!(decisions(&c).contains(&Decision::SnapshotRestored {
        request: 4,
        hash,
        snap: slot,
    }));
    assert!(admitted_hit(&c, 4) > 0, "request 4 recomputed its prefix");
    let st = c.stats();
    assert_eq!(st.spilled_snapshots, spills.len() as u64);
    assert_eq!(st.restored_snapshots, 1);
    // The scripted engine's tokens depend only on the sequence and the
    // position, so a resumed request answers what a recomputed one does.
    let (_, _, plain) = script(false);
    let tokens = |d: &[Completion]| {
        let mut v: Vec<_> = d.iter().map(|c| (c.id, c.tokens.clone())).collect();
        v.sort();
        v
    };
    assert_eq!(tokens(&done), tokens(&plain));
}

#[test]
fn an_unconfirmed_spill_is_never_a_hit() {
    let (c, io, _) = script(false);
    assert!(io
        .iter()
        .any(|a| matches!(a, IoAction::SpillSnapshot { .. })));
    assert!(
        !io.iter()
            .any(|a| matches!(a, IoAction::RestoreSnapshot { .. })),
        "a checkpoint the driver never confirmed was restored: {io:?}"
    );
    assert_eq!(
        admitted_hit(&c, 4),
        0,
        "a hit without a checkpoint to resume from"
    );
    assert_eq!(c.stats().restored_snapshots, 0);
}

#[test]
fn a_spill_confirmation_the_core_did_not_ask_for_is_refused() {
    let mut c = session(spill_cfg());
    assert_eq!(
        c.spilled([7; 32]).unwrap_err().kind,
        RefusalKind::SpillNotPending
    );
    let mut off = session(cfg(true, true));
    assert_eq!(
        off.spilled([7; 32]).unwrap_err().kind,
        RefusalKind::SpillNotPending
    );
    // A confirmation counts once.
    let (mut c2, io, _) = script(true);
    let Some(IoAction::SpillSnapshot { hash, .. }) = io
        .iter()
        .find(|a| matches!(a, IoAction::SpillSnapshot { .. }))
    else {
        unreachable!()
    };
    assert_eq!(
        c2.spilled(*hash).unwrap_err().kind,
        RefusalKind::SpillNotPending
    );
    c.check_conservation().unwrap();
}

#[test]
fn spill_needs_a_recurrent_model_the_prefix_cache_and_no_restart_persistence() {
    for (recurrent, prefix, persist) in [
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let mut k = cfg(recurrent, prefix);
        k.spill_snapshots = true;
        k.persist = persist;
        let (pages, snaps) = pool(&k);
        let Err(e) = Session::open(k, pages, snaps, Box::new(crate::policy::FcfsLazyLru)) else {
            panic!("opened with spill and {recurrent} {prefix} {persist}");
        };
        assert_eq!(
            e.kind,
            RefusalKind::ConfigSpill,
            "{recurrent} {prefix} {persist}"
        );
    }
}

// Spill changes the log only where it acts: with it off, the same script
// writes no tag 22 or 23 and no event 0x0b.
#[test]
fn a_run_without_spill_writes_none_of_its_records() {
    let mut c = session(cfg(true, true));
    c.submit(req(1, (1..=13).collect(), 2)).unwrap();
    let _ = drive(&mut c, false);
    assert!(c.take_io().is_empty());
    assert!(!decisions(&c).iter().any(|d| matches!(
        d,
        Decision::SnapshotSpilled { .. } | Decision::SnapshotRestored { .. }
    )));
}

// ------------------------------------------------- revision 3: page runs
//
// The M1 dry run at 6cd7de00 (evidence/m1/ts1e/6cd7de00…/off-dry) spilled
// nothing: under the served sizing (snapshots 44 >= pages 40) the scheduler
// runs short of pages first, and a page eviction dropped the block's page
// and its checkpoint together. These tests size the pools the same way
// round: snapshot slots to spare, pages short.

fn page_cfg(index: crate::types::PrefixIndex) -> SchedulerConfig {
    let mut k = cfg(true, true);
    // A leaves 3 full blocks cached; B and C together need all 8 pages, so
    // their admissions evict A's blocks. Slots never run short.
    k.page_count = 8;
    k.snapshot_count = 16;
    k.spill_snapshots = true;
    k.prefix_index = index;
    k
}

/// Runs to idle, confirming every spill of either kind when `confirm`.
fn drive_pages(c: &mut Session, confirm: bool) -> (Vec<IoAction>, Vec<Completion>) {
    let mut io = Vec::new();
    let mut done = Vec::new();
    for _ in 0..1_000 {
        let Some(plan) = c.next_step().unwrap() else {
            return (io, done);
        };
        for a in c.take_io() {
            match (&a, confirm) {
                (IoAction::SpillSnapshot { hash, .. }, true) => c.spilled(*hash).unwrap(),
                (IoAction::SpillPage { hash, .. }, true) => c.page_spilled(*hash).unwrap(),
                _ => {}
            }
            io.push(a);
        }
        let answers = scripted_answers(&plan);
        done.extend(c.complete_step(result_of(&plan, &answers)).unwrap());
        done.extend(c.take_stray_completions());
        c.check_conservation().unwrap();
    }
    panic!("no idle after 1,000 steps");
}

fn page_script(
    index: crate::types::PrefixIndex,
    spill: bool,
    confirm: bool,
) -> (Session, Vec<IoAction>, Vec<Completion>) {
    let mut k = page_cfg(index);
    k.spill_snapshots = spill;
    let mut c = session(k);
    let prompt: Vec<u32> = (1..=13).collect();
    c.submit(req(1, prompt.clone(), 2)).unwrap();
    let (mut io, mut done) = drive_pages(&mut c, confirm);
    c.submit(req(2, (101..=113).collect(), 2)).unwrap();
    c.submit(req(3, (201..=213).collect(), 2)).unwrap();
    let (more, d) = drive_pages(&mut c, confirm);
    io.extend(more);
    done.extend(d);
    c.submit(req(4, prompt, 2)).unwrap();
    let (more, d) = drive_pages(&mut c, confirm);
    io.extend(more);
    done.extend(d);
    (c, io, done)
}

fn tokens_of(d: &[Completion]) -> Vec<(u64, Vec<u32>)> {
    let mut v: Vec<_> = d.iter().map(|c| (c.id, c.tokens.clone())).collect();
    v.sort();
    v
}

#[test]
fn a_page_eviction_spills_the_run_and_its_checkpoint_and_a_hit_brings_both_back() {
    for index in [
        crate::types::PrefixIndex::Pages,
        crate::types::PrefixIndex::Dag,
    ] {
        let (c, io, done) = page_script(index, true, true);
        let page_spills: Vec<_> = io
            .iter()
            .filter_map(|a| match a {
                IoAction::SpillPage { hash, page } => Some((*hash, *page)),
                _ => None,
            })
            .collect();
        let page_restores: Vec<_> = io
            .iter()
            .filter_map(|a| match a {
                IoAction::RestorePage { hash, page } => Some((*hash, *page)),
                _ => None,
            })
            .collect();
        assert!(
            !page_spills.is_empty(),
            "{index:?}: B and C evicted A's pages and spilled none: {io:?}"
        );
        assert!(
            io.iter()
                .any(|a| matches!(a, IoAction::SpillSnapshot { .. })),
            "{index:?}: the evicted page's checkpoint was dropped, not spilled: {io:?}"
        );
        assert!(
            !page_restores.is_empty(),
            "{index:?}: request 4 brought no page back: {io:?}"
        );
        for (h, _) in &page_restores {
            assert!(
                page_spills.iter().any(|(s, _)| s == h),
                "{index:?}: a restored page that was never spilled"
            );
        }
        // The restore is recorded; the hit is the restored run, resumed from
        // the restored checkpoint (not recomputed from 0).
        let hit = admitted_hit(&c, 4);
        assert_eq!(
            hit,
            page_restores.len() as u32 * 4,
            "{index:?}: request 4's hit is its restored pages"
        );
        let d = decisions(&c);
        assert!(d
            .iter()
            .any(|x| matches!(x, Decision::PageRestored { request: 4, .. })));
        assert!(d
            .iter()
            .any(|x| matches!(x, Decision::SnapshotRestored { request: 4, .. })));
        let st = c.stats();
        assert_eq!(st.spilled_pages, page_spills.len() as u64);
        assert_eq!(st.restored_pages, page_restores.len() as u64);
        // Every IO for a page that is written back comes after the spill
        // that freed whatever was on it before, in one input's order.
        // The scripted engine's tokens depend only on sequence and position:
        // a restored request answers what a recomputed one does.
        let (plain, _, plain_done) = page_script(index, false, false);
        assert_eq!(
            admitted_hit(&plain, 4),
            0,
            "{index:?}: without spill the run is gone"
        );
        assert_eq!(tokens_of(&done), tokens_of(&plain_done), "{index:?}");
    }
}

#[test]
fn an_unconfirmed_page_spill_is_never_a_hit() {
    for index in [
        crate::types::PrefixIndex::Pages,
        crate::types::PrefixIndex::Dag,
    ] {
        let (c, io, _) = page_script(index, true, false);
        assert!(io.iter().any(|a| matches!(a, IoAction::SpillPage { .. })));
        assert!(
            !io.iter().any(|a| matches!(
                a,
                IoAction::RestorePage { .. } | IoAction::RestoreSnapshot { .. }
            )),
            "{index:?}: a page the driver never confirmed was restored: {io:?}"
        );
        assert_eq!(admitted_hit(&c, 4), 0, "{index:?}");
        assert_eq!(c.stats().restored_pages, 0);
    }
}

#[test]
fn a_page_spill_confirmation_the_core_did_not_ask_for_is_refused() {
    let mut c = session(page_cfg(crate::types::PrefixIndex::Pages));
    assert_eq!(
        c.page_spilled([7; 32]).unwrap_err().kind,
        RefusalKind::PageSpillNotPending
    );
    let (mut c2, io, _) = page_script(crate::types::PrefixIndex::Pages, true, true);
    let Some(IoAction::SpillPage { hash, .. }) =
        io.iter().find(|a| matches!(a, IoAction::SpillPage { .. }))
    else {
        unreachable!()
    };
    assert_eq!(
        c2.page_spilled(*hash).unwrap_err().kind,
        RefusalKind::PageSpillNotPending
    );
    // A page spill is not a checkpoint spill, and the other way round.
    assert_eq!(
        c2.spilled([9; 32]).unwrap_err().kind,
        RefusalKind::SpillNotPending
    );
    c2.check_conservation().unwrap();
}

/// A run with page spills replays from its input log to the same decisions.
#[test]
fn a_page_run_replays() {
    let (c, _, _) = page_script(crate::types::PrefixIndex::Dag, true, true);
    let ib = c.input_log().encode();
    let db = c.decision_log().encode();
    let inputs = InputLog::decode_verified(&ib, c.input_head()).unwrap();
    let decs = DecisionLog::decode_verified(&db, c.decision_head()).unwrap();
    crate::replay::verify(&inputs, &decs, Box::new(crate::policy::FcfsLazyLru)).unwrap();
    let r = crate::replay::replay(&inputs, Box::new(crate::policy::FcfsLazyLru)).unwrap();
    assert_eq!(r.decisions.head(), c.decision_head());
    assert_eq!(fingerprint(&r.core), fingerprint(&c.core));
}
