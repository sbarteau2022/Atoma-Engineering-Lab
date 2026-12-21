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
