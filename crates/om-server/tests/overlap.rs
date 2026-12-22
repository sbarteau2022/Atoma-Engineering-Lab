//! Packet S-7b's own test, on real weights (`mlx` feature; ONE_MIND.md §8.4.7):
//! finding F2 of `evidence/review/k10-k11-arms-R15.txt`.
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders of R-030. With a variable unset its test prints `not run` and
//! checks nothing.
//!
//! With the overlapped step on, the engine has already started a sequence's
//! next step when the host learns that the sequence is over. For each way a
//! request can end while it runs (its length, a stop token, a cancel, a
//! deadline) the same inputs go through a driver with the overlap on and one
//! with it off, and what is left must be the same: the tokens, the decision
//! log, the pool's accounting, and every byte of every page and snapshot. A
//! second request then runs on the pages the first one gave back.
//!
//! A stop string is the fourth cause F2 names. The server has none (`reply.rs`
//! ends a reply by token id only), so there is nothing to test; one built on
//! the driver would end its request by the cancel tested here.
//!
//! Provenance: written in this repository (2026-12-16, packet S-7b).

#[path = "common/device.rs"]
mod device;

use om_drive::{
    regulator_policy, unit_weights, DriveConfig, Driver, EngineSpec, Executor, Outcome,
};
use om_engine_sys::engine::{OverlapStats, PageId, SnapshotId};
use om_ir::regulator::Mode;
use om_sched::types::{FinishReason, Request, RequestSampling, SchedulerConfig};
use om_server::mlx::{attach_checkpoint, plan_sourced, MlxConfig};
use std::path::{Path, PathBuf};

const FIRST: u64 = 1;
const SECOND: u64 = 2;
const NEW_TOKENS: u32 = 12;

/// How the first request is ended, and what it must report.
#[derive(Clone, Copy, Debug)]
enum End {
    Length,
    StopToken(u32),
    /// After this many tokens.
    Cancel(usize),
    Deadline(usize),
}

impl End {
    fn reason(self) -> FinishReason {
        match self {
            End::Length => FinishReason::Length,
            End::StopToken(_) => FinishReason::Stop,
            End::Cancel(_) => FinishReason::Cancelled,
            End::Deadline(_) => FinishReason::Deadline,
        }
    }
}

/// `n` tokens of a committed PR-MLX-3 text.
fn passage(at: usize, n: usize) -> Vec<u32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out/held-c.u32");
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>().0[at..at + n]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn request(id: u64, prompt: Vec<u32>) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens: NEW_TOKENS,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: om_sched::types::Lane::interactive(),
    }
}

/// Everything a request leaves behind.
#[derive(PartialEq)]
struct Left {
    tokens: Vec<u32>,
    reason: FinishReason,
    free_pages: usize,
    held_pages: usize,
    free_snapshots: usize,
    cached_snapshots: usize,
    pages: Vec<Vec<u8>>,
    snapshots: Vec<Vec<u8>>,
    decisions: Vec<u8>,
}

fn left(d: &mut Driver, sched: &SchedulerConfig) -> Left {
    d.check_conservation().unwrap();
    assert!(d.core().is_idle());
    let ended = d.take_ended();
    assert_eq!(ended.len(), 1);
    let Outcome::Completed(c) = &ended[0].outcome else {
        panic!("{:?}", ended[0].outcome);
    };
    let (tokens, reason) = (c.tokens.clone(), c.reason);
    // The driver allocates both pools once, so every slot is of generation 1.
    let pages = (0..sched.page_count)
        .map(|index| {
            let page = PageId {
                index,
                generation: 1,
            };
            d.engine_mut().read_page(page).unwrap()
        })
        .collect();
    let snapshots = (0..sched.snapshot_count)
        .map(|index| {
            let snap = SnapshotId {
                index,
                generation: 1,
            };
            d.engine_mut().read_snapshot(snap).unwrap()
        })
        .collect();
    Left {
        tokens,
        reason,
        free_pages: d.core().free_page_count(),
        held_pages: d.core().held_page_count(),
        free_snapshots: d.core().free_snapshot_count(),
        cached_snapshots: d.core().cached_snapshot_count(),
        pages,
        snapshots,
        decisions: d.decision_log().encode(),
    }
}

/// The first request ended as `end` says, then a second on the same pages.
fn run(
    spec: &EngineSpec,
    identity: &om_core::Identity,
    sched: &SchedulerConfig,
    overlap: bool,
    end: End,
) -> (Left, Left, OverlapStats) {
    let mut spec = spec.clone();
    let Executor::Mlx(source) = &mut spec.executor else {
        panic!("the checkpoint is served by the MLX executor");
    };
    source.overlap = overlap;
    // Packet RES: kept as arrays on one side, in the pool rows on the other.
    source.state_residency = overlap;
    let cfg = DriveConfig {
        sched: sched.clone(),
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    let mut d = Driver::open(cfg, &spec, identity.clone()).unwrap();
    let mut first = request(FIRST, passage(0, 70));
    match end {
        End::StopToken(t) => first.stop_tokens = vec![t],
        End::Deadline(_) => first.deadline = Some(5),
        End::Length | End::Cancel(_) => {}
    }
    d.submit(first).unwrap();
    if let End::Cancel(n) | End::Deadline(n) = end {
        let mut got = 0;
        while got < n {
            d.step().unwrap();
            got += d.take_produced().len();
        }
        // The host ends it between two steps: this is when one is out.
        assert_eq!(d.overlap().unwrap().held, overlap);
        match end {
            End::Cancel(_) => d.cancel(FIRST).unwrap(),
            _ => d.tick(5).unwrap(),
        }
    }
    d.run_until_idle().unwrap();
    let o = d.overlap().unwrap();
    assert!(!o.held, "{end:?}: a step outlived its sequence: {o:?}");
    let one = left(&mut d, sched);
    d.submit(request(SECOND, passage(200, 90))).unwrap();
    d.run_until_idle().unwrap();
    let two = left(&mut d, sched);
    (one, two, d.overlap().unwrap())
}

fn same(on: &Left, off: &Left, what: &str) {
    assert_eq!(on.tokens, off.tokens, "{what}: tokens");
    assert_eq!(on.reason, off.reason, "{what}: reason");
    assert_eq!(
        (
            on.free_pages,
            on.held_pages,
            on.free_snapshots,
            on.cached_snapshots
        ),
        (
            off.free_pages,
            off.held_pages,
            off.free_snapshots,
            off.cached_snapshots
        ),
        "{what}: accounting"
    );
    for (name, a, b) in [
        ("page", &on.pages, &off.pages),
        ("snapshot", &on.snapshots, &off.snapshots),
    ] {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x == y, "{what}: {name} {i} differs");
        }
    }
    assert!(
        on.decisions == off.decisions,
        "{what}: the decision logs differ"
    );
    assert!(on == off, "{what}");
}

fn ends_leave_nothing(variable: &str) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let attached = attach_checkpoint(&dir).unwrap();
    let (spec, identity) = (&attached.spec, &attached.identity);
    let cfg = MlxConfig {
        context_tokens: 256,
        max_running: Some(2),
        ..MlxConfig::default()
    };
    let sched = plan_sourced(
        &spec.model.facts(),
        &attached.facts,
        attached.weights_bytes,
        Some(&device::stated(8 << 30)),
        &cfg,
    )
    .unwrap()
    .sched;
    let (full, _, off) = run(spec, identity, &sched, false, End::Length);
    assert_eq!(off, OverlapStats::default(), "off, nothing is enqueued");
    assert_eq!(full.tokens.len(), NEW_TOKENS as usize);
    // A token whose first appearance is neither the first step nor the last.
    let at = (3..full.tokens.len() - 1)
        .find(|&i| !full.tokens[..i].contains(&full.tokens[i]))
        .expect("the reply has a token it did not have before");
    for end in [
        End::Length,
        End::StopToken(full.tokens[at]),
        End::Cancel(4),
        End::Deadline(4),
    ] {
        let (one, two, _) = run(spec, identity, &sched, false, end);
        let (one_on, two_on, o) = run(spec, identity, &sched, true, end);
        assert_eq!(one.reason, end.reason());
        same(
            &one_on,
            &one,
            &format!("{variable} {end:?}, after it ended"),
        );
        same(
            &two_on,
            &two,
            &format!("{variable} {end:?}, after the next request"),
        );
        assert!(
            o.on && !o.held && o.used > 0 && o.dropped == 2,
            "{end:?}: {o:?}"
        );
        assert_eq!(o.enqueued, o.used + o.dropped);
        println!("{variable} {end:?}: {} tokens, {o:?}", one.tokens.len());
    }
}

#[test]
fn at_8bit_a_sequence_that_ends_leaves_what_it_leaves_without_the_overlap() {
    ends_leave_nothing("OM_MLX_MODEL_8BIT");
}

#[test]
fn at_4bit_a_sequence_that_ends_leaves_what_it_leaves_without_the_overlap() {
    ends_leave_nothing("OM_MLX_MODEL_4BIT");
}

#[test]
fn the_overlap_and_the_content_check_refuse_each_other_and_a_late_change() {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_4BIT").map(PathBuf::from) else {
        println!("not run (OM_MLX_MODEL_4BIT unset)");
        return;
    };
    let attached = attach_checkpoint(&dir).unwrap();
    let cfg = MlxConfig {
        context_tokens: 128,
        max_running: Some(2),
        ..MlxConfig::default()
    };
    let spec = &attached.spec;
    let sched = plan_sourced(
        &spec.model.facts(),
        &attached.facts,
        attached.weights_bytes,
        Some(&device::stated(8 << 30)),
        &cfg,
    )
    .unwrap()
    .sched;
    let cfg = DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched,
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    let mut d = Driver::open(cfg, spec, attached.identity.clone()).unwrap();
    let e = d.engine_mut();
    e.set_overlap(true).unwrap();
    let said = e.set_content_check(true).unwrap_err().to_string();
    assert!(said.contains("overlap is on"), "{said}");
    e.set_overlap(false).unwrap();
    e.set_content_check(true).unwrap();
    let said = e.set_overlap(true).unwrap_err().to_string();
    assert!(said.contains("checking is on"), "{said}");
    e.set_content_check(false).unwrap();
    d.submit(request(FIRST, passage(0, 5))).unwrap();
    d.run_until_idle().unwrap();
    let said = d.engine_mut().set_overlap(true).unwrap_err().to_string();
    assert!(said.contains("fixed once a plan"), "{said}");
}
