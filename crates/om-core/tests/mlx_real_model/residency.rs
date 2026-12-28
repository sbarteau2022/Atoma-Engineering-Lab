//! Packet RES, ONE_MIND.md 8.4.25: gates H-RES-1 to H-RES-5 on the real
//! checkpoints. Three sequences start and end at different steps, so passes of
//! one, two and three sequences run, and passes that lose or gain a sequence.
//!
//! On the CPU build a pass of several sequences uses the gather read and MLX's
//! own matmul. The Metal kernels are therefore not what these check there; on
//! Metal the same tests run them.
//!
//! Provenance: written in this repository (2026-12-22, packet RES).

use super::{mlx_engine, real, served_read, settings, Real};
use om_engine_sys::engine::{
    Engine, OverlapStats, PageId, PoolConfig, Sample, SeqPlan, SnapshotId, StateCounts, StateLease,
    StepPlan,
};
use om_ir::digest::Digest32;
use std::path::PathBuf;

const PAGE: usize = 16;
const POOL: PoolConfig = PoolConfig {
    page_tokens: PAGE as u32,
    page_count: 12,
    snapshot_count: 7,
    max_in_flight: 1,
};

/// (prompt tokens, round it starts in, tokens it decodes). All three cross a
/// page edge while decoding, the third joins two running ones, the second ends
/// before the third and the first is left alone at the end.
const STREAMS: [(usize, usize, usize); 3] = [(14, 0, 11), (13, 0, 8), (13, 3, 5)];
/// (stream, round) it sits out without ending: the plan names fewer sequences
/// than the pass held ahead was built for.
const SITS_OUT: (usize, usize) = (2, 5);
/// The round whose plan names its sequences in the other order. The pass held
/// ahead is still theirs and is claimed; their states no longer lie in the
/// plan's order, so the next pass copies them side by side.
const TURNED: usize = 7;
/// The round whose steps also return logits. They are not computed ahead, so
/// what was enqueued for them is discarded.
const LOGITS: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Arm {
    residency: bool,
    overlap: bool,
    /// Decoding sequences in one plan, else a plan each.
    together: bool,
}

/// What a step left: its token, its recurrent state, its pages' bytes and, in
/// round [`LOGITS`], the bits of its logits.
struct Left {
    stream: usize,
    token: u32,
    state: Digest32,
    pages: Vec<Vec<u8>>,
    logits: Vec<u32>,
}

struct Stream {
    prompt: Vec<u32>,
    pages: Vec<PageId>,
    snaps: Vec<SnapshotId>,
    at: usize,
    steps: usize,
    last: u32,
    left: usize,
}

#[derive(Default)]
struct Run {
    /// By stream, then step.
    left: Vec<Vec<Left>>,
    counts: StateCounts,
    rows: (u64, u64),
    joined: u64,
    ahead: OverlapStats,
    /// Every lease given and the digest it must still have.
    leases: Vec<(StateLease, Digest32)>,
}

fn open(real: &Real, arm: Arm) -> Engine {
    let mut engine = mlx_engine(
        &real.identity,
        real.checkpoint(),
        &settings(served_read()),
        POOL,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    engine.set_overlap(arm.overlap).unwrap();
    engine.set_state_residency(arm.residency).unwrap();
    engine
}

/// The held-out text's tokens, a different stretch for each stream.
pub(super) fn prompt(stream: usize, len: usize) -> Vec<u32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/m1/mlx3/held-out/held-c.u32");
    std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .skip(stream * 200)
        .take(len)
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

impl Stream {
    fn plan(&self, id: usize, logits: bool) -> SeqPlan {
        let tokens = match self.prompt.get(self.at..) {
            Some(rest) if !rest.is_empty() => rest[..rest.len().min(PAGE)].to_vec(),
            _ => vec![self.last],
        };
        SeqPlan {
            seq_id: id as u64 + 1,
            context_len: self.at as u32,
            pages: self.pages[..(self.at + tokens.len()).div_ceil(PAGE)].to_vec(),
            tokens,
            snapshot_in: (self.steps > 0).then(|| self.snaps[(self.steps + 1) % 2]),
            snapshot_out: Some(self.snaps[self.steps % 2]),
            sample: Sample::Greedy,
            emit_logits: logits,
        }
    }
}

struct Drive<'a> {
    real: &'a Real,
    arm: Arm,
    engine: Engine,
    streams: Vec<Option<Stream>>,
    ended: Vec<Stream>,
    /// The streams the last round decoded.
    decoded: Vec<usize>,
    plan_id: u64,
    out: Run,
}

impl Drive<'_> {
    /// Runs `ids` in one plan and reads what each step left. H-RES-2 is
    /// checked here: a lease's digest is that of the copied bytes.
    fn step(&mut self, ids: &[usize], logits: bool) {
        let (engine, arm) = (&mut self.engine, self.arm);
        let plan_of = |&i: &usize| self.streams[i].as_ref().unwrap().plan(i, logits);
        let seqs: Vec<SeqPlan> = ids.iter().map(plan_of).collect();
        self.plan_id += 1;
        let plan = StepPlan {
            plan_id: self.plan_id,
            seqs,
        };
        let got = engine.run(&plan).unwrap_or_else(|e| panic!("{arm:?}: {e}"));
        let row = got.logits.len() / ids.len();
        for (k, (&i, seq)) in ids.iter().zip(&plan.seqs).enumerate() {
            let snap = seq.snapshot_out.unwrap();
            let lease = engine.lease_snapshot(snap).unwrap();
            assert_eq!(lease.is_some(), arm.residency, "{arm:?}");
            let copied = engine.read_snapshot(snap).unwrap();
            let state = self
                .real
                .identity
                .tag_state_parts(Default::default(), &[&copied]);
            if let Some(mut lease) = lease {
                assert_eq!(digest(self.real, &mut lease), state, "{arm:?}, stream {i}");
                self.out.leases.push((lease, state));
            }
            let s = self.streams[i].as_mut().unwrap();
            s.last = got.seqs[k].tokens[0];
            s.at += seq.tokens.len();
            s.steps += 1;
            let page = |p: &PageId| engine.read_page(*p).unwrap();
            self.out.left[i].push(Left {
                stream: i,
                token: s.last,
                state,
                pages: seq.pages.iter().map(page).collect(),
                logits: got.logits[k * row..(k + 1) * row]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            });
        }
    }

    /// One round: the sequences that start in it are prefilled, then every
    /// running one decodes a token. False when none is left.
    fn round(&mut self, round: usize) -> bool {
        for (i, &(len, start, new)) in STREAMS.iter().enumerate() {
            if start == round {
                let pages = (len + new).div_ceil(PAGE) as u32;
                self.streams[i] = Some(Stream {
                    prompt: prompt(i, len),
                    pages: self.engine.alloc_pages(pages).unwrap(),
                    snaps: self.engine.alloc_snapshots(2).unwrap(),
                    at: 0,
                    steps: 0,
                    last: 0,
                    left: new,
                });
                while self.streams[i].as_ref().unwrap().at < len {
                    self.step(&[i], false);
                }
            }
        }
        let mut running: Vec<usize> = (0..STREAMS.len())
            .filter(|&i| self.streams[i].is_some() && (i, round) != SITS_OUT)
            .collect();
        if running.is_empty() {
            return false;
        }
        if round == TURNED {
            running.reverse();
        }
        let before = self.engine.state_counts().unwrap();
        if self.arm.together {
            self.step(&running, round == LOGITS);
        } else {
            for i in &running {
                self.step(&[*i], round == LOGITS);
            }
        }
        let after = self.engine.state_counts().unwrap();
        let n = if self.arm.residency {
            running.len() as u64
        } else {
            0
        };
        assert_eq!(after.kept - before.kept, n);
        assert_eq!(after.leased - before.leased, n);
        if self.arm.together {
            // H-RES-3: steady decode copies no state. A stream this plan
            // leaves out, ended or not, has its last two written.
            let out = self.decoded.iter().filter(|i| !running.contains(i));
            let left_out = if self.arm.residency { out.count() } else { 0 };
            assert_eq!(
                after.settled - before.settled,
                2 * left_out as u64,
                "{:?}, round {round}",
                self.arm
            );
        }
        self.decoded.clone_from(&running);
        for i in running {
            let s = self.streams[i].as_mut().unwrap();
            s.left -= 1;
            if s.left == 0 {
                // Its slots stay allocated, as in the driver, which owns them
                // all from the start: a change of the pools would discard what
                // is enqueued ahead for the sequences that go on.
                self.engine.end_sequence(i as u64 + 1).unwrap();
                self.ended.extend(self.streams[i].take());
            }
        }
        true
    }
}

fn digest(real: &Real, lease: &mut StateLease) -> Digest32 {
    real.identity
        .tag_state_parts(om_core::StateScheme::default(), &lease.parts().unwrap())
}

fn run(real: &Real, arm: Arm) -> Run {
    let clock = std::time::Instant::now();
    let mut drive = Drive {
        real,
        arm,
        engine: open(real, arm),
        streams: STREAMS.iter().map(|_| None).collect(),
        ended: Vec::new(),
        decoded: Vec::new(),
        plan_id: 0,
        out: Run::default(),
    };
    drive.out.left = STREAMS.iter().map(|_| Vec::new()).collect();
    let mut round = 0;
    while drive.round(round) {
        round += 1;
    }
    let Drive {
        mut engine,
        mut out,
        ended,
        ..
    } = drive;
    for s in ended {
        engine.free_pages(&s.pages).unwrap();
        engine.free_snapshots(&s.snaps).unwrap();
    }
    out.counts = engine.state_counts().unwrap();
    out.rows = engine.rows_in_one_pass().unwrap();
    out.joined = engine.passes_joined().unwrap();
    out.ahead = engine.overlap_stats().unwrap();
    println!(
        "{arm:?}: rows={:?} joined={} {:?} {:?} in {:?}",
        out.rows,
        out.joined,
        out.counts,
        out.ahead,
        clock.elapsed()
    );
    // H-RES-5: with no slot in use nothing is held, and every lease still has
    // its bytes although its slot was used again, freed, and the engine ended.
    assert_eq!(out.counts.held, 0);
    drop(engine);
    for (lease, was) in &mut out.leases {
        assert_eq!(digest(real, lease), *was, "{arm:?}: a lease changed");
    }
    out.leases.clear();
    out
}

fn same(a: &Run, b: &Run, what: &str) {
    for (a, b) in a.left.iter().zip(&b.left) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (k, (a, b)) in a.iter().zip(b).enumerate() {
            let at = format!("{what}: stream {}, step {k}", a.stream);
            assert_eq!(a.token, b.token, "{at}: token");
            assert_eq!(a.state, b.state, "{at}: state");
            assert!(a.pages == b.pages, "{at}: pages");
            assert!(a.logits == b.logits, "{at}: logits");
        }
    }
}

fn the_arms_agree(variable: &str) {
    let Some(real) = real(variable) else { return };
    let arm = |residency, overlap, together| Arm {
        residency,
        overlap,
        together,
    };
    // As before packet RES, a sequence a plan: what the others must equal.
    let base = run(&real, arm(false, false, false));
    assert_eq!((base.rows, base.joined), ((0, 0), 0));
    assert_eq!(
        base.counts,
        StateCounts::default(),
        "nothing is held when off"
    );
    let logits = |r: &Run| r.left[0].iter().filter(|l| !l.logits.is_empty()).count();
    assert_eq!(logits(&base), 1);
    // The comparison can fail: two streams' states differ.
    assert_ne!(base.left[0][1].state, base.left[1][1].state);

    for (residency, overlap, together) in [
        (true, false, false),
        (false, false, true),
        (true, false, true),
        (false, true, true),
        (true, true, true),
    ] {
        let arm = arm(residency, overlap, together);
        let got = run(&real, arm);
        same(&base, &got, &format!("{arm:?}"));
        // The arm ran what it names: 11 rounds, 24 decode steps, two of them
        // of a sequence alone.
        assert_eq!(got.rows, if together { (9, 22) } else { (0, 0) });
        // H-GDB-2: states are copied side by side only in a pass whose
        // sequences are not those of the pass before in the same order
        // (rounds 0, 3, 5, 6 and 8, and the turned round: its own pass, or
        // with overlap the one built after it), and, when no state is kept,
        // in every pass not built ahead.
        let joined = match (together, residency, overlap) {
            (false, ..) => 0,
            (true, true, _) => 6,
            (true, false, true) => 8,
            (true, false, false) => 9,
        };
        assert_eq!(got.joined, joined);
        let ahead = got.ahead;
        // A pass is claimed only by a plan of the sequences it was built for:
        // rounds 4 and 7 claim three steps and round 10 one. Dropped: rounds
        // 1 (logits), 3 (a prefill), 5 and 6 (one sits out, then is back) and
        // each stream's end.
        let want = if overlap { (22, 7, 15) } else { (0, 0, 0) };
        assert_eq!((ahead.enqueued, ahead.used, ahead.dropped), want);
    }
}

#[test]
fn the_8bit_checkpoint_gives_the_same_bits_wherever_its_states_are_kept() {
    the_arms_agree("OM_MLX_MODEL_8BIT");
}

#[test]
fn the_4bit_checkpoint_gives_the_same_bits_wherever_its_states_are_kept() {
    the_arms_agree("OM_MLX_MODEL_4BIT");
}

/// Every way a held state leaves its slot, or does not, on one-token steps.
#[test]
fn a_held_state_is_the_snapshots_contents_until_they_are_replaced() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let served = Arm {
        residency: true,
        overlap: false,
        together: false,
    };
    let mut engine = open(&real, served);
    let snaps = engine.alloc_snapshots(3).unwrap();
    let pages = engine.alloc_pages(3).unwrap();
    let one = |k: usize| StepPlan {
        plan_id: k as u64 + 1,
        seqs: vec![SeqPlan {
            seq_id: k as u64 + 1,
            context_len: 0,
            tokens: vec![[248_045, 846, 198][k]],
            pages: vec![pages[k]],
            snapshot_in: None,
            snapshot_out: Some(snaps[k]),
            sample: Sample::Greedy,
            emit_logits: false,
        }],
    };
    engine.run(&one(0)).unwrap();
    let first = engine.read_snapshot(snaps[0]).unwrap();
    let mut lease = engine.lease_snapshot(snaps[0]).unwrap().expect("held");
    // The next plan does not name the first snapshot: its row is written, and
    // the contents are the same.
    engine.run(&one(1)).unwrap();
    let counts = engine.state_counts().unwrap();
    assert_eq!((counts.held, counts.kept, counts.settled), (1, 2, 1));
    assert!(engine.lease_snapshot(snaps[0]).unwrap().is_none());
    assert!(engine.read_snapshot(snaps[0]).unwrap() == first);
    // A host write replaces what is held without writing it anywhere.
    let second = engine.read_snapshot(snaps[1]).unwrap();
    assert!(first != second);
    engine.write_snapshot(snaps[1], &first).unwrap();
    assert!(engine.lease_snapshot(snaps[1]).unwrap().is_none());
    assert!(engine.read_snapshot(snaps[1]).unwrap() == first);
    assert_eq!(engine.state_counts().unwrap().settled, 1);
    // A step writes over a slot a lease was taken from.
    engine.write_snapshot(snaps[0], &second).unwrap();
    assert!(lease.parts().unwrap().concat() == first);
    // Fixed once a step was submitted.
    let e = engine.set_state_residency(false).unwrap_err().to_string();
    assert!(e.contains("state residency is fixed"), "{e}");

    // With content checking on, the row is what is checked, so it is written.
    let mut checked = open(&real, served);
    checked.set_content_check(true).unwrap();
    let snaps = checked.alloc_snapshots(1).unwrap();
    let pages = checked.alloc_pages(1).unwrap();
    let mut plan = one(0);
    plan.seqs[0].pages = pages;
    plan.seqs[0].snapshot_out = Some(snaps[0]);
    checked.run(&plan).unwrap();
    assert!(checked.lease_snapshot(snaps[0]).unwrap().is_none());
    assert!(checked.read_snapshot(snaps[0]).unwrap() == first);
}
