//! Packet B1-LANE (ONE_MIND.md §8.4.15): the draft lane on the reference CPU
//! engine, through the scheduler, the regulator and the driver.
//!
//! - A run with the lane gives every request the tokens of the run without
//!   it, byte for byte, on the dense model and on the model with a
//!   gated-delta layer, with drafts both accepted and rejected (the counts
//!   are asserted, so a lane that never drafts or never misses fails here).
//!   The recorder re-reads every reused page digest in these runs
//!   (`set_page_digest_check`), the only check of the drafts term of the
//!   binding's write range.
//! - The engine's verify is exact: one verify pass with drafts equals the
//!   solo steps it stands for, in tokens, in the page bytes it keeps, in the
//!   recurrent state it hands on, and rejected rows are restored bit for bit.
//! - The survival and cost tables rebuilt from the run's written logs equal
//!   the live ones, and `verify_run` replays a drafted run.
//! - The band the forward enumerator names for a decode row that shares its
//!   pass with a longer context is the longer context's band; for a verify
//!   step, the band of its pass of `1 + D` rows (review B1-LANE F5).
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). No
//! source file is carried.

mod common;

use common::*;
use om_drive::lane::prefix_digest;
use om_drive::{DraftLane, DraftLength, Driver, EngineSpec, LaneTables};
use om_engine_ir::model::Dtype;
use om_engine_sys::engine::{Engine, PageId, PoolConfig, Sample, SeqPlan, SnapshotId, StepPlan};
use om_regulator::ir::proposal::ProposalVerdict;
use om_regulator::ir::regulator::{EventBody, Mode};
use om_sched::types::Request;
use std::collections::BTreeMap;

fn lane_spec(f: &Fixture, length: DraftLength) -> EngineSpec {
    EngineSpec {
        draft: Some(DraftLane {
            length,
            source: om_drive::DraftSource::Session,
            efe_beta: None,
        }),
        ..f.spec.clone()
    }
}

/// The fixtures' configuration with room in the regulator for two keys per
/// running sequence (the pooled key and the lane's).
fn lane_config(f: &Fixture, s: Shape, mode: Mode) -> om_drive::DriveConfig {
    let mut c = drive_config(f, s, mode);
    c.regulator =
        om_drive::lane_regulator_policy(mode, 2 * s.max_running, om_drive::unit_weights().unwrap())
            .unwrap();
    c
}

/// A prompt that repeats a block, so the lane has something to match.
fn looping(seed: u32, block: u32, times: u32) -> Vec<u32> {
    let b = prompt(seed, block);
    (0..times).flat_map(|_| b.clone()).collect()
}

fn reqs() -> Vec<Request> {
    vec![
        request(1, looping(3, 5, 4), 24),
        request(2, looping(8, 7, 3), 30),
        request(3, prompt(5, 9), 20),
        request(4, looping(11, 3, 6), 28),
        seeded(5, looping(2, 4, 4), 12, 77),
    ]
}

fn one_at_a_time() -> Shape {
    Shape {
        max_seqs_per_step: 1,
        max_running: 1,
        ..Shape::small()
    }
}

fn drive(
    f: &Fixture,
    s: Shape,
    spec: &EngineSpec,
    reqs: &[Request],
) -> (Driver, BTreeMap<u64, Vec<u32>>) {
    let mut d = Driver::open(lane_config(f, s, Mode::Shadow), spec, f.identity.clone()).unwrap();
    // The digest check reads pages live, so it checks nothing while the
    // engine captures steps (two in flight). The lane never plans a step
    // ahead and is served one (packet F3-CAPTURE); under ASYNC-1's depth 2
    // its runs captured, and mutant R6 of the B1-LANE review survived.
    if spec.draft.is_some() {
        assert!(!d.step_capture(), "the digest check reads live pages");
    }
    d.set_page_digest_check(true);
    for r in reqs {
        d.submit(r.clone()).unwrap();
    }
    run_checked(&mut d).unwrap();
    let ended = d.take_ended();
    (d, tokens_of(&ended))
}

fn totals(t: &LaneTables) -> (u64, u64, u64) {
    t.cost.values().fold((0, 0, 0), |a, r| {
        (a.0 + r.passes, a.1 + r.drafted, a.2 + r.accepted)
    })
}

fn lane_tokens_equal(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let mut drafted_all = 0;
    let mut accepted_all = 0;
    for shape in [one_at_a_time(), Shape::small()] {
        let (_, plain) = drive(&f, shape, &f.spec, &reqs());
        for length in [
            DraftLength::Fixed(1),
            DraftLength::Fixed(4),
            DraftLength::MatchLength,
        ] {
            let (d, got) = drive(&f, shape, &lane_spec(&f, length), &reqs());
            assert_eq!(
                got, plain,
                "recurrent={recurrent}, {length:?}, width={}",
                shape.max_seqs_per_step
            );
            let t = d.lane_tables().unwrap();
            let (passes, drafted, accepted) = totals(&t);
            assert!(passes > 0, "{length:?}: the lane never drafted");
            if length == DraftLength::Fixed(1) {
                assert_eq!(drafted, passes, "one draft a pass");
            }
            // Every proposal the lane made was admitted (nothing in a live
            // run is stale), and each was verified once.
            let reg = d.regulator_log().unwrap().unwrap();
            let verdicts: Vec<ProposalVerdict> = reg
                .receipts()
                .iter()
                .filter_map(|r| match &r.body().event {
                    EventBody::Propose(b) => Some(b.verdict),
                    _ => None,
                })
                .collect();
            assert_eq!(verdicts.len() as u64, passes);
            assert!(verdicts.iter().all(|v| *v == ProposalVerdict::Admitted));
            drafted_all += drafted;
            accepted_all += accepted;
        }
    }
    assert!(accepted_all > 0, "no draft was ever accepted");
    assert!(accepted_all < drafted_all, "no draft was ever rejected");
}

#[test]
fn a_dense_run_with_the_lane_gives_the_tokens_of_the_run_without() {
    lane_tokens_equal(false);
}

#[test]
fn a_gated_delta_run_with_the_lane_gives_the_tokens_of_the_run_without() {
    lane_tokens_equal(true);
}

/// The R15 review's construction (B1): whatever the first token y0 is,
/// "... 200 201 y0" occurred before and was followed by "203 204", and 204
/// is the request's stop token. The lane must not draft it.
#[test]
fn a_stop_token_the_lane_would_copy_is_cut_from_the_draft_and_the_run_completes() {
    let f = Fixture::new(false);
    let mut p = prompt(7, 6);
    for y in 0..260 {
        p.extend([200, 201, y, 203, 204]);
    }
    p.extend([200, 201]);
    let req = Request {
        stop_tokens: vec![204],
        ..request(1, p, 8)
    };
    let shape = Shape {
        pages: 400,
        token_budget: 64,
        prefill_chunk: 64,
        ..one_at_a_time()
    };
    let (_, plain) = drive(&f, shape, &f.spec, std::slice::from_ref(&req));
    let (d, got) = drive(
        &f,
        shape,
        &lane_spec(&f, DraftLength::MatchLength),
        std::slice::from_ref(&req),
    );
    assert_eq!(got, plain);
    // The lane drafted (the stop token cut "203 204" to "203"), and no
    // step failed: the core refuses a draft holding a stop token as a
    // policy fault and latches it, which `drive` would have unwrapped.
    let (passes, _, _) = totals(&d.lane_tables().unwrap());
    assert!(passes > 0, "the lane never drafted");
    assert!(d.last_failure().is_none());
}

/// Accepted and rejected draft rows land on pages that an earlier request
/// wrote and the recorder digested (a small pool, no prefix cache, one
/// sequence at a time), with the digest check on: a write-stamp range of the
/// binding without the drafts (R15 mutant R6) leaves a stale digest that the
/// check refuses by name.
#[test]
fn draft_rows_on_recycled_pages_keep_every_reused_digest_true() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let shape = Shape {
            pages: 16,
            prefix_cache: false,
            ..one_at_a_time()
        };
        let (_, plain) = drive(&f, shape, &f.spec, &reqs());
        for length in [DraftLength::MatchLength, DraftLength::Fixed(4)] {
            let (d, got) = drive(&f, shape, &lane_spec(&f, length), &reqs());
            assert_eq!(got, plain, "recurrent={recurrent}, {length:?}");
            let (passes, drafted, accepted) = totals(&d.lane_tables().unwrap());
            assert!(passes > 0 && accepted < drafted, "{length:?}");
            let (hashed, reused) = d.page_digest_counts();
            assert!(hashed > 0 && reused > 0, "{length:?}: {hashed} {reused}");
        }
    }
}

#[test]
fn the_tables_rebuilt_from_the_written_logs_equal_the_live_ones_and_the_run_replays() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let spec = lane_spec(&f, DraftLength::MatchLength);
        let (d, _) = drive(&f, Shape::small(), &spec, &reqs());
        let live = d.lane_tables().unwrap();
        assert!(totals(&live).0 > 0);
        let from_driver =
            LaneTables::rebuild(&d.regulator_log().unwrap().unwrap(), d.input_log().unwrap())
                .unwrap();
        assert_eq!(from_driver, live);
        let dir = Dir::new(if recurrent { "lane-hgdn" } else { "lane-dense" });
        let rec = d.finish(&dir.file("run")).unwrap();
        let logs = read_logs(&rec);
        assert_eq!(
            LaneTables::rebuild(&logs.regulator, &logs.inputs).unwrap(),
            live
        );
        om_drive::verify_run(&rec.dir, rec.digest, &spec, None).unwrap();
        // The readout: the governor series and the ledger feed are read from
        // the written log alone, and the same log gives the same feed.
        let (log, manifest) = om_drive::ledger::read_regulator_log(&rec.dir).unwrap();
        assert_eq!(manifest, rec.digest);
        let series = om_drive::ledger::holding_series(&log).unwrap();
        assert!(series.iter().any(|r| r.drafted > 0), "{series:?}");
        let params = om_drive::ledger::LedgerParams {
            rho: 0.1,
            drive: 0.02,
            threshold: 5.0,
            octave: 0.7,
            amplitude: 1.0,
        };
        let fed = om_drive::ledger::feed_log(&log, params).unwrap();
        assert!(!fed.is_empty());
        assert_eq!(
            fed.iter().map(|s| s.receipts.len()).sum::<usize>(),
            series.len(),
            "every observation steps its stream's ledger once"
        );
        let again = om_drive::ledger::feed_log(&log, params).unwrap();
        assert_eq!(
            om_drive::ledger::feed_digest(&again),
            om_drive::ledger::feed_digest(&fed)
        );
        let e =
            om_drive::ledger::feed_log(&log, om_drive::ledger::LedgerParams { rho: 1.5, ..params })
                .unwrap_err()
                .to_string();
        assert!(
            e.starts_with("drive.ledger: the ledger refused its parameters"),
            "{e}"
        );
        // Replayed without the lane, or with another length, the scheduler's
        // policy is another one: refused, naming both digests.
        let logged = rec.manifest.sched_policy.to_string();
        for (other, named) in [
            (f.spec.clone(), "replay_draft=none"),
            (
                lane_spec(&f, DraftLength::Fixed(4)),
                "replay_draft=Fixed(4)",
            ),
        ] {
            let e = om_drive::verify_run(&rec.dir, rec.digest, &other, None)
                .unwrap_err()
                .to_string();
            assert!(
                e.starts_with("drive.verify: the replay's scheduler policy is not the one the run was made under")
                    && e.contains(&format!("logged={logged}, replay="))
                    && !e.contains(&format!("replay={logged}"))
                    && e.contains(named),
                "{e}"
            );
        }
    }
}

#[test]
fn a_lane_the_configuration_cannot_hold_is_refused_by_name() {
    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::MatchLength);
    // The regulator sized for one key per sequence.
    let e = Driver::open(
        drive_config(&f, Shape::small(), Mode::Shadow),
        &spec,
        f.identity.clone(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(e.starts_with("drive.lane:"), "{e}");
    assert!(e.contains("max_entries=3, max_running=3, need=6"), "{e}");
    // Room for both keys, but a base draft cap of 1: every throttled lane
    // draft would be cut to one token, so the lane is refused by name.
    let mut small_base = drive_config(&f, Shape::small(), Mode::Shadow);
    small_base.regulator =
        om_drive::regulator_policy(Mode::Shadow, 6, om_drive::unit_weights().unwrap()).unwrap();
    let e = Driver::open(small_base, &spec, f.identity.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.starts_with("drive.lane:") && e.contains("l_base=1, max_drafts=16"),
        "{e}"
    );
    // At and either side of the threshold (night review 2026-12-21): a base
    // one under the lane's longest draft is refused by name, the base of
    // exactly MAX_DRAFTS opens.
    let policy_with_base = |l_base: u8| {
        use om_ir::q32::Q32_31;
        use om_regulator::ir::regulator::{
            Bases, Calibration, Policy, PolicyVersion, ThrottleRule,
        };
        Policy::new(
            PolicyVersion(1),
            Bases::new(l_base, 1).unwrap(),
            Mode::Shadow,
            ThrottleRule::Proportional,
            6,
            Calibration::Uncalibrated {
                value: Q32_31::HALF,
            },
            Calibration::Uncalibrated {
                value: om_drive::unit_weights().unwrap(),
            },
        )
        .unwrap()
    };
    let max = om_regulator::ir::regulator::MAX_DRAFTS;
    let mut under = drive_config(&f, Shape::small(), Mode::Shadow);
    under.regulator = policy_with_base(max - 1);
    let e = Driver::open(under, &spec, f.identity.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.starts_with("drive.lane:")
            && e.contains(&format!("l_base={}, max_drafts={max}", max - 1)),
        "{e}"
    );
    let mut at = drive_config(&f, Shape::small(), Mode::Shadow);
    at.regulator = policy_with_base(max);
    assert!(
        Driver::open(at, &spec, f.identity.clone()).is_ok(),
        "a base of exactly MAX_DRAFTS must open the lane"
    );
    for n in [0u8, 17] {
        let e = Driver::open(
            lane_config(&f, Shape::small(), Mode::Shadow),
            &lane_spec(&f, DraftLength::Fixed(n)),
            f.identity.clone(),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains(&format!("draft_len={n}")), "{e}");
    }
}

// ------------------------------------------------- exact verify, U-1, oracle

struct Bench {
    engine: Engine,
    pages: Vec<PageId>,
    snaps: Vec<SnapshotId>,
}

const PT: u32 = 4;

fn bench(f: &Fixture) -> Bench {
    let mut engine = Engine::reference(
        &f.spec.model,
        Dtype::F32,
        f.identity.record().parts().weights.0,
        PoolConfig {
            page_tokens: PT,
            page_count: 8,
            snapshot_count: if f.recurrent { 4 } else { 0 },
            max_in_flight: 1,
        },
    )
    .unwrap();
    let pages = engine.alloc_pages(8).unwrap();
    let snaps = if f.recurrent {
        engine.alloc_snapshots(4).unwrap()
    } else {
        Vec::new()
    };
    Bench {
        engine,
        pages,
        snaps,
    }
}

impl Bench {
    /// One step of `tokens` after `context`; the snapshots alternate.
    fn step(
        &mut self,
        context: u32,
        tokens: Vec<u32>,
        drafts: &[u32],
        n: usize,
    ) -> (Vec<u32>, u32) {
        let rows = context + tokens.len() as u32 + drafts.len() as u32;
        let snap = |i: usize| self.snaps.get(i % 2).copied();
        let plan = StepPlan {
            plan_id: n as u64 + 1,
            seqs: vec![SeqPlan {
                seq_id: 1,
                context_len: context,
                tokens,
                pages: self.pages[..rows.div_ceil(PT) as usize].to_vec(),
                snapshot_in: if n == 0 { None } else { snap(n + 1) },
                snapshot_out: snap(n),
                sample: Sample::Greedy,
                emit_logits: false,
            }],
        };
        let r = self.engine.run_drafted(&plan, drafts).unwrap();
        (r.seqs[0].tokens.clone(), r.seqs[0].accepted_drafts)
    }

    fn bytes(&mut self) -> Held {
        let pages = self
            .pages
            .clone()
            .into_iter()
            .map(|p| self.engine.read_page(p).unwrap())
            .collect();
        let s0 = self
            .snaps
            .first()
            .map(|&s| self.engine.read_snapshot(s).unwrap());
        let s1 = self
            .snaps
            .get(1)
            .map(|&s| self.engine.read_snapshot(s).unwrap());
        (pages, s0, s1)
    }
}

/// Every page's bytes, then the two recurrent snapshots' (when the model has
/// recurrent layers).
type Held = (Vec<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>);

fn exact_verify(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let prompt = prompt(4, 6);
    // Solo: the prompt, then six decode steps.
    let mut solo = bench(&f);
    let (t, _) = solo.step(0, prompt.clone(), &[], 0);
    let mut ys = vec![t[0]];
    let mut after = Vec::new();
    for n in 1..=6usize {
        let ctx = (prompt.len() + n - 1) as u32;
        let (t, _) = solo.step(ctx, vec![*ys.last().unwrap()], &[], n);
        ys.push(t[0]);
        after.push(solo.bytes());
    }
    // ys[0] is the prompt's token, ys[k] the k-th decode step's.
    for accept in 0..=5usize {
        let mut drafted = bench(&f);
        drafted.step(0, prompt.clone(), &[], 0);
        let before = drafted.bytes();
        // Five drafts: the solo run's next tokens, the one after `accept`
        // changed so that it is rejected.
        let mut drafts: Vec<u32> = ys[1..6].to_vec();
        if accept < drafts.len() {
            drafts[accept] = (drafts[accept] + 1) % 260;
        }
        let (tokens, a) = drafted.step(prompt.len() as u32, vec![ys[0]], &drafts, 1);
        assert_eq!(a as usize, accept, "recurrent={recurrent}");
        assert_eq!(
            tokens,
            ys[1..=accept + 1],
            "recurrent={recurrent}, accept={accept}"
        );
        // The verify pass kept the rows of 1 + accept solo steps, bit for
        // bit, and restored the rejected rows to what they held before it:
        // the solo run never wrote them, so every page equals the solo run's
        // after step 1 + accept.
        let (pages, s0, s1) = drafted.bytes();
        let (want_pages, want_s0, want_s1) = &after[accept];
        for (i, (got, want)) in pages.iter().zip(want_pages).enumerate() {
            assert_eq!(
                got, want,
                "recurrent={recurrent}, page {i}, accept={accept}"
            );
        }
        if recurrent {
            // The pass read snapshot 0 (the prompt's state) and wrote
            // snapshot 1: the state after the last kept row, which the solo
            // run's step 1 + accept wrote to snapshot (1 + accept) % 2.
            assert_eq!(s0, before.1, "the input state is untouched");
            let solo_state = if (accept + 1) % 2 == 0 {
                want_s0
            } else {
                want_s1
            };
            assert_eq!(&s1, solo_state, "recurrent state, accept={accept}");
        }
    }
}

#[test]
fn a_dense_verify_pass_equals_its_solo_steps_bit_for_bit() {
    exact_verify(false);
}

#[test]
fn a_gated_delta_verify_pass_equals_its_solo_steps_bit_for_bit() {
    exact_verify(true);
}

#[test]
fn the_prefix_digest_is_the_page_chain_hash() {
    // A whole page's digest is the scheduler's own block hash.
    let t = [1u32, 2, 3, 4];
    assert_eq!(
        prefix_digest(&t, 4, b"").0,
        om_sched::pages::BlockManager::chain_hash(None, &t, b"")
    );
}

// ------------------------------------------- the band of a shared decode pass

/// The forward enumerator's band for a decode row is read from its pass
/// (`pipeline.rs` `pass_of`): the rows of every sequence in the plan and the
/// longest context any of them reaches. A drafted plan holds one sequence
/// (the core asks for drafts only then), so in a lane run a decode row
/// shares its pass with longer contexts exactly in the plans that carry no
/// drafts. On the shipped registry the default band has no kernel
/// (H-KERNEL-01), and the refusal names the band: here it must be the band
/// of the longest context in the pass, not of the row's own.
///
/// A drafted step's record names the band of its verify pass of `1 + D`
/// rows at the context after all of them, the band the recorder names for
/// the step (review B1-LANE F5), and never the band of a one-row decode.
#[test]
fn a_decode_row_sharing_a_pass_with_a_longer_context_is_banded_by_it() {
    use om_drive::record::{ForwardLog, ForwardRecordClass};
    use om_drive::run::{run_with_env, ForwardEnv, FILE_FORWARD};
    use om_engine_ir::ids::Phase;
    use om_engine_ir::kernel::Band;
    use std::num::NonZeroU32;

    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::MatchLength);
    let mut env = ForwardEnv::shipped().unwrap();
    // No device, as opposed to "not looked": enumeration reaches the bands.
    env.accelerator = Ok(None);
    let dir = Dir::new("lane-band");
    let run = run_with_env(
        lane_config(&f, Shape::small(), Mode::Shadow),
        &spec,
        f.identity.clone(),
        vec![
            request(1, looping(3, 3, 2), 14),
            request(2, prompt(9, 60), 2),
        ],
        &env,
        &dir.file("run"),
    )
    .unwrap();
    let plans: BTreeMap<u64, om_sched::record::StepPlanParts> = run
        .executed_plans
        .iter()
        .map(|b| {
            let p = om_sched::abi::StepPlan::decode(b).unwrap();
            (p.plan_id, p)
        })
        .collect();
    let bytes = std::fs::read(run.record.dir.join(FILE_FORWARD)).unwrap();
    let log = ForwardLog::decode_verified(&bytes, run.record.manifest.heads.forward).unwrap();
    let mut shared = 0;
    let mut drafted = 0;
    for r in log.records() {
        if r.class == ForwardRecordClass::Prefill {
            continue;
        }
        assert_eq!(r.class, ForwardRecordClass::Refused, "{r:?}");
        let p = &plans[&r.plan_id];
        let own = p.seqs.iter().find(|s| s.seq_id == r.seq_id).unwrap();
        let others: Vec<_> = p.seqs.iter().filter(|s| s.seq_id != r.seq_id).collect();
        let rows: u32 = 1 + others.iter().map(|s| s.query_len).sum::<u32>();
        let other_context = others
            .iter()
            .map(|s| s.context_len + s.query_len)
            .max()
            .unwrap_or(0);
        let mine = own.context_len + 1;
        let band = Band::of_rows(
            Phase::Decode,
            NonZeroU32::new(rows).unwrap(),
            mine.max(other_context),
        );
        let alone = Band::of_rows(Phase::Decode, NonZeroU32::new(rows).unwrap(), mine);
        let cause = r.cause.as_deref().unwrap();
        if !p.draft_tokens.is_empty() {
            drafted += 1;
            assert!(others.is_empty(), "a drafted plan holds one sequence");
            let d = p.draft_tokens.len() as u32;
            assert_eq!(own.draft_count, d);
            let verify = Band::of(Phase::Verify, 1 + d, own.context_len + 1 + d).unwrap();
            assert!(
                cause.contains(&verify.to_string()),
                "{verify} not in {cause}"
            );
            assert!(!cause.contains(&band.to_string()), "{cause}");
            continue;
        }
        assert!(cause.contains(&band.to_string()), "{band} not in {cause}");
        if band != alone {
            shared += 1;
            assert!(!cause.contains(&alone.to_string()), "{cause}");
        }
    }
    assert!(
        shared > 0,
        "no decode row shared a pass with a longer context"
    );
    assert!(drafted > 0, "the lane drafted nothing in this run");
}

/// A verify step whose band binds is recorded as the one action its plan
/// carries, `Speculate { draft_len: D }`, and the regulator is not asked:
/// the lane chose the drafts before the step was planned (review B1-LANE
/// F5). The registry here is the reference executor's own entries, each
/// stated for the verify phase too, and the needs are the two operations
/// they cover, so that the verify band binds; it is a probe of the record,
/// not a claim about any kernel.
#[test]
fn a_verify_step_whose_band_binds_is_recorded_as_the_one_action_its_plan_carries() {
    use om_drive::policy::option_set_digest;
    use om_drive::record::{ForwardLog, ForwardRecordClass};
    use om_drive::run::{run_with_env, verify_run_with, ForwardEnv, FILE_FORWARD};
    use om_engine_ir::ids::Phase;
    use om_engine_ir::kernel::Operation;
    use om_engine_ir::substrate::Backend;
    use om_intel::kernels::{needs, Entry, Registry, VARIANTS};
    use om_regulator::ir::regulator::PlanAction;

    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::Fixed(2));
    let entries: Vec<Entry> = VARIANTS
        .iter()
        .filter(|e| e.backend == Backend::Reference)
        .map(|e| Entry {
            phases: &[Phase::PrefillChunk, Phase::Decode, Phase::Verify],
            ..*e
        })
        .collect();
    let covered = [Operation::Position, Operation::AttentionPaged];
    let mut env = ForwardEnv::shipped().unwrap();
    env.registry = Registry::new(Box::leak(entries.into_boxed_slice())).unwrap();
    env.accelerator = Ok(None);
    env.needs = Some(Ok(needs(&f.spec.model.facts())
        .unwrap()
        .into_iter()
        .filter(|n| covered.contains(&n.operation))
        .collect()));
    let dir = Dir::new("lane-verify-record");
    let run = run_with_env(
        lane_config(&f, one_at_a_time(), Mode::Shadow),
        &spec,
        f.identity.clone(),
        reqs(),
        &env,
        &dir.file("run"),
    )
    .unwrap();
    let plans: BTreeMap<u64, om_sched::record::StepPlanParts> = run
        .executed_plans
        .iter()
        .map(|b| {
            let p = om_sched::abi::StepPlan::decode(b).unwrap();
            (p.plan_id, p)
        })
        .collect();
    let bytes = std::fs::read(run.record.dir.join(FILE_FORWARD)).unwrap();
    let log = ForwardLog::decode_verified(&bytes, run.record.manifest.heads.forward).unwrap();
    let mut drafted = 0;
    for r in log.records() {
        let p = &plans[&r.plan_id];
        if p.draft_tokens.is_empty() {
            continue;
        }
        drafted += 1;
        let draft_len = p.draft_tokens.len() as u8;
        let one = [PlanAction::Speculate {
            draft_len,
            lanes: 0,
        }];
        assert_eq!(r.class, ForwardRecordClass::NoChoice, "{r:?}");
        assert!(r.enumerated, "{r:?}");
        assert_eq!(r.option_count, 1, "{r:?}");
        assert_eq!(r.option_digest, option_set_digest(&one), "{r:?}");
        assert_eq!((r.regulator_answer, r.taken_answer), (None, None), "{r:?}");
        assert_eq!((r.hole, r.cause.as_deref()), (None, None), "{r:?}");
    }
    assert!(drafted > 0, "the lane drafted nothing in this run");
    verify_run_with(&run.record.dir, run.record.digest, &spec, &env).unwrap();
}

/// Packet INT-7. What a drafted run's steps cost is read from its written
/// logs by kind and rows, equals what the core held, and files the verify
/// passes apart from decode and prompt steps; one call reads a cost, and a
/// kind and row count that no step was measured at is refused by name.
#[test]
fn a_drafted_runs_costs_by_kind_are_read_from_its_logs_and_equal_the_cores() {
    use om_drive::run::{row_cost, row_costs};
    use om_sched::policy::RowKind;
    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::MatchLength);
    let (d, _) = drive(&f, one_at_a_time(), &spec, &reqs());
    let held = d.core().row_costs();
    let dir = Dir::new("lane-row-costs");
    let rec = d.finish(&dir.file("run")).unwrap();
    let read = row_costs(&rec.dir, &rec.manifest).unwrap();
    assert_eq!(read, held);
    for kind in [RowKind::Decode, RowKind::Prompt, RowKind::Verify] {
        assert!(read.iter().any(|c| c.kind == kind), "{kind:?}: {read:?}");
    }
    let verify = read.iter().find(|c| c.kind == RowKind::Verify).unwrap();
    assert!(verify.rows >= 2, "a verify pass holds a draft: {verify:?}");
    assert_eq!(
        row_cost(&read, RowKind::Verify, verify.rows).unwrap(),
        (verify.mean_ns_per_row, verify.count)
    );
    let e = row_cost(&read, RowKind::Verify, 99)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("drive.row_cost") && e.contains("kind=Verify, rows=99") && e.contains("Verify:"),
        "{e}"
    );
    // The width's costs are the decode steps and no others.
    let widths = om_drive::run::width_costs(&rec.dir, &rec.manifest).unwrap();
    let decode: Vec<(u32, u64)> = read
        .iter()
        .filter(|c| c.kind == RowKind::Decode)
        .map(|c| (c.rows, c.count))
        .collect();
    assert_eq!(
        widths.iter().map(|c| (c.rows, c.count)).collect::<Vec<_>>(),
        decode
    );
}
