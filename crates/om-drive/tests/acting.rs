//! Packet T-A (ONE_MIND.md §8.4.12): the regulator acting on lossless
//! choices, gate G-REG-5. Each test isolates one edge:
//!
//! 1. Off, Shadow and Acting on the CPU reference executor, over a workload
//!    of the S-2 shape (several requests, arrivals mid-generation): every
//!    reply, every reply's receipt in the run record, and `verify_run` agree;
//!    Acting took the regulator's non-default choice (so it is not Off under
//!    another name).
//! 2. An option outside its lossless set offered in Acting is refused by
//!    name: a draft or a lane at the speculation point, each scheduler point
//!    held to the served executor's sets, and an engine the driver did not
//!    build (whose executor it cannot read).
//! 3. A kernel registry that claims a row-invariant verify pass the
//!    reference executor does not have, so the enumerator offers drafts: on
//!    MLX the offer is refused in Acting by name; on the reference executor
//!    drafts are lossless by its construction (audit 2026-12-21 finding 1),
//!    so Acting is asked, takes the default, and every reply is Off's, as
//!    under Shadow.
//!
//! Provenance: written in this repository (2026-12-16, packet T-A, branch
//! `submit/t-a-acting-lossless`).

mod common;
use common::*;
use om_drive::policy::{acting_gate, classify_forward, ForwardClass};
use om_drive::record::{ForwardLog, ForwardRecordClass, MAX_REQUEST_ID};
use om_drive::run::{run_with_env, verify_run_with, ForwardEnv, FILE_FORWARD};
use om_drive::{verify_run, Driver, Outcome};
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::Operation;
use om_engine_ir::substrate::Backend;
use om_intel::kernels::{needs, Entry, Machine, Registry, VARIANTS};
use om_intel::resolve::Purpose;
use om_intel::speculation::{speculation_options, Candidate, Pass};
use om_regulator::ir::regulator::{
    DecisionPoint, EventBody, LosslessHole, Mode, PlanAction, ScheduleField,
};
use om_sched::record::Decision;
use om_sched::types::FinishReason;
use std::collections::BTreeMap;
use std::fs;

// ------------------------------------------------------------- the workload

/// The S-2 shape on the reference executor: the fourteen requests of
/// [`workload`], three at the start and then one after every second step
/// while others are generating, in a pool small enough to evict and
/// preempt.
fn s2_shape() -> Shape {
    let mut s = Shape::small();
    s.pages = 20;
    s
}

const AT_START: usize = 3;
const STEPS_BETWEEN_ARRIVALS: u64 = 2;

/// A run of the S-2 workload to its end, written to a directory.
struct Served {
    run: Run,
    /// Requests submitted while another had already produced a token and a
    /// sequence was running.
    mid_generation: usize,
}

fn serve(f: &Fixture, mode: Mode, name: &str) -> Served {
    let mut d = open(f, s2_shape(), mode);
    let mut waiting: std::collections::VecDeque<_> = workload().into();
    for _ in 0..AT_START {
        d.submit(waiting.pop_front().unwrap()).unwrap();
    }
    let mut steps = 0u64;
    let mut mid_generation = 0;
    loop {
        if steps > 0 && steps.is_multiple_of(STEPS_BETWEEN_ARRIVALS) {
            if let Some(r) = waiting.pop_front() {
                if d.stats().tokens_out > 0 && !d.core().running_ids().is_empty() {
                    mid_generation += 1;
                }
                d.submit(r).unwrap();
            }
        }
        if d.core().is_idle() {
            if waiting.is_empty() {
                break;
            }
            d.submit(waiting.pop_front().unwrap()).unwrap();
        }
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
        steps += 1;
    }
    let ended = d.take_ended();
    let stats = d.core().stats();
    let drive = d.stats();
    let inputs = d.input_log().unwrap().encode();
    let decisions = d.decision_log().unwrap().encode();
    let regulator_receipts = d.regulator_log().unwrap().unwrap().receipts().len();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    Served {
        run: Run {
            ended,
            steps,
            stats,
            drive,
            inputs,
            decisions,
            regulator_receipts,
            record,
            dir,
        },
        mid_generation,
    }
}

/// Every reply: its tokens and why it ended, by request.
fn replies(run: &Run) -> BTreeMap<u64, (Vec<u32>, FinishReason)> {
    run.ended
        .iter()
        .map(|e| match &e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens.clone(), c.reason)),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect()
}

/// What the run record says of every reply, by request: the prompt length
/// of its first request receipt, the tokens its step receipts emitted in log
/// order, the output tokens its request receipts count, and the stop reason
/// of its last receipt. A preempted request has more than one request
/// receipt (each admission is its own core request, id
/// `(attempt << 48) | request`, its prompt holding the tokens produced so
/// far), so a reply is read across all of them.
type RecordReply = (u32, Vec<u32>, u32, String);

fn record_replies(run: &Run) -> BTreeMap<u64, RecordReply> {
    let mut out: BTreeMap<u64, RecordReply> = BTreeMap::new();
    for e in read_logs(&run.record).core.entries() {
        match e {
            om_core::Entry::Step(st) => {
                let b = st.body();
                let r = out.entry(b.request_id & MAX_REQUEST_ID).or_insert((
                    0,
                    Vec::new(),
                    0,
                    String::new(),
                ));
                for o in &b.outputs {
                    if let om_core::ir::RowOutput::Token(t) = o {
                        r.1.push(*t);
                    }
                }
            }
            om_core::Entry::Request(rq) => {
                let b = rq.body();
                let r = out.entry(b.request_id & MAX_REQUEST_ID).or_insert((
                    0,
                    Vec::new(),
                    0,
                    String::new(),
                ));
                if r.3.is_empty() {
                    r.0 = b.prompt_tokens;
                }
                r.2 += b.output_tokens;
                r.3 = format!("{:?}", b.stop);
            }
        }
    }
    out
}

fn plan_digests(run: &Run) -> Vec<[u8; 32]> {
    read_logs(&run.record)
        .decisions
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::Planned { digest, .. } => Some(digest.0),
            _ => None,
        })
        .collect()
}

/// (point, chosen, default, proposed) of every decision the regulator wrote.
fn regulator_decisions(run: &Run) -> Vec<(DecisionPoint, usize, usize, Option<usize>)> {
    read_logs(&run.record)
        .regulator
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            EventBody::Decide(b) => Some((
                b.decision().point(),
                b.verdict().chosen(),
                b.decision().default_index(),
                b.verdict().proposed(),
            )),
            _ => None,
        })
        .collect()
}

// ------------------------------------------------------------------ edge 1

#[test]
fn replies_run_records_and_verify_run_agree_in_off_shadow_and_acting_on_the_s2_shape() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let tag = if recurrent { "hgdn" } else { "dense" };
        let off = serve(&f, Mode::Off, &format!("ta-off-{tag}"));
        let shadow = serve(&f, Mode::Shadow, &format!("ta-shadow-{tag}"));
        let acting = serve(&f, Mode::Acting, &format!("ta-acting-{tag}"));

        // The workload has the S-2 shape: several requests, most arriving
        // while others generate, in every mode.
        for s in [&off, &shadow, &acting] {
            assert_eq!(s.run.ended.len(), 14, "{tag}");
            assert!(
                s.mid_generation >= 10,
                "{tag}: arrivals mid-generation {}",
                s.mid_generation
            );
        }
        println!(
            "T-A {tag}: steps off/shadow/acting {}/{}/{}, arrivals mid-generation {}, \
             preemptions {}, evicted pages {}, prefix hit tokens {}",
            off.run.steps,
            shadow.run.steps,
            acting.run.steps,
            off.mid_generation,
            off.run.stats.preemptions,
            off.run.stats.evicted_pages,
            off.run.stats.prefix_hit_tokens
        );

        // Replies: byte-identical in all three modes.
        let r_off = replies(&off.run);
        assert_eq!(r_off, replies(&shadow.run), "{tag}: off vs shadow replies");
        assert_eq!(r_off, replies(&acting.run), "{tag}: off vs acting replies");

        // Run records: what each records of every reply is the same in all
        // three, and is the reply.
        let rr_off = record_replies(&off.run);
        assert_eq!(rr_off.len(), 14, "{tag}");
        for (id, (prompt, tokens, counted, stop)) in &rr_off {
            assert_eq!(*tokens, r_off[id].0, "{tag}: request {id}");
            assert_eq!(*counted as usize, tokens.len(), "{tag}: request {id}");
            assert!(*prompt > 0 && stop != "Preempted", "{tag}: request {id}");
        }
        assert_eq!(rr_off, record_replies(&shadow.run), "{tag}: off vs shadow");
        assert_eq!(rr_off, record_replies(&acting.run), "{tag}: off vs acting");
        // Off and Shadow are the same run: the scheduler's logs byte for byte.
        assert_eq!(off.run.decisions, shadow.run.decisions, "{tag}");
        assert_eq!(off.run.steps, shadow.run.steps, "{tag}");

        // Acting is not Off under another name: the regulator's choice was
        // taken, it was not the default somewhere, and the plans changed.
        let acted = regulator_decisions(&acting.run);
        assert!(!acted.is_empty(), "{tag}: acting decided nothing");
        for (point, chosen, _, proposed) in &acted {
            assert_eq!(
                Some(*chosen),
                *proposed,
                "{tag}: {point:?} acting takes its proposal"
            );
        }
        let other: Vec<_> = acted.iter().filter(|(_, c, d, _)| c != d).collect();
        assert!(!other.is_empty(), "{tag}: acting never left the default");
        assert_ne!(plan_digests(&off.run), plan_digests(&acting.run), "{tag}");
        println!(
            "T-A {tag}: acting decisions {}, of them not the default {} at {:?}",
            acted.len(),
            other.len(),
            other
                .iter()
                .map(|(p, ..)| *p)
                .collect::<std::collections::BTreeSet<_>>()
        );

        // verify_run replays every record on a fresh engine and reproduces
        // it, plan for plan and receipt for receipt.
        for (s, mode) in [
            (&off, Mode::Off),
            (&shadow, Mode::Shadow),
            (&acting, Mode::Acting),
        ] {
            let v = verify_run(&s.run.record.dir, s.run.record.digest, &f.spec, None).unwrap();
            assert_eq!(v.manifest.regulator_mode, mode, "{tag}");
            assert_eq!(v.plans_rerun as u64, s.run.steps, "{tag} {mode:?}");
            assert_eq!(v.plans_failed_as_logged, 0, "{tag} {mode:?}");
            assert_eq!(v.regulator_receipts, s.run.regulator_receipts, "{tag}");
        }
    }
}

// ------------------------------------------------------------------ edge 2

fn draft(draft_len: u8, lanes: u8) -> PlanAction {
    PlanAction::Speculate { draft_len, lanes }
}

#[test]
fn a_draft_or_a_lane_offered_in_acting_is_refused_by_name() {
    // Audit 2026-12-21 finding 1: on the reference executor every draft
    // length is lossless by construction, so a draft is a choice there; a
    // lane is refused on both executors.
    for k in 1..=16u8 {
        assert!(matches!(
            classify_forward(
                Mode::Acting,
                Backend::Reference,
                &[draft(0, 0), draft(k, 0)]
            )
            .unwrap(),
            ForwardClass::Ask { count: 2, .. }
        ));
    }
    let err = classify_forward(
        Mode::Acting,
        Backend::Reference,
        &[draft(0, 0), draft(0, 3)],
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("field=width, value=3"), "{err}");
    for backend in [Backend::Mlx] {
        for k in 1..=16u8 {
            let err = classify_forward(Mode::Acting, backend, &[draft(0, 0), draft(k, 0)])
                .unwrap_err()
                .to_string();
            assert!(err.starts_with("drive.forward: acting"), "{err}");
            assert!(err.contains("option=1"), "{err}");
            assert!(err.contains("field=draft, value=1"), "{err}");
            assert!(err.contains(LosslessHole::VerifyEqualsSolo.code()), "{err}");
        }
        let err = classify_forward(Mode::Acting, backend, &[draft(0, 0), draft(0, 3)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("field=width, value=3"), "{err}");
        assert!(
            err.contains(LosslessHole::LaneRowsUndefined.code()),
            "{err}"
        );
        // The same sets in Shadow are recorded, not refused: Shadow runs the
        // default whatever it proposes.
        assert!(matches!(
            classify_forward(Mode::Shadow, backend, &[draft(0, 0), draft(2, 0)]).unwrap(),
            ForwardClass::Ask { count: 2, .. }
        ));
    }
}

/// Two options of each scheduler point, the default first.
fn scheduler_pairs() -> [(DecisionPoint, ScheduleField, [PlanAction; 2]); 3] {
    [
        (
            DecisionPoint::Admission,
            ScheduleField::Admission,
            [
                PlanAction::Admit { requests: 1 },
                PlanAction::Admit { requests: 0 },
            ],
        ),
        (
            DecisionPoint::StepBudget,
            ScheduleField::StepBudget,
            [
                PlanAction::StepBudget { tokens: 8 },
                PlanAction::StepBudget { tokens: 4 },
            ],
        ),
        (
            DecisionPoint::PageResidency,
            ScheduleField::PageResidency,
            [
                PlanAction::Pages { keep: 0, spill: 2 },
                PlanAction::Pages { keep: 1, spill: 1 },
            ],
        ),
    ]
}

#[test]
fn a_scheduler_option_outside_the_served_executors_set_is_refused_in_acting_by_name() {
    for (point, field, pair) in scheduler_pairs() {
        // The served executor's set is the default alone.
        let err = acting_gate(Mode::Acting, Backend::Mlx, point, &pair)
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("drive.acting: "), "{err}");
        assert!(err.contains(&format!("point={point:?}")), "{err}");
        assert!(err.contains("option=1"), "{err}");
        assert!(err.contains(&format!("field={}", field.name())), "{err}");
        assert!(err.contains("executor=mlx"), "{err}");
        assert!(err.contains(field.hole().code()), "{err}");
        // The default alone is no choice and passes.
        acting_gate(Mode::Acting, Backend::Mlx, point, &pair[..1]).unwrap();
        // The reference executor's set is every option.
        acting_gate(Mode::Acting, Backend::Reference, point, &pair).unwrap();
        // Off and Shadow act on nothing and are not gated.
        acting_gate(Mode::Shadow, Backend::Mlx, point, &pair).unwrap();
        acting_gate(Mode::Off, Backend::Mlx, point, &pair).unwrap();
    }
}

#[test]
fn acting_on_an_engine_the_driver_did_not_build_is_refused_at_open() {
    let f = Fixture::new(false);
    let build = |mode| {
        let cfg = drive_config(&f, Shape::small(), mode);
        let s = &cfg.sched;
        let engine = om_engine_sys::engine::Engine::reference(
            &f.spec.model,
            f.spec.kv_dtype,
            f.identity.record().parts().weights.0,
            om_engine_sys::engine::PoolConfig {
                page_tokens: s.page_tokens,
                page_count: s.page_count,
                snapshot_count: s.snapshot_count,
                max_in_flight: 1,
            },
        )
        .unwrap();
        Driver::open_with(cfg, engine, f.identity.clone())
    };
    let err = build(Mode::Acting).err().unwrap().to_string();
    assert!(err.starts_with("drive.open: an acting regulator"), "{err}");
    assert!(err.contains("mode=Acting"), "{err}");
    // Shadow acts on nothing and opens.
    build(Mode::Shadow).unwrap();
}

// ------------------------------------------------------------------ edge 3

/// The plant: the reference executor's own kernel entries, each claimed to
/// run the verify phase too. The reference executor refuses any draft, so
/// the claim is false and every draft it lets the enumerator offer is a
/// lossy option (a plan the default's bytes are not shown for). The served
/// MLX entries are left out: this run is on the reference executor.
fn planted_registry() -> Registry<'static> {
    let entries: Vec<Entry> = VARIANTS
        .iter()
        .filter(|e| e.backend == Backend::Reference)
        .map(|e| Entry {
            phases: &[Phase::PrefillChunk, Phase::Decode, Phase::Verify],
            ..*e
        })
        .collect();
    Registry::new(Box::leak(entries.into_boxed_slice())).unwrap()
}

/// The model's needs reduced to the operations the reference variants
/// cover, so the default step binds and the planted verify variants do.
fn planted_env(f: &Fixture) -> ForwardEnv {
    let covered = [Operation::Position, Operation::AttentionPaged];
    let model_needs: Vec<_> = needs(&f.spec.model.facts())
        .unwrap()
        .into_iter()
        .filter(|n| covered.contains(&n.operation))
        .collect();
    assert_eq!(model_needs.len(), 2, "{model_needs:?}");
    let mut env = ForwardEnv::shipped().unwrap();
    env.registry = planted_registry();
    env.accelerator = Ok(None);
    env.needs = Some(Ok(model_needs));
    env
}

fn env_run(f: &Fixture, mode: Mode, name: &str, env: &ForwardEnv) -> (Dir, om_drive::run::EnvRun) {
    let dir = Dir::new(name);
    let run = run_with_env(
        drive_config(f, Shape::small(), mode),
        &f.spec,
        f.identity.clone(),
        workload().into_iter().take(3).collect(),
        env,
        &dir.file("run"),
    );
    (dir, run.unwrap_or_else(|e| panic!("{mode:?}: {e}")))
}

#[test]
fn a_planted_lossy_option_is_refused_in_acting_before_the_engine_runs_it() {
    let f = Fixture::new(false);
    let env = planted_env(&f);

    // The plant works: the enumerator offers drafts as if they were exact.
    let substrate = env.substrate.as_ref().unwrap();
    let offered = speculation_options(
        &env.registry,
        &Machine {
            substrate,
            accelerator: None,
        },
        env.needs.as_ref().unwrap().as_ref().unwrap(),
        &Pass {
            purpose: Purpose::Verify,
            context_tokens: 10,
            other_rows: 0,
            other_context_tokens: 0,
        },
        &[Candidate {
            draft_len: 2,
            lanes: 0,
        }],
    )
    .unwrap();
    assert_eq!(
        offered.actions(),
        vec![draft(0, 0), draft(2, 0)],
        "the planted draft is offered"
    );

    // Acting on MLX: the same offer is refused by name before the
    // regulator is asked (the served executor's draft set is the default
    // alone, hole U-1/G-INF-3).
    let err = classify_forward(Mode::Acting, Backend::Mlx, &[draft(0, 0), draft(2, 0)])
        .unwrap_err()
        .to_string();
    assert!(
        err.starts_with(
            "drive.forward: acting on a speculation option outside the lossless set is refused"
        ),
        "{err}"
    );
    assert!(err.contains("option=1"), "{err}");
    assert!(err.contains("field=draft, value=1"), "{err}");
    assert!(err.contains(LosslessHole::VerifyEqualsSolo.code()), "{err}");

    // Acting on the reference executor (audit 2026-12-21 finding 1): the
    // planted drafts are lossless there by the executor's construction,
    // whatever the registry claims, so the decision is asked. This driver
    // builds no plan with drafts for a pooled decode, and a draft chosen
    // would be refused by name; under the unit weights a draft costs more
    // than the solo step, so Acting takes the default and every reply is
    // Off's.
    let (_d_act, acting) = env_run(&f, Mode::Acting, "ta-planted-acting", &env);

    // Shadow over the same plant: the set is enumerated and recorded, the
    // default runs, and every reply is Off's.
    let (_d_off, off) = env_run(&f, Mode::Off, "ta-planted-off", &env);
    let (_d_sh, shadow) = env_run(&f, Mode::Shadow, "ta-planted-shadow", &env);
    let forward = ForwardLog::decode_verified(
        &fs::read(shadow.record.dir.join(FILE_FORWARD)).unwrap(),
        shadow.record.manifest.heads.forward,
    )
    .unwrap();
    let enumerated: Vec<_> = forward
        .records()
        .into_iter()
        .filter(|r| r.enumerated)
        .collect();
    assert!(!enumerated.is_empty(), "the plant reached the enumerator");
    for r in &enumerated {
        assert!(r.option_count >= 2, "{r:?}");
        assert!(
            matches!(
                r.class,
                ForwardRecordClass::Ask | ForwardRecordClass::TooManyToAsk
            ),
            "{r:?}"
        );
        assert!(r.taken_answer.is_none_or(|t| t == 0), "{r:?}");
    }
    let tokens = |c: &[om_sched::Completion]| -> BTreeMap<u64, Vec<u32>> {
        c.iter().map(|c| (c.id, c.tokens.clone())).collect()
    };
    assert_eq!(tokens(&off.completions), tokens(&shadow.completions));
    assert_eq!(off.executed_plans, shadow.executed_plans);
    verify_run_with(&shadow.record.dir, shadow.record.digest, &f.spec, &env).unwrap();
    let acted = ForwardLog::decode_verified(
        &fs::read(acting.record.dir.join(FILE_FORWARD)).unwrap(),
        acting.record.manifest.heads.forward,
    )
    .unwrap();
    let offered: Vec<_> = acted
        .records()
        .into_iter()
        .filter(|r| r.enumerated && r.option_count >= 2)
        .collect();
    assert!(!offered.is_empty(), "acting reached the planted offer");
    for r in &offered {
        assert!(
            matches!(
                r.class,
                ForwardRecordClass::Ask | ForwardRecordClass::TooManyToAsk
            ),
            "{r:?}"
        );
        assert!(r.taken_answer.is_none_or(|t| t == 0), "{r:?}");
    }
    assert_eq!(tokens(&off.completions), tokens(&acting.completions));
    verify_run_with(&acting.record.dir, acting.record.digest, &f.spec, &env).unwrap();
}
