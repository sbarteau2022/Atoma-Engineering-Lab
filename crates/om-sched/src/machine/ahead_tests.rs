//! Packet ASYNC-1 (ONE_MIND.md §3.4.1.1): the step planned ahead.
//!
//! Provenance: written in this repository (2026-12-18). The engine below is
//! the scripted engine of [`super::support`] plus the relay rule of
//! `native/rt` (`resolve_relays`):
//! a relay's token is the token the step run just before produced for the
//! sequence. It is input data for a pure state machine, not evidence about
//! any engine.

use super::support::*;
use super::*;
use crate::abi::{RT_INTERNAL, RT_SEQ_RELAY};
use crate::replay::{replay, verify};
use sha2::{Digest, Sha256};

/// A plan as the engine runs it: relays resolved from `last` (the outputs of
/// the step run before), flags left out. Equal for a depth-1 plan and the
/// depth-2 plan that becomes it.
fn resolved_digest(plan: &StepPlan, last: &BTreeMap<u64, u32>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(plan.plan_id().to_le_bytes());
    for (i, s) in plan.seqs().iter().enumerate() {
        h.update(s.seq_id.to_le_bytes());
        h.update(s.context_len.to_le_bytes());
        h.update(s.query_len.to_le_bytes());
        h.update(s.sample.kind.to_le_bytes());
        h.update(s.sample.seed.to_le_bytes());
        h.update(s.sample.temperature.to_le_bytes());
        h.update(s.sample.top_p.to_le_bytes());
        h.update(s.sample.top_k.to_le_bytes());
        let lo = plan.cu_seqlens()[i] as usize;
        let hi = plan.cu_seqlens()[i + 1] as usize;
        for (k, t) in plan.tokens()[lo..hi].iter().enumerate() {
            let t = if plan.is_relay(i) {
                assert_eq!(k, 0);
                *last.get(&s.seq_id).expect("relay with no output before it")
            } else {
                *t
            };
            h.update(t.to_le_bytes());
        }
        let b = s.block_offset as usize;
        for p in &plan.block_table()[b..b + s.block_count as usize] {
            h.update(p.index.to_le_bytes());
            h.update(p.generation.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// What a run produced: the resolved plan digests in run order, and the
/// completions sorted by request.
struct Ran {
    plans: Vec<[u8; 32]>,
    done: Vec<Completion>,
    stats: SchedStats,
    session: Session,
}

/// Drives `s` to the end at depth 1 or 2 with the scripted engine; `fail`
/// says which (plan id, seq id) rows the engine fails.
fn drive(mut s: Session, depth: usize, fail: &[(u64, u64)]) -> Ran {
    let mut plans = Vec::new();
    let mut done = Vec::new();
    let mut queue: VecDeque<StepPlan> = VecDeque::new();
    // seq -> (token, ok) of the step run last (the engine's relay source).
    let mut last: BTreeMap<u64, (u32, bool)> = BTreeMap::new();
    for _ in 0..10_000 {
        if queue.is_empty() {
            match s.next_step().unwrap() {
                Some(p) => queue.push_back(p),
                None => {
                    done.extend(s.take_stray_completions());
                    assert!(s.is_idle(), "stalled with work pending");
                    done.sort_by_key(|c| c.id);
                    let stats = s.stats();
                    return Ran {
                        plans,
                        done,
                        stats,
                        session: s,
                    };
                }
            }
        }
        if depth == 2 && queue.len() == 1 {
            if let Some(p) = s.next_step_ahead().unwrap() {
                assert!(p.seqs().iter().all(|q| q.flags == RT_SEQ_RELAY));
                queue.push_back(p);
            }
        }
        let p = queue.pop_front().unwrap();
        let ok_tokens: BTreeMap<u64, u32> = last
            .iter()
            .filter(|(_, v)| v.1)
            .map(|(k, v)| (*k, v.0))
            .collect();
        let relays_ok = (0..p.seqs().len())
            .filter(|&i| p.is_relay(i))
            .all(|i| ok_tokens.contains_key(&p.seqs()[i].seq_id));
        if relays_ok {
            plans.push(resolved_digest(&p, &ok_tokens));
        }
        let answers: Vec<(u64, i32, Vec<u32>)> = scripted_answers(&p)
            .into_iter()
            .enumerate()
            .map(|(i, (id, st, toks))| {
                let relay_failed = p.is_relay(i) && !ok_tokens.contains_key(&id);
                if relay_failed || fail.contains(&(p.plan_id(), id)) {
                    (id, RT_INTERNAL, vec![])
                } else {
                    (id, st, toks)
                }
            })
            .collect();
        last = answers
            .iter()
            .map(|(id, st, toks)| (*id, (toks.last().copied().unwrap_or(0), *st == RT_OK)))
            .collect();
        done.extend(s.complete_step(result_of(&p, &answers)).unwrap());
        done.extend(s.take_stray_completions());
        s.check_conservation().unwrap();
    }
    panic!("did not finish");
}

fn seeded(id: u64, prompt: Vec<u32>, max_new: u32) -> Request {
    Request {
        sampling: RequestSampling::Seeded {
            seed: 0x5EED,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
        },
        ..req(id, prompt, max_new)
    }
}

fn workload(stop: impl Fn(u64, usize) -> Vec<u32>) -> Vec<Request> {
    let mut out = Vec::new();
    for id in 1..=4u64 {
        let prompt: Vec<u32> = (0..(3 + id as u32 * 2))
            .map(|k| 10 + k + id as u32)
            .collect();
        let len = prompt.len();
        let mut r = if id % 2 == 0 {
            seeded(id, prompt, 9 + id as u32)
        } else {
            req(id, prompt, 9 + id as u32)
        };
        r.stop_tokens = stop(id, len);
        out.push(r);
    }
    out
}

fn open_with(reqs: &[Request]) -> Session {
    let mut s = session(cfg(false, true));
    for r in reqs {
        s.submit(r.clone()).unwrap();
    }
    s
}

// With no stop token, no failure and no cancel, the step planned ahead is the
// plan depth 1 builds after the result: the runs give the same plans (relays
// resolved) and the same completions.
#[test]
fn ahead_plans_equal_depth_one_plans() {
    let reqs = workload(|_, _| vec![]);
    let one = drive(open_with(&reqs), 1, &[]);
    let two = drive(open_with(&reqs), 2, &[]);
    assert_eq!(one.done, two.done);
    assert_eq!(one.plans, two.plans);
    assert_eq!(one.stats.ahead_steps, 0);
    assert!(
        two.stats.ahead_steps * 2 > two.stats.steps,
        "most steps were planned ahead: {:?}",
        two.stats
    );
    assert_eq!(two.stats.late_finishes, 0);
}

// A stop token ends a request in the step in flight while it is already in
// the step planned ahead: it finishes one step late with the same tokens and
// reason, and that step's token for it is dropped. The other requests are
// untouched.
#[test]
fn a_stop_is_seen_one_step_late_with_the_same_completion() {
    // Stop each odd request at its 4th generated token: the token the
    // scripted engine gives at position prompt_len - 1 + 3.
    let stop = |id: u64, len: usize| {
        if id % 2 == 1 {
            vec![scripted_token(id, (len - 1 + 3) as u64)]
        } else {
            vec![]
        }
    };
    let reqs = workload(stop);
    let one = drive(open_with(&reqs), 1, &[]);
    let two = drive(open_with(&reqs), 2, &[]);
    assert_eq!(one.done, two.done);
    for c in &two.done {
        if c.id % 2 == 1 {
            assert_eq!(c.reason, FinishReason::Stop);
            assert_eq!(c.tokens.len(), 4);
        }
    }
    assert!(two.stats.late_finishes >= 1, "{:?}", two.stats);
    // The late finish is the only difference: the ahead step carried one more
    // sequence than the depth-1 step.
    assert_ne!(one.plans, two.plans);
}

// An engine failure of a request in the step in flight while it is in the
// step ahead: the engine fails its relay too, and it finishes with the first
// failure's status, as at depth 1.
#[test]
fn an_engine_failure_is_seen_one_step_late_with_the_same_reason() {
    let reqs = workload(|_, _| vec![]);
    // Fail request 3 in the third plan of the run.
    let one = drive(open_with(&reqs), 1, &[(3, 3)]);
    let two = drive(open_with(&reqs), 2, &[(3, 3)]);
    let r3 = |r: &Ran| r.done.iter().find(|c| c.id == 3).cloned().unwrap();
    assert_eq!(r3(&one), r3(&two));
    assert_eq!(r3(&two).reason, FinishReason::Engine(RT_INTERNAL));
    assert_eq!(
        two.stats.late_finishes, 1,
        "the failure was in a step ahead"
    );
    for id in [1, 2, 4] {
        let a = one.done.iter().find(|c| c.id == id).unwrap();
        let b = two.done.iter().find(|c| c.id == id).unwrap();
        assert_eq!(a, b, "request {id}");
    }
}

// A cancel of a request in both steps in flight finishes it once, after the
// last of them, and keeps the pool whole.
#[test]
fn a_cancel_with_two_steps_in_flight_finishes_after_the_second() {
    let mut s = open_with(&workload(|_, _| vec![]));
    // Prefill everything, then decode once so every request samples.
    while s.core().running_ids().len() < 4 || s.core().running.iter().any(|q| q.pending() != 1) {
        step(&mut s);
    }
    let n = s.next_step().unwrap().unwrap();
    let a = s.next_step_ahead().unwrap().expect("a step ahead");
    assert_eq!(s.core().in_flight_count(), 2);
    assert!(s.cancel(2).unwrap().is_empty());
    let done = s
        .complete_step(result_of(&n, &scripted_answers(&n)))
        .unwrap();
    assert!(
        done.iter().all(|c| c.id != 2),
        "finished before its last step"
    );
    assert!(s.core().running_ids().contains(&2));
    let done = s
        .complete_step(result_of(&a, &scripted_answers(&a)))
        .unwrap();
    let c = done
        .iter()
        .find(|c| c.id == 2)
        .expect("finished after the second");
    assert_eq!(c.reason, FinishReason::Cancelled);
    s.check_conservation().unwrap();
    assert_eq!(s.stats().cancelled, 1);
}

/// Four requests running, each having sampled once, and step N planned: the
/// state in which the step ahead is planned unless one condition breaks.
fn decoding_with_one_in_flight(reqs: &[Request]) -> (Session, StepPlan) {
    let mut s = open_with(reqs);
    while s.core().running_ids().len() < 4 || s.core().running.iter().any(|q| q.pending() != 1) {
        step(&mut s);
    }
    let n = s.next_step().unwrap().unwrap();
    (s, n)
}

// Review finding 2 (`evidence/review/async-depth2-R15.txt`): a whole-step
// failure of N with N+1 in flight dooms every sequence of N and finishes
// none before N+1 returns, so N+1's pages stay held while it runs.
#[test]
fn a_whole_step_failure_with_a_step_ahead_finishes_after_it() {
    let (mut s, n) = decoding_with_one_in_flight(&workload(|_, _| vec![]));
    let a = s.next_step_ahead().unwrap().expect("a step ahead");
    assert!(s.fail_step(n.plan_id(), RT_INTERNAL).unwrap().is_empty());
    for id in a.seq_ids() {
        assert!(s.core().is_doomed(id), "request {id}");
        assert!(
            s.core().running_ids().contains(&id),
            "request {id} still runs"
        );
    }
    s.check_conservation().unwrap();
    assert_eq!(s.stats().late_finishes, 4);
    // The engine fails every relay of N+1: their source step failed.
    let failed: Vec<(u64, i32, Vec<u32>)> = a
        .seq_ids()
        .into_iter()
        .map(|id| (id, RT_INTERNAL, vec![]))
        .collect();
    let done = s.complete_step(result_of(&a, &failed)).unwrap();
    assert_eq!(done.len(), 4);
    for c in &done {
        assert_eq!(
            c.reason,
            FinishReason::StepFailed(RT_INTERNAL),
            "request {}",
            c.id
        );
    }
    s.check_conservation().unwrap();
    assert!(s.core().is_idle());
}

// Review finding 6: each condition that makes the step ahead unsafe, alone.
// The control state plans ahead; changing one thing in it declines.
#[test]
fn each_unsafe_condition_alone_declines_the_step_ahead() {
    let ahead = |s: &mut Session| match s.apply(InputEvent::RequestStepAhead) {
        Output::NoPlan { reason, .. } => Some(reason),
        Output::Plan { .. } => None,
        o => panic!("{o:?}"),
    };
    let reqs = workload(|_, _| vec![]);
    // Control.
    let (mut s, _) = decoding_with_one_in_flight(&reqs);
    assert_eq!(ahead(&mut s), None);
    // A request waits for admission.
    let (mut s, _) = decoding_with_one_in_flight(&reqs);
    s.submit(req(9, vec![1, 2, 3], 4)).unwrap();
    assert_eq!(ahead(&mut s), Some(NoPlanReason::AheadUnsafe));
    // A request in the step in flight is already finishing (cancelled).
    let (mut s, _) = decoding_with_one_in_flight(&reqs);
    assert!(s.cancel(2).unwrap().is_empty());
    assert_eq!(ahead(&mut s), Some(NoPlanReason::AheadUnsafe));
    // The pool cannot hold the step ahead without evicting: two requests
    // whose next tokens cross into a new page each (prompts of 3 with 4-token
    // pages: step N writes position 3, the step ahead needs page 2), with
    // two pages free (control) or one.
    let two = |pages: u32| {
        let mut c = cfg(false, false);
        c.page_count = pages;
        let mut s = session(c);
        s.submit(req(1, vec![1, 2, 3], 8)).unwrap();
        s.submit(req(2, vec![4, 5, 6], 8)).unwrap();
        while s.core().running_ids().len() < 2 || s.core().running.iter().any(|q| q.pending() != 1)
        {
            step(&mut s);
        }
        s.next_step().unwrap().unwrap();
        s
    };
    assert_eq!(ahead(&mut two(4)), None, "control: two pages free");
    assert_eq!(ahead(&mut two(3)), Some(NoPlanReason::AheadUnsafe));
    // One token of budget left after step N: the step ahead would pass it.
    let budget = |max_new: u32| {
        let mut s = session(cfg(false, false));
        s.submit(req(1, vec![1, 2, 3], max_new)).unwrap();
        step(&mut s);
        s.next_step().unwrap().unwrap();
        s
    };
    assert_eq!(ahead(&mut budget(3)), None, "control: two tokens left");
    assert_eq!(ahead(&mut budget(2)), Some(NoPlanReason::AheadUnsafe));
}

// The step ahead is refused, as NoPlan, wherever the result could change it.
#[test]
fn ahead_is_planned_only_where_the_result_cannot_change_it() {
    let reason = |s: &mut Session| match s.apply(InputEvent::RequestStepAhead) {
        Output::NoPlan { reason, .. } => Some(reason),
        Output::Plan { .. } => None,
        o => panic!("{o:?}"),
    };
    // Nothing in flight.
    let mut s = open_with(&workload(|_, _| vec![]));
    assert_eq!(reason(&mut s), Some(NoPlanReason::NothingInFlight));
    // A prefill continues (the first step is a chunk of a prompt).
    let mut big = req(1, (0..20).collect(), 4);
    big.stop_tokens.clear();
    let mut s = open_with(&[big]);
    s.next_step().unwrap().unwrap();
    assert_eq!(reason(&mut s), Some(NoPlanReason::AheadUnsafe));
    // A request waits for admission (max_running 4, five submitted).
    let mut five = workload(|_, _| vec![]);
    five.push(req(5, vec![1, 2, 3], 4));
    let mut s = open_with(&five);
    s.next_step().unwrap().unwrap();
    assert_eq!(reason(&mut s), Some(NoPlanReason::AheadUnsafe));
    // A request ends by length in the step in flight.
    let mut s = open_with(&[req(1, vec![1, 2, 3], 1)]);
    s.next_step().unwrap().unwrap();
    assert_eq!(reason(&mut s), Some(NoPlanReason::AheadUnsafe));
    // Recurrent state.
    let mut s = session(cfg(true, true));
    s.submit(req(1, vec![1, 2, 3], 8)).unwrap();
    s.next_step().unwrap().unwrap();
    assert_eq!(reason(&mut s), Some(NoPlanReason::AheadUnsafe));
    // Two in flight.
    let mut s = open_with(&[req(1, vec![1, 2, 3], 8)]);
    s.next_step().unwrap().unwrap();
    assert_eq!(reason(&mut s), None);
    assert_eq!(reason(&mut s), Some(NoPlanReason::InFlight));
    // And RequestStep with any in flight, as before.
    assert!(s.next_step().unwrap().is_none());
}

// Results come back in plan order: the step ahead's result before the step
// in flight's is refused and changes nothing.
#[test]
fn results_are_taken_in_plan_order() {
    let mut s = open_with(&[req(1, vec![1, 2, 3], 8)]);
    let n = s.next_step().unwrap().unwrap();
    let a = s.next_step_ahead().unwrap().unwrap();
    let before = fingerprint(s.core());
    let e = s
        .complete_step(result_of(&a, &scripted_answers(&a)))
        .unwrap_err();
    assert_eq!(e.kind, RefusalKind::PlanIdMismatch);
    assert_eq!(fingerprint(s.core()), before);
    s.complete_step(result_of(&n, &scripted_answers(&n)))
        .unwrap();
    s.complete_step(result_of(&a, &scripted_answers(&a)))
        .unwrap();
}

// A log with steps planned ahead replays to the same decisions, byte for
// byte, and an input log that names `RequestStepAhead` round-trips.
#[test]
fn a_depth_two_log_replays_byte_for_byte() {
    let stop = |id: u64, len: usize| {
        if id == 1 {
            vec![scripted_token(id, (len - 1 + 2) as u64)]
        } else {
            vec![]
        }
    };
    let ran = drive(open_with(&workload(stop)), 2, &[(5, 4)]);
    assert!(ran.stats.ahead_steps > 0);
    let r = replay(
        ran.session.input_log(),
        Box::new(crate::policy::FcfsLazyLru),
    )
    .unwrap();
    assert_eq!(r.decisions.encode(), ran.session.decision_log().encode());
    verify(
        ran.session.input_log(),
        ran.session.decision_log(),
        Box::new(crate::policy::FcfsLazyLru),
    )
    .unwrap();
    let bytes = ran.session.input_log().encode();
    let back =
        crate::log::InputLog::decode_verified(&bytes, ran.session.core().input_head()).unwrap();
    assert_eq!(back.encode(), bytes);
}

// The relay marking refuses every shape the engine's validator refuses.
#[test]
fn with_relay_refuses_what_the_engine_refuses() {
    let mut s = open_with(&[req(1, vec![1, 2, 3, 4, 5], 8)]);
    let prefill = s.next_step().unwrap().unwrap();
    // query_len 5, context 0.
    assert!(prefill.clone().with_relay(&[1]).is_err());
    assert!(prefill.clone().with_relay(&[9]).is_err());
    s.complete_step(result_of(&prefill, &scripted_answers(&prefill)))
        .unwrap();
    // A decode that carries a real token, not the placeholder.
    let decode = s.next_step().unwrap().unwrap();
    assert!(decode.clone().with_relay(&[1]).is_err());
    let a = decode.clone();
    assert!(!a.is_relay(0));
}

/// FCFS with lazy LRU that states a draft rule and drafts nothing: a policy
/// that drafts, by [`crate::policy::Policy::draft_rules`], with no draft in
/// any plan.
struct StatesDrafts;

impl crate::policy::Policy for StatesDrafts {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLazyLru.id()
    }
    fn rules(&self) -> &'static str {
        crate::policy::FcfsLazyLru.rules()
    }
    fn admission(&self, v: &AdmissionView) -> Admission {
        crate::policy::FcfsLazyLru.admission(v)
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        crate::policy::FcfsLazyLru.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        crate::policy::FcfsLazyLru.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLazyLru.preempt(v)
    }
    fn draft_rules(&self) -> Option<String> {
        Some("states a rule, drafts nothing".to_string())
    }
    fn draft(&self, _v: &DraftView<'_>) -> Vec<u32> {
        Vec::new()
    }
}

// Packet F3-CAPTURE. Each run-long reason alone: `never_ahead` names it, the
// core opened under it names the same, and in the state where the control
// plans ahead the core declines. The driver reads `never_ahead` to keep a
// run at one step in flight (om-drive `served_depth`).
#[test]
fn each_run_long_reason_alone_is_named_and_declines_the_step_ahead() {
    let control = cfg(false, true);
    let mut dag = control.clone();
    dag.prefix_index = PrefixIndex::Dag;
    let cases: [(SchedulerConfig, bool, Option<NoAhead>); 4] = [
        (control.clone(), false, None),
        (cfg(true, true), false, Some(NoAhead::RecurrentLayers)),
        (dag, false, Some(NoAhead::TypedIndex)),
        (control, true, Some(NoAhead::DraftLane)),
    ];
    let reqs = workload(|_, _| vec![]);
    for (c, drafts, want) in cases {
        assert_eq!(never_ahead(&c, drafts), want);
        let mut s = if drafts {
            session_with(c, Box::new(StatesDrafts))
        } else {
            session(c)
        };
        assert_eq!(s.core().never_ahead(), want);
        for r in &reqs {
            s.submit(r.clone()).unwrap();
        }
        while s.core().running_ids().len() < 4 || s.core().running.iter().any(|q| q.pending() != 1)
        {
            step(&mut s);
        }
        s.next_step().unwrap().unwrap();
        let got = match s.apply(InputEvent::RequestStepAhead) {
            Output::NoPlan { reason, .. } => Some(reason),
            Output::Plan { .. } => None,
            o => panic!("{o:?}"),
        };
        let expected = want.map(|_| NoPlanReason::AheadUnsafe);
        assert_eq!(got, expected, "{want:?}");
    }
    assert_eq!(NoAhead::RecurrentLayers.name(), "recurrent_layers");
    assert_eq!(NoAhead::TypedIndex.name(), "typed_index");
    assert_eq!(NoAhead::DraftLane.name(), "draft_lane");
}

/// Packet AHEAD-HOLD. With no stop token and no failure, a step in flight is
/// said to end a sequence exactly when its result does: with prompts of
/// several pieces, sequences joining late, and one of a single token.
#[test]
fn a_step_that_ends_a_sequence_by_length_is_known_before_its_result() {
    let mut late = workload(|_, _| vec![]);
    late.push(req(5, (0..40).collect(), 1));
    let mut s = session(cfg(false, true));
    assert!(!s.core().ends_by_length(), "nothing is in flight");
    let (mut ends, mut others) = (0, 0);
    for step in 0..200 {
        if step % 3 == 0 && !late.is_empty() {
            s.submit(late.remove(0)).unwrap();
        }
        let Some(p) = s.next_step().unwrap() else {
            break;
        };
        let said = s.core().ends_by_length();
        let done = s
            .complete_step(result_of(&p, &scripted_answers(&p)))
            .unwrap();
        assert_eq!(said, !done.is_empty(), "plan {}", p.plan_id());
        assert!(done.iter().all(|c| c.reason == FinishReason::Length));
        (ends, others) = (ends + usize::from(said), others + usize::from(!said));
    }
    assert!(
        s.is_idle() && ends >= 3 && others > ends,
        "{ends}, {others}"
    );
}
