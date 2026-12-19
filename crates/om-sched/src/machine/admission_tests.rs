//! Packet SC-2 (`evidence/review/sched-concurrency-r22.txt` D4): admission
//! beyond the front request, class order, the re-admission guard and the
//! class-first victim, on the core with the scripted engine.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-2). The
//! scripted engine is input data for the state machine, not evidence about
//! any engine.

use super::support::*;
use super::*;

fn hex(d: Digest32) -> String {
    d.0.iter().map(|b| format!("{b:02x}")).collect()
}

fn background(mut r: Request) -> Request {
    r.lane.class = crate::types::LaneClass::BACKGROUND;
    r
}

/// A workload that holds, admits behind a hold, preempts and mixes lanes:
/// the default policy's decisions on it are pinned.
fn pressed(policy: Box<dyn Policy>) -> Session {
    let mut k = cfg(false, false);
    k.page_count = 12;
    k.max_running = 3;
    let mut s = session_with(k, policy);
    s.submit(background(req(1, (1..=30).collect(), 6))).unwrap();
    s.submit(req(2, (40..=45).collect(), 8)).unwrap();
    s.submit(background(req(3, (50..=57).collect(), 5)))
        .unwrap();
    s.submit(req(4, (60..=63).collect(), 9)).unwrap();
    s.submit(req(5, (70..=75).collect(), 4)).unwrap();
    let _ = run(&mut s, scripted_answers);
    s
}

/// The default policy's decisions and inputs did not move with packet SC-2
/// (heads computed at `5a89134`, before the packet): the lane in the views
/// and the admission order are read by no rule of `fcfs-lazy-lru`.
#[test]
fn the_default_policy_decides_byte_for_byte_as_before_the_packet() {
    let s = pressed(Box::new(crate::policy::FcfsLazyLru));
    println!(
        "default pressed: input {} decision {} stats {:?}",
        hex(s.core().input_head()),
        hex(s.core().decision_head()),
        s.stats()
    );
    assert!(s.stats().preemptions > 0, "the workload does not preempt");
    assert_eq!(
        hex(s.core().input_head()),
        "8ea0865def9bcd6cde2b7d42dcf1140a1c93f51a073ea47edc69408595acdac6"
    );
    assert_eq!(
        hex(s.core().decision_head()),
        "a6fdea955248a2becead9efe9509959e7db73027f71f0ebd9812fef42e6ba886"
    );
    // fcfs-reuse reads no new field either (its head computed at `7988336`,
    // fcfs-reuse version 3, before this packet).
    let r = pressed(Box::new(crate::policy::FcfsReuse));
    assert_eq!(
        hex(r.core().decision_head()),
        "0e6812bd18a92d6ae47fdf3223398dfaad1ea45862f2231a388a23bcc1e7335a"
    );
}

fn admitted_order(s: &Session) -> Vec<u64> {
    decisions(s)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Admitted { request, .. } => Some(request),
            _ => None,
        })
        .collect()
}

fn ahead(s: &Session) -> Vec<(u64, u32, u8)> {
    decisions(s)
        .into_iter()
        .filter_map(|d| match d {
            Decision::AdmittedAhead {
                request,
                index,
                class,
            } => Some((request, index, class)),
            _ => None,
        })
        .collect()
}

/// Request 1 prefills 10 of 12 pages and decodes into an eleventh; request
/// 2's first piece (2 pages) does not fit the page left, request 3 (one
/// page) does.
fn squeezed(policy: Box<dyn Policy>) -> Session {
    let mut k = cfg(false, false);
    k.page_count = 12;
    let mut s = session_with(k, policy);
    s.submit(req(1, (1..=40).collect(), 3)).unwrap();
    for _ in 0..8 {
        step(&mut s);
    }
    s.submit(req(2, (100..=129).collect(), 2)).unwrap();
    s.submit(req(3, (200..=202).collect(), 1)).unwrap();
    let _ = run(&mut s, scripted_answers);
    s
}

#[test]
fn a_request_that_fits_is_admitted_ahead_of_a_held_one_and_replays() {
    let lane = squeezed(Box::new(crate::policy::FcfsLane));
    assert_eq!(ahead(&lane), vec![(3, 1, 0)]);
    let order = admitted_order(&lane);
    assert!(order.iter().position(|&r| r == 3) < order.iter().position(|&r| r == 2));
    // The same inputs replay to the same decisions under fcfs-lane, and are
    // refused under another policy.
    crate::replay::verify(
        lane.input_log(),
        lane.decision_log(),
        Box::new(crate::policy::FcfsLane),
    )
    .unwrap();
    assert!(crate::replay::replay(lane.input_log(), Box::new(crate::policy::FcfsReuse)).is_err());
    // FCFS: request 3 waits for request 2, and nothing is written ahead.
    let fcfs = squeezed(Box::new(crate::policy::FcfsReuse));
    assert!(ahead(&fcfs).is_empty());
    let order = admitted_order(&fcfs);
    assert!(order.iter().position(|&r| r == 2) < order.iter().position(|&r| r == 3));
}

/// The class quota: a background request in front of twelve interactive
/// ones is overtaken eight times, then is the barrier and goes next.
#[test]
fn a_background_request_is_overtaken_at_most_eight_times() {
    let mut s = session_with(cfg(false, false), Box::new(crate::policy::FcfsLane));
    s.submit(background(req(1, (1..=6).collect(), 3))).unwrap();
    for id in 2..=13u64 {
        s.submit(req(id, vec![id as u32; 4], 3)).unwrap();
    }
    let _ = run(&mut s, scripted_answers);
    let order = admitted_order(&s);
    let at = order.iter().position(|&r| r == 1).unwrap();
    assert_eq!(at, 8, "admitted after eight overtakes: {order:?}");
    // Each of the eight was written as admitted ahead of it.
    let before: Vec<_> = ahead(&s).into_iter().take(8).collect();
    assert!(before.iter().all(|&(r, i, c)| r != 1 && i >= 1 && c == 0));
    // fcfs-lane v2 (packet SC-2b): once running it may lose its slot to a
    // waiting interactive request (admission preemption), at most
    // OVERTAKE_LIMIT times, and is admitted again; every request finishes.
    let by_admission = preempted_for(&s)
        .into_iter()
        .filter(|&(v, f)| v == 1 && f != 1)
        .count();
    assert!(by_admission <= crate::policy::OVERTAKE_LIMIT as usize);
    assert_eq!(order.iter().filter(|&&r| r == 1).count(), 1 + by_admission);
    let mut distinct = order.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 13);
}

fn preempted_for(s: &Session) -> Vec<(u64, u64)> {
    decisions(s)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Preempted {
                victim, for_seq, ..
            } => Some((victim, for_seq)),
            _ => None,
        })
        .collect()
}

/// An admission order outside its options faults the core by name.
#[test]
fn an_admission_order_out_of_range_faults_by_name() {
    struct Bad;
    impl Policy for Bad {
        fn id(&self) -> crate::policy::PolicyId {
            crate::policy::FcfsLane.id()
        }
        fn rules(&self) -> &'static str {
            "bad order"
        }
        fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
            crate::policy::FcfsLane.admission(v)
        }
        fn admission_order(&self, v: &crate::policy::WaitingView<'_>) -> Option<Vec<usize>> {
            Some(vec![v.waiting.len()])
        }
        fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
            crate::policy::FcfsLane.evict(v)
        }
        fn take(&self, v: &SeqView) -> Take {
            crate::policy::FcfsLane.take(v)
        }
        fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
            crate::policy::FcfsLane.preempt(v)
        }
    }
    let mut s = session_with(cfg(false, false), Box::new(Bad));
    s.submit(req(1, vec![1, 2, 3], 1)).unwrap();
    let e = s.next_step().unwrap_err();
    assert_eq!(e.kind, RefusalKind::PolicyAnswer);
    assert_eq!(e.detail, [POINT_ORDER, 1, 1]);
}

/// The default and fcfs-reuse never write an admission ahead.
#[test]
fn only_a_policy_with_an_order_writes_an_admission_ahead() {
    assert!(ahead(&pressed(Box::new(crate::policy::FcfsLazyLru))).is_empty());
    assert!(ahead(&pressed(Box::new(crate::policy::FcfsReuse))).is_empty());
    assert!(!ahead(&pressed(Box::new(crate::policy::FcfsLane))).is_empty());
}

// ------------------------------------------------------- packet SC-2b

/// A policy that answers what `fcfs-lane` answers except at the two new
/// points, where it answers `take` / `preempt` as given.
struct Answers {
    take: fn(&crate::policy::TakeOrderView<'_>) -> Option<Vec<usize>>,
    preempt: fn(&crate::policy::AdmissionPreemptView<'_>) -> Option<usize>,
}

impl Policy for Answers {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLane.id()
    }
    fn rules(&self) -> &'static str {
        "scripted answers"
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
        crate::policy::FcfsLane.admission(v)
    }
    fn admission_order(&self, v: &crate::policy::WaitingView<'_>) -> Option<Vec<usize>> {
        crate::policy::FcfsLane.admission_order(v)
    }
    fn take_order(&self, v: &crate::policy::TakeOrderView<'_>) -> Option<Vec<usize>> {
        (self.take)(v)
    }
    fn admission_preempt(&self, v: &crate::policy::AdmissionPreemptView<'_>) -> Option<usize> {
        (self.preempt)(v)
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        crate::policy::FcfsLane.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        crate::policy::FcfsLane.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLane.preempt(v)
    }
}

/// A take order that is not a permutation faults the core by name.
#[test]
fn a_take_order_that_is_not_a_permutation_faults_by_name() {
    let mut s = session_with(
        cfg(false, false),
        Box::new(Answers {
            take: |v| Some(vec![0; v.running.len() + 1]),
            preempt: |_| None,
        }),
    );
    s.submit(req(1, vec![1, 2, 3], 1)).unwrap();
    let e = s.next_step().unwrap_err();
    assert_eq!(e.kind, RefusalKind::PolicyAnswer);
    assert_eq!(e.detail, [POINT_TAKE_ORDER, 2, 1]);
    let mut s = session_with(
        cfg(false, false),
        Box::new(Answers {
            take: |v| Some(vec![v.running.len()]),
            preempt: |_| None,
        }),
    );
    s.submit(req(1, vec![1, 2, 3], 1)).unwrap();
    let e = s.next_step().unwrap_err();
    assert_eq!(e.detail, [POINT_TAKE_ORDER, 1, 1]);
}

/// An admission preemption out of range faults the core by name.
#[test]
fn an_admission_preemption_out_of_range_faults_by_name() {
    let mut k = cfg(false, false);
    k.max_running = 1;
    let mut s = session_with(
        k,
        Box::new(Answers {
            take: |_| None,
            preempt: |v| Some(v.candidates.len()),
        }),
    );
    s.submit(background(req(1, vec![1, 2, 3], 4))).unwrap();
    s.submit(req(2, vec![4, 5, 6], 1)).unwrap();
    let e = s.next_step().unwrap_err();
    assert_eq!(e.kind, RefusalKind::PolicyAnswer);
    assert_eq!(e.detail, [POINT_ADMIT_PREEMPT, 1, 1]);
}

/// Every slot held by background: an interactive request arriving behind
/// them takes the slot of the cheapest one, is taken first in its step,
/// and the run replays; the background request finishes.
#[test]
fn an_interactive_request_preempts_a_background_one_for_a_slot_and_replays() {
    let mut k = cfg(false, false);
    k.max_running = 2;
    let mut s = session_with(k, Box::new(crate::policy::FcfsLane));
    s.submit(background(req(1, (1..=8).collect(), 6))).unwrap();
    s.submit(background(req(2, (10..=13).collect(), 6)))
        .unwrap();
    for _ in 0..3 {
        step(&mut s);
    }
    s.submit(req(3, (20..=23).collect(), 2)).unwrap();
    let _ = run(&mut s, scripted_answers);
    // Request 2 (4 computed + its decodes) costs less than request 1.
    let p = preempted_for(&s);
    assert_eq!(p.first(), Some(&(2, 3)), "{p:?}");
    let order = admitted_order(&s);
    assert_eq!(order.iter().filter(|&&r| r == 2).count(), 2);
    assert!(order.contains(&3));
    crate::replay::verify(
        s.input_log(),
        s.decision_log(),
        Box::new(crate::policy::FcfsLane),
    )
    .unwrap();
    // fcfs-reuse: nobody is preempted for an admission.
    let mut k = cfg(false, false);
    k.max_running = 2;
    let mut r = session_with(k, Box::new(crate::policy::FcfsReuse));
    r.submit(background(req(1, (1..=8).collect(), 6))).unwrap();
    r.submit(background(req(2, (10..=13).collect(), 6)))
        .unwrap();
    for _ in 0..3 {
        step(&mut r);
    }
    r.submit(req(3, (20..=23).collect(), 2)).unwrap();
    let _ = run(&mut r, scripted_answers);
    assert!(preempted_for(&r).is_empty());
}
