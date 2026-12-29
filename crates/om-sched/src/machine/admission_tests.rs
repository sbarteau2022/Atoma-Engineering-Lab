//! Packet SC-2 (`evidence/review/sched-concurrency-r22.txt` D4): admission
//! beyond the front request, class order, the re-admission guard and the
//! class-first victim, on the core with the scripted engine.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-2). The
//! scripted engine is input data for the state machine, not evidence about
//! any engine.

use super::support::*;
use super::*;
use crate::policy::{FcfsLane, FcfsLazyLru, FcfsReuse};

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
    // Renewed for packet FX-5a (2026-12-23): RT_ABI_VERSION went from 3 to
    // 4 and every plan's bytes carry it, so the decision head moved and the
    // input head did not; with the constant at 3 this test gave the previous
    // head a6fdea955248a2becead9efe9509959e7db73027f71f0ebd9812fef42e6ba886.
    assert_eq!(
        hex(s.core().decision_head()),
        "6d96139ff7f1cffd660a121224def6d1abf1174a2ee4fb50a82087def7371c14"
    );
    // fcfs-reuse reads no new field either (its head computed at `7988336`,
    // fcfs-reuse version 3, before this packet).
    // Renewed for packet FX-5a: RT_ABI_VERSION 3 -> 4; previous head
    // 0e6812bd18a92d6ae47fdf3223398dfaad1ea45862f2231a388a23bcc1e7335a.
    let r = pressed(Box::new(crate::policy::FcfsReuse));
    assert_eq!(
        hex(r.core().decision_head()),
        "bd8d9ea5c0304106e38e134f91ea676166746c4d3723438031d045413d61c221"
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

// ------------------------------------------------------- packet SC-4

/// fcfs-lane version 2 answers no width: its decisions on the pressed trace
/// are those of `934f60b`, before packet SC-4 (head computed there).
#[test]
fn fcfs_lane_decides_byte_for_byte_as_before_the_width_point() {
    let s = pressed(Box::new(crate::policy::FcfsLane));
    // Renewed for packet FX-5a (2026-12-23): RT_ABI_VERSION 3 -> 4, which
    // every plan's bytes carry; previous head
    // 4c4728b6ce3a997ccc091189b743b851d5be8f5baabf9b732707ecaf5d8df9ab.
    assert_eq!(
        hex(s.core().decision_head()),
        "0299bd59f6e0ad0f89a85ff0e43fa10ee851848e6ec2d4f57360807aa939e206"
    );
    assert!(!decisions(&s)
        .iter()
        .any(|d| matches!(d, Decision::Width { .. })));
}

/// fcfs-lane with a fixed width answer and a record of what it was shown.
struct Fixed {
    width: u32,
    seen: std::cell::RefCell<Vec<(u32, Vec<crate::policy::WidthObservation>)>>,
}

impl Policy for Fixed {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLane.id()
    }
    fn rules(&self) -> &'static str {
        "fixed width"
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
        crate::policy::FcfsLane.admission(v)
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
    fn width(&self, v: &crate::policy::WidthView<'_>) -> Option<u32> {
        self.seen
            .borrow_mut()
            .push((v.running, v.observed.to_vec()));
        Some(self.width)
    }
}

/// fcfs-lane answering `max_running` at the first ask and 1 after.
struct Lowered(std::cell::Cell<u32>);

impl Policy for Lowered {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLane.id()
    }
    fn rules(&self) -> &'static str {
        "lowered width"
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
        crate::policy::FcfsLane.admission(v)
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
    fn width(&self, v: &crate::policy::WidthView<'_>) -> Option<u32> {
        let asks = self.0.get();
        self.0.set(asks + 1);
        Some(if asks == 0 { v.max_running } else { 1 })
    }
}

/// A width lowered below what runs caps the step's rows at once and
/// preempts nobody: the sequences already running wait their turn.
#[test]
fn a_lowered_width_caps_the_rows_and_preempts_nobody() {
    let mut k = cfg(false, false);
    k.max_running = 4;
    let mut s = session_with(k, Box::new(Lowered(std::cell::Cell::new(0))));
    for id in 1..=3u64 {
        s.submit(req(id, vec![id as u32; 4], 3)).unwrap();
    }
    let _ = run(&mut s, scripted_answers);
    let d = decisions(&s);
    let rows: Vec<usize> = d
        .iter()
        .filter_map(|x| match x {
            Decision::Planned { entries, .. } => Some(entries.len()),
            _ => None,
        })
        .collect();
    assert_eq!(rows[0], 3, "{rows:?}");
    assert!(rows[1..].iter().all(|&r| r == 1), "{rows:?}");
    assert!(!d.iter().any(|x| matches!(x, Decision::Preempted { .. })));
}

/// fcfs-lane at every point, with the width the test sets (packet SC-7).
struct SetWidth(std::rc::Rc<std::cell::Cell<u32>>);

impl Policy for SetWidth {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLane.id()
    }
    fn rules(&self) -> &'static str {
        "fcfs-lane, width set by the test"
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
        crate::policy::FcfsLane.admission(v)
    }
    fn admission_order(&self, v: &crate::policy::WaitingView<'_>) -> Option<Vec<usize>> {
        crate::policy::FcfsLane.admission_order(v)
    }
    fn take_order(&self, v: &crate::policy::TakeOrderView<'_>) -> Option<Vec<usize>> {
        crate::policy::FcfsLane.take_order(v)
    }
    fn admission_preempt(&self, v: &crate::policy::AdmissionPreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLane.admission_preempt(v)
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
    fn width(&self, _v: &crate::policy::WidthView<'_>) -> Option<u32> {
        Some(self.0.get())
    }
}

/// Three background requests decoding at width 4, then the width set to 1
/// and an interactive request submitted: the decisions of the next step.
fn interactive_under_a_lowered_width() -> Vec<Decision> {
    let mut k = cfg(false, false);
    k.max_running = 4;
    let width = std::rc::Rc::new(std::cell::Cell::new(4));
    let mut s = session_with(k, Box::new(SetWidth(std::rc::Rc::clone(&width))));
    for id in 1..=3u64 {
        s.submit(background(req(id, vec![id as u32; 4], 8)))
            .unwrap();
    }
    step(&mut s);
    step(&mut s);
    assert_eq!(s.running_ids().len(), 3);
    let before = decisions(&s).len();
    width.set(1);
    s.submit(req(9, vec![9; 4], 2)).unwrap();
    step(&mut s);
    decisions(&s)[before..].to_vec()
}

/// Packet SC-7. Under a width below what runs, the request a sequence was
/// preempted for gets that sequence's slot: one victim, not one per
/// running sequence until the running set is under the width.
#[test]
fn a_request_preempted_for_takes_the_victims_slot_whatever_the_width() {
    let d = interactive_under_a_lowered_width();
    let victims: Vec<(u64, u64)> = d
        .iter()
        .filter_map(|x| match x {
            Decision::Preempted {
                victim, for_seq, ..
            } => Some((*victim, *for_seq)),
            _ => None,
        })
        .collect();
    assert_eq!(victims.len(), 1, "{d:?}");
    assert_eq!(victims[0].1, 9);
    assert!(d
        .iter()
        .any(|x| matches!(x, Decision::Admitted { request: 9, .. })));
}

/// Packet SC-7. Under a width below what runs, the step's rows go to the
/// first sequences of the take order (interactive first), even when the
/// sequences behind it are decoding and it is in prefill.
#[test]
fn under_a_lowered_width_the_rows_follow_the_take_order_across_phases() {
    let d = interactive_under_a_lowered_width();
    let planned: Vec<Vec<u64>> = d
        .iter()
        .filter_map(|x| match x {
            Decision::Planned { entries, .. } => Some(entries.iter().map(|e| e.seq_id).collect()),
            _ => None,
        })
        .collect();
    assert_eq!(planned, vec![vec![9]], "{d:?}");
}

/// A width answer outside 1..=max_running faults the core by name.
#[test]
fn a_width_outside_its_range_faults_by_name() {
    for (w, detail) in [(0u32, 0u64), (5, 5)] {
        let mut k = cfg(false, false);
        k.max_running = 4;
        let mut s = session_with(
            k,
            Box::new(Fixed {
                width: w,
                seen: Default::default(),
            }),
        );
        s.submit(req(1, vec![1, 2, 3], 1)).unwrap();
        let e = s.next_step().unwrap_err();
        assert_eq!(e.kind, RefusalKind::PolicyAnswer);
        assert_eq!(e.detail, [POINT_WIDTH, detail, 4]);
    }
}

/// Width 1: one sequence runs at a time and each step holds one row; the
/// answer is recorded; a measured step reaches the next ask.
#[test]
fn width_one_serialises_and_is_recorded() {
    let mut k = cfg(false, false);
    k.max_running = 4;
    let mut s = session_with(
        k,
        Box::new(Fixed {
            width: 1,
            seen: Default::default(),
        }),
    );
    for id in 1..=3u64 {
        s.submit(req(id, vec![id as u32; 4], 2)).unwrap();
    }
    let _ = run(&mut s, scripted_answers);
    let d = decisions(&s);
    assert!(d.iter().any(|d| matches!(d, Decision::Width { width: 1 })));
    for x in &d {
        if let Decision::Planned { entries, .. } = x {
            assert_eq!(entries.len(), 1, "{entries:?}");
        }
    }
    // Admitted one after another: each ends before the next is admitted
    // (width caps the running set, not only the step's rows).
    let order = admitted_order(&s);
    assert_eq!(order, vec![1, 2, 3]);
    let mut running = 0i32;
    for x in &d {
        match x {
            Decision::Admitted { .. } => running += 1,
            Decision::Finished { .. } => running -= 1,
            _ => {}
        }
        assert!(running <= 1, "two ran at width 1: {d:?}");
    }
}

/// A decode step's logged `encode_ns` over its rows reaches the next ask of
/// the width, with the width that planned it; a prompt step's does not
/// (packet INT-7: it is filed under its own kind), and a step with
/// `encode_ns` 0 is no measurement of any kind.
#[test]
fn the_width_rule_reads_measured_steps_from_the_log_only() {
    let mut k = cfg(false, false);
    k.max_running = 4;
    let fixed = std::rc::Rc::new(Fixed {
        width: 2,
        seen: Default::default(),
    });
    struct Share(std::rc::Rc<Fixed>);
    impl Policy for Share {
        fn id(&self) -> crate::policy::PolicyId {
            self.0.id()
        }
        fn rules(&self) -> &'static str {
            self.0.rules()
        }
        fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
            self.0.admission(v)
        }
        fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
            self.0.evict(v)
        }
        fn take(&self, v: &SeqView) -> Take {
            self.0.take(v)
        }
        fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
            self.0.preempt(v)
        }
        fn width(&self, v: &crate::policy::WidthView<'_>) -> Option<u32> {
            self.0.width(v)
        }
    }
    let mut s = session_with(k, Box::new(Share(std::rc::Rc::clone(&fixed))));
    for id in 1..=3u64 {
        s.submit(req(id, vec![id as u32; 4], 3)).unwrap();
    }
    // Two prompts of four tokens, then two decode steps of two rows.
    for encode_ns in [8_001, 1_001, 0] {
        let p = s.next_step().unwrap().unwrap();
        let mut r = result_of(&p, &scripted_answers(&p));
        r.encode_ns = encode_ns;
        s.complete_step(r).unwrap();
    }
    let _ = s.next_step().unwrap();
    let seen = fixed.seen.borrow();
    assert!(seen[0].1.is_empty());
    assert!(seen[1].1.is_empty(), "a prompt step is not a width's cost");
    assert_eq!(
        seen[2].1,
        vec![crate::policy::WidthObservation {
            plan_width: 2,
            rows: 2,
            ns_per_row: 500,
        }]
    );
    assert!(seen[3].1.is_empty(), "encode_ns 0 is no measurement");
    use crate::policy::{RowCost, RowKind};
    let cost = |kind, mean_ns_per_row| RowCost {
        kind,
        rows: 2,
        count: 1,
        mean_ns_per_row,
    };
    assert_eq!(
        s.core().row_costs(),
        vec![cost(RowKind::Decode, 500), cost(RowKind::Prompt, 4_000)]
    );
}

/// Runs to the end within a bound no honest workload here comes near, and
/// answers the completions.
fn ends(s: &mut Session, what: &str) -> Vec<Completion> {
    let mut done = Vec::new();
    for _ in 0..4_000 {
        let Some(p) = s.next_step().unwrap() else {
            assert!(s.is_idle(), "{what}: stalled with work waiting");
            s.check_conservation().unwrap();
            return done;
        };
        let answers = scripted_answers(&p);
        done.extend(s.complete_step(result_of(&p, &answers)).unwrap());
    }
    panic!("{what}: no end, {:?}", s.stats());
}

/// Two requests that each fit the pool, and not together, preempted each other
/// for ever under the default policy: 995 preemptions in 2,000 steps and no
/// token.
#[test]
fn two_requests_that_do_not_fit_together_both_end() {
    let mut k = cfg(false, false);
    k.page_count = 5;
    k.prefill_chunk = 4;
    k.token_budget = 64;
    let mut s = session(k);
    s.submit(req(1, vec![1], 14)).unwrap();
    s.submit(req(2, vec![2], 14)).unwrap();
    let done = ends(&mut s, "two requests");
    assert_eq!(done.len(), 2);
    assert!(done.iter().all(|c| c.reason == FinishReason::Length));
    // Both reached the bound at most, plus what the kept one took.
    assert!(s.stats().preemptions <= 3 * u64::from(KEEP_AFTER));
    assert_eq!(s.core.kept, None);
    crate::replay::verify(s.input_log(), s.decision_log(), Box::new(FcfsLazyLru)).unwrap();
}

/// The same for random workloads far over the pool, under every policy and
/// every kind of model: all end, with the tokens each has alone.
#[test]
fn every_overcommitted_workload_ends() {
    overcommitted(false);
}

/// The same with states given up by what resumes from them (packet MEM-8),
/// and on every odd seed with one budget of bytes over wider pools.
#[test]
fn every_overcommitted_workload_ends_with_states_given_up_by_value() {
    overcommitted(true);
}

fn overcommitted(valued: bool) {
    let (mut kept, mut hashes) = (0, 0);
    for seed in 0..600u64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut below = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut k = cfg(valued || seed % 2 == 1, valued || seed / 2 % 2 == 1);
        k.resume_value = valued;
        k.page_count = 5 + below(3) as u32;
        k.max_running = 2 + below(3) as u32;
        k.max_seqs_per_step = k.max_running;
        k.prefill_chunk = 4 * (1 + below(2) as u32);
        k.token_budget = 1 + below(12) as u32;
        let policy = || -> Box<dyn Policy> {
            match seed / 4 % 3 {
                0 => Box::new(FcfsLazyLru),
                1 => Box::new(FcfsReuse),
                _ => Box::new(FcfsLane),
            }
        };
        let room = k.page_count * k.page_tokens;
        if valued && seed % 2 == 1 {
            k.byte_budget = Some(crate::ByteBudget {
                bytes: u64::from(k.page_count) * 3 + u64::from(k.max_running) * 30,
                page_bytes: 3,
                state_bytes: 10,
            });
            k.page_count += 7;
            k.snapshot_count += 3;
        }
        let mut s = session_with(k.clone(), policy());
        let mut want = BTreeMap::new();
        for id in 1..=2 + below(4) {
            let prompt = 1 + below(u64::from(room) / 2) as u32;
            let new = 1 + below(u64::from(room - prompt)) as u32;
            let mut r = req(id, vec![id as u32; prompt as usize], new);
            if below(2) == 0 {
                r = background(r);
            }
            let mut alone = session(k.clone());
            alone.submit(r.clone()).unwrap();
            want.insert(id, ends(&mut alone, "alone").remove(0).tokens);
            s.submit(r).unwrap();
        }
        let mut done = BTreeMap::new();
        for _ in 0..4_000 {
            let before = s.core.kept;
            let Some(p) = s.next_step().unwrap() else {
                break;
            };
            hashes += check_waiting_chains(&s.core);
            if before.is_some() {
                kept += 1;
                assert_eq!(Some(p.seqs()[0].seq_id), before, "it goes first");
            }
            let answers = scripted_answers(&p);
            for c in s.complete_step(result_of(&p, &answers)).unwrap() {
                done.insert(c.id, c.tokens);
            }
        }
        assert!(s.is_idle(), "seed {seed}: no end, {:?}", s.stats());
        assert_eq!(done, want, "seed {seed}");
        s.check_conservation().unwrap();
        crate::replay::verify(s.input_log(), s.decision_log(), policy()).unwrap();
    }
    assert!(kept > 0, "no workload reached the bound");
    assert!(hashes > 0, "no held request kept its prompt's hashes");
}
