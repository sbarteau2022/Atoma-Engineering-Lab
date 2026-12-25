//! Provenance: ours. Packet J-9 (ONE_MIND.md §3.7.8 "Step rule"): every
//! transition of the hold machine, the served refusal while every lossless
//! set is the default alone, the verifier-prefix rule, losslessness against a
//! reference decode, and the pinned digest of a replayed receipt. The gate
//! `AssumedWidening` admits every plan; it stands for a future measured
//! widening and exists only under the off-by-default `test-seam` feature. The strain
//! threshold 0.25 is HA line 28 (as in tests/holding.rs), a test input only.

use om_ir::q32::Q32_31;
use om_regulator::hold::{
    trigger, AssumedWidening, DecodedEnding, Emitting, Ending, Held, HoldParams, HoldReceipt,
    Refusal, RoundOutcome, ServedGate, State, StepInput, StepOutcome, Trigger,
};
use om_regulator::holding::{Governor, HoldingRefusal};
use om_regulator::ir::regulator::{ForwardField, ForwardRefusal, LosslessHole};

const ONE: i64 = Q32_31::ONE.0;
const THRESHOLD: Q32_31 = Q32_31(ONE / 4);

#[test]
fn test_seam_is_not_a_default_feature() {
    let toml = include_str!("../Cargo.toml");
    let features = toml.split("[features]").nth(1).expect("a [features] table");
    let table = features.split("\n[").next().unwrap_or("");
    assert!(table.contains("test-seam = []"), "{table}");
    for line in table.lines() {
        if line.trim_start().starts_with("default") {
            assert!(!line.contains("test-seam"), "{line}");
        }
    }
}

fn params() -> HoldParams {
    // M 4, H 4, K 3, margin 0.04, line 1.0, cycle period up to 2.
    HoldParams::new(4, 4, 3, Q32_31(ONE / 25), Q32_31(ONE), 2).unwrap()
}

fn calm() -> Governor {
    Governor::new(Some(THRESHOLD)).unwrap()
}

fn plain(v: u32) -> StepInput {
    StepInput {
        verified: v,
        stored: None,
        options: vec![],
    }
}

fn ambiguous(v: u32) -> StepInput {
    StepInput {
        verified: v,
        stored: None,
        options: vec![ONE / 2, ONE / 2 + 1],
    }
}

fn emitted(o: StepOutcome) -> Emitting {
    match o {
        StepOutcome::Emitted(e) => e,
        other => panic!("expected Emit, got {other:?}"),
    }
}

fn held(o: StepOutcome) -> om_regulator::hold::Holding {
    match o {
        StepOutcome::Held(h) => h,
        other => panic!("expected Hold, got {other:?}"),
    }
}

fn failed(o: StepOutcome) -> om_regulator::hold::FailedClosed {
    match o {
        StepOutcome::Failed(f) => f,
        other => panic!("expected FailClosed, got {other:?}"),
    }
}

fn h(f: i64, tokens: &[u32]) -> Held {
    Held {
        f,
        tokens: tokens.to_vec(),
    }
}

#[test]
fn four_states_and_no_more() {
    assert_eq!(State::ALL.len(), 4);
    assert_eq!(
        State::ALL,
        [State::Emit, State::Hold, State::Collapse, State::FailClosed]
    );
}

#[test]
fn params_out_of_range_are_refused_by_name() {
    let m = Q32_31(ONE / 25);
    for (r, name) in [
        (HoldParams::new(0, 4, 3, m, Q32_31(ONE), 2), "m_max"),
        (HoldParams::new(17, 4, 3, m, Q32_31(ONE), 2), "m_max"),
        (HoldParams::new(4, 0, 3, m, Q32_31(ONE), 2), "h_max"),
        (HoldParams::new(4, 4, 0, m, Q32_31(ONE), 2), "rounds"),
        (
            HoldParams::new(4, 4, 3, Q32_31(0), Q32_31(ONE), 2),
            "margin",
        ),
        (HoldParams::new(4, 4, 3, m, Q32_31(ONE), 0), "cycle_period"),
    ] {
        match r.unwrap_err() {
            Refusal::ParamOutOfRange { name: n, .. } => assert_eq!(n, name),
            e => panic!("{e:?}"),
        }
    }
}

#[test]
fn emit_to_emit_emits_the_verified_token() {
    let g = calm();
    let mut e = Emitting::new(params(), 1);
    for v in [10, 11, 12, 13] {
        e = emitted(e.step(&plain(v), &g, &ServedGate));
    }
    assert_eq!(e.emitted(), &[10, 11, 12, 13]);
}

#[test]
fn each_trigger_is_its_formula() {
    let p = params();
    let base = plain(5);
    assert_eq!(trigger(&p, &[1, 2], &base), None);
    // stored = Some(0) is a miss; None (not consulted) and Some(1) are not.
    let miss = StepInput {
        stored: Some(0),
        ..base.clone()
    };
    assert_eq!(trigger(&p, &[1], &miss), Some(Trigger::NoContinuation));
    let hit = StepInput {
        stored: Some(1),
        ..base.clone()
    };
    assert_eq!(trigger(&p, &[1], &hit), None);
    // Cycle: x[n-p..n] == x[n-2p..n-p], least p.
    assert_eq!(trigger(&p, &[5], &base), Some(Trigger::Cycle { period: 1 }));
    assert_eq!(
        trigger(&p, &[4, 5, 4], &base),
        Some(Trigger::Cycle { period: 2 })
    );
    // period 3 is over cycle_period 2.
    assert_eq!(trigger(&p, &[3, 4, 5, 3, 4], &base), None);
    // Ambiguous: gap < margin; equal to margin does not fire.
    let m = ONE / 25;
    let amb = |gap: i64| StepInput {
        options: vec![ONE / 2 + gap, ONE / 2],
        ..base.clone()
    };
    assert_eq!(
        trigger(&p, &[], &amb(m - 1)),
        Some(Trigger::Ambiguous { gap: m - 1 })
    );
    assert_eq!(trigger(&p, &[], &amb(m)), None);
    // OverLine: least > line; equal to line does not fire.
    let over = |least: i64| StepInput {
        options: vec![least],
        ..base.clone()
    };
    assert_eq!(
        trigger(&p, &[], &over(ONE + 1)),
        Some(Trigger::OverLine { least: ONE + 1 })
    );
    assert_eq!(trigger(&p, &[], &over(ONE)), None);
    // Mode Off: no terms, no F trigger.
    assert_eq!(trigger(&p, &[], &plain(9)), None);
}

#[test]
fn served_gate_refuses_the_plan_by_name_while_only_defaults_are_admissible() {
    let g = calm();
    let e = emitted(Emitting::new(params(), 7).step(&plain(1), &g, &ServedGate));
    let f = failed(e.step(&ambiguous(2), &g, &ServedGate));
    // The verified token of the triggering step is not emitted.
    assert_eq!(f.emitted(), &[1]);
    match f.refusal().unwrap() {
        Refusal::Forward(ForwardRefusal::NotLossless { field, value, hole }) => {
            assert_eq!(field, ForwardField::Draft);
            assert_eq!(value, 1);
            assert_eq!(hole, LosslessHole::VerifyEqualsSolo);
        }
        r => panic!("{r:?}"),
    }
    let text = f.refusal().unwrap().named();
    assert!(text.contains("field=draft"), "{text}");
    assert!(text.contains("U-1/G-INF-3"), "{text}");
    let r = f.receipt();
    assert_eq!((r.width, r.length), (0, 0));
    assert!(r.rounds.is_empty());
}

#[test]
fn unmeasured_threshold_fails_closed_under_h_regulator_01() {
    let g = Governor::new(None).unwrap();
    let f = failed(Emitting::new(params(), 1).step(&ambiguous(2), &g, &AssumedWidening));
    assert_eq!(
        f.refusal(),
        Some(Refusal::Governor(HoldingRefusal::ThresholdNotMeasured))
    );
    assert!(f.refusal().unwrap().named().contains("H-REGULATOR-01"));
}

#[test]
fn governor_stop_fails_closed_and_shorter_shortens_the_hold() {
    // Alternating shares 0, 1 drive the fast valve over the line.
    let mut g = calm();
    for k in 0..40u8 {
        g.step(1, k % 2, 1).unwrap();
    }
    assert_eq!(g.throttle().unwrap(), om_regulator::holding::Throttle::Stop);
    let f = failed(Emitting::new(params(), 1).step(&ambiguous(2), &g, &AssumedWidening));
    assert_eq!(f.refusal(), Some(Refusal::DraftingStopped));

    // A calm governor keeps H.
    let hd = held(Emitting::new(params(), 1).step(&ambiguous(2), &calm(), &AssumedWidening));
    assert_eq!((hd.width(), hd.length()), (4, 4));
}

#[test]
fn hold_continue_ready_collapse() {
    let g = calm();
    let hd = held(Emitting::new(params(), 3).step(&ambiguous(9), &g, &AssumedWidening));
    // Round 1: two options within the margin: keep holding.
    let hd = match hd.hold_round(vec![h(100, &[1, 2]), h(101, &[3, 4])]) {
        RoundOutcome::Continue(x) => x,
        o => panic!("{o:?}"),
    };
    assert_eq!(hd.round(), 1);
    // Round 2: option 1 leads by the margin.
    let ready = match hd.hold_round(vec![h(500_000_000, &[1, 2]), h(100, &[3, 4, 5])]) {
        RoundOutcome::Ready(r) => r,
        o => panic!("{o:?}"),
    };
    assert_eq!(ready.chosen(), 1);
    assert_eq!(ready.draft(), &[3, 4, 5]);
    let c = ready.verify(2).collapsed().unwrap();
    assert_eq!(c.run(), &[3, 4]);
    assert_eq!(c.emitted(), &[3, 4]);
    assert_eq!(
        c.receipt().ending,
        Ending::Collapsed {
            chosen: 1,
            accepted: 2
        }
    );
    assert_eq!(c.receipt().rounds.len(), 2);
}

#[test]
fn round_k_collapses_on_least_with_lowest_index_tie() {
    let p = HoldParams::new(4, 4, 1, Q32_31(ONE / 25), Q32_31(ONE), 2).unwrap();
    let hd = held(Emitting::new(p, 1).step(&ambiguous(9), &calm(), &AssumedWidening));
    match hd.hold_round(vec![h(7, &[1]), h(7, &[2])]) {
        RoundOutcome::Ready(r) => assert_eq!(r.chosen(), 0),
        o => panic!("{o:?}"),
    }
}

#[test]
fn hold_refusals_fail_closed() {
    let g = calm();
    let mk = || held(Emitting::new(params(), 1).step(&ambiguous(9), &g, &AssumedWidening));
    // Repeated round.
    let hd = match mk().hold_round(vec![h(1, &[1]), h(2, &[2])]) {
        RoundOutcome::Continue(x) => x,
        o => panic!("{o:?}"),
    };
    match hd.hold_round(vec![h(1, &[1]), h(2, &[2])]) {
        RoundOutcome::Failed(f) => {
            assert_eq!(f.refusal(), Some(Refusal::RepeatedRound { round: 2 }))
        }
        o => panic!("{o:?}"),
    }
    // Out of plan: too wide, too long, empty.
    for bad in [
        vec![h(1, &[1]); 5],
        vec![h(1, &[1, 2, 3, 4, 5])],
        vec![h(1, &[])],
        vec![],
    ] {
        match mk().hold_round(bad) {
            RoundOutcome::Failed(f) => {
                assert!(matches!(f.refusal(), Some(Refusal::RoundOutOfPlan { .. })))
            }
            o => panic!("{o:?}"),
        }
    }
    // Audit 2026-12-21 finding 7: a round wider than 255 options or longer
    // than 255 tokens is refused with its true size, not a size clamped to
    // 255.
    match mk().hold_round(vec![h(1, &[1]); 300]) {
        RoundOutcome::Failed(f) => assert_eq!(
            f.refusal(),
            Some(Refusal::RoundOutOfPlan {
                width: 300,
                length: 1
            })
        ),
        o => panic!("{o:?}"),
    }
    match mk().hold_round(vec![h(1, &vec![7; 400])]) {
        RoundOutcome::Failed(f) => assert_eq!(
            f.refusal(),
            Some(Refusal::RoundOutOfPlan {
                width: 1,
                length: 400
            })
        ),
        o => panic!("{o:?}"),
    }
    // K rounds with nothing at or below the line.
    let mut hd = mk();
    let mut last = None;
    for k in 0..3i64 {
        match hd.hold_round(vec![h(2 * ONE + k, &[1])]) {
            RoundOutcome::Continue(x) => hd = x,
            RoundOutcome::Failed(f) => {
                last = f.refusal();
                break;
            }
            o => panic!("{o:?}"),
        }
    }
    assert_eq!(last, Some(Refusal::NoAdmissibleAfterK { rounds: 3 }));
    // Verifier over held, or nothing accepted.
    for (acc, want) in [
        (
            3u8,
            Refusal::AcceptedOverHeld {
                accepted: 3,
                held: 2,
            },
        ),
        (0, Refusal::NothingAccepted),
    ] {
        let r = match mk().hold_round(vec![h(1, &[1, 2])]) {
            RoundOutcome::Ready(r) => r,
            o => panic!("{o:?}"),
        };
        let f = r.verify(acc).collapsed().unwrap_err();
        assert_eq!(f.refusal(), Some(want));
        assert!(f.emitted().is_empty());
    }
}

#[test]
fn no_return_to_emit_within_a_request() {
    let g = calm();
    let p = params();
    let f = failed(Emitting::new(p, 5).step(&ambiguous(1), &g, &ServedGate));
    assert_eq!(
        f.next_request(p, 5).unwrap_err(),
        Refusal::StaleRequest { last: 5, next: 5 }
    );
    let f = failed(Emitting::new(p, 5).step(&ambiguous(1), &g, &ServedGate));
    let e = f.next_request(p, 6).unwrap();
    assert!(e.emitted().is_empty());
    assert_eq!(e.request(), 6);

    let hd = held(Emitting::new(p, 5).step(&ambiguous(1), &g, &AssumedWidening));
    let c = match hd.hold_round(vec![h(1, &[4])]) {
        RoundOutcome::Ready(r) => r.verify(1).collapsed().unwrap(),
        o => panic!("{o:?}"),
    };
    assert_eq!(
        c.next_request(p, 4).unwrap_err(),
        Refusal::StaleRequest { last: 5, next: 4 }
    );
}

struct Seeded(u64);
impl Seeded {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// The reference executor's plain decode: token i of request r.
fn reference(r: u64, i: usize) -> u32 {
    ((r.wrapping_mul(2_654_435_761) ^ (i as u64).wrapping_mul(40_503)) % 1000) as u32 + 1000
}

#[test]
fn a_hold_never_emits_an_unaccepted_token_and_is_lossless() {
    let mut s = Seeded(0x0A11_CE5E_ED00_0009);
    let g = calm();
    for r in 1..200u64 {
        let pos = (s.next() % 5) as usize;
        let mut e = Emitting::new(params(), r);
        for i in 0..pos {
            e = emitted(e.step(&plain(reference(r, i)), &g, &AssumedWidening));
        }
        let hd = held(e.step(&ambiguous(reference(r, pos)), &g, &AssumedWidening));
        // Held options: each a draft that agrees with the reference for a
        // seeded number of tokens, then departs.
        let mut opts = Vec::new();
        for k in 0..4 {
            let len = 1 + (s.next() % 4) as usize;
            let agree = (s.next() % (len as u64 + 1)) as usize;
            let toks: Vec<u32> = (0..len)
                .map(|j| {
                    let t = reference(r, pos + j);
                    if j < agree {
                        t
                    } else {
                        t + 1
                    }
                })
                .collect();
            opts.push(h(k * ONE / 2, &toks));
        }
        let ready = match hd.hold_round(opts) {
            RoundOutcome::Ready(x) => x,
            o => panic!("{o:?}"),
        };
        // The verifier: longest prefix agreeing with the reference.
        let accepted = ready
            .draft()
            .iter()
            .enumerate()
            .take_while(|(j, t)| **t == reference(r, pos + j))
            .count() as u8;
        let draft = ready.draft().to_vec();
        match ready.verify(accepted).collapsed() {
            Ok(c) => {
                assert_eq!(c.run(), &draft[..usize::from(accepted)]);
                let off: Vec<u32> = (0..pos + usize::from(accepted))
                    .map(|i| reference(r, i))
                    .collect();
                assert_eq!(c.emitted(), off.as_slice(), "request {r}");
            }
            Err(f) => {
                assert_eq!(accepted, 0);
                let off: Vec<u32> = (0..pos).map(|i| reference(r, i)).collect();
                assert_eq!(f.emitted(), off.as_slice());
            }
        }
    }
}

fn recorded_run() -> HoldReceipt {
    let mut g = calm();
    for k in 0..6u8 {
        g.step(4, 4 - k % 3, 4).unwrap();
    }
    let mut e = Emitting::new(params(), 42);
    for v in [7, 8, 9] {
        e = emitted(e.step(&plain(v), &g, &AssumedWidening));
    }
    let hd = held(e.step(&ambiguous(10), &g, &AssumedWidening));
    let hd = match hd.hold_round(vec![h(300, &[10, 11]), h(301, &[10, 12, 13])]) {
        RoundOutcome::Continue(x) => x,
        o => panic!("{o:?}"),
    };
    let r = match hd.hold_round(vec![h(900_000_000, &[10, 11]), h(301, &[10, 12, 13])]) {
        RoundOutcome::Ready(r) => r,
        o => panic!("{o:?}"),
    };
    r.verify(2).collapsed().unwrap().receipt().clone()
}

/// SHA-256 of the replayed receipt below. Changing the encoding or the
/// machine changes this pin.
const PINNED: &str = "78862a7812a72a87e8ccaafff1667c5410f9de3370b92853d5b4b4046188bfc6";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn replay_gives_the_same_bytes_and_the_pinned_digest() {
    let a = recorded_run();
    let b = recorded_run();
    assert_eq!(a.encode(), b.encode());
    assert_eq!(hex(&a.digest()), PINNED);
}

#[test]
fn receipts_round_trip_and_refuse_damage() {
    let a = recorded_run();
    let bytes = a.encode();
    let d = HoldReceipt::decode(&bytes).unwrap();
    assert_eq!(d.request, a.request);
    assert_eq!(d.step, a.step);
    assert_eq!(d.trigger, a.trigger);
    assert_eq!(d.acceptance, a.acceptance);
    assert_eq!((d.width, d.length), (a.width, a.length));
    assert_eq!(d.rounds, a.rounds);
    assert_eq!(
        d.ending,
        DecodedEnding::Collapsed {
            chosen: 1,
            accepted: 2
        }
    );
    // A refused receipt round-trips its tag and text.
    let f = failed(Emitting::new(params(), 1).step(&ambiguous(2), &calm(), &ServedGate));
    let d = HoldReceipt::decode(&f.receipt().encode()).unwrap();
    match d.ending {
        DecodedEnding::Refused { tag, text } => {
            assert_eq!(tag, 4);
            assert!(text.contains("field=draft"));
        }
        e => panic!("{e:?}"),
    }
    // Damage.
    let mut m = bytes.clone();
    m[0] ^= 1;
    assert!(HoldReceipt::decode(&m).unwrap_err().contains("magic"));
    let mut v = bytes.clone();
    v[16] ^= 1;
    assert!(HoldReceipt::decode(&v).unwrap_err().contains("version"));
    assert!(HoldReceipt::decode(&bytes[..bytes.len() - 1])
        .unwrap_err()
        .contains("truncated"));
    let mut t = bytes.clone();
    t.push(0);
    assert!(HoldReceipt::decode(&t).unwrap_err().contains("trailing"));
}

/// B22: no state of a request can be kept as an old copy and stepped again,
/// so `Emitting` is not `Clone`. Should it become `Clone`, the call below is
/// ambiguous between the two impls and this file does not compile.
#[test]
fn an_emitting_state_cannot_be_cloned() {
    trait CloneIs<A> {
        fn which() {}
    }
    impl<T> CloneIs<()> for T {}
    #[allow(dead_code)]
    struct IsClone;
    impl<T: Clone> CloneIs<IsClone> for T {}
    <Emitting as CloneIs<_>>::which();
}
