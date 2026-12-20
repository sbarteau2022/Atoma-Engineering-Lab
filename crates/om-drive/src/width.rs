//! Packet SC-4 (`evidence/review/sched-concurrency-r22.txt` D1): the width
//! as a decision. [`WidthPolicy`] wraps the run's scheduler policy (over
//! `fcfs-lane`, regulated or not) and answers [`om_sched::Policy::width`]
//! with SV-8's controller (`om_regulator::selection` v3) over the width
//! vocabulary: no second controller is written. Every other point is the
//! wrapped policy's, unchanged.
//!
//! Why a wrapper and not `fcfs-lane` version 3: the controller lives in
//! `om-regulator`, which `om-sched` does not depend on, and it is stateful
//! (windows, dwell) where `fcfs-lane` is a pure function of its views. The
//! wrapper keeps `fcfs-lane` version 2's digest and decisions as they were,
//! and states its own rules ([`WIDTH_OWN_RULES`]) before the wrapped
//! policy's, so its digest changes when either does.
//!
//! The rule. Candidates: the powers of two below `max_running`, then
//! `max_running`. Tuning: SV-8's own test tuning (hysteresis 5 %, cool-down
//! 16, stale after 64, window 8, no exploration, rng seed 1), stated, not
//! fitted. Cost: the core's [`om_sched::policy::WidthObservation`], the
//! logged `encode_ns` of a step over its rows, in nanoseconds per row. At
//! each ask: each observation made under the width the controller last
//! answered is recorded against that answer (one per answer; others are not
//! the answer's cost and are passed over); then, with no answer pending,
//! the controller decides the next. Until a step is measured the answer
//! stays what it was. Everything it reads is in the input log, so a replay
//! makes the same answers.
//!
//! The rules text. [`om_sched::Policy::rules`] answers a `&'static str`,
//! so the width policy's text (its own rules, then the wrapped policy's) is
//! built once per distinct wrapped text and leaked: bounded by the distinct
//! texts a process wraps (today two, `fcfs-lane`'s and
//! `fcfs-lane+regulated`'s), never once per run.
//!
//! Off and Shadow. With the executor's own costs two live runs of one
//! trace are fed different inputs (wall time), so their width answers can
//! differ: a property, not a defect. Every answer is a function of the
//! logged inputs, and each run replays byte for byte from its own log.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-4).

use crate::policy::Shared;
use om_ir::regulator::Policy as RegPolicy;
use om_ir::OmError;
use om_regulator::selection::{Controller, ExplorationShare, Tuning};
use om_sched::policy::{
    AdmissionPreemptView, AdmissionView, DraftView, EvictionView, PolicyId, PreemptView, SeqView,
    Settled, ShrinkView, Take, TakeOrderView, Victim, WaitingView, WidthObservation, WidthView,
};
use om_sched::Policy;
use std::cell::RefCell;
use std::rc::Rc;

/// The name of the width policy over `fcfs-lane` (plain or regulated).
pub const WIDTH_POLICY_NAME: &str = "fcfs-lane+width";
/// Its version.
/// Version 2 (packet SC-8): the controller is selection version 4, whose
/// dwell stops at its ceiling (`stale_after`, 64).
pub const WIDTH_POLICY_VERSION: u32 = 2;

/// SV-8's tuning, as its own tests state it (`om-regulator/tests/selection.rs`).
pub const WIDTH_HYSTERESIS: u16 = 50;
/// See [`WIDTH_HYSTERESIS`].
pub const WIDTH_COOLDOWN: u32 = 16;
/// See [`WIDTH_HYSTERESIS`].
pub const WIDTH_STALE_AFTER: u32 = 64;
/// See [`WIDTH_HYSTERESIS`].
pub const WIDTH_WINDOW: u16 = 8;
/// The controller's rng seed (no exploration, so it draws nothing).
pub const WIDTH_RNG_SEED: u64 = 1;

/// What the width policy states before the wrapped policy's rules.
pub const WIDTH_OWN_RULES: &str = "\
width: the most sequences that may run and be in one step, asked once per step request before admission; \
it is SV-8's selection controller (om-regulator selection version 4, width vocabulary, dwell ceiling max(stale_after, cool-down)) over the candidates 1, 2, 4, ... below max_running and max_running, \
tuning hysteresis 50/1000, cool-down 16, stale after 64, window 8, exploration none, rng seed 1, no seed costs; \
a candidate's cost is a measured step's logged encode_ns over its rows, in nanoseconds per row, recorded against the width the controller last answered when the step was planned under it, one per answer; \
until a step is measured the answer stays; \
every other point is the wrapped policy's, whose rules are: ";

/// The rules of the width policy over a wrapped policy with `inner` rules.
pub fn width_rules(inner: &str) -> String {
    format!("{WIDTH_OWN_RULES}{inner}")
}

/// The candidate widths for `max_running`: the powers of two below it, then
/// it.
pub fn width_candidates(max_running: u32) -> Vec<u32> {
    let mut out: Vec<u32> = std::iter::successors(Some(1u32), |w| w.checked_mul(2))
        .take_while(|&w| w < max_running)
        .collect();
    out.push(max_running.max(1));
    out
}

fn interned_rules(inner: &'static str) -> &'static str {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    static TEXTS: OnceLock<Mutex<BTreeMap<&'static str, &'static str>>> = OnceLock::new();
    let mut texts = TEXTS
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    texts
        .entry(inner)
        .or_insert_with(|| Box::leak(width_rules(inner).into_boxed_str()))
}

struct State {
    controller: Controller,
    /// The width answered and not yet measured.
    pending: Option<u32>,
    /// The width in force.
    answer: u32,
}

/// The width policy: a wrapped policy plus SV-8's controller at the width
/// point. See the module text.
pub struct WidthPolicy {
    inner: Box<dyn Policy>,
    rules: &'static str,
    state: RefCell<State>,
    shared: Rc<RefCell<Shared>>,
}

impl WidthPolicy {
    /// Wraps `inner` for a run of `max_running` under regulator policy
    /// `reg` (the controller's ledger names its digest).
    pub(crate) fn over(
        inner: Box<dyn Policy>,
        reg: &RegPolicy,
        max_running: u32,
        shared: Rc<RefCell<Shared>>,
    ) -> Result<WidthPolicy, OmError> {
        let tuning = Tuning::new(
            ExplorationShare::NONE,
            WIDTH_HYSTERESIS,
            WIDTH_COOLDOWN,
            WIDTH_STALE_AFTER,
            WIDTH_WINDOW,
        )?;
        let controller =
            Controller::new_widths(reg, &width_candidates(max_running), tuning, WIDTH_RNG_SEED)?;
        // `Policy::rules` answers a `&'static str`: the text is built once
        // per distinct wrapped text and kept for the process.
        let rules = interned_rules(inner.rules());
        Ok(WidthPolicy {
            inner,
            rules,
            state: RefCell::new(State {
                controller,
                pending: None,
                answer: max_running.max(1),
            }),
            shared,
        })
    }

    /// The controller's ledger so far (its header and receipts).
    pub fn ledger(&self) -> om_regulator::selection::SelectionLedger {
        self.state.borrow().controller.ledger().clone()
    }

    fn answer(&self, view: &WidthView<'_>) -> Result<u32, OmError> {
        self.state.borrow_mut().answer(view.observed)
    }
}

impl State {
    /// Records each observation made under the pending answer (one per
    /// answer), then decides the next when none is pending.
    fn answer(&mut self, observed: &[WidthObservation]) -> Result<u32, OmError> {
        for o in observed {
            if self.pending == Some(o.plan_width) {
                self.controller.record(o.ns_per_row)?;
                self.pending = None;
            }
        }
        if self.pending.is_none() {
            let step = self.controller.step();
            let d = self.controller.decide(step)?;
            let w = u32::from(d.variant.0);
            self.pending = Some(w);
            self.answer = w;
        }
        Ok(self.answer)
    }
}

impl Policy for WidthPolicy {
    fn id(&self) -> PolicyId {
        PolicyId {
            name: WIDTH_POLICY_NAME,
            version: WIDTH_POLICY_VERSION,
        }
    }

    fn rules(&self) -> &'static str {
        self.rules
    }

    fn width(&self, view: &WidthView<'_>) -> Option<u32> {
        match self.answer(view) {
            Ok(w) => Some(w),
            Err(e) => {
                let mut sh = self.shared.borrow_mut();
                sh.fault = Some(match sh.fault.take() {
                    None => e,
                    Some(first) => OmError::Refused(format!("{first}; then: {e}")),
                });
                Some(view.max_running)
            }
        }
    }

    fn admission(&self, view: &AdmissionView) -> om_sched::policy::Admission {
        self.inner.admission(view)
    }

    fn admission_order(&self, view: &WaitingView<'_>) -> Option<Vec<usize>> {
        self.inner.admission_order(view)
    }

    fn take_order(&self, view: &TakeOrderView<'_>) -> Option<Vec<usize>> {
        self.inner.take_order(view)
    }

    fn admission_preempt(&self, view: &AdmissionPreemptView<'_>) -> Option<usize> {
        self.inner.admission_preempt(view)
    }

    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        self.inner.evict(view)
    }

    fn take(&self, view: &SeqView) -> Take {
        self.inner.take(view)
    }

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        self.inner.preempt(view)
    }

    fn shrink(&self, view: &ShrinkView) -> Option<u32> {
        self.inner.shrink(view)
    }

    fn settled(&self, outcome: &Settled) {
        self.inner.settled(outcome)
    }

    fn draft_rules(&self) -> Option<String> {
        self.inner.draft_rules()
    }

    fn draft(&self, view: &DraftView<'_>) -> Vec<u32> {
        self.inner.draft(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_are_powers_of_two_then_max_running() {
        assert_eq!(width_candidates(1), vec![1]);
        assert_eq!(width_candidates(4), vec![1, 2, 4]);
        assert_eq!(width_candidates(6), vec![1, 2, 4, 6]);
        assert_eq!(width_candidates(3), vec![1, 2, 3]);
    }

    fn state(max_running: u32) -> State {
        let reg = crate::config::regulator_policy(
            om_ir::regulator::Mode::Off,
            max_running,
            crate::config::unit_weights().unwrap(),
        )
        .unwrap();
        let tuning = Tuning::new(
            ExplorationShare::NONE,
            WIDTH_HYSTERESIS,
            WIDTH_COOLDOWN,
            WIDTH_STALE_AFTER,
            WIDTH_WINDOW,
        )
        .unwrap();
        State {
            controller: Controller::new_widths(
                &reg,
                &width_candidates(max_running),
                tuning,
                WIDTH_RNG_SEED,
            )
            .unwrap(),
            pending: None,
            answer: max_running,
        }
    }

    fn seen(plan_width: u32, ns_per_row: u64) -> WidthObservation {
        WidthObservation {
            plan_width,
            rows: 1,
            ns_per_row,
        }
    }

    /// A step planned under another width than the pending answer (one
    /// planned ahead, before the answer changed) is not the answer's cost:
    /// it is passed over, and the answer stays until its own step is seen.
    #[test]
    fn only_a_step_planned_under_the_pending_answer_is_its_cost() {
        let mut st = state(4);
        let first = st.answer(&[]).unwrap();
        let other = if first == 1 { 2 } else { 1 };
        assert_eq!(st.answer(&[seen(other, 10)]).unwrap(), first);
        assert!(st.controller.ledger().receipts().is_empty());
        let next = st.answer(&[seen(first, 10)]).unwrap();
        assert_eq!(st.controller.ledger().receipts().len(), 1);
        assert_eq!(st.pending, Some(next));
        // One per answer: a second step under the same answer is not
        // recorded twice.
        let _ = st.answer(&[seen(next, 10), seen(next, 11)]).unwrap();
        assert_eq!(st.controller.ledger().receipts().len(), 2);
    }

    /// A refusal of the controller is not swallowed: the width point answers
    /// `max_running` and the refusal is the run's fault (the pipeline stops
    /// the driver after the input), the first kept first. Here the refusal
    /// is a cost above the largest the ledger holds (`MAX_COST`), which the
    /// core's `u64` cost can carry.
    #[test]
    fn a_controller_refusal_is_the_runs_fault() {
        use om_regulator::selection::MAX_COST;
        let reg = crate::config::regulator_policy(
            om_ir::regulator::Mode::Off,
            4,
            crate::config::unit_weights().unwrap(),
        )
        .unwrap();
        let shared = Rc::new(RefCell::new(Shared {
            reg: crate::policy::RegSide::live(reg),
            know: crate::policy::Knowledge::new(),
            fault: None,
            backend: om_ir::substrate::Backend::Reference,
            lane: None,
        }));
        let p = WidthPolicy::over(
            Box::new(om_sched::policy::FcfsLazyLru),
            &reg,
            4,
            Rc::clone(&shared),
        )
        .unwrap();
        fn view(observed: &[WidthObservation]) -> WidthView<'_> {
            WidthView {
                max_running: 4,
                running: 0,
                waiting: 0,
                table: &[],
                observed,
            }
        }
        let too_big_at = |plan_width| {
            [WidthObservation {
                plan_width,
                rows: 1,
                ns_per_row: MAX_COST + 1,
            }]
        };
        let first = p.width(&view(&[])).unwrap();
        assert!(shared.borrow().fault.is_none());
        let too_big = too_big_at(first);
        assert_eq!(p.width(&view(&too_big)), Some(4));
        let fault = shared.borrow().fault.as_ref().map(ToString::to_string);
        let fault = fault.expect("the refusal is the run's fault");
        assert!(
            fault.contains("selection.controller.record"),
            "the fault names the controller's refusal: {fault}"
        );
        // A second refusal in the same input is kept after the first.
        assert_eq!(p.width(&view(&too_big)), Some(4));
        let fault = shared.borrow().fault.as_ref().map(ToString::to_string);
        assert!(fault.unwrap().contains("; then: "));
    }
}
