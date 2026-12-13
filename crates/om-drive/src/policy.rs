//! The scheduler's policy with the regulator attached at its four decision
//! points.
//!
//! [`RegulatedPolicy`] implements [`om_sched::Policy`] by asking the default
//! policy, `fcfs-lazy-lru`, first. Its answer is the default option of every
//! decision handed to the regulator. In `Off` and `Shadow` mode the answer
//! the scheduler gets is that default, so the scheduler's decision log is
//! byte for byte the one an unregulated run writes; the policy then reports
//! the default policy's own name, version and rules, so the policy digest in
//! every receipt is the default's. In `Acting` mode the regulator's choice is
//! the answer, and the policy reports a name and rules of its own.
//!
//! # The options at each point, and what each cost term is
//!
//! A decision is asked only when it offers at least two options (one option
//! is no decision) and only after the engine has produced one timeline: every
//! `expected_micros` below is `measured executor nanoseconds per query token
//! so far, times the option's tokens, divided by 1000`, and before the first
//! step that figure does not exist. The regulator's cost has no "absent"
//! value, so before the first step nothing is asked and the default is
//! returned, unrecorded; a number nobody measured is never written.
//!
//! | Point | Subject | Options (the default first) | tokens | micros | pages | predicted error |
//! |---|---|---|---|---|---|---|
//! | admission (`Admit{requests}`) | stream: the front request | `Admit{1}`; `Admit{0}` (hold) only when the default is to admit and a sequence is running, so a hold always has progress behind it | known tokens of the request beyond its prefix hit (`Admit{1}`); 0 (`Admit{0}`: it runs no work this step) | measured rate times tokens | `pages_needed` of the view | 0 |
//! | take (`StepBudget{tokens}`) | stream: the sequence | `q`, `q/2`, `1` (distinct, at least 1) for a prefill of a non-recurrent, unaligned sequence; a decode, a skip, a recurrent or aligned prefill has one option and is not asked | the option's `q` | measured rate times `q` | pages the sequence would draw beyond those it holds | 0 |
//! | evict (`Pages{keep, spill}`) | engine | `k = ask`, `ask/2`, `1` victims (the first `k` of the default's LRU order; distinct, at least 1). The core asks again until the need is met, so a smaller `k` changes the rounds, not the total, and cannot starve the caller | 0 (evicting runs no engine work) | 0 (same) | `k` | 0 |
//! | preempt (`Pages{keep, spill}`) | stream: the sequence that needs pages | one option per distinct victim (`spill` = the victim's pages, `keep` = the others'); two victims holding equally many pages give one option and the default's victim represents it; "preempt nobody" is never offered, the core would starve | the victim's known tokens (prompt plus generated: the most a recompute can cost; a prefix hit would lower it and is unknown) | measured rate times tokens | the victim's pages | 0 |
//!
//! `predicted_error` is 0 everywhere: no predictor of surprise exists in this
//! driver, so the surprise term is 0 for every option and cannot rank them
//! (the regulator's weight of it is a policy parameter and has no effect
//! here). Under the regulator's cost-only free energy the option with the
//! fewest tokens, then the fewest pages, wins; ties go to the default, which
//! is first.
//!
//! # Purity
//!
//! `om_sched::Policy` asks for a pure function of the view. In `Off` and
//! `Shadow` this one is: the answer is the default policy's. In `Acting` the
//! answer is a function of the view and of the regulator's log so far; a
//! replay must supply that log, and [`crate::run::verify_run`] does.

use om_ir::regulator::{
    Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, SeqId, Subject, Q32_31,
};
use om_ir::OmError;
use om_regulator::operator::pooled_key;
use om_regulator::{Receipt, Regulator, RegulatorLog};
use om_sched::abi::pages_needed;
use om_sched::policy::{
    Admission, AdmissionView, EvictionView, PolicyId, PreemptView, SeqView, Take, Victim,
};
use om_sched::{FcfsLazyLru, Policy};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

pub(crate) fn refuse(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// The name an acting regulated policy reports.
pub const ACTING_POLICY_NAME: &str = "fcfs-lazy-lru+regulated";
/// The version an acting regulated policy reports.
pub const ACTING_POLICY_VERSION: u32 = 1;

const ACTING_RULES: &str = "\
the default policy fcfs-lazy-lru asks first and its answer is the default option of every decision; \
once the engine has produced one timeline, a decision with two or more options is handed to the regulator and the regulator's choice is the answer; \
admission: admit or hold the front request (hold only while a sequence is running); \
take: q, q/2 or 1 query tokens for a prefill of a non-recurrent, unaligned sequence; \
evict: all, half or one of the victims the default chose, in its order; \
preempt: any other running sequence, one option per distinct page count; \
costs: tokens, pages and measured microseconds only, predicted error 0; ties go to the default";

/// What the driver knows and the policy reads. Updated only by the pipeline,
/// from inputs it has applied and from the engine's reports.
pub(crate) struct Knowledge {
    /// Steps the engine completed with every sequence OK and a timeline.
    pub steps_ok: u64,
    wall_ns: u128,
    tokens: u128,
    /// Prompt tokens plus tokens generated so far, per live request.
    pub known_len: BTreeMap<u64, u32>,
}

impl Knowledge {
    pub fn new() -> Knowledge {
        Knowledge {
            steps_ok: 0,
            wall_ns: 0,
            tokens: 0,
            known_len: BTreeMap::new(),
        }
    }

    /// Records one engine timeline of `tokens` query tokens.
    pub fn measure(&mut self, wall_ns: u64, tokens: u64) {
        self.steps_ok += 1;
        self.wall_ns += u128::from(wall_ns);
        self.tokens += u128::from(tokens);
    }

    /// Whether a measured rate exists.
    pub fn measured(&self) -> bool {
        self.steps_ok > 0 && self.tokens > 0
    }

    /// Measured microseconds for `tokens` query tokens: nanoseconds per
    /// token so far, times `tokens`, floor-divided by 1000.
    pub fn micros(&self, tokens: u64) -> u64 {
        if self.tokens == 0 {
            return 0;
        }
        let v = u128::from(tokens) * self.wall_ns / self.tokens / 1000;
        u64::try_from(v).unwrap_or(u64::MAX)
    }

    fn len_of(&self, request: u64) -> Result<u32, OmError> {
        self.known_len.get(&request).copied().ok_or_else(|| {
            refuse(
                "drive.policy",
                "the policy was asked about a request the driver does not know",
                format!("request={request}"),
            )
        })
    }
}

/// The regulator, live (events are appended to its log) or in replay (every
/// event must reproduce the receipt at the same place of a logged tape).
pub(crate) enum RegSide {
    Live {
        reg: Regulator,
        log: RegulatorLog,
    },
    Replay {
        reg: Regulator,
        tape: Vec<Receipt>,
        at: usize,
    },
}

fn mismatch(at: usize, what: &str, detail: impl std::fmt::Display) -> OmError {
    refuse(
        "drive.replay",
        &format!("the regulator log disagrees with the replay: {what}"),
        format!("receipt={at}, {detail}"),
    )
}

impl RegSide {
    pub fn live(policy: om_ir::regulator::Policy) -> RegSide {
        RegSide::Live {
            reg: Regulator::new(policy),
            log: RegulatorLog::new(policy),
        }
    }

    pub fn replaying(log: &RegulatorLog) -> RegSide {
        RegSide::Replay {
            reg: Regulator::new(*log.policy()),
            tape: log.receipts().to_vec(),
            at: 0,
        }
    }

    pub fn mode(&self) -> Mode {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => reg.policy().mode(),
        }
    }

    pub fn live_entries(&self) -> usize {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => reg.live_entries(),
        }
    }

    /// Runs one event. Live, its receipt is appended; replaying, it must be
    /// the receipt of the tape at the same place.
    pub fn event(
        &mut self,
        run: impl FnOnce(&mut Regulator) -> Result<Receipt, OmError>,
    ) -> Result<(), OmError> {
        match self {
            RegSide::Live { reg, log } => {
                let receipt = run(reg)?;
                log.append(receipt)
            }
            RegSide::Replay { reg, tape, at } => {
                let receipt = run(reg)?;
                let Some(logged) = tape.get(*at) else {
                    return Err(mismatch(
                        *at,
                        "the log ends before the replay does",
                        format!("logged={}", tape.len()),
                    ));
                };
                if logged.digest() != receipt.digest() {
                    return Err(mismatch(
                        *at,
                        "an event does not reproduce",
                        format!("logged={}, replayed={}", logged.digest(), receipt.digest()),
                    ));
                }
                *at += 1;
                Ok(())
            }
        }
    }

    /// Asks the regulator. `options` are `(action, cost)`, the default first.
    /// Returns the index of the chosen option. Replaying, the costs are the
    /// logged decision's (measured microseconds do not reproduce), the actions
    /// and the subject are the replay's own and must match the logged ones.
    pub fn decide(
        &mut self,
        subject: Subject,
        point: DecisionPoint,
        options: &[(PlanAction, PlanCost)],
    ) -> Result<usize, OmError> {
        let build = |costs: &[(PlanAction, PlanCost)]| -> Result<Decision, OmError> {
            let opts = costs
                .iter()
                .map(|(a, c)| PlanOption::new(*a, *c))
                .collect::<Result<Vec<_>, _>>()?;
            Decision::new(point, &opts, 0)
        };
        match self {
            RegSide::Live { reg, log } => {
                let decision = build(options)?;
                let decided = reg.decide(subject, &decision)?;
                if let Some(receipt) = decided.receipt {
                    log.append(receipt)?;
                }
                Ok(decided.verdict.chosen())
            }
            RegSide::Replay { reg, tape, at } => {
                if reg.policy().mode() == Mode::Off {
                    let decided = reg.decide(subject, &build(options)?)?;
                    return Ok(decided.verdict.chosen());
                }
                let Some(logged) = tape.get(*at) else {
                    return Err(mismatch(
                        *at,
                        "the log ends before a decision the replay asks",
                        format!("logged={}", tape.len()),
                    ));
                };
                let om_ir::regulator::EventBody::Decide(body) = &logged.body().event else {
                    return Err(mismatch(
                        *at,
                        "the replay asks a decision where the log has another event",
                        format!("logged_kind={:?}", logged.body().event.kind()),
                    ));
                };
                let theirs = body.decision().options();
                if theirs.len() != options.len() {
                    return Err(mismatch(
                        *at,
                        "a decision has another number of options",
                        format!("logged={}, replayed={}", theirs.len(), options.len()),
                    ));
                }
                let mut costs = Vec::with_capacity(options.len());
                for (i, (action, _)) in options.iter().enumerate() {
                    let Some(o) = theirs.iter().find(|o| o.action() == *action) else {
                        return Err(mismatch(
                            *at,
                            "an option of the replay is not in the logged decision",
                            format!("option={i}, action={action:?}"),
                        ));
                    };
                    costs.push((*action, o.cost()));
                }
                let decided = reg.decide(subject, &build(&costs)?)?;
                let Some(receipt) = decided.receipt else {
                    return Err(mismatch(
                        *at,
                        "the replay wrote no receipt for a logged decision",
                        "mode=Off",
                    ));
                };
                if receipt.digest() != logged.digest() {
                    return Err(mismatch(
                        *at,
                        "a decision does not reproduce",
                        format!("logged={}, replayed={}", logged.digest(), receipt.digest()),
                    ));
                }
                *at += 1;
                Ok(decided.verdict.chosen())
            }
        }
    }

    /// Replaying: whether every logged receipt was consumed.
    pub fn replay_position(&self) -> Option<(usize, usize)> {
        match self {
            RegSide::Replay { tape, at, .. } => Some((*at, tape.len())),
            RegSide::Live { .. } => None,
        }
    }
}

/// What the policy and the pipeline share.
pub(crate) struct Shared {
    pub reg: RegSide,
    pub know: Knowledge,
    /// The errors the policy methods met during one input, the first first. A
    /// policy cannot return one; it stores it, answers with the default, and
    /// the pipeline stops the driver after the input.
    pub fault: Option<OmError>,
}

/// The default policy with the regulator attached. See the module
/// documentation.
pub(crate) struct RegulatedPolicy {
    shared: Rc<RefCell<Shared>>,
    mode: Mode,
    inner: FcfsLazyLru,
}

impl RegulatedPolicy {
    pub fn new(shared: Rc<RefCell<Shared>>, mode: Mode) -> RegulatedPolicy {
        RegulatedPolicy {
            shared,
            mode,
            inner: FcfsLazyLru,
        }
    }

    fn settle<T>(&self, default: T, asked: Result<T, OmError>) -> T {
        match asked {
            Ok(answer) => answer,
            Err(e) => {
                let mut sh = self.shared.borrow_mut();
                sh.fault = Some(match sh.fault.take() {
                    None => e,
                    // A second error in the same input is kept with the first.
                    Some(first) => OmError::Refused(format!("{first}; then: {e}")),
                });
                default
            }
        }
    }
}

fn pooled(seq: u64) -> Subject {
    Subject::Stream {
        seq: SeqId(seq),
        key: pooled_key(),
    }
}

fn cost(tokens: u64, micros: u64, pages: u32) -> PlanCost {
    PlanCost {
        expected_tokens: tokens,
        expected_micros: micros,
        pages,
        predicted_error: Q32_31::ZERO,
    }
}

impl Policy for RegulatedPolicy {
    fn id(&self) -> PolicyId {
        if self.mode == Mode::Acting {
            PolicyId {
                name: ACTING_POLICY_NAME,
                version: ACTING_POLICY_VERSION,
            }
        } else {
            self.inner.id()
        }
    }

    fn rules(&self) -> &'static str {
        if self.mode == Mode::Acting {
            ACTING_RULES
        } else {
            self.inner.rules()
        }
    }

    fn admission(&self, view: &AdmissionView) -> Admission {
        let default = self.inner.admission(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            if !sh.know.measured() || default != Admission::Admit || view.running == 0 {
                return Ok(default);
            }
            let tokens = u64::from(
                sh.know
                    .len_of(view.request)?
                    .saturating_sub(view.hit_tokens),
            );
            let admit = (
                PlanAction::Admit { requests: 1 },
                cost(tokens, sh.know.micros(tokens), view.pages_needed),
            );
            let hold = (PlanAction::Admit { requests: 0 }, cost(0, 0, 0));
            let chosen = sh.reg.decide(
                pooled(view.request),
                DecisionPoint::Admission,
                &[admit, hold],
            )?;
            Ok(if chosen == 0 {
                Admission::Admit
            } else {
                Admission::Hold
            })
        })();
        self.settle(default, asked)
    }

    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        let default = self.inner.evict(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            let k = default.len();
            if !sh.know.measured() || k < 2 {
                return Ok(default.clone());
            }
            let mut counts = vec![k];
            for c in [k / 2, 1] {
                if c >= 1 && !counts.contains(&c) {
                    counts.push(c);
                }
            }
            let options: Vec<(PlanAction, PlanCost)> = counts
                .iter()
                .map(|&c| {
                    (
                        PlanAction::Pages {
                            keep: (view.candidates.len() - c) as u32,
                            spill: c as u32,
                        },
                        cost(0, 0, c as u32),
                    )
                })
                .collect();
            let chosen = sh
                .reg
                .decide(Subject::Engine, DecisionPoint::PageResidency, &options)?;
            Ok(default[..counts[chosen]].to_vec())
        })();
        self.settle(default.clone(), asked)
    }

    fn take(&self, view: &SeqView) -> Take {
        let default = self.inner.take(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            let Take::Query(q) = default else {
                return Ok(default);
            };
            if !sh.know.measured()
                || view.phase != om_sched::policy::Phase::Prefill
                || view.recurrent
                || view.align
            {
                return Ok(default);
            }
            let mut qs = vec![q];
            for c in [q / 2, 1] {
                if c >= 1 && !qs.contains(&c) {
                    qs.push(c);
                }
            }
            if qs.len() < 2 {
                return Ok(default);
            }
            let held = pages_needed(view.computed, 0, view.page_tokens);
            let options: Vec<(PlanAction, PlanCost)> = qs
                .iter()
                .map(|&c| {
                    let pages =
                        pages_needed(view.computed, c, view.page_tokens).saturating_sub(held);
                    (
                        PlanAction::StepBudget { tokens: c },
                        cost(u64::from(c), sh.know.micros(u64::from(c)), pages),
                    )
                })
                .collect();
            let chosen = sh
                .reg
                .decide(pooled(view.seq_id), DecisionPoint::StepBudget, &options)?;
            Ok(Take::Query(qs[chosen]))
        })();
        self.settle(default, asked)
    }

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        let default = self.inner.preempt(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            let Some(d) = default else {
                return Ok(default);
            };
            if !sh.know.measured() || view.candidates.len() < 2 {
                return Ok(default);
            }
            let total: u32 = view
                .candidates
                .iter()
                .fold(0u32, |a, c| a.saturating_add(c.pages_held));
            let action_of = |i: usize| PlanAction::Pages {
                keep: total - view.candidates[i].pages_held,
                spill: view.candidates[i].pages_held,
            };
            // One option per distinct action; the default's candidate
            // represents its own action, else the first candidate with it.
            let mut reps: Vec<usize> = vec![d];
            for i in 0..view.candidates.len() {
                let a = action_of(i);
                if reps.iter().any(|&r| action_of(r) == a) {
                    continue;
                }
                reps.push(i);
            }
            if reps.len() < 2 {
                return Ok(default);
            }
            let mut options = Vec::with_capacity(reps.len());
            for &i in &reps {
                let c = &view.candidates[i];
                let tokens = u64::from(sh.know.len_of(c.seq_id)?);
                options.push((
                    action_of(i),
                    cost(tokens, sh.know.micros(tokens), c.pages_held),
                ));
            }
            let chosen =
                sh.reg
                    .decide(pooled(view.growing), DecisionPoint::PageResidency, &options)?;
            Ok(Some(reps[chosen]))
        })();
        self.settle(default, asked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{regulator_policy, unit_weights};

    fn policy() -> (RegulatedPolicy, Rc<RefCell<Shared>>) {
        let reg =
            RegSide::live(regulator_policy(Mode::Shadow, 2, unit_weights().unwrap()).unwrap());
        let mut know = Knowledge::new();
        know.measure(1_000_000, 100);
        let shared = Rc::new(RefCell::new(Shared {
            reg,
            know,
            fault: None,
        }));
        (
            RegulatedPolicy::new(Rc::clone(&shared), Mode::Shadow),
            shared,
        )
    }

    fn view(request: u64) -> AdmissionView {
        AdmissionView {
            request,
            pages_needed: 1,
            pages_free: 8,
            snapshots_needed: 0,
            snapshots_free: 0,
            hit_tokens: 0,
            running: 1,
            max_running: 2,
        }
    }

    // Audit F18: a policy cannot return an error, so it stores one. A second
    // error met during the same input used to be dropped; both are kept, in
    // the order they happened, and the answer is the default each time.
    #[test]
    fn every_error_a_policy_meets_during_an_input_is_kept_in_order() {
        let (p, shared) = policy();
        // The driver knows no request 5 or 6: asking about them is an error.
        assert_eq!(p.admission(&view(5)), Admission::Admit);
        let first = shared.borrow().fault.clone().unwrap().to_string();
        assert!(first.contains("request=5"), "{first}");
        assert_eq!(p.admission(&view(6)), Admission::Admit);
        let both = shared.borrow().fault.clone().unwrap().to_string();
        assert!(both.starts_with(&first), "the first stays first: {both}");
        assert!(both.contains("; then: "), "{both}");
        assert!(both.contains("request=6"), "{both}");
        // A third.
        assert_eq!(p.admission(&view(7)), Admission::Admit);
        let all = shared.borrow().fault.clone().unwrap().to_string();
        assert!(
            all.contains("request=5") && all.contains("request=6") && all.contains("request=7")
        );
        // A request the driver knows is no error and leaves the fault as it was.
        shared.borrow_mut().know.known_len.insert(8, 10);
        assert_eq!(p.admission(&view(8)), Admission::Admit);
        assert_eq!(shared.borrow().fault.clone().unwrap().to_string(), all);
    }
}
