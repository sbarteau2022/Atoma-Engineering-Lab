//! The scheduler's policy with the regulator attached at its four decision
//! points.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! `RegulatedPolicy` implements [`om_sched::Policy`] by asking the default
//! policy, `fcfs-lazy-lru`, first. Its answer is the default option of every
//! decision handed to the regulator. In `Off` and `Shadow` mode the answer
//! the scheduler gets is that default, so the scheduler's decision log is
//! byte for byte the one an unregulated run writes; the policy then reports
//! the default policy's own name, version and rules, so the policy digest in
//! every receipt is the default's. In `Acting` mode the regulator's choice is
//! the answer, and the policy reports a name and rules of its own.
//!
//! # Acting only on lossless options (G-REG-5, packet T-A)
//!
//! In `Acting`, before the regulator is asked at any point, every option of
//! the decision, the default included, must be in its point's lossless set
//! on the executor the run uses ([`om_regulator::ir::regulator::acting_lossless`]):
//! the [`om_regulator::ir::regulator::ForwardPolicy`] sets
//! ([`om_regulator::ir::regulator::ForwardPolicy::speculation_on`]) for a
//! speculation option,
//! [`om_regulator::ir::regulator::ScheduleField::lossless`] for the three
//! scheduler points. Then the regulator's choice is taken, and whichever it is, the
//! bytes of every reply are the default's. When an option is outside, the
//! decision is refused by name (the point, the option, the field and the
//! open fact) and the driver stops after the input; no option outside a set
//! is ever handed to the regulator in `Acting`. `Off` and `Shadow` return the
//! default and are not gated. On the reference executor the scheduler points
//! act; on MLX their sets are the default alone and acting there is refused.
//! A speculation set with a draft is refused on MLX, where every draft is
//! outside the `draft` set; on the reference executor drafts of up to 16
//! tokens with no lane are inside its sets and pass the gate.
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
//! | admission (`Admit{requests}`) | stream: the front request | `Admit{1}`; `Admit{0}` (hold) only when the default is to admit and a sequence is running, so a hold always has progress behind it | known tokens of the request beyond its prefix hit, for both; `Admit{1}` adds `page_tokens` times the pages by which the running requests and this one, each at its bound (or its predicted length, with length history), exceed the pool | measured rate times tokens | `pages_needed` of the view | 0 |
//! | take (`StepBudget{tokens}`) | stream: the sequence | `q`, `q/2`, `1` (distinct, at least 1) for a prefill of a non-recurrent, unaligned sequence; a decode, a skip, a recurrent or aligned prefill has one option and is not asked | the prefill's pending tokens, the same for every option, so they tie and the default stands | measured rate times tokens | pages the pending tokens would draw beyond those held, the same for every option | 0 |
//! | evict (`Pages{keep, spill}`) | engine | `k = ask`, `ask/2`, `1` victims (the first `k` of the default's LRU order; distinct, at least 1). The core asks again until the need is met, so a smaller `k` changes the rounds, not the total, and cannot starve the caller | 0 (evicting runs no engine work) | 0 (same) | the pages wanted (`ask`), the same for every option, so they tie and the default stands | 0 |
//! | preempt (`Pages{keep, spill}`; not asked in `Acting`, where the default's victim stands) | stream: the sequence that needs pages | one option per distinct victim (`spill` = the victim's pages, `keep` = the others'); two victims holding equally many pages give one option and the default's victim represents it; "preempt nobody" is never offered, the core would starve | the victim's known tokens (prompt plus generated: the most a recompute can cost; a prefix hit would lower it and is unknown) | measured rate times tokens | the victim's pages | 0 |
//!
//! # Over `fcfs-reuse` (packet SC-1)
//!
//! With `DriveConfig::sched_policy` = `FcfsReuse` the policy asked first is
//! `om_sched::policy::FcfsReuse`, not `fcfs-lazy-lru`; Off and Shadow report
//! its name, rules and digest and answer as it does, so their scheduler log
//! is byte for byte an unregulated `fcfs-reuse` run's. Acting reports
//! [`REUSE_ACTING_POLICY_NAME`] and `REUSE_ACTING_RULES`. Admission and
//! take are asked as above. At preempt the options are `fcfs-reuse`'s
//! victim (option 0) and `fcfs-lazy-lru`'s (option 1, when it is another
//! sequence holding another number of pages and is not protected, or every
//! candidate is protected), each
//! priced at its expected loss (`om_sched::policy::expected_loss`), so the
//! free energy ranks by the reuse rule's own figure and the two agree.
//! At evict (packets SC-1b and SC-1c, `fcfs-reuse+regulated` version 3)
//! the options are the `k` victims of up to three orders: Laplace's rule,
//! `fcfs-reuse`'s own (option 0, `PlanAction::Evict { rule: LaplaceOrder,
//! count: k }`); the calibrated cells (`rule: ReuseOrder`,
//! `FcfsReuse::rank_cells`, read from `EvictionView::calibration`); and
//! `fcfs-lazy-lru`'s (`rule: DefaultOrder`), each offered only when it is
//! another set of pages than every option before it; the rule in the action
//! is what makes them distinct actions. Every option is priced with one
//! predictor `P`, the one the regulator selects by surprise
//! ([`om_regulator::regulator::Regulator::selected_predictor`]): fewer zero
//! probabilities, then the lesser sum of finite surprises, ties and the
//! start to Laplace's rule. The price is the expected recompute tokens, the
//! sum over its victims of `P x page_tokens`, each `P` floored to Q32.31
//! and the sum rounded half up to whole tokens; at the measured
//! microseconds of those tokens; at `k` pages; and with `predicted_error`
//! the sum over its victims of the binary entropy of `P` in Q32.31 nats
//! ([`om_regulator::regulator::expected_outcome_surprise`]). That is the
//! one place this driver sets `predicted_error`: the regulator reads it as
//! expected surprise (`free_energy.rs`, `surprise = w.surprise x
//! predicted_error`), and the entropy is exactly the expected surprise of
//! the outcome the ledger will score for those victims. Every eviction the
//! core settles ([`om_sched::Policy::settled`]) is written to the
//! regulator's log as a Scored receipt, in every mode: what happened, and
//! for each predictor its `P` and `-ln p` of what happened. LRU is not a
//! candidate predictor: its order states no probability. Over
//! `fcfs-lazy-lru` nothing is scored and its logs are unchanged. The shrink
//! is `fcfs-reuse`'s and is not asked.
//!
//! Elsewhere `predicted_error` is 0: no predictor of surprise exists at the
//! other points, so the surprise term is 0 for every option there and
//! cannot rank them. Under the regulator's cost-only free energy the option with the
//! fewest tokens, then the fewest pages, wins; ties go to the default, which
//! is first.
//!
//! # Over `fcfs-lane` (packet SC-2)
//!
//! With `DriveConfig::sched_policy` = `FcfsLane` the policy asked first is
//! `om_sched::FcfsLane`. Off and Shadow report its name, rules and digest
//! and answer as it does, so their scheduler log is byte for byte an
//! unregulated `fcfs-lane` run's (tested in `tests/sc2_admission.rs`).
//! Acting reports [`LANE_ACTING_POLICY_NAME`] and [`lane_acting_rules`]:
//! the admission order (window, class order, barrier) and the re-admission
//! guard are `fcfs-lane`'s and are never handed to the regulator, and so
//! (packet SC-2b, `fcfs-lane` version 2, this policy version 2) are its
//! take order and its admission preemption; the
//! admission rule is asked as above for each request the order names (the
//! same two lossless options, the same cost terms); evict, settle and
//! shrink are as over `fcfs-reuse`; at preempt option 0 is `fcfs-lane`'s
//! victim and option 1 (`fcfs-lazy-lru`'s) is offered only when it is of
//! option 0's class, so the regulator cannot undo the class order. No cost
//! term is added.
//!
//! # Purity
//!
//! `om_sched::Policy` asks for a pure function of the view. In `Off` and
//! `Shadow` this one is: the answer is the default policy's. In `Acting` the
//! answer is a function of the view and of the regulator's log so far; a
//! replay must supply that log, and [`crate::run::verify_run`] does.
//!
//! # Speculation
//!
//! How far to speculate is not a method of [`om_sched::Policy`]. Prefill
//! steps are not enumerated as decode steps (`ForwardRecordClass::Prefill`).
//! At each decode step the driver asks
//! [`om_intel::speculation::speculation_options`]; a verify step, whose
//! drafts the draft lane ([`crate::lane`]) already chose, is offered as that
//! one action instead. Off writes no record. A
//! failure of `describe`, the accelerator probe (including `H-ACCEL-01`
//! when no probe exists: "not looked" is not recorded as "none"), the
//! model facts, or `speculation_options` is recorded as
//! `ForwardRecordClass::Refused` with its cause (and hole when one applies),
//! count zero, and a zero digest. One offered option is
//! [`ForwardClass::NoChoice`] (`count` 1, both answers absent). A set larger
//! than `MAX_OPTIONS` (such as 17: 16 drafts and the default) is
//! [`ForwardClass::TooManyToAsk`] with its count and digest and absent
//! answers, not `NoChoice`. Shadow, once a measurement exists and the set
//! has `2..=MAX_OPTIONS` options, hands them to the regulator as a
//! [`Decision`], records the proposal beside the default index, and does not
//! change the plan. Acting with two or more options is gated as above before
//! the engine runs. On MLX every draft is outside the `draft` lossless set,
//! so the gate refuses it naming `field=draft` and the hole U-1/G-INF-3. On
//! the reference executor drafts are inside its sets and the regulator is
//! asked; an acting choice of a draft is then refused by name, because this
//! decision builds no plan with drafts (the draft lane plans its drafts on
//! its own regulator key).
//!
//! **No benefit term on drafts.** Each draft option `L` has cost `1 + L`
//! expected query tokens, measured microseconds scaled by `1 + L`, pages
//! beyond 1 row, and `predicted_error = 0`. Every draft's cost has no
//! benefit term (no expected-acceptance or tokens-per-step gain term), so
//! the regulator's answer equals the default (index `0`) until an
//! acceptance term exists; do not invent that term here.
//!
//! **Blocked on `H-KERNEL-01` for live multi-option runs.** No real
//! registered kernel set in `native/` (`om_intel::kernels::Registry::shipped`)
//! currently offers two or more `Phase::Verify` options of the oracle class,
//! the one this policy asks for (`H-KERNEL-01`; the served class has had them
//! since packet SPEC-D8), so a full driver run reaching multi-option `Speculation` regulator
//! consultation is blocked on `H-KERNEL-01` rather than faked with
//! invented kernel entries. `speculation_choice` itself is exercised
//! directly on real `PlanAction`s and a live `Regulator`, and the driver
//! path will consult the regulator automatically once `native/` registers
//! verify kernels.

use crate::record::ForwardRecordClass;
use om_engine_ir::substrate::Backend;
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::OmError;
use om_regulator::ir::regulator::{
    acting_lossless, Decision, DecisionPoint, Happened, Mode, PlanAction, PlanCost, PlanOption,
    Predictor, SeqId, Subject, Verdict, VictimRule, MAX_OPTIONS,
};
use om_regulator::operator::pooled_key;
use om_regulator::regulator::expected_outcome_surprise;
use om_regulator::{Receipt, Regulator, RegulatorLog};
use om_sched::abi::pages_needed;
use om_sched::policy::{
    calibrated_probability, expected_loss, protected, reuse_probability, Admission, AdmissionView,
    EvictionView, FcfsLane, FcfsReuse, Placement, PolicyId, PreemptView, Ratio, SeqView, Settled,
    ShrinkView, Take, Victim, WaitingView,
};
use om_sched::types::FinishReason;
use om_sched::{FcfsLazyLru, Policy};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;

pub(crate) fn refuse(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// The name an acting regulated policy reports.
pub const ACTING_POLICY_NAME: &str = "fcfs-lazy-lru+regulated";
/// The version an acting regulated policy reports.
pub const ACTING_POLICY_VERSION: u32 = 4;

// Recorded text, digested with the policy: `om_ir::regulator` in it is where
// `acting_lossless` lived when version 4 was named (now `om_regulator::ir`).
macro_rules! acting_rules {
    () => {
        "\
the default policy fcfs-lazy-lru asks first and its answer is the default option of every decision; \
once the engine has produced one timeline, a decision with two or more options is handed to the regulator and the regulator's choice is the answer, \
only if every option is in its point's lossless set on the run's executor (om_ir::regulator::acting_lossless), and otherwise the decision is refused by name and the driver stops; \
every option is priced at the engine tokens still owed to finish what the decision is about, with the recompute the option is expected to force, and at the measured microseconds of those tokens; no option is priced at the present step alone; \
admission: admit or hold the front request (asked only while a sequence is running); both owe the request's uncached prompt tokens and its first pages; admit also owes page_tokens times the pages by which the running requests and this one, each at ceil((prompt + max_new_tokens) / page_tokens), exceed the pool; \
take: q, q/2 or 1 query tokens for a prefill of a non-recurrent, unaligned sequence, each owing the prefill's pending tokens and their pages, so they tie and the default stands; \
evict: all, half or one of the victims the default chose, in its order, each owing the pages wanted, so they tie and the default stands; \
preempt: acting is not asked and the default's victim stands; in shadow, any other running sequence, one option per distinct page count, priced at the tokens the victim has computed and would recompute, pages freed not counted (acted on, that price lost tokens to the default on one case); \
predicted error 0; ties go to the default"
    };
}

const ACTING_RULES: &str = acting_rules!();

/// The name an acting regulated policy reports when it reads the run's
/// measured reply lengths (packet LENGTH-HISTORY).
pub const HISTORY_POLICY_NAME: &str = "fcfs-lazy-lru+regulated+length-history";
/// The version of that policy.
pub const HISTORY_POLICY_VERSION: u32 = 1;
/// Finished requests whose generated length is kept.
pub const HISTORY_WINDOW: usize = 64;
/// Kept lengths above what a request has generated that a prediction needs;
/// with fewer the request is counted at its bound.
pub const HISTORY_MIN: usize = 4;

/// [`ACTING_RULES`], then the one clause that differs.
pub(crate) const HISTORY_RULES: &str = concat!(
    acting_rules!(),
    "; length history (in run): in the admission clause a request is not counted at prompt + max_new_tokens but at its predicted length; \
the run keeps the generated token counts of its last 64 requests that finished by a stop token or by length, one that finished by length kept as longer than any count; \
for a request of prompt p and max_new_tokens m that has generated g tokens, take the kept counts above g; with fewer than 4 the prediction is p + m; \
otherwise, the k counts sorted ascending, L is the one at index ceil(3k/4) - 1 and the prediction is p + min(m, L); integers only; nothing else differs"
);

/// Packet SC-1. The name an acting regulated policy reports over the reuse
/// policy (`fcfs-reuse`).
pub const REUSE_ACTING_POLICY_NAME: &str = "fcfs-reuse+regulated";
/// The version of that policy. Version 2 (packet SC-1b): at evict the
/// regulator chooses between the victim orders, and eviction outcomes are
/// scored in its ledger. Version 3 (packet SC-1c): every outcome is scored
/// under Laplace's rule and the calibrated cells, and options are priced
/// with the predictor of lower accumulated surprise.
pub const REUSE_ACTING_POLICY_VERSION: u32 = 3;

/// Packet SC-1. The rules of the acting regulated policy over `fcfs-reuse`.
pub(crate) const REUSE_ACTING_RULES: &str = "\
the policy fcfs-reuse asks first and its answer is the default option of every decision; \
once the engine has produced one timeline, a decision with two or more options is handed to the regulator and the regulator's choice is the answer, \
only if every option is in its point's lossless set on the run's executor (om_ir::regulator::acting_lossless), and otherwise the decision is refused by name and the driver stops; \
admission, take: as in fcfs-lazy-lru+regulated version 4 (the request's uncached prompt tokens and first pages plus the recompute admitting is expected to force; q, q/2 or 1 query tokens tying at the prefill's pending tokens); \
shrink: not asked, fcfs-reuse's answer stands; \
evict: the options are the k victims of each order, Laplace's rule (rule laplace order, fcfs-reuse's own and option 0), the calibrated cells (rule reuse order) and fcfs-lazy-lru's (rule default order), each offered only when it is another set of pages than every option before it; every option is priced with one predictor P, the one the regulator selects by surprise: the regulator scores every settled eviction under both predictors (Laplace's rule and the calibrated cells, each read when the block was evicted) as -ln of the probability each gave to what happened, in Q32.31 nats, and accumulates per predictor the count of zero probabilities and the sum of the finite surprises; it selects the predictor with fewer zero probabilities, then the lesser sum, ties and the start to Laplace's rule; an option's price is its expected recompute tokens, the sum over its victims of P x page_tokens, each P floored to Q32.31 and the sum rounded half up to whole tokens, at the measured microseconds of those tokens, at k pages, and with predicted error the sum over its victims of the binary entropy of P in Q32.31 nats; \
preempt: option 0 is fcfs-reuse's victim, option 1 is fcfs-lazy-lru's victim (the most recently admitted other sequence), offered only when it is another sequence, frees another number of pages, and is not protected (or every candidate is protected); each priced at its expected loss, computed tokens x (times preempted + 1), at the measured microseconds of those tokens, pages freed not counted; \
predicted error 0 except at evict; ties go to the default";

/// Packet SC-2. The name an acting regulated policy reports over the lane
/// policy (`fcfs-lane`).
pub const LANE_ACTING_POLICY_NAME: &str = "fcfs-lane+regulated";
/// The version of that policy.
pub const LANE_ACTING_POLICY_VERSION: u32 = 2;

/// Packet SC-2. What the acting regulated policy over `fcfs-lane` states
/// before the rules of the acting policy over `fcfs-reuse`, which follow it
/// in [`lane_acting_rules`].
pub const LANE_ACTING_OWN_RULES: &str = "\
the policy fcfs-lane asks first and its answer is the default option of every decision; \
the admission order (the window of 4 by class rank then queue order, the barrier after 8 overtakes), the take order (class rank, then admission order), admission preemption of a less urgent class and the re-admission guard are fcfs-lane's (version 2) and are not asked; \
admission is asked, as below, for each request the order names; \
preempt: option 0 is fcfs-lane's victim; option 1 (fcfs-lazy-lru's victim) is offered only when, besides the conditions below, it is of the same class rank as option 0; when fcfs-lane answers nobody (the guard, or its own-class victim costs more than the grower) nothing is asked; \
every other rule as fcfs-reuse+regulated version 3 with fcfs-lane in place of fcfs-reuse, whose rules are: ";

/// Packet SC-2. The rules of the acting regulated policy over `fcfs-lane`:
/// [`LANE_ACTING_OWN_RULES`] then `REUSE_ACTING_RULES`.
pub fn lane_acting_rules() -> &'static str {
    static RULES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    RULES.get_or_init(|| format!("{LANE_ACTING_OWN_RULES}{REUSE_ACTING_RULES}"))
}

/// Packet SC-1. Which scheduler policy the regulated policy wraps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inner {
    /// `fcfs-lazy-lru`, the default.
    Lru,
    /// `fcfs-reuse`.
    Reuse,
    /// Packet SC-2. `fcfs-lane`: `fcfs-reuse`'s eviction, shrink and
    /// victim pricing, with its own admission order and victim choice.
    Lane,
}

impl Inner {
    fn policy(self) -> &'static dyn Policy {
        match self {
            Inner::Lru => &FcfsLazyLru,
            Inner::Reuse => &FcfsReuse,
            Inner::Lane => &FcfsLane,
        }
    }

    /// `fcfs-reuse` or a policy built on it (packet SC-2): evict, settle and
    /// preempt are regulated as over `fcfs-reuse`.
    fn reuse_family(self) -> bool {
        matches!(self, Inner::Reuse | Inner::Lane)
    }
}

/// What the driver knows and the policy reads. Updated only by the pipeline,
/// from inputs it has applied and from the engine's reports.
pub(crate) struct Knowledge {
    /// Steps the engine completed with every sequence OK and a timeline.
    pub steps_ok: u64,
    wall_ns: u128,
    tokens: u128,
    /// Prompt tokens plus tokens generated so far, per live request.
    pub known_len: BTreeMap<u64, u32>,
    /// Prompt tokens plus `max_new_tokens`, per live request: the most
    /// tokens the request can come to hold. A bound, not a prediction.
    pub final_len: BTreeMap<u64, u32>,
    /// The requests that hold pages now: admitted and neither finished nor
    /// preempted.
    pub running: BTreeSet<u64>,
    /// `(page_count, page_tokens)` of the engine's pool, once the driver
    /// has stated it.
    pool: Option<(u32, u32)>,
    /// Packet LENGTH-HISTORY. `None`: withheld, nothing measured is read.
    /// `Some`: the generated token counts of the last [`HISTORY_WINDOW`]
    /// requests that finished by stop or by length, oldest first; one that
    /// finished by length is kept as `u32::MAX`, longer than any count.
    history: Option<VecDeque<u32>>,
    /// `(prompt tokens, max_new_tokens)` per live request.
    asked: BTreeMap<u64, (u32, u32)>,
}

impl Knowledge {
    /// A full query plus its next sampled token reaches the caller's hard
    /// cap. Use the original request, not an estimate or a saturated sum.
    pub fn terminal_query(&self, id: u64, context: u32, query: u32) -> bool {
        let Some(&(prompt, limit)) = self.asked.get(&id) else {
            return false;
        };
        query == 1 && limit > 0 && u64::from(context) + 2 == u64::from(prompt) + u64::from(limit)
    }

    pub fn new() -> Knowledge {
        Knowledge {
            steps_ok: 0,
            wall_ns: 0,
            tokens: 0,
            known_len: BTreeMap::new(),
            final_len: BTreeMap::new(),
            running: BTreeSet::new(),
            pool: None,
            history: None,
            asked: BTreeMap::new(),
        }
    }

    /// Lets the policy read the run's measured reply lengths.
    pub fn with_history(mut self) -> Knowledge {
        self.history = Some(VecDeque::new());
        self
    }

    /// Whether the policy reads the run's measured reply lengths.
    pub fn reads_history(&self) -> bool {
        self.history.is_some()
    }

    /// A request ended for `reason` having generated `generated` tokens.
    /// Only an end by a stop token or by length says how long a reply runs:
    /// a stop keeps its count, a length keeps `u32::MAX` (longer than any
    /// count), and any other end (cancel, deadline, an engine failure) is
    /// not kept. Kept only when the history is read: the withheld arm holds
    /// nothing measured.
    pub fn finished(&mut self, reason: &FinishReason, generated: u32) {
        let kept = match reason {
            FinishReason::Stop => generated,
            FinishReason::Length => u32::MAX,
            _ => return,
        };
        if let Some(h) = self.history.as_mut() {
            h.push_back(kept);
            while h.len() > HISTORY_WINDOW {
                h.pop_front();
            }
        }
    }

    /// The length `request` is counted at when an admission is priced: its
    /// bound, or with history its predicted length (`HISTORY_RULES`).
    fn counted_len(&self, request: u64) -> Result<u32, OmError> {
        let missing =
            |what: &'static str| refuse("drive.policy", what, format!("request={request}"));
        let bound = *self
            .final_len
            .get(&request)
            .ok_or_else(|| missing("the policy has no length bound for a request it must count"))?;
        let Some(history) = self.history.as_ref() else {
            return Ok(bound);
        };
        let (prompt, max_new) = *self.asked.get(&request).ok_or_else(|| {
            missing("the policy has no prompt and cap for a request it must count")
        })?;
        let held = self.len_of(request)?;
        let generated = held.saturating_sub(prompt);
        let mut longer: Vec<u32> = history.iter().copied().filter(|n| *n > generated).collect();
        if longer.len() < HISTORY_MIN {
            return Ok(bound);
        }
        longer.sort_unstable();
        let at = (3 * longer.len()).div_ceil(4) - 1;
        let predicted = prompt.saturating_add(longer[at].min(max_new));
        // Never above the bound, never below one more token than it holds.
        Ok(predicted.max(held.saturating_add(1)).min(bound))
    }

    /// States the engine's pool: `page_count` pages of `page_tokens` tokens.
    pub fn with_pool(mut self, page_count: u32, page_tokens: u32) -> Knowledge {
        self.pool = Some((page_count, page_tokens));
        self
    }

    /// A request entered the queue with this prompt and this bound.
    pub fn queued(&mut self, request: u64, prompt_len: u32, max_new_tokens: u32) {
        self.known_len.insert(request, prompt_len);
        self.asked.insert(request, (prompt_len, max_new_tokens));
        self.final_len
            .insert(request, prompt_len.saturating_add(max_new_tokens));
    }

    /// A request ended: nothing about it is kept.
    pub fn ended(&mut self, request: u64) {
        self.known_len.remove(&request);
        self.final_len.remove(&request);
        self.asked.remove(&request);
        self.running.remove(&request);
    }

    /// Tokens of recompute that admitting `request` is expected to force:
    /// `page_tokens` times the pages by which the running requests and this
    /// one, each at its bound (or, with history, its predicted length),
    /// exceed the pool. Zero when they fit.
    pub fn admission_pressure(&self, request: u64) -> Result<u64, OmError> {
        let Some((pool, page_tokens)) = self.pool else {
            return Err(refuse(
                "drive.policy",
                "the policy was asked to price an admission and does not know the pool",
                format!("request={request}"),
            ));
        };
        let mut demand = 0u64;
        for r in self.running.iter().chain(std::iter::once(&request)) {
            demand += u64::from(pages_needed(self.counted_len(*r)?, 0, page_tokens));
        }
        Ok(demand.saturating_sub(u64::from(pool)) * u64::from(page_tokens))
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
    pub fn live(policy: om_regulator::ir::regulator::Policy) -> RegSide {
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
    /// Returns the verdict. Replaying, the costs are the logged decision's
    /// (measured microseconds do not reproduce), the actions and the subject
    /// are the replay's own and must match the logged ones.
    pub fn decide(
        &mut self,
        subject: Subject,
        point: DecisionPoint,
        options: &[(PlanAction, PlanCost)],
    ) -> Result<Verdict, OmError> {
        self.decide_with(subject, point, options, None)
    }

    /// Packet J-10e. A decision by the expected free energy (version 2,
    /// `g = (β·c̄ − I) / (1 + E[N])`): `beta` and the acceptance level are
    /// the decision's, each option's `info_gain` is in its cost. Replay reads
    /// the logged costs and must rebuild the same `beta` and level.
    pub fn decide_objective(
        &mut self,
        subject: Subject,
        point: DecisionPoint,
        options: &[(PlanAction, PlanCost)],
        beta: om_regulator::ir::regulator::Calibration<Q32_31>,
        acceptance: Option<Q32_31>,
    ) -> Result<Verdict, OmError> {
        self.decide_with(subject, point, options, Some((beta, acceptance)))
    }

    fn decide_with(
        &mut self,
        subject: Subject,
        point: DecisionPoint,
        options: &[(PlanAction, PlanCost)],
        objective: Option<(
            om_regulator::ir::regulator::Calibration<Q32_31>,
            Option<Q32_31>,
        )>,
    ) -> Result<Verdict, OmError> {
        let build = |costs: &[(PlanAction, PlanCost)]| -> Result<Decision, OmError> {
            let opts = costs
                .iter()
                .map(|(a, c)| PlanOption::new(*a, *c))
                .collect::<Result<Vec<_>, _>>()?;
            match objective {
                None => Decision::new(point, &opts, 0),
                Some((beta, acceptance)) => Decision::objective(point, &opts, 0, beta, acceptance),
            }
        };
        match self {
            RegSide::Live { reg, log } => {
                let decision = build(options)?;
                let decided = reg.decide(subject, &decision)?;
                if let Some(receipt) = decided.receipt {
                    log.append(receipt)?;
                }
                Ok(decided.verdict)
            }
            RegSide::Replay { reg, tape, at } => {
                if reg.policy().mode() == Mode::Off {
                    let decided = reg.decide(subject, &build(options)?)?;
                    return Ok(decided.verdict);
                }
                let Some(logged) = tape.get(*at) else {
                    return Err(mismatch(
                        *at,
                        "the log ends before a decision the replay asks",
                        format!("logged={}", tape.len()),
                    ));
                };
                let om_regulator::ir::regulator::EventBody::Decide(body) = &logged.body().event
                else {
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
                Ok(decided.verdict)
            }
        }
    }

    /// Packet SC-1c. The predictor the regulator selects by surprise.
    pub fn selected_predictor(&self) -> Predictor {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => reg.selected_predictor(),
        }
    }

    /// Packet J-10e. The acceptance belief of `(seq, key)`.
    pub fn belief(
        &self,
        seq: SeqId,
        key: om_regulator::ir::regulator::ProposerKey,
    ) -> Option<om_regulator::belief::AcceptanceBelief> {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => {
                reg.belief(seq, key).copied()
            }
        }
    }

    /// The throttle of `(seq, key)` as a speculation decision reads it now:
    /// kappa's caps, the widening and the holding governor.
    pub fn throttle(
        &self,
        seq: SeqId,
        key: om_regulator::ir::regulator::ProposerKey,
    ) -> Result<om_regulator::ir::regulator::ThrottleRecord, OmError> {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => reg.throttle(seq, key),
        }
    }

    /// Whether `(seq, key)` is admitted in the regulator.
    pub fn is_live(&self, seq: SeqId, key: om_regulator::ir::regulator::ProposerKey) -> bool {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => {
                reg.state_of(seq, key).is_some()
            }
        }
    }

    /// The digest of the regulator's policy.
    pub fn policy_digest(&self) -> Digest32 {
        match self {
            RegSide::Live { reg, .. } | RegSide::Replay { reg, .. } => {
                om_regulator::policy_digest(reg.policy())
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
    /// The executor the run's engine was built with. An acting regulator is
    /// held to its lossless sets.
    pub backend: Backend,
    /// The draft lane, when the operator turned one on (packet B1-LANE).
    pub lane: Option<crate::lane::LaneState>,
}

/// In `Acting`, refuses a decision with an option outside its point's
/// lossless set on `backend`, naming the point and the option; the default
/// is option 0 at every point of this driver. `Off` and `Shadow` return the
/// default and pass.
pub fn acting_gate(
    mode: Mode,
    backend: Backend,
    point: DecisionPoint,
    actions: &[PlanAction],
) -> Result<(), OmError> {
    if mode != Mode::Acting {
        return Ok(());
    }
    acting_lossless(backend, actions, 0).map_err(|refusal| {
        refuse(
            "drive.acting",
            "acting on an option outside the lossless set is refused",
            format!("point={point:?}, cause=\"{refusal}\""),
        )
    })
}

impl Shared {
    /// Packet POOLS. Tells the regulator of the chances of `seq` that are
    /// over.
    pub fn settle_chances(&mut self, seq: u64) -> Result<(), OmError> {
        let Some(lane) = self.lane.as_mut() else {
            return Ok(());
        };
        let key = lane.key;
        for right in lane.over(seq) {
            self.reg.event(|r| r.settle(SeqId(seq), key, right))?;
        }
        Ok(())
    }

    /// Asks the regulator at a scheduler point. In `Acting` every option is
    /// gated first ([`acting_gate`]); only then is the regulator asked.
    fn ask(
        &mut self,
        subject: Subject,
        point: DecisionPoint,
        options: &[(PlanAction, PlanCost)],
    ) -> Result<Verdict, OmError> {
        let actions: Vec<PlanAction> = options.iter().map(|(a, _)| *a).collect();
        acting_gate(self.reg.mode(), self.backend, point, &actions)?;
        self.reg.decide(subject, point, options)
    }
}

/// The default policy with the regulator attached. See the module
/// documentation.
pub(crate) struct RegulatedPolicy {
    shared: Rc<RefCell<Shared>>,
    mode: Mode,
    /// Whether the knowledge it reads holds the run's measured lengths
    /// (packet LENGTH-HISTORY): that is another policy, named as one.
    history: bool,
    /// Packet SC-1. The scheduler policy asked first.
    inner: Inner,
}

impl RegulatedPolicy {
    /// The regulated policy over `inner` (packet SC-1). Reading the run's
    /// measured lengths is a rule of the policy over `fcfs-lazy-lru` only;
    /// the pipeline refuses the pair at open.
    pub fn over(shared: Rc<RefCell<Shared>>, mode: Mode, inner: Inner) -> RegulatedPolicy {
        let history = shared.borrow().know.reads_history();
        RegulatedPolicy {
            shared,
            mode,
            history,
            inner,
        }
    }

    pub(crate) fn settle<T>(&self, default: T, asked: Result<T, OmError>) -> T {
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

/// Packet SC-1b. A probability ratio in Q32.31, floored. `num <= den`
/// always holds for the reuse estimates, which are below one.
fn q_of(p: Ratio) -> Q32_31 {
    let raw = (p.num.min(p.den) << 31) / p.den.max(1);
    Q32_31(raw as i64)
}

/// Packet SC-1b. The price of evicting `victims`: expected recompute tokens
/// (the sum of `P x page_tokens`, each `P` floored to Q32.31, the sum
/// rounded half up to whole tokens) and the expected surprise (the sum of
/// the binary entropy of each `P`, Q32.31 nats). `P` is the `predictor`'s:
/// [`reuse_probability`] (Laplace) or [`calibrated_probability`] (cells).
fn eviction_price(
    view: &EvictionView<'_>,
    victims: &[Victim],
    predictor: Predictor,
) -> Result<(u64, Q32_31), OmError> {
    let mut tokens_q: u128 = 0;
    let mut error: i64 = 0;
    for v in victims {
        let meta = view.candidates.get(v.candidate).ok_or_else(|| {
            refuse(
                "drive.evict",
                "a victim is not a candidate",
                format!(
                    "candidate={}, candidates={}",
                    v.candidate,
                    view.candidates.len()
                ),
            )
        })?;
        let p = q_of(match predictor {
            Predictor::Laplace => reuse_probability(meta, view.now),
            Predictor::Cells => calibrated_probability(view.calibration, meta, view.now),
        });
        tokens_q += (p.0 as u128) * u128::from(view.page_tokens);
        error = error
            .checked_add(expected_outcome_surprise(p)?.0)
            .ok_or_else(|| {
                refuse(
                    "drive.evict",
                    "the expected surprise overflows",
                    format!("victims={}", victims.len()),
                )
            })?;
    }
    let tokens = u64::try_from((tokens_q + (1 << 30)) >> 31).map_err(|_| {
        refuse(
            "drive.evict",
            "the expected tokens overflow",
            format!("victims={}", victims.len()),
        )
    })?;
    Ok((tokens, Q32_31(error)))
}

pub(crate) fn cost(tokens: u64, micros: u64, pages: u32) -> PlanCost {
    PlanCost {
        expected_tokens: tokens,
        expected_micros: micros,
        pages,
        predicted_error: Q32_31::ZERO,
        info_gain: None,
        expected_accepted: None,
    }
}

/// Domain of [`option_set_digest`]. The bytes that follow are the actions
/// sorted, so the digest is the set's and not the list's.
const OPTION_SET_DOMAIN: &[u8] = b"om-drive-forward-option-set-v1";

/// Canonical bytes of one action, the tags of `om_regulator::ir::regulator`'s encoding.
fn action_bytes(action: PlanAction) -> Vec<u8> {
    match action {
        PlanAction::Admit { requests } => [&[0x01][..], &requests.to_le_bytes()].concat(),
        PlanAction::StepBudget { tokens } => [&[0x02][..], &tokens.to_le_bytes()].concat(),
        PlanAction::Pages { keep, spill } => {
            [&[0x03][..], &keep.to_le_bytes(), &spill.to_le_bytes()].concat()
        }
        PlanAction::Speculate { draft_len, lanes } => vec![0x04, draft_len, lanes],
        PlanAction::Evict { rule, count } => {
            [&[0x05, rule.tag()][..], &count.to_le_bytes()].concat()
        }
        // Packet GOV: the agent loop's actions, never an option of the
        // engine's forward pass; their bytes as the receipt writes them.
        PlanAction::Reset { reset } => vec![0x06, 0x01 + u8::from(reset)],
        PlanAction::Recall { count } => [&[0x07][..], &count.to_le_bytes()].concat(),
        PlanAction::Nudge { nudge } => vec![0x08, 0x01 + u8::from(nudge)],
        PlanAction::Trigger { permille } => [&[0x09][..], &permille.to_le_bytes()].concat(),
    }
}

/// Digest of an option set. The same actions in another order hash the same.
pub fn option_set_digest(actions: &[PlanAction]) -> Digest32 {
    let mut keys: Vec<Vec<u8>> = actions.iter().copied().map(action_bytes).collect();
    keys.sort();
    let mut h = Sha256::new();
    h.update(OPTION_SET_DOMAIN);
    h.update([0u8]);
    for key in keys {
        h.update([u8::try_from(key.len()).unwrap_or(u8::MAX)]);
        h.update(&key);
    }
    Digest32(h.finalize().into())
}

/// What [`classify_forward`] says about a set, before any regulator call.
/// `Ask` carries no index: Shadow still has to ask, and nothing here is an
/// action to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardClass {
    /// The regulator is off. The caller writes no decision.
    Off,
    /// Fewer than two options (`count < 2`). Not a choice: both answers
    /// stay absent.
    NoChoice { count: u8, digest: Digest32 },
    /// More than `MAX_OPTIONS` options (e.g. 17: 16 drafts and the default),
    /// which `Decision` cannot hold. Recorded with its count and digest; both
    /// answers stay absent.
    TooManyToAsk { count: u8, digest: Digest32 },
    /// Two to `MAX_OPTIONS` options, in Shadow. The caller asks and records
    /// both answers. The variant names none of them.
    Ask { count: u8, digest: Digest32 },
}

/// Classifies an option set. In `Acting`, a set of two or more options is
/// first gated: an option outside the [`om_regulator::ir::regulator::ForwardPolicy`]
/// lossless sets on `backend` is refused, naming the option, its field and
/// the open fact (on MLX every draft is, at field `draft`; on the reference
/// executor a draft of up to 16 tokens with no lane is not). A count below
/// two is
/// [`ForwardClass::NoChoice`]; a count above `MAX_OPTIONS` is
/// [`ForwardClass::TooManyToAsk`].
pub fn classify_forward(
    mode: Mode,
    backend: Backend,
    actions: &[PlanAction],
) -> Result<ForwardClass, OmError> {
    let count = u8::try_from(actions.len()).map_err(|_| {
        refuse(
            "drive.forward",
            "more options than a record counts",
            format!("count={}", actions.len()),
        )
    })?;
    if mode == Mode::Off {
        return Ok(ForwardClass::Off);
    }
    if actions.len() >= 2 && mode == Mode::Acting {
        acting_lossless(backend, actions, 0).map_err(|refusal| {
            refuse(
                "drive.forward",
                "acting on a speculation option outside the lossless set is refused",
                format!("count={count}, cause=\"{refusal}\""),
            )
        })?;
    }
    let digest = option_set_digest(actions);
    if actions.len() < 2 {
        return Ok(ForwardClass::NoChoice { count, digest });
    }
    if actions.len() > MAX_OPTIONS {
        return Ok(ForwardClass::TooManyToAsk { count, digest });
    }
    Ok(ForwardClass::Ask { count, digest })
}

/// What one sequence's forward step writes, aside from the plan and sequence
/// ids. Absent answers are not a choice of index 0.
pub(crate) struct SpeculationChoice {
    pub class: ForwardRecordClass,
    pub enumerated: bool,
    pub option_count: u8,
    pub option_digest: Digest32,
    pub regulator_answer: Option<u8>,
    pub taken_answer: Option<u8>,
    pub hole: Option<om_ir::HoleId>,
    pub cause: Option<String>,
}

/// A prefill step: not enumerated as a decode step.
pub(crate) fn prefill_choice() -> SpeculationChoice {
    SpeculationChoice {
        class: ForwardRecordClass::Prefill,
        enumerated: false,
        option_count: 0,
        option_digest: Digest32::ZERO,
        regulator_answer: None,
        taken_answer: None,
        hole: None,
        cause: None,
    }
}

/// A probe, model-facts, or enumerator refusal. Count 0 and a zero digest
/// are absence, not an empty set and not one option; `cause` carries the
/// failure text.
pub(crate) fn refused_enumeration(hole: Option<om_ir::HoleId>, cause: String) -> SpeculationChoice {
    SpeculationChoice {
        class: ForwardRecordClass::Refused,
        enumerated: false,
        option_count: 0,
        option_digest: Digest32::ZERO,
        regulator_answer: None,
        taken_answer: None,
        hole,
        cause: Some(cause),
    }
}

fn is_default_action(action: PlanAction) -> bool {
    matches!(
        action,
        PlanAction::Speculate {
            draft_len: 0,
            lanes: 0
        }
    )
}

/// Shadow's record for one offered set. The taken answer is the default
/// index the verdict names; the plan is not an argument and is not changed.
/// Costs are the measured ones, and only for a draft with no lane: a lane's
/// rows are not defined, so no cost is invented for it and the regulator is
/// not asked. Before a measurement, nothing is asked.
///
/// Because every draft's cost has no benefit term (only tokens, measured
/// microseconds, and extra pages, with `predicted_error = 0`), the
/// regulator's answer equals the default (index `0`) until an acceptance
/// term exists; no acceptance term is invented here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn speculation_choice(
    mode: Mode,
    backend: Backend,
    reg: &mut RegSide,
    know: &Knowledge,
    seq: u64,
    context_tokens: u32,
    page_tokens: u32,
    actions: &[PlanAction],
) -> Result<SpeculationChoice, OmError> {
    let class = classify_forward(mode, backend, actions)?;
    let (record_class, count, digest, ask) = match class {
        ForwardClass::Off => {
            return Err(refuse(
                "drive.forward",
                "an off regulator writes no forward decision",
                format!("seq={seq}"),
            ));
        }
        ForwardClass::NoChoice { count, digest } => {
            (ForwardRecordClass::NoChoice, count, digest, false)
        }
        ForwardClass::TooManyToAsk { count, digest } => {
            (ForwardRecordClass::TooManyToAsk, count, digest, false)
        }
        ForwardClass::Ask { count, digest } => (ForwardRecordClass::Ask, count, digest, true),
    };
    let absent = SpeculationChoice {
        class: record_class,
        enumerated: true,
        option_count: count,
        option_digest: digest,
        regulator_answer: None,
        taken_answer: None,
        hole: None,
        cause: None,
    };
    if !ask {
        return Ok(absent);
    }
    if actions.first().is_none_or(|a| !is_default_action(*a)) {
        return Err(refuse(
            "drive.forward",
            "the enumerator's default is not the first option",
            format!("seq={seq}"),
        ));
    }
    if !know.measured()
        || actions.iter().any(|a| {
            matches!(
                a,
                PlanAction::Speculate { lanes, .. } if *lanes != 0
            )
        })
    {
        return Ok(absent);
    }
    let mut options = Vec::with_capacity(actions.len());
    for action in actions {
        let PlanAction::Speculate { draft_len, .. } = *action else {
            return Err(refuse(
                "drive.forward",
                "a speculation option is not a draft",
                format!("seq={seq}, action={action:?}"),
            ));
        };
        // speculation.rs: a decode has one query row, and a draft of L is
        // 1 + L rows of that sequence.
        let own = 1u32.saturating_add(u32::from(draft_len));
        let pages = pages_needed(context_tokens, own, page_tokens).saturating_sub(pages_needed(
            context_tokens,
            1,
            page_tokens,
        ));
        let tokens = u64::from(own);
        options.push((*action, cost(tokens, know.micros(tokens), pages)));
    }
    let verdict = reg.decide(pooled(seq), DecisionPoint::Speculation, &options)?;
    if mode == Mode::Acting && verdict.chosen() != 0 {
        // Reached where the executor's sets hold drafts (the reference
        // one): the plan the scheduler built has none, and this decision
        // adds none.
        return Err(refuse(
            "drive.forward",
            "acting chose a draft and this driver builds no plan with drafts",
            format!("seq={seq}, chosen={}", verdict.chosen()),
        ));
    }
    Ok(SpeculationChoice {
        class: ForwardRecordClass::Ask,
        enumerated: true,
        option_count: count,
        option_digest: digest,
        regulator_answer: verdict.proposed().map(|i| i as u8),
        taken_answer: Some(verdict.chosen() as u8),
        hole: None,
        cause: None,
    })
}

impl Policy for RegulatedPolicy {
    fn id(&self) -> PolicyId {
        if self.mode == Mode::Acting && self.inner == Inner::Lane {
            PolicyId {
                name: LANE_ACTING_POLICY_NAME,
                version: LANE_ACTING_POLICY_VERSION,
            }
        } else if self.mode == Mode::Acting && self.inner == Inner::Reuse {
            PolicyId {
                name: REUSE_ACTING_POLICY_NAME,
                version: REUSE_ACTING_POLICY_VERSION,
            }
        } else if self.mode == Mode::Acting && self.history {
            PolicyId {
                name: HISTORY_POLICY_NAME,
                version: HISTORY_POLICY_VERSION,
            }
        } else if self.mode == Mode::Acting {
            PolicyId {
                name: ACTING_POLICY_NAME,
                version: ACTING_POLICY_VERSION,
            }
        } else {
            self.inner.policy().id()
        }
    }

    fn rules(&self) -> &'static str {
        if self.mode == Mode::Acting && self.inner == Inner::Lane {
            lane_acting_rules()
        } else if self.mode == Mode::Acting && self.inner == Inner::Reuse {
            REUSE_ACTING_RULES
        } else if self.mode == Mode::Acting && self.history {
            HISTORY_RULES
        } else if self.mode == Mode::Acting {
            ACTING_RULES
        } else {
            self.inner.policy().rules()
        }
    }

    fn admission(&self, view: &AdmissionView) -> Admission {
        let default = self.inner.policy().admission(view);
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
            // Both options owe the request's tokens and pages; admitting
            // now also owes the recompute it is expected to force.
            let owed = tokens.saturating_add(sh.know.admission_pressure(view.request)?);
            let admit = (
                PlanAction::Admit { requests: 1 },
                cost(owed, sh.know.micros(owed), view.pages_needed),
            );
            let hold = (
                PlanAction::Admit { requests: 0 },
                cost(tokens, sh.know.micros(tokens), view.pages_needed),
            );
            let chosen = sh
                .ask(
                    pooled(view.request),
                    DecisionPoint::Admission,
                    &[admit, hold],
                )?
                .chosen();
            Ok(if chosen == 0 {
                Admission::Admit
            } else {
                Admission::Hold
            })
        })();
        self.settle(default, asked)
    }

    fn settled(&self, outcome: &Settled) {
        if !self.inner.reuse_family() {
            return;
        }
        let predicted = q_of(outcome.predicted);
        let happened = if outcome.asked_again {
            Happened::AskedAgain
        } else {
            Happened::NotAskedAgain
        };
        // The borrow ends with the statement, before `settle` borrows again.
        let laplace = q_of(outcome.laplace);
        let asked = self.shared.borrow_mut().reg.event(|r| {
            r.score(
                Digest32(outcome.hash),
                outcome.buckets,
                happened,
                &[(Predictor::Laplace, laplace), (Predictor::Cells, predicted)],
            )
        });
        self.settle((), asked)
    }

    fn admission_order(&self, view: &WaitingView<'_>) -> Option<Vec<usize>> {
        // Packet SC-2: the order is the wrapped policy's and is not asked.
        self.inner.policy().admission_order(view)
    }

    fn take_order(&self, view: &om_sched::policy::TakeOrderView<'_>) -> Option<Vec<usize>> {
        // Packet SC-2b: the take order is the wrapped policy's, not asked.
        self.inner.policy().take_order(view)
    }

    fn admission_preempt(
        &self,
        view: &om_sched::policy::AdmissionPreemptView<'_>,
    ) -> Option<usize> {
        // Packet SC-2b: admission preemption is the wrapped policy's, not
        // asked.
        self.inner.policy().admission_preempt(view)
    }

    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        if self.inner.reuse_family() {
            return self.evict_reuse(view);
        }
        let default = self.inner.policy().evict(view);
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
                        // `k` pages are wanted whatever is spilled now.
                        cost(0, 0, k as u32),
                    )
                })
                .collect();
            let chosen = sh
                .ask(Subject::Engine, DecisionPoint::PageResidency, &options)?
                .chosen();
            Ok(default[..counts[chosen]].to_vec())
        })();
        self.settle(default.clone(), asked)
    }

    fn take(&self, view: &SeqView) -> Take {
        let default = self.inner.policy().take(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            let Take::Query(q) = default else {
                return Ok(default);
            };
            if !sh.know.measured()
                || view.phase != om_sched::policy::Phase::Prefill
                || view.recurrent
                || view.align
                || view.cut.is_some()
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
            // Whatever is taken now, the prefill owes all its pending
            // tokens and the pages that hold them.
            let owed = u64::from(view.pending);
            let pages = pages_needed(view.computed, view.pending, view.page_tokens)
                .saturating_sub(pages_needed(view.computed, 0, view.page_tokens));
            let options: Vec<(PlanAction, PlanCost)> = qs
                .iter()
                .map(|&c| {
                    (
                        PlanAction::StepBudget { tokens: c },
                        cost(owed, sh.know.micros(owed), pages),
                    )
                })
                .collect();
            let chosen = sh
                .ask(pooled(view.seq_id), DecisionPoint::StepBudget, &options)?
                .chosen();
            Ok(Take::Query(qs[chosen]))
        })();
        self.settle(default, asked)
    }

    fn shrink(&self, view: &ShrinkView) -> Option<u32> {
        self.inner.policy().shrink(view)
    }

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        if self.inner.reuse_family() {
            return self.preempt_reuse(view);
        }
        let default = self.inner.policy().preempt(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            let Some(d) = default else {
                return Ok(default);
            };
            // Acting leaves the victim to the default (ACTING_RULES); the
            // price is recorded in Shadow, where it runs nothing.
            if self.mode == Mode::Acting || !sh.know.measured() || view.candidates.len() < 2 {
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
                // The victim recomputes what it has computed. The pages it
                // frees are what the growing sequence asked for, not a cost.
                options.push((action_of(i), cost(tokens, sh.know.micros(tokens), 0)));
            }
            let chosen = sh
                .ask(pooled(view.growing), DecisionPoint::PageResidency, &options)?
                .chosen();
            Ok(Some(reps[chosen]))
        })();
        self.settle(default, asked)
    }
}

impl RegulatedPolicy {
    /// Packets SC-1b and SC-1c. Evict over `fcfs-reuse`: Laplace's order,
    /// the cells' order or the default order, as the regulator chooses,
    /// priced with its selected predictor. See the module documentation.
    fn evict_reuse(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        let default = FcfsReuse.evict(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            if !sh.know.measured() || default.is_empty() {
                return Ok(default.clone());
            }
            let take = |ranked: Vec<usize>| -> Vec<Victim> {
                ranked
                    .into_iter()
                    .take(default.len())
                    .map(|candidate| Victim {
                        candidate,
                        placement: Placement::Host,
                    })
                    .collect()
            };
            let set = |v: &[Victim]| v.iter().map(|x| x.candidate).collect::<BTreeSet<usize>>();
            let mut sets: Vec<(VictimRule, Vec<Victim>)> =
                vec![(VictimRule::LaplaceOrder, default.clone())];
            for (rule, victims) in [
                (VictimRule::ReuseOrder, take(FcfsReuse::rank_cells(view))),
                (VictimRule::DefaultOrder, FcfsLazyLru.evict(view)),
            ] {
                if sets.iter().all(|(_, v)| set(v) != set(&victims)) {
                    sets.push((rule, victims));
                }
            }
            if sets.len() < 2 {
                return Ok(default.clone());
            }
            let predictor = sh.reg.selected_predictor();
            let mut options = Vec::with_capacity(sets.len());
            for (rule, victims) in &sets {
                let (rule, victims) = (*rule, victims);
                let (tokens, error) = eviction_price(view, victims, predictor)?;
                options.push((
                    PlanAction::Evict {
                        rule,
                        count: victims.len() as u32,
                    },
                    PlanCost {
                        expected_tokens: tokens,
                        expected_micros: sh.know.micros(tokens),
                        pages: victims.len() as u32,
                        predicted_error: error,
                        info_gain: None,
                        expected_accepted: None,
                    },
                ));
            }
            let chosen = sh
                .ask(Subject::Engine, DecisionPoint::PageResidency, &options)?
                .chosen();
            Ok(sets.swap_remove(chosen).1)
        })();
        self.settle(default.clone(), asked)
    }

    /// Packet SC-1. The preemption of the policy over `fcfs-reuse`
    /// (`REUSE_ACTING_RULES`): `fcfs-reuse`'s victim, and `fcfs-lazy-lru`'s
    /// beside it when that is another option, each priced at its expected
    /// loss. Off and Shadow answer `fcfs-reuse`'s victim. Packet SC-2: over
    /// `fcfs-lane` option 0 is `fcfs-lane`'s victim (or nobody, the guard),
    /// and option 1 is offered only in option 0's class.
    fn preempt_reuse(&self, view: &PreemptView<'_>) -> Option<usize> {
        let default = self.inner.policy().preempt(view);
        let asked = (|| {
            let mut sh = self.shared.borrow_mut();
            let (Some(d), Some(l)) = (default, FcfsLazyLru.preempt(view)) else {
                return Ok(default);
            };
            if !sh.know.measured() {
                return Ok(default);
            }
            let all_protected = view.candidates.iter().all(protected);
            let total: u32 = view
                .candidates
                .iter()
                .fold(0u32, |a, c| a.saturating_add(c.pages_held));
            let action_of = |i: usize| PlanAction::Pages {
                keep: total - view.candidates[i].pages_held,
                spill: view.candidates[i].pages_held,
            };
            let lru_offered = l != d
                && action_of(l) != action_of(d)
                && (all_protected || !protected(&view.candidates[l]))
                && (self.inner != Inner::Lane
                    || view.candidates[l].class == view.candidates[d].class);
            if !lru_offered {
                return Ok(default);
            }
            let reps = [d, l];
            let mut options = Vec::with_capacity(2);
            for &i in &reps {
                let tokens = expected_loss(&view.candidates[i]);
                options.push((action_of(i), cost(tokens, sh.know.micros(tokens), 0)));
            }
            let chosen = sh
                .ask(pooled(view.growing), DecisionPoint::PageResidency, &options)?
                .chosen();
            // The option the caller must use: in Off and Shadow the default.
            Ok(Some(reps[chosen]))
        })();
        self.settle(default, asked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{regulator_policy, unit_weights};

    #[test]
    fn terminal_query_uses_the_exact_request_bound() {
        let mut k = Knowledge::new();
        k.queued(7, 64, 64);
        assert!(!k.terminal_query(7, 125, 1));
        assert!(k.terminal_query(7, 126, 1));
        assert!(!k.terminal_query(7, 126, 2));
        assert!(!k.terminal_query(8, 126, 1));
        k.ended(7);
        assert!(!k.terminal_query(7, 126, 1));
        k.queued(7, 1, 1);
        assert!(k.terminal_query(7, 0, 1));
        k.queued(8, u32::MAX, 8);
        assert!(!k.terminal_query(8, u32::MAX - 2, 1));
    }

    fn policy() -> (RegulatedPolicy, Rc<RefCell<Shared>>) {
        let reg =
            RegSide::live(regulator_policy(Mode::Shadow, 2, unit_weights().unwrap()).unwrap());
        let mut know = Knowledge::new().with_pool(64, 4);
        know.measure(1_000_000, 100);
        let shared = Rc::new(RefCell::new(Shared {
            reg,
            know,
            fault: None,
            backend: Backend::Reference,
            lane: None,
        }));
        (
            RegulatedPolicy::over(Rc::clone(&shared), Mode::Shadow, Inner::Lru),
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
            class: 0,
            position: 0,
            requeued: false,
            prompt_pages: 0,
        }
    }

    // Outside review of DAG-2a, N4 (M14): under the typed-DAG prefix index
    // the core names the planned chunk, and the regulator must not offer
    // another: it is not asked at all.
    #[test]
    fn a_planned_chunk_is_taken_as_named_and_never_put_to_the_regulator() {
        let seq = |cut| om_sched::policy::SeqView {
            seq_id: 5,
            phase: om_sched::policy::Phase::Prefill,
            pending: 12,
            computed: 0,
            page_tokens: 4,
            prefill_chunk: 6,
            recurrent: false,
            align: false,
            budget_left: 16,
            first: true,
            cut,
        };
        let asked = |shared: &Rc<RefCell<Shared>>| {
            let sh = shared.borrow();
            let RegSide::Live { log, .. } = &sh.reg else {
                panic!("live");
            };
            log.receipts().len()
        };
        let (p, shared) = policy();
        assert_eq!(p.take(&seq(Some(4))), Take::Query(4));
        assert_eq!(asked(&shared), 0, "the cut was put to the regulator");
        assert!(shared.borrow().fault.is_none());
        // Control: without a cut the same view is a question.
        let _ = p.take(&seq(None));
        assert_eq!(asked(&shared), 1);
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
        shared.borrow_mut().know.queued(8, 10, 6);
        assert_eq!(p.admission(&view(8)), Admission::Admit);
        assert_eq!(shared.borrow().fault.clone().unwrap().to_string(), all);
    }

    fn draft(draft_len: u8) -> PlanAction {
        PlanAction::Speculate {
            draft_len,
            lanes: 0,
        }
    }

    #[test]
    fn the_option_set_digest_does_not_depend_on_order() {
        let a = [draft(0), draft(2), draft(1)];
        let b = [draft(1), draft(0), draft(2)];
        assert_eq!(option_set_digest(&a), option_set_digest(&b));
        assert_ne!(
            option_set_digest(&a),
            option_set_digest(&[draft(0), draft(1)])
        );
    }

    #[test]
    fn one_option_is_a_count_and_not_a_choice() {
        let class = classify_forward(Mode::Shadow, Backend::Reference, &[draft(0)]).unwrap();
        let ForwardClass::NoChoice { count, digest } = class else {
            panic!("a single option was treated as a choice: {class:?}");
        };
        assert_eq!(count, 1);
        assert_ne!(digest, Digest32::ZERO);
        // No answer index exists on this variant.
    }

    #[test]
    fn acting_on_two_options_is_refused_by_name_and_names_no_action_to_run() {
        // On the reference executor a draft is in the lossless set by
        // construction (audit 2026-12-21 finding 1): two options are a choice.
        assert!(matches!(
            classify_forward(Mode::Acting, Backend::Reference, &[draft(0), draft(1)]).unwrap(),
            ForwardClass::Ask { count: 2, .. }
        ));
        let backend = Backend::Mlx;
        let err = classify_forward(Mode::Acting, backend, &[draft(0), draft(1)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("acting"), "{err}");
        // By name: the option, its field, and the open fact.
        assert!(err.contains("option=1"), "{err}");
        assert!(err.contains("field=draft"), "{err}");
        assert!(err.contains("U-1/G-INF-3"), "{err}");
        assert!(!err.contains("draft_len"), "{err}");
        // One option is not a choice, so Acting is not asked to execute it.
        assert!(matches!(
            classify_forward(Mode::Acting, backend, &[draft(0)]).unwrap(),
            ForwardClass::NoChoice { count: 1, .. }
        ));
    }

    // The gate of the three scheduler points, at the policy: on the
    // reference executor the regulator's choice is taken, on MLX the decision
    // is refused by name before the regulator is asked.
    #[test]
    fn a_scheduler_point_acts_on_the_reference_and_is_refused_on_mlx() {
        let options = [
            (PlanAction::StepBudget { tokens: 8 }, cost(8, 80, 2)),
            (PlanAction::StepBudget { tokens: 1 }, cost(1, 10, 0)),
        ];
        let acting = || regulator_policy(Mode::Acting, 2, unit_weights().unwrap()).unwrap();
        let shared = |backend| Shared {
            reg: RegSide::live(acting()),
            know: Knowledge::new(),
            fault: None,
            backend,
            lane: None,
        };
        let mut reference = shared(Backend::Reference);
        let v = reference
            .ask(pooled(1), DecisionPoint::StepBudget, &options)
            .unwrap();
        assert_eq!(v.mode(), Mode::Acting);
        assert_eq!(v.chosen(), 1, "the cheaper option is the regulator's");
        let mut mlx = shared(Backend::Mlx);
        let err = mlx
            .ask(pooled(1), DecisionPoint::StepBudget, &options)
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("drive.acting: "), "{err}");
        assert!(err.contains("point=StepBudget"), "{err}");
        assert!(err.contains("option=1"), "{err}");
        assert!(err.contains("field=step_budget"), "{err}");
        assert!(err.contains("executor=mlx"), "{err}");
        assert!(err.contains("chunked-prefill-equals-default"), "{err}");
        let RegSide::Live { log, .. } = &mlx.reg else {
            panic!("live");
        };
        assert!(log.receipts().is_empty(), "the regulator was not asked");
    }

    /// A rate is measured once tokens ran, and priced from all of them.
    #[test]
    fn a_rate_is_measured_only_once_tokens_ran() {
        let mut know = Knowledge::new();
        assert_eq!((know.measured(), know.micros(50)), (false, 0));
        know.measure(3_000_000, 0);
        assert!(!know.measured());
        know.measure(3_000_000, 100);
        assert_eq!((know.measured(), know.micros(50)), (true, 3000));
        assert!(lane_acting_rules().contains("fcfs-lane's victim"));
    }

    /// The default comes first; a lane is not priced, so nothing is asked;
    /// and Acting takes the default that is chosen.
    #[test]
    fn what_is_asked_of_an_offered_set() {
        let mut know = Knowledge::new();
        know.measure(1_000_000, 100);
        let ask = |mode: Mode, set: &[PlanAction]| {
            let mut reg =
                RegSide::live(regulator_policy(mode, 2, unit_weights().unwrap()).unwrap());
            reg.event(|r| r.admit(SeqId(1), &[pooled_key()])).unwrap();
            speculation_choice(mode, Backend::Reference, &mut reg, &know, 1, 4, 4, set)
        };
        let lane = PlanAction::Speculate {
            draft_len: 1,
            lanes: 1,
        };
        assert!(ask(Mode::Shadow, &[draft(1), draft(0)]).is_err());
        let unpriced = ask(Mode::Shadow, &[draft(0), lane]).unwrap();
        assert_eq!(unpriced.regulator_answer, None);
        let acting = ask(Mode::Acting, &[draft(0), draft(1)]).unwrap();
        assert_eq!(acting.taken_answer, Some(0));
    }

    #[test]
    fn off_writes_no_forward_class_of_decision() {
        assert_eq!(
            classify_forward(Mode::Off, Backend::Reference, &[draft(0), draft(1)]).unwrap(),
            ForwardClass::Off
        );
    }

    #[test]
    fn shadow_records_the_regulator_answer_beside_the_default() {
        let mut reg =
            RegSide::live(regulator_policy(Mode::Shadow, 2, unit_weights().unwrap()).unwrap());
        reg.event(|r| r.admit(SeqId(1), &[pooled_key()])).unwrap();
        let mut know = Knowledge::new();
        know.measure(1_000_000, 100);
        let choice = speculation_choice(
            Mode::Shadow,
            Backend::Reference,
            &mut reg,
            &know,
            1,
            4,
            4,
            &[draft(0), draft(1)],
        )
        .unwrap();
        assert!(choice.enumerated);
        assert_eq!(choice.option_count, 2);
        // The default is index 0. A longer draft costs more tokens, so the
        // regulator proposes it too; both answers are stored, and neither
        // is an instruction to change the plan.
        assert_eq!(choice.taken_answer, Some(0));
        assert_eq!(choice.regulator_answer, Some(0));
        let receipts = match &reg {
            RegSide::Live { log, .. } => log.receipts().len(),
            RegSide::Replay { .. } => 0,
        };
        // admit, then the speculation decision.
        assert_eq!(receipts, 2);
    }

    #[test]
    fn shadow_keeps_the_default_when_the_regulator_proposes_another() {
        let mut reg =
            RegSide::live(regulator_policy(Mode::Shadow, 2, unit_weights().unwrap()).unwrap());
        reg.event(|r| r.admit(SeqId(1), &[pooled_key()])).unwrap();
        // A hand-built cost, only to show the two answers can differ: the
        // draft is cheaper, so the regulator proposes it, and Shadow's
        // verdict still names the default.
        let cheap = cost(0, 0, 0);
        let dear = cost(10, 10, 1);
        let options = [(draft(0), dear), (draft(1), cheap)];
        let verdict = reg
            .decide(pooled(1), DecisionPoint::Speculation, &options)
            .unwrap();
        assert_eq!(verdict.chosen(), 0);
        assert_eq!(verdict.proposed(), Some(1));
        assert_eq!(verdict.mode(), Mode::Shadow);
    }

    #[test]
    fn seventeen_options_is_too_many_to_ask_not_no_choice() {
        let actions: Vec<PlanAction> = (0..=16u8).map(draft).collect();
        let class = classify_forward(Mode::Shadow, Backend::Reference, &actions).unwrap();
        let ForwardClass::TooManyToAsk { count, digest } = class else {
            panic!("17 options must be TooManyToAsk, not NoChoice: {class:?}");
        };
        assert_eq!(count, 17);
        assert_ne!(digest, Digest32::ZERO);
        // Acting on 17 options is refused on MLX; on the reference every
        // option is lossless and 17 is still too many to ask.
        let err = classify_forward(Mode::Acting, Backend::Mlx, &actions)
            .unwrap_err()
            .to_string();
        assert!(err.contains("acting"), "{err}");
        assert!(matches!(
            classify_forward(Mode::Acting, Backend::Reference, &actions).unwrap(),
            ForwardClass::TooManyToAsk { count: 17, .. }
        ));

        // Through speculation_choice: recorded as TooManyToAsk with count 17
        // and no regulator consultation.
        let mut reg =
            RegSide::live(regulator_policy(Mode::Shadow, 2, unit_weights().unwrap()).unwrap());
        reg.event(|r| r.admit(SeqId(1), &[pooled_key()])).unwrap();
        let mut know = Knowledge::new();
        know.measure(1_000_000, 100);
        let choice = speculation_choice(
            Mode::Shadow,
            Backend::Reference,
            &mut reg,
            &know,
            1,
            4,
            4,
            &actions,
        )
        .unwrap();
        assert_eq!(choice.class, ForwardRecordClass::TooManyToAsk);
        assert!(choice.enumerated);
        assert_eq!(choice.option_count, 17);
        assert_eq!(choice.option_digest, digest);
        assert!(choice.regulator_answer.is_none());
        assert!(choice.taken_answer.is_none());
        assert!(choice.hole.is_none());
        assert!(choice.cause.is_none());
        let receipts = match &reg {
            RegSide::Live { log, .. } => log.receipts().len(),
            RegSide::Replay { .. } => 0,
        };
        assert_eq!(receipts, 1, "only admit, no speculation Decision");
    }

    // ---------------------------------------------- packet LENGTH-HISTORY

    /// A pool of 8 pages of 4 tokens, one running request (id 1, prompt 8,
    /// cap 24, so 8 pages at its bound) and one asking (id 2, prompt 4,
    /// cap 4, 2 pages).
    fn two(history: bool) -> Knowledge {
        let mut k = Knowledge::new().with_pool(8, 4);
        if history {
            k = k.with_history();
        }
        k.queued(1, 8, 24);
        k.queued(2, 4, 4);
        k.running.insert(1);
        k
    }

    #[test]
    fn withheld_counts_every_request_at_its_bound_whatever_finished() {
        let mut k = two(false);
        for _ in 0..10 {
            k.finished(&FinishReason::Stop, 2);
        }
        assert!(!k.reads_history());
        assert_eq!(k.counted_len(1).unwrap(), 32);
        // 8 + 2 pages against 8: 2 pages over, 4 tokens each.
        assert_eq!(k.admission_pressure(2).unwrap(), 8);
    }

    #[test]
    fn fewer_than_four_longer_lengths_is_the_bound() {
        let mut k = two(true);
        for n in [5, 6, 7] {
            k.finished(&FinishReason::Stop, n);
        }
        assert_eq!(k.counted_len(1).unwrap(), 32);
        k.finished(&FinishReason::Stop, 8);
        // Four kept: sorted 5 6 7 8, index ceil(12/4) - 1 = 2, so 7.
        assert_eq!(k.counted_len(1).unwrap(), 8 + 7);
        // 4 pages + 2 pages fit in 8: nothing owed.
        assert_eq!(k.admission_pressure(2).unwrap(), 0);
    }

    #[test]
    fn only_lengths_above_what_the_request_has_generated_are_read() {
        let mut k = two(true);
        for n in [2, 3, 4, 9, 10, 11, 12] {
            k.finished(&FinishReason::Stop, n);
        }
        // Nothing generated: 7 kept, index ceil(21/4) - 1 = 5, so 11.
        assert_eq!(k.counted_len(1).unwrap(), 8 + 11);
        // Request 1 has generated 4: 9 10 11 12 are above, index 2, so 11.
        *k.known_len.get_mut(&1).unwrap() += 4;
        assert_eq!(k.counted_len(1).unwrap(), 8 + 11);
        // At 10 generated only 11 and 12 are above: fewer than four.
        *k.known_len.get_mut(&1).unwrap() += 6;
        assert_eq!(k.counted_len(1).unwrap(), 32);
    }

    #[test]
    fn a_capped_length_is_longer_than_any_count_and_predicts_the_bound() {
        let mut k = two(true);
        for _ in 0..3 {
            k.finished(&FinishReason::Stop, 3);
        }
        k.finished(&FinishReason::Length, 24);
        // 3 3 3 MAX, index 2: 3.
        assert_eq!(k.counted_len(1).unwrap(), 8 + 3);
        k.finished(&FinishReason::Length, 16);
        // 3 3 3 MAX MAX, index ceil(15/4) - 1 = 3: MAX, cut to the cap.
        assert_eq!(k.counted_len(1).unwrap(), 32);
        // A prediction is cut to the request's own cap.
        for _ in 0..3 {
            k.finished(&FinishReason::Stop, 20);
        }
        assert_eq!(k.counted_len(2).unwrap(), 4 + 4);
    }

    #[test]
    fn the_history_keeps_the_last_sixty_four() {
        let mut k = two(true);
        for _ in 0..HISTORY_WINDOW {
            k.finished(&FinishReason::Stop, 2);
        }
        assert_eq!(k.counted_len(1).unwrap(), 8 + 2);
        // 64 longer ones push every short one out.
        for _ in 0..HISTORY_WINDOW {
            k.finished(&FinishReason::Stop, 20);
        }
        assert_eq!(k.history.as_ref().unwrap().len(), HISTORY_WINDOW);
        assert_eq!(k.counted_len(1).unwrap(), 8 + 20);
    }

    #[test]
    fn a_length_equal_to_what_the_request_has_generated_is_not_above_it() {
        let mut k = two(true);
        for _ in 0..4 {
            k.finished(&FinishReason::Stop, 4);
        }
        assert_eq!(k.counted_len(1).unwrap(), 8 + 4);
        // Request 1 has generated exactly 4: no kept length is above it.
        *k.known_len.get_mut(&1).unwrap() += 4;
        assert_eq!(k.counted_len(1).unwrap(), 32);
    }

    #[test]
    fn only_a_stop_or_a_length_end_is_kept() {
        let mut k = two(true);
        for reason in [
            FinishReason::Cancelled,
            FinishReason::Deadline,
            FinishReason::Engine(-1),
            FinishReason::StepFailed(-1),
        ] {
            for _ in 0..4 {
                k.finished(&reason, 2);
            }
        }
        assert!(k.history.as_ref().unwrap().is_empty());
        assert_eq!(k.counted_len(1).unwrap(), 32);
        k.finished(&FinishReason::Stop, 2);
        k.finished(&FinishReason::Length, 2);
        assert_eq!(
            k.history
                .as_ref()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![2, u32::MAX]
        );
    }

    #[test]
    fn the_asking_request_is_counted_at_its_prediction_too() {
        // Running: prompt 8, cap 24. Asking: prompt 4, cap 24 (7 pages at
        // its bound, which with the runner's would be over the pool).
        let mut k = Knowledge::new().with_pool(8, 4).with_history();
        k.queued(1, 8, 24);
        k.queued(2, 4, 24);
        k.running.insert(1);
        assert_eq!(k.admission_pressure(2).unwrap(), (8 + 7 - 8) * 4);
        for _ in 0..4 {
            k.finished(&FinishReason::Stop, 4);
        }
        // Runner 12 tokens (3 pages), asker 8 tokens (2 pages): they fit.
        assert_eq!(k.counted_len(2).unwrap(), 4 + 4);
        assert_eq!(k.admission_pressure(2).unwrap(), 0);
    }

    #[test]
    fn the_rules_text_states_the_constants_the_code_uses() {
        // The digest hashes the text, so the text must move with the code.
        assert_eq!(HISTORY_WINDOW, 64);
        assert_eq!(HISTORY_MIN, 4);
        assert!(HISTORY_RULES.contains(&format!("its last {HISTORY_WINDOW} requests")));
        assert!(HISTORY_RULES.contains(&format!("with fewer than {HISTORY_MIN} the prediction")));
    }

    #[test]
    fn the_history_policy_is_named_apart_and_extends_the_acting_rules() {
        assert!(HISTORY_RULES.starts_with(ACTING_RULES));
        assert_ne!(HISTORY_POLICY_NAME, ACTING_POLICY_NAME);
        let shared = |know| {
            Rc::new(RefCell::new(Shared {
                reg: RegSide::live(
                    crate::config::regulator_policy(
                        Mode::Acting,
                        3,
                        crate::config::unit_weights().unwrap(),
                    )
                    .unwrap(),
                ),
                know,
                fault: None,
                backend: Backend::Reference,
                lane: None,
            }))
        };
        let withheld = RegulatedPolicy::over(shared(Knowledge::new()), Mode::Acting, Inner::Lru);
        let in_run = RegulatedPolicy::over(
            shared(Knowledge::new().with_history()),
            Mode::Acting,
            Inner::Lru,
        );
        assert_eq!(withheld.id().name, ACTING_POLICY_NAME);
        assert_eq!(withheld.id().version, ACTING_POLICY_VERSION);
        assert_eq!(withheld.rules(), ACTING_RULES);
        assert_eq!(in_run.id().name, HISTORY_POLICY_NAME);
        assert_eq!(in_run.rules(), HISTORY_RULES);
        assert_ne!(
            om_sched::policy::policy_digest(&withheld),
            om_sched::policy::policy_digest(&in_run)
        );
        assert_eq!(
            om_sched::policy::policy_digest(&in_run),
            om_sched::policy::policy_digest_of(
                HISTORY_POLICY_NAME,
                HISTORY_POLICY_VERSION,
                HISTORY_RULES,
                None
            )
        );
    }

    // ------------------------------------------------- packet SC-1: reuse

    fn reuse_policy(mode: Mode) -> (RegulatedPolicy, Rc<RefCell<Shared>>) {
        let reg = RegSide::live(regulator_policy(mode, 4, unit_weights().unwrap()).unwrap());
        let mut know = Knowledge::new().with_pool(64, 4);
        know.measure(1_000_000, 100);
        let shared = Rc::new(RefCell::new(Shared {
            reg,
            know,
            fault: None,
            backend: Backend::Reference,
            lane: None,
        }));
        (
            RegulatedPolicy::over(Rc::clone(&shared), mode, Inner::Reuse),
            shared,
        )
    }

    fn receipts(shared: &Rc<RefCell<Shared>>) -> usize {
        let sh = shared.borrow();
        let RegSide::Live { log, .. } = &sh.reg else {
            panic!("live");
        };
        log.receipts().len()
    }

    fn rv(
        seq_id: u64,
        computed: u32,
        times_preempted: u32,
        steps: u32,
    ) -> om_sched::policy::RunView {
        om_sched::policy::RunView {
            seq_id,
            pages_held: computed.div_ceil(4),
            generated: 0,
            times_preempted,
            computed,
            steps,
            class: 0,
        }
    }

    #[test]
    fn over_fcfs_reuse_the_regulator_is_offered_both_victims_and_ranks_by_expected_loss() {
        // The default (last admitted, 40 tokens) against fcfs-reuse's (8).
        let c = [rv(1, 8, 0, 0), rv(2, 40, 0, 0)];
        let view = PreemptView {
            growing: 9,
            candidates: &c,
            grower: rv(9, 4, 0, 0),
            step_empty: true,
        };
        for mode in [Mode::Shadow, Mode::Acting] {
            let (p, shared) = reuse_policy(mode);
            assert_eq!(p.preempt(&view), Some(0), "{mode:?}");
            assert_eq!(receipts(&shared), 1, "{mode:?}: one decision asked");
            assert!(shared.borrow().fault.is_none());
        }
        // The default's victim protected: it is not offered, nothing asked.
        let c = [rv(1, 8, 0, 0), rv(2, 40, 1, 2)];
        let (p, shared) = reuse_policy(Mode::Acting);
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 9,
                candidates: &c,
                grower: rv(9, 4, 0, 0),
                step_empty: true,
            }),
            Some(0)
        );
        assert_eq!(receipts(&shared), 0);
        // One victim for both rules: nothing asked.
        let c = [rv(1, 40, 0, 0), rv(2, 8, 0, 0)];
        let (p, shared) = reuse_policy(Mode::Shadow);
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 9,
                candidates: &c,
                grower: rv(9, 4, 0, 0),
                step_empty: true,
            }),
            Some(1)
        );
        assert_eq!(receipts(&shared), 0);
        // Off answers fcfs-reuse's victim and asks nothing either.
        let c = [rv(1, 8, 0, 0), rv(2, 40, 0, 0)];
        let (p, _) = reuse_policy(Mode::Off);
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 9,
                candidates: &c,
                grower: rv(9, 4, 0, 0),
                step_empty: true,
            }),
            Some(0)
        );
    }

    #[test]
    fn over_fcfs_reuse_off_and_shadow_report_fcfs_reuse_and_acting_its_own_name() {
        for mode in [Mode::Off, Mode::Shadow] {
            let (p, _) = reuse_policy(mode);
            assert_eq!(p.id(), FcfsReuse.id());
            assert_eq!(p.rules(), FcfsReuse.rules());
        }
        let (p, _) = reuse_policy(Mode::Acting);
        assert_eq!(p.id().name, REUSE_ACTING_POLICY_NAME);
        assert_eq!(p.rules(), REUSE_ACTING_RULES);
        assert!(REUSE_ACTING_RULES.contains("option 0 is fcfs-reuse's victim"));
        // The shrink is fcfs-reuse's in every mode.
        let v = ShrinkView {
            seq_id: 1,
            asked: 8,
            fits: 2,
            pending: 30,
        };
        assert_eq!(p.shrink(&v), Some(2));
        let (lru, _) = policy();
        assert_eq!(lru.shrink(&v), None);
    }

    /// Packet SC-1b. The price of an eviction option: P x page_tokens summed
    /// and rounded, and the binary entropy of each P summed.
    #[test]
    fn an_eviction_option_is_priced_at_expected_recompute_and_expected_surprise() {
        use om_sched::abi::PageRef;
        use om_sched::policy::{PageMeta, Placement, ReuseCalibration};
        let m = |index: u32, last_access: u64, hits: u64| PageMeta {
            page: PageRef {
                index,
                generation: 1,
            },
            hash: [index as u8; 32],
            last_access,
            hits,
            prefix_depth: 0,
        };
        // now 10: page 0 has P = 1/4 (hits 0, age 2), page 1 P = 1/2 (age 0).
        let cands = [m(0, 8, 0), m(1, 10, 0)];
        let cal = ReuseCalibration::new();
        let view = EvictionView {
            need: 2,
            candidates: &cands,
            now: 10,
            page_tokens: 16,
            calibration: &cal,
            class: 0,
        };
        let v = |candidate| Victim {
            candidate,
            placement: Placement::Host,
        };
        let (tokens, error) = eviction_price(&view, &[v(0), v(1)], Predictor::Cells).unwrap();
        assert_eq!(tokens, 12);
        let h = |p: f64| -(p * p.ln() + (1.0 - p) * (1.0 - p).ln());
        assert!(
            (error.to_f64() - (h(0.25) + h(0.5))).abs() < 1e-6,
            "{}",
            error.to_f64()
        );
        let (tokens, _) = eviction_price(&view, &[v(0)], Predictor::Laplace).unwrap();
        assert_eq!(tokens, 4);
        let e = eviction_price(&view, &[v(5)], Predictor::Laplace)
            .unwrap_err()
            .to_string();
        assert!(e.contains("a victim is not a candidate"), "{e}");
    }
}
