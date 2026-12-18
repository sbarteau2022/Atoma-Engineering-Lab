//! The scheduler's policy with the regulator attached at its four decision
//! points.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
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
//! # Acting only on lossless options (G-REG-5, packet T-A)
//!
//! In `Acting`, before the regulator is asked at any point, every option of
//! the decision, the default included, must be in its point's lossless set
//! on the executor the run uses ([`om_ir::regulator::acting_lossless`]):
//! the [`om_ir::regulator::ForwardPolicy`] sets for a speculation option,
//! [`om_ir::regulator::ScheduleField::lossless`] for the three scheduler
//! points. Then the regulator's choice is taken, and whichever it is, the
//! bytes of every reply are the default's. When an option is outside, the
//! decision is refused by name (the point, the option, the field and the
//! open fact) and the driver stops after the input; no option outside a set
//! is ever handed to the regulator in `Acting`. `Off` and `Shadow` return the
//! default and are not gated. On the reference executor the scheduler points
//! act; on MLX their sets are the default alone and acting there is refused;
//! a speculation set of two or more options is refused on every executor,
//! since every draft is outside the `draft` set today.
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
//!
//! # Speculation
//!
//! How far to speculate is not a method of [`om_sched::Policy`]. Prefill
//! steps are not enumerated as decode steps (`ForwardRecordClass::Prefill`).
//! At each decode step the driver asks
//! [`om_intel::speculation::speculation_options`]. Off writes no record. A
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
//! the engine runs; every draft is outside the `draft` lossless set, so today
//! the gate refuses it naming `field=draft` and the hole U-1/G-INF-3. Were a
//! set to widen, an acting choice of a draft is still refused by name: this
//! driver builds no plan with drafts.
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
//! currently offers two or more `Phase::Verify` options (`H-KERNEL-01`), so
//! a full driver run reaching multi-option `Speculation` regulator
//! consultation is blocked on `H-KERNEL-01` rather than faked with
//! invented kernel entries. `speculation_choice` itself is exercised
//! directly on real `PlanAction`s and a live `Regulator`, and the driver
//! path will consult the regulator automatically once `native/` registers
//! verify kernels.

use crate::record::ForwardRecordClass;
use om_ir::harness::Digest32;
use om_ir::regulator::{
    acting_lossless, Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, SeqId,
    Subject, Verdict, MAX_OPTIONS, Q32_31,
};
use om_ir::substrate::Backend;
use om_ir::OmError;
use om_regulator::operator::pooled_key;
use om_regulator::{Receipt, Regulator, RegulatorLog};
use om_sched::abi::pages_needed;
use om_sched::policy::{
    Admission, AdmissionView, EvictionView, PolicyId, PreemptView, SeqView, Take, Victim,
};
use om_sched::{FcfsLazyLru, Policy};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

pub(crate) fn refuse(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// The name an acting regulated policy reports.
pub const ACTING_POLICY_NAME: &str = "fcfs-lazy-lru+regulated";
/// The version an acting regulated policy reports.
pub const ACTING_POLICY_VERSION: u32 = 4;

const ACTING_RULES: &str = "\
the default policy fcfs-lazy-lru asks first and its answer is the default option of every decision; \
once the engine has produced one timeline, a decision with two or more options is handed to the regulator and the regulator's choice is the answer, \
only if every option is in its point's lossless set on the run's executor (om_ir::regulator::acting_lossless), and otherwise the decision is refused by name and the driver stops; \
every option is priced at the engine tokens still owed to finish what the decision is about, with the recompute the option is expected to force, and at the measured microseconds of those tokens; no option is priced at the present step alone; \
admission: admit or hold the front request (asked only while a sequence is running); both owe the request's uncached prompt tokens and its first pages; admit also owes page_tokens times the pages by which the running requests and this one, each at ceil((prompt + max_new_tokens) / page_tokens), exceed the pool; \
take: q, q/2 or 1 query tokens for a prefill of a non-recurrent, unaligned sequence, each owing the prefill's pending tokens and their pages, so they tie and the default stands; \
evict: all, half or one of the victims the default chose, in its order, each owing the pages wanted, so they tie and the default stands; \
preempt: acting is not asked and the default's victim stands; in shadow, any other running sequence, one option per distinct page count, priced at the tokens the victim has computed and would recompute, pages freed not counted (acted on, that price lost tokens to the default on one case); \
predicted error 0; ties go to the default";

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
}

impl Knowledge {
    pub fn new() -> Knowledge {
        Knowledge {
            steps_ok: 0,
            wall_ns: 0,
            tokens: 0,
            known_len: BTreeMap::new(),
            final_len: BTreeMap::new(),
            running: BTreeSet::new(),
            pool: None,
        }
    }

    /// States the engine's pool: `page_count` pages of `page_tokens` tokens.
    pub fn with_pool(mut self, page_count: u32, page_tokens: u32) -> Knowledge {
        self.pool = Some((page_count, page_tokens));
        self
    }

    /// A request entered the queue with this prompt and this bound.
    pub fn queued(&mut self, request: u64, prompt_len: u32, max_new_tokens: u32) {
        self.known_len.insert(request, prompt_len);
        self.final_len
            .insert(request, prompt_len.saturating_add(max_new_tokens));
    }

    /// A request ended: nothing about it is kept.
    pub fn ended(&mut self, request: u64) {
        self.known_len.remove(&request);
        self.final_len.remove(&request);
        self.running.remove(&request);
    }

    /// Tokens of recompute that admitting `request` is expected to force:
    /// `page_tokens` times the pages by which the running requests and this
    /// one, each at its bound, exceed the pool. Zero when they fit.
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
            let Some(len) = self.final_len.get(r) else {
                return Err(refuse(
                    "drive.policy",
                    "the policy has no length bound for a request it must count",
                    format!("request={r}"),
                ));
            };
            demand += u64::from(pages_needed(*len, 0, page_tokens));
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
    /// Returns the verdict. Replaying, the costs are the logged decision's
    /// (measured microseconds do not reproduce), the actions and the subject
    /// are the replay's own and must match the logged ones.
    pub fn decide(
        &mut self,
        subject: Subject,
        point: DecisionPoint,
        options: &[(PlanAction, PlanCost)],
    ) -> Result<Verdict, OmError> {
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
                Ok(decided.verdict)
            }
        }
    }

    /// Whether `(seq, key)` is admitted in the regulator.
    pub fn is_live(&self, seq: SeqId, key: om_ir::regulator::ProposerKey) -> bool {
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

fn cost(tokens: u64, micros: u64, pages: u32) -> PlanCost {
    PlanCost {
        expected_tokens: tokens,
        expected_micros: micros,
        pages,
        predicted_error: Q32_31::ZERO,
        info_gain: None,
    }
}

/// Domain of [`option_set_digest`]. The bytes that follow are the actions
/// sorted, so the digest is the set's and not the list's.
const OPTION_SET_DOMAIN: &[u8] = b"om-drive-forward-option-set-v1";

/// Canonical bytes of one action, the tags of `om_ir::regulator`'s encoding.
fn action_bytes(action: PlanAction) -> Vec<u8> {
    match action {
        PlanAction::Admit { requests } => {
            let mut b = vec![0x01];
            b.extend_from_slice(&requests.to_le_bytes());
            b
        }
        PlanAction::StepBudget { tokens } => {
            let mut b = vec![0x02];
            b.extend_from_slice(&tokens.to_le_bytes());
            b
        }
        PlanAction::Pages { keep, spill } => {
            let mut b = vec![0x03];
            b.extend_from_slice(&keep.to_le_bytes());
            b.extend_from_slice(&spill.to_le_bytes());
            b
        }
        PlanAction::Speculate { draft_len, lanes } => vec![0x04, draft_len, lanes],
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
/// first gated: an option outside the [`om_ir::regulator::ForwardPolicy`]
/// lossless sets is refused, naming the option, its field and the open fact
/// (today every draft is, at field `draft`). A count below two is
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
        let PlanAction::Speculate { draft_len, lanes } = *action else {
            return Err(refuse(
                "drive.forward",
                "a speculation option is not a draft",
                format!("seq={seq}, action={action:?}"),
            ));
        };
        if lanes != 0 {
            return Ok(absent);
        }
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
        // Reached only if a forward lossless set widens: the plan the
        // scheduler built has no drafts, and this driver builds none.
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

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        let default = self.inner.preempt(view);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{regulator_policy, unit_weights};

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
        for backend in [Backend::Reference, Backend::Mlx] {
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
        // Acting on 17 options is still refused.
        let err = classify_forward(Mode::Acting, Backend::Reference, &actions)
            .unwrap_err()
            .to_string();
        assert!(err.contains("acting"), "{err}");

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
}
