//! The frontier loop: stages under owner approval, a pinned preregistration,
//! a baseline, then brigade cycles of isolated orders (C85 to C98).
//!
//! Provenance: written in this repository for packet PH-3 (ONE_MIND.md
//! §8.4.8) against rules C85 to C99 of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` and their rulings in §3.6;
//! the shape (stages, gates, orders, reviewer, strikes, budgets) is that of
//! PLE-Harness `frontier/pipeline.py` @ `8dc2ff0b39`, read, not carried.
//!
//! # How a run goes
//!
//! [`run`] opens the goal's log, or creates it with an `Open` entry, folds the
//! entries into a [`Progress`], and takes the one next step the progress
//! calls for, appending what the step did. It repeats until the log closes
//! or a stage waits for the owner. Which step comes next is read from the log,
//! so a run killed between two appends resumes from its receipts: the steps
//! already logged are not redone, and a step that was cut off is redone from
//! the start. A kill inside an append can leave a frame cut short, which
//! opening the log refuses (see [`crate::log`]). A merge is the one step that
//! changes the target before its entry is written; its `MergeIntent` entry is
//! written first, and a resumed run puts the intent's snapshot back before it
//! writes the reviewed change again.
//!
//! # Rulings recorded here (each is reversible; none is the owner's)
//!
//! - Stage checks are typed (C86 a): research names at least
//!   [`MIN_SOURCES`] distinct source receipts; a change any stage made to the
//!   target is restored, and for research and audit it fails the attempt;
//!   design
//!   and preregistration write at least [`MIN_DOCUMENT_BYTES`]; the
//!   preregistration is typed and meets C88; a required skill must be among
//!   the skills the answer says it loaded and pinned when the goal opened.
//! - An attempt that fails its checks, or that the owner rejects, counts
//!   against [`MAX_ATTEMPTS`]. The next attempt is shown the reason of a
//!   failed answer, an invalid preregistration or a rejection; after the
//!   other failed checks it is told which check failed and by how much
//!   (sources named, bytes written, the skill not loaded, a changed target).
//! - BLOCKED is a typed answer (C87 a); a blocked stage, plan or order closes
//!   the run `Blocked` with the decision needed.
//! - The reviewer fails closed (C95 a): an error or no verdict is a
//!   rejection.
//! - A port error other than the reviewer's is returned to the caller as is,
//!   with nothing logged for the step; the run resumes from the log. A stage
//!   port that errs leaves its changes to the target in place.
//! - The merge writes the bytes the reviewer read. After an order's gates the
//!   copy is read again, and a gate that changed a file that is not build
//!   output ([`crate::tree::build_output`]) voids the order. Before the merge
//!   the target is read again, and nothing is merged when it is not what the
//!   copy was made from. A resumed merge refuses a path that is neither as
//!   before nor as after.
//! - Token and time budgets are checked before a stage attempt, a redesign, a
//!   plan, an order and a new round (C98 a); a review has no check of its
//!   own. 0 means unlimited and is recorded as such in `Open`.

use crate::codec::{refuse, sha};
use crate::gates::{check_gates, check_readings, regressed, visible, visible_pass, GateRunner};
use crate::log::{Blobs, FrontierLog};
use crate::skills::SkillSet;
use crate::tree::{self, Tree, LOOP_DIR};
use crate::types::*;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fs;
use std::path::{Path, PathBuf};

/// Attempts a stage or a plan may take (C85, C92).
pub const MAX_ATTEMPTS: u8 = 3;
/// Distinct sources a research stage must name (C86).
pub const MIN_SOURCES: usize = 3;
/// Shortest design or preregistration document, in bytes (C86).
pub const MIN_DOCUMENT_BYTES: usize = 200;
/// Most orders in one plan (C92).
pub const MAX_ORDERS: usize = 4;
/// Cycles without a kept order before a redesign (C97).
pub const STRIKES_BEFORE_REDESIGN: u32 = 2;
/// The contract file written into every order's copy (C93).
pub const CONTRACT_FILE: &str = "FRONTIER_CONTRACT.md";

/// What a goal is opened with.
#[derive(Clone, Debug)]
pub struct GoalSpec {
    /// A resumed run refuses a goal whose digest is not the logged one.
    pub goal: Vec<u8>,
    pub entry: EntryReason,
    /// Most brigade cycles; 0 runs none. This and the two budgets are read
    /// only when the goal opens; a resumed run uses the logged values.
    pub max_rounds: u32,
    /// Tokens the ports may report before the run is capped; 0 is unlimited.
    pub max_tokens: u64,
    /// Agent time the ports may report, in milliseconds, not wall time; 0 is
    /// unlimited.
    pub max_millis: u64,
    /// Skills pinned when the goal opens, by name.
    pub skills: Vec<String>,
    /// A skill research must have loaded (C105: `deep-research` in the
    /// Python). It must also be in `skills`. `None`: no requirement.
    pub research_skill: Option<String>,
    /// A skill design and preregistration must have loaded (C105:
    /// `math-olympiad-unified` in the Python). `None`: no requirement.
    pub math_skill: Option<String>,
}

/// What a stage port is asked.
pub struct StageRequest<'a> {
    pub stage: Stage,
    pub attempt: u8,
    pub goal: &'a [u8],
    /// Why the last attempt of this stage failed or was rejected, where the
    /// log keeps a reason (see the module text).
    pub feedback: Option<Vec<u8>>,
    /// The approved documents of the earlier stages.
    pub approved: Vec<(Stage, Vec<u8>)>,
    pub skills: &'a SkillSet,
    /// The target, to read. A change is undone; research and audit also fail
    /// for it.
    pub target: &'a Path,
}

/// A stage port's answer.
#[derive(Clone, Debug)]
pub enum StageAnswer {
    Document {
        text: Vec<u8>,
        sources: Vec<SourceReceipt>,
        skills_loaded: Vec<String>,
        /// The typed preregistration; required of the preregistration stage.
        prereg: Option<Prereg>,
        usage: Usage,
    },
    Failed {
        reason: Vec<u8>,
        usage: Usage,
    },
    Blocked {
        decision: Vec<u8>,
        usage: Usage,
    },
}

/// What the orchestrator is asked.
pub struct PlanRequest<'a> {
    pub round: u32,
    pub attempt: u8,
    pub goal: &'a [u8],
    /// The visible gates' readings on the target (holdouts left out, C90).
    pub report: Vec<GateReading>,
    pub scope: &'a [Vec<u8>],
    pub failed_signatures: &'a [Digest32],
    pub feedback: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub enum PlanAnswer {
    Orders { orders: Vec<Order>, usage: Usage },
    Blocked { decision: Vec<u8>, usage: Usage },
}

/// What a worker is asked: the order without its holdout gates
/// ([`Order::shown`]) and its pinned contract.
pub struct OrderRequest<'a> {
    pub round: u32,
    pub order: &'a Order,
    pub contract: &'a [u8],
}

#[derive(Clone, Debug)]
pub enum WorkAnswer {
    Submitted { summary: Vec<u8>, usage: Usage },
    Failed { reason: Vec<u8>, usage: Usage },
    Blocked { decision: Vec<u8>, usage: Usage },
}

/// What the reviewer is shown (C95).
pub struct ReviewRequest<'a> {
    pub contract: &'a [u8],
    pub preregistration: &'a [u8],
    pub summary: &'a [u8],
    /// Changed paths with their new bytes (`None`: deleted).
    pub changes: Vec<(String, Option<Vec<u8>>)>,
}

#[derive(Clone, Debug)]
pub struct ReviewVerdict {
    pub approve: bool,
    pub reason: Vec<u8>,
    pub usage: Usage,
}

/// The seats of the loop, meant to be agent runs of `om-harness` behind a
/// model and the owner's answers. No such implementation exists yet (hole
/// H-HARNESS-01), so a caller supplies its own ports.
pub trait FrontierPorts {
    fn stage(&mut self, req: &StageRequest) -> Result<StageAnswer, OmError>;
    /// The owner's answer; `Ok(None)` is "not yet" and pauses the run.
    fn approve(
        &mut self,
        stage: Stage,
        attempt: u8,
        document: &[u8],
    ) -> Result<Option<Approval>, OmError>;
    /// Asked after `approve` returned `Rejected`. This text is logged as the
    /// reason; the digest `approve` gave is not used.
    fn approval_reason(&mut self, _stage: Stage, _attempt: u8) -> Vec<u8> {
        Vec::new()
    }
    fn plan(&mut self, req: &PlanRequest) -> Result<PlanAnswer, OmError>;
    /// Change files in `copy`, the order's isolated copy of the target.
    ///
    /// Whoever puts a model behind this must keep its tools inside `copy`.
    /// The copy lies in the loop's own folder, where the log and the blobs
    /// hold what every gate read, the holdouts too. And the copy is the whole
    /// target: a holdout gate whose program must stay unseen has to keep it
    /// outside the target.
    fn work(&mut self, req: &OrderRequest, copy: &Path) -> Result<WorkAnswer, OmError>;
    /// `Ok(None)` and `Err` are both "no usable verdict" (C95 a).
    fn review(&mut self, req: &ReviewRequest) -> Result<Option<ReviewVerdict>, OmError>;
    /// The text of an amendment to DESIGN.md (C97).
    fn redesign(
        &mut self,
        round: u32,
        design: &[u8],
        lessons: &[Vec<u8>],
    ) -> Result<(Vec<u8>, Usage), OmError>;
}

/// How a call of [`run`] ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunEnd {
    Closed(Status),
    /// A stage result waits for the owner.
    AwaitingApproval(Stage),
}

/// Everything the log says, folded.
#[derive(Clone, Debug, Default)]
pub struct Progress {
    pub goal: Option<Digest32>,
    pub max_rounds: u32,
    pub max_tokens: u64,
    pub max_millis: u64,
    pub used: Usage,
    /// Per stage: attempts, failed attempts, approved document digest,
    /// last attempt passed its checks and awaits a decision.
    pub stages: [StageProgress; 4],
    /// The approved preregistration document and its typed encoding.
    pub pinned: Option<(Digest32, Digest32)>,
    pub baseline: Option<Vec<GateReading>>,
    /// Latest readings of the preregistered gates on the target.
    pub reference: Vec<GateReading>,
    pub round: u32,
    pub cycle_open: bool,
    pub redesigned: bool,
    pub strikes: u32,
    pub plan_attempts: u8,
    pub plan_feedback: Option<Digest32>,
    pub orders: Option<Vec<Digest32>>,
    pub done: Vec<Vec<u8>>,
    pub kept_this_round: bool,
    pub failed_signatures: Vec<Digest32>,
    /// Every failed order so far, for the redesigner (C97).
    pub lessons: Vec<Lesson>,
    /// The DESIGN.md amendments so far, by round and text digest.
    pub amendments: Vec<(u32, Digest32)>,
    /// A merge logged and not yet finished: round, order id, the target's
    /// snapshot and the order's usage.
    pub intent: Option<(u32, Vec<u8>, Digest32, Usage)>,
    pub closed: Option<Status>,
}

/// A failed order, for the redesigner.
#[derive(Clone, Debug)]
pub struct Lesson {
    pub order: Vec<u8>,
    pub verdict: OrderVerdict,
    /// What the gates said, when a gate decided the verdict. It is read from
    /// the visible readings alone: the verdict's own reason may name a
    /// holdout gate and its values, which no model is shown (C90 a).
    pub gates: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct StageProgress {
    pub attempts: u8,
    pub failed: u8,
    pub approved: Option<Digest32>,
    /// The approved attempt's typed preregistration (preregistration only).
    pub approved_typed: Option<Digest32>,
    /// A passed attempt the owner has not answered: its number, document and
    /// typed preregistration.
    pub awaiting: Option<(u8, Digest32, Option<Digest32>)>,
    /// Why the last attempt did not pass, for the next attempt.
    pub feedback: Option<StageFeedback>,
}

/// Why a stage attempt did not pass. A reason someone wrote is a stored blob;
/// a check the frontier made itself is worded from the check already in the
/// log, so nothing new is stored and a run recorded earlier tells its next
/// attempt the same words.
#[derive(Clone, Debug)]
pub enum StageFeedback {
    /// The worker's report, the preregistration check's or the owner's reason.
    Written(Digest32),
    /// TooFewSources, TargetChanged, DocumentShort or SkillMissing.
    Check(StageCheck),
}

impl StageFeedback {
    fn text(&self, blobs: &Blobs) -> Result<Vec<u8>, OmError> {
        let said = match self {
            StageFeedback::Written(d) => return blobs.get(d),
            StageFeedback::Check(StageCheck::TooFewSources(n)) => {
                format!("the research named {n} distinct sources; it needs at least {MIN_SOURCES}")
            }
            StageFeedback::Check(StageCheck::TargetChanged) => "the attempt changed a file of the \
                target; research and audit leave the target as it is (the change was put back)"
                .to_string(),
            StageFeedback::Check(StageCheck::DocumentShort(n)) => {
                format!("the document is {n} bytes; it needs at least {MIN_DOCUMENT_BYTES}")
            }
            StageFeedback::Check(StageCheck::SkillMissing(name)) => format!(
                "the attempt did not load the skill `{}` at its pinned digest",
                String::from_utf8_lossy(name)
            ),
            StageFeedback::Check(c) => {
                return Err(refuse(
                    "a stage check with no feedback of its own",
                    format!("{c:?}"),
                ))
            }
        };
        Ok(said.into_bytes())
    }
}

fn add(u: &mut Usage, x: &Usage) {
    u.tokens = u.tokens.saturating_add(x.tokens);
    u.millis = u.millis.saturating_add(x.millis);
}

impl Progress {
    pub fn fold(entries: &[crate::log::Entry]) -> Progress {
        let mut p = Progress::default();
        for e in entries {
            p.apply_entry(&e.event);
        }
        p
    }

    /// Apply one log entry to this progress, dispatching to a handler per
    /// event variant.
    fn apply_entry(&mut self, event: &Event) {
        use crate::types::Event;
        match event {
            Event::Open {
                goal,
                max_rounds,
                max_tokens,
                max_millis,
                ..
            } => self.apply_open(*goal, *max_rounds, *max_tokens, *max_millis),
            Event::StageAttempt {
                stage,
                attempt,
                document,
                typed,
                usage,
                check,
                ..
            } => self.apply_stage_attempt(*stage, *attempt, *document, *typed, usage, check),
            Event::Decision {
                stage, approval, ..
            } => self.apply_decision(*stage, approval),
            Event::Pinned { document, prereg } => self.apply_pinned(*document, *prereg),
            Event::Baseline { readings } => self.apply_baseline(readings),
            Event::CycleStart { round, readings } => self.apply_cycle_start(*round, readings),
            Event::Redesign {
                round,
                amendment,
                usage,
            } => self.apply_redesign(*round, *amendment, usage),
            Event::Plan {
                attempt,
                orders,
                refused,
                usage,
                ..
            } => self.apply_plan(*attempt, orders, refused, usage),
            Event::MergeIntent {
                round,
                order,
                snapshot,
                usage,
            } => self.apply_merge_intent(*round, order, *snapshot, *usage),
            Event::OrderDone {
                order,
                signature,
                verdict,
                usage,
                readings,
                ..
            } => self.apply_order_done(order, *signature, verdict, usage, readings),
            Event::CycleEnd { strikes, .. } => self.apply_cycle_end(*strikes),
            Event::Close { status } => self.apply_close(status),
        }
    }

    fn apply_open(&mut self, goal: Digest32, max_rounds: u32, max_tokens: u64, max_millis: u64) {
        self.goal = Some(goal);
        self.max_rounds = max_rounds;
        self.max_tokens = max_tokens;
        self.max_millis = max_millis;
    }

    fn apply_stage_attempt(
        &mut self,
        stage: Stage,
        attempt: u8,
        document: Digest32,
        typed: Option<Digest32>,
        usage: &Usage,
        check: &StageCheck,
    ) {
        add(&mut self.used, usage);
        let s = &mut self.stages[stage as usize];
        s.attempts = attempt;
        match check {
            StageCheck::Passed => s.awaiting = Some((attempt, document, typed)),
            StageCheck::AttemptFailed(r) | StageCheck::PreregInvalid(r) => {
                s.failed += 1;
                s.feedback = Some(StageFeedback::Written(*r));
            }
            other => {
                s.failed += 1;
                s.feedback = Some(StageFeedback::Check(other.clone()));
            }
        }
    }

    fn apply_decision(&mut self, stage: Stage, approval: &Approval) {
        let s = &mut self.stages[stage as usize];
        let got = s.awaiting.take();
        match approval {
            Approval::Approved => {
                s.approved = got.map(|(_, d, _)| d);
                s.approved_typed = got.and_then(|(_, _, t)| t);
            }
            Approval::Rejected(r) => {
                s.failed += 1;
                s.feedback = Some(StageFeedback::Written(*r));
            }
        }
    }

    fn apply_pinned(&mut self, document: Digest32, prereg: Digest32) {
        self.pinned = Some((document, prereg));
    }

    fn apply_baseline(&mut self, readings: &[GateReading]) {
        self.baseline = Some(readings.to_vec());
        self.reference = readings.to_vec();
    }

    fn apply_cycle_start(&mut self, round: u32, readings: &[GateReading]) {
        self.round = round;
        self.cycle_open = true;
        self.redesigned = false;
        self.plan_attempts = 0;
        self.plan_feedback = None;
        self.orders = None;
        self.done.clear();
        self.kept_this_round = false;
        self.reference = readings.to_vec();
    }

    fn apply_redesign(&mut self, round: u32, amendment: Digest32, usage: &Usage) {
        add(&mut self.used, usage);
        self.amendments.push((round, amendment));
        self.redesigned = true;
        self.strikes = 0;
    }

    fn apply_plan(
        &mut self,
        attempt: u8,
        orders: &[Digest32],
        refused: &Option<Digest32>,
        usage: &Usage,
    ) {
        add(&mut self.used, usage);
        self.plan_attempts = attempt;
        match refused {
            None => self.orders = Some(orders.to_vec()),
            Some(r) => self.plan_feedback = Some(*r),
        }
    }

    fn apply_merge_intent(&mut self, round: u32, order: &[u8], snapshot: Digest32, usage: Usage) {
        self.intent = Some((round, order.to_vec(), snapshot, usage));
    }

    fn apply_order_done(
        &mut self,
        order: &[u8],
        signature: Digest32,
        verdict: &OrderVerdict,
        usage: &Usage,
        readings: &[GateReading],
    ) {
        add(&mut self.used, usage);
        self.intent = None;
        self.done.push(order.to_vec());
        if *verdict == OrderVerdict::Kept {
            self.kept_this_round = true;
            self.reference = readings.to_vec();
        } else {
            self.failed_signatures.push(signature);
            self.lessons.push(Lesson {
                order: order.to_vec(),
                verdict: verdict.clone(),
                gates: self.gate_lesson(verdict, readings),
            });
        }
    }

    /// What the visible gates say about a verdict a gate decided. When only a
    /// holdout decided it, the text says that none of those shown did.
    fn gate_lesson(&self, verdict: &OrderVerdict, readings: &[GateReading]) -> Option<String> {
        let now = visible(readings);
        match verdict {
            OrderVerdict::RolledBack(_) => {
                let baseline = self.baseline.as_deref().unwrap_or_default();
                Some(
                    regressed(&visible(&self.reference), &now, baseline)
                        .unwrap_or_else(|| "none of the gates shown regressed".into()),
                )
            }
            OrderVerdict::GateFailed(_) => Some(match now.iter().find(|r| !r.passed) {
                Some(r) => String::from_utf8_lossy(&r.name).into_owned(),
                None => "none of the gates its contract names failed".into(),
            }),
            _ => None,
        }
    }

    fn apply_cycle_end(&mut self, strikes: u32) {
        self.cycle_open = false;
        self.strikes = strikes;
    }

    fn apply_close(&mut self, status: &Status) {
        self.closed = Some(status.clone());
    }

    fn over_budget(&self) -> bool {
        (self.max_tokens > 0 && self.used.tokens >= self.max_tokens)
            || (self.max_millis > 0 && self.used.millis >= self.max_millis)
    }
}

struct Ctx<'a> {
    target: PathBuf,
    dir: PathBuf,
    log: FrontierLog,
    blobs: Blobs,
    skills: &'a SkillSet,
    spec: &'a GoalSpec,
}

impl Ctx<'_> {
    fn close(&mut self, status: Status) -> Result<RunEnd, OmError> {
        self.log.append(Event::Close {
            status: status.clone(),
        })?;
        crate::views::write_views(&self.dir, &self.log, &self.blobs)?;
        Ok(RunEnd::Closed(status))
    }
    fn blocked(&mut self, why: &[u8]) -> Result<RunEnd, OmError> {
        let d = self.blobs.put(why)?;
        self.close(Status::Blocked(d))
    }
    fn text(&self, d: &Digest32) -> Result<Vec<u8>, OmError> {
        self.blobs.get(d)
    }
    fn prereg(&self, p: &Progress) -> Result<Prereg, OmError> {
        let (_, pd) = p
            .pinned
            .ok_or_else(|| refuse("no preregistration is pinned", "cycle"))?;
        decode_prereg(&self.blobs.get(&pd)?)
    }
}

/// The loop folder of a target.
pub fn loop_dir(target: &Path) -> PathBuf {
    target.join(LOOP_DIR)
}

/// Run the goal of `target` until it closes or waits for the owner.
///
/// `skills` must hold the folders to search; the goal's skills are pinned
/// into it when the goal opens. On resume they are re-pinned from the log
/// only if the set has no pin yet. GOAL.md and LOG.md are written when this
/// returns `Ok`.
pub fn run(
    target: &Path,
    spec: &GoalSpec,
    skills: &mut SkillSet,
    ports: &mut dyn FrontierPorts,
    gates: &mut dyn GateRunner,
) -> Result<RunEnd, OmError> {
    // The loop writes this name into every copy and takes it out again.
    if target.join(CONTRACT_FILE).symlink_metadata().is_ok() {
        return Err(refuse(
            "the target has a file of the order contract's name",
            CONTRACT_FILE,
        ));
    }
    let dir = loop_dir(target);
    fs::create_dir_all(&dir).map_err(|e| refuse("cannot create the loop folder", e))?;
    let blobs = Blobs::open(&dir)?;
    let log = match FrontierLog::open(&dir)? {
        Some(l) => {
            match &l.entries()[0].event {
                Event::Open {
                    goal, skills: pins, ..
                } => {
                    if *goal != sha(&spec.goal) {
                        return Err(refuse("the target's log is for another goal", "open"));
                    }
                    if skills.pinned().is_empty() {
                        for (n, d) in pins {
                            skills.pin_at(n, *d);
                        }
                    }
                }
                _ => return Err(refuse("the first entry is not Open", "open")),
            }
            l
        }
        None => {
            let mut pins = Vec::new();
            for n in &spec.skills {
                let d = skills.pin(n)?;
                pins.push((n.as_bytes().to_vec(), d));
            }
            blobs.put(&spec.goal)?;
            FrontierLog::create(
                &dir,
                Event::Open {
                    goal: sha(&spec.goal),
                    entry: spec.entry,
                    max_rounds: spec.max_rounds,
                    max_tokens: spec.max_tokens,
                    max_millis: spec.max_millis,
                    skills: pins,
                },
            )?
        }
    };
    let mut cx = Ctx {
        target: target.to_path_buf(),
        dir,
        log,
        blobs,
        skills,
        spec,
    };
    loop {
        let p = Progress::fold(cx.log.entries());
        if let Some(s) = p.closed {
            crate::views::write_views(&cx.dir, &cx.log, &cx.blobs)?;
            return Ok(RunEnd::Closed(s));
        }
        if let Some(end) = step(&mut cx, &p, ports, gates)? {
            crate::views::write_views(&cx.dir, &cx.log, &cx.blobs)?;
            return Ok(end);
        }
    }
}

/// One step. `Some` ends this call of `run`.
fn step(
    cx: &mut Ctx,
    p: &Progress,
    ports: &mut dyn FrontierPorts,
    gates: &mut dyn GateRunner,
) -> Result<Option<RunEnd>, OmError> {
    // Stages, in order.
    for stage in Stage::ALL {
        let s = &p.stages[stage as usize];
        if s.approved.is_some() {
            continue;
        }
        if let Some((attempt, doc, _)) = s.awaiting {
            let text = cx.text(&doc)?;
            return match ports.approve(stage, attempt, &text)? {
                None => Ok(Some(RunEnd::AwaitingApproval(stage))),
                Some(approval) => {
                    let approval = match approval {
                        Approval::Approved => Approval::Approved,
                        Approval::Rejected(_) => {
                            let mut why = ports.approval_reason(stage, attempt);
                            if why.is_empty() {
                                why = b"rejected by the owner".to_vec();
                            }
                            Approval::Rejected(cx.blobs.put(&why)?)
                        }
                    };
                    cx.log.append(Event::Decision {
                        stage,
                        attempt,
                        approval,
                    })?;
                    Ok(None)
                }
            };
        }
        if s.attempts >= MAX_ATTEMPTS {
            let why = format!("stage {} failed {} attempts", stage.name(), s.attempts);
            return cx.blocked(why.as_bytes()).map(Some);
        }
        if p.over_budget() {
            return cx.close(Status::Capped).map(Some);
        }
        stage_attempt(cx, p, stage, s.attempts + 1, ports)?;
        return Ok(None);
    }
    // The preregistration, pinned.
    if p.pinned.is_none() {
        let s = &p.stages[Stage::Preregistration as usize];
        let doc = s
            .approved
            .ok_or_else(|| refuse("no approved preregistration", "pin"))?;
        let pd = s
            .approved_typed
            .ok_or_else(|| refuse("the approved preregistration has no typed form", "pin"))?;
        decode_prereg(&cx.blobs.get(&pd)?)?;
        cx.log.append(Event::Pinned {
            document: doc,
            prereg: pd,
        })?;
        return Ok(None);
    }
    let prereg = cx.prereg(p)?;
    // The baseline (C91).
    if p.baseline.is_none() {
        let readings = read_gates(gates, &prereg.gates, &cx.target)?;
        cx.log.append(Event::Baseline { readings })?;
        return Ok(None);
    }
    // A merge that was cut off: restore, then redo it.
    if let Some((round, order_id, snap, usage)) = &p.intent {
        let order = current_orders(cx, p)?
            .into_iter()
            .find(|o| &o.id == order_id)
            .ok_or_else(|| {
                refuse(
                    "a merge intent names an order not in the plan",
                    String::from_utf8_lossy(order_id),
                )
            })?;
        merge(cx, p, &prereg, *round, &order, *snap, *usage, gates)?;
        return Ok(None);
    }
    if !p.cycle_open {
        let round = p.round + 1;
        let doc_now = fs::read(cx.dir.join(Stage::Preregistration.document()))
            .map_err(|e| refuse("cannot read PREREGISTRATION.md", e))?;
        if Some(sha(&doc_now)) != p.pinned.map(|x| x.0) {
            return cx
                .blocked(b"PREREGISTRATION.md changed since it was approved")
                .map(Some);
        }
        if round > p.max_rounds || p.over_budget() {
            return cx.close(Status::Capped).map(Some);
        }
        let readings = read_gates(gates, &prereg.gates, &cx.target)?;
        let pass = visible_pass(&readings);
        cx.log.append(Event::CycleStart { round, readings })?;
        if pass {
            return cx.close(Status::Complete).map(Some);
        }
        return Ok(None);
    }
    let round = p.round;
    if p.strikes >= STRIKES_BEFORE_REDESIGN && !p.redesigned {
        if p.over_budget() {
            return cx.close(Status::Capped).map(Some);
        }
        // DESIGN.md is rebuilt from the log (the approved design and every
        // amendment), so a redesign cut off before or after its file write
        // leaves the same file once it is redone.
        let design = design_text(cx, p, &[])?;
        let mut lessons = Vec::new();
        for lesson in &p.lessons {
            let mut l = format!(
                "order {}: {}",
                String::from_utf8_lossy(&lesson.order),
                lesson.verdict.label()
            )
            .into_bytes();
            if let Some(why) = lesson_reason(cx, lesson) {
                l.extend_from_slice(b": ");
                l.extend_from_slice(&why);
            }
            lessons.push(l);
        }
        let (text, usage) = ports.redesign(round, &design, &lessons)?;
        let next = design_text(cx, p, &[(round, text.clone())])?;
        crate::log::write_replace(&cx.dir.join(Stage::Design.document()), &next, None)?;
        let amendment = cx.blobs.put(&text)?;
        cx.log.append(Event::Redesign {
            round,
            amendment,
            usage,
        })?;
        return Ok(None);
    }
    if p.orders.is_none() {
        if p.plan_attempts >= MAX_ATTEMPTS {
            return cx
                .blocked(b"the orchestrator gave no usable plan in 3 attempts")
                .map(Some);
        }
        if p.over_budget() {
            return cx.close(Status::Capped).map(Some);
        }
        let attempt = p.plan_attempts + 1;
        let feedback = match &p.plan_feedback {
            Some(d) => Some(cx.text(d)?),
            None => None,
        };
        let req = PlanRequest {
            round,
            attempt,
            goal: &cx.spec.goal,
            report: visible(&p.reference),
            scope: &prereg.scope,
            failed_signatures: &p.failed_signatures,
            feedback,
        };
        match ports.plan(&req)? {
            PlanAnswer::Blocked { decision, usage } => {
                cx.log.append(Event::Plan {
                    round,
                    attempt,
                    orders: Vec::new(),
                    refused: Some(cx.blobs.put(b"the orchestrator answered BLOCKED")?),
                    usage,
                })?;
                return cx.blocked(&decision).map(Some);
            }
            PlanAnswer::Orders { orders, usage } => {
                let refused = check_plan(&orders, &prereg, &p.failed_signatures, &cx.target).err();
                let mut digests = Vec::new();
                if refused.is_none() {
                    for o in &orders {
                        digests.push(cx.blobs.put(&encode_order(o))?);
                    }
                }
                let refused = match refused {
                    Some(r) => Some(cx.blobs.put(r.as_bytes())?),
                    None => None,
                };
                cx.log.append(Event::Plan {
                    round,
                    attempt,
                    orders: digests,
                    refused,
                    usage,
                })?;
                return Ok(None);
            }
        }
    }
    let orders = current_orders(cx, p)?;
    if let Some(order) = orders.iter().find(|o| !p.done.contains(&o.id)) {
        if p.over_budget() {
            return cx.close(Status::Capped).map(Some);
        }
        if let Some(end) = run_order(cx, p, &prereg, round, order, ports, gates)? {
            return Ok(Some(end));
        }
        return Ok(None);
    }
    let strikes = if p.kept_this_round { 0 } else { p.strikes + 1 };
    cx.log.append(Event::CycleEnd { round, strikes })?;
    Ok(None)
}

fn lesson_reason(cx: &Ctx, l: &Lesson) -> Option<Vec<u8>> {
    match &l.verdict {
        OrderVerdict::Blocked(d)
        | OrderVerdict::Failed(d)
        | OrderVerdict::VoidPaths(d)
        | OrderVerdict::Rejected(d) => cx.blobs.get(d).ok(),
        OrderVerdict::RolledBack(_) | OrderVerdict::GateFailed(_) => {
            l.gates.clone().map(String::into_bytes)
        }
        OrderVerdict::VoidContract | OrderVerdict::NoChange | OrderVerdict::Kept => None,
    }
}

/// DESIGN.md as the log makes it: the approved design, each logged
/// amendment, then `more`.
fn design_text(cx: &Ctx, p: &Progress, more: &[(u32, Vec<u8>)]) -> Result<Vec<u8>, OmError> {
    let d = p.stages[Stage::Design as usize]
        .approved
        .ok_or_else(|| refuse("no approved design", "redesign"))?;
    let mut out = cx.blobs.get(&d)?;
    let mut parts = Vec::new();
    for (r, a) in &p.amendments {
        parts.push((*r, cx.blobs.get(a)?));
    }
    parts.extend(more.iter().cloned());
    for (r, text) in parts {
        out.extend_from_slice(format!("\n\n## Amendment, round {r}\n\n").as_bytes());
        out.extend_from_slice(&text);
        out.push(b'\n');
    }
    Ok(out)
}

fn current_orders(cx: &Ctx, p: &Progress) -> Result<Vec<Order>, OmError> {
    let ds = p
        .orders
        .as_ref()
        .ok_or_else(|| refuse("no plan in this round", "orders"))?;
    ds.iter().map(|d| decode_order(&cx.blobs.get(d)?)).collect()
}

fn read_gates(
    runner: &mut dyn GateRunner,
    gates: &[Gate],
    dir: &Path,
) -> Result<Vec<GateReading>, OmError> {
    let mut out = Vec::new();
    for g in gates {
        out.push(runner.run(g, dir)?);
    }
    check_readings(gates, &out)?;
    Ok(out)
}

fn check_prereg(p: &Prereg, target: &Path) -> Result<(), String> {
    if p.scope.is_empty() {
        return Err("the scope names no path".into());
    }
    for s in &p.scope {
        tree::check_scope_path(s)?;
    }
    check_gates(&p.gates, &p.scope, target, true)
}

fn check_plan(
    orders: &[Order],
    prereg: &Prereg,
    failed: &[Digest32],
    target: &Path,
) -> Result<(), String> {
    if orders.is_empty() || orders.len() > MAX_ORDERS {
        return Err(format!(
            "a plan holds 1 to {MAX_ORDERS} orders, not {}",
            orders.len()
        ));
    }
    let mut ids: Vec<&[u8]> = Vec::new();
    for o in orders {
        let id = String::from_utf8_lossy(&o.id);
        if !crate::gates::plain_name(&o.id) {
            return Err(format!(
                "order id `{id}` is not 1..=64 bytes of [A-Za-z0-9_-]"
            ));
        }
        if ids.contains(&o.id.as_slice()) {
            return Err(format!("order id `{id}` appears twice"));
        }
        ids.push(&o.id);
        if o.allowed_paths.is_empty() {
            return Err(format!("order `{id}` allows no path"));
        }
        for a in &o.allowed_paths {
            tree::check_scope_path(a)?;
            let s = String::from_utf8_lossy(a);
            if !tree::path_allowed(s.trim_end_matches('/'), &prereg.scope) {
                return Err(format!(
                    "order `{id}` allows `{s}`, outside the preregistered scope"
                ));
            }
        }
        if failed.contains(&o.signature()) {
            return Err(format!("order `{id}` repeats an order that failed before"));
        }
        check_gates(&o.gates, &o.allowed_paths, target, false)?;
    }
    Ok(())
}

fn stage_feedback(cx: &Ctx, p: &Progress, stage: Stage) -> Result<Option<Vec<u8>>, OmError> {
    let s = &p.stages[stage as usize];
    s.feedback.as_ref().map(|f| f.text(&cx.blobs)).transpose()
}

fn approved_stage_documents(
    cx: &Ctx,
    p: &Progress,
    stage: Stage,
) -> Result<Vec<(Stage, Vec<u8>)>, OmError> {
    let mut approved = Vec::new();
    for st in Stage::ALL {
        if st >= stage {
            break;
        }
        if let Some(d) = p.stages[st as usize].approved {
            approved.push((st, cx.blobs.get(&d)?));
        }
    }
    Ok(approved)
}

/// Put the target back as it was `before` a stage seat ran, if the seat
/// changed it.
fn restore_target_if_changed(cx: &Ctx, before: &Tree) -> Result<bool, OmError> {
    let changed = tree::changed_paths(before, &tree::read_tree(&cx.target)?);
    if !changed.is_empty() {
        tree::restore(&cx.target, &tree::state(before, &changed))?;
    }
    Ok(!changed.is_empty())
}

fn stage_check(
    cx: &mut Ctx,
    stage: Stage,
    text: &[u8],
    sources: &[SourceReceipt],
    skills_loaded: &[String],
    target_changed: bool,
    prereg: &Option<Prereg>,
) -> Result<StageCheck, OmError> {
    let required = match stage {
        Stage::Research => cx.spec.research_skill.clone(),
        Stage::Design | Stage::Preregistration => cx.spec.math_skill.clone(),
        Stage::Audit => None,
    };
    let mut distinct: Vec<&[u8]> = sources.iter().map(|s| s.locator.as_slice()).collect();
    distinct.sort();
    distinct.dedup();
    let check = if let Some(req) =
        required.filter(|r| !skills_loaded.contains(r) || cx.skills.load(r).is_err())
    {
        StageCheck::SkillMissing(req.into_bytes())
    } else if stage == Stage::Research && distinct.len() < MIN_SOURCES {
        StageCheck::TooFewSources(distinct.len() as u32)
    } else if matches!(stage, Stage::Research | Stage::Audit) && target_changed {
        StageCheck::TargetChanged
    } else if matches!(stage, Stage::Design | Stage::Preregistration)
        && text.len() < MIN_DOCUMENT_BYTES
    {
        StageCheck::DocumentShort(text.len() as u64)
    } else if stage == Stage::Preregistration {
        match prereg.as_ref().map(|p| check_prereg(p, &cx.target)) {
            None => StageCheck::PreregInvalid(
                cx.blobs
                    .put(b"the preregistration stage gave no typed preregistration")?,
            ),
            Some(Err(why)) => StageCheck::PreregInvalid(cx.blobs.put(why.as_bytes())?),
            Some(Ok(())) => StageCheck::Passed,
        }
    } else {
        StageCheck::Passed
    };
    Ok(check)
}

fn stage_attempt(
    cx: &mut Ctx,
    p: &Progress,
    stage: Stage,
    attempt: u8,
    ports: &mut dyn FrontierPorts,
) -> Result<(), OmError> {
    let feedback = stage_feedback(cx, p, stage)?;
    let approved = approved_stage_documents(cx, p, stage)?;
    let before = tree::read_tree(&cx.target)?;
    let req = StageRequest {
        stage,
        attempt,
        goal: &cx.spec.goal,
        feedback,
        approved,
        skills: cx.skills,
        target: &cx.target,
    };
    let answer = ports.stage(&req)?;
    let target_changed = restore_target_if_changed(cx, &before)?;
    let (document, sources, usage, check, typed) = match answer {
        StageAnswer::Blocked { decision, usage } => {
            let d = cx.blobs.put(&decision)?;
            cx.log.append(Event::StageAttempt {
                stage,
                attempt,
                document: d,
                sources: Vec::new(),
                typed: None,
                usage,
                check: StageCheck::AttemptFailed(d),
            })?;
            cx.blocked(&decision)?;
            return Ok(());
        }
        StageAnswer::Failed { reason, usage } => {
            let d = cx.blobs.put(&reason)?;
            (d, Vec::new(), usage, StageCheck::AttemptFailed(d), None)
        }
        StageAnswer::Document {
            text,
            sources,
            skills_loaded,
            prereg,
            usage,
        } => {
            let d = cx.blobs.put(&text)?;
            let check = stage_check(
                cx,
                stage,
                &text,
                &sources,
                &skills_loaded,
                target_changed,
                &prereg,
            )?;
            if check == StageCheck::Passed {
                crate::log::write_replace(&cx.dir.join(stage.document()), &text, None)?;
            }
            (d, sources, usage, check, prereg)
        }
    };
    let typed = match (&check, typed) {
        (StageCheck::Passed, Some(pr)) => Some(cx.blobs.put(&encode_prereg(&pr))?),
        _ => None,
    };
    cx.log.append(Event::StageAttempt {
        stage,
        attempt,
        document,
        sources,
        typed,
        usage,
        check,
    })?;
    Ok(())
}

fn contract_text(goal: &[u8], round: u32, order: &Order, prereg_doc: &Digest32) -> Vec<u8> {
    let mut t = String::new();
    t.push_str("# Frontier order contract\n\n");
    t.push_str(&format!("Goal: {}\n\n", String::from_utf8_lossy(goal)));
    t.push_str(&format!(
        "Round {round}, order `{}`.\n\n",
        String::from_utf8_lossy(&order.id)
    ));
    t.push_str(&format!(
        "Objective: {}\n\n",
        String::from_utf8_lossy(&order.objective)
    ));
    t.push_str("You may change only these paths:\n");
    for a in &order.allowed_paths {
        t.push_str(&format!("- {}\n", String::from_utf8_lossy(a)));
    }
    t.push_str("\nThe order's gates:\n");
    for g in &order.gates {
        t.push_str(&format!("- {}\n", String::from_utf8_lossy(&g.name)));
    }
    t.push_str(&format!(
        "\nPreregistration SHA-256: {}\n\nDo not edit or remove this file: the order is void if it changes. End BLOCKED with the decision you need if you cannot proceed.\n",
        crate::codec::hex(prereg_doc)
    ));
    t.into_bytes()
}

fn work_dir(cx: &Ctx, round: u32, order: &Order) -> PathBuf {
    cx.dir
        .join("work")
        .join(format!("r{round}-{}", String::from_utf8_lossy(&order.id)))
}

fn run_order(
    cx: &mut Ctx,
    p: &Progress,
    prereg: &Prereg,
    round: u32,
    order: &Order,
    ports: &mut dyn FrontierPorts,
    gates: &mut dyn GateRunner,
) -> Result<Option<RunEnd>, OmError> {
    let copy = work_dir(cx, round, order);
    if copy.exists() {
        fs::remove_dir_all(&copy).map_err(|e| refuse("cannot clear an order's old copy", e))?;
    }
    let base = tree::read_tree(&cx.target)?;
    tree::write_tree(&copy, &base)?;
    let pinned_doc = p.pinned.map(|x| x.0).unwrap_or(Digest32([0u8; 32]));
    // The reviewer reads the text that was pinned, not the file as it is now.
    let prereg_text = cx.blobs.get(&pinned_doc)?;
    let shown = order.shown();
    let contract = contract_text(&cx.spec.goal, round, &shown, &pinned_doc);
    let contract_digest = cx.blobs.put(&contract)?;
    fs::write(copy.join(CONTRACT_FILE), &contract)
        .map_err(|e| refuse("cannot write the contract", e))?;
    let req = OrderRequest {
        round,
        order: &shown,
        contract: &contract,
    };
    let answer = ports.work(&req, &copy)?;
    let done = |cx: &mut Ctx,
                verdict: OrderVerdict,
                usage: Usage,
                readings: Vec<GateReading>|
     -> Result<(), OmError> {
        cx.log.append(Event::OrderDone {
            round,
            order: order.id.clone(),
            signature: order.signature(),
            contract: contract_digest,
            verdict,
            usage,
            readings,
        })?;
        let _ = fs::remove_dir_all(work_dir(cx, round, order));
        Ok(())
    };
    let (summary, usage) = match answer {
        WorkAnswer::Blocked { decision, usage } => {
            let d = cx.blobs.put(&decision)?;
            done(cx, OrderVerdict::Blocked(d), usage, Vec::new())?;
            return cx.blocked(&decision).map(Some);
        }
        WorkAnswer::Failed { reason, usage } => {
            let d = cx.blobs.put(&reason)?;
            done(cx, OrderVerdict::Failed(d), usage, Vec::new())?;
            return Ok(None);
        }
        WorkAnswer::Submitted { summary, usage } => (summary, usage),
    };
    let contract_now = fs::read(copy.join(CONTRACT_FILE)).ok();
    if contract_now.as_deref().map(sha) != Some(contract_digest) {
        done(cx, OrderVerdict::VoidContract, usage, Vec::new())?;
        return Ok(None);
    }
    let mut after = match tree::read_tree(&copy) {
        Ok(after) => after,
        Err(e) => {
            let d = cx.blobs.put(e.to_string().as_bytes())?;
            done(cx, OrderVerdict::VoidPaths(d), usage, Vec::new())?;
            return Ok(None);
        }
    };
    after.remove(CONTRACT_FILE);
    let changed = tree::changed_paths(&base, &after);
    let outside: Vec<&String> = changed
        .iter()
        .filter(|c| !tree::path_allowed(c, &order.allowed_paths))
        .collect();
    if !outside.is_empty() {
        let list = outside
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let d = cx.blobs.put(list.as_bytes())?;
        done(cx, OrderVerdict::VoidPaths(d), usage, Vec::new())?;
        return Ok(None);
    }
    if changed.is_empty() {
        done(cx, OrderVerdict::NoChange, usage, Vec::new())?;
        return Ok(None);
    }
    let order_readings = read_gates(gates, &order.gates, &copy)?;
    if let Some(bad) = order_readings.iter().find(|r| !r.passed) {
        let name = bad.name.clone();
        done(cx, OrderVerdict::GateFailed(name), usage, order_readings)?;
        return Ok(None);
    }
    // The gates ran in the copy, so it is read again: the reviewer and the
    // merge take the worker's bytes, and a gate that changed any file or left
    // the copy unreadable voids the order.
    let mut gated = match tree::read_tree(&copy) {
        Ok(gated) => gated,
        Err(e) => {
            let d = cx.blobs.put(e.to_string().as_bytes())?;
            done(cx, OrderVerdict::VoidPaths(d), usage, order_readings)?;
            return Ok(None);
        }
    };
    let contract_after = gated.remove(CONTRACT_FILE).map(|f| sha(&f.bytes));
    if contract_after != Some(contract_digest) {
        done(cx, OrderVerdict::VoidContract, usage, order_readings)?;
        return Ok(None);
    }
    let written = tree::changed_paths(&after, &gated);
    drop(gated);
    if !written.is_empty() {
        let d = cx.blobs.put(written.join("\n").as_bytes())?;
        done(cx, OrderVerdict::VoidPaths(d), usage, order_readings)?;
        return Ok(None);
    }
    let changes: Vec<(String, Option<Vec<u8>>)> = changed
        .iter()
        .map(|c| (c.clone(), after.get(c).map(|f| f.bytes.clone())))
        .collect();
    let review = ports.review(&ReviewRequest {
        contract: &contract,
        preregistration: &prereg_text,
        summary: &summary,
        changes,
    });
    let mut usage = usage;
    let verdict = match review {
        Ok(Some(v)) => {
            add(&mut usage, &v.usage);
            if v.approve {
                None
            } else {
                Some(if v.reason.is_empty() {
                    b"the reviewer did not approve".to_vec()
                } else {
                    v.reason
                })
            }
        }
        Ok(None) => Some(b"no usable verdict from the reviewer".to_vec()),
        Err(e) => Some(format!("no usable verdict from the reviewer: {e}").into_bytes()),
    };
    if let Some(why) = verdict {
        let d = cx.blobs.put(&why)?;
        done(cx, OrderVerdict::Rejected(d), usage, order_readings)?;
        return Ok(None);
    }
    // Someone else may have written to the target while the order ran. Then
    // the reviewed change is not a change of what is there now.
    let moved = tree::read_tree(&cx.target).map(|now| tree::changed_paths(&base, &now).join(", "));
    if !moved.as_ref().is_ok_and(String::is_empty) {
        let why = refuse(
            "the target changed under an order; nothing was merged",
            moved.unwrap_or_else(|e| e.to_string()),
        );
        // The order's tokens are spent, so the log has to hold them.
        let d = cx.blobs.put(why.to_string().as_bytes())?;
        done(cx, OrderVerdict::Failed(d), usage, order_readings)?;
        return Err(why);
    }
    let sd = cx.blobs.put(&tree::state(&base, &changed))?;
    let reviewed = cx.blobs.put(&tree::state(&after, &changed))?;
    // The folders this merge is about to make, for a rollback to take away.
    let mut pointer = crate::codec::hex(&reviewed);
    let made = changed
        .iter()
        .filter(|c| after.contains_key(*c))
        .flat_map(|c| Path::new(c).ancestors().skip(1))
        .filter(|a| !a.as_os_str().is_empty() && !cx.target.join(a).is_dir())
        .collect::<std::collections::BTreeSet<_>>();
    for folder in made.iter().rev() {
        pointer.push('\n');
        pointer.push_str(&folder.to_string_lossy());
    }
    crate::log::write_replace(&reviewed_path(cx, round, order), pointer.as_bytes(), None)?;
    cx.log.append(Event::MergeIntent {
        round,
        order: order.id.clone(),
        snapshot: sd,
        usage,
    })?;
    let p2 = Progress::fold(cx.log.entries());
    merge(cx, &p2, prereg, round, order, sd, usage, gates)?;
    Ok(None)
}

/// Where the digest of the reviewed change waits for its merge.
fn reviewed_path(cx: &Ctx, round: u32, order: &Order) -> PathBuf {
    work_dir(cx, round, order).with_extension("reviewed")
}

/// Refuse when a path of a merge's two states is, in the target, neither as
/// before nor as after: somebody else wrote it, and it is not overwritten.
fn untouched(target: &Path, old: &[u8], new: &[u8], what: &str) -> Result<(), OmError> {
    let now = tree::read_tree(target)?;
    for ((p, before), (_, after)) in tree::read_state(old)?
        .into_iter()
        .zip(tree::read_state(new)?)
    {
        let here = now.get(&p);
        if here != before.as_ref() && here != after.as_ref() {
            return Err(refuse(what, p));
        }
    }
    Ok(())
}

/// Write the reviewed change into the target, read the preregistered gates,
/// keep or roll back (C96 a). Called right after the intent is logged, and
/// again by a resumed run.
#[allow(clippy::too_many_arguments)]
fn merge(
    cx: &mut Ctx,
    p: &Progress,
    prereg: &Prereg,
    round: u32,
    order: &Order,
    snap: Digest32,
    usage: Usage,
    gates: &mut dyn GateRunner,
) -> Result<(), OmError> {
    let copy = work_dir(cx, round, order);
    let contract_digest = sha(&fs::read(copy.join(CONTRACT_FILE))
        .map_err(|e| refuse("a cut-off merge lost its contract", e))?);
    let pointer = reviewed_path(cx, round, order);
    let reviewed = fs::read_to_string(&pointer).unwrap_or_default();
    let mut reviewed = reviewed.lines();
    let digest = reviewed
        .next()
        .and_then(om_ir::digest::unhex)
        .ok_or_else(|| refuse("a merge's reviewed change is missing", pointer.display()))?;
    let new = cx.blobs.get(&Digest32(digest))?;
    let old = cx.blobs.get(&snap)?;
    // A merge that was cut off left each of its paths as before or as after.
    untouched(
        &cx.target,
        &old,
        &new,
        "the target changed under a cut-off merge",
    )?;
    tree::restore(&cx.target, &old)?;
    tree::restore(&cx.target, &new)?;
    let now = read_gates(gates, &prereg.gates, &cx.target)?;
    let baseline = p.baseline.clone().unwrap_or_default();
    let verdict = match regressed(&p.reference, &now, &baseline) {
        Some(why) => {
            untouched(
                &cx.target,
                &old,
                &new,
                "the target changed under the gates; nothing was rolled back",
            )?;
            tree::restore(&cx.target, &old)?;
            for folder in reviewed {
                // One that something else is in by now stays.
                let _ = fs::remove_dir(cx.target.join(folder));
            }
            OrderVerdict::RolledBack(cx.blobs.put(why.as_bytes())?)
        }
        None => OrderVerdict::Kept,
    };
    cx.log.append(Event::OrderDone {
        round,
        order: order.id.clone(),
        signature: order.signature(),
        contract: contract_digest,
        verdict,
        usage,
        readings: now,
    })?;
    let _ = fs::remove_dir_all(&copy);
    let _ = fs::remove_file(&pointer);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Approval, EntryReason};
    use om_ir::digest::Digest32;

    fn gate(name: &str) -> Gate {
        Gate {
            name: name.into(),
            program: b"true".to_vec(),
            args: Vec::new(),
            metric: None,
            min: None,
            repeats: 1,
            holdout: false,
            timeout_millis: 1,
        }
    }

    fn order(id: &str, allowed: &[&str]) -> Order {
        Order {
            id: id.into(),
            objective: id.into(),
            allowed_paths: allowed.iter().map(|p| p.as_bytes().to_vec()).collect(),
            gates: vec![gate("g")],
        }
    }

    fn prereg() -> Prereg {
        Prereg {
            scope: vec![b"src".to_vec()],
            gates: vec![gate("g")],
        }
    }

    #[test]
    fn a_preregistration_names_a_scope_and_good_gates() {
        let t = Path::new("/nonexistent");
        assert_eq!(check_prereg(&prereg(), t), Ok(()));
        let says = |f: fn(&mut Prereg), want: &str| {
            let mut p = prereg();
            f(&mut p);
            let e = check_prereg(&p, t).unwrap_err();
            assert!(e.contains(want), "{e}");
        };
        says(|p| p.scope.clear(), "names no path");
        says(|p| p.scope.push(b"..".to_vec()), "part");
        says(|p| p.gates.clear(), "visible");
    }

    #[test]
    fn a_plan_is_checked_order_by_order() {
        let t = Path::new("/nonexistent");
        let check = |orders: &[Order], failed: &[Digest32]| {
            check_plan(orders, &prereg(), failed, t)
                .err()
                .unwrap_or_default()
        };
        let one = |id: &str| check(&[order(id, &["src/a"])], &[]);
        assert_eq!(one("A-b_1"), "");
        assert_eq!(one(&"a".repeat(64)), "");
        for bad in ["", "a b", "a.b", &"a".repeat(65)] {
            assert!(one(bad).contains("is not 1..=64"), "{bad:?}");
        }
        let many = |n: usize| {
            let orders: Vec<Order> = (0..n).map(|i| order(&format!("o{i}"), &["src/"])).collect();
            check(&orders, &[])
        };
        assert!(many(0).contains("not 0"));
        assert_eq!(many(MAX_ORDERS), "");
        assert!(many(MAX_ORDERS + 1).contains("not 5"));
        let a = order("a", &["src/a"]);
        assert!(check(&[a.clone(), a.clone()], &[]).contains("twice"));
        assert!(check(&[order("a", &[])], &[]).contains("allows no path"));
        assert!(check(&[order("a", &["lib"])], &[]).contains("outside"));
        assert!(check(&[order("a", &["src/.."])], &[]).contains("part"));
        assert!(check(std::slice::from_ref(&a), &[a.signature()]).contains("failed before"));
        let mut untimed = a;
        untimed.gates[0].timeout_millis = 0;
        assert!(check(&[untimed], &[]).contains("time limit"));
    }

    #[test]
    fn progress_counts_failures_decisions_and_the_budget() {
        let mut p = Progress::default();
        let usage = Usage {
            tokens: 1,
            millis: 1,
        };
        let failed = |p: &mut Progress, check: StageCheck| {
            p.apply_stage_attempt(Stage::Design, 1, Digest32::ZERO, None, &usage, &check);
            p.stages[Stage::Design as usize].failed
        };
        assert_eq!(failed(&mut p, StageCheck::AttemptFailed(Digest32::ZERO)), 1);
        assert_eq!(failed(&mut p, StageCheck::PreregInvalid(Digest32::ZERO)), 2);
        assert_eq!(failed(&mut p, StageCheck::TargetChanged), 3);
        assert_eq!(failed(&mut p, StageCheck::Passed), 3);
        p.apply_decision(Stage::Design, &Approval::Rejected(Digest32::ZERO));
        assert_eq!(p.stages[Stage::Design as usize].failed, 4);
        p.apply_close(&Status::Capped);
        assert_eq!(p.closed, Some(Status::Capped));

        let over = |tokens: (u64, u64), millis: (u64, u64)| {
            let p = Progress {
                max_tokens: tokens.0,
                max_millis: millis.0,
                used: Usage {
                    tokens: tokens.1,
                    millis: millis.1,
                },
                ..Progress::default()
            };
            p.over_budget()
        };
        // A limit of 0 is none; a limit is reached when it is used up.
        assert!(!over((0, 9), (0, 9)));
        assert!(!over((9, 8), (9, 8)));
        assert!(over((9, 9), (0, 0)));
        assert!(over((9, 10), (0, 0)));
        assert!(over((0, 0), (9, 9)));
        assert!(over((0, 0), (9, 10)));
    }

    #[test]
    fn a_stage_reads_the_earlier_documents_and_a_long_enough_one_passes() {
        let dir = std::env::temp_dir().join(format!("om-frontier-ctx-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let open = Event::Open {
            goal: Digest32::ZERO,
            entry: EntryReason::Owner,
            max_rounds: 1,
            max_tokens: 0,
            max_millis: 0,
            skills: Vec::new(),
        };
        let skills = SkillSet::default();
        let spec = GoalSpec {
            goal: Vec::new(),
            entry: EntryReason::Owner,
            max_rounds: 1,
            max_tokens: 0,
            max_millis: 0,
            skills: Vec::new(),
            research_skill: None,
            math_skill: None,
        };
        let mut cx = Ctx {
            target: dir.clone(),
            dir: dir.clone(),
            log: FrontierLog::create(&dir, open).unwrap(),
            blobs: Blobs::open(&dir).unwrap(),
            skills: &skills,
            spec: &spec,
        };
        let text = cx.blobs.put(b"research").unwrap();
        assert_eq!(cx.text(&text).unwrap(), b"research");
        let mut p = Progress::default();
        p.stages[Stage::Research as usize].approved = Some(text);
        p.stages[Stage::Design as usize].approved = Some(text);
        let before = |stage| {
            let docs = approved_stage_documents(&cx, &p, stage).unwrap();
            docs.into_iter().map(|d| d.0).collect::<Vec<_>>()
        };
        assert_eq!(before(Stage::Research), []);
        assert_eq!(before(Stage::Design), [Stage::Research]);
        assert_eq!(
            before(Stage::Preregistration),
            [Stage::Research, Stage::Design]
        );
        for (len, passes) in [(MIN_DOCUMENT_BYTES - 1, false), (MIN_DOCUMENT_BYTES, true)] {
            let doc = vec![b'a'; len];
            let check = stage_check(&mut cx, Stage::Design, &doc, &[], &[], false, &None).unwrap();
            assert_eq!(check == StageCheck::Passed, passes, "{len}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
