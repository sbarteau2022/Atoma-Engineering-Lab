//! The typed data of the frontier loop: stages, gates, the preregistration,
//! orders, verdicts and the log's events.
//!
//! Provenance: written in this repository for packet PH-3 (ONE_MIND.md
//! §8.4.8) against rules C85 to C99 and C105 of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (a read of
//! `sbarteau2022/PLE-Harness` `frontier/` at `8dc2ff0b39`) and the rulings of
//! §3.6 on them (C85 a, C86 a, C87 a, C88 a, C89 a, C90 a, C91, C92 a, C93 a,
//! C94 a, C95 a, C96 a, C97 a, C98 a, C99 a, C105 a). No code of that loop is
//! carried: every outcome there that was a text prefix is a variant here.

use crate::codec::{refuse, Dec, Enc};
use om_ir::digest::Digest32;
use om_ir::OmError;

/// The four stages, in their fixed order (C85).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Research,
    Audit,
    Design,
    Preregistration,
}

impl Stage {
    pub const ALL: [Stage; 4] = [
        Stage::Research,
        Stage::Audit,
        Stage::Design,
        Stage::Preregistration,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Research => "research",
            Stage::Audit => "audit",
            Stage::Design => "design",
            Stage::Preregistration => "preregistration",
        }
    }

    /// The document each stage writes under `frontier-loop/`.
    pub fn document(self) -> &'static str {
        match self {
            Stage::Research => "RESEARCH.md",
            Stage::Audit => "AUDIT.md",
            Stage::Design => "DESIGN.md",
            Stage::Preregistration => "PREREGISTRATION.md",
        }
    }

    fn tag(self) -> u8 {
        self as u8
    }

    fn from_tag(t: u8) -> Result<Stage, OmError> {
        Stage::ALL
            .get(t as usize)
            .copied()
            .ok_or_else(|| refuse("unknown stage tag", format!("tag={t}")))
    }
}

/// Tokens and agent time a port reports for one answer. A recorded input:
/// the loop never estimates either (C59, C98 a).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub tokens: u64,
    pub millis: u64,
}

/// One research source, as a receipt: where it was read and the digest of
/// what was read (C86 a: a receipt per source, not URLs found in prose).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceReceipt {
    pub locator: Vec<u8>,
    pub content: Digest32,
}

/// A gate of the preregistration (C88, C89 a). It runs through the harness's
/// process executor in a directory; nothing inherits the caller's shell.
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`, unique in the preregistration.
    pub name: Vec<u8>,
    pub program: Vec<u8>,
    pub args: Vec<Vec<u8>>,
    /// A metric gate reads the last stdout line `<metric>=<number>`.
    pub metric: Option<Vec<u8>>,
    /// A metric gate passes when its mean value is at least this; with none,
    /// any value passes.
    pub min: Option<f64>,
    /// Runs each time the gate is read (0 counts as 1); the noise of a reading
    /// is max − min over them, and the baseline's noise judges regressions
    /// (C91).
    pub repeats: u32,
    /// Hidden from the model's gate report; still decides merges (C90 a).
    pub holdout: bool,
    /// Time limit of each run; a preregistration or plan with 0 is refused.
    pub timeout_millis: u64,
}

/// The typed preregistration (C88 a): the builders' scope and the gates.
#[derive(Clone, Debug, PartialEq)]
pub struct Prereg {
    /// Relative paths (files or directories) the builders may change.
    pub scope: Vec<Vec<u8>>,
    pub gates: Vec<Gate>,
}

/// What one gate run gave.
#[derive(Clone, Debug, PartialEq)]
pub struct GateReading {
    pub name: Vec<u8>,
    pub holdout: bool,
    pub passed: bool,
    /// Mean of the metric over the runs; `None` without a metric or when any
    /// run did not exit 0 with one.
    pub value: Option<f64>,
    /// max − min of the values over the repeats of this reading; 0 for one.
    pub noise: f64,
    /// SHA-256 of the stdout of the last run.
    pub output: Digest32,
    /// How the last run ended; an earlier run may have failed the reading.
    pub ended: GateEnd,
}

/// How a gate run ended (fail closed: only `Exited(0)` can pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateEnd {
    Exited(i32),
    Signaled,
    TimedOut,
    OutputLimit,
    /// The executor could not start the program.
    NotRun,
    /// A metric gate whose output had no `<metric>=<number>` line.
    NoMetric,
}

/// One order of a plan (C92 a).
#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`, unique in the plan.
    pub id: Vec<u8>,
    pub objective: Vec<u8>,
    /// Inside the preregistered scope.
    pub allowed_paths: Vec<Vec<u8>>,
    /// The order's own gates, run in its copy.
    pub gates: Vec<Gate>,
}

impl Order {
    /// The order as the seat that works on it is shown it: without its
    /// holdout gates, which no model is shown (C90 a).
    pub fn shown(&self) -> Order {
        let mut shown = self.clone();
        shown.gates.retain(|g| !g.holdout);
        shown
    }

    /// The signature a failed order leaves, so the same order is not tried
    /// again (C92): SHA-256 of objective and allowed paths.
    pub fn signature(&self) -> Digest32 {
        let mut e = Enc::default();
        e.bytes(&self.objective);
        e.u32(self.allowed_paths.len() as u32);
        for p in &self.allowed_paths {
            e.bytes(p);
        }
        crate::codec::sha(&e.0)
    }
}

/// The verdict on one order (C94 a), in the order the checks run. A digest
/// names the blob holding the reason, the decision or the list of paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderVerdict {
    /// The worker ended BLOCKED with this decision needed (C87 a).
    Blocked(Digest32),
    /// The worker reported a failed attempt.
    Failed(Digest32),
    /// The pinned contract file is missing or its digest changed.
    VoidContract,
    /// A changed path lies outside the order's allowed paths.
    VoidPaths(Digest32),
    NoChange,
    /// An order gate failed (its name).
    GateFailed(Vec<u8>),
    /// The reviewer did not approve, or gave no usable verdict (C95 a).
    Rejected(Digest32),
    /// Merged, the preregistered gates regressed, the target was restored.
    RolledBack(Digest32),
    Kept,
}

impl OrderVerdict {
    pub fn label(&self) -> &'static str {
        match self {
            OrderVerdict::Blocked(_) => "blocked",
            OrderVerdict::Failed(_) => "failed",
            OrderVerdict::VoidContract => "void: contract changed or removed",
            OrderVerdict::VoidPaths(_) => "void: changed paths outside the order",
            OrderVerdict::NoChange => "failed: no change submitted",
            OrderVerdict::GateFailed(_) => "failed: order gate",
            OrderVerdict::Rejected(_) => "rejected by the reviewer",
            OrderVerdict::RolledBack(_) => "rolled back",
            OrderVerdict::Kept => "kept",
        }
    }
}

/// Why a stage attempt did not pass its typed checks (C86 a).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageCheck {
    Passed,
    /// The worker reported the attempt failed.
    AttemptFailed(Digest32),
    /// Research named fewer than three distinct sources.
    TooFewSources(u32),
    /// Research or audit changed a file of the target.
    TargetChanged,
    /// Design or preregistration wrote a document under 200 bytes.
    DocumentShort(u64),
    /// The preregistration does not meet the rules of C88 (the reason).
    PreregInvalid(Digest32),
    /// A required skill was not loaded at its pinned digest (C105).
    SkillMissing(Vec<u8>),
}

/// The owner's answer on a stage result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Approval {
    Approved,
    Rejected(Digest32),
}

/// How a frontier run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Every visible preregistered gate passed at the start of a round (C92).
    Complete,
    /// The round cap or a budget is spent (C92, C98 a).
    Capped,
    /// The run needs this decision from the owner (C87 a: a typed outcome).
    Blocked(Digest32),
}

/// Why a frontier goal was opened from a harness run (PH-3 entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryReason {
    /// Opened by the owner directly.
    Owner,
    /// The run ended without a finish after a repeat warning.
    RepeatLimit,
    /// The run ended without a finish after the PH-2 checker refused one.
    CheckerPastBudget,
    /// A run or a frontier step ended BLOCKED. No agent run can yet, so only a
    /// caller sets this.
    Blocked,
}

/// One entry of the frontier log. Every state change is one of these.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// First entry: the goal and everything that bounds the run.
    Open {
        goal: Digest32,
        entry: EntryReason,
        max_rounds: u32,
        /// 0 is unlimited, stated (C98 a).
        max_tokens: u64,
        max_millis: u64,
        /// The pinned skills, name and body digest (C105 a).
        skills: Vec<(Vec<u8>, Digest32)>,
    },
    StageAttempt {
        stage: Stage,
        attempt: u8,
        /// The document, or the reason or decision of an attempt that gave
        /// none.
        document: Digest32,
        sources: Vec<SourceReceipt>,
        /// The typed preregistration's encoding digest (preregistration only).
        typed: Option<Digest32>,
        usage: Usage,
        check: StageCheck,
    },
    /// The stage result the owner answered on.
    Decision {
        stage: Stage,
        attempt: u8,
        approval: Approval,
    },
    /// The approved preregistration, pinned: the document's digest and the
    /// typed preregistration's encoding digest (C88 a).
    Pinned {
        document: Digest32,
        prereg: Digest32,
    },
    /// Every gate before the first cycle, with its noise (C91).
    Baseline {
        readings: Vec<GateReading>,
    },
    CycleStart {
        round: u32,
        readings: Vec<GateReading>,
    },
    /// An amendment appended to DESIGN.md after two strikes (C97 a).
    Redesign {
        round: u32,
        amendment: Digest32,
        usage: Usage,
    },
    /// A plan of the orchestrator; `refused` is the reason it was not used.
    Plan {
        round: u32,
        attempt: u8,
        /// Digests of the encoded orders; empty when the plan was refused.
        orders: Vec<Digest32>,
        refused: Option<Digest32>,
        usage: Usage,
    },
    /// Written before the target is touched by a merge: the snapshot that
    /// restores it (a resume after a kill restores it first).
    /// `usage` is the order's (worker and reviewer), carried to its
    /// `OrderDone` by a resumed merge.
    MergeIntent {
        round: u32,
        order: Vec<u8>,
        snapshot: Digest32,
        usage: Usage,
    },
    OrderDone {
        round: u32,
        order: Vec<u8>,
        signature: Digest32,
        contract: Digest32,
        verdict: OrderVerdict,
        usage: Usage,
        readings: Vec<GateReading>,
    },
    /// `strikes` counts the cycles in a row that kept no order.
    CycleEnd {
        round: u32,
        strikes: u32,
    },
    Close {
        status: Status,
    },
}

fn put_usage(e: &mut Enc, u: &Usage) {
    e.u64(u.tokens);
    e.u64(u.millis);
}
fn get_usage(d: &mut Dec) -> Result<Usage, OmError> {
    Ok(Usage {
        tokens: d.u64()?,
        millis: d.u64()?,
    })
}

pub(crate) fn put_gate(e: &mut Enc, g: &Gate) {
    e.bytes(&g.name);
    e.bytes(&g.program);
    e.u32(g.args.len() as u32);
    for a in &g.args {
        e.bytes(a);
    }
    match &g.metric {
        None => e.u8(0),
        Some(m) => {
            e.u8(1);
            e.bytes(m);
        }
    }
    e.opt_f64(g.min);
    e.u32(g.repeats);
    e.bool(g.holdout);
    e.u64(g.timeout_millis);
}

/// Canonical encoding of a preregistration; its SHA-256 is what is pinned.
pub fn encode_prereg(p: &Prereg) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(p.scope.len() as u32);
    for s in &p.scope {
        e.bytes(s);
    }
    e.u32(p.gates.len() as u32);
    for g in &p.gates {
        put_gate(&mut e, g);
    }
    e.0
}

/// Canonical encoding of an order; its SHA-256 is what a plan entry records.
pub fn encode_order(o: &Order) -> Vec<u8> {
    let mut e = Enc::default();
    e.bytes(&o.id);
    e.bytes(&o.objective);
    e.u32(o.allowed_paths.len() as u32);
    for p in &o.allowed_paths {
        e.bytes(p);
    }
    e.u32(o.gates.len() as u32);
    for g in &o.gates {
        put_gate(&mut e, g);
    }
    e.0
}

fn put_reading(e: &mut Enc, r: &GateReading) {
    e.bytes(&r.name);
    e.bool(r.holdout);
    e.bool(r.passed);
    e.opt_f64(r.value);
    e.f64(r.noise);
    e.digest(&r.output);
    match r.ended {
        GateEnd::Exited(c) => {
            e.u8(0);
            e.u32(c as u32);
        }
        GateEnd::Signaled => e.u8(1),
        GateEnd::TimedOut => e.u8(2),
        GateEnd::OutputLimit => e.u8(3),
        GateEnd::NotRun => e.u8(4),
        GateEnd::NoMetric => e.u8(5),
    }
}

fn get_reading(d: &mut Dec) -> Result<GateReading, OmError> {
    let name = d.bytes()?;
    let holdout = d.bool()?;
    let passed = d.bool()?;
    let value = d.opt_f64()?;
    let noise = d.f64()?;
    let output = d.digest()?;
    let ended = match d.u8()? {
        0 => GateEnd::Exited(d.u32()? as i32),
        1 => GateEnd::Signaled,
        2 => GateEnd::TimedOut,
        3 => GateEnd::OutputLimit,
        4 => GateEnd::NotRun,
        5 => GateEnd::NoMetric,
        t => return Err(refuse("unknown gate end tag", format!("tag={t}"))),
    };
    Ok(GateReading {
        name,
        holdout,
        passed,
        value,
        noise,
        output,
        ended,
    })
}

fn put_readings(e: &mut Enc, rs: &[GateReading]) {
    e.u32(rs.len() as u32);
    for r in rs {
        put_reading(e, r);
    }
}
fn get_readings(d: &mut Dec) -> Result<Vec<GateReading>, OmError> {
    let n = d.u32()?;
    (0..n).map(|_| get_reading(d)).collect()
}

fn put_digests(e: &mut Enc, ds: &[Digest32]) {
    e.u32(ds.len() as u32);
    for x in ds {
        e.digest(x);
    }
}
fn get_digests(d: &mut Dec) -> Result<Vec<Digest32>, OmError> {
    let n = d.u32()?;
    (0..n).map(|_| d.digest()).collect()
}

fn put_opt_digest(e: &mut Enc, v: &Option<Digest32>) {
    match v {
        None => e.u8(0),
        Some(x) => {
            e.u8(1);
            e.digest(x);
        }
    }
}
fn get_opt_digest(d: &mut Dec) -> Result<Option<Digest32>, OmError> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(d.digest()?)),
        t => Err(refuse("an option tag is not 0 or 1", format!("byte={t}"))),
    }
}

fn put_check(e: &mut Enc, c: &StageCheck) {
    match c {
        StageCheck::Passed => e.u8(0),
        StageCheck::AttemptFailed(x) => {
            e.u8(1);
            e.digest(x);
        }
        StageCheck::TooFewSources(n) => {
            e.u8(2);
            e.u32(*n);
        }
        StageCheck::TargetChanged => e.u8(3),
        StageCheck::DocumentShort(n) => {
            e.u8(4);
            e.u64(*n);
        }
        StageCheck::PreregInvalid(x) => {
            e.u8(5);
            e.digest(x);
        }
        StageCheck::SkillMissing(n) => {
            e.u8(6);
            e.bytes(n);
        }
    }
}
fn get_check(d: &mut Dec) -> Result<StageCheck, OmError> {
    Ok(match d.u8()? {
        0 => StageCheck::Passed,
        1 => StageCheck::AttemptFailed(d.digest()?),
        2 => StageCheck::TooFewSources(d.u32()?),
        3 => StageCheck::TargetChanged,
        4 => StageCheck::DocumentShort(d.u64()?),
        5 => StageCheck::PreregInvalid(d.digest()?),
        6 => StageCheck::SkillMissing(d.bytes()?),
        t => return Err(refuse("unknown stage check tag", format!("tag={t}"))),
    })
}

fn put_verdict(e: &mut Enc, v: &OrderVerdict) {
    match v {
        OrderVerdict::Blocked(x) => {
            e.u8(0);
            e.digest(x);
        }
        OrderVerdict::Failed(x) => {
            e.u8(1);
            e.digest(x);
        }
        OrderVerdict::VoidContract => e.u8(2),
        OrderVerdict::VoidPaths(x) => {
            e.u8(3);
            e.digest(x);
        }
        OrderVerdict::NoChange => e.u8(4),
        OrderVerdict::GateFailed(n) => {
            e.u8(5);
            e.bytes(n);
        }
        OrderVerdict::Rejected(x) => {
            e.u8(6);
            e.digest(x);
        }
        OrderVerdict::RolledBack(x) => {
            e.u8(7);
            e.digest(x);
        }
        OrderVerdict::Kept => e.u8(8),
    }
}
fn get_verdict(d: &mut Dec) -> Result<OrderVerdict, OmError> {
    Ok(match d.u8()? {
        0 => OrderVerdict::Blocked(d.digest()?),
        1 => OrderVerdict::Failed(d.digest()?),
        2 => OrderVerdict::VoidContract,
        3 => OrderVerdict::VoidPaths(d.digest()?),
        4 => OrderVerdict::NoChange,
        5 => OrderVerdict::GateFailed(d.bytes()?),
        6 => OrderVerdict::Rejected(d.digest()?),
        7 => OrderVerdict::RolledBack(d.digest()?),
        8 => OrderVerdict::Kept,
        t => return Err(refuse("unknown order verdict tag", format!("tag={t}"))),
    })
}

impl Event {
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc::default();
        match self {
            Event::Open {
                goal,
                entry,
                max_rounds,
                max_tokens,
                max_millis,
                skills,
            } => {
                e.u8(0x01);
                e.digest(goal);
                e.u8(*entry as u8);
                e.u32(*max_rounds);
                e.u64(*max_tokens);
                e.u64(*max_millis);
                e.u32(skills.len() as u32);
                for (n, dg) in skills {
                    e.bytes(n);
                    e.digest(dg);
                }
            }
            Event::StageAttempt {
                stage,
                attempt,
                document,
                sources,
                typed,
                usage,
                check,
            } => {
                e.u8(0x02);
                e.u8(stage.tag());
                e.u8(*attempt);
                e.digest(document);
                e.u32(sources.len() as u32);
                for s in sources {
                    e.bytes(&s.locator);
                    e.digest(&s.content);
                }
                put_opt_digest(&mut e, typed);
                put_usage(&mut e, usage);
                put_check(&mut e, check);
            }
            Event::Decision {
                stage,
                attempt,
                approval,
            } => {
                e.u8(0x03);
                e.u8(stage.tag());
                e.u8(*attempt);
                match approval {
                    Approval::Approved => e.u8(0),
                    Approval::Rejected(x) => {
                        e.u8(1);
                        e.digest(x);
                    }
                }
            }
            Event::Pinned { document, prereg } => {
                e.u8(0x04);
                e.digest(document);
                e.digest(prereg);
            }
            Event::Baseline { readings } => {
                e.u8(0x05);
                put_readings(&mut e, readings);
            }
            Event::CycleStart { round, readings } => {
                e.u8(0x06);
                e.u32(*round);
                put_readings(&mut e, readings);
            }
            Event::Redesign {
                round,
                amendment,
                usage,
            } => {
                e.u8(0x07);
                e.u32(*round);
                e.digest(amendment);
                put_usage(&mut e, usage);
            }
            Event::Plan {
                round,
                attempt,
                orders,
                refused,
                usage,
            } => {
                e.u8(0x08);
                e.u32(*round);
                e.u8(*attempt);
                put_digests(&mut e, orders);
                put_opt_digest(&mut e, refused);
                put_usage(&mut e, usage);
            }
            Event::MergeIntent {
                round,
                order,
                snapshot,
                usage,
            } => {
                e.u8(0x09);
                e.u32(*round);
                e.bytes(order);
                e.digest(snapshot);
                put_usage(&mut e, usage);
            }
            Event::OrderDone {
                round,
                order,
                signature,
                contract,
                verdict,
                usage,
                readings,
            } => {
                e.u8(0x0a);
                e.u32(*round);
                e.bytes(order);
                e.digest(signature);
                e.digest(contract);
                put_verdict(&mut e, verdict);
                put_usage(&mut e, usage);
                put_readings(&mut e, readings);
            }
            Event::CycleEnd { round, strikes } => {
                e.u8(0x0b);
                e.u32(*round);
                e.u32(*strikes);
            }
            Event::Close { status } => {
                e.u8(0x0c);
                match status {
                    Status::Complete => e.u8(0),
                    Status::Capped => e.u8(1),
                    Status::Blocked(x) => {
                        e.u8(2);
                        e.digest(x);
                    }
                }
            }
        }
        e.0
    }

    pub fn decode(bytes: &[u8]) -> Result<Event, OmError> {
        let mut d = Dec::new(bytes);
        let ev = match d.u8()? {
            0x01 => decode_open(&mut d)?,
            0x02 => decode_stage_attempt(&mut d)?,
            0x03 => decode_decision(&mut d)?,
            0x04 => decode_pinned(&mut d)?,
            0x05 => decode_baseline(&mut d)?,
            0x06 => decode_cycle_start(&mut d)?,
            0x07 => decode_redesign(&mut d)?,
            0x08 => decode_plan(&mut d)?,
            0x09 => decode_merge_intent(&mut d)?,
            0x0a => decode_order_done(&mut d)?,
            0x0b => decode_cycle_end(&mut d)?,
            0x0c => decode_close(&mut d)?,
            t => return Err(refuse("unknown event tag", format!("tag={t}"))),
        };
        d.end()?;
        Ok(ev)
    }
}

fn decode_open(d: &mut Dec) -> Result<Event, OmError> {
    let goal = d.digest()?;
    let entry = match d.u8()? {
        0 => EntryReason::Owner,
        1 => EntryReason::RepeatLimit,
        2 => EntryReason::CheckerPastBudget,
        3 => EntryReason::Blocked,
        t => return Err(refuse("unknown entry reason tag", format!("tag={t}"))),
    };
    let max_rounds = d.u32()?;
    let max_tokens = d.u64()?;
    let max_millis = d.u64()?;
    let n = d.u32()?;
    let mut skills = Vec::new();
    for _ in 0..n {
        skills.push((d.bytes()?, d.digest()?));
    }
    Ok(Event::Open {
        goal,
        entry,
        max_rounds,
        max_tokens,
        max_millis,
        skills,
    })
}

fn decode_stage_attempt(d: &mut Dec) -> Result<Event, OmError> {
    let stage = Stage::from_tag(d.u8()?)?;
    let attempt = d.u8()?;
    let document = d.digest()?;
    let n = d.u32()?;
    let mut sources = Vec::new();
    for _ in 0..n {
        sources.push(SourceReceipt {
            locator: d.bytes()?,
            content: d.digest()?,
        });
    }
    let typed = get_opt_digest(d)?;
    let usage = get_usage(d)?;
    let check = get_check(d)?;
    Ok(Event::StageAttempt {
        stage,
        attempt,
        document,
        sources,
        typed,
        usage,
        check,
    })
}

fn decode_decision(d: &mut Dec) -> Result<Event, OmError> {
    let stage = Stage::from_tag(d.u8()?)?;
    let attempt = d.u8()?;
    let approval = match d.u8()? {
        0 => Approval::Approved,
        1 => Approval::Rejected(d.digest()?),
        t => return Err(refuse("unknown approval tag", format!("tag={t}"))),
    };
    Ok(Event::Decision {
        stage,
        attempt,
        approval,
    })
}

fn decode_pinned(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::Pinned {
        document: d.digest()?,
        prereg: d.digest()?,
    })
}

fn decode_baseline(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::Baseline {
        readings: get_readings(d)?,
    })
}

fn decode_cycle_start(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::CycleStart {
        round: d.u32()?,
        readings: get_readings(d)?,
    })
}

fn decode_redesign(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::Redesign {
        round: d.u32()?,
        amendment: d.digest()?,
        usage: get_usage(d)?,
    })
}

fn decode_plan(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::Plan {
        round: d.u32()?,
        attempt: d.u8()?,
        orders: get_digests(d)?,
        refused: get_opt_digest(d)?,
        usage: get_usage(d)?,
    })
}

fn decode_merge_intent(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::MergeIntent {
        round: d.u32()?,
        order: d.bytes()?,
        snapshot: d.digest()?,
        usage: get_usage(d)?,
    })
}

fn decode_order_done(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::OrderDone {
        round: d.u32()?,
        order: d.bytes()?,
        signature: d.digest()?,
        contract: d.digest()?,
        verdict: get_verdict(d)?,
        usage: get_usage(d)?,
        readings: get_readings(d)?,
    })
}

fn decode_cycle_end(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::CycleEnd {
        round: d.u32()?,
        strikes: d.u32()?,
    })
}

fn decode_close(d: &mut Dec) -> Result<Event, OmError> {
    Ok(Event::Close {
        status: match d.u8()? {
            0 => Status::Complete,
            1 => Status::Capped,
            2 => Status::Blocked(d.digest()?),
            t => return Err(refuse("unknown status tag", format!("tag={t}"))),
        },
    })
}

pub(crate) fn get_gate(d: &mut Dec) -> Result<Gate, OmError> {
    let name = d.bytes()?;
    let program = d.bytes()?;
    let n = d.u32()?;
    let mut args = Vec::new();
    for _ in 0..n {
        args.push(d.bytes()?);
    }
    let metric = match d.u8()? {
        0 => None,
        1 => Some(d.bytes()?),
        t => return Err(refuse("an option tag is not 0 or 1", format!("byte={t}"))),
    };
    Ok(Gate {
        name,
        program,
        args,
        metric,
        min: d.opt_f64()?,
        repeats: d.u32()?,
        holdout: d.bool()?,
        timeout_millis: d.u64()?,
    })
}

/// Inverse of [`encode_prereg`].
pub fn decode_prereg(bytes: &[u8]) -> Result<Prereg, OmError> {
    let mut d = Dec::new(bytes);
    let n = d.u32()?;
    let mut scope = Vec::new();
    for _ in 0..n {
        scope.push(d.bytes()?);
    }
    let n = d.u32()?;
    let mut gates = Vec::new();
    for _ in 0..n {
        gates.push(get_gate(&mut d)?);
    }
    d.end()?;
    Ok(Prereg { scope, gates })
}

/// Inverse of [`encode_order`].
pub fn decode_order(bytes: &[u8]) -> Result<Order, OmError> {
    let mut d = Dec::new(bytes);
    let id = d.bytes()?;
    let objective = d.bytes()?;
    let n = d.u32()?;
    let mut allowed_paths = Vec::new();
    for _ in 0..n {
        allowed_paths.push(d.bytes()?);
    }
    let n = d.u32()?;
    let mut gates = Vec::new();
    for _ in 0..n {
        gates.push(get_gate(&mut d)?);
    }
    d.end()?;
    Ok(Order {
        id,
        objective,
        allowed_paths,
        gates,
    })
}
