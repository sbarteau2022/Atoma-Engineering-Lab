//! The fail-closed engine.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! [`Engine::run`] walks a plan's packets in order. A packet runs only if
//! every dependency has a Pass receipt in the log being built. Every packet
//! appears in the report exactly once.
//!
//! # Gate G-HAR-1: no executor, no Pass
//!
//! [`Engine::without_executor`] has no executor to ask. For each packet that
//! is otherwise runnable it mints an Escalate receipt that says no executor
//! ran (termination `NotRun`, executor identity all zero, the empty output)
//! and reports the hole [`HoleId::Harness01`]. The outcome of every receipt
//! comes from [`outcome_of`], which maps `NotRun` to Escalate whatever the
//! verdicts are. Nothing in the no-executor path can produce a Pass: that path
//! builds bodies only with the literal termination `NotRun`, and a Pass needs
//! `Termination::Ran`. The test `without_an_executor_no_packet_passes_and_every_packet_is_reported`
//! checks it on a real plan.
//!
//! What the engine cannot know: whether the executor it was given runs the
//! command honestly. [`Executor`] is sealed so that the executors are the ones
//! in this crate, and each receipt records the executor's identity digest.
//!
//! # The capability gate
//!
//! A tool packet is dispatched only under a grant in the plan's
//! [`crate::ir::harness::CapabilitySet`] (part of the plan's hashed bytes). At the
//! moment of dispatch, for every call, the engine checks in this order, and a
//! failed check mints a receipt with termination `Refused`, outcome `Escalate`,
//! the refusal kind, no executor identity and zero calls used (and a report
//! entry [`Escalation::GateRefused`] that names the hole):
//!
//! 1. a grant for the packet's tool exists (else `NoGrant`);
//! 2. an attached executor has the identity the grant names (else
//!    `ExecutorNotAttached`);
//! 3. that executor offers the tool (else `ToolNotOffered`);
//! 4. the grant's `max_calls` is not used up, counting every attempt record in
//!    the chain, including those of a prior log being resumed (else
//!    `GrantExhausted`).
//!
//! Then the engine mints an attempt record (and writes it to the audit file,
//! if there is one; if that write fails the call is not made), makes the call
//! under the least of the packet's and the grant's wall time and the grant's
//! output bound, and mints the receipt. A process packet needs no grant: the
//! plan's bytes name its program and arguments.
//!
//! # Resume
//!
//! [`Engine::resume`] continues a verified prior log. A packet is *carried*,
//! not run, only if all of these hold, each checked against real data:
//!
//! 1. the prior log's last receipt for the packet is a Pass for this plan's
//!    digest;
//! 2. every dependency was carried too (a dependency that is run again may
//!    have changed what the packet depends on, so the packet is run again);
//! 3. the stored output re-hashes to the receipt's output digest and has the
//!    recorded length;
//! 4. running the plan's judges on that output gives the recorded verdicts,
//!    and the recorded termination and verdicts amount to the recorded
//!    outcome.
//!
//! Anything else is run again, and the report says which packet was not
//! carried and why. A carried packet is reported as `Carried`, never as
//! `Passed`: it was verified from a log, not executed in this run. A log for
//! another plan is refused outright.
//!
//! What resume does not prove: that the command produced that output. It
//! proves that the log is the one the caller holds the head of, and that the
//! stored bytes satisfy the plan's judges.

use crate::digest::{judge_digest, plan_digest, sha256};
use crate::executor::{CallLimits, Execution, Executor, ExecutorKind};
use crate::ir::harness::{
    Action, AttemptBody, Capability, Digest32, Dispatch, Ended, GrantUse, JudgeVerdict, Outcome,
    Packet, Plan, ReceiptBody, RefusalKind, Termination, ToolCall, Verdict,
};
use crate::judge::{evaluate, outcome_of};
use crate::receipt::{AuditFile, ReceiptLog};
use crate::replay::{audit_body, paired_with_attempt, Difference};
use crate::store::DeliverableStore;
use crate::tool::tool_label;
use om_ir::{HoleId, OmError};

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.engine: {what} ({detail})"))
}

/// Why a packet is Escalated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Escalation {
    /// The engine has no executor. The hole that records it.
    NoExecutor { hole: HoleId },
    /// The executor was asked and could not run the command.
    ExecutorRefused { error: OmError },
    /// The engine refused the call before any executor was asked. `kind` says
    /// which check failed and `error` names what is missing (for a missing
    /// grant: the tool, the packet and how many grants the plan holds).
    GateRefused { kind: RefusalKind, error: OmError },
}

/// What became of one packet in one run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PacketReport {
    /// Run in this run; every judge passed. `receipt` indexes the run's log.
    Passed { receipt: usize },
    /// Not run: verified from the prior log by [`Engine::resume`]. `receipt`
    /// indexes the log, where the original Pass receipt is.
    Carried { receipt: usize },
    /// Run in this run and did not pass.
    Failed { receipt: usize },
    /// Could not be decided.
    Escalated { receipt: usize, cause: Escalation },
    /// Not run, and no receipt: `blocked_by` is the first dependency (by
    /// index) that had neither passed nor been carried.
    NotRun { blocked_by: usize },
}

impl PacketReport {
    fn is_pass(&self) -> bool {
        matches!(
            self,
            PacketReport::Passed { .. } | PacketReport::Carried { .. }
        )
    }
}

/// Why a packet with a Pass receipt in the prior log was run again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotCarried {
    /// A dependency was not carried.
    DependencyNotCarried { dependency: usize },
    /// The receipt does not check against the plan, the stored output and the
    /// judges.
    ReceiptDoesNotCheck { differences: Vec<Difference> },
}

/// The result of a run or a resume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunReport {
    plan: Digest32,
    packets: Vec<PacketReport>,
    not_carried: Vec<(usize, NotCarried)>,
    log: ReceiptLog,
}

impl RunReport {
    /// The digest of the plan that was run.
    pub fn plan_digest(&self) -> Digest32 {
        self.plan
    }

    /// One entry per packet of the plan, in plan order.
    pub fn packets(&self) -> &[PacketReport] {
        &self.packets
    }

    /// Packets that had a Pass in the prior log and were run again, with why.
    /// Empty for a run.
    pub fn not_carried(&self) -> &[(usize, NotCarried)] {
        &self.not_carried
    }

    /// The receipts: for a resume, the prior log's receipts and then the new
    /// ones, in one chain.
    pub fn log(&self) -> &ReceiptLog {
        &self.log
    }

    /// True only if every packet of the plan passed or was carried. A plan
    /// with a packet that did not run is not passed.
    pub fn passed_all(&self) -> bool {
        self.packets.iter().all(PacketReport::is_pass)
    }
}

/// Runs plans. Holds the executors, or says it has none.
pub struct Engine {
    executors: Vec<Box<dyn Executor>>,
}

impl Engine {
    /// An engine with no executor: nothing it does can pass (gate G-HAR-1).
    pub fn without_executor() -> Engine {
        Engine {
            executors: Vec::new(),
        }
    }

    pub fn with_executor<E: Executor + 'static>(executor: E) -> Engine {
        Engine {
            executors: vec![Box::new(executor)],
        }
    }

    /// Adds an executor. Refuses one whose identity an attached executor
    /// already has, and a second executor of process commands (a tool is
    /// resolved by the identity a grant names; processes have no grant, so
    /// there is exactly one place they can run).
    pub fn attach<E: Executor + 'static>(mut self, executor: E) -> Result<Engine, OmError> {
        let identity = executor.identity();
        if identity == Digest32::ZERO {
            return Err(refuse(
                "an executor's identity is zero, which means no executor",
                "identity=0000000000000000",
            ));
        }
        if self.executors.iter().any(|e| e.identity() == identity) {
            return Err(refuse(
                "an executor with this identity is already attached",
                format!("identity={identity}"),
            ));
        }
        if executor.kind() == ExecutorKind::Process
            && self
                .executors
                .iter()
                .any(|e| e.kind() == ExecutorKind::Process)
        {
            return Err(refuse(
                "a process executor is already attached",
                format!("identity={identity}"),
            ));
        }
        self.executors.push(Box::new(executor));
        Ok(self)
    }

    /// Whether an executor of process commands is attached (packet
    /// HAR-SUITE-TOOLS: a command that declares no process tool reports
    /// this from the engine it built, not from its own arguments).
    pub fn has_process_executor(&self) -> bool {
        self.process_executor().is_some()
    }

    pub(crate) fn process_executor(&self) -> Option<&dyn Executor> {
        self.executors
            .iter()
            .find(|e| e.kind() == ExecutorKind::Process)
            .map(|e| e.as_ref())
    }

    pub(crate) fn tool_executor(&self, identity: Digest32) -> Option<&dyn Executor> {
        self.executors
            .iter()
            .find(|e| e.kind() == ExecutorKind::Tools && e.identity() == identity)
            .map(|e| e.as_ref())
    }

    /// Runs `plan` from the start into a new log.
    pub fn run<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        store: &mut S,
    ) -> Result<RunReport, OmError> {
        let carried = vec![None; plan.packets().len()];
        self.walk(plan, ReceiptLog::empty(), carried, Vec::new(), store, None)
    }

    /// As [`Engine::run`], writing each entry to `audit` as it is minted. An
    /// attempt record is on disk before its call is made; if it cannot be
    /// written the call is not made and the run stops with an error.
    pub fn run_audited<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        store: &mut S,
        audit: &mut AuditFile,
    ) -> Result<RunReport, OmError> {
        let carried = vec![None; plan.packets().len()];
        self.walk(
            plan,
            ReceiptLog::empty(),
            carried,
            Vec::new(),
            store,
            Some(audit),
        )
    }

    /// Continues `prior`; see the module documentation for what is carried.
    /// The report's log holds the prior receipts and then the new ones.
    pub fn resume<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        prior: &ReceiptLog,
        store: &mut S,
    ) -> Result<RunReport, OmError> {
        self.resume_with(plan, prior, store, None)
    }

    /// As [`Engine::resume`], writing the new entries to `audit`, which should
    /// have been made with [`AuditFile::create_continuing`] from `prior`.
    pub fn resume_audited<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        prior: &ReceiptLog,
        store: &mut S,
        audit: &mut AuditFile,
    ) -> Result<RunReport, OmError> {
        self.resume_with(plan, prior, store, Some(audit))
    }

    fn resume_with<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        prior: &ReceiptLog,
        store: &mut S,
        audit: Option<&mut AuditFile>,
    ) -> Result<RunReport, OmError> {
        let digest = plan_digest(plan);
        for (index, receipt) in prior.receipts().iter().enumerate() {
            let body = receipt.body();
            if body.plan != digest {
                return Err(refuse(
                    "the prior log holds a receipt for another plan",
                    format!("receipt={index}, receipt_plan={}, plan={digest}", body.plan),
                ));
            }
            if body.packet as usize >= plan.packets().len() {
                return Err(refuse(
                    "the prior log holds a receipt for a packet the plan does not have",
                    format!(
                        "receipt={index}, packet={}, packets={}",
                        body.packet,
                        plan.packets().len()
                    ),
                ));
            }
        }
        for (index, attempt) in prior.attempts().iter().enumerate() {
            let body = attempt.body();
            if body.plan != digest {
                return Err(refuse(
                    "the prior log holds an attempt for another plan",
                    format!("attempt={index}, attempt_plan={}, plan={digest}", body.plan),
                ));
            }
            if body.packet as usize >= plan.packets().len() {
                return Err(refuse(
                    "the prior log holds an attempt for a packet the plan does not have",
                    format!(
                        "attempt={index}, packet={}, packets={}",
                        body.packet,
                        plan.packets().len()
                    ),
                ));
            }
        }

        let mut carried: Vec<Option<usize>> = vec![None; plan.packets().len()];
        let mut not_carried = Vec::new();
        for (index, packet) in plan.packets().iter().enumerate() {
            let last = prior
                .receipts()
                .iter()
                .enumerate()
                .rev()
                .find(|(_, r)| r.body().packet as usize == index);
            let Some((at, receipt)) = last else { continue };
            if receipt.body().outcome != Outcome::Pass {
                continue;
            }
            if let Some(&dependency) = packet
                .dependencies
                .iter()
                .find(|&&d| carried[d as usize].is_none())
            {
                not_carried.push((
                    index,
                    NotCarried::DependencyNotCarried {
                        dependency: dependency as usize,
                    },
                ));
                continue;
            }
            let mut differences = audit_body(digest, plan, receipt.body(), &*store);
            if let Some(difference) = paired_with_attempt(prior, at) {
                differences.push(difference);
            }
            if differences.is_empty() {
                carried[index] = Some(at);
            } else {
                not_carried.push((index, NotCarried::ReceiptDoesNotCheck { differences }));
            }
        }
        self.walk(plan, prior.clone(), carried, not_carried, store, audit)
    }

    fn walk<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        mut log: ReceiptLog,
        carried: Vec<Option<usize>>,
        not_carried: Vec<(usize, NotCarried)>,
        store: &mut S,
        mut audit: Option<&mut AuditFile>,
    ) -> Result<RunReport, OmError> {
        let digest = plan_digest(plan);
        // Calls already made under each grant: every attempt record of the
        // chain counts, a crashed call included.
        let mut used = vec![0u32; plan.capabilities().grants().len()];
        for attempt in log.attempts() {
            if let Dispatch::Tool {
                grant: Some(grant), ..
            } = attempt.body().dispatch
            {
                if let Some(count) = used.get_mut(grant.capability as usize) {
                    *count += 1;
                }
            }
        }
        let mut packets: Vec<PacketReport> = Vec::with_capacity(plan.packets().len());
        for (index, packet) in plan.packets().iter().enumerate() {
            if let Some(receipt) = carried[index] {
                packets.push(PacketReport::Carried { receipt });
                continue;
            }
            let blocker = packet
                .dependencies
                .iter()
                .find(|&&d| !packets.get(d as usize).is_some_and(PacketReport::is_pass));
            if let Some(&blocked_by) = blocker {
                packets.push(PacketReport::NotRun {
                    blocked_by: blocked_by as usize,
                });
                continue;
            }
            let attempt = log
                .receipts()
                .iter()
                .filter(|r| r.body().packet as usize == index)
                .count() as u32
                + 1;
            let mut step = Step {
                plan,
                plan_digest: digest,
                index,
                attempt,
                packet,
                used: &mut used,
                audit: audit.as_deref_mut(),
            };
            let report = step.dispatch(self, &mut log, store)?;
            packets.push(report);
        }
        Ok(RunReport {
            plan: digest,
            packets,
            not_carried,
            log,
        })
    }
}

/// How an action's end fits the kind of action.
fn fits(action: &Action, ended: Ended) -> bool {
    match action {
        Action::Process(_) => matches!(
            ended,
            Ended::Exited(_) | Ended::Signaled | Ended::TimedOut | Ended::OutputLimit
        ),
        Action::Tool(_) => matches!(
            ended,
            Ended::ToolReturned | Ended::ToolFailed | Ended::TimedOut | Ended::OutputLimit
        ),
    }
}

/// What a receipt body is made from, besides the plan and the packet.
struct Done<'o> {
    executor: Digest32,
    termination: Termination,
    refusal: Option<RefusalKind>,
    output: &'o [u8],
    output_digest: Digest32,
    calls: u32,
    dispatch: Dispatch,
}

/// One packet about to get a receipt.
struct Step<'a> {
    plan: &'a Plan,
    plan_digest: Digest32,
    index: usize,
    attempt: u32,
    packet: &'a Packet,
    used: &'a mut Vec<u32>,
    audit: Option<&'a mut AuditFile>,
}

impl Step<'_> {
    /// The body of a receipt. The outcome and every verdict come from the same
    /// two functions replay uses. `prev` and `seq` are overwritten by the log
    /// when the body is minted.
    fn body(&self, done: Done<'_>) -> ReceiptBody {
        let judges: Vec<JudgeVerdict> = self
            .packet
            .judges
            .iter()
            .map(|judge| JudgeVerdict {
                definition: judge_digest(judge),
                verdict: evaluate(judge, done.termination, done.output),
            })
            .collect();
        let verdicts: Vec<Verdict> = judges.iter().map(|j| j.verdict).collect();
        ReceiptBody {
            plan: self.plan_digest,
            packet: self.index as u32,
            attempt: self.attempt,
            outcome: outcome_of(done.termination, &verdicts),
            executor: done.executor,
            termination: done.termination,
            output: done.output_digest,
            output_len: done.output.len() as u64,
            judges,
            tool_calls_used: done.calls,
            dispatch: done.dispatch,
            refusal: done.refusal,
            prev: Digest32::ZERO,
            seq: 0,
        }
    }

    fn store<S: DeliverableStore + ?Sized>(
        &self,
        store: &mut S,
        output: &[u8],
    ) -> Result<Digest32, OmError> {
        store.put(output).map_err(|cause| {
            refuse(
                "cannot store the output of a packet",
                format!("packet={}, cause=\"{cause}\"", self.index),
            )
        })
    }

    /// Writes the entry just minted to the audit file, if there is one.
    fn audit(&mut self, log: &ReceiptLog) -> Result<(), OmError> {
        let Some(audit) = self.audit.as_deref_mut() else {
            return Ok(());
        };
        let Some(frame) = log.last_frame() else {
            return Ok(());
        };
        audit.append(&frame).map_err(|cause| {
            refuse(
                "cannot write the audit file",
                format!("packet={}, cause=\"{cause}\"", self.index),
            )
        })
    }

    /// Mints the receipt for `done` and writes it to the audit file.
    fn complete(&mut self, log: &mut ReceiptLog, done: Done<'_>) -> Result<usize, OmError> {
        let body = self.body(done);
        let receipt = log.mint(body);
        self.audit(log)?;
        Ok(receipt)
    }

    /// Mints the attempt record and writes it ahead of the call.
    fn announce(
        &mut self,
        log: &mut ReceiptLog,
        executor: Digest32,
        dispatch: Dispatch,
    ) -> Result<(), OmError> {
        log.mint_attempt(AttemptBody {
            plan: self.plan_digest,
            packet: self.index as u32,
            attempt: self.attempt,
            executor,
            dispatch,
            prev: Digest32::ZERO,
            seq: 0,
        });
        self.audit(log)
    }

    fn dispatch<S: DeliverableStore + ?Sized>(
        &mut self,
        engine: &Engine,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        if engine.executors.is_empty() {
            return self.escalate_without_executor(log, store);
        }
        match &self.packet.action {
            Action::Process(_) => match engine.process_executor() {
                None => self.escalate_without_executor(log, store),
                Some(executor) => self.run_process(executor, log, store),
            },
            Action::Tool(call) => self.run_tool(engine, call, log, store),
        }
    }

    /// No executor: an Escalate receipt that says so. Never a Pass.
    fn escalate_without_executor<S: DeliverableStore + ?Sized>(
        &mut self,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let output_digest = self.store(store, &[])?;
        let dispatch = self.unreached_dispatch();
        let receipt = self.complete(
            log,
            Done {
                executor: Digest32::ZERO,
                termination: Termination::NotRun,
                refusal: None,
                output: &[],
                output_digest,
                calls: 0,
                dispatch,
            },
        )?;
        Ok(PacketReport::Escalated {
            receipt,
            cause: Escalation::NoExecutor {
                hole: HoleId::Harness01,
            },
        })
    }

    /// The dispatch of a packet that no executor was asked about.
    fn unreached_dispatch(&self) -> Dispatch {
        match &self.packet.action {
            Action::Process(_) => Dispatch::Process,
            Action::Tool(call) => tool_dispatch(call, None),
        }
    }

    /// Asks the process executor to run the command and judges what came back.
    fn run_process<S: DeliverableStore + ?Sized>(
        &mut self,
        executor: &dyn Executor,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let Action::Process(command) = &self.packet.action else {
            return Err(refuse(
                "a process dispatch was asked for a packet that is not a process",
                format!("packet={}", self.index),
            ));
        };
        let identity = executor.identity();
        self.announce(log, identity, Dispatch::Process)?;
        let result = executor.execute(command, &self.packet.budget);
        self.finish_reached(identity, Dispatch::Process, result, None, log, store)
    }

    /// Turns what an executor answered into a receipt. `bound` is the output
    /// bound the executor was held to, if the call had one that the engine
    /// checks.
    fn finish_reached<S: DeliverableStore + ?Sized>(
        &mut self,
        identity: Digest32,
        dispatch: Dispatch,
        result: Result<Execution, OmError>,
        bound: Option<u64>,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let result = result.and_then(|done| {
            if !fits(&self.packet.action, done.ended) {
                return Err(refuse(
                    "the executor ended the action in a way that does not fit it",
                    format!("packet={}, ended={:?}", self.index, done.ended),
                ));
            }
            match bound {
                Some(max) if done.output.len() as u64 > max => Err(refuse(
                    "the executor returned more bytes than the grant allows",
                    format!(
                        "packet={}, len={}, max_output_bytes={max}",
                        self.index,
                        done.output.len()
                    ),
                )),
                _ => Ok(done),
            }
        });
        match result {
            Err(error) => {
                let output_digest = self.store(store, &[])?;
                let receipt = self.complete(
                    log,
                    Done {
                        executor: identity,
                        termination: Termination::Refused,
                        refusal: Some(RefusalKind::ExecutorFailed),
                        output: &[],
                        output_digest,
                        calls: 1,
                        dispatch,
                    },
                )?;
                Ok(PacketReport::Escalated {
                    receipt,
                    cause: Escalation::ExecutorRefused { error },
                })
            }
            Ok(Execution { ended, output }) => {
                let output_digest = self.store(store, &output)?;
                let receipt = self.complete(
                    log,
                    Done {
                        executor: identity,
                        termination: Termination::Ran(ended),
                        refusal: None,
                        output: &output,
                        output_digest,
                        calls: 1,
                        dispatch,
                    },
                )?;
                let passed = log.receipts()[receipt].body().outcome == Outcome::Pass;
                Ok(if passed {
                    PacketReport::Passed { receipt }
                } else {
                    PacketReport::Failed { receipt }
                })
            }
        }
    }

    /// A refusal at the gate: no executor was asked and nothing was called.
    fn gate_refuse<S: DeliverableStore + ?Sized>(
        &mut self,
        kind: RefusalKind,
        error: OmError,
        call: &ToolCall,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let output_digest = self.store(store, &[])?;
        let receipt = self.complete(
            log,
            Done {
                executor: Digest32::ZERO,
                termination: Termination::Refused,
                refusal: Some(kind),
                output: &[],
                output_digest,
                calls: 0,
                dispatch: tool_dispatch(call, None),
            },
        )?;
        Ok(PacketReport::Escalated {
            receipt,
            cause: Escalation::GateRefused { kind, error },
        })
    }

    /// The gate and the call; see the module documentation.
    fn run_tool<S: DeliverableStore + ?Sized>(
        &mut self,
        engine: &Engine,
        call: &ToolCall,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let packet = self.index;
        let tool = tool_label(&call.tool);
        let Some((capability, grant)) = self.plan.capabilities().find(&call.tool) else {
            let error = refuse(
                "no capability in the plan grants this tool",
                format!(
                    "packet={packet}, tool={tool}, grants={}",
                    self.plan.capabilities().grants().len()
                ),
            );
            return self.gate_refuse(RefusalKind::NoGrant, error, call, log, store);
        };
        let grant: Capability = *grant;
        let Some(executor) = engine.tool_executor(grant.executor) else {
            let error = refuse(
                "the capability names an executor that is not attached",
                format!(
                    "packet={packet}, tool={tool}, capability={capability}, executor={}",
                    grant.executor
                ),
            );
            return self.gate_refuse(RefusalKind::ExecutorNotAttached, error, call, log, store);
        };
        if !executor.offers(&call.tool) {
            let error = refuse(
                "the executor named by the capability does not offer this tool",
                format!(
                    "packet={packet}, tool={tool}, capability={capability}, executor={}",
                    grant.executor
                ),
            );
            return self.gate_refuse(RefusalKind::ToolNotOffered, error, call, log, store);
        }
        let so_far = self.used[capability];
        if so_far >= grant.max_calls {
            let error = refuse(
                "the capability's calls are used up",
                format!(
                    "packet={packet}, tool={tool}, capability={capability}, \
                     used={so_far}, max_calls={}",
                    grant.max_calls
                ),
            );
            return self.gate_refuse(RefusalKind::GrantExhausted, error, call, log, store);
        }
        let limits = CallLimits {
            wall_millis: self.packet.budget.wall_millis.min(grant.max_wall_millis),
            max_output_bytes: grant.max_output_bytes,
        };
        let identity = executor.identity();
        let dispatch = tool_dispatch(
            call,
            Some(GrantUse {
                capability: capability as u32,
                ordinal: so_far + 1,
            }),
        );
        self.announce(log, identity, dispatch)?;
        self.used[capability] = so_far + 1;
        let result = executor.call_tool(call, &limits);
        self.finish_reached(
            identity,
            dispatch,
            result,
            Some(grant.max_output_bytes),
            log,
            store,
        )
    }
}

fn tool_dispatch(call: &ToolCall, grant: Option<GrantUse>) -> Dispatch {
    Dispatch::Tool {
        tool: call.tool,
        args: sha256(&call.args),
        args_len: call.args.len() as u64,
        grant,
    }
}
