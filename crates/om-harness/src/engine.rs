//! The fail-closed engine.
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

use crate::digest::{judge_digest, plan_digest};
use crate::executor::{Execution, Executor};
use crate::judge::{evaluate, outcome_of};
use crate::receipt::ReceiptLog;
use crate::replay::{audit_body, Difference};
use crate::store::DeliverableStore;
use om_ir::harness::{
    Digest32, JudgeVerdict, Outcome, Packet, Plan, ReceiptBody, Termination, Verdict,
};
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

/// Runs plans. Holds the executor, or says it has none.
pub struct Engine {
    executor: Option<Box<dyn Executor>>,
}

impl Engine {
    /// An engine with no executor: nothing it does can pass (gate G-HAR-1).
    pub fn without_executor() -> Engine {
        Engine { executor: None }
    }

    pub fn with_executor<E: Executor + 'static>(executor: E) -> Engine {
        Engine {
            executor: Some(Box::new(executor)),
        }
    }

    /// Runs `plan` from the start into a new log.
    pub fn run<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        store: &mut S,
    ) -> Result<RunReport, OmError> {
        let carried = vec![None; plan.packets().len()];
        self.walk(plan, ReceiptLog::empty(), carried, Vec::new(), store)
    }

    /// Continues `prior`; see the module documentation for what is carried.
    /// The report's log holds the prior receipts and then the new ones.
    pub fn resume<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        prior: &ReceiptLog,
        store: &mut S,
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
            let differences = audit_body(digest, plan, receipt.body(), &*store);
            if differences.is_empty() {
                carried[index] = Some(at);
            } else {
                not_carried.push((index, NotCarried::ReceiptDoesNotCheck { differences }));
            }
        }
        self.walk(plan, prior.clone(), carried, not_carried, store)
    }

    fn walk<S: DeliverableStore + ?Sized>(
        &self,
        plan: &Plan,
        mut log: ReceiptLog,
        carried: Vec<Option<usize>>,
        not_carried: Vec<(usize, NotCarried)>,
        store: &mut S,
    ) -> Result<RunReport, OmError> {
        let digest = plan_digest(plan);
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
            let step = Step {
                plan: digest,
                index,
                attempt,
                packet,
            };
            let report = match &self.executor {
                None => step.escalate_without_executor(&mut log, store)?,
                Some(executor) => step.run_with(executor.as_ref(), &mut log, store)?,
            };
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

/// One packet about to get a receipt.
struct Step<'a> {
    plan: Digest32,
    index: usize,
    attempt: u32,
    packet: &'a Packet,
}

impl Step<'_> {
    /// The body for a command that ended as `termination` with `output`, after
    /// `calls` tool calls. The outcome and every verdict come from the same two
    /// functions replay uses. `prev` and `seq` are overwritten by the log when
    /// the body is minted.
    fn body(
        &self,
        executor: Digest32,
        termination: Termination,
        output: &[u8],
        output_digest: Digest32,
        calls: u32,
    ) -> ReceiptBody {
        let judges: Vec<JudgeVerdict> = self
            .packet
            .judges
            .iter()
            .map(|judge| JudgeVerdict {
                definition: judge_digest(judge),
                verdict: evaluate(judge, termination, output),
            })
            .collect();
        let verdicts: Vec<Verdict> = judges.iter().map(|j| j.verdict).collect();
        ReceiptBody {
            plan: self.plan,
            packet: self.index as u32,
            attempt: self.attempt,
            outcome: outcome_of(termination, &verdicts),
            executor,
            termination,
            output: output_digest,
            output_len: output.len() as u64,
            judges,
            tool_calls_used: calls,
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

    /// No executor: an Escalate receipt that says so. Never a Pass.
    fn escalate_without_executor<S: DeliverableStore + ?Sized>(
        &self,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let output_digest = self.store(store, &[])?;
        let body = self.body(Digest32::ZERO, Termination::NotRun, &[], output_digest, 0);
        let receipt = log.mint(body);
        Ok(PacketReport::Escalated {
            receipt,
            cause: Escalation::NoExecutor {
                hole: HoleId::Harness01,
            },
        })
    }

    /// Asks the executor to run the command and judges what came back.
    fn run_with<S: DeliverableStore + ?Sized>(
        &self,
        executor: &dyn Executor,
        log: &mut ReceiptLog,
        store: &mut S,
    ) -> Result<PacketReport, OmError> {
        let identity = executor.identity();
        match executor.execute(&self.packet.command, &self.packet.budget) {
            Err(error) => {
                let output_digest = self.store(store, &[])?;
                let body = self.body(identity, Termination::Refused, &[], output_digest, 1);
                let receipt = log.mint(body);
                Ok(PacketReport::Escalated {
                    receipt,
                    cause: Escalation::ExecutorRefused { error },
                })
            }
            Ok(Execution { ended, output }) => {
                let output_digest = self.store(store, &output)?;
                let body = self.body(identity, Termination::Ran(ended), &output, output_digest, 1);
                let passed = body.outcome == Outcome::Pass;
                let receipt = log.mint(body);
                Ok(if passed {
                    PacketReport::Passed { receipt }
                } else {
                    PacketReport::Failed { receipt }
                })
            }
        }
    }
}
