//! Replay (gate G-HAR-2): from a verified log, the plan and the store, reach
//! the same typed decisions and the same deliverable digests, or say exactly
//! what differs.
//!
//! [`replay`] does not run any command. For every receipt it loads the output
//! the receipt names (the store re-hashes it), runs every judge of the plan on
//! it again with the same functions the engine used, derives the outcome, and
//! compares all of it with what the receipt recorded. It also checks the rules
//! the engine follows: a packet has a receipt only after its dependencies
//! passed, and attempts count up.
//!
//! [`re_execute`] does run the commands again, with an executor, and reports
//! whether the same termination and the same output digest came back. Commands
//! can be non-deterministic; when they are, that is reported as a difference,
//! never hidden.

use crate::digest::{empty_output_digest, judge_digest, plan_digest, sha256};
use crate::executor::Executor;
use crate::judge::{evaluate, outcome_of};
use crate::receipt::ReceiptLog;
use crate::store::DeliverableStore;
use om_ir::harness::{Digest32, Outcome, Plan, ReceiptBody, Termination, Verdict};
use om_ir::OmError;

/// One way a receipt differs from what the plan, the store and the judges
/// give.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Difference {
    /// The receipt is for another plan.
    PlanDigestDiffers { recorded: Digest32, plan: Digest32 },
    /// The receipt names a packet index the plan does not have.
    PacketNotInPlan { packet: u32 },
    /// The executor identity is all zero exactly when no executor ran; here it
    /// is not.
    ExecutorIdentityInconsistent {
        executor: Digest32,
        termination: Termination,
    },
    /// One tool call per packet that was handed to an executor, none for a
    /// packet that was not.
    ToolCallsDiffer { recorded: u32, expected: u32 },
    /// A packet that was not run, or was refused, has no output.
    OutputNotEmpty { digest: Digest32 },
    /// The receipt's judge digests are not the digests of the plan's judges.
    JudgeDefinitionsDiffer,
    /// The recorded outcome is not what the recorded termination and verdicts
    /// amount to.
    OutcomeDiffers { recorded: Outcome, derived: Outcome },
    /// The store has nothing under the output digest.
    OutputMissing { digest: Digest32 },
    /// The store refused to give the output back (its bytes do not hash to
    /// the digest, or the file cannot be read).
    OutputUnreadable { digest: Digest32, error: OmError },
    /// The stored output is not as long as the receipt says.
    OutputLengthDiffers { recorded: u64, stored: u64 },
    /// Running judge `judge` on the stored output gives another verdict.
    VerdictDiffers {
        judge: usize,
        recorded: Verdict,
        rejudged: Verdict,
    },
    /// A dependency of the packet had not passed by the time of this receipt.
    DependencyNotPassed { dependency: usize },
    /// The attempt number is not 1 plus the receipts the packet had before.
    AttemptDiffers { recorded: u32, expected: u32 },
}

/// Everything wrong with one body, judged against the plan and the store. An
/// empty list means the body is what the plan, the judges and the stored
/// output give. Used by replay and by resume, so both apply one standard.
pub(crate) fn audit_body<S: DeliverableStore + ?Sized>(
    plan_digest: Digest32,
    plan: &Plan,
    body: &ReceiptBody,
    store: &S,
) -> Vec<Difference> {
    let mut found = Vec::new();
    if body.plan != plan_digest {
        found.push(Difference::PlanDigestDiffers {
            recorded: body.plan,
            plan: plan_digest,
        });
        return found;
    }
    let Some(packet) = plan.packets().get(body.packet as usize) else {
        found.push(Difference::PacketNotInPlan {
            packet: body.packet,
        });
        return found;
    };

    let nothing_ran = matches!(body.termination, Termination::NotRun | Termination::Refused);
    if (body.executor == Digest32::ZERO) != (body.termination == Termination::NotRun) {
        found.push(Difference::ExecutorIdentityInconsistent {
            executor: body.executor,
            termination: body.termination,
        });
    }
    let expected_calls = u32::from(body.termination != Termination::NotRun);
    if body.tool_calls_used != expected_calls {
        found.push(Difference::ToolCallsDiffer {
            recorded: body.tool_calls_used,
            expected: expected_calls,
        });
    }
    if nothing_ran && (body.output != empty_output_digest() || body.output_len != 0) {
        found.push(Difference::OutputNotEmpty {
            digest: body.output,
        });
    }

    let definitions: Vec<Digest32> = packet.judges.iter().map(judge_digest).collect();
    let recorded: Vec<Digest32> = body.judges.iter().map(|j| j.definition).collect();
    let aligned = definitions == recorded;
    if !aligned {
        found.push(Difference::JudgeDefinitionsDiffer);
    }

    let verdicts: Vec<Verdict> = body.judges.iter().map(|j| j.verdict).collect();
    let derived = outcome_of(body.termination, &verdicts);
    if derived != body.outcome {
        found.push(Difference::OutcomeDiffers {
            recorded: body.outcome,
            derived,
        });
    }

    match store.get(&body.output) {
        Ok(None) => found.push(Difference::OutputMissing {
            digest: body.output,
        }),
        Err(error) => found.push(Difference::OutputUnreadable {
            digest: body.output,
            error,
        }),
        Ok(Some(output)) => {
            if output.len() as u64 != body.output_len {
                found.push(Difference::OutputLengthDiffers {
                    recorded: body.output_len,
                    stored: output.len() as u64,
                });
            }
            if aligned {
                for (at, (judge, said)) in packet.judges.iter().zip(&body.judges).enumerate() {
                    let rejudged = evaluate(judge, body.termination, &output);
                    if rejudged != said.verdict {
                        found.push(Difference::VerdictDiffers {
                            judge: at,
                            recorded: said.verdict,
                            rejudged,
                        });
                    }
                }
            }
        }
    }
    found
}

/// One difference, and the receipt (by index in the log) it was found in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    pub receipt: usize,
    pub difference: Difference,
}

/// What [`replay`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    checked: usize,
    mismatches: Vec<Mismatch>,
}

impl ReplayReport {
    /// How many receipts were checked.
    pub fn checked(&self) -> usize {
        self.checked
    }

    pub fn mismatches(&self) -> &[Mismatch] {
        &self.mismatches
    }

    /// True when no receipt differs from what replay derived.
    pub fn identical(&self) -> bool {
        self.mismatches.is_empty()
    }
}

/// Replays `log` against `plan` and `store`; see the module documentation.
/// Never refuses: a receipt that cannot be checked is a mismatch in the
/// report.
pub fn replay<S: DeliverableStore + ?Sized>(
    plan: &Plan,
    log: &ReceiptLog,
    store: &S,
) -> ReplayReport {
    let digest = plan_digest(plan);
    let mut last: Vec<Option<Outcome>> = vec![None; plan.packets().len()];
    let mut attempts: Vec<u32> = vec![0; plan.packets().len()];
    let mut mismatches = Vec::new();
    for (index, receipt) in log.receipts().iter().enumerate() {
        let body = receipt.body();
        let mut found = audit_body(digest, plan, body, store);
        let at = body.packet as usize;
        if body.plan == digest {
            if let Some(packet) = plan.packets().get(at) {
                for &dependency in &packet.dependencies {
                    let passed = last
                        .get(dependency as usize)
                        .is_some_and(|o| *o == Some(Outcome::Pass));
                    if !passed {
                        found.push(Difference::DependencyNotPassed {
                            dependency: dependency as usize,
                        });
                    }
                }
                attempts[at] += 1;
                if body.attempt != attempts[at] {
                    found.push(Difference::AttemptDiffers {
                        recorded: body.attempt,
                        expected: attempts[at],
                    });
                }
                last[at] = Some(body.outcome);
            }
        }
        mismatches.extend(found.into_iter().map(|difference| Mismatch {
            receipt: index,
            difference,
        }));
    }
    ReplayReport {
        checked: log.receipts().len(),
        mismatches,
    }
}

/// What running one receipt's command again gave, beside what was recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReExecution {
    /// The receipt's index in the log.
    pub receipt: usize,
    pub recorded: Termination,
    /// [`Termination::Refused`] if the executor could not run the command.
    pub rerun: Termination,
    pub recorded_output: Digest32,
    pub rerun_output: Digest32,
    /// Whether the executor is the one that ran it the first time.
    pub same_executor: bool,
    /// Why the executor could not run the command, when `rerun` is
    /// [`Termination::Refused`].
    pub refusal: Option<OmError>,
}

impl ReExecution {
    /// True if the termination, the output or the executor differs.
    pub fn differs(&self) -> bool {
        self.recorded != self.rerun
            || self.recorded_output != self.rerun_output
            || !self.same_executor
    }
}

/// What [`re_execute`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReExecutionReport {
    executions: Vec<ReExecution>,
    not_run: Vec<usize>,
}

impl ReExecutionReport {
    pub fn executions(&self) -> &[ReExecution] {
        &self.executions
    }

    /// Receipts that recorded no run, so there was nothing to run again.
    pub fn not_run(&self) -> &[usize] {
        &self.not_run
    }

    /// The re-executions whose result differs from the receipt's.
    pub fn differing(&self) -> Vec<&ReExecution> {
        self.executions.iter().filter(|e| e.differs()).collect()
    }

    pub fn identical(&self) -> bool {
        self.executions.iter().all(|e| !e.differs())
    }
}

/// Runs the command of every receipt again with `executor` and compares the
/// termination and the output digest with the receipt. Refuses if a receipt is
/// for another plan or names a packet the plan does not have.
pub fn re_execute<E: Executor + ?Sized>(
    plan: &Plan,
    log: &ReceiptLog,
    executor: &E,
) -> Result<ReExecutionReport, OmError> {
    let digest = plan_digest(plan);
    let mut executions = Vec::new();
    let mut not_run = Vec::new();
    for (index, receipt) in log.receipts().iter().enumerate() {
        let body = receipt.body();
        let refuse = |what: &str| {
            OmError::Refused(format!(
                "harness.replay: {what} (receipt={index}, packet={})",
                body.packet
            ))
        };
        if body.plan != digest {
            return Err(refuse("the receipt is for another plan"));
        }
        let Some(packet) = plan.packets().get(body.packet as usize) else {
            return Err(refuse("the receipt names a packet the plan does not have"));
        };
        if body.termination == Termination::NotRun {
            not_run.push(index);
            continue;
        }
        let (rerun, rerun_output, refusal) = match executor.execute(&packet.command, &packet.budget)
        {
            Ok(done) => (Termination::Ran(done.ended), sha256(&done.output), None),
            Err(error) => (Termination::Refused, empty_output_digest(), Some(error)),
        };
        executions.push(ReExecution {
            receipt: index,
            recorded: body.termination,
            rerun,
            recorded_output: body.output,
            rerun_output,
            same_executor: executor.identity() == body.executor,
            refusal,
        });
    }
    Ok(ReExecutionReport {
        executions,
        not_run,
    })
}
