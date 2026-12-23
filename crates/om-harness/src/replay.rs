//! Replay (gate G-HAR-2): from a verified log, the plan and the store, reach
//! the same typed decisions and the same deliverable digests, or say exactly
//! what differs.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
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
//!
//! # The chain of attempts and receipts
//!
//! Beside the per-receipt checks, replay walks the chain once. Every receipt
//! that reached an executor must come right after its attempt record (same
//! packet, attempt number, executor and dispatch); every attempt must be for
//! this plan and a packet it has, bind what the packet does, and number its
//! grant use 1, 2, 3 per capability in chain order. An attempt that no receipt
//! follows is not a mismatch but evidence that the run was interrupted there:
//! it is listed in [`ReplayReport::interrupted`].

use crate::digest::{empty_output_digest, judge_digest, plan_digest, sha256};
use crate::executor::{CallLimits, Executor};
use crate::ir::harness::{
    Action, Digest32, Dispatch, Ended, Outcome, Packet, Plan, ReceiptBody, RefusalKind,
    Termination, Verdict,
};
use crate::judge::{evaluate, outcome_of};
use crate::receipt::{Entry, ReceiptLog};
use crate::store::DeliverableStore;
use om_ir::OmError;

/// One way a receipt differs from what the plan, the store and the judges
/// give.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Difference {
    /// The receipt is for another plan.
    PlanDigestDiffers { recorded: Digest32, plan: Digest32 },
    /// The receipt names a packet index the plan does not have.
    PacketNotInPlan { packet: u32 },
    /// The executor identity is all zero exactly when no executor was asked
    /// (the receipt records no call); here it is not.
    ExecutorIdentityInconsistent {
        executor: Digest32,
        termination: Termination,
    },
    /// One tool call per packet that was handed to an executor, none for a
    /// packet that was not (not run, or refused at the gate).
    ToolCallsDiffer { recorded: u32, expected: u32 },
    /// A refusal kind is recorded exactly when the termination is `Refused`.
    RefusalInconsistent {
        termination: Termination,
        refusal: Option<RefusalKind>,
    },
    /// The receipt's dispatch is not what the packet's action is (a process
    /// for a tool, another tool, other arguments, other argument length).
    DispatchDiffers,
    /// The termination cannot come from this kind of action (an exit code for
    /// a tool call, a tool result for a process).
    TerminationDoesNotFitAction { termination: Termination },
    /// The grant the receipt names does not fit the plan.
    GrantInconsistent { why: &'static str },
    /// The receipt records a call, and no attempt record that matches it
    /// stands right before it in the chain (used by resume; replay reports
    /// the same fact as a chain difference).
    AttemptMissing,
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

/// Whether the body records a call that reached an executor.
pub(crate) fn reached(body: &ReceiptBody) -> bool {
    match body.termination {
        Termination::NotRun => false,
        Termination::Refused => body.refusal.is_some_and(RefusalKind::reached_executor),
        Termination::Ran(_) => true,
    }
}

/// What a dispatch must be for `packet`, checked against the plan's grants.
/// `reached` says whether an executor was asked; `executor` is its identity
/// (zero if none); `refusal` the recorded refusal; `output_len` the receipt's
/// output length (0 for an attempt record).
fn dispatch_differences(
    plan: &Plan,
    packet: &Packet,
    dispatch: &Dispatch,
    reached: bool,
    executor: Digest32,
    refusal: Option<RefusalKind>,
    output_len: u64,
) -> Vec<Difference> {
    let mut found = Vec::new();
    match (&packet.action, dispatch) {
        (Action::Process(_), Dispatch::Process) => {}
        (
            Action::Tool(call),
            Dispatch::Tool {
                tool,
                args,
                args_len,
                grant,
            },
        ) => {
            if *tool != call.tool
                || *args != sha256(&call.args)
                || *args_len != call.args.len() as u64
            {
                found.push(Difference::DispatchDiffers);
            }
            let held = plan.capabilities().find(tool);
            let bad = |why| Difference::GrantInconsistent { why };
            match grant {
                Some(used) => {
                    if !reached {
                        found.push(bad(
                            "a grant is recorded for a call that was refused at the gate",
                        ));
                    }
                    match plan.capabilities().grants().get(used.capability as usize) {
                        None => {
                            found.push(bad("the grant names a capability the plan does not have"))
                        }
                        Some(cap) => {
                            if cap.tool != *tool {
                                found.push(bad("the grant names a capability for another tool"));
                            }
                            if used.ordinal == 0 || used.ordinal > cap.max_calls {
                                found.push(bad(
                                    "the grant's ordinal is outside the capability's max_calls",
                                ));
                            }
                            if reached && executor != cap.executor {
                                found.push(bad("the executor is not the one the capability names"));
                            }
                            if output_len > cap.max_output_bytes {
                                found.push(bad("the output is longer than the capability allows"));
                            }
                        }
                    }
                }
                None => {
                    if reached {
                        found.push(bad("a call that reached an executor has no grant"));
                    }
                    match refusal {
                        Some(RefusalKind::NoGrant) if held.is_some() => {
                            found.push(bad(
                                "the call was refused for want of a grant, but the plan holds one",
                            ));
                        }
                        Some(
                            RefusalKind::GrantExhausted
                            | RefusalKind::ExecutorNotAttached
                            | RefusalKind::ToolNotOffered,
                        ) if held.is_none() => {
                            found.push(bad("the call was refused under a grant, but the plan holds none for the tool"));
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => found.push(Difference::DispatchDiffers),
    }
    found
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

    found.extend(audit_executor_identity(body));
    found.extend(audit_refusal_consistency(body));
    if let Termination::Ran(ended) = body.termination {
        if !termination_fits_action(&packet.action, &ended) {
            found.push(Difference::TerminationDoesNotFitAction {
                termination: body.termination,
            });
        }
    }
    let called = reached(body);
    found.extend(dispatch_differences(
        plan,
        packet,
        &body.dispatch,
        called,
        body.executor,
        body.refusal,
        body.output_len,
    ));
    found.extend(audit_tool_calls(body, called));
    let nothing_ran = matches!(body.termination, Termination::NotRun | Termination::Refused);
    found.extend(audit_output_not_empty(body, nothing_ran));

    let (aligned, judge_diffs) = audit_judge_definitions(packet, body);
    found.extend(judge_diffs);
    found.extend(audit_outcome(body));
    found.extend(audit_stored_output(store, body, aligned, packet));
    found
}

/// Whether the executor identity is consistent with whether a call reached an
/// executor.
fn audit_executor_identity(body: &ReceiptBody) -> Vec<Difference> {
    let called = reached(body);
    if (body.executor == Digest32::ZERO) == called {
        vec![Difference::ExecutorIdentityInconsistent {
            executor: body.executor,
            termination: body.termination,
        }]
    } else {
        Vec::new()
    }
}

/// Whether a refusal kind is recorded exactly when the termination is
/// `Refused`.
fn audit_refusal_consistency(body: &ReceiptBody) -> Vec<Difference> {
    if body.refusal.is_some() != (body.termination == Termination::Refused) {
        vec![Difference::RefusalInconsistent {
            termination: body.termination,
            refusal: body.refusal,
        }]
    } else {
        Vec::new()
    }
}

/// Whether `ended` can come from `action`.
fn termination_fits_action(action: &Action, ended: &Ended) -> bool {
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

/// Whether the recorded tool-call count matches whether a call reached an
/// executor.
fn audit_tool_calls(body: &ReceiptBody, called: bool) -> Vec<Difference> {
    let expected_calls = u32::from(called);
    if body.tool_calls_used != expected_calls {
        vec![Difference::ToolCallsDiffer {
            recorded: body.tool_calls_used,
            expected: expected_calls,
        }]
    } else {
        Vec::new()
    }
}

/// Whether a packet that was not run, or was refused, has no output.
fn audit_output_not_empty(body: &ReceiptBody, nothing_ran: bool) -> Vec<Difference> {
    if nothing_ran && (body.output != empty_output_digest() || body.output_len != 0) {
        vec![Difference::OutputNotEmpty {
            digest: body.output,
        }]
    } else {
        Vec::new()
    }
}

/// Whether the receipt's judge definitions match the plan's, returning whether
/// they are aligned alongside any difference.
fn audit_judge_definitions(packet: &Packet, body: &ReceiptBody) -> (bool, Vec<Difference>) {
    let definitions: Vec<Digest32> = packet.judges.iter().map(judge_digest).collect();
    let recorded: Vec<Digest32> = body.judges.iter().map(|j| j.definition).collect();
    let aligned = definitions == recorded;
    if aligned {
        (true, Vec::new())
    } else {
        (false, vec![Difference::JudgeDefinitionsDiffer])
    }
}

/// Whether the recorded outcome is what the recorded termination and verdicts
/// amount to.
fn audit_outcome(body: &ReceiptBody) -> Vec<Difference> {
    let verdicts: Vec<Verdict> = body.judges.iter().map(|j| j.verdict).collect();
    let derived = outcome_of(body.termination, &verdicts);
    if derived != body.outcome {
        vec![Difference::OutcomeDiffers {
            recorded: body.outcome,
            derived,
        }]
    } else {
        Vec::new()
    }
}

/// Store and judge checks against the stored output.
fn audit_stored_output<S: DeliverableStore + ?Sized>(
    store: &S,
    body: &ReceiptBody,
    aligned: bool,
    packet: &Packet,
) -> Vec<Difference> {
    let mut found = Vec::new();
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
    chain: Vec<ChainMismatch>,
    interrupted: Vec<usize>,
}

/// A way the chain of attempts and receipts is not what the engine writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChainDifference {
    /// A receipt that records a call has no attempt record right before it
    /// that matches it (packet, attempt number, executor, dispatch).
    ReceiptWithoutAttempt { receipt: usize },
    /// The attempt is for another plan.
    AttemptForOtherPlan,
    /// The attempt names a packet the plan does not have.
    AttemptPacketNotInPlan { packet: u32 },
    /// What the attempt records is not what the packet's action is, or its
    /// grant does not fit the plan (the differences are the receipt kind's).
    AttemptDispatchDiffers { difference: Difference },
    /// The attempt's grant ordinal is not the next one for its capability.
    AttemptOrdinalDiffers {
        capability: u32,
        recorded: u32,
        expected: u32,
    },
}

/// One chain difference, and the chain position (counting attempts and
/// receipts together) of the entry it was found in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainMismatch {
    pub entry: usize,
    pub difference: ChainDifference,
}

impl ReplayReport {
    /// How many receipts were checked.
    pub fn checked(&self) -> usize {
        self.checked
    }

    pub fn mismatches(&self) -> &[Mismatch] {
        &self.mismatches
    }

    /// What is wrong with the chain of attempts and receipts.
    pub fn chain_mismatches(&self) -> &[ChainMismatch] {
        &self.chain
    }

    /// Chain positions of attempt records that no receipt follows: the run
    /// was interrupted after the attempt was written. Evidence, not a
    /// mismatch.
    pub fn interrupted(&self) -> &[usize] {
        &self.interrupted
    }

    /// True when no receipt and no part of the chain differs from what replay
    /// derived. Interrupted attempts do not make a replay differ.
    pub fn identical(&self) -> bool {
        self.mismatches.is_empty() && self.chain.is_empty()
    }
}

/// The attempt that should stand right before the receipt at `receipt` (an
/// index among the receipts), if the receipt records a call.
fn attempt_before(log: &ReceiptLog, receipt: usize) -> Option<(usize, bool)> {
    let body = log.receipts()[receipt].body();
    let at = body.seq as usize;
    if at == 0 {
        return Some((0, false));
    }
    let entry = log.entries().nth(at - 1)?;
    let Entry::Attempt(attempt) = entry else {
        return Some((at - 1, false));
    };
    let a = attempt.body();
    let same = a.plan == body.plan
        && a.packet == body.packet
        && a.attempt == body.attempt
        && a.executor == body.executor
        && a.dispatch == body.dispatch;
    Some((at - 1, same))
}

/// A difference if the receipt at `receipt` records a call and no matching
/// attempt record stands right before it. Used by replay and by resume.
pub(crate) fn paired_with_attempt(log: &ReceiptLog, receipt: usize) -> Option<Difference> {
    let body = log.receipts()[receipt].body();
    if !reached(body) {
        return None;
    }
    match attempt_before(log, receipt) {
        Some((_, true)) => None,
        _ => Some(Difference::AttemptMissing),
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
    let (chain, interrupted) = audit_chain(digest, plan, log);
    ReplayReport {
        checked: log.receipts().len(),
        mismatches,
        chain,
        interrupted,
    }
}

/// The chain pass of [`replay`].
fn audit_chain(
    digest: Digest32,
    plan: &Plan,
    log: &ReceiptLog,
) -> (Vec<ChainMismatch>, Vec<usize>) {
    let mut chain = Vec::new();
    let mut interrupted = Vec::new();
    let mut ordinals = vec![0u32; plan.capabilities().grants().len()];
    let entries: Vec<Entry<'_>> = log.entries().collect();
    let mut receipt_index = 0usize;
    for (at, entry) in entries.iter().enumerate() {
        match entry {
            Entry::Receipt(_) => {
                if let Some(Difference::AttemptMissing) = paired_with_attempt(log, receipt_index) {
                    chain.push(ChainMismatch {
                        entry: at,
                        difference: ChainDifference::ReceiptWithoutAttempt {
                            receipt: receipt_index,
                        },
                    });
                }
                receipt_index += 1;
            }
            Entry::Attempt(attempt) => {
                let body = attempt.body();
                let mut push = |difference| {
                    chain.push(ChainMismatch {
                        entry: at,
                        difference,
                    })
                };
                if body.plan != digest {
                    push(ChainDifference::AttemptForOtherPlan);
                } else if let Some(packet) = plan.packets().get(body.packet as usize) {
                    for difference in dispatch_differences(
                        plan,
                        packet,
                        &body.dispatch,
                        true,
                        body.executor,
                        None,
                        0,
                    ) {
                        push(ChainDifference::AttemptDispatchDiffers { difference });
                    }
                    if let Dispatch::Tool {
                        grant: Some(used), ..
                    } = body.dispatch
                    {
                        if let Some(count) = ordinals.get_mut(used.capability as usize) {
                            *count += 1;
                            if used.ordinal != *count {
                                push(ChainDifference::AttemptOrdinalDiffers {
                                    capability: used.capability,
                                    recorded: used.ordinal,
                                    expected: *count,
                                });
                            }
                        }
                    }
                } else {
                    push(ChainDifference::AttemptPacketNotInPlan {
                        packet: body.packet,
                    });
                }
                let completed = matches!(
                    entries.get(at + 1),
                    Some(Entry::Receipt(r))
                        if r.body().plan == body.plan
                            && r.body().packet == body.packet
                            && r.body().attempt == body.attempt
                            && r.body().executor == body.executor
                            && r.body().dispatch == body.dispatch
                );
                if !completed {
                    interrupted.push(at);
                }
            }
        }
    }
    (chain, interrupted)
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

    /// Receipts that recorded no call (not run, or refused at the gate), so
    /// there was nothing to run again.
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
        if !reached(body) {
            not_run.push(index);
            continue;
        }
        let result = match &packet.action {
            Action::Process(command) => executor.execute(command, &packet.budget),
            Action::Tool(call) => {
                let limits = match body.dispatch {
                    Dispatch::Tool {
                        grant: Some(used), ..
                    } => plan
                        .capabilities()
                        .grants()
                        .get(used.capability as usize)
                        .map(|cap| CallLimits {
                            wall_millis: packet.budget.wall_millis.min(cap.max_wall_millis),
                            max_output_bytes: cap.max_output_bytes,
                        }),
                    _ => None,
                };
                match limits {
                    Some(limits) => executor.call_tool(call, &limits),
                    None => {
                        return Err(refuse(
                            "the receipt records a tool call with no usable grant",
                        ))
                    }
                }
            }
        };
        let (rerun, rerun_output, refusal) = match result {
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
