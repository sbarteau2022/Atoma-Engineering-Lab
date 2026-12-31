//! The ABI mapping: the scheduler's step plan to the engine binding's plan,
//! and the engine binding's report to the scheduler's step result.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! Both are pure functions. Neither supplies a default for a field that the
//! other side does not have: a plan that uses a field the engine binding does
//! not carry is refused by name (the caller ends that plan's sequences with
//! `RT_UNSUPPORTED`), and a report that contradicts itself is a refusal that
//! the caller treats as a broken engine contract.
//!
//! # Plan, scheduler to engine
//!
//! | `om_sched::abi::StepPlan` | `om_engine_sys::engine::StepPlan` |
//! |---|---|
//! | `abi_version` | must be 4, else refused (the binding has no field) |
//! | `mode` | must be `RT_MODE_DETERMINISTIC`, else refused (the binding has no field; the engine runs deterministic) |
//! | `reserved_v3`, `embed_spans` | must be 0 / empty, else refused |
//! | `draft_tokens` | empty, else refused; except through [`engine_plan_with_drafts`] for the drafts a draft lane's admitted proposal made (packet B1-LANE), which go to `Engine::run_drafted` |
//! | `plan_id` | `plan_id` |
//! | `seq.seq_id` | `seq_id` |
//! | `query_tokens(i)` (`cu_seqlens`) | `tokens`; `query_len` must equal its length |
//! | `seq.context_len` | `context_len`; `first_position` must equal it |
//! | `pages_of(i)` (`block_offset`, `block_count`) | `pages` as `PageId` |
//! | `seq.snapshot_in`, `snapshot_out` | `Option<SnapshotId>`; generation 0 is `None` |
//! | `seq.sample` | `Greedy` for `RT_SAMPLE_GREEDY`, `Seeded` for `RT_SAMPLE_SEEDED`, else refused |
//! | `seq.flags` | 0, or `RT_SEQ_RELAY` (packet ASYNC-1), which goes to `Engine::submit` as the relay list ([`relay_ids`]); else refused |
//! | `reserved`, `embed_count` | must be 0, else refused |
//! | `seq.draft_offset`, `draft_count` | 0, else refused; except as for `draft_tokens` above |
//! | `seq.emit_logits` | `emit_logits`; 0 or 1, else refused |
//!
//! # Report, engine to scheduler
//!
//! | `om_engine_sys::engine::StepReport` | `om_sched::abi::StepResult` |
//! |---|---|
//! | `plan_id` | `plan_id`, must be the plan's |
//! | `status` | `status`, must be the first failing sequence's status |
//! | `seqs[i]` | `seqs[i]`: `seq_id` (must be the plan's, in plan order), `status`, `accepted_drafts`, `snapshot_out` (`None` is `{0, 0}`) |
//! | `seqs[i].tokens` | the flat `tokens`, with `token_offset` and `token_count` |
//! | `encode_ns`, `gpu_ns`, `receipt_sha256` | the same fields, as reported (`gpu_ns` is the engine's own, 0 on a CPU executor: the scheduler's field has no "not reported") |
//! | `logits`, `timeline`, `failure` | not carried (the scheduler has no field; the driver keeps the timeline for the core log) |

use om_engine_sys::engine::{self, PageId, RunFailure, SeqReport, SnapshotId, StepReport};
use om_ir::OmError;
use om_sched::abi::{
    SnapRef, StepPlan, StepResult, RT_ABI_VERSION, RT_INTERNAL, RT_MODE_DETERMINISTIC, RT_OK,
    RT_SAMPLE_GREEDY, RT_SAMPLE_SEEDED, RT_SEQ_RELAY,
};

/// Packet ASYNC-1. The sequences of `plan` marked `RT_SEQ_RELAY`, in plan
/// order: the relay list `Engine::submit` takes.
pub(crate) fn relay_ids(plan: &StepPlan) -> Vec<u64> {
    plan.seqs()
        .iter()
        .filter(|s| s.flags == RT_SEQ_RELAY)
        .map(|s| s.seq_id)
        .collect()
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("drive.map: {what} ({detail})"))
}

/// The engine binding's plan for a scheduler plan. Refuses, by field, every
/// plan that uses something the binding does not carry, drafts included.
pub fn engine_plan(plan: &StepPlan) -> Result<engine::StepPlan, OmError> {
    plan_of(plan, None)
}

/// What a draft lane's admitted proposal planned: the sequence and its
/// drafts (packet B1-LANE).
#[derive(Clone, Copy, Debug)]
pub struct AdmittedDrafts<'a> {
    pub seq_id: u64,
    pub tokens: &'a [u32],
}

/// As [`engine_plan`], and the drafts to run it with. A plan with drafts is
/// accepted only when `admitted` names them: one sequence, that sequence,
/// exactly those tokens. Every other plan with drafts is refused as
/// [`engine_plan`] refuses it; a plan without drafts maps as it does there.
pub fn engine_plan_with_drafts(
    plan: &StepPlan,
    admitted: Option<AdmittedDrafts<'_>>,
) -> Result<(engine::StepPlan, Vec<u32>), OmError> {
    if plan.draft_tokens().is_empty() {
        return Ok((plan_of(plan, None)?, Vec::new()));
    }
    let Some(a) = admitted else {
        return Ok((plan_of(plan, None)?, Vec::new()));
    };
    let s = match plan.seqs() {
        [s] => s,
        seqs => {
            return Err(refuse(
                "drafts are verified for a plan of one sequence only",
                format!("plan_id={}, seqs={}", plan.plan_id(), seqs.len()),
            ))
        }
    };
    // One sequence: the plan's draft tokens are its own.
    if s.seq_id != a.seq_id || plan.draft_tokens() != a.tokens {
        return Err(refuse(
            "the plan's drafts are not the ones the draft lane's admitted proposal made",
            format!(
                "plan_id={}, seq_id={}, admitted_seq_id={}, drafts={}, admitted={}",
                plan.plan_id(),
                s.seq_id,
                a.seq_id,
                plan.draft_tokens().len(),
                a.tokens.len()
            ),
        ));
    }
    Ok((plan_of(plan, Some(a))?, a.tokens.to_vec()))
}

fn plan_of(
    plan: &StepPlan,
    admitted: Option<AdmittedDrafts<'_>>,
) -> Result<engine::StepPlan, OmError> {
    if plan.abi_version() != RT_ABI_VERSION {
        return Err(refuse(
            "the plan is another ABI version than the binding's",
            format!(
                "plan_id={}, abi_version={}, binding={RT_ABI_VERSION}",
                plan.plan_id(),
                plan.abi_version()
            ),
        ));
    }
    if plan.mode() != RT_MODE_DETERMINISTIC {
        return Err(refuse(
            "the binding runs the engine deterministic only",
            format!("plan_id={}, mode={}", plan.plan_id(), plan.mode()),
        ));
    }
    let drafts_ok = admitted.is_some();
    if plan.reserved_v3() != 0
        || (!drafts_ok && !plan.draft_tokens().is_empty())
        || !plan.embed_spans().is_empty()
    {
        return Err(refuse(
            "the plan has drafts, embeds or a reserved field the binding has no field for",
            format!(
                "plan_id={}, reserved_v3={}, drafts={}, embed_spans={}",
                plan.plan_id(),
                plan.reserved_v3(),
                plan.draft_tokens().len(),
                plan.embed_spans().len()
            ),
        ));
    }
    let mut seqs = Vec::with_capacity(plan.seqs().len());
    for (i, s) in plan.seqs().iter().enumerate() {
        let at = || format!("plan_id={}, seq_id={}, index={i}", plan.plan_id(), s.seq_id);
        let tokens = plan
            .query_tokens(i)
            .ok_or_else(|| refuse("the plan's cu_seqlens do not cover a sequence", at()))?;
        if s.query_len as usize != tokens.len() {
            return Err(refuse(
                "query_len is not the length of the sequence's tokens",
                format!(
                    "{}, query_len={}, tokens={}",
                    at(),
                    s.query_len,
                    tokens.len()
                ),
            ));
        }
        if s.first_position != s.context_len {
            return Err(refuse(
                "first_position is not context_len, and the binding has no field for it",
                format!(
                    "{}, first_position={}, context_len={}",
                    at(),
                    s.first_position,
                    s.context_len
                ),
            ));
        }
        if (s.flags != 0 && s.flags != RT_SEQ_RELAY)
            || (s.flags == RT_SEQ_RELAY && s.draft_count != 0)
            || s.reserved != 0
        {
            return Err(refuse(
                "a flag or reserved field the binding has no field for is set",
                format!(
                    "{}, flags={}, draft_count={}, reserved={}",
                    at(),
                    s.flags,
                    s.draft_count,
                    s.reserved
                ),
            ));
        }
        if s.emit_logits > 1 {
            return Err(refuse(
                "emit_logits is neither 0 nor 1",
                format!("{}, emit_logits={}", at(), s.emit_logits),
            ));
        }
        let pages = plan
            .pages_of(i)
            .ok_or_else(|| refuse("the plan's block table does not cover a sequence", at()))?
            .iter()
            .map(|p| PageId {
                index: p.index,
                generation: p.generation,
            })
            .collect();
        let snapshot = |r: SnapRef| {
            (r.generation != 0).then_some(SnapshotId {
                index: r.index,
                generation: r.generation,
            })
        };
        let sample = match s.sample.kind {
            RT_SAMPLE_GREEDY => engine::Sample::Greedy,
            RT_SAMPLE_SEEDED => engine::Sample::Seeded {
                seed: s.sample.seed,
                temperature: s.sample.temperature,
                top_p: s.sample.top_p,
                top_k: s.sample.top_k,
            },
            other => {
                return Err(refuse(
                    "the sample kind is neither greedy nor seeded",
                    format!("{}, kind={other}", at()),
                ))
            }
        };
        seqs.push(engine::SeqPlan {
            seq_id: s.seq_id,
            context_len: s.context_len,
            tokens: tokens.to_vec(),
            pages,
            snapshot_in: snapshot(s.snapshot_in),
            snapshot_out: snapshot(s.snapshot_out),
            sample,
            emit_logits: s.emit_logits == 1,
        });
    }
    Ok(engine::StepPlan {
        plan_id: plan.plan_id(),
        seqs,
    })
}

/// The scheduler's step result for the engine's report of `plan`. A sequence
/// the engine refused stays a failing row of its own: nothing here folds one
/// sequence's status into another's.
pub fn step_result(plan: &StepPlan, report: &StepReport) -> Result<StepResult, OmError> {
    if report.plan_id != plan.plan_id() {
        return Err(refuse(
            "the report is for another plan",
            format!(
                "plan_id={}, report_plan_id={}",
                plan.plan_id(),
                report.plan_id
            ),
        ));
    }
    if report.seqs.len() != plan.seqs().len() {
        return Err(refuse(
            "the report has another number of sequences than the plan",
            format!(
                "plan_id={}, planned={}, reported={}",
                plan.plan_id(),
                plan.seqs().len(),
                report.seqs.len()
            ),
        ));
    }
    let mut first_failing = RT_OK;
    let mut rows = Vec::with_capacity(report.seqs.len());
    let mut tokens = Vec::with_capacity(report.seqs.len());
    for (i, (planned, got)) in plan.seqs().iter().zip(&report.seqs).enumerate() {
        row(plan.plan_id(), planned.seq_id, got)?;
        let n = got.accepted_drafts as usize;
        if got.status == RT_OK {
            let drafts = plan.drafts_of(i).and_then(|d| d.get(..n));
            let snapshot = got.snapshot_out.map(|s| (s.index, s.generation));
            let out = planned.snapshot_out;
            if got.tokens.len().checked_sub(1) != Some(n)
                || drafts.is_none()
                || got.tokens.get(..n) != drafts
                || snapshot != (out.generation != 0).then_some((out.index, out.generation))
            {
                return Err(refuse(
                    "unexpected token count, draft prefix or snapshot",
                    format!(
                        "plan_id={}, seq_id={}, accepted={n}",
                        plan.plan_id(),
                        got.seq_id
                    ),
                ));
            }
        } else if n != 0 {
            return Err(refuse("a failing sequence accepted drafts", got.seq_id));
        }
        if first_failing == RT_OK && got.status != RT_OK {
            first_failing = got.status;
        }
        rows.push(om_sched::abi::SeqResult {
            seq_id: got.seq_id,
            token_offset: u32::try_from(tokens.len()).map_err(|_| {
                refuse(
                    "the step's tokens do not fit 32 bits",
                    format!("plan_id={}", plan.plan_id()),
                )
            })?,
            token_count: u32::try_from(got.tokens.len()).map_err(|_| {
                refuse(
                    "a sequence's tokens do not fit 32 bits",
                    format!("plan_id={}, seq_id={}", plan.plan_id(), got.seq_id),
                )
            })?,
            accepted_drafts: got.accepted_drafts,
            status: got.status,
            snapshot_out: got.snapshot_out.map_or(SnapRef::NONE, |s| SnapRef {
                index: s.index,
                generation: s.generation,
            }),
        });
        tokens.extend_from_slice(&got.tokens);
    }
    if report.status != first_failing {
        return Err(refuse(
            "the plan status is not the first failing sequence's status",
            format!(
                "plan_id={}, status={}, first_failing={first_failing}",
                plan.plan_id(),
                report.status
            ),
        ));
    }
    Ok(StepResult {
        plan_id: report.plan_id,
        status: report.status,
        seqs: rows,
        tokens,
        encode_ns: report.encode_ns,
        gpu_ns: report.gpu_ns,
        receipt_sha256: report.receipt_sha256,
    })
}

fn row(plan_id: u64, planned_id: u64, got: &SeqReport) -> Result<(), OmError> {
    if got.seq_id != planned_id {
        return Err(refuse(
            "a reported sequence is not the sequence planned at its place",
            format!(
                "plan_id={plan_id}, planned_seq_id={planned_id}, reported_seq_id={}",
                got.seq_id
            ),
        ));
    }
    if got.status != RT_OK && !got.tokens.is_empty() {
        return Err(refuse(
            "a failing sequence carries tokens",
            format!(
                "plan_id={plan_id}, seq_id={}, status={}, tokens={}",
                got.seq_id,
                got.status,
                got.tokens.len()
            ),
        ));
    }
    Ok(())
}

/// What the engine's failure to run a plan means for the scheduler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failed {
    /// The engine refused the whole plan with this `RT_*` status. The plan's
    /// sequences end with `StepFailed(status)`; every other request goes on.
    Step { status: i32, text: String },
    /// The binding's contract with the engine broke (an answer for another
    /// plan, a deadline passed with a ticket outstanding). The engine cannot
    /// be trusted for the next step, so the driver stops.
    Contract { text: String },
}

/// Sorts a [`RunFailure`].
pub fn classify(failure: &RunFailure) -> Failed {
    match failure {
        RunFailure::Engine(r) if r.status != RT_OK => Failed::Step {
            status: r.status,
            text: failure.to_string(),
        },
        RunFailure::Engine(_) => Failed::Contract {
            text: format!("{failure}; the engine refused with status RT_OK"),
        },
        RunFailure::Binding(e) => Failed::Contract {
            text: format!("{e} (status {RT_INTERNAL} is not reported to the scheduler)"),
        },
    }
}
