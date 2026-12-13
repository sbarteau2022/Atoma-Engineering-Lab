//! The persistent core's log, written from the scheduler's steps.
//!
//! [`Recorder`] turns what the scheduler planned and what the engine
//! returned into `om_core` receipts. It is the driver's equivalent of
//! `om_core::reference::ReferenceCore::step`, for plans that a scheduler (not
//! the adapter) built: the same reads of the context pages before the step
//! and of the written pages and the state after it, the same tags under the
//! identity, the same fields reported or not reported for the same reasons.
//! It is shared by the live driver and by [`crate::run::verify_run`], so a
//! replay writes the log by the code that wrote it.
//!
//! # One core request per admission attempt
//!
//! The core log requires the positions of a request's steps to be contiguous.
//! A request that the scheduler preempts and later recomputes starts again
//! from position 0 (or from a prefix hit), so each admission is its own core
//! request, with the id `(attempt << 48) | request_id`. Request ids at or
//! above 2^48 are refused at submit. The prompt of attempt `n` is the
//! original prompt followed by every token generated so far, its token budget
//! is what remains, and the attempt that was preempted closes with
//! `StopReason::Preempted`.
//!
//! # Where the receipt fields come from
//!
//! | Field | Source |
//! |---|---|
//! | `input_tokens`, `position_start`, `plan_id` | the scheduler's plan |
//! | `phase` | `Decode` when `position_start` is at or after the attempt's prompt length, else `PrefillChunk` |
//! | `outputs` | the token the engine returned, in the last row, when that row is the last known token of the attempt (`context_len + rows == tokens known`); earlier rows `Unused` |
//! | `engine_receipt` | `receipt_sha256` of the report |
//! | `pages_read` | the plan's context pages, read before the step (a prefix hit is among them: `pages_restored` stays empty, the driver has no store) |
//! | `pages_appended` | the pages the step's rows landed in, read after it |
//! | `state_after` | the plan's `snapshot_out`, read after the step; `Value(None)` without one |
//! | `logits` | `NotReported(LogitsNotRequested)`: the scheduler's plans never ask for logits |
//! | `band`, `launches`, `weight_bytes_read` | `NotReported(NoKernelRegistry)`, `NotReported(NoPerKernelCounters)` (the reference executor has neither) |
//! | `store_calls`, `compiles`, `graph_builds` | `NotReported(NoStoreCounter)`, `NotReported(NoBuildCounters)` |
//! | measured `wall_ns`, `encode_ns` | the engine's timeline (`done_ns - submit_ns`) and the report's `encode_ns` |
//! | measured `gpu_ns`, `launch_times` | `NotReported(NoGpuTimer)`, `NotReported(NoPerKernelCounters)` |
//! | `time_budget_ms` | `(deadline - now) * ms_per_tick` at admission; `u32::MAX` for a request with no deadline (the field has no "none") |
//! | `SamplingRule` | the request's own (a seeded request's base seed; the plans carry seeds derived per step) |
//!
//! A step the engine refused (the whole step or this sequence) writes no step
//! receipt: the core log has no shape for a refused step that the scheduler
//! planned (`StepRefusal` is for a step the core itself declines). The request
//! closes with `StopReason::Refusal`, and the failure is in the scheduler's
//! logs (`StepFailed`) and the regulator's (a `Skip` with `EngineError`).

use crate::policy::refuse;
use om_core::{CoreLog, Identity, RequestClose, StepDraft};
use om_engine_sys::engine::{Engine, PageId, SnapshotId, StepReport};
use om_ir::core::{
    NotReportedReason, PageRef, Phase, Reported, RequestMeasured, RowOutput, SamplingRule,
    StepMeasured, StopReason,
};
use om_ir::harness::Digest32;
use om_ir::OmError;
use om_sched::abi::{StepPlan, RT_OK};
use om_sched::types::{FinishReason, Request, RequestSampling};
use om_sched::Completion;
use std::collections::BTreeMap;
use std::time::Instant;

/// The core-log request id of attempt `attempt` of `request`.
pub fn core_request_id(attempt: u32, request: u64) -> u64 {
    (u64::from(attempt) << 48) | request
}

/// The largest request id the driver accepts.
pub const MAX_REQUEST_ID: u64 = (1 << 48) - 1;

struct Open {
    core_id: u64,
    /// The prompt length of this attempt.
    prompt_len: u32,
    /// Tokens of this attempt known so far: its prompt and what it generated.
    known: u32,
    opened_at: Instant,
}

struct Live {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    sampling: RequestSampling,
    max_new: u32,
    deadline: Option<u64>,
    attempts: u32,
    open: Option<Open>,
}

/// What the engine said about the pages and state a step touched, read before
/// the step (the context) so that the report can be recorded after it.
pub(crate) struct PreRead {
    /// Per plan sequence: the context pages as they were before the step.
    pages: Vec<Option<Vec<PageRef>>>,
}

pub(crate) struct Recorder {
    log: CoreLog,
    identity: Identity,
    page_tokens: u32,
    ms_per_tick: u32,
    live: BTreeMap<u64, Live>,
}

fn sampling_rule(s: &RequestSampling) -> Result<SamplingRule, OmError> {
    match *s {
        RequestSampling::Greedy => Ok(SamplingRule::GREEDY),
        RequestSampling::Seeded {
            seed,
            temperature,
            top_p,
            top_k,
        } => SamplingRule::seeded(seed, temperature, top_p, top_k),
    }
}

impl Recorder {
    pub fn new(identity: Identity, page_tokens: u32, ms_per_tick: u32) -> Recorder {
        Recorder {
            log: CoreLog::new(&identity),
            identity,
            page_tokens,
            ms_per_tick,
            live: BTreeMap::new(),
        }
    }

    pub fn log(&self) -> &CoreLog {
        &self.log
    }

    pub fn into_log(self) -> Result<CoreLog, OmError> {
        if let Some(id) = self.live.keys().next() {
            return Err(refuse(
                "drive.record",
                "a request is still live",
                format!("request_id={id}, live={}", self.live.len()),
            ));
        }
        Ok(self.log)
    }

    /// Remembers a request the core accepted.
    pub fn submitted(&mut self, req: &Request) {
        self.live.insert(
            req.id,
            Live {
                prompt: req.prompt.clone(),
                generated: Vec::new(),
                sampling: req.sampling,
                max_new: req.max_new_tokens,
                deadline: req.deadline,
                attempts: 0,
                open: None,
            },
        );
    }

    /// Opens the core request of a new admission attempt.
    pub fn admitted(&mut self, id: u64, now: u64) -> Result<(), OmError> {
        let ms_per_tick = u64::from(self.ms_per_tick);
        let l = self.live.get_mut(&id).ok_or_else(|| {
            refuse(
                "drive.record",
                "an admission for a request the recorder does not know",
                format!("request={id}"),
            )
        })?;
        if l.open.is_some() {
            return Err(refuse(
                "drive.record",
                "an admission for a request that already has an open attempt",
                format!("request={id}"),
            ));
        }
        let mut prompt = l.prompt.clone();
        prompt.extend_from_slice(&l.generated);
        let time_budget_ms = match l.deadline {
            None => u32::MAX,
            Some(d) => {
                u32::try_from(d.saturating_sub(now).saturating_mul(ms_per_tick)).unwrap_or(u32::MAX)
            }
        };
        let core_id = core_request_id(l.attempts, id);
        let prompt_len = prompt.len() as u32;
        self.log.begin(om_core::RequestOpen {
            request_id: core_id,
            prompt,
            sampling: sampling_rule(&l.sampling)?,
            token_budget: l.max_new - l.generated.len() as u32,
            time_budget_ms,
            pages_restored: Vec::new(),
            snapshots_restored: Vec::new(),
        })?;
        l.attempts += 1;
        l.open = Some(Open {
            core_id,
            prompt_len,
            known: prompt_len,
            opened_at: Instant::now(),
        });
        Ok(())
    }

    fn page_ref(&self, engine: &mut Engine, page: PageId) -> Result<PageRef, OmError> {
        let bytes = engine.read_page(page)?;
        Ok(PageRef {
            id: page.packed(),
            digest: self.identity.tag_page(&bytes).digest(),
        })
    }

    /// Reads the context pages of every sequence of `plan` before the step.
    pub fn before(&self, engine: &mut Engine, plan: &StepPlan) -> Result<PreRead, OmError> {
        let pt = u64::from(self.page_tokens);
        let mut pages = Vec::with_capacity(plan.seqs().len());
        for (i, s) in plan.seqs().iter().enumerate() {
            if self.open_of(s.seq_id).is_none() {
                pages.push(None);
                continue;
            }
            let context = u64::from(s.context_len).div_ceil(pt) as usize;
            let table = plan.pages_of(i).ok_or_else(|| {
                refuse(
                    "drive.record",
                    "the plan's block table does not cover a sequence",
                    format!("plan_id={}, seq_id={}", plan.plan_id(), s.seq_id),
                )
            })?;
            let mut read = Vec::with_capacity(context);
            for p in table.iter().take(context) {
                read.push(self.page_ref(
                    engine,
                    PageId {
                        index: p.index,
                        generation: p.generation,
                    },
                )?);
            }
            pages.push(Some(read));
        }
        Ok(PreRead { pages })
    }

    fn open_of(&self, id: u64) -> Option<&Open> {
        self.live.get(&id).and_then(|l| l.open.as_ref())
    }

    /// Records the step receipts of a report, one per sequence the engine
    /// answered OK, in plan order. Returns the tokens the step produced as
    /// `(request, token)`.
    pub fn record(
        &mut self,
        engine: &mut Engine,
        plan: &StepPlan,
        report: &StepReport,
        pre: PreRead,
    ) -> Result<Vec<(u64, u32)>, OmError> {
        let pt = u64::from(self.page_tokens);
        let mut produced = Vec::new();
        for (i, (s, got)) in plan.seqs().iter().zip(&report.seqs).enumerate() {
            if got.status != RT_OK {
                continue;
            }
            let id = s.seq_id;
            let (core_id, prompt_len, known) = {
                let o = self.open_of(id).ok_or_else(|| {
                    refuse(
                        "drive.record",
                        "a step for a request with no open attempt",
                        format!("plan_id={}, request={id}", plan.plan_id()),
                    )
                })?;
                (o.core_id, o.prompt_len, o.known)
            };
            let rows = s.query_len;
            let tokens = plan.query_tokens(i).ok_or_else(|| {
                refuse(
                    "drive.record",
                    "the plan's tokens do not cover a sequence",
                    format!("plan_id={}, request={id}", plan.plan_id()),
                )
            })?;
            let read = pre.pages.get(i).cloned().flatten().ok_or_else(|| {
                refuse(
                    "drive.record",
                    "no context read for a sequence that has an open attempt",
                    format!("plan_id={}, request={id}", plan.plan_id()),
                )
            })?;
            let token = match got.tokens.as_slice() {
                [t] => *t,
                other => {
                    return Err(refuse(
                        "drive.record",
                        "the engine returned other than one token for a sequence",
                        format!(
                            "plan_id={}, request={id}, tokens={}",
                            plan.plan_id(),
                            other.len()
                        ),
                    ))
                }
            };
            let table = plan.pages_of(i).ok_or_else(|| {
                refuse(
                    "drive.record",
                    "the plan's block table does not cover a sequence",
                    format!("plan_id={}, request={id}", plan.plan_id()),
                )
            })?;
            let end = u64::from(s.context_len) + u64::from(rows);
            let need = end.div_ceil(pt) as usize;
            let from = (u64::from(s.context_len) / pt) as usize;
            let mut appended = Vec::new();
            for p in table.get(from..need).ok_or_else(|| {
                refuse(
                    "drive.record",
                    "the block table is shorter than the step's positions",
                    format!(
                        "plan_id={}, request={id}, pages={}, need={need}",
                        plan.plan_id(),
                        table.len()
                    ),
                )
            })? {
                appended.push(self.page_ref(
                    engine,
                    PageId {
                        index: p.index,
                        generation: p.generation,
                    },
                )?);
            }
            let state_after = if s.snapshot_out.generation != 0 {
                let snap = SnapshotId {
                    index: s.snapshot_out.index,
                    generation: s.snapshot_out.generation,
                };
                if got.snapshot_out != Some(snap) {
                    return Err(refuse(
                        "drive.record",
                        "the engine returned another snapshot than the plan's",
                        format!("plan_id={}, request={id}", plan.plan_id()),
                    ));
                }
                let bytes = engine.read_snapshot(snap)?;
                Reported::Value(Some(self.identity.tag_state(&bytes).digest()))
            } else {
                Reported::Value(None)
            };
            let produces = end == u64::from(known);
            let mut outputs = vec![RowOutput::Unused; rows as usize];
            if produces {
                if let Some(last) = outputs.last_mut() {
                    *last = RowOutput::Token(token);
                }
            }
            let draft = StepDraft {
                phase: if s.context_len >= prompt_len {
                    Phase::Decode
                } else {
                    Phase::PrefillChunk
                },
                position_start: s.context_len,
                input_tokens: tokens.to_vec(),
                outputs,
                plan_id: plan.plan_id(),
                engine_receipt: Digest32(report.receipt_sha256),
                band: Reported::NotReported(NotReportedReason::NoKernelRegistry),
                launches: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                weight_bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                pages_read: read,
                pages_appended: appended,
                state_after,
                logits: Reported::NotReported(NotReportedReason::LogitsNotRequested),
                store_calls: Reported::NotReported(NotReportedReason::NoStoreCounter),
                compiles: Reported::NotReported(NotReportedReason::NoBuildCounters),
                graph_builds: Reported::NotReported(NotReportedReason::NoBuildCounters),
                refusal: None,
            };
            let measured = StepMeasured {
                wall_ns: report
                    .timeline
                    .done_ns
                    .saturating_sub(report.timeline.submit_ns),
                encode_ns: report.encode_ns,
                gpu_ns: Reported::NotReported(NotReportedReason::NoGpuTimer),
                launch_times: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            };
            self.log.record_step(core_id, draft, measured)?;
            if produces {
                let l = self.live.get_mut(&id).ok_or_else(|| {
                    refuse(
                        "drive.record",
                        "a live request vanished",
                        format!("request={id}"),
                    )
                })?;
                l.generated.push(token);
                if let Some(o) = l.open.as_mut() {
                    o.known += 1;
                }
                produced.push((id, token));
            }
        }
        Ok(produced)
    }

    /// Closes the open attempt of `id`, if there is one, with `stop`.
    fn close(&mut self, id: u64, stop: StopReason) -> Result<(), OmError> {
        let Some(l) = self.live.get_mut(&id) else {
            return Ok(());
        };
        let Some(o) = l.open.take() else {
            return Ok(());
        };
        let close = RequestClose {
            stop,
            pages_published: Vec::new(),
            snapshots_published: Vec::new(),
            kv_bytes_read: Reported::NotReported(NotReportedReason::NoKvByteCounter),
        };
        let measured = RequestMeasured {
            total_wall_ns: u64::try_from(o.opened_at.elapsed().as_nanos()).unwrap_or(u64::MAX),
        };
        self.log.finish(o.core_id, close, measured)?;
        Ok(())
    }

    /// The scheduler took the sequence's pages back and put it in the queue.
    pub fn preempted(&mut self, id: u64) -> Result<(), OmError> {
        self.close(id, StopReason::Preempted)
    }

    /// The request is over: closes its attempt (if one is open) and forgets
    /// it. The tokens the recorder saw must be the completion's.
    pub fn finished(&mut self, done: &Completion) -> Result<(), OmError> {
        let stop = match done.reason {
            FinishReason::Length => StopReason::Budget,
            FinishReason::Stop => StopReason::EndToken,
            FinishReason::Deadline => StopReason::Time,
            FinishReason::Cancelled => StopReason::Cancelled,
            FinishReason::Engine(_) | FinishReason::StepFailed(_) | FinishReason::PoolExhausted => {
                StopReason::Refusal
            }
        };
        self.close(done.id, stop)?;
        if let Some(l) = self.live.remove(&done.id) {
            if l.generated != done.tokens {
                return Err(refuse(
                    "drive.record",
                    "the tokens the recorder saw are not the completion's",
                    format!(
                        "request={}, recorded={}, completed={}",
                        done.id,
                        l.generated.len(),
                        done.tokens.len()
                    ),
                ));
            }
        }
        Ok(())
    }
}
