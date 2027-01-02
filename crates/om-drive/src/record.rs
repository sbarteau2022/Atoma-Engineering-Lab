//! The persistent core's log, written from the scheduler's steps.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! `Recorder` turns what the scheduler planned and what the engine
//! returned into `om_core` receipts, for plans that a scheduler built (it
//! replaced the adapter `om_core::reference::ReferenceCore`, removed by
//! DEL-3): the same reads of the context pages before the step
//! and of the written pages and the state after it, the same tags under the
//! identity, the same fields reported or not reported for the same reasons.
//! It is shared by the live driver and by [`crate::run::verify_run`], so a
//! replay writes the log by the code that wrote it.
//!
//! The log itself is kept by `writer::LogWriter` on its own thread: what is
//! read from the engine is read here, in step, and the state's digest and the
//! chained receipts are made there, in the same order.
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
//! | `outputs` | the token the engine returned, in the last row, when that row is the last known token of the attempt (`context_len + rows == tokens known`), a verify step also giving one per accepted draft in the rows after it; other rows `Unused` |
//! | `engine_receipt` | `receipt_sha256` of the report |
//! | `pages_read` | the plan's context pages, as they are before the step (a prefix hit is among them, and so is a page restored from disk); a page's digest is reused while its id and the engine's write stamp of its slot are unchanged, else the page is read. At pipeline depth 2 the digest is the one taken from the step capture that last wrote the page |
//! | `pages_appended` | the pages the step's rows landed in, read after it (their stamps moved, so they are read; at pipeline depth 2 from the step's capture). A step that kept one row, neither the first nor the last of its page, states the digest of that row over the digest `pages_read` has for the page (`Identity::tag_page_row`); every other step, and a log that began under an older scheme, the whole page's |
//! | `state_after` | what the step added to the state (`Added`, packet STATE-ADD), where the engine says it: after a step of one query token and no drafts; else the whole of the plan's `snapshot_out` as the step left it (`Whole`). Either is leased from the engine, else a copy (at pipeline depth 2 from the step's capture), and digested on the writer's threads; `Value(None)` without a snapshot. A log that began under an older state scheme records `Whole` always |
//! | `page_at_end` | the attempt's last page, whole, when its last recorded step is proven by the row it added; read as the attempt closes (`Recorder::ending`) |
//! | `state_at_end` | the whole state after the attempt's last recorded step, kept here until the attempt closes; the log fills it itself when that step is `Whole` |
//! | `logits` | `NotReported(LogitsNotRequested)`: the scheduler's plans never ask for logits |
//! | `band` | for a run that binds kernels (`StepKernels`), the band of the executor pass the sequence ran in (`PassRule`); else `NotReported(NoKernelRegistry)` |
//! | `kernels` | the bound variants of that band, filled by the log (K-R3); a run that binds none writes version 1 steps, as before |
//! | `launches`, `weight_bytes_read` | `NotReported(NoPerKernelCounters)` (no executor counts them) |
//! | `store_calls`, `compiles`, `graph_builds` | `NotReported(NoStoreCounter)`, `NotReported(NoBuildCounters)` |
//! | measured `wall_ns`, `encode_ns` | the engine's timeline (`done_ns - submit_ns`) and the report's `encode_ns` |
//! | measured `gpu_ns`, `launch_times` | `NotReported(NoGpuTimer)`, `NotReported(NoPerKernelCounters)` |
//! | `time_budget_ms` | `(deadline - now) * ms_per_tick` at admission; `u32::MAX` for a request with no deadline (the field has no "none") |
//! | `pages_restored`, `snapshots_restored` | always empty, and empty does not mean nothing was restored. A restore from disk (`RestorePage`, `RestoreSnapshot` in the pipeline's `do_io`) is a scheduler input that names no request and comes after the admission whose open is already written; `RestoreStore` checks the restored bytes against the SHA-256 it wrote, and the core log does not hold them |
//! | `SamplingRule` | the request's own (a seeded request's base seed; the plans carry seeds derived per step); a forced request records greedy |
//!
//! A step the engine refused (the whole step or this sequence) writes no step
//! receipt: the core log has no shape for a refused step that the scheduler
//! planned (`StepRefusal` is for a step the core itself declines). The request
//! closes with `StopReason::Refusal`, and the failure is in the scheduler's
//! logs (`StepFailed`) and the regulator's (a `Skip` with `EngineError`).

use crate::config::{EngineSpec, Executor};
use crate::policy::refuse;
use crate::writer::{LogWriter, Prove, State};
use om_core::ir::{
    NotReportedReason, PageRef, Reported, RequestMeasured, RowOutput, SamplingRule, StepMeasured,
    StopReason,
};
use om_core::{CoreLog, Identity, KernelBinding, RequestClose, StateScheme, StepDraft};
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::Band;
use om_engine_sys::engine::{
    AttnRead, Engine, PageId, SnapshotId, StepReport, TestArm, PAGED_DECODE_BUILT,
};
use om_ir::digest::Digest32;
use om_ir::HoleId;
use om_ir::OmError;
use om_regulator::ir::regulator::Mode;
use om_sched::abi::{SeqPlan, StepPlan, RT_OK};
use om_sched::types::{FinishReason, Request, RequestSampling};
use om_sched::Completion;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// The core-log request id of attempt `attempt` of `request`.
pub fn core_request_id(attempt: u32, request: u64) -> u64 {
    (u64::from(attempt) << 48) | request
}

/// The largest request id the driver accepts.
pub const MAX_REQUEST_ID: u64 = (1 << 48) - 1;

/// How the executor groups a plan's sequences into passes: what a step's
/// band is the band of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassRule {
    /// Every sequence is its own pass. The reference executor computes each
    /// row on its own (`rt_reference_executor.cpp`: per-row loops over the
    /// sub-plan), so a sequence's rows are its pass.
    Alone,
    /// The MLX executor under the served settings
    /// (`rt_mlx_model_executor.cpp`, `execute`): a sequence of one query
    /// token with a context, no drafts and no embeddings (`is_row`) is a row;
    /// the rows, in plan order, go through the model together `max` at a
    /// time (`kQmvRowsMax`); a group of two or more is one decode pass of
    /// that many rows, and a group of one, like every other sequence, runs
    /// alone.
    Rows { max: u32 },
}

/// `kQmvRowsMax`, read from the executor's header, the file it compiles.
fn qmv_rows_max() -> Result<u32, OmError> {
    const HEADER: &str = include_str!("../../../native/rt/rt_qmv_rows.h");
    const KEY: &str = "constexpr int kQmvRowsMax = ";
    HEADER
        .lines()
        .find_map(|l| l.trim().strip_prefix(KEY))
        .and_then(|rest| rest.strip_suffix(';'))
        .and_then(|n| n.trim().parse::<u32>().ok())
        .filter(|n| *n >= 2)
        .ok_or_else(|| {
            refuse(
                "drive.kernels",
                "the row kernel's header states no row cap of two or more",
                "file=native/rt/rt_qmv_rows.h, key=kQmvRowsMax",
            )
        })
}

/// The kernels a run binds and how its steps fall into passes.
#[derive(Clone)]
pub(crate) struct StepKernels {
    pub binding: KernelBinding,
    pub rule: PassRule,
}

impl StepKernels {
    /// The kernels `spec` binds, if any. The pass rule is the executor's: the
    /// reference executor's, or the MLX executor's under the served settings
    /// ([`rows_read`], no test arm). Kernels bound under any other MLX
    /// setting are refused by name: what that executor groups is not stated
    /// here. A drafted step runs alone on either executor: the MLX one takes
    /// drafts only for the one sequence of a plan (`validate_mlx_step`), and
    /// [`PassRule::joint`] keeps it out of every row group.
    pub fn of(spec: &EngineSpec) -> Result<Option<StepKernels>, OmError> {
        let Some(binding) = &spec.kernels else {
            return Ok(None);
        };
        let rule = match &spec.executor {
            Executor::Reference => PassRule::Alone,
            Executor::Mlx(src)
                if src.settings.attn_read == rows_read()
                    && src.settings.test_arm == TestArm::Off =>
            {
                PassRule::Rows {
                    max: qmv_rows_max()?,
                }
            }
            Executor::Mlx(src) => {
                return Err(refuse(
                    "drive.kernels",
                    "kernels are bound for the MLX executor only under the served settings",
                    format!(
                        "attn_read={:?}, test_arm={:?}",
                        src.settings.attn_read, src.settings.test_arm
                    ),
                ))
            }
        };
        Ok(Some(StepKernels {
            binding: binding.clone(),
            rule,
        }))
    }
}

/// The attention read under which the MLX executor runs several sequences in
/// one pass: the paged kernel where the build has it, else (off Metal, packet
/// RES) the gather read. `rows_` in `rt_mlx_model_executor.cpp`.
fn rows_read() -> AttnRead {
    if PAGED_DECODE_BUILT {
        AttnRead::PagedDecode
    } else {
        AttnRead::GatherSdpa
    }
}

impl PassRule {
    /// For each sequence of `plan`, the band of the joint pass it ran in, or
    /// `None` when it ran alone. A joint pass's band is a decode band of the
    /// group's rows at the longest context any of them reaches: the executor
    /// runs the group with the decode row kernels (`linear_rows`, the paged
    /// read), a one-token prefill chunk with a context in it included, and
    /// the binding names what runs. Only the sequences the engine answered OK
    /// are grouped: a sequence the executor refused inside a group is not
    /// told apart from one it refused before grouping, so after such a
    /// refusal a group's band may differ from the executor's (the step is
    /// then still recorded, under the band stated here).
    fn joint(self, plan: &StepPlan, report: &StepReport) -> Result<Vec<Option<Band>>, OmError> {
        let mut out = vec![None; plan.seqs().len()];
        let PassRule::Rows { max } = self else {
            return Ok(out);
        };
        let rows: Vec<usize> = plan
            .seqs()
            .iter()
            .zip(&report.seqs)
            .enumerate()
            .filter(|(_, (s, got))| {
                got.status == RT_OK
                    && s.query_len == 1
                    && s.context_len > 0
                    && s.draft_count == 0
                    && s.embed_count == 0
            })
            .map(|(i, _)| i)
            .collect();
        for group in rows.chunks(max as usize).filter(|g| g.len() >= 2) {
            let context = group
                .iter()
                .map(|&i| plan.seqs()[i].context_len.saturating_add(1))
                .max()
                .unwrap_or(0);
            let band = Band::of(Phase::Decode, group.len() as u32, context)?;
            for &i in group {
                out[i] = Some(band);
            }
        }
        Ok(out)
    }
}

/// The band of the pass a sequence ran in alone (K-R3): its rows, at the
/// longest context it reached in the pass. A step without drafts is a pass
/// of the `rows` it kept, in its `phase`. A verify step (drafts, packet
/// B1-LANE) ran the query and every draft as one pass of `query_len + D`
/// rows before the rejected rows were rolled back, so its band is that
/// verify pass's, at the context after all `query_len + D` rows, whatever
/// was accepted (`rows`, the rows kept, plays no part in it). The forward
/// record of a verify step names the same band (`pipeline.rs`,
/// `enumerate`; review B1-LANE F5). `request` names the sequence in a
/// refusal.
pub(crate) fn alone_band(
    plan_id: u64,
    request: u64,
    phase: Phase,
    rows: u32,
    s: &SeqPlan,
) -> Result<Band, OmError> {
    let (pass_phase, pass_rows) = if s.draft_count == 0 {
        (phase, rows)
    } else {
        (Phase::Verify, s.query_len + s.draft_count)
    };
    let reached = u64::from(s.context_len) + u64::from(pass_rows);
    let after = u32::try_from(reached).map_err(|_| {
        refuse(
            "drive.record",
            "a step's context does not fit a band",
            format!("plan_id={plan_id}, request={request}, context={reached}"),
        )
    })?;
    Band::of(pass_phase, pass_rows, after)
}

struct Open {
    core_id: u64,
    /// The prompt length of this attempt.
    prompt_len: u32,
    /// Tokens of this attempt known so far: its prompt and what it generated.
    known: u32,
    opened_at: Instant,
    /// The whole state after the last step recorded, when that step's receipt
    /// proves only what it added: the attempt's receipt proves the rest.
    state: Option<State>,
    /// The last page the last recorded step wrote, when that step's receipt
    /// proves only the row it added: the attempt's receipt proves the page.
    page: Option<LastPage>,
}

/// A page a step added one row to.
struct LastPage {
    page: PageId,
    /// The page as the step left it, taken from its capture; `None` where the
    /// engine still has it (pipeline depth 1).
    copy: Option<Vec<u8>>,
    /// The digest of all of it, once taken at the attempt's end.
    whole: Option<Digest32>,
}

/// A page digest already taken.
struct Known {
    /// The packed page id, generation included.
    id: u64,
    /// The engine's write stamp when the bytes were read.
    stamp: u64,
    digest: Digest32,
    /// What the whole page digests to: `digest` itself unless that is one of a
    /// row added; then taken only for [`Recorder::set_verify_reuse`].
    whole: Option<Digest32>,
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
    pub(crate) handoff_ns: u64,
    pub(crate) observe_decode: bool,
    pub(crate) decode_shape: Option<crate::hypercore::Shape>,
    log: LogWriter,
    /// How steps fall into passes, for a run that binds kernels.
    rule: Option<PassRule>,
    identity: Identity,
    page_tokens: u32,
    ms_per_tick: u32,
    live: BTreeMap<u64, Live>,
    /// Page digests already taken, by slot. Reused while the id and stamp are the same, so a step reads
    /// and digests only the pages written since (the last page of each
    /// sequence), not its whole context.
    digests: BTreeMap<u32, Known>,
    /// Pages digested (whole or by the row added), and digests reused; for
    /// tests and telemetry.
    pages_hashed: u64,
    pages_reused: u64,
    /// Check every reused digest against the page (see `set_verify_reuse`).
    verify_reuse: bool,
    /// Packet ASYNC-1. At pipeline depth 2: each page's digest as the last
    /// step that wrote it left it, by packed id, from the engine's step
    /// captures. The context of a step is read here, never live.
    captured: BTreeMap<u64, Digest32>,
}

/// The rule the engine sampled with. Packet SYS-1: a forced request's engine
/// samples greedily, and that is what its steps record; the forced tokens are
/// in the scheduler's input log (the submit), where a replay reads them.
fn sampling_rule(s: &RequestSampling) -> Result<SamplingRule, OmError> {
    match *s {
        RequestSampling::Greedy | RequestSampling::Forced(_) => Ok(SamplingRule::GREEDY),
        RequestSampling::Seeded {
            seed,
            temperature,
            top_p,
            top_k,
        } => SamplingRule::seeded(seed, temperature, top_p, top_k),
    }
}

impl Recorder {
    pub(crate) fn identity_digest(&self) -> Digest32 {
        self.identity.digest()
    }

    pub fn new(
        identity: Identity,
        page_tokens: u32,
        ms_per_tick: u32,
        kernels: Option<StepKernels>,
    ) -> Result<Recorder, OmError> {
        let (binding, rule) = match kernels {
            Some(k) => (Some(k.binding), Some(k.rule)),
            None => (None, None),
        };
        Ok(Recorder {
            handoff_ns: 0,
            observe_decode: false,
            decode_shape: None,
            log: LogWriter::open(identity.clone(), binding, StateScheme::default())?,
            rule,
            identity,
            page_tokens,
            ms_per_tick,
            live: BTreeMap::new(),
            digests: BTreeMap::new(),
            pages_hashed: 0,
            pages_reused: 0,
            verify_reuse: false,
            captured: BTreeMap::new(),
        })
    }

    /// Digests states by `states` from the first step on, as the log a replay
    /// is compared with did. Refused once a request has begun.
    pub fn record_states_as(&mut self, states: StateScheme) -> Result<(), OmError> {
        let log = self.log.copy()?;
        if log.entry_count() > 0 || !self.live.is_empty() {
            return Err(refuse(
                "drive.record",
                "the state digest is chosen after the log began",
                format!("entries={}, live={}", log.entry_count(), self.live.len()),
            ));
        }
        if log.states() != states {
            self.log = LogWriter::open(self.identity.clone(), log.kernels().cloned(), states)?;
        }
        Ok(())
    }

    /// A copy of the log so far. Waits for the writer. Refused once a
    /// checkpoint took entries from it (packet MEM-5).
    pub fn log(&self) -> Result<CoreLog, OmError> {
        let log = self.log.copy()?;
        log.whole()?;
        Ok(log)
    }

    /// Packet WAL-1. Queues a checkpoint behind the steps sent so far.
    pub(crate) fn checkpoint(
        &self,
        parts: crate::journal::CheckpointParts,
        journal: std::sync::Arc<std::sync::Mutex<crate::journal::Journal>>,
    ) -> Result<(), OmError> {
        self.log.checkpoint(parts, journal)
    }

    /// Waits for the writer to finish what was sent so far.
    pub fn sync(&self) -> Result<(), OmError> {
        self.log.sync()
    }

    pub fn into_log(self) -> Result<CoreLog, OmError> {
        if let Some(id) = self.live.keys().next() {
            return Err(refuse(
                "drive.record",
                "a request is still live",
                format!("request_id={id}, live={}", self.live.len()),
            ));
        }
        self.log.into_log()
    }

    /// Remembers a request the core accepted.
    pub fn submitted(&mut self, req: &Request) {
        self.live.insert(
            req.id,
            Live {
                prompt: req.prompt.clone(),
                generated: Vec::new(),
                sampling: req.sampling.clone(),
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
            // Not filled: restores are not recorded (module doc, the table).
            pages_restored: Vec::new(),
            snapshots_restored: Vec::new(),
        })?;
        l.attempts += 1;
        l.open = Some(Open {
            core_id,
            prompt_len,
            known: prompt_len,
            opened_at: Instant::now(),
            state: None,
            page: None,
        });
        Ok(())
    }

    fn stamp(engine: &Engine, page: PageId) -> Result<u64, OmError> {
        engine.page_write_stamp(page).ok_or_else(|| {
            refuse(
                "drive.record",
                "a page outside the engine's pool",
                format!("index={}, generation={}", page.index, page.generation),
            )
        })
    }

    /// The digest of `page` as it is now. Taken from the cache when the
    /// engine's write stamp of the slot has not changed since the digest was
    /// taken; read and digested otherwise.
    fn page_ref(&mut self, engine: &mut Engine, page: PageId) -> Result<PageRef, OmError> {
        let id = page.packed();
        let stamp = Self::stamp(engine, page)?;
        if let Some(known) = self.digests.get(&page.index) {
            if known.id == id && known.stamp == stamp {
                let digest = known.digest;
                if let Some(whole) = known.whole.filter(|_| self.verify_reuse) {
                    let bytes = engine.read_page(page)?;
                    if self.identity.tag_page(&bytes) != whole {
                        return Err(refuse(
                            "drive.record",
                            "a reused page digest no longer matches the page's bytes",
                            format!(
                                "index={}, generation={}, stamp={stamp}",
                                page.index, page.generation
                            ),
                        ));
                    }
                }
                self.pages_reused += 1;
                return Ok(PageRef { id, digest });
            }
        }
        let bytes = engine.read_page(page)?;
        let digest = self.identity.tag_page(&bytes);
        self.pages_hashed += 1;
        let whole = Some(digest);
        self.digests.insert(
            page.index,
            Known {
                id,
                stamp,
                digest,
                whole,
            },
        );
        Ok(PageRef { id, digest })
    }

    /// The digest of `page`, whose digest was `before`, now that a step added
    /// row `row` to it: from that row alone, out of `copy` when the step was
    /// captured (packet STATE-ADD).
    fn page_row_ref(
        &mut self,
        engine: &mut Engine,
        page: PageId,
        copy: Option<&[u8]>,
        before: Digest32,
        row: u32,
    ) -> Result<PageRef, OmError> {
        let id = page.packed();
        let bytes = engine.page_row(page, copy, row)?;
        let digest = self.identity.tag_page_row(before, row, &bytes);
        if copy.is_none() {
            let stamp = Self::stamp(engine, page)?;
            let whole = match self.verify_reuse {
                true => Some(self.identity.tag_page(&engine.read_page(page)?)),
                false => None,
            };
            self.digests.insert(
                page.index,
                Known {
                    id,
                    stamp,
                    digest,
                    whole,
                },
            );
            self.pages_hashed += 1;
        }
        Ok(PageRef { id, digest })
    }

    /// A step of `id` failed. What it left in the last page is not known, so
    /// the attempt's receipt will not state that page: in the run and in its
    /// replay, which does not run the step again.
    pub fn failed(&mut self, id: u64) {
        if let Some(o) = self.live.get_mut(&id).and_then(|l| l.open.as_mut()) {
            o.page = None;
        }
    }

    /// The attempt of `id` is about to close. Digests the whole of its last
    /// page where the last step's receipt proves only the row it added, before
    /// the engine is told anything else. A page something else wrote since is
    /// not what the receipt's steps left and is not stated.
    pub fn ending(&mut self, engine: &mut Engine, id: u64) -> Result<(), OmError> {
        let Some(last) = self
            .live
            .get_mut(&id)
            .and_then(|l| l.open.as_mut())
            .and_then(|o| o.page.as_mut())
        else {
            return Ok(());
        };
        let bytes = match last.copy.take() {
            Some(copy) => copy,
            None => {
                let stamp = Self::stamp(engine, last.page)?;
                let known = self.digests.get(&last.page.index);
                if !known.is_some_and(|k| k.id == last.page.packed() && k.stamp == stamp) {
                    return Ok(());
                }
                engine.read_page(last.page)?
            }
        };
        last.whole = Some(self.identity.tag_page(&bytes));
        Ok(())
    }

    /// Pages read and digested so far, and page digests reused from the cache.
    pub fn page_digest_counts(&self) -> (u64, u64) {
        (self.pages_hashed, self.pages_reused)
    }

    /// With `on`, every reused digest taken from then on is checked: the page is
    /// read and digested whole anyway, and a digest that no longer matches the bytes is a
    /// refusal that names the page. Costs what the cache saves; for tests and
    /// for an operator who wants the cache audited on a live engine.
    pub fn set_verify_reuse(&mut self, on: bool) {
        self.verify_reuse = on;
    }

    /// Digests the context pages of every sequence of `plan` before the
    /// step. A page whose engine write stamp is the one its cached digest
    /// was taken at keeps that digest and is not read (with
    /// [`Recorder::set_verify_reuse`] on, it is read and the digest
    /// checked); every other page is read and digested, and its digest
    /// cached.
    pub fn before(&mut self, engine: &mut Engine, plan: &StepPlan) -> Result<PreRead, OmError> {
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

    /// Packet ASYNC-1. As [`Recorder::before`] at pipeline depth 2: the
    /// context pages' digests as the steps that wrote them left them, from
    /// their captures, applied in plan order. A context page no step of the
    /// run wrote is refused by name.
    pub fn before_captured(&mut self, plan: &StepPlan) -> Result<PreRead, OmError> {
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
                let id = PageId {
                    index: p.index,
                    generation: p.generation,
                }
                .packed();
                let digest = *self.captured.get(&id).ok_or_else(|| {
                    refuse(
                        "drive.record",
                        "a context page no captured step of this run wrote",
                        format!(
                            "plan_id={}, seq_id={}, index={}, generation={}",
                            plan.plan_id(),
                            s.seq_id,
                            p.index,
                            p.generation
                        ),
                    )
                })?;
                self.pages_reused += 1;
                read.push(PageRef { id, digest });
            }
            pages.push(Some(read));
        }
        Ok(PreRead { pages })
    }

    /// A buffer for a copy of the state after a step of `id`: the one that
    /// holds the state this step replaces, else one the writer gave back.
    fn state_buffer(&mut self, id: u64) -> Vec<u8> {
        let open = self.live.get_mut(&id).and_then(|l| l.open.as_mut());
        match open.and_then(|o| o.state.take()) {
            Some(State::Copied(bytes)) => bytes,
            Some(State::Leased(_)) | None => self.log.buffer(),
        }
    }

    fn open_of(&self, id: u64) -> Option<&Open> {
        self.live.get(&id).and_then(|l| l.open.as_ref())
    }

    /// Whether the step starting at `context_len` with `query_len` rows for
    /// `seq_id` is a decode step (`Phase::Decode`, i.e. at or past the open
    /// attempt's prompt length and a single query row) rather than a prefill
    /// step.
    pub(crate) fn is_decode_step(
        &self,
        seq_id: u64,
        context_len: u32,
        query_len: u32,
    ) -> Result<bool, OmError> {
        let o = self.open_of(seq_id).ok_or_else(|| {
            refuse(
                "drive.forward",
                "a step for a request with no open attempt",
                format!("request={seq_id}"),
            )
        })?;
        if context_len < o.prompt_len {
            return Ok(false);
        }
        if query_len != 1 {
            return Err(refuse(
                "drive.forward",
                "a decode step has other than one query token",
                format!("request={seq_id}, query_len={query_len}"),
            ));
        }
        Ok(true)
    }

    /// Records the step receipts of a report, one per sequence the engine
    /// answered OK, in plan order. Returns the tokens the step produced as
    /// `(request, token)`.
    ///
    /// A verify step (packet B1-LANE: one query token and drafts) records the
    /// rows the engine kept: the query token, then the drafts it accepted, as
    /// input tokens; each row's sampled token as an output; the pages those
    /// rows were written to. The rejected drafts' rows were rolled back by
    /// the engine and are not in the receipt. A step without drafts records
    /// exactly what it recorded before.
    pub fn record(
        &mut self,
        engine: &mut Engine,
        plan: &StepPlan,
        report: &StepReport,
        pre: PreRead,
        dropped: &BTreeSet<u64>,
    ) -> Result<Vec<(u64, u32)>, OmError> {
        let pt = u64::from(self.page_tokens);
        self.handoff_ns = 0;
        // Use the same phase as each receipt. A mixed, dropped or failed
        // pass cannot be charged to a single homogeneous decode route.
        self.decode_shape = None;
        let width = plan.seqs().len();
        let mut homogeneous = self.observe_decode
            && (1..=8).contains(&width)
            && dropped.is_empty()
            && report.seqs.len() == width;
        let mut context = 0;
        let mut produced = Vec::new();
        // Packet ASYNC-1: with a capture, every page the step wrote is
        // digested from the copy the engine took as the step finished, by its
        // new row alone where the step kept one row in the middle of it.
        let captured = report.capture.as_ref().map_or(&[][..], |c| &c.pages);
        self.pages_hashed += captured.len() as u64;
        let by_row = self.log.states() == StateScheme::Added && engine.page_row_bytes() > 0;
        let mut fresh: BTreeMap<u64, Digest32> = BTreeMap::new();
        let joint = match self.rule {
            Some(rule) => rule.joint(plan, report)?,
            None => Vec::new(),
        };
        for (i, (s, got)) in plan.seqs().iter().zip(&report.seqs).enumerate() {
            if got.status != RT_OK {
                homogeneous = false;
                self.failed(s.seq_id);
                continue;
            }
            if dropped.contains(&s.seq_id) {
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
            let query = plan.query_tokens(i).ok_or_else(|| {
                refuse(
                    "drive.record",
                    "the plan's tokens do not cover a sequence",
                    format!("plan_id={}, request={id}", plan.plan_id()),
                )
            })?;
            let drafts = plan.drafts_of(i).ok_or_else(|| {
                refuse(
                    "drive.record",
                    "the plan's draft tokens do not cover a sequence",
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
            let accepted = got.accepted_drafts as usize;
            if got.tokens.len() != accepted + 1 {
                return Err(refuse(
                    "drive.record",
                    "the engine returned other than one token for a sequence",
                    format!(
                        "plan_id={}, request={id}, tokens={}, accepted_drafts={accepted}",
                        plan.plan_id(),
                        got.tokens.len()
                    ),
                ));
            }
            if drafts.get(..accepted) != Some(&got.tokens[..accepted]) {
                return Err(refuse(
                    "drive.record",
                    "the engine's accepted drafts are not the plan's drafts",
                    format!(
                        "plan_id={}, request={id}, accepted_drafts={accepted}, drafts={}",
                        plan.plan_id(),
                        drafts.len()
                    ),
                ));
            }
            let rows = s.query_len + accepted as u32;
            let mut tokens = query.to_vec();
            tokens.extend_from_slice(&got.tokens[..accepted]);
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
            let row = s.context_len % self.page_tokens;
            let one = by_row && rows == 1 && row > 0 && row + 1 < self.page_tokens;
            let mut last = None;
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
                let page = PageId {
                    index: p.index,
                    generation: p.generation,
                };
                let copy = match &report.capture {
                    None => None,
                    Some(c) => Some(c.page(page).ok_or_else(|| {
                        refuse(
                            "drive.record",
                            "the step's capture holds no copy of a page it wrote",
                            format!(
                                "plan_id={}, request={id}, index={}, generation={}",
                                plan.plan_id(),
                                page.index,
                                page.generation
                            ),
                        )
                    })?),
                };
                // The page before the step is the last of its context.
                let before = read.last().filter(|b| one && b.id == page.packed());
                let new = match (before.map(|b| b.digest), copy) {
                    (Some(before), copy) => {
                        last = Some(LastPage {
                            page,
                            copy: copy.map(<[u8]>::to_vec),
                            whole: None,
                        });
                        self.page_row_ref(engine, page, copy, before, row)?
                    }
                    (None, None) => self.page_ref(engine, page)?,
                    (None, Some(bytes)) => PageRef {
                        id: page.packed(),
                        digest: self.identity.tag_page(bytes),
                    },
                };
                if copy.is_some() {
                    fresh.insert(new.id, new.digest);
                }
                appended.push(new);
            }
            if let Some(o) = self.live.get_mut(&id).and_then(|l| l.open.as_mut()) {
                o.page = last;
            }
            let state = if s.snapshot_out.generation != 0 {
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
                // Digested by the writer, from the step's own arrays where the
                // engine still has them (packet RES). Else copied now, because
                // the next step may reuse the snapshot. With a capture, the
                // copy the engine took as the step finished.
                let lease = match &report.capture {
                    None => engine.lease_snapshot(snap)?,
                    Some(_) => None,
                };
                let state = match (lease, &report.capture) {
                    (Some(lease), _) => State::Leased(lease),
                    (None, None) => {
                        let mut bytes = self.state_buffer(id);
                        engine.read_snapshot_into(snap, &mut bytes)?;
                        State::Copied(bytes)
                    }
                    (None, Some(c)) => {
                        let mut bytes = self.state_buffer(id);
                        let copy = c.snapshot(snap).ok_or_else(|| {
                            refuse(
                                "drive.record",
                                "the step's capture holds no copy of its snapshot_out",
                                format!("plan_id={}, request={id}", plan.plan_id()),
                            )
                        })?;
                        bytes.clear();
                        bytes.extend_from_slice(copy);
                        State::Copied(bytes)
                    }
                };
                let added = match (self.log.states(), &report.capture) {
                    (StateScheme::Whole | StateScheme::Leaves, _) => None,
                    (StateScheme::Added, None) => engine.lease_update(snap)?.map(State::Leased),
                    (StateScheme::Added, Some(c)) => {
                        c.update(snap).map(|b| State::Copied(b.to_vec()))
                    }
                };
                let (prove, keep) = match added {
                    Some(added) => (Prove::Added(added), Some(state)),
                    None => (Prove::Whole(state), None),
                };
                if let Some(o) = self.live.get_mut(&id).and_then(|l| l.open.as_mut()) {
                    o.state = keep;
                }
                Some(prove)
            } else {
                None
            };
            let produces = u64::from(s.context_len) + u64::from(s.query_len) == u64::from(known);
            let mut outputs = vec![RowOutput::Unused; rows as usize];
            if produces {
                // The query's last row, then one row per accepted draft.
                let first = s.query_len as usize - 1;
                for (row, &t) in outputs[first..].iter_mut().zip(&got.tokens) {
                    *row = RowOutput::Token(t);
                }
            }
            let phase = if s.context_len >= prompt_len {
                Phase::Decode
            } else {
                Phase::PrefillChunk
            };
            if homogeneous {
                use om_engine_ir::kernel::ContextOctave;
                let next = s.context_len.saturating_add(1);
                if i == 0 {
                    context = next;
                }
                homogeneous = phase == Phase::Decode
                    && s.query_len == 1
                    && s.draft_count == 0
                    && s.embed_count == 0
                    && s.context_len != 0
                    && s.context_len != u32::MAX
                    && ContextOctave::of(next) == ContextOctave::of(context);
            }
            // The band of the pass the rows ran in (K-R3), for a run that
            // binds kernels: the joint decode pass, else the sequence alone
            // (`alone_band`). The receipt's own phase and rows stay what was
            // kept.
            let band = match (self.rule, joint.get(i).copied().flatten()) {
                (None, _) => Reported::NotReported(NotReportedReason::NoKernelRegistry),
                (Some(_), Some(joint)) => Reported::Value(joint.id()),
                (Some(_), None) => {
                    Reported::Value(alone_band(plan.plan_id(), id, phase, rows, s)?.id())
                }
            };
            let draft = StepDraft {
                phase,
                position_start: s.context_len,
                input_tokens: tokens,
                outputs,
                plan_id: plan.plan_id(),
                engine_receipt: Digest32(report.receipt_sha256),
                band,
                launches: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                weight_bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                pages_read: read,
                pages_appended: appended,
                state_after: Reported::Value(None),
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
            let sent = std::time::Instant::now();
            self.log.step(core_id, draft, state, measured)?;
            self.handoff_ns = self
                .handoff_ns
                .saturating_add(u64::try_from(sent.elapsed().as_nanos()).unwrap_or(u64::MAX));
            if produces {
                let l = self.live.get_mut(&id).ok_or_else(|| {
                    refuse(
                        "drive.record",
                        "a live request vanished",
                        format!("request={id}"),
                    )
                })?;
                // Packet SYS-1: what the request generated is what the core
                // committed: under teacher forcing the forced tokens at these
                // indexes, not the engine's (those are the step's outputs).
                let committed: &[u32] = match l.sampling.forced() {
                    None => &got.tokens,
                    Some(f) => {
                        let at = l.generated.len();
                        f.get(at..at + got.tokens.len()).ok_or_else(|| {
                            refuse(
                                "drive.record",
                                "a forced request generated past its forced reply",
                                format!(
                                    "request={id}, generated={at}, step_tokens={}, forced={}",
                                    got.tokens.len(),
                                    f.len()
                                ),
                            )
                        })?
                    }
                };
                l.generated.extend_from_slice(committed);
                if let Some(o) = l.open.as_mut() {
                    o.known += committed.len() as u32;
                }
                if produced.is_empty() {
                    produced.reserve(width);
                }
                produced.extend(committed.iter().map(|&t| (id, t)));
            }
        }
        for (page, bytes) in captured {
            // Written by a step that is in no receipt.
            fresh
                .entry(page.packed())
                .or_insert_with(|| self.identity.tag_page(bytes));
        }
        self.captured.extend(fresh);
        if homogeneous && produced.len() == width {
            self.decode_shape = Some(crate::hypercore::Shape {
                width: width as u32,
                context,
            });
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
            // The writer's, from the state sent with it.
            state_at_end: None,
            page_at_end: o.page.and_then(|p| p.whole),
        };
        let measured = RequestMeasured {
            total_wall_ns: u64::try_from(o.opened_at.elapsed().as_nanos()).unwrap_or(u64::MAX),
        };
        self.log.finish(o.core_id, close, o.state, measured)?;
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

// --------------------------------------------------------------- forward log
//
// One record per sequence of a concluded step, when the regulator is not
// Off. A prefill step is recorded as `Prefill` and is never enumerated as a
// decode step. A refusal of `describe`, the accelerator probe (including
// `H-ACCEL-01` when no probe exists — "not looked" is not "none"), the
// model facts, or `speculation_options` is recorded as `Refused` with its
// cause (and hole when one applies). An offered set of fewer than two
// options is `NoChoice`; one larger than `MAX_OPTIONS` (e.g. 17: 16 drafts
// and the default) is `TooManyToAsk` with its count and digest; 2..=16
// options is `Ask` with the regulator's proposal and the default taken.
// The plan is not in this log.

/// File magic of the forward log.
pub const FORWARD_MAGIC: &[u8; 16] = b"om-drive-forward";
/// Encoding version of the forward log. Version 1 is refused by name.
pub const FORWARD_VERSION: u16 = 2;

const STEP_MAGIC: &[u8; 21] = b"om-drive-forward-step";
const STEP_VERSION: u16 = 2;
const HEADER_LEN: usize = 16 + 2 + 1;
// magic(21), version(2), seq(8), prev(32), plan(8), seq_id(8), class(1),
// enumerated(1), count(1), digest(32), regulator_answer(2), taken_answer(2),
// hole(2), cause_tag(1).
const FIXED_BODY_LEN: usize = 21 + 2 + 8 + 32 + 8 + 8 + 1 + 1 + 1 + 32 + 2 + 2 + 2 + 1;
/// The longest cause text, in bytes, a forward record can carry. A longer
/// cause is refused with [`CAUSE_TOO_LONG`] when a record is added to a
/// [`ForwardLog`] ([`ForwardLog::from_records`] too); it is never shortened.
pub const MAX_CAUSE_BYTES: usize = 16_384;
/// The refusal text, as the `what` of the `drive.forward` site, for a
/// forward record whose cause is longer than [`MAX_CAUSE_BYTES`], on write
/// and on read alike.
pub const CAUSE_TOO_LONG: &str = "a forward record cause exceeds the maximum length";

/// What a forward-pass record states for one sequence of one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardRecordClass {
    /// A prefill step (`context_len < prompt_len`): not enumerated as a
    /// decode step.
    Prefill,
    /// A failure of `describe`, the accelerator probe, `model_facts`/`needs`,
    /// or `speculation_options`: `option_count` is 0, `option_digest` is
    /// zero, and `cause` holds the error text.
    Refused,
    /// Fewer than two options (`option_count < 2`): not a choice, both
    /// answers stay absent.
    NoChoice,
    /// More than `MAX_OPTIONS` options (e.g. 17: 16 drafts and the
    /// default): recorded with its count and digest, not handed to
    /// `Decision`, both answers absent.
    TooManyToAsk,
    /// Two to `MAX_OPTIONS` options. The regulator is consulted (`Shadow`,
    /// or `Acting` where every option passes the lossless gate) once it has
    /// measured costs; until then both answers are absent.
    Ask,
}

/// One sequence of one step, as the forward log stores it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardRecord {
    pub plan_id: u64,
    pub seq_id: u64,
    pub class: ForwardRecordClass,
    /// `true` when `speculation_options` offered a set, or for a verify
    /// step whose band binds (the set of the one action the plan carries,
    /// `pipeline.rs` `enumerate`); `false` for `Prefill` and `Refused`.
    pub enumerated: bool,
    pub option_count: u8,
    pub option_digest: Digest32,
    /// Absent when no decision was handed to the regulator.
    pub regulator_answer: Option<u8>,
    /// Absent when no decision was handed to the regulator. When present
    /// it is the default index (in `Acting` a non-default choice is refused).
    pub taken_answer: Option<u8>,
    pub hole: Option<HoleId>,
    /// Present when `class == ForwardRecordClass::Refused`: the error or
    /// refusal text from `describe`, `describe_accelerator`, `model_facts`,
    /// `needs`, or `speculation_options`.
    pub cause: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Link {
    record: ForwardRecord,
    seq: u64,
    prev: Digest32,
    digest: Digest32,
}

/// The forward-pass decisions of one run. Empty, with the mode still
/// written, when the regulator is off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardLog {
    mode: Mode,
    links: Vec<Link>,
    /// Records given away before those in `links` ([`ForwardLog::take_frames`]).
    taken: usize,
    /// The digest of the last record, zero for an empty log.
    head: Digest32,
}

fn sha256(bytes: &[u8]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(bytes);
    Digest32(h.finalize().into())
}

pub(crate) fn mode_tag(m: Mode) -> u8 {
    match m {
        Mode::Off => 1,
        Mode::Shadow => 2,
        Mode::Acting => 3,
    }
}

pub(crate) fn mode_of(tag: u8) -> Option<Mode> {
    match tag {
        1 => Some(Mode::Off),
        2 => Some(Mode::Shadow),
        3 => Some(Mode::Acting),
        _ => None,
    }
}

fn hole_tag(id: HoleId) -> u8 {
    match id {
        HoleId::Engine01 => 1,
        HoleId::Tokenizer01 => 2,
        HoleId::Discover01 => 3,
        HoleId::Kernel01 => 4,
        HoleId::Accel01 => 5,
        HoleId::Calib01 => 6,
        HoleId::Harness01 => 7,
        HoleId::Regulator01 => 8,
        HoleId::Ledger01 => 9,
        HoleId::KernelPin01 => 10,
    }
}

fn hole_of(tag: u8) -> Option<HoleId> {
    match tag {
        1 => Some(HoleId::Engine01),
        2 => Some(HoleId::Tokenizer01),
        3 => Some(HoleId::Discover01),
        4 => Some(HoleId::Kernel01),
        5 => Some(HoleId::Accel01),
        6 => Some(HoleId::Calib01),
        7 => Some(HoleId::Harness01),
        8 => Some(HoleId::Regulator01),
        9 => Some(HoleId::Ledger01),
        10 => Some(HoleId::KernelPin01),
        _ => None,
    }
}

fn class_tag(c: ForwardRecordClass) -> u8 {
    match c {
        ForwardRecordClass::Prefill => 1,
        ForwardRecordClass::Refused => 2,
        ForwardRecordClass::NoChoice => 3,
        ForwardRecordClass::TooManyToAsk => 4,
        ForwardRecordClass::Ask => 5,
    }
}

fn class_of(tag: u8) -> Option<ForwardRecordClass> {
    match tag {
        1 => Some(ForwardRecordClass::Prefill),
        2 => Some(ForwardRecordClass::Refused),
        3 => Some(ForwardRecordClass::NoChoice),
        4 => Some(ForwardRecordClass::TooManyToAsk),
        5 => Some(ForwardRecordClass::Ask),
        _ => None,
    }
}

fn put_opt(out: &mut Vec<u8>, value: Option<u8>) {
    match value {
        None => out.extend_from_slice(&[0x01, 0]),
        Some(v) => out.extend_from_slice(&[0x02, v]),
    }
}

fn put_hole(out: &mut Vec<u8>, hole: Option<HoleId>) {
    match hole {
        None => out.extend_from_slice(&[0x01, 0]),
        Some(id) => out.extend_from_slice(&[0x02, hole_tag(id)]),
    }
}

/// Writes the cause exactly as stated. A cause longer than
/// [`MAX_CAUSE_BYTES`] never reaches here: [`check_record`] refuses it before
/// a record joins a log, so this does not shorten anything.
fn put_cause(out: &mut Vec<u8>, cause: Option<&str>) {
    match cause {
        None => out.push(0x01),
        Some(s) => {
            out.push(0x02);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
    }
}

/// Refuses a record the log cannot hold without changing it: a cause longer
/// than [`MAX_CAUSE_BYTES`]. Bytes up to the limit are unchanged from
/// encoding version 2, so no digest of an accepted record moves.
pub(crate) fn check_record(record: &ForwardRecord) -> Result<(), OmError> {
    match record.cause.as_deref() {
        Some(s) if s.len() > MAX_CAUSE_BYTES => Err(refuse(
            "drive.forward",
            CAUSE_TOO_LONG,
            format!(
                "plan_id={}, seq_id={}, length={}, max={MAX_CAUSE_BYTES}",
                record.plan_id,
                record.seq_id,
                s.len()
            ),
        )),
        _ => Ok(()),
    }
}

fn encode_body(seq: u64, prev: Digest32, record: &ForwardRecord) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(STEP_MAGIC);
    out.extend_from_slice(&STEP_VERSION.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&prev.0);
    out.extend_from_slice(&record.plan_id.to_le_bytes());
    out.extend_from_slice(&record.seq_id.to_le_bytes());
    out.push(class_tag(record.class));
    out.push(if record.enumerated { 0x02 } else { 0x01 });
    out.push(record.option_count);
    out.extend_from_slice(&record.option_digest.0);
    put_opt(&mut out, record.regulator_answer);
    put_opt(&mut out, record.taken_answer);
    put_hole(&mut out, record.hole);
    put_cause(&mut out, record.cause.as_deref());
    out
}

fn take_u64(body: &[u8], at: usize) -> Result<u64, OmError> {
    let bytes: [u8; 8] = body
        .get(at..at + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            refuse(
                "drive.forward",
                "a record was shorter than its fields",
                format!("offset={at}"),
            )
        })?;
    Ok(u64::from_le_bytes(bytes))
}

fn decode_body(
    slice: &[u8],
    offset: usize,
) -> Result<(usize, u64, Digest32, ForwardRecord), OmError> {
    let site = "drive.forward";
    if slice.len() < FIXED_BODY_LEN {
        return Err(refuse(
            site,
            "a forward record is shorter than its fixed fields",
            format!("offset={offset}, remaining={}", slice.len()),
        ));
    }
    if &slice[..21] != STEP_MAGIC {
        return Err(refuse(
            site,
            "a record is not a forward step",
            format!("offset={offset}"),
        ));
    }
    let version = u16::from_le_bytes([slice[21], slice[22]]);
    if version != STEP_VERSION {
        return Err(refuse(
            site,
            "a forward step is another version",
            format!("offset={}, version={version}", offset + 21),
        ));
    }
    let seq = take_u64(slice, 23)?;
    let mut prev = [0u8; 32];
    prev.copy_from_slice(&slice[31..63]);
    let plan_id = take_u64(slice, 63)?;
    let seq_id = take_u64(slice, 71)?;
    let class = class_of(slice[79]).ok_or_else(|| {
        refuse(
            site,
            "the forward class is not a class",
            format!("offset={}, tag={}", offset + 79, slice[79]),
        )
    })?;
    let enumerated = match slice[80] {
        0x01 => false,
        0x02 => true,
        tag => {
            return Err(refuse(
                site,
                "the enumerated flag is not a flag",
                format!("offset={}, tag={tag}", offset + 80),
            ));
        }
    };
    let option_count = slice[81];
    let mut option_digest = [0u8; 32];
    option_digest.copy_from_slice(&slice[82..114]);
    let regulator_answer = read_opt(slice, offset, 114)?;
    let taken_answer = read_opt(slice, offset, 116)?;
    let hole = read_hole(slice, offset, 118)?;
    let (consumed, cause) = match slice[120] {
        0x01 => (FIXED_BODY_LEN, None),
        0x02 => {
            let len_bytes: [u8; 4] = slice
                .get(FIXED_BODY_LEN..FIXED_BODY_LEN + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    refuse(
                        site,
                        "a forward record ended inside its cause length",
                        format!("offset={}", offset + FIXED_BODY_LEN),
                    )
                })?;
            let cause_len = u32::from_le_bytes(len_bytes) as usize;
            if cause_len > MAX_CAUSE_BYTES {
                return Err(refuse(
                    site,
                    CAUSE_TOO_LONG,
                    format!("offset={}, length={cause_len}", offset + FIXED_BODY_LEN),
                ));
            }
            let text_at = FIXED_BODY_LEN + 4;
            let text_end = text_at.checked_add(cause_len).ok_or_else(|| {
                refuse(
                    site,
                    "a forward record cause length overflows",
                    format!("offset={}", offset + FIXED_BODY_LEN),
                )
            })?;
            let text_bytes = slice.get(text_at..text_end).ok_or_else(|| {
                refuse(
                    site,
                    "a forward record ended inside its cause",
                    format!("offset={}", offset + text_at),
                )
            })?;
            let text = std::str::from_utf8(text_bytes).map_err(|_| {
                refuse(
                    site,
                    "a forward record cause is not valid UTF-8",
                    format!("offset={}", offset + text_at),
                )
            })?;
            (text_end, Some(text.to_string()))
        }
        tag => {
            return Err(refuse(
                site,
                "the cause flag is not a flag",
                format!("offset={}, tag={tag}", offset + 120),
            ));
        }
    };
    Ok((
        consumed,
        seq,
        Digest32(prev),
        ForwardRecord {
            plan_id,
            seq_id,
            class,
            enumerated,
            option_count,
            option_digest: Digest32(option_digest),
            regulator_answer,
            taken_answer,
            hole,
            cause,
        },
    ))
}

fn read_opt(body: &[u8], offset: usize, at: usize) -> Result<Option<u8>, OmError> {
    match body[at] {
        0x01 => Ok(None),
        0x02 => Ok(Some(body[at + 1])),
        tag => Err(refuse(
            "drive.forward",
            "an answer is not an answer",
            format!("offset={}, tag={tag}", offset + at),
        )),
    }
}

fn read_hole(body: &[u8], offset: usize, at: usize) -> Result<Option<HoleId>, OmError> {
    match body[at] {
        0x01 => Ok(None),
        0x02 => match hole_of(body[at + 1]) {
            Some(id) => Ok(Some(id)),
            None => Err(refuse(
                "drive.forward",
                "the hole is not a hole",
                format!("offset={}, tag={}", offset + at, body[at + 1]),
            )),
        },
        tag => Err(refuse(
            "drive.forward",
            "the hole flag is not a flag",
            format!("offset={}, tag={tag}", offset + at),
        )),
    }
}

impl ForwardLog {
    pub fn new(mode: Mode) -> ForwardLog {
        ForwardLog {
            mode,
            links: Vec::new(),
            taken: 0,
            head: Digest32::ZERO,
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Records of the chain, those given away included.
    pub fn len(&self) -> usize {
        self.taken + self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The records held: those the log gave away are not among them.
    pub fn records(&self) -> Vec<ForwardRecord> {
        self.links.iter().map(|l| l.record.clone()).collect()
    }

    /// The digest of the last record, or zero when the log is empty.
    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// Appends a record. Refuses, and leaves the log as it was, a record
    /// whose cause is longer than [`MAX_CAUSE_BYTES`] ([`CAUSE_TOO_LONG`]).
    pub(crate) fn push(&mut self, record: ForwardRecord) -> Result<(), OmError> {
        check_record(&record)?;
        let link = self.seal(record);
        self.join(link);
        Ok(())
    }

    /// Rebuilds the chain. A test uses this to write one altered field
    /// back as a log whose own digest is consistent. Refuses the first
    /// record the log cannot hold unchanged (a cause longer than
    /// [`MAX_CAUSE_BYTES`]).
    pub fn from_records(mode: Mode, records: Vec<ForwardRecord>) -> Result<ForwardLog, OmError> {
        let mut log = ForwardLog::new(mode);
        for record in records {
            log.push(record)?;
        }
        Ok(log)
    }

    fn join(&mut self, link: Link) {
        self.head = link.digest;
        self.links.push(link);
    }

    fn seal(&self, record: ForwardRecord) -> Link {
        let seq = self.len() as u64;
        let prev = self.head();
        let body = encode_body(seq, prev, &record);
        let digest = sha256(&body);
        Link {
            record,
            seq,
            prev,
            digest,
        }
    }

    /// The file. Panics on a log that gave records away: its file would lack
    /// its beginning.
    pub fn encode(&self) -> Vec<u8> {
        assert_eq!(self.taken, 0, "the log gave records away");
        let mut out = Vec::with_capacity(HEADER_LEN + self.links.len() * (FIXED_BODY_LEN + 32));
        out.extend_from_slice(&self.encode_header());
        self.put_frames(&mut out);
        out
    }

    /// The file's header alone (magic, version, mode).
    pub fn encode_header(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN);
        out.extend_from_slice(FORWARD_MAGIC);
        out.extend_from_slice(&FORWARD_VERSION.to_le_bytes());
        out.push(mode_tag(self.mode));
        out
    }

    /// Gives away the records held, as the frames that follow those given
    /// away before them in the file; the log goes on from its head.
    pub(crate) fn take_frames(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put_frames(&mut out);
        self.taken += self.links.len();
        self.links.clear();
        out
    }

    fn put_frames(&self, out: &mut Vec<u8>) {
        for link in &self.links {
            let body = encode_body(link.seq, link.prev, &link.record);
            debug_assert_eq!(sha256(&body), link.digest);
            out.extend_from_slice(&body);
            out.extend_from_slice(&link.digest.0);
        }
    }

    /// Reads a log and accepts it only when every record hashes to the
    /// digest stored after it, the chain links, and the last digest is
    /// `expected_head`.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<ForwardLog, OmError> {
        let site = "drive.forward";
        if bytes.len() < HEADER_LEN {
            return Err(refuse(
                site,
                "the forward log is shorter than its header",
                format!("offset=0, length={}", bytes.len()),
            ));
        }
        if &bytes[..16] != FORWARD_MAGIC {
            return Err(refuse(site, "the file is not a forward log", "offset=0"));
        }
        let version = u16::from_le_bytes([bytes[16], bytes[17]]);
        if version != FORWARD_VERSION {
            return Err(refuse(
                site,
                "the forward log is another version",
                format!("offset=16, version={version}"),
            ));
        }
        let mode = mode_of(bytes[18]).ok_or_else(|| {
            refuse(
                site,
                "the regulator mode is not a mode",
                format!("offset=18, tag={}", bytes[18]),
            )
        })?;
        let mut log = ForwardLog::new(mode);
        let mut at = HEADER_LEN;
        while at < bytes.len() {
            let frame_at = at;
            let (consumed, seq, prev, record) = decode_body(&bytes[at..], frame_at)?;
            let body = &bytes[at..at + consumed];
            at += consumed;
            let stored: [u8; 32] = bytes
                .get(at..at + 32)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    refuse(
                        site,
                        "the forward log ended before a record's digest",
                        format!("offset={at}"),
                    )
                })?;
            at += 32;
            let digest = sha256(body);
            if digest.0 != stored {
                return Err(refuse(
                    site,
                    "a record's digest is not the hash of its body",
                    format!(
                        "offset={frame_at}, receipt={}, stored={}, computed={digest}",
                        log.len(),
                        Digest32(stored)
                    ),
                ));
            }
            if seq != log.len() as u64 || prev != log.head() {
                return Err(refuse(
                    site,
                    "a record does not continue the log",
                    format!(
                        "offset={frame_at}, receipt={}, seq={seq}, prev={prev}",
                        log.len()
                    ),
                ));
            }
            log.join(Link {
                record,
                seq,
                prev,
                digest,
            });
        }
        if log.head() != expected_head {
            return Err(refuse(
                site,
                "the forward log's head is not the one the manifest binds",
                format!(
                    "offset={}, logged={}, manifest={expected_head}",
                    bytes.len().saturating_sub(32),
                    log.head()
                ),
            ));
        }
        Ok(log)
    }
}

#[cfg(test)]
mod tests {
    //! The digest cache's two refusals, each with its fault planted (review
    //! B2 of `evidence/review/recorder-cache-R15.txt`). No public path makes
    //! a cached digest stale, so the cache itself is poisoned here.
    use super::*;
    use om_engine_ir::model::Dtype;
    use om_engine_sys::engine::PoolConfig;

    fn engine_and_recorder() -> (Engine, Recorder) {
        let f = crate::test_common::Fixture::new(false);
        let engine = Engine::reference(
            &f.spec.model,
            Dtype::F32,
            [7; 32],
            PoolConfig {
                page_tokens: 4,
                page_count: 4,
                snapshot_count: 0,
                max_in_flight: 1,
            },
        )
        .unwrap();
        (engine, Recorder::new(f.identity, 4, 1, None).unwrap())
    }

    fn first_page(engine: &mut Engine) -> PageId {
        let page = engine.alloc_pages(1).unwrap()[0];
        let bytes = engine.read_page(page).unwrap();
        let filled: Vec<u8> = (0..bytes.len()).map(|i| (i % 251) as u8).collect();
        engine.write_page(page, &filled).unwrap();
        page
    }

    /// Packet MEM-5: without its first records a log is no file.
    #[test]
    #[should_panic(expected = "the log gave records away")]
    fn a_forward_log_that_gave_records_away_is_no_file() {
        let mut log = ForwardLog::new(Mode::Shadow);
        assert_eq!(log.encode(), log.encode_header());
        log.taken = 1;
        log.encode();
    }

    #[test]
    fn a_poisoned_digest_is_refused_by_name_when_reuse_is_checked() {
        let (mut engine, mut rec) = engine_and_recorder();
        let page = first_page(&mut engine);
        let real = rec.page_ref(&mut engine, page).unwrap();
        assert_eq!(rec.page_digest_counts(), (1, 0));
        // The cache now claims other bytes for the same id and stamp.
        let entry = rec.digests.get_mut(&page.index).unwrap();
        entry.digest = Digest32([0xab; 32]);
        entry.whole = Some(entry.digest);
        // Unchecked, the cache is trusted: the poisoned digest comes back.
        let trusted = rec.page_ref(&mut engine, page).unwrap();
        assert_eq!(trusted.digest, Digest32([0xab; 32]));
        assert_ne!(trusted.digest, real.digest);
        // Checked, the same reuse is refused and the page is named.
        rec.set_verify_reuse(true);
        let err = rec.page_ref(&mut engine, page).unwrap_err().to_string();
        assert!(
            err.contains("a reused page digest no longer matches the page's bytes"),
            "{err}"
        );
        assert!(err.contains(&format!("index={}", page.index)), "{err}");
    }

    #[test]
    fn a_checked_reuse_of_a_true_digest_passes_and_counts_as_reused() {
        let (mut engine, mut rec) = engine_and_recorder();
        let page = first_page(&mut engine);
        rec.set_verify_reuse(true);
        let a = rec.page_ref(&mut engine, page).unwrap();
        let b = rec.page_ref(&mut engine, page).unwrap();
        assert_eq!(a, b);
        assert_eq!(rec.page_digest_counts(), (1, 1));
    }

    /// The state digest is chosen before the log begins: not with a request
    /// live, nor with one already logged.
    #[test]
    fn the_state_digest_is_not_chosen_after_the_log_began() {
        let (_, mut rec) = engine_and_recorder();
        let req = crate::test_common::request(1, vec![1; 4], 2);
        rec.record_states_as(StateScheme::default()).unwrap();
        rec.submitted(&req);
        rec.admitted(1, 0).unwrap();
        assert!(rec.record_states_as(StateScheme::default()).is_err());
        rec.finished(&Completion {
            id: 1,
            reason: FinishReason::Cancelled,
            tokens: vec![],
            prefix_hit_tokens: 0,
            steps: 0,
        })
        .unwrap();
        assert!(rec.record_states_as(StateScheme::default()).is_err());
    }

    /// The MLX executor's grouping (`rt_mlx_model_executor.cpp`, `execute`):
    /// the rows the engine answered, in plan order, `max` at a time; a group
    /// of two or more is one decode pass at the longest context reached
    /// after the step, a group of one and every other sequence run alone.
    #[test]
    fn rows_group_in_plan_order_by_the_cap_and_a_group_of_one_runs_alone() {
        use om_sched::abi::{
            EmbedRef, EmbedSpan, PageRef as Slot, PlanLimits, Sampling, SeqStep,
            RT_INVALID_ARGUMENT,
        };
        use om_sched::determinism::Mode as DetMode;
        let limits = PlanLimits {
            page_tokens: 16,
            page_count: 8,
            snapshot_count: 0,
            vocab_size: 260,
            has_recurrent: false,
        };
        // (context, query tokens, embedded rows, answered, drafts): a row at
        // the edge of an octave (context 8, 9 after the step); a prefill
        // chunk; a row; a row; one query token with an embedded input, which
        // is not a row (`is_row`: no embeddings); a row the engine refused;
        // one query token with two drafts, which is not a row either
        // (`is_row`: no drafts; review B2-NET N4).
        let shape = [
            (8, 1, 0, true, 0),
            (0, 3, 0, true, 0),
            (3, 1, 0, true, 0),
            (2, 1, 0, true, 0),
            (6, 1, 1, true, 0),
            (5, 1, 0, false, 0),
            (4, 1, 0, true, 2),
            // A prompt of one token: a prefill, not a row.
            (0, 1, 0, true, 0),
        ];
        let seqs = shape
            .iter()
            .enumerate()
            .map(|(i, &(context_len, n, embedded, _, drafts))| SeqStep {
                seq_id: i as u64 + 1,
                tokens: vec![7; n],
                context_len,
                pages: vec![Slot {
                    index: i as u32,
                    generation: 1,
                }],
                snapshot_in: None,
                snapshot_out: None,
                sample: Sampling::Greedy,
                drafts: vec![7; drafts],
                emit_logits: false,
                embed_spans: (0..embedded)
                    .map(|_| EmbedSpan {
                        query_offset: 0,
                        rows: 1,
                        embed: EmbedRef {
                            index: 0,
                            generation: 1,
                        },
                        embed_row: 0,
                        reserved: 0,
                    })
                    .collect(),
            })
            .collect();
        let plan = StepPlan::build(1, DetMode::Deterministic, seqs, &limits).unwrap();
        let report = StepReport {
            plan_id: 1,
            status: RT_INVALID_ARGUMENT,
            failure: String::new(),
            seqs: shape
                .iter()
                .enumerate()
                .map(|(i, &(_, _, _, ok, _))| om_engine_sys::engine::SeqReport {
                    seq_id: i as u64 + 1,
                    status: if ok { RT_OK } else { RT_INVALID_ARGUMENT },
                    tokens: if ok { vec![7] } else { vec![] },
                    accepted_drafts: 0,
                    snapshot_out: None,
                })
                .collect(),
            logits: vec![],
            receipt_sha256: [0; 32],
            capture: None,
            tops: vec![],
            encode_ns: 0,
            gpu_ns: 0,
            timeline: om_engine_sys::engine::Timeline {
                submit_ns: 0,
                start_ns: 0,
                exec_end_ns: 0,
                done_ns: 0,
            },
        };
        // The context after the step decides the band: 9 is past the octave
        // that holds the 8 before it, so a band at the context before the
        // step would be another band.
        let pair = Some(Band::of(Phase::Decode, 2, 9).unwrap());
        assert_ne!(pair, Some(Band::of(Phase::Decode, 2, 8).unwrap()));
        assert_eq!(
            PassRule::Rows { max: 2 }.joint(&plan, &report).unwrap(),
            vec![pair, None, pair, None, None, None, None, None]
        );
        let three = Some(Band::of(Phase::Decode, 3, 9).unwrap());
        assert_eq!(
            PassRule::Rows { max: 8 }.joint(&plan, &report).unwrap(),
            vec![three, None, three, three, None, None, None, None]
        );
        assert_eq!(
            PassRule::Alone.joint(&plan, &report).unwrap(),
            vec![None; 8]
        );
        // The cap the served rule uses is the executor header's.
        assert!(qmv_rows_max().unwrap() >= 2);
    }

    /// Kernels are bound for the MLX executor only under the served settings
    /// (`rows_read`, no test arm): what it groups under another setting
    /// is not stated here, so such a spec is refused by name.
    #[test]
    fn kernels_bound_to_the_mlx_executor_off_the_served_settings_are_refused() {
        use crate::config::MlxSource;
        use om_engine_ir::model::Supplied;
        use om_engine_sys::engine::{MlxSettings, MoePath};
        use om_engine_sys::weights::{
            Activation, NormOffsets, TensorNaming, WeightConventions, WeightsDesc,
        };
        let f = crate::test_common::Fixture::new(false);
        let one = KernelBinding::new(vec![(
            Band::of(Phase::Decode, 1, 2).unwrap().id(),
            vec![om_core::ir::KernelChoice {
                operation: om_engine_ir::kernel::Operation::Position.id(),
                variant: om_engine_ir::kernel::KernelVariant::MlxRope.id(),
                bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            }],
        )])
        .unwrap();
        let spec = |attn_read, test_arm| EngineSpec {
            executor: Executor::Mlx(Box::new(MlxSource {
                dir: std::path::PathBuf::from("/checkpoint"),
                files: vec![],
                weights: WeightsDesc {
                    naming: TensorNaming::SafetensorsV1,
                    shards: vec![std::path::PathBuf::from("/checkpoint/a.safetensors")],
                    prefix: String::new(),
                    quant_group_size: 64,
                    quant_bits: 4,
                    quant_rules: vec![],
                    norm_eps: Supplied::stated(1e-6),
                    attn_output_gate: Supplied::stated(false),
                    attn_qk_norm: Supplied::stated(false),
                    moe: None,
                    gated_delta: None,
                    tie_embeddings: Supplied::stated(true),
                    conventions: WeightConventions {
                        ffn_activation: Activation::Silu,
                        norm_offsets: NormOffsets::default(),
                        gated_delta: None,
                        source: "test".into(),
                    },
                },
                stated_conventions: WeightConventions {
                    ffn_activation: Activation::Silu,
                    norm_offsets: NormOffsets::default(),
                    gated_delta: None,
                    source: "test".into(),
                },
                weights_digest: [0; 32],
                kernel_answer: None,
                settings: MlxSettings {
                    attn_read,
                    moe_path: MoePath::DecodeFast,
                    profile: false,
                    test_arm,
                    recurrence: Default::default(),
                    math: Default::default(),
                    ignored_prefixes: vec![],
                },
                overlap: false,
                step_program: Default::default(),
                math: Default::default(),
                state_residency: false,
                cache_limit_bytes: None,
            })),
            kernels: Some(one.clone()),
            model: f.spec.model.clone(),
            kv_dtype: f.spec.kv_dtype,
            draft: None,
        };
        let (read, other) = if PAGED_DECODE_BUILT {
            (AttnRead::PagedDecode, AttnRead::GatherSdpa)
        } else {
            (AttnRead::GatherSdpa, AttnRead::PagedDecode)
        };
        let served = StepKernels::of(&spec(read, TestArm::Off)).unwrap().unwrap();
        assert!(matches!(served.rule, PassRule::Rows { max } if max >= 2));
        // A draft lane beside that grouping: a drafted step is a pass alone.
        let mut drafting = spec(read, TestArm::Off);
        drafting.draft = Some(crate::lane::DraftLane {
            length: crate::lane::DraftLength::Fixed(2),
            source: crate::lane::DraftSource::Session,
            efe_beta: None,
        });
        assert_eq!(
            StepKernels::of(&drafting).unwrap().unwrap().rule,
            served.rule
        );
        for (read, arm) in [(read, TestArm::Verify), (other, TestArm::Off)] {
            let e = StepKernels::of(&spec(read, arm)).err().unwrap().to_string();
            assert!(
                e.contains("drive.kernels")
                    && e.contains("only under the served settings")
                    && e.contains(&format!("attn_read={read:?}"))
                    && e.contains(&format!("test_arm={arm:?}")),
                "{e}"
            );
        }
        // The reference executor: each sequence alone. No binding: none.
        // (The fixture's spec is the integration crate's type, so its fields
        // are copied over.)
        let reference = |kernels| EngineSpec {
            model: f.spec.model.clone(),
            kv_dtype: f.spec.kv_dtype,
            executor: Executor::Reference,
            kernels,
            draft: None,
        };
        assert_eq!(
            StepKernels::of(&reference(Some(one)))
                .unwrap()
                .unwrap()
                .rule,
            PassRule::Alone
        );
        assert!(StepKernels::of(&reference(None)).unwrap().is_none());
    }

    /// The band of a sequence's own pass (`alone_band`): a verify step's is
    /// the band of its `1 + D` rows at the context after all of them,
    /// whatever was kept; pinned at an octave edge (review B2-NET N6), where
    /// the context after the rows kept is in the octave below.
    #[test]
    fn a_verify_step_is_banded_by_its_pass_at_the_context_after_every_draft() {
        use om_sched::abi::{PageRef as Slot, PlanLimits, Sampling, SeqStep};
        use om_sched::determinism::Mode as DetMode;
        let limits = PlanLimits {
            page_tokens: 16,
            page_count: 8,
            snapshot_count: 0,
            vocab_size: 260,
            has_recurrent: false,
        };
        let step = |context_len: u32, drafts: usize| SeqStep {
            seq_id: 1,
            tokens: vec![7],
            context_len,
            pages: vec![Slot {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![7; drafts],
            emit_logits: false,
            embed_spans: vec![],
        };
        let band = |context_len: u32, drafts: usize, kept: u32| {
            let plan = StepPlan::build(
                1,
                DetMode::Deterministic,
                vec![step(context_len, drafts)],
                &limits,
            )
            .unwrap();
            alone_band(1, 1, Phase::Decode, kept, &plan.seqs()[0]).unwrap()
        };
        // Context 7, one draft rejected: the pass of two rows reached 9;
        // the one row kept reached 8, the last of the octave below.
        let at_edge = Band::of(Phase::Verify, 2, 9).unwrap();
        assert_ne!(at_edge, Band::of(Phase::Verify, 2, 8).unwrap());
        assert_eq!(band(7, 1, 1), at_edge);
        assert_eq!(band(7, 1, 2), at_edge);
        // Four drafts, one kept: the pass of five rows to context 12.
        assert_eq!(band(7, 4, 2), Band::of(Phase::Verify, 5, 12).unwrap());
        // No drafts: the decode of the row kept.
        assert_eq!(band(7, 0, 1), Band::of(Phase::Decode, 1, 8).unwrap());
    }

    #[test]
    fn a_page_outside_the_pool_is_refused_by_name() {
        let (mut engine, mut rec) = engine_and_recorder();
        let outside = PageId {
            index: 4,
            generation: 1,
        };
        let err = rec.page_ref(&mut engine, outside).unwrap_err().to_string();
        assert!(err.contains("a page outside the engine's pool"), "{err}");
        assert!(err.contains("index=4"), "{err}");
    }
}
