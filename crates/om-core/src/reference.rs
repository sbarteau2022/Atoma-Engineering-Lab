//! The reference-engine adapter: real steps of `native/rt`'s CPU reference
//! executor, recorded as receipts from what the engine returned.
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! [`ReferenceCore`] owns an [`om_engine_sys::engine::Engine`], an
//! [`Identity`] and a [`CoreLog`]. [`ReferenceCore::step`] batches the next
//! step of one or more open requests into one engine plan, reads the pages
//! the step reads before it runs and the pages and state it wrote after it,
//! runs it, and records one step receipt per sequence of the plan.
//!
//! # Where every field of a step receipt comes from
//!
//! | Field | Source |
//! |---|---|
//! | `input_tokens`, `position_start`, `phase` | the plan this adapter built |
//! | `outputs` | the token the engine returned for the sequence, in the last row; earlier rows `Unused`; a non-final prefill chunk's sampled token is discarded (`Unused`) because the next prompt token is given |
//! | `plan_id` | the plan id this adapter assigned (a counter) |
//! | `engine_receipt` | `rt_step_result.receipt_sha256`, as returned |
//! | `pages_read` | the sequence's context pages, bytes read with `rt_page_read_raw` before the step and tagged under the identity; the engine does not report which pages a kernel touched, so this is the plan's context pages (an over-approximation for a sliding-window layer) |
//! | `pages_appended` | the pages the step's rows landed in, bytes read after the step |
//! | `state_after` | `rt_snapshot_read_raw` of the plan's `snapshot_out` after the step (`Value(None)` for a model without recurrent layers) |
//! | `logits` | the engine's returned logits, hashed, when the step has one row; with more rows the engine returns only the last row, so `NotReported(OnlyFinalRowLogits)` |
//! | `band`, `launches`, `weight_bytes_read` | `NotReported(NoKernelRegistry)` / `NotReported(NoPerKernelCounters)`: the reference executor has no kernel registry and no per-kernel counters |
//! | `store_calls` | `NotReported(NoStoreCounter)` |
//! | `compiles`, `graph_builds` | `NotReported(NoBuildCounters)` |
//! | measured `wall_ns`, `encode_ns` | the engine's step timeline (`done_ns - submit_ns`) and `rt_step_result.encode_ns` |
//! | measured `gpu_ns`, `launch_times` | `NotReported(NoGpuTimer)`, `NotReported(NoPerKernelCounters)`; the engine's `gpu_ns` is 0 on a CPU executor, which is not a timing |
//!
//! A request receipt's `kv_bytes_read` is `NotReported(NoKvByteCounter)`.
//! Nothing restored from a store is recorded (`pages_restored` and
//! `snapshots_restored` are empty): this adapter has no store.
//!
//! Page and snapshot references are the engine's own: `generation << 32 |
//! index`. A fresh engine given the same sequence of allocations hands out
//! the same references, which is what makes a replay comparable field for
//! field.

use crate::digest::RequestOpen;
use crate::identity::Identity;
use crate::log::{CoreLog, RequestClose, StepDraft};
use crate::receipt::{RequestReceipt, StepReceipt};
use om_engine_sys::engine::{Engine, PageId, Sample, SeqPlan, SnapshotId, StepOutcome, StepPlan};
use om_ir::core::{
    Fact, NotReportedReason, PageRef, Phase, Reported, RequestMeasured, RowOutput, SamplingRule,
    StepMeasured, StopReason,
};
use om_ir::harness::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::time::Instant;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("core.reference: {what} ({detail})"))
}

/// One open request on the engine.
struct Live {
    prompt: Vec<u32>,
    prompt_done: usize,
    sampling: SamplingRule,
    token_budget: u32,
    pages: Vec<PageId>,
    snapshot: Option<SnapshotId>,
    context_len: u32,
    /// The last token the engine produced for this request, input of its
    /// next decode step.
    pending: Option<u32>,
    generated: u32,
    opened_at: Instant,
}

/// The reference engine with its identity and its log.
pub struct ReferenceCore {
    engine: Engine,
    identity: Identity,
    log: CoreLog,
    live: BTreeMap<u64, Live>,
    next_plan_id: u64,
    prefill_chunk: usize,
}

fn sample_of(rule: &SamplingRule) -> Sample {
    match *rule {
        SamplingRule::Greedy { .. } => Sample::Greedy,
        SamplingRule::Seeded {
            seed,
            temperature_bits,
            top_p_bits,
            top_k,
            ..
        } => Sample::Seeded {
            seed,
            temperature: f32::from_bits(temperature_bits),
            top_p: f32::from_bits(top_p_bits),
            top_k,
        },
    }
}

impl ReferenceCore {
    /// Joins an engine to the identity attached for it. Refuses when the
    /// identity states a K/V or state element type other than the one the
    /// engine's pool uses, or a vocabulary size other than the engine's.
    pub fn new(
        engine: Engine,
        identity: Identity,
        prefill_chunk: usize,
    ) -> Result<ReferenceCore, OmError> {
        if prefill_chunk == 0 {
            return Err(refuse("a prefill chunk of zero rows", "prefill_chunk=0"));
        }
        let parts = identity.record().parts();
        let caps = engine.caps();
        if parts.geometry.vocab_size != engine.vocab() {
            return Err(refuse(
                "the identity and the engine have different vocabulary sizes",
                format!(
                    "identity={}, engine={}",
                    parts.geometry.vocab_size,
                    engine.vocab()
                ),
            ));
        }
        for (what, stated, engine_dtype, present) in [
            (
                "kv",
                parts.elements.kv,
                caps.page_dtype,
                caps.attention_layers > 0,
            ),
            (
                "state",
                parts.elements.state,
                caps.snapshot_dtype,
                caps.recurrent_layers > 0,
            ),
        ] {
            if present && stated != Fact::Known(engine_dtype) {
                return Err(refuse(
                    "the identity's element type is not the engine pool's",
                    format!("field={what}, identity={stated:?}, engine={engine_dtype:?}"),
                ));
            }
        }
        let log = CoreLog::new(&identity);
        Ok(ReferenceCore {
            engine,
            identity,
            log,
            live: BTreeMap::new(),
            next_plan_id: 1,
            prefill_chunk,
        })
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    pub fn log(&self) -> &CoreLog {
        &self.log
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// The pages of an open request, in position order.
    pub fn pages_of(&self, request_id: u64) -> Option<&[PageId]> {
        self.live.get(&request_id).map(|l| l.pages.as_slice())
    }

    /// Ends the session and returns the log.
    pub fn into_log(self) -> Result<CoreLog, OmError> {
        if let Some(id) = self.live.keys().next() {
            return Err(refuse(
                "a request is still open",
                format!("request_id={id}, open={}", self.live.len()),
            ));
        }
        Ok(self.log)
    }

    /// Opens a request. Its prompt is run in chunks of at most the
    /// adapter's prefill chunk; the token after the prompt is the first
    /// output.
    pub fn open(
        &mut self,
        request_id: u64,
        prompt: Vec<u32>,
        sampling: SamplingRule,
        token_budget: u32,
        time_budget_ms: u32,
    ) -> Result<(), OmError> {
        if prompt.is_empty() {
            return Err(refuse(
                "a request needs a prompt of at least one token",
                format!("request_id={request_id}"),
            ));
        }
        self.log.begin(RequestOpen {
            request_id,
            prompt: prompt.clone(),
            sampling,
            token_budget,
            time_budget_ms,
            pages_restored: Vec::new(),
            snapshots_restored: Vec::new(),
        })?;
        self.live.insert(
            request_id,
            Live {
                prompt,
                prompt_done: 0,
                sampling,
                token_budget,
                pages: Vec::new(),
                snapshot: None,
                context_len: 0,
                pending: None,
                generated: 0,
                opened_at: Instant::now(),
            },
        );
        Ok(())
    }

    fn page_ref(&mut self, page: PageId) -> Result<PageRef, OmError> {
        let bytes = self.engine.read_page(page)?;
        Ok(PageRef {
            id: page.packed(),
            digest: self.identity.tag_page(&bytes).digest(),
        })
    }

    /// Runs one step of each of `request_ids` in one engine plan and records
    /// the receipts. A request with prompt left runs its next chunk; one
    /// without runs its last output token as a decode row.
    pub fn step(&mut self, request_ids: &[u64]) -> Result<Vec<StepReceipt>, OmError> {
        if request_ids.is_empty() {
            return Err(refuse("a step of no requests", "requests=0"));
        }
        let page_tokens = self.engine.caps().page_tokens;
        let recurrent = self.engine.caps().recurrent_layers > 0;

        struct Row {
            id: u64,
            phase: Phase,
            tokens: Vec<u32>,
            final_prompt_chunk: bool,
            context_len: u32,
            pages: Vec<PageId>,
            read: Vec<PageRef>,
            written_from: usize,
            snapshot_in: Option<SnapshotId>,
            snapshot_out: Option<SnapshotId>,
        }
        let mut rows: Vec<Row> = Vec::new();
        for &id in request_ids {
            if rows.iter().any(|r| r.id == id) {
                return Err(refuse(
                    "a request twice in one step",
                    format!("request_id={id}"),
                ));
            }
            let live = self.live.get(&id).ok_or_else(|| {
                refuse(
                    "a step for a request that is not open",
                    format!("request_id={id}"),
                )
            })?;
            let (phase, tokens, final_prompt_chunk) = if live.prompt_done < live.prompt.len() {
                let end = (live.prompt_done + self.prefill_chunk).min(live.prompt.len());
                (
                    Phase::PrefillChunk,
                    live.prompt[live.prompt_done..end].to_vec(),
                    end == live.prompt.len(),
                )
            } else {
                if live.generated >= live.token_budget {
                    return Err(refuse(
                        "a request has used its token budget",
                        format!(
                            "request_id={id}, generated={}, token_budget={}",
                            live.generated, live.token_budget
                        ),
                    ));
                }
                let token = live.pending.ok_or_else(|| {
                    refuse(
                        "a request past its prompt has no token to decode",
                        format!("request_id={id}"),
                    )
                })?;
                (Phase::Decode, vec![token], false)
            };
            rows.push(Row {
                id,
                phase,
                tokens,
                final_prompt_chunk,
                context_len: live.context_len,
                pages: live.pages.clone(),
                read: Vec::new(),
                written_from: 0,
                snapshot_in: live.snapshot,
                snapshot_out: None,
            });
        }

        // Pages the step needs, and the state it writes.
        for row in &mut rows {
            let total = u64::from(row.context_len) + row.tokens.len() as u64;
            let need = total.div_ceil(u64::from(page_tokens)) as usize;
            if need > row.pages.len() {
                let fresh = self.engine.alloc_pages((need - row.pages.len()) as u32)?;
                row.pages.extend(fresh);
            }
            row.written_from = (row.context_len / page_tokens) as usize;
            if recurrent {
                row.snapshot_out = Some(self.engine.alloc_snapshots(1)?[0]);
            }
        }
        // The pages attention reads, as they are before the step.
        for row in &mut rows {
            let context_pages =
                (u64::from(row.context_len)).div_ceil(u64::from(page_tokens)) as usize;
            let mut read = Vec::with_capacity(context_pages);
            for page in row.pages[..context_pages].iter().copied() {
                read.push(self.page_ref(page)?);
            }
            row.read = read;
        }

        let plan_id = self.next_plan_id;
        self.next_plan_id += 1;
        let plan = StepPlan {
            plan_id,
            seqs: rows
                .iter()
                .map(|r| {
                    let live = &self.live[&r.id];
                    let total = u64::from(r.context_len) + r.tokens.len() as u64;
                    let need = total.div_ceil(u64::from(page_tokens)) as usize;
                    SeqPlan {
                        seq_id: r.id,
                        context_len: r.context_len,
                        tokens: r.tokens.clone(),
                        pages: r.pages[..need].to_vec(),
                        snapshot_in: r.snapshot_in,
                        snapshot_out: r.snapshot_out,
                        sample: sample_of(&live.sampling),
                        emit_logits: true,
                    }
                })
                .collect(),
        };
        let outcome: StepOutcome = self.engine.run(&plan)?;
        if outcome.seqs.len() != rows.len() {
            return Err(refuse(
                "the engine answered for another number of sequences",
                format!("planned={}, answered={}", rows.len(), outcome.seqs.len()),
            ));
        }

        let vocab = self.engine.vocab() as usize;
        let mut receipts = Vec::with_capacity(rows.len());
        for (i, row) in rows.into_iter().enumerate() {
            let got = &outcome.seqs[i];
            let token = match got.tokens.as_slice() {
                [t] => *t,
                other => {
                    return Err(refuse(
                        "the engine returned other than one token for a sequence",
                        format!("request_id={}, tokens={}", row.id, other.len()),
                    ))
                }
            };
            let n = row.tokens.len();
            let total = u64::from(row.context_len) + n as u64;
            let need = total.div_ceil(u64::from(page_tokens)) as usize;
            let mut appended = Vec::new();
            for page in &row.pages[row.written_from..need] {
                appended.push(self.page_ref(*page)?);
            }
            let state_after = match row.snapshot_out {
                Some(snap) => {
                    if got.snapshot_out != Some(snap) {
                        return Err(refuse(
                            "the engine returned another snapshot than the plan's",
                            format!("request_id={}", row.id),
                        ));
                    }
                    let bytes = self.engine.read_snapshot(snap)?;
                    Reported::Value(Some(self.identity.tag_state(&bytes).digest()))
                }
                None => Reported::Value(None),
            };
            let logits = if n == 1 {
                let from = i * vocab;
                let slice = outcome.logits.get(from..from + vocab).ok_or_else(|| {
                    refuse(
                        "the engine returned too few logits",
                        format!(
                            "request_id={}, expected_from={from}, floats={}",
                            row.id,
                            outcome.logits.len()
                        ),
                    )
                })?;
                Reported::Value(crate::digest::logits_digest(1, vocab as u32, slice)?)
            } else {
                Reported::NotReported(NotReportedReason::OnlyFinalRowLogits)
            };
            let produces = row.phase == Phase::Decode || row.final_prompt_chunk;
            let mut outputs = vec![RowOutput::Unused; n];
            if produces {
                outputs[n - 1] = RowOutput::Token(token);
            }
            let draft = StepDraft {
                phase: row.phase,
                position_start: row.context_len,
                input_tokens: row.tokens.clone(),
                outputs,
                plan_id: outcome.plan_id,
                engine_receipt: Digest32(outcome.receipt_sha256),
                band: Reported::NotReported(NotReportedReason::NoKernelRegistry),
                launches: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                weight_bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                pages_read: row.read,
                pages_appended: appended,
                state_after,
                logits,
                store_calls: Reported::NotReported(NotReportedReason::NoStoreCounter),
                compiles: Reported::NotReported(NotReportedReason::NoBuildCounters),
                graph_builds: Reported::NotReported(NotReportedReason::NoBuildCounters),
                refusal: None,
            };
            let measured = StepMeasured {
                wall_ns: outcome
                    .timeline
                    .done_ns
                    .saturating_sub(outcome.timeline.submit_ns),
                encode_ns: outcome.encode_ns,
                gpu_ns: Reported::NotReported(NotReportedReason::NoGpuTimer),
                launch_times: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            };
            let receipt = self.log.record_step(row.id, draft, measured)?.clone();

            // The engine's step succeeded and is recorded: advance.
            let live = self
                .live
                .get_mut(&row.id)
                .expect("the request was found above");
            if row.phase == Phase::PrefillChunk {
                live.prompt_done += n;
            }
            if produces {
                live.pending = Some(token);
                live.generated += 1;
            }
            live.context_len += n as u32;
            live.pages = row.pages;
            if let Some(old) = live.snapshot.take() {
                self.engine.free_snapshots(&[old])?;
            }
            live.snapshot = row.snapshot_out;
            receipts.push(receipt);
        }
        Ok(receipts)
    }

    /// Ends a request: records its receipt and returns the engine's pages
    /// and snapshot. The published set is the request's full pages and its
    /// last state, with the digests they have now.
    pub fn finish(&mut self, request_id: u64, stop: StopReason) -> Result<RequestReceipt, OmError> {
        let live = self.live.remove(&request_id).ok_or_else(|| {
            refuse(
                "a request that is not open",
                format!("request_id={request_id}"),
            )
        })?;
        let page_tokens = self.engine.caps().page_tokens;
        let full = (live.context_len / page_tokens) as usize;
        let mut published = Vec::with_capacity(full);
        for page in &live.pages[..full] {
            published.push(self.page_ref(*page)?);
        }
        let snapshots_published = match live.snapshot {
            Some(snap) => {
                let bytes = self.engine.read_snapshot(snap)?;
                vec![self.identity.tag_state(&bytes).digest()]
            }
            None => Vec::new(),
        };
        let close = RequestClose {
            stop,
            pages_published: published,
            snapshots_published,
            kv_bytes_read: Reported::NotReported(NotReportedReason::NoKvByteCounter),
        };
        let measured = RequestMeasured {
            total_wall_ns: u64::try_from(live.opened_at.elapsed().as_nanos()).unwrap_or(u64::MAX),
        };
        let receipt = self.log.finish(request_id, close, measured)?.clone();
        self.engine.free_pages(&live.pages)?;
        if let Some(snap) = live.snapshot {
            self.engine.free_snapshots(&[snap])?;
        }
        Ok(receipt)
    }
}
