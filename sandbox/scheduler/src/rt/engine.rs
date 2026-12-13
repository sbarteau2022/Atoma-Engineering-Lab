//! Safe async wrapper over the `rt_*` C ABI. Evidence label: PROPOSED
//! (first-draft structure; nothing qualified or benchmarked).
//!
//! Compiled only with the cargo feature `rt-engine`.
//!
//! # Completion protocol
//!
//! `rt_submit` returns a ticket; the engine's completion thread later calls
//! [`on_complete`] with that ticket. The callback only records the completion
//! in [`Completions`] and wakes the waiting task; it never calls `rt_*`
//! (header rule). The task then calls `rt_collect`, which consumes the ticket
//! and frees the in-flight slot.
//!
//! The completion can fire before Rust registers interest (between `rt_submit`
//! returning and the registration lock). The callback therefore records
//! `Slot::Done` when no waiter is registered, and `run()` checks for `Done`
//! before it installs a `Slot::Waiting` sender.
//!
//! # Cancellation
//!
//! If a `run()` future is dropped after a successful submit and before a
//! successful collect, its [`InFlight`] guard moves the ticket onto the
//! abandoned list. The next `run()` or `stats()` call reaps it (collects into
//! scratch buffers sized from the original plan and discards the result), which
//! releases the in-flight slot on the C side.
//!
//! # Wakeups
//!
//! One `tokio::sync::Notify` (`Completions::progress`) is signalled whenever an
//! in-flight slot may have become reclaimable: after a successful collect,
//! after a reap, when a guard abandons a ticket, and from the completion
//! callback (so a task waiting on `RT_BUSY` can reap abandoned tickets).
//! Spurious wakeups are harmless: waiters re-check by retrying `rt_submit`.

use super::abi;
use super::discover::{ModelDesc, RawModelDesc, RawWeightsDesc, WeightsDesc};
use super::plan::StepPlan;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::{oneshot, Notify};

/// Which C++ executor backs the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutorKind {
    /// Deterministic CPU toy model; tests only.
    Reference,
    /// MLX/Metal; not implemented in the first draft (`RT_UNSUPPORTED`).
    Mlx,
}

impl ExecutorKind {
    fn raw(self) -> u32 {
        match self {
            ExecutorKind::Reference => abi::RT_EXECUTOR_REFERENCE,
            ExecutorKind::Mlx => abi::RT_EXECUTOR_MLX,
        }
    }
}

/// Page pool and executor configuration; mirrors `rt_pool_desc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    pub page_tokens: u32,
    pub page_count: u32,
    pub host_page_count: u32,
    pub snapshot_count: u32,
    pub max_in_flight: u32,
    pub executor: ExecutorKind,
}

impl PoolConfig {
    fn to_raw(&self) -> abi::rt_pool_desc {
        abi::rt_pool_desc {
            page_tokens: self.page_tokens,
            page_count: self.page_count,
            host_page_count: self.host_page_count,
            snapshot_count: self.snapshot_count,
            max_in_flight: self.max_in_flight,
            executor: self.executor.raw(),
        }
    }
}

/// An `RT_*` status with its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError {
    pub status: i32,
    pub message: String,
}

impl EngineError {
    /// Build from a C call's return status and its `rt_error`. Falls back to
    /// `err.status`, then `RT_INTERNAL`, when the return value is `RT_OK`
    /// (e.g. `rt_engine_create` returning NULL).
    fn from_ffi(status: i32, err: &abi::rt_error) -> Self {
        let status = if status != abi::RT_OK {
            status
        } else if err.status != abi::RT_OK {
            err.status
        } else {
            abi::RT_INTERNAL
        };
        let message = abi::error_message(err);
        let message = if message.is_empty() {
            status_name(status).to_string()
        } else {
            message
        };
        Self { status, message }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self { status: abi::RT_INTERNAL, message: message.into() }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rt status {} ({}): {}", self.status, status_name(self.status), self.message)
    }
}

impl std::error::Error for EngineError {}

/// Symbolic name of an `RT_*` status code.
fn status_name(status: i32) -> &'static str {
    match status {
        abi::RT_OK => "RT_OK",
        abi::RT_INVALID_ARGUMENT => "RT_INVALID_ARGUMENT",
        abi::RT_STALE_REF => "RT_STALE_REF",
        abi::RT_OUT_OF_PAGES => "RT_OUT_OF_PAGES",
        abi::RT_BUSY => "RT_BUSY",
        abi::RT_NOT_READY => "RT_NOT_READY",
        abi::RT_UNSUPPORTED => "RT_UNSUPPORTED",
        abi::RT_INTERNAL => "RT_INTERNAL",
        abi::RT_SHUTDOWN => "RT_SHUTDOWN",
        abi::RT_UNKNOWN_TICKET => "RT_UNKNOWN_TICKET",
        _ => "RT_UNKNOWN_STATUS",
    }
}

fn check(status: i32, err: &abi::rt_error) -> Result<(), EngineError> {
    if status == abi::RT_OK {
        Ok(())
    } else {
        Err(EngineError::from_ffi(status, err))
    }
}

/// One sequence's result.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqOutput {
    pub seq_id: u64,
    /// Accepted drafts followed by the sampled token.
    pub tokens: Vec<u32>,
    pub accepted_drafts: u32,
    pub status: i32,
    pub snapshot_out: abi::rt_snapshot_ref,
    /// Final-row logits (`vocab_size` floats) when the plan set `emit_logits`.
    pub logits: Option<Vec<f32>>,
}

/// One collected step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutput {
    pub plan_id: u64,
    pub seqs: Vec<SeqOutput>,
    pub receipt: [u8; 32],
    pub encode_ns: u64,
    pub gpu_ns: u64,
}

// ---------------------------------------------------------------------------
// Completion table shared with the C completion thread.
// ---------------------------------------------------------------------------

enum Slot {
    /// A task is waiting; the callback removes the entry and sends.
    Waiting(oneshot::Sender<()>),
    /// The completion arrived before (or without) a registered waiter.
    Done,
}

struct Completions {
    slots: Mutex<HashMap<u64, Slot>>,
    /// Signalled whenever an in-flight slot may be (or become) reclaimable.
    progress: Notify,
}

impl Completions {
    fn new() -> Self {
        Self { slots: Mutex::new(HashMap::new()), progress: Notify::new() }
    }

    /// Record a completion. Never blocks for long (one short mutex section,
    /// a lock-free oneshot send, a Notify signal) and never calls `rt_*`.
    fn complete(&self, ticket: u64) {
        let waiter = {
            let mut slots = lock(&self.slots);
            match slots.remove(&ticket) {
                Some(Slot::Waiting(tx)) => Some(tx),
                _ => {
                    slots.insert(ticket, Slot::Done);
                    None
                }
            }
        };
        if let Some(tx) = waiter {
            // The receiver may already be gone (cancelled run); ignore.
            let _ = tx.send(());
        }
        self.progress.notify_one();
    }
}

/// Lock ignoring poisoning: every critical section here leaves the map in a
/// consistent state, and the callback must never panic on a poisoned lock.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `rt_complete_fn` installed on every engine. `ctx` is
/// `Arc::into_raw(Arc<Completions>)`, owned by the `Engine` until after
/// `rt_engine_destroy` has returned.
unsafe extern "C" fn on_complete(ctx: *mut c_void, ticket: u64) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ctx.is_null() {
            return;
        }
        // SAFETY: `ctx` came from `Arc::into_raw` in `Engine::create`. That
        // strong count is released only in `Engine::drop`, after
        // `rt_engine_destroy` has joined the completion thread, so the
        // allocation is alive for every callback. We only borrow it (no
        // `Arc::from_raw`), so the strong count is unchanged.
        let completions = unsafe { &*(ctx as *const Completions) };
        completions.complete(ticket);
    }));
    if result.is_err() {
        // Unwinding into C++ is undefined behaviour.
        std::process::abort();
    }
}

// ---------------------------------------------------------------------------
// Buffer sizing and output splitting (pure helpers).
// ---------------------------------------------------------------------------

/// Capacities handed to `rt_collect` for one ticket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Capacity {
    seqs: usize,
    tokens: usize,
    logits: usize,
}

/// What `run()` needs from the plan after submission.
struct PlanShape {
    plan_id: u64,
    cap: Capacity,
    /// `(seq_id, emit_logits)` in plan order.
    emit: Vec<(u64, bool)>,
}

impl PlanShape {
    fn of(plan: &StepPlan, vocab_size: u32) -> Result<Self, EngineError> {
        let raw = plan.as_raw();
        let rows: &[abi::rt_seq_plan] = if raw.seq_count == 0 || raw.seqs.is_null() {
            &[]
        } else {
            // SAFETY: `as_raw` returns pointers that borrow `plan`, which is
            // alive for this whole function; `seqs` has `seq_count` rows.
            unsafe { std::slice::from_raw_parts(raw.seqs, raw.seq_count as usize) }
        };
        let emit: Vec<(u64, bool)> = rows.iter().map(|r| (r.seq_id, r.emit_logits != 0)).collect();
        let logits = plan
            .logits_rows()
            .checked_mul(vocab_size as usize)
            .ok_or_else(|| EngineError::internal("logits buffer size overflows usize"))?;
        Ok(Self {
            plan_id: plan.plan_id(),
            cap: Capacity { seqs: plan.seq_count(), tokens: plan.max_output_tokens(), logits },
            emit,
        })
    }
}

/// Result of one successful `rt_collect`, truncated to the reported counts.
struct Collected {
    plan_id: u64,
    status: i32,
    seqs: Vec<abi::rt_seq_result>,
    tokens: Vec<u32>,
    logits: Vec<f32>,
    encode_ns: u64,
    gpu_ns: u64,
    receipt: [u8; 32],
}

/// Split packed tokens per sequence (by `token_offset`/`token_count`) and
/// logits per emitting sequence (rows assigned in plan order).
fn split_output(c: Collected, emit: &[(u64, bool)], vocab: usize) -> Result<StepOutput, String> {
    let mut row_of: HashMap<u64, Option<usize>> = HashMap::with_capacity(emit.len());
    let mut rows = 0usize;
    for &(seq_id, emits) in emit {
        let row = if emits {
            rows += 1;
            Some(rows - 1)
        } else {
            None
        };
        if row_of.insert(seq_id, row).is_some() {
            return Err(format!("duplicate seq_id {seq_id} in plan"));
        }
    }
    let expected_logits = rows
        .checked_mul(vocab)
        .ok_or_else(|| "logits size overflows usize".to_string())?;
    if c.logits.len() != expected_logits {
        return Err(format!(
            "engine returned {} logits, expected {} ({} rows x vocab {})",
            c.logits.len(),
            expected_logits,
            rows,
            vocab
        ));
    }
    let mut seqs = Vec::with_capacity(c.seqs.len());
    for r in &c.seqs {
        let row = *row_of
            .get(&r.seq_id)
            .ok_or_else(|| format!("result names seq_id {} not in the plan", r.seq_id))?;
        let start = r.token_offset as usize;
        let end = start
            .checked_add(r.token_count as usize)
            .filter(|&e| e <= c.tokens.len())
            .ok_or_else(|| {
                format!(
                    "seq {} tokens [{}, +{}) outside {} returned tokens",
                    r.seq_id,
                    r.token_offset,
                    r.token_count,
                    c.tokens.len()
                )
            })?;
        let logits = row.map(|i| c.logits[i * vocab..(i + 1) * vocab].to_vec());
        seqs.push(SeqOutput {
            seq_id: r.seq_id,
            tokens: c.tokens[start..end].to_vec(),
            accepted_drafts: r.accepted_drafts,
            status: r.status,
            snapshot_out: r.snapshot_out,
            logits,
        });
    }
    Ok(StepOutput {
        plan_id: c.plan_id,
        seqs,
        receipt: c.receipt,
        encode_ns: c.encode_ns,
        gpu_ns: c.gpu_ns,
    })
}

// ---------------------------------------------------------------------------
// Engine.
// ---------------------------------------------------------------------------

/// A ticket whose `run()` future was dropped before collect.
struct Abandoned {
    ticket: u64,
    cap: Capacity,
}

/// Safe handle to one `rt_engine`. `Send + Sync`; every method takes `&self`.
pub struct Engine {
    ptr: NonNull<abi::rt_engine>,
    /// `Arc::into_raw` of `completions`: the callback ctx. Released in `Drop`.
    ctx: *const Completions,
    completions: Arc<Completions>,
    abandoned: Mutex<Vec<Abandoned>>,
    caps: abi::rt_engine_caps,
    vocab_size: u32,
    /// Descriptor (layers array, manifest CString) the engine was created
    /// from. Boxed so its address is stable; kept for the engine's lifetime
    /// in case the C side retains pointers into it.
    _model: Box<RawModelDesc>,
}

// SAFETY: the C engine serializes every rt_* entry point on its own mutex and
// is documented as callable from any thread; `ptr` is only passed to those
// functions. The callback ctx is an `Arc<Completions>` whose contents
// (`Mutex`, `Notify`) are Send + Sync. `_model` is immutable after creation.
unsafe impl Send for Engine {}
// SAFETY: see `Send`; all interior mutability is behind `Mutex`/`Notify`.
unsafe impl Sync for Engine {}

impl Engine {
    /// Create an engine for `model` with pool `pool`, then describe it.
    pub fn create(model: &ModelDesc, pool: &PoolConfig) -> Result<Engine, EngineError> {
        Self::create_inner(model, None, pool)
    }

    /// Create a real-weight engine (`rt_engine_create_weighted`): `pool.executor`
    /// must be [`ExecutorKind::Mlx`], `model.weights_manifest` must be set and
    /// the crate built with `rt-mlx`. Loads and checks every tensor before
    /// returning (docs/RT_MOE_E2E_DESIGN.md).
    pub fn create_weighted(model: &ModelDesc, weights: &WeightsDesc, pool: &PoolConfig) -> Result<Engine, EngineError> {
        let raw = weights.to_raw().map_err(|e| EngineError {
            status: abi::RT_INVALID_ARGUMENT,
            message: e.0,
        })?;
        Self::create_inner(model, Some(&raw), pool)
    }

    fn create_inner(model: &ModelDesc, weights: Option<&RawWeightsDesc>, pool: &PoolConfig) -> Result<Engine, EngineError> {
        let raw_model = Box::new(model.to_raw());
        let pool_desc = pool.to_raw();
        let completions = Arc::new(Completions::new());
        let ctx: *const Completions = Arc::into_raw(Arc::clone(&completions));
        let mut err = abi::rt_error::default();
        let callback: unsafe extern "C" fn(*mut c_void, u64) = on_complete;
        // SAFETY: `raw_model.raw()` and `pool_desc` are valid for the call
        // (and the model descriptor for the engine's lifetime, see `_model`);
        // `ctx` stays valid until `Engine::drop` reclaims it after destroy;
        // `err` is a valid out-pointer.
        // `weights` (when given) is only read during the call: the C side copies it.
        let ptr = unsafe {
            match weights {
                None => abi::rt_engine_create(raw_model.raw(), &pool_desc, Some(callback), ctx as *mut c_void, &mut err),
                Some(w) => abi::rt_engine_create_weighted(
                    raw_model.raw(),
                    w.raw(),
                    &pool_desc,
                    Some(callback),
                    ctx as *mut c_void,
                    &mut err,
                ),
            }
        };
        let ptr = match NonNull::new(ptr) {
            Some(p) => p,
            None => {
                // SAFETY: creation failed, so no engine exists that could
                // invoke the callback; release the strong count leaked by
                // `Arc::into_raw` above, exactly once.
                unsafe { drop(Arc::from_raw(ctx)) };
                return Err(EngineError::from_ffi(abi::RT_OK, &err));
            }
        };
        // From here on, `Engine::drop` owns cleanup (destroy, then reclaim ctx).
        let mut engine = Engine {
            ptr,
            ctx,
            completions,
            abandoned: Mutex::new(Vec::new()),
            caps: abi::rt_engine_caps::default(),
            vocab_size: model.vocab_size,
            _model: raw_model,
        };
        let mut caps = abi::rt_engine_caps::default();
        let mut err = abi::rt_error::default();
        // SAFETY: `engine.ptr` is a live engine; out-pointers are valid.
        let status = unsafe { abi::rt_engine_describe(engine.ptr.as_ptr(), &mut caps, &mut err) };
        check(status, &err)?;
        engine.caps = caps;
        Ok(engine)
    }

    /// Capabilities reported by `rt_engine_describe` at creation.
    pub fn caps(&self) -> &abi::rt_engine_caps {
        &self.caps
    }

    /// Engine counters. Reaps abandoned tickets first so their slots are
    /// not reported as in flight.
    pub fn stats(&self) -> Result<abi::rt_engine_stats, EngineError> {
        self.reap_abandoned();
        let mut out = abi::rt_engine_stats::default();
        let mut err = abi::rt_error::default();
        // SAFETY: live engine; valid out-pointers.
        let status = unsafe { abi::rt_engine_stats_get(self.ptr.as_ptr(), &mut out, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Submit `plan`, await its completion without blocking the runtime, and
    /// collect the result. Cancellation-safe: dropping the future after
    /// submit leaves the ticket to be reaped by a later `run()`/`stats()`.
    pub async fn run(&self, plan: &StepPlan) -> Result<StepOutput, EngineError> {
        self.run_with_embeds(plan, &[]).await
    }

    /// Submit `plan` while pinning `embeds` on the engine only for the
    /// duration of the in-flight step (premature `free_embeds` returns `RT_BUSY`).
    pub async fn run_with_embeds(&self, plan: &StepPlan, embeds: &[abi::rt_embed_ref]) -> Result<StepOutput, EngineError> {
        let shape = PlanShape::of(plan, self.vocab_size)?;

        // (1)+(2) Reap abandoned tickets and submit, waiting on RT_BUSY.
        let ticket = loop {
            // Register for wakeups *before* re-checking, so a slot freed
            // between the check and the await is not missed.
            let notified = self.completions.progress.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            self.reap_abandoned();
            match self.try_submit_with_embeds(plan, embeds)? {
                Some(ticket) => break ticket,
                None => notified.await,
            }
        };

        // From here until a successful collect, dropping this future must
        // hand the ticket to the abandoned list.
        let mut guard = InFlight { engine: self, ticket, cap: shape.cap, armed: true };

        // (3) Register interest unless the completion already arrived.
        let rx = {
            let mut slots = lock(&self.completions.slots);
            match slots.remove(&ticket) {
                Some(Slot::Done) => None,
                _ => {
                    let (tx, rx) = oneshot::channel();
                    slots.insert(ticket, Slot::Waiting(tx));
                    Some(rx)
                }
            }
        };
        if let Some(rx) = rx {
            rx.await.map_err(|_| EngineError {
                status: abi::RT_SHUTDOWN,
                message: "completion channel closed before the step completed".into(),
            })?;
        }

        // (4) Collect. On failure the guard stays armed so the ticket is
        // retried (or dropped) by the reaper.
        let collected = self.collect_raw(ticket, &shape.cap)?;
        guard.armed = false;
        drop(guard);
        self.completions.progress.notify_one();

        if collected.status != abi::RT_OK {
            return Err(EngineError {
                status: collected.status,
                message: format!("step {} failed", collected.plan_id),
            });
        }
        if collected.plan_id != shape.plan_id {
            return Err(EngineError::internal(format!(
                "collected plan_id {} for submitted plan {}",
                collected.plan_id, shape.plan_id
            )));
        }
        split_output(collected, &shape.emit, self.vocab_size as usize).map_err(EngineError::internal)
    }

    /// `Ok(Some(ticket))`, `Ok(None)` on `RT_BUSY`, or the error.
    fn try_submit_with_embeds(&self, plan: &StepPlan, embeds: &[abi::rt_embed_ref]) -> Result<Option<u64>, EngineError> {
        let raw = plan.as_raw();
        let embed_count = u32::try_from(embeds.len()).map_err(|_| EngineError {
            status: abi::RT_INVALID_ARGUMENT,
            message: "too many embeds".into(),
        })?;
        let mut ticket = 0u64;
        let mut err = abi::rt_error::default();
        let status = unsafe {
            if embed_count == 0 {
                abi::rt_submit(self.ptr.as_ptr(), &raw, &mut ticket, &mut err)
            } else {
                abi::rt_submit_with_embeds(
                    self.ptr.as_ptr(),
                    &raw,
                    embeds.as_ptr(),
                    embed_count,
                    &mut ticket,
                    &mut err,
                )
            }
        };
        match status {
            abi::RT_OK => Ok(Some(ticket)),
            abi::RT_BUSY => Ok(None),
            _ => Err(EngineError::from_ffi(status, &err)),
        }
    }

    /// `rt_collect` into freshly sized buffers. `Err` carries the C status
    /// (e.g. `RT_NOT_READY`).
    fn collect_raw(&self, ticket: u64, cap: &Capacity) -> Result<Collected, EngineError> {
        let seq_capacity = u32::try_from(cap.seqs)
            .map_err(|_| EngineError::internal("sequence capacity exceeds u32"))?;
        let token_capacity = u32::try_from(cap.tokens)
            .map_err(|_| EngineError::internal("token capacity exceeds u32"))?;
        let mut seqs = vec![abi::rt_seq_result::default(); cap.seqs];
        let mut tokens = vec![0u32; cap.tokens];
        let mut logits = vec![0f32; cap.logits];
        let mut out = abi::rt_step_result {
            plan_id: 0,
            status: abi::RT_OK,
            seq_count: 0,
            seqs: seqs.as_mut_ptr(),
            seq_capacity,
            token_capacity,
            tokens: tokens.as_mut_ptr(),
            token_count: 0,
            reserved: 0,
            logits: if cap.logits == 0 { std::ptr::null_mut() } else { logits.as_mut_ptr() },
            logits_capacity: cap.logits as u64,
            logits_count: 0,
            encode_ns: 0,
            gpu_ns: 0,
            receipt_sha256: [0u8; 32],
        };
        let mut err = abi::rt_error::default();
        // SAFETY: every buffer pointer in `out` points into a live Vec with
        // at least the advertised capacity; the Vecs are not touched until the
        // call returns. `out` and `err` are valid out-pointers.
        let status = unsafe { abi::rt_collect(self.ptr.as_ptr(), ticket, &mut out, &mut err) };
        check(status, &err)?;
        if out.seq_count as usize > cap.seqs
            || out.token_count as usize > cap.tokens
            || out.logits_count > cap.logits as u64
        {
            return Err(EngineError::internal(format!(
                "rt_collect reported counts (seqs {}, tokens {}, logits {}) above capacity {:?}",
                out.seq_count, out.token_count, out.logits_count, cap
            )));
        }
        seqs.truncate(out.seq_count as usize);
        tokens.truncate(out.token_count as usize);
        logits.truncate(out.logits_count as usize);
        Ok(Collected {
            plan_id: out.plan_id,
            status: out.status,
            seqs,
            tokens,
            logits,
            encode_ns: out.encode_ns,
            gpu_ns: out.gpu_ns,
            receipt: out.receipt_sha256,
        })
    }

    /// Collect and discard abandoned tickets whose completion has been
    /// signalled (`Slot::Done`); others are kept for a later call.
    ///
    /// Only `Done` tickets are collected because the C engine marks a ticket
    /// complete *before* invoking the callback (outside its mutex): collecting
    /// earlier could succeed and then let the late callback leave a `Done`
    /// marker that nobody removes. Once `Done` is present the callback has
    /// run, so removing the marker here is final. The outcome of the collect
    /// is discarded; anything but `RT_NOT_READY` (impossible after `Done`)
    /// drops the ticket.
    fn reap_abandoned(&self) {
        let pending = std::mem::take(&mut *lock(&self.abandoned));
        if pending.is_empty() {
            return;
        }
        let mut keep = Vec::new();
        let mut freed = 0usize;
        for a in pending {
            let signalled = {
                let mut slots = lock(&self.completions.slots);
                if matches!(slots.get(&a.ticket), Some(Slot::Done)) {
                    slots.remove(&a.ticket);
                    true
                } else {
                    false
                }
            };
            if !signalled {
                keep.push(a);
                continue;
            }
            match self.collect_raw(a.ticket, &a.cap) {
                Err(e) if e.status == abi::RT_NOT_READY => {
                    // Defensive: restore the marker and retry later.
                    lock(&self.completions.slots).insert(a.ticket, Slot::Done);
                    keep.push(a);
                }
                _ => freed += 1,
            }
        }
        if !keep.is_empty() {
            lock(&self.abandoned).extend(keep);
        }
        for _ in 0..freed {
            self.completions.progress.notify_one();
        }
    }

    /// Allocate `n` device pages. `n == 0` is an `Ok` no-op.
    pub fn alloc_pages(&self, n: u32) -> Result<Vec<abi::rt_page_ref>, EngineError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![abi::rt_page_ref::default(); n as usize];
        let mut err = abi::rt_error::default();
        // SAFETY: `out` has room for `n` refs; live engine; valid err.
        let status = unsafe { abi::rt_page_alloc(self.ptr.as_ptr(), n, out.as_mut_ptr(), &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Free device pages. An empty slice is an `Ok` no-op.
    pub fn free_pages(&self, pages: &[abi::rt_page_ref]) -> Result<(), EngineError> {
        if pages.is_empty() {
            return Ok(());
        }
        let count = u32::try_from(pages.len()).map_err(|_| EngineError {
            status: abi::RT_INVALID_ARGUMENT,
            message: "too many pages".into(),
        })?;
        let mut err = abi::rt_error::default();
        // SAFETY: `pages` is a valid slice of `count` refs; live engine.
        let status = unsafe { abi::rt_page_free(self.ptr.as_ptr(), pages.as_ptr(), count, &mut err) };
        check(status, &err)
    }

    /// Copy page contents (copy-on-write support).
    pub fn copy_page(&self, src: abi::rt_page_ref, dst: abi::rt_page_ref) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        // SAFETY: refs are passed by value; live engine; valid err.
        let status = unsafe { abi::rt_page_copy(self.ptr.as_ptr(), src, dst, &mut err) };
        check(status, &err)
    }

    /// Move a device page to a host slot; the device ref becomes stale.
    pub fn spill_page(&self, page: abi::rt_page_ref) -> Result<abi::rt_host_ref, EngineError> {
        let mut out = abi::rt_host_ref::default();
        let mut err = abi::rt_error::default();
        // SAFETY: valid out-pointers; live engine.
        let status = unsafe { abi::rt_page_spill(self.ptr.as_ptr(), page, &mut out, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Move a host slot back to a fresh device page; the host ref becomes stale.
    pub fn restore_page(&self, host: abi::rt_host_ref) -> Result<abi::rt_page_ref, EngineError> {
        let mut out = abi::rt_page_ref::default();
        let mut err = abi::rt_error::default();
        // SAFETY: valid out-pointers; live engine.
        let status = unsafe { abi::rt_page_restore(self.ptr.as_ptr(), host, &mut out, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Allocate `n` recurrent-state snapshot slots. `n == 0` is an `Ok` no-op.
    pub fn alloc_snapshots(&self, n: u32) -> Result<Vec<abi::rt_snapshot_ref>, EngineError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![abi::rt_snapshot_ref::default(); n as usize];
        let mut err = abi::rt_error::default();
        // SAFETY: `out` has room for `n` refs; live engine; valid err.
        let status = unsafe { abi::rt_snapshot_alloc(self.ptr.as_ptr(), n, out.as_mut_ptr(), &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Free snapshot slots. An empty slice is an `Ok` no-op.
    pub fn free_snapshots(&self, snaps: &[abi::rt_snapshot_ref]) -> Result<(), EngineError> {
        if snaps.is_empty() {
            return Ok(());
        }
        let count = u32::try_from(snaps.len()).map_err(|_| EngineError {
            status: abi::RT_INVALID_ARGUMENT,
            message: "too many snapshots".into(),
        })?;
        let mut err = abi::rt_error::default();
        // SAFETY: `snaps` is a valid slice of `count` refs; live engine.
        let status = unsafe { abi::rt_snapshot_free(self.ptr.as_ptr(), snaps.as_ptr(), count, &mut err) };
        check(status, &err)
    }

    /// The page's KV slots (one per KV-owning attention layer, model order).
    pub fn kv_slots(&self) -> Result<Vec<abi::rt_kv_slot_desc>, EngineError> {
        // SAFETY: live engine.
        let n = unsafe { abi::rt_kv_slot_count(self.ptr.as_ptr()) };
        let mut out = Vec::with_capacity(n as usize);
        for i in 0..n {
            let mut d = abi::rt_kv_slot_desc::default();
            let mut err = abi::rt_error::default();
            // SAFETY: valid out-pointers; live engine.
            let status = unsafe { abi::rt_kv_slot_get(self.ptr.as_ptr(), i, &mut d, &mut err) };
            check(status, &err)?;
            out.push(d);
        }
        Ok(out)
    }

    /// Bytes per element of a `RT_DTYPE_*` (F32 4, BF16/F16 2).
    pub fn dtype_size(dtype: u32) -> u64 {
        match dtype {
            abi::RT_DTYPE_BF16 | abi::RT_DTYPE_F16 => 2,
            _ => 4,
        }
    }

    /// Element dtype of the pool's KV pages (`caps.page_dtype`).
    pub fn page_dtype(&self) -> u32 {
        self.caps.page_dtype
    }

    /// Element dtype of the pool's recurrent-state snapshots (`caps.snapshot_dtype`).
    pub fn snapshot_dtype(&self) -> u32 {
        self.caps.snapshot_dtype
    }

    /// Elements (one f32 each at the `read_page`/`write_page` boundary) in one page.
    pub fn page_floats(&self) -> usize {
        (self.caps.page_bytes / Self::dtype_size(self.caps.page_dtype)) as usize
    }

    /// Elements in one recurrent snapshot.
    pub fn snapshot_floats(&self) -> usize {
        (self.caps.snapshot_bytes / Self::dtype_size(self.caps.snapshot_dtype)) as usize
    }

    /// Copy one unpinned page out (engine float layout, `caps.page_bytes`).
    pub fn read_page(&self, page: abi::rt_page_ref) -> Result<Vec<f32>, EngineError> {
        let mut out = vec![0.0f32; self.page_floats()];
        let mut err = abi::rt_error::default();
        // SAFETY: `out` holds exactly `len` floats; live engine.
        let status = unsafe { abi::rt_page_read(self.ptr.as_ptr(), page, out.as_mut_ptr(), out.len() as u64, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Overwrite one unpinned page. `data.len()` must equal [`page_floats`](Self::page_floats).
    pub fn write_page(&self, page: abi::rt_page_ref, data: &[f32]) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        // SAFETY: `data` is a valid slice of `len` floats; live engine.
        let status = unsafe { abi::rt_page_write(self.ptr.as_ptr(), page, data.as_ptr(), data.len() as u64, &mut err) };
        check(status, &err)
    }

    /// Copy one unpinned snapshot out (`caps.snapshot_bytes`).
    pub fn read_snapshot(&self, snap: abi::rt_snapshot_ref) -> Result<Vec<f32>, EngineError> {
        let mut out = vec![0.0f32; self.snapshot_floats()];
        let mut err = abi::rt_error::default();
        // SAFETY: `out` holds exactly `len` floats; live engine.
        let status =
            unsafe { abi::rt_snapshot_read(self.ptr.as_ptr(), snap, out.as_mut_ptr(), out.len() as u64, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Native-dtype copy of one page out (`caps.page_bytes` bytes, no conversion).
    pub fn read_page_raw(&self, page: abi::rt_page_ref) -> Result<Vec<u8>, EngineError> {
        let mut out = vec![0u8; self.caps.page_bytes as usize];
        let mut err = abi::rt_error::default();
        // SAFETY: `out` holds exactly `len` bytes; live engine.
        let status = unsafe { abi::rt_page_read_raw(self.ptr.as_ptr(), page, out.as_mut_ptr(), out.len() as u64, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Native-dtype overwrite of one unpinned page (`data.len() == caps.page_bytes`).
    pub fn write_page_raw(&self, page: abi::rt_page_ref, data: &[u8]) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        // SAFETY: `data` is a valid slice of `len` bytes; live engine.
        let status = unsafe { abi::rt_page_write_raw(self.ptr.as_ptr(), page, data.as_ptr(), data.len() as u64, &mut err) };
        check(status, &err)
    }

    /// Native-dtype copy of one snapshot out (`caps.snapshot_bytes` bytes).
    pub fn read_snapshot_raw(&self, snap: abi::rt_snapshot_ref) -> Result<Vec<u8>, EngineError> {
        let mut out = vec![0u8; self.caps.snapshot_bytes as usize];
        let mut err = abi::rt_error::default();
        // SAFETY: `out` holds exactly `len` bytes; live engine.
        let status = unsafe { abi::rt_snapshot_read_raw(self.ptr.as_ptr(), snap, out.as_mut_ptr(), out.len() as u64, &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Native-dtype overwrite of one unpinned snapshot (`data.len() == caps.snapshot_bytes`).
    pub fn write_snapshot_raw(&self, snap: abi::rt_snapshot_ref, data: &[u8]) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        // SAFETY: `data` is a valid slice of `len` bytes; live engine.
        let status = unsafe { abi::rt_snapshot_write_raw(self.ptr.as_ptr(), snap, data.as_ptr(), data.len() as u64, &mut err) };
        check(status, &err)
    }

    /// Overwrite one unpinned snapshot. `data.len()` must equal [`snapshot_floats`](Self::snapshot_floats).
    pub fn write_snapshot(&self, snap: abi::rt_snapshot_ref, data: &[f32]) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        // SAFETY: `data` is a valid slice of `len` floats; live engine.
        let status =
            unsafe { abi::rt_snapshot_write(self.ptr.as_ptr(), snap, data.as_ptr(), data.len() as u64, &mut err) };
        check(status, &err)
    }

    /// Initialize or resize the GPU-resident `rt_embed_ref` pool.
    pub fn init_embed_pool(&self, slot_count: u32, max_rows: u32) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        let status = unsafe { abi::rt_embed_pool_init(self.ptr.as_ptr(), slot_count, max_rows, &mut err) };
        check(status, &err)
    }

    /// Allocate `n` GPU-resident embedding slots.
    pub fn alloc_embeds(&self, n: u32) -> Result<Vec<abi::rt_embed_ref>, EngineError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![abi::rt_embed_ref::default(); n as usize];
        let mut err = abi::rt_error::default();
        let status = unsafe { abi::rt_embed_alloc(self.ptr.as_ptr(), n, out.as_mut_ptr(), &mut err) };
        check(status, &err)?;
        Ok(out)
    }

    /// Free GPU-resident embedding slots. Returns `RT_BUSY` if any ref is pinned.
    pub fn free_embeds(&self, embeds: &[abi::rt_embed_ref]) -> Result<(), EngineError> {
        if embeds.is_empty() {
            return Ok(());
        }
        let count = u32::try_from(embeds.len()).map_err(|_| EngineError {
            status: abi::RT_INVALID_ARGUMENT,
            message: "too many embeds".into(),
        })?;
        let mut err = abi::rt_error::default();
        let status = unsafe { abi::rt_embed_free(self.ptr.as_ptr(), embeds.as_ptr(), count, &mut err) };
        check(status, &err)
    }

    /// Write `[rows, hidden_size]` float32 embeddings once into an unpinned slot.
    pub fn write_embed(&self, embed: abi::rt_embed_ref, rows: u32, data: &[f32]) -> Result<(), EngineError> {
        let mut err = abi::rt_error::default();
        let status = unsafe {
            abi::rt_embed_write(self.ptr.as_ptr(), embed, rows, data.as_ptr(), data.len() as u64, &mut err)
        };
        check(status, &err)
    }

    /// Read `[rows, hidden_size]` float32 embeddings from an unpinned slot.
    pub fn read_embed(&self, embed: abi::rt_embed_ref, rows: u32, hidden_size: u32) -> Result<Vec<f32>, EngineError> {
        let len = (rows as usize) * (hidden_size as usize);
        let mut out = vec![0.0f32; len];
        let mut err = abi::rt_error::default();
        let status = unsafe {
            abi::rt_embed_read(self.ptr.as_ptr(), embed, rows, out.as_mut_ptr(), out.len() as u64, &mut err)
        };
        check(status, &err)?;
        Ok(out)
    }

    /// Query `(slot_count, max_rows, free_count, pinned_count)` of the embed pool.
    pub fn embed_stats(&self) -> Result<(u32, u32, u32, u32), EngineError> {
        let (mut slots, mut max_rows, mut free, mut pinned) = (0, 0, 0, 0);
        let mut err = abi::rt_error::default();
        let status = unsafe {
            abi::rt_embed_stats_get(self.ptr.as_ptr(), &mut slots, &mut max_rows, &mut free, &mut pinned, &mut err)
        };
        check(status, &err)?;
        Ok((slots, max_rows, free, pinned))
    }
}

impl Drop for Engine {
    /// Order matters: `rt_engine_destroy` drains in-flight work and joins the
    /// completion thread, and callbacks may still fire *during* it. Only once
    /// it has returned can no callback observe `ctx`, so only then is the
    /// callback's strong count released. Reversing the order could free
    /// `Completions` while the completion thread still dereferences it.
    /// (No `run()` future can be alive here: each borrows `&Engine`.)
    fn drop(&mut self) {
        // SAFETY: `ptr` came from a successful `rt_engine_create` and is
        // destroyed exactly once, here.
        unsafe { abi::rt_engine_destroy(self.ptr.as_ptr()) };
        // SAFETY: `ctx` is the pointer from `Arc::into_raw` in `create`; the
        // engine that used it is destroyed, so this is the last use and the
        // count is released exactly once. `self.completions` holds a separate
        // strong count and is dropped normally afterwards.
        unsafe { drop(Arc::from_raw(self.ctx)) };
    }
}

/// Armed between a successful submit and a successful collect. On drop
/// (cancellation or collect error) the ticket goes to the abandoned list.
struct InFlight<'a> {
    engine: &'a Engine,
    ticket: u64,
    cap: Capacity,
    armed: bool,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        {
            // Leave the slot so that it reads `Done` exactly when the
            // completion has been signalled (the reaper's precondition):
            // - `Waiting`: not signalled yet; drop our sender, and the
            //   callback will insert `Done` when it fires.
            // - absent: the callback already removed our `Waiting` and sent
            //   (or `run` consumed `Done` before a failed collect); mark `Done`.
            // - `Done`: keep it.
            let mut slots = lock(&self.engine.completions.slots);
            match slots.get(&self.ticket) {
                Some(Slot::Waiting(_)) => {
                    slots.remove(&self.ticket);
                }
                None => {
                    slots.insert(self.ticket, Slot::Done);
                }
                Some(Slot::Done) => {}
            }
        }
        lock(&self.engine.abandoned).push(Abandoned { ticket: self.ticket, cap: self.cap });
        // Wake a task blocked on RT_BUSY so it can reap this ticket.
        self.engine.completions.progress.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(seq_id: u64, token_offset: u32, token_count: u32) -> abi::rt_seq_result {
        abi::rt_seq_result {
            seq_id,
            token_offset,
            token_count,
            accepted_drafts: token_count.saturating_sub(1),
            status: abi::RT_OK,
            snapshot_out: abi::rt_snapshot_ref { index: seq_id as u32, generation: 1 },
        }
    }

    fn collected(seqs: Vec<abi::rt_seq_result>, tokens: Vec<u32>, logits: Vec<f32>) -> Collected {
        Collected {
            plan_id: 7,
            status: abi::RT_OK,
            seqs,
            tokens,
            logits,
            encode_ns: 1,
            gpu_ns: 2,
            receipt: [0xAB; 32],
        }
    }

    #[test]
    fn splits_tokens_and_logits_in_plan_order() {
        let vocab = 3;
        // Plan order: 10 (emits), 11 (no logits), 12 (emits).
        let emit = [(10u64, true), (11, false), (12, true)];
        let c = collected(
            vec![seq(10, 0, 1), seq(11, 1, 3), seq(12, 4, 1)],
            vec![5, 6, 7, 8, 9],
            vec![0.0, 0.1, 0.2, 1.0, 1.1, 1.2],
        );
        let out = split_output(c, &emit, vocab).unwrap();
        assert_eq!(out.plan_id, 7);
        assert_eq!(out.receipt, [0xAB; 32]);
        assert_eq!(out.seqs.len(), 3);
        assert_eq!(out.seqs[0].tokens, vec![5]);
        assert_eq!(out.seqs[0].logits, Some(vec![0.0, 0.1, 0.2]));
        assert_eq!(out.seqs[1].tokens, vec![6, 7, 8]);
        assert_eq!(out.seqs[1].accepted_drafts, 2);
        assert_eq!(out.seqs[1].logits, None);
        assert_eq!(out.seqs[2].tokens, vec![9]);
        assert_eq!(out.seqs[2].logits, Some(vec![1.0, 1.1, 1.2]));
    }

    #[test]
    fn logits_rows_follow_plan_order_not_result_order() {
        let emit = [(1u64, true), (2, true)];
        // Results arrive in reverse order.
        let c = collected(vec![seq(2, 1, 1), seq(1, 0, 1)], vec![40, 41], vec![1.0, 2.0]);
        let out = split_output(c, &emit, 1).unwrap();
        assert_eq!(out.seqs[0].seq_id, 2);
        assert_eq!(out.seqs[0].logits, Some(vec![2.0]));
        assert_eq!(out.seqs[1].logits, Some(vec![1.0]));
    }

    #[test]
    fn rejects_out_of_range_tokens() {
        let c = collected(vec![seq(1, 1, 2)], vec![1, 2], vec![]);
        assert!(split_output(c, &[(1, false)], 4).is_err());
    }

    #[test]
    fn rejects_wrong_logits_length() {
        let c = collected(vec![seq(1, 0, 1)], vec![1], vec![0.0; 3]);
        assert!(split_output(c, &[(1, true)], 4).is_err());
    }

    #[test]
    fn rejects_unknown_seq_id() {
        let c = collected(vec![seq(99, 0, 1)], vec![1], vec![]);
        assert!(split_output(c, &[(1, false)], 4).is_err());
    }

    #[test]
    fn rejects_duplicate_plan_seq_id() {
        let c = collected(vec![seq(1, 0, 1)], vec![1], vec![]);
        assert!(split_output(c, &[(1, false), (1, false)], 4).is_err());
    }

    #[test]
    fn error_from_ffi_prefers_return_status_then_err_status() {
        let mut err = abi::rt_error::default();
        let e = EngineError::from_ffi(abi::RT_BUSY, &err);
        assert_eq!(e.status, abi::RT_BUSY);
        assert_eq!(e.message, "RT_BUSY");
        err.status = abi::RT_UNSUPPORTED;
        for (i, b) in b"no mlx".iter().enumerate() {
            err.message[i] = *b as std::ffi::c_char;
        }
        let e = EngineError::from_ffi(abi::RT_OK, &err);
        assert_eq!(e.status, abi::RT_UNSUPPORTED);
        assert_eq!(e.message, "no mlx");
        assert!(e.to_string().contains("RT_UNSUPPORTED"));
        let e = EngineError::from_ffi(abi::RT_OK, &abi::rt_error::default());
        assert_eq!(e.status, abi::RT_INTERNAL);
    }

    #[test]
    fn callback_before_registration_leaves_done() {
        let c = Completions::new();
        c.complete(5);
        assert!(matches!(lock(&c.slots).get(&5), Some(Slot::Done)));
        let (tx, mut rx) = oneshot::channel();
        lock(&c.slots).insert(6, Slot::Waiting(tx));
        c.complete(6);
        assert!(lock(&c.slots).get(&6).is_none());
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn executor_kind_maps_to_abi() {
        assert_eq!(ExecutorKind::Reference.raw(), abi::RT_EXECUTOR_REFERENCE);
        assert_eq!(ExecutorKind::Mlx.raw(), abi::RT_EXECUTOR_MLX);
    }
}
