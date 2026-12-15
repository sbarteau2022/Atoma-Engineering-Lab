//! The trace file of one agent run, and the three ordinary loop detectors.
//!
//! Provenance: written in this repository (packet P7-02, ONE_MIND.md §8.4.3).
//! No source file is carried.
//!
//! One file per run of [`crate::agent::run_loop`]. It is append-only and
//! chained the way a receipt log is: each step's digest is SHA-256 of its
//! canonical bytes, the first step's `prev` is all zero, and each later
//! `prev` is the digest before it. There is no secret key. The chain detects
//! an edit, a truncation or a reordering relative to the head the caller
//! holds, and nothing more.
//!
//! # The file, `om-harness-trace` version 1
//!
//! ```text
//! trace = "om-harness-trace" (16 bytes)  version:u16 (=1)  frame*
//! frame = body_len:u32 (<= 4096)  body  digest:32
//! ```
//!
//! `body` is [`om_ir::trace::TraceStep::encode`] (step encoding version 2;
//! version 1 steps are refused by name) and `digest` is SHA-256 of `body`.
//! The head is the last frame's digest, or 32 zero bytes when the file has no
//! frame. A body carries the plan digest (run identity), the tool-call digest,
//! the arguments digest, the outcome class, the output digest of a call that
//! ran, the receipt digest and the regulator receipt head if one is attached.
//! It carries no prompt text.
//!
//! The file is written only while one is attached on this thread
//! ([`attached`]). `run_loop` does not take a path: its existing callers are
//! unchanged, and a run with nothing attached writes nothing. [`attached`]
//! holds an exclusive advisory lock on the file for the duration of the
//! attachment, so a second writer on the same path is refused. A later attach
//! whose plan digest matches the file's and that verifies against the head the
//! caller holds appends the next steps. The earlier bytes are not rewritten.
//!
//! # The detectors
//!
//! Plain functions of a verified trace, the comparison arms of batch D-B (a):
//!
//! - [`repeated_tool_call`]: the same tool-call digest and arguments digest
//!   within a window;
//! - [`equal_consecutive_outcomes`]: equal outcome digests on two neighbouring
//!   steps;
//! - [`stopped_falling`]: a caller-supplied scalar that stopped falling.
//!
//! The window length and the scalar series are required arguments. Neither
//! has a default.
//!
//! **Withdrawal on [`stopped_falling`]:** no scalar recorded in a `LoopLog`
//! turn receipt or a `TraceStep` fits [`stopped_falling`]. `run_loop` does
//! not attach `om-regulator` (`regulator` is always `None`, so no free-energy
//! series is recorded), `tokens_total` differences are constant or grow with
//! context rather than falling on non-looping runs, `idle_turns` is `0` on
//! every non-truncated tool-calling turn, and `request_len` and
//! `tool_calls_total` are non-decreasing. Until a regulator (or another source
//! of a progress scalar that falls when advancing and stops falling when
//! looping) is attached and recorded, the claim that [`stopped_falling`] acts
//! as an ordinary loop detector on recorded `run_loop` runs is withdrawn; only
//! [`repeated_tool_call`] and [`equal_consecutive_outcomes`] fire from
//! recorded trace data alone.

use crate::agent::log::LoopLog;
use crate::digest::sha256;
use crate::receipt::MAX_BODY_BYTES;
use om_ir::harness::Digest32;
use om_ir::harness_loop::{Disposition, EntryKind};
use om_ir::trace::{OutcomeClass, TraceStep};
use om_ir::OmError;
use std::cell::RefCell;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};

/// First bytes of a trace file.
pub const TRACE_MAGIC: &[u8; 16] = b"om-harness-trace";
/// The trace file version this build writes and reads.
pub const TRACE_VERSION: u16 = 1;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.trace: {what} ({detail})"))
}

fn refuse_step(step: usize, what: &str, detail: impl std::fmt::Display) -> OmError {
    refuse(what, format!("step={step}, {detail}"))
}

/// One verified step: the body and the SHA-256 of its encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    body: TraceStep,
    digest: Digest32,
}

impl Step {
    /// The step body.
    pub fn body(&self) -> &TraceStep {
        &self.body
    }

    /// SHA-256 of the body's canonical encoding.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }

    pub fn seq(&self) -> u64 {
        self.body.seq
    }

    pub fn prev(&self) -> Digest32 {
        self.body.prev
    }

    /// Digest of the loop plan (run identity), as recorded in `Open`.
    pub fn plan(&self) -> Digest32 {
        self.body.plan
    }

    pub fn tool_call(&self) -> Digest32 {
        self.body.tool_call
    }

    pub fn arguments(&self) -> Digest32 {
        self.body.arguments
    }

    pub fn outcome(&self) -> OutcomeClass {
        self.body.outcome
    }

    /// Digest of the bytes the executor returned, for a call an executor ran.
    pub fn output(&self) -> Option<Digest32> {
        self.body.output
    }

    pub fn receipt(&self) -> Digest32 {
        self.body.receipt
    }

    /// The regulator receipt head attached to this step, if one was.
    pub fn regulator(&self) -> Option<Digest32> {
        self.body.regulator
    }
}

/// A trace whose chain has been checked. Obtained only from
/// [`decode_verified`] or [`read_verified`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    steps: Vec<Step>,
}

impl Trace {
    /// The steps, in chain order.
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The digest of the last step, or all zero when the trace has none.
    pub fn head(&self) -> Digest32 {
        self.steps.last().map_or(Digest32::ZERO, |s| s.digest)
    }

    /// The plan digest shared by every step, or `None` when the trace has no
    /// step.
    pub fn plan(&self) -> Option<Digest32> {
        self.steps.first().map(|s| s.body.plan)
    }
}

struct OpenFile {
    path: PathBuf,
    file: File,
    /// Digest of the last step written, or zero when none has been.
    prev: Digest32,
    /// Sequence number of the next step.
    next_seq: u64,
    /// Digest of the loop plan this attachment is bound to.
    plan: Digest32,
}

impl Drop for OpenFile {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

thread_local! {
    static OPEN: RefCell<Option<OpenFile>> = const { RefCell::new(None) };
}

/// Drops the thread's attachment, including when the run panics.
struct Detach;

impl Drop for Detach {
    fn drop(&mut self) {
        OPEN.with(|slot| *slot.borrow_mut() = None);
    }
}

/// Attaches `path` as the trace file of [`crate::agent::run_loop`] on this
/// thread for the duration of `run`, and returns what `run` returned together
/// with the file's head.
///
/// `held` is the head the caller holds for this file: all zero for a run
/// that starts a file, the head the last attachment returned for a run that
/// resumes one. `plan` is the digest of the loop plan (`sha256(&plan.encode())`,
/// which `Open` records). The file is created if it is missing, and then
/// `held` must be zero. If the file exists its chain must verify, end at
/// `held`, and (when it already has steps) carry the same `plan` digest; the
/// run appends to that chain and the earlier bytes stay as they were. A file
/// cut at a frame boundary still chains, and is refused here because its
/// head is not the one held. An exclusive advisory lock is held on the file
/// for the duration of the attachment, so a second writer on the same file
/// is refused naming the path. On any refusal `run` is not called. A second
/// attachment on the same thread is refused.
pub fn attached<R>(
    path: &Path,
    held: Digest32,
    plan: Digest32,
    run: impl FnOnce() -> R,
) -> Result<(R, Digest32), OmError> {
    install(path, held, plan)?;
    let _detach = Detach;
    let value = run();
    let head = head_now()?;
    let bytes = fs::read(path).map_err(|e| {
        refuse(
            "cannot read the trace file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let trace = decode_chain(&bytes)?;
    if let Some(file_plan) = trace.plan() {
        if file_plan != plan {
            return Err(refuse_step(
                0,
                "the trace file belongs to another plan",
                format!(
                    "path={}, file_plan={file_plan}, attach_plan={plan}",
                    path.display()
                ),
            ));
        }
    }
    if trace.head() != head {
        return Err(refuse_step(
            trace.len().saturating_sub(1),
            "the trace file's head is not the head just written",
            format!(
                "path={}, found_head={}, written_head={head}",
                path.display(),
                trace.head()
            ),
        ));
    }
    Ok((value, head))
}

fn install(path: &Path, held: Digest32, plan: Digest32) -> Result<(), OmError> {
    let busy = OPEN.with(|slot| slot.borrow().is_some());
    if busy {
        return Err(refuse(
            "a trace file is already attached on this thread",
            format!("path={}", path.display()),
        ));
    }
    let open = open_file(path, held, plan)?;
    OPEN.with(|slot| *slot.borrow_mut() = Some(open));
    Ok(())
}

fn open_file(path: &Path, held: Digest32, plan: Digest32) -> Result<OpenFile, OmError> {
    if plan == Digest32::ZERO {
        return Err(refuse(
            "the plan digest is all zero",
            format!("path={}", path.display()),
        ));
    }
    let io = |what: &str, e: std::io::Error| {
        refuse(what, format!("path={}, error=\"{e}\"", path.display()))
    };
    let lock = |file: &File| match file.try_lock() {
        Ok(()) => Ok(()),
        Err(TryLockError::WouldBlock) => Err(refuse(
            "the trace file is already attached by another writer",
            format!("path={}", path.display()),
        )),
        Err(TryLockError::Error(e)) => Err(io("cannot lock the trace file", e)),
    };
    if path.exists() {
        let file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| io("cannot open the trace file", e))?;
        lock(&file)?;
        let bytes = fs::read(path).map_err(|e| io("cannot read the trace file", e))?;
        let trace = decode_verified(&bytes, held)?;
        if let Some(file_plan) = trace.plan() {
            if file_plan != plan {
                return Err(refuse(
                    "the trace file belongs to another plan",
                    format!(
                        "path={}, file_plan={file_plan}, attach_plan={plan}",
                        path.display()
                    ),
                ));
            }
        }
        return Ok(OpenFile {
            path: path.to_path_buf(),
            file,
            prev: trace.head(),
            next_seq: trace.len() as u64,
            plan,
        });
    }
    if held != Digest32::ZERO {
        return Err(refuse(
            "the caller holds a head and the trace file is missing",
            format!("path={}, held_head={held}", path.display()),
        ));
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io("cannot create the trace file", e))?;
    lock(&file)?;
    file.write_all(&header_bytes())
        .and_then(|()| file.sync_data())
        .map_err(|e| io("cannot write the trace file", e))?;
    Ok(OpenFile {
        path: path.to_path_buf(),
        file,
        prev: Digest32::ZERO,
        next_seq: 0,
        plan,
    })
}

fn header_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(TRACE_MAGIC);
    out.extend_from_slice(&TRACE_VERSION.to_le_bytes());
    out
}

fn head_now() -> Result<Digest32, OmError> {
    OPEN.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|open| open.prev)
            .ok_or_else(|| refuse("the trace attachment is gone", "attached=none"))
    })
}

/// Appends one step per call of the turn receipt at `index`.
///
/// Does nothing when no trace file is attached on this thread. The regulator
/// receipt head is recorded absent: this loop does not attach one.
pub(crate) fn record_turn(log: &LoopLog, index: usize) -> Result<(), OmError> {
    let Some(entry) = log.entries().get(index) else {
        return Err(refuse(
            "the turn receipt is not in the log",
            format!("index={index}, entries={}", log.len()),
        ));
    };
    let EntryKind::Turn(turn) = &entry.body().kind else {
        return Err(refuse(
            "the recorded entry is not a turn receipt",
            format!("index={index}"),
        ));
    };
    let receipt = entry.digest();
    OPEN.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(open) = guard.as_mut() else {
            return Ok(());
        };
        let Some(first) = log.entries().first() else {
            return Err(refuse(
                "the loop log has no Open entry",
                format!("index={index}"),
            ));
        };
        let EntryKind::Open { plan, .. } = &first.body().kind else {
            return Err(refuse(
                "the loop log's first entry is not Open",
                format!("index={index}"),
            ));
        };
        let plan = *plan;
        if plan != open.plan {
            return Err(refuse(
                "the loop's plan digest differs from the attached trace's plan",
                format!(
                    "path={}, loop_plan={plan}, attached_plan={}",
                    open.path.display(),
                    open.plan
                ),
            ));
        }
        for call in &turn.calls {
            let step = TraceStep {
                prev: open.prev,
                seq: open.next_seq,
                plan,
                tool_call: call.name,
                arguments: call.args,
                outcome: class_of(&call.disposition),
                output: match &call.disposition {
                    Disposition::Ran { output, .. } => Some(*output),
                    _ => None,
                },
                receipt,
                regulator: None,
            };
            write_step(open, &step)?;
        }
        Ok(())
    })
}

fn class_of(disposition: &Disposition) -> OutcomeClass {
    match disposition {
        Disposition::Refused(_) => OutcomeClass::Refused,
        Disposition::Gated { kind, .. } => OutcomeClass::Gated(*kind),
        Disposition::Ran { ended, .. } => OutcomeClass::Ran(*ended),
        Disposition::ExecutorFailed { .. } => OutcomeClass::ExecutorFailed,
        Disposition::Finished { .. } => OutcomeClass::Finished,
    }
}

fn write_step(open: &mut OpenFile, step: &TraceStep) -> Result<(), OmError> {
    let body = step.encode();
    if body.len() > MAX_BODY_BYTES {
        return Err(refuse_step(
            open.next_seq as usize,
            "a step body is longer than the limit",
            format!("len={}, max={MAX_BODY_BYTES}", body.len()),
        ));
    }
    let len = u32::try_from(body.len()).map_err(|_| {
        refuse_step(
            open.next_seq as usize,
            "a step body is longer than the limit",
            format!("len={}, max={MAX_BODY_BYTES}", body.len()),
        )
    })?;
    let digest = sha256(&body);
    let mut frame = Vec::with_capacity(body.len() + 36);
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(&body);
    frame.extend_from_slice(&digest.0);
    let io = |what: &str, e: std::io::Error| {
        refuse(what, format!("path={}, error=\"{e}\"", open.path.display()))
    };
    open.file
        .write_all(&frame)
        .map_err(|e| io("cannot append a trace step", e))?;
    open.file
        .sync_data()
        .map_err(|e| io("cannot sync the trace file", e))?;
    open.prev = digest;
    open.next_seq += 1;
    Ok(())
}

fn take_frame<'a>(
    bytes: &'a [u8],
    step: usize,
    from: usize,
    n: usize,
    field: &str,
) -> Result<&'a [u8], OmError> {
    from.checked_add(n)
        .and_then(|end| bytes.get(from..end))
        .ok_or_else(|| {
            refuse_step(
                step,
                "input ends inside a frame",
                format!(
                    "offset={from}, field={field}, needed={n}, available={}",
                    bytes.len().saturating_sub(from)
                ),
            )
        })
}

/// Reads the chain and checks every link. Does not check a caller-held head;
/// [`decode_verified`] does that.
fn decode_chain(bytes: &[u8]) -> Result<Trace, OmError> {
    let header = TRACE_MAGIC.len() + 2;
    if bytes.len() < header {
        let (offset, field) = if bytes.len() < TRACE_MAGIC.len() {
            (0, "kind tag")
        } else {
            (TRACE_MAGIC.len(), "version")
        };
        return Err(refuse_step(
            0,
            "input ends inside the header",
            format!("offset={offset}, field={field}, available={}", bytes.len()),
        ));
    }
    if bytes[..TRACE_MAGIC.len()] != TRACE_MAGIC[..] {
        return Err(refuse_step(
            0,
            "the input is not a trace",
            format!(
                "offset=0, expected={}",
                String::from_utf8_lossy(TRACE_MAGIC)
            ),
        ));
    }
    let version = u16::from_le_bytes([bytes[TRACE_MAGIC.len()], bytes[TRACE_MAGIC.len() + 1]]);
    if version != TRACE_VERSION {
        return Err(refuse_step(
            0,
            "unknown trace version",
            format!(
                "offset={}, version={version}, supported={TRACE_VERSION}",
                TRACE_MAGIC.len()
            ),
        ));
    }

    let mut steps: Vec<Step> = Vec::new();
    let mut pos = header;
    while pos < bytes.len() {
        let index = steps.len();
        let frame_at = pos;
        let len_bytes = take_frame(bytes, index, pos, 4, "body length")?;
        let body_len =
            u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
        if body_len > MAX_BODY_BYTES {
            return Err(refuse_step(
                index,
                "a step body is longer than the limit",
                format!("offset={frame_at}, len={body_len}, max={MAX_BODY_BYTES}"),
            ));
        }
        let body_at = pos + 4;
        let body_bytes = take_frame(bytes, index, body_at, body_len, "body")?;
        let digest_at = body_at + body_len;
        let stored = take_frame(bytes, index, digest_at, 32, "digest")?;
        let mut stored_digest = [0u8; 32];
        stored_digest.copy_from_slice(stored);
        let stored_digest = Digest32(stored_digest);
        let computed = sha256(body_bytes);
        if computed != stored_digest {
            return Err(refuse_step(
                index,
                "a step's digest is not the digest of its bytes",
                format!("offset={body_at}, stored={stored_digest}, computed={computed}"),
            ));
        }
        let body = TraceStep::decode(body_bytes, body_at).map_err(|cause| {
            refuse_step(
                index,
                "a step body is malformed",
                format!("cause=\"{cause}\""),
            )
        })?;
        let expected_prev = match steps.last() {
            None => Digest32::ZERO,
            Some(step) => step.digest,
        };
        if body.seq != index as u64 {
            return Err(refuse_step(
                index,
                "a step's sequence number is not its position",
                format!("seq={}", body.seq),
            ));
        }
        if body.prev != expected_prev {
            return Err(refuse_step(
                index,
                "a step does not link to the one before it",
                format!("prev={}, expected_prev={expected_prev}", body.prev),
            ));
        }
        if let Some(first) = steps.first() {
            if body.plan != first.body.plan {
                return Err(refuse_step(
                    index,
                    "a step's plan digest differs from the trace's plan",
                    format!("plan={}, expected_plan={}", body.plan, first.body.plan),
                ));
            }
        }
        steps.push(Step {
            body,
            digest: stored_digest,
        });
        pos = digest_at + 32;
    }
    Ok(Trace { steps })
}

/// Reads a trace back, and accepts it only if the chain verifies and the last
/// digest equals `expected_head`. Every refusal names the step index.
pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<Trace, OmError> {
    let trace = decode_chain(bytes)?;
    if trace.head() != expected_head {
        return Err(refuse_step(
            trace.len().saturating_sub(1),
            "the trace's head is not the head the caller holds",
            format!(
                "steps={}, found_head={}, expected_head={expected_head}",
                trace.len(),
                trace.head()
            ),
        ));
    }
    Ok(trace)
}

/// Reads a trace file and verifies it with [`decode_verified`].
pub fn read_verified(path: &Path, expected_head: Digest32) -> Result<Trace, OmError> {
    let bytes = fs::read(path).map_err(|e| {
        refuse(
            "cannot read the trace file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    decode_verified(&bytes, expected_head)
}

/// SHA-256 of the outcome class's canonical encoding followed, for a call an
/// executor ran, by the 32 bytes of the digest of what the executor returned.
/// Two calls that both exited 0 with different output have different outcome
/// digests.
pub fn outcome_digest(class: &OutcomeClass, output: Option<Digest32>) -> Digest32 {
    let mut bytes = class.encode();
    if let Some(digest) = output {
        bytes.extend_from_slice(&digest.0);
    }
    sha256(&bytes)
}

/// A repeated tool-call digest within a window.
///
/// `window` is how far back a match may sit, in steps. It is required and has
/// no default. A call is its tool-call digest together with its arguments
/// digest: the same tool with other arguments is another call. Step `i`
/// repeats when an earlier step `j` has the same tool-call digest and the
/// same arguments digest and the difference `i - j` is at least 1 and at most
/// `window`. The result is the smallest such `i`, or `None` when no step
/// repeats.
pub fn repeated_tool_call(trace: &Trace, window: u64) -> Option<u64> {
    let steps = trace.steps();
    for (i, step) in steps.iter().enumerate().skip(1) {
        let i = i as u64;
        let repeated = steps[..i as usize].iter().enumerate().any(|(j, earlier)| {
            i - j as u64 <= window
                && earlier.body.tool_call == step.body.tool_call
                && earlier.body.arguments == step.body.arguments
        });
        if repeated {
            return Some(i);
        }
    }
    None
}

/// Equal consecutive outcome digests.
///
/// The outcome digest of a step is [`outcome_digest`] of its class and its
/// output digest. The result is the index of the later
/// step of the first pair of neighbours whose outcome digests are equal, or
/// `None` when every neighbour differs. No threshold.
pub fn equal_consecutive_outcomes(trace: &Trace) -> Option<u64> {
    let digests: Vec<Digest32> = trace
        .steps()
        .iter()
        .map(|step| outcome_digest(&step.body.outcome, step.body.output))
        .collect();
    digests
        .windows(2)
        .enumerate()
        .find(|(_, pair)| pair[0] == pair[1])
        .map(|(i, _)| (i + 1) as u64)
}

/// Stopped falling: once a previous value exists, a later value that is not
/// strictly less than that previous value. No threshold.
///
/// `scalars` is required and has no default. It is one value per step of
/// `trace`, in step order. The result is the index of the first later value
/// that is not strictly less than the value before it. A series with no
/// previous value does not fire. A series whose length is not the number of
/// steps is refused.
///
/// Note: no scalar recorded by `run_loop` today fits this function (see the
/// module-level withdrawal); callers must supply an external decreasing-on-progress
/// series such as free energy from an attached regulator.
pub fn stopped_falling<T: Ord>(trace: &Trace, scalars: &[T]) -> Result<Option<u64>, OmError> {
    if scalars.len() != trace.len() {
        return Err(refuse(
            "the scalar series is not one value per step",
            format!("steps={}, scalars={}", trace.len(), scalars.len()),
        ));
    }
    for i in 1..scalars.len() {
        let later_is_strictly_less = scalars[i] < scalars[i - 1];
        if !later_is_strictly_less {
            return Ok(Some(i as u64));
        }
    }
    Ok(None)
}
