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
//! # The file, `om-harness-trace` versions 1 and 2
//!
//! ```text
//! trace  = "om-harness-trace" (16 bytes)  header  frame*
//! header = version:u16 (=1)
//!        | version:u16 (=2)  vocab:digest  vocab_size:u32
//! frame  = body_len:u32  body  digest:32
//! ```
//!
//! `body` is [`crate::ir::trace::TraceStep::encode`] and `digest` is SHA-256 of
//! `body`. The head is the last frame's digest, or 32 zero bytes when the
//! file has no frame. A body carries the plan digest (run identity), the
//! tool-call digest, the arguments digest, the outcome class, the output
//! digest of a call that ran, the receipt digest and the regulator receipt
//! head if one is attached. It carries no prompt text.
//!
//! **Version 1** is the file that records no tokens: every body is a step of
//! encoding version 2 (version 1 steps are refused by name), `body_len` is at
//! most 4096, and the first step's `prev` is all zero. Plain [`attached`]
//! writes it, byte for byte as it always did, so every digest of a run that
//! records no tokens is unchanged by packet A-0.
//!
//! **Version 2** (packet A-0) is the file that records tokens, written by
//! [`attached_with_tokens`]. It binds, once, the vocabulary the token ids
//! belong to ([`crate::ir::trace::Vocab`]: digest and size). Every body is a step
//! of encoding version 3 (a token record, possibly empty), `body_len` is at
//! most [`crate::ir::trace::MAX_TOKEN_STEP_BODY_BYTES`], and the first step's
//! `prev` is the SHA-256 of the 54 header bytes, so the head commits to the
//! vocabulary and a header edited afterwards fails the chain. A token id not
//! below the bound size is refused on writing and on reading. A version 1
//! file is never upgraded and never given tokens: attaching one with tokens,
//! or a version 2 file without, is refused by name.
//!
//! A step's tokens are those a model port noted ([`note_tokens`]) for its
//! turn. The first step of a turn takes the turn's tokens and the other calls
//! of that turn hold an empty record; the steps of one turn share the turn's
//! receipt digest, which is the turn boundary. A turn whose reply made no tool
//! call (the final answer, an idle or a truncated turn) writes one step of
//! outcome `answered` that holds its tokens, so no turn's tokens are lost and
//! none is attributed to another turn. Turns with no reply (a model failure, a
//! cancel) write nothing. A file that records no tokens writes no step for a
//! turn with no call, as before.
//!
//! The file is written only while one is attached on this thread
//! ([`attached`]). `run_loop` does not take a path: its existing callers are
//! unchanged, and a run with nothing attached writes nothing. No program in
//! this workspace attaches one; the crate's tests do. [`attached`]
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
//! turn receipt or a `TraceStep` fits [`stopped_falling`]. A governed run is
//! handed a regulator port and chains its decisions into the loop log, but no
//! scalar with them, and a trace step's `regulator` field is always `None`, so
//! no free-energy series is recorded. `tokens_total` differences are constant
//! or grow with context rather than falling on non-looping runs, `idle_turns`
//! is `0` on every non-truncated tool-calling turn, and `request_len` and
//! `tool_calls_total` are non-decreasing. Until a regulator (or another source
//! of a progress scalar that falls when advancing and stops falling when
//! looping) is attached and recorded, the claim that [`stopped_falling`] acts
//! as an ordinary loop detector on recorded `run_loop` runs is withdrawn; only
//! [`repeated_tool_call`] and [`equal_consecutive_outcomes`] fire from
//! recorded trace data alone.

use crate::agent::log::LoopLog;
use crate::digest::sha256;
use crate::files;
use crate::ir::harness_loop::{Disposition, EntryKind, YieldNext};
use crate::ir::trace::{
    check_entries, GapRecord, OutcomeClass, TokenEntry, TokenSource, TraceStep, Vocab,
    MAX_STEP_TOKENS, MAX_TOKEN_STEP_BODY_BYTES,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::cell::RefCell;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};

/// First bytes of a trace file.
pub const TRACE_MAGIC: &[u8; 16] = b"om-harness-trace";
/// The trace file version that records no tokens: what [`attached`] writes,
/// and read.
pub const TRACE_VERSION: u16 = 1;
/// The trace file version that records tokens and binds a vocabulary: what
/// [`attached_with_tokens`] writes, and read.
pub const TRACE_VERSION_TOKENS: u16 = 2;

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

    /// The tokens emitted since the previous step with their sources, or
    /// `None` in a trace that records no tokens.
    pub fn tokens(&self) -> Option<&[TokenEntry]> {
        self.body.tokens.as_deref()
    }
}

/// One gap record read from a trace: a recall read that was asked at
/// `position` of the step whose digest is `step`, and missed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GapAt {
    /// The digest of the step that holds the gap.
    pub step: Digest32,
    /// The index of the token in that step's list.
    pub position: u32,
    /// The kind asked and why it missed.
    pub record: GapRecord,
}

/// A trace whose chain has been checked. Obtained only from
/// [`decode_verified`] or [`read_verified`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    steps: Vec<Step>,
    vocab: Option<Vocab>,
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

    /// The vocabulary the token ids belong to, or `None` for a trace file
    /// that records no tokens (version 1).
    pub fn vocab(&self) -> Option<Vocab> {
        self.vocab
    }

    /// Every gap record, in step then position order: the misses R-1 of
    /// PR-RECALL-1 counts.
    pub fn gaps(&self) -> Vec<GapAt> {
        let mut out = Vec::new();
        for step in &self.steps {
            for (position, entry) in step.tokens().unwrap_or(&[]).iter().enumerate() {
                if let TokenSource::Gap(record) = entry.source {
                    out.push(GapAt {
                        step: step.digest,
                        position: position as u32,
                        record,
                    });
                }
            }
        }
        out
    }
}

/// The trace file under its writer lock. Dropping it unlocks first: a lock
/// belongs to the open file, not to this handle, so closing alone leaves it
/// held for as long as a child process started meanwhile has a copy.
struct Locked(File);

impl Locked {
    fn take(file: File, path: &Path) -> Result<Locked, OmError> {
        match file.try_lock() {
            Ok(()) => Ok(Locked(file)),
            Err(TryLockError::WouldBlock) => Err(refuse(
                "the trace file is already attached by another writer",
                format!("path={}", path.display()),
            )),
            Err(TryLockError::Error(e)) => Err(refuse(
                "cannot lock the trace file",
                format!("path={}, error=\"{e}\"", path.display()),
            )),
        }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

struct OpenFile {
    path: PathBuf,
    file: Locked,
    /// Digest of the last step written, or zero when none has been.
    prev: Digest32,
    /// Sequence number of the next step.
    next_seq: u64,
    /// Digest of the loop plan this attachment is bound to.
    plan: Digest32,
    /// The vocabulary of a file that records tokens (version 2).
    vocab: Option<Vocab>,
    /// Tokens noted and not yet placed on a step.
    pending: Vec<TokenEntry>,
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
    attach(path, held, plan, None, run)
}

/// [`attached`] for a file that records tokens (version 2, packet A-0). The
/// file binds `vocab` once; every step carries the tokens noted with
/// [`note_tokens`] since the step before. A new file is created version 2; an
/// existing file must be version 2, bound to the same `vocab`. A version 1
/// file is refused by name, not upgraded, so that no step of a trace is
/// silently without tokens. Everything else is as for [`attached`].
pub fn attached_with_tokens<R>(
    path: &Path,
    held: Digest32,
    plan: Digest32,
    vocab: Vocab,
    run: impl FnOnce() -> R,
) -> Result<(R, Digest32), OmError> {
    attach(path, held, plan, Some(vocab), run)
}

fn attach<R>(
    path: &Path,
    held: Digest32,
    plan: Digest32,
    vocab: Option<Vocab>,
    run: impl FnOnce() -> R,
) -> Result<(R, Digest32), OmError> {
    install(path, held, plan, vocab)?;
    let _detach = Detach;
    let value = run();
    let head = head_now()?;
    let unplaced = pending_now()?;
    if unplaced != 0 {
        return Err(refuse(
            "tokens were noted for no turn that was recorded and no step carries them",
            format!("path={}, tokens={unplaced}", path.display()),
        ));
    }
    let bytes = files::read(path).map_err(|e| {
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

fn install(
    path: &Path,
    held: Digest32,
    plan: Digest32,
    vocab: Option<Vocab>,
) -> Result<(), OmError> {
    let busy = OPEN.with(|slot| slot.borrow().is_some());
    if busy {
        return Err(refuse(
            "a trace file is already attached on this thread",
            format!("path={}", path.display()),
        ));
    }
    let open = open_file(path, held, plan, vocab)?;
    OPEN.with(|slot| *slot.borrow_mut() = Some(open));
    Ok(())
}

fn open_file(
    path: &Path,
    held: Digest32,
    plan: Digest32,
    vocab: Option<Vocab>,
) -> Result<OpenFile, OmError> {
    if plan == Digest32::ZERO {
        return Err(refuse(
            "the plan digest is all zero",
            format!("path={}", path.display()),
        ));
    }
    let io = |what: &str, e: std::io::Error| {
        refuse(what, format!("path={}, error=\"{e}\"", path.display()))
    };
    if path.exists() {
        // Looked at before it is opened: a pipe opened for writing would hold
        // the attachment until somebody reads it.
        let file = files::open_regular(path, OpenOptions::new().append(true))
            .map_err(|e| io("cannot open the trace file", e))?;
        let file = Locked::take(file, path)?;
        let bytes = files::read(path).map_err(|e| io("cannot read the trace file", e))?;
        let trace = decode_verified(&bytes, held)?;
        match (vocab, trace.vocab()) {
            (None, None) => {}
            (Some(want), Some(have)) if want == have => {}
            (None, Some(_)) => {
                return Err(refuse(
                    "the trace file records tokens and is attached without a vocabulary",
                    format!(
                        "path={}, file_version={TRACE_VERSION_TOKENS}",
                        path.display()
                    ),
                ))
            }
            (Some(_), None) => {
                return Err(refuse(
                    "the trace file records no tokens and cannot be given any",
                    format!("path={}, file_version={TRACE_VERSION}", path.display()),
                ))
            }
            (Some(want), Some(have)) => {
                return Err(refuse(
                    "the trace file binds another vocabulary",
                    format!(
                        "path={}, file_vocab={}, file_size={}, attach_vocab={}, attach_size={}",
                        path.display(),
                        have.digest,
                        have.size,
                        want.digest,
                        want.size
                    ),
                ))
            }
        }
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
            prev: if trace.is_empty() {
                genesis(vocab)
            } else {
                trace.head()
            },
            next_seq: trace.len() as u64,
            plan,
            vocab,
            pending: Vec::new(),
        });
    }
    if held != Digest32::ZERO {
        return Err(refuse(
            "the caller holds a head and the trace file is missing",
            format!("path={}, held_head={held}", path.display()),
        ));
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io("cannot create the trace file", e))?;
    let mut file = Locked::take(file, path)?;
    file.0
        .write_all(&header_bytes(vocab))
        .and_then(|()| file.0.sync_data())
        .map_err(|e| io("cannot write the trace file", e))?;
    Ok(OpenFile {
        path: path.to_path_buf(),
        file,
        prev: genesis(vocab),
        next_seq: 0,
        plan,
        vocab,
        pending: Vec::new(),
    })
}

/// The header of a file: version 1 for no vocabulary, else version 2 with the
/// vocabulary bound.
fn header_bytes(vocab: Option<Vocab>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(TRACE_MAGIC);
    match vocab {
        None => out.extend_from_slice(&TRACE_VERSION.to_le_bytes()),
        Some(vocab) => {
            out.extend_from_slice(&TRACE_VERSION_TOKENS.to_le_bytes());
            out.extend_from_slice(&vocab.encode());
        }
    }
    out
}

/// What the first step's `prev` must be: zero for a file that records no
/// tokens, the SHA-256 of the header for one that does, so that the chain
/// commits to the vocabulary.
fn genesis(vocab: Option<Vocab>) -> Digest32 {
    match vocab {
        None => Digest32::ZERO,
        Some(_) => sha256(&header_bytes(vocab)),
    }
}

fn head_now() -> Result<Digest32, OmError> {
    OPEN.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|open| {
                if open.next_seq == 0 {
                    Digest32::ZERO
                } else {
                    open.prev
                }
            })
            .ok_or_else(|| refuse("the trace attachment is gone", "attached=none"))
    })
}

fn pending_now() -> Result<usize, OmError> {
    OPEN.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|open| open.pending.len())
            .ok_or_else(|| refuse("the trace attachment is gone", "attached=none"))
    })
}

/// Notes the tokens one model call emitted, with their sources, for the turn
/// that call belongs to: the turn's first step (or its `answered` step, when
/// the reply made no tool call) carries them. Called by the model port from inside `complete`, on the
/// thread that runs the loop, once per reply it returns.
///
/// Returns `Ok(true)` when they were kept, and `Ok(false)` when nothing is
/// attached on this thread or the attached file records no tokens: a run that
/// does not record tokens is unchanged by calling this. Every id must be below
/// the bound vocabulary size and a recalled token must name a record, else the
/// call is refused and nothing is kept. At most [`MAX_STEP_TOKENS`] may wait
/// for one step.
pub fn note_tokens(tokens: &[TokenEntry]) -> Result<bool, OmError> {
    OPEN.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(open) = guard.as_mut() else {
            return Ok(false);
        };
        let Some(vocab) = open.vocab else {
            return Ok(false);
        };
        check_entries(tokens, vocab)?;
        if open.pending.len() + tokens.len() > MAX_STEP_TOKENS {
            return Err(refuse(
                "more tokens are waiting for one step than the limit",
                format!(
                    "path={}, waiting={}, noted={}, max={MAX_STEP_TOKENS}",
                    open.path.display(),
                    open.pending.len(),
                    tokens.len()
                ),
            ));
        }
        open.pending.extend_from_slice(tokens);
        Ok(true)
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
        // The first step of a turn takes the turn's tokens and the later calls
        // of the turn hold an empty record. A turn with a reply and no call, in
        // a file that records tokens, writes one `answered` step to hold them;
        // in a file that records none it writes nothing, as it always did.
        if turn.calls.is_empty() {
            if open.vocab.is_some() && turn.reply.is_some() {
                let step = TraceStep {
                    prev: open.prev,
                    seq: open.next_seq,
                    plan,
                    tool_call: Digest32::ZERO,
                    arguments: Digest32::ZERO,
                    outcome: OutcomeClass::Answered,
                    output: None,
                    receipt,
                    regulator: None,
                    tokens: Some(std::mem::take(&mut open.pending)),
                };
                write_step(open, &step)?;
            }
            return Ok(());
        }
        let mut waiting = std::mem::take(&mut open.pending);
        for call in &turn.calls {
            let step = TraceStep {
                prev: open.prev,
                seq: open.next_seq,
                plan,
                tool_call: call.name,
                arguments: call.args,
                outcome: class_of(&call.disposition),
                output: output_of(&call.disposition),
                receipt,
                regulator: None,
                tokens: open.vocab.map(|_| std::mem::take(&mut waiting)),
            };
            write_step(open, &step)?;
        }
        Ok(())
    })
}

/// The digest of what a call answered, in the store: a step's output.
fn output_of(disposition: &Disposition) -> Option<Digest32> {
    match disposition {
        Disposition::Ran { output, .. } => Some(*output),
        Disposition::Recalled { span, .. } => Some(*span),
        Disposition::Noted { record, .. } => Some(*record),
        Disposition::Memory { answer, .. } => Some(*answer),
        Disposition::LibraryQueried { answer, .. } => Some(*answer),
        Disposition::Restated { next_step, .. } => Some(*next_step),
        Disposition::ReportRecalled { text, .. } => Some(*text),
        // Each is stored by digest, as a recall is (see `class_of`), so two
        // answers of different bytes are different outcomes.
        Disposition::FileRead { content, .. } | Disposition::SymbolRead { content, .. } => {
            Some(*content)
        }
        Disposition::GraphWalked { answer, .. } | Disposition::SeamWalked { answer, .. } => {
            Some(*answer)
        }
        Disposition::Yielded { reply, .. } => Some(*reply),
        Disposition::Proposed { message, .. } => Some(*message),
        _ => None,
    }
}

fn class_of(disposition: &Disposition) -> OutcomeClass {
    match disposition {
        Disposition::Refused(_) => OutcomeClass::Refused,
        Disposition::Gated { kind, .. } => OutcomeClass::Gated(*kind),
        Disposition::Ran { ended, .. } => OutcomeClass::Ran(*ended),
        Disposition::ExecutorFailed { .. } => OutcomeClass::ExecutorFailed,
        Disposition::Finished { .. } => OutcomeClass::Finished,
        Disposition::FinishRefused { .. } => OutcomeClass::Refused,
        Disposition::Recalled { .. } => OutcomeClass::Recalled,
        // Packet LOOP-2: the trace has no class of its own for a typed note
        // or a memory answer. Each is answered by the loop or its memory port
        // from the store, as a recall is, and the step's output names the
        // stored bytes; a memory port that failed is an executor that failed.
        Disposition::Noted { .. } | Disposition::Memory { .. } => OutcomeClass::Recalled,
        Disposition::MemoryFailed { .. } => OutcomeClass::ExecutorFailed,
        // Packet CTX-1b: a matched readback and a report recall are answered
        // by the loop from the store, as a recall is.
        Disposition::Restated { .. } | Disposition::ReportRecalled { .. } => OutcomeClass::Recalled,
        // Packet CTX-2: a file read is answered from the workspace and a
        // graph walk from the record; each is stored by digest, as a recall
        // is.
        Disposition::FileRead { .. } | Disposition::GraphWalked { .. } => OutcomeClass::Recalled,
        // Packet CODE-4: a symbol read is answered from the workspace and
        // the code graph, a seam walk from the code graph; each is stored by
        // digest, as a recall is.
        Disposition::SymbolRead { .. } | Disposition::SeamWalked { .. } => OutcomeClass::Recalled,
        // Packet LIB-PORT: a library answer is given by the library port and
        // stored by digest, as a memory answer is; a library port that
        // failed is an executor that failed.
        Disposition::LibraryQueried { .. } => OutcomeClass::Recalled,
        Disposition::LibraryFailed { .. } => OutcomeClass::ExecutorFailed,
        // Packet HAR-TURN: a yield is answered by the loop from the plan or
        // by the turn port, and its reply is stored by digest, as a recall
        // is; a turn source that failed is an executor that failed.
        Disposition::Yielded {
            next: YieldNext::SourceFailed,
            ..
        } => OutcomeClass::ExecutorFailed,
        Disposition::Yielded {
            next: YieldNext::Delivered | YieldNext::Ended,
            ..
        } => OutcomeClass::Recalled,
        // Packet COORD-1: a proposal is answered by the loop from the chain
        // and stored by digest, as a recall is.
        Disposition::Proposed { .. } => OutcomeClass::Recalled,
    }
}

/// The longest step body of a version 1 file (module documentation).
const MAX_BODY_BYTES: usize = 4096;

/// The longest body a file of this kind may hold.
fn body_limit(vocab: Option<Vocab>) -> usize {
    match vocab {
        None => MAX_BODY_BYTES,
        Some(_) => MAX_TOKEN_STEP_BODY_BYTES,
    }
}

fn write_step(open: &mut OpenFile, step: &TraceStep) -> Result<(), OmError> {
    match open.vocab {
        Some(vocab) => {
            if step.tokens.is_none() {
                return Err(refuse_step(
                    open.next_seq as usize,
                    "a step written to a token trace holds no token record",
                    format!("path={}", open.path.display()),
                ));
            }
            step.check_tokens(vocab).map_err(|cause| {
                refuse_step(
                    open.next_seq as usize,
                    "a step's tokens cannot be written",
                    format!("cause=\"{cause}\""),
                )
            })?;
        }
        None => {
            if step.tokens.is_some() {
                return Err(refuse_step(
                    open.next_seq as usize,
                    "a step with tokens was written to a trace that records none",
                    format!("path={}", open.path.display()),
                ));
            }
        }
    }
    let body = step.encode();
    let max = body_limit(open.vocab);
    let too_long = || {
        refuse_step(
            open.next_seq as usize,
            "a step body is longer than the limit",
            format!("len={}, max={max}", body.len()),
        )
    };
    if body.len() > max {
        return Err(too_long());
    }
    let len = u32::try_from(body.len()).map_err(|_| too_long())?;
    let digest = sha256(&body);
    let mut frame = Vec::with_capacity(body.len() + 36);
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(&body);
    frame.extend_from_slice(&digest.0);
    let io = |what: &str, e: std::io::Error| {
        refuse(what, format!("path={}, error=\"{e}\"", open.path.display()))
    };
    open.file
        .0
        .write_all(&frame)
        .map_err(|e| io("cannot append a trace step", e))?;
    open.file
        .0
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
    let (vocab, header) = match version {
        TRACE_VERSION => (None, header),
        TRACE_VERSION_TOKENS => {
            let end = header + Vocab::ENCODED_LEN;
            let Some(binding) = bytes.get(header..end) else {
                return Err(refuse_step(
                    0,
                    "input ends inside the header",
                    format!(
                        "offset={header}, field=vocabulary, needed={}, available={}",
                        Vocab::ENCODED_LEN,
                        bytes.len() - header
                    ),
                ));
            };
            let vocab = Vocab::decode(binding, header).map_err(|cause| {
                refuse_step(
                    0,
                    "the vocabulary the trace binds is malformed",
                    format!("cause=\"{cause}\""),
                )
            })?;
            (Some(vocab), end)
        }
        _ => {
            return Err(refuse_step(
                0,
                "unknown trace version",
                format!(
                    "offset={}, version={version}, supported={TRACE_VERSION},{TRACE_VERSION_TOKENS}",
                    TRACE_MAGIC.len()
                ),
            ));
        }
    };
    let max_body = body_limit(vocab);

    let mut steps: Vec<Step> = Vec::new();
    let mut pos = header;
    while pos < bytes.len() {
        let index = steps.len();
        let frame_at = pos;
        let len_bytes = take_frame(bytes, index, pos, 4, "body length")?;
        let body_len =
            u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
        if body_len > max_body {
            return Err(refuse_step(
                index,
                "a step body is longer than the limit",
                format!("offset={frame_at}, len={body_len}, max={max_body}"),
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
        let body = TraceStep::decode_bound(body_bytes, body_at, vocab).map_err(|cause| {
            refuse_step(
                index,
                "a step body is malformed",
                format!("cause=\"{cause}\""),
            )
        })?;
        if vocab.is_some() && body.tokens.is_none() {
            return Err(refuse_step(
                index,
                "a step in a trace that records tokens holds no token record",
                format!("offset={body_at}, file_version={TRACE_VERSION_TOKENS}"),
            ));
        }
        let expected_prev = match steps.last() {
            None => genesis(vocab),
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
    Ok(Trace { steps, vocab })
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

/// Reads a trace file and verifies it with [`decode_verified`]. Anything but
/// a regular file is refused unread, and so is a file longer than the largest
/// output an executor may keep ([`crate::MAX_OUTPUT_LIMIT`]).
pub fn read_verified(path: &Path, expected_head: Digest32) -> Result<Trace, OmError> {
    let bytes = files::read(path).map_err(|e| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_of_different_bytes_are_different_outcomes() {
        let d = |b: u8| Digest32([b; 32]);
        let read = |c| Disposition::FileRead {
            path: d(1),
            key: d(2),
            content: c,
            first: 1,
            last: 1,
        };
        let symbol = |c| Disposition::SymbolRead {
            path: d(1),
            name: d(2),
            key: d(3),
            file: d(4),
            content: c,
            graph: d(5),
            start: 0,
            end: 1,
            surface: d(6),
            body: d(7),
        };
        let walked = |a| Disposition::GraphWalked {
            entries: 1,
            graph: d(1),
            answer: a,
        };
        let seams = |a| Disposition::SeamWalked {
            path: d(1),
            name: d(2),
            graph: d(3),
            list: d(4),
            answer: a,
            seams: 1,
            listed: 1,
        };
        let yielded = |r| Disposition::Yielded {
            user_turn: 1,
            reply: r,
            next: YieldNext::Delivered,
        };
        let proposed = |m| Disposition::Proposed {
            number: 1,
            message: m,
        };
        let pairs = [
            (read(d(8)), read(d(9))),
            (symbol(d(8)), symbol(d(9))),
            (walked(d(8)), walked(d(9))),
            (seams(d(8)), seams(d(9))),
            (yielded(d(8)), yielded(d(9))),
            (proposed(d(8)), proposed(d(9))),
        ];
        for (a, b) in pairs {
            let of = |x: &Disposition| outcome_digest(&class_of(x), output_of(x));
            assert_ne!(of(&a), of(&b), "{a:?}");
            assert_eq!(of(&a), of(&a.clone()));
        }
    }

    #[test]
    fn a_refused_attach_frees_the_lock_while_a_copy_of_the_file_is_open() {
        let path = std::env::temp_dir().join(format!("om-trace-lock-{}", std::process::id()));
        let file = File::create(&path).unwrap();
        // What a child process started at this moment holds until it execs.
        let copy = file.try_clone().unwrap();
        let held = Locked::take(file, &path).unwrap();
        assert!(Locked::take(File::open(&path).unwrap(), &path).is_err());
        drop(held);
        let again = Locked::take(File::open(&path).unwrap(), &path);
        assert!(again.is_ok(), "still locked after the holder was dropped");
        drop(copy);
        std::fs::remove_file(&path).unwrap();
    }
}
