//! The situation report's facts: what a run's receipt chain proves, written
//! by the harness with no model call (packet SIT-1,
//! `evidence/review/harness-r22.txt` sections 13 and 16).
//!
//! Provenance: written in this repository (packet SIT-1, 2026-12-18, on the
//! design of section 13, "Context continuity: sitrep and reset"). No source
//! file is carried. The run folder is read as `om-loop` writes it
//! (`crates/om-harness-model/src/main.rs`), the way `om-telemetry`'s
//! projection reads it.
//!
//! # What this is
//!
//! Four pure functions over a verified record:
//!
//! - [`facts`] (and [`facts_from_folder`]): the [`SitrepFacts`] of a run.
//!   Every item carries the [`At`] of the chain entry that proves it: its
//!   sequence number and its SHA-256.
//! - [`SitrepFacts::encode`] and [`SitrepFacts::digest`]: one canonical byte
//!   string and its SHA-256 (H-SIT-1).
//! - [`verify`] (and [`verify_folder`]): derives the facts again and names
//!   the first fact that differs (H-SIT-2).
//! - [`render`]: the text injected after a reset, facts first, inside a byte
//!   budget, every cut announced with a reference (H-SIT-3).
//! - [`readback`]: the comparison run right after a reset (H-SIT-4).
//!
//! Nothing here is wired into the loop: the reset, the report as a receipt
//! and a memory entry, and the model's own part of the report are packet
//! CTX-1b.
//!
//! # The record read, and the checks made before anything is built
//!
//! The chain is verified first by [`LoopLog::read_verified`] (the folder
//! form) and its error is returned unchanged; a chain that does not verify
//! builds nothing. Then:
//!
//! - the plan must be the one the chain's `Open` entry names (its SHA-256);
//! - every reply a turn receipt names is read from the store by digest (the
//!   store refuses bytes that do not hash to their name), must have the
//!   recorded length and decode, and its calls must line up one for one with
//!   the receipt's call records (same count, each call id hashing to the
//!   recorded id, each name hashing to the recorded name);
//! - a call that ran or whose executor failed must have its `Intent` entry,
//!   in the same turn, with the same index and the same argument digest;
//! - a command's bytes are rebuilt from the reply and must hash to the
//!   receipt's argument digest (see "Commands" below);
//! - a finish's findings, a close's summary and an archived span must be in
//!   the store; a span must decode to the number of messages its archive
//!   entry recorded;
//! - the first request the model was sent, read from the store, must hold
//!   the plan's task as a user message, byte for byte.
//!
//! Any of these failing is an error naming the entry and the digest; no fact
//! is ever filled in around it.
//!
//! An entry kind this reader does not know cannot reach it silently: the
//! entry decoder of `om_ir` refuses an unknown kind tag by name ("unknown
//! entry kind tag", with the tag), so `read_verified` fails; and every match
//! on [`EntryKind`] here is exhaustive with no wildcard arm, so a new kind
//! added to `om_ir` stops this file compiling until it is read on purpose.
//!
//! # What the facts hold
//!
//! - goal: the task text verbatim, its SHA-256, the `Open` entry, and the
//!   first turn whose stored request showed it to the model;
//! - plan: its digest, the model identity and the window the `Open` entry
//!   recorded;
//! - standing: turns, tool calls, tokens and idle turns as the last turn
//!   receipt states them, with the plan's limits; the last recorded clock
//!   reading (an `Input` entry) against the plan's wall budget; the last
//!   reply's reported token counts; the `Close` entry with its summary, if
//!   any;
//! - calls: every call record, in chain order, with the tool's name (from
//!   the reply, checked against the recorded name digest), its argument and
//!   shown digests and its outcome; [`CallOutcome::class`] says ran, failed
//!   or refused;
//! - model failures: every failed attempt of a model call;
//! - gates: every call of the plan's `finish` tool, in order, numbered from
//!   1, with the verdict: pass (the verifier's pass receipt digest), fail
//!   (the findings, digest and text), not judged (no verifier: a finish is a
//!   claim; or the loop refused the call before any verifier was asked);
//! - commands: every call an executor was asked to make, with the bytes the
//!   record proves (below);
//! - archives: every archive step, with the exact recall reference that the
//!   plan's recall tool serves in this run;
//! - open items: a chain with no `Close`; an `Intent` whose turn has no
//!   receipt (a call issued, no result recorded); a last finish attempt that
//!   was not accepted; a `Close` whose outcome is not `finished`.
//!
//! # What the record cannot tell, and is therefore absent
//!
//! None of these is filled with a stand-in:
//!
//! - **Files touched.** No entry kind names a file. A process call's
//!   argument vector is proven (below), but a script's text is only bytes:
//!   reading file names out of `sh -c` text would be a guess about what the
//!   shell did, not a fact. So there is no list of files, and a command is
//!   reported by its digest and its bytes, never parsed. What a tool server
//!   did with its argument bytes is likewise not in the record.
//! - **The model's understanding**: the hypothesis in play, why a step was
//!   taken, the next step. That is the model's part of the report (CTX-1b).
//! - **Phases, attempts with their approach and failure cause (section 12),
//!   memory calls, per-call latency.** The record on this branch has no
//!   entry kinds for them (packet LOOP-2 adds them).
//! - **Wall time spent after the last reading.** Only recorded readings are
//!   used; no clock is read here.
//! - **The words of a failure** (a model port's detail, an executor's
//!   error): they are in `run.txt` and `LoopRun::faults`, beside the chain
//!   and not in it, so they are not facts.
//! - **The command bytes of a call left open** by a cut-off run: its turn has
//!   no receipt, so no reply is named by the chain for it, and only the
//!   `Intent`'s argument digest is reported.
//! - **The SQLite projection** (`om-telemetry`) is not read: it is itself a
//!   projection of the same chain, and reading the chain directly removes
//!   one thing that could disagree.
//!
//! # Commands
//!
//! A process call's argument vector is the tool's fixed arguments and then
//! one argument per declared parameter, in declaration order, built from the
//! reply's typed values exactly as the loop builds it; its digest is the
//! loop's (`u32` count, then each argument as `u32` length and bytes) and
//! must equal the receipt's. A tool server call's bytes are the reply's
//! forward bytes, whose SHA-256 must equal the receipt's. This is a second
//! statement of the loop's rule (the loop's own function is private to
//! `run.rs`); it is checked against every call by digest, so a divergence
//! is an error and never a wrong fact.
//!
//! # The canonical encoding
//!
//! Integers fixed width little-endian, `bytes` a `u32` length and the bytes,
//! a list a `u32` count and its elements in record order, a digest 32 raw
//! bytes, every enum one tag byte with tag 0 never used, an option `0x01`
//! none or `0x02` and the value. No map, no clock, no path, no locale and no
//! float enters it, so one run folder gives one byte string on any machine
//! (H-SIT-1). The layout is [`SitrepFacts::encode`]'s, magic
//! `om-sitrep-facts` and version 1. There is no decoder: the facts are
//! always derived from the record, and [`verify`] is how a held copy is
//! checked.
//!
//! # The goal match of the readback
//!
//! The goal is matched byte for byte, or by its SHA-256, and in no other
//! way. A paraphrase is refused: deciding that two wordings mean the same
//! needs a judge, and the readback is a pure comparison whose purpose is to
//! catch a reset that lost or changed the goal. A normalisation (case,
//! spaces, punctuation) is refused too: it is a rule over wording that a
//! real change can pass ("do not delete" and "do delete" differ by one word,
//! "v1.2" and "v12" by a dot), and the harness has no way to tell which
//! differences are harmless. The digest form is accepted because a model
//! cannot compute SHA-256: it can only copy it from the report the harness
//! injected, so a matching digest proves the report reached the new window,
//! which is what a readback must catch, without making a small model copy a
//! goal of up to 1 MiB. The cost of this rule: a model that restates the
//! goal in its own words fails, by design, and must quote it or its digest.
//! The next step is free text and is not compared.

use super::log::{LoopLog, LoopReceipt};
use crate::digest::sha256;
use crate::store::{DeliverableStore, DirStore};
use om_ir::harness::{Digest32, Dispatch, Ended, RefusalKind, ToolId};
use om_ir::harness_loop::{
    decode_span, ArgFault, ArgValue, CallArgs, CallRecord, CallRefusal, Disposition, EntryKind,
    LoopOutcome, LoopPlan, Message, ModelFailureKind, ModelReply, ModelRequest, ParamType,
    SchemaWhy, SkipCause, SummaryLabel, TokenCeiling, ToolTarget, TurnBody,
};
use om_ir::OmError;
use std::fs;
use std::path::{Path, PathBuf};

/// First bytes of the facts encoding.
pub const SITREP_MAGIC: &[u8; 15] = b"om-sitrep-facts";
/// The facts encoding version this build writes.
pub const SITREP_VERSION: u16 = 1;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.sitrep: {what} ({detail})"))
}

// ---------------------------------------------------------------- the facts

/// The chain entry that proves a fact: its sequence number and its SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At {
    pub seq: u64,
    pub receipt: Digest32,
}

impl At {
    fn of(entry: &LoopReceipt) -> At {
        At {
            seq: entry.body().seq,
            receipt: entry.digest(),
        }
    }
}

/// The task the run was opened with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoalFact {
    /// The plan's task, verbatim.
    pub text: Vec<u8>,
    /// SHA-256 of `text`.
    pub digest: Digest32,
    /// The `Open` entry, which names the plan that holds the task.
    pub at: At,
    /// The first turn receipt whose stored request held the task as a user
    /// message; `None` when no turn sent a request (a run cut off before
    /// its first turn receipt, or a first request with no encoding).
    pub shown_at: Option<At>,
}

/// The plan and the model the run opened with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanFact {
    pub digest: Digest32,
    pub model: Digest32,
    /// The context window the model port reported, in tokens.
    pub window: u32,
    pub at: At,
}

/// The summary a `Close` entry points at, read from the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryFact {
    pub label: SummaryLabel,
    pub digest: Digest32,
    pub bytes: Vec<u8>,
}

/// The `Close` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloseFact {
    pub outcome: LoopOutcome,
    pub turns: u32,
    pub tool_calls: u32,
    pub tokens: u64,
    pub summary: Option<SummaryFact>,
    pub at: At,
}

/// Where the run stands, as the record states it, beside the plan's limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandingFact {
    /// Turn receipts in the chain, and the plan's `max_turns`.
    pub turns_used: u32,
    pub turns_max: u32,
    /// `tool_calls_total` of the last turn receipt, and `max_tool_calls`.
    pub tool_calls_used: u32,
    pub tool_calls_max: u32,
    /// `tokens_total` of the last turn receipt, and the ceiling (`None` is
    /// unlimited, as the plan states it).
    pub tokens_used: u64,
    pub tokens_ceiling: Option<u64>,
    /// `idle_turns` of the last turn receipt, and `idle_turn_limit`.
    pub idle_turns: u32,
    pub idle_limit: u32,
    /// The last turn receipt.
    pub turn_at: Option<At>,
    /// The last recorded clock reading, and the plan's wall budget.
    pub elapsed_millis: Option<u64>,
    pub wall_millis: u64,
    pub reading_at: Option<At>,
    /// The token counts the endpoint reported for the last reply, and the
    /// turn receipt that holds them.
    pub last_prompt_tokens: Option<u32>,
    pub last_completion_tokens: Option<u32>,
    pub context_at: Option<At>,
    pub close: Option<CloseFact>,
}

/// What became of one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallOutcome {
    /// An executor was asked and the call ended this way.
    Ran {
        ended: Ended,
        output: Digest32,
        output_len: u64,
    },
    /// An executor was asked and could not do it.
    ExecutorFailed,
    /// Refused by the loop before any executor.
    Refused(CallRefusal),
    /// Refused at the capability gate.
    Gated(RefusalKind),
    /// An accepted `finish`; `pass` is the verifier's pass receipt.
    Finished {
        summary: Digest32,
        pass: Option<Digest32>,
    },
    /// A `finish` the verifier refused.
    FinishRefused { findings: Digest32 },
    /// A recall served from the store.
    Recalled { span: Digest32, message: u32 },
}

/// The three ways a call is reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallClass {
    /// Did what was asked: exited 0, a tool returned, a finish accepted, a
    /// recall served.
    Ran,
    /// An executor was asked and the call failed: a non-zero exit, a
    /// signal, a timeout, the output limit, a tool error, or the executor
    /// could not make it.
    Failed,
    /// Not made: refused by the loop, at the capability gate, or a finish
    /// the verifier refused.
    Refused,
}

impl CallOutcome {
    pub fn class(&self) -> CallClass {
        match self {
            CallOutcome::Ran { ended, .. } => match ended {
                Ended::Exited(0) | Ended::ToolReturned => CallClass::Ran,
                Ended::Exited(_)
                | Ended::Signaled
                | Ended::TimedOut
                | Ended::OutputLimit
                | Ended::ToolFailed => CallClass::Failed,
            },
            CallOutcome::ExecutorFailed => CallClass::Failed,
            CallOutcome::Refused(_) | CallOutcome::Gated(_) | CallOutcome::FinishRefused { .. } => {
                CallClass::Refused
            }
            CallOutcome::Finished { .. } | CallOutcome::Recalled { .. } => CallClass::Ran,
        }
    }
}

/// One call record of a turn receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallFact {
    pub turn: u32,
    /// The call's index in its turn, from 0.
    pub index: u32,
    /// The name as the model gave it (from the reply; its SHA-256 is the
    /// receipt's name digest).
    pub tool: Vec<u8>,
    pub id: Digest32,
    pub args: Digest32,
    /// SHA-256 of the text the model was shown as the result.
    pub shown: Digest32,
    pub outcome: CallOutcome,
    /// The turn receipt.
    pub at: At,
}

/// One failed attempt of a model call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFailureFact {
    pub turn: u32,
    /// 1 for the first attempt of the turn.
    pub attempt: u32,
    pub kind: ModelFailureKind,
    /// True when no attempt followed it in its turn (the loop gave up).
    pub gave_up: bool,
    pub at: At,
}

/// A gate attempt's verdict as a readback states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateVerdict {
    Pass,
    Fail,
    NotJudged,
}

/// The detail of one finish attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateDetail {
    /// The verifier passed; `pass` is its pass receipt in the store.
    Passed { summary: Digest32, pass: Digest32 },
    /// No verifier in the plan: the finish was accepted as a claim.
    Claimed { summary: Digest32 },
    /// The verifier refused; the findings were shown to the model.
    Refused { findings: Digest32, text: Vec<u8> },
    /// The loop refused the call before any verifier was asked.
    NotReached(CallRefusal),
}

impl GateDetail {
    pub fn verdict(&self) -> GateVerdict {
        match self {
            GateDetail::Passed { .. } => GateVerdict::Pass,
            GateDetail::Refused { .. } => GateVerdict::Fail,
            GateDetail::Claimed { .. } | GateDetail::NotReached(_) => GateVerdict::NotJudged,
        }
    }

    /// True for the attempts that ended the run's work: a pass, or a claim
    /// under a plan with no verifier.
    pub fn accepted(&self) -> bool {
        matches!(self, GateDetail::Passed { .. } | GateDetail::Claimed { .. })
    }
}

/// One finish attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateRow {
    /// 1 for the run's first finish attempt; this is the gate id a
    /// readback names.
    pub attempt: u32,
    pub turn: u32,
    pub call: u32,
    pub detail: GateDetail,
    pub at: At,
}

/// Every finish attempt of the run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateTable {
    /// The name of the plan's `finish` tool.
    pub finish_tool: Vec<u8>,
    /// The verifier the plan names, if any.
    pub verifier: Option<Vec<u8>>,
    pub rows: Vec<GateRow>,
}

/// The bytes of a call an executor was asked to make.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandBytes {
    /// A process tool: the program and the argument vector.
    Process {
        program: Vec<u8>,
        argv: Vec<Vec<u8>>,
    },
    /// A tool server call: the tool's identity and the argument bytes sent.
    Tool { tool: ToolId, forward: Vec<u8> },
}

/// A call an executor was asked to make.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandFact {
    pub turn: u32,
    pub index: u32,
    /// The receipt's argument digest; the bytes below hash to it.
    pub args: Digest32,
    pub command: CommandBytes,
    /// The `Intent` entry written before the executor was asked.
    pub intent_at: At,
    /// The turn receipt that holds the outcome.
    pub at: At,
}

/// One archive step and how to recall from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchiveFact {
    /// 1 for the first archive; the `archive` argument of a recall.
    pub index: u32,
    pub turn: u32,
    pub span: Digest32,
    pub span_len: u64,
    /// Messages in the span; a recall takes `message` in `0..messages`.
    pub messages: u32,
    pub pinned: Digest32,
    /// The plan's recall tool.
    pub recall_tool: Vec<u8>,
    pub at: At,
}

/// Something the record proves is not finished.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenItem {
    /// The chain has no `Close` entry: the run was cut off. `at` is the last
    /// entry.
    NoOutcome { at: At },
    /// An `Intent` whose turn has no receipt: the call was about to be made
    /// and no result is recorded.
    CallWithoutResult {
        turn: u32,
        call: u32,
        executor: Digest32,
        args: Digest32,
        at: At,
    },
    /// The last finish attempt was not accepted, and no later one was.
    FinishNotAccepted {
        attempt: u32,
        verdict: GateVerdict,
        at: At,
    },
    /// The run closed with an outcome other than `finished`.
    ClosedWithoutFinish { outcome: LoopOutcome, at: At },
}

/// The harness's part of the situation report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SitrepFacts {
    /// The chain's head digest and entry count the facts were read at.
    pub head: Digest32,
    pub entries: u64,
    pub goal: GoalFact,
    pub plan: PlanFact,
    pub standing: StandingFact,
    pub calls: Vec<CallFact>,
    pub model_failures: Vec<ModelFailureFact>,
    pub gates: GateTable,
    pub commands: Vec<CommandFact>,
    pub archives: Vec<ArchiveFact>,
    pub open: Vec<OpenItem>,
}

// ------------------------------------------------------- reading the folder

fn read_file(path: &Path) -> Result<Vec<u8>, OmError> {
    fs::read(path).map_err(|e| {
        refuse(
            "cannot read a run folder file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })
}

fn hex_digest(text: &[u8], path: &Path) -> Result<Digest32, OmError> {
    let bad = || {
        refuse(
            "a head file does not hold one SHA-256 in hex",
            format!("path={}", path.display()),
        )
    };
    let text = std::str::from_utf8(text).map_err(|_| bad())?.trim();
    if text.len() != 64 || !text.is_ascii() {
        return Err(bad());
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
    }
    Ok(Digest32(out))
}

/// The log and head files of a run folder: a finished run's or an error
/// run's, never both and never neither.
fn chain_files(folder: &Path) -> Result<(PathBuf, PathBuf), OmError> {
    let finished = (folder.join("loop.log"), folder.join("loop.head"));
    let partial = (
        folder.join("loop.partial.log"),
        folder.join("loop.partial.head"),
    );
    let has = |pair: &(PathBuf, PathBuf)| pair.0.exists() || pair.1.exists();
    match (has(&finished), has(&partial)) {
        (true, false) => Ok(finished),
        (false, true) => Ok(partial),
        (true, true) => Err(refuse(
            "the folder holds both a finished and a partial chain: it is not one run's folder",
            format!("path={}", folder.display()),
        )),
        (false, false) => Err(refuse(
            "the folder holds no loop.log and no loop.partial.log: it is not a run folder",
            format!("path={}", folder.display()),
        )),
    }
}

/// The verified chain, the plan and the store of a run folder. Reads only;
/// a folder with no `store` directory is refused rather than given one.
fn open_folder(folder: &Path) -> Result<(LoopLog, LoopPlan, DirStore), OmError> {
    let (log_path, head_path) = chain_files(folder)?;
    let head = hex_digest(&read_file(&head_path)?, &head_path)?;
    let log = LoopLog::read_verified(&log_path, head)?;
    let plan_path = folder.join("plan.bin");
    let plan = LoopPlan::decode(&read_file(&plan_path)?)?;
    let store_dir = folder.join("store");
    if !store_dir.is_dir() {
        return Err(refuse(
            "the run folder has no store directory",
            format!("path={}", store_dir.display()),
        ));
    }
    let store = DirStore::open(store_dir)?;
    Ok((log, plan, store))
}

/// The facts of a run folder (`loop.log` and `loop.head`, or
/// `loop.partial.log` and `loop.partial.head`; `plan.bin`; `store/`). Writes
/// nothing. No path enters the facts.
pub fn facts_from_folder(folder: &Path) -> Result<SitrepFacts, OmError> {
    let (log, plan, store) = open_folder(folder)?;
    facts(&log, &plan, &store)
}

/// Derives the facts of `folder` again and compares them with `held`.
pub fn verify_folder(held: &SitrepFacts, folder: &Path) -> Result<(), OmError> {
    let (log, plan, store) = open_folder(folder)?;
    verify(held, &log, &plan, &store)
}

// --------------------------------------------------------- building the facts

fn load<S: DeliverableStore + ?Sized>(
    store: &S,
    digest: &Digest32,
    what: &str,
    at: &At,
) -> Result<Vec<u8>, OmError> {
    store.get(digest)?.ok_or_else(|| {
        refuse(
            "the store does not hold bytes the chain names",
            format!("what={what}, digest={digest}, entry={}", at.seq),
        )
    })
}

/// The digest of an argument vector as the loop computes it: the count,
/// then each argument as `u32` length and bytes.
fn argv_digest(argv: &[Vec<u8>]) -> Digest32 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(argv.len() as u32).to_le_bytes());
    for a in argv {
        bytes.extend_from_slice(&(a.len() as u32).to_le_bytes());
        bytes.extend_from_slice(a);
    }
    sha256(&bytes)
}

/// The bytes of a call an executor was asked to make, rebuilt from the
/// reply and checked against the receipt's argument digest.
fn command_bytes(
    plan: &LoopPlan,
    call: &om_ir::harness_loop::NativeCall,
    record: &CallRecord,
    dispatch: &Dispatch,
    at: &At,
) -> Result<CommandBytes, OmError> {
    let place = |what: &str| refuse(what, format!("entry={}, args={}", at.seq, record.args));
    let CallArgs::Parsed { values, forward } = &call.args else {
        return Err(place(
            "a call an executor was asked to make has arguments that did not parse",
        ));
    };
    let Some((_, decl)) = plan.tool(&call.call.name) else {
        return Err(place(
            "a call an executor was asked to make names no tool of the plan",
        ));
    };
    let command = match (&decl.target, dispatch) {
        (ToolTarget::Process(process), Dispatch::Process) => {
            let mut argv = process.fixed_args.clone();
            for param in &decl.offer.params {
                let value = values
                    .iter()
                    .find(|(n, _)| *n == param.name)
                    .map(|(_, v)| v);
                argv.push(match (&param.ty, value) {
                    (ParamType::Str { .. }, Some(ArgValue::Str(s))) => s.clone(),
                    (ParamType::Int { .. }, Some(ArgValue::Int(n))) => n.to_string().into_bytes(),
                    (ParamType::Bool, Some(ArgValue::Bool(b))) => b.to_string().into_bytes(),
                    _ => {
                        return Err(place(
                            "a process call that ran has a parameter with no value of its type",
                        ))
                    }
                });
            }
            if argv_digest(&argv) != record.args {
                return Err(place(
                    "the argument vector rebuilt from the reply does not hash to the receipt's argument digest",
                ));
            }
            CommandBytes::Process {
                program: process.program.clone(),
                argv,
            }
        }
        (ToolTarget::Tool(tool), Dispatch::Tool { tool: sent, .. }) => {
            if tool != sent {
                return Err(place(
                    "the tool the receipt dispatched is not the tool the plan declares under this name",
                ));
            }
            if sha256(forward) != record.args {
                return Err(place(
                    "the forward bytes of the reply do not hash to the receipt's argument digest",
                ));
            }
            CommandBytes::Tool {
                tool: *tool,
                forward: forward.clone(),
            }
        }
        _ => {
            return Err(place(
                "the dispatch the receipt records does not fit the target the plan declares",
            ))
        }
    };
    Ok(command)
}

fn outcome_of(d: &Disposition) -> CallOutcome {
    match d {
        Disposition::Refused(r) => CallOutcome::Refused(*r),
        Disposition::Gated { kind, .. } => CallOutcome::Gated(*kind),
        Disposition::Ran {
            ended,
            output,
            output_len,
            ..
        } => CallOutcome::Ran {
            ended: *ended,
            output: *output,
            output_len: *output_len,
        },
        Disposition::ExecutorFailed { .. } => CallOutcome::ExecutorFailed,
        Disposition::Finished { summary, pass } => CallOutcome::Finished {
            summary: *summary,
            pass: *pass,
        },
        Disposition::FinishRefused { findings } => CallOutcome::FinishRefused {
            findings: *findings,
        },
        Disposition::Recalled { span, message } => CallOutcome::Recalled {
            span: *span,
            message: *message,
        },
    }
}

/// The facts of a verified chain. `log` is one this crate handed out (from a
/// run of the loop or [`LoopLog::read_verified`]), so its chain is checked;
/// `plan` must be the plan its `Open` entry names; `store` must hold every
/// reply, summary, finding and span the chain names.
pub fn facts<S: DeliverableStore + ?Sized>(
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<SitrepFacts, OmError> {
    let entries = log.entries();
    let Some(first) = entries.first() else {
        return Err(refuse("the chain holds no entry", "entries=0"));
    };
    let open_at = At::of(first);
    let (plan_digest, model, window) = match &first.body().kind {
        EntryKind::Open {
            plan,
            model,
            window,
        } => (*plan, *model, *window),
        EntryKind::Input { .. }
        | EntryKind::Intent { .. }
        | EntryKind::Turn(_)
        | EntryKind::Archive { .. }
        | EntryKind::Close { .. } => {
            return Err(refuse("the first entry is not an Open", "entry=0"));
        }
    };
    let given = sha256(&plan.encode());
    if given != plan_digest {
        return Err(refuse(
            "the plan is not the plan the chain opened with",
            format!("chain_plan={plan_digest}, given_plan={given}"),
        ));
    }
    let parts = plan.parts();
    let finish_name = parts
        .tools
        .iter()
        .find(|t| matches!(t.target, ToolTarget::Finish))
        .map(|t| t.offer.name.clone())
        .ok_or_else(|| refuse("the plan has no finish tool", "the plan check rules it out"))?;
    let finish_digest = sha256(&finish_name);
    let recall_name = parts
        .tools
        .iter()
        .find(|t| matches!(t.target, ToolTarget::Recall))
        .map(|t| t.offer.name.clone());

    let mut calls = Vec::new();
    let mut model_failures = Vec::new();
    let mut gate_rows: Vec<GateRow> = Vec::new();
    let mut commands = Vec::new();
    let mut archives = Vec::new();
    let mut intents: Vec<(u32, u32, Digest32, Digest32, At)> = Vec::new();
    let mut last_turn: Option<(&TurnBody, At)> = None;
    let mut last_reading: Option<(u64, At)> = None;
    let mut last_context: Option<(u32, u32, At)> = None;
    let mut shown_at: Option<At> = None;
    let mut first_request_seen = false;
    let mut close: Option<CloseFact> = None;

    for entry in entries {
        let at = At::of(entry);
        match &entry.body().kind {
            EntryKind::Open { .. } => {}
            EntryKind::Input { elapsed_millis, .. } => {
                last_reading = Some((*elapsed_millis, at));
            }
            EntryKind::Intent {
                turn,
                call,
                executor,
                args,
                ..
            } => intents.push((*turn, *call, *executor, *args, at)),
            EntryKind::Archive {
                turn,
                index,
                span,
                span_len,
                messages,
                pinned,
            } => {
                let recall_tool = recall_name.clone().ok_or_else(|| {
                    refuse(
                        "the chain holds an archive step and the plan has no recall tool",
                        format!("entry={}", at.seq),
                    )
                })?;
                let bytes = load(store, span, "archived span", &at)?;
                if bytes.len() as u64 != *span_len {
                    return Err(refuse(
                        "an archived span in the store is not the length its archive step recorded",
                        format!(
                            "entry={}, recorded={span_len}, stored={}",
                            at.seq,
                            bytes.len()
                        ),
                    ));
                }
                let held = decode_span(&bytes)?;
                if held.len() != *messages as usize {
                    return Err(refuse(
                        "an archived span holds another number of messages than its archive step recorded",
                        format!("entry={}, recorded={messages}, stored={}", at.seq, held.len()),
                    ));
                }
                archives.push(ArchiveFact {
                    index: *index,
                    turn: *turn,
                    span: *span,
                    span_len: *span_len,
                    messages: *messages,
                    pinned: *pinned,
                    recall_tool,
                    at,
                });
            }
            EntryKind::Turn(t) => {
                if !first_request_seen && t.request_len > 0 {
                    first_request_seen = true;
                    let bytes = load(store, &t.request, "request", &at)?;
                    let request = ModelRequest::decode(&bytes)?;
                    let holds = request
                        .messages
                        .iter()
                        .any(|m| matches!(m, Message::User(text) if *text == parts.task));
                    if !holds {
                        return Err(refuse(
                            "the first request the model was sent does not hold the plan's task as a user message",
                            format!("entry={}, request={}", at.seq, t.request),
                        ));
                    }
                    shown_at = Some(at);
                }
                for (i, kind) in t.failures.iter().enumerate() {
                    model_failures.push(ModelFailureFact {
                        turn: t.turn,
                        attempt: i as u32 + 1,
                        kind: *kind,
                        gave_up: i + 1 == t.failures.len() && t.reply.is_none(),
                        at,
                    });
                }
                let reply = match &t.reply {
                    None => {
                        if !t.calls.is_empty() {
                            return Err(refuse(
                                "a turn receipt records calls and no reply",
                                format!("entry={}, calls={}", at.seq, t.calls.len()),
                            ));
                        }
                        None
                    }
                    Some(r) => {
                        last_context = Some((r.usage.prompt_tokens, r.usage.completion_tokens, at));
                        let bytes = load(store, &r.digest, "reply", &at)?;
                        if bytes.len() as u64 != r.len {
                            return Err(refuse(
                                "a reply in the store is not the length its turn receipt recorded",
                                format!(
                                    "entry={}, recorded={}, stored={}",
                                    at.seq,
                                    r.len,
                                    bytes.len()
                                ),
                            ));
                        }
                        Some(ModelReply::decode(&bytes)?)
                    }
                };
                if let Some(reply) = &reply {
                    if reply.calls.len() != t.calls.len() {
                        return Err(refuse(
                            "a turn receipt's call records do not line up with its reply's calls",
                            format!(
                                "entry={}, records={}, reply_calls={}",
                                at.seq,
                                t.calls.len(),
                                reply.calls.len()
                            ),
                        ));
                    }
                }
                for (i, record) in t.calls.iter().enumerate() {
                    let index = i as u32;
                    let Some(native) = reply.as_ref().and_then(|r| r.calls.get(i)) else {
                        return Err(refuse(
                            "a call record has no call in its reply",
                            format!("entry={}, call={index}", at.seq),
                        ));
                    };
                    if sha256(&native.call.id) != record.id
                        || sha256(&native.call.name) != record.name
                    {
                        return Err(refuse(
                            "a call record's id or name is not the reply's call at the same index",
                            format!("entry={}, call={index}", at.seq),
                        ));
                    }
                    let outcome = outcome_of(&record.disposition);
                    match &record.disposition {
                        Disposition::Ran { dispatch, .. }
                        | Disposition::ExecutorFailed { dispatch, .. } => {
                            let intent = intents
                                .iter()
                                .find(|(it, ic, _, _, _)| *it == t.turn && *ic == index)
                                .copied()
                                .ok_or_else(|| {
                                    refuse(
                                        "a call an executor was asked to make has no intent entry",
                                        format!("entry={}, turn={}, call={index}", at.seq, t.turn),
                                    )
                                })?;
                            if intent.3 != record.args {
                                return Err(refuse(
                                    "a call's intent entry names other arguments than its record",
                                    format!("entry={}, intent={}", at.seq, intent.4.seq),
                                ));
                            }
                            commands.push(CommandFact {
                                turn: t.turn,
                                index,
                                args: record.args,
                                command: command_bytes(plan, native, record, dispatch, &at)?,
                                intent_at: intent.4,
                                at,
                            });
                        }
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. }
                        | Disposition::Recalled { .. } => {}
                    }
                    if record.name == finish_digest {
                        let detail = match &record.disposition {
                            Disposition::Finished {
                                summary,
                                pass: Some(pass),
                            } => GateDetail::Passed {
                                summary: *summary,
                                pass: *pass,
                            },
                            Disposition::Finished {
                                summary,
                                pass: None,
                            } => GateDetail::Claimed { summary: *summary },
                            Disposition::FinishRefused { findings } => GateDetail::Refused {
                                findings: *findings,
                                text: load(store, findings, "verifier findings", &at)?,
                            },
                            Disposition::Refused(r) => GateDetail::NotReached(*r),
                            Disposition::Gated { .. }
                            | Disposition::Ran { .. }
                            | Disposition::ExecutorFailed { .. }
                            | Disposition::Recalled { .. } => return Err(refuse(
                                "a call of the finish tool has a disposition a finish cannot have",
                                format!("entry={}, call={index}", at.seq),
                            )),
                        };
                        gate_rows.push(GateRow {
                            attempt: gate_rows.len() as u32 + 1,
                            turn: t.turn,
                            call: index,
                            detail,
                            at,
                        });
                    }
                    calls.push(CallFact {
                        turn: t.turn,
                        index,
                        tool: native.call.name.clone(),
                        id: record.id,
                        args: record.args,
                        shown: record.shown,
                        outcome,
                        at,
                    });
                }
                last_turn = Some((t, at));
            }
            EntryKind::Close {
                outcome,
                turns,
                tool_calls,
                tokens,
                summary,
            } => {
                let summary = match summary {
                    None => None,
                    Some(s) => Some(SummaryFact {
                        label: s.label,
                        digest: s.digest,
                        bytes: load(store, &s.digest, "close summary", &at)?,
                    }),
                };
                close = Some(CloseFact {
                    outcome: *outcome,
                    turns: *turns,
                    tool_calls: *tool_calls,
                    tokens: *tokens,
                    summary,
                    at,
                });
            }
        }
    }

    let turns_used = last_turn.map_or(0, |(t, _)| t.turn);
    let mut open = Vec::new();
    if close.is_none() {
        open.push(OpenItem::NoOutcome {
            at: entries.last().map_or(open_at, At::of),
        });
    }
    for (turn, call, executor, args, at) in &intents {
        if *turn > turns_used {
            open.push(OpenItem::CallWithoutResult {
                turn: *turn,
                call: *call,
                executor: *executor,
                args: *args,
                at: *at,
            });
        }
    }
    if let Some(last) = gate_rows.last() {
        if !last.detail.accepted() {
            open.push(OpenItem::FinishNotAccepted {
                attempt: last.attempt,
                verdict: last.detail.verdict(),
                at: last.at,
            });
        }
    }
    if let Some(c) = &close {
        if c.outcome != LoopOutcome::Finished {
            open.push(OpenItem::ClosedWithoutFinish {
                outcome: c.outcome,
                at: c.at,
            });
        }
    }

    let standing = StandingFact {
        turns_used,
        turns_max: parts.budget.max_turns,
        tool_calls_used: last_turn.map_or(0, |(t, _)| t.tool_calls_total),
        tool_calls_max: parts.budget.max_tool_calls,
        tokens_used: last_turn.map_or(0, |(t, _)| t.tokens_total),
        tokens_ceiling: match parts.budget.tokens {
            TokenCeiling::Unlimited => None,
            TokenCeiling::Limit(n) => Some(n),
        },
        idle_turns: last_turn.map_or(0, |(t, _)| t.idle_turns),
        idle_limit: parts.budget.idle_turn_limit,
        turn_at: last_turn.map(|(_, at)| at),
        elapsed_millis: last_reading.map(|(e, _)| e),
        wall_millis: parts.budget.wall_millis,
        reading_at: last_reading.map(|(_, at)| at),
        last_prompt_tokens: last_context.map(|(p, _, _)| p),
        last_completion_tokens: last_context.map(|(_, c, _)| c),
        context_at: last_context.map(|(_, _, at)| at),
        close,
    };

    Ok(SitrepFacts {
        head: log.head(),
        entries: entries.len() as u64,
        goal: GoalFact {
            text: parts.task.clone(),
            digest: sha256(&parts.task),
            at: open_at,
            shown_at,
        },
        plan: PlanFact {
            digest: plan_digest,
            model,
            window,
            at: open_at,
        },
        standing,
        calls,
        model_failures,
        gates: GateTable {
            finish_tool: finish_name,
            verifier: parts.verifier.as_ref().map(|v| v.name.clone()),
            rows: gate_rows,
        },
        commands,
        archives,
        open,
    })
}

// ------------------------------------------------------------- the encoding

struct Enc(Vec<u8>);

impl Enc {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn count(&mut self, n: usize) {
        self.u32(n as u32);
    }
    fn bytes(&mut self, v: &[u8]) {
        self.count(v.len());
        self.0.extend_from_slice(v);
    }
    fn digest(&mut self, d: &Digest32) {
        self.0.extend_from_slice(&d.0);
    }
    fn at(&mut self, at: &At) {
        self.u64(at.seq);
        self.digest(&at.receipt);
    }
    fn opt<T>(&mut self, v: &Option<T>, mut f: impl FnMut(&mut Enc, &T)) {
        match v {
            None => self.u8(0x01),
            Some(x) => {
                self.u8(0x02);
                f(self, x);
            }
        }
    }
}

fn failure_tag(k: ModelFailureKind) -> u8 {
    match k {
        ModelFailureKind::RateLimited => 0x01,
        ModelFailureKind::ServerError => 0x02,
        ModelFailureKind::Connection => 0x03,
        ModelFailureKind::TimedOut => 0x04,
        ModelFailureKind::Unsupported => 0x05,
        ModelFailureKind::BadRequest => 0x06,
        ModelFailureKind::Auth => 0x07,
        ModelFailureKind::ContextLength => 0x08,
        ModelFailureKind::Malformed => 0x09,
        ModelFailureKind::Unrenderable => 0x0a,
    }
}

fn put_outcome(e: &mut Enc, o: &LoopOutcome) {
    match o {
        LoopOutcome::Finished => e.u8(0x01),
        LoopOutcome::IdleLimit => e.u8(0x02),
        LoopOutcome::TurnLimit => e.u8(0x03),
        LoopOutcome::TokenCeiling => e.u8(0x04),
        LoopOutcome::TimeBudget => e.u8(0x05),
        LoopOutcome::ToolCallLimit => e.u8(0x06),
        LoopOutcome::ContextWindow => e.u8(0x07),
        LoopOutcome::Cancelled => e.u8(0x08),
        LoopOutcome::ModelFailed(k) => {
            e.u8(0x09);
            e.u8(failure_tag(*k));
        }
    }
}

fn put_ended(e: &mut Enc, ended: &Ended) {
    match ended {
        Ended::Exited(code) => {
            e.u8(0x01);
            e.i32(*code);
        }
        Ended::Signaled => e.u8(0x02),
        Ended::TimedOut => e.u8(0x03),
        Ended::OutputLimit => e.u8(0x04),
        Ended::ToolReturned => e.u8(0x05),
        Ended::ToolFailed => e.u8(0x06),
    }
}

fn gate_kind_tag(k: RefusalKind) -> u8 {
    match k {
        RefusalKind::NoGrant => 0x01,
        RefusalKind::GrantExhausted => 0x02,
        RefusalKind::ExecutorNotAttached => 0x03,
        RefusalKind::ToolNotOffered => 0x04,
        RefusalKind::ExecutorFailed => 0x05,
    }
}

fn put_refusal(e: &mut Enc, r: &CallRefusal) {
    match r {
        CallRefusal::UnknownTool => e.u8(0x01),
        CallRefusal::ArgsMalformed(f) => {
            e.u8(0x02);
            e.u8(match f {
                ArgFault::NotJson => 0x01,
                ArgFault::NotObject => 0x02,
                ArgFault::DuplicateName => 0x03,
            });
        }
        CallRefusal::Schema { field, why } => {
            e.u8(0x03);
            e.digest(field);
            e.u8(match why {
                SchemaWhy::Missing => 0x01,
                SchemaWhy::Unknown => 0x02,
                SchemaWhy::WrongType => 0x03,
                SchemaWhy::OutOfRange => 0x04,
                SchemaWhy::TooLong => 0x05,
                SchemaWhy::NotText => 0x06,
            });
        }
        CallRefusal::FinishBesideOthers => e.u8(0x04),
        CallRefusal::ReplyTruncated => e.u8(0x05),
        CallRefusal::CallBudget => e.u8(0x06),
        CallRefusal::ToolBudget => e.u8(0x07),
        CallRefusal::Denied { argument } => {
            e.u8(0x08);
            e.u32(*argument);
        }
        CallRefusal::Skipped(c) => {
            e.u8(0x09);
            e.u8(match c {
                SkipCause::TimeUp => 0x01,
                SkipCause::Cancelled => 0x02,
                SkipCause::TokenCeiling => 0x03,
            });
        }
        CallRefusal::NoSuchArchive => e.u8(0x0a),
    }
}

fn label_tag(l: SummaryLabel) -> u8 {
    match l {
        SummaryLabel::FinishClaim => 0x01,
        SummaryLabel::PartialLastText => 0x02,
        SummaryLabel::TimeSummary => 0x03,
    }
}

fn verdict_tag(v: GateVerdict) -> u8 {
    match v {
        GateVerdict::Pass => 0x01,
        GateVerdict::Fail => 0x02,
        GateVerdict::NotJudged => 0x03,
    }
}

fn put_call_outcome(e: &mut Enc, o: &CallOutcome) {
    match o {
        CallOutcome::Ran {
            ended,
            output,
            output_len,
        } => {
            e.u8(0x01);
            put_ended(e, ended);
            e.digest(output);
            e.u64(*output_len);
        }
        CallOutcome::ExecutorFailed => e.u8(0x02),
        CallOutcome::Refused(r) => {
            e.u8(0x03);
            put_refusal(e, r);
        }
        CallOutcome::Gated(k) => {
            e.u8(0x04);
            e.u8(gate_kind_tag(*k));
        }
        CallOutcome::Finished { summary, pass } => {
            e.u8(0x05);
            e.digest(summary);
            e.opt(pass, |e, p| e.digest(p));
        }
        CallOutcome::FinishRefused { findings } => {
            e.u8(0x06);
            e.digest(findings);
        }
        CallOutcome::Recalled { span, message } => {
            e.u8(0x07);
            e.digest(span);
            e.u32(*message);
        }
    }
}

impl SitrepFacts {
    /// The canonical bytes:
    ///
    /// ```text
    /// facts    = "om-sitrep-facts" (15 bytes) version:u16 (=1)
    ///            head:digest entries:u64
    ///            goal plan standing
    ///            call_count:u32 call*  failure_count:u32 failure*
    ///            gates  command_count:u32 command*
    ///            archive_count:u32 archive*  open_count:u32 open*
    /// at       = seq:u64 receipt:digest
    /// goal     = text:bytes digest:digest at shown:opt(at)
    /// plan     = digest:digest model:digest window:u32 at
    /// standing = turns_used:u32 turns_max:u32 tool_calls_used:u32 tool_calls_max:u32
    ///            tokens_used:u64 ceiling:opt(u64) idle:u32 idle_limit:u32 turn_at:opt(at)
    ///            elapsed:opt(u64) wall:u64 reading_at:opt(at)
    ///            prompt:opt(u32) completion:opt(u32) context_at:opt(at) close:opt(close)
    /// close    = outcome turns:u32 tool_calls:u32 tokens:u64
    ///            summary:opt(label:u8 digest:digest bytes:bytes) at
    /// call     = turn:u32 index:u32 tool:bytes id:digest args:digest shown:digest outcome at
    /// failure  = turn:u32 attempt:u32 kind:u8 gave_up:bool at
    /// gates    = finish_tool:bytes verifier:opt(bytes) row_count:u32 row*
    /// row      = attempt:u32 turn:u32 call:u32 verdict:u8 detail at
    /// detail   = 0x01 summary:digest pass:digest | 0x02 summary:digest
    ///          | 0x03 findings:digest text:bytes | 0x04 refusal
    /// command  = turn:u32 index:u32 args:digest bytes intent_at:at at
    /// bytes    = 0x01 program:bytes argc:u32 arg:bytes* | 0x02 name:digest schema:digest forward:bytes
    /// archive  = index:u32 turn:u32 span:digest span_len:u64 messages:u32 pinned:digest
    ///            recall_tool:bytes at
    /// open     = 0x01 at | 0x02 turn:u32 call:u32 executor:digest args:digest at
    ///          | 0x03 attempt:u32 verdict:u8 at | 0x04 outcome at
    /// ```
    ///
    /// The tags of outcomes, refusals, endings and failure kinds are this
    /// encoding's own, listed in the code beside each match.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc(Vec::new());
        e.0.extend_from_slice(SITREP_MAGIC);
        e.u16(SITREP_VERSION);
        e.digest(&self.head);
        e.u64(self.entries);

        let g = &self.goal;
        e.bytes(&g.text);
        e.digest(&g.digest);
        e.at(&g.at);
        e.opt(&g.shown_at, |e, a| e.at(a));

        let p = &self.plan;
        e.digest(&p.digest);
        e.digest(&p.model);
        e.u32(p.window);
        e.at(&p.at);

        let s = &self.standing;
        e.u32(s.turns_used);
        e.u32(s.turns_max);
        e.u32(s.tool_calls_used);
        e.u32(s.tool_calls_max);
        e.u64(s.tokens_used);
        e.opt(&s.tokens_ceiling, |e, v| e.u64(*v));
        e.u32(s.idle_turns);
        e.u32(s.idle_limit);
        e.opt(&s.turn_at, |e, a| e.at(a));
        e.opt(&s.elapsed_millis, |e, v| e.u64(*v));
        e.u64(s.wall_millis);
        e.opt(&s.reading_at, |e, a| e.at(a));
        e.opt(&s.last_prompt_tokens, |e, v| e.u32(*v));
        e.opt(&s.last_completion_tokens, |e, v| e.u32(*v));
        e.opt(&s.context_at, |e, a| e.at(a));
        e.opt(&s.close, |e, c| {
            put_outcome(e, &c.outcome);
            e.u32(c.turns);
            e.u32(c.tool_calls);
            e.u64(c.tokens);
            e.opt(&c.summary, |e, s| {
                e.u8(label_tag(s.label));
                e.digest(&s.digest);
                e.bytes(&s.bytes);
            });
            e.at(&c.at);
        });

        e.count(self.calls.len());
        for c in &self.calls {
            e.u32(c.turn);
            e.u32(c.index);
            e.bytes(&c.tool);
            e.digest(&c.id);
            e.digest(&c.args);
            e.digest(&c.shown);
            put_call_outcome(&mut e, &c.outcome);
            e.at(&c.at);
        }

        e.count(self.model_failures.len());
        for f in &self.model_failures {
            e.u32(f.turn);
            e.u32(f.attempt);
            e.u8(failure_tag(f.kind));
            e.bool(f.gave_up);
            e.at(&f.at);
        }

        e.bytes(&self.gates.finish_tool);
        e.opt(&self.gates.verifier, |e, v| e.bytes(v));
        e.count(self.gates.rows.len());
        for r in &self.gates.rows {
            e.u32(r.attempt);
            e.u32(r.turn);
            e.u32(r.call);
            e.u8(verdict_tag(r.detail.verdict()));
            match &r.detail {
                GateDetail::Passed { summary, pass } => {
                    e.u8(0x01);
                    e.digest(summary);
                    e.digest(pass);
                }
                GateDetail::Claimed { summary } => {
                    e.u8(0x02);
                    e.digest(summary);
                }
                GateDetail::Refused { findings, text } => {
                    e.u8(0x03);
                    e.digest(findings);
                    e.bytes(text);
                }
                GateDetail::NotReached(refusal) => {
                    e.u8(0x04);
                    put_refusal(&mut e, refusal);
                }
            }
            e.at(&r.at);
        }

        e.count(self.commands.len());
        for c in &self.commands {
            e.u32(c.turn);
            e.u32(c.index);
            e.digest(&c.args);
            match &c.command {
                CommandBytes::Process { program, argv } => {
                    e.u8(0x01);
                    e.bytes(program);
                    e.count(argv.len());
                    for a in argv {
                        e.bytes(a);
                    }
                }
                CommandBytes::Tool { tool, forward } => {
                    e.u8(0x02);
                    e.digest(&tool.name);
                    e.digest(&tool.schema);
                    e.bytes(forward);
                }
            }
            e.at(&c.intent_at);
            e.at(&c.at);
        }

        e.count(self.archives.len());
        for a in &self.archives {
            e.u32(a.index);
            e.u32(a.turn);
            e.digest(&a.span);
            e.u64(a.span_len);
            e.u32(a.messages);
            e.digest(&a.pinned);
            e.bytes(&a.recall_tool);
            e.at(&a.at);
        }

        e.count(self.open.len());
        for o in &self.open {
            match o {
                OpenItem::NoOutcome { at } => {
                    e.u8(0x01);
                    e.at(at);
                }
                OpenItem::CallWithoutResult {
                    turn,
                    call,
                    executor,
                    args,
                    at,
                } => {
                    e.u8(0x02);
                    e.u32(*turn);
                    e.u32(*call);
                    e.digest(executor);
                    e.digest(args);
                    e.at(at);
                }
                OpenItem::FinishNotAccepted {
                    attempt,
                    verdict,
                    at,
                } => {
                    e.u8(0x03);
                    e.u32(*attempt);
                    e.u8(verdict_tag(*verdict));
                    e.at(at);
                }
                OpenItem::ClosedWithoutFinish { outcome, at } => {
                    e.u8(0x04);
                    put_outcome(&mut e, outcome);
                    e.at(at);
                }
            }
        }
        e.0
    }

    /// SHA-256 of [`SitrepFacts::encode`].
    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }

    /// The failures, oldest first: each failed or refused call and each
    /// failed model attempt, in chain order (a turn's model failures come
    /// before its calls, as the loop made them). [`render`] shows the most
    /// recent first and names a cut by these indices.
    pub fn failures(&self) -> Vec<FailureRef> {
        let mut out = Vec::new();
        let mut f = 0;
        for (i, c) in self.calls.iter().enumerate() {
            while f < self.model_failures.len() && self.model_failures[f].turn <= c.turn {
                out.push(FailureRef::Model(f));
                f += 1;
            }
            if c.outcome.class() != CallClass::Ran {
                out.push(FailureRef::Call(i));
            }
        }
        while f < self.model_failures.len() {
            out.push(FailureRef::Model(f));
            f += 1;
        }
        out
    }
}

/// One failure, by its index in [`SitrepFacts::calls`] or
/// [`SitrepFacts::model_failures`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureRef {
    Call(usize),
    Model(usize),
}

// ---------------------------------------------------------------- verify

fn differ(fact: String) -> OmError {
    refuse(
        "a fact differs from what the record proves",
        format!("fact={fact}"),
    )
}

macro_rules! same {
    ($name:expr, $held:expr, $derived:expr, $($field:ident),+) => {
        $(
            if $held.$field != $derived.$field {
                return Err(differ(format!("{}.{}", $name, stringify!($field))));
            }
        )+
    };
}

fn same_list<T: PartialEq>(
    name: &str,
    held: &[T],
    derived: &[T],
    item: impl Fn(&str, &T, &T) -> Result<(), OmError>,
) -> Result<(), OmError> {
    if held.len() != derived.len() {
        return Err(refuse(
            "a fact differs from what the record proves",
            format!(
                "fact={name}, held_items={}, recorded_items={}",
                held.len(),
                derived.len()
            ),
        ));
    }
    for (i, (h, d)) in held.iter().zip(derived).enumerate() {
        if h != d {
            item(&format!("{name}[{i}]"), h, d)?;
            return Err(differ(format!("{name}[{i}]")));
        }
    }
    Ok(())
}

/// Derives the facts of the record again and compares them with `held`.
/// The first fact that differs is named (`goal.text`, `calls[3].outcome`,
/// `gates.rows[0].detail`, ...); a record that does not give facts returns
/// its own error.
pub fn verify<S: DeliverableStore + ?Sized>(
    held: &SitrepFacts,
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<(), OmError> {
    let d = facts(log, plan, store)?;
    same!("chain", held, d, head, entries);
    same!("goal", held.goal, d.goal, text, digest, at, shown_at);
    same!("plan", held.plan, d.plan, digest, model, window, at);
    same!(
        "standing",
        held.standing,
        d.standing,
        turns_used,
        turns_max,
        tool_calls_used,
        tool_calls_max,
        tokens_used,
        tokens_ceiling,
        idle_turns,
        idle_limit,
        turn_at,
        elapsed_millis,
        wall_millis,
        reading_at,
        last_prompt_tokens,
        last_completion_tokens,
        context_at,
        close
    );
    same_list("calls", &held.calls, &d.calls, |n, h, d| {
        same!(n, h, d, turn, index, tool, id, args, shown, outcome, at);
        Ok(())
    })?;
    same_list(
        "model_failures",
        &held.model_failures,
        &d.model_failures,
        |n, h, d| {
            same!(n, h, d, turn, attempt, kind, gave_up, at);
            Ok(())
        },
    )?;
    same!("gates", held.gates, d.gates, finish_tool, verifier);
    same_list("gates.rows", &held.gates.rows, &d.gates.rows, |n, h, d| {
        same!(n, h, d, attempt, turn, call, detail, at);
        Ok(())
    })?;
    same_list("commands", &held.commands, &d.commands, |n, h, d| {
        same!(n, h, d, turn, index, args, command, intent_at, at);
        Ok(())
    })?;
    same_list("archives", &held.archives, &d.archives, |n, h, d| {
        same!(
            n,
            h,
            d,
            index,
            turn,
            span,
            span_len,
            messages,
            pinned,
            recall_tool,
            at
        );
        Ok(())
    })?;
    same_list("open", &held.open, &d.open, |_, _, _| Ok(()))?;
    // Every field is compared above; this is the whole value, so a field
    // added to the facts and left out of the lists above still fails here.
    if *held != d {
        return Err(differ("facts".to_string()));
    }
    Ok(())
}

// ---------------------------------------------------------------- render

/// One cut the rendering made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The section's name, as in the text (`open`, `failures`, `calls`, ...).
    pub section: &'static str,
    /// Items cut, of `of` in the section; the cut ones are the section's
    /// indices `first..=last`.
    pub cut: usize,
    pub of: usize,
    pub first: usize,
    pub last: usize,
    /// The chain entries that prove the cut items: sequence numbers.
    pub entries_first: u64,
    pub entries_last: u64,
}

/// The text injected after a reset, and what was cut from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    pub cuts: Vec<Cut>,
    /// SHA-256 of the facts rendered; every cut notice names it.
    pub facts: Digest32,
}

/// A byte string for the text: quoted with Rust's escapes when it is UTF-8
/// (deterministic, no locale), described when it is not (never repaired).
fn quote(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(t) => format!("{t:?}"),
        Err(_) => format!(
            "(not UTF-8: {} bytes, sha256={})",
            bytes.len(),
            sha256(bytes)
        ),
    }
}

fn at_text(at: &At) -> String {
    format!("entry {} {}", at.seq, at.receipt)
}

fn failure_name(k: ModelFailureKind) -> &'static str {
    match k {
        ModelFailureKind::RateLimited => "rate_limited",
        ModelFailureKind::ServerError => "server_error",
        ModelFailureKind::Connection => "connection",
        ModelFailureKind::TimedOut => "timed_out",
        ModelFailureKind::Unsupported => "unsupported",
        ModelFailureKind::BadRequest => "bad_request",
        ModelFailureKind::Auth => "auth",
        ModelFailureKind::ContextLength => "context_length",
        ModelFailureKind::Malformed => "malformed",
        ModelFailureKind::Unrenderable => "unrenderable",
    }
}

fn outcome_name(o: &LoopOutcome) -> String {
    match o {
        LoopOutcome::Finished => "finished".to_string(),
        LoopOutcome::IdleLimit => "idle_limit".to_string(),
        LoopOutcome::TurnLimit => "turn_limit".to_string(),
        LoopOutcome::TokenCeiling => "token_ceiling".to_string(),
        LoopOutcome::TimeBudget => "time_budget".to_string(),
        LoopOutcome::ToolCallLimit => "tool_call_limit".to_string(),
        LoopOutcome::ContextWindow => "context_window".to_string(),
        LoopOutcome::Cancelled => "cancelled".to_string(),
        LoopOutcome::ModelFailed(k) => format!("model_failed_{}", failure_name(*k)),
    }
}

fn refusal_name(r: &CallRefusal) -> String {
    match r {
        CallRefusal::UnknownTool => "unknown_tool".to_string(),
        CallRefusal::ArgsMalformed(f) => match f {
            ArgFault::NotJson => "args_not_json",
            ArgFault::NotObject => "args_not_object",
            ArgFault::DuplicateName => "args_duplicate_name",
        }
        .to_string(),
        CallRefusal::Schema { field, why } => format!(
            "schema_{} field_sha256={field}",
            match why {
                SchemaWhy::Missing => "missing",
                SchemaWhy::Unknown => "unknown",
                SchemaWhy::WrongType => "wrong_type",
                SchemaWhy::OutOfRange => "out_of_range",
                SchemaWhy::TooLong => "too_long",
                SchemaWhy::NotText => "not_text",
            }
        ),
        CallRefusal::FinishBesideOthers => "finish_beside_others".to_string(),
        CallRefusal::ReplyTruncated => "reply_truncated".to_string(),
        CallRefusal::CallBudget => "call_budget".to_string(),
        CallRefusal::ToolBudget => "tool_budget".to_string(),
        CallRefusal::Denied { argument } => format!("denied argument={argument}"),
        CallRefusal::Skipped(c) => match c {
            SkipCause::TimeUp => "skipped_time_up",
            SkipCause::Cancelled => "skipped_cancelled",
            SkipCause::TokenCeiling => "skipped_token_ceiling",
        }
        .to_string(),
        CallRefusal::NoSuchArchive => "no_such_archive".to_string(),
    }
}

fn gate_kind_name(k: RefusalKind) -> &'static str {
    match k {
        RefusalKind::NoGrant => "no_grant",
        RefusalKind::GrantExhausted => "grant_exhausted",
        RefusalKind::ExecutorNotAttached => "executor_not_attached",
        RefusalKind::ToolNotOffered => "tool_not_offered",
        RefusalKind::ExecutorFailed => "executor_failed",
    }
}

fn ended_name(e: &Ended) -> String {
    match e {
        Ended::Exited(c) => format!("exited {c}"),
        Ended::Signaled => "signaled".to_string(),
        Ended::TimedOut => "timed_out".to_string(),
        Ended::OutputLimit => "output_limit".to_string(),
        Ended::ToolReturned => "tool_returned".to_string(),
        Ended::ToolFailed => "tool_failed".to_string(),
    }
}

fn verdict_name(v: GateVerdict) -> &'static str {
    match v {
        GateVerdict::Pass => "pass",
        GateVerdict::Fail => "fail",
        GateVerdict::NotJudged => "not judged",
    }
}

fn class_name(c: CallClass) -> &'static str {
    match c {
        CallClass::Ran => "ran",
        CallClass::Failed => "failed",
        CallClass::Refused => "refused",
    }
}

fn call_line(c: &CallFact) -> String {
    let detail = match &c.outcome {
        CallOutcome::Ran {
            ended,
            output,
            output_len,
        } => format!(
            "{}; result sha256={output} ({output_len} bytes)",
            ended_name(ended)
        ),
        CallOutcome::ExecutorFailed => "the executor could not make it".to_string(),
        CallOutcome::Refused(r) => format!("refused by the loop: {}", refusal_name(r)),
        CallOutcome::Gated(k) => format!("refused at the gate: {}", gate_kind_name(*k)),
        CallOutcome::Finished { summary, pass } => match pass {
            Some(p) => format!("finish passed; summary sha256={summary}; pass sha256={p}"),
            None => format!("finish claimed; summary sha256={summary}"),
        },
        CallOutcome::FinishRefused { findings } => {
            format!("finish refused by the verifier; findings sha256={findings}")
        }
        CallOutcome::Recalled { span, message } => {
            format!("recalled message {message} of span sha256={span}")
        }
    };
    format!(
        "  turn {} call {} {}: {}: {}; args sha256={}; shown sha256={}; {}\n",
        c.turn,
        c.index,
        quote(&c.tool),
        class_name(c.outcome.class()),
        detail,
        c.args,
        c.shown,
        at_text(&c.at)
    )
}

fn model_failure_line(f: &ModelFailureFact) -> String {
    format!(
        "  turn {} model attempt {}: {}{}; {}\n",
        f.turn,
        f.attempt,
        failure_name(f.kind),
        if f.gave_up {
            " (no attempt followed)"
        } else {
            ""
        },
        at_text(&f.at)
    )
}

fn gate_line(r: &GateRow) -> String {
    let detail = match &r.detail {
        GateDetail::Passed { summary, pass } => {
            format!("summary sha256={summary}; pass receipt sha256={pass}")
        }
        GateDetail::Claimed { summary } => {
            format!("claimed, no verifier; summary sha256={summary}")
        }
        GateDetail::Refused { findings, text } => {
            format!("findings sha256={findings} ({} bytes)", text.len())
        }
        GateDetail::NotReached(refusal) => {
            format!(
                "refused by the loop before any verifier: {}",
                refusal_name(refusal)
            )
        }
    };
    format!(
        "  attempt {} (turn {} call {}): {}; {}; {}\n",
        r.attempt,
        r.turn,
        r.call,
        verdict_name(r.detail.verdict()),
        detail,
        at_text(&r.at)
    )
}

fn open_line(o: &OpenItem) -> String {
    match o {
        OpenItem::NoOutcome { at } => format!(
            "  the chain has no Close entry: the run was cut off; last {}\n",
            at_text(at)
        ),
        OpenItem::CallWithoutResult {
            turn,
            call,
            executor,
            args,
            at,
        } => format!(
            "  turn {turn} call {call} was about to be made and has no recorded result; executor sha256={executor}; args sha256={args}; {}\n",
            at_text(at)
        ),
        OpenItem::FinishNotAccepted {
            attempt,
            verdict,
            at,
        } => format!(
            "  finish attempt {attempt} was not accepted ({}) and no later attempt was made; {}\n",
            verdict_name(*verdict),
            at_text(at)
        ),
        OpenItem::ClosedWithoutFinish { outcome, at } => format!(
            "  the run closed without a finish: outcome {}; {}\n",
            outcome_name(outcome),
            at_text(at)
        ),
    }
}

fn open_at(o: &OpenItem) -> At {
    match o {
        OpenItem::NoOutcome { at }
        | OpenItem::CallWithoutResult { at, .. }
        | OpenItem::FinishNotAccepted { at, .. }
        | OpenItem::ClosedWithoutFinish { at, .. } => *at,
    }
}

fn command_line(c: &CommandFact) -> String {
    let bytes = match &c.command {
        CommandBytes::Process { program, argv } => format!(
            "process {} [{}]",
            quote(program),
            argv.iter().map(|a| quote(a)).collect::<Vec<_>>().join(", ")
        ),
        CommandBytes::Tool { tool, forward } => format!(
            "tool name sha256={} schema sha256={} sent {}",
            tool.name,
            tool.schema,
            quote(forward)
        ),
    };
    format!(
        "  turn {} call {}: {}; args sha256={}; intent {}; outcome {}\n",
        c.turn,
        c.index,
        bytes,
        c.args,
        at_text(&c.intent_at),
        at_text(&c.at)
    )
}

fn archive_line(a: &ArchiveFact) -> String {
    format!(
        "  archive {} (turn {}): {} messages, span sha256={} ({} bytes); recall with {}(archive={}, message=0..={}); {}\n",
        a.index,
        a.turn,
        a.messages,
        a.span,
        a.span_len,
        String::from_utf8_lossy(&a.recall_tool),
        a.index,
        a.messages.saturating_sub(1),
        at_text(&a.at)
    )
}

fn left(max: u64, used: u64) -> u64 {
    max.saturating_sub(used)
}

/// The standing lines, each with the entry that proves it.
fn standing_lines(f: &SitrepFacts) -> Vec<(String, At)> {
    let s = &f.standing;
    let mut out = Vec::new();
    let turn_at = s.turn_at.unwrap_or(f.plan.at);
    match &s.close {
        Some(c) => out.push((
            format!(
                "  outcome {}: turns {}, tool calls {}, tokens {}; {}\n",
                outcome_name(&c.outcome),
                c.turns,
                c.tool_calls,
                c.tokens,
                at_text(&c.at)
            ),
            c.at,
        )),
        None => out.push((
            "  outcome: none recorded (no Close entry)\n".to_string(),
            f.plan.at,
        )),
    }
    out.push((
        format!(
            "  turns: {} used of {}, {} left; {}\n",
            s.turns_used,
            s.turns_max,
            left(u64::from(s.turns_max), u64::from(s.turns_used)),
            at_text(&turn_at)
        ),
        turn_at,
    ));
    out.push((
        format!(
            "  tool calls: {} used of {}, {} left; {}\n",
            s.tool_calls_used,
            s.tool_calls_max,
            left(u64::from(s.tool_calls_max), u64::from(s.tool_calls_used)),
            at_text(&turn_at)
        ),
        turn_at,
    ));
    out.push((
        match s.tokens_ceiling {
            None => format!(
                "  tokens: {} reported, no ceiling; {}\n",
                s.tokens_used,
                at_text(&turn_at)
            ),
            Some(c) => format!(
                "  tokens: {} reported of {}, {} left; {}\n",
                s.tokens_used,
                c,
                left(c, s.tokens_used),
                at_text(&turn_at)
            ),
        },
        turn_at,
    ));
    out.push((
        format!(
            "  idle turns in a row: {} of a limit of {}; {}\n",
            s.idle_turns,
            s.idle_limit,
            at_text(&turn_at)
        ),
        turn_at,
    ));
    match (s.elapsed_millis, s.reading_at) {
        (Some(e), Some(at)) => out.push((
            format!(
                "  wall: {e} ms at the last recorded reading, of {}, {} left at that reading; {}\n",
                s.wall_millis,
                left(s.wall_millis, e),
                at_text(&at)
            ),
            at,
        )),
        _ => out.push((
            format!("  wall: no reading recorded; budget {} ms\n", s.wall_millis),
            f.plan.at,
        )),
    }
    match (s.last_prompt_tokens, s.last_completion_tokens, s.context_at) {
        (Some(p), Some(c), Some(at)) => out.push((
            format!(
                "  context: the last reply reported {p} prompt and {c} completion tokens, window {}; {}\n",
                f.plan.window,
                at_text(&at)
            ),
            at,
        )),
        _ => out.push((
            format!(
                "  context: no reply recorded, window {}\n",
                f.plan.window
            ),
            f.plan.at,
        )),
    }
    if let Some(c) = &s.close {
        if let Some(sum) = &c.summary {
            let label = match sum.label {
                SummaryLabel::FinishClaim => "finish claim",
                SummaryLabel::PartialLastText => "last text, not a finish",
                SummaryLabel::TimeSummary => "time summary",
            };
            out.push((
                format!(
                    "  summary ({label}, a claim and not a verdict): {}; sha256={}\n",
                    quote(&sum.bytes),
                    sum.digest
                ),
                c.at,
            ));
        }
    }
    out
}

/// A section: its name, its title, and its items as (index in the facts'
/// list for that section, line, the entry that proves it), in the order
/// they are kept when the budget is short.
struct Section {
    name: &'static str,
    title: String,
    items: Vec<(usize, String, At)>,
}

fn header_line(s: &Section) -> String {
    format!("== {} ({})\n", s.title, s.items.len())
}

fn cut_line(
    name: &'static str,
    facts: &Digest32,
    cut: &[&(usize, String, At)],
    of: usize,
) -> (String, Cut) {
    let first = cut.iter().map(|c| c.0).min().unwrap_or(0);
    let last = cut.iter().map(|c| c.0).max().unwrap_or(0);
    let e_first = cut.iter().map(|c| c.2.seq).min().unwrap_or(0);
    let e_last = cut.iter().map(|c| c.2.seq).max().unwrap_or(0);
    let text = format!(
        "  cut: {} of {of} items, {name}[{first}..={last}]; recall: sitrep={facts} {name}[{first}..={last}], proven by chain entries {e_first}..={e_last}\n",
        cut.len()
    );
    (
        text,
        Cut {
            section: name,
            cut: cut.len(),
            of,
            first,
            last,
            entries_first: e_first,
            entries_last: e_last,
        },
    )
}

/// The text the harness injects after a reset, at most `budget_bytes`
/// bytes. Order: a header, the goal, the gate table (these three are never
/// cut), then open items, the most recent failures, the verifier's findings,
/// the standing, archives, commands, every call and every model failure.
/// Where a section does not fit, its lowest-priority items are cut (the
/// oldest, in every list but the open items and the standing, which keep
/// their record order) and one line says how many, their indices in the
/// facts, the facts digest and the chain entries that prove them.
///
/// The smallest budget is the header, the goal, the gate table and, for
/// every other section, the shorter of the whole section and its title with
/// the line announcing it cut whole: a budget below that is refused naming
/// the bytes needed, since a rendering that cut silently would break
/// H-SIT-3.
pub fn render(facts: &SitrepFacts, budget_bytes: usize) -> Result<Rendered, OmError> {
    let digest = facts.digest();
    let goal_text = std::str::from_utf8(&facts.goal.text).map_err(|_| {
        refuse(
            "the goal is not UTF-8 and cannot be injected as text",
            format!("goal_sha256={}", facts.goal.digest),
        )
    })?;
    let mut fixed = String::new();
    fixed.push_str(&format!(
        "SITUATION REPORT, harness facts: sitrep={digest} chain head={} ({} entries)\n",
        facts.head, facts.entries
    ));
    fixed.push_str(&format!(
        "== goal (sha256={}, {} bytes; plan sha256={}; {}{})\n",
        facts.goal.digest,
        facts.goal.text.len(),
        facts.plan.digest,
        at_text(&facts.goal.at),
        match &facts.goal.shown_at {
            Some(at) => format!("; first shown in {}", at_text(at)),
            None => "; no request recorded".to_string(),
        }
    ));
    fixed.push_str(goal_text);
    fixed.push('\n');
    fixed.push_str(&format!(
        "== gate table: finish tool {}, {} ({} attempts)\n",
        quote(&facts.gates.finish_tool),
        match &facts.gates.verifier {
            Some(v) => format!("verifier {}", quote(v)),
            None => "no verifier: a finish is a claim, not judged".to_string(),
        },
        facts.gates.rows.len()
    ));
    for r in &facts.gates.rows {
        fixed.push_str(&gate_line(r));
    }

    let mut sections = Vec::new();
    sections.push(Section {
        name: "open",
        title: "open items".to_string(),
        items: facts
            .open
            .iter()
            .enumerate()
            .map(|(i, o)| (i, open_line(o), open_at(o)))
            .collect(),
    });
    let failures = facts.failures();
    sections.push(Section {
        name: "failures",
        title: "most recent failures, newest first".to_string(),
        items: failures
            .iter()
            .enumerate()
            .rev()
            .map(|(i, f)| match f {
                FailureRef::Call(c) => {
                    let call = &facts.calls[*c];
                    (i, call_line(call), call.at)
                }
                FailureRef::Model(m) => {
                    let mf = &facts.model_failures[*m];
                    (i, model_failure_line(mf), mf.at)
                }
            })
            .collect(),
    });
    sections.push(Section {
        name: "gates.rows",
        title: "verifier findings, newest first".to_string(),
        items: facts
            .gates
            .rows
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(i, r)| match &r.detail {
                GateDetail::Refused { findings, text } => Some((
                    i,
                    format!(
                        "  attempt {} findings (sha256={findings}): {}\n",
                        r.attempt,
                        quote(text)
                    ),
                    r.at,
                )),
                GateDetail::Passed { .. }
                | GateDetail::Claimed { .. }
                | GateDetail::NotReached(_) => None,
            })
            .collect(),
    });
    sections.push(Section {
        name: "standing",
        title: "standing".to_string(),
        items: standing_lines(facts)
            .into_iter()
            .enumerate()
            .map(|(i, (line, at))| (i, line, at))
            .collect(),
    });
    sections.push(Section {
        name: "archives",
        title: "archives, newest first".to_string(),
        items: facts
            .archives
            .iter()
            .enumerate()
            .rev()
            .map(|(i, a)| (i, archive_line(a), a.at))
            .collect(),
    });
    sections.push(Section {
        name: "commands",
        title: "commands an executor was asked to make, newest first (bytes as recorded, not parsed; no file list: the record names no file)".to_string(),
        items: facts
            .commands
            .iter()
            .enumerate()
            .rev()
            .map(|(i, c)| (i, command_line(c), c.at))
            .collect(),
    });
    sections.push(Section {
        name: "calls",
        title: "tool calls, newest first".to_string(),
        items: facts
            .calls
            .iter()
            .enumerate()
            .rev()
            .map(|(i, c)| (i, call_line(c), c.at))
            .collect(),
    });
    sections.push(Section {
        name: "model_failures",
        title: "failed model attempts, newest first".to_string(),
        items: facts
            .model_failures
            .iter()
            .enumerate()
            .rev()
            .map(|(i, f)| (i, model_failure_line(f), f.at))
            .collect(),
    });

    // What each section costs at the least: the whole section, or its title
    // and the line announcing all its items cut, whichever is shorter.
    let reserve: Vec<usize> = sections
        .iter()
        .map(|s| {
            let head = header_line(s).len();
            let whole = head + s.items.iter().map(|i| i.1.len()).sum::<usize>();
            if s.items.is_empty() {
                return whole;
            }
            let all: Vec<&(usize, String, At)> = s.items.iter().collect();
            whole.min(head + cut_line(s.name, &digest, &all, s.items.len()).0.len())
        })
        .collect();
    let needed = fixed.len() + reserve.iter().sum::<usize>();
    if budget_bytes < needed {
        return Err(refuse(
            "the budget cannot hold the goal, the gate table and the notice of every cut",
            format!(
                "budget_bytes={budget_bytes}, needed={needed}, goal_and_gates={}",
                fixed.len()
            ),
        ));
    }

    let mut text = fixed;
    let mut cuts = Vec::new();
    let mut spare = budget_bytes - needed;
    for (s, own) in sections.iter().zip(&reserve) {
        let room = spare + own;
        let head = header_line(s);
        let whole: usize = head.len() + s.items.iter().map(|i| i.1.len()).sum::<usize>();
        if whole <= room {
            text.push_str(&head);
            for item in &s.items {
                text.push_str(&item.1);
            }
            spare = room - whole;
            continue;
        }
        // Keep the longest prefix (in keeping order) that fits beside its
        // cut notice; the notice for k kept is computed exactly.
        let mut best: Option<(usize, String, Cut)> = None;
        let mut used = head.len();
        for k in 0..s.items.len() {
            if k > 0 {
                used += s.items[k - 1].1.len();
            }
            let cut: Vec<&(usize, String, At)> = s.items[k..].iter().collect();
            let (line, c) = cut_line(s.name, &digest, &cut, s.items.len());
            if used + line.len() <= room {
                best = Some((k, line, c));
            } else {
                break;
            }
        }
        let Some((k, line, c)) = best else {
            return Err(refuse(
                "a section's cut notice does not fit its reserved bytes",
                format!("section={}", s.name),
            ));
        };
        text.push_str(&head);
        for item in &s.items[..k] {
            text.push_str(&item.1);
        }
        text.push_str(&line);
        let spent = head.len() + s.items[..k].iter().map(|i| i.1.len()).sum::<usize>() + line.len();
        spare = room - spent;
        cuts.push(c);
    }
    if text.len() > budget_bytes {
        return Err(refuse(
            "the rendering passed its budget",
            format!("budget_bytes={budget_bytes}, len={}", text.len()),
        ));
    }
    Ok(Rendered {
        text,
        cuts,
        facts: digest,
    })
}

// --------------------------------------------------------------- readback

/// The goal as the model restated it after a reset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestatedGoal {
    /// The goal's text, byte for byte.
    Text(Vec<u8>),
    /// The goal's SHA-256, copied from the report.
    Digest(Digest32),
}

/// One gate attempt as the model restated it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestatedGate {
    pub attempt: u32,
    pub verdict: GateVerdict,
}

/// What the model restates right after a reset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Restated {
    pub goal: RestatedGoal,
    /// Every finish attempt, in order.
    pub gates: Vec<RestatedGate>,
    /// The model's next step, free text. Never compared.
    pub next_step: String,
}

/// Compares a restatement with the facts. The goal must be the goal's bytes
/// exactly or its SHA-256 (see the module documentation for why nothing
/// looser); the gate table must list every attempt of the record, in order,
/// with its verdict, and nothing else. Every difference is named in the one
/// refusal.
pub fn readback(facts: &SitrepFacts, restated: &Restated) -> Result<(), OmError> {
    let mut diffs: Vec<String> = Vec::new();
    match &restated.goal {
        RestatedGoal::Digest(d) => {
            if *d != facts.goal.digest {
                diffs.push(format!(
                    "goal digest restated={d} recorded={}",
                    facts.goal.digest
                ));
            }
        }
        RestatedGoal::Text(t) => {
            if *t != facts.goal.text {
                let at = t
                    .iter()
                    .zip(&facts.goal.text)
                    .position(|(a, b)| a != b)
                    .unwrap_or_else(|| t.len().min(facts.goal.text.len()));
                diffs.push(format!(
                    "goal text differs at byte {at} (restated {} bytes, sha256={}; recorded {} bytes, sha256={})",
                    t.len(),
                    sha256(t),
                    facts.goal.text.len(),
                    facts.goal.digest
                ));
            }
        }
    }
    let rows = &facts.gates.rows;
    for (i, r) in rows.iter().enumerate() {
        match restated.gates.iter().position(|g| g.attempt == r.attempt) {
            None => diffs.push(format!(
                "gate attempt {} missing (recorded {})",
                r.attempt,
                verdict_name(r.detail.verdict())
            )),
            Some(p) => {
                let g = restated.gates[p];
                if g.verdict != r.detail.verdict() {
                    diffs.push(format!(
                        "gate attempt {} restated {} recorded {}",
                        r.attempt,
                        verdict_name(g.verdict),
                        verdict_name(r.detail.verdict())
                    ));
                }
                if p != i {
                    diffs.push(format!(
                        "gate attempt {} restated at position {p}, recorded at {i}",
                        r.attempt
                    ));
                }
            }
        }
    }
    for (j, g) in restated.gates.iter().enumerate() {
        if !rows.iter().any(|r| r.attempt == g.attempt) {
            diffs.push(format!(
                "gate attempt {} restated and not recorded",
                g.attempt
            ));
        } else if restated.gates[..j].iter().any(|x| x.attempt == g.attempt) {
            diffs.push(format!("gate attempt {} restated twice", g.attempt));
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(refuse(
            "the restatement differs from the record",
            diffs.join("; "),
        ))
    }
}
