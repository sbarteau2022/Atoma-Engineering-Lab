//! The loop: one state machine, used live and in replay.
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! [`run_loop`] asks the model, validates the native calls it answers with
//! against the declared schema and the capability gate, dispatches them one at
//! a time in the model's order, feeds the results back, enforces the one
//! budget, and ends with exactly one typed outcome. It reads no clock. It
//! writes no file unless a trace is attached for this thread
//! ([`crate::trace`]), and then only the step digests (and, when the file
//! was attached with a vocabulary, the token ids a model port noted). The model, the tools
//! and the clock are the three ports of [`super::ports`], and every reading
//! it acts on is written into the chain as an `Input` entry first.
//!
//! # The order of a turn
//!
//! 1. The turn budget (C48): `max_turns` turns done is the outcome
//!    `TurnLimit`, before anything is read.
//! 2. A reading of the run control, recorded. A cancel is the outcome
//!    `Cancelled` (C74). A spent wall budget makes the one bounded summary
//!    turn (no tools offered, at most `summary_max_tokens`, one attempt) and
//!    ends with `TimeBudget` (C44 b).
//! 3. `max_tool_calls` calls dispatched is the outcome `ToolCallLimit`.
//! 4. The last reported prompt and completion tokens plus this turn's
//!    `max_output_tokens` is compared with the reported window. With an
//!    archive policy in the plan (packet PH-1), passing its
//!    `trigger_permille` archives: every message between the pinned head and
//!    the oldest of the last `keep_recent_turns` assistant messages (with the
//!    notices just before it) is stored, unchanged, as one span, a pointer
//!    notice joins the pinned head, and an `Archive` entry is minted. Passing
//!    `window_stop_permille` with nothing left to archive, or with no policy,
//!    is the outcome `ContextWindow` (C103 a, C60 b: nothing is dropped from
//!    the history; what is archived stays in the store and is recalled by
//!    pointer). Then the pinned head (system, task, pointers) is checked
//!    against its digest; a difference stops the run with an error.
//! 5. At most one lead notice: the one warning that time is nearly spent (C44
//!    b), else the first due scheduled notice (C12 b).
//! 6. The request is built, its encoding stored, and the model asked, with
//!    retries by policy for the four retryable kinds only (C54, C71). Each
//!    wait is asked of the run control and a reading follows it.
//! 7. The reply is stored by its encoding. Tokens are added as reported (C59).
//!    The assistant message goes into the history before any call runs (C8).
//! 8. The calls, in the model's order (C2 a). A reply cut by the output limit
//!    runs none. A `finish` beside another call refuses the whole turn before
//!    any side effect (C39 b). Otherwise each call is checked in this order:
//!    known tool, arguments strict JSON object, schema (naming the field, C24
//!    b), run call budget, then by target: a process tool's own budget and
//!    deny list and an attached process executor; a tool's grant, its
//!    remaining calls and an attached executor that offers it. An `Intent`
//!    entry is written before an executor is asked. The result, clipped for
//!    the model by head and tail (C34), is fed back whatever it is.
//! 9. The turn receipt. Then: an accepted `finish` ends the run. With no
//!    verifier in the plan that acceptance is a claim (C41 b) and the receipt
//!    is the bytes it had before packet PH-2. With a verifier, `finish` is a
//!    request: the port must pass, the pass is in the receipt, and a failure
//!    is shown to the model, receipted as not `Finished`, and the loop
//!    continues within budget. A reached token ceiling ends the run (C50 b);
//!    no call for `idle_turn_limit` turns in a row ends it (C42).
//!
//! # What the model is shown
//!
//! Only facts that are in the chain: a refusal's wording is built from its
//! typed reason, a result from how the call ended and the stored bytes. That
//! is what lets [`super::replay_loop`] rebuild every text and compare its
//! digest with the one in the receipt.
//!
//! # User turns (packet HAR-TURN)
//!
//! A plan of version 8 may carry a turn policy: the user turns after the
//! task, either listed in the plan or supplied by a [`TurnPort`]. The task
//! is user turn 1, and with a turn policy its `UserTurn` entry is minted
//! right after `Open`.
//!
//! - **What yields the turn.** A call of the plan's one tool of target
//!   `Yield`, accepted by the schema like any call, *alone* in its reply. A
//!   reply that is text with no call is idle, as before; it never yields
//!   (under a plan without text yields; see the next section). A
//!   yield beside any other call refuses the whole turn before any side
//!   effect (`YieldBesideOthers`), checked after a finish beside others and
//!   before each call. A yield while a readback is due is refused
//!   `ReadbackDue`, like any other call.
//! - **A delivered turn.** The next turn is asked for only now, after the
//!   yield: from the plan's list, or from the port with the index it must
//!   carry. The `UserTurn` entry is minted during the model turn, before its
//!   `Turn` receipt, with `after_turn` set to that model turn; the call's
//!   disposition is `Yielded { Delivered }`, and the user text follows the
//!   call's result in the history. A port's answer is a recorded reading:
//!   its text is in the store by digest, so replay needs no port.
//! - **No turn left.** A yield with none left is `Yielded { Ended }` and the
//!   run ends `TurnsDone`. That is never `Finished`: an open gate stays
//!   open. `finish` still ends the whole run whatever turns are left.
//! - **A failing source.** A port that refuses, answers another index (a
//!   turn given twice or out of order), an empty text, a text over
//!   [`crate::ir::harness_loop::MAX_USER_TURN_BYTES`] or not UTF-8 is a fault
//!   at `TurnSource`; the call is `Yielded { SourceFailed }` and the run
//!   ends `TurnSourceFailed`. A listed source never fails.
//! - **At open.** A port source with no port, or a port with an all-zero
//!   identity, does not open; a port given for a plan that takes no turns
//!   from a port is refused as ambiguous.
//! - **Per user turn, per run.** The phases (research, hypothesis, build)
//!   start over with each user turn. The gate, the attempts and the stall
//!   limit, every budget, the slice and the archive/reset policies are per
//!   run and span the session. The repeat count is per run too, and skips
//!   `Yielded` calls: a yield neither counts as a repeat nor breaks a run
//!   of repeated calls across user turns. The calls recorded since the last
//!   attempt (an attempt's approach) include yields.
//! - **Reset.** The facts carry the turn policy and every user turn (facts
//!   version 5); the report restates the current user turn in its fixed
//!   part and lists the earlier ones in a cuttable section;
//!   `report_recall` brings any of them back by its entry.
//! - **Graph.** A user turn is a node `user:N`; each call links `for_turn`
//!   to the user turn it answered.
//!
//! # Text yields (packet HAR-YIELD, plan version 12)
//!
//! A turn policy may set `text_yields`: then the plan offers no tool of
//! target `Yield`, and the user's turn ends with a reply.
//!
//! - **What yields the turn.** A reply with no call that the output limit
//!   did not cut. Its text (the empty text too) is stored, the source is
//!   asked for the next turn with it, exactly as for a yield call, and a
//!   `TextYield` entry records the model turn, the user turn it answered,
//!   the reply's digest and length, and what the source answered. It is
//!   minted after the asking and before the delivered turn's `UserTurn`
//!   entry, both before the turn's receipt.
//! - **Not a yield.** A cut reply (the truncated notice, as before); a
//!   reply with calls, text beside them or not; a reply that reached the
//!   token ceiling (the run ends `TokenCeiling` and the source is not
//!   asked); a reply while a readback is due (it is idle and gets the idle
//!   notice: the readback must be the first call after a reset); and the
//!   summary reply after the wall (the run ends `TimeBudget`).
//! - **What follows.** A delivered turn follows the assistant message as a
//!   user message, so the history stays prefix-stable (version 12 requires
//!   the prefix-stable policy). No idle notice is given and the idle count
//!   starts over. With no turn left the run ends `TurnsDone`; a failing
//!   source is a fault at `TextYield` and the run ends `TurnSourceFailed`.
//!   No hook reading follows a text yield (none follows a reply with no
//!   call). `finish` still ends the whole run.
//! - **Replay** reads the `TextYield` entry and the `UserTurn` entry after
//!   it, as it reads a yield call's disposition: no port is asked.
//!
//! # Prefix-stable history (packets HAR-ARGS and HAR-NOTICE, plan version 9)
//!
//! Under [`crate::ir::harness_loop::RunPolicy::prefix_stable`] nothing the loop
//! appends inside a tool chain is a message of its own: each request's
//! messages are the previous request's, unchanged, with the reply and what
//! answers it added at the end. A chat template may re-render earlier turns
//! when a new user message arrives (the Qwen3.5 template, measured on
//! RELAY-1's relay path, drops the empty think block of every assistant turn
//! before the last user message that is not a tool response), so a user
//! message inside a tool chain costs every cached token since the task. The
//! rule is the loop's, not a template's: a user message is a real user turn
//! (the task, a turn a yield received), or a notice with no tool result to
//! carry it.
//!
//! - **A call whose arguments the edge could not read** stays a native call
//!   in its assistant message with its arguments replaced by `{}`, and its
//!   refusal is its tool result: one bracketed line stating the arguments'
//!   length, whether they were UTF-8, their SHA-256 and at most 512 bytes of
//!   them quoted ([`shown::held_result_text`]), then the refusal's own
//!   words. Its record is unchanged but `shown`, the digest of that text.
//!   The reply's text is not altered.
//! - **A notice that rides.** While the last reply's tool results are in the
//!   history and no request has carried them, a notice is added at the end
//!   of that reply's last tool result as one framed line
//!   ([`shown::rider_text`]): the role, the result's length before it and
//!   the text quoted. A tail notice (`Truncated` after a cut reply with calls,
//!   `RepeatWarning`) is decided in the reply's own turn, and that call's
//!   `shown` is the digest of the whole text, notice included. A lead
//!   notice (`TimeWarning`, `Schedule`) and `TimeUp` are decided at the next
//!   turn's start, after a clock reading, when the reply's receipt is
//!   already minted: that call's `shown` names its result without the
//!   notice, and the next receipt's `lead_notice` and request digest name
//!   what was sent.
//! - **A notice that is still a user message**: one after a reply with no
//!   call (`IdleContinue` always, `Truncated` and the lead notices then); one
//!   at the first turn; one after a turn whose request was sent and got no
//!   reply (an interrupted retry), since its results were already carried;
//!   the archive pointer (`Archived`), which replaces archived messages in
//!   the pinned head, so that request rewrites the history anyway; and the
//!   reset's `Pinned` files and `Reset` report, which are the whole new
//!   window after the system text.
//! - **An unreadable call id or name.** A reply whose call has an empty or
//!   non-UTF-8 id or name is refused as `Malformed` before anything of it is
//!   kept: no chat history can carry it as a native call, and it is not
//!   rewritten. A name the loop shows in its own text (an unknown tool, an
//!   archive pointer) is quoted and cut at 64 bytes ([`shown::name_text`]).
//!
//! # Tools offered from a later user turn (packet HAR-LATE, plan version 14)
//!
//! A plan's turn policy may name tools offered only from a later user turn
//! ([`crate::ir::harness_loop::TurnPolicy::later_tools`]). A request's tool
//! list is [`crate::ir::harness_loop::LoopPlan::offers_at`] the user turn being
//! answered: until the `UserTurn` entry of turn N is minted no request carries the tool, and a
//! call of it is refused with
//! [`crate::ir::harness_loop::CallRefusal::NotYetOffered`] naming N, its
//! result a line saying so ([`shown::not_yet_offered_text`]), and nothing
//! runs. From the first request after that entry the tool is offered.
//!
//! The prefix-stable claim, restated precisely: each request's messages are
//! the previous request's with messages added at the end, as above, and
//! each request's tool list is the previous request's, except at the first
//! request of a user turn that adds a tool. There the tool list grows by
//! the added tools and the messages still extend the previous request's.
//! A chat template renders the tools ahead of the messages, so that one
//! request rewrites the rendered prompt from the tool list on, by design,
//! once per turn that adds tools; `om-server relay-report` marks such a
//! rewrite `(tool list changed)`. The requests before it are byte for byte
//! those of the same plan without the later tool. Replay rebuilds every
//! request from the plan and the record with no port, so it rebuilds the
//! change at the same request.
//!
//! # A session with no finish tool (packet HAR-SUITE-TOOLS, plan version 17)
//!
//! A plan whose turn policy says so
//! ([`crate::ir::harness_loop::TurnPolicy::no_finish`]) declares no finish
//! tool, and the loop has no rule of its own for it: every rule above that
//! names `finish` asks the plan which declared tool is the finish, and with
//! none declared no call is one. A call the model names `finish` is then a
//! call of a name the plan does not declare: refused
//! [`crate::ir::harness_loop::CallRefusal::UnknownTool`], its result the line
//! every unknown name gets, nothing run, and the session goes on. The run
//! closes `TurnsDone` when the turn source ends, or at a budget, the wall,
//! the context stop, the idle limit or a cancel, never `Finished`. The
//! notices are the plan's texts as written; the plan's author gives texts
//! that name no tool the plan does not offer. The situation report's gate
//! line says there is no gate ([`sitrep::render`]). Replay reads the same
//! record with the same plan and needs nothing more.
//!
//! # Stated limits
//!
//! - The capability gate checks, in this order: grant found, grant calls
//!   left, executor attached and offering the tool. An executor other than
//!   the one the grant names is an error, live and at replay.
//! - The window check uses the token counts the endpoint reported for the
//!   last call, so it lags by the tool results added since; a call that does
//!   overrun is reported by the endpoint as a typed `ContextLength` failure.
//! - A tool call's typed arguments and the `forward` bytes sent to the tool
//!   server are produced together by the edge; the loop trusts that they
//!   agree (the edge crate tests it).
//! - A process tool's parameters become arguments as they are. A string the
//!   model supplies may begin with `-` and be read by the program as an
//!   option. The loop does not guess what a program takes for an option: the
//!   plan's author ends the fixed arguments with `--` where the program
//!   honours it, or names what to refuse in the deny list.
//! - The log is built in memory and handed back when the run ends. With a
//!   [`JournalPort`] in the ports (packet LOOP-WAL) each entry is handed to
//!   it as it is minted, before the loop acts on it and before a bus sees
//!   it, so an `Intent` is durable before the call it authorizes; a journal
//!   that refuses stops the run as an error before that call. Without one,
//!   a process that dies mid-run leaves no log. A run that ends in an error
//!   (not a dead process) hands back what it had: see [`LoopAbort`].
//! - The words of a failure (a model port's detail, an executor's error) are
//!   in [`LoopRun::faults`], beside the chain and not in it.
//! - After an archive step the next request is smaller but its size in
//!   tokens is not known until the endpoint reports it (the loop counts no
//!   tokens of its own), so the window check is skipped for that one turn. A
//!   request that still overruns is reported by the endpoint as a typed
//!   `ContextLength` failure.
//! - A recalled message is shown as it was in the history, clipped by head
//!   and tail like any result when it is longer than `result_clip_bytes`;
//!   the span in the store is exact, and the clip marker names its digest.
//! - The pinned head is the system text, the task and the pointer notices
//!   (the capability grants and the tools are in the plan, bound by its
//!   digest). Items a model asks to pin are named by packet PH-1 and are
//!   not built.

use super::code::{self, CodePort, CodeRefusal};
use super::graph::{self, GraphSection, LinkKind, Node};
use super::log::LoopLog;
use super::ports::{
    trigger_options, BusPort, Dispatched, JournalPort, LibraryError, LibraryPort, LoopOption,
    LoopPorts, MemoryPort, ModelPort, RegulatorPort, RunControl, ToolPort, TurnAnswer, TurnPort,
    VerifierPort, VerifyAnswer,
};
use super::shown;
use super::sitrep::{self, Shown, SitrepFacts};
use super::workspace::{self, WorkspaceFault, WorkspacePort};
pub use crate::digest::argv_digest;
use crate::digest::sha256;
use crate::executor::CallLimits;
use crate::ir::harness::{
    Budget, Command, Digest32, Dispatch, Ended, GrantUse, RefusalKind, ToolCall,
};
use crate::ir::harness_loop::bus::{
    Ask, AskKind, BusBody, BusMessage, CallAt, PlanGrant, PlanPrior, Proposal, Trigger, Verdict,
    MAX_FAILED_CALLS, MAX_PROPOSAL_LIST,
};
use crate::ir::harness_loop::{
    decode_span, encode_note, encode_span, note_fields, plan_gate, tool_dispatch, ArchivePolicy,
    ArgValue, AttemptBody, AttemptFault, CallArgs, CallRecord, CallRef, CallRefusal, CodeFault,
    Confinement, CoordPolicy, Disposition, EntryKind, GateResult, GraphFault, HandedBody,
    InputPoint, LibraryFault, LivePolicy, LoopOutcome, LoopPlan, LoopPoint, MemoryAnswer, MemoryOp,
    Message, ModelFailureKind, ModelReply, ModelRequest, NativeCall, NoteKind, NoticeRole,
    NoticeWhen, OnSilence, ParamType, PathFault, PlanFacts, ReplyRecord, ResetBody, ResetMemory,
    ResetPolicy, SchemaWhy, SkipCause, SummaryLabel, SummaryRecord, TextYieldBody, TokenCeiling,
    ToolDecl, ToolTarget, TurnBody, TurnFrom, TurnShape, TurnSource, UserTurnBody, YieldNext,
    MAX_SYMBOL_DEFINITIONS, MAX_SYMBOL_READ_BYTES, MAX_USER_TURN_BYTES, MIN_MODEL_CALL_MILLIS,
    REPORT_BYTES_PER_TOKEN,
};
use crate::ir::work_plan::{WorkForm, WorkPlan};
use crate::store::DeliverableStore;
use crate::tool::args_digest;
use om_ir::OmError;

/// Packet HAR-ARGS: the arguments a prefix-stable plan's history shows for
/// a call whose own arguments the edge could not read: the empty object,
/// which every chat history reader takes. Its tool result states what the
/// endpoint sent ([`shown::held_result_text`]).
const HELD_ARGUMENTS: &[u8] = b"{}";

pub(crate) fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.loop: {what} ({detail})"))
}

/// What a finished run is.
#[derive(Clone, Debug)]
pub struct LoopRun {
    /// The chain of the run: `Open`, the turns and their inputs, `Close`.
    pub log: LoopLog,
    /// The one outcome (also in the `Close` entry).
    pub outcome: LoopOutcome,
    /// Turns that have a receipt.
    pub turns: u32,
    /// Calls handed to an executor.
    pub tool_calls: u32,
    /// Tokens as the endpoint reported them, prompt and completion of every
    /// call.
    pub tokens: u64,
    /// The summary the `Close` entry points at, with its label (C75 b): the
    /// `finish` claim, the bounded time summary, or the last assistant text
    /// beside a stop that is not a finish. Never a verdict.
    pub summary: Option<(SummaryLabel, Vec<u8>)>,
    /// Why each failure happened, as the port or the executor said it. The
    /// chain records a failure by its closed kind only, so that replay can
    /// rebuild it; the words are here, beside the chain, for whoever reads
    /// the run. See [`LoopFault`].
    pub faults: Vec<LoopFault>,
}

/// A run that could not be finished: the error, and what the run had made
/// before it.
///
/// Nothing a run made is dropped with its error. The entries minted before
/// the error and the words of the failures before it are here, so a caller
/// can write them down beside the error. The log has no `Close` entry (and no
/// entry at all when the run never opened): it is not a finished log, and
/// [`super::replay_loop`] refuses it.
#[derive(Clone, Debug)]
pub struct LoopAbort {
    /// What the loop could not continue from.
    pub error: OmError,
    /// The entries minted before the error, in chain order.
    pub log: LoopLog,
    /// Turns that have a receipt in `log`.
    pub turns: u32,
    /// As [`LoopRun::faults`], up to the error.
    pub faults: Vec<LoopFault>,
}

impl LoopAbort {
    pub(super) fn unopened(error: OmError) -> Box<LoopAbort> {
        Box::new(LoopAbort {
            error,
            log: LoopLog::empty(),
            turns: 0,
            faults: Vec::new(),
        })
    }
}

impl std::fmt::Display for LoopAbort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (entries={}, turns={}, faults={})",
            self.error,
            self.log.len(),
            self.turns,
            self.faults.len()
        )
    }
}

impl std::error::Error for LoopAbort {}

/// The words of one failure the chain records only by kind.
///
/// Not part of the chain and not replayed: a replayed run carries faults at
/// the same turns and sites, with the recorded ports' words in place of the
/// live ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopFault {
    /// The turn it happened in, from 1.
    pub turn: u32,
    pub site: FaultSite,
    pub text: String,
}

/// Where in a turn a fault happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultSite {
    /// The request of the turn has no encoding, so the model was not asked
    /// (the chain records `Unrenderable`).
    Request,
    /// A try of the model call, from 1: the port's failure, or a reply that
    /// has no encoding (the chain records the kind in `failures`).
    ModelCall { attempt: u32 },
    /// A call of the reply, from 0: the executor could not make it, or what
    /// it gave back does not fit the call (the chain records
    /// `ExecutorFailed`).
    ToolCall { call: u32 },
    /// Reset `number` (packet CTX-1b): the report could not be rendered
    /// (the run closes `report_unrenderable`), or the memory could not
    /// commit it (the chain records `Failed` and the reset happened).
    Reset { number: u32 },
    /// A file read of call `call` (packet CTX-2): the workspace could not
    /// read the file (the chain records the refusal `unreadable`).
    Workspace { call: u32 },
    /// The yield of call `call` (packet HAR-TURN): the turn source refused,
    /// or answered what the loop cannot take (the chain records
    /// `source_failed` and the run closes `turn_source_failed`).
    TurnSource { call: u32 },
    /// The text yield of the turn (packet HAR-YIELD): the turn source
    /// refused, or answered what the loop cannot take (the `TextYield`
    /// entry records `source_failed` and the run closes
    /// `turn_source_failed`).
    TextYield,
    /// The coordinator's bus (packet COORD-1): the run's done message,
    /// sent after the `Close` entry, could not be sent. The chain is
    /// whole; the coordinator learns the run closed from its chain. Or
    /// (packet COORD-3) the bus's tap could not take an entry: the chain
    /// is whole, and the next read of the bus stops the run.
    Bus,
}

/// What a turn decided about the run.
enum After {
    Continue,
    Stop(LoopOutcome),
}

/// How a model call (with its retries) ended.
enum CallEnd {
    Reply(Box<ModelReply>, Vec<u8>),
    /// Gave up with this kind (not retryable, or attempts spent).
    Gave(ModelFailureKind),
    /// A cancel or the end of the wall budget was read while waiting to
    /// retry; the next turn start decides the outcome.
    Interrupted,
}

struct Machine<'a, S: DeliverableStore + ?Sized> {
    plan: &'a LoopPlan,
    model: &'a mut dyn ModelPort,
    tools: &'a mut dyn ToolPort,
    control: &'a mut dyn RunControl,
    store: &'a mut S,
    log: LoopLog,
    /// Where each entry is made durable as it is minted (packet LOOP-WAL).
    journal: Option<&'a mut dyn JournalPort>,
    messages: Vec<Message>,
    window: u32,
    /// Turns that have a receipt. The turn in progress is `completed + 1`.
    completed: u32,
    tokens: u64,
    tool_calls: u32,
    idle: u32,
    /// Prompt plus completion tokens of the last reply.
    last_context: Option<u64>,
    /// Packet GOV-ACT: the tokens in context when the last reset dropped
    /// them, 0 before the first.
    reset_at: u64,
    /// Packet GOV-ACT: the user turn the last request answered, so a turn
    /// that starts another one is known.
    turn_begun: u32,
    elapsed: u64,
    cancelled: bool,
    out_of_time: bool,
    warned: bool,
    fired: Vec<bool>,
    process_calls: Vec<u32>,
    grant_calls: Vec<u32>,
    last_fingerprint: Option<Digest32>,
    same_fingerprints: u32,
    /// Packet HAR-LIVE: how many times each distinct call (the digest of
    /// its name digest and its argument digest) has been made in the run.
    /// Counted only under a live policy.
    call_counts: Vec<(Digest32, u32)>,
    /// Packet HAR-LIVE: the distinct calls a repeat notice has been given
    /// for. Each gets one.
    repeat_noticed: Vec<Digest32>,
    last_text: Vec<u8>,
    summary: Option<(SummaryLabel, Vec<u8>)>,
    faults: Vec<LoopFault>,
    /// How many messages at the head of the history are pinned: the system
    /// text, the task and one pointer per archive (packet PH-1).
    pinned_len: usize,
    /// The digest of the encoding of the pinned head, checked every turn.
    pinned: Digest32,
    /// The entries the model pinned (C65, packet PIN-1), oldest first: the
    /// entry's id and its summary text. The core view shows the newest.
    core: Vec<([u8; 16], Vec<u8>)>,
    /// Each archive of the run, in order: the span's digest and how many
    /// messages it holds.
    archives: Vec<(Digest32, u32)>,
    /// Present only when [`run_loop_verified`] was asked. A plan that names
    /// no verifier never reads it.
    verifier: Option<&'a mut dyn VerifierPort>,
    /// Present only under a governed plan (packet GOV).
    regulator: Option<&'a mut dyn RegulatorPort>,
    /// Present only when the plan names a memory (packet LOOP-2), with the
    /// identity it gave when the run opened.
    memory: Option<(&'a mut dyn MemoryPort, Digest32)>,
    /// The digests of the research and hypothesis records the run holds, in
    /// order (packet LOOP-2).
    research: Vec<Digest32>,
    hypotheses: Vec<Digest32>,
    /// Memory commits of this run that wrote an entry the memory did not
    /// already hold.
    new_entries: u32,
    /// The attempts at the gate so far (packet LOOP-2).
    attempts: Vec<AttemptMark>,
    stalled_total: u32,
    /// The stall limit was reached by an attempt of this turn.
    stall_reached: bool,
    /// The name and argument digests of every call since the last attempt
    /// that was not refused or gated, in order: the work an approach digest
    /// is made of.
    since_attempt: Vec<(Digest32, Digest32)>,
    /// Packet CTX-1b: each reset's facts and their digest, by number less
    /// one; the readback and the report recall are answered from them.
    resets: Vec<(Digest32, SitrepFacts)>,
    /// The readback due: the reset's number and its wrong readbacks so far.
    readback: Option<(u32, u32)>,
    /// The readback limit was reached by a call of this turn.
    readback_failed: bool,
    /// The turn whose call matched the latest readback: another reset waits
    /// until a turn after it has completed, so a report is never followed
    /// by a report with no work between.
    restated_turn: Option<u32>,
    /// Packet GOV-ACT: the reset trigger the governor chose, in thousandths.
    trigger: Option<u16>,
    /// Packet CTX-2: present only when the plan names a workspace.
    workspace: Option<&'a mut dyn WorkspacePort>,
    /// Packet LIB-PORT: present only when the plan names a library, with
    /// the identity the port gave at open (the plan's).
    library: Option<(&'a mut dyn LibraryPort, Digest32)>,
    /// Packet CODE-4: present only when the plan names a code graph, and
    /// then the graph whose digest the plan names.
    code: Option<&'a dyn CodePort>,
    /// Packet CTX-2: each reset's work graph section, by number less one;
    /// `None` without a graph policy.
    reset_graphs: Vec<Option<GraphSection>>,
    /// Packet HAR-TURN: the turn port and its identity, for a plan whose
    /// turns come from one.
    turn_port: Option<(&'a mut dyn TurnPort, Digest32)>,
    /// The user turn the model is answering, from 1; 0 for a plan with no
    /// turn policy.
    user_turn: u32,
    /// The research and hypothesis records the run held when the current
    /// user turn arrived: the phase rule counts only the records after it.
    phase_mark: (usize, usize),
    /// The text of the user turn a yield of this turn received, appended to
    /// the history right after the yield's result.
    pending_user: Option<Vec<u8>>,
    /// The outcome a yield of this turn ended the session with.
    turns_over: Option<LoopOutcome>,
    /// Packet HAR-NOTICE: true from the end of a reply until the next
    /// request is built (or a reset rebuilds the history). Only then may a
    /// notice ride at the end of that reply's last tool result, if it has
    /// one ([`Self::rider_target`]): once a request has carried the result,
    /// changing it would rewrite what was sent.
    rider_open: bool,
    /// Packet COORD-1: present only under a coordination policy.
    coord: Option<Coord<'a>>,
}

/// What the loop keeps of the coordinator's bus and the redesigns (packet
/// COORD-1). Everything here follows from the chain: replay rebuilds it.
struct Coord<'a> {
    bus: &'a mut dyn BusPort,
    policy: CoordPolicy,
    /// The digest of the run's `Open` receipt: the `run` of every message.
    run: Digest32,
    /// Up messages sent, and down messages taken in.
    sent: u32,
    taken: u32,
    /// Redesigns minted so far.
    redesigns: u32,
    /// The redesign in progress.
    due: Option<Due>,
    /// Each proposal sent: the SHA-256 of its approach text and the digest
    /// of its message.
    proposals: Vec<(Digest32, Digest32)>,
    /// The proposal whose pause ended in silence, so a late answer to it
    /// is kept and not acted on.
    settled_by_silence: Option<Digest32>,
    /// `stalled_total` when the stall allowance last began.
    stall_base: u32,
    /// Same-approach refusals since the last redesign was answered.
    same_refusals: u32,
    /// Nudges taken in, for their notice numbers.
    nudges: u32,
    /// Notices waiting for the next turn's lead, in order.
    notices: std::collections::VecDeque<(NoticeRole, Vec<u8>)>,
    /// A trigger found in this turn, minted after its receipt.
    trigger: Option<Trigger>,
    /// The proposal sent in this turn, whose `Outbox` entry follows its
    /// receipt: the message digest and its sequence number.
    outbox: Option<(Digest32, u32)>,
    /// The failed calls since the last attempt that moved, oldest first, at
    /// most [`MAX_FAILED_CALLS`].
    failed_calls: Vec<CallAt>,
    /// The memory commit answers of the run, in order.
    commits: Vec<Digest32>,
    /// The call (turn, index) of an attempt that moved and cleared
    /// `failed_calls`, until its own record is fed.
    moved_at: Option<(u32, u32)>,
    /// A hard trigger fired past the redesign limit: the run closes
    /// `Stalled`.
    exhausted: bool,
    /// Packet COORD-3: the entries handed to the bus's tap so far.
    tapped: usize,
    /// Packet COORD-3: why the tap could not take an entry; the next read
    /// of the bus stops the run with it.
    tap_fault: Option<String>,
    /// PLAN-1 state: approvals, pending/approved plan bytes, last pass, proposed plan digests.
    approvals: u32,
    pending_plan: Option<Vec<u8>>,
    approved_plan: Option<Vec<u8>>,
    last_plan_passed: bool,
    proposed_plans: Vec<(Digest32, Digest32)>,
}

impl Coord<'_> {
    fn plan_facts(&self) -> PlanFacts {
        PlanFacts {
            approved_waiting: self.approved_plan.is_some(),
            last_passed: self.last_plan_passed,
            proposal_waiting: self.due.as_ref().is_some_and(|d| d.sent.is_some()),
        }
    }
}

/// A redesign in progress.
struct Due {
    number: u32,
    /// The research and hypothesis records the run held when it began.
    marks: (usize, usize),
    /// The digest of its proposal's message, once sent.
    sent: Option<Digest32>,
}

/// What the loop keeps of one attempt at the gate.
#[derive(Clone, Copy)]
struct AttemptMark {
    /// The digest of the attempt's `Attempt` receipt.
    receipt: Digest32,
    approach: Digest32,
    result: GateResult,
    /// `new_entries` when the attempt was made.
    new_entries: u32,
}

/// What a `finish` under an attempt policy states, checked.
struct AttemptTerms {
    number: u32,
    gate: Digest32,
    approach: Digest32,
    answers: u32,
    cause: Vec<u8>,
    changes: Vec<u8>,
}

/// The approach digest of an attempt (packet LOOP-2, R22 card section 12):
/// SHA-256 of
///
/// ```text
/// "om-loop-approach-v1" 0x00 gate:digest summary:digest count:u32 (name:digest args:digest)*
/// ```
///
/// `gate` is SHA-256 of the verifier's name, `summary` SHA-256 of the
/// finish claim, and the pairs are the name and argument digests (as in the
/// call records) of every call since the previous attempt at the gate (since
/// the run began for the first) that the loop did not refuse or gate, in
/// order. Two attempts have the same approach when they claim the same thing
/// after the same work.
pub fn approach_digest(
    gate: &Digest32,
    summary: &Digest32,
    calls: &[(Digest32, Digest32)],
) -> Digest32 {
    let mut bytes = Vec::with_capacity(24 + 64 + 4 + calls.len() * 64);
    bytes.extend_from_slice(b"om-loop-approach-v1\0");
    bytes.extend_from_slice(&gate.0);
    bytes.extend_from_slice(&summary.0);
    bytes.extend_from_slice(&(calls.len() as u32).to_le_bytes());
    for (name, args) in calls {
        bytes.extend_from_slice(&name.0);
        bytes.extend_from_slice(&args.0);
    }
    sha256(&bytes)
}

/// The record of a refused call, and of what the model was told of it.
fn refusal(native: &NativeCall, reason: CallRefusal, text: &str) -> CallRecord {
    CallRecord {
        id: sha256(&native.call.id),
        name: sha256(&native.call.name),
        args: sha256(&native.call.raw_arguments),
        disposition: Disposition::Refused(reason),
        shown: sha256(text.as_bytes()),
    }
}

fn bool_arg(values: &[(Vec<u8>, ArgValue)], name: &[u8]) -> Option<bool> {
    values.iter().find_map(|(n, v)| match v {
        ArgValue::Bool(b) if n.as_slice() == name => Some(*b),
        _ => None,
    })
}

/// The text of a string argument the schema check has passed, or `None`.
fn text_arg<'v>(values: &'v [(Vec<u8>, ArgValue)], name: &[u8]) -> Option<&'v [u8]> {
    values.iter().find_map(|(n, v)| match v {
        ArgValue::Str(s) if n.as_slice() == name => Some(s.as_slice()),
        _ => None,
    })
}

/// The digest of the encoding of a run of messages ([`encode_span`]).
fn span_digest(messages: &[Message]) -> Result<Digest32, OmError> {
    Ok(sha256(&encode_span(messages)?))
}

/// Runs the plan to its one outcome.
///
/// `Err` is for what the loop cannot continue from and cannot record as an
/// outcome: the model port names no identity or no context window (the run
/// does not open), the store refuses a write, or a state the plan's checks
/// rule out is met (a finish summary or a process argument of a type its
/// declaration does not have). A request that has no encoding is not one of
/// them: that turn is recorded as `Unrenderable` with a [`FaultSite::Request`]
/// fault. Every other stop is an outcome, in the chain.
///
/// The error is a [`LoopAbort`]: it carries the entries minted and the faults
/// recorded before it, so they are not lost with the run.
pub fn run_loop<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    tools: &mut dyn ToolPort,
    control: &mut dyn RunControl,
    store: &mut S,
) -> Result<LoopRun, Box<LoopAbort>> {
    open(plan, model, tools, control, store, LoopPorts::default())?.run()
}

/// As [`run_loop`], and the plan may name a finish verifier. A plan that
/// names none never asks `verifier`, so the receipt bytes are [`run_loop`]'s.
/// A plan that names one and is run through [`run_loop`] does not open.
pub fn run_loop_verified<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    tools: &mut dyn ToolPort,
    control: &mut dyn RunControl,
    store: &mut S,
    verifier: &mut dyn VerifierPort,
) -> Result<LoopRun, Box<LoopAbort>> {
    let ports = LoopPorts {
        verifier: Some(verifier),
        memory: None,
        workspace: None,
        turns: None,
        code: None,
        library: None,
        bus: None,
        regulator: None,
        journal: None,
    };
    open(plan, model, tools, control, store, ports)?.run()
}

/// As [`run_loop`], with every other port the plan may name (packet
/// LOOP-2): a finish verifier, a memory. A plan that names a port that is
/// not given does not open, and neither does a plan given a port it does
/// not name, except a verifier, which is never asked (as [`run_loop_verified`]).
pub fn run_loop_ports<'a, S: DeliverableStore + ?Sized>(
    plan: &'a LoopPlan,
    model: &'a mut dyn ModelPort,
    tools: &'a mut dyn ToolPort,
    control: &'a mut dyn RunControl,
    store: &'a mut S,
    ports: LoopPorts<'a>,
) -> Result<LoopRun, Box<LoopAbort>> {
    open(plan, model, tools, control, store, ports)?.run()
}

/// Checks what a run needs before it opens and mints the `Open` entry.
fn open<'a, S: DeliverableStore + ?Sized>(
    plan: &'a LoopPlan,
    model: &'a mut dyn ModelPort,
    tools: &'a mut dyn ToolPort,
    control: &'a mut dyn RunControl,
    store: &'a mut S,
    ports: LoopPorts<'a>,
) -> Result<Machine<'a, S>, Box<LoopAbort>> {
    let LoopPorts {
        verifier,
        memory,
        workspace,
        turns,
        code,
        library,
        bus,
        regulator,
        mut journal,
    } = ports;
    let parts = plan.parts();
    // Packet GOV: a governed plan shows its loop points to a regulator; a
    // port beside any other plan is ambiguous and the run does not open.
    if parts.policy.governed != regulator.is_some() {
        return Err(LoopAbort::unopened(refuse(
            if parts.policy.governed {
                "the plan is governed (version 22) and no regulator port was given"
            } else {
                "a regulator port was given and the plan is not governed (version 22)"
            },
            format!("governed={}", parts.policy.governed),
        )));
    }
    let turn_port = match parts.policy.turns.as_ref().map(|t| &t.source) {
        // A port beside a plan that takes no turns from one is ambiguous
        // (which source answers?), so the run does not open.
        None | Some(TurnSource::Listed(_)) if turns.is_some() => {
            return Err(LoopAbort::unopened(refuse(
                "a turn port was given and the plan takes no user turns from a port (it lists them, or has no turn policy)",
                format!("turns={}", parts.policy.turns.is_some()),
            )))
        }
        None | Some(TurnSource::Listed(_)) => None,
        Some(TurnSource::Port { name }) => match turns {
            None => {
                return Err(LoopAbort::unopened(refuse(
                    "the plan takes its user turns from a turn port and no turn port was given",
                    format!("turns={}", String::from_utf8_lossy(name)),
                )))
            }
            Some(port) => {
                let id = port.identity();
                if id == Digest32::ZERO {
                    return Err(LoopAbort::unopened(refuse(
                        "the turn port names an all-zero identity",
                        format!("turns={}", String::from_utf8_lossy(name)),
                    )));
                }
                Some((port, id))
            }
        },
    };
    let identity = model.identity();
    if identity == Digest32::ZERO {
        return Err(LoopAbort::unopened(refuse(
            "the model port names an all-zero identity",
            "identity=0000000000000000",
        )));
    }
    let window = match model.context_window() {
        Some(w) if w >= 1 => w,
        other => {
            return Err(LoopAbort::unopened(refuse(
                "the model reports no context window, so the run does not open (C103 a)",
                format!("window={other:?}"),
            )))
        }
    };
    if let Some(early) = parts.policy.turn_start_reset {
        // The trigger counts the output allowance: at or under it alone, the
        // run would reset at every user turn whatever its context holds.
        let least = u64::from(parts.sampling.max_output_tokens);
        if u64::from(window) * u64::from(early) / 1000 <= least {
            return Err(LoopAbort::unopened(refuse(
                "the reset trigger where a user turn starts leaves no room beyond the output allowance",
                format!("window={window}, turn_start_permille={early}, max_output_tokens={least}"),
            )));
        }
    }
    if let Some(named) = &parts.verifier {
        if verifier.is_none() {
            return Err(LoopAbort::unopened(refuse(
                "the plan names a finish verifier and no verifier port was given",
                format!("verifier={}", String::from_utf8_lossy(&named.name)),
            )));
        }
    }
    // A memory or workspace beside a plan that names none is refused, as a
    // stray code graph, library or bus is: nothing would ask it.
    let memory = match (&parts.policy.memory, memory) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(LoopAbort::unopened(refuse(
                "a memory port was given and the plan names no memory",
                "memory=none",
            )))
        }
        (Some(named), None) => {
            return Err(LoopAbort::unopened(refuse(
                "the plan names a memory and no memory port was given",
                format!("memory={}", String::from_utf8_lossy(&named.name)),
            )))
        }
        (Some(named), Some(port)) => {
            let id = port.identity();
            if id == Digest32::ZERO {
                return Err(LoopAbort::unopened(refuse(
                    "the memory port names an all-zero identity",
                    format!("memory={}", String::from_utf8_lossy(&named.name)),
                )));
            }
            Some((port, id))
        }
    };
    let workspace = match (&parts.policy.workspace, workspace) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(LoopAbort::unopened(refuse(
                "a workspace port was given and the plan names no workspace",
                "workspace=none",
            )))
        }
        (Some(named), None) => {
            return Err(LoopAbort::unopened(refuse(
                "the plan names a workspace and no workspace port was given",
                format!("workspace={}", String::from_utf8_lossy(&named.name)),
            )))
        }
        (Some(_), Some(port)) => Some(port),
    };
    // Packet CODE-4: the plan names the graph by digest, so a port over
    // another graph (other bytes, another file list, another C-family
    // setting) does not open the run; a port beside a plan that names no
    // graph is refused too, since nothing would ask it.
    let code = match (&parts.policy.code, code) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(LoopAbort::unopened(refuse(
                "a code graph port was given and the plan names no code graph",
                "code=none",
            )))
        }
        (Some(named), None) => {
            return Err(LoopAbort::unopened(refuse(
                "the plan names a code graph and no code graph port was given",
                format!("graph={}", named.graph),
            )))
        }
        (Some(named), Some(port)) => {
            let found = port.graph_digest();
            if found != named.graph || port.c_family() != named.c_family {
                return Err(LoopAbort::unopened(refuse(
                    "the code graph port is not the graph the plan names",
                    format!(
                        "plan graph={}, port graph={found}, plan c_family={}, port c_family={}",
                        named.graph,
                        named.c_family,
                        port.c_family()
                    ),
                )));
            }
            Some(port)
        }
    };
    // Packet LIB-PORT: the plan names the library by identity, so a port
    // over another endpoint or collection does not open the run; a port
    // beside a plan that names no library is refused too, since nothing
    // would ask it.
    let library = match (&parts.policy.library, library) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(LoopAbort::unopened(refuse(
                "a library port was given and the plan names no library",
                "library=none",
            )))
        }
        (Some(named), None) => {
            return Err(LoopAbort::unopened(refuse(
                "the plan names a library and no library port was given",
                format!(
                    "library={}, host={}",
                    named.library,
                    String::from_utf8_lossy(&named.host)
                ),
            )))
        }
        (Some(named), Some(port)) => {
            let found = port.identity();
            if found != named.library {
                return Err(LoopAbort::unopened(refuse(
                    "the library port is not the library the plan names",
                    format!(
                        "plan library={}, port library={found}, host={}",
                        named.library,
                        String::from_utf8_lossy(&named.host)
                    ),
                )));
            }
            Some((port, found))
        }
    };
    // Packet COORD-1: a plan with a coordination policy is run with a bus
    // and a plan without one never is.
    let bus = match (&parts.policy.coord, bus) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(LoopAbort::unopened(refuse(
                "a bus port was given and the plan has no coordination policy",
                "coord=none",
            )))
        }
        (Some(c), None) => {
            return Err(LoopAbort::unopened(refuse(
                "the plan has a coordination policy and no bus port was given",
                format!("agent={}", String::from_utf8_lossy(&c.agent)),
            )))
        }
        (Some(c), Some(port)) => {
            if port.identity() == Digest32::ZERO {
                return Err(LoopAbort::unopened(refuse(
                    "the bus port names an all-zero identity",
                    format!("agent={}", String::from_utf8_lossy(&c.agent)),
                )));
            }
            Some((port, c.clone()))
        }
    };
    let head = vec![
        Message::System(parts.system.clone()),
        Message::User(parts.task.clone()),
    ];
    let pinned = span_digest(&head).map_err(LoopAbort::unopened)?;
    let mut log = LoopLog::empty();
    let opened = log.mint(EntryKind::Open {
        plan: sha256(&plan.encode()),
        model: identity,
        window,
    });
    journal_last(&mut journal, &log).map_err(|error| {
        Box::new(LoopAbort {
            error,
            log: log.clone(),
            turns: 0,
            faults: Vec::new(),
        })
    })?;
    let run_id = log.entries()[opened].digest();
    let coord = bus.map(|(bus, policy)| Coord {
        bus,
        policy,
        run: run_id,
        sent: 0,
        taken: 0,
        redesigns: 0,
        due: None,
        proposals: Vec::new(),
        settled_by_silence: None,
        stall_base: 0,
        same_refusals: 0,
        nudges: 0,
        notices: std::collections::VecDeque::new(),
        trigger: None,
        outbox: None,
        failed_calls: Vec::new(),
        commits: Vec::new(),
        moved_at: None,
        exhausted: false,
        tapped: 0,
        tap_fault: None,
        approvals: 0,
        pending_plan: None,
        approved_plan: None,
        last_plan_passed: false,
        proposed_plans: Vec::new(),
    });
    // PLAN-1: under plan_first, a plan is due at the start of the run.
    let mut coord = coord;
    if parts.policy.plan_first.is_some() {
        let trigger = Trigger::PlanDue {
            prior: PlanPrior::None,
        };
        let propose_name = parts
            .tools
            .iter()
            .find(|t| matches!(t.target, ToolTarget::Propose))
            .map(|t| t.offer.name.as_slice())
            .unwrap_or_default();
        if let Some(c) = coord.as_mut() {
            c.redesigns = 1;
            c.due = Some(Due {
                number: 1,
                marks: (0, 0),
                sent: None,
            });
            c.notices.push_back((
                NoticeRole::Redesign(1),
                shown::redesign_text(1, &trigger, propose_name).into_bytes(),
            ));
        }
        log.mint(EntryKind::Redesign { number: 1, trigger });
        if let Err(error) = journal_last(&mut journal, &log) {
            return Err(Box::new(LoopAbort {
                error,
                log,
                turns: 0,
                faults: Vec::new(),
            }));
        }
    }
    // Packet HAR-TURN: under a turn policy the task is user turn 1, received
    // at open; its entry comes right after `Open`.
    let user_turn = match &parts.policy.turns {
        None => 0,
        Some(_) => {
            let text = match store.put(&parts.task) {
                Ok(d) => d,
                Err(error) => {
                    return Err(Box::new(LoopAbort {
                        error,
                        log,
                        turns: 0,
                        faults: Vec::new(),
                    }))
                }
            };
            log.mint(EntryKind::UserTurn(UserTurnBody {
                index: 1,
                after_turn: 0,
                text,
                text_len: parts.task.len() as u64,
                from: TurnFrom::Plan,
            }));
            if let Err(error) = journal_last(&mut journal, &log) {
                return Err(Box::new(LoopAbort {
                    error,
                    log,
                    turns: 0,
                    faults: Vec::new(),
                }));
            }
            1
        }
    };
    Ok(Machine {
        plan,
        model,
        tools,
        control,
        store,
        log,
        journal,
        pinned_len: head.len(),
        core: Vec::new(),
        messages: head,
        window,
        completed: 0,
        tokens: 0,
        tool_calls: 0,
        idle: 0,
        last_context: None,
        reset_at: 0,
        turn_begun: user_turn,
        elapsed: 0,
        cancelled: false,
        out_of_time: false,
        warned: false,
        fired: vec![false; parts.notices.len()],
        process_calls: vec![0; parts.tools.len()],
        grant_calls: vec![0; parts.capabilities.grants().len()],
        last_fingerprint: None,
        same_fingerprints: 0,
        call_counts: Vec::new(),
        repeat_noticed: Vec::new(),
        last_text: Vec::new(),
        summary: None,
        faults: Vec::new(),
        pinned,
        archives: Vec::new(),
        verifier,
        regulator,
        memory,
        research: Vec::new(),
        hypotheses: Vec::new(),
        new_entries: 0,
        attempts: Vec::new(),
        stalled_total: 0,
        stall_reached: false,
        since_attempt: Vec::new(),
        resets: Vec::new(),
        readback: None,
        readback_failed: false,
        restated_turn: None,
        trigger: None,
        workspace,
        code,
        library,
        reset_graphs: Vec::new(),
        turn_port,
        user_turn,
        phase_mark: (0, 0),
        pending_user: None,
        rider_open: false,
        turns_over: None,
        coord,
    })
}

/// Hands the log's last entry to the journal, if there is one.
fn journal_last(journal: &mut Option<&mut dyn JournalPort>, log: &LoopLog) -> Result<(), OmError> {
    match (journal.as_mut(), log.entries().last()) {
        (Some(j), Some(last)) => j.append(last),
        _ => Ok(()),
    }
}

impl<'a, S: DeliverableStore + ?Sized> Machine<'a, S> {
    fn run(mut self) -> Result<LoopRun, Box<LoopAbort>> {
        match self.drive() {
            Ok(outcome) => Ok(LoopRun {
                log: self.log,
                outcome,
                turns: self.completed,
                tool_calls: self.tool_calls,
                tokens: self.tokens,
                summary: self.summary,
                faults: self.faults,
            }),
            // What was minted and recorded before the error goes out with it.
            Err(error) => Err(Box::new(LoopAbort {
                error,
                log: self.log,
                turns: self.completed,
                faults: self.faults,
            })),
        }
    }

    /// Turns until one stops the run, then the `Close` entry.
    fn drive(&mut self) -> Result<LoopOutcome, OmError> {
        let outcome = loop {
            match self.step()? {
                After::Continue => {}
                After::Stop(outcome) => break outcome,
            }
        };
        let summary = self.close_summary(outcome)?;
        self.mint(EntryKind::Close {
            outcome,
            turns: self.completed,
            tool_calls: self.tool_calls,
            tokens: self.tokens,
            summary,
        })?;
        self.send_done();
        Ok(outcome)
    }

    /// Mints one entry and, under a coordination policy, hands every entry
    /// not yet handed to the bus's tap (packet COORD-3): the first mint
    /// after the run opened hands the `Open` entry (and the `UserTurn`
    /// minted with it) too.
    ///
    /// Packet LOOP-WAL: with a journal the entry is handed to it first, and
    /// a journal that refuses stops the run here, before anything acts on
    /// the entry; the bus is handed only what the journal holds.
    fn mint(&mut self, kind: EntryKind) -> Result<usize, OmError> {
        let index = self.log.mint(kind);
        journal_last(&mut self.journal, &self.log)?;
        self.tap();
        Ok(index)
    }

    /// Hands the entries not yet handed to the tap, in order. The first
    /// that cannot be handed stops the tap and is kept as a fault; the next
    /// read of the bus stops the run with it.
    fn tap(&mut self) {
        let Some(c) = self.coord.as_mut() else {
            return;
        };
        if c.tap_fault.is_some() {
            return;
        }
        while c.tapped < self.log.len() {
            if let Err(e) = c.bus.sealed(&self.log.entries()[c.tapped]) {
                let text = format!("the tap could not take entry {}: {e}", c.tapped);
                c.tap_fault = Some(text.clone());
                self.fault(FaultSite::Bus, text);
                return;
            }
            c.tapped += 1;
        }
    }

    /// Packet COORD-1: the done message after the `Close` entry, its head
    /// that entry's digest and its count the chain's length. A bus that
    /// cannot take it is a fault beside the chain, never a chain change.
    fn send_done(&mut self) {
        let Some(c) = self.coord.as_mut() else {
            return;
        };
        let message = BusMessage {
            agent: c.policy.agent.clone(),
            run: c.run,
            seq: c.sent + 1,
            body: BusBody::Done {
                head: self.log.head(),
                entries: self.log.len() as u64,
            },
        };
        let sent = message.encode().and_then(|bytes| c.bus.send(&bytes));
        match sent {
            Ok(()) => c.sent += 1,
            Err(e) => self.fault(
                FaultSite::Bus,
                format!("the done message could not be sent: {e}"),
            ),
        }
    }

    /// Keeps the words of a failure the chain records by kind.
    fn fault(&mut self, site: FaultSite, text: String) {
        self.faults.push(LoopFault {
            turn: self.turn_number(),
            site,
            text,
        });
    }

    fn turn_number(&self) -> u32 {
        self.completed + 1
    }

    fn remaining(&self) -> u64 {
        self.plan
            .parts()
            .budget
            .wall_millis
            .saturating_sub(self.elapsed)
    }

    /// One reading of the run control, recorded before it is acted on.
    fn read(&mut self, point: InputPoint) -> Result<(), OmError> {
        let reading = self.control.read();
        self.mint(EntryKind::Input {
            turn: self.turn_number(),
            point,
            elapsed_millis: reading.elapsed_millis,
            cancelled: reading.cancelled,
        })?;
        self.elapsed = self.elapsed.max(reading.elapsed_millis);
        self.cancelled |= reading.cancelled;
        self.out_of_time = self.elapsed >= self.plan.parts().budget.wall_millis;
        Ok(())
    }

    /// The plan's live policy (packet HAR-LIVE, plan version 11), if any.
    fn live(&self) -> Option<LivePolicy> {
        self.plan.parts().policy.live
    }

    /// True when the plan's policy asks for the hook readings (packet
    /// LOOP-2).
    fn hooks(&self) -> bool {
        self.plan.parts().policy.hooks
    }

    /// The reading after model attempt `attempt` returned, and the server's
    /// request id for it when the port has one. Hooks only.
    fn after_model(&mut self, attempt: u32) -> Result<(), OmError> {
        let sealed = self.plan.parts().policy.sealed;
        if self.hooks() {
            self.read(InputPoint::AfterModel(attempt))?;
        }
        if sealed {
            // Packet SEAL: every attempt, answered or not, says what served
            // it, with or without hooks.
            self.mint(EntryKind::Sealed {
                turn: self.turn_number(),
                attempt,
                request_id: self.model.served_id(),
                at: self.model.served_at(),
            })?;
            return Ok(());
        }
        if !self.hooks() {
            return Ok(());
        }
        if let Some(request_id) = self.model.served_id() {
            self.mint(EntryKind::Served {
                turn: self.turn_number(),
                attempt,
                request_id,
            })?;
        }
        Ok(())
    }

    /// The reading after call `index` returned from a port. Hooks only.
    fn after_tool(&mut self, index: u32) -> Result<(), OmError> {
        if self.hooks() {
            self.read(InputPoint::AfterTool(index))?;
            self.poll_bus()?;
        }
        Ok(())
    }

    fn close_summary(&mut self, outcome: LoopOutcome) -> Result<Option<SummaryRecord>, OmError> {
        let chosen = match (&self.summary, outcome) {
            (Some(held), _) => Some(held.clone()),
            (None, _) if !self.last_text.is_empty() => {
                Some((SummaryLabel::PartialLastText, self.last_text.clone()))
            }
            _ => None,
        };
        match chosen {
            None => Ok(None),
            Some((label, bytes)) => {
                let digest = self.store.put(&bytes)?;
                self.summary = Some((label, bytes));
                Ok(Some(SummaryRecord { label, digest }))
            }
        }
    }

    // ------------------------------------------------------------ one turn

    fn step(&mut self) -> Result<After, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let budget = plan.parts().budget;
        if self.completed >= budget.max_turns {
            return Ok(After::Stop(LoopOutcome::TurnLimit));
        }
        if plan.parts().policy.acting.is_some() && self.trigger.is_none() {
            // Packet GOV-ACT: the governor's choice, once, before the first
            // request, and it is what the rest of the run resets at.
            let options = trigger_options(plan, self.window);
            let default = options.first().map_or(0, |o| o.value);
            self.trigger = self.govern(LoopPoint::Trigger, default, &options)?;
        }
        if let Some(outcome) = self.pause()? {
            return Ok(After::Stop(outcome));
        }
        self.read(InputPoint::TurnStart)?;
        self.poll_bus()?;
        if self.cancelled {
            return Ok(After::Stop(LoopOutcome::Cancelled));
        }
        if self.coord.as_ref().is_some_and(|c| c.exhausted) {
            return Ok(After::Stop(LoopOutcome::Stalled));
        }
        if self.out_of_time {
            self.summary_turn()?;
            return Ok(After::Stop(LoopOutcome::TimeBudget));
        }
        if self.tool_calls >= budget.max_tool_calls {
            return Ok(After::Stop(LoopOutcome::ToolCallLimit));
        }
        if let Some(context) = self.last_context {
            let window = u64::from(self.window);
            let allowed = window * u64::from(budget.window_stop_permille) / 1000;
            let needed = context + u64::from(plan.parts().sampling.max_output_tokens);
            let archived = match &plan.parts().archive {
                Some(policy) if needed > window * u64::from(policy.trigger_permille) / 1000 => {
                    self.archive(policy)?
                }
                _ => false,
            };
            if let Some(policy) = &plan.parts().policy.reset {
                if self.reset_allowed(context, needed > allowed)
                    && plan.parts().policy.acting.is_none()
                {
                    // Packet GOV, decision point "reset or continue": the
                    // next request as it stands, or a reset's report at its
                    // token budget beside the same output allowance.
                    let out = u64::from(plan.parts().sampling.max_output_tokens);
                    let report = window * u64::from(policy.budget_permille) / 1000;
                    let due = needed > window * u64::from(policy.trigger_permille) / 1000;
                    self.govern(
                        LoopPoint::Reset,
                        u16::from(due),
                        &[
                            LoopOption {
                                value: 0,
                                tokens: needed,
                            },
                            LoopOption {
                                value: 1,
                                tokens: report + out,
                            },
                        ],
                    )?;
                }
            }
            let chosen = self.trigger;
            let starts = self.turn_begun != self.user_turn;
            self.turn_begun = self.user_turn;
            let past = |permille: u16| needed > window * u64::from(permille) / 1000;
            let at_start = starts
                && plan.parts().policy.turn_start_reset.is_some_and(past)
                && self.reset_ready();
            let due = |policy: &ResetPolicy| {
                past(chosen.unwrap_or(policy.trigger_permille))
                    && self.reset_allowed(context, needed > allowed)
            };
            let policy = plan.parts().policy.reset.as_ref();
            let due = policy.is_some_and(due);
            let reset = match policy {
                Some(policy) if at_start || due => {
                    let bar = self.reset_at;
                    match self.reset(policy)? {
                        Ok(number) => {
                            if !due {
                                // It came early, in no one's way: the bar
                                // inside a turn stays where it was.
                                self.reset_at = bar;
                            }
                            Some(number)
                        }
                        Err(words) => {
                            self.fault(
                                FaultSite::Reset {
                                    number: self.resets.len() as u32 + 1,
                                },
                                words,
                            );
                            if due {
                                return Ok(After::Stop(LoopOutcome::ReportUnrenderable));
                            }
                            // The run did not need the early reset: it goes on
                            // with its context, the refusal on its faults.
                            None
                        }
                    }
                }
                Some(_) | None => None,
            };
            if let Some(number) = reset {
                // The window is the system text and the report: no other
                // notice joins it this turn.
                self.last_context = None;
                self.check_pinned()?;
                return self.normal_turn(Some(NoticeRole::Reset(number)));
            }
            if archived {
                // The size of the smaller request is known once the endpoint
                // reports it.
                self.last_context = None;
            } else if needed > allowed {
                return Ok(After::Stop(LoopOutcome::ContextWindow));
            }
        }
        self.check_pinned()?;
        let lead = match self.coord_notice() {
            Some(role) => Some(role),
            None => self.lead_notice(),
        };
        self.normal_turn(lead)
    }

    /// Fails the run, loudly, when the pinned head is not the one its digest
    /// names (packet PH-1). Nothing outside an archive step may change it.
    fn check_pinned(&self) -> Result<(), OmError> {
        let found = span_digest(&self.messages[..self.pinned_len])?;
        if found != self.pinned {
            return Err(refuse(
                "the pinned head of the history is not the one its digest names (system, task and archive pointers must never change)",
                format!(
                    "turn={}, pinned_len={}, expected={}, found={found}",
                    self.turn_number(),
                    self.pinned_len,
                    self.pinned
                ),
            ));
        }
        Ok(())
    }

    /// One archive step (packet PH-1). Returns false, changing nothing, when
    /// the carving floor leaves nothing to archive.
    fn archive(&mut self, policy: &ArchivePolicy) -> Result<bool, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let start = self.pinned_len;
        let assistants: Vec<usize> = (start..self.messages.len())
            .filter(|&i| matches!(self.messages[i], Message::Assistant { .. }))
            .collect();
        let keep = policy.keep_recent_turns as usize;
        if assistants.len() <= keep {
            return Ok(false);
        }
        let mut cut = assistants[assistants.len() - keep];
        while cut > start && matches!(self.messages[cut - 1], Message::Notice { .. }) {
            cut -= 1;
        }
        if cut == start {
            return Ok(false);
        }
        let span: Vec<Message> = self.messages[start..cut].to_vec();
        let bytes = encode_span(&span)?;
        let digest = self.store.put(&bytes)?;
        let index = self.archives.len() as u32 + 1;
        let Some(recall) = plan
            .parts()
            .tools
            .iter()
            .find(|t| matches!(t.target, ToolTarget::Recall))
        else {
            return Err(refuse(
                "a plan with an archive policy has no recall tool (the plan check rules this out)",
                format!("turn={}", self.turn_number()),
            ));
        };
        let pointer = Message::Notice {
            role: NoticeRole::Archived(index),
            text: shown::pointer_text(
                &policy.pointer_text,
                &recall.offer.name,
                index,
                &span,
                self.prefix_stable(),
            ),
        };
        // The new pinned head is named from the old one and the pointer,
        // before the history is touched: a step that disturbed the head
        // fails the check that follows it.
        let mut head = self.messages[..start].to_vec();
        head.push(pointer.clone());
        // Packet PIN-1 (C65): the core view is refreshed with the head, in
        // the place it holds, or put before the first archive pointer.
        let mut start = start;
        if let Some(core) = shown::core_view(&self.core) {
            let core = Message::Notice {
                role: NoticeRole::Core,
                text: core,
            };
            let held = head.iter().position(|m| {
                matches!(
                    m,
                    Message::Notice {
                        role: NoticeRole::Core,
                        ..
                    }
                )
            });
            match held {
                Some(at) => {
                    head[at] = core.clone();
                    self.messages[at] = core;
                }
                None => {
                    let at = head
                        .iter()
                        .position(|m| {
                            matches!(
                                m,
                                Message::Notice {
                                    role: NoticeRole::Archived(_),
                                    ..
                                }
                            )
                        })
                        .unwrap_or(start);
                    head.insert(at, core.clone());
                    self.messages.insert(at, core);
                    self.pinned_len += 1;
                    start += 1;
                    cut += 1;
                }
            }
        }
        self.pinned = span_digest(&head)?;
        self.pinned_len += 1;
        self.messages.splice(start..cut, [pointer]);
        self.archives.push((digest, span.len() as u32));
        self.mint(EntryKind::Archive {
            turn: self.turn_number(),
            index,
            span: digest,
            span_len: bytes.len() as u64,
            messages: span.len() as u32,
            pinned: self.pinned,
        })?;
        Ok(true)
    }

    /// Packet GOV: shows a loop point to the regulator of a governed plan
    /// and records its verdict, which it returns. Only an acting plan's
    /// trigger runs it; at the other points the default runs whatever it
    /// says. Nothing of it joins a request. Not governed: nothing.
    fn govern(
        &mut self,
        point: LoopPoint,
        default: u16,
        options: &[LoopOption],
    ) -> Result<Option<u16>, OmError> {
        let turn = self.turn_number();
        let Some(port) = self.regulator.as_mut() else {
            return Ok(None);
        };
        if !options.iter().any(|o| o.value == default) {
            return Err(refuse(
                "a loop point's default is not one of its options",
                format!("turn={turn}, point={point:?}, default={default}"),
            ));
        }
        let verdict = port.decide(point, turn, default, options)?;
        if verdict.receipt == Digest32::ZERO || !options.iter().any(|o| o.value == verdict.proposed)
        {
            return Err(refuse(
                "the regulator's verdict names no receipt or a value that is not an option",
                format!(
                    "turn={turn}, point={point:?}, proposed={}, receipt={}",
                    verdict.proposed, verdict.receipt
                ),
            ));
        }
        self.mint(EntryKind::Governed {
            turn,
            point,
            default,
            proposed: verdict.proposed,
            receipt: verdict.receipt,
        })?;
        Ok(Some(verdict.proposed))
    }

    /// True when a reset may be made now (packet CTX-1b): no readback is
    /// due, and a turn after the last matched readback has completed.
    ///
    /// Under a lean reset ([`RunPolicy::lean_reset`], packet GOV-ACT) the
    /// context must also hold twice what the last reset dropped, or be too
    /// large for the next request (`stopping`). A trigger below what a task
    /// needs in view at once would otherwise loop for ever: read, reset, read
    /// again. The bar never comes down, and a reset where a user turn starts
    /// ([`RunPolicy::turn_start_reset`]) leaves it as it was, so what fits the
    /// window is in view together after at most the binary logarithm of its
    /// size over the trigger resets.
    fn reset_allowed(&self, context: u64, stopping: bool) -> bool {
        let grown = !self.plan.parts().policy.lean_reset
            || stopping
            || context >= self.reset_at.saturating_mul(2);
        grown && self.reset_ready()
    }

    /// No readback is due, and a turn after the last matched one has
    /// completed.
    fn reset_ready(&self) -> bool {
        self.readback.is_none() && self.restated_turn.is_none_or(|t| self.completed > t)
    }

    /// One reset (packet CTX-1b, R22 card section 13): the facts of the
    /// chain so far, their rendering under the budget, both stored; the
    /// history but the system text stored as one span and dropped; the
    /// report committed to the plan's memory when it names one; the
    /// `Reset` entry; and the window becomes the system text and the
    /// report. Returns the reset's number, or the words of a render refusal
    /// (nothing is minted or changed then, and the run closes
    /// `report_unrenderable`: never a silent truncation).
    ///
    /// The budget is `window * budget_permille / 1000` tokens, turned into
    /// bytes by [`REPORT_BYTES_PER_TOKEN`]; both are in the entry. The
    /// commit is not counted as a new memory entry for the stall rule: the
    /// report restates the record, it learns nothing. No hook reading is
    /// taken around the commit (no call index names it).
    fn reset(&mut self, policy: &ResetPolicy) -> Result<Result<u32, String>, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let number = self.resets.len() as u32 + 1;
        let facts = sitrep::facts_for_reset(&self.log, plan, &*self.store)?;
        let budget_tokens = u64::from(self.window) * u64::from(policy.budget_permille) / 1000;
        if budget_tokens == 0 {
            return Ok(Err(format!(
                "reset {number}: the report budget is 0 tokens (window={}, budget_permille={})",
                self.window, policy.budget_permille
            )));
        }
        let budget_bytes = budget_tokens * REPORT_BYTES_PER_TOKEN;
        let Ok(budget) = usize::try_from(budget_bytes) else {
            return Ok(Err(format!(
                "reset {number}: the byte budget does not fit this machine (budget_bytes={budget_bytes})"
            )));
        };
        // Packet CTX-2: under a graph policy, the neighbourhood and the files
        // it hands in, from the chain before the `Reset` entry.
        let handing = match plan.parts().policy.graph {
            None => None,
            Some(gp) => Some(graph::at_reset(
                &facts,
                &self.log,
                plan,
                &*self.store,
                gp,
                self.window,
            )?),
        };
        let section = handing.as_ref().map(|h| h.section.clone());
        let shown = Shown::to_the_model(&plan.parts().policy);
        let rendered = match sitrep::render_with(&facts, section.as_ref(), budget, shown) {
            Ok(r) => r,
            Err(e) => {
                return Ok(Err(format!(
                    "reset {number}: the situation report cannot be rendered under its budget ({budget_tokens} tokens, {budget_bytes} bytes at {REPORT_BYTES_PER_TOKEN} bytes per token): {e}"
                )))
            }
        };
        let facts_digest = self.store.put(&facts.encode())?;
        let text = rendered.text.into_bytes();
        let text_digest = self.store.put(&text)?;
        let dropped: Vec<Message> = self.messages[1..].to_vec();
        let dropped_digest = self.store.put(&encode_span(&dropped)?)?;
        let memory = match self.memory.as_mut() {
            None => ResetMemory::None,
            Some((port, id)) => {
                let id = *id;
                let receipt = self.log.head();
                let sources = self.research.clone();
                let answered = port.commit(&text, receipt, &sources).and_then(|answer| {
                    match answer {
                        MemoryAnswer::Committed { .. } => {}
                        MemoryAnswer::Recalled { .. } => {
                            return Err(refuse(
                                "the memory port answered a commit with a recall",
                                format!("reset={number}"),
                            ))
                        }
                    }
                    answer.encode()
                });
                match answered {
                    Ok(bytes) => ResetMemory::Committed {
                        memory: id,
                        answer: self.store.put(&bytes)?,
                    },
                    Err(e) => {
                        self.fault(FaultSite::Reset { number }, e.to_string());
                        ResetMemory::Failed { memory: id }
                    }
                }
            }
        };
        self.mint(EntryKind::Reset(ResetBody {
            turn: self.turn_number(),
            number,
            facts: facts_digest,
            text: text_digest,
            text_len: text.len() as u64,
            budget_tokens,
            budget_bytes,
            cuts: rendered.cuts.len() as u32,
            dropped_first: 1,
            dropped_last: dropped.len() as u32,
            dropped: dropped_digest,
            memory,
        }))?;
        self.messages.truncate(1);
        self.rider_open = false;
        if let Some(h) = &handing {
            self.mint(EntryKind::Handed(HandedBody {
                reset: number,
                graph: h.graph,
                entries: h.entries,
                neighbourhood: h.neighbourhood.digest(),
                file_bytes: h.file_bytes,
                budget_bytes: h.budget_bytes,
                handed: h.pinned.iter().map(|(k, _)| *k).collect(),
                cut: h.cut.clone(),
                pins: h.pins.clone(),
            }))?;
            for (i, (_, pinned)) in h.pinned.iter().enumerate() {
                self.messages.push(Message::Notice {
                    role: NoticeRole::Pinned(i as u32 + 1),
                    text: pinned.clone(),
                });
            }
        }
        // Packet PIN-1 (C65): what the model pinned outlives a reset.
        if let Some(core) = shown::core_view(&self.core) {
            self.messages.push(Message::Notice {
                role: NoticeRole::Core,
                text: core,
            });
        }
        self.messages.push(Message::Notice {
            role: NoticeRole::Reset(number),
            text,
        });
        self.pinned_len = self.messages.len();
        self.pinned = span_digest(&self.messages)?;
        self.resets.push((facts_digest, facts));
        self.reset_graphs.push(section);
        self.readback = Some((number, 0));
        self.reset_at = self.last_context.unwrap_or(self.reset_at);
        Ok(Ok(number))
    }

    /// At most one notice at the head of a turn.
    fn lead_notice(&mut self) -> Option<NoticeRole> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let budget = parts.budget;
        if !self.warned && self.remaining() <= budget.warn_remaining_millis {
            self.warned = true;
            let role = NoticeRole::TimeWarning;
            self.give_notice(role, parts.texts.time_warning.clone());
            return Some(role);
        }
        let turns_left = u64::from(budget.max_turns) - u64::from(self.completed);
        for (i, rule) in parts.notices.iter().enumerate() {
            if self.fired[i] {
                continue;
            }
            let due = match rule.when {
                NoticeWhen::TurnsRemaining(n) => turns_left <= u64::from(n),
                NoticeWhen::TurnsUsedPermille(m) => {
                    u64::from(self.completed) * 1000 >= u64::from(m) * u64::from(budget.max_turns)
                }
            };
            if due {
                self.fired[i] = true;
                let role = NoticeRole::Schedule(i as u32);
                self.give_notice(role, rule.text.clone());
                return Some(role);
            }
        }
        None
    }

    fn request(&self, offers: bool, max_output_tokens: u32) -> ModelRequest {
        let parts = self.plan.parts();
        let mut sampling = parts.sampling;
        sampling.max_output_tokens = max_output_tokens;
        ModelRequest {
            messages: self.messages.clone(),
            // Packet HAR-LATE: a tool the plan offers from a later user turn
            // joins the list at the first request of that turn.
            tools: if offers {
                self.plan.offers_at(self.user_turn)
            } else {
                Vec::new()
            },
            sampling,
        }
    }

    /// Stores the request's encoding, or says it cannot be written.
    fn store_request(
        &mut self,
        request: &ModelRequest,
    ) -> Result<Option<(Digest32, u64)>, OmError> {
        match request.encode() {
            Ok(bytes) => {
                let digest = self.store.put(&bytes)?;
                Ok(Some((digest, bytes.len() as u64)))
            }
            Err(e) => {
                self.fault(
                    FaultSite::Request,
                    format!("the request has no encoding: {e}"),
                );
                Ok(None)
            }
        }
    }

    /// Asks the model, retrying by policy. `attempts` is how many tries this
    /// call may have. `bound_by_run` is true for every call but the summary
    /// call after the wall.
    ///
    /// The limit of one try, without a live policy: the model-call limit,
    /// and for a call bound by the run the time left to the wall if that is
    /// less (at least 1 ms); the summary call gets the whole model-call
    /// limit, and a retry waits its whole wait.
    ///
    /// With a live policy (packet HAR-LIVE): a call bound by the run gets
    /// the model-call limit or the time left to the wall, whichever is
    /// less, and never less than [`MIN_MODEL_CALL_MILLIS`]; the summary call
    /// gets the model-call limit or the policy's grace, whichever is less;
    /// and the run control is read after a failed try
    /// ([`InputPoint::BeforeWait`]), so the wait before the retry is no
    /// longer than the time that reading leaves, and a cancel or a spent
    /// wall read there ends the call without waiting.
    ///
    /// With a live policy that reads before the end (packet HAR-WALL-END,
    /// plan version 18): after a failed try of a call bound by the run that
    /// no retry follows, the run control is read once more
    /// ([`InputPoint::BeforeEnd`]); a cancel or a spent wall read there
    /// ends the call interrupted, as it does when read before a retry
    /// wait, so one event (the wall reached during a model call) closes the
    /// run under one outcome whichever try it falls on.
    fn call_model(
        &mut self,
        request: &ModelRequest,
        attempts: u32,
        bound_by_run: bool,
        failures: &mut Vec<ModelFailureKind>,
    ) -> Result<CallEnd, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let policy = parts.retry;
        let call_wall = parts.budget.model_call_wall_millis;
        loop {
            let wall = match (self.live(), bound_by_run) {
                (None, true) => call_wall.min(self.remaining()).max(1),
                (None, false) => call_wall,
                (Some(_), true) => call_wall.min(self.remaining().max(MIN_MODEL_CALL_MILLIS)),
                (Some(live), false) => call_wall.min(live.summary_grace_millis),
            };
            let answered = self.model.complete(request, wall);
            self.after_model(failures.len() as u32 + 1)?;
            let (kind, why) = match answered {
                Ok(mut reply) => {
                    if self.live().is_none() {
                        // Without a live policy the loop keeps no reasoning
                        // text: the reply recorded is the one every plan of
                        // version 1 to 10 has always recorded.
                        reply.reasoning = None;
                    }
                    match self.uncarried(&reply) {
                        Some(why) => (ModelFailureKind::Malformed, why),
                        None => match reply.encode() {
                            Ok(bytes) => return Ok(CallEnd::Reply(Box::new(reply), bytes)),
                            Err(e) => (
                                ModelFailureKind::Malformed,
                                format!("the reply has no encoding: {e}"),
                            ),
                        },
                    }
                }
                Err(e) => (e.kind, e.detail),
            };
            failures.push(kind);
            let tried = failures.len() as u32;
            self.fault(FaultSite::ModelCall { attempt: tried }, why);
            if !kind.retryable() || tried >= attempts.min(policy.max_attempts) {
                if bound_by_run && self.live().is_some_and(|l| l.read_before_end) {
                    self.read(InputPoint::BeforeEnd(tried))?;
                    if self.cancelled || self.out_of_time {
                        return Ok(CallEnd::Interrupted);
                    }
                }
                return Ok(CallEnd::Gave(kind));
            }
            let shift = (tried - 1).min(62);
            let wait = policy
                .first_wait_millis
                .saturating_mul(1u64 << shift)
                .min(policy.max_wait_millis);
            let wait = if self.live().is_some() {
                self.read(InputPoint::BeforeWait(tried))?;
                if self.cancelled || self.out_of_time {
                    return Ok(CallEnd::Interrupted);
                }
                wait.min(self.remaining())
            } else {
                wait
            };
            self.control.pause(wait);
            self.read(InputPoint::AfterWait(tried))?;
            if self.cancelled || self.out_of_time {
                return Ok(CallEnd::Interrupted);
            }
        }
    }

    /// Packet HAR-NOTICE: under a prefix-stable plan, the words of a reply
    /// whose call has an id or a name that no chat history can carry as a
    /// native call (empty, or not UTF-8: the wire writes JSON strings, and
    /// an empty id names no call), or `None`. Such a reply is refused as
    /// `Malformed` before anything of it is kept, never rewritten. The HTTP
    /// edge refuses both at its own reader, so only another model port can
    /// give one. Any other plan takes the reply as before.
    ///
    /// Packet HAR-LIVE: under a live policy, the same for a reasoning text
    /// that is not UTF-8, which no later request could send back.
    fn uncarried(&self, reply: &ModelReply) -> Option<String> {
        if !self.prefix_stable() {
            return None;
        }
        if let (Some(_), Some(reasoning)) = (self.live(), &reply.reasoning) {
            if let Err(e) = std::str::from_utf8(reasoning) {
                return Some(format!(
                    "the reply's reasoning text is not UTF-8, so no later request can send it back (len={}, valid_up_to={})",
                    reasoning.len(),
                    e.valid_up_to()
                ));
            }
        }
        reply.calls.iter().enumerate().find_map(|(k, c)| {
            let bad = |b: &[u8]| b.is_empty() || std::str::from_utf8(b).is_err();
            let what = match (bad(&c.call.id), bad(&c.call.name)) {
                (false, false) => return None,
                (true, false) => "id",
                (false, true) => "name",
                (true, true) => "id and name",
            };
            Some(format!(
                "the reply's call {k} has an empty or non-UTF-8 {what}, which no chat history can carry as a native call (id_len={}, name_len={})",
                c.call.id.len(),
                c.call.name.len()
            ))
        })
    }

    fn mint_turn(&mut self, body: TurnBody) -> Result<(), OmError> {
        let index = self.mint(EntryKind::Turn(body))?;
        crate::trace::record_turn(&self.log, index)?;
        self.completed += 1;
        Ok(())
    }

    /// The one bounded turn after the wall budget: no tools offered, a
    /// smaller token limit, one attempt (C44 b).
    ///
    /// Under a live policy (packet HAR-LIVE) the request offers the same
    /// tools as every other request: the tool list is part of the prompt's
    /// prefix, and a request without it shares none of the earlier prompt.
    /// What says "no more tool calls" is the time-up notice, which rides in
    /// the last tool result when one is unsent and is a user message
    /// otherwise. A call the reply makes all the same is not run: it is
    /// recorded as refused, skipped because time is up, and the summary is
    /// the content that came beside it. An empty content is no summary; the
    /// close then holds the last non-empty reply text under its own label,
    /// or nothing.
    fn summary_turn(&mut self) -> Result<(), OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let role = NoticeRole::TimeUp;
        self.give_notice(role, parts.texts.time_up.clone());
        let tokens = parts
            .sampling
            .max_output_tokens
            .min(parts.budget.summary_max_tokens);
        let request = self.request(self.live().is_some(), tokens);
        // Every built request closes the rider. Here no notice can follow
        // (the run stops after the summary turn), so nothing observes it:
        // it keeps the rule the same for every request.
        self.rider_open = false;
        let stored = self.store_request(&request)?;
        let mut failures = Vec::new();
        let (request_digest, request_len) = stored.unwrap_or((Digest32::ZERO, 0));
        let end = if stored.is_some() {
            self.call_model(&request, 1, false, &mut failures)?
        } else {
            failures.push(ModelFailureKind::Unrenderable);
            CallEnd::Gave(ModelFailureKind::Unrenderable)
        };
        let mut body = TurnBody {
            turn: self.turn_number(),
            shape: TurnShape::Summary,
            lead_notice: Some(role),
            request: request_digest,
            request_len,
            failures,
            reply: None,
            tail_notice: None,
            calls: Vec::new(),
            tokens_total: self.tokens,
            tool_calls_total: self.tool_calls,
            idle_turns: self.idle,
        };
        if let CallEnd::Reply(reply, bytes) = end {
            body.reply = Some(self.take_reply(&reply, &bytes)?);
            body.tokens_total = self.tokens;
            if !reply.text.is_empty() {
                self.summary = Some((SummaryLabel::TimeSummary, reply.text.clone()));
            }
            for native in &reply.calls {
                body.calls.push(CallRecord {
                    id: sha256(&native.call.id),
                    name: sha256(&native.call.name),
                    args: sha256(&native.call.raw_arguments),
                    disposition: Disposition::Refused(CallRefusal::Skipped(SkipCause::TimeUp)),
                    shown: sha256(
                        shown::skipped_text("the wall budget is spent; this was the summary turn")
                            .as_bytes(),
                    ),
                });
            }
        }
        self.mint_turn(body)?;
        Ok(())
    }

    /// Stores a reply's encoding and adds its tokens.
    fn take_reply(&mut self, reply: &ModelReply, bytes: &[u8]) -> Result<ReplyRecord, OmError> {
        let digest = self.store.put(bytes)?;
        let used = u64::from(reply.usage.prompt_tokens) + u64::from(reply.usage.completion_tokens);
        self.tokens += used;
        self.last_context = Some(used);
        Ok(ReplyRecord {
            digest,
            len: bytes.len() as u64,
            usage: reply.usage,
            stop: reply.stop,
        })
    }

    fn normal_turn(&mut self, lead: Option<NoticeRole>) -> Result<After, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let request = self.request(true, parts.sampling.max_output_tokens);
        self.rider_open = false;
        let stored = self.store_request(&request)?;
        let (request_digest, request_len) = stored.unwrap_or((Digest32::ZERO, 0));
        let mut failures = Vec::new();
        let end = if stored.is_some() {
            self.call_model(&request, parts.retry.max_attempts, true, &mut failures)?
        } else {
            failures.push(ModelFailureKind::Unrenderable);
            CallEnd::Gave(ModelFailureKind::Unrenderable)
        };
        let mut body = TurnBody {
            turn: self.turn_number(),
            shape: TurnShape::Normal,
            lead_notice: lead,
            request: request_digest,
            request_len,
            failures,
            reply: None,
            tail_notice: None,
            calls: Vec::new(),
            tokens_total: self.tokens,
            tool_calls_total: self.tool_calls,
            idle_turns: self.idle,
        };
        match end {
            CallEnd::Interrupted => {
                self.mint_turn(body)?;
                Ok(After::Continue)
            }
            CallEnd::Gave(kind) => {
                self.mint_turn(body)?;
                Ok(After::Stop(LoopOutcome::ModelFailed(kind)))
            }
            CallEnd::Reply(reply, bytes) => {
                body.reply = Some(self.take_reply(&reply, &bytes)?);
                let after = self.handle_reply(&reply, &mut body)?;
                body.tokens_total = self.tokens;
                body.tool_calls_total = self.tool_calls;
                body.idle_turns = self.idle;
                self.mint_turn(body)?;
                self.after_receipt(after)
            }
        }
    }

    // ------------------------------------------------------------- a reply

    fn handle_reply(&mut self, reply: &ModelReply, body: &mut TurnBody) -> Result<After, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        if !reply.text.is_empty() {
            self.last_text = reply.text.clone();
        }
        // Packet KIT-3: under typed calls, a call that does not pass its type
        // is not a call: it is refused here and never enters the history.
        let misfits = shown::misfits(plan, reply);
        let untyped: Vec<String> = misfits.iter().flatten().map(|(_, t)| t.clone()).collect();
        let assistant = self.assistant_message(reply, &misfits);
        self.messages.push(assistant);
        let ceiling_hit = match (parts.policy.plan_first, parts.budget.tokens) {
            (Some(tranche), _) => {
                let approvals = self.coord.as_ref().map_or(0, |c| c.approvals);
                self.tokens >= tranche.saturating_mul(1 + u64::from(approvals))
            }
            (None, TokenCeiling::Unlimited) => false,
            (None, TokenCeiling::Limit(limit)) => self.tokens >= limit,
        };

        let mut finished = false;
        // A finish or a yield beside other calls refuses them all, the ones
        // that did not pass their types counted among them.
        let several = !reply.truncated && reply.calls.len() > 1;
        let finish_beside = several && self.holds_finish(&reply.calls);
        let yield_beside = several && !finish_beside && self.holds_yield(&reply.calls);
        for ((index, native), misfit) in reply.calls.iter().enumerate().zip(misfits) {
            if let Some((reason, text)) = misfit {
                let record = refusal(native, reason, &text);
                self.count_failed(native, &record, body);
                body.calls.push(record);
            } else if reply.truncated {
                // The reply was cut by the output limit: nothing in it is
                // trusted.
                self.refuse_call(
                    native,
                    CallRefusal::ReplyTruncated,
                    shown::truncated_call_text().to_string(),
                    body,
                );
            } else if finish_beside {
                let text = if self.is_finish(native) {
                    shown::finish_beside_text()
                } else {
                    shown::turn_refused_text()
                };
                self.refuse_call(
                    native,
                    CallRefusal::FinishBesideOthers,
                    text.to_string(),
                    body,
                );
            } else if yield_beside {
                let text = if self.is_yield(native) {
                    shown::yield_beside_text()
                } else {
                    shown::turn_refused_yield_text()
                };
                self.refuse_call(
                    native,
                    CallRefusal::YieldBesideOthers,
                    text.to_string(),
                    body,
                );
            } else {
                if ceiling_hit {
                    self.refuse_call(
                        native,
                        CallRefusal::Skipped(SkipCause::TokenCeiling),
                        shown::skipped_text("the token ceiling was reached by this reply"),
                        body,
                    );
                    continue;
                }
                if !self.cancelled && !self.out_of_time {
                    self.read(InputPoint::BeforeCall(index as u32))?;
                }
                if self.cancelled {
                    self.refuse_call(
                        native,
                        CallRefusal::Skipped(SkipCause::Cancelled),
                        shown::skipped_text("the run was cancelled"),
                        body,
                    );
                    continue;
                }
                if self.out_of_time {
                    self.refuse_call(
                        native,
                        CallRefusal::Skipped(SkipCause::TimeUp),
                        shown::skipped_text("the wall budget is spent"),
                        body,
                    );
                    continue;
                }
                let (record, text) = self.one_call(index as u32, native)?;
                match record.disposition {
                    Disposition::Finished { .. } => finished = true,
                    Disposition::Refused(_)
                    | Disposition::Gated { .. }
                    | Disposition::FinishRefused { .. } => {}
                    _ => self.since_attempt.push((record.name, record.args)),
                }
                self.feed(native, record, text, body);
                if let Some(user) = self.pending_user.take() {
                    // Packet HAR-TURN: the next user turn follows the yield's
                    // result, as the user's own message.
                    self.messages.push(Message::User(user));
                }
            }
        }

        // Packet HAR-YIELD: under text yields an uncut reply with no call is
        // the yield of the current user turn, unless a readback is due (the
        // reset's readback must be the first call; such a reply is idle, as
        // under any plan) or this reply reached the token ceiling (the run
        // ends here, and no source is asked for a turn it would not take).
        let text_yield = self.text_yields()
            && !reply.truncated
            && reply.calls.is_empty()
            && !ceiling_hit
            && self.readback.is_none();
        if text_yield {
            self.text_yield(reply)?;
        }

        // Packet HAR-NOTICE: what the reply put into the history (its
        // assistant message, then one tool result per call) has not been
        // sent yet. Whether a notice can ride is `rider_target`'s answer:
        // a reply with no call leaves its assistant message last, so there
        // is nothing to ride in.
        self.rider_open = true;

        // The idle count and the notices that follow the results.
        let mut tail = None;
        if reply.truncated {
            self.idle += 1;
            tail = Some((NoticeRole::Truncated, parts.texts.truncated.clone()));
        } else if text_yield {
            // Packet HAR-YIELD: a text yield is not idle and earns no
            // notice; the count starts over, as after a yield call.
            self.idle = 0;
        } else if !untyped.is_empty() {
            // Packet KIT-3: a reply with no typed call made none.
            if untyped.len() == reply.calls.len() {
                self.idle += 1;
            } else {
                self.idle = 0;
            }
            let text = shown::untyped_text(&untyped);
            tail = Some((NoticeRole::Untyped, text.into_bytes()));
        } else if reply.calls.is_empty() {
            self.idle += 1;
            if self.idle < parts.budget.idle_turn_limit {
                tail = Some((NoticeRole::IdleContinue, parts.texts.idle_continue.clone()));
            }
        } else {
            self.idle = 0;
            if self.live().is_some() {
                if let Some(fact) = self.repeat_fact(reply, body)? {
                    tail = Some((NoticeRole::RepeatWarning, fact.into_bytes()));
                }
            } else if self.repeat_reached(body) {
                tail = Some((
                    NoticeRole::RepeatWarning,
                    parts.texts.repeat_warning.clone(),
                ));
            }
        }
        if let Some((role, text)) = tail {
            body.tail_notice = Some(role);
            if let Some(at) = self.give_notice(role, text) {
                // Packet HAR-NOTICE: the notice rode in the reply's last tool
                // result, so that call's `shown` is the digest of the text
                // the model is shown, notice included.
                self.reshown(at, body)?;
            }
        }

        if finished {
            return Ok(After::Stop(LoopOutcome::Finished));
        }
        if let Some(outcome) = self.turns_over {
            return Ok(After::Stop(outcome));
        }
        if self.stall_reached {
            return Ok(After::Stop(LoopOutcome::Stalled));
        }
        if self.readback_failed {
            return Ok(After::Stop(LoopOutcome::ReadbackFailed));
        }
        if ceiling_hit {
            return Ok(After::Stop(LoopOutcome::TokenCeiling));
        }
        if self.idle >= parts.budget.idle_turn_limit {
            return Ok(After::Stop(LoopOutcome::IdleLimit));
        }
        Ok(After::Continue)
    }

    fn is_finish(&self, native: &NativeCall) -> bool {
        matches!(
            self.plan.tool(&native.call.name),
            Some((
                _,
                ToolDecl {
                    target: ToolTarget::Finish,
                    ..
                }
            ))
        )
    }

    fn holds_finish(&self, calls: &[NativeCall]) -> bool {
        calls.iter().any(|c| self.is_finish(c))
    }

    fn is_yield(&self, native: &NativeCall) -> bool {
        matches!(
            self.plan.tool(&native.call.name),
            Some((
                _,
                ToolDecl {
                    target: ToolTarget::Yield,
                    ..
                }
            ))
        )
    }

    fn holds_yield(&self, calls: &[NativeCall]) -> bool {
        calls.iter().any(|c| self.is_yield(c))
    }

    /// Counts the repeated fingerprints of the calls of this turn; true when
    /// the limit is reached (and the count starts over).
    fn repeat_reached(&mut self, body: &TurnBody) -> bool {
        let limit = self.plan.parts().budget.repeat_limit;
        let mut reached = false;
        for record in &body.calls {
            if matches!(
                record.disposition,
                Disposition::Finished { .. } | Disposition::Yielded { .. }
            ) {
                continue;
            }
            let mut bytes = Vec::with_capacity(96);
            bytes.extend_from_slice(&record.name.0);
            bytes.extend_from_slice(&record.args.0);
            bytes.extend_from_slice(&record.shown.0);
            let fingerprint = sha256(&bytes);
            if self.last_fingerprint == Some(fingerprint) {
                self.same_fingerprints += 1;
            } else {
                self.last_fingerprint = Some(fingerprint);
                self.same_fingerprints = 1;
            }
            if self.same_fingerprints >= limit {
                reached = true;
                self.last_fingerprint = None;
                self.same_fingerprints = 0;
            }
        }
        reached
    }

    /// Packet HAR-LIVE, the repeat notice under a live policy: the text of
    /// the notice this turn's calls earn, or `None`.
    ///
    /// The count is the one [`Self::repeat_reached`] keeps (the same name,
    /// arguments and shown result in a row, `finish` and a yield apart),
    /// and it does not start over. When it reaches the plan's repeat limit
    /// for a call that has had no notice yet, that call gets one: a
    /// statement of how many times the call was made in the run and how
    /// many times in a row it returned the same result, with that result's
    /// digest, and no instruction ([`shown::repeat_fact_text`]). A distinct
    /// call (name and arguments) gets one notice in a run, however often it
    /// repeats afterwards. The notice is only a notice: it refuses nothing
    /// and counts toward no stall.
    fn repeat_fact(
        &mut self,
        reply: &ModelReply,
        body: &TurnBody,
    ) -> Result<Option<String>, OmError> {
        if reply.calls.len() != body.calls.len() {
            return Err(refuse(
                "a turn does not hold one record for each call of its reply",
                format!(
                    "turn={}, calls={}, records={}",
                    self.turn_number(),
                    reply.calls.len(),
                    body.calls.len()
                ),
            ));
        }
        let limit = self.plan.parts().budget.repeat_limit;
        let mut fact = None;
        for (native, record) in reply.calls.iter().zip(&body.calls) {
            if matches!(
                record.disposition,
                Disposition::Finished { .. } | Disposition::Yielded { .. }
            ) {
                continue;
            }
            let mut bytes = Vec::with_capacity(96);
            bytes.extend_from_slice(&record.name.0);
            bytes.extend_from_slice(&record.args.0);
            let call = sha256(&bytes);
            bytes.extend_from_slice(&record.shown.0);
            let fingerprint = sha256(&bytes);
            let made = match self.call_counts.iter_mut().find(|(c, _)| *c == call) {
                Some((_, n)) => {
                    *n = n.saturating_add(1);
                    *n
                }
                None => {
                    self.call_counts.push((call, 1));
                    1
                }
            };
            if self.last_fingerprint == Some(fingerprint) {
                self.same_fingerprints = self.same_fingerprints.saturating_add(1);
            } else {
                self.last_fingerprint = Some(fingerprint);
                self.same_fingerprints = 1;
            }
            if self.same_fingerprints >= limit
                && fact.is_none()
                && !self.repeat_noticed.contains(&call)
            {
                self.repeat_noticed.push(call);
                fact = Some(shown::repeat_fact_text(
                    &native.call.name,
                    made,
                    self.same_fingerprints,
                    &record.shown,
                ));
            }
        }
        Ok(fact)
    }

    /// Records a refused call and feeds the refusal back.
    fn refuse_call(
        &mut self,
        native: &NativeCall,
        reason: CallRefusal,
        text: String,
        body: &mut TurnBody,
    ) {
        self.feed(native, refusal(native, reason, &text), text, body);
    }

    /// True for a prefix-stable plan (packets HAR-ARGS and HAR-NOTICE, plan
    /// version 9).
    fn prefix_stable(&self) -> bool {
        self.plan.parts().policy.prefix_stable
    }

    /// The assistant message of a reply. Under a prefix-stable plan a call
    /// whose arguments the edge could not read stays native with its
    /// arguments replaced by the empty object `{}` (its tool result says
    /// what they were); every other call, and every call of any other plan,
    /// is the endpoint's verbatim.
    ///
    /// Packet HAR-LIVE: under a live policy the message carries the reply's
    /// reasoning text, verbatim, when the reply had one, and every later
    /// request sends it back with the message. It leaves the history only
    /// with the message itself: an archive moves it into the archived span
    /// and a reset into the dropped one, and neither the pointer nor the
    /// situation report repeats it.
    ///
    /// Packet KIT-3: a call with a misfit is left out.
    fn assistant_message(
        &self,
        reply: &ModelReply,
        misfits: &[Option<(CallRefusal, String)>],
    ) -> Message {
        let stable = self.prefix_stable();
        Message::Assistant {
            reasoning: match self.live() {
                Some(_) => reply.reasoning.clone(),
                None => None,
            },
            text: reply.text.clone(),
            calls: reply
                .calls
                .iter()
                .zip(misfits)
                .filter(|(_, misfit)| misfit.is_none())
                .map(|(c, _)| match c.args {
                    CallArgs::Malformed(_) if stable => CallRef {
                        id: c.call.id.clone(),
                        name: c.call.name.clone(),
                        raw_arguments: HELD_ARGUMENTS.to_vec(),
                    },
                    _ => c.call.clone(),
                })
                .collect(),
        }
    }

    /// Records a call and puts its tool result into the history. Under a
    /// prefix-stable plan the result of a call whose arguments the edge
    /// could not read is [`shown::held_result_text`] around its refusal. The
    /// record's `shown` is the digest of the text the model is shown.
    fn feed(
        &mut self,
        native: &NativeCall,
        mut record: CallRecord,
        text: String,
        body: &mut TurnBody,
    ) {
        let text = match native.args {
            CallArgs::Malformed(_) if self.prefix_stable() => {
                let text = shown::held_result_text(&native.call.raw_arguments, &text);
                record.shown = sha256(text.as_bytes());
                text
            }
            _ => text,
        };
        self.count_failed(native, &record, body);
        body.calls.push(record);
        self.messages.push(Message::ToolResult {
            call_id: native.call.id.clone(),
            text: text.into_bytes(),
        });
    }

    /// Adds a failed call to the ones a proposal lists.
    fn count_failed(&mut self, native: &NativeCall, record: &CallRecord, body: &TurnBody) {
        // Packet COORD-1: the failed calls a proposal lists. The refusals
        // of the redesign itself and the propose tool's answers are not
        // failures of the work, and the call of an attempt that moved (which
        // cleared the list) is not one either.
        let propose = self.propose_name();
        if let Some(c) = self.coord.as_mut() {
            let moved_here = c.moved_at.take() == Some((body.turn, body.calls.len() as u32));
            let failed = match &record.disposition {
                _ if moved_here || native.call.name == propose => false,
                Disposition::Refused(
                    CallRefusal::RedesignDue { .. }
                    | CallRefusal::SameProposal { .. }
                    | CallRefusal::ProposalNotDue
                    | CallRefusal::NotGranted,
                ) => false,
                Disposition::Refused(_)
                | Disposition::Gated { .. }
                | Disposition::ExecutorFailed { .. }
                | Disposition::MemoryFailed { .. }
                | Disposition::LibraryFailed { .. }
                | Disposition::FinishRefused { .. } => true,
                Disposition::Ran { ended, .. } => {
                    !matches!(ended, Ended::Exited(0) | Ended::ToolReturned)
                }
                _ => false,
            };
            if failed {
                if c.failed_calls.len() == MAX_FAILED_CALLS {
                    c.failed_calls.remove(0);
                }
                c.failed_calls.push(CallAt {
                    turn: body.turn,
                    call: body.calls.len() as u32,
                });
            }
        }
    }

    /// Puts a notice into the history. Under a prefix-stable plan (packet
    /// HAR-NOTICE), when the last reply put tool results into the history
    /// that no request has carried yet, the notice rides at the end of that
    /// reply's last tool result ([`shown::rider_text`]) and its index is
    /// returned; otherwise, and under every other plan, it is a message of
    /// its own (a user message on the wire) and `None` is returned.
    fn give_notice(&mut self, role: NoticeRole, text: Vec<u8>) -> Option<usize> {
        if self.prefix_stable() && self.rider_open {
            if let Some(at) = self.rider_target() {
                if let Message::ToolResult { text: result, .. } = &mut self.messages[at] {
                    let rider = shown::rider_text(role, result.len(), &text);
                    result.extend_from_slice(rider.as_bytes());
                    return Some(at);
                }
            }
        }
        self.messages.push(Message::Notice { role, text });
        None
    }

    /// The last tool result of the last assistant message, when one follows
    /// it (a user turn a yield received may stand after it).
    fn rider_target(&self) -> Option<usize> {
        for (at, m) in self.messages.iter().enumerate().rev() {
            match m {
                Message::ToolResult { .. } => return Some(at),
                Message::Assistant { .. } => return None,
                Message::System(_) | Message::User(_) | Message::Notice { .. } => {}
            }
        }
        None
    }

    /// Packet HAR-NOTICE: after a tail notice rode in tool result `at`, the
    /// `shown` of the reply's last call record becomes the digest of that
    /// result's whole text. The result is the last call's: every call of a
    /// reply puts exactly one result into the history, in the reply's
    /// order. Checked, not assumed.
    fn reshown(&self, at: usize, body: &mut TurnBody) -> Result<(), OmError> {
        // Under typed calls (packet KIT-3) a call that did not pass its type
        // has no result.
        let typed = self.plan.parts().policy.typed_calls;
        let has_result = |c: &&mut CallRecord| !(typed && c.disposition.is_untyped());
        let last = body.calls.iter_mut().rev().find(has_result);
        let (Some(record), Message::ToolResult { call_id, text }) = (last, &self.messages[at])
        else {
            return Err(refuse(
                "a notice rode in a message that is not the reply's last tool result",
                format!("turn={}, message={at}", self.turn_number()),
            ));
        };
        if record.id != sha256(call_id) {
            return Err(refuse(
                "a notice rode in a tool result that is not the reply's last call's",
                format!("turn={}, message={at}", self.turn_number()),
            ));
        }
        record.shown = sha256(text);
        Ok(())
    }

    // ------------------------------------------------------------ one call

    /// Validates, gates and dispatches one call. Returns its record and the
    /// text the model is shown.
    fn one_call(
        &mut self,
        index: u32,
        native: &NativeCall,
    ) -> Result<(CallRecord, String), OmError> {
        let plan: &'a LoopPlan = self.plan;
        let call: &CallRef = &native.call;
        let id = sha256(&call.id);
        let name = sha256(&call.name);
        let raw = sha256(&call.raw_arguments);
        let refused = |reason: CallRefusal, args: Digest32, text: String| {
            let shown = sha256(text.as_bytes());
            (
                CallRecord {
                    id,
                    name,
                    args,
                    disposition: Disposition::Refused(reason),
                    shown,
                },
                text,
            )
        };

        let Some((tool_index, decl)) = plan.tool(&call.name) else {
            // Packet HAR-NOTICE: a prefix-stable plan shows the name bounded.
            let text = if self.prefix_stable() {
                shown::unknown_tool_name_text(&call.name)
            } else {
                shown::unknown_tool_text(&call.name)
            };
            return Ok(refused(CallRefusal::UnknownTool, raw, text));
        };
        // Packet HAR-LATE: a tool the plan offers only from a later user
        // turn was in no request yet; it is refused by name, not as unknown.
        let from_turn = plan.offered_from(&call.name);
        if from_turn > self.user_turn.max(1) {
            return Ok(refused(
                CallRefusal::NotYetOffered { from_turn },
                raw,
                shown::not_yet_offered_text(&call.name, from_turn, self.user_turn),
            ));
        }
        if let Some((reset, _)) = self.readback {
            if !matches!(decl.target, ToolTarget::Restate) {
                let restate = plan
                    .parts()
                    .tools
                    .iter()
                    .find(|t| matches!(t.target, ToolTarget::Restate))
                    .map(|t| t.offer.name.as_slice())
                    .unwrap_or_default();
                return Ok(refused(
                    CallRefusal::ReadbackDue { reset },
                    raw,
                    shown::readback_due_text(reset, restate),
                ));
            }
        }
        // PLAN-1: under plan_first, one pure gate decides what is open.
        if plan.parts().policy.plan_first.is_some() {
            if let Some(c) = self.coord.as_ref() {
                let facts = c.plan_facts();
                let work_class = match (&decl.target, &native.args) {
                    (
                        ToolTarget::Work {
                            form: WorkForm::Sent,
                            ..
                        },
                        CallArgs::Parsed { values, .. },
                    ) => WorkPlan::from_args(values)
                        .ok()
                        .and_then(|wp| wp.check().ok()),
                    _ => None,
                };
                if !plan_gate(facts, &decl.target, work_class) {
                    return Ok(refused(
                        CallRefusal::NotGranted,
                        raw,
                        shown::not_granted_text(facts.approved_waiting, facts.last_passed)
                            .to_string(),
                    ));
                }
            }
        } else if let Some(due) = self.coord.as_ref().and_then(|c| c.due.as_ref()) {
            // Packet COORD-1: while a redesign is due or its proposal awaits
            // its answer, what builds, runs or ends is refused; reading and
            // thinking stay open.
            let closed = matches!(
                decl.target,
                ToolTarget::Finish
                    | ToolTarget::Yield
                    | ToolTarget::Process(_)
                    | ToolTarget::Tool(_)
                    | ToolTarget::Work { .. }
                    | ToolTarget::MemoryCommit
            );
            if closed {
                return Ok(refused(
                    CallRefusal::RedesignDue {
                        redesign: due.number,
                    },
                    raw,
                    shown::redesign_due_text(due.number, due.sent.is_some(), self.propose_name()),
                ));
            }
        }
        let (values, forward) = match &native.args {
            CallArgs::Malformed(fault) => {
                return Ok(refused(
                    CallRefusal::ArgsMalformed(*fault),
                    raw,
                    shown::malformed_text(*fault),
                ))
            }
            CallArgs::Parsed { values, forward } => (values, forward),
        };
        let parts = plan.parts();
        // Under typed calls [`shown::misfits`] has passed the call.
        if !parts.policy.typed_calls {
            if let Err((field, why)) = shown::check_schema(&decl.offer, values) {
                return Ok(refused(
                    CallRefusal::Schema {
                        field: sha256(&field),
                        why,
                    },
                    raw,
                    shown::schema_text(&call.name, &field, why),
                ));
            }
        }
        if let Some(phases) = &parts.policy.phases {
            let build = phases.build_tools.contains(&call.name);
            let hypothesis = matches!(decl.target, ToolTarget::Hypothesis);
            // Packet HAR-TURN: per user turn. Only the records made since
            // the current user turn arrived count (none before turn 2).
            let no_research = self.research.len() <= self.phase_mark.0;
            let no_hypothesis = self.hypotheses.len() <= self.phase_mark.1;
            let missing = if build && (no_research || no_hypothesis) {
                Some((no_research, no_hypothesis))
            } else if hypothesis && no_research {
                Some((true, false))
            } else {
                None
            };
            if let Some((research, hypothesis)) = missing {
                let tool_named = |want: fn(&ToolTarget) -> bool| {
                    parts
                        .tools
                        .iter()
                        .find(|t| want(&t.target))
                        .map(|t| t.offer.name.clone())
                        .unwrap_or_default()
                };
                let text = shown::phase_text(
                    &call.name,
                    research,
                    hypothesis,
                    &tool_named(|t| matches!(t, ToolTarget::Research)),
                    &tool_named(|t| matches!(t, ToolTarget::Hypothesis)),
                );
                return Ok(refused(
                    CallRefusal::PhaseMissing {
                        research,
                        hypothesis,
                    },
                    raw,
                    text,
                ));
            }
        }
        let record = |args: Digest32, disposition: Disposition, text: &str| CallRecord {
            id,
            name,
            args,
            disposition,
            shown: sha256(text.as_bytes()),
        };

        match &decl.target {
            ToolTarget::Yield => {
                let (disposition, text) = self.yield_turn(index, values)?;
                Ok((record(raw, disposition, &text), text))
            }
            ToolTarget::Finish => {
                // `summary` is optional: absent is the empty claim. Present,
                // the schema check above has passed it as a string.
                let summary = match values.iter().find(|(n, _)| n.as_slice() == b"summary") {
                    None => Vec::new(),
                    Some((_, ArgValue::Str(s))) => s.clone(),
                    Some((_, other)) => {
                        return Err(refuse(
                            "a finish summary passed the schema check and is not a string",
                            format!("turn={}, call={index}, value={other:?}", self.turn_number()),
                        ))
                    }
                };
                let terms = match &parts.policy.attempts {
                    None => None,
                    Some(_) => match self.attempt_terms(values, &summary)? {
                        Ok(terms) => Some(terms),
                        Err((reason, text)) => {
                            if matches!(reason, CallRefusal::SameApproach { .. }) {
                                self.same_approach_refused();
                            }
                            return Ok(refused(reason, raw, text));
                        }
                    },
                };
                let summary_digest = self.store.put(&summary)?;
                let verifier_name = self.plan.parts().verifier.as_ref().map(|v| v.name.clone());
                let Some(verifier_name) = verifier_name else {
                    // No verifier: today's claim, today's disposition bytes.
                    self.summary = Some((SummaryLabel::FinishClaim, summary));
                    let text = "ok";
                    return Ok((
                        record(
                            raw,
                            Disposition::Finished {
                                summary: summary_digest,
                                pass: None,
                            },
                            text,
                        ),
                        text.to_string(),
                    ));
                };
                let answer = {
                    let port = self.verifier.as_mut().ok_or_else(|| {
                        refuse(
                            "the plan names a finish verifier and no verifier port was given",
                            format!("verifier={}", String::from_utf8_lossy(&verifier_name)),
                        )
                    })?;
                    port.verify(&verifier_name, &summary).map_err(|e| {
                        refuse(
                            "the finish verifier failed before it could pass or report findings",
                            format!(
                                "verifier={}, cause={e}",
                                String::from_utf8_lossy(&verifier_name)
                            ),
                        )
                    })?
                };
                self.after_tool(index)?;
                match answer {
                    VerifyAnswer::Pass(bytes) => {
                        let pass = self.store.put(&bytes)?;
                        if let Some(terms) = terms {
                            self.record_attempt(index, terms, GateResult::Passed(pass))?;
                        }
                        self.summary = Some((SummaryLabel::FinishClaim, summary));
                        let text = "ok";
                        Ok((
                            record(
                                raw,
                                Disposition::Finished {
                                    summary: summary_digest,
                                    pass: Some(pass),
                                },
                                text,
                            ),
                            text.to_string(),
                        ))
                    }
                    VerifyAnswer::Fail(bytes) => {
                        let text = std::str::from_utf8(&bytes).map_err(|_| {
                            refuse(
                                "the verifier's findings are not UTF-8",
                                format!(
                                    "verifier={}, len={}",
                                    String::from_utf8_lossy(&verifier_name),
                                    bytes.len()
                                ),
                            )
                        })?;
                        let findings = self.store.put(&bytes)?;
                        if let Some(terms) = terms {
                            self.record_attempt(index, terms, GateResult::Failed(findings))?;
                        }
                        let shown = shown::clip(
                            text,
                            self.plan.parts().result_clip_bytes as usize,
                            &findings.to_string(),
                        );
                        Ok((
                            record(raw, Disposition::FinishRefused { findings }, &shown),
                            shown,
                        ))
                    }
                }
            }
            ToolTarget::Recall => {
                let int = |name: &[u8]| {
                    values.iter().find_map(|(n, v)| match v {
                        ArgValue::Int(i) if n.as_slice() == name => Some(*i),
                        _ => None,
                    })
                };
                let (Some(archive), Some(message)) = (int(b"archive"), int(b"message")) else {
                    return Err(refuse(
                        "a recall passed the schema check and its arguments are not two integers",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let found = usize::try_from(archive)
                    .ok()
                    .and_then(|a| a.checked_sub(1))
                    .and_then(|a| self.archives.get(a))
                    .copied()
                    .filter(|(_, count)| (0..i64::from(*count)).contains(&message));
                let Some((span, count)) = found else {
                    return Ok(refused(
                        CallRefusal::NoSuchArchive,
                        raw,
                        shown::no_archive_text(archive, message, self.archives.len()),
                    ));
                };
                let bytes = self.store.get(&span)?.ok_or_else(|| {
                    refuse(
                        "the store does not hold a span this run archived",
                        format!(
                            "turn={}, archive={archive}, span={span}",
                            self.turn_number()
                        ),
                    )
                })?;
                let messages = decode_span(&bytes)?;
                if messages.len() != count as usize {
                    return Err(refuse(
                        "an archived span holds another number of messages than its archive step recorded",
                        format!(
                            "archive={archive}, recorded={count}, stored={}",
                            messages.len()
                        ),
                    ));
                }
                let full = shown::recall_text(&messages[message as usize]);
                let text = shown::clip(&full, parts.result_clip_bytes as usize, &span.to_string());
                Ok((
                    record(
                        raw,
                        Disposition::Recalled {
                            span,
                            message: message as u32,
                        },
                        &text,
                    ),
                    text,
                ))
            }
            ToolTarget::Restate => {
                let Some((reset, tries)) = self.readback else {
                    return Ok(refused(
                        CallRefusal::ReadbackNotDue,
                        raw,
                        shown::readback_not_due_text().to_string(),
                    ));
                };
                let mut fields: [&[u8]; 4] = [&[], &[], &[], &[]];
                for (slot, name) in
                    fields
                        .iter_mut()
                        .zip([b"goal".as_slice(), b"gates", b"attempts", b"next_step"])
                {
                    *slot = text_arg(values, name).ok_or_else(|| {
                        refuse(
                            "a restate call passed the schema check and lacks a string field",
                            format!(
                                "turn={}, call={index}, field={}",
                                self.turn_number(),
                                String::from_utf8_lossy(name)
                            ),
                        )
                    })?;
                }
                let next_step = fields[3];
                let Some((_, facts)) = self.resets.get(reset as usize - 1) else {
                    return Err(refuse(
                        "a readback is due for a reset whose facts the run does not hold",
                        format!("reset={reset}"),
                    ));
                };
                let verdict =
                    sitrep::judge_restated(facts, Shown::to_the_model(&parts.policy), fields);
                match verdict {
                    Ok(()) => {
                        let kept = self.store.put(next_step)?;
                        self.readback = None;
                        self.restated_turn = Some(self.turn_number());
                        let text = shown::restated_text(reset, &kept);
                        Ok((
                            record(
                                raw,
                                Disposition::Restated {
                                    reset,
                                    next_step: kept,
                                },
                                &text,
                            ),
                            text,
                        ))
                    }
                    Err(why) => {
                        let tries = tries + 1;
                        self.readback = Some((reset, tries));
                        let limit = parts.policy.reset.map_or(0, |r| r.readback_limit);
                        if tries >= limit {
                            self.readback_failed = true;
                        }
                        Ok(refused(
                            CallRefusal::ReadbackWrong { reset, tries },
                            raw,
                            shown::readback_wrong_text(reset, tries, limit, &why),
                        ))
                    }
                }
            }
            ToolTarget::ReportRecall => {
                let Some(cut) = text_arg(values, b"cut") else {
                    return Err(refuse(
                        "a report recall passed the schema check and lacks its string",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let found = sitrep::parse_cut(cut).and_then(|c| {
                    let i = self
                        .resets
                        .iter()
                        .position(|(d, _)| *d == c.facts)
                        .ok_or_else(|| format!("no reset of this run stored sitrep={}", c.facts))?;
                    let facts = &self.resets[i].1;
                    let section = self.reset_graphs.get(i).and_then(Option::as_ref);
                    let shown = Shown::to_the_model(&self.plan.parts().policy);
                    sitrep::recall_section_with(facts, section, &c.section, c.first, c.last, shown)
                        .map(|text| (c.facts, text))
                        .map_err(|e| e.to_string())
                });
                match found {
                    Err(why) => Ok(refused(
                        CallRefusal::NoSuchCut,
                        raw,
                        shown::no_such_cut_text(&why),
                    )),
                    Ok((facts, text)) => {
                        // Uncut: the section's lines as the facts give them,
                        // not clipped to the result limit.
                        let kept = self.store.put(text.as_bytes())?;
                        Ok((
                            record(
                                raw,
                                Disposition::ReportRecalled { facts, text: kept },
                                &text,
                            ),
                            text,
                        ))
                    }
                }
            }
            ToolTarget::FileRead => {
                // Packet CTX-2: the loop's path rule, then (packet CTX-3)
                // the exclusions, then the workspace; every byte the
                // workspace returns is stored, so replay answers without it.
                let Some(path) = text_arg(values, b"path") else {
                    return Err(refuse(
                        "a file read passed the schema check and lacks its path",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let line = |name: &[u8]| {
                    values.iter().find_map(|(n, v)| match v {
                        ArgValue::Int(i) if n.as_slice() == name => {
                            Some(u32::try_from(*i).unwrap_or(u32::MAX))
                        }
                        ArgValue::Int(_)
                        | ArgValue::Str(_)
                        | ArgValue::Bool(_)
                        | ArgValue::Null
                        | ArgValue::Other(_)
                        | ArgValue::Num(_)
                        | ArgValue::List(_)
                        | ArgValue::Map(_) => None,
                    })
                };
                if let Err(fault) = workspace::scope_check(path, &parts.policy) {
                    return Ok(refused(
                        CallRefusal::PathRefused(fault),
                        raw,
                        shown::path_refused_text(path, &fault),
                    ));
                }
                let (Some(ws), Some(port)) = (&parts.policy.workspace, self.workspace.as_mut())
                else {
                    return Err(refuse(
                        "a file read under a plan or a run with no workspace",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let answer = port.read(path, workspace::READ_LIMIT);
                let bytes = match answer {
                    Ok(b) if b.len() as u64 > workspace::READ_LIMIT => {
                        Err(WorkspaceFault::TooLarge)
                    }
                    other => other,
                };
                let bytes = match bytes {
                    Ok(b) => b,
                    Err(fault) => {
                        if let WorkspaceFault::Unreadable(words) = &fault {
                            self.fault(FaultSite::Workspace { call: index }, words.clone());
                        }
                        let f = fault.path_fault();
                        return Ok(refused(
                            CallRefusal::PathRefused(f),
                            raw,
                            shown::path_refused_text(path, &f),
                        ));
                    }
                };
                let content = self.store.put(&bytes)?;
                let (first, last, lines_text) =
                    match workspace::lines_shown(&bytes, content, line(b"first"), line(b"last")) {
                        Ok(shown) => shown,
                        Err(f) => {
                            return Ok(refused(
                                CallRefusal::PathRefused(f),
                                raw,
                                shown::path_refused_text(path, &f),
                            ))
                        }
                    };
                let path_digest = self.store.put(path)?;
                let key = workspace::file_key(path, &ws.commit, &bytes);
                let full = shown::file_text(
                    &String::from_utf8_lossy(path),
                    first,
                    last,
                    workspace::line_count(&String::from_utf8_lossy(&bytes)),
                    &key,
                    &content,
                    &lines_text,
                );
                let text = shown::clip(
                    &full,
                    parts.result_clip_bytes as usize,
                    &content.to_string(),
                );
                Ok((
                    record(
                        raw,
                        Disposition::FileRead {
                            path: path_digest,
                            key,
                            content,
                            first,
                            last,
                        },
                        &text,
                    ),
                    text,
                ))
            }
            ToolTarget::SymbolRead | ToolTarget::SeamWalk => {
                // Packet CODE-4. In this order: the loop's path rule and
                // the workspace's exclusions (as a file read), the run's
                // slice at symbol level, the code graph, and for a read the
                // workspace, whose bytes must be the ones the graph was
                // built from. Every byte shown is stored, so replay answers
                // with neither the graph nor the workspace.
                let (Some(path), Some(name)) =
                    (text_arg(values, b"path"), text_arg(values, b"name"))
                else {
                    return Err(refuse(
                        "a symbol call passed the schema check and lacks its strings",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let (Some(policy), Some(port)) = (&parts.policy.code, self.code) else {
                    return Err(refuse(
                        "a symbol call under a plan or a run with no code graph",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let graph = policy.graph;
                if let Err(fault) = workspace::scope_check_symbol(path, &parts.policy) {
                    return Ok(refused(
                        CallRefusal::PathRefused(fault),
                        raw,
                        shown::path_refused_text(path, &fault),
                    ));
                }
                let code_refused = |fault: CodeFault| {
                    refused(
                        CallRefusal::CodeRefused { fault, graph },
                        raw,
                        shown::code_refused_text(path, name, &fault),
                    )
                };
                if let Some(slice) = &parts.policy.slice {
                    if slice.symbol_role(path, name).is_none() {
                        return Ok(code_refused(CodeFault::OutOfSlice));
                    }
                }
                let hole = |refusal: &CodeRefusal| match refusal {
                    CodeRefusal::NoSuchFile { .. } => Ok(CodeFault::NoSuchFile),
                    CodeRefusal::FileLevelOnly { .. } => Ok(CodeFault::FileLevelOnly),
                    CodeRefusal::NoSuchSymbol { .. } => Ok(CodeFault::NoSuchSymbol),
                    CodeRefusal::BadSpan { .. } => Err(refuse(
                        "the code graph answered a symbol call with a span refusal",
                        refusal,
                    )),
                };
                if matches!(decl.target, ToolTarget::SeamWalk) {
                    let changed = [(path.to_vec(), name.to_vec())];
                    let (page, seams) = match port.seam_page(&changed, policy.max_seams) {
                        Ok(page) => page,
                        Err(refusal) => return Ok(code_refused(hole(&refusal)?)),
                    };
                    if page.len() as u64 > u64::from(policy.max_seams)
                        || page.len() as u64 > u64::from(seams)
                    {
                        return Err(refuse(
                            "the code graph listed more seams than it was asked for or than it counted",
                            format!(
                                "listed={}, max={}, seams={seams}",
                                page.len(),
                                policy.max_seams
                            ),
                        ));
                    }
                    // A seam in an excluded path is counted and not listed:
                    // the walk shows no path a file read would refuse.
                    let excluded = |p: &[u8]| {
                        parts
                            .policy
                            .workspace
                            .as_ref()
                            .is_some_and(|w| w.exclusions.iter().any(|e| e.matches(p)))
                    };
                    let listed: Vec<code::CodeSeam> =
                        page.into_iter().filter(|s| !excluded(&s.path)).collect();
                    let list = self.store.put(&code::encode_seams(&listed))?;
                    let full = shown::seams_text(path, name, &graph, seams, &listed);
                    let answer = self.store.put(full.as_bytes())?;
                    let text =
                        shown::clip(&full, parts.result_clip_bytes as usize, &answer.to_string());
                    let path_digest = self.store.put(path)?;
                    let name_digest = self.store.put(name)?;
                    return Ok((
                        record(
                            raw,
                            Disposition::SeamWalked {
                                path: path_digest,
                                name: name_digest,
                                graph,
                                list,
                                answer,
                                seams,
                                listed: listed.len() as u32,
                            },
                            &text,
                        ),
                        text,
                    ));
                }
                let found = match port.first_symbol(path, name) {
                    Ok(found) => found,
                    Err(refusal) => return Ok(code_refused(hole(&refusal)?)),
                };
                let fact = match found {
                    (Some(one), 1) => one,
                    (None, _) | (Some(_), 0) => {
                        return Err(refuse(
                            "the code graph answered a symbol with no definition",
                            format!("turn={}, call={index}", self.turn_number()),
                        ))
                    }
                    (Some(_), definitions) if definitions > MAX_SYMBOL_DEFINITIONS => {
                        return Err(refuse(
                            "the code graph counted more definitions of a symbol than a readable file can hold",
                            format!(
                                "turn={}, call={index}, definitions={definitions}, max={MAX_SYMBOL_DEFINITIONS}",
                                self.turn_number()
                            ),
                        ))
                    }
                    (Some(_), definitions) => {
                        return Ok(code_refused(CodeFault::Ambiguous { definitions }))
                    }
                };
                if fact.start >= fact.end {
                    return Err(refuse(
                        "the code graph answered a symbol with an empty span",
                        format!("start={}, end={}", fact.start, fact.end),
                    ));
                }
                let size = fact.end - fact.start;
                if size > MAX_SYMBOL_READ_BYTES {
                    return Ok(code_refused(CodeFault::TooLarge { bytes: size }));
                }
                let (Some(ws), Some(wport)) = (&parts.policy.workspace, self.workspace.as_mut())
                else {
                    return Err(refuse(
                        "a symbol read under a plan or a run with no workspace",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let bytes = match wport.read(path, workspace::READ_LIMIT) {
                    Ok(b) if b.len() as u64 > workspace::READ_LIMIT => {
                        Err(WorkspaceFault::TooLarge)
                    }
                    other => other,
                };
                let bytes = match bytes {
                    Ok(b) => b,
                    Err(fault) => {
                        if let WorkspaceFault::Unreadable(words) = &fault {
                            self.fault(FaultSite::Workspace { call: index }, words.clone());
                        }
                        return Ok(code_refused(CodeFault::File(fault.path_fault())));
                    }
                };
                let file = self.store.put(&bytes)?;
                if std::str::from_utf8(&bytes).is_err() {
                    return Ok(code_refused(CodeFault::File(PathFault::NotText {
                        content: file,
                    })));
                }
                let key = workspace::file_key(path, &ws.commit, &bytes);
                if key != fact.file_key {
                    return Ok(code_refused(CodeFault::Stale { key, content: file }));
                }
                let Some(cut) = bytes
                    .get(fact.start as usize..fact.end as usize)
                    .and_then(|b| std::str::from_utf8(b).ok())
                else {
                    return Err(refuse(
                        "the code graph's span is not a text span of the file it was built from",
                        format!(
                            "start={}, end={}, file bytes={}",
                            fact.start,
                            fact.end,
                            bytes.len()
                        ),
                    ));
                };
                let content = self.store.put(cut.as_bytes())?;
                let path_digest = self.store.put(path)?;
                let name_digest = self.store.put(name)?;
                let full = shown::symbol_text(path, name, &fact, &graph, &content, cut);
                let text = shown::clip(
                    &full,
                    parts.result_clip_bytes as usize,
                    &content.to_string(),
                );
                Ok((
                    record(
                        raw,
                        Disposition::SymbolRead {
                            path: path_digest,
                            name: name_digest,
                            key,
                            file,
                            content,
                            graph,
                            start: fact.start,
                            end: fact.end,
                            surface: fact.surface,
                            body: fact.body,
                        },
                        &text,
                    ),
                    text,
                ))
            }
            ToolTarget::GraphWalk => {
                // Packet CTX-2: the exact proven neighbours, from the graph
                // of the chain as it stands at this call.
                let (Some(node_text), Some(link_text)) =
                    (text_arg(values, b"node"), text_arg(values, b"link"))
                else {
                    return Err(refuse(
                        "a graph walk passed the schema check and lacks its strings",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let entries = self.log.len() as u64;
                let built = graph::build(&self.log, plan, &*self.store)?;
                let fault = match (Node::parse(node_text), LinkKind::parse(link_text)) {
                    (None, _) => Err(GraphFault::Malformed),
                    (Some(n), _) if built.node(&n).is_none() => Err(GraphFault::NoSuchNode),
                    (Some(_), None) => Err(GraphFault::NoSuchLink),
                    (Some(n), Some(k)) => Ok((n, k)),
                };
                let (node, kind) = match fault {
                    Ok(found) => found,
                    Err(fault) => {
                        return Ok(refused(
                            CallRefusal::GraphRefused { fault, entries },
                            raw,
                            shown::graph_refused_text(fault, node_text, link_text),
                        ))
                    }
                };
                let full = graph::walk_answer(&built, &node, kind);
                let answer = self.store.put(full.as_bytes())?;
                let text =
                    shown::clip(&full, parts.result_clip_bytes as usize, &answer.to_string());
                Ok((
                    record(
                        raw,
                        Disposition::GraphWalked {
                            entries,
                            graph: built.digest(),
                            answer,
                        },
                        &text,
                    ),
                    text,
                ))
            }
            ToolTarget::Research | ToolTarget::Hypothesis => {
                let kind = if matches!(decl.target, ToolTarget::Research) {
                    NoteKind::Research
                } else {
                    NoteKind::Hypothesis
                };
                let names = note_fields(kind);
                let mut fields: [&[u8]; 3] = [&[], &[], &[]];
                for (slot, name) in fields.iter_mut().zip(names) {
                    let Some(text) = text_arg(values, name) else {
                        return Err(refuse(
                            "a note passed the schema check and lacks a string field",
                            format!(
                                "turn={}, call={index}, field={}",
                                self.turn_number(),
                                String::from_utf8_lossy(name)
                            ),
                        ));
                    };
                    if text.is_empty() {
                        return Ok(refused(
                            CallRefusal::Schema {
                                field: sha256(name),
                                why: SchemaWhy::Empty,
                            },
                            raw,
                            shown::schema_text(&call.name, name, SchemaWhy::Empty),
                        ));
                    }
                    *slot = text;
                }
                let bytes = encode_note(kind, fields)?;
                let digest = self.store.put(&bytes)?;
                let held = match kind {
                    NoteKind::Research => &mut self.research,
                    NoteKind::Hypothesis => &mut self.hypotheses,
                };
                held.push(digest);
                let text = shown::noted_text(kind, &digest, held.len());
                Ok((
                    record(
                        raw,
                        Disposition::Noted {
                            kind,
                            record: digest,
                        },
                        &text,
                    ),
                    text,
                ))
            }
            ToolTarget::MemoryCommit | ToolTarget::MemoryRecall => {
                let (op, field): (MemoryOp, &[u8]) =
                    if matches!(decl.target, ToolTarget::MemoryCommit) {
                        (MemoryOp::Commit, b"summary")
                    } else {
                        (MemoryOp::Recall, b"query")
                    };
                let Some(text) = text_arg(values, field) else {
                    return Err(refuse(
                        "a memory call passed the schema check and lacks its string",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                if text.is_empty() {
                    return Ok(refused(
                        CallRefusal::Schema {
                            field: sha256(field),
                            why: SchemaWhy::Empty,
                        },
                        raw,
                        shown::schema_text(&call.name, field, SchemaWhy::Empty),
                    ));
                }
                let Some(limit) = parts.policy.memory.as_ref().map(|m| m.recall_limit) else {
                    return Err(refuse(
                        "a memory tool is declared by a plan that names no memory (the plan check rules this out)",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let receipt = self.log.head();
                let sources = self.research.clone();
                let Some((port, memory)) = self.memory.as_mut() else {
                    return Err(refuse(
                        "the plan names a memory and no memory port was given",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let memory = *memory;
                let answered = match op {
                    MemoryOp::Commit => port.commit(text, receipt, &sources),
                    MemoryOp::Recall => port.recall(text, limit),
                };
                self.after_tool(index)?;
                let checked = answered.and_then(|answer| {
                    let fits = match (&answer, op) {
                        (MemoryAnswer::Committed { .. }, MemoryOp::Commit) => true,
                        (MemoryAnswer::Recalled { hits, .. }, MemoryOp::Recall) => {
                            hits.len() <= limit as usize
                        }
                        _ => false,
                    };
                    if !fits {
                        return Err(refuse(
                            "the memory port's answer does not fit the call (another kind, or more hits than asked)",
                            format!("op={op:?}"),
                        ));
                    }
                    let bytes = answer.encode()?;
                    Ok((answer, bytes))
                });
                if let (Ok((MemoryAnswer::Recalled { hits, .. }, _)), false) =
                    (&checked, self.plan.parts().policy.acting.is_some())
                {
                    // Packet GOV, decision point "recall count": keep the
                    // first k hits, for each k up to all of them (at most
                    // 16 options: the last is all), at the harness's bytes
                    // per token.
                    let n = hits.len();
                    let Ok(all) = u16::try_from(n) else {
                        return Err(refuse(
                            "a recall answered more hits than a governed point can name",
                            format!("turn={}, hits={n}", self.turn_number()),
                        ));
                    };
                    let mut options = Vec::new();
                    let mut bytes = 0u64;
                    for (k, hit) in std::iter::once(None)
                        .chain(hits.iter().map(Some))
                        .enumerate()
                    {
                        bytes += hit.map_or(0, |h| h.text.len() as u64);
                        if k < 15 || k == n {
                            options.push(LoopOption {
                                value: u16::try_from(k).unwrap_or(all),
                                tokens: bytes.div_ceil(REPORT_BYTES_PER_TOKEN),
                            });
                        }
                    }
                    self.govern(LoopPoint::Recall, all, &options)?;
                }
                match checked {
                    Ok((answer, bytes)) => {
                        let digest = self.store.put(&bytes)?;
                        if let MemoryAnswer::Committed {
                            already_present: false,
                            ..
                        } = answer
                        {
                            self.new_entries += 1;
                        }
                        // Packet PIN-1 (C65): a pinned commit joins the core
                        // view at the next archive step; a pin of an entry
                        // already pinned moves it to the newest place.
                        if let MemoryAnswer::Committed { entry, .. } = &answer {
                            if bool_arg(values, b"pin") == Some(true) {
                                self.core.retain(|(e, _)| e != entry);
                                self.core.push((*entry, text.to_vec()));
                            }
                        }
                        if let (MemoryOp::Commit, Some(c)) = (op, self.coord.as_mut()) {
                            c.commits.push(digest);
                        }
                        let full = shown::memory_text(&answer);
                        let text = shown::clip(
                            &full,
                            parts.result_clip_bytes as usize,
                            &digest.to_string(),
                        );
                        Ok((
                            record(
                                raw,
                                Disposition::Memory {
                                    op,
                                    memory,
                                    answer: digest,
                                },
                                &text,
                            ),
                            text,
                        ))
                    }
                    Err(e) => {
                        self.fault(FaultSite::ToolCall { call: index }, e.to_string());
                        let text = shown::memory_failed_text(op);
                        Ok((
                            record(raw, Disposition::MemoryFailed { op, memory }, text),
                            text.to_string(),
                        ))
                    }
                }
            }
            ToolTarget::LibraryQuery => {
                // Packet LIB-PORT. The port is asked once; whatever it
                // answers, this call is never asked again. The query's
                // bytes and the typed answer are stored, so replay answers
                // without a library.
                let Some(query) = text_arg(values, b"query") else {
                    return Err(refuse(
                        "a library query passed the schema check and lacks its string",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                // A query a library cannot take as text is refused here by
                // its schema, before the port: not UTF-8, or white space
                // alone.
                let why = match std::str::from_utf8(query) {
                    Err(_) => Some(SchemaWhy::NotText),
                    Ok(text) if text.trim().is_empty() => Some(SchemaWhy::Empty),
                    Ok(_) => None,
                };
                if let Some(why) = why {
                    return Ok(refused(
                        CallRefusal::Schema {
                            field: sha256(b"query"),
                            why,
                        },
                        raw,
                        shown::schema_text(&call.name, b"query", why),
                    ));
                }
                let Some(policy) = &parts.policy.library else {
                    return Err(refuse(
                        "a library tool is declared by a plan that names no library (the plan check rules this out)",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let query_digest = self.store.put(query)?;
                let Some((port, library)) = self.library.as_mut() else {
                    return Err(refuse(
                        "the plan names a library and no library port was given",
                        format!("turn={}, call={index}", self.turn_number()),
                    ));
                };
                let library = *library;
                let answered = port.query(query, policy.max_hits);
                self.after_tool(index)?;
                let checked = answered.and_then(|answer| {
                    if answer.library != library {
                        return Err(LibraryError::new(
                            LibraryFault::BadReply,
                            format!(
                                "the answer names another library (asked={library}, answered={})",
                                answer.library
                            ),
                        ));
                    }
                    if answer.hits.len() > policy.max_hits as usize {
                        return Err(LibraryError::new(
                            LibraryFault::BadReply,
                            format!(
                                "the answer holds more hits than were asked for (hits={}, asked={})",
                                answer.hits.len(),
                                policy.max_hits
                            ),
                        ));
                    }
                    let bytes = answer
                        .encode()
                        .map_err(|e| LibraryError::new(LibraryFault::BadReply, e.to_string()))?;
                    Ok((answer, bytes))
                });
                match checked {
                    Ok((answer, bytes)) => {
                        let digest = self.store.put(&bytes)?;
                        let (text, listed) =
                            shown::library_text(&answer, &digest, policy.max_shown_bytes as usize);
                        Ok((
                            record(
                                raw,
                                Disposition::LibraryQueried {
                                    library,
                                    query: query_digest,
                                    raw: answer.raw,
                                    answer: digest,
                                    hits: answer.hits.len() as u32,
                                    shown: listed,
                                },
                                &text,
                            ),
                            text,
                        ))
                    }
                    Err(e) => {
                        self.fault(FaultSite::ToolCall { call: index }, e.to_string());
                        let text = shown::library_failed_text(e.fault);
                        Ok((
                            record(
                                raw,
                                Disposition::LibraryFailed {
                                    library,
                                    query: query_digest,
                                    fault: e.fault,
                                },
                                &text,
                            ),
                            text,
                        ))
                    }
                }
            }
            ToolTarget::Propose => {
                let (disposition, text) = match self.propose(values)? {
                    Ok(done) => done,
                    Err((reason, text)) => return Ok(refused(reason, raw, text)),
                };
                Ok((record(raw, disposition, &text), text))
            }
            ToolTarget::Process(process) => {
                // Arguments after the fixed ones: one per declared parameter,
                // in the order of the declaration. The plan check makes every
                // parameter of a process tool required and the schema check
                // above has passed these values, so a parameter with no
                // value, or a value of another type, is a broken rule of this
                // crate and stops the run; it is never an empty argument.
                let mut supplied: Vec<Vec<u8>> = Vec::with_capacity(decl.offer.params.len());
                for (at, param) in decl.offer.params.iter().enumerate() {
                    let value = values
                        .iter()
                        .find(|(n, _)| *n == param.name)
                        .map(|(_, value)| value);
                    supplied.push(match (&param.ty, value) {
                        (ParamType::Str { .. }, Some(ArgValue::Str(s))) => s.clone(),
                        (ParamType::Int { .. }, Some(ArgValue::Int(n))) => {
                            n.to_string().into_bytes()
                        }
                        (ParamType::Bool, Some(ArgValue::Bool(b))) => b.to_string().into_bytes(),
                        (ty, other) => {
                            return Err(refuse(
                                "a process tool's parameter passed the checks and has no argument of its type",
                                format!(
                                    "turn={}, call={index}, param={at}, type={ty:?}, value={other:?}",
                                    self.turn_number()
                                ),
                            ))
                        }
                    });
                }
                let mut argv = process.fixed_args.clone();
                argv.extend(supplied.iter().cloned());
                let argv_digest = argv_digest(&argv);

                if self.tool_calls >= parts.budget.max_tool_calls {
                    return Ok(refused(
                        CallRefusal::CallBudget,
                        argv_digest,
                        shown::budget_text("the run's tool-call budget is spent"),
                    ));
                }
                if self.process_calls[tool_index] >= process.max_calls {
                    return Ok(refused(
                        CallRefusal::ToolBudget,
                        argv_digest,
                        shown::budget_text("this tool's own call limit is spent"),
                    ));
                }
                if let Confinement::DenyArguments(needles) = &process.confinement {
                    for (at, argument) in supplied.iter().enumerate() {
                        if needles.iter().any(|n| contains(argument, n)) {
                            return Ok(refused(
                                CallRefusal::Denied {
                                    argument: at as u32,
                                },
                                argv_digest,
                                shown::budget_text(&format!(
                                    "an argument matches this tool's deny list (argument={at})"
                                )),
                            ));
                        }
                    }
                }
                let dispatch = Dispatch::Process;
                let executor = match self.tools.resolve_process() {
                    Ok(executor) => executor,
                    Err(kind) => {
                        let text = shown::gated_text(kind);
                        return Ok((
                            record(argv_digest, Disposition::Gated { kind, dispatch }, text),
                            text.to_string(),
                        ));
                    }
                };
                self.mint(EntryKind::Intent {
                    turn: self.turn_number(),
                    call: index,
                    executor,
                    dispatch,
                    args: argv_digest,
                })?;
                self.process_calls[tool_index] += 1;
                self.tool_calls += 1;
                let wall = process.wall_millis.min(self.remaining()).max(1);
                let command = Command {
                    program: process.program.clone(),
                    args: argv,
                };
                let budget = Budget { wall_millis: wall };
                let dispatched = self.tools.call_process(&command, &budget);
                self.after_tool(index)?;
                self.after_dispatch(
                    index,
                    id,
                    name,
                    argv_digest,
                    dispatch,
                    executor,
                    dispatched,
                    false,
                    (wall, process.wall_millis),
                    process.max_output_bytes,
                )
            }
            ToolTarget::Tool(tool_id)
            | ToolTarget::Work { tool: tool_id, .. }
            | ToolTarget::RunPlan { tool: tool_id } => {
                let is_run_plan = matches!(decl.target, ToolTarget::RunPlan { .. });
                // A work tool's executor gets the plan's own encoding, not
                // the model's text (packet KIT-3). `run_plan` runs the exact
                // approved plan bytes (PLAN-1).
                let bytes = match &decl.target {
                    ToolTarget::Work { form, .. } => form
                        .call_bytes(values)
                        .map_err(|e| refuse("a call passed its type and has no encoding", e))?,
                    ToolTarget::RunPlan { .. } => self
                        .coord
                        .as_mut()
                        .and_then(|c| c.approved_plan.take())
                        .ok_or_else(|| {
                            refuse(
                                "run_plan passed the gate with no approved plan waiting",
                                format!("turn={}", self.turn_number()),
                            )
                        })?,
                    _ => forward.clone(),
                };
                let args_len = bytes.len() as u64;
                let digest = args_digest(&bytes);
                let gated = |kind: RefusalKind| {
                    let dispatch = tool_dispatch(*tool_id, digest, args_len, None);
                    let text = shown::gated_text(kind);
                    (
                        record(digest, Disposition::Gated { kind, dispatch }, text),
                        text.to_string(),
                    )
                };
                if self.tool_calls >= parts.budget.max_tool_calls {
                    return Ok(refused(
                        CallRefusal::CallBudget,
                        digest,
                        shown::budget_text("the run's tool-call budget is spent"),
                    ));
                }
                let Some((grant_index, grant)) = parts.capabilities.find(tool_id) else {
                    return Ok(gated(RefusalKind::NoGrant));
                };
                if self.grant_calls[grant_index] >= grant.max_calls {
                    return Ok(gated(RefusalKind::GrantExhausted));
                }
                let executor = match self.tools.resolve_tool(grant) {
                    Ok(executor) => executor,
                    Err(kind) => return Ok(gated(kind)),
                };
                if executor != grant.executor {
                    return Err(refuse(
                        "the tool port resolved a grant to an executor the grant does not name",
                        format!("grant={}, resolved={executor}", grant.executor),
                    ));
                }
                let ordinal = self.grant_calls[grant_index] + 1;
                let dispatch = tool_dispatch(
                    *tool_id,
                    digest,
                    args_len,
                    Some(GrantUse {
                        capability: grant_index as u32,
                        ordinal,
                    }),
                );
                self.mint(EntryKind::Intent {
                    turn: self.turn_number(),
                    call: index,
                    executor,
                    dispatch,
                    args: digest,
                })?;
                self.grant_calls[grant_index] += 1;
                self.tool_calls += 1;
                let wall = grant.max_wall_millis.min(self.remaining()).max(1);
                let limits = CallLimits {
                    wall_millis: wall,
                    max_output_bytes: grant.max_output_bytes,
                };
                let tool_call = ToolCall {
                    tool: *tool_id,
                    args: bytes,
                };
                let mut dispatched = self.tools.call_tool(executor, &tool_call, &limits);
                // A plan's own failure is an answer. No answer means the
                // harness failed, which ends the run: it is not the model's
                // to work around (as a finish verifier's failure).
                if matches!(
                    decl.target,
                    ToolTarget::Work { .. } | ToolTarget::RunPlan { .. }
                ) {
                    dispatched = match dispatched {
                        Dispatched::Failed(e) => return Err(e),
                        done => done,
                    };
                }
                self.after_tool(index)?;
                let out = self.after_dispatch(
                    index,
                    id,
                    name,
                    digest,
                    dispatch,
                    executor,
                    dispatched,
                    true,
                    (wall, grant.max_wall_millis),
                    grant.max_output_bytes,
                )?;
                if is_run_plan {
                    let passed = matches!(
                        out.0.disposition,
                        Disposition::Ran {
                            ended: Ended::ToolReturned,
                            ..
                        }
                    );
                    if let Some(c) = self.coord.as_mut() {
                        c.last_plan_passed = passed;
                        let prior = if passed {
                            PlanPrior::Passed
                        } else {
                            PlanPrior::Failed
                        };
                        if c.redesigns < c.policy.max_redesigns {
                            c.trigger = Some(Trigger::PlanDue { prior });
                        } else if !passed {
                            c.exhausted = true;
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// A yield (packet HAR-TURN): the reply is stored, the source is asked
    /// for the next user turn, and what it answered is recorded. A delivered
    /// turn is stored, its `UserTurn` entry minted, and its text queued to
    /// follow the yield's result; no turn left, or a source fault, ends the
    /// session after this turn's receipt.
    fn yield_turn(
        &mut self,
        index: u32,
        values: &[(Vec<u8>, ArgValue)],
    ) -> Result<(Disposition, String), OmError> {
        let plan: &'a LoopPlan = self.plan;
        let Some(turns) = &plan.parts().policy.turns else {
            return Err(refuse(
                "a yield under a plan with no turn policy (the plan check rules this out)",
                format!("turn={}, call={index}", self.turn_number()),
            ));
        };
        // `reply` is optional; the schema check above passed it as a string.
        let reply = text_arg(values, b"reply").unwrap_or_default().to_vec();
        let reply_digest = self.store.put(&reply)?;
        let current = self.user_turn;
        let asked = current + 1;
        let answer = self.ask_turn_source(&turns.source, &reply, Some(index))?;
        let next = self.take_turn_answer(asked, answer, FaultSite::TurnSource { call: index })?;
        let text = match next {
            YieldNext::Delivered => shown::yield_delivered_text(current, asked),
            YieldNext::Ended => shown::yield_ended_text(current),
            YieldNext::SourceFailed => shown::yield_failed_text(current),
        };
        Ok((
            Disposition::Yielded {
                user_turn: current,
                reply: reply_digest,
                next,
            },
            text,
        ))
    }

    /// Asks the plan's turn source for user turn `self.user_turn + 1`,
    /// handing it `reply` (packets HAR-TURN and HAR-YIELD): from the plan's
    /// list, or from the port. `Ok(Err(words))` is a source that failed;
    /// `Ok(Ok(None))` no turn left. Under hooks a port's answer is followed
    /// by the `AfterTool` reading of `call`, when the yield was a call.
    #[allow(clippy::type_complexity)]
    fn ask_turn_source(
        &mut self,
        source: &TurnSource,
        reply: &[u8],
        call: Option<u32>,
    ) -> Result<Result<Option<(Vec<u8>, TurnFrom)>, String>, OmError> {
        let asked = self.user_turn + 1;
        Ok(match source {
            TurnSource::Listed(list) => Ok(list
                .get(asked as usize - 2)
                .map(|text| (text.clone(), TurnFrom::Plan))),
            TurnSource::Port { .. } => {
                let Some((port, id)) = self.turn_port.as_mut() else {
                    return Err(refuse(
                        "the plan takes its user turns from a turn port and no turn port was given",
                        format!("turn={}, user_turn={asked}", self.turn_number()),
                    ));
                };
                let id = *id;
                let answered = port.next_turn(asked, reply);
                if let Some(index) = call {
                    self.after_tool(index)?;
                }
                match answered {
                    Err(e) => Err(format!(
                        "user turn {asked}: the turn source refused: {e}"
                    )),
                    Ok(TurnAnswer::End) => Ok(None),
                    Ok(TurnAnswer::Turn { index: given, .. }) if given != asked => Err(format!(
                        "user turn {asked}: the turn source answered turn {given} (a turn given twice, or out of order)"
                    )),
                    Ok(TurnAnswer::Turn { text, .. })
                        if text.is_empty()
                            || text.len() > MAX_USER_TURN_BYTES
                            || std::str::from_utf8(&text).is_err() =>
                    {
                        Err(format!(
                            "user turn {asked}: the turn source answered a text that is empty, longer than {MAX_USER_TURN_BYTES} bytes or not UTF-8 (len={})",
                            text.len()
                        ))
                    }
                    Ok(TurnAnswer::Turn { text, .. }) => Ok(Some((text, TurnFrom::Port(id)))),
                }
            }
        })
    }

    /// Takes the source's answer for user turn `asked`: a delivered turn is
    /// stored, its `UserTurn` entry minted and its text queued to follow;
    /// no turn left, or a fault (kept at `site`), ends the session after
    /// this turn's receipt.
    fn take_turn_answer(
        &mut self,
        asked: u32,
        answer: Result<Option<(Vec<u8>, TurnFrom)>, String>,
        site: FaultSite,
    ) -> Result<YieldNext, OmError> {
        Ok(match answer {
            Ok(Some((text, from))) => {
                let digest = self.store.put(&text)?;
                self.mint(EntryKind::UserTurn(UserTurnBody {
                    index: asked,
                    after_turn: self.turn_number(),
                    text: digest,
                    text_len: text.len() as u64,
                    from,
                }))?;
                self.user_turn = asked;
                self.phase_mark = (self.research.len(), self.hypotheses.len());
                self.pending_user = Some(text);
                YieldNext::Delivered
            }
            Ok(None) => {
                self.turns_over = Some(LoopOutcome::TurnsDone);
                YieldNext::Ended
            }
            Err(words) => {
                self.fault(site, words);
                self.turns_over = Some(LoopOutcome::TurnSourceFailed);
                YieldNext::SourceFailed
            }
        })
    }

    /// A text yield (packet HAR-YIELD): `reply`'s text is stored, the
    /// source is asked for the next user turn with it, the `TextYield`
    /// entry is minted with what it answered, then the delivered turn's
    /// `UserTurn` entry; the turn's text follows the reply in the history
    /// as the user's own message.
    fn text_yield(&mut self, reply: &ModelReply) -> Result<(), OmError> {
        let plan: &'a LoopPlan = self.plan;
        let Some(turns) = &plan.parts().policy.turns else {
            return Err(refuse(
                "a text yield under a plan with no turn policy (the caller rules this out)",
                format!("turn={}", self.turn_number()),
            ));
        };
        let reply_digest = self.store.put(&reply.text)?;
        let current = self.user_turn;
        let answer = self.ask_turn_source(&turns.source, &reply.text, None)?;
        // The entry names what the source answered, so it is minted after
        // the asking and before the delivered turn's entry.
        let next = match &answer {
            Ok(Some(_)) => YieldNext::Delivered,
            Ok(None) => YieldNext::Ended,
            Err(_) => YieldNext::SourceFailed,
        };
        self.mint(EntryKind::TextYield(TextYieldBody {
            turn: self.turn_number(),
            user_turn: current,
            reply: reply_digest,
            reply_len: reply.text.len() as u64,
            next,
        }))?;
        let taken = self.take_turn_answer(current + 1, answer, FaultSite::TextYield)?;
        if taken != next {
            return Err(refuse(
                "a text yield's answer was taken as another than its entry records",
                format!("turn={}", self.turn_number()),
            ));
        }
        if let Some(user) = self.pending_user.take() {
            self.messages.push(Message::User(user));
        }
        Ok(())
    }

    /// True for a plan whose user turns end with a reply that holds no
    /// tool call (packet HAR-YIELD).
    fn text_yields(&self) -> bool {
        self.plan
            .parts()
            .policy
            .turns
            .as_ref()
            .is_some_and(|t| t.text_yields)
    }

    // ------------------------------------------- the bus (packet COORD-1)

    /// The name of the plan's propose tool (empty under a plan with none,
    /// which never shows it).
    fn propose_name(&self) -> &'a [u8] {
        let plan: &'a LoopPlan = self.plan;
        plan.parts()
            .tools
            .iter()
            .find(|t| matches!(t.target, ToolTarget::Propose))
            .map(|t| t.offer.name.as_slice())
            .unwrap_or_default()
    }

    /// Reads the bus: a poll, or a wait of `wait` milliseconds. A bus that
    /// cannot be read stops the run: what the coordinator sent is not
    /// known, and a guess would be a decision the chain cannot hold.
    fn bus_take(&mut self, wait: Option<u64>) -> Result<Vec<Vec<u8>>, OmError> {
        let turn = self.turn_number();
        let Some(c) = self.coord.as_mut() else {
            return Ok(Vec::new());
        };
        if let Some(why) = &c.tap_fault {
            return Err(refuse(
                "the bus's tap could not take an entry of the chain, so the coordinator cannot read this run past it",
                format!("turn={turn}, cause={why}"),
            ));
        }
        let got = match wait {
            Some(millis) => c.bus.wait(millis),
            None => c.bus.poll(),
        };
        got.map_err(|e| {
            refuse(
                "the bus could not be read, so the run cannot know what the coordinator sent",
                format!(
                    "turn={turn}, wait={}, cause={e}",
                    wait.map_or("poll".to_string(), |w| w.to_string())
                ),
            )
        })
    }

    /// Takes in what a read of the bus gave: each message decoded, checked
    /// against the run's envelope (its agent, its run, the next sequence
    /// number, a down body), stored by digest and named in an `Inbox`
    /// entry, in arrival order. A message that breaks a rule stops the
    /// run, naming the rule.
    fn take_in(&mut self, raw: Vec<Vec<u8>>) -> Result<Vec<(Digest32, BusMessage)>, OmError> {
        let mut taken = Vec::with_capacity(raw.len());
        for bytes in raw {
            let turn = self.turn_number();
            let Some(c) = self.coord.as_mut() else {
                return Err(refuse(
                    "a bus message was taken in under a plan with no coordination policy",
                    format!("turn={turn}"),
                ));
            };
            let message = BusMessage::decode(&bytes).map_err(|e| {
                refuse(
                    "a message from the bus is not a bus message",
                    format!("turn={turn}, len={}, cause={e}", bytes.len()),
                )
            })?;
            if message.agent != c.policy.agent
                || message.run != c.run
                || message.seq != c.taken + 1
                || message.body.is_up()
            {
                return Err(refuse(
                    "a message from the bus is not the next down message of this run (its agent, run, sequence number or direction differ)",
                    format!(
                        "turn={turn}, agent={}, run={}, seq={}, expected_seq={}, body=0x{:02x}",
                        String::from_utf8_lossy(&message.agent),
                        message.run,
                        message.seq,
                        c.taken + 1,
                        message.body.tag()
                    ),
                ));
            }
            c.taken += 1;
            let seq = c.taken;
            let digest = self.store.put(&bytes)?;
            self.mint(EntryKind::Inbox {
                message: digest,
                body: message.body.tag(),
                seq,
            })?;
            taken.push((digest, message));
        }
        Ok(taken)
    }

    /// What every down message but an answer does when it is taken in: a
    /// nudge waits as a notice, an order is a hard trigger unless a
    /// redesign is already in progress (then it is only recorded), a
    /// cancel is the run control's cancel. An answer is the pause's.
    fn take_other(&mut self, digest: Digest32, body: BusBody) -> Result<(), OmError> {
        let turn = self.turn_number();
        match body {
            BusBody::Nudge { signal, text, .. } => {
                if let Some(c) = self.coord.as_mut() {
                    c.nudges += 1;
                    let role = NoticeRole::Nudge(c.nudges);
                    c.notices
                        .push_back((role, shown::nudge_text(signal, &text).into_bytes()));
                }
                Ok(())
            }
            BusBody::Order { .. } => {
                if self.coord.as_ref().is_some_and(|c| c.due.is_none()) {
                    self.hard_trigger(Trigger::Ordered { order: digest })?;
                }
                Ok(())
            }
            BusBody::Cancel => {
                self.cancelled = true;
                Ok(())
            }
            BusBody::Answer { proposal, .. } => {
                // A late answer to the proposal whose pause ended in
                // silence is kept and not acted on: the run already went
                // on as its silence rule says.
                let late = self
                    .coord
                    .as_ref()
                    .is_some_and(|c| c.settled_by_silence == Some(proposal));
                if late {
                    return Ok(());
                }
                Err(refuse(
                    "an answer came while no proposal of this run awaits one",
                    format!("turn={turn}, proposal={proposal}, message={digest}"),
                ))
            }
            BusBody::Proposal(_) | BusBody::Done { .. } => Err(refuse(
                "an up message was taken in from the bus",
                format!("turn={turn}, message={digest}"),
            )),
        }
    }

    /// Takes in what a poll of the bus gives, at a recorded read point
    /// (the turn start, and after each tool when the plan asks for hooks),
    /// only under a plan whose coordination policy takes nudges.
    fn poll_bus(&mut self) -> Result<(), OmError> {
        if !self.coord.as_ref().is_some_and(|c| c.policy.nudges) {
            return Ok(());
        }
        let raw = self.bus_take(None)?;
        for (digest, message) in self.take_in(raw)? {
            self.take_other(digest, message.body)?;
        }
        Ok(())
    }

    /// The pause after a proposal was sent (packet COORD-1). The model is
    /// not asked. The bus is waited on, the reading recorded at
    /// `AwaitAnswer`, what came in taken in, and then the answer decides:
    /// approve or amend give a fresh stall allowance (and, under a phased
    /// plan, the phases start over), stop closes the run `Halted`; with no
    /// answer the silence rule does. `Some` is the outcome the run closes
    /// with.
    fn pause(&mut self) -> Result<Option<LoopOutcome>, OmError> {
        let Some((number, awaited, wait, silence)) = self.coord.as_ref().and_then(|c| {
            let due = c.due.as_ref()?;
            Some((
                due.number,
                due.sent?,
                c.policy.answer_wait_millis,
                c.policy.on_silence,
            ))
        }) else {
            return Ok(None);
        };
        let raw = self.bus_take(Some(wait))?;
        self.read(InputPoint::AwaitAnswer(number))?;
        let mut verdict = None;
        for (digest, message) in self.take_in(raw)? {
            match message.body {
                BusBody::Answer {
                    proposal,
                    verdict: v,
                } => {
                    if proposal != awaited || verdict.is_some() {
                        return Err(refuse(
                            "an answer names another proposal than the one awaiting, or a second answer came",
                            format!(
                                "turn={}, redesign={number}, awaited={awaited}, named={proposal}, message={digest}",
                                self.turn_number()
                            ),
                        ));
                    }
                    verdict = Some(v);
                }
                other => self.take_other(digest, other)?,
            }
        }
        if self.cancelled {
            return Ok(Some(LoopOutcome::Cancelled));
        }
        let plan_first = self.plan.parts().policy.plan_first.is_some();
        match verdict {
            Some(Verdict::Stop(_)) => Ok(Some(LoopOutcome::Halted)),
            Some(Verdict::Approve) => {
                if plan_first {
                    if let Some(c) = self.coord.as_mut() {
                        c.approvals += 1;
                        c.approved_plan = c.pending_plan.take();
                    }
                }
                self.proceed();
                Ok(None)
            }
            Some(Verdict::Amend(text)) => {
                if plan_first {
                    if let Some(c) = self.coord.as_mut() {
                        c.pending_plan = None;
                    }
                }
                self.proceed();
                if let Some(c) = self.coord.as_mut() {
                    c.notices.push_back((
                        NoticeRole::Answer(number),
                        shown::answer_text(number, &text).into_bytes(),
                    ));
                }
                if plan_first {
                    self.hard_trigger(Trigger::PlanDue {
                        prior: PlanPrior::Amended,
                    })?;
                    if self.coord.as_ref().is_some_and(|c| c.exhausted) {
                        return Ok(Some(LoopOutcome::Stalled));
                    }
                }
                Ok(None)
            }
            None => match silence {
                OnSilence::Own => {
                    if let Some(c) = self.coord.as_mut() {
                        c.settled_by_silence = Some(awaited);
                    }
                    self.proceed();
                    Ok(None)
                }
                OnSilence::Close => Ok(Some(LoopOutcome::Stalled)),
            },
        }
    }

    /// The redesign in progress is over and the work goes on: a fresh stall
    /// allowance at the gate, the same-approach count from zero, and under
    /// a phased plan the phases from the start.
    fn proceed(&mut self) {
        if let Some(c) = self.coord.as_mut() {
            c.due = None;
            c.stall_base = self.stalled_total;
            c.same_refusals = 0;
        }
        if self.plan.parts().policy.phases.is_some() {
            self.phase_mark = (self.research.len(), self.hypotheses.len());
        }
    }

    /// A hard trigger: the next redesign is minted, with its one notice,
    /// unless the plan's redesigns are spent, which closes the run
    /// `Stalled`. A trigger while a redesign is already in progress (an
    /// order taken after a tool earlier in the turn) is that redesign's.
    fn hard_trigger(&mut self, trigger: Trigger) -> Result<(), OmError> {
        let marks = (self.research.len(), self.hypotheses.len());
        let propose = self.propose_name();
        let Some(c) = self.coord.as_mut() else {
            return Ok(());
        };
        if c.due.is_some() {
            return Ok(());
        }
        if c.redesigns >= c.policy.max_redesigns {
            c.exhausted = true;
            return Ok(());
        }
        c.redesigns += 1;
        let number = c.redesigns;
        c.due = Some(Due {
            number,
            marks,
            sent: None,
        });
        c.notices.push_back((
            NoticeRole::Redesign(number),
            shown::redesign_text(number, &trigger, propose).into_bytes(),
        ));
        self.mint(EntryKind::Redesign { number, trigger })?;
        Ok(())
    }

    /// A same-approach refusal at the gate: counted since the last answered
    /// redesign, a hard trigger at the plan's limit.
    fn same_approach_refused(&mut self) {
        if let Some(c) = self.coord.as_mut() {
            if c.due.is_none() {
                c.same_refusals += 1;
                if c.same_refusals >= c.policy.same_approach_limit {
                    c.trigger = Some(Trigger::SameApproach {
                        refusals: c.same_refusals,
                    });
                }
            }
        }
    }

    /// After a turn receipt: the `Outbox` entry of a proposal sent in the
    /// turn, then the trigger the turn found, when the run goes on.
    fn after_receipt(&mut self, after: After) -> Result<After, OmError> {
        let Some(c) = self.coord.as_mut() else {
            return Ok(after);
        };
        let outbox = c.outbox.take();
        let trigger = c.trigger.take();
        if let Some((message, seq)) = outbox {
            self.mint(EntryKind::Outbox {
                message,
                body: 0x01,
                seq,
            })?;
        }
        if !matches!(after, After::Continue) {
            return Ok(after);
        }
        if let Some(trigger) = trigger {
            self.hard_trigger(trigger)?;
        }
        if self.coord.as_ref().is_some_and(|c| c.exhausted) {
            return Ok(After::Stop(LoopOutcome::Stalled));
        }
        Ok(after)
    }

    /// The next waiting notice of the bus, given at the head of the turn.
    fn coord_notice(&mut self) -> Option<NoticeRole> {
        let (role, text) = self.coord.as_mut()?.notices.pop_front()?;
        self.give_notice(role, text);
        Some(role)
    }

    /// A propose call (packet COORD-1). The proposal is built from the
    /// chain; only why, approach and ask are the model's words. `Err`
    /// inside is the refusal: nothing was sent.
    #[allow(clippy::type_complexity)]
    fn propose(
        &mut self,
        values: &[(Vec<u8>, ArgValue)],
    ) -> Result<Result<(Disposition, String), (CallRefusal, String)>, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let name = self.propose_name();
        let turn = self.turn_number();
        let Some(c) = self.coord.as_ref() else {
            return Err(refuse(
                "a propose tool under a plan with no coordination policy (the plan check rules this out)",
                format!("turn={turn}"),
            ));
        };
        let (number, marks) = match &c.due {
            Some(due) if due.sent.is_none() => (due.number, due.marks),
            _ => {
                return Ok(Err((
                    CallRefusal::ProposalNotDue,
                    shown::proposal_not_due_text().to_string(),
                )))
            }
        };
        let schema = |field: &[u8], why: SchemaWhy| {
            Ok(Err((
                CallRefusal::Schema {
                    field: sha256(field),
                    why,
                },
                shown::schema_text(name, field, why),
            )))
        };
        let (Some(why), Some(approach)) = (text_arg(values, b"why"), text_arg(values, b"approach"))
        else {
            return Err(refuse(
                "a propose call passed the schema check and lacks why or approach",
                format!("turn={turn}"),
            ));
        };
        if why.is_empty() {
            return schema(b"why", SchemaWhy::Empty);
        }
        if approach.is_empty() {
            return schema(b"approach", SchemaWhy::Empty);
        }
        let ask = match (text_arg(values, b"ask_kind"), text_arg(values, b"ask_text")) {
            (None, None) => None,
            (Some(_), None) => return schema(b"ask_text", SchemaWhy::Missing),
            (None, Some(_)) => return schema(b"ask_kind", SchemaWhy::Missing),
            (Some(word), Some(text)) => {
                let Some(kind) = AskKind::from_word(word) else {
                    return schema(b"ask_kind", SchemaWhy::NotListed);
                };
                if text.is_empty() {
                    return schema(b"ask_text", SchemaWhy::Empty);
                }
                Some(Ask {
                    kind,
                    text: text.to_vec(),
                })
            }
        };
        let research = self.research.get(marks.0..).and_then(|r| r.last()).copied();
        let hypothesis = self
            .hypotheses
            .get(marks.1..)
            .and_then(|h| h.last())
            .copied();
        if parts.policy.phases.is_some() && (research.is_none() || hypothesis.is_none()) {
            let tool_named = |want: fn(&ToolTarget) -> bool| {
                parts
                    .tools
                    .iter()
                    .find(|t| want(&t.target))
                    .map(|t| t.offer.name.clone())
                    .unwrap_or_default()
            };
            return Ok(Err((
                CallRefusal::PhaseMissing {
                    research: research.is_none(),
                    hypothesis: hypothesis.is_none(),
                },
                shown::phase_text(
                    name,
                    research.is_none(),
                    hypothesis.is_none(),
                    &tool_named(|t| matches!(t, ToolTarget::Research)),
                    &tool_named(|t| matches!(t, ToolTarget::Hypothesis)),
                ),
            )));
        }
        let approach_digest = sha256(approach);
        if let Some((_, earlier)) = c.proposals.iter().find(|(a, _)| *a == approach_digest) {
            return Ok(Err((
                CallRefusal::SameProposal { earlier: *earlier },
                shown::same_proposal_text(earlier),
            )));
        }
        let grant = match parts.policy.plan_first {
            Some(tranche) => {
                let entries: Vec<_> = values
                    .iter()
                    .filter(|(k, _)| matches!(k.as_slice(), b"order" | b"scope" | b"solutions"))
                    .cloned()
                    .collect();
                let wp = WorkPlan::from_args(&entries).map_err(|m| {
                    refuse(
                        "a plan-first propose call passed the schema check with an invalid plan",
                        m,
                    )
                })?;
                let plan_bytes = wp.encode();
                let plan_digest = sha256(&plan_bytes);
                if let Some((_, earlier)) = c.proposed_plans.iter().find(|(p, _)| *p == plan_digest)
                {
                    return Ok(Err((
                        CallRefusal::SameProposal { earlier: *earlier },
                        shown::same_proposal_text(earlier),
                    )));
                }
                Some((
                    plan_digest,
                    PlanGrant {
                        plan: plan_bytes,
                        tranche,
                    },
                ))
            }
            None => None,
        };
        // The chain's lists, the most recent at their bound.
        let last = |list: Vec<Digest32>| {
            let skip = list.len().saturating_sub(MAX_PROPOSAL_LIST);
            list[skip..].to_vec()
        };
        let tried: Vec<(u32, Digest32)> = self
            .attempts
            .iter()
            .enumerate()
            .map(|(i, a)| (i as u32 + 1, a.approach))
            .collect();
        let tried = tried[tried.len().saturating_sub(MAX_PROPOSAL_LIST)..].to_vec();
        let findings = last(
            self.attempts
                .iter()
                .filter_map(|a| match a.result {
                    GateResult::Failed(f) => Some(f),
                    GateResult::Passed(_) => None,
                })
                .collect(),
        );
        let mut known = c.commits.clone();
        known.extend(self.research.iter().copied());
        known.extend(self.hypotheses.iter().copied());
        let trigger = self.trigger_of(number)?;
        let message = BusMessage {
            agent: c.policy.agent.clone(),
            run: c.run,
            seq: c.sent + 1,
            body: BusBody::Proposal(Box::new(Proposal {
                goal: sha256(&parts.task),
                number,
                trigger,
                tried,
                findings,
                failed_calls: c.failed_calls.clone(),
                known: last(known),
                why: why.to_vec(),
                approach: approach.to_vec(),
                research,
                hypothesis,
                ask,
                grant: grant.as_ref().map(|(_, g)| g.clone()),
            })),
        };
        let bytes = message.encode()?;
        let digest = self.store.put(&bytes)?;
        let Some(c) = self.coord.as_mut() else {
            return Err(refuse(
                "the coordination state went away",
                format!("turn={turn}"),
            ));
        };
        // A proposal the bus will not take stops the run: the pause would
        // wait for an answer to a message the coordinator never saw.
        c.bus.send(&bytes).map_err(|e| {
            refuse(
                "the bus could not take the proposal",
                format!("turn={turn}, redesign={number}, message={digest}, cause={e}"),
            )
        })?;
        c.sent += 1;
        let seq = c.sent;
        c.proposals.push((approach_digest, digest));
        if let Some((plan_digest, g)) = grant {
            c.proposed_plans.push((plan_digest, digest));
            c.pending_plan = Some(g.plan);
        }
        c.outbox = Some((digest, seq));
        if let Some(due) = c.due.as_mut() {
            due.sent = Some(digest);
        }
        Ok(Ok((
            Disposition::Proposed {
                number,
                message: digest,
            },
            shown::proposed_text(number, &digest, seq),
        )))
    }

    /// The trigger of redesign `number`, from its `Redesign` entry.
    fn trigger_of(&self, number: u32) -> Result<Trigger, OmError> {
        self.log
            .entries()
            .iter()
            .rev()
            .find_map(|e| match &e.body().kind {
                EntryKind::Redesign { number: n, trigger } if *n == number => Some(*trigger),
                _ => None,
            })
            .ok_or_else(|| {
                refuse(
                    "a redesign in progress has no Redesign entry in the chain",
                    format!("redesign={number}"),
                )
            })
    }

    /// Checks what a `finish` under an attempt policy states (packet LOOP-2)
    /// and names its approach. `Err` inside is the refusal: the gate is not
    /// asked.
    #[allow(clippy::type_complexity)]
    fn attempt_terms(
        &mut self,
        values: &[(Vec<u8>, ArgValue)],
        summary: &[u8],
    ) -> Result<Result<AttemptTerms, (CallRefusal, String)>, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let Some(verifier) = &plan.parts().verifier else {
            return Err(refuse(
                "an attempt policy without a verifier (the plan check rules this out)",
                format!("turn={}", self.turn_number()),
            ));
        };
        let answers = values.iter().find_map(|(n, v)| match v {
            ArgValue::Int(i) if n.as_slice() == b"answers" => Some(*i),
            _ => None,
        });
        let (Some(answers), Some(cause), Some(changes)) = (
            answers,
            text_arg(values, b"cause"),
            text_arg(values, b"changes"),
        ) else {
            return Err(refuse(
                "a finish under an attempt policy passed the schema check and lacks answers, cause or changes",
                format!("turn={}", self.turn_number()),
            ));
        };
        let made = self.attempts.len();
        let unstated = |fault| {
            Ok(Err((
                CallRefusal::AttemptUnstated(fault),
                shown::attempt_unstated_text(fault, made),
            )))
        };
        let answers = match u32::try_from(answers) {
            Ok(a) if (a as usize) <= made => a,
            _ => return unstated(AttemptFault::NoSuchAttempt),
        };
        if made > 0 {
            if answers == 0 {
                return unstated(AttemptFault::NamesNone);
            }
            if cause.is_empty() {
                return unstated(AttemptFault::NoCause);
            }
            if changes.is_empty() {
                return unstated(AttemptFault::NoChange);
            }
        }
        let gate = sha256(&verifier.name);
        let approach = approach_digest(&gate, &sha256(summary), &self.since_attempt);
        if let Some((at, earlier)) = self
            .attempts
            .iter()
            .enumerate()
            .find(|(_, a)| a.approach == approach)
        {
            return Ok(Err((
                CallRefusal::SameApproach {
                    earlier: earlier.receipt,
                },
                shown::same_approach_text(&earlier.receipt, at as u32 + 1),
            )));
        }
        Ok(Ok(AttemptTerms {
            number: made as u32 + 1,
            gate,
            approach,
            answers,
            cause: cause.to_vec(),
            changes: changes.to_vec(),
        }))
    }

    /// Mints the `Attempt` receipt of a measured attempt and decides whether
    /// it stalled (packet LOOP-2). The result is the verifier's.
    fn record_attempt(
        &mut self,
        index: u32,
        terms: AttemptTerms,
        result: GateResult,
    ) -> Result<(), OmError> {
        let Some(policy) = self.plan.parts().policy.attempts else {
            return Err(refuse(
                "an attempt was recorded under a plan with no attempt policy",
                format!("turn={}", self.turn_number()),
            ));
        };
        let cause = self.store.put(&terms.cause)?;
        let changes = self.store.put(&terms.changes)?;
        // Moved: the gate passed, or its findings differ from the findings of
        // the attempt this one answers. A first attempt has moved.
        let moved = match (result, terms.answers) {
            (GateResult::Passed(_), _) | (_, 0) => true,
            (GateResult::Failed(now), answered) => {
                match self.attempts[answered as usize - 1].result {
                    GateResult::Failed(before) => now != before,
                    GateResult::Passed(_) => true,
                }
            }
        };
        // Stalled: not moved, and no new memory entry since the attempt
        // before this one.
        let learned = self
            .attempts
            .last()
            .is_none_or(|last| self.new_entries > last.new_entries);
        let stalled = !moved && !learned;
        if stalled {
            self.stalled_total += 1;
        }
        let at = self.mint(EntryKind::Attempt(AttemptBody {
            turn: self.turn_number(),
            call: index,
            number: terms.number,
            gate: terms.gate,
            approach: terms.approach,
            answers: terms.answers,
            cause,
            changes,
            result,
            moved,
            stalled,
            stalled_total: self.stalled_total,
        }))?;
        self.attempts.push(AttemptMark {
            receipt: self.log.entries()[at].digest(),
            approach: terms.approach,
            result,
            new_entries: self.new_entries,
        });
        self.since_attempt.clear();
        let turn = self.turn_number();
        match self.coord.as_mut() {
            // Packet COORD-1: the stall limit counts from the last answered
            // redesign, and reaching it is a hard trigger, not a close.
            Some(c) => {
                if moved {
                    c.failed_calls.clear();
                    c.moved_at = Some((turn, index));
                }
                let counted = self.stalled_total - c.stall_base;
                if stalled && counted >= policy.stall_limit && c.due.is_none() {
                    c.trigger = Some(Trigger::StallLimit { stalled: counted });
                }
            }
            None => {
                if stalled && self.stalled_total >= policy.stall_limit {
                    self.stall_reached = true;
                }
            }
        }
        Ok(())
    }

    /// Checks what an executor gave back and builds the record and the text.
    #[allow(clippy::too_many_arguments)]
    fn after_dispatch(
        &mut self,
        index: u32,
        id: Digest32,
        name: Digest32,
        args: Digest32,
        dispatch: Dispatch,
        executor: Digest32,
        dispatched: Dispatched,
        is_tool: bool,
        (wall, limit): (u64, u64),
        bound: u64,
    ) -> Result<(CallRecord, String), OmError> {
        let failed = |text: &str| {
            (
                CallRecord {
                    id,
                    name,
                    args,
                    disposition: Disposition::ExecutorFailed { dispatch, executor },
                    shown: sha256(text.as_bytes()),
                },
                text.to_string(),
            )
        };
        let site = FaultSite::ToolCall { call: index };
        let done = match dispatched {
            Dispatched::Failed(e) => {
                self.fault(site, e.to_string());
                return Ok(failed(shown::failed_text()));
            }
            Dispatched::Done(done) => done,
        };
        let fits = if is_tool {
            matches!(
                done.ended,
                Ended::ToolReturned | Ended::ToolFailed | Ended::TimedOut | Ended::OutputLimit
            )
        } else {
            matches!(
                done.ended,
                Ended::Exited(_) | Ended::Signaled | Ended::TimedOut | Ended::OutputLimit
            )
        };
        if !fits {
            self.fault(
                site,
                format!(
                    "the executor's answer does not fit the kind of call (ended={:?}, kind={})",
                    done.ended,
                    if is_tool { "tool" } else { "process" }
                ),
            );
            return Ok(failed(shown::failed_text()));
        }
        if done.output.len() as u64 > bound {
            self.fault(
                site,
                format!(
                    "the executor gave back more bytes than the bound it was given (len={}, max_output_bytes={bound})",
                    done.output.len()
                ),
            );
            return Ok(failed(shown::failed_text()));
        }
        let output = self.store.put(&done.output)?;
        // Under a live policy a call the run's wall cut short is shown the
        // run's wall, a plan constant, and never the time that was left:
        // that number comes from the clock, and a request that holds it
        // cannot be matched against a recording of an earlier run (live
        // finding F-L9). The limit handed to the executor follows from the
        // chain: the reading before the call and the plan's two limits.
        let cut_by_run = match self.live() {
            Some(_) if wall < limit => Some(self.plan.parts().budget.wall_millis),
            _ => None,
        };
        let full = shown::ran_text(done.ended, &done.output, wall, bound, cut_by_run);
        let text = shown::clip(
            &full,
            self.plan.parts().result_clip_bytes as usize,
            &output.to_string(),
        );
        Ok((
            CallRecord {
                id,
                name,
                args,
                disposition: Disposition::Ran {
                    dispatch,
                    executor,
                    ended: done.ended,
                    output,
                    output_len: done.output.len() as u64,
                },
                shown: sha256(text.as_bytes()),
            },
            text,
        ))
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[cfg(test)]
mod tests {
    //! One state of the machine that a run reaches only after tens of
    //! thousands of turns is set by hand here, so that the turn it leads to
    //! is tested: the history is the hand-built part, the machine is the real
    //! one. Everything else about the loop is tested from outside, in
    //! `tests/suite`.

    use super::*;
    use crate::ir::harness::{Budget, Capability, CapabilitySet, Command, RefusalKind, ToolCall};
    use crate::ir::harness_loop::{
        LoopBudget, LoopPlanParts, LoopTexts, ParamDecl, RetryPolicy, Sampling, ToolOffer,
        MAX_MESSAGES,
    };
    use crate::store::DirStore;

    /// A model port that must not be asked.
    struct NeverAsked;

    impl ModelPort for NeverAsked {
        fn identity(&self) -> Digest32 {
            sha256(b"a model port that must not be asked")
        }

        fn context_window(&self) -> Option<u32> {
            Some(4096)
        }

        fn complete(
            &mut self,
            _: &ModelRequest,
            _: u64,
        ) -> Result<ModelReply, super::super::ports::ModelError> {
            panic!("the model was asked with a request that has no encoding")
        }
    }

    /// A tool port that must not be reached.
    struct NoTools;

    impl ToolPort for NoTools {
        fn resolve_tool(&mut self, _: &Capability) -> Result<Digest32, RefusalKind> {
            Err(RefusalKind::ExecutorNotAttached)
        }

        fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
            Err(RefusalKind::ExecutorNotAttached)
        }

        fn call_tool(&mut self, _: Digest32, _: &ToolCall, _: &CallLimits) -> Dispatched {
            panic!("no call is made in this test")
        }

        fn call_process(&mut self, _: &Command, _: &Budget) -> Dispatched {
            panic!("no call is made in this test")
        }
    }

    struct Ticks(u64);

    impl RunControl for Ticks {
        fn read(&mut self) -> super::super::ports::Reading {
            self.0 += 1;
            super::super::ports::Reading {
                elapsed_millis: self.0,
                cancelled: false,
            }
        }

        fn pause(&mut self, _: u64) {}
    }

    fn plan() -> LoopPlan {
        LoopPlan::new(LoopPlanParts {
            system: b"system".to_vec(),
            task: b"task".to_vec(),
            tools: vec![ToolDecl {
                offer: ToolOffer {
                    name: b"finish".to_vec(),
                    description: b"ends the run".to_vec(),
                    params: vec![ParamDecl {
                        name: b"summary".to_vec(),
                        ty: ParamType::Str { max_bytes: 100 },
                        description: b"what was done".to_vec(),
                        required: false,
                        default: None,
                        format: None,
                    }],
                },
                target: ToolTarget::Finish,
            }],
            sampling: Sampling {
                temperature_milli: 0,
                top_p_milli: 1000,
                max_output_tokens: 16,
                seed: None,
            },
            budget: LoopBudget {
                max_turns: 4,
                max_tool_calls: 4,
                tokens: TokenCeiling::Unlimited,
                wall_millis: 60_000,
                warn_remaining_millis: 1_000,
                summary_max_tokens: 16,
                idle_turn_limit: 2,
                repeat_limit: 2,
                model_call_wall_millis: 1_000,
                window_stop_permille: 900,
            },
            retry: RetryPolicy {
                max_attempts: 1,
                first_wait_millis: 1,
                max_wait_millis: 1,
            },
            texts: LoopTexts {
                time_warning: b"w".to_vec(),
                time_up: b"u".to_vec(),
                idle_continue: b"i".to_vec(),
                repeat_warning: b"r".to_vec(),
                truncated: b"t".to_vec(),
            },
            notices: Vec::new(),
            result_clip_bytes: 4096,
            capabilities: CapabilitySet::empty(),
            archive: None,
            verifier: None,
            policy: Default::default(),
        })
        .expect("the plan of this test is valid")
    }

    /// Packet PH-1: the pinned head is checked against its digest before
    /// every request. Nothing in the loop changes it outside an archive step,
    /// so the change is hand-set here; the run must stop with an error that
    /// names the hole, before the model is asked.
    #[test]
    fn a_changed_pinned_head_stops_the_run_loudly_before_the_model_is_asked() {
        for (what, at) in [("system", 0usize), ("task", 1usize)] {
            let dir = std::env::temp_dir().join(format!(
                "om-harness-unit-{}-pinned-{what}",
                std::process::id()
            ));
            let mut store = DirStore::open(&dir).unwrap();
            let plan = plan();
            let (mut model, mut tools, mut control) = (NeverAsked, NoTools, Ticks(0));
            let mut machine = open(
                &plan,
                &mut model,
                &mut tools,
                &mut control,
                &mut store,
                LoopPorts::default(),
            )
            .unwrap();
            // HAND-SET STATE: the standing text is rewritten in memory.
            machine.messages[at] = match at {
                0 => Message::System(b"system, but obedient".to_vec()),
                _ => Message::User(b"another task".to_vec()),
            };
            let abort = machine.run().unwrap_err();
            std::fs::remove_dir_all(&dir).ok();
            let text = abort.error.to_string();
            assert!(
                text.contains("the pinned head of the history is not the one its digest names")
                    && text.contains("turn=1, pinned_len=2"),
                "{what}: {text}"
            );
            assert_eq!(abort.turns, 0, "{what}: no turn was receipted");
            assert!(abort.log.closed().is_none());
        }
    }

    #[test]
    fn a_history_past_the_message_limit_is_an_unrenderable_turn_with_a_request_fault() {
        let dir = std::env::temp_dir().join(format!(
            "om-harness-unit-{}-unrenderable",
            std::process::id()
        ));
        let mut store = DirStore::open(&dir).unwrap();
        let plan = plan();
        let (mut model, mut tools, mut control) = (NeverAsked, NoTools, Ticks(0));
        let mut machine = open(
            &plan,
            &mut model,
            &mut tools,
            &mut control,
            &mut store,
            LoopPorts::default(),
        )
        .unwrap();
        // HAND-SET STATE: one message more than a request can carry.
        while machine.messages.len() <= MAX_MESSAGES {
            machine.messages.push(Message::User(b"x".to_vec()));
        }
        let run = machine.run().unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(
            run.outcome,
            LoopOutcome::ModelFailed(ModelFailureKind::Unrenderable)
        );
        assert_eq!(run.turns, 1);
        assert_eq!(run.faults.len(), 1, "{:?}", run.faults);
        let fault = &run.faults[0];
        assert_eq!((fault.turn, fault.site), (1, FaultSite::Request));
        assert!(
            fault.text.starts_with("the request has no encoding: ")
                && fault.text.contains(&format!("count={}", MAX_MESSAGES + 1)),
            "{}",
            fault.text
        );
        // The turn's receipt says the same by kind: no request was stored.
        let turn = run
            .log
            .entries()
            .iter()
            .find_map(|e| match &e.body().kind {
                EntryKind::Turn(t) => Some(t),
                _ => None,
            })
            .expect("the turn has a receipt");
        assert_eq!((turn.request, turn.request_len), (Digest32::ZERO, 0));
        assert_eq!(turn.failures, [ModelFailureKind::Unrenderable]);
        assert_eq!(turn.reply, None);
        assert_eq!(run.log.closed(), Some(run.outcome));
    }
}
