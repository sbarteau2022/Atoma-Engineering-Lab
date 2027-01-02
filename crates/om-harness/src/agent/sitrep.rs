//! The situation report's facts: what a run's receipt chain proves, written
//! by the harness with no model call (packet SIT-1,
//! `evidence/review/harness-r22.txt` sections 13 and 16).
//!
//! Provenance: written in this repository (packet SIT-1, 2026-12-18, on the
//! design of section 13, "Context continuity: sitrep and reset"; packet
//! SIT-2, 2026-12-19, reads the record kinds of packet LOOP-2). No source
//! file is carried. The run folder is read as `om-loop` writes it
//! (`crates/om-harness-model/src/main.rs`), the way `om-telemetry`'s
//! projection reads it.
//!
//! # What this is
//!
//! The pure functions over a verified record:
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
//! The loop uses them at a reset under a reset policy (packet CTX-1b,
//! `run.rs`): it builds the facts, renders the report, commits it to the
//! plan's memory when the plan names one, judges the model's restatement
//! ([`readback`]) and serves recalls of cut sections.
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
//! The record kinds of packet LOOP-2 are checked the same way:
//!
//! - a hook reading (`AfterModel`, `AfterTool`) or a `Served` entry only
//!   under a plan that asks for hooks, and a `Served` entry right after the
//!   reading of its own model attempt;
//! - a research or hypothesis record only from the plan's tool for its kind,
//!   its stored bytes decoding to that kind in their one encoding, each field
//!   equal to the reply's argument of the same name;
//! - a phase refusal naming exactly the records the run lacked at that call,
//!   and no build tool (or hypothesis) that the loop did not refuse while
//!   the records it needs were missing;
//! - a memory call only from the plan's tool for its operation, one memory
//!   identity for the whole run, the stored answer decoding in its one
//!   encoding, of the call's kind and within the recall limit; the argument
//!   digest of every call the loop answered (records and memory) is the
//!   SHA-256 of the reply's raw arguments;
//! - an `Attempt` entry only under an attempt policy, numbered in order, at
//!   the plan's gate (SHA-256 of the verifier's name), in the turn being made;
//!   its `moved`, `stalled` and `stalled_total` recomputed by the loop's rule
//!   (a pass, a first attempt or findings other than the answered attempt's
//!   have moved; an attempt that has not moved is stalled when no memory
//!   commit since the attempt before it wrote a new entry); its cause and
//!   changes read from the store; and, at its turn receipt, tied to the
//!   finish at its call: same verifier result, the reply's `answers`, `cause`
//!   and `changes` equal to the entry's, and the approach digest recomputed
//!   with `run::approach_digest` (the loop's own public function) from the
//!   finish claim and the calls since the attempt before it. Every finish the
//!   verifier judged under an attempt policy has its attempt entry. A
//!   same-approach refusal names an earlier attempt whose approach is the
//!   one the refused finish gives;
//! - without a coordination policy, a `stalled` close exactly when an
//!   attempt reached the stall limit, and no turn receipt after the turn of
//!   that attempt. Under a coordination policy the limit triggers a redesign
//!   instead, and `stalled` or `halted` closes are checked against the
//!   redesigns and the answers taken in.
//!
//! Any of these failing is an error naming the entry and the digest; no fact
//! is ever filled in around it.
//!
//! An entry kind this reader does not know cannot reach it silently: the
//! entry decoder of `crate::ir::harness_loop` refuses an unknown kind tag by
//! name ("unknown entry kind tag", with the tag), so `read_verified` fails;
//! and every match on [`EntryKind`] here is exhaustive with no wildcard arm,
//! so a new kind stops this file compiling until it is read on purpose.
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
//!   was not accepted; a `Close` whose outcome is not `finished` (a
//!   `stalled` close is its own item, naming the attempts, the stalled count
//!   and the limit; under a coordination policy with no attempt policy it
//!   is an ordinary unfinished close).
//!
//! And, for packet LOOP-2 (empty, or `None`, for a plan that asks nothing):
//!
//! - policy: hooks, the phase tools and build tools, the stall limit, the
//!   memory's name, recall limit and tools, from the plan;
//! - phases: every research and hypothesis record (its digest, its three
//!   fields, the call and the turn receipt), and which kind a phased run
//!   still lacks;
//! - attempts: one per `Attempt` entry, with the cause and changes text and
//!   its gate table row; the stalled count against the limit is in the
//!   standing;
//! - memory: every commit and recall (the summary or query from the reply,
//!   the memory identity, the decoded answer: entry ids, already present,
//!   the hits) and every memory failure, which is also a failed call;
//! - hooks: the server's request id per model attempt, and per model attempt
//!   and per call the latency the hook readings prove, by the rule of
//!   `om-telemetry`'s projection (below).
//!
//! And, for packet HAR-TURN (facts version 5, used only when the plan has a
//! turn policy, so every other run keeps its version 3 or 4 bytes):
//!
//! - the turn policy: the yield tool's name, the listed turns' count or the
//!   port's name;
//! - user turns: every `UserTurn` entry in chain order, with its index, the
//!   model turn whose yield received it, the text from the store (checked
//!   against its digest), its source and its entry. The render restates
//!   the current user turn in the report's fixed part, so a reset never
//!   cuts it, and lists the earlier ones, newest first, in the cuttable
//!   section `user_turns`; `report_recall` recalls any of them by entry.
//!
//! And, for packet HAR-YIELD (facts version 6, used only when the plan's
//! turns end with a text reply, so every other run keeps its version 3, 4
//! or 5 bytes):
//!
//! - text yields: every `TextYield` entry in chain order, with its model
//!   turn, the user turn it answered, the reply's digest and length (the
//!   text checked against the stored reply of that turn's receipt, which
//!   must hold no call and not be cut) and what the source answered. The
//!   render lists them, newest first, in the cuttable section
//!   `text_yields`; the turn policy fact names no yield tool.
//!
//! And, for packet HAR-LATE (facts version 7, used only when the plan
//! offers a tool from a later user turn):
//!
//! - later tools: each tool and the user turn it is offered from, as the
//!   plan states them. Verification checks each call against them: a call
//!   of such a tool before its turn must be refused `not_yet_offered`
//!   naming the plan's turn, and that refusal is wrong at or after it. The
//!   report's fixed part says of each, under the current user turn, whether
//!   it is offered now or not yet, so a reset's report states the tools as
//!   offered at that point.
//!
//! # What the record cannot tell, and is therefore absent
//!
//! None of these is filled with a stand-in:
//!
//! - **Files a command touched.** A file read or symbol read by the loop's
//!   own tools names its path in its call outcome. A process call does not:
//!   its argument vector is proven (below), but a script's text is only
//!   bytes, and reading file names out of `sh -c` text would be a guess
//!   about what the shell did, not a fact. So a command is reported by its
//!   digest and its bytes, never parsed. What a tool server did with its
//!   argument bytes is likewise not in the record.
//! - **The model's understanding**: why a step was taken, the next step,
//!   whether a hypothesis is still believed. That is the model's part of
//!   the report (CTX-1b). A hypothesis *record* is a fact (what was stated,
//!   when); that it is the one in play is not.
//! - **Per-call latency of a run without hooks.** Latency is the difference
//!   of two recorded readings: a plan that does not ask for hooks records no
//!   `AfterModel` or `AfterTool` reading, so its facts have none. Under hooks
//!   a model attempt or a call with a missing reading (a cut-off turn, a
//!   finish with no verifier, a record kept by the loop with no port asked)
//!   has none either; none is filled in.
//! - **Whether an `AttemptUnstated` refusal was right.** The fault it names
//!   is reported as recorded; recomputing it would restate the loop's check
//!   of `answers`, `cause` and `changes` against the attempts so far, which
//!   this reader does not do. It does check that such a refusal only occurs
//!   under an attempt policy.
//! - **The approach of an attempt whose turn has no receipt** (a run cut
//!   off between the `Attempt` entry and its turn receipt): no reply is
//!   named for it, so the approach is reported as recorded, unchecked, and
//!   its gate row is `None`.
//! - **What a memory holds beyond this run's answers**, and what a commit's
//!   content digest is a digest of: that is the memory port's own rule (the
//!   hand-built port and `om-memory` differ), so it is reported, not checked.
//!   A memory failure's words are in the run's faults, not in the chain.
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
//! forward bytes, whose SHA-256 must equal the receipt's. Building the
//! vector here is a second statement of the loop's rule (the loop builds it
//! inside `run.rs`; the digest function, [`argv_digest`], is shared); it is
//! checked against every call by digest, so a divergence is an error and
//! never a wrong fact.
//!
//! # The canonical encoding
//!
//! Integers fixed width little-endian, `bytes` a `u32` length and the bytes,
//! a list a `u32` count and its elements in record order, a digest 32 raw
//! bytes, every enum one tag byte with tag 0 never used, an option `0x01`
//! none or `0x02` and the value. No map, no clock, no path, no locale and no
//! float enters it, so one run folder gives one byte string on any machine
//! (H-SIT-1). The layout is [`SitrepFacts::encode`]'s, magic
//! `om-sitrep-facts` and a version. Version 2 (packet SIT-2) appended the
//! LOOP-2 facts and two standing fields, and added tags; version 3 (CTX-1b)
//! appended the resets and is the least this build writes. Versions 4, 5, 6
//! and 7 add, in turn, the slice (CTX-3), the turn policy with the user
//! turns (HAR-TURN), the text yields (HAR-YIELD) and the later tools
//! (HAR-LATE); each is used only when its run has what it adds. There is no
//! decoder: the facts are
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
//! The attempts at the gate are compared like the gate table: every one, in
//! order, with its verdict and whether it stalled. The next step is free
//! text and is not compared.
//!
//! # The goal in the rendering
//!
//! Every recorded text but the goal is rendered quoted with Rust's escapes,
//! so a line feed in it is `\n` and it cannot begin a line of the report.
//! The goal is injected as it is (byte length and digest in its header), so
//! a goal with a line that begins `== ` or `SITUATION REPORT` (after a line
//! feed, a carriage return, or at the start) is refused by [`render`],
//! naming the byte offset: such a line could be taken for the report's own
//! structure. The task must be changed; it is never escaped silently.

use super::code;
use super::graph::{self, GraphSection};
use super::lean::lean_line;
use super::log::{LoopLog, LoopReceipt};
use super::ports::trigger_options;
use super::run::approach_digest;
use super::shown;
use super::workspace;
pub use crate::digest::argv_digest;
use crate::digest::sha256;
use crate::ir::harness::{Digest32, Dispatch, Ended, RefusalKind, ToolId};
use crate::ir::harness_loop::bus::{
    Ask, AskKind, BusBody, BusMessage, CallAt, PlanGrant, PlanPrior, Proposal, Trigger, Verdict,
    MAX_FAILED_CALLS, MAX_PROPOSAL_LIST,
};
use crate::ir::harness_loop::{
    decode_note, decode_span, encode_note, note_fields, plan_gate, ArgFault, ArgValue,
    AttemptFault, CallArgs, CallRecord, CallRefusal, CodeFault, CoordPolicy, Disposition,
    EntryKind, GateResult, GraphFault, InputPoint, LibraryAnswer, LibraryFault, LoopOutcome,
    LoopPlan, LoopPoint, MemoryAnswer, MemoryOp, Message, ModelFailureKind, ModelReply,
    ModelRequest, NativeCall, NoteKind, OnSilence, ParamType, PathFault, PlanFacts, ResetMemory,
    RunPolicy, SchemaWhy, SkipCause, SummaryLabel, TokenCeiling, ToolTarget, TurnBody, TurnFrom,
    TurnShape, TurnSource, YieldNext, MAX_SYMBOL_READ_BYTES, REPORT_BYTES_PER_TOKEN,
};
use crate::ir::work_plan::{WorkForm, WorkPlan};
use crate::store::{DeliverableStore, DirStore};
use om_ir::digest::hex;
use om_ir::OmError;
use std::path::{Path, PathBuf};

/// First bytes of the facts encoding.
pub const SITREP_MAGIC: &[u8; 15] = b"om-sitrep-facts";
/// The facts encoding version of a run with none of the things the later
/// versions below add. Version 2 (packet SIT-2)
/// adds the run policy, the phase records, the attempts at the gate, the
/// memory calls and the hook readings of packet LOOP-2, and the new call
/// outcomes, refusals, outcome and open item. Every facts digest of version
/// 1 changes, a run without a policy included (the version is in the
/// bytes). Version 3 (packet CTX-1b) appends the reset policy and the
/// resets, and adds the readback outcomes, refusals and run outcomes; every
/// version 2 digest changes.
pub const SITREP_VERSION: u16 = 3;
/// The facts encoding version of a run with a slice (packet CTX-3):
/// version 3 with the slice appended. A run without a slice keeps its
/// version 3 bytes.
pub const SITREP_VERSION_SLICED: u16 = 4;
/// The facts encoding version of a run under a turn policy (packet
/// HAR-TURN): version 3, the slice as an option, then the turn policy and
/// the user turns. A run with no turn policy keeps its version 3 or 4
/// bytes.
pub const SITREP_VERSION_TURNS: u16 = 5;
/// The facts encoding version of a run whose turns end with a text reply
/// (packet HAR-YIELD): version 5 with an empty yield tool name (the plan
/// has none), then the text yields. A run under a yield tool keeps its
/// version 5 bytes.
pub const SITREP_VERSION_TEXT_YIELDS: u16 = 6;
/// The facts encoding version of a run whose plan offers a tool from a
/// later user turn (packet HAR-LATE): version 6's layout with the text
/// yields always written (an empty list under a yield tool), then the
/// later tools (`count:u32 (name:bytes from_turn:u32)*`, the plan's
/// order). A run with no later tool keeps its version 3 to 6 bytes.
pub const SITREP_VERSION_LATER_TOOLS: u16 = 7;

/// A user turn that a reply with no tool call yielded (packet HAR-YIELD),
/// from its `TextYield` entry, checked against the turn's reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextYieldFact {
    /// The model turn whose reply yielded.
    pub turn: u32,
    /// The user turn it answered.
    pub user_turn: u32,
    /// SHA-256 of the reply's text (in the store) and its length.
    pub reply: Digest32,
    pub reply_len: u64,
    pub next: YieldNext,
    /// The `TextYield` entry.
    pub at: At,
}

/// The worker's answer to one user turn, read from the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnswerFact {
    pub user_turn: u32,
    /// The model turn that yielded.
    pub turn: u32,
    pub text: Vec<u8>,
    /// The entry that holds the yield.
    pub at: At,
}

/// A user turn the session received (packet HAR-TURN), from its
/// `UserTurn` entry, with its text read from the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserTurnFact {
    /// From 1; turn 1 is the task.
    pub index: u32,
    /// The model turn whose yield received it; 0 for turn 1.
    pub after_turn: u32,
    pub text: Vec<u8>,
    pub digest: Digest32,
    pub from: TurnFrom,
    /// The `UserTurn` entry.
    pub at: At,
}

/// The turn rule of the plan (packet HAR-TURN).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnsPolicyFact {
    /// The plan's yield tool; empty under text yields, whose plan has none.
    pub yield_tool: Vec<u8>,
    /// Packet HAR-YIELD: a reply with no tool call yields the turn.
    pub text_yields: bool,
    /// `Some(n)`: n turns listed in the plan after the task; `None`: the
    /// turns come from the port named `port`.
    pub listed: Option<u32>,
    pub port: Option<Vec<u8>>,
    /// Packet HAR-LATE: the tools the plan offers only from a later user
    /// turn, with that turn, in the plan's order (by name).
    pub later_tools: Vec<(Vec<u8>, u32)>,
}

/// The slice a run is scoped to (packet CTX-3), from its plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceFact {
    pub name: Vec<u8>,
    pub decomposition: Digest32,
    pub slice: Digest32,
    pub interior: Vec<Vec<u8>>,
    pub boundary: Vec<Vec<u8>>,
    pub new: Vec<Vec<u8>>,
}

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
    /// Stalled attempts at the gate so far (the last attempt's count; 0 when
    /// there is none), and the plan's stall limit (`None`: no attempt
    /// policy). Packet LOOP-2.
    pub stalled_total: u32,
    pub stall_limit: Option<u32>,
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
    /// A research or hypothesis record kept in the store (packet LOOP-2).
    Noted { kind: NoteKind, record: Digest32 },
    /// The memory port answered; `answer` is its answer in the store.
    Memory {
        op: MemoryOp,
        memory: Digest32,
        answer: Digest32,
    },
    /// The memory port was asked and could not answer.
    MemoryFailed { op: MemoryOp, memory: Digest32 },
    /// The readback of reset `reset` matched its facts (packet CTX-1b);
    /// `next_step` is the stated next step's digest in the store.
    Restated { reset: u32, next_step: Digest32 },
    /// A section of a reset's report, recalled uncut (packet CTX-1b).
    ReportRecalled { facts: Digest32, text: Digest32 },
    /// A workspace file read (packet CTX-2): the relative path (read from
    /// the store and checked against the receipt's path digest), the
    /// file's key (recomputed from the path, the plan's commit and the
    /// stored bytes), the bytes' digest, and the lines shown.
    FileRead {
        path: Vec<u8>,
        key: Digest32,
        content: Digest32,
        first: u32,
        last: u32,
    },
    /// A graph walk answered (packet CTX-2).
    GraphWalked {
        entries: u64,
        graph: Digest32,
        answer: Digest32,
    },
    /// A symbol read (packet CODE-4): the path and the in-file name (read
    /// from the store and checked against the receipt's digests and the
    /// reply), the file's key (recomputed from the path, the plan's commit
    /// and the stored file bytes), the symbol's bytes' digest (recomputed
    /// from the span of those bytes), the code graph and the span.
    SymbolRead {
        path: Vec<u8>,
        name: Vec<u8>,
        key: Digest32,
        content: Digest32,
        graph: Digest32,
        start: u32,
        end: u32,
    },
    /// A seam walk answered (packet CODE-4): the symbol, the code graph,
    /// the answer's digest (the text is rebuilt from the stored seam list)
    /// and the counts.
    SeamWalked {
        path: Vec<u8>,
        name: Vec<u8>,
        graph: Digest32,
        answer: Digest32,
        seams: u32,
        listed: u32,
    },
    /// The model yielded user turn `user_turn` (packet HAR-TURN); `reply`
    /// is the stated reply's digest in the store.
    Yielded {
        user_turn: u32,
        reply: Digest32,
        next: YieldNext,
    },
    /// The library answered a query (packet LIB-PORT): the library, the
    /// query's digest (its bytes are in the store and are the reply's),
    /// the answer in the store, and the counts.
    LibraryQueried {
        library: Digest32,
        query: Digest32,
        raw: Digest32,
        answer: Digest32,
        hits: u32,
        shown: u32,
    },
    /// The library gave no usable answer (packet LIB-PORT).
    LibraryFailed {
        library: Digest32,
        query: Digest32,
        fault: LibraryFault,
    },
    /// The proposal of redesign `number` was sent (packet COORD-1);
    /// `message` is the digest of the bus message, in the store.
    Proposed { number: u32, message: Digest32 },
}

/// The three ways a call is reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallClass {
    /// Did what was asked: exited 0, a tool returned, a finish accepted, a
    /// recall served.
    Ran,
    /// An executor was asked and the call failed: a non-zero exit, a
    /// signal, a timeout, the output limit, a tool error, or the executor
    /// could not make it. Also a memory, library or turn source that gave
    /// no usable answer.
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
            CallOutcome::ExecutorFailed
            | CallOutcome::MemoryFailed { .. }
            | CallOutcome::LibraryFailed { .. }
            | CallOutcome::Yielded {
                next: YieldNext::SourceFailed,
                ..
            } => CallClass::Failed,
            CallOutcome::Refused(_) | CallOutcome::Gated(_) | CallOutcome::FinishRefused { .. } => {
                CallClass::Refused
            }
            CallOutcome::Finished { .. }
            | CallOutcome::Proposed { .. }
            | CallOutcome::Recalled { .. }
            | CallOutcome::Noted { .. }
            | CallOutcome::Memory { .. }
            | CallOutcome::Restated { .. }
            | CallOutcome::ReportRecalled { .. }
            | CallOutcome::FileRead { .. }
            | CallOutcome::GraphWalked { .. }
            | CallOutcome::SymbolRead { .. }
            | CallOutcome::SeamWalked { .. }
            | CallOutcome::LibraryQueried { .. }
            | CallOutcome::Yielded {
                next: YieldNext::Delivered | YieldNext::Ended,
                ..
            } => CallClass::Ran,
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
    /// The name of the plan's `finish` tool; empty for a plan that declares
    /// none (packet HAR-SUITE-TOOLS, plan version 17), which no tool's name
    /// is, so the facts of such a run need no version of their own.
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
    /// The chain has no `Close` entry: the run was cut off, or (packet
    /// CTX-1b) the facts are of a live run at a reset. `at` is the last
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
    /// The run closed with an outcome other than `finished` or `stalled`, or
    /// `stalled` under a coordination policy with no attempt policy.
    ClosedWithoutFinish { outcome: LoopOutcome, at: At },
    /// The run closed `stalled` (packet LOOP-2): `stalled_total` of its
    /// `attempts` attempts at the gate were stalled, reaching the plan's
    /// `stall_limit`. `at` is the `Close` entry.
    Stalled {
        attempts: u32,
        stalled_total: u32,
        stall_limit: u32,
        at: At,
    },
}

/// The phase rule of the plan (packet LOOP-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasesPolicyFact {
    /// The names of the plan's research and hypothesis tools.
    pub research_tool: Vec<u8>,
    pub hypothesis_tool: Vec<u8>,
    /// The build tools, refused until both records are held.
    pub build_tools: Vec<Vec<u8>>,
}

/// The memory the plan names (packet LOOP-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPolicyFact {
    pub name: Vec<u8>,
    pub recall_limit: u32,
    pub commit_tool: Vec<u8>,
    pub recall_tool: Vec<u8>,
}

/// What the plan's run policy asks (packet LOOP-2), read from the plan the
/// `Open` entry names. A plan that asks nothing has `hooks` false and every
/// option `None`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyFact {
    pub hooks: bool,
    pub phases: Option<PhasesPolicyFact>,
    pub stall_limit: Option<u32>,
    pub memory: Option<MemoryPolicyFact>,
    /// Packet CTX-1b.
    pub reset: Option<ResetPolicyFact>,
    /// Packet HAR-TURN.
    pub turns: Option<TurnsPolicyFact>,
    /// The `Open` entry.
    pub at: At,
}

/// The reset rule of the plan (packet CTX-1b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResetPolicyFact {
    /// The trigger the run resets at: the governor's under an acting plan.
    pub trigger_permille: u16,
    pub budget_permille: u16,
    pub readback_limit: u32,
    pub restate_tool: Vec<u8>,
    pub report_recall_tool: Option<Vec<u8>>,
}

/// One reset of the context window (packet CTX-1b): the entry's fields,
/// and what became of its readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResetFact {
    pub number: u32,
    pub turn: u32,
    /// Digest of the facts the report was rendered from, in the store.
    pub facts: Digest32,
    /// Digest of the rendered report, in the store, and its length in bytes.
    pub text: Digest32,
    pub text_len: u64,
    /// The report's budget, in tokens and in bytes.
    pub budget_tokens: u64,
    pub budget_bytes: u64,
    /// Sections the rendering cut.
    pub cuts: u32,
    /// The history messages the reset dropped, `dropped_first..=dropped_last`,
    /// and the digest of their encoded span in the store.
    pub dropped_first: u32,
    pub dropped_last: u32,
    pub dropped: Digest32,
    pub memory: ResetMemory,
    /// Wrong readbacks of this reset so far.
    pub wrong: u32,
    /// The turn receipt that holds its correct readback; `None` while due.
    pub restated: Option<At>,
    /// The `Reset` entry.
    pub at: At,
}

/// A research or hypothesis record the run holds (packet LOOP-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoteFact {
    pub kind: NoteKind,
    /// 1 for the run's first record of this kind.
    pub number: u32,
    pub turn: u32,
    pub call: u32,
    /// The record's digest in the store.
    pub record: Digest32,
    /// The three fields, in `note_fields` order (`finding`, `question`,
    /// `source`; or `claim`, `refuted_if`, `test`), read from the store and
    /// checked against the reply's arguments.
    pub fields: [Vec<u8>; 3],
    /// The turn receipt.
    pub at: At,
}

/// Which records a phased run still lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissingPhase {
    pub research: bool,
    pub hypothesis: bool,
}

/// The phase records of the run (packet LOOP-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasesFact {
    pub research: Vec<NoteFact>,
    pub hypotheses: Vec<NoteFact>,
    /// Under a phased plan, the record kinds the run does not hold yet (a
    /// build tool is refused until both are held); `None` when the plan has
    /// no phases or both are held.
    pub missing: Option<MissingPhase>,
}

/// One attempt at the gate (packet LOOP-2, an `Attempt` entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptFact {
    /// From 1.
    pub number: u32,
    pub turn: u32,
    pub call: u32,
    /// SHA-256 of the verifier's name.
    pub gate: Digest32,
    /// The approach digest, recomputed from the record when the attempt's
    /// turn has a receipt (see the module documentation).
    pub approach: Digest32,
    /// The attempt this one answers; 0 for none.
    pub answers: u32,
    /// The stated cause of the answered attempt's failure, and what this
    /// attempt changes: digests and the stored text.
    pub cause: Digest32,
    pub cause_text: Vec<u8>,
    pub changes: Digest32,
    pub changes_text: Vec<u8>,
    /// The verifier's result.
    pub result: GateResult,
    pub moved: bool,
    pub stalled: bool,
    pub stalled_total: u32,
    /// The gate table row (its `attempt`) of the same finish call; `None`
    /// when the attempt's turn has no receipt (a cut-off run).
    pub gate_row: Option<u32>,
    /// The `Attempt` entry.
    pub at: At,
}

impl AttemptFact {
    pub fn verdict(&self) -> GateVerdict {
        match self.result {
            GateResult::Passed(_) => GateVerdict::Pass,
            GateResult::Failed(_) => GateVerdict::Fail,
        }
    }
}

/// One memory call (packet LOOP-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryFact {
    pub op: MemoryOp,
    pub turn: u32,
    pub call: u32,
    /// The summary committed or the query asked, from the reply (its
    /// argument digest is the receipt's).
    pub text: Vec<u8>,
    /// The memory port's identity.
    pub memory: Digest32,
    /// The answer's digest and the answer read from the store; `None` when
    /// the port could not answer (a failure: its words are not in the
    /// chain).
    pub answer: Option<(Digest32, MemoryAnswer)>,
    /// The turn receipt.
    pub at: At,
}

/// The request id the server gave for one model attempt (packet LOOP-2, a
/// `Served` entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedFact {
    pub turn: u32,
    pub attempt: u32,
    pub request_id: u64,
    pub at: At,
}

/// A latency: the difference of two recorded clock readings of one turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatencyFact {
    pub turn: u32,
    /// The model attempt (from 1) or the call index (from 0).
    pub index: u32,
    pub millis: u64,
    /// The starting and the ending reading.
    pub from: At,
    pub to: At,
}

/// What the hook readings prove (packet LOOP-2; empty unless the plan asks
/// for hooks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HooksFact {
    pub served: Vec<ServedFact>,
    /// Per model attempt: `AfterModel(a)` less `TurnStart` (a = 1) or
    /// `AfterWait(a - 1)`.
    pub model: Vec<LatencyFact>,
    /// Per call: `AfterTool(i)` less `BeforeCall(i)`.
    pub tools: Vec<LatencyFact>,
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
    /// Packet LOOP-2 (facts version 2); empty for a plan that asks nothing.
    pub policy: PolicyFact,
    pub phases: PhasesFact,
    pub attempts: Vec<AttemptFact>,
    pub memory: Vec<MemoryFact>,
    pub hooks: HooksFact,
    /// Packet CTX-1b (facts version 3): every reset, in order.
    pub resets: Vec<ResetFact>,
    /// Packet CTX-3 (facts version 4): the run's slice.
    pub slice: Option<SliceFact>,
    /// Packet HAR-TURN (facts version 5): every user turn received, in
    /// order; empty under a plan with no turn policy.
    pub user_turns: Vec<UserTurnFact>,
    /// Packet HAR-YIELD (facts version 6): every text yield, in order;
    /// empty under a plan without text yields.
    pub text_yields: Vec<TextYieldFact>,
    /// Packet GOV-ACT: what the worker answered each user turn it yielded,
    /// in order. Not in the encoding, which names each by its digest (the
    /// yield call's or the text yield's). A lean report states them: a later
    /// turn asks for what an earlier one promised, and the reset dropped it.
    pub answers: Vec<AnswerFact>,
}

// ------------------------------------------------------- reading the folder

fn read_file(path: &Path) -> Result<Vec<u8>, OmError> {
    crate::files::read(path).map_err(|e| {
        refuse(
            "cannot read a run folder file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })
}

fn hex_digest(text: &[u8], path: &Path) -> Result<Digest32, OmError> {
    let bad = || {
        refuse(
            "a head file does not hold one SHA-256 in lowercase hex",
            format!("path={}", path.display()),
        )
    };
    let text = std::str::from_utf8(text).map_err(|_| bad())?.trim();
    om_ir::digest::unhex(text).map(Digest32).ok_or_else(bad)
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
/// nothing. No path enters the facts. The record is read, not replayed: see
/// [`facts`] for what that leaves open.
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

/// The bytes of a call an executor was asked to make, rebuilt from the
/// reply and checked against the receipt's argument digest.
fn command_bytes(
    plan: &LoopPlan,
    call: &crate::ir::harness_loop::NativeCall,
    record: &CallRecord,
    dispatch: &Dispatch,
    approved_plan: Option<&[u8]>,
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
        (
            ToolTarget::Tool(tool) | ToolTarget::Work { tool, .. } | ToolTarget::RunPlan { tool },
            Dispatch::Tool { tool: sent, .. },
        ) => {
            let owned;
            let forward: &[u8] = match &decl.target {
                ToolTarget::Work { form, .. } => {
                    owned = form
                        .call_bytes(values)
                        .map_err(|e| place(&format!("a work call that ran is not one: {e}")))?;
                    &owned
                }
                ToolTarget::RunPlan { .. } => approved_plan
                    .ok_or_else(|| place("a run_plan call ran with no approved plan waiting"))?,
                _ => forward,
            };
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
                forward: forward.to_vec(),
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

/// The outcome of a disposition. A file read's path is read from the
/// store by the caller and handed in as `path` (packet CTX-2); so are a
/// symbol call's path and `name` (packet CODE-4).
fn outcome_of(d: &Disposition, path: Vec<u8>, name: Vec<u8>) -> CallOutcome {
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
        Disposition::Noted { kind, record } => CallOutcome::Noted {
            kind: *kind,
            record: *record,
        },
        Disposition::Memory { op, memory, answer } => CallOutcome::Memory {
            op: *op,
            memory: *memory,
            answer: *answer,
        },
        Disposition::MemoryFailed { op, memory } => CallOutcome::MemoryFailed {
            op: *op,
            memory: *memory,
        },
        Disposition::Restated { reset, next_step } => CallOutcome::Restated {
            reset: *reset,
            next_step: *next_step,
        },
        Disposition::ReportRecalled { facts, text } => CallOutcome::ReportRecalled {
            facts: *facts,
            text: *text,
        },
        Disposition::FileRead {
            key,
            content,
            first,
            last,
            ..
        } => CallOutcome::FileRead {
            path,
            key: *key,
            content: *content,
            first: *first,
            last: *last,
        },
        Disposition::GraphWalked {
            entries,
            graph,
            answer,
        } => CallOutcome::GraphWalked {
            entries: *entries,
            graph: *graph,
            answer: *answer,
        },
        Disposition::Yielded {
            user_turn,
            reply,
            next,
        } => CallOutcome::Yielded {
            user_turn: *user_turn,
            reply: *reply,
            next: *next,
        },
        Disposition::SymbolRead {
            key,
            content,
            graph,
            start,
            end,
            ..
        } => CallOutcome::SymbolRead {
            path,
            name,
            key: *key,
            content: *content,
            graph: *graph,
            start: *start,
            end: *end,
        },
        Disposition::SeamWalked {
            graph,
            answer,
            seams,
            listed,
            ..
        } => CallOutcome::SeamWalked {
            path,
            name,
            graph: *graph,
            answer: *answer,
            seams: *seams,
            listed: *listed,
        },
        Disposition::LibraryQueried {
            library,
            query,
            raw,
            answer,
            hits,
            shown,
        } => CallOutcome::LibraryQueried {
            library: *library,
            query: *query,
            raw: *raw,
            answer: *answer,
            hits: *hits,
            shown: *shown,
        },
        Disposition::LibraryFailed {
            library,
            query,
            fault,
        } => CallOutcome::LibraryFailed {
            library: *library,
            query: *query,
            fault: *fault,
        },
        Disposition::Proposed { number, message } => CallOutcome::Proposed {
            number: *number,
            message: *message,
        },
    }
}

/// Packet CODE-4: for a symbol read or a seam walk, its path and in-file
/// name, read from the store. Checked without the code graph, from the
/// plan, the reply and the store: the tool, the graph's digest, the
/// stored names against the reply's, the loop's own refusals found again,
/// the file's key and the symbol's bytes recomputed from the stored file
/// bytes and the span, and the walk's text rebuilt from its stored seam
/// list. What only the code graph can say (that the name has that span,
/// those digests and those seams) is reported as recorded. Any other
/// disposition: no names.
fn code_call_names<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    native: &NativeCall,
    d: &Disposition,
    store: &S,
    at: &At,
) -> Result<(Vec<u8>, Vec<u8>), OmError> {
    let place = |what: &str| refuse(what, format!("entry={}", at.seq));
    let policy = &plan.parts().policy;
    let offered = |read: bool| {
        plan.parts().tools.iter().any(|t| {
            t.offer.name == native.call.name
                && if read {
                    matches!(t.target, ToolTarget::SymbolRead)
                } else {
                    matches!(t.target, ToolTarget::SeamWalk)
                }
        })
    };
    let (is_read, is_walk) = (offered(true), offered(false));
    let graph_ok = |g: &Digest32| policy.code.as_ref().is_some_and(|c| c.graph == *g);
    let stored = |digest: &Digest32, what: &str| -> Result<Vec<u8>, OmError> {
        let bytes = load(store, digest, what, at)?;
        if sha256(&bytes) != *digest {
            return Err(place(
                "the store's bytes of a symbol call are not the bytes their digest names",
            ));
        }
        Ok(bytes)
    };
    let in_slice = |path: &[u8], name: &[u8]| {
        policy
            .slice
            .as_ref()
            .is_none_or(|sl| sl.symbol_role(path, name).is_some())
    };
    let names = |path: &Digest32, name: &Digest32| -> Result<(Vec<u8>, Vec<u8>), OmError> {
        let p = stored(path, "symbol path")?;
        let n = stored(name, "symbol name")?;
        if text_value(native, b"path") != Some(p.as_slice())
            || text_value(native, b"name") != Some(n.as_slice())
        {
            return Err(place(
                "a symbol call's stored path or name is not the reply's",
            ));
        }
        if workspace::scope_check_symbol(&p, policy).is_err() || !in_slice(&p, &n) {
            return Err(place(
                "a symbol call answered although the loop refuses its path or its symbol",
            ));
        }
        Ok((p, n))
    };
    match d {
        Disposition::SymbolRead {
            path,
            name,
            key,
            file,
            content,
            graph,
            start,
            end,
            surface: _,
            body: _,
        } => {
            let Some(ws) = &policy.workspace else {
                return Err(place("a symbol read under a plan that names no workspace"));
            };
            if !is_read || !graph_ok(graph) {
                return Err(place(
                    "a symbol read by a tool that is not the plan's symbol read tool, or of a graph that is not the plan's",
                ));
            }
            let (p, n) = names(path, name)?;
            let bytes = stored(file, "symbol file bytes")?;
            if workspace::file_key(&p, &ws.commit, &bytes) != *key {
                return Err(place(
                    "a symbol read's key is not the key of its path, the plan's commit and its file bytes",
                ));
            }
            let cut = bytes
                .get(*start as usize..*end as usize)
                .filter(|c| std::str::from_utf8(c).is_ok());
            if end.saturating_sub(*start) > MAX_SYMBOL_READ_BYTES
                || cut.map(sha256) != Some(*content)
            {
                return Err(place(
                    "a symbol read's content is not the text of its span of its file bytes, within the limit",
                ));
            }
            Ok((p, n))
        }
        Disposition::SeamWalked {
            path,
            name,
            graph,
            list,
            answer,
            seams,
            listed,
        } => {
            let max = policy.code.as_ref().map_or(0, |c| c.max_seams);
            if !is_walk || !graph_ok(graph) {
                return Err(place(
                    "a seam walk by a tool that is not the plan's seam walk tool, or of a graph that is not the plan's",
                ));
            }
            let (p, n) = names(path, name)?;
            let decoded = code::decode_seams(&stored(list, "seam list")?)
                .map_err(|e| refuse("a seam walk's stored list is not a seam list", e))?;
            let excluded = |q: &[u8]| {
                policy
                    .workspace
                    .as_ref()
                    .is_some_and(|w| w.exclusions.iter().any(|e| e.matches(q)))
            };
            if decoded.len() as u64 != u64::from(*listed)
                || listed > seams
                || *listed > max
                || decoded.iter().any(|s| excluded(&s.path))
            {
                return Err(place(
                    "a seam walk's list is not as long as its receipt says, is over the plan's bound, or names an excluded path",
                ));
            }
            let text = stored(answer, "seam walk answer")?;
            if shown::seams_text(&p, &n, graph, *seams, &decoded).as_bytes() != text.as_slice() {
                return Err(place(
                    "a seam walk's answer is not the text of its stored seam list",
                ));
            }
            Ok((p, n))
        }
        Disposition::Refused(CallRefusal::CodeRefused { fault, graph }) => {
            if !(is_read || is_walk) || !graph_ok(graph) {
                return Err(place(
                    "a code refusal of a tool that is not one of the plan's symbol tools, or of a graph that is not the plan's",
                ));
            }
            let path = text_value(native, b"path").unwrap_or_default();
            let name = text_value(native, b"name").unwrap_or_default();
            if workspace::scope_check_symbol(path, policy).is_err() {
                return Err(place(
                    "a code refusal of a call the loop would have refused by its path",
                ));
            }
            if in_slice(path, name) == matches!(fault, CodeFault::OutOfSlice) {
                return Err(place(
                    "a code refusal names the slice wrongly: out of slice for a symbol in it, or another fault for one outside it",
                ));
            }
            let read_only = match fault {
                CodeFault::NoSuchFile
                | CodeFault::FileLevelOnly
                | CodeFault::NoSuchSymbol
                | CodeFault::OutOfSlice => false,
                CodeFault::Ambiguous { .. } | CodeFault::TooLarge { .. } => true,
                CodeFault::Stale { key, content } => {
                    let Some(ws) = &policy.workspace else {
                        return Err(place(
                            "a stale symbol read under a plan that names no workspace",
                        ));
                    };
                    let bytes = stored(content, "stale file bytes")?;
                    if std::str::from_utf8(&bytes).is_err()
                        || workspace::file_key(path, &ws.commit, &bytes) != *key
                    {
                        return Err(place(
                            "a stale symbol read's key is not the key of its path, the plan's commit and its stored text",
                        ));
                    }
                    true
                }
                CodeFault::File(PathFault::NotText { content }) => {
                    if std::str::from_utf8(&stored(content, "file bytes")?).is_ok() {
                        return Err(place(
                            "a symbol read refused as not text although its stored bytes are text",
                        ));
                    }
                    true
                }
                CodeFault::File(f) => {
                    if !f.from_workspace() {
                        return Err(place(
                            "a symbol read's file fault is not one the workspace gives",
                        ));
                    }
                    true
                }
            };
            if read_only && !is_read {
                return Err(place(
                    "a seam walk refused for a fault only a symbol read has",
                ));
            }
            Ok((Vec::new(), Vec::new()))
        }
        Disposition::Refused(_)
        | Disposition::Gated { .. }
        | Disposition::Ran { .. }
        | Disposition::ExecutorFailed { .. }
        | Disposition::Finished { .. }
        | Disposition::FinishRefused { .. }
        | Disposition::Recalled { .. }
        | Disposition::Noted { .. }
        | Disposition::Memory { .. }
        | Disposition::MemoryFailed { .. }
        | Disposition::LibraryQueried { .. }
        | Disposition::LibraryFailed { .. }
        | Disposition::Proposed { .. }
        | Disposition::Restated { .. }
        | Disposition::ReportRecalled { .. }
        | Disposition::FileRead { .. }
        | Disposition::GraphWalked { .. }
        | Disposition::Yielded { .. } => Ok((Vec::new(), Vec::new())),
    }
}

/// Packet CTX-2: for a file read, its path, read from the store; the
/// path's digest, the key (from the path, the plan's commit and the stored
/// bytes) and the lines shown (from the reply's `first` and `last`) are
/// checked. A refusal the loop found in the bytes the workspace returned
/// is found again in the stored bytes. Any other disposition: no path.
/// The refusals the workspace itself answered cannot be checked without
/// the workspace, and are reported as recorded.
fn file_read_path<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    native: &NativeCall,
    d: &Disposition,
    store: &S,
    at: &At,
) -> Result<Vec<u8>, OmError> {
    let place = |what: &str| refuse(what, format!("entry={}", at.seq));
    let is_read = plan
        .parts()
        .tools
        .iter()
        .any(|t| matches!(t.target, ToolTarget::FileRead) && t.offer.name == native.call.name);
    // As the loop reads them: a line past u32 is u32::MAX, past any file.
    let line = |name: &[u8]| int_value(native, name).map(|v| u32::try_from(v).unwrap_or(u32::MAX));
    let stored = |content: &Digest32| -> Result<Vec<u8>, OmError> {
        let bytes = load(store, content, "file bytes", at)?;
        if sha256(&bytes) != *content {
            return Err(place(
                "the store's file bytes are not the bytes their digest names",
            ));
        }
        Ok(bytes)
    };
    match d {
        Disposition::FileRead {
            path,
            key,
            content,
            first,
            last,
        } => {
            let Some(ws) = &plan.parts().policy.workspace else {
                return Err(place("a file read under a plan that names no workspace"));
            };
            if !is_read {
                return Err(place(
                    "a file read by a tool that is not the plan's file read tool",
                ));
            }
            let path_bytes = load(store, path, "file path", at)?;
            if sha256(&path_bytes) != *path
                || text_value(native, b"path") != Some(path_bytes.as_slice())
            {
                return Err(place("a file read's stored path is not the reply's path"));
            }
            let bytes = stored(content)?;
            if workspace::file_key(&path_bytes, &ws.commit, &bytes) != *key {
                return Err(place(
                    "a file read's key is not the key of its path, the plan's commit and its bytes",
                ));
            }
            match workspace::lines_shown(&bytes, *content, line(b"first"), line(b"last")) {
                Ok((a, b, _)) if a == *first && b == *last => {}
                Ok(_) | Err(_) => {
                    return Err(place(
                        "a file read's lines shown are not the lines its reply asks of its bytes",
                    ))
                }
            }
            Ok(path_bytes)
        }
        Disposition::Refused(CallRefusal::PathRefused(
            fault @ (PathFault::NotText { content } | PathFault::LineRange { content, .. }),
        )) => {
            if !is_read {
                return Err(place(
                    "a path refusal of a tool that is not the plan's file read tool",
                ));
            }
            let bytes = stored(content)?;
            if workspace::lines_shown(&bytes, *content, line(b"first"), line(b"last"))
                != Err(*fault)
            {
                return Err(place(
                    "a file read refused in its bytes is not refused that way again from the stored bytes",
                ));
            }
            Ok(Vec::new())
        }
        Disposition::Refused(CallRefusal::PathRefused(
            fault @ (PathFault::Absolute
            | PathFault::DotDot
            | PathFault::NotCanonical
            | PathFault::Excluded
            | PathFault::OutOfSlice),
        )) => {
            let path = text_value(native, b"path").unwrap_or_default();
            // Packet CODE-4: a symbol tool refuses a path by the same rule
            // without the slice's file rules, which it asks by symbol.
            let is_symbol = plan.parts().tools.iter().any(|t| {
                matches!(t.target, ToolTarget::SymbolRead | ToolTarget::SeamWalk)
                    && t.offer.name == native.call.name
            });
            let again = if is_symbol {
                workspace::scope_check_symbol(path, &plan.parts().policy)
            } else {
                workspace::scope_check(path, &plan.parts().policy)
            };
            if !(is_read || is_symbol) || again != Err(*fault) {
                return Err(place(
                    "a path refusal the loop makes before the workspace is not the refusal of the reply's path",
                ));
            }
            Ok(Vec::new())
        }
        Disposition::Refused(CallRefusal::PathRefused(
            PathFault::Escapes
            | PathFault::NotAFile
            | PathFault::Missing
            | PathFault::TooLarge
            | PathFault::Unreadable
            | PathFault::SymlinkComponent,
        )) => {
            let path = text_value(native, b"path").unwrap_or_default();
            if !is_read || workspace::scope_check(path, &plan.parts().policy).is_err() {
                return Err(place(
                    "a workspace refusal of a call the loop would have refused before the workspace",
                ));
            }
            Ok(Vec::new())
        }
        Disposition::Refused(_)
        | Disposition::Gated { .. }
        | Disposition::Ran { .. }
        | Disposition::ExecutorFailed { .. }
        | Disposition::Finished { .. }
        | Disposition::FinishRefused { .. }
        | Disposition::Recalled { .. }
        | Disposition::Noted { .. }
        | Disposition::Memory { .. }
        | Disposition::MemoryFailed { .. }
        | Disposition::LibraryQueried { .. }
        | Disposition::LibraryFailed { .. }
        | Disposition::Proposed { .. }
        | Disposition::Restated { .. }
        | Disposition::ReportRecalled { .. }
        | Disposition::GraphWalked { .. }
        | Disposition::SymbolRead { .. }
        | Disposition::SeamWalked { .. }
        | Disposition::Yielded { .. } => Ok(Vec::new()),
    }
}

/// The string argument `name` of a parsed call, or `None`.
pub(crate) fn text_value<'v>(call: &'v NativeCall, name: &[u8]) -> Option<&'v [u8]> {
    match &call.args {
        CallArgs::Parsed { values, .. } => values.iter().find_map(|(n, v)| match v {
            ArgValue::Str(s) if n.as_slice() == name => Some(s.as_slice()),
            ArgValue::Str(_)
            | ArgValue::Int(_)
            | ArgValue::Bool(_)
            | ArgValue::Null
            | ArgValue::Other(_)
            | ArgValue::Num(_)
            | ArgValue::List(_)
            | ArgValue::Map(_) => None,
        }),
        CallArgs::Malformed(_) => None,
    }
}

/// The integer argument `name` of a parsed call, or `None`.
fn int_value(call: &NativeCall, name: &[u8]) -> Option<i64> {
    match &call.args {
        CallArgs::Parsed { values, .. } => values.iter().find_map(|(n, v)| match v {
            ArgValue::Int(i) if n.as_slice() == name => Some(*i),
            ArgValue::Int(_)
            | ArgValue::Str(_)
            | ArgValue::Bool(_)
            | ArgValue::Null
            | ArgValue::Other(_)
            | ArgValue::Num(_)
            | ArgValue::List(_)
            | ArgValue::Map(_) => None,
        }),
        CallArgs::Malformed(_) => None,
    }
}

/// The finish claim of a finish call as the loop reads it: the `summary`
/// string, or the empty claim when it is absent.
fn finish_summary(call: &NativeCall) -> Vec<u8> {
    text_value(call, b"summary").map_or_else(Vec::new, <[u8]>::to_vec)
}

/// What the walk of a chain keeps of the redesigns and the bus (packet
/// COORD-1), as the loop keeps it.
#[derive(Default)]
struct CoordWalk {
    redesigns: u32,
    due: Option<CoordDue>,
    /// `stalled_total` when the stall allowance last began.
    stall_base: u32,
    /// Same-approach refusals since the last answered redesign.
    same_refusals: u32,
    /// Each proposal sent: the SHA-256 of its approach and its message.
    proposals: Vec<(Digest32, Digest32)>,
    /// Up messages sent and down messages taken in.
    sent: u32,
    taken: u32,
    /// The failed calls since the last attempt that moved.
    failed_calls: Vec<CallAt>,
    /// The first order taken in while no redesign was in progress, whose
    /// `Redesign` entry is due.
    order_pending: Option<Digest32>,
    /// An open pause, with the verdict taken in so far.
    pause: Option<Option<Verdict>>,
    /// The proposal whose pause ended in silence under the own rule.
    settled_by_silence: Option<Digest32>,
    /// The proposal a turn sent, whose `Outbox` entry is due next.
    outbox_due: Option<(Digest32, u32)>,
    /// The last reading: its turn and point.
    last_point: Option<(u32, InputPoint)>,
    /// A stop was taken; a pause ended in silence under the close rule.
    halted: bool,
    silence_closed: bool,
    /// PLAN-1 state derived from the chain.
    pending_plan: Option<Vec<u8>>,
    approved_plan: Option<Vec<u8>>,
    last_plan_passed: bool,
    proposed_plans: Vec<(Digest32, Digest32)>,
    plan_prior_due: Option<PlanPrior>,
}

impl CoordWalk {
    fn plan_facts(&self) -> PlanFacts {
        PlanFacts {
            approved_waiting: self.approved_plan.is_some(),
            last_passed: self.last_plan_passed,
            proposal_waiting: self.due.as_ref().is_some_and(|d| d.sent.is_some()),
        }
    }
}

/// A redesign in progress, in the walk.
struct CoordDue {
    number: u32,
    trigger: Trigger,
    /// The first call (turn, index) it closes.
    start: (u32, u32),
    /// The research and hypothesis records held at that call.
    marks: Option<(usize, usize)>,
    /// Its proposal's message, once sent.
    sent: Option<Digest32>,
}

/// One call, as `check_coord_call` reads it.
struct CoordCall<'c> {
    policy: Option<&'c CoordPolicy>,
    plan: &'c LoopPlan,
    run_id: Digest32,
    native: &'c NativeCall,
    record: &'c CallRecord,
    at: &'c At,
    turn: u32,
    index: u32,
    research: &'c [NoteFact],
    hypotheses: &'c [NoteFact],
    attempts: &'c [AttemptFact],
    memory: &'c [MemoryFact],
}

/// Checks one call against the redesign in progress (packet COORD-1): the
/// redesign-due refusal of what it closes, the propose tool's answers and
/// the proposal itself, rebuilt from the chain and compared byte for byte
/// with the message in the store.
fn check_coord_call<S: DeliverableStore + ?Sized>(
    co: &mut CoordWalk,
    c: CoordCall<'_>,
    store: &S,
) -> Result<(), OmError> {
    let (turn, index) = (c.turn, c.index);
    let place = |what: &str| {
        refuse(
            what,
            format!("entry={}, turn={turn}, call={index}", c.at.seq),
        )
    };
    let disposition = &c.record.disposition;
    let Some(cp) = c.policy else {
        if matches!(
            disposition,
            Disposition::Proposed { .. }
                | Disposition::Refused(
                    CallRefusal::RedesignDue { .. }
                        | CallRefusal::SameProposal { .. }
                        | CallRefusal::ProposalNotDue
                        | CallRefusal::NotGranted
                )
        ) {
            return Err(place(
                "a redesign refusal or a proposal under a plan with no coordination policy",
            ));
        }
        return Ok(());
    };
    let decl = c.plan.tool(&c.native.call.name).map(|(_, d)| d);
    let is_propose = decl.is_some_and(|d| matches!(d.target, ToolTarget::Propose));
    let closed = decl.is_some_and(|d| {
        matches!(
            d.target,
            ToolTarget::Finish
                | ToolTarget::Yield
                | ToolTarget::Process(_)
                | ToolTarget::Tool(_)
                | ToolTarget::Work { .. }
                | ToolTarget::MemoryCommit
        )
    });
    // An attempt that moved clears the failed calls, its own call with
    // them, as the loop does when it records the attempt.
    let moved_here = c
        .attempts
        .iter()
        .any(|a| a.turn == turn && a.call == index && a.moved);
    if moved_here {
        co.failed_calls.clear();
    }
    let (research_len, hypotheses_len) = (c.research.len(), c.hypotheses.len());
    let due = co.due.as_mut().filter(|d| (turn, index) >= d.start);
    let due = due.map(|d| {
        let marks = *d.marks.get_or_insert((research_len, hypotheses_len));
        (d.number, marks, d.sent, d.trigger)
    });
    let plan_first = c.plan.parts().policy.plan_first;
    if plan_first.is_some() {
        let facts = co.plan_facts();
        let work_class = match (decl.map(|d| &d.target), &c.native.args) {
            (
                Some(ToolTarget::Work {
                    form: WorkForm::Sent,
                    ..
                }),
                CallArgs::Parsed { values, .. },
            ) => WorkPlan::from_args(values)
                .ok()
                .and_then(|wp| wp.check().ok()),
            _ => None,
        };
        let open = decl.is_none_or(|d| plan_gate(facts, &d.target, work_class));
        match disposition {
            Disposition::Refused(CallRefusal::NotGranted) => {
                if open {
                    return Err(place(
                        "a not-granted refusal of a tool open under plan_gate",
                    ));
                }
            }
            Disposition::Refused(CallRefusal::RedesignDue { .. }) => {
                return Err(place(
                    "a redesign-due refusal under plan_first (must be NotGranted)",
                ));
            }
            Disposition::Refused(_) => {}
            _ if !open => {
                return Err(place(
                    "a call closed by plan_gate was not refused NotGranted",
                ));
            }
            _ => {}
        }
        if decl.is_some_and(|d| matches!(d.target, ToolTarget::RunPlan { .. }))
            && !matches!(disposition, Disposition::Refused(_))
        {
            co.approved_plan = None;
            let passed = matches!(
                disposition,
                Disposition::Ran {
                    ended: Ended::ToolReturned,
                    ..
                }
            );
            co.last_plan_passed = passed;
            co.plan_prior_due = Some(if passed {
                PlanPrior::Passed
            } else {
                PlanPrior::Failed
            });
        }
    } else {
        match disposition {
            Disposition::Refused(CallRefusal::NotGranted) => {
                return Err(place(
                    "a not-granted refusal under a plan without plan_first",
                ));
            }
            Disposition::Refused(CallRefusal::RedesignDue { redesign }) => {
                if !closed || due.map(|d| d.0) != Some(*redesign) {
                    return Err(place(
                        "a redesign-due refusal of a tool a redesign leaves open, or when that redesign was not in progress",
                    ));
                }
            }
            Disposition::Refused(_) => {}
            _ if closed && due.is_some() => {
                return Err(place(
                    "a call the redesign in progress closes was not refused",
                ));
            }
            _ => {}
        }
    }
    if matches!(
        disposition,
        Disposition::Refused(CallRefusal::SameApproach { .. })
    ) && due.is_none()
    {
        co.same_refusals += 1;
    }
    if !is_propose {
        if matches!(
            disposition,
            Disposition::Proposed { .. }
                | Disposition::Refused(
                    CallRefusal::SameProposal { .. } | CallRefusal::ProposalNotDue
                )
        ) {
            return Err(place(
                "a proposal answer or refusal of a tool that is not the propose tool",
            ));
        }
    } else {
        let open = due.filter(|d| d.2.is_none());
        let phased = c.plan.parts().policy.phases.is_some();
        let approach = text_value(c.native, b"approach");
        match (disposition, open) {
            (
                Disposition::Refused(
                    CallRefusal::NotYetOffered { .. }
                    | CallRefusal::ReadbackDue { .. }
                    | CallRefusal::ArgsMalformed(_)
                    | CallRefusal::Schema { .. }
                    | CallRefusal::NotGranted,
                ),
                _,
            ) => {}
            (Disposition::Refused(CallRefusal::ProposalNotDue), None) => {}
            (_, None) => {
                return Err(place(
                    "a propose call answered other than proposal-not-due while no redesign awaited its proposal",
                ))
            }
            (Disposition::Refused(CallRefusal::PhaseMissing { research, hypothesis }), Some(d)) => {
                let want = (research_len <= d.1 .0, hypotheses_len <= d.1 .1);
                if !phased || want != (*research, *hypothesis) || !(want.0 || want.1) {
                    return Err(place(
                        "a phase refusal of a proposal names other missing records than the redesign held",
                    ));
                }
            }
            (Disposition::Refused(CallRefusal::SameProposal { earlier }), Some(_)) => {
                let sha = approach.map(sha256);
                let plan_sha = if plan_first.is_some() {
                    if let CallArgs::Parsed { values, .. } = &c.native.args {
                        let entries: Vec<_> = values
                            .iter()
                            .filter(|(k, _)| {
                                matches!(k.as_slice(), b"order" | b"scope" | b"solutions")
                            })
                            .cloned()
                            .collect();
                        WorkPlan::from_args(&entries)
                            .ok()
                            .map(|wp| sha256(&wp.encode()))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let ok = co
                    .proposals
                    .iter()
                    .any(|(a, m)| Some(*a) == sha && m == earlier)
                    || co
                        .proposed_plans
                        .iter()
                        .any(|(p, m)| Some(*p) == plan_sha && m == earlier);
                if !ok {
                    return Err(place(
                        "a same-proposal refusal names no earlier proposal with this approach or plan",
                    ));
                }
            }
            (Disposition::Proposed { number, message }, Some(d)) => {
                let research = c.research.get(d.1 .0..).and_then(|r| r.last()).map(|n| n.record);
                let hypothesis = c
                    .hypotheses
                    .get(d.1 .1..)
                    .and_then(|h| h.last())
                    .map(|n| n.record);
                let (Some(why), Some(approach)) = (text_value(c.native, b"why"), approach) else {
                    return Err(place("a proposal whose call states no why or approach"));
                };
                let ask = match (
                    text_value(c.native, b"ask_kind"),
                    text_value(c.native, b"ask_text"),
                ) {
                    (None, None) => None,
                    (Some(word), Some(text)) => Some(Ask {
                        kind: AskKind::from_word(word)
                            .ok_or_else(|| place("a proposal whose ask kind is not a kind"))?,
                        text: text.to_vec(),
                    }),
                    _ => return Err(place("a proposal whose call states half an ask")),
                };
                let approach_sha = sha256(approach);
                if *number != d.0
                    || why.is_empty()
                    || approach.is_empty()
                    || (phased && (research.is_none() || hypothesis.is_none()))
                    || co.proposals.iter().any(|(a, _)| *a == approach_sha)
                {
                    return Err(place(
                        "a proposal sent for another redesign, with an empty why or approach, without the redesign's phase records, or repeating an earlier approach",
                    ));
                }
                let last = |list: Vec<Digest32>| {
                    let skip = list.len().saturating_sub(MAX_PROPOSAL_LIST);
                    list[skip..].to_vec()
                };
                let tried: Vec<(u32, Digest32)> =
                    c.attempts.iter().map(|a| (a.number, a.approach)).collect();
                let tried = tried[tried.len().saturating_sub(MAX_PROPOSAL_LIST)..].to_vec();
                let findings = last(
                    c.attempts
                        .iter()
                        .filter_map(|a| match a.result {
                            GateResult::Failed(f) => Some(f),
                            GateResult::Passed(_) => None,
                        })
                        .collect(),
                );
                let mut known: Vec<Digest32> = c
                    .memory
                    .iter()
                    .filter(|m| m.op == MemoryOp::Commit)
                    .filter_map(|m| match &m.answer {
                        Some((digest, MemoryAnswer::Committed { .. })) => Some(*digest),
                        Some((_, MemoryAnswer::Recalled { .. })) | None => None,
                    })
                    .collect();
                known.extend(c.research.iter().map(|n| n.record));
                known.extend(c.hypotheses.iter().map(|n| n.record));
                let grant = match plan_first {
                    Some(tranche) => {
                        let CallArgs::Parsed { values, .. } = &c.native.args else {
                            return Err(place("a plan-first proposal has unparsed args"));
                        };
                        let entries: Vec<_> = values
                            .iter()
                            .filter(|(k, _)| {
                                matches!(k.as_slice(), b"order" | b"scope" | b"solutions")
                            })
                            .cloned()
                            .collect();
                        let wp = WorkPlan::from_args(&entries)
                            .map_err(|_| place("a plan-first proposal has invalid plan"))?;
                        let plan_bytes = wp.encode();
                        let plan_sha = sha256(&plan_bytes);
                        if co.proposed_plans.iter().any(|(p, _)| *p == plan_sha) {
                            return Err(place("a plan-first proposal repeated an earlier plan"));
                        }
                        Some((plan_sha, PlanGrant { plan: plan_bytes, tranche }))
                    }
                    None => None,
                };
                let expected = BusMessage {
                    agent: cp.agent.clone(),
                    run: c.run_id,
                    seq: co.sent + 1,
                    body: BusBody::Proposal(Box::new(Proposal {
                        goal: sha256(&c.plan.parts().task),
                        number: d.0,
                        trigger: d.3,
                        tried,
                        findings,
                        failed_calls: co.failed_calls.clone(),
                        known: last(known),
                        why: why.to_vec(),
                        approach: approach.to_vec(),
                        research,
                        hypothesis,
                        ask,
                        grant: grant.as_ref().map(|(_, g)| g.clone()),
                    })),
                };
                let stored = load(store, message, "proposal", c.at)?;
                if stored != expected.encode()? {
                    return Err(place(
                        "a proposal in the store is not the one the chain and its call give",
                    ));
                }
                co.sent += 1;
                co.proposals.push((approach_sha, *message));
                if let Some((plan_sha, g)) = grant {
                    co.proposed_plans.push((plan_sha, *message));
                    co.pending_plan = Some(g.plan);
                }
                co.outbox_due = Some((*message, co.sent));
                if let Some(due) = co.due.as_mut() {
                    due.sent = Some(*message);
                }
            }
            (_, Some(_)) => {
                return Err(place(
                    "a propose call answered other than a proposal or one of its refusals",
                ))
            }
        }
    }
    let failed = match disposition {
        _ if moved_here || is_propose => false,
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
        Disposition::Ran { ended, .. } => !matches!(ended, Ended::Exited(0) | Ended::ToolReturned),
        Disposition::Finished { .. }
        | Disposition::Recalled { .. }
        | Disposition::Noted { .. }
        | Disposition::Memory { .. }
        | Disposition::LibraryQueried { .. }
        | Disposition::Proposed { .. }
        | Disposition::Restated { .. }
        | Disposition::ReportRecalled { .. }
        | Disposition::FileRead { .. }
        | Disposition::SymbolRead { .. }
        | Disposition::SeamWalked { .. }
        | Disposition::GraphWalked { .. }
        | Disposition::Yielded { .. } => false,
    };
    if failed {
        if co.failed_calls.len() == MAX_FAILED_CALLS {
            co.failed_calls.remove(0);
        }
        co.failed_calls.push(CallAt { turn, call: index });
    }
    Ok(())
}

/// The name of the plan's tool with this target, if it declares one.
fn tool_named(plan: &LoopPlan, want: fn(&ToolTarget) -> bool) -> Option<Vec<u8>> {
    plan.parts()
        .tools
        .iter()
        .find(|t| want(&t.target))
        .map(|t| t.offer.name.clone())
}

/// The plan's policy as facts. A tool the policy needs and the plan does not
/// declare is refused (the plan check rules it out).
fn policy_fact(plan: &LoopPlan, at: At) -> Result<PolicyFact, OmError> {
    let p = &plan.parts().policy;
    let needed = |want: fn(&ToolTarget) -> bool, what: &str| {
        tool_named(plan, want).ok_or_else(|| {
            refuse(
                "the plan's policy needs a tool the plan does not declare",
                format!("tool={what}"),
            )
        })
    };
    let phases = match &p.phases {
        None => None,
        Some(ph) => Some(PhasesPolicyFact {
            research_tool: needed(|t| matches!(t, ToolTarget::Research), "research")?,
            hypothesis_tool: needed(|t| matches!(t, ToolTarget::Hypothesis), "hypothesis")?,
            build_tools: ph.build_tools.clone(),
        }),
    };
    let memory = match &p.memory {
        None => None,
        Some(m) => Some(MemoryPolicyFact {
            name: m.name.clone(),
            recall_limit: m.recall_limit,
            commit_tool: needed(|t| matches!(t, ToolTarget::MemoryCommit), "memory_commit")?,
            recall_tool: needed(|t| matches!(t, ToolTarget::MemoryRecall), "memory_recall")?,
        }),
    };
    let reset = match &p.reset {
        None => None,
        Some(r) => Some(ResetPolicyFact {
            trigger_permille: r.trigger_permille,
            budget_permille: r.budget_permille,
            readback_limit: r.readback_limit,
            restate_tool: needed(|t| matches!(t, ToolTarget::Restate), "restate")?,
            report_recall_tool: tool_named(plan, |t| matches!(t, ToolTarget::ReportRecall)),
        }),
    };
    let turns = match &p.turns {
        None => None,
        Some(t) => Some(TurnsPolicyFact {
            yield_tool: if t.text_yields {
                Vec::new()
            } else {
                needed(|t| matches!(t, ToolTarget::Yield), "yield")?
            },
            text_yields: t.text_yields,
            listed: match &t.source {
                TurnSource::Listed(list) => Some(list.len() as u32),
                TurnSource::Port { .. } => None,
            },
            port: match &t.source {
                TurnSource::Listed(_) => None,
                TurnSource::Port { name } => Some(name.clone()),
            },
            later_tools: t
                .later_tools
                .iter()
                .map(|l| (l.name.clone(), l.from_turn))
                .collect(),
        }),
    };
    Ok(PolicyFact {
        hooks: p.hooks,
        phases,
        stall_limit: p.attempts.map(|a| a.stall_limit),
        memory,
        reset,
        turns,
        at,
    })
}

/// The latest reading of `point` in `turn`, as `om-telemetry`'s projection
/// keys its readings (one per turn and point; a later one replaces an
/// earlier).
fn reading(
    readings: &[(u32, InputPoint, u64, At)],
    turn: u32,
    point: InputPoint,
) -> Option<(u64, At)> {
    readings
        .iter()
        .rev()
        .find(|r| r.0 == turn && r.1 == point)
        .map(|r| (r.2, r.3))
}

/// The latencies the hook readings prove, by the rule of `om-telemetry`'s
/// projection (`model_latency` and the call row's `latency_millis`): a
/// model attempt `a` of turn `t` is `AfterModel(a)` less `TurnStart` (for
/// the first attempt) or `AfterWait(a - 1)`; a call `i` is `AfterTool(i)`
/// less `BeforeCall(i)`; both readings must be in the chain and the end must
/// not be before the start, or there is no latency (never a stand-in).
fn latencies(readings: &[(u32, InputPoint, u64, At)]) -> (Vec<LatencyFact>, Vec<LatencyFact>) {
    let mut model = Vec::new();
    let mut tools = Vec::new();
    for (turn, point, end, to) in readings {
        let (start, list, index) = match point {
            InputPoint::AfterModel(a) => (
                if *a == 1 {
                    InputPoint::TurnStart
                } else {
                    InputPoint::AfterWait(a - 1)
                },
                &mut model,
                *a,
            ),
            InputPoint::AfterTool(i) => (InputPoint::BeforeCall(*i), &mut tools, *i),
            InputPoint::TurnStart
            | InputPoint::AfterWait(_)
            | InputPoint::BeforeCall(_)
            | InputPoint::BeforeWait(_)
            | InputPoint::BeforeEnd(_)
            | InputPoint::AwaitAnswer(_) => continue,
        };
        if let Some((begin, from)) = reading(readings, *turn, start) {
            if let Some(millis) = end.checked_sub(begin) {
                list.push(LatencyFact {
                    turn: *turn,
                    index,
                    millis,
                    from,
                    to: *to,
                });
            }
        }
    }
    (model, tools)
}

/// The facts of a verified chain. `log` is one this crate handed out (from a
/// run of the loop or [`LoopLog::read_verified`]), so its chain is checked;
/// `plan` must be the plan its `Open` entry names; `store` must hold every
/// reply, summary, finding and span the chain names.
///
/// This reads a record; it does not replay it. The loop is not run again, so
/// nothing here shows that the loop would have written these entries: a
/// record whose chain holds and whose entries [`crate::replay_loop`] refuses
/// (one edited and chained anew, for one) can still give facts. Who needs to
/// know that the record is a run of the loop replays it first.
pub fn facts<S: DeliverableStore + ?Sized>(
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<SitrepFacts, OmError> {
    facts_at(log, plan, store, true)
}

/// The facts the loop renders at a reset (packet CTX-1b): [`facts`]
/// without rebuilding the reports of earlier resets, which the loop made
/// itself. The record is still read and checked entry by entry.
pub(crate) fn facts_for_reset<S: DeliverableStore + ?Sized>(
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
) -> Result<SitrepFacts, OmError> {
    facts_at(log, plan, store, false)
}

/// [`facts`]; `deep` also rebuilds, for each reset, the facts of the chain
/// before it and its rendering, and checks every readback and report
/// recall against them (packet CTX-1b). The rebuild of a prefix is not
/// deep: the outer pass checks each reset once, in order, so the cost is
/// one prefix per reset and not one per reset per reset.
fn facts_at<S: DeliverableStore + ?Sized>(
    log: &LoopLog,
    plan: &LoopPlan,
    store: &S,
    deep: bool,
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
        | EntryKind::Close { .. }
        | EntryKind::Attempt(_)
        | EntryKind::Served { .. }
        | EntryKind::Sealed { .. }
        | EntryKind::Governed { .. }
        | EntryKind::Reset(_)
        | EntryKind::Handed(_)
        | EntryKind::UserTurn(_)
        | EntryKind::TextYield(_)
        | EntryKind::Redesign { .. }
        | EntryKind::Outbox { .. }
        | EntryKind::Inbox { .. } => {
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
    // Packet HAR-SUITE-TOOLS: a plan whose turn policy says so declares no
    // finish tool. Its gate table names none (the empty name, which no tool
    // has) and no call is a finish, whatever the model named.
    let no_finish = parts.policy.turns.as_ref().is_some_and(|t| t.no_finish);
    let finish_name = match parts
        .tools
        .iter()
        .find(|t| matches!(t.target, ToolTarget::Finish))
    {
        Some(t) if !no_finish => t.offer.name.clone(),
        None if no_finish => Vec::new(),
        Some(_) => {
            return Err(refuse(
                "the plan declares a finish tool and says it has none",
                "the plan check rules it out",
            ))
        }
        None => {
            return Err(refuse(
                "the plan has no finish tool",
                "the plan check rules it out",
            ))
        }
    };
    let finish_digest = (!no_finish).then(|| sha256(&finish_name));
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

    // Packet LOOP-2.
    let mut policy = policy_fact(plan, open_at)?;
    let gate = parts.verifier.as_ref().map(|v| sha256(&v.name));
    let mut research: Vec<NoteFact> = Vec::new();
    let mut hypotheses: Vec<NoteFact> = Vec::new();
    let mut attempts: Vec<AttemptFact> = Vec::new();
    // The new memory entries the run had made when each attempt was made.
    let mut learned_at: Vec<u32> = Vec::new();
    let mut new_entries: u32 = 0;
    // The attempt entry waiting for its turn receipt.
    let mut pending: Option<usize> = None;
    // The turn of the attempt that reached the stall limit.
    let mut limit_turn: Option<u32> = None;
    // The name and argument digests of the calls since the last attempt that
    // the loop did not refuse or gate: what an approach digest is made of.
    let mut since: Vec<(Digest32, Digest32)> = Vec::new();
    let mut memory: Vec<MemoryFact> = Vec::new();
    let mut readings: Vec<(u32, InputPoint, u64, At)> = Vec::new();
    let mut served: Vec<ServedFact> = Vec::new();
    let mut previous: Option<&EntryKind> = None;
    // Packet CTX-1b: the resets, and (deep) the facts each was rendered from.
    let mut resets: Vec<ResetFact> = Vec::new();
    let mut reset_facts: Vec<(SitrepFacts, Option<GraphSection>)> = Vec::new();
    // Packet CTX-2: under a graph policy, the handing each reset's
    // `Handed` entry must state (deep), and the reset whose entry is due.
    let graph_policy = parts.policy.graph;
    let shown = Shown::to_the_model(&parts.policy);
    let mut handing_due: Option<(u32, u64, Option<graph::Handing>)> = None;
    // Packet HAR-TURN: the user turns, the turn whose entry waits for the
    // delivered yield of its model turn, the research and hypothesis
    // records held when the current user turn arrived (the phase rule is
    // per user turn), the turn port's identity, and the outcome a yield
    // ended the session with, with its model turn.
    let mut user_turns: Vec<UserTurnFact> = Vec::new();
    let mut answers: Vec<AnswerFact> = Vec::new();
    let mut turn_due: Option<u32> = None;
    let mut phase_mark: (usize, usize) = (0, 0);
    let mut port_id: Option<Digest32> = None;
    let mut session_over: Option<(LoopOutcome, u32)> = None;
    // Packet HAR-YIELD: the text yields, and the one whose model turn's
    // receipt is still to come.
    let mut text_yields: Vec<TextYieldFact> = Vec::new();
    let mut text_yield_due: Option<usize> = None;
    // Packet COORD-1: the coordination policy, the run's id on the bus (the
    // `Open` receipt's digest) and the walk of the redesigns and messages.
    let coord = parts.policy.coord.as_ref();
    let run_id = first.digest();
    let mut co = CoordWalk::default();

    for entry in entries {
        let at = At::of(entry);
        // Packet COORD-1: a proposal's `Outbox` entry directly follows the
        // receipt of the turn that sent it, and a pause ends at the first
        // entry after it that is not an `Inbox` entry.
        let outbox_ok = match co.outbox_due.take() {
            None => false,
            Some((message, seq)) => {
                let fits = matches!(
                    &entry.body().kind,
                    EntryKind::Outbox { message: m, seq: q, .. } if *m == message && *q == seq
                );
                if !fits {
                    return Err(refuse(
                        "a proposal sent in a turn is not directly followed by its outbox entry",
                        format!("entry={}, message={message}, seq={seq}", at.seq),
                    ));
                }
                true
            }
        };
        if !matches!(&entry.body().kind, EntryKind::Inbox { .. }) {
            if let (Some(cp), Some(verdict)) = (coord, co.pause.take()) {
                let is_pf = plan.parts().policy.plan_first.is_some();
                let proceed = match verdict {
                    Some(Verdict::Stop(_)) => {
                        co.halted = true;
                        false
                    }
                    Some(Verdict::Approve) => {
                        if is_pf {
                            co.approved_plan = co.pending_plan.take();
                        }
                        true
                    }
                    Some(Verdict::Amend(_)) => {
                        if is_pf {
                            co.pending_plan = None;
                            co.plan_prior_due = Some(PlanPrior::Amended);
                        }
                        true
                    }
                    None => match cp.on_silence {
                        OnSilence::Own => {
                            co.settled_by_silence = co.due.as_ref().and_then(|d| d.sent);
                            true
                        }
                        OnSilence::Close => {
                            co.silence_closed = true;
                            false
                        }
                    },
                };
                if proceed {
                    co.due = None;
                    co.stall_base = attempts.last().map_or(0, |a| a.stalled_total);
                    co.same_refusals = 0;
                    if policy.phases.is_some() {
                        phase_mark = (research.len(), hypotheses.len());
                    }
                }
            }
        }
        if let Some((number, _, _)) = &handing_due {
            let handed = match &entry.body().kind {
                EntryKind::Handed(_) => true,
                EntryKind::Open { .. }
                | EntryKind::Input { .. }
                | EntryKind::Intent { .. }
                | EntryKind::Turn(_)
                | EntryKind::Archive { .. }
                | EntryKind::Close { .. }
                | EntryKind::Attempt(_)
                | EntryKind::Served { .. }
                | EntryKind::Sealed { .. }
                | EntryKind::Governed { .. }
                | EntryKind::Reset(_)
                | EntryKind::UserTurn(_)
                | EntryKind::TextYield(_)
                | EntryKind::Redesign { .. }
                | EntryKind::Outbox { .. }
                | EntryKind::Inbox { .. } => false,
            };
            if !handed {
                return Err(refuse(
                    "a reset under a graph policy is not directly followed by its handed entry",
                    format!("entry={}, reset={number}", at.seq),
                ));
            }
        }
        match &entry.body().kind {
            EntryKind::Open { .. } => {
                if plan.parts().policy.plan_first.is_some() {
                    co.plan_prior_due = Some(PlanPrior::None);
                }
            }
            EntryKind::Redesign { number, trigger } => {
                let place =
                    |what: &str| refuse(what, format!("entry={}, redesign={number}", at.seq));
                let Some(cp) = coord else {
                    return Err(place(
                        "a redesign entry under a plan with no coordination policy",
                    ));
                };
                if *number != co.redesigns + 1 || *number > cp.max_redesigns || co.due.is_some() {
                    return Err(place(
                        "a redesign entry is not the next redesign within the plan's limit, or one is already in progress",
                    ));
                }
                let fired = match trigger {
                    Trigger::StallLimit { stalled } => policy.stall_limit.is_some_and(|limit| {
                        let total = attempts.last().map_or(0, |a| a.stalled_total);
                        total.checked_sub(co.stall_base) == Some(*stalled) && *stalled >= limit
                    }),
                    Trigger::SameApproach { refusals } => {
                        *refusals == co.same_refusals && *refusals >= cp.same_approach_limit
                    }
                    Trigger::Ordered { order } => co.order_pending.take() == Some(*order),
                    Trigger::PlanDue { prior } => {
                        plan.parts().policy.plan_first.is_some()
                            && co.plan_prior_due.take() == Some(*prior)
                    }
                };
                if !fired {
                    return Err(place(
                        "a redesign's trigger is not what the chain before it gives (the stalled attempts since the last answered redesign, the same-approach refusals, or the order taken in)",
                    ));
                }
                // It takes effect from the next call: the first of the turn
                // being made, or the one after the tool whose reading took
                // the order in.
                let next_turn = last_turn.map_or(0, |(t, _)| t.turn) + 1;
                let start = match co.last_point {
                    Some((turn, InputPoint::AfterTool(call))) if turn == next_turn => {
                        (next_turn, call + 1)
                    }
                    _ => (next_turn, 0),
                };
                co.redesigns = *number;
                co.due = Some(CoordDue {
                    number: *number,
                    trigger: *trigger,
                    start,
                    marks: None,
                    sent: None,
                });
            }
            EntryKind::Outbox { message, .. } => {
                if !outbox_ok {
                    return Err(refuse(
                        "an outbox entry that does not follow the turn receipt of the proposal it names",
                        format!("entry={}, message={message}", at.seq),
                    ));
                }
            }
            EntryKind::Inbox { message, body, seq } => {
                let place = |what: &str| refuse(what, format!("entry={}, seq={seq}", at.seq));
                let Some(cp) = coord else {
                    return Err(place(
                        "an inbox entry under a plan with no coordination policy",
                    ));
                };
                if co.pause.is_none() && !cp.nudges {
                    return Err(place(
                        "an inbox entry outside a pause under a coordination policy that takes no nudges",
                    ));
                }
                let bytes = load(store, message, "bus message", &at)?;
                let m = BusMessage::decode(&bytes)?;
                if m.agent != cp.agent
                    || m.run != run_id
                    || m.seq != co.taken + 1
                    || *seq != m.seq
                    || m.body.is_up()
                    || m.body.tag() != *body
                {
                    return Err(place(
                        "a message taken in is not the next down message of this run, or not the body its entry names",
                    ));
                }
                co.taken = m.seq;
                match m.body {
                    BusBody::Answer { proposal, verdict } => match &mut co.pause {
                        Some(held) => {
                            let awaited = co.due.as_ref().and_then(|d| d.sent);
                            if awaited != Some(proposal) || held.is_some() {
                                return Err(place(
                                    "an answer in a pause names another proposal than the one awaiting, or is a second answer",
                                ));
                            }
                            *held = Some(verdict);
                        }
                        None => {
                            if co.settled_by_silence != Some(proposal) {
                                return Err(place(
                                    "an answer outside a pause that is not a late answer to the proposal whose pause ended in silence",
                                ));
                            }
                        }
                    },
                    BusBody::Order { .. } => {
                        if co.due.is_none() && co.order_pending.is_none() {
                            co.order_pending = Some(*message);
                        }
                    }
                    BusBody::Nudge { .. } | BusBody::Cancel => {}
                    BusBody::Proposal(_) | BusBody::Done { .. } => {
                        return Err(place("an up message was taken in"));
                    }
                }
            }
            EntryKind::TextYield(y) => {
                let place = |what: &str| refuse(what, format!("entry={}, turn={}", at.seq, y.turn));
                if !policy.turns.as_ref().is_some_and(|t| t.text_yields) {
                    return Err(place(
                        "a text yield entry under a plan whose turns do not end with a text reply",
                    ));
                }
                let turns_so_far = last_turn.map_or(0, |(t, _)| t.turn);
                if y.turn != turns_so_far + 1
                    || text_yield_due.is_some()
                    || turn_due.is_some()
                    || y.user_turn != user_turns.len() as u32
                {
                    return Err(place(
                        "a text yield entry is not in its place (once in the model turn being made, before the user turn it delivered, for the user turn received last)",
                    ));
                }
                let reply = load(store, &y.reply, "text yield reply", &at)?;
                if reply.len() as u64 != y.reply_len {
                    return Err(place(
                        "a text yield's reply in the store is not the length its entry recorded",
                    ));
                }
                answers.push(AnswerFact {
                    user_turn: y.user_turn,
                    turn: y.turn,
                    text: reply,
                    at,
                });
                text_yield_due = Some(text_yields.len());
                text_yields.push(TextYieldFact {
                    turn: y.turn,
                    user_turn: y.user_turn,
                    reply: y.reply,
                    reply_len: y.reply_len,
                    next: y.next,
                    at,
                });
            }
            EntryKind::UserTurn(u) => {
                if policy.turns.is_none() {
                    return Err(refuse(
                        "a user turn entry under a plan with no turn policy",
                        format!("entry={}", at.seq),
                    ));
                }
                let place =
                    |what: &str| refuse(what, format!("entry={}, user_turn={}", at.seq, u.index));
                let turns_so_far = last_turn.map_or(0, |(t, _)| t.turn);
                if u.index as usize != user_turns.len() + 1 {
                    return Err(place("a user turn entry is not the next user turn"));
                }
                let in_place = if u.index == 1 {
                    at.seq == 1 && u.after_turn == 0
                } else {
                    u.after_turn == turns_so_far + 1 && turn_due.is_none()
                };
                if !in_place {
                    return Err(place(
                        "a user turn entry is not in its place (turn 1 directly after Open, a later one once in the model turn being made)",
                    ));
                }
                let text = load(store, &u.text, "user turn", &at)?;
                if text.len() as u64 != u.text_len
                    || text.is_empty()
                    || std::str::from_utf8(&text).is_err()
                {
                    return Err(place(
                        "a user turn in the store is not the length its entry recorded, or is empty or not UTF-8",
                    ));
                }
                let from_ok = match (u.index, u.from, &parts.policy.turns) {
                    (1, TurnFrom::Plan, _) => text == parts.task,
                    (_, _, None) | (1, TurnFrom::Port(_), _) => false,
                    (n, TurnFrom::Plan, Some(t)) => match &t.source {
                        TurnSource::Listed(list) => {
                            list.get(n as usize - 2).is_some_and(|l| *l == text)
                        }
                        TurnSource::Port { .. } => false,
                    },
                    (_, TurnFrom::Port(id), Some(t)) => match &t.source {
                        TurnSource::Listed(_) => false,
                        TurnSource::Port { .. } => {
                            let same = port_id.is_none_or(|p| p == id);
                            port_id = Some(id);
                            same
                        }
                    },
                };
                if !from_ok {
                    return Err(place(
                        "a user turn is not the plan's (the task, or the listed turn of its number), or comes from another source than the plan names, or from another turn port than the turns before it",
                    ));
                }
                if u.index > 1 {
                    turn_due = Some(u.index);
                    phase_mark = (research.len(), hypotheses.len());
                }
                user_turns.push(UserTurnFact {
                    index: u.index,
                    after_turn: u.after_turn,
                    text,
                    digest: u.text,
                    from: u.from,
                    at,
                });
            }
            EntryKind::Handed(h) => {
                let Some((number, reset_seq, handing)) = handing_due.take() else {
                    return Err(refuse(
                        "a handed entry with no reset under a graph policy before it",
                        format!("entry={}", at.seq),
                    ));
                };
                if h.reset != number || h.entries != reset_seq {
                    return Err(refuse(
                        "a handed entry names another reset, or a graph of other entries",
                        format!("entry={}, reset={number}, handed_reset={}", at.seq, h.reset),
                    ));
                }
                if let Some(want) = handing {
                    let keys: Vec<Digest32> = want.pinned.iter().map(|(k, _)| *k).collect();
                    if h.graph != want.graph
                        || h.neighbourhood != want.neighbourhood.digest()
                        || h.handed != keys
                        || h.cut != want.cut
                        || h.file_bytes != want.file_bytes
                        || h.budget_bytes != want.budget_bytes
                        || h.pins != want.pins
                    {
                        return Err(refuse(
                            "a handed entry is not the handing its reset's graph and file budget give",
                            format!("entry={}, reset={number}", at.seq),
                        ));
                    }
                }
            }
            EntryKind::Input {
                turn,
                point,
                elapsed_millis,
                ..
            } => {
                match point {
                    InputPoint::AfterModel(_) | InputPoint::AfterTool(_) if !policy.hooks => {
                        return Err(refuse(
                            "a hook reading under a plan that does not ask for hooks",
                            format!("entry={}, turn={turn}", at.seq),
                        ));
                    }
                    InputPoint::BeforeWait(_) if plan.parts().policy.live.is_none() => {
                        return Err(refuse(
                            "a reading before a retry wait under a plan with no live policy",
                            format!("entry={}, turn={turn}", at.seq),
                        ));
                    }
                    InputPoint::BeforeEnd(_)
                        if !plan.parts().policy.live.is_some_and(|l| l.read_before_end) =>
                    {
                        return Err(refuse(
                            "a reading before a model failure closes the run under a plan whose live policy does not ask for it",
                            format!("entry={}, turn={turn}", at.seq),
                        ));
                    }
                    InputPoint::AwaitAnswer(number) => {
                        let awaiting = coord.is_some()
                            && co.pause.is_none()
                            && co
                                .due
                                .as_ref()
                                .is_some_and(|d| d.number == *number && d.sent.is_some());
                        if !awaiting {
                            return Err(refuse(
                                "a reading at a pause with no proposal of that redesign awaiting its answer",
                                format!("entry={}, turn={turn}, redesign={number}", at.seq),
                            ));
                        }
                        co.pause = Some(None);
                    }
                    InputPoint::AfterModel(_)
                    | InputPoint::AfterTool(_)
                    | InputPoint::TurnStart
                    | InputPoint::AfterWait(_)
                    | InputPoint::BeforeCall(_)
                    | InputPoint::BeforeWait(_)
                    | InputPoint::BeforeEnd(_) => {}
                }
                co.last_point = Some((*turn, *point));
                last_reading = Some((*elapsed_millis, at));
                readings.push((*turn, *point, *elapsed_millis, at));
            }
            EntryKind::Served {
                turn,
                attempt,
                request_id,
            } => {
                if !policy.hooks {
                    return Err(refuse(
                        "a served request id under a plan that does not ask for hooks",
                        format!("entry={}, turn={turn}", at.seq),
                    ));
                }
                let follows = matches!(
                    previous,
                    Some(EntryKind::Input { turn: t, point: InputPoint::AfterModel(a), .. })
                        if t == turn && a == attempt
                );
                if !follows {
                    return Err(refuse(
                        "a served request id does not follow the reading after its model attempt",
                        format!("entry={}, turn={turn}, attempt={attempt}", at.seq),
                    ));
                }
                served.push(ServedFact {
                    turn: *turn,
                    attempt: *attempt,
                    request_id: *request_id,
                    at,
                });
            }
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed,
                ..
            } => {
                // Packet GOV: only a version 22 plan mints one; a reset point
                // only under a reset policy, a recall point only under a
                // memory; values within the point's range. Packet GOV-ACT:
                // a version 23 plan mints one trigger, at turn 1, from the
                // plan's own options, and no other point.
                let fits = match point {
                    LoopPoint::Trigger => {
                        let options = trigger_options(plan, window);
                        parts.policy.acting.is_some()
                            && *turn == 1
                            && options.first().is_some_and(|o| o.value == *default)
                            && options.iter().any(|o| o.value == *proposed)
                    }
                    _ if parts.policy.acting.is_some() => false,
                    LoopPoint::Reset => policy.reset.is_some() && *default <= 1 && *proposed <= 1,
                    LoopPoint::Recall => policy.memory.is_some(),
                    LoopPoint::Nudge => false,
                };
                if !parts.policy.governed || !fits {
                    return Err(refuse(
                        "a governed point under a plan that is not governed, or that the plan's policy cannot have",
                        format!(
                            "entry={}, turn={turn}, point={point:?}, default={default}, proposed={proposed}",
                            at.seq
                        ),
                    ));
                }
                // The trigger that ran, not the plan's, is the run's rule.
                if let (LoopPoint::Trigger, Some(r)) = (point, &mut policy.reset) {
                    r.trigger_permille = *proposed;
                }
            }
            EntryKind::Sealed { turn, attempt, .. } => {
                // Packet SEAL: only a version 21 plan mints one, after its
                // attempt's reading when the plan has hooks.
                if !parts.policy.sealed {
                    return Err(refuse(
                        "a sealed call under a plan that is not sealed",
                        format!("entry={}, turn={turn}", at.seq),
                    ));
                }
                let follows = !policy.hooks
                    || matches!(
                        previous,
                        Some(EntryKind::Input { turn: t, point: InputPoint::AfterModel(a), .. })
                            if t == turn && a == attempt
                    );
                if !follows {
                    return Err(refuse(
                        "a sealed call does not follow the reading after its model attempt",
                        format!("entry={}, turn={turn}, attempt={attempt}", at.seq),
                    ));
                }
            }
            EntryKind::Attempt(a) => {
                let (Some(limit), Some(gate)) = (policy.stall_limit, gate) else {
                    return Err(refuse(
                        "an attempt entry under a plan with no attempt policy",
                        format!("entry={}", at.seq),
                    ));
                };
                if pending.is_some() {
                    return Err(refuse(
                        "an attempt entry before the turn receipt of the attempt before it",
                        format!("entry={}", at.seq),
                    ));
                }
                let turns_so_far = last_turn.map_or(0, |(t, _)| t.turn);
                if a.number as usize != attempts.len() + 1
                    || a.gate != gate
                    || a.turn != turns_so_far + 1
                    || limit_turn.is_some()
                {
                    return Err(refuse(
                        "an attempt entry is not the next attempt at the plan's gate in the turn being made",
                        format!(
                            "entry={}, number={}, attempts_before={}, turn={}, turns_before={turns_so_far}",
                            at.seq,
                            a.number,
                            attempts.len(),
                            a.turn
                        ),
                    ));
                }
                // Moved and stalled, recomputed by the rule of the loop: a
                // pass, a first attempt, or findings that differ from those
                // of the attempt answered have moved; an attempt that has
                // not moved is stalled when the run made no new memory
                // entry since the attempt before it.
                let moved = match (a.result, a.answers) {
                    (GateResult::Passed(_), _) | (_, 0) => true,
                    (GateResult::Failed(now), n) => match attempts[n as usize - 1].result {
                        GateResult::Failed(before) => now != before,
                        GateResult::Passed(_) => true,
                    },
                };
                let learned = learned_at.last().is_none_or(|before| new_entries > *before);
                let stalled = !moved && !learned;
                let total = attempts.last().map_or(0, |p| p.stalled_total) + u32::from(stalled);
                if (moved, stalled, total) != (a.moved, a.stalled, a.stalled_total) {
                    return Err(refuse(
                        "an attempt's moved, stalled or stalled count is not what the record before it gives",
                        format!(
                            "entry={}, recorded=({}, {}, {}), derived=({moved}, {stalled}, {total})",
                            at.seq, a.moved, a.stalled, a.stalled_total
                        ),
                    ));
                }
                // Packet COORD-1: under a coordination policy the limit is
                // a redesign's trigger, not the end of the turns.
                if stalled && total >= limit && coord.is_none() {
                    limit_turn = Some(a.turn);
                }
                attempts.push(AttemptFact {
                    number: a.number,
                    turn: a.turn,
                    call: a.call,
                    gate: a.gate,
                    approach: a.approach,
                    answers: a.answers,
                    cause: a.cause,
                    cause_text: load(store, &a.cause, "attempt cause", &at)?,
                    changes: a.changes,
                    changes_text: load(store, &a.changes, "attempt changes", &at)?,
                    result: a.result,
                    moved,
                    stalled,
                    stalled_total: total,
                    gate_row: None,
                    at,
                });
                learned_at.push(new_entries);
                pending = Some(attempts.len() - 1);
            }
            EntryKind::Intent {
                turn,
                call,
                executor,
                args,
                ..
            } => intents.push((*turn, *call, *executor, *args, at)),
            EntryKind::Reset(b) => {
                let Some(rp) = &policy.reset else {
                    return Err(refuse(
                        "a reset under a plan with no reset policy",
                        format!("entry={}", at.seq),
                    ));
                };
                let place =
                    |what: &str| refuse(what, format!("entry={}, reset={}", at.seq, b.number));
                let turns_so_far = last_turn.map_or(0, |(t, _)| t.turn);
                if b.number as usize != resets.len() + 1 || b.turn != turns_so_far + 1 {
                    return Err(place(
                        "a reset is not the next reset, in the turn being made",
                    ));
                }
                if resets.last().is_some_and(|r| r.restated.is_none()) {
                    return Err(place(
                        "a reset while the readback of the reset before it is due",
                    ));
                }
                let tokens = u64::from(window) * u64::from(rp.budget_permille) / 1000;
                if b.budget_tokens != tokens || b.budget_bytes != tokens * REPORT_BYTES_PER_TOKEN {
                    return Err(place(
                        "a reset's budget is not the window's share the plan names, by the fixed rule",
                    ));
                }
                let text = load(store, &b.text, "report text", &at)?;
                if text.len() as u64 != b.text_len {
                    return Err(place(
                        "a report in the store is not the length its reset recorded",
                    ));
                }
                let dropped = decode_span(&load(store, &b.dropped, "dropped span", &at)?)?;
                if dropped.len() as u64
                    != u64::from(b.dropped_last) - u64::from(b.dropped_first) + 1
                {
                    return Err(place(
                        "a dropped span holds another number of messages than its reset recorded",
                    ));
                }
                let facts_bytes = load(store, &b.facts, "report facts", &at)?;
                match (&policy.memory, b.memory) {
                    (None, ResetMemory::None) => {}
                    (Some(_), ResetMemory::Committed { memory: m, answer }) => {
                        let bytes = load(store, &answer, "reset memory answer", &at)?;
                        let decoded = MemoryAnswer::decode(&bytes)?;
                        match decoded {
                            MemoryAnswer::Committed { .. } => {}
                            MemoryAnswer::Recalled { .. } => {
                                return Err(place(
                                    "a reset's memory answer is a recall, not a commit",
                                ))
                            }
                        }
                        if memory.first().is_some_and(|f| f.memory != m) {
                            return Err(place(
                                "a reset's commit names another memory than the run's memory calls",
                            ));
                        }
                    }
                    (Some(_), ResetMemory::Failed { memory: m }) => {
                        if memory.first().is_some_and(|f| f.memory != m) {
                            return Err(place(
                                "a reset's commit names another memory than the run's memory calls",
                            ));
                        }
                    }
                    (None, ResetMemory::Committed { .. } | ResetMemory::Failed { .. })
                    | (Some(_), ResetMemory::None) => return Err(place(
                        "a reset's memory commit does not match whether the plan names a memory",
                    )),
                }
                let mut handing = None;
                if deep {
                    let before = log.prefix(at.seq as usize)?;
                    let prior = facts_at(&before, plan, store, false)?;
                    if prior.encode() != facts_bytes {
                        return Err(place(
                            "the facts a reset stored are not the facts the chain before it gives",
                        ));
                    }
                    if let Some(gp) = graph_policy {
                        handing = Some(graph::at_reset(&prior, &before, plan, store, gp, window)?);
                    }
                    let section = handing.as_ref().map(|h| h.section.clone());
                    let rendered =
                        render_with(&prior, section.as_ref(), b.budget_bytes as usize, shown)?;
                    if sha256(rendered.text.as_bytes()) != b.text
                        || rendered.cuts.len() as u64 != u64::from(b.cuts)
                    {
                        return Err(place(
                            "a reset's report is not the rendering of its facts under its budget",
                        ));
                    }
                    reset_facts.push((prior, section));
                }
                if graph_policy.is_some() {
                    handing_due = Some((b.number, at.seq, handing));
                }
                resets.push(ResetFact {
                    number: b.number,
                    turn: b.turn,
                    facts: b.facts,
                    text: b.text,
                    text_len: b.text_len,
                    budget_tokens: b.budget_tokens,
                    budget_bytes: b.budget_bytes,
                    cuts: b.cuts,
                    dropped_first: b.dropped_first,
                    dropped_last: b.dropped_last,
                    dropped: b.dropped,
                    memory: b.memory,
                    wrong: 0,
                    restated: None,
                    at,
                });
            }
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
                if policy.turns.is_some() && user_turns.is_empty() {
                    return Err(refuse(
                        "a turn receipt under a turn policy before user turn 1's entry",
                        format!("entry={}", at.seq),
                    ));
                }
                if let Some((outcome, ended)) = session_over {
                    return Err(refuse(
                        "a turn receipt after the model turn whose yield ended the session",
                        format!(
                            "entry={}, turn={}, ended_turn={ended}, outcome={}",
                            at.seq,
                            t.turn,
                            outcome_name(&outcome)
                        ),
                    ));
                }
                if let Some(lt) = limit_turn {
                    if t.turn > lt {
                        return Err(refuse(
                            "a turn receipt after the turn whose attempt reached the stall limit",
                            format!("entry={}, turn={}, stalled_turn={lt}", at.seq, t.turn),
                        ));
                    }
                }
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
                // Packet KIT-3: under typed calls, the calls refused for their
                // type are the ones that do not pass it (a summary turn's
                // calls are all skipped).
                if let (Some(reply), true, TurnShape::Normal) =
                    (&reply, parts.policy.typed_calls, t.shape)
                {
                    let due = super::shown::misfits(plan, reply);
                    for (i, (record, due)) in t.calls.iter().zip(due).enumerate() {
                        let held = &record.disposition;
                        let due = due.map(|(why, _)| Disposition::Refused(why));
                        if held.is_untyped() != due.is_some()
                            || due.as_ref().is_some_and(|due| due != held)
                        {
                            return Err(refuse(
                                "a call's record does not say what its type says of it",
                                format!("entry={}, call={i}, due={due:?}", at.seq),
                            ));
                        }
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
                    let path = file_read_path(plan, native, &record.disposition, store, &at)?;
                    let (code_path, name) =
                        code_call_names(plan, native, &record.disposition, store, &at)?;
                    let path = if path.is_empty() { code_path } else { path };
                    let outcome = outcome_of(&record.disposition, path, name);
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
                                command: command_bytes(
                                    plan,
                                    native,
                                    record,
                                    dispatch,
                                    co.approved_plan.as_deref(),
                                    &at,
                                )?,
                                intent_at: intent.4,
                                at,
                            });
                        }
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. }
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Memory { .. }
                        | Disposition::MemoryFailed { .. }
                        | Disposition::LibraryQueried { .. }
                        | Disposition::LibraryFailed { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::Yielded { .. } => {}
                    }
                    if Some(record.name) == finish_digest {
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
                            | Disposition::Recalled { .. }
                            | Disposition::Noted { .. }
                            | Disposition::Memory { .. }
                            | Disposition::MemoryFailed { .. }
                            | Disposition::LibraryQueried { .. }
                            | Disposition::LibraryFailed { .. }
                            | Disposition::Proposed { .. }
                            | Disposition::Restated { .. }
                            | Disposition::ReportRecalled { .. }
                            | Disposition::FileRead { .. }
                            | Disposition::SymbolRead { .. }
                            | Disposition::SeamWalked { .. }
                            | Disposition::GraphWalked { .. }
                            | Disposition::Yielded { .. } => return Err(refuse(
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
                    // Packet LOOP-2: the call against the policy, the phase
                    // records, the memory and the attempt at the gate.
                    let place = |what: &str| {
                        refuse(
                            what,
                            format!("entry={}, turn={}, call={index}", at.seq, t.turn),
                        )
                    };
                    match &record.disposition {
                        Disposition::Noted { .. }
                        | Disposition::Memory { .. }
                        | Disposition::MemoryFailed { .. }
                        | Disposition::LibraryQueried { .. }
                        | Disposition::LibraryFailed { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::Yielded { .. } => {
                            if sha256(&native.call.raw_arguments) != record.args {
                                return Err(place(
                                    "a call the loop answered does not hash its arguments to the receipt's argument digest",
                                ));
                            }
                        }
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Ran { .. }
                        | Disposition::ExecutorFailed { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. }
                        | Disposition::Recalled { .. } => {}
                    }
                    // Packet CTX-1b: the readback gate and the report recall.
                    check_reset_call(
                        &policy,
                        &mut resets,
                        &reset_facts,
                        shown,
                        deep,
                        native,
                        record,
                        store,
                        &at,
                        index,
                        t.turn,
                    )?;
                    // Packet CTX-2: a graph walk.
                    check_graph_call(plan, deep, log, native, record, store, &at)?;
                    // Packet COORD-1: the redesign's refusals and the
                    // proposal, rebuilt from the chain.
                    check_coord_call(
                        &mut co,
                        CoordCall {
                            policy: coord,
                            plan,
                            run_id,
                            native,
                            record,
                            at: &at,
                            turn: t.turn,
                            index,
                            research: &research,
                            hypotheses: &hypotheses,
                            attempts: &attempts,
                            memory: &memory,
                        },
                        store,
                    )?;
                    // Phases: a refusal must name what was missing; a build
                    // tool or a hypothesis the loop did not refuse must have
                    // had its records.
                    let refused = matches!(record.disposition, Disposition::Refused(_));
                    match &policy.phases {
                        None => {
                            if matches!(
                                record.disposition,
                                Disposition::Refused(CallRefusal::PhaseMissing { .. })
                            ) {
                                return Err(place("a phase refusal under a plan without phases"));
                            }
                        }
                        // Packet COORD-1: the propose tool's phase rule is
                        // the redesign's, checked with the proposal.
                        Some(_)
                            if plan
                                .tool(&native.call.name)
                                .is_some_and(|(_, d)| matches!(d.target, ToolTarget::Propose)) => {}
                        Some(ph) => {
                            let build = ph.build_tools.contains(&native.call.name);
                            let is_hypothesis = native.call.name == ph.hypothesis_tool;
                            // Per user turn (packet HAR-TURN): only the
                            // records made since the current user turn
                            // arrived count; the mark is (0, 0) before turn 2.
                            let no_research = research.len() <= phase_mark.0;
                            let no_hypothesis = hypotheses.len() <= phase_mark.1;
                            let due = if build {
                                Some((no_research, no_hypothesis)).filter(|(r, h)| *r || *h)
                            } else if is_hypothesis {
                                no_research.then_some((true, false))
                            } else {
                                None
                            };
                            if let Disposition::Refused(CallRefusal::PhaseMissing {
                                research: r,
                                hypothesis: h,
                            }) = &record.disposition
                            {
                                if due != Some((*r, *h)) {
                                    return Err(place(
                                        "a phase refusal names other missing records than the run held at that call",
                                    ));
                                }
                            } else if due.is_some() && !refused {
                                return Err(place(
                                    "a call the phase rule refuses was not refused: the run did not hold the records it needs",
                                ));
                            }
                        }
                    }
                    // Packet HAR-LATE: a tool offered from a later user
                    // turn is refused before that turn, and only then.
                    let answering =
                        (user_turns.len() as u32 - u32::from(turn_due.is_some())).max(1);
                    let from_turn = plan.offered_from(&native.call.name);
                    match &record.disposition {
                        Disposition::Refused(CallRefusal::NotYetOffered { from_turn: said }) => {
                            if *said != from_turn || from_turn <= answering {
                                return Err(place(
                                    "a not-yet-offered refusal of a tool the plan offers at this user turn, or naming another turn than the plan's",
                                ));
                            }
                        }
                        Disposition::Refused(_) => {}
                        _ if from_turn > answering => {
                            return Err(place(
                                "a call of a tool before the user turn the plan offers it from that the loop did not refuse",
                            ));
                        }
                        _ => {}
                    }
                    // Packet HAR-TURN: a yield, and the refusal of a yield
                    // beside other calls.
                    match &record.disposition {
                        Disposition::Yielded {
                            user_turn,
                            reply,
                            next,
                        } => {
                            let Some(tp) = &policy.turns else {
                                return Err(place("a yield under a plan with no turn policy"));
                            };
                            if native.call.name != tp.yield_tool || t.calls.len() != 1 {
                                return Err(place(
                                    "a yield that is not the plan's yield tool, or that is not alone in its reply",
                                ));
                            }
                            let current = user_turns.len() as u32 - u32::from(turn_due.is_some());
                            if *user_turn != current {
                                return Err(place(
                                    "a yield names another user turn than the one the model was answering",
                                ));
                            }
                            let stated = text_value(native, b"reply").unwrap_or_default();
                            if load(store, reply, "yield reply", &at)? != stated
                                || sha256(stated) != *reply
                            {
                                return Err(place(
                                    "a yield's stored reply is not the reply's reply argument",
                                ));
                            }
                            answers.push(AnswerFact {
                                user_turn: *user_turn,
                                turn: t.turn,
                                text: stated.to_vec(),
                                at,
                            });
                            let delivered = turn_due.take();
                            match next {
                                YieldNext::Delivered => {
                                    if delivered != Some(current + 1) {
                                        return Err(place(
                                            "a delivered yield with no user turn entry in its model turn",
                                        ));
                                    }
                                }
                                YieldNext::Ended => {
                                    if delivered.is_some()
                                        || tp.listed.is_some_and(|n| n + 1 != current)
                                    {
                                        return Err(place(
                                            "a yield ended the session with a turn received, or with listed turns left",
                                        ));
                                    }
                                    session_over = Some((LoopOutcome::TurnsDone, t.turn));
                                }
                                YieldNext::SourceFailed => {
                                    if delivered.is_some() || tp.listed.is_some() {
                                        return Err(place(
                                            "a yield's source failed with a turn received, or under listed turns (which cannot fail)",
                                        ));
                                    }
                                    session_over = Some((LoopOutcome::TurnSourceFailed, t.turn));
                                }
                            }
                        }
                        Disposition::Refused(CallRefusal::YieldBesideOthers) => {
                            let holds = policy.turns.as_ref().is_some_and(|tp| {
                                reply.as_ref().is_some_and(|r| {
                                    r.calls.len() > 1
                                        && r.calls.iter().any(|c| c.call.name == tp.yield_tool)
                                })
                            });
                            if !holds {
                                return Err(place(
                                    "a yield-beside-others refusal of a reply that holds no yield beside another call, or under a plan with no turn policy",
                                ));
                            }
                        }
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Ran { .. }
                        | Disposition::ExecutorFailed { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. }
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Memory { .. }
                        | Disposition::MemoryFailed { .. }
                        | Disposition::LibraryQueried { .. }
                        | Disposition::LibraryFailed { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. } => {}
                    }
                    // A research or hypothesis record.
                    if let Disposition::Noted {
                        kind,
                        record: digest,
                    } = &record.disposition
                    {
                        let tool = match (&policy.phases, kind) {
                            (Some(ph), NoteKind::Research) => &ph.research_tool,
                            (Some(ph), NoteKind::Hypothesis) => &ph.hypothesis_tool,
                            (None, NoteKind::Research | NoteKind::Hypothesis) => {
                                return Err(place("a kept record under a plan without phases"))
                            }
                        };
                        if native.call.name != *tool {
                            return Err(place(
                                "a kept record's call is not the plan's tool for that record kind",
                            ));
                        }
                        let bytes = load(store, digest, "note record", &at)?;
                        let (stored, fields) = decode_note(&bytes)?;
                        let [a, b, c] = &fields;
                        if stored != *kind || encode_note(stored, [a, b, c])? != bytes {
                            return Err(place(
                                "a kept record in the store is another kind than its call record, or not in its one encoding",
                            ));
                        }
                        for (name, field) in note_fields(stored).iter().zip(&fields) {
                            if text_value(native, name) != Some(field.as_slice()) {
                                return Err(place(
                                    "a kept record's field is not the reply's argument of the same name",
                                ));
                            }
                        }
                        let list = match stored {
                            NoteKind::Research => &mut research,
                            NoteKind::Hypothesis => &mut hypotheses,
                        };
                        list.push(NoteFact {
                            kind: stored,
                            number: list.len() as u32 + 1,
                            turn: t.turn,
                            call: index,
                            record: *digest,
                            fields,
                            at,
                        });
                    }
                    // A memory call.
                    let memory_call = match &record.disposition {
                        Disposition::Memory {
                            op,
                            memory: m,
                            answer,
                        } => Some((*op, *m, Some(*answer))),
                        Disposition::MemoryFailed { op, memory: m } => Some((*op, *m, None)),
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Ran { .. }
                        | Disposition::ExecutorFailed { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. }
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::LibraryQueried { .. }
                        | Disposition::LibraryFailed { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Yielded { .. } => None,
                    };
                    if let Some((op, m, answer)) = memory_call {
                        let Some(mp) = &policy.memory else {
                            return Err(place("a memory call under a plan that names no memory"));
                        };
                        let (tool, field): (&Vec<u8>, &[u8]) = match op {
                            MemoryOp::Commit => (&mp.commit_tool, b"summary"),
                            MemoryOp::Recall => (&mp.recall_tool, b"query"),
                        };
                        if native.call.name != *tool {
                            return Err(place(
                                "a memory call's tool is not the plan's tool for its operation",
                            ));
                        }
                        if memory.first().is_some_and(|f| f.memory != m) {
                            return Err(place(
                                "a memory call names another memory than the run's earlier memory calls",
                            ));
                        }
                        let Some(text) = text_value(native, field) else {
                            return Err(place("a memory call's reply has no text argument"));
                        };
                        let answer = match answer {
                            None => None,
                            Some(digest) => {
                                let bytes = load(store, &digest, "memory answer", &at)?;
                                let decoded = MemoryAnswer::decode(&bytes)?;
                                if decoded.encode()? != bytes {
                                    return Err(place(
                                        "a memory answer in the store is not in its one encoding",
                                    ));
                                }
                                let fits = match (&decoded, op) {
                                    (MemoryAnswer::Committed { .. }, MemoryOp::Commit) => true,
                                    (MemoryAnswer::Recalled { hits, .. }, MemoryOp::Recall) => {
                                        hits.len() <= mp.recall_limit as usize
                                    }
                                    (MemoryAnswer::Committed { .. }, MemoryOp::Recall)
                                    | (MemoryAnswer::Recalled { .. }, MemoryOp::Commit) => false,
                                };
                                if !fits {
                                    return Err(place(
                                        "a memory answer does not fit its call (another kind, or more hits than the plan's recall limit)",
                                    ));
                                }
                                if let MemoryAnswer::Committed {
                                    already_present: false,
                                    ..
                                } = decoded
                                {
                                    new_entries += 1;
                                }
                                Some((digest, decoded))
                            }
                        };
                        memory.push(MemoryFact {
                            op,
                            turn: t.turn,
                            call: index,
                            text: text.to_vec(),
                            memory: m,
                            answer,
                            at,
                        });
                    }
                    // Packet LIB-PORT: a library call. Nothing of it is
                    // taken on trust: the tool, the library, the query and
                    // the answer are each checked against the plan and the
                    // store, and the count shown is rebuilt.
                    let library_call = match &record.disposition {
                        Disposition::LibraryQueried {
                            library,
                            query,
                            raw,
                            answer,
                            hits,
                            shown,
                        } => Some((*library, *query, Some((*answer, *raw, *hits, *shown)))),
                        Disposition::LibraryFailed { library, query, .. } => {
                            Some((*library, *query, None))
                        }
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Ran { .. }
                        | Disposition::ExecutorFailed { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. }
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Memory { .. }
                        | Disposition::MemoryFailed { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Yielded { .. } => None,
                    };
                    if let Some((library, query, answer)) = library_call {
                        let Some(lp) = &plan.parts().policy.library else {
                            return Err(place("a library call under a plan that names no library"));
                        };
                        let is_tool = plan.parts().tools.iter().any(|t| {
                            matches!(t.target, ToolTarget::LibraryQuery)
                                && t.offer.name == native.call.name
                        });
                        if !is_tool {
                            return Err(place(
                                "a library call's tool is not the plan's library tool",
                            ));
                        }
                        if library != lp.library {
                            return Err(place(
                                "a library call names another library than the plan's",
                            ));
                        }
                        let asked = load(store, &query, "library query", &at)?;
                        if text_value(native, b"query") != Some(asked.as_slice()) {
                            return Err(place(
                                "a library call's stored query is not the reply's query argument",
                            ));
                        }
                        if let Some((digest, raw, hits, shown)) = answer {
                            let bytes = load(store, &digest, "library answer", &at)?;
                            let decoded = LibraryAnswer::decode(&bytes)?;
                            if decoded.encode()? != bytes {
                                return Err(place(
                                    "a library answer in the store is not in its one encoding",
                                ));
                            }
                            let (_, again) =
                                shown::library_text(&decoded, &digest, lp.max_shown_bytes as usize);
                            if decoded.library != lp.library
                                || decoded.raw != raw
                                || decoded.hits.len() > lp.max_hits as usize
                                || decoded.hits.len() != hits as usize
                                || again != shown
                            {
                                return Err(place(
                                    "a library answer does not fit its call (another library or raw reply, more hits than the plan's bound, or other counts than the record's)",
                                ));
                            }
                        }
                    }
                    // The attempt at the gate.
                    let measured = match &record.disposition {
                        Disposition::Finished { pass: Some(p), .. } => Some(GateResult::Passed(*p)),
                        Disposition::FinishRefused { findings } => {
                            Some(GateResult::Failed(*findings))
                        }
                        Disposition::Finished { pass: None, .. }
                        | Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Ran { .. }
                        | Disposition::ExecutorFailed { .. }
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Memory { .. }
                        | Disposition::MemoryFailed { .. }
                        | Disposition::LibraryQueried { .. }
                        | Disposition::LibraryFailed { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::Yielded { .. } => None,
                    };
                    match (policy.stall_limit, gate) {
                        (Some(_), Some(gate)) => {
                            if let Some(result) = measured {
                                let Some(i) = pending.filter(|i| {
                                    attempts[*i].turn == t.turn && attempts[*i].call == index
                                }) else {
                                    return Err(place(
                                        "a finish the verifier judged under an attempt policy has no attempt entry",
                                    ));
                                };
                                let a = &mut attempts[i];
                                let answers = int_value(native, b"answers");
                                let summary = finish_summary(native);
                                if a.result != result
                                    || answers != Some(i64::from(a.answers))
                                    || text_value(native, b"cause") != Some(&a.cause_text[..])
                                    || text_value(native, b"changes") != Some(&a.changes_text[..])
                                {
                                    return Err(place(
                                        "an attempt entry does not state the result, answers, cause or changes of its finish",
                                    ));
                                }
                                if approach_digest(&gate, &sha256(&summary), &since) != a.approach {
                                    return Err(place(
                                        "an attempt's approach digest is not the one its finish and the calls since the attempt before it give",
                                    ));
                                }
                                a.gate_row = Some(gate_rows.len() as u32);
                                since.clear();
                                pending = None;
                            }
                            if let Disposition::Refused(CallRefusal::SameApproach { earlier }) =
                                &record.disposition
                            {
                                let approach = approach_digest(
                                    &gate,
                                    &sha256(&finish_summary(native)),
                                    &since,
                                );
                                if !attempts
                                    .iter()
                                    .any(|a| a.at.receipt == *earlier && a.approach == approach)
                                {
                                    return Err(place(
                                        "a same-approach refusal names no earlier attempt with the approach this finish gives",
                                    ));
                                }
                            }
                        }
                        (None, _) | (Some(_), None) => {
                            if matches!(
                                record.disposition,
                                Disposition::Refused(
                                    CallRefusal::SameApproach { .. }
                                        | CallRefusal::AttemptUnstated(_)
                                )
                            ) {
                                return Err(place(
                                    "an attempt refusal under a plan with no attempt policy",
                                ));
                            }
                        }
                    }
                    match &record.disposition {
                        Disposition::Refused(_)
                        | Disposition::Gated { .. }
                        | Disposition::Finished { .. }
                        | Disposition::FinishRefused { .. } => {}
                        Disposition::Ran { .. }
                        | Disposition::ExecutorFailed { .. }
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Memory { .. }
                        | Disposition::MemoryFailed { .. }
                        | Disposition::LibraryQueried { .. }
                        | Disposition::LibraryFailed { .. }
                        | Disposition::Proposed { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::FileRead { .. }
                        | Disposition::SymbolRead { .. }
                        | Disposition::SeamWalked { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::Yielded { .. } => since.push((record.name, record.args)),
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
                // Packet HAR-YIELD: the text yield of this model turn, if
                // any, against its reply and the user turn it delivered.
                if let Some(i) = text_yield_due.take() {
                    let y = &text_yields[i];
                    let place = |what: &str| {
                        refuse(
                            what,
                            format!("entry={}, turn={}, text_yield={}", at.seq, t.turn, y.at.seq),
                        )
                    };
                    let Some(reply) = &reply else {
                        return Err(place("a text yield in a model turn with no reply"));
                    };
                    if y.turn != t.turn
                        || t.shape != TurnShape::Normal
                        || !reply.calls.is_empty()
                        || reply.truncated
                        || sha256(&reply.text) != y.reply
                    {
                        return Err(place(
                            "a text yield whose model turn is not a normal turn with an uncut reply that holds no call, or whose reply text is not the one stored",
                        ));
                    }
                    let Some(tp) = &policy.turns else {
                        return Err(place("a text yield under a plan with no turn policy"));
                    };
                    let current = y.user_turn;
                    let delivered = turn_due.take();
                    match y.next {
                        YieldNext::Delivered => {
                            if delivered != Some(current + 1) {
                                return Err(place(
                                    "a delivered text yield with no user turn entry in its model turn",
                                ));
                            }
                        }
                        YieldNext::Ended => {
                            if delivered.is_some() || tp.listed.is_some_and(|n| n + 1 != current) {
                                return Err(place(
                                    "a text yield ended the session with a turn received, or with listed turns left",
                                ));
                            }
                            session_over = Some((LoopOutcome::TurnsDone, t.turn));
                        }
                        YieldNext::SourceFailed => {
                            if delivered.is_some() || tp.listed.is_some() {
                                return Err(place(
                                    "a text yield's source failed with a turn received, or under listed turns (which cannot fail)",
                                ));
                            }
                            session_over = Some((LoopOutcome::TurnSourceFailed, t.turn));
                        }
                    }
                }
                if let Some(due) = turn_due {
                    return Err(refuse(
                        "a user turn entry whose model turn's receipt holds no delivered yield",
                        format!("entry={}, user_turn={due}", at.seq),
                    ));
                }
                if let Some(i) = pending {
                    return Err(refuse(
                        "an attempt entry whose turn receipt shows no judged finish at its call",
                        format!(
                            "entry={}, attempt_entry={}, call={}",
                            at.seq, attempts[i].at.seq, attempts[i].call
                        ),
                    ));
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
                if let Some(cp) = coord {
                    // Packet COORD-1: under a coordination policy the stall
                    // limit is a redesign, not a close. The run closes
                    // stalled when its redesigns are spent or a pause ended
                    // in silence under the close rule, and halted when the
                    // coordinator said stop; a cancel taken in the same
                    // pause wins.
                    let stalled_ok = co.silence_closed || co.redesigns == cp.max_redesigns;
                    let ok = match outcome {
                        LoopOutcome::Stalled => stalled_ok && !co.halted,
                        LoopOutcome::Halted => co.halted,
                        LoopOutcome::Cancelled => true,
                        _ => !co.halted && !co.silence_closed,
                    };
                    if !ok {
                        return Err(refuse(
                            "the run closed stalled or halted without the redesign or answer that closes it so, or closed otherwise after a stop or a silence that closes",
                            format!("entry={}, outcome={}", at.seq, outcome_name(outcome)),
                        ));
                    }
                } else if *outcome == LoopOutcome::Halted {
                    return Err(refuse(
                        "the run closed halted under a plan with no coordination policy",
                        format!("entry={}", at.seq),
                    ));
                } else if (*outcome == LoopOutcome::Stalled) != limit_turn.is_some() {
                    return Err(refuse(
                        "the run closed stalled without an attempt reaching the stall limit, or reached it and closed otherwise",
                        format!(
                            "entry={}, outcome={}, limit_reached={}",
                            at.seq,
                            outcome_name(outcome),
                            limit_turn.is_some()
                        ),
                    ));
                }
                let limit_hit = match (&policy.reset, resets.last()) {
                    (Some(rp), Some(r)) => r.restated.is_none() && r.wrong >= rp.readback_limit,
                    (None, _) | (Some(_), None) => false,
                };
                if (*outcome == LoopOutcome::ReadbackFailed) != limit_hit {
                    return Err(refuse(
                        "the run closed readback_failed without a reset reaching the readback limit, or reached it and closed otherwise",
                        format!("entry={}, outcome={}", at.seq, outcome_name(outcome)),
                    ));
                }
                for ended in [LoopOutcome::TurnsDone, LoopOutcome::TurnSourceFailed] {
                    if (*outcome == ended) != (session_over.map(|(o, _)| o) == Some(ended)) {
                        return Err(refuse(
                            "the run closed turns_done or turn_source_failed without a yield that ended the session so, or a yield ended it so and it closed otherwise",
                            format!("entry={}, outcome={}", at.seq, outcome_name(outcome)),
                        ));
                    }
                }
                if *outcome == LoopOutcome::ReportUnrenderable && policy.reset.is_none() {
                    return Err(refuse(
                        "the run closed report_unrenderable under a plan with no reset policy",
                        format!("entry={}", at.seq),
                    ));
                }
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
        previous = Some(&entry.body().kind);
    }
    if let Some((number, _, _)) = handing_due {
        return Err(refuse(
            "the chain ends after a reset under a graph policy and before its handed entry",
            format!("reset={number}"),
        ));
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
    let stalled_total = attempts.last().map_or(0, |a| a.stalled_total);
    if let Some(c) = &close {
        match (c.outcome, policy.stall_limit) {
            (LoopOutcome::Finished, _) => {}
            (LoopOutcome::Stalled, Some(stall_limit)) => open.push(OpenItem::Stalled {
                attempts: attempts.len() as u32,
                stalled_total,
                stall_limit,
                at: c.at,
            }),
            (LoopOutcome::Stalled, None) if coord.is_some() => {
                open.push(OpenItem::ClosedWithoutFinish {
                    outcome: c.outcome,
                    at: c.at,
                })
            }
            (LoopOutcome::Stalled, None) => {
                return Err(refuse(
                    "the run closed stalled under a plan with no attempt policy",
                    format!("entry={}", c.at.seq),
                ))
            }
            (
                LoopOutcome::IdleLimit
                | LoopOutcome::TurnLimit
                | LoopOutcome::TokenCeiling
                | LoopOutcome::TimeBudget
                | LoopOutcome::ToolCallLimit
                | LoopOutcome::ContextWindow
                | LoopOutcome::Cancelled
                | LoopOutcome::ModelFailed(_)
                | LoopOutcome::ReportUnrenderable
                | LoopOutcome::ReadbackFailed
                | LoopOutcome::TurnsDone
                | LoopOutcome::TurnSourceFailed
                | LoopOutcome::Halted,
                _,
            ) => open.push(OpenItem::ClosedWithoutFinish {
                outcome: c.outcome,
                at: c.at,
            }),
        }
    }
    let missing = policy.phases.as_ref().and_then(|_| {
        let m = MissingPhase {
            research: research.len() <= phase_mark.0,
            hypothesis: hypotheses.len() <= phase_mark.1,
        };
        (m.research || m.hypothesis).then_some(m)
    });
    let (model_latency, tool_latency) = latencies(&readings);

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
        stalled_total,
        stall_limit: policy.stall_limit,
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
        policy,
        phases: PhasesFact {
            research,
            hypotheses,
            missing,
        },
        attempts,
        memory,
        hooks: HooksFact {
            served,
            model: model_latency,
            tools: tool_latency,
        },
        resets,
        slice: parts.policy.slice.as_ref().map(|sl| SliceFact {
            name: sl.name.clone(),
            decomposition: sl.decomposition,
            slice: sl.slice,
            interior: sl.interior.clone(),
            boundary: sl.boundary.clone(),
            new: sl.new.clone(),
        }),
        user_turns,
        text_yields,
        answers,
    })
}

/// The readback gate and the report recall of one call (packet CTX-1b),
/// checked against the resets so far. `reset_facts` holds, in a deep
/// pass, the facts each reset was rendered from.
#[allow(clippy::too_many_arguments)]
fn check_reset_call<S: DeliverableStore + ?Sized>(
    policy: &PolicyFact,
    resets: &mut [ResetFact],
    reset_facts: &[(SitrepFacts, Option<GraphSection>)],
    shown: Shown,
    deep: bool,
    native: &NativeCall,
    record: &CallRecord,
    store: &S,
    at: &At,
    index: u32,
    turn: u32,
) -> Result<(), OmError> {
    let place = |what: &str| refuse(what, format!("entry={}, turn={turn}, call={index}", at.seq));
    let due = resets
        .last()
        .filter(|r| r.restated.is_none())
        .map(|r| r.number);
    let restate_tool = policy.reset.as_ref().map(|r| r.restate_tool.as_slice());
    let recall_tool = policy
        .reset
        .as_ref()
        .and_then(|r| r.report_recall_tool.as_deref());
    let is_restate = restate_tool == Some(native.call.name.as_slice());
    let is_recall = recall_tool == Some(native.call.name.as_slice());
    // The readback the call states, and whether it matches (deep only).
    let judged = |reset: u32| -> Result<Option<Result<(), String>>, OmError> {
        if !deep {
            return Ok(None);
        }
        let (held, _) = reset_facts
            .get(reset as usize - 1)
            .ok_or_else(|| place("a readback names a reset whose facts were not rebuilt"))?;
        let field = |name: &[u8]| text_value(native, name).unwrap_or_default();
        Ok(Some(judge_restated(
            held,
            shown,
            [b"goal".as_slice(), b"gates", b"attempts", b"next_step"].map(field),
        )))
    };
    match &record.disposition {
        Disposition::Restated { reset, next_step } => {
            if !is_restate || due != Some(*reset) {
                return Err(place(
                    "a readback that is not a restate call of the reset whose readback is due",
                ));
            }
            let stored = load(store, next_step, "next step", at)?;
            if text_value(native, b"next_step") != Some(stored.as_slice()) {
                return Err(place(
                    "a readback's stored next step is not the reply's next_step",
                ));
            }
            if let Some(Err(why)) = judged(*reset)? {
                return Err(place(&format!(
                    "a readback recorded as matching differs from its reset's facts: {why}"
                )));
            }
            resets[*reset as usize - 1].restated = Some(*at);
        }
        Disposition::Refused(CallRefusal::ReadbackWrong { reset, tries }) => {
            if !is_restate || due != Some(*reset) {
                return Err(place(
                    "a wrong readback that is not a restate call of the reset whose readback is due",
                ));
            }
            let r = &mut resets[*reset as usize - 1];
            if *tries != r.wrong + 1 {
                return Err(place(
                    "a wrong readback's count is not the one before it plus one",
                ));
            }
            if let Some(Ok(())) = judged(*reset)? {
                return Err(place(
                    "a readback recorded as wrong matches its reset's facts",
                ));
            }
            r.wrong = *tries;
        }
        Disposition::Refused(CallRefusal::ReadbackDue { reset }) => {
            if is_restate || due != Some(*reset) {
                return Err(place(
                    "a readback-due refusal of a restate call, or when no readback was due",
                ));
            }
        }
        Disposition::Refused(CallRefusal::ReadbackNotDue) => {
            if !is_restate || due.is_some() {
                return Err(place(
                    "a readback-not-due refusal of another tool, or while a readback was due",
                ));
            }
        }
        Disposition::Refused(CallRefusal::NoSuchCut) => {
            if !is_recall {
                return Err(place(
                    "a no-such-cut refusal of a call that is not a report recall",
                ));
            }
        }
        Disposition::ReportRecalled { facts, text } => {
            if !is_recall || due.is_some() {
                return Err(place(
                    "a report recall by another tool, or while a readback was due",
                ));
            }
            let Some(i) = resets.iter().position(|r| r.facts == *facts) else {
                return Err(place(
                    "a report recall names facts no reset of the run stored",
                ));
            };
            let stored = load(store, text, "recalled section", at)?;
            if deep {
                let cut = text_value(native, b"cut")
                    .ok_or_else(|| place("a report recall's reply has no cut argument"))
                    .and_then(|c| parse_cut(c).map_err(|why| place(&why)))?;
                let (held, section) = reset_facts.get(i).ok_or_else(|| {
                    place("a report recall names a reset whose facts were not rebuilt")
                })?;
                let again = recall_section_with(
                    held,
                    section.as_ref(),
                    &cut.section,
                    cut.first,
                    cut.last,
                    shown,
                )?;
                if cut.facts != *facts || again.as_bytes() != stored.as_slice() {
                    return Err(place(
                        "a recalled section is not the section its cut names, rebuilt from the reset's facts",
                    ));
                }
            }
        }
        Disposition::Refused(_) => {}
        Disposition::Gated { .. }
        | Disposition::Ran { .. }
        | Disposition::ExecutorFailed { .. }
        | Disposition::Finished { .. }
        | Disposition::FinishRefused { .. }
        | Disposition::Recalled { .. }
        | Disposition::Noted { .. }
        | Disposition::Memory { .. }
        | Disposition::MemoryFailed { .. }
        | Disposition::LibraryQueried { .. }
        | Disposition::LibraryFailed { .. }
        | Disposition::Proposed { .. }
        | Disposition::FileRead { .. }
        | Disposition::SymbolRead { .. }
        | Disposition::SeamWalked { .. }
        | Disposition::GraphWalked { .. }
        | Disposition::Yielded { .. } => {
            if let Some(reset) = due {
                return Err(place(&format!(
                    "a call went past the loop while the readback of reset {reset} was due"
                )));
            }
        }
    }
    Ok(())
}

/// Packet CTX-2: a graph walk names the plan's graph walk tool and a
/// graph of at most the entries before its turn receipt; deep, the graph
/// is built again from those entries and the answer, or the refusal, is
/// found again from the call's arguments.
fn check_graph_call<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    deep: bool,
    log: &LoopLog,
    native: &NativeCall,
    record: &CallRecord,
    store: &S,
    at: &At,
) -> Result<(), OmError> {
    let place = |what: &str| refuse(what, format!("entry={}", at.seq));
    let is_walk = plan
        .parts()
        .tools
        .iter()
        .any(|t| matches!(t.target, ToolTarget::GraphWalk) && t.offer.name == native.call.name);
    let entries = match &record.disposition {
        Disposition::GraphWalked { entries, .. }
        | Disposition::Refused(CallRefusal::GraphRefused { entries, .. }) => *entries,
        Disposition::Refused(_)
        | Disposition::Gated { .. }
        | Disposition::Ran { .. }
        | Disposition::ExecutorFailed { .. }
        | Disposition::Finished { .. }
        | Disposition::FinishRefused { .. }
        | Disposition::Recalled { .. }
        | Disposition::Noted { .. }
        | Disposition::Memory { .. }
        | Disposition::MemoryFailed { .. }
        | Disposition::LibraryQueried { .. }
        | Disposition::LibraryFailed { .. }
        | Disposition::Proposed { .. }
        | Disposition::Restated { .. }
        | Disposition::ReportRecalled { .. }
        | Disposition::FileRead { .. }
        | Disposition::SymbolRead { .. }
        | Disposition::SeamWalked { .. }
        | Disposition::Yielded { .. } => return Ok(()),
    };
    if !is_walk || entries > at.seq {
        return Err(place(
            "a graph walk by a tool that is not the plan's graph walk tool, or of a graph of entries after its turn receipt",
        ));
    }
    if !deep {
        return Ok(());
    }
    let built = graph::build(&log.prefix(entries as usize)?, plan, store)?;
    let node = text_value(native, b"node").and_then(graph::Node::parse);
    let link = text_value(native, b"link").and_then(graph::LinkKind::parse);
    match (&record.disposition, node, link) {
        (
            Disposition::GraphWalked {
                graph: g, answer, ..
            },
            Some(n),
            Some(k),
        ) => {
            let text = load(store, answer, "graph walk answer", at)?;
            if *g != built.digest()
                || built.node(&n).is_none()
                || graph::walk_answer(&built, &n, k).as_bytes() != text.as_slice()
            {
                return Err(place(
                    "a graph walk's answer is not the answer the graph of its entries gives",
                ));
            }
        }
        (Disposition::Refused(CallRefusal::GraphRefused { fault, .. }), n, k) => {
            let again = match (n, k) {
                (None, _) => GraphFault::Malformed,
                (Some(n), _) if built.node(&n).is_none() => GraphFault::NoSuchNode,
                (Some(_), None) => GraphFault::NoSuchLink,
                (Some(_), Some(_)) => {
                    return Err(place(
                        "a graph walk refused although its node and link are in the graph",
                    ))
                }
            };
            if again != *fault {
                return Err(place(
                    "a graph walk refused for another fault than its arguments give",
                ));
            }
        }
        (Disposition::GraphWalked { .. }, None | Some(_), None | Some(_))
        | (
            Disposition::Refused(_)
            | Disposition::Gated { .. }
            | Disposition::Ran { .. }
            | Disposition::ExecutorFailed { .. }
            | Disposition::Finished { .. }
            | Disposition::FinishRefused { .. }
            | Disposition::Recalled { .. }
            | Disposition::Noted { .. }
            | Disposition::Memory { .. }
            | Disposition::MemoryFailed { .. }
            | Disposition::LibraryQueried { .. }
            | Disposition::LibraryFailed { .. }
            | Disposition::Proposed { .. }
            | Disposition::Restated { .. }
            | Disposition::ReportRecalled { .. }
            | Disposition::FileRead { .. }
            | Disposition::SymbolRead { .. }
            | Disposition::SeamWalked { .. }
            | Disposition::Yielded { .. },
            None | Some(_),
            None | Some(_),
        ) => {
            return Err(place(
                "a graph walk answered although its node or link does not parse",
            ));
        }
    }
    Ok(())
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
        LoopOutcome::Stalled => e.u8(0x0a),
        LoopOutcome::ReportUnrenderable => e.u8(0x0b),
        LoopOutcome::ReadbackFailed => e.u8(0x0c),
        LoopOutcome::TurnsDone => e.u8(0x0d),
        LoopOutcome::TurnSourceFailed => e.u8(0x0e),
        LoopOutcome::Halted => e.u8(0x0f),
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

fn enc_path_fault(e: &mut Enc, f: &PathFault) {
    match f {
        PathFault::Absolute => e.u8(0x01),
        PathFault::DotDot => e.u8(0x02),
        PathFault::NotCanonical => e.u8(0x03),
        PathFault::Escapes => e.u8(0x04),
        PathFault::NotAFile => e.u8(0x05),
        PathFault::Missing => e.u8(0x06),
        PathFault::TooLarge => e.u8(0x07),
        PathFault::Unreadable => e.u8(0x08),
        PathFault::NotText { content } => {
            e.u8(0x09);
            e.digest(content);
        }
        PathFault::LineRange { content, lines } => {
            e.u8(0x0a);
            e.digest(content);
            e.u32(*lines);
        }
        PathFault::Excluded => e.u8(0x0b),
        PathFault::SymlinkComponent => e.u8(0x0c),
        PathFault::OutOfSlice => e.u8(0x0d),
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
                ArgFault::NotInForm => 0x04,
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
                SchemaWhy::Empty => 0x07,
                SchemaWhy::NotListed => 0x08,
                SchemaWhy::TooFew => 0x09,
                SchemaWhy::TooMany => 0x0a,
                SchemaWhy::TooDeep => 0x0b,
                SchemaWhy::NumberForm => 0x0c,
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
        CallRefusal::PhaseMissing {
            research,
            hypothesis,
        } => {
            e.u8(0x0b);
            e.bool(*research);
            e.bool(*hypothesis);
        }
        CallRefusal::SameApproach { earlier } => {
            e.u8(0x0c);
            e.digest(earlier);
        }
        CallRefusal::AttemptUnstated(f) => {
            e.u8(0x0d);
            e.u8(match f {
                AttemptFault::NamesNone => 0x01,
                AttemptFault::NoSuchAttempt => 0x02,
                AttemptFault::NoCause => 0x03,
                AttemptFault::NoChange => 0x04,
            });
        }
        CallRefusal::ReadbackDue { reset } => {
            e.u8(0x0e);
            e.u32(*reset);
        }
        CallRefusal::ReadbackWrong { reset, tries } => {
            e.u8(0x0f);
            e.u32(*reset);
            e.u32(*tries);
        }
        CallRefusal::ReadbackNotDue => e.u8(0x10),
        CallRefusal::NoSuchCut => e.u8(0x11),
        CallRefusal::PathRefused(f) => {
            e.u8(0x12);
            enc_path_fault(e, f);
        }
        CallRefusal::GraphRefused { fault, entries } => {
            e.u8(0x13);
            e.u8(match fault {
                GraphFault::Malformed => 0x01,
                GraphFault::NoSuchNode => 0x02,
                GraphFault::NoSuchLink => 0x03,
            });
            e.u64(*entries);
        }
        CallRefusal::YieldBesideOthers => e.u8(0x14),
        CallRefusal::NotYetOffered { from_turn } => {
            e.u8(0x16);
            e.u32(*from_turn);
        }
        CallRefusal::RedesignDue { redesign } => {
            e.u8(0x17);
            e.u32(*redesign);
        }
        CallRefusal::SameProposal { earlier } => {
            e.u8(0x18);
            e.digest(earlier);
        }
        CallRefusal::ProposalNotDue => e.u8(0x19),
        CallRefusal::NotGranted => e.u8(0x1a),
        CallRefusal::CodeRefused { fault, graph } => {
            e.u8(0x15);
            match fault {
                CodeFault::NoSuchFile => e.u8(0x01),
                CodeFault::FileLevelOnly => e.u8(0x02),
                CodeFault::NoSuchSymbol => e.u8(0x03),
                CodeFault::Ambiguous { definitions } => {
                    e.u8(0x04);
                    e.u32(*definitions);
                }
                CodeFault::Stale { key, content } => {
                    e.u8(0x05);
                    e.digest(key);
                    e.digest(content);
                }
                CodeFault::OutOfSlice => e.u8(0x06),
                CodeFault::TooLarge { bytes } => {
                    e.u8(0x07);
                    e.u32(*bytes);
                }
                CodeFault::File(f) => {
                    e.u8(0x08);
                    enc_path_fault(e, f);
                }
            }
            e.digest(graph);
        }
    }
}

fn note_tag(k: NoteKind) -> u8 {
    match k {
        NoteKind::Research => 0x01,
        NoteKind::Hypothesis => 0x02,
    }
}

fn op_tag(op: MemoryOp) -> u8 {
    match op {
        MemoryOp::Commit => 0x01,
        MemoryOp::Recall => 0x02,
    }
}

fn put_gate_result(e: &mut Enc, r: &GateResult) {
    match r {
        GateResult::Passed(d) => {
            e.u8(0x01);
            e.digest(d);
        }
        GateResult::Failed(d) => {
            e.u8(0x02);
            e.digest(d);
        }
    }
}

fn put_memory_answer(e: &mut Enc, a: &MemoryAnswer) {
    match a {
        MemoryAnswer::Committed {
            entry,
            content,
            already_present,
        } => {
            e.u8(0x01);
            e.0.extend_from_slice(entry);
            e.digest(content);
            e.bool(*already_present);
        }
        MemoryAnswer::Recalled { answer, hits } => {
            e.u8(0x02);
            e.digest(answer);
            e.count(hits.len());
            for h in hits {
                e.0.extend_from_slice(&h.entry);
                e.digest(&h.receipt);
                e.bytes(&h.text);
            }
        }
    }
}

fn put_latency(e: &mut Enc, l: &LatencyFact) {
    e.u32(l.turn);
    e.u32(l.index);
    e.u64(l.millis);
    e.at(&l.from);
    e.at(&l.to);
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
        CallOutcome::Noted { kind, record } => {
            e.u8(0x08);
            e.u8(note_tag(*kind));
            e.digest(record);
        }
        CallOutcome::Memory { op, memory, answer } => {
            e.u8(0x09);
            e.u8(op_tag(*op));
            e.digest(memory);
            e.digest(answer);
        }
        CallOutcome::MemoryFailed { op, memory } => {
            e.u8(0x0a);
            e.u8(op_tag(*op));
            e.digest(memory);
        }
        CallOutcome::Restated { reset, next_step } => {
            e.u8(0x0b);
            e.u32(*reset);
            e.digest(next_step);
        }
        CallOutcome::ReportRecalled { facts, text } => {
            e.u8(0x0c);
            e.digest(facts);
            e.digest(text);
        }
        CallOutcome::FileRead {
            path,
            key,
            content,
            first,
            last,
        } => {
            e.u8(0x0d);
            e.bytes(path);
            e.digest(key);
            e.digest(content);
            e.u32(*first);
            e.u32(*last);
        }
        CallOutcome::GraphWalked {
            entries,
            graph,
            answer,
        } => {
            e.u8(0x0e);
            e.u64(*entries);
            e.digest(graph);
            e.digest(answer);
        }
        CallOutcome::SymbolRead {
            path,
            name,
            key,
            content,
            graph,
            start,
            end,
        } => {
            e.u8(0x10);
            e.bytes(path);
            e.bytes(name);
            e.digest(key);
            e.digest(content);
            e.digest(graph);
            e.u32(*start);
            e.u32(*end);
        }
        CallOutcome::SeamWalked {
            path,
            name,
            graph,
            answer,
            seams,
            listed,
        } => {
            e.u8(0x11);
            e.bytes(path);
            e.bytes(name);
            e.digest(graph);
            e.digest(answer);
            e.u32(*seams);
            e.u32(*listed);
        }
        CallOutcome::Yielded {
            user_turn,
            reply,
            next,
        } => {
            e.u8(0x0f);
            e.u32(*user_turn);
            e.digest(reply);
            e.u8(yield_next_tag(*next));
        }
        // Packet LIB-PORT: tags 0x12 and 0x13, which only a run under a
        // library policy writes.
        CallOutcome::LibraryQueried {
            library,
            query,
            raw,
            answer,
            hits,
            shown,
        } => {
            e.u8(0x12);
            e.digest(library);
            e.digest(query);
            e.digest(raw);
            e.digest(answer);
            e.u32(*hits);
            e.u32(*shown);
        }
        CallOutcome::LibraryFailed {
            library,
            query,
            fault,
        } => {
            e.u8(0x13);
            e.digest(library);
            e.digest(query);
            e.u8(match fault {
                LibraryFault::Unreachable => 0x01,
                LibraryFault::TlsRefused => 0x02,
                LibraryFault::Refused => 0x03,
                LibraryFault::BadReply => 0x04,
                LibraryFault::NotAsked => 0x05,
            });
        }
        CallOutcome::Proposed { number, message } => {
            e.u8(0x14);
            e.u32(*number);
            e.digest(message);
        }
    }
}

fn yield_next_tag(n: YieldNext) -> u8 {
    match n {
        YieldNext::Delivered => 0x01,
        YieldNext::Ended => 0x02,
        YieldNext::SourceFailed => 0x03,
    }
}

fn put_turn_from(e: &mut Enc, f: &TurnFrom) {
    match f {
        TurnFrom::Plan => e.u8(0x01),
        TurnFrom::Port(id) => {
            e.u8(0x02);
            e.digest(id);
        }
    }
}

fn put_reset_memory(e: &mut Enc, m: &ResetMemory) {
    match m {
        ResetMemory::None => e.u8(0x01),
        ResetMemory::Committed { memory, answer } => {
            e.u8(0x02);
            e.digest(memory);
            e.digest(answer);
        }
        ResetMemory::Failed { memory } => {
            e.u8(0x03);
            e.digest(memory);
        }
    }
}

impl SitrepFacts {
    /// The canonical bytes:
    ///
    /// ```text
    /// facts    = "om-sitrep-facts" (15 bytes) version:u16 (3 to 7)
    ///            head:digest entries:u64
    ///            goal plan standing
    ///            call_count:u32 call*  failure_count:u32 failure*
    ///            gates  command_count:u32 command*
    ///            archive_count:u32 archive*  open_count:u32 open*
    ///            policy phases attempt_count:u32 attempt*
    ///            memory_count:u32 memory*  hooks
    ///            reset_policy:opt(trigger:u16 budget:u16 limit:u32 restate_tool:bytes
    ///                             report_recall_tool:opt(bytes))
    ///            reset_count:u32 reset*
    ///            slice (version 4), or opt(slice) (versions 5 to 7)
    ///            yield_tool:bytes listed:opt(u32) port:opt(bytes)
    ///            turn_count:u32 user_turn*                (versions 5 to 7)
    ///            yield_count:u32 text_yield*              (versions 6 and 7)
    ///            later_count:u32 (name:bytes from_turn:u32)*     (version 7)
    /// user_turn  = index:u32 after_turn:u32 text:bytes digest:digest
    ///              from:(0x01 | 0x02 port:digest) at
    /// text_yield = turn:u32 user_turn:u32 reply:digest reply_len:u64 next:u8 at
    /// slice    = name:bytes decomposition:digest slice:digest
    ///            interior_count:u32 rule:bytes* boundary_count:u32 rule:bytes*
    ///            new_count:u32 rule:bytes*
    /// at       = seq:u64 receipt:digest
    /// goal     = text:bytes digest:digest at shown:opt(at)
    /// plan     = digest:digest model:digest window:u32 at
    /// standing = turns_used:u32 turns_max:u32 tool_calls_used:u32 tool_calls_max:u32
    ///            tokens_used:u64 ceiling:opt(u64) idle:u32 idle_limit:u32 turn_at:opt(at)
    ///            elapsed:opt(u64) wall:u64 reading_at:opt(at)
    ///            prompt:opt(u32) completion:opt(u32) context_at:opt(at) close:opt(close)
    ///            stalled_total:u32 stall_limit:opt(u32)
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
    ///          | 0x05 attempts:u32 stalled_total:u32 stall_limit:u32 at
    /// policy   = hooks:bool
    ///            phases:opt(research_tool:bytes hypothesis_tool:bytes count:u32 build:bytes*)
    ///            stall_limit:opt(u32)
    ///            memory:opt(name:bytes recall_limit:u32 commit_tool:bytes recall_tool:bytes) at
    /// phases   = count:u32 note* (research)  count:u32 note* (hypotheses)
    ///            missing:opt(research:bool hypothesis:bool)
    /// note     = kind:u8 number:u32 turn:u32 call:u32 record:digest field:bytes x3 at
    /// attempt  = number:u32 turn:u32 call:u32 gate:digest approach:digest answers:u32
    ///            cause:digest cause_text:bytes changes:digest changes_text:bytes
    ///            result:(0x01 pass:digest | 0x02 findings:digest)
    ///            moved:bool stalled:bool stalled_total:u32 gate_row:opt(u32) at
    /// memory   = op:u8 turn:u32 call:u32 text:bytes memory:digest
    ///            answer:opt(digest (0x01 entry:16 content:digest already_present:bool
    ///                             | 0x02 answer:digest count:u32 (entry:16 receipt:digest text:bytes)*))
    ///            at
    /// hooks    = count:u32 (turn:u32 attempt:u32 request_id:u64 at)*
    ///            count:u32 latency* (model)  count:u32 latency* (tools)
    /// latency  = turn:u32 index:u32 millis:u64 from:at to:at
    /// reset    = number:u32 turn:u32 facts:digest text:digest text_len:u64
    ///            budget_tokens:u64 budget_bytes:u64 cuts:u32 dropped_first:u32
    ///            dropped_last:u32 dropped:digest
    ///            memory:(0x01 | 0x02 memory:digest answer:digest | 0x03 memory:digest)
    ///            wrong:u32 restated:opt(at) at
    /// ```
    ///
    /// The tags of outcomes, refusals, endings and failure kinds are this
    /// encoding's own, listed in the code beside each match.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc(Vec::new());
        e.0.extend_from_slice(SITREP_MAGIC);
        let turned = self.policy.turns.is_some();
        let later = self
            .policy
            .turns
            .as_ref()
            .is_some_and(|t| !t.later_tools.is_empty());
        let text_yields = self.policy.turns.as_ref().is_some_and(|t| t.text_yields);
        e.u16(if later {
            SITREP_VERSION_LATER_TOOLS
        } else if text_yields {
            SITREP_VERSION_TEXT_YIELDS
        } else if turned {
            SITREP_VERSION_TURNS
        } else if self.slice.is_some() {
            SITREP_VERSION_SLICED
        } else {
            SITREP_VERSION
        });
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
        e.u32(s.stalled_total);
        e.opt(&s.stall_limit, |e, v| e.u32(*v));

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
                OpenItem::Stalled {
                    attempts,
                    stalled_total,
                    stall_limit,
                    at,
                } => {
                    e.u8(0x05);
                    e.u32(*attempts);
                    e.u32(*stalled_total);
                    e.u32(*stall_limit);
                    e.at(at);
                }
            }
        }

        // Packet LOOP-2 (version 2).
        let p = &self.policy;
        e.bool(p.hooks);
        e.opt(&p.phases, |e, ph| {
            e.bytes(&ph.research_tool);
            e.bytes(&ph.hypothesis_tool);
            e.count(ph.build_tools.len());
            for b in &ph.build_tools {
                e.bytes(b);
            }
        });
        e.opt(&p.stall_limit, |e, v| e.u32(*v));
        e.opt(&p.memory, |e, m| {
            e.bytes(&m.name);
            e.u32(m.recall_limit);
            e.bytes(&m.commit_tool);
            e.bytes(&m.recall_tool);
        });
        e.at(&p.at);

        for list in [&self.phases.research, &self.phases.hypotheses] {
            e.count(list.len());
            for n in list {
                e.u8(note_tag(n.kind));
                e.u32(n.number);
                e.u32(n.turn);
                e.u32(n.call);
                e.digest(&n.record);
                for f in &n.fields {
                    e.bytes(f);
                }
                e.at(&n.at);
            }
        }
        e.opt(&self.phases.missing, |e, m| {
            e.bool(m.research);
            e.bool(m.hypothesis);
        });

        e.count(self.attempts.len());
        for a in &self.attempts {
            e.u32(a.number);
            e.u32(a.turn);
            e.u32(a.call);
            e.digest(&a.gate);
            e.digest(&a.approach);
            e.u32(a.answers);
            e.digest(&a.cause);
            e.bytes(&a.cause_text);
            e.digest(&a.changes);
            e.bytes(&a.changes_text);
            put_gate_result(&mut e, &a.result);
            e.bool(a.moved);
            e.bool(a.stalled);
            e.u32(a.stalled_total);
            e.opt(&a.gate_row, |e, v| e.u32(*v));
            e.at(&a.at);
        }

        e.count(self.memory.len());
        for m in &self.memory {
            e.u8(op_tag(m.op));
            e.u32(m.turn);
            e.u32(m.call);
            e.bytes(&m.text);
            e.digest(&m.memory);
            e.opt(&m.answer, |e, (d, a)| {
                e.digest(d);
                put_memory_answer(e, a);
            });
            e.at(&m.at);
        }

        e.count(self.hooks.served.len());
        for s in &self.hooks.served {
            e.u32(s.turn);
            e.u32(s.attempt);
            e.u64(s.request_id);
            e.at(&s.at);
        }
        for list in [&self.hooks.model, &self.hooks.tools] {
            e.count(list.len());
            for l in list {
                put_latency(&mut e, l);
            }
        }

        // Packet CTX-1b (version 3).
        e.opt(&self.policy.reset, |e, r| {
            e.u16(r.trigger_permille);
            e.u16(r.budget_permille);
            e.u32(r.readback_limit);
            e.bytes(&r.restate_tool);
            e.opt(&r.report_recall_tool, |e, t| e.bytes(t));
        });
        e.count(self.resets.len());
        for r in &self.resets {
            e.u32(r.number);
            e.u32(r.turn);
            e.digest(&r.facts);
            e.digest(&r.text);
            e.u64(r.text_len);
            e.u64(r.budget_tokens);
            e.u64(r.budget_bytes);
            e.u32(r.cuts);
            e.u32(r.dropped_first);
            e.u32(r.dropped_last);
            e.digest(&r.dropped);
            put_reset_memory(&mut e, &r.memory);
            e.u32(r.wrong);
            e.opt(&r.restated, |e, a| e.at(a));
            e.at(&r.at);
        }
        // Packet CTX-3 (version 4: the slice; version 5: an option).
        let put_slice = |e: &mut Enc, sl: &SliceFact| {
            e.bytes(&sl.name);
            e.digest(&sl.decomposition);
            e.digest(&sl.slice);
            for rules in [&sl.interior, &sl.boundary, &sl.new] {
                e.count(rules.len());
                for r in rules {
                    e.bytes(r);
                }
            }
        };
        if turned {
            e.opt(&self.slice, |e, sl| put_slice(e, sl));
        } else if let Some(sl) = &self.slice {
            put_slice(&mut e, sl);
        }
        // Packet HAR-TURN (version 5 only).
        if let Some(t) = &self.policy.turns {
            e.bytes(&t.yield_tool);
            e.opt(&t.listed, |e, n| e.u32(*n));
            e.opt(&t.port, |e, n| e.bytes(n));
            e.count(self.user_turns.len());
            for u in &self.user_turns {
                e.u32(u.index);
                e.u32(u.after_turn);
                e.bytes(&u.text);
                e.digest(&u.digest);
                put_turn_from(&mut e, &u.from);
                e.at(&u.at);
            }
        }
        // Packet HAR-YIELD (version 6, and 7 as written).
        if text_yields || later {
            e.count(self.text_yields.len());
            for y in &self.text_yields {
                e.u32(y.turn);
                e.u32(y.user_turn);
                e.digest(&y.reply);
                e.u64(y.reply_len);
                e.u8(yield_next_tag(y.next));
                e.at(&y.at);
            }
        }
        // Packet HAR-LATE (version 7 only).
        if let (true, Some(t)) = (later, &self.policy.turns) {
            e.count(t.later_tools.len());
            for (name, from_turn) in &t.later_tools {
                e.bytes(name);
                e.u32(*from_turn);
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
        close,
        stalled_total,
        stall_limit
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
    same!(
        "policy",
        held.policy,
        d.policy,
        hooks,
        phases,
        stall_limit,
        memory,
        reset,
        turns,
        at
    );
    same_list("user_turns", &held.user_turns, &d.user_turns, |n, h, d| {
        same!(n, h, d, index, after_turn, text, digest, from, at);
        Ok(())
    })?;
    same_list(
        "text_yields",
        &held.text_yields,
        &d.text_yields,
        |n, h, d| {
            same!(n, h, d, turn, user_turn, reply, reply_len, next, at);
            Ok(())
        },
    )?;
    same_list("answers", &held.answers, &d.answers, |n, h, d| {
        same!(n, h, d, user_turn, turn, text, at);
        Ok(())
    })?;
    for (name, h, r) in [
        ("phases.research", &held.phases.research, &d.phases.research),
        (
            "phases.hypotheses",
            &held.phases.hypotheses,
            &d.phases.hypotheses,
        ),
    ] {
        same_list(name, h, r, |n, h, d| {
            same!(n, h, d, kind, number, turn, call, record, fields, at);
            Ok(())
        })?;
    }
    same!("phases", held.phases, d.phases, missing);
    same_list("attempts", &held.attempts, &d.attempts, |n, h, d| {
        same!(
            n,
            h,
            d,
            number,
            turn,
            call,
            gate,
            approach,
            answers,
            cause,
            cause_text,
            changes,
            changes_text,
            result,
            moved,
            stalled,
            stalled_total,
            gate_row,
            at
        );
        Ok(())
    })?;
    same_list("memory", &held.memory, &d.memory, |n, h, d| {
        same!(n, h, d, op, turn, call, text, memory, answer, at);
        Ok(())
    })?;
    same_list(
        "hooks.served",
        &held.hooks.served,
        &d.hooks.served,
        |n, h, d| {
            same!(n, h, d, turn, attempt, request_id, at);
            Ok(())
        },
    )?;
    for (name, h, r) in [
        ("hooks.model", &held.hooks.model, &d.hooks.model),
        ("hooks.tools", &held.hooks.tools, &d.hooks.tools),
    ] {
        same_list(name, h, r, |n, h, d| {
            same!(n, h, d, turn, index, millis, from, to);
            Ok(())
        })?;
    }
    same_list("resets", &held.resets, &d.resets, |n, h, d| {
        same!(
            n,
            h,
            d,
            number,
            turn,
            facts,
            text,
            text_len,
            budget_tokens,
            budget_bytes,
            cuts,
            dropped_first,
            dropped_last,
            dropped,
            memory,
            wrong,
            restated,
            at
        );
        Ok(())
    })?;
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

/// The fixed lines of the current user turn (packet HAR-TURN): its number,
/// where it came from, and its text quoted (a turn is not injected
/// unquoted, so no line of it can pass for the report's structure).
fn current_turn_text(facts: &SitrepFacts, tp: &TurnsPolicyFact) -> String {
    // Packet HAR-YIELD: under text yields the plan has no yield tool; the
    // line says what ends a turn instead.
    let ends = if tp.text_yields {
        "a reply with no tool call ends it".to_string()
    } else {
        format!("yield tool {}", quote(&tp.yield_tool))
    };
    let Some(u) = facts.user_turns.last() else {
        return format!("== current user turn: none received ({ends})\n");
    };
    let mut text = format!(
        "== current user turn {} of {} received ({ends}; {}; sha256={}, {} bytes; {})\n",
        u.index,
        facts.user_turns.len(),
        turn_source_text(tp),
        u.digest,
        u.text.len(),
        at_text(&u.at)
    );
    if u.index == 1 {
        text.push_str("  the goal above (the task) is the current user turn\n");
    } else {
        text.push_str(&format!("  {}\n", quote(&u.text)));
    }
    // Packet HAR-LATE: the tools as offered at this point, so a report
    // after a reset says which tools the next request carries.
    for (name, from_turn) in &tp.later_tools {
        let now = if u.index >= *from_turn {
            "offered now"
        } else {
            "not offered yet"
        };
        text.push_str(&format!(
            "  tool {} is offered from user turn {from_turn}: {now}\n",
            quote(name)
        ));
    }
    text
}

fn turn_source_text(tp: &TurnsPolicyFact) -> String {
    match (&tp.listed, &tp.port) {
        (Some(n), _) => format!("{n} turns listed in the plan after the task"),
        (None, Some(p)) => format!("turns from the port {}", quote(p)),
        (None, None) => "no turn source".to_string(),
    }
}

/// One earlier user turn (packet HAR-TURN).
fn user_turn_line(u: &UserTurnFact) -> String {
    let from = match &u.from {
        TurnFrom::Plan => "the plan".to_string(),
        TurnFrom::Port(id) => format!("the port sha256={id}"),
    };
    if u.index == 1 {
        return format!(
            "  user turn 1, the goal above (sha256={}); {}\n",
            u.digest,
            at_text(&u.at)
        );
    }
    format!(
        "  user turn {} after model turn {}, from {from} (sha256={}): {}; {}\n",
        u.index,
        u.after_turn,
        u.digest,
        quote(&u.text),
        at_text(&u.at)
    )
}

/// The worker's answer to one user turn.
fn answer_line(a: &AnswerFact) -> String {
    format!(
        "  user turn {}, answered in turn {}: {}; {}\n",
        a.user_turn,
        a.turn,
        quote(&a.text),
        at_text(&a.at)
    )
}

/// A text yield's line (packet HAR-YIELD): the same facts a yield call's
/// line states (the user turn, the reply's digest, what the source
/// answered), with the reply's length and the model turn.
fn text_yield_line(y: &TextYieldFact) -> String {
    format!(
        "  model turn {} yielded user turn {} with a reply holding no tool call; reply sha256={}, {} bytes; {}; {}\n",
        y.turn,
        y.user_turn,
        y.reply,
        y.reply_len,
        match y.next {
            YieldNext::Delivered => "the next user turn arrived",
            YieldNext::Ended => "no user turn was left",
            YieldNext::SourceFailed => "the turn source failed",
        },
        at_text(&y.at)
    )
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
        LoopOutcome::Stalled => "stalled".to_string(),
        LoopOutcome::ReportUnrenderable => "report_unrenderable".to_string(),
        LoopOutcome::ReadbackFailed => "readback_failed".to_string(),
        LoopOutcome::TurnsDone => "turns_done".to_string(),
        LoopOutcome::TurnSourceFailed => "turn_source_failed".to_string(),
        LoopOutcome::Halted => "halted".to_string(),
    }
}

fn refusal_name(r: &CallRefusal) -> String {
    match r {
        CallRefusal::UnknownTool => "unknown_tool".to_string(),
        CallRefusal::ArgsMalformed(f) => match f {
            ArgFault::NotJson => "args_not_json",
            ArgFault::NotObject => "args_not_object",
            ArgFault::DuplicateName => "args_duplicate_name",
            ArgFault::NotInForm => "args_not_in_form",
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
                SchemaWhy::Empty => "empty",
                SchemaWhy::NotListed => "not_listed",
                SchemaWhy::TooFew => "too_few",
                SchemaWhy::TooMany => "too_many",
                SchemaWhy::TooDeep => "too_deep",
                SchemaWhy::NumberForm => "number_form",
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
        CallRefusal::PhaseMissing {
            research,
            hypothesis,
        } => format!(
            "phase_missing{}{}",
            if *research { " research" } else { "" },
            if *hypothesis { " hypothesis" } else { "" }
        ),
        CallRefusal::SameApproach { earlier } => {
            format!("same_approach as attempt receipt sha256={earlier}")
        }
        CallRefusal::AttemptUnstated(f) => match f {
            AttemptFault::NamesNone => "attempt_names_none",
            AttemptFault::NoSuchAttempt => "attempt_no_such_attempt",
            AttemptFault::NoCause => "attempt_no_cause",
            AttemptFault::NoChange => "attempt_no_change",
        }
        .to_string(),
        CallRefusal::ReadbackDue { reset } => format!("readback_due reset={reset}"),
        CallRefusal::ReadbackWrong { reset, tries } => {
            format!("readback_wrong reset={reset} tries={tries}")
        }
        CallRefusal::ReadbackNotDue => "readback_not_due".to_string(),
        CallRefusal::NoSuchCut => "no_such_cut".to_string(),
        CallRefusal::PathRefused(f) => format!("path_refused {}", path_fault_name(f)),
        CallRefusal::GraphRefused { fault, entries } => format!(
            "graph_refused {} (graph of {entries} entries)",
            match fault {
                GraphFault::Malformed => "malformed_node",
                GraphFault::NoSuchNode => "no_such_node",
                GraphFault::NoSuchLink => "no_such_link",
            }
        ),
        CallRefusal::YieldBesideOthers => "yield_beside_others".to_string(),
        CallRefusal::NotYetOffered { from_turn } => {
            format!("not_yet_offered from_user_turn={from_turn}")
        }
        CallRefusal::RedesignDue { redesign } => format!("redesign_due redesign={redesign}"),
        CallRefusal::SameProposal { earlier } => {
            format!("same_proposal (earlier proposal sha256={earlier})")
        }
        CallRefusal::ProposalNotDue => "proposal_not_due".to_string(),
        CallRefusal::NotGranted => "not_granted".to_string(),
        CallRefusal::CodeRefused { fault, graph } => format!(
            "code_refused {} (code graph sha256={graph})",
            match fault {
                CodeFault::NoSuchFile => "no_such_file".to_string(),
                CodeFault::FileLevelOnly => "file_level_only".to_string(),
                CodeFault::NoSuchSymbol => "no_such_symbol".to_string(),
                CodeFault::Ambiguous { definitions } =>
                    format!("ambiguous definitions={definitions}"),
                CodeFault::Stale { key, content } =>
                    format!("stale file key sha256={key} content sha256={content}"),
                CodeFault::OutOfSlice => "out_of_slice".to_string(),
                CodeFault::TooLarge { bytes } => format!("too_large bytes={bytes}"),
                CodeFault::File(f) => format!("file {}", path_fault_name(f)),
            }
        ),
    }
}

/// The name of a path refusal (packet CTX-2).
pub(crate) fn path_fault_name(f: &PathFault) -> String {
    match f {
        PathFault::Absolute => "absolute".to_string(),
        PathFault::DotDot => "dot_dot".to_string(),
        PathFault::NotCanonical => "not_canonical".to_string(),
        PathFault::Escapes => "escapes_the_workspace".to_string(),
        PathFault::NotAFile => "not_a_file".to_string(),
        PathFault::Missing => "missing".to_string(),
        PathFault::TooLarge => "too_large".to_string(),
        PathFault::Unreadable => "unreadable".to_string(),
        PathFault::NotText { content } => format!("not_text content sha256={content}"),
        PathFault::LineRange { content, lines } => {
            format!("line_range lines={lines} content sha256={content}")
        }
        PathFault::Excluded => "excluded".to_string(),
        PathFault::SymlinkComponent => "symlink_component".to_string(),
        PathFault::OutOfSlice => "out_of_slice".to_string(),
    }
}

fn note_name(k: NoteKind) -> &'static str {
    match k {
        NoteKind::Research => "research",
        NoteKind::Hypothesis => "hypothesis",
    }
}

fn op_name(op: MemoryOp) -> &'static str {
    match op {
        MemoryOp::Commit => "commit",
        MemoryOp::Recall => "recall",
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
        CallOutcome::Noted { kind, record } => {
            format!("{} record kept; sha256={record}", note_name(*kind))
        }
        CallOutcome::Memory { op, memory, answer } => format!(
            "memory {} answered; memory sha256={memory}; answer sha256={answer}",
            op_name(*op)
        ),
        CallOutcome::MemoryFailed { op, memory } => format!(
            "memory {} could not answer; memory sha256={memory}",
            op_name(*op)
        ),
        CallOutcome::Restated { reset, next_step } => {
            format!("readback of reset {reset} matched; next step sha256={next_step}")
        }
        CallOutcome::ReportRecalled { facts, text } => {
            format!("report section recalled from sitrep={facts}; text sha256={text}")
        }
        CallOutcome::FileRead {
            path,
            key,
            content,
            first,
            last,
        } => format!(
            "read {} lines {first}..={last}; file key sha256={key}; content sha256={content}",
            quote(path)
        ),
        CallOutcome::GraphWalked {
            entries,
            graph,
            answer,
        } => format!(
            "graph walked; graph sha256={graph} ({entries} entries); answer sha256={answer}"
        ),
        CallOutcome::SymbolRead {
            path,
            name,
            key,
            content,
            graph,
            start,
            end,
        } => format!(
            "read symbol {} of {} bytes {start}..{end}; file key sha256={key}; content sha256={content}; code graph sha256={graph}",
            quote(name),
            quote(path)
        ),
        CallOutcome::SeamWalked {
            path,
            name,
            graph,
            answer,
            seams,
            listed,
        } => format!(
            "seams walked of symbol {} of {}; {listed} of {seams} listed; code graph sha256={graph}; answer sha256={answer}",
            quote(name),
            quote(path)
        ),
        CallOutcome::Yielded {
            user_turn,
            reply,
            next,
        } => format!(
            "yielded user turn {user_turn}; reply sha256={reply}; {}",
            match next {
                YieldNext::Delivered => "the next user turn arrived",
                YieldNext::Ended => "no user turn was left",
                YieldNext::SourceFailed => "the turn source failed",
            }
        ),
        CallOutcome::LibraryQueried {
            library,
            query,
            raw,
            answer,
            hits,
            shown,
        } => format!(
            "library queried; {shown} of {hits} hits shown; library sha256={library}; query sha256={query}; raw reply sha256={raw}; answer sha256={answer}"
        ),
        CallOutcome::LibraryFailed {
            library,
            query,
            fault,
        } => format!(
            "the library gave no answer ({}); library sha256={library}; query sha256={query}",
            fault.word()
        ),
        CallOutcome::Proposed { number, message } => format!(
            "the proposal of redesign {number} was sent; message sha256={message}"
        ),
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
            "  the chain has no Close entry: the run is still going (a report written at a reset) or was cut off; last {}\n",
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
        OpenItem::Stalled {
            attempts,
            stalled_total,
            stall_limit,
            at,
        } => format!(
            "  the run closed stalled: {stalled_total} of its {attempts} attempts at the gate stalled, the limit is {stall_limit}; {}\n",
            at_text(at)
        ),
    }
}

fn open_at(o: &OpenItem) -> At {
    match o {
        OpenItem::NoOutcome { at }
        | OpenItem::CallWithoutResult { at, .. }
        | OpenItem::FinishNotAccepted { at, .. }
        | OpenItem::ClosedWithoutFinish { at, .. }
        | OpenItem::Stalled { at, .. } => *at,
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

/// Who a report is for (packet GOV-ACT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// Every fact.
    Everything,
    /// What the worker reads after a reset under [`RunPolicy::lean_reset`]:
    /// no budget and no latency, no digest or chain entry but the goal's and
    /// a cut's, the number of resets but not their history, and none of the
    /// calls the readback itself made or refused; and, which no other report
    /// holds, its answers to the earlier user turns. The work graph's section
    /// (packet CTX-2) keeps its digests.
    Lean,
}

impl Shown {
    /// What the model reads under `policy`.
    pub fn to_the_model(policy: &RunPolicy) -> Shown {
        if policy.lean_reset {
            Shown::Lean
        } else {
            Shown::Everything
        }
    }
}

/// What the run used of its budget and what is left.
fn budget_lines(f: &SitrepFacts, turn_at: At, out: &mut Vec<(String, At)>) {
    let s = &f.standing;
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
}

/// The standing lines, each with the entry that proves it.
fn standing_lines(f: &SitrepFacts, shown: Shown) -> Vec<(String, At)> {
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
    if shown == Shown::Everything {
        budget_lines(f, turn_at, &mut out);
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
    let p = &f.policy;
    if p.hooks || p.phases.is_some() || p.stall_limit.is_some() || p.memory.is_some() {
        out.push((
            format!(
                "  policy: hooks {}; phases {}; attempts {}; memory {}; {}\n",
                if p.hooks { "on" } else { "off" },
                match &p.phases {
                    None => "none".to_string(),
                    Some(ph) => format!(
                        "research tool {}, hypothesis tool {}, build tools [{}]",
                        quote(&ph.research_tool),
                        quote(&ph.hypothesis_tool),
                        ph.build_tools
                            .iter()
                            .map(|b| quote(b))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                },
                match p.stall_limit {
                    None => "none".to_string(),
                    Some(l) => format!("stall limit {l}"),
                },
                match &p.memory {
                    None => "none".to_string(),
                    Some(m) => format!(
                        "{} (recall limit {}, commit tool {}, recall tool {})",
                        quote(&m.name),
                        m.recall_limit,
                        quote(&m.commit_tool),
                        quote(&m.recall_tool)
                    ),
                },
                at_text(&p.at)
            ),
            p.at,
        ));
    }
    if p.phases.is_some() {
        let ph = &f.phases;
        let latest = ph
            .research
            .iter()
            .chain(&ph.hypotheses)
            .map(|n| n.at)
            .max_by_key(|a| a.seq)
            .unwrap_or(p.at);
        out.push((
            format!(
                "  phases: {} research and {} hypothesis records held; {}; {}\n",
                ph.research.len(),
                ph.hypotheses.len(),
                match ph.missing {
                    None => "build tools allowed".to_string(),
                    Some(m) => format!(
                        "build tools refused until held:{}{}",
                        if m.research { " research" } else { "" },
                        if m.hypothesis { " hypothesis" } else { "" }
                    ),
                },
                at_text(&latest)
            ),
            latest,
        ));
    }
    if let Some(limit) = s.stall_limit {
        let at = f.attempts.last().map_or(p.at, |a| a.at);
        out.push((
            format!(
                "  attempts at the gate: {}, {} stalled of a limit of {limit}; {}\n",
                f.attempts.len(),
                s.stalled_total,
                at_text(&at)
            ),
            at,
        ));
    }
    out
}

fn reset_line(r: &ResetFact) -> String {
    format!(
        "  reset {} (turn {}): facts sha256={}; report sha256={} ({} of {} bytes, {} tokens at {REPORT_BYTES_PER_TOKEN} bytes each, {} cut sections); dropped messages {}..={} (span sha256={}); memory {}; readback {}; {}\n",
        r.number,
        r.turn,
        r.facts,
        r.text,
        r.text_len,
        r.budget_bytes,
        r.budget_tokens,
        r.cuts,
        r.dropped_first,
        r.dropped_last,
        r.dropped,
        match r.memory {
            ResetMemory::None => "none".to_string(),
            ResetMemory::Committed { memory, answer } => {
                format!("committed (memory sha256={memory}, answer sha256={answer})")
            }
            ResetMemory::Failed { memory } => {
                format!("failed (memory sha256={memory})")
            }
        },
        match &r.restated {
            Some(at) => format!("matched after {} wrong, {}", r.wrong, at_text(at)),
            None => format!("due, {} wrong", r.wrong),
        },
        at_text(&r.at)
    )
}

fn attempt_row_line(a: &AttemptFact) -> String {
    format!(
        "  attempt {}: {}, {}{}; gate row {}; entry {}\n",
        a.number,
        verdict_name(a.verdict()),
        if a.moved { "moved" } else { "not moved" },
        if a.stalled {
            format!(", stalled ({})", a.stalled_total)
        } else {
            String::new()
        },
        a.gate_row
            .map_or_else(|| "none (no turn receipt)".to_string(), |r| r.to_string()),
        a.at.seq
    )
}

fn attempt_detail_line(a: &AttemptFact) -> String {
    format!(
        "  attempt {} (turn {} call {}) answers {}: cause {}; changes {}; approach sha256={}; {}; {}\n",
        a.number,
        a.turn,
        a.call,
        a.answers,
        quote(&a.cause_text),
        quote(&a.changes_text),
        a.approach,
        match a.result {
            GateResult::Passed(d) => format!("passed, pass receipt sha256={d}"),
            GateResult::Failed(d) => format!("failed, findings sha256={d}"),
        },
        at_text(&a.at)
    )
}

fn note_line(n: &NoteFact) -> String {
    let names = note_fields(n.kind);
    format!(
        "  {} {} (turn {} call {}): {}: {}; {}: {}; {}: {}; sha256={}; {}\n",
        note_name(n.kind),
        n.number,
        n.turn,
        n.call,
        String::from_utf8_lossy(names[0]),
        quote(&n.fields[0]),
        String::from_utf8_lossy(names[1]),
        quote(&n.fields[1]),
        String::from_utf8_lossy(names[2]),
        quote(&n.fields[2]),
        n.record,
        at_text(&n.at)
    )
}

fn memory_line(m: &MemoryFact) -> String {
    let answered = match &m.answer {
        None => "the memory could not answer (its words are not in the chain)".to_string(),
        Some((
            d,
            MemoryAnswer::Committed {
                entry,
                content,
                already_present,
            },
        )) => format!(
            "entry {} {}; content sha256={content}; answer sha256={d}",
            hex(entry),
            if *already_present {
                "already held"
            } else {
                "new"
            }
        ),
        Some((d, MemoryAnswer::Recalled { answer, hits })) => format!(
            "{} hits [{}]; memory answer sha256={answer}; answer sha256={d}",
            hits.len(),
            hits.iter()
                .map(|h| format!("{} {}", hex(&h.entry), quote(&h.text)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    format!(
        "  turn {} call {} {} {}: {}; memory sha256={}; {}\n",
        m.turn,
        m.call,
        op_name(m.op),
        quote(&m.text),
        answered,
        m.memory,
        at_text(&m.at)
    )
}

fn served_line(s: &ServedFact) -> String {
    format!(
        "  turn {} model attempt {}: request id {}; {}\n",
        s.turn,
        s.attempt,
        s.request_id,
        at_text(&s.at)
    )
}

fn latency_line(what: &str, l: &LatencyFact) -> String {
    format!(
        "  turn {} {what} {}: {} ms, between entries {} and {}\n",
        l.turn, l.index, l.millis, l.from.seq, l.to.seq
    )
}

/// The byte offset of the first line of `text` that could be taken for the
/// report's own structure: a line (after a line feed or a carriage return,
/// or at the start) that begins `== ` or `SITUATION REPORT`.
fn framing_line(text: &[u8]) -> Option<usize> {
    let starts = std::iter::once(0).chain(
        text.iter()
            .enumerate()
            .filter(|(_, b)| **b == b'\n' || **b == b'\r')
            .map(|(i, _)| i + 1),
    );
    for start in starts {
        let line = &text[start..];
        if line.starts_with(b"== ") || line.starts_with(b"SITUATION REPORT") {
            return Some(start);
        }
    }
    None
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

/// The sections of the report after its fixed part, in the order they are
/// rendered, each item with its index in the facts' list for that section.
fn sections(facts: &SitrepFacts, shown: Shown) -> Vec<Section> {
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
    // Packet HAR-TURN: the user turns before the current one, newest first.
    if facts.policy.turns.is_some() {
        let earlier = facts.user_turns.len().saturating_sub(1);
        sections.push(Section {
            name: "user_turns",
            title: "earlier user turns of the session, newest first".to_string(),
            items: facts.user_turns[..earlier]
                .iter()
                .enumerate()
                .rev()
                .map(|(i, u)| (i, user_turn_line(u), u.at))
                .collect(),
        });
    }
    if facts.policy.turns.is_some() && shown == Shown::Lean {
        sections.push(Section {
            name: "answers",
            title: "what you answered the earlier user turns, newest first".to_string(),
            items: facts
                .answers
                .iter()
                .enumerate()
                .rev()
                .map(|(i, a)| (i, answer_line(a), a.at))
                .collect(),
        });
    }
    // Packet HAR-YIELD: the replies that yielded, newest first.
    if facts.policy.turns.as_ref().is_some_and(|t| t.text_yields) {
        sections.push(Section {
            name: "text_yields",
            title: "replies with no tool call that yielded a user turn, newest first".to_string(),
            items: facts
                .text_yields
                .iter()
                .enumerate()
                .rev()
                .map(|(i, y)| (i, text_yield_line(y), y.at))
                .collect(),
        });
    }
    let failures = facts.failures();
    // The readback's own calls say nothing of the work.
    let told = |c: &CallFact| shown == Shown::Everything || !is_readback(&c.outcome);
    sections.push(Section {
        name: "failures",
        title: "most recent failures, newest first".to_string(),
        items: failures
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, f)| match f {
                FailureRef::Call(c) => told(&facts.calls[*c]),
                FailureRef::Model(_) => true,
            })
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
    if facts.policy.stall_limit.is_some() {
        sections.push(Section {
            name: "attempts",
            title: "attempts at the gate, what each answers and changes, newest first".to_string(),
            items: facts
                .attempts
                .iter()
                .enumerate()
                .rev()
                .map(|(i, a)| (i, attempt_detail_line(a), a.at))
                .collect(),
        });
    }
    if facts.policy.phases.is_some() {
        sections.push(Section {
            name: "phases.hypotheses",
            title: "hypothesis records, newest first".to_string(),
            items: facts
                .phases
                .hypotheses
                .iter()
                .enumerate()
                .rev()
                .map(|(i, n)| (i, note_line(n), n.at))
                .collect(),
        });
        sections.push(Section {
            name: "phases.research",
            title: "research records, newest first".to_string(),
            items: facts
                .phases
                .research
                .iter()
                .enumerate()
                .rev()
                .map(|(i, n)| (i, note_line(n), n.at))
                .collect(),
        });
    }
    if facts.policy.memory.is_some() {
        sections.push(Section {
            name: "memory",
            title: "memory calls, newest first".to_string(),
            items: facts
                .memory
                .iter()
                .enumerate()
                .rev()
                .map(|(i, m)| (i, memory_line(m), m.at))
                .collect(),
        });
    }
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
        items: standing_lines(facts, shown)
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
            .filter(|(_, c)| told(c))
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
    if facts.policy.hooks && shown == Shown::Everything {
        sections.push(Section {
            name: "hooks.served",
            title: "request ids the server gave, newest first".to_string(),
            items: facts
                .hooks
                .served
                .iter()
                .enumerate()
                .rev()
                .map(|(i, s)| (i, served_line(s), s.at))
                .collect(),
        });
        sections.push(Section {
            name: "hooks.model",
            title: "model attempt latencies, newest first".to_string(),
            items: facts
                .hooks
                .model
                .iter()
                .enumerate()
                .rev()
                .map(|(i, l)| (i, latency_line("model attempt", l), l.to))
                .collect(),
        });
        sections.push(Section {
            name: "hooks.tools",
            title: "call latencies, newest first".to_string(),
            items: facts
                .hooks
                .tools
                .iter()
                .enumerate()
                .rev()
                .map(|(i, l)| (i, latency_line("call", l), l.to))
                .collect(),
        });
    }

    if shown == Shown::Lean {
        for item in sections.iter_mut().flat_map(|s| s.items.iter_mut()) {
            item.1 = lean_line(&item.1);
        }
    }
    sections
}

/// A call that was a readback, or that the loop refused because of one.
fn is_readback(outcome: &CallOutcome) -> bool {
    matches!(
        outcome,
        CallOutcome::Restated { .. }
            | CallOutcome::Refused(
                CallRefusal::ReadbackDue { .. }
                    | CallRefusal::ReadbackWrong { .. }
                    | CallRefusal::ReadbackNotDue
            )
    )
}

/// The text the harness injects after a reset, at most `budget_bytes`
/// bytes. Order: a header, the goal, the current user turn (turn policy),
/// the slice, the gate table, under an attempt policy one compact line per
/// attempt at the gate (number, verdict, moved or stalled), and the resets
/// (reset policy): these are never cut. Then open items, the earlier user
/// turns, the text yields, the most recent failures, and (packet LOOP-2,
/// each only under the policy that makes it) the attempts' cause and
/// changes, the hypothesis records, the research records and the memory
/// calls; then the verifier's findings, the standing, archives, commands,
/// every call, every model failure and (under hooks) the request ids and
/// latencies. The lists are newest first, but the open items and the
/// standing keep their record order.
///
/// A goal with a line that begins `== ` or `SITUATION REPORT` is refused,
/// naming its byte offset (see the module documentation).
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
    render_with(facts, None, budget_bytes, Shown::Everything)
}

/// The sections of a report: under a graph policy (packet CTX-2), the
/// work graph section first among those that may be cut, then the others.
fn sections_with(facts: &SitrepFacts, graph: Option<&GraphSection>, shown: Shown) -> Vec<Section> {
    let mut all = Vec::new();
    if let Some(g) = graph {
        all.push(Section {
            name: "work_graph",
            title: g.title.clone(),
            items: g.items.clone(),
        });
    }
    all.extend(sections(facts, shown));
    all
}

/// [`render`] with the work graph section of a reset under a graph policy
/// (packet CTX-2), for the reader `shown` names (packet GOV-ACT). Without a
/// graph, showing everything, it is [`render`], byte for byte.
pub fn render_with(
    facts: &SitrepFacts,
    graph: Option<&GraphSection>,
    budget_bytes: usize,
    shown: Shown,
) -> Result<Rendered, OmError> {
    let digest = facts.digest();
    let goal_text = std::str::from_utf8(&facts.goal.text).map_err(|_| {
        refuse(
            "the goal is not UTF-8 and cannot be injected as text",
            format!("goal_sha256={}", facts.goal.digest),
        )
    })?;
    if let Some(offset) = framing_line(&facts.goal.text) {
        return Err(refuse(
            "the goal holds a line the report's structure could be mistaken for (it begins \"== \" or \"SITUATION REPORT\") and is injected unquoted",
            format!("byte_offset={offset}, goal_sha256={}", facts.goal.digest),
        ));
    }
    let mut fixed = String::new();
    if shown == Shown::Lean {
        fixed.push_str(&format!(
            "SITUATION REPORT, harness facts\nThe earlier messages were dropped and this report stands for them.{}\n== goal (sha256={}, {} bytes)\n",
            facts.policy.reset.as_ref().map_or(String::new(), |r| format!(
                " Call {} first; other calls may follow it in the same reply.",
                quote(&r.restate_tool)
            )),
            facts.goal.digest,
            facts.goal.text.len()
        ));
    } else {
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
    }
    fixed.push_str(goal_text);
    fixed.push('\n');
    // Packet HAR-TURN: the user turn the model is answering now, restated
    // every time and never cut; the earlier ones are the cuttable section
    // `user_turns`. Turn 1 is the goal above.
    if let Some(tp) = &facts.policy.turns {
        let text = current_turn_text(facts, tp);
        fixed.push_str(&match shown {
            Shown::Everything => text,
            Shown::Lean => text.split_inclusive('\n').map(lean_line).collect(),
        });
    }
    if let Some(sl) = &facts.slice {
        fixed.push_str(&format!(
            "== slice {} (decomposition sha256={}, slice sha256={}): read only its interior (yours to change) and boundary (read only) paths\n",
            quote(&sl.name),
            sl.decomposition,
            sl.slice
        ));
        for (kind, rules) in [
            ("interior", &sl.interior),
            ("boundary", &sl.boundary),
            ("new", &sl.new),
        ] {
            for r in rules {
                fixed.push_str(&format!("  {kind} {}\n", quote(r)));
            }
        }
    }
    if facts.gates.finish_tool.is_empty() {
        // Packet HAR-SUITE-TOOLS: the plan declares no finish tool, and the
        // line names none.
        fixed.push_str(&format!(
            "== gate table: no gate: the session ends when the user's turns end ({} attempts)\n",
            facts.gates.rows.len()
        ));
    } else {
        fixed.push_str(&format!(
            "== gate table: finish tool {}, {} ({} attempts)\n",
            quote(&facts.gates.finish_tool),
            match &facts.gates.verifier {
                Some(v) => format!("verifier {}", quote(v)),
                None => "no verifier: a finish is a claim, not judged".to_string(),
            },
            facts.gates.rows.len()
        ));
    }
    for r in &facts.gates.rows {
        let line = gate_line(r);
        fixed.push_str(&match shown {
            Shown::Everything => line,
            Shown::Lean => lean_line(&line),
        });
    }
    if let Some(limit) = facts.policy.stall_limit {
        fixed.push_str(&format!(
            "== attempts at the gate ({}; {} stalled, limit {limit})\n",
            facts.attempts.len(),
            facts.standing.stalled_total
        ));
        for a in &facts.attempts {
            fixed.push_str(&attempt_row_line(a));
        }
    }
    if let Some(r) = &facts.policy.reset {
        fixed.push_str(&format!(
            "== resets ({}; restate tool {}, readback limit {}{})\n",
            facts.resets.len(),
            quote(&r.restate_tool),
            r.readback_limit,
            match &r.report_recall_tool {
                Some(t) => format!("; recall a cut section with {}(cut=\"sitrep=<facts> <section>[<first>..=<last>]\")", quote(t)),
                None => "; no report recall tool".to_string(),
            }
        ));
        if shown == Shown::Everything {
            for reset in &facts.resets {
                fixed.push_str(&reset_line(reset));
            }
        }
    }

    let sections = sections_with(facts, graph, shown);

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

// ----------------------------------------------------------------- recall

/// A cut reference as the report prints it:
/// `sitrep=<64 hex> <section>[<first>..=<last>]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutRef {
    pub facts: Digest32,
    pub section: String,
    pub first: usize,
    pub last: usize,
}

/// Lowercase hex of 32 bytes, or `None`.
fn parse_hex32(text: &str) -> Option<Digest32> {
    om_ir::digest::unhex(text).map(Digest32)
}

/// Reads a cut reference, exactly: no space but the one after the digest,
/// lowercase hex, decimal indices with `first <= last`. Refuses anything
/// else, naming what it expected.
pub fn parse_cut(text: &[u8]) -> Result<CutRef, String> {
    let bad = || {
        "expected sitrep=<64 lowercase hex> <section>[<first>..=<last>], as a cut line prints it"
            .to_string()
    };
    let text = std::str::from_utf8(text).map_err(|_| bad())?;
    let rest = text.strip_prefix("sitrep=").ok_or_else(bad)?;
    let (hex, rest) = rest.split_once(' ').ok_or_else(bad)?;
    let facts = parse_hex32(hex).ok_or_else(bad)?;
    let (section, range) = rest.split_once('[').ok_or_else(bad)?;
    let range = range.strip_suffix(']').ok_or_else(bad)?;
    let (a, b) = range.split_once("..=").ok_or_else(bad)?;
    let number = |t: &str| {
        if t.is_empty() || !t.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        t.parse::<usize>().ok()
    };
    let (Some(first), Some(last)) = (number(a), number(b)) else {
        return Err(bad());
    };
    if section.is_empty() || first > last {
        return Err(bad());
    }
    Ok(CutRef {
        facts,
        section: section.to_string(),
        first,
        last,
    })
}

/// The lines of section `name` whose indices in the facts are
/// `first..=last`, uncut, in the order the report keeps them (packet
/// CTX-1b: the recall a cut line names). `graph` is the work graph section
/// of a report that holds one (packet CTX-2), and `shown` is what the report
/// was rendered with, so a cut names the same lines here. Refuses a section
/// the report does not have, or indices past its end.
pub fn recall_section_with(
    facts: &SitrepFacts,
    graph: Option<&GraphSection>,
    name: &str,
    first: usize,
    last: usize,
    shown: Shown,
) -> Result<String, OmError> {
    let all = sections_with(facts, graph, shown);
    let Some(section) = all.iter().find(|s| s.name == name) else {
        return Err(refuse(
            "the report has no section of that name",
            format!(
                "section={name}, sections={}",
                all.iter().map(|s| s.name).collect::<Vec<_>>().join(",")
            ),
        ));
    };
    let count = section.items.iter().map(|i| i.0 + 1).max().unwrap_or(0);
    if first > last || last >= count {
        return Err(refuse(
            "the indices are past the end of the section",
            format!("section={name}, first={first}, last={last}, items={count}"),
        ));
    }
    let mut text = header_line(section);
    for item in &section.items {
        if (first..=last).contains(&item.0) {
            text.push_str(&item.1);
        }
    }
    Ok(text)
}

/// Reads a restate call's four strings (packet CTX-1b) into a
/// [`Restated`]. The goal is `sha256=<64 lowercase hex>` (the digest form)
/// or the goal's text; `gates` is a comma-separated list of
/// `<attempt>=pass|fail|not_judged`; `attempts` of
/// `<number>=pass|fail`, with `/stalled` after a stalled one; either list
/// may be empty. Spaces around an item are allowed. A malformed item is
/// refused naming it: the loop counts that as a wrong readback.
pub fn parse_restated(
    goal: &[u8],
    gates: &[u8],
    attempts: &[u8],
    next_step: &[u8],
) -> Result<Restated, String> {
    let goal = match std::str::from_utf8(goal)
        .ok()
        .and_then(|g| g.strip_prefix("sha256="))
        .and_then(parse_hex32)
    {
        Some(d) => RestatedGoal::Digest(d),
        None => RestatedGoal::Text(goal.to_vec()),
    };
    let items = |field: &str, bytes: &[u8]| -> Result<Vec<(u32, String)>, String> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| format!("{field} is not UTF-8"))?
            .trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        text.split(',')
            .map(|item| {
                let item = item.trim();
                let (n, v) = item
                    .split_once('=')
                    .ok_or_else(|| format!("{field} item {item:?} has no '='"))?;
                let n = n
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| format!("{field} item {item:?} does not start with a number"))?;
                Ok((n, v.trim().to_string()))
            })
            .collect()
    };
    let verdict = |field: &str, v: &str| match v {
        "pass" => Ok(GateVerdict::Pass),
        "fail" => Ok(GateVerdict::Fail),
        "not_judged" | "not judged" => Ok(GateVerdict::NotJudged),
        other => Err(format!(
            "{field} verdict {other:?} is not pass, fail or not_judged"
        )),
    };
    let mut restated_gates = Vec::new();
    for (attempt, v) in items("gates", gates)? {
        restated_gates.push(RestatedGate {
            attempt,
            verdict: verdict("gates", &v)?,
        });
    }
    let mut restated_attempts = Vec::new();
    for (number, v) in items("attempts", attempts)? {
        let (v, stalled) = match v.strip_suffix("/stalled") {
            Some(head) => (head.to_string(), true),
            None => (v, false),
        };
        restated_attempts.push(RestatedAttempt {
            number,
            verdict: verdict("attempts", &v)?,
            stalled,
        });
    }
    let next_step = std::str::from_utf8(next_step)
        .map_err(|_| "next_step is not UTF-8".to_string())?
        .to_string();
    Ok(Restated {
        goal,
        gates: restated_gates,
        attempts: restated_attempts,
        next_step,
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
    /// The finish attempt ([`GateRow::attempt`]).
    pub attempt: u32,
    pub verdict: GateVerdict,
}

/// One attempt at the gate as the model restated it (packet LOOP-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestatedAttempt {
    /// The attempt at the gate ([`AttemptFact::number`]).
    pub number: u32,
    pub verdict: GateVerdict,
    pub stalled: bool,
}

/// What the model restates right after a reset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Restated {
    pub goal: RestatedGoal,
    /// Every finish attempt, in order.
    pub gates: Vec<RestatedGate>,
    /// Every attempt at the gate (`Attempt` entries), in order: empty for a
    /// plan with no attempt policy.
    pub attempts: Vec<RestatedAttempt>,
    /// The model's next step, free text. Never compared.
    pub next_step: String,
}

/// Judges a restate call's strings, `[goal, gates, attempts, next_step]`,
/// against the facts of the reset it reads back: [`parse_restated`], then
/// [`readback`]. Under a lean reset a list with nothing in it may be the
/// word `none`: a tool-call parser on the way was seen to garble empty
/// strings, and three such readbacks ended a run (PR-GOV-2, first pilot).
pub(crate) fn judge_restated(
    facts: &SitrepFacts,
    shown: Shown,
    [goal, gates, attempts, next_step]: [&[u8]; 4],
) -> Result<(), String> {
    let list = |l: &[u8]| -> Vec<u8> {
        if shown == Shown::Lean && l.trim_ascii() == b"none" {
            Vec::new()
        } else {
            l.to_vec()
        }
    };
    parse_restated(goal, &list(gates), &list(attempts), next_step)
        .and_then(|r| readback(facts, &r).map_err(|e| e.to_string()))
}

/// Compares a restatement with the facts. The goal must be the goal's bytes
/// exactly or its SHA-256 (see the module documentation for why nothing
/// looser); the gate table must list every finish attempt of the record, in
/// order, with its verdict, and nothing else; the attempts likewise, each
/// with its verdict and whether it stalled. Every difference is named in
/// the one refusal. The next step is not compared.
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
    let recorded = &facts.attempts;
    for (i, a) in recorded.iter().enumerate() {
        match restated.attempts.iter().position(|r| r.number == a.number) {
            None => diffs.push(format!(
                "attempt {} missing (recorded {}{})",
                a.number,
                verdict_name(a.verdict()),
                if a.stalled { ", stalled" } else { "" }
            )),
            Some(p) => {
                let r = restated.attempts[p];
                if r.verdict != a.verdict() {
                    diffs.push(format!(
                        "attempt {} restated {} recorded {}",
                        a.number,
                        verdict_name(r.verdict),
                        verdict_name(a.verdict())
                    ));
                }
                if r.stalled != a.stalled {
                    diffs.push(format!(
                        "attempt {} restated stalled={} recorded stalled={}",
                        a.number, r.stalled, a.stalled
                    ));
                }
                if p != i {
                    diffs.push(format!(
                        "attempt {} restated at position {p}, recorded at {i}",
                        a.number
                    ));
                }
            }
        }
    }
    for (j, r) in restated.attempts.iter().enumerate() {
        if !recorded.iter().any(|a| a.number == r.number) {
            diffs.push(format!("attempt {} restated and not recorded", r.number));
        } else if restated.attempts[..j].iter().any(|x| x.number == r.number) {
            diffs.push(format!("attempt {} restated twice", r.number));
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
