//! The rows of the projection, as typed values, and how they go into and come
//! out of the file.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18). No
//! source file is carried.
//!
//! A [`Projection`] is everything a set of run folders says, as rows. It is
//! built by [`crate::project::project_folder`] from a verified chain, written
//! by [`Projection::insert`], and read back by [`Projection::load`]. The two
//! halves of [`crate::verify`] are the same value built two ways, compared.
//! Every row type orders by its whole content, so a projection has one
//! canonical order and two of them are equal exactly when they hold the same
//! rows.

use crate::schema::{db_err, refuse};
use om_ir::digest::Digest32;
use om_ir::OmError;
use rusqlite::{params, Connection, Row, Transaction};

/// What the loop decided, as a closed set. The word of each is
/// [`DecisionKind::name`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecisionKind {
    /// The run opened. `arg` is the context window.
    Open,
    /// One archive step was taken (packet PH-1). `arg` is the messages moved.
    Archive,
    /// A call with a side effect was about to be made (the `Intent` entry).
    /// `choice` is `process` or `tool`; `arg` is the call index.
    Intent,
    /// The shape of a turn: `normal`, or `summary` after the wall budget.
    TurnShape,
    /// A notice was put before the request. `choice` names it.
    NoticeLead,
    /// A notice was put after the turn. `choice` names it.
    NoticeTail,
    /// A model attempt failed and another was made. `choice` is the failure
    /// kind; `arg` the attempt that failed (from 1).
    ModelRetry,
    /// A model attempt failed and the run gave up on the turn.
    ModelGaveUp,
    /// A call was refused by the loop; `choice` is the reason.
    CallRefused,
    /// A call was refused at the capability gate or for want of an executor.
    CallGated,
    /// A call was made and ended; `choice` is how it ended.
    CallRan,
    /// A call was made and the executor could not do it.
    CallExecutorFailed,
    /// A `finish` was accepted; `choice` is `claimed`, or `passed` when a
    /// verifier passed it.
    FinishAccepted,
    /// A `finish` the verifier refused; the run went on.
    FinishRefused,
    /// A recall was answered from the archive (`choice` `served`, `arg` the
    /// message index) or from a reset's report (`choice` `report`, packet
    /// CTX-1b).
    RecallServed,
    /// A typed research or hypothesis record was kept (packet LOOP-2).
    /// `choice` is `research` or `hypothesis`.
    NoteKept,
    /// The memory port answered (packet LOOP-2). `choice` is `commit` or
    /// `recall`.
    MemoryAnswered,
    /// The memory port could not answer. `choice` is `commit` or `recall`.
    MemoryFailed,
    /// The library port answered a query (packet LIB-PORT). `choice` is
    /// `queried`; `arg` is the hits of the answer.
    LibraryAnswered,
    /// The library port gave no usable answer. `choice` is the fault's
    /// word: `unreachable`, `tls_refused`, `refused`, `bad_reply` or
    /// `not_asked`.
    LibraryFailed,
    /// An attempt at the gate was measured (packet LOOP-2, the `Attempt`
    /// entry). `choice` is `passed`, `moved`, `not_moved` or `stalled`;
    /// `arg` is the attempt's number.
    Attempt,
    /// The window was reset to a situation report (packet CTX-1b, the `Reset`
    /// entry). `choice` is `committed`, `commit_failed` or `no_memory`, what
    /// became of the report at the memory port; `arg` is the reset's number.
    Reset,
    /// The readback after a reset matched the report (packet CTX-1b).
    /// `arg` is the reset's number.
    ReadbackOk,
    /// A call was refused by the readback gate (packet CTX-1b). `choice` is
    /// `readback_due` (another tool was called first; `arg` the reset),
    /// `readback_wrong` (the readback did not match; `arg` the wrong tries so
    /// far) or `readback_not_due` (no readback was due).
    ReadbackRefused,
    /// A workspace file was read (packet CTX-2). `choice` is `read` (the
    /// agent asked for a version no reset had handed in) or `asked` (it
    /// asked again for a version a reset had already handed in); `arg` is
    /// the last line shown. Handed in and asked for are kept apart.
    FileRead,
    /// A reset under a graph policy handed files in (packet CTX-2, the
    /// `Handed` entry). `choice` is `handed`; `arg` is how many files were
    /// pinned (the files cut are counted in `arg` of no row: their keys are
    /// in the entry).
    FilesHanded,
    /// A graph walk was answered (packet CTX-2). `arg` is the number of
    /// chain entries the graph was built from.
    GraphWalked,
    /// One symbol was read through the code graph (packet CODE-4).
    /// `choice` is `read`; `arg` is the symbol's length in bytes.
    SymbolRead,
    /// A seam walk was answered from the code graph (packet CODE-4).
    /// `choice` is `walked`; `arg` is the number of seams the graph gave
    /// (the answer lists at most the plan's bound of them).
    SeamWalked,
    /// A user turn arrived (packet HAR-TURN, the `UserTurn` entry). `choice`
    /// is `task` (turn 1, the plan's task), `listed` (a turn the plan lists)
    /// or `port` (a turn the turn port gave); `arg` is the turn's index.
    UserTurn,
    /// The model yielded the turn (packet HAR-TURN). `choice` is
    /// `delivered` (the next user turn followed), `ended` (no turn was left)
    /// or `source_failed`; `arg` is the user turn the yield answered.
    Yielded,
    /// A reply with no tool call yielded the user turn (packet HAR-YIELD,
    /// the `TextYield` entry). `choice` and `arg` as for [`Self::Yielded`];
    /// there is no call, so no `tool_call` row.
    TextYielded,
    /// The request of this model turn is the first to offer a tool the
    /// plan offers only from a later user turn (packet HAR-LATE): the tool
    /// list changed here, and with it the prompt's prefix. `choice` is
    /// `added`; `arg` is the number of tools added; inputs are the request
    /// and the SHA-256 of each added tool's name.
    ToolsOffered,
    /// A redesign began (packet COORD-1, the `Redesign` entry). `choice` is
    /// its trigger, `stall_limit`, `same_approach` or `ordered`; `arg` is
    /// the redesign's number; an order's message digest is its input.
    Redesign,
    /// A call of the propose tool sent a proposal (packet COORD-1).
    /// `choice` is `proposed`; `arg` is the redesign's number; the input is
    /// the message's digest.
    Proposed,
    /// A message went up the bus (packet COORD-1, the `Outbox` entry).
    /// `choice` is `proposal`; `arg` is its sequence number; the input is
    /// the message's digest.
    BusSent,
    /// A message was taken in from the bus (packet COORD-1, the `Inbox`
    /// entry). `choice` is `answer`, `nudge`, `order` or `cancel`; `arg` is
    /// its sequence number; the input is the message's digest.
    BusTaken,
    /// The run closed. `choice` is the outcome.
    Close,
}

impl DecisionKind {
    /// Every kind, in the order the enum declares them.
    pub const ALL: [DecisionKind; 38] = [
        DecisionKind::Open,
        DecisionKind::Archive,
        DecisionKind::Intent,
        DecisionKind::TurnShape,
        DecisionKind::NoticeLead,
        DecisionKind::NoticeTail,
        DecisionKind::ModelRetry,
        DecisionKind::ModelGaveUp,
        DecisionKind::CallRefused,
        DecisionKind::CallGated,
        DecisionKind::CallRan,
        DecisionKind::CallExecutorFailed,
        DecisionKind::FinishAccepted,
        DecisionKind::FinishRefused,
        DecisionKind::RecallServed,
        DecisionKind::NoteKept,
        DecisionKind::MemoryAnswered,
        DecisionKind::MemoryFailed,
        DecisionKind::LibraryAnswered,
        DecisionKind::LibraryFailed,
        DecisionKind::Attempt,
        DecisionKind::Reset,
        DecisionKind::ReadbackOk,
        DecisionKind::ReadbackRefused,
        DecisionKind::FileRead,
        DecisionKind::FilesHanded,
        DecisionKind::GraphWalked,
        DecisionKind::SymbolRead,
        DecisionKind::SeamWalked,
        DecisionKind::UserTurn,
        DecisionKind::Yielded,
        DecisionKind::TextYielded,
        DecisionKind::ToolsOffered,
        DecisionKind::Redesign,
        DecisionKind::Proposed,
        DecisionKind::BusSent,
        DecisionKind::BusTaken,
        DecisionKind::Close,
    ];

    /// The word stored in the file.
    pub fn name(self) -> &'static str {
        match self {
            DecisionKind::Open => "open",
            DecisionKind::Archive => "archive",
            DecisionKind::Intent => "intent",
            DecisionKind::TurnShape => "turn_shape",
            DecisionKind::NoticeLead => "notice_lead",
            DecisionKind::NoticeTail => "notice_tail",
            DecisionKind::ModelRetry => "model_retry",
            DecisionKind::ModelGaveUp => "model_gave_up",
            DecisionKind::CallRefused => "call_refused",
            DecisionKind::CallGated => "call_gated",
            DecisionKind::CallRan => "call_ran",
            DecisionKind::CallExecutorFailed => "call_executor_failed",
            DecisionKind::FinishAccepted => "finish_accepted",
            DecisionKind::FinishRefused => "finish_refused",
            DecisionKind::RecallServed => "recall_served",
            DecisionKind::NoteKept => "note_kept",
            DecisionKind::MemoryAnswered => "memory_answered",
            DecisionKind::MemoryFailed => "memory_failed",
            DecisionKind::LibraryAnswered => "library_answered",
            DecisionKind::LibraryFailed => "library_failed",
            DecisionKind::Attempt => "attempt",
            DecisionKind::Reset => "reset",
            DecisionKind::ReadbackOk => "readback_ok",
            DecisionKind::ReadbackRefused => "readback_refused",
            DecisionKind::FileRead => "file_read",
            DecisionKind::FilesHanded => "files_handed",
            DecisionKind::GraphWalked => "graph_walked",
            DecisionKind::SymbolRead => "symbol_read",
            DecisionKind::SeamWalked => "seam_walked",
            DecisionKind::UserTurn => "user_turn",
            DecisionKind::Yielded => "yielded",
            DecisionKind::TextYielded => "text_yielded",
            DecisionKind::ToolsOffered => "tools_offered",
            DecisionKind::Redesign => "redesign",
            DecisionKind::Proposed => "proposed",
            DecisionKind::BusSent => "bus_sent",
            DecisionKind::BusTaken => "bus_taken",
            DecisionKind::Close => "close",
        }
    }

    /// The kind a stored word names, or `None` for a word this build does not
    /// know.
    pub fn from_name(name: &str) -> Option<DecisionKind> {
        DecisionKind::ALL.into_iter().find(|k| k.name() == name)
    }
}

/// One run: a verified chain, keyed by its head.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RunRow {
    /// The head of the chain: the digest of its last entry.
    pub run_id: Digest32,
    /// The digest of the `Open` entry.
    pub open_receipt: Digest32,
    /// The digest of the `Close` entry; `None` for a chain that was cut off.
    pub close_receipt: Option<Digest32>,
    pub plan: Digest32,
    pub model: Digest32,
    pub window: u32,
    /// Entries in the chain.
    pub entries: u64,
    /// The word of the outcome (`finished`, `idle_limit`, ..., or
    /// `model_failed_<kind>`); `None` for a chain with no `Close`.
    pub outcome: Option<String>,
    /// From the `Close` entry, as are `tool_calls` and `tokens`. For a
    /// cut-off chain `turns` counts its turn receipts and the other two come
    /// from the last one.
    pub turns: u32,
    pub tool_calls: u32,
    pub tokens: u64,
    pub summary_label: Option<String>,
    pub summary: Option<Digest32>,
}

/// One clock reading and cancel flag the loop acted on.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct InputRow {
    pub run_id: Digest32,
    pub entry_seq: u64,
    pub receipt: Digest32,
    pub turn: u32,
    /// `turn_start`, `before_call`, `after_wait`, `after_model`, `after_tool`,
    /// `before_wait` (packet HAR-LIVE, the failed attempt as its argument),
    /// `before_end` (packet HAR-WALL-END, the last failed attempt as its
    /// argument) or `await_answer` (packet COORD-1).
    pub point: String,
    /// The call index of `before_call` and `after_tool`; the attempt of
    /// `after_wait`, `after_model`, `before_wait` and `before_end`; the number
    /// of `await_answer`; none for `turn_start`.
    pub point_arg: Option<u32>,
    pub elapsed_millis: u64,
    pub cancelled: bool,
}

/// One turn receipt.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TurnRow {
    pub run_id: Digest32,
    pub turn: u32,
    pub entry_seq: u64,
    pub receipt: Digest32,
    /// `normal` or `summary`.
    pub shape: String,
    pub request: Digest32,
    pub request_len: u64,
    /// Model attempts made: the failures, and the reply if there is one.
    pub attempts: u32,
    pub replied: bool,
    pub calls: u32,
    /// This and `tool_calls_total` are the run's totals after this turn.
    pub tokens_total: u64,
    pub tool_calls_total: u32,
    pub idle_turns: u32,
}

/// One model attempt of a turn.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModelCallRow {
    pub run_id: Digest32,
    pub turn: u32,
    /// From 1: the failures in order, then the reply.
    pub attempt: u32,
    pub entry_seq: u64,
    pub receipt: Digest32,
    pub request: Digest32,
    /// The failure kind, for an attempt that failed.
    pub failure: Option<String>,
    pub reply: Option<Digest32>,
    pub reply_len: Option<u64>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub stop: Option<String>,
    /// The server's request id, from the `Served` entry of this attempt
    /// (packet LOOP-2).
    pub request_id: Option<u64>,
    /// The `AfterModel` reading of this attempt less the reading it started
    /// from (`TurnStart` for the first attempt, `AfterWait` of the attempt
    /// before for a retry), when both are in the chain.
    pub latency_millis: Option<u64>,
}

/// One call of a turn and what became of it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ToolCallRow {
    pub run_id: Digest32,
    pub turn: u32,
    pub call_index: u32,
    pub entry_seq: u64,
    pub receipt: Digest32,
    pub call_id: Digest32,
    pub name_digest: Digest32,
    /// The tool's name, when the run's plan declares a tool whose name hashes
    /// to `name_digest`; `None` for a call to a name the plan does not offer.
    pub tool_name: Option<String>,
    pub args: Digest32,
    /// The digest of the text the model was shown as the call's result.
    pub shown: Digest32,
    /// `refused`, `gated`, `ran`, `executor_failed`, `finished`,
    /// `finish_refused`, `recalled`, `noted`, `memory`, `memory_failed`,
    /// `library_queried`, `library_failed`, `proposed`, `restated`,
    /// `report_recalled`, `file_read`, `graph_walked`, `symbol_read`,
    /// `seam_walked` or `yielded`.
    pub disposition: String,
    /// The reason of a refusal, the kind of a gate, how a call ended; for
    /// other dispositions a word of their own (the memory operation, the
    /// library fault), where they have one.
    pub detail: Option<String>,
    /// A number that depends on the disposition: the exit code of `exited`,
    /// the number a refusal carries (the argument index of `denied`), the
    /// message index of `recalled`, the hits of `library_queried`, the
    /// redesign of `proposed`, the reset of `restated`, the last line of
    /// `file_read`, the chain entries of `graph_walked`, the bytes of
    /// `symbol_read`, the seams of `seam_walked`, the user turn of `yielded`.
    pub detail_arg: Option<i64>,
    /// `process` or `tool`, for `gated`, `ran` and `executor_failed`.
    pub dispatch: Option<String>,
    /// The executor of `ran` and `executor_failed`; for the memory and
    /// library dispositions, the memory or library.
    pub executor: Option<Digest32>,
    /// One digest of what the disposition produced or names: the output of
    /// `ran`, the summary of `finished`, the findings of `finish_refused`, the
    /// span of `recalled`, the record of `noted`, the answer of `memory`,
    /// `library_queried`, `graph_walked` and `seam_walked`, the message of
    /// `proposed`, the next step of `restated`, the text of
    /// `report_recalled`, the content of `file_read` and `symbol_read`, the
    /// reply of `yielded`, and the digest a refusal carries (the field of a
    /// schema refusal). The other digests are `decision_input` rows.
    pub result: Option<Digest32>,
    pub result_len: Option<u64>,
    /// The pass receipt of a finish a verifier passed.
    pub pass: Option<Digest32>,
    /// The `AfterTool` reading of this call less its `BeforeCall` reading,
    /// when both are in the chain (packet LOOP-2).
    pub latency_millis: Option<u64>,
}

/// One decision the loop took.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecisionRow {
    pub run_id: Digest32,
    pub entry_seq: u64,
    /// Position among the decisions of one entry.
    pub ordinal: u32,
    pub turn: Option<u32>,
    /// The sequence number of the `Input` entry whose reading this decision
    /// acted on, when the chain holds one for its point.
    pub input_seq: Option<u64>,
    pub kind: DecisionKind,
    pub choice: String,
    pub arg: Option<i64>,
    /// The digest of the entry that proves the decision.
    pub receipt: Digest32,
}

/// One digest a decision was chosen from, by role. Several rows of one
/// decision can have the same role only for `handed` and `cut` (each file
/// handed in or cut) and `tool` (each tool added).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecisionInputRow {
    pub run_id: Digest32,
    pub entry_seq: u64,
    pub ordinal: u32,
    pub role: String,
    pub digest: Digest32,
}

/// The kind a word of the file or of a command line names.
pub(crate) fn kind_of(word: &str) -> Result<DecisionKind, OmError> {
    DecisionKind::from_name(word).ok_or_else(|| {
        refuse(
            "the file holds a decision kind this build does not know",
            format!("kind={}", word.escape_debug()),
        )
    })
}

/// A column that holds 0 or 1 and nothing else.
fn flag(row: &Row<'_>, i: usize, what: &str) -> Result<bool, OmError> {
    match int(row, i)? {
        0 => Ok(false),
        1 => Ok(true),
        value => Err(refuse(
            "a stored flag is neither 0 nor 1",
            format!("field={what}, value={value}"),
        )),
    }
}

/// Everything a set of run folders says, as rows, in canonical order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub runs: Vec<RunRow>,
    pub inputs: Vec<InputRow>,
    pub turns: Vec<TurnRow>,
    pub model_calls: Vec<ModelCallRow>,
    pub tool_calls: Vec<ToolCallRow>,
    pub decisions: Vec<DecisionRow>,
    pub decision_inputs: Vec<DecisionInputRow>,
}

// ------------------------------------------------------------ conversions

pub(crate) fn big(value: u64, what: &str) -> Result<i64, OmError> {
    i64::try_from(value).map_err(|_| {
        refuse(
            "a value does not fit SQLite's 64-bit integer",
            format!("field={what}, value={value}"),
        )
    })
}

/// A count held in a `usize`, as the `u32` the schema uses.
pub(crate) fn count32(value: usize) -> Result<u32, OmError> {
    u32::try_from(value)
        .map_err(|_| refuse("a count does not fit 32 bits", format!("value={value}")))
}

pub(crate) fn small(value: i64, what: &str) -> Result<u64, OmError> {
    u64::try_from(value).map_err(|_| {
        refuse(
            "a stored count is negative",
            format!("field={what}, value={value}"),
        )
    })
}

pub(crate) fn small32(value: i64, what: &str) -> Result<u32, OmError> {
    u32::try_from(value).map_err(|_| {
        refuse(
            "a stored number is outside 32 bits",
            format!("field={what}, value={value}"),
        )
    })
}

fn digest_of(bytes: Vec<u8>, what: &str) -> Result<Digest32, OmError> {
    let array: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        refuse(
            "a stored digest is not 32 bytes",
            format!("field={what}, len={}", bytes.len()),
        )
    })?;
    Ok(Digest32(array))
}

pub(crate) fn blob(row: &Row<'_>, i: usize, what: &str) -> Result<Digest32, OmError> {
    let bytes: Vec<u8> = row.get(i).map_err(db_err("cannot read a row"))?;
    digest_of(bytes, what)
}

fn blob_opt(row: &Row<'_>, i: usize, what: &str) -> Result<Option<Digest32>, OmError> {
    let bytes: Option<Vec<u8>> = row.get(i).map_err(db_err("cannot read a row"))?;
    bytes.map(|b| digest_of(b, what)).transpose()
}

fn int(row: &Row<'_>, i: usize) -> Result<i64, OmError> {
    row.get(i).map_err(db_err("cannot read a row"))
}

fn int_opt(row: &Row<'_>, i: usize) -> Result<Option<i64>, OmError> {
    row.get(i).map_err(db_err("cannot read a row"))
}

fn text(row: &Row<'_>, i: usize) -> Result<String, OmError> {
    row.get(i).map_err(db_err("cannot read a row"))
}

fn text_opt(row: &Row<'_>, i: usize) -> Result<Option<String>, OmError> {
    row.get(i).map_err(db_err("cannot read a row"))
}

fn d(digest: &Digest32) -> &[u8] {
    &digest.0
}

fn dopt(digest: &Option<Digest32>) -> Option<&[u8]> {
    digest.as_ref().map(|x| x.0.as_slice())
}

impl Projection {
    /// Puts every table in canonical order and drops a row that appears
    /// twice (the same run found in two folders).
    pub fn normalize(&mut self) {
        self.sort();
        self.runs.dedup();
        self.inputs.dedup();
        self.turns.dedup();
        self.model_calls.dedup();
        self.tool_calls.dedup();
        self.decisions.dedup();
        self.decision_inputs.dedup();
    }

    fn sort(&mut self) {
        self.runs.sort();
        self.inputs.sort();
        self.turns.sort();
        self.model_calls.sort();
        self.tool_calls.sort();
        self.decisions.sort();
        self.decision_inputs.sort();
    }

    /// Adds the rows of `other`.
    pub fn extend(&mut self, other: Projection) {
        self.runs.extend(other.runs);
        self.inputs.extend(other.inputs);
        self.turns.extend(other.turns);
        self.model_calls.extend(other.model_calls);
        self.tool_calls.extend(other.tool_calls);
        self.decisions.extend(other.decisions);
        self.decision_inputs.extend(other.decision_inputs);
    }

    /// The number of rows in all tables.
    pub fn row_count(&self) -> usize {
        self.runs.len()
            + self.inputs.len()
            + self.turns.len()
            + self.model_calls.len()
            + self.tool_calls.len()
            + self.decisions.len()
            + self.decision_inputs.len()
    }

    /// Writes every row. The caller owns the transaction.
    pub(crate) fn insert(&self, tx: &Transaction<'_>) -> Result<(), OmError> {
        let w = db_err("cannot write a row");
        let opt = |v: Option<u64>, what: &str| v.map(|v| big(v, what)).transpose();
        let mut st = tx
            .prepare("INSERT INTO run VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)")
            .map_err(w)?;
        for r in &self.runs {
            let (entries, tokens) = (big(r.entries, "run.entries")?, big(r.tokens, "run.tokens")?);
            st.execute(params![
                d(&r.run_id),
                d(&r.open_receipt),
                dopt(&r.close_receipt),
                d(&r.plan),
                d(&r.model),
                r.window,
                entries,
                r.outcome,
                r.turns,
                r.tool_calls,
                tokens,
                r.summary_label,
                dopt(&r.summary),
            ])
            .map_err(w)?;
        }
        let mut st = tx
            .prepare("INSERT INTO input VALUES (?1,?2,?3,?4,?5,?6,?7,?8)")
            .map_err(w)?;
        for r in &self.inputs {
            let (seq, millis) = (
                big(r.entry_seq, "input.entry_seq")?,
                big(r.elapsed_millis, "input.elapsed_millis")?,
            );
            st.execute(params![
                d(&r.run_id),
                seq,
                d(&r.receipt),
                r.turn,
                r.point,
                r.point_arg,
                millis,
                r.cancelled,
            ])
            .map_err(w)?;
        }
        let mut st = tx
            .prepare("INSERT INTO turn VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)")
            .map_err(w)?;
        for r in &self.turns {
            let (seq, req_len, total) = (
                big(r.entry_seq, "turn.entry_seq")?,
                big(r.request_len, "turn.request_len")?,
                big(r.tokens_total, "turn.tokens_total")?,
            );
            st.execute(params![
                d(&r.run_id),
                r.turn,
                seq,
                d(&r.receipt),
                r.shape,
                d(&r.request),
                req_len,
                r.attempts,
                r.replied,
                r.calls,
                total,
                r.tool_calls_total,
                r.idle_turns,
            ])
            .map_err(w)?;
        }
        let mut st = tx
            .prepare(
                "INSERT INTO model_call VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            )
            .map_err(w)?;
        for r in &self.model_calls {
            let (seq, reply_len) = (
                big(r.entry_seq, "model_call.entry_seq")?,
                opt(r.reply_len, "model_call.reply_len")?,
            );
            st.execute(params![
                d(&r.run_id),
                r.turn,
                r.attempt,
                seq,
                d(&r.receipt),
                d(&r.request),
                r.failure,
                dopt(&r.reply),
                reply_len,
                r.prompt_tokens,
                r.completion_tokens,
                r.stop,
                opt(r.request_id, "model_call.request_id")?,
                opt(r.latency_millis, "model_call.latency_millis")?,
            ])
            .map_err(w)?;
        }
        let mut st = tx.prepare("INSERT INTO tool_call VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)").map_err(w)?;
        for r in &self.tool_calls {
            let (seq, result_len) = (
                big(r.entry_seq, "tool_call.entry_seq")?,
                opt(r.result_len, "tool_call.result_len")?,
            );
            st.execute(params![
                d(&r.run_id),
                r.turn,
                r.call_index,
                seq,
                d(&r.receipt),
                d(&r.call_id),
                d(&r.name_digest),
                r.tool_name,
                d(&r.args),
                d(&r.shown),
                r.disposition,
                r.detail,
                r.detail_arg,
                r.dispatch,
                dopt(&r.executor),
                dopt(&r.result),
                result_len,
                dopt(&r.pass),
                opt(r.latency_millis, "tool_call.latency_millis")?,
            ])
            .map_err(w)?;
        }
        let mut st = tx
            .prepare("INSERT INTO decision VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)")
            .map_err(w)?;
        for r in &self.decisions {
            let (seq, input_seq) = (
                big(r.entry_seq, "decision.entry_seq")?,
                opt(r.input_seq, "decision.input_seq")?,
            );
            st.execute(params![
                d(&r.run_id),
                seq,
                r.ordinal,
                r.turn,
                input_seq,
                r.kind.name(),
                r.choice,
                r.arg,
                d(&r.receipt),
            ])
            .map_err(w)?;
        }
        let mut st = tx
            .prepare("INSERT INTO decision_input VALUES (?1,?2,?3,?4,?5)")
            .map_err(w)?;
        for r in &self.decision_inputs {
            let seq = big(r.entry_seq, "decision_input.entry_seq")?;
            st.execute(params![d(&r.run_id), seq, r.ordinal, r.role, d(&r.digest)])
                .map_err(w)?;
        }
        Ok(())
    }

    /// Reads the rows of one run, or of every run, in canonical order. A
    /// stored value this build cannot read back (a digest of the wrong
    /// length, a negative count, a decision kind it does not know) is an
    /// error, never a skipped row.
    pub fn load(conn: &Connection, run: Option<&Digest32>) -> Result<Projection, OmError> {
        let key: Option<&[u8]> = run.map(|r| r.0.as_slice());
        let mut p = Projection::default();
        scan(
            conn,
            "SELECT run_id,open_receipt,close_receipt,plan,model,window,entries,outcome,turns,tool_calls,tokens,summary_label,summary FROM run WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id",
            key,
            |r| {
                Ok(RunRow {
                    run_id: blob(r, 0, "run.run_id")?,
                    open_receipt: blob(r, 1, "run.open_receipt")?,
                    close_receipt: blob_opt(r, 2, "run.close_receipt")?,
                    plan: blob(r, 3, "run.plan")?,
                    model: blob(r, 4, "run.model")?,
                    window: small32(int(r, 5)?, "run.window")?,
                    entries: small(int(r, 6)?, "run.entries")?,
                    outcome: text_opt(r, 7)?,
                    turns: small32(int(r, 8)?, "run.turns")?,
                    tool_calls: small32(int(r, 9)?, "run.tool_calls")?,
                    tokens: small(int(r, 10)?, "run.tokens")?,
                    summary_label: text_opt(r, 11)?,
                    summary: blob_opt(r, 12, "run.summary")?,
                })
            },
            &mut p.runs,
        )?;
        scan(
            conn,
            "SELECT run_id,entry_seq,receipt,turn,point,point_arg,elapsed_millis,cancelled FROM input WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id,entry_seq",
            key,
            |r| {
                Ok(InputRow {
                    run_id: blob(r, 0, "input.run_id")?,
                    entry_seq: small(int(r, 1)?, "input.entry_seq")?,
                    receipt: blob(r, 2, "input.receipt")?,
                    turn: small32(int(r, 3)?, "input.turn")?,
                    point: text(r, 4)?,
                    point_arg: int_opt(r, 5)?
                        .map(|v| small32(v, "input.point_arg"))
                        .transpose()?,
                    elapsed_millis: small(int(r, 6)?, "input.elapsed_millis")?,
                    cancelled: flag(r, 7, "input.cancelled")?,
                })
            },
            &mut p.inputs,
        )?;
        scan(
            conn,
            "SELECT run_id,turn,entry_seq,receipt,shape,request,request_len,attempts,replied,calls,tokens_total,tool_calls_total,idle_turns FROM turn WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id,turn",
            key,
            |r| {
                Ok(TurnRow {
                    run_id: blob(r, 0, "turn.run_id")?,
                    turn: small32(int(r, 1)?, "turn.turn")?,
                    entry_seq: small(int(r, 2)?, "turn.entry_seq")?,
                    receipt: blob(r, 3, "turn.receipt")?,
                    shape: text(r, 4)?,
                    request: blob(r, 5, "turn.request")?,
                    request_len: small(int(r, 6)?, "turn.request_len")?,
                    attempts: small32(int(r, 7)?, "turn.attempts")?,
                    replied: flag(r, 8, "turn.replied")?,
                    calls: small32(int(r, 9)?, "turn.calls")?,
                    tokens_total: small(int(r, 10)?, "turn.tokens_total")?,
                    tool_calls_total: small32(int(r, 11)?, "turn.tool_calls_total")?,
                    idle_turns: small32(int(r, 12)?, "turn.idle_turns")?,
                })
            },
            &mut p.turns,
        )?;
        scan(
            conn,
            "SELECT run_id,turn,attempt,entry_seq,receipt,request,failure,reply,reply_len,prompt_tokens,completion_tokens,stop,request_id,latency_millis FROM model_call WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id,turn,attempt",
            key,
            |r| {
                Ok(ModelCallRow {
                    run_id: blob(r, 0, "model_call.run_id")?,
                    turn: small32(int(r, 1)?, "model_call.turn")?,
                    attempt: small32(int(r, 2)?, "model_call.attempt")?,
                    entry_seq: small(int(r, 3)?, "model_call.entry_seq")?,
                    receipt: blob(r, 4, "model_call.receipt")?,
                    request: blob(r, 5, "model_call.request")?,
                    failure: text_opt(r, 6)?,
                    reply: blob_opt(r, 7, "model_call.reply")?,
                    reply_len: int_opt(r, 8)?
                        .map(|v| small(v, "model_call.reply_len"))
                        .transpose()?,
                    prompt_tokens: int_opt(r, 9)?
                        .map(|v| small32(v, "model_call.prompt_tokens"))
                        .transpose()?,
                    completion_tokens: int_opt(r, 10)?
                        .map(|v| small32(v, "model_call.completion_tokens"))
                        .transpose()?,
                    stop: text_opt(r, 11)?,
                    request_id: int_opt(r, 12)?
                        .map(|v| small(v, "model_call.request_id"))
                        .transpose()?,
                    latency_millis: int_opt(r, 13)?
                        .map(|v| small(v, "model_call.latency_millis"))
                        .transpose()?,
                })
            },
            &mut p.model_calls,
        )?;
        scan(
            conn,
            "SELECT run_id,turn,call_index,entry_seq,receipt,call_id,name_digest,tool_name,args,shown,disposition,detail,detail_arg,dispatch,executor,result,result_len,pass,latency_millis FROM tool_call WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id,turn,call_index",
            key,
            |r| {
                Ok(ToolCallRow {
                    run_id: blob(r, 0, "tool_call.run_id")?,
                    turn: small32(int(r, 1)?, "tool_call.turn")?,
                    call_index: small32(int(r, 2)?, "tool_call.call_index")?,
                    entry_seq: small(int(r, 3)?, "tool_call.entry_seq")?,
                    receipt: blob(r, 4, "tool_call.receipt")?,
                    call_id: blob(r, 5, "tool_call.call_id")?,
                    name_digest: blob(r, 6, "tool_call.name_digest")?,
                    tool_name: text_opt(r, 7)?,
                    args: blob(r, 8, "tool_call.args")?,
                    shown: blob(r, 9, "tool_call.shown")?,
                    disposition: text(r, 10)?,
                    detail: text_opt(r, 11)?,
                    detail_arg: int_opt(r, 12)?,
                    dispatch: text_opt(r, 13)?,
                    executor: blob_opt(r, 14, "tool_call.executor")?,
                    result: blob_opt(r, 15, "tool_call.result")?,
                    result_len: int_opt(r, 16)?
                        .map(|v| small(v, "tool_call.result_len"))
                        .transpose()?,
                    pass: blob_opt(r, 17, "tool_call.pass")?,
                    latency_millis: int_opt(r, 18)?
                        .map(|v| small(v, "tool_call.latency_millis"))
                        .transpose()?,
                })
            },
            &mut p.tool_calls,
        )?;
        scan(
            conn,
            "SELECT run_id,entry_seq,ordinal,turn,input_seq,kind,choice,arg,receipt FROM decision WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id,entry_seq,ordinal",
            key,
            |r| {
                let kind = kind_of(&text(r, 5)?)?;
                Ok(DecisionRow {
                    run_id: blob(r, 0, "decision.run_id")?,
                    entry_seq: small(int(r, 1)?, "decision.entry_seq")?,
                    ordinal: small32(int(r, 2)?, "decision.ordinal")?,
                    turn: int_opt(r, 3)?
                        .map(|v| small32(v, "decision.turn"))
                        .transpose()?,
                    input_seq: int_opt(r, 4)?
                        .map(|v| small(v, "decision.input_seq"))
                        .transpose()?,
                    kind,
                    choice: text(r, 6)?,
                    arg: int_opt(r, 7)?,
                    receipt: blob(r, 8, "decision.receipt")?,
                })
            },
            &mut p.decisions,
        )?;
        scan(
            conn,
            "SELECT run_id,entry_seq,ordinal,role,digest FROM decision_input WHERE (?1 IS NULL OR run_id = ?1) ORDER BY run_id,entry_seq,ordinal,role,digest",
            key,
            |r| {
                Ok(DecisionInputRow {
                    run_id: blob(r, 0, "decision_input.run_id")?,
                    entry_seq: small(int(r, 1)?, "decision_input.entry_seq")?,
                    ordinal: small32(int(r, 2)?, "decision_input.ordinal")?,
                    role: text(r, 3)?,
                    digest: blob(r, 4, "decision_input.digest")?,
                })
            },
            &mut p.decision_inputs,
        )?;
        // Every row as often as the file holds it: a second copy is not what
        // the folders give.
        p.sort();
        Ok(p)
    }
}

fn scan<T>(
    conn: &Connection,
    sql: &str,
    key: Option<&[u8]>,
    mut each: impl FnMut(&Row<'_>) -> Result<T, OmError>,
    out: &mut Vec<T>,
) -> Result<(), OmError> {
    let mut stmt = conn.prepare(sql).map_err(db_err("cannot prepare a read"))?;
    let mut rows = stmt
        .query(params![key])
        .map_err(db_err("cannot run a read"))?;
    while let Some(row) = rows.next().map_err(db_err("cannot read a row"))? {
        out.push(each(row)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_past_sqlites_integer_is_refused_by_name_not_wrapped() {
        assert_eq!(big(i64::MAX as u64, "x").unwrap(), i64::MAX);
        let err = big(i64::MAX as u64 + 1, "run.tokens")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("does not fit SQLite's 64-bit integer")
                && err.contains("field=run.tokens"),
            "{err}"
        );
        assert!(count32(u32::MAX as usize).is_ok());
        assert!(count32(u32::MAX as usize + 1).is_err());
    }

    #[test]
    fn every_decision_kind_has_one_word_and_the_word_names_it_back() {
        let mut words = std::collections::BTreeSet::new();
        for kind in DecisionKind::ALL {
            assert_eq!(DecisionKind::from_name(kind.name()), Some(kind));
            assert!(words.insert(kind.name()), "{}", kind.name());
        }
        assert_eq!(DecisionKind::from_name("guess"), None);
    }
}
