//! The projection: a run folder in, rows out.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18,
//! `evidence/review/harness-r22.txt` sections 4.1 and 4.2). No source file is
//! carried.
//!
//! [`project_folder`] reads a run folder as `om-loop` writes it
//! (`crates/om-harness-model/src/main.rs`):
//!
//! - `loop.log` and `loop.head` for a run that finished, or `loop.partial.log`
//!   and `loop.partial.head` for one that ended in an error; a folder holding
//!   both or neither is refused;
//! - `plan.bin`, which must be the plan the chain's first entry names.
//!
//! It does not read `store/`, `transcript/` or `run.txt`. The words of a
//! failure are in `run.txt` and are outside the chain; they are not
//! projected. The trace file of `om_harness::trace` is not part of the folder
//! `om-loop` writes (it is written only while a caller attaches one, and the
//! folder has no name or head for it), so it is not projected either.
//!
//! **The chain is checked first**, by `om_harness::LoopLog::read_verified`,
//! the code replay and the recorder use; this crate has no digest logic of
//! its own. If the chain does not verify, nothing is projected and the
//! chain's own error is returned unchanged. Only a verified entry is read.
//!
//! **Nothing is written** into the folder: every access is a read.
//!
//! # What becomes a decision
//!
//! One row of `decision` for each of these, in the order the entry holds
//! them (`ordinal` counts from 0 within one entry), each with the digest of
//! its entry as `receipt`, the entry's number as `entry_seq`, the digests it
//! was chosen from in `decision_input`, and `input_seq` naming the `Input`
//! entry whose clock reading and cancel flag the loop acted on when the chain
//! holds one for that point:
//!
//! ```text
//! Open entry     open                                 (no input)
//! Archive entry  archive                              (no input)
//! Reset entry    reset              TurnStart         (packet CTX-1b)
//! Handed entry   files_handed                         (packet CTX-2)
//! UserTurn entry user_turn                            (packet HAR-TURN)
//! TextYield entry text_yielded                        (packet HAR-YIELD)
//! Redesign entry redesign                             (packet COORD-1)
//! Outbox entry   bus_sent                             (packet COORD-1)
//! Inbox entry    bus_taken                            (packet COORD-1)
//! Intent entry   intent             BeforeCall(call)
//! Attempt entry  attempt            AfterTool(call)   (packet LOOP-2)
//! Turn entry     turn_shape         TurnStart
//!                tools_offered      TurnStart         (packet HAR-LATE: the first request
//!                                                      to offer a tool from a later user turn)
//!                notice_lead        TurnStart         (if a lead notice was added)
//!                model_retry        AfterWait(k)      (each failed attempt k that another followed)
//!                model_gave_up                        (a last failed attempt with no reply after it)
//!                call_refused | call_gated | call_ran | call_executor_failed
//!                finish_accepted | finish_refused | recall_served
//!                note_kept | memory_answered | memory_failed
//!                library_answered | library_failed  (packet LIB-PORT)
//!                readback_ok | readback_refused  (packet CTX-1b)
//!                file_read | graph_walked  (packet CTX-2)
//!                yielded  (packet HAR-TURN)
//!                proposed  (packet COORD-1)
//!                                   BeforeCall(i)     (one for each call i)
//!                notice_tail                          (if a tail notice was added)
//! Close entry    close
//! ```
//!
//! An `Input` entry is a recorded reading, not a decision, and has a row in
//! `input` only. A `Served` entry (packet LOOP-2) is a recorded fact, not a
//! decision: its request id is the `request_id` of its attempt's
//! `model_call` row. The latency columns are differences of two recorded
//! readings and are left empty when either reading is not in the chain
//! (every plan without hooks).
//! A decision the loop takes without recording anything (that
//! a turn made no call, that a retry was due) is not invented: only what an
//! entry states is projected.

use crate::rows::{
    count32, DecisionInputRow, DecisionKind, DecisionRow, InputRow, ModelCallRow, Projection,
    RunRow, ToolCallRow, TurnRow,
};
use crate::schema::refuse;
use crate::words::{disposition_name, failure_name, outcome_name, stop_name};
use om_harness::ir::harness::{Digest32, Dispatch, Ended, RefusalKind};
use om_harness::ir::harness_loop::bus::Trigger;
use om_harness::ir::harness_loop::{
    ArgFault, AttemptFault, CallRecord, CallRefusal, CodeFault, Disposition, EntryKind, GateResult,
    GraphFault, InputPoint, LoopPlan, MemoryOp, NoteKind, NoticeRole, PathFault, ResetMemory,
    SchemaWhy, SkipCause, SummaryLabel, TurnBody, TurnFrom, TurnShape, YieldNext,
};
use om_harness::{sha256, LoopLog, LoopReceipt};
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn summary_label_name(label: SummaryLabel) -> &'static str {
    match label {
        SummaryLabel::FinishClaim => "finish_claim",
        SummaryLabel::PartialLastText => "partial_last_text",
        SummaryLabel::TimeSummary => "time_summary",
    }
}

fn shape_name(shape: TurnShape) -> &'static str {
    match shape {
        TurnShape::Normal => "normal",
        TurnShape::Summary => "summary",
    }
}

fn notice_name(role: NoticeRole) -> (&'static str, Option<i64>) {
    match role {
        NoticeRole::TimeWarning => ("time_warning", None),
        NoticeRole::TimeUp => ("time_up", None),
        NoticeRole::Schedule(i) => ("schedule", Some(i64::from(i))),
        NoticeRole::IdleContinue => ("idle_continue", None),
        NoticeRole::RepeatWarning => ("repeat_warning", None),
        NoticeRole::Truncated => ("truncated", None),
        NoticeRole::Archived(i) => ("archived", Some(i64::from(i))),
        NoticeRole::Reset(i) => ("reset", Some(i64::from(i))),
        NoticeRole::Pinned(i) => ("pinned", Some(i64::from(i))),
        NoticeRole::Nudge(i) => ("nudge", Some(i64::from(i))),
        NoticeRole::Redesign(i) => ("redesign", Some(i64::from(i))),
        NoticeRole::Answer(i) => ("answer", Some(i64::from(i))),
        NoticeRole::Untyped => ("untyped", None),
        NoticeRole::Core => ("core", None),
    }
}

fn dispatch_name(dispatch: &Dispatch) -> &'static str {
    match dispatch {
        Dispatch::Process => "process",
        Dispatch::Tool { .. } => "tool",
    }
}

fn gate_name(kind: RefusalKind) -> &'static str {
    match kind {
        RefusalKind::NoGrant => "no_grant",
        RefusalKind::GrantExhausted => "grant_exhausted",
        RefusalKind::ExecutorNotAttached => "executor_not_attached",
        RefusalKind::ToolNotOffered => "tool_not_offered",
        RefusalKind::ExecutorFailed => "executor_failed",
    }
}

/// How a call ended, and the exit code if it exited.
fn ended_name(ended: &Ended) -> (&'static str, Option<i64>) {
    match ended {
        Ended::Exited(code) => ("exited", Some(i64::from(*code))),
        Ended::Signaled => ("signaled", None),
        Ended::TimedOut => ("timed_out", None),
        Ended::OutputLimit => ("output_limit", None),
        Ended::ToolReturned => ("tool_returned", None),
        Ended::ToolFailed => ("tool_failed", None),
    }
}

/// The word of a refusal, its integer, and the digest it carries.
fn refusal_name(refusal: &CallRefusal) -> (String, Option<i64>, Option<Digest32>) {
    match refusal {
        CallRefusal::UnknownTool => ("unknown_tool".to_string(), None, None),
        CallRefusal::ArgsMalformed(fault) => (
            match fault {
                ArgFault::NotJson => "args_not_json",
                ArgFault::NotObject => "args_not_object",
                ArgFault::DuplicateName => "args_duplicate_name",
                ArgFault::NotInForm => "args_not_in_form",
            }
            .to_string(),
            None,
            None,
        ),
        CallRefusal::Schema { field, why } => (
            match why {
                SchemaWhy::Missing => "schema_missing",
                SchemaWhy::Unknown => "schema_unknown",
                SchemaWhy::WrongType => "schema_wrong_type",
                SchemaWhy::OutOfRange => "schema_out_of_range",
                SchemaWhy::TooLong => "schema_too_long",
                SchemaWhy::NotText => "schema_not_text",
                SchemaWhy::Empty => "schema_empty",
                SchemaWhy::NotListed => "schema_not_listed",
                SchemaWhy::TooFew => "schema_too_few",
                SchemaWhy::TooMany => "schema_too_many",
                SchemaWhy::TooDeep => "schema_too_deep",
                SchemaWhy::NumberForm => "schema_number_form",
            }
            .to_string(),
            None,
            Some(*field),
        ),
        CallRefusal::FinishBesideOthers => ("finish_beside_others".to_string(), None, None),
        CallRefusal::ReplyTruncated => ("reply_truncated".to_string(), None, None),
        CallRefusal::CallBudget => ("call_budget".to_string(), None, None),
        CallRefusal::ToolBudget => ("tool_budget".to_string(), None, None),
        CallRefusal::Denied { argument } => {
            ("denied".to_string(), Some(i64::from(*argument)), None)
        }
        CallRefusal::Skipped(cause) => (
            match cause {
                SkipCause::TimeUp => "skipped_time_up",
                SkipCause::Cancelled => "skipped_cancelled",
                SkipCause::TokenCeiling => "skipped_token_ceiling",
            }
            .to_string(),
            None,
            None,
        ),
        CallRefusal::NoSuchArchive => ("no_such_archive".to_string(), None, None),
        CallRefusal::PhaseMissing {
            research,
            hypothesis,
        } => (
            "phase_missing".to_string(),
            Some(i64::from(u8::from(*research) | u8::from(*hypothesis) << 1)),
            None,
        ),
        CallRefusal::SameApproach { earlier } => {
            ("same_approach".to_string(), None, Some(*earlier))
        }
        CallRefusal::AttemptUnstated(fault) => (
            match fault {
                AttemptFault::NamesNone => "attempt_names_none",
                AttemptFault::NoSuchAttempt => "attempt_no_such_attempt",
                AttemptFault::NoCause => "attempt_no_cause",
                AttemptFault::NoChange => "attempt_no_change",
            }
            .to_string(),
            None,
            None,
        ),
        CallRefusal::ReadbackDue { reset } => {
            ("readback_due".to_string(), Some(i64::from(*reset)), None)
        }
        CallRefusal::ReadbackWrong { reset: _, tries } => {
            ("readback_wrong".to_string(), Some(i64::from(*tries)), None)
        }
        CallRefusal::ReadbackNotDue => ("readback_not_due".to_string(), None, None),
        CallRefusal::NoSuchCut => ("no_such_cut".to_string(), None, None),
        CallRefusal::PathRefused(fault) => path_fault_name(fault),
        CallRefusal::GraphRefused { fault, entries } => (
            match fault {
                GraphFault::Malformed => "graph_malformed_node",
                GraphFault::NoSuchNode => "graph_no_such_node",
                GraphFault::NoSuchLink => "graph_no_such_link",
            }
            .to_string(),
            i64::try_from(*entries).ok(),
            None,
        ),
        CallRefusal::YieldBesideOthers => ("yield_beside_others".to_string(), None, None),
        // Packet HAR-LATE: `arg` is the user turn the tool is offered from.
        CallRefusal::NotYetOffered { from_turn } => (
            "not_yet_offered".to_string(),
            Some(i64::from(*from_turn)),
            None,
        ),
        // Packet CODE-4. The code graph the refusal names is the plan's,
        // which the run row holds; the fault's own number or digest is the
        // row's.
        CallRefusal::CodeRefused { fault, graph: _ } => match fault {
            CodeFault::NoSuchFile => ("code_no_such_file".to_string(), None, None),
            CodeFault::FileLevelOnly => ("code_file_level_only".to_string(), None, None),
            CodeFault::NoSuchSymbol => ("code_no_such_symbol".to_string(), None, None),
            CodeFault::Ambiguous { definitions } => (
                "code_ambiguous".to_string(),
                Some(i64::from(*definitions)),
                None,
            ),
            CodeFault::Stale { key: _, content } => {
                ("code_stale".to_string(), None, Some(*content))
            }
            CodeFault::OutOfSlice => ("code_out_of_slice".to_string(), None, None),
            CodeFault::TooLarge { bytes } => {
                ("code_too_large".to_string(), Some(i64::from(*bytes)), None)
            }
            CodeFault::File(f) => {
                let (word, n, field) = path_fault_name(f);
                (format!("code_{word}"), n, field)
            }
        },
        // Packet COORD-1.
        CallRefusal::RedesignDue { redesign } => {
            ("redesign_due".to_string(), Some(i64::from(*redesign)), None)
        }
        CallRefusal::SameProposal { earlier } => {
            ("same_proposal".to_string(), None, Some(*earlier))
        }
        CallRefusal::ProposalNotDue => ("proposal_not_due".to_string(), None, None),
        CallRefusal::NotGranted => ("not_granted".to_string(), None, None),
    }
}

/// The word of a path fault, its integer, and the digest it carries.
fn path_fault_name(fault: &PathFault) -> (String, Option<i64>, Option<Digest32>) {
    match fault {
        PathFault::Absolute => ("path_absolute".to_string(), None, None),
        PathFault::DotDot => ("path_dot_dot".to_string(), None, None),
        PathFault::NotCanonical => ("path_not_canonical".to_string(), None, None),
        PathFault::Escapes => ("path_escapes".to_string(), None, None),
        PathFault::NotAFile => ("path_not_a_file".to_string(), None, None),
        PathFault::Missing => ("path_missing".to_string(), None, None),
        PathFault::TooLarge => ("path_too_large".to_string(), None, None),
        PathFault::Unreadable => ("path_unreadable".to_string(), None, None),
        PathFault::NotText { content } => ("path_not_text".to_string(), None, Some(*content)),
        PathFault::LineRange { content, lines } => (
            "path_line_range".to_string(),
            Some(i64::from(*lines)),
            Some(*content),
        ),
        PathFault::Excluded => ("path_excluded".to_string(), None, None),
        PathFault::SymlinkComponent => ("path_symlink_component".to_string(), None, None),
        PathFault::OutOfSlice => ("path_out_of_slice".to_string(), None, None),
    }
}

fn hex_digest(text: &str, path: &Path) -> Result<Digest32, OmError> {
    let text = text.trim();
    let bad = || {
        refuse(
            "a head file does not hold one SHA-256 in lowercase hex",
            format!("path={}", path.display()),
        )
    };
    om_ir::digest::unhex(text).map(Digest32).ok_or_else(bad)
}

/// A regular file of the folder, not reached by a link, of at most the bytes
/// the harness's own store reads.
fn read_file(path: &Path) -> Result<Vec<u8>, OmError> {
    om_private::read_regular(path, om_harness::MAX_OUTPUT_LIMIT).map_err(|e| {
        refuse(
            "cannot read a run folder file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })
}

/// The head file and log file of a folder, finished run or error run.
fn chain_files(folder: &Path) -> Result<(std::path::PathBuf, std::path::PathBuf), OmError> {
    let finished = (folder.join("loop.log"), folder.join("loop.head"));
    let partial = (
        folder.join("loop.partial.log"),
        folder.join("loop.partial.head"),
    );
    let has = |pair: &(std::path::PathBuf, std::path::PathBuf)| pair.0.exists() || pair.1.exists();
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

/// Verifies the chain of a run folder and returns what it says as rows.
///
/// Every refusal is made before a row exists: a chain that does not verify
/// returns the chain's own error from `LoopLog::read_verified`.
pub fn project_folder(folder: &Path) -> Result<Projection, OmError> {
    let (log_path, head_path) = chain_files(folder)?;
    let head = hex_digest(
        &String::from_utf8(read_file(&head_path)?).map_err(|_| {
            refuse(
                "a head file is not UTF-8",
                format!("path={}", head_path.display()),
            )
        })?,
        &head_path,
    )?;
    let log = LoopLog::read_verified(&log_path, head)?;
    let Some(first) = log.entries().first() else {
        return Err(refuse(
            "the chain holds no entry",
            format!("path={}", log_path.display()),
        ));
    };
    let EntryKind::Open {
        plan: plan_digest,
        model,
        window,
    } = &first.body().kind
    else {
        return Err(refuse(
            "the first entry of a chain is not an Open",
            format!("path={}", log_path.display()),
        ));
    };
    let plan_path = folder.join("plan.bin");
    let plan_bytes = read_file(&plan_path)?;
    if sha256(&plan_bytes) != *plan_digest {
        return Err(refuse(
            "plan.bin is not the plan the chain opened with",
            format!(
                "path={}, chain_plan={plan_digest}, file_plan={}",
                plan_path.display(),
                sha256(&plan_bytes)
            ),
        ));
    }
    let plan = LoopPlan::decode(&plan_bytes)?;
    let mut tool_names: BTreeMap<Digest32, String> = BTreeMap::new();
    for tool in &plan.parts().tools {
        let name = String::from_utf8(tool.offer.name.clone()).map_err(|_| {
            refuse(
                "a tool name in plan.bin is not UTF-8",
                format!("path={}", plan_path.display()),
            )
        })?;
        tool_names.insert(sha256(&tool.offer.name), name);
    }
    let mut builder = Builder::new(log.head(), &tool_names);
    // Packet HAR-LATE: the tools the plan offers only from a later user
    // turn, and whether the request after a summary keeps the tool list.
    if let Some(turns) = &plan.parts().policy.turns {
        builder.later = turns
            .later_tools
            .iter()
            .map(|l| (l.name.clone(), l.from_turn))
            .collect();
    }
    builder.summary_offers = plan.parts().policy.live.is_some();
    builder.build(&log, *window, *model, *plan_digest)
}

struct Builder<'a> {
    run_id: Digest32,
    tool_names: &'a BTreeMap<Digest32, String>,
    out: Projection,
    /// (turn, point) -> sequence number and elapsed reading of the `Input`
    /// entry.
    inputs: BTreeMap<(u32, u8, u32), (u64, u64)>,
    /// (turn, attempt) -> the request id of a `Served` entry.
    served: BTreeMap<(u32, u32), u64>,
    /// Packet CTX-2: the file keys handed in by the resets read so far.
    handed: BTreeSet<Digest32>,
    /// Packet HAR-LATE: the plan's tools offered from a later user turn,
    /// with that turn; the user turns whose arrival added tools that no
    /// request has carried yet, each with the model turn it arrived after;
    /// and whether a summary request offers tools
    /// (a live policy).
    later: Vec<(Vec<u8>, u32)>,
    offer_due: Vec<(u32, u32)>,
    summary_offers: bool,
}

fn point_key(turn: u32, point: InputPoint) -> (u32, u8, u32) {
    match point {
        InputPoint::TurnStart => (turn, 1, 0),
        InputPoint::BeforeCall(i) => (turn, 2, i),
        InputPoint::AfterWait(a) => (turn, 3, a),
        InputPoint::AfterModel(a) => (turn, 4, a),
        InputPoint::AfterTool(i) => (turn, 5, i),
        InputPoint::BeforeWait(a) => (turn, 6, a),
        InputPoint::BeforeEnd(a) => (turn, 7, a),
        InputPoint::AwaitAnswer(n) => (turn, 8, n),
    }
}

/// The word of one attempt at the gate, and the digest it brought back under
/// the role it has.
fn attempt_word(
    result: GateResult,
    stalled: bool,
    moved: bool,
) -> (&'static str, (&'static str, Digest32)) {
    match result {
        GateResult::Passed(d) => ("passed", ("pass", d)),
        GateResult::Failed(d) if stalled => ("stalled", ("findings", d)),
        GateResult::Failed(d) if moved => ("moved", ("findings", d)),
        GateResult::Failed(d) => ("not_moved", ("findings", d)),
    }
}

fn op_name(op: MemoryOp) -> &'static str {
    match op {
        MemoryOp::Commit => "commit",
        MemoryOp::Recall => "recall",
    }
}

impl<'a> Builder<'a> {
    fn new(run_id: Digest32, tool_names: &'a BTreeMap<Digest32, String>) -> Builder<'a> {
        Builder {
            run_id,
            tool_names,
            out: Projection::default(),
            inputs: BTreeMap::new(),
            served: BTreeMap::new(),
            handed: BTreeSet::new(),
            later: Vec::new(),
            offer_due: Vec::new(),
            summary_offers: false,
        }
    }

    fn input_at(&self, turn: u32, point: InputPoint) -> Option<u64> {
        self.inputs
            .get(&point_key(turn, point))
            .map(|(seq, _)| *seq)
    }

    fn elapsed_at(&self, turn: u32, point: InputPoint) -> Option<u64> {
        self.inputs.get(&point_key(turn, point)).map(|(_, e)| *e)
    }

    /// `end` less `start`, when both readings are in the chain. Readings
    /// never go back (the loop keeps the largest), so this never underflows
    /// on a chain the loop wrote; a hand-made one that goes back has none.
    fn between(&self, turn: u32, start: InputPoint, end: InputPoint) -> Option<u64> {
        let (s, e) = (self.elapsed_at(turn, start)?, self.elapsed_at(turn, end)?);
        e.checked_sub(s)
    }

    /// The latency of model attempt `attempt` of `turn` (from 1).
    fn model_latency(&self, turn: u32, attempt: u32) -> Option<u64> {
        let start = if attempt == 1 {
            InputPoint::TurnStart
        } else {
            InputPoint::AfterWait(attempt - 1)
        };
        self.between(turn, start, InputPoint::AfterModel(attempt))
    }

    fn decide(
        &mut self,
        entry: &LoopReceipt,
        ordinal: &mut u32,
        turn: Option<u32>,
        input_seq: Option<u64>,
        (kind, choice, arg): (DecisionKind, &str, Option<i64>),
        from: &[(&str, Digest32)],
    ) {
        let entry_seq = entry.body().seq;
        self.out.decisions.push(DecisionRow {
            run_id: self.run_id,
            entry_seq,
            ordinal: *ordinal,
            turn,
            input_seq,
            kind,
            choice: choice.to_string(),
            arg,
            receipt: entry.digest(),
        });
        for (role, digest) in from {
            self.out.decision_inputs.push(DecisionInputRow {
                run_id: self.run_id,
                entry_seq,
                ordinal: *ordinal,
                role: (*role).to_string(),
                digest: *digest,
            });
        }
        *ordinal += 1;
    }

    fn build(
        mut self,
        log: &LoopLog,
        window: u32,
        model: Digest32,
        plan: Digest32,
    ) -> Result<Projection, OmError> {
        for entry in log.entries() {
            if let EntryKind::Input {
                turn,
                point,
                elapsed_millis,
                cancelled,
            } = &entry.body().kind
            {
                let (name, arg) = match point {
                    InputPoint::TurnStart => ("turn_start", None),
                    InputPoint::BeforeCall(i) => ("before_call", Some(*i)),
                    InputPoint::AfterWait(a) => ("after_wait", Some(*a)),
                    InputPoint::AfterModel(a) => ("after_model", Some(*a)),
                    InputPoint::AfterTool(i) => ("after_tool", Some(*i)),
                    InputPoint::BeforeWait(a) => ("before_wait", Some(*a)),
                    InputPoint::BeforeEnd(a) => ("before_end", Some(*a)),
                    InputPoint::AwaitAnswer(n) => ("await_answer", Some(*n)),
                };
                self.inputs.insert(
                    point_key(*turn, *point),
                    (entry.body().seq, *elapsed_millis),
                );
                self.out.inputs.push(InputRow {
                    run_id: self.run_id,
                    entry_seq: entry.body().seq,
                    receipt: entry.digest(),
                    turn: *turn,
                    point: name.to_string(),
                    point_arg: arg,
                    elapsed_millis: *elapsed_millis,
                    cancelled: *cancelled,
                });
            }
            if let EntryKind::Served {
                turn,
                attempt,
                request_id,
            } = &entry.body().kind
            {
                self.served.insert((*turn, *attempt), *request_id);
            }
            // Packet SEAL: a sealed call's request id is the same column; its
            // record and ticket stay in the loop log, which om-seal reads to
            // join the call to the server's steps.
            if let EntryKind::Sealed {
                turn,
                attempt,
                request_id: Some(request_id),
                ..
            } = &entry.body().kind
            {
                self.served.insert((*turn, *attempt), *request_id);
            }
        }

        let mut last_turn: Option<&TurnBody> = None;
        let mut turn_count = 0u32;
        let mut close = None;
        for entry in log.entries() {
            let mut ordinal = 0u32;
            match &entry.body().kind {
                EntryKind::Open {
                    plan: p,
                    model: m,
                    window: w,
                } => self.decide(
                    entry,
                    &mut ordinal,
                    None,
                    None,
                    (DecisionKind::Open, "opened", Some(i64::from(*w))),
                    &[("plan", *p), ("model", *m)],
                ),
                EntryKind::Input { .. } | EntryKind::Served { .. } | EntryKind::Sealed { .. } => {}
                // Packet GOV: a shadow verdict changed nothing the run did;
                // its receipt is read from the regulator's own log.
                EntryKind::Governed { .. } => {}
                EntryKind::Attempt(a) => {
                    let input = self.input_at(a.turn, InputPoint::AfterTool(a.call));
                    let (choice, result) = attempt_word(a.result, a.stalled, a.moved);
                    self.decide(
                        entry,
                        &mut ordinal,
                        Some(a.turn),
                        input,
                        (DecisionKind::Attempt, choice, Some(i64::from(a.number))),
                        &[
                            ("gate", a.gate),
                            ("approach", a.approach),
                            ("cause", a.cause),
                            ("changes", a.changes),
                            result,
                        ],
                    );
                }
                EntryKind::Intent {
                    turn,
                    call,
                    executor,
                    dispatch,
                    args,
                } => {
                    let input = self.input_at(*turn, InputPoint::BeforeCall(*call));
                    self.decide(
                        entry,
                        &mut ordinal,
                        Some(*turn),
                        input,
                        (
                            DecisionKind::Intent,
                            dispatch_name(dispatch),
                            Some(i64::from(*call)),
                        ),
                        &[("executor", *executor), ("args", *args)],
                    );
                }
                EntryKind::Archive {
                    turn,
                    span,
                    messages,
                    pinned,
                    ..
                } => self.decide(
                    entry,
                    &mut ordinal,
                    Some(*turn),
                    None,
                    (
                        DecisionKind::Archive,
                        "archived",
                        Some(i64::from(*messages)),
                    ),
                    &[("span", *span), ("pinned", *pinned)],
                ),
                EntryKind::Reset(r) => {
                    let input = self.input_at(r.turn, InputPoint::TurnStart);
                    let mut from =
                        vec![("facts", r.facts), ("text", r.text), ("dropped", r.dropped)];
                    let choice = match r.memory {
                        ResetMemory::None => "no_memory",
                        ResetMemory::Committed { memory, answer } => {
                            from.push(("memory", memory));
                            from.push(("answer", answer));
                            "committed"
                        }
                        ResetMemory::Failed { memory } => {
                            from.push(("memory", memory));
                            "commit_failed"
                        }
                    };
                    self.decide(
                        entry,
                        &mut ordinal,
                        Some(r.turn),
                        input,
                        (DecisionKind::Reset, choice, Some(i64::from(r.number))),
                        &from,
                    );
                }
                EntryKind::Handed(h) => {
                    let mut from = vec![("graph", h.graph), ("neighbourhood", h.neighbourhood)];
                    for k in &h.handed {
                        from.push(("handed", *k));
                        self.handed.insert(*k);
                    }
                    for k in &h.cut {
                        from.push(("cut", *k));
                    }
                    self.decide(
                        entry,
                        &mut ordinal,
                        None,
                        None,
                        (
                            DecisionKind::FilesHanded,
                            "handed",
                            Some(h.handed.len() as i64),
                        ),
                        &from,
                    );
                }
                EntryKind::UserTurn(u) => {
                    if self.later.iter().any(|(_, t)| *t == u.index) {
                        self.offer_due.push((u.index, u.after_turn));
                    }
                    let mut from = vec![("text", u.text)];
                    let choice = match u.from {
                        TurnFrom::Plan if u.index == 1 => "task",
                        TurnFrom::Plan => "listed",
                        TurnFrom::Port(id) => {
                            from.push(("port", id));
                            "port"
                        }
                    };
                    self.decide(
                        entry,
                        &mut ordinal,
                        (u.after_turn > 0).then_some(u.after_turn),
                        None,
                        (DecisionKind::UserTurn, choice, Some(i64::from(u.index))),
                        &from,
                    );
                }
                EntryKind::TextYield(y) => {
                    let choice = match y.next {
                        YieldNext::Delivered => "delivered",
                        YieldNext::Ended => "ended",
                        YieldNext::SourceFailed => "source_failed",
                    };
                    self.decide(
                        entry,
                        &mut ordinal,
                        Some(y.turn),
                        None,
                        (
                            DecisionKind::TextYielded,
                            choice,
                            Some(i64::from(y.user_turn)),
                        ),
                        &[("reply", y.reply)],
                    );
                }
                // Packet COORD-1.
                EntryKind::Redesign { number, trigger } => {
                    let (choice, from): (&str, Vec<(&str, Digest32)>) = match trigger {
                        Trigger::StallLimit { .. } => ("stall_limit", Vec::new()),
                        Trigger::SameApproach { .. } => ("same_approach", Vec::new()),
                        Trigger::Ordered { order } => ("ordered", vec![("order", *order)]),
                        Trigger::PlanDue { .. } => ("plan_due", Vec::new()),
                    };
                    self.decide(
                        entry,
                        &mut ordinal,
                        None,
                        None,
                        (DecisionKind::Redesign, choice, Some(i64::from(*number))),
                        &from,
                    );
                }
                EntryKind::Outbox { message, seq, .. } => self.decide(
                    entry,
                    &mut ordinal,
                    None,
                    None,
                    (DecisionKind::BusSent, "proposal", Some(i64::from(*seq))),
                    &[("message", *message)],
                ),
                EntryKind::Inbox { message, body, seq } => {
                    let choice = match body {
                        0x11 => "nudge",
                        0x12 => "order",
                        0x13 => "answer",
                        0x14 => "cancel",
                        other => {
                            return Err(refuse(
                                "an inbox entry names a body that is not a down message",
                                format!("entry={}, body=0x{other:02x}", entry.body().seq),
                            ))
                        }
                    };
                    self.decide(
                        entry,
                        &mut ordinal,
                        None,
                        None,
                        (DecisionKind::BusTaken, choice, Some(i64::from(*seq))),
                        &[("message", *message)],
                    );
                }
                EntryKind::Turn(t) => {
                    self.turn(entry, t, &mut ordinal)?;
                    turn_count += 1;
                    last_turn = Some(t);
                }
                EntryKind::Close {
                    outcome,
                    turns,
                    tool_calls,
                    tokens,
                    summary,
                } => {
                    let name = outcome_name(*outcome);
                    let from: Vec<(&str, Digest32)> =
                        summary.iter().map(|s| ("summary", s.digest)).collect();
                    self.decide(
                        entry,
                        &mut ordinal,
                        None,
                        None,
                        (DecisionKind::Close, &name, None),
                        &from,
                    );
                    close = Some((entry.digest(), name, *turns, *tool_calls, *tokens, *summary));
                }
            }
        }

        let open = log
            .entries()
            .first()
            .map(|e| e.digest())
            .unwrap_or(self.run_id);
        let (close_receipt, outcome, turns, tool_calls, tokens, summary) = match close {
            Some((digest, name, turns, calls, tokens, summary)) => {
                (Some(digest), Some(name), turns, calls, tokens, summary)
            }
            None => (
                None,
                None,
                turn_count,
                last_turn.map_or(0, |t| t.tool_calls_total),
                last_turn.map_or(0, |t| t.tokens_total),
                None,
            ),
        };
        self.out.runs.push(RunRow {
            run_id: self.run_id,
            open_receipt: open,
            close_receipt,
            plan,
            model,
            window,
            entries: log.len() as u64,
            outcome,
            turns,
            tool_calls,
            tokens,
            summary_label: summary.map(|s| summary_label_name(s.label).to_string()),
            summary: summary.map(|s| s.digest),
        });
        self.out.normalize();
        Ok(self.out)
    }

    fn turn(
        &mut self,
        entry: &LoopReceipt,
        t: &TurnBody,
        ordinal: &mut u32,
    ) -> Result<(), OmError> {
        let seq = entry.body().seq;
        let receipt = entry.digest();
        let start = self.input_at(t.turn, InputPoint::TurnStart);
        self.out.turns.push(TurnRow {
            run_id: self.run_id,
            turn: t.turn,
            entry_seq: seq,
            receipt,
            shape: shape_name(t.shape).to_string(),
            request: t.request,
            request_len: t.request_len,
            attempts: count32(t.failures.len() + usize::from(t.reply.is_some()))?,
            replied: t.reply.is_some(),
            calls: count32(t.calls.len())?,
            tokens_total: t.tokens_total,
            tool_calls_total: t.tool_calls_total,
            idle_turns: t.idle_turns,
        });
        self.decide(
            entry,
            ordinal,
            Some(t.turn),
            start,
            (DecisionKind::TurnShape, shape_name(t.shape), None),
            &[("request", t.request)],
        );
        // Packet HAR-LATE: the first request after a user turn that adds
        // tools carries them (a summary request carries a tool list only
        // under a live policy, and the run ends after it).
        // The `UserTurn` entry is minted before the receipt of the turn
        // whose yield received it: that turn's request did not offer the
        // tool; the first one after it does.
        // The next user turn can arrive before that one is recorded, so
        // more than one can wait.
        let due: Vec<u32> = self
            .offer_due
            .iter()
            .filter(|(_, after)| t.turn > *after)
            .map(|(user_turn, _)| *user_turn)
            .collect();
        self.offer_due.retain(|(_, after)| t.turn <= *after);
        for user_turn in due {
            if t.shape == TurnShape::Normal || self.summary_offers {
                let mut from = vec![("request", t.request)];
                let mut added = 0i64;
                for (name, from_turn) in &self.later {
                    if *from_turn == user_turn {
                        from.push(("tool", sha256(name)));
                        added += 1;
                    }
                }
                self.decide(
                    entry,
                    ordinal,
                    Some(t.turn),
                    start,
                    (DecisionKind::ToolsOffered, "added", Some(added)),
                    &from,
                );
            }
        }
        if let Some(role) = t.lead_notice {
            let (name, arg) = notice_name(role);
            self.decide(
                entry,
                ordinal,
                Some(t.turn),
                start,
                (DecisionKind::NoticeLead, name, arg),
                &[],
            );
        }
        for (i, kind) in t.failures.iter().enumerate() {
            let attempt = count32(i + 1)?;
            self.out.model_calls.push(ModelCallRow {
                run_id: self.run_id,
                turn: t.turn,
                attempt,
                entry_seq: seq,
                receipt,
                request: t.request,
                failure: Some(failure_name(kind).to_string()),
                reply: None,
                reply_len: None,
                prompt_tokens: None,
                completion_tokens: None,
                stop: None,
                request_id: self.served.get(&(t.turn, attempt)).copied(),
                latency_millis: self.model_latency(t.turn, attempt),
            });
            let retried = i + 1 < t.failures.len() || t.reply.is_some();
            let (decision, input) = if retried {
                (
                    DecisionKind::ModelRetry,
                    self.input_at(t.turn, InputPoint::AfterWait(attempt)),
                )
            } else {
                (DecisionKind::ModelGaveUp, None)
            };
            self.decide(
                entry,
                ordinal,
                Some(t.turn),
                input,
                (decision, failure_name(kind), Some(i64::from(attempt))),
                &[("request", t.request)],
            );
        }
        if let Some(reply) = &t.reply {
            let attempt = count32(t.failures.len() + 1)?;
            self.out.model_calls.push(ModelCallRow {
                run_id: self.run_id,
                turn: t.turn,
                attempt,
                entry_seq: seq,
                receipt,
                request: t.request,
                failure: None,
                reply: Some(reply.digest),
                reply_len: Some(reply.len),
                prompt_tokens: Some(reply.usage.prompt_tokens),
                completion_tokens: Some(reply.usage.completion_tokens),
                stop: Some(stop_name(&reply.stop).to_string()),
                request_id: self.served.get(&(t.turn, attempt)).copied(),
                latency_millis: self.model_latency(t.turn, attempt),
            });
        }
        for (index, call) in t.calls.iter().enumerate() {
            self.call(entry, t.turn, count32(index)?, call, ordinal);
        }
        if let Some(role) = t.tail_notice {
            let (name, arg) = notice_name(role);
            self.decide(
                entry,
                ordinal,
                Some(t.turn),
                None,
                (DecisionKind::NoticeTail, name, arg),
                &[],
            );
        }
        Ok(())
    }

    fn call(
        &mut self,
        entry: &LoopReceipt,
        turn: u32,
        index: u32,
        call: &CallRecord,
        ordinal: &mut u32,
    ) {
        let mut row = ToolCallRow {
            run_id: self.run_id,
            turn,
            call_index: index,
            entry_seq: entry.body().seq,
            receipt: entry.digest(),
            call_id: call.id,
            name_digest: call.name,
            tool_name: self.tool_names.get(&call.name).cloned(),
            args: call.args,
            shown: call.shown,
            disposition: disposition_name(&call.disposition).to_string(),
            detail: None,
            detail_arg: None,
            dispatch: None,
            executor: None,
            result: None,
            result_len: None,
            pass: None,
            latency_millis: self.between(
                turn,
                InputPoint::BeforeCall(index),
                InputPoint::AfterTool(index),
            ),
        };
        let mut from: Vec<(&str, Digest32)> = vec![
            ("call_id", call.id),
            ("name", call.name),
            ("args", call.args),
            ("shown", call.shown),
        ];
        let kind;
        let choice: String;
        let arg: Option<i64>;
        match &call.disposition {
            Disposition::Refused(refusal) => {
                let (word, n, field) = refusal_name(refusal);
                row.detail = Some(word.clone());
                row.detail_arg = n;
                row.result = field;
                if let Some(f) = field {
                    from.push(("field", f));
                }
                let decided = match refusal {
                    CallRefusal::ReadbackDue { .. }
                    | CallRefusal::ReadbackWrong { .. }
                    | CallRefusal::ReadbackNotDue => DecisionKind::ReadbackRefused,
                    CallRefusal::UnknownTool
                    | CallRefusal::ArgsMalformed(_)
                    | CallRefusal::Schema { .. }
                    | CallRefusal::FinishBesideOthers
                    | CallRefusal::ReplyTruncated
                    | CallRefusal::CallBudget
                    | CallRefusal::ToolBudget
                    | CallRefusal::Denied { .. }
                    | CallRefusal::Skipped(_)
                    | CallRefusal::NoSuchArchive
                    | CallRefusal::PhaseMissing { .. }
                    | CallRefusal::SameApproach { .. }
                    | CallRefusal::AttemptUnstated(_)
                    | CallRefusal::NoSuchCut
                    | CallRefusal::PathRefused(_)
                    | CallRefusal::GraphRefused { .. }
                    | CallRefusal::CodeRefused { .. }
                    | CallRefusal::YieldBesideOthers
                    | CallRefusal::NotYetOffered { .. }
                    | CallRefusal::RedesignDue { .. }
                    | CallRefusal::SameProposal { .. }
                    | CallRefusal::ProposalNotDue
                    | CallRefusal::NotGranted => DecisionKind::CallRefused,
                };
                (kind, choice, arg) = (decided, word, n);
            }
            Disposition::Gated {
                kind: gate,
                dispatch,
            } => {
                row.detail = Some(gate_name(*gate).to_string());
                row.dispatch = Some(dispatch_name(dispatch).to_string());
                (kind, choice, arg) = (DecisionKind::CallGated, gate_name(*gate).to_string(), None);
            }
            Disposition::Ran {
                dispatch,
                executor,
                ended,
                output,
                output_len,
            } => {
                let (word, code) = ended_name(ended);
                row.detail = Some(word.to_string());
                row.detail_arg = code;
                row.dispatch = Some(dispatch_name(dispatch).to_string());
                row.executor = Some(*executor);
                row.result = Some(*output);
                row.result_len = Some(*output_len);
                from.push(("executor", *executor));
                from.push(("output", *output));
                (kind, choice, arg) = (DecisionKind::CallRan, word.to_string(), code);
            }
            Disposition::ExecutorFailed { dispatch, executor } => {
                row.dispatch = Some(dispatch_name(dispatch).to_string());
                row.executor = Some(*executor);
                from.push(("executor", *executor));
                (kind, choice, arg) = (
                    DecisionKind::CallExecutorFailed,
                    dispatch_name(dispatch).to_string(),
                    None,
                );
            }
            Disposition::Finished { summary, pass } => {
                row.result = Some(*summary);
                row.pass = *pass;
                from.push(("summary", *summary));
                if let Some(p) = pass {
                    from.push(("pass", *p));
                }
                let word = if pass.is_some() { "passed" } else { "claimed" };
                row.detail = Some(word.to_string());
                (kind, choice, arg) = (DecisionKind::FinishAccepted, word.to_string(), None);
            }
            Disposition::FinishRefused { findings } => {
                row.result = Some(*findings);
                from.push(("findings", *findings));
                (kind, choice, arg) = (
                    DecisionKind::FinishRefused,
                    "verifier_refused".to_string(),
                    None,
                );
            }
            Disposition::Recalled { span, message } => {
                row.result = Some(*span);
                row.detail_arg = Some(i64::from(*message));
                from.push(("span", *span));
                (kind, choice, arg) = (
                    DecisionKind::RecallServed,
                    "served".to_string(),
                    Some(i64::from(*message)),
                );
            }
            Disposition::Noted { kind: note, record } => {
                let word = match note {
                    NoteKind::Research => "research",
                    NoteKind::Hypothesis => "hypothesis",
                };
                row.detail = Some(word.to_string());
                row.result = Some(*record);
                from.push(("record", *record));
                (kind, choice, arg) = (DecisionKind::NoteKept, word.to_string(), None);
            }
            Disposition::Memory { op, memory, answer } => {
                row.detail = Some(op_name(*op).to_string());
                row.executor = Some(*memory);
                row.result = Some(*answer);
                from.push(("memory", *memory));
                from.push(("answer", *answer));
                (kind, choice, arg) =
                    (DecisionKind::MemoryAnswered, op_name(*op).to_string(), None);
            }
            Disposition::MemoryFailed { op, memory } => {
                row.detail = Some(op_name(*op).to_string());
                row.executor = Some(*memory);
                from.push(("memory", *memory));
                (kind, choice, arg) = (DecisionKind::MemoryFailed, op_name(*op).to_string(), None);
            }
            Disposition::LibraryQueried {
                library,
                query,
                raw,
                answer,
                hits,
                shown: _,
            } => {
                row.detail = Some("queried".to_string());
                row.detail_arg = Some(i64::from(*hits));
                row.executor = Some(*library);
                row.result = Some(*answer);
                from.push(("library", *library));
                from.push(("query", *query));
                from.push(("raw", *raw));
                from.push(("answer", *answer));
                (kind, choice, arg) = (
                    DecisionKind::LibraryAnswered,
                    "queried".to_string(),
                    Some(i64::from(*hits)),
                );
            }
            Disposition::LibraryFailed {
                library,
                query,
                fault,
            } => {
                row.detail = Some(fault.word().to_string());
                row.executor = Some(*library);
                from.push(("library", *library));
                from.push(("query", *query));
                (kind, choice, arg) = (DecisionKind::LibraryFailed, fault.word().to_string(), None);
            }
            Disposition::Proposed { number, message } => {
                row.detail = Some("proposed".to_string());
                row.detail_arg = Some(i64::from(*number));
                row.result = Some(*message);
                from.push(("message", *message));
                (kind, choice, arg) = (
                    DecisionKind::Proposed,
                    "proposed".to_string(),
                    Some(i64::from(*number)),
                );
            }
            Disposition::Restated { reset, next_step } => {
                row.result = Some(*next_step);
                row.detail_arg = Some(i64::from(*reset));
                from.push(("next_step", *next_step));
                (kind, choice, arg) = (
                    DecisionKind::ReadbackOk,
                    "restated".to_string(),
                    Some(i64::from(*reset)),
                );
            }
            Disposition::ReportRecalled { facts, text } => {
                row.result = Some(*text);
                from.push(("facts", *facts));
                from.push(("text", *text));
                (kind, choice, arg) = (DecisionKind::RecallServed, "report".to_string(), None);
            }
            Disposition::FileRead {
                path,
                key,
                content,
                first: _,
                last,
            } => {
                let word = if self.handed.contains(key) {
                    "asked"
                } else {
                    "read"
                };
                row.detail = Some(word.to_string());
                row.detail_arg = Some(i64::from(*last));
                row.result = Some(*content);
                from.push(("path", *path));
                from.push(("key", *key));
                from.push(("content", *content));
                (kind, choice, arg) = (
                    DecisionKind::FileRead,
                    word.to_string(),
                    Some(i64::from(*last)),
                );
            }
            Disposition::GraphWalked {
                entries,
                graph,
                answer,
            } => {
                row.result = Some(*answer);
                row.detail_arg = i64::try_from(*entries).ok();
                from.push(("graph", *graph));
                from.push(("answer", *answer));
                (kind, choice, arg) = (
                    DecisionKind::GraphWalked,
                    "walked".to_string(),
                    i64::try_from(*entries).ok(),
                );
            }
            Disposition::SymbolRead {
                path,
                name,
                key,
                file,
                content,
                graph,
                start,
                end,
                surface,
                body,
            } => {
                let bytes = i64::from(end.saturating_sub(*start));
                row.detail = Some("read".to_string());
                row.detail_arg = Some(bytes);
                row.result = Some(*content);
                from.push(("path", *path));
                from.push(("symbol", *name));
                from.push(("key", *key));
                from.push(("file", *file));
                from.push(("content", *content));
                from.push(("graph", *graph));
                from.push(("surface", *surface));
                from.push(("body", *body));
                (kind, choice, arg) = (DecisionKind::SymbolRead, "read".to_string(), Some(bytes));
            }
            Disposition::SeamWalked {
                path,
                name,
                graph,
                list,
                answer,
                seams,
                listed: _,
            } => {
                row.result = Some(*answer);
                row.detail_arg = Some(i64::from(*seams));
                from.push(("path", *path));
                from.push(("symbol", *name));
                from.push(("graph", *graph));
                from.push(("list", *list));
                from.push(("answer", *answer));
                (kind, choice, arg) = (
                    DecisionKind::SeamWalked,
                    "walked".to_string(),
                    Some(i64::from(*seams)),
                );
            }
            Disposition::Yielded {
                user_turn,
                reply,
                next,
            } => {
                let word = match next {
                    YieldNext::Delivered => "delivered",
                    YieldNext::Ended => "ended",
                    YieldNext::SourceFailed => "source_failed",
                };
                row.detail = Some(word.to_string());
                row.detail_arg = Some(i64::from(*user_turn));
                row.result = Some(*reply);
                from.push(("reply", *reply));
                (kind, choice, arg) = (
                    DecisionKind::Yielded,
                    word.to_string(),
                    Some(i64::from(*user_turn)),
                );
            }
        }
        let input = self.input_at(turn, InputPoint::BeforeCall(index));
        self.out.tool_calls.push(row);
        self.decide(
            entry,
            ordinal,
            Some(turn),
            input,
            (kind, &choice, arg),
            &from,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packet HAR-WALL-END: each kind of reading has its own key, so two
    /// readings of one turn with the same argument never share a row slot.
    #[test]
    fn every_kind_of_reading_has_its_own_key() {
        let points = [
            InputPoint::TurnStart,
            InputPoint::BeforeCall(1),
            InputPoint::AfterWait(1),
            InputPoint::AfterModel(1),
            InputPoint::AfterTool(1),
            InputPoint::BeforeWait(1),
            InputPoint::BeforeEnd(1),
            InputPoint::AwaitAnswer(1),
        ];
        let keys: std::collections::BTreeSet<_> =
            points.iter().map(|p| point_key(3, *p).1).collect();
        assert_eq!(keys.len(), points.len());
    }

    /// Every notice role has its own word, and a numbered role keeps its
    /// number.
    #[test]
    fn every_notice_role_has_its_own_word() {
        let roles = [
            NoticeRole::TimeWarning,
            NoticeRole::TimeUp,
            NoticeRole::Schedule(1),
            NoticeRole::IdleContinue,
            NoticeRole::RepeatWarning,
            NoticeRole::Truncated,
            NoticeRole::Archived(1),
            NoticeRole::Reset(1),
            NoticeRole::Pinned(3),
            NoticeRole::Nudge(1),
            NoticeRole::Redesign(1),
            NoticeRole::Answer(1),
            NoticeRole::Untyped,
            NoticeRole::Core,
        ];
        let words: BTreeSet<&str> = roles.iter().map(|r| notice_name(*r).0).collect();
        assert_eq!(words.len(), roles.len());
        assert_eq!(notice_name(NoticeRole::Pinned(3)), ("pinned", Some(3)));
    }

    #[test]
    fn a_path_fault_has_its_word_its_number_and_its_digest() {
        let c = Digest32([5; 32]);
        let plain = |f: PathFault| {
            let (word, n, d) = path_fault_name(&f);
            assert_eq!((n, d), (None, None), "{word}");
            word
        };
        assert_eq!(
            [
                PathFault::Absolute,
                PathFault::DotDot,
                PathFault::NotCanonical,
                PathFault::Escapes,
                PathFault::NotAFile,
                PathFault::Missing,
                PathFault::TooLarge,
                PathFault::Unreadable,
                PathFault::Excluded,
                PathFault::SymlinkComponent,
                PathFault::OutOfSlice,
            ]
            .map(plain),
            [
                "path_absolute",
                "path_dot_dot",
                "path_not_canonical",
                "path_escapes",
                "path_not_a_file",
                "path_missing",
                "path_too_large",
                "path_unreadable",
                "path_excluded",
                "path_symlink_component",
                "path_out_of_slice",
            ]
        );
        assert_eq!(
            path_fault_name(&PathFault::NotText { content: c }),
            ("path_not_text".to_string(), None, Some(c))
        );
        assert_eq!(
            path_fault_name(&PathFault::LineRange {
                content: c,
                lines: 9
            }),
            ("path_line_range".to_string(), Some(9), Some(c))
        );
    }

    #[test]
    fn the_words_and_numbers_no_recorded_run_holds() {
        // Bit 0 for the research note missing, bit 1 for the hypothesis.
        for (research, hypothesis, bits) in [(true, false, 1), (false, true, 2), (true, true, 3)] {
            let missing = CallRefusal::PhaseMissing {
                research,
                hypothesis,
            };
            assert_eq!(refusal_name(&missing).1, Some(bits));
        }
        let tool = Dispatch::Tool {
            tool: om_harness::ir::harness::ToolId {
                name: Digest32([2; 32]),
                schema: Digest32([4; 32]),
            },
            args: Digest32([3; 32]),
            args_len: 0,
            grant: None,
        };
        assert_eq!(
            [dispatch_name(&Dispatch::Process), dispatch_name(&tool)],
            ["process", "tool"]
        );
        assert_eq!(
            [op_name(MemoryOp::Commit), op_name(MemoryOp::Recall)],
            ["commit", "recall"]
        );
        assert_eq!(
            [
                shape_name(TurnShape::Normal),
                shape_name(TurnShape::Summary)
            ],
            ["normal", "summary"]
        );
        let d = Digest32([1; 32]);
        let failed = GateResult::Failed(d);
        assert_eq!(
            [
                attempt_word(GateResult::Passed(d), true, true),
                attempt_word(failed, true, true),
                attempt_word(failed, false, true),
                attempt_word(failed, false, false),
            ],
            [
                ("passed", ("pass", d)),
                ("stalled", ("findings", d)),
                ("moved", ("findings", d)),
                ("not_moved", ("findings", d)),
            ]
        );
    }

    #[test]
    fn a_latency_is_the_reading_after_less_the_reading_before() {
        let names = BTreeMap::new();
        let mut b = Builder::new(Digest32([0; 32]), &names);
        for (point, millis) in [
            (InputPoint::TurnStart, 10),
            (InputPoint::AfterModel(1), 17),
            (InputPoint::AfterWait(1), 30),
            (InputPoint::AfterModel(2), 70),
            (InputPoint::AfterModel(3), 80),
        ] {
            b.inputs.insert(point_key(4, point), (0, millis));
        }
        assert_eq!(b.elapsed_at(4, InputPoint::TurnStart), Some(10));
        assert_eq!(b.elapsed_at(5, InputPoint::TurnStart), None);
        // Attempt 1 from the turn's start, attempt 2 from the wait before it.
        assert_eq!(
            [1, 2, 3].map(|a| b.model_latency(4, a)),
            [Some(7), Some(40), None]
        );
        // A reading that goes back gives no latency.
        let back = b.between(4, InputPoint::AfterModel(1), InputPoint::TurnStart);
        assert_eq!(back, None);
    }
}
