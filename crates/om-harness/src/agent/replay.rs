//! Replay of a loop log (the loop's half of gate G-HAR-2; contract C15 b,
//! C99 a: the receipt ledger is the only durable state, and resuming is
//! replaying it).
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! [`replay_loop`] runs the same machine as the live loop, with recorded ports
//! instead of live ones:
//!
//! - the model answers with the replies the log's turn receipts name, fetched
//!   from the store by digest (and each failed attempt the receipt lists comes
//!   first, as the same typed failure);
//! - the run control gives back the recorded `Input` readings in order;
//! - the tools answer with what each call's disposition records: a refused
//!   gate, or the executor identity, how the call ended and the stored output.
//! - a turn port (packet HAR-TURN, only when the plan's turns come from a
//!   port) answers with what the chain records: each `UserTurn` entry from
//!   the port gives back its text from the store by digest, a
//!   `Yielded { Ended }` call gives back the end, and a
//!   `Yielded { SourceFailed }` call the refusal, and a `TextYield` entry
//!   (packet HAR-YIELD) the end or the refusal it records in the same way;
//!   its identity is the one the first such entry names. A listed plan needs no port: the turns are
//!   in the plan.
//! - a bus (packet COORD-1, only under a coordination policy) answers each
//!   poll and each wait with the messages of the `Inbox` entries that
//!   follow its reading, read from the store by digest: never from a bus.
//!   The pause's reading is the `AwaitAnswer` entry. What the run sent is
//!   taken and dropped: its bytes are rebuilt by the machine, must be in the
//!   store, and are compared through the `Outbox` entries' digests.
//! - the verifier, the memory, the workspace, the code graph, the library and
//!   the regulator, where the plan names them, answer in the same way from
//!   what the chain records, with the bytes it names read from the store.
//!   None of the live ones is asked.
//!
//! The machine mints a fresh log. Replay accepts only if that log is, entry by
//! entry, the log it was given: every digest equal. Anything else is a refusal
//! that names the first entry that differs, so a changed plan, a swapped
//! reply, an edited tool result or a different loop rule cannot pass for the
//! same run.
//!
//! # Stated limits
//!
//! - Replay reproduces the decisions and the digests of what was recorded. It
//!   does not run a tool or a model again, so it says nothing about whether a
//!   live run would answer the same.
//! - It cannot continue a cut-off run live: a log with no `Close` is refused.
//!   A new run from a turn of a finished one is [`super::run_loop_from`].
//! - The text of a failed model call and of an executor failure are not in the
//!   chain, so they are not replayed: the live run has them in
//!   [`LoopRun::faults`]. The run replay returns has a fault at each of the
//!   same turns and sites, and its text says that it was recorded.

use super::code::{
    decode_seams, CodePort, CodeRefusal, CodeSeam, FileFact, SymbolFact, SymbolKind,
};
use super::log::{LoopLog, LoopReceipt};
use super::ports::{
    BusPort, Dispatched, LibraryError, LibraryPort, LoopOption, LoopPorts, LoopVerdict, MemoryPort,
    ModelError, ModelPort, Reading, RegulatorPort, RunControl, ToolPort, TurnAnswer, TurnPort,
    VerifierPort, VerifyAnswer,
};
use super::run::{refuse, run_loop_ports, LoopRun};
use super::workspace::{ListFault, Listing, WorkspaceFault, WorkspacePort};
use crate::digest::sha256;
use crate::executor::{CallLimits, Execution};
use crate::ir::harness::{Budget, Capability, Command, Digest32, Dispatch, RefusalKind, ToolCall};
use crate::ir::harness_loop::{
    CallRefusal, CodeFault, Disposition, EntryKind, Exclusion, InputPoint, LibraryAnswer,
    LibraryFault, LoopPlan, LoopPoint, MemoryAnswer, ModelFailureKind, ModelReply, PathFault,
    ResetMemory, TurnFrom, TurnSource, YieldNext,
};
use crate::store::{DeliverableStore, ReplayStore};
use om_ir::OmError;
use std::cell::RefCell;
use std::collections::VecDeque;

/// What a Sealed entry recorded: the request id, and the record and ticket.
pub(super) type SealedReading = (Option<u64>, Option<(Digest32, u64)>);

/// What the model port is asked in replay.
pub(super) struct RecordedModel {
    pub(super) identity: Digest32,
    pub(super) window: u32,
    pub(super) answers: VecDeque<Result<ModelReply, ModelFailureKind>>,
    /// The server's request id of each model attempt the log reads after
    /// (an `AfterModel` input), in order: the recorded `Served` entry's, or
    /// none (packet LOOP-2).
    served: VecDeque<Option<u64>>,
    /// The id of the attempt just answered.
    current: Option<u64>,
    /// Packet SEAL: each attempt's recorded `Sealed` entry, in order.
    sealed: VecDeque<SealedReading>,
    /// What served the attempt just answered, under a sealed plan.
    current_at: Option<(Digest32, u64)>,
    /// A live model has answered since ([`super::resume`]).
    pub(super) spent: bool,
    fault: Option<String>,
}

impl ModelPort for RecordedModel {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn context_window(&self) -> Option<u32> {
        Some(self.window)
    }

    fn complete(
        &mut self,
        _request: &crate::ir::harness_loop::ModelRequest,
        _wall_millis: u64,
    ) -> Result<ModelReply, ModelError> {
        self.current = self.served.pop_front().flatten();
        if let Some((id, at)) = self.sealed.pop_front() {
            self.current = id;
            self.current_at = at;
        }
        match self.answers.pop_front() {
            Some(Ok(reply)) => Ok(reply),
            Some(Err(kind)) => Err(ModelError::new(
                kind,
                "recorded failure: the words of the live failure are not in the chain",
            )),
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop asked the model more often than the log records".to_string()
                });
                Err(ModelError::new(
                    ModelFailureKind::Unsupported,
                    "no recorded reply left",
                ))
            }
        }
    }

    fn served_id(&self) -> Option<u64> {
        self.current
    }

    fn served_at(&self) -> Option<(Digest32, u64)> {
        self.current_at
    }
}

pub(super) struct RecordedControl {
    pub(super) readings: VecDeque<Reading>,
    fault: Option<String>,
}

impl RunControl for RecordedControl {
    fn read(&mut self) -> Reading {
        match self.readings.pop_front() {
            Some(r) => r,
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop read the run control more often than the log records".to_string()
                });
                Reading {
                    elapsed_millis: u64::MAX,
                    cancelled: true,
                }
            }
        }
    }

    fn pause(&mut self, _millis: u64) {}
}

pub(super) enum Step {
    ResolveTool(Result<Digest32, RefusalKind>),
    ResolveProcess(Result<Digest32, RefusalKind>),
    CallTool(Dispatched),
    CallProcess(Dispatched),
}

pub(super) struct RecordedTools {
    pub(super) steps: VecDeque<Step>,
    fault: Option<String>,
}

impl RecordedTools {
    fn mismatch(&mut self, asked: &str) {
        self.fault.get_or_insert_with(|| {
            format!("the loop asked the tools for {asked} where the log records something else")
        });
    }
}

impl ToolPort for RecordedTools {
    fn resolve_tool(&mut self, _grant: &Capability) -> Result<Digest32, RefusalKind> {
        match self.steps.pop_front() {
            Some(Step::ResolveTool(answer)) => answer,
            _ => {
                self.mismatch("a tool resolution");
                Err(RefusalKind::ExecutorNotAttached)
            }
        }
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        match self.steps.pop_front() {
            Some(Step::ResolveProcess(answer)) => answer,
            _ => {
                self.mismatch("a process resolution");
                Err(RefusalKind::ExecutorNotAttached)
            }
        }
    }

    fn call_tool(
        &mut self,
        _executor: Digest32,
        _call: &ToolCall,
        _limits: &CallLimits,
    ) -> Dispatched {
        match self.steps.pop_front() {
            Some(Step::CallTool(done)) => done,
            _ => {
                self.mismatch("a tool call");
                Dispatched::Failed(refuse("no recorded tool call", "replay"))
            }
        }
    }

    fn call_process(&mut self, _command: &Command, _budget: &Budget) -> Dispatched {
        match self.steps.pop_front() {
            Some(Step::CallProcess(done)) => done,
            _ => {
                self.mismatch("a process call");
                Dispatched::Failed(refuse("no recorded process call", "replay"))
            }
        }
    }
}

pub(super) struct RecordedVerifier {
    pub(super) answers: VecDeque<VerifyAnswer>,
    fault: Option<String>,
}

impl VerifierPort for RecordedVerifier {
    fn verify(&mut self, _name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        match self.answers.pop_front() {
            Some(answer) => Ok(answer),
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop asked the verifier more often than the log records".to_string()
                });
                Ok(VerifyAnswer::Fail(b"no recorded verifier answer".to_vec()))
            }
        }
    }
}

/// The regulator in replay (packet GOV): each verdict the log records, in
/// order, given back at the same point with the same default. The
/// regulator's own log replays apart (om-regulator `replay`), and its head
/// binds the receipts these entries name.
struct RecordedRegulator {
    verdicts: VecDeque<(u32, LoopPoint, u16, LoopVerdict)>,
    fault: Option<String>,
}

impl RegulatorPort for RecordedRegulator {
    fn decide(
        &mut self,
        point: LoopPoint,
        turn: u32,
        default: u16,
        _options: &[LoopOption],
    ) -> Result<LoopVerdict, OmError> {
        match self.verdicts.pop_front() {
            Some((t, p, d, verdict)) if (t, p, d) == (turn, point, default) => Ok(verdict),
            other => {
                let words = format!(
                    "the loop reached a governed point the log does not record next (turn={turn}, point={point:?}, default={default}; log: {:?})",
                    other.map(|(t, p, d, _)| (t, p, d))
                );
                self.fault.get_or_insert(words.clone());
                Err(refuse_replay(&words, "the machine left the log"))
            }
        }
    }
}

/// The memory in replay: the answers the receipts name, read from the run's
/// store (packet LOOP-2, H-LIB-2). The memory itself is never opened.
struct RecordedMemory {
    identity: Digest32,
    answers: VecDeque<Result<MemoryAnswer, ()>>,
    fault: Option<String>,
}

impl RecordedMemory {
    fn next(&mut self) -> Result<MemoryAnswer, OmError> {
        match self.answers.pop_front() {
            Some(Ok(answer)) => Ok(answer),
            Some(Err(())) => Err(refuse(
                "the memory failed: the words of the live failure are not in the chain",
                "recorded",
            )),
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop asked the memory more often than the log records".to_string()
                });
                Err(refuse("no recorded memory answer", "replay"))
            }
        }
    }
}

impl MemoryPort for RecordedMemory {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn commit(&mut self, _: &[u8], _: Digest32, _: &[Digest32]) -> Result<MemoryAnswer, OmError> {
        self.next()
    }

    fn recall(&mut self, _: &[u8], _: u32) -> Result<MemoryAnswer, OmError> {
        self.next()
    }
}

/// The library in replay (packet LIB-PORT): the answers the receipts name,
/// read from the run's store, and the recorded faults, in call order. No
/// library is asked and nothing is sent: a call the log does not record is
/// a fault that refuses the replay.
pub(super) struct RecordedLibrary {
    identity: Digest32,
    pub(super) answers: VecDeque<Result<LibraryAnswer, LibraryFault>>,
    fault: Option<String>,
}

impl LibraryPort for RecordedLibrary {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn query(&mut self, _: &[u8], _: u32) -> Result<LibraryAnswer, LibraryError> {
        match self.answers.pop_front() {
            Some(Ok(answer)) => Ok(answer),
            Some(Err(fault)) => Err(LibraryError::new(
                fault,
                "recorded failure: the words of the live failure are not in the chain",
            )),
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop asked the library more often than the log records, and replay asks no network".to_string()
                });
                Err(LibraryError::new(
                    LibraryFault::Unreachable,
                    "no recorded library answer",
                ))
            }
        }
    }
}

/// The workspace in replay (packet CTX-2): the bytes and the refusals the
/// receipts name, read from the run's store, in call order. No workspace is
/// opened, so a file changed or gone after the run changes nothing.
pub(super) struct RecordedWorkspace {
    pub(super) answers: VecDeque<Result<Vec<u8>, WorkspaceFault>>,
    fault: Option<String>,
}

impl WorkspacePort for RecordedWorkspace {
    fn read(&mut self, _: &[u8], _: u64) -> Result<Vec<u8>, WorkspaceFault> {
        match self.answers.pop_front() {
            Some(answer) => answer,
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop asked the workspace more often than the log records".to_string()
                });
                Err(WorkspaceFault::Unreadable(
                    "no recorded workspace answer".to_string(),
                ))
            }
        }
    }

    /// A run never lists its workspace; a replay that is asked to records
    /// the fault and answers nothing.
    fn list(&mut self, _: &[Exclusion]) -> Listing {
        self.fault.get_or_insert_with(|| {
            "the loop listed the workspace, which a run never does".to_string()
        });
        Err(ListFault {
            path: Vec::new(),
            fault: WorkspaceFault::Unreadable("a replay holds no listing".to_string()),
        })
    }
}

/// One answer of the code graph, as a receipt records it (packet CODE-4).
pub(super) enum CodeAnswer {
    /// The fact the loop read, and the count of the name's definitions.
    Symbol(SymbolFact, u32),
    Seams(Vec<CodeSeam>, u32),
    Refused(CodeRefusal),
}

/// The fact a symbol read's receipt records: its span, its file's key and
/// its digests. The kind and the line are not in the chain and the loop
/// reads neither.
fn recorded_fact(
    start: u32,
    end: u32,
    file_key: Digest32,
    surface: Digest32,
    body: Digest32,
) -> SymbolFact {
    SymbolFact {
        path: Vec::new(),
        name: Vec::new(),
        kind: SymbolKind::Function,
        start,
        end,
        line: 0,
        file_key,
        surface,
        body,
    }
}

/// The code graph in replay (packet CODE-4): the answers the receipts
/// name, in call order, with the plan's graph digest. No graph is built
/// and no file is parsed. The loop asks only for a symbol and for a page
/// of seams; any other question, a question of the wrong kind or one
/// question too many records a fault, which fails the replay.
pub(super) struct RecordedCode {
    graph: Digest32,
    c_family: bool,
    pub(super) answers: RefCell<VecDeque<CodeAnswer>>,
    fault: RefCell<Option<String>>,
}

impl RecordedCode {
    fn refuse(&self, what: &str) -> CodeRefusal {
        self.fault
            .borrow_mut()
            .get_or_insert_with(|| what.to_string());
        CodeRefusal::NoSuchFile { path: Vec::new() }
    }
}

impl CodePort for RecordedCode {
    fn graph_digest(&self) -> Digest32 {
        self.graph
    }

    fn c_family(&self) -> bool {
        self.c_family
    }

    fn file(&self, _: &[u8]) -> Result<FileFact, CodeRefusal> {
        Err(self.refuse("the loop asked the code graph for a file, which a run never does"))
    }

    fn symbols_of(&self, _: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        Err(self.refuse("the loop listed a file's symbols, which a run never does"))
    }

    fn symbol(&self, _: &[u8], _: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        Err(self.refuse("the loop asked for every definition of a symbol, which a run never does"))
    }

    fn first_symbol(&self, _: &[u8], _: &[u8]) -> Result<(Option<SymbolFact>, u32), CodeRefusal> {
        let next = self.answers.borrow_mut().pop_front();
        match next {
            Some(CodeAnswer::Symbol(first, definitions)) => Ok((Some(first), definitions)),
            Some(CodeAnswer::Refused(refusal)) => Err(refusal),
            Some(CodeAnswer::Seams(..)) => Err(self.refuse(
                "the loop asked the code graph for a symbol where the log records a seam walk",
            )),
            None => {
                Err(self.refuse("the loop asked the code graph more often than the log records"))
            }
        }
    }

    fn seams(&self, _: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        Err(self.refuse("the loop asked the code graph for every seam, which a run never does"))
    }

    fn seam_page(
        &self,
        _: &[(Vec<u8>, Vec<u8>)],
        _: u32,
    ) -> Result<(Vec<CodeSeam>, u32), CodeRefusal> {
        let next = self.answers.borrow_mut().pop_front();
        match next {
            Some(CodeAnswer::Seams(seams, total)) => Ok((seams, total)),
            Some(CodeAnswer::Refused(refusal)) => Err(refusal),
            Some(CodeAnswer::Symbol(..)) => Err(self.refuse(
                "the loop asked the code graph for seams where the log records a symbol read",
            )),
            None => {
                Err(self.refuse("the loop asked the code graph more often than the log records"))
            }
        }
    }

    fn outside_digest(&self, _: &[u8], _: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        Err(self
            .refuse("the loop asked the code graph for an outside digest, which a run never does"))
    }

    fn bytes(&self, _: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        Err(self.refuse("the loop asked the code graph for a file's bytes, which a run never does"))
    }
}

/// The turn source in replay (packet HAR-TURN): the turns the `UserTurn`
/// entries name, read from the run's store, and the end or the failure a
/// yield records, in chain order. No source is asked. Used only when the
/// plan takes its turns from a port; listed turns are in the plan.
struct RecordedTurns {
    identity: Digest32,
    answers: VecDeque<Result<TurnAnswer, ()>>,
    fault: Option<String>,
}

impl TurnPort for RecordedTurns {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn next_turn(&mut self, _: u32, _: &[u8]) -> Result<TurnAnswer, OmError> {
        match self.answers.pop_front() {
            Some(Ok(answer)) => Ok(answer),
            Some(Err(())) => Err(refuse(
                "the turn source failed: the words of the live failure are not in the chain",
                "recorded",
            )),
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop asked the turn source more often than the log records".to_string()
                });
                Err(refuse("no recorded user turn", "replay"))
            }
        }
    }
}

/// The bus in replay (packet COORD-1): each read gives back the batch the
/// chain recorded after that read's reading, in order. A read the log does
/// not record is a departure.
pub(super) struct RecordedBus {
    pub(super) batches: VecDeque<Vec<Vec<u8>>>,
    fault: Option<String>,
}

impl RecordedBus {
    fn next(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        match self.batches.pop_front() {
            Some(batch) => Ok(batch),
            None => {
                self.fault.get_or_insert_with(|| {
                    "the loop read the bus more often than the log records".to_string()
                });
                Err(refuse("no recorded bus read left", "replay"))
            }
        }
    }
}

impl BusPort for RecordedBus {
    fn identity(&self) -> Digest32 {
        sha256(b"om-loop replay: the bus is the chain's Inbox entries")
    }

    fn send(&mut self, _: &[u8]) -> Result<(), OmError> {
        Ok(())
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        self.next()
    }

    fn wait(&mut self, _: u64) -> Result<Vec<Vec<u8>>, OmError> {
        self.next()
    }

    /// Replay feeds no coordinator: the chain it rebuilds is compared with
    /// the record, which is the tap's content.
    fn sealed(&mut self, _: &LoopReceipt) -> Result<(), OmError> {
        Ok(())
    }
}

pub(super) fn refuse_replay(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.loop.replay: {what} ({detail})"))
}

fn load<S: DeliverableStore + ?Sized>(
    store: &S,
    digest: &Digest32,
    what: &str,
    (entry, turn): (usize, u32),
) -> Result<Vec<u8>, OmError> {
    store.get(digest)?.ok_or_else(|| {
        refuse_replay(
            "the store does not hold bytes the log names",
            format!("what={what}, entry={entry}, turn={turn}, digest={digest}"),
        )
    })
}

/// The ports a stretch of a chain answers from, each with the answers its
/// entries record, in order.
pub(super) struct Recorded {
    pub(super) model: RecordedModel,
    pub(super) control: RecordedControl,
    pub(super) tools: RecordedTools,
    pub(super) verifier: RecordedVerifier,
    memory: RecordedMemory,
    pub(super) workspace: RecordedWorkspace,
    turns: RecordedTurns,
    pub(super) code: Option<RecordedCode>,
    pub(super) library: Option<RecordedLibrary>,
    pub(super) bus: RecordedBus,
    regulator: RecordedRegulator,
}

impl Recorded {
    /// The first time the loop asked for what the record does not hold.
    pub(super) fn fault(&self) -> Option<String> {
        [
            &self.model.fault,
            &self.control.fault,
            &self.tools.fault,
            &self.verifier.fault,
            &self.memory.fault,
            &self.workspace.fault,
            &self.turns.fault,
            &self.bus.fault,
            &self.regulator.fault,
        ]
        .into_iter()
        .flatten()
        .next()
        .cloned()
        .or_else(|| self.code.as_ref().and_then(|c| c.fault.borrow().clone()))
        .or_else(|| self.library.as_ref().and_then(|l| l.fault.clone()))
    }
}

/// Reads what `entries`, the chain of a run of `plan` or its beginning up to
/// the start of a turn, record of each port.
pub(super) fn recorded<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    entries: &[LoopReceipt],
    store: &S,
) -> Result<Recorded, OmError> {
    let Some(first) = entries.first() else {
        return Err(refuse_replay("the log is empty", "entries=0"));
    };
    let EntryKind::Open {
        plan: recorded_plan,
        model,
        window,
    } = first.body().kind
    else {
        return Err(refuse_replay("the first entry is not an Open", "entry=0"));
    };
    let plan_digest = sha256(&plan.encode());
    if recorded_plan != plan_digest {
        return Err(refuse_replay(
            "the log is of another plan",
            format!("recorded={recorded_plan}, plan={plan_digest}"),
        ));
    }
    let mut answers = VecDeque::new();
    let mut readings = VecDeque::new();
    let mut steps = VecDeque::new();
    let mut verify_answers = VecDeque::new();
    let mut served = VecDeque::new();
    let mut sealed = VecDeque::new();
    let mut governed = VecDeque::new();
    let mut memory_answers = VecDeque::new();
    let mut memory_identity = None;
    let mut workspace_answers = VecDeque::new();
    let mut code_answers = VecDeque::new();
    let mut turn_answers = VecDeque::new();
    let mut turn_identity = None;
    let mut library_answers = VecDeque::new();
    let verified = plan.parts().verifier.is_some();
    // Packet COORD-1: the bus is read right after the turn-start and
    // after-tool readings of a plan that takes nudges, and at each pause;
    // what each read gave is the run of `Inbox` entries after its reading.
    let coord = plan.parts().policy.coord.as_ref();
    let nudges = coord.is_some_and(|c| c.nudges);
    let mut bus_batches: VecDeque<Vec<Vec<u8>>> = VecDeque::new();
    let mut collecting = false;
    for (entry_index, entry) in entries.iter().enumerate() {
        let kind = &entry.body().kind;
        if coord.is_none()
            && matches!(
                kind,
                EntryKind::Redesign { .. }
                    | EntryKind::Outbox { .. }
                    | EntryKind::Inbox { .. }
                    | EntryKind::Input {
                        point: InputPoint::AwaitAnswer(_),
                        ..
                    }
            )
        {
            return Err(refuse_replay(
                "the log holds a coordination entry and the plan has no coordination policy",
                format!("entry={entry_index}"),
            ));
        }
        let reads_bus = match kind {
            EntryKind::Input { point, .. } => match point {
                InputPoint::AwaitAnswer(_) => true,
                InputPoint::TurnStart | InputPoint::AfterTool(_) => nudges,
                _ => false,
            },
            _ => false,
        };
        if reads_bus {
            bus_batches.push_back(Vec::new());
            collecting = true;
        } else if let EntryKind::Inbox { message, .. } = kind {
            let Some(batch) = bus_batches.back_mut().filter(|_| collecting) else {
                return Err(refuse_replay(
                    "an inbox entry follows no read of the bus",
                    format!("entry={entry_index}"),
                ));
            };
            let Some(bytes) = store.get(message)? else {
                return Err(refuse_replay(
                    "the store does not hold a bus message the log names, and replay asks no bus",
                    format!("entry={entry_index}, message={message}"),
                ));
            };
            batch.push(bytes);
        } else {
            collecting = false;
        }
        match kind {
            EntryKind::Input {
                elapsed_millis,
                cancelled,
                point,
                ..
            } => {
                readings.push_back(Reading {
                    elapsed_millis: *elapsed_millis,
                    cancelled: *cancelled,
                });
                if matches!(point, InputPoint::AfterModel(_)) {
                    served.push_back(None);
                }
            }
            EntryKind::Served {
                turn, request_id, ..
            } => match served.back_mut() {
                Some(slot @ None) => *slot = Some(*request_id),
                _ => {
                    return Err(refuse_replay(
                        "a served request id follows no model attempt's reading",
                        format!("turn={turn}"),
                    ))
                }
            },
            EntryKind::Sealed { request_id, at, .. } => sealed.push_back((*request_id, *at)),
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed,
                receipt,
            } => governed.push_back((
                *turn,
                *point,
                *default,
                LoopVerdict {
                    proposed: *proposed,
                    receipt: *receipt,
                },
            )),
            EntryKind::Turn(turn) => {
                for kind in &turn.failures {
                    answers.push_back(Err(*kind));
                }
                if let Some(record) = &turn.reply {
                    let bytes = load(store, &record.digest, "reply", (entry_index, turn.turn))?;
                    answers.push_back(Ok(ModelReply::decode(&bytes)?));
                }
                for call in &turn.calls {
                    match &call.disposition {
                        Disposition::Gated { kind, dispatch } => {
                            if matches!(
                                kind,
                                RefusalKind::ExecutorNotAttached | RefusalKind::ToolNotOffered
                            ) {
                                steps.push_back(match dispatch {
                                    Dispatch::Process => Step::ResolveProcess(Err(*kind)),
                                    Dispatch::Tool { .. } => Step::ResolveTool(Err(*kind)),
                                });
                            }
                        }
                        Disposition::Ran {
                            dispatch,
                            executor,
                            ended,
                            output,
                            output_len,
                        } => {
                            let bytes =
                                load(store, output, "tool output", (entry_index, turn.turn))?;
                            if bytes.len() as u64 != *output_len {
                                return Err(refuse_replay(
                                    "a stored output is not the length the log records",
                                    format!(
                                        "turn={}, digest={output}, stored_len={}, recorded_len={output_len}",
                                        turn.turn,
                                        bytes.len()
                                    ),
                                ));
                            }
                            let done = Dispatched::Done(Execution {
                                ended: *ended,
                                output: bytes,
                            });
                            match dispatch {
                                Dispatch::Process => {
                                    steps.push_back(Step::ResolveProcess(Ok(*executor)));
                                    steps.push_back(Step::CallProcess(done));
                                }
                                Dispatch::Tool { .. } => {
                                    steps.push_back(Step::ResolveTool(Ok(*executor)));
                                    steps.push_back(Step::CallTool(done));
                                }
                            }
                        }
                        Disposition::ExecutorFailed { dispatch, executor } => {
                            let failed = Dispatched::Failed(refuse(
                                "the executor failed: the words of the live failure are not in the chain",
                                "recorded",
                            ));
                            match dispatch {
                                Dispatch::Process => {
                                    steps.push_back(Step::ResolveProcess(Ok(*executor)));
                                    steps.push_back(Step::CallProcess(failed));
                                }
                                Dispatch::Tool { .. } => {
                                    steps.push_back(Step::ResolveTool(Ok(*executor)));
                                    steps.push_back(Step::CallTool(failed));
                                }
                            }
                        }
                        // The loop answers these itself, from the plan and
                        // the store: no port is asked. A verified finish is
                        // the exception: the port's answer is the stored pass
                        // or the stored findings.
                        // Packet CTX-2: the workspace's answers, in call
                        // order: the stored bytes of a read, and of a read
                        // the loop refused in its bytes; the refusals the
                        // workspace itself made. A refusal the loop made
                        // before asking it asked nothing.
                        Disposition::FileRead { content, .. }
                        | Disposition::Refused(CallRefusal::PathRefused(
                            PathFault::NotText { content } | PathFault::LineRange { content, .. },
                        )) => {
                            let bytes =
                                load(store, content, "file bytes", (entry_index, turn.turn))?;
                            workspace_answers.push_back(Ok(bytes));
                        }
                        Disposition::Refused(CallRefusal::PathRefused(f)) if f.from_workspace() => {
                            workspace_answers.push_back(Err(match f {
                                PathFault::Escapes => WorkspaceFault::Escapes,
                                PathFault::NotAFile => WorkspaceFault::NotAFile,
                                PathFault::Missing => WorkspaceFault::Missing,
                                PathFault::TooLarge => WorkspaceFault::TooLarge,
                                PathFault::SymlinkComponent => WorkspaceFault::SymlinkComponent,
                                PathFault::Unreadable
                                | PathFault::Absolute
                                | PathFault::DotDot
                                | PathFault::NotCanonical
                                | PathFault::NotText { .. }
                                | PathFault::LineRange { .. }
                                | PathFault::Excluded
                                | PathFault::OutOfSlice => WorkspaceFault::Unreadable(
                                    "the workspace could not read the file: the words of the live failure are not in the chain".to_string(),
                                ),
                            }));
                        }
                        // Packet CODE-4: what the code graph answered and,
                        // for a read, what the workspace answered after it,
                        // in call order. A refusal the loop made before the
                        // graph (a path, the slice) asked neither.
                        Disposition::SymbolRead {
                            key,
                            file,
                            start,
                            end,
                            surface,
                            body,
                            ..
                        } => {
                            code_answers.push_back(CodeAnswer::Symbol(
                                recorded_fact(*start, *end, *key, *surface, *body),
                                1,
                            ));
                            let bytes =
                                load(store, file, "symbol file bytes", (entry_index, turn.turn))?;
                            workspace_answers.push_back(Ok(bytes));
                        }
                        Disposition::SeamWalked { list, seams, .. } => {
                            let bytes = load(store, list, "seam list", (entry_index, turn.turn))?;
                            let decoded = decode_seams(&bytes).map_err(|e| {
                                refuse_replay("a seam walk's stored list is not a seam list", e)
                            })?;
                            code_answers.push_back(CodeAnswer::Seams(decoded, *seams));
                        }
                        Disposition::Refused(CallRefusal::CodeRefused { fault, .. }) => {
                            // The fields of a fact the loop did not reach
                            // are not in the chain; the loop reads none of
                            // them on these paths.
                            let unread = |start: u32, end: u32| {
                                recorded_fact(
                                    start,
                                    end,
                                    Digest32::ZERO,
                                    Digest32::ZERO,
                                    Digest32::ZERO,
                                )
                            };
                            match fault {
                                CodeFault::OutOfSlice => {}
                                CodeFault::NoSuchFile => {
                                    code_answers.push_back(CodeAnswer::Refused(
                                        CodeRefusal::NoSuchFile { path: Vec::new() },
                                    ))
                                }
                                CodeFault::FileLevelOnly => code_answers.push_back(
                                    CodeAnswer::Refused(CodeRefusal::FileLevelOnly {
                                        path: Vec::new(),
                                        why: String::new(),
                                    }),
                                ),
                                CodeFault::NoSuchSymbol => code_answers.push_back(
                                    CodeAnswer::Refused(CodeRefusal::NoSuchSymbol {
                                        path: Vec::new(),
                                        name: Vec::new(),
                                    }),
                                ),
                                CodeFault::Ambiguous { definitions } => code_answers
                                    .push_back(CodeAnswer::Symbol(unread(0, 1), *definitions)),
                                CodeFault::TooLarge { bytes } => {
                                    code_answers.push_back(CodeAnswer::Symbol(unread(0, *bytes), 1))
                                }
                                CodeFault::Stale { content, .. } => {
                                    code_answers.push_back(CodeAnswer::Symbol(unread(0, 1), 1));
                                    let bytes = load(
                                        store,
                                        content,
                                        "stale file bytes",
                                        (entry_index, turn.turn),
                                    )?;
                                    workspace_answers.push_back(Ok(bytes));
                                }
                                CodeFault::File(f) => {
                                    code_answers.push_back(CodeAnswer::Symbol(unread(0, 1), 1));
                                    workspace_answers.push_back(match f {
                                        PathFault::NotText { content } => {
                                            Ok(load(store, content, "file bytes", (entry_index, turn.turn))?)
                                        }
                                        PathFault::Escapes => Err(WorkspaceFault::Escapes),
                                        PathFault::NotAFile => Err(WorkspaceFault::NotAFile),
                                        PathFault::Missing => Err(WorkspaceFault::Missing),
                                        PathFault::TooLarge => Err(WorkspaceFault::TooLarge),
                                        PathFault::SymlinkComponent => {
                                            Err(WorkspaceFault::SymlinkComponent)
                                        }
                                        PathFault::Unreadable
                                        | PathFault::Absolute
                                        | PathFault::DotDot
                                        | PathFault::NotCanonical
                                        | PathFault::LineRange { .. }
                                        | PathFault::Excluded
                                        | PathFault::OutOfSlice => Err(WorkspaceFault::Unreadable(
                                            "the workspace could not read the file: the words of the live failure are not in the chain".to_string(),
                                        )),
                                    });
                                }
                            }
                        }
                        Disposition::Refused(_)
                        | Disposition::Recalled { .. }
                        | Disposition::Noted { .. }
                        | Disposition::Restated { .. }
                        | Disposition::ReportRecalled { .. }
                        | Disposition::GraphWalked { .. }
                        | Disposition::Proposed { .. } => {}
                        // Packet HAR-TURN: a delivered turn is answered from
                        // its `UserTurn` entry, which comes before this
                        // receipt; the end and the failure are answered here.
                        Disposition::Yielded { next, .. } => match next {
                            YieldNext::Delivered => {}
                            YieldNext::Ended => turn_answers.push_back(Ok(TurnAnswer::End)),
                            YieldNext::SourceFailed => turn_answers.push_back(Err(())),
                        },
                        Disposition::Memory { memory, answer, .. } => {
                            memory_identity.get_or_insert(*memory);
                            let bytes =
                                load(store, answer, "memory answer", (entry_index, turn.turn))?;
                            memory_answers.push_back(Ok(MemoryAnswer::decode(&bytes)?));
                        }
                        Disposition::MemoryFailed { memory, .. } => {
                            memory_identity.get_or_insert(*memory);
                            memory_answers.push_back(Err(()));
                        }
                        // Packet LIB-PORT: the stored answer, or the
                        // recorded fault. An answer the store does not hold
                        // could only come from the network, which replay
                        // never asks: it is refused, naming the entry.
                        Disposition::LibraryQueried { answer, .. } => {
                            let Some(bytes) = store.get(answer)? else {
                                return Err(refuse_replay(
                                    "the store does not hold a library answer the log names, and replay asks no network",
                                    format!(
                                        "entry={entry_index}, turn={}, answer={answer}",
                                        turn.turn
                                    ),
                                ));
                            };
                            library_answers.push_back(Ok(LibraryAnswer::decode(&bytes)?));
                        }
                        Disposition::LibraryFailed { fault, .. } => {
                            library_answers.push_back(Err(*fault));
                        }
                        Disposition::Finished { pass: None, .. } => {}
                        Disposition::Finished {
                            pass: Some(pass), ..
                        } if verified => {
                            let bytes =
                                load(store, pass, "verifier pass", (entry_index, turn.turn))?;
                            verify_answers.push_back(VerifyAnswer::Pass(bytes));
                        }
                        Disposition::Finished { pass: Some(_), .. } => {}
                        Disposition::FinishRefused { findings } if verified => {
                            let bytes =
                                load(store, findings, "finish findings", (entry_index, turn.turn))?;
                            verify_answers.push_back(VerifyAnswer::Fail(bytes));
                        }
                        Disposition::FinishRefused { .. } => {}
                    }
                }
            }
            // Packet CTX-1b: the report's commit is the memory's answer, in
            // chain order with the calls' (a reset comes before its turn's
            // calls). The report itself is rebuilt by the machine from the
            // chain and compared below.
            EntryKind::Reset(b) => match b.memory {
                ResetMemory::None => {}
                ResetMemory::Committed { memory, answer } => {
                    memory_identity.get_or_insert(memory);
                    let bytes = load(store, &answer, "reset memory answer", (entry_index, b.turn))?;
                    memory_answers.push_back(Ok(MemoryAnswer::decode(&bytes)?));
                }
                ResetMemory::Failed { memory } => {
                    memory_identity.get_or_insert(memory);
                    memory_answers.push_back(Err(()));
                }
            },
            // Packet HAR-TURN: a turn the source gave. Turn 1 (the task)
            // and listed turns come from the plan and ask no source.
            EntryKind::UserTurn(u) => {
                if let TurnFrom::Port(id) = u.from {
                    turn_identity.get_or_insert(id);
                    let text = load(store, &u.text, "user turn", (entry_index, u.after_turn))?;
                    turn_answers.push_back(Ok(TurnAnswer::Turn {
                        index: u.index,
                        text,
                    }));
                }
            }
            // Packet HAR-YIELD: a text yield is asked of the source like a
            // yield call; a delivered turn is answered from the `UserTurn`
            // entry that follows it, the end and the failure here.
            EntryKind::TextYield(y) => match y.next {
                YieldNext::Delivered => {}
                YieldNext::Ended => turn_answers.push_back(Ok(TurnAnswer::End)),
                YieldNext::SourceFailed => turn_answers.push_back(Err(())),
            },
            EntryKind::Open { .. }
            | EntryKind::Intent { .. }
            | EntryKind::Archive { .. }
            | EntryKind::Attempt(_)
            | EntryKind::Close { .. }
            | EntryKind::Handed(_)
            | EntryKind::Redesign { .. }
            | EntryKind::Outbox { .. }
            | EntryKind::Inbox { .. } => {}
        }
    }

    let model = RecordedModel {
        identity: model,
        window,
        answers,
        served,
        current: None,
        sealed,
        current_at: None,
        spent: false,
        fault: None,
    };
    let control = RecordedControl {
        readings,
        fault: None,
    };
    let tools = RecordedTools { steps, fault: None };
    let verifier = RecordedVerifier {
        answers: verify_answers,
        fault: None,
    };
    // A run that never reached its memory names no identity in its
    // receipts; any non-zero one replays it, since none is recorded.
    let memory = RecordedMemory {
        identity: memory_identity
            .unwrap_or_else(|| sha256(b"om-loop replay: the memory was never asked")),
        answers: memory_answers,
        fault: None,
    };
    let workspace = RecordedWorkspace {
        answers: workspace_answers,
        fault: None,
    };
    // A run whose source gave no turn names no identity in its receipts;
    // any non-zero one replays it, since none is recorded.
    let turns = RecordedTurns {
        identity: turn_identity
            .unwrap_or_else(|| sha256(b"om-loop replay: the turn source never gave a turn")),
        answers: turn_answers,
        fault: None,
    };
    let code = plan.parts().policy.code.as_ref().map(|c| RecordedCode {
        graph: c.graph,
        c_family: c.c_family,
        answers: RefCell::new(code_answers),
        fault: RefCell::new(None),
    });
    let library = plan
        .parts()
        .policy
        .library
        .as_ref()
        .map(|l| RecordedLibrary {
            identity: l.library,
            answers: library_answers,
            fault: None,
        });
    let bus = RecordedBus {
        batches: bus_batches,
        fault: None,
    };
    let regulator = RecordedRegulator {
        verdicts: governed,
        fault: None,
    };
    Ok(Recorded {
        model,
        control,
        tools,
        verifier,
        memory,
        workspace,
        turns,
        code,
        library,
        bus,
        regulator,
    })
}

/// Replays a finished loop log against its plan and its store. Returns the
/// run the machine reproduces (whose log equals `log`), or refuses, naming
/// the first difference.
///
/// The store is read and never written: bytes the machine rebuilds are
/// compared with the ones the run stored under their digest. A run whose
/// store lacks some is refused, naming the digest and the entry the machine
/// was rebuilding, so a replay cannot repair the evidence it checks.
///
/// What it shows is that the loop made this record from what the record says
/// it was given. Clock readings, the server's request ids, the replies and
/// every answer of a port are taken as recorded. So a finish recorded as
/// passed shows that the loop recorded a verifier's pass, not that the
/// verifier gave it: replay asks no verifier.
pub fn replay_loop<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
) -> Result<LoopRun, OmError> {
    let entries = log.entries();
    if !entries.is_empty() && log.closed().is_none() {
        return Err(refuse_replay(
            "the log has no Close entry: the run was cut off and replay cannot end it",
            format!("entries={}", entries.len()),
        ));
    }
    let mut was = recorded(plan, entries, store)?;
    let policy = &plan.parts().policy;
    let from_port = matches!(
        policy.turns.as_ref().map(|t| &t.source),
        Some(TurnSource::Port { .. })
    );
    let ports = LoopPorts {
        bus: policy
            .coord
            .is_some()
            .then_some(&mut was.bus as &mut dyn BusPort),
        library: was.library.as_mut().map(|l| l as &mut dyn LibraryPort),
        code: was.code.as_ref().map(|c| c as &dyn CodePort),
        verifier: plan
            .parts()
            .verifier
            .is_some()
            .then_some(&mut was.verifier as &mut dyn VerifierPort),
        memory: policy
            .memory
            .is_some()
            .then_some(&mut was.memory as &mut dyn MemoryPort),
        workspace: policy
            .workspace
            .is_some()
            .then_some(&mut was.workspace as &mut dyn WorkspacePort),
        turns: from_port.then_some(&mut was.turns as &mut dyn TurnPort),
        regulator: policy
            .governed
            .then_some(&mut was.regulator as &mut dyn RegulatorPort),
        // Replay writes nothing: it re-derives a chain already on disk.
        journal: None,
    };
    let mut held = ReplayStore::for_loop(store);
    let ran = run_loop_ports(
        plan,
        &mut was.model,
        &mut was.tools,
        &mut was.control,
        &mut held,
        ports,
    );
    let missing = held.missing();
    let ran = match ran {
        Err(abort) if missing.is_none() => return Err(abort.error),
        ran => ran,
    };
    if let Some(fault) = was.fault() {
        return Err(refuse_replay(&fault, "the machine left the log"));
    }

    if let Some((digest, len)) = missing {
        // Another record rebuilds other bytes, which no store of the run
        // holds: the first entry that differs says more than they do.
        let rebuilt = match &ran {
            Ok(run) => run.log.entries(),
            Err(abort) => abort.log.entries(),
        };
        same_entries(entries, rebuilt)?;
        return Err(refuse_replay(
            "the store does not hold bytes the machine rebuilt: the run's store lacks them, or this entry is not what the run recorded",
            format!("entry={}, digest={digest}, len={len}", rebuilt.len()),
        ));
    }
    let run = ran.map_err(|abort| abort.error)?;
    let replayed = run.log.entries();
    same_entries(entries, replayed)?;
    if entries.len() != replayed.len() {
        return Err(refuse_replay(
            "the replayed log has another length",
            format!("recorded={}, replayed={}", entries.len(), replayed.len()),
        ));
    }
    Ok(run)
}

/// Compares the entries both lists hold, in order, and refuses the first
/// that differs. The caller compares the lengths.
fn same_entries(entries: &[LoopReceipt], replayed: &[LoopReceipt]) -> Result<(), OmError> {
    for (index, (recorded, again)) in entries.iter().zip(replayed).enumerate() {
        if let (EntryKind::Reset(was), EntryKind::Reset(is)) =
            (&recorded.body().kind, &again.body().kind)
        {
            if was != is {
                return Err(refuse_replay(
                    "a reset's report rebuilt from the record is not the one recorded",
                    format!(
                        "entry={index}, reset={}, recorded_facts={}, rebuilt_facts={}, recorded_text={}, rebuilt_text={}",
                        was.number, was.facts, is.facts, was.text, is.text
                    ),
                ));
            }
        }
        if let (EntryKind::Handed(was), EntryKind::Handed(is)) =
            (&recorded.body().kind, &again.body().kind)
        {
            if was != is {
                return Err(refuse_replay(
                    "a reset's handing rebuilt from the record is not the one recorded",
                    format!(
                        "entry={index}, reset={}, recorded_neighbourhood={}, rebuilt_neighbourhood={}, recorded_handed={}, rebuilt_handed={}",
                        was.reset,
                        was.neighbourhood,
                        is.neighbourhood,
                        was.handed.len(),
                        is.handed.len()
                    ),
                ));
            }
        }
        if recorded.digest() != again.digest() {
            return Err(refuse_replay(
                "an entry differs",
                format!(
                    "entry={index}, recorded={}, replayed={}",
                    recorded.digest(),
                    again.digest()
                ),
            ));
        }
    }
    Ok(())
}
