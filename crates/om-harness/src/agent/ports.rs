//! What the loop is handed: a model, tools and a run control. The loop owns no
//! I/O and reads no clock; everything it learns from outside comes through
//! these three traits, the optional ports of [`LoopPorts`] and the store it
//! is given.
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! - [`ModelPort`]: typed request in, typed reply out. The implementations
//!   that reach a model are outside this crate: `om-harness-model` (the HTTP
//!   edge) and `om-ple` (its stream port).
//! - [`ToolPort`]: dispatches the calls the loop has already validated and
//!   gated. [`EnginePort`] sends them to the executors of an [`Engine`] (the
//!   process executor, and tool executors such as the MCP stdio one); replay
//!   serves the recorded answers.
//! - [`RunControl`]: the clock and the cancel flag as inputs. Every reading
//!   the loop acts on is recorded in the chain.

use super::log::LoopReceipt;
use super::workspace::WorkspacePort;
use crate::engine::Engine;
use crate::executor::{CallLimits, Execution};
use crate::ir::harness::{Budget, Capability, Command, Digest32, RefusalKind, ToolCall};
use crate::ir::harness_loop::{
    LibraryAnswer, LibraryFault, LoopPlan, LoopPoint, MemoryAnswer, ModelFailureKind, ModelReply,
    ModelRequest,
};
use om_ir::OmError;

/// A failed model call: the closed kind the chain records, and the port's
/// words for it, which the loop keeps in `LoopRun::faults` (the text is not
/// in the chain).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelError {
    pub kind: ModelFailureKind,
    pub detail: String,
}

impl ModelError {
    pub fn new(kind: ModelFailureKind, detail: impl Into<String>) -> ModelError {
        ModelError {
            kind,
            detail: detail.into(),
        }
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model call failed ({:?}): {}", self.kind, self.detail)
    }
}

impl std::error::Error for ModelError {}

/// A model: typed request in, typed reply out.
pub trait ModelPort {
    /// A digest of everything about this model endpoint that can change a
    /// reply (what it is, which weights it names, how it is reached). Not
    /// zero.
    fn identity(&self) -> Digest32;

    /// The context window the engine reports, in tokens, or `None` if it
    /// reports none. A run does not open without one (C103 a).
    fn context_window(&self) -> Option<u32>;

    /// One call. `wall_millis` is the budget of this call: the port enforces
    /// it and answers [`ModelFailureKind::TimedOut`] when it passes. The port
    /// does not retry; the loop does, by policy.
    fn complete(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
    ) -> Result<ModelReply, ModelError>;

    /// The request id the server gave for the last [`complete`] call, when
    /// it gave one (packet LOOP-2: om-server's `x-om-request-id` header).
    /// The loop reads it only under a plan whose policy asks for hooks, and
    /// records it as an [`crate::ir::harness_loop::EntryKind::Served`] entry.
    /// A port that has none keeps this default.
    ///
    /// [`complete`]: ModelPort::complete
    fn served_id(&self) -> Option<u64> {
        None
    }

    /// The run record and driver ticket that served the last [`complete`]
    /// call, when the server named them (packet SEAL: om-server's
    /// `x-om-record` and `x-om-ticket`). Read under a sealed plan and
    /// recorded in its [`crate::ir::harness_loop::EntryKind::Sealed`] entry.
    ///
    /// [`complete`]: ModelPort::complete
    fn served_at(&self) -> Option<(Digest32, u64)> {
        None
    }
}

/// One reading of the run control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    /// Milliseconds since the run began, by whatever clock the caller keeps.
    pub elapsed_millis: u64,
    /// A cooperative cancel has been asked for (C74).
    pub cancelled: bool,
}

/// The clock and the cancel flag, as inputs.
pub trait RunControl {
    fn read(&mut self) -> Reading;

    /// Waits `millis` (the pause between two attempts of a model call). The
    /// loop never sleeps itself.
    fn pause(&mut self, millis: u64);
}

/// What a dispatch gave back.
#[derive(Debug)]
pub enum Dispatched {
    /// The executor answered. The loop checks that the way it ended fits the
    /// kind of call and that the bytes are within the bound.
    Done(Execution),
    /// The executor was asked and could not do it.
    Failed(OmError),
}

/// Where validated, gated calls go.
pub trait ToolPort {
    /// The identity of the executor that would take a call under `grant`, or
    /// the refusal (`ExecutorNotAttached`, `ToolNotOffered`) if there is none
    /// that offers the tool. The loop finds the grant and checks its
    /// `max_calls` before it asks this.
    fn resolve_tool(&mut self, grant: &Capability) -> Result<Digest32, RefusalKind>;

    /// The identity of the process executor, or `ExecutorNotAttached`.
    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind>;

    /// Makes the call through the executor `resolve_tool` named.
    fn call_tool(&mut self, executor: Digest32, call: &ToolCall, limits: &CallLimits)
        -> Dispatched;

    fn call_process(&mut self, command: &Command, budget: &Budget) -> Dispatched;
}

/// What the finish verifier answered (packet PH-2, ONE_MIND.md §8.4.8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyAnswer {
    /// The check passed. These bytes are the pass receipt: the loop stores
    /// them and the finish disposition names them by digest.
    Pass(Vec<u8>),
    /// The check failed. These bytes are the findings the model is shown.
    /// They must be UTF-8; the loop refuses them otherwise.
    Fail(Vec<u8>),
}

/// The port a plan's finish verifier is asked through.
///
/// The loop calls [`verify`](VerifierPort::verify) only when the plan names a
/// verifier, and only for a `finish` that has passed the schema check. A plan
/// that names none never asks, and that finish's receipt stays the bytes it
/// had before packet PH-2. `name` is the name the plan carries. `summary` is
/// the finish claim (empty when the call omitted it).
pub trait VerifierPort {
    fn verify(&mut self, name: &[u8], summary: &[u8]) -> Result<VerifyAnswer, OmError>;
}

/// The memory a plan names (packet LOOP-2, H-LIB-2): commit and recall,
/// offered to the model as typed tools.
///
/// The loop keeps every answer in the run's store by digest
/// ([`MemoryAnswer::encode`]) and the receipt names that digest, so replay
/// reads the stored answer and never needs the memory: a run's record does
/// not depend on the memory surviving. A failure is the port's `Err`; the
/// loop receipts it as `MemoryFailed` and keeps the words as a fault.
pub trait MemoryPort {
    /// A digest of what this memory is (its schema, its configuration and
    /// the name the plan gives it). Not zero. Named in every receipt of a
    /// call that reached it.
    fn identity(&self) -> Digest32;

    /// Commits `summary`. `receipt` is the head of the run's chain when the
    /// call was made (never zero), `sources` the digests of the research
    /// records the run holds, in order. Answers [`MemoryAnswer::Committed`].
    fn commit(
        &mut self,
        summary: &[u8],
        receipt: Digest32,
        sources: &[Digest32],
    ) -> Result<MemoryAnswer, OmError>;

    /// Recalls at most `k` entries for `query`, best first. Answers
    /// [`MemoryAnswer::Recalled`].
    fn recall(&mut self, query: &[u8], k: u32) -> Result<MemoryAnswer, OmError>;
}

/// One option the loop shows the regulator at a loop point (packet GOV):
/// the plan's own value (0 continue or 1 reset; a count of recalled entries
/// kept) and what it costs in tokens, from what the run measured. At a
/// [`LoopPoint::Trigger`] the value is thousandths of the window and `tokens`
/// the request size that is, not a cost: the port prices it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopOption {
    pub value: u16,
    pub tokens: u64,
}

/// The reset triggers an acting plan's governor may choose (packet GOV-ACT):
/// the plan's own first, then lower ones in up to 15 even steps down to the
/// least at which a request holds all a reset may put in it (a full report,
/// a graph policy's files) and a full reply. Never a higher one: the
/// governor can reset earlier than the plan, not later.
pub fn trigger_options(plan: &LoopPlan, window: u32) -> Vec<LoopOption> {
    let parts = plan.parts();
    let Some(reset) = &parts.policy.reset else {
        return Vec::new();
    };
    let files = parts.policy.graph.map_or(0, |g| g.file_budget_permille);
    trigger_steps(
        window,
        reset.trigger_permille,
        u32::from(reset.budget_permille) + u32::from(files),
        parts.sampling.max_output_tokens,
    )
}

/// [`trigger_options`] of a trigger and of what a reset puts in the window,
/// both in thousandths of it, and an output allowance in tokens.
pub fn trigger_steps(window: u32, trigger: u16, filled: u32, output: u32) -> Vec<LoopOption> {
    let window = u64::from(window.max(1));
    let top = u64::from(trigger);
    let least = u64::from(filled) + (u64::from(output) * 1000).div_ceil(window) + 1;
    let mut values = vec![trigger];
    let span = top.saturating_sub(least);
    for k in 1..=15 {
        let v = u16::try_from(top - span * k / 15).unwrap_or(trigger);
        if values.last() != Some(&v) {
            values.push(v);
        }
    }
    values
        .into_iter()
        .map(|value| LoopOption {
            value,
            tokens: window * u64::from(value) / 1000,
        })
        .collect()
}

/// The regulator's verdict at a loop point (packet GOV): the value it would
/// have chosen (at a [`LoopPoint::Trigger`], the one that runs), one of the options', and the digest of its Decide
/// receipt (never zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopVerdict {
    pub proposed: u16,
    pub receipt: Digest32,
}

/// The regulator a governed plan (packet GOV, plan version 22) shows its
/// loop decision points to. The plan's default always runs, but for the
/// reset trigger of an acting plan (packet GOV-ACT, version 23), where the
/// proposal does; the verdict is recorded as an `EntryKind::Governed` entry and never
/// reaches a request, a reset report or a recall. A port error ends the run
/// (fail loud): a governed run without its verdicts is not the run the plan
/// asked for.
pub trait RegulatorPort {
    fn decide(
        &mut self,
        point: LoopPoint,
        turn: u32,
        default: u16,
        options: &[LoopOption],
    ) -> Result<LoopVerdict, OmError>;
}

/// A library query that gave no usable answer (packet LIB-PORT): the closed
/// kind the chain records, and the port's words for it, which the loop
/// keeps in `LoopRun::faults` (the text is not in the chain). The words
/// must never hold a key: a port that has one scrubs it before it builds
/// this.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryError {
    pub fault: LibraryFault,
    pub detail: String,
}

impl LibraryError {
    pub fn new(fault: LibraryFault, detail: impl Into<String>) -> LibraryError {
        LibraryError {
            fault,
            detail: detail.into(),
        }
    }
}

impl std::fmt::Display for LibraryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "library query failed ({}): {}",
            self.fault.word(),
            self.detail
        )
    }
}

impl std::error::Error for LibraryError {}

/// The research library a plan names (packet LIB-PORT), offered to the
/// model as one typed tool, a query.
///
/// The trait has no method that writes: nothing in the loop can submit to a
/// library. The loop asks once for each call the model makes and never asks
/// the same call again; a failure is the port's `Err`, receipted as
/// `LibraryFailed` with its words kept as a fault, and the run goes on. The
/// loop keeps every answer in the run's store by digest
/// ([`LibraryAnswer::encode`]) and the receipt names that digest, so replay
/// reads the stored answer and never asks a library.
///
/// The client of a real library is `HostedLibrary` of `om-hosted` (Qdrant
/// REST), which `om-loop` of `om-harness-model` opens. Replay answers from
/// the record, and this crate's tests have one that holds its entries in
/// memory (`tests/suite/shelf_library.rs`).
pub trait LibraryPort {
    /// A digest of what this library is (where it is reached and what it
    /// holds entries as; never a key). Not zero. It must be the plan's
    /// [`crate::ir::harness_loop::LibraryPolicy::library`].
    fn identity(&self) -> Digest32;

    /// At most `k` hits for `query`, best first. The answer names this
    /// port's identity and a digest of the reply as the port received it.
    fn query(&mut self, query: &[u8], k: u32) -> Result<LibraryAnswer, LibraryError>;
}

/// What a turn source answers when asked for user turn `index` (packet
/// HAR-TURN).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnAnswer {
    /// The turn asked for. `index` must be the one asked: any other (a turn
    /// already given, given twice, or one ahead) is a source fault, and the
    /// run closes `turn_source_failed`.
    Turn { index: u32, text: Vec<u8> },
    /// No turn is left: the session is over.
    End,
}

/// The source of the user turns after the first, for a plan whose turn
/// policy names a port (packet HAR-TURN). It is asked for turn `n + 1` only
/// after the model yielded turn `n`, with the reply the model handed back,
/// so an adapter can compute the next turn from it. Each answer is
/// recorded (the text in the store, its digest in a `UserTurn` entry), so
/// replay answers from the record and never asks a port.
pub trait TurnPort {
    /// A stable identity, recorded in each `UserTurn` entry. Not all zero.
    fn identity(&self) -> Digest32;
    /// The next turn. `reply` is the yield's `reply` text (empty when the
    /// model gave none). An `Err` is a source that refused; its words are
    /// kept in the run's faults.
    fn next_turn(&mut self, index: u32, reply: &[u8]) -> Result<TurnAnswer, OmError>;
}

/// The subagent's end of the two-way bus between a brigade's coordinator
/// and its subagents (packet COORD-1, `evidence/review/coord-r22.txt` §3.4).
/// Messages are the canonical bytes of `crate::ir::harness_loop::bus::BusMessage`;
/// the port moves bytes and judges nothing. The loop reads it only at its
/// recorded read points, stores every message it takes in by digest and names
/// it in an `Inbox` entry, so replay feeds the same bytes from the store and
/// never asks a bus.
pub trait BusPort {
    /// A stable identity of the bus endpoint. Not all zero.
    fn identity(&self) -> Digest32;
    /// Sends one up message (a proposal, or the run's done message). An
    /// `Err` is a bus that could not take it; its words are kept in the
    /// run's faults.
    fn send(&mut self, message: &[u8]) -> Result<(), OmError>;
    /// Every down message for this run that has arrived and was not taken
    /// before, in arrival order, without waiting. Empty when none.
    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError>;
    /// Waits up to `millis` for the answer to a proposal, then answers as
    /// `poll`, with whatever else came in the meantime. Only a message that
    /// `BusMessage::ends_wait` names ends it early: ended by a nudge, it
    /// would read as a coordinator that stayed silent.
    fn wait(&mut self, millis: u64) -> Result<Vec<Vec<u8>>, OmError>;
    /// The tap (packet COORD-3, card section 3.4): one sealed entry of the
    /// run's chain, handed over as it is minted, each entry once and in
    /// chain order (the `Open` entry, and the `UserTurn` minted with it,
    /// at the first mint after the run opened). It is what the coordinator
    /// monitors. An `Err` is a tap that could not take it: the run's next
    /// read of the bus stops the run, naming it, since a coordinator that
    /// misses an entry refuses every later one.
    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError>;
}

/// The ports a run is handed beside the model, the tools and the run
/// control. Each is asked only when the plan names what it serves.
#[derive(Default)]
pub struct LoopPorts<'a> {
    /// The finish verifier, for a plan that names one.
    pub verifier: Option<&'a mut dyn VerifierPort>,
    /// The memory, for a plan whose policy names one.
    pub memory: Option<&'a mut dyn MemoryPort>,
    /// The workspace, for a plan whose policy names one (packet CTX-2).
    pub workspace: Option<&'a mut dyn WorkspacePort>,
    /// The turn source, for a plan whose turn policy names a port (packet
    /// HAR-TURN). A plan whose turns are listed never asks it.
    pub turns: Option<&'a mut dyn TurnPort>,
    /// The code graph, for a plan whose policy names one (packet CODE-4).
    /// Its digest must be the plan's.
    pub code: Option<&'a dyn super::code::CodePort>,
    /// The research library, for a plan whose policy names one (packet
    /// LIB-PORT). Its identity must be the plan's.
    pub library: Option<&'a mut dyn LibraryPort>,
    /// The coordinator's bus, for a plan with a coordination policy (packet
    /// COORD-1). Asked at the recorded read points only.
    pub bus: Option<&'a mut dyn BusPort>,
    /// The regulator, for a governed plan (packet GOV). Required by one,
    /// refused beside any other.
    pub regulator: Option<&'a mut dyn RegulatorPort>,
    /// Where each entry is made durable as it is minted (packet LOOP-WAL).
    /// Any plan may be given one; the chain is the same with or without.
    pub journal: Option<&'a mut dyn JournalPort>,
}

/// Takes each entry of the chain as the loop mints it, before the loop acts
/// on it (packet LOOP-WAL): an `Intent` is handed here before the call it
/// authorizes is made, and before a coordinator's bus is handed it. Entries
/// come in chain order, each once, the `Open` entry first.
///
/// An error stops the run there, as an error and not an outcome: the call
/// the entry would have authorized is not made. A port that answers `Ok`
/// must have the entry where a crash of this process cannot take it.
pub trait JournalPort {
    fn append(&mut self, receipt: &super::log::LoopReceipt) -> Result<(), OmError>;
}

/// The tools of an [`Engine`]: its process executor and its tool executors.
pub struct EnginePort<'e> {
    engine: &'e Engine,
}

impl<'e> EnginePort<'e> {
    pub fn new(engine: &'e Engine) -> EnginePort<'e> {
        EnginePort { engine }
    }
}

impl ToolPort for EnginePort<'_> {
    fn resolve_tool(&mut self, grant: &Capability) -> Result<Digest32, RefusalKind> {
        let Some(executor) = self.engine.tool_executor(grant.executor) else {
            return Err(RefusalKind::ExecutorNotAttached);
        };
        if !executor.offers(&grant.tool) {
            return Err(RefusalKind::ToolNotOffered);
        }
        Ok(executor.identity())
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        self.engine
            .process_executor()
            .map(|e| e.identity())
            .ok_or(RefusalKind::ExecutorNotAttached)
    }

    fn call_tool(
        &mut self,
        executor: Digest32,
        call: &ToolCall,
        limits: &CallLimits,
    ) -> Dispatched {
        // `resolve_tool` found this executor a moment ago; an engine is not
        // changed while it is borrowed.
        match self.engine.tool_executor(executor) {
            Some(executor) => match executor.call_tool(call, limits) {
                Ok(done) => Dispatched::Done(done),
                Err(e) => Dispatched::Failed(e),
            },
            None => Dispatched::Failed(OmError::Refused(format!(
                "harness.loop: the executor is not attached at dispatch (executor={executor})"
            ))),
        }
    }

    fn call_process(&mut self, command: &Command, budget: &Budget) -> Dispatched {
        match self.engine.process_executor() {
            Some(executor) => match executor.execute(command, budget) {
                Ok(done) => Dispatched::Done(done),
                Err(e) => Dispatched::Failed(e),
            },
            None => Dispatched::Failed(OmError::Refused(
                "harness.loop: no process executor is attached at dispatch (executor=none)"
                    .to_string(),
            )),
        }
    }
}
