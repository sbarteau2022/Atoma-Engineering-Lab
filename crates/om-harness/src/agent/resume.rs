//! A new run from the start of a turn of a finished one.
//!
//! Provenance: written in this repository (packet STEP, 2026-12-25,
//! ONE_MIND.md §8.4.66).
//!
//! [`run_loop_from`] replays the finished run, which must hold, and then runs
//! its plan with ports that answer from the record up to the start of the
//! turn asked for and are the live ones from there on. The new run mints its
//! own chain, whose entries before that turn are the finished run's, digest
//! for digest; that is checked again when the new run closes. Nothing before
//! the turn is asked or done a second time.
//!
//! What a port holds outside the chain (files, for one) is for the caller to
//! put back first. A plan that names a memory, a turn port or a regulator is
//! refused: what those held at the turn is not in the record. The bus of a
//! coordinated plan is live from the turn on, so its coordinator must stand
//! where it stood then (packet TEAM-STEP, ONE_MIND.md §8.4.66.1).

use super::code::{CodePort, CodeRefusal, CodeSeam, FileFact, SymbolFact};
use super::log::{LoopLog, LoopReceipt};
use super::ports::{
    BusPort, Dispatched, JournalPort, LibraryError, LibraryPort, LoopPorts, ModelError, ModelPort,
    Reading, RunControl, ToolPort, VerifierPort, VerifyAnswer,
};
use super::replay::{
    recorded, refuse_replay, replay_loop, RecordedBus, RecordedCode, RecordedControl,
    RecordedLibrary, RecordedModel, RecordedTools, RecordedVerifier, RecordedWorkspace,
};
use super::run::{run_loop_ports, LoopAbort, LoopRun};
use super::workspace::{Listing, WorkspaceFault, WorkspacePort};
use crate::digest::sha256;
use crate::executor::CallLimits;
use crate::ir::harness::{Budget, Capability, Command, Digest32, RefusalKind, ToolCall};
use crate::ir::harness_loop::{
    EntryKind, Exclusion, InputPoint, LibraryAnswer, LoopPlan, ModelReply, ModelRequest, TurnSource,
};
use crate::store::DeliverableStore;
use om_ir::OmError;
use std::collections::VecDeque;
use std::path::Path;

/// Where a turn begins in a run's chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnStart {
    /// The entry that is the turn's first (0-based): the reading at its start.
    pub entry: usize,
    /// The digest of the entry before it: what the two runs share.
    pub shared: Digest32,
    /// Model calls made before the turn.
    pub calls: u32,
    /// The last reading of the run's clock before the turn, in milliseconds.
    pub elapsed: u64,
}

/// Where `turn` begins, if it does, and the last turn with a receipt.
fn turn_start(log: &LoopLog, turn: u32) -> (Option<TurnStart>, u32) {
    let (mut calls, mut elapsed, mut turns, mut found) = (0, 0, 0, None);
    for (entry, receipt) in log.entries().iter().enumerate() {
        match &receipt.body().kind {
            EntryKind::Input {
                turn: t,
                point: InputPoint::TurnStart,
                ..
            } if *t == turn && entry > 0 && found.is_none() => {
                found = Some(TurnStart {
                    entry,
                    shared: log.entries()[entry - 1].digest(),
                    calls,
                    elapsed,
                });
            }
            EntryKind::Input { elapsed_millis, .. } => elapsed = elapsed.max(*elapsed_millis),
            EntryKind::Turn(t) => {
                turns = turns.max(t.turn);
                calls += t.failures.len() as u32 + u32::from(t.reply.is_some());
            }
            _ => {}
        }
    }
    (found, turns)
}

/// Finds where `turn` begins. It must be a turn of the run: one the model was
/// asked in.
pub fn start_of_turn(log: &LoopLog, turn: u32) -> Result<TurnStart, OmError> {
    let (found, turns) = turn_start(log, turn);
    found.filter(|_| turn <= turns).ok_or_else(|| {
        refuse_replay(
            "the run has no such turn",
            format!("asked={turn}, turns={turns}"),
        )
    })
}

/// The name of the file a run started from a turn of another has beside its
/// chain ([`Origin`]).
pub const FILE_FROM: &str = "from.txt";
const FROM_SCHEME: &str = "om-loop from v1";

/// The lines of a run's `run.txt` before the model's own text, which is its
/// `summary` and stands last. Empty when the folder has no such file.
pub fn run_facts(dir: &Path) -> Result<Vec<String>, OmError> {
    let path = dir.join("run.txt");
    match std::fs::read(&path) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes)
            .lines()
            .take_while(|l| !l.starts_with("summary ("))
            .map(str::to_string)
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(refuse_replay(
            "the run's facts cannot be read",
            format!("path={}, {e}", path.display()),
        )),
    }
}

/// Which run a run was started from, and at which turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin {
    /// The head of that run's chain.
    pub run: Digest32,
    /// The turn of that run the new one started at, from 1.
    pub turn: u32,
    /// Where that turn begins in that run's chain, and so in the new one.
    pub start: TurnStart,
}

impl Origin {
    /// The file's text: one `name: value` on a line.
    pub fn text(&self) -> String {
        let s = &self.start;
        format!(
            "{FROM_SCHEME}\nrun: {}\nturn: {}\nentry: {}\nshared: {}\ncalls: {}\nelapsed: {}\n",
            self.run, self.turn, s.entry, s.shared, s.calls, s.elapsed
        )
    }

    /// Reads the file of the run in `dir`, whose chain is `log`: the turn must
    /// begin in `log` where the file says, after the entry it names. `None`
    /// when the run was not started from another.
    pub fn read(dir: &Path, log: &LoopLog) -> Result<Option<Origin>, OmError> {
        let path = dir.join(FILE_FROM);
        let bad = |what: &str, why: &dyn std::fmt::Display| {
            refuse_replay(what, format!("path={}, {why}", path.display()))
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(bad("the file cannot be read", &e)),
        };
        let value = |name: &str| {
            let of = |l: &'_ str| l.strip_prefix(name)?.strip_prefix(": ").map(str::to_string);
            text.lines().find_map(of).unwrap_or_default()
        };
        let digest = |name| om_ir::digest::unhex(&value(name)).map(Digest32);
        let said = || {
            let turn = value("turn").parse().ok()?;
            Some(Origin {
                run: digest("run")?,
                turn,
                start: TurnStart {
                    entry: value("entry").parse().ok()?,
                    shared: digest("shared")?,
                    calls: value("calls").parse().ok()?,
                    elapsed: value("elapsed").parse().ok()?,
                },
            })
        };
        let origin = said()
            .filter(|o| o.text() == text)
            .ok_or_else(|| bad("not the record of where a run started", &"scheme=v1"))?;
        // The turn may have no receipt: a run can end in an error in it.
        let found = turn_start(log, origin.turn).0;
        if found != Some(origin.start) {
            return Err(bad(
                "the run's chain does not begin as this file says",
                &format!("said={:?}, found={found:?}", origin.start),
            ));
        }
        Ok(Some(origin))
    }
}

/// A port that answers from the record while it has an answer, and is the
/// live one after that.
struct Then<'a, R, L: ?Sized> {
    was: R,
    now: &'a mut L,
}

impl ModelPort for Then<'_, RecordedModel, dyn ModelPort + '_> {
    fn identity(&self) -> Digest32 {
        self.now.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.now.context_window()
    }

    fn complete(&mut self, request: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        if self.was.answers.is_empty() {
            self.was.spent = true;
            return self.now.complete(request, wall);
        }
        self.was.complete(request, wall)
    }

    fn served_id(&self) -> Option<u64> {
        match self.was.spent {
            true => self.now.served_id(),
            false => self.was.served_id(),
        }
    }

    fn served_at(&self) -> Option<(Digest32, u64)> {
        match self.was.spent {
            true => self.now.served_at(),
            false => self.was.served_at(),
        }
    }
}

/// The live clock goes on from the last recorded reading: its first reading
/// is that one.
struct ThenClock<'a> {
    was: RecordedControl,
    now: &'a mut dyn RunControl,
    from: u64,
    first: Option<u64>,
}

impl RunControl for ThenClock<'_> {
    fn read(&mut self) -> Reading {
        if !self.was.readings.is_empty() {
            return self.was.read();
        }
        let now = self.now.read();
        let first = *self.first.get_or_insert(now.elapsed_millis);
        Reading {
            elapsed_millis: self
                .from
                .saturating_add(now.elapsed_millis.saturating_sub(first)),
            ..now
        }
    }

    fn pause(&mut self, millis: u64) {
        if self.was.readings.is_empty() {
            self.now.pause(millis);
        }
    }
}

impl ToolPort for Then<'_, RecordedTools, dyn ToolPort + '_> {
    fn resolve_tool(&mut self, grant: &Capability) -> Result<Digest32, RefusalKind> {
        match self.was.steps.is_empty() {
            true => self.now.resolve_tool(grant),
            false => self.was.resolve_tool(grant),
        }
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        match self.was.steps.is_empty() {
            true => self.now.resolve_process(),
            false => self.was.resolve_process(),
        }
    }

    fn call_tool(
        &mut self,
        executor: Digest32,
        call: &ToolCall,
        limits: &CallLimits,
    ) -> Dispatched {
        match self.was.steps.is_empty() {
            true => self.now.call_tool(executor, call, limits),
            false => self.was.call_tool(executor, call, limits),
        }
    }

    fn call_process(&mut self, command: &Command, budget: &Budget) -> Dispatched {
        match self.was.steps.is_empty() {
            true => self.now.call_process(command, budget),
            false => self.was.call_process(command, budget),
        }
    }
}

impl VerifierPort for Then<'_, RecordedVerifier, dyn VerifierPort + '_> {
    fn verify(&mut self, name: &[u8], summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        match self.was.answers.is_empty() {
            true => self.now.verify(name, summary),
            false => self.was.verify(name, summary),
        }
    }
}

impl WorkspacePort for Then<'_, RecordedWorkspace, dyn WorkspacePort + '_> {
    fn read(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>, WorkspaceFault> {
        match self.was.answers.is_empty() {
            true => self.now.read(path, limit),
            false => self.was.read(path, limit),
        }
    }

    fn list(&mut self, exclusions: &[Exclusion]) -> Listing {
        self.now.list(exclusions)
    }
}

impl LibraryPort for Then<'_, RecordedLibrary, dyn LibraryPort + '_> {
    fn identity(&self) -> Digest32 {
        self.now.identity()
    }

    fn query(&mut self, query: &[u8], k: u32) -> Result<LibraryAnswer, LibraryError> {
        match self.was.answers.is_empty() {
            true => self.now.query(query, k),
            false => self.was.query(query, k),
        }
    }
}

struct ThenCode<'a> {
    was: RecordedCode,
    now: &'a dyn CodePort,
}

impl ThenCode<'_> {
    fn port(&self) -> &dyn CodePort {
        match self.was.answers.borrow().is_empty() {
            true => self.now,
            false => &self.was,
        }
    }
}

impl CodePort for ThenCode<'_> {
    fn graph_digest(&self) -> Digest32 {
        self.now.graph_digest()
    }

    fn c_family(&self) -> bool {
        self.now.c_family()
    }

    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal> {
        self.port().file(path)
    }

    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        self.port().symbols_of(path)
    }

    fn symbol(&self, path: &[u8], name: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        self.port().symbol(path, name)
    }

    fn first_symbol(
        &self,
        path: &[u8],
        name: &[u8],
    ) -> Result<(Option<SymbolFact>, u32), CodeRefusal> {
        self.port().first_symbol(path, name)
    }

    fn seams(&self, targets: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        self.port().seams(targets)
    }

    fn seam_page(
        &self,
        targets: &[(Vec<u8>, Vec<u8>)],
        max: u32,
    ) -> Result<(Vec<CodeSeam>, u32), CodeRefusal> {
        self.port().seam_page(targets, max)
    }

    fn outside_digest(&self, path: &[u8], spans: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        self.port().outside_digest(path, spans)
    }

    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        self.port().bytes(path)
    }
}

/// The bus gives back what was taken in before the turn. What the run sent
/// and tapped then is on the live one already, so it is held to the record
/// and not handed over again.
struct ThenBus<'a> {
    was: RecordedBus,
    now: &'a mut dyn BusPort,
    shared: &'a [LoopReceipt],
    sent: VecDeque<Digest32>,
}

impl BusPort for ThenBus<'_> {
    fn identity(&self) -> Digest32 {
        self.now.identity()
    }

    fn send(&mut self, message: &[u8]) -> Result<(), OmError> {
        match self.sent.pop_front() {
            None => self.now.send(message),
            Some(was) if was == sha256(message) => Ok(()),
            Some(was) => Err(refuse_replay(
                "a message is not the one the run sent there",
                format!("recorded={was}, made={}", sha256(message)),
            )),
        }
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        match self.was.batches.is_empty() {
            true => self.now.poll(),
            false => self.was.poll(),
        }
    }

    fn wait(&mut self, millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        match self.was.batches.is_empty() {
            true => self.now.wait(millis),
            false => self.was.wait(millis),
        }
    }

    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError> {
        match self.shared.get(entry.body().seq as usize) {
            None => self.now.sealed(entry),
            Some(was) if was.digest() == entry.digest() => Ok(()),
            Some(was) => Err(refuse_replay(
                "an entry is not the one the run had there",
                format!("recorded={}, made={}", was.digest(), entry.digest()),
            )),
        }
    }
}

/// The parts of a plan whose state at a turn no record holds.
fn unkept(plan: &LoopPlan) -> Option<&'static str> {
    let policy = &plan.parts().policy;
    let from_port = matches!(
        policy.turns.as_ref().map(|t| &t.source),
        Some(TurnSource::Port { .. })
    );
    [
        (policy.memory.is_some(), "a memory"),
        (from_port, "a turn port"),
        (policy.governed, "a regulator"),
    ]
    .into_iter()
    .find_map(|(named, what)| named.then_some(what))
}

/// Refuses a plan no run can be started from a turn of, naming why.
pub fn may_start_from(plan: &LoopPlan) -> Result<(), OmError> {
    match unkept(plan) {
        None => Ok(()),
        Some(what) => Err(refuse_replay(
            "a run cannot start from a turn of this one: its plan names a port whose state is not in the record",
            format!("port={what}"),
        )),
    }
}

/// The caller's journal, held for the shorter borrow of the ports below.
struct Forward<'j>(&'j mut dyn JournalPort);

impl JournalPort for Forward<'_> {
    fn append(&mut self, receipt: &super::log::LoopReceipt) -> Result<(), OmError> {
        self.0.append(receipt)
    }
}

/// Runs `plan` from the start of `turn` of the finished run `log`, whose
/// bytes are in `kept`; nothing is written there. The ports are as for
/// [`run_loop_ports`], except that only the verifier, the workspace, the
/// library and the code graph are taken from `ports`: a plan that names
/// another of them is refused. `control`'s time goes on from the last reading
/// before the turn. The model must be the one the run asked.
#[allow(clippy::too_many_arguments)] // Those of a run, and the run it is from.
pub fn run_loop_from<K, S>(
    log: &LoopLog,
    kept: &K,
    turn: u32,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    tools: &mut dyn ToolPort,
    control: &mut dyn RunControl,
    store: &mut S,
    ports: LoopPorts<'_>,
) -> Result<LoopRun, Box<LoopAbort>>
where
    K: DeliverableStore + ?Sized,
    S: DeliverableStore + ?Sized,
{
    let unopened = |error| LoopAbort::unopened(error);
    may_start_from(plan).map_err(unopened)?;
    let start = start_of_turn(log, turn).map_err(unopened)?;
    // The whole of it holds, so what is given back below is what happened.
    replay_loop(plan, log, kept).map_err(unopened)?;
    let shared = &log.entries()[..start.entry];
    let was = recorded(plan, shared, kept).map_err(unopened)?;
    let (asked, live) = (
        (was.model.identity, Some(was.model.window)),
        (model.identity(), model.context_window()),
    );
    if asked != live {
        return Err(unopened(refuse_replay(
            "the model is not the one the run asked (its name, its address and its window are what a run binds)",
            format!("recorded={asked:?}, given={live:?}"),
        )));
    }
    let lacks = |what: &str| {
        unopened(refuse_replay(
            "a port of the plan was not given",
            format!("port={what}"),
        ))
    };
    let mut model = Then {
        was: was.model,
        now: model,
    };
    let mut tools = Then {
        was: was.tools,
        now: tools,
    };
    let mut control = ThenClock {
        was: was.control,
        now: control,
        from: start.elapsed,
        first: None,
    };
    let mut verifier = ports.verifier.map(|now| Then {
        was: was.verifier,
        now,
    });
    let mut workspace = ports.workspace.map(|now| Then {
        was: was.workspace,
        now,
    });
    let mut library = match (was.library, ports.library) {
        (Some(was), Some(now)) => Some(Then { was, now }),
        (None, None) => None,
        _ => return Err(lacks("library")),
    };
    let code = match (was.code, ports.code) {
        (Some(was), Some(now)) => Some(ThenCode { was, now }),
        (None, None) => None,
        _ => return Err(lacks("code")),
    };
    let mut journal = ports.journal.map(Forward);
    let sent = |e: &LoopReceipt| match &e.body().kind {
        EntryKind::Outbox { message, .. } => Some(*message),
        _ => None,
    };
    let mut bus = match (plan.parts().policy.coord.is_some(), ports.bus) {
        (true, Some(now)) => Some(ThenBus {
            was: was.bus,
            now,
            shared,
            sent: shared.iter().filter_map(sent).collect(),
        }),
        (false, None) => None,
        _ => return Err(lacks("bus")),
    };
    let ports = LoopPorts {
        verifier: verifier.as_mut().map(|v| v as &mut dyn VerifierPort),
        workspace: workspace.as_mut().map(|w| w as &mut dyn WorkspacePort),
        library: library.as_mut().map(|l| l as &mut dyn LibraryPort),
        code: code.as_ref().map(|c| c as &dyn CodePort),
        // Packet LOOP-WAL: the entries made again from the old run go to
        // the journal too, so it starts at entry 0 like any run's.
        journal: journal.as_mut().map(|j| j as &mut dyn JournalPort),
        bus: bus.as_mut().map(|b| b as &mut dyn BusPort),
        ..LoopPorts::default()
    };
    let run = run_loop_ports(plan, &mut model, &mut tools, &mut control, store, ports)?;
    let same = run.log.entries().get(..start.entry);
    let same = same.is_some_and(|new| {
        let pairs = new.iter().zip(shared);
        pairs.into_iter().all(|(a, b)| a.digest() == b.digest())
    });
    if !same {
        return Err(Box::new(LoopAbort {
            error: refuse_replay(
                "the new run's chain does not begin as the run it is from",
                format!("turn={turn}, entries={}", start.entry),
            ),
            turns: run.turns,
            faults: run.faults,
            log: run.log,
        }));
    }
    Ok(run)
}
