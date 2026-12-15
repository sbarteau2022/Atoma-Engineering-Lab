//! What the loop is handed: a model, tools and a run control. The loop owns no
//! I/O and reads no clock; everything it learns from outside comes through
//! these three traits.
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! - [`ModelPort`]: typed request in, typed reply out. The one real
//!   implementation is the HTTP edge crate `om-harness-model`.
//! - [`ToolPort`]: dispatches the calls the loop has already validated and
//!   gated. [`EnginePort`] sends them to the executors of an [`Engine`] (the
//!   process executor, and tool executors such as the MCP stdio one); replay
//!   serves the recorded answers.
//! - [`RunControl`]: the clock and the cancel flag as inputs. Every reading
//!   the loop acts on is recorded in the chain.

use crate::engine::Engine;
use crate::executor::{CallLimits, Execution};
use om_ir::harness::{Budget, Capability, Command, Digest32, RefusalKind, ToolCall};
use om_ir::harness_loop::{ModelFailureKind, ModelReply, ModelRequest};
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
