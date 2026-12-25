//! The engine: the executors a program attached, behind the loop's tool port.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! An [`Engine`] runs nothing by itself. [`crate::agent::EnginePort`] asks it
//! which executor a grant names and which one runs process commands; the
//! agent loop ([`crate::agent::run_loop`]) decides whether a call is made and
//! writes the receipt. An engine without an executor resolves nothing, so the
//! loop refuses every call at its gate ([`crate::agent`], gate G-HAR-1).
//!
//! What the engine cannot know: whether the executor it was given runs the
//! command honestly. [`Executor`] is sealed so that the executors are the ones
//! in this crate, and each receipt records the executor's identity digest.
//!
//! Until 2026-12-25 this module also ran a second kind of plan, a list of
//! packets with judges, with its own receipts, replay and resume. No shipped
//! program reached it (crate audit HAR-6,
//! `evidence/crate-audit/om-harness/har6-tests.txt`).

use crate::executor::{Executor, ExecutorKind};
use crate::ir::harness::Digest32;
use om_ir::OmError;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.engine: {what} ({detail})"))
}

/// Holds the attached executors, or none.
pub struct Engine {
    executors: Vec<Box<dyn Executor>>,
}

impl Engine {
    /// An engine with no executor: the loop refuses every call at the gate
    /// and makes none (gate G-HAR-1).
    pub fn without_executor() -> Engine {
        Engine {
            executors: Vec::new(),
        }
    }

    /// An engine with this one executor. It cannot hold a zero identity,
    /// which would mean no executor and which [`Engine::attach`] refuses:
    /// [`Executor`] is sealed, and both executors of this crate have a
    /// SHA-256 over a scheme text as their identity.
    pub fn with_executor<E: Executor + 'static>(executor: E) -> Engine {
        Engine {
            executors: vec![Box::new(executor)],
        }
    }

    /// Adds an executor. Refuses one whose identity an attached executor
    /// already has, and a second executor of process commands (a tool is
    /// resolved by the identity a grant names; processes have no grant, so
    /// there is exactly one place they can run).
    pub fn attach<E: Executor + 'static>(mut self, executor: E) -> Result<Engine, OmError> {
        let identity = executor.identity();
        if identity == Digest32::ZERO {
            return Err(refuse(
                "an executor's identity is zero, which means no executor",
                "identity=0000000000000000",
            ));
        }
        if self.executors.iter().any(|e| e.identity() == identity) {
            return Err(refuse(
                "an executor with this identity is already attached",
                format!("identity={identity}"),
            ));
        }
        if executor.kind() == ExecutorKind::Process
            && self
                .executors
                .iter()
                .any(|e| e.kind() == ExecutorKind::Process)
        {
            return Err(refuse(
                "a process executor is already attached",
                format!("identity={identity}"),
            ));
        }
        self.executors.push(Box::new(executor));
        Ok(self)
    }

    /// Whether an executor of process commands is attached (packet
    /// HAR-SUITE-TOOLS: a command that declares no process tool reports
    /// this from the engine it built, not from its own arguments).
    pub fn has_process_executor(&self) -> bool {
        self.process_executor().is_some()
    }

    pub(crate) fn process_executor(&self) -> Option<&dyn Executor> {
        self.executors
            .iter()
            .find(|e| e.kind() == ExecutorKind::Process)
            .map(|e| e.as_ref())
    }

    pub(crate) fn tool_executor(&self, identity: Digest32) -> Option<&dyn Executor> {
        self.executors
            .iter()
            .find(|e| e.kind() == ExecutorKind::Tools && e.identity() == identity)
            .map(|e| e.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::Execution;
    use crate::ir::harness::{Budget, Command};

    /// An executor whose identity says there is none.
    struct Nobody;

    impl crate::sealed::Sealed for Nobody {}

    impl Executor for Nobody {
        fn identity(&self) -> Digest32 {
            Digest32::ZERO
        }

        fn kind(&self) -> ExecutorKind {
            ExecutorKind::Process
        }

        fn execute(&self, _: &Command, _: &Budget) -> Result<Execution, OmError> {
            unreachable!("it is never attached")
        }
    }

    #[test]
    fn an_executor_with_a_zero_identity_is_not_attached() {
        let Err(refused) = Engine::without_executor().attach(Nobody) else {
            panic!("a zero identity was attached");
        };
        assert_eq!(
            refused.to_string(),
            refuse(
                "an executor's identity is zero, which means no executor",
                "identity=0000000000000000"
            )
            .to_string()
        );
    }
}
