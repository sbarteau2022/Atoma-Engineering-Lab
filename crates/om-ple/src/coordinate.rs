//! The coordinator beside a group of subagents: om-coord's, on its spool.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried. The coordinator, its rules, its chain and its
//! bus are `om-coord`'s, unchanged; `om_harness_model::dispatch` runs them
//! the same way between processes, and here the agents are threads.
//!
//! The coordinator does not act at every step. It reads each agent's chain;
//! a repeated call or a row of failing calls brings a nudge, and a nudge not
//! heeded an order to stop. The agent must then propose another approach
//! before it may go on, and the coordinator answers the proposal through the
//! task's own model. A subagent is told nothing of cost: what the
//! coordinator says rests on what the agent can see itself.
//!
//! `coord-N` of the task's record holds the chain (`coord.log`), its head,
//! the policy, the store and the spool with each agent's own chain, so the
//! coordinator's decisions replay ([`om_coord::replay_coordinator`]).

use crate::model::StreamPort;
use crate::plan::Desk;
use crate::tools::ImageShelf;
use om_coord::{Coordinator, ModelAnswerer, SpoolCoordinator, SpoolEndpoint};
use om_harness::ir::harness_loop::bus::{AnswererPolicy, CoordinatorPolicy};
use om_harness::ir::harness_loop::Sampling;
use om_harness::{DirStore, ModelPort};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

/// How long an agent waits for the answer to its proposal, and the
/// coordinator for its model.
pub const ANSWER_MILLIS: u64 = 120_000;
/// The most redesigns of one agent.
pub const MAX_REDESIGNS: u32 = 3;
const LOOK_EVERY: Duration = Duration::from_millis(50);

/// Says the agents are done, also when one of them panicked.
struct Done<'a>(&'a AtomicBool);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Runs `work` with a coordinator beside it that watches `agents`. `work` is
/// handed each agent's end of the bus, in order. `Err` is a coordinator that
/// did not open: then no agent was started.
pub fn watched<T>(
    desk: &Desk,
    agents: &[String],
    work: impl FnOnce(Vec<SpoolEndpoint>) -> T,
) -> Result<T, String> {
    let number = desk.groups.fetch_add(1, Ordering::Relaxed);
    let dir = desk.records.join(format!("coord-{number}"));
    om_private::keep(&dir)?;
    let names: Vec<Vec<u8>> = agents.iter().map(|a| a.as_bytes().to_vec()).collect();
    let done = AtomicBool::new(false);
    let (ready, opened) = mpsc::channel();
    std::thread::scope(|scope| {
        let watch = scope.spawn(|| {
            // Read only if the coordinator did not open.
            watch(desk, &dir, &names, &done, &ready).inspect_err(|e| {
                let _ = ready.send(Err(e.clone()));
            })
        });
        let done = Done(&done);
        // A closed channel is a thread that ended before it said anything.
        opened.recv().map_err(|_| "it broke off".to_string())??;
        let ends = names
            .iter()
            .map(|a| SpoolEndpoint::open(&dir.join("spool"), a).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, String>>()?;
        let worked = work(ends);
        drop(done);
        let said = match watch.join() {
            Ok(Ok(said)) => said,
            Ok(Err(e)) => format!("broke off, and the agents went on without it: {e}"),
            Err(_) => "broke off (a defect in the harness)".to_string(),
        };
        desk.session.log(&format!("om-ple: the coordinator {said}"));
        desk.board.note(
            "coordinator",
            &[
                ("record", &format!("coord-{number}")),
                ("agents", &agents.join(", ")),
                ("ended", &said),
            ],
        )?;
        Ok(worked)
    })
    .map_err(|e: String| format!("the coordinator did not open: {e}"))
}

fn watch(
    desk: &Desk,
    dir: &Path,
    agents: &[Vec<u8>],
    done: &AtomicBool,
    ready: &mpsc::Sender<Result<(), String>>,
) -> Result<String, String> {
    let said = |e: om_ir::OmError| e.to_string();
    let mut port = StreamPort::new(
        desk.settings.clone(),
        &desk.key,
        &desk.proxies,
        desk.session.for_child("coordinator"),
        ImageShelf::default(),
        None,
    )?;
    let policy = CoordinatorPolicy {
        answerer: AnswererPolicy::Model {
            identity: port.identity(),
        },
        ..CoordinatorPolicy::with_defaults(MAX_REDESIGNS * agents.len() as u32)
    };
    let sampling = Sampling {
        temperature_milli: 0,
        top_p_milli: 1000,
        max_output_tokens: desk.settings.max_output.min(8192),
        seed: None,
    };
    let policy_bytes = policy.encode().map_err(said)?;
    std::fs::write(dir.join("policy.bin"), policy_bytes).map_err(|e| e.to_string())?;
    let mut bus = SpoolCoordinator::open(&dir.join("spool"), agents).map_err(said)?;
    let store = DirStore::open(dir.join("store")).map_err(said)?;
    let answerer = ModelAnswerer::new(&mut port, sampling, ANSWER_MILLIS);
    let mut coordinator = Coordinator::open_journaled(
        policy,
        agents,
        store,
        Some(answerer),
        &dir.join("coord.log"),
    )
    .map_err(said)?;
    let _ = ready.send(Ok(()));
    while !done.load(Ordering::Acquire) {
        coordinator.pump(&mut bus).map_err(said)?;
        std::thread::sleep(LOOK_EVERY);
    }
    coordinator.pump_rest(&mut bus).map_err(said)?;
    let closed = coordinator.close().map_err(said)?;
    std::fs::write(dir.join("coord.head"), format!("{}\n", closed.log.head()))
        .map_err(|e| e.to_string())?;
    let mut words = format!(
        "closed (messages sent={}, taken={})",
        closed.sent, closed.took
    );
    for fault in &closed.faults {
        words.push_str(&format!("; its model gave no answer: {fault}"));
    }
    Ok(words)
}
