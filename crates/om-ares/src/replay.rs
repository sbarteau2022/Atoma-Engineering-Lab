//! A closed run of the root replayed from its files (packet EDGE-5, the
//! replay route, ONE_MIND.md §3.4.2.1).
//!
//! A replay is made of legs, each with its own verdict:
//!
//! - `record`: what [`crate::root::load`] verifies before a run is shown;
//! - `loop`: an `om-loop` run's machine run again from `plan.bin` and
//!   `store/` ([`om_harness::replay_loop`]), its log entry for entry;
//! - `coord`: a coordinated run's decisions made again from its policy, its
//!   store and the taps ([`om_coord::replay_coordinator`]), and `loop:NAME`
//!   for the own run of each agent that closed;
//! - `unread:NAME`, never run: an agent's tap holds bytes the coordinator did
//!   not read, and how many;
//! - `regulator` and `seal`: there when a chain of the run shows a
//!   regulator's verdicts or sealed calls (`regulator:NAME` and `seal:NAME`
//!   for an agent's tap), and `dispatch`: there for every coordinated run.
//!   None is run here, since what checks them links the engine or runs beside
//!   it. Each says `not_run` and why.
//!
//! The run's verdict is `fail` when a leg failed, else `not_run` when one was
//! not run, else `pass`: a run is not said to have passed by what nobody
//! looked at. Nothing is written: both replays read the store, and refuse a
//! run whose store lacks bytes they rebuild. No model, tool or command runs; what they answered is read from the store.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! source file is carried.

use std::path::Path;

use om_coord::{read_recorded_tap, replay_coordinator, CoordLog, FELL_SHORT};
use om_harness::agent::LoopLog;
use om_harness::ir::harness_loop::bus::{CoordKind, CoordinatorPolicy};
use om_harness::ir::harness_loop::LoopPlan;
use om_harness::{replay_loop, DeliverableStore, DirStore};
use om_ir::digest::Digest32;

use crate::acts::{plain_folder, Added};
use crate::record::Record;
use crate::root::{folder, load};
use crate::view::{AgentStatus, Digest, EventBody, EventSource, LegVerdict, LogName, ReplayLeg};

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.replay: {what} ({detail})")
}

fn leg(name: impl Into<String>, done: Result<(), String>) -> ReplayLeg {
    ReplayLeg {
        name: name.into(),
        verdict: match &done {
            Ok(()) => LegVerdict::Pass,
            Err(why) if why.starts_with(FELL_SHORT) => LegVerdict::NotRun,
            Err(_) => LegVerdict::Fail,
        },
        first_fault: done.err(),
    }
}

fn not_run(name: impl Into<String>, why: &str) -> ReplayLeg {
    ReplayLeg {
        name: name.into(),
        verdict: LegVerdict::NotRun,
        first_fault: Some(why.into()),
    }
}

/// What the legs say together.
pub fn verdict(legs: &[ReplayLeg]) -> LegVerdict {
    let any = |v| legs.iter().any(|l| l.verdict == v);
    if any(LegVerdict::Fail) {
        LegVerdict::Fail
    } else if any(LegVerdict::NotRun) || legs.is_empty() {
        LegVerdict::NotRun
    } else {
        LegVerdict::Pass
    }
}

/// The store in `dir`, which has to be there.
fn store(dir: &Path) -> Result<DirStore, String> {
    DirStore::open_recorded(dir).map_err(|e| {
        if dir.is_dir() {
            e.to_string()
        } else {
            at("the run's store is not there", dir.display())
        }
    })
}

/// One `om-loop` run, whose log ends at `head`.
fn one_loop(run: &Path, head: Digest32) -> Result<(), String> {
    let log = LoopLog::read_verified(&run.join("loop.log"), head).map_err(|e| e.to_string())?;
    let file = run.join("plan.bin");
    let plan = std::fs::read(&file).map_err(|e| {
        at(
            "the run's plan cannot be read",
            format!("{}: {e}", file.display()),
        )
    })?;
    let plan = LoopPlan::decode(&plan).map_err(|e| e.to_string())?;
    let store = store(&run.join("store"))?;
    let again = replay_loop(&plan, &log, &store).map_err(|e| e.to_string())?;
    if again.log.head() != head {
        return Err(at(
            "the machine made another log",
            format!("recorded={head}, replayed={}", again.log.head()),
        ));
    }
    Ok(())
}

/// What the chain of `source` names that this crate cannot check, read from
/// the verified record, so it is said whether or not the chain replays.
fn beside(record: &Record, source: &EventSource, name: &str) -> Vec<ReplayLeg> {
    let has = |word: &str| {
        record.events.iter().any(|e| {
            e.source == *source
                && matches!(&e.body, EventBody::LoopEntry { entry, .. }
                    | EventBody::CoordEntry { entry } if entry == word)
        })
    };
    let mut legs = Vec::new();
    if has("governed") {
        legs.push(not_run(
            format!("regulator{name}"),
            "the regulator's verdicts are in the log, and its own log is not replayed at this edge",
        ));
    }
    if has("sealed") {
        legs.push(not_run(
            format!("seal{name}"),
            "the calls are sealed to a server's record; om-seal verify checks them",
        ));
    }
    legs
}

/// The policy the coordinator of `log` opened with, out of its store.
pub(crate) fn policy_of(
    log: &CoordLog,
    store: &dyn DeliverableStore,
) -> Result<CoordinatorPolicy, String> {
    let Some(CoordKind::Open { policy, .. }) = log.entries().first().map(|e| &e.body().kind) else {
        return Err(at(
            "the coordinator's chain does not start with its open",
            "",
        ));
    };
    let bytes = store
        .get(policy)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| at("the policy is not in the coordinator's store", policy))?;
    CoordinatorPolicy::decode(&bytes).map_err(|e| e.to_string())
}

/// Also a leg for each tap that holds more than was read of it.
fn coordinated(
    run: &Path,
    head: Digest32,
    agents: &[AgentStatus],
) -> Result<Vec<ReplayLeg>, String> {
    let dir = run.join("coord");
    let log = CoordLog::read_verified(&dir.join("coord.log"), head).map_err(|e| e.to_string())?;
    let store = store(&dir.join("store"))?;
    let policy = policy_of(&log, &store)?;
    let (mut taps, mut unread) = (Vec::new(), Vec::new());
    for agent in agents {
        let name = agent.name.as_bytes();
        let tap = read_recorded_tap(&run.join("spool"), name, &log)
            .map_err(|e| om_ir::OmError::from(e).to_string())?;
        if tap.left_over > 0 {
            unread.push(not_run(
                format!("unread:{}", agent.name),
                &format!(
                    "{} bytes of the agent's tap were never read by the coordinator",
                    tap.left_over
                ),
            ));
        }
        taps.extend(tap.chain.map(|t| (name, t)));
    }
    let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, t)| (*a, t)).collect();
    let again = replay_coordinator(&log, &policy, &store, &chains).map_err(|e| e.to_string())?;
    if !again.closed {
        return Err(at(
            "the coordinator's record stops before its close",
            format!("entries={}", again.entries),
        ));
    }
    if again.head != head {
        return Err(at(
            "the coordinator made another chain",
            format!("recorded={head}, replayed={}", again.head),
        ));
    }
    Ok(unread)
}

/// Whether the agent left a closed run of its own at `own`. The record's
/// reader held the tap against its head file, so the tap's head is the log's.
fn closed_own(agent: &AgentStatus, own: &Path) -> bool {
    plain_folder(&agent.name)
        && agent.chain_head != Digest([0; 32])
        && own.join("loop.head").is_file()
}

/// The run `act` added, replayed now: its legs, `record` first. When that one
/// fails there are no others, since nothing says what they would be of.
pub fn replay(root: &Path, act: &Added) -> Vec<ReplayLeg> {
    let loaded = load(root, act).and_then(|l| Ok((l.record, folder(root, &act.folder)?)));
    let (record, run) = match loaded {
        Ok(l) => l,
        Err(why) => return vec![leg("record", Err(why))],
    };
    let mut legs = vec![leg("record", Ok(()))];
    let head = Digest32(act.head.0);
    if record.chains[0].0 == LogName::Loop {
        legs.push(leg("loop", one_loop(&run, head)));
        legs.extend(beside(&record, &EventSource::Loop, ""));
        return legs;
    }
    let mut unread = Vec::new();
    let done = coordinated(&run, head, &record.agents).map(|legs| unread = legs);
    legs.push(leg("coord", done));
    legs.append(&mut unread);
    legs.extend(beside(&record, &EventSource::Coord, ""));
    for agent in &record.agents {
        let name = format!(":{}", agent.name);
        let own = run.join("slices").join(&agent.name).join("run");
        legs.push(if closed_own(agent, &own) {
            let head = Digest32(agent.chain_head.0);
            leg(format!("loop{name}"), one_loop(&own, head))
        } else {
            let why = "the agent left no closed run of its own";
            not_run(format!("loop{name}"), why)
        });
        let agent = agent.name.clone();
        legs.extend(beside(&record, &EventSource::Tap { agent }, &name));
    }
    legs.push(not_run(
        "dispatch",
        "the slices' trees and their merge are not made again here; om-loop dispatch verify does",
    ));
    legs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::Shown;

    /// A leg for each thing that is not checked here, of the chain asked for
    /// and no other.
    #[test]
    fn what_is_not_checked_here_is_named_by_its_chain() {
        let of = |source: EventSource, entry: &str| Shown {
            source,
            receipt: Digest([1; 32]),
            body: EventBody::LoopEntry {
                entry: entry.into(),
                prev: Digest([0; 32]),
            },
        };
        let tap = |a: &str| EventSource::Tap { agent: a.into() };
        let record = Record {
            events: vec![
                of(EventSource::Loop, "sealed"),
                of(EventSource::Loop, "turn"),
                of(tap("a"), "governed"),
                of(tap("a"), "sealed"),
                of(tap("b"), "turn"),
            ],
            plan: Digest([2; 32]),
            outcome: "finished".into(),
            agents: Vec::new(),
            chains: Vec::new(),
            head: Digest([3; 32]),
        };
        let names = |s: &EventSource, n: &str| -> Vec<String> {
            let legs = beside(&record, s, n);
            assert!(legs.iter().all(|l| l.verdict == LegVerdict::NotRun));
            legs.into_iter().map(|l| l.name).collect()
        };
        assert_eq!(names(&EventSource::Loop, ""), ["seal"]);
        // An error of this process is no word on the run.
        let own = leg("coord", Err(format!("{FELL_SHORT}x")));
        assert_eq!(own.verdict, LegVerdict::NotRun);
        assert_eq!(leg("coord", Err("x".into())).verdict, LegVerdict::Fail);
        assert_eq!(names(&tap("a"), ":a"), ["regulator:a", "seal:a"]);
        assert!(names(&tap("b"), ":b").is_empty());
        assert!(names(&EventSource::Coord, "").is_empty());
    }

    /// Reviews 1 and 2 of om-coord: a coordinator's record is replayed beside
    /// what broke behind the read part of a tap, whether or not it says it
    /// lost that agent. It is refused when the read part changed, when a lost
    /// agent's tap is no beginning of its own log, and when it was cut before
    /// its close.
    #[test]
    fn a_lost_agents_broken_tap_is_replayed_and_an_unclosed_record_is_refused() {
        use om_coord::{Coordinator, SpoolCoordinator};
        use om_harness::ir::harness_loop::{EntryKind, InputPoint, LoopEntryBody};
        let out = std::env::temp_dir().join(format!("om-ares-lost-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let names = [b"a".to_vec(), b"b".to_vec()];
        let open = |plan: u8| EntryKind::Open {
            plan: Digest32([plan; 32]),
            model: Digest32([9; 32]),
            window: 1000,
        };
        let input = |elapsed_millis| EntryKind::Input {
            turn: 1,
            point: InputPoint::TurnStart,
            elapsed_millis,
            cancelled: false,
        };
        // Adds the frames of a chain to `bytes`; its head.
        fn chain(bytes: &mut Vec<u8>, kinds: &mut dyn Iterator<Item = EntryKind>) -> Digest32 {
            let mut prev = Digest32::ZERO;
            for (seq, kind) in (0..).zip(kinds) {
                let body = LoopEntryBody { prev, seq, kind }.encode();
                prev = om_harness::sha256(&body);
                bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
                bytes.extend_from_slice(&body);
                bytes.extend_from_slice(&prev.0);
            }
            prev
        }
        let frame = |plan: u8| {
            let mut bytes = Vec::new();
            chain(&mut bytes, &mut std::iter::once(open(plan)));
            bytes
        };
        let garbage = |agent: &str| {
            let tap = out.join("spool").join(agent).join("tap.log");
            let whole = std::fs::read(&tap).unwrap();
            std::fs::write(&tap, [&whole[..], &[0; 40]].concat()).unwrap();
            whole
        };
        let mut side = SpoolCoordinator::open(&out.join("spool"), &names).unwrap();
        std::fs::write(out.join("spool/a/tap.log"), frame(1)).unwrap();
        std::fs::write(out.join("spool/b/tap.log"), frame(2)).unwrap();
        let policy = CoordinatorPolicy::with_defaults(4);
        let store = DirStore::open(out.join("coord/store")).unwrap();
        let journal = out.join("coord/coord.log");
        let mut c = Coordinator::open_journaled(policy, &names, store, None, &journal).unwrap();
        c.pump(&mut side).unwrap();
        garbage("a");
        c.pump(&mut side).unwrap();
        let agents = ["a", "b"].map(|name| AgentStatus {
            name: name.into(),
            chain_head: Digest([0; 32]),
            entries: 1,
        });
        let e = coordinated(&out, c.head(), &agents).unwrap_err();
        assert!(e.contains("stops before its close"), "{e}");
        let head = c.close().unwrap().log.head();
        // What was never read of a tap has a leg that says so.
        let unread = |of: &[&str]| {
            let legs = coordinated(&out, head, &agents).unwrap();
            let said = |l: &ReplayLeg| {
                assert_eq!(l.verdict, LegVerdict::NotRun);
                assert!(l.first_fault.as_ref().unwrap().starts_with("40 bytes"));
                l.name.clone()
            };
            assert_eq!(legs.iter().map(said).collect::<Vec<_>>(), of);
        };
        unread(&["unread:a"]);
        std::fs::write(out.join("coord/coord.head"), format!("{head}\n")).unwrap();
        let shown = crate::record::events_of(&out).unwrap();
        // While it went on, what was read of each tap was shown: its one entry.
        let (live, _) = crate::record::so_far(&out).unwrap().unwrap();
        for agent in ["a", "b"] {
            let of = EventSource::Tap {
                agent: agent.into(),
            };
            assert_eq!(live.iter().filter(|s| s.source == of).count(), 1, "{agent}");
        }
        // All that was read of each tap: its one entry.
        for agent in ["a", "b"] {
            let of = EventSource::Tap {
                agent: agent.into(),
            };
            assert_eq!(
                shown.iter().filter(|s| s.source == of).count(),
                1,
                "{agent}"
            );
        }
        let lost =
            |s: &&Shown| matches!(&s.body, EventBody::CoordEntry { entry } if entry == "lost");
        assert_eq!(shown.iter().filter(lost).count(), 1);
        // The own log of a, which was lost, and of b, which was not and ran
        // on: of another run, then of its run.
        for (of, plan, holds) in [
            ("a", 3, false),
            ("a", 1, true),
            ("b", 3, false),
            ("b", 2, true),
        ] {
            let own = out.join("slices").join(of).join("run");
            std::fs::create_dir_all(&own).unwrap();
            let mut bytes = om_harness::agent::LOOP_LOG_MAGIC.to_vec();
            bytes.extend_from_slice(&om_harness::agent::LOOP_LOG_VERSION.to_le_bytes());
            let mut kinds = [open(plan), input(1), input(2)].into_iter();
            let head = chain(&mut bytes, &mut kinds);
            std::fs::write(own.join("loop.log"), bytes).unwrap();
            std::fs::write(own.join("loop.head"), format!("{head}\n")).unwrap();
            assert_eq!(crate::record::events_of(&out).is_ok(), holds, "{of} {plan}");
        }
        garbage("b");
        unread(&["unread:a", "unread:b"]);
        let tap = out.join("spool/b/tap.log");
        let mut changed = std::fs::read(&tap).unwrap();
        changed[20] ^= 1;
        std::fs::write(&tap, changed).unwrap();
        let e = coordinated(&out, head, &agents).unwrap_err();
        assert!(e.contains("b/tap.log"), "{e}");
        std::fs::remove_dir_all(&out).unwrap();
    }

    /// Its name, its chain's head and its head file: each is needed.
    #[test]
    fn an_agent_left_a_closed_run_only_with_a_name_a_head_and_a_file() {
        let own = std::env::temp_dir().join(format!("om-ares-own-{}", std::process::id()));
        std::fs::create_dir_all(&own).unwrap();
        let agent = |name: &str, head: u8| AgentStatus {
            name: name.into(),
            chain_head: Digest([head; 32]),
            entries: 1,
        };
        assert!(!closed_own(&agent("a", 1), &own));
        std::fs::write(own.join("loop.head"), b"").unwrap();
        assert!(closed_own(&agent("a", 1), &own));
        assert!(!closed_own(&agent("a", 0), &own));
        assert!(!closed_own(&agent("a/b", 1), &own));
        std::fs::remove_dir_all(&own).unwrap();
    }
}
