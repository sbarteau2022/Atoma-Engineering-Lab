//! `om-loop dispatch --from PREV --from-agent NAME --from-turn N`: a
//! finished team run started again from the start of a turn of one of its
//! agents.
//!
//! Provenance: written in this repository (packet TEAM-STEP, 2026-12-25,
//! ONE_MIND.md §8.4.66.1). No source file is carried.
//!
//! PREV is verified and only read. Where the coordinator and the other
//! agents stand is [`om_coord::line()`]. An agent at its end is copied whole
//! and judged again; one at a turn goes on from it by `--from`
//! ([`crate::step_command`]); one that never began runs as new. The
//! coordinator's kept entries are its journal, from which it recovers.
//! `from.txt` in OUT says all of it, and the plan entry of the record has
//! that file's digest.

use super::*;
use crate::step_command::{From, Past};
use crate::tree::Tree;
use om_coord::spool::lay;
use om_coord::{line, read_recorded_tap, read_tap_chain, reads_past, Place};
use om_harness::{DeliverableStore, LoopReceipt, Origin, FILE_FROM};
use om_ir::OmError;
use std::collections::BTreeMap;

const SCHEME: &str = "om-loop dispatch from v1";

/// What the options ask.
pub(super) struct Asked {
    pub prev: PathBuf,
    pub agent: String,
    pub turn: u32,
}

/// Where one slice's agent stands.
struct Stand {
    name: String,
    /// `None`: it never began.
    place: Option<Place>,
    /// The line of `from.txt`.
    said: String,
    /// The exit code recorded of an agent that is kept whole.
    exit: Option<i32>,
}

pub(super) struct Again {
    prev: PathBuf,
    stands: Vec<Stand>,
    /// The coordinator's chain as it is kept.
    chain: Option<CoordLog>,
    /// Each agent's messages that PREV's coordinator took.
    took: BTreeMap<Vec<u8>, Vec<Digest32>>,
    /// `from.txt`.
    text: String,
}

/// The coordinator policy file and what it says.
type Policy = (Vec<u8>, DispatchCoord);

fn words(e: OmError) -> String {
    e.to_string()
}

impl Again {
    /// Reads PREV and finds the line. The dispatch's inputs are PREV's.
    pub fn open(asked: &Asked) -> Result<(Start, Option<Policy>), String> {
        let prev = fs::canonicalize(&asked.prev)
            .map_err(|e| format!("cannot find {}: {e}", asked.prev.display()))?;
        let head = verify(&prev)
            .map_err(|e| format!("--from {}: it does not verify: {e}", prev.display()))?
            .head;
        let (_, bodies, _) = parse_record_of(&read_what(&prev.join("dispatch.record"), "record")?)?;
        let plan = Body::parse(&bodies[0]);
        if prev.join("governed").exists() {
            return Err(format!(
                "--from {}: it is governed by a preregistration, whose claim is opened once",
                prev.display()
            ));
        }
        let mut runs: Vec<(String, Past, Option<i32>)> = Vec::new();
        let mut names = Vec::new();
        for b in bodies.iter().map(|b| Body::parse(b)) {
            if b.get("kind")? != "slice" {
                continue;
            }
            let name = b.get("name")?.to_string();
            names.push(name.clone());
            match b.get("status")? {
                "not-started" => continue,
                "carried" => {
                    return Err(format!(
                    "slice {name} was carried from the attempt {}, and its run is there, not in {}",
                    b.get("from")?,
                    prev.display()
                ))
                }
                _ => {}
            }
            let run = Past::open(&prev.join("slices").join(&name).join("run"))
                .map_err(|e| format!("slice {name}: {e}"))?;
            runs.push((name, run, b.get("exit")?.parse().ok()));
        }
        let policy: Option<Policy> = match plan.all("coord").is_empty() {
            true => None,
            false => {
                let bytes = read_what(&prev.join(COORD_FILE), "coordinator policy file")?;
                let dc = parse_dispatch_coord(&bytes)?;
                // Packet LOOP-WAL, findings 1 and 4: a model's answers after
                // the turn would be new calls, and the past runs are bound
                // to the dispatch that read them; neither is built for a
                // run gone on from a turn.
                if dc.answerer_endpoint.is_some() {
                    return Err(format!(
                        "--from {}: its coordinator's answers come from a model (`answerer model`); going on from a turn with a model answerer is not built",
                        prev.display()
                    ));
                }
                if dc.envelope_from.is_some() {
                    return Err(format!(
                        "--from {}: its coordinator's envelope comes from past runs (`envelope past`); going on from a turn with it is not built",
                        prev.display()
                    ));
                }
                Some((bytes, dc))
            }
        };
        let chains: Vec<(&[u8], &LoopLog)> = runs
            .iter()
            .map(|(n, p, _)| (n.as_bytes(), &p.log))
            .collect();
        let Some(named) = runs.iter().position(|(n, ..)| *n == asked.agent) else {
            return Err(format!(
                "--from-agent {}: no agent of that name ran in {}",
                asked.agent,
                prev.display()
            ));
        };
        let mut took: BTreeMap<Vec<u8>, Vec<Digest32>> = BTreeMap::new();
        // Without a coordinator the agents share nothing.
        let (chain, places) = match &policy {
            None => {
                let alone = &chains[named].1;
                let start = om_harness::start_of_turn(alone, asked.turn).map_err(words)?;
                let there = Place::before(asked.turn, &alone.entries()[..start.entry]);
                let place = |i: usize| match i == named {
                    true => there.clone(),
                    false => Place::default(),
                };
                (None, (0..runs.len()).map(place).collect())
            }
            Some(_) => {
                let log = CoordLog::read_so_far(&prev.join(COORD_LOG)).map_err(words)?;
                let line =
                    line(&log, &chains, asked.agent.as_bytes(), asked.turn).map_err(words)?;
                for (name, chain) in &chains {
                    if log.read_of(name).map(|(_, head)| head) != Some(chain.head()) {
                        return Err(format!(
                            "slice {}: its coordinator was not given its whole run",
                            String::from_utf8_lossy(name)
                        ));
                    }
                }
                for e in log.entries() {
                    if let CoordKind::Took { agent, message, .. } = &e.body().kind {
                        took.entry(agent.clone()).or_default().push(*message);
                    }
                }
                (Some(log.beginning(line.kept).map_err(words)?), line.places)
            }
        };
        let mut stands: Vec<Stand> = Vec::new();
        for ((name, past, exit), place) in runs.iter().zip(places) {
            let said = match place.turn {
                None => format!("end run={}", past.log.head()),
                Some(turn) => {
                    let from =
                        From::open(&past.dir, turn).map_err(|e| format!("slice {name}: {e}"))?;
                    at_turn(&from.origin)
                }
            };
            stands.push(Stand {
                name: name.clone(),
                place: Some(place),
                said,
                exit: *exit,
            });
        }
        let new = names
            .into_iter()
            .filter(|n| !runs.iter().any(|(r, ..)| r == n));
        stands.extend(new.map(|name| Stand {
            name,
            place: None,
            said: "new".to_string(),
            exit: None,
        }));
        stands.sort_by(|a, b| a.name.cmp(&b.name));
        let mut text = format!(
            "{SCHEME}\nrun: {head}\nagent: {}\nturn: {}\ncoordinator: {}\n",
            asked.agent,
            asked.turn,
            chain.as_ref().map_or("none".to_string(), kept)
        );
        for s in &stands {
            text.push_str(&format!("slice {}: {}\n", s.name, s.said));
        }
        let start = Start {
            attempt: 1,
            previous: None,
            decomposition_bytes: read_what(&prev.join("plan/decomposition.txt"), "decomposition")?,
            template_bytes: read_what(&prev.join("plan/template.txt"), "template")?,
            scope: Scope::from_body(&plan)?,
            earlier: Vec::new(),
            again: Some(Again {
                prev,
                stands,
                chain,
                took,
                text,
            }),
        };
        Ok((start, policy))
    }

    pub fn digest(&self) -> Digest32 {
        sha256(self.text.as_bytes())
    }

    /// The lines of `dispatch.txt`.
    pub fn summary(&self) -> &str {
        self.text.split_once('\n').map_or("", |(_, rest)| rest)
    }

    /// Refuses an OUT that lies in PREV, before anything is written.
    pub fn outside(&self, out: &Path) -> Result<(), String> {
        match names_of(out).iter().any(|n| n.starts_with(&self.prev)) {
            true => Err(format!(
                "{} is in the folder of the run {}, which is only read",
                out.display(),
                self.prev.display()
            )),
            false => Ok(()),
        }
    }

    /// Lays the agents that are kept, and what each agent had tapped and
    /// sent, in `out`; and says how each slice goes on. The kept ones are
    /// judged by `judge`.
    pub fn lay(
        &self,
        out: &Path,
        judge: &Judge<'_>,
        slices: &mut [SliceRun],
    ) -> Result<(), String> {
        write(&out.join(FILE_FROM), self.text.as_bytes())?;
        for (stand, slice) in self.stands.iter().zip(slices) {
            if stand.name != slice.name() {
                return Err(format!("the slices differ at {}", stand.name));
            }
            if self.chain.is_some() {
                let (from, to) = (self.prev.join(DISPATCH_SPOOL), out.join(DISPATCH_SPOOL));
                om_private::keep(&to)?;
                let took = self.took.get(&slice.name).map_or(&[][..], Vec::as_slice);
                lay(&from, &to, &slice.name, stand.place.as_ref(), took).map_err(words)?;
            }
            let rel = Path::new("slices").join(&stand.name);
            let (old, new) = (self.prev.join(&rel), out.join(&rel));
            match stand.place.as_ref().map(|p| p.turn) {
                None => {}
                Some(Some(turn)) => {
                    let run = relative_from(out, &old.join("run"));
                    let more = [
                        "--from",
                        &run.to_string_lossy(),
                        "--from-turn",
                        &turn.to_string(),
                    ]
                    .map(str::to_string);
                    let task = slice.args.len() - 1;
                    slice.args.splice(task..task, more);
                    slice.copy = Some(judge.base.digest());
                }
                Some(None) => {
                    let run = new.join("run");
                    om_private::keep(&run)?;
                    Tree::read(&old.join("run"))
                        .and_then(|t| t.copy(&old.join("run"), &run))
                        .map_err(|e| format!("slice {} cannot be kept: {e}", stand.name))?;
                    for said in ["child.stdout", "child.stderr"] {
                        write(&new.join(said), &read_what(&old.join(said), said)?)?;
                    }
                    slice.copy = Some(judge.base.digest());
                    slice.fate = Some(judge.judge(&slice.name, stand.exit));
                }
            }
        }
        Ok(())
    }

    /// The coordinator as it stood, with its messages back in the agents'
    /// queues. `side_of` is the dispatch's folder.
    pub fn coordinator<'r>(
        &self,
        side_of: &Path,
        policy: om_harness::ir::harness_loop::bus::CoordinatorPolicy,
        agents: &[Vec<u8>],
        mut store: DirStore,
    ) -> Result<(Coordinator<'r, DirStore>, SpoolCoordinator), OmError> {
        let chain = self.chain.as_ref().ok_or_else(|| {
            OmError::Refused("the run gone on from had no coordinator".to_string())
        })?;
        let journal = side_of.join(COORD_LOG);
        write(&journal, &chain.encode()).map_err(OmError::Refused)?;
        // The rules make every message they send again; what the agents sent
        // is given.
        let was = DirStore::open_recorded(self.prev.join(COORD_STORE))?;
        for e in chain.entries() {
            if let CoordKind::Took { message, .. } = &e.body().kind {
                let bytes = was.get(message)?.ok_or_else(|| {
                    OmError::Refused(format!("PREV's coordinator store lacks {message}"))
                })?;
                store.put(&bytes)?;
            }
        }
        let spool = side_of.join(DISPATCH_SPOOL);
        let mut taps = Vec::new();
        for a in agents {
            if let Some(t) = read_tap_chain(&spool, a)? {
                taps.push((a.as_slice(), t));
            }
        }
        let chains: Vec<(&[u8], &LoopLog)> = taps.iter().map(|(a, t)| (*a, t)).collect();
        let (mut c, _) = Coordinator::recover(&journal, policy, agents, store, None, &chains)?;
        let (mut side, _) = SpoolCoordinator::reopen(&spool, &c.positions())?;
        c.reconcile(&mut side)?;
        Ok((c, side))
    }
}

fn at_turn(o: &Origin) -> String {
    format!(
        "turn={} run={} entry={} after={}",
        o.turn, o.run, o.start.entry, o.start.shared
    )
}

fn kept(chain: &CoordLog) -> String {
    format!("entries={} head={}", chain.len(), chain.head())
}

/// The turn a slice's child was started from: the `--from-turn` its own
/// entry in the record gives it.
fn told(slice: &Body) -> Option<&str> {
    let args = slice.all("arg");
    let at = args.iter().position(|a| *a == "--from-turn")?;
    args.get(at + 1).copied()
}

/// Holds what is said of an agent that was put to `turn` and has no head to
/// its tap: it was stopped or refused, perhaps before its first new entry or
/// before it began at all, and its tap begins with the entries laid for it.
/// The place, when they are what is said.
fn laid(said: &str, turn: &str, tap: &LoopLog) -> Option<Place> {
    let rest = said.strip_prefix(&format!("turn={turn} run="))?;
    let n: usize = rest
        .split(' ')
        .nth(1)?
        .strip_prefix("entry=")?
        .parse()
        .ok()?;
    let before = tap.entries().get(..n)?;
    let after = before.last()?.digest();
    let of_turn = |e: &LoopReceipt| matches!(&e.body().kind, EntryKind::Input { turn: t, .. } if t.to_string() == turn);
    let begins = !before.iter().any(of_turn) && tap.entries().get(n).is_none_or(of_turn);
    (begins && said.ends_with(&format!(" entry={n} after={after}")))
        .then(|| Place::before(0, before))
}

/// Holds `from.txt` of the dispatch in `dir`, whose slices are `names`, to
/// its plan's `from` line, to the coordinator's chain, to each slice's
/// arguments and to each agent's own record. Not held, because only PREV can
/// say it: PREV's head, that the coordinator kept no more than is said, and
/// which of the agents that were put to no turn were kept and which are new;
/// and of an agent that has no head, the run it went on from and, without a
/// coordinator, the entry.
pub(super) fn check(dir: &Path, bodies: &[String], names: &[&[u8]]) -> Result<(), String> {
    let plan = Body::parse(&bodies[0]);
    let path = dir.join(FILE_FROM);
    let said = match plan.all("from").as_slice() {
        [] if path.exists() => {
            return Err(format!("{FILE_FROM} stands beside a plan that names none"))
        }
        [] => return Ok(()),
        [d] => digest_from_hex(d).ok_or("the plan's from is not a digest")?,
        _ => return Err("the plan has two from lines".to_string()),
    };
    let bytes = read_what(&path, FILE_FROM)?;
    if sha256(&bytes) != said {
        return Err(format!("{FILE_FROM} is not the one the plan names"));
    }
    let text = String::from_utf8_lossy(&bytes);
    let differs = |what: &str| format!("{FILE_FROM}: {what} is not what the record holds");
    let mut lines = text.lines();
    let mut next = |start: &str| {
        let line = lines.next().and_then(|l| l.strip_prefix(start));
        line.ok_or_else(|| differs(start))
    };
    next(SCHEME)?;
    next("run: ")?;
    let (agent, turn) = (next("agent: ")?, next("turn: ")?);
    let coordinator = next("coordinator: ")?;
    let coordinated = !plan.all("coord").is_empty();
    let slices: Vec<Body> = bodies[1..].iter().map(|b| Body::parse(b)).collect();
    let mut places: Vec<(&[u8], Place)> = Vec::new();
    let chain = match coordinated {
        true => Some(CoordLog::read_so_far(&dir.join(COORD_LOG)).map_err(words)?),
        false => None,
    };
    let mut asked = None;
    for bytes in names {
        let name = String::from_utf8_lossy(bytes);
        let said = next(&format!("slice {name}: "))?;
        let at = |e: String| format!("slice {name}: {e}");
        let entry = slices
            .iter()
            .find(|b| b.get("kind") == Ok("slice") && b.get("name") == Ok(&*name))
            .ok_or_else(|| at("the record has no entry for it".to_string()))?;
        let told = told(entry);
        if name == agent {
            asked = told;
        }
        let run = dir.join("slices").join(&*name).join("run");
        // An agent that ended in an error has no head: its coordinator's tap
        // has its chain, and without one there is only the turn it was told.
        let ended = run.join("loop.head").exists();
        let log = if ended {
            let (head, _) = child_head(&run).map_err(at)?;
            Some(LoopLog::read_verified(&run.join("loop.log"), head).map_err(|e| at(words(e)))?)
        } else if let Some(chain) = &chain {
            let tap = read_recorded_tap(&dir.join(DISPATCH_SPOOL), bytes, chain);
            tap.map_err(|e| at(words(e.into())))?.chain
        } else {
            None
        };
        let holds = match (told, &log) {
            (Some(turn), Some(tap)) if !ended => {
                let place = laid(said, turn, tap).or_else(|| {
                    // Lost before all that was laid for it was read.
                    chain.as_ref()?.lost(bytes)?;
                    let cut = said.starts_with(&format!("turn={turn} run="));
                    cut.then(|| Place {
                        turn: None,
                        ..Place::before(0, tap.entries())
                    })
                });
                let holds = place.is_some();
                places.extend(place.map(|p| (*bytes, p)));
                holds
            }
            (Some(turn), Some(log)) => {
                let origin = Origin::read(&run, log).map_err(|e| at(words(e)))?;
                if let Some(o) = &origin {
                    let before = &log.entries()[..o.start.entry];
                    places.push((bytes, Place::before(o.turn, before)));
                }
                origin.is_some_and(|o| o.turn.to_string() == turn && at_turn(&o) == said)
            }
            (Some(turn), None) => said.starts_with(&format!("turn={turn} ")),
            (None, _) if said == "new" => !run.join(FILE_FROM).exists(),
            (None, Some(log)) => {
                let end = Place {
                    turn: None,
                    ..Place::before(0, log.entries())
                };
                places.push((bytes, end));
                said == format!("end run={}", log.head())
            }
            (None, None) => false,
        };
        if !holds {
            return Err(differs(&format!("slice {name}")));
        }
    }
    if let Some(more) = lines.next() {
        return Err(differs(more));
    }
    if asked != Some(turn) {
        return Err(differs("the agent and the turn asked for"));
    }
    let holds = match chain {
        None => coordinator == "none",
        Some(log) => {
            let n = coordinator
                .strip_prefix("entries=")
                .and_then(|l| l.split(' ').next()?.parse().ok())
                .unwrap_or(0);
            let chain = log.beginning(n).map_err(words)?;
            kept(&chain) == coordinator && reads_past(chain.entries(), &places).is_none()
        }
    };
    match holds {
        true => Ok(()),
        false => Err(differs("coordinator")),
    }
}
